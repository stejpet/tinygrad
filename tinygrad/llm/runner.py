from __future__ import annotations
import sys
import array, collections, concurrent.futures, contextlib, itertools, math, os, random, time, zlib
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence
import numpy as np
from tinygrad import Device, Tensor, UOp, dtypes
from tinygrad.device import Buffer, BufferSpec
from tinygrad.engine.jit import TinyJit, _TinyJit
from tinygrad.engine.realize import link_linear
from tinygrad.helpers import Context, ContextVar, getenv
from tinygrad.nn.state import get_state_dict
from tinygrad.uop.ops import Ops
from tinygrad.llm.kv_pool import (DiskPrefixStore, KVCacheSliceSpec, PageManager, RamPrefixCache, RamPrefixEntry,
                                    coalesce_page_runs, compute_disk_cache_fingerprint)
from tinygrad.llm.kv_video import compress_kv_blobs, decompress_kv_blobs, parse_kv_compress
from tinygrad.llm.scheduler import Request as SchedulerRequest, StepResult

PIPE_OVERLAP = ContextVar("PIPE_OVERLAP", 1)
PIPE_OVERLAP_256_MAX = ContextVar("PIPE_OVERLAP_256_MAX", 3072)
MTP_ADAPTIVE = ContextVar("MTP_ADAPTIVE", 1)
MTP_COST_RATIO = ContextVar("MTP_COST_RATIO", 0.0)
MTP_BATCH2 = ContextVar("MTP_BATCH2", 1)

_PENALTY_LAST_N = 64
_LOOP_VEL_THRESH = 25.0  # 8-gram new-thought velocity over last 128 <think> tokens vs 1024-tok horizon
_LOOP_VEL_NGRAM = 8

class _LoopGuard:
  """Calibrated per-request <think> loop guard driven by 8-gram new-thought velocity (vel_128 vs 1024-tok horizon) + leaky-bucket pressure."""
  def __init__(self, vel_thresh:float=_LOOP_VEL_THRESH, min_think_tokens:int=128, vel_ngram:int=_LOOP_VEL_NGRAM,
               think_start_id:int|None=None, think_end_id:int|None=None, start_in_think:bool=True, shadow:bool=False):
    self.vel_thresh, self.min_think_tokens, self.vel_ngram = float(vel_thresh), int(min_think_tokens), int(vel_ngram)
    self.think_start_id, self.think_end_id, self.shadow = think_start_id, think_end_id, bool(shadow)
    self.in_think: bool = bool(start_in_think)
    self.buf: list[int] = []
    self.seen_len: int = 0
    self.level: int = 0
    self.max_level: int = 0
    self.triggers: int = 0
    self.last_reason: str = ""
    self.last_hit_tokens: list[int] = []
    self.think_tokens: int = 0
    self._w128: collections.deque[tuple[int, int, int, int]] = collections.deque()
    self._c128: dict[tuple[int, int, int, int], int] = {}
    self._w384: collections.deque[tuple[int, int, int, int]] = collections.deque()
    self._c384: dict[tuple[int, int, int, int], int] = {}
    self._seen1k: collections.deque[tuple[int, ...]] = collections.deque()
    self._cseen1k: dict[tuple[int, ...], int] = {}
    self._vel128: collections.deque[int] = collections.deque()
    self._vel_sum: int = 0
    self.nov4_128: float = 100.0
    self.nov4_384: float = 100.0
    self.vel_128: float = 100.0
    self.zlib_256: float = 100.0
    self.pressure: float = 0.0
    self.min_nov4_128: float = 100.0
    self.min_nov4_384: float = 100.0
    self.min_vel_128: float = 100.0
    self.min_zlib_256: float = 100.0
    self.peak_pressure: float = 0.0
    self.peak_tokens: list[int] = []
    self.shadow_zone: int = 0
    self.shadow_hits: int = 0

  def recent_tokens(self, n:int=256) -> list[int]: return self.buf[-n:]

  def repeated_tokens(self) -> set[int]:
    """Surgical target set: only tokens participating in repeated vel_ngram-grams (8-grams) within the active <think> horizon."""
    out: set[int] = set()
    for ng, cnt in self._cseen1k.items():
      if cnt >= 2 and len(set(ng)) >= 2: out.update(ng)
    return out if out else set(self.buf[-256:])

  def pressure_penalties(self) -> tuple[float, float]:
    if self.level <= 0: return 0.0, 1.0
    if self.level >= 2: return 2.0, 1.12
    p_frac = min(1.0, max(0.0, (self.pressure - 0.50) / 0.35))
    return round(0.80 + p_frac * 0.80, 2), 1.0

  def shadow_would_penalties(self) -> tuple[float, float]:
    if self.shadow_zone <= 0: return 0.0, 1.0
    if self.shadow_zone >= 2: return 2.0, 1.12
    p_frac = min(1.0, max(0.0, (self.pressure - 0.50) / 0.35))
    return round(0.80 + p_frac * 0.80, 2), 1.0

  def cal_summary(self) -> dict[str, Any]:
    return {
      "think_toks": self.think_tokens,
      "min_nov4_128": round(self.min_nov4_128, 1),
      "min_nov4_384": round(self.min_nov4_384, 1),
      "min_vel_128": round(self.min_vel_128, 1),
      "min_zlib_256": round(self.min_zlib_256, 1),
      "peak_pressure": round(self.peak_pressure, 3),
      "shadow_hits": self.shadow_hits,
    }

  def _reset_window(self, reason:str="") -> None:
    self.buf.clear()
    self._w128.clear(); self._c128.clear()
    self._w384.clear(); self._c384.clear()
    self._seen1k.clear(); self._cseen1k.clear()
    self._vel128.clear(); self._vel_sum = 0
    self.pressure = 0.0
    self.shadow_zone = 0
    if self.level > 0:
      self.level = 0
      if reason: self.last_reason = reason
      self.last_hit_tokens = []

  def _observe_one(self, tok:int) -> None:
    if self.think_start_id is not None and tok == self.think_start_id:
      self.in_think = True
      self._reset_window()
      return
    if self.think_end_id is not None and tok == self.think_end_id:
      self.in_think = False
      self._reset_window("end_think")
      return
    if not self.in_think: return
    self.think_tokens += 1
    buf = self.buf
    buf.append(tok)
    if len(buf) > 1024: del buf[0]
    n_buf = len(buf)
    if n_buf >= 4:
      ng4 = (buf[-4], buf[-3], buf[-2], buf[-1])
      for dq, mp, lim in ((self._w128, self._c128, 128), (self._w384, self._c384, 384)):
        dq.append(ng4)
        mp[ng4] = mp.get(ng4, 0) + 1
        if len(dq) > lim:
          old = dq.popleft()
          if (c := mp.get(old, 0)) <= 1: mp.pop(old, None)
          else: mp[old] = c - 1
      if n_buf >= self.min_think_tokens:
        self.nov4_128 = 100.0 * len(self._c128) / len(self._w128)
        self.nov4_384 = 100.0 * len(self._c384) / len(self._w384)
        if self.nov4_128 < self.min_nov4_128: self.min_nov4_128 = self.nov4_128
        if self.nov4_384 < self.min_nov4_384: self.min_nov4_384 = self.nov4_384
    if n_buf >= self.vel_ngram:
      ng = tuple(buf[-self.vel_ngram:])
      is_rep = (len(set(ng)) >= 2) and (self._cseen1k.get(ng, 0) > 0)
      vbit = 0 if is_rep else 1
      self._vel128.append(vbit); self._vel_sum += vbit
      if len(self._vel128) > 128: self._vel_sum -= self._vel128.popleft()
      self._seen1k.append(ng)
      self._cseen1k[ng] = self._cseen1k.get(ng, 0) + 1
      if len(self._seen1k) > 1024:
        old = self._seen1k.popleft()
        if (c := self._cseen1k.get(old, 0)) <= 1: self._cseen1k.pop(old, None)
        else: self._cseen1k[old] = c - 1
      if n_buf >= self.min_think_tokens:
        self.vel_128 = 100.0 * self._vel_sum / len(self._vel128)
        if self.vel_128 < self.min_vel_128: self.min_vel_128 = self.vel_128
        if self.vel_128 < self.vel_thresh:
          self.pressure = min(1.0, self.pressure + (self.vel_thresh - self.vel_128) / 1000.0)
        else:
          self.pressure = max(0.0, self.pressure - 0.015)
        if self.pressure > self.peak_pressure:
          self.peak_pressure = self.pressure
          self.peak_tokens = list(buf[-48:])
        new_zone = 2 if self.pressure >= 0.85 else (1 if self.pressure >= 0.50 else (0 if self.pressure < 0.35 else self.shadow_zone))
        if new_zone > self.shadow_zone and self.shadow_zone == 0: self.shadow_hits += 1
        self.shadow_zone = new_zone
        if not self.shadow and new_zone != self.level:
          prev_lvl = self.level
          self.level = new_zone
          if new_zone > prev_lvl:
            self.triggers += 1
            if new_zone > self.max_level: self.max_level = new_zone
            self.last_reason = f"vel{self.vel_ngram}_{self.vel_128:.0f}pct"
            self.last_hit_tokens = list(buf[-48:])
          else:
            self.last_reason = "decay"
            if new_zone == 0: self.last_hit_tokens = []
    if n_buf >= 128 and (self.think_tokens % 16 == 0):
      tail = buf[-256:]
      raw = b"".join((int(x) & 0xFFFFFF).to_bytes(3, "little") for x in tail)
      self.zlib_256 = 100.0 * len(zlib.compress(raw, 1)) / len(raw)
      if self.zlib_256 < self.min_zlib_256: self.min_zlib_256 = self.zlib_256

  def sync(self, generated:Sequence[int]) -> tuple[float, float]:
    n = len(generated)
    if n > self.seen_len:
      for i in range(self.seen_len, n): self._observe_one(int(generated[i]))
      self.seen_len = n
    if self.shadow or not self.in_think: return (0.0, 1.0)
    return self.pressure_penalties()

def _effective_penalties(req:SchedulerRequest) -> tuple[float, float, set[int]|None, list[int]|None]:
  base_pp = getattr(req, "presence_penalty", 0.0)
  base_rp = getattr(req, "repetition_penalty", 1.0)
  if getattr(req, "loop_guard", False):
    guard: _LoopGuard|None = getattr(req, "_loop_guard_state", None)
    if guard is None:
      guard = _LoopGuard(think_start_id=getattr(req, "think_start_id", None),
                         think_end_id=getattr(req, "think_end_id", None),
                         start_in_think=getattr(req, "start_in_think", True),
                         shadow=(getattr(req, "loop_guard_mode", "active") == "shadow"))
      req._loop_guard_state = guard
    dyn_pp, dyn_rp = guard.sync(req.generated)
    eff_pp = max(base_pp, dyn_pp)
    eff_rp = max(base_rp, dyn_rp)
    req.loop_guard_level = guard.level
    req.loop_guard_triggers = guard.triggers
    req.loop_guard_max_level = guard.max_level
    req.loop_guard_pp = eff_pp
    req.loop_guard_rp = eff_rp
    req.loop_guard_reason = guard.last_reason
    req.loop_guard_hit_tokens = guard.last_hit_tokens
    req.loop_guard_shadow_zone = guard.shadow_zone
    if base_pp != 0.0: pen_tokens = set(req.generated) if req.generated else None
    elif eff_pp != 0.0: pen_tokens = guard.repeated_tokens()
    else: pen_tokens = None
    rep_tokens = _rep_window(req.ids, req.generated) if eff_rp != 1.0 else None
    return eff_pp, eff_rp, pen_tokens, rep_tokens
  pen_tokens = set(req.generated) if base_pp != 0.0 and req.generated else None
  rep_tokens = _rep_window(req.ids, req.generated) if base_rp != 1.0 else None
  return base_pp, base_rp, pen_tokens, rep_tokens

def _rep_window(ids:Sequence[int], generated:Sequence[int], last_n:int=_PENALTY_LAST_N) -> list[int]:
  if len(generated) >= last_n: return list(generated[-last_n:])
  rem = last_n - len(generated)
  return [*ids[-rem:], *generated] if rem > 0 else list(generated)

def _apply_penalties_cands(vals:np.ndarray, idxs:np.ndarray, presence_penalty:float=0.0, repetition_penalty:float=1.0,
                           pen_tokens:set[int]|None=None, rep_tokens:set[int]|Sequence[int]|None=None) -> np.ndarray:
  use_pres = (presence_penalty != 0.0 and bool(pen_tokens))
  use_rep = (repetition_penalty != 1.0 and bool(rep_tokens))
  if not use_pres and not use_rep: return vals
  out = vals.astype(np.float32, copy=True)
  rep_set = rep_tokens if isinstance(rep_tokens, set) else (set(rep_tokens) if use_rep and rep_tokens is not None else None)
  for k in range(idxs.size):
    tid = int(idxs[k])
    v = float(out[k])
    if use_rep and rep_set is not None and tid in rep_set:
      v = (v / repetition_penalty) if v > 0.0 else (v * repetition_penalty)
    if use_pres and pen_tokens is not None and tid in pen_tokens:
      v -= presence_penalty
    out[k] = v
  return out

def _apply_penalties_full(x:np.ndarray, presence_penalty:float=0.0, repetition_penalty:float=1.0,
                          pen_tokens:set[int]|None=None, rep_tokens:set[int]|Sequence[int]|None=None) -> np.ndarray:
  use_pres = (presence_penalty != 0.0 and bool(pen_tokens))
  use_rep = (repetition_penalty != 1.0 and bool(rep_tokens))
  if not use_pres and not use_rep: return x
  out = x.astype(np.float32, copy=True)
  vocab = out.size
  if use_rep and rep_tokens is not None:
    rep_set = rep_tokens if isinstance(rep_tokens, set) else set(rep_tokens)
    ridx = np.fromiter((t for t in rep_set if 0 <= t < vocab), dtype=np.intp)
    if ridx.size:
      v = out[ridx]
      out[ridx] = np.where(v > 0.0, v / repetition_penalty, v * repetition_penalty)
  if use_pres and pen_tokens is not None:
    pidx = np.fromiter((t for t in pen_tokens if 0 <= t < vocab), dtype=np.intp)
    if pidx.size: out[pidx] -= presence_penalty
  return out

def sample_logits(logits:np.ndarray, temperature:float=0.0, top_k:int=0, top_p:float=1.0, min_p:float=0.0,
                  rng:np.random.Generator|None=None, presence_penalty:float=0.0, repetition_penalty:float=1.0,
                  pen_tokens:set[int]|None=None, rep_tokens:set[int]|Sequence[int]|None=None) -> int:
  has_pen = (presence_penalty != 0.0 and bool(pen_tokens)) or (repetition_penalty != 1.0 and bool(rep_tokens))
  if isinstance(logits, np.ndarray) and logits.dtype == np.uint32 and logits.ndim == 2 and logits.shape[0] == 2:
    vals = logits[0].view(np.float32)
    idxs = logits[1].view(np.int32)
    if not has_pen and (temperature <= 0.0 or top_k == 1 or top_p <= 0.0 or min_p >= 1.0):
      bi = int(np.argmax(vals))
      if math.isfinite(float(vals[bi])): return int(idxs[bi])
      valid = np.isfinite(vals) & (vals > -1e37)
      if not np.any(valid): return int(idxs[bi])
      vals, idxs = vals[valid], idxs[valid]
      return int(idxs[int(np.argmax(vals))])
    valid = np.isfinite(vals) & (vals > -1e37)
    if not np.any(valid): return int(idxs[int(np.argmax(vals))])
    vals, idxs = vals[valid], idxs[valid]
    if has_pen:
      vals = _apply_penalties_cands(vals, idxs, presence_penalty, repetition_penalty, pen_tokens, rep_tokens)
    if temperature <= 0.0 or top_k == 1 or top_p <= 0.0 or min_p >= 1.0:
      return int(idxs[int(np.argmax(vals))])
    max_l = float(vals.max())
    if 0 < top_k < vals.size:
      part = np.argpartition(vals, -top_k)[-top_k:]
      vals, idxs = vals[part], idxs[part]
    if min_p > 0.0:
      keep = vals >= max_l + temperature * math.log(min_p)
      if np.any(keep): vals, idxs = vals[keep], idxs[keep]
    if 0.0 < top_p < 1.0 and vals.size > 1:
      order = np.argsort(vals)[::-1]
      vals, idxs = vals[order], idxs[order]
    probs = np.exp(((vals - max_l) / temperature).astype(np.float64))
    probs_sum = float(probs.sum())
    if probs_sum <= 0.0 or not math.isfinite(probs_sum): return int(idxs[int(np.argmax(vals))])
    probs /= probs_sum
    if 0.0 < top_p < 1.0 and vals.size > 1:
      cumsum = np.cumsum(probs)
      cut = min(int(np.searchsorted(cumsum, top_p, side="left")) + 1, vals.size)
      idxs, probs = idxs[:cut], probs[:cut]
      probs /= probs.sum()
    cumsum = np.cumsum(probs)
    r = float(rng.random()) if rng is not None else random.random()
    return int(idxs[min(int(np.searchsorted(cumsum, r, side="right")), idxs.size - 1)])
  x = np.asarray(logits, dtype=np.float32).reshape(-1)
  if has_pen:
    x = _apply_penalties_full(x, presence_penalty, repetition_penalty, pen_tokens, rep_tokens)
  if temperature <= 0.0 or top_k == 1 or top_p <= 0.0 or min_p >= 1.0:
    return int(np.argmax(x))
  max_l = float(x.max())
  if not math.isfinite(max_l): return int(np.argmax(x))
  vocab = x.size
  # Exact min_p cutoff in logit space: exp((l - max_l)/T) >= min_p <=> l >= max_l + T * log(min_p).
  # Also drop negligible tail (< exp(-25) relative to max) to avoid sorting the full 248K vocab.
  min_thresh = max_l + temperature * math.log(min_p) if min_p > 0.0 else -math.inf
  floor = max(min_thresh, max_l - 25.0 * temperature)
  cand = np.flatnonzero(x >= floor)
  if cand.size == 0: return int(np.argmax(x))
  if 0 < top_k < vocab:
    if cand.size > top_k:
      sub = x[cand]
      part = np.argpartition(sub, -top_k)[-top_k:]
      cand, sub = cand[part], sub[part]
    elif min_p <= 0.0 and cand.size < top_k:
      cand = np.argpartition(x, -top_k)[-top_k:]
      sub = x[cand]
    else:
      sub = x[cand]
  else:
    sub = x[cand]
  if 0.0 < top_p < 1.0 and cand.size > 1:
    order = np.argsort(sub)[::-1]
    cand, sub = cand[order], sub[order]
  probs = np.exp(((sub - max_l) / temperature).astype(np.float64))
  probs_sum = float(probs.sum())
  if probs_sum <= 0.0 or not math.isfinite(probs_sum): return int(np.argmax(x))
  probs /= probs_sum
  if 0.0 < top_p < 1.0 and cand.size > 1:
    cumsum = np.cumsum(probs)
    cut = min(int(np.searchsorted(cumsum, top_p, side="left")) + 1, cand.size)
    cand, probs = cand[:cut], probs[:cut]
    probs /= probs.sum()
  cumsum = np.cumsum(probs)
  r = float(rng.random()) if rng is not None else random.random()
  idx = min(int(np.searchsorted(cumsum, r, side="right")), cand.size - 1)
  return int(cand[idx])

def _tensor_buffers(t:Tensor) -> list[Buffer]:
  buf = t.uop.buffer
  return list(buf.bufs) if hasattr(buf, "bufs") else [buf]

def _dev_can_batch_copy(dev:Any) -> bool:
  return hasattr(dev, "batch_copy_host") and (not hasattr(dev, "can_batch_copy_host") or bool(dev.can_batch_copy_host()))

def _run_batch_copy_host(by_dev:dict[Any, list[tuple[Buffer, int, memoryview, int]]], *, to_device:bool) -> None:
  if not by_dev: return
  by_cls: dict[type, dict[Any, list[tuple[Buffer, int, memoryview, int]]]] = {}
  for dev, ops in by_dev.items():
    if ops: by_cls.setdefault(type(dev), {})[dev] = ops
  for cls, grp in by_cls.items():
    if hasattr(cls, "batch_copy_host_multi"):
      cls.batch_copy_host_multi(grp, to_device=to_device)
    else:
      for dev, ops in grp.items(): dev.batch_copy_host(ops, to_device=to_device)

def _copy_host_to_bufs(ops:Sequence[tuple[Buffer, memoryview]]) -> None:
  by_dev: dict[Any, list[tuple[Buffer, int, memoryview, int]]] = {}
  for b, raw in ops:
    b.ensure_allocated()
    if Device.DEFAULT == "NULL" or (isinstance(b.device, str) and b.device.startswith("NULL")): continue
    if (host := b._host_mv()) is not None:
      b.allocator.dev.synchronize()
      host[:] = raw
    elif _dev_can_batch_copy(dev := Device[b.device]):
      by_dev.setdefault(dev, []).append((b, 0, raw, b.nbytes))
    else:
      b.allocator.dev.synchronize()
      b.copy_from(Buffer("NPY", b.nbytes, opaque=raw))
  if by_dev: _run_batch_copy_host(by_dev, to_device=True)

def _copy_host_to_bufs_slice(ops:Sequence[tuple[Buffer, int, memoryview]]) -> None:
  by_dev: dict[Any, list[tuple[Buffer, int, memoryview, int]]] = {}
  for b, off, raw in ops:
    nbytes = len(raw)
    if nbytes <= 0: continue
    b.ensure_allocated()
    if Device.DEFAULT == "NULL" or (isinstance(b.device, str) and b.device.startswith("NULL")): continue
    if (host := b._host_mv()) is not None:
      b.allocator.dev.synchronize()
      host[off:off+nbytes] = raw
    elif _dev_can_batch_copy(dev := Device[b.device]):
      by_dev.setdefault(dev, []).append((b, off, raw, nbytes))
    else:
      b.allocator.dev.synchronize()
      dst = b if (off == 0 and nbytes == b.nbytes) else b.view(nbytes, off)
      dst.copy_from(Buffer("NPY", nbytes, opaque=raw))
  if by_dev: _run_batch_copy_host(by_dev, to_device=True)

def make_mrope_setter(frq_ts:Sequence[Tensor], f_len:int, rope_dim:int, theta:float,
                      sections:Sequence[int], *, initialized:bool=False) -> Callable:
  """Creates a fast slice-aware M-RoPE setter with .patch_slice(lo, hi, spans) for concurrent media+text."""
  from tinygrad.llm.mmproj import compute_mrope_table, compute_rope_1d_slice, mrope_delta
  row_bytes = rope_dim * 4
  dirty: list[tuple[int, int]|None] = [None]
  inited: list[bool] = [initialized]
  def _write(lo:int, tbl:np.ndarray) -> None:
    if tbl.shape[0] <= 0: return
    raw = memoryview(tbl).cast("B")
    off = lo * row_bytes
    _copy_host_to_bufs_slice([(b, off, raw) for ft in frq_ts for b in _tensor_buffers(ft)])
  def _restore_dirty() -> None:
    if dirty[0] is None: return
    lo, hi = dirty[0]
    _write(lo, compute_rope_1d_slice(lo, hi, rope_dim=rope_dim, theta=theta))
    dirty[0] = None
  def _set_mrope(image_spans:Sequence[tuple[int, int, int]]|None, prompt_len:int=0) -> None:
    if rope_dim <= 0: return
    if image_spans:
      max_img = max((off + ny * nx for off, ny, nx in image_spans), default=0)
      hi = min(f_len, max(prompt_len + 256, max_img + 256)) if prompt_len > 0 else f_len
      if dirty[0] is not None and dirty[0][1] > hi:
        _write(hi, compute_rope_1d_slice(hi, dirty[0][1], rope_dim=rope_dim, theta=theta))
      tbl = compute_mrope_table(hi, image_spans, rope_dim=rope_dim, sections=sections, theta=theta)
      _write(0, tbl)
      dirty[0] = (0, hi)
      inited[0] = True
    else:
      if not inited[0]:
        _write(0, compute_rope_1d_slice(0, f_len, rope_dim=rope_dim, theta=theta))
        dirty[0] = None
        inited[0] = True
      else:
        _restore_dirty()
  def _patch_slice(lo:int, hi:int, image_spans:Sequence[tuple[int, int, int]]) -> tuple[int, int]:
    if rope_dim <= 0 or not image_spans: return (0, 0)
    lo_a = max(0, (lo // 16) * 16)
    hi_a = min(f_len, max(lo_a + 16, hi))
    if hi_a <= lo_a: return (0, 0)
    _restore_dirty()
    max_img = max(off + ny * nx for off, ny, nx in image_spans)
    if lo_a >= max_img:
      delta = mrope_delta(image_spans)
      tbl = compute_rope_1d_slice(lo_a - delta, hi_a - delta, rope_dim=rope_dim, theta=theta)
    else:
      tbl = np.ascontiguousarray(compute_mrope_table(hi_a, image_spans, rope_dim=rope_dim, sections=sections, theta=theta)[lo_a:hi_a])
    _write(lo_a, tbl)
    dirty[0] = (lo_a, hi_a)
    inited[0] = True
    return (lo_a, hi_a)
  _set_mrope.patch_slice = _patch_slice  # type: ignore[attr-defined]
  return _set_mrope

def _snapshot_states(states:list[Tensor]) -> list[list[memoryview]]:
  bufs = [[b.ensure_allocated() for b in _tensor_buffers(t)] for t in states]
  out: list[list[memoryview|None]] = [[None] * len(row) for row in bufs]
  by_dev: dict[Any, list[tuple[Buffer, int, memoryview, int]]] = {}
  cpu: list[list[Tensor|None]] = [[None] * len(row) for row in bufs]
  for i, row in enumerate(bufs):
    for j, b in enumerate(row):
      if b._host_mv() is not None or b.device.startswith("NULL"):
        out[i][j] = b.as_memoryview()
      elif _dev_can_batch_copy(dev := Device[b.device]):
        mv = memoryview(bytearray(b.nbytes))
        out[i][j] = mv
        by_dev.setdefault(dev, []).append((b, 0, mv, b.nbytes))
      else:
        cpu[i][j] = Tensor(UOp.from_buffer(b, dtypes.uint8)).to("CPU")
  if by_dev: _run_batch_copy_host(by_dev, to_device=False)
  to_run = [c for row in cpu for c in row if c is not None]
  if to_run: Tensor.realize(*to_run)
  return [[memoryview(bytearray(c._buffer().as_memoryview(allow_zero_copy=True))) if c is not None else out[i][j]  # type: ignore[misc]
           for j, c in enumerate(crow)] for i, crow in enumerate(cpu)]

def _restore_states(states:list[Tensor], snap:list[list[memoryview]], *, by_dev:dict[Any, list[tuple[Buffer, int, memoryview, int]]]|None=None) -> None:
  own = by_dev is None
  if by_dev is None: by_dev = {}
  for t, bufs_mv in zip(states, snap):
    for b, mv in zip(_tensor_buffers(t), bufs_mv):
      b.ensure_allocated()
      if (host := b._host_mv()) is not None:
        if own: b.allocator.dev.synchronize()
        host[:] = mv
      elif _dev_can_batch_copy(dev := Device[b.device]):
        by_dev.setdefault(dev, []).append((b, 0, mv, b.nbytes))
      else:
        b.copy_from(Buffer("NPY", b.nbytes, opaque=mv))
  if own and by_dev: _run_batch_copy_host(by_dev, to_device=True)

def _sync_devices(tensors:Sequence[Tensor]) -> None:
  seen: set[str] = set()
  for t in tensors:
    for b in _tensor_buffers(t):
      if b.device not in seen:
        seen.add(b.device)
        Device[b.device].synchronize()

def _spec_layout(spec:KVCacheSliceSpec, buf:Buffer) -> tuple[int, int, int, int]:
  t = spec.tensor
  shape = spec.shape if spec.shape is not None else tuple(int(x) for x in t.shape)
  ax = spec.seq_axis if spec.seq_axis >= 0 else len(shape) + spec.seq_axis
  assert 0 <= ax < len(shape), f"invalid seq_axis {spec.seq_axis} for shape {shape}"
  assert t.uop.axis is None or t.uop.axis < ax, f"sharding axis {t.uop.axis} must precede seq_axis {ax}"
  pool_len = shape[ax]
  inner_elems = math.prod(shape[ax + 1:]) if ax + 1 < len(shape) else 1
  inner_bytes = inner_elems * t.dtype.itemsize
  slice_stride = pool_len * inner_bytes
  assert slice_stride > 0 and buf.nbytes % slice_stride == 0, f"buffer nbytes {buf.nbytes} not divisible by slice_stride {slice_stride}"
  return buf.nbytes // slice_stride, pool_len, inner_bytes, slice_stride

def _estimate_ram_entry_bytes(kv_specs:Sequence[KVCacheSliceSpec], rec_states:Sequence[Tensor], *, n_tokens:int, n_pages:int) -> int:
  total = 0
  for spec in kv_specs:
    for b in _tensor_buffers(spec.tensor):
      outer, pool_len, inner_bytes, _ = _spec_layout(spec, b)
      if spec.elems_per_page > 0:
        total += outer * n_pages * spec.elems_per_page * inner_bytes
      else:
        n_elems = min((n_tokens + spec.token_divisor - 1) // spec.token_divisor, pool_len) if n_tokens > 0 else 0
        total += outer * n_elems * inner_bytes
  for t in rec_states:
    for b in _tensor_buffers(t): total += b.nbytes
  return total

def _read_kv_slices(kv_specs:Sequence[KVCacheSliceSpec], *, n_tokens:int, pages:Sequence[int]) -> tuple[list[list[memoryview]], int]:
  if not kv_specs: return [], 0
  _sync_devices([s.tensor for s in kv_specs])
  runs = coalesce_page_runs(pages)
  n_pages = len(pages)
  blobs: list[list[memoryview]] = []
  by_dev: dict[Any, list[tuple[Buffer, int, memoryview, int]]] = {}
  total_bytes = 0
  for spec in kv_specs:
    shard_blobs: list[memoryview] = []
    for b in _tensor_buffers(spec.tensor):
      b.ensure_allocated()
      outer, pool_len, inner_bytes, slice_stride = _spec_layout(spec, b)
      host = b._host_mv()
      is_null = b.device.startswith("NULL")
      batch_dev = None if (host is not None or is_null) else (d if _dev_can_batch_copy(d := Device[b.device]) else None)
      if spec.elems_per_page > 0:
        page_bytes = spec.elems_per_page * inner_bytes
        total_b = outer * n_pages * page_bytes
        mv = memoryview(bytearray(total_b))
        if total_b > 0:
          if host is not None:
            for o in range(outer):
              og, oh = o * slice_stride, o * n_pages * page_bytes
              for p_start, count, l_start in runs:
                rb = count * page_bytes
                mv[oh + l_start * page_bytes:oh + l_start * page_bytes + rb] = host[og + p_start * page_bytes:og + p_start * page_bytes + rb]
          elif batch_dev is not None:
            dev_ops = by_dev.setdefault(batch_dev, [])
            for o in range(outer):
              og, oh = o * slice_stride, o * n_pages * page_bytes
              for p_start, count, l_start in runs:
                rb = count * page_bytes
                dev_ops.append((b, og + p_start * page_bytes, mv[oh + l_start * page_bytes:oh + l_start * page_bytes + rb], rb))
          elif not is_null:
            for o in range(outer):
              og, oh = o * slice_stride, o * n_pages * page_bytes
              for p_start, count, l_start in runs:
                rb = count * page_bytes
                vb = b.view(rb, og + p_start * page_bytes).ensure_allocated()
                Buffer("NPY", rb, opaque=mv[oh + l_start * page_bytes:oh + l_start * page_bytes + rb]).copy_from(vb)
      else:
        n_elems = min((n_tokens + spec.token_divisor - 1) // spec.token_divisor, pool_len) if n_tokens > 0 else 0
        copy_b = n_elems * inner_bytes
        total_b = outer * copy_b
        mv = memoryview(bytearray(total_b))
        if total_b > 0:
          if host is not None:
            for o in range(outer):
              mv[o * copy_b:(o + 1) * copy_b] = host[o * slice_stride:o * slice_stride + copy_b]
          elif batch_dev is not None:
            dev_ops = by_dev.setdefault(batch_dev, [])
            for o in range(outer):
              dev_ops.append((b, o * slice_stride, mv[o * copy_b:(o + 1) * copy_b], copy_b))
          elif not is_null:
            for o in range(outer):
              vb = b.view(copy_b, o * slice_stride).ensure_allocated()
              Buffer("NPY", copy_b, opaque=mv[o * copy_b:(o + 1) * copy_b]).copy_from(vb)
      shard_blobs.append(mv)
      total_bytes += total_b
    blobs.append(shard_blobs)
  if by_dev: _run_batch_copy_host(by_dev, to_device=False)
  return blobs, total_bytes

def _write_kv_slices(kv_specs:Sequence[KVCacheSliceSpec], blobs:Sequence[Sequence[memoryview]], *,
                     entry_tokens:int, entry_pages:int, restore_tokens:int, dst_pages:Sequence[int],
                     by_dev:dict[Any, list[tuple[Buffer, int, memoryview, int]]]|None=None, sync:bool=True) -> None:
  if not kv_specs or not blobs: return
  tensors = [s.tensor for s in kv_specs]
  if sync: _sync_devices(tensors)
  runs = coalesce_page_runs(dst_pages)
  own = by_dev is None
  if by_dev is None: by_dev = {}
  for spec, shard_blobs in zip(kv_specs, blobs):
    for b, mv in zip(_tensor_buffers(spec.tensor), shard_blobs):
      b.ensure_allocated()
      outer, pool_len, inner_bytes, slice_stride = _spec_layout(spec, b)
      host = b._host_mv()
      is_null = b.device.startswith("NULL")
      batch_dev = None if (host is not None or is_null) else (d if _dev_can_batch_copy(d := Device[b.device]) else None)
      if spec.elems_per_page > 0:
        if not runs: continue
        page_bytes = spec.elems_per_page * inner_bytes
        if host is not None:
          for o in range(outer):
            og, oh = o * slice_stride, o * entry_pages * page_bytes
            for p_start, count, l_start in runs:
              rb = count * page_bytes
              host[og + p_start * page_bytes:og + p_start * page_bytes + rb] = mv[oh + l_start * page_bytes:oh + l_start * page_bytes + rb]
        elif batch_dev is not None:
          dev_ops = by_dev.setdefault(batch_dev, [])
          for o in range(outer):
            og, oh = o * slice_stride, o * entry_pages * page_bytes
            for p_start, count, l_start in runs:
              rb = count * page_bytes
              dev_ops.append((b, og + p_start * page_bytes, mv[oh + l_start * page_bytes:oh + l_start * page_bytes + rb], rb))
        elif not is_null:
          for o in range(outer):
            og, oh = o * slice_stride, o * entry_pages * page_bytes
            for p_start, count, l_start in runs:
              rb = count * page_bytes
              vb = b.view(rb, og + p_start * page_bytes).ensure_allocated()
              vb.copy_from(Buffer("NPY", rb, opaque=mv[oh + l_start * page_bytes:oh + l_start * page_bytes + rb]))
      else:
        entry_elems = min((entry_tokens + spec.token_divisor - 1) // spec.token_divisor, pool_len) if entry_tokens > 0 else 0
        rest_elems = min((restore_tokens + spec.token_divisor - 1) // spec.token_divisor, entry_elems) if restore_tokens > 0 else 0
        copy_b = rest_elems * inner_bytes
        entry_stride = entry_elems * inner_bytes
        if copy_b <= 0: continue
        if host is not None:
          for o in range(outer):
            host[o * slice_stride:o * slice_stride + copy_b] = mv[o * entry_stride:o * entry_stride + copy_b]
        elif batch_dev is not None:
          dev_ops = by_dev.setdefault(batch_dev, [])
          for o in range(outer):
            dev_ops.append((b, o * slice_stride, mv[o * entry_stride:o * entry_stride + copy_b], copy_b))
        elif not is_null:
          for o in range(outer):
            vb = b.view(copy_b, o * slice_stride).ensure_allocated()
            vb.copy_from(Buffer("NPY", copy_b, opaque=mv[o * entry_stride:o * entry_stride + copy_b]))
  if own and by_dev: _run_batch_copy_host(by_dev, to_device=True)
  if sync: _sync_devices(tensors)

def _copy_kv_page(kv_specs:Sequence[KVCacheSliceSpec], src_pg:int, dst_pg:int) -> None:
  """Copies a single physical KV/indexer page `src_pg` -> `dst_pg` for copy-on-write tail isolation."""
  if not kv_specs or src_pg == dst_pg: return
  paged = [sp for sp in kv_specs if sp.elems_per_page > 0]
  if not paged: return
  blobs, _ = _read_kv_slices(paged, n_tokens=0, pages=[src_pg])
  _write_kv_slices(paged, blobs, entry_tokens=0, entry_pages=1, restore_tokens=0, dst_pages=[dst_pg])

def _zero_kv_pages(kv_specs:Sequence[KVCacheSliceSpec], pages:Sequence[int], *, seq_axes:tuple[int, ...]=(1,)) -> None:
  """Zeroes specific physical pages in selected KV/indexer tensors (e.g. skipped blk.40 indexer pages before MTP re-arm)."""
  if not kv_specs or not pages: return
  runs = coalesce_page_runs(pages)
  if not runs: return
  specs = [sp for sp in kv_specs if sp.elems_per_page > 0 and sp.seq_axis in seq_axes]
  if not specs: return
  tensors = [sp.tensor for sp in specs]
  _sync_devices(tensors)
  by_dev: dict[Any, list[tuple[Buffer, int, memoryview, int]]] = {}
  z_cache: dict[int, memoryview] = {}
  for spec in specs:
    for b in _tensor_buffers(spec.tensor):
      b.ensure_allocated()
      outer, _, inner_bytes, slice_stride = _spec_layout(spec, b)
      page_bytes = spec.elems_per_page * inner_bytes
      host = b._host_mv()
      is_null = b.device.startswith("NULL")
      batch_dev = None if (host is not None or is_null) else (d if _dev_can_batch_copy(d := Device[b.device]) else None)
      for o in range(outer):
        og = o * slice_stride
        for p_start, count, _ in runs:
          rb = count * page_bytes
          if (zmv := z_cache.get(rb)) is None: zmv = z_cache[rb] = memoryview(bytes(rb))
          off = og + p_start * page_bytes
          if host is not None:
            host[off:off + rb] = zmv
          elif batch_dev is not None:
            by_dev.setdefault(batch_dev, []).append((b, off, zmv, rb))
          elif not is_null:
            vb = b.view(rb, off).ensure_allocated()
            vb.copy_from(Buffer("NPY", rb, opaque=zmv))
  if by_dev: _run_batch_copy_host(by_dev, to_device=True)
  _sync_devices(tensors)

def _cands_dist(cands:np.ndarray, temperature:float=0.0, top_k:int=0, top_p:float=1.0, min_p:float=0.0,
                presence_penalty:float=0.0, repetition_penalty:float=1.0,
                pen_tokens:set[int]|None=None, rep_tokens:set[int]|Sequence[int]|None=None) -> tuple[np.ndarray, np.ndarray]:
  if cands.dtype == np.uint32 and cands.ndim == 2 and cands.shape[0] == 2:
    vals = cands[0].view(np.float32)
    idxs = cands[1].view(np.int32)
  else:
    vals = np.asarray(cands, dtype=np.float32).reshape(-1)
    idxs = np.arange(vals.size, dtype=np.int32)
  valid = np.isfinite(vals) & (vals > -1e37)
  if not np.any(valid):
    bi = int(np.argmax(vals))
    return np.array([int(idxs[bi])], dtype=np.int32), np.array([1.0], dtype=np.float64)
  vals, idxs = vals[valid], idxs[valid]
  if (presence_penalty != 0.0 and pen_tokens) or (repetition_penalty != 1.0 and rep_tokens):
    vals = _apply_penalties_cands(vals, idxs, presence_penalty, repetition_penalty, pen_tokens, rep_tokens)
  if temperature <= 0.0 or top_k == 1 or top_p <= 0.0 or min_p >= 1.0:
    bi = int(np.argmax(vals))
    return np.array([int(idxs[bi])], dtype=np.int32), np.array([1.0], dtype=np.float64)
  max_l = float(vals.max())
  if 0 < top_k < vals.size:
    part = np.argpartition(vals, -top_k)[-top_k:]
    vals, idxs = vals[part], idxs[part]
  if min_p > 0.0:
    keep = vals >= max_l + temperature * math.log(min_p)
    if np.any(keep): vals, idxs = vals[keep], idxs[keep]
  if 0.0 < top_p < 1.0 and vals.size > 1:
    order = np.argsort(vals)[::-1]
    vals, idxs = vals[order], idxs[order]
  probs = np.exp(((vals - max_l) / temperature).astype(np.float64))
  probs_sum = float(probs.sum())
  if probs_sum <= 0.0 or not math.isfinite(probs_sum):
    bi = int(np.argmax(vals))
    return np.array([int(idxs[bi])], dtype=np.int32), np.array([1.0], dtype=np.float64)
  probs /= probs_sum
  if 0.0 < top_p < 1.0 and vals.size > 1:
    cumsum = np.cumsum(probs)
    cut = min(int(np.searchsorted(cumsum, top_p, side="left")) + 1, vals.size)
    idxs, probs = idxs[:cut], probs[:cut]
    probs /= probs.sum()
  return idxs, probs

def _cands_argmax_pen(cands:np.ndarray, presence_penalty:float=0.0, repetition_penalty:float=1.0,
                      pen_tokens:set[int]|None=None, rep_tokens:set[int]|Sequence[int]|None=None) -> int:
  if (presence_penalty == 0.0 or not pen_tokens) and (repetition_penalty == 1.0 or not rep_tokens):
    return _fast_cands_argmax(cands)
  return sample_logits(cands, temperature=0.0, presence_penalty=presence_penalty, repetition_penalty=repetition_penalty,
                       pen_tokens=pen_tokens, rep_tokens=rep_tokens)

def _sample_from_dist(idxs:np.ndarray, probs:np.ndarray, rng:np.random.Generator|None=None) -> int:
  if idxs.size == 1: return int(idxs[0])
  cumsum = np.cumsum(probs)
  r = float(rng.random()) if rng is not None else random.random()
  return int(idxs[min(int(np.searchsorted(cumsum, r, side="right")), idxs.size - 1)])

class _HostToken(int):
  """Zero-copy scalar token ID returned from host-mapped static-batch outputs (avoids per-step CPU Tensor compilation)."""
  dtype = dtypes.int32
  shape: tuple[int, ...] = ()
  def item(self) -> int: return int(self)
  def numel(self) -> int: return 1

class _HostArray:
  """Zero-copy view wrapper for batched host-side candidate arrays (avoids per-step CPU Tensor creation)."""
  __slots__ = ("_arr", "dtype", "shape")
  def __init__(self, arr:np.ndarray, dtype):
    self._arr, self.dtype, self.shape = arr, dtype, arr.shape
  def numpy(self) -> np.ndarray: return self._arr
  def numel(self) -> int: return int(self._arr.size)

_NP_DTYPE_MAP = {dtypes.uint32: np.uint32, dtypes.float32: np.float32, dtypes.int32: np.int32}

def _fast_host_numpy(t:Any, rows:int|None=None) -> np.ndarray:
  """Zero-copy host-mapped read bypassing Tensor._buffer()/contiguous().realize() on AMD/CPU."""
  if isinstance(t, _HostArray): return t._arr[:rows] if rows is not None else t._arr
  sb = t.uop.storage_base
  if (t.uop.is_realized and sb.op is Ops.BUFFER and isinstance(t.device, str)
      and (hmv := sb.buffer._host_mv()) is not None and (np_dt := _NP_DTYPE_MAP.get(t.dtype)) is not None
      and (off := t.uop.contiguous_view_offset()) is not None):
    Device[t.device].synchronize()
    sh = tuple(int(x) for x in t.shape)
    if rows is not None and len(sh) >= 1 and 0 <= rows <= sh[0]: sh = (rows, *sh[1:])
    return np.frombuffer(hmv, dtype=np_dt, count=int(math.prod(sh)), offset=off).reshape(sh).copy()
  arr = t.numpy()
  return arr[:rows] if rows is not None else arr

def _fast_host_int(t:Any) -> int:
  if isinstance(t, int): return int(t)
  sb = t.uop.storage_base
  if (t.uop.is_realized and sb.op is Ops.BUFFER and isinstance(t.device, str)
      and (hmv := sb.buffer._host_mv()) is not None and t.dtype == dtypes.int32
      and (off := t.uop.contiguous_view_offset()) is not None):
    Device[t.device].synchronize()
    return int(hmv[off:off + 4].cast("i")[0])
  return int(t.item())

def _fast_host_ints(ts:Sequence[Any]) -> list[int]:
  """Fast host read of multiple scalar int32 Tensors with a SINGLE Device.synchronize() per device."""
  synced: set[str] = set()
  out: list[int] = []
  for t in ts:
    if isinstance(t, int): out.append(int(t)); continue
    sb = t.uop.storage_base
    if (t.uop.is_realized and sb.op is Ops.BUFFER and isinstance(t.device, str)
        and (hmv := sb.buffer._host_mv()) is not None and t.dtype == dtypes.int32
        and (off := t.uop.contiguous_view_offset()) is not None):
      if t.device not in synced:
        Device[t.device].synchronize()
        synced.add(t.device)
      out.append(int(hmv[off:off + 4].cast("i")[0]))
      continue
    out.append(int(t.item()))
  return out

class _TailSeq:
  """O(1) zero-copy view of base[:n_a] + tail (avoids O(seq_len) history list copying on every MTP verify step)."""
  __slots__ = ("_a", "_b", "_na")
  def __init__(self, a:Sequence[int], n_a:int, b:Sequence[int]): self._a, self._na, self._b = a, n_a, b
  def __len__(self) -> int: return self._na + len(self._b)
  def __getitem__(self, i:int|slice):
    if isinstance(i, slice):
      n = self._na + len(self._b)
      st, sp, step = i.indices(n)
      if step == 1 and sp <= self._na: return self._a[st:sp]
      if step == 1 and st >= self._na: return self._b[st - self._na:sp - self._na]
      return [self[j] for j in range(st, sp, step)]
    if i < 0: i += self._na + len(self._b)
    return self._a[i] if i < self._na else self._b[i - self._na]

def _fast_cands_argmax(cands:np.ndarray) -> int:
  if cands.dtype == np.uint32 and cands.ndim == 2 and cands.shape[0] == 2:
    vals = cands[0].view(np.float32)
    idxs = cands[1].view(np.int32)
  else:
    vals = np.asarray(cands, dtype=np.float32).reshape(-1)
    idxs = np.arange(vals.size, dtype=np.int32)
  bi = int(np.argmax(vals))
  if math.isfinite(float(vals[bi])): return int(idxs[bi])
  valid = np.isfinite(vals) & (vals > -1e37)
  if not np.any(valid): return int(idxs[bi])
  vals, idxs = vals[valid], idxs[valid]
  return int(idxs[int(np.argmax(vals))])

class _ReqSeq:
  """Zero-copy sequence view over `req.ids + req.generated` for O(1) decode token/window access."""
  __slots__ = ("_ids", "_gen", "_n_ids")
  def __init__(self, ids:list[int], gen:list[int]):
    self._ids, self._gen, self._n_ids = ids, gen, len(ids)
  def __len__(self) -> int: return self._n_ids + len(self._gen)
  def __getitem__(self, key):
    if isinstance(key, slice):
      start, stop, step = key.indices(self._n_ids + len(self._gen))
      if step == 1:
        if stop <= self._n_ids: return self._ids[start:stop]
        if start >= self._n_ids: return self._gen[start - self._n_ids:stop - self._n_ids]
        return self._ids[start:] + self._gen[:stop - self._n_ids]
      return [self[i] for i in range(start, stop, step)]
    if key < 0: key += self._n_ids + len(self._gen)
    return self._ids[key] if key < self._n_ids else self._gen[key - self._n_ids]

def _req_tok_at(req:SchedulerRequest, pos:int) -> int:
  n_ids = len(req.ids)
  return req.ids[pos] if pos < n_ids else req.generated[pos - n_ids]

def _realize_ret(x):
  if isinstance(x, (tuple, list)):
    unrealized = [t for t in x if isinstance(t, Tensor) and not t.uop.is_realized]
    if unrealized: Tensor.realize(*unrealized)
  elif isinstance(x, Tensor) and not x.uop.is_realized: x.realize()
  return x

def _prelink_jit(j:Any) -> bool:
  """Pre-links a captured _TinyJit without GPU execution, sharing its configured _scratch_pool."""
  if not isinstance(j, _TinyJit) or j.captured is None or j._linked is not None: return False
  linear, expected, held, _ = j.captured.src
  n_in = max((u.arg.slot for u in expected.toposort() if u.op is Ops.EXTERN and u.arg.name is None), default=-1) + 1
  for u in linear.toposort():
    if u.op is Ops.EXTERN and u.arg.name is None:
      idx = u.arg.slot - n_in
      if not (0 <= idx < len(held.src)) or held.src[idx].as_extern(u.arg.slot) is not u:
        return False
  j._linked = link_linear(linear, [UOp(Ops.NOOP)] * n_in + list(held.src), scratch_pool=j._scratch_pool)
  return True

class _DraftVocabWindow:
  """64-token sliding window for lossless CJK/high-ID auto-fallback (fast sliced draft vocab <-> full vocab)."""
  def __init__(self, draft_vocab:int, window:int=64, hi_thresh:int=4, lo_thresh:int=2):
    self.draft_vocab = int(draft_vocab)
    self.window = int(window)
    self.hi_thresh, self.lo_thresh = int(hi_thresh), int(lo_thresh)
    self.buf: collections.deque[int] = collections.deque(maxlen=self.window)
    self.hi_cnt: int = 0
    self.use_full: bool = False

  def observe(self, toks:Sequence[int]) -> bool:
    if self.draft_vocab <= 0: return False
    for t in toks:
      hi = 1 if int(t) >= self.draft_vocab else 0
      if len(self.buf) == self.window:
        self.hi_cnt -= self.buf[0]
      self.buf.append(hi)
      self.hi_cnt += hi
    if not self.use_full and self.hi_cnt >= self.hi_thresh:
      self.use_full = True
    elif self.use_full and self.hi_cnt < self.lo_thresh:
      self.use_full = False
    return self.use_full

def _unpack_draftn_out(dn_out:Any, n:int, is_greedy:bool, temperature:float) -> tuple[list[int], list[tuple[np.ndarray, np.ndarray]]]:
  if isinstance(dn_out, (tuple, list)) and len(dn_out) == n + 1:
    dn_np = _fast_host_numpy(dn_out[0]).reshape(-1)
    toks = [int(dn_np[j]) for j in range(n)]
    if is_greedy: return toks, []
    dists = [_cands_dist(_fast_host_numpy(dn_out[1 + j]), temperature=temperature, top_k=0, top_p=1.0, min_p=0.0) for j in range(n)]
    return toks, dists
  if isinstance(dn_out, (tuple, list)) and len(dn_out) == 2 and dn_out[1].dtype != dtypes.int32:
    dn_np = _fast_host_numpy(dn_out[0]).reshape(-1)
    toks = [int(dn_np[j]) for j in range(n)]
    if is_greedy: return toks, []
    cn_np = _fast_host_numpy(dn_out[1])
    dists = [_cands_dist(cn_np[j], temperature=temperature, top_k=0, top_p=1.0, min_p=0.0) for j in range(n)]
    return toks, dists
  if isinstance(dn_out, (tuple, list)):
    toks = _fast_host_ints(dn_out[:n])
  else:
    dn_np = _fast_host_numpy(dn_out).reshape(-1)
    toks = [int(dn_np[j]) for j in range(n)]
  if is_greedy: return toks, []
  return toks, [(np.array([t], dtype=np.int32), np.array([1.0], dtype=np.float64)) for t in toks]

def _unpack_draft2_out(d12_out:Any, is_greedy:bool, temperature:float) -> tuple[list[int], list[tuple[np.ndarray, np.ndarray]]]:
  return _unpack_draftn_out(d12_out, 2, is_greedy, temperature)

class MTPBundle:
  def __init__(self, max_draft:int, draft_jits:dict[int, _TinyJit], draft_chain_jit:_TinyJit|None,
               verify_jits:dict[int, _TinyJit], rollback_jits:dict[int, _TinyJit],
               sync_pending_jits:dict[int, _TinyJit], tok_dev:str,
               draft2_jits:dict[int, _TinyJit]|None=None,
               draft_vocab:int=0,
               draft_full_jits:dict[int, _TinyJit]|None=None,
               draft_chain_full_jit:_TinyJit|None=None,
               draft2_full_jits:dict[int, _TinyJit]|None=None,
               draft2_stochastic:bool=False,
               deferred_rollback:bool=False,
               draft3_jits:dict[int, _TinyJit]|None=None,
               draft3_full_jits:dict[int, _TinyJit]|None=None):
    self.max_draft = max_draft
    self.draft_jits = draft_jits
    self.draft_chain_jit = draft_chain_jit
    self.draft2_jits = draft2_jits
    self.draft3_jits = draft3_jits
    self.verify_jits = verify_jits
    self.rollback_jits = rollback_jits
    self.sync_pending_jits = sync_pending_jits
    self.tok_dev = tok_dev
    self.draft_vocab = int(draft_vocab)
    self.draft_full_jits = draft_full_jits
    self.draft_chain_full_jit = draft_chain_full_jit
    self.draft2_full_jits = draft2_full_jits
    self.draft3_full_jits = draft3_full_jits
    self.draft2_stochastic = bool(draft2_stochastic)
    self.deferred_rollback = bool(deferred_rollback)

  @property
  def has_full_vocab_fallback(self) -> bool:
    return self.draft_vocab > 0 and self.draft_full_jits is not None

class _AdaptiveMTP:
  """Expected-throughput adaptive MTP depth controller (d=1 .. max_draft).
  Compares E[tok/s | d] = (1 + sum_{m=1..d} prod_{j=1..m} p_j) / t_d."""
  def __init__(self, max_draft:int, enabled:bool=True, cost_ratio:float=0.0, alpha:float=0.25,
               probe_interval:int=16, hyst:float=0.02, default_ratio:float=1.18):
    self.max_draft, self.enabled = max_draft, enabled and max_draft >= 2
    self.cost_ratio, self.alpha, self.probe_interval, self.hyst, self.default_ratio = cost_ratio, alpha, probe_interval, hyst, default_ratio
    self.cur_depth = 1 if self.enabled else max_draft
    n_slots = max(max_draft, 2)
    self.ema_p: list[float] = [0.70 if i == 0 else (0.60 if i == 1 else 0.65) for i in range(n_slots)]
    self.ema_t: list[float] = [0.0] * n_slots
    self.steps, self.probe_cnt = 0, 0

  @property
  def ema_p1(self) -> float: return self.ema_p[0]
  @ema_p1.setter
  def ema_p1(self, v:float) -> None: self.ema_p[0] = v
  @property
  def ema_p2(self) -> float: return self.ema_p[1]
  @ema_p2.setter
  def ema_p2(self, v:float) -> None: self.ema_p[1] = v
  @property
  def ema_t1(self) -> float: return self.ema_t[0]
  @ema_t1.setter
  def ema_t1(self, v:float) -> None: self.ema_t[0] = v
  @property
  def ema_t2(self) -> float: return self.ema_t[1]
  @ema_t2.setter
  def ema_t2(self, v:float) -> None: self.ema_t[1] = v

  def _step_ratio(self, d_lo:int, d_hi:int) -> float:
    if self.cost_ratio > 0.0: return self.cost_ratio
    t_lo, t_hi = self.ema_t[d_lo - 1], self.ema_t[d_hi - 1]
    if t_lo > 0.0 and t_hi > 0.0: return min(max(t_hi / t_lo, 1.05), 1.40)
    return self.default_ratio

  @property
  def ratio(self) -> float:
    return self._step_ratio(1, 2)

  def _expected_toks(self, d:int, optimistic_pos:int=-1) -> float:
    e, prod = 1.0, 1.0
    for i in range(d):
      prod *= 1.0 if i == optimistic_pos else self.ema_p[i]
      e += prod
    return e

  def next_depth(self) -> int:
    if not self.enabled: return self.max_draft
    if self.steps == 0: return 1  # step 0 calibrates t1 and initial p1
    if self.cur_depth < self.max_draft:
      d = self.cur_depth
      e_cur = self._expected_toks(d)
      e_next = self._expected_toks(d + 1)
      r = self._step_ratio(d, d + 1)
      gain = e_next / (e_cur * r)
      max_gain = self._expected_toks(d + 1, optimistic_pos=d) / (e_cur * r)
      self.probe_cnt += 1
      eff_interval = self.probe_interval if d == 1 else max(self.probe_interval // 2, 1)
      if gain > 1.0 + self.hyst or (self.probe_cnt >= eff_interval and max_gain > 1.0 + self.hyst):
        self.cur_depth, self.probe_cnt = d + 1, 0
    return self.cur_depth

  def update(self, depth:int, n_acc:int, dt:float=0.0) -> None:
    if not self.enabled or depth <= 0: return
    self.steps += 1
    a = self.alpha
    for i in range(min(depth, len(self.ema_p))):
      if n_acc >= i:
        self.ema_p[i] = (1.0 - a) * self.ema_p[i] + a * (1.0 if n_acc >= i + 1 else 0.0)
    if dt >= 3e-3:
      ti = min(depth, len(self.ema_t)) - 1
      prev_t = self.ema_t[ti]
      self.ema_t[ti] = dt if (prev_t <= 0.0 or dt < 0.5 * prev_t) else 0.85 * prev_t + 0.15 * min(dt, 2.0 * prev_t)
    while self.cur_depth > 1 and depth >= self.cur_depth and n_acc < self.cur_depth:
      d = self.cur_depth
      gain = self._expected_toks(d) / (self._expected_toks(d - 1) * self._step_ratio(d - 1, d))
      if gain < 1.0 - self.hyst:
        self.cur_depth, self.probe_cnt = d - 1, 0
      else:
        break

def _unpack_batch_draft2_out(d12_out:Any, is_greedy:list[bool], temperatures:list[float]) -> tuple[list[list[int]], list[list[tuple[np.ndarray, np.ndarray]]]]:
  if isinstance(d12_out, (tuple, list)) and len(d12_out) == 2 and d12_out[1].dtype != dtypes.int32:
    d12_np = _fast_host_numpy(d12_out[0]).reshape(-1)
    toks = [[int(d12_np[0]), int(d12_np[2])], [int(d12_np[1]), int(d12_np[3])]]
    if is_greedy[0] and is_greedy[1]: return toks, [[], []]
    c12_np = _fast_host_numpy(d12_out[1])
    dists: list[list[tuple[np.ndarray, np.ndarray]]] = [[], []]
    for bi in range(2):
      if not is_greedy[bi]:
        dists[bi] = [_cands_dist(c12_np[j, bi], temperature=temperatures[bi], top_k=0, top_p=1.0, min_p=0.0) for j in range(2)]
    return toks, dists
  d12_np = _fast_host_numpy(d12_out).reshape(-1)
  toks = [[int(d12_np[0]), int(d12_np[2])], [int(d12_np[1]), int(d12_np[3])]]
  dists = [[] if is_greedy[bi] else [(np.array([t], dtype=np.int32), np.array([1.0], dtype=np.float64)) for t in toks[bi]] for bi in range(2)]
  return toks, dists

class BatchMTPBundle:
  """Batched B=2 (d<=2) and B=3 (d=1) synced-depth MTP JIT bundle (shared paged blk.40 KV + stacked per-slot snapshots)."""
  def __init__(self, max_draft:int, mtp_slots:int, draft_jits:dict[int, _TinyJit], draft_chain_jit:_TinyJit|None,
               verify_jits:dict[int, _TinyJit], tok_dev:str, draft2_jits:dict[int, _TinyJit]|None=None,
               draft_vocab:int=0,
               draft_full_jits:dict[int, _TinyJit]|None=None,
               draft_chain_full_jit:_TinyJit|None=None,
               draft2_full_jits:dict[int, _TinyJit]|None=None,
               draft2_stochastic:bool=False,
               h_stride:int=0,
               b3_draft_jits:dict[int, _TinyJit]|None=None,
               b3_draft_full_jits:dict[int, _TinyJit]|None=None,
               b3_verify_jit:_TinyJit|None=None):
    self.max_draft = max_draft
    self.h_stride = int(h_stride) if h_stride > 0 else (max_draft + 1)
    self.mtp_slots = mtp_slots
    self.draft_jits = draft_jits
    self.draft_chain_jit = draft_chain_jit
    self.draft2_jits = draft2_jits
    self.verify_jits = verify_jits
    self.tok_dev = tok_dev
    self.draft_vocab = int(draft_vocab)
    self.draft_full_jits = draft_full_jits
    self.draft_chain_full_jit = draft_chain_full_jit
    self.draft2_full_jits = draft2_full_jits
    self.draft2_stochastic = bool(draft2_stochastic)
    self.b3_draft_jits = b3_draft_jits
    self.b3_draft_full_jits = b3_draft_full_jits
    self.b3_verify_jit = b3_verify_jit

  @property
  def has_full_vocab_fallback(self) -> bool:
    return self.draft_vocab > 0 and self.draft_full_jits is not None

class _JointAdaptiveMTP:
  """Synced-depth expected-throughput adaptive MTP depth controller for B=2 (d=0 <-> d=1 <-> d=2)."""
  def __init__(self, max_draft:int, enabled:bool=True, cost_ratio:float=0.0, alpha:float=0.25,
               probe_interval:int=16, hyst:float=0.02, default_ratio:float=1.24,
               drop_p1_thresh:float=0.25, min_drop_steps:int=8):
    self.max_draft = max_draft
    self.enabled = enabled and max_draft >= 2
    self.cost_ratio, self.alpha, self.probe_interval, self.hyst, self.default_ratio = cost_ratio, alpha, probe_interval, hyst, default_ratio
    self.drop_p1_thresh, self.min_drop_steps = drop_p1_thresh, min_drop_steps
    self.cur_depth = 1 if self.enabled else max_draft
    self.ema_p1, self.ema_p2 = 0.70, 0.60
    self.ema_t1, self.ema_t2 = 0.0, 0.0
    self.steps, self.probe_cnt = 0, 0
    self.disabled = False

  def reset_pair(self) -> None:
    self.cur_depth = 1 if self.enabled else self.max_draft
    self.ema_p1, self.ema_p2 = 0.70, 0.60
    self.steps, self.probe_cnt = 0, 0
    self.disabled = False

  @property
  def ratio(self) -> float:
    if self.cost_ratio > 0.0: return self.cost_ratio
    if self.ema_t1 > 0.0 and self.ema_t2 > 0.0: return min(max(self.ema_t2 / self.ema_t1, 1.05), 1.45)
    return self.default_ratio

  def next_depth(self) -> int:
    if self.disabled: return 0
    if not self.enabled: return self.max_draft
    if self.steps == 0: return 1
    if self.cur_depth == 1:
      e1, r = 1.0 + self.ema_p1, self.ratio
      gain = (e1 + self.ema_p1 * self.ema_p2) / (e1 * r)
      max_gain = (1.0 + 2.0 * self.ema_p1) / (e1 * r)
      self.probe_cnt += 1
      if gain > 1.0 + self.hyst or (self.probe_cnt >= self.probe_interval and max_gain > 1.0 + self.hyst):
        self.cur_depth, self.probe_cnt = 2, 0
    return self.cur_depth

  def update(self, depth:int, accs:Sequence[int], dt:float=0.0) -> None:
    if depth <= 0 or not accs: return
    self.steps += 1
    a = self.alpha
    p1_obs = sum(1.0 for x in accs if x >= 1) / len(accs)
    self.ema_p1 = (1.0 - a) * self.ema_p1 + a * p1_obs
    if depth >= 2:
      p1_hits = [x for x in accs if x >= 1]
      if p1_hits:
        p2_obs = sum(1.0 for x in p1_hits if x >= 2) / len(p1_hits)
        self.ema_p2 = (1.0 - a) * self.ema_p2 + a * p2_obs
    if dt >= 3e-3:
      if depth == 1:
        self.ema_t1 = dt if (self.ema_t1 <= 0.0 or dt < 0.5 * self.ema_t1) else 0.85 * self.ema_t1 + 0.15 * min(dt, 2.0 * self.ema_t1)
      elif depth >= 2:
        self.ema_t2 = dt if (self.ema_t2 <= 0.0 or dt < 0.5 * self.ema_t2) else 0.85 * self.ema_t2 + 0.15 * min(dt, 2.0 * self.ema_t2)
    if self.enabled and depth >= 2 and any(x < 2 for x in accs):
      e1 = 1.0 + self.ema_p1
      if (e1 + self.ema_p1 * self.ema_p2) / (e1 * self.ratio) < 1.0 - self.hyst:
        self.cur_depth, self.probe_cnt = 1, 0
    if self.enabled and self.drop_p1_thresh > 0.0 and self.steps >= self.min_drop_steps and self.ema_p1 < self.drop_p1_thresh:
      self.disabled = True
      self.cur_depth = 0

MediaSpan = tuple[int, int, int, str]  # (tok_offset, ny, nx, sha256)

def _media_in_prefix(media_spans:tuple[MediaSpan, ...], length:int) -> tuple[MediaSpan, ...]:
  return tuple(sp for sp in media_spans if sp[0] < length)

def _chunk_image_overlaps(start:int, n_toks:int, images:list[tuple[int, Tensor, int, int, str]]) -> list[tuple[int, int, Tensor]]:
  end = start + n_toks
  overlaps: list[tuple[int, int, Tensor]] = []
  for off, emb, ny, nx, _ in images:
    img_end = off + ny * nx
    a, b = max(start, off), min(end, img_end)
    if a < b: overlaps.append((a - start, b - start, emb[:, a - off:b - off, :]))
  overlaps.sort(key=lambda x: x[0])
  return overlaps

_UNSET_POOL: Any = object()

def _clone_jit(src:_TinyJit, fxn:Callable|None=None, buf_map:dict[UOp, UOp]|None=None, scratch_pool:Any=_UNSET_POOL) -> _TinyJit:
  """Clones a captured _TinyJit, remapping buffers in `buf_map` and allocating fresh output buffers."""
  assert src.captured is not None, "cannot clone an uncaptured TinyJit"
  linear, expected, held, ret = src.captured.src
  sub: dict[UOp, UOp] = dict(buf_map or {})
  if buf_map:
    by_buf = {k.buffer: v for k, v in buf_map.items() if k.op is Ops.BUFFER}
    for b in held.src:
      if b.op is Ops.BUFFER and b not in sub and b.buffer in by_buf: sub[b] = by_buf[b.buffer]
  held_set = set(held.src)
  for u in ret.toposort():
    if u.op is Ops.BUFFER and u in held_set and u not in sub:
      opts = u.buffer.options if not isinstance(u.device, tuple) else None
      sub[u] = UOp.new_buffer(u.device, u.max_numel(), u.dtype, options=opts)
  new_held = UOp.sink(*(sub.get(b, b) for b in held.src))
  new_ret = ret.substitute(sub, walk=True) if sub else ret
  cloned = _TinyJit(fxn if fxn is not None else src.fxn, captured=UOp.sink(linear, expected, new_held, new_ret, arg=src.captured.arg), prune=src.prune)
  cloned._scratch_pool = src._scratch_pool if scratch_pool is _UNSET_POOL else scratch_pool
  cloned.cnt = 2
  return cloned

def _clone_slot_jits(src:LLMRunner, dst:LLMRunner) -> bool:
  """Clones all captured JITs from `src` slot runner to `dst` slot runner by remapping per-slot cache buffers."""
  if not src._cache_tensors or len(src._cache_tensors) != len(dst._cache_tensors): return False
  buf_map: dict[UOp, UOp] = {}
  for a, b in zip(src._cache_tensors, dst._cache_tensors):
    ba, bb = a.uop.storage_base, b.uop.storage_base
    if ba.op is not Ops.BUFFER or bb.op is not Ops.BUFFER or ba.shape != bb.shape or ba.dtype != bb.dtype or ba.device != bb.device:
      return False
    buf_map[ba] = bb
  for cs, sj in src.jits.items():
    if sj.captured is not None and cs in dst.jits and dst.jits[cs].captured is None:
      dst.jits[cs] = _clone_jit(sj, fxn=dst.jits[cs].fxn, buf_map=buf_map)
  for cs, mb_list in src._pipe_stage_jits.items():
    if mb_list and all(sj.captured is not None for sj in mb_list[0]):
      dst_fxns = dst._pipe_stage_fxns or [None] * len(mb_list[0])
      dst._pipe_stage_jits[cs] = [
        [_clone_jit(sj, fxn=fn, buf_map=buf_map, scratch_pool=dst._pipe_scratch_pool(s)) for sj, fn in zip(mb_list[0], dst_fxns)]
        for s in range(len(mb_list))
      ]
  for cs, pj_list in src._pipe_jits.items():
    if pj_list and pj_list[0].captured is not None:
      dst_fn = dst.jits[cs].fxn if cs in dst.jits else None
      dst._pipe_jits[cs] = [_clone_jit(pj_list[0], fxn=dst_fn, buf_map=buf_map, scratch_pool=dst._pipe_scratch_pool(s))
                            for s in range(len(pj_list))]
  if src.mtp is not None and dst.mtp is not None:
    sm, dm = src.mtp, dst.mtp
    for k, sj in sm.draft_jits.items():
      if sj.captured is not None and k in dm.draft_jits and dm.draft_jits[k].captured is None:
        dm.draft_jits[k] = _clone_jit(sj, fxn=dm.draft_jits[k].fxn, buf_map=buf_map)
    if sm.draft_chain_jit is not None and sm.draft_chain_jit.captured is not None and dm.draft_chain_jit is not None and dm.draft_chain_jit.captured is None:
      dm.draft_chain_jit = _clone_jit(sm.draft_chain_jit, fxn=dm.draft_chain_jit.fxn, buf_map=buf_map)
    if sm.draft2_jits is not None and dm.draft2_jits is not None:
      for k, sj in sm.draft2_jits.items():
        if sj.captured is not None and k in dm.draft2_jits and dm.draft2_jits[k].captured is None:
          dm.draft2_jits[k] = _clone_jit(sj, fxn=dm.draft2_jits[k].fxn, buf_map=buf_map)
    if sm.draft_full_jits is not None and dm.draft_full_jits is not None:
      for k, sj in sm.draft_full_jits.items():
        if sj.captured is not None and k in dm.draft_full_jits and dm.draft_full_jits[k].captured is None:
          dm.draft_full_jits[k] = _clone_jit(sj, fxn=dm.draft_full_jits[k].fxn, buf_map=buf_map)
    if sm.draft_chain_full_jit is not None and sm.draft_chain_full_jit.captured is not None and dm.draft_chain_full_jit is not None and dm.draft_chain_full_jit.captured is None:
      dm.draft_chain_full_jit = _clone_jit(sm.draft_chain_full_jit, fxn=dm.draft_chain_full_jit.fxn, buf_map=buf_map)
    if sm.draft2_full_jits is not None and dm.draft2_full_jits is not None:
      for k, sj in sm.draft2_full_jits.items():
        if sj.captured is not None and k in dm.draft2_full_jits and dm.draft2_full_jits[k].captured is None:
          dm.draft2_full_jits[k] = _clone_jit(sj, fxn=dm.draft2_full_jits[k].fxn, buf_map=buf_map)
    if sm.draft3_jits is not None and dm.draft3_jits is not None:
      for k, sj in sm.draft3_jits.items():
        if sj.captured is not None and k in dm.draft3_jits and dm.draft3_jits[k].captured is None:
          dm.draft3_jits[k] = _clone_jit(sj, fxn=dm.draft3_jits[k].fxn, buf_map=buf_map)
    if sm.draft3_full_jits is not None and dm.draft3_full_jits is not None:
      for k, sj in sm.draft3_full_jits.items():
        if sj.captured is not None and k in dm.draft3_full_jits and dm.draft3_full_jits[k].captured is None:
          dm.draft3_full_jits[k] = _clone_jit(sj, fxn=dm.draft3_full_jits[k].fxn, buf_map=buf_map)
    for k, sj in sm.verify_jits.items():
      if sj.captured is not None and k in dm.verify_jits and dm.verify_jits[k].captured is None:
        dm.verify_jits[k] = _clone_jit(sj, fxn=dm.verify_jits[k].fxn, buf_map=buf_map)
    for k, sj in sm.rollback_jits.items():
      if sj.captured is not None and k in dm.rollback_jits and dm.rollback_jits[k].captured is None:
        dm.rollback_jits[k] = _clone_jit(sj, fxn=dm.rollback_jits[k].fxn, buf_map=buf_map)
    for k, sj in sm.sync_pending_jits.items():
      if sj.captured is not None and k in dm.sync_pending_jits and dm.sync_pending_jits[k].captured is None:
        dm.sync_pending_jits[k] = _clone_jit(sj, fxn=dm.sync_pending_jits[k].fxn, buf_map=buf_map)
  return True

def _clone_mtp_bundle(src:MTPBundle, buf_map:dict[UOp, UOp]) -> MTPBundle:
  return MTPBundle(
    src.max_draft,
    {k: _clone_jit(j, buf_map=buf_map) for k, j in src.draft_jits.items() if j.captured is not None},
    _clone_jit(src.draft_chain_jit, buf_map=buf_map) if (src.draft_chain_jit is not None and src.draft_chain_jit.captured is not None) else None,
    {k: _clone_jit(j, buf_map=buf_map) for k, j in src.verify_jits.items() if j.captured is not None},
    {k: _clone_jit(j, buf_map=buf_map) for k, j in src.rollback_jits.items() if j.captured is not None},
    {k: _clone_jit(j, buf_map=buf_map) for k, j in src.sync_pending_jits.items() if j.captured is not None},
    src.tok_dev,
    draft2_jits=({k: _clone_jit(j, buf_map=buf_map) for k, j in src.draft2_jits.items() if j.captured is not None}
                 if src.draft2_jits is not None else None),
    draft_vocab=src.draft_vocab,
    draft_full_jits=({k: _clone_jit(j, buf_map=buf_map) for k, j in src.draft_full_jits.items() if j.captured is not None}
                     if src.draft_full_jits is not None else None),
    draft_chain_full_jit=(_clone_jit(src.draft_chain_full_jit, buf_map=buf_map)
                          if (src.draft_chain_full_jit is not None and src.draft_chain_full_jit.captured is not None) else None),
    draft2_full_jits=({k: _clone_jit(j, buf_map=buf_map) for k, j in src.draft2_full_jits.items() if j.captured is not None}
                      if src.draft2_full_jits is not None else None),
    draft3_jits=({k: _clone_jit(j, buf_map=buf_map) for k, j in src.draft3_jits.items() if j.captured is not None}
                 if src.draft3_jits is not None else None),
    draft3_full_jits=({k: _clone_jit(j, buf_map=buf_map) for k, j in src.draft3_full_jits.items() if j.captured is not None}
                      if src.draft3_full_jits is not None else None),
    draft2_stochastic=src.draft2_stochastic,
    deferred_rollback=src.deferred_rollback,
  )

class LLMRunner:
  def __init__(self, jits:dict[int, _TinyJit], weights:dict[str, Tensor], max_context:int, sw:int=0, ring:int=0, recurrent:bool=False,
               caches:list[Tensor]|None=None, ple_writes:list[Callable]|None=None, spec_jit:_TinyJit|None=None, n_draft:int=0, vocab_size:int=0,
               recurrent_states:list[Tensor]|None=None, max_checkpoints:int|None=None,
               pipe_stages:int=1, pipe_out_dev:str|None=None, pipe_stage_fxns:list[Callable]|None=None, mtp:MTPBundle|None=None,
               slot_runners:list[LLMRunner]|None=None, batch_decode_jits:dict[tuple[int, ...], _TinyJit]|None=None,
               batch_decode_factory:Callable[[tuple[int, ...]], _TinyJit]|None=None, max_batch_decode:int=4,
               embed_toks_fn:Callable|None=None, embd_stage0_fxn:Callable|None=None,
               embd_step_fxn:Callable|None=None, set_mrope_fn:Callable|None=None, vision_kernels:tuple[Callable, Callable]|None=None,
               pipe_stage_jits:dict[int, list[list[_TinyJit]]]|None=None, pipe_jits:dict[int, list[_TinyJit]]|None=None,
               share_slot_jits:bool=False,
               static_batch_jits:dict[int, _TinyJit]|None=None, page_manager:PageManager|None=None, max_pages:int=0,
               sync_slot_bt_fn:Callable[[int, list[int]], None]|None=None, batch_ple_writes:list[Callable]|None=None,
               slot_idx:int=0, prefill_chunk:int|None=None, kv_cache_specs:Sequence[KVCacheSliceSpec]|None=None,
               batch_mtp:BatchMTPBundle|None=None,
               mtp_kv_cache_specs:Sequence[KVCacheSliceSpec]|None=None, n_mtp_rec_states:int=0,
               embed_toks_jits:dict[int, _TinyJit]|None=None,
               embd_stage0_jits:dict[int, list[_TinyJit]]|None=None,
               embd_step_jits:dict[int, _TinyJit]|None=None):
    assert 1 in jits, "jits must include decode bucket 1"
    self.jits, self.weights, self.max_context = jits, weights, max_context
    self.sw, self.ring, self.recurrent = sw, ring, recurrent
    self._slot_runners: list[LLMRunner]|None = list(slot_runners) if slot_runners is not None else None
    self.n_slots: int = len(self._slot_runners) if self._slot_runners is not None else 1
    self.batch_decode_jits: dict[tuple[int, ...], _TinyJit] = dict(batch_decode_jits or {})
    self._batch_decode_factory = batch_decode_factory
    self.max_batch_decode: int = max_batch_decode
    self._batch_tok_bufs: dict[int, Tensor] = {}
    self._temp_bufs: dict[int, Tensor] = {}
    self._temp_pf_buf: Tensor|None = None
    self._cache_tensors = list(caches or [])
    self._caches = [t.uop for t in self._cache_tensors]
    self._recurrent_states = list(recurrent_states) if recurrent_states is not None else None
    self._max_checkpoints = getenv("MAX_CHECKPOINTS", 6) if max_checkpoints is None else max_checkpoints
    self._checkpoints: list[tuple[list[int], tuple[MediaSpan, ...], list[list[memoryview]]]] = []
    self._tok1_buf: Tensor|None = None
    self._pipe_stage_fxns = list(pipe_stage_fxns) if pipe_stage_fxns is not None and len(pipe_stage_fxns) >= 2 else None
    self._pipe_stages = len(self._pipe_stage_fxns) if self._pipe_stage_fxns is not None else pipe_stages
    self._pipe_out_dev = pipe_out_dev
    self._pipe_jits: dict[int, list[_TinyJit]] = dict(pipe_jits or {})
    self._pipe_stage_jits: dict[int, list[list[_TinyJit]]] = dict(pipe_stage_jits or {})
    self._share_slot_jits: bool = share_slot_jits
    self._pipe_inp_bufs: dict[int, list[Buffer]] = {}
    self._embed_toks_fn = embed_toks_fn
    self._embd_stage0_fxn = embd_stage0_fxn
    self._embd_step_fxn = embd_step_fxn
    self._set_mrope_fn = set_mrope_fn
    self.vision_kernels = vision_kernels
    self._mrope_dirty = False
    self._embed_toks_jits: dict[int, _TinyJit] = dict(embed_toks_jits or {})
    self._embd_stage0_jits: dict[int, list[_TinyJit]] = dict(embd_stage0_jits or {})
    self._embd_step_jits: dict[int, _TinyJit] = dict(embd_step_jits or {})
    self.ple_writes, self.spec_jit, self.n_draft, self.vocab_size = ple_writes or [], spec_jit, n_draft, vocab_size
    self._buckets = sorted(cs for cs in jits if cs > 1)
    self._cached_tokens: list[int] = []
    self._cached_media: tuple[MediaSpan, ...] = ()
    self._ring_hwm = 0
    self.mtp = mtp
    self.batch_mtp: BatchMTPBundle|None = batch_mtp
    self._mtp_tok_bufs: dict[int, Tensor] = {}
    self.mtp_stats: dict[str, int] = {"steps": 0, "drafts": 0, "accepted": 0, "tokens": 0, "depth1": 0, "depth2": 0, "depth3": 0, "full_vocab_steps": 0}
    self._bmtp_tok_bufs: dict[int, Tensor] = {}
    self._bmtp_hidx_bufs: dict[int, Tensor] = {}
    self._bmtp_sid_bufs: dict[int, Tensor] = {}
    self._bmtp_pos_bufs: dict[int, Tensor] = {}
    self._bmtp_pos2_bufs: dict[int, Tensor] = {}
    self._bmtp_bt_bufs: dict[int, Tensor] = {}
    self._bmtp_bt2_bufs: dict[int, Tensor] = {}
    self._bmtp_temp_bufs: dict[int, Tensor] = {}
    self._bmtp_bt_last: dict[int, tuple[int, tuple[int, ...]]] = {}
    self._bmtp_bt2_last: dict[int, tuple[int, tuple[int, ...]]] = {}
    self._bmtp3_bt_bufs: dict[int, Tensor] = {}
    self._bmtp3_bt_last: dict[int, tuple[int, tuple[int, ...]]] = {}
    self._bmtp3_vbt_bufs: dict[int, Tensor] = {}
    self._bmtp3_vbt_last: dict[int, tuple[int, tuple[int, ...]]] = {}
    self._bmtp_sid_last: dict[int, tuple[int, ...]] = {}
    self._bmtp_temp_last: dict[int, tuple[float, ...]] = {}
    self._v_start_pos2 = UOp.variable("start_pos2", 0, max(max_context - 1, 1))
    self._v_start_pos3 = UOp.variable("start_pos3", 0, max(max_context - 1, 1))
    self.static_batch_jits: dict[int, _TinyJit] = dict(static_batch_jits or {})
    self.page_manager: PageManager|None = page_manager
    self.max_pages: int = max_pages
    self._sync_slot_bt_fn = sync_slot_bt_fn
    self.batch_ple_writes: list[Callable] = list(batch_ple_writes or [])
    self._kv_cache_specs: list[KVCacheSliceSpec] = list(kv_cache_specs or [])
    self._mtp_kv_cache_specs: list[KVCacheSliceSpec] = list(mtp_kv_cache_specs or [])
    self._n_mtp_rec_states: int = max(0, int(n_mtp_rec_states))
    self._slot_idx: int = slot_idx
    self._sb_tok_bufs: dict[int, Tensor] = {}
    self._sb_sid_bufs: dict[int, Tensor] = {}
    self._sb_pos_bufs: dict[int, Tensor] = {}
    self._sb_bt_bufs: dict[int, Tensor] = {}
    self._sb_temp_bufs: dict[int, Tensor] = {}
    self._sb_bt_last: dict[int, tuple[int, tuple[int, ...]]] = {}
    self._sb_sid_last: dict[int, tuple[int, ...]] = {}
    self._sb_temp_last: dict[int, tuple[float, ...]] = {}
    self._v_start_pos = UOp.variable("start_pos", 0, max(max_context - 1, 1))
    self._v_start_pos2 = UOp.variable("start_pos2", 0, max(max_context - 1, 1))
    self._v_rec_slot = UOp.variable("rec_slot", 0, mtp.max_draft) if (mtp is not None and mtp.deferred_rollback) else None
    self._mtp_rec_slot: int = 0
    self.is_sharded: bool = any(isinstance(w.device, tuple) for w in weights.values()) or (
      self._slot_runners is not None and any(getattr(sr, "is_sharded", False) for sr in self._slot_runners))
    self.prefill_chunk: int = int(prefill_chunk) if prefill_chunk is not None else (256 if self.is_sharded else 512)
    # Share anonymous scratch allocations across all mutually-exclusive JITs (prefill, decode, multimodal, MTP, static batch)
    # and across all slot runners. Overlapped pipeline microbatches keep each concurrent microbatch index s isolated in its own pool.
    self._prefill_scratch_pool: dict = {}
    self._pipe_stage_scratch_pools: dict[int, dict] = {0: self._prefill_scratch_pool}
    self._embed_toks_scratch_pool: dict = {}
    def _bind_pool(j:Any, pool:dict) -> None:
      if isinstance(j, _TinyJit): j._scratch_pool = pool
    def _bind_mtp_pool(bundle:MTPBundle|BatchMTPBundle|None, pool:dict) -> None:
      if bundle is None: return
      for grp in (bundle.verify_jits, getattr(bundle, "draft3_jits", None) or {}, bundle.draft2_jits or {}, bundle.draft_jits,
                  getattr(bundle, "draft3_full_jits", None) or {}, bundle.draft2_full_jits or {}, bundle.draft_full_jits or {},
                  getattr(bundle, "b3_draft_jits", None) or {}, getattr(bundle, "b3_draft_full_jits", None) or {},
                  getattr(bundle, "rollback_jits", None) or {}, getattr(bundle, "sync_pending_jits", None) or {}):
        for j in grp.values(): _bind_pool(j, pool)
      _bind_pool(bundle.draft_chain_jit, pool)
      _bind_pool(bundle.draft_chain_full_jit, pool)
      _bind_pool(getattr(bundle, "b3_verify_jit", None), pool)
    targets = self._slot_runners if self._slot_runners is not None else [self]
    for sr in targets:
      sr._prefill_scratch_pool = self._prefill_scratch_pool
      sr._pipe_stage_scratch_pools = self._pipe_stage_scratch_pools
      sr._embed_toks_scratch_pool = self._embed_toks_scratch_pool
      for j in sr.jits.values(): _bind_pool(j, self._prefill_scratch_pool)
      for mb_list in sr._pipe_stage_jits.values():
        for s, st_jits in enumerate(mb_list):
          sp = sr._pipe_scratch_pool(s)
          for sj in st_jits: _bind_pool(sj, sp)
      for pj_list in sr._pipe_jits.values():
        for s, pj in enumerate(pj_list): _bind_pool(pj, sr._pipe_scratch_pool(s))
      for j in sr._embd_step_jits.values(): _bind_pool(j, self._prefill_scratch_pool)
      for es0_list in sr._embd_stage0_jits.values():
        for s, es0 in enumerate(es0_list): _bind_pool(es0, sr._pipe_scratch_pool(s))
      for j in sr._embed_toks_jits.values(): _bind_pool(j, self._embed_toks_scratch_pool)
      _bind_mtp_pool(sr.mtp, self._prefill_scratch_pool)
    for j in self.static_batch_jits.values(): _bind_pool(j, self._prefill_scratch_pool)
    for j in self.batch_decode_jits.values(): _bind_pool(j, self._prefill_scratch_pool)
    _bind_mtp_pool(self.batch_mtp, self._prefill_scratch_pool)

  @property
  def slot_runners(self) -> list[LLMRunner]:
    return self._slot_runners if self._slot_runners is not None else [self]

  @property
  def caches(self) -> list[UOp]:
    if self._slot_runners is not None:
      return [t.uop for sr in self._slot_runners for t in sr._cache_tensors] + self._caches
    return self._caches if self._caches else [t.uop for name, t in get_state_dict(self).items() if "cache_" in name or "_state" in name]

  def _static_bucket_for(self, b:int) -> int|None:
    if not self.static_batch_jits or b < 1 or b > self.max_batch_decode: return None
    if b in self.static_batch_jits: return b
    for k in sorted(self.static_batch_jits):
      if k >= b: return k
    return None

  def get_batch_decode_jit(self, slot_ids:tuple[int, ...]) -> _TinyJit|None:
    if self.static_batch_jits:
      if (bk := self._static_bucket_for(len(slot_ids))) is not None: return self.static_batch_jits[bk]
      return None
    if len(slot_ids) < 2 or len(slot_ids) > self.max_batch_decode: return None
    if (bj := self.batch_decode_jits.get(slot_ids)) is not None: return bj
    if self._batch_decode_factory is not None:
      bj = self._batch_decode_factory(slot_ids)
      self.batch_decode_jits[slot_ids] = bj
      return bj
    return None

  def _ensure_slot_pages(self, end_pos:int) -> None:
    if self.page_manager is None: return
    self.page_manager.allocate_for_range(self._slot_idx, 0, max(end_pos, 1))
    if self._sync_slot_bt_fn is not None:
      self._sync_slot_bt_fn(self._slot_idx, self.page_manager.get_block_table(self._slot_idx))

  def _get_recurrent_states(self) -> list[Tensor]:
    if self._recurrent_states is not None: return self._recurrent_states
    if not self.recurrent: return []
    # Recurrent state buffers (GDN conv/rec states, PLE conv states) are float32 3D/4D with batch=1; KV/indexer caches are f16 and PLE rows are u8.
    states = [t for t in self._cache_tensors if t.dtype == dtypes.float32 and t.ndim in (3, 4) and t.shape[0] == 1]
    if not states: states = [t for name, t in get_state_dict(self).items() if "_state" in name]
    return states

  def _flush_mtp_rollback(self):
    """Materializes any pending deferred MTP rollback into main recurrent state buffers before non-MTP ops."""
    if self._mtp_rec_slot > 0 and self.mtp is not None:
      rb_slot = self._mtp_rec_slot - 1
      self._mtp_rec_slot = 0
      self.mtp.rollback_jits[rb_slot]()

  def _flush_slot_rollbacks(self, slot_ids:Sequence[int]):
    if self._slot_runners is not None:
      for s in slot_ids:
        if 0 <= s < len(self._slot_runners): self._slot_runners[s]._flush_mtp_rollback()
    else:
      self._flush_mtp_rollback()

  def _save_checkpoint(self, tokens_snapshot:list[int], media_spans:tuple[MediaSpan, ...]=()) -> None:
    self._flush_mtp_rollback()
    if not self.recurrent or self._max_checkpoints <= 0 or not tokens_snapshot: return
    states = self._get_recurrent_states()
    if not states: return
    m_pref = _media_in_prefix(media_spans, len(tokens_snapshot))
    if self._checkpoints and self._checkpoints[-1][0] == tokens_snapshot and self._checkpoints[-1][1] == m_pref: return
    self._checkpoints.append((list(tokens_snapshot), m_pref, _snapshot_states(states)))
    # Spaced retention: protect the newest 2 checkpoints and thin the most redundant older interior/earliest
    # checkpoint (smallest log-distance span from the tip) so multi-turn slots keep COW/rewind anchors across
    # history instead of bunching all checkpoints inside the last 3 turns.
    while len(self._checkpoints) > self._max_checkpoints:
      if self._max_checkpoints <= 2:
        self._checkpoints.pop(0)
        continue
      tip = len(self._checkpoints[-1][0])
      lens = [len(cp[0]) for cp in self._checkpoints]
      best_i, best_cost = 0, float("inf")
      for i in range(len(self._checkpoints) - 2):
        hi_d = math.log2(max(tip - (lens[i - 1] if i > 0 else 0), 512))
        lo_d = math.log2(max(tip - lens[i + 1], 512))
        if (cost := hi_d - lo_d) < best_cost:
          best_cost, best_i = cost, i
      self._checkpoints.pop(best_i)

  def _find_recurrent_match(self, tokens:list[int], media_spans:tuple[MediaSpan, ...]=(), max_len:int|None=None) -> tuple[int, list[list[memoryview]]|None]:
    limit = len(tokens) - 1 if max_len is None else min(max_len, len(tokens))
    if self.page_manager is not None:
      limit = min(limit, len(self.page_manager.get_block_table(self._slot_idx)) * self.page_manager.page_size)
    if limit <= 0: return 0, None
    best_len, best_snap = 0, None
    cl_cur = len(self._cached_tokens)
    if (cl_cur and cl_cur <= limit and tokens[:cl_cur] == self._cached_tokens
        and _media_in_prefix(media_spans, cl_cur) == self._cached_media):
      best_len = cl_cur
    hwm = max(self._ring_hwm, cl_cur)
    for cp_toks, cp_media, cp_snap in self._checkpoints:
      clen = len(cp_toks)
      if best_len < clen <= limit and tokens[:clen] == cp_toks and _media_in_prefix(media_spans, clen) == cp_media:
        if not self.ring or hwm <= self.ring or hwm - clen <= self.ring - self.sw + 1:
          best_len, best_snap = clen, cp_snap
    return best_len, best_snap

  @staticmethod
  def _prefill_cu_ctx(cs:int):
    if cs >= 64 and (pf_cu := (v.value if (v := ContextVar._cache.get("AMD_PREFILL_CU_MASK")) is not None else getenv("AMD_PREFILL_CU_MASK", 0))):
      return Context(AMD_CU_MASK=pf_cu)
    return contextlib.nullcontext()

  def __call__(self, tokens:Tensor, start_pos:tuple[int|UOp, ...], temperature:Tensor) -> Tensor:
    cs = int(tokens.max_shape[1])
    with self._prefill_cu_ctx(cs):
      return self.jits[cs](tokens.contiguous(), temperature, *start_pos)

  def _pipe_overlap_cs(self, chunk_size:int, remaining:int|None=None) -> int|None:
    if not PIPE_OVERLAP.value or self._pipe_stages < 2 or not self._caches: return None
    rem = self.max_context - 1 if remaining is None else min(remaining, self.max_context - 1)
    use_stages = self._pipe_stage_fxns is not None or bool(self._pipe_stage_jits)
    cs_256_max = int(PIPE_OVERLAP_256_MAX.value)
    order = (256, 512) if (cs_256_max > 0 and rem <= cs_256_max) else (512, 256)
    for cs in order:
      if cs <= chunk_size and cs in self._buckets:
        if use_stages:
          if (cs in self._pipe_stage_jits or self._pipe_stage_fxns is not None) and rem >= cs + 1: return cs
        else:
          if rem >= 2 * cs and (cs in self._pipe_jits or self.jits[cs].fxn is not None): return cs
    return None

  def _pipe_scratch_pool(self, slot_idx:int) -> dict:
    return self._pipe_stage_scratch_pools.setdefault(slot_idx, {})

  @staticmethod
  def _sync_pipe_stage_clones(stage_slots:list[list[_TinyJit]]) -> None:
    src = stage_slots[0]
    if not all(sj.captured is not None for sj in src): return
    for s in range(1, len(stage_slots)):
      if all(sj.captured is None for sj in stage_slots[s]):
        stage_slots[s] = [_clone_jit(sj, fxn=dst.fxn, scratch_pool=dst._scratch_pool) for sj, dst in zip(src, stage_slots[s])]

  @staticmethod
  def _sync_single_slot_clones(slots:list[_TinyJit]) -> None:
    if slots[0].captured is None: return
    for s in range(1, len(slots)):
      if slots[s].captured is None:
        slots[s] = _clone_jit(slots[0], fxn=slots[s].fxn, scratch_pool=slots[s]._scratch_pool)

  def _get_pipe_jits(self, cs:int) -> list[_TinyJit]:
    if cs not in self._pipe_jits:
      n_slots = min(self._pipe_stages, 3)
      fxn = self.jits[cs].fxn
      assert fxn is not None
      pjs = [self.jits[cs], *(TinyJit(fxn) for _ in range(n_slots - 1))]
      for s, pj in enumerate(pjs): pj._scratch_pool = self._pipe_scratch_pool(s)
      self._pipe_jits[cs] = pjs
    return self._pipe_jits[cs]

  def _get_pipe_stage_jits(self, cs:int) -> list[list[_TinyJit]]:
    if cs not in self._pipe_stage_jits:
      assert self._pipe_stage_fxns is not None
      n_slots = min(self._pipe_stages, 3)
      mb_list: list[list[_TinyJit]] = []
      for s in range(n_slots):
        sp = self._pipe_scratch_pool(s)
        st_jits = [TinyJit(fn) for fn in self._pipe_stage_fxns]
        for sj in st_jits: sj._scratch_pool = sp
        mb_list.append(st_jits)
      self._pipe_stage_jits[cs] = mb_list
    return self._pipe_stage_jits[cs]

  def _get_embd_stage0_jits(self, cs:int) -> list[_TinyJit]:
    if cs not in self._embd_stage0_jits:
      assert self._embd_stage0_fxn is not None
      n_slots = min(self._pipe_stages, 3)
      es0_list = [TinyJit(self._embd_stage0_fxn) for _ in range(n_slots)]
      for s, es0 in enumerate(es0_list): es0._scratch_pool = self._pipe_scratch_pool(s)
      self._embd_stage0_jits[cs] = es0_list
    return self._embd_stage0_jits[cs]

  def _get_embd_step_jit(self, cs:int) -> _TinyJit:
    if cs not in self._embd_step_jits:
      assert self._embd_step_fxn is not None
      j = TinyJit(self._embd_step_fxn)
      j._scratch_pool = self._prefill_scratch_pool
      self._embd_step_jits[cs] = j
    return self._embd_step_jits[cs]

  def _build_chunk_x0(self, tokens:list[int], start:int, n_toks:int, cs:int,
                      overlaps:list[tuple[int, int, Tensor]]) -> Tensor:
    if len(overlaps) == 1 and overlaps[0][0] == 0 and overlaps[0][1] == cs:
      emb = overlaps[0][2]
      dst_dev = next(iter(self.weights.values())).device if self.weights else Device.DEFAULT
      if isinstance(dst_dev, tuple): dst_dev = dst_dev[0]
      return (emb.to(dst_dev) if emb.device != dst_dev else emb).float().clone().realize()
    assert self._embed_toks_fn is not None or cs in self._embed_toks_jits, "model does not support multimodal embeddings"
    t_tok = Tensor([tokens[start:start + n_toks] + [0] * (cs - n_toks)], dtype="int32")
    if cs in self._embed_toks_jits:
      x0 = self._embed_toks_jits[cs](t_tok, UOp.variable("toks", 1, cs).bind(n_toks) if cs > 1 else 1).realize()
    else:
      x0 = self._embed_toks_fn(t_tok, n_toks)
    parts: list[Tensor] = []
    pos = 0
    for dst_a, dst_b, src_slice in overlaps:
      if dst_a > pos: parts.append(x0[:, pos:dst_a, :])
      parts.append(src_slice.to(x0.device).cast(x0.dtype) if src_slice.device != x0.device or src_slice.dtype != x0.dtype else src_slice)
      pos = dst_b
    if pos < cs: parts.append(x0[:, pos:cs, :])
    return (parts[0].clone() if len(parts) == 1 else Tensor.cat(*parts, dim=1).contiguous()).realize()

  def _get_pipe_inp_bufs(self, cs:int, count:int) -> list[Buffer]:
    bufs = self._pipe_inp_bufs.setdefault(cs, [])
    while len(bufs) < count:
      bufs.append(Buffer(Device.DEFAULT, cs * 4, options=BufferSpec(host=True, uncached=True, cpu_access=True)).allocate())
    return bufs

  def _mtp_tok_tensor(self, toks:list[int]) -> Tensor:
    k = len(toks)
    if Device.DEFAULT == "NULL": return Tensor([toks], dtype="int32", device=self.mtp.tok_dev if self.mtp is not None else "NULL")
    if (buf_t := self._mtp_tok_bufs.get(k)) is None:
      dev = self.mtp.tok_dev if self.mtp is not None else Device.DEFAULT
      if isinstance(dev, str) and dev.startswith("AMD"):
        b = Buffer(dev, 4 * k, options=BufferSpec(host=True, uncached=True, cpu_access=True)).allocate()
        mv = b._host_mv().cast("i")
        for idx, t in enumerate(toks): mv[idx] = t
        buf_t = Tensor(UOp.from_buffer(b, dtypes.int32).reshape(1, k))
      else:
        buf_t = Tensor([toks], dtype="int32", device=dev).realize()
      self._mtp_tok_bufs[k] = buf_t
    elif (hmv := buf_t.uop.buffer._host_mv()) is not None:
      imv = hmv.cast("i")
      for idx, t in enumerate(toks): imv[idx] = t
    else:
      buf_t.uop.buffer.copy_from(Buffer("NPY", 4 * k, opaque=memoryview(array.array("i", toks)).cast("B")))
    return buf_t

  def _batch_tok_tensor(self, toks:list[int]) -> Tensor:
    k = len(toks)
    if Device.DEFAULT == "NULL": return Tensor([toks], dtype="int32")
    if (buf_t := self._batch_tok_bufs.get(k)) is None:
      if Device.DEFAULT.split(":")[0] == "AMD":
        b = Buffer(Device.DEFAULT, 4 * k, options=BufferSpec(host=True, uncached=True, cpu_access=True)).allocate()
        mv = b._host_mv().cast("i")
        for idx, t in enumerate(toks): mv[idx] = t
        buf_t = Tensor(UOp.from_buffer(b, dtypes.int32).reshape(1, k))
      else:
        buf_t = Tensor([toks], dtype="int32").realize()
      self._batch_tok_bufs[k] = buf_t
    elif (hmv := buf_t.uop.buffer._host_mv()) is not None:
      imv = hmv.cast("i")
      for idx, t in enumerate(toks): imv[idx] = t
    else:
      buf_t.uop.buffer.copy_from(Buffer("NPY", 4 * k, opaque=memoryview(array.array("i", toks)).cast("B")))
    return buf_t

  def _sb_i32_tensor(self, cache:dict[int, Tensor], key:int, shape:tuple[int, ...], vals:list[int]|array.array,
                     last_cache:dict[int, tuple[int, ...]]|None=None) -> Tensor:
    if Device.DEFAULT == "NULL": return Tensor(list(vals), dtype=dtypes.int32).reshape(shape)
    if (buf_t := cache.get(key)) is None:
      arr = vals if isinstance(vals, array.array) else array.array("i", vals)
      n = len(arr)
      if Device.DEFAULT.split(":")[0] == "AMD":
        b = Buffer(Device.DEFAULT, 4 * n, options=BufferSpec(host=True, uncached=True, cpu_access=True)).allocate()
        b._host_mv()[:] = memoryview(arr).cast("B")
        buf_t = Tensor(UOp.from_buffer(b, dtypes.int32).reshape(shape))
      else:
        buf_t = Tensor(list(arr), dtype=dtypes.int32).reshape(shape).realize()
      cache[key] = buf_t
      if last_cache is not None: last_cache[key] = tuple(vals)
      return buf_t
    if last_cache is not None:
      tvals = tuple(vals)
      if last_cache.get(key) == tvals: return buf_t
      last_cache[key] = tvals
    if (hmv := buf_t.uop.buffer._host_mv()) is not None:
      if len(vals) <= 8:
        imv = hmv.cast("i")
        for idx_v, v in enumerate(vals): imv[idx_v] = v
      else:
        arr = vals if isinstance(vals, array.array) else array.array("i", vals)
        hmv[:] = memoryview(arr).cast("B")
    else:
      arr = vals if isinstance(vals, array.array) else array.array("i", vals)
      buf_t.uop.buffer.copy_from(Buffer("NPY", 4 * len(arr), opaque=memoryview(arr).cast("B")))
    return buf_t

  def _sb_bt_tensor(self, B_pad:int, sid_pad:list[int], *, bufs:dict[int, Tensor]|None=None,
                    last:dict[int, tuple[int, tuple[int, ...]]]|None=None) -> Tensor:
    bt_bufs = self._sb_bt_bufs if bufs is None else bufs
    bt_last = self._sb_bt_last if last is None else last
    n = B_pad * self.max_pages
    pm = self.page_manager
    assert pm is not None
    bt_key = (pm.version, tuple(sid_pad))
    if Device.DEFAULT == "NULL" or Device.DEFAULT.split(":")[0] != "AMD":
      if Device.DEFAULT != "NULL" and (buf_t := bt_bufs.get(B_pad)) is not None and bt_last.get(B_pad) == bt_key:
        return buf_t
      bt_arr = array.array("i", [0]) * n
      pm.fill_block_table_buf(sid_pad, bt_arr, max_pages=self.max_pages)
      buf_t = self._sb_i32_tensor(bt_bufs, B_pad, (B_pad, self.max_pages), bt_arr)
      if Device.DEFAULT != "NULL": bt_last[B_pad] = bt_key
      return buf_t
    if (buf_t := bt_bufs.get(B_pad)) is None:
      b = Buffer(Device.DEFAULT, 4 * n, options=BufferSpec(host=True, uncached=True, cpu_access=True)).allocate()
      b._host_mv()[:] = bytes(4 * n)
      buf_t = Tensor(UOp.from_buffer(b, dtypes.int32).reshape((B_pad, self.max_pages)))
      bt_bufs[B_pad] = buf_t
    elif bt_last.get(B_pad) == bt_key:
      return buf_t
    hmv_b = buf_t.uop.buffer._host_mv()
    for bi, sid in enumerate(sid_pad):
      if sid >= 0:
        pages = pm.block_tables[sid]
        n_pg = min(len(pages), self.max_pages)
        if n_pg > 0:
          base_b = bi * self.max_pages * 4
          hmv_b[base_b:base_b + n_pg * 4] = memoryview(array.array("i", pages[:n_pg])).cast("B")
    bt_last[B_pad] = bt_key
    return buf_t

  def _sb_f32_tensor(self, cache:dict[int, Tensor], key:int, shape:tuple[int, ...], vals:list[float],
                     last_cache:dict[int, tuple[float, ...]]|None=None) -> Tensor:
    fvals = tuple(float(v) for v in vals)
    if Device.DEFAULT == "NULL": return Tensor(list(fvals), dtype=dtypes.float32).reshape(shape)
    if (buf_t := cache.get(key)) is None:
      arr = array.array("f", fvals)
      n = len(arr)
      if Device.DEFAULT.split(":")[0] == "AMD":
        b = Buffer(Device.DEFAULT, 4 * n, options=BufferSpec(host=True, uncached=True, cpu_access=True)).allocate()
        b._host_mv()[:] = memoryview(arr).cast("B")
        buf_t = Tensor(UOp.from_buffer(b, dtypes.float32).reshape(shape))
      else:
        buf_t = Tensor(list(fvals), dtype=dtypes.float32).reshape(shape).realize()
      cache[key] = buf_t
      if last_cache is not None: last_cache[key] = fvals
      return buf_t
    if last_cache is not None:
      if last_cache.get(key) == fvals: return buf_t
      last_cache[key] = fvals
    if (hmv := buf_t.uop.buffer._host_mv()) is not None:
      fmv = hmv.cast("f")
      for idx_v, v in enumerate(fvals): fmv[idx_v] = v
    else:
      arr = array.array("f", fvals)
      buf_t.uop.buffer.copy_from(Buffer("NPY", 4 * len(arr), opaque=memoryview(arr).cast("B")))
    return buf_t

  def _tok1_tensor(self, tok:int) -> Tensor:
    if Device.DEFAULT == "NULL": return Tensor([[tok]], dtype="int32")
    if self._tok1_buf is None:
      if Device.DEFAULT.split(":")[0] == "AMD":
        b = Buffer(Device.DEFAULT, 4, options=BufferSpec(host=True, uncached=True, cpu_access=True)).allocate()
        b._host_mv().cast("i")[0] = tok
        self._tok1_buf = Tensor(UOp.from_buffer(b, dtypes.int32).reshape(1, 1))
      else:
        self._tok1_buf = Tensor([[tok]], dtype="int32").realize()
    elif (hmv := self._tok1_buf.uop.buffer._host_mv()) is not None:
      hmv.cast("i")[0] = tok
    else:
      self._tok1_buf.uop.buffer.copy_from(Buffer("NPY", 4, opaque=memoryview(array.array("i", [tok])).cast("B")))
    return self._tok1_buf

  def _temp_tensor(self, idx:int, val:float) -> Tensor:
    fval = float(val)
    if Device.DEFAULT == "NULL": return Tensor([fval], dtype=dtypes.float32)
    if (buf_t := self._temp_bufs.get(idx)) is None:
      if Device.DEFAULT.split(":")[0] == "AMD":
        b = Buffer(Device.DEFAULT, 4, options=BufferSpec(host=True, uncached=True, cpu_access=True)).allocate()
        b._host_mv().cast("f")[0] = fval
        buf_t = Tensor(UOp.from_buffer(b, dtypes.float32).reshape(1))
      else:
        buf_t = Tensor([fval], dtype=dtypes.float32).realize()
      self._temp_bufs[idx] = buf_t
    elif (hmv := buf_t.uop.buffer._host_mv()) is not None:
      hmv.cast("f")[0] = fval
    else:
      buf_t.uop.buffer.copy_from(Buffer("NPY", 4, opaque=memoryview(array.array("f", [fval])).cast("B")))
    return buf_t

  def _temp_pf_tensor(self, val:float) -> Tensor:
    if self._pipe_out_dev is None: return self._temp_tensor(0, val)
    fval = float(val)
    if Device.DEFAULT == "NULL": return Tensor([fval], dtype=dtypes.float32, device=self._pipe_out_dev).realize()
    if self._temp_pf_buf is None:
      if self._pipe_out_dev.split(":")[0] == "AMD":
        b = Buffer(self._pipe_out_dev, 4, options=BufferSpec(host=True, uncached=True, cpu_access=True)).allocate()
        b._host_mv().cast("f")[0] = fval
        self._temp_pf_buf = Tensor(UOp.from_buffer(b, dtypes.float32).reshape(1))
      else:
        self._temp_pf_buf = Tensor([fval], dtype=dtypes.float32, device=self._pipe_out_dev).realize()
    elif (hmv := self._temp_pf_buf.uop.buffer._host_mv()) is not None:
      hmv.cast("f")[0] = fval
    else:
      self._temp_pf_buf.uop.buffer.copy_from(Buffer("NPY", 4, opaque=memoryview(array.array("f", [fval])).cast("B")))
    return self._temp_pf_buf

  def _get_ple_prefetch_exec(self) -> concurrent.futures.ThreadPoolExecutor:
    ex = getattr(self, "_ple_prefetch_exec", None)
    if ex is None:
      ex = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="ple-prefetch")
      self._ple_prefetch_exec = ex
    return ex

  def prefill_range(self, tokens:list[int], start_pos:int, end:int, temperature:float=0.0, chunk_size:int|None=None,
                    should_yield:Callable[[], bool]|None=None, on_progress:Callable[[int], None]|None=None) -> Tensor:
    assert 0 <= start_pos < end <= len(tokens), f"invalid prefill_range [{start_pos}, {end}) for len={len(tokens)}"
    if start_pos == 0: self._mtp_rec_slot = 0
    else: self._flush_mtp_rollback()
    self._ensure_slot_pages(end)
    max_cs = self._buckets[-1] if self._buckets else 1
    chunk_size = min(chunk_size, max_cs) if chunk_size is not None else max_cs
    v_start_pos = UOp.variable("start_pos", 0, self.max_context - 1)
    v_toks = {cs: UOp.variable("toks", 1, cs) for cs in self._buckets}
    temp = self._temp_tensor(0, temperature)
    temp_pf = self._temp_pf_tensor(temperature) if (
      self._pipe_out_dev is not None and (end - start_pos > 1 or not self._caches)) else temp
    out: Tensor|None = None
    ple_written_to = start_pos
    ple_fut: concurrent.futures.Future|None = None
    pipe_in_flight = False
    yielded = False
    try:
      while start_pos < end:
        pipe_cs = self._pipe_overlap_cs(chunk_size, end - start_pos)
        if pipe_cs is not None:
          n_rem = end - start_pos
          n_full = n_rem // pipe_cs
          tail = n_rem - n_full * pipe_cs
          stage_slots = self._get_pipe_stage_jits(pipe_cs) if (self._pipe_stage_fxns is not None or pipe_cs in self._pipe_stage_jits) else None
          slots = None if stage_slots is not None else self._get_pipe_jits(pipe_cs)
          n_pipe = len(stage_slots) if stage_slots is not None else len(slots)
          n_chunks = n_full + (1 if (tail > 0 and stage_slots is not None) else 0)
          # Overlap per-microbatch PLE gathers behind GPU execution: gather chunk 0 synchronously (initializes CPU rows buf),
          # then prefetch chunk k+1 in a background thread while all 3 GPUs execute chunk k.
          use_async_ple = bool(self.ple_writes) and n_chunks >= 2 and end > ple_written_to
          if self.ple_writes and end > ple_written_to and not use_async_ple:
            for write in self.ple_writes: write(tokens, start_pos, n_rem, max_cs)
            ple_written_to = end
          inp_pool = self._get_pipe_inp_bufs(pipe_cs, 2 * n_pipe) if Device.DEFAULT == "AMD" else None
          prev_replayed = [False] * n_pipe
          pipe_in_flight = True
          def _run_ple_chunk(sp_c:int, nt_c:int):
            for write in self.ple_writes: write(tokens, sp_c, nt_c, max_cs)
          for k in range(n_chunks):
            s = k % n_pipe
            n_t = pipe_cs if k < n_full else tail
            if use_async_ple:
              if k == 0:
                if start_pos + n_t > ple_written_to:
                  _run_ple_chunk(start_pos, n_t)
                  ple_written_to = start_pos + n_t
              elif ple_fut is not None:
                ple_fut.result()
                ple_fut = None
              if k + 1 < n_chunks:
                next_sp = start_pos + n_t
                next_nt = pipe_cs if (k + 1) < n_full else tail
                if next_sp + next_nt > ple_written_to:
                  ple_fut = self._get_ple_prefetch_exec().submit(_run_ple_chunk, next_sp, next_nt)
                  ple_written_to = next_sp + next_nt
            chunk_toks = tokens[start_pos:start_pos + n_t]
            if n_t < pipe_cs: chunk_toks = chunk_toks + [0] * (pipe_cs - n_t)
            if inp_pool is not None:
              if k >= len(inp_pool) and not prev_replayed[s]: Device[Device.DEFAULT].synchronize()
              b = inp_pool[k % len(inp_pool)]
              hmv = b._host_mv()
              assert hmv is not None
              hmv[:] = memoryview(array.array("i", chunk_toks)).cast("B")
              inp = Tensor(UOp.from_buffer(b, dtypes.int32).reshape(1, pipe_cs))[:, :v_toks[pipe_cs].bind(n_t)]
            else:
              inp = Tensor([chunk_toks], dtype="int32")[:, :v_toks[pipe_cs].bind(n_t)].contiguous()
            self._ring_hwm = max(self._ring_hwm, start_pos + n_t)
            if self.recurrent: self._cached_tokens = []
            sp_b = v_start_pos.bind(start_pos)
            with self._prefill_cu_ctx(pipe_cs):
              if stage_slots is not None:
                st_jits = stage_slots[s]
                will_replay = st_jits[0].cnt >= 2
                tok_b = v_toks[pipe_cs].bind(n_t)
                state = st_jits[0](inp, sp_b)
                for sj in st_jits[1:-1]:
                  state = sj(*(state if isinstance(state, tuple) else (state,)), sp_b, tok_b)
                out = st_jits[-1](*(state if isinstance(state, tuple) else (state,)), temp_pf, sp_b, tok_b).realize()
                if s == 0 and not will_replay and st_jits[0].cnt >= 2: self._sync_pipe_stage_clones(stage_slots)
              else:
                assert slots is not None
                slot_jit = slots[s]
                will_replay = slot_jit.cnt >= 2
                out = slot_jit(inp, temp_pf, sp_b).realize()
            prev_replayed[s] = will_replay
            start_pos += n_t
            if on_progress is not None: on_progress(start_pos)
            if k + 1 < n_chunks and should_yield is not None and should_yield():
              yielded = True
              break
          if self.recurrent: self._cached_tokens = list(tokens[:start_pos])
          if yielded: break
        else:
          n_toks = min(chunk_size, end - start_pos)
          prefill = n_toks > 1 or (chunk_size > 1 and not self._caches)
          cs = next((c for c in self._buckets if c >= n_toks), max_cs) if prefill else 1
          if start_pos + n_toks > ple_written_to:
            for write in self.ple_writes: write(tokens, start_pos, n_toks, max_cs)
            ple_written_to = start_pos + n_toks
          if cs == 1 and n_toks == 1:
            inp = self._tok1_tensor(tokens[start_pos])
          else:
            inp = Tensor([tokens[start_pos:start_pos+n_toks] + [0] * (cs - n_toks)], dtype="int32")
            if cs > 1: inp = inp[:, :v_toks[cs].bind(n_toks)]
          self._ring_hwm = max(self._ring_hwm, start_pos + n_toks)
          if self.recurrent: self._cached_tokens = []
          out = self(inp, (v_start_pos.bind(start_pos),), temp_pf if cs > 1 else temp).realize()
          start_pos += n_toks
          if on_progress is not None: on_progress(start_pos)
          if self.recurrent: self._cached_tokens = list(tokens[:start_pos])
          if start_pos < end and should_yield is not None and should_yield():
            yielded = True
            break
      pipe_in_flight = yielded
    finally:
      if ple_fut is not None:
        with contextlib.suppress(Exception): ple_fut.result()
      if pipe_in_flight and Device.DEFAULT == "AMD": Device[self._pipe_out_dev or Device.DEFAULT].synchronize()
      if self.recurrent and not self._cached_tokens and start_pos > 0:
        self._cached_tokens = list(tokens[:start_pos])
    self._last_prefill_end = start_pos
    assert out is not None
    return out

  def decode_one(self, token:int, start_pos:int, history:Sequence[int], temperature:float=0.0) -> Tensor:
    self._flush_mtp_rollback()
    self._ensure_slot_pages(start_pos + 1)
    max_cs = self._buckets[-1] if self._buckets else 1
    for write in self.ple_writes: write(history, start_pos, 1, max_cs)
    inp = self._tok1_tensor(token)
    temp = self._temp_tensor(0, temperature)
    self._ring_hwm = max(self._ring_hwm, start_pos + 1)
    prev_cached = self._cached_tokens
    if self.recurrent: self._cached_tokens = []
    out = _realize_ret(self(inp, (self._v_start_pos.bind(start_pos),), temp))
    if len(prev_cached) == start_pos:
      prev_cached.append(token)
      self._cached_tokens = prev_cached
    else:
      self._cached_tokens = list(history[:start_pos + 1])
    return out

  def decode_mtp_step(self, last_tok:int, start_pos:int, history:list[int], mtp_ctrl:_AdaptiveMTP,
                      mtp_prev_acc:int, mtp_prev_toks:list[int], temperature:float=0.0,
                      top_k:int=0, top_p:float=1.0, min_p:float=0.0,
                      use_full_vocab:bool=False, vocab_win:_DraftVocabWindow|None=None, max_depth:int|None=None,
                      presence_penalty:float=0.0, repetition_penalty:float=1.0,
                      pen_tokens:set[int]|None=None, rep_tokens:Sequence[int]|None=None) -> tuple[list[int], int, list[int], int]:
    """Runs one lossless adaptive B=1 MTP step (draft -> verify -> rollback) and returns (tokens, n_acc, accepted_drafts, depth)."""
    mtp = self.mtp
    assert mtp is not None
    self._ensure_slot_pages(start_pos + mtp.max_draft + 2)
    max_cs = self._buckets[-1] if self._buckets else 1
    v_start_pos = self._v_start_pos
    v_start_pos2 = self._v_start_pos2
    v_start_pos3 = self._v_start_pos3
    temp = self._temp_pf_tensor(temperature)
    is_greedy = (temperature <= 0.0 or top_k == 1 or top_p <= 0.0 or min_p >= 1.0)
    depth = min(mtp_ctrl.next_depth(), self.max_context - start_pos - 2)
    if max_depth is not None: depth = min(depth, max_depth)
    mtp_t0 = time.perf_counter()
    k_catch = mtp_prev_acc + 1
    d_in_toks = [*mtp_prev_toks, last_tok]
    d_pos = start_pos - mtp_prev_acc
    full_v = (vocab_win.use_full if vocab_win is not None else use_full_vocab) and mtp.has_full_vocab_fallback
    d1_jits = mtp.draft_full_jits if (full_v and mtp.draft_full_jits is not None) else mtp.draft_jits
    dchain_jit = mtp.draft_chain_full_jit if (full_v and mtp.draft_chain_full_jit is not None) else mtp.draft_chain_jit
    d2_jits = mtp.draft2_full_jits if (full_v and mtp.draft2_full_jits is not None) else mtp.draft2_jits
    d3_jits = mtp.draft3_full_jits if (full_v and mtp.draft3_full_jits is not None) else mtp.draft3_jits
    draft_toks: list[int] = []
    draft_dists: list[tuple[np.ndarray, np.ndarray]] = []
    if depth >= 3 and d3_jits is not None and k_catch in d3_jits and (is_greedy or mtp.draft2_stochastic):
      d123_out = _realize_ret(d3_jits[k_catch](
        self._mtp_tok_tensor(d_in_toks), temp, v_start_pos.bind(d_pos), v_start_pos2.bind(start_pos + 1), v_start_pos3.bind(start_pos + 2)))
      draft_toks, draft_dists = _unpack_draftn_out(d123_out, 3, is_greedy, temperature)
    elif depth >= 2 and d2_jits is not None and (is_greedy or mtp.draft2_stochastic):
      d12_out = _realize_ret(d2_jits[k_catch](
        self._mtp_tok_tensor(d_in_toks), temp, v_start_pos.bind(d_pos), v_start_pos2.bind(start_pos + 1)))
      draft_toks, draft_dists = _unpack_draft2_out(d12_out, is_greedy, temperature)
    else:
      d1_out = _realize_ret(d1_jits[k_catch](self._mtp_tok_tensor(d_in_toks), temp, v_start_pos.bind(d_pos)))
      d_use_cands = d1_out.dtype != dtypes.int32
      if d_use_cands:
        d1_np = _fast_host_numpy(d1_out)
        if is_greedy:
          d1_tok = _cands_argmax_pen(d1_np, presence_penalty, repetition_penalty, pen_tokens, rep_tokens)
          draft_toks.append(d1_tok)
        else:
          d1_idxs, d1_probs = _cands_dist(d1_np, temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p,
                                          presence_penalty=presence_penalty, repetition_penalty=repetition_penalty,
                                          pen_tokens=pen_tokens, rep_tokens=rep_tokens)
          d1_tok = _sample_from_dist(d1_idxs, d1_probs)
          draft_toks.append(d1_tok)
          draft_dists.append((d1_idxs, d1_probs))
      else:
        d1_tok = _fast_host_int(d1_out)
        draft_toks.append(d1_tok)
      if depth >= 2 and dchain_jit is not None:
        d2_out = _realize_ret(dchain_jit(self._mtp_tok_tensor([d1_tok]), temp, v_start_pos.bind(start_pos + 1)))
        if d_use_cands:
          d2_np = _fast_host_numpy(d2_out)
          d2_pen = (pen_tokens | {d1_tok}) if (presence_penalty != 0.0 and pen_tokens is not None) else ({d1_tok} if presence_penalty != 0.0 else None)
          d2_rep = ([*rep_tokens[-(_PENALTY_LAST_N - 1):], d1_tok] if rep_tokens is not None else [d1_tok]) if repetition_penalty != 1.0 else None
          if is_greedy:
            draft_toks.append(_cands_argmax_pen(d2_np, presence_penalty, repetition_penalty, d2_pen, d2_rep))
          else:
            d2_idxs, d2_probs = _cands_dist(d2_np, temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p,
                                            presence_penalty=presence_penalty, repetition_penalty=repetition_penalty,
                                            pen_tokens=d2_pen, rep_tokens=d2_rep)
            d2_tok = _sample_from_dist(d2_idxs, d2_probs)
            draft_toks.append(d2_tok)
            draft_dists.append((d2_idxs, d2_probs))
        else:
          draft_toks.append(_fast_host_int(d2_out))
    depth = len(draft_toks)
    T_ver = depth + 1
    ver_toks = [last_tok, *draft_toks]
    if self.ple_writes:
      cand_seq = _TailSeq(history, start_pos + 1, draft_toks)
      for write in self.ple_writes: write(cand_seq, start_pos, T_ver, max_cs)
    self._ring_hwm = max(self._ring_hwm, start_pos + T_ver)
    prev_cached = self._cached_tokens
    if self.recurrent: self._cached_tokens = []
    if mtp.deferred_rollback and self._v_rec_slot is not None:
      ver_out = _realize_ret(mtp.verify_jits[T_ver](self._mtp_tok_tensor(ver_toks), temp, v_start_pos.bind(start_pos),
                                                    self._v_rec_slot.bind(self._mtp_rec_slot)))
    else:
      ver_out = _realize_ret(mtp.verify_jits[T_ver](self._mtp_tok_tensor(ver_toks), temp, v_start_pos.bind(start_pos)))
    ver_use_cands = (ver_out[0].dtype != dtypes.int32) if isinstance(ver_out, (tuple, list)) else (ver_out.dtype != dtypes.int32)
    step: list[int] = []
    n_acc = 0
    if ver_use_cands:
      ver_np = [_fast_host_numpy(o) for o in ver_out] if isinstance(ver_out, (tuple, list)) else _fast_host_numpy(ver_out)
      cur_pen = (set(pen_tokens) if pen_tokens is not None else set()) if presence_penalty != 0.0 else None
      cur_rep = (list(rep_tokens[-_PENALTY_LAST_N:]) if rep_tokens is not None else []) if repetition_penalty != 1.0 else None
      if is_greedy:
        for j in range(depth):
          tj = _cands_argmax_pen(ver_np[j], presence_penalty, repetition_penalty, cur_pen, cur_rep)
          if draft_toks[j] == tj:
            step.append(tj); n_acc += 1
            if cur_pen is not None: cur_pen.add(tj)
            if cur_rep is not None: cur_rep = [*cur_rep[-(_PENALTY_LAST_N - 1):], tj]
          else: step.append(tj); break
        if n_acc == depth: step.append(_cands_argmax_pen(ver_np[depth], presence_penalty, repetition_penalty, cur_pen, cur_rep))
      else:
        for j in range(depth):
          p_idxs, p_probs = _cands_dist(ver_np[j], temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p,
                                        presence_penalty=presence_penalty, repetition_penalty=repetition_penalty,
                                        pen_tokens=cur_pen, rep_tokens=cur_rep)
          dj = draft_toks[j]
          q_idxs, q_probs = draft_dists[j]
          q_map = {int(i): float(p) for i, p in zip(q_idxs, q_probs)}
          p_map = {int(i): float(p) for i, p in zip(p_idxs, p_probs)}
          p_d, q_d = p_map.get(dj, 0.0), q_map.get(dj, 0.0)
          if q_d > 0.0 and random.random() * q_d < p_d:
            step.append(dj); n_acc += 1
            if cur_pen is not None: cur_pen.add(dj)
            if cur_rep is not None: cur_rep = [*cur_rep[-(_PENALTY_LAST_N - 1):], dj]
          else:
            res_p = np.array([max(0.0, p_map[int(i)] - q_map.get(int(i), 0.0)) for i in p_idxs], dtype=np.float64)
            rs = float(res_p.sum())
            step.append(_sample_from_dist(p_idxs, res_p / rs) if rs > 1e-12 else _sample_from_dist(p_idxs, p_probs))
            break
        if n_acc == depth:
          pb_idxs, pb_probs = _cands_dist(ver_np[depth], temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p,
                                          presence_penalty=presence_penalty, repetition_penalty=repetition_penalty,
                                          pen_tokens=cur_pen, rep_tokens=cur_rep)
          step.append(_sample_from_dist(pb_idxs, pb_probs))
    else:
      ver_ids = [_fast_host_int(o) for o in ver_out] if isinstance(ver_out, (tuple, list)) else [int(x) for x in _fast_host_numpy(ver_out).reshape(-1)]
      for j in range(depth):
        if draft_toks[j] == ver_ids[j]: step.append(draft_toks[j]); n_acc += 1
        else: step.append(ver_ids[j]); break
      if n_acc == depth: step.append(ver_ids[depth])
    if mtp.deferred_rollback:
      self._mtp_rec_slot = (n_acc + 1) if n_acc < depth else 0
    elif n_acc < depth:
      mtp.rollback_jits[n_acc]()
    mtp_ctrl.update(depth, n_acc, time.perf_counter() - mtp_t0)
    self.mtp_stats["steps"] += 1
    self.mtp_stats["drafts"] += depth
    self.mtp_stats["accepted"] += n_acc
    self.mtp_stats["tokens"] += len(step)
    self.mtp_stats[f"depth{depth}"] = self.mtp_stats.get(f"depth{depth}", 0) + 1
    if full_v: self.mtp_stats["full_vocab_steps"] = self.mtp_stats.get("full_vocab_steps", 0) + 1
    if vocab_win is not None: vocab_win.observe(step)
    if len(prev_cached) == start_pos:
      prev_cached.append(last_tok)
      if n_acc > 0: prev_cached.extend(draft_toks[:n_acc])
      self._cached_tokens = prev_cached
    else:
      self._cached_tokens = list(history[:start_pos + 1]) + draft_toks[:n_acc]
    return step, n_acc, draft_toks[:n_acc], depth

  def sync_mtp_on_exit(self, last_pos:int, last_depth:int, prev_acc:int, prev_toks:list[int],
                       emitted_from_step:int, temperature:float=0.0) -> int:
    """Rolls trunk back to exact emitted boundary and syncs blk.40 KV + pending hidden state."""
    mtp = self.mtp
    if mtp is None: return 0
    self._ensure_slot_pages(last_pos + max(prev_acc, last_depth) + 2)
    v_start_pos = UOp.variable("start_pos", 0, self.max_context - 1)
    temp = self._temp_pf_tensor(temperature)
    if emitted_from_step < prev_acc + 1:
      keep_acc = max(0, emitted_from_step - 1)
      if keep_acc < last_depth: mtp.rollback_jits[keep_acc]()
      self._mtp_rec_slot = 0
      if keep_acc > 0:
        _realize_ret(mtp.draft_jits[keep_acc](self._mtp_tok_tensor(prev_toks[:keep_acc]), temp, v_start_pos.bind(last_pos + 1)))
      mtp.sync_pending_jits[keep_acc]()
      return keep_acc
    self._flush_mtp_rollback()
    if prev_acc > 0:
      _realize_ret(mtp.draft_jits[prev_acc](self._mtp_tok_tensor(prev_toks), temp, v_start_pos.bind(last_pos + 1)))
      mtp.sync_pending_jits[prev_acc]()
    else:
      mtp.sync_pending_jits[0]()
    return prev_acc

  def _solo_draft1_for_slot(self, s:int, last_tok:int, start_pos:int, prev_acc:int, prev_toks:list[int],
                            temperature:float, top_k:int, top_p:float, min_p:float, is_greedy:bool,
                            full_v:bool=False, presence_penalty:float=0.0, repetition_penalty:float=1.0,
                            pen_tokens:set[int]|None=None, rep_tokens:Sequence[int]|None=None) -> tuple[int, tuple[np.ndarray, np.ndarray]|None]|None:
    sr = self.slot_runners[s]
    mtp = sr.mtp
    k_c = prev_acc + 1
    if mtp is None: return None
    dj_map = mtp.draft_full_jits if (full_v and mtp.draft_full_jits is not None) else mtp.draft_jits
    if k_c not in dj_map: return None
    sr._ensure_slot_pages(start_pos + 2)
    d_in = [*prev_toks, last_tok]
    temp_t = sr._temp_pf_tensor(temperature)
    d_out = _realize_ret(dj_map[k_c](sr._mtp_tok_tensor(d_in), temp_t, sr._v_start_pos.bind(start_pos - prev_acc)))
    if d_out.dtype != dtypes.int32:
      d_np = _fast_host_numpy(d_out, rows=1)
      if is_greedy: return _cands_argmax_pen(d_np, presence_penalty, repetition_penalty, pen_tokens, rep_tokens), None
      idxs, probs = _cands_dist(d_np, temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p,
                                presence_penalty=presence_penalty, repetition_penalty=repetition_penalty,
                                pen_tokens=pen_tokens, rep_tokens=rep_tokens)
      return _sample_from_dist(idxs, probs), (idxs, probs)
    return int(_fast_host_numpy(d_out).reshape(-1)[0]), None

  def decode_mtp_batch2_step(self, slot_ids:tuple[int, int], last_toks:list[int], start_poses:list[int],
                             histories:Sequence[Sequence[int]], ctrl:_JointAdaptiveMTP,
                             prev_accs:list[int], prev_toks_list:list[list[int]],
                             temperatures:list[float], top_ks:list[int], top_ps:list[float], min_ps:list[float],
                             use_full_vocab:bool=False,
                             vocab_wins:Sequence[_DraftVocabWindow|None]|None=None,
                             presence_penalties:Sequence[float]=(0.0, 0.0), repetition_penalties:Sequence[float]=(1.0, 1.0),
                             pen_tokens_list:Sequence[set[int]|None]=(None, None),
                             rep_tokens_list:Sequence[Sequence[int]|None]=(None, None),
                             ) -> list[tuple[list[int], int, list[int], int]]|None:
    bmtp = self.batch_mtp
    assert bmtp is not None and len(slot_ids) == 2
    self._flush_slot_rollbacks(slot_ids)
    s0, s1 = slot_ids
    max_d_avail = min(bmtp.max_draft, self.max_context - max(start_poses) - 2)
    req_depth = ctrl.next_depth()
    if req_depth <= 0 or max_d_avail <= 0: return None
    depth = min(req_depth, max_d_avail)
    while depth > 1 and (depth + 1) not in bmtp.verify_jits: depth -= 1
    if (depth + 1) not in bmtp.verify_jits: return None
    T_ver = depth + 1
    T_tot = 2 * T_ver
    for bi, s in enumerate(slot_ids):
      if self.page_manager is not None: self.page_manager.allocate_for_range(s, 0, start_poses[bi] + bmtp.max_draft + 2)
    is_greedy = [(temperatures[bi] <= 0.0 or top_ks[bi] == 1 or top_ps[bi] <= 0.0 or min_ps[bi] >= 1.0) for bi in range(2)]
    all_greedy = is_greedy[0] and is_greedy[1]
    mtp_t0 = time.perf_counter()

    full_v = (any(vw is not None and vw.use_full for vw in vocab_wins) if vocab_wins is not None else use_full_vocab) and bmtp.has_full_vocab_fallback
    d1_jits = bmtp.draft_full_jits if (full_v and bmtp.draft_full_jits is not None) else bmtp.draft_jits
    dchain_jit = bmtp.draft_chain_full_jit if (full_v and bmtp.draft_chain_full_jit is not None) else bmtp.draft_chain_jit
    d2_jits = bmtp.draft2_full_jits if (full_v and bmtp.draft2_full_jits is not None) else bmtp.draft2_jits
    k_catch = [prev_accs[bi] + 1 for bi in range(2)]
    K_max = max(k_catch)
    draft_toks: list[list[int]] = [[], []]
    draft_dists: list[list[tuple[np.ndarray, np.ndarray]]] = [[], []]
    use_solo_catchup = K_max not in d1_jits
    if use_solo_catchup:
      # Transition step (e.g. solo d=3 prev_acc=3 -> B=2): catch up blk.40 via each slot's solo draft JIT at d=1.
      depth = 1
      T_ver, T_tot = 2, 4
      if T_ver not in bmtp.verify_jits: return None
      for bi, s in enumerate(slot_ids):
        dt_b = self._solo_draft1_for_slot(s, last_toks[bi], start_poses[bi], prev_accs[bi], prev_toks_list[bi],
                                          temperatures[bi], top_ks[bi], top_ps[bi], min_ps[bi], is_greedy[bi], full_v,
                                          presence_penalties[bi], repetition_penalties[bi], pen_tokens_list[bi], rep_tokens_list[bi])
        if dt_b is None: return None
        draft_toks[bi].append(dt_b[0])
        if dt_b[1] is not None: draft_dists[bi].append(dt_b[1])
    else:
      T_d = 2 * K_max
      d_toks_pad: list[int] = []
      d_pos_pad: list[int] = []
      d_hidx_pad: list[int] = []
      d_bt_sids: list[int] = []
      for bi, s in enumerate(slot_ids):
        d_in = [*prev_toks_list[bi], last_toks[bi]]
        d_pos0 = start_poses[bi] - prev_accs[bi]
        pad = K_max - k_catch[bi]
        d_toks_pad.extend([0] * pad)
        d_toks_pad.extend(d_in)
        d_pos_pad.extend([-1] * pad)
        d_pos_pad.extend(d_pos0 + j for j in range(k_catch[bi]))
        d_hidx_pad.extend([0] * pad)
        d_hidx_pad.extend(s * bmtp.h_stride + j for j in range(k_catch[bi]))
        d_bt_sids.extend([s] * K_max)
      d_tok_t = self._sb_i32_tensor(self._bmtp_tok_bufs, T_d, (1, T_d), d_toks_pad)
      d_hidx_t = self._sb_i32_tensor(self._bmtp_hidx_bufs, T_d, (T_d,), d_hidx_pad)
      d_pos_t = self._sb_i32_tensor(self._bmtp_pos_bufs, T_d, (T_d,), d_pos_pad)
      d_bt_t = self._sb_bt_tensor(T_d, d_bt_sids, bufs=self._bmtp_bt_bufs, last=self._bmtp_bt_last)
      d_temp_t = self._sb_f32_tensor(self._bmtp_temp_bufs, 2, (2,), temperatures, self._bmtp_temp_last)
      d_max_pos_v = self._v_start_pos.bind(max(start_poses))
    if not use_solo_catchup and depth >= 2 and d2_jits is not None and K_max in d2_jits and (all_greedy or bmtp.draft2_stochastic):
      pos2_t = self._sb_i32_tensor(self._bmtp_pos2_bufs, 2, (2,), [start_poses[0] + 1, start_poses[1] + 1])
      bt2_t = self._sb_bt_tensor(2, [s0, s1], bufs=self._bmtp_bt2_bufs, last=self._bmtp_bt2_last)
      max_pos2_v = self._v_start_pos2.bind(max(start_poses[0] + 1, start_poses[1] + 1))
      d12_out = _realize_ret(d2_jits[K_max](d_tok_t, d_hidx_t, d_pos_t, d_bt_t, pos2_t, bt2_t, d_temp_t, d_max_pos_v, max_pos2_v))
      draft_toks, draft_dists = _unpack_batch_draft2_out(d12_out, is_greedy, temperatures)
    elif not use_solo_catchup:
      d1_out = _realize_ret(d1_jits[K_max](d_tok_t, d_hidx_t, d_pos_t, d_bt_t, d_temp_t, d_max_pos_v))
      d_use_cands = (d1_out.dtype != dtypes.int32)
      if d_use_cands:
        d1_np = _fast_host_numpy(d1_out, rows=2)
        for bi in range(2):
          if is_greedy[bi]:
            draft_toks[bi].append(_cands_argmax_pen(d1_np[bi], presence_penalties[bi], repetition_penalties[bi], pen_tokens_list[bi], rep_tokens_list[bi]))
          else:
            idxs, probs = _cands_dist(d1_np[bi], temperature=temperatures[bi], top_k=top_ks[bi], top_p=top_ps[bi], min_p=min_ps[bi],
                                      presence_penalty=presence_penalties[bi], repetition_penalty=repetition_penalties[bi],
                                      pen_tokens=pen_tokens_list[bi], rep_tokens=rep_tokens_list[bi])
            draft_toks[bi].append(_sample_from_dist(idxs, probs))
            draft_dists[bi].append((idxs, probs))
      else:
        d1_ids = _fast_host_numpy(d1_out).reshape(-1)
        for bi in range(2): draft_toks[bi].append(int(d1_ids[bi]))
      if depth >= 2 and dchain_jit is not None:
        dc_tok_t = self._sb_i32_tensor(self._bmtp_tok_bufs, 2, (1, 2), [draft_toks[0][0], draft_toks[1][0]])
        dc_pos_t = self._sb_i32_tensor(self._bmtp_pos2_bufs, 2, (2,), [start_poses[0] + 1, start_poses[1] + 1])
        dc_bt_t = self._sb_bt_tensor(2, [s0, s1], bufs=self._bmtp_bt2_bufs, last=self._bmtp_bt2_last)
        dc_max_pos_v = self._v_start_pos.bind(max(start_poses[0] + 1, start_poses[1] + 1))
        d2_out = _realize_ret(dchain_jit(dc_tok_t, dc_pos_t, dc_bt_t, d_temp_t, dc_max_pos_v))
        if d2_out.dtype != dtypes.int32:
          d2_np = _fast_host_numpy(d2_out, rows=2)
          for bi in range(2):
            d1t = draft_toks[bi][0]
            d2_pen = ((pen_tokens_list[bi] | {d1t}) if pen_tokens_list[bi] is not None else {d1t}) if presence_penalties[bi] != 0.0 else None
            d2_rep = ([*rep_tokens_list[bi][-(_PENALTY_LAST_N - 1):], d1t] if rep_tokens_list[bi] is not None else [d1t]) if repetition_penalties[bi] != 1.0 else None
            if is_greedy[bi]:
              draft_toks[bi].append(_cands_argmax_pen(d2_np[bi], presence_penalties[bi], repetition_penalties[bi], d2_pen, d2_rep))
            else:
              idxs, probs = _cands_dist(d2_np[bi], temperature=temperatures[bi], top_k=top_ks[bi], top_p=top_ps[bi], min_p=min_ps[bi],
                                        presence_penalty=presence_penalties[bi], repetition_penalty=repetition_penalties[bi],
                                        pen_tokens=d2_pen, rep_tokens=d2_rep)
              draft_toks[bi].append(_sample_from_dist(idxs, probs))
              draft_dists[bi].append((idxs, probs))
        else:
          d2_ids = _fast_host_numpy(d2_out).reshape(-1)
          for bi in range(2): draft_toks[bi].append(int(d2_ids[bi]))

    ver_toks_flat: list[int] = []
    ver_pos_flat: list[int] = []
    ver_bt_sids: list[int] = []
    ver_temps_flat: list[float] = []
    cand_seqs: list[list[int]] = []
    prev_cached: list[list[int]] = []
    for bi, s in enumerate(slot_ids):
      sr = self.slot_runners[s]
      ver_toks_flat.append(last_toks[bi])
      ver_toks_flat.extend(draft_toks[bi])
      ver_pos_flat.extend(start_poses[bi] + j for j in range(T_ver))
      ver_bt_sids.extend([s] * T_ver)
      ver_temps_flat.extend([temperatures[bi]] * T_ver)
      cand_seqs.append(list(histories[bi][:start_poses[bi] + 1]) + draft_toks[bi])
      sr._ring_hwm = max(sr._ring_hwm, start_poses[bi] + T_ver)
      prev_cached.append(sr._cached_tokens)
      if sr.recurrent: sr._cached_tokens = []
    if self.batch_ple_writes:
      for write in self.batch_ple_writes: write(slot_ids, cand_seqs, start_poses, T_tot, n_toks_per_slot=T_ver)
    v_tok_t = self._sb_i32_tensor(self._bmtp_tok_bufs, 100 + T_tot, (1, T_tot), ver_toks_flat)
    v_sid_t = self._sb_i32_tensor(self._bmtp_sid_bufs, 2, (2,), [s0, s1], self._bmtp_sid_last)
    v_pos_t = self._sb_i32_tensor(self._bmtp_pos_bufs, 100 + T_tot, (T_tot,), ver_pos_flat)
    v_bt_t = self._sb_bt_tensor(T_tot, ver_bt_sids, bufs=self._bmtp_bt_bufs, last=self._bmtp_bt_last)
    v_temp_t = self._sb_f32_tensor(self._bmtp_temp_bufs, 100 + T_tot, (T_tot,), ver_temps_flat, self._bmtp_temp_last)
    v_max_pos_v = self._v_start_pos.bind(max(ver_pos_flat))
    ver_out = _realize_ret(bmtp.verify_jits[T_ver](v_tok_t, v_sid_t, v_pos_t, v_bt_t, v_temp_t, v_max_pos_v))

    ver_use_cands = (ver_out.dtype != dtypes.int32)
    ver_np_all = _fast_host_numpy(ver_out, rows=T_tot) if ver_use_cands else None
    ver_ids_all = None if ver_use_cands else [int(x) for x in _fast_host_numpy(ver_out).reshape(-1)]
    steps_out: list[list[int]] = []
    accs_out: list[int] = []
    for bi in range(2):
      base = bi * T_ver
      step_b: list[int] = []
      n_acc = 0
      if ver_use_cands:
        assert ver_np_all is not None
        pp_b, rp_b = presence_penalties[bi], repetition_penalties[bi]
        cur_pen = (set(pen_tokens_list[bi]) if pen_tokens_list[bi] is not None else set()) if pp_b != 0.0 else None
        cur_rep = (list(rep_tokens_list[bi][-_PENALTY_LAST_N:]) if rep_tokens_list[bi] is not None else []) if rp_b != 1.0 else None
        if is_greedy[bi]:
          for j in range(depth):
            tj = _cands_argmax_pen(ver_np_all[base + j], pp_b, rp_b, cur_pen, cur_rep)
            if draft_toks[bi][j] == tj:
              step_b.append(tj); n_acc += 1
              if cur_pen is not None: cur_pen.add(tj)
              if cur_rep is not None: cur_rep = [*cur_rep[-(_PENALTY_LAST_N - 1):], tj]
            else: step_b.append(tj); break
          if n_acc == depth: step_b.append(_cands_argmax_pen(ver_np_all[base + depth], pp_b, rp_b, cur_pen, cur_rep))
        else:
          for j in range(depth):
            p_idxs, p_probs = _cands_dist(ver_np_all[base + j], temperature=temperatures[bi], top_k=top_ks[bi], top_p=top_ps[bi], min_p=min_ps[bi],
                                          presence_penalty=pp_b, repetition_penalty=rp_b, pen_tokens=cur_pen, rep_tokens=cur_rep)
            dj = draft_toks[bi][j]
            q_idxs, q_probs = draft_dists[bi][j]
            q_map = {int(i): float(p) for i, p in zip(q_idxs, q_probs)}
            p_map = {int(i): float(p) for i, p in zip(p_idxs, p_probs)}
            p_d, q_d = p_map.get(dj, 0.0), q_map.get(dj, 0.0)
            if q_d > 0.0 and random.random() * q_d < p_d:
              step_b.append(dj); n_acc += 1
              if cur_pen is not None: cur_pen.add(dj)
              if cur_rep is not None: cur_rep = [*cur_rep[-(_PENALTY_LAST_N - 1):], dj]
            else:
              res_p = np.array([max(0.0, p_map[int(i)] - q_map.get(int(i), 0.0)) for i in p_idxs], dtype=np.float64)
              rs = float(res_p.sum())
              step_b.append(_sample_from_dist(p_idxs, res_p / rs) if rs > 1e-12 else _sample_from_dist(p_idxs, p_probs))
              break
          if n_acc == depth:
            pb_idxs, pb_probs = _cands_dist(ver_np_all[base + depth], temperature=temperatures[bi], top_k=top_ks[bi], top_p=top_ps[bi], min_p=min_ps[bi],
                                            presence_penalty=pp_b, repetition_penalty=rp_b, pen_tokens=cur_pen, rep_tokens=cur_rep)
            step_b.append(_sample_from_dist(pb_idxs, pb_probs))
      else:
        assert ver_ids_all is not None
        for j in range(depth):
          vj = ver_ids_all[base + j]
          if draft_toks[bi][j] == vj: step_b.append(vj); n_acc += 1
          else: step_b.append(vj); break
        if n_acc == depth: step_b.append(ver_ids_all[base + depth])
      steps_out.append(step_b)
      accs_out.append(n_acc)

    for bi, s in enumerate(slot_ids):
      if accs_out[bi] < depth:
        sr_mtp = self.slot_runners[s].mtp
        assert sr_mtp is not None
        sr_mtp.rollback_jits[accs_out[bi]]()

    ctrl.update(depth, accs_out, time.perf_counter() - mtp_t0)
    self.mtp_stats["steps"] += 1
    self.mtp_stats["drafts"] += 2 * depth
    self.mtp_stats["accepted"] += accs_out[0] + accs_out[1]
    self.mtp_stats["tokens"] += len(steps_out[0]) + len(steps_out[1])
    self.mtp_stats[f"depth{depth}"] = self.mtp_stats.get(f"depth{depth}", 0) + 1
    if full_v: self.mtp_stats["full_vocab_steps"] = self.mtp_stats.get("full_vocab_steps", 0) + 1
    if vocab_wins is not None:
      for bi in range(2):
        if vocab_wins[bi] is not None: vocab_wins[bi].observe(steps_out[bi])
    out_res: list[tuple[list[int], int, list[int], int]] = []
    for bi, s in enumerate(slot_ids):
      sr = self.slot_runners[s]
      pc = prev_cached[bi]
      if len(pc) == start_poses[bi]:
        pc.append(last_toks[bi])
        if accs_out[bi] > 0: pc.extend(draft_toks[bi][:accs_out[bi]])
        sr._cached_tokens = pc
      else:
        sr._cached_tokens = list(histories[bi][:start_poses[bi] + 1]) + draft_toks[bi][:accs_out[bi]]
      out_res.append((steps_out[bi], accs_out[bi], draft_toks[bi][:accs_out[bi]], depth))
    return out_res

  def decode_mtp_batch3_step(self, slot_ids:tuple[int, int, int], last_toks:list[int], start_poses:list[int],
                             histories:Sequence[Sequence[int]],
                             prev_accs:list[int], prev_toks_list:list[list[int]],
                             temperatures:list[float], top_ks:list[int], top_ps:list[float], min_ps:list[float],
                             use_full_vocab:bool=False,
                             vocab_wins:Sequence[_DraftVocabWindow|None]|None=None,
                             presence_penalties:Sequence[float]=(0.0, 0.0, 0.0), repetition_penalties:Sequence[float]=(1.0, 1.0, 1.0),
                             pen_tokens_list:Sequence[set[int]|None]=(None, None, None),
                             rep_tokens_list:Sequence[Sequence[int]|None]=(None, None, None),
                             ) -> list[tuple[list[int], int, list[int], int]]|None:
    bmtp = self.batch_mtp
    assert bmtp is not None and len(slot_ids) == 3
    if bmtp.b3_verify_jit is None or bmtp.b3_draft_jits is None: return None
    self._flush_slot_rollbacks(slot_ids)
    depth, T_ver, T_tot = 1, 2, 6
    if self.max_context - max(start_poses) - 2 < 1: return None
    for bi, s in enumerate(slot_ids):
      if self.page_manager is not None: self.page_manager.allocate_for_range(s, 0, start_poses[bi] + bmtp.max_draft + 2)
    is_greedy = [(temperatures[bi] <= 0.0 or top_ks[bi] == 1 or top_ps[bi] <= 0.0 or min_ps[bi] >= 1.0) for bi in range(3)]
    full_v = (any(vw is not None and vw.use_full for vw in vocab_wins) if vocab_wins is not None else use_full_vocab) and (
      bmtp.draft_vocab > 0 and bmtp.b3_draft_full_jits is not None)
    d3_jits = bmtp.b3_draft_full_jits if (full_v and bmtp.b3_draft_full_jits is not None) else bmtp.b3_draft_jits

    k_catch = [prev_accs[bi] + 1 for bi in range(3)]
    K_max = max(k_catch)
    draft_toks: list[list[int]] = [[], [], []]
    draft_dists: list[list[tuple[np.ndarray, np.ndarray]]] = [[], [], []]
    if K_max in d3_jits:
      T_d = 3 * K_max
      d_toks_pad: list[int] = []
      d_pos_pad: list[int] = []
      d_hidx_pad: list[int] = []
      d_bt_sids: list[int] = []
      for bi, s in enumerate(slot_ids):
        d_in = [*prev_toks_list[bi], last_toks[bi]]
        d_pos0 = start_poses[bi] - prev_accs[bi]
        pad = K_max - k_catch[bi]
        d_toks_pad.extend([0] * pad)
        d_toks_pad.extend(d_in)
        d_pos_pad.extend([-1] * pad)
        d_pos_pad.extend(d_pos0 + j for j in range(k_catch[bi]))
        d_hidx_pad.extend([0] * pad)
        d_hidx_pad.extend(s * bmtp.h_stride + j for j in range(k_catch[bi]))
        d_bt_sids.extend([s] * K_max)
      d_tok_t = self._sb_i32_tensor(self._bmtp_tok_bufs, 200 + T_d, (1, T_d), d_toks_pad)
      d_hidx_t = self._sb_i32_tensor(self._bmtp_hidx_bufs, 200 + T_d, (T_d,), d_hidx_pad)
      d_pos_t = self._sb_i32_tensor(self._bmtp_pos_bufs, 200 + T_d, (T_d,), d_pos_pad)
      d_bt_t = self._sb_bt_tensor(T_d, d_bt_sids, bufs=self._bmtp3_bt_bufs, last=self._bmtp3_bt_last)
      d_temp_t = self._sb_f32_tensor(self._bmtp_temp_bufs, 3, (3,), temperatures, self._bmtp_temp_last)
      d_max_pos_v = self._v_start_pos.bind(max(start_poses))
      d1_out = _realize_ret(d3_jits[K_max](d_tok_t, d_hidx_t, d_pos_t, d_bt_t, d_temp_t, d_max_pos_v))
      if d1_out.dtype != dtypes.int32:
        d1_np = _fast_host_numpy(d1_out, rows=3)
        for bi in range(3):
          if is_greedy[bi]:
            draft_toks[bi].append(_cands_argmax_pen(d1_np[bi], presence_penalties[bi], repetition_penalties[bi], pen_tokens_list[bi], rep_tokens_list[bi]))
          else:
            idxs, probs = _cands_dist(d1_np[bi], temperature=temperatures[bi], top_k=top_ks[bi], top_p=top_ps[bi], min_p=min_ps[bi],
                                      presence_penalty=presence_penalties[bi], repetition_penalty=repetition_penalties[bi],
                                      pen_tokens=pen_tokens_list[bi], rep_tokens=rep_tokens_list[bi])
            draft_toks[bi].append(_sample_from_dist(idxs, probs))
            draft_dists[bi].append((idxs, probs))
      else:
        d1_ids = _fast_host_numpy(d1_out).reshape(-1)
        for bi in range(3): draft_toks[bi].append(int(d1_ids[bi]))
    else:
      # Transition step (e.g. a slot came from B=1 d=3 or B=2 d=2 with prev_acc >= 2): catch up via solo draft JITs.
      for bi, s in enumerate(slot_ids):
        dt_b = self._solo_draft1_for_slot(s, last_toks[bi], start_poses[bi], prev_accs[bi], prev_toks_list[bi],
                                          temperatures[bi], top_ks[bi], top_ps[bi], min_ps[bi], is_greedy[bi], full_v,
                                          presence_penalties[bi], repetition_penalties[bi], pen_tokens_list[bi], rep_tokens_list[bi])
        if dt_b is None: return None
        draft_toks[bi].append(dt_b[0])
        if dt_b[1] is not None: draft_dists[bi].append(dt_b[1])

    ver_toks_flat: list[int] = []
    ver_pos_flat: list[int] = []
    ver_bt_sids: list[int] = []
    ver_temps_flat: list[float] = []
    cand_seqs: list[list[int]] = []
    prev_cached: list[list[int]] = []
    for bi, s in enumerate(slot_ids):
      sr = self.slot_runners[s]
      ver_toks_flat.append(last_toks[bi])
      ver_toks_flat.extend(draft_toks[bi])
      ver_pos_flat.extend(start_poses[bi] + j for j in range(T_ver))
      ver_bt_sids.extend([s] * T_ver)
      ver_temps_flat.extend([temperatures[bi]] * T_ver)
      cand_seqs.append(list(histories[bi][:start_poses[bi] + 1]) + draft_toks[bi])
      sr._ring_hwm = max(sr._ring_hwm, start_poses[bi] + T_ver)
      prev_cached.append(sr._cached_tokens)
      if sr.recurrent: sr._cached_tokens = []

    if self.batch_ple_writes:
      for write in self.batch_ple_writes:
        write(slot_ids, cand_seqs, start_poses, T_tot, n_toks_per_slot=T_ver)
    v_tok_t = self._sb_i32_tensor(self._bmtp_tok_bufs, 300 + T_tot, (1, T_tot), ver_toks_flat)
    v_sid_t = self._sb_i32_tensor(self._bmtp_sid_bufs, 3, (3,), list(slot_ids), self._bmtp_sid_last)
    v_pos_t = self._sb_i32_tensor(self._bmtp_pos_bufs, 300 + T_tot, (T_tot,), ver_pos_flat)
    v_bt_t = self._sb_bt_tensor(T_tot, ver_bt_sids, bufs=self._bmtp3_vbt_bufs, last=self._bmtp3_vbt_last)
    v_temp_t = self._sb_f32_tensor(self._bmtp_temp_bufs, 300 + T_tot, (T_tot,), ver_temps_flat, self._bmtp_temp_last)
    v_max_pos_v = self._v_start_pos.bind(max(start_poses) + T_ver - 1)
    ver_out = _realize_ret(bmtp.b3_verify_jit(v_tok_t, v_sid_t, v_pos_t, v_bt_t, v_temp_t, v_max_pos_v))

    v_use_cands = (ver_out.dtype != dtypes.int32)
    ver_np_all = _fast_host_numpy(ver_out, rows=T_tot) if v_use_cands else None
    ver_ids_all = None if v_use_cands else [int(x) for x in _fast_host_numpy(ver_out).reshape(-1)]
    steps_out: list[list[int]] = []
    accs_out: list[int] = []
    for bi in range(3):
      base = bi * T_ver
      step_b: list[int] = []
      n_acc = 0
      if v_use_cands:
        assert ver_np_all is not None
        pp_b, rp_b = presence_penalties[bi], repetition_penalties[bi]
        cur_pen = (set(pen_tokens_list[bi]) if pen_tokens_list[bi] is not None else set()) if pp_b != 0.0 else None
        cur_rep = (list(rep_tokens_list[bi][-_PENALTY_LAST_N:]) if rep_tokens_list[bi] is not None else []) if rp_b != 1.0 else None
        if is_greedy[bi]:
          vj = _cands_argmax_pen(ver_np_all[base], pp_b, rp_b, cur_pen, cur_rep)
          if draft_toks[bi][0] == vj:
            step_b.append(vj); n_acc = 1
            if cur_pen is not None: cur_pen.add(vj)
            if cur_rep is not None: cur_rep = [*cur_rep[-(_PENALTY_LAST_N - 1):], vj]
            step_b.append(_cands_argmax_pen(ver_np_all[base + 1], pp_b, rp_b, cur_pen, cur_rep))
          else:
            step_b.append(vj)
        else:
          dj = draft_toks[bi][0]
          p_idxs, p_probs = _cands_dist(ver_np_all[base], temperature=temperatures[bi], top_k=top_ks[bi], top_p=top_ps[bi], min_p=min_ps[bi],
                                        presence_penalty=pp_b, repetition_penalty=rp_b, pen_tokens=cur_pen, rep_tokens=cur_rep)
          q_idxs, q_probs = draft_dists[bi][0]
          p_map = {int(i): float(p) for i, p in zip(p_idxs, p_probs)}
          q_map = {int(i): float(q) for i, q in zip(q_idxs, q_probs)}
          p_d, q_d = p_map.get(dj, 0.0), q_map.get(dj, 0.0)
          if q_d > 0.0 and random.random() * q_d < p_d:
            step_b.append(dj); n_acc = 1
            if cur_pen is not None: cur_pen.add(dj)
            if cur_rep is not None: cur_rep = [*cur_rep[-(_PENALTY_LAST_N - 1):], dj]
            pb_idxs, pb_probs = _cands_dist(ver_np_all[base + 1], temperature=temperatures[bi], top_k=top_ks[bi], top_p=top_ps[bi], min_p=min_ps[bi],
                                            presence_penalty=pp_b, repetition_penalty=rp_b, pen_tokens=cur_pen, rep_tokens=cur_rep)
            step_b.append(_sample_from_dist(pb_idxs, pb_probs))
          else:
            res_p = np.array([max(0.0, p_map[int(i)] - q_map.get(int(i), 0.0)) for i in p_idxs], dtype=np.float64)
            rs = float(res_p.sum())
            step_b.append(_sample_from_dist(p_idxs, res_p / rs) if rs > 1e-12 else _sample_from_dist(p_idxs, p_probs))
      else:
        assert ver_ids_all is not None
        vj = ver_ids_all[base]
        if draft_toks[bi][0] == vj:
          step_b.append(vj); n_acc = 1; step_b.append(ver_ids_all[base + 1])
        else:
          step_b.append(vj)
      steps_out.append(step_b)
      accs_out.append(n_acc)

    for bi, s in enumerate(slot_ids):
      if accs_out[bi] < depth:
        sr_mtp = self.slot_runners[s].mtp
        assert sr_mtp is not None
        sr_mtp.rollback_jits[accs_out[bi]]()

    self.mtp_stats["steps"] += 1
    self.mtp_stats["drafts"] += 3 * depth
    self.mtp_stats["accepted"] += sum(accs_out)
    self.mtp_stats["tokens"] += sum(len(st) for st in steps_out)
    self.mtp_stats[f"depth{depth}"] = self.mtp_stats.get(f"depth{depth}", 0) + 1
    if full_v: self.mtp_stats["full_vocab_steps"] = self.mtp_stats.get("full_vocab_steps", 0) + 1
    if vocab_wins is not None:
      for bi in range(3):
        if vocab_wins[bi] is not None: vocab_wins[bi].observe(steps_out[bi])
    out_res: list[tuple[list[int], int, list[int], int]] = []
    for bi, s in enumerate(slot_ids):
      sr = self.slot_runners[s]
      pc = prev_cached[bi]
      if len(pc) == start_poses[bi]:
        pc.append(last_toks[bi])
        if accs_out[bi] > 0: pc.extend(draft_toks[bi][:accs_out[bi]])
        sr._cached_tokens = pc
      else:
        sr._cached_tokens = list(histories[bi][:start_poses[bi] + 1]) + draft_toks[bi][:accs_out[bi]]
      out_res.append((steps_out[bi], accs_out[bi], draft_toks[bi][:accs_out[bi]], depth))
    return out_res

  def decode_static_batch(self, slot_ids:tuple[int, ...], tokens:list[int], start_poses:list[int],
                          histories:Sequence[Sequence[int]], temperatures:list[float]) -> tuple[Any, ...]:
    self._flush_slot_rollbacks(slot_ids)
    B = len(slot_ids)
    B_pad = self._static_bucket_for(B)
    assert B_pad is not None, f"no static_batch_jit available for B={B}"
    bjit = self.static_batch_jits[B_pad]
    prev_cached: list[list[int]] = []
    for bi, s in enumerate(slot_ids):
      sr = self.slot_runners[s]
      if self.page_manager is not None: self.page_manager.allocate_for_range(s, 0, start_poses[bi] + 1)
      sr._ring_hwm = max(sr._ring_hwm, start_poses[bi] + 1)
      prev_cached.append(sr._cached_tokens)
      if sr.recurrent: sr._cached_tokens = []
    if self.batch_ple_writes:
      for write in self.batch_ple_writes: write(slot_ids, histories, start_poses, B_pad)
    if B == B_pad:
      tok_pad, sid_pad, pos_pad, temp_pad = tokens, list(slot_ids), start_poses, temperatures
    else:
      pad = B_pad - B
      tok_pad = [*tokens, *([0] * pad)]
      sid_pad = [*slot_ids, *([-1] * pad)]
      pos_pad = [*start_poses, *([0] * pad)]
      temp_pad = [*temperatures, *([0.0] * pad)]
    inp = self._sb_i32_tensor(self._sb_tok_bufs, B_pad, (1, B_pad), tok_pad)
    sids_t = self._sb_i32_tensor(self._sb_sid_bufs, B_pad, (B_pad,), sid_pad, self._sb_sid_last)
    pos_t = self._sb_i32_tensor(self._sb_pos_bufs, B_pad, (B_pad,), pos_pad)
    temp_t = self._sb_f32_tensor(self._sb_temp_bufs, B_pad, (B_pad,), temp_pad, self._sb_temp_last)
    if self.page_manager is not None and self.max_pages > 0:
      bt_t = self._sb_bt_tensor(B_pad, sid_pad)
      max_pos_v = self._v_start_pos.bind(max(start_poses))
      raw_out = _realize_ret(bjit(inp, sids_t, pos_t, bt_t, temp_t, max_pos_v))
    else:
      raw_out = _realize_ret(bjit(inp, sids_t, pos_t, temp_t))
    if isinstance(raw_out, (tuple, list)):
      outs: tuple[Any, ...] = tuple(raw_out[:B])
    elif raw_out.dtype == dtypes.int32:
      sb = raw_out.uop.storage_base
      if (raw_out.uop.is_realized and sb.op is Ops.BUFFER and isinstance(raw_out.device, str)
          and (hmv := sb.buffer._host_mv()) is not None and (off := raw_out.uop.contiguous_view_offset()) is not None):
        Device[raw_out.device].synchronize()
        iv = hmv[off:off + 4 * B].cast("i")
        outs = tuple(_HostToken(int(iv[bi])) for bi in range(B))
      else:
        arr_np = raw_out.numpy().reshape(-1)
        outs = tuple(_HostToken(int(arr_np[bi])) for bi in range(B))
    else:
      arr_np = _fast_host_numpy(raw_out, rows=B)
      outs = tuple(_HostArray(arr_np[bi], raw_out.dtype) for bi in range(B))
    for bi, s in enumerate(slot_ids):
      sr = self.slot_runners[s]
      pc = prev_cached[bi]
      if len(pc) == start_poses[bi]:
        pc.append(tokens[bi])
        sr._cached_tokens = pc
      else:
        sr._cached_tokens = list(histories[bi][:start_poses[bi] + 1])
    return outs

  def decode_batch(self, slot_ids:tuple[int, ...], tokens:list[int], start_poses:list[int],
                   histories:list[list[int]], temperatures:list[float]) -> tuple[Tensor, ...]:
    if self.static_batch_jits and self._static_bucket_for(len(slot_ids)) is not None:
      return self.decode_static_batch(slot_ids, tokens, start_poses, histories, temperatures)
    self._flush_slot_rollbacks(slot_ids)
    bjit = self.get_batch_decode_jit(slot_ids)
    assert bjit is not None, f"no batch_decode_jit available for slot_ids={slot_ids}"
    for bi, s in enumerate(slot_ids):
      sr = self.slot_runners[s]
      max_cs = sr._buckets[-1] if sr._buckets else 1
      for write in sr.ple_writes: write(histories[bi], start_poses[bi], 1, max_cs)
      sr._ring_hwm = max(sr._ring_hwm, start_poses[bi] + 1)
      if sr.recurrent: sr._cached_tokens = []
    inp = self._batch_tok_tensor(tokens)
    temps = [self._temp_tensor(bi, t) for bi, t in enumerate(temperatures)]
    sps = [UOp.variable(f"start_pos_{bi}", 0, self.max_context - 1).bind(sp) for bi, sp in enumerate(start_poses)]
    outs = _realize_ret(bjit(inp, *temps, *sps))
    if not isinstance(outs, tuple): outs = tuple(outs) if isinstance(outs, list) else (outs,)
    for bi, s in enumerate(slot_ids):
      self.slot_runners[s]._cached_tokens = list(histories[bi][:start_poses[bi] + 1])
    return outs

  def _warm_pipe_stage_slot0(self, pcs:int) -> None:
    stage_slots = self._get_pipe_stage_jits(pcs)
    st_jits = stage_slots[0]
    v_sp, v_toks = UOp.variable("start_pos", 0, self.max_context - 1), UOp.variable("toks", 1, pcs)
    temp_pf = self._temp_pf_tensor(0.0) if self._pipe_out_dev is not None else self._temp_tensor(0, 0.0)
    max_cs = self._buckets[-1] if self._buckets else 1
    inp_pool = self._get_pipe_inp_bufs(pcs, 2 * len(stage_slots)) if Device.DEFAULT == "AMD" else None
    for i in range(2):
      toks = [i] * pcs
      for write in self.ple_writes: write(toks, 0, pcs, max_cs)
      if inp_pool is not None:
        b = inp_pool[i % len(inp_pool)]
        hmv = b._host_mv()
        assert hmv is not None
        hmv[:] = memoryview(array.array("i", toks)).cast("B")
        inp = Tensor(UOp.from_buffer(b, dtypes.int32).reshape(1, pcs))[:, :v_toks.bind(pcs)]
      else:
        inp = Tensor([toks], dtype="int32")[:, :v_toks.bind(pcs)].contiguous()
      sp_b, tok_b = v_sp.bind(0), v_toks.bind(pcs)
      with self._prefill_cu_ctx(pcs):
        state = st_jits[0](inp, sp_b)
        for sj in st_jits[1:-1]:
          state = sj(*(state if isinstance(state, tuple) else (state,)), sp_b, tok_b)
        st_jits[-1](*(state if isinstance(state, tuple) else (state,)), temp_pf, sp_b, tok_b).realize()
      self._cached_tokens.clear()
      self._cached_media = ()
      self._checkpoints.clear()
    self._sync_pipe_stage_clones(stage_slots)

  def prelink_jits(self, *, eager_all:bool|None=None) -> int:
    """Pre-links peak captured JITs (0 extra VRAM via shared scratch pools, fast --jit startup).
    By default (`PRELINK_ALL=0`), links only `slot 0`'s peak `cs` buckets to size all shared scratch pools before
    `mmproj` placement; all smaller/secondary JITs link lazily on first use with 0 extra VRAM."""
    if eager_all is None: eager_all = bool(getenv("PRELINK_ALL", 0))
    linked = 0
    if not eager_all:
      sr0 = self.slot_runners[0]
      all_cs = sorted({*sr0._pipe_stage_jits, *sr0._pipe_jits, *sr0.jits}, reverse=True)
      if all_cs:
        peak_cs = all_cs[0]
        if peak_cs in sr0._pipe_stage_jits:
          for st_jits in sr0._pipe_stage_jits[peak_cs]:
            for sj in st_jits:
              if _prelink_jit(sj): linked += 1
        if peak_cs in sr0._pipe_jits:
          for pj in sr0._pipe_jits[peak_cs]:
            if _prelink_jit(pj): linked += 1
        if peak_cs in sr0.jits:
          if _prelink_jit(sr0.jits[peak_cs]): linked += 1
      return linked
    all_cs = sorted({cs for sr in self.slot_runners for cs in (*sr._pipe_stage_jits, *sr._pipe_jits, *sr.jits)}, reverse=True)
    for cs in all_cs:
      for sr in self.slot_runners:
        if cs in sr._pipe_stage_jits:
          for st_jits in sr._pipe_stage_jits[cs]:
            for sj in st_jits:
              if _prelink_jit(sj): linked += 1
        if cs in sr._pipe_jits:
          for pj in sr._pipe_jits[cs]:
            if _prelink_jit(pj): linked += 1
        if cs in sr.jits:
          if _prelink_jit(sr.jits[cs]): linked += 1
    for sr in self.slot_runners:
      for cs in sorted(sr._embed_toks_jits, reverse=True):
        if _prelink_jit(sr._embed_toks_jits[cs]): linked += 1
      for cs in sorted(sr._embd_step_jits, reverse=True):
        if _prelink_jit(sr._embd_step_jits[cs]): linked += 1
      for cs in sorted(sr._embd_stage0_jits, reverse=True):
        for es0 in sr._embd_stage0_jits[cs]:
          if _prelink_jit(es0): linked += 1
      if sr.mtp is not None:
        for grp in (sr.mtp.verify_jits, sr.mtp.draft3_jits or {}, sr.mtp.draft2_jits or {}, sr.mtp.draft_jits,
                    sr.mtp.draft3_full_jits or {}, sr.mtp.draft2_full_jits or {}, sr.mtp.draft_full_jits or {},
                    sr.mtp.rollback_jits, sr.mtp.sync_pending_jits):
          for j in grp.values():
            if _prelink_jit(j): linked += 1
        if sr.mtp.draft_chain_jit is not None and _prelink_jit(sr.mtp.draft_chain_jit): linked += 1
        if sr.mtp.draft_chain_full_jit is not None and _prelink_jit(sr.mtp.draft_chain_full_jit): linked += 1
    for b in sorted(self.static_batch_jits, reverse=True):
      if _prelink_jit(self.static_batch_jits[b]): linked += 1
    for bj in self.batch_decode_jits.values():
      if _prelink_jit(bj): linked += 1
    if self.batch_mtp is not None:
      for grp in (self.batch_mtp.verify_jits, self.batch_mtp.draft2_jits or {}, self.batch_mtp.draft_jits,
                  self.batch_mtp.draft2_full_jits or {}, self.batch_mtp.draft_full_jits or {},
                  self.batch_mtp.b3_draft_jits or {}, self.batch_mtp.b3_draft_full_jits or {}):
        for j in grp.values():
          if _prelink_jit(j): linked += 1
      if self.batch_mtp.draft_chain_jit is not None and _prelink_jit(self.batch_mtp.draft_chain_jit): linked += 1
      if self.batch_mtp.draft_chain_full_jit is not None and _prelink_jit(self.batch_mtp.draft_chain_full_jit): linked += 1
      if self.batch_mtp.b3_verify_jit is not None and _prelink_jit(self.batch_mtp.b3_verify_jit): linked += 1
    return linked

  def warmup(self, prefill:int=1):
    if self._slot_runners is not None:
      sr0 = self._slot_runners[0]
      sr0.warmup(prefill)
      if self.max_context >= 4: sr0.decode_one(0, 1, [0, 0], temperature=0.0)
      clone_src_mtp = sr0 if sr0.mtp is not None else None
      clone_src_nomtp = sr0 if sr0.mtp is None else None
      for sr in self._slot_runners[1:]:
        csrc = clone_src_mtp if sr.mtp is not None else clone_src_nomtp
        if not (self._share_slot_jits and csrc is not None and _clone_slot_jits(csrc, sr)):
          sr.warmup(prefill)
          if sr.mtp is not None and clone_src_mtp is None: clone_src_mtp = sr
          if sr.mtp is None and clone_src_nomtp is None: clone_src_nomtp = sr
        if self.max_context >= 4: sr.decode_one(0, 1, [0, 0], temperature=0.0)
      if self.max_context >= 4:
        b_list = sorted(self.static_batch_jits) if self.static_batch_jits else list(range(2, min(self.n_slots, self.max_batch_decode) + 1))
        for b in b_list:
          if b > self.n_slots: continue
          slot_ids = tuple(range(b))
          if self.get_batch_decode_jit(slot_ids) is not None:
            for i in range(2):
              self.decode_batch(slot_ids, [i] * b, [1] * b, [[i, i]] * b, [0.0] * b)
      if self.batch_mtp is not None and self.max_context >= 16 and self.n_slots >= 2 and self.page_manager is not None:
        bmtp = self.batch_mtp
        n_bmtp_warm = 3 if (bmtp.b3_verify_jit is not None and self.n_slots >= 3) else 2
        for s in range(n_bmtp_warm): self.page_manager.allocate_for_range(s, 0, bmtp.h_stride + 6)
        v_sp, v_sp2 = self._v_start_pos, self._v_start_pos2
        d_temp_t = self._sb_f32_tensor(self._bmtp_temp_bufs, 2, (2,), [0.0, 0.0], self._bmtp_temp_last)
        for _ in range(2):
          for K_m, dj in bmtp.draft_jits.items():
            T_d = 2 * K_m
            tok_t = self._sb_i32_tensor(self._bmtp_tok_bufs, T_d, (1, T_d), [0] * T_d)
            hidx_t = self._sb_i32_tensor(self._bmtp_hidx_bufs, T_d, (T_d,), [0] * T_d)
            pos_t = self._sb_i32_tensor(self._bmtp_pos_bufs, T_d, (T_d,), [1 + (j % K_m) for j in range(T_d)])
            bt_t = self._sb_bt_tensor(T_d, [0] * K_m + [1] * K_m, bufs=self._bmtp_bt_bufs, last=self._bmtp_bt_last)
            _realize_ret(dj(tok_t, hidx_t, pos_t, bt_t, d_temp_t, v_sp.bind(1 + K_m)))
          if bmtp.draft_chain_jit is not None:
            tok_t = self._sb_i32_tensor(self._bmtp_tok_bufs, 2, (1, 2), [0, 0])
            pos2_t = self._sb_i32_tensor(self._bmtp_pos2_bufs, 2, (2,), [2, 2])
            bt2_t = self._sb_bt_tensor(2, [0, 1], bufs=self._bmtp_bt2_bufs, last=self._bmtp_bt2_last)
            _realize_ret(bmtp.draft_chain_jit(tok_t, pos2_t, bt2_t, d_temp_t, v_sp.bind(2)))
          if bmtp.draft2_jits is not None:
            pos2_t = self._sb_i32_tensor(self._bmtp_pos2_bufs, 2, (2,), [4, 4])
            bt2_t = self._sb_bt_tensor(2, [0, 1], bufs=self._bmtp_bt2_bufs, last=self._bmtp_bt2_last)
            for K_m, d2j in bmtp.draft2_jits.items():
              T_d = 2 * K_m
              tok_t = self._sb_i32_tensor(self._bmtp_tok_bufs, T_d, (1, T_d), [0] * T_d)
              hidx_t = self._sb_i32_tensor(self._bmtp_hidx_bufs, T_d, (T_d,), [0] * T_d)
              pos_t = self._sb_i32_tensor(self._bmtp_pos_bufs, T_d, (T_d,), [1 + (j % K_m) for j in range(T_d)])
              bt_t = self._sb_bt_tensor(T_d, [0] * K_m + [1] * K_m, bufs=self._bmtp_bt_bufs, last=self._bmtp_bt_last)
              _realize_ret(d2j(tok_t, hidx_t, pos_t, bt_t, pos2_t, bt2_t, d_temp_t, v_sp.bind(1 + K_m), v_sp2.bind(4)))
          for T_v, vj in bmtp.verify_jits.items():
            T_tot = 2 * T_v
            if self.batch_ple_writes:
              for write in self.batch_ple_writes: write((0, 1), [[0] * (T_v + 2), [0] * (T_v + 2)], [1, 1], T_tot, n_toks_per_slot=T_v)
            tok_t = self._sb_i32_tensor(self._bmtp_tok_bufs, 100 + T_tot, (1, T_tot), [0] * T_tot)
            sid_t = self._sb_i32_tensor(self._bmtp_sid_bufs, 2, (2,), [0, 1], self._bmtp_sid_last)
            pos_t = self._sb_i32_tensor(self._bmtp_pos_bufs, 100 + T_tot, (T_tot,), [1 + (j % T_v) for j in range(T_tot)])
            bt_t = self._sb_bt_tensor(T_tot, [0] * T_v + [1] * T_v, bufs=self._bmtp_bt_bufs, last=self._bmtp_bt_last)
            temp_t = self._sb_f32_tensor(self._bmtp_temp_bufs, 100 + T_tot, (T_tot,), [0.0] * T_tot, self._bmtp_temp_last)
            _realize_ret(vj(tok_t, sid_t, pos_t, bt_t, temp_t, v_sp.bind(1 + T_v)))
          if bmtp.b3_verify_jit is not None and bmtp.b3_draft_jits is not None and self.n_slots >= 3:
            d3_temp_t = self._sb_f32_tensor(self._bmtp_temp_bufs, 3, (3,), [0.0, 0.0, 0.0], self._bmtp_temp_last)
            for K_m, dj in bmtp.b3_draft_jits.items():
              T_d = 3 * K_m
              tok_t = self._sb_i32_tensor(self._bmtp_tok_bufs, 200 + T_d, (1, T_d), [0] * T_d)
              hidx_t = self._sb_i32_tensor(self._bmtp_hidx_bufs, 200 + T_d, (T_d,), [0] * T_d)
              pos_t = self._sb_i32_tensor(self._bmtp_pos_bufs, 200 + T_d, (T_d,), [1 + (j % K_m) for j in range(T_d)])
              bt_t = self._sb_bt_tensor(T_d, [0] * K_m + [1] * K_m + [2] * K_m, bufs=self._bmtp3_bt_bufs, last=self._bmtp3_bt_last)
              _realize_ret(dj(tok_t, hidx_t, pos_t, bt_t, d3_temp_t, v_sp.bind(1 + K_m)))
            T_v, T_tot = 2, 6
            if self.batch_ple_writes:
              for write in self.batch_ple_writes: write((0, 1, 2), [[0] * 4, [0] * 4, [0] * 4], [1, 1, 1], T_tot, n_toks_per_slot=T_v)
            tok_t = self._sb_i32_tensor(self._bmtp_tok_bufs, 300 + T_tot, (1, T_tot), [0] * T_tot)
            sid_t = self._sb_i32_tensor(self._bmtp_sid_bufs, 3, (3,), [0, 1, 2], self._bmtp_sid_last)
            pos_t = self._sb_i32_tensor(self._bmtp_pos_bufs, 300 + T_tot, (T_tot,), [1 + (j % T_v) for j in range(T_tot)])
            bt_t = self._sb_bt_tensor(T_tot, [0] * T_v + [1] * T_v + [2] * T_v, bufs=self._bmtp3_vbt_bufs, last=self._bmtp3_vbt_last)
            temp_t = self._sb_f32_tensor(self._bmtp_temp_bufs, 300 + T_tot, (T_tot,), [0.0] * T_tot, self._bmtp_temp_last)
            _realize_ret(bmtp.b3_verify_jit(tok_t, sid_t, pos_t, bt_t, temp_t, v_sp.bind(1 + T_v)))
      # Pre-link all cloned slot prefill/pipe JITs (sharing scratch pools -> 0 extra VRAM, 0 first-call link_linear pause).
      self.prelink_jits()
      for s, sr in enumerate(self._slot_runners):
        sr._cached_tokens.clear()
        sr._cached_media = ()
        sr._checkpoints.clear()
        sr._ring_hwm = 0
        if self.page_manager is not None: self.page_manager.free_slot(s)
      return
    full = bool(getenv("WARMUP_FULL", 0))
    max_cs = self._buckets[-1] if self._buckets else 1
    pipe_avail = PIPE_OVERLAP.value and self._pipe_stages >= 2 and bool(self._caches)
    if pipe_avail:
      if prefill == 1:
        # Warm 512 first (allocates shared _pipe_stage_scratch_pools at max size once), then 256 (0 extra scratch VRAM).
        warm_pipe_cs = [cs for cs in (512, 256) if cs <= max_cs and cs in self._buckets
                        and self.max_context - 1 >= ((cs + 1) if self._pipe_stage_fxns is not None else (2 * cs))
                        and (self._pipe_stage_fxns is not None or full or cs == 512)]
      else:
        p_one = self._pipe_overlap_cs(max_cs, prefill)
        warm_pipe_cs = [p_one] if p_one is not None else []
    else:
      warm_pipe_cs = []
    max_pipe_cs = max(warm_pipe_cs) if warm_pipe_cs else None
    with Context(PIPE_OVERLAP=0):
      warm_buckets: list[int] = []
      for cs in self._buckets:
        if prefill <= 0: break
        if max_pipe_cs is not None and cs > max_pipe_cs and not full: continue
        warm_buckets.append(cs)
        if prefill != 1 and cs >= prefill: break
      # Warm largest prefill bucket first so the shared prefill scratch pool allocates at max size once, then decode (cs=1).
      for cs in (*reversed(warm_buckets), 1):
        for i in range(2):
          next(self.generate([i] * min(cs, self.max_context - 1), chunk_size=cs, checkpoint=False))
          self._cached_tokens.clear()
          self._cached_media = ()
          self._checkpoints.clear()
    for pcs in warm_pipe_cs:
      n_tok = min(min(self._pipe_stages, 3) * pcs, self.max_context - 1)
      if n_tok >= 2 * pcs:
        if self._pipe_stage_fxns is not None:
          self._warm_pipe_stage_slot0(pcs)
          with Context(PIPE_OVERLAP_256_MAX=(self.max_context if pcs == 256 else 0)):
            next(self.generate([2] * n_tok, chunk_size=pcs, checkpoint=False))
          self._cached_tokens.clear()
          self._cached_media = ()
          self._checkpoints.clear()
        else:
          with Context(PIPE_OVERLAP_256_MAX=(self.max_context if pcs == 256 else 0)):
            for i in range(3):
              next(self.generate([i] * n_tok, chunk_size=pcs, checkpoint=False))
              self._cached_tokens.clear()
              self._cached_media = ()
              self._checkpoints.clear()
    if self.mtp is not None and self.max_context >= 16:
      v_sp = UOp.variable("start_pos", 0, self.max_context - 1)
      v_sp2 = UOp.variable("start_pos2", 0, self.max_context - 1)
      v_sp3 = UOp.variable("start_pos3", 0, self.max_context - 1)
      temp = self._temp_pf_tensor(0.0)
      for _ in range(2):
        for k, dj in self.mtp.draft_jits.items(): _realize_ret(dj(self._mtp_tok_tensor([0] * k), temp, v_sp.bind(1)))
        if self.mtp.draft_chain_jit is not None: _realize_ret(self.mtp.draft_chain_jit(self._mtp_tok_tensor([0]), temp, v_sp.bind(2)))
        if self.mtp.draft2_jits is not None:
          for k, d2j in self.mtp.draft2_jits.items(): _realize_ret(d2j(self._mtp_tok_tensor([0] * k), temp, v_sp.bind(1), v_sp2.bind(1 + k)))
        if self.mtp.draft3_jits is not None:
          for k, d3j in self.mtp.draft3_jits.items(): _realize_ret(d3j(self._mtp_tok_tensor([0] * k), temp, v_sp.bind(1), v_sp2.bind(1 + k), v_sp3.bind(2 + k)))
        if self.mtp.draft_full_jits is not None:
          for k, dj in self.mtp.draft_full_jits.items(): _realize_ret(dj(self._mtp_tok_tensor([0] * k), temp, v_sp.bind(1)))
        if self.mtp.draft_chain_full_jit is not None: _realize_ret(self.mtp.draft_chain_full_jit(self._mtp_tok_tensor([0]), temp, v_sp.bind(2)))
        if self.mtp.draft2_full_jits is not None:
          for k, d2j in self.mtp.draft2_full_jits.items(): _realize_ret(d2j(self._mtp_tok_tensor([0] * k), temp, v_sp.bind(1), v_sp2.bind(1 + k)))
        if self.mtp.draft3_full_jits is not None:
          for k, d3j in self.mtp.draft3_full_jits.items(): _realize_ret(d3j(self._mtp_tok_tensor([0] * k), temp, v_sp.bind(1), v_sp2.bind(1 + k), v_sp3.bind(2 + k)))
        for T_v, vj in self.mtp.verify_jits.items():
          if self.mtp.deferred_rollback and self._v_rec_slot is not None:
            _realize_ret(vj(self._mtp_tok_tensor([0] * T_v), temp, v_sp.bind(1), self._v_rec_slot.bind(0)))
          else:
            _realize_ret(vj(self._mtp_tok_tensor([0] * T_v), temp, v_sp.bind(1)))
        for rj in self.mtp.rollback_jits.values(): rj()
        for sj in self.mtp.sync_pending_jits.values(): sj()
      self._cached_tokens.clear()
      self._cached_media = ()
      self._checkpoints.clear()
    self.prelink_jits()

  def warmup_multimodal(self) -> None:
    """Warms multimodal embedding, embd_step, and embd_stage0 JITs on slot 0 for fast --export/--jit reload."""
    sr0 = self._slot_runners[0] if self._slot_runners is not None else self
    if sr0._embed_toks_fn is None or sr0._embd_step_fxn is None: return
    embd_dim = int(getattr(self, "_embd_dim", 0) or getattr(sr0, "_embd_dim", 0))
    if embd_dim <= 0: return
    if self.page_manager is not None:
      self.page_manager.allocate_for_range(0, 0, min(self.max_context - 1, max(sr0._buckets) * 2))
      if sr0._sync_slot_bt_fn is not None: sr0._sync_slot_bt_fn(0, list(self.page_manager.get_block_table(0)))
    v_sp = UOp.variable("start_pos", 0, sr0.max_context - 1)
    temp_pf = sr0._temp_pf_tensor(0.0) if sr0._pipe_out_dev is not None else sr0._temp_tensor(0, 0.0)
    max_cs = sr0._buckets[-1] if sr0._buckets else 1
    warm_cs = [cs for cs in sr0._buckets if cs <= max_cs]
    with Context(PIPE_OVERLAP=0):
      for cs in reversed(warm_cs):
        v_t = UOp.variable("toks", 1, cs)
        if cs not in sr0._embed_toks_jits:
          et_j = TinyJit(lambda t_in, vt, _fn=sr0._embed_toks_fn: _fn(t_in, vt))
          et_j._scratch_pool = sr0._embed_toks_scratch_pool
          sr0._embed_toks_jits[cs] = et_j
        et_jit = sr0._embed_toks_jits[cs]
        es_jit = sr0._get_embd_step_jit(cs)
        x0 = Tensor.zeros(1, cs, embd_dim, dtype=dtypes.float32).realize()
        for i in range(2):
          if sr0.ple_writes:
            for write in sr0.ple_writes: write([i] * cs, 0, cs, max_cs)
          _ = et_jit(Tensor([[i] * cs], dtype="int32"), v_t.bind(cs)).realize()
          _ = es_jit(x0, temp_pf, v_sp.bind(0), v_t.bind(cs)).realize()
    if sr0._embd_stage0_fxn is not None:
      for pcs in sorted(sr0._pipe_stage_jits.keys(), reverse=True):
        v_t = UOp.variable("toks", 1, pcs)
        es0_slots = sr0._get_embd_stage0_jits(pcs)
        x0 = Tensor.zeros(1, pcs, embd_dim, dtype=dtypes.float32).realize()
        for i in range(2):
          if sr0.ple_writes:
            for write in sr0.ple_writes: write([i] * pcs, 0, pcs, max_cs)
          _ = es0_slots[0](x0, v_sp.bind(0), v_t.bind(pcs))
        sr0._sync_single_slot_clones(es0_slots)
    sr0._cached_tokens.clear(); sr0._cached_media = (); sr0._checkpoints.clear(); sr0._ring_hwm = 0
    if self.page_manager is not None: self.page_manager.free_slot(0)
    self.prelink_jits()

  def get_start_pos(self, tokens:list[int], media_spans:tuple[MediaSpan, ...]=(), max_len:int|None=None) -> int:
    if self._slot_runners is not None: return self._slot_runners[0].get_start_pos(tokens, media_spans=media_spans, max_len=max_len)
    if self.recurrent: return self._find_recurrent_match(tokens, media_spans, max_len=max_len)[0]
    limit = max(len(tokens) - 1, 0) if max_len is None else min(max_len, len(tokens))
    if self.page_manager is not None:
      limit = min(limit, len(self.page_manager.get_block_table(self._slot_idx)) * self.page_manager.page_size)
    if limit <= 0: return 0
    prefix_len = sum(1 for _ in itertools.takewhile(lambda ab: ab[0] == ab[1], zip(tokens[:limit], self._cached_tokens)))
    if media_spans or self._cached_media:
      a, b = media_spans, self._cached_media
      for i in range(max(len(a), len(b))):
        if i >= len(a): prefix_len = min(prefix_len, b[i][0]); break
        if i >= len(b): prefix_len = min(prefix_len, a[i][0]); break
        if a[i] != b[i]: prefix_len = min(prefix_len, min(a[i][0], b[i][0])); break
      for off, ny, nx, _ in a:
        if off < prefix_len < off + ny * nx: prefix_len = off
    hwm = max(self._ring_hwm, len(self._cached_tokens))
    return prefix_len if not self.ring or hwm <= self.ring or hwm - prefix_len <= self.ring - self.sw + 1 else 0

  def generate(self, tokens:list[int], chunk_size:int|None=None, temperature:float=0.0, top_k:int=0, top_p:float=1.0, min_p:float=0.0,
               presence_penalty:float=0.0, repetition_penalty:float=1.0, loop_guard:bool|str=False,
               think_start_id:int|None=None, think_end_id:int|None=None, start_in_think:bool=True,
               cancelled:Callable[[], bool]|None=None, checkpoint:bool=True,
               images:list[tuple[int, Tensor, int, int, str]]|None=None):
    if self._slot_runners is not None:
      yield from self._slot_runners[0].generate(tokens, chunk_size=chunk_size, temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p,
                                                presence_penalty=presence_penalty, repetition_penalty=repetition_penalty, loop_guard=loop_guard,
                                                think_start_id=think_start_id, think_end_id=think_end_id, start_in_think=start_in_think,
                                                cancelled=cancelled, checkpoint=checkpoint, images=images)
      return
    max_cs = self._buckets[-1] if self._buckets else 1
    chunk_size = min(chunk_size, max_cs) if chunk_size is not None else max_cs
    default_dev = Device.canonicalize(Device.DEFAULT)
    v_start_pos = self._v_start_pos
    v_start_pos2 = self._v_start_pos2
    v_start_pos3 = self._v_start_pos3
    self._mtp_rec_slot = 0
    v_toks = {cs: UOp.variable("toks", 1, cs) for cs in self._buckets}
    temp = Tensor([temperature])
    media_spans: tuple[MediaSpan, ...] = tuple((off, ny, nx, sha) for off, _, ny, nx, sha in images) if images else ()
    if images:
      if self._set_mrope_fn is not None:
        self._set_mrope_fn([(off, ny, nx) for off, _, ny, nx, _ in images], len(tokens))
        self._mrope_dirty = True
    elif self._mrope_dirty:
      if self._set_mrope_fn is not None: self._set_mrope_fn(None, len(tokens))
      self._mrope_dirty = False
    if self.recurrent:
      start_pos, snap = self._find_recurrent_match(tokens, media_spans)
      if snap is not None: _restore_states(self._get_recurrent_states(), snap)
      # Invalidate any checkpoints past start_pos since KV entries [start_pos:] will be overwritten.
      self._checkpoints = [cp for cp in self._checkpoints if len(cp[0]) <= start_pos and tokens[:len(cp[0])] == cp[0]
                           and _media_in_prefix(media_spans, len(cp[0])) == cp[1]]
      self._cached_tokens = tokens[:start_pos]
      self._cached_media = _media_in_prefix(media_spans, start_pos)
    else:
      start_pos = self.get_start_pos(tokens, media_spans)
      self._cached_tokens = self._cached_tokens[:start_pos]
      self._cached_media = _media_in_prefix(media_spans, start_pos)
    if start_pos == 0: self._ring_hwm = 0
    out, prompt_len, saved_prefill_cp, ple_written_to, pipe_in_flight = None, len(tokens), False, start_pos, False
    lg_m = (loop_guard.strip().lower() if isinstance(loop_guard, str) else ('active' if loop_guard else 'off'))
    gen_lg = _LoopGuard(think_start_id=think_start_id, think_end_id=think_end_id, start_in_think=start_in_think, shadow=(lg_m == 'shadow')) if lg_m != 'off' else None
    self._last_loop_guard = gen_lg
    temp_pf = Tensor([temperature], device=self._pipe_out_dev).realize() if (
      self._pipe_out_dev is not None and (prompt_len - start_pos > 1 or not self._caches)) else temp
    default_dev = Device.canonicalize(Device.DEFAULT)
    # Native MTP state (zero overhead when self.mtp is None)
    mtp = self.mtp
    temp_mtp = self._temp_pf_tensor(temperature) if mtp is not None else temp
    mtp_prev_acc, mtp_prev_toks, mtp_prev_pos = 0, [], 0
    mtp_in_step, mtp_step_depth, mtp_step_yielded = False, 0, 0
    mtp_adaptive = bool(MTP_ADAPTIVE.value) and not bool(getenv("MTP_FIXED", 0))
    mtp_ctrl = _AdaptiveMTP(mtp.max_draft, enabled=mtp_adaptive, cost_ratio=float(MTP_COST_RATIO.value)) if mtp is not None else None
    mtp_vocab_win = _DraftVocabWindow(mtp.draft_vocab) if (mtp is not None and mtp.has_full_vocab_fallback) else None
    if mtp_vocab_win is not None and tokens: mtp_vocab_win.observe(tokens[-64:])
    is_greedy = (temperature <= 0.0 or top_k == 1 or top_p <= 0.0 or min_p >= 1.0)
    if mtp is not None:
      self.mtp_stats = {"steps": 0, "drafts": 0, "accepted": 0, "tokens": 0, "depth1": 0, "depth2": 0, "depth3": 0, "full_vocab_steps": 0}
    try:
      while len(tokens) < self.max_context:
        if cancelled is not None and cancelled(): return
        if self.page_manager is not None:
          self._ensure_slot_pages(max(len(tokens), start_pos + (mtp.max_draft + 2 if mtp is not None else 1)))
        if self.spec_jit is not None and 0 < start_pos == len(tokens)-1 < self.max_context - self.n_draft - 1:
          res = self.spec_jit(UOp.variable("draft_anchor", 0, self.vocab_size - 1).bind(tokens[-1]),
                              UOp.variable("draft_pos", 1, self.max_context - self.n_draft - 1).bind(start_pos), temp)
          *outs, n = map(int, res.flatten().data())
          start_pos, out, step = start_pos + n + 1, None, outs[:n+1]
        elif (mtp is not None and 0 < start_pos == len(tokens) - 1
              and start_pos < self.max_context - mtp.max_draft - 1
              and (is_greedy or (out is not None and out.dtype != dtypes.int32))):
          assert mtp_ctrl is not None
          depth = min(mtp_ctrl.next_depth(), self.max_context - start_pos - 2)
          mtp_t0 = time.perf_counter()
          # 1. Draft token(s) (also catches up blk.40 KV for any accepted drafts from previous step!)
          k_catch = mtp_prev_acc + 1
          d_in_toks = [*mtp_prev_toks, tokens[-1]]
          d_pos = start_pos - mtp_prev_acc
          full_v = bool(mtp_vocab_win is not None and mtp_vocab_win.use_full)
          d1_jits = mtp.draft_full_jits if (full_v and mtp.draft_full_jits is not None) else mtp.draft_jits
          dchain_jit = mtp.draft_chain_full_jit if (full_v and mtp.draft_chain_full_jit is not None) else mtp.draft_chain_jit
          d2_jits = mtp.draft2_full_jits if (full_v and mtp.draft2_full_jits is not None) else mtp.draft2_jits
          d3_jits = mtp.draft3_full_jits if (full_v and mtp.draft3_full_jits is not None) else mtp.draft3_jits
          draft_toks: list[int] = []
          draft_dists: list[tuple[np.ndarray, np.ndarray]] = []
          if depth >= 3 and d3_jits is not None and k_catch in d3_jits and (is_greedy or mtp.draft2_stochastic):
            d123_out = _realize_ret(d3_jits[k_catch](
              self._mtp_tok_tensor(d_in_toks), temp_mtp, v_start_pos.bind(d_pos), v_start_pos2.bind(start_pos + 1), v_start_pos3.bind(start_pos + 2)))
            draft_toks, draft_dists = _unpack_draftn_out(d123_out, 3, is_greedy, temperature)
          elif depth >= 2 and d2_jits is not None and (is_greedy or mtp.draft2_stochastic):
            d12_out = _realize_ret(d2_jits[k_catch](
              self._mtp_tok_tensor(d_in_toks), temp_mtp, v_start_pos.bind(d_pos), v_start_pos2.bind(start_pos + 1)))
            draft_toks, draft_dists = _unpack_draft2_out(d12_out, is_greedy, temperature)
          else:
            d1_out = _realize_ret(d1_jits[k_catch](self._mtp_tok_tensor(d_in_toks), temp_mtp, v_start_pos.bind(d_pos)))
            d_use_cands = d1_out.dtype != dtypes.int32
            if d_use_cands:
              d1_np = _fast_host_numpy(d1_out)
              dyn_pp, dyn_rp = gen_lg.sync(tokens[prompt_len:]) if gen_lg is not None else (0.0, 1.0)
              eff_pp, eff_rp = max(presence_penalty, dyn_pp), max(repetition_penalty, dyn_rp)
              g_pen = (set(tokens[prompt_len:]) if presence_penalty != 0.0 else (gen_lg.repeated_tokens() if gen_lg is not None and eff_pp != 0.0 else None))
              g_rep = tokens[-_PENALTY_LAST_N:] if eff_rp != 1.0 else None
              if is_greedy:
                d1_tok = _cands_argmax_pen(d1_np, eff_pp, eff_rp, g_pen, g_rep)
                draft_toks.append(d1_tok)
              else:
                d1_idxs, d1_probs = _cands_dist(d1_np, temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p,
                                                presence_penalty=eff_pp, repetition_penalty=eff_rp,
                                                pen_tokens=g_pen, rep_tokens=g_rep)
                d1_tok = _sample_from_dist(d1_idxs, d1_probs)
                draft_toks.append(d1_tok)
                draft_dists.append((d1_idxs, d1_probs))
            else:
              d1_tok = _fast_host_int(d1_out)
              draft_toks.append(d1_tok)
            # 2. Optional chained draft token 2 (MTP=2 stochastic or fallback)
            if depth >= 2 and dchain_jit is not None:
              d2_out = _realize_ret(dchain_jit(self._mtp_tok_tensor([d1_tok]), temp_mtp, v_start_pos.bind(start_pos + 1)))
              if d_use_cands:
                d2_np = _fast_host_numpy(d2_out)
                g_pen2 = (g_pen | {d1_tok}) if (eff_pp != 0.0 and g_pen is not None) else ({d1_tok} if eff_pp != 0.0 else None)
                g_rep2 = ([*tokens[-(_PENALTY_LAST_N - 1):], d1_tok]) if eff_rp != 1.0 else None
                if is_greedy:
                  draft_toks.append(_cands_argmax_pen(d2_np, eff_pp, eff_rp, g_pen2, g_rep2))
                else:
                  d2_idxs, d2_probs = _cands_dist(d2_np, temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p,
                                                  presence_penalty=eff_pp, repetition_penalty=eff_rp,
                                                  pen_tokens=g_pen2, rep_tokens=g_rep2)
                  d2_tok = _sample_from_dist(d2_idxs, d2_probs)
                  draft_toks.append(d2_tok)
                  draft_dists.append((d2_idxs, d2_probs))
              else:
                draft_toks.append(_fast_host_int(d2_out))
          depth = len(draft_toks)
          # 3. Verify [last_tok, d1, ...] in ONE multi-token weight-reusing trunk pass!
          T_ver = depth + 1
          ver_toks = [tokens[-1], *draft_toks]
          if self.ple_writes:
            cand_seq = _TailSeq(tokens, len(tokens), draft_toks)
            for write in self.ple_writes: write(cand_seq, start_pos, T_ver, max_cs)
          self._ring_hwm = max(self._ring_hwm, start_pos + T_ver)
          if self.recurrent: self._cached_tokens = []
          if mtp.deferred_rollback and self._v_rec_slot is not None:
            ver_out = _realize_ret(mtp.verify_jits[T_ver](self._mtp_tok_tensor(ver_toks), temp_mtp, v_start_pos.bind(start_pos),
                                                          self._v_rec_slot.bind(self._mtp_rec_slot)))
          else:
            ver_out = _realize_ret(mtp.verify_jits[T_ver](self._mtp_tok_tensor(ver_toks), temp_mtp, v_start_pos.bind(start_pos)))
          ver_use_cands = (ver_out[0].dtype != dtypes.int32) if isinstance(ver_out, (tuple, list)) else (ver_out.dtype != dtypes.int32)
          # 4. Lossless verification (greedy exact match OR stochastic exact rejection sampling)
          step = []
          n_acc = 0
          if ver_use_cands:
            ver_np = [_fast_host_numpy(o) for o in ver_out] if isinstance(ver_out, (tuple, list)) else _fast_host_numpy(ver_out)
            dyn_pp_v, dyn_rp_v = gen_lg.sync(tokens[prompt_len:]) if gen_lg is not None else (0.0, 1.0)
            eff_pp_v, eff_rp_v = max(presence_penalty, dyn_pp_v), max(repetition_penalty, dyn_rp_v)
            cur_pen = (set(tokens[prompt_len:]) if presence_penalty != 0.0 else (gen_lg.repeated_tokens() if gen_lg is not None and eff_pp_v != 0.0 else None))
            cur_rep = list(tokens[-_PENALTY_LAST_N:]) if eff_rp_v != 1.0 else None
            if is_greedy:
              for j in range(depth):
                tj = _cands_argmax_pen(ver_np[j], eff_pp_v, eff_rp_v, cur_pen, cur_rep)
                if draft_toks[j] == tj:
                  step.append(tj); n_acc += 1
                  if cur_pen is not None: cur_pen.add(tj)
                  if cur_rep is not None: cur_rep = [*cur_rep[-(_PENALTY_LAST_N - 1):], tj]
                else:
                  step.append(tj); break
              if n_acc == depth:
                step.append(_cands_argmax_pen(ver_np[depth], eff_pp_v, eff_rp_v, cur_pen, cur_rep))
            else:
              for j in range(depth):
                p_idxs, p_probs = _cands_dist(ver_np[j], temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p,
                                              presence_penalty=eff_pp_v, repetition_penalty=eff_rp_v,
                                              pen_tokens=cur_pen, rep_tokens=cur_rep)
                dj = draft_toks[j]
                q_idxs, q_probs = draft_dists[j]
                q_map = {int(i): float(p) for i, p in zip(q_idxs, q_probs)}
                p_map = {int(i): float(p) for i, p in zip(p_idxs, p_probs)}
                p_d, q_d = p_map.get(dj, 0.0), q_map.get(dj, 0.0)
                if q_d > 0.0 and random.random() * q_d < p_d:
                  step.append(dj); n_acc += 1
                  if cur_pen is not None: cur_pen.add(dj)
                  if cur_rep is not None: cur_rep = [*cur_rep[-(_PENALTY_LAST_N - 1):], dj]
                else:
                  res_p = np.array([max(0.0, p_map[int(i)] - q_map.get(int(i), 0.0)) for i in p_idxs], dtype=np.float64)
                  rs = float(res_p.sum())
                  if rs > 1e-12:
                    step.append(_sample_from_dist(p_idxs, res_p / rs))
                  else:
                    step.append(_sample_from_dist(p_idxs, p_probs))
                  break
              if n_acc == depth:
                pb_idxs, pb_probs = _cands_dist(ver_np[depth], temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p,
                                                presence_penalty=eff_pp_v, repetition_penalty=eff_rp_v,
                                                pen_tokens=cur_pen, rep_tokens=cur_rep)
                step.append(_sample_from_dist(pb_idxs, pb_probs))
          else:
            ver_ids = [_fast_host_int(o) for o in ver_out] if isinstance(ver_out, (tuple, list)) else [int(x) for x in _fast_host_numpy(ver_out).reshape(-1)]
            for j in range(depth):
              if draft_toks[j] == ver_ids[j]:
                step.append(draft_toks[j]); n_acc += 1
              else:
                step.append(ver_ids[j]); break
            if n_acc == depth:
              step.append(ver_ids[depth])
          # 5. Deferred rollback: next verify step reads directly from snap[n_acc] via rec_slot (0 rollback calls per step!)
          if mtp.deferred_rollback:
            self._mtp_rec_slot = (n_acc + 1) if n_acc < depth else 0
          elif n_acc < depth:
            mtp.rollback_jits[n_acc]()
          # Update adaptive throughput controller & stats
          mtp_ctrl.update(depth, n_acc, time.perf_counter() - mtp_t0)
          self.mtp_stats["steps"] += 1
          self.mtp_stats["drafts"] += depth
          self.mtp_stats["accepted"] += n_acc
          self.mtp_stats["tokens"] += len(step)
          self.mtp_stats[f"depth{depth}"] = self.mtp_stats.get(f"depth{depth}", 0) + 1
          self.mtp_stats["last_depth"] = depth
          if full_v: self.mtp_stats["full_vocab_steps"] = self.mtp_stats.get("full_vocab_steps", 0) + 1
          if mtp_vocab_win is not None: mtp_vocab_win.observe(step)
          # Save accepted drafts for next step's blk.40 KV catch-up
          mtp_prev_pos = start_pos + 1
          mtp_prev_acc = n_acc
          mtp_prev_toks = draft_toks[:n_acc]
          start_pos += n_acc + 1
          mtp_in_step, mtp_step_depth, mtp_step_yielded = True, depth, 0
          for tok in step:
            tokens.append(tok)
            self._cached_tokens = tokens[:-1]
            self._cached_media = media_spans
            mtp_step_yielded += 1
            yield tok
          mtp_in_step = False
          continue
        else:
          self._flush_mtp_rollback()
          pipe_cs = self._pipe_overlap_cs(chunk_size, prompt_len - start_pos) if start_pos < prompt_len else None
          has_stage_p = (pipe_cs is not None) and (self._pipe_stage_fxns is not None or pipe_cs in self._pipe_stage_jits)
          has_embd_s0 = (pipe_cs is not None) and (self._embd_stage0_fxn is not None or pipe_cs in self._embd_stage0_jits)
          if images and pipe_cs is not None and not (has_stage_p and has_embd_s0): pipe_cs = None
          if pipe_cs is not None:
            n_full = (prompt_len - start_pos) // pipe_cs
            if prompt_len > ple_written_to:
              for write in self.ple_writes: write(tokens, start_pos, prompt_len - start_pos, max_cs)
              ple_written_to = prompt_len
            stage_slots = self._get_pipe_stage_jits(pipe_cs) if has_stage_p else None
            embd_s0_slots = self._get_embd_stage0_jits(pipe_cs) if (images and stage_slots is not None and has_embd_s0) else None
            slots = None if stage_slots is not None else self._get_pipe_jits(pipe_cs)
            n_slots = len(stage_slots) if stage_slots is not None else len(slots)
            inp_pool = self._get_pipe_inp_bufs(pipe_cs, 2 * n_slots) if Device.DEFAULT == "AMD" else None
            prev_replayed = [False] * n_slots
            pipe_in_flight = True
            for k in range(n_full):
              if cancelled is not None and cancelled(): return
              s = k % n_slots
              overlaps = _chunk_image_overlaps(start_pos, pipe_cs, images) if images else []
              self._ring_hwm = max(self._ring_hwm, start_pos + pipe_cs)
              if self.recurrent: self._cached_tokens, self._cached_media = [], ()
              sp_b = v_start_pos.bind(start_pos)
              if stage_slots is not None:
                st_jits = stage_slots[s]
                tok_b = v_toks[pipe_cs].bind(pipe_cs)
                if overlaps:
                  # Drain in-flight pipeline before cross-GPU vision embedding copy (mmproj -> stage 0) and es0 to avoid AB-BA HCQ deadlock.
                  if Device.DEFAULT == "AMD":
                    Device[self._pipe_out_dev or Device.DEFAULT].synchronize()
                    Device[Device.DEFAULT].synchronize()
                  assert embd_s0_slots is not None
                  x0 = self._build_chunk_x0(tokens, start_pos, pipe_cs, pipe_cs, overlaps)
                  es0 = embd_s0_slots[s]
                  will_replay = es0.cnt >= 2
                  state = es0(x0, sp_b, tok_b)
                else:
                  if inp_pool is not None:
                    if k >= len(inp_pool) and not prev_replayed[s]: Device[Device.DEFAULT].synchronize()
                    b = inp_pool[k % len(inp_pool)]
                    hmv = b._host_mv()
                    assert hmv is not None
                    hmv[:] = memoryview(array.array("i", tokens[start_pos:start_pos + pipe_cs])).cast("B")
                    inp = Tensor(UOp.from_buffer(b, dtypes.int32).reshape(1, pipe_cs))[:, :v_toks[pipe_cs].bind(pipe_cs)]
                  else:
                    inp = Tensor([tokens[start_pos:start_pos + pipe_cs]], dtype="int32")[:, :v_toks[pipe_cs].bind(pipe_cs)].contiguous()
                  will_replay = st_jits[0].cnt >= 2
                  state = st_jits[0](inp, sp_b)
                for sj in st_jits[1:-1]:
                  state = sj(*(state if isinstance(state, tuple) else (state,)), sp_b, tok_b)
                out = st_jits[-1](*(state if isinstance(state, tuple) else (state,)), temp_pf, sp_b, tok_b).realize()
                if overlaps and Device.DEFAULT == "AMD":
                  Device[self._pipe_out_dev or Device.DEFAULT].synchronize()
                if s == 0 and not will_replay:
                  if overlaps and embd_s0_slots is not None and embd_s0_slots[0].cnt >= 2: self._sync_single_slot_clones(embd_s0_slots)
                  elif not overlaps and st_jits[0].cnt >= 2: self._sync_pipe_stage_clones(stage_slots)
              else:
                if inp_pool is not None:
                  if k >= len(inp_pool) and not prev_replayed[s]: Device[Device.DEFAULT].synchronize()
                  b = inp_pool[k % len(inp_pool)]
                  hmv = b._host_mv()
                  assert hmv is not None
                  hmv[:] = memoryview(array.array("i", tokens[start_pos:start_pos + pipe_cs])).cast("B")
                  inp = Tensor(UOp.from_buffer(b, dtypes.int32).reshape(1, pipe_cs))[:, :v_toks[pipe_cs].bind(pipe_cs)]
                else:
                  inp = Tensor([tokens[start_pos:start_pos + pipe_cs]], dtype="int32")[:, :v_toks[pipe_cs].bind(pipe_cs)].contiguous()
                assert slots is not None
                slot_jit = slots[s]
                will_replay = slot_jit.cnt >= 2
                out = slot_jit(inp, temp_pf, sp_b).realize()
              prev_replayed[s] = will_replay
              start_pos += pipe_cs
              mtp_prev_acc, mtp_prev_toks = 0, []
              if self.recurrent:
                self._cached_tokens = tokens[:start_pos]
                self._cached_media = _media_in_prefix(media_spans, start_pos)
          else:
            n_toks = min(chunk_size, len(tokens) - start_pos)
            # without given caches the first call sizes them, so a single prompt token must use the prefill jit too
            prefill = n_toks > 1 or (start_pos < prompt_len and chunk_size > 1 and not self._caches)
            cs = next((c for c in self._buckets if c >= n_toks), max_cs) if prefill else 1
            if start_pos + n_toks > ple_written_to:
              for write in self.ple_writes: write(tokens, start_pos, n_toks, max_cs)
            overlaps = _chunk_image_overlaps(start_pos, n_toks, images) if images else []
            if overlaps:
              x0 = self._build_chunk_x0(tokens, start_pos, n_toks, cs, overlaps)
              self._ring_hwm = max(self._ring_hwm, start_pos + n_toks)
              if self.recurrent: self._cached_tokens, self._cached_media = [], ()
              tok_b = v_toks[cs].bind(n_toks) if cs > 1 else 1
              out = self._get_embd_step_jit(cs)(x0, temp_pf if cs > 1 else temp, v_start_pos.bind(start_pos), tok_b).realize()
            else:
              out_off_dev = out is not None and out.device != default_dev
              if out is None or out.dtype != dtypes.int32 or start_pos < prompt_len or out_off_dev:
                if out is not None and (out.dtype != dtypes.int32 or out_off_dev) and cs == 1 and n_toks == 1 and Device.DEFAULT != "NULL":
                  inp = self._tok1_tensor(tokens[start_pos])
                else:
                  inp = Tensor([tokens[start_pos:start_pos+n_toks] + [0] * (cs - n_toks)], dtype="int32")
                  if cs > 1: inp = inp[:, :v_toks[cs].bind(n_toks)]
              else: inp = out
              self._ring_hwm = max(self._ring_hwm, start_pos + n_toks)
              if self.recurrent: self._cached_tokens, self._cached_media = [], ()
              out = self(inp, (v_start_pos.bind(start_pos),), temp_pf if cs > 1 else temp).realize()
            start_pos += n_toks
            mtp_prev_acc, mtp_prev_toks = 0, []
            if self.recurrent:
              self._cached_tokens = tokens[:start_pos]
              self._cached_media = _media_in_prefix(media_spans, start_pos)
          if start_pos < len(tokens): continue
          if checkpoint and self.recurrent and not saved_prefill_cp:
            self._save_checkpoint(tokens[:prompt_len], media_spans)
            saved_prefill_cp = True
          if out.dtype == dtypes.int32 and out.numel() == 1:
            step = [_fast_host_int(out)]
          else:
            dyn_pp_p, dyn_rp_p = gen_lg.sync(tokens[prompt_len:]) if gen_lg is not None else (0.0, 1.0)
            eff_pp_p, eff_rp_p = max(presence_penalty, dyn_pp_p), max(repetition_penalty, dyn_rp_p)
            p_toks = (set(tokens[prompt_len:]) if presence_penalty != 0.0 else (gen_lg.repeated_tokens() if gen_lg is not None and eff_pp_p != 0.0 else None))
            step = [sample_logits(_fast_host_numpy(out), temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p,
                                  presence_penalty=eff_pp_p, repetition_penalty=eff_rp_p,
                                  pen_tokens=p_toks,
                                  rep_tokens=(tokens[-_PENALTY_LAST_N:] if eff_rp_p != 1.0 else None))]
          pipe_in_flight = False
        for tok in step:
          tokens.append(tok)
          self._cached_tokens = tokens[:-1]
          self._cached_media = media_spans
          yield tok
    finally:
      if pipe_in_flight and Device.DEFAULT == "AMD": Device[self._pipe_out_dev or Device.DEFAULT].synchronize()
      if mtp is not None and sys.meta_path is not None and self._cached_tokens:
        # If generator exited mid-MTP-step (e.g. caller stopped on EOS draft token), roll trunk & blk.40 back to exact yielded position
        if mtp_in_step and mtp_step_yielded < mtp_prev_acc + 1:
          keep_acc = max(0, mtp_step_yielded - 1)
          if keep_acc < mtp_step_depth: mtp.rollback_jits[keep_acc]()
          self._mtp_rec_slot = 0
          if keep_acc > 0:
            _realize_ret(mtp.draft_jits[keep_acc](self._mtp_tok_tensor(mtp_prev_toks[:keep_acc]), temp_mtp, v_start_pos.bind(mtp_prev_pos)))
          mtp.sync_pending_jits[keep_acc]()
        elif mtp_prev_acc > 0:
          self._flush_mtp_rollback()
          _realize_ret(mtp.draft_jits[mtp_prev_acc](self._mtp_tok_tensor(mtp_prev_toks), temp_mtp, v_start_pos.bind(mtp_prev_pos)))
          mtp.sync_pending_jits[mtp_prev_acc]()
        elif self.mtp_stats["steps"] > 0:
          self._flush_mtp_rollback()
          mtp.sync_pending_jits[0]()
      if checkpoint and self.recurrent and self._cached_tokens and sys.meta_path is not None:
        self._save_checkpoint(self._cached_tokens, media_spans)


@dataclass
class _SlotLease:
  slot: int
  cached_tokens: int = 0
  cache_source: str = "miss"
  base_checkpoints: int = 0
  mtp_ready: bool = False
  mtp_cands_ok: bool = False
  mtp_ctrl: _AdaptiveMTP|None = None
  mtp_vocab_win: _DraftVocabWindow|None = None
  mtp_prev_acc: int = 0
  mtp_prev_toks: list[int] = field(default_factory=list)
  mtp_last_pos: int = 0
  mtp_last_depth: int = 0
  mtp_steps: int = 0
  mtp_drafts: int = 0
  mtp_accepted: int = 0

def _path_identity(path:str|os.PathLike[str]|None) -> tuple[str, int]:
  if not path: return ("", 0)
  p_str = os.path.expanduser(os.fspath(path))
  base = os.path.basename(p_str.rstrip("/\\")) or p_str
  try:
    if os.path.isfile(p_str): return (base, int(os.path.getsize(p_str)))
    if os.path.isdir(p_str):
      return (base, sum(int(de.stat().st_size) for de in os.scandir(p_str) if de.is_file()))
  except OSError: pass
  return (base, 0)

def _lora_identity(lora_specs:Sequence[Any]|None, weights:dict[str, Tensor]|None=None) -> list[Any]:
  out: list[Any] = []
  if lora_specs:
    for item in lora_specs:
      if isinstance(item, (tuple, list)) and len(item) >= 2:
        src, scale = item[0], float(item[1])
        if isinstance(src, (str, os.PathLike)):
          base, sz = _path_identity(src)
          out.append([base, sz, round(scale, 8)])
        elif isinstance(src, Tensor):
          out.append(["tensor", [int(x) for x in src.shape], str(src.dtype), round(scale, 8)])
        else:
          out.append([str(src), 0, round(scale, 8)])
      else:
        out.append([str(item)])
  if isinstance(weights, dict):
    for k in sorted(k for k in weights if k.startswith("__lora__.")):
      t = weights[k]
      out.append(["weight", k, [int(x) for x in t.shape], str(t.dtype)])
  out.sort(key=str)
  return out

def _runner_disk_fingerprint(runner:LLMRunner, kv_specs:Sequence[KVCacheSliceSpec], rec_states:Sequence[Tensor], *,
                             model_path:str|os.PathLike[str]|None=None, lora_specs:Sequence[Any]|None=None) -> str:
  sr0 = runner.slot_runners[0]
  mp = model_path if model_path is not None else getattr(runner, "_model_path", None)
  ls = lora_specs if lora_specs is not None else getattr(runner, "_lora_specs", None)
  kv_meta = []
  for spec in kv_specs:
    t = spec.tensor
    sh = list(spec.shape) if spec.shape is not None else [int(x) for x in t.shape]
    dev = list(t.device) if isinstance(t.device, tuple) else str(t.device)
    kv_meta.append({
      "shape": sh, "dtype": str(t.dtype), "device": dev,
      "seq_axis": int(spec.seq_axis), "elems_per_page": int(spec.elems_per_page),
      "token_divisor": int(spec.token_divisor), "buf_nbytes": [int(b.nbytes) for b in _tensor_buffers(t)],
    })
  rec_meta = []
  for t in rec_states:
    dev = list(t.device) if isinstance(t.device, tuple) else str(t.device)
    rec_meta.append({
      "shape": [int(x) for x in t.shape], "dtype": str(t.dtype), "device": dev,
      "buf_nbytes": [int(b.nbytes) for b in _tensor_buffers(t)],
    })
  return compute_disk_cache_fingerprint({
    "model": list(_path_identity(mp)),
    "max_context": int(getattr(runner, "max_context", 0)),
    "vocab_size": int(getattr(runner, "vocab_size", 0)),
    "page_size": int(runner.page_manager.page_size) if runner.page_manager is not None else 0,
    "ring": int(getattr(sr0, "ring", 0)),
    "recurrent": bool(getattr(sr0, "recurrent", False)),
    "kv_specs": kv_meta,
    "rec_states": rec_meta,
    "loras": _lora_identity(ls, getattr(runner, "weights", None)),
    "n_pipe_stages": int(getattr(runner, "_pipe_stages", 1)),
    "is_sharded": bool(getattr(runner, "is_sharded", False)),
    "kv_quant": int(ContextVar._cache["KV_Q8"].value) if "KV_Q8" in ContextVar._cache else int(getenv("KV_Q8", 0)),
  })

class RunnerAdapter:
  """ModelAdapter bridging a single- or multi-slot LLMRunner to tinygrad.llm.scheduler.Scheduler."""
  def __init__(self, runner:LLMRunner, ram_cache_bytes:int|None=None, *,
               disk_cache_dir:str|os.PathLike[str]|None=None, disk_cache_bytes:int=4096*1024*1024,
               disk_cache_ttl_days:float=14.0, disk_cache_min_hits:int|None=None,
               disk_cache_min_tokens:int|None=None, disk_cache_all:bool|None=None,
               model_path:str|os.PathLike[str]|None=None, lora_specs:Sequence[Any]|None=None,
               reserve_slot0_for_media:bool=False, kv_compress:str|None=None):
    self.runner = runner
    self.n_slots = runner.n_slots
    self.reserve_slot0_for_media: bool = bool(reserve_slot0_for_media and runner.n_slots > 1)
    self.max_context = runner.max_context
    self.prefill_chunk: int = int(getattr(runner, "prefill_chunk", 256 if getattr(runner, "is_sharded", False) else 512))
    pipe_ov = getattr(runner, "_pipe_stages", 1) >= 2 and self.prefill_chunk >= 1024 and not getattr(runner, "is_sharded", False)
    self.decode_prefill_chunk: int|None = 2048 if pipe_ov else None
    self.decode_burst: int|None = 16 if pipe_ov else None
    self.supports_preemptible_prefill: bool = bool(pipe_ov)
    self.free_slots: list[int] = list(range(runner.n_slots))
    self.active: dict[int, SchedulerRequest] = {}
    self.batch_decode_calls: int = 0
    self.single_decode_calls: int = 0
    self.mtp_decode_calls: int = 0
    self.batch_mtp_decode_calls: int = 0
    self._slot_mtp_valid: list[bool] = [sr.mtp is not None for sr in runner.slot_runners]
    self._slot_mtp_pos: list[int] = [0] * runner.n_slots
    self._slot_use_seq: int = 0
    self._slot_last_used: list[int] = [0] * runner.n_slots
    self.mtp_slot_swaps: int = 0
    self.media_slot_swaps: int = 0
    self.preemptions: int = 0
    self.cow_forks: int = 0
    kvc_raw = os.environ.get("KV_COMPRESS", "") if kv_compress is None else kv_compress
    self._kv_compress_mode, self._kv_compress_qp = parse_kv_compress(kvc_raw)
    self.kv_video_raw_bytes: int = 0
    self.kv_video_comp_bytes: int = 0
    self.kv_video_enc_calls: int = 0
    self.kv_video_enc_ms: float = 0.0
    self.kv_video_dec_calls: int = 0
    self.kv_video_dec_ms: float = 0.0
    self.mtp_rearms: int = 0
    mtp_adaptive = bool(MTP_ADAPTIVE.value) and not bool(getenv("MTP_FIXED", 0))
    self._batch2_mtp_ctrl: _JointAdaptiveMTP|None = (
      _JointAdaptiveMTP(runner.batch_mtp.max_draft, enabled=mtp_adaptive, cost_ratio=float(MTP_COST_RATIO.value))
      if runner.batch_mtp is not None else None)
    self._batch2_mtp_pair: tuple[int, int]|None = None
    self._batch2_mtp_ctrl_aux: _JointAdaptiveMTP|None = (
      _JointAdaptiveMTP(runner.batch_mtp.max_draft, enabled=mtp_adaptive, cost_ratio=float(MTP_COST_RATIO.value))
      if runner.batch_mtp is not None else None)
    self._batch2_mtp_pair_aux: tuple[int, int]|None = None
    rec_counts = [max(0, len(sr._get_recurrent_states()) - sr._n_mtp_rec_states) for sr in runner.slot_runners if sr.recurrent]
    self._n_base_rec_states: int = min(rec_counts) if rec_counts else 0
    ram_bytes = int(getenv("CACHE_RAM_MB", 0)) * 1024 * 1024 if ram_cache_bytes is None else max(0, int(ram_cache_bytes))
    self.disk_store: DiskPrefixStore|None = None
    self.disk_preload_summary: tuple[int, int, int, int]|None = None
    if disk_cache_dir and disk_cache_bytes > 0 and ram_bytes > 0:
      sr0 = runner.slot_runners[0]
      fp = _runner_disk_fingerprint(runner, self._slot_kv_specs(sr0), self._slot_rec_states(sr0),
                                    model_path=model_path, lora_specs=lora_specs)
      self.disk_store = DiskPrefixStore(disk_cache_dir, fp, max_bytes=disk_cache_bytes, ttl_days=disk_cache_ttl_days,
                                        min_hits=disk_cache_min_hits, min_tokens=disk_cache_min_tokens,
                                        cache_disk_all=disk_cache_all)
    self.ram_cache: RamPrefixCache = RamPrefixCache(ram_bytes, disk_store=self.disk_store)
    if self.disk_store is not None:
      self.disk_preload_summary = self.disk_store.preload_into(self.ram_cache)

  @property
  def ram_cache_entries(self) -> int: return self.ram_cache.num_entries
  @property
  def ram_cache_bytes(self) -> int: return self.ram_cache.total_bytes
  @property
  def ram_cache_hits(self) -> int: return self.ram_cache.hits
  @property
  def ram_cache_saves(self) -> int: return self.ram_cache.saves
  def ram_cache_stats(self) -> dict[str, Any]:
    st: dict[str, Any] = dict(self.ram_cache.stats())
    if self._kv_compress_mode or self.kv_video_dec_calls > 0:
      st["kv_compress"] = f"{self._kv_compress_mode}:qp{self._kv_compress_qp}" if self._kv_compress_mode else "off"
      st["kv_video_raw_bytes"] = self.kv_video_raw_bytes
      st["kv_video_comp_bytes"] = self.kv_video_comp_bytes
      st["kv_video_ratio"] = round(self.kv_video_raw_bytes / self.kv_video_comp_bytes, 2) if self.kv_video_comp_bytes > 0 else 0.0
      st["kv_video_enc_calls"] = self.kv_video_enc_calls
      st["kv_video_enc_ms"] = round(self.kv_video_enc_ms, 1)
      st["kv_video_dec_calls"] = self.kv_video_dec_calls
      st["kv_video_dec_ms"] = round(self.kv_video_dec_ms, 1)
    if self.media_slot_swaps > 0:
      st["media_slot_swaps"] = self.media_slot_swaps
    return st

  def _touch_slot(self, slot:int) -> None:
    self._slot_use_seq += 1
    self._slot_last_used[slot] = self._slot_use_seq

  def _slot_kv_specs(self, sr:LLMRunner) -> list[KVCacheSliceSpec]:
    if sr._kv_cache_specs: return sr._kv_cache_specs
    if sr.page_manager is None:
      return [KVCacheSliceSpec(t, seq_axis=3) for t in sr._cache_tensors if t.ndim == 5 and int(t.shape[0]) == 2]
    return []

  def _slot_rec_states(self, sr:LLMRunner) -> list[Tensor]:
    if not sr.recurrent: return []
    states = sr._get_recurrent_states()
    return states[:self._n_base_rec_states] if self._n_base_rec_states > 0 else states

  def _slot_mtp_kv_specs(self, sr:LLMRunner) -> list[KVCacheSliceSpec]:
    return sr._mtp_kv_cache_specs if sr.mtp is not None else []

  def _slot_mtp_rec_states(self, sr:LLMRunner) -> list[Tensor]:
    if not sr.recurrent or sr.mtp is None or sr._n_mtp_rec_states <= 0: return []
    states = sr._get_recurrent_states()
    return states[self._n_base_rec_states:self._n_base_rec_states + sr._n_mtp_rec_states]

  def _snapshot_slot_to_ram(self, slot:int, tokens:Sequence[int], media_spans:tuple[MediaSpan, ...]=(), *,
                            pinned:bool=False, reuse_checkpoint:bool=True) -> bool:
    if not self.ram_cache.enabled or not tokens: return False
    sr = self.runner.slot_runners[slot]
    n_toks = len(tokens)
    if sr.ring > 0 and n_toks > sr.ring: return False
    tok_t = tuple(tokens)
    m_pref = _media_in_prefix(media_spans, n_toks)
    if self.ram_cache.contains(tok_t, m_pref):
      if pinned:
        self.ram_cache.mark_reused(tok_t, m_pref, pin=True)
      else:
        self.ram_cache.touch(tok_t, m_pref)
      return True
    pm = self.runner.page_manager
    pages: list[int] = []
    if pm is not None:
      need_pages = pm.logical_pages_for_tokens(n_toks)
      slot_pages = pm.get_block_table(slot)
      if len(slot_pages) < need_pages: return False
      pages = list(slot_pages[:need_pages])
    kv_specs = self._slot_kv_specs(sr)
    rec_states = self._slot_rec_states(sr)
    save_mtp = self._slot_mtp_valid[slot] and sr.mtp is not None
    mtp_kv_specs = self._slot_mtp_kv_specs(sr) if save_mtp else []
    mtp_rec_states = self._slot_mtp_rec_states(sr) if save_mtp else []
    if not kv_specs and not rec_states: return False
    est_bytes = _estimate_ram_entry_bytes(kv_specs, rec_states, n_tokens=n_toks, n_pages=len(pages))
    if mtp_kv_specs or mtp_rec_states:
      est_bytes += _estimate_ram_entry_bytes(mtp_kv_specs, mtp_rec_states, n_tokens=n_toks, n_pages=len(pages))
    if est_bytes <= 0: return False
    max_raw_est = int(self.ram_cache.max_bytes * 2.5) if self._kv_compress_mode else self.ram_cache.max_bytes
    if est_bytes > max_raw_est:
      self.ram_cache.skipped_oversize += 1
      return False
    # Evict LRU entries BEFORE allocating host bytearrays when uncompressed so peak RAM stays <= max_bytes.
    if not self._kv_compress_mode and not self.ram_cache.evict_for(est_bytes, allow_pinned=pinned): return False
    kv_blobs, kv_bytes = _read_kv_slices(kv_specs, n_tokens=n_toks, pages=pages)
    mtp_kv_blobs, mtp_kv_bytes = (_read_kv_slices(mtp_kv_specs, n_tokens=n_toks, pages=pages) if mtp_kv_specs else ([], 0))
    rec_blobs: list[list[memoryview]] = []
    mtp_rec_blobs: list[list[memoryview]] = []
    rec_bytes = 0
    mtp_rec_bytes = 0
    if rec_states or mtp_rec_states:
      reused_all: list[list[memoryview]]|None = None
      need_rec = len(rec_states) + len(mtp_rec_states)
      if reuse_checkpoint:
        for cp_toks, cp_media, cp_snap in reversed(sr._checkpoints):
          if len(cp_toks) == n_toks and tuple(cp_toks) == tok_t and cp_media == m_pref and len(cp_snap) >= need_rec:
            reused_all = cp_snap[:need_rec]
            break
      if reused_all is not None:
        rec_blobs = reused_all[:len(rec_states)]
        mtp_rec_blobs = reused_all[len(rec_states):]
      else:
        all_rec = [*rec_states, *mtp_rec_states]
        _sync_devices(all_rec)
        snapped = _snapshot_states(all_rec)
        rec_blobs = snapped[:len(rec_states)]
        mtp_rec_blobs = snapped[len(rec_states):]
      rec_bytes = sum(mv.nbytes for row in rec_blobs for mv in row)
      mtp_rec_bytes = sum(mv.nbytes for row in mtp_rec_blobs for mv in row)
    kv_codec: dict[str, Any]|None = None
    if self._kv_compress_mode and kv_specs and kv_blobs and pm is not None and len(pages) > 0:
      int8_idxs = [i for i, sp in enumerate(kv_specs) if sp.tensor.dtype == dtypes.int8]
      if int8_idxs:
        # Quiesce all KFD GPU queues before invoking hardware VCE/VA-API video encode.
        _sync_devices([*(s.tensor for s in kv_specs), *rec_states])
        try:
          kv_blobs, kv_codec, raw_b, comp_b, enc_ms = compress_kv_blobs(
            kv_blobs, int8_idxs, n_pages=len(pages), page_size=pm.page_size,
            mode=self._kv_compress_mode, qp=self._kv_compress_qp)
          if kv_codec is not None:
            kv_bytes = kv_bytes - raw_b + comp_b
            self.kv_video_raw_bytes += raw_b
            self.kv_video_comp_bytes += comp_b
            self.kv_video_enc_calls += 1
            self.kv_video_enc_ms += enc_ms
        except Exception as e:
          sys.stderr.write(f"warning: kv_compress ({self._kv_compress_mode}) failed, storing uncompressed: {e}\n")
          kv_codec = None
    extra_cps: list[tuple[int, tuple[Any, ...], list[list[memoryview]]]] = []
    cp_bytes = 0
    if sr.recurrent and rec_states and sr._checkpoints and not pinned:
      n_base_rec = len(rec_states)
      for cp_toks, cp_media, cp_snap in sr._checkpoints:
        clen = len(cp_toks)
        if 0 < clen < n_toks and len(cp_snap) >= n_base_rec and tuple(cp_toks) == tok_t[:clen] and cp_media == _media_in_prefix(m_pref, clen):
          base_cp = cp_snap[:n_base_rec]
          extra_cps.append((clen, cp_media, base_cp))
          cp_bytes += sum(mv.nbytes for row in base_cp for mv in row)
      extra_cps.sort(key=lambda x: x[0])
    final_bytes = kv_bytes + rec_bytes + cp_bytes + mtp_kv_bytes + mtp_rec_bytes
    if final_bytes > self.ram_cache.max_bytes:
      # Drop extra intermediate checkpoints first if they alone pushed us over max_bytes.
      if extra_cps and (final_bytes - cp_bytes) <= self.ram_cache.max_bytes:
        extra_cps, cp_bytes, final_bytes = [], 0, final_bytes - cp_bytes
      else:
        self.ram_cache.skipped_oversize += 1
        return False
    if self._kv_compress_mode and not self.ram_cache.evict_for(final_bytes, allow_pinned=pinned): return False
    entry = RamPrefixEntry(tokens=tok_t, media_spans=m_pref, n_pages=len(pages),
                           kv_blobs=kv_blobs, rec_blobs=rec_blobs,
                           nbytes=final_bytes, pinned=pinned,
                           mtp_kv_blobs=mtp_kv_blobs, mtp_rec_blobs=mtp_rec_blobs,
                           kv_codec=kv_codec, rec_checkpoints=extra_cps)
    return self.ram_cache.put(entry)

  def _offload_slot_to_ram(self, slot:int) -> bool:
    sr = self.runner.slot_runners[slot]
    if not self.ram_cache.enabled or not sr._cached_tokens: return False
    return self._snapshot_slot_to_ram(slot, sr._cached_tokens, sr._cached_media, pinned=False, reuse_checkpoint=True)

  def _restore_slot_from_ram(self, slot:int, entry:RamPrefixEntry, restore_n:int, dst_pages:list[int]) -> bool:
    sr = self.runner.slot_runners[slot]
    kv_specs = self._slot_kv_specs(sr)
    rec_states = self._slot_rec_states(sr)
    mtp_kv_specs = self._slot_mtp_kv_specs(sr)
    mtp_rec_states = self._slot_mtp_rec_states(sr)
    can_mtp = (sr.mtp is not None and restore_n == len(entry.tokens)
               and (bool(entry.mtp_kv_blobs) or bool(entry.mtp_rec_blobs))
               and len(entry.mtp_kv_blobs) == len(mtp_kv_specs)
               and len(entry.mtp_rec_blobs) == len(mtp_rec_states))
    all_ts = [*(s.tensor for s in kv_specs), *rec_states,
              *(s.tensor for s in (mtp_kv_specs if can_mtp else ())), *(mtp_rec_states if can_mtp else ())]
    if all_ts: _sync_devices(all_ts)
    kv_blobs_to_write = entry.kv_blobs
    if entry.kv_codec is not None and kv_specs and entry.kv_blobs:
      kv_blobs_to_write, dec_ms = decompress_kv_blobs(entry.kv_blobs, entry.kv_codec)
      self.kv_video_dec_calls += 1
      self.kv_video_dec_ms += dec_ms
    by_dev: dict[Any, list[tuple[Buffer, int, memoryview, int]]] = {}
    if kv_specs and kv_blobs_to_write:
      _write_kv_slices(kv_specs, kv_blobs_to_write, entry_tokens=len(entry.tokens), entry_pages=entry.n_pages,
                       restore_tokens=restore_n, dst_pages=dst_pages, by_dev=by_dev, sync=False)
    if rec_states:
      rec_to_restore = entry.rec_blobs
      if restore_n < len(entry.tokens) and entry.rec_checkpoints:
        rec_to_restore = next((snap for clen, _, snap in entry.rec_checkpoints if clen == restore_n), entry.rec_blobs)
      if rec_to_restore:
        _restore_states(rec_states, rec_to_restore, by_dev=by_dev)
    if can_mtp:
      if mtp_kv_specs and entry.mtp_kv_blobs:
        _write_kv_slices(mtp_kv_specs, entry.mtp_kv_blobs, entry_tokens=len(entry.tokens), entry_pages=entry.n_pages,
                         restore_tokens=restore_n, dst_pages=dst_pages, by_dev=by_dev, sync=False)
      if mtp_rec_states and entry.mtp_rec_blobs:
        _restore_states(mtp_rec_states, entry.mtp_rec_blobs, by_dev=by_dev)
    if by_dev: _run_batch_copy_host(by_dev, to_device=True)
    if all_ts: _sync_devices(all_ts)
    if sr.recurrent and sr._max_checkpoints > 0 and entry.rec_checkpoints:
      restored_cps = [(list(entry.tokens[:clen]), cm, snap) for clen, cm, snap in entry.rec_checkpoints if clen < restore_n]
      if restored_cps: sr._checkpoints = restored_cps[-(max(1, sr._max_checkpoints - 1)):]
    if self.runner.page_manager is not None and sr._sync_slot_bt_fn is not None:
      if (inv := getattr(sr._sync_slot_bt_fn, "invalidate", None)) is not None: inv()
      sr._sync_slot_bt_fn(slot, dst_pages)
    return can_mtp

  def _pick_victim_free_slot(self) -> int:
    pm = self.runner.page_manager
    def _rank(s:int) -> tuple[int, int, int, int, int, int]:
      sr = self.runner.slot_runners[s]
      has_media = 1 if sr._cached_media else 0
      is_non_empty = 0 if (not sr._cached_tokens and (pm is None or len(pm.get_block_table(s)) == 0)) else 1
      no_mtp = 0 if sr.mtp is not None else 1
      reserve0 = 1 if (self.reserve_slot0_for_media and s == 0) else 0
      return (has_media, no_mtp, reserve0, is_non_empty, self._slot_last_used[s], s)
    return min(self.free_slots, key=_rank)

  def _reclaimable_free_slot_pages(self, *, exclude_slot:int|None=None) -> int:
    pm = self.runner.page_manager
    if pm is None: return 0
    sim_rc: dict[int, int] = {}
    reclaimed = 0
    for s in self.free_slots:
      if s == exclude_slot: continue
      for pg in pm.get_block_table(s):
        rc = sim_rc.get(pg, pm.refcount[pg]) - 1
        sim_rc[pg] = rc
        if rc == 0: reclaimed += 1
    return reclaimed

  def _reserved_active_pages(self, *, exclude_slot:int|None=None) -> int:
    pm = self.runner.page_manager
    if pm is None: return 0
    res = 0
    for s, r in self.active.items():
      if s == exclude_slot: continue
      need = pm.logical_pages_for_tokens(max(r.prefill_target, 1))
      have = len(pm.get_block_table(s))
      if need > have: res += (need - have)
    return res

  def prefill_boundary(self, req:SchedulerRequest) -> int|None:
    """Returns an exact prefill stop boundary (e.g. uncached system-prompt prefix) to snapshot for cross-slot sharing."""
    spl = getattr(req, "system_prefix_len", 0)
    if not self.ram_cache.enabled or spl <= req.n or spl > req.prefill_target or req.generated: return None
    if self.ram_cache.contains(req.ids[:spl]): return None
    return spl

  def try_promote_from_ram(self, req:SchedulerRequest) -> bool:
    """Promotes an already-attached filling request from RamPrefixCache if a longer matching prefix became available."""
    if not self.ram_cache.enabled or req.generated or req.state is None: return False
    lease: _SlotLease = req.state
    slot = lease.slot
    sr = self.runner.slot_runners[slot]
    limit = req.prefill_target - 1
    if limit <= req.n: return False
    media_spans: tuple[MediaSpan, ...] = tuple(getattr(req, "media_spans", ()))
    ram_entry, ram_n = self.ram_cache.find_longest_match(req.history, media_spans, max_len=limit, recurrent=sr.recurrent)
    if ram_entry is None or ram_n <= req.n: return False
    promote_t0 = time.perf_counter()
    self.ram_cache.touch_entry(ram_entry)
    pm = self.runner.page_manager
    dst_pages: list[int] = []
    if pm is not None:
      cur_tbl = pm.get_block_table(slot)
      has_shared = any(pm.refcount[pg] > 1 for pg in cur_tbl)
      need_pages = pm.logical_pages_for_tokens(max(ram_n, 1))
      cur_pages = 0 if has_shared else len(cur_tbl)
      reclaim_self = pm.unique_pages(slot) if has_shared else 0
      extra = max(0, need_pages - cur_pages)
      res_other = self._reserved_active_pages(exclude_slot=slot)
      if extra > reclaim_self and not pm.has_capacity(extra - reclaim_self + res_other):
        if not self._evict_idle_pages(slot, extra - reclaim_self + res_other, watermark=0): return False
      if has_shared: pm.free_slot(slot)
      pm.allocate_for_range(slot, 0, max(ram_n, 1))
      dst_pages = list(pm.get_block_table(slot))
    mtp_restored = self._restore_slot_from_ram(slot, ram_entry, ram_n, dst_pages)
    self.ram_cache.record_hit(ram_entry)
    sr._cached_tokens = list(req.history[:ram_n])
    sr._cached_media = _media_in_prefix(media_spans, ram_n)
    sr._ring_hwm = max(sr._ring_hwm, ram_n)
    if sr.recurrent:
      cp_blobs = ([*ram_entry.rec_blobs, *ram_entry.mtp_rec_blobs] if mtp_restored else ram_entry.rec_blobs)
      sr._checkpoints = ([(list(req.history[:ram_n]), sr._cached_media, cp_blobs)]
                         if sr._max_checkpoints > 0 and cp_blobs else [])
      lease.base_checkpoints = len(sr._checkpoints)
    self._slot_mtp_valid[slot] = mtp_restored
    self._slot_mtp_pos[slot] = ram_n if mtp_restored else 0
    lease.mtp_ready = mtp_restored and (sr.mtp is not None)
    mtp_adaptive = bool(MTP_ADAPTIVE.value) and not bool(getenv("MTP_FIXED", 0))
    lease.mtp_ctrl = (_AdaptiveMTP(sr.mtp.max_draft, enabled=mtp_adaptive, cost_ratio=float(MTP_COST_RATIO.value))
                      if (lease.mtp_ready and sr.mtp is not None) else None)
    lease.mtp_vocab_win = (_DraftVocabWindow(sr.mtp.draft_vocab)
                           if (lease.mtp_ready and sr.mtp is not None and sr.mtp.has_full_vocab_fallback) else None)
    if lease.mtp_vocab_win is not None and req.ids: lease.mtp_vocab_win.observe(req.ids[-64:])
    lease.cached_tokens = ram_n
    lease.cache_source = "RAM"
    req.n = ram_n
    promote_t1 = time.perf_counter()
    if not req.generated:
      if hasattr(req, "cached_tokens"): req.cached_tokens = ram_n
      if hasattr(req, "cache_source"): req.cache_source = "RAM"
      if hasattr(req, "restore_ms"): req.restore_ms += (promote_t1 - promote_t0) * 1e3
      if hasattr(req, "_attach_t"): req._attach_t = promote_t1
    return True

  def _find_best_slot(self, req:SchedulerRequest) -> tuple[int, int, list[list[memoryview]]|None]:
    history, target = req.history, req.prefill_target
    limit = target if req.generated else target - 1
    best_slot, best_n, best_snap = self.free_slots[0], -1, None
    best_pref = (-1, -1)
    has_other_free = len(self.free_slots) > 1
    for s in sorted(self.free_slots):
      sr = self.runner.slot_runners[s]
      # Keep warm multimodal sessions (on slot 0 or parked in peer VRAM slots) untouched by text requests when another free slot exists.
      if has_other_free and sr._cached_media and (self.reserve_slot0_for_media or s != 0):
        continue
      if sr.recurrent: n, snap = sr._find_recurrent_match(history, max_len=limit)
      else: n, snap = sr.get_start_pos(history, max_len=limit), None
      pref = (1 if sr.mtp is not None else 0, 0 if (self.reserve_slot0_for_media and s == 0) else 1)
      if n > best_n or (n == best_n and pref > best_pref):
        best_slot, best_n, best_snap, best_pref = s, n, snap, pref
    if best_n <= 0: return self._pick_victim_free_slot(), 0, None
    return best_slot, best_n, best_snap

  def _evict_idle_pages(self, keep_slot:int, needed_pages:int, watermark:int) -> bool:
    pm = self.runner.page_manager
    if pm is None: return True
    if pm.has_capacity(needed_pages, watermark=watermark): return True
    def _evict_rank(s:int) -> tuple[int, int, int]:
      sr_e = self.runner.slot_runners[s]
      already_in_ram = 0 if (self.ram_cache.enabled and sr_e._cached_tokens
                             and self.ram_cache.contains(sr_e._cached_tokens, sr_e._cached_media)) else 1
      return (already_in_ram, self._slot_last_used[s], s)
    for s in sorted(self.free_slots, key=_evict_rank):
      if s == keep_slot: continue
      if len(pm.get_block_table(s)) > 0:
        self._offload_slot_to_ram(s)
        pm.free_slot(s)
        sr_ev = self.runner.slot_runners[s]
        sr_ev._cached_tokens = []
        sr_ev._cached_media = ()
        sr_ev._checkpoints.clear()
        sr_ev._ring_hwm = 0
        self._slot_mtp_valid[s] = (sr_ev.mtp is not None)
        self._slot_mtp_pos[s] = 0
        if pm.has_capacity(needed_pages, watermark=watermark): return True
    return pm.has_capacity(needed_pages, watermark=watermark)

  def _ensure_private_tail_page(self, slot:int, pos:int) -> None:
    """Copy-on-write splits `slot`'s partial tail page at `pos` if shared (refcount > 1) before writing."""
    pm = self.runner.page_manager
    if pm is None or pos <= 0 or (pos % pm.page_size) == 0: return
    res = pm.cow_tail_page(slot, pos // pm.page_size)
    if res is None: return
    old_pg, new_pg = res
    sr = self.runner.slot_runners[slot]
    _copy_kv_page(sr._kv_cache_specs, old_pg, new_pg)
    if self._slot_mtp_valid[slot] and sr.mtp is not None and sr._mtp_kv_cache_specs:
      _copy_kv_page(sr._mtp_kv_cache_specs, old_pg, new_pg)
    if (inv := getattr(sr._sync_slot_bt_fn, "invalidate", None)) is not None: inv()

  def _find_active_cow_match(self, req:SchedulerRequest, max_len:int) -> tuple[int, int, list[list[memoryview]]|None]:
    """Finds the longest safe copy-on-write prefix checkpoint across currently active text slots."""
    pm = self.runner.page_manager
    if pm is None or not self.active or max_len <= 0 or req.generated: return -1, 0, None
    if getattr(req, "media_spans", ()) or getattr(req, "image_specs", None): return -1, 0, None
    history = req.history
    best_slot, best_n, best_snap = -1, 0, None
    for s, src_req in self.active.items():
      if getattr(src_req, "_live_managed", False) or getattr(src_req, "image_specs", None): continue
      sr = self.runner.slot_runners[s]
      if sr._cached_media: continue
      src_tbl = pm.get_block_table(s)
      if not src_tbl: continue
      safe_lim = min(max_len, src_req.n, len(src_tbl) * pm.page_size)
      if safe_lim <= best_n: continue
      if sr.recurrent:
        hwm = max(sr._ring_hwm, src_req.n)
        for cp_toks, cp_media, cp_snap in sr._checkpoints:
          clen = len(cp_toks)
          if best_n < clen <= safe_lim and cp_media == () and history[:clen] == cp_toks:
            if not sr.ring or hwm <= sr.ring or hwm - clen <= sr.ring - sr.sw + 1:
              best_slot, best_n, best_snap = s, clen, cp_snap
      else:
        src_hist = src_req.history
        lim = min(safe_lim, len(src_hist))
        lcp = 0
        while lcp < lim and history[lcp] == src_hist[lcp]: lcp += 1
        if lcp > best_n: best_slot, best_n, best_snap = s, lcp, None
    return best_slot, best_n, best_snap

  def attach(self, req:SchedulerRequest) -> bool:
    if not self.free_slots: return False
    attach_t0 = time.perf_counter()
    gpu_slot, gpu_n, gpu_snap = self._find_best_slot(req)
    pm = self.runner.page_manager
    target = req.prefill_target
    limit = target if req.generated else target - 1
    media_spans: tuple[MediaSpan, ...] = tuple(getattr(req, "media_spans", ()))
    is_rec = self.runner.slot_runners[gpu_slot].recurrent
    ram_entry, ram_n = (self.ram_cache.find_longest_match(req.history, media_spans, max_len=limit, recurrent=is_rec)
                        if self.ram_cache.enabled else (None, 0))
    cow_slot, cow_n, cow_snap = self._find_active_cow_match(req, limit)
    watermark = max(1, len(self.active)) if self.active else 0

    if cow_slot >= 0 and cow_n > gpu_n and cow_n >= ram_n and pm is not None:
      slot = self._pick_victim_free_slot()
      sr = self.runner.slot_runners[slot]
      full_pages = cow_n // pm.page_size
      tail_toks = cow_n % pm.page_size
      req_pages = pm.logical_pages_for_tokens(max(min(target, self.max_context), 1))
      needed = max(0, req_pages - full_pages)
      reserved = self._reserved_active_pages()
      if pm.num_free_pages - reserved + self._reclaimable_free_slot_pages() < needed + watermark:
        return False
      if sr._cached_tokens: self._offload_slot_to_ram(slot)
      if len(pm.get_block_table(slot)) > 0: pm.free_slot(slot)
      sr._cached_tokens, sr._cached_media, sr._ring_hwm = [], (), 0
      sr._checkpoints.clear()
      if not self._evict_idle_pages(slot, needed + reserved, watermark): return False
      src_tbl = list(pm.get_block_table(cow_slot))
      if full_pages > 0: pm.share_prefix_pages(slot, src_tbl[:full_pages])
      base_dst = self._slot_rec_states(sr)
      mtp_dst = self._slot_mtp_rec_states(sr)
      n_base = len(base_dst)
      mtp_ok = (sr.mtp is not None and self._slot_mtp_valid[cow_slot] and self._slot_mtp_pos[cow_slot] >= cow_n
                and (not sr.recurrent or (cow_snap is not None and len(cow_snap) >= n_base + len(mtp_dst))))
      if tail_toks > 0:
        pm.allocate_for_range(slot, 0, cow_n)
        dst_pg = pm.get_block_table(slot)[full_pages]
        src_pg = src_tbl[full_pages]
        _copy_kv_page(sr._kv_cache_specs, src_pg, dst_pg)
        if mtp_ok and sr._mtp_kv_cache_specs: _copy_kv_page(sr._mtp_kv_cache_specs, src_pg, dst_pg)
      if sr.recurrent and cow_snap is not None:
        _restore_states(base_dst, cow_snap[:n_base])
        if mtp_ok and mtp_dst: _restore_states(mtp_dst, cow_snap[n_base:n_base + len(mtp_dst)])
      if (inv := getattr(sr._sync_slot_bt_fn, "invalidate", None)) is not None: inv()
      self.free_slots.remove(slot)
      self.active[slot] = req
      self._touch_slot(slot)
      sr._cached_tokens = list(req.history[:cow_n])
      sr._cached_media = ()
      sr._ring_hwm = cow_n
      if sr.recurrent and sr._max_checkpoints > 0 and cow_snap is not None:
        inherited = [(list(t), m, snap) for t, m, snap in self.runner.slot_runners[cow_slot]._checkpoints
                     if len(t) < cow_n and m == () and req.history[:len(t)] == t]
        inherited.append((list(req.history[:cow_n]), (), cow_snap))
        sr._checkpoints = inherited[-sr._max_checkpoints:]
      self._slot_mtp_valid[slot] = mtp_ok
      self._slot_mtp_pos[slot] = cow_n if mtp_ok else 0
      mtp_ready = mtp_ok and (sr.mtp is not None)
      mtp_adaptive = bool(MTP_ADAPTIVE.value) and not bool(getenv("MTP_FIXED", 0))
      mtp_ctrl = (_AdaptiveMTP(sr.mtp.max_draft, enabled=mtp_adaptive, cost_ratio=float(MTP_COST_RATIO.value))
                  if (mtp_ready and sr.mtp is not None) else None)
      mtp_vocab_win = (_DraftVocabWindow(sr.mtp.draft_vocab)
                       if (mtp_ready and sr.mtp is not None and sr.mtp.has_full_vocab_fallback) else None)
      if mtp_vocab_win is not None and req.ids: mtp_vocab_win.observe(req.ids[-64:])
      self.cow_forks += 1
      req.n = cow_n
      req.state = _SlotLease(slot=slot, cached_tokens=cow_n, cache_source="COW", base_checkpoints=len(sr._checkpoints),
                             mtp_ready=mtp_ready, mtp_ctrl=mtp_ctrl, mtp_vocab_win=mtp_vocab_win)
      attach_t1 = time.perf_counter()
      if not req.generated:
        if hasattr(req, "cached_tokens"): req.cached_tokens = cow_n
        if hasattr(req, "cache_source"): req.cache_source = "COW"
        if hasattr(req, "restore_ms"): req.restore_ms += (attach_t1 - attach_t0) * 1e3
        if hasattr(req, "_attach_t"): req._attach_t = attach_t1
      return True

    if ram_entry is not None and ram_n > gpu_n:
      slot = self._pick_victim_free_slot()
      sr = self.runner.slot_runners[slot]
      dst_pages: list[int] = []
      if pm is not None:
        req_pages = pm.logical_pages_for_tokens(max(min(target + (1 if req.generated else 0), self.max_context), 1))
        reserved = self._reserved_active_pages()
        if pm.num_free_pages - reserved + self._reclaimable_free_slot_pages() < req_pages + watermark:
          return False
        self.ram_cache.touch_entry(ram_entry)
        if sr._cached_tokens: self._offload_slot_to_ram(slot)
        if len(pm.get_block_table(slot)) > 0: pm.free_slot(slot)
        sr._cached_tokens, sr._cached_media, sr._ring_hwm = [], (), 0
        sr._checkpoints.clear()
        if not self._evict_idle_pages(slot, req_pages + reserved, watermark): return False
        pm.allocate_for_range(slot, 0, max(ram_n, 1))
        dst_pages = list(pm.get_block_table(slot))
      else:
        self.ram_cache.touch_entry(ram_entry)
        if sr._cached_tokens: self._offload_slot_to_ram(slot)
      mtp_restored = self._restore_slot_from_ram(slot, ram_entry, ram_n, dst_pages)
      self.ram_cache.record_hit(ram_entry)
      self.free_slots.remove(slot)
      self.active[slot] = req
      self._touch_slot(slot)
      sr._cached_tokens = list(req.history[:ram_n])
      sr._cached_media = _media_in_prefix(media_spans, ram_n)
      sr._ring_hwm = ram_n
      if sr.recurrent:
        cp_blobs = ([*ram_entry.rec_blobs, *ram_entry.mtp_rec_blobs] if mtp_restored else ram_entry.rec_blobs)
        sr._checkpoints = ([(list(req.history[:ram_n]), sr._cached_media, cp_blobs)]
                           if sr._max_checkpoints > 0 and cp_blobs else [])
      self._slot_mtp_valid[slot] = mtp_restored
      self._slot_mtp_pos[slot] = ram_n if mtp_restored else 0
      mtp_ready = mtp_restored and (sr.mtp is not None)
      mtp_adaptive = bool(MTP_ADAPTIVE.value) and not bool(getenv("MTP_FIXED", 0))
      mtp_ctrl = (_AdaptiveMTP(sr.mtp.max_draft, enabled=mtp_adaptive, cost_ratio=float(MTP_COST_RATIO.value))
                  if (mtp_ready and sr.mtp is not None) else None)
      mtp_vocab_win = (_DraftVocabWindow(sr.mtp.draft_vocab)
                       if (mtp_ready and sr.mtp is not None and sr.mtp.has_full_vocab_fallback) else None)
      if mtp_vocab_win is not None and req.ids: mtp_vocab_win.observe(req.ids[-64:])
      req.n = ram_n
      req.state = _SlotLease(slot=slot, cached_tokens=ram_n, cache_source="RAM", base_checkpoints=0,
                             mtp_ready=mtp_ready, mtp_ctrl=mtp_ctrl, mtp_vocab_win=mtp_vocab_win)
      attach_t1 = time.perf_counter()
      if not req.generated:
        if hasattr(req, "cached_tokens"): req.cached_tokens = ram_n
        if hasattr(req, "cache_source"): req.cache_source = "RAM"
        if hasattr(req, "restore_ms"): req.restore_ms += (attach_t1 - attach_t0) * 1e3
        if hasattr(req, "_attach_t"): req._attach_t = attach_t1
      return True

    slot, best_n, snap = gpu_slot, gpu_n, gpu_snap
    sr = self.runner.slot_runners[slot]
    if pm is not None:
      cur_tbl = pm.get_block_table(slot)
      if best_n > 0 and len(cur_tbl) < pm.logical_pages_for_tokens(best_n):
        best_n, snap = 0, None
      req_pages = pm.logical_pages_for_tokens(max(min(target + (1 if req.generated else 0), self.max_context), 1))
      reserved = self._reserved_active_pages()
      if best_n == 0:
        if pm.num_free_pages - reserved + self._reclaimable_free_slot_pages() < req_pages + watermark:
          return False
        if sr._cached_tokens: self._offload_slot_to_ram(slot)
        if len(cur_tbl) > 0: pm.free_slot(slot)
        needed = req_pages
      else:
        keep_pages = pm.logical_pages_for_tokens(best_n)
        kept = min(len(cur_tbl), keep_pages)
        trunc_reclaim = sum(1 for pg in cur_tbl[keep_pages:] if pm.refcount[pg] == 1) if len(cur_tbl) > keep_pages else 0
        tail_idx = best_n // pm.page_size
        cow_extra = 1 if (best_n % pm.page_size != 0 and tail_idx < len(cur_tbl) and pm.refcount[cur_tbl[tail_idx]] > 1) else 0
        needed = max(0, req_pages - kept) + cow_extra
        if pm.num_free_pages - reserved + trunc_reclaim + self._reclaimable_free_slot_pages(exclude_slot=slot) < needed + watermark:
          return False
        if len(sr._cached_tokens) > best_n and best_n * 2 < len(sr._cached_tokens) and len(sr._cached_tokens) - best_n >= 1024:
          self._offload_slot_to_ram(slot)
        if len(cur_tbl) > keep_pages: pm.truncate_slot(slot, best_n)
      if not self._evict_idle_pages(slot, needed + reserved, watermark):
        return False
      if best_n > 0: self._ensure_private_tail_page(slot, best_n)
    else:
      if len(sr._cached_tokens) > best_n and (best_n == 0 or (best_n * 2 < len(sr._cached_tokens) and len(sr._cached_tokens) - best_n >= 1024)):
        self._offload_slot_to_ram(slot)
    self.free_slots.remove(slot)
    self.active[slot] = req
    self._touch_slot(slot)
    if sr.recurrent:
      if snap is not None: _restore_states(sr._get_recurrent_states(), snap)
      sr._checkpoints = [cp for cp in sr._checkpoints if len(cp[0]) <= best_n and req.history[:len(cp[0])] == cp[0] and cp[1] == ()]
      sr._cached_tokens = list(req.history[:best_n])
      sr._cached_media = ()
    else:
      sr._cached_tokens = sr._cached_tokens[:best_n]
      sr._cached_media = ()
    if best_n == 0:
      sr._ring_hwm = 0
      self._slot_mtp_valid[slot] = (sr.mtp is not None)
      self._slot_mtp_pos[slot] = 0
    mtp_ready = (sr.mtp is not None) and (best_n == 0 or self._slot_mtp_valid[slot])
    mtp_adaptive = bool(MTP_ADAPTIVE.value) and not bool(getenv("MTP_FIXED", 0))
    mtp_ctrl = _AdaptiveMTP(sr.mtp.max_draft, enabled=mtp_adaptive, cost_ratio=float(MTP_COST_RATIO.value)) if (mtp_ready and sr.mtp is not None) else None
    mtp_vocab_win = _DraftVocabWindow(sr.mtp.draft_vocab) if (mtp_ready and sr.mtp is not None and sr.mtp.has_full_vocab_fallback) else None
    if mtp_vocab_win is not None and req.ids: mtp_vocab_win.observe(req.ids[-64:])
    spl = getattr(req, "system_prefix_len", 0)
    if self.ram_cache.enabled and spl > 0 and best_n >= spl:
      self.ram_cache.mark_reused(req.ids[:spl], _media_in_prefix(media_spans, spl), pin=True)
    cache_source = "VRAM" if best_n > 0 else "miss"
    req.n = best_n
    req.state = _SlotLease(slot=slot, cached_tokens=best_n, cache_source=cache_source, base_checkpoints=len(sr._checkpoints),
                           mtp_ready=mtp_ready, mtp_ctrl=mtp_ctrl, mtp_vocab_win=mtp_vocab_win)
    attach_t1 = time.perf_counter()
    if not req.generated:
      if hasattr(req, "cached_tokens"): req.cached_tokens = best_n
      if hasattr(req, "cache_source"): req.cache_source = cache_source
      if hasattr(req, "restore_ms"): req.restore_ms += (attach_t1 - attach_t0) * 1e3
      if hasattr(req, "_attach_t"): req._attach_t = attach_t1
    return True

  @staticmethod
  def _sample_out(out:Any, req:SchedulerRequest) -> int:
    if isinstance(out, int): return int(out)
    if out.dtype == dtypes.int32 and out.numel() == 1: return _fast_host_int(out)
    pp, rp, pen_t, rep_t = _effective_penalties(req)
    return sample_logits(_fast_host_numpy(out), temperature=req.temperature, top_k=req.top_k, top_p=req.top_p, min_p=req.min_p,
                         presence_penalty=pp, repetition_penalty=rp, pen_tokens=pen_t, rep_tokens=rep_t)

  def prefill(self, req:SchedulerRequest, end:int, *, replay:bool=False, should_yield:Callable[[], bool]|None=None,
              on_progress:Callable[[int], None]|None=None) -> StepResult:
    lease: _SlotLease = req.state
    sr = self.runner.slot_runners[lease.slot]
    pf_kw: dict[str, Any] = {"temperature": req.temperature}
    if should_yield is not None: pf_kw["should_yield"] = should_yield
    if on_progress is not None: pf_kw["on_progress"] = on_progress
    out = sr.prefill_range(req.history, req.n, end, **pf_kw)
    actual_end = getattr(sr, "_last_prefill_end", end) if should_yield is not None else end
    if lease.mtp_ready and sr.mtp is not None:
      self._slot_mtp_pos[lease.slot] = max(self._slot_mtp_pos[lease.slot], actual_end)
    lease.mtp_cands_ok = (out.dtype != dtypes.int32)
    lease.mtp_prev_acc = 0
    lease.mtp_prev_toks = []
    spl = getattr(req, "system_prefix_len", 0)
    if not replay and self.ram_cache.enabled and spl > 0 and actual_end == spl and not self.ram_cache.contains(req.ids[:actual_end]):
      self._snapshot_slot_to_ram(lease.slot, req.ids[:actual_end], (), pinned=True, reuse_checkpoint=False)
    if actual_end == req.prefill_target and not replay:
      if sr.recurrent: sr._save_checkpoint(req.ids[:actual_end])
      return StepResult(tokens=[self._sample_out(out, req)], n=actual_end)
    if not replay and sr.recurrent and actual_end > 0:
      last_cp = len(sr._checkpoints[-1][0]) if sr._checkpoints else 0
      if actual_end - last_cp >= 16384: sr._save_checkpoint(req.ids[:actual_end])
    return StepResult(tokens=[], n=actual_end)

  def _zero_skipped_mtp_pages(self, slot:int, end_pos:int) -> None:
    pm = self.runner.page_manager
    sr = self.runner.slot_runners[slot]
    if pm is None or sr.mtp is None or not sr._mtp_kv_cache_specs: return
    pm.allocate_for_range(slot, 0, end_pos)
    bt = pm.get_block_table(slot)
    valid_pages = pm.logical_pages_for_tokens(self._slot_mtp_pos[slot]) if self._slot_mtp_pos[slot] > 0 else 0
    if valid_pages < len(bt):
      _zero_kv_pages(sr._mtp_kv_cache_specs, bt[valid_pages:], seq_axes=(1,))

  def _swap_slots_for_mtp(self, src:int, dst:int) -> bool:
    """Zero-copy migrates an active request from non-MTP `src` into idle MTP `dst`, preserving `dst`'s cached chat in `src`."""
    pm = self.runner.page_manager
    if pm is None or src == dst or src not in self.active or dst not in self.free_slots: return False
    sr_src, sr_dst = self.runner.slot_runners[src], self.runner.slot_runners[dst]
    if sr_dst.mtp is None: return False
    s_states, d_states = self._slot_rec_states(sr_src), self._slot_rec_states(sr_dst)
    if len(s_states) != len(d_states): return False
    sr_dst._flush_mtp_rollback()
    sr_src._flush_mtp_rollback()
    pm.swap_slots(src, dst)
    for s_i, sr_i in ((src, sr_src), (dst, sr_dst)):
      if sr_i._sync_slot_bt_fn is not None:
        if (inv := getattr(sr_i._sync_slot_bt_fn, "invalidate", None)) is not None: inv()
        sr_i._sync_slot_bt_fn(s_i, list(pm.get_block_table(s_i)))
    if s_states:
      if sr_dst._cached_tokens:
        tmp = [t.clone().realize() for t in d_states]
        Tensor.realize(*[d.assign(st) for d, st in zip(d_states, s_states)])
        Tensor.realize(*[st.assign(t) for st, t in zip(s_states, tmp)])
      else:
        Tensor.realize(*[d.assign(st) for d, st in zip(d_states, s_states)])
    sr_src._cached_tokens, sr_dst._cached_tokens = sr_dst._cached_tokens, sr_src._cached_tokens
    sr_src._cached_media, sr_dst._cached_media = sr_dst._cached_media, sr_src._cached_media
    sr_src._checkpoints, sr_dst._checkpoints = sr_dst._checkpoints, sr_src._checkpoints
    sr_src._ring_hwm, sr_dst._ring_hwm = sr_dst._ring_hwm, sr_src._ring_hwm
    self._slot_last_used[src], self._slot_last_used[dst] = self._slot_last_used[dst], self._slot_last_used[src]
    sr_src._mtp_rec_slot = 0
    sr_dst._mtp_rec_slot = 0
    self._slot_mtp_valid[src] = False
    self._slot_mtp_valid[dst] = False
    self._slot_mtp_pos[src] = 0
    self._slot_mtp_pos[dst] = 0
    req = self.active.pop(src)
    self.active[dst] = req
    self.free_slots.remove(dst)
    self.free_slots.append(src)
    lease: _SlotLease = req.state
    lease.slot = dst
    lease.mtp_ready = False
    lease.mtp_prev_acc = 0
    lease.mtp_prev_toks = []
    self.mtp_slot_swaps += 1
    return True

  def preempt(self, req:SchedulerRequest) -> bool:
    """Pauses an active request, offloads its KV+recurrent state to host RAM (if enabled), frees its VRAM pages & slot."""
    if req.state is None: return False
    lease: _SlotLease = req.state
    slot = lease.slot
    if slot not in self.active: return False
    sr = self.runner.slot_runners[slot]
    pm = self.runner.page_manager
    committed_len = min(len(req.history), req.n)
    if lease.mtp_steps > 0 and lease.mtp_ready and sr.mtp is not None:
      sync_need = lease.mtp_last_pos + max(lease.mtp_prev_acc, lease.mtp_last_depth) + 2
      can_sync = (pm is None or pm.logical_pages_for_tokens(sync_need) <= len(pm.get_block_table(slot)) + pm.num_free_pages)
      if can_sync:
        emitted_from_step = max(0, len(req.history) - (lease.mtp_last_pos + 1))
        keep_acc = sr.sync_mtp_on_exit(lease.mtp_last_pos, lease.mtp_last_depth, lease.mtp_prev_acc,
                                       lease.mtp_prev_toks, emitted_from_step, temperature=req.temperature)
        committed_len = min(len(req.history), lease.mtp_last_pos + keep_acc + 1)
      else:
        sr._flush_mtp_rollback()
        self._slot_mtp_valid[slot] = False
    if committed_len > 0:
      committed = list(req.history[:committed_len])
      sr._cached_tokens = committed
      sr._cached_media = ()
      if sr.recurrent: sr._save_checkpoint(committed)
      self._offload_slot_to_ram(slot)
    if pm is not None: pm.free_slot(slot)
    sr._cached_tokens = []
    sr._cached_media = ()
    sr._checkpoints.clear()
    sr._ring_hwm = 0
    sr._mtp_rec_slot = 0
    self._slot_mtp_valid[slot] = (sr.mtp is not None)
    self._slot_mtp_pos[slot] = 0
    self.active.pop(slot, None)
    if slot not in self.free_slots: self.free_slots.append(slot)
    req.state = None
    req.n = 0
    self.preemptions += 1
    return True

  def prepare_step_capacity(self, step_reqs:list[SchedulerRequest], target_pos:dict[SchedulerRequest, int],
                            active_order:list[SchedulerRequest]) -> list[SchedulerRequest]:
    """Ensures enough free KV pages for `step_reqs`: evicts idle cached slots first, then LIFO-preempts active slots to RAM."""
    pm = self.runner.page_manager
    if pm is None or not step_reqs: return []
    def _need_pages(reqs_list:list[SchedulerRequest]) -> int:
      tot = 0
      for r in reqs_list:
        if r.state is None: continue
        end_p = min(max(target_pos.get(r, r.n + 1), 1), self.max_context)
        need_tot = pm.logical_pages_for_tokens(end_p)
        cur = len(pm.get_block_table(r.state.slot))
        if need_tot > cur: tot += need_tot - cur
      return tot
    need = _need_pages(step_reqs)
    if need <= pm.num_free_pages: return []
    self._evict_idle_pages(-1, need, watermark=0)
    if need <= pm.num_free_pages: return []
    candidates = [r for r in active_order if r.state is not None and not r.done]
    surviving = list(step_reqs)
    preempted: list[SchedulerRequest] = []
    # Never preempt the last active request so forward progress is always guaranteed.
    while len(candidates) > 1 and pm.num_free_pages < _need_pages(surviving):
      victim = candidates.pop()
      if self.preempt(victim):
        preempted.append(victim)
        if victim in surviving: surviving.remove(victim)
    return preempted

  @property
  def decode_page_lookahead(self) -> int:
    la = 2
    for sr in self.runner.slot_runners:
      if sr.mtp is not None: la = max(la, sr.mtp.max_draft + 2)
    if self.runner.batch_mtp is not None:
      la = max(la, self.runner.batch_mtp.max_draft + 2)
    return la

  def decode(self, reqs:list[SchedulerRequest]) -> list[StepResult]:
    if (pm := self.runner.page_manager) is not None:
      la = self.decode_page_lookahead
      need_new = sum(max(0, pm.logical_pages_for_tokens(min(r.n + la, self.max_context)) - len(pm.get_block_table(r.state.slot)))
                     for r in reqs)
      if need_new > 0 and pm.num_free_pages < need_new:
        self._evict_idle_pages(-1, need_new, watermark=0)
    # Dynamic B=1 MTP fast path:
    # 1. If a lone survivor is on a non-MTP slot (slot >= 2) and an MTP slot (0/1) is idle, zero-copy swap it into the MTP slot.
    # 2. If an MTP slot lost blk.40 sync (after a B>=3 burst or migration), zero any skipped blk.40 indexer pages and run 1 decode_one
    #    (which populates mtp_verify_h via _mtp_post) to immediately re-arm lossless MTP for the rest of the solo tail!
    if len(reqs) == 1:
      r = reqs[0]
      lease: _SlotLease = r.state
      sr = self.runner.slot_runners[lease.slot]
      if sr.mtp is None and self.runner.page_manager is not None and self.free_slots:
        idle_mtp = [s for s in self.free_slots if self.runner.slot_runners[s].mtp is not None]
        if idle_mtp:
          dst = min(idle_mtp, key=lambda s: (1 if self.runner.slot_runners[s]._cached_media else 0,
                                             len(self.runner.slot_runners[s]._cached_tokens)))
          if self._swap_slots_for_mtp(lease.slot, dst):
            sr = self.runner.slot_runners[lease.slot]
      mtp = sr.mtp
      is_greedy = (r.temperature <= 0.0 or r.top_k == 1 or r.top_p <= 0.0 or r.min_p >= 1.0)
      if (mtp is not None and not lease.mtp_ready and 1 in mtp.draft_jits and 2 in mtp.verify_jits
          and bool(sr._mtp_kv_cache_specs) and 0 < r.n < sr.max_context - mtp.max_draft - 1):
        self._zero_skipped_mtp_pages(lease.slot, r.n + mtp.max_draft + 2)
        sr._flush_mtp_rollback()
        out = sr.decode_one(_req_tok_at(r, r.n), r.n, _ReqSeq(r.ids, r.generated), temperature=r.temperature)
        self.single_decode_calls += 1
        tok = self._sample_out(out, r)
        mtp_adaptive = bool(MTP_ADAPTIVE.value) and not bool(getenv("MTP_FIXED", 0))
        lease.mtp_cands_ok = (out.dtype != dtypes.int32)
        lease.mtp_ready = True
        lease.mtp_prev_acc = 0
        lease.mtp_prev_toks = []
        lease.mtp_ctrl = _AdaptiveMTP(mtp.max_draft, enabled=mtp_adaptive, cost_ratio=float(MTP_COST_RATIO.value))
        lease.mtp_vocab_win = _DraftVocabWindow(mtp.draft_vocab) if mtp.has_full_vocab_fallback else None
        if lease.mtp_vocab_win is not None: lease.mtp_vocab_win.observe([*r.ids[-32:], *r.generated[-32:], tok])
        self._slot_mtp_valid[lease.slot] = True
        self._slot_mtp_pos[lease.slot] = r.n + 1
        self.mtp_rearms += 1
        return [StepResult(tokens=[tok], n=r.n + 1)]
      if (mtp is not None and lease.mtp_ready and lease.mtp_ctrl is not None
          and 0 < r.n < sr.max_context - mtp.max_draft - 1 and (is_greedy or lease.mtp_cands_ok)):
        pp, rp, pen_t, rep_t = _effective_penalties(r)
        step_toks, n_acc, acc_drafts, depth = sr.decode_mtp_step(
          _req_tok_at(r, r.n), r.n, _ReqSeq(r.ids, r.generated), lease.mtp_ctrl, lease.mtp_prev_acc, lease.mtp_prev_toks,
          temperature=r.temperature, top_k=r.top_k, top_p=r.top_p, min_p=r.min_p, vocab_win=lease.mtp_vocab_win,
          presence_penalty=pp, repetition_penalty=rp, pen_tokens=pen_t, rep_tokens=rep_t)
        lease.mtp_last_pos = r.n
        lease.mtp_last_depth = depth
        lease.mtp_prev_acc = n_acc
        lease.mtp_prev_toks = acc_drafts
        lease.mtp_steps += 1
        lease.mtp_drafts += depth
        lease.mtp_accepted += n_acc
        self._slot_mtp_pos[lease.slot] = r.n + len(step_toks)
        if hasattr(r, "draft_n"): r.draft_n = lease.mtp_drafts
        if hasattr(r, "draft_n_accepted"): r.draft_n_accepted = lease.mtp_accepted
        if hasattr(r, "draft_steps"): r.draft_steps = lease.mtp_steps
        if hasattr(r, "mtp_depth"): r.mtp_depth = depth
        self.mtp_decode_calls += 1
        return [StepResult(tokens=step_toks, n=r.n + len(step_toks))]

    # Batched MTP fast paths (B=2 d<=2, B=3 d=1, B=4 paired 2x B=2 d<=2) for MTP-ready slots with warm paged blk.40 KV
    bmtp = self.runner.batch_mtp
    if len(reqs) >= 2 and bool(MTP_BATCH2.value) and bmtp is not None and self._batch2_mtp_ctrl is not None:
      ordered_all = sorted(((req.state.slot, idx, req) for idx, req in enumerate(reqs)), key=lambda x: x[0])
      lim = self.max_context - bmtp.max_draft - 1
      def _slot_bmtp_ok(slot_id:int, req:Request) -> bool:
        lb: _SlotLease = req.state
        if not (0 <= slot_id < bmtp.mtp_slots and lb.mtp_ready and 0 < req.n < lim): return False
        if self.runner.slot_runners[slot_id].mtp is None: return False
        g = (req.temperature <= 0.0 or req.top_k == 1 or req.top_p <= 0.0 or req.min_p >= 1.0)
        return g or lb.mtp_cands_ok
      def _record_bmtp(res_list:list[tuple[list[int], int, list[int], int]], grp_ord:list[tuple[int, int, Request]],
                       out_sr:list[StepResult|None]) -> None:
        for (step_toks, n_acc, acc_drafts, depth), (_, orig_idx, r) in zip(res_list, grp_ord):
          lb: _SlotLease = r.state
          lb.mtp_last_pos = r.n
          lb.mtp_last_depth = depth
          lb.mtp_prev_acc = n_acc
          lb.mtp_prev_toks = acc_drafts
          lb.mtp_steps += 1
          lb.mtp_drafts += depth
          lb.mtp_accepted += n_acc
          self._slot_mtp_pos[lb.slot] = r.n + len(step_toks)
          if hasattr(r, "draft_n"): r.draft_n = lb.mtp_drafts
          if hasattr(r, "draft_n_accepted"): r.draft_n_accepted = lb.mtp_accepted
          if hasattr(r, "draft_steps"): r.draft_steps = lb.mtp_steps
          if hasattr(r, "mtp_depth"): r.mtp_depth = depth
          out_sr[orig_idx] = StepResult(tokens=step_toks, n=r.n + len(step_toks))
        self.mtp_decode_calls += 1
        self.batch_mtp_decode_calls += 1
      def _run_b2_pair(grp2:list[tuple[int, int, Request]], ctrl:_JointAdaptiveMTP, pair_attr:str) -> list[tuple[list[int], int, list[int], int]]|None:
        (s0, _, r0), (s1, _, r1) = grp2
        l0: _SlotLease = r0.state
        l1: _SlotLease = r1.state
        pair_key = (id(r0), id(r1))
        if getattr(self, pair_attr) != pair_key:
          ctrl.reset_pair()
          setattr(self, pair_attr, pair_key)
        ep0, ep1 = _effective_penalties(r0), _effective_penalties(r1)
        return self.runner.decode_mtp_batch2_step(
          (s0, s1), [_req_tok_at(r0, r0.n), _req_tok_at(r1, r1.n)], [r0.n, r1.n],
          [_ReqSeq(r0.ids, r0.generated), _ReqSeq(r1.ids, r1.generated)], ctrl,
          [l0.mtp_prev_acc, l1.mtp_prev_acc], [l0.mtp_prev_toks, l1.mtp_prev_toks],
          [r0.temperature, r1.temperature], [r0.top_k, r1.top_k], [r0.top_p, r1.top_p], [r0.min_p, r1.min_p],
          vocab_wins=[l0.mtp_vocab_win, l1.mtp_vocab_win],
          presence_penalties=(ep0[0], ep1[0]), repetition_penalties=(ep0[1], ep1[1]),
          pen_tokens_list=(ep0[2], ep1[2]), rep_tokens_list=(ep0[3], ep1[3]),
        )

      mtp_ord = [(s, idx, r) for s, idx, r in ordered_all if _slot_bmtp_ok(s, r)]
      plain_ord = [(s, idx, r) for s, idx, r in ordered_all if not _slot_bmtp_ok(s, r)]
      if mtp_ord:
        out_sr: list[StepResult|None] = [None] * len(reqs)
        ran_mtp = False
        if len(mtp_ord) == 1:
          s0, orig_idx, r0 = mtp_ord[0]
          l0: _SlotLease = r0.state
          if l0.mtp_ctrl is not None:
            sr0 = self.runner.slot_runners[s0]
            pp0, rp0, pen0, rep0 = _effective_penalties(r0)
            step_toks, n_acc, acc_drafts, depth = sr0.decode_mtp_step(
              _req_tok_at(r0, r0.n), r0.n, _ReqSeq(r0.ids, r0.generated), l0.mtp_ctrl,
              l0.mtp_prev_acc, l0.mtp_prev_toks,
              temperature=r0.temperature, top_k=r0.top_k, top_p=r0.top_p, min_p=r0.min_p,
              vocab_win=l0.mtp_vocab_win, presence_penalty=pp0, repetition_penalty=rp0,
              pen_tokens=pen0, rep_tokens=rep0,
            )
            _record_bmtp([(step_toks, n_acc, acc_drafts, depth)], mtp_ord, out_sr)
            self.batch_mtp_decode_calls -= 1
            ran_mtp = True
        elif len(mtp_ord) == 2:
          b2_res = _run_b2_pair(mtp_ord, self._batch2_mtp_ctrl, "_batch2_mtp_pair")
          if b2_res is not None:
            _record_bmtp(b2_res, mtp_ord, out_sr)
            ran_mtp = True
        elif len(mtp_ord) == 3:
          if bmtp.b3_verify_jit is not None and bmtp.b3_draft_jits is not None:
            (s0, _, r0), (s1, _, r1), (s2, _, r2) = mtp_ord
            l0, l1, l2 = r0.state, r1.state, r2.state
            eps3 = [_effective_penalties(rx) for rx in (r0, r1, r2)]
            b3_res = self.runner.decode_mtp_batch3_step(
              (s0, s1, s2),
              [_req_tok_at(r0, r0.n), _req_tok_at(r1, r1.n), _req_tok_at(r2, r2.n)],
              [r0.n, r1.n, r2.n],
              [_ReqSeq(r0.ids, r0.generated), _ReqSeq(r1.ids, r1.generated), _ReqSeq(r2.ids, r2.generated)],
              [l0.mtp_prev_acc, l1.mtp_prev_acc, l2.mtp_prev_acc],
              [l0.mtp_prev_toks, l1.mtp_prev_toks, l2.mtp_prev_toks],
              [r0.temperature, r1.temperature, r2.temperature],
              [r0.top_k, r1.top_k, r2.top_k], [r0.top_p, r1.top_p, r2.top_p], [r0.min_p, r1.min_p, r2.min_p],
              vocab_wins=[l0.mtp_vocab_win, l1.mtp_vocab_win, l2.mtp_vocab_win],
              presence_penalties=[e[0] for e in eps3], repetition_penalties=[e[1] for e in eps3],
              pen_tokens_list=[e[2] for e in eps3], rep_tokens_list=[e[3] for e in eps3],
            )
            if b3_res is not None:
              _record_bmtp(b3_res, mtp_ord, out_sr)
              ran_mtp = True
          else:
            # Compatibility with older exported .jit files lacking b3_verify_jit: run B=2 + solo MTP to keep MTP warm.
            b2_res = _run_b2_pair(mtp_ord[:2], self._batch2_mtp_ctrl, "_batch2_mtp_pair")
            if b2_res is not None:
              _record_bmtp(b2_res, mtp_ord[:2], out_sr)
              s2, idx2, r2 = mtp_ord[2]
              l2 = r2.state
              if l2.mtp_ctrl is not None:
                pp2, rp2, pen2, rep2 = _effective_penalties(r2)
                step_toks, n_acc, acc_drafts, depth = self.runner.slot_runners[s2].decode_mtp_step(
                  _req_tok_at(r2, r2.n), r2.n, _ReqSeq(r2.ids, r2.generated), l2.mtp_ctrl,
                  l2.mtp_prev_acc, l2.mtp_prev_toks,
                  temperature=r2.temperature, top_k=r2.top_k, top_p=r2.top_p, min_p=r2.min_p,
                  vocab_win=l2.mtp_vocab_win, presence_penalty=pp2, repetition_penalty=rp2,
                  pen_tokens=pen2, rep_tokens=rep2,
                )
                _record_bmtp([(step_toks, n_acc, acc_drafts, depth)], [mtp_ord[2]], out_sr)
                self.batch_mtp_decode_calls -= 1
                ran_mtp = True
        elif len(mtp_ord) == 4 and self._batch2_mtp_ctrl_aux is not None:
          p0, p1 = mtp_ord[:2], mtp_ord[2:]
          r_p0 = _run_b2_pair(p0, self._batch2_mtp_ctrl, "_batch2_mtp_pair")
          if r_p0 is not None:
            _record_bmtp(r_p0, p0, out_sr)
            r_p1 = _run_b2_pair(p1, self._batch2_mtp_ctrl_aux, "_batch2_mtp_pair_aux")
            if r_p1 is not None:
              _record_bmtp(r_p1, p1, out_sr)
            else:
              plain_ord = [*p1, *plain_ord]
            ran_mtp = True
        if ran_mtp:
          if plain_ord:
            for s, orig_idx, r in plain_ord:
              r.state.mtp_ready = False
              self._slot_mtp_valid[s] = False
            if len(plain_ord) >= 2 and self.runner.get_batch_decode_jit(tuple(s for s, _, _ in plain_ord)) is not None:
              outs_pl = self.runner.decode_batch(
                tuple(s for s, _, _ in plain_ord), [_req_tok_at(r, r.n) for _, _, r in plain_ord],
                [r.n for _, _, r in plain_ord], [_ReqSeq(r.ids, r.generated) for _, _, r in plain_ord],
                [r.temperature for _, _, r in plain_ord],
              )
              self.batch_decode_calls += 1
              for out_bi, (_, orig_idx, r) in zip(outs_pl, plain_ord):
                out_sr[orig_idx] = StepResult(tokens=[self._sample_out(out_bi, r)], n=r.n + 1)
            else:
              for s, orig_idx, r in plain_ord:
                sr = self.runner.slot_runners[s]
                tok_out = self._sample_out(sr.decode_one(_req_tok_at(r, r.n), r.n, _ReqSeq(r.ids, r.generated), temperature=r.temperature), r)
                out_sr[orig_idx] = StepResult(tokens=[tok_out], n=r.n + 1)
          return [x for x in out_sr if x is not None]

    # Entering non-MTP B >= 2 batched decode permanently disables MTP for those slots so we never pay blk.40 catch-up.
    if len(reqs) >= 2:
      for r in reqs:
        lease_b: _SlotLease = r.state
        lease_b.mtp_ready = False
        self._slot_mtp_valid[lease_b.slot] = False

    results: list[StepResult|None] = [None] * len(reqs)
    ordered = sorted(((req.state.slot, idx, req) for idx, req in enumerate(reqs)), key=lambda x: x[0])
    i = 0
    while i < len(ordered):
      used_batch = False
      if len(ordered) - i >= 2:
        max_b = min(len(ordered) - i, self.runner.max_batch_decode)
        for b in range(max_b, 1, -1):
          grp = ordered[i:i + b]
          slot_ids = tuple(s for s, _, _ in grp)
          if self.runner.get_batch_decode_jit(slot_ids) is not None:
            outs = self.runner.decode_batch(
              slot_ids,
              [_req_tok_at(r, r.n) for _, _, r in grp],
              [r.n for _, _, r in grp],
              [_ReqSeq(r.ids, r.generated) for _, _, r in grp],
              [r.temperature for _, _, r in grp],
            )
            self.batch_decode_calls += 1
            for out_bi, (_, orig_idx, r) in zip(outs, grp):
              results[orig_idx] = StepResult(tokens=[self._sample_out(out_bi, r)], n=r.n + 1)
            i += b
            used_batch = True
            break
      if not used_batch:
        s, orig_idx, r = ordered[i]
        r_seq = _ReqSeq(r.ids, r.generated)
        if self.runner.static_batch_jits and 1 in self.runner.static_batch_jits and self.runner.page_manager is not None:
          (out,) = self.runner.decode_static_batch((s,), [_req_tok_at(r, r.n)], [r.n], [r_seq], [r.temperature])
        else:
          sr = self.runner.slot_runners[s]
          out = sr.decode_one(_req_tok_at(r, r.n), r.n, r_seq, temperature=r.temperature)
        self.single_decode_calls += 1
        results[orig_idx] = StepResult(tokens=[self._sample_out(out, r)], n=r.n + 1)
        i += 1
    return [r for r in results if r is not None]

  def ensure_slot0_media_capacity(self, end_pos:int, active_order:list[SchedulerRequest]) -> list[SchedulerRequest]:
    """Ensures enough free KV pages for slot 0 media decode up to `end_pos`: evicts idle slots first, then LIFO-preempts active text slots."""
    pm = self.runner.page_manager
    if pm is None: return []
    need_tot = pm.logical_pages_for_tokens(min(max(end_pos, 1), self.max_context))
    need = max(0, need_tot - len(pm.get_block_table(0)))
    if need <= pm.num_free_pages: return []
    self._evict_idle_pages(0, need, watermark=0)
    if need <= pm.num_free_pages: return []
    preempted: list[SchedulerRequest] = []
    candidates = [r for r in active_order if r.state is not None and not r.done and r.state.slot != 0]
    while candidates and pm.num_free_pages < need:
      victim = candidates.pop()
      if self.preempt(victim): preempted.append(victim)
    return preempted

  def can_run_media_on_slot0(self, req_ids:list[int]) -> bool:
    """Returns True when slot 0 is free and the KV pool has enough capacity (after idle eviction) to run a media
    request on slot 0 without starving any currently active text slots."""
    if 0 not in self.free_slots: return False
    if not self.active: return True
    pm = self.runner.page_manager
    if pm is None: return True
    req_pages = pm.logical_pages_for_tokens(len(req_ids) + self.decode_page_lookahead)
    res_active = self._reserved_active_pages(exclude_slot=0)
    watermark = max(1, len(self.active))
    avail = pm.num_free_pages + self._reclaimable_free_slot_pages()
    return avail >= req_pages + res_active + watermark

  def _find_peer_cow_match_for_slot0(self, req_ids:list[int], max_len:int) -> tuple[int, int, list[list[memoryview]]|None]:
    """Finds the longest safe copy-on-write pure-text prefix match across peer slots (1..n_slots-1), both idle and active."""
    pm = self.runner.page_manager
    if pm is None or self.n_slots <= 1 or max_len <= 0: return -1, 0, None
    best_slot, best_n, best_snap = -1, 0, None
    for s in range(1, self.n_slots):
      sr = self.runner.slot_runners[s]
      if sr._cached_media: continue
      src_tbl = pm.get_block_table(s)
      if not src_tbl: continue
      is_active = s in self.active
      if is_active:
        src_req = self.active[s]
        if getattr(src_req, "_live_managed", False) or getattr(src_req, "image_specs", None): continue
        safe_lim = min(max_len, src_req.n, len(src_tbl) * pm.page_size)
      else:
        safe_lim = min(max_len, len(sr._cached_tokens), len(src_tbl) * pm.page_size)
      if safe_lim <= best_n: continue
      if sr.recurrent:
        hwm = max(sr._ring_hwm, self.active[s].n if is_active else len(sr._cached_tokens))
        if not is_active:
          cl_cur = len(sr._cached_tokens)
          if best_n < cl_cur <= safe_lim and req_ids[:cl_cur] == sr._cached_tokens:
            cp_hit = next((snap for t, m, snap in reversed(sr._checkpoints) if len(t) == cl_cur and m == ()), None)
            best_slot, best_n, best_snap = s, cl_cur, cp_hit
        for cp_toks, cp_media, cp_snap in sr._checkpoints:
          clen = len(cp_toks)
          if best_n < clen <= safe_lim and cp_media == () and req_ids[:clen] == cp_toks:
            if not sr.ring or hwm <= sr.ring or hwm - clen <= sr.ring - sr.sw + 1:
              best_slot, best_n, best_snap = s, clen, cp_snap
      else:
        src_toks = self.active[s].history if is_active else sr._cached_tokens
        lim = min(safe_lim, len(src_toks))
        lcp = 0
        while lcp < lim and req_ids[lcp] == src_toks[lcp]: lcp += 1
        if lcp > best_n: best_slot, best_n, best_snap = s, lcp, None
    return best_slot, best_n, best_snap

  def _swap_idle_slot_with_slot0(self, peer:int) -> bool:
    """Zero-copy swaps cached KV pages, recurrent states, and metadata between slot 0 and an idle peer slot."""
    pm = self.runner.page_manager
    if pm is None or peer == 0 or peer not in self.free_slots: return False
    sr0, srp = self.runner.slot_runners[0], self.runner.slot_runners[peer]
    s0_states, sp_states = self._slot_rec_states(sr0), self._slot_rec_states(srp)
    if len(s0_states) != len(sp_states): return False
    s0_mtp_states, sp_mtp_states = self._slot_mtp_rec_states(sr0), self._slot_mtp_rec_states(srp)
    sr0._flush_mtp_rollback()
    srp._flush_mtp_rollback()
    pm.swap_slots(0, peer)
    for s_i, sr_i in ((0, sr0), (peer, srp)):
      if sr_i._sync_slot_bt_fn is not None:
        if (inv := getattr(sr_i._sync_slot_bt_fn, "invalidate", None)) is not None: inv()
        sr_i._sync_slot_bt_fn(s_i, list(pm.get_block_table(s_i)))
    s0_non_empty, sp_non_empty = bool(sr0._cached_tokens), bool(srp._cached_tokens)
    if s0_states:
      _sync_devices(s0_states)
      if s0_non_empty and sp_non_empty:
        tmp = [t.clone().realize() for t in sp_states]
        Tensor.realize(*[d.assign(st) for d, st in zip(sp_states, s0_states)])
        Tensor.realize(*[st.assign(t) for st, t in zip(s0_states, tmp)])
      elif s0_non_empty:
        Tensor.realize(*[d.assign(st) for d, st in zip(sp_states, s0_states)])
      elif sp_non_empty:
        Tensor.realize(*[d.assign(st) for d, st in zip(s0_states, sp_states)])
      _sync_devices(s0_states)
    if s0_mtp_states and len(s0_mtp_states) == len(sp_mtp_states):
      if s0_non_empty and sp_non_empty:
        tmp_m = [t.clone().realize() for t in sp_mtp_states]
        Tensor.realize(*[d.assign(st) for d, st in zip(sp_mtp_states, s0_mtp_states)])
        Tensor.realize(*[st.assign(t) for st, t in zip(s0_mtp_states, tmp_m)])
      elif s0_non_empty:
        Tensor.realize(*[d.assign(st) for d, st in zip(sp_mtp_states, s0_mtp_states)])
      elif sp_non_empty:
        Tensor.realize(*[d.assign(st) for d, st in zip(s0_mtp_states, sp_mtp_states)])
    sr0._cached_tokens, srp._cached_tokens = srp._cached_tokens, sr0._cached_tokens
    sr0._cached_media, srp._cached_media = srp._cached_media, sr0._cached_media
    sr0._checkpoints, srp._checkpoints = srp._checkpoints, sr0._checkpoints
    sr0._ring_hwm, srp._ring_hwm = srp._ring_hwm, sr0._ring_hwm
    self._slot_last_used[0], self._slot_last_used[peer] = self._slot_last_used[peer], self._slot_last_used[0]
    sr0._mtp_rec_slot = 0
    srp._mtp_rec_slot = 0
    if len(s0_mtp_states) == len(sp_mtp_states):
      self._slot_mtp_valid[0], self._slot_mtp_valid[peer] = self._slot_mtp_valid[peer], self._slot_mtp_valid[0]
      self._slot_mtp_pos[0], self._slot_mtp_pos[peer] = self._slot_mtp_pos[peer], self._slot_mtp_pos[0]
    else:
      self._slot_mtp_valid[0] = False
      self._slot_mtp_valid[peer] = False
      self._slot_mtp_pos[0] = 0
      self._slot_mtp_pos[peer] = 0
    self.media_slot_swaps += 1
    return True

  def _find_parked_media_slot_for_slot0(self, req_ids:list[int], media_spans:tuple[MediaSpan, ...]) -> tuple[int, int]:
    """Finds the longest VRAM prefix match across idle peer slots holding parked multimodal sessions."""
    pm = self.runner.page_manager
    if pm is None or self.n_slots <= 1 or not media_spans: return -1, 0
    best_slot, best_n = -1, 0
    for s in sorted(self.free_slots):
      if s == 0: continue
      sr_p = self.runner.slot_runners[s]
      if not sr_p._cached_media or not sr_p._cached_tokens: continue
      n_p = sr_p.get_start_pos(req_ids, media_spans=media_spans)
      if n_p > best_n: best_slot, best_n = s, n_p
    return best_slot, best_n

  def _park_slot0_in_idle_slot(self, req_pages:int, res_active:int, watermark:int, *, exclude_slot:int=-1) -> int:
    """Zero-copy parks slot 0's warm KV pages in an idle peer slot when VRAM can hold both it and the incoming turn.
    Returns the peer slot index (>=1) if parked, or -1 if parking was not possible."""
    pm = self.runner.page_manager
    sr0 = self.runner.slot_runners[0]
    if pm is None or not sr0._cached_tokens or not pm.get_block_table(0): return -1
    candidates = [s for s in self.free_slots if s != 0 and s != exclude_slot]
    if not candidates: return -1
    sim_rc: dict[int, int] = {}
    reclaim_other = 0
    for s in candidates:
      for pg in pm.get_block_table(s):
        rc = sim_rc.get(pg, pm.refcount[pg]) - 1
        sim_rc[pg] = rc
        if rc == 0: reclaim_other += 1
    if pm.num_free_pages + reclaim_other < req_pages + res_active + watermark: return -1
    def _park_rank(s:int) -> tuple[int, int, int, int, int]:
      sr_p = self.runner.slot_runners[s]
      is_empty = 0 if (not sr_p._cached_tokens and len(pm.get_block_table(s)) == 0) else 1
      in_ram = 0 if (is_empty == 1 and self.ram_cache.enabled and sr_p._cached_tokens
                     and self.ram_cache.contains(sr_p._cached_tokens, sr_p._cached_media)) else 1
      has_media = 1 if sr_p._cached_media else 0
      has_mtp = 1 if sr_p.mtp is not None else 0
      return (is_empty, in_ram, has_media, has_mtp, self._slot_last_used[s])
    dst = min(candidates, key=_park_rank)
    sr_d = self.runner.slot_runners[dst]
    if sr_d._cached_tokens or pm.get_block_table(dst):
      dst_in_ram = bool(self.ram_cache.enabled and sr_d._cached_tokens
                        and self.ram_cache.contains(sr_d._cached_tokens, sr_d._cached_media))
      if not dst_in_ram and not sr0._cached_media: return -1
      if sr_d._cached_tokens: self._offload_slot_to_ram(dst)
      if pm.get_block_table(dst): pm.free_slot(dst)
      sr_d._cached_tokens, sr_d._cached_media, sr_d._ring_hwm = [], (), 0
      sr_d._checkpoints.clear()
      self._slot_mtp_valid[dst] = (sr_d.mtp is not None)
      self._slot_mtp_pos[dst] = 0
    return dst if self._swap_idle_slot_with_slot0(dst) else -1

  def prepare_slot0_for_media(self, req_ids:list[int], media_spans:tuple[MediaSpan, ...]=()) -> tuple[int, str]:
    """Prepares slot 0 for a multimodal request: checks slot 0 VRAM, parked multimodal peer slots (zero-copy VRAM swap),
    peer slots (zero-copy COW fork for text prefix before the first image), and RamPrefixCache."""
    sr0 = self.runner.slot_runners[0]
    sr0._flush_mtp_rollback()
    pm = self.runner.page_manager
    vram_n = sr0.get_start_pos(req_ids, media_spans=media_spans)
    limit = max(0, len(req_ids) - 1)
    first_img_off = min((off for off, *_ in media_spans), default=len(req_ids))
    peer_lim = min(limit, first_img_off)
    park_slot, park_n = self._find_parked_media_slot_for_slot0(req_ids, media_spans)
    cow_slot, cow_n, cow_snap = self._find_peer_cow_match_for_slot0(req_ids, peer_lim)
    ram_entry, ram_n = (self.ram_cache.find_longest_match(req_ids, media_spans, max_len=limit, recurrent=sr0.recurrent)
                        if self.ram_cache.enabled and limit > 0 else (None, 0))
    req_pages = pm.logical_pages_for_tokens(len(req_ids) + self.decode_page_lookahead) if pm is not None else 0
    res_active = self._reserved_active_pages(exclude_slot=0) if pm is not None else 0
    watermark = (max(1, len(self.active)) if self.active else 0) if pm is not None else 0
    if park_slot >= 0 and park_n > vram_n and park_n >= cow_n and park_n >= ram_n and self._swap_idle_slot_with_slot0(park_slot):
      vram_n = park_n
    elif cow_slot >= 0 and cow_n > vram_n and cow_n >= ram_n and pm is not None:
      sr_src = self.runner.slot_runners[cow_slot]
      if sr0.recurrent and cow_snap is None:
        sr_src._flush_mtp_rollback()
        cow_snap = _snapshot_states(sr_src._get_recurrent_states())
      base_dst = self._slot_rec_states(sr0)
      mtp_dst = self._slot_mtp_rec_states(sr0)
      n_base = len(base_dst)
      mtp_ok = (sr0.mtp is not None and self._slot_mtp_valid[cow_slot] and self._slot_mtp_pos[cow_slot] >= cow_n
                and (not sr0.recurrent or (cow_snap is not None and len(cow_snap) >= n_base + len(mtp_dst))))
      src_tbl = list(pm.get_block_table(cow_slot))
      share_pages = pm.logical_pages_for_tokens(cow_n)
      tail_toks = cow_n % pm.page_size
      needed_extra = max(0, req_pages - share_pages) + (1 if tail_toks > 0 else 0)
      if sr0._cached_tokens and self._park_slot0_in_idle_slot(needed_extra, res_active, watermark, exclude_slot=cow_slot) < 0:
        self._offload_slot_to_ram(0)
      if len(pm.get_block_table(0)) > 0: pm.free_slot(0)
      sr0._cached_tokens, sr0._cached_media, sr0._ring_hwm = [], (), 0
      sr0._checkpoints.clear()
      # Share peer prefix pages first (0 free pages) so they remain pinned even if eviction reclaims cow_slot.
      if share_pages > 0: pm.share_prefix_pages(0, src_tbl[:share_pages])
      if needed_extra > 0: self._evict_idle_pages(0, needed_extra + res_active, watermark=watermark)
      self._slot_mtp_valid[0] = mtp_ok
      self._slot_mtp_pos[0] = cow_n if mtp_ok else 0
      if tail_toks > 0: self._ensure_private_tail_page(0, cow_n)
      if sr0.recurrent and cow_snap is not None:
        _restore_states(base_dst, cow_snap[:n_base])
        if mtp_ok and mtp_dst and len(cow_snap) >= n_base + len(mtp_dst):
          _restore_states(mtp_dst, cow_snap[n_base:n_base + len(mtp_dst)])
      if (inv := getattr(sr0._sync_slot_bt_fn, "invalidate", None)) is not None: inv()
      sr0._cached_tokens = list(req_ids[:cow_n])
      sr0._cached_media = ()
      sr0._ring_hwm = cow_n
      if sr0.recurrent: sr0._save_checkpoint(sr0._cached_tokens, ())
      if self.ram_cache.enabled and len(req_ids) >= cow_n:
        self.ram_cache.mark_reused(req_ids[:cow_n], ())
      self.cow_forks += 1
      self._touch_slot(0)
      return cow_n, "COW"
    elif ram_entry is not None and ram_n > vram_n:
      if sr0._cached_tokens and self._park_slot0_in_idle_slot(req_pages, res_active, watermark) < 0:
        self._offload_slot_to_ram(0)
      if pm is not None:
        if len(pm.get_block_table(0)) > 0: pm.free_slot(0)
        self._evict_idle_pages(0, req_pages + res_active, watermark=watermark)
        pm.allocate_for_range(0, 0, max(ram_n, 1))
        dst_pages = list(pm.get_block_table(0))
      else:
        dst_pages = []
      sr0._cached_tokens, sr0._cached_media, sr0._ring_hwm = [], (), 0
      sr0._checkpoints.clear()
      mtp_restored = self._restore_slot_from_ram(0, ram_entry, ram_n, dst_pages)
      self._slot_mtp_valid[0] = mtp_restored
      self._slot_mtp_pos[0] = ram_n if mtp_restored else 0
      self.ram_cache.touch_entry(ram_entry)
      self.ram_cache.record_hit(ram_entry)
      sr0._cached_tokens = list(req_ids[:ram_n])
      sr0._cached_media = _media_in_prefix(media_spans, ram_n)
      sr0._ring_hwm = ram_n
      if sr0.recurrent: sr0._save_checkpoint(sr0._cached_tokens, sr0._cached_media)
      self._touch_slot(0)
      return ram_n, "RAM"
    if vram_n == 0 and sr0._cached_tokens:
      if self._park_slot0_in_idle_slot(req_pages, res_active, watermark) < 0:
        self._offload_slot_to_ram(0)
      if pm is not None and len(pm.get_block_table(0)) > 0: pm.free_slot(0)
      sr0._cached_tokens, sr0._cached_media, sr0._ring_hwm = [], (), 0
      sr0._checkpoints.clear()
      self._slot_mtp_valid[0] = (sr0.mtp is not None)
      self._slot_mtp_pos[0] = 0
    elif (0 < vram_n < len(sr0._cached_tokens) and vram_n * 2 < len(sr0._cached_tokens)
          and len(sr0._cached_tokens) - vram_n >= 1024):
      # Incoming media request only shares a short prefix (e.g. system prompt) with a much longer cached session on slot 0.
      # Preserve slot 0's full session via zero-copy VRAM park + COW-fork of the shared prefix (or RAM offload if tight)!
      div_snap: list[list[memoryview]]|None = None
      if sr0.recurrent: _, div_snap = sr0._find_recurrent_match(req_ids, media_spans)
      share_pages = pm.logical_pages_for_tokens(vram_n) if pm is not None else 0
      tail_toks = (vram_n % pm.page_size) if pm is not None else 0
      needed_extra = max(0, req_pages - share_pages) + (1 if tail_toks > 0 else 0)
      parked_dst = (self._park_slot0_in_idle_slot(needed_extra, res_active, watermark)
                    if (pm is not None and (not sr0.recurrent or div_snap is not None)) else -1)
      if parked_dst >= 0 and pm is not None:
        src_tbl = list(pm.get_block_table(parked_dst))
        if share_pages > 0: pm.share_prefix_pages(0, src_tbl[:share_pages])
        if needed_extra > 0: self._evict_idle_pages(0, needed_extra + res_active, watermark=watermark)
        if tail_toks > 0: self._ensure_private_tail_page(0, vram_n)
        base_dst = self._slot_rec_states(sr0)
        mtp_dst = self._slot_mtp_rec_states(sr0)
        n_base = len(base_dst)
        mtp_ok = (sr0.mtp is not None and self._slot_mtp_valid[parked_dst]
                  and (not sr0.recurrent or (div_snap is not None and len(div_snap) >= n_base + len(mtp_dst))))
        if sr0.recurrent and div_snap is not None:
          _restore_states(base_dst, div_snap[:n_base])
          if mtp_ok and mtp_dst and len(div_snap) >= n_base + len(mtp_dst):
            _restore_states(mtp_dst, div_snap[n_base:n_base + len(mtp_dst)])
        if (inv := getattr(sr0._sync_slot_bt_fn, "invalidate", None)) is not None: inv()
        sr0._cached_tokens = list(req_ids[:vram_n])
        sr0._cached_media = _media_in_prefix(media_spans, vram_n)
        sr0._ring_hwm = vram_n
        sr0._checkpoints = ([(list(sr0._cached_tokens), sr0._cached_media, div_snap)]
                            if (sr0.recurrent and div_snap is not None and sr0._max_checkpoints > 0) else [])
        self._slot_mtp_valid[0] = mtp_ok
        self._slot_mtp_pos[0] = vram_n if mtp_ok else 0
      else:
        self._offload_slot_to_ram(0)
    if pm is not None:
      if 0 < vram_n < len(sr0._cached_tokens):
        pm.truncate_slot(0, vram_n)
        if (inv := getattr(sr0._sync_slot_bt_fn, "invalidate", None)) is not None: inv()
      cur0 = pm.get_block_table(0)
      cow_extra = 1 if (vram_n > 0 and vram_n % pm.page_size != 0 and (vram_n // pm.page_size) < len(cur0) and pm.refcount[cur0[vram_n // pm.page_size]] > 1) else 0
      extra = max(0, req_pages - len(cur0)) + cow_extra
      if extra > 0: self._evict_idle_pages(0, extra + res_active, watermark=watermark)
      if vram_n > 0: self._ensure_private_tail_page(0, vram_n)
    if vram_n > 0 and self.ram_cache.enabled and len(req_ids) >= vram_n:
      self.ram_cache.mark_reused(req_ids[:vram_n], _media_in_prefix(media_spans, vram_n))
    self._touch_slot(0)
    return vram_n, ("VRAM" if vram_n > 0 else "miss")

  def prefill_slot0_text_prefix(self, req_ids:list[int], start_pos:int, prefix_end:int, *, temperature:float=0.0) -> None:
    """Prefills a pure-text prefix (e.g. system prompt strictly before the first image) on slot 0 using fast
    overlapped text prefill, checkpoints it on slot 0, and pins it in RamPrefixCache for all future text & image sessions."""
    if prefix_end <= start_pos: return
    sr0 = self.runner.slot_runners[0]
    if sr0._mrope_dirty:
      if sr0._set_mrope_fn is not None: sr0._set_mrope_fn(None, prefix_end)
      sr0._mrope_dirty = False
    sr0.prefill_range(req_ids, start_pos, prefix_end, temperature=temperature)
    sr0._cached_tokens = list(req_ids[:prefix_end])
    sr0._cached_media = ()
    if sr0.recurrent: sr0._save_checkpoint(sr0._cached_tokens, ())
    if self.ram_cache.enabled and not self.ram_cache.contains(req_ids[:prefix_end]):
      self._snapshot_slot_to_ram(0, req_ids[:prefix_end], (), pinned=True, reuse_checkpoint=False)

  def release(self, req:SchedulerRequest, *, keep:bool) -> None:
    lease: _SlotLease = req.state
    slot = lease.slot
    sr = self.runner.slot_runners[slot]
    if keep and req.n > 0:
      committed_len = req.n
      if lease.mtp_steps > 0 and lease.mtp_ready and sr.mtp is not None:
        pm = self.runner.page_manager
        sync_need = lease.mtp_last_pos + max(lease.mtp_prev_acc, lease.mtp_last_depth) + 2
        if pm is not None:
          miss = max(0, pm.logical_pages_for_tokens(sync_need) - len(pm.get_block_table(slot)))
          if miss > pm.num_free_pages: self._evict_idle_pages(-1, miss, watermark=0)
        can_sync = (pm is None or pm.logical_pages_for_tokens(sync_need) <= len(pm.get_block_table(slot)) + pm.num_free_pages)
        if can_sync:
          emitted_from_step = max(0, len(req.history) - (lease.mtp_last_pos + 1))
          keep_acc = sr.sync_mtp_on_exit(lease.mtp_last_pos, lease.mtp_last_depth, lease.mtp_prev_acc,
                                         lease.mtp_prev_toks, emitted_from_step, temperature=req.temperature)
          committed_len = min(len(req.history), lease.mtp_last_pos + keep_acc + 1)
        else:
          sr._flush_mtp_rollback()
          self._slot_mtp_valid[slot] = False
      committed = list(req.history[:committed_len])
      sr._cached_tokens = committed
      sr._cached_media = ()
      if sr.recurrent: sr._save_checkpoint(committed)
      self._touch_slot(slot)
    elif not keep:
      if self.runner.page_manager is not None:
        self.runner.page_manager.free_slot(slot)
        if (inv := getattr(sr._sync_slot_bt_fn, "invalidate", None)) is not None: inv()
        sr._checkpoints.clear()
        sr._ring_hwm = 0
      else:
        sr._checkpoints = sr._checkpoints[:lease.base_checkpoints]
        if not sr._checkpoints: sr._ring_hwm = 0
      sr._cached_tokens = []
      sr._cached_media = ()
      sr._mtp_rec_slot = 0
      self._slot_mtp_valid[slot] = (sr.mtp is not None)
      self._slot_mtp_pos[slot] = 0
    self.active.pop(slot, None)
    if slot not in self.free_slots: self.free_slots.append(slot)
    req.state = None
