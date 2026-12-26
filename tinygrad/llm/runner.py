from __future__ import annotations
import sys
import array, itertools, math, random
from typing import Callable
import numpy as np
from tinygrad import Device, Tensor, UOp, dtypes
from tinygrad.device import Buffer, BufferSpec
from tinygrad.engine.jit import TinyJit, _TinyJit
from tinygrad.helpers import Context, ContextVar, getenv
from tinygrad.nn.state import get_state_dict

PIPE_OVERLAP = ContextVar("PIPE_OVERLAP", 1)

def sample_logits(logits:np.ndarray, temperature:float=0.0, top_k:int=0, top_p:float=1.0, min_p:float=0.0,
                  rng:np.random.Generator|None=None) -> int:
  if isinstance(logits, np.ndarray) and logits.dtype == np.uint32 and logits.ndim == 2 and logits.shape[0] == 2:
    vals = logits[0].view(np.float32)
    idxs = logits[1].view(np.int32)
    valid = np.isfinite(vals) & (vals > -1e37)
    if not np.any(valid): return int(idxs[int(np.argmax(vals))])
    vals, idxs = vals[valid], idxs[valid]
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

def _snapshot_states(states:list[Tensor]) -> list[list[memoryview]]:
  return [[b.ensure_allocated().as_memoryview() for b in _tensor_buffers(t)] for t in states]

def _restore_states(states:list[Tensor], snap:list[list[memoryview]]) -> None:
  for t, bufs_mv in zip(states, snap):
    for b, mv in zip(_tensor_buffers(t), bufs_mv):
      b.ensure_allocated()
      if (host := b._host_mv()) is not None:
        b.allocator.dev.synchronize()
        host[:] = mv
      else:
        b.copy_from(Buffer("NPY", b.nbytes, opaque=mv))

class LLMRunner:
  def __init__(self, jits:dict[int, _TinyJit], weights:dict[str, Tensor], max_context:int, sw:int=0, ring:int=0, recurrent:bool=False,
               caches:list[Tensor]|None=None, ple_writes:list[Callable]|None=None, spec_jit:_TinyJit|None=None, n_draft:int=0, vocab_size:int=0,
               recurrent_states:list[Tensor]|None=None, max_checkpoints:int|None=None,
               pipe_stages:int=1, pipe_out_dev:str|None=None, pipe_stage_fxns:list[Callable]|None=None):
    assert 1 in jits, "jits must include decode bucket 1"
    self.jits, self.weights, self.max_context = jits, weights, max_context
    self.sw, self.ring, self.recurrent = sw, ring, recurrent
    self._cache_tensors = list(caches or [])
    self._caches = [t.uop for t in self._cache_tensors]
    self._recurrent_states = list(recurrent_states) if recurrent_states is not None else None
    self._max_checkpoints = getenv("MAX_CHECKPOINTS", 4) if max_checkpoints is None else max_checkpoints
    self._checkpoints: list[tuple[list[int], list[list[memoryview]]]] = []
    self._tok1_buf: Tensor|None = None
    self._pipe_stage_fxns = list(pipe_stage_fxns) if pipe_stage_fxns is not None and len(pipe_stage_fxns) >= 2 else None
    self._pipe_stages = len(self._pipe_stage_fxns) if self._pipe_stage_fxns is not None else pipe_stages
    self._pipe_out_dev = pipe_out_dev
    self._pipe_jits: dict[int, list[_TinyJit]] = {}
    self._pipe_stage_jits: dict[int, list[list[_TinyJit]]] = {}
    self._pipe_inp_bufs: dict[int, list[Buffer]] = {}
    self.ple_writes, self.spec_jit, self.n_draft, self.vocab_size = ple_writes or [], spec_jit, n_draft, vocab_size
    self._buckets = sorted(cs for cs in jits if cs > 1)
    self._cached_tokens: list[int] = []
    self._ring_hwm = 0

  @property
  def caches(self) -> list[UOp]:
    return self._caches + [t.uop for name, t in get_state_dict(self).items() if "cache_" in name or "_state" in name]

  def _get_recurrent_states(self) -> list[Tensor]:
    if self._recurrent_states is not None: return self._recurrent_states
    if not self.recurrent: return []
    # Recurrent state buffers (GDN conv/rec states, PLE conv states) are float32 3D/4D with batch=1; KV/indexer caches are f16 and PLE rows are u8.
    states = [t for t in self._cache_tensors if t.dtype == dtypes.float32 and t.ndim in (3, 4) and t.shape[0] == 1]
    if not states: states = [t for name, t in get_state_dict(self).items() if "_state" in name]
    return states

  def _save_checkpoint(self, tokens_snapshot:list[int]) -> None:
    if not self.recurrent or self._max_checkpoints <= 0 or not tokens_snapshot: return
    states = self._get_recurrent_states()
    if not states: return
    if self._checkpoints and self._checkpoints[-1][0] == tokens_snapshot: return
    self._checkpoints.append((list(tokens_snapshot), _snapshot_states(states)))
    while len(self._checkpoints) > self._max_checkpoints: self._checkpoints.pop(0)

  def _find_recurrent_match(self, tokens:list[int]) -> tuple[int, list[list[memoryview]]|None]:
    best_len, best_snap = 0, None
    if self._cached_tokens and len(self._cached_tokens) < len(tokens) and tokens[:len(self._cached_tokens)] == self._cached_tokens:
      best_len = len(self._cached_tokens)
    hwm = max(self._ring_hwm, len(self._cached_tokens))
    for cp_toks, cp_snap in self._checkpoints:
      clen = len(cp_toks)
      if best_len < clen < len(tokens) and tokens[:clen] == cp_toks:
        if not self.ring or hwm <= self.ring or hwm - clen <= self.ring - self.sw + 1:
          best_len, best_snap = clen, cp_snap
    return best_len, best_snap

  def __call__(self, tokens:Tensor, start_pos:tuple[int|UOp, ...], temperature:Tensor) -> Tensor:
    return self.jits[tokens.max_shape[1]](tokens.contiguous(), temperature, *start_pos)

  def _pipe_overlap_cs(self, chunk_size:int, remaining:int|None=None) -> int|None:
    if not PIPE_OVERLAP.value or self._pipe_stages < 2 or not self._caches: return None
    rem = self.max_context - 1 if remaining is None else min(remaining, self.max_context - 1)
    for cs in (512, 256):
      if cs <= chunk_size and cs in self._buckets and rem >= 2 * cs and (
        self._pipe_stage_fxns is not None or self.jits[cs].fxn is not None): return cs
    return None

  def _get_pipe_jits(self, cs:int) -> list[_TinyJit]:
    if cs not in self._pipe_jits:
      n_slots = min(self._pipe_stages, 3)
      fxn = self.jits[cs].fxn
      assert fxn is not None
      self._pipe_jits[cs] = [self.jits[cs], *(TinyJit(fxn) for _ in range(n_slots - 1))]
    return self._pipe_jits[cs]

  def _get_pipe_stage_jits(self, cs:int) -> list[list[_TinyJit]]:
    if cs not in self._pipe_stage_jits:
      assert self._pipe_stage_fxns is not None
      n_slots = min(self._pipe_stages, 3)
      self._pipe_stage_jits[cs] = [[TinyJit(fn) for fn in self._pipe_stage_fxns] for _ in range(n_slots)]
    return self._pipe_stage_jits[cs]

  def _get_pipe_inp_bufs(self, cs:int, count:int) -> list[Buffer]:
    bufs = self._pipe_inp_bufs.setdefault(cs, [])
    while len(bufs) < count:
      bufs.append(Buffer(Device.DEFAULT, cs * 4, options=BufferSpec(host=True, uncached=True, cpu_access=True)).allocate())
    return bufs

  def warmup(self, prefill:int=1):
    max_cs = self._buckets[-1] if self._buckets else 1
    pipe_cs = self._pipe_overlap_cs(max_cs, prefill if prefill > 1 else None)
    with Context(PIPE_OVERLAP=0):
      for cs in (1, *self._buckets):
        if pipe_cs is not None and cs > pipe_cs and prefill >= 2 * pipe_cs: continue
        for i in range(2):
          next(self.generate([i] * min(cs, self.max_context - 1), chunk_size=cs, checkpoint=False))
          self._cached_tokens.clear()
          self._checkpoints.clear()
        if prefill != 1 and cs >= prefill: break
    if pipe_cs is not None:
      warm_cs = [cs for cs in (512, 256) if self._pipe_overlap_cs(cs, self.max_context - 1) == cs] if prefill == 1 else [pipe_cs]
      for pcs in warm_cs:
        n_tok = min(min(self._pipe_stages, 3) * pcs, self.max_context - 1)
        if n_tok >= 2 * pcs:
          for i in range(3):
            next(self.generate([i] * n_tok, chunk_size=pcs, checkpoint=False))
            self._cached_tokens.clear()
            self._checkpoints.clear()

  def get_start_pos(self, tokens:list[int]) -> int:
    if self.recurrent: return self._find_recurrent_match(tokens)[0]
    prefix_len = sum(1 for _ in itertools.takewhile(lambda ab: ab[0] == ab[1], zip(tokens[:-1], self._cached_tokens)))
    hwm = max(self._ring_hwm, len(self._cached_tokens))
    return prefix_len if not self.ring or hwm <= self.ring or hwm - prefix_len <= self.ring - self.sw + 1 else 0

  def generate(self, tokens:list[int], chunk_size:int|None=None, temperature:float=0.0, top_k:int=0, top_p:float=1.0, min_p:float=0.0,
               cancelled:Callable[[], bool]|None=None, checkpoint:bool=True):
    max_cs = self._buckets[-1] if self._buckets else 1
    chunk_size = min(chunk_size, max_cs) if chunk_size is not None else max_cs
    v_start_pos = UOp.variable("start_pos", 0, self.max_context - 1)
    v_toks = {cs: UOp.variable("toks", 1, cs) for cs in self._buckets}
    temp = Tensor([temperature])
    if self.recurrent:
      start_pos, snap = self._find_recurrent_match(tokens)
      if snap is not None: _restore_states(self._get_recurrent_states(), snap)
      # Invalidate any checkpoints past start_pos since KV entries [start_pos:] will be overwritten.
      self._checkpoints = [cp for cp in self._checkpoints if len(cp[0]) <= start_pos and tokens[:len(cp[0])] == cp[0]]
      self._cached_tokens = tokens[:start_pos]
    else:
      start_pos = self.get_start_pos(tokens)
      self._cached_tokens = self._cached_tokens[:start_pos]
    if start_pos == 0: self._ring_hwm = 0
    out, prompt_len, saved_prefill_cp, ple_written_to, pipe_in_flight = None, len(tokens), False, start_pos, False
    temp_pf = Tensor([temperature], device=self._pipe_out_dev).realize() if (
      self._pipe_out_dev is not None and (prompt_len - start_pos > 1 or not self._caches)) else temp
    default_dev = Device.canonicalize(Device.DEFAULT)
    try:
      while len(tokens) < self.max_context:
        if cancelled is not None and cancelled(): return
        if self.spec_jit is not None and 0 < start_pos == len(tokens)-1 < self.max_context - self.n_draft - 1:
          res = self.spec_jit(UOp.variable("draft_anchor", 0, self.vocab_size - 1).bind(tokens[-1]),
                              UOp.variable("draft_pos", 1, self.max_context - self.n_draft - 1).bind(start_pos), temp)
          *outs, n = map(int, res.flatten().data())
          start_pos, out, step = start_pos + n + 1, None, outs[:n+1]
        else:
          pipe_cs = self._pipe_overlap_cs(chunk_size, prompt_len - start_pos) if start_pos < prompt_len else None
          if pipe_cs is not None:
            n_full = (prompt_len - start_pos) // pipe_cs
            if prompt_len > ple_written_to:
              for write in self.ple_writes: write(tokens, start_pos, prompt_len - start_pos, max_cs)
              ple_written_to = prompt_len
            stage_slots = self._get_pipe_stage_jits(pipe_cs) if self._pipe_stage_fxns is not None else None
            slots = None if stage_slots is not None else self._get_pipe_jits(pipe_cs)
            n_slots = len(stage_slots) if stage_slots is not None else len(slots)
            inp_pool = self._get_pipe_inp_bufs(pipe_cs, 2 * n_slots) if Device.DEFAULT == "AMD" else None
            prev_replayed = [False] * n_slots
            pipe_in_flight = True
            for k in range(n_full):
              if cancelled is not None and cancelled(): return
              s = k % n_slots
              if inp_pool is not None:
                if k >= len(inp_pool) and not prev_replayed[s]: Device[Device.DEFAULT].synchronize()
                b = inp_pool[k % len(inp_pool)]
                hmv = b._host_mv()
                assert hmv is not None
                hmv[:] = memoryview(array.array("i", tokens[start_pos:start_pos + pipe_cs])).cast("B")
                inp = Tensor(UOp.from_buffer(b, dtypes.int32).reshape(1, pipe_cs))[:, :v_toks[pipe_cs].bind(pipe_cs)]
              else:
                inp = Tensor([tokens[start_pos:start_pos + pipe_cs]], dtype="int32")[:, :v_toks[pipe_cs].bind(pipe_cs)].contiguous()
              self._ring_hwm = max(self._ring_hwm, start_pos + pipe_cs)
              if self.recurrent: self._cached_tokens = []
              sp_b = v_start_pos.bind(start_pos)
              if stage_slots is not None:
                st_jits = stage_slots[s]
                will_replay = st_jits[0].cnt >= 2
                tok_b = v_toks[pipe_cs].bind(pipe_cs)
                state = st_jits[0](inp, sp_b)
                for sj in st_jits[1:-1]:
                  state = sj(*(state if isinstance(state, tuple) else (state,)), sp_b, tok_b)
                out = st_jits[-1](*(state if isinstance(state, tuple) else (state,)), temp_pf, sp_b, tok_b).realize()
              else:
                assert slots is not None
                slot_jit = slots[s]
                will_replay = slot_jit.cnt >= 2
                out = slot_jit(inp, temp_pf, sp_b).realize()
              prev_replayed[s] = will_replay
              start_pos += pipe_cs
              if self.recurrent: self._cached_tokens = tokens[:start_pos]
          else:
            n_toks = min(chunk_size, len(tokens) - start_pos)
            # without given caches the first call sizes them, so a single prompt token must use the prefill jit too
            prefill = n_toks > 1 or (start_pos < prompt_len and chunk_size > 1 and not self._caches)
            cs = next((c for c in self._buckets if c >= n_toks), max_cs) if prefill else 1
            if start_pos + n_toks > ple_written_to:
              for write in self.ple_writes: write(tokens, start_pos, n_toks, max_cs)
            out_off_dev = out is not None and out.device != default_dev
            if out is None or out.dtype != dtypes.int32 or start_pos < prompt_len or out_off_dev:
              if out is not None and (out.dtype != dtypes.int32 or out_off_dev) and cs == 1 and n_toks == 1 and Device.DEFAULT != "NULL":
                if self._tok1_buf is None:
                  if Device.DEFAULT == "AMD":
                    b = Buffer(Device.DEFAULT, 4, options=BufferSpec(host=True, uncached=True, cpu_access=True)).allocate()
                    b._host_mv().cast("i")[0] = tokens[start_pos]
                    self._tok1_buf = Tensor(UOp.from_buffer(b, dtypes.int32).reshape(1, 1))
                  else:
                    self._tok1_buf = Tensor([[tokens[start_pos]]], dtype="int32").realize()
                elif (hmv := self._tok1_buf.uop.buffer._host_mv()) is not None:
                  hmv.cast("i")[0] = tokens[start_pos]
                else: self._tok1_buf.uop.buffer.copy_from(Buffer("NPY", 4, opaque=memoryview(array.array("i", [tokens[start_pos]])).cast("B")))
                inp = self._tok1_buf
              else:
                inp = Tensor([tokens[start_pos:start_pos+n_toks] + [0] * (cs - n_toks)], dtype="int32")
                if cs > 1: inp = inp[:, :v_toks[cs].bind(n_toks)]
            else: inp = out
            self._ring_hwm = max(self._ring_hwm, start_pos + n_toks)
            if self.recurrent: self._cached_tokens = []
            out = self(inp, (v_start_pos.bind(start_pos),), temp_pf if cs > 1 else temp).realize()
            start_pos += n_toks
            if self.recurrent: self._cached_tokens = tokens[:start_pos]
          if start_pos < len(tokens): continue
          if checkpoint and self.recurrent and not saved_prefill_cp:
            self._save_checkpoint(tokens[:prompt_len])
            saved_prefill_cp = True
          if out.dtype == dtypes.int32 and out.numel() == 1:
            step = [int(out.item())]
          else:
            step = [sample_logits(out.numpy(), temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p)]
          pipe_in_flight = False
        for tok in step:
          tokens.append(tok)
          self._cached_tokens = tokens[:-1]
          yield tok
    finally:
      if pipe_in_flight and Device.DEFAULT == "AMD": Device[self._pipe_out_dev or Device.DEFAULT].synchronize()
      if checkpoint and self.recurrent and self._cached_tokens and sys.meta_path is not None:
        self._save_checkpoint(self._cached_tokens)
