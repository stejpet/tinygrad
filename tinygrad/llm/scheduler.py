from __future__ import annotations
import os, queue
from dataclasses import dataclass
from typing import Any, Callable, Protocol

@dataclass
class StepResult:
  tokens: list[int]
  n: int  # absolute committed position in req.ids + req.generated after this step

@dataclass
class StepPlan:
  step_kind: str = "idle"  # "idle" | "admit" | "prefill" | "decode" | "prefill+decode"
  decode_count: int = 0
  prefill_tokens: int = 0

class Request:
  def __init__(self, ids:list[int], disconnected:Callable[[], bool]=lambda:False, max_tokens:int|None=None,
               temperature:float=0.0, top_k:int=0, top_p:float=1.0, min_p:float=0.0,
               presence_penalty:float=0.0, repetition_penalty:float=1.0, loop_guard:bool|str=False, system_prefix_len:int=0):
    if max_tokens is not None and max_tokens < 0: raise ValueError("max_tokens must be nonnegative")
    self.ids = list(ids)  # the scheduler owns this prompt; callers must not mutate it
    self.disconnected, self.max_tokens, self.temperature = disconnected, max_tokens, temperature
    self.top_k, self.top_p, self.min_p = top_k, top_p, min_p
    self.presence_penalty, self.repetition_penalty = presence_penalty, repetition_penalty
    lg_mode = (loop_guard.strip().lower() if isinstance(loop_guard, str) else ("active" if loop_guard else "off"))
    self.loop_guard_mode: str = lg_mode if lg_mode in ("off", "shadow", "active") else "off"
    self.loop_guard: bool = self.loop_guard_mode != "off"
    self.loop_guard_level: int = 0
    self.loop_guard_triggers: int = 0
    self.loop_guard_max_level: int = 0
    self.loop_guard_pp: float = 0.0
    self.loop_guard_rp: float = 1.0
    self.loop_guard_reason: str = ""
    self.loop_guard_hit_tokens: list[int] = []
    self.loop_guard_shadow_zone: int = 0
    self.think_start_id: int|None = None
    self.think_end_id: int|None = None
    self.start_in_think: bool = True
    self._loop_guard_state: Any = None
    self.system_prefix_len = max(0, int(system_prefix_len))
    self.generated: list[int] = []
    self.n = 0
    self.state: Any = None  # opaque adapter-owned execution/cache state
    self.finish_reason = "stop"
    self.error: Exception|None = None
    self.out: queue.Queue[int|None] = queue.Queue()
    self.done = False
    self._owned = False  # set immediately after every successful attach; never inferred from opaque state

  @property
  def history(self) -> list[int]: return self.ids + self.generated
  def token_at(self, pos:int) -> int:
    n_ids = len(self.ids)
    return self.ids[pos] if pos < n_ids else self.generated[pos - n_ids]
  @property
  def prefill_target(self) -> int:
    # On resume, replay everything except the last emitted token; decode consumes that token next.
    return len(self.ids) if not self.generated else len(self.ids) + len(self.generated) - 1

class ModelAdapter(Protocol):
  max_context: int
  def attach(self, req:Request) -> bool: ...  # False leaves req untouched; True transfers one active lease to req
  def prefill(self, req:Request, end:int, *, replay:bool=False) -> StepResult: ...  # returns n == end
  def decode(self, reqs:list[Request]) -> list[StepResult]: ...  # same order; n advances by len(tokens), which is nonempty
  def release(self, req:Request, *, keep:bool) -> None: ...  # exactly once per attach; finalizes to emitted tokens

class Scheduler:
  def __init__(self, adapter:ModelAdapter, prefill_chunk:int=512, is_end:Callable[[int], bool]|None=None,
               prefill_zero:bool=False, decode_burst:int|None=None, decode_prefill_chunk:int|None=None,
               external_waiting:Callable[[], bool]|None=None,
               on_prefill_start:Callable[[Request], None]|None=None,
               on_prefill_progress:Callable[[Request, int], None]|None=None,
               adaptive_pacing:bool=False):
    if prefill_chunk <= 0: raise ValueError("prefill_chunk must be positive")
    if decode_burst is None: decode_burst = int(os.environ.get("SCHED_DECODE_BURST", "6"))
    if decode_burst < 0: raise ValueError("decode_burst must be nonnegative")
    if decode_prefill_chunk is None: decode_prefill_chunk = int(os.environ.get("SCHED_DECODE_PREFILL_CHUNK", "256"))
    if decode_prefill_chunk < 0: raise ValueError("decode_prefill_chunk must be nonnegative")
    self.adapter, self.prefill_chunk, self.is_end, self.prefill_zero = adapter, prefill_chunk, is_end or (lambda _: False), prefill_zero
    self.decode_burst = decode_burst
    self.decode_prefill_chunk = min(decode_prefill_chunk, prefill_chunk) if decode_prefill_chunk > 0 else 0
    self.adaptive_pacing = bool(adaptive_pacing)
    self._decode_burst_count = decode_burst
    self.last_plan = StepPlan()
    self.waiting: queue.Queue[Request] = queue.Queue()
    self._external_waiting = external_waiting
    self._on_prefill_start = on_prefill_start
    self._on_prefill_progress = on_prefill_progress
    self.pending: list[Request] = []
    self.filling: list[Request] = []
    self.decoding: list[Request] = []

  def _dynamic_pacing(self, n_dec:int, best_rem:int) -> tuple[int, int]:
    """Load-aware (prefill_slice, decode_burst) when active users are streaming alongside a prefill."""
    base_chunk = min(self.prefill_chunk, self.decode_prefill_chunk) if self.decode_prefill_chunk > 0 else self.prefill_chunk
    if not self.adaptive_pacing or n_dec <= 0 or self.decode_prefill_chunk <= 0:
      return base_chunk, self.decode_burst
    if self.prefill_chunk >= 1024:
      if n_dec >= 3: return min(self.prefill_chunk, 512), 12
      if n_dec == 2: return min(self.prefill_chunk, 768 if best_rem > 16384 else 512), 12
      return min(self.prefill_chunk, 768 if best_rem > 16384 else 512), (12 if best_rem > 16384 else 10)
    if n_dec >= 3: return min(self.prefill_chunk, 256), 10
    if n_dec == 2: return min(self.prefill_chunk, 512 if best_rem > 8192 else 256), 10
    return min(self.prefill_chunk, 512), 10

  @property
  def idle(self) -> bool:
    return self.waiting.empty() and not (self.pending or self.filling or self.decoding)

  def submit(self, req:Request) -> None:
    if req.done: return
    if not req.ids:
      self._finish(req, keep=False, error=ValueError("prompt must contain at least one token"))
    elif req.max_tokens is not None and len(req.generated) >= req.max_tokens and not (self.prefill_zero and req.max_tokens == 0):
      self._finish(req, keep=False, reason="length")
    elif len(req.ids) + len(req.generated) >= self.adapter.max_context:
      self._finish(req, keep=False, reason="length")
    else:
      self.waiting.put(req)

  def _finish(self, req:Request, *, keep:bool, reason:str|None=None, error:Exception|None=None) -> None:
    if req.done: return
    req.done = True
    if reason is not None: req.finish_reason = reason
    if error is not None: req.error = error
    if req._owned:
      req._owned = False
      try: self.adapter.release(req, keep=keep)
      except Exception as e:
        if req.error is None: req.error = e
    req.out.put(None)

  def _cancel_disconnected(self) -> bool:
    cancelled = False
    for req in [*self.pending, *self.filling, *self.decoding]:
      if not req.done and req.disconnected():
        self._finish(req, keep=False)
        cancelled = True
    return cancelled

  def _admit(self) -> bool:
    admitted = False
    while self.pending:
      req = self.pending[0]
      if req.done:
        self.pending.pop(0)
        continue
      try: attached = self.adapter.attach(req)
      except Exception as e:
        self.pending.pop(0)
        self._finish(req, keep=False, error=e)
        admitted = True
        continue
      if not attached: break
      self.pending.pop(0)
      req._owned = True
      target = req.prefill_target
      if req.state is None or not 0 <= req.n <= target or (not req.generated and req.n == target):
        self._finish(req, keep=False, error=RuntimeError("adapter returned an invalid initial cache frontier"))
      else:
        # A fully restored resumed request can go straight to decode; an initial prompt must produce its first token in prefill.
        (self.decoding if req.n == target else self.filling).append(req)
      admitted = True
    return admitted

  def _emit(self, req:Request, tokens:list[int]) -> None:
    for token in tokens:
      if req.done: return
      if req.disconnected():
        self._finish(req, keep=False)
        return
      if self.is_end(token):
        self._finish(req, keep=True)
        return
      req.generated.append(token)
      req.out.put(token)
      if req.max_tokens is not None and len(req.generated) >= req.max_tokens:
        self._finish(req, keep=True, reason="length")
        return
      if len(req.ids) + len(req.generated) >= self.adapter.max_context:
        self._finish(req, keep=True, reason="length")
        return

  def step(self) -> bool:
    while True:
      try: req = self.waiting.get_nowait()
      except queue.Empty: break
      if not req.done: self.pending.append(req)
    changed = self._cancel_disconnected()
    decode_rows = [r for r in self.decoding if not r.done]  # newly admitted/prefilled requests join decode next step
    admitted = self._admit()
    changed |= admitted

    self.filling = [r for r in self.filling if not r.done]
    if self.filling and (promo_fn := getattr(self.adapter, "try_promote_from_ram", None)) is not None:
      for r in self.filling:
        if r.n == 0 or (r.system_prefix_len > 0 and r.n < r.system_prefix_len):
          if promo_fn(r): changed = True
    do_prefill = False
    do_decode = bool(decode_rows)
    eff_chunk = min(self.prefill_chunk, self.decode_prefill_chunk) if (decode_rows and self.decode_prefill_chunk > 0) else self.prefill_chunk
    eff_burst = self.decode_burst
    fill_idx = 0
    pb_fn = getattr(self.adapter, "prefill_boundary", None)
    if self.filling:
      # Priority 0: in-progress uncached system-prompt leader (so siblings promote from RAM).
      # Priority 1: short prompts (<= fair_chunk) shortest-remaining-first (so 64K never starves a quick query).
      # Priority 2: concurrent large prompts (> fair_chunk) round-robin in queue order so peers finish near-together
      #             and enter batched decode (e.g. B=2/B=3 Batched MTP) simultaneously instead of staying 180 deg out of phase!
      fair_chunk = self.decode_prefill_chunk if self.decode_prefill_chunk > 0 else self.prefill_chunk
      def _fill_key(i:int) -> tuple[int, int]:
        r = self.filling[i]
        rem = r.prefill_target - r.n
        leader = (pb_fn is not None and r.n > 0 and pb_fn(r) is not None)
        if leader: return (0, rem)
        if rem <= fair_chunk: return (1, rem)
        return (2, i)
      fill_idx = min(range(len(self.filling)), key=_fill_key)
      best_rem = self.filling[fill_idx].prefill_target - self.filling[fill_idx].n
      if decode_rows:
        eff_chunk, eff_burst = self._dynamic_pacing(len(decode_rows), best_rem)
      elif len(self.filling) > 1 and best_rem > fair_chunk:
        eff_chunk = min(eff_chunk, fair_chunk)
      if not decode_rows:
        do_prefill = True
      elif best_rem <= eff_chunk:
        # Promptly finish single-chunk / final-chunk prefills alongside active decode.
        do_prefill = True
      elif eff_burst == 0:
        do_prefill = True
      elif self._decode_burst_count < eff_burst:
        do_prefill = False
      else:
        # ITL pacing: run one paced prefill chunk, then earn eff_burst decode-only steps before the next.
        do_prefill = True
        self._decode_burst_count = 0

    cap_fn = getattr(self.adapter, "prepare_step_capacity", None)
    def _apply_preemptions(preempted:list[Request], *extra_lists:list[Request]) -> None:
      if not preempted: return
      for v in preempted:
        v._owned = False
        if v in self.filling: self.filling.remove(v)
        if v in self.decoding: self.decoding.remove(v)
        for lst in extra_lists:
          if v in lst: lst.remove(v)
      self.pending = [*reversed(preempted), *self.pending]

    prefill_tokens = 0
    if do_prefill and self.filling:
      req = self.filling.pop(fill_idx)
      target = req.prefill_target
      # When running a solo prefill on a pipeline-overlapped adapter, stream the full prompt in one unbroken
      # multi-GPU pipeline wave (zero mid-prompt pipeline drains!) while yielding at the next microbatch (~220 ms)
      # the instant another request arrives in `waiting` or the client disconnects.
      can_preempt = (not decode_rows and not self.filling and not self.pending
                     and bool(getattr(self.adapter, "supports_preemptible_prefill", False)))
      end = target if can_preempt else min(req.n + eff_chunk, target)
      if pb_fn is not None:
        if (b_end := pb_fn(req)) is not None and req.n < b_end < end:
          end = b_end
      req_preempted = False
      if cap_fn is not None:
        pre_p = cap_fn([req], {req: end}, [*self.decoding, *self.filling, req])
        if pre_p:
          _apply_preemptions(pre_p, decode_rows)
          changed = True
          req_preempted = req in pre_p
      if req_preempted:
        req = None  # type: ignore[assignment]
      if req is not None:
        start_n = req.n
        if self._on_prefill_start is not None: self._on_prefill_start(req)
        prog_cb = (lambda pos, r=req: self._on_prefill_progress(r, pos)) if self._on_prefill_progress is not None else None
        try:
          if can_preempt:
            pf_kw: dict[str, Any] = {"replay": bool(req.generated),
                                     "should_yield": lambda: req.disconnected() or not self.waiting.empty() or (self._external_waiting is not None and self._external_waiting())}
            if prog_cb is not None: pf_kw["on_progress"] = prog_cb
            result = self.adapter.prefill(req, end, **pf_kw)
          elif prog_cb is not None and bool(getattr(self.adapter, "supports_preemptible_prefill", False)):
            result = self.adapter.prefill(req, end, replay=bool(req.generated), on_progress=prog_cb)
          else:
            result = self.adapter.prefill(req, end, replay=bool(req.generated))
        except Exception as e:
          self._finish(req, keep=False, error=e)
        else:
          bad_n = (not (start_n < result.n <= end)) if can_preempt else (result.n != end)
          if bad_n:
            self._finish(req, keep=False, error=RuntimeError(f"prefill advanced to {result.n}, expected {end}"))
          else:
            prefill_tokens = result.n - start_n
            req.n = result.n
            if req.max_tokens == 0:
              if result.n == target: self._finish(req, keep=True, reason="length")
              else: self.filling.append(req)
            else:
              self._emit(req, result.tokens)
              if not req.done:
                if result.n == target: self.decoding.append(req)
                else: self.filling.append(req)
        changed = True

    if prefill_tokens > 0: changed |= self._cancel_disconnected()
    self.decoding = [r for r in self.decoding if not r.done]
    rows = [r for r in decode_rows if not r.done] if do_decode else []
    decode_count = 0
    if rows and cap_fn is not None:
      la = max(4, int(getattr(self.adapter, "decode_page_lookahead", 6)))
      pre_d = cap_fn(rows, {r: r.n + la for r in rows}, [*self.decoding, *self.filling])
      if pre_d:
        _apply_preemptions(pre_d, rows)
        changed = True
    if rows:
      try: results = self.adapter.decode(rows)
      except Exception as e:
        for req in rows: self._finish(req, keep=False, error=e)
      else:
        if len(results) != len(rows):
          for req in rows: self._finish(req, keep=False, error=RuntimeError("adapter returned the wrong decode result count"))
        else:
          decode_count = len(rows)
          if self.decode_burst > 0 and prefill_tokens == 0:
            self._decode_burst_count = min(self._decode_burst_count + 1, self.decode_burst)
          for req, result in zip(rows, results):
            if req.done: continue
            if not result.tokens or result.n != req.n + len(result.tokens):
              self._finish(req, keep=False, error=RuntimeError("decode returned an invalid token/frontier delta"))
              continue
            req.n = result.n
            self._emit(req, result.tokens)
      changed = True

    if prefill_tokens > 0 and decode_count > 0: kind = "prefill+decode"
    elif prefill_tokens > 0: kind = "prefill"
    elif decode_count > 0: kind = "decode"
    elif admitted: kind = "admit"
    else: kind = "idle"
    self.last_plan = StepPlan(step_kind=kind, decode_count=decode_count, prefill_tokens=prefill_tokens)

    self.pending = [r for r in self.pending if not r.done]
    self.filling = [r for r in self.filling if not r.done]
    self.decoding = [r for r in self.decoding if not r.done]
    return changed
