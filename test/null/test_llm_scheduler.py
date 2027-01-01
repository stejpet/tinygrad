from __future__ import annotations
import queue
import random
import threading
import unittest
from collections import OrderedDict
from dataclasses import dataclass

from tinygrad.llm.scheduler import Request, Scheduler, StepResult

def default_token(ids:list[int], generated:list[int]) -> int:
  history = ids + generated
  return 1 + (17 * history[-1] + 31 * len(history) + 7 * sum(history)) % 89

def next_token(ids:list[int], generated:list[int], scripts:dict[tuple[int, ...], list[int]]) -> int:
  script = scripts.get(tuple(ids), [])
  return script[len(generated)] if len(generated) < len(script) else default_token(ids, generated)

def reference(ids:list[int], max_tokens:int|None, max_context:int, is_end,
              scripts:dict[tuple[int, ...], list[int]], initial:list[int]|None=None) -> tuple[list[int], str]:
  generated = list(initial or [])
  if not ids: raise ValueError
  if len(ids) >= max_context or max_tokens == 0: return generated, "length"
  while max_tokens is None or len(generated) < max_tokens:
    token = next_token(ids, generated, scripts)
    if is_end(token): return generated, "stop"
    generated.append(token)
    if len(ids) + len(generated) >= max_context: return generated, "length"
  return generated, "length"

def model_history(req:Request) -> list[int]: return req.ids + req.generated

def prefill_target(req:Request) -> int:
  return len(req.ids) if not req.generated else len(model_history(req)) - 1

@dataclass
class FakeState:
  committed: tuple[int, ...]
  slot: int
  restored: bool = False

class FakeFixedSlotAdapter:
  def __init__(self, slots:int=2, max_context:int=64, cache_entries:int=8, recurrent:bool=False,
               scripts:dict[tuple[int, ...], list[int]]|None=None):
    self.slots, self.max_context, self.cache_entries, self.recurrent = slots, max_context, cache_entries, recurrent
    self.scripts = scripts or {}
    self.active:dict[Request, FakeState] = {}
    self.cache:OrderedDict[tuple[int, ...], tuple[int, ...]] = OrderedDict()
    self.free_slots = list(range(slots))
    self.attach_calls:list[Request] = []
    self.prefill_calls:list[tuple[Request, int, int, bool]] = []
    self.decode_calls:list[tuple[Request, ...]] = []
    self.release_calls:list[tuple[Request, bool, int]] = []
    self.restores:list[tuple[Request, int]] = []
    self.events:list[tuple[str, Request]] = []
    self.attach_errors:dict[Request, Exception] = {}
    self.prefill_errors:dict[Request, Exception] = {}
    self.decode_errors:dict[Request, Exception] = {}
    self.bad_prefill_n:Request|None = None
    self.short_decode_result = False
    self.attach_without_state = False
    self.decode_n_adjust = 0
    self.decode_bundles:dict[Request, list[int]] = {}
    self.bundle_requests:set[Request] = set()
    self.attach_misses = 0
    self.max_active = 0

  def token(self, req:Request) -> int: return next_token(req.ids, req.generated, self.scripts)

  def _restore(self, req:Request) -> tuple[int, tuple[int, ...]|None]:
    history, target = model_history(req), prefill_target(req)
    # A brand-new prompt must execute its last token to obtain its first output.
    limit = target if req.generated else target - 1
    best_n, best_key = 0, None
    for key, snapshot in self.cache.items():
      if self.recurrent:
        n = len(snapshot) if len(snapshot) <= limit and tuple(history[:len(snapshot)]) == snapshot else 0
      else:
        n = 0
        for a, b in zip(snapshot, history):
          if a != b: break
          n += 1
        n = min(n, limit)
      if n > best_n: best_n, best_key = n, key
    if best_key is not None: self.cache.move_to_end(best_key)
    return best_n, best_key

  def attach(self, req:Request) -> bool:
    self.attach_calls.append(req)
    self.events.append(("attach", req))
    if req in self.active: raise AssertionError("request attached twice")
    if req in self.attach_errors: raise self.attach_errors[req]
    if not self.free_slots:
      self.attach_misses += 1
      return False
    n, key = self._restore(req)
    history = model_history(req)
    slot = self.free_slots.pop(0)
    state = FakeState(tuple(history[:n]), slot, restored=n > 0)
    self.active[req] = state
    req.n, req.state = n, None if self.attach_without_state else state
    self.max_active = max(self.max_active, len(self.active))
    if key is not None: self.restores.append((req, n))
    return True

  def prefill(self, req:Request, end:int, *, replay:bool=False) -> StepResult:
    if req not in self.active or req.state is not self.active[req]: raise AssertionError("prefill without ownership")
    start = req.n
    self.prefill_calls.append((req, start, end, replay))
    self.events.append(("prefill", req))
    if req in self.prefill_errors: raise self.prefill_errors[req]
    target = prefill_target(req)
    assert replay == bool(req.generated), "only resumed histories are replayed"
    assert start <= end <= target
    state = self.active[req]
    history = model_history(req)
    assert state.committed == tuple(history[:start])
    state.committed = tuple(history[:end])
    # Replay and incomplete chunks are output-free. Decode owns a resume's last token.
    tokens = [self.token(req)] if end == target and not req.generated else []
    return StepResult(tokens=tokens, n=end - 1 if req is self.bad_prefill_n else end)

  def decode(self, reqs:list[Request]) -> list[StepResult]:
    rows = tuple(reqs)
    self.decode_calls.append(rows)
    for req in rows: self.events.append(("decode", req))
    for req in rows:
      if req in self.decode_errors: raise self.decode_errors[req]
    if self.short_decode_result: return []
    results = []
    for req in rows:
      if req not in self.active or req.state is not self.active[req]: raise AssertionError("decode without ownership")
      state = self.active[req]
      history = model_history(req)
      assert req.n == len(history) - 1, "decode must consume exactly the last emitted token"
      assert state.committed == tuple(history[:req.n])
      bundle = self.decode_bundles.pop(req, None)
      if bundle is not None:
        self.bundle_requests.add(req)
        raw_history = history + bundle
        new_n = req.n + len(bundle) + self.decode_n_adjust
        state.committed = tuple(raw_history[:req.n + len(bundle)])
        results.append(StepResult(tokens=list(bundle), n=new_n))
      else:
        state.committed = tuple(history[:req.n + 1])
        results.append(StepResult(tokens=[self.token(req)], n=req.n + 1 + self.decode_n_adjust))
    return results

  def release(self, req:Request, *, keep:bool) -> None:
    if req not in self.active: raise AssertionError("release without ownership")
    state = self.active[req]
    if keep and req not in self.bundle_requests: assert state.committed == tuple(model_history(req)[:req.n])
    self.release_calls.append((req, keep, req.n))
    self.events.append(("release", req))
    if keep and self.cache_entries and state.committed:
      key = state.committed
      self.cache.pop(key, None)
      self.cache[key] = key
      while len(self.cache) > self.cache_entries: self.cache.popitem(last=False)
    del self.active[req]
    self.free_slots.append(state.slot)
    self.free_slots.sort()
    req.state = None

def collect(req:Request) -> list[int]:
  out, terminated = [], False
  while True:
    try: item = req.out.get_nowait()
    except queue.Empty: break
    if item is None:
      if terminated: raise AssertionError("request emitted None more than once")
      terminated = True
    else:
      if terminated: raise AssertionError("request emitted output after None")
      out.append(item)
  if not terminated: raise AssertionError("request did not emit None")
  return out

def run_until(sched:Scheduler, reqs:list[Request], max_steps:int=2000) -> None:
  for _ in range(max_steps):
    if all(req.done for req in reqs): return
    if not sched.step() and not all(req.done for req in reqs): raise AssertionError("scheduler stalled")
  raise AssertionError("requests did not finish")

def run_until_idle(sched:Scheduler, max_steps:int=100000) -> None:
  for _ in range(max_steps):
    if sched.idle: return
    if not sched.step() and not sched.idle: raise AssertionError("scheduler stalled")
  if not sched.idle: raise AssertionError("scheduler did not become idle")

def releases_for(adapter:FakeFixedSlotAdapter, req:Request) -> list[tuple[Request, bool, int]]:
  return [row for row in adapter.release_calls if row[0] is req]

class SchedulerRequestTest(unittest.TestCase):
  def test_request_copies_prompt_and_initializes_public_state(self):
    ids = [1, 2, 3]
    req = Request(ids)
    ids.append(4)
    self.assertEqual(req.ids, [1, 2, 3])
    self.assertIsNot(req.ids, ids)
    self.assertEqual(req.generated, [])
    self.assertEqual(req.n, 0)
    self.assertIsNone(req.error)
    self.assertEqual(req.finish_reason, "stop")
    self.assertFalse(req.done)
    self.assertFalse(req.disconnected())
    self.assertIsNone(req.max_tokens)
    self.assertEqual(req.temperature, 0.0)

  def test_immediate_limits_terminate_once_without_adapter_ownership(self):
    adapter = FakeFixedSlotAdapter(max_context=4)
    sched = Scheduler(adapter, is_end=lambda t:t == 999)
    for req in [Request([], max_tokens=2), Request([1, 2, 3, 4]), Request([1], max_tokens=0)]:
      sched.submit(req)
      self.assertTrue(req.done)
      self.assertEqual(req.finish_reason, "length" if req.ids else "stop")
      if not req.ids: self.assertIsInstance(req.error, ValueError)
      self.assertEqual(collect(req), [])
    self.assertFalse(sched.step())
    self.assertEqual(adapter.attach_calls, [])
    self.assertEqual(adapter.release_calls, [])

class SchedulerExecutionTest(unittest.TestCase):
  def make(self, **kwargs):
    adapter_kwargs = {k:kwargs.pop(k) for k in list(kwargs) if k in {"slots", "max_context", "cache_entries", "recurrent", "scripts"}}
    adapter = FakeFixedSlotAdapter(**adapter_kwargs)
    return adapter, Scheduler(adapter, prefill_chunk=kwargs.pop("prefill_chunk", 2), is_end=kwargs.pop("is_end", lambda t:t == 999))

  def assert_completed(self, adapter, sched, req, expected, reason):
    sched.submit(req)
    run_until(sched, [req])
    self.assertTrue(req.done)
    self.assertIsNone(req.error)
    self.assertEqual(req.finish_reason, reason)
    self.assertEqual(collect(req), expected)
    self.assertEqual(req.generated, expected)
    self.assertEqual(len(releases_for(adapter, req)), 1)
    self.assertTrue(releases_for(adapter, req)[0][1])

  def test_histories_match_reference_under_interleaved_decode(self):
    scripts = {(1, 2, 3):[10, 11, 999], (4, 5):[20, 999], (7, 8, 9):[30, 31, 32, 999]}
    adapter, sched = self.make(slots=3, scripts=scripts)
    reqs = [Request([1, 2, 3]), Request([4, 5]), Request([7, 8, 9]), Request([11, 12], max_tokens=3)]
    for req in reqs: sched.submit(req)
    run_until(sched, reqs)
    for req in reqs:
      expected, reason = reference(req.ids, req.max_tokens, adapter.max_context, sched.is_end, adapter.scripts)
      self.assertEqual(collect(req), expected)
      self.assertEqual(req.generated, expected)
      self.assertEqual(req.finish_reason, reason)
      self.assertIsNone(req.error)

    # A different admission order and slot count cannot change any request's history.
    adapter2, sched2 = self.make(slots=1, scripts=scripts)
    reqs2 = [Request(req.ids, max_tokens=req.max_tokens) for req in reversed(reqs)]
    for req in reqs2: sched2.submit(req)
    run_until(sched2, reqs2)
    by_prompt = {tuple(req.ids):collect(req) for req in reqs2}
    for req in reqs: self.assertEqual(by_prompt[tuple(req.ids)], req.generated)

  def test_slot_exhaustion_admits_only_after_normal_release(self):
    adapter, sched = self.make(slots=2)
    first, second, third = Request([1], max_tokens=1), Request([2], max_tokens=3), Request([3], max_tokens=2)
    for req in [first, second, third]: sched.submit(req)
    sched.step()
    self.assertEqual(set(adapter.active), {second})  # first released; third cannot admit until the next step
    self.assertEqual(adapter.max_active, 2)
    self.assertIn(third, sched.pending)
    self.assertNotIn(third, adapter.active)
    self.assertTrue(first.done)
    self.assertEqual(releases_for(adapter, first)[0][1], True)
    self.assertGreaterEqual(adapter.attach_misses, 1)

    sched.step()
    self.assertIn(third, adapter.active)
    self.assertNotIn(third, sched.pending)
    run_until(sched, [second, third])
    self.assertEqual(len(adapter.active), 0)
    self.assertLessEqual(adapter.max_active, 2)
    for req in [first, second, third]:
      expected, _ = reference(req.ids, req.max_tokens, adapter.max_context, sched.is_end, adapter.scripts)
      self.assertEqual(collect(req), expected)
      self.assertEqual(len(releases_for(adapter, req)), 1)

  def test_chunked_prefill_positions_and_output_boundaries(self):
    adapter, sched = self.make(slots=1, prefill_chunk=2)
    req = Request([1, 2, 3, 4, 5], max_tokens=2)
    sched.submit(req)
    sched.step()
    self.assertEqual(req.n, 2)
    self.assertEqual(req.generated, [])
    self.assertIn(req, sched.filling)
    sched.step()
    self.assertEqual(req.n, 4)
    self.assertEqual(req.generated, [])
    self.assertIn(req, sched.filling)
    sched.step()
    self.assertEqual(req.n, 5)
    self.assertEqual(len(req.generated), 1, "a request gets only one output-producing phase per step")
    self.assertIn(req, sched.decoding)
    self.assertEqual([(start, end, replay) for _, start, end, replay in adapter.prefill_calls], [(0, 2, False), (2, 4, False), (4, 5, False)])
    run_until(sched, [req])
    expected, _ = reference(req.ids, req.max_tokens, adapter.max_context, sched.is_end, adapter.scripts)
    self.assertEqual(collect(req), expected)
    state = adapter.cache[tuple(req.ids + req.generated[:-1])]
    self.assertEqual(state, tuple(req.ids + req.generated[:-1]))

  def test_kv_prefix_reuse_and_lru_eviction(self):
    adapter, sched = self.make(slots=1, cache_entries=2, prefill_chunk=2)
    def run(ids):
      req = Request(list(ids), max_tokens=1)
      sched.submit(req)
      run_until(sched, [req])
      return req, collect(req)

    a, a_out = run([1, 2, 3, 4])
    b, _ = run([9, 8, 7, 6])

    # Reusing A touches it. KV can discard the final cached prompt position.
    a2, a2_out = run([1, 2, 3, 4])
    self.assertEqual(a2_out, a_out)
    self.assertEqual([(start, end) for r, start, end, _ in adapter.prefill_calls if r is a2], [(3, 4)])
    run([5, 6, 7, 8])  # C evicts B, not the more recently used A.

    a3, _ = run([1, 2, 3, 4])
    b2, _ = run([9, 8, 7, 6])
    self.assertEqual(adapter.restores[-1], (a3, 3))

  def test_recurrent_does_not_truncate_an_offloaded_state(self):
    adapter, sched = self.make(slots=1, cache_entries=2, recurrent=True)
    first = Request([1, 2, 3, 4], max_tokens=1)
    sched.submit(first)
    run_until(sched, [first])
    first_out = collect(first)
    second = Request([1, 2, 3, 4], max_tokens=1)
    sched.submit(second)
    run_until(sched, [second])
    self.assertEqual(collect(second), first_out)
    self.assertEqual([(start, end) for r, start, end, _ in adapter.prefill_calls if r is second], [(0, 2), (2, 4)])

  def test_decode_composition_changes_without_double_stepping_new_requests(self):
    scripts = {(1,):[10, 11, 12, 13, 999], (2,):[20, 999], (3,):[30, 31, 999]}
    adapter, sched = self.make(slots=3, scripts=scripts, prefill_chunk=4)
    long = Request([1])
    sched.submit(long)
    sched.step()
    self.assertEqual(long.generated, [10])
    self.assertNotIn(long, adapter.decode_calls[-1] if adapter.decode_calls else ())

    short = Request([2])
    sched.submit(short)
    sched.step()
    self.assertEqual(short.generated, [20])
    self.assertEqual(adapter.decode_calls[-1], (long,))
    sched.step()
    self.assertEqual(adapter.decode_calls[-1], (long, short))
    self.assertTrue(short.done)

    third = Request([3])
    sched.submit(third)
    sched.step()
    self.assertEqual(adapter.decode_calls[-1], (long,))
    self.assertEqual(third.generated, [30])
    run_until(sched, [long, third])
    self.assertTrue(all(req.done for req in [long, short, third]))
    for req in [long, short, third]:
      expected, _ = reference(req.ids, req.max_tokens, adapter.max_context, sched.is_end, adapter.scripts)
      self.assertEqual(collect(req), expected)
    for rows in adapter.decode_calls:
      self.assertEqual(len(rows), len(set(rows)))

  def test_eos_max_tokens_and_context_all_release_normally(self):
    scripts = {(1,):[999], (2,):[10, 999], (3,):[10, 11, 12]}
    adapter, sched = self.make(slots=1, max_context=5, scripts=scripts)
    cases = [(Request([1]), [], "stop"), (Request([2]), [10], "stop"),
             (Request([3], max_tokens=2), [10, 11], "length"), (Request([4, 5, 6, 7]), None, "length")]
    # The final case uses its own request below because its expected token is model-defined.
    for req, expected, reason in cases[:3]: self.assert_completed(adapter, sched, req, expected, reason)
    context_req = cases[3][0]
    expected, reason = reference(context_req.ids, None, adapter.max_context, sched.is_end, adapter.scripts)
    self.assertEqual(len(expected), 1)
    self.assert_completed(adapter, sched, context_req, expected, reason)

  def test_pending_cancellation_never_attaches(self):
    adapter, sched = self.make(slots=1)
    disconnected = [False]
    req = Request([1, 2, 3], disconnected=lambda:disconnected[0])
    sched.submit(req)
    disconnected[0] = True
    sched.step()
    self.assertTrue(req.done)
    self.assertIsNone(req.error)
    self.assertEqual(req.finish_reason, "stop")
    self.assertEqual(collect(req), [])
    self.assertEqual(adapter.attach_calls, [])
    self.assertEqual(adapter.release_calls, [])
    self.assertFalse(sched.step())

  def test_cancellation_during_chunked_prefill_releases_uncached(self):
    adapter, sched = self.make(slots=1, prefill_chunk=2)
    disconnected = [False]
    req = Request([1, 2, 3, 4, 5], disconnected=lambda:disconnected[0])
    sched.submit(req)
    sched.step()
    self.assertEqual(req.n, 2)
    disconnected[0] = True
    sched.step()
    self.assertTrue(req.done)
    self.assertEqual(collect(req), [])
    self.assertEqual(req.generated, [])
    self.assertEqual(releases_for(adapter, req), [(req, False, 2)])
    self.assertEqual(adapter.cache, {})
    self.assertFalse(sched.step())

  def test_cancellation_during_decode_preserves_only_prior_output(self):
    adapter, sched = self.make(slots=1, prefill_chunk=4)
    disconnected = [False]
    req = Request([1], disconnected=lambda:disconnected[0], max_tokens=5)
    sched.submit(req)
    sched.step()
    before = list(req.generated)
    self.assertTrue(before)
    disconnected[0] = True
    sched.step()
    self.assertTrue(req.done)
    self.assertEqual(req.generated, before)
    self.assertEqual(collect(req), before)
    self.assertEqual(releases_for(adapter, req), [(req, False, req.n)])
    self.assertEqual(len(adapter.decode_calls), 0)

  def test_attach_prefill_and_decode_errors_finish_exactly_once(self):
    for phase in ["attach", "prefill", "decode"]:
      with self.subTest(phase=phase):
        adapter, sched = self.make(slots=1, prefill_chunk=1)
        req = Request([1, 2], max_tokens=4)
        error = RuntimeError(phase + " failed")
        if phase == "attach": adapter.attach_errors[req] = error
        elif phase == "prefill": adapter.prefill_errors[req] = error
        sched.submit(req)
        if phase == "decode":
          sched.step()
          adapter.decode_errors[req] = error
        sched.step()
        if not req.done: sched.step()
        self.assertTrue(req.done)
        self.assertIs(req.error, error)
        self.assertTrue(req.out.qsize() >= 1)
        collect(req)
        self.assertTrue(req.out.empty())
        if phase == "attach": self.assertEqual(adapter.release_calls, [])
        else: self.assertEqual(releases_for(adapter, req), [(req, False, req.n)])
        sched.step()
        self.assertTrue(req.out.empty())

  def test_bad_commit_frontier_and_decode_result_count_are_request_errors(self):
    adapter, sched = self.make(slots=1)
    req = Request([1, 2, 3])
    adapter.bad_prefill_n = req
    sched.submit(req)
    sched.step()
    self.assertTrue(req.done)
    self.assertIsInstance(req.error, RuntimeError)
    self.assertEqual(collect(req), [])
    self.assertEqual(releases_for(adapter, req), [(req, False, req.n)])

    adapter2, sched2 = self.make(slots=1)
    req2 = Request([1])
    sched2.submit(req2)
    sched2.step()
    adapter2.short_decode_result = True
    sched2.step()
    self.assertTrue(req2.done)
    self.assertIsInstance(req2.error, RuntimeError)
    collect(req2)
    self.assertEqual(releases_for(adapter2, req2), [(req2, False, req2.n)])

  def test_successful_attach_with_none_state_still_releases_lease(self):
    adapter, sched = self.make(slots=1)
    adapter.attach_without_state = True
    req = Request([1, 2])
    sched.submit(req)
    sched.step()
    self.assertTrue(req.done)
    self.assertIsInstance(req.error, RuntimeError)
    self.assertEqual(collect(req), [])
    self.assertEqual(releases_for(adapter, req), [(req, False, 0)])
    self.assertEqual(adapter.active, {})
    self.assertEqual(adapter.free_slots, [0])
    self.assertFalse(sched.step())

  def test_decode_frontier_must_match_nonempty_token_bundle(self):
    for mode in ["unchanged", "forward", "empty"]:
      with self.subTest(mode=mode):
        adapter, sched = self.make(slots=1, prefill_chunk=4)
        req = Request([1], max_tokens=5)
        sched.submit(req)
        sched.step()
        before, old_n = list(req.generated), req.n
        self.assertEqual(len(before), 1)
        if mode == "empty": adapter.decode_bundles[req] = []
        else: adapter.decode_n_adjust = -1 if mode == "unchanged" else 1
        sched.step()
        self.assertTrue(req.done)
        self.assertIsInstance(req.error, RuntimeError)
        self.assertEqual(req.generated, before, "malformed decode emitted a token")
        self.assertEqual(req.n, old_n, "malformed decode moved the scheduler frontier")
        self.assertEqual(collect(req), before)
        self.assertEqual(releases_for(adapter, req), [(req, False, old_n)])
        self.assertEqual(len(adapter.decode_calls), 1)
        self.assertFalse(sched.step())

  def test_run_until_idle_checks_budget_boundaries(self):
    adapter, sched = self.make(slots=1, prefill_chunk=4)
    run_until_idle(sched, max_steps=0)  # An already-idle scheduler needs no steps.
    req = Request([1], max_tokens=1)
    sched.submit(req)
    run_until_idle(sched, max_steps=1)  # The completion caused by the final allowed step counts.
    self.assertTrue(req.done)
    self.assertTrue(sched.idle)
    expected, _ = reference(req.ids, req.max_tokens, adapter.max_context, sched.is_end, adapter.scripts)
    self.assertEqual(collect(req), expected)

  def test_speculative_bundles_truncate_without_stopping_batch_peer(self):
    scripts = {(1,):[10, 11], (2,):[20, 21, 22], (3,):[30, 31, 32, 999]}
    adapter = FakeFixedSlotAdapter(slots=3, cache_entries=0, scripts=scripts)
    sched = Scheduler(adapter, prefill_chunk=4, is_end=lambda t:t == 999)
    eos, limited, peer = Request([1]), Request([2], max_tokens=2), Request([3], max_tokens=4)
    eos.generated, limited.generated, peer.generated = [10], [20], [30]
    # Exact committed snapshots admit all three resumed requests directly to decode.
    for req in [eos, limited, peer]: adapter.cache[tuple(req.ids)] = tuple(req.ids)
    for req in [eos, limited, peer]: sched.submit(req)
    sched.step()
    self.assertEqual(adapter.decode_calls, [])
    self.assertTrue(all(req in sched.decoding for req in [eos, limited, peer]))

    adapter.decode_bundles[eos] = [11, 999, 13]  # EOS and everything after it are not emitted.
    adapter.decode_bundles[limited] = [21, 22, 23]  # The explicit limit truncates this bundle.
    adapter.decode_bundles[peer] = [31, 32]  # A valid multi-token advance: n = old_n + 2.
    sched.step()
    self.assertEqual(adapter.decode_calls[-1], (eos, limited, peer))
    self.assertTrue(eos.done)
    self.assertEqual(eos.finish_reason, "stop")
    self.assertEqual(eos.generated, [10, 11])
    self.assertEqual(collect(eos), [11])
    self.assertTrue(limited.done)
    self.assertEqual(limited.finish_reason, "length")
    self.assertEqual(limited.generated, [20, 21])
    self.assertEqual(collect(limited), [21])
    self.assertFalse(peer.done)
    self.assertEqual(peer.generated, [30, 31, 32])
    self.assertEqual(peer.n, 3)
    self.assertEqual(set(adapter.active), {peer})

    run_until(sched, [peer])
    self.assertEqual(peer.finish_reason, "stop")
    self.assertEqual(peer.generated, [30, 31, 32])
    self.assertEqual(collect(peer), [31, 32])
    for req in [eos, limited, peer]:
      self.assertIsNone(req.error)
      self.assertEqual(releases_for(adapter, req), [(req, True, req.n)])

  def test_threaded_submission_has_no_lost_or_duplicated_requests(self):
    adapter, sched = self.make(slots=2, prefill_chunk=4)
    reqs = [Request([i + 1, i + 2], max_tokens=2) for i in range(32)]
    barrier = threading.Barrier(9)
    errors:list[BaseException] = []
    def submit_all(rows):
      try:
        barrier.wait()
        for req in rows: sched.submit(req)
      except BaseException as e: errors.append(e)
    threads = [threading.Thread(target=submit_all, args=(reqs[i::8],)) for i in range(8)]
    for thread in threads: thread.start()
    barrier.wait()
    for thread in threads: thread.join()
    self.assertEqual(errors, [])
    run_until(sched, reqs)
    self.assertEqual(len({id(req) for req in reqs}), 32)
    for req in reqs:
      expected, _ = reference(req.ids, req.max_tokens, adapter.max_context, sched.is_end, adapter.scripts)
      self.assertEqual(collect(req), expected)
      self.assertEqual(len(releases_for(adapter, req)), 1)
    self.assertLessEqual(adapter.max_active, 2)

class SchedulerResumeTest(unittest.TestCase):
  def test_offloaded_restore_and_recompute_do_not_duplicate_output(self):
    for recurrent in [False, True]:
      for restore in [True, False]:
        with self.subTest(recurrent=recurrent, restore=restore):
          adapter = FakeFixedSlotAdapter(slots=1, cache_entries=1 if restore else 0, recurrent=recurrent)
          sched = Scheduler(adapter, prefill_chunk=2, is_end=lambda t:t == 999)
          original = Request([2, 3, 4], max_tokens=2)
          sched.submit(original)
          run_until(sched, [original])
          old_out = collect(original)
          self.assertEqual(len(old_out), 2)

          resumed = Request(original.ids, max_tokens=3)
          resumed.generated = list(original.generated)
          sched.submit(resumed)
          run_until(sched, [resumed])
          new_out = collect(resumed)
          expected, reason = reference(resumed.ids, 3, adapter.max_context, sched.is_end, adapter.scripts, initial=old_out)
          self.assertEqual(reason, "length")
          self.assertEqual(resumed.generated, expected)
          self.assertEqual(new_out, expected[len(old_out):])
          self.assertEqual(len(new_out), 1)
          replay_calls = [row for row in adapter.prefill_calls if row[0] is resumed]
          if restore:
            self.assertEqual(replay_calls, [])
            self.assertEqual(adapter.restores[-1], (resumed, 4))
          else:
            self.assertEqual([(start, end, replay) for _, start, end, replay in replay_calls], [(0, 2, True), (2, 4, True)])
          self.assertEqual(releases_for(adapter, resumed)[0][1], True)

  def test_resumed_requests_already_at_limits_finish_without_attach(self):
    for mode in ["max_tokens", "context"]:
      with self.subTest(mode=mode):
        adapter = FakeFixedSlotAdapter(slots=1, max_context=4 if mode == "context" else 16)
        sched = Scheduler(adapter, is_end=lambda t:t == 999)
        req = Request([1, 2, 3] if mode == "context" else [1, 2], max_tokens=5 if mode == "context" else 2)
        req.generated = [10] if mode == "context" else [10, 11]
        before = list(req.generated)
        sched.submit(req)
        self.assertTrue(req.done)
        self.assertEqual(req.finish_reason, "length")
        self.assertIsNone(req.error)
        self.assertEqual(req.generated, before)
        self.assertEqual(collect(req), [])
        self.assertEqual(adapter.attach_calls, [])
        self.assertEqual(adapter.decode_calls, [])
        self.assertEqual(adapter.release_calls, [])
        self.assertFalse(sched.step())

class SchedulerRandomizedOwnershipTest(unittest.TestCase):
  def test_randomized_batches_cancellation_and_ownership(self):
    rng = random.Random(7321)
    adapter = FakeFixedSlotAdapter(slots=3, max_context=48, cache_entries=4)
    sched = Scheduler(adapter, prefill_chunk=3, is_end=lambda t:t == 999)
    flags = [[False] for _ in range(24)]
    reqs = [Request([rng.randrange(1, 20) for _ in range(rng.randrange(1, 7))],
                    disconnected=(lambda flag=flags[i]:flag[0]), max_tokens=rng.randrange(1, 8)) for i in range(24)]
    unsubmitted = list(reqs)
    cancelled:set[Request] = set()
    for step in range(3000):
      while unsubmitted and (step == 0 or (len(sched.pending) + len(sched.filling) + len(sched.decoding) < 5 and rng.random() < 0.65)):
        sched.submit(unsubmitted.pop(0))
      for i, req in enumerate(reqs):
        if not req.done and not flags[i][0] and rng.random() < 0.025:
          flags[i][0] = True
          cancelled.add(req)
      if not unsubmitted and all(req.done for req in reqs): break
      sched.step()
      listed = list(sched.pending) + list(sched.filling) + list(sched.decoding)
      self.assertEqual(len(listed), len(set(listed)))
      self.assertFalse(any(req.done for req in listed))
      for req in adapter.active: self.assertIn(req, list(sched.filling) + list(sched.decoding))
      self.assertLessEqual(len(adapter.active), 3)
    else: self.fail("randomized scheduler run did not finish")

    self.assertTrue(cancelled)
    self.assertEqual(adapter.max_active, 3)
    for i, req in enumerate(reqs):
      out = collect(req)
      self.assertEqual(out, req.generated)
      self.assertIsNone(req.error)
      expected, _ = reference(req.ids, req.max_tokens, adapter.max_context, sched.is_end, adapter.scripts)
      if req in cancelled:
        self.assertEqual(out, expected[:len(out)])
        self.assertEqual(req.finish_reason, "stop")
      else:
        self.assertEqual(out, expected)
        self.assertEqual(req.finish_reason, "length")
      releases = releases_for(adapter, req)
      if req in adapter.attach_calls:
        self.assertEqual(len(releases), 1)
        self.assertEqual(releases[0][1], req not in cancelled)
      else:
        self.assertEqual(releases, [])
    self.assertEqual(len(adapter.active), 0)
    self.assertEqual(sorted(adapter.free_slots), [0, 1, 2])


  def test_adaptive_pacing_load_and_prompt_size(self):
    adapter = FakeFixedSlotAdapter(4, max_context=65536)
    sched = Scheduler(adapter, prefill_chunk=4096, decode_prefill_chunk=2048, decode_burst=6, adaptive_pacing=True)
    # 1 active decode + medium prompt (<=16K) -> 512 slice, burst 10; huge prompt (>16K) -> 768 slice, burst 12
    self.assertEqual(sched._dynamic_pacing(1, 8192), (512, 10))
    self.assertEqual(sched._dynamic_pacing(1, 32768), (768, 12))
    # 2 active decodes -> 512 slice (<=16K) / 768 slice (>16K), burst 12
    self.assertEqual(sched._dynamic_pacing(2, 4096), (512, 12))
    self.assertEqual(sched._dynamic_pacing(2, 32768), (768, 12))
    # 3-4 active decodes -> tight 512 slice, burst 12 to keep streaming smooth
    self.assertEqual(sched._dynamic_pacing(3, 32768), (512, 12))
    self.assertEqual(sched._dynamic_pacing(4, 32768), (512, 12))
    # Disabled adaptive_pacing preserves static decode_prefill_chunk / decode_burst
    sched_static = Scheduler(adapter, prefill_chunk=4096, decode_prefill_chunk=2048, decode_burst=6, adaptive_pacing=False)
    self.assertEqual(sched_static._dynamic_pacing(3, 32768), (2048, 6))

  def test_decode_page_lookahead_covers_mtp_max_draft_plus_2(self):
    """Regression: MTP d<=3 allocates start_pos + max_draft + 2 (r.n + 5), which crosses a 64-tok page at r.n % 64 == 60."""
    from types import SimpleNamespace
    from tinygrad.llm.kv_pool import PageManager
    from tinygrad.llm.runner import RunnerAdapter, _SlotLease

    # Build a minimal paged multi-slot adapter with 2 slots, page_size=64, 3 total pages, and MTP max_draft=3.
    pm = PageManager(num_pages=3, page_size=64, max_pages_per_seq=4)
    def _mk_sr(slot_idx:int):
      return SimpleNamespace(
        _slot_idx=slot_idx, page_manager=pm, max_context=256, recurrent=False,
        mtp=SimpleNamespace(max_draft=3, draft_jits={}, verify_jits={}, deferred_rollback=False),
        _mtp_kv_cache_specs=[], _cached_tokens=[], _cached_media=(), _checkpoints=[], _ring_hwm=0,
        _mtp_rec_slot=0, _sync_slot_bt_fn=None, _flush_mtp_rollback=lambda: None,
      )
    sr0, sr1 = _mk_sr(0), _mk_sr(1)
    fake_runner = SimpleNamespace(
      n_slots=2, slot_runners=[sr0, sr1], page_manager=pm, max_context=256, max_batch_decode=2, _kv_cache_specs=[],
      batch_mtp=None, recurrent=False, ram_cache=None, mtp=sr0.mtp,
    )
    adapter = RunnerAdapter(fake_runner, ram_cache_bytes=0)
    self.assertEqual(adapter.decode_page_lookahead, 5)

    # Slot 0 is idle with 2 cached pages (128 tok); slot 1 is active at r.n = 60 (1 page allocated) -> 0 free pages!
    pm.allocate_for_range(0, 0, 128)
    sr0._cached_tokens = list(range(128))
    pm.allocate_for_range(1, 0, 60)
    self.assertEqual(pm.num_free_pages, 0)

    req = Request(ids=list(range(60)), max_tokens=4)
    req.n = 60
    req.state = _SlotLease(slot=1, base_checkpoints=0, mtp_ready=True)
    adapter.free_slots = [0]
    adapter.active = {1: req}

    # Previously scheduler passed r.n + 4 (64 -> 1 page, need=0) while decode_mtp_step allocated r.n + 5 (65 -> 2 pages) -> MemoryError!
    seen_targets: list[int] = []
    orig_cap = adapter.prepare_step_capacity
    def _spy_cap(step_reqs, target_pos, active_order):
      seen_targets.extend(target_pos.values())
      return orig_cap(step_reqs, target_pos, active_order)
    adapter.prepare_step_capacity = _spy_cap  # type: ignore[method-assign]
    adapter.decode = lambda rows: [StepResult(tokens=[99], n=rows[0].n + 1)]  # type: ignore[method-assign]

    sched = Scheduler(adapter, prefill_chunk=64)
    sched.decoding.append(req)
    sched.step()
    self.assertIsNone(req.error)
    self.assertEqual(seen_targets, [65])  # r.n (60) + decode_page_lookahead (5)
    # Idle slot 0 was evicted so slot 1 can allocate page 2 for [0, 65) without MemoryError!
    pm.allocate_for_range(1, 0, 65)
    self.assertEqual(len(pm.get_block_table(1)), 2)

  def test_prepare_slot0_for_media_cow_forks_peer_slots(self):
    """Media request on slot 0 zero-copy COW-forks a longer text prefix from idle or active peer slots (1..n-1)."""
    from types import SimpleNamespace
    from tinygrad import Tensor
    from tinygrad.llm.kv_pool import PageManager
    from tinygrad.llm.runner import RunnerAdapter, _snapshot_states

    pm = PageManager(num_pages=10, page_size=64, max_pages_per_seq=8)
    def _mk_sr(slot_idx:int):
      st = Tensor.full((1, 2, 4), float(slot_idx + 1), device="CPU").realize()
      sr = SimpleNamespace(
        _slot_idx=slot_idx, page_manager=pm, max_context=512, recurrent=True, ring=0, sw=0,
        mtp=None, _kv_cache_specs=[], _mtp_kv_cache_specs=[], _n_mtp_rec_states=0,
        _cached_tokens=[], _cached_media=(), _checkpoints=[], _ring_hwm=0, _max_checkpoints=6,
        _mtp_rec_slot=0, _sync_slot_bt_fn=None, _flush_mtp_rollback=lambda: None,
        _get_recurrent_states=lambda s=st: [s],
        get_start_pos=lambda toks, media_spans=(): 0,
      )
      sr._save_checkpoint = lambda toks, ms=(), _sr=sr: _sr._checkpoints.append((list(toks), ms, _snapshot_states(_sr._get_recurrent_states())))
      return sr

    srs = [_mk_sr(i) for i in range(4)]
    fake_runner = SimpleNamespace(
      n_slots=4, slot_runners=srs, page_manager=pm, max_context=512, max_batch_decode=4,
      batch_mtp=None, recurrent=True, ram_cache=None, mtp=None, _kv_cache_specs=[],
    )
    adapter = RunnerAdapter(fake_runner, ram_cache_bytes=0)

    # Case 1: Idle slot 3 holds 150 tokens (2 full pages + 22-tok tail) with exact checkpoint + distinct recurrent state (4.0)
    toks_150 = list(range(1000, 1150))
    pm.allocate_for_range(3, 0, 150)
    srs[3]._cached_tokens = list(toks_150)
    srs[3]._ring_hwm = 150
    srs[3]._save_checkpoint(toks_150[:128])
    srs[3]._save_checkpoint(toks_150)
    s3_pages_before = list(pm.get_block_table(3))

    # Media request extends toks_150 with tool output + image at pos 160
    req_ids = toks_150 + list(range(2000, 2050))
    n_hit, src = adapter.prepare_slot0_for_media(req_ids, media_spans=((160, 2, 2, "imgsha1"),))
    self.assertEqual((n_hit, src), (150, "COW"))
    self.assertEqual(adapter.cow_forks, 1)
    s0_pages = pm.get_block_table(0)
    self.assertEqual(s0_pages[:2], s3_pages_before[:2])       # Full pages 0, 1 zero-copy shared!
    self.assertNotEqual(s0_pages[2], s3_pages_before[2])     # Partial tail page 2 COW-split privately!
    self.assertEqual(pm.refcount[s0_pages[0]], 2)
    self.assertEqual(pm.refcount[s0_pages[2]], 1)
    self.assertEqual(srs[0]._cached_tokens, toks_150)
    self.assertAlmostEqual(float(srs[0]._get_recurrent_states()[0].numpy().flat[0]), 4.0)

    # Case 2: First-image clamping — if image starts at pos 140, must NOT match slot 3's 150-tok checkpoint; uses 128-tok cp!
    pm.free_slot(0)
    srs[0]._cached_tokens, srs[0]._checkpoints = [], []
    n_hit2, src2 = adapter.prepare_slot0_for_media(req_ids, media_spans=((140, 2, 2, "imgsha2"),))
    self.assertEqual((n_hit2, src2), (128, "COW"))
    self.assertEqual(pm.get_block_table(0), s3_pages_before[:2])

    # Case 3: Active peer slot 2 COW fork when slot 3 is cleared
    pm.free_slot(0); pm.free_slot(3)
    srs[0]._cached_tokens, srs[0]._checkpoints = [], []
    srs[3]._cached_tokens, srs[3]._checkpoints = [], []
    toks_130 = list(range(3000, 3130))
    pm.allocate_for_range(2, 0, 130)
    srs[2]._cached_tokens = list(toks_130)
    srs[2]._ring_hwm = 130
    srs[2]._save_checkpoint(toks_130)
    active_req = Request(ids=toks_130, max_tokens=16)
    active_req.n = 130
    adapter.free_slots.remove(2)
    adapter.active[2] = active_req
    n_hit3, src3 = adapter.prepare_slot0_for_media(toks_130 + list(range(4000, 4030)), media_spans=((140, 2, 2, "imgsha3"),))
    self.assertEqual((n_hit3, src3), (130, "COW"))
    self.assertAlmostEqual(float(srs[0]._get_recurrent_states()[0].numpy().flat[0]), 3.0)

  def test_slot0_media_decode_capacity_evicts_idle_and_preempts_text_slots(self):
    """Regression: slot 0 media decode bypasses scheduler.step() and must evict idle / preempt active text slots when free==0."""
    from types import SimpleNamespace
    from tinygrad.llm.kv_pool import PageManager
    from tinygrad.llm.runner import RunnerAdapter, _SlotLease

    pm = PageManager(num_pages=4, page_size=64, max_pages_per_seq=4)
    def _mk_sr(slot_idx:int):
      return SimpleNamespace(
        _slot_idx=slot_idx, page_manager=pm, max_context=256, recurrent=False,
        mtp=SimpleNamespace(max_draft=3, draft_jits={}, verify_jits={}, deferred_rollback=False) if slot_idx < 2 else None,
        _kv_cache_specs=[], _mtp_kv_cache_specs=[], _cached_tokens=[], _cached_media=(), _checkpoints=[],
        _ring_hwm=0, _mtp_rec_slot=0, _sync_slot_bt_fn=None, _flush_mtp_rollback=lambda: None,
      )
    srs = [_mk_sr(i) for i in range(3)]
    fake_runner = SimpleNamespace(
      n_slots=3, slot_runners=srs, page_manager=pm, max_context=256, max_batch_decode=3,
      batch_mtp=None, recurrent=False, ram_cache=None, mtp=srs[0].mtp, _kv_cache_specs=[],
    )
    adapter = RunnerAdapter(fake_runner, ram_cache_bytes=0)

    # Slot 0 holds 1 page (media), slot 1 is active text (2 pages), slot 2 is idle cached (1 page) -> 0 free pages!
    pm.allocate_for_range(0, 0, 64)
    pm.allocate_for_range(1, 0, 128)
    pm.allocate_for_range(2, 0, 64)
    srs[2]._cached_tokens = list(range(64))
    req1 = Request(ids=list(range(128)), max_tokens=16); req1.n = 128
    req1.state = _SlotLease(slot=1, base_checkpoints=0)
    adapter.free_slots = [2]
    adapter.active = {1: req1}
    self.assertEqual(pm.num_free_pages, 0)

    # Need 1 page for slot 0 (end_pos=65): evicts idle slot 2 first, does NOT preempt active slot 1!
    pre = adapter.ensure_slot0_media_capacity(65, [req1])
    self.assertEqual(pre, [])
    self.assertEqual(pm.num_free_pages, 1)
    pm.allocate_for_range(0, 0, 65)
    self.assertEqual(pm.num_free_pages, 0)

    # Need another page (end_pos=129) with no idle pages left: preempts active text slot 1!
    pre2 = adapter.ensure_slot0_media_capacity(129, [req1])
    self.assertEqual(pre2, [req1])
    self.assertGreaterEqual(pm.num_free_pages, 1)
    pm.allocate_for_range(0, 0, 129)

  def test_prepare_slot0_for_media_zero_copy_vram_park_and_swap(self):
    """Two vision sessions alternating on slot 0 zero-copy park & swap via idle peer VRAM slots without RAM/HEVC offload."""
    from types import SimpleNamespace
    from tinygrad import Tensor
    from tinygrad.llm.kv_pool import PageManager
    from tinygrad.llm.runner import RunnerAdapter, _media_in_prefix, _snapshot_states

    pm = PageManager(num_pages=16, page_size=64, max_pages_per_seq=8)
    def _mk_sr(slot_idx:int):
      st = Tensor.full((1, 2, 4), float(slot_idx + 1), device="CPU").realize()
      sr = SimpleNamespace(
        _slot_idx=slot_idx, page_manager=pm, max_context=512, recurrent=True, ring=0, sw=0,
        mtp=SimpleNamespace(max_draft=3, draft_jits={}, verify_jits={}, deferred_rollback=False) if slot_idx < 2 else None,
        _kv_cache_specs=[], _mtp_kv_cache_specs=[], _n_mtp_rec_states=0,
        _cached_tokens=[], _cached_media=(), _checkpoints=[], _ring_hwm=0, _max_checkpoints=6,
        _mtp_rec_slot=0, _sync_slot_bt_fn=None, _flush_mtp_rollback=lambda: None,
        _get_recurrent_states=lambda s=st: [s],
      )
      def _get_start_pos(toks, media_spans=(), _sr=sr):
        cl = len(_sr._cached_tokens)
        if cl > 0 and cl < len(toks) and toks[:cl] == _sr._cached_tokens and _media_in_prefix(media_spans, cl) == _sr._cached_media:
          return cl
        return 0
      sr.get_start_pos = _get_start_pos
      sr._find_recurrent_match = lambda toks, media_spans=(), max_len=None, _sr=sr: (_get_start_pos(toks, media_spans), None)
      sr._save_checkpoint = lambda toks, ms=(), _sr=sr: _sr._checkpoints.append((list(toks), ms, _snapshot_states(_sr._get_recurrent_states())))
      return sr

    srs = [_mk_sr(i) for i in range(4)]
    fake_runner = SimpleNamespace(
      n_slots=4, slot_runners=srs, page_manager=pm, max_context=512, max_batch_decode=4,
      batch_mtp=None, recurrent=True, ram_cache=None, mtp=srs[0].mtp, _kv_cache_specs=[],
    )
    adapter = RunnerAdapter(fake_runner, ram_cache_bytes=0)
    offloads: list[int] = []
    adapter._offload_slot_to_ram = lambda s: (offloads.append(s) or False)

    # Session A runs on slot 0 (150 tokens, 3 pages, recurrent state = 11.0, media_a)
    toks_a = list(range(1000, 1150))
    media_a = ((40, 2, 2, "sha_a"),)
    adapter.free_slots.remove(0)
    n0, src0 = adapter.prepare_slot0_for_media(toks_a, media_a)
    self.assertEqual((n0, src0), (0, "miss"))
    pm.allocate_for_range(0, 0, len(toks_a))
    pages_a = list(pm.get_block_table(0))
    srs[0]._cached_tokens, srs[0]._cached_media, srs[0]._ring_hwm = list(toks_a), media_a, len(toks_a)
    Tensor.realize(srs[0]._get_recurrent_states()[0].assign(Tensor.full((1, 2, 4), 11.0, device="CPU")))
    srs[0]._save_checkpoint(toks_a, media_a)

    # Session B arrives on slot 0 -> parks Session A in non-MTP idle slot (2 or 3), keeping MTP slot 1 free, 0 RAM offloads!
    toks_b = list(range(5000, 5140))
    media_b = ((32, 2, 2, "sha_b"),)
    n1, src1 = adapter.prepare_slot0_for_media(toks_b, media_b)
    self.assertEqual((n1, src1), (0, "miss"))
    self.assertEqual(offloads, [])
    self.assertEqual(adapter.media_slot_swaps, 1)
    park_a = next(s for s in (2, 3) if srs[s]._cached_media == media_a)
    self.assertEqual(srs[1]._cached_tokens, [])
    self.assertEqual(pm.get_block_table(park_a), pages_a)
    self.assertAlmostEqual(float(srs[park_a]._get_recurrent_states()[0].numpy().flat[0]), 11.0)

    # Simulate Session B completing on slot 0 (3 pages, recurrent state = 22.0)
    pm.allocate_for_range(0, 0, len(toks_b))
    pages_b = list(pm.get_block_table(0))
    srs[0]._cached_tokens, srs[0]._cached_media, srs[0]._ring_hwm = list(toks_b), media_b, len(toks_b)
    Tensor.realize(srs[0]._get_recurrent_states()[0].assign(Tensor.full((1, 2, 4), 22.0, device="CPU")))
    srs[0]._save_checkpoint(toks_b, media_b)

    # Text victim selection & _find_best_slot must skip parked media slot when non-media slots are free
    self.assertNotEqual(adapter._pick_victim_free_slot(), park_a)
    best_s, _, _ = adapter._find_best_slot(Request(ids=list(range(9000, 9050)), max_tokens=4))
    self.assertNotEqual(best_s, park_a)

    # Session A returns (+20 new tokens): zero-copy swaps slot 0 <-> park_a with 100% VRAM hit & 0 RAM offloads!
    n2, src2 = adapter.prepare_slot0_for_media(toks_a + list(range(2000, 2020)), media_a)
    self.assertEqual((n2, src2), (len(toks_a), "VRAM"))
    self.assertEqual(offloads, [])
    self.assertEqual(adapter.media_slot_swaps, 2)
    self.assertEqual(pm.get_block_table(0), pages_a)
    self.assertAlmostEqual(float(srs[0]._get_recurrent_states()[0].numpy().flat[0]), 11.0)
    self.assertEqual(pm.get_block_table(park_a), pages_b)
    self.assertAlmostEqual(float(srs[park_a]._get_recurrent_states()[0].numpy().flat[0]), 22.0)

    # Session B returns (+20 new tokens): swaps right back in O(1), still 0 RAM offloads!
    n3, src3 = adapter.prepare_slot0_for_media(toks_b + list(range(6000, 6020)), media_b)
    self.assertEqual((n3, src3), (len(toks_b), "VRAM"))
    self.assertEqual(offloads, [])
    self.assertEqual(adapter.media_slot_swaps, 3)
    self.assertEqual(pm.get_block_table(0), pages_b)
    self.assertAlmostEqual(float(srs[0]._get_recurrent_states()[0].numpy().flat[0]), 22.0)
    self.assertEqual(adapter.ram_cache_stats()["media_slot_swaps"], 3)

    # Tight VRAM fallback: occupy remaining pages so parking cannot fit -> cleanly falls back to offloading slot 0.
    other_free = next(s for s in (2, 3) if s != park_a)
    pm.allocate_for_range(1, 0, 256)
    pm.allocate_for_range(other_free, 0, 256)
    adapter.free_slots.remove(1)
    adapter.free_slots.remove(other_free)
    req_c = list(range(7000, 7320))
    n4, src4 = adapter.prepare_slot0_for_media(req_c, ((32, 2, 2, "sha_c"),))
    self.assertEqual((n4, src4), (0, "miss"))
    self.assertIn(0, offloads)

  def test_prepare_slot0_for_media_deep_divergence_parks_instead_of_clobbering(self):
    """When Session B shares only a short system prompt with Session A on slot 0, park Session A in VRAM + COW-share system prompt."""
    from types import SimpleNamespace
    from tinygrad import Tensor
    from tinygrad.llm.kv_pool import PageManager
    from tinygrad.llm.runner import RunnerAdapter, _media_in_prefix, _snapshot_states

    pm = PageManager(num_pages=64, page_size=64, max_pages_per_seq=40)
    def _mk_sr(slot_idx:int):
      st = Tensor.full((1, 2, 4), float(slot_idx + 1), device="CPU").realize()
      sr = SimpleNamespace(
        _slot_idx=slot_idx, page_manager=pm, max_context=4096, recurrent=True, ring=0, sw=0,
        mtp=SimpleNamespace(max_draft=3, draft_jits={}, verify_jits={}, deferred_rollback=False) if slot_idx < 2 else None,
        _kv_cache_specs=[], _mtp_kv_cache_specs=[], _n_mtp_rec_states=0,
        _cached_tokens=[], _cached_media=(), _checkpoints=[], _ring_hwm=0, _max_checkpoints=6,
        _mtp_rec_slot=0, _sync_slot_bt_fn=None, _flush_mtp_rollback=lambda: None,
        _get_recurrent_states=lambda s=st: [s],
      )
      def _find_rec(toks, media_spans=(), max_len=None, _sr=sr):
        lim = len(toks) - 1 if max_len is None else min(max_len, len(toks))
        best_n, best_snap = 0, None
        cl = len(_sr._cached_tokens)
        if 0 < cl <= lim and toks[:cl] == _sr._cached_tokens and _media_in_prefix(media_spans, cl) == _sr._cached_media:
          best_n = cl
        for cp_toks, cp_media, cp_snap in _sr._checkpoints:
          n = len(cp_toks)
          if best_n < n <= lim and toks[:n] == cp_toks and _media_in_prefix(media_spans, n) == cp_media:
            best_n, best_snap = n, cp_snap
        return best_n, best_snap
      sr._find_recurrent_match = _find_rec
      sr.get_start_pos = lambda toks, media_spans=(), _f=_find_rec: _f(toks, media_spans)[0]
      sr._save_checkpoint = lambda toks, ms=(), _sr=sr: _sr._checkpoints.append((list(toks), ms, _snapshot_states(_sr._get_recurrent_states())))
      return sr

    srs = [_mk_sr(i) for i in range(4)]
    fake_runner = SimpleNamespace(
      n_slots=4, slot_runners=srs, page_manager=pm, max_context=4096, max_batch_decode=4,
      batch_mtp=None, recurrent=True, ram_cache=None, mtp=srs[0].mtp, _kv_cache_specs=[],
    )
    adapter = RunnerAdapter(fake_runner, ram_cache_bytes=0)
    offloads: list[int] = []
    adapter._offload_slot_to_ram = lambda s: (offloads.append(s) or False)
    adapter.free_slots.remove(0)

    SYS = list(range(100, 240))  # 140 tokens (2 full pages + 12-tok tail)
    toks_a = SYS + list(range(1000, 2300))  # 1440 tokens total
    media_a = ((200, 2, 2, "sha_a"),)
    toks_b = SYS + list(range(5000, 6200))  # 1340 tokens total, shares ONLY SYS!
    media_b = ((200, 2, 2, "sha_b"),)

    # Populate Session A on slot 0 with a checkpoint at SYS (state=5.0) and final state=11.0
    pm.allocate_for_range(0, 0, len(toks_a))
    pages_a = list(pm.get_block_table(0))
    Tensor.realize(srs[0]._get_recurrent_states()[0].assign(Tensor.full((1, 2, 4), 5.0, device="CPU")))
    srs[0]._save_checkpoint(SYS, ())
    Tensor.realize(srs[0]._get_recurrent_states()[0].assign(Tensor.full((1, 2, 4), 11.0, device="CPU")))
    srs[0]._cached_tokens, srs[0]._cached_media, srs[0]._ring_hwm = list(toks_a), media_a, len(toks_a)
    srs[0]._save_checkpoint(toks_a, media_a)

    # Session B arrives sharing only SYS (140 vs 1440): MUST park Session A in a peer slot & COW-share SYS onto slot 0!
    n_b, src_b = adapter.prepare_slot0_for_media(toks_b, media_b)
    self.assertEqual((n_b, src_b), (len(SYS), "VRAM"))
    self.assertEqual(offloads, [])
    park_a = next(s for s in (2, 3) if srs[s]._cached_media == media_a)
    self.assertEqual(pm.get_block_table(park_a), pages_a)
    self.assertAlmostEqual(float(srs[park_a]._get_recurrent_states()[0].numpy().flat[0]), 11.0)
    self.assertEqual(pm.get_block_table(0)[:2], pages_a[:2])       # SYS full pages COW-shared!
    self.assertNotEqual(pm.get_block_table(0)[2], pages_a[2])      # Partial tail page privately split!
    self.assertAlmostEqual(float(srs[0]._get_recurrent_states()[0].numpy().flat[0]), 5.0)

    # Finish Session B on slot 0, then Session A returns -> 100% VRAM hit via zero-copy swap!
    pm.allocate_for_range(0, 0, len(toks_b))
    srs[0]._cached_tokens, srs[0]._cached_media, srs[0]._ring_hwm = list(toks_b), media_b, len(toks_b)
    Tensor.realize(srs[0]._get_recurrent_states()[0].assign(Tensor.full((1, 2, 4), 22.0, device="CPU")))
    n_a2, src_a2 = adapter.prepare_slot0_for_media(toks_a + [9001, 9002], media_a)
    self.assertEqual((n_a2, src_a2), (len(toks_a), "VRAM"))
    self.assertEqual(pm.get_block_table(0), pages_a)
    self.assertAlmostEqual(float(srs[0]._get_recurrent_states()[0].numpy().flat[0]), 11.0)

  def test_release_keep_false_clears_paged_checkpoints_and_blocks_unbacked_vram_hit(self):
    """Regression: cancelling/releasing a paged recurrent slot with keep=False must never leave orphaned
    checkpoints pointing at freed KV pages, and _find_recurrent_match/get_start_pos/attach must refuse
    any VRAM hit exceeding the slot's allocated physical pages."""
    from tinygrad import Tensor, dtypes
    from tinygrad.llm.kv_pool import PageManager
    from tinygrad.llm.runner import LLMRunner, RunnerAdapter, _SlotLease

    pm = PageManager(num_pages=16, page_size=16, max_pages_per_seq=16)
    dummy_jit = lambda *a, **k: Tensor([0], device="CPU")
    srs = []
    for i in range(2):
      st = Tensor.zeros(1, 2, 4, dtype=dtypes.float32, device="CPU").realize()
      sr = LLMRunner({1: dummy_jit}, {}, max_context=256, recurrent=True, recurrent_states=[st],
                     page_manager=pm, max_pages=16, slot_idx=i)
      srs.append(sr)
    root = LLMRunner({1: dummy_jit}, {}, max_context=256, recurrent=True, slot_runners=srs,
                     page_manager=pm, max_pages=16)
    adapter = RunnerAdapter(root, ram_cache_bytes=0)

    prompt = list(range(10, 58))  # 48 tokens = 3 full pages
    # 1. Simulate a warm cached session on slot 1 with a recurrent checkpoint at 48 tokens
    pm.allocate_for_range(1, 0, len(prompt))
    srs[1]._cached_tokens = list(prompt)
    srs[1]._ring_hwm = len(prompt)
    srs[1]._save_checkpoint(prompt)
    self.assertEqual(len(srs[1]._checkpoints), 1)
    self.assertEqual(srs[1]._find_recurrent_match(prompt + [99])[0], len(prompt))

    # 2. Next turn attaches at 48 tokens (VRAM hit) and is then interrupted -> release(keep=False)
    req_cancel = Request(prompt + [99, 100], max_tokens=4)
    self.assertTrue(adapter.attach(req_cancel))
    self.assertEqual(req_cancel.state.slot, 1)
    self.assertEqual(req_cancel.n, len(prompt))
    self.assertEqual(req_cancel.state.base_checkpoints, 1)
    adapter.release(req_cancel, keep=False)

    # Pages AND checkpoints MUST both be cleared so freed pages from other sessions can never be read as VRAM cache!
    self.assertEqual(pm.get_block_table(1), [])
    self.assertEqual(srs[1]._checkpoints, [])
    self.assertEqual(srs[1]._find_recurrent_match(prompt + [99])[0], 0)
    self.assertEqual(srs[1].get_start_pos(prompt + [99]), 0)

    # 3. Defense-in-depth: even if an orphaned checkpoint is manually present with an empty block table,
    #    _find_recurrent_match, get_start_pos, and attach() MUST refuse the unbacked VRAM hit!
    srs[1]._checkpoints.append((list(prompt), (), [b for b in srs[1]._checkpoints] or [[memoryview(bytearray(32))]]))
    self.assertEqual(srs[1]._find_recurrent_match(prompt + [99])[0], 0)
    self.assertEqual(srs[1].get_start_pos(prompt + [99]), 0)
    req_next = Request(prompt + [99, 101], max_tokens=4)
    self.assertTrue(adapter.attach(req_next))
    self.assertEqual(req_next.n, 0)
    self.assertEqual(req_next.state.cache_source, "miss")
    adapter.release(req_next, keep=False)

if __name__ == "__main__":
  unittest.main()
