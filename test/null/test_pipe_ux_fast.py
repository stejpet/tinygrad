from __future__ import annotations
import ast, pathlib, unittest
import numpy as np
from tinygrad import Context, Tensor, TinyJit, UOp, dtypes
from tinygrad.llm.gguf import GGUFPackedTable
from tinygrad.llm.kv_pool import PageManager
from tinygrad.llm.model import default_pipe_splits
from tinygrad.llm.runner import (
  LLMRunner, MTPBundle, RunnerAdapter, _AdaptiveMTP, _HostArray, _ReqSeq,
  _clone_jit, _fast_cands_argmax, _fast_host_int, _fast_host_numpy, _prelink_jit, sample_logits,
)
from tinygrad.llm.scheduler import Request as SchedulerRequest

class TestPipeUXFast(unittest.TestCase):
  def test_default_pipe_splits_balanced(self):
    self.assertEqual(default_pipe_splits(40, 1), ())
    self.assertEqual(default_pipe_splits(40, 2), (20, 20))
    self.assertEqual(default_pipe_splits(41, 2), (21, 20))
    self.assertEqual(default_pipe_splits(40, 3), (13, 14, 13))
    self.assertEqual(default_pipe_splits(41, 3), (14, 14, 13))
    self.assertEqual(default_pipe_splits(32, 3), (11, 11, 10))
    self.assertEqual(default_pipe_splits(40, 4), (10, 10, 10, 10))
    self.assertEqual(default_pipe_splits(41, 4), (10, 11, 10, 10))
    self.assertEqual(default_pipe_splits(42, 4), (10, 11, 11, 10))

  def test_stdlib_only_llm_modules(self):
    for mod in ("gguf.py", "lora.py", "serve.py", "cli.py", "kv_pool.py", "scheduler.py"):
      tree = ast.parse(pathlib.Path("tinygrad/llm", mod).read_text())
      for node in ast.walk(tree):
        if isinstance(node, ast.Import):
          for alias in node.names:
            self.assertNotEqual(alias.name.split(".")[0], "numpy", f"{mod} must not import numpy")
        elif isinstance(node, ast.ImportFrom) and node.module:
          self.assertNotEqual(node.module.split(".")[0], "numpy", f"{mod} must not import numpy")

  def test_fast_host_readers_and_cands_argmax(self):
    with Context(DEV="CPU"):
      vals = np.array([-3.4e38, 1.5, 4.25, -2.0], dtype=np.float32)
      idxs = np.array([10, 20, 30, 40], dtype=np.int32)
      cands = np.stack([vals.view(np.uint32), idxs.view(np.uint32)], axis=0)
      t_u32 = Tensor(np.stack([cands, cands], axis=0), dtype=dtypes.uint32, device="CPU").realize()
      got = _fast_host_numpy(t_u32, rows=1)
      self.assertEqual(got.shape, (1, 2, 4))
      self.assertEqual(got.dtype, np.uint32)
      np.testing.assert_array_equal(got[0], cands)
      self.assertEqual(_fast_cands_argmax(got[0]), 30)
      self.assertEqual(sample_logits(got[0], temperature=0.0), 30)
      # NaN safety fallback
      vals_nan = np.array([np.nan, 1.5, 4.25, -3.4e38], dtype=np.float32)
      cands_nan = np.stack([vals_nan.view(np.uint32), idxs.view(np.uint32)], axis=0)
      self.assertEqual(_fast_cands_argmax(cands_nan), 30)
      self.assertEqual(sample_logits(cands_nan, temperature=0.0), 30)
      # Scalar int32 read
      t_i32 = Tensor([[77]], dtype=dtypes.int32, device="CPU").realize()
      self.assertEqual(_fast_host_int(t_i32), 77)
      # _HostArray passthrough
      ha = _HostArray(got, dtypes.uint32)
      np.testing.assert_array_equal(_fast_host_numpy(ha), got)

  def test_req_seq_and_zero_history_copy_on_decode(self):
    seq = _ReqSeq([10, 20, 30], [40, 50])
    self.assertEqual(len(seq), 5)
    self.assertEqual([seq[i] for i in range(5)], [10, 20, 30, 40, 50])
    self.assertEqual(seq[-1], 50)
    self.assertEqual(seq[1:4], [20, 30, 40])
    self.assertEqual(seq[0:2], [10, 20])
    self.assertEqual(seq[3:5], [40, 50])

    # Verify PageManager.version tracks mutations accurately
    pm = PageManager(num_pages=8, page_size=64, max_pages_per_seq=8)
    v0 = pm.version
    pm.allocate_for_range(0, 0, 10)
    self.assertGreater(pm.version, v0)
    v1 = pm.version
    pm.allocate_for_range(0, 0, 64)  # same page -> no mutation!
    self.assertEqual(pm.version, v1)
    pm.allocate_for_range(0, 0, 65)  # 2nd page -> mutation!
    self.assertGreater(pm.version, v1)
    v2 = pm.version
    pm.truncate_slot(0, 64)
    self.assertGreater(pm.version, v2)
    v3 = pm.version
    pm.free_slot(0)
    self.assertGreater(pm.version, v3)

  def test_gguf_packed_table_write_cache(self):
    with Context(DEV="CPU"):
      data = Tensor(np.arange(16 * 8, dtype=np.uint8), device="CPU").realize()
      pt = GGUFPackedTable((data, (16, 8), 0))
      r1 = Tensor.zeros(4, 2, 8, dtype=dtypes.uint8, device="CPU").realize()
      pt.rows = r1
      pt.write(0, [[1, 2], [3, 4]], 4)
      got1 = r1.numpy()
      np.testing.assert_array_equal(got1[0, 0], np.arange(8, 16, dtype=np.uint8))
      np.testing.assert_array_equal(got1[1, 1], np.arange(32, 40, dtype=np.uint8))
      # Reassigning pt.rows invalidates cached memoryview
      r2 = Tensor.zeros(4, 2, 8, dtype=dtypes.uint8, device="CPU").realize()
      pt.rows = r2
      pt.write(0, [[5, 6]], 4)
      np.testing.assert_array_equal(r2.numpy()[0, 0], np.arange(40, 48, dtype=np.uint8))

  def test_smart_pipe_overlap_cs_and_mid_decode_pacing(self):
    dummy_jit = TinyJit(lambda x, t, sp: x)
    jits = {1: dummy_jit, 64: dummy_jit, 256: dummy_jit, 512: dummy_jit, 1024: dummy_jit}
    c = Tensor.zeros(1, device="NULL").realize()
    r = LLMRunner(jits, {}, max_context=16384, caches=[c], pipe_stages=3,
                  pipe_stage_fxns=[lambda *a: a, lambda *a: a, lambda *a: a], prefill_chunk=2048)
    # Short/medium chunks <= 3072 prefer pipe_cs=256 (lower bubble, ~420ms 2x256 mid-decode chunk, ~1.8K+ PP2K)
    self.assertIsNone(r._pipe_overlap_cs(1024, 256))
    self.assertEqual(r._pipe_overlap_cs(1024, 512), 256)
    self.assertEqual(r._pipe_overlap_cs(1024, 554), 256)
    self.assertEqual(r._pipe_overlap_cs(1024, 2048), 256)
    self.assertEqual(r._pipe_overlap_cs(1024, 3072), 256)
    # Huge single-shot chunks > 3072 prefer pipe_cs=512
    self.assertEqual(r._pipe_overlap_cs(1024, 4096), 512)
    # Reloaded legacy --jit with ONLY 512 in _pipe_stage_jits falls back cleanly to 512
    r_legacy = LLMRunner(jits, {}, max_context=16384, caches=[c], pipe_stages=3,
                         pipe_stage_jits={512: [[dummy_jit, dummy_jit, dummy_jit]]}, prefill_chunk=2048)
    self.assertIsNone(r_legacy._pipe_overlap_cs(1024, 512))
    self.assertEqual(r_legacy._pipe_overlap_cs(1024, 1024), 512)
    # Smooth mid-decode pacing defaults for pipeline
    adapter = RunnerAdapter(r, ram_cache_bytes=0)
    self.assertEqual(adapter.decode_prefill_chunk, 2048)
    self.assertEqual(adapter.decode_burst, 16)
    self.assertTrue(adapter.supports_preemptible_prefill)

  def test_mtp_draft2_with_topk_cands_verify(self):
    with Context(DEV="CPU"):
      def _cands_for(tok_ids:list[int]) -> Tensor:
        rows = []
        for tid in tok_ids:
          v = np.array([10.0, 1.0, -3.4e38, -3.4e38], dtype=np.float32)
          idx = np.array([tid, (tid + 1) % 100, 0, 0], dtype=np.int32)
          rows.append(np.stack([v.view(np.uint32), idx.view(np.uint32)], axis=0))
        return Tensor(np.stack(rows, axis=0), dtype=dtypes.uint32, device="CPU").realize()

      d2_calls = [0]
      def _d2(toks, temp, sp, sp2):
        d2_calls[0] += 1
        return Tensor([[11, 22]], dtype=dtypes.int32, device="CPU").realize()
      def _ver3(toks, temp, sp):
        return _cands_for([11, 22, 33])
      def _noop(*a): return Tensor([[11]], dtype=dtypes.int32, device="CPU").realize()

      mtp = MTPBundle(
        max_draft=2,
        draft_jits={1: _noop, 2: _noop, 3: _noop},
        draft_chain_jit=_noop,
        verify_jits={2: lambda toks, temp, sp: _cands_for([11, 22]), 3: _ver3},
        rollback_jits={0: lambda: None, 1: lambda: None},
        sync_pending_jits={0: lambda: None, 1: lambda: None, 2: lambda: None},
        tok_dev="CPU",
        draft2_jits={1: _d2, 2: _d2, 3: _d2},
      )
      r = LLMRunner({1: TinyJit(lambda x, t, sp: x)}, {}, max_context=64, mtp=mtp)
      r._cached_tokens = [1, 2, 3]
      ctrl = _AdaptiveMTP(max_draft=2, enabled=False)
      step, n_acc, acc_d, depth = r.decode_mtp_step(4, 3, [1, 2, 3, 4], ctrl, 0, [], temperature=0.0)
      self.assertEqual(d2_calls[0], 1)
      self.assertEqual(depth, 2)
      self.assertEqual(n_acc, 2)
      self.assertEqual(acc_d, [11, 22])
      self.assertEqual(step, [11, 22, 33])
      self.assertEqual(r._cached_tokens, [1, 2, 3, 4, 11, 22])

  def test_prelink_cloned_jit_shares_scratch_pool(self):
    with Context(DEV="CPU"):
      c0 = Tensor.zeros(1, 8, dtype=dtypes.float32, device="CPU").realize()
      c1 = Tensor.zeros(1, 8, dtype=dtypes.float32, device="CPU").realize()
      pool: dict = {}
      def _fn(x:Tensor, cache=c0) -> Tensor:
        tmp = (x + 1.0).contiguous()
        return (tmp + cache).contiguous()
      j0 = TinyJit(_fn)
      j0._scratch_pool = pool
      inp = Tensor.ones(1, 8, dtype=dtypes.float32, device="CPU").realize()
      for _ in range(2): j0(inp)
      self.assertIsNotNone(j0._linked)
      pool_cnt_before = sum(len(v) for v in pool.values())
      j1 = _clone_jit(j0, buf_map={c0.uop.storage_base: c1.uop.storage_base}, scratch_pool=pool)
      self.assertIsNone(j1._linked)
      self.assertTrue(_prelink_jit(j1))
      self.assertIsNotNone(j1._linked)
      self.assertEqual(sum(len(v) for v in pool.values()), pool_cnt_before)
      # Execute pre-linked cloned JIT and verify distinct cache buffer c1 is used
      c1.assign(Tensor.full((1, 8), 5.0, dtype=dtypes.float32, device="CPU")).realize()
      out1 = j1(inp).numpy()
      np.testing.assert_allclose(out1, np.full((1, 8), 7.0, dtype=np.float32))

  def test_deferred_rollback_mtp_zero_per_step_rollback_and_lossless_parity(self):
    from tinygrad.llm.runner import _TailSeq, _fast_host_ints
    # 1. Verify _TailSeq O(1) view semantics
    ts = _TailSeq([10, 20, 30, 40], 3, [50, 60])
    self.assertEqual(len(ts), 5)
    self.assertEqual([ts[i] for i in range(5)], [10, 20, 30, 50, 60])
    self.assertEqual(ts[-1], 60)
    self.assertEqual(ts[1:4], [20, 30, 50])

    # 2. Verify deferred_rollback=True skips per-step rollback_jits and stays bit-exact with mtp=0
    with Context(DEV="CPU"):
      t0, t1 = Tensor([[42]], dtype=dtypes.int32, device="CPU").realize(), Tensor([[99]], dtype=dtypes.int32, device="CPU").realize()
      self.assertEqual(_fast_host_ints((t0, t1)), [42, 99])

      def _make_runner(with_mtp:bool, bias_seq:list[int]):
        st = Tensor([0], dtype=dtypes.int32, device="CPU").realize()
        sn = [Tensor([0], dtype=dtypes.int32, device="CPU").realize(), Tensor([0], dtype=dtypes.int32, device="CPU").realize()]
        rb_calls = [0]
        step_idx = [0]
        def _next_val(s:int, tok:int) -> int:
          return (s * 3 + tok + 7) % 97
        def _step(tokens:Tensor, temp:Tensor, sp:UOp) -> Tensor:
          t_arr = tokens.numpy().reshape(-1)
          cur = int(st.numpy()[0])
          for tok in t_arr: cur = _next_val(cur, int(tok))
          st.assign(Tensor([cur], dtype=dtypes.int32, device="CPU")).realize()
          return Tensor([[(cur + 1) % 50]], dtype=dtypes.int32, device="CPU").realize()
        if not with_mtp:
          return LLMRunner({1: _step}, {}, max_context=64, recurrent=True), rb_calls
        def _mk_d1(k:int):
          def _fn(tokens:Tensor, temp:Tensor, sp:UOp) -> Tensor:
            b = bias_seq[step_idx[0] % len(bias_seq)]
            return Tensor([[(int(st.numpy()[0]) + 1 + b) % 50]], dtype=dtypes.int32, device="CPU").realize()
          return _fn
        def _mk_d2(k:int):
          def _fn(tokens:Tensor, temp:Tensor, sp:UOp, sp2:UOp) -> tuple[Tensor, Tensor]:
            b = bias_seq[step_idx[0] % len(bias_seq)]
            step_idx[0] += 1
            t_in = int(tokens.numpy().reshape(-1)[-1])
            s0 = _next_val(int(st.numpy()[0]), t_in)
            d1_v = (s0 + 1 + (b & 1)) % 50
            s1 = _next_val(s0, d1_v)
            d2_v = (s1 + 1 + ((b >> 1) & 1)) % 50
            return (Tensor([[d1_v]], dtype=dtypes.int32, device="CPU").realize(),
                    Tensor([[d2_v]], dtype=dtypes.int32, device="CPU").realize())
          return _fn
        def _mk_ver(tv:int):
          def _fn(tokens:Tensor, temp:Tensor, sp:UOp, rec_slot:UOp) -> Tensor:
            rs = int(rec_slot.unbind()[1]) if isinstance(rec_slot, UOp) else int(rec_slot)
            cur = int((st if rs == 0 else sn[rs - 1]).numpy()[0])
            t_arr = tokens.numpy().reshape(-1)
            outs = []
            for j, tok in enumerate(t_arr):
              cur = _next_val(cur, int(tok))
              outs.append((cur + 1) % 50)
              if j < tv - 1: sn[j].assign(Tensor([cur], dtype=dtypes.int32, device="CPU")).realize()
              else: st.assign(Tensor([cur], dtype=dtypes.int32, device="CPU")).realize()
            return Tensor([outs], dtype=dtypes.int32, device="CPU").realize()
          return _fn
        def _mk_rb(slot:int):
          def _fn():
            rb_calls[0] += 1
            st.assign(sn[slot]).realize()
          return _fn
        def _mk_sp(slot:int):
          def _fn(): pass
          return _fn
        bundle = MTPBundle(
          2,
          {k: _mk_d1(k) for k in (1, 2, 3)},
          _mk_d1(1),
          {tv: _mk_ver(tv) for tv in (2, 3)},
          {s: _mk_rb(s) for s in (0, 1)},
          {s: _mk_sp(s) for s in (0, 1, 2)},
          "CPU",
          draft2_jits={k: _mk_d2(k) for k in (1, 2, 3)},
          deferred_rollback=True,
        )
        return LLMRunner({1: _step}, {}, max_context=64, recurrent=True, mtp=bundle), rb_calls

      # Bias sequence forces mix of n_acc=0, n_acc=1, n_acc=2!
      prompt = [3, 11, 5]
      r_ref, _ = _make_runner(False, [0])
      g_ref = r_ref.generate(list(prompt), checkpoint=False)
      ref_out = [next(g_ref) for _ in range(14)]
      g_ref.close()

      r_mtp, rb_calls = _make_runner(True, [1, 2, 0, 1, 0, 2, 1])
      with Context(MTP_ADAPTIVE=0):
        g_mtp = r_mtp.generate(list(prompt), checkpoint=False)
        mtp_out = [next(g_mtp) for _ in range(14)]
        # ZERO rollback_jits called during active MTP generation!
        self.assertEqual(rb_calls[0], 0)
        g_mtp.close()
      self.assertEqual(mtp_out, ref_out)
      # Follow-up non-MTP decode_one must see the flushed committed state and match ref!
      g_ref2 = r_ref.generate(list(prompt) + ref_out, checkpoint=False)
      next_ref = next(g_ref2); g_ref2.close()
      nxt_t = r_mtp.decode_one(mtp_out[-1], len(prompt) + len(mtp_out) - 1, list(prompt) + mtp_out)
      self.assertEqual(int(nxt_t.numpy().reshape(-1)[0]), next_ref)

  def test_gguf_packed_table_threaded_write_exact(self):
    with Context(DEV="CPU"):
      data = Tensor(np.arange(512 * 16, dtype=np.uint8) % 251, device="CPU").realize()
      pt = GGUFPackedTable((data, (512, 16), 0))
      ids = [[(i * 7 + h * 13) % 512 for h in range(4)] for i in range(160)]
      pt.write(10, ids, 200)
      got = pt.rows.numpy()
      src_np = data.numpy().reshape(512, 16)
      for i, row_ids in enumerate(ids):
        for h, idx in enumerate(row_ids):
          np.testing.assert_array_equal(got[10 + i, h], src_np[idx])

  def test_scheduler_preemptible_solo_prefill_yields_on_new_arrival(self):
    from tinygrad.llm.scheduler import Scheduler, Request, StepResult
    class _PreemptAdapter:
      max_context = 1024
      supports_preemptible_prefill = True
      def __init__(self):
        self.calls = []
        self.sched = None
      def attach(self, req): req.state = object(); return True
      def prefill(self, req, end, *, replay=False, should_yield=None):
        self.calls.append((req.ids[0], req.n, end, should_yield is not None))
        if should_yield is not None and req.n == 0 and end > 4:
          # Simulate another request arriving after first microbatch!
          self.sched.submit(Request([99, 98], max_tokens=1))
          assert should_yield() is True
          return StepResult(tokens=[], n=4)
        toks = [100] if end == req.prefill_target else []
        return StepResult(tokens=toks, n=end)
      def decode(self, reqs): return [StepResult(tokens=[101], n=r.n + 1) for r in reqs]
      def release(self, req, *, keep): pass
    ad = _PreemptAdapter()
    sched = Scheduler(ad, prefill_chunk=4, decode_prefill_chunk=4, decode_burst=2)
    ad.sched = sched
    r1 = Request([1] * 12, max_tokens=2)
    sched.submit(r1)
    while not sched.idle: sched.step()
    self.assertTrue(r1.done and r1.error is None)
    # First call requested unbroken end=12 with should_yield, yielded cleanly at 4, then short r2 (99) preempted!
    self.assertEqual(ad.calls[0], (1, 0, 12, True))
    self.assertEqual(ad.calls[1][0], 99)

  def test_probe_chat_template_caps_and_reasoning_effort_change_log(self):
    import io, contextlib, threading, jinja2
    from tinygrad.llm.serve import probe_chat_template_caps, LLMServer
    env = jinja2.Environment()
    env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
    tmpl = env.from_string(
      "{%- set re = reasoning_effort | default(none) -%}"
      "{%- if re is not none and re not in ('xhigh', 'high', 'low', 'off') -%}{{ raise_exception('bad') }}{%- endif -%}"
      "{%- set eff = re if re is not none else 'high' -%}"
      "Reasoning effort is set to {{ eff }}."
    )
    caps = probe_chat_template_caps(tmpl)
    self.assertEqual(caps["reasoning_effort_levels"], ["off", "low", "high", "xhigh"])
    self.assertEqual(caps["default_reasoning_effort"], "high")
    self.assertIn("medium", caps["reasoning_effort_rejected"])
    buf = io.StringIO()
    srv = object.__new__(LLMServer)
    srv._re_lock = threading.Lock()
    srv._last_reasoning_effort = "high"
    with contextlib.redirect_stderr(buf):
      srv.note_reasoning_effort("high")
      srv.note_reasoning_effort("xhigh")
      srv.note_reasoning_effort("xhigh")
      srv.note_reasoning_effort("low")
    out = buf.getvalue()
    self.assertEqual(out.count("reasoning_effort changed"), 2)
    self.assertIn("xhigh", out)
    self.assertIn("low", out)

if __name__ == "__main__":
  unittest.main()
