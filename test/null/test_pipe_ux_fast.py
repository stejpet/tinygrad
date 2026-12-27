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
    self.assertEqual(adapter.decode_prefill_chunk, 512)
    self.assertEqual(adapter.decode_burst, 8)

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

if __name__ == "__main__":
  unittest.main()
