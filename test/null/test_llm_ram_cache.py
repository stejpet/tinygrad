from __future__ import annotations
import array, json, os, tempfile, threading, time, unittest
from unittest.mock import patch
from tinygrad import Context, Device, Tensor, TinyJit, dtypes
from tinygrad.helpers import prod
from tinygrad.llm.gguf import ggml_data_to_tensor
from tinygrad.llm.kv_pool import KVCacheSliceSpec, PageManager, RamPrefixCache, RamPrefixEntry, coalesce_page_runs
from tinygrad.llm.runner import (
  LLMRunner, MTPBundle, RunnerAdapter, _estimate_ram_entry_bytes, _read_kv_slices, _write_kv_slices,
)
from tinygrad.llm.scheduler import Request as SchedulerRequest, Scheduler
from tinygrad.llm.serve import LLMServer, _detect_system_prefix_len
from tinygrad.llm.tokenizer import SimpleTokenizer
from slopkernels.models import qwen4 as qwen4_mod
from test.null.test_llm_parallel import _make_full_gfx900_qwen4_entries


def _mk_entry(tokens:list[int], size:int, *, media:tuple=(), n_pages:int=1, pinned:bool=False) -> RamPrefixEntry:
  return RamPrefixEntry(
    tokens=tuple(tokens), media_spans=media, n_pages=n_pages,
    kv_blobs=[[memoryview(bytearray(size))]], rec_blobs=[], nbytes=size, pinned=pinned,
  )


def _make_paged_stateful_cpu_runner(n_slots:int=2, num_pages:int=16, page_size:int=4, max_pages:int=8,
                                    max_context:int=32, recurrent:bool=True, with_mtp_slot0:bool=False,
                                    chunk_sizes:tuple[int, ...]=(4,)):
  """Builds a deterministic CPU LLMRunner with real paged KV + indexer buffers + optional recurrent state.
  Each step writes token-dependent values into the physical page for every position and computes output logits
  as a deterministic function of the KV page contents + recurrent state, so any KV/state corruption changes outputs!"""
  pm = PageManager(num_pages=num_pages, page_size=page_size, max_pages_per_seq=max_pages)
  pool_len = num_pages * page_size
  kp_div = 2
  pool_kp = num_pages * (page_size // kp_div)
  # Shared paged pools: kvs (2, 1, 2, pool_len, 4) int8, kv_scales (2, 1, 2, pool_len, 1) f16,
  # kgs (1, pool_len, 4) f16, kps (1, pool_kp, 4) f16
  shared_kvs = Tensor.zeros(2, 1, 2, pool_len, 4, dtype=dtypes.int8, device="CPU").realize()
  shared_scales = Tensor.zeros(2, 1, 2, pool_len, 1, dtype=dtypes.half, device="CPU").realize()
  shared_kgs = Tensor.zeros(1, pool_len, 4, dtype=dtypes.half, device="CPU").realize()
  shared_kps = Tensor.zeros(1, pool_kp, 4, dtype=dtypes.half, device="CPU").realize()
  kv_specs = [
    KVCacheSliceSpec(shared_kvs, seq_axis=3, elems_per_page=page_size),
    KVCacheSliceSpec(shared_scales, seq_axis=3, elems_per_page=page_size),
    KVCacheSliceSpec(shared_kgs, seq_axis=1, elems_per_page=page_size),
    KVCacheSliceSpec(shared_kps, seq_axis=1, elems_per_page=page_size // kp_div),
  ]

  bt_sync_calls: list[tuple[int, list[int]]] = []
  bt_invalidations: list[int] = [0]
  last_synced: list[tuple[int, tuple[int, ...]]|None] = [None]
  def _sync_slot_bt(slot:int, pages:list[int]) -> None:
    key = (slot, tuple(pages))
    if last_synced[0] == key: return
    last_synced[0] = key
    bt_sync_calls.append((slot, list(pages)))
  def _inv() -> None:
    last_synced[0] = None
    bt_invalidations[0] += 1
  _sync_slot_bt.invalidate = _inv  # type: ignore[attr-defined]

  prefill_ranges: list[tuple[int, int, int]] = []  # (slot, start, end)

  slot_runners: list[LLMRunner] = []
  for s in range(n_slots):
    rec_t = Tensor.zeros(1, 1, 4, dtype=dtypes.int32, device="CPU").realize()
    rec_states = [rec_t] if recurrent else None

    class _FakeSlotRunner(LLMRunner):
      pass

    def _dummy_jit(x, sp, temp):
      return Tensor([0], dtype=dtypes.int32, device="CPU").realize()

    mtp = None
    if with_mtp_slot0 and s == 0:
      dummy_j = TinyJit(_dummy_jit)
      mtp = MTPBundle(max_draft=1, draft_jits={0: dummy_j}, draft_chain_jit=None,
                      verify_jits={1: dummy_j}, sync_pending_jits={0: dummy_j}, rollback_jits={}, tok_dev="CPU")

    sr = _FakeSlotRunner(
      {cs: TinyJit(_dummy_jit) for cs in (1, *chunk_sizes)}, {}, max_context, recurrent=recurrent,
      caches=[shared_kvs, shared_scales, shared_kgs, shared_kps, *([rec_t] if recurrent else [])],
      recurrent_states=rec_states, mtp=mtp, page_manager=pm, max_pages=max_pages,
      sync_slot_bt_fn=_sync_slot_bt, slot_idx=s, prefill_chunk=max(chunk_sizes),
      kv_cache_specs=kv_specs,
    )

    def _apply_tokens(slot_id:int, r_t:Tensor, toks:list[int], sp:int, end:int, is_rec:bool) -> Tensor:
      pm.allocate_for_range(slot_id, 0, max(end, 1))
      tbl = pm.get_block_table(slot_id)
      _sync_slot_bt(slot_id, tbl)
      kv_mv = shared_kvs.uop.buffer._host_mv()
      sc_mv = shared_scales.uop.buffer._host_mv()
      kg_mv = shared_kgs.uop.buffer._host_mv()
      kp_mv = shared_kps.uop.buffer._host_mv()
      rec_mv = r_t.uop.buffer._host_mv().cast("i")
      assert kv_mv is not None and sc_mv is not None and kg_mv is not None and kp_mv is not None
      if sp == 0 and is_rec:
        for j in range(4): rec_mv[j] = 0
      # Write deterministic per-position bytes into paged KV/scales/kg/kp and update recurrent state
      for pos in range(sp, end):
        tok = int(toks[pos])
        lpg, off = pos // page_size, pos % page_size
        phys = tbl[lpg] * page_size + off
        # KVs: outer=4 (2*2), stride = pool_len * 4
        for o in range(4):
          base = o * pool_len * 4 + phys * 4
          for d in range(4):
            kv_mv[base + d] = (tok * 7 + pos * 13 + o * 3 + d) & 0x7F
          sc_base = o * pool_len * 2 + phys * 2
          sc_mv[sc_base] = (tok + pos + o) & 0xFF
          sc_mv[sc_base + 1] = ((tok * 3 + o) & 0x3F)
        kg_base = phys * 8
        for d in range(8): kg_mv[kg_base + d] = (tok * 5 + pos + d) & 0xFF
        p_idx = pos // kp_div
        kp_phys = tbl[lpg] * (page_size // kp_div) + (p_idx % (page_size // kp_div))
        for d in range(8): kp_mv[kp_phys * 8 + d] = (tok * 11 + p_idx + d) & 0xFF
        if is_rec:
          rec_mv[0] = (rec_mv[0] * 31 + tok + pos + 1) & 0x7FFFFFFF
          rec_mv[1] = (rec_mv[1] ^ (tok * 17 + pos)) & 0x7FFFFFFF
          rec_mv[2] = pos + 1
          rec_mv[3] = tok
      # Compute output token from ALL physical KV pages [0, end) + recurrent state!
      acc = 0
      for pos in range(end):
        lpg, off = pos // page_size, pos % page_size
        phys = tbl[lpg] * page_size + off
        acc = (acc * 131 + kv_mv[phys * 4] + kv_mv[pool_len * 4 + phys * 4 + 1] + kg_mv[phys * 8] + sc_mv[phys * 2]) & 0x7FFFFFFF
        if pos % kp_div == 0:
          kp_phys = tbl[lpg] * (page_size // kp_div) + ((pos // kp_div) % (page_size // kp_div))
          acc = (acc + kp_mv[kp_phys * 8]) & 0x7FFFFFFF
      if is_rec:
        acc = (acc ^ rec_mv[0] ^ (rec_mv[1] << 1) ^ rec_mv[2]) & 0x7FFFFFFF
      out_tok = 100 + (acc % 900)
      return Tensor([out_tok], dtype=dtypes.int32, device="CPU").realize()

    def _make_pf(slot_id:int, r_t:Tensor, is_rec:bool, runner_ref:LLMRunner):
      def _pf(tokens:list[int], start_pos:int, end:int, temperature:float=0.0, chunk_size:int|None=None) -> Tensor:
        prefill_ranges.append((slot_id, start_pos, end))
        runner_ref._ring_hwm = max(runner_ref._ring_hwm, end)
        out = _apply_tokens(slot_id, r_t, tokens, start_pos, end, is_rec)
        if is_rec: runner_ref._cached_tokens = list(tokens[:end])
        return out
      return _pf

    def _make_dec(slot_id:int, r_t:Tensor, is_rec:bool, runner_ref:LLMRunner):
      def _dec(token:int, start_pos:int, history:list[int], temperature:float=0.0) -> Tensor:
        runner_ref._ring_hwm = max(runner_ref._ring_hwm, start_pos + 1)
        toks = list(history[:start_pos]) + [token]
        out = _apply_tokens(slot_id, r_t, toks, start_pos, start_pos + 1, is_rec)
        if is_rec: runner_ref._cached_tokens = toks
        return out
      return _dec

    sr.prefill_range = _make_pf(s, rec_t, recurrent, sr)  # type: ignore[method-assign]
    sr.decode_one = _make_dec(s, rec_t, recurrent, sr)  # type: ignore[method-assign]
    slot_runners.append(sr)

  root = LLMRunner(
    slot_runners[0].jits, {}, max_context, recurrent=recurrent,
    slot_runners=slot_runners if n_slots > 1 else None,
    recurrent_states=slot_runners[0]._recurrent_states,
    caches=slot_runners[0]._cache_tensors,
    page_manager=pm, max_pages=max_pages, sync_slot_bt_fn=_sync_slot_bt,
    prefill_chunk=max(chunk_sizes), kv_cache_specs=kv_specs,
  )
  if n_slots == 1:
    root.prefill_range = slot_runners[0].prefill_range  # type: ignore[method-assign]
    root.decode_one = slot_runners[0].decode_one  # type: ignore[method-assign]
  return root, pm, kv_specs, prefill_ranges, bt_sync_calls, bt_invalidations


class TestRamPrefixCacheCore(unittest.TestCase):
  def test_no_numpy_in_stdlib_llm_modules(self):
    for rel in ("tinygrad/llm/kv_pool.py", "tinygrad/llm/scheduler.py", "tinygrad/llm/serve.py", "tinygrad/llm/cli.py"):
      with open(rel, encoding="utf-8") as f: txt = f.read()
      self.assertNotIn("import numpy", txt, f"{rel} must not import numpy")
      self.assertNotIn("from numpy", txt, f"{rel} must not import numpy")

  def test_coalesce_page_runs(self):
    self.assertEqual(coalesce_page_runs([]), [])
    self.assertEqual(coalesce_page_runs([7]), [(7, 1, 0)])
    self.assertEqual(coalesce_page_runs([0, 1, 2, 3]), [(0, 4, 0)])
    self.assertEqual(coalesce_page_runs([5, 6, 7, 2, 3, 9]), [(5, 3, 0), (2, 2, 3), (9, 1, 5)])
    self.assertEqual(coalesce_page_runs([3, 2, 1]), [(3, 1, 0), (2, 1, 1), (1, 1, 2)])

  def test_lru_eviction_budget_and_oversize_rejection(self):
    c_off = RamPrefixCache(0)
    self.assertFalse(c_off.enabled)
    self.assertFalse(c_off.put(_mk_entry([1, 2], 100)))
    self.assertEqual(c_off.num_entries, 0)

    cache = RamPrefixCache(max_bytes=250)
    self.assertTrue(cache.put(_mk_entry([1, 2], 100)))
    self.assertTrue(cache.put(_mk_entry([3, 4], 100)))
    self.assertEqual(cache.total_bytes, 200)
    self.assertEqual(cache.num_entries, 2)

    # Touch [1, 2] so [3, 4] becomes LRU
    self.assertTrue(cache.touch([1, 2]))
    # Insert [5, 6] (100B) -> must evict [3, 4], keep [1, 2]
    self.assertTrue(cache.put(_mk_entry([5, 6], 100)))
    self.assertEqual(cache.total_bytes, 200)
    self.assertTrue(cache.contains([1, 2]))
    self.assertFalse(cache.contains([3, 4]))
    self.assertTrue(cache.contains([5, 6]))
    self.assertEqual(cache.evictions, 1)

    # Oversized entry (> max_bytes) must be rejected WITHOUT evicting existing entries!
    self.assertFalse(cache.put(_mk_entry([9, 9], 251)))
    self.assertEqual(cache.skipped_oversize, 1)
    self.assertEqual(cache.num_entries, 2)
    self.assertTrue(cache.contains([1, 2]))
    self.assertTrue(cache.contains([5, 6]))

  def test_pinned_priority_eviction(self):
    cache = RamPrefixCache(max_bytes=300)
    self.assertTrue(cache.put(_mk_entry([1, 2, 3], 150, pinned=True)))
    self.assertTrue(cache.put(_mk_entry([4, 5], 100, pinned=False)))
    # Adding unpinned 100B evicts unpinned [4, 5], keeping pinned [1, 2, 3]
    self.assertTrue(cache.put(_mk_entry([6, 7], 100, pinned=False)))
    self.assertTrue(cache.contains([1, 2, 3]))
    self.assertFalse(cache.contains([4, 5]))
    self.assertTrue(cache.contains([6, 7]))
    # Unpinned 200B cannot evict pinned 150B (150 + 200 > 300) -> rejected cleanly
    self.assertFalse(cache.put(_mk_entry([8, 9], 200, pinned=False)))
    self.assertTrue(cache.contains([1, 2, 3]))
    # New pinned 200B CAN evict older pinned entry (allow_pinned=True)
    self.assertTrue(cache.put(_mk_entry([10, 11], 200, pinned=True)))

    # Disk-persisted pinned entries (preloaded system prompts) CAN be evicted LRU-first for a large live conversation,
    # keeping MRU active system prompts resident!
    c2 = RamPrefixCache(max_bytes=300)
    stale_sys = RamPrefixEntry((1, 2), (), 1, [[memoryview(bytearray(100))]], [], 100, pinned=True, persisted=True)
    active_sys = RamPrefixEntry((3, 4), (), 1, [[memoryview(bytearray(100))]], [], 100, pinned=True, persisted=True)
    self.assertTrue(c2.put(stale_sys))
    self.assertTrue(c2.put(active_sys))
    c2.touch((3, 4))  # active_sys is MRU; stale_sys is LRU
    big_live_conv = _mk_entry([9, 9, 9], 200, pinned=False)
    self.assertTrue(c2.put(big_live_conv))
    self.assertFalse(c2.contains([1, 2]))  # stale disk-backed prompt evicted
    self.assertTrue(c2.contains([3, 4]))   # active MRU prompt preserved!
    self.assertTrue(c2.contains([9, 9, 9]))
    self.assertFalse(cache.contains([1, 2, 3]))
    self.assertTrue(cache.contains([10, 11]))

  def test_prefix_matching_recurrent_vs_non_recurrent(self):
    cache = RamPrefixCache(max_bytes=1024)
    cache.put(_mk_entry([10, 20, 30, 40], 64))
    cache.put(_mk_entry([10, 20], 32))

    # Recurrent: ONLY exact full entry match with len(entry) <= limit is valid!
    e, n = cache.find_longest_match([10, 20, 30, 40, 50], max_len=4, recurrent=True)
    self.assertIsNotNone(e)
    self.assertEqual(n, 4)
    # Limit = 3 cannot match [10,20,30,40] (cannot roll back GDN state!), falls back to [10, 20]
    e2, n2 = cache.find_longest_match([10, 20, 30, 40], max_len=3, recurrent=True)
    self.assertIsNotNone(e2)
    self.assertEqual(n2, 2)
    # Partial match on [10, 99, 99] fails completely for recurrent
    e3, n3 = cache.find_longest_match([10, 99, 99], max_len=2, recurrent=True)
    self.assertIsNone(e3)
    self.assertEqual(n3, 0)

    # Non-recurrent: partial prefix match IS valid!
    e4, n4 = cache.find_longest_match([10, 20, 30, 99], max_len=3, recurrent=False)
    self.assertIsNotNone(e4)
    self.assertEqual(n4, 3)

    # Media span clamping for non-recurrent
    cache.clear()
    cache.put(_mk_entry([1, 2, 3, 4, 5], 64, media=((2, 1, 1, "shaA"),)))
    em, nm = cache.find_longest_match([1, 2, 3, 4, 5, 6], ((2, 1, 1, "shaB"),), max_len=5, recurrent=False)
    self.assertIsNotNone(em)
    self.assertEqual(nm, 2)
    # Recurrent rejects mismatched media
    em_r, nm_r = cache.find_longest_match([1, 2, 3, 4, 5, 6], ((2, 1, 1, "shaB"),), max_len=5, recurrent=True)
    self.assertIsNone(em_r)
    self.assertEqual(nm_r, 0)


class TestKVSliceTransfers(unittest.TestCase):
  def test_paged_d2h_h2d_remapping_and_sync(self):
    with Context(DEV="CPU"):
      num_pages, page_size, kp_div = 10, 4, 2
      kvs = Tensor.zeros(2, 1, 2, num_pages * page_size, 4, dtype=dtypes.int8, device="CPU").realize()
      scales = Tensor.zeros(2, 1, 2, num_pages * page_size, 1, dtype=dtypes.half, device="CPU").realize()
      kgs = Tensor.zeros(1, num_pages * page_size, 4, dtype=dtypes.half, device="CPU").realize()
      kps = Tensor.zeros(1, num_pages * (page_size // kp_div), 4, dtype=dtypes.half, device="CPU").realize()
      specs = [
        KVCacheSliceSpec(kvs, 3, page_size),
        KVCacheSliceSpec(scales, 3, page_size),
        KVCacheSliceSpec(kgs, 1, page_size),
        KVCacheSliceSpec(kps, 1, page_size // kp_div),
      ]
      # Fill entire pools with deterministic unique bytes
      for idx, sp in enumerate(specs):
        mv = sp.tensor.uop.buffer._host_mv()
        for i in range(len(mv)): mv[i] = ((i * 7 + idx * 31 + 5) & 0xFF)
      src_pages = [0, 1, 3]
      dst_pages = [5, 2, 7]
      # Estimate exact bytes: only 3 pages out of 10!
      est = _estimate_ram_entry_bytes(specs, [], n_tokens=11, n_pages=len(src_pages))
      full_pool_bytes = sum(sp.tensor.uop.buffer.nbytes for sp in specs)
      self.assertEqual(est * num_pages, full_pool_bytes * len(src_pages))

      # Verify Device["CPU"].synchronize() is called before D2H and after H2D
      sync_calls = 0
      orig_sync = Device["CPU"].synchronize
      def _counting_sync():
        nonlocal sync_calls
        sync_calls += 1
        return orig_sync()

      with patch.object(Device["CPU"], "synchronize", side_effect=_counting_sync):
        blobs, nbytes = _read_kv_slices(specs, n_tokens=11, pages=src_pages)
        self.assertEqual(nbytes, est)
        self.assertGreaterEqual(sync_calls, 1)
        before_write_syncs = sync_calls

        # Snapshot original source pages, then zero the entire pool and restore into remapped dst_pages!
        src_ref = [bytes(sp.tensor.uop.buffer._host_mv()) for sp in specs]
        for sp in specs:
          mv = sp.tensor.uop.buffer._host_mv()
          mv[:] = bytes(len(mv))

        _write_kv_slices(specs, blobs, entry_tokens=11, entry_pages=len(src_pages), restore_tokens=11, dst_pages=dst_pages)
        self.assertGreaterEqual(sync_calls, before_write_syncs + 2)

      # Verify every single byte of every remapped page matches src_pages bit-for-bit, and untouched pages remain 0!
      for sp, ref in zip(specs, src_ref):
        b = sp.tensor.uop.buffer
        mv = b._host_mv()
        shape = tuple(int(x) for x in sp.tensor.shape)
        inner = prod(shape[sp.seq_axis + 1:]) * sp.tensor.dtype.itemsize
        stride = shape[sp.seq_axis] * inner
        outer = b.nbytes // stride
        pb = sp.elems_per_page * inner
        for o in range(outer):
          for lpg, (spg, dpg) in enumerate(zip(src_pages, dst_pages)):
            self.assertEqual(bytes(mv[o * stride + dpg * pb:o * stride + (dpg + 1) * pb]),
                             ref[o * stride + spg * pb:o * stride + (spg + 1) * pb])
          for pg in range(num_pages):
            if pg not in dst_pages:
              self.assertEqual(bytes(mv[o * stride + pg * pb:o * stride + (pg + 1) * pb]), bytes(pb))

  def test_non_host_mv_view_copy_from_path_and_non_paged_slices(self):
    """Exercises the AMD-VRAM `Buffer.view + NPY copy_from` path directly (by masking _host_mv -> None) on non-paged & paged specs."""
    with Context(DEV="CPU"):
      kvs = Tensor.zeros(2, 1, 2, 16, 4, dtype=dtypes.int8, device="CPU").realize()
      kps = Tensor.zeros(1, 4, 4, dtype=dtypes.half, device="CPU").realize()
      specs = [KVCacheSliceSpec(kvs, 3, 0, 1), KVCacheSliceSpec(kps, 1, 0, 4)]
      for idx, sp in enumerate(specs):
        mv = sp.tensor.uop.buffer._host_mv()
        for i in range(len(mv)): mv[i] = ((i * 11 + idx * 19 + 3) & 0xFF)
      ref_kv = bytes(kvs.uop.buffer._host_mv())
      ref_kp = bytes(kps.uop.buffer._host_mv())

      # Save 6 tokens (kvs: 6/16 positions, kps: ceil(6/4)=2/4 pools) via Buffer.view + copy_from path!
      with patch.object(type(kvs.uop.buffer), "_host_mv", return_value=None):
        blobs, nbytes = _read_kv_slices(specs, n_tokens=6, pages=[])
      self.assertEqual(nbytes, 4 * 6 * 4 + 1 * 2 * 8)

      # Zero both buffers, then restore only partial 4 tokens (kps: ceil(4/4)=1 pool) via Buffer.view + copy_from!
      kvs.uop.buffer._host_mv()[:] = bytes(kvs.uop.buffer.nbytes)
      kps.uop.buffer._host_mv()[:] = bytes(kps.uop.buffer.nbytes)
      with patch.object(type(kvs.uop.buffer), "_host_mv", return_value=None):
        _write_kv_slices(specs, blobs, entry_tokens=6, entry_pages=0, restore_tokens=4, dst_pages=[])

      # First 4 positions of each outer slice of kvs match ref_kv; remaining 12 stay 0!
      mv_kv = kvs.uop.buffer._host_mv()
      for o in range(4):
        self.assertEqual(bytes(mv_kv[o * 64:o * 64 + 16]), ref_kv[o * 64:o * 64 + 16])
        self.assertEqual(bytes(mv_kv[o * 64 + 16:(o + 1) * 64]), bytes(48))
      # First 1 pool of kps matches ref_kp; remaining 3 stay 0!
      mv_kp = kps.uop.buffer._host_mv()
      self.assertEqual(bytes(mv_kp[:8]), ref_kp[:8])
      self.assertEqual(bytes(mv_kp[8:]), bytes(24))


class TestRunnerAdapterRamCacheE2E(unittest.TestCase):
  def _run_req(self, sched:Scheduler, req:SchedulerRequest) -> list[int]:
    sched.submit(req)
    while not sched.idle: sched.step()
    self.assertIsNone(req.error)
    return list(req.generated)

  def test_n_slots2_evict_A_to_ram_and_followup_bit_exact_hit(self):
    with Context(DEV="CPU"):
      # Reference standalone run of A_followup from scratch
      ref_runner, _, _, _, _, _ = _make_paged_stateful_cpu_runner(n_slots=1, num_pages=16, page_size=4, max_pages=8, max_context=64)
      ref_sched = Scheduler(RunnerAdapter(ref_runner, ram_cache_bytes=0), prefill_chunk=4)

      A = [1, 2, 3, 4, 5, 6]
      B = [20, 21, 22, 23, 24]
      C = [40, 41, 42, 43, 44, 45]

      runner, pm, _, pf_ranges, bt_syncs, bt_invs = _make_paged_stateful_cpu_runner(
        n_slots=2, num_pages=16, page_size=4, max_pages=8, max_context=64, with_mtp_slot0=False)
      adapter = RunnerAdapter(runner, ram_cache_bytes=1024 * 1024)
      sched = Scheduler(adapter, prefill_chunk=4)

      # Turn 1: Run A -> lands on slot 0
      req_a = SchedulerRequest(A, max_tokens=2)
      out_a = self._run_req(sched, req_a)
      A_full = A + out_a  # committed length = len(A) + len(out_a) - 1 (last emitted not fed yet? Wait: decode feeds out_a[0], produces out_a[1], committed = len(A)+1)
      # Wait: after max_tokens=2: prefill(len(A)) emits out_a[0] (n=len(A)); decode(out_a[0]) emits out_a[1] (n=len(A)+1)!
      committed_a = A + out_a[:1]
      self.assertEqual(runner.slot_runners[0]._cached_tokens, committed_a)

      # Turn 2: Run B -> prefers empty slot 1 so A stays hot in VRAM on slot 0 (no needless eviction!)
      req_b = SchedulerRequest(B, max_tokens=2)
      self._run_req(sched, req_b)
      self.assertEqual(runner.slot_runners[0]._cached_tokens, committed_a)

      # Turn 3: Run C -> both slots occupied, so slot 0 (A) is evicted and offloaded to RAM!
      req_c = SchedulerRequest(C, max_tokens=2)
      self._run_req(sched, req_c)
      self.assertGreaterEqual(adapter.ram_cache_saves, 1)
      self.assertTrue(adapter.ram_cache.contains(committed_a))
      self.assertFalse(any(sr._cached_tokens == committed_a for sr in runner.slot_runners))

      # Now send follow-up for A: committed_a + [77, 88, 99]
      A_followup = committed_a + [77, 88, 99]
      expected_out = self._run_req(ref_sched, SchedulerRequest(A_followup, max_tokens=3))

      # Even if the target slot has an MTPBundle attached, RAM restore must keep mtp_ready=False (blk.40 KV not cached).
      dummy_j = TinyJit(lambda x, sp, temp: Tensor([0], dtype=dtypes.int32, device="CPU").realize())
      dummy_mtp = MTPBundle(max_draft=1, draft_jits={0: dummy_j}, draft_chain_jit=None,
                            verify_jits={1: dummy_j}, sync_pending_jits={0: dummy_j}, rollback_jits={}, tok_dev="CPU")
      for sr_x in runner.slot_runners: sr_x.mtp = dummy_mtp
      adapter._slot_mtp_valid = [True] * runner.n_slots

      pf_before = len(pf_ranges)
      inv_before = bt_invs[0]
      req_a2 = SchedulerRequest(A_followup, max_tokens=3)
      req_a2.cached_tokens = 0  # type: ignore[attr-defined]
      # Attach & step manually first step to inspect lease.mtp_ready
      sched.submit(req_a2)
      sched.step()
      self.assertEqual(adapter.ram_cache_hits, 1)
      self.assertEqual(req_a2.cached_tokens, len(committed_a))  # type: ignore[attr-defined]
      self.assertFalse(req_a2.state.mtp_ready)
      self.assertGreater(bt_invs[0], inv_before)
      while not sched.idle: sched.step()
      self.assertIsNone(req_a2.error)

      # Verify ZERO re-prefill of A's prefix!
      new_pfs = pf_ranges[pf_before:]
      self.assertTrue(len(new_pfs) >= 1)
      self.assertEqual(new_pfs[0][1], len(committed_a))
      self.assertEqual(new_pfs[-1][2], len(A_followup))
      # Verify bit-exact output parity with fresh continuous run!
      self.assertEqual(req_a2.generated, expected_out)

  def test_tight_pool_evict_idle_pages_offloads_to_ram(self):
    """When _evict_idle_pages frees an idle slot due to tight KV page pool, its state is saved to RAM and later hit."""
    with Context(DEV="CPU"):
      # Tight pool: only 4 pages total (page_size=4 -> 16 tokens max across all slots)
      runner, pm, _, pf_ranges, _, _ = _make_paged_stateful_cpu_runner(n_slots=2, num_pages=4, page_size=4, max_pages=4, max_context=32)
      adapter = RunnerAdapter(runner, ram_cache_bytes=1024 * 1024)
      sched = Scheduler(adapter, prefill_chunk=4)

      # Req A on slot 0 (8 tokens -> 2 pages), Req B concurrent? No, sequentially:
      # Put A on slot 0 (2 pages), hold slot 0 active while B runs on slot 1 (1 page), finish both -> both slots cached!
      rA = SchedulerRequest([1, 2, 3, 4, 5, 6, 7, 8], max_tokens=1)
      rB = SchedulerRequest([50, 51, 52, 53], max_tokens=1)
      sched.submit(rA); sched.submit(rB)
      while not sched.idle: sched.step()
      self.assertEqual(pm.num_used_pages, 3)  # slot 0 has 2 pages, slot 1 has 1 page

      # Req C needs 3 pages (12 tokens) -> slot 0 overwritten (2 pages freed -> 3 free total), still enough for 3 pages;
      # actually test 4 pages: C needs 4 pages (16 tokens) -> MUST evict idle slot 1 via _evict_idle_pages too!
      rC = SchedulerRequest(list(range(100, 116)), max_tokens=1)
      self._run_req(sched, rC)
      self.assertTrue(adapter.ram_cache.contains([1, 2, 3, 4, 5, 6, 7, 8]))
      self.assertTrue(adapter.ram_cache.contains([50, 51, 52, 53]))

      # Follow-up on B hits RAM!
      pf_before = len(pf_ranges)
      rB2 = SchedulerRequest([50, 51, 52, 53, 54], max_tokens=1)
      rB2.cached_tokens = 0  # type: ignore[attr-defined]
      self._run_req(sched, rB2)
      self.assertEqual(adapter.ram_cache_hits, 1)
      self.assertEqual(rB2.cached_tokens, 4)  # type: ignore[attr-defined]
      self.assertEqual(pf_ranges[pf_before][1], 4)

  def test_non_recurrent_partial_prefix_ram_hit(self):
    with Context(DEV="CPU"):
      ref_runner, _, _, _, _, _ = _make_paged_stateful_cpu_runner(n_slots=1, num_pages=16, page_size=4, max_pages=8, max_context=64, recurrent=False)
      ref_sched = Scheduler(RunnerAdapter(ref_runner, ram_cache_bytes=0), prefill_chunk=4)

      runner, _, _, pf_ranges, _, _ = _make_paged_stateful_cpu_runner(n_slots=1, num_pages=16, page_size=4, max_pages=8, max_context=64, recurrent=False)
      adapter = RunnerAdapter(runner, ram_cache_bytes=1024 * 1024)
      sched = Scheduler(adapter, prefill_chunk=4)

      A = [1, 2, 3, 4, 5, 6, 7, 8]
      B = [90, 91, 92, 93]
      self._run_req(sched, SchedulerRequest(A, max_tokens=1))
      self._run_req(sched, SchedulerRequest(B, max_tokens=1))  # offloads A to RAM
      self.assertTrue(adapter.ram_cache.contains(A))

      # Partial prefix match on A[:6] + [77, 88]
      A_branch = A[:6] + [77, 88]
      expected = self._run_req(ref_sched, SchedulerRequest(A_branch, max_tokens=2))
      pf_before = len(pf_ranges)
      req = SchedulerRequest(A_branch, max_tokens=2)
      req.cached_tokens = 0  # type: ignore[attr-defined]
      out = self._run_req(sched, req)
      self.assertEqual(adapter.ram_cache_hits, 1)
      self.assertEqual(req.cached_tokens, 6)  # type: ignore[attr-defined]
      self.assertEqual(pf_ranges[pf_before][1], 6)
      self.assertEqual(out, expected)


class TestCrossSlotSystemPromptSharing(unittest.TestCase):
  def test_opencode_cross_slot_system_prompt_sharing_while_slot0_active(self):
    """Session 1 prefills [SYS (300 toks) + USER_1] on slot 0 -> lands at 300 -> pins SYS in RAM ->
    while Session 1 is STILL ACTIVE on slot 0, Session 2 arrives with [SYS + USER_2] on slot 1 ->
    hits RAM (cached_tokens=300, prefills ONLY USER_2), disjoint physical pages, bit-exact outputs!"""
    with Context(DEV="CPU"):
      SYS = [10 + (i % 50) for i in range(300)]
      USER_1 = [201, 202, 203, 204, 205, 206]
      USER_2 = [301, 302, 303, 304, 305]

      # Reference standalone outputs for Session 1 and Session 2
      ref1, _, _, _, _, _ = _make_paged_stateful_cpu_runner(n_slots=1, num_pages=64, page_size=16, max_pages=32, max_context=512, chunk_sizes=(128,))
      s_ref1 = Scheduler(RunnerAdapter(ref1, ram_cache_bytes=0), prefill_chunk=128)
      r_ref1 = SchedulerRequest(SYS + USER_1, max_tokens=3)
      s_ref1.submit(r_ref1)
      while not s_ref1.idle: s_ref1.step()

      ref2, _, _, _, _, _ = _make_paged_stateful_cpu_runner(n_slots=1, num_pages=64, page_size=16, max_pages=32, max_context=512, chunk_sizes=(128,))
      s_ref2 = Scheduler(RunnerAdapter(ref2, ram_cache_bytes=0), prefill_chunk=128)
      r_ref2 = SchedulerRequest(SYS + USER_2, max_tokens=3)
      s_ref2.submit(r_ref2)
      while not s_ref2.idle: s_ref2.step()

      # Parallel n_slots=2 with RAM cache enabled
      runner, pm, _, pf_ranges, _, _ = _make_paged_stateful_cpu_runner(
        n_slots=2, num_pages=64, page_size=16, max_pages=32, max_context=512, chunk_sizes=(128,))
      adapter = RunnerAdapter(runner, ram_cache_bytes=4 * 1024 * 1024)
      sched = Scheduler(adapter, prefill_chunk=128)

      # Submit Session 1 with system_prefix_len=300
      sess1 = SchedulerRequest(SYS + USER_1, max_tokens=3, system_prefix_len=300)
      sess1.cached_tokens = 0  # type: ignore[attr-defined]
      sched.submit(sess1)

      # Step until Session 1 crosses 300 (chunks: 0->128, 128->256, 256->300 [clamped!], then 300->306)
      while sess1.n < 300:
        sched.step()
      self.assertEqual(sess1.n, 300)
      self.assertEqual(adapter.ram_cache_saves, 1)
      self.assertTrue(adapter.ram_cache.contains(SYS))
      self.assertTrue(adapter.ram_cache._entries[(tuple(SYS), ())].pinned)
      # Session 1 is STILL ACTIVE on slot 0!
      self.assertIn(0, adapter.active)
      self.assertFalse(sess1.done)

      # Advance 1 step so Session 1 finishes USER_1 prefill and enters decode (STILL ACTIVE on slot 0!)
      sched.step()
      self.assertEqual(sess1.n, 306)
      self.assertIn(0, adapter.active)
      self.assertFalse(sess1.done)

      # While Session 1 is STILL ACTIVE on slot 0, Session 2 arrives with [SYS + USER_2]!
      pf_before_s2 = len(pf_ranges)
      sess2 = SchedulerRequest(SYS + USER_2, max_tokens=3, system_prefix_len=300)
      sess2.cached_tokens = 0  # type: ignore[attr-defined]
      sched.submit(sess2)
      sched.step()  # admits sess2 onto slot 1 via RAM hit!

      self.assertIn(0, adapter.active)
      self.assertIn(1, adapter.active)
      self.assertEqual(adapter.ram_cache_hits, 1)
      self.assertEqual(sess2.cached_tokens, 300)  # type: ignore[attr-defined]
      # Verify ZERO physical page aliasing between slot 0 and slot 1!
      p0 = set(pm.get_block_table(0))
      p1 = set(pm.get_block_table(1))
      self.assertTrue(len(p0) > 0 and len(p1) > 0)
      self.assertEqual(p0 & p1, set())

      # Finish both sessions concurrently
      while not sched.idle: sched.step()
      self.assertIsNone(sess1.error)
      self.assertIsNone(sess2.error)
      # Verify Session 2 ONLY prefilled USER_2 ([300, 305))!
      s2_pfs = [x for x in pf_ranges[pf_before_s2:] if x[0] == 1]
      self.assertEqual(s2_pfs, [(1, 300, 305)])
      # Verify BOTH Session 1 and Session 2 match standalone reference bit-for-bit!
      self.assertEqual(sess1.generated, r_ref1.generated)
      self.assertEqual(sess2.generated, r_ref2.generated)

  def test_detect_system_prefix_len_chatml_and_tools(self):
    class _FakeTok:
      def encode(self, s:str) -> list[int]:
        return [ord(c) for c in s]
    class _ChatMLTmpl:
      def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        out = ""
        for m in messages:
          role = m["role"]
          content = m.get("content", "")
          if role == "system" and tools: content += "\n# Tools\n" + json.dumps(tools)
          out += f"<|im_start|>{role}\n{content}<|im_end|>\n"
        if not any(m["role"] == "system" for m in messages) and tools:
          out = f"<|im_start|>system\n# Tools\n{json.dumps(tools)}<|im_end|>\n" + out
        if add_generation_prompt: out += "<|im_start|>assistant\n"
        return out

    tok, tmpl = _FakeTok(), _ChatMLTmpl()
    sys_msg = {"role": "system", "content": "X" * 300}
    usr_msg = {"role": "user", "content": "hello"}
    rendered = tmpl.render([sys_msg, usr_msg], tools=None, add_generation_prompt=True)
    ids = tok.encode(rendered)
    spl = _detect_system_prefix_len(rendered, ids, [sys_msg, usr_msg], None, tmpl, tok, {})
    expected_sys = f"<|im_start|>system\n{'X' * 300}<|im_end|>\n"
    self.assertEqual(spl, len(expected_sys))
    self.assertEqual(ids[:spl], tok.encode(expected_sys))

    # Short system prompt (< 256 tokens) returns 0
    short_sys = {"role": "system", "content": "hi"}
    r_short = tmpl.render([short_sys, usr_msg], tools=None, add_generation_prompt=True)
    self.assertEqual(_detect_system_prefix_len(r_short, tok.encode(r_short), [short_sys, usr_msg], None, tmpl, tok, {}), 0)

    # Tools-only synthesized ChatML system block (no explicit system message) detected via delimiter fallback!
    big_tools = [{"type": "function", "function": {"name": "read_file", "description": "D" * 300}}]
    r_tools = tmpl.render([usr_msg], tools=big_tools, add_generation_prompt=True)
    ids_t = tok.encode(r_tools)
    spl_t = _detect_system_prefix_len(r_tools, ids_t, [usr_msg], big_tools, tmpl, tok, {})
    self.assertGreaterEqual(spl_t, 256)
    self.assertEqual(ids_t[:spl_t], tok.encode(r_tools[:spl_t]))
    self.assertTrue(r_tools[:spl_t].endswith("<|im_end|>\n"))

  def test_http_server_props_and_ram_cache_e2e(self):
    import requests as req_lib
    with Context(DEV="CPU"):
      runner, _, _, _, _, _ = _make_paged_stateful_cpu_runner(n_slots=2, num_pages=64, page_size=16, max_pages=32, max_context=512, chunk_sizes=(128,))
      class _ByteTok:
        eos_id, bos_id = 0, None
        _special_tokens: dict[str, int] = {}
        def encode(self, s:str) -> list[int]: return [max(1, ord(c)) for c in s]
        def decode(self, toks:list[int]) -> str: return "".join(chr(max(32, min(126, t))) for t in toks)
        def is_end(self, tid:int) -> bool: return tid == 0
        def stream_decoder(self): return lambda tid=None: "" if tid is None else self.decode([tid])
      class _Tmpl:
        def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
          s = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
          return s + ("<|im_start|>assistant\n" if add_generation_prompt else "")

      srv = LLMServer(("127.0.0.1", 0), runner, "ram-test", _ByteTok(), _Tmpl(), n_slots=2, prefill_chunk=128, cache_ram_mb=4)
      port = srv.server_address[1]
      th = threading.Thread(target=srv.serve_forever, daemon=True)
      th.start()
      try:
        base = f"http://127.0.0.1:{port}"
        props = req_lib.get(f"{base}/props", timeout=5).json()
        self.assertIn("ram_cache", props)
        self.assertEqual(props["ram_cache"]["ram_cache_max_bytes"], 4 * 1024 * 1024)

        sys_text = "S" * 280
        r1 = req_lib.post(f"{base}/v1/chat/completions", json={
          "messages": [{"role": "system", "content": sys_text}, {"role": "user", "content": "first"}],
          "max_tokens": 2,
        }, timeout=10).json()
        self.assertIn("choices", r1)

        r2 = req_lib.post(f"{base}/v1/chat/completions", json={
          "messages": [{"role": "system", "content": sys_text}, {"role": "user", "content": "second"}],
          "max_tokens": 2,
        }, timeout=10).json()
        self.assertIn("choices", r2)
        # Second request with different user prompt must hit the cached system prompt in RAM!
        self.assertGreaterEqual(r2["timings"]["cache_n"], 280)
        props2 = req_lib.get(f"{base}/props", timeout=5).json()
        self.assertGreaterEqual(props2["ram_cache"]["ram_cache_saves"], 1)
        self.assertGreaterEqual(props2["ram_cache"]["ram_cache_hits"], 1)
      finally:
        srv.shutdown()
        th.join(5)
        srv.server_close()


class TestQwen4RamCacheNullGfx900(unittest.TestCase):
  def test_qwen4_b2b_pipeline_and_jit_roundtrip_ram_cache_specs(self):
    """Verifies Qwen4 B2b (shard=3, n_slots=4, mtp=2, paged KV), sharded non-paged (shard=2), Pipeline (2 devs),
    and JIT reload wire compact kv_cache_specs and offload/restore cleanly on DEV=NULL:HIP:gfx900."""
    from tinygrad.llm.cli import export_llm_jit, load_llm_jit
    from tinygrad.llm.model import load_gguf_weights

    with Context(DEV="NULL:HIP:gfx900", SLOP=2, KV_Q8=1, TOPK_SAMPLE=1), patch("tinygrad.llm.ops.amd_target", return_value=(9, 0, 0)):
      # 1. Real B2b: shard=3, parallel=4, mtp=2, paged KV (n_kv=2 not divisible by 3 -> attn_sh=False -> KV_Q8 paged!)
      D, C_hc, R_hc, H, H_kv, D_h, V, ctx = 2048, 4, 256, 16, 2, 256, 4096, 512
      H_e, H_sh, E, I_h, I_d = 512, 512, 18, 4, 128
      H_k, H_v, D_k, D_v, K_c = 12, 36, 128, 128, 4
      qd, vd = H_k * D_k, H_v * D_v
      conv_ch = 2 * qd + vd
      ple_mults, ple_vs, ple_hd, ple_k = [17, 31, 53], [19, 23, 29, 31], 128, 4
      kv3 = {
        "general.architecture": "qwen4exp", "qwen4exp.block_count": 3, "qwen4exp.embedding_length": D,
        "qwen4exp.expert_feed_forward_length": H_e, "qwen4exp.expert_shared_feed_forward_length": H_sh,
        "qwen4exp.expert_count": E, "qwen4exp.expert_used_count": 4,
        "qwen4exp.attention.head_count": H, "qwen4exp.attention.head_count_kv": H_kv, "qwen4exp.attention.key_length": D_h,
        "qwen4exp.rope.dimension_count": 64, "qwen4exp.rope.freq_base": 10000.0,
        "qwen4exp.vocab_size": V, "qwen4exp.context_length": ctx, "qwen4exp.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen4exp.attention.recurrent_layers": [True, False], "qwen4exp.attention.compress_ratios": [0, 4],
        "qwen4exp.ssm.conv_kernel": K_c, "qwen4exp.ssm.group_count": H_k, "qwen4exp.ssm.state_size": D_k,
        "qwen4exp.ssm.time_step_rank": H_v, "qwen4exp.ssm.inner_size": vd,
        "qwen4exp.hyper_connection.count": C_hc, "qwen4exp.hyper_connection.low_rank": R_hc,
        "qwen4exp.attention.indexer.head_count": I_h, "qwen4exp.attention.indexer.key_length": I_d,
        "qwen4exp.attention.indexer.top_k": 256, "tokenizer.ggml.tokens": [str(i) for i in range(V)],
        "qwen4exp.ple.layers": [1], "qwen4exp.ple.layer_multipliers": ple_mults,
        "qwen4exp.ple.head_vocab_sizes": ple_vs, "qwen4exp.ple.eos_token_id": 0, "qwen4exp.ple.conv_kernel": ple_k,
        "qwen4exp.nextn_predict_layers": 1,
      }
      e3: dict[str, tuple[Tensor, tuple[int, ...], int]] = {}
      def add_q8(name:str, shape:tuple[int, ...]):
        e3[name] = (Tensor.empty((prod(shape) // 32) * 34, dtype=dtypes.uint8, device="NULL").realize(), shape, 8)
      def add_q6k(name:str, shape:tuple[int, ...]):
        e3[name] = (Tensor.empty((prod(shape) // 256) * 210, dtype=dtypes.uint8, device="NULL").realize(), shape, 14)
      def add_f(name:str, shape:tuple[int, ...], bf16:bool=False):
        dt = dtypes.bfloat16 if bf16 else dtypes.float32
        e3[name] = (Tensor.empty(prod(shape) * dt.itemsize, dtype=dtypes.uint8, device="NULL").realize(), shape, 30 if bf16 else 0)
      add_q8("token_embd.weight", (V, D)); add_q8("output.weight", (V, D))
      add_f("output_hc_norm.weight", (C_hc * D,)); add_q8("output_hc_down.weight", (R_hc, C_hc * D)); add_q8("output_hc_up.weight", (C_hc * D, R_hc))
      add_f("nextn.enorm.weight", (D,)); add_f("nextn.hnorm.weight", (C_hc * D,))
      ple3 = (Tensor.empty((sum(ple_vs) * ple_hd // 32) * 34, dtype=dtypes.uint8, device="CPU").realize(), (sum(ple_vs), ple_hd), 8)
      for i in (0, 1, 2):
        p = f"blk.{i}."
        if i == 2:
          add_f(p + "nextn.eh_proj.weight", (D, 2 * D)); add_f(p + "nextn.shared_head_norm.weight", (C_hc * D,))
        else:
          add_f(p + "hc_attn_norm.weight", (C_hc * D,))
        add_q8(p + "hc_attn_down_inject.weight", (R_hc + C_hc, C_hc * D)); add_q8(p + "hc_attn_up.weight", (C_hc * D, R_hc))
        add_f(p + "hc_ffn_norm.weight", (C_hc * D,))
        add_q8(p + "hc_ffn_down_inject.weight", (R_hc + C_hc, C_hc * D)); add_q8(p + "hc_ffn_up.weight", (C_hc * D, R_hc))
        add_f(p + "ffn_gate_inp.weight", (E, D)); add_q6k(p + "ffn_gate_exps.weight", (E, H_e, D))
        add_q6k(p + "ffn_up_exps.weight", (E, H_e, D)); add_q6k(p + "ffn_down_exps.weight", (E, D, H_e))
        add_q8(p + "ffn_gate_shexp.weight", (H_sh, D)); add_q8(p + "ffn_up_shexp.weight", (H_sh, D))
        add_q8(p + "ffn_down_shexp.weight", (D, H_sh)); add_f(p + "ffn_gate_inp_shexp.weight", (D,))
        if i == 0:
          add_q8(p + "attn_qkv_gate.weight", (conv_ch + vd, D)); add_q8(p + "ssm_beta_alpha.weight", (2 * H_v, D))
          add_f(p + "ssm_dt.bias", (H_v,)); add_f(p + "ssm_a", (H_v,)); add_f(p + "ssm_conv1d.weight", (conv_ch, K_c))
          add_f(p + "ssm_norm.weight", (D_v,)); add_q8(p + "ssm_out.weight", (D, vd))
        else:
          if i == 1:
            ple_in = len(ple_vs) * ple_hd
            add_f(p + "ple_key.weight", (C_hc * D, ple_in), bf16=True); add_f(p + "ple_value.weight", (D, ple_in), bf16=True)
            for k in ("ple_norm_key", "ple_norm_query", "ple_norm_conv"): add_f(p + k + ".weight", (C_hc * D,))
            add_f(p + "ple_conv1d.weight", (C_hc * D, ple_k))
          add_q8(p + "attn_q.weight", (2 * H * D_h, D))
          for k in ("attn_k", "attn_v"): add_q8(p + k + ".weight", (H_kv * D_h, D))
          add_q8(p + "attn_output.weight", (D, H * D_h))
          for k in ("attn_q_norm", "attn_k_norm"): add_f(p + k + ".weight", (D_h,))
          add_f(p + "indexer.q_proj.weight", (I_h * I_d, D), bf16=True); add_f(p + "indexer.k_proj.weight", (I_d, D), bf16=True)
          for k in ("indexer.q_norm", "indexer.k_norm"): add_f(p + k + ".weight", (I_d,))

      w_b2b, _, _, _ = load_gguf_weights(kv3, e3, shard=3, keep_mtp=True)
      r_b2b = qwen4_mod.build(kv3, w_b2b, max_context=ctx, ple_entry=ple3, mtp=2, n_slots=4)
      self.assertTrue(r_b2b.is_sharded)
      self.assertIsNotNone(r_b2b.page_manager)
      self.assertEqual(len(r_b2b._kv_cache_specs), 4)
      self.assertTrue(hasattr(r_b2b._sync_slot_bt_fn, "invalidate"))
      adapter = RunnerAdapter(r_b2b, ram_cache_bytes=64 * 1024 * 1024)
      r_b2b.page_manager.allocate_for_range(0, 0, 64)
      r_b2b.slot_runners[0]._cached_tokens = list(range(64))
      self.assertTrue(adapter._offload_slot_to_ram(0))
      self.assertEqual(adapter.ram_cache_entries, 1)
      # Verify compact 1-page offload size is strictly 1/8 of the 8-page (512-tok) pool!
      full_kv_bytes = sum(sum(b.nbytes for b in sp.tensor.uop.buffer.bufs) if hasattr(sp.tensor.uop.buffer, "bufs")
                          else sp.tensor.uop.buffer.nbytes for sp in r_b2b._kv_cache_specs)
      entry0 = next(iter(adapter.ram_cache._entries.values()))
      kv_saved_bytes = sum(mv.nbytes for row in entry0.kv_blobs for mv in row)
      self.assertEqual(kv_saved_bytes * r_b2b.page_manager.num_pages, full_kv_bytes)
      # Restore slot 0 (with MTP) entry onto slot 1 (no MTP) -> verifies base rec_states cross-slot compatibility!
      r_b2b.page_manager.allocate_for_range(1, 0, 64)
      adapter._restore_slot_from_ram(1, entry0, 64, list(r_b2b.page_manager.get_block_table(1)))

      # 2. Sharded non-paged (shard=2 -> attn_sh=True -> non-paged MultiBuffer KV!)
      kv1, entries1, ple1 = _make_full_gfx900_qwen4_entries(lambda _: "NULL", ctx=512, V=4096)
      w_sh2, _, _, _ = load_gguf_weights(kv1, entries1, shard=2)
      r_np = qwen4_mod.build(kv1, w_sh2, max_context=512, chunk_sizes=(64,), ple_entry=ple1, n_slots=2)
      self.assertIsNone(r_np.page_manager)
      self.assertEqual(len(r_np._kv_cache_specs), 3)  # kvs (f16, no kv_scales), kgs, kps
      ad_np = RunnerAdapter(r_np, ram_cache_bytes=64 * 1024 * 1024)
      r_np.slot_runners[0]._cached_tokens = list(range(32))
      self.assertTrue(ad_np._offload_slot_to_ram(0))
      entry_np = next(iter(ad_np.ram_cache._entries.values()))
      ad_np._restore_slot_from_ram(1, entry_np, 32, [])

      # 3. Pipeline (2 devices, n_slots=2, paged KV)
      kvp, entriesp, plep = _make_full_gfx900_qwen4_entries(
        lambda k: "NULL:1" if k.startswith(("blk.1.", "output")) else "NULL:0", ctx=512, V=4096)
      wp = {k: ggml_data_to_tensor(d.flatten(), prod(sh), typ).reshape(sh) for k, (d, sh, typ) in entriesp.items()}
      r_pipe = qwen4_mod.build(kvp, wp, max_context=512, chunk_sizes=(64,), ple_entry=plep, n_slots=2)
      self.assertIsNotNone(r_pipe.page_manager)
      self.assertEqual(len(r_pipe._kv_cache_specs), 4)
      ad_pipe = RunnerAdapter(r_pipe, ram_cache_bytes=64 * 1024 * 1024)
      r_pipe.page_manager.allocate_for_range(0, 0, 64)
      r_pipe.slot_runners[0]._cached_tokens = list(range(64))
      self.assertTrue(ad_pipe._offload_slot_to_ram(0))
      self.assertEqual(ad_pipe.ram_cache_entries, 1)

      # 4. JIT export / reload preserves kv_cache_specs!
      w1 = {k: ggml_data_to_tensor(d.flatten(), prod(sh), typ).reshape(sh) for k, (d, sh, typ) in entries1.items()}
      r_jit = qwen4_mod.build(kv1, w1, max_context=512, chunk_sizes=(64,), ple_entry=ple1, n_slots=2)
      r_jit.warmup(1)
      with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as tf: fn = tf.name
      try:
        export_llm_jit(r_jit, fn, {}, arch="qwen4exp")
        loaded, _ = load_llm_jit(fn, kv1, {**entries1, "per_layer_token_embd.weight": ple1}, {})
        self.assertEqual(len(loaded._kv_cache_specs), 4)
        self.assertEqual(len(loaded.slot_runners[1]._kv_cache_specs), 4)
        ad_l = RunnerAdapter(loaded, ram_cache_bytes=64 * 1024 * 1024)
        loaded.page_manager.allocate_for_range(0, 0, 64)
        loaded.slot_runners[0]._cached_tokens = list(range(64))
        self.assertTrue(ad_l._offload_slot_to_ram(0))
        self.assertEqual(ad_l.ram_cache_entries, 1)
      finally:
        if os.path.exists(fn): os.unlink(fn)


  def test_kv_overcommit_prefill_reservation(self):
    # 4 concurrent 160-tok requests (> 512-tok pool = 32 pages of 16) must reserve unallocated
    # prefill pages in attach() so admission backpressures cleanly instead of raising MemoryError.
    with Context(DEV="CPU"):
      runner, _, _, _, _, _ = _make_paged_stateful_cpu_runner(
        n_slots=4, num_pages=32, page_size=16, max_pages=32, max_context=512, chunk_sizes=(64,))
      ad = RunnerAdapter(runner, ram_cache_bytes=4 * 1024 * 1024)
      sched = Scheduler(ad, prefill_chunk=64)
      reqs = [SchedulerRequest(list(range(10 + i * 20, 10 + i * 20 + 160)), max_tokens=4) for i in range(4)]
      for r in reqs: sched.submit(r)
      steps = 0
      while not sched.idle and steps < 200:
        sched.step()
        steps += 1
      self.assertTrue(sched.idle)
      self.assertTrue(all(r.done and r.error is None and len(r.generated) == 4 for r in reqs))


  def test_media_slot0_system_prompt_ram_and_vram_sharing(self):
    # Image session 1 prefills & pins text system prompt before first image; even if slot 0 is
    # later overwritten by another conversation, image session 2 hits the pinned prefix from RAM!
    with Context(DEV="CPU"):
      runner, pm, _, _, _, _ = _make_paged_stateful_cpu_runner(
        n_slots=2, num_pages=64, page_size=16, max_pages=32, max_context=512, chunk_sizes=(64,))
      ad = RunnerAdapter(runner, ram_cache_bytes=4 * 1024 * 1024)
      SYS = [10 + (i % 40) for i in range(128)]
      IMG1_REQ = SYS + [248056] * 32 + [201, 202]
      IMG2_REQ = SYS + [248056] * 32 + [301, 302]
      OTHER_REQ = [90 + (i % 30) for i in range(80)]

      n1, src1 = ad.prepare_slot0_for_media(IMG1_REQ, ((128, 4, 8, "sha_img1"),))
      self.assertEqual((n1, src1), (0, "miss"))
      ad.prefill_slot0_text_prefix(IMG1_REQ, 0, len(SYS))
      self.assertTrue(ad.ram_cache.contains(SYS))

      # Simulate slot 0 getting overwritten by an unrelated session
      sr0 = runner.slot_runners[0]
      sr0._cached_tokens, sr0._cached_media = list(OTHER_REQ), ()
      sr0._checkpoints.clear()
      pm.free_slot(0)
      pm.allocate_for_range(0, 0, len(OTHER_REQ))

      # Image session 2 with a different image restores SYS from RamPrefixCache onto slot 0!
      n2, src2 = ad.prepare_slot0_for_media(IMG2_REQ, ((128, 4, 8, "sha_img2"),))
      self.assertEqual((n2, src2), (len(SYS), "RAM"))
      self.assertEqual(sr0._cached_tokens, SYS)

  def test_active_decode_preemption_offloads_to_ram_and_resumes_bit_exact(self):
    # Two concurrent requests fit at admission (2+2=4 pages of 6), then both grow during decode
    # until 4+4=8 > 6 pages. The newer active slot must be preempted to host RAM, the older slot
    # finishes, and the preempted slot restores from RAM with zero re-prefill and bit-exact tokens.
    with Context(DEV="CPU"):
      ids_a = [10 + (i % 30) for i in range(28)]
      ids_b = [50 + (i % 30) for i in range(28)]

      # Solo bit-exact baselines
      r_ref, _, _, _, _, _ = _make_paged_stateful_cpu_runner(
        n_slots=2, num_pages=16, page_size=16, max_pages=16, max_context=256, chunk_sizes=(16,))
      ad_ref = RunnerAdapter(r_ref, ram_cache_bytes=0)
      sched_ref = Scheduler(ad_ref, prefill_chunk=16)
      ref_a = SchedulerRequest(ids_a, max_tokens=24)
      sched_ref.submit(ref_a)
      while not sched_ref.idle: sched_ref.step()
      ref_b = SchedulerRequest(ids_b, max_tokens=24)
      sched_ref.submit(ref_b)
      while not sched_ref.idle: sched_ref.step()

      # Tight 6-page (96-tok) pool forces mid-decode preemption when both active slots grow past 32 tokens
      runner, pm, _, _, _, _ = _make_paged_stateful_cpu_runner(
        n_slots=2, num_pages=6, page_size=16, max_pages=6, max_context=96, chunk_sizes=(16,))
      ad = RunnerAdapter(runner, ram_cache_bytes=4 * 1024 * 1024)
      sched = Scheduler(ad, prefill_chunk=16)
      req_a = SchedulerRequest(ids_a, max_tokens=24)
      req_b = SchedulerRequest(ids_b, max_tokens=24)
      req_a.cached_tokens, req_a.cache_source = 0, "miss"
      req_b.cached_tokens, req_b.cache_source = 0, "miss"
      sched.submit(req_a)
      sched.submit(req_b)
      steps = 0
      while not sched.idle and steps < 250:
        sched.step()
        steps += 1
      self.assertTrue(sched.idle)
      self.assertIsNone(req_a.error)
      self.assertIsNone(req_b.error)
      self.assertEqual(req_a.generated, ref_a.generated)
      self.assertEqual(req_b.generated, ref_b.generated)
      self.assertGreaterEqual(ad.preemptions, 1)
      self.assertGreaterEqual(ad.ram_cache_hits, 1)
      # Resuming from RAM must preserve original prompt cached_tokens (<= len(ids_b))
      self.assertLessEqual(req_b.cached_tokens, len(ids_b))

  def test_active_decode_preemption_without_ram_cache_replays_bit_exact(self):
    # Even with RAM cache disabled (or oversize entry), mid-decode preemption must pause the newer
    # active slot, let the older finish, and cleanly replay + resume with zero duplicate tokens.
    with Context(DEV="CPU"):
      ids_a = [15 + (i % 25) for i in range(28)]
      ids_b = [65 + (i % 25) for i in range(28)]

      r_ref, _, _, _, _, _ = _make_paged_stateful_cpu_runner(
        n_slots=2, num_pages=16, page_size=16, max_pages=16, max_context=256, chunk_sizes=(16,))
      ad_ref = RunnerAdapter(r_ref, ram_cache_bytes=0)
      sched_ref = Scheduler(ad_ref, prefill_chunk=16)
      ref_a = SchedulerRequest(ids_a, max_tokens=24)
      sched_ref.submit(ref_a)
      while not sched_ref.idle: sched_ref.step()
      ref_b = SchedulerRequest(ids_b, max_tokens=24)
      sched_ref.submit(ref_b)
      while not sched_ref.idle: sched_ref.step()

      runner, _, _, _, _, _ = _make_paged_stateful_cpu_runner(
        n_slots=2, num_pages=6, page_size=16, max_pages=6, max_context=96, chunk_sizes=(16,))
      ad = RunnerAdapter(runner, ram_cache_bytes=0)
      sched = Scheduler(ad, prefill_chunk=16)
      req_a = SchedulerRequest(ids_a, max_tokens=24)
      req_b = SchedulerRequest(ids_b, max_tokens=24)
      sched.submit(req_a)
      sched.submit(req_b)
      steps = 0
      while not sched.idle and steps < 250:
        sched.step()
        steps += 1
      self.assertTrue(sched.idle)
      self.assertIsNone(req_a.error)
      self.assertIsNone(req_b.error)
      self.assertEqual(req_a.generated, ref_a.generated)
      self.assertEqual(req_b.generated, ref_b.generated)
      self.assertGreaterEqual(ad.preemptions, 1)


  def test_cow_active_slot_prefix_fork_and_tail_isolation(self):
    from tinygrad import Context
    from tinygrad.llm.runner import RunnerAdapter
    from tinygrad.llm.scheduler import Request as SchedulerRequest, Scheduler

    with Context(DEV="CPU"):
      # 1. Compute exact independent reference outputs for both main continuation and background compaction branch
      base_prefix = [10 + (i % 40) for i in range(133)]  # 8 full pages (128) + 5 tail tokens (page_size=16)
      main_suffix = [61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72]
      bg_suffix = [81, 82, 83, 84, 85, 86, 87, 88, 89, 90]

      def _ref_run(ids:list[int], max_toks:int) -> list[int]:
        r_ref, _, _, _, _, _ = _make_paged_stateful_cpu_runner(
          n_slots=1, num_pages=64, page_size=16, max_pages=32, max_context=512, chunk_sizes=(16,))
        ad_ref = RunnerAdapter(r_ref, ram_cache_bytes=0)
        sc_ref = Scheduler(ad_ref, prefill_chunk=16)
        req_ref = SchedulerRequest(list(ids), max_tokens=max_toks)
        sc_ref.submit(req_ref)
        while not req_ref.done: sc_ref.step()
        return list(req_ref.generated)

      # Run Turn 1 on a fresh 3-slot paged runner to establish the 133-token conversation + checkpoint on slot 0
      runner, _, _, _, _, _ = _make_paged_stateful_cpu_runner(
        n_slots=3, num_pages=64, page_size=16, max_pages=32, max_context=512, chunk_sizes=(16,))
      pm = runner.page_manager
      assert pm is not None
      ad = RunnerAdapter(runner, ram_cache_bytes=0)
      sched = Scheduler(ad, prefill_chunk=16)

      r_turn1 = SchedulerRequest(list(base_prefix), max_tokens=4)
      sched.submit(r_turn1)
      while not r_turn1.done: sched.step()
      turn1_full = list(base_prefix) + list(r_turn1.generated)  # 137 tokens (8 full pages + 9 tail)
      # Checkpoint at len(base_prefix)=133 (prefill end) AND len(turn1_full)=137 (decode end) both exist on slot 0!

      ref_main = _ref_run(turn1_full + main_suffix, 12)
      ref_bg = _ref_run(base_prefix + bg_suffix, 12)

      # 2. Submit main Turn 2 on slot 0 and step until it is actively decoding on slot 0
      r_main = SchedulerRequest(turn1_full + main_suffix, max_tokens=12)
      sched.submit(r_main)
      while r_main.state is None or not r_main.generated:
        sched.step()
      self.assertEqual(r_main.state.slot, 0)
      self.assertIn(0, ad.active)

      # 3. While slot 0 is ACTIVE, submit background compaction branch matching the 133-token checkpoint!
      r_bg = SchedulerRequest(base_prefix + bg_suffix, max_tokens=12)
      sched.submit(r_bg)
      # Step once so r_bg attaches via COW fork from active slot 0!
      sched.step()
      self.assertIsNotNone(r_bg.state)
      bg_slot = r_bg.state.slot
      self.assertNotEqual(bg_slot, 0)
      self.assertEqual(r_bg.state.cache_source, "COW")
      self.assertEqual(r_bg.state.cached_tokens, 133)
      self.assertEqual(ad.cow_forks, 1)

      # Verify zero-copy sharing on full pages [0..7] and private tail copy on page 8!
      tbl0 = pm.get_block_table(0)
      tbl_bg = pm.get_block_table(bg_slot)
      self.assertEqual(tbl0[:8], tbl_bg[:8])
      for pg in tbl0[:8]: self.assertEqual(pm.refcount[pg], 2)
      self.assertNotEqual(tbl0[8], tbl_bg[8])
      self.assertEqual(pm.refcount[tbl0[8]], 1)
      self.assertEqual(pm.refcount[tbl_bg[8]], 1)

      # 4. Run BOTH active requests concurrently to completion -> must match independent references BIT-EXACT!
      while not (r_main.done and r_bg.done):
        if not sched.step(): break
      self.assertEqual(r_main.generated, ref_main)
      self.assertEqual(r_bg.generated, ref_bg)

      # 5. Verify COW tail-page isolation when slot 0 later re-attaches & truncates into a shared page (pos=69, page 4, rc=2)!
      #    Inject a 69-token checkpoint on slot 0 while bg_slot still holds pages [0..7] (rc=2).
      sr0 = runner.slot_runners[0]
      sr0._checkpoints.insert(0, (list(base_prefix[:69]), (), sr0._checkpoints[0][2]))
      shared_pg4_before = pm.get_block_table(bg_slot)[4]
      self.assertEqual(pm.refcount[shared_pg4_before], 2)
      r_trunc = SchedulerRequest(list(base_prefix[:69]) + [91, 92, 93, 94], max_tokens=2)
      self.assertTrue(ad.attach(r_trunc))
      self.assertEqual(r_trunc.state.slot, 0)
      # Slot 0's page 4 MUST now be a private copy (refcount=1), leaving bg_slot's page 4 untouched (refcount=1)!
      self.assertNotEqual(pm.get_block_table(0)[4], shared_pg4_before)
      self.assertEqual(pm.refcount[shared_pg4_before], 1)
      self.assertEqual(pm.refcount[pm.get_block_table(0)[4]], 1)
      ad.release(r_trunc, keep=False)
      pm.free_slot(bg_slot)
      self.assertEqual(pm.num_used_pages, 0)

  def test_spaced_checkpoint_retention_preserves_older_cow_anchors(self):
    # Verify log-spaced checkpoint thinning retains older anchors across many turns (instead of FIFO eviction)
    from tinygrad.llm.runner import LLMRunner
    from tinygrad.tensor import Tensor
    rec_state = Tensor.zeros(1, 2, 4).realize()
    dummy_jit = lambda *a, **k: Tensor([0])
    sr = LLMRunner({1: dummy_jit}, {}, max_context=200000, recurrent=True, recurrent_states=[rec_state], max_checkpoints=6)
    pos = 6000
    for _ in range(30):
      for delta in (1800, 1000):
        pos += delta
        sr._save_checkpoint(list(range(pos)))
    lens = [len(cp[0]) for cp in sr._checkpoints]
    self.assertEqual(len(lens), 6)
    self.assertEqual(lens[-1], pos)
    # Unlike FIFO (which would drop everything < pos - 7000), spaced retention keeps anchors >20K back
    # AND hits >90% for a fork 4,700 tokens behind the tip.
    self.assertLess(lens[0], pos - 20000)
    lcp = pos - 4700
    best = max((c for c in lens if c <= lcp), default=0)
    self.assertGreater(best / lcp, 0.90)

if __name__ == "__main__":
  unittest.main()
