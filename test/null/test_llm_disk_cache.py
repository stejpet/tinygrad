import io, os, pathlib, struct, tempfile, threading, time, unittest
from unittest.mock import patch
from tinygrad import Tensor, dtypes
from tinygrad.helpers import Context
from tinygrad.llm.cli import parse_args
from tinygrad.llm.kv_pool import (
  DISK_CACHE_EXT, DISK_CACHE_MAGIC, DISK_CACHE_VERSION, DiskPrefixStore,
  RamPrefixCache, RamPrefixEntry, compute_disk_cache_fingerprint,
)
from tinygrad.llm.runner import RunnerAdapter, _runner_disk_fingerprint
from tinygrad.llm.scheduler import Request as SchedulerRequest, Scheduler
from tinygrad.llm.serve import LLMServer
from test.null.test_llm_ram_cache import _make_paged_stateful_cpu_runner

def _run_all(sched:Scheduler, max_steps:int=1000) -> int:
  steps = 0
  while not sched.idle and steps < max_steps:
    sched.step()
    steps += 1
  assert sched.idle, f"scheduler did not finish in {max_steps} steps"
  return steps


def _mk_entry(tokens:list[int], payload_bytes:int=128, *, pinned:bool=True, media_spans:tuple=(),
              n_pages:int=1, seed:int=1) -> RamPrefixEntry:
  kv_len = max(1, payload_bytes // 2)
  rec_len = max(0, payload_bytes - kv_len)
  kv_buf = bytearray((seed + i) & 0xFF for i in range(kv_len))
  rec_buf = bytearray((seed * 7 + i) & 0xFF for i in range(rec_len))
  rec_blobs = [[memoryview(rec_buf)]] if rec_len > 0 else []
  return RamPrefixEntry(
    tokens=tuple(tokens), media_spans=media_spans, n_pages=n_pages,
    kv_blobs=[[memoryview(kv_buf)]], rec_blobs=rec_blobs,
    nbytes=kv_len + rec_len, pinned=pinned,
  )


class TestDiskPrefixStoreCore(unittest.TestCase):
  def test_no_numpy_in_stdlib_llm_modules(self):
    for rel in ("tinygrad/llm/kv_pool.py", "tinygrad/llm/scheduler.py", "tinygrad/llm/serve.py",
                "tinygrad/llm/cli.py", "tinygrad/llm/gguf.py", "tinygrad/llm/lora.py"):
      with open(rel, encoding="utf-8") as f: txt = f.read()
      self.assertNotIn("import numpy", txt, f"{rel} must not import numpy")
      self.assertNotIn("from numpy", txt, f"{rel} must not import numpy")

  def test_two_hit_admission_and_filtering(self):
    with tempfile.TemporaryDirectory() as td:
      fp = compute_disk_cache_fingerprint({"model": ["test.gguf", 100]})
      store = DiskPrefixStore(td, fp, max_bytes=1024 * 1024, ttl_days=14.0, min_hits=2, min_tokens=16)
      cache = RamPrefixCache(max_bytes=1024 * 1024, disk_store=store)
      try:
        sys_toks = list(range(10, 42))   # 32 tokens >= min_tokens=16
        short_toks = list(range(1, 9))   # 8 tokens < min_tokens=16
        unpinned_toks = list(range(100, 140))
        media_toks = list(range(200, 240))

        # 1. 1st time seen: stored in RAM only, ZERO disk writes!
        e_sys = _mk_entry(sys_toks, 256, pinned=True, seed=11)
        self.assertTrue(cache.put(e_sys))
        store.flush(timeout=5.0)
        self.assertEqual(store.saves, 0)
        self.assertEqual(len(os.listdir(td)), 0)

        # 2. Non-pinned entry: even after multiple hits, NEVER written to disk when cache_disk_all=False
        e_unp = _mk_entry(unpinned_toks, 256, pinned=False, seed=22)
        self.assertTrue(cache.put(e_unp))
        for _ in range(3): cache.record_hit(e_unp)
        store.flush(timeout=5.0)
        self.assertEqual(store.saves, 0)

        # 3. Short pinned prompt (< min_tokens): NEVER written to disk
        e_short = _mk_entry(short_toks, 256, pinned=True, seed=33)
        self.assertTrue(cache.put(e_short))
        cache.record_hit(e_short)
        store.flush(timeout=5.0)
        self.assertEqual(store.saves, 0)

        # 4. Media-containing pinned entry: NEVER written to disk
        e_med = _mk_entry(media_toks, 256, pinned=True, media_spans=((5, 2, 2, "abc"),), seed=44)
        self.assertTrue(cache.put(e_med))
        cache.record_hit(e_med)
        store.flush(timeout=5.0)
        self.assertEqual(store.saves, 0)

        # 5. 2nd hit on pinned system prompt -> asynchronously written atomically to disk!
        cache.record_hit(e_sys)
        self.assertTrue(store.flush(timeout=5.0))
        self.assertEqual(store.saves, 1)
        files = os.listdir(td)
        self.assertEqual(len(files), 1)
        self.assertTrue(files[0].endswith(DISK_CACHE_EXT))
        self.assertFalse(any(f.endswith(".tmp") for f in files))

        # 6. 3rd hit touches mtime on disk without triggering a duplicate write!
        fpath = store.entry_path(sys_toks)
        old_t = time.time() - 3600
        os.utime(fpath, (old_t, old_t))
        cache.record_hit(e_sys)
        store.flush(timeout=5.0)
        self.assertEqual(store.saves, 1)
        self.assertGreater(os.stat(fpath).st_mtime, old_t + 100)
      finally:
        store.close()

  def test_mark_reused_vram_hit_and_env_min_hits(self):
    with tempfile.TemporaryDirectory() as td:
      fp = compute_disk_cache_fingerprint({"model": ["m.gguf", 42]})
      with patch.dict(os.environ, {"CACHE_DISK_MIN_HITS": "3"}):
        store = DiskPrefixStore(td, fp, max_bytes=1024 * 1024, min_tokens=8)
      cache = RamPrefixCache(max_bytes=1024 * 1024, disk_store=store)
      try:
        toks = list(range(50, 70))
        self.assertTrue(cache.put(_mk_entry(toks, 128, pinned=True, seed=5)))
        store.flush(timeout=5.0)
        self.assertEqual(store.saves, 0)  # hits == 1

        # 2nd sighting via VRAM mark_reused (does NOT inflate ram_cache.hits!)
        self.assertTrue(cache.mark_reused(toks))
        store.flush(timeout=5.0)
        self.assertEqual(store.saves, 0)  # hits == 2 < min_hits=3
        self.assertEqual(cache.hits, 0)

        # 3rd sighting via VRAM mark_reused -> hits == 3 >= min_hits=3 -> persisted!
        self.assertTrue(cache.mark_reused(toks))
        store.flush(timeout=5.0)
        self.assertEqual(store.saves, 1)
        self.assertEqual(cache.hits, 0)
      finally:
        store.close()

  def test_ttl_expiry_prune_on_startup_and_write(self):
    with tempfile.TemporaryDirectory() as td:
      fp = compute_disk_cache_fingerprint({"model": ["ttl.gguf", 10]})
      s1 = DiskPrefixStore(td, fp, max_bytes=1024 * 1024, ttl_days=7.0, min_hits=1, min_tokens=8)
      c1 = RamPrefixCache(max_bytes=1024 * 1024, disk_store=s1)
      t_old = list(range(1, 20))
      t_fresh = list(range(100, 120))
      c1.put(_mk_entry(t_old, 128, pinned=True, seed=1))
      c1.put(_mk_entry(t_fresh, 128, pinned=True, seed=2))
      s1.flush(timeout=5.0)
      s1.close()

      # Age t_old to 10 days ago (> 7 days TTL)
      old_ts = time.time() - 10 * 86400
      os.utime(s1.entry_path(t_old), (old_ts, old_ts))

      # Startup preload must prune expired entry and load only fresh entry
      s2 = DiskPrefixStore(td, fp, max_bytes=1024 * 1024, ttl_days=7.0, min_hits=2, min_tokens=8)
      c2 = RamPrefixCache(max_bytes=1024 * 1024, disk_store=s2)
      loaded, matching, loaded_bytes, pruned = s2.preload_into(c2)
      self.assertEqual(pruned, 1)
      self.assertEqual(s2.expired, 1)
      self.assertEqual((loaded, matching), (1, 1))
      self.assertGreater(loaded_bytes, 0)
      self.assertFalse(os.path.exists(s1.entry_path(t_old)))
      self.assertTrue(c2.contains(t_fresh))
      self.assertFalse(c2.contains(t_old))
      # Preloaded entry must be marked pinned=True, persisted=True (no re-write on hit!)
      ent = c2._entries[(tuple(t_fresh), ())]
      self.assertTrue(ent.pinned)
      self.assertTrue(ent.persisted)
      c2.record_hit(ent)
      s2.flush(timeout=5.0)
      self.assertEqual(s2.saves, 0)

      # Also verify ttl_days=0 disables expiry
      os.utime(s2.entry_path(t_fresh), (old_ts, old_ts))
      s2.close()
      s3 = DiskPrefixStore(td, fp, max_bytes=1024 * 1024, ttl_days=0.0, min_hits=2, min_tokens=8)
      c3 = RamPrefixCache(max_bytes=1024 * 1024, disk_store=s3)
      loaded3, matching3, _, pruned3 = s3.preload_into(c3)
      self.assertEqual((loaded3, matching3, pruned3), (1, 1, 0))
      self.assertTrue(c3.contains(t_fresh))
      s3.close()

  def test_quota_lru_eviction_prefers_mismatched_fingerprint_first(self):
    with tempfile.TemporaryDirectory() as td:
      fp_other = compute_disk_cache_fingerprint({"model": ["other.gguf", 1]})
      fp_cur = compute_disk_cache_fingerprint({"model": ["cur.gguf", 2]})

      # Write 1 entry from another model (newer mtime!)
      s_other = DiskPrefixStore(td, fp_other, max_bytes=1024 * 1024, min_hits=1, min_tokens=8)
      c_other = RamPrefixCache(max_bytes=1024 * 1024, disk_store=s_other)
      tok_other = list(range(900, 920))
      c_other.put(_mk_entry(tok_other, 1024, pinned=True, seed=9))
      s_other.flush(timeout=5.0)
      s_other.close()
      p_other = s_other.entry_path(tok_other)
      sz_one = os.path.getsize(p_other)

      # Budget holds at most 2 files (2.5x one file)
      quota = int(sz_one * 2.5)
      s_cur = DiskPrefixStore(td, fp_cur, max_bytes=quota, min_hits=1, min_tokens=8)
      c_cur = RamPrefixCache(max_bytes=1024 * 1024, disk_store=s_cur)
      try:
        # Startup preload ignores mismatched fingerprint without deleting it
        loaded, matching, _, _ = s_cur.preload_into(c_cur)
        self.assertEqual((loaded, matching), (0, 0))
        self.assertTrue(os.path.exists(p_other))

        # Write cur_1 (fits alongside other: 2 files <= 2.5)
        tok1 = list(range(10, 30))
        c_cur.put(_mk_entry(tok1, 1024, pinned=True, seed=1))
        s_cur.flush(timeout=5.0)
        p1 = s_cur.entry_path(tok1)
        # Make p_other NEWER than p1 — mismatched file must STILL be evicted FIRST!
        now = time.time()
        os.utime(p1, (now - 100, now - 100))
        os.utime(p_other, (now, now))

        # Write cur_2 -> exceeds quota -> must evict p_other FIRST, keeping p1!
        tok2 = list(range(40, 60))
        c_cur.put(_mk_entry(tok2, 1024, pinned=True, seed=2))
        s_cur.flush(timeout=5.0)
        p2 = s_cur.entry_path(tok2)
        self.assertFalse(os.path.exists(p_other))
        self.assertTrue(os.path.exists(p1))
        self.assertTrue(os.path.exists(p2))
        self.assertEqual(s_cur.evictions, 1)

        # Write cur_3 -> exceeds quota -> now must evict oldest matching (p1), keeping p2 and p3!
        os.utime(p1, (now - 200, now - 200))
        os.utime(p2, (now - 50, now - 50))
        tok3 = list(range(70, 90))
        c_cur.put(_mk_entry(tok3, 1024, pinned=True, seed=3))
        s_cur.flush(timeout=5.0)
        p3 = s_cur.entry_path(tok3)
        self.assertFalse(os.path.exists(p1))
        self.assertTrue(os.path.exists(p2))
        self.assertTrue(os.path.exists(p3))
        self.assertEqual(s_cur.evictions, 2)
        self.assertLessEqual(s_cur.total_bytes, quota)
      finally:
        s_cur.close()

  def test_corrupt_and_truncated_files_unlinked_safely(self):
    with tempfile.TemporaryDirectory() as td:
      fp = compute_disk_cache_fingerprint({"model": ["corrupt.gguf", 5]})
      s1 = DiskPrefixStore(td, fp, max_bytes=1024 * 1024, min_hits=1, min_tokens=8)
      c1 = RamPrefixCache(max_bytes=1024 * 1024, disk_store=s1)
      tok_good = list(range(10, 30))
      tok_flip = list(range(40, 60))
      tok_trunc = list(range(70, 90))
      c1.put(_mk_entry(tok_good, 256, pinned=True, seed=1))
      c1.put(_mk_entry(tok_flip, 256, pinned=True, seed=2))
      c1.put(_mk_entry(tok_trunc, 256, pinned=True, seed=3))
      s1.flush(timeout=5.0)
      s1.close()

      # 1. Corrupt payload byte (SHA-256 mismatch)
      p_flip = pathlib.Path(s1.entry_path(tok_flip))
      raw = bytearray(p_flip.read_bytes())
      raw[-1] ^= 0xFF
      p_flip.write_bytes(bytes(raw))

      # 2. Truncated file
      p_trunc = pathlib.Path(s1.entry_path(tok_trunc))
      p_trunc.write_bytes(p_trunc.read_bytes()[:-17])

      # 3. Bad magic + bad version + bad JSON + stale .tmp
      p_bad_magic = pathlib.Path(td) / "bad_magic.kvcache"
      p_bad_magic.write_bytes(b"NOPE" + struct.pack("<II", DISK_CACHE_VERSION, 2) + b"{}")
      p_bad_ver = pathlib.Path(td) / "bad_ver.kvcache"
      p_bad_ver.write_bytes(DISK_CACHE_MAGIC + struct.pack("<II", 99, 2) + b"{}")
      p_bad_json = pathlib.Path(td) / "bad_json.kvcache"
      p_bad_json.write_bytes(DISK_CACHE_MAGIC + struct.pack("<II", DISK_CACHE_VERSION, 5) + b"{bad!")
      p_stale_tmp = pathlib.Path(td) / "crashed.kvcache.tmp"
      p_stale_tmp.write_bytes(b"partial write")

      warnings: list[str] = []
      s2 = DiskPrefixStore(td, fp, max_bytes=1024 * 1024, min_hits=2, min_tokens=8, warn_fn=warnings.append)
      c2 = RamPrefixCache(max_bytes=1024 * 1024, disk_store=s2)
      loaded, matching, _, _ = s2.preload_into(c2)
      s2.close()

      self.assertEqual((loaded, matching), (1, 1))
      self.assertTrue(c2.contains(tok_good))
      for dead in (p_flip, p_trunc, p_bad_magic, p_bad_ver, p_bad_json, p_stale_tmp):
        self.assertFalse(dead.exists(), f"{dead.name} should have been unlinked")
      self.assertGreaterEqual(len(warnings), 5)

  def test_startup_preload_cap_half_of_ram_cache_mru_first(self):
    with tempfile.TemporaryDirectory() as td:
      fp = compute_disk_cache_fingerprint({"model": ["cap.gguf", 9]})
      s1 = DiskPrefixStore(td, fp, max_bytes=1024 * 1024, min_hits=1, min_tokens=8)
      c1 = RamPrefixCache(max_bytes=1024 * 1024, disk_store=s1)
      toks = [list(range(i * 20, i * 20 + 16)) for i in range(4)]
      for i, tk in enumerate(toks):
        c1.put(_mk_entry(tk, 400, pinned=True, seed=i + 1))
      s1.flush(timeout=5.0)
      s1.close()

      # Set distinct mtimes: toks[3] newest, toks[2] 2nd newest, toks[1] 3rd, toks[0] oldest
      base_t = time.time() - 1000
      for i, tk in enumerate(toks):
        os.utime(s1.entry_path(tk), (base_t + i * 10, base_t + i * 10))

      # RAM cache max_bytes=1800 -> preload cap = 1800 // 2 = 900 -> fits at most 2 * 400 = 800 bytes!
      s2 = DiskPrefixStore(td, fp, max_bytes=1024 * 1024, min_hits=2, min_tokens=8)
      c2 = RamPrefixCache(max_bytes=1800, disk_store=s2)
      loaded, matching, loaded_bytes, _ = s2.preload_into(c2)
      s2.close()

      self.assertEqual(matching, 4)
      self.assertEqual(loaded, 2)
      self.assertEqual(loaded_bytes, 800)
      self.assertLessEqual(c2.total_bytes, c2.max_bytes // 2)
      # Must have selected the 2 most-recently-used entries (toks[3] and toks[2])
      self.assertTrue(c2.contains(toks[3]))
      self.assertTrue(c2.contains(toks[2]))
      self.assertFalse(c2.contains(toks[1]))
      self.assertFalse(c2.contains(toks[0]))
      # toks[3] (newest) must be at the MRU (tail) end of OrderedDict
      keys = list(c2._entries.keys())
      self.assertEqual(keys[-1][0], tuple(toks[3]))

  def test_tilde_expansion_in_cache_dir(self):
    with tempfile.TemporaryDirectory() as fake_home:
      with patch.dict(os.environ, {"HOME": fake_home}):
        fp = compute_disk_cache_fingerprint({"model": ["tilde.gguf", 1]})
        s = DiskPrefixStore("~/my-kv-cache", fp, max_bytes=1024 * 1024)
        try:
          self.assertEqual(s.cache_dir, os.path.join(fake_home, "my-kv-cache"))
          self.assertTrue(os.path.isdir(s.cache_dir))
        finally:
          s.close()


class TestDiskPrefixCacheIntegration(unittest.TestCase):
  def test_fingerprint_sensitivity_model_lora_kv_layout(self):
    with Context(DEV="CPU"), tempfile.TemporaryDirectory() as td:
      m1 = pathlib.Path(td) / "modelA.gguf"
      m2 = pathlib.Path(td) / "modelB.gguf"
      l1 = pathlib.Path(td) / "lora1.gguf"
      m1.write_bytes(b"A" * 100)
      m2.write_bytes(b"B" * 200)
      l1.write_bytes(b"L" * 50)

      r1, _, _, _, _, _ = _make_paged_stateful_cpu_runner(n_slots=2, num_pages=16, page_size=16, max_pages=8, max_context=128)
      r2, _, _, _, _, _ = _make_paged_stateful_cpu_runner(n_slots=2, num_pages=16, page_size=16, max_pages=8, max_context=128)
      r_ctx, _, _, _, _, _ = _make_paged_stateful_cpu_runner(n_slots=2, num_pages=16, page_size=16, max_pages=8, max_context=256)
      r_pg, _, _, _, _, _ = _make_paged_stateful_cpu_runner(n_slots=2, num_pages=16, page_size=8, max_pages=16, max_context=128)

      a1 = RunnerAdapter(r1, ram_cache_bytes=0)
      a2 = RunnerAdapter(r2, ram_cache_bytes=0)
      a_ctx = RunnerAdapter(r_ctx, ram_cache_bytes=0)
      a_pg = RunnerAdapter(r_pg, ram_cache_bytes=0)

      fp1 = _runner_disk_fingerprint(r1, a1._slot_kv_specs(r1.slot_runners[0]), a1._slot_rec_states(r1.slot_runners[0]), model_path=m1)
      fp2 = _runner_disk_fingerprint(r2, a2._slot_kv_specs(r2.slot_runners[0]), a2._slot_rec_states(r2.slot_runners[0]), model_path=m1)
      self.assertEqual(fp1, fp2)

      # Different model path/size
      fp_m2 = _runner_disk_fingerprint(r1, a1._slot_kv_specs(r1.slot_runners[0]), a1._slot_rec_states(r1.slot_runners[0]), model_path=m2)
      self.assertNotEqual(fp1, fp_m2)

      # Different LoRA or LoRA scale
      fp_l1 = _runner_disk_fingerprint(r1, a1._slot_kv_specs(r1.slot_runners[0]), a1._slot_rec_states(r1.slot_runners[0]),
                                       model_path=m1, lora_specs=[(l1, 0.5)])
      fp_l2 = _runner_disk_fingerprint(r1, a1._slot_kv_specs(r1.slot_runners[0]), a1._slot_rec_states(r1.slot_runners[0]),
                                       model_path=m1, lora_specs=[(l1, 1.0)])
      self.assertNotEqual(fp1, fp_l1)
      self.assertNotEqual(fp_l1, fp_l2)

      # Different max_context / page_size
      fp_ctx = _runner_disk_fingerprint(r_ctx, a_ctx._slot_kv_specs(r_ctx.slot_runners[0]), a_ctx._slot_rec_states(r_ctx.slot_runners[0]), model_path=m1)
      fp_pg = _runner_disk_fingerprint(r_pg, a_pg._slot_kv_specs(r_pg.slot_runners[0]), a_pg._slot_rec_states(r_pg.slot_runners[0]), model_path=m1)
      self.assertNotEqual(fp1, fp_ctx)
      self.assertNotEqual(fp1, fp_pg)

      # Different KV_Q8 / pipeline / sharding
      with Context(KV_Q8=1):
        fp_q8 = _runner_disk_fingerprint(r1, a1._slot_kv_specs(r1.slot_runners[0]), a1._slot_rec_states(r1.slot_runners[0]), model_path=m1)
      self.assertNotEqual(fp1, fp_q8)

      r1._pipe_stages = 3
      fp_pipe = _runner_disk_fingerprint(r1, a1._slot_kv_specs(r1.slot_runners[0]), a1._slot_rec_states(r1.slot_runners[0]), model_path=m1)
      self.assertNotEqual(fp1, fp_pipe)

  def test_save_restart_preload_byte_exact_kv_and_rec_restore(self):
    with Context(DEV="CPU"), tempfile.TemporaryDirectory() as td:
      model_file = pathlib.Path(td) / "qwen4.gguf"
      model_file.write_bytes(b"MODELBYTES" * 16)
      cache_dir = pathlib.Path(td) / "disk_cache"
      SYS = [10 + (i % 90) for i in range(32)]
      U1 = [201, 202, 203, 204]
      U2 = [211, 212, 213, 214]
      U3 = [221, 222, 223, 224]

      # Cold reference for SYS + U3
      ref_r, ref_pm, ref_specs, _, _, _ = _make_paged_stateful_cpu_runner(n_slots=1, num_pages=32, page_size=16, max_pages=16, max_context=256, chunk_sizes=(16,))
      ref_sched = Scheduler(RunnerAdapter(ref_r, ram_cache_bytes=0), prefill_chunk=16)
      req_ref = SchedulerRequest(list(SYS + U3), max_tokens=2)
      ref_sched.submit(req_ref)
      _run_all(ref_sched)
      ref_rec = [bytes(t.realize()._buffer().as_memoryview()) for t in ref_r.slot_runners[0]._get_recurrent_states()]
      ref_pages = list(ref_pm.get_block_table(0))
      ref_kv_pool = bytes(ref_specs[0].tensor.realize()._buffer().as_memoryview())
      ref_kv_page_stride = ref_specs[0].tensor.shape[3] * ref_specs[0].tensor.shape[4] * ref_specs[0].tensor.dtype.itemsize
      ref_kv_per_page = [ref_kv_pool[pg * ref_kv_page_stride:(pg + 1) * ref_kv_page_stride] for pg in ref_pages]

      # Run 1: 1st request caches SYS in RAM only (0 disk writes); 2nd request triggers 2-hit persistence!
      r1, _, _, _, _, _ = _make_paged_stateful_cpu_runner(n_slots=2, num_pages=32, page_size=16, max_pages=16, max_context=256, chunk_sizes=(16,))
      ad1 = RunnerAdapter(r1, ram_cache_bytes=4 * 1024 * 1024, disk_cache_dir=cache_dir, disk_cache_bytes=16 * 1024 * 1024,
                          disk_cache_min_hits=2, disk_cache_min_tokens=16, model_path=model_file)
      s1 = Scheduler(ad1, prefill_chunk=16)
      q1 = SchedulerRequest(list(SYS + U1), max_tokens=1, system_prefix_len=len(SYS))
      s1.submit(q1)
      _run_all(s1)
      assert ad1.disk_store is not None
      ad1.disk_store.flush(timeout=5.0)
      self.assertEqual(ad1.disk_store.saves, 0)  # 1st hit -> NOT on disk!

      q2 = SchedulerRequest(list(SYS + U2), max_tokens=1, system_prefix_len=len(SYS))
      s1.submit(q2)
      _run_all(s1)
      ad1.disk_store.flush(timeout=5.0)
      self.assertEqual(ad1.disk_store.saves, 1)  # 2nd hit -> persisted to disk!
      ad1.disk_store.close()

      # Run 2 (simulated restart with brand new runner & empty VRAM):
      r2, pm2, specs2, pf2, _, _ = _make_paged_stateful_cpu_runner(n_slots=2, num_pages=32, page_size=16, max_pages=16, max_context=256, chunk_sizes=(16,))
      ad2 = RunnerAdapter(r2, ram_cache_bytes=4 * 1024 * 1024, disk_cache_dir=cache_dir, disk_cache_bytes=16 * 1024 * 1024,
                          disk_cache_min_hits=2, disk_cache_min_tokens=16, model_path=model_file)
      try:
        self.assertEqual(ad2.disk_preload_summary[:2], (1, 1))
        self.assertTrue(ad2.ram_cache.contains(SYS))
        s2 = Scheduler(ad2, prefill_chunk=16)
        q3 = SchedulerRequest(list(SYS + U3), max_tokens=2, system_prefix_len=len(SYS))
        q3.cached_tokens = 0
        q3.cache_source = ""
        s2.submit(q3)
        _run_all(s2)

        # Must have restored SYS from preloaded RAM entry (skipping all 32 system tokens!)
        self.assertEqual(q3.cached_tokens, len(SYS))
        self.assertEqual(q3.cache_source, "RAM")
        self.assertEqual(ad2.ram_cache_hits, 1)
        self.assertTrue(all(start >= len(SYS) for _, start, _ in pf2))
        self.assertEqual(q3.generated, req_ref.generated)

        # Verify BOTH KV pages AND recurrent state bytes match cold reference byte-for-byte!
        restored_slot = next(i for i, sr in enumerate(r2.slot_runners) if sr._cached_tokens)
        got_rec = [bytes(t.realize()._buffer().as_memoryview()) for t in r2.slot_runners[restored_slot]._get_recurrent_states()]
        self.assertEqual(got_rec, ref_rec)
        got_pages = list(pm2.get_block_table(restored_slot))
        got_kv_pool = bytes(specs2[0].tensor.realize()._buffer().as_memoryview())
        got_kv_per_page = [got_kv_pool[pg * ref_kv_page_stride:(pg + 1) * ref_kv_page_stride] for pg in got_pages]
        self.assertEqual(got_kv_per_page, ref_kv_per_page)
      finally:
        assert ad2.disk_store is not None
        ad2.disk_store.close()

  def test_http_server_e2e_restart_props_and_log(self):
    import requests as req_lib
    class _ByteTok:
      eos_id, bos_id = 0, None
      _special_tokens: dict[str, int] = {}
      def encode(self, s:str) -> list[int]: return [max(1, ord(c)) for c in s]
      def decode(self, toks:list[int]) -> str: return "".join(chr(max(32, min(126, t))) for t in toks)
      def is_end(self, tid:int) -> bool: return tid == 0
      def stream_decoder(self): return lambda tid=None: "" if tid is None else self.decode([tid])
    class _Tmpl:
      def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        s = "".join(f"<|im_start|>{m['role']}\\n{m['content']}<|im_end|>\\n" for m in messages)
        return s + ("<|im_start|>assistant\\n" if add_generation_prompt else "")

    with Context(DEV="CPU"), tempfile.TemporaryDirectory() as td:
      model_file = pathlib.Path(td) / "harness_model.gguf"
      model_file.write_bytes(b"G" * 128)
      cache_dir = pathlib.Path(td) / "kv_store"
      sys_text = "H" * 280  # >= 256 tokens

      # Server 1 (single-slot also works via _serve_parallel when cache_dir/cache_ram enabled!)
      r1, _, _, _, _, _ = _make_paged_stateful_cpu_runner(n_slots=2, num_pages=64, page_size=16, max_pages=32, max_context=512, chunk_sizes=(128,))
      srv1 = LLMServer(("127.0.0.1", 0), r1, "disk-e2e", _ByteTok(), _Tmpl(), n_slots=2, prefill_chunk=128,
                       cache_ram_mb=4, cache_dir=cache_dir, cache_disk_mb=64, cache_disk_ttl_days=14.0,
                       model_path=model_file)
      port1 = srv1.server_address[1]
      th1 = threading.Thread(target=srv1.serve_forever, daemon=True)
      th1.start()
      try:
        base1 = f"http://127.0.0.1:{port1}"
        # 1st request: 1st sighting of system prompt -> NOT written to disk yet
        resp1 = req_lib.post(f"{base1}/v1/chat/completions", json={
          "messages": [{"role": "system", "content": sys_text}, {"role": "user", "content": "turn 1"}],
          "max_tokens": 2,
        }, timeout=10).json()
        self.assertIn("choices", resp1)
        if srv1._adapter and srv1._adapter.disk_store: srv1._adapter.disk_store.flush(timeout=5.0)
        props1 = req_lib.get(f"{base1}/props", timeout=5).json()["ram_cache"]
        self.assertEqual(props1["disk_cache_saves"], 0)
        self.assertEqual(props1["disk_cache_entries"], 0)

        # 2nd request: 2nd sighting -> hits RAM -> persists asynchronously to disk!
        resp2 = req_lib.post(f"{base1}/v1/chat/completions", json={
          "messages": [{"role": "system", "content": sys_text}, {"role": "user", "content": "turn 2"}],
          "max_tokens": 2,
        }, timeout=10).json()
        self.assertIn("choices", resp2)
        self.assertGreaterEqual(resp2["timings"]["cache_n"], 280)
        if srv1._adapter and srv1._adapter.disk_store: srv1._adapter.disk_store.flush(timeout=5.0)
        props2 = req_lib.get(f"{base1}/props", timeout=5).json()["ram_cache"]
        self.assertEqual(props2["disk_cache_saves"], 1)
        self.assertEqual(props2["disk_cache_entries"], 1)
        self.assertGreater(props2["disk_cache_bytes"], 0)
      finally:
        srv1.shutdown()
        th1.join(5)
        srv1.server_close()

      # Add an expired dummy file to verify startup log shows "(pruned 1 expired)"
      expired_f = cache_dir / "expired_dummy.kvcache"
      expired_f.write_bytes(b"expired")
      old_t = time.time() - 30 * 86400
      os.utime(expired_f, (old_t, old_t))

      # Server 2 (restart!): must preload from disk, log summary, expose /props, and serve 1st request from RAM!
      logs: list[str] = []
      r2, _, _, _, _, _ = _make_paged_stateful_cpu_runner(n_slots=2, num_pages=64, page_size=16, max_pages=32, max_context=512, chunk_sizes=(128,))
      srv2 = LLMServer(("127.0.0.1", 0), r2, "disk-e2e", _ByteTok(), _Tmpl(), n_slots=2, prefill_chunk=128,
                       cache_ram_mb=4, cache_dir=cache_dir, cache_disk_mb=64, cache_disk_ttl_days=14.0,
                       model_path=model_file)
      port2 = srv2.server_address[1]
      with patch("tinygrad.llm.serve.stderr_log", side_effect=logs.append):
        th2 = threading.Thread(target=srv2.serve_forever, daemon=True)
        th2.start()
        try:
          base2 = f"http://127.0.0.1:{port2}"
          props = req_lib.get(f"{base2}/props", timeout=5).json()["ram_cache"]
          self.assertEqual(props["disk_cache_loaded"], 1)
          self.assertEqual(props["disk_cache_entries"], 1)
          self.assertEqual(props["disk_cache_expired"], 1)
          self.assertGreater(props["disk_cache_bytes"], 0)
          self.assertEqual(props["ram_cache_entries"], 1)

          # Very first request after restart gets instant RAM cache hit from disk-preloaded system prompt!
          resp3 = req_lib.post(f"{base2}/v1/chat/completions", json={
            "messages": [{"role": "system", "content": sys_text}, {"role": "user", "content": "after restart"}],
            "max_tokens": 2,
          }, timeout=10).json()
          self.assertIn("choices", resp3)
          self.assertGreaterEqual(resp3["timings"]["cache_n"], 280)
        finally:
          srv2.shutdown()
          th2.join(5)
          srv2.server_close()

      joined = "".join(logs)
      self.assertIn("*** disk prefix cache: loaded 1/1 system prompts", joined)
      self.assertIn("(pruned 1 expired)", joined)
      self.assertIn("(RAM)", joined)


  def test_same_slot_vram_hit_multi_turn_persists_to_disk(self):
    """Verifies single-slot multi-turn conversation (Turn 2 hits VRAM on same slot) still triggers 2-hit disk persistence."""
    with Context(DEV="CPU"), tempfile.TemporaryDirectory() as td:
      model_file = pathlib.Path(td) / "single_slot.gguf"
      model_file.write_bytes(b"S" * 64)
      cache_dir = pathlib.Path(td) / "disk_cache"
      SYS = [20 + (i % 70) for i in range(32)]
      U1 = [201, 202, 203]
      U2 = [211, 212, 213]

      # Single-slot runner (non-recurrent or recurrent)
      r1, _, _, _, _, _ = _make_paged_stateful_cpu_runner(n_slots=1, num_pages=32, page_size=16, max_pages=16, max_context=256, chunk_sizes=(16,))
      ad1 = RunnerAdapter(r1, ram_cache_bytes=4 * 1024 * 1024, disk_cache_dir=cache_dir, disk_cache_bytes=16 * 1024 * 1024,
                          disk_cache_min_hits=2, disk_cache_min_tokens=16, model_path=model_file)
      s1 = Scheduler(ad1, prefill_chunk=16)

      # Turn 1: prefills SYS + U1 -> snapshots SYS to RAM (hits=1, NOT written to disk yet)
      q1 = SchedulerRequest(list(SYS + U1), max_tokens=2, system_prefix_len=len(SYS))
      s1.submit(q1)
      _run_all(s1)
      assert ad1.disk_store is not None
      ad1.disk_store.flush(timeout=5.0)
      self.assertEqual(ad1.disk_store.saves, 0)

      # Turn 2: continuation SYS + U1 + generated + U2 -> hits VRAM on slot 0 (best_n >= len(SYS))!
      # Must trigger mark_reused -> 2nd hit -> persisted to disk!
      turn2_ids = list(SYS + U1 + list(q1.generated) + U2)
      q2 = SchedulerRequest(turn2_ids, max_tokens=1, system_prefix_len=len(SYS))
      q2.cached_tokens = 0
      q2.cache_source = ""
      s1.submit(q2)
      _run_all(s1)
      self.assertEqual(q2.cache_source, "VRAM")
      self.assertGreaterEqual(q2.cached_tokens, len(SYS))
      ad1.disk_store.flush(timeout=5.0)
      self.assertEqual(ad1.disk_store.saves, 1)
      ad1.disk_store.close()

      # Restart with fresh single-slot runner -> preloaded from disk -> instant RAM hit!
      r2, _, _, pf2, _, _ = _make_paged_stateful_cpu_runner(n_slots=1, num_pages=32, page_size=16, max_pages=16, max_context=256, chunk_sizes=(16,))
      ad2 = RunnerAdapter(r2, ram_cache_bytes=4 * 1024 * 1024, disk_cache_dir=cache_dir, disk_cache_bytes=16 * 1024 * 1024,
                          disk_cache_min_hits=2, disk_cache_min_tokens=16, model_path=model_file)
      try:
        self.assertEqual(ad2.disk_preload_summary[:2], (1, 1))
        s2 = Scheduler(ad2, prefill_chunk=16)
        q3 = SchedulerRequest(list(SYS + [250, 251]), max_tokens=1, system_prefix_len=len(SYS))
        q3.cached_tokens = 0
        q3.cache_source = ""
        s2.submit(q3)
        _run_all(s2)
        self.assertEqual(q3.cache_source, "RAM")
        self.assertEqual(q3.cached_tokens, len(SYS))
        self.assertTrue(all(start >= len(SYS) for _, start, _ in pf2))
      finally:
        assert ad2.disk_store is not None
        ad2.disk_store.close()

  def test_ram_and_disk_cache_preserve_mtp_and_prefer_mtp_slots(self):
    """Verifies RAM/Disk prefix cache preserves blk.40 KV + MTP recurrent states, prefers MTP slots (0, 1), and stays safe for non-MTP entries."""
    from tinygrad.llm.runner import MTPBundle
    from tinygrad.llm.kv_pool import KVCacheSliceSpec
    with Context(DEV="CPU"), tempfile.TemporaryDirectory() as td:
      model_file = pathlib.Path(td) / "mtp_model.gguf"
      model_file.write_bytes(b"M" * 64)
      cache_dir = pathlib.Path(td) / "disk_cache"
      SYS = [10 + (i % 60) for i in range(32)]

      def _make_mtp_4slot():
        r, _, _, _, _, _ = _make_paged_stateful_cpu_runner(n_slots=4, num_pages=64, page_size=16, max_pages=16, max_context=256, chunk_sizes=(16,))
        shared_mtp_kv = Tensor.zeros(2, 1, 1, 64 * 16, 4, dtype=dtypes.float32).realize()
        dummy_mtp = MTPBundle(2, {}, None, {}, {}, {}, "CPU")
        mtp_recs: dict[int, list[Tensor]] = {}
        for s_idx, sr in enumerate(r.slot_runners):
          sr._recurrent_states = [Tensor.full((4,), float(s_idx + 1), dtype=dtypes.float32).realize()]
          if s_idx < 2:
            m1 = Tensor.full((4,), 10.0 + s_idx, dtype=dtypes.float32).realize()
            m2 = Tensor.full((4,), 20.0 + s_idx, dtype=dtypes.float32).realize()
            sr._recurrent_states.extend([m1, m2])
            sr._n_mtp_rec_states = 2
            sr.mtp = dummy_mtp
            sr._mtp_kv_cache_specs = [KVCacheSliceSpec(shared_mtp_kv, 3, 16)]
            mtp_recs[s_idx] = [m1, m2]
          else:
            sr._n_mtp_rec_states = 0
            sr.mtp = None
            sr._mtp_kv_cache_specs = []
        r.mtp = dummy_mtp
        return r, shared_mtp_kv, mtp_recs

      # 1. Snapshot from MTP-valid slot 0 -> verify both RAM & Disk carry blk.40 KV + MTP rec states
      r1, mtp_kv1, mtp_recs1 = _make_mtp_4slot()
      ad1 = RunnerAdapter(r1, ram_cache_bytes=8 * 1024 * 1024, disk_cache_dir=cache_dir, disk_cache_bytes=16 * 1024 * 1024,
                          disk_cache_min_hits=1, disk_cache_min_tokens=16, model_path=model_file)
      r1.page_manager.allocate_for_range(0, 0, len(SYS))
      pgs0 = list(r1.page_manager.get_block_table(0))
      # Write known sentinel into blk.40 pages for slot 0 and MTP rec states
      kv_np = mtp_kv1.numpy()
      for pg in pgs0: kv_np[:, :, :, pg * 16:(pg + 1) * 16, :] = 42.5
      mtp_kv1.assign(Tensor(kv_np)).realize()
      mtp_recs1[0][0].assign(Tensor.full((4,), 77.25, dtype=dtypes.float32)).realize()
      mtp_recs1[0][1].assign(Tensor.full((4,), 88.75, dtype=dtypes.float32)).realize()
      r1.slot_runners[0]._cached_tokens = list(SYS)

      ok = ad1._snapshot_slot_to_ram(0, SYS, pinned=True, reuse_checkpoint=False)
      self.assertTrue(ok)
      entry, _ = ad1.ram_cache.find_longest_match(SYS, (), max_len=len(SYS), recurrent=True)
      self.assertIsNotNone(entry)
      self.assertEqual(len(entry.mtp_kv_blobs), 1)
      self.assertEqual(len(entry.mtp_rec_blobs), 2)
      ad1.ram_cache.mark_reused(SYS, (), pin=True)
      ad1.disk_store.flush(timeout=5.0)
      self.assertEqual(ad1.disk_store.saves, 1)
      ad1.disk_store.close()

      # Verify _pick_victim_free_slot prefers MTP slots (0, 1) even when slot 0 is non-empty and slot 2 is empty
      ad1.free_slots = [2, 3, 0, 1]
      self.assertEqual(ad1._pick_victim_free_slot(), 1)  # empty MTP slot 1 first
      ad1.free_slots = [2, 3, 0]
      self.assertEqual(ad1._pick_victim_free_slot(), 0)  # idle MTP slot 0 before empty non-MTP slot 2!
      ad1.free_slots = [2, 3]
      self.assertEqual(ad1._pick_victim_free_slot(), 2)  # falls back to non-MTP slot 2 when 0 & 1 busy

      # 2. Restart -> preload from disk -> attach 2 concurrent requests -> BOTH land on MTP slots (0, 1) with mtp_ready=True!
      r2, mtp_kv2, mtp_recs2 = _make_mtp_4slot()
      ad2 = RunnerAdapter(r2, ram_cache_bytes=8 * 1024 * 1024, disk_cache_dir=cache_dir, disk_cache_bytes=16 * 1024 * 1024,
                          disk_cache_min_hits=1, disk_cache_min_tokens=16, model_path=model_file)
      try:
        self.assertEqual(ad2.disk_preload_summary[:2], (1, 1))
        req_a = SchedulerRequest(list(SYS + [99, 100]), max_tokens=2, system_prefix_len=len(SYS))
        req_b = SchedulerRequest(list(SYS + [101, 102]), max_tokens=2, system_prefix_len=len(SYS))
        req_c = SchedulerRequest(list(SYS + [103, 104]), max_tokens=2, system_prefix_len=len(SYS))
        self.assertTrue(ad2.attach(req_a))
        self.assertTrue(ad2.attach(req_b))
        self.assertTrue(ad2.attach(req_c))
        # Users A & B must get MTP slots 0 & 1 with mtp_ready=True, restored blk.40 KV & MTP rec states!
        self.assertEqual(req_a.state.slot, 0)
        self.assertEqual(req_b.state.slot, 1)
        self.assertEqual(req_c.state.slot, 2)
        self.assertTrue(req_a.state.mtp_ready and ad2._slot_mtp_valid[0] and req_a.state.mtp_ctrl is not None)
        self.assertTrue(req_b.state.mtp_ready and ad2._slot_mtp_valid[1] and req_b.state.mtp_ctrl is not None)
        self.assertFalse(req_c.state.mtp_ready or ad2._slot_mtp_valid[2])
        # Verify exact values restored to GPU/CPU buffers on slot 1 (from disk!)
        self.assertTrue(all(abs(x - 77.25) < 1e-5 for x in mtp_recs2[1][0].numpy().tolist()))
        self.assertTrue(all(abs(x - 88.75) < 1e-5 for x in mtp_recs2[1][1].numpy().tolist()))
        pgs1 = list(r2.page_manager.get_block_table(1))
        kv2_np = mtp_kv2.numpy()
        for pg in pgs1:
          self.assertTrue((kv2_np[:, :, :, pg * 16:(pg + 1) * 16, :] == 42.5).all())
        # Checkpoints on slot 1 must keep full rec + mtp_rec blobs (3 states)
        self.assertEqual(len(r2.slot_runners[1]._checkpoints[0][2]), 3)

        # 3. Safety check: an entry saved from non-MTP slot 2 (empty mtp blobs) restores on slot 0 with mtp_ready=False
        SYS2 = [70 + (i % 50) for i in range(32)]
        ad2.release(req_a, keep=False)
        r2.page_manager.allocate_for_range(2, 0, len(SYS2))
        self.assertTrue(ad2._snapshot_slot_to_ram(2, SYS2, pinned=True, reuse_checkpoint=False))
        e2, _ = ad2.ram_cache.find_longest_match(SYS2, (), max_len=len(SYS2), recurrent=True)
        self.assertEqual(e2.mtp_kv_blobs, [])
        self.assertEqual(e2.mtp_rec_blobs, [])
        req_d = SchedulerRequest(list(SYS2 + [111]), max_tokens=2)
        self.assertTrue(ad2.attach(req_d))
        self.assertEqual(req_d.state.slot, 0)
        self.assertFalse(req_d.state.mtp_ready)
        self.assertFalse(ad2._slot_mtp_valid[0])
      finally:
        ad2.disk_store.close()

if __name__ == "__main__":
  unittest.main()
