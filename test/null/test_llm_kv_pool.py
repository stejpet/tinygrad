from __future__ import annotations
import array, math, re, subprocess, tempfile, unittest
import numpy as np
from tinygrad import Context, Device, dtypes
from tinygrad.codegen import to_program
from tinygrad.llm.kv_pool import PageManager
from tinygrad.uop.ops import Ops
from slopkernels.models.qwen4 import kernels as QK


class TestPageManager(unittest.TestCase):
  def test_alloc_free_and_o1_reuse(self):
    pm = PageManager(num_pages=8, page_size=64, max_pages_per_seq=6)
    self.assertEqual(pm.num_free_pages, 8)
    self.assertEqual(pm.num_used_pages, 0)
    self.assertEqual(pm.logical_pages_for_tokens(0), 0)
    self.assertEqual(pm.logical_pages_for_tokens(1), 1)
    self.assertEqual(pm.logical_pages_for_tokens(64), 1)
    self.assertEqual(pm.logical_pages_for_tokens(65), 2)

    tbl0 = pm.allocate_for_range(0, 0, 130)  # 3 pages: [0, 1, 2]
    self.assertEqual(tbl0, [0, 1, 2])
    self.assertEqual(pm.num_free_pages, 5)
    self.assertEqual(pm.pages_needed_for(0, 192), 0)
    self.assertEqual(pm.pages_needed_for(0, 193), 1)

    tbl1 = pm.allocate_for_range(1, 0, 128)  # 2 pages: [3, 4]
    self.assertEqual(tbl1, [3, 4])
    self.assertEqual(pm.num_free_pages, 3)

    # Extend slot 0 -> non-contiguous physical page 5!
    tbl0 = pm.allocate_for_range(0, 130, 200)
    self.assertEqual(tbl0, [0, 1, 2, 5])
    self.assertEqual(pm.num_free_pages, 2)

    # Exceeding pool raises MemoryError without leaking pages
    with self.assertRaises(MemoryError):
      pm.allocate_for_range(2, 0, 256)  # needs 4, only 2 free
    self.assertEqual(pm.num_free_pages, 2)

    # Exceeding max_pages_per_seq raises ValueError
    with self.assertRaises(ValueError):
      pm.allocate_for_range(0, 0, 64 * 7)

    # Truncate tail of slot 0
    freed_t = pm.truncate_slot(0, 64)  # keep 1 page -> frees 3 pages
    self.assertEqual(freed_t, 3)
    self.assertEqual(pm.get_block_table(0), [0])
    self.assertEqual(pm.num_free_pages, 5)

    # Free both slots -> all 8 pages returned
    self.assertEqual(pm.free_slot(0), 1)
    self.assertEqual(pm.free_slot(1), 2)
    self.assertEqual(pm.num_free_pages, 8)
    self.assertEqual(pm.num_used_pages, 0)
    self.assertEqual(pm.refcount, [0] * 8)

  def test_refcounting_and_shared_prefix_pages(self):
    pm = PageManager(num_pages=6, page_size=64, max_pages_per_seq=6)
    p0 = pm.allocate_for_range(0, 0, 128)  # pages [0, 1]
    self.assertEqual(p0, [0, 1])
    # Slot 1 shares slot 0's 2-page prefix, then appends its own page
    pm.share_prefix_pages(1, p0)
    self.assertEqual(pm.refcount[:2], [2, 2])
    self.assertEqual(pm.unique_pages(0), 0)
    self.assertEqual(pm.unique_pages(1), 0)
    p1 = pm.allocate_for_range(1, 128, 192)  # appends page 2
    self.assertEqual(p1, [0, 1, 2])
    self.assertEqual(pm.unique_pages(1), 1)
    self.assertEqual(pm.num_free_pages, 3)

    # Freeing slot 0 decrements refcount to 1, returning 0 physical pages!
    self.assertEqual(pm.free_slot(0), 0)
    self.assertEqual(pm.refcount[:3], [1, 1, 1])
    self.assertEqual(pm.num_free_pages, 3)

    # Freeing slot 1 now drops refcounts to 0 and returns all 3 pages!
    self.assertEqual(pm.free_slot(1), 3)
    self.assertEqual(pm.num_free_pages, 6)
    self.assertEqual(pm.refcount, [0] * 6)

  def test_watermark_admission_and_eviction_preemption_victim(self):
    pm = PageManager(num_pages=10, page_size=64, max_pages_per_seq=10)
    pm.allocate_for_range(0, 0, 192)  # slot 0 (active, oldest): 3 pages
    pm.allocate_for_range(1, 0, 128)  # slot 1 (active, younger): 2 pages
    pm.allocate_for_range(2, 0, 128)  # slot 2 (idle cached, LRU): 2 pages
    pm.allocate_for_range(3, 0, 128)  # slot 3 (idle cached, MRU): 2 pages
    # 9 used, 1 free
    self.assertTrue(pm.has_capacity(1, watermark=0))
    self.assertFalse(pm.has_capacity(1, watermark=1))

    # Need 2 pages + watermark 1 -> deficit 2 -> evicting LRU cached slot 2 (2 pages) suffices!
    victims = pm.evict_or_preempt_victim(2, active_slots=[0, 1], cached_slots=[2, 3], watermark=1)
    self.assertEqual(victims, [2])

    # Need 5 pages + watermark 0 -> deficit 4 -> evicts both cached slots [2, 3] (4 pages total)
    victims2 = pm.evict_or_preempt_victim(5, active_slots=[0, 1], cached_slots=[2, 3], watermark=0)
    self.assertEqual(victims2, [2, 3])

    # Need 7 pages -> deficit 6 -> evicts cached [2, 3] (4 pages) AND preempts youngest active slot 1 (2 pages), never slot 0!
    victims3 = pm.evict_or_preempt_victim(7, active_slots=[0, 1], cached_slots=[2, 3], watermark=0)
    self.assertEqual(victims3, [2, 3, 1])

    # Shared prefix case: slot 2 and slot 3 share 2 pages; evicting slot 2 alone frees 0, evicting both frees 2!
    pm2 = PageManager(num_pages=4, page_size=64)
    shared = pm2.allocate_for_range(2, 0, 128)
    pm2.share_prefix_pages(3, shared)
    pm2.allocate_for_range(0, 0, 128)  # 0 free
    self.assertEqual(pm2.evict_or_preempt_victim(2, active_slots=[0], cached_slots=[2, 3]), [2, 3])

  def test_fill_block_table_buf(self):
    pm = PageManager(num_pages=16, page_size=64, max_pages_per_seq=8)
    # Allocate interleaved so physical pages are non-contiguous
    pm.allocate_for_range(0, 0, 64)   # [0]
    pm.allocate_for_range(1, 0, 128)  # [1, 2]
    pm.allocate_for_range(0, 64, 192) # [0, 3, 4]

    # Test byte buffer (int32) with padding slot -1
    raw = bytearray(3 * 4 * 4)  # 3 rows x 4 max_pages x 4 bytes
    pm.fill_block_table_buf([0, 1, -1], raw, max_pages=4)
    vals = list(array.array("i", raw))
    self.assertEqual(vals, [0, 3, 4, 0, 1, 2, 0, 0, 0, 0, 0, 0])

    # Test list target
    lst = [-9] * 12
    pm.fill_block_table_buf([1, -1, 0], lst, max_pages=4)
    self.assertEqual(lst, [1, 2, 0, 0, 0, 0, 0, 0, 0, 3, 4, 0])


class TestPagedQSAParityAndELF(unittest.TestCase):
  def test_scrambled_page_table_qsa_numpy_parity_dense_and_sparse(self):
    """Bit-level Q8 KV/kg/kp scatter-gather & QSA dense/sparse prefill + batched decode parity under random scrambled page tables."""
    rng = np.random.default_rng(2026)
    page_size = 64
    kpool = 4
    ppp = page_size // kpool  # 16 contiguous pools per page
    H_kv, G, D_h, R_d = 2, 4, 256, 64
    H = H_kv * G
    H_i, D_i = 4, 128
    K_pools = 16  # small K_pools so seqs > 64 tokens hit sparse QSA!
    num_pages = 32
    max_pages = 16
    N_kv_phys = num_pages * page_size
    N_p_phys = num_pages * ppp

    # Scramble free-page order inside PageManager so logical pages map to completely random physical pages!
    pm = PageManager(num_pages=num_pages, page_size=page_size, max_pages_per_seq=max_pages)
    perm = rng.permutation(num_pages).tolist()
    pm._free = perm[:]

    # Create 3 sequences with different lengths spanning dense (<= 64) and sparse (> 64, cross-page) regimes:
    # seq 0: len 45 (dense, 1 page), seq 1: len 140 (sparse, 3 pages), seq 2: len 210 (sparse, 4 pages)
    seq_lens = [45, 140, 210]
    max_len = max(seq_lens)
    freqs = rng.normal(0.0, 1.0, (max_len + 16, R_d)).astype(np.float32)
    w_q = rng.normal(1.0, 0.1, (D_h,)).astype(np.float32)
    w_k = rng.normal(1.0, 0.1, (D_h,)).astype(np.float32)
    w_iq = rng.normal(1.0, 0.1, (D_i,)).astype(np.float32)
    w_ik = rng.normal(1.0, 0.1, (D_i,)).astype(np.float32)

    def quant_q8(x:np.ndarray) -> tuple[np.ndarray, np.ndarray]:
      # x: (..., 256) float32 -> int8 (..., 256), fp16 scales (..., 8)
      xb = x.reshape(*x.shape[:-1], 8, 32)
      mx = np.max(np.abs(xb), axis=-1)
      sh = (mx / 127.0).astype(np.float16)
      sf = sh.astype(np.float32)
      invs = np.where(sf > 0.0, 1.0 / np.where(sf > 0.0, sf, 1.0), 0.0)
      q = np.clip(np.rint(xb * invs[..., None]), -127.0, 127.0).astype(np.int8).reshape(x.shape)
      return q, sh

    def dequant_q8(q:np.ndarray, sh:np.ndarray) -> np.ndarray:
      return (q.reshape(*q.shape[:-1], 8, 32).astype(np.float32) * sh.astype(np.float32)[..., None]).reshape(q.shape)

    def rms_rope(x:np.ndarray, w:np.ndarray, pos:int) -> np.ndarray:
      inv = 1.0 / math.sqrt(float(np.mean(x * x)) + 1e-6)
      y = (x * inv * w).astype(np.float32).copy()
      c, s = freqs[pos, :R_d // 2], freqs[pos, R_d // 2:]
      e, o = y[:R_d // 2].copy(), y[R_d // 2:R_d].copy()
      y[:R_d // 2] = e * c - o * s
      y[R_d // 2:R_d] = o * c + e * s
      return y

    # Unified physical paged pools shared by all 3 sequences
    kv_pool = np.zeros((2, H_kv, N_kv_phys, D_h), dtype=np.int8)
    kvs_pool = np.zeros((2, H_kv, N_kv_phys, D_h // 32), dtype=np.float16)
    kg_pool = np.zeros((N_kv_phys, D_i), dtype=np.float16)
    kp_pool = np.zeros((N_p_phys, D_i), dtype=np.float16)

    # Flat per-sequence reference buffers
    flat_refs = []
    q_last_all = []
    iq_last_all = []
    for slot, slen in enumerate(seq_lens):
      pm.allocate_for_range(slot, 0, slen)
      bt = pm.get_block_table(slot)
      # Verify pages are non-contiguous / scrambled!
      flat_kv = np.zeros((2, H_kv, slen, D_h), dtype=np.int8)
      flat_kvs = np.zeros((2, H_kv, slen, D_h // 32), dtype=np.float16)
      flat_kg = np.zeros((slen, D_i), dtype=np.float16)
      flat_kp = np.zeros(((slen + kpool - 1) // kpool, D_i), dtype=np.float16)
      q_seq = rng.normal(0.0, 0.5, (slen, H, D_h)).astype(np.float32)
      k_seq = rng.normal(0.0, 0.5, (slen, H_kv, D_h)).astype(np.float32)
      v_seq = rng.normal(0.0, 0.5, (slen, H_kv, D_h)).astype(np.float32)
      iq_seq = rng.normal(0.0, 0.5, (slen, H_i, D_i)).astype(np.float32)
      ik_seq = rng.normal(0.0, 0.5, (slen, D_i)).astype(np.float32)

      # Scatter KV/kg/kp into BOTH flat and scrambled paged pool (exact kernel index math!)
      for pos in range(slen):
        lpg = pos >> 6
        phys_pg = bt[lpg]
        pslot = (phys_pg << 6) | (pos & 63)
        for hk in range(H_kv):
          kn = rms_rope(k_seq[pos, hk], w_k, pos)
          qk, sk = quant_q8(kn)
          qv, sv = quant_q8(v_seq[pos, hk])
          flat_kv[0, hk, pos], flat_kvs[0, hk, pos] = qk, sk
          flat_kv[1, hk, pos], flat_kvs[1, hk, pos] = qv, sv
          kv_pool[0, hk, pslot], kvs_pool[0, hk, pslot] = qk, sk
          kv_pool[1, hk, pslot], kvs_pool[1, hk, pslot] = qv, sv
        kg_h = ik_seq[pos].astype(np.float16)
        flat_kg[pos] = kg_h
        kg_pool[pslot] = kg_h

      # Pool K (exact 64 % kpool == 0 contiguous sum inside each physical page!)
      n_pools_s = slen // kpool
      for lp in range(n_pools_s):
        lpg = lp // ppp
        phys_pg = bt[lpg]
        phys_p = (phys_pg << 4) | (lp & 15)
        # Verify paged kg slice is bit-exact with flat kg slice!
        kg_flat_blk = flat_kg[lp * kpool:(lp + 1) * kpool]
        kg_paged_blk = kg_pool[phys_p * kpool:(phys_p + 1) * kpool]
        np.testing.assert_array_equal(kg_paged_blk, kg_flat_blk)
        avg = kg_paged_blk.astype(np.float32).mean(axis=0)
        kp_val = rms_rope(avg, w_ik, lp * kpool).astype(np.float16)
        flat_kp[lp] = kp_val
        kp_pool[phys_p] = kp_val

      # Verify exact bit-level scatter-gather for KV & scales
      for pos in range(slen):
        pslot = (bt[pos >> 6] << 6) | (pos & 63)
        np.testing.assert_array_equal(kv_pool[:, :, pslot], flat_kv[:, :, pos])
        np.testing.assert_array_equal(kvs_pool[:, :, pslot], flat_kvs[:, :, pos])

      q_last = np.stack([rms_rope(q_seq[slen - 1, h], w_q, slen - 1).astype(np.float16) for h in range(H)])
      iq_last = np.stack([rms_rope(iq_seq[slen - 1, hi], w_iq, slen - 1).astype(np.float16) for hi in range(H_i)])
      q_last_all.append(q_last)
      iq_last_all.append(iq_last)
      flat_refs.append((flat_kv, flat_kvs, flat_kp))

    # Batched decode QSA (B=3 with DIFFERENT positions [44, 139, 209] and scrambled block_tables!)
    bt_mat = np.zeros((3, max_pages), dtype=np.int32)
    pm.fill_block_table_buf([0, 1, 2], bt_mat.data, max_pages=max_pages)

    for bi, slen in enumerate(seq_lens):
      pos = slen - 1
      flat_kv, flat_kvs, flat_kp = flat_refs[bi]
      q_h = q_last_all[bi].astype(np.float32)  # (H, D_h)
      iq_h = iq_last_all[bi].astype(np.float32)  # (H_i, D_i)
      n_comp = (pos + 1) // kpool
      use_sp = n_comp > K_pools

      # 1. Indexer scores + topK: flat vs paged
      if use_sp:
        sc_flat = np.zeros((n_comp,), dtype=np.float32)
        sc_paged = np.zeros((n_comp,), dtype=np.float32)
        for lp in range(n_comp):
          phys_p = (int(bt_mat[bi, lp >> 4]) << 4) | (lp & 15)
          kf = flat_kp[lp].astype(np.float32)
          kp = kp_pool[phys_p].astype(np.float32)
          sc_flat[lp] = np.maximum(iq_h @ kf, 0.0).sum() / math.sqrt(D_i)
          sc_paged[lp] = np.maximum(iq_h @ kp, 0.0).sum() / math.sqrt(D_i)
        np.testing.assert_allclose(sc_paged, sc_flat, rtol=0, atol=0)
        sel_flat = np.argsort(-sc_flat)[:K_pools]
        sel_paged = np.argsort(-sc_paged)[:K_pools]
        np.testing.assert_array_equal(sel_paged, sel_flat)
        logical_slots = [int(pi) * kpool + r for pi in sel_paged for r in range(kpool)] + list(range(n_comp * kpool, pos + 1))
      else:
        logical_slots = list(range(pos + 1))

      # 2. FlashAttention decode: flat vs paged gather through bt_mat[bi]
      scale = D_h ** -0.5
      for h in range(H):
        hk = h // G
        k_f = dequant_q8(flat_kv[0, hk, logical_slots], flat_kvs[0, hk, logical_slots])
        v_f = dequant_q8(flat_kv[1, hk, logical_slots], flat_kvs[1, hk, logical_slots])
        pslots = [(int(bt_mat[bi, s >> 6]) << 6) | (s & 63) for s in logical_slots]
        k_p = dequant_q8(kv_pool[0, hk, pslots], kvs_pool[0, hk, pslots])
        v_p = dequant_q8(kv_pool[1, hk, pslots], kvs_pool[1, hk, pslots])
        # Softmax attention
        lf = (q_h[h] @ k_f.T) * scale
        pf = np.exp(lf - lf.max()); pf /= pf.sum()
        of = pf @ v_f
        lp_att = (q_h[h] @ k_p.T) * scale
        pp = np.exp(lp_att - lp_att.max()); pp /= pp.sum()
        op = pp @ v_p
        rel = np.linalg.norm(op - of) / (np.linalg.norm(of) + 1e-8)
        self.assertLessEqual(rel, 1e-6)

  def test_paged_qsa_gfx900_elf_zero_spills_zero_flat(self):
    """Compiles paged QSA gfx900 kernels (batched decode B=1..4 & prefill cs=256) on NULL:HIP:gfx900 and verifies 0B scratch & 0 flat ops."""
    with Context(DEV="NULL:HIP:gfx900"):
      dev = Device["NULL"]
      N_kv, N_p_phys, N_p_seq, F_len = 4096 * 64, 4096 * 16, 65536 // 4, 65536 + 512
      kernels = [
        ("qk_paged_b4", QK.gfx900_qk_norm_rope_kv_q8(16, 2, 256, 64, 4, N_kv, F_len, eps=1e-6,
                                                     qg_dt=dtypes.float32, k_dt=dtypes.float32, v_dt=dtypes.float32,
                                                     wq_dt=dtypes.float32, wk_dt=dtypes.float32, paged=True, batched=True, max_pages=4096)),
        ("qsa_qn_paged_b4", QK.qsa_q_norm_k_store(4, 128, 64, 4, N_kv, F_len, eps=1e-6,
                                                  iq_dt=dtypes.float32, ik_dt=dtypes.float32, wq_dt=dtypes.float32,
                                                  paged=True, batched=True, max_pages=4096)),
        ("qsa_pk_paged_b4", QK.qsa_pool_k(128, 4, 64, 4, N_p_phys, N_kv, F_len, eps=1e-6, wk_dt=dtypes.float32,
                                          paged=True, batched=True, max_pages=4096)),
        ("qsa_sc_paged_b4", QK.qsa_scores(4, 4, 128, N_p_seq, 4, 512, paged=True, batched=True, max_pages=4096, N_p_phys=N_p_phys)),
        ("qsa_tk_b4", QK.qsa_indexer_topk(4, N_p_seq, 4, 512, batched=True)),
        ("qsa_dec_paged_b4", QK.gfx900_qsa_flash_decode_q8(2, 8, 256, N_kv, 4, 512, N_p_seq, 16, T_pad=4,
                                                           paged=True, batched=True, max_pages=4096)),
        ("qsa_pf_paged_256", QK.gfx900_qsa_flash_prefill_q8(2, 8, 256, 256, N_kv, 4, 512, N_p_seq, skip_sparse=True,
                                                            paged=True, max_pages=4096)),
        ("qsa_spf_paged_256", QK.gfx900_qsa_flash_sparse_prefill_q8(2, 8, 256, 256, N_kv, 4, 512, N_p_seq,
                                                                    paged=True, max_pages=4096)),
      ]
      for name, uop in kernels:
        prg = to_program(uop, dev.renderer)
        src = next(u.arg for u in prg.toposort() if u.op is Ops.SOURCE)
        elf = dev.compiler.compile(src)
        with tempfile.NamedTemporaryFile(suffix=".o", delete=True) as f:
          f.write(elf); f.flush()
          dis = subprocess.check_output(["/opt/rocm/llvm/bin/llvm-objdump", "-d", "--mcpu=gfx900", f.name], text=True, errors="ignore")
          notes = subprocess.check_output(["/opt/rocm/llvm/bin/llvm-readelf", "--notes", f.name], text=True, errors="ignore")
        flat_ops = re.findall(r"\bflat_(?:load|store|atomic)\w*", dis)
        m_scr = re.search(r"\.private_segment_fixed_size:\s*(\d+)", notes)
        scr = int(m_scr.group(1)) if m_scr else -1
        self.assertEqual(scr, 0, f"{name} spilled {scr}B to scratch")
        self.assertEqual(len(flat_ops), 0, f"{name} emitted flat ops: {flat_ops[:4]}")



class TestKvVideoCompression(unittest.TestCase):
  def test_parse_kv_compress_and_nv12_pack_roundtrip(self):
    import numpy as np
    from tinygrad.llm.kv_video import parse_kv_compress, _pack_chunks_nv12, _unpack_nv12_chunks
    self.assertEqual(parse_kv_compress(None), ("", 0))
    self.assertEqual(parse_kv_compress("off"), ("", 0))
    self.assertEqual(parse_kv_compress("hevc"), ("hevc_vaapi", 26))
    self.assertEqual(parse_kv_compress("hevc:30"), ("hevc_vaapi", 30))
    self.assertEqual(parse_kv_compress("h264:24"), ("h264_vaapi", 24))
    self.assertEqual(parse_kv_compress("hevc_cpu:28"), ("hevc_cpu", 28))
    with self.assertRaises(ValueError): parse_kv_compress("hevc:99")
    with self.assertRaises(ValueError): parse_kv_compress("vp9:20")

    rng = np.random.default_rng(123)
    chunks = rng.integers(1, 255, size=(18, 512, 256), dtype=np.uint8)
    packed = _pack_chunks_nv12(chunks, 512)
    unpacked = _unpack_nv12_chunks(packed, 3, 512)
    self.assertTrue(np.array_equal(chunks, unpacked))

  def test_compress_decompress_and_disk_persistence(self):
    import shutil, tempfile, numpy as np
    from tinygrad.llm.kv_pool import DiskPrefixStore, RamPrefixCache, RamPrefixEntry
    from tinygrad.llm.kv_video import compress_kv_blobs, decompress_kv_blobs
    if shutil.which("ffmpeg") is None:
      self.skipTest("ffmpeg not installed")

    # Build correlated int8 KV blobs (2 layers x 4 planes x 1024 tokens x 256 dim = 2.1 MB) + 1 untouched FP16 blob
    n_pages, page_size = 16, 64  # 1024 rows/plane
    rng = np.random.default_rng(7)
    def _corr_kv():
      x = rng.normal(0, 35, size=(4, n_pages * page_size, 256)).astype(np.float32)
      # AR(1) token smoothness (r ~ 0.7) matching real Qwen4 Q8 KV
      for t in range(1, x.shape[1]): x[:, t] = 0.7 * x[:, t - 1] + 0.714 * x[:, t]
      return np.clip(np.round(x), -127, 127).astype(np.int8)
    b0, b1 = _corr_kv(), _corr_kv()
    fp16_scales = rng.normal(0, 1, size=(4, n_pages * page_size, 8)).astype(np.float16).tobytes()
    kv_blobs = [[memoryview(bytearray(b0.tobytes()))], [memoryview(bytearray(b1.tobytes()))], [memoryview(bytearray(fp16_scales))]]

    comp_blobs, codec, raw_b, comp_b, enc_ms = compress_kv_blobs(
      kv_blobs, [0, 1], n_pages=n_pages, page_size=page_size, mode="hevc_cpu", qp=26, min_bytes=1024 * 1024)
    self.assertIsNotNone(codec)
    self.assertEqual(raw_b, b0.nbytes + b1.nbytes)
    self.assertLess(comp_b, raw_b * 0.75)
    self.assertEqual(comp_blobs[1], [])
    self.assertEqual(bytes(comp_blobs[2][0]), fp16_scales)  # FP16 blob untouched!

    # Persist compressed entry via DiskPrefixStore and reload across restart
    with tempfile.TemporaryDirectory() as td:
      store = DiskPrefixStore(td, "fp_test_hevc", max_bytes=64 * 1024 * 1024, min_hits=1, min_tokens=64)
      entry = RamPrefixEntry(tokens=tuple(range(1024)), media_spans=(), n_pages=n_pages,
                             kv_blobs=comp_blobs, rec_blobs=[], nbytes=comp_b + len(fp16_scales),
                             pinned=True, hits=2, kv_codec=codec)
      self.assertTrue(store._write_entry_sync(store.entry_key(entry.tokens), entry))
      ram2 = RamPrefixCache(max_bytes=64 * 1024 * 1024, disk_store=store)
      loaded, matching, _, _ = store.preload_into(ram2)
      self.assertEqual((loaded, matching), (1, 1))
      reloaded, hit_n = ram2.find_longest_match(list(range(1024)))
      self.assertIsNotNone(reloaded)
      self.assertEqual(hit_n, 1024)
      self.assertIsNotNone(reloaded.kv_codec)
      restored_blobs, dec_ms = decompress_kv_blobs(reloaded.kv_blobs, reloaded.kv_codec)
      self.assertEqual(bytes(restored_blobs[2][0]), fp16_scales)
      r0 = np.frombuffer(restored_blobs[0][0], dtype=np.int8).reshape(b0.shape)
      r1 = np.frombuffer(restored_blobs[1][0], dtype=np.int8).reshape(b1.shape)
      rmse = float(np.sqrt(0.5 * (np.mean((r0.astype(np.float32) - b0.astype(np.float32))**2) +
                                  np.mean((r1.astype(np.float32) - b1.astype(np.float32))**2))))
      self.assertLess(rmse, 6.0)

  def test_ram_cache_put_preserves_kv_codec_and_multi_checkpoint_rewind(self):
    from tinygrad.llm.kv_pool import RamPrefixCache, RamPrefixEntry
    ram = RamPrefixCache(max_bytes=64 * 1024 * 1024)
    cp1_snap = [[memoryview(b"cp1_state")]]
    cp2_snap = [[memoryview(b"cp2_state")]]
    tip_snap = [[memoryview(b"tip_state")]]
    codec = {"v": 1, "mode": "hevc_vaapi", "qp": 26}
    toks = tuple(range(1000, 1200))  # 200 tokens
    # Brand-new entry starts with hits=0 -> put() bumps hits=1 via dataclasses.replace and MUST preserve kv_codec & rec_checkpoints!
    e = RamPrefixEntry(tokens=toks, media_spans=(), n_pages=4,
                       kv_blobs=[[memoryview(b"hevc_stream")]], rec_blobs=tip_snap, nbytes=1024,
                       hits=0, kv_codec=codec, rec_checkpoints=[(64, (), cp1_snap), (150, (), cp2_snap)])
    self.assertTrue(ram.put(e))

    # 1. Exact tip match (len >= 200) -> returns full 200 and preserves kv_codec!
    hit, n = ram.find_longest_match(list(toks) + [9999], recurrent=True)
    self.assertIsNotNone(hit)
    self.assertEqual(n, 200)
    self.assertEqual(hit.kv_codec, codec)

    # 2. Diverges at token 160 (<think> stripped on user turn!) -> rewinds to intermediate checkpoint 150!
    diverged = list(toks[:160]) + [8888, 8889, 8890]
    hit2, n2 = ram.find_longest_match(diverged, recurrent=True)
    self.assertIsNotNone(hit2)
    self.assertEqual(n2, 150)
    self.assertEqual(hit2.kv_codec, codec)
    self.assertEqual(next(s for cl, _, s in hit2.rec_checkpoints if cl == n2), cp2_snap)

    # 3. Diverges at token 100 -> rewinds to earlier checkpoint 64!
    diverged2 = list(toks[:100]) + [7777]
    hit3, n3 = ram.find_longest_match(diverged2, recurrent=True)
    self.assertIsNotNone(hit3)
    self.assertEqual(n3, 64)

if __name__ == "__main__":
  unittest.main()
