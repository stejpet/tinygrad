import io, math, struct, subprocess, tempfile, unittest
from contextlib import redirect_stdout
from unittest.mock import patch
import numpy as np

from tinygrad import Device, Tensor, dtypes
from tinygrad.codegen import to_program
from tinygrad.helpers import Context, prod
from tinygrad.llm.gguf import Q8_0, gguf_pad_interleave_qsa, gguf_shard
from tinygrad.llm.lora import apply_lora, load_loras
from tinygrad.llm.model import load_gguf_weights
from tinygrad.uop.ops import Ops
from slopkernels.models import qwen4 as qwen4_mod
from slopkernels.models.qwen4 import kernels as QK


def _pack_q8_0(arr_f32: np.ndarray) -> bytes:
  """Packs a float32 array (last dim divisible by 32) into raw GGML Q8_0 bytes."""
  flat = arr_f32.reshape(-1, 32).astype(np.float32)
  mx = np.max(np.abs(flat), axis=1)
  scales = (mx / 127.0).astype(np.float16)
  sf = scales.astype(np.float32)
  inv = np.where(sf > 0.0, 1.0 / sf, 0.0)
  qs = np.clip(np.rint(flat * inv[:, None]), -127, 127).astype(np.int8)
  out = bytearray(flat.shape[0] * 34)
  mv = memoryview(out)
  s_bytes = scales.tobytes()
  q_bytes = qs.tobytes()
  for b in range(flat.shape[0]):
    mv[b * 34 : b * 34 + 2] = s_bytes[b * 2 : (b + 1) * 2]
    mv[b * 34 + 2 : (b + 1) * 34] = q_bytes[b * 32 : (b + 1) * 32]
  return bytes(out)


def _write_gguf_lora(path: str, tensors: dict[str, np.ndarray], alpha: float = 16.0) -> None:
  """Writes a minimal valid F16 GGUF LoRA file."""
  def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b

  hdr = bytearray()
  hdr += b"GGUF"
  hdr += struct.pack("<I", 3)            # version 3
  hdr += struct.pack("<Q", len(tensors)) # tensor_count
  hdr += struct.pack("<Q", 3)            # kv_count
  # general.type = "adapter" (type 8 = STRING)
  hdr += pack_str("general.type") + struct.pack("<I", 8) + pack_str("adapter")
  # adapter.type = "lora" (type 8 = STRING)
  hdr += pack_str("adapter.type") + struct.pack("<I", 8) + pack_str("lora")
  # adapter.lora.alpha = alpha (type 6 = FLOAT32)
  hdr += pack_str("adapter.lora.alpha") + struct.pack("<I", 6) + struct.pack("<f", alpha)

  align = 32
  data_blobs = []
  cur_off = 0
  for name, arr in tensors.items():
    arr16 = np.ascontiguousarray(arr, dtype=np.float16)
    hdr += pack_str(name)
    hdr += struct.pack("<I", arr16.ndim)
    # GGUF stores dims in reverse (ne0 = innermost)
    for d in reversed(arr16.shape):
      hdr += struct.pack("<Q", int(d))
    hdr += struct.pack("<I", 1)          # GGML_TYPE_F16 = 1
    hdr += struct.pack("<Q", cur_off)
    blob = arr16.tobytes()
    pad_len = (-len(blob)) % align
    data_blobs.append(blob + b"\x00" * pad_len)
    cur_off += len(blob) + pad_len

  hdr_pad = (-len(hdr)) % align
  with open(path, "wb") as f:
    f.write(hdr + b"\x00" * hdr_pad)
    for b in data_blobs:
      f.write(b)


def _ref_qsa_attention(x, wq, wk, wv, wo, wq_norm, wk_norm, cos, sin, n_heads, n_kv_heads, head_dim, eps=1e-6):
  """Pure NumPy FP32 reference for Qwen4 QSA attention (Q+Gate interleaved, QK RMSNorm, partial RoPE, GQA, gate, out proj)."""
  T, D = x.shape
  G = n_heads // n_kv_heads
  R = cos.shape[1] * 2
  qg = x @ wq.T                                 # (T, 2 * H * D_h)
  k = (x @ wk.T).reshape(T, n_kv_heads, head_dim)
  v = (x @ wv.T).reshape(T, n_kv_heads, head_dim)
  qg_r = qg.reshape(T, n_heads, 2, head_dim)
  q = qg_r[:, :, 0, :]                          # (T, H, D_h)
  gate = qg_r[:, :, 1, :]                       # (T, H, D_h)

  def rmsnorm(t, w):
    inv = 1.0 / np.sqrt(np.mean(t * t, axis=-1, keepdims=True) + eps)
    return t * inv * w

  q = rmsnorm(q, wq_norm)
  k = rmsnorm(k, wk_norm)

  def apply_rope(t):
    t_r, t_p = t[..., :R], t[..., R:]
    half = R // 2
    e, o = t_r[..., :half], t_r[..., half:]
    c, s = cos[:, None, :], sin[:, None, :]
    return np.concatenate([e * c - o * s, o * c + e * s, t_p], axis=-1)

  q = apply_rope(q)
  k = apply_rope(k)

  out_h = np.zeros((T, n_heads, head_dim), dtype=np.float32)
  scale = head_dim ** -0.5
  mask = np.triu(np.full((T, T), -1e30, dtype=np.float32), k=1)
  for h in range(n_heads):
    hk = h // G
    qh = q[:, h, :]                             # (T, D_h)
    kh = k[:, hk, :]                            # (T, D_h)
    vh = v[:, hk, :]                            # (T, D_h)
    scores = (qh @ kh.T) * scale + mask
    scores -= np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    out_h[:, h, :] = probs @ vh

  ag = (out_h * (1.0 / (1.0 + np.exp(-gate)))).reshape(T, n_heads * head_dim)
  return ag @ wo.T


class TestQwen4B2bQSAShard(unittest.TestCase):
  def test_gguf_pad_interleave_qsa_f32_and_q8_exact_parity_cpu(self):
    """Exact math equivalence of 3-way Q-head sharded QSA (G=8 -> padded 9, h_loc=6, kv_loc=2, G_loc=3) vs unsharded."""
    rng = np.random.default_rng(1234)
    D, H, H_kv, D_h, R, T, shard = 256, 16, 2, 256, 64, 5, 3
    G, G_pad = H // H_kv, 9
    G_loc, H_loc = G_pad // shard, H_kv * (G_pad // shard)
    self.assertEqual((G, G_loc, H_loc), (8, 3, 6))

    x = rng.standard_normal((T, D)).astype(np.float32) * 0.5
    wq = rng.standard_normal((2 * H * D_h, D)).astype(np.float32) * 0.1
    wk = rng.standard_normal((H_kv * D_h, D)).astype(np.float32) * 0.1
    wv = rng.standard_normal((H_kv * D_h, D)).astype(np.float32) * 0.1
    wo = rng.standard_normal((D, H * D_h)).astype(np.float32) * 0.1
    wq_norm = rng.uniform(0.5, 1.5, size=(D_h,)).astype(np.float32)
    wk_norm = rng.uniform(0.5, 1.5, size=(D_h,)).astype(np.float32)
    ang = rng.uniform(-1.0, 1.0, size=(T, R // 2)).astype(np.float32)
    cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)

    with Context(DEV="CPU"):
      devs = ("CPU:0", "CPU:1", "CPU:2")
      for label, typ, pack_fn, tol in [
        ("F32", 0, lambda a: a.astype(np.float32).tobytes(), 1e-5),
        ("Q8_0", Q8_0, _pack_q8_0, 1e-5),
      ]:
        wq_raw = Tensor(np.frombuffer(pack_fn(wq), dtype=np.uint8), device="CPU").realize()
        wo_raw = Tensor(np.frombuffer(pack_fn(wo), dtype=np.uint8), device="CPU").realize()
        ent_q = (wq_raw, wq.shape, typ)
        ent_o = (wo_raw, wo.shape, typ)

        # Decode unsharded reference weights (identical dequant for Q8_0!)
        ref_sd = gguf_shard({"q": ent_q, "o": ent_o}, ("CPU",))
        wq_ref = ref_sd["q"].numpy()
        wo_ref = ref_sd["o"].numpy()
        y_ref = _ref_qsa_attention(x, wq_ref, wk, wv, wo_ref, wq_norm, wk_norm, cos, sin, H, H_kv, D_h)

        # Shard via gguf_pad_interleave_qsa
        def tr(name, ent):
          if name == "q": return gguf_pad_interleave_qsa(ent, "attn_q", shard, H, H_kv, D_h), 0
          return gguf_pad_interleave_qsa(ent, "attn_output", shard, H, H_kv, D_h), 1

        sh_sd = gguf_shard({"q": ent_q, "o": ent_o}, devs, transform=tr)
        self.assertEqual(sh_sd["q"].shape, (shard * H_loc * 2 * D_h, D))
        self.assertEqual(sh_sd["q"].uop.axis, 0)
        self.assertEqual(sh_sd["q"].uop.shard_shape, (H_loc * 2 * D_h, D))
        self.assertEqual(sh_sd["o"].shape, (D, shard * H_loc * D_h))
        self.assertEqual(sh_sd["o"].uop.axis, 1)
        self.assertEqual(sh_sd["o"].uop.shard_shape, (D, H_loc * D_h))

        wq_full = sh_sd["q"].to("CPU").numpy()
        wo_full = sh_sd["o"].to("CPU").numpy()

        # Verify zero-padded head on GPU 2 is strictly 0 in both attn_q and attn_output
        wq_r2 = wq_full[2 * H_loc * 2 * D_h : 3 * H_loc * 2 * D_h].reshape(H_kv, G_loc, 2 * D_h, D)
        wo_r2 = wo_full[:, 2 * H_loc * D_h : 3 * H_loc * D_h].reshape(D, H_kv, G_loc, D_h)
        self.assertEqual(float(np.max(np.abs(wq_r2[:, 2]))), 0.0)
        self.assertEqual(float(np.max(np.abs(wo_r2[:, :, 2]))), 0.0)

        # Run 3 independent shards with replicated K, V and sum(0) their partial outputs
        y_parts = []
        for si in range(shard):
          wq_si = wq_full[si * H_loc * 2 * D_h : (si + 1) * H_loc * 2 * D_h]
          wo_si = wo_full[:, si * H_loc * D_h : (si + 1) * H_loc * D_h]
          y_parts.append(_ref_qsa_attention(x, wq_si, wk, wv, wo_si, wq_norm, wk_norm, cos, sin, H_loc, H_kv, D_h))
        y_sh = sum(y_parts)
        diff = float(np.max(np.abs(y_sh - y_ref)))
        self.assertLess(diff, tol, f"{label} sharded QSA mismatch: max_diff={diff}")

  def test_qsa_sharded_with_lora_reduce_false_parity_cpu(self):
    """Verifies LoRA on attn_q + attn_output with head_interleave and apply_lora(..., reduce=False) matches unsharded LoRA."""
    rng = np.random.default_rng(5678)
    D, H, H_kv, D_h, R, rank, shard = 128, 16, 2, 64, 32, 8, 3
    G = H // H_kv
    G_loc, H_loc = 3, 6

    wq = rng.standard_normal((2 * H * D_h, D)).astype(np.float32) * 0.05
    wk = rng.standard_normal((H_kv * D_h, D)).astype(np.float32) * 0.05
    wv = rng.standard_normal((H_kv * D_h, D)).astype(np.float32) * 0.05
    wo = rng.standard_normal((D, H * D_h)).astype(np.float32) * 0.05
    wq_norm = rng.uniform(0.5, 1.5, size=(D_h,)).astype(np.float32)
    wk_norm = rng.uniform(0.5, 1.5, size=(D_h,)).astype(np.float32)

    lora_tensors = {
      "blk.1.attn_q.weight.lora_a": rng.standard_normal((rank, D)).astype(np.float16) * 0.1,
      "blk.1.attn_q.weight.lora_b": rng.standard_normal((2 * H * D_h, rank)).astype(np.float16) * 0.1,
      "blk.1.attn_output.weight.lora_a": rng.standard_normal((rank, H * D_h)).astype(np.float16) * 0.1,
      "blk.1.attn_output.weight.lora_b": rng.standard_normal((D, rank)).astype(np.float16) * 0.1,
    }
    alpha, user_scale = 16.0, 0.75
    eff_s = user_scale * (alpha / rank)

    with tempfile.NamedTemporaryFile(suffix=".gguf") as lf:
      _write_gguf_lora(lf.name, lora_tensors, alpha=alpha)
      with Context(DEV="CPU"):
        devs = ("CPU:0", "CPU:1", "CPU:2")
        ent_q = (Tensor(np.frombuffer(wq.tobytes(), dtype=np.uint8), device="CPU").realize(), wq.shape, 0)
        ent_o = (Tensor(np.frombuffer(wo.tobytes(), dtype=np.uint8), device="CPU").realize(), wo.shape, 0)
        def tr(name, ent):
          if name.endswith("attn_q.weight"): return gguf_pad_interleave_qsa(ent, "attn_q", shard, H, H_kv, D_h), 0
          return gguf_pad_interleave_qsa(ent, "attn_output", shard, H, H_kv, D_h), 1
        sd = gguf_shard({"blk.1.attn_q.weight": ent_q, "blk.1.attn_output.weight": ent_o}, devs, transform=tr)
        target_shapes = {k: tuple(int(s) for s in v.shape) for k, v in sd.items()}
        shard_map = {k: v.uop.axis for k, v in sd.items()}
        head_interleave = {
          "blk.1.attn_q.weight": (H_kv, G, 2 * D_h),
          "blk.1.attn_output.weight": (H_kv, G, D_h),
        }
        lmap = load_loras([(lf.name, user_scale)], devices=devs, shard_map=shard_map,
                          target_shapes=target_shapes, head_interleave=head_interleave)

        # Verify sharded LoRA shapes and axes
        aq, bq, sq = lmap["blk.1.attn_q.weight"]
        ao, bo, so = lmap["blk.1.attn_output.weight"]
        self.assertEqual((aq.shape, aq.uop.axis), ((rank, D), None))
        self.assertEqual((bq.shape, bq.uop.axis, bq.uop.shard_shape), ((rank, shard * H_loc * 2 * D_h), 1, (rank, H_loc * 2 * D_h)))
        self.assertEqual((ao.shape, ao.uop.axis, ao.uop.shard_shape), ((rank, shard * H_loc * D_h), 1, (rank, H_loc * D_h)))
        self.assertEqual((bo.shape, bo.uop.axis), ((rank, D), None))

        # Verify zero-padded head columns in LoRA A_cat (attn_output) and B_t_cat (attn_q) are strictly 0
        bq_r2 = bq.to("CPU").numpy()[:, 2 * H_loc * 2 * D_h : 3 * H_loc * 2 * D_h].reshape(rank, H_kv, G_loc, 2 * D_h)
        ao_r2 = ao.to("CPU").numpy()[:, 2 * H_loc * D_h : 3 * H_loc * D_h].reshape(rank, H_kv, G_loc, D_h)
        self.assertEqual(float(np.max(np.abs(bq_r2[:, :, 2]))), 0.0)
        self.assertEqual(float(np.max(np.abs(ao_r2[:, :, 2]))), 0.0)

        # Compare end-to-end attention output WITH LoRA for T=1 (decode F32 LoRA) and T=16 (prefill F16 LoRA)
        wq_eff = wq + eff_s * (lora_tensors["blk.1.attn_q.weight.lora_b"].astype(np.float32) @ lora_tensors["blk.1.attn_q.weight.lora_a"].astype(np.float32))
        wo_eff = wo + eff_s * (lora_tensors["blk.1.attn_output.weight.lora_b"].astype(np.float32) @ lora_tensors["blk.1.attn_output.weight.lora_a"].astype(np.float32))

        for T_cur, tol in ((1, 1e-4), (16, 1.5e-2)):
          x_np = rng.standard_normal((T_cur, D)).astype(np.float32) * 0.5
          ang = rng.uniform(-1.0, 1.0, size=(T_cur, R // 2)).astype(np.float32)
          cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
          y_ref = _ref_qsa_attention(x_np, wq_eff, wk, wv, wo_eff, wq_norm, wk_norm, cos, sin, H, H_kv, D_h)

          # Sharded attn_q + LoRA
          x_t = Tensor(x_np[None, :, :]).shard(devs).realize()
          qg_base = x_t.matmul(sd["blk.1.attn_q.weight"].T)
          qg_sh = apply_lora(x_t, qg_base, lmap["blk.1.attn_q.weight"]).realize()
          self.assertEqual(qg_sh.uop.axis, 2)
          qg_np = qg_sh.to("CPU").numpy()[0]

          # Per-shard attention + gate -> ag (note: GPU 2 padded head has non-zero ag = 0.5 * mean(V)!)
          ag_shards = []
          for si in range(shard):
            qg_si = qg_np[:, si * H_loc * 2 * D_h : (si + 1) * H_loc * 2 * D_h]
            # Run attention + gate without output projection (pass identity wo)
            eye_o = np.eye(H_loc * D_h, dtype=np.float32)
            # Extract ag by passing precomputed qg through reference norm/rope/attn/gate
            k_np = (x_np @ wk.T).reshape(T_cur, H_kv, D_h)
            v_np = (x_np @ wv.T).reshape(T_cur, H_kv, D_h)
            qgr = qg_si.reshape(T_cur, H_loc, 2, D_h)
            q_s, g_s = qgr[:, :, 0, :], qgr[:, :, 1, :]
            q_s = q_s * (1.0 / np.sqrt(np.mean(q_s * q_s, axis=-1, keepdims=True) + 1e-6)) * wq_norm
            k_s = k_np * (1.0 / np.sqrt(np.mean(k_np * k_np, axis=-1, keepdims=True) + 1e-6)) * wk_norm
            def rope(t):
              tr_, tp_ = t[..., :R], t[..., R:]
              e_, o_ = tr_[..., :R // 2], tr_[..., R // 2:]
              return np.concatenate([e_ * cos[:, None, :] - o_ * sin[:, None, :], o_ * cos[:, None, :] + e_ * sin[:, None, :], tp_], axis=-1)
            q_s, k_s = rope(q_s), rope(k_s)
            mask = np.triu(np.full((T_cur, T_cur), -1e30, dtype=np.float32), k=1)
            oh = np.zeros((T_cur, H_loc, D_h), dtype=np.float32)
            for h in range(H_loc):
              hk = h // G_loc
              sc = (q_s[:, h, :] @ k_s[:, hk, :].T) * (D_h ** -0.5) + mask
              sc -= np.max(sc, axis=-1, keepdims=True)
              pr = np.exp(sc); pr /= np.sum(pr, axis=-1, keepdims=True)
              oh[:, h, :] = pr @ v_np[:, hk, :]
            ag_shards.append((oh * (1.0 / (1.0 + np.exp(-g_s)))).reshape(T_cur, H_loc * D_h))

          # Confirm padded head ag on GPU 2 is indeed non-zero (validating zero-masking in W_o and LoRA A_cat!)
          pad_ag_r2 = ag_shards[2].reshape(T_cur, H_kv, G_loc, D_h)[:, :, 2, :]
          self.assertGreater(float(np.max(np.abs(pad_ag_r2))), 1e-4)

          ag_full = np.concatenate(ag_shards, axis=-1)[None, :, :]
          ag_t = Tensor(ag_full).shard(devs, 2).realize()
          # Simulate _lin(..., reduce=False): local partial base matmul on axis=0 + apply_lora(..., reduce=False)
          wo_full = sd["blk.1.attn_output.weight"].to("CPU").numpy()
          base_parts = np.stack([(ag_shards[si] @ wo_full[:, si * H_loc * D_h : (si + 1) * H_loc * D_h].T)[None, :, :] for si in range(shard)], axis=0)
          out_loc = Tensor(base_parts).shard(devs, 0).realize()
          out_loc_lora = apply_lora(ag_t, out_loc, lmap["blk.1.attn_output.weight"], reduce=False)
          self.assertEqual(out_loc_lora.uop.axis, 0)
          self.assertEqual(out_loc_lora.shape, (shard, 1, T_cur, D))
          y_got = out_loc_lora.sum(0).to("CPU").numpy()[0]
          diff = float(np.max(np.abs(y_got - y_ref)))
          self.assertLess(diff, tol, f"T={T_cur} LoRA reduce=False parity mismatch: max_diff={diff}")

  def test_sparse_qsa_4wave_splitkv_algorithm_parity_cpu(self):
    """Verifies mathematical equivalence of the 4-wave split-KV 2x2 pool-batched merge algorithm across edge cases."""
    rng = np.random.default_rng(9001)
    D_h, G, K_pools, N_p, max_pages, PAGE = 256, 3, 16, 48, 32, 64
    scale_l2 = math.log2(math.e) * (D_h ** -0.5)

    for kpool in (4, 2):
      sp_cap = K_pools * kpool
      N_kv = max_pages * PAGE
      k_full = rng.standard_normal((N_kv, D_h)).astype(np.float32) * 0.25
      v_full = rng.standard_normal((N_kv, D_h)).astype(np.float32) * 0.25
      q_all = rng.standard_normal((G, D_h)).astype(np.float32) * 0.25
      bt = rng.permutation(max_pages).astype(np.int32)

      for n_tot, use_sp, inject_invalid in [
        (0, True, False),
        (3, False, False),
        (11, False, False),
        (sp_cap + 0, True, False),
        (sp_cap + 1, True, False),
        (sp_cap + 3, True, True),
      ]:
        n_comp = (n_tot // kpool) if not use_sp else (K_pools + 5)
        sel = rng.integers(0, N_p, size=(K_pools,), dtype=np.int32)
        if inject_invalid:
          sel[0] = -1
          sel[3] = N_p + 2

        def resolve_slot(j):
          slot = j
          if use_sp:
            if j < sp_cap:
              pi = int(sel[j // kpool])
              if pi < 0 or pi >= N_p: return -1
              slot = pi * kpool + (j % kpool)
            else:
              slot = n_comp * kpool + (j - sp_cap)
          lpg = slot >> 6
          if slot < 0 or lpg >= max_pages: return -1
          phys = (int(bt[lpg]) << 6) | (slot & 63)
          return phys if 0 <= phys < N_kv else -1

        # Exact single-pass reference
        ref = np.zeros((G, D_h), dtype=np.float32)
        slots = [s for j in range(n_tot) if (s := resolve_slot(j)) >= 0]
        if slots:
          ks = k_full[slots]
          vs = v_full[slots]
          for g in range(G):
            sc = (ks @ q_all[g]) * scale_l2
            mx = np.max(sc)
            pw = np.exp2(sc - mx)
            ref[g] = (pw @ vs) / np.sum(pw)

        # Simulate 4-wave split-KV 2x2 pool-batched merge
        m_w = np.full((4, G), -1e30, dtype=np.float32)
        ls_w = np.zeros((4, G), dtype=np.float32)
        o_w = np.zeros((4, G, D_h), dtype=np.float32)
        n_blk4 = (n_tot + 3) >> 2
        for w in range(4):
          for b4 in range(w, n_blk4, 4):
            j0 = b4 << 2
            sl = [resolve_slot(j0 + t) if (j0 + t) < n_tot else -1 for t in range(4)]
            for sb in (0, 2):
              s0, s1 = sl[sb], sl[sb + 1]
              if s0 < 0 and s1 < 0: continue
              sv = np.full((G, 2), -1e30, dtype=np.float32)
              for t, st in enumerate((s0, s1)):
                if st >= 0:
                  for g in range(G):
                    sv[g, t] = float(np.dot(q_all[g], k_full[st])) * scale_l2
              for g in range(G):
                mb = max(sv[g, 0], sv[g, 1])
                mn = max(mb, m_w[w, g])
                al = math.exp2(m_w[w, g] - mn) if m_w[w, g] > -1e29 else 0.0
                p0 = math.exp2(sv[g, 0] - mn) if sv[g, 0] > -1e29 else 0.0
                p1 = math.exp2(sv[g, 1] - mn) if sv[g, 1] > -1e29 else 0.0
                ls_w[w, g] = ls_w[w, g] * al + (p0 + p1)
                m_w[w, g] = mn
                o_w[w, g] *= al
                if s0 >= 0: o_w[w, g] += p0 * v_full[s0]
                if s1 >= 0: o_w[w, g] += p1 * v_full[s1]
        got = np.zeros((G, D_h), dtype=np.float32)
        for g in range(G):
          mm = float(np.max(m_w[:, g]))
          scw = np.array([math.exp2(m_w[w, g] - mm) if m_w[w, g] > -1e29 else 0.0 for w in range(4)], dtype=np.float32)
          ltot = float(np.sum(ls_w[:, g] * scw))
          inv = (1.0 / ltot) if ltot > 0.0 else 0.0
          got[g] = np.sum(o_w[:, g, :] * scw[:, None], axis=0) * inv
        diff = float(np.max(np.abs(got - ref)))
        self.assertLess(diff, 1e-5, f"kpool={kpool} n_tot={n_tot} use_sp={use_sp} inv={inject_invalid}: diff={diff}")

  def test_qwen4_b2b_shard3_qsa_sharded_null_gfx900_single_and_paged_with_lora_and_killswitch(self):
    """Full DEV=NULL:HIP:gfx900 lowering of B2b shard=3 with QSA Q-head sharding, LoRAs, MTP=2, B2B_MAX_CS=512, n_slots=1 & n_slots=4."""
    D, C_hc, R_hc, H, H_kv, D_h, V, ctx = 2048, 4, 256, 16, 2, 256, 4096, 2048
    H_e, H_sh, E, I_h, I_d = 512, 512, 18, 4, 128
    H_k, H_v, D_k, D_v, K_c = 12, 36, 128, 128, 4
    qd, vd = H_k * D_k, H_v * D_v
    conv_ch = 2 * qd + vd
    ple_mults, ple_vs, ple_hd, ple_k = [17, 31, 53], [19, 23, 29, 31], 128, 4

    def make_entries():
      kv = {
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
      entries = {}
      def add_q8(name, shape):
        entries[name] = (Tensor.empty((prod(shape) // 32) * 34, dtype=dtypes.uint8, device="NULL").realize(), shape, 8)
      def add_q6k(name, shape):
        entries[name] = (Tensor.empty((prod(shape) // 256) * 210, dtype=dtypes.uint8, device="NULL").realize(), shape, 14)
      def add_f(name, shape, bf16=False):
        dt = dtypes.bfloat16 if bf16 else dtypes.float32
        entries[name] = (Tensor.empty(prod(shape) * dt.itemsize, dtype=dtypes.uint8, device="NULL").realize(), shape, 30 if bf16 else 0)

      add_q8("token_embd.weight", (V, D))
      add_q8("output.weight", (V, D))
      add_f("output_hc_norm.weight", (C_hc * D,))
      add_q8("output_hc_down.weight", (R_hc, C_hc * D))
      add_q8("output_hc_up.weight", (C_hc * D, R_hc))
      add_f("nextn.enorm.weight", (D,))
      add_f("nextn.hnorm.weight", (C_hc * D,))
      ple_entry = (Tensor.empty((sum(ple_vs) * ple_hd // 32) * 34, dtype=dtypes.uint8, device="CPU").realize(), (sum(ple_vs), ple_hd), 8)
      for i in (0, 1, 2):
        p = f"blk.{i}."
        if i == 2:
          add_f(p + "nextn.eh_proj.weight", (D, 2 * D))
          add_f(p + "nextn.enorm.weight", (D,))
          add_f(p + "nextn.hnorm.weight", (C_hc * D,))
          add_f(p + "nextn.hc_head_norm.weight", (C_hc * D,))
          add_q8(p + "nextn.hc_head_down.weight", (R_hc, C_hc * D))
          add_q8(p + "nextn.hc_head_up.weight", (C_hc * D, R_hc))
        add_f(p + "hc_attn_norm.weight", (C_hc * D,))
        add_q8(p + "hc_attn_down_inject.weight", (R_hc + C_hc, C_hc * D))
        add_q8(p + "hc_attn_up.weight", (C_hc * D, R_hc))
        add_f(p + "hc_ffn_norm.weight", (C_hc * D,))
        add_q8(p + "hc_ffn_down_inject.weight", (R_hc + C_hc, C_hc * D))
        add_q8(p + "hc_ffn_up.weight", (C_hc * D, R_hc))
        add_f(p + "ffn_gate_inp.weight", (E, D))
        add_q6k(p + "ffn_gate_exps.weight", (E, H_e, D))
        add_q6k(p + "ffn_up_exps.weight", (E, H_e, D))
        add_q6k(p + "ffn_down_exps.weight", (E, D, H_e))
        add_q8(p + "ffn_gate_shexp.weight", (H_sh, D))
        add_q8(p + "ffn_up_shexp.weight", (H_sh, D))
        add_q8(p + "ffn_down_shexp.weight", (D, H_sh))
        add_f(p + "ffn_gate_inp_shexp.weight", (D,))
        if i == 0:
          add_q8(p + "attn_qkv_gate.weight", (conv_ch + vd, D))
          add_q8(p + "ssm_beta_alpha.weight", (2 * H_v, D))
          add_f(p + "ssm_dt.bias", (H_v,))
          add_f(p + "ssm_a", (H_v,))
          add_f(p + "ssm_conv1d.weight", (conv_ch, K_c))
          add_f(p + "ssm_norm.weight", (D_v,))
          add_q8(p + "ssm_out.weight", (D, vd))
        else:
          if i == 1:
            ple_in = len(ple_vs) * ple_hd
            add_f(p + "ple_key.weight", (C_hc * D, ple_in), bf16=True)
            add_f(p + "ple_value.weight", (D, ple_in), bf16=True)
            for k in ("ple_norm_key", "ple_norm_query", "ple_norm_conv"): add_f(p + k + ".weight", (C_hc * D,))
            add_f(p + "ple_conv1d.weight", (C_hc * D, ple_k))
          add_q8(p + "attn_q.weight", (2 * H * D_h, D))
          for k in ("attn_k", "attn_v"): add_q8(p + k + ".weight", (H_kv * D_h, D))
          add_q8(p + "attn_output.weight", (D, H * D_h))
          for k in ("attn_q_norm", "attn_k_norm"): add_f(p + k + ".weight", (D_h,))
          add_f(p + "indexer.q_proj.weight", (I_h * I_d, D), bf16=True)
          add_f(p + "indexer.k_proj.weight", (I_d, D), bf16=True)
          for k in ("indexer.q_norm", "indexer.k_norm"): add_f(p + k + ".weight", (I_d,))
      return kv, entries, ple_entry

    # Create synthetic LoRA matching Qwen4 production LoRAs (attn_q, attn_k, attn_v, attn_output + output.weight)
    lora_np = {
      "blk.1.attn_q.weight.lora_a": np.zeros((16, D), dtype=np.float16),
      "blk.1.attn_q.weight.lora_b": np.zeros((2 * H * D_h, 16), dtype=np.float16),
      "blk.1.attn_k.weight.lora_a": np.zeros((16, D), dtype=np.float16),
      "blk.1.attn_k.weight.lora_b": np.zeros((H_kv * D_h, 16), dtype=np.float16),
      "blk.1.attn_v.weight.lora_a": np.zeros((16, D), dtype=np.float16),
      "blk.1.attn_v.weight.lora_b": np.zeros((H_kv * D_h, 16), dtype=np.float16),
      "blk.1.attn_output.weight.lora_a": np.zeros((16, H * D_h), dtype=np.float16),
      "blk.1.attn_output.weight.lora_b": np.zeros((D, 16), dtype=np.float16),
      "output.weight.lora_a": np.zeros((16, D), dtype=np.float16),
      "output.weight.lora_b": np.zeros((V, 16), dtype=np.float16),
    }

    with tempfile.NamedTemporaryFile(suffix=".gguf") as lf:
      _write_gguf_lora(lf.name, lora_np, alpha=16.0)

      # 1) Default QWEN4_B2B_SHARD_QSA=1 with B2B_MAX_CS=512, LoRAs, MTP=2, BOTH n_slots=1 and n_slots=4
      with Context(DEV="NULL:HIP:gfx900", SLOP=2, KV_Q8=1, TOPK_SAMPLE=1, B2B_MAX_CS=512, QWEN4_B2B_SHARD_QSA=1), \
           patch("tinygrad.llm.ops.amd_target", return_value=(9, 0, 0)):
        kv, entries, ple_entry = make_entries()
        weights, lmap, _, _ = load_gguf_weights(kv, entries, shard=3, keep_mtp=True, loras=[(lf.name, 1.0)])
        for blk in (1, 2):
          wq_t = weights[f"blk.{blk}.attn_q.weight"]
          wo_t = weights[f"blk.{blk}.attn_output.weight"]
          wk_t = weights[f"blk.{blk}.attn_k.weight"]
          self.assertEqual((wq_t.shape, wq_t.uop.axis, wq_t.uop.shard_shape), ((9216, 2048), 0, (3072, 2048)))
          self.assertEqual((wo_t.shape, wo_t.uop.axis, wo_t.uop.shard_shape), ((2048, 4608), 1, (2048, 1536)))
          self.assertEqual((wk_t.shape, wk_t.uop.axis), ((512, 2048), None))
        self.assertEqual(lmap["blk.1.attn_q.weight"][1].uop.shard_shape, (16, 3072))
        self.assertEqual(lmap["blk.1.attn_output.weight"][0].uop.shard_shape, (16, 1536))

        # n_slots=1 (unpaged) with prefill cs=64, cs=512 + decode + MTP
        r1 = qwen4_mod.build(kv, weights, max_context=ctx, ple_entry=ple_entry, loras=lmap, mtp=2, n_slots=1)
        self.assertIn(512, r1._buckets)
        r1.prefill_range([1] * 64, 0, 64, 0.0, chunk_size=64)
        r1.prefill_range([1] * 576, 64, 576, 0.0, chunk_size=512)
        r1.decode_one(1, 576, [1] * 577, 0.0)

        # n_slots=4 (unified paged KV) with static decode B=1, 4 + prefill cs=512 + MTP
        r4 = qwen4_mod.build(kv, weights, max_context=ctx, ple_entry=ple_entry, loras=lmap, mtp=2, n_slots=4)
        self.assertEqual(sorted(r4.static_batch_jits.keys()), [1, 2, 3, 4])
        self.assertIn(512, r4._buckets)
        for B in (1, 4):
          r4.decode_batch(tuple(range(B)), [1] * B, [5 + j * 7 for j in range(B)], [[1] * (6 + j * 7) for j in range(B)], [0.0] * B)
        r4.slot_runners[0].prefill_range([1] * 512, 0, 512, 0.0, chunk_size=512)

      # 2) Kill switch QWEN4_B2B_SHARD_QSA=0 keeps attn_q/attn_output replicated
      with Context(DEV="NULL:HIP:gfx900", SLOP=2, KV_Q8=1, TOPK_SAMPLE=1, QWEN4_B2B_SHARD_QSA=0), \
           patch("tinygrad.llm.ops.amd_target", return_value=(9, 0, 0)):
        kv0, entries0, ple_entry0 = make_entries()
        w0, l0, _, _ = load_gguf_weights(kv0, entries0, shard=3, keep_mtp=True, loras=[(lf.name, 1.0)])
        self.assertEqual((w0["blk.1.attn_q.weight"].shape, w0["blk.1.attn_q.weight"].uop.axis), ((8192, 2048), None))
        self.assertEqual((w0["blk.1.attn_output.weight"].shape, w0["blk.1.attn_output.weight"].uop.axis), ((2048, 4096), None))
        self.assertEqual((l0["blk.1.attn_q.weight"][1].shape, l0["blk.1.attn_q.weight"][1].uop.axis), ((16, 8192), None))
        r0 = qwen4_mod.build(kv0, w0, max_context=ctx, ple_entry=ple_entry0, loras=l0, mtp=2, n_slots=1)
        r0.prefill_range([1] * 64, 0, 64, 0.0, chunk_size=64)

  def test_gfx900_g3_qsa_kernels_elf_zero_spills_zero_flat_and_vgpr_budget(self):
    """Offline comgr compile (pure CPU, no GPU) verifying 0 B spills, 0 flat ops, and <=48 VGPRs for G=3 sparse prefill."""
    from tinygrad.runtime.support.compiler_amd import compile_hip
    with Context(DEV="NULL:HIP:gfx900"):
      renderer = Device["NULL"].renderer

      def check_elf(u, max_vgpr: int, label: str):
        prg = to_program(u, renderer)
        src = next(x.arg for x in prg.src if x.op is Ops.SOURCE)
        elf = compile_hip(src, "gfx900")
        with tempfile.NamedTemporaryFile(suffix=".elf") as f:
          f.write(elf); f.flush()
          notes = subprocess.check_output(["/opt/rocm/llvm/bin/llvm-readobj", "--notes", f.name], text=True)
          dis = subprocess.check_output(["/opt/rocm/llvm/bin/llvm-objdump", "-d", f.name], text=True)
        info = {}
        for ln in notes.splitlines():
          for k in (".vgpr_count:", ".sgpr_count:", ".group_segment_fixed_size:", ".private_segment_fixed_size:", ".vgpr_spill_count:", ".sgpr_spill_count:"):
            if k in ln: info[k.strip(".:")] = int(ln.split(k, 1)[1].strip())
        n_flat = sum(1 for ln in dis.splitlines() if "\tflat_" in ln)
        self.assertEqual(info["private_segment_fixed_size"], 0, f"{label}: non-zero scratch {info}")
        self.assertEqual(info["vgpr_spill_count"], 0, f"{label}: VGPR spill {info}")
        self.assertEqual(info["sgpr_spill_count"], 0, f"{label}: SGPR spill {info}")
        self.assertEqual(n_flat, 0, f"{label}: {n_flat} flat ops")
        self.assertLessEqual(info["vgpr_count"], max_vgpr, f"{label}: vgpr={info['vgpr_count']} > {max_vgpr}")

      check_elf(QK.gfx900_qk_norm_rope_kv_q8(6, 2, 256, 64, 512, 8192, 8192, eps=1e-6, qg_dt=dtypes.half, k_dt=dtypes.half, v_dt=dtypes.half, wq_dt=dtypes.float32, wk_dt=dtypes.float32, paged=True), 32, "qk_norm_rope_kv_q8_g3")
      check_elf(QK.gfx900_qsa_flash_prefill_q8(2, 3, 256, 512, 8192, 4, 512, 2048, skip_sparse=True, paged=True), 256, "flash_prefill_q8_g3")
      for G, max_v in ((1, 48), (2, 48), (3, 48), (4, 64), (8, 64)):
        for paged in (False, True):
          check_elf(QK.gfx900_qsa_flash_sparse_prefill_q8(2, G, 256, 512, 8192, 4, 512, 2048, paged=paged), max_v, f"sparse_prefill_q8_g{G}_p{int(paged)}")
      check_elf(QK.gfx900_qsa_flash_sparse_prefill_q8(2, 3, 256, 512, 8192, 2, 512, 2048, paged=True), 48, "sparse_prefill_q8_g3_kp2")
      check_elf(QK.gfx900_qsa_flash_decode_q8(2, 3, 256, 8192, 4, 512, 2048, 48, T_pad=1, paged=True), 48, "decode_q8_g3_t1")
      check_elf(QK.gfx900_qsa_flash_decode_q8(2, 3, 256, 8192, 4, 512, 2048, 16, T_pad=4, paged=True, batched=True), 48, "decode_q8_g3_t4_batched")


if __name__ == "__main__":
  unittest.main()
