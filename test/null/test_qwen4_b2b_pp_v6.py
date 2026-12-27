import io, math, os, re, struct, subprocess, tempfile, unittest
from collections import Counter
from contextlib import redirect_stdout
from unittest.mock import patch
import numpy as np

from tinygrad import Device, Tensor, UOp, dtypes
from tinygrad.codegen import to_program
from tinygrad.helpers import Context
from tinygrad.llm.gguf import Q8_0
from tinygrad.llm.model import load_gguf_weights
from tinygrad.uop.ops import Ops
from slopkernels.models import qwen4 as qwen4_mod
from slopkernels.models.qwen4 import kernels as QK


def _write_gguf_lora(path: str, tensors: dict[str, np.ndarray], alpha: float = 16.0) -> None:
  def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b
  hdr = bytearray(b"GGUF")
  hdr += struct.pack("<IQQ", 3, len(tensors), 3)
  hdr += pack_str("general.type") + struct.pack("<I", 8) + pack_str("adapter")
  hdr += pack_str("adapter.type") + struct.pack("<I", 8) + pack_str("lora")
  hdr += pack_str("adapter.lora.alpha") + struct.pack("<If", 6, alpha)
  align, data_blobs, cur_off = 32, [], 0
  for name, arr in tensors.items():
    a16 = np.ascontiguousarray(arr, dtype=np.float16)
    hdr += pack_str(name) + struct.pack("<I", a16.ndim)
    for d in reversed(a16.shape): hdr += struct.pack("<Q", int(d))
    hdr += struct.pack("<IQ", 1, cur_off)
    blob = a16.tobytes()
    pad = (-len(blob)) % align
    data_blobs.append(blob + b"\x00" * pad)
    cur_off += len(blob) + pad
  hdr += b"\x00" * ((-len(hdr)) % align)
  with open(path, "wb") as f:
    f.write(hdr)
    for b in data_blobs: f.write(b)


def _quantize_kv_q8_split(kv_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Split-tensor Q8_0 quantization matching gfx900_qk_norm_rope_kv_q8: (2, H_kv, N, 256) -> int8 + half[8]."""
  sh = kv_f32.shape
  blks = kv_f32.reshape(*sh[:-1], sh[-1] // 32, 32).astype(np.float32)
  mx = np.max(np.abs(blks), axis=-1)
  sc = (mx / 127.0).astype(np.float16)
  sf = sc.astype(np.float32)
  inv = np.where(sf > 0.0, 1.0 / sf, 0.0)
  qs = np.clip(np.rint(blks * inv[..., None]), -127, 127).astype(np.int8).reshape(sh)
  return qs, sc


def _ref_grouped_topk(scores: np.ndarray, sp: int, vtok: int, kpool: int, K_pools: int, sel_group: int) -> np.ndarray:
  """Exact reference for qsa_indexer_topk(..., sel_group)."""
  T_pad, N_p = scores.shape
  out = np.full((T_pad, K_pools), -1, dtype=np.int32)
  for grp in range(T_pad // sel_group):
    t0 = grp * sel_group
    if t0 >= vtok: continue
    t_last = min(t0 + sel_group - 1, vtok - 1)
    n_comp_g = min((sp + t0 + 1) // kpool, N_p)
    if n_comp_g <= K_pools: continue
    grp_sc = np.max(scores[t0 : t_last + 1, :n_comp_g], axis=0)
    valid_p = np.where(np.isfinite(grp_sc))[0]
    order = valid_p[np.argsort(-grp_sc[valid_p], kind="stable")]
    chosen = order[:K_pools].astype(np.int32)
    for sg in range(sel_group):
      out[t0 + sg, : len(chosen)] = chosen
  return out


def _sim_grouped_sparse_prefill_q8(q_f16: np.ndarray, kv_i8: np.ndarray, kv_s: np.ndarray, sel_pools: np.ndarray,
                                   sp: int, vtok: int, kpool: int, K_pools: int, sel_group: int,
                                   block_table: np.ndarray | None = None) -> np.ndarray:
  """Exact step-by-step CPU simulation of gfx900_qsa_flash_sparse_prefill_q8(..., sel_group) including
  16-token LDS tiling, FP16 dequant, online exp2 softmax, page-table lookup, and per-token causal mask slot_log <= sp+tok."""
  H_kv, N_kv, D_h = kv_i8.shape[1], kv_i8.shape[2], kv_i8.shape[3]
  H, T_pad = q_f16.shape[0], q_f16.shape[1]
  G = H // H_kv
  N_p = (N_kv + kpool - 1) // kpool
  sp_cap = K_pools * kpool
  scale_l2 = math.log2(math.e) * (D_h ** -0.5)
  out = np.zeros((H, T_pad, D_h), dtype=np.float32)

  # Pre-dequant FP16 K/V matching the exact perm + neg1152 + scale formula
  k_f16 = (kv_i8[0].astype(np.float16).reshape(H_kv, N_kv, 8, 32) * kv_s[0][..., None]).reshape(H_kv, N_kv, D_h)
  v_f16 = (kv_i8[1].astype(np.float16).reshape(H_kv, N_kv, 8, 32) * kv_s[1][..., None]).reshape(H_kv, N_kv, D_h)

  for h_kv in range(H_kv):
    for grp in range(T_pad // sel_group):
      t0 = grp * sel_group
      tok_base = (t0 // 64) * 64
      max_tok = min(tok_base + 63, vtok - 1)
      max_comp = ((sp + max_tok + 1) // kpool) if tok_base < vtok else 0
      if not (t0 < vtok and max_comp > K_pools): continue
      t_last = min(t0 + sel_group - 1, vtok - 1)
      qpos_max = sp + t_last
      n_comp_g = (sp + t0 + 1) // kpool
      use_sp = n_comp_g > K_pools
      n_tot = (sp_cap + (qpos_max + 1 - n_comp_g * kpool)) if use_sp else (qpos_max + 1)
      sp_row = sel_pools[t0]

      m = np.full((sel_group, G), -1e30, dtype=np.float32)
      ls = np.zeros((sel_group, G), dtype=np.float32)
      o = np.zeros((sel_group, G, D_h), dtype=np.float32)

      for jb in range(0, n_tot, 16):
        slot_lds = np.full(16, -1, dtype=np.int32)
        k_tile = np.zeros((16, D_h), dtype=np.float16)
        v_tile = np.zeros((16, D_h), dtype=np.float16)
        for vr in range(16):
          j = jb + vr
          ok = j < n_tot
          slot_log = j
          if ok and use_sp:
            if j < sp_cap:
              pi = int(sp_row[j // kpool])
              if pi < 0 or pi >= N_p: ok = False
              else: slot_log = pi * kpool + (j % kpool)
            else:
              slot_log = n_comp_g * kpool + (j - sp_cap)
          if slot_log < 0 or slot_log > qpos_max: ok = False
          slot = slot_log
          if ok and block_table is not None:
            lpg = slot >> 6
            if slot < 0 or lpg >= len(block_table): ok = False
            else: slot = (int(block_table[lpg]) << 6) | (slot & 63)
          if slot < 0 or slot >= N_kv: ok = False
          slot_lds[vr] = slot_log if ok else -1
          if ok:
            k_tile[vr] = k_f16[h_kv, slot]
            v_tile[vr] = v_f16[h_kv, slot]

        for ti in range(sel_group):
          tok = t0 + ti
          if tok >= vtok: continue
          qpos = sp + tok
          ok_mask = (slot_lds >= 0) & (slot_lds <= qpos)
          for g in range(G):
            qv = q_f16[h_kv * G + g, tok].astype(np.float32)
            dots = k_tile.astype(np.float32) @ qv
            sv = np.where(ok_mask, dots * scale_l2, -1e30).astype(np.float32)
            m_new = max(float(np.max(sv)), float(m[ti, g]))
            al = math.exp2(float(m[ti, g]) - m_new) if m[ti, g] > -1e29 else 0.0
            pv = np.where(sv > -1e29, np.exp2(sv - m_new), 0.0).astype(np.float32)
            ls[ti, g] = ls[ti, g] * al + float(np.sum(pv))
            m[ti, g] = m_new
            o[ti, g] = o[ti, g] * al + (pv.astype(np.float16).astype(np.float32) @ v_tile.astype(np.float32))

      for ti in range(sel_group):
        tok = t0 + ti
        if tok >= vtok: continue
        for g in range(G):
          inv = 1.0 / ls[ti, g] if ls[ti, g] > 0.0 else 0.0
          out[h_kv * G + g, tok] = o[ti, g] * inv
  return out


def _ref_exact_grouped_attention(q_f16: np.ndarray, kv_i8: np.ndarray, kv_s: np.ndarray, sel_pools: np.ndarray,
                                 sp: int, vtok: int, kpool: int, K_pools: int, sel_group: int,
                                 block_table: np.ndarray | None = None) -> np.ndarray:
  """Direct FP64 reference over the exact causal set of tokens attended by each token in the group."""
  H_kv, N_kv, D_h = kv_i8.shape[1], kv_i8.shape[2], kv_i8.shape[3]
  H, T_pad = q_f16.shape[0], q_f16.shape[1]
  G = H // H_kv
  N_p = (N_kv + kpool - 1) // kpool
  scale = D_h ** -0.5
  k_f = (kv_i8[0].astype(np.float16).reshape(H_kv, N_kv, 8, 32) * kv_s[0][..., None]).reshape(H_kv, N_kv, D_h).astype(np.float64)
  v_f = (kv_i8[1].astype(np.float16).reshape(H_kv, N_kv, 8, 32) * kv_s[1][..., None]).reshape(H_kv, N_kv, D_h).astype(np.float64)
  out = np.zeros((H, T_pad, D_h), dtype=np.float32)

  for h_kv in range(H_kv):
    for grp in range(T_pad // sel_group):
      t0 = grp * sel_group
      tok_base = (t0 // 64) * 64
      max_tok = min(tok_base + 63, vtok - 1)
      max_comp = ((sp + max_tok + 1) // kpool) if tok_base < vtok else 0
      if not (t0 < vtok and max_comp > K_pools): continue
      t_last = min(t0 + sel_group - 1, vtok - 1)
      n_comp_g = (sp + t0 + 1) // kpool
      use_sp = n_comp_g > K_pools
      cand_log = []
      if use_sp:
        for pi in sel_pools[t0]:
          pi = int(pi)
          if 0 <= pi < N_p:
            for r in range(kpool): cand_log.append(pi * kpool + r)
        for s in range(n_comp_g * kpool, sp + t_last + 1): cand_log.append(s)
      else:
        cand_log = list(range(sp + t_last + 1))

      for ti in range(sel_group):
        tok = t0 + ti
        if tok >= vtok: continue
        qpos = sp + tok
        phys_slots = []
        for sl in cand_log:
          if 0 <= sl <= qpos:
            ps = sl if block_table is None else ((int(block_table[sl >> 6]) << 6) | (sl & 63))
            if 0 <= ps < N_kv: phys_slots.append(ps)
        if not phys_slots: continue
        ks = k_f[h_kv, phys_slots]
        vs = v_f[h_kv, phys_slots]
        for g in range(G):
          qv = q_f16[h_kv * G + g, tok].astype(np.float64)
          sc = (ks @ qv) * scale
          sc -= np.max(sc)
          w = np.exp(sc)
          w /= np.sum(w)
          out[h_kv * G + g, tok] = (w @ vs).astype(np.float32)
  return out


def _make_b2b_model(ctx: int = 4096, n_blk: int = 2, with_ple: bool = True, with_mtp: bool = True):
  D, H, H_kv, D_h, R_d = 2048, 16, 2, 256, 64
  C_hc, R_hc = 4, 256
  n_k, n_v, dk, dv = 8, 24, 128, 128
  E, K_e, H_ffn, H_sh = 12, 4, 512, 1536
  H_i, D_i, V = 4, 128, 12288

  def q8(shape):
    nblk = (int(np.prod(shape)) + 31) // 32
    return Tensor.zeros(nblk * 34, dtype=dtypes.uint8).realize(), shape, Q8_0
  def f32(shape):
    return Tensor.zeros(int(np.prod(shape)) * 4, dtype=dtypes.uint8).realize(), shape, 0

  kv = {
    "general.architecture": "qwen4exp",
    "qwen4exp.block_count": n_blk + (1 if with_mtp else 0),
    "qwen4exp.nextn_predict_layers": 1 if with_mtp else 0,
    "qwen4exp.embedding_length": D,
    "qwen4exp.attention.head_count": H,
    "qwen4exp.attention.head_count_kv": H_kv,
    "qwen4exp.attention.key_length": D_h,
    "qwen4exp.rope.dimension_count": R_d,
    "qwen4exp.rope.freq_base": 10000000.0,
    "qwen4exp.context_length": ctx,
    "qwen4exp.attention.layer_norm_rms_epsilon": 1e-6,
    "qwen4exp.attention.recurrent_layers": [1 if i % 2 == 0 else 0 for i in range(n_blk)],
    "qwen4exp.ssm.conv_kernel": 4,
    "qwen4exp.ssm.group_count": n_k,
    "qwen4exp.ssm.state_size": dk,
    "qwen4exp.ssm.time_step_rank": n_v,
    "qwen4exp.ssm.inner_size": n_v * dv,
    "qwen4exp.hyper_connection.count": C_hc,
    "qwen4exp.hyper_connection.low_rank": R_hc,
    "qwen4exp.expert_used_count": K_e,
    "qwen4exp.attention.indexer.head_count": H_i,
    "qwen4exp.attention.indexer.key_length": D_i,
    "qwen4exp.attention.indexer.top_k": 512,
    "qwen4exp.attention.indexer.block_size": 4,
    "qwen4exp.attention.compress_ratios": [4],
    "qwen4exp.vocab_size": V,
  }
  ple_entry = None
  if with_ple:
    kv.update({
      "qwen4exp.ple.layers": [1],
      "qwen4exp.ple.layer_multipliers": [1, 3, 5, 7],
      "qwen4exp.ple.head_vocab_sizes": [64, 64],
      "qwen4exp.ple.eos_token_id": 0,
      "qwen4exp.ple.conv_kernel": 3,
    })
    ple_entry = f32((128, 64))

  entries = {
    "token_embd.weight": q8((V, D)),
    "output.weight": q8((V, D)),
    "output_hc_norm.weight": f32((C_hc * D,)),
    "output_hc_down.weight": q8((R_hc, C_hc * D)),
    "output_hc_up.weight": q8((C_hc * D, R_hc)),
  }
  all_blks = list(range(n_blk)) + ([n_blk] if with_mtp else [])
  for i in all_blks:
    p = f"blk.{i}."
    entries[p+"hc_attn_norm.weight"] = f32((C_hc * D,))
    entries[p+"hc_attn_down_inject.weight"] = q8((R_hc + C_hc, C_hc * D))
    entries[p+"hc_attn_up.weight"] = q8((C_hc * D, R_hc))
    entries[p+"hc_ffn_norm.weight"] = f32((C_hc * D,))
    entries[p+"hc_ffn_down_inject.weight"] = q8((R_hc + C_hc, C_hc * D))
    entries[p+"hc_ffn_up.weight"] = q8((C_hc * D, R_hc))
    entries[p+"ffn_gate_inp.weight"] = f32((E, D))
    entries[p+"ffn_gate_exps.weight"] = q8((E, H_ffn, D))
    entries[p+"ffn_up_exps.weight"] = q8((E, H_ffn, D))
    entries[p+"ffn_down_exps.weight"] = q8((E, D, H_ffn))
    entries[p+"ffn_gate_shexp.weight"] = q8((H_sh, D))
    entries[p+"ffn_up_shexp.weight"] = q8((H_sh, D))
    entries[p+"ffn_down_shexp.weight"] = q8((D, H_sh))
    entries[p+"ffn_gate_inp_shexp.weight"] = f32((D,))
    if with_ple and i == 1:
      ple_in = 2 * 64
      entries[p+"ple_key.weight"] = f32((C_hc * D, ple_in))
      entries[p+"ple_value.weight"] = f32((D, ple_in))
      entries[p+"ple_norm_key.weight"] = f32((C_hc * D,))
      entries[p+"ple_norm_query.weight"] = f32((C_hc * D,))
      entries[p+"ple_norm_conv.weight"] = f32((C_hc * D,))
      entries[p+"ple_conv1d.weight"] = f32((C_hc * D, 3))
    if i < n_blk and i % 2 == 0:
      conv_ch = 2 * n_k * dk + n_v * dv
      entries[p+"attn_qkv_gate.weight"] = q8((conv_ch + n_v * dv, D))
      entries[p+"ssm_beta_alpha.weight"] = q8((2 * n_v, D))
      entries[p+"ssm_dt.bias"] = f32((n_v,))
      entries[p+"ssm_a"] = f32((n_v,))
      entries[p+"ssm_conv1d.weight"] = f32((conv_ch, 4))
      entries[p+"ssm_norm.weight"] = f32((dv,))
      entries[p+"ssm_out.weight"] = q8((D, n_v * dv))
    else:
      entries[p+"attn_q.weight"] = q8((2 * H * D_h, D))
      entries[p+"attn_k.weight"] = q8((H_kv * D_h, D))
      entries[p+"attn_v.weight"] = q8((H_kv * D_h, D))
      entries[p+"attn_output.weight"] = q8((D, H * D_h))
      entries[p+"attn_q_norm.weight"] = f32((D_h,))
      entries[p+"attn_k_norm.weight"] = f32((D_h,))
      entries[p+"indexer.q_proj.weight"] = q8((H_i * D_i, D))
      entries[p+"indexer.k_proj.weight"] = q8((D_i, D))
      entries[p+"indexer.q_norm.weight"] = f32((D_i,))
      entries[p+"indexer.k_norm.weight"] = f32((D_i,))
      if i == n_blk:
        entries[p+"nextn.enorm.weight"] = f32((D,))
        entries[p+"nextn.hnorm.weight"] = f32((C_hc * D,))
        entries[p+"nextn.eh_proj.weight"] = q8((D, 2 * D))
        entries[p+"nextn.hc_head_norm.weight"] = f32((C_hc * D,))
        entries[p+"nextn.hc_head_down.weight"] = q8((R_hc, C_hc * D))
        entries[p+"nextn.hc_head_up.weight"] = q8((C_hc * D, R_hc))
  return kv, entries, ple_entry


class TestQwen4B2bPPv6(unittest.TestCase):
  def test_grouped_sparse_qsa_causal_safety_and_math_parity_cpu(self):
    """Exact math parity + strict causal masking (ZERO future leakage!) across sel_group=4/2, G=3/8, paged/unpaged,
    kpool=16 & kpool=4, boundary n_comp <= K_pools, and partial last group vtok < T_pad."""
    rng = np.random.default_rng(2026)
    D_h = 256
    cases = [
      # (H_kv, G, T_pad, sp, vtok, kpool, K_pools, sel_group, paged)
      (2, 3, 64, 512, 64, 16, 16, 4, False),   # kpool=16, sparse
      (2, 3, 64, 512, 64, 16, 16, 4, True),    # kpool=16, sparse, paged
      (2, 3, 64, 512, 61, 16, 16, 4, True),    # partial trailing group (vtok=61 -> 1 valid tok in last group!)
      (2, 3, 64, 240, 64, 16, 16, 4, False),   # straddles n_comp <= K_pools (15..18 vs 16) dense->sparse boundary!
      (2, 3, 64, 514, 64, 4, 64, 4, True),     # kpool=4, unaligned sp, paged
      (2, 8, 64, 512, 64, 16, 16, 2, False),   # Pipeline G=8, sel_group=2, unpaged
      (2, 8, 64, 512, 63, 16, 16, 2, True),    # Pipeline G=8, sel_group=2, partial vtok=63, paged
    ]
    for H_kv, G, T_pad, sp, vtok, kpool, K_pools, sg, paged in cases:
      H = H_kv * G
      N_kv = ((sp + T_pad + 63) // 64 + 4) * 64
      N_p = N_kv // kpool
      q_f16 = (rng.standard_normal((H, T_pad, D_h)) * 0.5).astype(np.float16)
      kv_raw = (rng.standard_normal((2, H_kv, N_kv, D_h)) * 0.5).astype(np.float32)
      kv_i8, kv_s = _quantize_kv_q8_split(kv_raw)
      # Build causal indexer scores (-inf for pools with (p+1)*kpool > sp + tok + 1)
      scores = rng.standard_normal((T_pad, N_p)).astype(np.float32)
      for t in range(T_pad):
        n_c = (sp + t + 1) // kpool
        scores[t, n_c:] = -np.inf
      sel_pools = _ref_grouped_topk(scores, sp, vtok, kpool, K_pools, sg)
      bt = rng.permutation(N_kv // 64).astype(np.int32) if paged else None

      # 1. Exact mathematical parity against FP64 reference
      got = _sim_grouped_sparse_prefill_q8(q_f16, kv_i8, kv_s, sel_pools, sp, vtok, kpool, K_pools, sg, block_table=bt)
      ref = _ref_exact_grouped_attention(q_f16, kv_i8, kv_s, sel_pools, sp, vtok, kpool, K_pools, sg, block_table=bt)
      max_diff = float(np.max(np.abs(got - ref)))
      self.assertLess(max_diff, 5e-3, f"case {(H_kv,G,sp,vtok,kpool,K_pools,sg,paged)}: max_diff={max_diff}")

      # 2. STRICT CAUSAL SAFETY: inject a future pool (valid for t0+sg-1 or beyond t0) into sel_pools,
      #    then massively perturb K/V at slots > sp + t0 and verify token t0's output changes by EXACTLY 0.0!
      sel_adv = sel_pools.copy()
      # Force the last selected pool of group 0 to be the pool containing sp + sg - 1 (which has slots > sp + 0!)
      fut_pool = (sp + sg - 1) // kpool
      if fut_pool < N_p and sel_adv[0, 0] >= 0:
        sel_adv[0 : sg, -1] = fut_pool
      base_out = _sim_grouped_sparse_prefill_q8(q_f16, kv_i8, kv_s, sel_adv, sp, vtok, kpool, K_pools, sg, block_table=bt)
      kv_i8_mut, kv_s_mut = kv_i8.copy(), kv_s.copy()
      for fut_log in range(sp + 1, min(sp + T_pad, N_kv)):
        ps = fut_log if bt is None else ((int(bt[fut_log >> 6]) << 6) | (fut_log & 63))
        kv_i8_mut[:, :, ps, :] = 127
        kv_s_mut[:, :, ps, :] = np.float16(100.0)
      mut_out = _sim_grouped_sparse_prefill_q8(q_f16, kv_i8_mut, kv_s_mut, sel_adv, sp, vtok, kpool, K_pools, sg, block_table=bt)
      leak_t0 = float(np.max(np.abs(mut_out[:, 0, :] - base_out[:, 0, :])))
      self.assertEqual(leak_t0, 0.0, f"CAUSAL LEAK at t=0 for case {(H_kv,G,sp,vtok,kpool,K_pools,sg,paged)}: {leak_t0}")

  def test_grouped_sparse_qsa_and_topk_gfx900_elf_audit(self):
    """Offline comgr compile (pure CPU, no GPU) verifying <=64 VGPRs, 0 B spills, 0 flat ops, and causal/paged codegen."""
    from tinygrad.runtime.support.compiler_amd import compile_hip
    with Context(DEV="NULL:HIP:gfx900"):
      renderer = Device["NULL"].renderer

      def check_elf(u, max_vgpr: int, label: str, must_contain: tuple[str, ...] = ()):
        prg = to_program(u, renderer)
        src = next(x.arg for x in prg.src if x.op is Ops.SOURCE)
        for tok in must_contain:
          self.assertIn(tok, src, f"{label}: rendered HIP source missing {tok!r}")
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
        self.assertEqual(info["private_segment_fixed_size"], 0, f"{label}: scratch={info}")
        self.assertEqual(info["vgpr_spill_count"], 0, f"{label}: vgpr_spill={info}")
        self.assertEqual(info["sgpr_spill_count"], 0, f"{label}: sgpr_spill={info}")
        self.assertEqual(n_flat, 0, f"{label}: flat={n_flat}")
        self.assertLessEqual(info["vgpr_count"], max_vgpr, f"{label}: vgpr={info['vgpr_count']} > {max_vgpr}")

      for G, sg in ((3, 4), (4, 4), (3, 2), (8, 2)):
        for paged in (False, True):
          must = ("_sl_lk <= _qpos", "_slot_lds") + (("_bt[",) if paged else ())
          check_elf(QK.gfx900_qsa_flash_sparse_prefill_q8(2, G, 256, 512, 8192, 4, 512, 2048, paged=paged, sel_group=sg),
                    64, f"sparse_q8_g{G}_sg{sg}_p{int(paged)}", must_contain=must)
      check_elf(QK.gfx900_qsa_flash_sparse_prefill_q8(2, 3, 256, 512, 8192, 16, 128, 512, paged=True, sel_group=4),
                64, "sparse_q8_g3_sg4_kp16_p1", must_contain=("_sl_lk <= _qpos", "_bt["))
      for sg in (1, 2, 4):
        check_elf(QK.qsa_indexer_topk(512, 2048, 4, 512, sel_group=sg), 64, f"qsa_indexer_topk_sg{sg}")

  def test_seq_par_mhc_collectives_and_math_parity_cpu(self):
    """Exact CPU mathematical equivalence of _shard_sp, _reduce_scatter_sp, _allgather_sp, _select_last_sp (with NaN padding safety),
    and an end-to-end 2-sublayer mHC block (seq_par=1 vs replicated baseline)."""
    with Context(DEV="CPU"):
      devs = ("CPU:0", "CPU:1", "CPU:2")
      rng = np.random.default_rng(99)
      for T_pad in (64, 256, 512):
        T_loc = qwen4_mod._seq_par_t_loc(T_pad, 3)
        self.assertEqual(T_loc % 16, 0)
        D = 64
        arr = rng.standard_normal((3, 1, T_pad, D)).astype(np.float16)
        y_part = Tensor(arr).shard(devs, axis=0).realize()
        ref = y_part.half().sum(0).realize().to("CPU").numpy()

        rs = qwen4_mod._reduce_scatter_sp(y_part, T_pad, T_loc)
        self.assertEqual((rs.shape, rs.uop.axis, rs.uop.shard_shape), ((1, 3 * T_loc, D), 1, (1, T_loc, D)))
        got = qwen4_mod._allgather_sp(rs, T_pad, T_loc).realize().to("CPU").numpy()
        self.assertLess(float(np.max(np.abs(got.astype(np.float32) - ref.astype(np.float32)))), 1e-2)

        # Verify _select_last_sp with symbolic T AND NaN in out-of-range padded tail!
        ref_f32 = ref.astype(np.float32)
        x_sp = qwen4_mod._shard_sp(Tensor(ref_f32).shard(devs, None).realize(), T_pad, T_loc).realize()
        # Inject NaNs into rows >= T_pad on CPU:2 via tensor mask to verify .where() blocks NaN pollution!
        idx = Tensor.arange(3 * T_loc).reshape(1, 3 * T_loc, 1).shard(devs, axis=1)
        x_sp_nan = (idx >= T_pad).where(Tensor(float("nan")).shard(devs, None), x_sp).realize()
        for tv in (1, T_loc, T_loc + 1, T_pad):
          v = UOp.variable("T", 1, T_pad).bind(tv)
          last_r = qwen4_mod._select_last_sp(x_sp_nan, v, 3 * T_loc).realize().to("CPU").numpy()
          self.assertFalse(np.isnan(last_r).any(), f"NaN leaked into _select_last_sp at T={tv}")
          self.assertTrue(np.allclose(last_r, ref_f32[:, tv - 1 : tv, :], atol=1e-6), f"mismatch at T={tv}")

      # End-to-end mHC layer parity (seq-parallel axis=1 vs replicated baseline)
      T_pad, C_hc, R_hc, D = 64, 4, 32, 64
      T_loc = qwen4_mod._seq_par_t_loc(T_pad, 3)
      x0_np = rng.standard_normal((1, T_pad, D)).astype(np.float32) * 0.3
      w_norm_np = rng.uniform(0.5, 1.5, size=(C_hc * D,)).astype(np.float32)
      w_dn_np = rng.standard_normal((R_hc + C_hc, C_hc * D)).astype(np.float32) * 0.05
      w_up_np = rng.standard_normal((C_hc * D, R_hc)).astype(np.float32) * 0.05
      w_in_np = rng.standard_normal((3 * D, D)).astype(np.float32) * 0.05
      w_sub_np = rng.standard_normal((3, D, D)).astype(np.float32) * 0.05

      x0 = Tensor(x0_np).shard(devs, None).realize()
      w_norm = Tensor(w_norm_np).shard(devs, None).realize()
      w_dn = Tensor(w_dn_np).shard(devs, None).realize()
      w_up = Tensor(w_up_np).shard(devs, None).realize()
      w_in = Tensor(w_in_np).shard(devs, axis=0).realize()     # row-sharded sublayer input proj
      w_sub = Tensor(w_sub_np).shard(devs, axis=0).realize()   # per-shard partial output proj

      def rms_hc(x):
        xf = x.float()
        return (xf * (xf.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * w_norm.reshape(1, 1, C_hc, D)).flatten(2).half()

      def mhc_pre(xn):
        di = (xn.float().linear(w_dn.T) / C_hc)
        down, inj = di[..., :R_hc], di[..., R_hc:]
        h = (down.silu().linear(w_up.T).sigmoid() * xn.float()).reshape(1, -1, C_hc, D).mean(2).half()
        return h, inj

      def sharded_sublayer(h_rep):
        # Each GPU computes its own partial (1, T_pad, D) -> stacked (3, 1, T_pad, D) on axis=0
        z_sh = h_rep.float().linear(w_in.T).reshape(1, T_pad, 3, D).permute(2, 0, 1, 3)  # (3, 1, T_pad, D) axis=0
        return (z_sh @ w_sub.unsqueeze(1).transpose(-1, -2)).contiguous()                # (3, 1, T_pad, D) axis=0

      # Replicated baseline
      x_b = x0.unsqueeze(2).expand(1, T_pad, C_hc, D).contiguous()
      xn_b = rms_hc(x_b)
      h_b, inj_b = mhc_pre(xn_b)
      sub_b = sharded_sublayer(h_b).half().sum(0)
      x_out_b = x_b + sub_b.float().unsqueeze(2) * (inj_b.sigmoid().unsqueeze(-1) * 2.0)
      xn_out_b = rms_hc(x_out_b).float()[:, -1:].realize().to("CPU").numpy()

      # Sequence-parallel mHC (axis=1)
      x_s = qwen4_mod._shard_sp(x0, T_pad, T_loc).unsqueeze(2).expand(1, 3 * T_loc, C_hc, D).contiguous()
      xn_s = rms_hc(x_s)
      h_sp, inj_s = mhc_pre(xn_s)
      h_ag = qwen4_mod._allgather_sp(h_sp, T_pad, T_loc)
      sub_s = qwen4_mod._reduce_scatter_sp(sharded_sublayer(h_ag), T_pad, T_loc)
      x_out_s = x_s + sub_s.float().unsqueeze(2) * (inj_s.sigmoid().unsqueeze(-1) * 2.0)
      xn_out_s = qwen4_mod._select_last_sp(rms_hc(x_out_s).float(), T_pad, 3 * T_loc).realize().to("CPU").numpy()

      self.assertLess(float(np.max(np.abs(xn_out_s - xn_out_b))), 2e-3)

  def test_seq_par_mhc_zero_extra_p2p_bytes_and_kernel_selection_null(self):
    """Under DEV=NULL:HIP:gfx900 (DEBUG=2), verifies:
    1) Single RS+AG collective <= baseline Ring AllReduce P2P bytes for cs=64/256/512;
    2) Full 2-layer B2b cs=512 prefill has 0 extra per-layer P2P bytes, 0 GEMV fallbacks, grouped QSA in prefill, ungrouped in decode."""
    def count_copies(fn):
      buf = io.StringIO()
      with Context(DEBUG=2), redirect_stdout(buf): fn()
      clean = re.sub(r"\x1b\[[0-9;]*m", "", buf.getvalue())
      lines = [l for l in clean.splitlines() if re.search(r"\bcopy\s+[\d.]+\s+(?:KB|MB|B)\b", l) and "CPU" not in l and "NPY" not in l]
      tot = 0.0
      for l in lines:
        m = re.search(r"\bcopy\s+([\d.]+)\s+(KB|MB|B)\b", l)
        if m:
          v, u = float(m.group(1)), m.group(2)
          tot += v * (1024 * 1024 if u == "MB" else 1024 if u == "KB" else 1)
      return len(lines), tot, clean

    # 1. Per-collective P2P bytes check
    with Context(DEV="NULL"):
      devs = ("NULL:0", "NULL:1", "NULL:2")
      for T_pad in (64, 256, 512):
        T_loc = qwen4_mod._seq_par_t_loc(T_pad, 3)
        y = Tensor.empty(3, 1, T_pad, 2048, dtype=dtypes.half).shard(devs, axis=0).realize()
        _, b_base, _ = count_copies(lambda: y.sum(0).realize())
        _, b_sp, _ = count_copies(lambda: qwen4_mod._allgather_sp((qwen4_mod._reduce_scatter_sp(y, T_pad, T_loc) * 1.5).contiguous(), T_pad, T_loc).realize())
        self.assertLessEqual(b_sp, b_base + 1e-3, f"T_pad={T_pad}: SP bytes {b_sp} > baseline {b_base}")

    # 2. Full 2-layer B2b cs=512 prefill + decode comparison
    def run_cfg(seq_par: int, sel_group: int):
      with Context(DEV="NULL:HIP:gfx900", SLOP=2, KV_Q8=1, TOPK_SAMPLE=1, B2B_MAX_CS=512,
                   GFX900_B2B_SEQ_PAR_MHC=seq_par, GFX900_QSA_SEL_GROUP=sel_group), \
           patch("tinygrad.llm.ops.amd_target", return_value=(9, 0, 0)):
        kv, entries, _ = _make_b2b_model(ctx=4096, n_blk=2, with_ple=False, with_mtp=False)
        w, _, _, _ = load_gguf_weights(kv, entries, shard=3, keep_mtp=False)
        r = qwen4_mod.build(kv, w, max_context=4096, mtp=0, n_slots=1)
        n_cp, b_cp, clean = count_copies(lambda: r.prefill_range([1] * 512, 0, 512, 0.0, chunk_size=512))
        _, _, clean_dec = count_copies(lambda: r.decode_one(1, 512, [1] * 513, 0.0))
        return n_cp, b_cp, clean, clean_dec

    _, b0, out0, _ = run_cfg(0, 1)
    _, b1, out1, dec1 = run_cfg(1, 4)
    # Only the single final 1-row _select_last_sp (<= 256 KB) may differ; per-layer P2P delta is 0 B!
    self.assertLessEqual(b1 - b0, 256 * 1024.0, f"P2P bytes increased too much: base={b0/1024:.1f}KB vs sp={b1/1024:.1f}KB")
    self.assertIn("qwen4_qsa_topk_g4", out1)
    self.assertIn("gfx900_qsa_flash_sparse_prefill_q8_g4", out1)
    self.assertNotIn("qwen4_qsa_topk_g4", out0)
    self.assertNotIn("gfx900_qsa_flash_sparse_prefill_q8_g4", out0)
    self.assertNotIn("amd_gemv_quant", out1)
    # Decode must ALWAYS stay ungrouped!
    self.assertNotIn("qwen4_qsa_topk_g4", dec1)
    self.assertNotIn("gfx900_qsa_flash_sparse_prefill_q8_g4", dec1)

  def test_qwen4_b2b_full_lowering_null_gfx900_matrix(self):
    """Full DEV=NULL:HIP:gfx900 lowering of Qwen4 B2b (shard=3, KV_Q8=1, MTP=2, B2B_MAX_CS=512, PLE + LoRAs,
    n_slots=1 & n_slots=4) across GFX900_B2B_SEQ_PAR_MHC={1,0} x GFX900_QSA_SEL_GROUP={4,1} + GEMM_128_SHARDED=1."""
    rng = np.random.default_rng(77)
    D, H, D_h, rank = 2048, 16, 256, 16
    lora_tensors = {
      "blk.1.attn_q.weight.lora_a": rng.standard_normal((rank, D)).astype(np.float16) * 0.01,
      "blk.1.attn_q.weight.lora_b": rng.standard_normal((2 * H * D_h, rank)).astype(np.float16) * 0.01,
      "blk.1.attn_output.weight.lora_a": rng.standard_normal((rank, H * D_h)).astype(np.float16) * 0.01,
      "blk.1.attn_output.weight.lora_b": rng.standard_normal((D, rank)).astype(np.float16) * 0.01,
    }
    with tempfile.NamedTemporaryFile(suffix=".gguf") as lf:
      _write_gguf_lora(lf.name, lora_tensors, alpha=16.0)
      for seq_par, sel_group, gemm128, slots in (
        (1, 4, 0, (1, 4)),
        (1, 4, 1, (1,)),
        (0, 4, 0, (1,)),
        (1, 1, 0, (1,)),
        (0, 1, 0, (1,)),
      ):
        with patch.dict(os.environ, {"GFX900_GEMM_128_SHARDED": str(gemm128)}), \
             Context(DEV="NULL:HIP:gfx900", SLOP=2, KV_Q8=1, TOPK_SAMPLE=1, B2B_MAX_CS=512,
                     GFX900_B2B_SEQ_PAR_MHC=seq_par, GFX900_QSA_SEL_GROUP=sel_group), \
             patch("tinygrad.llm.ops.amd_target", return_value=(9, 0, 0)):
          kv, entries, ple_entry = _make_b2b_model(ctx=4096, n_blk=2, with_ple=True, with_mtp=True)
          weights, lmap, _, _ = load_gguf_weights(kv, entries, shard=3, keep_mtp=True, loras=[(lf.name, 1.0)])
          for n_slots in slots:
            r = qwen4_mod.build(kv, weights, max_context=4096, ple_entry=ple_entry, loras=lmap, mtp=2, n_slots=n_slots)
            if n_slots == 1:
              r.prefill_range([1] * 64, 0, 64, 0.0, chunk_size=64)
              r.prefill_range([1] * 576, 64, 576, 0.0, chunk_size=512)
              r.decode_one(1, 576, [1] * 577, 0.0)
            else:
              r.slot_runners[0].prefill_range([1] * 512, 0, 512, 0.0, chunk_size=512)
              for B in (1, 4):
                r.decode_batch(tuple(range(B)), [1] * B, [5 + j * 7 for j in range(B)],
                               [[1] * (6 + j * 7) for j in range(B)], [0.0] * B)


if __name__ == "__main__":
  unittest.main()
