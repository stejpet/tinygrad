from __future__ import annotations
import math
from slopkernels.models.kernels import _g9_nat, _nat_ki
import functools, math
from tinygrad import UOp
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.uop.ops import AxisType, KernelInfo, Ops
from slopkernels.models.kernels import _GRID_LEN, _block_sum, _dequant_group, _p, _v, _vtok
from slopkernels.src.amd import (LOG2E, WARP_SIZE, WMMA_ARG, _H2T, _amd_byte_perm, _amd_load, _cvt_pk_f16, _ds_bpermute,
                                 _fast_exp2, _fast_fmax, _fast_log2, _lane_xor, _nat, _r3_unpack_p, _reg, _tree_fmax, _unbind,
                                 warp_reduce)
from slopkernels.src.amd_gguf import IQ3_XXS, _half, _ld_ua, _load_grid_lds

def _fdot2(a:UOp, b:UOp, c:UOp) -> UOp:
  # Cast operands to rvalue unsigned int so Clang never miscompiles __builtin_bit_cast on vectorized ext_vector_type elements (.y/.z/.w).
  code = f"__builtin_amdgcn_fdot2(__builtin_bit_cast({_H2T}, (unsigned int)({{0}})), __builtin_bit_cast({_H2T}, (unsigned int)({{1}})), {{2}}, false)"
  return _nat(code, dtypes.float32, a, b, c)

@functools.cache
def embd_shard(dim:int, T_pad:int, qt:int, raw_bytes:int, v_loc:int, ndev:int, vocab_size:int) -> UOp:
  assert dim % 32 == 0, f"embd_shard requires dim % 32 == 0, got {dim}"
  x_out = _p(0, (1, T_pad, dim), dtypes.float32)
  raw, grid, tokens = _p(1, (raw_bytes,), dtypes.uint8), _p(2, (_GRID_LEN.get(qt, 1),), dtypes.uint32), _p(3, (1, T_pad), dtypes.int32)
  vtok, groups = _vtok(T_pad, 4), dim // 32
  waves = min(8, max(1, (groups + 31) // 32))
  threads, steps = waves * 32, (groups + waves * 32 - 1) // (waves * 32)
  tok = UOp.range(T_pad, 0, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid = wave * 32 + lane
  tok_raw = tokens[0, tok].load().cast(dtypes.weakint)
  loc = tok_raw - UOp.range(ndev, 10, AxisType.DEVICE) * v_loc if ndev > 1 else tok_raw
  in_sh, loc_s = (tok < vtok) & (tok_raw >= 0) & (tok_raw < vocab_size) & (loc >= 0) & (loc < v_loc), loc.maximum(0).minimum(v_loc - 1)
  grid_use = _load_grid_lds(grid, qt, tid, threads) if qt == IQ3_XXS else grid
  z = UOp.const(0.0, dtypes.float32)

  s1 = UOp.range(steps, 5)
  grp_raw = tid + s1 * threads
  ok_g, grp = grp_raw < groups, grp_raw.minimum(groups - 1)
  r_ok = UOp.range(ok_g.cast(dtypes.weakint), 6)
  p1 = _dequant_group(
    raw, grid_use, qt, loc_s, grp, dim, lane, (s1, r_ok),
    lambda jd, stride, vs: UOp.group(
      *(x_out[0, tok, grp * 32 + jd * stride + k].store(in_sh.where(vs[k], z)) for k in range(stride))))
  return p1.end(lane, wave, tok).sink(arg=KernelInfo(name="qwen4_embd_shard", opts_to_apply=(), outs=(0,)))

@functools.cache
def hc_res_norm(C:int, D:int, T_pad:int, R:int=0, di_w:int=0, *, mode:int, eps:float,
                x_dt:DType, w_dt:DType, xn_dt:DType, sub_dt:DType=dtypes.float32, di_dt:DType=dtypes.float32) -> UOp:
  assert D % 4 == 0, f"hc_res_norm requires D % 4 == 0, got {D}"
  write_xs, inj_off = mode != 0, 0 if di_w == C else R
  s0 = 2 if write_xs else 1
  xs_out = _p(0, (1, T_pad, C, D), dtypes.float32) if write_xs else None
  xn_out = _p(1 if write_xs else 0, (1, T_pad, C * D), xn_dt)
  x_in = _p(s0, (1, T_pad, D) if mode == 2 else (1, T_pad, C, D), x_dt)
  sub_out: UOp|None = _p(s0 + 1, (1, T_pad, D), sub_dt) if mode == 1 else None
  di: UOp|None = _p(s0 + 2, (1, T_pad, di_w), di_dt) if mode == 1 else None
  w_norm = _p(s0 + (3 if mode == 1 else 1), (C * D,), w_dt)
  vtok = _vtok(T_pad, s0 + (4 if mode == 1 else 2))
  n4 = D // 4
  waves = min(8, max(1, (n4 + 31) // 32))
  threads, steps = waves * 32, (n4 + waves * 32 - 1) // (waves * 32)
  tok, c = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(C, 1, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid, is_v, z, one = wave * 32 + lane, tok < vtok, UOp.const(0.0, dtypes.float32), UOp.const(1.0, dtypes.float32)
  lds = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL) if waves > 1 else None
  buf = UOp.alloc((steps, 4), dtypes.float32, addrspace=AddrSpace.REG)
  inj = ((one + _fast_exp2(-(di[0, tok, inj_off + c].load().float() * UOp.const(1.0 / C, dtypes.float32)) * LOG2E)).reciprocal() * 2.0
         if di is not None else z)

  ss, s1 = _reg((1,), 0.0), UOp.range(steps, 3)
  ok1, d1 = (i1 := tid + s1 * threads) < n4, i1.minimum(n4 - 1) * 4
  xv1 = _amd_load(x_in[0, tok, d1] if mode == 2 else x_in[0, tok, c, d1], 4)
  if sub_out is not None:
    sv1 = _amd_load(sub_out[0, tok, d1], 4)
    xn = [is_v.where(xv1[j].float() + sv1[j].float() * inj, z) for j in range(4)]
  else:
    xn = [is_v.where(xv1[j].float(), z) for j in range(4)]
  p1_ops = [*(buf[s1, j].store(xn[j]) for j in range(4)),
            ss[0].store(ss.after(s1)[0].load() + ok1.where(xn[0]*xn[0] + xn[1]*xn[1] + xn[2]*xn[2] + xn[3]*xn[3], z))]
  if xs_out is not None: p1_ops = [*(xs_out[0, tok, c, (d1 + j).valid(ok1)].store(xn[j]) for j in range(4)), *p1_ops]
  p1 = UOp.group(*p1_ops).end(s1)
  tot, dep1 = _block_sum(ss.after(p1)[0].load(), wave, lane, waves, lds, 4, p1)
  inv = (tot * UOp.const(1.0 / D, dtypes.float32) + UOp.const(eps, dtypes.float32)).rsqrt()

  buf1, s2 = buf.after(*dep1), UOp.range(steps, 5)
  ok2, d2 = (i2 := tid + s2 * threads) < n4, i2.minimum(n4 - 1) * 4
  wn2 = _amd_load(w_norm[c * D + d2], 4)
  p2 = UOp.group(*(xn_out[0, tok, (c * D + d2 + j).valid(ok2)].store(
    is_v.where(buf1[s2, j].load() * inv * wn2[j].float(), z).cast(xn_dt)) for j in range(4))).end(s2)
  return (UOp.group(p1, p2) if write_xs else p2).end(lane, wave, c, tok).sink(arg=KernelInfo(name="qwen4_hc_res_norm", opts_to_apply=()))

@functools.cache
def hc_down_silu(R:int, C:int, T_pad:int, di_w:int, *, di_dt:DType, out_dt:DType) -> UOp:
  assert R % 4 == 0, f"hc_down_silu requires R % 4 == 0, got {R}"
  out, di = _p(0, (1, T_pad, R), out_dt), _p(1, (1, T_pad, di_w), di_dt)
  vtok, n4 = _vtok(T_pad, 2), R // 4
  waves = min(2, max(1, (n4 + 31) // 32))
  threads = waves * 32
  tok, blk = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range((n4 + threads - 1) // threads, 1, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  i4, is_v = blk * threads + wave * 32 + lane, tok < vtok
  ok, d0 = i4 < n4, i4.minimum(n4 - 1) * 4
  dv = _amd_load(di[0, tok, d0], 4)
  inv_c, one, z = UOp.const(1.0 / C, dtypes.float32), UOp.const(1.0, dtypes.float32), UOp.const(0.0, dtypes.float32)
  st = UOp.group(*(out[0, tok, (d0 + j).valid(ok)].store(
    is_v.where((v := dv[j].float() * inv_c) * (one + _fast_exp2(-v * LOG2E)).reciprocal(), z).cast(out_dt)) for j in range(4)))
  return st.end(lane, wave, blk, tok).sink(arg=KernelInfo(name="qwen4_hc_down_silu", opts_to_apply=()))

@functools.cache
def hc_up_mix(C:int, D:int, T_pad:int, *, up_dt:DType, xn_dt:DType, out_dt:DType) -> UOp:
  assert D % 4 == 0, f"hc_up_mix requires D % 4 == 0, got {D}"
  out = _p(0, (1, T_pad, D), out_dt)
  up, xn = _p(1, (1, T_pad, C * D), up_dt), _p(2, (1, T_pad, C * D), xn_dt)
  vtok, n4 = _vtok(T_pad, 3), D // 4
  waves = min(4, max(1, (n4 + 31) // 32))
  threads = waves * 32
  tok, blk = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range((n4 + threads - 1) // threads, 1, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  i4, is_v = blk * threads + wave * 32 + lane, tok < vtok
  ok, d0 = i4 < n4, i4.minimum(n4 - 1) * 4
  inv_c, one, z = UOp.const(1.0 / C, dtypes.float32), UOp.const(1.0, dtypes.float32), UOp.const(0.0, dtypes.float32)
  acc, ci = _reg((4,), 0.0), UOp.range(C, 3)
  uv, xv = _amd_load(up[0, tok, ci * D + d0], 4), _amd_load(xn[0, tok, ci * D + d0], 4)
  upd = UOp.group(*(acc[j].store(acc.after(ci)[j].load() + is_v.where(
    xv[j].float() * (one + _fast_exp2(-uv[j].float() * LOG2E)).reciprocal(), z)) for j in range(4))).end(ci)
  ar = acc.after(upd)
  st = UOp.group(*(out[0, tok, (d0 + j).valid(ok)].store(is_v.where(ar[j].load() * inv_c, z).cast(out_dt)) for j in range(4)))
  return st.end(lane, wave, blk, tok).sink(arg=KernelInfo(name="qwen4_hc_up_mix", opts_to_apply=()))

@functools.cache
def hc_up_mix_q8(C:int, D:int, R:int, di_w:int, raw_bytes:int, *, di_dt:DType, xn_dt:DType) -> UOp:
  assert R >= 32 and R % 32 == 0 and D % 4 == 0, f"hc_up_mix_q8 requires R%32==0 and D%4==0, got R={R} D={D}"
  out, raw = _p(0, (1, 1, D), dtypes.float32), _p(1, (raw_bytes,), dtypes.uint8)
  di, xn = _p(2, (1, 1, di_w), di_dt), _p(3, (1, 1, C * D), xn_dt)
  n_grp = R // 32
  waves, k_lanes = (8 if D >= 512 else 4), 1 << min(5, n_grp.bit_length() - 1)
  c_slots = 32 // k_lanes
  wg = UOp.range((D + waves - 1) // waves, 0, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  z0, one, inv_c = UOp.const(0.0, dtypes.float32), UOp.const(1.0, dtypes.float32), UOp.const(1.0 / C, dtypes.float32)
  ds_h2 = UOp.alloc((n_grp, 17), dtypes.uint32, addrspace=AddrSpace.LOCAL)
  ds_sum = UOp.alloc((max(n_grp, 2),), dtypes.float32, addrspace=AddrSpace.LOCAL)
  gs = UOp.range((n_grp + waves - 1) // waves, 2)
  g_ld = gs * waves + wave
  g_ok_ld, g_s = g_ld < n_grp, g_ld.minimum(n_grp - 1)
  v_di = di[0, 0, g_s * 32 + lane].load().float() * inv_c
  ds_v = v_di * (one + _fast_exp2(-v_di * LOG2E)).reciprocal()
  ds_p = _cvt_pk_f16(ds_v, _lane_xor(ds_v, 1, dpp=True), inline=False)
  ds_h = ds_p.reshape((1,)).bitcast(dtypes.half)
  ds_s = warp_reduce((lane & 1).eq(0).where(ds_h[0].float() + ds_h[1].float(), z0), full_wave=True, dpp=True)
  b_ds = UOp.group(
    ds_h2[g_s, (lane // 2).valid(g_ok_ld & (lane & 1).eq(0))].store(ds_p),
    ds_sum[g_s.valid(g_ok_ld & lane.eq(0))].store(ds_s)).end(gs).barrier()

  ds_h2_r, ds_sum_r, raw16 = ds_h2.after(b_ds), ds_sum.after(b_ds), raw.bitcast(dtypes.uint16)
  c8080, c6464 = UOp.const(0x80808080, dtypes.uint32), UOp.const(0x64646464, dtypes.uint32)
  sel01, sel23 = UOp.const(0x05010400, dtypes.uint32), UOp.const(0x07030602, dtypes.uint32)
  c_sub, g_sub = lane // k_lanes, lane % k_lanes
  d = wg * waves + wave
  h_acc, ci = _reg((1,), 0.0, b_ds), UOp.range((C + c_slots - 1) // c_slots, 3)
  c_idx = ci * c_slots + c_sub
  c_ok, c_s, d_s = (c_idx < C) & (d < D), c_idx.minimum(C - 1), d.minimum(D - 1)
  up_acc, gi = _reg((1,), 0.0, b_ds, ci), UOp.range((n_grp + k_lanes - 1) // k_lanes, 4)
  g_idx = gi * k_lanes + g_sub
  g_ok, g_i = g_idx < n_grp, g_idx.minimum(n_grp - 1)
  base = ((c_s * D + d_s) * n_grp + g_i) * 17
  ws = _ld_ua(raw16[base + 1], 4, stream=True) + _ld_ua(raw16[base + 9], 4, stream=True)
  sc = _half(raw16[base].load())
  dot_g = z0
  for j in range(8):
    wu = ws[j] ^ c8080
    dot_g = _fdot2(_amd_byte_perm(c6464, wu, sel01), ds_h2_r[g_i, j * 2].load(), dot_g)
    dot_g = _fdot2(_amd_byte_perm(c6464, wu, sel23), ds_h2_r[g_i, j * 2 + 1].load(), dot_g)
  up_d = up_acc[0].store(up_acc.after(gi)[0].load() + g_ok.where((dot_g - UOp.const(1152.0, dtypes.float32) * ds_sum_r[g_i].load()) * sc, z0)).end(gi)
  up_v = up_acc.after(up_d)[0].load()
  for m in (16, 8, 4, 2, 1):
    if k_lanes > m: up_v = up_v + _lane_xor(up_v, m, dpp=True)
  sig_xn = (c_ok & g_sub.eq(0)).where(xn[0, 0, c_s * D + d_s].load().float() * (one + _fast_exp2(-up_v * LOG2E)).reciprocal(), z0)
  h_d = h_acc[0].store(h_acc.after(ci)[0].load() + sig_xn).end(ci)
  hv = h_acc.after(h_d)[0].load()
  for m in (16, 8, 4, 2, 1):
    if k_lanes <= m: hv = hv + _lane_xor(hv, m, dpp=True)
  return out[0, 0, d_s.valid((d < D) & lane.eq(0))].store(hv * inv_c).end(lane, wave, wg).sink(
    arg=KernelInfo(name="qwen4_hc_up_mix_q8", opts_to_apply=(), outs=(0,)))

@functools.cache
def hc_moe_res_norm(K:int, C:int, D:int, R:int, T_pad:int, di_w:int, *, last_only:bool, eps:float,
                    x_dt:DType, xd_dt:DType, prob_dt:DType|None, sh_dt:DType|None, h_dt:DType, wsg_dt:DType,
                    di_dt:DType, wn_dt:DType, xn_dt:DType) -> UOp:
  assert D % 4 == 0, f"hc_moe_res_norm requires D % 4 == 0, got {D}"
  s0, inj_off = (1 if last_only else 2), (0 if di_w == C else R)
  xs_out = None if last_only else _p(0, (1, T_pad, C, D), dtypes.float32)
  xn_out = _p(0 if last_only else 1, (1, 1 if last_only else T_pad, C * D), xn_dt)
  x_in, x_down = _p(s0, (1, T_pad, C, D), x_dt), _p(s0 + 1, (1, T_pad, K, D), xd_dt)
  probs = _p(s0 + 2, (1, T_pad, K), prob_dt) if prob_dt is not None else None
  p0 = s0 + (3 if probs is not None else 2)
  if sh_dt is not None:
    shexp, h, w_sg = _p(p0, (1, T_pad, D), sh_dt), _p(p0 + 1, (1, T_pad, D), h_dt), _p(p0 + 2, (D,), wsg_dt)
    p0 += 3
  else:
    shexp = h = w_sg = None
  di, w_norm = _p(p0, (1, T_pad, di_w), di_dt), _p(p0 + 1, (C * D,), wn_dt)
  vtok = _vtok(T_pad, p0 + 2)
  n4 = D // 4
  waves = min(8, max(1, (n4 + 31) // 32))
  threads, steps = waves * 32, (n4 + waves * 32 - 1) // (waves * 32)
  par_c = (T_pad == 1) or last_only
  c_loop = 1 if par_c else C
  if last_only: tok_i, tok, h_row, is_v = UOp.range(1, 0, AxisType.GLOBAL), vtok - 1, UOp.const(0, dtypes.weakint), UOp.const(True, dtypes.bool)
  else:
    tok_i = tok = h_row = UOp.range(T_pad, 0, AxisType.GLOBAL)
    is_v = tok < vtok
  c_wg = UOp.range(C if par_c else 1, 1, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid, z, one = wave * 32 + lane, UOp.const(0.0, dtypes.float32), UOp.const(1.0, dtypes.float32)
  # Separate lds0 and lds eliminate any barrier reuse hazard across the two reductions.
  lds0 = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL) if (sh_dt is not None and waves > 1) else None
  lds = UOp.alloc((c_loop, waves), dtypes.float32, addrspace=AddrSpace.LOCAL) if waves > 1 else None
  ff_buf = UOp.alloc((steps, 4), dtypes.float32, addrspace=AddrSpace.REG)
  buf = UOp.alloc((c_loop, steps, 4), dtypes.float32, addrspace=AddrSpace.REG)

  sf = UOp.range(steps, 5)
  df = (tid + sf * threads).minimum(n4 - 1) * 4
  if shexp is not None and h is not None and w_sg is not None:
    ss0, s0_r = _reg((1,), 0.0), UOp.range(steps, 3)
    ok0, d0 = (i0 := tid + s0_r * threads) < n4, i0.minimum(n4 - 1) * 4
    hv0, wv0 = _amd_load(h[0, tok, d0], 4), _amd_load(w_sg[d0], 4)
    p0_r = ss0[0].store(ss0.after(s0_r)[0].load() + (ok0 & is_v).where(
      hv0[0].float()*wv0[0].float() + hv0[1].float()*wv0[1].float() +
      hv0[2].float()*wv0[2].float() + hv0[3].float()*wv0[3].float(), z)).end(s0_r)
    tot0, dep0 = _block_sum(ss0.after(p0_r)[0].load(), wave, lane, waves, lds0, 4, p0_r)
    sg = (one + _fast_exp2(-tot0 * LOG2E)).reciprocal()
    shv = _amd_load(shexp[0, tok, df], 4)
    f_init = UOp.group(*(ff_buf.after(*dep0)[sf, j].store(is_v.where(shv[j].float() * sg, z)) for j in range(4)))
  else:
    f_init = UOp.group(*(ff_buf[sf, j].store(z) for j in range(4)))
  ki = UOp.range(K, 6)
  pk, xd = (probs[0, tok, ki].load().float() if probs is not None else one), _amd_load(x_down[0, tok, ki, df], 4)
  f_done = UOp.group(*(ff_buf[sf, j].store(is_v.where(ff_buf.after(f_init, ki)[sf, j].load() + xd[j].float() * pk, z))
                       for j in range(4))).end(ki, sf)
  ff_r = ff_buf.after(f_done)

  ci1 = UOp.range(c_loop, 7)
  c1 = c_wg if par_c else ci1
  inj = (one + _fast_exp2(-(di[0, tok, inj_off + c1].load().float() * UOp.const(1.0 / C, dtypes.float32)) * LOG2E)).reciprocal() * 2.0
  ss, s1 = _reg((1,), 0.0, f_done, ci1), UOp.range(steps, 8)
  ok1, d1 = (i1 := tid + s1 * threads) < n4, i1.minimum(n4 - 1) * 4
  xv1 = _amd_load(x_in[0, tok, c1, d1], 4)
  xn = [is_v.where(xv1[j].float() + ff_r[s1, j].load() * inj, z) for j in range(4)]
  p1_ops = [*(buf.after(f_done)[ci1, s1, j].store(xn[j]) for j in range(4)),
            ss[0].store(ss.after(s1)[0].load() + ok1.where(xn[0]*xn[0] + xn[1]*xn[1] + xn[2]*xn[2] + xn[3]*xn[3], z))]
  if xs_out is not None: p1_ops = [*(xs_out[0, tok_i, c1, (d1 + j).valid(ok1)].store(xn[j]) for j in range(4)), *p1_ops]
  p1_s = UOp.group(*p1_ops).end(s1)
  wsum1 = warp_reduce(ss.after(p1_s)[0].load(), full_wave=True, dpp=True)
  if lds is not None:
    b1 = lds[ci1, wave.valid(lane.eq(0))].store(wsum1).end(ci1).barrier()
    lds_r, buf_r, ci2 = lds.after(b1), buf.after(b1), UOp.range(c_loop, 9)
    c2, wi = (c_wg if par_c else ci2), UOp.range(waves, 10)
    tot1 = lds_r[ci2, wi].load().reduce(wi, arg=(Ops.ADD, 0))
  else:
    w_reg = UOp.alloc((c_loop,), dtypes.float32, addrspace=AddrSpace.REG)
    b1 = w_reg.after(f_done)[ci1].store(wsum1).end(ci1)
    buf_r, ci2 = buf.after(b1), UOp.range(c_loop, 9)
    c2 = c_wg if par_c else ci2
    tot1 = w_reg.after(b1)[ci2].load()
  inv = (tot1 * UOp.const(1.0 / D, dtypes.float32) + UOp.const(eps, dtypes.float32)).rsqrt()
  s2 = UOp.range(steps, 11)
  ok2, d2 = (i2 := tid + s2 * threads) < n4, i2.minimum(n4 - 1) * 4
  wn2 = _amd_load(w_norm[c2 * D + d2], 4)
  p2 = UOp.group(*(xn_out[0, h_row, (c2 * D + d2 + j).valid(ok2)].store(
    is_v.where(buf_r[ci2, s2, j].load() * inv * wn2[j].float(), z).cast(xn_dt)) for j in range(4))).end(s2, ci2)
  return UOp.group(b1, p2).end(lane, wave, c_wg, tok_i).sink(arg=KernelInfo(name="qwen4_hc_moe_res_norm", opts_to_apply=()))

@functools.cache
def gdn_ba_act(H_v:int, T_pad:int, *, ba_dt:DType, dtb_dt:DType, a_dt:DType) -> UOp:
  beta_out, alpha_out = _p(0, (1, H_v, T_pad), dtypes.float32), _p(1, (1, H_v, T_pad, 1), dtypes.float32)
  ba, dt_bias, ssm_a = _p(2, (1, T_pad, 2 * H_v), ba_dt), _p(3, (H_v,), dtb_dt), _p(4, (H_v,), a_dt)
  vtok = _vtok(T_pad, 5)
  tok, hb = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range((H_v + 31) // 32, 1, AxisType.GLOBAL)
  lane = UOp.range(WARP_SIZE, -1, AxisType.WARP)
  h_raw = hb * 32 + lane
  ok_h, h, is_v = h_raw < H_v, h_raw.minimum(H_v - 1), tok < vtok
  z0, o1, ln2 = UOp.const(0.0, dtypes.float32), UOp.const(1.0, dtypes.float32), UOp.const(1.0 / LOG2E, dtypes.float32)
  bv, av = ba[0, tok, h].load().float(), ba[0, tok, H_v + h].load().float()
  beta_v = is_v.where((o1 + _fast_exp2(-bv * LOG2E)).reciprocal(), z0)
  g = av + dt_bias[h].load().float()
  sp_g = _fast_fmax(g, z0) + _fast_log2(o1 + _fast_exp2(-g.abs() * LOG2E)) * ln2
  alpha_v = is_v.where(_fast_exp2(sp_g * ssm_a[h].load().float() * LOG2E), o1)
  return UOp.group(beta_out[0, h.valid(ok_h), tok].store(beta_v),
                   alpha_out[0, h.valid(ok_h), tok, 0].store(alpha_v)).end(lane, hb, tok).sink(
    arg=KernelInfo(name="qwen4_gdn_ba_act", opts_to_apply=()))

@functools.cache
def gdn_conv_qknorm(H_k:int, H_v:int, D_h:int, K_conv:int, T_pad:int, *, qkv_dt:DType, w_dt:DType, qkv_stride:int=0,
                    save_snaps:int=0, max_snaps:int=0, n_slots:int=1, batched:bool=False, use_rec_slot:bool=False) -> UOp:
  assert D_h % 32 == 0 and 2 <= K_conv <= 16, f"invalid gdn_conv_qknorm D_h={D_h} K_conv={K_conv}"
  conv_ch, hist, epl = (2 * H_k + H_v) * D_h, K_conv - 1, D_h // 32
  qs = qkv_stride or conv_ch
  if batched:
    assert save_snaps == 0 and n_slots >= 1 and 1 <= T_pad <= 8
    q_out, k_out = _p(0, (1, H_k, T_pad, D_h), dtypes.float32), _p(1, (1, H_k, T_pad, D_h), dtypes.float32)
    v_out, conv_state = _p(2, (1, H_v, T_pad, D_h), dtypes.float32), _p(3, (n_slots, hist, conv_ch), dtypes.float32)
    qkv, conv_w = _p(4, (1, T_pad, qs), qkv_dt), _p(5, (conv_ch, K_conv), w_dt)
    slot_ids, positions = _p(6, (T_pad,), dtypes.int32), _p(7, (T_pad,), dtypes.int32)
    g = UOp.range(2 * H_k + H_v, 0, AxisType.GLOBAL)
    tok = UOp.range(T_pad, 1, AxisType.GLOBAL)
    lane = UOp.range(WARP_SIZE, -1, AxisType.WARP)
    z0, o1 = UOp.const(0.0, dtypes.float32), UOp.const(1.0, dtypes.float32)
    sid_raw = slot_ids[tok].load().cast(dtypes.weakint)
    pos_raw = positions[tok].load().cast(dtypes.weakint)
    ok_tok = (sid_raw >= 0) & (sid_raw < n_slots) & (pos_raw >= 0)
    sid = sid_raw.maximum(0).minimum(n_slots - 1)
    is_zero = pos_raw.eq(0)
    is_q, is_qk = g < H_k, g < 2 * H_k
    hk, hv = is_q.where(g, (g - H_k).maximum(0)).minimum(H_k - 1), (g - 2 * H_k).maximum(0).minimum(H_v - 1)
    h_reg = UOp.alloc((epl, hist), dtypes.float32, addrspace=AddrSpace.REG)
    e_l, j_l = UOp.range(epl, 2), UOp.range(hist, 3)
    lc_l = lane * epl + e_l
    h_ld = h_reg[e_l, j_l].store(is_zero.where(z0, conv_state[sid, j_l, g * D_h + lc_l].load())).end(j_l, e_l)
    h_r = h_reg.after(h_ld)
    val_reg, ss, e_c = UOp.alloc((epl,), dtypes.float32, addrspace=AddrSpace.REG), _reg((1,), 0.0, h_ld), UOp.range(epl, 4)
    lc_c = lane * epl + e_c
    cur_v = ok_tok.where(qkv[0, tok, g * D_h + lc_c].load().float(), z0)
    acc = cur_v * conv_w[g * D_h + lc_c, hist].load().float()
    for j in range(hist):
      acc = acc + h_r[e_c, j].load() * conv_w[g * D_h + lc_c, j].load().float()
    yv = ok_tok.where(acc * (o1 + _fast_exp2(-acc * LOG2E)).reciprocal(), z0)
    st_ops = [val_reg[e_c].store(yv), ss[0].store(ss.after(e_c)[0].load() + yv * yv)]
    for j in range(hist):
      nxt = h_r[e_c, j + 1].load() if j + 1 < hist else cur_v
      st_ops.append(conv_state.after(h_ld)[sid, j, (g * D_h + lc_c).valid(ok_tok)].store(nxt))
    c_done = UOp.group(*st_ops).end(e_c)
    inv = (warp_reduce(ss.after(c_done)[0].load(), full_wave=True, dpp=True) + UOp.const(1e-6, dtypes.float32)).rsqrt() * is_q.where(
      UOp.const(D_h ** -0.5, dtypes.float32), o1)
    val_r, e_o = val_reg.after(c_done), UOp.range(epl, 5)
    lc_o, qk_v = lane * epl + e_o, val_r[e_o].load() * inv
    tok_done = UOp.group(q_out[0, hk, tok, lc_o.valid(is_q)].store(qk_v),
                         k_out[0, hk, tok, lc_o.valid(is_qk & is_q.logical_not())].store(qk_v),
                         v_out[0, hv, tok, lc_o.valid(is_qk.logical_not())].store(val_r[e_o].load())).end(e_o)
    return tok_done.end(lane, tok, g).sink(arg=KernelInfo(name=f"qwen4_gdn_conv_qknorm_b{T_pad}", opts_to_apply=()))
  snap_cap = max(save_snaps, max_snaps)
  q_out, k_out = _p(0, (1, H_k, T_pad, D_h), dtypes.float32), _p(1, (1, H_k, T_pad, D_h), dtypes.float32)
  v_out, conv_state = _p(2, (1, H_v, T_pad, D_h), dtypes.float32), _p(3, (1, hist, conv_ch), dtypes.float32)
  conv_snap = _p(4, (snap_cap, 1, hist, conv_ch), dtypes.float32) if save_snaps > 0 else None
  s0 = 5 if save_snaps > 0 else 4
  qkv, conv_w = _p(s0, (1, T_pad, qs), qkv_dt), _p(s0 + 1, (conv_ch, K_conv), w_dt)
  sp, vtok, waves = _unbind(_v(s0 + 2, "start_pos")), _vtok(T_pad, s0 + 3), min(T_pad, 8)
  rs = _unbind(_v(s0 + (4 if T_pad > 1 else 3), "rec_slot")) if (use_rec_slot and conv_snap is not None) else None
  g = UOp.range(2 * H_k + H_v, 0, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  z0, o1 = UOp.const(0.0, dtypes.float32), UOp.const(1.0, dtypes.float32)

  st_lds, j_l, e_l = UOp.alloc((hist, D_h), dtypes.float32, addrspace=AddrSpace.LOCAL), UOp.range(hist, 2), UOp.range(epl, 3)
  lc_l = lane * epl + e_l
  st_src = (rs.eq(0).where(conv_state[0, j_l, g * D_h + lc_l].load(),
                           conv_snap[(rs - 1).maximum(0).minimum(snap_cap - 1), 0, j_l, g * D_h + lc_l].load())
            if (rs is not None and conv_snap is not None) else conv_state[0, j_l, g * D_h + lc_l].load())
  b_st = st_lds[j_l, lc_l.valid(wave.eq(0))].store(sp.eq(0).where(z0, st_src)).end(e_l, j_l).barrier()
  st_r = st_lds.after(b_st)
  def _win(idx:UOp, lc:UOp) -> UOp:
    return (idx < hist).where(st_r[idx.minimum(hist - 1), lc].load(),
                              qkv[0, (idx - hist).maximum(0).minimum(T_pad - 1), g * D_h + lc].load().float())

  j_u, e_u = UOp.range(hist, 4), UOp.range(epl, 5)
  lc_u = lane * epl + e_u
  st_ops = [conv_state.after(b_st)[0, j_u, (g * D_h + lc_u).valid(wave.eq(0))].store(_win(vtok + j_u, lc_u))]
  if conv_snap is not None:
    for s_i in range(save_snaps):
      st_ops.append(conv_snap.after(b_st)[s_i, 0, j_u, (g * D_h + lc_u).valid(wave.eq(0))].store(_win(UOp.const(s_i + 1, dtypes.weakint) + j_u, lc_u)))
  st_upd = (UOp.group(*st_ops) if len(st_ops) > 1 else st_ops[0]).end(e_u, j_u)

  w_reg, e_w, d_w = UOp.alloc((epl, K_conv), dtypes.float32, addrspace=AddrSpace.REG), UOp.range(epl, 6), UOp.range(K_conv, 7)
  w_r = w_reg.after(w_reg[e_w, d_w].store(conv_w[g * D_h + lane * epl + e_w, d_w].load().float()).end(d_w, e_w))

  is_q, is_qk = g < H_k, g < 2 * H_k
  hk, hv = is_q.where(g, (g - H_k).maximum(0)).minimum(H_k - 1), (g - 2 * H_k).maximum(0).minimum(H_v - 1)

  it = UOp.range((T_pad + waves - 1) // waves, 8)
  t_raw = wave + it * waves
  ok_t, t = t_raw < T_pad, t_raw.minimum(T_pad - 1)
  val_reg, ss, e_c = UOp.alloc((epl,), dtypes.float32, addrspace=AddrSpace.REG), _reg((1,), 0.0, it), UOp.range(epl, 9)
  acc, d_c = _reg((1,), 0.0, it, e_c), UOp.range(K_conv, 10)
  acc_d = acc[0].store(acc.after(d_c)[0].load() + _win(t + d_c, lane * epl + e_c) * w_r[e_c, d_c].load()).end(d_c)
  av = acc.after(acc_d)[0].load()
  yv = (ok_t & (t < vtok)).where(av * (o1 + _fast_exp2(-av * LOG2E)).reciprocal(), z0)
  c_done = UOp.group(val_reg.after(it)[e_c].store(yv), ss[0].store(ss.after(e_c)[0].load() + yv * yv)).end(e_c)

  inv = (warp_reduce(ss.after(c_done)[0].load(), full_wave=True, dpp=True) + UOp.const(1e-6, dtypes.float32)).rsqrt() * is_q.where(
    UOp.const(D_h ** -0.5, dtypes.float32), o1)
  val_r, e_o = val_reg.after(c_done), UOp.range(epl, 11)
  lc_o, qk_v = lane * epl + e_o, val_r[e_o].load() * inv
  tok_done = UOp.group(q_out[0, hk, t, lc_o.valid(ok_t & is_q)].store(qk_v),
                       k_out[0, hk, t, lc_o.valid(ok_t & is_qk & is_q.logical_not())].store(qk_v),
                       v_out[0, hv, t, lc_o.valid(ok_t & is_qk.logical_not())].store(val_r[e_o].load())).end(e_o, it)
  return UOp.group(st_upd, tok_done).end(lane, wave, g).sink(arg=KernelInfo(name="qwen4_gdn_conv_qknorm", opts_to_apply=()))

@functools.cache
def gdn_norm_gate(H_v:int, D_v:int, T_pad:int, *, eps:float, gate_dt:DType, w_dt:DType, out_dt:DType,
                  gate_stride:int=0, gate_off:int=0) -> UOp:
  assert D_v % 32 == 0, f"gdn_norm_gate requires D_v % 32 == 0, got {D_v}"
  gs, epl, one, z0 = gate_stride or (H_v * D_v), D_v // 32, UOp.const(1.0, dtypes.float32), UOp.const(0.0, dtypes.float32)
  z_out = _p(0, (1, T_pad, H_v * D_v), out_dt)
  core, out_gate, w_norm = _p(1, (1, H_v, T_pad, D_v), dtypes.float32), _p(2, (1, T_pad, gs), gate_dt), _p(3, (D_v,), w_dt)
  vtok = _vtok(T_pad, 4)
  tok, h = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(H_v, 1, AxisType.GLOBAL)
  lane = UOp.range(WARP_SIZE, -1, AxisType.WARP)
  is_v = tok < vtok
  c_reg, ss, e1 = UOp.alloc((epl,), dtypes.float32, addrspace=AddrSpace.REG), _reg((1,), 0.0), UOp.range(epl, 2)
  cv = is_v.where(core[0, h, tok, lane * epl + e1].load(), z0)
  ld = UOp.group(c_reg[e1].store(cv), ss[0].store(ss.after(e1)[0].load() + cv * cv)).end(e1)
  inv = (warp_reduce(ss.after(ld)[0].load(), full_wave=True, dpp=True) * UOp.const(1.0 / D_v, dtypes.float32) +
         UOp.const(eps, dtypes.float32)).rsqrt()
  c_r, e2 = c_reg.after(ld), UOp.range(epl, 3)
  d_loc = lane * epl + e2
  gv = out_gate[0, tok, gate_off + h * D_v + d_loc].load().float()
  g_act = (one + _fast_exp2(-gv * LOG2E)).reciprocal()
  st = z_out[0, tok, h * D_v + d_loc].store(is_v.where(c_r[e2].load() * inv * w_norm[d_loc].load().float() * g_act, z0).cast(out_dt)).end(e2)
  return st.end(lane, h, tok).sink(arg=KernelInfo(name="qwen4_gdn_norm_gate", opts_to_apply=()))

@functools.cache
def qk_norm_rope_kv(H:int, H_kv:int, D_h:int, R_d:int, T_pad:int, N_phys:int, F_len:int, *,
                    eps:float, qg_dt:DType, k_dt:DType, v_dt:DType, wq_dt:DType, wk_dt:DType) -> UOp:
  assert D_h % 64 == 0 and R_d % 2 == 0 and R_d <= D_h, f"invalid qk_norm_rope_kv D_h={D_h} R_d={R_d}"
  q_f16, cache_kv = _p(0, (1, H, T_pad, D_h), dtypes.half), _p(1, (2, 1, H_kv, N_phys, D_h), dtypes.half)
  qg_in = _p(2, (1, T_pad, H * 2 * D_h), qg_dt)
  k_in, v_in = _p(3, (1, T_pad, H_kv * D_h), k_dt), _p(4, (1, T_pad, H_kv * D_h), v_dt)
  w_q, w_k, freqs = _p(5, (D_h,), wq_dt), _p(6, (D_h,), wk_dt), _p(7, (F_len, max(R_d, 2)), dtypes.float32)
  sp, vtok, pairs, half_r = _unbind(_v(8, "start_pos")), _vtok(T_pad, 9), D_h // 64, R_d // 2
  tok, ha = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(H + H_kv, 1, AxisType.GLOBAL)
  lane = UOp.range(WARP_SIZE, -1, AxisType.WARP)
  is_v, is_q, h_q, kh = tok < vtok, ha < H, ha.minimum(H - 1), (ha - H).maximum(0).minimum(H_kv - 1)
  pos_raw, z0 = sp + tok, UOp.const(0.0, dtypes.float32)
  pos = pos_raw.maximum(0)
  p_reg, ss = UOp.alloc((pairs, 2), dtypes.float32, addrspace=AddrSpace.REG), _reg((1,), 0.0)
  p1 = UOp.range(pairs, 2)
  pair1 = p1 * 32 + lane
  in_r1 = pair1 < half_r
  d0_1, d1_1 = in_r1.where(pair1, pair1 * 2), in_r1.where(pair1 + half_r, pair1 * 2 + 1)
  ev1 = is_v.where(is_q.where(qg_in[0, tok, (h_q * 2) * D_h + d0_1].load().float(), k_in[0, tok, kh * D_h + d0_1].load().float()), z0)
  od1 = is_v.where(is_q.where(qg_in[0, tok, (h_q * 2) * D_h + d1_1].load().float(), k_in[0, tok, kh * D_h + d1_1].load().float()), z0)
  ld = UOp.group(p_reg[p1, 0].store(ev1), p_reg[p1, 1].store(od1),
                 ss[0].store(ss.after(p1)[0].load() + ev1 * ev1 + od1 * od1)).end(p1)
  inv = (warp_reduce(ss.after(ld)[0].load(), full_wave=True, dpp=True) * UOp.const(1.0 / D_h, dtypes.float32) +
         UOp.const(eps, dtypes.float32)).rsqrt()
  p_r, p2 = p_reg.after(ld), UOp.range(pairs, 3)
  pair2 = p2 * 32 + lane
  in_r2 = pair2 < half_r
  d0_2, d1_2 = in_r2.where(pair2, pair2 * 2), in_r2.where(pair2 + half_r, pair2 * 2 + 1)
  e_n = p_r[p2, 0].load() * inv * is_q.where(w_q[d0_2].load().float(), w_k[d0_2].load().float())
  o_n = p_r[p2, 1].load() * inv * is_q.where(w_q[d1_2].load().float(), w_k[d1_2].load().float())
  if R_d > 0:
    f_row, p_f = pos.minimum(F_len - 1), pair2.minimum(half_r - 1)
    c_v, s_v = freqs[f_row, p_f].load(), freqs[f_row, half_r + p_f].load()
    e_f, o_f = in_r2.where(e_n * c_v - o_n * s_v, e_n), in_r2.where(o_n * c_v + e_n * s_v, o_n)
  else:
    e_f, o_f = e_n, o_n
  kv_slot, is_kv = pos.minimum(N_phys - 1), is_v & is_q.logical_not() & (pos_raw >= 0) & (pos_raw < N_phys)
  st = UOp.group(
    q_f16[0, h_q, tok, d0_2.valid(is_q)].store(is_v.where(e_f, z0).cast(dtypes.half)),
    q_f16[0, h_q, tok, d1_2.valid(is_q)].store(is_v.where(o_f, z0).cast(dtypes.half)),
    cache_kv[0, 0, kh, kv_slot, d0_2.valid(is_kv)].store(e_f.cast(dtypes.half)),
    cache_kv[0, 0, kh, kv_slot, d1_2.valid(is_kv)].store(o_f.cast(dtypes.half)),
    cache_kv[1, 0, kh, kv_slot, d0_2.valid(is_kv)].store(v_in[0, tok, kh * D_h + d0_2].load().cast(dtypes.half)),
    cache_kv[1, 0, kh, kv_slot, d1_2.valid(is_kv)].store(v_in[0, tok, kh * D_h + d1_2].load().cast(dtypes.half))).end(p2)
  return st.end(lane, ha, tok).sink(arg=KernelInfo(name="qwen4_qk_norm_rope_kv", opts_to_apply=()))

@functools.cache
def moe_swiglu(H_ffn:int, K:int, T_pad:int, *, gate_dt:DType, up_dt:DType, out_dt:DType) -> UOp:
  assert H_ffn % 4 == 0, f"moe_swiglu requires hidden_dim % 4 == 0, got {H_ffn}"
  rows, n4 = T_pad * K, H_ffn // 4
  out, gate, up = _p(0, (1, rows, H_ffn), out_dt), _p(1, (1, rows, H_ffn), gate_dt), _p(2, (1, rows, H_ffn), up_dt)
  vtok = _vtok(T_pad, 3)
  waves = min(8, max(1, (n4 + 31) // 32))
  threads = waves * 32
  tok, blk = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range((n4 + threads - 1) // threads, 1, AxisType.GLOBAL)
  g_r = UOp.range(K, 4, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  i4, is_v, row = blk * threads + wave * 32 + lane, tok < vtok, tok * K + g_r
  ok, d0 = i4 < n4, i4.minimum(n4 - 1) * 4
  gv, uv = _amd_load(gate[0, row, d0], 4), _amd_load(up[0, row, d0], 4)
  one, z = UOp.const(1.0, dtypes.float32), UOp.const(0.0, dtypes.float32)
  st = UOp.group(*(out[0, row, (d0 + j).valid(ok)].store(
    is_v.where(gv[j].float() * (one + _fast_exp2(-gv[j].float() * LOG2E)).reciprocal() * uv[j].float(), z).cast(out_dt)) for j in range(4)))
  return st.end(lane, wave, g_r, blk, tok).sink(arg=KernelInfo(name="qwen4_moe_swiglu", opts_to_apply=()))

@functools.cache
def moe_topk_softmax(E:int, K:int, T_pad:int, *, lg_dt:DType) -> UOp:
  sel_out, prob_out, logits = _p(0, (1, T_pad, K), dtypes.int32), _p(1, (1, T_pad, K), dtypes.float32), _p(2, (1, T_pad, E), lg_dt)
  vtok, epl = _vtok(T_pad, 3), (E + 31) // 32
  tok, lane = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  is_v, neg_inf, inf_i = tok < vtok, UOp.const(-math.inf, dtypes.float32), UOp.const(0x7fffffff, dtypes.int32)
  vals = UOp.alloc((epl,), dtypes.float32, addrspace=AddrSpace.REG)
  j0 = UOp.range(epl, 1)
  e0 = j0 * 32 + lane
  v_init = vals[j0].store((is_v & (e0 < E)).where(logits[0, tok, e0.minimum(E - 1)].load().float(), neg_inf)).end(j0)
  top_v, top_i = UOp.alloc((K,), dtypes.float32, addrspace=AddrSpace.REG), UOp.alloc((K,), dtypes.int32, addrspace=AddrSpace.REG)
  ki = UOp.range(K, 2)
  bv, bi = _reg((1,), -math.inf, v_init, ki), UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG).after(v_init, ki)
  bi = bi.after(bi[0].store(inf_i))
  j1 = UOp.range(epl, 3)
  e1 = (j1 * 32 + lane).cast(dtypes.int32)
  v1, cv, ci = vals.after(v_init, ki)[j1].load(), bv.after(j1)[0].load(), bi.after(j1)[0].load()
  tk1 = (v1 > cv) | (v1.eq(cv) & (e1 < ci))
  loc_done = UOp.group(bv[0].store(tk1.where(v1, cv)), bi[0].store(tk1.where(e1, ci))).end(j1)
  wv, wi = bv.after(loc_done)[0].load(), bi.after(loc_done)[0].load()
  for m in (16, 8, 4, 2, 1):
    ov, oi = _lane_xor(wv, m, dpp=True), _lane_xor(wi, m, dpp=True)
    tk = (ov > wv) | (ov.eq(wv) & (oi < wi))
    wv, wi = tk.where(ov, wv), tk.where(oi, wi)
  j2 = UOp.range(epl, 4)
  e2 = (j2 * 32 + lane).cast(dtypes.int32)
  clr = vals.after(loc_done)[j2].store(e2.eq(wi).where(neg_inf, vals.after(loc_done)[j2].load())).end(j2)
  k_done = UOp.group(clr, top_v.after(v_init)[ki].store(wv), top_i.after(v_init)[ki].store(wi)).end(ki)
  tv_r, ti_r = top_v.after(k_done), top_i.after(k_done)
  z0 = UOp.const(0.0, dtypes.float32)
  max_v = _fast_fmax(tv_r[UOp.const(0, dtypes.weakint)].load(), UOp.const(-1e30, dtypes.float32))
  ks = UOp.range(K, 5)
  sum_e = _fast_exp2((tv_r[ks].load() - max_v) * LOG2E).reduce(ks, arg=(Ops.ADD, 0))
  inv_s = (sum_e > z0).where(sum_e.reciprocal(), z0)
  ko = UOp.range(K, 6)
  p_v, ti = _fast_exp2((tv_r[ko].load() - max_v) * LOG2E) * inv_s, ti_r[ko].load()
  st = UOp.group(
    sel_out[0, tok, ko.valid(lane.eq(0))].store((is_v & (ti < E)).where(ti, UOp.const(-1, dtypes.int32))),
    prob_out[0, tok, ko.valid(lane.eq(0))].store(is_v.where(p_v, z0))).end(ko)
  return st.end(lane, tok).sink(arg=KernelInfo(name="qwen4_moe_topk_softmax", opts_to_apply=()))

# ******** QSA indexer & sparse flash attention kernels ********

def _qsa_pdims(p:UOp, lane:UOp, D_i:int, rope_dim:int) -> tuple[UOp, UOp, UOp]:
  r_half, pair = rope_dim // 2, p * 32 + lane
  rem = (pair - r_half).maximum(0)
  return pair, (pair < r_half).where(pair, rope_dim + rem), (pair < r_half).where(pair + r_half, rope_dim + (D_i // 2 - r_half) + rem)

def _qsa_rope(e_n:UOp, o_n:UOp, pair:UOp, f_row:UOp, freqs:UOp, rope_dim:int) -> tuple[UOp, UOp]:
  if rope_dim <= 0: return e_n, o_n
  r_half, f_max = rope_dim // 2, max(rope_dim, 2) - 1
  do_r = pair < r_half
  c_v, s_v = do_r.where(freqs[f_row, pair.minimum(f_max)].load(), 1.0), do_r.where(freqs[f_row, (r_half + pair).minimum(f_max)].load(), 0.0)
  return do_r.where(e_n * c_v - o_n * s_v, e_n), do_r.where(o_n * c_v + e_n * s_v, o_n)

def _qsa_slot(sel_pools:UOp, tok:UOp, j_cur:UOp, n_tot:UOp, n_comp:UOp, sp_cap:int, use_sp:UOp,
              kpool:int, K_pools:int, N_p:int, N_kv:int) -> tuple[UOp, UOp]:
  ok_j, j_s = j_cur < n_tot, j_cur.minimum((n_tot - 1).maximum(0))
  pid_raw = sel_pools[0, tok, (j_s // kpool).minimum(K_pools - 1)].load().cast(dtypes.weakint)
  pid_ok, pid = (pid_raw >= 0) & (pid_raw < N_p), pid_raw.maximum(0).minimum(N_p - 1)
  kv_slot = use_sp.where((j_s < sp_cap).where(pid * kpool + (j_s % kpool), n_comp * kpool + (j_s - sp_cap)), j_s)
  kv_ok = ok_j & (use_sp.logical_not() | (j_s >= sp_cap) | pid_ok) & (kv_slot >= 0) & (kv_slot < N_kv)
  return kv_ok, kv_slot.maximum(0).minimum(N_kv - 1)

@functools.cache
def qsa_q_norm_k_store(H_i:int, D_i:int, rope_dim:int, T_pad:int, N_kg:int, F_len:int, *, eps:float,
                       iq_dt:DType, ik_dt:DType, wq_dt:DType,
                       paged:bool=False, batched:bool=False, max_pages:int=4096) -> UOp:
  assert D_i % 64 == 0 and rope_dim % 2 == 0, "qsa_q_norm_k_store requires D_i%64==0, rope_dim%2==0"
  assert (not batched) or paged, "qsa_q_norm_k_store batched mode requires paged=True"
  iq_out, cache_kg = _p(0, (1, T_pad, H_i, D_i), dtypes.half), _p(1, (1, N_kg, D_i), dtypes.half)
  iq_in, ik_in = _p(2, (1, T_pad, H_i * D_i), iq_dt), _p(3, (1, T_pad, D_i), ik_dt)
  w_q, freqs = _p(4, (D_i,), wq_dt), _p(5, (F_len, max(rope_dim, 2)), dtypes.float32)
  pairs = D_i // 64
  tok, hi = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(H_i + 1, 1, AxisType.GLOBAL)
  lane = UOp.range(WARP_SIZE, -1, AxisType.WARP)
  is_q, h_q, z0 = hi < H_i, hi.minimum(H_i - 1), UOp.const(0.0, dtypes.float32)
  if batched:
    positions = _p(6, (T_pad,), dtypes.int32)
    block_tables = _p(7, (T_pad, max_pages), dtypes.int32)
    pos_raw = positions[tok].load().cast(dtypes.weakint)
    is_v = pos_raw >= 0
  else:
    sp, vtok = _unbind(_v(6, "start_pos")), _vtok(T_pad, 7)
    block_tables = _p(8, (1, max_pages), dtypes.int32) if paged else None
    pos_raw = sp + tok
    is_v = tok < vtok
  pos = pos_raw.maximum(0)
  f_row = pos.minimum(F_len - 1)
  if paged:
    assert block_tables is not None
    lpg = pos // 64
    bt_row = tok if batched else UOp.const(0, dtypes.weakint)
    pg = block_tables[bt_row, lpg.minimum(max_pages - 1)].load().cast(dtypes.weakint)
    pslot_raw = pg * 64 + (pos % 64)
    kg_slot = pslot_raw.maximum(0).minimum(N_kg - 1)
    is_k = is_v & is_q.logical_not() & (pos_raw >= 0) & (lpg < max_pages) & (pg >= 0) & (pslot_raw < N_kg)
  else:
    kg_slot = pos.minimum(N_kg - 1)
    is_k = is_v & is_q.logical_not() & (pos_raw >= 0) & (pos_raw < N_kg)
  p_reg, ss = UOp.alloc((pairs, 2), dtypes.float32, addrspace=AddrSpace.REG), _reg((1,), 0.0)
  p1 = UOp.range(pairs, 2)
  _, d_ev1, d_od1 = _qsa_pdims(p1, lane, D_i, rope_dim)
  ev1 = is_v.where(is_q.where(iq_in[0, tok, h_q * D_i + d_ev1].load().float(), ik_in[0, tok, d_ev1].load().float()), z0)
  od1 = is_v.where(is_q.where(iq_in[0, tok, h_q * D_i + d_od1].load().float(), ik_in[0, tok, d_od1].load().float()), z0)
  ld = UOp.group(p_reg[p1, 0].store(ev1), p_reg[p1, 1].store(od1), ss[0].store(ss.after(p1)[0].load() + ev1 * ev1 + od1 * od1)).end(p1)
  inv = (warp_reduce(ss.after(ld)[0].load(), full_wave=True, dpp=True) * UOp.const(1.0 / D_i, dtypes.float32) +
         UOp.const(eps, dtypes.float32)).rsqrt()
  p_r, p2 = p_reg.after(ld), UOp.range(pairs, 3)
  pair2, d_ev2, d_od2 = _qsa_pdims(p2, lane, D_i, rope_dim)
  e_f, o_f = _qsa_rope(p_r[p2, 0].load() * inv * w_q[d_ev2].load().float(), p_r[p2, 1].load() * inv * w_q[d_od2].load().float(),
                       pair2, f_row, freqs, rope_dim)
  st = UOp.group(
    iq_out[0, tok, h_q, d_ev2.valid(is_q)].store(is_v.where(e_f, z0).cast(dtypes.half)),
    iq_out[0, tok, h_q, d_od2.valid(is_q)].store(is_v.where(o_f, z0).cast(dtypes.half)),
    cache_kg[0, kg_slot, d_ev2.valid(is_k)].store(p_r[p2, 0].load().cast(dtypes.half)),
    cache_kg[0, kg_slot, d_od2.valid(is_k)].store(p_r[p2, 1].load().cast(dtypes.half))).end(p2)
  kname = "qwen4_qsa_q_norm_k_store" + ("_paged_b" if batched else "_paged" if paged else "")
  return st.end(lane, hi, tok).sink(arg=KernelInfo(name=kname, opts_to_apply=()))

@functools.cache
def qsa_pool_k(D_i:int, kpool:int, rope_dim:int, T_pad:int, N_p:int, N_kg:int, F_len:int, *, eps:float, wk_dt:DType,
               paged:bool=False, batched:bool=False, max_pages:int=4096) -> UOp:
  assert D_i % 64 == 0 and rope_dim % 2 == 0
  assert (not batched) or paged, "qsa_pool_k batched mode requires paged=True"
  if paged: assert 64 % kpool == 0, f"paged qsa_pool_k requires 64 % kpool == 0, got kpool={kpool}"
  ppp = 64 // kpool if paged else 1
  cache_kp, cache_kg = _p(0, (1, N_p, D_i), dtypes.half), _p(1, (1, N_kg, D_i), dtypes.half)
  w_k, freqs = _p(2, (D_i,), wk_dt), _p(3, (F_len, max(rope_dim, 2)), dtypes.float32)
  pairs, inv_kp = D_i // 64, UOp.const(1.0 / kpool, dtypes.float32)
  if batched:
    positions = _p(4, (T_pad,), dtypes.int32)
    block_tables = _p(5, (T_pad, max_pages), dtypes.int32)
    pi, lane = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
    pos_raw = positions[pi].load().cast(dtypes.weakint)
    pos = pos_raw.maximum(0)
    p_raw = pos // kpool
    lpg = pos // 64
    pg = block_tables[pi, lpg.minimum(max_pages - 1)].load().cast(dtypes.weakint)
    phys_p_raw = pg * ppp + (p_raw % ppp)
    ok_p = (pos_raw >= 0) & (lpg < max_pages) & (pg >= 0) & (phys_p_raw < N_p)
    p = phys_p_raw.maximum(0).minimum(N_p - 1)
    f_row = (p_raw * kpool).minimum(F_len - 1)
  else:
    sp, vtok = _unbind(_v(4, "start_pos")).maximum(0), _vtok(T_pad, 5)
    block_tables = _p(6, (1, max_pages), dtypes.int32) if paged else None
    p0, p1 = sp // kpool, (sp + vtok - 1) // kpool
    n_p_max = (T_pad + kpool - 1) // kpool + 1
    pi, lane = UOp.range(n_p_max, 0, AxisType.GLOBAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
    p_raw = p0 + pi
    if paged:
      assert block_tables is not None
      lpg = p_raw // ppp
      pg = block_tables[0, lpg.minimum(max_pages - 1)].load().cast(dtypes.weakint)
      phys_p_raw = pg * ppp + (p_raw % ppp)
      ok_p = (p_raw <= p1) & (lpg < max_pages) & (pg >= 0) & (phys_p_raw < N_p)
      p = phys_p_raw.maximum(0).minimum(N_p - 1)
      f_row = (p_raw * kpool).minimum(F_len - 1)
    else:
      ok_p, p = (p_raw <= p1) & (p_raw < N_p), p_raw.minimum(N_p - 1)
      f_row = (p * kpool).minimum(F_len - 1)
  p_reg, ss = UOp.alloc((pairs, 2), dtypes.float32, addrspace=AddrSpace.REG), _reg((1,), 0.0)
  pp1 = UOp.range(pairs, 1)
  _, d_ev1, d_od1 = _qsa_pdims(pp1, lane, D_i, rope_dim)
  r_e, r_o = UOp.range(kpool, 2), UOp.range(kpool, 3)
  ev1 = cache_kg[0, (p * kpool + r_e).minimum(N_kg - 1), d_ev1].load().float().reduce(r_e, arg=(Ops.ADD, 0)) * inv_kp
  od1 = cache_kg[0, (p * kpool + r_o).minimum(N_kg - 1), d_od1].load().float().reduce(r_o, arg=(Ops.ADD, 0)) * inv_kp
  ld = UOp.group(p_reg[pp1, 0].store(ev1), p_reg[pp1, 1].store(od1), ss[0].store(ss.after(pp1)[0].load() + ev1 * ev1 + od1 * od1)).end(pp1)
  inv = (warp_reduce(ss.after(ld)[0].load(), full_wave=True, dpp=True) * UOp.const(1.0 / D_i, dtypes.float32) +
         UOp.const(eps, dtypes.float32)).rsqrt()
  p_r, pp2 = p_reg.after(ld), UOp.range(pairs, 4)
  pair2, d_ev2, d_od2 = _qsa_pdims(pp2, lane, D_i, rope_dim)
  e_f, o_f = _qsa_rope(p_r[pp2, 0].load() * inv * w_k[d_ev2].load().float(), p_r[pp2, 1].load() * inv * w_k[d_od2].load().float(),
                       pair2, f_row, freqs, rope_dim)
  st = UOp.group(cache_kp[0, p, d_ev2.valid(ok_p)].store(e_f.cast(dtypes.half)),
                 cache_kp[0, p, d_od2.valid(ok_p)].store(o_f.cast(dtypes.half))).end(pp2)
  kname = "qwen4_qsa_pool_k" + ("_paged_b" if batched else "_paged" if paged else "")
  return st.end(lane, pi).sink(arg=KernelInfo(name=kname, opts_to_apply=()))

@functools.cache
def qsa_scores(T_pad:int, H_i:int, D_i:int, N_p:int, kpool:int, K_pools:int, *,
               paged:bool=False, batched:bool=False, max_pages:int=4096, N_p_phys:int=0) -> UOp:
  assert D_i % 64 == 0
  assert (not batched) or paged, "qsa_scores batched mode requires paged=True"
  if paged: assert 64 % kpool == 0, f"paged qsa_scores requires 64 % kpool == 0, got kpool={kpool}"
  N_kp = N_p_phys if N_p_phys > 0 else N_p
  ppp = 64 // kpool if paged else 1
  scores, iq, cache_kp = _p(0, (T_pad, N_p), dtypes.float32), _p(1, (1, T_pad, H_i, D_i), dtypes.half), _p(2, (1, N_kp, D_i), dtypes.half)
  if batched:
    max_sp = _unbind(_v(3, "start_pos")).maximum(0)
    positions = _p(4, (T_pad,), dtypes.int32)
    block_tables = _p(5, (T_pad, max_pages), dtypes.int32)
    active_p = ((max_sp + 1) // kpool).minimum(N_p)
  else:
    sp, vtok = _unbind(_v(3, "start_pos")).maximum(0), _vtok(T_pad, 4)
    block_tables = _p(5, (1, max_pages), dtypes.int32) if paged else None
    active_p = ((sp + vtok) // kpool).minimum(N_p)
  need = active_p > K_pools
  tok = UOp.range(T_pad, 0, AxisType.GLOBAL)
  pb = UOp.range(need.where((active_p + 3) // 4, UOp.const(1, dtypes.weakint)), 1, AxisType.GLOBAL)
  wave, lane = UOp.range(4, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  p = pb * 4 + wave
  ps, epl = p.minimum(N_p - 1), D_i // 32
  if batched:
    pos_raw = positions[tok].load().cast(dtypes.weakint)
    pos_tok = pos_raw.maximum(0)
    tok_active_p = ((pos_tok + 1) // kpool).minimum(N_p)
    r_go = UOp.range(need.cast(dtypes.weakint), 3)
    ok_p = (pos_raw >= 0) & (tok_active_p > K_pools) & (p < tok_active_p)
    q_end_pos = pos_tok + 1
  else:
    r_go = UOp.range((need & (tok < vtok)).cast(dtypes.weakint), 3)
    ok_p = p < active_p
    q_end_pos = sp + tok + 1
  if paged:
    assert block_tables is not None
    lpg = ps // ppp
    bt_row = tok if batched else UOp.const(0, dtypes.weakint)
    pg = block_tables.after(r_go)[bt_row, lpg.minimum(max_pages - 1)].load().cast(dtypes.weakint)
    kp_idx = (pg * ppp + (ps % ppp)).maximum(0).minimum(N_kp - 1)
  else:
    kp_idx = ps
  e2 = epl // 2
  kv, ke = UOp.alloc((e2,), dtypes.uint32, addrspace=AddrSpace.REG), UOp.range(e2, 5)
  k_ld = kv[ke].store(_amd_load(cache_kp.after(r_go)[0, kp_idx, lane * epl + ke * 2], 2).bitcast(dtypes.uint32)[0]).end(ke)
  kr = kv.after(k_ld)
  acc, hi = _reg((1,), 0.0, k_ld), UOp.range(H_i, 4)
  dot_r, qe = _reg((1,), 0.0, hi), UOp.range(e2, 6)
  qv = _amd_load(iq.after(r_go)[0, tok, hi, lane * epl + qe * 2], 2).bitcast(dtypes.uint32)[0]
  dot_d = dot_r[0].store(_fdot2(qv, kr[qe].load(), dot_r.after(qe)[0].load())).end(qe)
  dot_h = warp_reduce(dot_r.after(dot_d)[0].load(), full_wave=True, dpp=True)
  h_done = acc[0].store(acc.after(hi)[0].load() + _fast_fmax(dot_h, UOp.const(0.0, dtypes.float32))).end(hi)
  sc = acc.after(h_done)[0].load() * UOp.const(D_i ** -0.5, dtypes.float32)
  val = (((p + 1) * kpool) <= q_end_pos).where(sc, UOp.const(-math.inf, dtypes.float32))
  kname = "qwen4_qsa_scores" + ("_paged_b" if batched else "_paged" if paged else "")
  return scores[tok, ps.valid(ok_p & lane.eq(0))].store(val).end(r_go, lane, wave, pb, tok).sink(
    arg=KernelInfo(name=kname, opts_to_apply=()))

@functools.cache
def gfx900_qsa_scores_tiled(T_pad:int, H_i:int, D_i:int, N_p:int, kpool:int, K_pools:int, *,
                            paged:bool=False, max_pages:int=4096, N_p_phys:int=0) -> UOp:
  # Vega 10 Wave64 2D-tiled (BM=32 tok x BN=32 pools, 256 thr, 2x2/thr) FP16 v_pk_fma_f16 QSA indexer score kernel.
  # Reuses each kp pool across 32 tokens x H_i heads and each iq row across 32 pools (16.5 KiB LDS, ~32 VGPRs, 0 spills).
  assert D_i == 128 and T_pad >= 32 and T_pad % 32 == 0
  if paged: assert 64 % kpool == 0, f"paged gfx900_qsa_scores_tiled requires 64 % kpool == 0, got kpool={kpool}"
  N_kp = N_p_phys if N_p_phys > 0 else N_p
  ppp = 64 // kpool if paged else 1
  scores = _p(0, (T_pad, N_p), dtypes.float32)
  iq = _p(1, (1, T_pad, H_i, D_i), dtypes.half)
  cache_kp = _p(2, (1, N_kp, D_i), dtypes.half)
  sp_v, vt_v = _v(3, "start_pos"), _vtok(T_pad, 4)
  block_tables = _p(5, (1, max_pages), dtypes.int32) if paged else None
  sp_u = _unbind(sp_v).maximum(0)
  active_p = ((sp_u + vt_v) // kpool).minimum(N_p)
  need = active_p > K_pools
  pb = UOp.range(need.where((active_p + 31) // 32, UOp.const(1, dtypes.weakint)), 0, AxisType.GLOBAL)
  tb = UOp.range(T_pad // 32, 1, AxisType.GLOBAL)
  tid = UOp.range(256, 2, AxisType.LOCAL)
  io = 1 if paged else 0
  scale = D_i ** -0.5
  bt_decl = "const int* _bt = (const int*)(@2@);" if paged else ""
  kp_idx_code = (f"int _lpg = _p / {ppp}; if (_lpg >= {max_pages}) _lpg = {max_pages - 1}; "
                 f"int _kpi = _bt[_lpg] * {ppp} + (_p % {ppp}); "
                 f"if (_kpi < 0) _kpi = 0; else if (_kpi >= {N_kp}) _kpi = {N_kp - 1};") if paged else "int _kpi = _p;"
  src = f"""({{ (void)(@{8 + io}@);
    typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
    typedef unsigned int _u4 __attribute__((ext_vector_type(4)));
    const unsigned int* _iq = (const unsigned int*)(@0@);
    const unsigned int* _kp = (const unsigned int*)(@1@);
    {bt_decl}
    float* _scores = (float*)(@{2 + io}@);
    int _pb = (int)(@{3 + io}@), _tb = (int)(@{4 + io}@), _tid = (int)(@{5 + io}@);
    int _sp = (int)(@{6 + io}@), _vtok = (int)(@{7 + io}@);
    if (_sp < 0) _sp = 0;
    if (_vtok > {T_pad}) _vtok = {T_pad};
    int _active_p = (_sp + _vtok) / {kpool};
    if (_active_p > {N_p}) _active_p = {N_p};
    int _t_base = _tb * 32, _p_base = _pb * 32;
    if (_active_p > {K_pools} && _t_base < _vtok && _p_base < _active_p) {{
      __attribute__((shared)) unsigned int _kpl[32 * 66];
      __attribute__((shared)) unsigned int _iql[32 * 66];
      int _lr = _tid >> 4, _lc = _tid & 15;
      _Pragma("unroll") for (int _r = 0; _r < 2; ++_r) {{
        int _pr = _lr + _r * 16;
        int _p = _p_base + _pr;
        int _ko = _pr * 66 + _lc * 4;
        if (_p < _active_p) {{
          {kp_idx_code}
          _u4 _v = *(const _u4*)(_kp + (long long)_kpi * 64 + _lc * 4);
          _kpl[_ko+0]=_v.x; _kpl[_ko+1]=_v.y; _kpl[_ko+2]=_v.z; _kpl[_ko+3]=_v.w;
        }} else {{ _kpl[_ko+0]=0u; _kpl[_ko+1]=0u; _kpl[_ko+2]=0u; _kpl[_ko+3]=0u; }}
      }}
      float _a00 = 0.0f, _a01 = 0.0f, _a10 = 0.0f, _a11 = 0.0f;
      int _m0 = _lr, _m1 = _lr + 16, _n0 = _lc, _n1 = _lc + 16;
      int _q0_base = _m0 * 66, _q1_base = _m1 * 66, _k0_base = _n0 * 66, _k1_base = _n1 * 66;
      _Pragma("unroll 1") for (int _hi = 0; _hi < {H_i}; ++_hi) {{
        _Pragma("unroll") for (int _r = 0; _r < 2; ++_r) {{
          int _tr = _lr + _r * 16;
          int _tok = _t_base + _tr;
          int _qo = _tr * 66 + _lc * 4;
          if (_tok < _vtok) {{
            _u4 _v = *(const _u4*)(_iq + ((long long)_tok * {H_i} + _hi) * 64 + _lc * 4);
            _iql[_qo+0]=_v.x; _iql[_qo+1]=_v.y; _iql[_qo+2]=_v.z; _iql[_qo+3]=_v.w;
          }} else {{ _iql[_qo+0]=0u; _iql[_qo+1]=0u; _iql[_qo+2]=0u; _iql[_qo+3]=0u; }}
        }}
        __builtin_amdgcn_s_barrier();
        float _d00 = 0.0f, _d01 = 0.0f, _d10 = 0.0f, _d11 = 0.0f;
        _Pragma("unroll") for (int _c = 0; _c < 2; ++_c) {{
          _h2 _s00 = __builtin_bit_cast(_h2, 0u), _s01 = __builtin_bit_cast(_h2, 0u);
          _h2 _s10 = __builtin_bit_cast(_h2, 0u), _s11 = __builtin_bit_cast(_h2, 0u);
          int _kb = _c * 32;
          _Pragma("unroll 8") for (int _k = 0; _k < 32; ++_k) {{
            _h2 _q0 = __builtin_bit_cast(_h2, _iql[_q0_base + _kb + _k]);
            _h2 _q1 = __builtin_bit_cast(_h2, _iql[_q1_base + _kb + _k]);
            _h2 _k0 = __builtin_bit_cast(_h2, _kpl[_k0_base + _kb + _k]);
            _h2 _k1 = __builtin_bit_cast(_h2, _kpl[_k1_base + _kb + _k]);
            _s00 = __builtin_elementwise_fma(_q0, _k0, _s00);
            _s01 = __builtin_elementwise_fma(_q0, _k1, _s01);
            _s10 = __builtin_elementwise_fma(_q1, _k0, _s10);
            _s11 = __builtin_elementwise_fma(_q1, _k1, _s11);
          }}
          _d00 += (float)_s00[0] + (float)_s00[1];
          _d01 += (float)_s01[0] + (float)_s01[1];
          _d10 += (float)_s10[0] + (float)_s10[1];
          _d11 += (float)_s11[0] + (float)_s11[1];
        }}
        if (_d00 > 0.0f) _a00 += _d00;
        if (_d01 > 0.0f) _a01 += _d01;
        if (_d10 > 0.0f) _a10 += _d10;
        if (_d11 > 0.0f) _a11 += _d11;
        __builtin_amdgcn_s_barrier();
      }}
      int _t0 = _t_base + _m0, _t1 = _t_base + _m1;
      int _p0 = _p_base + _n0, _p1 = _p_base + _n1;
      int _pe0 = (_p0 + 1) * {kpool}, _pe1 = (_p1 + 1) * {kpool};
      float _ninf = -__builtin_inff();
      if (_t0 < _vtok) {{
        int _qe0 = _sp + _t0 + 1;
        if (_p0 < _active_p) _scores[(long long)_t0 * {N_p} + _p0] = (_pe0 <= _qe0) ? (_a00 * {scale!r}f) : _ninf;
        if (_p1 < _active_p) _scores[(long long)_t0 * {N_p} + _p1] = (_pe1 <= _qe0) ? (_a01 * {scale!r}f) : _ninf;
      }}
      if (_t1 < _vtok) {{
        int _qe1 = _sp + _t1 + 1;
        if (_p0 < _active_p) _scores[(long long)_t1 * {N_p} + _p0] = (_pe0 <= _qe1) ? (_a10 * {scale!r}f) : _ninf;
        if (_p1 < _active_p) _scores[(long long)_t1 * {N_p} + _p1] = (_pe1 <= _qe1) ? (_a11 * {scale!r}f) : _ninf;
      }}
    }}
    0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  nat_args = (iq[0,0,0,0], cache_kp[0,0,0], *(() if not paged else (block_tables[0,0],)),
              scores[0,0], pb, tb, tid, sp_v, vt_v, UOp.const(0.0, dtypes.half))
  kname = f"gfx900_qsa_scores_tiled_t{T_pad}_h{H_i}" + ("_paged" if paged else "")
  return tok_r[0].store(_g9_nat(src, *nat_args)).end(tid, tb, pb).sink(
    arg=_nat_ki(kname, (0,)))

@functools.cache
def qsa_scores_wmma(T_pad:int, H_i:int, D_i:int, N_p:int, kpool:int, K_pools:int) -> UOp:
  assert D_i % 64 == 0
  scores, iq, cache_kp = _p(0, (T_pad, N_p), dtypes.float32), _p(1, (1, T_pad, H_i, D_i), dtypes.half), _p(2, (1, N_p, D_i), dtypes.half)
  sp, vtok = _unbind(_v(3, "start_pos")).maximum(0), _vtok(T_pad, 4)
  active_p = ((sp + vtok) // kpool).minimum(N_p)
  need = active_p > K_pools
  mb = UOp.range((T_pad + 63) // 64, 0, AxisType.GLOBAL)
  nb = UOp.range(need.where((active_p + 63) // 64, UOp.const(1, dtypes.weakint)), 1, AxisType.GLOBAL)
  wave_tot, lane = UOp.range(4, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  r_go = UOp.range((need & (mb * 64 < vtok)).cast(dtypes.weakint), 3)
  wm, wn, lane_g, lane_c, tid, n_kb, d_u32 = wave_tot // 2, wave_tot % 2, lane // 16, lane % 16, wave_tot * 32 + lane, D_i // 64, D_i // 2
  kp_u32, iq_u32 = cache_kp.flatten().bitcast(dtypes.uint32), iq.flatten().bitcast(dtypes.uint32)
  kp_lds = UOp.alloc((n_kb, 64, 32), dtypes.uint32, addrspace=AddrSpace.LOCAL)
  q_lds = UOp.alloc((64, 32), dtypes.uint32, addrspace=AddrSpace.LOCAL)

  k_kb, k_it = UOp.range(n_kb, 10), UOp.range(4, 11)
  kr_loc, kc_blk = k_it * 16 + tid // 8, tid % 8
  kp_row, kd_u32 = (nb * 64 + kr_loc).minimum(N_p - 1), k_kb * 32 + kc_blk * 4
  kv4 = _amd_load(kp_u32.after(r_go)[kp_row * d_u32 + kd_u32], 4)
  k_swz = (kc_blk ^ (kr_loc & 7)) * 4
  b_kp = UOp.group(*(kp_lds.after(r_go)[k_kb, kr_loc, k_swz + j].store(kv4[j]) for j in range(4))).end(k_it, k_kb).barrier()
  kp_r, tot = kp_lds.after(b_kp), _reg((4, 8), 0.0, b_kp)
  dot_buf = UOp.alloc((4, 8), dtypes.float32, addrspace=AddrSpace.REG)

  hi = UOp.range(H_i, 20)
  dot = dot_buf.after(dot_buf.after(b_kp, hi).store(dot_buf.const_like(0.0)))
  kb, q_it = UOp.range(n_kb, 21), UOp.range(4, 22)
  qr_loc, qc_blk = q_it * 16 + tid // 8, tid % 8
  iq_row, qd_u32 = (mb * 64 + qr_loc).minimum(T_pad - 1), kb * 32 + qc_blk * 4
  qv4 = _amd_load(iq_u32.after(b_kp, hi, kb)[(iq_row * H_i + hi) * d_u32 + qd_u32], 4)
  q_swz = (qc_blk ^ (qr_loc & 7)) * 4
  b_q = UOp.group(*(q_lds.after(b_kp, hi, kb)[qr_loc, q_swz + j].store(qv4[j]) for j in range(4))).end(q_it).barrier()
  q_r, ks = q_lds.after(b_q), UOp.range(4, 25)
  q_fs = [UOp.stack(*(q_r[qr, ((ks * 2 + b2) ^ (qr & 7)) * 4 + j].load() for b2 in range(2) for j in range(4))).bitcast(dtypes.half)
          for mi in range(2) for qr in ((wm * 2 + mi) * 16 + lane_c,)]
  k_fs = [UOp.stack(*(kp_r[kb, kr, ((ks * 2 + b2) ^ (kr & 7)) * 4 + j].load() for b2 in range(2) for j in range(4))).bitcast(dtypes.half)
          for ni in range(2) for kr in ((wn * 2 + ni) * 16 + lane_c,)]
  w_done = UOp.group(*(dot[mi * 2 + ni].store(UOp.wmma(q_fs[mi], k_fs[ni], dot.after(kb, ks)[mi * 2 + ni], *WMMA_ARG))
                       for mi in range(2) for ni in range(2))).end(ks).barrier().end(kb)
  dot_f, e_r = dot.after(w_done), UOp.range(8, 30, AxisType.UPCAST)
  tot_done = UOp.group(*(tot[ti, e_r].store(tot.after(hi)[ti, e_r].load() + dot_f[ti, e_r].load().maximum(UOp.const(0.0, dtypes.float32)))
                         for ti in range(4))).end(e_r).end(hi)

  tot_f, inv_s, e_o = tot.after(tot_done), UOp.const(D_i ** -0.5, dtypes.float32), UOp.range(8, 35)
  sts = []
  for mi in range(2):
    tok_o = mb * 64 + (wm * 2 + mi) * 16 + e_o * 2 + lane_g
    for ni in range(2):
      p_o = nb * 64 + (wn * 2 + ni) * 16 + lane_c
      val = (((p_o + 1) * kpool) <= (sp + tok_o + 1)).where(tot_f[mi * 2 + ni, e_o].load() * inv_s, UOp.const(-math.inf, dtypes.float32))
      sts.append(scores[tok_o.minimum(T_pad - 1).valid((tok_o < vtok) & (p_o < active_p)), p_o.minimum(N_p - 1)].store(val))
  return UOp.group(*sts).end(e_o, r_go, lane, wave_tot, nb, mb).sink(arg=KernelInfo(name="qwen4_qsa_scores_wmma", opts_to_apply=()))

@functools.cache
def qsa_indexer_topk(T_pad:int, N_p:int, kpool:int, K_pools:int, *, batched:bool=False, sel_group:int=1) -> UOp:
  assert 1 <= K_pools < 65536, f"qsa_indexer_topk requires 1 <= K_pools < 65536, got {K_pools}"
  assert sel_group in (1, 2, 4) and (sel_group == 1 or (not batched and T_pad % sel_group == 0)), (
    f"qsa_indexer_topk invalid sel_group={sel_group} for T_pad={T_pad} batched={batched}")
  # 3-pass 11-bit ILP-4 radix top-K (wave32 RDNA3/4) for fast 64k QSA pool selection.
  # When sel_group > 1, launches T_pad // sel_group WGs, computes max finite score across each group of sel_group
  # adjacent tokens over common completed pools p < (sp + t0 + 1) // kpool, and broadcasts top-K pool IDs to all rows in the group.
  n_grp = T_pad // sel_group
  out_idx, scores = _p(0, (1, T_pad, K_pools), dtypes.int32), _p(1, (T_pad, N_p), dtypes.float32)
  row, wave, lane = UOp.range(n_grp, 0, AxisType.GLOBAL), UOp.range(16, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid = wave * 32 + lane
  t0 = row * sel_group if sel_group > 1 else row
  vt_t: UOp|None = None
  if batched:
    sp_max = _unbind(_v(2, "start_pos")).maximum(0)
    positions = _p(3, (T_pad,), dtypes.int32)
    pos_r = positions[row].load().cast(dtypes.weakint)
    active_p = ((pos_r.maximum(0) + 1) // kpool).minimum(N_p)
    vc = ((pos_r >= 0) & (active_p > K_pools)).where(active_p, 0).cast(dtypes.weakint).minimum(N_p).maximum(0)
    max_active_p = ((sp_max + 1) // kpool).minimum(N_p)
    vc_bound = (max_active_p > K_pools).where(max_active_p, 0)
  else:
    sp_t, vt_t = _unbind(_v(2, "start_pos")).maximum(0), _vtok(T_pad, 3)
    if sel_group > 1:
      n_comp_g = ((sp_t + t0 + 1) // kpool).minimum(N_p)
      vc = ((t0 < vt_t) & (n_comp_g > K_pools)).where(n_comp_g, 0).cast(dtypes.weakint).minimum(N_p).maximum(0)
      vc_bound = vc
    else:
      active_p = ((sp_t + vt_t) // kpool).minimum(N_p)
      n_cols = (active_p > K_pools).where(active_p, 0)
      vc = (row < vt_t).where(n_cols, 0).cast(dtypes.weakint).minimum(N_p).maximum(0)
      vc_bound = vc
  k_u = UOp.const(K_pools, dtypes.uint32)
  need_sort, n_steps, n_steps1 = vc > K_pools, (vc_bound + 2047) // 2048, (vc_bound + 511) // 512
  hist, wsum, meta = (UOp.alloc(sh, dtypes.uint32, addrspace=AddrSpace.LOCAL) for sh in ((2048,), (16,), (2,)))
  sink_r, st = (UOp.alloc((n,), dtypes.uint32, addrspace=AddrSpace.REG) for n in (4, 3))
  out_1d, sc_1d = out_idx.base, scores.base
  neg_inf = UOp.const(-math.inf, dtypes.float32)
  def u32(v:int) -> UOp: return UOp.const(v, dtypes.uint32)
  def atomic_add(ptr:UOp, val:UOp, en:UOp) -> UOp:
    return _nat("(({2}) ? __atomic_fetch_add(({0}), ({1}), __ATOMIC_RELAXED) : 0u)", dtypes.uint32, ptr, val, en, inline=False)
  def wscan(val:UOp, width:int=32) -> tuple[UOp, UOp]:
    s, d = val, 1
    while d < width:
      peer = _ds_bpermute((lane - d).maximum(0).cast(dtypes.int32) << 2, s, inline=False)
      s, d = (lane >= d).where(s + peer, s), d * 2
    return s - val, _ds_bpermute(UOp.const((width - 1) << 2, dtypes.int32), s, inline=False)
  def to_kv(u:UOp, in_b:UOp) -> tuple[UOp, UOp]:
    u = u.eq(u32(0x80000000)).where(u32(0), u)
    key = (u >> 31).ne(u32(0)).where(u ^ u32(0xffffffff), u | u32(0x80000000))
    return key, in_b & u.ne(u32(0xff800000)) & ((u & u32(0x7fffffff)) <= u32(0x7f800000))
  def load_score_u32(c:UOp) -> UOp:
    if sel_group == 1: return sc_1d[(row * N_p + c).valid(c < vc)].load().bitcast(dtypes.uint32)
    assert vt_t is not None
    # Clamp ts to vt_t - 1 (all valid tokens in [t0, t0+sel_group-1] have valid scores for c < vc) -> eliminates per-sg predicate SGPRs!
    vt_m1 = (vt_t - 1).maximum(0)
    in_c = c < vc
    mx = sc_1d[(t0.minimum(vt_m1) * N_p + c).valid(in_c)].load()
    for sg in range(1, sel_group):
      vs = sc_1d[((t0 + sg).minimum(vt_m1) * N_p + c).valid(in_c)].load()
      mx = _fast_fmax(mx, vs)
    return mx.bitcast(dtypes.uint32)
  def load_ilp4(step:UOp) -> list[tuple[UOp, UOp, UOp]]:
    cols = [tid + (step * 4 + j) * 512 for j in range(4)]
    us = [load_score_u32(c) for c in cols]
    return [(cols[j], *to_kv(us[j], cols[j] < vc)) for j in range(4)]

  prev = UOp.group(st[0].store(need_sort.where(u32(0), u32(0x00800000))), st[1].store(need_sort.where(k_u, u32(0))),
                   st[2].store(u32(0)), meta[tid.minimum(1).valid(tid < 2)].store(u32(0))).barrier()
  p = UOp.range(4, 5)
  shift = p.eq(0).where(u32(21), p.eq(1).where(u32(10), u32(0)))
  bmask = p.eq(2).where(u32(1023), u32(2047))
  pref_mask = p.eq(0).where(u32(0), p.eq(1).where(u32(0xffe00000), u32(0xfffffc00)))
  pref, rem_now = st.after(prev, p)[0].load(), st.after(prev, p)[1].load()
  r_act, hc = UOp.range(((p < 3) & rem_now.ne(u32(0))).cast(dtypes.weakint), 7), UOp.range(4, 30)
  h_clr = UOp.group(hist.after(prev, p, r_act)[tid + hc * 512].store(u32(0)).end(hc),
                    meta.after(prev, p, r_act)[UOp.const(0, dtypes.weakint).valid(tid.eq(0))].store(u32(0))).barrier()
  ci = UOp.range(n_steps, 10)
  h_acc = UOp.group(*(sink_r.after(h_clr, ci)[j].store(atomic_add(
    hist.after(h_clr, ci)[((k >> shift) & bmask).cast(dtypes.weakint)], u32(1), ok & (k & pref_mask).eq(pref)))
    for j, (_, k, ok) in enumerate(load_ilp4(ci)))).end(ci).barrier()
  hr = hist.after(h_acc)
  cs = [hr[2047 - (tid * 4 + j)].load() for j in range(4)]
  my_s = cs[0] + cs[1] + cs[2] + cs[3]
  l_ex, w_tot = wscan(my_s, 32)
  s1 = wsum.after(h_acc)[wave.valid(lane.eq(0))].store(w_tot).barrier()
  w_ex_all, _ = wscan((lane < 16).where(wsum.after(s1)[lane.minimum(15)].load(), u32(0)), 16)
  base = _ds_bpermute(wave.cast(dtypes.int32) << 2, w_ex_all, inline=False) + l_ex
  hit = (base < rem_now) & ((base + my_s) >= rem_now)
  p1, p2, p3 = base + cs[0], base + cs[0] + cs[1], base + cs[0] + cs[1] + cs[2]
  j_win, pre_win, c_win = u32(3), p3, cs[3]
  for j, pj, pjn, cj in ((2, p2, p3, cs[2]), (1, p1, p2, cs[1]), (0, base, p1, cs[0])):
    take = pjn >= rem_now
    j_win, pre_win, c_win = take.where(u32(j), j_win), take.where(pj, pre_win), take.where(cj, c_win)
  rem_h = (pre_win + c_win).eq(rem_now).where(u32(0), rem_now - pre_win)
  win_pack = (((tid * 4).cast(dtypes.uint32) + j_win + u32(1)) << u32(16)) | rem_h
  s2 = meta.after(s1)[UOp.const(0, dtypes.weakint).valid(hit)].store(win_pack).barrier()
  win, rem_out = (res := meta.after(s2)[0].load()) >> u32(16), res & u32(0xffff)
  p_rad = UOp.group(st[0].store(win.ne(u32(0)).where(pref | ((u32(2048) - win) << shift), u32(0x00800000))),
                    st[1].store(rem_out)).end(r_act)

  r_gt, ce = UOp.range(p.eq(3).cast(dtypes.weakint), 13), UOp.range(n_steps, 14)
  egrp = load_ilp4(ce)
  is_gts = [ok & rem_now.eq(u32(0)).where(k >= pref, k > pref) for _, k, ok in egrp]
  gt_ex, gt_wtot = wscan(sum((g.cast(dtypes.uint32) for g in is_gts[1:]), is_gts[0].cast(dtypes.uint32)), 32)
  gt_b0 = atomic_add(meta.after(prev, p, r_gt, ce)[1], gt_wtot, lane.eq(0) & gt_wtot.ne(u32(0)))
  gb_st = sink_r.after(prev, p, r_gt, ce)[0].store(_ds_bpermute(UOp.const(0, dtypes.int32), gt_b0, inline=False) + gt_ex)
  pos, off, gt_sts = sink_r.after(gb_st)[0].load(), u32(0), []
  for j, (col_e, _, _) in enumerate(egrp):
    p_j = pos + off
    for sg in range(sel_group):
      gt_sts.append(out_1d[((t0 + sg) * K_pools + p_j.cast(dtypes.weakint)).valid(is_gts[j] & (p_j < k_u))].store(col_e.cast(dtypes.int32)))
    if j < 3: off = off + is_gts[j].cast(dtypes.uint32)
  gt_done = UOp.group(*gt_sts).end(ce).barrier().end(r_gt)

  r_eq, ce_eq = UOp.range((p.eq(3) & rem_now.ne(u32(0))).cast(dtypes.weakint), 15), UOp.range(n_steps1, 17)
  col_q = tid + ce_eq * 512
  key_q, valid_q = to_kv(load_score_u32(col_q), col_q < vc)
  is_eq = valid_q & key_q.eq(pref)
  eq_ex, eq_wtot = wscan(is_eq.cast(dtypes.uint32), 32)
  eq_s1 = wsum.after(gt_done, r_eq, ce_eq)[wave.valid(lane.eq(0))].store(eq_wtot).barrier()
  eq_wex_all, eq_tot = wscan((lane < 16).where(wsum.after(eq_s1)[lane.minimum(15)].load(), u32(0)), 16)
  cur_eq = st.after(gt_done, r_eq, ce_eq)[2].load()
  ep_st = sink_r.after(eq_s1)[0].store(cur_eq + _ds_bpermute(wave.cast(dtypes.int32) << 2, eq_wex_all, inline=False) + eq_ex)
  eq_pos = sink_r.after(ep_st)[0].load()
  eq_sts = [out_1d[((t0 + sg) * K_pools + (k_u - rem_now + eq_pos).cast(dtypes.weakint)).valid(is_eq & (eq_pos < rem_now))].store(col_q.cast(dtypes.int32))
            for sg in range(sel_group)]
  eq_done = UOp.group(*eq_sts, st[2].store(cur_eq + eq_tot)).barrier().end(ce_eq, r_eq)

  em_done = UOp.group(p_rad, gt_done, eq_done).end(p)
  rem_fin = st.after(em_done)[1].load()
  cnt = (meta.after(em_done)[1].load() + st.after(em_done)[2].load().minimum(rem_fin)).cast(dtypes.weakint)
  ck = UOp.range((K_pools + 511) // 512, 16)
  j = tid + ck * 512
  out_after = out_1d.after(em_done)
  fill_sts = [out_after[((t0 + sg) * K_pools + j).valid((j >= cnt) & (j < K_pools))].store(UOp.const(-1, dtypes.int32)) for sg in range(sel_group)]
  kname = "qwen4_qsa_topk" + (f"_g{sel_group}" if sel_group > 1 else "")
  return (fill_sts[0] if sel_group == 1 else UOp.group(*fill_sts)).end(
    ck, lane, wave, row).sink(arg=KernelInfo(name=kname, opts_to_apply=()))

@functools.cache
def qsa_flash_partial(H_kv:int, G:int, D_h:int, T_pad:int, N_kv:int, kpool:int, K_pools:int, N_p:int, C:int, split:bool) -> UOp:
  assert D_h % 128 == 0 and 1 <= G <= 16
  H, epl = H_kv * G, D_h // 32
  g_split = 2 if (((G >= 8) if split else (G > 8)) and G % 2 == 0) else 1
  e4, G_sub = epl // 4, G // g_split
  waves = (8 if G_sub <= 4 else 4) if split else 4
  if split:
    out, stats = _p(0, (1, H, T_pad * C, D_h), dtypes.half), _p(1, (1, H, T_pad * C, 2), dtypes.float32)
    q, cache_kv = _p(2, (1, H, T_pad, D_h), dtypes.half), _p(3, (2, 1, H_kv, N_kv, D_h), dtypes.half)
    sel_pools, sp, vtok = _p(4, (1, T_pad, K_pools), dtypes.int32), _unbind(_v(5, "start_pos")).maximum(0), _vtok(T_pad, 6)
  else:
    out, stats = _p(0, (1, H, T_pad, D_h), dtypes.float32), None
    q, cache_kv = _p(1, (1, H, T_pad, D_h), dtypes.half), _p(2, (2, 1, H_kv, N_kv, D_h), dtypes.half)
    sel_pools, sp, vtok = _p(3, (1, T_pad, K_pools), dtypes.int32), _unbind(_v(4, "start_pos")).maximum(0), _vtok(T_pad, 5)
  tok, h_gs, c = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(H_kv * g_split, 1, AxisType.GLOBAL), UOp.range(C, 2, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 3, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  is_v, h_kv, gs = tok < vtok, h_gs // g_split, h_gs % g_split
  h_base = h_kv * G + gs * G_sub
  f0, fneg = UOp.const(0.0, dtypes.float32), UOp.const(-1e30, dtypes.float32)
  scale_l2 = UOp.const(LOG2E * (D_h ** -0.5), dtypes.float32)

  q_reg = UOp.alloc((G_sub, e4, 2), dtypes.uint32, addrspace=AddrSpace.REG)
  gq, eq = UOp.range(G_sub, 4), UOp.range(e4, 41)
  qv_u = _amd_load(q[0, h_base + gq, tok, lane * epl + eq * 4], 4).bitcast(dtypes.uint32)
  q_r = q_reg.after(UOp.group(q_reg[gq, eq, 0].store(qv_u[0]), q_reg[gq, eq, 1].store(qv_u[1])).end(eq, gq))

  m_r, l_r, o_r = (UOp.alloc((G_sub,), dtypes.float32, addrspace=AddrSpace.REG),
                   UOp.alloc((G_sub,), dtypes.float32, addrspace=AddrSpace.REG), _reg((G_sub, e4, 4), 0.0))
  gi0 = UOp.range(G_sub, 5)
  ml_init = UOp.group(m_r[gi0].store(fneg), l_r[gi0].store(f0)).end(gi0)

  q_pos = sp + tok
  n_comp, sp_cap = (q_pos + 1) // kpool, K_pools * kpool
  use_sp = n_comp > K_pools
  n_tot = use_sp.where(sp_cap + (q_pos + 1 - n_comp * kpool), q_pos + 1)
  per_c = (n_tot + C - 1) // C
  j_start = c * per_c
  j_end = (j_start + per_c).minimum(n_tot)
  n_it = is_v.where(((j_end - j_start).maximum(0) + waves - 1) // waves, UOp.const(0, dtypes.weakint))

  it = UOp.range(n_it, 6)
  kv_ok, kv_s = _qsa_slot(sel_pools, tok, j_start + it * waves + wave, j_end, n_comp, sp_cap, use_sp, kpool, K_pools, N_p, N_kv)
  k_reg, v_reg = UOp.alloc((e4, 2), dtypes.uint32, addrspace=AddrSpace.REG), UOp.alloc((e4, 4), dtypes.float32, addrspace=AddrSpace.REG)
  ek = UOp.range(e4, 61)
  kvu = _amd_load(cache_kv[0, 0, h_kv, kv_s, lane * epl + ek * 4], 4).bitcast(dtypes.uint32)
  vvu = _amd_load(cache_kv[1, 0, h_kv, kv_s, lane * epl + ek * 4], 4)
  kv_ld = UOp.group(k_reg[ek, 0].store(kvu[0]), k_reg[ek, 1].store(kvu[1]),
                    *(v_reg[ek, j].store(vvu[j].float()) for j in range(4))).end(ek)
  kr, vr = k_reg.after(kv_ld), v_reg.after(kv_ld)

  gh = UOp.range(G_sub, 7)
  dot_r, ed = _reg((1,), 0.0, kv_ld, gh), UOp.range(e4, 71)
  dv = _fdot2(q_r[gh, ed, 1].load(), kr[ed, 1].load(), _fdot2(q_r[gh, ed, 0].load(), kr[ed, 0].load(), dot_r.after(ed)[0].load()))
  dot_done = dot_r[0].store(dv).end(ed)
  s_val = kv_ok.where(warp_reduce(dot_r.after(dot_done)[0].load(), full_wave=True, dpp=True) * scale_l2, fneg)
  m_old, l_old = m_r.after(ml_init, it)[gh].load(), l_r.after(ml_init, it)[gh].load()
  m_new = kv_ok.where(_fast_fmax(m_old, s_val), m_old)
  alpha, p_v = _fast_exp2(m_old - m_new), kv_ok.where(_fast_exp2(s_val - m_new), f0)
  o_in, eo = o_r.after(ml_init, it, kv_ld), UOp.range(e4, 72)
  o_upd = UOp.group(*(o_r[gh, eo, j].store(kv_ok.where(o_in[gh, eo, j].load() * alpha + p_v * vr[eo, j].load(),
                                                        o_in[gh, eo, j].load())) for j in range(4))).end(eo)
  loop_done = UOp.group(m_r[gh].store(m_new), l_r[gh].store(kv_ok.where(l_old * alpha + p_v, l_old)), o_upd).end(gh, it)

  ml_lds = UOp.alloc((G_sub, waves, 2), dtypes.float32, addrspace=AddrSpace.LOCAL)
  o_lds = UOp.alloc((G_sub, waves, D_h), dtypes.half, addrspace=AddrSpace.LOCAL)
  mf, lf, of = m_r.after(loop_done), l_r.after(loop_done), o_r.after(loop_done)
  g1, es = UOp.range(G_sub, 8), UOp.range(e4, 91)
  l_w = lf[g1].load()
  l_inv_w = (l_w > f0).where(l_w.reciprocal(), f0)
  b_all = UOp.group(
    ml_lds[g1, wave.valid(lane.eq(0)), 0].store(mf[g1].load()),
    ml_lds[g1, wave.valid(lane.eq(0)), 1].store(l_w),
    UOp.group(*(o_lds[g1, wave, lane * epl + es * 4 + j].store((of[g1, es, j].load() * l_inv_w).cast(dtypes.half))
                for j in range(4))).end(es)).end(g1).barrier()
  ml_r, or_l = ml_lds.after(b_all), o_lds.after(b_all)
  g2 = UOp.range((G_sub + waves - 1) // waves, 9)
  gi = g2 * waves + wave
  g_ok, gi_s = gi < G_sub, gi.minimum(G_sub - 1)
  w_m, w_l = UOp.range(waves, 10), UOp.range(waves, 11)
  gm = ml_r[gi_s, w_m, 0].load().reduce(w_m, arg=(Ops.MAX, 0))
  gl = (ml_r[gi_s, w_l, 1].load() * _fast_exp2(ml_r[gi_s, w_l, 0].load() - gm)).reduce(w_l, arg=(Ops.ADD, 0))
  inv_l, h_out, eo2 = (gl > f0).where(gl.reciprocal(), f0), h_base + gi_s, UOp.range(e4, 92)
  acc_e = [(or_l[gi_s, ww := UOp.range(waves, 93 + j), lane * epl + eo2 * 4 + j].load().float() *
            (ml_r[gi_s, ww, 1].load() * _fast_exp2(ml_r[gi_s, ww, 0].load() - gm))).reduce(ww, arg=(Ops.ADD, 0)) * inv_l for j in range(4)]
  c_idx = (tok * C + c) if (split and T_pad > 1) else (c if split else tok)
  out_st = [UOp.group(*(out[0, h_out, c_idx,
                            (lane * epl + eo2 * 4 + j).valid(g_ok)].store(is_v.where(acc_e[j], f0).cast(out.dtype)) for j in range(4))).end(eo2)]
  if stats is not None:
    ok_st = g_ok & lane.eq(0)
    out_st += [stats[0, h_out, c_idx.valid(ok_st), 0].store(gm), stats[0, h_out, c_idx.valid(ok_st), 1].store(gl)]
  return UOp.group(*out_st).end(g2).end(lane, wave, c, h_gs, tok).sink(arg=KernelInfo(name="qwen4_qsa_flash_part", opts_to_apply=()))

@functools.cache
def qsa_flash_combine(H:int, D_h:int, C:int, T_pad:int=1) -> UOp:
  assert 1 <= C <= 64 and D_h % 128 == 0
  out, partial, stats = _p(0, (1, H, T_pad, D_h), dtypes.float32), _p(1, (1, H, T_pad * C, D_h), dtypes.half), _p(2, (1, H, T_pad * C, 2), dtypes.float32)
  d_split = 2 if D_h % 256 == 0 else 1
  w_c = 8 if C >= 16 else 1
  d_sub = D_h // d_split
  epl = d_sub // 32
  e4 = epl // 4
  wg = UOp.range(T_pad * H * d_split, 0, AxisType.GLOBAL)
  wc, lane = UOp.range(w_c, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tok = wg // (H * d_split) if T_pad > 1 else UOp.const(0, dtypes.weakint)
  hd = wg % (H * d_split) if T_pad > 1 else wg
  h, ds = hd // d_split, hd % d_split
  c_off = tok * C if T_pad > 1 else UOp.const(0, dtypes.weakint)
  d_base = ds * d_sub + lane * epl
  f0, fneg = UOp.const(0.0, dtypes.float32), UOp.const(-1e30, dtypes.float32)
  c0_ok, c1_ok = lane < C, (lane + 32) < C
  c0_s, c1_s = lane.minimum(C - 1), (lane + 32).minimum(C - 1)
  m0, l0 = stats[0, h, c_off + c0_s, 0].load(), c0_ok.where(stats[0, h, c_off + c0_s, 1].load(), f0)
  m1, l1 = stats[0, h, c_off + c1_s, 0].load(), c1_ok.where(stats[0, h, c_off + c1_s, 1].load(), f0)
  gm = warp_reduce(_fast_fmax((l0 > f0).where(m0, fneg), (l1 > f0).where(m1, fneg)), Ops.MAX, full_wave=True, dpp=True)
  w0, w1 = (l0 > f0).where(l0 * _fast_exp2(m0 - gm), f0), (l1 > f0).where(l1 * _fast_exp2(m1 - gm), f0)
  gl = warp_reduce(w0 + w1, Ops.ADD, full_wave=True, dpp=True)
  inv_gl = (gl > f0).where(gl.reciprocal(), f0)
  wn0, wn1 = w0 * inv_gl, w1 * inv_gl
  c_steps = (C + w_c - 1) // w_c
  acc = _reg((epl,), 0.0)
  cs, ec = UOp.range(c_steps, 3), UOp.range(e4, 2)
  ci = wc + cs * w_c
  ci_ok, ci_s = ci < C, ci.minimum(C - 1)
  w_c_v = ci_ok.where((ci_s < 32).where(_ds_bpermute(ci_s.cast(dtypes.int32) << 2, wn0, inline=False),
                                        _ds_bpermute((ci_s - 32).maximum(0).cast(dtypes.int32) << 2, wn1, inline=False)), f0)
  pv = _amd_load(partial[0, h, c_off + ci_s, d_base + ec * 4], 4)
  cd = UOp.group(*(acc[ec * 4 + j].store(acc.after(cs, ec)[ec * 4 + j].load() + pv[j].float() * w_c_v) for j in range(4))).end(ec, cs)
  ar = acc.after(cd)
  if w_c == 1:
    eo_s = UOp.range(epl, 4)
    st = out[0, h, tok, d_base + eo_s].store(ar[eo_s].load()).end(eo_s)
  else:
    lds = UOp.alloc((w_c, d_sub), dtypes.float32, addrspace=AddrSpace.LOCAL)
    eo1 = UOp.range(epl, 5)
    lr = lds.after(lds[wc, lane * epl + eo1].store(ar[eo1].load()).end(eo1).barrier())
    tid, threads = wc * 32 + lane, w_c * 32
    it, wi = UOp.range((d_sub + threads - 1) // threads, 6), UOp.range(w_c, 7)
    dd = tid + it * threads
    dd_ok, dd_s = dd < d_sub, dd.minimum(d_sub - 1)
    st = out[0, h, tok, (ds * d_sub + dd_s).valid(dd_ok)].store(lr[wi, dd_s].load().reduce(wi, arg=(Ops.ADD, 0))).end(it)
  return st.end(lane, wc, wg).sink(arg=KernelInfo(name="qwen4_qsa_flash_comb", opts_to_apply=()))

@functools.cache
def qsa_flash_wmma(H_kv:int, G:int, D_h:int, T_pad:int, N_kv:int, kpool:int, K_pools:int, N_p:int) -> UOp:
  assert 2 <= G <= 16 and D_h >= 128 and D_h % 128 == 0
  # RDNA3 2<=G<=16 WMMA QSA flash attention (prefill C=1): 4 waves (waves_n=2, waves_d=2), 32 KV tokens/round, <32KB LDS.
  H, d_blks = H_kv * G, D_h // 64
  out, q = _p(0, (1, H, T_pad, D_h), dtypes.float32), _p(1, (1, H, T_pad, D_h), dtypes.half)
  cache_kv, sel_pools = _p(2, (2, 1, H_kv, N_kv, D_h), dtypes.half), _p(3, (1, T_pad, K_pools), dtypes.int32)
  sp, vtok = _unbind(_v(4, "start_pos")).maximum(0), _vtok(T_pad, 5)
  TD_w, D_pad, D_u32_pad = d_blks * 2, D_h + 4, d_blks * 32 + 2
  f0, z32, zw = UOp.const(0.0, dtypes.float32), UOp.const(0, dtypes.uint32), UOp.const(0, dtypes.weakint)
  scale_l2 = UOp.const(LOG2E * (D_h ** -0.5), dtypes.float32)

  tok_raw, h_kv = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(H_kv, 1, AxisType.GLOBAL)
  is_v = tok_raw < vtok
  tok = is_v.where(vtok - 1 - tok_raw, tok_raw)
  wave_tot, lane = UOp.range(4, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  wn, wd, tid, lane_g, lane_c = wave_tot // 2, wave_tot % 2, wave_tot * WARP_SIZE + lane, lane // 16, lane % 16
  is_g0, h_base, td_base = lane_g.eq(0), h_kv * G, wd * TD_w
  q_u32, k_u32 = q.flatten().bitcast(dtypes.uint32), cache_kv.flatten().bitcast(dtypes.uint32)
  v_base_u32 = H_kv * N_kv * (d_blks * 32)

  q_lds = UOp.alloc((16 * D_pad,), dtypes.half, addrspace=AddrSpace.LOCAL)
  q_lds_u32 = q_lds.bitcast(dtypes.uint32).reshape(16, D_u32_pad)
  su_q, q_dstep = UOp.range(4, 10), UOp.range((d_blks + 3) // 4, 13)
  q_row = su_q * 4 + wave_tot
  q_off0 = ((h_base + q_row.minimum(G - 1)) * T_pad + tok) * (d_blks * 32)
  ql_u = q_dstep * 128 + lane * 4
  ok_qd = ql_u < (d_blks * 32)
  qv = _amd_load(q_u32[q_off0 + ql_u.minimum(d_blks * 32 - 4)], 4)
  q_st = UOp.group(*(q_lds_u32[q_row.valid(ok_qd), (ql_u + j).minimum(D_u32_pad - 1)].store(
    _cvt_pk_f16((h := qv[j].reshape((1,)).bitcast(dtypes.half))[0].float() * scale_l2, h[1].float() * scale_l2))
    for j in range(4))).end(q_dstep, su_q)

  q_pos = sp + tok
  n_comp, sp_cap = (q_pos + 1) // kpool, K_pools * kpool
  use_sp = n_comp > K_pools
  n_tot = use_sp.where(sp_cap + (q_pos + 1 - n_comp * kpool), q_pos + 1)
  n_rounds = is_v.where(((q_pos + 1).minimum(sp_cap + kpool - 1) + 31) // 32, zw)

  kv_lds = UOp.alloc((32 * D_pad,), dtypes.half, addrspace=AddrSpace.LOCAL)
  s_lds = UOp.alloc((2, 2, 8, WARP_SIZE), dtypes.float32, addrspace=AddrSpace.LOCAL)
  slot_lds, ok_lds = UOp.alloc((32,), dtypes.weakint, addrspace=AddrSpace.LOCAL), UOp.alloc((32,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  acc, m_i, l_i = _reg((TD_w, 8), 0.0), _reg((1,), -1e30), _reg((1,), 0.0)
  ms_reg, al_reg = UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG), UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG)
  S_reg_buf = UOp.alloc((8,), dtypes.float32, addrspace=AddrSpace.REG)
  P_half_buf, P_tmp_buf = UOp.alloc((4,), dtypes.uint32, addrspace=AddrSpace.REG), UOp.alloc((16,), dtypes.half, addrspace=AddrSpace.REG)

  def fill_slots(rnd_v:UOp, dep:tuple[UOp, ...]) -> UOp:
    t32 = tid.minimum(31)
    kv_ok, kv_s = _qsa_slot(sel_pools, tok, rnd_v * 32 + t32, n_tot, n_comp, sp_cap, use_sp, kpool, K_pools, N_p, N_kv)
    en = tid < 32
    return UOp.group(slot_lds.after(*dep)[t32.valid(en)].store(kv_s), ok_lds.after(*dep)[t32.valid(en)].store(kv_ok.cast(dtypes.int32)))

  pre_b = UOp.group(q_st, fill_slots(zw, ())).barrier()
  Q_lds_u32 = q_lds.after(pre_b).bitcast(dtypes.uint32).reshape(16, D_u32_pad)

  rnd = UOp.range(n_rounds, 100)
  slot_r, ok_r = slot_lds.after(pre_b, rnd), ok_lds.after(pre_b, rnd)
  k_lds_u32 = kv_lds.after(pre_b, rnd).bitcast(dtypes.uint32).reshape(32, D_u32_pad)
  su_k, k_dstep = UOp.range(8, 101), UOp.range((d_blks + 3) // 4, 103)
  kr = su_k * 4 + wave_tot
  kl_u = k_dstep * 128 + lane * 4
  ok_kd = kl_u < (d_blks * 32)
  kb = (h_kv * N_kv + slot_r[kr].load()) * (d_blks * 32) + kl_u.minimum(d_blks * 32 - 4)
  kv4 = _amd_load(k_u32[kb], 4)
  b1 = UOp.group(*(k_lds_u32[kr.valid(ok_kd), (kl_u + j).minimum(D_u32_pad - 1)].store(kv4[j]) for j in range(4))).end(k_dstep, su_k).barrier()

  K_lds_u32 = kv_lds.after(b1).bitcast(dtypes.uint32).reshape(32, D_u32_pad)
  S_reg = S_reg_buf.after(S_reg_buf.after(b1).store(S_reg_buf.const_like(0.0)))
  k_s, k_row = UOp.range(TD_w, 130), wn * 16 + lane_c
  kk8 = (td_base + k_s) * 8
  k_f = UOp.stack(*(K_lds_u32[k_row, kk8 + j].load() for j in range(8))).bitcast(dtypes.half)
  q_f = UOp.stack(*(Q_lds_u32[lane_c, kk8 + j].load() for j in range(8))).bitcast(dtypes.half)
  qk_done = S_reg.store(UOp.wmma(k_f, q_f, S_reg.after(k_s), *WMMA_ARG)).end(k_s)
  e_s = UOp.range(8, 140, AxisType.UPCAST)
  b2 = s_lds.after(b1)[wn, wd, e_s, lane].store(S_reg.after(qk_done)[e_s].load()).end(e_s).barrier()

  e_m, peer_wd = UOp.range(8, 105, AxisType.UPCAST), wd ^ UOp.const(1, dtypes.weakint)
  s_tot = S_reg.after(b2)[e_m].load() + s_lds.after(b2)[wn, peer_wd, e_m, lane].load()
  s_cur_st = S_reg[e_m].store(ok_r[wn * 16 + e_m * 2 + lane_g].load().ne(0).where(s_tot, UOp.const(-math.inf, dtypes.float32))).end(e_m)
  S_cur = S_reg.after(s_cur_st)
  row_max = warp_reduce(_tree_fmax([S_cur[ei].load() for ei in range(8)]), Ops.MAX, masks=(16,), dpp=True)
  m_prev = m_i.after(rnd, b2)[0].load()
  m_new = _fast_fmax(m_prev, row_max)
  m_new_st = m_i[0].store(m_new)
  m_new_v = m_i.after(m_new_st)[0].load()
  m_safe = _fast_fmax(m_new_v, UOp.const(-1e30, dtypes.float32))
  ms_st = UOp.group(m_new_st, ms_reg.after(b2)[0].store(m_safe), al_reg.after(b2)[0].store(_fast_exp2(m_prev - m_safe)))
  ms_v, al_v = ms_reg.after(ms_st)[0].load(), al_reg.after(ms_st)[0].load()
  acc_p, td_a, e_a = acc.after(rnd, ms_st), UOp.range(TD_w, 120), UOp.range(8, 121, AxisType.UPCAST)
  acc_res = acc[td_a, e_a].store(acc_p[td_a, e_a].load() * al_v).end(e_a, td_a)
  ps_r, j_p = _reg((1,), 0.0, ms_st), UOp.range(4, 122)
  p0, p1 = _fast_exp2(S_cur[2 * j_p].load() - ms_v), _fast_exp2(S_cur[2 * j_p + 1].load() - ms_v)
  p_done = UOp.group(P_half_buf.after(ms_st)[j_p].store(_cvt_pk_f16(p0, p1)),
                     ps_r[0].store(ps_r.after(ms_st, j_p)[0].load() + (p0 + p1))).end(j_p)
  sm_done = UOp.group(
    acc_res, p_done,
    l_i[0].store(al_v * l_i.after(rnd, ms_st)[0].load() + warp_reduce(ps_r.after(p_done)[0].load(), Ops.ADD, masks=(16,), dpp=True)))

  # Order V load + b3_v barrier strictly after s_cur_st so all ok_lds/slot_lds reads complete before fill_slots(rnd + 1).
  # Stage V loads through v_reg (LOOP) then upcast store to v_lds_u32 so add_war_barrier does not inject barriers inside Lidx102.
  v_lds_u32 = kv_lds.after(b2, s_cur_st).bitcast(dtypes.uint32)
  v_reg = UOp.alloc((d_blks, 4, 2), dtypes.uint32, addrspace=AddrSpace.REG)
  g4, c8 = lane // 8, lane % 8
  ra_i, rb_i = wn * 16 + g4 * 4 + wd, wn * 16 + g4 * 4 + 2 + wd
  sa_v, sb_v = slot_r[ra_i].load(), slot_r[rb_i].load()
  ok_a, ok_b = ok_r[ra_i].load().ne(0), ok_r[rb_i].load().ne(0)
  v_col_p, v_col_b = wn * 4 + wd * 2 + g4 // 2, g4 & 1
  k_hi = g4 >= 2
  su_v, q_v = UOp.range(d_blks, 102), UOp.range(4, 104)
  du = su_v * 32 + q_v * 8 + c8
  va_u = ok_a.where(k_u32[v_base_u32 + (h_kv * N_kv + sa_v) * (d_blks * 32) + du].load(), z32)
  vb_u = ok_b.where(k_u32[v_base_u32 + (h_kv * N_kv + sb_v) * (d_blks * 32) + du].load(), z32)
  p0_v = (va_u & UOp.const(0xffff, dtypes.uint32)) | ((vb_u & UOp.const(0xffff, dtypes.uint32)) << UOp.const(16, dtypes.uint32))
  p1_v = (va_u >> UOp.const(16, dtypes.uint32)) | (vb_u & UOp.const(0xffff0000, dtypes.uint32))
  v_ld = UOp.group(v_reg.after(b2, s_cur_st)[su_v, q_v, 0].store(k_hi.where(p1_v, p0_v)),
                   v_reg.after(b2, s_cur_st)[su_v, q_v, 1].store(k_hi.where(p0_v, p1_v))).end(q_v, su_v)
  vr, su_vs, q_vs = v_reg.after(v_ld), UOp.range(d_blks, 106, AxisType.UPCAST), UOp.range(4, 107, AxisType.UPCAST)
  col_s, d_ev = (v_col_p ^ c8) * 2 + v_col_b, (su_vs * 32 + q_vs * 8 + c8) * 2
  b3_v = UOp.group(v_lds_u32[(d_ev + k_hi.where(1, 0)) * 16 + col_s].store(vr[su_vs, q_vs, 0].load()),
                   v_lds_u32[(d_ev + k_hi.where(0, 1)) * 16 + col_s].store(vr[su_vs, q_vs, 1].load())).end(q_vs, su_vs).barrier()
  b3 = UOp.group(sm_done, b3_v)

  v_u32_r = kv_lds.after(b3_v).bitcast(dtypes.uint32)
  p_f = _r3_unpack_p(P_half_buf.after(b3), P_tmp_buf, is_g0, 155, b3)
  td_pv = UOp.range(TD_w, 150)
  d_row = (td_base + td_pv) * 16 + lane_c
  d_swz = (d_row >> 1) & 7
  v_f = UOp.stack(*(v_u32_r[d_row * 16 + ((wn * 4 + p_j) ^ d_swz) * 2 + b_j].load()
                    for p_j in range(4) for b_j in range(2))).bitcast(dtypes.half)
  pv_done = acc[td_pv].store(UOp.wmma(v_f, p_f, acc.after(b3)[td_pv], *WMMA_ARG)).end(td_pv)
  done = fill_slots(rnd + 1, (pv_done,)).barrier().end(rnd)

  acc_f, m_f, l_f = acc.after(done), m_i.after(done)[0].load(), l_i.after(done)[0].load()
  l_inv_w = (l_f > f0).where(l_f.reciprocal(), f0)
  o_lds, ml_lds = kv_lds.after(done), s_lds.after(done).reshape(2, 16, 32)
  ml_ok = wd.eq(0) & is_g0
  st_ml = UOp.group(ml_lds[wn, lane_c.valid(ml_ok), 0].store(m_f), ml_lds[wn, lane_c.valid(ml_ok), 1].store(l_f))
  td_w, e_w = UOp.range(TD_w, 290, AxisType.UPCAST), UOp.range(8, 291, AxisType.UPCAST)
  st_o = o_lds[(wn * 16 + lane_c) * D_h + (td_base + td_w) * 16 + e_w * 2 + lane_g].store(
    (acc_f[td_w, e_w].load() * l_inv_w).cast(dtypes.half)).end(e_w, td_w)
  b_epi = UOp.group(st_ml, st_o).barrier()
  o_r, ml_r = kv_lds.after(b_epi), s_lds.after(b_epi).reshape(2, 16, 32)
  g_o, d_o = UOp.range(4, 310), UOp.range(D_h // 32, 315)
  g_out, d_out = wave_tot * 4 + g_o, d_o * 32 + lane
  m0, l0, m1, l1 = ml_r[0, g_out, 0].load(), ml_r[0, g_out, 1].load(), ml_r[1, g_out, 0].load(), ml_r[1, g_out, 1].load()
  M_safe = _fast_fmax(_fast_fmax(m0, m1), UOp.const(-1e30, dtypes.float32))
  w0, w1 = _fast_exp2(m0 - M_safe) * l0, _fast_exp2(m1 - M_safe) * l1
  w_sum = w0 + w1
  inv_l = (w_sum > f0).where(w_sum.reciprocal(), f0)
  val = (w0 * o_r[g_out * D_h + d_out].load().float() + w1 * o_r[(16 + g_out) * D_h + d_out].load().float()) * inv_l
  return out[0, h_base + g_out.minimum(G - 1), tok, d_out.valid(g_out < G)].store(is_v.where(val, f0).cast(out.dtype)).end(
    d_o, g_o, lane, wave_tot, h_kv, tok_raw).sink(arg=KernelInfo(name="qwen4_qsa_flash_wmma", opts_to_apply=()))

@functools.cache
def gfx900_hc_up_mix_q8(C:int, D:int, R:int, di_w:int, raw_bytes:int, *, di_dt:DType, xn_dt:DType, T_pad:int=1, ultra:bool=True) -> UOp:
  # Vega 10 Wave64 v_pk_fma_f16 hc_up_mix_q8:
  # Ultra path (GFX900_HC_UP_ULTRA=1): 1 d-col/wave64 (all C=4 channels in parallel across 64 lanes, 4 waves/WG = 512 WGs),
  # eliminates the c=0..3 serial loop and cuts 16 ds_swizzles -> 4 + 1 ds_swizzle(0x401f) + 1 ds_bpermute_b32, 28-40 waves/CU, 0 B spills!
  assert C == 4 and R == 256 and D % 8 == 0 and di_dt == dtypes.float32 and xn_dt == dtypes.float32 and 1 <= T_pad <= 6
  out, raw = _p(0, (1, T_pad, D), dtypes.float32), _p(1, (raw_bytes,), dtypes.uint8)
  di, xn = _p(2, (1, T_pad, di_w), di_dt), _p(3, (1, T_pad, C * D), xn_dt)
  kname = "gfx900_hc_up_mix_q8" if T_pad == 1 else f"gfx900_hc_up_mix_q8_t{T_pad}"
  if ultra:
    n_waves = 4
    n_wg = D // (n_waves * 2)  # 256 WGs -> 2 d-cols/wave (halves SiLU+barrier, pinned 2x-in-flight, batched ds_bpermute!)
    bid, tid = UOp.range(n_wg, 0, AxisType.GLOBAL), UOp.range(n_waves * 64, 1, AxisType.LOCAL)
    sw_lines = []
    for m in (0x201f, 0x101f, 0x081f, 0x041f):
      decls = " ".join(f"float _sw{t} = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _up[{t}]), 0x{m:04x}));" for t in range(T_pad))
      adds = " ".join(f"_up[{t}] += _sw{t};" for t in range(T_pad))
      sw_lines.append(f"{{ {decls} {adds} }}")
    sw_c = "\n        ".join(sw_lines)
    c_sw_decls = " ".join(f"float _cs{t} = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _val[{t}]), 0x401f));" for t in range(T_pad))
    c_sw_adds = " ".join(f"_val[{t}] += _cs{t};" for t in range(T_pad))
    bp_decls = " ".join(f"float _bp{t} = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(_bp_addr, __builtin_bit_cast(int, _val[{t}])));" for t in range(T_pad))
    bp_adds = " ".join(f"_val[{t}] += _bp{t};" for t in range(T_pad))
    def _hc_step(si:int) -> str:
      return f"""{{
        float _df = (float)__builtin_bit_cast(_Float16, _ds{si}) * 128.0f;
        _h2 _ha[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _ha[_t] = __builtin_bit_cast(_h2, 0u);
        unsigned int _w0u = _wv{si}.x ^ 0x80808080u, _w1u = _wv{si}.y ^ 0x80808080u;
        _h2 _w00 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0u, 0x05010500u)), _sc, _bi);
        _h2 _w01 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0u, 0x05030502u)), _sc, _bi);
        _h2 _w10 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1u, 0x05010500u)), _sc, _bi);
        _h2 _w11 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1u, 0x05030502u)), _sc, _bi);
        _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{
          int _xb = _t * 128 + _xo4;
          _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _ds[_xb + 0]), _w00, _ha[_t]);
          _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _ds[_xb + 1]), _w01, _ha[_t]);
          _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _ds[_xb + 2]), _w10, _ha[_t]);
          _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _ds[_xb + 3]), _w11, _ha[_t]); }}
        unsigned int _w2u = _wv{si}.z ^ 0x80808080u, _w3u = _wv{si}.w ^ 0x80808080u;
        _h2 _w20 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w2u, 0x05010500u)), _sc, _bi);
        _h2 _w21 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w2u, 0x05030502u)), _sc, _bi);
        _h2 _w30 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w3u, 0x05010500u)), _sc, _bi);
        _h2 _w31 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w3u, 0x05030502u)), _sc, _bi);
        _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{
          int _xb = _t * 128 + 64 + _xo4;
          _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _ds[_xb + 0]), _w20, _ha[_t]);
          _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _ds[_xb + 1]), _w21, _ha[_t]);
          _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _ds[_xb + 2]), _w30, _ha[_t]);
          _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _ds[_xb + 3]), _w31, _ha[_t]); }}
        float _up[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _up[_t] = ((float)_ha[_t][0] + (float)_ha[_t][1]) * _df;
        {sw_c}
        float _val[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _val[_t] = 0.0f;
        if (_sub == 0) {{ _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t)
          _val[_t] = _xn[_t * {C * D} + _c * {D} + _d{si}] / (1.0f + __builtin_amdgcn_exp2f(-_up[_t] * 1.4426950408889634f)); }}
        {{ {c_sw_decls} {c_sw_adds} }}
        {{ {bp_decls} {bp_adds} }}
        if (_l == 0) {{ _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _out[_t * {D} + _d{si}] = _val[_t] * 0.25f; }} }}"""
    src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
      typedef unsigned int _u4 __attribute__((ext_vector_type(4), aligned(2)));
      const unsigned short* _raw = (const unsigned short*)(@0@); const float* _di = (const float*)(@1@);
      const float* _xn = (const float*)(@2@); float* _out = (float*)(@3@);
      int _bid = (int)(@4@), _tid = (int)(@5@);
      __attribute__((shared)) unsigned int _ds[{T_pad * 128}];
      for (int _p = _tid; _p < {T_pad * 128}; _p += {n_waves * 64}) {{
        int _t = _p >> 7, _i = _p & 127, _k = _i * 2;
        float _v0 = _di[_t * {di_w} + _k] * 0.25f, _v1 = _di[_t * {di_w} + _k + 1] * 0.25f;
        float _s0 = _v0 / (1.0f + __builtin_amdgcn_exp2f(-_v0 * 1.4426950408889634f));
        float _s1 = _v1 / (1.0f + __builtin_amdgcn_exp2f(-_v1 * 1.4426950408889634f));
        int _idx = (((_i >> 2) & 1) * 64) + ((_i >> 3) << 2) + (_i & 3);
        _ds[_t * 128 + _idx] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_s0, _s1)); }}
      __builtin_amdgcn_s_barrier();
      int _w = _tid >> 6, _l = _tid & 63; int _c = _l >> 4, _sub = _l & 15; int _g = _sub >> 1, _h = _sub & 1;
      int _d0 = _bid * {n_waves * 2} + _w * 2, _d1 = _d0 + 1;
      int _xo4 = _sub * 4, _bp_addr = (_l ^ 32) << 2;
      _h2 _sc = __builtin_bit_cast(_h2, 0x20002000u), _bi = __builtin_bit_cast(_h2, 0xc880c880u);
      const unsigned short* _rp0 = _raw + ((long long)(_c * {D} + _d0) * 8 + _g) * 17;
      const unsigned short* _rp1 = _rp0 + 8 * 17;
      unsigned short _ds0 = _rp0[0], _ds1 = _rp1[0];
      _u4 _wv0 = *(const _u4*)(_rp0 + 1 + _h * 8);
      _u4 _wv1 = *(const _u4*)(_rp1 + 1 + _h * 8);
      __asm__ volatile("" : "+v"(_ds0), "+v"(_ds1), "+v"(_wv0.x), "+v"(_wv1.x));
      {_hc_step(0)}
      {_hc_step(1)}
      0; }})"""
    tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
    return tok_r[0].store(_g9_nat(src, raw[0], di[0, 0, 0], xn[0, 0, 0], out[0, 0, 0], bid, tid)).end(tid, bid).sink(arg=_nat_ki(kname, (0,)))
  n_waves = 2
  bid, tid = UOp.range(D // (n_waves * 4), 0, AxisType.GLOBAL), UOp.range(n_waves * 64, 1, AxisType.LOCAL)
  if T_pad == 1:
    src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
      typedef unsigned int _u4 __attribute__((ext_vector_type(4), aligned(2)));
      const unsigned short* _raw = (const unsigned short*)(@0@); const float* _di = (const float*)(@1@);
      const float* _xn = (const float*)(@2@); float* _out = (float*)(@3@);
      int _bid = (int)(@4@), _tid = (int)(@5@);
      __attribute__((shared)) unsigned int _ds[128];
      for (int _k = _tid * 2; _k < 256; _k += {n_waves * 64 * 2}) {{
        float _v0 = _di[_k] * 0.25f, _v1 = _di[_k + 1] * 0.25f;
        float _s0 = _v0 / (1.0f + __builtin_amdgcn_exp2f(-_v0 * 1.4426950408889634f));
        float _s1 = _v1 / (1.0f + __builtin_amdgcn_exp2f(-_v1 * 1.4426950408889634f));
        _ds[_k >> 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_s0, _s1)); }}
      __builtin_amdgcn_s_barrier();
      int _w = _tid >> 6, _l = _tid & 63; int _dq = _l >> 4, _sub = _l & 15; int _g = _sub >> 1, _h = _sub & 1;
      int _d = _bid * {n_waves * 4} + _w * 4 + _dq;
      _h2 _sc = __builtin_bit_cast(_h2, 0x20002000u), _bi = __builtin_bit_cast(_h2, 0xc880c880u);
      float _hv = 0.0f; int _xo = _sub * 8;
      _h2 _xh[8]; _Pragma("unroll") for (int _j = 0; _j < 8; ++_j) _xh[_j] = __builtin_bit_cast(_h2, _ds[_xo + _j]);
      _Pragma("unroll") for (int _c = 0; _c < {C}; ++_c) {{
        const unsigned short* _rp = _raw + ((long long)(_c * {D} + _d) * 8 + _g) * 17;
        float _df = (float)__builtin_bit_cast(_Float16, _rp[0]) * 128.0f;
        _u4 _wv = *(const _u4*)(_rp + 1 + _h * 8);
        _h2 _ha = __builtin_bit_cast(_h2, 0u);
        unsigned int _ws[4] = {{ _wv.x ^ 0x80808080u, _wv.y ^ 0x80808080u, _wv.z ^ 0x80808080u, _wv.w ^ 0x80808080u }};
        _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
          unsigned int _wm = _ws[_j];
          _ha = __builtin_elementwise_fma(_xh[_j * 2], __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _wm, 0x05010500u)), _sc, _bi), _ha);
          _ha = __builtin_elementwise_fma(_xh[_j * 2 + 1], __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _wm, 0x05030502u)), _sc, _bi), _ha); }}
        float _up = ((float)_ha[0] + (float)_ha[1]) * _df;
        _up += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _up), 0x201f));
        _up += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _up), 0x101f));
        _up += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _up), 0x081f));
        _up += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _up), 0x041f));
        if (_sub == 0) _hv += _xn[_c * {D} + _d] / (1.0f + __builtin_amdgcn_exp2f(-_up * 1.4426950408889634f)); }}
      if (_sub == 0) _out[_d] = _hv * 0.25f; 0; }})"""
  else:
    # Stage-interleaved 16-lane reduction across T_pad tokens: cuts 48 serialized ds_swizzle waits -> 16!
    # Plus bank-conflict-free 4-dword split LDS layout (lo4 in [0..63], hi4 in [64..127])!
    sw_lines = []
    for m in (0x201f, 0x101f, 0x081f, 0x041f):
      decls = " ".join(f"float _sw{t} = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _up[{t}]), 0x{m:04x}));" for t in range(T_pad))
      adds = " ".join(f"_up[{t}] += _sw{t};" for t in range(T_pad))
      sw_lines.append(f"{{ {decls} {adds} }}")
    sw_c = "\n        ".join(sw_lines)
    src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
      typedef unsigned int _u4 __attribute__((ext_vector_type(4), aligned(2)));
      const unsigned short* _raw = (const unsigned short*)(@0@); const float* _di = (const float*)(@1@);
      const float* _xn = (const float*)(@2@); float* _out = (float*)(@3@);
      int _bid = (int)(@4@), _tid = (int)(@5@);
      __attribute__((shared)) unsigned int _ds[{T_pad * 128}];
      for (int _t = 0; _t < {T_pad}; ++_t) {{
        const float* _dit = _di + _t * {di_w}; unsigned int* _dst = _ds + _t * 128;
        for (int _k = _tid * 2; _k < 256; _k += {n_waves * 64 * 2}) {{
          float _v0 = _dit[_k] * 0.25f, _v1 = _dit[_k + 1] * 0.25f;
          float _s0 = _v0 / (1.0f + __builtin_amdgcn_exp2f(-_v0 * 1.4426950408889634f));
          float _s1 = _v1 / (1.0f + __builtin_amdgcn_exp2f(-_v1 * 1.4426950408889634f));
          int _idx = (((_k >> 3) & 1) * 64) + ((_k >> 4) << 2) + ((_k >> 1) & 3);
          _dst[_idx] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_s0, _s1)); }} }}
      __builtin_amdgcn_s_barrier();
      int _w = _tid >> 6, _l = _tid & 63; int _dq = _l >> 4, _sub = _l & 15; int _g = _sub >> 1, _h = _sub & 1;
      int _d = _bid * {n_waves * 4} + _w * 4 + _dq;
      _h2 _sc = __builtin_bit_cast(_h2, 0x20002000u), _bi = __builtin_bit_cast(_h2, 0xc880c880u);
      float _hv[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _hv[_t] = 0.0f;
      int _xo4 = _sub * 4;
      _Pragma("unroll") for (int _c = 0; _c < {C}; ++_c) {{
        const unsigned short* _rp = _raw + ((long long)(_c * {D} + _d) * 8 + _g) * 17;
        float _df = (float)__builtin_bit_cast(_Float16, _rp[0]) * 128.0f;
        _u4 _wv = *(const _u4*)(_rp + 1 + _h * 8);
        _h2 _ha[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _ha[_t] = __builtin_bit_cast(_h2, 0u);
        unsigned int _w0u = _wv.x ^ 0x80808080u, _w1u = _wv.y ^ 0x80808080u;
        _h2 _w00 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0u, 0x05010500u)), _sc, _bi);
        _h2 _w01 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0u, 0x05030502u)), _sc, _bi);
        _h2 _w10 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1u, 0x05010500u)), _sc, _bi);
        _h2 _w11 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1u, 0x05030502u)), _sc, _bi);
        _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{
          int _xb = _t * 128 + _xo4;
          _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _ds[_xb + 0]), _w00, _ha[_t]);
          _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _ds[_xb + 1]), _w01, _ha[_t]);
          _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _ds[_xb + 2]), _w10, _ha[_t]);
          _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _ds[_xb + 3]), _w11, _ha[_t]); }}
        unsigned int _w2u = _wv.z ^ 0x80808080u, _w3u = _wv.w ^ 0x80808080u;
        _h2 _w20 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w2u, 0x05010500u)), _sc, _bi);
        _h2 _w21 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w2u, 0x05030502u)), _sc, _bi);
        _h2 _w30 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w3u, 0x05010500u)), _sc, _bi);
        _h2 _w31 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w3u, 0x05030502u)), _sc, _bi);
        _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{
          int _xb = _t * 128 + 64 + _xo4;
          _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _ds[_xb + 0]), _w20, _ha[_t]);
          _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _ds[_xb + 1]), _w21, _ha[_t]);
          _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _ds[_xb + 2]), _w30, _ha[_t]);
          _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _ds[_xb + 3]), _w31, _ha[_t]); }}
        float _up[{T_pad}];
        _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _up[_t] = ((float)_ha[_t][0] + (float)_ha[_t][1]) * _df;
        {sw_c}
        if (_sub == 0) {{ _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t)
          _hv[_t] += _xn[_t * {C * D} + _c * {D} + _d] / (1.0f + __builtin_amdgcn_exp2f(-_up[_t] * 1.4426950408889634f)); }} }}
      if (_sub == 0) {{ _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _out[_t * {D} + _d] = _hv[_t] * 0.25f; }} 0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  return tok_r[0].store(_g9_nat(src, raw[0], di[0, 0, 0], xn[0, 0, 0], out[0, 0, 0], bid, tid)).end(tid, bid).sink(
    arg=_nat_ki(kname, (0,)))

@functools.cache
def gfx900_hc_up_mix_q8_prefill(C:int, D:int, R:int, T_pad:int, raw_bytes:int, *, out_dt:DType=dtypes.half) -> UOp:
  # Vega 10 Prefill Fused HC Up-Projection (Q8_0) + Sigmoid Gate + Residual Mix:
  # Replaces gfx900_gemm_v4_q8 (M x 8192 x 256, 16.8 MiB FP32 write) + qwen4_hc_up_mix (16.8 MiB FP32 read) with ONE kernel!
  # - Paired 2-ih BM=64, BN=64, BK=32, 256 threads (4xWave64), 24 KiB XOR-swizzled double-buffered LDS (0 bank conflicts, 2 WGs/CU).
  # - Shares ds (FP16) loads/LDS across pairs of ih (halves ds traffic & barriers), 5-op Q8_0 dequant (-1152*d), direct FP16 half2 acc
  #   for R<=256 (128 elems per half2 lane, <=110 VGPRs = 2 WGs/CU, 0 spills, 0 flat ops).
  assert C == 4 and R >= 32 and R <= 256 and R % 32 == 0 and D % 64 == 0 and T_pad >= 16 and T_pad % 16 == 0 and out_dt in (dtypes.half, dtypes.float32)
  out = _p(0, (1, T_pad, D), out_dt)
  raw = _p(1, (raw_bytes,), dtypes.uint8)
  ds = _p(2, (1, T_pad, R), dtypes.half)
  xn = _p(3, (1, T_pad, C * D), dtypes.half)
  vt_v = _vtok(T_pad, 4)
  n_mt, n_nt, n_kb = (T_pad + 63) // 64, D // 64, R // 32
  bid, tid = UOp.range(n_mt * n_nt, 0, AxisType.GLOBAL), UOp.range(256, 1, AxisType.LOCAL)
  if out_dt == dtypes.half:
    o_t = "unsigned int*"
    st_valid = f"""*(_u2a*)(_out + (long long)_om * {D // 2} + (_on0 >> 1)) = (_u2){{
              __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_mix[_r*4+0] * 0.25f, _mix[_r*4+1] * 0.25f)),
              __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_mix[_r*4+2] * 0.25f, _mix[_r*4+3] * 0.25f)) }};"""
    st_zero = f"*(_u2a*)(_out + (long long)_om * {D // 2} + (_on0 >> 1)) = (_u2){{0u, 0u}};"
  else:
    o_t = "float*"
    st_valid = f"*(_f4*)(_out + (long long)_om * {D} + _on0) = (_f4){{_mix[_r*4+0] * 0.25f, _mix[_r*4+1] * 0.25f, _mix[_r*4+2] * 0.25f, _mix[_r*4+3] * 0.25f}};"
    st_zero = f"*(_f4*)(_out + (long long)_om * {D} + _on0) = (_f4){{0.0f, 0.0f, 0.0f, 0.0f}};"
  src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
    typedef unsigned int _u4 __attribute__((ext_vector_type(4)));
    typedef unsigned int _u2 __attribute__((ext_vector_type(2)));
    typedef unsigned int _u2w __attribute__((ext_vector_type(2), aligned(2)));
    typedef unsigned int _u2a __attribute__((ext_vector_type(2), aligned(8)));
    typedef unsigned int _u4a __attribute__((ext_vector_type(4), aligned(16)));
    typedef float _f4 __attribute__((ext_vector_type(4)));
    typedef union {{ unsigned int u[64]; _u4 v[16]; }} _lrow64;
    const unsigned short* __restrict__ _raw = (const unsigned short*)(@0@);
    const unsigned int* __restrict__ _ds = (const unsigned int*)(@1@);
    const unsigned int* __restrict__ _xn = (const unsigned int*)(@2@);
    {o_t} __restrict__ _out = ({o_t})(@3@);
    int _bid = __builtin_amdgcn_readfirstlane((int)(@4@)), _tid = (int)(@5@), _vtok = __builtin_amdgcn_readfirstlane((int)(@6@));
    if (_vtok > {T_pad}) _vtok = {T_pad}; if (_vtok < 1) _vtok = 1;
    int _mt = _bid % {n_mt}, _nt = _bid / {n_mt};
    __attribute__((shared)) _lrow64 _al[2][16];
    __attribute__((shared)) _lrow64 _bl0[2][16];
    __attribute__((shared)) _lrow64 _bl1[2][16];
    if (_mt * 64 >= _vtok) {{
      int _tv = _tid; asm volatile("" : "+v"(_tv));
      int _w = _tv >> 6, _l = _tv & 63;
      int _m0 = (_w >> 1) * 32 + (_l & 7) * 4, _on0 = _nt * 64 + (_w & 1) * 32 + (_l >> 3) * 4;
      _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) {{
        int _om = _mt * 64 + _m0 + _r;
        if (_om < {T_pad}) {{ {st_zero} }}
      }}
    }} else {{
      float _mix[16];
      _Pragma("unroll") for (int _i = 0; _i < 16; ++_i) _mix[_i] = 0.0f;
      _Pragma("unroll 1") for (int _ihp = 0; _ihp < 4; _ihp += 2) {{
        int _tv = _tid; asm volatile("" : "+v"(_tv));
        int _w = _tv >> 6, _l = _tv & 63;
        int _m0 = (_w >> 1) * 32 + (_l & 7) * 4, _n0 = (_w & 1) * 32 + (_l >> 3) * 4;
        int _m0v = _m0 >> 2, _n0v = _n0 >> 2;
        int _row = _tv >> 2, _grp = _tv & 3, _swiz = _row ^ (_grp << 2), _p0 = _grp << 2;
        int _gm = _mt * 64 + _row; if (_gm >= {T_pad}) _gm = {T_pad - 1};
        int _gn = _nt * 64 + _row;
        const unsigned int* _xbase = _ds + (long long)_gm * {R // 2} + _grp * 4;
        const unsigned short* _rbase0 = _raw + (long long)(_ihp * {D} + _gn) * {n_kb * 17};
        const unsigned short* _rbase1 = _rbase0 + (long long){D * n_kb * 17};
        int _kc = __builtin_amdgcn_readfirstlane((_nt * 3 + _mt * 5) % {n_kb});
        _h2 _m1152 = __builtin_bit_cast(_h2, 0xe480e480u);
        _h2 _ha0[16], _ha1[16];
        _Pragma("unroll") for (int _i = 0; _i < 16; ++_i) {{
          _ha0[_i] = __builtin_bit_cast(_h2, 0u); _ha1[_i] = __builtin_bit_cast(_h2, 0u);
        }}
        _u4 _xv = *(const _u4a*)(_xbase + _kc * 16);
        const unsigned short* _rp0_i = _rbase0 + _kc * 17;
        const unsigned short* _rp1_i = _rbase1 + _kc * 17;
        _u2w _wv0 = *(const _u2w*)(_rp0_i + 1 + _grp * 4); unsigned short _dh0 = _rp0_i[0];
        _u2w _wv1 = *(const _u2w*)(_rp1_i + 1 + _grp * 4); unsigned short _dh1 = _rp1_i[0];
        _al[0][_p0 + 0].u[_swiz] = _xv.x; _al[0][_p0 + 1].u[_swiz] = _xv.y;
        _al[0][_p0 + 2].u[_swiz] = _xv.z; _al[0][_p0 + 3].u[_swiz] = _xv.w;
        {{ unsigned int _d16 = (unsigned int)_dh0;
          _h2 _dh2 = __builtin_bit_cast(_h2, _d16 | (_d16 << 16));
          unsigned int _w0 = _wv0.x ^ 0x80808080u, _w1 = _wv0.y ^ 0x80808080u;
          _bl0[0][_p0 + 0].u[_swiz] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0, 0x05010500u)) + _m1152) * _dh2);
          _bl0[0][_p0 + 1].u[_swiz] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0, 0x05030502u)) + _m1152) * _dh2);
          _bl0[0][_p0 + 2].u[_swiz] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1, 0x05010500u)) + _m1152) * _dh2);
          _bl0[0][_p0 + 3].u[_swiz] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1, 0x05030502u)) + _m1152) * _dh2); }}
        {{ unsigned int _d16 = (unsigned int)_dh1;
          _h2 _dh2 = __builtin_bit_cast(_h2, _d16 | (_d16 << 16));
          unsigned int _w0 = _wv1.x ^ 0x80808080u, _w1 = _wv1.y ^ 0x80808080u;
          _bl1[0][_p0 + 0].u[_swiz] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0, 0x05010500u)) + _m1152) * _dh2);
          _bl1[0][_p0 + 1].u[_swiz] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0, 0x05030502u)) + _m1152) * _dh2);
          _bl1[0][_p0 + 2].u[_swiz] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1, 0x05010500u)) + _m1152) * _dh2);
          _bl1[0][_p0 + 3].u[_swiz] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1, 0x05030502u)) + _m1152) * _dh2); }}
        __builtin_amdgcn_s_barrier();
        int _buf = 0;
        _Pragma("unroll 1") for (int _k = 0; _k < {n_kb}; ++_k) {{
          if (++_kc == {n_kb}) _kc = 0;
          _u4 _nx = *(const _u4a*)(_xbase + _kc * 16);
          const unsigned short* _rp0 = _rbase0 + _kc * 17;
          const unsigned short* _rp1 = _rbase1 + _kc * 17;
          _u2w _nw0 = *(const _u2w*)(_rp0 + 1 + _grp * 4); unsigned short _nd0 = _rp0[0];
          _u2w _nw1 = *(const _u2w*)(_rp1 + 1 + _grp * 4); unsigned short _nd1 = _rp1[0];
          _Pragma("unroll 4") for (int _kk = 0; _kk < 16; ++_kk) {{
            int _s0 = _kk >> 2;
            _u4 _av  = _al[_buf][_kk].v[_m0v ^ _s0];
            _u4 _bv0 = _bl0[_buf][_kk].v[_n0v ^ _s0];
            _u4 _bv1 = _bl1[_buf][_kk].v[_n0v ^ _s0];
            unsigned int _ax = _av.x, _ay = _av.y, _az = _av.z, _aw = _av.w;
            unsigned int _b0x = _bv0.x, _b0y = _bv0.y, _b0z = _bv0.z, _b0w = _bv0.w;
            unsigned int _b1x = _bv1.x, _b1y = _bv1.y, _b1z = _bv1.z, _b1w = _bv1.w;
            _h2 _a0 = __builtin_bit_cast(_h2, _ax), _a1 = __builtin_bit_cast(_h2, _ay);
            _h2 _a2 = __builtin_bit_cast(_h2, _az), _a3 = __builtin_bit_cast(_h2, _aw);
            _h2 _b0 = __builtin_bit_cast(_h2, _b0x), _b1 = __builtin_bit_cast(_h2, _b0y);
            _h2 _b2 = __builtin_bit_cast(_h2, _b0z), _b3 = __builtin_bit_cast(_h2, _b0w);
            _h2 _b4 = __builtin_bit_cast(_h2, _b1x), _b5 = __builtin_bit_cast(_h2, _b1y);
            _h2 _b6 = __builtin_bit_cast(_h2, _b1z), _b7 = __builtin_bit_cast(_h2, _b1w);
            _ha0[0]  = __builtin_elementwise_fma(_a0, _b0, _ha0[0]);  _ha0[1]  = __builtin_elementwise_fma(_a0, _b1, _ha0[1]);
            _ha0[2]  = __builtin_elementwise_fma(_a0, _b2, _ha0[2]);  _ha0[3]  = __builtin_elementwise_fma(_a0, _b3, _ha0[3]);
            _ha0[4]  = __builtin_elementwise_fma(_a1, _b0, _ha0[4]);  _ha0[5]  = __builtin_elementwise_fma(_a1, _b1, _ha0[5]);
            _ha0[6]  = __builtin_elementwise_fma(_a1, _b2, _ha0[6]);  _ha0[7]  = __builtin_elementwise_fma(_a1, _b3, _ha0[7]);
            _ha0[8]  = __builtin_elementwise_fma(_a2, _b0, _ha0[8]);  _ha0[9]  = __builtin_elementwise_fma(_a2, _b1, _ha0[9]);
            _ha0[10] = __builtin_elementwise_fma(_a2, _b2, _ha0[10]); _ha0[11] = __builtin_elementwise_fma(_a2, _b3, _ha0[11]);
            _ha0[12] = __builtin_elementwise_fma(_a3, _b0, _ha0[12]); _ha0[13] = __builtin_elementwise_fma(_a3, _b1, _ha0[13]);
            _ha0[14] = __builtin_elementwise_fma(_a3, _b2, _ha0[14]); _ha0[15] = __builtin_elementwise_fma(_a3, _b3, _ha0[15]);
            _ha1[0]  = __builtin_elementwise_fma(_a0, _b4, _ha1[0]);  _ha1[1]  = __builtin_elementwise_fma(_a0, _b5, _ha1[1]);
            _ha1[2]  = __builtin_elementwise_fma(_a0, _b6, _ha1[2]);  _ha1[3]  = __builtin_elementwise_fma(_a0, _b7, _ha1[3]);
            _ha1[4]  = __builtin_elementwise_fma(_a1, _b4, _ha1[4]);  _ha1[5]  = __builtin_elementwise_fma(_a1, _b5, _ha1[5]);
            _ha1[6]  = __builtin_elementwise_fma(_a1, _b6, _ha1[6]);  _ha1[7]  = __builtin_elementwise_fma(_a1, _b7, _ha1[7]);
            _ha1[8]  = __builtin_elementwise_fma(_a2, _b4, _ha1[8]);  _ha1[9]  = __builtin_elementwise_fma(_a2, _b5, _ha1[9]);
            _ha1[10] = __builtin_elementwise_fma(_a2, _b6, _ha1[10]); _ha1[11] = __builtin_elementwise_fma(_a2, _b7, _ha1[11]);
            _ha1[12] = __builtin_elementwise_fma(_a3, _b4, _ha1[12]); _ha1[13] = __builtin_elementwise_fma(_a3, _b5, _ha1[13]);
            _ha1[14] = __builtin_elementwise_fma(_a3, _b6, _ha1[14]); _ha1[15] = __builtin_elementwise_fma(_a3, _b7, _ha1[15]);
            __builtin_amdgcn_sched_barrier(0);
          }}
          int _nb = _buf ^ 1;
          _al[_nb][_p0 + 0].u[_swiz] = _nx.x; _al[_nb][_p0 + 1].u[_swiz] = _nx.y;
          _al[_nb][_p0 + 2].u[_swiz] = _nx.z; _al[_nb][_p0 + 3].u[_swiz] = _nx.w;
          {{ unsigned int _nd16 = (unsigned int)_nd0;
            _h2 _nd2 = __builtin_bit_cast(_h2, _nd16 | (_nd16 << 16));
            unsigned int _u0 = _nw0.x ^ 0x80808080u, _u1 = _nw0.y ^ 0x80808080u;
            _bl0[_nb][_p0 + 0].u[_swiz] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _u0, 0x05010500u)) + _m1152) * _nd2);
            _bl0[_nb][_p0 + 1].u[_swiz] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _u0, 0x05030502u)) + _m1152) * _nd2);
            _bl0[_nb][_p0 + 2].u[_swiz] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _u1, 0x05010500u)) + _m1152) * _nd2);
            _bl0[_nb][_p0 + 3].u[_swiz] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _u1, 0x05030502u)) + _m1152) * _nd2); }}
          {{ unsigned int _nd16 = (unsigned int)_nd1;
            _h2 _nd2 = __builtin_bit_cast(_h2, _nd16 | (_nd16 << 16));
            unsigned int _u0 = _nw1.x ^ 0x80808080u, _u1 = _nw1.y ^ 0x80808080u;
            _bl1[_nb][_p0 + 0].u[_swiz] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _u0, 0x05010500u)) + _m1152) * _nd2);
            _bl1[_nb][_p0 + 1].u[_swiz] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _u0, 0x05030502u)) + _m1152) * _nd2);
            _bl1[_nb][_p0 + 2].u[_swiz] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _u1, 0x05010500u)) + _m1152) * _nd2);
            _bl1[_nb][_p0 + 3].u[_swiz] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _u1, 0x05030502u)) + _m1152) * _nd2); }}
          _buf = _nb;
          __builtin_amdgcn_s_barrier();
        }}
        int _on0 = _nt * 64 + _n0;
        _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) {{
          int _om = _mt * 64 + _m0 + _r;
          if (_om < _vtok) {{
            long long _xb = (long long)_om * {C * D // 2} + (long long)_ihp * {D // 2} + (_on0 >> 1);
            _u2 _x0 = *(const _u2a*)(_xn + _xb);
            _u2 _x1 = *(const _u2a*)(_xn + _xb + {D // 2});
            unsigned int _x0x = _x0.x, _x0y = _x0.y, _x1x = _x1.x, _x1y = _x1.y;
            _h2 _xh0a = __builtin_bit_cast(_h2, _x0x), _xh0b = __builtin_bit_cast(_h2, _x0y);
            _h2 _xh1a = __builtin_bit_cast(_h2, _x1x), _xh1b = __builtin_bit_cast(_h2, _x1y);
            float _u00 = (float)_ha0[_r*4+0][0] + (float)_ha0[_r*4+0][1];
            float _u01 = (float)_ha0[_r*4+1][0] + (float)_ha0[_r*4+1][1];
            float _u02 = (float)_ha0[_r*4+2][0] + (float)_ha0[_r*4+2][1];
            float _u03 = (float)_ha0[_r*4+3][0] + (float)_ha0[_r*4+3][1];
            float _u10 = (float)_ha1[_r*4+0][0] + (float)_ha1[_r*4+0][1];
            float _u11 = (float)_ha1[_r*4+1][0] + (float)_ha1[_r*4+1][1];
            float _u12 = (float)_ha1[_r*4+2][0] + (float)_ha1[_r*4+2][1];
            float _u13 = (float)_ha1[_r*4+3][0] + (float)_ha1[_r*4+3][1];
            _mix[_r*4+0] += (float)_xh0a[0] * __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-_u00 * 1.4426950408889634f))
                          + (float)_xh1a[0] * __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-_u10 * 1.4426950408889634f));
            _mix[_r*4+1] += (float)_xh0a[1] * __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-_u01 * 1.4426950408889634f))
                          + (float)_xh1a[1] * __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-_u11 * 1.4426950408889634f));
            _mix[_r*4+2] += (float)_xh0b[0] * __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-_u02 * 1.4426950408889634f))
                          + (float)_xh1b[0] * __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-_u12 * 1.4426950408889634f));
            _mix[_r*4+3] += (float)_xh0b[1] * __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-_u03 * 1.4426950408889634f))
                          + (float)_xh1b[1] * __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-_u13 * 1.4426950408889634f));
          }}
        }}
        if (_ihp == 0) __builtin_amdgcn_s_barrier();
      }}
      int _tv2 = _tid; asm volatile("" : "+v"(_tv2));
      int _w = _tv2 >> 6, _l = _tv2 & 63;
      int _m0 = (_w >> 1) * 32 + (_l & 7) * 4, _on0 = _nt * 64 + (_w & 1) * 32 + (_l >> 3) * 4;
      _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) {{
        int _om = _mt * 64 + _m0 + _r;
        if (_om < _vtok) {{ {st_valid} }}
        else if (_om < {T_pad}) {{ {st_zero} }}
      }}
    }}
    0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  return tok_r[0].store(_g9_nat(src, raw[0], ds[0, 0, 0], xn[0, 0, 0], out[0, 0, 0], bid, tid, vt_v, UOp.const(0.0, dtypes.half))).end(tid, bid).sink(
    arg=_nat_ki("gfx900_hc_up_mix_q8_prefill", (0,)))

@functools.cache
def gfx900_qsa_flash_prefill(H_kv:int, G:int, D_h:int, T_pad:int, N_kv:int, kpool:int, K_pools:int, N_p:int,
                             skip_sparse:bool=False) -> UOp:
  # Vega 10 Wave64 FlashAttention prefill:
  # - Dense causal (n_comp <= K_pools, i.e. pos <= 2051): BM=64, BN=64 v_pk_fma_f16 tiled FA (3.6x faster!)
  # - Sparse QSA (n_comp > K_pools, long context >2048): 64-lane Wave64 sparse QSA over sel_pools!
  assert D_h == 256 and T_pad % 64 == 0
  H = H_kv * G
  out = _p(0, (1, H, T_pad, D_h), dtypes.float32)
  q = _p(1, (1, H, T_pad, D_h), dtypes.uint16)
  cache_kv = _p(2, (2, 1, H_kv, N_kv, D_h), dtypes.uint16)
  sel_pools = _p(3, (1, T_pad, K_pools), dtypes.int32)
  sp_v, vt_v = _v(4, "start_pos"), _v(5, "valid_tokens")
  n_tb = T_pad // 64
  bid, tid = UOp.range(n_tb * H, 0, AxisType.GLOBAL), UOp.range(256, 1, AxisType.LOCAL)
  scale_l2 = math.log2(math.e) * (D_h ** -0.5)
  kv_u32 = D_h // 2
  sp_cap = K_pools * kpool
  sparse_else = "" if skip_sparse else f""" else {{
      // Sparse QSA fallback for long context (>2051): 4 Wave64s handle 16 tokens each, 64 lanes = 2 half2 (4 elems)/lane!
      int _w = _tid >> 6, _l = _tid & 63;
      for (int _ti = 0; _ti < 16; ++_ti) {{
        int _tok = _tok_base + _w * 16 + _ti;
        if (_tok >= _vtok) continue;
        int _qpos = _sp + _tok;
        int _n_comp = (_qpos + 1) / {kpool};
        int _use_sp = _n_comp > {K_pools};
        int _n_tot = _use_sp ? ({sp_cap} + (_qpos + 1 - _n_comp * {kpool})) : (_qpos + 1);
        _u2 _qv = *(const _u2*)(_q + ((long long)_h * {T_pad} + _tok) * {kv_u32} + _l * 2);
        unsigned int _qx = _qv.x, _qy = _qv.y;
        _h2 _q0 = __builtin_bit_cast(_h2, _qx), _q1 = __builtin_bit_cast(_h2, _qy);
        float _m = -1e30f, _ls = 0.0f, _o0 = 0.0f, _o1 = 0.0f, _o2 = 0.0f, _o3 = 0.0f;
        const int* _sp_row = _sel + (long long)_tok * {K_pools};
        for (int _j = 0; _j < _n_tot; ++_j) {{
          int _slot = _j;
          if (_use_sp) {{
            if (_j < {sp_cap}) {{
              int _pi = _sp_row[_j / {kpool}];
              if (_pi < 0 || _pi >= {N_p}) continue;
              _slot = _pi * {kpool} + (_j % {kpool}); }}
            else {{ _slot = _n_comp * {kpool} + (_j - {sp_cap}); }} }}
          if (_slot < 0 || _slot >= {N_kv}) continue;
          _u2 _kv2 = *(const _u2*)(_kbase + (long long)_slot * {kv_u32} + _l * 2);
          _u2 _vv2 = *(const _u2*)(_vbase + (long long)_slot * {kv_u32} + _l * 2);
          unsigned int _kx = _kv2.x, _ky = _kv2.y, _vx = _vv2.x, _vy = _vv2.y;
          _h2 _da = __builtin_elementwise_fma(_q0, __builtin_bit_cast(_h2, _kx), __builtin_bit_cast(_h2, 0u));
          _da = __builtin_elementwise_fma(_q1, __builtin_bit_cast(_h2, _ky), _da);
          float _dot = (float)_da[0] + (float)_da[1];
          _dot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _dot), 0x401f));
          _dot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _dot), 0x201f));
          _dot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _dot), 0x101f));
          _dot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _dot), 0x081f));
          _dot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _dot), 0x041f));
          {{ int _hi; __asm__ volatile("ds_bpermute_b32 %0, %1, %2\\n\\ts_waitcnt lgkmcnt(0)" : "=v"(_hi) : "v"((_l ^ 32) << 2), "v"(__builtin_bit_cast(int, _dot))); _dot += __builtin_bit_cast(float, _hi); }}
          float _sv = _dot * {scale_l2!r}f;
          float _mn = _sv > _m ? _sv : _m;
          float _al = (_m > -1e29f) ? __builtin_amdgcn_exp2f(_m - _mn) : 0.0f;
          float _pv = __builtin_amdgcn_exp2f(_sv - _mn);
          _ls = _ls * _al + _pv; _m = _mn;
          _h2 _v0 = __builtin_bit_cast(_h2, _vx), _v1 = __builtin_bit_cast(_h2, _vy);
          _o0 = _o0 * _al + _pv * (float)_v0[0]; _o1 = _o1 * _al + _pv * (float)_v0[1];
          _o2 = _o2 * _al + _pv * (float)_v1[0]; _o3 = _o3 * _al + _pv * (float)_v1[1]; }}
        float _inv = _ls > 0.0f ? (1.0f / _ls) : 0.0f;
        float* _op = _out + ((long long)_h * {T_pad} + _tok) * {D_h} + _l * 4;
        _op[0] = _o0 * _inv; _op[1] = _o1 * _inv; _op[2] = _o2 * _inv; _op[3] = _o3 * _inv; }}
    }}"""
  src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
    typedef unsigned int _u4 __attribute__((ext_vector_type(4)));
    typedef unsigned int _u2 __attribute__((ext_vector_type(2)));
    const unsigned int* _q = (const unsigned int*)(@0@);
    const unsigned int* _kv = (const unsigned int*)(@1@);
    const int* _sel = (const int*)(@2@);
    float* _out = (float*)(@3@);
    int _bid = (int)(@4@), _tid = (int)(@5@), _sp = (int)(@6@), _vtok = (int)(@7@);
    if (_sp < 0) _sp = 0;
    if (_vtok > {T_pad}) _vtok = {T_pad};
    int _tb = _bid % {n_tb}, _h = _bid / {n_tb};
    int _h_kv = _h / {G};
    int _tok_base = _tb * 64;
    int _max_tok = _tok_base + 63 < _vtok ? _tok_base + 63 : _vtok - 1;
    int _max_comp = (_tok_base < _vtok) ? ((_sp + _max_tok + 1) / {kpool}) : 0;
    const unsigned int* _kbase = _kv + (long long)_h_kv * {N_kv} * {kv_u32};
    const unsigned int* _vbase = _kv + ((long long){H_kv} + _h_kv) * {N_kv} * {kv_u32};
    if (_max_comp <= {K_pools}) {{
      int _ty = _tid >> 4, _tx = _tid & 15;
      int _max_kv = _tok_base < _vtok ? (_sp + _max_tok + 1) : 0;
      if (_max_kv > {N_kv}) _max_kv = {N_kv};
      __attribute__((shared)) unsigned int _lds[4400];
      unsigned int* _ql = _lds; unsigned int* _kl = _lds + 1152;
      unsigned int* _pl = _lds; unsigned int* _vl = _lds + 2176;
      float _m[4] = {{-1e30f,-1e30f,-1e30f,-1e30f}}, _l[4] = {{0.0f,0.0f,0.0f,0.0f}};
      float _o[4][16];
      _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) _Pragma("unroll") for (int _c = 0; _c < 16; ++_c) _o[_r][_c] = 0.0f;
      const unsigned int* _qbase = _q + ((long long)_h * {T_pad} + _tok_base) * {kv_u32};
      int _lr = _tid >> 2, _lc4 = _tid & 3, _vr = _tid >> 4, _vc = _tid & 15;
      for (int _jb = 0; _jb < _max_kv; _jb += 64) {{
        float _s[4][4];
        _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) _s[_r][_c] = 0.0f;
        int _k_ok = (_jb + _lr) < _max_kv, _q_ok = (_tok_base + _lr) < _vtok;
        _Pragma("unroll 1") for (int _kb = 0; _kb < 8; ++_kb) {{
          int _koff = _kb * 16 + _lc4 * 4;
          _u4 _qv = _q_ok ? *(const _u4*)(_qbase + (long long)_lr * {kv_u32} + _koff) : (_u4){{0u,0u,0u,0u}};
          _u4 _kv4 = _k_ok ? *(const _u4*)(_kbase + (long long)(_jb + _lr) * {kv_u32} + _koff) : (_u4){{0u,0u,0u,0u}};
          int _lo = _lr * 18 + _lc4 * 4;
          _ql[_lo+0]=_qv.x; _ql[_lo+1]=_qv.y; _ql[_lo+2]=_qv.z; _ql[_lo+3]=_qv.w;
          _kl[_lo+0]=_kv4.x; _kl[_lo+1]=_kv4.y; _kl[_lo+2]=_kv4.z; _kl[_lo+3]=_kv4.w;
          __builtin_amdgcn_s_barrier();
          _h2 _acc[4][4];
          _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) _acc[_r][_c] = __builtin_bit_cast(_h2, 0u);
          _Pragma("unroll") for (int _kk = 0; _kk < 16; ++_kk) {{
            _h2 _qa[4], _ka[4];
            _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) _qa[_r] = __builtin_bit_cast(_h2, _ql[(_ty*4+_r)*18 + _kk]);
            _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) _ka[_c] = __builtin_bit_cast(_h2, _kl[(_tx*4+_c)*18 + _kk]);
            _Pragma("unroll") for (int _r = 0; _r < 4; ++_r)
              _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) _acc[_r][_c] = __builtin_elementwise_fma(_qa[_r], _ka[_c], _acc[_r][_c]); }}
          _Pragma("unroll") for (int _r = 0; _r < 4; ++_r)
            _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) _s[_r][_c] += (float)_acc[_r][_c][0] + (float)_acc[_r][_c][1];
          __builtin_amdgcn_s_barrier(); }}
        _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) {{
          int _qpos = _sp + _tok_base + _ty * 4 + _r, _rv = (_tok_base + _ty * 4 + _r) < _vtok;
          float _ml = -1e30f;
          _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) {{
            int _j = _jb + _tx * 4 + _c;
            float _sv = (_rv && _j <= _qpos && _j < _max_kv) ? (_s[_r][_c] * {scale_l2!r}f) : -1e30f;
            _s[_r][_c] = _sv; if (_sv > _ml) _ml = _sv; }}
          float _tmp;
          _tmp = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _ml), 0x201f)); _ml = _tmp > _ml ? _tmp : _ml;
          _tmp = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _ml), 0x101f)); _ml = _tmp > _ml ? _tmp : _ml;
          _tmp = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _ml), 0x081f)); _ml = _tmp > _ml ? _tmp : _ml;
          _tmp = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _ml), 0x041f)); _ml = _tmp > _ml ? _tmp : _ml;
          float _m_new = _ml > _m[_r] ? _ml : _m[_r];
          float _alpha = (_m[_r] > -1e29f) ? __builtin_amdgcn_exp2f(_m[_r] - _m_new) : 0.0f;
          float _p0 = (_s[_r][0] > -1e29f) ? __builtin_amdgcn_exp2f(_s[_r][0] - _m_new) : 0.0f;
          float _p1 = (_s[_r][1] > -1e29f) ? __builtin_amdgcn_exp2f(_s[_r][1] - _m_new) : 0.0f;
          float _p2 = (_s[_r][2] > -1e29f) ? __builtin_amdgcn_exp2f(_s[_r][2] - _m_new) : 0.0f;
          float _p3 = (_s[_r][3] > -1e29f) ? __builtin_amdgcn_exp2f(_s[_r][3] - _m_new) : 0.0f;
          float _ls = _p0 + _p1 + _p2 + _p3;
          _ls += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _ls), 0x201f));
          _ls += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _ls), 0x101f));
          _ls += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _ls), 0x081f));
          _ls += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _ls), 0x041f));
          _l[_r] = _l[_r] * _alpha + _ls; _m[_r] = _m_new;
          _Pragma("unroll") for (int _d = 0; _d < 16; ++_d) _o[_r][_d] *= _alpha;
          int _po = (_ty * 4 + _r) * 34 + _tx * 2;
          _pl[_po + 0] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_p0, _p1));
          _pl[_po + 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_p2, _p3)); }}
        __builtin_amdgcn_s_barrier();
        _h2 _oh[4][8];
        _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) _Pragma("unroll") for (int _d = 0; _d < 8; ++_d) _oh[_r][_d] = __builtin_bit_cast(_h2, 0u);
        _Pragma("unroll 1") for (int _vs = 0; _vs < 4; ++_vs) {{
          int _j_ld = _jb + _vs * 16 + _vr;
          int _vo = _vr * 130 + _vc * 8;
          if (_j_ld < _max_kv) {{
            const unsigned int* _vp = _vbase + (long long)_j_ld * {kv_u32} + _vc * 8;
            _u4 _v0 = *(const _u4*)(_vp); _u4 _v1 = *(const _u4*)(_vp + 4);
            _vl[_vo+0]=_v0.x; _vl[_vo+1]=_v0.y; _vl[_vo+2]=_v0.z; _vl[_vo+3]=_v0.w;
            _vl[_vo+4]=_v1.x; _vl[_vo+5]=_v1.y; _vl[_vo+6]=_v1.z; _vl[_vo+7]=_v1.w; }}
          else {{ _Pragma("unroll") for (int _i = 0; _i < 8; ++_i) _vl[_vo + _i] = 0u; }}
          __builtin_amdgcn_s_barrier();
          _Pragma("unroll") for (int _kk = 0; _kk < 8; ++_kk) {{
            unsigned int _pp[4];
            _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) _pp[_r] = _pl[(_ty*4+_r)*34 + _vs*8 + _kk];
            const unsigned int* _v0p = _vl + (_kk*2+0)*130 + _tx*8;
            const unsigned int* _v1p = _vl + (_kk*2+1)*130 + _tx*8;
            _h2 _v0[8], _v1[8];
            _Pragma("unroll") for (int _d = 0; _d < 8; ++_d) {{ _v0[_d]=__builtin_bit_cast(_h2,_v0p[_d]); _v1[_d]=__builtin_bit_cast(_h2,_v1p[_d]); }}
            _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) {{
              _h2 _ph = __builtin_bit_cast(_h2, _pp[_r]);
              _h2 _p0b = {{_ph[0], _ph[0]}}, _p1b = {{_ph[1], _ph[1]}};
              _Pragma("unroll") for (int _d = 0; _d < 8; ++_d) {{
                _oh[_r][_d] = __builtin_elementwise_fma(_p0b, _v0[_d], _oh[_r][_d]);
                _oh[_r][_d] = __builtin_elementwise_fma(_p1b, _v1[_d], _oh[_r][_d]); }} }} }}
          __builtin_amdgcn_s_barrier(); }}
        _Pragma("unroll") for (int _r = 0; _r < 4; ++_r)
          _Pragma("unroll") for (int _d = 0; _d < 8; ++_d) {{ _o[_r][_d*2+0]+=(float)_oh[_r][_d][0]; _o[_r][_d*2+1]+=(float)_oh[_r][_d][1]; }} }}
      _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) {{
        int _tok = _tok_base + _ty * 4 + _r;
        if (_tok < _vtok) {{
          float _inv = _l[_r] > 0.0f ? (1.0f / _l[_r]) : 0.0f;
          float* _op = _out + ((long long)_h * {T_pad} + _tok) * {D_h} + _tx * 16;
          _Pragma("unroll") for (int _d = 0; _d < 16; ++_d) _op[_d] = _o[_r][_d] * _inv; }} }}
    }}{sparse_else}
    0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  return tok_r[0].store(_g9_nat(src, q[0,0,0,0], cache_kv[0,0,0,0,0], sel_pools[0,0,0], out[0,0,0,0], bid, tid, sp_v, vt_v)).end(tid, bid).sink(
    arg=_nat_ki("gfx900_qsa_flash_prefill", (0,)))

@functools.cache
def gfx900_qsa_flash_sparse_prefill(H_kv:int, G:int, D_h:int, T_pad:int, N_kv:int, kpool:int, K_pools:int, N_p:int) -> UOp:
  # Vega 10 Wave64 fast sparse QSA prefill (>2K context, FP16 KV):
  # 1 WG = 1 (h_kv, tok) -> H_kv*T_pad WGs; 4 waves/WG share 16-tok K/V LDS tile across all G Q heads (8x KV reuse!),
  # V prefetched in parallel with K, v_pk_fma_f16 Q@K^T & P@V, <=62 VGPRs, 12.7 KiB LDS (4 WGs/CU = 16 waves/CU), 0 spills.
  assert D_h == 256 and 1 <= G <= 16
  H = H_kv * G
  out = _p(0, (1, H, T_pad, D_h), dtypes.float32)
  q = _p(1, (1, H, T_pad, D_h), dtypes.uint16)
  cache_kv = _p(2, (2, 1, H_kv, N_kv, D_h), dtypes.uint16)
  sel_pools = _p(3, (1, T_pad, K_pools), dtypes.int32)
  sp_v, vt_v = _v(4, "start_pos"), _vtok(T_pad, 5)
  bid, tid = UOp.range(H_kv * T_pad, 0, AxisType.GLOBAL), UOp.range(256, 1, AxisType.LOCAL)
  scale_l2 = math.log2(math.e) * (D_h ** -0.5)
  sp_cap = K_pools * kpool
  G_w = (G + 3) // 4
  src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
    typedef unsigned int _u4 __attribute__((ext_vector_type(4)));
    const unsigned int* _q = (const unsigned int*)(@0@);
    const unsigned int* _kv = (const unsigned int*)(@1@);
    const int* _sel = (const int*)(@2@);
    float* _out = (float*)(@3@);
    int _bid = (int)(@4@), _tid = (int)(@5@), _sp = (int)(@6@), _vtok = (int)(@7@);
    if (_sp < 0) _sp = 0;
    if (_vtok > {T_pad}) _vtok = {T_pad};
    int _tok = _bid % {T_pad}, _h_kv = _bid / {T_pad};
    int _tok_base = (_tok / 64) * 64;
    int _max_tok = _tok_base + 63 < _vtok ? _tok_base + 63 : _vtok - 1;
    int _max_comp = (_tok_base < _vtok) ? ((_sp + _max_tok + 1) / {max(kpool, 1)}) : 0;
    if (_tok < _vtok && _max_comp > {K_pools}) {{
      __attribute__((shared)) unsigned int _ql[{G} * 128];
      __attribute__((shared)) unsigned int _kvl[16 * 130];
      __attribute__((shared)) unsigned int _pl[{G} * 16];
      __attribute__((shared)) int _vld[16];
      int _qc = _tid & 31;
      for (int _gi = _tid >> 5; _gi < {G}; _gi += 8) {{
        _u4 _qv = *(const _u4*)(_q + ((long long)(_h_kv * {G} + _gi) * {T_pad} + _tok) * 128 + _qc * 4);
        int _qo = _gi * 128 + _qc * 4;
        _ql[_qo+0]=_qv.x; _ql[_qo+1]=_qv.y; _ql[_qo+2]=_qv.z; _ql[_qo+3]=_qv.w; }}
      __builtin_amdgcn_s_barrier();
      int _w = _tid >> 6, _l = _tid & 63, _lk = _l & 15, _ld = _l >> 4;
      int _vr = _tid >> 4, _vc = _tid & 15, _vo = _vr * 130 + _vc * 8;
      int _qpos = _sp + _tok;
      int _n_comp = (_qpos + 1) / {kpool};
      int _use_sp = _n_comp > {K_pools};
      int _n_tot = _use_sp ? ({sp_cap} + (_qpos + 1 - _n_comp * {kpool})) : (_qpos + 1);
      const unsigned int* _kbase = _kv + (long long)_h_kv * {N_kv} * 128;
      const unsigned int* _vbase = _kv + ((long long){H_kv} + _h_kv) * {N_kv} * 128;
      const int* _sp_row = _sel + (long long)_tok * {K_pools};
      float _m[{G_w}], _ls[{G_w}], _o[{G_w}][4];
      _Pragma("unroll") for (int _gi = 0; _gi < {G_w}; ++_gi) {{
        _m[_gi] = -1e30f; _ls[_gi] = 0.0f;
        _o[_gi][0] = 0.0f; _o[_gi][1] = 0.0f; _o[_gi][2] = 0.0f; _o[_gi][3] = 0.0f; }}
      _Pragma("unroll 1") for (int _jb = 0; _jb < _n_tot; _jb += 16) {{
        int _j = _jb + _vr;
        int _ok = (_j < _n_tot);
        int _slot = _j;
        if (_ok && _use_sp) {{
          if (_j < {sp_cap}) {{
            int _pi = _sp_row[_j / {kpool}];
            if (_pi < 0 || _pi >= {N_p}) {{ _ok = 0; }}
            else {{ _slot = _pi * {kpool} + (_j % {kpool}); }}
          }} else {{ _slot = _n_comp * {kpool} + (_j - {sp_cap}); }} }}
        {spf_xlate}
        if (_slot < 0 || _slot >= {N_kv}) _ok = 0;
        if (_vc == 0) _vld[_vr] = _ok;
        if (_ok) {{
          const unsigned int* _kp = _kbase + (long long)_slot * 128 + _vc * 8;
          _u4 _k0 = *(const _u4*)(_kp); _u4 _k1 = *(const _u4*)(_kp + 4);
          _kvl[_vo+0]=_k0.x; _kvl[_vo+1]=_k0.y; _kvl[_vo+2]=_k0.z; _kvl[_vo+3]=_k0.w;
          _kvl[_vo+4]=_k1.x; _kvl[_vo+5]=_k1.y; _kvl[_vo+6]=_k1.z; _kvl[_vo+7]=_k1.w;
        }} else {{ _Pragma("unroll") for (int _i = 0; _i < 8; ++_i) _kvl[_vo+_i] = 0u; }}
        _u4 _v0 = _ok ? *(const _u4*)(_vbase + (long long)_slot * 128 + _vc * 8) : (_u4){{0u,0u,0u,0u}};
        _u4 _v1 = _ok ? *(const _u4*)(_vbase + (long long)_slot * 128 + _vc * 8 + 4) : (_u4){{0u,0u,0u,0u}};
        __builtin_amdgcn_s_barrier();
        int _ok_lk = _vld[_lk];
        _Pragma("unroll") for (int _gi = 0; _gi < {G_w}; ++_gi) {{
          int _g = _w * {G_w} + _gi;
          if (_g < {G}) {{
            float _dot = 0.0f;
            _Pragma("unroll") for (int _c = 0; _c < 2; ++_c) {{
              _h2 _acc = __builtin_bit_cast(_h2, 0u);
              _Pragma("unroll") for (int _kk = 0; _kk < 16; ++_kk) {{
                int _d = (_c * 16 + _kk) * 4 + _ld;
                _acc = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _ql[_g * 128 + _d]),
                                                 __builtin_bit_cast(_h2, _kvl[_lk * 130 + _d]), _acc); }}
              _dot += (float)_acc[0] + (float)_acc[1]; }}
            _dot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _dot), 0x401f));
            {{ int _hi, _a = (_l ^ 32) << 2, _s = __builtin_bit_cast(int, _dot);
              __asm__ volatile("ds_bpermute_b32 %0, %1, %2\\n\\ts_waitcnt lgkmcnt(0)" : "=v"(_hi) : "v"(_a), "v"(_s));
              _dot += __builtin_bit_cast(float, _hi); }}
            float _sv = _ok_lk ? (_dot * {scale_l2!r}f) : -1e30f;
            float _ml = _sv, _tm;
            _tm = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _ml), 0x201f)); _ml = _tm > _ml ? _tm : _ml;
            _tm = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _ml), 0x101f)); _ml = _tm > _ml ? _tm : _ml;
            _tm = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _ml), 0x081f)); _ml = _tm > _ml ? _tm : _ml;
            _tm = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _ml), 0x041f)); _ml = _tm > _ml ? _tm : _ml;
            float _m_new = _ml > _m[_gi] ? _ml : _m[_gi];
            float _al = (_m[_gi] > -1e29f) ? __builtin_amdgcn_exp2f(_m[_gi] - _m_new) : 0.0f;
            float _pv = (_sv > -1e29f) ? __builtin_amdgcn_exp2f(_sv - _m_new) : 0.0f;
            float _sum = _pv;
            _sum += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _sum), 0x201f));
            _sum += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _sum), 0x101f));
            _sum += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _sum), 0x081f));
            _sum += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _sum), 0x041f));
            _ls[_gi] = _ls[_gi] * _al + _sum; _m[_gi] = _m_new;
            _o[_gi][0] *= _al; _o[_gi][1] *= _al; _o[_gi][2] *= _al; _o[_gi][3] *= _al;
            if (_ld == 0) _pl[_g * 16 + _lk] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_pv, _pv)); }} }}
        __builtin_amdgcn_s_barrier();
        _kvl[_vo+0]=_v0.x; _kvl[_vo+1]=_v0.y; _kvl[_vo+2]=_v0.z; _kvl[_vo+3]=_v0.w;
        _kvl[_vo+4]=_v1.x; _kvl[_vo+5]=_v1.y; _kvl[_vo+6]=_v1.z; _kvl[_vo+7]=_v1.w;
        __builtin_amdgcn_s_barrier();
        _h2 _oh0[{G_w}], _oh1[{G_w}];
        _Pragma("unroll") for (int _gi = 0; _gi < {G_w}; ++_gi) {{ _oh0[_gi] = __builtin_bit_cast(_h2, 0u); _oh1[_gi] = __builtin_bit_cast(_h2, 0u); }}
        _Pragma("unroll") for (int _jj = 0; _jj < 16; ++_jj) {{
          _h2 _vv0 = __builtin_bit_cast(_h2, _kvl[_jj * 130 + _l * 2 + 0]);
          _h2 _vv1 = __builtin_bit_cast(_h2, _kvl[_jj * 130 + _l * 2 + 1]);
          _Pragma("unroll") for (int _gi = 0; _gi < {G_w}; ++_gi) {{
            int _g = _w * {G_w} + _gi;
            if (_g < {G}) {{
              _h2 _pb = __builtin_bit_cast(_h2, _pl[_g * 16 + _jj]);
              _oh0[_gi] = __builtin_elementwise_fma(_pb, _vv0, _oh0[_gi]);
              _oh1[_gi] = __builtin_elementwise_fma(_pb, _vv1, _oh1[_gi]); }} }} }}
        _Pragma("unroll") for (int _gi = 0; _gi < {G_w}; ++_gi) {{
          _o[_gi][0] += (float)_oh0[_gi][0]; _o[_gi][1] += (float)_oh0[_gi][1];
          _o[_gi][2] += (float)_oh1[_gi][0]; _o[_gi][3] += (float)_oh1[_gi][1]; }}
        __builtin_amdgcn_s_barrier(); }}
      _Pragma("unroll") for (int _gi = 0; _gi < {G_w}; ++_gi) {{
        int _g = _w * {G_w} + _gi;
        if (_g < {G}) {{
          float _inv = _ls[_gi] > 0.0f ? (1.0f / _ls[_gi]) : 0.0f;
          float* _op = _out + ((long long)(_h_kv * {G} + _g) * {T_pad} + _tok) * 256 + _l * 4;
          _op[0] = _o[_gi][0] * _inv; _op[1] = _o[_gi][1] * _inv;
          _op[2] = _o[_gi][2] * _inv; _op[3] = _o[_gi][3] * _inv; }} }}
    }}
    0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  return tok_r[0].store(_g9_nat(src, q[0,0,0,0], cache_kv[0,0,0,0,0], sel_pools[0,0,0], out[0,0,0,0], bid, tid, sp_v, vt_v)).end(tid, bid).sink(
    arg=_nat_ki("gfx900_qsa_flash_sparse_prefill", (0,)))


def _g9_w64_sum(var:str, lane:str) -> str:
  # Exact Wave64 sum across all 64 lanes: 5 ds_swizzle (half-wave) + 1 raw Wave64 ds_bpermute_b32((lane ^ 32) << 2).
  # Uses inline asm for ds_bpermute_b32 to bypass HIPRenderer's _tg_bpermute_w32 macro (which masks to 32-lane half-wave).
  return (
    f"{var} += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, {var}), 0x401f));\n"
    f"{var} += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, {var}), 0x201f));\n"
    f"{var} += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, {var}), 0x101f));\n"
    f"{var} += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, {var}), 0x081f));\n"
    f"{var} += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, {var}), 0x041f));\n"
    f"{{ int _r_w64, _a_w64 = (({lane}) ^ 32) << 2, _s_w64 = __builtin_bit_cast(int, {var});\n"
    f"  __asm__ volatile(\"ds_bpermute_b32 %0, %1, %2\\n\\ts_waitcnt lgkmcnt(0)\" : \"=v\"(_r_w64) : \"v\"(_a_w64), \"v\"(_s_w64));\n"
    f"  {var} += __builtin_bit_cast(float, _r_w64); }}"
  )

def _g9_w32_max(var:str) -> str:
  # Exact 32-lane half-wave max via 5 ds_swizzle (operates on lanes 0..31 and 32..63 independently in parallel).
  return (
    f"{{ float _tm;\n"
    f"  _tm = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, {var}), 0x401f)); if (_tm > {var}) {var} = _tm;\n"
    f"  _tm = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, {var}), 0x201f)); if (_tm > {var}) {var} = _tm;\n"
    f"  _tm = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, {var}), 0x101f)); if (_tm > {var}) {var} = _tm;\n"
    f"  _tm = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, {var}), 0x081f)); if (_tm > {var}) {var} = _tm;\n"
    f"  _tm = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, {var}), 0x041f)); if (_tm > {var}) {var} = _tm; }}"
  )

def _g9_ld_f32(ptr:str, idx:str, dt:DType) -> str:
  if dt == dtypes.float32: return f"{ptr}[{idx}]"
  if dt == dtypes.half: return f"(float)__builtin_bit_cast(_Float16, {ptr}[{idx}])"
  if dt == dtypes.bfloat16: return f"__builtin_bit_cast(float, ((unsigned int){ptr}[{idx}]) << 16)"
  raise ValueError(f"unsupported dtype {dt}")

@functools.cache
def gfx900_qk_norm_rope_kv_q8(H:int, H_kv:int, D_h:int, R_d:int, T_pad:int, N_phys:int, F_len:int, *,
                              eps:float, qg_dt:DType, k_dt:DType, v_dt:DType, wq_dt:DType, wk_dt:DType,
                              paged:bool=False, batched:bool=False, max_pages:int=4096) -> UOp:
  # Vega 10 Wave64 Q/K RMSNorm + partial RoPE + split-tensor Q8_0 KV cache write (int8[256] + half[8] per vector).
  assert D_h == 256 and R_d in (0, 64, 128), f"invalid gfx900_qk_norm_rope_kv_q8 D_h={D_h} R_d={R_d}"
  assert all(dt in (dtypes.float32, dtypes.half, dtypes.bfloat16) for dt in (qg_dt, k_dt, v_dt, wq_dt, wk_dt))
  assert (not batched) or paged, "gfx900_qk_norm_rope_kv_q8 batched mode requires paged=True"
  q_f16 = _p(0, (1, H, T_pad, D_h), dtypes.half)
  cache_kv = _p(1, (2, 1, H_kv, N_phys, D_h), dtypes.int8)
  cache_kv_s = _p(2, (2, 1, H_kv, N_phys, D_h // 32), dtypes.half)
  qg_in = _p(3, (1, T_pad, H * 2 * D_h), qg_dt)
  k_in, v_in = _p(4, (1, T_pad, H_kv * D_h), k_dt), _p(5, (1, T_pad, H_kv * D_h), v_dt)
  w_q, w_k, freqs = _p(6, (D_h,), wq_dt), _p(7, (D_h,), wk_dt), _p(8, (F_len, max(R_d, 2)), dtypes.float32)
  if batched:
    positions = _p(9, (T_pad,), dtypes.int32)
    block_tables = _p(10, (T_pad, max_pages), dtypes.int32)
    sp_v = vt_v = None
  else:
    positions = None
    sp_v, vt_v = _v(9, "start_pos"), _vtok(T_pad, 10)
    block_tables = _p(11, (1, max_pages), dtypes.int32) if paged else None
  bid, tid = UOp.range(T_pad * (H + H_kv), 0, AxisType.GLOBAL), UOp.range(64, 1, AxisType.LOCAL)
  pt = lambda dt: "const float*" if dt == dtypes.float32 else "const unsigned short*"
  ld_qg = _g9_ld_f32("_qg", f"((long long)_tok * {H * 2} + _ha * 2) * 256 + _d", qg_dt)
  ld_k = _g9_ld_f32("_kin", f"((long long)_tok * {H_kv} + _kh) * 256 + _d", k_dt)
  ld_v = _g9_ld_f32("_vin", f"_vi_base + _b * 32 + _l32", v_dt)
  ld_wq = _g9_ld_f32("_wq", "_d", wq_dt)
  ld_wk = _g9_ld_f32("_wk", "_d", wk_dt)
  if R_d == 64:
    rope_c = """if (_hw == 0) {
      const float* _fp = _freqs + (long long)_pos * 64;
      float _cv = _fp[_l32], _sv = _fp[32 + _l32];
      float _e = _v[0] * _cv - _v[1] * _sv, _o = _v[1] * _cv + _v[0] * _sv;
      _v[0] = _e; _v[1] = _o; }"""
  elif R_d == 128:
    rope_c = """if (_hw == 0) {
      const float* _fp = _freqs + (long long)_pos * 128;
      float _c0 = _fp[_l32], _s0 = _fp[64 + _l32];
      float _c1 = _fp[32 + _l32], _s1 = _fp[96 + _l32];
      float _e0 = _v[0] * _c0 - _v[2] * _s0, _o0 = _v[2] * _c0 + _v[0] * _s0;
      float _e1 = _v[1] * _c1 - _v[3] * _s1, _o1 = _v[3] * _c1 + _v[1] * _s1;
      _v[0] = _e0; _v[2] = _o0; _v[1] = _e1; _v[3] = _o1; }"""
  else:
    rope_c = ""
  w64_ss = _g9_w64_sum("_ss", "_l")
  w32_mx = _g9_w32_max("_mx")
  if batched:
    pos_decl = f"""const int* _positions = (const int*)(@9@);
    const int* _bt = (const int*)(@10@);
    int _bid = (int)(@11@), _l = (int)(@12@);
    int _ha = _bid % {H + H_kv}, _tok = _bid / {H + H_kv};
    int _pos_raw = _positions[_tok];
    int _is_v = (_pos_raw >= 0), _is_q = _ha < {H};"""
    void_i = 13
    slot_calc = f"""int _lpg = _pos_raw >> 6;
      int _kv_slot = (_is_v && _lpg < {max_pages}) ? ((_bt[(long long)_tok * {max_pages} + _lpg] << 6) | (_pos_raw & 63)) : -1;"""
    nat_tail = (positions[0], block_tables[0,0], bid, tid, UOp.const(0.0, dtypes.half))
  elif paged:
    pos_decl = f"""const int* _bt = (const int*)(@9@);
    int _bid = (int)(@10@), _l = (int)(@11@), _sp = (int)(@12@), _vtok = (int)(@13@);
    int _ha = _bid % {H + H_kv}, _tok = _bid / {H + H_kv};
    int _is_v = _tok < _vtok, _is_q = _ha < {H};
    int _pos_raw = _sp + _tok;"""
    void_i = 14
    slot_calc = f"""int _lpg = _pos_raw >> 6;
      int _kv_slot = (_is_v && _pos_raw >= 0 && _lpg < {max_pages}) ? ((_bt[_lpg] << 6) | (_pos_raw & 63)) : -1;"""
    nat_tail = (block_tables[0,0], bid, tid, sp_v, vt_v, UOp.const(0.0, dtypes.half))
  else:
    pos_decl = f"""int _bid = (int)(@9@), _l = (int)(@10@), _sp = (int)(@11@), _vtok = (int)(@12@);
    int _ha = _bid % {H + H_kv}, _tok = _bid / {H + H_kv};
    int _is_v = _tok < _vtok, _is_q = _ha < {H};
    int _pos_raw = _sp + _tok;"""
    void_i = 13
    slot_calc = "int _kv_slot = _pos_raw;"
    nat_tail = (bid, tid, sp_v, vt_v, UOp.const(0.0, dtypes.half))
  src = f"""({{ (void)(@{void_i}@);
    unsigned short* _qf = (unsigned short*)(@0@);
    signed char* _kv = (signed char*)(@1@);
    unsigned short* _kvs = (unsigned short*)(@2@);
    {pt(qg_dt)} _qg = ({pt(qg_dt)})(@3@);
    {pt(k_dt)} _kin = ({pt(k_dt)})(@4@);
    {pt(v_dt)} _vin = ({pt(v_dt)})(@5@);
    {pt(wq_dt)} _wq = ({pt(wq_dt)})(@6@);
    {pt(wk_dt)} _wk = ({pt(wk_dt)})(@7@);
    const float* _freqs = (const float*)(@8@);
    {pos_decl}
    int _hw = _l >> 5, _l32 = _l & 31;
    int _kh = _is_q ? 0 : (_ha - {H});
    int _pos = _pos_raw < 0 ? 0 : (_pos_raw >= {F_len} ? {F_len - 1} : _pos_raw);
    float _v[4];
    if (_is_v) {{
      if (_is_q) {{
        _Pragma("unroll") for (int _k = 0; _k < 4; ++_k) {{ int _d = (_hw * 4 + _k) * 32 + _l32; _v[_k] = {ld_qg}; }}
      }} else {{
        _Pragma("unroll") for (int _k = 0; _k < 4; ++_k) {{ int _d = (_hw * 4 + _k) * 32 + _l32; _v[_k] = {ld_k}; }}
      }}
    }} else {{ _v[0] = 0.0f; _v[1] = 0.0f; _v[2] = 0.0f; _v[3] = 0.0f; }}
    float _ss = _v[0]*_v[0] + _v[1]*_v[1] + _v[2]*_v[2] + _v[3]*_v[3];
    {w64_ss}
    float _inv = __builtin_amdgcn_rsqf(_ss * (1.0f / 256.0f) + {eps!r}f);
    if (_is_q) {{
      _Pragma("unroll") for (int _k = 0; _k < 4; ++_k) {{ int _d = (_hw * 4 + _k) * 32 + _l32; _v[_k] = _v[_k] * _inv * ({ld_wq}); }}
    }} else {{
      _Pragma("unroll") for (int _k = 0; _k < 4; ++_k) {{ int _d = (_hw * 4 + _k) * 32 + _l32; _v[_k] = _v[_k] * _inv * ({ld_wk}); }}
    }}
    {rope_c}
    if (_is_q) {{
      unsigned short* _qp = _qf + ((long long)_ha * {T_pad} + _tok) * 256;
      _Pragma("unroll") for (int _k = 0; _k < 4; ++_k) {{
        int _d = (_hw * 4 + _k) * 32 + _l32;
        _qp[_d] = __builtin_bit_cast(unsigned short, (_Float16)(_is_v ? _v[_k] : 0.0f)); }}
    }} else {{
      {slot_calc}
      if (_is_v && _kv_slot >= 0 && _kv_slot < {N_phys}) {{
        long long _k_off = (long long)_kh * {N_phys} + _kv_slot;
        long long _v_off = (long long)({H_kv} + _kh) * {N_phys} + _kv_slot;
        signed char* _ck = _kv + _k_off * 256;
        unsigned short* _cks = _kvs + _k_off * 8;
        _Pragma("unroll") for (int _k = 0; _k < 4; ++_k) {{
          int _b = _hw * 4 + _k;
          float _val = _v[_k];
          float _mx = _val < 0.0f ? -_val : _val;
          {w32_mx}
          _Float16 _sh = (_Float16)(_mx * (1.0f / 127.0f));
          float _sf = (float)_sh;
          float _invs = _sf > 0.0f ? (1.0f / _sf) : 0.0f;
          float _qs = _val * _invs;
          if (_qs > 127.0f) _qs = 127.0f;
          if (_qs < -127.0f) _qs = -127.0f;
          _ck[_b * 32 + _l32] = (signed char)(int)__builtin_rintf(_qs);
          if (_l32 == 0) _cks[_b] = __builtin_bit_cast(unsigned short, _sh); }}
        signed char* _cv = _kv + _v_off * 256;
        unsigned short* _cvs = _kvs + _v_off * 8;
        long long _vi_base = ((long long)_tok * {H_kv} + _kh) * 256;
        _Pragma("unroll") for (int _k = 0; _k < 4; ++_k) {{
          int _b = _hw * 4 + _k;
          float _val = {ld_v};
          float _mx = _val < 0.0f ? -_val : _val;
          {w32_mx}
          _Float16 _sh = (_Float16)(_mx * (1.0f / 127.0f));
          float _sf = (float)_sh;
          float _invs = _sf > 0.0f ? (1.0f / _sf) : 0.0f;
          float _qs = _val * _invs;
          if (_qs > 127.0f) _qs = 127.0f;
          if (_qs < -127.0f) _qs = -127.0f;
          _cv[_b * 32 + _l32] = (signed char)(int)__builtin_rintf(_qs);
          if (_l32 == 0) _cvs[_b] = __builtin_bit_cast(unsigned short, _sh); }}
      }}
    }}
    0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  kname = "gfx900_qk_norm_rope_kv_q8" + ("_paged_b" if batched else "_paged" if paged else "")
  return tok_r[0].store(_g9_nat(src, q_f16[0,0,0,0], cache_kv[0,0,0,0,0], cache_kv_s[0,0,0,0,0],
                                qg_in[0,0,0], k_in[0,0,0], v_in[0,0,0], w_q[0], w_k[0], freqs[0,0],
                                *nat_tail)).end(tid, bid).sink(
    arg=_nat_ki(kname, (0, 1, 2)))

@functools.cache
def gfx900_qsa_flash_prefill_q8(H_kv:int, G:int, D_h:int, T_pad:int, N_kv:int, kpool:int, K_pools:int, N_p:int,
                                dense_only:bool=False, skip_sparse:bool=False,
                                paged:bool=False, max_pages:int=4096) -> UOp:
  # Vega 10 Wave64 FlashAttention prefill reading split-tensor Q8_0 KV (int8[256] + half[8]):
  # - Dense causal (n_comp <= K_pools or dense_only): BM=64, BN=64 v_pk_fma_f16 tiled FA dequanting int8->half2 into LDS
  # - Sparse QSA (n_comp > K_pools): 64-lane Wave64 sparse QSA over sel_pools with exact Wave64 ds_bpermute_b32
  assert D_h == 256
  H = H_kv * G
  out = _p(0, (1, H, T_pad, D_h), dtypes.float32)
  q = _p(1, (1, H, T_pad, D_h), dtypes.half)
  cache_kv = _p(2, (2, 1, H_kv, N_kv, D_h), dtypes.int8)
  cache_kv_s = _p(3, (2, 1, H_kv, N_kv, D_h // 32), dtypes.half)
  if dense_only:
    sel_pools = None
    sp_v, vt_v = _v(4, "start_pos"), _vtok(T_pad, 5)
    block_tables = _p(6, (1, max_pages), dtypes.int32) if paged else None
  else:
    sel_pools = _p(4, (1, T_pad, K_pools), dtypes.int32)
    sp_v, vt_v = _v(5, "start_pos"), _vtok(T_pad, 6)
    block_tables = _p(7, (1, max_pages), dtypes.int32) if paged else None
  n_tb = (T_pad + 63) // 64
  bid, tid = UOp.range(n_tb * H, 0, AxisType.GLOBAL), UOp.range(256, 1, AxisType.LOCAL)
  scale_l2 = math.log2(math.e) * (D_h ** -0.5)
  kv_q_u32, kv_i8_u32, kv_s_u16 = D_h // 2, D_h // 4, D_h // 32
  sp_cap = K_pools * kpool
  w64_dot = _g9_w64_sum("_dot", "_l")
  idx_off = 1 if paged else 0
  if dense_only:
    sel_decl = ""
    bt_decl = "const int* _bt = (const int*)(@3@);" if paged else ""
    out_i = 3 + idx_off
    bid_i, tid_i, sp_i, vt_i, h_i = 4 + idx_off, 5 + idx_off, 6 + idx_off, 7 + idx_off, 8 + idx_off
    dense_cond = "1"
    sparse_else = ""
  else:
    sel_decl = "const int* _sel = (const int*)(@3@);"
    bt_decl = "const int* _bt = (const int*)(@4@);" if paged else ""
    out_i = 4 + idx_off
    bid_i, tid_i, sp_i, vt_i, h_i = 5 + idx_off, 6 + idx_off, 7 + idx_off, 8 + idx_off, 9 + idx_off
    dense_cond = f"(_max_comp <= {K_pools})"
    sp_xlate = (f"if (_slot < 0 || (_slot >> 6) >= {max_pages}) continue; _slot = (_bt[_slot >> 6] << 6) | (_slot & 63);") if paged else ""
    sparse_else = "" if skip_sparse else f"""else {{
      // Sparse QSA fallback for long context: 4 Wave64s handle 16 tokens each, 64 lanes = 4 elems/lane (1 uint32 int8 + 1 half scale / 8 lanes)
      int _w = _tid >> 6, _l = _tid & 63, _b = _l >> 3;
      for (int _ti = 0; _ti < 16; ++_ti) {{
        int _tok = _tok_base + _w * 16 + _ti;
        if (_tok >= _vtok) continue;
        int _qpos = _sp + _tok;
        int _n_comp = (_qpos + 1) / {kpool};
        int _use_sp = _n_comp > {K_pools};
        int _n_tot = _use_sp ? ({sp_cap} + (_qpos + 1 - _n_comp * {kpool})) : (_qpos + 1);
        _u2 _qv = *(const _u2*)(_q + ((long long)_h * {T_pad} + _tok) * {kv_q_u32} + _l * 2);
        unsigned int _qx = _qv.x, _qy = _qv.y;
        _h2 _q0 = __builtin_bit_cast(_h2, _qx), _q1 = __builtin_bit_cast(_h2, _qy);
        float _m = -1e30f, _ls = 0.0f, _o0 = 0.0f, _o1 = 0.0f, _o2 = 0.0f, _o3 = 0.0f;
        const int* _sp_row = _sel + (long long)_tok * {K_pools};
        for (int _j = 0; _j < _n_tot; ++_j) {{
          int _slot = _j;
          if (_use_sp) {{
            if (_j < {sp_cap}) {{
              int _pi = _sp_row[_j / {kpool}];
              if (_pi < 0 || _pi >= {N_p}) continue;
              _slot = _pi * {kpool} + (_j % {kpool}); }}
            else {{ _slot = _n_comp * {kpool} + (_j - {sp_cap}); }} }}
          {sp_xlate}
          if (_slot < 0 || _slot >= {N_kv}) continue;
          unsigned int _km = _kbase[(long long)_slot * {kv_i8_u32} + _l] ^ 0x80808080u;
          unsigned int _vm = _vbase[(long long)_slot * {kv_i8_u32} + _l] ^ 0x80808080u;
          _Float16 _ksh = __builtin_bit_cast(_Float16, _ksbase[(long long)_slot * {kv_s_u16} + _b]);
          float _vsf = (float)__builtin_bit_cast(_Float16, _vsbase[(long long)_slot * {kv_s_u16} + _b]);
          _h2 _ks2 = {{_ksh, _ksh}};
          _h2 _k0 = (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _km, 0x05010500u)) + _neg1152) * _ks2;
          _h2 _k1 = (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _km, 0x05030502u)) + _neg1152) * _ks2;
          _h2 _da = __builtin_elementwise_fma(_q0, _k0, __builtin_bit_cast(_h2, 0u));
          _da = __builtin_elementwise_fma(_q1, _k1, _da);
          float _dot = (float)_da[0] + (float)_da[1];
          {w64_dot}
          float _sv = _dot * {scale_l2!r}f;
          float _mn = _sv > _m ? _sv : _m;
          float _al = (_m > -1e29f) ? __builtin_amdgcn_exp2f(_m - _mn) : 0.0f;
          float _pv = __builtin_amdgcn_exp2f(_sv - _mn);
          _ls = _ls * _al + _pv; _m = _mn;
          float _pvs = _pv * _vsf;
          _h2 _v0 = __builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _vm, 0x05010500u)) + _neg1152;
          _h2 _v1 = __builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _vm, 0x05030502u)) + _neg1152;
          _o0 = __builtin_fmaf(_pvs, (float)_v0[0], _o0 * _al);
          _o1 = __builtin_fmaf(_pvs, (float)_v0[1], _o1 * _al);
          _o2 = __builtin_fmaf(_pvs, (float)_v1[0], _o2 * _al);
          _o3 = __builtin_fmaf(_pvs, (float)_v1[1], _o3 * _al); }}
        float _inv = _ls > 0.0f ? (1.0f / _ls) : 0.0f;
        float* _op = _out + ((long long)_h * {T_pad} + _tok) * {D_h} + _l * 4;
        _op[0] = _o0 * _inv; _op[1] = _o1 * _inv; _op[2] = _o2 * _inv; _op[3] = _o3 * _inv; }}
    }}"""
  src = f"""({{ (void)(@{h_i}@);
    typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
    typedef unsigned int _u4 __attribute__((ext_vector_type(4)));
    typedef unsigned int _u2 __attribute__((ext_vector_type(2)));
    const unsigned int* _q = (const unsigned int*)(@0@);
    const unsigned int* _kv = (const unsigned int*)(@1@);
    const unsigned short* _kvs = (const unsigned short*)(@2@);
    {sel_decl}
    {bt_decl}
    float* _out = (float*)(@{out_i}@);
    int _bid = (int)(@{bid_i}@), _tid = (int)(@{tid_i}@), _sp = (int)(@{sp_i}@), _vtok = (int)(@{vt_i}@);
    if (_sp < 0) _sp = 0;
    if (_vtok > {T_pad}) _vtok = {T_pad};
    int _tb = _bid % {n_tb}, _h = _bid / {n_tb};
    int _h_kv = _h / {G};
    int _tok_base = _tb * 64;
    int _max_tok = _tok_base + 63 < _vtok ? _tok_base + 63 : _vtok - 1;
    int _max_comp = (_tok_base < _vtok) ? ((_sp + _max_tok + 1) / {max(kpool, 1)}) : 0;
    const unsigned int* _kbase = _kv + (long long)_h_kv * {N_kv} * {kv_i8_u32};
    const unsigned int* _vbase = _kv + ((long long){H_kv} + _h_kv) * {N_kv} * {kv_i8_u32};
    const unsigned short* _ksbase = _kvs + (long long)_h_kv * {N_kv} * {kv_s_u16};
    const unsigned short* _vsbase = _kvs + ((long long){H_kv} + _h_kv) * {N_kv} * {kv_s_u16};
    _h2 _neg1152 = __builtin_bit_cast(_h2, 0xe480e480u);
    if ({dense_cond}) {{
      int _ty = _tid >> 4, _tx = _tid & 15;
      int _max_kv = _tok_base < _vtok ? (_sp + _max_tok + 1) : 0;
      if (_max_kv > {max_pages * 64 if paged else N_kv}) _max_kv = {max_pages * 64 if paged else N_kv};
      __attribute__((shared)) unsigned int _lds[4400];
      unsigned int* _ql = _lds; unsigned int* _kl = _lds + 1152;
      unsigned int* _pl = _lds; unsigned int* _vl = _lds + 2176;
      float _m[4] = {{-1e30f,-1e30f,-1e30f,-1e30f}}, _l[4] = {{0.0f,0.0f,0.0f,0.0f}};
      float _o[4][16];
      _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) _Pragma("unroll") for (int _c = 0; _c < 16; ++_c) _o[_r][_c] = 0.0f;
      const unsigned int* _qbase = _q + ((long long)_h * {T_pad} + _tok_base) * {kv_q_u32};
      int _lr = _tid >> 2, _lc4 = _tid & 3, _vr = _tid >> 4, _vc = _tid & 15;
      for (int _jb = 0; _jb < _max_kv; _jb += 64) {{
        int _pbase = {"(_bt[_jb >> 6] << 6)" if paged else "_jb"};
        float _s[4][4];
        _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) _s[_r][_c] = 0.0f;
        int _k_slot = _pbase + _lr;
        int _k_ok = ((_jb + _lr) < _max_kv) && (_k_slot >= 0) && (_k_slot < {N_kv}), _q_ok = (_tok_base + _lr) < _vtok;
        _Pragma("unroll 1") for (int _kb = 0; _kb < 8; ++_kb) {{
          int _koff = _kb * 16 + _lc4 * 4;
          _u4 _qv = _q_ok ? *(const _u4*)(_qbase + (long long)_lr * {kv_q_u32} + _koff) : (_u4){{0u,0u,0u,0u}};
          int _lo = _lr * 18 + _lc4 * 4;
          _ql[_lo+0]=_qv.x; _ql[_lo+1]=_qv.y; _ql[_lo+2]=_qv.z; _ql[_lo+3]=_qv.w;
          if (_k_ok) {{
            _u2 _ki = *(const _u2*)(_kbase + (long long)_k_slot * {kv_i8_u32} + _kb * 8 + _lc4 * 2);
            _Float16 _ksh = __builtin_bit_cast(_Float16, _ksbase[(long long)_k_slot * {kv_s_u16} + _kb]);
            _h2 _ks2 = {{_ksh, _ksh}};
            unsigned int _m0 = _ki.x ^ 0x80808080u, _m1 = _ki.y ^ 0x80808080u;
            _kl[_lo+0] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _m0, 0x05010500u)) + _neg1152) * _ks2);
            _kl[_lo+1] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _m0, 0x05030502u)) + _neg1152) * _ks2);
            _kl[_lo+2] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _m1, 0x05010500u)) + _neg1152) * _ks2);
            _kl[_lo+3] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _m1, 0x05030502u)) + _neg1152) * _ks2);
          }} else {{ _kl[_lo+0]=0u; _kl[_lo+1]=0u; _kl[_lo+2]=0u; _kl[_lo+3]=0u; }}
          __builtin_amdgcn_s_barrier();
          _h2 _acc[4][4];
          _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) _acc[_r][_c] = __builtin_bit_cast(_h2, 0u);
          _Pragma("unroll") for (int _kk = 0; _kk < 16; ++_kk) {{
            _h2 _qa[4], _ka[4];
            _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) _qa[_r] = __builtin_bit_cast(_h2, _ql[(_ty*4+_r)*18 + _kk]);
            _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) _ka[_c] = __builtin_bit_cast(_h2, _kl[(_tx*4+_c)*18 + _kk]);
            _Pragma("unroll") for (int _r = 0; _r < 4; ++_r)
              _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) _acc[_r][_c] = __builtin_elementwise_fma(_qa[_r], _ka[_c], _acc[_r][_c]); }}
          _Pragma("unroll") for (int _r = 0; _r < 4; ++_r)
            _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) _s[_r][_c] += (float)_acc[_r][_c][0] + (float)_acc[_r][_c][1];
          __builtin_amdgcn_s_barrier(); }}
        _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) {{
          int _qpos = _sp + _tok_base + _ty * 4 + _r, _rv = (_tok_base + _ty * 4 + _r) < _vtok;
          float _ml = -1e30f;
          _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) {{
            int _j = _jb + _tx * 4 + _c;
            float _sv = (_rv && _j <= _qpos && _j < _max_kv) ? (_s[_r][_c] * {scale_l2!r}f) : -1e30f;
            _s[_r][_c] = _sv; if (_sv > _ml) _ml = _sv; }}
          float _tmp;
          _tmp = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _ml), 0x201f)); _ml = _tmp > _ml ? _tmp : _ml;
          _tmp = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _ml), 0x101f)); _ml = _tmp > _ml ? _tmp : _ml;
          _tmp = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _ml), 0x081f)); _ml = _tmp > _ml ? _tmp : _ml;
          _tmp = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _ml), 0x041f)); _ml = _tmp > _ml ? _tmp : _ml;
          float _m_new = _ml > _m[_r] ? _ml : _m[_r];
          float _alpha = (_m[_r] > -1e29f) ? __builtin_amdgcn_exp2f(_m[_r] - _m_new) : 0.0f;
          float _p0 = (_s[_r][0] > -1e29f) ? __builtin_amdgcn_exp2f(_s[_r][0] - _m_new) : 0.0f;
          float _p1 = (_s[_r][1] > -1e29f) ? __builtin_amdgcn_exp2f(_s[_r][1] - _m_new) : 0.0f;
          float _p2 = (_s[_r][2] > -1e29f) ? __builtin_amdgcn_exp2f(_s[_r][2] - _m_new) : 0.0f;
          float _p3 = (_s[_r][3] > -1e29f) ? __builtin_amdgcn_exp2f(_s[_r][3] - _m_new) : 0.0f;
          float _ls = _p0 + _p1 + _p2 + _p3;
          _ls += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _ls), 0x201f));
          _ls += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _ls), 0x101f));
          _ls += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _ls), 0x081f));
          _ls += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _ls), 0x041f));
          _l[_r] = _l[_r] * _alpha + _ls; _m[_r] = _m_new;
          _Pragma("unroll") for (int _d = 0; _d < 16; ++_d) _o[_r][_d] *= _alpha;
          int _po = (_ty * 4 + _r) * 34 + _tx * 2;
          _pl[_po + 0] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_p0, _p1));
          _pl[_po + 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_p2, _p3)); }}
        __builtin_amdgcn_s_barrier();
        _h2 _oh[4][8];
        _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) _Pragma("unroll") for (int _d = 0; _d < 8; ++_d) _oh[_r][_d] = __builtin_bit_cast(_h2, 0u);
        _Pragma("unroll 1") for (int _vs = 0; _vs < 4; ++_vs) {{
          int _j_ld = _jb + _vs * 16 + _vr;
          int _v_slot = _pbase + _vs * 16 + _vr;
          int _vo = _vr * 130 + _vc * 8;
          if (_j_ld < _max_kv && _v_slot >= 0 && _v_slot < {N_kv}) {{
            _u4 _vi = *(const _u4*)(_vbase + (long long)_v_slot * {kv_i8_u32} + _vc * 4);
            _Float16 _vsh = __builtin_bit_cast(_Float16, _vsbase[(long long)_v_slot * {kv_s_u16} + (_vc >> 1)]);
            _h2 _vs2 = {{_vsh, _vsh}};
            unsigned int _w0 = _vi.x ^ 0x80808080u, _w1 = _vi.y ^ 0x80808080u, _w2 = _vi.z ^ 0x80808080u, _w3 = _vi.w ^ 0x80808080u;
            _vl[_vo+0] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0, 0x05010500u)) + _neg1152) * _vs2);
            _vl[_vo+1] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0, 0x05030502u)) + _neg1152) * _vs2);
            _vl[_vo+2] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1, 0x05010500u)) + _neg1152) * _vs2);
            _vl[_vo+3] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1, 0x05030502u)) + _neg1152) * _vs2);
            _vl[_vo+4] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w2, 0x05010500u)) + _neg1152) * _vs2);
            _vl[_vo+5] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w2, 0x05030502u)) + _neg1152) * _vs2);
            _vl[_vo+6] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w3, 0x05010500u)) + _neg1152) * _vs2);
            _vl[_vo+7] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w3, 0x05030502u)) + _neg1152) * _vs2);
          }} else {{ _Pragma("unroll") for (int _i = 0; _i < 8; ++_i) _vl[_vo + _i] = 0u; }}
          __builtin_amdgcn_s_barrier();
          _Pragma("unroll") for (int _kk = 0; _kk < 8; ++_kk) {{
            unsigned int _pp[4];
            _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) _pp[_r] = _pl[(_ty*4+_r)*34 + _vs*8 + _kk];
            const unsigned int* _v0p = _vl + (_kk*2+0)*130 + _tx*8;
            const unsigned int* _v1p = _vl + (_kk*2+1)*130 + _tx*8;
            _h2 _v0[8], _v1[8];
            _Pragma("unroll") for (int _d = 0; _d < 8; ++_d) {{ _v0[_d]=__builtin_bit_cast(_h2,_v0p[_d]); _v1[_d]=__builtin_bit_cast(_h2,_v1p[_d]); }}
            _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) {{
              _h2 _ph = __builtin_bit_cast(_h2, _pp[_r]);
              _h2 _p0b = {{_ph[0], _ph[0]}}, _p1b = {{_ph[1], _ph[1]}};
              _Pragma("unroll") for (int _d = 0; _d < 8; ++_d) {{
                _oh[_r][_d] = __builtin_elementwise_fma(_p0b, _v0[_d], _oh[_r][_d]);
                _oh[_r][_d] = __builtin_elementwise_fma(_p1b, _v1[_d], _oh[_r][_d]); }} }} }}
          __builtin_amdgcn_s_barrier(); }}
        _Pragma("unroll") for (int _r = 0; _r < 4; ++_r)
          _Pragma("unroll") for (int _d = 0; _d < 8; ++_d) {{ _o[_r][_d*2+0]+=(float)_oh[_r][_d][0]; _o[_r][_d*2+1]+=(float)_oh[_r][_d][1]; }} }}
      _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) {{
        int _tok = _tok_base + _ty * 4 + _r;
        if (_tok < _vtok) {{
          float _inv = _l[_r] > 0.0f ? (1.0f / _l[_r]) : 0.0f;
          float* _op = _out + ((long long)_h * {T_pad} + _tok) * {D_h} + _tx * 16;
          _Pragma("unroll") for (int _d = 0; _d < 16; ++_d) _op[_d] = _o[_r][_d] * _inv; }} }}
    }} {sparse_else}
    0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  nat_args = (q[0,0,0,0], cache_kv[0,0,0,0,0], cache_kv_s[0,0,0,0,0],
              *(() if dense_only else (sel_pools[0,0,0],)),
              *(() if not paged else (block_tables[0,0],)),
              out[0,0,0,0], bid, tid, sp_v, vt_v, UOp.const(0.0, dtypes.half))
  kname = "gfx900_qsa_flash_prefill_q8" + ("_paged" if paged else "")
  return tok_r[0].store(_g9_nat(src, *nat_args)).end(tid, bid).sink(
    arg=_nat_ki(kname, (0,)))

@functools.cache
def gfx900_qsa_flash_sparse_prefill_q8(H_kv:int, G:int, D_h:int, T_pad:int, N_kv:int, kpool:int, K_pools:int, N_p:int,
                                       paged:bool=False, max_pages:int=4096, sel_group:int=1) -> UOp:
  # Vega 10 Wave64 fast sparse QSA prefill (>2K context, split-tensor Q8_0 KV):
  # - When sel_group in (2, 4): 1 WG = 1 (h_kv, tok_group) -> sel_group x fewer WGs (256 WGs for H_kv=2,T=512,sg=4!) and
  #   sel_group x less HBM2 KV traffic! All 4 waves share 16-tok K/V LDS tile (zero idle waves: sg=4 -> 1w/tok for G<=4;
  #   sg=2 -> 2w/tok for G<=8) with exact per-token causal masking (slot_log <= sp + tok), <=64 VGPRs, 0 B spills, 0 flat ops.
  # - When sel_group == 1 and 1 <= G <= 4: 4-wave split-KV pool-batched register kernel.
  # - When sel_group == 1 and 5 <= G <= 16: 4-wave LDS-shared 16-tok K/V tile across all G Q heads.
  assert D_h == 256 and 1 <= G <= 16
  assert sel_group in (1, 2, 4) and (sel_group == 1 or (T_pad % sel_group == 0 and ((sel_group == 4 and G <= 4) or (sel_group == 2 and G <= 8)))), (
    f"invalid sel_group={sel_group} for G={G} T_pad={T_pad}")
  H = H_kv * G
  out = _p(0, (1, H, T_pad, D_h), dtypes.float32)
  q = _p(1, (1, H, T_pad, D_h), dtypes.half)
  cache_kv = _p(2, (2, 1, H_kv, N_kv, D_h), dtypes.int8)
  cache_kv_s = _p(3, (2, 1, H_kv, N_kv, D_h // 32), dtypes.half)
  sel_pools = _p(4, (1, T_pad, K_pools), dtypes.int32)
  sp_v, vt_v = _v(5, "start_pos"), _vtok(T_pad, 6)
  block_tables = _p(7, (1, max_pages), dtypes.int32) if paged else None
  scale_l2 = math.log2(math.e) * (D_h ** -0.5)
  sp_cap = K_pools * kpool
  io = 1 if paged else 0
  bt_decl = "const int* _bt = (const int*)(@4@);" if paged else ""
  if sel_group > 1:
    n_grp = T_pad // sel_group
    W_per_tok = 4 // sel_group
    G_w = (G + W_per_tok - 1) // W_per_tok
    Q_tot = sel_group * G
    bid, tid = UOp.range(H_kv * n_grp, 0, AxisType.GLOBAL), UOp.range(256, 1, AxisType.LOCAL)
    spf_xlate = (f"if (_ok) {{ int _lpg = _slot >> 6; if (_slot < 0 || _lpg >= {max_pages}) {{ _ok = 0; }} "
                 f"else {{ _slot = (_bt[_lpg] << 6) | (_slot & 63); }} }}") if paged else ""
    src = f"""({{ (void)(@{9 + io}@);
      typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
      typedef unsigned int _u4 __attribute__((ext_vector_type(4)));
      const unsigned int* _q = (const unsigned int*)(@0@);
      const unsigned int* _kv = (const unsigned int*)(@1@);
      const unsigned short* _kvs = (const unsigned short*)(@2@);
      const int* _sel = (const int*)(@3@);
      {bt_decl}
      float* _out = (float*)(@{4 + io}@);
      int _bid = (int)(@{5 + io}@), _tid = (int)(@{6 + io}@), _sp = (int)(@{7 + io}@), _vtok = (int)(@{8 + io}@);
      if (_sp < 0) _sp = 0;
      if (_vtok > {T_pad}) _vtok = {T_pad};
      int _grp = _bid % {n_grp}, _h_kv = _bid / {n_grp}, _t0 = _grp * {sel_group};
      int _tok_base = (_t0 / 64) * 64;
      int _max_tok = _tok_base + 63 < _vtok ? _tok_base + 63 : _vtok - 1;
      int _max_comp = (_tok_base < _vtok) ? ((_sp + _max_tok + 1) / {max(kpool, 1)}) : 0;
      _h2 _neg1152 = __builtin_bit_cast(_h2, 0xe480e480u);
      if (_t0 < _vtok && _max_comp > {K_pools}) {{
        __attribute__((shared)) unsigned int _ql[{Q_tot} * 128];
        __attribute__((shared)) unsigned int _kvl[16 * 130];
        __attribute__((shared)) unsigned int _pl[{Q_tot} * 16];
        __attribute__((shared)) int _slot_lds[16];
        __attribute__((shared)) float _ms[{Q_tot}];
        __attribute__((shared)) float _lss[{Q_tot}];
        if (_tid < {Q_tot}) {{ _ms[_tid] = -1e30f; _lss[_tid] = 0.0f; }}
        int _qc = _tid & 31;
        for (int _qg = _tid >> 5; _qg < {Q_tot}; _qg += 8) {{
          int _qti = _qg / {G}, _qgi = _qg % {G};
          int _qtok = _t0 + _qti;
          int _qo = _qg * 128 + _qc * 4;
          if (_qtok < _vtok) {{
            _u4 _qv = *(const _u4*)(_q + ((long long)(_h_kv * {G} + _qgi) * {T_pad} + _qtok) * 128 + _qc * 4);
            _ql[_qo+0]=_qv.x; _ql[_qo+1]=_qv.y; _ql[_qo+2]=_qv.z; _ql[_qo+3]=_qv.w;
          }} else {{ _ql[_qo+0]=0u; _ql[_qo+1]=0u; _ql[_qo+2]=0u; _ql[_qo+3]=0u; }} }}
        __builtin_amdgcn_s_barrier();
        int _w = __builtin_amdgcn_readfirstlane(_tid >> 6), _l = _tid & 63, _lk = _l & 15, _ld = _l >> 4;
        int _ti = _w / {W_per_tok}, _wh = _w % {W_per_tok};
        int _tok = _t0 + _ti, _tok_ok = (_tok < _vtok), _qpos = _sp + _tok;
        int _vr = _tid >> 4, _vc = _tid & 15, _vo = _vr * 130 + _vc * 8;
        int _t_last = _t0 + {sel_group - 1};
        if (_t_last >= _vtok) _t_last = _vtok - 1;
        int _qpos_max = _sp + _t_last;
        int _n_comp_g = (_sp + _t0 + 1) / {kpool};
        int _use_sp = _n_comp_g > {K_pools};
        int _n_tot = _use_sp ? ({sp_cap} + (_qpos_max + 1 - _n_comp_g * {kpool})) : (_qpos_max + 1);
        const unsigned int* _kbase = _kv + (long long)_h_kv * {N_kv} * 64;
        const unsigned int* _vbase = _kv + ((long long){H_kv} + _h_kv) * {N_kv} * 64;
        const unsigned short* _ksbase = _kvs + (long long)_h_kv * {N_kv} * 8;
        const unsigned short* _vsbase = _kvs + ((long long){H_kv} + _h_kv) * {N_kv} * 8;
        const int* _sp_row = _sel + (long long)_t0 * {K_pools};
        float _o[{G_w}][4];
        _Pragma("unroll") for (int _gi = 0; _gi < {G_w}; ++_gi) {{
          _o[_gi][0] = 0.0f; _o[_gi][1] = 0.0f; _o[_gi][2] = 0.0f; _o[_gi][3] = 0.0f; }}
        _Pragma("unroll 1") for (int _jb = 0; _jb < _n_tot; _jb += 16) {{
          int _j = _jb + _vr;
          int _ok = (_j < _n_tot);
          int _slot_log = _j;
          if (_ok && _use_sp) {{
            if (_j < {sp_cap}) {{
              int _pi = _sp_row[_j / {kpool}];
              if (_pi < 0 || _pi >= {N_p}) {{ _ok = 0; }}
              else {{ _slot_log = _pi * {kpool} + (_j % {kpool}); }}
            }} else {{ _slot_log = _n_comp_g * {kpool} + (_j - {sp_cap}); }} }}
          if (_slot_log < 0 || _slot_log > _qpos_max) _ok = 0;
          int _slot = _slot_log;
          {spf_xlate}
          if (_slot < 0 || _slot >= {N_kv}) _ok = 0;
          if (_vc == 0) _slot_lds[_vr] = _ok ? _slot_log : -1;
          if (_ok) {{
            _u4 _ki = *(const _u4*)(_kbase + (long long)_slot * 64 + _vc * 4);
            _Float16 _ksh = __builtin_bit_cast(_Float16, _ksbase[(long long)_slot * 8 + (_vc >> 1)]);
            _h2 _ks2 = {{_ksh, _ksh}};
            unsigned int _ww = _ki.x ^ 0x80808080u;
            _kvl[_vo+0] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _ww, 0x05010500u)) + _neg1152) * _ks2);
            _kvl[_vo+1] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _ww, 0x05030502u)) + _neg1152) * _ks2);
            _ww = _ki.y ^ 0x80808080u;
            _kvl[_vo+2] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _ww, 0x05010500u)) + _neg1152) * _ks2);
            _kvl[_vo+3] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _ww, 0x05030502u)) + _neg1152) * _ks2);
            _ww = _ki.z ^ 0x80808080u;
            _kvl[_vo+4] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _ww, 0x05010500u)) + _neg1152) * _ks2);
            _kvl[_vo+5] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _ww, 0x05030502u)) + _neg1152) * _ks2);
            _ww = _ki.w ^ 0x80808080u;
            _kvl[_vo+6] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _ww, 0x05010500u)) + _neg1152) * _ks2);
            _kvl[_vo+7] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _ww, 0x05030502u)) + _neg1152) * _ks2);
          }} else {{ _Pragma("unroll") for (int _i = 0; _i < 8; ++_i) _kvl[_vo+_i] = 0u; }}
          _u4 _vi = _ok ? *(const _u4*)(_vbase + (long long)_slot * 64 + _vc * 4) : (_u4){{0u,0u,0u,0u}};
          unsigned short _vs_u = _ok ? _vsbase[(long long)_slot * 8 + (_vc >> 1)] : (unsigned short)0;
          __builtin_amdgcn_s_barrier();
          int _sl_lk = _slot_lds[_lk];
          int _ok_lk = (_sl_lk >= 0 && _sl_lk <= _qpos);
          if (_tok_ok) {{
            _Pragma("unroll") for (int _gi = 0; _gi < {G_w}; ++_gi) {{
              int _g = _wh * {G_w} + _gi;
              if (_g < {G}) {{
                int _qg_id = _ti * {G} + _g;
                float _dot = 0.0f;
                _Pragma("unroll 1") for (int _c = 0; _c < 2; ++_c) {{
                  _h2 _acc = __builtin_bit_cast(_h2, 0u);
                  _Pragma("unroll 2") for (int _kk = 0; _kk < 16; ++_kk) {{
                    int _d = (_c * 16 + _kk) * 4 + _ld;
                    _acc = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _ql[_qg_id * 128 + _d]),
                                                     __builtin_bit_cast(_h2, _kvl[_lk * 130 + _d]), _acc); }}
                  _dot += (float)_acc[0] + (float)_acc[1]; }}
                _dot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _dot), 0x401f));
                {{ int _hi, _a = (_l ^ 32) << 2, _s = __builtin_bit_cast(int, _dot);
                  __asm__ volatile("ds_bpermute_b32 %0, %1, %2\\n\\ts_waitcnt lgkmcnt(0)" : "=v"(_hi) : "v"(_a), "v"(_s));
                  _dot += __builtin_bit_cast(float, _hi); }}
                float _sv = _ok_lk ? (_dot * {scale_l2!r}f) : -1e30f;
                float _ml = _sv, _tm;
                _tm = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _ml), 0x201f)); _ml = _tm > _ml ? _tm : _ml;
                _tm = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _ml), 0x101f)); _ml = _tm > _ml ? _tm : _ml;
                _tm = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _ml), 0x081f)); _ml = _tm > _ml ? _tm : _ml;
                _tm = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _ml), 0x041f)); _ml = _tm > _ml ? _tm : _ml;
                float _m_old = _ms[_qg_id];
                float _m_new = _ml > _m_old ? _ml : _m_old;
                float _al = (_m_old > -1e29f) ? __builtin_amdgcn_exp2f(_m_old - _m_new) : 0.0f;
                float _pv = (_sv > -1e29f) ? __builtin_amdgcn_exp2f(_sv - _m_new) : 0.0f;
                float _sum = _pv;
                _sum += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _sum), 0x201f));
                _sum += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _sum), 0x101f));
                _sum += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _sum), 0x081f));
                _sum += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _sum), 0x041f));
                if (_l == 0) {{ _lss[_qg_id] = _lss[_qg_id] * _al + _sum; _ms[_qg_id] = _m_new; }}
                _o[_gi][0] *= _al; _o[_gi][1] *= _al; _o[_gi][2] *= _al; _o[_gi][3] *= _al;
                if (_ld == 0) _pl[_qg_id * 16 + _lk] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_pv, _pv)); __asm__ volatile("" ::: "memory"); }} }} }}
          __builtin_amdgcn_s_barrier();
          if (_ok) {{
            _Float16 _vsh = __builtin_bit_cast(_Float16, _vs_u); _h2 _vs2 = {{_vsh, _vsh}};
            unsigned int _ww = _vi.x ^ 0x80808080u;
            _kvl[_vo+0] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _ww, 0x05010500u)) + _neg1152) * _vs2);
            _kvl[_vo+1] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _ww, 0x05030502u)) + _neg1152) * _vs2);
            _ww = _vi.y ^ 0x80808080u;
            _kvl[_vo+2] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _ww, 0x05010500u)) + _neg1152) * _vs2);
            _kvl[_vo+3] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _ww, 0x05030502u)) + _neg1152) * _vs2);
            _ww = _vi.z ^ 0x80808080u;
            _kvl[_vo+4] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _ww, 0x05010500u)) + _neg1152) * _vs2);
            _kvl[_vo+5] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _ww, 0x05030502u)) + _neg1152) * _vs2);
            _ww = _vi.w ^ 0x80808080u;
            _kvl[_vo+6] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _ww, 0x05010500u)) + _neg1152) * _vs2);
            _kvl[_vo+7] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _ww, 0x05030502u)) + _neg1152) * _vs2);
          }} else {{ _Pragma("unroll") for (int _i = 0; _i < 8; ++_i) _kvl[_vo+_i] = 0u; }}
          __builtin_amdgcn_s_barrier();
          if (_tok_ok) {{
            _Pragma("unroll") for (int _gi = 0; _gi < {G_w}; ++_gi) {{
              int _g = _wh * {G_w} + _gi;
              if (_g < {G}) {{
                _h2 _oh0 = __builtin_bit_cast(_h2, 0u), _oh1 = __builtin_bit_cast(_h2, 0u);
                int _pbase = (_ti * {G} + _g) * 16;
                _Pragma("unroll 2") for (int _jj = 0; _jj < 16; ++_jj) {{
                  _h2 _vv0 = __builtin_bit_cast(_h2, _kvl[_jj * 130 + _l * 2 + 0]);
                  _h2 _vv1 = __builtin_bit_cast(_h2, _kvl[_jj * 130 + _l * 2 + 1]);
                  _h2 _pb = __builtin_bit_cast(_h2, _pl[_pbase + _jj]);
                  _oh0 = __builtin_elementwise_fma(_pb, _vv0, _oh0);
                  _oh1 = __builtin_elementwise_fma(_pb, _vv1, _oh1); }}
                _o[_gi][0] += (float)_oh0[0]; _o[_gi][1] += (float)_oh0[1];
                _o[_gi][2] += (float)_oh1[0]; _o[_gi][3] += (float)_oh1[1];
                __asm__ volatile("" ::: "memory"); }} }} }}
          __builtin_amdgcn_s_barrier(); }}
        if (_tok_ok) {{
          _Pragma("unroll") for (int _gi = 0; _gi < {G_w}; ++_gi) {{
            int _g = _wh * {G_w} + _gi;
            if (_g < {G}) {{
              float _lsf = _lss[_ti * {G} + _g];
              float _inv = _lsf > 0.0f ? (1.0f / _lsf) : 0.0f;
              float* _op = _out + ((long long)(_h_kv * {G} + _g) * {T_pad} + _tok) * 256 + _l * 4;
              _op[0] = _o[_gi][0] * _inv; _op[1] = _o[_gi][1] * _inv;
              _op[2] = _o[_gi][2] * _inv; _op[3] = _o[_gi][3] * _inv; }} }} }}
      }}
      0; }})"""
    tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
    nat_args = (q[0,0,0,0], cache_kv[0,0,0,0,0], cache_kv_s[0,0,0,0,0], sel_pools[0,0,0],
                *(() if not paged else (block_tables[0,0],)),
                out[0,0,0,0], bid, tid, sp_v, vt_v, UOp.const(0.0, dtypes.half))
    kname = f"gfx900_qsa_flash_sparse_prefill_q8_g{sel_group}" + ("_paged" if paged else "")
    return tok_r[0].store(_g9_nat(src, *nat_args)).end(tid, bid).sink(
      arg=_nat_ki(kname, (0,)))
  bid, tid = UOp.range(H_kv * T_pad, 0, AxisType.GLOBAL), UOp.range(256, 1, AxisType.LOCAL)
  if G <= 4:
    # Fast 4-wave split-KV pool-batched register kernel (0 idle waves, 0 loop barriers, 4.1 KiB LDS merge)
    if kpool >= 4 and kpool % 4 == 0:
      pg_xl = (f"""if (_ok) {{ int _lpg = _slot0 >> 6; if (_slot0 < 0 || _lpg >= {max_pages}) {{ _ok = 0; }}
            else {{ _slot0 = (_bt[_lpg] << 6) | (_slot0 & 63); }} }}""" if paged else "")
      slot_resolve = f"""int _ok = 1, _slot0 = _j0;
          if (_use_sp) {{
            if (_j0 < {sp_cap}) {{
              int _pi = _sp_row[_j0 / {kpool}];
              if (_pi < 0 || _pi >= {N_p}) {{ _ok = 0; }}
              else {{ _slot0 = _pi * {kpool} + (_j0 % {kpool}); }}
            }} else {{ _slot0 = _n_comp * {kpool} + (_j0 - {sp_cap}); }}
          }}
          {pg_xl}
          if (!_ok || _slot0 < 0 || _slot0 >= {N_kv}) continue;
          int _cnt = _n_tot - _j0; if (_cnt > 4) _cnt = 4;
          if (_slot0 + _cnt > {N_kv}) _cnt = {N_kv} - _slot0;
          int _sl[4] = {{ _slot0, _cnt > 1 ? _slot0 + 1 : -1, _cnt > 2 ? _slot0 + 2 : -1, _cnt > 3 ? _slot0 + 3 : -1 }};"""
    else:
      pg_xl_t = (f"""if (_okt) {{ int _lpg = _st >> 6; if (_st < 0 || _lpg >= {max_pages}) {{ _okt = 0; }}
              else {{ _st = (_bt[_lpg] << 6) | (_st & 63); }} }}""" if paged else "")
      slot_resolve = f"""int _sl[4] = {{-1, -1, -1, -1}};
          int _any = 0;
          _Pragma("unroll") for (int _t = 0; _t < 4; ++_t) {{
            int _jt = _j0 + _t;
            int _okt = (_jt < _n_tot);
            int _st = _jt;
            if (_okt && _use_sp) {{
              if (_jt < {sp_cap}) {{
                int _pi = _sp_row[_jt / {kpool}];
                if (_pi < 0 || _pi >= {N_p}) {{ _okt = 0; }}
                else {{ _st = _pi * {kpool} + (_jt % {kpool}); }}
              }} else {{ _st = _n_comp * {kpool} + (_jt - {sp_cap}); }}
            }}
            {pg_xl_t}
            if (_okt && _st >= 0 && _st < {N_kv}) {{ _sl[_t] = _st; _any = 1; }}
          }}
          if (!_any) continue;"""
    # Pipelined cross-lane Wave64 sum for all G heads simultaneously (1 lgkmcnt(0) for all G bpermutes!)
    bperm_lines = []
    for _gi in range(G):
      bperm_lines.append(f'int _hi{_gi}; __asm__ volatile("ds_bpermute_b32 %0, %1, %2" : "=v"(_hi{_gi}) : "v"(_ba), "v"(__builtin_bit_cast(int, _dot[{_gi}])));')
    bperm_lines.append('__asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");')
    for _gi in range(G):
      bperm_lines.append(f"_dot[{_gi}] += __builtin_bit_cast(float, _hi{_gi});")
      bperm_lines.append(f"_sv[{_gi}][_t] = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, _dot[{_gi}] * {scale_l2!r}f)));")
    bperm_c = "\n            ".join(bperm_lines)
    src = f"""({{ (void)(@{9 + io}@);
    typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
    typedef unsigned int _u2 __attribute__((ext_vector_type(2)));
    const unsigned int* _q = (const unsigned int*)(@0@);
    const unsigned int* _kv = (const unsigned int*)(@1@);
    const unsigned short* _kvs = (const unsigned short*)(@2@);
    const int* _sel = (const int*)(@3@);
    {bt_decl}
    float* _out = (float*)(@{4 + io}@);
    int _bid = (int)(@{5 + io}@), _tid = (int)(@{6 + io}@), _sp = (int)(@{7 + io}@), _vtok = (int)(@{8 + io}@);
    if (_sp < 0) _sp = 0;
    if (_vtok > {T_pad}) _vtok = {T_pad};
    int _tok = _bid % {T_pad}, _h_kv = _bid / {T_pad};
    int _tok_base = (_tok / 64) * 64;
    int _max_tok = _tok_base + 63 < _vtok ? _tok_base + 63 : _vtok - 1;
    int _max_comp = (_tok_base < _vtok) ? ((_sp + _max_tok + 1) / {max(kpool, 1)}) : 0;
    if (_tok < _vtok && _max_comp > {K_pools}) {{
      int _w = _tid >> 6, _l = _tid & 63, _b = _l >> 3, _ba = (_l ^ 32) << 2;
      int _qpos = _sp + _tok;
      int _n_comp = (_qpos + 1) / {kpool};
      int _use_sp = _n_comp > {K_pools};
      int _n_tot = _use_sp ? ({sp_cap} + (_qpos + 1 - _n_comp * {kpool})) : (_qpos + 1);
      const unsigned int* _kbase = _kv + (long long)_h_kv * {N_kv} * 64;
      const unsigned int* _vbase = _kv + ((long long){H_kv} + _h_kv) * {N_kv} * 64;
      const unsigned short* _ksbase = _kvs + (long long)_h_kv * {N_kv} * 8;
      const unsigned short* _vsbase = _kvs + ((long long){H_kv} + _h_kv) * {N_kv} * 8;
      const int* _sp_row = _sel + (long long)_tok * {K_pools};
      _h2 _neg1152 = __builtin_bit_cast(_h2, 0xe480e480u);
      _h2 _q0[{G}], _q1[{G}];
      float _m[{G}], _ls[{G}], _o[{G}][4];
      _Pragma("unroll") for (int _g = 0; _g < {G}; ++_g) {{
        _u2 _qv = *(const _u2*)(_q + ((long long)(_h_kv * {G} + _g) * {T_pad} + _tok) * 128 + _l * 2);
        _q0[_g] = __builtin_bit_cast(_h2, _qv.x); _q1[_g] = __builtin_bit_cast(_h2, _qv.y);
        _m[_g] = -1e30f; _ls[_g] = 0.0f;
        _o[_g][0] = 0.0f; _o[_g][1] = 0.0f; _o[_g][2] = 0.0f; _o[_g][3] = 0.0f; }}
      int _n_blk4 = (_n_tot + 3) >> 2;
      _Pragma("unroll 1") for (int _b4 = _w; _b4 < _n_blk4; _b4 += 4) {{
        int _j0 = _b4 << 2;
        {slot_resolve}
        _Pragma("unroll 1") for (int _sb = 0; _sb < 4; _sb += 2) {{
          int _s0 = __builtin_amdgcn_readfirstlane(_sl[_sb]), _s1 = __builtin_amdgcn_readfirstlane(_sl[_sb + 1]);
          if (_s0 < 0 && _s1 < 0) continue;
          int _ss2[2] = {{_s0, _s1}};
          float _sv[{G}][2];
          _Pragma("unroll") for (int _g = 0; _g < {G}; ++_g) {{ _sv[_g][0] = -1e30f; _sv[_g][1] = -1e30f; }}
          unsigned int _km_cur = (_s0 >= 0) ? (_kbase[(long long)_s0 * 64 + _l] ^ 0x80808080u) : 0u;
          _Pragma("unroll") for (int _t = 0; _t < 2; ++_t) {{
            unsigned int _km_nxt = (_t == 0 && _s1 >= 0) ? (_kbase[(long long)_s1 * 64 + _l] ^ 0x80808080u) : 0u;
            if (_ss2[_t] >= 0) {{
              _Float16 _ksh = __builtin_bit_cast(_Float16, _ksbase[(long long)_ss2[_t] * 8 + _b]);
              _h2 _ks2 = {{_ksh, _ksh}};
              _h2 _k0 = (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _km_cur, 0x05010500u)) + _neg1152) * _ks2;
              _h2 _k1 = (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _km_cur, 0x05030502u)) + _neg1152) * _ks2;
              float _dot[{G}];
              _Pragma("unroll") for (int _g = 0; _g < {G}; ++_g) {{
                _h2 _da = __builtin_elementwise_fma(_q0[_g], _k0, __builtin_bit_cast(_h2, 0u));
                _da = __builtin_elementwise_fma(_q1[_g], _k1, _da);
                _dot[_g] = (float)_da[0] + (float)_da[1]; }}
              _Pragma("unroll") for (int _g = 0; _g < {G}; ++_g) {{
                _dot[_g] += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _dot[_g]), 0x401f));
                _dot[_g] += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _dot[_g]), 0x201f));
                _dot[_g] += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _dot[_g]), 0x101f));
                _dot[_g] += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _dot[_g]), 0x081f));
                _dot[_g] += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _dot[_g]), 0x041f)); }}
              {bperm_c}
            }}
            _km_cur = _km_nxt; }}
          unsigned int _vm_cur = (_s0 >= 0) ? (_vbase[(long long)_s0 * 64 + _l] ^ 0x80808080u) : 0u;
          _Pragma("unroll") for (int _g = 0; _g < {G}; ++_g) {{
            float _mb = _sv[_g][0] > _sv[_g][1] ? _sv[_g][0] : _sv[_g][1];
            float _mn = _mb > _m[_g] ? _mb : _m[_g];
            float _al = (_m[_g] > -1e29f) ? __builtin_amdgcn_exp2f(_m[_g] - _mn) : 0.0f;
            float _p0 = (_sv[_g][0] > -1e29f) ? __builtin_amdgcn_exp2f(_sv[_g][0] - _mn) : 0.0f;
            float _p1 = (_sv[_g][1] > -1e29f) ? __builtin_amdgcn_exp2f(_sv[_g][1] - _mn) : 0.0f;
            float _lsn = _ls[_g] * _al + (_p0 + _p1);
            _ls[_g] = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, _lsn)));
            _m[_g] = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, _mn)));
            _o[_g][0] *= _al; _o[_g][1] *= _al; _o[_g][2] *= _al; _o[_g][3] *= _al;
            _sv[_g][0] = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, _p0)));
            _sv[_g][1] = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, _p1))); }}
          _Pragma("unroll") for (int _t = 0; _t < 2; ++_t) {{
            unsigned int _vm_nxt = (_t == 0 && _s1 >= 0) ? (_vbase[(long long)_s1 * 64 + _l] ^ 0x80808080u) : 0u;
            if (_ss2[_t] >= 0) {{
              float _vsf = (float)__builtin_bit_cast(_Float16, _vsbase[(long long)_ss2[_t] * 8 + _b]);
              _h2 _v0 = __builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _vm_cur, 0x05010500u)) + _neg1152;
              _h2 _v1 = __builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _vm_cur, 0x05030502u)) + _neg1152;
              float _vf0 = (float)_v0[0] * _vsf, _vf1 = (float)_v0[1] * _vsf;
              float _vf2 = (float)_v1[0] * _vsf, _vf3 = (float)_v1[1] * _vsf;
              _Pragma("unroll") for (int _g = 0; _g < {G}; ++_g) {{
                float _p = _sv[_g][_t];
                _o[_g][0] = __builtin_fmaf(_p, _vf0, _o[_g][0]);
                _o[_g][1] = __builtin_fmaf(_p, _vf1, _o[_g][1]);
                _o[_g][2] = __builtin_fmaf(_p, _vf2, _o[_g][2]);
                _o[_g][3] = __builtin_fmaf(_p, _vf3, _o[_g][3]); }} }}
            _vm_cur = _vm_nxt; }} }} }}
      __attribute__((shared)) float _ms[4];
      __attribute__((shared)) float _ls_s[4];
      __attribute__((shared)) float _os[4 * 256];
      _Pragma("unroll") for (int _g = 0; _g < {G}; ++_g) {{
        if (_l == 0) {{ _ms[_w] = _m[_g]; _ls_s[_w] = _ls[_g]; }}
        __builtin_amdgcn_s_barrier();
        float _m0 = _ms[0], _m1 = _ms[1], _m2 = _ms[2], _m3 = _ms[3];
        float _mm = _m0 > _m1 ? _m0 : _m1;
        float _mm2 = _m2 > _m3 ? _m2 : _m3;
        if (_mm2 > _mm) _mm = _mm2;
        float _w0 = (_m0 > -1e29f) ? (_ls_s[0] * __builtin_amdgcn_exp2f(_m0 - _mm)) : 0.0f;
        float _w1 = (_m1 > -1e29f) ? (_ls_s[1] * __builtin_amdgcn_exp2f(_m1 - _mm)) : 0.0f;
        float _w2 = (_m2 > -1e29f) ? (_ls_s[2] * __builtin_amdgcn_exp2f(_m2 - _mm)) : 0.0f;
        float _w3 = (_m3 > -1e29f) ? (_ls_s[3] * __builtin_amdgcn_exp2f(_m3 - _mm)) : 0.0f;
        float _ltot = _w0 + _w1 + _w2 + _w3;
        float _scw = (_m[_g] > -1e29f) ? __builtin_amdgcn_exp2f(_m[_g] - _mm) : 0.0f;
        _os[_w * 256 + _l * 4 + 0] = _o[_g][0] * _scw;
        _os[_w * 256 + _l * 4 + 1] = _o[_g][1] * _scw;
        _os[_w * 256 + _l * 4 + 2] = _o[_g][2] * _scw;
        _os[_w * 256 + _l * 4 + 3] = _o[_g][3] * _scw;
        __builtin_amdgcn_s_barrier();
        float _sum_d = _os[0 * 256 + _tid] + _os[1 * 256 + _tid] + _os[2 * 256 + _tid] + _os[3 * 256 + _tid];
        float _inv = _ltot > 0.0f ? (1.0f / _ltot) : 0.0f;
        _out[((long long)(_h_kv * {G} + _g) * {T_pad} + _tok) * 256 + _tid] = _sum_d * _inv;
        if (_g + 1 < {G}) __builtin_amdgcn_s_barrier(); }}
    }}
    0; }})"""
    tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
    nat_args = (q[0,0,0,0], cache_kv[0,0,0,0,0], cache_kv_s[0,0,0,0,0], sel_pools[0,0,0],
                *(() if not paged else (block_tables[0,0],)),
                out[0,0,0,0], bid, tid, sp_v, vt_v, UOp.const(0.0, dtypes.half))
    kname = "gfx900_qsa_flash_sparse_prefill_q8" + ("_paged" if paged else "")
    return tok_r[0].store(_g9_nat(src, *nat_args)).end(tid, bid).sink(
      arg=_nat_ki(kname, (0,)))
  G_w = (G + 3) // 4
  spf_xlate = (f"if (_ok) {{ int _lpg = _slot >> 6; if (_slot < 0 || _lpg >= {max_pages}) {{ _ok = 0; }} "
               f"else {{ _slot = (_bt[_lpg] << 6) | (_slot & 63); }} }}") if paged else ""
  src = f"""({{ (void)(@{9 + io}@);
    typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
    typedef unsigned int _u4 __attribute__((ext_vector_type(4)));
    const unsigned int* _q = (const unsigned int*)(@0@);
    const unsigned int* _kv = (const unsigned int*)(@1@);
    const unsigned short* _kvs = (const unsigned short*)(@2@);
    const int* _sel = (const int*)(@3@);
    {bt_decl}
    float* _out = (float*)(@{4 + io}@);
    int _bid = (int)(@{5 + io}@), _tid = (int)(@{6 + io}@), _sp = (int)(@{7 + io}@), _vtok = (int)(@{8 + io}@);
    if (_sp < 0) _sp = 0;
    if (_vtok > {T_pad}) _vtok = {T_pad};
    int _tok = _bid % {T_pad}, _h_kv = _bid / {T_pad};
    int _tok_base = (_tok / 64) * 64;
    int _max_tok = _tok_base + 63 < _vtok ? _tok_base + 63 : _vtok - 1;
    int _max_comp = (_tok_base < _vtok) ? ((_sp + _max_tok + 1) / {max(kpool, 1)}) : 0;
    _h2 _neg1152 = __builtin_bit_cast(_h2, 0xe480e480u);
    if (_tok < _vtok && _max_comp > {K_pools}) {{
      __attribute__((shared)) unsigned int _ql[{G} * 128];
      __attribute__((shared)) unsigned int _kvl[16 * 130];
      __attribute__((shared)) unsigned int _pl[{G} * 16];
      __attribute__((shared)) int _vld[16];
      int _qc = _tid & 31;
      for (int _gi = _tid >> 5; _gi < {G}; _gi += 8) {{
        _u4 _qv = *(const _u4*)(_q + ((long long)(_h_kv * {G} + _gi) * {T_pad} + _tok) * 128 + _qc * 4);
        int _qo = _gi * 128 + _qc * 4;
        _ql[_qo+0]=_qv.x; _ql[_qo+1]=_qv.y; _ql[_qo+2]=_qv.z; _ql[_qo+3]=_qv.w; }}
      __builtin_amdgcn_s_barrier();
      int _w = _tid >> 6, _l = _tid & 63, _lk = _l & 15, _ld = _l >> 4;
      int _vr = _tid >> 4, _vc = _tid & 15, _vo = _vr * 130 + _vc * 8;
      int _qpos = _sp + _tok;
      int _n_comp = (_qpos + 1) / {kpool};
      int _use_sp = _n_comp > {K_pools};
      int _n_tot = _use_sp ? ({sp_cap} + (_qpos + 1 - _n_comp * {kpool})) : (_qpos + 1);
      const unsigned int* _kbase = _kv + (long long)_h_kv * {N_kv} * 64;
      const unsigned int* _vbase = _kv + ((long long){H_kv} + _h_kv) * {N_kv} * 64;
      const unsigned short* _ksbase = _kvs + (long long)_h_kv * {N_kv} * 8;
      const unsigned short* _vsbase = _kvs + ((long long){H_kv} + _h_kv) * {N_kv} * 8;
      const int* _sp_row = _sel + (long long)_tok * {K_pools};
      float _m[{G_w}], _ls[{G_w}], _o[{G_w}][4];
      _Pragma("unroll") for (int _gi = 0; _gi < {G_w}; ++_gi) {{
        _m[_gi] = -1e30f; _ls[_gi] = 0.0f;
        _o[_gi][0] = 0.0f; _o[_gi][1] = 0.0f; _o[_gi][2] = 0.0f; _o[_gi][3] = 0.0f; }}
      _Pragma("unroll 1") for (int _jb = 0; _jb < _n_tot; _jb += 16) {{
        int _j = _jb + _vr;
        int _ok = (_j < _n_tot);
        int _slot = _j;
        if (_ok && _use_sp) {{
          if (_j < {sp_cap}) {{
            int _pi = _sp_row[_j / {kpool}];
            if (_pi < 0 || _pi >= {N_p}) {{ _ok = 0; }}
            else {{ _slot = _pi * {kpool} + (_j % {kpool}); }}
          }} else {{ _slot = _n_comp * {kpool} + (_j - {sp_cap}); }} }}
        {spf_xlate}
        if (_slot < 0 || _slot >= {N_kv}) _ok = 0;
        if (_vc == 0) _vld[_vr] = _ok;
        if (_ok) {{
          _u4 _ki = *(const _u4*)(_kbase + (long long)_slot * 64 + _vc * 4);
          _Float16 _ksh = __builtin_bit_cast(_Float16, _ksbase[(long long)_slot * 8 + (_vc >> 1)]);
          _h2 _ks2 = {{_ksh, _ksh}};
          unsigned int _w0 = _ki.x ^ 0x80808080u, _w1 = _ki.y ^ 0x80808080u, _w2 = _ki.z ^ 0x80808080u, _w3 = _ki.w ^ 0x80808080u;
          _kvl[_vo+0] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0, 0x05010500u)) + _neg1152) * _ks2);
          _kvl[_vo+1] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0, 0x05030502u)) + _neg1152) * _ks2);
          _kvl[_vo+2] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1, 0x05010500u)) + _neg1152) * _ks2);
          _kvl[_vo+3] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1, 0x05030502u)) + _neg1152) * _ks2);
          _kvl[_vo+4] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w2, 0x05010500u)) + _neg1152) * _ks2);
          _kvl[_vo+5] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w2, 0x05030502u)) + _neg1152) * _ks2);
          _kvl[_vo+6] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w3, 0x05010500u)) + _neg1152) * _ks2);
          _kvl[_vo+7] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w3, 0x05030502u)) + _neg1152) * _ks2);
        }} else {{ _Pragma("unroll") for (int _i = 0; _i < 8; ++_i) _kvl[_vo+_i] = 0u; }}
        _u4 _vi = _ok ? *(const _u4*)(_vbase + (long long)_slot * 64 + _vc * 4) : (_u4){{0u,0u,0u,0u}};
        unsigned short _vs_u = _ok ? _vsbase[(long long)_slot * 8 + (_vc >> 1)] : (unsigned short)0;
        __builtin_amdgcn_s_barrier();
        int _ok_lk = _vld[_lk];
        _Pragma("unroll") for (int _gi = 0; _gi < {G_w}; ++_gi) {{
          int _g = _w * {G_w} + _gi;
          if (_g < {G}) {{
            float _dot = 0.0f;
            _Pragma("unroll") for (int _c = 0; _c < 2; ++_c) {{
              _h2 _acc = __builtin_bit_cast(_h2, 0u);
              _Pragma("unroll") for (int _kk = 0; _kk < 16; ++_kk) {{
                int _d = (_c * 16 + _kk) * 4 + _ld;
                _acc = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _ql[_g * 128 + _d]),
                                                 __builtin_bit_cast(_h2, _kvl[_lk * 130 + _d]), _acc); }}
              _dot += (float)_acc[0] + (float)_acc[1]; }}
            _dot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _dot), 0x401f));
            {{ int _hi, _a = (_l ^ 32) << 2, _s = __builtin_bit_cast(int, _dot);
              __asm__ volatile("ds_bpermute_b32 %0, %1, %2\\n\\ts_waitcnt lgkmcnt(0)" : "=v"(_hi) : "v"(_a), "v"(_s));
              _dot += __builtin_bit_cast(float, _hi); }}
            float _sv = _ok_lk ? (_dot * {scale_l2!r}f) : -1e30f;
            float _ml = _sv, _tm;
            _tm = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _ml), 0x201f)); _ml = _tm > _ml ? _tm : _ml;
            _tm = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _ml), 0x101f)); _ml = _tm > _ml ? _tm : _ml;
            _tm = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _ml), 0x081f)); _ml = _tm > _ml ? _tm : _ml;
            _tm = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _ml), 0x041f)); _ml = _tm > _ml ? _tm : _ml;
            float _m_new = _ml > _m[_gi] ? _ml : _m[_gi];
            float _al = (_m[_gi] > -1e29f) ? __builtin_amdgcn_exp2f(_m[_gi] - _m_new) : 0.0f;
            float _pv = (_sv > -1e29f) ? __builtin_amdgcn_exp2f(_sv - _m_new) : 0.0f;
            float _sum = _pv;
            _sum += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _sum), 0x201f));
            _sum += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _sum), 0x101f));
            _sum += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _sum), 0x081f));
            _sum += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _sum), 0x041f));
            _ls[_gi] = _ls[_gi] * _al + _sum; _m[_gi] = _m_new;
            _o[_gi][0] *= _al; _o[_gi][1] *= _al; _o[_gi][2] *= _al; _o[_gi][3] *= _al;
            if (_ld == 0) _pl[_g * 16 + _lk] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_pv, _pv)); }} }}
        __builtin_amdgcn_s_barrier();
        if (_ok) {{
          _Float16 _vsh = __builtin_bit_cast(_Float16, _vs_u); _h2 _vs2 = {{_vsh, _vsh}};
          unsigned int _w0 = _vi.x ^ 0x80808080u, _w1 = _vi.y ^ 0x80808080u, _w2 = _vi.z ^ 0x80808080u, _w3 = _vi.w ^ 0x80808080u;
          _kvl[_vo+0] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0, 0x05010500u)) + _neg1152) * _vs2);
          _kvl[_vo+1] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0, 0x05030502u)) + _neg1152) * _vs2);
          _kvl[_vo+2] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1, 0x05010500u)) + _neg1152) * _vs2);
          _kvl[_vo+3] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1, 0x05030502u)) + _neg1152) * _vs2);
          _kvl[_vo+4] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w2, 0x05010500u)) + _neg1152) * _vs2);
          _kvl[_vo+5] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w2, 0x05030502u)) + _neg1152) * _vs2);
          _kvl[_vo+6] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w3, 0x05010500u)) + _neg1152) * _vs2);
          _kvl[_vo+7] = __builtin_bit_cast(unsigned int, (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w3, 0x05030502u)) + _neg1152) * _vs2);
        }} else {{ _Pragma("unroll") for (int _i = 0; _i < 8; ++_i) _kvl[_vo+_i] = 0u; }}
        __builtin_amdgcn_s_barrier();
        _h2 _oh0[{G_w}], _oh1[{G_w}];
        _Pragma("unroll") for (int _gi = 0; _gi < {G_w}; ++_gi) {{ _oh0[_gi] = __builtin_bit_cast(_h2, 0u); _oh1[_gi] = __builtin_bit_cast(_h2, 0u); }}
        _Pragma("unroll") for (int _jj = 0; _jj < 16; ++_jj) {{
          _h2 _vv0 = __builtin_bit_cast(_h2, _kvl[_jj * 130 + _l * 2 + 0]);
          _h2 _vv1 = __builtin_bit_cast(_h2, _kvl[_jj * 130 + _l * 2 + 1]);
          _Pragma("unroll") for (int _gi = 0; _gi < {G_w}; ++_gi) {{
            int _g = _w * {G_w} + _gi;
            if (_g < {G}) {{
              _h2 _pb = __builtin_bit_cast(_h2, _pl[_g * 16 + _jj]);
              _oh0[_gi] = __builtin_elementwise_fma(_pb, _vv0, _oh0[_gi]);
              _oh1[_gi] = __builtin_elementwise_fma(_pb, _vv1, _oh1[_gi]); }} }} }}
        _Pragma("unroll") for (int _gi = 0; _gi < {G_w}; ++_gi) {{
          _o[_gi][0] += (float)_oh0[_gi][0]; _o[_gi][1] += (float)_oh0[_gi][1];
          _o[_gi][2] += (float)_oh1[_gi][0]; _o[_gi][3] += (float)_oh1[_gi][1]; }}
        __builtin_amdgcn_s_barrier(); }}
      _Pragma("unroll") for (int _gi = 0; _gi < {G_w}; ++_gi) {{
        int _g = _w * {G_w} + _gi;
        if (_g < {G}) {{
          float _inv = _ls[_gi] > 0.0f ? (1.0f / _ls[_gi]) : 0.0f;
          float* _op = _out + ((long long)(_h_kv * {G} + _g) * {T_pad} + _tok) * 256 + _l * 4;
          _op[0] = _o[_gi][0] * _inv; _op[1] = _o[_gi][1] * _inv;
          _op[2] = _o[_gi][2] * _inv; _op[3] = _o[_gi][3] * _inv; }} }}
    }}
    0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  nat_args = (q[0,0,0,0], cache_kv[0,0,0,0,0], cache_kv_s[0,0,0,0,0], sel_pools[0,0,0],
              *(() if not paged else (block_tables[0,0],)),
              out[0,0,0,0], bid, tid, sp_v, vt_v, UOp.const(0.0, dtypes.half))
  kname = "gfx900_qsa_flash_sparse_prefill_q8" + ("_paged" if paged else "")
  return tok_r[0].store(_g9_nat(src, *nat_args)).end(tid, bid).sink(
    arg=_nat_ki(kname, (0,)))

@functools.cache
def gfx900_qsa_flash_decode_q8(H_kv:int, G:int, D_h:int, N_kv:int, kpool:int, K_pools:int, N_p:int, C:int,
                               dense_only:bool=False, T_pad:int=1,
                               paged:bool=False, batched:bool=False, max_pages:int=4096) -> UOp:
  # Vega 10 Wave64 split-KV decode (T_pad in 1..4) reading split-tensor Q8_0 KV (int8[256] + half[8]).
  # 1 Wave64/WG (zero LDS, zero s_barrier), G_sub=4 Q heads/wave sharing each loaded K/V vector; feeds qsa_flash_combine!
  assert D_h == 256 and 1 <= G <= 16 and 1 <= C <= 64 and 1 <= T_pad <= 6
  assert (not batched) or paged, "gfx900_qsa_flash_decode_q8 batched mode requires paged=True"
  H = H_kv * G
  g_split = G // 4 if (G > 4 and G % 4 == 0) else (2 if (G > 4 and G % 2 == 0) else 1)
  G_sub = G // g_split
  part = _p(0, (1, H, T_pad * C, D_h), dtypes.half)
  stats = _p(1, (1, H, T_pad * C, 2), dtypes.float32)
  q = _p(2, (1, H, T_pad, D_h), dtypes.half)
  cache_kv = _p(3, (2, 1, H_kv, N_kv, D_h), dtypes.int8)
  cache_kv_s = _p(4, (2, 1, H_kv, N_kv, D_h // 32), dtypes.half)
  next_p = 5
  if dense_only:
    sel_pools = None
  else:
    sel_pools = _p(next_p, (1, T_pad, K_pools), dtypes.int32); next_p += 1
  if batched:
    sp_v = None
    positions = _p(next_p, (T_pad,), dtypes.int32); next_p += 1
    block_tables = _p(next_p, (T_pad, max_pages), dtypes.int32); next_p += 1
  else:
    positions = None
    sp_v = _v(next_p, "start_pos"); next_p += 1
    block_tables = _p(next_p, (1, max_pages), dtypes.int32) if paged else None
  bid, tid = UOp.range(T_pad * H_kv * C * g_split, 0, AxisType.GLOBAL), UOp.range(64, 1, AxisType.LOCAL)
  scale_l2 = math.log2(math.e) * (D_h ** -0.5)
  kv_q_u32, kv_i8_u32, kv_s_u16 = D_h // 2, D_h // 4, D_h // 32
  sp_cap = K_pools * kpool
  w64_dot = _g9_w64_sum("_dot", "_l")
  extra_decls: list[str] = []
  nat_extra: list[UOp] = []
  ai = 5
  if not dense_only:
    assert sel_pools is not None
    extra_decls.append(f"const int* _sel = (const int*)(@{ai}@);"); nat_extra.append(sel_pools[0,0,0]); ai += 1
  if batched:
    assert positions is not None and block_tables is not None
    extra_decls.append(f"const int* _positions = (const int*)(@{ai}@);"); nat_extra.append(positions[0]); ai += 1
    extra_decls.append(f"const int* _bt = (const int*)(@{ai}@);"); nat_extra.append(block_tables[0,0]); ai += 1
    bid_i, tid_i, h_i = ai, ai + 1, ai + 2
    nat_tail = (bid, tid, UOp.const(0.0, dtypes.half))
    pos_init = f"""int _bid = (int)(@{bid_i}@), _l = (int)(@{tid_i}@);
    int _gs = _bid % {g_split}, _c = (_bid / {g_split}) % {C}, _rem = _bid / {g_split * C};
    int _h_kv = _rem % {H_kv}, _tok = _rem / {H_kv};
    int _pos = _positions[_tok];
    const int* _bt_row = _bt + (long long)_tok * {max_pages};"""
  else:
    if paged:
      assert block_tables is not None
      extra_decls.append(f"const int* _bt = (const int*)(@{ai}@);"); nat_extra.append(block_tables[0,0]); ai += 1
    bid_i, tid_i, sp_i, h_i = ai, ai + 1, ai + 2, ai + 3
    nat_tail = (bid, tid, sp_v, UOp.const(0.0, dtypes.half))
    bt_row_c = "const int* _bt_row = _bt;" if paged else ""
    pos_init = f"""int _bid = (int)(@{bid_i}@), _l = (int)(@{tid_i}@), _sp = (int)(@{sp_i}@);
    if (_sp < 0) _sp = 0;
    int _gs = _bid % {g_split}, _c = (_bid / {g_split}) % {C}, _rem = _bid / {g_split * C};
    int _h_kv = _rem % {H_kv}, _tok = _rem / {H_kv};
    int _pos = _sp + _tok;
    {bt_row_c}"""
  sel_decl = "\n    ".join(extra_decls)
  if dense_only:
    tot_c = "int _n_tot = (_pos >= 0) ? (_pos + 1) : 0;"
    slot_c = "int _slot = _j;"
  else:
    tot_c = f"""int _n_comp = (_pos >= 0) ? ((_pos + 1) / {kpool}) : 0;
      int _use_sp = _n_comp > {K_pools};
      int _n_tot = (_pos < 0) ? 0 : (_use_sp ? ({sp_cap} + (_pos + 1 - _n_comp * {kpool})) : (_pos + 1));"""
    slot_c = f"""int _slot = _j;
      if (_use_sp) {{
        if (_j < {sp_cap}) {{
          int _pi = _sel[_tok * {K_pools} + _j / {kpool}];
          if (_pi < 0 || _pi >= {N_p}) continue;
          _slot = _pi * {kpool} + (_j % {kpool}); }}
        else {{ _slot = _n_comp * {kpool} + (_j - {sp_cap}); }} }}"""
  if paged:
    slot_c += f"""
      int _lpg = _slot >> 6;
      if (_slot < 0 || _lpg >= {max_pages}) continue;
      _slot = (_bt_row[_lpg] << 6) | (_slot & 63);"""
  src = f"""({{ (void)(@{h_i}@);
    typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
    typedef unsigned int _u2 __attribute__((ext_vector_type(2)));
    unsigned int* _part = (unsigned int*)(@0@);
    float* _stats = (float*)(@1@);
    const unsigned int* _q = (const unsigned int*)(@2@);
    const unsigned int* _kv = (const unsigned int*)(@3@);
    const unsigned short* _kvs = (const unsigned short*)(@4@);
    {sel_decl}
    {pos_init}
    int _h_base = _h_kv * {G} + _gs * {G_sub};
    int _b = _l >> 3;
    const unsigned int* _kbase = _kv + (long long)_h_kv * {N_kv} * {kv_i8_u32};
    const unsigned int* _vbase = _kv + ((long long){H_kv} + _h_kv) * {N_kv} * {kv_i8_u32};
    const unsigned short* _ksbase = _kvs + (long long)_h_kv * {N_kv} * {kv_s_u16};
    const unsigned short* _vsbase = _kvs + ((long long){H_kv} + _h_kv) * {N_kv} * {kv_s_u16};
    _h2 _neg1152 = __builtin_bit_cast(_h2, 0xe480e480u);
    _h2 _q0[{G_sub}], _q1[{G_sub}];
    float _m[{G_sub}], _ls[{G_sub}], _o[{G_sub}][4];
    _Pragma("unroll") for (int _g = 0; _g < {G_sub}; ++_g) {{
      _u2 _qv = *(const _u2*)(_q + ((long long)(_h_base + _g) * {T_pad} + _tok) * {kv_q_u32} + _l * 2);
      unsigned int _qx = _qv.x, _qy = _qv.y;
      _q0[_g] = __builtin_bit_cast(_h2, _qx); _q1[_g] = __builtin_bit_cast(_h2, _qy);
      _m[_g] = -1e30f; _ls[_g] = 0.0f;
      _o[_g][0] = 0.0f; _o[_g][1] = 0.0f; _o[_g][2] = 0.0f; _o[_g][3] = 0.0f; }}
    {tot_c}
    int _per_c = (_n_tot + {C - 1}) / {C};
    int _j_start = _c * _per_c;
    int _j_end = _j_start + _per_c;
    if (_j_end > _n_tot) _j_end = _n_tot;
    for (int _j = _j_start; _j < _j_end; ++_j) {{
      {slot_c}
      if (_slot < 0 || _slot >= {N_kv}) continue;
      unsigned int _km = _kbase[(long long)_slot * {kv_i8_u32} + _l] ^ 0x80808080u;
      unsigned int _vm = _vbase[(long long)_slot * {kv_i8_u32} + _l] ^ 0x80808080u;
      _Float16 _ksh = __builtin_bit_cast(_Float16, _ksbase[(long long)_slot * {kv_s_u16} + _b]);
      float _vsf = (float)__builtin_bit_cast(_Float16, _vsbase[(long long)_slot * {kv_s_u16} + _b]);
      _h2 _ks2 = {{_ksh, _ksh}};
      _h2 _k0 = (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _km, 0x05010500u)) + _neg1152) * _ks2;
      _h2 _k1 = (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _km, 0x05030502u)) + _neg1152) * _ks2;
      _h2 _v0 = __builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _vm, 0x05010500u)) + _neg1152;
      _h2 _v1 = __builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _vm, 0x05030502u)) + _neg1152;
      float _vf0 = (float)_v0[0] * _vsf, _vf1 = (float)_v0[1] * _vsf;
      float _vf2 = (float)_v1[0] * _vsf, _vf3 = (float)_v1[1] * _vsf;
      _Pragma("unroll") for (int _g = 0; _g < {G_sub}; ++_g) {{
        _h2 _da = __builtin_elementwise_fma(_q0[_g], _k0, __builtin_bit_cast(_h2, 0u));
        _da = __builtin_elementwise_fma(_q1[_g], _k1, _da);
        float _dot = (float)_da[0] + (float)_da[1];
        {w64_dot}
        float _sv = _dot * {scale_l2!r}f;
        float _mn = _sv > _m[_g] ? _sv : _m[_g];
        float _al = (_m[_g] > -1e29f) ? __builtin_amdgcn_exp2f(_m[_g] - _mn) : 0.0f;
        float _pv = __builtin_amdgcn_exp2f(_sv - _mn);
        _ls[_g] = _ls[_g] * _al + _pv; _m[_g] = _mn;
        _o[_g][0] = __builtin_fmaf(_pv, _vf0, _o[_g][0] * _al);
        _o[_g][1] = __builtin_fmaf(_pv, _vf1, _o[_g][1] * _al);
        _o[_g][2] = __builtin_fmaf(_pv, _vf2, _o[_g][2] * _al);
        _o[_g][3] = __builtin_fmaf(_pv, _vf3, _o[_g][3] * _al); }} }}
    _Pragma("unroll") for (int _g = 0; _g < {G_sub}; ++_g) {{
      int _h = _h_base + _g;
      float _inv = _ls[_g] > 0.0f ? (1.0f / _ls[_g]) : 0.0f;
      unsigned int _p0 = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_o[_g][0] * _inv, _o[_g][1] * _inv));
      unsigned int _p1 = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_o[_g][2] * _inv, _o[_g][3] * _inv));
      *(_u2*)(_part + ((long long)_h * {T_pad * C} + _tok * {C} + _c) * {kv_q_u32} + _l * 2) = (_u2){{_p0, _p1}};
      if (_l == 0) {{
        _stats[((long long)_h * {T_pad * C} + _tok * {C} + _c) * 2 + 0] = _m[_g];
        _stats[((long long)_h * {T_pad * C} + _tok * {C} + _c) * 2 + 1] = _ls[_g]; }} }}
    0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  nat_args = (part[0,0,0,0], stats[0,0,0,0], q[0,0,0,0], cache_kv[0,0,0,0,0], cache_kv_s[0,0,0,0,0],
              *nat_extra, *nat_tail)
  kname = ("gfx900_qsa_flash_decode_q8" if T_pad == 1 else f"gfx900_qsa_flash_decode_q8_t{T_pad}") + (
    "_paged_b" if batched else "_paged" if paged else "")
  return tok_r[0].store(_g9_nat(src, *nat_args)).end(tid, bid).sink(
    arg=_nat_ki(kname, (0, 1)))


@functools.cache
def gfx900_hc_inject_q8(C:int, K:int, R:int, T_pad:int, raw_bytes:int) -> UOp:
  # Vega 10 Wave64 FP16-input Q8_0 mHC inject projection (C=4, K%256==0): reads FP16 xn directly (zero FP16->FP32 cast!),
  # computes all 4 inject outputs per token in 1 pass over K with v_pk_fma_f16 + v_mad_mix_f32 (47 VGPRs, 64B LDS, 5 WGs/CU, 0 spills).
  assert C == 4 and K % 256 == 0 and T_pad >= 1
  n_blk = K // 32
  out = _p(0, (1, T_pad, C), dtypes.float32)
  raw = _p(1, (raw_bytes,), dtypes.uint8)
  xn = _p(2, (1, T_pad, K), dtypes.half)
  vt_v = _vtok(T_pad, 3)
  bid, tid = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(256, 1, AxisType.LOCAL)
  w64_red = _g9_w64_sum("_v", "_l")
  src = f"""({{
    typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
    typedef unsigned int _u4 __attribute__((ext_vector_type(4), aligned(2)));
    typedef unsigned int _u4a __attribute__((ext_vector_type(4), aligned(16)));
    const unsigned short* _raw = (const unsigned short*)(@0@);
    const unsigned int* _xn = (const unsigned int*)(@1@);
    float* _out = (float*)(@2@);
    int _bid = (int)(@3@), _tid = (int)(@4@), _vtok = (int)(@5@);
    if (_bid < _vtok) {{
      int _w = _tid >> 6, _l = _tid & 63;
      __attribute__((shared)) float _red[4][4];
      _h2 _sc = __builtin_bit_cast(_h2, 0x20002000u), _bi = __builtin_bit_cast(_h2, 0xc880c880u);
      float _acc[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
      const unsigned int* _xrow = _xn + (long long)_bid * {K // 2};
      for (int _b = _tid; _b < {n_blk}; _b += 256) {{
        _u4a _xv0 = *(const _u4a*)(_xrow + _b * 16 + 0);
        _u4a _xv1 = *(const _u4a*)(_xrow + _b * 16 + 4);
        _u4a _xv2 = *(const _u4a*)(_xrow + _b * 16 + 8);
        _u4a _xv3 = *(const _u4a*)(_xrow + _b * 16 + 12);
        unsigned int _xu[16] = {{ _xv0.x, _xv0.y, _xv0.z, _xv0.w, _xv1.x, _xv1.y, _xv1.z, _xv1.w,
                                  _xv2.x, _xv2.y, _xv2.z, _xv2.w, _xv3.x, _xv3.y, _xv3.z, _xv3.w }};
        _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) {{
          const unsigned short* _rp = _raw + ((long long)({R} + _c) * {n_blk} + _b) * 17;
          float _df = (float)__builtin_bit_cast(_Float16, _rp[0]) * 128.0f;
          _u4 _w0 = *(const _u4*)(_rp + 1);
          _u4 _w1 = *(const _u4*)(_rp + 9);
          unsigned int _ws[8] = {{ _w0.x ^ 0x80808080u, _w0.y ^ 0x80808080u, _w0.z ^ 0x80808080u, _w0.w ^ 0x80808080u,
                                   _w1.x ^ 0x80808080u, _w1.y ^ 0x80808080u, _w1.z ^ 0x80808080u, _w1.w ^ 0x80808080u }};
          _h2 _ha = __builtin_bit_cast(_h2, 0u);
          _Pragma("unroll") for (int _j = 0; _j < 8; ++_j) {{
            _h2 _qlo = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _ws[_j], 0x05010500u)), _sc, _bi);
            _h2 _qhi = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _ws[_j], 0x05030502u)), _sc, _bi);
            _ha = __builtin_elementwise_fma(_qlo, __builtin_bit_cast(_h2, _xu[_j*2+0]), _ha);
            _ha = __builtin_elementwise_fma(_qhi, __builtin_bit_cast(_h2, _xu[_j*2+1]), _ha); }}
          unsigned int _hu = __builtin_bit_cast(unsigned int, _ha);
          asm("v_mad_mix_f32 %0, %1, %2, %0 op_sel_hi:[1,0,0]" : "+v"(_acc[_c]) : "v"(_hu), "v"(_df));
          asm("v_mad_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(_acc[_c]) : "v"(_hu), "v"(_df)); }} }}
      _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) {{
        float _v = _acc[_c];
        {w64_red}
        if (_l == 0) _red[_w][_c] = _v; }}
      __builtin_amdgcn_s_barrier();
      if (_tid < 4) _out[(long long)_bid * 4 + _tid] = _red[0][_tid] + _red[1][_tid] + _red[2][_tid] + _red[3][_tid];
    }} else if (_tid < 4) {{
      _out[(long long)_bid * 4 + _tid] = 0.0f;
    }}
    0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  return tok_r[0].store(_g9_nat(src, raw[0], xn[0,0,0], out[0,0,0], bid, tid, vt_v, UOp.const(0.0, dtypes.half))).end(tid, bid).sink(
    arg=_nat_ki("gfx900_hc_inject_q8", (0,)))

@functools.cache
def gfx900_gdn_chunked(H_k:int, H_v:int, D_k:int, D_v:int, T_pad:int) -> UOp:
  # Vega 10 Prefill v4 Wave64 Chunked-WY (C=16) Gated Delta Net in full FP32:
  # Splits D_v into V_TILE=32 WGs/head (H_v=32, D_v=128 -> 128 WGs = 2 WGs/CU across 64 CUs), 256 threads/WG.
  # Keeps state S resident in 16 FP32 VGPRs/thread across all chunks (16x fewer state updates vs scalar recurrence),
  # 100%-utilized 120+136=256 triangular Gram pass, parallel 16-col triangular solve, 5 barriers/chunk, 0 spills!
  assert D_k == 128 and D_v % 32 == 0 and T_pad >= 32 and T_pad % 16 == 0 and H_v % H_k == 0
  v_wgs = D_v // 32
  core = _p(0, (1, H_v, T_pad, D_v), dtypes.float32)
  state = _p(1, (1, H_v, D_v, D_k), dtypes.float32)
  q = _p(2, (1, H_k, T_pad, D_k), dtypes.float32)
  k = _p(3, (1, H_k, T_pad, D_k), dtypes.float32)
  v = _p(4, (1, H_v, T_pad, D_v), dtypes.float32)
  beta = _p(5, (1, H_v, T_pad), dtypes.float32)
  alpha = _p(6, (1, H_v, T_pad, 1), dtypes.float32)
  sp_v, vt_v = _v(7, "start_pos"), _vtok(T_pad, 8)
  bid, tid = UOp.range(H_v * v_wgs, 0, AxisType.GLOBAL), UOp.range(256, 1, AxisType.LOCAL)
  src = f"""({{
    typedef float _f4 __attribute__((ext_vector_type(4)));
    float* _core = (float*)(@0@); float* _state = (float*)(@1@);
    const float* _q = (const float*)(@2@); const float* _k = (const float*)(@3@);
    const float* _v = (const float*)(@4@); const float* _beta = (const float*)(@5@);
    const float* _alpha = (const float*)(@6@);
    int _sp = (int)(@7@), _vtok = (int)(@8@);
    int _bid = (int)(@9@), _tid = (int)(@10@);
    int _ntok = _vtok; if (_ntok > {T_pad}) _ntok = {T_pad}; if (_ntok < 1) _ntok = 1;
    int _nch = (_ntok + 15) >> 4;
    int _hv = _bid / {v_wgs}, _vwg = _bid % {v_wgs};
    int _hk = _hv % {H_k}, _v0 = _vwg * 32;
    int _vr = _tid >> 3, _kg = _tid & 7;
    __attribute__((shared)) float _kl[16][132];
    __attribute__((shared)) float _ql[16][132];
    __attribute__((shared)) float _Al[16][16];
    __attribute__((shared)) float _Pl[16][16];
    __attribute__((shared)) float _Tl[16][16];
    __attribute__((shared)) float _yl[32][16];
    __attribute__((shared)) float _qsl[32][16];
    __attribute__((shared)) float _vl[16][32];
    __attribute__((shared)) float _ddl[16][32];
    __attribute__((shared)) float _Ll[16];
    __attribute__((shared)) float _gl[16];
    __attribute__((shared)) float _bl[16];
    float _s[16];
    long long _st_off = ((long long)_hv * {D_v} + (_v0 + _vr)) * {D_k};
    if (_sp == 0) {{
      _Pragma("unroll") for (int _i = 0; _i < 16; ++_i) _s[_i] = 0.0f;
    }} else {{
      _Pragma("unroll") for (int _q4 = 0; _q4 < 4; ++_q4) {{
        _f4 _sv = *(const _f4*)(_state + _st_off + _q4 * 32 + _kg * 4);
        _s[_q4*4+0] = _sv.x; _s[_q4*4+1] = _sv.y; _s[_q4*4+2] = _sv.z; _s[_q4*4+3] = _sv.w; }}
    }}
    long long _qk_base = (long long)_hk * {T_pad * D_k};
    long long _v_base = (long long)_hv * {T_pad * D_v};
    long long _ba_base = (long long)_hv * {T_pad};
    int _k_row = _tid >> 4, _k_c4 = (_tid & 15) * 4;
    int _v_row = _tid >> 5, _v_col = _tid & 31;
    int _g_r0 = _tid >> 4, _g_c0 = _tid & 15;
    int _is_p = (_g_c0 <= _g_r0);
    int _gr = _is_p ? _g_r0 : (15 - _g_r0);
    int _gc = _is_p ? _g_c0 : (15 - _g_c0);
    int _c0 = _kg * 2, _c1 = _kg * 2 + 1;
    _Pragma("unroll 1") for (int _ch = 0; _ch < _nch; ++_ch) {{
      int _t0 = _ch * 16;
      int _tk = _t0 + _k_row;
      if (_tk < _ntok) {{
        const float* _kp = _k + _qk_base + (long long)_tk * {D_k} + _k_c4;
        const float* _qp = _q + _qk_base + (long long)_tk * {D_k} + _k_c4;
        _f4 _kv0 = *(const _f4*)(_kp); _f4 _kv1 = *(const _f4*)(_kp + 64);
        _f4 _qv0 = *(const _f4*)(_qp); _f4 _qv1 = *(const _f4*)(_qp + 64);
        _kl[_k_row][_k_c4+0] = _kv0.x; _kl[_k_row][_k_c4+1] = _kv0.y; _kl[_k_row][_k_c4+2] = _kv0.z; _kl[_k_row][_k_c4+3] = _kv0.w;
        _kl[_k_row][_k_c4+64] = _kv1.x; _kl[_k_row][_k_c4+65] = _kv1.y; _kl[_k_row][_k_c4+66] = _kv1.z; _kl[_k_row][_k_c4+67] = _kv1.w;
        _ql[_k_row][_k_c4+0] = _qv0.x; _ql[_k_row][_k_c4+1] = _qv0.y; _ql[_k_row][_k_c4+2] = _qv0.z; _ql[_k_row][_k_c4+3] = _qv0.w;
        _ql[_k_row][_k_c4+64] = _qv1.x; _ql[_k_row][_k_c4+65] = _qv1.y; _ql[_k_row][_k_c4+66] = _qv1.z; _ql[_k_row][_k_c4+67] = _qv1.w;
      }} else {{
        _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
          _kl[_k_row][_k_c4+_j] = 0.0f; _kl[_k_row][_k_c4+64+_j] = 0.0f;
          _ql[_k_row][_k_c4+_j] = 0.0f; _ql[_k_row][_k_c4+64+_j] = 0.0f; }}
      }}
      _vl[_v_row][_v_col] = (_t0 + _v_row < _ntok) ? _v[_v_base + (long long)(_t0 + _v_row) * {D_v} + _v0 + _v_col] : 0.0f;
      _vl[_v_row + 8][_v_col] = (_t0 + _v_row + 8 < _ntok) ? _v[_v_base + (long long)(_t0 + _v_row + 8) * {D_v} + _v0 + _v_col] : 0.0f;
      if (_tid < 16) {{
        int _ta = _t0 + _tid;
        float _av = (_ta < _ntok) ? _alpha[_ba_base + _ta] : 1.0f;
        float _bv = (_ta < _ntok) ? _beta[_ba_base + _ta] : 0.0f;
        if (_av < 1e-30f) _av = 1e-30f;
        float _la = __builtin_amdgcn_logf(_av);
        _Pragma("unroll") for (int _sh = 1; _sh < 16; _sh <<= 1) {{
          int _src_l = (_tid >= _sh) ? (_tid - _sh) : 0;
          int _pv, _pa = _src_l << 2, _ps = __builtin_bit_cast(int, _la);
          __asm__ volatile("ds_bpermute_b32 %0, %1, %2\\n\\ts_waitcnt lgkmcnt(0)" : "=v"(_pv) : "v"(_pa), "v"(_ps));
          if (_tid >= _sh) _la += __builtin_bit_cast(float, _pv); }}
        _Ll[_tid] = _la;
        _gl[_tid] = __builtin_amdgcn_exp2f(_la);
        _bl[_tid] = _bv; }}
      _Al[_g_r0][_g_c0] = 0.0f;
      _Pl[_g_r0][_g_c0] = 0.0f;
      _Tl[_g_r0][_g_c0] = (_g_r0 == _g_c0) ? 1.0f : 0.0f;
      __builtin_amdgcn_s_barrier();
      {{
        float _dot = 0.0f;
        const float* _lhs = _is_p ? _ql[_gr] : _kl[_gr];
        const float* _rhs = _kl[_gc];
        _Pragma("unroll 4") for (int _d = 0; _d < 128; _d += 4) {{
          _dot = __builtin_fmaf(_lhs[_d+0], _rhs[_d+0], _dot);
          _dot = __builtin_fmaf(_lhs[_d+1], _rhs[_d+1], _dot);
          _dot = __builtin_fmaf(_lhs[_d+2], _rhs[_d+2], _dot);
          _dot = __builtin_fmaf(_lhs[_d+3], _rhs[_d+3], _dot); }}
        float _ld = _Ll[_gr] - _Ll[_gc]; if (_ld > 0.0f) _ld = 0.0f;
        float _grat = __builtin_amdgcn_exp2f(_ld);
        if (_is_p) _Pl[_gr][_gc] = _grat * _dot;
        else _Al[_gr][_gc] = _bl[_gr] * _grat * _dot;
      }}
      _Pragma("unroll 1") for (int _c = 0; _c < 16; ++_c) {{
        float _ks = 0.0f, _qs = 0.0f;
        _Pragma("unroll") for (int _q4 = 0; _q4 < 4; ++_q4) {{
          int _ko = _q4 * 32 + _kg * 4;
          _ks = __builtin_fmaf(_s[_q4*4+0], _kl[_c][_ko+0], _ks);
          _ks = __builtin_fmaf(_s[_q4*4+1], _kl[_c][_ko+1], _ks);
          _ks = __builtin_fmaf(_s[_q4*4+2], _kl[_c][_ko+2], _ks);
          _ks = __builtin_fmaf(_s[_q4*4+3], _kl[_c][_ko+3], _ks);
          _qs = __builtin_fmaf(_s[_q4*4+0], _ql[_c][_ko+0], _qs);
          _qs = __builtin_fmaf(_s[_q4*4+1], _ql[_c][_ko+1], _qs);
          _qs = __builtin_fmaf(_s[_q4*4+2], _ql[_c][_ko+2], _qs);
          _qs = __builtin_fmaf(_s[_q4*4+3], _ql[_c][_ko+3], _qs); }}
        _ks += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _ks), 0x101f));
        _ks += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _ks), 0x081f));
        _ks += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _ks), 0x041f));
        _qs += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _qs), 0x101f));
        _qs += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _qs), 0x081f));
        _qs += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _qs), 0x041f));
        if (_kg == 0) {{
          _yl[_vr][_c] = _bl[_c] * (_vl[_c][_vr] - _gl[_c] * _ks);
          _qsl[_vr][_c] = _gl[_c] * _qs; }} }}
      __builtin_amdgcn_s_barrier();
      if (_tid < 16) {{
        int _col = _tid;
        _Pragma("unroll 1") for (int _row = _col + 1; _row < 16; ++_row) {{
          float _sm = 0.0f;
          _Pragma("unroll 1") for (int _p = _col; _p < _row; ++_p) _sm = __builtin_fmaf(_Al[_row][_p], _Tl[_p][_col], _sm);
          _Tl[_row][_col] = -_sm; }} }}
      __builtin_amdgcn_s_barrier();
      float _d0 = 0.0f, _d1 = 0.0f;
      _Pragma("unroll") for (int _j = 0; _j < 16; ++_j) {{
        float _yj = _yl[_vr][_j];
        _d0 = __builtin_fmaf(_Tl[_c0][_j], _yj, _d0);
        _d1 = __builtin_fmaf(_Tl[_c1][_j], _yj, _d1); }}
      _vl[_c0][_vr] = _d0;
      _vl[_c1][_vr] = _d1;
      float _gt0 = _Ll[15] - _Ll[_c0]; if (_gt0 > 0.0f) _gt0 = 0.0f;
      float _gt1 = _Ll[15] - _Ll[_c1]; if (_gt1 > 0.0f) _gt1 = 0.0f;
      _ddl[_c0][_vr] = __builtin_amdgcn_exp2f(_gt0) * _d0;
      _ddl[_c1][_vr] = __builtin_amdgcn_exp2f(_gt1) * _d1;
      __builtin_amdgcn_s_barrier();
      float _o0 = _qsl[_vr][_c0], _o1 = _qsl[_vr][_c1];
      _Pragma("unroll") for (int _j = 0; _j < 16; ++_j) {{
        float _dj = _vl[_j][_vr];
        _o0 = __builtin_fmaf(_Pl[_c0][_j], _dj, _o0);
        _o1 = __builtin_fmaf(_Pl[_c1][_j], _dj, _o1); }}
      if (_t0 + _c0 < _ntok) _core[_v_base + (long long)(_t0 + _c0) * {D_v} + _v0 + _vr] = _o0;
      if (_t0 + _c1 < _ntok) _core[_v_base + (long long)(_t0 + _c1) * {D_v} + _v0 + _vr] = _o1;
      float _glast = _gl[15];
      _Pragma("unroll") for (int _i = 0; _i < 16; ++_i) _s[_i] *= _glast;
      _Pragma("unroll 1") for (int _c = 0; _c < 16; ++_c) {{
        float _ddv = _ddl[_c][_vr];
        _Pragma("unroll") for (int _q4 = 0; _q4 < 4; ++_q4) {{
          int _ko = _q4 * 32 + _kg * 4;
          _s[_q4*4+0] = __builtin_fmaf(_ddv, _kl[_c][_ko+0], _s[_q4*4+0]);
          _s[_q4*4+1] = __builtin_fmaf(_ddv, _kl[_c][_ko+1], _s[_q4*4+1]);
          _s[_q4*4+2] = __builtin_fmaf(_ddv, _kl[_c][_ko+2], _s[_q4*4+2]);
          _s[_q4*4+3] = __builtin_fmaf(_ddv, _kl[_c][_ko+3], _s[_q4*4+3]); }} }}
      __builtin_amdgcn_s_barrier(); }}
    _Pragma("unroll") for (int _q4 = 0; _q4 < 4; ++_q4) {{
      *(_f4*)(_state + _st_off + _q4 * 32 + _kg * 4) = (_f4){{_s[_q4*4+0], _s[_q4*4+1], _s[_q4*4+2], _s[_q4*4+3]}}; }}
    0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  return tok_r[0].store(_g9_nat(src, core[0,0,0,0], state[0,0,0,0], q[0,0,0,0], k[0,0,0,0], v[0,0,0,0], beta[0,0,0], alpha[0,0,0,0],
                                sp_v, vt_v, bid, tid)).end(tid, bid).sink(
    arg=_nat_ki("gfx900_gdn_chunked", (0, 1)))

@functools.cache
def gfx900_gdn_chunked_fp16(H_k:int, H_v:int, D_k:int, D_v:int, T_pad:int) -> UOp:
  # Vega 10 Prefill v5 Packed-FP16 Wave64 Chunked-WY (C=16, V_TILE=32, D_k=128) Gated Delta Net:
  # - Stages Q, K, and S_reg into XOR-swizzled FP16 uint4 LDS (ds_write_b128/ds_read_b128, 0% bank conflicts).
  # - Runs ALL FOUR D=128 GEMMs (K@K^T, Q@K^T, Q@S^T, K@S^T) in parallel across 4 Wave64s with v_pk_fma_f16 (2x VALU, 0 reductions).
  # - Keeps A, P, (I+A)^-1 (1-pass 4-rows/wave64 v_readlane_b32), U, sol, out, and state S_reg (v_mad_mix_f32) in full FP32!
  # - 22.9 KiB LDS (2 WGs/CU across 64 CUs = 128 WGs), 0 B spills, 0 flat ops.
  assert D_k == 128 and D_v % 32 == 0 and T_pad >= 32 and T_pad % 16 == 0 and H_v % H_k == 0
  v_wgs = D_v // 32
  core = _p(0, (1, H_v, T_pad, D_v), dtypes.float32)
  state = _p(1, (1, H_v, D_v, D_k), dtypes.float32)
  q = _p(2, (1, H_k, T_pad, D_k), dtypes.float32)
  k = _p(3, (1, H_k, T_pad, D_k), dtypes.float32)
  v = _p(4, (1, H_v, T_pad, D_v), dtypes.float32)
  beta = _p(5, (1, H_v, T_pad), dtypes.float32)
  alpha = _p(6, (1, H_v, T_pad, 1), dtypes.float32)
  sp_v, vt_v = _v(7, "start_pos"), _vtok(T_pad, 8)
  bid, tid = UOp.range(H_v * v_wgs, 0, AxisType.GLOBAL), UOp.range(256, 1, AxisType.LOCAL)
  src = f"""({{
    typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
    typedef float _f4 __attribute__((ext_vector_type(4)));
    typedef unsigned int _u4 __attribute__((ext_vector_type(4)));
    float* __restrict__ _core = (float*)(@0@); float* __restrict__ _state = (float*)(@1@);
    const float* __restrict__ _q = (const float*)(@2@); const float* __restrict__ _k = (const float*)(@3@);
    const float* __restrict__ _v = (const float*)(@4@); const float* __restrict__ _beta = (const float*)(@5@);
    const float* __restrict__ _alpha = (const float*)(@6@);
    int _sp = (int)(@7@), _vtok = (int)(@8@);
    int _bid = (int)(@9@), _tid = (int)(@10@);
    int _ntok = _vtok; if (_ntok > {T_pad}) _ntok = {T_pad}; if (_ntok < 1) _ntok = 1;
    int _nch = (_ntok + 15) >> 4;
    int _hv = _bid / {v_wgs}, _vwg = _bid % {v_wgs};
    int _hk = _hv % {H_k}, _v0 = _vwg * 32;
    int _w = _tid >> 6, _l = _tid & 63;
    int _tv0 = _tid >> 4, _tk8 = _tid & 15;
    int _td = _tk8 * 8;
    __attribute__((shared)) _u4 _lq[16][16];
    __attribute__((shared)) _u4 _lk[16][16];
    __attribute__((shared)) union {{
      _u4 S[32][16];
      struct {{ float inv[16 * 17]; float sol[16 * 33]; }} post;
    }} _sh1;
    __attribute__((shared)) float _sA[16 * 17];
    __attribute__((shared)) float _sP[16 * 17];
    __attribute__((shared)) float _sU[16 * 33];
    __attribute__((shared)) float _sQS[16 * 33];
    __attribute__((shared)) float _sL[16];
    __attribute__((shared)) float _sB[16];
    float _s[16];
    long long _st_off0 = ((long long)_hv * {D_v} + (_v0 + _tv0)) * {D_k} + _td;
    long long _st_off1 = _st_off0 + 16LL * {D_k};
    if (_sp == 0) {{
      _Pragma("unroll") for (int _i = 0; _i < 16; ++_i) _s[_i] = 0.0f;
    }} else {{
      _f4 _sv0 = *(const _f4*)(_state + _st_off0);
      _f4 _sv1 = *(const _f4*)(_state + _st_off0 + 4);
      _f4 _sv2 = *(const _f4*)(_state + _st_off1);
      _f4 _sv3 = *(const _f4*)(_state + _st_off1 + 4);
      _s[0] = _sv0.x; _s[1] = _sv0.y; _s[2] = _sv0.z; _s[3] = _sv0.w;
      _s[4] = _sv1.x; _s[5] = _sv1.y; _s[6] = _sv1.z; _s[7] = _sv1.w;
      _s[8] = _sv2.x; _s[9] = _sv2.y; _s[10] = _sv2.z; _s[11] = _sv2.w;
      _s[12] = _sv3.x; _s[13] = _sv3.y; _s[14] = _sv3.z; _s[15] = _sv3.w;
    }}
    long long _qk_base = (long long)_hk * {T_pad * D_k};
    long long _v_base = (long long)_hv * {T_pad * D_v} + _v0;
    long long _ba_base = (long long)_hv * {T_pad};
    _Pragma("unroll 1") for (int _ch = 0; _ch < _nch; ++_ch) {{
      int _t0 = _ch * 16;
      int _valid = _ntok - _t0; if (_valid > 16) _valid = 16;
      {{
        int _t = _tv0, _k8 = _tk8;
        _u4 _uq = {{0u, 0u, 0u, 0u}}, _uk = {{0u, 0u, 0u, 0u}};
        if (_t < _valid) {{
          long long _off = _qk_base + (long long)(_t0 + _t) * {D_k} + _k8 * 8;
          _f4 _q0 = *(const _f4*)(_q + _off), _q1 = *(const _f4*)(_q + _off + 4);
          _f4 _k0 = *(const _f4*)(_k + _off), _k1 = *(const _f4*)(_k + _off + 4);
          _uq = (_u4){{
            __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_q0.x, _q0.y)),
            __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_q0.z, _q0.w)),
            __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_q1.x, _q1.y)),
            __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_q1.z, _q1.w)) }};
          _uk = (_u4){{
            __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_k0.x, _k0.y)),
            __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_k0.z, _k0.w)),
            __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_k1.x, _k1.y)),
            __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_k1.z, _k1.w)) }};
        }}
        _lq[_t][_k8 ^ _t] = _uq;
        _lk[_t][_k8 ^ _t] = _uk;
      }}
      _sh1.S[_tv0][_tk8 ^ _tv0] = (_u4){{
        __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_s[0], _s[1])),
        __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_s[2], _s[3])),
        __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_s[4], _s[5])),
        __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_s[6], _s[7])) }};
      _sh1.S[_tv0 + 16][_tk8 ^ _tv0] = (_u4){{
        __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_s[8], _s[9])),
        __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_s[10], _s[11])),
        __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_s[12], _s[13])),
        __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_s[14], _s[15])) }};
      if (_tid < 16) {{
        float _av = (_tid < _valid) ? _alpha[_ba_base + _t0 + _tid] : 1.0f;
        float _bv = (_tid < _valid) ? _beta[_ba_base + _t0 + _tid] : 0.0f;
        if (_av < 1e-30f) _av = 1e-30f;
        float _la = __builtin_amdgcn_logf(_av);
        _Pragma("unroll") for (int _sh = 1; _sh < 16; _sh <<= 1) {{
          int _src_l = (_tid >= _sh) ? (_tid - _sh) : 0;
          int _pv, _pa = _src_l << 2, _ps = __builtin_bit_cast(int, _la);
          __asm__ volatile("ds_bpermute_b32 %0, %1, %2\\n\\ts_waitcnt lgkmcnt(0)" : "=v"(_pv) : "v"(_pa), "v"(_ps));
          if (_tid >= _sh) _la += __builtin_bit_cast(float, _pv); }}
        _sL[_tid] = _la;
        _sB[_tid] = _bv; }}
      __builtin_amdgcn_s_barrier();
      {{
        int _r0 = (_l >> 3) * 2;
        int _c0 = (_l & 7) * ((_w < 2) ? 2 : 4);
        int _r0m = _r0 & 15, _r1m = (_r0 + 1) & 15;
        if (_w < 2) {{
          int _c0m = _c0 & 15, _c1m = (_c0 + 1) & 15;
          _h2 _h00 = __builtin_bit_cast(_h2, 0u), _h01 = _h00, _h10 = _h00, _h11 = _h00;
          if (_c0 <= _r0) {{
            _Pragma("unroll 2") for (int _k8 = 0; _k8 < 16; ++_k8) {{
              _u4 _a0 = (_w == 0) ? _lk[_r0][_k8 ^ _r0m] : _lq[_r0][_k8 ^ _r0m];
              _u4 _a1 = (_w == 0) ? _lk[_r0 + 1][_k8 ^ _r1m] : _lq[_r0 + 1][_k8 ^ _r1m];
              _u4 _b0 = _lk[_c0][_k8 ^ _c0m];
              _u4 _b1 = _lk[_c0 + 1][_k8 ^ _c1m];
              unsigned int _a0x = _a0.x, _a0y = _a0.y, _a0z = _a0.z, _a0w = _a0.w;
              unsigned int _a1x = _a1.x, _a1y = _a1.y, _a1z = _a1.z, _a1w = _a1.w;
              unsigned int _b0x = _b0.x, _b0y = _b0.y, _b0z = _b0.z, _b0w = _b0.w;
              unsigned int _b1x = _b1.x, _b1y = _b1.y, _b1z = _b1.z, _b1w = _b1.w;
              _h00 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _a0x), __builtin_bit_cast(_h2, _b0x), _h00);
              _h00 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _a0y), __builtin_bit_cast(_h2, _b0y), _h00);
              _h00 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _a0z), __builtin_bit_cast(_h2, _b0z), _h00);
              _h00 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _a0w), __builtin_bit_cast(_h2, _b0w), _h00);
              _h01 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _a0x), __builtin_bit_cast(_h2, _b1x), _h01);
              _h01 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _a0y), __builtin_bit_cast(_h2, _b1y), _h01);
              _h01 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _a0z), __builtin_bit_cast(_h2, _b1z), _h01);
              _h01 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _a0w), __builtin_bit_cast(_h2, _b1w), _h01);
              _h10 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _a1x), __builtin_bit_cast(_h2, _b0x), _h10);
              _h10 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _a1y), __builtin_bit_cast(_h2, _b0y), _h10);
              _h10 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _a1z), __builtin_bit_cast(_h2, _b0z), _h10);
              _h10 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _a1w), __builtin_bit_cast(_h2, _b0w), _h10);
              _h11 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _a1x), __builtin_bit_cast(_h2, _b1x), _h11);
              _h11 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _a1y), __builtin_bit_cast(_h2, _b1y), _h11);
              _h11 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _a1z), __builtin_bit_cast(_h2, _b1z), _h11);
              _h11 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _a1w), __builtin_bit_cast(_h2, _b1w), _h11);
            }}
          }}
          float _res[2][2] = {{
            {{ (float)_h00[0] + (float)_h00[1], (float)_h01[0] + (float)_h01[1] }},
            {{ (float)_h10[0] + (float)_h10[1], (float)_h11[0] + (float)_h11[1] }}
          }};
          if (_w == 0) {{
            _Pragma("unroll") for (int _dr = 0; _dr < 2; ++_dr) {{
              int _r = _r0 + _dr; float _pr = _sL[_r], _br = _sB[_r];
              _Pragma("unroll") for (int _dc = 0; _dc < 2; ++_dc) {{
                int _c = _c0 + _dc;
                float _ld = _pr - _sL[_c]; if (_ld > 0.0f) _ld = 0.0f;
                _sA[_r * 17 + _c] = (_r < _valid && _c < _r) ? (_res[_dr][_dc] * __builtin_amdgcn_exp2f(_ld) * _br) : 0.0f; }} }}
          }} else {{
            _Pragma("unroll") for (int _dr = 0; _dr < 2; ++_dr) {{
              int _r = _r0 + _dr; float _pr = _sL[_r];
              _Pragma("unroll") for (int _dc = 0; _dc < 2; ++_dc) {{
                int _c = _c0 + _dc;
                float _ld = _pr - _sL[_c]; if (_ld > 0.0f) _ld = 0.0f;
                _sP[_r * 17 + _c] = (_r < _valid && _c <= _r) ? (_res[_dr][_dc] * __builtin_amdgcn_exp2f(_ld)) : 0.0f; }} }}
          }}
        }} else {{
          int _c0m = _c0 & 15, _c1m = (_c0 + 1) & 15, _c2m = (_c0 + 2) & 15, _c3m = (_c0 + 3) & 15;
          _h2 _hh[2][4];
          _Pragma("unroll") for (int _i = 0; _i < 2; ++_i)
            _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) _hh[_i][_j] = __builtin_bit_cast(_h2, 0u);
          _Pragma("unroll 2") for (int _k8 = 0; _k8 < 16; ++_k8) {{
            _u4 _a0 = (_w == 2) ? _lq[_r0][_k8 ^ _r0m] : _lk[_r0][_k8 ^ _r0m];
            _u4 _a1 = (_w == 2) ? _lq[_r0 + 1][_k8 ^ _r1m] : _lk[_r0 + 1][_k8 ^ _r1m];
            _u4 _b0 = _sh1.S[_c0    ][_k8 ^ _c0m];
            _u4 _b1 = _sh1.S[_c0 + 1][_k8 ^ _c1m];
            _u4 _b2 = _sh1.S[_c0 + 2][_k8 ^ _c2m];
            _u4 _b3 = _sh1.S[_c0 + 3][_k8 ^ _c3m];
            unsigned int _a0v[4] = {{ _a0.x, _a0.y, _a0.z, _a0.w }};
            unsigned int _a1v[4] = {{ _a1.x, _a1.y, _a1.z, _a1.w }};
            unsigned int _b0v[4] = {{ _b0.x, _b0.y, _b0.z, _b0.w }};
            unsigned int _b1v[4] = {{ _b1.x, _b1.y, _b1.z, _b1.w }};
            unsigned int _b2v[4] = {{ _b2.x, _b2.y, _b2.z, _b2.w }};
            unsigned int _b3v[4] = {{ _b3.x, _b3.y, _b3.z, _b3.w }};
            _Pragma("unroll") for (int _q = 0; _q < 4; ++_q) {{
              _h2 _ha0 = __builtin_bit_cast(_h2, _a0v[_q]), _ha1 = __builtin_bit_cast(_h2, _a1v[_q]);
              _h2 _hb0 = __builtin_bit_cast(_h2, _b0v[_q]), _hb1 = __builtin_bit_cast(_h2, _b1v[_q]);
              _h2 _hb2 = __builtin_bit_cast(_h2, _b2v[_q]), _hb3 = __builtin_bit_cast(_h2, _b3v[_q]);
              _hh[0][0] = __builtin_elementwise_fma(_ha0, _hb0, _hh[0][0]);
              _hh[0][1] = __builtin_elementwise_fma(_ha0, _hb1, _hh[0][1]);
              _hh[0][2] = __builtin_elementwise_fma(_ha0, _hb2, _hh[0][2]);
              _hh[0][3] = __builtin_elementwise_fma(_ha0, _hb3, _hh[0][3]);
              _hh[1][0] = __builtin_elementwise_fma(_ha1, _hb0, _hh[1][0]);
              _hh[1][1] = __builtin_elementwise_fma(_ha1, _hb1, _hh[1][1]);
              _hh[1][2] = __builtin_elementwise_fma(_ha1, _hb2, _hh[1][2]);
              _hh[1][3] = __builtin_elementwise_fma(_ha1, _hb3, _hh[1][3]); }}
          }}
          if (_w == 2) {{
            _Pragma("unroll") for (int _dr = 0; _dr < 2; ++_dr) {{
              int _r = _r0 + _dr;
              float _dec = __builtin_amdgcn_exp2f(_sL[_r]);
              _sQS[_r * 33 + _c0 + 0] = _dec * ((float)_hh[_dr][0][0] + (float)_hh[_dr][0][1]);
              _sQS[_r * 33 + _c0 + 1] = _dec * ((float)_hh[_dr][1][0] + (float)_hh[_dr][1][1]);
              _sQS[_r * 33 + _c0 + 2] = _dec * ((float)_hh[_dr][2][0] + (float)_hh[_dr][2][1]);
              _sQS[_r * 33 + _c0 + 3] = _dec * ((float)_hh[_dr][3][0] + (float)_hh[_dr][3][1]); }}
          }} else {{
            _Pragma("unroll") for (int _dr = 0; _dr < 2; ++_dr) {{
              int _r = _r0 + _dr;
              float _dec = __builtin_amdgcn_exp2f(_sL[_r]), _br = _sB[_r];
              _f4 _vv = (_r < _valid) ? *(const _f4*)(_v + _v_base + (long long)(_t0 + _r) * {D_v} + _c0) : (_f4){{0.0f, 0.0f, 0.0f, 0.0f}};
              _sU[_r * 33 + _c0 + 0] = _br * (_vv.x - _dec * ((float)_hh[_dr][0][0] + (float)_hh[_dr][0][1]));
              _sU[_r * 33 + _c0 + 1] = _br * (_vv.y - _dec * ((float)_hh[_dr][1][0] + (float)_hh[_dr][1][1]));
              _sU[_r * 33 + _c0 + 2] = _br * (_vv.z - _dec * ((float)_hh[_dr][2][0] + (float)_hh[_dr][2][1]));
              _sU[_r * 33 + _c0 + 3] = _br * (_vv.w - _dec * ((float)_hh[_dr][3][0] + (float)_hh[_dr][3][1])); }}
          }}
        }}
      }}
      __builtin_amdgcn_s_barrier();
      {{
        int _grp = _l >> 4, _col = _l & 15, _row = _w * 4 + _grp;
        float _x = (_col == _row) ? 1.0f : ((_col < _row) ? -_sA[_row * 17 + _col] : 0.0f);
        int _mpiv = _w * 4 + 2;
        _Pragma("unroll 1") for (int _piv = _mpiv; _piv > 0; --_piv) {{
          int _xi = __builtin_bit_cast(int, _x);
          float _xp0 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(_xi,  0 + _piv));
          float _xp1 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(_xi, 16 + _piv));
          float _xp2 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(_xi, 32 + _piv));
          float _xp3 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(_xi, 48 + _piv));
          float _xp = (_grp < 2) ? ((_grp == 0) ? _xp0 : _xp1) : ((_grp == 2) ? _xp2 : _xp3);
          if (_row > _piv && _col < _piv) _x = __builtin_fmaf(-_xp, _sA[_piv * 17 + _col], _x); }}
        _sh1.post.inv[_row * 17 + _col] = _x;
      }}
      __builtin_amdgcn_s_barrier();
      {{
        int _r = _tv0, _c0 = _tk8 * 2;
        float _acc0 = 0.0f, _acc1 = 0.0f;
        _Pragma("unroll 4") for (int _kk = 0; _kk < 16; ++_kk) {{
          float _iv = _sh1.post.inv[_r * 17 + _kk];
          _acc0 = __builtin_fmaf(_iv, _sU[_kk * 33 + _c0 + 0], _acc0);
          _acc1 = __builtin_fmaf(_iv, _sU[_kk * 33 + _c0 + 1], _acc1); }}
        _sh1.post.sol[_r * 33 + _c0 + 0] = _acc0;
        _sh1.post.sol[_r * 33 + _c0 + 1] = _acc1;
      }}
      __builtin_amdgcn_s_barrier();
      float _l_end = _sL[_valid - 1];
      {{
        int _r = _tv0, _c0 = _tk8 * 2;
        float _o0 = _sQS[_r * 33 + _c0 + 0], _o1 = _sQS[_r * 33 + _c0 + 1];
        _Pragma("unroll 4") for (int _kk = 0; _kk < 16; ++_kk) {{
          float _pv = _sP[_r * 17 + _kk];
          _o0 = __builtin_fmaf(_pv, _sh1.post.sol[_kk * 33 + _c0 + 0], _o0);
          _o1 = __builtin_fmaf(_pv, _sh1.post.sol[_kk * 33 + _c0 + 1], _o1); }}
        if (_r < _valid) {{
          float* _dp = _core + _v_base + (long long)(_t0 + _r) * {D_v} + _c0;
          _dp[0] = _o0; _dp[1] = _o1;
          float _ld = _l_end - _sL[_r]; if (_ld > 0.0f) _ld = 0.0f;
          float _dr = __builtin_amdgcn_exp2f(_ld);
          _sU[_r * 33 + _c0 + 0] = _sh1.post.sol[_r * 33 + _c0 + 0] * _dr;
          _sU[_r * 33 + _c0 + 1] = _sh1.post.sol[_r * 33 + _c0 + 1] * _dr;
        }} else {{
          _sU[_r * 33 + _c0 + 0] = 0.0f;
          _sU[_r * 33 + _c0 + 1] = 0.0f;
        }}
      }}
      __builtin_amdgcn_s_barrier();
      float _dec_end = __builtin_amdgcn_exp2f(_l_end);
      _Pragma("unroll") for (int _i = 0; _i < 16; ++_i) _s[_i] *= _dec_end;
      {{
        _u4 _kvb[2]; float _u0b[2], _u1b[2];
        _kvb[0] = _lk[0][_tk8];
        _u0b[0] = _sU[_tv0];
        _u1b[0] = _sU[_tv0 + 16];
        _Pragma("unroll 4") for (int _t = 0; _t < 16; ++_t) {{
          if (_t + 1 < 16) {{
            int _tn = _t + 1;
            _kvb[_tn & 1] = _lk[_tn][_tk8 ^ _tn];
            _u0b[_tn & 1] = _sU[_tn * 33 + _tv0];
            _u1b[_tn & 1] = _sU[_tn * 33 + _tv0 + 16];
          }}
          _u4 _kv = _kvb[_t & 1];
          unsigned int _k0 = _kv.x, _k1 = _kv.y, _k2 = _kv.z, _k3 = _kv.w;
          float _u0 = _u0b[_t & 1], _u1 = _u1b[_t & 1];
          asm("v_mad_mix_f32 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,0,0]" : "+v"(_s[0]) : "v"(_k0), "v"(_u0));
          asm("v_mad_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(_s[1]) : "v"(_k0), "v"(_u0));
          asm("v_mad_mix_f32 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,0,0]" : "+v"(_s[2]) : "v"(_k1), "v"(_u0));
          asm("v_mad_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(_s[3]) : "v"(_k1), "v"(_u0));
          asm("v_mad_mix_f32 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,0,0]" : "+v"(_s[4]) : "v"(_k2), "v"(_u0));
          asm("v_mad_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(_s[5]) : "v"(_k2), "v"(_u0));
          asm("v_mad_mix_f32 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,0,0]" : "+v"(_s[6]) : "v"(_k3), "v"(_u0));
          asm("v_mad_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(_s[7]) : "v"(_k3), "v"(_u0));
          asm("v_mad_mix_f32 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,0,0]" : "+v"(_s[8]) : "v"(_k0), "v"(_u1));
          asm("v_mad_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(_s[9]) : "v"(_k0), "v"(_u1));
          asm("v_mad_mix_f32 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,0,0]" : "+v"(_s[10]) : "v"(_k1), "v"(_u1));
          asm("v_mad_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(_s[11]) : "v"(_k1), "v"(_u1));
          asm("v_mad_mix_f32 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,0,0]" : "+v"(_s[12]) : "v"(_k2), "v"(_u1));
          asm("v_mad_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(_s[13]) : "v"(_k2), "v"(_u1));
          asm("v_mad_mix_f32 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,0,0]" : "+v"(_s[14]) : "v"(_k3), "v"(_u1));
          asm("v_mad_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(_s[15]) : "v"(_k3), "v"(_u1));
        }}
      }}
      if (_ch + 1 < _nch) __builtin_amdgcn_s_barrier(); }}
    *(_f4*)(_state + _st_off0)     = (_f4){{_s[0], _s[1], _s[2], _s[3]}};
    *(_f4*)(_state + _st_off0 + 4) = (_f4){{_s[4], _s[5], _s[6], _s[7]}};
    *(_f4*)(_state + _st_off1)     = (_f4){{_s[8], _s[9], _s[10], _s[11]}};
    *(_f4*)(_state + _st_off1 + 4) = (_f4){{_s[12], _s[13], _s[14], _s[15]}};
    0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  return tok_r[0].store(_g9_nat(src, core[0,0,0,0], state[0,0,0,0], q[0,0,0,0], k[0,0,0,0], v[0,0,0,0], beta[0,0,0], alpha[0,0,0,0],
                                sp_v, vt_v, bid, tid)).end(tid, bid).sink(
    arg=_nat_ki("gfx900_gdn_chunked_fp16", (0, 1)))

@functools.cache
def gdn_gated_delta_snap(H_k:int, H_v:int, D_k:int, D_v:int, T_pad:int, *, dpp:bool=False, max_snaps:int=0, use_rec_slot:bool=False) -> UOp:
  # Multi-token (T_pad in (2, 3)) GDN recurrence matching _gated_delta_scalar_kernel bit-for-bit,
  # while saving exact per-token intermediate states state_snap[t] for t in 0..T_pad-2 for zero-copy rollback!
  assert D_k % 32 == 0 and D_v % 4 == 0 and 2 <= T_pad <= 4
  k_blks, r_blk = D_k // 32, 4
  v_tiles = D_v // r_blk
  snap_cap = max(T_pad - 1, max_snaps)
  core = _p(0, (1, H_v, T_pad, D_v), dtypes.float32)
  state = _p(1, (1, H_v, D_v, D_k), dtypes.float32)
  state_snap = _p(2, (snap_cap, 1, H_v, D_v, D_k), dtypes.float32)
  q, k, v = _p(3, (1, H_k, T_pad, D_k), dtypes.float32), _p(4, (1, H_k, T_pad, D_k), dtypes.float32), _p(5, (1, H_v, T_pad, D_v), dtypes.float32)
  beta, alpha = _p(6, (1, H_v, T_pad), dtypes.float32), _p(7, (1, H_v, T_pad, 1), dtypes.float32)
  sp = _unbind(_v(8, "start_pos"))
  wg = UOp.range(H_v * v_tiles, 0, AxisType.GLOBAL)
  lane = UOp.range(WARP_SIZE, -1, AxisType.WARP)
  bh_sc, row_base, z0 = wg // v_tiles, (wg % v_tiles) * r_blk, UOp.const(0.0, dtypes.float32)
  bh_k = bh_sc % H_k
  ci_u, r_init = UOp.range(k_blks, 604, AxisType.UPCAST), UOp.range(r_blk, 603, AxisType.UPCAST)
  col_sc = lane * k_blks + ci_u
  cur_sc = UOp.alloc((r_blk, k_blks), dtypes.float32, addrspace=AddrSpace.REG)
  if use_rec_slot:
    rs = _unbind(_v(9, "rec_slot"))
    st_src = rs.eq(0).where(state[0, bh_sc, row_base + r_init, col_sc].load().float(),
                            state_snap[(rs - 1).maximum(0).minimum(snap_cap - 1), 0, bh_sc, row_base + r_init, col_sc].load().float())
  else:
    st_src = state[0, bh_sc, row_base + r_init, col_sc].load().float()
  cur_sc = cur_sc.after(cur_sc[r_init, ci_u].store(sp.eq(0).where(z0, st_src)).end(ci_u, r_init))
  all_ops: list[UOp] = []
  for t in range(T_pad):
    kv_s, qv_s = k[0, bh_k, t, col_sc].load(), q[0, bh_k, t, col_sc].load()
    bv_s, av_s = beta[0, bh_sc, t].load(), alpha[0, bh_sc, t, 0].load()
    kqv_s = warp_reduce((kv_s * qv_s).reduce(ci_u, arg=(Ops.ADD, 0)), full_wave=True, dpp=dpp)
    step_ops: list[UOp] = []
    for r_i in range(r_blk):
      dec = cur_sc[r_i, ci_u].load() * av_s
      delta = (v[0, bh_sc, t, row_base + r_i].load() - warp_reduce((dec * kv_s).reduce(ci_u, arg=(Ops.ADD, 0)), full_wave=True, dpp=dpp)) * bv_s
      q_red = warp_reduce((dec * qv_s).reduce(ci_u, arg=(Ops.ADD, 0)), full_wave=True, dpp=dpp)
      new_s = dec + delta * kv_s
      step_ops.append(core[0, bh_sc, t, (row_base + r_i).valid(lane.eq(0))].store(q_red + delta * kqv_s))
      if t < T_pad - 1:
        step_ops.append(state_snap[t, 0, bh_sc, row_base + r_i, col_sc].store(new_s).end(ci_u))
        step_ops.append(cur_sc[r_i, ci_u].store(new_s).end(ci_u))
      else:
        step_ops.append(state[0, bh_sc, row_base + r_i, col_sc].store(new_s).end(ci_u))
    st_done = UOp.group(*step_ops)
    all_ops.append(st_done)
    cur_sc = cur_sc.after(st_done)
  return UOp.group(*all_ops).end(lane, wg).sink(arg=KernelInfo(name=f"qwen4_gdn_snap_t{T_pad}", opts_to_apply=()))


@functools.cache
def gdn_gated_delta_batch(H_k:int, H_v:int, D_k:int, D_v:int, T_pad:int, n_slots:int, *, dpp:bool=False) -> UOp:
  # Batched single-step GDN recurrence over stacked (n_slots, H_v, D_v, D_k) state for T_pad in 1..4!
  assert D_k % 32 == 0 and D_v % 4 == 0 and 1 <= T_pad <= 8 and n_slots >= 1
  k_blks, r_blk = D_k // 32, 4
  v_tiles = D_v // r_blk
  core = _p(0, (1, H_v, T_pad, D_v), dtypes.float32)
  state = _p(1, (n_slots, H_v, D_v, D_k), dtypes.float32)
  q, k, v = _p(2, (1, H_k, T_pad, D_k), dtypes.float32), _p(3, (1, H_k, T_pad, D_k), dtypes.float32), _p(4, (1, H_v, T_pad, D_v), dtypes.float32)
  beta, alpha = _p(5, (1, H_v, T_pad), dtypes.float32), _p(6, (1, H_v, T_pad, 1), dtypes.float32)
  slot_ids, positions = _p(7, (T_pad,), dtypes.int32), _p(8, (T_pad,), dtypes.int32)
  tok = UOp.range(T_pad, 0, AxisType.GLOBAL)
  wg = UOp.range(H_v * v_tiles, 1, AxisType.GLOBAL)
  lane = UOp.range(WARP_SIZE, -1, AxisType.WARP)
  bh_sc, row_base, z0 = wg // v_tiles, (wg % v_tiles) * r_blk, UOp.const(0.0, dtypes.float32)
  bh_k = bh_sc % H_k
  sid_raw = slot_ids[tok].load().cast(dtypes.weakint)
  pos_raw = positions[tok].load().cast(dtypes.weakint)
  ok_tok = (sid_raw >= 0) & (sid_raw < n_slots) & (pos_raw >= 0)
  sid = sid_raw.maximum(0).minimum(n_slots - 1)
  is_zero = pos_raw.eq(0)
  ci_u, r_init = UOp.range(k_blks, 604, AxisType.UPCAST), UOp.range(r_blk, 603, AxisType.UPCAST)
  col_sc = lane * k_blks + ci_u
  kv_s, qv_s = k[0, bh_k, tok, col_sc].load(), q[0, bh_k, tok, col_sc].load()
  bv_s, av_s = beta[0, bh_sc, tok].load(), alpha[0, bh_sc, tok, 0].load()
  kqv_s = warp_reduce((kv_s * qv_s).reduce(ci_u, arg=(Ops.ADD, 0)), full_wave=True, dpp=dpp)
  cur_sc = UOp.alloc((r_blk, k_blks), dtypes.float32, addrspace=AddrSpace.REG)
  ld_st = cur_sc[r_init, ci_u].store(is_zero.where(z0, state[sid, bh_sc, row_base + r_init, col_sc].load().float())).end(ci_u, r_init)
  cur_r = cur_sc.after(ld_st)
  ops_out: list[UOp] = []
  for r_i in range(r_blk):
    row_i = row_base + r_i
    s_dec = cur_r[r_i, ci_u].load() * av_s
    proj = warp_reduce((s_dec * kv_s).reduce(ci_u, arg=(Ops.ADD, 0)), full_wave=True, dpp=dpp)
    delta = (v[0, bh_sc, tok, row_i].load() - proj) * bv_s
    s_new = s_dec + delta * kv_s
    out_r = warp_reduce((s_dec * qv_s).reduce(ci_u, arg=(Ops.ADD, 0)), full_wave=True, dpp=dpp) + delta * kqv_s
    ops_out.append(state.after(ld_st)[sid, bh_sc, row_i.valid(ok_tok), col_sc].store(s_new).end(ci_u))
    ops_out.append(core[0, bh_sc, tok, row_i.valid(lane.eq(0))].store(ok_tok.where(out_r, z0)))
  return UOp.group(*ops_out).end(lane, wg, tok).sink(arg=KernelInfo(name=f"qwen4_gdn_gated_delta_b{T_pad}", opts_to_apply=()))

@functools.cache
def ple_conv_batch(C_hc:int, D:int, ple_hist:int, ple_dil:int, ple_k:int, T_pad:int, n_slots:int, *, nc_dt:DType, w_dt:DType) -> UOp:
  # Batched single-step PLE dilated depthwise conv1d + SiLU over stacked (n_slots, ple_hist, C_hc*D) state!
  width = C_hc * D
  assert width % 64 == 0 and ple_hist >= 1 and ple_k >= 1 and 1 <= T_pad <= 8 and n_slots >= 1
  pconv_out = _p(0, (1, T_pad, width), dtypes.float32)
  ple_states = _p(1, (n_slots, ple_hist, width), dtypes.float32)
  nc = _p(2, (1, T_pad, width), nc_dt)
  pcw = _p(3, (width, ple_k), w_dt)
  slot_ids, positions = _p(4, (T_pad,), dtypes.int32), _p(5, (T_pad,), dtypes.int32)
  tok = UOp.range(T_pad, 0, AxisType.GLOBAL)
  blk = UOp.range(width // 64, 1, AxisType.GLOBAL)
  tid = UOp.range(64, 2, AxisType.LOCAL)
  ch = blk * 64 + tid
  z0, o1 = UOp.const(0.0, dtypes.float32), UOp.const(1.0, dtypes.float32)
  sid_raw = slot_ids[tok].load().cast(dtypes.weakint)
  pos_raw = positions[tok].load().cast(dtypes.weakint)
  ok_tok = (sid_raw >= 0) & (sid_raw < n_slots) & (pos_raw >= 0)
  sid = sid_raw.maximum(0).minimum(n_slots - 1)
  is_zero = pos_raw.eq(0)
  win_vals = [is_zero.where(z0, ple_states[sid, j, ch].load().float()) for j in range(ple_hist)]
  cur_v = ok_tok.where(nc[0, tok, ch].load().float(), z0)
  win_vals.append(cur_v)
  acc = z0
  for j in range(ple_k):
    acc = acc + win_vals[j * ple_dil] * pcw[ch, j].load().float()
  yv = ok_tok.where(acc * (o1 + _fast_exp2(-acc * LOG2E)).reciprocal(), z0)
  st_ops = [pconv_out[0, tok, ch].store(yv)]
  for j in range(ple_hist):
    st_ops.append(ple_states.after(win_vals[j])[sid, j, ch.valid(ok_tok)].store(win_vals[j + 1]))
  return UOp.group(*st_ops).end(tid, blk, tok).sink(arg=KernelInfo(name=f"qwen4_ple_conv_b{T_pad}", opts_to_apply=()))

@functools.cache
def gdn_conv_qknorm_batch_snap(H_k:int, H_v:int, D_h:int, K_conv:int, B:int, T_ver:int, n_slots:int, mtp_slots:int, max_snaps:int, *,
                               qkv_dt:DType, w_dt:DType, qkv_stride:int=0) -> UOp:
  # Batched multi-token (B slots x T_ver consecutive tokens) GDN conv1d + SiLU + Q/K L2 norm with per-slot intermediate snapshots!
  assert D_h % 32 == 0 and 2 <= K_conv <= 16 and 1 <= B <= 4 and 2 <= T_ver <= 4 and n_slots >= mtp_slots >= 1 and max_snaps >= T_ver - 1
  T_tot, conv_ch, hist, epl = B * T_ver, (2 * H_k + H_v) * D_h, K_conv - 1, D_h // 32
  qs = qkv_stride or conv_ch
  q_out, k_out = _p(0, (1, H_k, T_tot, D_h), dtypes.float32), _p(1, (1, H_k, T_tot, D_h), dtypes.float32)
  v_out = _p(2, (1, H_v, T_tot, D_h), dtypes.float32)
  conv_state = _p(3, (n_slots, hist, conv_ch), dtypes.float32)
  conv_snap = _p(4, (mtp_slots, max_snaps, hist, conv_ch), dtypes.float32)
  qkv, conv_w = _p(5, (1, T_tot, qs), qkv_dt), _p(6, (conv_ch, K_conv), w_dt)
  slot_ids, positions = _p(7, (B,), dtypes.int32), _p(8, (T_tot,), dtypes.int32)
  g = UOp.range(2 * H_k + H_v, 0, AxisType.GLOBAL)
  bi = UOp.range(B, 1, AxisType.GLOBAL)
  lane = UOp.range(WARP_SIZE, -1, AxisType.WARP)
  z0, o1 = UOp.const(0.0, dtypes.float32), UOp.const(1.0, dtypes.float32)
  sid_raw = slot_ids[bi].load().cast(dtypes.weakint)
  pos0_raw = positions[bi * T_ver].load().cast(dtypes.weakint)
  ok_b = (sid_raw >= 0) & (sid_raw < mtp_slots) & (pos0_raw >= 0)
  sid = sid_raw.maximum(0).minimum(n_slots - 1)
  sid_m = sid_raw.maximum(0).minimum(mtp_slots - 1)
  is_zero = pos0_raw.eq(0)
  is_q, is_qk = g < H_k, g < 2 * H_k
  hk, hv = is_q.where(g, (g - H_k).maximum(0)).minimum(H_k - 1), (g - 2 * H_k).maximum(0).minimum(H_v - 1)
  h_reg = UOp.alloc((epl, hist), dtypes.float32, addrspace=AddrSpace.REG)
  e_l, j_l = UOp.range(epl, 2), UOp.range(hist, 3)
  lc_l = lane * epl + e_l
  h_ld = h_reg[e_l, j_l].store(is_zero.where(z0, conv_state[sid, j_l, g * D_h + lc_l].load())).end(j_l, e_l)
  h_cur = h_reg.after(h_ld)
  all_ops: list[UOp] = []
  for t in range(T_ver):
    tok = bi * T_ver + t
    val_reg = UOp.alloc((epl,), dtypes.float32, addrspace=AddrSpace.REG)
    ss = _reg((1,), 0.0, h_ld if t == 0 else all_ops[-1])
    e_c = UOp.range(epl, 10 + t * 2)
    lc_c = lane * epl + e_c
    cur_v = ok_b.where(qkv[0, tok, g * D_h + lc_c].load().float(), z0)
    acc = cur_v * conv_w[g * D_h + lc_c, hist].load().float()
    for j in range(hist):
      acc = acc + h_cur[e_c, j].load() * conv_w[g * D_h + lc_c, j].load().float()
    yv = ok_b.where(acc * (o1 + _fast_exp2(-acc * LOG2E)).reciprocal(), z0)
    st_ops = [val_reg[e_c].store(yv), ss[0].store(ss.after(e_c)[0].load() + yv * yv)]
    nxt_vals = [h_cur[e_c, j + 1].load() if j + 1 < hist else cur_v for j in range(hist)]
    if t < T_ver - 1:
      for j in range(hist):
        st_ops.append(conv_snap[sid_m, t, j, (g * D_h + lc_c).valid(ok_b)].store(nxt_vals[j]))
        st_ops.append(h_cur[e_c, j].store(nxt_vals[j]))
    else:
      for j in range(hist):
        st_ops.append(conv_state.after(h_ld)[sid, j, (g * D_h + lc_c).valid(ok_b)].store(nxt_vals[j]))
    c_done = UOp.group(*st_ops).end(e_c)
    inv = (warp_reduce(ss.after(c_done)[0].load(), full_wave=True, dpp=True) + UOp.const(1e-6, dtypes.float32)).rsqrt() * is_q.where(
      UOp.const(D_h ** -0.5, dtypes.float32), o1)
    val_r, e_o = val_reg.after(c_done), UOp.range(epl, 11 + t * 2)
    lc_o, qk_v = lane * epl + e_o, val_r[e_o].load() * inv
    t_done = UOp.group(q_out[0, hk, tok, lc_o.valid(is_q)].store(qk_v),
                       k_out[0, hk, tok, lc_o.valid(is_qk & is_q.logical_not())].store(qk_v),
                       v_out[0, hv, tok, lc_o.valid(is_qk.logical_not())].store(val_r[e_o].load())).end(e_o)
    all_ops.append(t_done)
    h_cur = h_cur.after(c_done)
  return UOp.group(*all_ops).end(lane, bi, g).sink(arg=KernelInfo(name=f"qwen4_gdn_conv_bsnap_b{B}_t{T_ver}", opts_to_apply=()))

@functools.cache
def gdn_gated_delta_batch_snap(H_k:int, H_v:int, D_k:int, D_v:int, B:int, T_ver:int, n_slots:int, mtp_slots:int, max_snaps:int, *,
                               dpp:bool=False) -> UOp:
  # Batched multi-token (B slots x T_ver consecutive tokens) GDN recurrence with per-slot intermediate snapshots!
  assert D_k % 32 == 0 and D_v % 4 == 0 and 1 <= B <= 4 and 2 <= T_ver <= 4 and n_slots >= mtp_slots >= 1 and max_snaps >= T_ver - 1
  T_tot, k_blks, r_blk = B * T_ver, D_k // 32, 4
  v_tiles = D_v // r_blk
  core = _p(0, (1, H_v, T_tot, D_v), dtypes.float32)
  state = _p(1, (n_slots, H_v, D_v, D_k), dtypes.float32)
  state_snap = _p(2, (mtp_slots, max_snaps, H_v, D_v, D_k), dtypes.float32)
  q, k, v = _p(3, (1, H_k, T_tot, D_k), dtypes.float32), _p(4, (1, H_k, T_tot, D_k), dtypes.float32), _p(5, (1, H_v, T_tot, D_v), dtypes.float32)
  beta, alpha = _p(6, (1, H_v, T_tot), dtypes.float32), _p(7, (1, H_v, T_tot, 1), dtypes.float32)
  slot_ids, positions = _p(8, (B,), dtypes.int32), _p(9, (T_tot,), dtypes.int32)
  bi = UOp.range(B, 0, AxisType.GLOBAL)
  wg = UOp.range(H_v * v_tiles, 1, AxisType.GLOBAL)
  lane = UOp.range(WARP_SIZE, -1, AxisType.WARP)
  bh_sc, row_base, z0 = wg // v_tiles, (wg % v_tiles) * r_blk, UOp.const(0.0, dtypes.float32)
  bh_k = bh_sc % H_k
  sid_raw = slot_ids[bi].load().cast(dtypes.weakint)
  pos0_raw = positions[bi * T_ver].load().cast(dtypes.weakint)
  ok_b = (sid_raw >= 0) & (sid_raw < mtp_slots) & (pos0_raw >= 0)
  sid = sid_raw.maximum(0).minimum(n_slots - 1)
  sid_m = sid_raw.maximum(0).minimum(mtp_slots - 1)
  is_zero = pos0_raw.eq(0)
  ci_u, r_init = UOp.range(k_blks, 604, AxisType.UPCAST), UOp.range(r_blk, 603, AxisType.UPCAST)
  col_sc = lane * k_blks + ci_u
  cur_sc = UOp.alloc((r_blk, k_blks), dtypes.float32, addrspace=AddrSpace.REG)
  ld_st = cur_sc[r_init, ci_u].store(is_zero.where(z0, state[sid, bh_sc, row_base + r_init, col_sc].load().float())).end(ci_u, r_init)
  cur_sc = cur_sc.after(ld_st)
  all_ops: list[UOp] = []
  for t in range(T_ver):
    tok = bi * T_ver + t
    kv_s, qv_s = k[0, bh_k, tok, col_sc].load(), q[0, bh_k, tok, col_sc].load()
    bv_s, av_s = beta[0, bh_sc, tok].load(), alpha[0, bh_sc, tok, 0].load()
    kqv_s = warp_reduce((kv_s * qv_s).reduce(ci_u, arg=(Ops.ADD, 0)), full_wave=True, dpp=dpp)
    step_ops: list[UOp] = []
    for r_i in range(r_blk):
      row_i = row_base + r_i
      dec = cur_sc[r_i, ci_u].load() * av_s
      delta = (v[0, bh_sc, tok, row_i].load() - warp_reduce((dec * kv_s).reduce(ci_u, arg=(Ops.ADD, 0)), full_wave=True, dpp=dpp)) * bv_s
      q_red = warp_reduce((dec * qv_s).reduce(ci_u, arg=(Ops.ADD, 0)), full_wave=True, dpp=dpp)
      new_s = dec + delta * kv_s
      step_ops.append(core[0, bh_sc, tok, row_i.valid(lane.eq(0))].store(ok_b.where(q_red + delta * kqv_s, z0)))
      if t < T_ver - 1:
        step_ops.append(state_snap[sid_m, t, bh_sc, row_i.valid(ok_b), col_sc].store(new_s).end(ci_u))
        step_ops.append(cur_sc[r_i, ci_u].store(new_s).end(ci_u))
      else:
        step_ops.append(state.after(ld_st)[sid, bh_sc, row_i.valid(ok_b), col_sc].store(new_s).end(ci_u))
    st_done = UOp.group(*step_ops)
    all_ops.append(st_done)
    cur_sc = cur_sc.after(st_done)
  return UOp.group(*all_ops).end(lane, wg, bi).sink(arg=KernelInfo(name=f"qwen4_gdn_bsnap_b{B}_t{T_ver}", opts_to_apply=()))

@functools.cache
def ple_conv_batch_snap(C_hc:int, D:int, ple_hist:int, ple_dil:int, ple_k:int, B:int, T_ver:int, n_slots:int, mtp_slots:int, max_snaps:int, *,
                        nc_dt:DType, w_dt:DType) -> UOp:
  # Batched multi-token (B slots x T_ver consecutive tokens) PLE dilated depthwise conv1d + SiLU with per-slot intermediate snapshots!
  width, T_tot = C_hc * D, B * T_ver
  assert width % 64 == 0 and ple_hist >= 1 and ple_k >= 1 and 1 <= B <= 4 and 2 <= T_ver <= 4 and n_slots >= mtp_slots >= 1 and max_snaps >= T_ver - 1
  pconv_out = _p(0, (1, T_tot, width), dtypes.float32)
  ple_states = _p(1, (n_slots, ple_hist, width), dtypes.float32)
  ple_snaps = _p(2, (mtp_slots, max_snaps, ple_hist, width), dtypes.float32)
  nc = _p(3, (1, T_tot, width), nc_dt)
  pcw = _p(4, (width, ple_k), w_dt)
  slot_ids, positions = _p(5, (B,), dtypes.int32), _p(6, (T_tot,), dtypes.int32)
  bi = UOp.range(B, 0, AxisType.GLOBAL)
  blk = UOp.range(width // 64, 1, AxisType.GLOBAL)
  tid = UOp.range(64, 2, AxisType.LOCAL)
  ch = blk * 64 + tid
  z0, o1 = UOp.const(0.0, dtypes.float32), UOp.const(1.0, dtypes.float32)
  sid_raw = slot_ids[bi].load().cast(dtypes.weakint)
  pos0_raw = positions[bi * T_ver].load().cast(dtypes.weakint)
  ok_b = (sid_raw >= 0) & (sid_raw < mtp_slots) & (pos0_raw >= 0)
  sid = sid_raw.maximum(0).minimum(n_slots - 1)
  sid_m = sid_raw.maximum(0).minimum(mtp_slots - 1)
  is_zero = pos0_raw.eq(0)
  init_vals = [is_zero.where(z0, ple_states[sid, j, ch].load().float()) for j in range(ple_hist)]
  pw = [pcw[ch, j].load().float() for j in range(ple_k)]
  win = list(init_vals)
  st_ops: list[UOp] = []
  for t in range(T_ver):
    tok = bi * T_ver + t
    cur_v = ok_b.where(nc[0, tok, ch].load().float(), z0)
    win.append(cur_v)
    acc = z0
    for j in range(ple_k):
      acc = acc + win[j * ple_dil] * pw[j]
    yv = ok_b.where(acc * (o1 + _fast_exp2(-acc * LOG2E)).reciprocal(), z0)
    st_ops.append(pconv_out[0, tok, ch].store(yv))
    win = win[1:]
    if t < T_ver - 1:
      for j in range(ple_hist):
        st_ops.append(ple_snaps[sid_m, t, j, ch.valid(ok_b)].store(win[j]))
    else:
      for j in range(ple_hist):
        st_ops.append(ple_states.after(init_vals[j])[sid, j, ch.valid(ok_b)].store(win[j]))
  return UOp.group(*st_ops).end(tid, blk, bi).sink(arg=KernelInfo(name=f"qwen4_ple_conv_bsnap_b{B}_t{T_ver}", opts_to_apply=()))

@functools.cache
def mtp_eh_norm_cat(C:int, D:int, T_pad:int, *, eps:float, e_dt:DType, h_dt:DType, we_dt:DType, wh_dt:DType, out_dt:DType,
                    h_T:int=0, h_off:int=0) -> UOp:
  # Fused Qwen4 MTP input prep: out[0, tok*C + c, 0:D] = rmsnorm(e[tok]) * w_e, out[0, tok*C + c, D:2D] = rmsnorm(h[tok + h_off, c]) * w_h[c]
  assert D % 4 == 0
  out = _p(0, (1, T_pad * C, 2 * D), out_dt)
  e_in, h_in = _p(1, (1, T_pad, D), e_dt), _p(2, (1, h_T or T_pad, C, D), h_dt)
  w_e, w_h = _p(3, (D,), we_dt), _p(4, (C * D,), wh_dt)
  vtok = _vtok(T_pad, 5)
  n4 = D // 4
  waves = min(8, max(1, (n4 + 31) // 32))
  threads, steps = waves * 32, (n4 + waves * 32 - 1) // (waves * 32)
  tok, c_i = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(C, 1, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid, is_v, z = wave * 32 + lane, tok < vtok, UOp.const(0.0, dtypes.float32)
  lds_e = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL) if waves > 1 else None
  lds_h = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL) if waves > 1 else None
  ebuf = UOp.alloc((steps, 4), dtypes.float32, addrspace=AddrSpace.REG)
  hbuf = UOp.alloc((steps, 4), dtypes.float32, addrspace=AddrSpace.REG)
  sse, ssh = _reg((1,), 0.0), _reg((1,), 0.0)
  s1 = UOp.range(steps, 3)
  ok1, d1 = (i1 := tid + s1 * threads) < n4, i1.minimum(n4 - 1) * 4
  ev, hv = _amd_load(e_in[0, tok, d1], 4), _amd_load(h_in[0, (tok + h_off) if h_off else tok, c_i, d1], 4)
  ef = [is_v.where(ev[j].float(), z) for j in range(4)]
  hf = [is_v.where(hv[j].float(), z) for j in range(4)]
  p1 = UOp.group(
    *(ebuf[s1, j].store(ef[j]) for j in range(4)),
    *(hbuf[s1, j].store(hf[j]) for j in range(4)),
    sse[0].store(sse.after(s1)[0].load() + ok1.where(ef[0]*ef[0] + ef[1]*ef[1] + ef[2]*ef[2] + ef[3]*ef[3], z)),
    ssh[0].store(ssh.after(s1)[0].load() + ok1.where(hf[0]*hf[0] + hf[1]*hf[1] + hf[2]*hf[2] + hf[3]*hf[3], z)),
  ).end(s1)
  tote, dep_e = _block_sum(sse.after(p1)[0].load(), wave, lane, waves, lds_e, 4, p1)
  toth, dep_h = _block_sum(ssh.after(p1)[0].load(), wave, lane, waves, lds_h, 5, p1)
  inve = (tote * UOp.const(1.0 / D, dtypes.float32) + UOp.const(eps, dtypes.float32)).rsqrt()
  invh = (toth * UOp.const(1.0 / D, dtypes.float32) + UOp.const(eps, dtypes.float32)).rsqrt()
  er, hr = ebuf.after(*dep_e), hbuf.after(*dep_h)
  s2 = UOp.range(steps, 6)
  ok2, d2 = (i2 := tid + s2 * threads) < n4, i2.minimum(n4 - 1) * 4
  we2, wh2 = _amd_load(w_e[d2], 4), _amd_load(w_h[c_i * D + d2], 4)
  row_o = tok * C + c_i
  p2 = UOp.group(
    *(out[0, row_o, (d2 + j).valid(ok2)].store(is_v.where(er[s2, j].load() * inve * we2[j].float(), z).cast(out_dt)) for j in range(4)),
    *(out[0, row_o, (D + d2 + j).valid(ok2)].store(is_v.where(hr[s2, j].load() * invh * wh2[j].float(), z).cast(out_dt)) for j in range(4)),
  ).end(s2)
  return p2.end(lane, wave, c_i, tok).sink(arg=KernelInfo(name="qwen4_mtp_eh_norm_cat", opts_to_apply=()))

@functools.cache
def select_last_row(width:int, T_pad:int, *, dt:DType) -> UOp:
  # Extract row (vtok - 1) from (1, T_pad, width) -> (1, 1, width) safely for symbolic or static T
  out, x = _p(0, (1, 1, width), dt), _p(1, (1, T_pad, width), dt)
  vtok = _vtok(T_pad, 2)
  n4 = width // 4
  waves = min(8, max(1, (n4 + 31) // 32))
  threads, steps = waves * 32, (n4 + waves * 32 - 1) // (waves * 32)
  wave, lane = UOp.range(waves, 0, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid, s, last_t = wave * 32 + lane, UOp.range(steps, 1), (vtok - 1).maximum(0).minimum(T_pad - 1)
  ok, d0 = (i := tid + s * threads) < n4, i.minimum(n4 - 1) * 4
  xv = _amd_load(x[0, last_t, d0], 4)
  return UOp.group(*(out[0, 0, (d0 + j).valid(ok)].store(xv[j]) for j in range(4))).end(s, lane, wave).sink(
    arg=KernelInfo(name="qwen4_select_last_row", opts_to_apply=()))
