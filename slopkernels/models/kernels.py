from __future__ import annotations
import functools, math
from typing import Callable
from tinygrad import UOp
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.uop.ops import AxisType, KernelInfo, Ops, ParamArg
from slopkernels.src.amd import (LOG2E, WARP_SIZE, _amd_byte_perm, _amd_fdot2, _amd_load, _argmax_kernel, _fast_exp2,
                                 _lane_xor, _nat, _reg, _unbind, warp_reduce)
from slopkernels.src.amd_gguf import (_DOT_U8_QUANTS, IQ3_XXS, IQ4_XS, Q4_K, Q5_K, Q8_0, _direct_group_dot_fn, _gemv_base,
                                      _load_grid_lds, _load_x_32, _qraw)

_GRID_LEN = {16: 512, 17: 1024, 18: 256, 19: 4096, 21: 512, 22: 2048}

def _p(slot:int, shape:tuple[int, ...], dt:DType) -> UOp: return UOp.param(slot, dt, shape)
def _v(slot:int, name:str) -> UOp:
  return UOp.variable(name, 0, 1 << 20).replace(arg=ParamArg(slot, dtypes.weakint, (0, 1 << 20), name, AddrSpace.ALU, None))
def _vtok(T_pad:int, slot:int) -> UOp:
  return UOp.const(1, dtypes.weakint) if T_pad == 1 else _unbind(_v(slot, "valid_tokens")).minimum(T_pad).maximum(1)

def _block_sum(val:UOp, wave:UOp, lane:UOp, waves:int, lds:UOp|None, rid:int, dep:UOp) -> tuple[UOp, tuple[UOp, ...]]:
  wsum = warp_reduce(val, full_wave=True, dpp=True)
  if lds is None: return wsum, (dep,)
  b = lds[wave.valid(lane.eq(0))].store(wsum).barrier()
  wi = UOp.range(waves, rid)
  return lds.after(b)[wi].load().reduce(wi, arg=(Ops.ADD, 0)), (dep, b)

def _dequant_group(raw:UOp, grid_use:UOp, qt:int, row_id:UOp, grp:UOp, dim:int, lane:UOp, deps:tuple[UOp, ...],
                   out_fn:Callable[[UOp, int, list[UOp]], UOp]) -> UOp:
  wr, sc_r = UOp.alloc((16,), dtypes.uint32, addrspace=AddrSpace.REG), UOp.alloc((4,), dtypes.float32, addrspace=AddrSpace.REG)
  rq = _qraw(raw, qt)
  base = _gemv_base(qt, rq.dtype.itemsize, row_id, grp, UOp.const(1, dtypes.weakint), UOp.const(dim, dtypes.weakint),
                    UOp.const(0, dtypes.weakint), None)
  fill_done = _direct_group_dot_fn(rq, base, grp % 8, qt, grid_use, wr, sc_r, stream_w=False, lane=lane, deps=deps, dpp=False)
  wr_r, sc_v = wr.after(fill_done), sc_r.after(fill_done)
  if qt in _DOT_U8_QUANTS:
    jd, c1024 = UOp.range(8, 31), UOp.const(1024.0, dtypes.float32)
    w_u = wr_r[jd].load()
    a_u, b_u = (jd < 4).where(sc_v[0].load(), sc_v[1].load()), (jd < 4).where(sc_v[2].load(), sc_v[3].load())
    vs = [(c1024 + ((w_u >> (8 * k)) & 255).float()) * a_u + b_u for k in range(4)]
    return out_fn(jd, 4, vs).end(jd, *reversed(deps))
  jd = UOp.range(16, 36)
  h2 = wr_r[jd].load().reshape((1,)).bitcast(dtypes.half)
  a_h = (jd < 8).where(sc_v[0].load(), sc_v[1].load())
  return out_fn(jd, 2, [h2[0].float() * a_h, h2[1].float() * a_h]).end(jd, *reversed(deps))

@functools.cache
def embd_norm(dim:int, T_pad:int, qt:int, raw_bytes:int, vocab_size:int, *, eps:float, w_dt:DType, h_dt:DType, norm_x:bool=True) -> UOp:
  assert dim % 32 == 0, f"embd_norm requires dim % 32 == 0, got {dim}"
  x_out, h_out = _p(0, (1, T_pad, dim), dtypes.float32), _p(1, (1, T_pad, dim), h_dt)
  raw, grid = _p(2, (raw_bytes,), dtypes.uint8), _p(3, (_GRID_LEN.get(qt, 1),), dtypes.uint32)
  tokens, w_attn = _p(4, (1, T_pad), dtypes.int32), _p(5, (dim,), w_dt)
  groups = dim // 32
  waves = min(8, max(1, (groups + 31) // 32))
  threads, steps = waves * 32, (groups + waves * 32 - 1) // (waves * 32)
  tok = UOp.range(_vtok(T_pad, 6), 0, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid, tok_raw = wave * 32 + lane, tokens[0, tok].load().cast(dtypes.weakint)
  tok_ok, tok_id = (tok_raw >= 0) & (tok_raw < vocab_size), tok_raw.maximum(0).minimum(vocab_size - 1)
  grid_use = _load_grid_lds(grid, qt, tid, threads) if qt == IQ3_XXS else grid
  ss1, z = _reg((1,), 0.0), UOp.const(0.0, dtypes.float32)

  s1 = UOp.range(steps, 5)
  grp_raw = tid + s1 * threads
  ok_g, grp = grp_raw < groups, grp_raw.minimum(groups - 1)
  r_ok = UOp.range(ok_g.cast(dtypes.weakint), 6)
  def _embd_store(jd:UOp, stride:int, vs:list[UOp]) -> UOp:
    vs0 = [tok_ok.where(v, z) for v in vs]
    return UOp.group(
      *(x_out[0, tok, grp * 32 + jd * stride + k].store(vs0[k]) for k in range(stride)),
      ss1[0].store(functools.reduce(lambda a, b: a + b, (v * v for v in vs0), ss1.after(s1, r_ok, jd)[0].load())))
  p1 = _dequant_group(raw, grid_use, qt, tok_id, grp, dim, lane, (s1, r_ok), _embd_store)
  lds = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL) if waves > 1 else None
  tot1, dep1 = _block_sum(ss1.after(p1)[0].load(), wave, lane, waves, lds, 40, p1)
  mean1 = tot1 * UOp.const(1.0 / dim, dtypes.float32)
  inv1 = (mean1 + UOp.const(eps, dtypes.float32)).rsqrt()

  x_r1, s2, k2 = x_out.after(*dep1), UOp.range(steps, 41), UOp.range(8, 42)
  g2_raw = tid + s2 * threads
  ok2, g2 = g2_raw < groups, g2_raw.minimum(groups - 1)
  d2 = g2 * 32 + k2 * 4
  xv2, wa2 = _amd_load(x_r1[0, tok, d2], 4), _amd_load(w_attn[d2], 4)
  xn = [tok_ok.where(xv2[j] * inv1, z) for j in range(4)]
  if norm_x:
    inv2 = (mean1 * inv1 * inv1 + UOp.const(eps, dtypes.float32)).rsqrt()
    p2 = UOp.group(*(x_r1[0, tok, (d2 + j).valid(ok2)].store(xn[j]) for j in range(4)),
                   *(h_out[0, tok, (d2 + j).valid(ok2)].store((xn[j] * inv2 * wa2[j].float()).cast(h_dt)) for j in range(4))).end(k2, s2)
    return p2.end(lane, wave, tok).sink(arg=KernelInfo(name="embd_norm", opts_to_apply=()))
  p2 = UOp.group(*(h_out[0, tok, (d2 + j).valid(ok2)].store((xn[j] * wa2[j].float()).cast(h_dt)) for j in range(4))).end(k2, s2)
  return UOp.group(p1, p2).end(lane, wave, tok).sink(arg=KernelInfo(name="embd_norm", opts_to_apply=()))

@functools.cache
def dual_quant_gemv(out_features:int, in_features:int, qt0:int, raw_bytes0:int, qt1:int, raw_bytes1:int, *,
                    do_swiglu:bool, stream_w:bool=False) -> UOp:
  assert in_features % 32 == 0, f"dual_quant_gemv requires in_features % 32 == 0, got {in_features}"
  s0 = 1 if do_swiglu else 2
  out0, out1 = _p(0, (1, 1, out_features), dtypes.float32), None if do_swiglu else _p(1, (1, 1, out_features), dtypes.float32)
  raw0, raw1, x = _p(s0, (raw_bytes0,), dtypes.uint8), _p(s0 + 1, (raw_bytes1,), dtypes.uint8), _p(s0 + 2, (1, 1, in_features), dtypes.float32)
  grid0, grid1 = _p(s0 + 3, (_GRID_LEN.get(qt0, 1),), dtypes.uint32), _p(s0 + 4, (_GRID_LEN.get(qt1, 1),), dtypes.uint32)
  group_count = in_features // 32
  rpw = 2 if in_features > 1024 and out_features >= 1024 and out_features % 2 == 0 else 1
  k_waves = (group_count + 31) // 32
  k_steps = (k_waves + 7) // 8
  waves_k = 1 if in_features <= 1024 else (k_waves + k_steps - 1) // k_steps
  lanes_k = (8 if waves_k == 1 and group_count <= 8 and out_features % (4 * rpw) == 0 else
             16 if waves_k == 1 and group_count <= 16 and out_features % (2 * rpw) == 0 else 32)
  opw, threads = 32 // lanes_k, waves_k * 32
  wg_rows = opw * rpw
  assert out_features % wg_rows == 0, f"out_features={out_features} must be divisible by wg_rows={wg_rows}"
  row_blks, steps = out_features // wg_rows, (group_count + waves_k * lanes_k - 1) // (waves_k * lanes_k)
  rb = UOp.range(row_blks, 0, AxisType.GLOBAL)
  lane, wave_k = UOp.range(WARP_SIZE, -1, AxisType.WARP), UOp.range(waves_k, 1, AxisType.LOCAL)
  tid, sub_l, which = wave_k * 32 + lane, lane % lanes_k, lane // lanes_k
  row_base = (rb * opw + which) * rpw
  g0_use = _load_grid_lds(grid0, qt0, tid, threads) if qt0 == IQ3_XXS else grid0
  g1_use = g0_use if qt1 == qt0 else (_load_grid_lds(grid1, qt1, tid, threads) if qt1 == IQ3_XXS else grid1)
  ones_h2, z, log2e = UOp.const(0x3c003c00, dtypes.uint32), UOp.const(0.0, dtypes.float32), UOp.const(LOG2E, dtypes.float32)
  c6400, sel_lo, sel_hi = UOp.const(0x64006400, dtypes.uint32), UOp.const(0x05010500, dtypes.uint32), UOp.const(0x05030502, dtypes.uint32)
  acc = UOp.alloc((rpw, 2), dtypes.float32, addrspace=AddrSpace.REG)
  acc = acc.after(acc.store(acc.const_like(0.0)))

  s = UOp.range(steps, 5)
  grp_raw = sub_l + (wave_k + s * waves_k) * lanes_k
  valid_g, grp = grp_raw < group_count, grp_raw.minimum(group_count - 1)
  need_xs = (qt0 in _DOT_U8_QUANTS) or (qt1 in _DOT_U8_QUANTS)
  xh_v, xs0_v, xs1_v = _load_x_32(x.reshape((1, in_features)), UOp.const(0, dtypes.weakint), grp, ones_h2, z, need_xs, deps=(s,))
  r_i = UOp.range(rpw, 26)
  wr, sc_r = UOp.alloc((16,), dtypes.uint32, addrspace=AddrSpace.REG), UOp.alloc((4,), dtypes.float32, addrspace=AddrSpace.REG)
  d0r, d1r = UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG), UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG)

  def _dot_side(raw_p:UOp, qt:int, g_use:UOp, idx:int, rid:int, fill_rid:int, dep:tuple[UOp, ...]) -> UOp:
    rq = _qraw(raw_p, qt)
    base = _gemv_base(qt, rq.dtype.itemsize, row_base + r_i, grp, UOp.const(out_features, dtypes.weakint),
                      UOp.const(in_features, dtypes.weakint), UOp.const(0, dtypes.weakint), None)
    fill_done = _direct_group_dot_fn(rq, base, grp % 8, qt, g_use, wr, sc_r, stream_w=stream_w and qt in (Q4_K, Q5_K, Q8_0, IQ4_XS),
                                     lane=lane, deps=dep, dpp=True, fill_rid=fill_rid)
    wr_r, sc_v = wr.after(fill_done), sc_r.after(fill_done)
    d0i, d1i = d0r.after(d0r.after(*dep, fill_done)[0].store(z)), d1r.after(d1r.after(*dep, fill_done)[0].store(z))
    if qt in _DOT_U8_QUANTS:
      jd = UOp.range(4, rid + 1)
      w0, w1 = wr_r[jd].load(), wr_r[jd + 4].load()
      d0 = _amd_fdot2(_amd_byte_perm(c6400, w0, sel_hi), xh_v[jd * 2 + 1].load(),
                      _amd_fdot2(_amd_byte_perm(c6400, w0, sel_lo), xh_v[jd * 2].load(), d0i.after(jd)[0].load()))
      d1 = _amd_fdot2(_amd_byte_perm(c6400, w1, sel_hi), xh_v[jd * 2 + 9].load(),
                      _amd_fdot2(_amd_byte_perm(c6400, w1, sel_lo), xh_v[jd * 2 + 8].load(), d1i.after(jd)[0].load()))
      dot_done = UOp.group(d0i[0].store(d0), d1i[0].store(d1)).end(jd)
    else:
      jd = UOp.range(8, rid + 3)
      dot_done = UOp.group(d0i[0].store(_amd_fdot2(wr_r[jd].load(), xh_v[jd].load(), d0i.after(jd)[0].load())),
                           d1i[0].store(_amd_fdot2(wr_r[jd + 8].load(), xh_v[jd + 8].load(), d1i.after(jd)[0].load()))).end(jd)
    dot_val = (d0i.after(dot_done)[0].load() * sc_v[0].load() + d1i.after(dot_done)[0].load() * sc_v[1].load() +
               sc_v[2].load() * xs0_v + sc_v[3].load() * xs1_v)
    return acc[r_i, idx].store(acc.after(*dep)[r_i, idx].load() + valid_g.where(dot_val, z))

  ug = _dot_side(raw0, qt0, g0_use, 0, 34, 33, (s, r_i))
  sb = _nat("({{ __builtin_amdgcn_sched_barrier(0); (int)({0}); }})", dtypes.int32, UOp.const(0, dtypes.int32), inline=False).after(ug)
  uu = _dot_side(raw1, qt1, g1_use, 1, 40, 45, (s, r_i, sb))
  acc_done = acc.after(UOp.group(ug, uu).end(r_i, s))

  def _red_sub(v:UOp) -> UOp:
    if lanes_k > 16: v = v + _lane_xor(v, 16, dpp=True)
    if lanes_k > 8: v = v + _lane_xor(v, 8, dpp=True)
    return warp_reduce(v, masks=(4, 2, 1), dpp=True)

  def _store_pair(row_u:UOp, ok:UOp, g:UOp, u:UOp) -> UOp:
    if do_swiglu: return out0[0, 0, row_u.valid(ok)].store(g * (UOp.const(1.0, dtypes.float32) + _fast_exp2(-g * log2e)).reciprocal() * u)
    assert out1 is not None
    return UOp.group(out0[0, 0, row_u.valid(ok)].store(g), out1[0, 0, row_u.valid(ok)].store(u))

  if waves_k == 1:
    r_o = UOp.range(rpw, 27)
    st = _store_pair(row_base + r_o, sub_l.eq(0), _red_sub(acc_done[r_o, 0].load()), _red_sub(acc_done[r_o, 1].load())).end(r_o)
  else:
    r_s, r_o = UOp.range(rpw, 28), UOp.range(rpw, 32)
    w_lds = UOp.alloc((rpw, 2, waves_k), dtypes.float32, addrspace=AddrSpace.LOCAL)
    w_lds_r = w_lds.after(UOp.group(
      w_lds[r_s, 0, wave_k.valid(sub_l.eq(0))].store(_red_sub(acc_done[r_s, 0].load())),
      w_lds[r_s, 1, wave_k.valid(sub_l.eq(0))].store(_red_sub(acc_done[r_s, 1].load()))).end(r_s).barrier())
    wk_g, wk_u = UOp.range(waves_k, 12), UOp.range(waves_k, 13)
    g_tot = w_lds_r[r_o, 0, wk_g].load().reduce(wk_g, arg=(Ops.ADD, 0))
    u_tot = w_lds_r[r_o, 1, wk_u].load().reduce(wk_u, arg=(Ops.ADD, 0))
    st = _store_pair(row_base + r_o, wave_k.eq(0) & sub_l.eq(0), g_tot, u_tot).end(r_o)
  return st.end(lane, wave_k, rb).sink(arg=KernelInfo(name="dual_quant_gemv", opts_to_apply=()))

@functools.cache
def attn_gate(H:int, D_h:int, T_pad:int, *, attn_dt:DType, gate_dt:DType, out_dt:DType, interleaved_qg:bool=False) -> UOp:
  assert D_h % 4 == 0, f"attn_gate requires head_dim % 4 == 0, got {D_h}"
  out = _p(0, (1, T_pad, H * D_h), out_dt)
  attn, gate = _p(1, (1, H, T_pad, D_h), attn_dt), _p(2, (1, T_pad, H * (2 if interleaved_qg else 1) * D_h), gate_dt)
  total4 = (H * D_h) // 4
  waves = min(8, max(1, (total4 + 31) // 32))
  threads = waves * 32
  tok, blk = UOp.range(_vtok(T_pad, 3), 0, AxisType.GLOBAL), UOp.range((total4 + threads - 1) // threads, 1, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  i4 = blk * threads + wave * 32 + lane
  ok, d0 = i4 < total4, i4.minimum(total4 - 1) * 4
  h, dh = d0 // D_h, d0 % D_h
  av, gv = _amd_load(attn[0, h, tok, dh], 4), _amd_load(gate[0, tok, (h * 2 + 1) * D_h + dh if interleaved_qg else d0], 4)
  one = UOp.const(1.0, dtypes.float32)
  st = UOp.group(*(out[0, tok, (d0 + j).valid(ok)].store(
    (av[j].float() * (one + _fast_exp2(-gv[j].float() * LOG2E)).reciprocal()).cast(out_dt)) for j in range(4)))
  return st.end(lane, wave, blk, tok).sink(arg=KernelInfo(name="attn_gate", opts_to_apply=()))

@functools.cache
def swiglu(H_ffn:int, T_pad:int, *, gate_dt:DType, up_dt:DType, out_dt:DType) -> UOp:
  assert H_ffn % 4 == 0, f"swiglu requires hidden_dim % 4 == 0, got {H_ffn}"
  out, gate, up = _p(0, (1, T_pad, H_ffn), out_dt), _p(1, (1, T_pad, H_ffn), gate_dt), _p(2, (1, T_pad, H_ffn), up_dt)
  n4 = H_ffn // 4
  waves = min(8, max(1, (n4 + 31) // 32))
  threads = waves * 32
  tok, blk = UOp.range(_vtok(T_pad, 3), 0, AxisType.GLOBAL), UOp.range((n4 + threads - 1) // threads, 1, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  i4 = blk * threads + wave * 32 + lane
  ok, d0 = i4 < n4, i4.minimum(n4 - 1) * 4
  gv, uv = _amd_load(gate[0, tok, d0], 4), _amd_load(up[0, tok, d0], 4)
  one = UOp.const(1.0, dtypes.float32)
  st = UOp.group(*(out[0, tok, (d0 + j).valid(ok)].store(
    (gv[j].float() * (one + _fast_exp2(-gv[j].float() * LOG2E)).reciprocal() * uv[j].float()).cast(out_dt)) for j in range(4)))
  return st.end(lane, wave, blk, tok).sink(arg=KernelInfo(name="swiglu", opts_to_apply=()))

def _logits_head_partial(padded_vocab:int, vocab_size:int, *, scale:float=1.0, softcap:float=0.0, chunks:int=128, waves:int=8) -> UOp:
  out_i, out_v = _p(0, (1, chunks), dtypes.int32), _p(1, (1, chunks), dtypes.float32)
  logits, temp = _p(2, (1, padded_vocab), dtypes.float32), _p(3, (1,), dtypes.float32)
  seed, cnt = _p(4, (2,), dtypes.uint32), _p(5, (2,), dtypes.uint32)
  nt, inf_i, masks = waves * 32, UOp.const(0x7fffffff, dtypes.int32), (16, 8, 4, 2, 1)
  ln2, eps_u, inv24 = UOp.const(1.0 / LOG2E, dtypes.float32), UOp.const(1e-12, dtypes.float32), UOp.const(1.0 / 16777216.0, dtypes.float32)
  c = UOp.range(chunks, 0, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid, it = wave * 32 + lane, UOp.range((vocab_size + chunks * nt - 1) // (chunks * nt), 2)
  bv, bi = _reg((1,), -math.inf), (bi0 := UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)).after(bi0[0].store(inf_i))
  tv, sd = temp[0].load(), seed[0].load() ^ seed[1].load() ^ cnt[0].load() ^ cnt[1].load()
  use_temp = tv > UOp.const(0.0, dtypes.float32)
  ok, cv, ci = (idx := (it * chunks + c) * nt + tid) < vocab_size, bv.after(it)[0].load(), bi.after(it)[0].load()
  s0 = logits[0, idx.minimum(vocab_size - 1)].load()
  if scale != 1.0: s0 = s0 * UOp.const(scale, dtypes.float32)
  if softcap > 0.0:
    x_c = s0 * UOp.const(1.0 / softcap, dtypes.float32)
    e_c = _fast_exp2(x_c.abs() * UOp.const(-2.0 * LOG2E, dtypes.float32))
    s1 = (x_c < 0.0).where(-1.0, 1.0) * (1.0 - e_c) * (1.0 + e_c).reciprocal() * UOp.const(softcap, dtypes.float32)
  else:
    s1 = s0
  h = ((idx.cast(dtypes.uint32) ^ (sd * UOp.const(0x9e3779b9, dtypes.uint32))) * UOp.const(747796405, dtypes.uint32)
       + UOp.const(2891336453, dtypes.uint32))
  h = ((h >> ((h >> 28) + UOp.const(4, dtypes.uint32))) ^ h) * UOp.const(277803737, dtypes.uint32)
  h = (h >> 22) ^ h
  u_rand = ((h >> 8).cast(dtypes.float32) * inv24).maximum(eps_u)
  gumbel = -((-u_rand.log2() * ln2).maximum(eps_u).log2() * ln2)
  xv = use_temp.where(s1 * tv.maximum(eps_u).reciprocal() + gumbel, s1)
  xi = idx.cast(dtypes.int32)
  t = ok & ((xv > cv) | (xv.eq(cv) & (xi < ci)))
  upd = UOp.group(bv[0].store(t.where(xv, cv)), bi[0].store(t.where(xi, ci))).end(it)
  def _red(v:UOp, i:UOp, ms:tuple[int, ...]) -> tuple[UOp, UOp]:
    for m in ms:
      ov, oi = _lane_xor(v, m, dpp=True), _lane_xor(i, m, dpp=True)
      v, i = (tk := (ov > v) | (ov.eq(v) & (oi < i))).where(ov, v), tk.where(oi, i)
    return v, i
  wv, wi = _red(bv.after(upd)[0].load(), bi.after(upd)[0].load(), masks)
  lds_v, lds_i = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL), UOp.alloc((waves,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  b1 = UOp.group(lds_v[wave.valid(lane.eq(0))].store(wv), lds_i[wave.valid(lane.eq(0))].store(wi)).barrier()
  ok_w, lw, w0 = lane < waves, lane.minimum(waves - 1), wave.eq(0) & lane.eq(0)
  fv, fi = _red(ok_w.where(lds_v.after(b1)[lw].load(), -math.inf), ok_w.where(lds_i.after(b1)[lw].load(), inf_i),
                tuple(m for m in masks if m < waves))
  return UOp.group(out_i[UOp.const(0, dtypes.weakint).valid(w0), c].store(fi),
                   out_v[UOp.const(0, dtypes.weakint).valid(w0), c].store(fv)).end(lane, wave, c).sink(
    arg=KernelInfo(name="logits_head_part", opts_to_apply=()))

@functools.cache
def logits_head(padded_vocab:int, vocab_size:int, *, scale:float=1.0, softcap:float=0.0, chunks:int=128) -> UOp:
  po, pl = _p(0, (1, 1), dtypes.int32), _p(1, (1, padded_vocab), dtypes.float32)
  pt, psd, pcnt = _p(2, (1,), dtypes.float32), _p(3, (2,), dtypes.uint32), _p(4, (2,), dtypes.uint32)
  pv, pi = UOp.alloc((1, chunks), dtypes.float32, slot=0), UOp.alloc((1, chunks), dtypes.int32, slot=1)
  kp = _logits_head_partial(padded_vocab, vocab_size, scale=scale, softcap=softcap, chunks=chunks)
  kc = _argmax_kernel(po, None, _p(1, (1, chunks), dtypes.float32), _p(2, (1, chunks), dtypes.int32),
                      UOp.const(chunks, dtypes.weakint), 1, chunks // 32)
  cp = kp.call(pi, pv, pl, pt, psd, pcnt)
  return UOp.sink(kc.call(po, pv.after(cp), pi.after(cp)))

# --- gfx900 native Wave64 dual/MoE/Q8/dense decode kernels ---
def _g9_nat(c_src:str, *args:UOp) -> UOp:
  s = c_src.replace("{", "{{").replace("}", "}}")
  for i in range(len(args)): s = s.replace(f"@{i}@", f"{{{i}}}")
  return UOp.native(s, shape=(), dtype=dtypes.int32, fmt=True).call(*args, inline=False)

@functools.cache
def gfx900_q8_lds_gemv(out_features:int, in_features:int, raw_bytes:int, T_pad:int=1) -> UOp:
  # Vega 10 low-VGPR Q8_0 decode GEMV: stages half2 x in <=16 KiB LDS tiles + readfirstlane SADDR + dwordx4 aligned(2) + zero-barrier reduce.
  # Supports 64-lane/row (2048/4096/8192) and 32-lane/row (512, 2 rows/wave64), with weight reuse across T_pad in (1, 2, 3, 4).
  assert in_features in (512, 2048, 4096, 8192) and in_features % 32 == 0 and 1 <= T_pad <= 4
  out = _p(0, (1, T_pad, out_features), dtypes.float32)
  raw, x = _p(1, (raw_bytes,), dtypes.uint8), _p(2, (1, T_pad, in_features), dtypes.float32)
  row_u16 = (in_features // 32) * 17
  if in_features == 512:
    # 32 lanes/row (16 Q8_0 blocks = 32 half-blocks -> 1 step/row, 2 rows/wave64), LDS = T_pad * 1 KiB
    lds_n = in_features // 2
    n_waves = 1 if out_features <= 64 else 4
    wg_rows = n_waves * 2
    row_blks = (out_features + wg_rows - 1) // wg_rows
    n_wg = min(row_blks, 256)
    max_iters = (row_blks + n_wg - 1) // n_wg
    bid, tid = UOp.range(n_wg, 0, AxisType.GLOBAL), UOp.range(n_waves * 64, 1, AxisType.LOCAL)
    if T_pad == 1:
      src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
        typedef unsigned int _u4 __attribute__((ext_vector_type(4), aligned(2)));
        typedef float _f4 __attribute__((ext_vector_type(4)));
        const unsigned short* _raw = (const unsigned short*)(@0@); const float* _x = (const float*)(@1@); float* _out = (float*)(@2@);
        int _bid = (int)(@3@), _tid = (int)(@4@);
        __attribute__((shared)) unsigned int _xl[{lds_n}];
        for (int _k = _tid * 4; _k < {in_features}; _k += {n_waves * 64 * 4}) {{
          _f4 _xv = *(const _f4*)(_x + _k);
          _xl[_k >> 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.x, _xv.y));
          _xl[(_k >> 1) + 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.z, _xv.w)); }}
        __builtin_amdgcn_s_barrier();
        int _hw = _tid >> 5, _sub = _tid & 31, _h = _sub & 1, _blk = _sub >> 1, _xo = _sub * 8;
        _h2 _sc = __builtin_bit_cast(_h2, 0x20002000u), _bi = __builtin_bit_cast(_h2, 0xc880c880u);
        for (int _it = 0; _it < {max_iters}; ++_it) {{
          int _rblk = _bid + _it * {n_wg}; if (_rblk >= {row_blks}) break;
          int _row = _rblk * {wg_rows} + _hw; if (_row >= {out_features}) continue;
          const unsigned short* _rp = _raw + (long long)_row * {row_u16} + _blk * 17;
          float _d = (float)__builtin_bit_cast(_Float16, _rp[0]) * 128.0f;
          _u4 _wv = *(const _u4*)(_rp + 1 + _h * 8);
          _h2 _ha = __builtin_bit_cast(_h2, 0u);
          unsigned int _ws[4] = {{ _wv.x ^ 0x80808080u, _wv.y ^ 0x80808080u, _wv.z ^ 0x80808080u, _wv.w ^ 0x80808080u }};
          _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
            unsigned int _wm = _ws[_j];
            _h2 _w0 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _wm, 0x05010500u)), _sc, _bi);
            _h2 _w1 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _wm, 0x05030502u)), _sc, _bi);
            _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo + _j * 2]), _w0, _ha);
            _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo + _j * 2 + 1]), _w1, _ha); }}
          float _acc = ((float)_ha[0] + (float)_ha[1]) * _d;
          _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x401f));
          _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x201f));
          _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x101f));
          _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x081f));
          _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x041f));
          if (_sub == 0) _out[_row] = _acc; }} 0; }})"""
    else:
      src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
        typedef unsigned int _u4 __attribute__((ext_vector_type(4), aligned(2)));
        typedef float _f4 __attribute__((ext_vector_type(4)));
        const unsigned short* _raw = (const unsigned short*)(@0@); const float* _x = (const float*)(@1@); float* _out = (float*)(@2@);
        int _bid = (int)(@3@), _tid = (int)(@4@);
        __attribute__((shared)) unsigned int _xl[{T_pad * lds_n}];
        for (int _t = 0; _t < {T_pad}; ++_t) {{
          const float* _xt = _x + _t * {in_features};
          unsigned int* _xlt = _xl + _t * {lds_n};
          for (int _k = _tid * 4; _k < {in_features}; _k += {n_waves * 64 * 4}) {{
            _f4 _xv = *(const _f4*)(_xt + _k);
            _xlt[_k >> 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.x, _xv.y));
            _xlt[(_k >> 1) + 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.z, _xv.w)); }} }}
        __builtin_amdgcn_s_barrier();
        int _hw = _tid >> 5, _sub = _tid & 31, _h = _sub & 1, _blk = _sub >> 1, _xo = _sub * 8;
        _h2 _sc = __builtin_bit_cast(_h2, 0x20002000u), _bi = __builtin_bit_cast(_h2, 0xc880c880u);
        for (int _it = 0; _it < {max_iters}; ++_it) {{
          int _rblk = _bid + _it * {n_wg}; if (_rblk >= {row_blks}) break;
          int _row = _rblk * {wg_rows} + _hw; if (_row >= {out_features}) continue;
          const unsigned short* _rp = _raw + (long long)_row * {row_u16} + _blk * 17;
          float _d = (float)__builtin_bit_cast(_Float16, _rp[0]) * 128.0f;
          _u4 _wv = *(const _u4*)(_rp + 1 + _h * 8);
          _h2 _ha[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _ha[_t] = __builtin_bit_cast(_h2, 0u);
          unsigned int _ws[4] = {{ _wv.x ^ 0x80808080u, _wv.y ^ 0x80808080u, _wv.z ^ 0x80808080u, _wv.w ^ 0x80808080u }};
          _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
            unsigned int _wm = _ws[_j];
            _h2 _w0 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _wm, 0x05010500u)), _sc, _bi);
            _h2 _w1 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _wm, 0x05030502u)), _sc, _bi);
            _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{
              _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_t * {lds_n} + _xo + _j * 2]), _w0, _ha[_t]);
              _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_t * {lds_n} + _xo + _j * 2 + 1]), _w1, _ha[_t]); }} }}
          _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{
            float _a = ((float)_ha[_t][0] + (float)_ha[_t][1]) * _d;
            _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x401f));
            _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x201f));
            _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x101f));
            _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x081f));
            _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x041f));
            if (_sub == 0) _out[_t * {out_features} + _row] = _a; }} }} 0; }})"""
    tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
    kname = "gfx900_q8_lds_gemv" if T_pad == 1 else f"gfx900_q8_lds_gemv_t{T_pad}"
    return tok_r[0].store(_g9_nat(src, raw[0], x[0, 0, 0], out[0, 0, 0], bid, tid)).end(tid, bid).sink(
      arg=KernelInfo(name=kname, opts_to_apply=()))
  k_tile = in_features
  while k_tile > 2048 and T_pad * (k_tile // 2) * 4 > 16384: k_tile //= 2
  n_chunks = in_features // k_tile
  chunk_u16, steps, lds_n = (k_tile // 32) * 17, (k_tile // 32) // 32, k_tile // 2
  n_waves, n_wg_cap = (4, 65) if in_features == 8192 else (2, 256) if in_features == 4096 else (2, 512)
  row_blks = (out_features + n_waves - 1) // n_waves
  n_wg = min(row_blks, n_wg_cap)
  if 1009 <= n_wg <= 1024: n_wg = 1025
  max_iters = (row_blks + n_wg - 1) // n_wg
  bid, tid = UOp.range(n_wg, 0, AxisType.GLOBAL), UOp.range(n_waves * 64, 1, AxisType.LOCAL)
  if T_pad == 1:
    src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
      typedef unsigned int _u4 __attribute__((ext_vector_type(4), aligned(2)));
      typedef float _f4 __attribute__((ext_vector_type(4)));
      const unsigned short* _raw = (const unsigned short*)(@0@); const float* _x = (const float*)(@1@); float* _out = (float*)(@2@);
      int _bid = (int)(@3@), _tid = (int)(@4@);
      __attribute__((shared)) unsigned int _xl[{lds_n}];
      for (int _k = _tid * 4; _k < {in_features}; _k += {n_waves * 64 * 4}) {{
        _f4 _xv = *(const _f4*)(_x + _k);
        _xl[_k >> 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.x, _xv.y));
        _xl[(_k >> 1) + 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.z, _xv.w)); }}
      __builtin_amdgcn_s_barrier();
      int _w = _tid >> 6, _l = _tid & 63, _h = _l & 1;
      _h2 _sc = __builtin_bit_cast(_h2, 0x20002000u), _bi = __builtin_bit_cast(_h2, 0xc880c880u);
      for (int _it = 0; _it < {max_iters}; ++_it) {{
        int _rblk = _bid + _it * {n_wg}; if (_rblk >= {row_blks}) break;
        int _row = _rblk * {n_waves} + _w; if (_row >= {out_features}) continue;
        const unsigned short* _rbase = _raw + (long long)__builtin_amdgcn_readfirstlane(_row) * {row_u16};
        int _st = __builtin_amdgcn_readfirstlane(_row & {steps - 1});
        float _acc = 0.0f;
        _Pragma("unroll 1") for (int _s = 0; _s < {steps}; ++_s) {{
          int _si = (_s + _st) & {steps - 1};
          int _ch = _l + _si * 64; int _blk = _ch >> 1;
          const unsigned short* _rp = _rbase + _blk * 17;
          float _d = (float)__builtin_bit_cast(_Float16, _rp[0]) * 128.0f;
          _u4 _wv = *(const _u4*)(_rp + 1 + _h * 8);
          int _xo = _ch * 8; _h2 _ha = __builtin_bit_cast(_h2, 0u);
          unsigned int _ws[4] = {{ _wv.x ^ 0x80808080u, _wv.y ^ 0x80808080u, _wv.z ^ 0x80808080u, _wv.w ^ 0x80808080u }};
          _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
            unsigned int _wm = _ws[_j];
            _h2 _w0 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _wm, 0x05010500u)), _sc, _bi);
            _h2 _w1 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _wm, 0x05030502u)), _sc, _bi);
            _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo + _j * 2]), _w0, _ha);
            _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo + _j * 2 + 1]), _w1, _ha); }}
          _acc = __builtin_fmaf((float)_ha[0] + (float)_ha[1], _d, _acc); }}
        _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x401f));
        _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x201f));
        _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x101f));
        _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x081f));
        _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x041f));
        int _hi = __builtin_amdgcn_ds_bpermute(128, __builtin_bit_cast(int, _acc));
        if (_l == 0) _out[_row] = _acc + __builtin_bit_cast(float, _hi); }} 0; }})"""
  elif n_chunks == 1:
    src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
      typedef unsigned int _u4 __attribute__((ext_vector_type(4), aligned(2)));
      typedef float _f4 __attribute__((ext_vector_type(4)));
      const unsigned short* _raw = (const unsigned short*)(@0@); const float* _x = (const float*)(@1@); float* _out = (float*)(@2@);
      int _bid = (int)(@3@), _tid = (int)(@4@);
      __attribute__((shared)) unsigned int _xl[{T_pad * lds_n}];
      for (int _t = 0; _t < {T_pad}; ++_t) {{
        const float* _xt = _x + _t * {in_features};
        unsigned int* _xlt = _xl + _t * {lds_n};
        for (int _k = _tid * 4; _k < {in_features}; _k += {n_waves * 64 * 4}) {{
          _f4 _xv = *(const _f4*)(_xt + _k);
          _xlt[_k >> 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.x, _xv.y));
          _xlt[(_k >> 1) + 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.z, _xv.w)); }} }}
      __builtin_amdgcn_s_barrier();
      int _w = _tid >> 6, _l = _tid & 63, _h = _l & 1;
      _h2 _sc = __builtin_bit_cast(_h2, 0x20002000u), _bi = __builtin_bit_cast(_h2, 0xc880c880u);
      for (int _it = 0; _it < {max_iters}; ++_it) {{
        int _rblk = _bid + _it * {n_wg}; if (_rblk >= {row_blks}) break;
        int _row = _rblk * {n_waves} + _w; if (_row >= {out_features}) continue;
        const unsigned short* _rbase = _raw + (long long)__builtin_amdgcn_readfirstlane(_row) * {row_u16};
        int _st = __builtin_amdgcn_readfirstlane(_row & {steps - 1});
        float _acc[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _acc[_t] = 0.0f;
        _Pragma("unroll 1") for (int _s = 0; _s < {steps}; ++_s) {{
          int _si = (_s + _st) & {steps - 1};
          int _ch = _l + _si * 64; int _blk = _ch >> 1;
          const unsigned short* _rp = _rbase + _blk * 17;
          float _d = (float)__builtin_bit_cast(_Float16, _rp[0]) * 128.0f;
          _u4 _wv = *(const _u4*)(_rp + 1 + _h * 8);
          int _xo = _ch * 8;
          _h2 _ha[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _ha[_t] = __builtin_bit_cast(_h2, 0u);
          unsigned int _ws[4] = {{ _wv.x ^ 0x80808080u, _wv.y ^ 0x80808080u, _wv.z ^ 0x80808080u, _wv.w ^ 0x80808080u }};
          _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
            unsigned int _wm = _ws[_j];
            _h2 _w0 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _wm, 0x05010500u)), _sc, _bi);
            _h2 _w1 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _wm, 0x05030502u)), _sc, _bi);
            _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{
              _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_t * {lds_n} + _xo + _j * 2]), _w0, _ha[_t]);
              _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_t * {lds_n} + _xo + _j * 2 + 1]), _w1, _ha[_t]); }} }}
          _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t)
            _acc[_t] = __builtin_fmaf((float)_ha[_t][0] + (float)_ha[_t][1], _d, _acc[_t]); }}
        _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{
          float _a = _acc[_t];
          _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x401f));
          _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x201f));
          _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x101f));
          _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x081f));
          _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x041f));
          int _hi = __builtin_amdgcn_ds_bpermute(128, __builtin_bit_cast(int, _a));
          if (_l == 0) _out[_t * {out_features} + _row] = _a + __builtin_bit_cast(float, _hi); }} }} 0; }})"""
  else:
    # Chunked-K LDS staging (<=16 KiB LDS -> >=4 WGs/CU on Vega 10!).
    # When max_iters <= 4 (e.g. K=4096 N=2048 or K=8192 N=260), keep _kc outer so each x tile is staged ONCE per WG!
    if max_iters <= 4:
      src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
        typedef unsigned int _u4 __attribute__((ext_vector_type(4), aligned(2)));
        typedef float _f4 __attribute__((ext_vector_type(4)));
        const unsigned short* _raw = (const unsigned short*)(@0@); const float* _x = (const float*)(@1@); float* _out = (float*)(@2@);
        int _bid = (int)(@3@), _tid = (int)(@4@);
        __attribute__((shared)) unsigned int _xl[{T_pad * lds_n}];
        int _w = _tid >> 6, _l = _tid & 63, _h = _l & 1;
        _h2 _sc = __builtin_bit_cast(_h2, 0x20002000u), _bi = __builtin_bit_cast(_h2, 0xc880c880u);
        float _acc[{max_iters}][{T_pad}];
        _Pragma("unroll") for (int _it = 0; _it < {max_iters}; ++_it)
          _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _acc[_it][_t] = 0.0f;
        for (int _kc = 0; _kc < {n_chunks}; ++_kc) {{
          if (_kc > 0) __builtin_amdgcn_s_barrier();
          int _kci = (_kc + _bid) & {n_chunks - 1};
          int _kbase = _kci * {k_tile};
          for (int _t = 0; _t < {T_pad}; ++_t) {{
            const float* _xt = _x + _t * {in_features} + _kbase;
            unsigned int* _xlt = _xl + _t * {lds_n};
            for (int _k = _tid * 4; _k < {k_tile}; _k += {n_waves * 64 * 4}) {{
              _f4 _xv = *(const _f4*)(_xt + _k);
              _xlt[_k >> 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.x, _xv.y));
              _xlt[(_k >> 1) + 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.z, _xv.w)); }} }}
          __builtin_amdgcn_s_barrier();
          _Pragma("unroll") for (int _it = 0; _it < {max_iters}; ++_it) {{
            int _rblk = _bid + _it * {n_wg};
            if (_rblk < {row_blks}) {{
              int _row = _rblk * {n_waves} + _w;
              if (_row < {out_features}) {{
                const unsigned short* _rc = _raw + (long long)__builtin_amdgcn_readfirstlane(_row) * {row_u16} + _kci * {chunk_u16};
                int _st = __builtin_amdgcn_readfirstlane(_row & {steps - 1});
                _Pragma("unroll 1") for (int _s = 0; _s < {steps}; ++_s) {{
                  int _si = (_s + _st) & {steps - 1};
                  int _ch = _l + _si * 64; int _blk = _ch >> 1;
                  const unsigned short* _rp = _rc + _blk * 17;
                  float _d = (float)__builtin_bit_cast(_Float16, _rp[0]) * 128.0f;
                  _u4 _wv = *(const _u4*)(_rp + 1 + _h * 8);
                  int _xo = _ch * 8;
                  _h2 _ha[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _ha[_t] = __builtin_bit_cast(_h2, 0u);
                  unsigned int _ws[4] = {{ _wv.x ^ 0x80808080u, _wv.y ^ 0x80808080u, _wv.z ^ 0x80808080u, _wv.w ^ 0x80808080u }};
                  _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
                    unsigned int _wm = _ws[_j];
                    _h2 _w0 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _wm, 0x05010500u)), _sc, _bi);
                    _h2 _w1 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _wm, 0x05030502u)), _sc, _bi);
                    _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{
                      _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_t * {lds_n} + _xo + _j * 2]), _w0, _ha[_t]);
                      _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_t * {lds_n} + _xo + _j * 2 + 1]), _w1, _ha[_t]); }} }}
                  _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t)
                    _acc[_it][_t] = __builtin_fmaf((float)_ha[_t][0] + (float)_ha[_t][1], _d, _acc[_it][_t]); }} }} }} }} }}
        _Pragma("unroll") for (int _it = 0; _it < {max_iters}; ++_it) {{
          int _rblk = _bid + _it * {n_wg}; if (_rblk >= {row_blks}) break;
          int _row = _rblk * {n_waves} + _w; if (_row >= {out_features}) continue;
          _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{
            float _a = _acc[_it][_t];
            _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x401f));
            _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x201f));
            _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x101f));
            _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x081f));
            _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x041f));
            int _hi = __builtin_amdgcn_ds_bpermute(128, __builtin_bit_cast(int, _a));
            if (_l == 0) _out[_t * {out_features} + _row] = _a + __builtin_bit_cast(float, _hi); }} }} 0; }})"""
    else:
      src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
        typedef unsigned int _u4 __attribute__((ext_vector_type(4), aligned(2)));
        typedef float _f4 __attribute__((ext_vector_type(4)));
        const unsigned short* _raw = (const unsigned short*)(@0@); const float* _x = (const float*)(@1@); float* _out = (float*)(@2@);
        int _bid = (int)(@3@), _tid = (int)(@4@);
        __attribute__((shared)) unsigned int _xl[{T_pad * lds_n}];
        int _w = _tid >> 6, _l = _tid & 63, _h = _l & 1;
        _h2 _sc = __builtin_bit_cast(_h2, 0x20002000u), _bi = __builtin_bit_cast(_h2, 0xc880c880u);
        for (int _it = 0; _it < {max_iters}; ++_it) {{
          int _rblk = _bid + _it * {n_wg}; if (_rblk >= {row_blks}) break;
          int _row = _rblk * {n_waves} + _w;
          int _valid_row = (_row < {out_features});
          const unsigned short* _rbase = _raw + (long long)__builtin_amdgcn_readfirstlane(_valid_row ? _row : 0) * {row_u16};
          int _st = __builtin_amdgcn_readfirstlane(_row & {steps - 1});
          float _acc[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _acc[_t] = 0.0f;
          for (int _kc = 0; _kc < {n_chunks}; ++_kc) {{
            if (_kc > 0 || _it > 0) __builtin_amdgcn_s_barrier();
            int _kci = (_kc + _bid) & {n_chunks - 1};
            int _kbase = _kci * {k_tile};
            for (int _t = 0; _t < {T_pad}; ++_t) {{
              const float* _xt = _x + _t * {in_features} + _kbase;
              unsigned int* _xlt = _xl + _t * {lds_n};
              for (int _k = _tid * 4; _k < {k_tile}; _k += {n_waves * 64 * 4}) {{
                _f4 _xv = *(const _f4*)(_xt + _k);
                _xlt[_k >> 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.x, _xv.y));
                _xlt[(_k >> 1) + 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.z, _xv.w)); }} }}
            __builtin_amdgcn_s_barrier();
            if (_valid_row) {{
              const unsigned short* _rc = _rbase + _kci * {chunk_u16};
              _Pragma("unroll 1") for (int _s = 0; _s < {steps}; ++_s) {{
                int _si = (_s + _st) & {steps - 1};
                int _ch = _l + _si * 64; int _blk = _ch >> 1;
                const unsigned short* _rp = _rc + _blk * 17;
                float _d = (float)__builtin_bit_cast(_Float16, _rp[0]) * 128.0f;
                _u4 _wv = *(const _u4*)(_rp + 1 + _h * 8);
                int _xo = _ch * 8;
                _h2 _ha[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _ha[_t] = __builtin_bit_cast(_h2, 0u);
                unsigned int _ws[4] = {{ _wv.x ^ 0x80808080u, _wv.y ^ 0x80808080u, _wv.z ^ 0x80808080u, _wv.w ^ 0x80808080u }};
                _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
                  unsigned int _wm = _ws[_j];
                  _h2 _w0 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _wm, 0x05010500u)), _sc, _bi);
                  _h2 _w1 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _wm, 0x05030502u)), _sc, _bi);
                  _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{
                    _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_t * {lds_n} + _xo + _j * 2]), _w0, _ha[_t]);
                    _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_t * {lds_n} + _xo + _j * 2 + 1]), _w1, _ha[_t]); }} }}
                _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t)
                  _acc[_t] = __builtin_fmaf((float)_ha[_t][0] + (float)_ha[_t][1], _d, _acc[_t]); }} }} }}
          if (_valid_row) {{
            _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{
              float _a = _acc[_t];
              _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x401f));
              _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x201f));
              _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x101f));
              _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x081f));
              _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x041f));
              int _hi = __builtin_amdgcn_ds_bpermute(128, __builtin_bit_cast(int, _a));
              if (_l == 0) _out[_t * {out_features} + _row] = _a + __builtin_bit_cast(float, _hi); }} }} }} 0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  kname = "gfx900_q8_lds_gemv" if T_pad == 1 else f"gfx900_q8_lds_gemv_t{T_pad}"
  return tok_r[0].store(_g9_nat(src, raw[0], x[0, 0, 0], out[0, 0, 0], bid, tid)).end(tid, bid).sink(
    arg=KernelInfo(name=kname, opts_to_apply=()))

@functools.cache
def gfx900_dense_gemv(out_features:int, in_features:int, w_dt:DType, T_pad:int=1) -> UOp:
  # Vega 10 Wave64 K-staggered dealiased F32/BF16 GEMV (breaks 4KB/8KB HBM2 bank aliasing -> 360-429 GB/s!)
  assert w_dt in (dtypes.float32, dtypes.bfloat16) and in_features % 512 == 0 and out_features % 2 == 0 and 1 <= T_pad <= 4
  out, w, x = _p(0, (1, T_pad, out_features), w_dt), _p(1, (out_features, in_features), w_dt), _p(2, (1, T_pad, in_features), dtypes.float32)
  n_waves = 1 if out_features <= 256 else 2
  bid, tid = UOp.range(out_features // n_waves, 0, AxisType.GLOBAL), UOp.range(n_waves * 64, 1, AxisType.LOCAL)
  if T_pad == 1:
    if w_dt == dtypes.float32:
      steps = in_features // 256
      src = f"""({{ typedef float _f4 __attribute__((ext_vector_type(4)));
        const float* _w = (const float*)(@0@); const float* _x = (const float*)(@1@); float* _out = (float*)(@2@);
        int _bid = (int)(@3@), _tid = (int)(@4@); int _wi = _tid >> 6, _l = _tid & 63;
        int _row = _bid * {n_waves} + _wi;
        const float* _wr = _w + (long long)__builtin_amdgcn_readfirstlane(_row) * {in_features};
        float _acc = 0.0f; int _st = __builtin_amdgcn_readfirstlane(_row & {steps - 1});
        _Pragma("unroll") for (int _s = 0; _s < {steps}; ++_s) {{
          int _k = (((_s + _st) & {steps - 1}) * 64 + _l) * 4;
          _f4 _wv = *(const _f4*)(_wr + _k); _f4 _xv = *(const _f4*)(_x + _k);
          _acc = __builtin_fmaf(_wv.x, _xv.x, __builtin_fmaf(_wv.y, _xv.y, __builtin_fmaf(_wv.z, _xv.z, __builtin_fmaf(_wv.w, _xv.w, _acc)))); }}
        _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x401f));
        _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x201f));
        _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x101f));
        _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x081f));
        _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x041f));
        int _hi = __builtin_amdgcn_ds_bpermute(128, __builtin_bit_cast(int, _acc));
        if (_l == 0) _out[_row] = _acc + __builtin_bit_cast(float, _hi); 0; }})"""
    else:
      steps = in_features // 512
      src = f"""({{ typedef unsigned int _u4 __attribute__((ext_vector_type(4)));
        typedef float _f4 __attribute__((ext_vector_type(4)));
        const unsigned short* _w = (const unsigned short*)(@0@); const float* _x = (const float*)(@1@); unsigned short* _out = (unsigned short*)(@2@);
        int _bid = (int)(@3@), _tid = (int)(@4@); int _wi = _tid >> 6, _l = _tid & 63;
        int _row = _bid * {n_waves} + _wi;
        const unsigned short* _wr = _w + (long long)__builtin_amdgcn_readfirstlane(_row) * {in_features};
        float _acc = 0.0f; int _st = __builtin_amdgcn_readfirstlane(_row & {steps - 1});
        _Pragma("unroll") for (int _s = 0; _s < {steps}; ++_s) {{
          int _k = (((_s + _st) & {steps - 1}) * 64 + _l) * 8;
          _u4 _wv = *(const _u4*)(_wr + _k); _f4 _x0 = *(const _f4*)(_x + _k); _f4 _x1 = *(const _f4*)(_x + _k + 4);
          _acc = __builtin_fmaf(__builtin_bit_cast(float, (_wv.x & 0xffffu) << 16), _x0.x, _acc);
          _acc = __builtin_fmaf(__builtin_bit_cast(float, _wv.x & 0xffff0000u), _x0.y, _acc);
          _acc = __builtin_fmaf(__builtin_bit_cast(float, (_wv.y & 0xffffu) << 16), _x0.z, _acc);
          _acc = __builtin_fmaf(__builtin_bit_cast(float, _wv.y & 0xffff0000u), _x0.w, _acc);
          _acc = __builtin_fmaf(__builtin_bit_cast(float, (_wv.z & 0xffffu) << 16), _x1.x, _acc);
          _acc = __builtin_fmaf(__builtin_bit_cast(float, _wv.z & 0xffff0000u), _x1.y, _acc);
          _acc = __builtin_fmaf(__builtin_bit_cast(float, (_wv.w & 0xffffu) << 16), _x1.z, _acc);
          _acc = __builtin_fmaf(__builtin_bit_cast(float, _wv.w & 0xffff0000u), _x1.w, _acc); }}
        _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x401f));
        _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x201f));
        _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x101f));
        _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x081f));
        _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x041f));
        int _hi = __builtin_amdgcn_ds_bpermute(128, __builtin_bit_cast(int, _acc));
        if (_l == 0) {{ unsigned int _u = __builtin_bit_cast(unsigned int, _acc + __builtin_bit_cast(float, _hi)); _out[_row] = (unsigned short)((_u + 0x7fffu + ((_u >> 16) & 1u)) >> 16); }} 0; }})"""
  else:
    if w_dt == dtypes.float32:
      steps = in_features // 256
      src = f"""({{ typedef float _f4 __attribute__((ext_vector_type(4)));
        const float* _w = (const float*)(@0@); const float* _x = (const float*)(@1@); float* _out = (float*)(@2@);
        int _bid = (int)(@3@), _tid = (int)(@4@); int _wi = _tid >> 6, _l = _tid & 63;
        int _row = _bid * {n_waves} + _wi;
        const float* _wr = _w + (long long)__builtin_amdgcn_readfirstlane(_row) * {in_features};
        float _acc[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _acc[_t] = 0.0f;
        int _st = __builtin_amdgcn_readfirstlane(_row & {steps - 1});
        _Pragma("unroll") for (int _s = 0; _s < {steps}; ++_s) {{
          int _k = (((_s + _st) & {steps - 1}) * 64 + _l) * 4;
          _f4 _wv = *(const _f4*)(_wr + _k);
          _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{
            _f4 _xv = *(const _f4*)(_x + _t * {in_features} + _k);
            _acc[_t] = __builtin_fmaf(_wv.x, _xv.x, __builtin_fmaf(_wv.y, _xv.y, __builtin_fmaf(_wv.z, _xv.z, __builtin_fmaf(_wv.w, _xv.w, _acc[_t])))); }} }}
        _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{
          float _a = _acc[_t];
          _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x401f));
          _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x201f));
          _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x101f));
          _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x081f));
          _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x041f));
          int _hi = __builtin_amdgcn_ds_bpermute(128, __builtin_bit_cast(int, _a));
          if (_l == 0) _out[_t * {out_features} + _row] = _a + __builtin_bit_cast(float, _hi); }} 0; }})"""
    else:
      steps = in_features // 512
      src = f"""({{ typedef unsigned int _u4 __attribute__((ext_vector_type(4)));
        typedef float _f4 __attribute__((ext_vector_type(4)));
        const unsigned short* _w = (const unsigned short*)(@0@); const float* _x = (const float*)(@1@); unsigned short* _out = (unsigned short*)(@2@);
        int _bid = (int)(@3@), _tid = (int)(@4@); int _wi = _tid >> 6, _l = _tid & 63;
        int _row = _bid * {n_waves} + _wi;
        const unsigned short* _wr = _w + (long long)__builtin_amdgcn_readfirstlane(_row) * {in_features};
        float _acc[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _acc[_t] = 0.0f;
        int _st = __builtin_amdgcn_readfirstlane(_row & {steps - 1});
        _Pragma("unroll") for (int _s = 0; _s < {steps}; ++_s) {{
          int _k = (((_s + _st) & {steps - 1}) * 64 + _l) * 8;
          _u4 _wv = *(const _u4*)(_wr + _k);
          float _w0 = __builtin_bit_cast(float, (_wv.x & 0xffffu) << 16), _w1 = __builtin_bit_cast(float, _wv.x & 0xffff0000u);
          float _w2 = __builtin_bit_cast(float, (_wv.y & 0xffffu) << 16), _w3 = __builtin_bit_cast(float, _wv.y & 0xffff0000u);
          float _w4 = __builtin_bit_cast(float, (_wv.z & 0xffffu) << 16), _w5 = __builtin_bit_cast(float, _wv.z & 0xffff0000u);
          float _w6 = __builtin_bit_cast(float, (_wv.w & 0xffffu) << 16), _w7 = __builtin_bit_cast(float, _wv.w & 0xffff0000u);
          _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{
            _f4 _x0 = *(const _f4*)(_x + _t * {in_features} + _k); _f4 _x1 = *(const _f4*)(_x + _t * {in_features} + _k + 4);
            float _a = _acc[_t];
            _a = __builtin_fmaf(_w0, _x0.x, _a); _a = __builtin_fmaf(_w1, _x0.y, _a);
            _a = __builtin_fmaf(_w2, _x0.z, _a); _a = __builtin_fmaf(_w3, _x0.w, _a);
            _a = __builtin_fmaf(_w4, _x1.x, _a); _a = __builtin_fmaf(_w5, _x1.y, _a);
            _a = __builtin_fmaf(_w6, _x1.z, _a); _a = __builtin_fmaf(_w7, _x1.w, _a);
            _acc[_t] = _a; }} }}
        _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{
          float _a = _acc[_t];
          _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x401f));
          _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x201f));
          _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x101f));
          _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x081f));
          _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x041f));
          int _hi = __builtin_amdgcn_ds_bpermute(128, __builtin_bit_cast(int, _a));
          if (_l == 0) {{ unsigned int _u = __builtin_bit_cast(unsigned int, _a + __builtin_bit_cast(float, _hi)); _out[_t * {out_features} + _row] = (unsigned short)((_u + 0x7fffu + ((_u >> 16) & 1u)) >> 16); }} }} 0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  kname = f"gfx900_dense_gemv_{w_dt.name}" if T_pad == 1 else f"gfx900_dense_gemv_{w_dt.name}_t{T_pad}"
  return tok_r[0].store(_g9_nat(src, w[0, 0], x[0, 0, 0], out[0, 0, 0], bid, tid)).end(tid, bid).sink(
    arg=KernelInfo(name=kname, opts_to_apply=()))

@functools.cache
def gfx900_dual_quant_gemv(out_features:int, in_features:int, qt0:int, raw_bytes0:int, qt1:int, raw_bytes1:int, *,
                           do_swiglu:bool, T_pad:int=1) -> UOp:
  # Vega 10 Wave64 LDS-staged SADDR dual Q8_0/Q6_K decode GEMV (VDR=4 1-step for Q6_K K=2048!), weight-reusing for T_pad in (1, 2, 3)!
  from slopkernels.src.amd_gguf import Q8_0, Q6_K
  assert qt0 == qt1 and qt0 in (Q8_0, Q6_K) and in_features == 2048 and out_features % 2 == 0 and 1 <= T_pad <= 3
  s0 = 1 if do_swiglu else 2
  out0 = _p(0, (1, T_pad, out_features), dtypes.float32)
  out1 = None if do_swiglu else _p(1, (1, T_pad, out_features), dtypes.float32)
  raw0, raw1, x = _p(s0, (raw_bytes0,), dtypes.uint8), _p(s0 + 1, (raw_bytes1,), dtypes.uint8), _p(s0 + 2, (1, T_pad, in_features), dtypes.float32)
  n_waves = 2 if out_features <= 512 else 4
  row_blks = (out_features + n_waves - 1) // n_waves
  n_wg = min(row_blks, 256)
  max_iters = (row_blks + n_wg - 1) // n_wg
  bid, tid = UOp.range(n_wg, 0, AxisType.GLOBAL), UOp.range(n_waves * 64, 1, AxisType.LOCAL)
  out1_decl = "" if do_swiglu else "float* _out1 = (float*)(@6@);"
  if T_pad == 1:
    store_c = ("if (_l == 0) _out0[_row] = (_res[0] / (1.0f + __builtin_amdgcn_exp2f(-_res[0] * 1.4426950408889634f))) * _res[1];"
               if do_swiglu else "if (_l == 0) { _out0[_row] = _res[0]; _out1[_row] = _res[1]; }")
    if qt0 == Q8_0:
      row_u16 = (in_features // 32) * 17
      inner = f"""
        long long _roff = (long long)__builtin_amdgcn_readfirstlane(_row) * {row_u16};
        float _res[2];
        _Pragma("unroll 1") for (int _p = 0; _p < 2; ++_p) {{
          const unsigned short* _rb = ((_p == 0) ? _r0 : _r1) + _roff;
          float _tot = 0.0f;
          _Pragma("unroll 1") for (int _s = 0; _s < 2; ++_s) {{
            int _ch = _l + _s * 64; int _blk = _ch >> 1; int _h = _l & 1; int _xo = _ch * 8;
            const unsigned short* _rp = _rb + _blk * 17;
            float _d = (float)__builtin_bit_cast(_Float16, _rp[0]) * 128.0f;
            _u4 _wv = *(const _u4*)(_rp + 1 + _h * 8); _h2 _ha = __builtin_bit_cast(_h2, 0u);
            unsigned int _ws[4] = {{ _wv.x ^ 0x80808080u, _wv.y ^ 0x80808080u, _wv.z ^ 0x80808080u, _wv.w ^ 0x80808080u }};
            _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
              unsigned int _wm = _ws[_j];
              _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo + _j * 2]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _wm, 0x05010500u)), _sc, _bi), _ha);
              _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo + _j * 2 + 1]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _wm, 0x05030502u)), _sc, _bi), _ha); }}
            _tot = __builtin_fmaf((float)_ha[0] + (float)_ha[1], _d, _tot); }}
          _tot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _tot), 0x401f));
          _tot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _tot), 0x201f));
          _tot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _tot), 0x101f));
          _tot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _tot), 0x081f));
          _tot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _tot), 0x041f));
          int _hi = __builtin_amdgcn_ds_bpermute(128, __builtin_bit_cast(int, _tot));
          _res[_p] = _tot + __builtin_bit_cast(float, _hi); }}"""
      sc_bi = "_h2 _sc = __builtin_bit_cast(_h2, 0x20002000u), _bi = __builtin_bit_cast(_h2, 0xc880c880u);"
    else:
      row_u16 = (in_features // 256) * 105
      inner = f"""
        int _sb = _l >> 3, _l8 = _l & 7; int _nh = _l8 >> 2, _l4 = _l8 & 3; int _xbase = _sb * 128 + _nh * 64 + _l4 * 4;
        long long _roff = (long long)__builtin_amdgcn_readfirstlane(_row) * {row_u16};
        float _res[2];
        _Pragma("unroll 1") for (int _p = 0; _p < 2; ++_p) {{
          const unsigned short* _rp = ((_p == 0) ? _r0 : _r1) + _roff + _sb * 105;
          float _d = (float)__builtin_bit_cast(_Float16, _rp[104]) * 32.0f;
          _u2 _sc2 = *(const _u2*)(_rp + 96 + _nh * 4);
          _u2 _wl0 = *(const _u2*)(_rp + _nh * 32 + _l4 * 4);
          _u2 _wl1 = *(const _u2*)(_rp + _nh * 32 + 16 + _l4 * 4);
          _u2 _wh  = *(const _u2*)(_rp + 64 + _nh * 16 + _l4 * 4);
          int _sh = (_l4 >> 1) * 8;
          float _ss[4] = {{ (float)(signed char)(_sc2.x >> _sh) * _d, (float)(signed char)(_sc2.x >> (_sh + 16)) * _d,
                            (float)(signed char)(_sc2.y >> _sh) * _d, (float)(signed char)(_sc2.y >> (_sh + 16)) * _d }};
          unsigned int _qa[4] = {{ (_wl0.x & 0x0f0f0f0fu) | ((_wh.x & 0x03030303u) << 4), (_wl1.x & 0x0f0f0f0fu) | (((_wh.x >> 2) & 0x03030303u) << 4),
                                   ((_wl0.x >> 4) & 0x0f0f0f0fu) | (((_wh.x >> 4) & 0x03030303u) << 4), ((_wl1.x >> 4) & 0x0f0f0f0fu) | (((_wh.x >> 6) & 0x03030303u) << 4) }};
          unsigned int _qb[4] = {{ (_wl0.y & 0x0f0f0f0fu) | ((_wh.y & 0x03030303u) << 4), (_wl1.y & 0x0f0f0f0fu) | (((_wh.y >> 2) & 0x03030303u) << 4),
                                   ((_wl0.y >> 4) & 0x0f0f0f0fu) | (((_wh.y >> 4) & 0x03030303u) << 4), ((_wl1.y >> 4) & 0x0f0f0f0fu) | (((_wh.y >> 6) & 0x03030303u) << 4) }};
          float _tot = 0.0f;
          _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
            int _xo = _xbase + _j * 16;
            _h2 _a = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo + 0]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _qa[_j], 0x05010500u)), _sc, _bi), __builtin_bit_cast(_h2, 0u));
            _a = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo + 1]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _qa[_j], 0x05030502u)), _sc, _bi), _a);
            _a = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo + 2]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _qb[_j], 0x05010500u)), _sc, _bi), _a);
            _a = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo + 3]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _qb[_j], 0x05030502u)), _sc, _bi), _a);
            _tot = __builtin_fmaf((float)_a[0] + (float)_a[1], _ss[_j], _tot); }}
          _tot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _tot), 0x401f));
          _tot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _tot), 0x201f));
          _tot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _tot), 0x101f));
          _tot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _tot), 0x081f));
          _tot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _tot), 0x041f));
          int _hi = __builtin_amdgcn_ds_bpermute(128, __builtin_bit_cast(int, _tot));
          _res[_p] = _tot + __builtin_bit_cast(float, _hi); }}"""
      sc_bi = "_h2 _sc = __builtin_bit_cast(_h2, 0x28002800u), _bi = __builtin_bit_cast(_h2, 0xd020d020u);"
    lds_load = f"""__attribute__((shared)) unsigned int _xl[1024];
      for (int _k = _tid * 4; _k < 2048; _k += {n_waves * 64 * 4}) {{
        _f4 _xv = *(const _f4*)(_x + _k);
        _xl[_k >> 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.x, _xv.y));
        _xl[(_k >> 1) + 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.z, _xv.w)); }}"""
  else:
    store_c = (f"""if (_l == 0) {{ _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t)
      _out0[_t * {out_features} + _row] = (_res[0][_t] / (1.0f + __builtin_amdgcn_exp2f(-_res[0][_t] * 1.4426950408889634f))) * _res[1][_t]; }}"""
      if do_swiglu else f"""if (_l == 0) {{ _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{
      _out0[_t * {out_features} + _row] = _res[0][_t]; _out1[_t * {out_features} + _row] = _res[1][_t]; }} }}""")
    if qt0 == Q8_0:
      row_u16 = (in_features // 32) * 17
      inner = f"""
        long long _roff = (long long)__builtin_amdgcn_readfirstlane(_row) * {row_u16};
        float _res[2][{T_pad}];
        _Pragma("unroll 1") for (int _p = 0; _p < 2; ++_p) {{
          const unsigned short* _rb = ((_p == 0) ? _r0 : _r1) + _roff;
          float _tot[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _tot[_t] = 0.0f;
          _Pragma("unroll 1") for (int _s = 0; _s < 2; ++_s) {{
            int _ch = _l + _s * 64; int _blk = _ch >> 1; int _h = _l & 1; int _xo = _ch * 8;
            const unsigned short* _rp = _rb + _blk * 17;
            float _d = (float)__builtin_bit_cast(_Float16, _rp[0]) * 128.0f;
            _u4 _wv = *(const _u4*)(_rp + 1 + _h * 8);
            _h2 _ha[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _ha[_t] = __builtin_bit_cast(_h2, 0u);
            unsigned int _ws[4] = {{ _wv.x ^ 0x80808080u, _wv.y ^ 0x80808080u, _wv.z ^ 0x80808080u, _wv.w ^ 0x80808080u }};
            _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
              unsigned int _wm = _ws[_j];
              _h2 _w0 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _wm, 0x05010500u)), _sc, _bi);
              _h2 _w1 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _wm, 0x05030502u)), _sc, _bi);
              _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{
                _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_t * 1024 + _xo + _j * 2]), _w0, _ha[_t]);
                _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_t * 1024 + _xo + _j * 2 + 1]), _w1, _ha[_t]); }} }}
            _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t)
              _tot[_t] = __builtin_fmaf((float)_ha[_t][0] + (float)_ha[_t][1], _d, _tot[_t]); }}
          _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{
            float _a = _tot[_t];
            _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x401f));
            _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x201f));
            _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x101f));
            _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x081f));
            _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x041f));
            int _hi = __builtin_amdgcn_ds_bpermute(128, __builtin_bit_cast(int, _a));
            _res[_p][_t] = _a + __builtin_bit_cast(float, _hi); }} }}"""
      sc_bi = "_h2 _sc = __builtin_bit_cast(_h2, 0x20002000u), _bi = __builtin_bit_cast(_h2, 0xc880c880u);"
    else:
      row_u16 = (in_features // 256) * 105
      inner = f"""
        int _sb = _l >> 3, _l8 = _l & 7; int _nh = _l8 >> 2, _l4 = _l8 & 3; int _xbase = _sb * 128 + _nh * 64 + _l4 * 4;
        long long _roff = (long long)__builtin_amdgcn_readfirstlane(_row) * {row_u16};
        float _res[2][{T_pad}];
        _Pragma("unroll 1") for (int _p = 0; _p < 2; ++_p) {{
          const unsigned short* _rp = ((_p == 0) ? _r0 : _r1) + _roff + _sb * 105;
          float _d = (float)__builtin_bit_cast(_Float16, _rp[104]) * 32.0f;
          _u2 _sc2 = *(const _u2*)(_rp + 96 + _nh * 4);
          _u2 _wl0 = *(const _u2*)(_rp + _nh * 32 + _l4 * 4);
          _u2 _wl1 = *(const _u2*)(_rp + _nh * 32 + 16 + _l4 * 4);
          _u2 _wh  = *(const _u2*)(_rp + 64 + _nh * 16 + _l4 * 4);
          int _sh = (_l4 >> 1) * 8;
          float _ss[4] = {{ (float)(signed char)(_sc2.x >> _sh) * _d, (float)(signed char)(_sc2.x >> (_sh + 16)) * _d,
                            (float)(signed char)(_sc2.y >> _sh) * _d, (float)(signed char)(_sc2.y >> (_sh + 16)) * _d }};
          unsigned int _qa[4] = {{ (_wl0.x & 0x0f0f0f0fu) | ((_wh.x & 0x03030303u) << 4), (_wl1.x & 0x0f0f0f0fu) | (((_wh.x >> 2) & 0x03030303u) << 4),
                                   ((_wl0.x >> 4) & 0x0f0f0f0fu) | (((_wh.x >> 4) & 0x03030303u) << 4), ((_wl1.x >> 4) & 0x0f0f0f0fu) | (((_wh.x >> 6) & 0x03030303u) << 4) }};
          unsigned int _qb[4] = {{ (_wl0.y & 0x0f0f0f0fu) | ((_wh.y & 0x03030303u) << 4), (_wl1.y & 0x0f0f0f0fu) | (((_wh.y >> 2) & 0x03030303u) << 4),
                                   ((_wl0.y >> 4) & 0x0f0f0f0fu) | (((_wh.y >> 4) & 0x03030303u) << 4), ((_wl1.y >> 4) & 0x0f0f0f0fu) | (((_wh.y >> 6) & 0x03030303u) << 4) }};
          float _tot[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _tot[_t] = 0.0f;
          _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
            int _xo = _xbase + _j * 16;
            _h2 _w0 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _qa[_j], 0x05010500u)), _sc, _bi);
            _h2 _w1 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _qa[_j], 0x05030502u)), _sc, _bi);
            _h2 _w2 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _qb[_j], 0x05010500u)), _sc, _bi);
            _h2 _w3 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _qb[_j], 0x05030502u)), _sc, _bi);
            _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{
              int _xt = _t * 1024 + _xo;
              _h2 _a = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xt + 0]), _w0, __builtin_bit_cast(_h2, 0u));
              _a = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xt + 1]), _w1, _a);
              _a = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xt + 2]), _w2, _a);
              _a = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xt + 3]), _w3, _a);
              _tot[_t] = __builtin_fmaf((float)_a[0] + (float)_a[1], _ss[_j], _tot[_t]); }} }}
          _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{
            float _a = _tot[_t];
            _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x401f));
            _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x201f));
            _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x101f));
            _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x081f));
            _a += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a), 0x041f));
            int _hi = __builtin_amdgcn_ds_bpermute(128, __builtin_bit_cast(int, _a));
            _res[_p][_t] = _a + __builtin_bit_cast(float, _hi); }} }}"""
      sc_bi = "_h2 _sc = __builtin_bit_cast(_h2, 0x28002800u), _bi = __builtin_bit_cast(_h2, 0xd020d020u);"
    lds_load = f"""__attribute__((shared)) unsigned int _xl[{T_pad * 1024}];
      for (int _t = 0; _t < {T_pad}; ++_t) {{
        const float* _xt = _x + _t * 2048; unsigned int* _xlt = _xl + _t * 1024;
        for (int _k = _tid * 4; _k < 2048; _k += {n_waves * 64 * 4}) {{
          _f4 _xv = *(const _f4*)(_xt + _k);
          _xlt[_k >> 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.x, _xv.y));
          _xlt[(_k >> 1) + 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.z, _xv.w)); }} }}"""
  src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
    typedef unsigned int _u2 __attribute__((ext_vector_type(2), aligned(2)));
    typedef unsigned int _u4 __attribute__((ext_vector_type(4), aligned(2)));
    typedef float _f4 __attribute__((ext_vector_type(4)));
    const unsigned short* _r0 = (const unsigned short*)(@0@); const unsigned short* _r1 = (const unsigned short*)(@1@);
    const float* _x = (const float*)(@2@); float* _out0 = (float*)(@3@); {out1_decl}
    int _bid = (int)(@4@), _tid = (int)(@5@);
    {lds_load}
    __builtin_amdgcn_s_barrier();
    int _w = _tid >> 6, _l = _tid & 63; {sc_bi}
    for (int _it = 0; _it < {max_iters}; ++_it) {{
      int _rblk = _bid + _it * {n_wg}; if (_rblk >= {row_blks}) break;
      int _row = _rblk * {n_waves} + _w; if (_row >= {out_features}) continue;
      {inner}
      {store_c} }} 0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  cargs = [raw0[0], raw1[0], x[0, 0, 0], out0[0, 0, 0], bid, tid] + ([] if do_swiglu else [out1[0, 0, 0]])
  kname = "gfx900_dual_quant_gemv" if T_pad == 1 else f"gfx900_dual_quant_gemv_t{T_pad}"
  return tok_r[0].store(_g9_nat(src, *cargs)).end(tid, bid).sink(arg=KernelInfo(name=kname, opts_to_apply=()))

@functools.cache
def gfx900_moe_dual_swiglu(num_experts:int, topk:int, out_features:int, in_features:int, qt:int, raw_bytes:int, T_pad:int=1, *, soa:bool=False) -> UOp:
  # Vega 10 VDR=4 Q6_K / Q8_0 fused MoE gate + up + SwiGLU (supports T_pad in (1, 2, 3)!)
  from slopkernels.src.amd_gguf import Q6_K, Q8_0
  assert qt in (Q6_K, Q8_0) and in_features == 2048 and out_features % 4 == 0 and 1 <= T_pad <= 3
  out = _p(0, (1, T_pad, topk, out_features), dtypes.float32)
  raw_g, raw_u = _p(1, (raw_bytes,), dtypes.uint8), _p(2, (raw_bytes,), dtypes.uint8)
  sel, x = _p(3, (1, T_pad, topk), dtypes.int32), _p(4, (1, T_pad, in_features), dtypes.float32)
  n_waves, n_wg = 4, 256
  row_u16 = (in_features // 256) * 105 if qt == Q6_K else (in_features // 32) * 17
  exp_u16 = out_features * row_u16
  row_blks = out_features // n_waves
  total_work = T_pad * topk * row_blks
  n_wg_e = min(total_work, n_wg)
  max_iters = (total_work + n_wg_e - 1) // n_wg_e
  bid, tid = UOp.range(n_wg_e, 0, AxisType.GLOBAL), UOp.range(n_waves * 64, 1, AxisType.LOCAL)
  lds_load = (f"""__attribute__((shared)) unsigned int _xl[1024];
    for (int _k = _tid * 4; _k < 2048; _k += {n_waves * 64 * 4}) {{
      _f4 _xv = *(const _f4*)(_x + _k);
      _xl[_k >> 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.x, _xv.y));
      _xl[(_k >> 1) + 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.z, _xv.w)); }}"""
    if T_pad == 1 else f"""__attribute__((shared)) unsigned int _xl[{T_pad * 1024}];
    for (int _t = 0; _t < {T_pad}; ++_t) {{
      const float* _xt = _x + _t * 2048; unsigned int* _xlt = _xl + _t * 1024;
      for (int _k = _tid * 4; _k < 2048; _k += {n_waves * 64 * 4}) {{
        _f4 _xv = *(const _f4*)(_xt + _k);
        _xlt[_k >> 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.x, _xv.y));
        _xlt[(_k >> 1) + 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.z, _xv.w)); }} }}""")
  t_off = "0" if T_pad == 1 else f"(_tes / {topk}) * 1024"
  if qt == Q6_K:
    sc_bi = "_h2 _sc = __builtin_bit_cast(_h2, 0x28002800u), _bi = __builtin_bit_cast(_h2, 0xd020d020u);"
    pre = "int _sb = _l >> 3, _l8 = _l & 7; int _nh = _l8 >> 2, _l4 = _l8 & 3; int _xbase = _sb * 128 + _nh * 64 + _l4 * 4;"
    n_sb_d = in_features // 256
    n_be_d = out_features * n_sb_d
    if soa:
      q6_load = f"""
        const unsigned short* _eb = ((_p == 0) ? _rg : _ru) + (long long)__builtin_amdgcn_readfirstlane(_exp) * {exp_u16};
        int _blk = _row * {n_sb_d} + _sb;
        float _d = (float)__builtin_bit_cast(_Float16, _eb[{n_be_d * 104} + _blk]) * 32.0f;
        _u2 _sc2 = *(const _u2a*)(_eb + {n_be_d * 96} + _blk * 8 + _nh * 4);
        _u2 _wl0 = *(const _u2a*)(_eb + _blk * 64 + _nh * 32 + _l4 * 4);
        _u2 _wl1 = *(const _u2a*)(_eb + _blk * 64 + _nh * 32 + 16 + _l4 * 4);
        _u2 _wh  = *(const _u2a*)(_eb + {n_be_d * 64} + _blk * 32 + _nh * 16 + _l4 * 4);"""
    else:
      q6_load = """
        const unsigned short* _rp = ((_p == 0) ? _rg : _ru) + _roff + _sb * 105;
        float _d = (float)__builtin_bit_cast(_Float16, _rp[104]) * 32.0f;
        _u2 _sc2 = *(const _u2*)(_rp + 96 + _nh * 4);
        _u2 _wl0 = *(const _u2*)(_rp + _nh * 32 + _l4 * 4);
        _u2 _wl1 = *(const _u2*)(_rp + _nh * 32 + 16 + _l4 * 4);
        _u2 _wh  = *(const _u2*)(_rp + 64 + _nh * 16 + _l4 * 4);"""
    pass_body = f"""{q6_load}
        int _sh = (_l4 >> 1) * 8;
        float _ss[4] = {{ (float)(signed char)(_sc2.x >> _sh) * _d, (float)(signed char)(_sc2.x >> (_sh + 16)) * _d,
                          (float)(signed char)(_sc2.y >> _sh) * _d, (float)(signed char)(_sc2.y >> (_sh + 16)) * _d }};
        unsigned int _qa[4] = {{ (_wl0.x & 0x0f0f0f0fu) | ((_wh.x & 0x03030303u) << 4), (_wl1.x & 0x0f0f0f0fu) | (((_wh.x >> 2) & 0x03030303u) << 4),
                                 ((_wl0.x >> 4) & 0x0f0f0f0fu) | (((_wh.x >> 4) & 0x03030303u) << 4), ((_wl1.x >> 4) & 0x0f0f0f0fu) | (((_wh.x >> 6) & 0x03030303u) << 4) }};
        unsigned int _qb[4] = {{ (_wl0.y & 0x0f0f0f0fu) | ((_wh.y & 0x03030303u) << 4), (_wl1.y & 0x0f0f0f0fu) | (((_wh.y >> 2) & 0x03030303u) << 4),
                                 ((_wl0.y >> 4) & 0x0f0f0f0fu) | (((_wh.y >> 4) & 0x03030303u) << 4), ((_wl1.y >> 4) & 0x0f0f0f0fu) | (((_wh.y >> 6) & 0x03030303u) << 4) }};
        float _tot = 0.0f;
        _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
          int _xo = _xto + _xbase + _j * 16;
          _h2 _a = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo + 0]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _qa[_j], 0x05010500u)), _sc, _bi), __builtin_bit_cast(_h2, 0u));
          _a = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo + 1]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _qa[_j], 0x05030502u)), _sc, _bi), _a);
          _a = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo + 2]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _qb[_j], 0x05010500u)), _sc, _bi), _a);
          _a = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo + 3]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _qb[_j], 0x05030502u)), _sc, _bi), _a);
          _tot = __builtin_fmaf((float)_a[0] + (float)_a[1], _ss[_j], _tot); }}"""
  else:
    sc_bi = "_h2 _sc = __builtin_bit_cast(_h2, 0x20002000u), _bi = __builtin_bit_cast(_h2, 0xc880c880u);"
    pre = "int _h = _l & 1;"
    pass_body = f"""
        const unsigned short* _rb = ((_p == 0) ? _rg : _ru) + _roff;
        float _tot = 0.0f;
        _Pragma("unroll 1") for (int _s = 0; _s < 2; ++_s) {{
          int _ch = _l + _s * 64; int _blk = _ch >> 1; int _xo = _xto + _ch * 8;
          const unsigned short* _rp = _rb + _blk * 17;
          float _d = (float)__builtin_bit_cast(_Float16, _rp[0]) * 128.0f;
          _u4 _wv = *(const _u4*)(_rp + 1 + _h * 8); _h2 _ha = __builtin_bit_cast(_h2, 0u);
          unsigned int _ws[4] = {{ _wv.x ^ 0x80808080u, _wv.y ^ 0x80808080u, _wv.z ^ 0x80808080u, _wv.w ^ 0x80808080u }};
          _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
            unsigned int _wm = _ws[_j];
            _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo + _j * 2]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _wm, 0x05010500u)), _sc, _bi), _ha);
            _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo + _j * 2 + 1]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _wm, 0x05030502u)), _sc, _bi), _ha); }}
          _tot = __builtin_fmaf((float)_ha[0] + (float)_ha[1], _d, _tot); }}"""
  src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
    typedef unsigned int _u2 __attribute__((ext_vector_type(2), aligned(2)));
    typedef unsigned int _u2a __attribute__((ext_vector_type(2), aligned(8)));
    typedef unsigned int _u4 __attribute__((ext_vector_type(4), aligned(2)));
    typedef float _f4 __attribute__((ext_vector_type(4)));
    const unsigned short* _rg = (const unsigned short*)(@0@); const unsigned short* _ru = (const unsigned short*)(@1@);
    const int* _sel = (const int*)(@2@); const float* _x = (const float*)(@3@); float* _out = (float*)(@4@);
    int _bid = (int)(@5@), _tid = (int)(@6@);
    {lds_load}
    __builtin_amdgcn_s_barrier();
    int _w = _tid >> 6, _l = _tid & 63; {pre} {sc_bi}
    for (int _it = 0; _it < {max_iters}; ++_it) {{
      int _wid = _bid + _it * {n_wg_e}; if (_wid >= {total_work}) break;
      int _tes = _wid / {row_blks}, _rblk = _wid % {row_blks};
      int _row = _rblk * {n_waves} + _w; int _exp = __builtin_amdgcn_readfirstlane(_sel[_tes]);
      if (_exp < 0 || _exp >= {num_experts}) {{ if (_l == 0) _out[_tes * {out_features} + _row] = 0.0f; continue; }}
      int _xto = {t_off};
      long long _roff = (long long)_exp * {exp_u16} + (long long)__builtin_amdgcn_readfirstlane(_row) * {row_u16};
      float _res[2];
      _Pragma("unroll 1") for (int _p = 0; _p < 2; ++_p) {{
        {pass_body}
        _tot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _tot), 0x401f));
        _tot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _tot), 0x201f));
        _tot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _tot), 0x101f));
        _tot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _tot), 0x081f));
        _tot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _tot), 0x041f));
        int _hi = __builtin_amdgcn_ds_bpermute(128, __builtin_bit_cast(int, _tot));
        _res[_p] = _tot + __builtin_bit_cast(float, _hi); }}
      if (_l == 0) _out[_tes * {out_features} + _row] = (_res[0] / (1.0f + __builtin_amdgcn_exp2f(-_res[0] * 1.4426950408889634f))) * _res[1]; }} 0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  kname = ("gfx900_moe_dual_swiglu" if (qt == Q6_K and T_pad == 1) else f"gfx900_moe_dual_swiglu_q{qt}_t{T_pad}") + ("_soa" if soa else "")
  return tok_r[0].store(_g9_nat(src, raw_g[0], raw_u[0], sel[0, 0, 0], x[0, 0, 0], out[0, 0, 0, 0], bid, tid)).end(tid, bid).sink(
    arg=KernelInfo(name=kname, opts_to_apply=()))

@functools.cache
def gfx900_moe_down_fused(num_experts:int, topk:int, out_features:int, in_features:int, raw_bytes:int, qt:int=14, T_pad:int=1, *, soa:bool=False) -> UOp:
  # Fused Q6_K / Q8_0 MoE down + probs weighted sum -> (1, T_pad, 1, out_features): LDS caches all T_pad * topk x_mid vectors once/WG!
  from slopkernels.src.amd_gguf import Q6_K, Q8_0
  assert qt in (Q6_K, Q8_0) and in_features == 512 and out_features % 8 == 0 and 1 <= T_pad <= 3
  out = _p(0, (1, T_pad, 1, out_features), dtypes.float32)
  raw = _p(1, (raw_bytes,), dtypes.uint8)
  sel, probs = _p(2, (1, T_pad, topk), dtypes.int32), _p(3, (1, T_pad, topk), dtypes.float32)
  x = _p(4, (1, T_pad, topk, in_features), dtypes.float32)
  n_waves = 4
  row_u16 = (in_features // 256) * 105 if qt == Q6_K else (in_features // 32) * 17
  exp_u16 = out_features * row_u16
  wg_rows = n_waves * 2  # 32 lanes/row -> 2 rows/wave64 -> 8 rows/WG
  row_blks = out_features // wg_rows
  total_work = T_pad * row_blks
  n_wg = min(total_work, 256)
  max_iters = (total_work + n_wg - 1) // n_wg
  bid, tid = UOp.range(n_wg, 0, AxisType.GLOBAL), UOp.range(n_waves * 64, 1, AxisType.LOCAL)
  if qt == Q6_K:
    sc_bi = "_h2 _sc = __builtin_bit_cast(_h2, 0x28002800u), _bi = __builtin_bit_cast(_h2, 0xd020d020u);"
    pre = "int _sb = _sub >> 4, _l16 = _sub & 15; int _nh = _l16 >> 3, _l4 = _l16 & 7; int _sh = (_l4 >> 2) * 8; int _xoff_e = _sb * 128 + _nh * 64 + _l4 * 2;"
    n_sb_df = in_features // 256
    n_be_df = out_features * n_sb_df
    if soa:
      df_load = f"""
        const unsigned short* _eb = _raw + (long long)_exp * {exp_u16};
        int _blk = _row * {n_sb_df} + _sb;
        float _d = (float)__builtin_bit_cast(_Float16, _eb[{n_be_df * 104} + _blk]) * 32.0f * _pw;
        _u2 _sc2 = *(const _u2a*)(_eb + {n_be_df * 96} + _blk * 8 + _nh * 4);
        unsigned int _wl0 = *(const unsigned int*)(_eb + _blk * 64 + _nh * 32 + _l4 * 2);
        unsigned int _wl1 = *(const unsigned int*)(_eb + _blk * 64 + _nh * 32 + 16 + _l4 * 2);
        unsigned int _wh  = *(const unsigned int*)(_eb + {n_be_df * 64} + _blk * 32 + _nh * 16 + _l4 * 2);"""
    else:
      df_load = f"""
        const unsigned short* _rp = _raw + (long long)_exp * {exp_u16} + _row_off + _sb * 105;
        float _d = (float)__builtin_bit_cast(_Float16, _rp[104]) * 32.0f * _pw;
        _u2 _sc2 = *(const _u2*)(_rp + 96 + _nh * 4);
        unsigned int _wl0 = *(const _u1*)(_rp + _nh * 32 + _l4 * 2);
        unsigned int _wl1 = *(const _u1*)(_rp + _nh * 32 + 16 + _l4 * 2);
        unsigned int _wh  = *(const _u1*)(_rp + 64 + _nh * 16 + _l4 * 2);"""
    exp_body = f"""{df_load}
        unsigned int _qs[4] = {{
          (_wl0 & 0x0f0f0f0fu) | ((_wh & 0x03030303u) << 4),
          (_wl1 & 0x0f0f0f0fu) | (((_wh >> 2) & 0x03030303u) << 4),
          ((_wl0 >> 4) & 0x0f0f0f0fu) | (((_wh >> 4) & 0x03030303u) << 4),
          ((_wl1 >> 4) & 0x0f0f0f0fu) | (((_wh >> 6) & 0x03030303u) << 4) }};
        float _ss[4] = {{
          (float)(signed char)(_sc2.x >> _sh) * _d, (float)(signed char)(_sc2.x >> (_sh + 16)) * _d,
          (float)(signed char)(_sc2.y >> _sh) * _d, (float)(signed char)(_sc2.y >> (_sh + 16)) * _d }};
        int _xb = _tes * {in_features // 2} + _xoff_e;
        _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
          unsigned int _q = _qs[_j];
          _h2 _w0 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _q, 0x05010500u)), _sc, _bi);
          _h2 _w1 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _q, 0x05030502u)), _sc, _bi);
          _h2 _a = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + _j * 16]), _w0, __builtin_bit_cast(_h2, 0u));
          _a = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + _j * 16 + 1]), _w1, _a);
          _acc = __builtin_fmaf((float)_a[0] + (float)_a[1], _ss[_j], _acc); }}"""
  else:
    sc_bi = "_h2 _sc = __builtin_bit_cast(_h2, 0x20002000u), _bi = __builtin_bit_cast(_h2, 0xc880c880u);"
    pre = "int _blk = _sub >> 1, _h = _sub & 1; int _xoff_e = _sub * 8;"
    exp_body = f"""
        const unsigned short* _rp = _raw + (long long)_exp * {exp_u16} + _row_off + _blk * 17;
        float _d = (float)__builtin_bit_cast(_Float16, _rp[0]) * 128.0f * _pw;
        _u4 _wv = *(const _u4*)(_rp + 1 + _h * 8);
        _h2 _ha = __builtin_bit_cast(_h2, 0u);
        unsigned int _ws[4] = {{ _wv.x ^ 0x80808080u, _wv.y ^ 0x80808080u, _wv.z ^ 0x80808080u, _wv.w ^ 0x80808080u }};
        int _xb = _tes * {in_features // 2} + _xoff_e;
        _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
          unsigned int _wm = _ws[_j];
          _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + _j * 2]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _wm, 0x05010500u)), _sc, _bi), _ha);
          _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + _j * 2 + 1]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _wm, 0x05030502u)), _sc, _bi), _ha); }}
        _acc = __builtin_fmaf((float)_ha[0] + (float)_ha[1], _d, _acc);"""
  src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
    typedef unsigned int _u1 __attribute__((aligned(2)));
    typedef unsigned int _u2 __attribute__((ext_vector_type(2), aligned(2)));
    typedef unsigned int _u2a __attribute__((ext_vector_type(2), aligned(8)));
    typedef unsigned int _u4 __attribute__((ext_vector_type(4), aligned(2)));
    typedef float _f4 __attribute__((ext_vector_type(4)));
    const unsigned short* _raw = (const unsigned short*)(@0@);
    const int* _sel = (const int*)(@1@); const float* _pr = (const float*)(@2@);
    const float* _x = (const float*)(@3@); float* _out = (float*)(@4@);
    int _bid = (int)(@5@), _tid = (int)(@6@);
    __attribute__((shared)) unsigned int _xl[{T_pad * topk * (in_features // 2)}];
    for (int _k = _tid * 4; _k < {T_pad * topk * in_features}; _k += {n_waves * 64 * 4}) {{
      _f4 _xv = *(const _f4*)(_x + _k);
      _xl[_k >> 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.x, _xv.y));
      _xl[(_k >> 1) + 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.z, _xv.w)); }}
    __builtin_amdgcn_s_barrier();
    int _hw = _tid >> 5, _sub = _tid & 31; {pre} {sc_bi}
    for (int _it = 0; _it < {max_iters}; ++_it) {{
      int _wid = _bid + _it * {n_wg}; if (_wid >= {total_work}) break;
      int _t = _wid / {row_blks}, _rblk = _wid % {row_blks};
      int _row = _rblk * {wg_rows} + _hw;
      long long _row_off = (long long)_row * {row_u16};
      float _acc = 0.0f;
      _Pragma("unroll 1") for (int _e = 0; _e < {topk}; ++_e) {{
        int _tes = _t * {topk} + _e;
        int _exp = __builtin_amdgcn_readfirstlane(_sel[_tes]);
        if (_exp < 0 || _exp >= {num_experts}) continue;
        float _pw = _pr[_tes];
        {exp_body} }}
      _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x401f));
      _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x201f));
      _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x101f));
      _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x081f));
      _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x041f));
      if (_sub == 0) _out[_t * {out_features} + _row] = _acc; }} 0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  kname = ("gfx900_moe_down_fused" if (qt == Q6_K and T_pad == 1) else f"gfx900_moe_down_fused_q{qt}_t{T_pad}") + ("_soa" if soa else "")
  return tok_r[0].store(_g9_nat(src, raw[0], sel[0, 0, 0], probs[0, 0, 0], x[0, 0, 0, 0], out[0, 0, 0, 0], bid, tid)).end(tid, bid).sink(
    arg=KernelInfo(name=kname, opts_to_apply=()))

@functools.cache
def logits_top_cands(padded_vocab:int, vocab_size:int, *, scale:float=1.0, softcap:float=0.0, chunks:int=128, per_chunk:int=4) -> UOp:
  # Single-pass GPU top-K candidate extractor for fast CPU top_k/top_p/min_p sampling:
  # 128 WGs x 256 threads scan vocab once into per-thread registers (100% coalesced, stride-rotated across chunks so powers-of-2 spread),
  # then extract exact per-WG top-per_chunk (val, idx) pairs into (2, chunks*per_chunk) uint32 = 4 KB. Exact global argmax guaranteed.
  out = _p(0, (2, chunks * per_chunk), dtypes.uint32)
  lg = _p(1, (1, padded_vocab), dtypes.float32)
  bid = UOp.range(chunks, 0, AxisType.GLOBAL)
  tid = UOp.range(256, 1, AxisType.LOCAL)
  max_steps = (vocab_size + chunks * 256 - 1) // (chunks * 256)
  scale_code = f"v *= {scale!r}f;" if scale != 1.0 else ""
  cap_code = f"v = tanhf(v / {softcap!r}f) * {softcap!r}f;" if softcap > 0.0 else ""
  code = (
    "({{ const float* _lg = (const float*)({0}); unsigned int* _out = (unsigned int*)({1}); "
    "int _b = (int)({2}), _t = (int)({3}); "
    "__attribute__((shared)) float _sv[256]; __attribute__((shared)) int _si[256]; "
    + f"float _vs[{max_steps}]; int _is[{max_steps}]; "
    + f"for (int _step = 0; _step < {max_steps}; ++_step) {{{{ "
    + f"int _bc = (_b + _step * 17) % {chunks}; int _idx = (_step * {chunks} + _bc) * 256 + _t; "
    + f"if (_idx < {vocab_size}) {{{{ float v = _lg[_idx]; {scale_code} {cap_code} _vs[_step] = v; _is[_step] = _idx; }}}} "
    + "else {{ _vs[_step] = -3.402823466e+38f; _is[_step] = 0; }} }} "
    + f"for (int _r = 0; _r < {per_chunk}; ++_r) {{{{ "
    + "float _bv = -3.402823466e+38f; int _bi = 0; int _bs = 0; "
    + f"for (int _step = 0; _step < {max_steps}; ++_step) {{{{ if (_vs[_step] > _bv) {{{{ _bv = _vs[_step]; _bi = _is[_step]; _bs = _step; }}}} }}}} "
    + "_sv[_t] = _bv; _si[_t] = _bi; __builtin_amdgcn_s_barrier(); "
    + "for (int _s = 128; _s > 0; _s >>= 1) {{ "
    + "if (_t < _s) {{ float _ov = _sv[_t + _s]; int _oi = _si[_t + _s]; "
    + "if (_ov > _sv[_t]) {{ _sv[_t] = _ov; _si[_t] = _oi; }} }} __builtin_amdgcn_s_barrier(); }} "
    + "if (_t == 0) {{ "
    + f"_out[_b * {per_chunk} + _r] = __builtin_bit_cast(unsigned int, _sv[0]); "
    + f"_out[{chunks * per_chunk} + _b * {per_chunk} + _r] = (unsigned int)_si[0]; }}}} "
    + "if (_bi == _si[0]) {{ _vs[_bs] = -3.402823466e+38f; }} __builtin_amdgcn_s_barrier(); }} 0; }})"
  )
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  call = UOp.native(code, shape=(), dtype=dtypes.int32, fmt=True).call(lg[0, 0], out[0, 0], bid, tid, inline=False)
  return tok_r[0].store(call).end(tid, bid).sink(arg=KernelInfo(name="logits_top_cands", opts_to_apply=()))

@functools.cache
def gfx900_gemm_dense(M_pad:int, N:int, K:int, w_dt:DType, x_dt:DType, out_dt:DType, *, native_dt:bool=False) -> UOp:
  # Vega 10 Wave64 v_pk_fma_f16 tiled F32/BF16/F16 dense prefill GEMM: BM=64, BN=64, BK=32, 256 threads (16x16), rm=4, rn=4.
  assert M_pad % 64 == 0 and N % 64 == 0 and K % 32 == 0 and w_dt in (dtypes.float32, dtypes.bfloat16, dtypes.half)
  out = _p(0, (1, M_pad, N), out_dt)
  w = _p(1, (N, K), w_dt if native_dt else (dtypes.uint16 if w_dt in (dtypes.bfloat16, dtypes.half) else dtypes.float32))
  x = _p(2, (1, M_pad, K), x_dt if native_dt else (dtypes.uint16 if x_dt in (dtypes.bfloat16, dtypes.half) else dtypes.float32))
  vt_v = _v(3, "valid_tokens")
  n_mb, n_nb, n_kb = M_pad // 64, N // 64, K // 32
  bid, tid = UOp.range(n_mb * n_nb, 0, AxisType.GLOBAL), UOp.range(256, 1, AxisType.LOCAL)
  def _ld4(ptr_e:str, dt:DType, dst:str) -> str:
    if dt == dtypes.float32:
      return f"""const float* _p = {ptr_e};
        _f4 _v0 = *(const _f4*)(_p); _f4 _v1 = *(const _f4*)(_p + 4);
        {dst}[_lo+0] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_v0.x, _v0.y));
        {dst}[_lo+1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_v0.z, _v0.w));
        {dst}[_lo+2] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_v1.x, _v1.y));
        {dst}[_lo+3] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_v1.z, _v1.w));"""
    if dt == dtypes.bfloat16:
      return f"""const unsigned short* _p = {ptr_e};
        _u4 _v = *(const _u4*)(_p);
        unsigned int _a[4] = {{ _v.x, _v.y, _v.z, _v.w }};
        _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
          float _f0 = __builtin_bit_cast(float, (_a[_j] & 0xffffu) << 16);
          float _f1 = __builtin_bit_cast(float, _a[_j] & 0xffff0000u);
          {dst}[_lo+_j] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_f0, _f1)); }}"""
    return f"""const unsigned int* _p = (const unsigned int*)({ptr_e});
      _u4 _v = *(const _u4*)(_p);
      {dst}[_lo+0]=_v.x; {dst}[_lo+1]=_v.y; {dst}[_lo+2]=_v.z; {dst}[_lo+3]=_v.w;"""
  w_t = "const float*" if w_dt == dtypes.float32 else "const unsigned short*"
  x_t = "const float*" if x_dt == dtypes.float32 else "const unsigned short*"
  o_t = "float*" if out_dt == dtypes.float32 else "unsigned short*"
  w_ld = _ld4(f"_w + (long long)(_nb * 64 + _lr) * {K} + _koff", w_dt, "_wl")
  x_ld = _ld4(f"_x + (long long)(_mb * 64 + _lr) * {K} + _koff", x_dt, "_xl")
  if out_dt == dtypes.float32: st_c = f"_out[(long long)_m * {N} + _n] = _acc[_r][_c];"
  elif out_dt == dtypes.bfloat16:
    st_c = f"{{ unsigned int _u = __builtin_bit_cast(unsigned int, _acc[_r][_c]); _out[(long long)_m * {N} + _n] = (unsigned short)((_u + 0x7fffu + ((_u >> 16) & 1u)) >> 16); }}"
  else: st_c = f"_out[(long long)_m * {N} + _n] = __builtin_bit_cast(unsigned short, (_Float16)_acc[_r][_c]);"
  src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
    typedef unsigned int _u4 __attribute__((ext_vector_type(4)));
    typedef float _f4 __attribute__((ext_vector_type(4)));
    {w_t} _w = ({w_t})(@0@); {x_t} _x = ({x_t})(@1@); {o_t} _out = ({o_t})(@2@);
    int _bid = (int)(@3@), _tid = (int)(@4@), _vtok = (int)(@5@);
    int _nb = _bid % {n_nb}, _mb = _bid / {n_nb};
    if (_mb * 64 < _vtok) {{
      int _ty = _tid >> 4, _tx = _tid & 15, _lr = _tid >> 2, _lc4 = _tid & 3;
      __attribute__((shared)) unsigned int _xl[64 * 18];
      __attribute__((shared)) unsigned int _wl[64 * 18];
      float _acc[4][4];
      _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) _acc[_r][_c] = 0.0f;
      int _x_ok = (_mb * 64 + _lr) < _vtok, _lo = _lr * 18 + _lc4 * 4;
      _Pragma("unroll 1") for (int _kb = 0; _kb < {n_kb}; ++_kb) {{
        int _koff = _kb * 32 + _lc4 * 8;
        if (_x_ok) {{ {x_ld} }} else {{ _xl[_lo]=0u; _xl[_lo+1]=0u; _xl[_lo+2]=0u; _xl[_lo+3]=0u; }}
        {{ {w_ld} }}
        __builtin_amdgcn_s_barrier();
        _h2 _ha[4][4];
        _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) _ha[_r][_c] = __builtin_bit_cast(_h2, 0u);
        _Pragma("unroll 2") for (int _kk = 0; _kk < 16; ++_kk) {{
          _h2 _xa[4], _wa[4];
          _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) _xa[_r] = __builtin_bit_cast(_h2, _xl[(_ty*4+_r)*18 + _kk]);
          _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) _wa[_c] = __builtin_bit_cast(_h2, _wl[(_tx*4+_c)*18 + _kk]);
          _Pragma("unroll") for (int _r = 0; _r < 4; ++_r)
            _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) _ha[_r][_c] = __builtin_elementwise_fma(_xa[_r], _wa[_c], _ha[_r][_c]); }}
        _Pragma("unroll") for (int _r = 0; _r < 4; ++_r)
          _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) _acc[_r][_c] += (float)_ha[_r][_c][0] + (float)_ha[_r][_c][1];
        __builtin_amdgcn_s_barrier(); }}
      _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) {{
        int _m = _mb * 64 + _ty * 4 + _r;
        if (_m < _vtok) {{ _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) {{ int _n = _nb * 64 + _tx * 4 + _c; {st_c} }} }} }} }}
    0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  dt_tags = tuple(UOp.const(0.0, dt) for dt in (dtypes.half, dtypes.bfloat16) if dt in (w.dtype, x.dtype, out.dtype))
  return tok_r[0].store(_g9_nat(src, w[0, 0], x[0, 0, 0], out[0, 0, 0], bid, tid, vt_v, *dt_tags)).end(tid, bid).sink(
    arg=KernelInfo(name=f"gfx900_gemm_dense_{w_dt.name}", opts_to_apply=()))

@functools.cache
def gfx900_moe_route(tok:int, E:int, bm:int=32) -> tuple[UOp, int]:
  from slopkernels.src import amd_gguf as _gguf
  from slopkernels import _t
  mt = tok // bm + E
  vt, vm, ve, vnd, vbm = _t("t", 1, 1<<20), _t("m", 1, 1<<20), _t("e", 1, 512), _t("nd", 1, 16), _t("bm", 1, 64)
  k_rt = _gguf._amd_moe_route_kernel(_p(0, (vt,), dtypes.int32), _p(1, (vm,), dtypes.int32), _p(2, (vm,), dtypes.int32),
                                     _p(3, (vm,), dtypes.int32), _p(4, (2,), dtypes.int32), _p(5, (vt,), dtypes.int32),
                                     num_experts=ve, ndev=vnd, bm=vbm, wave64=UOp.const(True, dtypes.bool))
  return k_rt.specialize(t=tok, m=mt, e=E, nd=1, bm=bm), mt

@functools.cache
def gfx900_moe_q6_bn128(M_tok:int, topk:int, x_slots:int, E:int, N:int, K:int, rb:int, mt:int, *, x_dt:DType=dtypes.float32) -> UOp:
  # Vega 10 Wave64 Q6_K MoE prefill GEMM: BM=32, BN=128, BK=128, rm=4, rn=4 (16 outputs/thread), 11 KiB LDS.
  # Supports native FP16 (bitcast uint16) or FP32 x, unrolled v_mad_mix_f32 scale-acc, float4 epilogue (107 VGPRs, 2 WGs/CU, 0 spills).
  assert N % 128 == 0 and K % 256 == 0 and x_slots in (1, topk) and x_dt in (dtypes.float32, dtypes.half)
  tok_tot, x_rows, x_share = M_tok * topk, M_tok * x_slots, topk // x_slots
  out = _p(0, (1, M_tok, topk, N), dtypes.float32)
  raw, x = _p(1, (rb,), dtypes.uint8), _p(2, (x_rows, K), x_dt)
  tok_idx, tile_exp = _p(3, (tok_tot,), dtypes.int32), _p(4, (mt,), dtypes.int32)
  tile_off, tile_cnt, total_tiles = _p(5, (mt,), dtypes.int32), _p(6, (mt,), dtypes.int32), _p(7, (2,), dtypes.int32)
  n_nt = N // 128
  max_work = mt * n_nt
  n_wg = min(max_work, 256)
  max_iters = (max_work + n_wg - 1) // n_wg
  bid, tid = UOp.range(n_wg, 0, AxisType.GLOBAL), UOp.range(256, 1, AxisType.LOCAL)
  n_hb, n_sb = K // 128, K // 256
  exp_u16, row_u16 = N * n_sb * 105, n_sb * 105
  if x_dt == dtypes.half:
    x_ptr_decl = "const unsigned int* _x = (const unsigned int*)(@1@);"
    x_base_decl = f"const unsigned int* _xbase = _x + (long long)_xrow * {K // 2} + _ag * 2;"
    x_ld_body = """_u2 _xv = *(const _u2a*)(_xbase + _kt * 16);
            _al[_ag * 2 + 0][_asw] = _xv.x;
            _al[_ag * 2 + 1][_asw] = _xv.y;"""
  else:
    x_ptr_decl = "const float* _x = (const float*)(@1@);"
    x_base_decl = f"const float* _xbase = _x + (long long)_xrow * {K} + _ag * 4;"
    x_ld_body = """_f4 _xv = *(const _f4*)(_xbase + _kt * 32);
            _al[_ag * 2 + 0][_asw] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.x, _xv.y));
            _al[_ag * 2 + 1][_asw] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.z, _xv.w));"""
  src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
    typedef unsigned int _u4 __attribute__((ext_vector_type(4), aligned(2)));
    typedef unsigned int _u2 __attribute__((ext_vector_type(2), aligned(2)));
    typedef unsigned int _u2a __attribute__((ext_vector_type(2), aligned(8)));
    typedef float _f4 __attribute__((ext_vector_type(4)));
    const unsigned short* _raw = (const unsigned short*)(@0@); {x_ptr_decl}
    const int* _tidx = (const int*)(@2@); const int* _texp = (const int*)(@3@);
    const int* _toff = (const int*)(@4@); const int* _tcnt = (const int*)(@5@);
    const int* _ttot = (const int*)(@6@); float* _out = (float*)(@7@);
    int _bid = (int)(@8@), _tid = (int)(@9@);
    int _dyn_work = _ttot[0] * {n_nt};
    int _w = _tid >> 6, _l = _tid & 63;
    int _m0 = (_w >> 1) * 16 + (_l >> 4) * 4, _n0 = (_w & 1) * 64 + (_l & 15) * 4;
    __attribute__((shared)) unsigned int _al[16][32];
    __attribute__((shared)) unsigned int _bl[16][128];
    __attribute__((shared)) float _sl[2][128];
    __attribute__((shared)) int _il[32];
    int _ar = _tid >> 3, _ag = _tid & 7; int _asw = _ar ^ (_ag << 2);
    int _br = _tid >> 1, _bg = _tid & 1; int _bsw = _br ^ (_bg << 3);
    _h2 _sc = __builtin_bit_cast(_h2, 0x28002800u), _bi = __builtin_bit_cast(_h2, 0xd020d020u);
    for (int _it = 0; _it < {max_iters}; ++_it) {{
      int _work = _bid + _it * {n_wg}; if (_work >= _dyn_work) break;
      int _tl = _work / {n_nt}, _nt = _work % {n_nt};
      int _exp = _texp[_tl], _off = _toff[_tl], _cnt = _tcnt[_tl];
      if (_tid < 32) _il[_tid] = (_tid < _cnt) ? _tidx[_off + _tid] : 0;
      __builtin_amdgcn_s_barrier();
      int _xrow = _il[_ar] / {x_share}, _a_ok = _ar < _cnt, _gn = _nt * 128 + _br;
      float _acc[16]; _Pragma("unroll") for (int _i = 0; _i < 16; ++_i) _acc[_i] = 0.0f;
      long long _eo = (long long)_exp * {exp_u16} + (long long)_gn * {row_u16};
      {x_base_decl}
      _Pragma("unroll 1") for (int _khb = 0; _khb < {n_hb}; ++_khb) {{
        int _hb_idx = (_khb + _bid) % {n_hb}; int _blk = _hb_idx >> 1, _hb = _hb_idx & 1;
        const unsigned short* _rp = _raw + _eo + (long long)_blk * 105;
        _u4 _q0 = *(const _u4*)(_rp + _hb * 32 + _bg * 8);
        _u4 _q1 = *(const _u4*)(_rp + _hb * 32 + 16 + _bg * 8);
        _u4 _qh = *(const _u4*)(_rp + 64 + _hb * 16 + _bg * 8);
        _u2 _sc2 = {{0u, 0u}}; float _df = 0.0f;
        if (_bg == 0) {{ _sc2 = *(const _u2*)(_rp + 96 + _hb * 4); _df = (float)__builtin_bit_cast(_Float16, _rp[104]) * 32.0f; }}
        _Pragma("unroll 1") for (int _sub = 0; _sub < 4; ++_sub) {{
          int _kt = _hb_idx * 4 + _sub;
          if (_a_ok) {{
            {x_ld_body} }}
          else {{ _al[_ag * 2 + 0][_asw] = 0u; _al[_ag * 2 + 1][_asw] = 0u; }}
          int _ql_sh = (_sub >= 2) ? 4 : 0, _qh_sh = _sub * 2;
          _u4 _qa = (_sub & 1) ? _q1 : _q0;
          unsigned int _us[4] = {{
            ((_qa.x >> _ql_sh) & 0x0f0f0f0fu) | (((_qh.x >> _qh_sh) & 0x03030303u) << 4),
            ((_qa.y >> _ql_sh) & 0x0f0f0f0fu) | (((_qh.y >> _qh_sh) & 0x03030303u) << 4),
            ((_qa.z >> _ql_sh) & 0x0f0f0f0fu) | (((_qh.z >> _qh_sh) & 0x03030303u) << 4),
            ((_qa.w >> _ql_sh) & 0x0f0f0f0fu) | (((_qh.w >> _qh_sh) & 0x03030303u) << 4) }};
          int _p0 = _bg * 8;
          _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
            _bl[_p0 + _j*2 + 0][_bsw] = __builtin_bit_cast(unsigned int, __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _us[_j], 0x05010500u)), _sc, _bi));
            _bl[_p0 + _j*2 + 1][_bsw] = __builtin_bit_cast(unsigned int, __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _us[_j], 0x05030502u)), _sc, _bi)); }}
          if (_bg == 0) {{
            unsigned int _sw = (_sub >= 2) ? _sc2.y : _sc2.x; int _sh0 = (_sub & 1) * 16;
            _sl[0][_br] = (float)(signed char)(_sw >> _sh0) * _df;
            _sl[1][_br] = (float)(signed char)(_sw >> (_sh0 + 8)) * _df; }}
          __builtin_amdgcn_s_barrier();
          _Pragma("unroll") for (int _h = 0; _h < 2; ++_h) {{
            _h2 _ha[16]; _Pragma("unroll") for (int _k = 0; _k < 16; ++_k) _ha[_k] = __builtin_bit_cast(_h2, 0u);
            _Pragma("unroll") for (int _pi = 0; _pi < 8; ++_pi) {{
              int _p = _h * 8 + _pi, _ms = _m0 ^ ((_p >> 1) << 2), _ns = _n0 ^ ((_p >> 3) << 3);
              _h2 _a[4] = {{ __builtin_bit_cast(_h2,_al[_p][_ms+0]), __builtin_bit_cast(_h2,_al[_p][_ms+1]), __builtin_bit_cast(_h2,_al[_p][_ms+2]), __builtin_bit_cast(_h2,_al[_p][_ms+3]) }};
              _h2 _b[4] = {{ __builtin_bit_cast(_h2,_bl[_p][_ns+0]), __builtin_bit_cast(_h2,_bl[_p][_ns+1]), __builtin_bit_cast(_h2,_bl[_p][_ns+2]), __builtin_bit_cast(_h2,_bl[_p][_ns+3]) }};
              _Pragma("unroll") for (int _i = 0; _i < 4; ++_i)
                _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) _ha[_i*4+_j] = __builtin_elementwise_fma(_a[_i], _b[_j], _ha[_i*4+_j]); }}
            _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
              float _sj = _sl[_h][_n0 + _j];
              _Pragma("unroll") for (int _i = 0; _i < 4; ++_i) {{
                unsigned int _hu = __builtin_bit_cast(unsigned int, _ha[_i*4+_j]);
                asm("v_mad_mix_f32 %0, %1, %2, %0 op_sel_hi:[1,0,0]" : "+v"(_acc[_i*4+_j]) : "v"(_hu), "v"(_sj));
                asm("v_mad_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(_acc[_i*4+_j]) : "v"(_hu), "v"(_sj)); }} }} }}
          __builtin_amdgcn_s_barrier(); }} }}
      _Pragma("unroll") for (int _i = 0; _i < 4; ++_i) {{
        if (_m0 + _i < _cnt) {{
          int _ti = _il[_m0 + _i];
          *(_f4*)(_out + (long long)_ti * {N} + _nt * 128 + _n0) = (_f4){{_acc[_i*4+0], _acc[_i*4+1], _acc[_i*4+2], _acc[_i*4+3]}}; }} }}
      __builtin_amdgcn_s_barrier(); }}
    0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  dt_tags = (UOp.const(0.0, dtypes.half),) if x_dt == dtypes.half else ()
  return tok_r[0].store(_g9_nat(src, raw[0], x[0, 0], tok_idx[0], tile_exp[0], tile_off[0], tile_cnt[0], total_tiles[0], out[0, 0, 0, 0], bid, tid, *dt_tags)).end(tid, bid).sink(
    arg=KernelInfo(name="gfx900_moe_q6_bn128", opts_to_apply=()))

@functools.cache
def gfx900_moe_q6_gu_swiglu(M_tok:int, topk:int, E:int, N:int, K:int, rb_g:int, rb_u:int, mt:int, *,
                            x_dt:DType=dtypes.half, out_dt:DType=dtypes.half) -> UOp:
  # Vega 10 Prefill v4 Wave64 fused Q6_K MoE gate + up + SwiGLU:
  # BM=32, BN=128, BK=128, rm=4, rn=4 (16 gate + 16 up outputs/thread), 17.5 KiB LDS, 125 VGPRs (2 WGs/CU), 0 spills!
  # Loads entire 32x128 X half-block ONCE into _al[64][32] via 2x global_load_dwordx4, reuses across gate & up passes,
  # fully unrolled inner FMA + v_mad_mix_f32, fused silu(gate)*up epilogue writing L2-resident FP16 (or FP32) x_mid.
  assert N % 128 == 0 and K % 256 == 0 and x_dt in (dtypes.half, dtypes.float32) and out_dt in (dtypes.half, dtypes.float32)
  tok_tot = M_tok * topk
  out = _p(0, (1, M_tok, topk, N), out_dt)
  raw_g, raw_u = _p(1, (rb_g,), dtypes.uint8), _p(2, (rb_u,), dtypes.uint8)
  x = _p(3, (M_tok, K), x_dt)
  tok_idx, tile_exp = _p(4, (tok_tot,), dtypes.int32), _p(5, (mt,), dtypes.int32)
  tile_off, tile_cnt, total_tiles = _p(6, (mt,), dtypes.int32), _p(7, (mt,), dtypes.int32), _p(8, (2,), dtypes.int32)
  n_nt = N // 128
  max_work = mt * n_nt
  n_wg = min(max_work, 256)
  max_iters = (max_work + n_wg - 1) // n_wg
  bid, tid = UOp.range(n_wg, 0, AxisType.GLOBAL), UOp.range(256, 1, AxisType.LOCAL)
  n_hb, n_sb = K // 128, K // 256
  exp_u16, row_u16 = N * n_sb * 105, n_sb * 105
  if x_dt == dtypes.half:
    x_decl = "const unsigned int* _x = (const unsigned int*)(@2@);"
    x_load = f"""int _xs = _ag >> 1, _xh = _ag & 1;
        int _xsw0 = _ar ^ ((_xh * 4 + 0) << 2), _xsw1 = _ar ^ ((_xh * 4 + 1) << 2);
        int _xsw2 = _ar ^ ((_xh * 4 + 2) << 2), _xsw3 = _ar ^ ((_xh * 4 + 3) << 2);
        int _xp0 = _xs * 16 + _xh * 8;
        if (_a_ok) {{
          const unsigned int* _xp = _x + (long long)_xrow * {K // 2} + _hb_idx * 64 + _ag * 8;
          _u4a _xv0 = *(const _u4a*)(_xp);
          _u4a _xv1 = *(const _u4a*)(_xp + 4);
          _al[_xp0 + 0][_xsw0] = _xv0.x; _al[_xp0 + 1][_xsw0] = _xv0.y;
          _al[_xp0 + 2][_xsw1] = _xv0.z; _al[_xp0 + 3][_xsw1] = _xv0.w;
          _al[_xp0 + 4][_xsw2] = _xv1.x; _al[_xp0 + 5][_xsw2] = _xv1.y;
          _al[_xp0 + 6][_xsw3] = _xv1.z; _al[_xp0 + 7][_xsw3] = _xv1.w; }}
        else {{
          _al[_xp0 + 0][_xsw0] = 0u; _al[_xp0 + 1][_xsw0] = 0u;
          _al[_xp0 + 2][_xsw1] = 0u; _al[_xp0 + 3][_xsw1] = 0u;
          _al[_xp0 + 4][_xsw2] = 0u; _al[_xp0 + 5][_xsw2] = 0u;
          _al[_xp0 + 6][_xsw3] = 0u; _al[_xp0 + 7][_xsw3] = 0u; }}"""
  else:
    x_decl = "const float* _x = (const float*)(@2@);"
    x_load = f"""int _asw = _ar ^ (_ag << 2);
        if (_a_ok) {{
          _Pragma("unroll") for (int _s = 0; _s < 4; ++_s) {{
            _f4 _xv = *(const _f4*)(_x + (long long)_xrow * {K} + (_hb_idx * 4 + _s) * 32 + _ag * 4);
            _al[_s * 16 + _ag * 2 + 0][_asw] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.x, _xv.y));
            _al[_s * 16 + _ag * 2 + 1][_asw] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.z, _xv.w)); }} }}
        else {{
          _Pragma("unroll") for (int _s = 0; _s < 4; ++_s) {{
            _al[_s * 16 + _ag * 2 + 0][_asw] = 0u; _al[_s * 16 + _ag * 2 + 1][_asw] = 0u; }} }}"""
  if out_dt == dtypes.half:
    out_decl = "unsigned int* _out = (unsigned int*)(@8@);"
    out_store = f"""long long _oo = (long long)_ti * {N // 2} + _nt * 64 + (_n0 >> 1);
          _out[_oo + 0] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_r[0], _r[1]));
          _out[_oo + 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_r[2], _r[3]));"""
  else:
    out_decl = "float* _out = (float*)(@8@);"
    out_store = f"*(_f4*)(_out + (long long)_ti * {N} + _nt * 128 + _n0) = (_f4){{_r[0], _r[1], _r[2], _r[3]}};"

  def _one_pass(raw_var:str, acc_var:str) -> str:
    return f"""{{
          const unsigned short* _rp = {raw_var} + _eo + (long long)_blk * 105;
          _u4 _q0 = *(const _u4*)(_rp + _hb * 32 + _bg * 8);
          _u4 _q1 = *(const _u4*)(_rp + _hb * 32 + 16 + _bg * 8);
          _u4 _qh = *(const _u4*)(_rp + 64 + _hb * 16 + _bg * 8);
          _u2 _sc2 = {{0u, 0u}}; float _df = 0.0f;
          if (_bg == 0) {{ _sc2 = *(const _u2*)(_rp + 96 + _hb * 4); _df = (float)__builtin_bit_cast(_Float16, _rp[104]) * 32.0f; }}
          _Pragma("unroll 1") for (int _sub = 0; _sub < 4; ++_sub) {{
            int _ql_sh = (_sub >= 2) ? 4 : 0, _qh_sh = _sub * 2;
            _u4 _qa = (_sub & 1) ? _q1 : _q0;
            unsigned int _us[4] = {{
              ((_qa.x >> _ql_sh) & 0x0f0f0f0fu) | (((_qh.x >> _qh_sh) & 0x03030303u) << 4),
              ((_qa.y >> _ql_sh) & 0x0f0f0f0fu) | (((_qh.y >> _qh_sh) & 0x03030303u) << 4),
              ((_qa.z >> _ql_sh) & 0x0f0f0f0fu) | (((_qh.z >> _qh_sh) & 0x03030303u) << 4),
              ((_qa.w >> _ql_sh) & 0x0f0f0f0fu) | (((_qh.w >> _qh_sh) & 0x03030303u) << 4) }};
            int _p0 = _bg * 8;
            _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
              _bl[_p0 + _j*2 + 0][_bsw] = __builtin_bit_cast(unsigned int, __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _us[_j], 0x05010500u)), _sc, _bi));
              _bl[_p0 + _j*2 + 1][_bsw] = __builtin_bit_cast(unsigned int, __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _us[_j], 0x05030502u)), _sc, _bi)); }}
            if (_bg == 0) {{
              unsigned int _sw = (_sub >= 2) ? _sc2.y : _sc2.x; int _sh0 = (_sub & 1) * 16;
              _sl[0][_br] = (float)(signed char)(_sw >> _sh0) * _df;
              _sl[1][_br] = (float)(signed char)(_sw >> (_sh0 + 8)) * _df; }}
            __builtin_amdgcn_s_barrier();
            int _ab = _sub * 16;
            _Pragma("unroll") for (int _h = 0; _h < 2; ++_h) {{
              _h2 _ha[16]; _Pragma("unroll") for (int _k = 0; _k < 16; ++_k) _ha[_k] = __builtin_bit_cast(_h2, 0u);
              _Pragma("unroll") for (int _pi = 0; _pi < 8; ++_pi) {{
                int _p = _h * 8 + _pi, _ms = _m0 ^ ((_p >> 1) << 2), _ns = _n0 ^ ((_p >> 3) << 3);
                _h2 _a[4] = {{ __builtin_bit_cast(_h2,_al[_ab+_p][_ms+0]), __builtin_bit_cast(_h2,_al[_ab+_p][_ms+1]), __builtin_bit_cast(_h2,_al[_ab+_p][_ms+2]), __builtin_bit_cast(_h2,_al[_ab+_p][_ms+3]) }};
                _h2 _b[4] = {{ __builtin_bit_cast(_h2,_bl[_p][_ns+0]), __builtin_bit_cast(_h2,_bl[_p][_ns+1]), __builtin_bit_cast(_h2,_bl[_p][_ns+2]), __builtin_bit_cast(_h2,_bl[_p][_ns+3]) }};
                _Pragma("unroll") for (int _i = 0; _i < 4; ++_i)
                  _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) _ha[_i*4+_j] = __builtin_elementwise_fma(_a[_i], _b[_j], _ha[_i*4+_j]); }}
              _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
                float _sj = _sl[_h][_n0 + _j];
                _Pragma("unroll") for (int _i = 0; _i < 4; ++_i) {{
                  unsigned int _hu = __builtin_bit_cast(unsigned int, _ha[_i*4+_j]);
                  asm("v_mad_mix_f32 %0, %1, %2, %0 op_sel_hi:[1,0,0]" : "+v"({acc_var}[_i*4+_j]) : "v"(_hu), "v"(_sj));
                  asm("v_mad_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"({acc_var}[_i*4+_j]) : "v"(_hu), "v"(_sj)); }} }} }}
            __builtin_amdgcn_s_barrier(); }} }}"""

  src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
    typedef unsigned int _u4 __attribute__((ext_vector_type(4), aligned(2)));
    typedef unsigned int _u4a __attribute__((ext_vector_type(4), aligned(16)));
    typedef unsigned int _u2 __attribute__((ext_vector_type(2), aligned(2)));
    typedef float _f4 __attribute__((ext_vector_type(4)));
    const unsigned short* _rg = (const unsigned short*)(@0@); const unsigned short* _ru = (const unsigned short*)(@1@);
    {x_decl}
    const int* _tidx = (const int*)(@3@); const int* _texp = (const int*)(@4@);
    const int* _toff = (const int*)(@5@); const int* _tcnt = (const int*)(@6@);
    const int* _ttot = (const int*)(@7@); {out_decl}
    int _bid = (int)(@9@), _tid = (int)(@10@);
    int _dyn_work = _ttot[0] * {n_nt};
    int _w = _tid >> 6, _l = _tid & 63;
    int _m0 = (_w >> 1) * 16 + (_l >> 4) * 4, _n0 = (_w & 1) * 64 + (_l & 15) * 4;
    __attribute__((shared)) unsigned int _al[64][32];
    __attribute__((shared)) unsigned int _bl[16][128];
    __attribute__((shared)) float _sl[2][128];
    __attribute__((shared)) int _il[32];
    int _ar = _tid >> 3, _ag = _tid & 7;
    int _br = _tid >> 1, _bg = _tid & 1; int _bsw = _br ^ (_bg << 3);
    _h2 _sc = __builtin_bit_cast(_h2, 0x28002800u), _bi = __builtin_bit_cast(_h2, 0xd020d020u);
    for (int _it = 0; _it < {max_iters}; ++_it) {{
      int _work = _bid + _it * {n_wg}; if (_work >= _dyn_work) break;
      int _tl = _work / {n_nt}, _nt = _work % {n_nt};
      int _exp = _texp[_tl], _off = _toff[_tl], _cnt = _tcnt[_tl];
      if (_tid < 32) _il[_tid] = (_tid < _cnt) ? _tidx[_off + _tid] : 0;
      __builtin_amdgcn_s_barrier();
      int _xrow = _il[_ar] / {topk}, _a_ok = _ar < _cnt, _gn = _nt * 128 + _br;
      float _acc_g[16], _acc_u[16];
      _Pragma("unroll") for (int _i = 0; _i < 16; ++_i) {{ _acc_g[_i] = 0.0f; _acc_u[_i] = 0.0f; }}
      long long _eo = (long long)_exp * {exp_u16} + (long long)_gn * {row_u16};
      _Pragma("unroll 1") for (int _khb = 0; _khb < {n_hb}; ++_khb) {{
        int _hb_idx = (_khb + _bid) % {n_hb}; int _blk = _hb_idx >> 1, _hb = _hb_idx & 1;
        {x_load}
        {_one_pass("_rg", "_acc_g")}
        {_one_pass("_ru", "_acc_u")} }}
      _Pragma("unroll") for (int _i = 0; _i < 4; ++_i) {{
        if (_m0 + _i < _cnt) {{
          int _ti = _il[_m0 + _i];
          float _r[4];
          _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
            float _gv = _acc_g[_i*4+_j];
            _r[_j] = _gv / (1.0f + __builtin_amdgcn_exp2f(-_gv * 1.4426950408889634f)) * _acc_u[_i*4+_j]; }}
          {out_store} }} }}
      __builtin_amdgcn_s_barrier(); }}
    0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  dt_tags = (UOp.const(0.0, dtypes.half),) if (x_dt == dtypes.half or out_dt == dtypes.half) else ()
  return tok_r[0].store(_g9_nat(src, raw_g[0], raw_u[0], x[0, 0], tok_idx[0], tile_exp[0], tile_off[0], tile_cnt[0], total_tiles[0],
                                out[0, 0, 0, 0], bid, tid, *dt_tags)).end(tid, bid).sink(
    arg=KernelInfo(name="gfx900_moe_q6_gu_swiglu", opts_to_apply=()))

@functools.cache
def gfx900_q6k_repack_soa(rb_total:int, n_blks_exp:int, chunk_e:int, *, reverse:bool=False) -> UOp:
  # Per-expert 4-plane SoA repack for 3D Q6_K MoE tensors [E, N, K] (same total bytes = E * n_blks_exp * 210):
  #   Plane 0 (ql):     offset 0,                n_blks_exp * 128 B (64 u16/blk, 128B-aligned)
  #   Plane 1 (qh):     offset n_blks_exp * 128, n_blks_exp *  64 B (32 u16/blk,  64B-aligned)
  #   Plane 2 (scales): offset n_blks_exp * 192, n_blks_exp *  16 B ( 8 u16/blk,  16B-aligned)
  #   Plane 3 (d):      offset n_blks_exp * 208, n_blks_exp *   2 B ( 1 u16/blk,   2B-aligned)
  # Repacks `chunk_e` experts starting at uint16 offset `off_u16` (= byte_off // 2) from `src` -> `dst` (bounded reusable scratch).
  exp_b = n_blks_exp * 210
  exp_u16 = n_blks_exp * 105
  dst = _p(0, (chunk_e * exp_b,), dtypes.uint8)
  src_t = _p(1, (rb_total,), dtypes.uint8)
  off_u16_v = _v(2, "repack_off_u16")
  total_blks = chunk_e * n_blks_exp
  n_wg = min(total_blks, 16384)
  max_iters = (total_blks + n_wg - 1) // n_wg
  bid, tid = UOp.range(n_wg, 0, AxisType.GLOBAL), UOp.range(128, 1, AxisType.LOCAL)
  if not reverse:
    body = f"""
      unsigned short _val = _src[(long long)_e * {exp_u16} + (long long)_b * 105 + _tid];
      unsigned short* _de = _dst + (long long)_e * {exp_u16};
      if (_tid < 64) _de[(long long)_b * 64 + _tid] = _val;
      else if (_tid < 96) _de[(long long){n_blks_exp} * 64 + (long long)_b * 32 + (_tid - 64)] = _val;
      else if (_tid < 104) _de[(long long){n_blks_exp} * 96 + (long long)_b * 8 + (_tid - 96)] = _val;
      else _de[(long long){n_blks_exp} * 104 + _b] = _val;"""
  else:
    body = f"""
      const unsigned short* _se = _src + (long long)_e * {exp_u16};
      unsigned short _val;
      if (_tid < 64) _val = _se[(long long)_b * 64 + _tid];
      else if (_tid < 96) _val = _se[(long long){n_blks_exp} * 64 + (long long)_b * 32 + (_tid - 64)];
      else if (_tid < 104) _val = _se[(long long){n_blks_exp} * 96 + (long long)_b * 8 + (_tid - 96)];
      else _val = _se[(long long){n_blks_exp} * 104 + _b];
      _dst[(long long)_e * {exp_u16} + (long long)_b * 105 + _tid] = _val;"""
  c_src = f"""({{
    unsigned short* __restrict__ _dst = (unsigned short*)(@0@);
    const unsigned short* __restrict__ _src = (const unsigned short*)(@1@) + (long long)(unsigned int)(int)(@2@);
    int _bid = (int)(@3@), _tid = (int)(@4@);
    if (_tid < 105) {{
      for (int _it = 0; _it < {max_iters}; ++_it) {{
        int _w = _bid + _it * {n_wg};
        if (_w >= {total_blks}) break;
        int _e = _w / {n_blks_exp}, _b = _w % {n_blks_exp};
        {body} }} }}
    0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  return tok_r[0].store(_g9_nat(c_src, dst[0], src_t[0], off_u16_v, bid, tid)).end(tid, bid).sink(
    arg=KernelInfo(name="gfx900_q6k_repack_soa_rev" if reverse else "gfx900_q6k_repack_soa", opts_to_apply=()))

@functools.cache
def gfx900_copy_chunk_back(rb_total:int, chunk_b:int) -> UOp:
  # Fast vectorized 16B copy of `chunk_b` bytes from scratch -> dst at uint16 offset `off_u16` (= byte_off // 2).
  assert chunk_b % 16 == 0
  dst = _p(0, (rb_total,), dtypes.uint8)
  src_t = _p(1, (chunk_b,), dtypes.uint8)
  off_u16_v = _v(2, "copy_off_u16")
  n_u4 = chunk_b // 16
  n_wg = min((n_u4 + 255) // 256, 4096)
  max_iters = (n_u4 + n_wg * 256 - 1) // (n_wg * 256)
  bid, tid = UOp.range(n_wg, 0, AxisType.GLOBAL), UOp.range(256, 1, AxisType.LOCAL)
  c_src = f"""({{
    typedef unsigned int _u4 __attribute__((ext_vector_type(4), aligned(2)));
    typedef unsigned int _u4a __attribute__((ext_vector_type(4), aligned(16)));
    unsigned char* __restrict__ _dst = (unsigned char*)(@0@) + ((long long)(unsigned int)(int)(@2@) << 1);
    const _u4a* __restrict__ _src = (const _u4a*)(@1@);
    int _bid = (int)(@3@), _tid = (int)(@4@);
    for (int _it = 0; _it < {max_iters}; ++_it) {{
      int _i = (_bid + _it * {n_wg}) * 256 + _tid;
      if (_i >= {n_u4}) break;
      *(_u4*)(_dst + (long long)_i * 16) = _src[_i]; }}
    0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  return tok_r[0].store(_g9_nat(c_src, dst[0], src_t[0], off_u16_v, bid, tid)).end(tid, bid).sink(
    arg=KernelInfo(name="gfx900_copy_chunk_back", opts_to_apply=()))

@functools.cache
def gfx900_moe_q6_soa(M_tok:int, topk:int, x_slots:int, E:int, N:int, K:int, rb_0:int, rb_1:int, mt:int, *,
                      bm:int=16, is_down:bool=False, x_dt:DType=dtypes.half, out_dt:DType=dtypes.half) -> UOp:
  # Vega 10 Prefill v5 4-Plane SoA Interleaved Dual-X Shared-Y Q6_K MoE Kernel:
  # - Unified for BOTH Fused Gate+Up+SwiGLU (is_down=False, BN=64, Dual-X={up,gate}) AND Down (is_down=True, BN=128, Dual-X={slab0,slab1})!
  # - SGPR 64-bit saddr global loads + pinned _tid prevent LLVM VGPR hoisting:
  #   bm=16: <=84 VGPRs (3 WGs/CU = +50% occupancy!), 18,752 B LDS, 0 B spills, dynamic nc_act=1..4.
  #   bm=32: <=120 VGPRs (2 WGs/CU), 20,864 B LDS, 0 B spills, dynamic nc_act=1..8.
  # - 100% coalesced 4-plane SoA global loads (ql/qh/sc/d) + 1-cycle DPP broadcast for d/sc/qh + exact Q6_K FP16 dequant + ds_read_b128!
  assert bm in (16, 32) and K % 256 == 0 and x_slots in (1, topk) and x_dt in (dtypes.half, dtypes.float32) and out_dt in (dtypes.half, dtypes.float32)
  BN = 128 if is_down else 64
  assert N % BN == 0
  tok_tot, x_rows, x_share = M_tok * topk, M_tok * x_slots, topk // x_slots
  n_nt, n_sb = N // BN, K // 256
  n_blks_exp = N * n_sb
  exp_b = n_blks_exp * 210
  nc_max = bm // 4
  max_work = mt * n_nt
  n_wg = min(max_work, 256)
  max_iters = (max_work + n_wg - 1) // n_wg
  bid, tid = UOp.range(n_wg, 0, AxisType.GLOBAL), UOp.range(256, 1, AxisType.LOCAL)
  out = _p(0, (1, M_tok, topk, N), out_dt)
  if is_down:
    raw0 = _p(1, (rb_0,), dtypes.uint8)
    x = _p(2, (x_rows, K), x_dt)
    tok_idx, tile_exp = _p(3, (tok_tot,), dtypes.int32), _p(4, (mt,), dtypes.int32)
    tile_off, tile_cnt, total_tiles = _p(5, (mt,), dtypes.int32), _p(6, (mt,), dtypes.int32), _p(7, (2,), dtypes.int32)
    p_off = 0
  else:
    raw0, raw1 = _p(1, (rb_0,), dtypes.uint8), _p(2, (rb_1,), dtypes.uint8)
    x = _p(3, (x_rows, K), x_dt)
    tok_idx, tile_exp = _p(4, (tok_tot,), dtypes.int32), _p(5, (mt,), dtypes.int32)
    tile_off, tile_cnt, total_tiles = _p(6, (mt,), dtypes.int32), _p(7, (mt,), dtypes.int32), _p(8, (2,), dtypes.int32)
    p_off = 1

  if x_dt == dtypes.half:
    x_ptr_decl = f"const unsigned int* __restrict__ _x = (const unsigned int*)(@{1 + p_off}@);"
    def _load_y_sub(sub_k_expr:str) -> str:
      l1 = f"""
        {{ int _tv = _tid; asm volatile("" : "+v"(_tv));
          int _t = _tv & 15, _r0 = _tv >> 4;
          int _xr0 = _il[_r0] / {x_share};
          _u2 _y0 = (_r0 < _cnt) ? *(const _u2a*)(_x + (long long)_xr0 * {K // 2} + ({sub_k_expr}) * 32 + _t * 2) : (_u2){{0u, 0u}};
          _ty.h2[_r0 * 16 + _t] = _y0;"""
      if bm == 32:
        l1 += f"""
          if (_cnt > 16) {{
            int _r1 = _r0 + 16;
            int _xr1 = _il[_r1] / {x_share};
            _u2 _y1 = (_r1 < _cnt) ? *(const _u2a*)(_x + (long long)_xr1 * {K // 2} + ({sub_k_expr}) * 32 + _t * 2) : (_u2){{0u, 0u}};
            _ty.h2[_r1 * 16 + _t] = _y1; }}"""
      return l1 + " }"
  else:
    x_ptr_decl = f"const float* __restrict__ _x = (const float*)(@{1 + p_off}@);"
    def _load_y_sub(sub_k_expr:str) -> str:
      l1 = f"""
        {{ int _tv = _tid; asm volatile("" : "+v"(_tv));
          int _t = _tv & 15, _r0 = _tv >> 4;
          int _xr0 = _il[_r0] / {x_share};
          _u2 _y0 = {{0u, 0u}};
          if (_r0 < _cnt) {{
            _f4 _xf = *(const _f4*)(_x + (long long)_xr0 * {K} + ({sub_k_expr}) * 64 + _t * 4);
            _y0 = (_u2){{ __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xf.x, _xf.y)),
                          __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xf.z, _xf.w)) }}; }}
          _ty.h2[_r0 * 16 + _t] = _y0;"""
      if bm == 32:
        l1 += f"""
          if (_cnt > 16) {{
            int _r1 = _r0 + 16;
            int _xr1 = _il[_r1] / {x_share};
            _u2 _y1 = {{0u, 0u}};
            if (_r1 < _cnt) {{
              _f4 _xf1 = *(const _f4*)(_x + (long long)_xr1 * {K} + ({sub_k_expr}) * 64 + _t * 4);
              _y1 = (_u2){{ __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xf1.x, _xf1.y)),
                            __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xf1.z, _xf1.w)) }}; }}
            _ty.h2[_r1 * 16 + _t] = _y1; }}"""
      return l1 + " }"

  def _unpack_x(sub_c:int, dpp_sc:int, dpp_qh:int) -> str:
    qh_expr0 = f"__builtin_amdgcn_update_dpp(_qh0[_idx], _qh0[_idx], {dpp_qh}, 0xf, 0xf, false)" if dpp_qh else "_qh0[_idx]"
    qh_expr1 = f"__builtin_amdgcn_update_dpp(_qh1[_idx], _qh1[_idx], {dpp_qh}, 0xf, 0xf, false)" if dpp_qh else "_qh1[_idx]"
    if sub_c == 0:
      q0_expr = "(_ql0[_idx] & 0x0F0F0F0Fu) | (((unsigned int)_qhd0 << _sh0) & 0x30303030u)"
      q1_expr = "(_ql1[_idx] & 0x0F0F0F0Fu) | (((unsigned int)_qhd1 << _sh0) & 0x30303030u)"
    else:
      q0_expr = "((_ql0[_idx] >> 4) & 0x0F0F0F0Fu) | (((unsigned int)_qhd0 >> _sh1) & 0x30303030u)"
      q1_expr = "((_ql1[_idx] >> 4) & 0x0F0F0F0Fu) | (((unsigned int)_qhd1 >> _sh1) & 0x30303030u)"
    return f"""
        {{ int _tv = _tid; asm volatile("" : "+v"(_tv));
          unsigned int _t = (unsigned int)(_tv & 15), _r0 = (unsigned int)(_tv >> 4);
          unsigned int _sh1 = (_t & 8u) >> 2, _sh0 = 4u - _sh1;
          unsigned int _scb = _t >> 2;
          unsigned int _sps = _scb | ((_scb + 4u) << 8);
          unsigned int _dst_b = _t * 65u + _r0;
          _h2 _m1152 = __builtin_bit_cast(_h2, 0xe480e480u);
          _h2 _sc6 = __builtin_bit_cast(_h2, 0x28002800u), _bi6 = __builtin_bit_cast(_h2, 0xd020d020u);
          _Pragma("unroll") for (int _b = 0; _b < 4; _b += 2) {{
            _h2 _d0 = (_b == 0) ? _d0_01 : _d0_23;
            _h2 _d1 = (_b == 0) ? _d1_01 : _d1_23;
            unsigned int _sa0 = (unsigned int)__builtin_amdgcn_mov_dpp((int)_sc0[_b+0], {dpp_sc}, 0xf, 0xf, true);
            unsigned int _sa1 = (unsigned int)__builtin_amdgcn_mov_dpp((int)_sc0[_b+1], {dpp_sc}, 0xf, 0xf, true);
            unsigned int _p0 = __builtin_amdgcn_perm(_sa1, _sa0, _sps) ^ 0x00008080u;
            _h2 _sc0p = _d0 * (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _p0, 0x05010500u)) + _m1152);
            unsigned int _sb0 = (unsigned int)__builtin_amdgcn_mov_dpp((int)_sc1[_b+0], {dpp_sc}, 0xf, 0xf, true);
            unsigned int _sb1 = (unsigned int)__builtin_amdgcn_mov_dpp((int)_sc1[_b+1], {dpp_sc}, 0xf, 0xf, true);
            unsigned int _p1 = __builtin_amdgcn_perm(_sb1, _sb0, _sps) ^ 0x00008080u;
            _h2 _sc1p = _d1 * (__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _p1, 0x05010500u)) + _m1152);
            unsigned int _sc0u = __builtin_bit_cast(unsigned int, _sc0p);
            unsigned int _sc1u = __builtin_bit_cast(unsigned int, _sc1p);
            _Pragma("unroll") for (int _k = 0; _k < 2; ++_k) {{
              int _idx = _b + _k;
              unsigned int _s0h = (_k == 0) ? ((_sc0u & 0xFFFFu) | ((_sc0u & 0xFFFFu) << 16)) : ((_sc0u >> 16) | (_sc0u & 0xFFFF0000u));
              unsigned int _s1h = (_k == 0) ? ((_sc1u & 0xFFFFu) | ((_sc1u & 0xFFFFu) << 16)) : ((_sc1u >> 16) | (_sc1u & 0xFFFF0000u));
              _h2 _s0 = __builtin_bit_cast(_h2, _s0h), _s1 = __builtin_bit_cast(_h2, _s1h);
              int _qhd0 = {qh_expr0};
              unsigned int _q0 = {q0_expr};
              _h2 _h0a = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _q0, 0x05010500u)), _sc6, _bi6) * _s0;
              _h2 _h0b = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _q0, 0x05030502u)), _sc6, _bi6) * _s0;
              int _qhd1 = {qh_expr1};
              unsigned int _q1 = {q1_expr};
              _h2 _h1a = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _q1, 0x05010500u)), _sc6, _bi6) * _s1;
              _h2 _h1b = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _q1, 0x05030502u)), _sc6, _bi6) * _s1;
              _tx[_dst_b + (unsigned int)(_idx * 16)] = (_u4){{
                __builtin_bit_cast(unsigned int, _h0a), __builtin_bit_cast(unsigned int, _h0b),
                __builtin_bit_cast(unsigned int, _h1a), __builtin_bit_cast(unsigned int, _h1b) }}; }} }} }}"""

  def _fma_step() -> str:
    def _fma_nc(nc:int) -> str:
      inner = ""
      for c in range(nc):
        inner += f"""
            {{ _u4 _yv = _ty.v4[({c} * 4 + _w) * 8 + _k4];
              unsigned int _yx = _yv.x, _yy = _yv.y, _yz = _yv.z, _yw = _yv.w;
              _a0[{c}] = __builtin_elementwise_fma(_u0, __builtin_bit_cast(_h2, _yx), _a0[{c}]); _a1[{c}] = __builtin_elementwise_fma(_g0, __builtin_bit_cast(_h2, _yx), _a1[{c}]);
              _a0[{c}] = __builtin_elementwise_fma(_u1, __builtin_bit_cast(_h2, _yy), _a0[{c}]); _a1[{c}] = __builtin_elementwise_fma(_g1, __builtin_bit_cast(_h2, _yy), _a1[{c}]);
              _a0[{c}] = __builtin_elementwise_fma(_u2, __builtin_bit_cast(_h2, _yz), _a0[{c}]); _a1[{c}] = __builtin_elementwise_fma(_g2, __builtin_bit_cast(_h2, _yz), _a1[{c}]);
              _a0[{c}] = __builtin_elementwise_fma(_u3, __builtin_bit_cast(_h2, _yw), _a0[{c}]); _a1[{c}] = __builtin_elementwise_fma(_g3, __builtin_bit_cast(_h2, _yw), _a1[{c}]); }}"""
      return f"""
        _Pragma("unroll 1") for (int _k4 = 0; _k4 < 8; ++_k4) {{
          _u4 _x01 = _tx[(2 * _k4 + 0) * 65 + _l];
          _u4 _x23 = _tx[(2 * _k4 + 1) * 65 + _l];
          unsigned int _x0x = _x01.x, _x0y = _x01.y, _x0z = _x01.z, _x0w = _x01.w;
          unsigned int _x2x = _x23.x, _x2y = _x23.y, _x2z = _x23.z, _x2w = _x23.w;
          _h2 _u0 = __builtin_bit_cast(_h2, _x0x), _u1 = __builtin_bit_cast(_h2, _x0y);
          _h2 _g0 = __builtin_bit_cast(_h2, _x0z), _g1 = __builtin_bit_cast(_h2, _x0w);
          _h2 _u2 = __builtin_bit_cast(_h2, _x2x), _u3 = __builtin_bit_cast(_h2, _x2y);
          _h2 _g2 = __builtin_bit_cast(_h2, _x2z), _g3 = __builtin_bit_cast(_h2, _x2w);
          {inner} }}"""
    if bm == 16:
      return f"""
        __builtin_amdgcn_s_barrier();
        {{ int _tv = _tid; asm volatile("" : "+v"(_tv));
          int _l = _tv & 63, _w = _tv >> 6;
          if (_cnt > 8) {{ {_fma_nc(4)} }} else if (_cnt > 4) {{ {_fma_nc(2)} }} else {{ {_fma_nc(1)} }} }}
        __builtin_amdgcn_s_barrier();"""
    else:
      return f"""
        __builtin_amdgcn_s_barrier();
        {{ int _tv = _tid; asm volatile("" : "+v"(_tv));
          int _l = _tv & 63, _w = _tv >> 6;
          if (_cnt > 16) {{
            _Pragma("unroll 1") for (int _k4 = 0; _k4 < 8; ++_k4) {{
              _u4 _x01 = _tx[(2 * _k4 + 0) * 65 + _l];
              _u4 _x23 = _tx[(2 * _k4 + 1) * 65 + _l];
              unsigned int _x0x = _x01.x, _x0y = _x01.y, _x0z = _x01.z, _x0w = _x01.w;
              unsigned int _x2x = _x23.x, _x2y = _x23.y, _x2z = _x23.z, _x2w = _x23.w;
              _h2 _u0 = __builtin_bit_cast(_h2, _x0x), _u1 = __builtin_bit_cast(_h2, _x0y);
              _h2 _g0 = __builtin_bit_cast(_h2, _x0z), _g1 = __builtin_bit_cast(_h2, _x0w);
              _h2 _u2 = __builtin_bit_cast(_h2, _x2x), _u3 = __builtin_bit_cast(_h2, _x2y);
              _h2 _g2 = __builtin_bit_cast(_h2, _x2z), _g3 = __builtin_bit_cast(_h2, _x2w);
              _Pragma("unroll") for (int _c = 0; _c < 8; ++_c) {{
                if (_c < _nc) {{
                  _u4 _yv = _ty.v4[(_c * 4 + _w) * 8 + _k4];
                  unsigned int _yx = _yv.x, _yy = _yv.y, _yz = _yv.z, _yw = _yv.w;
                  _a0[_c] = __builtin_elementwise_fma(_u0, __builtin_bit_cast(_h2, _yx), _a0[_c]);
                  _a1[_c] = __builtin_elementwise_fma(_g0, __builtin_bit_cast(_h2, _yx), _a1[_c]);
                  _a0[_c] = __builtin_elementwise_fma(_u1, __builtin_bit_cast(_h2, _yy), _a0[_c]);
                  _a1[_c] = __builtin_elementwise_fma(_g1, __builtin_bit_cast(_h2, _yy), _a1[_c]);
                  _a0[_c] = __builtin_elementwise_fma(_u2, __builtin_bit_cast(_h2, _yz), _a0[_c]);
                  _a1[_c] = __builtin_elementwise_fma(_g2, __builtin_bit_cast(_h2, _yz), _a1[_c]);
                  _a0[_c] = __builtin_elementwise_fma(_u3, __builtin_bit_cast(_h2, _yw), _a0[_c]);
                  _a1[_c] = __builtin_elementwise_fma(_g3, __builtin_bit_cast(_h2, _yw), _a1[_c]); }} }} }}
          }} else if (_cnt > 8) {{ {_fma_nc(4)} }} else {{ {_fma_nc(2)} }} }}
        __builtin_amdgcn_s_barrier();"""

  def _flush_acc() -> str:
    return f"""
        _Pragma("unroll") for (int _c = 0; _c < {nc_max}; ++_c) {{
          unsigned int _hu0 = __builtin_bit_cast(unsigned int, _a0[_c]);
          unsigned int _hu1 = __builtin_bit_cast(unsigned int, _a1[_c]);
          asm("v_mad_mix_f32 %0, %1, 1.0, %0 op_sel_hi:[1,0,0]" : "+v"(_s0[_c]) : "v"(_hu0));
          asm("v_mad_mix_f32 %0, %1, 1.0, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(_s0[_c]) : "v"(_hu0));
          asm("v_mad_mix_f32 %0, %1, 1.0, %0 op_sel_hi:[1,0,0]" : "+v"(_s1[_c]) : "v"(_hu1));
          asm("v_mad_mix_f32 %0, %1, 1.0, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(_s1[_c]) : "v"(_hu1));
          _a0[_c] = __builtin_bit_cast(_h2, 0u); _a1[_c] = __builtin_bit_cast(_h2, 0u); }}"""

  if is_down:
    raw_decls = "const unsigned char* __restrict__ _r0 = (const unsigned char*)(@0@);"
    base_init = f"""
      unsigned long long _e0p = (unsigned long long)(_r0 + (long long)_exp * {exp_b});
      unsigned long long _e0_s = ((unsigned long long)(unsigned int)__builtin_amdgcn_readfirstlane((int)(_e0p >> 32)) << 32) | (unsigned int)__builtin_amdgcn_readfirstlane((int)(_e0p & 0xFFFFFFFFull));
      unsigned long long _e1_s = _e0_s;
      unsigned int _off0 = (unsigned int)((_nt * 128) * {n_sb});
      unsigned int _off1 = (unsigned int)((_nt * 128 + 64) * {n_sb});"""
    out_decl = f"float* __restrict__ _out = (float*)(@{7 + p_off}@);"
    epilogue = f"""
      {{ int _tv = _tid; asm volatile("" : "+v"(_tv));
        int _l = _tv & 63, _w = _tv >> 6;
        int _n0 = _nt * 128 + _l, _n1 = _n0 + 64;
        _Pragma("unroll") for (int _c = 0; _c < {nc_max}; ++_c) {{
          int _col = _c * 4 + _w;
          if (_col < _cnt) {{
            int _ti = _il[_col];
            _out[(long long)_ti * {N} + _n0] = _s0[_c];
            _out[(long long)_ti * {N} + _n1] = _s1[_c]; }} }} }}"""
  else:
    raw_decls = "const unsigned char* __restrict__ _rg = (const unsigned char*)(@0@); const unsigned char* __restrict__ _ru = (const unsigned char*)(@1@);"
    base_init = f"""
      unsigned long long _e0p = (unsigned long long)(_ru + (long long)_exp * {exp_b});
      unsigned long long _e1p = (unsigned long long)(_rg + (long long)_exp * {exp_b});
      unsigned long long _e0_s = ((unsigned long long)(unsigned int)__builtin_amdgcn_readfirstlane((int)(_e0p >> 32)) << 32) | (unsigned int)__builtin_amdgcn_readfirstlane((int)(_e0p & 0xFFFFFFFFull));
      unsigned long long _e1_s = ((unsigned long long)(unsigned int)__builtin_amdgcn_readfirstlane((int)(_e1p >> 32)) << 32) | (unsigned int)__builtin_amdgcn_readfirstlane((int)(_e1p & 0xFFFFFFFFull));
      unsigned int _off0 = (unsigned int)((_nt * 64) * {n_sb});
      unsigned int _off1 = _off0;"""
    if out_dt == dtypes.half:
      out_decl = f"_Float16* __restrict__ _out = (_Float16*)(@{7 + p_off}@);"
      store_val = "_out[(long long)_ti * " + str(N) + " + _n0] = (_Float16)_rv;"
    else:
      out_decl = f"float* __restrict__ _out = (float*)(@{7 + p_off}@);"
      store_val = "_out[(long long)_ti * " + str(N) + " + _n0] = _rv;"
    epilogue = f"""
      {{ int _tv = _tid; asm volatile("" : "+v"(_tv));
        int _l = _tv & 63, _w = _tv >> 6;
        int _n0 = _nt * 64 + _l;
        _Pragma("unroll") for (int _c = 0; _c < {nc_max}; ++_c) {{
          int _col = _c * 4 + _w;
          if (_col < _cnt) {{
            int _ti = _il[_col];
            float _gv = _s1[_c];
            float _rv = _gv / (1.0f + __builtin_amdgcn_exp2f(-_gv * 1.4426950408889634f)) * _s0[_c];
            {store_val} }} }} }}"""

  c_src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
    typedef unsigned int _u4 __attribute__((ext_vector_type(4)));
    typedef unsigned int _u2 __attribute__((ext_vector_type(2)));
    typedef unsigned int _u2a __attribute__((ext_vector_type(2), aligned(8)));
    typedef float _f4 __attribute__((ext_vector_type(4)));
    {raw_decls} {x_ptr_decl}
    const int* __restrict__ _tidx = (const int*)(@{2 + p_off}@); const int* __restrict__ _texp = (const int*)(@{3 + p_off}@);
    const int* __restrict__ _toff = (const int*)(@{4 + p_off}@); const int* __restrict__ _tcnt = (const int*)(@{5 + p_off}@);
    const int* __restrict__ _ttot = (const int*)(@{6 + p_off}@); {out_decl}
    int _bid = (int)(@{8 + p_off}@), _tid = (int)(@{9 + p_off}@);
    int _dyn_work = __builtin_amdgcn_readfirstlane(_ttot[0]) * {n_nt};
    __attribute__((shared)) _u4 _tx[16 * 65];
    __attribute__((shared)) union {{ _u2 h2[{bm * 16}]; _u4 v4[{bm * 8}]; }} _ty;
    __attribute__((shared)) int _il[{bm}];
    for (int _it = 0; _it < {max_iters}; ++_it) {{
      int _work = __builtin_amdgcn_readfirstlane(_bid + _it * {n_wg}); if (_work >= _dyn_work) break;
      int _tl = _work / {n_nt}, _nt = _work % {n_nt};
      int _exp = __builtin_amdgcn_readfirstlane(_texp[_tl]);
      int _off = __builtin_amdgcn_readfirstlane(_toff[_tl]);
      int _cnt = __builtin_amdgcn_readfirstlane(_tcnt[_tl]);
      int _nc  = (_cnt + 3) >> 2;
      if (_tid < {bm}) _il[_tid] = (_tid < _cnt) ? _tidx[_off + _tid] : 0;
      __builtin_amdgcn_s_barrier();
      {base_init}
      float _s0[{nc_max}], _s1[{nc_max}];
      _Pragma("unroll") for (int _c = 0; _c < {nc_max}; ++_c) {{ _s0[_c] = 0.0f; _s1[_c] = 0.0f; }}
      _Pragma("unroll 1") for (int _ki = 0; _ki < {n_sb}; ++_ki) {{
        unsigned int _kb = (unsigned int)((_ki + _bid) % {n_sb});
        unsigned long long _s0_ql = _e0_s + (((unsigned long long)_off0 + _kb) << 7);
        unsigned long long _s0_qh = _e0_s + {n_blks_exp * 128}ull + (((unsigned long long)_off0 + _kb) << 6);
        unsigned long long _s0_sc = _e0_s + {n_blks_exp * 192}ull + (((unsigned long long)_off0 + _kb) << 4);
        unsigned long long _s0_d  = _e0_s + {n_blks_exp * 208}ull + (((unsigned long long)_off0 + _kb) << 1);
        unsigned long long _s1_ql = _e1_s + (((unsigned long long)_off1 + _kb) << 7);
        unsigned long long _s1_qh = _e1_s + {n_blks_exp * 128}ull + (((unsigned long long)_off1 + _kb) << 6);
        unsigned long long _s1_sc = _e1_s + {n_blks_exp * 192}ull + (((unsigned long long)_off1 + _kb) << 4);
        unsigned long long _s1_d  = _e1_s + {n_blks_exp * 208}ull + (((unsigned long long)_off1 + _kb) << 1);
        unsigned int _d0q, _d1q, _sc0[4], _sc1[4], _ql0[4], _ql1[4];
        int _qh0[4], _qh1[4];
        {{ int _tv = _tid; asm volatile("" : "+v"(_tv));
          unsigned int _t = (unsigned int)(_tv & 15), _r0 = (unsigned int)(_tv >> 4);
          unsigned int _vd = ((_r0 + ((_t & 3u) << 4)) * {n_sb}u) << 1;
          unsigned int _rb = _r0 * {n_sb}u;
          unsigned int _vql = (_rb << 7) + (_t << 2);
          unsigned int _vqh = (_rb << 6) + (_t << 2);
          unsigned int _vsc = (_rb << 4) + ((_t & 3u) << 2);
          asm volatile("global_load_ushort %0, %1, %2" : "=v"(_d0q) : "v"(_vd), "s"(_s0_d) : "memory");
          asm volatile("global_load_ushort %0, %1, %2" : "=v"(_d1q) : "v"(_vd), "s"(_s1_d) : "memory");
          _Pragma("unroll") for (int _ir = 0; _ir < 4; ++_ir) {{
            unsigned long long _asc = (unsigned long long)_ir * {16 * n_sb * 16}ull;
            unsigned long long _aqh = (unsigned long long)_ir * {16 * n_sb * 64}ull;
            unsigned long long _aql = (unsigned long long)_ir * {16 * n_sb * 128}ull;
            asm volatile("global_load_dword %0, %1, %2" : "=v"(_sc0[_ir]) : "v"(_vsc), "s"(_s0_sc + _asc) : "memory");
            asm volatile("global_load_dword %0, %1, %2" : "=v"(_qh0[_ir]) : "v"(_vqh), "s"(_s0_qh + _aqh) : "memory");
            asm volatile("global_load_dword %0, %1, %2" : "=v"(_ql0[_ir]) : "v"(_vql), "s"(_s0_ql + _aql) : "memory");
            asm volatile("global_load_dword %0, %1, %2" : "=v"(_sc1[_ir]) : "v"(_vsc), "s"(_s1_sc + _asc) : "memory");
            asm volatile("global_load_dword %0, %1, %2" : "=v"(_qh1[_ir]) : "v"(_vqh), "s"(_s1_qh + _aqh) : "memory");
            asm volatile("global_load_dword %0, %1, %2" : "=v"(_ql1[_ir]) : "v"(_vql), "s"(_s1_ql + _aql) : "memory"); }} }}
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        _h2 _s32 = __builtin_bit_cast(_h2, 0x50005000u);
        _h2 _d0_01 = __builtin_bit_cast(_h2, ((unsigned int)__builtin_amdgcn_mov_dpp((int)_d0q, 0x00, 0xf, 0xf, true) & 0xFFFFu) | (((unsigned int)__builtin_amdgcn_mov_dpp((int)_d0q, 0x55, 0xf, 0xf, true) & 0xFFFFu) << 16)) * _s32;
        _h2 _d0_23 = __builtin_bit_cast(_h2, ((unsigned int)__builtin_amdgcn_mov_dpp((int)_d0q, 0xAA, 0xf, 0xf, true) & 0xFFFFu) | (((unsigned int)__builtin_amdgcn_mov_dpp((int)_d0q, 0xFF, 0xf, 0xf, true) & 0xFFFFu) << 16)) * _s32;
        _h2 _d1_01 = __builtin_bit_cast(_h2, ((unsigned int)__builtin_amdgcn_mov_dpp((int)_d1q, 0x00, 0xf, 0xf, true) & 0xFFFFu) | (((unsigned int)__builtin_amdgcn_mov_dpp((int)_d1q, 0x55, 0xf, 0xf, true) & 0xFFFFu) << 16)) * _s32;
        _h2 _d1_23 = __builtin_bit_cast(_h2, ((unsigned int)__builtin_amdgcn_mov_dpp((int)_d1q, 0xAA, 0xf, 0xf, true) & 0xFFFFu) | (((unsigned int)__builtin_amdgcn_mov_dpp((int)_d1q, 0xFF, 0xf, 0xf, true) & 0xFFFFu) << 16)) * _s32;
        _h2 _a0[{nc_max}], _a1[{nc_max}];
        _Pragma("unroll") for (int _c = 0; _c < {nc_max}; ++_c) {{ _a0[_c] = __builtin_bit_cast(_h2, 0u); _a1[_c] = __builtin_bit_cast(_h2, 0u); }}
        {_unpack_x(0, 0x00, 0x118)}
        {_load_y_sub("_kb * 4 + 0")}
        {_fma_step()}
        {_unpack_x(1, 0x55, 0x118)}
        {_load_y_sub("_kb * 4 + 1")}
        {_fma_step()}
        {_flush_acc()}
        {{ int _tv = _tid; asm volatile("" : "+v"(_tv));
          unsigned int _t = (unsigned int)(_tv & 15), _r0 = (unsigned int)(_tv >> 4);
          unsigned int _vql = ((_r0 * {n_sb}u) << 7) + (_t << 2);
          _Pragma("unroll") for (int _ir = 0; _ir < 4; ++_ir) {{
            unsigned long long _aql = (unsigned long long)_ir * {16 * n_sb * 128}ull;
            asm volatile("global_load_dword %0, %1, %2" : "=v"(_ql0[_ir]) : "v"(_vql), "s"(_s0_ql + 64ull + _aql) : "memory");
            asm volatile("global_load_dword %0, %1, %2" : "=v"(_ql1[_ir]) : "v"(_vql), "s"(_s1_ql + 64ull + _aql) : "memory"); }} }}
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        _Pragma("unroll") for (int _ir = 0; _ir < 4; ++_ir) {{
          _qh0[_ir] = __builtin_amdgcn_update_dpp(_qh0[_ir], _qh0[_ir], 0x108, 0xf, 0xf, false);
          _qh1[_ir] = __builtin_amdgcn_update_dpp(_qh1[_ir], _qh1[_ir], 0x108, 0xf, 0xf, false); }}
        {_unpack_x(0, 0xAA, 0)}
        {_load_y_sub("_kb * 4 + 2")}
        {_fma_step()}
        {_unpack_x(1, 0xFF, 0)}
        {_load_y_sub("_kb * 4 + 3")}
        {_fma_step()}
        {_flush_acc()} }}
      {epilogue}
      __builtin_amdgcn_s_barrier(); }}
    0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  dt_tags = (UOp.const(0.0, dtypes.half),) if (x_dt == dtypes.half or out_dt == dtypes.half) else ()
  kname = f"gfx900_moe_q6_soa_{'down' if is_down else 'gu'}_bm{bm}"
  if is_down:
    args = (raw0[0], x[0, 0], tok_idx[0], tile_exp[0], tile_off[0], tile_cnt[0], total_tiles[0], out[0, 0, 0, 0], bid, tid, *dt_tags)
  else:
    args = (raw0[0], raw1[0], x[0, 0], tok_idx[0], tile_exp[0], tile_off[0], tile_cnt[0], total_tiles[0], out[0, 0, 0, 0], bid, tid, *dt_tags)
  return tok_r[0].store(_g9_nat(c_src, *args)).end(tid, bid).sink(arg=KernelInfo(name=kname, opts_to_apply=()))

@functools.cache
def gfx900_moe_q6_bn128_v3(M_tok:int, topk:int, x_slots:int, E:int, N:int, K:int, rb:int, mt:int) -> UOp:
  # Vega 10 Prefill v3 Wave64 Q6_K MoE GEMM: BM=32, BN=128, BK=128, FP16 x (2x less X BW, L2-resident x_mid),
  # cnt<=16 dynamic fast-path (2x fewer FMAs on ~57% of experts, 100% 4-wave util, 1.0x weight reads),
  # 0->2->1->3 unified single-path weight prefetch over FMA, 2-step ds_read overlap, v_mad_mix_f32, float4 epilogue,
  # 11.4 KiB LDS, <=78 VGPRs (3 WGs/CU vs 2 WGs/CU before = +50% occupancy), 0 spills!
  assert N % 128 == 0 and K % 256 == 0 and x_slots in (1, topk)
  tok_tot, x_rows, x_share = M_tok * topk, M_tok * x_slots, topk // x_slots
  out = _p(0, (1, M_tok, topk, N), dtypes.float32)
  raw, x = _p(1, (rb,), dtypes.uint8), _p(2, (x_rows, K), dtypes.uint16)
  tok_idx, tile_exp = _p(3, (tok_tot,), dtypes.int32), _p(4, (mt,), dtypes.int32)
  tile_off, tile_cnt, total_tiles = _p(5, (mt,), dtypes.int32), _p(6, (mt,), dtypes.int32), _p(7, (2,), dtypes.int32)
  n_nt = N // 128
  max_work = mt * n_nt
  n_wg = min(max_work, 256)
  max_iters = (max_work + n_wg - 1) // n_wg
  bid, tid = UOp.range(n_wg, 0, AxisType.GLOBAL), UOp.range(256, 1, AxisType.LOCAL)
  n_hb, n_sb = K // 128, K // 256
  exp_u16, row_u16 = N * n_sb * 105, n_sb * 105
  src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
    typedef unsigned int _u4 __attribute__((ext_vector_type(4), aligned(2)));
    typedef unsigned int _u2 __attribute__((ext_vector_type(2), aligned(2)));
    typedef unsigned int _u2a __attribute__((ext_vector_type(2), aligned(8)));
    typedef float _f4 __attribute__((ext_vector_type(4)));
    const unsigned short* _raw = (const unsigned short*)(@0@); const unsigned int* _x = (const unsigned int*)(@1@);
    const int* _tidx = (const int*)(@2@); const int* _texp = (const int*)(@3@);
    const int* _toff = (const int*)(@4@); const int* _tcnt = (const int*)(@5@);
    const int* _ttot = (const int*)(@6@); float* _out = (float*)(@7@);
    int _bid = (int)(@8@), _tid = (int)(@9@);
    int _dyn_work = _ttot[0] * {n_nt};
    int _w = _tid >> 6, _l = _tid & 63;
    int _m0 = (_l >> 3) * 2, _n0 = _w * 32 + (_l & 7) * 4;
    __attribute__((shared)) unsigned int _al[16][32];
    __attribute__((shared)) unsigned int _bl[16][128];
    __attribute__((shared)) float _sl[2][128];
    __attribute__((shared)) int _il[32];
    int _ar = _tid >> 3, _ag = _tid & 7;
    int _br = _tid >> 1, _bg = _tid & 1;
    int _bsw = _br ^ (_bg << 4), _p0 = _bg * 8;
    _h2 _sc = __builtin_bit_cast(_h2, 0x28002800u), _bi = __builtin_bit_cast(_h2, 0xd020d020u);
    for (int _it = 0; _it < {max_iters}; ++_it) {{
      int _work = _bid + _it * {n_wg}; if (_work >= _dyn_work) break;
      int _tl = _work / {n_nt}, _nt = _work % {n_nt};
      int _exp = _texp[_tl], _off = _toff[_tl], _cnt = _tcnt[_tl];
      if (_tid < 32) _il[_tid] = (_tid < _cnt) ? _tidx[_off + _tid] : 0;
      __builtin_amdgcn_s_barrier();
      int _xrow = _il[_ar] / {x_share}, _a_ok = _ar < _cnt, _gn = _nt * 128 + _br;
      int _hi_m = _cnt > 16;
      float _acc0[8], _acc1[8];
      _Pragma("unroll") for (int _i = 0; _i < 8; ++_i) {{ _acc0[_i] = 0.0f; _acc1[_i] = 0.0f; }}
      const unsigned short* _rbase = _raw + (long long)_exp * {exp_u16} + (long long)_gn * {row_u16};
      const unsigned int* _xbase = _x + (long long)_xrow * {K // 2} + _ag * 2;
      _u4 _ql = *(const _u4*)(_rbase + _bg * 8);
      _u4 _qh = *(const _u4*)(_rbase + 64 + _bg * 8);
      _u2 _sc2 = {{0u, 0u}}; unsigned short _dh = 0;
      if (_bg == 0) {{ _sc2 = *(const _u2*)(_rbase + 96); _dh = _rbase[104]; }}
      _Pragma("unroll 1") for (int _step = 0; _step < {n_hb * 4}; ++_step) {{
        int _khb = _step >> 2, _ord = _step & 3;
        int _sub = ((_ord & 1) << 1) | (_ord >> 1);
        int _kt = _khb * 4 + _sub;
        _u2 _xv = _a_ok ? *(const _u2a*)(_xbase + _kt * 16) : (_u2){{0u, 0u}};
        int _ql_sh = (_ord & 1) ? 4 : 0, _qh_sh = _sub * 2;
        unsigned int _us[4] = {{
          ((_ql.x >> _ql_sh) & 0x0f0f0f0fu) | (((_qh.x >> _qh_sh) & 0x03030303u) << 4),
          ((_ql.y >> _ql_sh) & 0x0f0f0f0fu) | (((_qh.y >> _qh_sh) & 0x03030303u) << 4),
          ((_ql.z >> _ql_sh) & 0x0f0f0f0fu) | (((_qh.z >> _qh_sh) & 0x03030303u) << 4),
          ((_ql.w >> _ql_sh) & 0x0f0f0f0fu) | (((_qh.w >> _qh_sh) & 0x03030303u) << 4) }};
        _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
          _bl[_p0 + _j*2 + 0][_bsw] = __builtin_bit_cast(unsigned int, __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _us[_j], 0x05010500u)), _sc, _bi));
          _bl[_p0 + _j*2 + 1][_bsw] = __builtin_bit_cast(unsigned int, __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _us[_j], 0x05030502u)), _sc, _bi)); }}
        if (_bg == 0) {{
          float _df = (float)__builtin_bit_cast(_Float16, _dh) * 32.0f;
          unsigned int _sw = (_sub >= 2) ? _sc2.y : _sc2.x; int _sh0 = (_sub & 1) * 16;
          _sl[0][_br] = (float)(signed char)(_sw >> _sh0) * _df;
          _sl[1][_br] = (float)(signed char)(_sw >> (_sh0 + 8)) * _df; }}
        _al[_ag * 2 + 0][_ar] = _xv.x;
        _al[_ag * 2 + 1][_ar] = _xv.y;
        __builtin_amdgcn_s_barrier();
        if ((_ord & 1) && (_ord == 1 || _khb + 1 < {n_hb})) {{
          int _nkhb = _khb + (_ord >> 1);
          const unsigned short* _nrp = _rbase + (long long)(_nkhb >> 1) * 105;
          int _nhb = _nkhb & 1;
          _ql = *(const _u4*)(_nrp + _nhb * 32 + ((_ord == 1) ? 16 : 0) + _bg * 8);
          if (_ord == 3) {{
            _qh = *(const _u4*)(_nrp + 64 + _nhb * 16 + _bg * 8);
            if (_bg == 0) {{ _sc2 = *(const _u2*)(_nrp + 96 + _nhb * 4); _dh = _nrp[104]; }} }} }}
        _Pragma("unroll 1") for (int _mp = 0; _mp <= _hi_m; ++_mp) {{
          int _mb = _m0 + (_mp << 4);
          _Pragma("unroll 1") for (int _h = 0; _h < 2; ++_h) {{
            _h2 _ha[8];
            _Pragma("unroll") for (int _k = 0; _k < 8; ++_k) _ha[_k] = __builtin_bit_cast(_h2, 0u);
            int _hp0 = _h * 8, _ns0 = _n0 ^ ((_hp0 >> 3) << 4);
            _h2 _a0 = __builtin_bit_cast(_h2, _al[_hp0][_mb+0]), _a1 = __builtin_bit_cast(_h2, _al[_hp0][_mb+1]);
            _h2 _b0 = __builtin_bit_cast(_h2, _bl[_hp0][_ns0+0]), _b1 = __builtin_bit_cast(_h2, _bl[_hp0][_ns0+1]);
            _h2 _b2 = __builtin_bit_cast(_h2, _bl[_hp0][_ns0+2]), _b3 = __builtin_bit_cast(_h2, _bl[_hp0][_ns0+3]);
            _Pragma("unroll") for (int _pi = 0; _pi < 8; ++_pi) {{
              _h2 _na0, _na1, _nb0, _nb1, _nb2, _nb3;
              if (_pi < 7) {{
                int _np = _hp0 + _pi + 1, _nns = _n0 ^ ((_np >> 3) << 4);
                _na0 = __builtin_bit_cast(_h2, _al[_np][_mb+0]); _na1 = __builtin_bit_cast(_h2, _al[_np][_mb+1]);
                _nb0 = __builtin_bit_cast(_h2, _bl[_np][_nns+0]); _nb1 = __builtin_bit_cast(_h2, _bl[_np][_nns+1]);
                _nb2 = __builtin_bit_cast(_h2, _bl[_np][_nns+2]); _nb3 = __builtin_bit_cast(_h2, _bl[_np][_nns+3]); }}
              _ha[0] = __builtin_elementwise_fma(_a0, _b0, _ha[0]); _ha[1] = __builtin_elementwise_fma(_a0, _b1, _ha[1]);
              _ha[2] = __builtin_elementwise_fma(_a0, _b2, _ha[2]); _ha[3] = __builtin_elementwise_fma(_a0, _b3, _ha[3]);
              _ha[4] = __builtin_elementwise_fma(_a1, _b0, _ha[4]); _ha[5] = __builtin_elementwise_fma(_a1, _b1, _ha[5]);
              _ha[6] = __builtin_elementwise_fma(_a1, _b2, _ha[6]); _ha[7] = __builtin_elementwise_fma(_a1, _b3, _ha[7]);
              if (_pi < 7) {{ _a0=_na0; _a1=_na1; _b0=_nb0; _b1=_nb1; _b2=_nb2; _b3=_nb3; }} }}
            if (!_mp) {{
              _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
                float _sj = _sl[_h][_n0 + _j];
                _Pragma("unroll") for (int _i = 0; _i < 2; ++_i) {{
                  unsigned int _hu = __builtin_bit_cast(unsigned int, _ha[_i*4+_j]);
                  asm("v_mad_mix_f32 %0, %1, %2, %0 op_sel_hi:[1,0,0]" : "+v"(_acc0[_i*4+_j]) : "v"(_hu), "v"(_sj));
                  asm("v_mad_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(_acc0[_i*4+_j]) : "v"(_hu), "v"(_sj)); }} }}
            }} else {{
              _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
                float _sj = _sl[_h][_n0 + _j];
                _Pragma("unroll") for (int _i = 0; _i < 2; ++_i) {{
                  unsigned int _hu = __builtin_bit_cast(unsigned int, _ha[_i*4+_j]);
                  asm("v_mad_mix_f32 %0, %1, %2, %0 op_sel_hi:[1,0,0]" : "+v"(_acc1[_i*4+_j]) : "v"(_hu), "v"(_sj));
                  asm("v_mad_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(_acc1[_i*4+_j]) : "v"(_hu), "v"(_sj)); }} }} }} }} }}
        __builtin_amdgcn_s_barrier(); }}
      _Pragma("unroll") for (int _i = 0; _i < 2; ++_i) {{
        if (_m0 + _i < _cnt) {{
          int _ti = _il[_m0 + _i];
          *(_f4*)(_out + (long long)_ti * {N} + _nt * 128 + _n0) = (_f4){{_acc0[_i*4+0], _acc0[_i*4+1], _acc0[_i*4+2], _acc0[_i*4+3]}}; }} }}
      if (_hi_m) {{
        _Pragma("unroll") for (int _i = 0; _i < 2; ++_i) {{
          if (_m0 + 16 + _i < _cnt) {{
            int _ti = _il[_m0 + 16 + _i];
            *(_f4*)(_out + (long long)_ti * {N} + _nt * 128 + _n0) = (_f4){{_acc1[_i*4+0], _acc1[_i*4+1], _acc1[_i*4+2], _acc1[_i*4+3]}}; }} }} }}
      __builtin_amdgcn_s_barrier(); }}
    0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  return tok_r[0].store(_g9_nat(src, raw[0], x[0, 0], tok_idx[0], tile_exp[0], tile_off[0], tile_cnt[0], total_tiles[0], out[0, 0, 0, 0], bid, tid)).end(tid, bid).sink(
    arg=KernelInfo(name="gfx900_moe_q6_bn128_v3", opts_to_apply=()))

@functools.cache
def gfx900_moe_q6_dual_swiglu(M_tok:int, topk:int, E:int, N:int, K:int, rb_g:int, rb_u:int, mt:int) -> UOp:
  # Vega 10 Wave64 fused Q6_K MoE prefill gate + up + SwiGLU:
  # BM=32, BN=32, BK=128, rm=2, rn=2 (4 gate + 4 up outputs/thread), 6.6 KiB LDS, 64 VGPRs (4 WGs/CU = 16 waves/CU), 0 spills!
  # Threads 0..127 load/dequant gate Q6_K while threads 128..255 load/dequant up Q6_K; shared x tile in LDS; fused SwiGLU epilogue.
  assert N % 32 == 0 and K % 256 == 0
  tok_tot = M_tok * topk
  out = _p(0, (1, M_tok, topk, N), dtypes.float32)
  raw_g, raw_u = _p(1, (rb_g,), dtypes.uint8), _p(2, (rb_u,), dtypes.uint8)
  x = _p(3, (M_tok, K), dtypes.float32)
  tok_idx, tile_exp = _p(4, (tok_tot,), dtypes.int32), _p(5, (mt,), dtypes.int32)
  tile_off, tile_cnt, total_tiles = _p(6, (mt,), dtypes.int32), _p(7, (mt,), dtypes.int32), _p(8, (2,), dtypes.int32)
  n_nt = N // 32
  max_work = mt * n_nt
  n_wg = min(max_work, 256)
  max_iters = (max_work + n_wg - 1) // n_wg
  bid, tid = UOp.range(n_wg, 0, AxisType.GLOBAL), UOp.range(256, 1, AxisType.LOCAL)
  n_hb, n_sb = K // 128, K // 256
  exp_u16, row_u16 = N * n_sb * 105, n_sb * 105
  src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
    typedef unsigned int _u2 __attribute__((ext_vector_type(2), aligned(2)));
    typedef float _f4 __attribute__((ext_vector_type(4)));
    const unsigned short* _rg = (const unsigned short*)(@0@); const unsigned short* _ru = (const unsigned short*)(@1@);
    const float* _x = (const float*)(@2@);
    const int* _tidx = (const int*)(@3@); const int* _texp = (const int*)(@4@);
    const int* _toff = (const int*)(@5@); const int* _tcnt = (const int*)(@6@);
    const int* _ttot = (const int*)(@7@); float* _out = (float*)(@8@);
    int _bid = (int)(@9@), _tid = (int)(@10@);
    int _dyn_work = _ttot[0] * {n_nt};
    int _m0 = (_tid >> 4) * 2, _n0 = (_tid & 15) * 2;
    __attribute__((shared)) unsigned int _al[16][32];
    __attribute__((shared)) unsigned int _bl[2][16][32];
    __attribute__((shared)) float _sl[2][2][32];
    __attribute__((shared)) int _il[32];
    int _ar = _tid >> 3, _ag = _tid & 7; int _asw = _ar ^ (_ag << 1);
    int _is_u = _tid >> 7, _br = (_tid & 127) >> 2, _bg = _tid & 3; int _bsw = _br ^ (_bg << 1);
    const unsigned short* _raw = _is_u ? _ru : _rg;
    _h2 _sc = __builtin_bit_cast(_h2, 0x28002800u), _bi = __builtin_bit_cast(_h2, 0xd020d020u);
    for (int _it = 0; _it < {max_iters}; ++_it) {{
      int _work = _bid + _it * {n_wg}; if (_work >= _dyn_work) break;
      int _tl = _work / {n_nt}, _nt = _work % {n_nt};
      int _exp = _texp[_tl], _off = _toff[_tl], _cnt = _tcnt[_tl];
      if (_tid < 32) _il[_tid] = (_tid < _cnt) ? _tidx[_off + _tid] : 0;
      __builtin_amdgcn_s_barrier();
      int _xrow = _il[_ar] / {topk}, _a_ok = _ar < _cnt, _gn = _nt * 32 + _br;
      float _acc_g[4] = {{0.0f,0.0f,0.0f,0.0f}}, _acc_u[4] = {{0.0f,0.0f,0.0f,0.0f}};
      long long _eo = (long long)_exp * {exp_u16} + (long long)_gn * {row_u16};
      _Pragma("unroll 1") for (int _khb = 0; _khb < {n_hb}; ++_khb) {{
        int _hb_idx = (_khb + _bid) % {n_hb}; int _blk = _hb_idx >> 1, _hb = _hb_idx & 1;
        const unsigned short* _rp = _raw + _eo + (long long)_blk * 105;
        _u2 _q0 = *(const _u2*)(_rp + _hb * 32 + _bg * 4);
        _u2 _q1 = *(const _u2*)(_rp + _hb * 32 + 16 + _bg * 4);
        _u2 _qh = *(const _u2*)(_rp + 64 + _hb * 16 + _bg * 4);
        _u2 _sc2 = {{0u, 0u}}; float _df = 0.0f;
        if (_bg == 0) {{ _sc2 = *(const _u2*)(_rp + 96 + _hb * 4); _df = (float)__builtin_bit_cast(_Float16, _rp[104]) * 32.0f; }}
        _Pragma("unroll 1") for (int _sub = 0; _sub < 4; ++_sub) {{
          int _kt = _hb_idx * 4 + _sub;
          if (_a_ok) {{
            _f4 _xv = *(const _f4*)(_x + (long long)_xrow * {K} + _kt * 32 + _ag * 4);
            _al[_ag * 2 + 0][_asw] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.x, _xv.y));
            _al[_ag * 2 + 1][_asw] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.z, _xv.w)); }}
          else {{ _al[_ag * 2 + 0][_asw] = 0u; _al[_ag * 2 + 1][_asw] = 0u; }}
          int _ql_sh = (_sub >= 2) ? 4 : 0, _qh_sh = _sub * 2;
          _u2 _qa = (_sub & 1) ? _q1 : _q0;
          unsigned int _u0 = ((_qa.x >> _ql_sh) & 0x0f0f0f0fu) | (((_qh.x >> _qh_sh) & 0x03030303u) << 4);
          unsigned int _u1 = ((_qa.y >> _ql_sh) & 0x0f0f0f0fu) | (((_qh.y >> _qh_sh) & 0x03030303u) << 4);
          int _p0 = _bg * 4;
          _bl[_is_u][_p0 + 0][_bsw] = __builtin_bit_cast(unsigned int, __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _u0, 0x05010500u)), _sc, _bi));
          _bl[_is_u][_p0 + 1][_bsw] = __builtin_bit_cast(unsigned int, __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _u0, 0x05030502u)), _sc, _bi));
          _bl[_is_u][_p0 + 2][_bsw] = __builtin_bit_cast(unsigned int, __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _u1, 0x05010500u)), _sc, _bi));
          _bl[_is_u][_p0 + 3][_bsw] = __builtin_bit_cast(unsigned int, __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _u1, 0x05030502u)), _sc, _bi));
          if (_bg == 0) {{
            unsigned int _sw = (_sub >= 2) ? _sc2.y : _sc2.x; int _sh0 = (_sub & 1) * 16;
            _sl[_is_u][0][_br] = (float)(signed char)(_sw >> _sh0) * _df;
            _sl[_is_u][1][_br] = (float)(signed char)(_sw >> (_sh0 + 8)) * _df; }}
          __builtin_amdgcn_s_barrier();
          _Pragma("unroll 1") for (int _h = 0; _h < 2; ++_h) {{
            _h2 _hg[4], _hu[4];
            _Pragma("unroll") for (int _k = 0; _k < 4; ++_k) {{ _hg[_k] = __builtin_bit_cast(_h2, 0u); _hu[_k] = __builtin_bit_cast(_h2, 0u); }}
            _Pragma("unroll") for (int _pi = 0; _pi < 8; ++_pi) {{
              int _p = _h * 8 + _pi, _ms = _m0 ^ ((_p >> 1) << 1), _ns = _n0 ^ ((_p >> 2) << 1);
              _h2 _a0 = __builtin_bit_cast(_h2,_al[_p][_ms+0]), _a1 = __builtin_bit_cast(_h2,_al[_p][_ms+1]);
              _h2 _bg0 = __builtin_bit_cast(_h2,_bl[0][_p][_ns+0]), _bg1 = __builtin_bit_cast(_h2,_bl[0][_p][_ns+1]);
              _h2 _bu0 = __builtin_bit_cast(_h2,_bl[1][_p][_ns+0]), _bu1 = __builtin_bit_cast(_h2,_bl[1][_p][_ns+1]);
              _hg[0] = __builtin_elementwise_fma(_a0, _bg0, _hg[0]); _hg[1] = __builtin_elementwise_fma(_a0, _bg1, _hg[1]);
              _hg[2] = __builtin_elementwise_fma(_a1, _bg0, _hg[2]); _hg[3] = __builtin_elementwise_fma(_a1, _bg1, _hg[3]);
              _hu[0] = __builtin_elementwise_fma(_a0, _bu0, _hu[0]); _hu[1] = __builtin_elementwise_fma(_a0, _bu1, _hu[1]);
              _hu[2] = __builtin_elementwise_fma(_a1, _bu0, _hu[2]); _hu[3] = __builtin_elementwise_fma(_a1, _bu1, _hu[3]); }}
            float _sg0 = _sl[0][_h][_n0+0], _sg1 = _sl[0][_h][_n0+1];
            float _su0 = _sl[1][_h][_n0+0], _su1 = _sl[1][_h][_n0+1];
            _acc_g[0] = __builtin_fmaf((float)_hg[0][0] + (float)_hg[0][1], _sg0, _acc_g[0]);
            _acc_g[1] = __builtin_fmaf((float)_hg[1][0] + (float)_hg[1][1], _sg1, _acc_g[1]);
            _acc_g[2] = __builtin_fmaf((float)_hg[2][0] + (float)_hg[2][1], _sg0, _acc_g[2]);
            _acc_g[3] = __builtin_fmaf((float)_hg[3][0] + (float)_hg[3][1], _sg1, _acc_g[3]);
            _acc_u[0] = __builtin_fmaf((float)_hu[0][0] + (float)_hu[0][1], _su0, _acc_u[0]);
            _acc_u[1] = __builtin_fmaf((float)_hu[1][0] + (float)_hu[1][1], _su1, _acc_u[1]);
            _acc_u[2] = __builtin_fmaf((float)_hu[2][0] + (float)_hu[2][1], _su0, _acc_u[2]);
            _acc_u[3] = __builtin_fmaf((float)_hu[3][0] + (float)_hu[3][1], _su1, _acc_u[3]); }}
          __builtin_amdgcn_s_barrier(); }} }}
      _Pragma("unroll") for (int _i = 0; _i < 2; ++_i) {{
        if (_m0 + _i < _cnt) {{
          int _ti = _il[_m0 + _i];
          _Pragma("unroll") for (int _j = 0; _j < 2; ++_j) {{
            float _gv = _acc_g[_i*2+_j], _uv = _acc_u[_i*2+_j];
            float _sig = 1.0f / (1.0f + __builtin_amdgcn_exp2f(-_gv * 1.4426950408889634f));
            _out[(long long)_ti * {N} + _nt * 32 + _n0 + _j] = _gv * _sig * _uv; }} }} }}
      __builtin_amdgcn_s_barrier(); }}
    0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  return tok_r[0].store(_g9_nat(src, raw_g[0], raw_u[0], x[0, 0], tok_idx[0], tile_exp[0], tile_off[0], tile_cnt[0], total_tiles[0],
                                out[0, 0, 0, 0], bid, tid)).end(tid, bid).sink(
    arg=KernelInfo(name="gfx900_moe_q6_dual_swiglu", opts_to_apply=()))


@functools.cache
def gfx900_vit_flash_attn(H:int, D_h:int, P_pad:int, out_dt:DType=dtypes.half) -> UOp:
  # Vega 10 Wave64 bidirectional v_pk_fma_f16 Flash Attention for ViT (G=1 MHA, D_h % 8 == 0, P_pad % 64 == 0).
  # Inputs: q, k, v (1, H, P_pad, D_h) FP16 bitcast uint16, valid_patches int32.
  # Output: out (1, P_pad, H * D_h) directly transposed to (1, P_pad, dim) with zero extra transpose kernel.
  assert D_h % 8 == 0 and D_h >= 16 and P_pad % 64 == 0 and out_dt in (dtypes.half, dtypes.float32)
  out = _p(0, (1, P_pad, H * D_h), dtypes.uint16 if out_dt == dtypes.half else dtypes.float32)
  q = _p(1, (1, H, P_pad, D_h), dtypes.uint16)
  k = _p(2, (1, H, P_pad, D_h), dtypes.uint16)
  v = _p(3, (1, H, P_pad, D_h), dtypes.uint16)
  vp_v = _v(4, "valid_patches")
  n_qb = P_pad // 64
  D_u32 = D_h // 2
  n_kfull, k_rem = D_u32 // 16, D_u32 % 16
  d_tx_h2 = (D_u32 + 15) // 16
  v_lds = d_tx_h2 * 16 + 1
  n_v4 = D_u32 // 4
  n_v4_pad = (d_tx_h2 * 16) // 4
  lds_u32 = max(2304, 2176 + 16 * v_lds)
  scale_l2 = math.log2(math.e) * (D_h ** -0.5)
  bid, tid = UOp.range(n_qb * H, 0, AxisType.GLOBAL), UOp.range(256, 1, AxisType.LOCAL)
  o_t = "float*" if out_dt == dtypes.float32 else "unsigned short*"

  k_full_loop = "" if n_kfull == 0 else f"""
        _Pragma("unroll 1") for (int _kb = 0; _kb < {n_kfull}; ++_kb) {{
          int _koff = _kb * 16 + _lc * 4;
          _u4 _qv = _q_ok ? *(const _u4*)(_qbase + (long long)_lr * {D_u32} + _koff) : (_u4){{0u,0u,0u,0u}};
          _u4 _kv4 = _k_ok ? *(const _u4*)(_kbase + (long long)(_jb + _lr) * {D_u32} + _koff) : (_u4){{0u,0u,0u,0u}};
          int _lo = _lr * 18 + _lc * 4;
          _ql[_lo+0]=_qv.x; _ql[_lo+1]=_qv.y; _ql[_lo+2]=_qv.z; _ql[_lo+3]=_qv.w;
          _kl[_lo+0]=_kv4.x; _kl[_lo+1]=_kv4.y; _kl[_lo+2]=_kv4.z; _kl[_lo+3]=_kv4.w;
          __builtin_amdgcn_s_barrier();
          _h2 _acc[4][4];
          _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) _acc[_r][_c] = __builtin_bit_cast(_h2, 0u);
          _Pragma("unroll 2") for (int _kk = 0; _kk < 16; ++_kk) {{
            _h2 _qa[4], _ka[4];
            _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) _qa[_r] = __builtin_bit_cast(_h2, _ql[(_ty*4+_r)*18 + _kk]);
            _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) _ka[_c] = __builtin_bit_cast(_h2, _kl[(_tx*4+_c)*18 + _kk]);
            _Pragma("unroll") for (int _r = 0; _r < 4; ++_r)
              _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) _acc[_r][_c] = __builtin_elementwise_fma(_qa[_r], _ka[_c], _acc[_r][_c]); }}
          _Pragma("unroll") for (int _r = 0; _r < 4; ++_r)
            _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) _s[_r][_c] += (float)_acc[_r][_c][0] + (float)_acc[_r][_c][1];
          __builtin_amdgcn_s_barrier(); }}"""

  k_rem_block = "" if k_rem == 0 else f"""
        {{
          int _koff = {n_kfull * 16} + _lc * 4;
          if (_lc * 4 < {k_rem}) {{
            _u4 _qv = _q_ok ? *(const _u4*)(_qbase + (long long)_lr * {D_u32} + _koff) : (_u4){{0u,0u,0u,0u}};
            _u4 _kv4 = _k_ok ? *(const _u4*)(_kbase + (long long)(_jb + _lr) * {D_u32} + _koff) : (_u4){{0u,0u,0u,0u}};
            int _lo = _lr * 18 + _lc * 4;
            _ql[_lo+0]=_qv.x; _ql[_lo+1]=_qv.y; _ql[_lo+2]=_qv.z; _ql[_lo+3]=_qv.w;
            _kl[_lo+0]=_kv4.x; _kl[_lo+1]=_kv4.y; _kl[_lo+2]=_kv4.z; _kl[_lo+3]=_kv4.w; }}
          __builtin_amdgcn_s_barrier();
          _h2 _acc[4][4];
          _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) _acc[_r][_c] = __builtin_bit_cast(_h2, 0u);
          _Pragma("unroll") for (int _kk = 0; _kk < {k_rem}; ++_kk) {{
            _h2 _qa[4], _ka[4];
            _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) _qa[_r] = __builtin_bit_cast(_h2, _ql[(_ty*4+_r)*18 + _kk]);
            _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) _ka[_c] = __builtin_bit_cast(_h2, _kl[(_tx*4+_c)*18 + _kk]);
            _Pragma("unroll") for (int _r = 0; _r < 4; ++_r)
              _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) _acc[_r][_c] = __builtin_elementwise_fma(_qa[_r], _ka[_c], _acc[_r][_c]); }}
          _Pragma("unroll") for (int _r = 0; _r < 4; ++_r)
            _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) _s[_r][_c] += (float)_acc[_r][_c][0] + (float)_acc[_r][_c][1];
          __builtin_amdgcn_s_barrier(); }}"""

  if n_v4_pad <= 16:
    v_ld_code = f"""
          if (_vc < {n_v4}) {{
            int _vo = _vr * {v_lds} + _vc * 4;
            if (_j_ld < _vp) {{
              _u4 _vv = *(const _u4*)(_vbase + (long long)_j_ld * {D_u32} + _vc * 4);
              _vl[_vo+0]=_vv.x; _vl[_vo+1]=_vv.y; _vl[_vo+2]=_vv.z; _vl[_vo+3]=_vv.w; }}
            else {{ _vl[_vo+0]=0u; _vl[_vo+1]=0u; _vl[_vo+2]=0u; _vl[_vo+3]=0u; }} }}
          else if (_vc < {n_v4_pad}) {{
            int _vo = _vr * {v_lds} + _vc * 4;
            _vl[_vo+0]=0u; _vl[_vo+1]=0u; _vl[_vo+2]=0u; _vl[_vo+3]=0u; }}"""
  else:
    v_ld_code = f"""
          for (int _c4 = _vc; _c4 < {n_v4_pad}; _c4 += 16) {{
            int _vo = _vr * {v_lds} + _c4 * 4;
            if (_c4 < {n_v4} && _j_ld < _vp) {{
              _u4 _vv = *(const _u4*)(_vbase + (long long)_j_ld * {D_u32} + _c4 * 4);
              _vl[_vo+0]=_vv.x; _vl[_vo+1]=_vv.y; _vl[_vo+2]=_vv.z; _vl[_vo+3]=_vv.w; }}
            else {{ _vl[_vo+0]=0u; _vl[_vo+1]=0u; _vl[_vo+2]=0u; _vl[_vo+3]=0u; }} }}"""

  if out_dt == dtypes.float32:
    st_code = """_op[_col * 2 + 0] = _o[_r][_d * 2 + 0] * _inv; _op[_col * 2 + 1] = _o[_r][_d * 2 + 1] * _inv;"""
  else:
    st_code = """_h2 _oh_s = {(_Float16)(_o[_r][_d * 2 + 0] * _inv), (_Float16)(_o[_r][_d * 2 + 1] * _inv)};
            *(unsigned int*)(_op + _col * 2) = __builtin_bit_cast(unsigned int, _oh_s);"""

  src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
    typedef unsigned int _u4 __attribute__((ext_vector_type(4)));
    const unsigned int* _q = (const unsigned int*)(@0@);
    const unsigned int* _k = (const unsigned int*)(@1@);
    const unsigned int* _v = (const unsigned int*)(@2@);
    {o_t} _out = ({o_t})(@3@);
    int _bid = (int)(@4@), _tid = (int)(@5@), _vp = (int)(@6@);
    if (_vp < 0) _vp = 0;
    if (_vp > {P_pad}) _vp = {P_pad};
    int _qb = _bid % {n_qb}, _h = _bid / {n_qb};
    int _q_base = _qb * 64;
    if (_q_base < _vp) {{
      int _ty = _tid >> 4, _tx = _tid & 15;
      int _lr = _tid >> 2, _lc = _tid & 3, _vr = _tid >> 4, _vc = _tid & 15;
      __attribute__((shared)) unsigned int _lds[{lds_u32}];
      unsigned int* _ql = _lds; unsigned int* _kl = _lds + 1152;
      unsigned int* _pl = _lds; unsigned int* _vl = _lds + 2176;
      float _m[4] = {{-1e30f,-1e30f,-1e30f,-1e30f}}, _l[4] = {{0.0f,0.0f,0.0f,0.0f}};
      float _o[4][{d_tx_h2 * 2}];
      _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) _Pragma("unroll") for (int _d = 0; _d < {d_tx_h2 * 2}; ++_d) _o[_r][_d] = 0.0f;
      const unsigned int* _qbase = _q + ((long long)_h * {P_pad} + _q_base) * {D_u32};
      const unsigned int* _kbase = _k + (long long)_h * {P_pad} * {D_u32};
      const unsigned int* _vbase = _v + (long long)_h * {P_pad} * {D_u32};
      int _q_ok = (_q_base + _lr) < _vp;
      for (int _jb = 0; _jb < _vp; _jb += 64) {{
        float _s[4][4];
        _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) _s[_r][_c] = 0.0f;
        int _k_ok = (_jb + _lr) < _vp;{k_full_loop}{k_rem_block}
        _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) {{
          int _rv = (_q_base + _ty * 4 + _r) < _vp;
          float _ml = -1e30f;
          _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) {{
            int _j = _jb + _tx * 4 + _c;
            float _sv = (_rv && _j < _vp) ? (_s[_r][_c] * {scale_l2!r}f) : -1e30f;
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
          _Pragma("unroll") for (int _d = 0; _d < {d_tx_h2 * 2}; ++_d) _o[_r][_d] *= _alpha;
          int _po = (_ty * 4 + _r) * 34 + _tx * 2;
          _pl[_po + 0] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_p0, _p1));
          _pl[_po + 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_p2, _p3)); }}
        __builtin_amdgcn_s_barrier();
        _h2 _oh[4][{d_tx_h2}];
        _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) _Pragma("unroll") for (int _d = 0; _d < {d_tx_h2}; ++_d) _oh[_r][_d] = __builtin_bit_cast(_h2, 0u);
        _Pragma("unroll 1") for (int _vs = 0; _vs < 4; ++_vs) {{
          int _j_ld = _jb + _vs * 16 + _vr;{v_ld_code}
          __builtin_amdgcn_s_barrier();
          _Pragma("unroll 4") for (int _kk = 0; _kk < 8; ++_kk) {{
            unsigned int _pp[4];
            _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) _pp[_r] = _pl[(_ty*4+_r)*34 + _vs*8 + _kk];
            const unsigned int* _v0p = _vl + (_kk*2+0)*{v_lds};
            const unsigned int* _v1p = _vl + (_kk*2+1)*{v_lds};
            _h2 _v0[{d_tx_h2}], _v1[{d_tx_h2}];
            _Pragma("unroll") for (int _d = 0; _d < {d_tx_h2}; ++_d) {{
              int _col = _tx + _d * 16;
              _v0[_d] = __builtin_bit_cast(_h2, _v0p[_col]);
              _v1[_d] = __builtin_bit_cast(_h2, _v1p[_col]); }}
            _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) {{
              _h2 _ph = __builtin_bit_cast(_h2, _pp[_r]);
              _h2 _p0b = {{_ph[0], _ph[0]}}, _p1b = {{_ph[1], _ph[1]}};
              _Pragma("unroll") for (int _d = 0; _d < {d_tx_h2}; ++_d) {{
                _oh[_r][_d] = __builtin_elementwise_fma(_p0b, _v0[_d], _oh[_r][_d]);
                _oh[_r][_d] = __builtin_elementwise_fma(_p1b, _v1[_d], _oh[_r][_d]); }} }} }}
          __builtin_amdgcn_s_barrier(); }}
        _Pragma("unroll") for (int _r = 0; _r < 4; ++_r)
          _Pragma("unroll") for (int _d = 0; _d < {d_tx_h2}; ++_d) {{
            _o[_r][_d*2+0] += (float)_oh[_r][_d][0];
            _o[_r][_d*2+1] += (float)_oh[_r][_d][1]; }} }}
      _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) {{
        int _tok = _q_base + _ty * 4 + _r;
        if (_tok < _vp) {{
          float _inv = _l[_r] > 0.0f ? (1.0f / _l[_r]) : 0.0f;
          {o_t} _op = _out + (long long)_tok * {H * D_h} + _h * {D_h};
          _Pragma("unroll") for (int _d = 0; _d < {d_tx_h2}; ++_d) {{
            int _col = _tx + _d * 16;
            if (_col < {D_u32}) {{ {st_code} }} }} }} }} }}
    0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  return tok_r[0].store(_g9_nat(src, q[0,0,0,0], k[0,0,0,0], v[0,0,0,0], out[0,0,0], bid, tid, vp_v)).end(tid, bid).sink(
    arg=KernelInfo(name="gfx900_vit_flash_attn", opts_to_apply=()))
