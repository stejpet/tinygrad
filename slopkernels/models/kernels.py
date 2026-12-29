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

def _logits_head_partial(padded_vocab:int, vocab_size:int, *, scale:float=1.0, softcap:float=0.0, chunks:int=128, waves:int=8,
                         ndev:int=1, dev_stride:int=0, T_pad:int=1, per_tok_temp:bool=False) -> UOp:
  out_i, out_v = _p(0, (T_pad, chunks), dtypes.int32), _p(1, (T_pad, chunks), dtypes.float32)
  logits, temp = _p(2, (T_pad, padded_vocab), dtypes.float32), _p(3, (T_pad if per_tok_temp else 1,), dtypes.float32)
  seed, cnt = _p(4, (2,), dtypes.uint32), _p(5, (2,), dtypes.uint32)
  nt, inf_i, masks = waves * 32, UOp.const(0x7fffffff, dtypes.int32), (16, 8, 4, 2, 1)
  ln2, eps_u, inv24 = UOp.const(1.0 / LOG2E, dtypes.float32), UOp.const(1e-12, dtypes.float32), UOp.const(1.0 / 16777216.0, dtypes.float32)
  local_lim = padded_vocab if ndev > 1 else min(padded_vocab, vocab_size)
  stride = dev_stride or padded_vocab
  dev_off = UOp.range(ndev, 10, AxisType.DEVICE) * stride if ndev > 1 else UOp.const(0, dtypes.weakint)
  c = UOp.range(chunks, 0, AxisType.GLOBAL)
  tok = UOp.range(T_pad, 3, AxisType.GLOBAL) if T_pad > 1 else UOp.const(0, dtypes.weakint)
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid, it = wave * 32 + lane, UOp.range((local_lim + chunks * nt - 1) // (chunks * nt), 2)
  bv, bi = _reg((1,), -math.inf), (bi0 := UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)).after(bi0[0].store(inf_i))
  sd0 = seed[0].load() ^ seed[1].load() ^ cnt[0].load() ^ cnt[1].load()
  tv, sd = (temp[tok].load() if per_tok_temp else temp[0].load()), (sd0 ^ (tok.cast(dtypes.uint32) * UOp.const(0x9e3779b9, dtypes.uint32))) if T_pad > 1 else sd0
  use_temp = tv > UOp.const(0.0, dtypes.float32)
  idx = (it * chunks + c) * nt + tid
  g_idx = dev_off + idx
  ok, cv, ci = (idx < local_lim) & (g_idx < vocab_size), bv.after(it)[0].load(), bi.after(it)[0].load()
  s0 = logits[tok, idx.minimum(local_lim - 1)].load()
  if scale != 1.0: s0 = s0 * UOp.const(scale, dtypes.float32)
  if softcap > 0.0:
    x_c = s0 * UOp.const(1.0 / softcap, dtypes.float32)
    e_c = _fast_exp2(x_c.abs() * UOp.const(-2.0 * LOG2E, dtypes.float32))
    s1 = (x_c < 0.0).where(-1.0, 1.0) * (1.0 - e_c) * (1.0 + e_c).reciprocal() * UOp.const(softcap, dtypes.float32)
  else:
    s1 = s0
  h = ((g_idx.cast(dtypes.uint32) ^ (sd * UOp.const(0x9e3779b9, dtypes.uint32))) * UOp.const(747796405, dtypes.uint32)
       + UOp.const(2891336453, dtypes.uint32))
  h = ((h >> ((h >> 28) + UOp.const(4, dtypes.uint32))) ^ h) * UOp.const(277803737, dtypes.uint32)
  h = (h >> 22) ^ h
  u_rand = ((h >> 8).cast(dtypes.float32) * inv24).maximum(eps_u)
  gumbel = -((-u_rand.log2() * ln2).maximum(eps_u).log2() * ln2)
  xv = use_temp.where(s1 * tv.maximum(eps_u).reciprocal() + gumbel, s1)
  xi = g_idx.cast(dtypes.int32)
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
  end_axes = (lane, wave, c, tok) if T_pad > 1 else (lane, wave, c)
  return UOp.group(out_i[tok.valid(w0), c].store(fi),
                   out_v[tok.valid(w0), c].store(fv)).end(*end_axes).sink(
    arg=KernelInfo(name="logits_head_part" if T_pad == 1 else f"logits_head_part_t{T_pad}", opts_to_apply=()))

@functools.cache
def logits_head(padded_vocab:int, vocab_size:int, *, scale:float=1.0, softcap:float=0.0, chunks:int=128, T_pad:int=1, per_tok_temp:bool=False) -> UOp:
  po, pl = _p(0, (T_pad, 1), dtypes.int32), _p(1, (T_pad, padded_vocab), dtypes.float32)
  pt, psd, pcnt = _p(2, (T_pad if per_tok_temp else 1,), dtypes.float32), _p(3, (2,), dtypes.uint32), _p(4, (2,), dtypes.uint32)
  pv, pi = UOp.alloc((T_pad, chunks), dtypes.float32, slot=0), UOp.alloc((T_pad, chunks), dtypes.int32, slot=1)
  kp = _logits_head_partial(padded_vocab, vocab_size, scale=scale, softcap=softcap, chunks=chunks, T_pad=T_pad, per_tok_temp=per_tok_temp)
  kc = _argmax_kernel(po, None, _p(1, (T_pad, chunks), dtypes.float32), _p(2, (T_pad, chunks), dtypes.int32),
                      UOp.const(chunks, dtypes.weakint), 1, chunks // 32)
  cp = kp.call(pi, pv, pl, pt, psd, pcnt)
  return UOp.sink(kc.call(po, pv.after(cp), pi.after(cp)))

@functools.cache
def logits_head_shard(local_vocab:int, vocab_size:int, ndev:int, *, scale:float=1.0, softcap:float=0.0, chunks:int=64, dev_stride:int=0, T_pad:int=1, per_tok_temp:bool=False) -> UOp:
  poi, pov = _p(0, (T_pad, 1), dtypes.int32), _p(1, (T_pad, 1), dtypes.float32)
  pl, pt = _p(2, (T_pad, local_vocab), dtypes.float32), _p(3, (T_pad if per_tok_temp else 1,), dtypes.float32)
  psd, pcnt = _p(4, (2,), dtypes.uint32), _p(5, (2,), dtypes.uint32)
  pv, pi = UOp.alloc((T_pad, chunks), dtypes.float32, slot=0), UOp.alloc((T_pad, chunks), dtypes.int32, slot=1)
  kp = _logits_head_partial(local_vocab, vocab_size, scale=scale, softcap=softcap, chunks=chunks, ndev=ndev, dev_stride=dev_stride, T_pad=T_pad, per_tok_temp=per_tok_temp)
  kc = _argmax_kernel(poi, pov, _p(2, (T_pad, chunks), dtypes.float32), _p(3, (T_pad, chunks), dtypes.int32),
                      UOp.const(chunks, dtypes.weakint), 1, chunks // 32)
  cp = kp.call(pi, pv, pl, pt, psd, pcnt)
  return UOp.sink(kc.call(poi, pov, pv.after(cp), pi.after(cp)))

@functools.cache
def logits_head_merge(ndev:int, T_pad:int=1) -> UOp:
  if T_pad == 1:
    po, pv, pi = _p(0, (1, 1), dtypes.int32), _p(1, (1, ndev), dtypes.float32), _p(2, (1, ndev), dtypes.int32)
    return _argmax_kernel(po, None, pv, pi, UOp.const(ndev, dtypes.weakint), 1, 1)
  # Batched merge: pv/pi are (ndev, T_pad) directly from axis=0 gather -> output (1, T_pad) int32 (ZERO transpose copy!)
  po, pv, pi = _p(0, (1, T_pad), dtypes.int32), _p(1, (ndev, T_pad), dtypes.float32), _p(2, (ndev, T_pad), dtypes.int32)
  t = UOp.range(T_pad, 0, AxisType.LOCAL)
  bv, bi = pv[0, t].load(), pi[0, t].load()
  for d in range(1, ndev):
    cv, ci = pv[d, t].load(), pi[d, t].load()
    tk = (cv > bv) | (cv.eq(bv) & (ci < bi))
    bv, bi = tk.where(cv, bv), tk.where(ci, bi)
  return po[0, t].store(bi).end(t).sink(arg=KernelInfo(name="logits_head_merge_b", opts_to_apply=()))

# --- gfx900 native Wave64 dual/MoE/Q8/dense decode kernels ---
def _g9_nat(c_src:str, *args:UOp) -> UOp:
  s = c_src.replace("{", "{{").replace("}", "}}")
  for i in range(len(args)): s = s.replace(f"@{i}@", f"{{{i}}}")
  return UOp.native(s, shape=(), dtype=dtypes.int32, fmt=True).call(*args, inline=False)

@functools.cache
def gfx900_q8_lds_gemv(out_features:int, in_features:int, raw_bytes:int, T_pad:int=1, ultra:bool=False) -> UOp:
  # Vega 10 ultra-decode Q8_0 GEMV:
  # - K=8192, N<=512, T=1..3: Zero-LDS 4-Wave Split-K (grid=Nx256, 48B LDS, 1 barrier, VGPR<=40 -> 6-8 WGs/CU, ZERO tail wave!)
  # - K=2048, N>=256, T=2..3: 8-wave/WG pipelined 2x-in-flight low-VGPR (VGPR=27, 4 WGs/CU*8w = 32w/CU, 2x occupancy!)
  # - K=4096, N>=512, T=2..3: 8-wave/WG pipelined 2x-in-flight (VGPR=40, 24w/CU, 1 iter for N=2048!)
  # - K=1536, T=2..3: 32-lane/row pipelined 3-step low-VGPR (VGPR=29, 28w/CU!)
  # - K=4096, T=8/12: batched nextn.eh_proj single weight pass (reads 8.9MB once instead of 2-3x!)
  # - Fallback (GFX900_Q8_ULTRA=0 or other shapes): proven bank-conflict-free 4-dword split LDS staging.
  assert in_features in (192, 512, 1024, 1536, 2048, 4096, 8192) and in_features % 32 == 0
  assert (1 <= T_pad <= 6) or (in_features == 4096 and T_pad in (8, 12))
  out = _p(0, (1, T_pad, out_features), dtypes.float32)
  raw, x = _p(1, (raw_bytes,), dtypes.uint8), _p(2, (1, T_pad, in_features), dtypes.float32)
  row_u16, row_b, lds_n, n_ch = (in_features // 32) * 17, (in_features // 32) * 34, in_features // 2, in_features // 16
  kname = "gfx900_q8_lds_gemv" if T_pad == 1 else f"gfx900_q8_lds_gemv_t{T_pad}"

  def _pipe_fma_step(si:int, t_pad:int, lds_stride:int, hn:int) -> str:
    return f"""{{
      float _d = (float)__builtin_bit_cast(_Float16, _ds{si}) * 128.0f;
      int _xo4 = _ch{si} * 4;
      _h2 _ha[{t_pad}]; _Pragma("unroll") for (int _t = 0; _t < {t_pad}; ++_t) _ha[_t] = __builtin_bit_cast(_h2, 0u);
      unsigned int _w0u = _wv{si}.x ^ 0x80808080u, _w1u = _wv{si}.y ^ 0x80808080u;
      _h2 _w00 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0u, 0x05010500u)), _sc, _bi);
      _h2 _w01 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0u, 0x05030502u)), _sc, _bi);
      _h2 _w10 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1u, 0x05010500u)), _sc, _bi);
      _h2 _w11 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1u, 0x05030502u)), _sc, _bi);
      _Pragma("unroll") for (int _t = 0; _t < {t_pad}; ++_t) {{
        int _xb = _t * {lds_stride} + _xo4;
        _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 0]), _w00, _ha[_t]);
        _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 1]), _w01, _ha[_t]);
        _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 2]), _w10, _ha[_t]);
        _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 3]), _w11, _ha[_t]); }}
      __asm__ volatile("" ::: "memory");
      unsigned int _w2u = _wv{si}.z ^ 0x80808080u, _w3u = _wv{si}.w ^ 0x80808080u;
      _h2 _w20 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w2u, 0x05010500u)), _sc, _bi);
      _h2 _w21 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w2u, 0x05030502u)), _sc, _bi);
      _h2 _w30 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w3u, 0x05010500u)), _sc, _bi);
      _h2 _w31 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w3u, 0x05030502u)), _sc, _bi);
      _Pragma("unroll") for (int _t = 0; _t < {t_pad}; ++_t) {{
        int _xb = _t * {lds_stride} + {hn} + _xo4;
        _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 0]), _w20, _ha[_t]);
        _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 1]), _w21, _ha[_t]);
        _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 2]), _w30, _ha[_t]);
        _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 3]), _w31, _ha[_t]); }}
      _Pragma("unroll") for (int _t = 0; _t < {t_pad}; ++_t)
        _acc[_t] = __builtin_fmaf((float)_ha[_t][0] + (float)_ha[_t][1], _d, _acc[_t]); }}"""

  if ultra and in_features == 8192 and out_features <= 512 and T_pad in (1, 2, 3):
    # Path A: Zero-LDS 4-Wave Split-K reading x from 4MB L2 (VGPR=40/32 -> 6-8 WGs/CU = 384-512 WGs >> 260, ZERO tail!)
    bid, tid = UOp.range(out_features, 0, AxisType.GLOBAL), UOp.range(256, 1, AxisType.LOCAL)
    red_c = _g9_interleaved_reduce(T_pad, 64, "_acc")
    def _k8192_step(si:int) -> str:
      return f"""{{
      float _d = (float)__builtin_bit_cast(_Float16, _ds{si}) * 128.0f;
      int _ko = _kbase + ((_l + {si} * 64) * 16);
      unsigned int _w0u = _wv{si}.x ^ 0x80808080u, _w1u = _wv{si}.y ^ 0x80808080u;
      _h2 _w00 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0u, 0x05010500u)), _sc, _bi);
      _h2 _w01 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0u, 0x05030502u)), _sc, _bi);
      _h2 _w10 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1u, 0x05010500u)), _sc, _bi);
      _h2 _w11 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1u, 0x05030502u)), _sc, _bi);
      unsigned int _w2u = _wv{si}.z ^ 0x80808080u, _w3u = _wv{si}.w ^ 0x80808080u;
      _h2 _w20 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w2u, 0x05010500u)), _sc, _bi);
      _h2 _w21 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w2u, 0x05030502u)), _sc, _bi);
      _h2 _w30 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w3u, 0x05010500u)), _sc, _bi);
      _h2 _w31 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w3u, 0x05030502u)), _sc, _bi);
      _Pragma("unroll 1") for (int _t = 0; _t < {T_pad}; ++_t) {{
        const float* _xt = _x + _t * 8192 + _ko;
        _f4 _x0 = *(const _f4*)(_xt + 0), _x1 = *(const _f4*)(_xt + 4);
        _f4 _x2 = *(const _f4*)(_xt + 8), _x3 = *(const _f4*)(_xt + 12);
        _h2 _ha = __builtin_elementwise_fma(__builtin_amdgcn_cvt_pkrtz(_x0.x, _x0.y), _w00, __builtin_bit_cast(_h2, 0u));
        _ha = __builtin_elementwise_fma(__builtin_amdgcn_cvt_pkrtz(_x0.z, _x0.w), _w01, _ha);
        _ha = __builtin_elementwise_fma(__builtin_amdgcn_cvt_pkrtz(_x1.x, _x1.y), _w10, _ha);
        _ha = __builtin_elementwise_fma(__builtin_amdgcn_cvt_pkrtz(_x1.z, _x1.w), _w11, _ha);
        _ha = __builtin_elementwise_fma(__builtin_amdgcn_cvt_pkrtz(_x2.x, _x2.y), _w20, _ha);
        _ha = __builtin_elementwise_fma(__builtin_amdgcn_cvt_pkrtz(_x2.z, _x2.w), _w21, _ha);
        _ha = __builtin_elementwise_fma(__builtin_amdgcn_cvt_pkrtz(_x3.x, _x3.y), _w30, _ha);
        _ha = __builtin_elementwise_fma(__builtin_amdgcn_cvt_pkrtz(_x3.z, _x3.w), _w31, _ha);
        _acc[_t] = __builtin_fmaf((float)_ha[0] + (float)_ha[1], _d, _acc[_t]); }} }}"""
    src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
      typedef unsigned int _u4 __attribute__((ext_vector_type(4), aligned(2)));
      typedef float _f4 __attribute__((ext_vector_type(4)));
      const char* _raw = (const char*)(@0@); const float* _x = (const float*)(@1@); float* _out = (float*)(@2@);
      int _row = (int)(@3@), _tid = (int)(@4@);
      int _w = _tid >> 6, _l = _tid & 63, _h = _l & 1;
      int _st = (__builtin_amdgcn_readfirstlane(_row) + _w) & 3;
      int _kbase = _st * 2048;
      const char* _rbase = _raw + (long long)__builtin_amdgcn_readfirstlane(_row) * {row_b};
      int _bo0 = ((_kbase >> 5) + (_l >> 1)) * 34, _bo1 = _bo0 + 32 * 34;
      unsigned short _ds0 = *(const unsigned short*)(_rbase + _bo0);
      _u4 _wv0 = *(const _u4*)(_rbase + _bo0 + 2 + _h * 16);
      unsigned short _ds1 = *(const unsigned short*)(_rbase + _bo1);
      _u4 _wv1 = *(const _u4*)(_rbase + _bo1 + 2 + _h * 16);
      _h2 _sc = __builtin_bit_cast(_h2, 0x20002000u), _bi = __builtin_bit_cast(_h2, 0xc880c880u);
      float _acc[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _acc[_t] = 0.0f;
      {_k8192_step(0)}
      {_k8192_step(1)}
      {red_c}
      __attribute__((shared)) float _wsum[4 * {T_pad}];
      if (_l == 0) {{ _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _wsum[_w * {T_pad} + _t] = _acc[_t]; }}
      __builtin_amdgcn_s_barrier();
      if (_tid == 0) {{
        _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t)
          _out[_t * {out_features} + _row] = _wsum[0 * {T_pad} + _t] + _wsum[1 * {T_pad} + _t] + _wsum[2 * {T_pad} + _t] + _wsum[3 * {T_pad} + _t]; }} 0; }})"""
    tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
    return tok_r[0].store(_g9_nat(src, raw[0], x[0, 0, 0], out[0, 0, 0], bid, tid)).end(tid, bid).sink(arg=_nat_ki(kname, (0,)))

  if ultra and in_features == 2048 and T_pad in (2, 3) and out_features >= 256:
    # Path B: 8-wave/WG pipelined 2x-in-flight low-VGPR (VGPR=27, 4 WGs/CU * 8w = 32w/CU!)
    n_waves, half_n = 8, lds_n // 2
    row_blks = (out_features + n_waves - 1) // n_waves
    n_wg = min(row_blks, 256)
    max_iters = (row_blks + n_wg - 1) // n_wg
    bid, tid = UOp.range(n_wg, 0, AxisType.GLOBAL), UOp.range(n_waves * 64, 1, AxisType.LOCAL)
    red_c = _g9_interleaved_reduce(T_pad, 64, "_acc")
    src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
      typedef unsigned int _u4 __attribute__((ext_vector_type(4), aligned(2)));
      typedef float _f4 __attribute__((ext_vector_type(4)));
      const char* _raw = (const char*)(@0@); const float* _x = (const float*)(@1@); float* _out = (float*)(@2@);
      int _bid = (int)(@3@), _tid = (int)(@4@);
      __attribute__((shared)) unsigned int _xl[{T_pad * lds_n}];
      for (int _t = 0; _t < {T_pad}; ++_t) {{
        const float* _xt = _x + _t * {in_features}; unsigned int* _xlt = _xl + _t * {lds_n};
        for (int _k = _tid * 4; _k < {in_features}; _k += {n_waves * 64 * 4}) {{
          _f4 _xv = *(const _f4*)(_xt + _k);
          int _idx = (((_k >> 3) & 1) * {half_n}) + ((_k >> 4) << 2) + ((_k >> 1) & 2);
          _xlt[_idx] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.x, _xv.y));
          _xlt[_idx + 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.z, _xv.w)); }} }}
      __builtin_amdgcn_s_barrier();
      _h2 _sc = __builtin_bit_cast(_h2, 0x20002000u), _bi = __builtin_bit_cast(_h2, 0xc880c880u);
      int _w = _tid >> 6, _l = _tid & 63, _h = _l & 1;
      for (int _it = 0; _it < {max_iters}; ++_it) {{
        int _rblk = _bid + _it * {n_wg}; if (_rblk >= {row_blks}) break;
        int _row = _rblk * {n_waves} + _w; if (_row >= {out_features}) continue;
        const char* _rbase = _raw + (long long)__builtin_amdgcn_readfirstlane(_row) * {row_b};
        int _st = __builtin_amdgcn_readfirstlane(_row & 1);
        int _ch0 = _l + _st * 64, _ch1 = _l + (_st ^ 1) * 64;
        int _bo0 = (_ch0 >> 1) * 34, _bo1 = (_ch1 >> 1) * 34;
        unsigned short _ds0 = *(const unsigned short*)(_rbase + _bo0);
        _u4 _wv0 = *(const _u4*)(_rbase + _bo0 + 2 + _h * 16);
        unsigned short _ds1 = *(const unsigned short*)(_rbase + _bo1);
        _u4 _wv1 = *(const _u4*)(_rbase + _bo1 + 2 + _h * 16);
        float _acc[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _acc[_t] = 0.0f;
        {_pipe_fma_step(0, T_pad, lds_n, half_n)}
        {_pipe_fma_step(1, T_pad, lds_n, half_n)}
        {red_c}
        if (_l == 0) {{ _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _out[_t * {out_features} + _row] = _acc[_t]; }} }} 0; }})"""
    tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
    return tok_r[0].store(_g9_nat(src, raw[0], x[0, 0, 0], out[0, 0, 0], bid, tid)).end(tid, bid).sink(arg=_nat_ki(kname, (0,)))

  if ultra and in_features == 4096 and T_pad in (2, 3) and out_features >= 512:
    # Path C: 8-wave/WG pipelined 2x-in-flight over 2 k-tiles of 2048 (VGPR=40, 24w/CU, 1 iter for N=2048!)
    n_waves, k_tile, tile_lds_n, half_n = 8, 2048, 1024, 512
    row_blks = (out_features + n_waves - 1) // n_waves
    n_wg = min(row_blks, 256)
    max_iters = (row_blks + n_wg - 1) // n_wg
    bid, tid = UOp.range(n_wg, 0, AxisType.GLOBAL), UOp.range(n_waves * 64, 1, AxisType.LOCAL)
    red_c = _g9_interleaved_reduce(T_pad, 64, "_acc")
    src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
      typedef unsigned int _u4 __attribute__((ext_vector_type(4), aligned(2)));
      typedef float _f4 __attribute__((ext_vector_type(4)));
      const char* _raw = (const char*)(@0@); const float* _x = (const float*)(@1@); float* _out = (float*)(@2@);
      int _bid = (int)(@3@), _tid = (int)(@4@);
      __attribute__((shared)) unsigned int _xl[{T_pad * tile_lds_n}];
      int _w = _tid >> 6, _l = _tid & 63, _h = _l & 1;
      _h2 _sc = __builtin_bit_cast(_h2, 0x20002000u), _bi = __builtin_bit_cast(_h2, 0xc880c880u);
      for (int _it = 0; _it < {max_iters}; ++_it) {{
        int _rblk = _bid + _it * {n_wg}; if (_rblk >= {row_blks}) break;
        int _row = _rblk * {n_waves} + _w;
        int _row_ok = (_row < {out_features});
        int _row_safe = _row_ok ? _row : ({out_features} - 1);
        const char* _rbase = _raw + (long long)__builtin_amdgcn_readfirstlane(_row_safe) * {row_b};
        int _st = __builtin_amdgcn_readfirstlane(_row_safe & 1);
        float _acc[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _acc[_t] = 0.0f;
        _Pragma("unroll 1") for (int _kt = 0; _kt < 2; ++_kt) {{
          if (_it > 0 || _kt > 0) __builtin_amdgcn_s_barrier();
          int _kbase = _kt * {k_tile};
          for (int _t = 0; _t < {T_pad}; ++_t) {{
            const float* _xt = _x + _t * {in_features} + _kbase; unsigned int* _xlt = _xl + _t * {tile_lds_n};
            int _k = _tid * 4;
            _f4 _xv = *(const _f4*)(_xt + _k);
            int _idx = (((_k >> 3) & 1) * {half_n}) + ((_k >> 4) << 2) + ((_k >> 1) & 2);
            _xlt[_idx] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.x, _xv.y));
            _xlt[_idx + 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.z, _xv.w)); }}
          __builtin_amdgcn_s_barrier();
          if (_row_ok) {{
            int _ch0 = _l + _st * 64, _ch1 = _l + (_st ^ 1) * 64;
            int _bo0 = ((_kbase >> 5) + (_ch0 >> 1)) * 34, _bo1 = ((_kbase >> 5) + (_ch1 >> 1)) * 34;
            unsigned short _ds0 = *(const unsigned short*)(_rbase + _bo0);
            _u4 _wv0 = *(const _u4*)(_rbase + _bo0 + 2 + _h * 16);
            unsigned short _ds1 = *(const unsigned short*)(_rbase + _bo1);
            _u4 _wv1 = *(const _u4*)(_rbase + _bo1 + 2 + _h * 16);
            {_pipe_fma_step(0, T_pad, tile_lds_n, half_n)}
            {_pipe_fma_step(1, T_pad, tile_lds_n, half_n)} }} }}
        if (_row_ok) {{
          {red_c}
          if (_l == 0) {{ _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _out[_t * {out_features} + _row] = _acc[_t]; }} }} }} 0; }})"""
    tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
    return tok_r[0].store(_g9_nat(src, raw[0], x[0, 0, 0], out[0, 0, 0], bid, tid)).end(tid, bid).sink(arg=_nat_ki(kname, (0,)))

  if ultra and in_features == 1536 and T_pad in (2, 3):
    # Path D: 32-lane/row pipelined 3-step low-VGPR (VGPR=29, 7 WGs/CU * 4w = 28w/CU!)
    n_waves = 1 if out_features <= 64 else 4
    wg_rows, half_n = n_waves * 2, lds_n // 2
    row_blks = (out_features + wg_rows - 1) // wg_rows
    n_wg = min(row_blks, 256)
    max_iters = (row_blks + n_wg - 1) // n_wg
    bid, tid = UOp.range(n_wg, 0, AxisType.GLOBAL), UOp.range(n_waves * 64, 1, AxisType.LOCAL)
    red_c = _g9_interleaved_reduce(T_pad, 32, "_acc")
    src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
      typedef unsigned int _u4 __attribute__((ext_vector_type(4), aligned(2)));
      typedef float _f4 __attribute__((ext_vector_type(4)));
      const char* _raw = (const char*)(@0@); const float* _x = (const float*)(@1@); float* _out = (float*)(@2@);
      int _bid = (int)(@3@), _tid = (int)(@4@);
      __attribute__((shared)) unsigned int _xl[{T_pad * lds_n}];
      for (int _t = 0; _t < {T_pad}; ++_t) {{
        const float* _xt = _x + _t * {in_features}; unsigned int* _xlt = _xl + _t * {lds_n};
        for (int _k = _tid * 4; _k < {in_features}; _k += {n_waves * 64 * 4}) {{
          _f4 _xv = *(const _f4*)(_xt + _k);
          int _idx = (((_k >> 3) & 1) * {half_n}) + ((_k >> 4) << 2) + ((_k >> 1) & 2);
          _xlt[_idx] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.x, _xv.y));
          _xlt[_idx + 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.z, _xv.w)); }} }}
      __builtin_amdgcn_s_barrier();
      _h2 _sc = __builtin_bit_cast(_h2, 0x20002000u), _bi = __builtin_bit_cast(_h2, 0xc880c880u);
      int _hw = _tid >> 5, _sub = _tid & 31, _h = _sub & 1;
      for (int _it = 0; _it < {max_iters}; ++_it) {{
        int _rblk = _bid + _it * {n_wg}; if (_rblk >= {row_blks}) break;
        int _row = _rblk * {wg_rows} + _hw; if (_row >= {out_features}) continue;
        const char* _rbase = _raw + (long long)_row * {row_b};
        int _st = _row % 3;
        int _s0 = _st, _s1 = (_st == 2 ? 0 : _st + 1), _s2 = (_st == 0 ? 2 : _st - 1);
        int _ch0 = _sub + _s0 * 32, _ch1 = _sub + _s1 * 32, _ch2 = _sub + _s2 * 32;
        int _bo0 = (_ch0 >> 1) * 34, _bo1 = (_ch1 >> 1) * 34, _bo2 = (_ch2 >> 1) * 34;
        unsigned short _ds0 = *(const unsigned short*)(_rbase + _bo0);
        _u4 _wv0 = *(const _u4*)(_rbase + _bo0 + 2 + _h * 16);
        unsigned short _ds1 = *(const unsigned short*)(_rbase + _bo1);
        _u4 _wv1 = *(const _u4*)(_rbase + _bo1 + 2 + _h * 16);
        float _acc[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _acc[_t] = 0.0f;
        {_pipe_fma_step(0, T_pad, lds_n, half_n)}
        unsigned short _ds2 = *(const unsigned short*)(_rbase + _bo2);
        _u4 _wv2 = *(const _u4*)(_rbase + _bo2 + 2 + _h * 16);
        {_pipe_fma_step(1, T_pad, lds_n, half_n)}
        {_pipe_fma_step(2, T_pad, lds_n, half_n)}
        {red_c}
        if (_sub == 0) {{ _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _out[_t * {out_features} + _row] = _acc[_t]; }} }} 0; }})"""
    tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
    return tok_r[0].store(_g9_nat(src, raw[0], x[0, 0, 0], out[0, 0, 0], bid, tid)).end(tid, bid).sink(arg=_nat_ki(kname, (0,)))

  if in_features == 4096 and T_pad in (8, 12):
    # Path E: Batched nextn.eh_proj (T=8 or T=12): reads 8.91 MB weights ONCE across all T_pad rows!
    n_waves, k_tile, tile_lds_n, half_n = 4, 1024, 512, 256
    row_blks = (out_features + n_waves - 1) // n_waves
    n_wg = min(row_blks, 512)
    max_iters = (row_blks + n_wg - 1) // n_wg
    bid, tid = UOp.range(n_wg, 0, AxisType.GLOBAL), UOp.range(n_waves * 64, 1, AxisType.LOCAL)
    red_c = _g9_interleaved_reduce(T_pad, 64, "_acc")
    src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
      typedef unsigned int _u4 __attribute__((ext_vector_type(4), aligned(2)));
      typedef float _f4 __attribute__((ext_vector_type(4)));
      const char* _raw = (const char*)(@0@); const float* _x = (const float*)(@1@); float* _out = (float*)(@2@);
      int _bid = (int)(@3@), _tid = (int)(@4@);
      __attribute__((shared)) unsigned int _xl[{T_pad * tile_lds_n}];
      int _w = _tid >> 6, _l = _tid & 63, _h = _l & 1;
      _h2 _sc = __builtin_bit_cast(_h2, 0x20002000u), _bi = __builtin_bit_cast(_h2, 0xc880c880u);
      for (int _it = 0; _it < {max_iters}; ++_it) {{
        int _rblk = _bid + _it * {n_wg}; if (_rblk >= {row_blks}) break;
        int _row = _rblk * {n_waves} + _w;
        int _row_ok = (_row < {out_features});
        int _row_safe = _row_ok ? _row : ({out_features} - 1);
        const char* _rbase = _raw + (long long)__builtin_amdgcn_readfirstlane(_row_safe) * {row_b};
        float _acc[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _acc[_t] = 0.0f;
        _Pragma("unroll 1") for (int _kt = 0; _kt < 4; ++_kt) {{
          if (_it > 0 || _kt > 0) __builtin_amdgcn_s_barrier();
          int _kbase = _kt * {k_tile};
          for (int _t = 0; _t < {T_pad}; ++_t) {{
            const float* _xt = _x + _t * {in_features} + _kbase; unsigned int* _xlt = _xl + _t * {tile_lds_n};
            int _k = _tid * 4;
            _f4 _xv = *(const _f4*)(_xt + _k);
            int _idx = (((_k >> 3) & 1) * {half_n}) + ((_k >> 4) << 2) + ((_k >> 1) & 2);
            _xlt[_idx] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.x, _xv.y));
            _xlt[_idx + 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.z, _xv.w)); }}
          __builtin_amdgcn_s_barrier();
          if (_row_ok) {{
            int _bo = ((_kbase >> 5) + (_l >> 1)) * 34;
            float _d = (float)__builtin_bit_cast(_Float16, *(const unsigned short*)(_rbase + _bo)) * 128.0f;
            _u4 _wv = *(const _u4*)(_rbase + _bo + 2 + _h * 16);
            unsigned int _w0u = _wv.x ^ 0x80808080u, _w1u = _wv.y ^ 0x80808080u;
            _h2 _w00 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0u, 0x05010500u)), _sc, _bi);
            _h2 _w01 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0u, 0x05030502u)), _sc, _bi);
            _h2 _w10 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1u, 0x05010500u)), _sc, _bi);
            _h2 _w11 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1u, 0x05030502u)), _sc, _bi);
            unsigned int _w2u = _wv.z ^ 0x80808080u, _w3u = _wv.w ^ 0x80808080u;
            _h2 _w20 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w2u, 0x05010500u)), _sc, _bi);
            _h2 _w21 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w2u, 0x05030502u)), _sc, _bi);
            _h2 _w30 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w3u, 0x05010500u)), _sc, _bi);
            _h2 _w31 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w3u, 0x05030502u)), _sc, _bi);
            int _xo4 = _l * 4;
            _Pragma("unroll 1") for (int _t = 0; _t < {T_pad}; ++_t) {{
              int _xb = _t * {tile_lds_n} + _xo4;
              _h2 _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 0]), _w00, __builtin_bit_cast(_h2, 0u));
              _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 1]), _w01, _ha);
              _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 2]), _w10, _ha);
              _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 3]), _w11, _ha);
              _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + {half_n} + 0]), _w20, _ha);
              _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + {half_n} + 1]), _w21, _ha);
              _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + {half_n} + 2]), _w30, _ha);
              _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + {half_n} + 3]), _w31, _ha);
              _acc[_t] = __builtin_fmaf((float)_ha[0] + (float)_ha[1], _d, _acc[_t]); }} }} }}
        if (_row_ok) {{
          {red_c}
          if (_l == 0) {{ _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _out[_t * {out_features} + _row] = _acc[_t]; }} }} }} 0; }})"""
    tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
    return tok_r[0].store(_g9_nat(src, raw[0], x[0, 0, 0], out[0, 0, 0], bid, tid)).end(tid, bid).sink(arg=_nat_ki(kname, (0,)))

  chunk_k = (in_features in (4096, 8192) and T_pad * lds_n * 4 > 16384)
  if chunk_k:
    k_tile, tile_lds_n, half_n, n_ktiles = 2048, 1024, 512, in_features // 2048
    if in_features == 8192 and out_features <= 512:
      n_waves = 1 if out_features <= 64 else 2  # 2+ WGs/CU on 260x8192 to overlap 4 k-tile barriers!
      n_wg_cap = 256
    else:
      n_waves = 1 if out_features <= 64 else 4  # 4 waves/WG = 20 waves/CU at 12 KiB LDS!
      n_wg_cap = 256
    wg_rows = n_waves
    row_blks = (out_features + wg_rows - 1) // wg_rows
    n_wg = min(row_blks, n_wg_cap)
    if 1009 <= n_wg <= 1024: n_wg = 1025
    max_iters = (row_blks + n_wg - 1) // n_wg
    bid, tid = UOp.range(n_wg, 0, AxisType.GLOBAL), UOp.range(n_waves * 64, 1, AxisType.LOCAL)
    red_c = _g9_interleaved_reduce(T_pad, 64, "_a")
    fma_body = f"""
              _u4 _wv = *(const _u4*)(_rp + 1 + _h * 8);
              int _xo4 = _ch * 4;
              _h2 _ha[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _ha[_t] = __builtin_bit_cast(_h2, 0u);
              unsigned int _w0u = _wv.x ^ 0x80808080u, _w1u = _wv.y ^ 0x80808080u;
              _h2 _w00 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0u, 0x05010500u)), _sc, _bi);
              _h2 _w01 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0u, 0x05030502u)), _sc, _bi);
              _h2 _w10 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1u, 0x05010500u)), _sc, _bi);
              _h2 _w11 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1u, 0x05030502u)), _sc, _bi);
              _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{
                int _xb = _t * {tile_lds_n} + _xo4;
                _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 0]), _w00, _ha[_t]);
                _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 1]), _w01, _ha[_t]);
                _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 2]), _w10, _ha[_t]);
                _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 3]), _w11, _ha[_t]); }}
              unsigned int _w2u = _wv.z ^ 0x80808080u, _w3u = _wv.w ^ 0x80808080u;
              _h2 _w20 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w2u, 0x05010500u)), _sc, _bi);
              _h2 _w21 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w2u, 0x05030502u)), _sc, _bi);
              _h2 _w30 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w3u, 0x05010500u)), _sc, _bi);
              _h2 _w31 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w3u, 0x05030502u)), _sc, _bi);
              _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{
                int _xb = _t * {tile_lds_n} + {half_n} + _xo4;
                _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 0]), _w20, _ha[_t]);
                _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 1]), _w21, _ha[_t]);
                _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 2]), _w30, _ha[_t]);
                _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 3]), _w31, _ha[_t]); }}"""
    lds_tile_load = f"""int _kbase = _kt * {k_tile};
          for (int _t = 0; _t < {T_pad}; ++_t) {{
            const float* _xt = _x + _t * {in_features} + _kbase;
            unsigned int* _xlt = _xl + _t * {tile_lds_n};
            for (int _k = _tid * 4; _k < {k_tile}; _k += {n_waves * 64 * 4}) {{
              _f4 _xv = *(const _f4*)(_xt + _k);
              int _idx = (((_k >> 3) & 1) * {half_n}) + ((_k >> 4) << 2) + ((_k >> 1) & 2);
              _xlt[_idx] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.x, _xv.y));
              _xlt[_idx + 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.z, _xv.w)); }} }}"""
    if max_iters <= (3 if T_pad >= 5 else 4):
      # Outer _kt loop: loads x ONCE per k-tile across ALL max_iters rows (cuts barriers & x traffic up to 4x!)
      src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
        typedef unsigned int _u4 __attribute__((ext_vector_type(4), aligned(2)));
        typedef float _f4 __attribute__((ext_vector_type(4)));
        const unsigned short* _raw = (const unsigned short*)(@0@); const float* _x = (const float*)(@1@); float* _out = (float*)(@2@);
        int _bid = (int)(@3@), _tid = (int)(@4@);
        __attribute__((shared)) unsigned int _xl[{T_pad * tile_lds_n}];
        int _w = _tid >> 6, _l = _tid & 63, _h = _l & 1;
        _h2 _sc = __builtin_bit_cast(_h2, 0x20002000u), _bi = __builtin_bit_cast(_h2, 0xc880c880u);
        float _acc[{max_iters}][{T_pad}];
        _Pragma("unroll") for (int _it = 0; _it < {max_iters}; ++_it)
          _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _acc[_it][_t] = 0.0f;
        _Pragma("unroll 1") for (int _kt = 0; _kt < {n_ktiles}; ++_kt) {{
          if (_kt > 0) __builtin_amdgcn_s_barrier();
          {lds_tile_load}
          __builtin_amdgcn_s_barrier();
          _Pragma("unroll") for (int _it = 0; _it < {max_iters}; ++_it) {{
            int _rblk = _bid + _it * {n_wg}; if (_rblk >= {row_blks}) break;
            int _row = _rblk * {wg_rows} + _w; if (_row >= {out_features}) continue;
            const unsigned short* _rbase = _raw + (long long)__builtin_amdgcn_readfirstlane(_row) * {row_u16};
            int _st = __builtin_amdgcn_readfirstlane(_row & 1);
            _Pragma("unroll 1") for (int _s = 0; _s < 2; ++_s) {{
              int _si = _s ^ _st;
              int _ch = _l + _si * 64; int _blk = (_kbase >> 5) + (_ch >> 1);
              const unsigned short* _rp = _rbase + _blk * 17;
              float _d = (float)__builtin_bit_cast(_Float16, _rp[0]) * 128.0f;
              {fma_body}
              _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t)
                _acc[_it][_t] = __builtin_fmaf((float)_ha[_t][0] + (float)_ha[_t][1], _d, _acc[_it][_t]); }} }} }}
        _Pragma("unroll") for (int _it = 0; _it < {max_iters}; ++_it) {{
          int _rblk = _bid + _it * {n_wg}; if (_rblk >= {row_blks}) break;
          int _row = _rblk * {wg_rows} + _w; if (_row >= {out_features}) continue;
          float _a[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _a[_t] = _acc[_it][_t];
          {red_c}
          if (_l == 0) {{ _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _out[_t * {out_features} + _row] = _a[_t]; }} }} 0; }})"""
    else:
      src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
        typedef unsigned int _u4 __attribute__((ext_vector_type(4), aligned(2)));
        typedef float _f4 __attribute__((ext_vector_type(4)));
        const unsigned short* _raw = (const unsigned short*)(@0@); const float* _x = (const float*)(@1@); float* _out = (float*)(@2@);
        int _bid = (int)(@3@), _tid = (int)(@4@);
        __attribute__((shared)) unsigned int _xl[{T_pad * tile_lds_n}];
        int _w = _tid >> 6, _l = _tid & 63, _h = _l & 1;
        _h2 _sc = __builtin_bit_cast(_h2, 0x20002000u), _bi = __builtin_bit_cast(_h2, 0xc880c880u);
        for (int _it = 0; _it < {max_iters}; ++_it) {{
          int _rblk = _bid + _it * {n_wg}; if (_rblk >= {row_blks}) break;
          int _row = _rblk * {wg_rows} + _w;
          int _row_ok = (_row < {out_features});
          int _row_safe = _row_ok ? _row : ({out_features} - 1);
          const unsigned short* _rbase = _raw + (long long)__builtin_amdgcn_readfirstlane(_row_safe) * {row_u16};
          int _st = __builtin_amdgcn_readfirstlane(_row_safe & 1);
          float _a[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _a[_t] = 0.0f;
          _Pragma("unroll 1") for (int _kt = 0; _kt < {n_ktiles}; ++_kt) {{
            if (_it > 0 || _kt > 0) __builtin_amdgcn_s_barrier();
            {lds_tile_load}
            __builtin_amdgcn_s_barrier();
            if (_row_ok) {{
              _Pragma("unroll 1") for (int _s = 0; _s < 2; ++_s) {{
                int _si = _s ^ _st;
                int _ch = _l + _si * 64; int _blk = (_kbase >> 5) + (_ch >> 1);
                const unsigned short* _rp = _rbase + _blk * 17;
                float _d = (float)__builtin_bit_cast(_Float16, _rp[0]) * 128.0f;
                {fma_body}
                _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t)
                  _a[_t] = __builtin_fmaf((float)_ha[_t][0] + (float)_ha[_t][1], _d, _a[_t]); }} }} }}
          if (_row_ok) {{
            {red_c}
            if (_l == 0) {{ _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _out[_t * {out_features} + _row] = _a[_t]; }} }} }} 0; }})"""
  else:
    half_n = lds_n // 2
    def _fma_half_split(t_pad:int, lds_stride:int, hn:int, ch_expr:str) -> str:
      if t_pad == 1:
        return f"""int _xo4 = ({ch_expr}) * 4; _h2 _ha = __builtin_bit_cast(_h2, 0u);
              unsigned int _w0u = _wv.x ^ 0x80808080u, _w1u = _wv.y ^ 0x80808080u, _w2u = _wv.z ^ 0x80808080u, _w3u = _wv.w ^ 0x80808080u;
              _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo4 + 0]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0u, 0x05010500u)), _sc, _bi), _ha);
              _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo4 + 1]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0u, 0x05030502u)), _sc, _bi), _ha);
              _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo4 + 2]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1u, 0x05010500u)), _sc, _bi), _ha);
              _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo4 + 3]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1u, 0x05030502u)), _sc, _bi), _ha);
              _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[{hn} + _xo4 + 0]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w2u, 0x05010500u)), _sc, _bi), _ha);
              _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[{hn} + _xo4 + 1]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w2u, 0x05030502u)), _sc, _bi), _ha);
              _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[{hn} + _xo4 + 2]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w3u, 0x05010500u)), _sc, _bi), _ha);
              _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[{hn} + _xo4 + 3]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w3u, 0x05030502u)), _sc, _bi), _ha);"""
      return f"""int _xo4 = ({ch_expr}) * 4;
              _h2 _ha[{t_pad}]; _Pragma("unroll") for (int _t = 0; _t < {t_pad}; ++_t) _ha[_t] = __builtin_bit_cast(_h2, 0u);
              unsigned int _w0u = _wv.x ^ 0x80808080u, _w1u = _wv.y ^ 0x80808080u;
              _h2 _w00 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0u, 0x05010500u)), _sc, _bi);
              _h2 _w01 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0u, 0x05030502u)), _sc, _bi);
              _h2 _w10 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1u, 0x05010500u)), _sc, _bi);
              _h2 _w11 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1u, 0x05030502u)), _sc, _bi);
              _Pragma("unroll") for (int _t = 0; _t < {t_pad}; ++_t) {{
                int _xb = _t * {lds_stride} + _xo4;
                _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 0]), _w00, _ha[_t]);
                _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 1]), _w01, _ha[_t]);
                _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 2]), _w10, _ha[_t]);
                _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 3]), _w11, _ha[_t]); }}
              unsigned int _w2u = _wv.z ^ 0x80808080u, _w3u = _wv.w ^ 0x80808080u;
              _h2 _w20 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w2u, 0x05010500u)), _sc, _bi);
              _h2 _w21 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w2u, 0x05030502u)), _sc, _bi);
              _h2 _w30 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w3u, 0x05010500u)), _sc, _bi);
              _h2 _w31 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w3u, 0x05030502u)), _sc, _bi);
              _Pragma("unroll") for (int _t = 0; _t < {t_pad}; ++_t) {{
                int _xb = _t * {lds_stride} + {hn} + _xo4;
                _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 0]), _w20, _ha[_t]);
                _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 1]), _w21, _ha[_t]);
                _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 2]), _w30, _ha[_t]);
                _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 3]), _w31, _ha[_t]); }}"""
    if in_features in (1024, 2048, 4096, 8192):
      steps = n_ch // 64
      # Use 8 waves/WG on K=4096 T_pad=3..4 N>=2048 (16w/CU, 1 iter/WG -> -7.6 us on GDN_O/Attn_O T=4);
      # 4 waves/WG on K=2048 for T_pad >= 2 (with n_wg_cap=768 on LM_head T=4 -> -58 us).
      n_waves = (1 if out_features <= 64 else
                 8 if (in_features == 4096 and T_pad in (3, 4) and out_features >= 2048) else
                 4 if (in_features == 8192 or (in_features in (2048, 4096) and T_pad >= 2 and out_features >= 256)) else 2)
      n_wg_cap = (65 if in_features == 8192 else
                  768 if (in_features == 2048 and T_pad == 4 and out_features >= 32768) else
                  256 if (in_features == 4096 or (in_features == 2048 and T_pad >= 2 and out_features >= 256)) else 512)
      wg_rows = n_waves
      row_blks = (out_features + wg_rows - 1) // wg_rows
      n_wg = min(row_blks, n_wg_cap)
      if 1009 <= n_wg <= 1024: n_wg = 1025
      max_iters = (row_blks + n_wg - 1) // n_wg
      fma_c = _fma_half_split(T_pad, lds_n, half_n, "_ch")
      if T_pad == 1:
        body = f"""int _w = _tid >> 6, _l = _tid & 63, _h = _l & 1;
          for (int _it = 0; _it < {max_iters}; ++_it) {{
            int _rblk = _bid + _it * {n_wg}; if (_rblk >= {row_blks}) break;
            int _row = _rblk * {wg_rows} + _w; if (_row >= {out_features}) continue;
            const unsigned short* _rbase = _raw + (long long)__builtin_amdgcn_readfirstlane(_row) * {row_u16};
            int _st = __builtin_amdgcn_readfirstlane(_row & {steps - 1});
            float _acc = 0.0f;
            _Pragma("unroll 1") for (int _s = 0; _s < {steps}; ++_s) {{
              int _si = (_s + _st) & {steps - 1};
              int _ch = _l + _si * 64; int _blk = _ch >> 1;
              const unsigned short* _rp = _rbase + _blk * 17;
              float _d = (float)__builtin_bit_cast(_Float16, _rp[0]) * 128.0f;
              _u4 _wv = *(const _u4*)(_rp + 1 + _h * 8);
              {fma_c}
              _acc = __builtin_fmaf((float)_ha[0] + (float)_ha[1], _d, _acc); }}
            _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x401f));
            _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x201f));
            _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x101f));
            _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x081f));
            _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x041f));
            int _hi = __builtin_amdgcn_ds_bpermute(128, __builtin_bit_cast(int, _acc));
            if (_l == 0) _out[_row] = _acc + __builtin_bit_cast(float, _hi); }}"""
      else:
        red_c = _g9_interleaved_reduce(T_pad, 64, "_acc")
        body = f"""int _w = _tid >> 6, _l = _tid & 63, _h = _l & 1;
          for (int _it = 0; _it < {max_iters}; ++_it) {{
            int _rblk = _bid + _it * {n_wg}; if (_rblk >= {row_blks}) break;
            int _row = _rblk * {wg_rows} + _w; if (_row >= {out_features}) continue;
            const unsigned short* _rbase = _raw + (long long)__builtin_amdgcn_readfirstlane(_row) * {row_u16};
            int _st = __builtin_amdgcn_readfirstlane(_row & {steps - 1});
            float _acc[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _acc[_t] = 0.0f;
            _Pragma("unroll 1") for (int _s = 0; _s < {steps}; ++_s) {{
              int _si = (_s + _st) & {steps - 1};
              int _ch = _l + _si * 64; int _blk = _ch >> 1;
              const unsigned short* _rp = _rbase + _blk * 17;
              float _d = (float)__builtin_bit_cast(_Float16, _rp[0]) * 128.0f;
              _u4 _wv = *(const _u4*)(_rp + 1 + _h * 8);
              {fma_c}
              _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t)
                _acc[_t] = __builtin_fmaf((float)_ha[_t][0] + (float)_ha[_t][1], _d, _acc[_t]); }}
            {red_c}
            if (_l == 0) {{ _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _out[_t * {out_features} + _row] = _acc[_t]; }} }}"""
    elif in_features in (512, 1536):
      steps = n_ch // 32
      n_waves = 1 if out_features <= 64 else 4
      wg_rows = n_waves * 2
      row_blks = (out_features + wg_rows - 1) // wg_rows
      n_wg = min(row_blks, 256)
      max_iters = (row_blks + n_wg - 1) // n_wg
      st_expr = "_row % 3" if steps == 3 else "0"
      fma_c = _fma_half_split(T_pad, lds_n, half_n, "_ch")
      if T_pad == 1:
        body = f"""int _hw = _tid >> 5, _sub = _tid & 31, _h = _sub & 1;
          for (int _it = 0; _it < {max_iters}; ++_it) {{
            int _rblk = _bid + _it * {n_wg}; if (_rblk >= {row_blks}) break;
            int _row = _rblk * {wg_rows} + _hw; if (_row >= {out_features}) continue;
            const unsigned short* _rbase = _raw + (long long)_row * {row_u16};
            int _st = {st_expr};
            float _acc = 0.0f;
            _Pragma("unroll 1") for (int _s = 0; _s < {steps}; ++_s) {{
              int _si = _s + _st; if (_si >= {steps}) _si -= {steps};
              int _ch = _sub + _si * 32; int _blk = _ch >> 1;
              const unsigned short* _rp = _rbase + _blk * 17;
              float _d = (float)__builtin_bit_cast(_Float16, _rp[0]) * 128.0f;
              _u4 _wv = *(const _u4*)(_rp + 1 + _h * 8);
              {fma_c}
              _acc = __builtin_fmaf((float)_ha[0] + (float)_ha[1], _d, _acc); }}
            _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x401f));
            _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x201f));
            _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x101f));
            _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x081f));
            _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x041f));
            if (_sub == 0) _out[_row] = _acc; }}"""
      else:
        red_c = _g9_interleaved_reduce(T_pad, 32, "_acc")
        body = f"""int _hw = _tid >> 5, _sub = _tid & 31, _h = _sub & 1;
          for (int _it = 0; _it < {max_iters}; ++_it) {{
            int _rblk = _bid + _it * {n_wg}; if (_rblk >= {row_blks}) break;
            int _row = _rblk * {wg_rows} + _hw; if (_row >= {out_features}) continue;
            const unsigned short* _rbase = _raw + (long long)_row * {row_u16};
            int _st = {st_expr};
            float _acc[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _acc[_t] = 0.0f;
            _Pragma("unroll 1") for (int _s = 0; _s < {steps}; ++_s) {{
              int _si = _s + _st; if (_si >= {steps}) _si -= {steps};
              int _ch = _sub + _si * 32; int _blk = _ch >> 1;
              const unsigned short* _rp = _rbase + _blk * 17;
              float _d = (float)__builtin_bit_cast(_Float16, _rp[0]) * 128.0f;
              _u4 _wv = *(const _u4*)(_rp + 1 + _h * 8);
              {fma_c}
              _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t)
                _acc[_t] = __builtin_fmaf((float)_ha[_t][0] + (float)_ha[_t][1], _d, _acc[_t]); }}
            {red_c}
            if (_sub == 0) {{ _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _out[_t * {out_features} + _row] = _acc[_t]; }} }}"""
    else:  # in_features == 192 (n_ch == 12): 16 lanes/row -> 4 rows/wave64
      n_waves = 1 if out_features <= 64 else 4
      wg_rows = n_waves * 4
      row_blks = (out_features + wg_rows - 1) // wg_rows
      n_wg = min(row_blks, 256)
      max_iters = (row_blks + n_wg - 1) // n_wg
      fma_c = _fma_half_split(T_pad, lds_n, half_n, "_sub")
      if T_pad == 1:
        body = f"""int _qw = _tid >> 4, _sub = _tid & 15, _h = _sub & 1;
          for (int _it = 0; _it < {max_iters}; ++_it) {{
            int _rblk = _bid + _it * {n_wg}; if (_rblk >= {row_blks}) break;
            int _row = _rblk * {wg_rows} + _qw; if (_row >= {out_features}) continue;
            float _acc = 0.0f;
            if (_sub < {n_ch}) {{
              int _blk = _sub >> 1;
              const unsigned short* _rp = _raw + (long long)_row * {row_u16} + _blk * 17;
              float _d = (float)__builtin_bit_cast(_Float16, _rp[0]) * 128.0f;
              _u4 _wv = *(const _u4*)(_rp + 1 + _h * 8);
              {fma_c}
              _acc = ((float)_ha[0] + (float)_ha[1]) * _d; }}
            _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x201f));
            _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x101f));
            _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x081f));
            _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x041f));
            if (_sub == 0) _out[_row] = _acc; }}"""
      else:
        red_c = _g9_interleaved_reduce(T_pad, 16, "_acc")
        body = f"""int _qw = _tid >> 4, _sub = _tid & 15, _h = _sub & 1;
          for (int _it = 0; _it < {max_iters}; ++_it) {{
            int _rblk = _bid + _it * {n_wg}; if (_rblk >= {row_blks}) break;
            int _row = _rblk * {wg_rows} + _qw; if (_row >= {out_features}) continue;
            float _acc[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _acc[_t] = 0.0f;
            if (_sub < {n_ch}) {{
              int _blk = _sub >> 1;
              const unsigned short* _rp = _raw + (long long)_row * {row_u16} + _blk * 17;
              float _d = (float)__builtin_bit_cast(_Float16, _rp[0]) * 128.0f;
              _u4 _wv = *(const _u4*)(_rp + 1 + _h * 8);
              {fma_c}
              _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t)
                _acc[_t] = ((float)_ha[_t][0] + (float)_ha[_t][1]) * _d; }}
            {red_c}
            if (_sub == 0) {{ _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _out[_t * {out_features} + _row] = _acc[_t]; }} }}"""
    bid, tid = UOp.range(n_wg, 0, AxisType.GLOBAL), UOp.range(n_waves * 64, 1, AxisType.LOCAL)
    if T_pad == 1:
      lds_load = f"""__attribute__((shared)) unsigned int _xl[{lds_n}];
      for (int _k = _tid * 4; _k < {in_features}; _k += {n_waves * 64 * 4}) {{
        _f4 _xv = *(const _f4*)(_x + _k);
        int _idx = (((_k >> 3) & 1) * {half_n}) + ((_k >> 4) << 2) + ((_k >> 1) & 2);
        _xl[_idx] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.x, _xv.y));
        _xl[_idx + 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.z, _xv.w)); }}"""
    else:
      lds_load = f"""__attribute__((shared)) unsigned int _xl[{T_pad * lds_n}];
      for (int _t = 0; _t < {T_pad}; ++_t) {{
        const float* _xt = _x + _t * {in_features};
        unsigned int* _xlt = _xl + _t * {lds_n};
        for (int _k = _tid * 4; _k < {in_features}; _k += {n_waves * 64 * 4}) {{
          _f4 _xv = *(const _f4*)(_xt + _k);
          int _idx = (((_k >> 3) & 1) * {half_n}) + ((_k >> 4) << 2) + ((_k >> 1) & 2);
          _xlt[_idx] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.x, _xv.y));
          _xlt[_idx + 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.z, _xv.w)); }} }}"""
    src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
      typedef unsigned int _u4 __attribute__((ext_vector_type(4), aligned(2)));
      typedef float _f4 __attribute__((ext_vector_type(4)));
      const unsigned short* _raw = (const unsigned short*)(@0@); const float* _x = (const float*)(@1@); float* _out = (float*)(@2@);
      int _bid = (int)(@3@), _tid = (int)(@4@);
      {lds_load}
      __builtin_amdgcn_s_barrier();
      _h2 _sc = __builtin_bit_cast(_h2, 0x20002000u), _bi = __builtin_bit_cast(_h2, 0xc880c880u);
      {body} 0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  kname = "gfx900_q8_lds_gemv" if T_pad == 1 else f"gfx900_q8_lds_gemv_t{T_pad}"
  return tok_r[0].store(_g9_nat(src, raw[0], x[0, 0, 0], out[0, 0, 0], bid, tid)).end(tid, bid).sink(
    arg=_nat_ki(kname, (0,)))

@functools.cache
def gfx900_q8_qkvg_ba(out_qkvg:int, H_v:int, in_features:int, rb_q:int, rb_ba:int, T_pad:int=1) -> UOp:
  # Fused Q8_0 attn_qkv_gate (out_qkvg x 2048) + ssm_beta_alpha (2*H_v x 2048) + gdn_ba_act (beta=sigmoid, alpha=exp(sa*softplus(a+dtb))):
  # Eliminates 60 kernel launches + 60 PM4 barriers across 30 GDN layers; 8 waves/WG, VGPR=28, 32-40w/CU, 0 B spills!
  assert in_features == 2048 and 1 <= T_pad <= 6 and out_qkvg >= 64 and H_v >= 1
  qkvg_out = _p(0, (1, T_pad, out_qkvg), dtypes.float32)
  beta_out = _p(1, (1, H_v, T_pad), dtypes.float32)
  alpha_out = _p(2, (1, H_v, T_pad, 1), dtypes.float32)
  raw_q = _p(3, (rb_q,), dtypes.uint8)
  raw_ba = _p(4, (rb_ba,), dtypes.uint8)
  x = _p(5, (1, T_pad, in_features), dtypes.float32)
  dtb = _p(6, (H_v,), dtypes.float32)
  sa = _p(7, (H_v,), dtypes.float32)
  n_waves, row_b, lds_n, half_n = 8, (in_features // 32) * 34, in_features // 2, in_features // 4
  q_blks = (out_qkvg + n_waves - 1) // n_waves
  ba_blks = (2 * H_v + n_waves - 1) // n_waves
  tot_blks = q_blks + ba_blks
  n_wg = min(tot_blks, 512)
  max_iters = (tot_blks + n_wg - 1) // n_wg
  bid, tid = UOp.range(n_wg, 0, AxisType.GLOBAL), UOp.range(n_waves * 64, 1, AxisType.LOCAL)
  red_c = _g9_interleaved_reduce(T_pad, 64, "_acc")
  def _step(si:int) -> str:
    return f"""{{
      float _d = (float)__builtin_bit_cast(_Float16, _ds{si}) * 128.0f;
      int _xo4 = _ch{si} * 4;
      _h2 _ha[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _ha[_t] = __builtin_bit_cast(_h2, 0u);
      unsigned int _w0u = _wv{si}.x ^ 0x80808080u, _w1u = _wv{si}.y ^ 0x80808080u;
      _h2 _w00 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0u, 0x05010500u)), _sc, _bi);
      _h2 _w01 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0u, 0x05030502u)), _sc, _bi);
      _h2 _w10 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1u, 0x05010500u)), _sc, _bi);
      _h2 _w11 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1u, 0x05030502u)), _sc, _bi);
      _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{
        int _xb = _t * {lds_n} + _xo4;
        _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 0]), _w00, _ha[_t]);
        _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 1]), _w01, _ha[_t]);
        _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 2]), _w10, _ha[_t]);
        _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 3]), _w11, _ha[_t]); }}
      unsigned int _w2u = _wv{si}.z ^ 0x80808080u, _w3u = _wv{si}.w ^ 0x80808080u;
      _h2 _w20 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w2u, 0x05010500u)), _sc, _bi);
      _h2 _w21 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w2u, 0x05030502u)), _sc, _bi);
      _h2 _w30 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w3u, 0x05010500u)), _sc, _bi);
      _h2 _w31 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w3u, 0x05030502u)), _sc, _bi);
      _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{
        int _xb = _t * {lds_n} + {half_n} + _xo4;
        _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 0]), _w20, _ha[_t]);
        _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 1]), _w21, _ha[_t]);
        _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 2]), _w30, _ha[_t]);
        _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 3]), _w31, _ha[_t]); }}
      _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t)
        _acc[_t] = __builtin_fmaf((float)_ha[_t][0] + (float)_ha[_t][1], _d, _acc[_t]); }}"""
  src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
    typedef unsigned int _u4 __attribute__((ext_vector_type(4), aligned(2)));
    typedef float _f4 __attribute__((ext_vector_type(4)));
    const char* _rq = (const char*)(@0@); const char* _rba = (const char*)(@1@);
    const float* _x = (const float*)(@2@); const float* _dtb = (const float*)(@3@); const float* _sa = (const float*)(@4@);
    float* _oq = (float*)(@5@); float* _ob = (float*)(@6@); float* _oa = (float*)(@7@);
    int _bid = (int)(@8@), _tid = (int)(@9@);
    __attribute__((shared)) unsigned int _xl[{T_pad * lds_n}];
    for (int _t = 0; _t < {T_pad}; ++_t) {{
      const float* _xt = _x + _t * {in_features}; unsigned int* _xlt = _xl + _t * {lds_n};
      for (int _k = _tid * 4; _k < {in_features}; _k += {n_waves * 64 * 4}) {{
        _f4 _xv = *(const _f4*)(_xt + _k);
        int _idx = (((_k >> 3) & 1) * {half_n}) + ((_k >> 4) << 2) + ((_k >> 1) & 2);
        _xlt[_idx] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.x, _xv.y));
        _xlt[_idx + 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.z, _xv.w)); }} }}
    __builtin_amdgcn_s_barrier();
    _h2 _sc = __builtin_bit_cast(_h2, 0x20002000u), _bi = __builtin_bit_cast(_h2, 0xc880c880u);
    int _w = _tid >> 6, _l = _tid & 63, _h = _l & 1;
    int _off_d = (_l >> 1) * 34, _off_w = _off_d + 2 + _h * 16;
    for (int _it = 0; _it < {max_iters}; ++_it) {{
      int _rblk = _bid + _it * {n_wg}; if (_rblk >= {tot_blks}) break;
      int _is_ba = (_rblk >= {q_blks});
      int _row = (_is_ba ? (_rblk - {q_blks}) : _rblk) * {n_waves} + _w;
      if (_is_ba ? (_row >= {2 * H_v}) : (_row >= {out_qkvg})) continue;
      int _r0 = __builtin_amdgcn_readfirstlane(_row);
      const char* _rbase = (_is_ba ? _rba : _rq) + (long long)_r0 * {row_b};
      int _st = _r0 & 1;
      const char* _rb0 = _rbase + _st * 1088;
      const char* _rb1 = _rbase + (_st ^ 1) * 1088;
      int _ch0 = _l + _st * 64, _ch1 = _l + (_st ^ 1) * 64;
      unsigned short _ds0 = *(const unsigned short*)(_rb0 + _off_d);
      _u4 _wv0 = *(const _u4*)(_rb0 + _off_w);
      unsigned short _ds1 = *(const unsigned short*)(_rb1 + _off_d);
      _u4 _wv1 = *(const _u4*)(_rb1 + _off_w);
      __asm__ volatile("" : "+v"(_ds0), "+v"(_ds1), "+v"(_wv0.x), "+v"(_wv1.x));
      float _acc[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _acc[_t] = 0.0f;
      {_step(0)}
      {_step(1)}
      {red_c}
      if (_l == 0) {{
        if (!_is_ba) {{
          _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _oq[_t * {out_qkvg} + _row] = _acc[_t];
        }} else if (_row < {H_v}) {{
          _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t)
            _ob[_row * {T_pad} + _t] = 1.0f / (1.0f + __builtin_amdgcn_exp2f(-_acc[_t] * 1.4426950408889634f));
        }} else {{
          int _hh = _row - {H_v}; float _dtv = _dtb[_hh], _sav = _sa[_hh];
          _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{
            float _g = _acc[_t] + _dtv;
            float _ag = _g < 0.0f ? -_g : _g;
            float _sp = (_g > 0.0f ? _g : 0.0f) + __builtin_amdgcn_logf(1.0f + __builtin_amdgcn_exp2f(-_ag * 1.4426950408889634f)) * 0.6931471805599453f;
            _oa[_hh * {T_pad} + _t] = __builtin_amdgcn_exp2f(_sp * _sav * 1.4426950408889634f); }} }} }} }} 0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  kname = "gfx900_q8_qkvg_ba" if T_pad == 1 else f"gfx900_q8_qkvg_ba_t{T_pad}"
  return tok_r[0].store(_g9_nat(src, raw_q[0], raw_ba[0], x[0, 0, 0], dtb[0], sa[0], qkvg_out[0, 0, 0], beta_out[0, 0, 0], alpha_out[0, 0, 0, 0], bid, tid)).end(tid, bid).sink(
    arg=_nat_ki(kname, (0, 1, 2)))

@functools.cache
def gfx900_dense_gemv(out_features:int, in_features:int, w_dt:DType, T_pad:int=1) -> UOp:
  # Vega 10 Wave64 K-staggered dealiased F32/BF16 GEMV (breaks 4KB/8KB HBM2 bank aliasing -> 360-429 GB/s!)
  assert w_dt in (dtypes.float32, dtypes.bfloat16) and in_features % 512 == 0 and out_features % 2 == 0 and 1 <= T_pad <= 6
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
    red_c = _g9_interleaved_reduce(T_pad, 64, "_acc")
    if w_dt == dtypes.float32:
      steps = in_features // 256
      src = f"""({{ typedef float _f4 __attribute__((ext_vector_type(4)));
        const float* _w = (const float*)(@0@); const float* _x = (const float*)(@1@); float* _out = (float*)(@2@);
        int _bid = (int)(@3@), _tid = (int)(@4@); int _wi = _tid >> 6, _l = _tid & 63;
        int _row = _bid * {n_waves} + _wi;
        const float* _wr = _w + (long long)__builtin_amdgcn_readfirstlane(_row) * {in_features};
        float _acc[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _acc[_t] = 0.0f;
        int _st = __builtin_amdgcn_readfirstlane(_row & {steps - 1});
        _Pragma("unroll 1") for (int _s = 0; _s < {steps}; ++_s) {{
          int _k = (((_s + _st) & {steps - 1}) * 64 + _l) * 4;
          _f4 _wv = *(const _f4*)(_wr + _k);
          _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{
            _f4 _xv = *(const _f4*)(_x + _t * {in_features} + _k);
            _acc[_t] = __builtin_fmaf(_wv.x, _xv.x, __builtin_fmaf(_wv.y, _xv.y, __builtin_fmaf(_wv.z, _xv.z, __builtin_fmaf(_wv.w, _xv.w, _acc[_t])))); }} }}
        {red_c}
        if (_l == 0) {{ _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _out[_t * {out_features} + _row] = _acc[_t]; }} 0; }})"""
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
        _Pragma("unroll 1") for (int _s = 0; _s < {steps}; ++_s) {{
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
        {red_c}
        if (_l == 0) {{ _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{
          unsigned int _u = __builtin_bit_cast(unsigned int, _acc[_t]);
          _out[_t * {out_features} + _row] = (unsigned short)((_u + 0x7fffu + ((_u >> 16) & 1u)) >> 16); }} }} 0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  kname = f"gfx900_dense_gemv_{w_dt.name}" if T_pad == 1 else f"gfx900_dense_gemv_{w_dt.name}_t{T_pad}"
  return tok_r[0].store(_g9_nat(src, w[0, 0], x[0, 0, 0], out[0, 0, 0], bid, tid)).end(tid, bid).sink(
    arg=_nat_ki(kname, (0,)))

@functools.cache
def gfx900_dual_quant_gemv(out_features:int, in_features:int, qt0:int, raw_bytes0:int, qt1:int, raw_bytes1:int, *,
                           do_swiglu:bool, T_pad:int=1) -> UOp:
  # Vega 10 Wave64 LDS-staged SADDR dual Q8_0/Q6_K decode GEMV (VDR=4 1-step for Q6_K K=2048!), weight-reusing for T_pad in (1, 2, 3)!
  from slopkernels.src.amd_gguf import Q8_0, Q6_K
  assert qt0 == qt1 and qt0 in (Q8_0, Q6_K) and in_features == 2048 and out_features % 2 == 0 and 1 <= T_pad <= 6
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
    red_c = _g9_interleaved_reduce(T_pad, 64, "_tot")
    store_c = (f"""if (_l == 0) {{ _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t)
      _out0[_t * {out_features} + _row] = (_res0[_t] / (1.0f + __builtin_amdgcn_exp2f(-_res0[_t] * 1.4426950408889634f))) * _res1[_t]; }}"""
      if do_swiglu else f"""if (_l == 0) {{ _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{
      _out0[_t * {out_features} + _row] = _res0[_t]; _out1[_t * {out_features} + _row] = _res1[_t]; }} }}""")
    if qt0 == Q8_0:
      row_u16 = (in_features // 32) * 17
      inner = f"""
        long long _roff = (long long)__builtin_amdgcn_readfirstlane(_row) * {row_u16};
        float _res0[{T_pad}], _res1[{T_pad}];
        _Pragma("unroll 1") for (int _p = 0; _p < 2; ++_p) {{
          const unsigned short* _rb = ((_p == 0) ? _r0 : _r1) + _roff;
          float _tot[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _tot[_t] = 0.0f;
          _Pragma("unroll 1") for (int _s = 0; _s < 2; ++_s) {{
            int _ch = _l + _s * 64; int _blk = _ch >> 1; int _h = _l & 1; int _xo4 = _ch * 4;
            const unsigned short* _rp = _rb + _blk * 17;
            float _d = (float)__builtin_bit_cast(_Float16, _rp[0]) * 128.0f;
            _u4 _wv = *(const _u4*)(_rp + 1 + _h * 8);
            _h2 _ha[{T_pad}]; _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) _ha[_t] = __builtin_bit_cast(_h2, 0u);
            unsigned int _w0u = _wv.x ^ 0x80808080u, _w1u = _wv.y ^ 0x80808080u;
            _h2 _w00 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0u, 0x05010500u)), _sc, _bi);
            _h2 _w01 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0u, 0x05030502u)), _sc, _bi);
            _h2 _w10 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1u, 0x05010500u)), _sc, _bi);
            _h2 _w11 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1u, 0x05030502u)), _sc, _bi);
            _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{
              int _xb = _t * 1024 + _xo4;
              _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 0]), _w00, _ha[_t]);
              _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 1]), _w01, _ha[_t]);
              _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 2]), _w10, _ha[_t]);
              _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 3]), _w11, _ha[_t]); }}
            unsigned int _w2u = _wv.z ^ 0x80808080u, _w3u = _wv.w ^ 0x80808080u;
            _h2 _w20 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w2u, 0x05010500u)), _sc, _bi);
            _h2 _w21 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w2u, 0x05030502u)), _sc, _bi);
            _h2 _w30 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w3u, 0x05010500u)), _sc, _bi);
            _h2 _w31 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w3u, 0x05030502u)), _sc, _bi);
            _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{
              int _xb = _t * 1024 + 512 + _xo4;
              _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 0]), _w20, _ha[_t]);
              _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 1]), _w21, _ha[_t]);
              _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 2]), _w30, _ha[_t]);
              _ha[_t] = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 3]), _w31, _ha[_t]); }}
            _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t)
              _tot[_t] = __builtin_fmaf((float)_ha[_t][0] + (float)_ha[_t][1], _d, _tot[_t]); }}
          {red_c}
          _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{ if (_p == 0) _res0[_t] = _tot[_t]; else _res1[_t] = _tot[_t]; }} }}"""
      sc_bi = "_h2 _sc = __builtin_bit_cast(_h2, 0x20002000u), _bi = __builtin_bit_cast(_h2, 0xc880c880u);"
      lds_load = f"""__attribute__((shared)) unsigned int _xl[{T_pad * 1024}];
        for (int _t = 0; _t < {T_pad}; ++_t) {{
          const float* _xt = _x + _t * 2048; unsigned int* _xlt = _xl + _t * 1024;
          for (int _k = _tid * 4; _k < 2048; _k += {n_waves * 64 * 4}) {{
            _f4 _xv = *(const _f4*)(_xt + _k);
            int _idx = (((_k >> 3) & 1) * 512) + ((_k >> 4) << 2) + ((_k >> 1) & 2);
            _xlt[_idx] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.x, _xv.y));
            _xlt[_idx + 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.z, _xv.w)); }} }}"""
    else:
      row_u16 = (in_features // 256) * 105
      inner = f"""
        int _sb = _l >> 3, _l8 = _l & 7; int _nh = _l8 >> 2, _l4 = _l8 & 3; int _xbase = _sb * 128 + _nh * 64 + _l4 * 4;
        long long _roff = (long long)__builtin_amdgcn_readfirstlane(_row) * {row_u16};
        float _res0[{T_pad}], _res1[{T_pad}];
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
          {red_c}
          _Pragma("unroll") for (int _t = 0; _t < {T_pad}; ++_t) {{ if (_p == 0) _res0[_t] = _tot[_t]; else _res1[_t] = _tot[_t]; }} }}"""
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
  return tok_r[0].store(_g9_nat(src, *cargs)).end(tid, bid).sink(arg=_nat_ki(kname, (0,) if do_swiglu else (0, 1)))

@functools.cache
def _g9_wave_dedup_sel(M:int, num_experts:int) -> str:
  # Wave-private inline expert deduplication for M = T_pad * topk <= 64 (0 B extra LDS, 0 extra barriers!).
  # Produces uniform SGPRs _n_uniq, _zmask, and wave-lane table (_my_uexp, _my_umask / _my_umask_lo+_my_umask_hi).
  if M <= 32:
    return f"""
      int _ei = (_l < {M}) ? (_sel[_l] - (int)(@7@)) : -1;
      int _ok_e = (_ei >= 0 && _ei < {num_experts});
      unsigned int _match = 0u;
      if (_ok_e) {{
        _Pragma("unroll") for (int _j = 0; _j < {M}; ++_j) {{
          int _ej = __builtin_amdgcn_ds_bpermute(_j << 2, _ei);
          if (_ej == _ei) _match |= (1u << _j); }} }}
      int _is_first = _ok_e && ((_match & ((1u << _l) - 1u)) == 0u);
      unsigned int _fmask = (unsigned int)__builtin_amdgcn_ballot_w64(_is_first);
      unsigned int _zmask = (unsigned int)__builtin_amdgcn_ballot_w64((_l < {M}) && !_ok_e);
      int _n_uniq = __builtin_popcount(_fmask);
      unsigned int _fm = _fmask; int _rem = _l, _pos = 0;
      {{ int _c = __builtin_popcount(_fm & 0x0000ffffu); if (_rem >= _c) {{ _rem -= _c; _pos += 16; _fm >>= 16; }} }}
      {{ int _c = __builtin_popcount(_fm & 0x000000ffu); if (_rem >= _c) {{ _rem -= _c; _pos += 8;  _fm >>= 8;  }} }}
      {{ int _c = __builtin_popcount(_fm & 0x0000000fu); if (_rem >= _c) {{ _rem -= _c; _pos += 4;  _fm >>= 4;  }} }}
      {{ int _c = __builtin_popcount(_fm & 0x00000003u); if (_rem >= _c) {{ _rem -= _c; _pos += 2;  _fm >>= 2;  }} }}
      {{ int _c = (int)(_fm & 1u);                        if (_rem >= _c) {{ _pos += 1; }} }}
      int _my_uexp = __builtin_amdgcn_ds_bpermute(_pos << 2, _ei);
      unsigned int _my_umask = (unsigned int)__builtin_amdgcn_ds_bpermute(_pos << 2, (int)_match);"""
  assert M <= 64
  # NOTE: On gfx900, HIPRenderer redefines __builtin_amdgcn_ds_bpermute to _tg_bpermute_w32 (ORs (lane&32)<<2 into addr,
  # preventing lanes 32..63 from reading lanes 0..31). For M > 32 we use v_readlane_b32 (constant lane _j across all 64
  # lanes) and raw Wave64 ds_bpermute_b32 inline asm (dynamic lane _pos across all 64 lanes).
  return f"""
    int _ei = (_l < {M}) ? (_sel[_l] - (int)(@7@)) : -1;
    int _ok_e = (_ei >= 0 && _ei < {num_experts});
    int _ei_v = _ok_e ? _ei : -1;
    unsigned long long _match = 0ull;
    _Pragma("unroll") for (int _j = 0; _j < {M}; ++_j) {{
      int _ej = __builtin_amdgcn_readlane(_ei_v, _j);
      if (_ok_e && _ej == _ei_v) _match |= (1ull << _j); }}
    int _is_first = _ok_e && ((_match & ((1ull << _l) - 1ull)) == 0ull);
    unsigned long long _fmask = (unsigned long long)__builtin_amdgcn_ballot_w64(_is_first);
    unsigned long long _zmask = (unsigned long long)__builtin_amdgcn_ballot_w64((_l < {M}) && !_ok_e);
    int _n_uniq = __builtin_popcountll(_fmask);
    unsigned long long _fm = _fmask; int _rem = _l, _pos = 0;
    {{ int _c = __builtin_popcount((unsigned int)_fm); if (_rem >= _c) {{ _rem -= _c; _pos += 32; _fm >>= 32; }} }}
    unsigned int _fm32 = (unsigned int)_fm;
    {{ int _c = __builtin_popcount(_fm32 & 0x0000ffffu); if (_rem >= _c) {{ _rem -= _c; _pos += 16; _fm32 >>= 16; }} }}
    {{ int _c = __builtin_popcount(_fm32 & 0x000000ffu); if (_rem >= _c) {{ _rem -= _c; _pos += 8;  _fm32 >>= 8;  }} }}
    {{ int _c = __builtin_popcount(_fm32 & 0x0000000fu); if (_rem >= _c) {{ _rem -= _c; _pos += 4;  _fm32 >>= 4;  }} }}
    {{ int _c = __builtin_popcount(_fm32 & 0x00000003u); if (_rem >= _c) {{ _rem -= _c; _pos += 2;  _fm32 >>= 2;  }} }}
    {{ int _c = (int)(_fm32 & 1u);                        if (_rem >= _c) {{ _pos += 1; }} }}
    int _pa = _pos << 2, _my_uexp, _ml_i, _mh_i;
    int _ml_src = (int)(unsigned int)_match, _mh_src = (int)(unsigned int)(_match >> 32);
    __asm__ volatile(
      "ds_bpermute_b32 %0, %3, %4\\n\\t"
      "ds_bpermute_b32 %1, %3, %5\\n\\t"
      "ds_bpermute_b32 %2, %3, %6\\n\\t"
      "s_waitcnt lgkmcnt(0)"
      : "=&v"(_my_uexp), "=&v"(_ml_i), "=&v"(_mh_i)
      : "v"(_pa), "v"(_ei_v), "v"(_ml_src), "v"(_mh_src));
    unsigned int _my_umask_lo = (unsigned int)_ml_i;
    unsigned int _my_umask_hi = (unsigned int)_mh_i;"""

def gfx900_moe_dual_swiglu(num_experts:int, topk:int, out_features:int, in_features:int, qt:int, raw_bytes:int, T_pad:int=1, *, ndev:int=1, soa:bool=False) -> UOp:
  # Vega 10 VDR=4 Q6_K / Q8_0 fused MoE gate + up + SwiGLU:
  # - Q6_K T=1: low-VGPR SGPR-base-ptr SoA/AoS (VGPR=28 -> 36w/CU!)
  # - Q6_K T=2..4 (T*topk<=32): wave-private readlane expert deduplication (0 extra LDS, reads shared experts ONCE!)
  from slopkernels.src.amd_gguf import Q6_K, Q8_0
  assert qt in (Q6_K, Q8_0) and in_features == 2048 and out_features % 4 == 0 and 1 <= T_pad <= 6
  out = _p(0, (1, T_pad, topk, out_features), dtypes.float32)
  raw_g, raw_u = _p(1, (raw_bytes,), dtypes.uint8), _p(2, (raw_bytes,), dtypes.uint8)
  sel, x = _p(3, (1, T_pad, topk), dtypes.int32), _p(4, (1, T_pad, in_features), dtypes.float32)
  dev_off = (UOp.range(ndev, 10, AxisType.DEVICE) * num_experts).cast(dtypes.int32) if ndev > 1 else UOp.const(0, dtypes.int32)
  kname = ("gfx900_moe_dual_swiglu" if (qt == Q6_K and T_pad == 1) else f"gfx900_moe_dual_swiglu_q{qt}_t{T_pad}") + ("_soa" if soa else "")
  row_u16 = (in_features // 256) * 105 if qt == Q6_K else (in_features // 32) * 17
  exp_u16 = out_features * row_u16

  if qt == Q6_K and (T_pad == 1 or (T_pad * topk <= 64 and out_features % 8 == 0)):
    n_sb_d, n_be_d = in_features // 256, out_features * (in_features // 256)
    if soa:
      q6_load = f"""
          const unsigned short* _eb = ((_p == 0) ? _rg : _ru) + (long long)_exp * {exp_u16};
          const unsigned short* _qlb = _eb + _r_blk * 64;
          const unsigned short* _qhb = _eb + {n_be_d * 64} + _r_blk * 32;
          const unsigned short* _scb = _eb + {n_be_d * 96} + _r_blk * 8;
          const unsigned short* _db  = _eb + {n_be_d * 104} + _r_blk;
          float _d = (float)__builtin_bit_cast(_Float16, _db[_sb]) * 32.0f;
          _u2a _sc2 = *(const _u2a*)(_scb + _sb * 8 + _nh * 4);
          _u2a _wl0 = *(const _u2a*)(_qlb + _off_ql0);
          _u2a _wl1 = *(const _u2a*)(_qlb + _off_ql0 + 16);
          _u2a _wh  = *(const _u2a*)(_qhb + _sb * 32 + _nh * 16 + _l4 * 4);"""
    else:
      q6_load = f"""
          const unsigned short* _rp = ((_p == 0) ? _rg : _ru) + (long long)_exp * {exp_u16} + (long long)_r0 * {row_u16} + _sb * 105;
          float _d = (float)__builtin_bit_cast(_Float16, _rp[104]) * 32.0f;
          _u2 _sc2 = *(const _u2*)(_rp + 96 + _nh * 4);
          _u2 _wl0 = *(const _u2*)(_rp + _nh * 32 + _l4 * 4);
          _u2 _wl1 = *(const _u2*)(_rp + _nh * 32 + 16 + _l4 * 4);
          _u2 _wh  = *(const _u2*)(_rp + 64 + _nh * 16 + _l4 * 4);"""
    if T_pad == 1:
      n_waves = 4
      row_blks = out_features // n_waves
      work_per_t = topk * row_blks
      n_wg = min(work_per_t, 512)
      max_iters = (work_per_t + n_wg - 1) // n_wg
      bid, tid = UOp.range(n_wg, 0, AxisType.GLOBAL), UOp.range(n_waves * 64, 1, AxisType.LOCAL)
      src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
        typedef unsigned int _u2 __attribute__((ext_vector_type(2), aligned(2)));
        typedef unsigned int _u2a __attribute__((ext_vector_type(2), aligned(8)));
        typedef float _f4 __attribute__((ext_vector_type(4)));
        const unsigned short* _rg = (const unsigned short*)(@0@); const unsigned short* _ru = (const unsigned short*)(@1@);
        const int* _sel = (const int*)(@2@); const float* _x = (const float*)(@3@); float* _out = (float*)(@4@);
        int _bid = (int)(@5@), _tid = (int)(@6@);
        __attribute__((shared)) unsigned int _xl[1024];
        for (int _k = _tid * 4; _k < 2048; _k += {n_waves * 64 * 4}) {{
          _f4 _xv = *(const _f4*)(_x + _k);
          _xl[_k >> 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.x, _xv.y));
          _xl[(_k >> 1) + 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.z, _xv.w)); }}
        __builtin_amdgcn_s_barrier();
        int _w = _tid >> 6, _l = _tid & 63;
        int _sb = _l >> 3, _l8 = _l & 7; int _nh = _l8 >> 2, _l4 = _l8 & 3;
        int _sh = (_l4 >> 1) * 8;
        int _xbase = _sb * 128 + _nh * 64 + _l4 * 4;
        int _off_ql0 = _sb * 64 + _nh * 32 + _l4 * 4;
        _h2 _sc = __builtin_bit_cast(_h2, 0x28002800u), _bi = __builtin_bit_cast(_h2, 0xd020d020u);
        for (int _it = 0; _it < {max_iters}; ++_it) {{
          int _wid = _bid + _it * {n_wg}; if (_wid >= {work_per_t}) break;
          int _es = _wid / {row_blks}, _rblk = _wid % {row_blks};
          int _row = _rblk * {n_waves} + _w;
          int _exp = __builtin_amdgcn_readfirstlane(_sel[_es]) - (int)(@7@);
          if (_exp < 0 || _exp >= {num_experts}) {{ if (_l == 0) _out[_es * {out_features} + _row] = 0.0f; continue; }}
          int _r0 = __builtin_amdgcn_readfirstlane(_row);
          int _r_blk = _r0 * {n_sb_d};
          float _g_res = 0.0f;
          _Pragma("unroll 1") for (int _p = 0; _p < 2; ++_p) {{
            __asm__ volatile("" ::: "memory");
            {q6_load}
            float _tot = 0.0f;
            _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
              float _sj = (float)(signed char)(((_j < 2 ? _sc2.x : _sc2.y) >> (_sh + ((_j & 1) * 16)))) * _d;
              unsigned int _qa = (((_j & 1 ? _wl1.x : _wl0.x) >> ((_j >> 1) * 4)) & 0x0f0f0f0fu) | (((_wh.x >> (_j * 2)) & 0x03030303u) << 4);
              unsigned int _qb = (((_j & 1 ? _wl1.y : _wl0.y) >> ((_j >> 1) * 4)) & 0x0f0f0f0fu) | (((_wh.y >> (_j * 2)) & 0x03030303u) << 4);
              int _xo = _xbase + _j * 16;
              _h2 _a = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo + 0]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _qa, 0x05010500u)), _sc, _bi), __builtin_bit_cast(_h2, 0u));
              _a = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo + 1]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _qa, 0x05030502u)), _sc, _bi), _a);
              _a = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo + 2]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _qb, 0x05010500u)), _sc, _bi), _a);
              _a = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo + 3]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _qb, 0x05030502u)), _sc, _bi), _a);
              _tot = __builtin_fmaf((float)_a[0] + (float)_a[1], _sj, _tot); }}
            _tot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _tot), 0x401f));
            _tot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _tot), 0x201f));
            _tot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _tot), 0x101f));
            _tot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _tot), 0x081f));
            _tot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _tot), 0x041f));
            _tot += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(128, __builtin_bit_cast(int, _tot)));
            if (_p == 0) _g_res = _tot;
            else if (_l == 0) _out[_es * {out_features} + _row] = (_g_res / (1.0f + __builtin_amdgcn_exp2f(-_g_res * 1.4426950408889634f))) * _tot; }} }} 0; }})"""
    else:
      n_waves = 4 if T_pad in (2, 3) else 8
      row_blks = out_features // n_waves
      n_wg = 512 if n_waves == 4 else 256
      M = T_pad * topk
      bid, tid = UOp.range(n_wg, 0, AxisType.GLOBAL), UOp.range(n_waves * 64, 1, AxisType.LOCAL)
      t_acc_decl = " ".join(f"float _t{t} = 0.0f;" for t in range(T_pad))
      t_res_decl = " ".join(f"float _g{t} = 0.0f;" for t in range(T_pad))
      t_fma = "\n            ".join(f"""if (_tmask & {1 << t}u) {{
              int _xo = {t * 1024} + _xbase + _j * 16;
              _h2 _a = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo + 0]), _w0, __builtin_bit_cast(_h2, 0u));
              _a = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo + 1]), _w1, _a);
              _a = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo + 2]), _w2, _a);
              _a = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo + 3]), _w3, _a);
              _t{t} = __builtin_fmaf((float)_a[0] + (float)_a[1], _sj, _t{t}); }}""" for t in range(T_pad))
      def _red1(v:str) -> str:
        return f"""{v} += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, {v}), 0x401f));
            {v} += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, {v}), 0x201f));
            {v} += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, {v}), 0x101f));
            {v} += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, {v}), 0x081f));
            {v} += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, {v}), 0x041f));
            {v} += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(128, __builtin_bit_cast(int, {v})));"""
      u64_m = (M > 32)
      mask_sfx = "ull" if u64_m else "u"
      t_red_store = "\n          ".join(f"""if (_tmask & {1 << t}u) {{ {_red1(f'_t{t}')}
            if (_p == 0) _g{t} = _t{t};
            else if (_l == 0) {{
              float _sv = (_g{t} / (1.0f + __builtin_amdgcn_exp2f(-_g{t} * 1.4426950408889634f))) * _t{t};
              unsigned int _sm = (unsigned int)((_umask >> {t * topk}) & {(1 << topk) - 1}{mask_sfx});
              while (_sm) {{ int _es = __builtin_ctz(_sm); _sm &= _sm - 1u; _out[({t * topk} + _es) * {out_features} + _row] = _sv; }} }} }}""" for t in range(T_pad))
      tmask_expr = " | ".join(f"(((_umask >> {t * topk}) & {(1 << topk) - 1}{mask_sfx}) ? {1 << t}u : 0u)" for t in range(T_pad))
      zmask_loop = ("unsigned long long _zm = _zmask; while (_zm) { int _sl = __builtin_ctzll(_zm); _zm &= _zm - 1ull; _out[_sl * " + str(out_features) + " + _r] = 0.0f; }"
                    if u64_m else
                    "unsigned int _zm = _zmask; while (_zm) { int _sl = __builtin_ctz(_zm); _zm &= _zm - 1u; _out[_sl * " + str(out_features) + " + _r] = 0.0f; }")
      umask_rd = ("unsigned long long _umask = (unsigned long long)(unsigned int)__builtin_amdgcn_readlane((int)_my_umask_lo, _u) | ((unsigned long long)(unsigned int)__builtin_amdgcn_readlane((int)_my_umask_hi, _u) << 32);"
                  if u64_m else
                  "unsigned int _umask = (unsigned int)__builtin_amdgcn_readlane((int)_my_umask, _u);")
      src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
        typedef unsigned int _u2 __attribute__((ext_vector_type(2), aligned(2)));
        typedef unsigned int _u2a __attribute__((ext_vector_type(2), aligned(8)));
        typedef float _f4 __attribute__((ext_vector_type(4)));
        const unsigned short* _rg = (const unsigned short*)(@0@); const unsigned short* _ru = (const unsigned short*)(@1@);
        const int* _sel = (const int*)(@2@); const float* _x = (const float*)(@3@); float* _out = (float*)(@4@);
        int _bid = (int)(@5@), _tid = (int)(@6@);
        __attribute__((shared)) unsigned int _xl[{T_pad * 1024}];
        for (int _t = 0; _t < {T_pad}; ++_t) {{
          const float* _xt = _x + _t * 2048; unsigned int* _xlt = _xl + _t * 1024;
          for (int _k = _tid * 4; _k < 2048; _k += {n_waves * 64 * 4}) {{
            _f4 _xv = *(const _f4*)(_xt + _k);
            _xlt[_k >> 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.x, _xv.y));
            _xlt[(_k >> 1) + 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.z, _xv.w)); }} }}
        __builtin_amdgcn_s_barrier();
        int _w = _tid >> 6, _l = _tid & 63;
        {_g9_wave_dedup_sel(M, num_experts)}
        if (_zmask && _l == 0) {{
          for (int _rb = _bid; _rb < {row_blks}; _rb += {n_wg}) {{
            int _r = _rb * {n_waves} + _w;
            {zmask_loop} }} }}
        int _sb = _l >> 3, _l8 = _l & 7; int _nh = _l8 >> 2, _l4 = _l8 & 3;
        int _sh = (_l4 >> 1) * 8;
        int _xbase = _sb * 128 + _nh * 64 + _l4 * 4;
        int _off_ql0 = _sb * 64 + _nh * 32 + _l4 * 4;
        _h2 _sc = __builtin_bit_cast(_h2, 0x28002800u), _bi = __builtin_bit_cast(_h2, 0xd020d020u);
        int _tot_work = _n_uniq * {row_blks};
        for (int _wid = _bid; _wid < _tot_work; _wid += {n_wg}) {{
          int _u = _wid / {row_blks}, _rblk = _wid % {row_blks};
          int _row = _rblk * {n_waves} + _w;
          int _r0 = __builtin_amdgcn_readfirstlane(_row);
          int _r_blk = _r0 * {n_sb_d};
          int _exp = __builtin_amdgcn_readlane(_my_uexp, _u);
          {umask_rd}
          unsigned int _tmask = {tmask_expr};
          {t_res_decl}
          _Pragma("unroll 1") for (int _p = 0; _p < 2; ++_p) {{
            {q6_load}
            {t_acc_decl}
            _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
              float _sj = (float)(signed char)(((_j < 2 ? _sc2.x : _sc2.y) >> (_sh + ((_j & 1) * 16)))) * _d;
              unsigned int _qa = (((_j & 1 ? _wl1.x : _wl0.x) >> ((_j >> 1) * 4)) & 0x0f0f0f0fu) | (((_wh.x >> (_j * 2)) & 0x03030303u) << 4);
              unsigned int _qb = (((_j & 1 ? _wl1.y : _wl0.y) >> ((_j >> 1) * 4)) & 0x0f0f0f0fu) | (((_wh.y >> (_j * 2)) & 0x03030303u) << 4);
              _h2 _w0 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _qa, 0x05010500u)), _sc, _bi);
              _h2 _w1 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _qa, 0x05030502u)), _sc, _bi);
              _h2 _w2 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _qb, 0x05010500u)), _sc, _bi);
              _h2 _w3 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _qb, 0x05030502u)), _sc, _bi);
              {t_fma} }}
            {t_red_store} }} }} 0; }})"""
    tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
    return tok_r[0].store(_g9_nat(src, raw_g[0], raw_u[0], sel[0, 0, 0], x[0, 0, 0], out[0, 0, 0, 0], bid, tid, dev_off)).end(tid, bid).sink(
      arg=_nat_ki(kname, (0,)))

  # Fallback (Q8_0 or topk*T_pad > 32): per-token WG assignment
  n_waves = 4
  row_blks = out_features // n_waves
  work_per_t = topk * row_blks
  wgs_per_t = min(work_per_t, 256)
  n_wg_e = T_pad * wgs_per_t
  max_iters = (work_per_t + wgs_per_t - 1) // wgs_per_t
  bid, tid = UOp.range(n_wg_e, 0, AxisType.GLOBAL), UOp.range(n_waves * 64, 1, AxisType.LOCAL)
  t_decl = "int _t = 0, _bt = _bid;" if T_pad == 1 else f"int _t = _bid % {T_pad}, _bt = _bid / {T_pad};"
  sc_bi = "_h2 _sc = __builtin_bit_cast(_h2, 0x20002000u), _bi = __builtin_bit_cast(_h2, 0xc880c880u);"
  pre = "int _h = _l & 1;"
  lds_load = f"""__attribute__((shared)) unsigned int _xl[1024];
  const float* _xt = _x + _t * 2048;
  for (int _k = _tid * 4; _k < 2048; _k += {n_waves * 64 * 4}) {{
    _f4 _xv = *(const _f4*)(_xt + _k);
    int _idx = (((_k >> 3) & 1) * 512) + ((_k >> 4) << 2) + ((_k >> 1) & 2);
    _xl[_idx] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.x, _xv.y));
    _xl[_idx + 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.z, _xv.w)); }}"""
  pass_body = f"""
      const unsigned short* _rb = ((_p == 0) ? _rg : _ru) + _roff;
      float _tot = 0.0f;
      _Pragma("unroll 1") for (int _s = 0; _s < 2; ++_s) {{
        int _ch = _l + _s * 64; int _blk = _ch >> 1; int _xo4 = _ch * 4;
        const unsigned short* _rp = _rb + _blk * 17;
        float _d = (float)__builtin_bit_cast(_Float16, _rp[0]) * 128.0f;
        _u4 _wv = *(const _u4*)(_rp + 1 + _h * 8); _h2 _ha = __builtin_bit_cast(_h2, 0u);
        unsigned int _w0u = _wv.x ^ 0x80808080u, _w1u = _wv.y ^ 0x80808080u, _w2u = _wv.z ^ 0x80808080u, _w3u = _wv.w ^ 0x80808080u;
        _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo4 + 0]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0u, 0x05010500u)), _sc, _bi), _ha);
        _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo4 + 1]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w0u, 0x05030502u)), _sc, _bi), _ha);
        _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo4 + 2]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1u, 0x05010500u)), _sc, _bi), _ha);
        _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xo4 + 3]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w1u, 0x05030502u)), _sc, _bi), _ha);
        _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[512 + _xo4 + 0]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w2u, 0x05010500u)), _sc, _bi), _ha);
        _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[512 + _xo4 + 1]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w2u, 0x05030502u)), _sc, _bi), _ha);
        _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[512 + _xo4 + 2]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w3u, 0x05010500u)), _sc, _bi), _ha);
        _ha = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[512 + _xo4 + 3]), __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _w3u, 0x05030502u)), _sc, _bi), _ha);
        _tot = __builtin_fmaf((float)_ha[0] + (float)_ha[1], _d, _tot); }}"""
  src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
    typedef unsigned int _u4 __attribute__((ext_vector_type(4), aligned(2)));
    typedef float _f4 __attribute__((ext_vector_type(4)));
    const unsigned short* _rg = (const unsigned short*)(@0@); const unsigned short* _ru = (const unsigned short*)(@1@);
    const int* _sel = (const int*)(@2@); const float* _x = (const float*)(@3@); float* _out = (float*)(@4@);
    int _bid = (int)(@5@), _tid = (int)(@6@);
    {t_decl}
    {lds_load}
    __builtin_amdgcn_s_barrier();
    int _w = _tid >> 6, _l = _tid & 63; {pre} {sc_bi}
    for (int _it = 0; _it < {max_iters}; ++_it) {{
      int _wid = _bt + _it * {wgs_per_t}; if (_wid >= {work_per_t}) break;
      int _es = _wid / {row_blks}, _rblk = _wid % {row_blks};
      int _tes = _t * {topk} + _es;
      int _row = _rblk * {n_waves} + _w; int _exp = __builtin_amdgcn_readfirstlane(_sel[_tes]) - (int)(@7@);
      if (_exp < 0 || _exp >= {num_experts}) {{ if (_l == 0) _out[_tes * {out_features} + _row] = 0.0f; continue; }}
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
  return tok_r[0].store(_g9_nat(src, raw_g[0], raw_u[0], sel[0, 0, 0], x[0, 0, 0], out[0, 0, 0, 0], bid, tid, dev_off)).end(tid, bid).sink(
    arg=_nat_ki(kname, (0,)))

@functools.cache
def gfx900_moe_down_fused(num_experts:int, topk:int, out_features:int, in_features:int, raw_bytes:int, qt:int=14, T_pad:int=1, *, ndev:int=1, soa:bool=False) -> UOp:
  # Fused Q6_K / Q8_0 MoE down + probs weighted sum -> (1, T_pad, 1, out_features):
  # Per-token WG assignment -> ALWAYS 8 KiB LDS (8 WGs/CU, 4x higher occupancy at T=3!) + EP local-only x_mid staging!
  from slopkernels.src.amd_gguf import Q6_K, Q8_0
  assert qt in (Q6_K, Q8_0) and in_features == 512 and out_features % 8 == 0 and 1 <= T_pad <= 6
  out = _p(0, (1, T_pad, 1, out_features), dtypes.float32)
  raw = _p(1, (raw_bytes,), dtypes.uint8)
  sel, probs = _p(2, (1, T_pad, topk), dtypes.int32), _p(3, (1, T_pad, topk), dtypes.float32)
  x = _p(4, (1, T_pad, topk, in_features), dtypes.float32)
  if qt == Q6_K and soa and ndev == 1 and T_pad in (2, 4) and topk == 8 and out_features % 16 == 0:
    # Bit-exact Pair-Dedup SoA Q6_K MoE Down (2 tokens/WG, 8 waves/WG, 16 KiB LDS, 37 VGPR, 0 B spill):
    # Deduplicates shared experts across token pairs via wave64 ballot (ZERO LDS/scratch dedup table!).
    n_waves = 8
    n_sb_df = in_features // 256
    n_be_df = out_features * n_sb_df
    exp_u16 = out_features * n_sb_df * 105
    wg_rows = n_waves * 2  # 32 lanes/row -> 2 rows/wave -> 16 rows/WG
    row_blks = out_features // wg_rows
    n_groups = T_pad // 2
    n_wg = n_groups * row_blks
    bid, tid = UOp.range(n_wg, 0, AxisType.GLOBAL), UOp.range(n_waves * 64, 1, AxisType.LOCAL)
    t_off_c = "int _tg = 0, _bt = _bid, _t0 = 0;" if n_groups == 1 else "int _tg = _bid & 1, _bt = _bid >> 1, _t0 = _tg * 2;"
    j_blocks = []
    for _j in range(4):
      _ql = "_wl1" if (_j & 1) else "_wl0"
      _sh_ql, _sh_qh = (_j >> 1) * 4, _j * 2
      _sc_src = "_sc2.x" if _j < 2 else "_sc2.y"
      _sc_sh = "_sh" if (_j & 1) == 0 else "(_sh + 16)"
      j_blocks.append(f"""{{
        float _sc_j = (float)(signed char)({_sc_src} >> {_sc_sh});
        unsigned int _q = (({_ql} >> {_sh_ql}) & 0x0f0f0f0fu) | (((_wh >> {_sh_qh}) & 0x03030303u) << 4);
        _h2 _w0 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _q, 0x05010500u)), _sc, _bi);
        _h2 _w1 = __builtin_elementwise_fma(__builtin_bit_cast(_h2, __builtin_amdgcn_perm(0x64006400u, _q, 0x05030502u)), _sc, _bi);
        if (_m_t0 >= 0) {{
          int _xb = _m_t0 * {in_features // 2} + _xoff_e + {_j * 16};
          _h2 _h = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb]), _w0, __builtin_bit_cast(_h2, 0u));
          _h = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 1]), _w1, _h);
          _a0 = __builtin_fmaf((float)_h[0] + (float)_h[1], _sc_j * _pw0, _a0); }}
        if (_m_t1 >= 0) {{
          int _xb = _m_t1 * {in_features // 2} + _xoff_e + {_j * 16};
          _h2 _h = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb]), _w0, __builtin_bit_cast(_h2, 0u));
          _h = __builtin_elementwise_fma(__builtin_bit_cast(_h2, _xl[_xb + 1]), _w1, _h);
          _a1 = __builtin_fmaf((float)_h[0] + (float)_h[1], _sc_j * _pw1, _a1); }} }}""")
    red_c = "\n    ".join(
      f"_a0 += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a0), {_sw})); "
      f"_a1 += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _a1), {_sw}));"
      for _sw in ("0x401f", "0x201f", "0x101f", "0x081f", "0x041f"))
    src_pd = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
      typedef unsigned int _u2 __attribute__((ext_vector_type(2), aligned(2)));
      typedef float _f4 __attribute__((ext_vector_type(4)));
      const unsigned short* _raw = (const unsigned short*)(@0@);
      const int* _sel = (const int*)(@1@); const float* _probs = (const float*)(@2@);
      const float* _x = (const float*)(@3@); float* _out = (float*)(@4@);
      int _bid = (int)(@5@), _tid = (int)(@6@);
      {t_off_c}
      __attribute__((shared)) unsigned int _xl[{2 * topk * (in_features // 2)}];
      const float* _xt = _x + (long long)_t0 * {topk * in_features};
      for (int _k = _tid * 4; _k < {2 * topk * in_features}; _k += {n_waves * 64 * 4}) {{
        _f4 _xv = *(const _f4*)(_xt + _k);
        _xl[_k >> 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.x, _xv.y));
        _xl[(_k >> 1) + 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.z, _xv.w)); }}
      __builtin_amdgcn_s_barrier();
      int _l = _tid & 63;
      int _my_e = (_l < {2 * topk}) ? _sel[_t0 * {topk} + _l] : -1;
      int _my_valid = (_my_e >= 0 && _my_e < {num_experts});
      unsigned int _rem = (unsigned int)__builtin_amdgcn_ballot_w64(_my_valid);
      int _hw = _tid >> 5, _sub = _tid & 31;
      int _sb = _sub >> 4, _l16 = _sub & 15, _nh = _l16 >> 3, _l4 = _l16 & 7, _sh = (_l4 >> 2) * 8;
      int _xoff_e = _sb * 128 + _nh * 64 + _l4 * 2;
      _h2 _sc = __builtin_bit_cast(_h2, 0x28002800u), _bi = __builtin_bit_cast(_h2, 0xd020d020u);
      int _row = _bt * {wg_rows} + _hw;
      int _blk = _row * {n_sb_df} + _sb;
      float _a0 = 0.0f, _a1 = 0.0f;
      while (_rem) {{
        int _first = __builtin_ctz(_rem);
        int _exp = __builtin_amdgcn_readlane(_my_e, _first);
        unsigned int _msk = (unsigned int)__builtin_amdgcn_ballot_w64(_my_valid && _my_e == _exp);
        _rem &= ~_msk;
        const unsigned short* _eb = _raw + (long long)_exp * {exp_u16};
        float _d = (float)__builtin_bit_cast(_Float16, _eb[{n_be_df * 104} + _blk]) * 32.0f;
        _u2 _sc2 = *(const _u2*)(_eb + {n_be_df * 96} + _blk * 8 + _nh * 4);
        unsigned int _wl0 = *(const unsigned int*)(_eb + _blk * 64 + _nh * 32 + _l4 * 2);
        unsigned int _wl1 = *(const unsigned int*)(_eb + _blk * 64 + _nh * 32 + 16 + _l4 * 2);
        unsigned int _wh  = *(const unsigned int*)(_eb + {n_be_df * 64} + _blk * 32 + _nh * 16 + _l4 * 2);
        unsigned int _b0 = _msk & 0xffu, _b1 = (_msk >> 8) & 0xffu;
        int _m_t0 = _b0 ? __builtin_ctz(_b0) : -1, _m_t1 = _b1 ? (8 + __builtin_ctz(_b1)) : -1;
        float _pw0 = (_m_t0 >= 0) ? (_probs[_t0 * {topk} + _m_t0] * _d) : 0.0f;
        float _pw1 = (_m_t1 >= 0) ? (_probs[_t0 * {topk} + _m_t1] * _d) : 0.0f;
        {"".join(j_blocks)} }}
      {red_c}
      if (_sub == 0) {{ _out[_t0 * {out_features} + _row] = _a0; _out[(_t0 + 1) * {out_features} + _row] = _a1; }}
      0; }})"""
    tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
    return tok_r[0].store(_g9_nat(src_pd, raw[0], sel[0, 0, 0], probs[0, 0, 0], x[0, 0, 0, 0], out[0, 0, 0, 0], bid, tid)).end(tid, bid).sink(
      arg=_nat_ki(f"gfx900_moe_down_fused_q{qt}_t{T_pad}_soa", (0,)))
  n_waves = 4
  row_u16 = (in_features // 256) * 105 if qt == Q6_K else (in_features // 32) * 17
  exp_u16 = out_features * row_u16
  wg_rows = n_waves * 2  # 32 lanes/row -> 2 rows/wave64 -> 8 rows/WG
  row_blks = out_features // wg_rows
  wgs_per_t = min(row_blks, 256)
  n_wg = T_pad * wgs_per_t
  max_iters = (row_blks + wgs_per_t - 1) // wgs_per_t
  bid, tid = UOp.range(n_wg, 0, AxisType.GLOBAL), UOp.range(n_waves * 64, 1, AxisType.LOCAL)
  t_decl = "int _t = 0, _bt = _bid;" if T_pad == 1 else f"int _t = _bid % {T_pad}, _bt = _bid / {T_pad};"
  if ndev > 1 and topk == 8:
    # 256 threads = 8 half-waves of 32 threads (1 half-wave/expert): skip loading non-local experts' x_mid (3x less traffic on EP=3)!
    lds_load = f"""__attribute__((shared)) unsigned int _xl[{topk * (in_features // 2)}];
    int _e_ld = _tid >> 5, _l32 = _tid & 31;
    int _exp_ld = _sel[_t * {topk} + _e_ld] - (int)(@7@);
    if (_exp_ld >= 0 && _exp_ld < {num_experts}) {{
      const float* _xe = _x + ((long long)_t * {topk} + _e_ld) * {in_features};
      unsigned int* _xle = _xl + _e_ld * {in_features // 2};
      _Pragma("unroll") for (int _s = 0; _s < 4; ++_s) {{
        int _k = (_s * 32 + _l32) * 4;
        _f4 _xv = *(const _f4*)(_xe + _k);
        _xle[_k >> 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.x, _xv.y));
        _xle[(_k >> 1) + 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.z, _xv.w)); }} }}"""
  else:
    lds_load = f"""__attribute__((shared)) unsigned int _xl[{topk * (in_features // 2)}];
    const float* _xt = _x + (long long)_t * {topk * in_features};
    for (int _k = _tid * 4; _k < {topk * in_features}; _k += {n_waves * 64 * 4}) {{
      _f4 _xv = *(const _f4*)(_xt + _k);
      _xl[_k >> 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.x, _xv.y));
      _xl[(_k >> 1) + 1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_xv.z, _xv.w)); }}"""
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
        float _ss[4] = {{ (float)(signed char)(_sc2.x >> _sh) * _d, (float)(signed char)(_sc2.x >> (_sh + 16)) * _d,
                          (float)(signed char)(_sc2.y >> _sh) * _d, (float)(signed char)(_sc2.y >> (_sh + 16)) * _d }};
        unsigned int _qa[4] = {{ (_wl0 & 0x0f0f0f0fu) | ((_wh & 0x03030303u) << 4), (_wl1 & 0x0f0f0f0fu) | (((_wh >> 2) & 0x03030303u) << 4),
                                 ((_wl0 >> 4) & 0x0f0f0f0fu) | (((_wh >> 4) & 0x03030303u) << 4), ((_wl1 >> 4) & 0x0f0f0f0fu) | (((_wh >> 6) & 0x03030303u) << 4) }};
        int _xb = _e * {in_features // 2} + _xoff_e;
        _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
          unsigned int _q = _qa[_j];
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
        int _xb = _e * {in_features // 2} + _xoff_e;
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
    {t_decl}
    {lds_load}
    __builtin_amdgcn_s_barrier();
    int _hw = _tid >> 5, _sub = _tid & 31; {pre} {sc_bi}
    for (int _it = 0; _it < {max_iters}; ++_it) {{
      int _rblk = _bt + _it * {wgs_per_t}; if (_rblk >= {row_blks}) break;
      int _row = _rblk * {wg_rows} + _hw;
      long long _row_off = (long long)_row * {row_u16};
      float _acc = 0.0f;
      _Pragma("unroll 1") for (int _e = 0; _e < {topk}; ++_e) {{
        int _tes = _t * {topk} + _e;
        int _exp = __builtin_amdgcn_readfirstlane(_sel[_tes]) - (int)(@7@);
        if (_exp < 0 || _exp >= {num_experts}) continue;
        float _pw = _pr[_tes];
        {exp_body} }}
      _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x401f));
      _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x201f));
      _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x101f));
      _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x081f));
      _acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _acc), 0x041f));
      if (_sub == 0) _out[_t * {out_features} + _row] = _acc; }} 0; }})"""
  dev_off = (UOp.range(ndev, 10, AxisType.DEVICE) * num_experts).cast(dtypes.int32) if ndev > 1 else UOp.const(0, dtypes.int32)
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  kname = ("gfx900_moe_down_fused" if (qt == Q6_K and T_pad == 1) else f"gfx900_moe_down_fused_q{qt}_t{T_pad}") + ("_soa" if soa else "")
  return tok_r[0].store(_g9_nat(src, raw[0], sel[0, 0, 0], probs[0, 0, 0], x[0, 0, 0, 0], out[0, 0, 0, 0], bid, tid, dev_off)).end(tid, bid).sink(
    arg=_nat_ki(kname, (0,)))

@functools.cache
def logits_top_cands(padded_vocab:int, vocab_size:int, *, scale:float=1.0, softcap:float=0.0, chunks:int=128, per_chunk:int=4,
                     ndev:int=1, dev_stride:int=0, T_pad:int=1) -> UOp:
  # Single-pass GPU top-K candidate extractor for fast CPU top_k/top_p/min_p sampling (supports T_pad >= 1):
  # When ndev > 1, padded_vocab is the per-shard vocab size and each device adds dev_id * (dev_stride or padded_vocab) to global token indices.
  out = _p(0, (2, chunks * per_chunk) if T_pad == 1 else (T_pad, 2, chunks * per_chunk), dtypes.uint32)
  lg = _p(1, (T_pad, padded_vocab), dtypes.float32)
  bid = UOp.range(chunks, 0, AxisType.GLOBAL)
  tok = UOp.range(T_pad, 2, AxisType.GLOBAL) if T_pad > 1 else UOp.const(0, dtypes.int32)
  tid = UOp.range(256, 1, AxisType.LOCAL)
  local_lim = padded_vocab if ndev > 1 else min(padded_vocab, vocab_size)
  max_steps = (local_lim + chunks * 256 - 1) // (chunks * 256)
  stride = dev_stride or padded_vocab
  dev_off = (UOp.range(ndev, 10, AxisType.DEVICE) * stride).cast(dtypes.int32) if ndev > 1 else UOp.const(0, dtypes.int32)
  scale_code = f"v *= {scale!r}f;" if scale != 1.0 else ""
  cap_code = f"v = tanhf(v / {softcap!r}f) * {softcap!r}f;" if softcap > 0.0 else ""
  code = (
    "({{ const float* _lg = (const float*)({0}) + (long long)(int)({5}) * " + str(padded_vocab) + "; "
    "unsigned int* _out = (unsigned int*)({1}) + (long long)(int)({5}) * " + str(2 * chunks * per_chunk) + "; "
    "int _b = (int)({2}), _t = (int)({3}), _doff = (int)({4}); "
    "__attribute__((shared)) float _sv[256]; __attribute__((shared)) int _si[256]; "
    + f"float _vs[{max_steps}]; int _is[{max_steps}]; "
    + f"for (int _step = 0; _step < {max_steps}; ++_step) {{{{ "
    + f"int _bc = (_b + _step * 17) % {chunks}; int _lidx = (_step * {chunks} + _bc) * 256 + _t; int _idx = _lidx + _doff; "
    + f"if (_lidx < {local_lim} && _idx < {vocab_size}) {{{{ float v = _lg[_lidx]; {scale_code} {cap_code} _vs[_step] = v; _is[_step] = _idx; }}}} "
    + "else {{ _vs[_step] = -3.402823466e+38f; _is[_step] = 0; }} }} "
    + f"for (int _r = 0; _r < {per_chunk}; ++_r) {{{{ "
    + "float _bv = -3.402823466e+38f; int _bi = 0; int _bs = 0; "
    + f"for (int _step = 0; _step < {max_steps}; ++_step) {{{{ if (_vs[_step] > _bv) {{{{ _bv = _vs[_step]; _bi = _is[_step]; _bs = _step; }}}} }}}} "
    + "_sv[_t] = _bv; _si[_t] = _bi; __builtin_amdgcn_s_barrier(); "
    + "for (int _off = 128; _off > 0; _off >>= 1) {{ if (_t < _off) {{ float _ov = _sv[_t + _off]; int _oi = _si[_t + _off]; "
    + "if (_ov > _sv[_t] || (_ov == _sv[_t] && _oi < _si[_t])) {{ _sv[_t] = _ov; _si[_t] = _oi; }} }} __builtin_amdgcn_s_barrier(); }} "
    + f"if (_t == 0) {{{{ int _pos = _b * {per_chunk} + _r; _out[_pos] = __builtin_bit_cast(unsigned int, _sv[0]); _out[{chunks * per_chunk} + _pos] = (unsigned int)_si[0]; }}}} "
    + "if (_bi == _si[0]) {{ _vs[_bs] = -3.402823466e+38f; }} __builtin_amdgcn_s_barrier(); }} 0; }})"
  )
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  out_idx = out[0, 0] if T_pad == 1 else out[0, 0, 0]
  call = UOp.native(code, shape=(), dtype=dtypes.int32, fmt=True).call(lg[0, 0], out_idx, bid, tid, dev_off, tok, inline=False)
  end_axes = (tid, bid, tok) if T_pad > 1 else (tid, bid)
  kname = "logits_top_cands" if T_pad == 1 else f"logits_top_cands_t{T_pad}"
  return tok_r[0].store(call).end(*end_axes).sink(arg=_nat_ki(kname, (0,)))

def _nat_ki(name:str, outs:tuple[int, ...]) -> KernelInfo:
  return KernelInfo(name=name, opts_to_apply=(), outs=outs)

def _g9_interleaved_reduce(T_pad:int, lanes:int, arr:str) -> str:
  # Stage-interleaved Wave64/32/16 ds_swizzle (+ ds_bpermute for 64) across T_pad tokens:
  # cuts serialized s_waitcnt lgkmcnt(0) stalls by T_pad x (6 waits instead of 18 for T_pad=3)!
  masks = (0x401f, 0x201f, 0x101f, 0x081f, 0x041f) if lanes >= 32 else (0x201f, 0x101f, 0x081f, 0x041f)
  lines: list[str] = []
  for m in masks:
    tmp_decls = " ".join(
      f"float _sw{t} = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, {arr}[{t}]), 0x{m:04x}));"
      for t in range(T_pad))
    adds = " ".join(f"{arr}[{t}] += _sw{t};" for t in range(T_pad))
    lines.append(f"{{ {tmp_decls} {adds} }}")
  if lanes == 64:
    bp_decls = " ".join(f"int _hi{t} = __builtin_amdgcn_ds_bpermute(128, __builtin_bit_cast(int, {arr}[{t}]));" for t in range(T_pad))
    bp_adds = " ".join(f"{arr}[{t}] += __builtin_bit_cast(float, _hi{t});" for t in range(T_pad))
    lines.append(f"{{ {bp_decls} {bp_adds} }}")
  return "\n          ".join(lines)

@functools.cache
def gfx900_gemm_dense(M_pad:int, N:int, K:int, w_dt:DType, x_dt:DType, out_dt:DType, *, native_dt:bool=False) -> UOp:
  # Vega 10 Wave64 v_pk_fma_f16 tiled F32/BF16/F16 dense prefill GEMM: BM=64, BN=64, BK=32, 256 threads (16x16), rm=4, rn=4.
  assert M_pad >= 1 and N % 64 == 0 and K % 32 == 0 and w_dt in (dtypes.float32, dtypes.bfloat16, dtypes.half)
  out = _p(0, (1, M_pad, N), out_dt)
  w = _p(1, (N, K), w_dt if native_dt else (dtypes.uint16 if w_dt in (dtypes.bfloat16, dtypes.half) else dtypes.float32))
  x = _p(2, (1, M_pad, K), x_dt if native_dt else (dtypes.uint16 if x_dt in (dtypes.bfloat16, dtypes.half) else dtypes.float32))
  vt_v = _v(3, "valid_tokens")
  n_mb64, n_nb64, n_kb = (M_pad + 63) // 64, N // 64, K // 32
  if n_mb64 * n_nb64 <= 32 and n_kb >= 4:
    # Wave-lockstep in-WG Split-K (BM=32, BN=32, BK=32, 4 or 8 waves/WG, 0 s_barrier in K-loop, v_mad_mix_f32):
    # Fills all 64 CUs on small dense GEMMs (e.g. MoE router 256x256x2048: 16 -> 64 WGs, 257 us -> 81 us, 3.2x faster!).
    n_waves = 8 if n_kb >= 8 else 4
    n_mb, n_nb = (M_pad + 31) // 32, N // 32
    bid, tid = UOp.range(n_mb * n_nb, 0, AxisType.GLOBAL), UOp.range(n_waves * 64, 1, AxisType.LOCAL)
    def _ld16(ptr_e:str, dt:DType, dst:str) -> str:
      if dt == dtypes.float32:
        return f"""{{ const float* _p = {ptr_e};
          _f4 _v0 = *(const _f4*)(_p + 0); _f4 _v1 = *(const _f4*)(_p + 4);
          _f4 _v2 = *(const _f4*)(_p + 8); _f4 _v3 = *(const _f4*)(_p + 12);
          {dst}[_wv][_p0+0][_lr] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_v0.x, _v0.y));
          {dst}[_wv][_p0+1][_lr] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_v0.z, _v0.w));
          {dst}[_wv][_p0+2][_lr] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_v1.x, _v1.y));
          {dst}[_wv][_p0+3][_lr] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_v1.z, _v1.w));
          {dst}[_wv][_p0+4][_lr] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_v2.x, _v2.y));
          {dst}[_wv][_p0+5][_lr] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_v2.z, _v2.w));
          {dst}[_wv][_p0+6][_lr] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_v3.x, _v3.y));
          {dst}[_wv][_p0+7][_lr] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_v3.z, _v3.w)); }}"""
      if dt == dtypes.bfloat16:
        return f"""{{ const unsigned int* _p = (const unsigned int*)({ptr_e});
          _u4 _v0 = *(const _u4a*)(_p + 0); _u4 _v1 = *(const _u4a*)(_p + 4);
          unsigned int _a[8] = {{ _v0.x, _v0.y, _v0.z, _v0.w, _v1.x, _v1.y, _v1.z, _v1.w }};
          _Pragma("unroll") for (int _j = 0; _j < 8; ++_j) {{
            float _f0 = __builtin_bit_cast(float, (_a[_j] & 0xffffu) << 16);
            float _f1 = __builtin_bit_cast(float, _a[_j] & 0xffff0000u);
            {dst}[_wv][_p0+_j][_lr] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_f0, _f1)); }} }}"""
      return f"""{{ const unsigned int* _p = (const unsigned int*)({ptr_e});
        _u4 _v0 = *(const _u4a*)(_p + 0); _u4 _v1 = *(const _u4a*)(_p + 4);
        {dst}[_wv][_p0+0][_lr] = _v0.x; {dst}[_wv][_p0+1][_lr] = _v0.y;
        {dst}[_wv][_p0+2][_lr] = _v0.z; {dst}[_wv][_p0+3][_lr] = _v0.w;
        {dst}[_wv][_p0+4][_lr] = _v1.x; {dst}[_wv][_p0+5][_lr] = _v1.y;
        {dst}[_wv][_p0+6][_lr] = _v1.z; {dst}[_wv][_p0+7][_lr] = _v1.w; }}"""
    w_t = "const float*" if w_dt == dtypes.float32 else "const unsigned short*"
    x_t = "const float*" if x_dt == dtypes.float32 else "const unsigned short*"
    o_t = "float*" if out_dt == dtypes.float32 else "unsigned short*"
    w_ld = _ld16(f"_w + (long long)(_nb * 32 + _lr) * {K} + _koff", w_dt, "_sm.t.wl")
    x_ld = _ld16(f"_x + (long long)(_mb * 32 + _lr) * {K} + _koff", x_dt, "_sm.t.xl")
    if out_dt == dtypes.float32:
      st4 = f"*(_f4*)(_out + (long long)_gm * {N} + _nb * 32 + _n0) = (_f4){{_s0, _s1, _s2, _s3}};"
    elif out_dt == dtypes.bfloat16:
      st4 = f"""unsigned short* _op = _out + (long long)_gm * {N} + _nb * 32 + _n0;
            float _sv[4] = {{_s0, _s1, _s2, _s3}};
            _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
              unsigned int _u = __builtin_bit_cast(unsigned int, _sv[_j]);
              _op[_j] = (unsigned short)((_u + 0x7fffu + ((_u >> 16) & 1u)) >> 16); }}"""
    else:
      st4 = f"""unsigned int* _op = (unsigned int*)(_out + (long long)_gm * {N} + _nb * 32 + _n0);
            _op[0] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_s0, _s1));
            _op[1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_s2, _s3));"""
    src_sk = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
      typedef unsigned int _u4 __attribute__((ext_vector_type(4)));
      typedef unsigned int _u4a __attribute__((ext_vector_type(4), aligned(16)));
      typedef float _f4 __attribute__((ext_vector_type(4)));
      {w_t} __restrict__ _w = ({w_t})(@0@); {x_t} __restrict__ _x = ({x_t})(@1@); {o_t} __restrict__ _out = ({o_t})(@2@);
      int _bid = (int)(@3@), _tid = (int)(@4@), _vtok = (int)(@5@);
      if (_vtok > {M_pad}) _vtok = {M_pad};
      int _nb = _bid % {n_nb}, _mb = _bid / {n_nb};
      if (_mb * 32 < _vtok) {{
        int _wv = _tid >> 6, _l = _tid & 63;
        int _lr = _l >> 1, _lh = _l & 1, _p0 = _lh << 3;
        int _m0 = (_l >> 3) * 4, _n0 = (_l & 7) * 4;
        __attribute__((shared)) union {{
          struct {{ unsigned int xl[{n_waves}][16][36]; unsigned int wl[{n_waves}][16][36]; }} t;
          float red[{n_waves} * 1024];
        }} _sm;
        float _acc[16]; _h2 _ha[16];
        _Pragma("unroll") for (int _i = 0; _i < 16; ++_i) {{ _acc[_i] = 0.0f; _ha[_i] = __builtin_bit_cast(_h2, 0u); }}
        int _x_ok = (_mb * 32 + _lr) < _vtok;
        int _k_cnt = 0;
        _Pragma("unroll 1") for (int _kb = _wv; _kb < {n_kb}; _kb += {n_waves}) {{
          int _koff = _kb * 32 + _lh * 16;
          if (_x_ok) {{ {x_ld} }} else {{ _Pragma("unroll") for (int _j = 0; _j < 8; ++_j) _sm.t.xl[_wv][_p0+_j][_lr] = 0u; }}
          {w_ld}
          asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
          _Pragma("unroll") for (int _kk = 0; _kk < 16; ++_kk) {{
            _h2 _a0 = __builtin_bit_cast(_h2, _sm.t.xl[_wv][_kk][_m0+0]), _a1 = __builtin_bit_cast(_h2, _sm.t.xl[_wv][_kk][_m0+1]);
            _h2 _a2 = __builtin_bit_cast(_h2, _sm.t.xl[_wv][_kk][_m0+2]), _a3 = __builtin_bit_cast(_h2, _sm.t.xl[_wv][_kk][_m0+3]);
            _h2 _b0 = __builtin_bit_cast(_h2, _sm.t.wl[_wv][_kk][_n0+0]), _b1 = __builtin_bit_cast(_h2, _sm.t.wl[_wv][_kk][_n0+1]);
            _h2 _b2 = __builtin_bit_cast(_h2, _sm.t.wl[_wv][_kk][_n0+2]), _b3 = __builtin_bit_cast(_h2, _sm.t.wl[_wv][_kk][_n0+3]);
            _ha[0]  = __builtin_elementwise_fma(_a0, _b0, _ha[0]);  _ha[1]  = __builtin_elementwise_fma(_a0, _b1, _ha[1]);
            _ha[2]  = __builtin_elementwise_fma(_a0, _b2, _ha[2]);  _ha[3]  = __builtin_elementwise_fma(_a0, _b3, _ha[3]);
            _ha[4]  = __builtin_elementwise_fma(_a1, _b0, _ha[4]);  _ha[5]  = __builtin_elementwise_fma(_a1, _b1, _ha[5]);
            _ha[6]  = __builtin_elementwise_fma(_a1, _b2, _ha[6]);  _ha[7]  = __builtin_elementwise_fma(_a1, _b3, _ha[7]);
            _ha[8]  = __builtin_elementwise_fma(_a2, _b0, _ha[8]);  _ha[9]  = __builtin_elementwise_fma(_a2, _b1, _ha[9]);
            _ha[10] = __builtin_elementwise_fma(_a2, _b2, _ha[10]); _ha[11] = __builtin_elementwise_fma(_a2, _b3, _ha[11]);
            _ha[12] = __builtin_elementwise_fma(_a3, _b0, _ha[12]); _ha[13] = __builtin_elementwise_fma(_a3, _b1, _ha[13]);
            _ha[14] = __builtin_elementwise_fma(_a3, _b2, _ha[14]); _ha[15] = __builtin_elementwise_fma(_a3, _b3, _ha[15]); }}
          if ((++_k_cnt & 1) == 0) {{
            _Pragma("unroll") for (int _i = 0; _i < 16; ++_i) {{
              unsigned int _hu = __builtin_bit_cast(unsigned int, _ha[_i]);
              asm("v_mad_mix_f32 %0, %1, 1.0, %0 op_sel_hi:[1,0,0]" : "+v"(_acc[_i]) : "v"(_hu));
              asm("v_mad_mix_f32 %0, %1, 1.0, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(_acc[_i]) : "v"(_hu));
              _ha[_i] = __builtin_bit_cast(_h2, 0u); }} }}
          asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory"); }}
        _Pragma("unroll") for (int _i = 0; _i < 16; ++_i) {{
          unsigned int _hu = __builtin_bit_cast(unsigned int, _ha[_i]);
          asm("v_mad_mix_f32 %0, %1, 1.0, %0 op_sel_hi:[1,0,0]" : "+v"(_acc[_i]) : "v"(_hu));
          asm("v_mad_mix_f32 %0, %1, 1.0, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(_acc[_i]) : "v"(_hu)); }}
        __builtin_amdgcn_s_barrier();
        _Pragma("unroll") for (int _i = 0; _i < 16; ++_i) _sm.red[(_wv * 64 + _l) * 16 + _i] = _acc[_i];
        __builtin_amdgcn_s_barrier();
        if (_wv == 0) {{
          _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) {{
            int _gm = _mb * 32 + _m0 + _r;
            if (_gm < _vtok) {{
              float _s0 = _acc[_r*4+0], _s1 = _acc[_r*4+1], _s2 = _acc[_r*4+2], _s3 = _acc[_r*4+3];
              _Pragma("unroll") for (int _ww = 1; _ww < {n_waves}; ++_ww) {{
                int _idx = (_ww * 64 + _l) * 16 + _r * 4;
                _s0 += _sm.red[_idx+0]; _s1 += _sm.red[_idx+1]; _s2 += _sm.red[_idx+2]; _s3 += _sm.red[_idx+3]; }}
              {st4} }} }} }} }}
      0; }})"""
    tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
    dt_tags = tuple(UOp.const(0.0, dt) for dt in (dtypes.half, dtypes.bfloat16) if dt in (w.dtype, x.dtype, out.dtype))
    return tok_r[0].store(_g9_nat(src_sk, w[0, 0], x[0, 0, 0], out[0, 0, 0], bid, tid, vt_v, *dt_tags)).end(tid, bid).sink(
      arg=_nat_ki(f"gfx900_gemm_dense_{w_dt.name}", (0,)))
  n_mb, n_nb = n_mb64, n_nb64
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
    if (_vtok > {M_pad}) _vtok = {M_pad};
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
    arg=_nat_ki(f"gfx900_gemm_dense_{w_dt.name}", (0,)))

@functools.cache
def gfx900_lora_a_prefill(M_pad:int, R:int, K:int, x_dt:DType, out_dt:DType=dtypes.half, *, native_dt:bool=True) -> UOp:
  # Vega 10 Wave64 v_pk_fma_f16 Prefill LoRA Stage 1: H[m, r] = (sum_k x[m, k] * A[r, k]) * s[r].
  # Tile: BM=16, BR=32, BK=64 (or 32 if K%64!=0), 128 threads (2 waves, 8x16), rm=2, rr=2 -> low VGPRs, ~6.2 KB LDS, 0 bank conflicts.
  assert M_pad >= 1 and R >= 1 and K % 32 == 0
  assert x_dt in (dtypes.float32, dtypes.bfloat16, dtypes.half) and out_dt in (dtypes.half, dtypes.float32)
  R_pad = ((R + 31) // 32) * 32
  out = _p(0, (1, M_pad, R_pad), out_dt)
  A = _p(1, (R, K), dtypes.half if native_dt else dtypes.uint16)
  x = _p(2, (1, M_pad, K), x_dt if native_dt else (dtypes.uint16 if x_dt in (dtypes.bfloat16, dtypes.half) else dtypes.float32))
  s = _p(3, (R,), dtypes.float32)
  vt_v = _v(4, "valid_tokens")
  if K % 128 == 0 and x_dt == dtypes.half:
    # Fast 4-wave intra-WG K-split path: BM=8, BR=32, BK=32, 256 threads (4xWave64).
    # Each wave owns K/4 independently in wave-local lockstep LDS (0 s_barrier in K-loop! Only 1 s_barrier at epilogue).
    # 100% global-load-over-FMA prefetch overlap + v_mad_mix_f32 flush every 128 K; 64 WGs x 4 waves = 256 waves at M=512 (4x waves!).
    n_mb, n_rb, n_kb_w = (M_pad + 7) // 8, R_pad // 32, K // 128
    bid, tid = UOp.range(n_mb * n_rb, 0, AxisType.GLOBAL), UOp.range(256, 1, AxisType.LOCAL)
    o_t = "float*" if out_dt == dtypes.float32 else "unsigned short*"
    st_c = f"_out[(long long)_m * {R_pad} + _rg] = _val;" if out_dt == dtypes.float32 else f"_out[(long long)_m * {R_pad} + _rg] = __builtin_bit_cast(unsigned short, (_Float16)_val);"
    src_fast = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
      typedef unsigned int _u4 __attribute__((ext_vector_type(4)));
      typedef unsigned int _u2 __attribute__((ext_vector_type(2)));
      typedef unsigned int _u4a __attribute__((ext_vector_type(4), aligned(16)));
      typedef unsigned int _u2a __attribute__((ext_vector_type(2), aligned(8)));
      const unsigned int* __restrict__ _a = (const unsigned int*)(@0@);
      const unsigned int* __restrict__ _x = (const unsigned int*)(@1@);
      const float* __restrict__ _s = (const float*)(@2@);
      {o_t} __restrict__ _out = ({o_t})(@3@);
      int _bid = (int)(@4@), _tid = (int)(@5@), _vtok = (int)(@6@);
      if (_vtok > {M_pad}) _vtok = {M_pad};
      int _rb = _bid % {n_rb}, _mb = _bid / {n_rb};
      if (_mb * 8 < _vtok) {{
        int _w = _tid >> 6, _l = _tid & 63;
        int _xr = _l >> 3, _xc = _l & 7;
        int _ar0 = _l >> 2, _ac = _l & 3;
        int _ty = _l >> 3, _tx = _l & 7;
        __attribute__((shared)) unsigned int _xl[4][8 * 17];
        __attribute__((shared)) unsigned int _al[4][32 * 17];
        __attribute__((shared)) float _red[4][8][32];
        int _x_ok = (_mb * 8 + _xr) < _vtok;
        int _a0_r = _rb * 32 + _ar0, _a1_r = _a0_r + 16;
        int _a0_ok = _a0_r < {R}, _a1_ok = _a1_r < {R};
        const unsigned int* _xp = _x + (long long)(_mb * 8 + _xr) * {K // 2} + _w * {K // 8} + _xc * 2;
        const unsigned int* _ap0 = _a + (long long)_a0_r * {K // 2} + _w * {K // 8} + _ac * 4;
        const unsigned int* _ap1 = _a + (long long)_a1_r * {K // 2} + _w * {K // 8} + _ac * 4;
        int _xlo = _xr * 17 + _xc * 2;
        int _a0lo = _ar0 * 17 + _ac * 4, _a1lo = (_ar0 + 16) * 17 + _ac * 4;
        _u2 _cx = _x_ok ? *(const _u2a*)_xp : (_u2){{0u, 0u}};
        _u4 _ca0 = _a0_ok ? *(const _u4a*)_ap0 : (_u4){{0u, 0u, 0u, 0u}};
        _u4 _ca1 = _a1_ok ? *(const _u4a*)_ap1 : (_u4){{0u, 0u, 0u, 0u}};
        float _acc[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
        _h2 _ha[4];
        _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) _ha[_j] = __builtin_bit_cast(_h2, 0u);
        _Pragma("unroll 1") for (int _kb = 0; _kb < {n_kb_w}; ++_kb) {{
          _xl[_w][_xlo + 0] = _cx.x; _xl[_w][_xlo + 1] = _cx.y;
          _al[_w][_a0lo + 0] = _ca0.x; _al[_w][_a0lo + 1] = _ca0.y; _al[_w][_a0lo + 2] = _ca0.z; _al[_w][_a0lo + 3] = _ca0.w;
          _al[_w][_a1lo + 0] = _ca1.x; _al[_w][_a1lo + 1] = _ca1.y; _al[_w][_a1lo + 2] = _ca1.z; _al[_w][_a1lo + 3] = _ca1.w;
          __builtin_amdgcn_sched_barrier(0);
          asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
          __builtin_amdgcn_sched_barrier(0);
          int _has_next = (_kb + 1 < {n_kb_w});
          if (_has_next) {{
            _xp += 16; _ap0 += 16; _ap1 += 16;
            _cx = _x_ok ? *(const _u2a*)_xp : (_u2){{0u, 0u}};
            _ca0 = _a0_ok ? *(const _u4a*)_ap0 : (_u4){{0u, 0u, 0u, 0u}};
            _ca1 = _a1_ok ? *(const _u4a*)_ap1 : (_u4){{0u, 0u, 0u, 0u}};
          }}
          _Pragma("unroll") for (int _kk = 0; _kk < 16; ++_kk) {{
            _h2 _xv = __builtin_bit_cast(_h2, _xl[_w][_ty * 17 + _kk]);
            _h2 _a0v = __builtin_bit_cast(_h2, _al[_w][(_tx * 4 + 0) * 17 + _kk]);
            _h2 _a1v = __builtin_bit_cast(_h2, _al[_w][(_tx * 4 + 1) * 17 + _kk]);
            _h2 _a2v = __builtin_bit_cast(_h2, _al[_w][(_tx * 4 + 2) * 17 + _kk]);
            _h2 _a3v = __builtin_bit_cast(_h2, _al[_w][(_tx * 4 + 3) * 17 + _kk]);
            _ha[0] = __builtin_elementwise_fma(_xv, _a0v, _ha[0]);
            _ha[1] = __builtin_elementwise_fma(_xv, _a1v, _ha[1]);
            _ha[2] = __builtin_elementwise_fma(_xv, _a2v, _ha[2]);
            _ha[3] = __builtin_elementwise_fma(_xv, _a3v, _ha[3]);
          }}
          if ((_kb & 3) == 3 || !_has_next) {{
            _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
              unsigned int _hu = __builtin_bit_cast(unsigned int, _ha[_j]);
              asm("v_mad_mix_f32 %0, %1, 1.0, %0 op_sel_hi:[1,0,0]" : "+v"(_acc[_j]) : "v"(_hu));
              asm("v_mad_mix_f32 %0, %1, 1.0, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(_acc[_j]) : "v"(_hu));
              _ha[_j] = __builtin_bit_cast(_h2, 0u);
            }}
          }}
          __builtin_amdgcn_sched_barrier(0);
        }}
        _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) _red[_w][_ty][_tx * 4 + _j] = _acc[_j];
        __builtin_amdgcn_s_barrier();
        if (_w == 0) {{
          int _m = _mb * 8 + _ty;
          if (_m < _vtok) {{
            _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
              int _rg = _rb * 32 + _tx * 4 + _j;
              float _sum = _red[0][_ty][_tx * 4 + _j] + _red[1][_ty][_tx * 4 + _j] + _red[2][_ty][_tx * 4 + _j] + _red[3][_ty][_tx * 4 + _j];
              float _val = (_rg < {R}) ? (_sum * _s[_rg]) : 0.0f;
              {st_c}
            }}
          }}
        }}
      }}
      0; }})"""
    tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
    dt_tags = tuple(UOp.const(0.0, dt) for dt in (dtypes.half, dtypes.bfloat16) if dt in (A.dtype, x.dtype, out.dtype))
    return tok_r[0].store(_g9_nat(src_fast, A[0, 0], x[0, 0, 0], s[0], out[0, 0, 0], bid, tid, vt_v, *dt_tags)).end(tid, bid).sink(
      arg=_nat_ki(f"gfx900_lora_a_prefill_{x_dt.name}_{out_dt.name}", (0,)))
  n_mb, n_rb = (M_pad + 15) // 16, R_pad // 32
  use_bk64 = (K % 64 == 0)
  BK, lds_str, n_kb = (64, 33, K // 64) if use_bk64 else (32, 17, K // 32)
  bid, tid = UOp.range(n_mb * n_rb, 0, AxisType.GLOBAL), UOp.range(128, 1, AxisType.LOCAL)
  x_t = "const float*" if x_dt == dtypes.float32 else "const unsigned short*"
  o_t = "float*" if out_dt == dtypes.float32 else "unsigned short*"
  if use_bk64:
    if x_dt == dtypes.float32:
      x_ld = f"""const float* _p = _x + (long long)(_mb * 16 + _lr) * {K} + _koff;
        _f4 _v0 = *(const _f4*)(_p); _f4 _v1 = *(const _f4*)(_p + 4);
        _xl[_lo_x+0] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_v0.x, _v0.y));
        _xl[_lo_x+1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_v0.z, _v0.w));
        _xl[_lo_x+2] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_v1.x, _v1.y));
        _xl[_lo_x+3] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_v1.z, _v1.w));"""
    elif x_dt == dtypes.bfloat16:
      x_ld = f"""const unsigned short* _p = _x + (long long)(_mb * 16 + _lr) * {K} + _koff;
        _u4 _v = *(const _u4*)(_p);
        unsigned int _b[4] = {{ _v.x, _v.y, _v.z, _v.w }};
        _Pragma("unroll") for (int _j = 0; _j < 4; ++_j) {{
          float _f0 = __builtin_bit_cast(float, (_b[_j] & 0xffffu) << 16);
          float _f1 = __builtin_bit_cast(float, _b[_j] & 0xffff0000u);
          _xl[_lo_x+_j] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_f0, _f1)); }}"""
    else:
      x_ld = f"""_u4 _v = *(const _u4*)(_x + (long long)(_mb * 16 + _lr) * {K} + _koff);
        _xl[_lo_x+0]=_v.x; _xl[_lo_x+1]=_v.y; _xl[_lo_x+2]=_v.z; _xl[_lo_x+3]=_v.w;"""
    x_zero = "_xl[_lo_x]=0u; _xl[_lo_x+1]=0u; _xl[_lo_x+2]=0u; _xl[_lo_x+3]=0u;"
    a0_ld = f"""_u4 _va0 = *(const _u4*)(_a + (long long)_a0_r * {K} + _koff);
        _al[_lo_a0+0]=_va0.x; _al[_lo_a0+1]=_va0.y; _al[_lo_a0+2]=_va0.z; _al[_lo_a0+3]=_va0.w;"""
    a0_zero = "_al[_lo_a0]=0u; _al[_lo_a0+1]=0u; _al[_lo_a0+2]=0u; _al[_lo_a0+3]=0u;"
    a1_ld = f"""_u4 _va1 = *(const _u4*)(_a + (long long)_a1_r * {K} + _koff);
        _al[_lo_a1+0]=_va1.x; _al[_lo_a1+1]=_va1.y; _al[_lo_a1+2]=_va1.z; _al[_lo_a1+3]=_va1.w;"""
    a1_zero = "_al[_lo_a1]=0u; _al[_lo_a1+1]=0u; _al[_lo_a1+2]=0u; _al[_lo_a1+3]=0u;"
    lo_init = f"int _lo_x = _lr * {lds_str} + _lc * 4, _lo_a0 = _lo_x, _lo_a1 = (_lr + 16) * {lds_str} + _lc * 4;"
    koff_expr = "_kb * 64 + _lc * 8"
    n_kh = 2
  else:
    if x_dt == dtypes.float32:
      x_ld = f"""const float* _p = _x + (long long)(_mb * 16 + _lr) * {K} + _koff;
        _f4 _v0 = *(const _f4*)(_p);
        _xl[_lo_x+0] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_v0.x, _v0.y));
        _xl[_lo_x+1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_v0.z, _v0.w));"""
    elif x_dt == dtypes.bfloat16:
      x_ld = f"""const unsigned short* _p = _x + (long long)(_mb * 16 + _lr) * {K} + _koff;
        _u2 _v = *(const _u2*)(_p);
        unsigned int _b[2] = {{ _v.x, _v.y }};
        _Pragma("unroll") for (int _j = 0; _j < 2; ++_j) {{
          float _f0 = __builtin_bit_cast(float, (_b[_j] & 0xffffu) << 16);
          float _f1 = __builtin_bit_cast(float, _b[_j] & 0xffff0000u);
          _xl[_lo_x+_j] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_f0, _f1)); }}"""
    else:
      x_ld = f"""_u2 _v = *(const _u2*)(_x + (long long)(_mb * 16 + _lr) * {K} + _koff);
        _xl[_lo_x+0]=_v.x; _xl[_lo_x+1]=_v.y;"""
    x_zero = "_xl[_lo_x]=0u; _xl[_lo_x+1]=0u;"
    a0_ld = f"""_u2 _va0 = *(const _u2*)(_a + (long long)_a0_r * {K} + _koff);
        _al[_lo_a0+0]=_va0.x; _al[_lo_a0+1]=_va0.y;"""
    a0_zero = "_al[_lo_a0]=0u; _al[_lo_a0+1]=0u;"
    a1_ld = f"""_u2 _va1 = *(const _u2*)(_a + (long long)_a1_r * {K} + _koff);
        _al[_lo_a1+0]=_va1.x; _al[_lo_a1+1]=_va1.y;"""
    a1_zero = "_al[_lo_a1]=0u; _al[_lo_a1+1]=0u;"
    lo_init = f"int _lo_x = _lr * {lds_str} + _lc * 2, _lo_a0 = _lo_x, _lo_a1 = (_lr + 16) * {lds_str} + _lc * 2;"
    koff_expr = "_kb * 32 + _lc * 4"
    n_kh = 1
  if out_dt == dtypes.float32: st_c = f"_out[(long long)_m * {R_pad} + _rg] = _val;"
  else: st_c = f"_out[(long long)_m * {R_pad} + _rg] = __builtin_bit_cast(unsigned short, (_Float16)_val);"
  src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
    typedef unsigned int _u4 __attribute__((ext_vector_type(4)));
    typedef unsigned int _u2 __attribute__((ext_vector_type(2)));
    typedef float _f4 __attribute__((ext_vector_type(4)));
    const unsigned short* _a = (const unsigned short*)(@0@); {x_t} _x = ({x_t})(@1@);
    const float* _s = (const float*)(@2@); {o_t} _out = ({o_t})(@3@);
    int _bid = (int)(@4@), _tid = (int)(@5@), _vtok = (int)(@6@);
    if (_vtok > {M_pad}) _vtok = {M_pad};
    int _rb = _bid % {n_rb}, _mb = _bid / {n_rb};
    if (_mb * 16 < _vtok) {{
      int _ty = _tid >> 4, _tx = _tid & 15, _lr = _tid >> 3, _lc = _tid & 7;
      __attribute__((shared)) unsigned int _xl[16 * {lds_str}];
      __attribute__((shared)) unsigned int _al[32 * {lds_str}];
      float _acc[2][2];
      _Pragma("unroll") for (int _r = 0; _r < 2; ++_r) _Pragma("unroll") for (int _c = 0; _c < 2; ++_c) _acc[_r][_c] = 0.0f;
      int _x_ok = (_mb * 16 + _lr) < _vtok;
      int _a0_r = _rb * 32 + _lr, _a1_r = _a0_r + 16;
      int _a0_ok = _a0_r < {R}, _a1_ok = _a1_r < {R};
      {lo_init}
      _Pragma("unroll 1") for (int _kb = 0; _kb < {n_kb}; ++_kb) {{
        int _koff = {koff_expr};
        if (_x_ok) {{ {x_ld} }} else {{ {x_zero} }}
        if (_a0_ok) {{ {a0_ld} }} else {{ {a0_zero} }}
        if (_a1_ok) {{ {a1_ld} }} else {{ {a1_zero} }}
        __builtin_amdgcn_s_barrier();
        _Pragma("unroll") for (int _kh = 0; _kh < {n_kh}; ++_kh) {{
          _h2 _ha[2][2];
          _Pragma("unroll") for (int _r = 0; _r < 2; ++_r) _Pragma("unroll") for (int _c = 0; _c < 2; ++_c) _ha[_r][_c] = __builtin_bit_cast(_h2, 0u);
          _Pragma("unroll 4") for (int _kk = 0; _kk < 16; ++_kk) {{
            int _ki = _kh * 16 + _kk;
            _h2 _xa[2], _aa[2];
            _Pragma("unroll") for (int _r = 0; _r < 2; ++_r) _xa[_r] = __builtin_bit_cast(_h2, _xl[(_r * 8 + _ty) * {lds_str} + _ki]);
            _Pragma("unroll") for (int _c = 0; _c < 2; ++_c) _aa[_c] = __builtin_bit_cast(_h2, _al[(_c * 16 + _tx) * {lds_str} + _ki]);
            _Pragma("unroll") for (int _r = 0; _r < 2; ++_r)
              _Pragma("unroll") for (int _c = 0; _c < 2; ++_c) _ha[_r][_c] = __builtin_elementwise_fma(_xa[_r], _aa[_c], _ha[_r][_c]); }}
          _Pragma("unroll") for (int _r = 0; _r < 2; ++_r)
            _Pragma("unroll") for (int _c = 0; _c < 2; ++_c) _acc[_r][_c] += (float)_ha[_r][_c][0] + (float)_ha[_r][_c][1]; }}
        __builtin_amdgcn_s_barrier(); }}
      float _sc[2];
      _Pragma("unroll") for (int _c = 0; _c < 2; ++_c) {{ int _rg = _rb * 32 + _c * 16 + _tx; _sc[_c] = (_rg < {R}) ? _s[_rg] : 0.0f; }}
      _Pragma("unroll") for (int _r = 0; _r < 2; ++_r) {{
        int _m = _mb * 16 + _r * 8 + _ty;
        if (_m < _vtok) {{
          _Pragma("unroll") for (int _c = 0; _c < 2; ++_c) {{
            int _rg = _rb * 32 + _c * 16 + _tx;
            float _val = (_rg < {R}) ? (_acc[_r][_c] * _sc[_c]) : 0.0f;
            {st_c} }} }} }} }}
    0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  dt_tags = tuple(UOp.const(0.0, dt) for dt in (dtypes.half, dtypes.bfloat16) if dt in (A.dtype, x.dtype, out.dtype))
  return tok_r[0].store(_g9_nat(src, A[0, 0], x[0, 0, 0], s[0], out[0, 0, 0], bid, tid, vt_v, *dt_tags)).end(tid, bid).sink(
    arg=_nat_ki(f"gfx900_lora_a_prefill_{x_dt.name}_{out_dt.name}", (0,)))

@functools.cache
def gfx900_lora_b_add_prefill(M_pad:int, N:int, R:int, R_pad:int, h_dt:DType, out_dt:DType, *, native_dt:bool=True) -> UOp:
  # Vega 10 Wave64 v_pk_fma_f16 Prefill LoRA Stage 2 + fused residual add:
  # out_new[m, n] = out_old[m, n] + sum_{r=0..R-1} H[m, r] * B_t[r, n].
  # Tile: BM=64, BN=64, BR=32, 256 threads (16x16), rm=4, rn=4, strided mapping for 0 LDS bank conflicts + coalesced epilogue.
  assert M_pad >= 1 and N % 64 == 0 and R >= 1 and R_pad >= R and R_pad % 32 == 0
  assert h_dt in (dtypes.half, dtypes.float32) and out_dt in (dtypes.float32, dtypes.bfloat16, dtypes.half)
  out_new = _p(0, (1, M_pad, N), out_dt)
  out_old = _p(1, (1, M_pad, N), out_dt if native_dt else (dtypes.uint16 if out_dt in (dtypes.bfloat16, dtypes.half) else dtypes.float32))
  B_t = _p(2, (R, N), dtypes.half if native_dt else dtypes.uint16)
  H = _p(3, (1, M_pad, R_pad), h_dt if native_dt else (dtypes.uint16 if h_dt == dtypes.half else dtypes.float32))
  vt_v = _v(4, "valid_tokens")
  n_mb, n_nb, n_rb = (M_pad + 63) // 64, N // 64, R_pad // 32
  bid, tid = UOp.range(n_mb * n_nb, 0, AxisType.GLOBAL), UOp.range(256, 1, AxisType.LOCAL)
  h_t = "const float*" if h_dt == dtypes.float32 else "const unsigned short*"
  o_c_t = "const float*" if out_dt == dtypes.float32 else "const unsigned short*"
  o_t = "float*" if out_dt == dtypes.float32 else "unsigned short*"
  if h_dt == dtypes.float32:
    h_ld = f"""const float* _p = _h + (long long)(_mb * 64 + _lr) * {R_pad} + _roff;
        _f4 _v0 = *(const _f4*)(_p); _f4 _v1 = *(const _f4*)(_p + 4);
        _hl[_lo_h+0] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_v0.x, _v0.y));
        _hl[_lo_h+1] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_v0.z, _v0.w));
        _hl[_lo_h+2] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_v1.x, _v1.y));
        _hl[_lo_h+3] = __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_v1.z, _v1.w));"""
  else:
    h_ld = f"""_u4 _v = *(const _u4*)(_h + (long long)(_mb * 64 + _lr) * {R_pad} + _roff);
        _hl[_lo_h+0]=_v.x; _hl[_lo_h+1]=_v.y; _hl[_lo_h+2]=_v.z; _hl[_lo_h+3]=_v.w;"""
  if out_dt == dtypes.float32:
    add_st = "_onew[_idx] = _oold[_idx] + _acc[_r][_c];"
  elif out_dt == dtypes.bfloat16:
    add_st = "{ float _val = __builtin_bit_cast(float, ((unsigned int)_oold[_idx]) << 16) + _acc[_r][_c]; unsigned int _u = __builtin_bit_cast(unsigned int, _val); _onew[_idx] = (unsigned short)((_u + 0x7fffu + ((_u >> 16) & 1u)) >> 16); }"
  else:
    add_st = "_onew[_idx] = __builtin_bit_cast(unsigned short, (_Float16)((float)__builtin_bit_cast(_Float16, _oold[_idx]) + _acc[_r][_c]));"
  src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
    typedef unsigned int _u4 __attribute__((ext_vector_type(4)));
    typedef unsigned int _u2 __attribute__((ext_vector_type(2)));
    typedef float _f4 __attribute__((ext_vector_type(4)));
    {o_c_t} _oold = ({o_c_t})(@0@); const unsigned short* _bt = (const unsigned short*)(@1@);
    {h_t} _h = ({h_t})(@2@); {o_t} _onew = ({o_t})(@3@);
    int _bid = (int)(@4@), _tid = (int)(@5@), _vtok = (int)(@6@);
    if (_vtok > {M_pad}) _vtok = {M_pad};
    int _nb = _bid % {n_nb}, _mb = _bid / {n_nb};
    if (_mb * 64 < _vtok) {{
      int _ty = _tid >> 4, _tx = _tid & 15, _lr = _tid >> 2, _lc4 = _tid & 3;
      int _br = _tid >> 4, _bc4 = (_tid & 15) * 4;
      __attribute__((shared)) unsigned int _hl[64 * 17];
      __attribute__((shared)) unsigned int _bl[64 * 17];
      float _acc[4][4];
      _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) _acc[_r][_c] = 0.0f;
      int _h_ok = (_mb * 64 + _lr) < _vtok, _lo_h = _lr * 17 + _lc4 * 4;
      int _ncol = _nb * 64 + _bc4;
      _Pragma("unroll 1") for (int _rb = 0; _rb < {n_rb}; ++_rb) {{
        int _roff = _rb * 32 + _lc4 * 8;
        if (_h_ok) {{ {h_ld} }} else {{ _hl[_lo_h]=0u; _hl[_lo_h+1]=0u; _hl[_lo_h+2]=0u; _hl[_lo_h+3]=0u; }}
        {{
          int _r0 = _rb * 32 + _br * 2, _r1 = _r0 + 1;
          _u2 _v0 = {{0u, 0u}}, _v1 = {{0u, 0u}};
          if (_r0 < {R}) _v0 = *(const _u2*)(_bt + (long long)_r0 * {N} + _ncol);
          if (_r1 < {R}) _v1 = *(const _u2*)(_bt + (long long)_r1 * {N} + _ncol);
          _bl[(_bc4 + 0) * 17 + _br] = (_v0.x & 0xffffu) | ((_v1.x & 0xffffu) << 16);
          _bl[(_bc4 + 1) * 17 + _br] = (_v0.x >> 16) | (_v1.x & 0xffff0000u);
          _bl[(_bc4 + 2) * 17 + _br] = (_v0.y & 0xffffu) | ((_v1.y & 0xffffu) << 16);
          _bl[(_bc4 + 3) * 17 + _br] = (_v0.y >> 16) | (_v1.y & 0xffff0000u); }}
        __builtin_amdgcn_s_barrier();
        _h2 _ha[4][4];
        _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) _ha[_r][_c] = __builtin_bit_cast(_h2, 0u);
        _Pragma("unroll 2") for (int _kk = 0; _kk < 16; ++_kk) {{
          _h2 _hreg[4], _breg[4];
          _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) _hreg[_r] = __builtin_bit_cast(_h2, _hl[(_r * 16 + _ty) * 17 + _kk]);
          _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) _breg[_c] = __builtin_bit_cast(_h2, _bl[(_c * 16 + _tx) * 17 + _kk]);
          _Pragma("unroll") for (int _r = 0; _r < 4; ++_r)
            _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) _ha[_r][_c] = __builtin_elementwise_fma(_hreg[_r], _breg[_c], _ha[_r][_c]); }}
        _Pragma("unroll") for (int _r = 0; _r < 4; ++_r)
          _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) _acc[_r][_c] += (float)_ha[_r][_c][0] + (float)_ha[_r][_c][1];
        __builtin_amdgcn_s_barrier(); }}
      _Pragma("unroll") for (int _r = 0; _r < 4; ++_r) {{
        int _m = _mb * 64 + _r * 16 + _ty;
        if (_m < _vtok) {{
          _Pragma("unroll") for (int _c = 0; _c < 4; ++_c) {{
            int _n = _nb * 64 + _c * 16 + _tx;
            long long _idx = (long long)_m * {N} + _n;
            {add_st} }} }} }} }}
    0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  dt_tags = tuple(UOp.const(0.0, dt) for dt in (dtypes.half, dtypes.bfloat16) if dt in (out_new.dtype, out_old.dtype, B_t.dtype, H.dtype))
  return tok_r[0].store(_g9_nat(src, out_old[0, 0, 0], B_t[0, 0], H[0, 0, 0], out_new[0, 0, 0], bid, tid, vt_v, *dt_tags)).end(tid, bid).sink(
    arg=_nat_ki(f"gfx900_lora_b_add_prefill_{h_dt.name}_{out_dt.name}", (0,)))

@functools.cache
def gfx900_moe_route(tok:int, E:int, bm:int=32, *, ndev:int=1) -> tuple[UOp, int]:
  from slopkernels.src import amd_gguf as _gguf
  from slopkernels import _t
  mt = tok // bm + E
  vt, vm, ve, vnd, vbm = _t("t", 1, 1<<20), _t("m", 1, 1<<20), _t("e", 1, 512), _t("nd", 1, 16), _t("bm", 1, 64)
  k_rt = _gguf._amd_moe_route_kernel(_p(0, (vt,), dtypes.int32), _p(1, (vm,), dtypes.int32), _p(2, (vm,), dtypes.int32),
                                     _p(3, (vm,), dtypes.int32), _p(4, (2,), dtypes.int32), _p(5, (vt,), dtypes.int32),
                                     num_experts=ve, ndev=vnd, bm=vbm, wave64=UOp.const(True, dtypes.bool))
  return k_rt.specialize(t=tok, m=mt, e=E, nd=ndev, bm=bm), mt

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
    arg=_nat_ki("gfx900_moe_q6_bn128", (0,)))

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
    arg=_nat_ki("gfx900_moe_q6_gu_swiglu", (0,)))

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
  off_u16_v = UOp.variable("repack_off_u16", 0, (1 << 32) - 1).replace(arg=ParamArg(2, dtypes.weakint, (0, (1 << 32) - 1), "repack_off_u16", AddrSpace.ALU, None))
  total_blks = chunk_e * n_blks_exp
  n_wg = min(total_blks, 256)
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
    arg=_nat_ki("gfx900_q6k_repack_soa_rev" if reverse else "gfx900_q6k_repack_soa", (0,)))

@functools.cache
def gfx900_copy_chunk_back(rb_total:int, chunk_b:int) -> UOp:
  # Clean 16-bit aligned copy of `chunk_b` bytes from scratch -> dst at uint16 offset `off_u16` (= byte_off // 2).
  assert chunk_b % 2 == 0
  dst = _p(0, (rb_total,), dtypes.uint8)
  src_t = _p(1, (chunk_b,), dtypes.uint8)
  off_u16_v = UOp.variable("copy_off_u16", 0, (1 << 32) - 1).replace(arg=ParamArg(2, dtypes.weakint, (0, (1 << 32) - 1), "copy_off_u16", AddrSpace.ALU, None))
  n_u2 = chunk_b // 2
  n_wg = min((n_u2 + 255) // 256, 256)
  max_iters = (n_u2 + n_wg * 256 - 1) // (n_wg * 256)
  bid, tid = UOp.range(n_wg, 0, AxisType.GLOBAL), UOp.range(256, 1, AxisType.LOCAL)
  c_src = f"""({{
    unsigned short* __restrict__ _dst = (unsigned short*)(@0@) + (long long)(unsigned int)(int)(@2@);
    const unsigned short* __restrict__ _src = (const unsigned short*)(@1@);
    int _bid = (int)(@3@), _tid = (int)(@4@);
    for (int _it = 0; _it < {max_iters}; ++_it) {{
      int _i = (_bid + _it * {n_wg}) * 256 + _tid;
      if (_i >= {n_u2}) break;
      _dst[_i] = _src[_i]; }}
    0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  return tok_r[0].store(_g9_nat(c_src, dst[0], src_t[0], off_u16_v, bid, tid)).end(tid, bid).sink(
    arg=_nat_ki("gfx900_copy_chunk_back", (0,)))

@functools.cache
def gfx900_moe_q6_soa(M_tok:int, topk:int, x_slots:int, E:int, N:int, K:int, rb_0:int, rb_1:int, mt:int, *,
                      bm:int=16, is_down:bool=False, x_dt:DType=dtypes.half, out_dt:DType=dtypes.half, ndev:int=1) -> UOp:
  # Vega 10 Prefill v6 4-Plane SoA Interleaved Dual-X Shared-Y Q6_K MoE Kernel:
  # - Unified for BOTH Fused Gate+Up+SwiGLU (is_down=False, BN=64, Dual-X={up,gate}) AND Down (is_down=True, BN=128, Dual-X={slab0,slab1}).
  # - Non-persistent 1-tile-per-WG dispatch (n_wg = max_work) eliminates the persistent 256-vs-192 Wave-2 tail at 1 WG/CU and lets HW ACE
  #   dynamically load-balance variable-cnt tiles across all 64 CUs at full 3 WGs/CU (192 resident WGs, <=84 VGPRs, <=20,864 B LDS, 0 B spills).
  # - Zero-extra-VGPR software pipelining: overlaps ql_hi loads behind sub-chunk 1 FMA+flush and next-superblock 26 loads behind sub-chunk 3
  #   FMA+flush; recomputing _d from _d0q/_d1q + single-_tx (ds_read_b128 + ds_read_b64) keeps bm=32 at 81 VGPRs (3 WGs/CU) with 0 spills!
  # - Branchless dynamic nc tiers (1/2/4 for bm=16; 1/2/4/8 for bm=32) + optional FP16 output on Down (halves x_down HBM2 traffic).
  assert bm in (16, 32) and K % 256 == 0 and x_slots in (1, topk) and x_dt in (dtypes.half, dtypes.float32) and out_dt in (dtypes.half, dtypes.float32)
  BN = 128 if is_down else 64
  assert N % BN == 0
  tok_tot, x_rows, x_share = M_tok * topk, M_tok * x_slots, topk // x_slots
  n_nt, n_sb = N // BN, K // 256
  n_blks_exp = N * n_sb
  exp_b = n_blks_exp * 210
  nc_max = bm // 4
  max_work = mt * n_nt
  n_wg = max_work
  bid, tid = UOp.range(n_wg, 0, AxisType.GLOBAL), UOp.range(256, 1, AxisType.LOCAL)
  out = _p(0, (1, M_tok, topk, N), out_dt)
  if is_down:
    raw0 = _p(1, (rb_0,), dtypes.uint8)
    x = _p(2, (x_rows, K), x_dt)
    tok_idx, tile_exp = _p(3, (tok_tot,), dtypes.int32), _p(4, (mt,), dtypes.int32)
    tile_off, tile_cnt, total_tiles = _p(5, (mt,), dtypes.int32), _p(6, (mt,), dtypes.int32), _p(7, (2,), dtypes.int32)
    sel_ep = _p(8, (tok_tot,), dtypes.int32) if ndev > 1 else None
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

  def _issue_sb_loads(kb_expr:str) -> str:
    return f"""
        {{ unsigned int _kbl = ({kb_expr});
          unsigned long long _s0_ql = _e0_s + (((unsigned long long)_off0 + _kbl) << 7);
          unsigned long long _s0_qh = _e0_s + {n_blks_exp * 128}ull + (((unsigned long long)_off0 + _kbl) << 6);
          unsigned long long _s0_sc = _e0_s + {n_blks_exp * 192}ull + (((unsigned long long)_off0 + _kbl) << 4);
          unsigned long long _s0_d  = _e0_s + {n_blks_exp * 208}ull + (((unsigned long long)_off0 + _kbl) << 1);
          unsigned long long _s1_ql = _e1_s + (((unsigned long long)_off1 + _kbl) << 7);
          unsigned long long _s1_qh = _e1_s + {n_blks_exp * 128}ull + (((unsigned long long)_off1 + _kbl) << 6);
          unsigned long long _s1_sc = _e1_s + {n_blks_exp * 192}ull + (((unsigned long long)_off1 + _kbl) << 4);
          unsigned long long _s1_d  = _e1_s + {n_blks_exp * 208}ull + (((unsigned long long)_off1 + _kbl) << 1);
          int _tv = _tid; asm volatile("" : "+v"(_tv));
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
            asm volatile("global_load_dword %0, %1, %2" : "=v"(_ql1[_ir]) : "v"(_vql), "s"(_s1_ql + _aql) : "memory"); }} }}"""

  def _issue_ql_hi_loads(kb_expr:str) -> str:
    return f"""
        {{ unsigned int _kbl = ({kb_expr});
          unsigned long long _s0_ql = _e0_s + (((unsigned long long)_off0 + _kbl) << 7) + 64ull;
          unsigned long long _s1_ql = _e1_s + (((unsigned long long)_off1 + _kbl) << 7) + 64ull;
          int _tv = _tid; asm volatile("" : "+v"(_tv));
          unsigned int _t = (unsigned int)(_tv & 15), _r0 = (unsigned int)(_tv >> 4);
          unsigned int _vql = ((_r0 * {n_sb}u) << 7) + (_t << 2);
          _Pragma("unroll") for (int _ir = 0; _ir < 4; ++_ir) {{
            unsigned long long _aql = (unsigned long long)_ir * {16 * n_sb * 128}ull;
            asm volatile("global_load_dword %0, %1, %2" : "=v"(_ql0[_ir]) : "v"(_vql), "s"(_s0_ql + _aql) : "memory");
            asm volatile("global_load_dword %0, %1, %2" : "=v"(_ql1[_ir]) : "v"(_vql), "s"(_s1_ql + _aql) : "memory"); }} }}"""

  recompute_d = (bm == 32)
  def _unpack_x(sub_c:int, dpp_sc:int, dpp_qh:int) -> str:
    qh_expr0 = f"__builtin_amdgcn_update_dpp(_qh0[_idx], _qh0[_idx], {dpp_qh}, 0xf, 0xf, false)" if dpp_qh else "_qh0[_idx]"
    qh_expr1 = f"__builtin_amdgcn_update_dpp(_qh1[_idx], _qh1[_idx], {dpp_qh}, 0xf, 0xf, false)" if dpp_qh else "_qh1[_idx]"
    if sub_c == 0:
      q0_expr = "(_ql0[_idx] & 0x0F0F0F0Fu) | (((unsigned int)_qhd0 << _sh0) & 0x30303030u)"
      q1_expr = "(_ql1[_idx] & 0x0F0F0F0Fu) | (((unsigned int)_qhd1 << _sh0) & 0x30303030u)"
    else:
      q0_expr = "((_ql0[_idx] >> 4) & 0x0F0F0F0Fu) | (((unsigned int)_qhd0 >> _sh1) & 0x30303030u)"
      q1_expr = "((_ql1[_idx] >> 4) & 0x0F0F0F0Fu) | (((unsigned int)_qhd1 >> _sh1) & 0x30303030u)"
    if recompute_d:
      d_calc = """
            _h2 _s32 = __builtin_bit_cast(_h2, 0x50005000u);
            _h2 _d0 = (_b == 0)
              ? (__builtin_bit_cast(_h2, ((unsigned int)__builtin_amdgcn_mov_dpp((int)_d0q, 0x00, 0xf, 0xf, true) & 0xFFFFu) | (((unsigned int)__builtin_amdgcn_mov_dpp((int)_d0q, 0x55, 0xf, 0xf, true) & 0xFFFFu) << 16)) * _s32)
              : (__builtin_bit_cast(_h2, ((unsigned int)__builtin_amdgcn_mov_dpp((int)_d0q, 0xAA, 0xf, 0xf, true) & 0xFFFFu) | (((unsigned int)__builtin_amdgcn_mov_dpp((int)_d0q, 0xFF, 0xf, 0xf, true) & 0xFFFFu) << 16)) * _s32);
            _h2 _d1 = (_b == 0)
              ? (__builtin_bit_cast(_h2, ((unsigned int)__builtin_amdgcn_mov_dpp((int)_d1q, 0x00, 0xf, 0xf, true) & 0xFFFFu) | (((unsigned int)__builtin_amdgcn_mov_dpp((int)_d1q, 0x55, 0xf, 0xf, true) & 0xFFFFu) << 16)) * _s32)
              : (__builtin_bit_cast(_h2, ((unsigned int)__builtin_amdgcn_mov_dpp((int)_d1q, 0xAA, 0xf, 0xf, true) & 0xFFFFu) | (((unsigned int)__builtin_amdgcn_mov_dpp((int)_d1q, 0xFF, 0xf, 0xf, true) & 0xFFFFu) << 16)) * _s32);"""
    else:
      d_calc = "_h2 _d0 = (_b == 0) ? _d0_01 : _d0_23; _h2 _d1 = (_b == 0) ? _d1_01 : _d1_23;"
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
            {d_calc}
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
              unsigned int _s0h = (_k == 0) ? __builtin_amdgcn_perm(_sc0u, _sc0u, 0x01000100u) : __builtin_amdgcn_perm(_sc0u, _sc0u, 0x03020302u);
              unsigned int _s1h = (_k == 0) ? __builtin_amdgcn_perm(_sc1u, _sc1u, 0x01000100u) : __builtin_amdgcn_perm(_sc1u, _sc1u, 0x03020302u);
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

  def _fma_step(*, post_barrier:bool=True) -> str:
    def _fma_nc(nc:int) -> str:
      if bm == 32:
        inner = ""
        for c in range(nc):
          if c > 0: inner += "\n            __builtin_amdgcn_sched_barrier(0);"
          inner += f"""
            {{ _u2 _yv = _ty.h2[({c} * 4 + _w) * 16 + _k2];
              unsigned int _yx = _yv.x, _yy = _yv.y;
              _a0[{c}] = __builtin_elementwise_fma(_u0, __builtin_bit_cast(_h2, _yx), _a0[{c}]); _a1[{c}] = __builtin_elementwise_fma(_g0, __builtin_bit_cast(_h2, _yx), _a1[{c}]);
              _a0[{c}] = __builtin_elementwise_fma(_u1, __builtin_bit_cast(_h2, _yy), _a0[{c}]); _a1[{c}] = __builtin_elementwise_fma(_g1, __builtin_bit_cast(_h2, _yy), _a1[{c}]); }}"""
        return f"""
        _Pragma("unroll 1") for (int _k2 = 0; _k2 < 16; ++_k2) {{
          _u4 _x01 = _tx[_k2 * 65 + _l];
          unsigned int _x0x = _x01.x, _x0y = _x01.y, _x0z = _x01.z, _x0w = _x01.w;
          _h2 _u0 = __builtin_bit_cast(_h2, _x0x), _u1 = __builtin_bit_cast(_h2, _x0y);
          _h2 _g0 = __builtin_bit_cast(_h2, _x0z), _g1 = __builtin_bit_cast(_h2, _x0w);
          {inner} }}"""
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
    tail_b = "__builtin_amdgcn_s_barrier();" if post_barrier else ""
    if bm == 16:
      return f"""
        __builtin_amdgcn_s_barrier();
        {{ int _tv = _tid; asm volatile("" : "+v"(_tv));
          int _l = _tv & 63, _w = _tv >> 6;
          if (_cnt > 8) {{ {_fma_nc(4)} }} else if (_cnt > 4) {{ {_fma_nc(2)} }} else {{ {_fma_nc(1)} }} }}
        {tail_b}"""
    return f"""
        __builtin_amdgcn_s_barrier();
        {{ int _tv = _tid; asm volatile("" : "+v"(_tv));
          int _l = _tv & 63, _w = _tv >> 6;
          if (_cnt > 16) {{ {_fma_nc(8)} }}
          else if (_cnt > 8) {{ {_fma_nc(4)} }}
          else if (_cnt > 4) {{ {_fma_nc(2)} }}
          else {{ {_fma_nc(1)} }} }}
        {tail_b}"""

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

  d_top = "" if recompute_d else """
        _h2 _s32 = __builtin_bit_cast(_h2, 0x50005000u);
        _h2 _d0_01 = __builtin_bit_cast(_h2, ((unsigned int)__builtin_amdgcn_mov_dpp((int)_d0q, 0x00, 0xf, 0xf, true) & 0xFFFFu) | (((unsigned int)__builtin_amdgcn_mov_dpp((int)_d0q, 0x55, 0xf, 0xf, true) & 0xFFFFu) << 16)) * _s32;
        _h2 _d0_23 = __builtin_bit_cast(_h2, ((unsigned int)__builtin_amdgcn_mov_dpp((int)_d0q, 0xAA, 0xf, 0xf, true) & 0xFFFFu) | (((unsigned int)__builtin_amdgcn_mov_dpp((int)_d0q, 0xFF, 0xf, 0xf, true) & 0xFFFFu) << 16)) * _s32;
        _h2 _d1_01 = __builtin_bit_cast(_h2, ((unsigned int)__builtin_amdgcn_mov_dpp((int)_d1q, 0x00, 0xf, 0xf, true) & 0xFFFFu) | (((unsigned int)__builtin_amdgcn_mov_dpp((int)_d1q, 0x55, 0xf, 0xf, true) & 0xFFFFu) << 16)) * _s32;
        _h2 _d1_23 = __builtin_bit_cast(_h2, ((unsigned int)__builtin_amdgcn_mov_dpp((int)_d1q, 0xAA, 0xf, 0xf, true) & 0xFFFFu) | (((unsigned int)__builtin_amdgcn_mov_dpp((int)_d1q, 0xFF, 0xf, 0xf, true) & 0xFFFFu) << 16)) * _s32;"""

  if is_down:
    raw_decls = "const unsigned char* __restrict__ _r0 = (const unsigned char*)(@0@);"
    base_init = f"""
      unsigned long long _e0p = (unsigned long long)(_r0 + (long long)_exp * {exp_b});
      unsigned long long _e0_s = ((unsigned long long)(unsigned int)__builtin_amdgcn_readfirstlane((int)(_e0p >> 32)) << 32) | (unsigned int)__builtin_amdgcn_readfirstlane((int)(_e0p & 0xFFFFFFFFull));
      unsigned long long _e1_s = _e0_s;
      unsigned int _off0 = (unsigned int)((_nt * 128) * {n_sb});
      unsigned int _off1 = (unsigned int)((_nt * 128 + 64) * {n_sb});"""
    if out_dt == dtypes.half:
      out_decl = f"_Float16* __restrict__ _out = (_Float16*)(@{7 + p_off}@);"
      dn_store = f"_out[(long long)_ti * {N} + _n0] = (_Float16)_s0[_c]; _out[(long long)_ti * {N} + _n1] = (_Float16)_s1[_c];"
    else:
      out_decl = f"float* __restrict__ _out = (float*)(@{7 + p_off}@);"
      dn_store = f"_out[(long long)_ti * {N} + _n0] = _s0[_c]; _out[(long long)_ti * {N} + _n1] = _s1[_c];"
    epilogue = f"""
      {{ int _tv = _tid; asm volatile("" : "+v"(_tv));
        int _l = _tv & 63, _w = _tv >> 6;
        int _n0 = _nt * 128 + _l, _n1 = _n0 + 64;
        _Pragma("unroll") for (int _c = 0; _c < {nc_max}; ++_c) {{
          int _col = _c * 4 + _w;
          if (_col < _cnt) {{
            int _ti = _il[_col];
            {dn_store} }} }} }}"""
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

  if is_down and ndev > 1:
    if out_dt == dtypes.half:
      zero_ep = f"""if (__builtin_amdgcn_readfirstlane(_ttot[1]) < {tok_tot}) {{
      const int* __restrict__ _sel = (const int*)(@10@);
      int _do = (int)(@11@);
      _u2* __restrict__ _ou2 = (_u2*)_out;
      for (int _r = _bid; _r < {tok_tot}; _r += {n_wg}) {{
        int _e = __builtin_amdgcn_readfirstlane(_sel[_r]) - _do;
        if (_e < 0 || _e >= {E}) {{
          _u2* _or = _ou2 + (long long)_r * {N // 4};
          for (int _c = _tid; _c < {N // 4}; _c += 256) _or[_c] = (_u2){{0u, 0u}}; }} }} }}"""
    else:
      zero_ep = f"""if (__builtin_amdgcn_readfirstlane(_ttot[1]) < {tok_tot}) {{
      const int* __restrict__ _sel = (const int*)(@10@);
      int _do = (int)(@11@);
      _f4* __restrict__ _of4 = (_f4*)_out;
      for (int _r = _bid; _r < {tok_tot}; _r += {n_wg}) {{
        int _e = __builtin_amdgcn_readfirstlane(_sel[_r]) - _do;
        if (_e < 0 || _e >= {E}) {{
          _f4* _or = _of4 + (long long)_r * {N // 4};
          for (int _c = _tid; _c < {N // 4}; _c += 256) _or[_c] = (_f4){{0.0f, 0.0f, 0.0f, 0.0f}}; }} }} }}"""
  else:
    zero_ep = ""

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
    {zero_ep}
    __attribute__((shared)) _u4 _tx[16 * 65];
    __attribute__((shared)) union {{ _u2 h2[{bm * 16}]; _u4 v4[{bm * 8}]; }} _ty;
    __attribute__((shared)) int _il[{bm}];
    int _work = __builtin_amdgcn_readfirstlane(_bid);
    if (_work < _dyn_work) {{
      int _tl = _work / {n_nt}, _nt = _work % {n_nt};
      int _exp = __builtin_amdgcn_readfirstlane(_texp[_tl]);
      int _off = __builtin_amdgcn_readfirstlane(_toff[_tl]);
      int _cnt = __builtin_amdgcn_readfirstlane(_tcnt[_tl]);
      if (_tid < {bm}) _il[_tid] = (_tid < _cnt) ? _tidx[_off + _tid] : 0;
      {base_init}
      unsigned int _d0q, _d1q, _sc0[4], _sc1[4], _ql0[4], _ql1[4];
      int _qh0[4], _qh1[4];
      {_issue_sb_loads(f"(unsigned int)(_work % {n_sb})")}
      __builtin_amdgcn_s_barrier();
      float _s0[{nc_max}], _s1[{nc_max}];
      _Pragma("unroll") for (int _c = 0; _c < {nc_max}; ++_c) {{ _s0[_c] = 0.0f; _s1[_c] = 0.0f; }}
      _Pragma("unroll 1") for (int _ki = 0; _ki < {n_sb}; ++_ki) {{
        unsigned int _kb = (unsigned int)((_ki + _work) % {n_sb});
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        {d_top}
        _h2 _a0[{nc_max}], _a1[{nc_max}];
        _Pragma("unroll") for (int _c = 0; _c < {nc_max}; ++_c) {{ _a0[_c] = __builtin_bit_cast(_h2, 0u); _a1[_c] = __builtin_bit_cast(_h2, 0u); }}
        {_load_y_sub("_kb * 4 + 0")}
        {_unpack_x(0, 0x00, 0x118)}
        {_fma_step(post_barrier=True)}
        {_load_y_sub("_kb * 4 + 1")}
        {_unpack_x(1, 0x55, 0x118)}
        __builtin_amdgcn_sched_barrier(0);
        {_issue_ql_hi_loads("_kb")}
        __builtin_amdgcn_sched_barrier(0);
        {_fma_step(post_barrier=True)}
        {_flush_acc()}
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        _Pragma("unroll") for (int _ir = 0; _ir < 4; ++_ir) {{
          _qh0[_ir] = __builtin_amdgcn_update_dpp(_qh0[_ir], _qh0[_ir], 0x108, 0xf, 0xf, false);
          _qh1[_ir] = __builtin_amdgcn_update_dpp(_qh1[_ir], _qh1[_ir], 0x108, 0xf, 0xf, false); }}
        {_load_y_sub("_kb * 4 + 2")}
        {_unpack_x(0, 0xAA, 0)}
        {_fma_step(post_barrier=True)}
        {_load_y_sub("_kb * 4 + 3")}
        {_unpack_x(1, 0xFF, 0)}
        __builtin_amdgcn_sched_barrier(0);
        if (_ki + 1 < {n_sb}) {{ {_issue_sb_loads(f"(unsigned int)((_ki + 1 + _work) % {n_sb})")} }}
        __builtin_amdgcn_sched_barrier(0);
        {_fma_step(post_barrier=False)}
        {_flush_acc()}
        if (_ki + 1 < {n_sb}) __builtin_amdgcn_s_barrier(); }}
      {epilogue} }}
    0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  dt_tags = (UOp.const(0.0, dtypes.half),) if (x_dt == dtypes.half or out_dt == dtypes.half) else ()
  kname = f"gfx900_moe_q6_soa_{'down' if is_down else 'gu'}_bm{bm}" + ("_ep" if (is_down and ndev > 1) else "")
  if is_down:
    if ndev > 1:
      assert sel_ep is not None
      dev_off = (UOp.range(ndev, 10, AxisType.DEVICE) * E).cast(dtypes.int32)
      args = (raw0[0], x[0, 0], tok_idx[0], tile_exp[0], tile_off[0], tile_cnt[0], total_tiles[0], out[0, 0, 0, 0], bid, tid, sel_ep[0], dev_off, *dt_tags)
    else:
      args = (raw0[0], x[0, 0], tok_idx[0], tile_exp[0], tile_off[0], tile_cnt[0], total_tiles[0], out[0, 0, 0, 0], bid, tid, *dt_tags)
  else:
    args = (raw0[0], raw1[0], x[0, 0], tok_idx[0], tile_exp[0], tile_off[0], tile_cnt[0], total_tiles[0], out[0, 0, 0, 0], bid, tid, *dt_tags)
  return tok_r[0].store(_g9_nat(c_src, *args)).end(tid, bid).sink(arg=_nat_ki(kname, (0,)))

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
    arg=_nat_ki("gfx900_moe_q6_bn128_v3", (0,)))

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
    arg=_nat_ki("gfx900_moe_q6_dual_swiglu", (0,)))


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
    arg=_nat_ki("gfx900_vit_flash_attn", (0,)))

def _p2p_ar_layout(D:int, ndev:int, max_T:int=4) -> tuple[int, int, int]:
  # 4-slot ring in 256KB GTT-uncached mailbox: fixed max_T=3 layout so T_pad=1/2/3 share the exact same ring & epoch counter!
  # Each slot has ndev*max_T*(D/2) u32 FP16 data + ndev*16 u32 cacheline-separated flags.
  flags_off_u32 = ndev * max_T * (D // 2)
  slot_stride_u32 = flags_off_u32 + ndev * 16
  state_off_u32 = ((4 * slot_stride_u32 + 63) // 64) * 64
  assert (state_off_u32 + ndev * 16) * 4 <= 262144
  return flags_off_u32, slot_stride_u32, state_off_u32

def _p2p_ar_barrier(ndev:int, flags_off_u32:int, last_u32:int) -> str:
  # ONE single PCIe non-posted read-back flush + monotonic epoch publish + s_sleep(2) peer poll (zero PCIe atomics, X570 safe).
  return f"""
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    if (_l == 0) {{
      unsigned int _rb;
      unsigned long long _last_p = _my_buf + (unsigned long long)({last_u32}) * 4ULL;
      asm volatile("global_load_dword %0, %1, off glc slc\\ns_waitcnt vmcnt(0)" : "=v"(_rb) : "v"(_last_p) : "memory");
      unsigned long long _fp_me = _slot_base + (unsigned long long)({flags_off_u32} + _dev * 16) * 4ULL;
      asm volatile("global_store_dword %0, %1, off glc slc" :: "v"(_fp_me), "v"(_ep) : "memory");
      asm volatile("global_store_dword %0, %1, off glc slc\\ns_waitcnt vmcnt(0)" :: "v"(_st_ptr), "v"(_ep) : "memory");
      for (int _p = 0; _p < {ndev}; ++_p) {{
        if (_p == _dev) continue;
        unsigned long long _fp = _slot_base + (unsigned long long)({flags_off_u32} + _p * 16) * 4ULL;
        while (1) {{
          unsigned int _fv;
          asm volatile("global_load_dword %0, %1, off glc slc\\ns_waitcnt vmcnt(0)" : "=v"(_fv) : "v"(_fp) : "memory");
          if ((int)(_fv - _ep) >= 0) break;
          __builtin_amdgcn_s_sleep(2);
        }}
      }}
    }}"""

def _p2p_ar_read_peers_1tok(ndev:int, dev_u32:int, tok_off_expr:str) -> str:
  # Reads all peers' FP16 data for 1 token and accumulates into _v[0..7].
  # For ndev == 3, issues BOTH peers' 4 dwordx4 loads back-to-back before ONE s_waitcnt vmcnt(0) (2x fewer PCIe read RTTs!).
  if ndev == 3:
    return f"""{{
      int _p0 = (_dev == 0) ? 1 : ((_dev == 1) ? 2 : 0);
      int _p1 = (_dev == 0) ? 2 : ((_dev == 1) ? 0 : 1);
      unsigned long long _sp0 = _slot_base + (unsigned long long)(_p0 * {dev_u32} + {tok_off_expr}) * 4ULL + (unsigned long long)_l * 16ULL;
      unsigned long long _sp1 = _slot_base + (unsigned long long)(_p1 * {dev_u32} + {tok_off_expr}) * 4ULL + (unsigned long long)_l * 16ULL;
      _u4 _a0, _a1, _a2, _a3, _b0, _b1, _b2, _b3;
      asm volatile(
        "global_load_dwordx4 %0, %8, off glc slc\\n"
        "global_load_dwordx4 %1, %8, off offset:1024 glc slc\\n"
        "global_load_dwordx4 %2, %8, off offset:2048 glc slc\\n"
        "global_load_dwordx4 %3, %8, off offset:3072 glc slc\\n"
        "global_load_dwordx4 %4, %9, off glc slc\\n"
        "global_load_dwordx4 %5, %9, off offset:1024 glc slc\\n"
        "global_load_dwordx4 %6, %9, off offset:2048 glc slc\\n"
        "global_load_dwordx4 %7, %9, off offset:3072 glc slc\\n"
        "s_waitcnt vmcnt(0)"
        : "=&v"(_a0), "=&v"(_a1), "=&v"(_a2), "=&v"(_a3), "=&v"(_b0), "=&v"(_b1), "=&v"(_b2), "=&v"(_b3)
        : "v"(_sp0), "v"(_sp1) : "memory");
      _u4 _pa[4] = {{ _a0, _a1, _a2, _a3 }}, _pb[4] = {{ _b0, _b1, _b2, _b3 }};
      _Pragma("unroll") for (int _k = 0; _k < 4; ++_k) {{
        unsigned int _ax = _pa[_k].x, _ay = _pa[_k].y, _az = _pa[_k].z, _aw = _pa[_k].w;
        unsigned int _bx = _pb[_k].x, _by = _pb[_k].y, _bz = _pb[_k].z, _bw = _pb[_k].w;
        _h2 _ha0 = __builtin_bit_cast(_h2, _ax), _ha1 = __builtin_bit_cast(_h2, _ay);
        _h2 _ha2 = __builtin_bit_cast(_h2, _az), _ha3 = __builtin_bit_cast(_h2, _aw);
        _h2 _hb0 = __builtin_bit_cast(_h2, _bx), _hb1 = __builtin_bit_cast(_h2, _by);
        _h2 _hb2 = __builtin_bit_cast(_h2, _bz), _hb3 = __builtin_bit_cast(_h2, _bw);
        _v[_k * 2].x += (float)_ha0[0] + (float)_hb0[0]; _v[_k * 2].y += (float)_ha0[1] + (float)_hb0[1];
        _v[_k * 2].z += (float)_ha1[0] + (float)_hb1[0]; _v[_k * 2].w += (float)_ha1[1] + (float)_hb1[1];
        _v[_k * 2 + 1].x += (float)_ha2[0] + (float)_hb2[0]; _v[_k * 2 + 1].y += (float)_ha2[1] + (float)_hb2[1];
        _v[_k * 2 + 1].z += (float)_ha3[0] + (float)_hb3[0]; _v[_k * 2 + 1].w += (float)_ha3[1] + (float)_hb3[1];
      }}
    }}"""
  return f"""
    _Pragma("unroll") for (int _p = 0; _p < {ndev}; ++_p) {{
      if (_p == _dev) continue;
      unsigned long long _sp = _slot_base + (unsigned long long)(_p * {dev_u32} + {tok_off_expr}) * 4ULL + (unsigned long long)_l * 16ULL;
      _u4 _pk0, _pk1, _pk2, _pk3;
      asm volatile(
        "global_load_dwordx4 %0, %4, off glc slc\\n"
        "global_load_dwordx4 %1, %4, off offset:1024 glc slc\\n"
        "global_load_dwordx4 %2, %4, off offset:2048 glc slc\\n"
        "global_load_dwordx4 %3, %4, off offset:3072 glc slc\\n"
        "s_waitcnt vmcnt(0)"
        : "=&v"(_pk0), "=&v"(_pk1), "=&v"(_pk2), "=&v"(_pk3) : "v"(_sp) : "memory");
      _u4 _pks[4] = {{ _pk0, _pk1, _pk2, _pk3 }};
      _Pragma("unroll") for (int _k = 0; _k < 4; ++_k) {{
        unsigned int _ux = _pks[_k].x, _uy = _pks[_k].y, _uz = _pks[_k].z, _uw = _pks[_k].w;
        _h2 _h0 = __builtin_bit_cast(_h2, _ux), _h1 = __builtin_bit_cast(_h2, _uy);
        _h2 _h2v = __builtin_bit_cast(_h2, _uz), _h3 = __builtin_bit_cast(_h2, _uw);
        _v[_k * 2].x += (float)_h0[0]; _v[_k * 2].y += (float)_h0[1];
        _v[_k * 2].z += (float)_h1[0]; _v[_k * 2].w += (float)_h1[1];
        _v[_k * 2 + 1].x += (float)_h2v[0]; _v[_k * 2 + 1].y += (float)_h2v[1];
        _v[_k * 2 + 1].z += (float)_h3[0]; _v[_k * 2 + 1].w += (float)_h3[1];
      }}
    }}"""

@functools.cache
def gfx900_p2p_ar_f32(D:int, ndev:int, T_pad:int=1) -> UOp:
  # 1-wave64 zero-SDMA, zero-atomic direct GTT-uncached mailbox FP16-wire allreduce for D=2048, T_pad in (1, 2, 3).
  # Streaming per-_t loop for T_pad >= 2 keeps VGPRs ~80 (vs 217!) with ONE single PCIe barrier & overlapped peer reads!
  assert D == 2048 and ndev >= 2 and 1 <= T_pad <= 4
  max_T = 4
  flags_off_u32, slot_stride_u32, state_off_u32 = _p2p_ar_layout(D, ndev, max_T)
  tok_u32 = D // 2
  dev_u32 = max_T * tok_u32
  out, inp = _p(0, (1, T_pad, D), dtypes.float32), _p(1, (1, T_pad, D), dtypes.float32)
  va_p = _p(2, (1,), dtypes.uint64)
  bid, tid = UOp.range(1, 0, AxisType.GLOBAL), UOp.range(64, 1, AxisType.LOCAL)
  dev_id = UOp.range(ndev, 10, AxisType.DEVICE).cast(dtypes.int32)
  bar = _p2p_ar_barrier(ndev, flags_off_u32, T_pad * tok_u32 - 1)
  if T_pad == 1:
    peers = _p2p_ar_read_peers_1tok(ndev, dev_u32, "0")
    body = f"""_f4 _v[8];
    _Pragma("unroll") for (int _k = 0; _k < 4; ++_k) {{
      int _off = (_k * 64 + _l) * 8;
      _f4 _a = *(const _f4*)(_in + _off), _b = *(const _f4*)(_in + _off + 4);
      _v[_k * 2] = _a; _v[_k * 2 + 1] = _b;
      _u4 _pk = {{ __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_a.x, _a.y)),
                   __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_a.z, _a.w)),
                   __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_b.x, _b.y)),
                   __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_b.z, _b.w)) }};
      unsigned long long _dp = _my_buf + (unsigned long long)(_k * 64 + _l) * 16ULL;
      asm volatile("global_store_dwordx4 %0, %1, off glc slc" :: "v"(_dp), "v"(_pk) : "memory");
    }}
    {bar}
    {peers}
    _Pragma("unroll") for (int _k = 0; _k < 4; ++_k) {{
      int _off = (_k * 64 + _l) * 8;
      *(_f4*)(_out + _off) = _v[_k * 2];
      *(_f4*)(_out + _off + 4) = _v[_k * 2 + 1];
    }}"""
  else:
    peers = _p2p_ar_read_peers_1tok(ndev, dev_u32, f"_t * {tok_u32}")
    body = f"""_Pragma("unroll 1") for (int _t = 0; _t < {T_pad}; ++_t) {{
      const float* _it = _in + _t * {D};
      unsigned long long _tbuf = _my_buf + (unsigned long long)(_t * {tok_u32}) * 4ULL;
      _Pragma("unroll") for (int _k = 0; _k < 4; ++_k) {{
        int _off = (_k * 64 + _l) * 8;
        _f4 _a = *(const _f4*)(_it + _off), _b = *(const _f4*)(_it + _off + 4);
        _u4 _pk = {{ __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_a.x, _a.y)),
                     __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_a.z, _a.w)),
                     __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_b.x, _b.y)),
                     __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_b.z, _b.w)) }};
        unsigned long long _dp = _tbuf + (unsigned long long)(_k * 64 + _l) * 16ULL;
        asm volatile("global_store_dwordx4 %0, %1, off glc slc" :: "v"(_dp), "v"(_pk) : "memory");
      }}
    }}
    {bar}
    _Pragma("unroll 1") for (int _t = 0; _t < {T_pad}; ++_t) {{
      const float* _it = _in + _t * {D}; float* _ot = _out + _t * {D};
      _f4 _v[8];
      _Pragma("unroll") for (int _k = 0; _k < 4; ++_k) {{
        int _off = (_k * 64 + _l) * 8;
        _v[_k * 2] = *(const _f4*)(_it + _off);
        _v[_k * 2 + 1] = *(const _f4*)(_it + _off + 4);
      }}
      {peers}
      _Pragma("unroll") for (int _k = 0; _k < 4; ++_k) {{
        int _off = (_k * 64 + _l) * 8;
        *(_f4*)(_ot + _off) = _v[_k * 2];
        *(_f4*)(_ot + _off + 4) = _v[_k * 2 + 1];
      }}
    }}"""
  src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
    typedef unsigned int _u4 __attribute__((ext_vector_type(4)));
    typedef float _f4 __attribute__((ext_vector_type(4)));
    const float* _in = (const float*)(@0@); float* _out = (float*)(@1@);
    unsigned long long _base = *(const unsigned long long*)(@2@);
    int _l = (int)(@3@), _dev = (int)(@4@);
    unsigned long long _st_ptr = _base + (unsigned long long)({state_off_u32} + _dev * 16) * 4ULL;
    unsigned int _ep = 0;
    if (_l == 0) {{ asm volatile("global_load_dword %0, %1, off glc slc\\ns_waitcnt vmcnt(0)" : "=v"(_ep) : "v"(_st_ptr) : "memory"); }}
    _ep = (unsigned int)__builtin_amdgcn_readfirstlane((int)_ep) + 1u;
    unsigned long long _slot_base = _base + (unsigned long long)((_ep & 3u) * {slot_stride_u32}) * 4ULL;
    unsigned long long _my_buf = _slot_base + (unsigned long long)(_dev * {dev_u32}) * 4ULL;
    {body}
    0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  kname = "gfx900_p2p_ar_f32" if T_pad == 1 else f"gfx900_p2p_ar_f32_t{T_pad}"
  return tok_r[0].store(_g9_nat(src, inp[0, 0, 0], out[0, 0, 0], va_p[0], tid, dev_id)).end(tid, bid).sink(
    arg=_nat_ki(kname, (0, 2)))

@functools.cache
def gfx900_p2p_ar_moe_shexp(D:int, ndev:int, wsg_dt:DType, T_pad:int=1) -> UOp:
  # Fused 1-wave64 sg=sigmoid(h.w_sg) + (x_down + shexp*sg) + direct GTT-uncached mailbox FP16-wire allreduce for T_pad in (1, 2, 3)!
  # Streaming per-_t loop for T_pad >= 2 keeps VGPRs ~85 (vs 201!) with ONE single PCIe barrier & overlapped peer reads!
  assert D == 2048 and ndev >= 2 and wsg_dt in (dtypes.float32, dtypes.half) and 1 <= T_pad <= 4
  max_T = 4
  flags_off_u32, slot_stride_u32, state_off_u32 = _p2p_ar_layout(D, ndev, max_T)
  tok_u32 = D // 2
  dev_u32 = max_T * tok_u32
  out = _p(0, (1, T_pad, 1, D), dtypes.float32)
  wsg_pdt = dtypes.uint16 if wsg_dt == dtypes.half else wsg_dt
  xd, sh = _p(1, (1, T_pad, 1, D), dtypes.float32), _p(2, (1, T_pad, D), dtypes.float32)
  h, wsg = _p(3, (1, T_pad, D), dtypes.float32), _p(4, (D,), wsg_pdt)
  va_p = _p(5, (1,), dtypes.uint64)
  bid, tid = UOp.range(1, 0, AxisType.GLOBAL), UOp.range(64, 1, AxisType.LOCAL)
  dev_id = UOp.range(ndev, 10, AxisType.DEVICE).cast(dtypes.int32)
  bar = _p2p_ar_barrier(ndev, flags_off_u32, T_pad * tok_u32 - 1)
  wsg_decl = "const float* _wsg = (const float*)(@3@);" if wsg_dt == dtypes.float32 else "const unsigned short* _wsg = (const unsigned short*)(@3@);"
  if wsg_dt == dtypes.float32:
    wsg_dot = ("_f4 _wa = *(const _f4*)(_wsg + _off), _wb = *(const _f4*)(_wsg + _off + 4); "
               "_dot = __builtin_fmaf(_ha.x, _wa.x, __builtin_fmaf(_ha.y, _wa.y, __builtin_fmaf(_ha.z, _wa.z, __builtin_fmaf(_ha.w, _wa.w, _dot)))); "
               "_dot = __builtin_fmaf(_hb.x, _wb.x, __builtin_fmaf(_hb.y, _wb.y, __builtin_fmaf(_hb.z, _wb.z, __builtin_fmaf(_hb.w, _wb.w, _dot))));")
  else:
    wsg_dot = ("_dot = __builtin_fmaf(_ha.x, (float)__builtin_bit_cast(_Float16, _wsg[_off+0]), _dot); "
               "_dot = __builtin_fmaf(_ha.y, (float)__builtin_bit_cast(_Float16, _wsg[_off+1]), _dot); "
               "_dot = __builtin_fmaf(_ha.z, (float)__builtin_bit_cast(_Float16, _wsg[_off+2]), _dot); "
               "_dot = __builtin_fmaf(_ha.w, (float)__builtin_bit_cast(_Float16, _wsg[_off+3]), _dot); "
               "_dot = __builtin_fmaf(_hb.x, (float)__builtin_bit_cast(_Float16, _wsg[_off+4]), _dot); "
               "_dot = __builtin_fmaf(_hb.y, (float)__builtin_bit_cast(_Float16, _wsg[_off+5]), _dot); "
               "_dot = __builtin_fmaf(_hb.z, (float)__builtin_bit_cast(_Float16, _wsg[_off+6]), _dot); "
               "_dot = __builtin_fmaf(_hb.w, (float)__builtin_bit_cast(_Float16, _wsg[_off+7]), _dot);")
  if T_pad == 1:
    peers = _p2p_ar_read_peers_1tok(ndev, dev_u32, "0")
    body = f"""float _dot = 0.0f;
    _Pragma("unroll") for (int _k = 0; _k < 4; ++_k) {{
      int _off = (_k * 64 + _l) * 8;
      _f4 _ha = *(const _f4*)(_h + _off), _hb = *(const _f4*)(_h + _off + 4);
      {wsg_dot} }}
    _dot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _dot), 0x401f));
    _dot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _dot), 0x201f));
    _dot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _dot), 0x101f));
    _dot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _dot), 0x081f));
    _dot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _dot), 0x041f));
    int _d_hi = __builtin_amdgcn_ds_bpermute(128, __builtin_bit_cast(int, _dot));
    float _dtot = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, _dot + __builtin_bit_cast(float, _d_hi))));
    float _sg = 1.0f / (1.0f + __builtin_amdgcn_exp2f(-_dtot * 1.4426950408889634f));
    _f4 _v[8];
    _Pragma("unroll") for (int _k = 0; _k < 4; ++_k) {{
      int _off = (_k * 64 + _l) * 8;
      _f4 _xa = *(const _f4*)(_xd + _off), _xb = *(const _f4*)(_xd + _off + 4);
      _f4 _sa = *(const _f4*)(_sh + _off), _sb = *(const _f4*)(_sh + _off + 4);
      _f4 _a = (_f4){{ __builtin_fmaf(_sa.x, _sg, _xa.x), __builtin_fmaf(_sa.y, _sg, _xa.y), __builtin_fmaf(_sa.z, _sg, _xa.z), __builtin_fmaf(_sa.w, _sg, _xa.w) }};
      _f4 _b = (_f4){{ __builtin_fmaf(_sb.x, _sg, _xb.x), __builtin_fmaf(_sb.y, _sg, _xb.y), __builtin_fmaf(_sb.z, _sg, _xb.z), __builtin_fmaf(_sb.w, _sg, _xb.w) }};
      _v[_k * 2] = _a; _v[_k * 2 + 1] = _b;
      _u4 _pk = {{ __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_a.x, _a.y)),
                   __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_a.z, _a.w)),
                   __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_b.x, _b.y)),
                   __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_b.z, _b.w)) }};
      unsigned long long _dp = _my_buf + (unsigned long long)(_k * 64 + _l) * 16ULL;
      asm volatile("global_store_dwordx4 %0, %1, off glc slc" :: "v"(_dp), "v"(_pk) : "memory");
    }}
    {bar}
    {peers}
    _Pragma("unroll") for (int _k = 0; _k < 4; ++_k) {{
      int _off = (_k * 64 + _l) * 8;
      *(_f4*)(_out + _off) = _v[_k * 2];
      *(_f4*)(_out + _off + 4) = _v[_k * 2 + 1];
    }}"""
  else:
    peers = _p2p_ar_read_peers_1tok(ndev, dev_u32, f"_t * {tok_u32}")
    body = f"""float _sgs[{T_pad}];
    _Pragma("unroll 1") for (int _t = 0; _t < {T_pad}; ++_t) {{
      const float* _ht = _h + _t * {D}; const float* _xdt = _xd + _t * {D}; const float* _sht = _sh + _t * {D};
      unsigned long long _tbuf = _my_buf + (unsigned long long)(_t * {tok_u32}) * 4ULL;
      float _dot = 0.0f;
      _Pragma("unroll") for (int _k = 0; _k < 4; ++_k) {{
        int _off = (_k * 64 + _l) * 8;
        _f4 _ha = *(const _f4*)(_ht + _off), _hb = *(const _f4*)(_ht + _off + 4);
        {wsg_dot} }}
      _dot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _dot), 0x401f));
      _dot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _dot), 0x201f));
      _dot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _dot), 0x101f));
      _dot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _dot), 0x081f));
      _dot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _dot), 0x041f));
      int _d_hi = __builtin_amdgcn_ds_bpermute(128, __builtin_bit_cast(int, _dot));
      float _dtot = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, _dot + __builtin_bit_cast(float, _d_hi))));
      float _sg = 1.0f / (1.0f + __builtin_amdgcn_exp2f(-_dtot * 1.4426950408889634f));
      _sgs[_t] = _sg;
      _Pragma("unroll") for (int _k = 0; _k < 4; ++_k) {{
        int _off = (_k * 64 + _l) * 8;
        _f4 _xa = *(const _f4*)(_xdt + _off), _xb = *(const _f4*)(_xdt + _off + 4);
        _f4 _sa = *(const _f4*)(_sht + _off), _sb = *(const _f4*)(_sht + _off + 4);
        _f4 _a = (_f4){{ __builtin_fmaf(_sa.x, _sg, _xa.x), __builtin_fmaf(_sa.y, _sg, _xa.y), __builtin_fmaf(_sa.z, _sg, _xa.z), __builtin_fmaf(_sa.w, _sg, _xa.w) }};
        _f4 _b = (_f4){{ __builtin_fmaf(_sb.x, _sg, _xb.x), __builtin_fmaf(_sb.y, _sg, _xb.y), __builtin_fmaf(_sb.z, _sg, _xb.z), __builtin_fmaf(_sb.w, _sg, _xb.w) }};
        _u4 _pk = {{ __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_a.x, _a.y)),
                     __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_a.z, _a.w)),
                     __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_b.x, _b.y)),
                     __builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz(_b.z, _b.w)) }};
        unsigned long long _dp = _tbuf + (unsigned long long)(_k * 64 + _l) * 16ULL;
        asm volatile("global_store_dwordx4 %0, %1, off glc slc" :: "v"(_dp), "v"(_pk) : "memory");
      }}
    }}
    {bar}
    _Pragma("unroll 1") for (int _t = 0; _t < {T_pad}; ++_t) {{
      const float* _xdt = _xd + _t * {D}; const float* _sht = _sh + _t * {D}; float* _ot = _out + _t * {D};
      float _sg = _sgs[_t];
      _f4 _v[8];
      _Pragma("unroll") for (int _k = 0; _k < 4; ++_k) {{
        int _off = (_k * 64 + _l) * 8;
        _f4 _xa = *(const _f4*)(_xdt + _off), _xb = *(const _f4*)(_xdt + _off + 4);
        _f4 _sa = *(const _f4*)(_sht + _off), _sb = *(const _f4*)(_sht + _off + 4);
        _v[_k * 2] = (_f4){{ __builtin_fmaf(_sa.x, _sg, _xa.x), __builtin_fmaf(_sa.y, _sg, _xa.y), __builtin_fmaf(_sa.z, _sg, _xa.z), __builtin_fmaf(_sa.w, _sg, _xa.w) }};
        _v[_k * 2 + 1] = (_f4){{ __builtin_fmaf(_sb.x, _sg, _xb.x), __builtin_fmaf(_sb.y, _sg, _xb.y), __builtin_fmaf(_sb.z, _sg, _xb.z), __builtin_fmaf(_sb.w, _sg, _xb.w) }};
      }}
      {peers}
      _Pragma("unroll") for (int _k = 0; _k < 4; ++_k) {{
        int _off = (_k * 64 + _l) * 8;
        *(_f4*)(_ot + _off) = _v[_k * 2];
        *(_f4*)(_ot + _off + 4) = _v[_k * 2 + 1];
      }}
    }}"""
  src = f"""({{ typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) _h2;
    typedef unsigned int _u4 __attribute__((ext_vector_type(4)));
    typedef float _f4 __attribute__((ext_vector_type(4)));
    const float* _xd = (const float*)(@0@); const float* _sh = (const float*)(@1@);
    const float* _h = (const float*)(@2@); {wsg_decl}
    float* _out = (float*)(@4@); unsigned long long _base = *(const unsigned long long*)(@5@);
    int _l = (int)(@6@), _dev = (int)(@7@);
    unsigned long long _st_ptr = _base + (unsigned long long)({state_off_u32} + _dev * 16) * 4ULL;
    unsigned int _ep = 0;
    if (_l == 0) {{ asm volatile("global_load_dword %0, %1, off glc slc\\ns_waitcnt vmcnt(0)" : "=v"(_ep) : "v"(_st_ptr) : "memory"); }}
    _ep = (unsigned int)__builtin_amdgcn_readfirstlane((int)_ep) + 1u;
    unsigned long long _slot_base = _base + (unsigned long long)((_ep & 3u) * {slot_stride_u32}) * 4ULL;
    unsigned long long _my_buf = _slot_base + (unsigned long long)(_dev * {dev_u32}) * 4ULL;
    {body}
    0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  kname = "gfx900_p2p_ar_moe_shexp" if T_pad == 1 else f"gfx900_p2p_ar_moe_shexp_t{T_pad}"
  return tok_r[0].store(_g9_nat(src, xd[0, 0, 0, 0], sh[0, 0, 0], h[0, 0, 0], wsg[0], out[0, 0, 0, 0], va_p[0], tid, dev_id)).end(tid, bid).sink(
    arg=_nat_ki(kname, (0, 5)))

def q8_p2p_row_bytes(D:int) -> int:
  assert D >= 64 and D % 64 == 0
  nb = D // 64
  return D + ((2 * nb + 15) // 16) * 16

def _q8_p2p_ptr_ty(dt:DType, *, const:bool=True) -> str:
  base = "float*" if dt == dtypes.float32 else "unsigned short*"
  return f"const {base}" if const else base

def _q8_p2p_ld_c(ptr:str, idx:str, dt:DType) -> str:
  if dt == dtypes.float32: return f"{ptr}[{idx}]"
  if dt == dtypes.half: return f"(float)__builtin_bit_cast(_Float16, {ptr}[{idx}])"
  return f"__builtin_bit_cast(float, ((unsigned int){ptr}[{idx}]) << 16)"

def _q8_p2p_st_c(ptr:str, idx:str, val:str, dt:DType) -> str:
  if dt == dtypes.float32: return f"{ptr}[{idx}] = {val};"
  if dt == dtypes.half: return f"{ptr}[{idx}] = __builtin_bit_cast(unsigned short, (_Float16)({val}));"
  return f"{{ unsigned int _u = __builtin_bit_cast(unsigned int, (float)({val})); {ptr}[{idx}] = (unsigned short)((_u + 0x7fffu + ((_u >> 16) & 1u)) >> 16); }}"

def _q8_p2p_quant_store_c(val:str, q_dst:str, row_off:str, blk:str, lane:str, D:int) -> str:
  return f"""float _am = __builtin_fabsf({val});
      _am = __builtin_fmaxf(_am, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _am), 0x401f)));
      _am = __builtin_fmaxf(_am, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _am), 0x201f)));
      _am = __builtin_fmaxf(_am, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _am), 0x101f)));
      _am = __builtin_fmaxf(_am, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _am), 0x081f)));
      _am = __builtin_fmaxf(_am, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _am), 0x041f)));
      int _am_hi = __builtin_amdgcn_ds_bpermute(128, __builtin_bit_cast(int, _am));
      _am = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, __builtin_fmaxf(_am, __builtin_bit_cast(float, _am_hi)))));
      float _sc_raw = _am * (1.0f / 127.0f);
      if (_sc_raw > 65504.0f) _sc_raw = 65504.0f;
      _Float16 _sc_h = (_Float16)_sc_raw;
      float _sc_eff = (float)_sc_h;
      float _inv = (_sc_eff > 0.0f) ? (1.0f / _sc_eff) : 0.0f;
      int _qi = (int)__builtin_rintf(({val}) * _inv);
      if (_qi > 127) _qi = 127;
      if (_qi < -127) _qi = -127;
      int _qb = _qi & 0xFF;
      int _la = ({lane} & 15) << 4;
      int _b0 = __builtin_amdgcn_ds_bpermute(_la, _qb);
      int _b1 = __builtin_amdgcn_ds_bpermute(_la + 4, _qb);
      int _b2 = __builtin_amdgcn_ds_bpermute(_la + 8, _qb);
      int _b3 = __builtin_amdgcn_ds_bpermute(_la + 12, _qb);
      if ({lane} < 16) {{
        unsigned int _pk = (unsigned int)_b0 | ((unsigned int)_b1 << 8) | ((unsigned int)_b2 << 16) | ((unsigned int)_b3 << 24);
        ((unsigned int*)({q_dst} + {row_off} + {blk} * 64))[{lane}] = _pk;
      }}
      if ({lane} == 0) {{
        ((unsigned short*)({q_dst} + {row_off} + {D}))[{blk}] = __builtin_bit_cast(unsigned short, _sc_h);
      }}"""

def _q8_p2p_dequant_c(q_src:str, row_off:str, blk:str, lane:str, D:int) -> str:
  return f"""signed char _q = ((const signed char*)({q_src} + {row_off} + {blk} * 64))[{lane}];
      unsigned short _su = ((const unsigned short*)({q_src} + {row_off} + {D}))[{blk}];
      float _dq = (float)_q * (float)__builtin_bit_cast(_Float16, _su);"""

@functools.cache
def gfx900_shexp_gate(M_pad:int, D:int, h_dt:DType, w_dt:DType, *, native_dt:bool=True) -> UOp:
  # Vega 10 4-wave/token fused shared-expert sigmoid gate: sg[m] = sigmoid(dot(h[m], w_sg)).
  assert M_pad >= 1 and D >= 256 and D % 256 == 0
  assert h_dt in (dtypes.float32, dtypes.bfloat16, dtypes.half) and w_dt in (dtypes.float32, dtypes.bfloat16, dtypes.half)
  out = _p(0, (1, M_pad, 1), dtypes.float32)
  h = _p(1, (1, M_pad, D), h_dt if native_dt else (dtypes.uint16 if h_dt in (dtypes.bfloat16, dtypes.half) else dtypes.float32))
  w = _p(2, (D,), w_dt if native_dt else (dtypes.uint16 if w_dt in (dtypes.bfloat16, dtypes.half) else dtypes.float32))
  vt_v = _v(3, "valid_tokens")
  bid, tid = UOp.range(M_pad, 0, AxisType.GLOBAL), UOp.range(256, 1, AxisType.LOCAL)
  h_t, w_t = _q8_p2p_ptr_ty(h_dt), _q8_p2p_ptr_ty(w_dt)
  def _ld8(ptr_e:str, dt:DType, pfx:str) -> str:
    if dt == dtypes.float32:
      return f"_f4 {pfx}a = *(const _f4*)({ptr_e}), {pfx}b = *(const _f4*)(({ptr_e}) + 4); float {pfx}[8] = {{{pfx}a.x,{pfx}a.y,{pfx}a.z,{pfx}a.w,{pfx}b.x,{pfx}b.y,{pfx}b.z,{pfx}b.w}};"
    if dt == dtypes.half:
      return f"""_h8 {pfx}u = *(const _h8*)({ptr_e});
        float {pfx}[8] = {{(float){pfx}u[0],(float){pfx}u[1],(float){pfx}u[2],(float){pfx}u[3],(float){pfx}u[4],(float){pfx}u[5],(float){pfx}u[6],(float){pfx}u[7]}};"""
    return f"""_u4 {pfx}u = *(const _u4*)({ptr_e});
        unsigned int {pfx}a[4] = {{{pfx}u.x, {pfx}u.y, {pfx}u.z, {pfx}u.w}};
        float {pfx}[8] = {{__builtin_bit_cast(float, ({pfx}a[0] & 0xffffu) << 16), __builtin_bit_cast(float, {pfx}a[0] & 0xffff0000u),
          __builtin_bit_cast(float, ({pfx}a[1] & 0xffffu) << 16), __builtin_bit_cast(float, {pfx}a[1] & 0xffff0000u),
          __builtin_bit_cast(float, ({pfx}a[2] & 0xffffu) << 16), __builtin_bit_cast(float, {pfx}a[2] & 0xffff0000u),
          __builtin_bit_cast(float, ({pfx}a[3] & 0xffffu) << 16), __builtin_bit_cast(float, {pfx}a[3] & 0xffff0000u)}};"""
  if D % 2048 == 0:
    n_it = D // 2048
    dot_loop = f"""_Pragma("unroll") for (int _it = 0; _it < {n_it}; ++_it) {{
        int _off = _it * 2048 + _tid * 8;
        {_ld8("_hr + _off", h_dt, "_hv")}
        {_ld8("_w + _off", w_dt, "_wv")}
        _Pragma("unroll") for (int _k = 0; _k < 8; ++_k) _dot = __builtin_fmaf(_hv[_k], _wv[_k], _dot); }}"""
  else:
    dot_loop = f"""for (int _off = _tid; _off < {D}; _off += 256) {{
        _dot = __builtin_fmaf({_q8_p2p_ld_c("_hr", "_off", h_dt)}, {_q8_p2p_ld_c("_w", "_off", w_dt)}, _dot); }}"""
  src = f"""({{ typedef _Float16 _h8 __attribute__((ext_vector_type(8)));
    typedef unsigned int _u4 __attribute__((ext_vector_type(4)));
    typedef float _f4 __attribute__((ext_vector_type(4)));
    float* _out = (float*)(@0@); {h_t} _h = ({h_t})(@1@); {w_t} _w = ({w_t})(@2@);
    int _bid = (int)(@3@), _tid = (int)(@4@), _vtok = (int)(@5@);
    if (_vtok > {M_pad}) _vtok = {M_pad};
    __attribute__((shared)) float _sw[4];
    if (_bid < _vtok) {{
      {h_t} _hr = _h + (long long)_bid * {D};
      float _dot = 0.0f;
      {dot_loop}
      _dot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _dot), 0x401f));
      _dot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _dot), 0x201f));
      _dot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _dot), 0x101f));
      _dot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _dot), 0x081f));
      _dot += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, _dot), 0x041f));
      int _hi = __builtin_amdgcn_ds_bpermute(128, __builtin_bit_cast(int, _dot));
      if ((_tid & 63) == 0) _sw[_tid >> 6] = _dot + __builtin_bit_cast(float, _hi);
      __builtin_amdgcn_s_barrier();
      if (_tid == 0) {{
        float _s = _sw[0] + _sw[1] + _sw[2] + _sw[3];
        _out[_bid] = 1.0f / (1.0f + __builtin_amdgcn_exp2f(-_s * 1.4426950408889634f));
      }}
    }} else if (_tid == 0) {{
      _out[_bid] = 0.0f;
    }}
    0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  dt_tags = tuple(UOp.const(0.0, dt) for dt in (dtypes.half, dtypes.bfloat16) if dt in (h.dtype, w.dtype))
  return tok_r[0].store(_g9_nat(src, out[0, 0, 0], h[0, 0, 0], w[0], bid, tid, vt_v, *dt_tags)).end(tid, bid).sink(
    arg=_nat_ki(f"gfx900_shexp_gate_{h_dt.name}_{w_dt.name}", (0,)))

@functools.cache
def gfx900_q8_p2p_pack(T_pad:int, s_in:int, s_glob:int, T_c:int, D:int, in_dt:DType, *,
                       has_shexp:bool=False, sh_dt:DType=dtypes.float32, native_dt:bool=True) -> UOp:
  # Vega 10 Block-64 Q8 P2P Ring pack (4 waves/WG = 4 blocks/WG, 0 LDS, coalesced 64B stores), optional fused + shexp*sg.
  assert T_c >= 1 and s_in >= 0 and s_in + T_c <= T_pad and D >= 64 and D % 64 == 0
  assert in_dt in (dtypes.float32, dtypes.bfloat16, dtypes.half) and sh_dt in (dtypes.float32, dtypes.bfloat16, dtypes.half)
  row_bytes, nb = q8_p2p_row_bytes(D), D // 64
  n_blks, n_wg = T_c * nb, (T_c * nb + 3) // 4
  q_out = _p(0, (T_c * row_bytes,), dtypes.uint8)
  x = _p(1, (1, T_pad, D), in_dt if native_dt else (dtypes.uint16 if in_dt in (dtypes.bfloat16, dtypes.half) else dtypes.float32))
  if has_shexp:
    sh = _p(2, (1, T_pad, D), sh_dt if native_dt else (dtypes.uint16 if sh_dt in (dtypes.bfloat16, dtypes.half) else dtypes.float32))
    sg = _p(3, (1, T_pad, 1), dtypes.float32)
    vt_v = _v(4, "valid_tokens")
    sh_decl = f"{_q8_p2p_ptr_ty(sh_dt)} _sh = ({_q8_p2p_ptr_ty(sh_dt)})(@2@); const float* _sg = (const float*)(@3@);"
    sh_fma = f"_v = __builtin_fmaf({_q8_p2p_ld_c('_sh', '_in_idx', sh_dt)}, _sg[{s_in} + _row], _v);"
    ctl_c = "int _bid = (int)(@4@), _tid = (int)(@5@), _vtok = (int)(@6@);"
    cargs: tuple[UOp, ...] = (q_out[0], x[0, 0, 0], sh[0, 0, 0], sg[0, 0, 0])
    dt_set = (x.dtype, sh.dtype)
  else:
    vt_v = _v(2, "valid_tokens")
    sh_decl, sh_fma = "", ""
    ctl_c = "int _bid = (int)(@2@), _tid = (int)(@3@), _vtok = (int)(@4@);"
    cargs = (q_out[0], x[0, 0, 0])
    dt_set = (x.dtype,)
  bid, tid = UOp.range(n_wg, 0, AxisType.GLOBAL), UOp.range(256, 1, AxisType.LOCAL)
  x_t = _q8_p2p_ptr_ty(in_dt)
  src = f"""({{ unsigned char* _q_out = (unsigned char*)(@0@); {x_t} _x = ({x_t})(@1@);
    {sh_decl}
    {ctl_c}
    int _b_idx = _bid * 4 + (_tid >> 6), _lane = _tid & 63;
    if (_b_idx < {n_blks}) {{
      int _row = _b_idx / {nb}, _blk = _b_idx % {nb};
      if ({s_glob} + _row < _vtok) {{
        long long _in_idx = (long long)({s_in} + _row) * {D} + _blk * 64 + _lane;
        float _v = {_q8_p2p_ld_c("_x", "_in_idx", in_dt)};
        {sh_fma}
        long long _row_off = (long long)_row * {row_bytes};
        {_q8_p2p_quant_store_c("_v", "_q_out", "_row_off", "_blk", "_lane", D)}
      }}
    }}
    0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  dt_tags = tuple(UOp.const(0.0, dt) for dt in (dtypes.half, dtypes.bfloat16) if dt in dt_set)
  return tok_r[0].store(_g9_nat(src, *cargs, bid, tid, vt_v, *dt_tags)).end(tid, bid).sink(
    arg=_nat_ki(f"gfx900_q8_p2p_pack_{in_dt.name}_sh{int(has_shexp)}", (0,)))

@functools.cache
def gfx900_q8_p2p_add_pack(T_pad:int, s:int, T_c:int, D:int, in_dt:DType, *,
                           has_shexp:bool=False, sh_dt:DType=dtypes.float32, native_dt:bool=True) -> UOp:
  # Vega 10 Block-64 Q8 P2P Ring mid-hop: dequant(q_in) + local_x (+ shexp*sg) -> requant(q_out), 0 LDS.
  assert T_c >= 1 and s >= 0 and s + T_c <= T_pad and D >= 64 and D % 64 == 0
  assert in_dt in (dtypes.float32, dtypes.bfloat16, dtypes.half) and sh_dt in (dtypes.float32, dtypes.bfloat16, dtypes.half)
  row_bytes, nb = q8_p2p_row_bytes(D), D // 64
  n_blks, n_wg = T_c * nb, (T_c * nb + 3) // 4
  q_out = _p(0, (T_c * row_bytes,), dtypes.uint8)
  q_in = _p(1, (T_c * row_bytes,), dtypes.uint8)
  x = _p(2, (1, T_pad, D), in_dt if native_dt else (dtypes.uint16 if in_dt in (dtypes.bfloat16, dtypes.half) else dtypes.float32))
  if has_shexp:
    sh = _p(3, (1, T_pad, D), sh_dt if native_dt else (dtypes.uint16 if sh_dt in (dtypes.bfloat16, dtypes.half) else dtypes.float32))
    sg = _p(4, (1, T_pad, 1), dtypes.float32)
    vt_v = _v(5, "valid_tokens")
    sh_decl = f"{_q8_p2p_ptr_ty(sh_dt)} _sh = ({_q8_p2p_ptr_ty(sh_dt)})(@3@); const float* _sg = (const float*)(@4@);"
    sh_fma = f"_v = __builtin_fmaf({_q8_p2p_ld_c('_sh', '_in_idx', sh_dt)}, _sg[{s} + _row], _v);"
    ctl_c = "int _bid = (int)(@5@), _tid = (int)(@6@), _vtok = (int)(@7@);"
    cargs: tuple[UOp, ...] = (q_out[0], q_in[0], x[0, 0, 0], sh[0, 0, 0], sg[0, 0, 0])
    dt_set = (x.dtype, sh.dtype)
  else:
    vt_v = _v(3, "valid_tokens")
    sh_decl, sh_fma = "", ""
    ctl_c = "int _bid = (int)(@3@), _tid = (int)(@4@), _vtok = (int)(@5@);"
    cargs = (q_out[0], q_in[0], x[0, 0, 0])
    dt_set = (x.dtype,)
  bid, tid = UOp.range(n_wg, 0, AxisType.GLOBAL), UOp.range(256, 1, AxisType.LOCAL)
  x_t = _q8_p2p_ptr_ty(in_dt)
  src = f"""({{ unsigned char* _q_out = (unsigned char*)(@0@); const unsigned char* _q_in = (const unsigned char*)(@1@);
    {x_t} _x = ({x_t})(@2@);
    {sh_decl}
    {ctl_c}
    int _b_idx = _bid * 4 + (_tid >> 6), _lane = _tid & 63;
    if (_b_idx < {n_blks}) {{
      int _row = _b_idx / {nb}, _blk = _b_idx % {nb};
      if ({s} + _row < _vtok) {{
        long long _row_off = (long long)_row * {row_bytes};
        {_q8_p2p_dequant_c("_q_in", "_row_off", "_blk", "_lane", D)}
        long long _in_idx = (long long)({s} + _row) * {D} + _blk * 64 + _lane;
        float _v = _dq + {_q8_p2p_ld_c("_x", "_in_idx", in_dt)};
        {sh_fma}
        {_q8_p2p_quant_store_c("_v", "_q_out", "_row_off", "_blk", "_lane", D)}
      }}
    }}
    0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  dt_tags = tuple(UOp.const(0.0, dt) for dt in (dtypes.half, dtypes.bfloat16) if dt in dt_set)
  return tok_r[0].store(_g9_nat(src, *cargs, bid, tid, vt_v, *dt_tags)).end(tid, bid).sink(
    arg=_nat_ki(f"gfx900_q8_p2p_add_pack_{in_dt.name}_sh{int(has_shexp)}", (0,)))

@functools.cache
def gfx900_q8_p2p_add_unpack(T_pad:int, s:int, T_c:int, T_loc:int, D:int, in_dt:DType, out_dt:DType, *,
                             has_shexp:bool=False, sh_dt:DType=dtypes.float32, native_dt:bool=True) -> UOp:
  # Vega 10 Block-64 Q8 P2P Ring final hop: dequant(q_in) + local_x (+ shexp*sg) -> out_dt (1, T_loc, D) with clean zero padding.
  assert 1 <= T_c <= T_loc and s >= 0 and s + T_c <= T_pad and D >= 64 and D % 64 == 0
  assert in_dt in (dtypes.float32, dtypes.bfloat16, dtypes.half) and out_dt in (dtypes.float32, dtypes.bfloat16, dtypes.half)
  assert sh_dt in (dtypes.float32, dtypes.bfloat16, dtypes.half)
  row_bytes, nb = q8_p2p_row_bytes(D), D // 64
  n_blks, n_wg = T_loc * nb, (T_loc * nb + 3) // 4
  out = _p(0, (1, T_loc, D), out_dt)
  q_in = _p(1, (T_c * row_bytes,), dtypes.uint8)
  x = _p(2, (1, T_pad, D), in_dt if native_dt else (dtypes.uint16 if in_dt in (dtypes.bfloat16, dtypes.half) else dtypes.float32))
  if has_shexp:
    sh = _p(3, (1, T_pad, D), sh_dt if native_dt else (dtypes.uint16 if sh_dt in (dtypes.bfloat16, dtypes.half) else dtypes.float32))
    sg = _p(4, (1, T_pad, 1), dtypes.float32)
    vt_v = _v(5, "valid_tokens")
    sh_decl = f"{_q8_p2p_ptr_ty(sh_dt)} _sh = ({_q8_p2p_ptr_ty(sh_dt)})(@3@); const float* _sg = (const float*)(@4@);"
    sh_fma = f"_v = __builtin_fmaf({_q8_p2p_ld_c('_sh', '_in_idx', sh_dt)}, _sg[{s} + _row], _v);"
    ctl_c = "int _bid = (int)(@5@), _tid = (int)(@6@), _vtok = (int)(@7@);"
    cargs: tuple[UOp, ...] = (out[0, 0, 0], q_in[0], x[0, 0, 0], sh[0, 0, 0], sg[0, 0, 0])
    dt_set = (out.dtype, x.dtype, sh.dtype)
  else:
    vt_v = _v(3, "valid_tokens")
    sh_decl, sh_fma = "", ""
    ctl_c = "int _bid = (int)(@3@), _tid = (int)(@4@), _vtok = (int)(@5@);"
    cargs = (out[0, 0, 0], q_in[0], x[0, 0, 0])
    dt_set = (out.dtype, x.dtype)
  bid, tid = UOp.range(n_wg, 0, AxisType.GLOBAL), UOp.range(256, 1, AxisType.LOCAL)
  o_t, x_t = _q8_p2p_ptr_ty(out_dt, const=False), _q8_p2p_ptr_ty(in_dt)
  src = f"""({{ {o_t} _out = ({o_t})(@0@); const unsigned char* _q_in = (const unsigned char*)(@1@);
    {x_t} _x = ({x_t})(@2@);
    {sh_decl}
    {ctl_c}
    int _b_idx = _bid * 4 + (_tid >> 6), _lane = _tid & 63;
    if (_b_idx < {n_blks}) {{
      int _row = _b_idx / {nb}, _blk = _b_idx % {nb};
      long long _out_idx = (long long)_row * {D} + _blk * 64 + _lane;
      if (_row < {T_c} && ({s} + _row) < _vtok) {{
        long long _row_off = (long long)_row * {row_bytes};
        {_q8_p2p_dequant_c("_q_in", "_row_off", "_blk", "_lane", D)}
        long long _in_idx = (long long)({s} + _row) * {D} + _blk * 64 + _lane;
        float _v = _dq + {_q8_p2p_ld_c("_x", "_in_idx", in_dt)};
        {sh_fma}
        {_q8_p2p_st_c("_out", "_out_idx", "_v", out_dt)}
      }} else {{
        {_q8_p2p_st_c("_out", "_out_idx", "0.0f", out_dt)}
      }}
    }}
    0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  dt_tags = tuple(UOp.const(0.0, dt) for dt in (dtypes.half, dtypes.bfloat16) if dt in dt_set)
  return tok_r[0].store(_g9_nat(src, *cargs, bid, tid, vt_v, *dt_tags)).end(tid, bid).sink(
    arg=_nat_ki(f"gfx900_q8_p2p_add_unpack_{in_dt.name}_{out_dt.name}_sh{int(has_shexp)}", (0,)))

@functools.cache
def gfx900_q8_p2p_unpack_cat(T_pad:int, chunk_tcs:tuple[int, ...], D:int, out_dt:DType, *, native_dt:bool=True) -> UOp:
  # Vega 10 Block-64 Q8 P2P Ring AllGather fused unpack + concat into contiguous (1, T_pad, D) in 1 kernel launch.
  assert len(chunk_tcs) >= 1 and all(tc > 0 for tc in chunk_tcs) and sum(chunk_tcs) == T_pad and D >= 64 and D % 64 == 0
  assert out_dt in (dtypes.float32, dtypes.bfloat16, dtypes.half)
  row_bytes, nb = q8_p2p_row_bytes(D), D // 64
  n_blks, n_wg = T_pad * nb, (T_pad * nb + 3) // 4
  nc = len(chunk_tcs)
  out = _p(0, (1, T_pad, D), out_dt)
  qs = tuple(_p(1 + k, (tc * row_bytes,), dtypes.uint8) for k, tc in enumerate(chunk_tcs))
  vt_v = _v(1 + nc, "valid_tokens")
  bid, tid = UOp.range(n_wg, 0, AxisType.GLOBAL), UOp.range(256, 1, AxisType.LOCAL)
  o_t = _q8_p2p_ptr_ty(out_dt, const=False)
  q_decls = " ".join(f"const unsigned char* _q{k} = (const unsigned char*)(@{1 + k}@);" for k in range(nc))
  sel_lines = ["const unsigned char* _qp = _q0; int _lr = _m;"]
  acc = chunk_tcs[0]
  for k in range(1, nc):
    sel_lines.append(f"if (_m >= {acc}) {{ _qp = _q{k}; _lr = _m - {acc}; }}")
    acc += chunk_tcs[k]
  sel_c = " ".join(sel_lines)
  src = f"""({{ {o_t} _out = ({o_t})(@0@); {q_decls}
    int _bid = (int)(@{1 + nc}@), _tid = (int)(@{2 + nc}@), _vtok = (int)(@{3 + nc}@);
    int _b_idx = _bid * 4 + (_tid >> 6), _lane = _tid & 63;
    if (_b_idx < {n_blks}) {{
      int _m = _b_idx / {nb}, _blk = _b_idx % {nb};
      long long _out_idx = (long long)_m * {D} + _blk * 64 + _lane;
      if (_m < _vtok) {{
        {sel_c}
        long long _row_off = (long long)_lr * {row_bytes};
        {_q8_p2p_dequant_c("_qp", "_row_off", "_blk", "_lane", D)}
        {_q8_p2p_st_c("_out", "_out_idx", "_dq", out_dt)}
      }} else {{
        {_q8_p2p_st_c("_out", "_out_idx", "0.0f", out_dt)}
      }}
    }}
    0; }})"""
  tok_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  dt_tags = tuple(UOp.const(0.0, dt) for dt in (dtypes.half, dtypes.bfloat16) if dt == out.dtype)
  return tok_r[0].store(_g9_nat(src, out[0, 0, 0], *(q[0] for q in qs), bid, tid, vt_v, *dt_tags)).end(tid, bid).sink(
    arg=_nat_ki(f"gfx900_q8_p2p_unpack_cat_n{nc}_{out_dt.name}", (0,)))
