from __future__ import annotations
import array, functools, math
from typing import Callable, Sequence
from tinygrad import Device, Tensor, TinyJit, UOp, dtypes
from tinygrad.device import Buffer, BufferSpec, MultiBuffer
from tinygrad.dtype import DType
from tinygrad.helpers import Context, ContextVar, getenv, prod, round_up, unwrap
GFX900_QSA_SEL_GROUP = ContextVar("GFX900_QSA_SEL_GROUP", 4)
GFX900_B2B_SEQ_PAR_MHC = ContextVar("GFX900_B2B_SEQ_PAR_MHC", 1)
GFX900_B2B_Q8_P2P = ContextVar("GFX900_B2B_Q8_P2P", 1)
MTP_DRAFT_VOCAB = ContextVar("MTP_DRAFT_VOCAB", -1)
from tinygrad.llm import ops
from tinygrad.llm.gguf import GGUFPackedTable, find_packed
from tinygrad.llm.kv_pool import KVCacheSliceSpec, PageManager
from tinygrad.llm.lora import apply_embd_lora, apply_lora
from tinygrad.llm.mmproj import compute_mrope_table
from tinygrad.llm.runner import BatchMTPBundle, LLMRunner, MTPBundle, _tensor_buffers, _copy_host_to_bufs
from tinygrad.codegen.multi import multi_pm
from tinygrad.uop.ops import Ops, graph_rewrite
from slopkernels.models import kernels as K
from slopkernels.models.helpers import B2B_MAX_CS, KV_Q8, PAGED_KV, TOPK_SAMPLE, apply_lora_fast, embed, make_lin, packed_weights, prefill_sizes, sample, sample_batch

def _effect_dep(t:Tensor) -> UOp:
  u = t.uop
  while u.op not in (Ops.AFTER, Ops.CALL) and len(u.src) >= 1 and u.op in (Ops.RESHAPE, Ops.COPY, Ops.BITCAST, Ops.MULTI):
    u = u.src[0]
  return u.src[1] if (u.op is Ops.AFTER and len(u.src) >= 2 and u.src[1].op is Ops.CALL) else t.uop
from slopkernels.models.qwen4 import kernels as QK
from slopkernels.specs.ops import rmsnorm, rope_freqs
from slopkernels.specs.qwen4 import Qwen4Config, ple_hash_ids

def _peel_map(t:Tensor, expected_axis:int) -> tuple[UOp, UOp]:
  u = t.uop
  if u.op is Ops.MAP and u.arg == (expected_axis,): return u.src[0], u.src[1]
  u2 = graph_rewrite(u, multi_pm)
  assert u2.op is Ops.MAP and u2.arg == (expected_axis,), f"expected MAP(axis={expected_axis}), got {u2.op} {u2.arg}"
  return u2.src[0], u2.src[1]

def _seq_par_t_loc(T_pad:int, ndev:int) -> int:
  return round_up((T_pad + ndev - 1) // ndev, 16)

def _shard_sp(t:Tensor, T_pad:int, T_loc:int) -> Tensor:
  """Slice a replicated (1, T_pad, *tail) tensor locally onto axis=1 (1, ndev*T_loc, *tail) with 0 P2P copies."""
  d_t = t.device
  assert isinstance(d_t, tuple) and t.uop.axis is None
  nd = len(d_t)
  tail_sh = tuple(int(s) for s in t.shape[2:])
  tail = tuple((0, s) for s in tail_sh)
  t_c = t.contiguous().uop
  chunks = []
  for i in range(nd):
    s, e = min(i * T_loc, T_pad), min((i + 1) * T_loc, T_pad)
    if s == e:
      c = UOp.const(0, t.dtype).expand((1, T_loc, *tail_sh)).copy_to_device(d_t[i]).contiguous()
    else:
      c = t_c.mselect(i).shrink(((0, 1), (s, e), *tail))
      if e - s < T_loc: c = c.pad(((0, 0), (0, T_loc - (e - s)), *((0, 0) for _ in tail_sh)))
      c = c.contiguous()
    chunks.append(c)
  return Tensor(UOp.mstack(*chunks).unshard((1,), UOp.device_range_src(d_t)))

def _ensure_buf(t:Tensor) -> Tensor:
  return t if t.uop.has_buffer_identity(after_ok=True) else t.contiguous()

def _use_q8_p2p(dev, D:int) -> bool:
  return (isinstance(dev, tuple) and len(dev) >= 2 and D >= 64 and D % 64 == 0
          and bool(GFX900_B2B_Q8_P2P.value) and ops.amd_target(dev) == (9, 0, 0))

def _reduce_scatter_sp(y_part:Tensor, T_pad:int, T_loc:int, *,
                       shexp_loc:Tensor|None=None, sg:Tensor|None=None, vt:int|UOp|None=None) -> Tensor:
  """Ring Reduce-Scatter from (ndev, 1, T_pad, D) axis=0 -> (1, ndev*T_loc, D) axis=1 with 0 extra padded bytes.
  On gfx900 with GFX900_B2B_Q8_P2P=1, compresses each hop to Block-64 Q8 (1.03125 B/elem) and fuses + shexp_loc*sg."""
  dev = y_part.device
  assert isinstance(dev, tuple) and y_part.uop.axis == 0
  nd, D = len(dev), int(y_part.shape[-1])
  has_sh = shexp_loc is not None and sg is not None
  if (_use_q8_p2p(dev, D) and y_part.dtype in (dtypes.float32, dtypes.half, dtypes.bfloat16)
      and (not has_sh or (shexp_loc.dtype in (dtypes.float32, dtypes.half, dtypes.bfloat16) and sg.dtype == dtypes.float32))):
    row_bytes = K.q8_p2p_row_bytes(D)
    y_loc, rng = _peel_map(_ensure_buf(y_part), 0)
    y_buf = y_loc.reshape((1, T_pad, D))
    if has_sh:
      assert shexp_loc is not None and sg is not None
      sh_loc, _ = _peel_map(_ensure_buf(shexp_loc), 0)
      sh_buf = sh_loc.reshape((1, T_pad, D))
      sg_u = _ensure_buf(sg).uop
      sh_dt = shexp_loc.dtype
    else:
      sh_buf = sg_u = None
      sh_dt = dtypes.float32
    vt_arg: int | UOp = T_pad if vt is None else vt
    reduced_chunks = []
    for i in range(nd):
      s, e = min(i * T_loc, T_pad), min((i + 1) * T_loc, T_pad)
      if s == e:
        reduced = UOp.const(0.0, dtypes.half).expand((1, T_loc, D)).copy_to_device(dev[i]).contiguous()
      else:
        T_c = e - s
        src0 = (i + 1) % nd
        k_pk = K.gfx900_q8_p2p_pack(T_pad, s, s, T_c, D, y_part.dtype, has_shexp=has_sh, sh_dt=sh_dt)
        sh_a0 = (sh_buf.mselect(src0), sg_u.mselect(src0)) if (has_sh and sh_buf is not None and sg_u is not None) else ()
        (q_cur,) = ops.run_uop(k_pk, (UOp.alloc((T_c * row_bytes,), dtypes.uint8, device=dev[src0]),),
                               y_buf.mselect(src0), *sh_a0, vt_arg)
        for step in range(nd - 1):
          dst = (i + step + 2) % nd
          q_cp = q_cur.uop.copy_to_device(dev[dst])
          sh_ad = (sh_buf.mselect(dst), sg_u.mselect(dst)) if (has_sh and sh_buf is not None and sg_u is not None) else ()
          if step < nd - 2:
            k_ap = K.gfx900_q8_p2p_add_pack(T_pad, s, T_c, D, y_part.dtype, has_shexp=has_sh, sh_dt=sh_dt)
            (q_cur,) = ops.run_uop(k_ap, (UOp.alloc((T_c * row_bytes,), dtypes.uint8, device=dev[dst]),),
                                   q_cp, y_buf.mselect(dst), *sh_ad, vt_arg)
          else:
            k_au = K.gfx900_q8_p2p_add_unpack(T_pad, s, T_c, T_loc, D, y_part.dtype, dtypes.half, has_shexp=has_sh, sh_dt=sh_dt)
            (r_t,) = ops.run_uop(k_au, (UOp.alloc((1, T_loc, D), dtypes.half, device=dev[dst]),),
                                 q_cp, y_buf.mselect(dst), *sh_ad, vt_arg)
            reduced = r_t.uop
      reduced_chunks.append(reduced)
    return Tensor(UOp.mstack(*reduced_chunks).unshard((1,), (rng,)))
  if has_sh:
    assert shexp_loc is not None and sg is not None
    y_part = y_part + shexp_loc * sg.unsqueeze(0)
  local, rng = _peel_map(y_part.half().contiguous(), 0)
  buf = local.reshape((1, T_pad, D)).contiguous()
  reduced_chunks = []
  for i in range(nd):
    s, e = min(i * T_loc, T_pad), min((i + 1) * T_loc, T_pad)
    if s == e:
      reduced = UOp.const(0.0, dtypes.half).expand((1, T_loc, D)).copy_to_device(dev[i]).contiguous()
    else:
      chunk = reduced = buf.shrink(((0, 1), (s, e), (0, D)))
      for step in range(nd - 1):
        src_d, dst_d = (i + step + 1) % nd, (i + step + 2) % nd
        cp = (reduced.mselect(src_d) if isinstance(reduced.device, tuple) else reduced).copy_to_device(dev[dst_d])
        reduced = cp.alu(Ops.ADD, chunk.mselect(dst_d))
      if e - s < T_loc: reduced = reduced.pad(((0, 0), (0, T_loc - (e - s)), (0, 0)))
      reduced = reduced.contiguous()
    reduced_chunks.append(reduced)
  return Tensor(UOp.mstack(*reduced_chunks).unshard((1,), (rng,)))

def _allgather_sp(h_sp:Tensor, T_pad:int, T_loc:int, *, vt:int|UOp|None=None) -> Tensor:
  """Ring AllGather from (1, ndev*T_loc, *tail) axis=1 -> replicated (1, T_pad, *tail) with 0 extra padded bytes.
  On gfx900 with GFX900_B2B_Q8_P2P=1 (3D tensors with D%64==0), compresses hops to Block-64 Q8 + fused unpack_cat."""
  dev = h_sp.device
  assert isinstance(dev, tuple) and h_sp.uop.axis == 1
  nd = len(dev)
  if h_sp.ndim == 3 and _use_q8_p2p(dev, int(h_sp.shape[-1])) and h_sp.dtype in (dtypes.float32, dtypes.half, dtypes.bfloat16):
    local, _ = _peel_map(_ensure_buf(h_sp), 1)
    D = int(h_sp.shape[-1])
    row_bytes = K.q8_p2p_row_bytes(D)
    vt_arg: int | UOp = T_pad if vt is None else vt
    active: list[tuple[int, int]] = []
    chains: list[list[UOp]] = []
    for i in range(nd):
      s, e = min(i * T_loc, T_pad), min((i + 1) * T_loc, T_pad)
      if s == e: continue
      T_c = e - s
      active.append((i, T_c))
      k_pk = K.gfx900_q8_p2p_pack(T_loc, 0, s, T_c, D, h_sp.dtype)
      (q0,) = ops.run_uop(k_pk, (UOp.alloc((T_c * row_bytes,), dtypes.uint8, device=dev[i]),), local.mselect(i), vt_arg)
      rc = q0.uop
      chain = [rc]
      for step in range(1, nd):
        rc = rc.copy_to_device(dev[(i + step) % nd])
        chain.append(rc)
      chains.append(chain)
    k_uc = K.gfx900_q8_p2p_unpack_cat(T_pad, tuple(tc for _, tc in active), D, h_sp.dtype)
    q_mstacks = tuple(UOp.mstack(*(chains[k][(j - i) % nd] for j in range(nd))) for k, (i, _) in enumerate(active))
    return ops.run_uop(k_uc, (UOp.alloc((1, T_pad, D), h_sp.dtype, device=dev),), *q_mstacks, vt_arg)[0]
  local, _ = _peel_map(h_sp.contiguous(), 1)
  local = local.contiguous()
  tail_sh = tuple(int(s) for s in local.shape[2:])
  tail = tuple((0, s) for s in tail_sh)
  gathered_chunks = []
  for i in range(nd):
    s, e = min(i * T_loc, T_pad), min((i + 1) * T_loc, T_pad)
    if s == e: continue
    rc = local.mselect(i)
    if e - s < T_loc: rc = rc.shrink(((0, 1), (0, e - s), *tail)).contiguous()
    chain = [rc]
    for step in range(1, nd):
      rc = rc.copy_to_device(dev[(i + step) % nd])
      chain.append(rc)
    gathered_chunks.append(UOp.mstack(*(chain[(j - i) % nd] for j in range(nd))))
  return Tensor(UOp.cat(*gathered_chunks, dim=1).contiguous())

def _select_last_sp(xn_sp:Tensor, T:int|UOp, T_sp:int) -> Tensor:
  """Extract exact row T-1 from (1, T_sp, W) axis=1 -> replicated (1, 1, W) via tiny 1-row AllReduce."""
  dev = xn_sp.device
  idx = Tensor.arange(T_sp).reshape(1, T_sp, 1).shard(dev, axis=1)
  t_m1 = (Tensor(T, device=dev) - 1) if isinstance(T, UOp) else (T - 1)
  return idx.eq(t_m1).where(xn_sp, 0.0).sum(1, keepdim=True)

def _pipe_to(x:Tensor, dst:str|tuple[str, ...]) -> Tensor:
  if x.device == dst: return x
  # Vega 10 (gfx900) direct PCIe P2P VRAM writes bypass peer L2 cache; stage via CPU host-pinned memory.
  if isinstance(x.device, str) and isinstance(dst, str) and x.device.split(":")[0] == "HIP" and dst.split(":")[0] == "HIP":
    return x.to("CPU").to(dst)
  return x.to(dst)

def _slot_view(stacked:Tensor, slot:int) -> Tensor:
  n_slots = int(stacked.shape[0])
  assert 0 <= slot < n_slots
  loc_sh = (1, *stacked.uop.max_shard_shape[1:])
  sb = stacked.uop.storage_base
  buf = sb.buffer
  if not isinstance(buf, MultiBuffer):
    slot_nb = buf.nbytes // n_slots
    vbuf = buf.view(slot_nb, slot * slot_nb)
    return Tensor(UOp.from_buffer(vbuf, stacked.dtype).reshape(loc_sh))
  ax = stacked.uop.axis
  slot_nb = buf.bufs[0].nbytes // n_slots
  v_mbuf = MultiBuffer.__new__(MultiBuffer)
  v_mbuf.bufs = [b.view(slot_nb, slot * slot_nb) for b in buf.bufs]
  u_buf = UOp.from_buffer(v_mbuf, stacked.dtype)
  if ax is None: return Tensor(u_buf.reshape(loc_sh))
  return Tensor(UOp(Ops.MAP, src=(u_buf.reshape(loc_sh), u_buf.src[1]), arg=(ax,)))

def _slot_view_snap(stacked:Tensor, slot:int) -> Tensor:
  n_slots = int(stacked.shape[0])
  assert 0 <= slot < n_slots
  loc_sh = (int(stacked.shape[1]), 1, *stacked.uop.max_shard_shape[2:])
  sb = stacked.uop.storage_base
  buf = sb.buffer
  if not isinstance(buf, MultiBuffer):
    slot_nb = buf.nbytes // n_slots
    vbuf = buf.view(slot_nb, slot * slot_nb)
    return Tensor(UOp.from_buffer(vbuf, stacked.dtype).reshape(loc_sh))
  ax = stacked.uop.axis
  slot_nb = buf.bufs[0].nbytes // n_slots
  v_mbuf = MultiBuffer.__new__(MultiBuffer)
  v_mbuf.bufs = [b.view(slot_nb, slot * slot_nb) for b in buf.bufs]
  u_buf = UOp.from_buffer(v_mbuf, stacked.dtype)
  if ax is None: return Tensor(u_buf.reshape(loc_sh))
  return Tensor(UOp(Ops.MAP, src=(u_buf.reshape(loc_sh), u_buf.src[1]), arg=(ax,)))

class _SlotBank:
  __slots__ = ("kvs", "kv_scales", "conv_states", "rec_states", "kgs", "kps", "ple_tables", "ple_states",
               "conv_snaps", "rec_snaps", "ple_snaps", "mtp_pending_h", "mtp_verify_h", "mtp_draft_h")
  def __init__(self, kvs:dict[int, Tensor], kv_scales:dict[int, Tensor], conv_states:dict[int, Tensor], rec_states:dict[int, Tensor],
               kgs:dict[int, Tensor], kps:dict[int, Tensor], ple_tables:dict[int, GGUFPackedTable], ple_states:dict[int, Tensor]):
    self.kvs, self.kv_scales, self.conv_states, self.rec_states = kvs, kv_scales, conv_states, rec_states
    self.kgs, self.kps, self.ple_tables, self.ple_states = kgs, kps, ple_tables, ple_states
    self.conv_snaps: dict[int, Tensor] = {}
    self.rec_snaps: dict[int, Tensor] = {}
    self.ple_snaps: dict[int, Tensor] = {}
    self.mtp_pending_h: Tensor|None = None
    self.mtp_verify_h: Tensor|None = None
    self.mtp_draft_h: Tensor|None = None

def prepare_weights(weights:dict[str, Tensor], *, all_blks:list[int]|None=None) -> tuple[dict, dict, set[str]]:
  """Load-time weight preparation shared by qwen4.build() and --jit reload:
  optional in-place gfx900 Q6_K SoA repack + unquantized F32/BF16 buffer materialization."""
  dev = weights["token_embd.weight"].device
  sharded = isinstance(dev, tuple)
  tgt = ops.amd_target(dev[0] if isinstance(dev, tuple) else dev)
  packed = packed_weights(weights)
  moe_packed = {k: fp for k, w in weights.items() if w.ndim == 3 and (fp := find_packed(w, int(w.shape[-1]))) is not None}
  # Load-time on-GPU 4-plane SoA repack for gfx900 Q6_K MoE weights (0 B permanent VRAM via bounded reusable scratch).
  want_q6k_soa = (tgt == (9, 0, 0) and bool(getenv("GFX900_Q6K_SOA", 1))
                  and bool(getenv("GFX900_MOE_SWIGLU", 1)) and bool(getenv("GFX900_FAST_DEC", 1))
                  and bool(getenv("GFX900_FAST_PREFILL", 1)) and bool(getenv("GFX900_MOE_GU_FUSE", 1))
                  and not bool(getenv("GFX900_MOE_V3", 0)) and not bool(getenv("GFX900_MOE_DUAL_PREFILL", 0)))
  soa_prefixes: set[str] = set()
  if tgt == (9, 0, 0):
    repack_jobs: dict[str, list[tuple[Tensor, int, int, int, bool]]] = {}
    if all_blks is None:
      all_blks = sorted({int(k.split(".")[1]) for k in weights if k.startswith("blk.") and k.split(".")[1].isdigit()})
    for bi in all_blks:
      p_i = f"blk.{bi}."
      ks_i = (p_i + "ffn_gate_exps.weight", p_i + "ffn_up_exps.weight", p_i + "ffn_down_exps.weight")
      if not all(k in moe_packed and k in weights for k in ks_i): continue
      mps_i = [moe_packed[k] for k in ks_i]
      ws_i = [weights[k] for k in ks_i]
      if not (all(mp[0] == 14 for mp in mps_i) and ws_i[0].uop.axis in (None, 0) and all(w.uop.axis == ws_i[0].uop.axis for w in ws_i)): continue
      wg_i, wu_i, wd_i = ws_i
      if not (int(wg_i.shape[2]) == 2048 and int(wg_i.shape[1]) == 512 and int(wu_i.shape[2]) == 2048 and int(wu_i.shape[1]) == 512
              and int(wd_i.shape[1]) == 2048 and int(wd_i.shape[2]) == 512): continue
      all_ok = True
      layer_jobs: list[tuple[Tensor, int, int, int, bool]] = []
      for mp_x, w_x in zip(mps_i, ws_i):
        raw_u = mp_x[1].uop
        while raw_u.op is Ops.STAGE and (raw_u.arg is None or getattr(raw_u.arg, "device", None) == raw_u.src[0].device):
          raw_u = raw_u.src[0]
        off_x = raw_u.contiguous_view_offset()
        base_u = raw_u.storage_base
        is_multi = isinstance(base_u.device, tuple)
        if off_x is None or base_u.op is not Ops.BUFFER or off_x % 2 != 0 or (is_multi and off_x != 0):
          all_ok = False; break
        bufs_x = base_u.buffer.bufs if is_multi else (base_u.buffer,)
        n_exp_loc = int(w_x.uop.shard_shape[0])
        n_be = int(w_x.uop.shard_shape[1]) * (int(w_x.uop.shard_shape[2]) // 256)
        ce_chk = next((x for x in range(min(n_exp_loc, 64), 0, -1) if n_exp_loc % x == 0 and (x * n_be * 210) % 16 == 0), None)
        if ce_chk is None or any(off_x + n_exp_loc * n_be * 210 > b.nbytes for b in bufs_x):
          all_ok = False; break
        for b in bufs_x:
          soa_offs: set[int] = getattr(b, "_q6k_soa_offs", set())
          is_repacked = off_x in soa_offs
          base_t = Tensor(UOp.from_buffer(b, dtypes.uint8)) if is_multi else Tensor(base_u)
          if want_q6k_soa and not is_repacked:
            layer_jobs.append((base_t, off_x, n_be, n_exp_loc, False))
          elif (not want_q6k_soa) and is_repacked:
            layer_jobs.append((base_t, off_x, n_be, n_exp_loc, True))
      if all_ok:
        if want_q6k_soa: soa_prefixes.add(p_i)
        for job in layer_jobs:
          repack_jobs.setdefault(job[0].device, []).append(job)
    dev_states: list[tuple[str, Tensor, list[tuple[Tensor, int, int, int, bool, int, int]]]] = []
    for d_rp, jobs in repack_jobs.items():
      max_ce_b = 0
      job_meta = []
      for base_t, off_b, n_be, n_exp, rev in jobs:
        ce = next(x for x in range(min(n_exp, 64), 0, -1) if n_exp % x == 0 and (x * n_be * 210) % 16 == 0)
        cb = ce * n_be * 210
        max_ce_b = max(max_ce_b, cb)
        job_meta.append((base_t, off_b, n_be, n_exp, rev, ce, cb))
      scratch_rp = Tensor.empty(max_ce_b, dtype=dtypes.uint8, device=d_rp).realize()
      dev_states.append((d_rp, scratch_rp, job_meta))
    off_var = UOp.variable("repack_off_u16", 0, (1 << 32) - 1)
    for d_rp, scratch_rp, job_meta in dev_states:
      jit_rp: dict[tuple[int, int, int, int, bool], TinyJit] = {}
      scr_buf = scratch_rp.uop.buffer
      scr_views: dict[int, Tensor] = {int(scratch_rp.numel()): scratch_rp}
      for base_t, off_b, n_be, n_exp, rev, ce, cb in job_meta:
        rb_base = int(base_t.numel())
        exp_b = n_be * 210
        jk = (rb_base, n_be, ce, cb, rev)
        if jk not in jit_rp:
          k_rp = K.gfx900_q6k_repack_soa(rb_base, n_be, ce, reverse=rev)
          k_cp = K.gfx900_copy_chunk_back(rb_base, cb)
          def _rp_step(bt:Tensor, sv:Tensor, ov:UOp, _kr=k_rp, _kc=k_cp):
            (s_out,) = ops.run_uop(_kr, (sv,), bt, ov)
            (b_out,) = ops.run_uop(_kc, (bt,), s_out, ov)
            b_out.realize()
          jit_rp[jk] = TinyJit(_rp_step)
        runner = jit_rp[jk]
        if cb not in scr_views:
          scr_views[cb] = Tensor(UOp.from_buffer(scr_buf.view(cb, 0), dtypes.uint8))
        scr_v = scr_views[cb]
        for e0 in range(0, n_exp, ce):
          off_u16 = (off_b + e0 * exp_b) // 2
          runner(base_t, scr_v, off_var.bind(off_u16))
        buf_x = base_t.uop.buffer
        soa_offs = getattr(buf_x, "_q6k_soa_offs", None)
        if soa_offs is None:
          soa_offs = set()
          setattr(buf_x, "_q6k_soa_offs", soa_offs)
        if rev: soa_offs.discard(off_b)
        else: soa_offs.add(off_b)
    for d_rp, _, _ in dev_states:
      Device[d_rp].synchronize()
    dev_states.clear()
  mat_weights: list[Tensor] = []
  for k, w in weights.items():
    if k not in packed and k not in moe_packed and w.ndim <= 2 and (w.uop.axis is None or getenv("QWEN4_MAT_SHARDED", 1)):
      if (w.uop.op is Ops.CAST and w.uop.src[0].dtype in (dtypes.bfloat16, dtypes.float32)
          and w.uop.src[0].contiguous_view() is not None):
        w = Tensor(w.uop.src[0])
      if not w.uop.has_buffer_identity():
        w = w.clone()
        mat_weights.append(w)
      weights[k] = w
  if mat_weights: Tensor.realize(*mat_weights)
  return packed, moe_packed, soa_prefixes

def build(kv:dict, weights:dict[str, Tensor], max_context:int|None=None, chunk_sizes:tuple[int, ...]|None=None,
          ple_entry:tuple[Tensor, tuple[int, ...], int]|None=None,
          loras:dict[str, tuple[Tensor, Tensor, Tensor]]|None=None, mtp:int=0, n_slots:int=1) -> LLMRunner:
  assert n_slots >= 1, f"n_slots must be at least 1, got {n_slots}"
  loras = loras or {}
  c, dev = Qwen4Config.from_kv(kv, weights, max_context), weights["token_embd.weight"].device
  tgt = unwrap(ops.amd_target(dev))
  arch = tgt[0]
  ndev, sharded = (len(dev), True) if isinstance(dev, tuple) else (1, False)
  mtp_blk = c.n_blk
  has_mtp = (mtp > 0 and f"blk.{mtp_blk}.nextn.eh_proj.weight" in weights)
  max_draft = min(int(mtp), 3) if has_mtp else 0
  if has_mtp:
    weights = {k: v for k, v in weights.items() if not k.startswith("blk.") or int(k.split(".")[1]) <= mtp_blk}
  else:
    weights = {k: v for k, v in weights.items() if not k.startswith("nextn.") and (not k.startswith("blk.") or int(k.split(".")[1]) < c.n_blk)}
  layer_devs = [weights[f"blk.{i}.hc_attn_norm.weight"].device for i in range(c.n_blk)]
  out_dev = weights["output.weight"].device
  out_dev0 = out_dev[0] if isinstance(out_dev, tuple) else out_dev
  unique_devs = list(dict.fromkeys([dev, *layer_devs, out_dev]))
  amd_pipe = not sharded and len(unique_devs) > 1 and all(isinstance(d, str) and d.split(":")[0] in ("AMD", "NULL") for d in unique_devs)
  attn_i = next((i for i in range(c.n_blk) if not c.ssm_layers[i]), None)
  ssm_i = next((i for i in range(c.n_blk) if c.ssm_layers[i]), None)
  attn_q_sh = sharded and attn_i is not None and weights[f"blk.{attn_i}.attn_q.weight"].uop.axis is not None
  attn_kv_sh = sharded and attn_i is not None and weights[f"blk.{attn_i}.attn_k.weight"].uop.axis is not None
  gdn_sh = sharded and ssm_i is not None and weights[f"blk.{ssm_i}.attn_qkv_gate.weight"].uop.axis is not None
  shexp_sh = sharded and weights["blk.0.ffn_gate_shexp.weight"].uop.axis is not None
  # may exceed c.n_kv_heads when from_gguf repeats K/V weights for shard > n_kv_heads
  n_kv = int(weights[f"blk.{attn_i}.attn_k.weight"].shape[0]) // c.head_dim if attn_i is not None else c.n_kv_heads
  h_loc = int(weights[f"blk.{attn_i}.attn_q.weight"].uop.shard_shape[0]) // (2 * c.head_dim) if attn_q_sh else c.n_heads
  kv_loc = n_kv // (ndev if attn_kv_sh else 1)
  n_v_gdn = int(weights[f"blk.{ssm_i}.ssm_a"].uop.max_shard_shape[0]) if gdn_sh else c.n_v_heads
  n_k_gdn = n_v_gdn // (c.n_v_heads // c.n_k_heads) if gdn_sh else c.n_k_heads
  qd_loc, vd_loc = n_k_gdn * c.head_k_dim, n_v_gdn * c.head_v_dim
  conv_ch_loc, C_hc, R_hc, D = 2 * qd_loc + vd_loc, c.hc_count, c.hc_low_rank, c.dim
  num_experts = int(weights["blk.0.ffn_gate_inp.weight"].shape[0])
  shared_expert_dim = int(weights["blk.0.ffn_gate_shexp.weight"].shape[0])
  use_idx, kp_i, K_pools = c.max_context > c.indexer_top_k, c.indexer_kpool, c.indexer_top_k // c.indexer_kpool

  if tgt == (9, 0, 0):
    # Multi-GPU B2b (TP/EP): cap default prefill chunk at B2B_MAX_CS (default 64) to avoid 3-GPU lockstep PSU transients at 150W
    # Override via B2B_MAX_CS=256/512/1024 (pair with AMD_PREFILL_CU_MASK=22359 on atlas 3x150W PSU)
    if ndev > 1:
      b2b_max_cs = int(B2B_MAX_CS.value)
      all_b2b_cs = (64, 128) if b2b_max_cs == 128 else (64, 256, 512, 1024)
      default_cs: tuple[int, ...]|None = tuple(cs for cs in all_b2b_cs if cs <= b2b_max_cs and c.max_context >= cs) or None
    else:
      default_cs = (64, 256, 512, 1024) if c.max_context >= 1024 else ((64, 256, 512) if c.max_context >= 512 else None)
  else:
    default_cs = (64, 256, 1024) if c.max_context >= 1024 else ((64, 256) if c.max_context >= 512 else None)
  cs_list, flen, max_phys = prefill_sizes(c.max_context, chunk_sizes if chunk_sizes is not None else default_cs)
  max_cs = max(cs_list, default=1)
  N_kg = round_up(c.max_context, kp_i)
  N_pools, f_len = N_kg // kp_i, max(flen, N_kg)

  packed, moe_packed, soa_prefixes = prepare_weights(weights, all_blks=list(range(c.n_blk)) + ([mtp_blk] if has_mtp else []))
  _lin_base = make_lin(weights, packed)
  def _lin(key:str, x:Tensor, valid_tokens:int|UOp|None=None, reduce:bool=True) -> Tensor:
    out: Tensor|None = None
    if tgt == (9, 0, 0) and x.ndim == 3 and int(x.max_shape[0]) == 1 and int(x.max_shape[1]) in (1, 2, 3, 4, 6) and getenv("GFX900_FAST_DEC", 1):
      T_x = int(x.max_shape[1])
      if (p := packed.get(key)) is not None and p[0] == 8 and p[4] in (None, 0, 1):
        in_loc = p[2] // (ndev if p[4] == 1 else 1)
        out_loc = p[3] // (ndev if p[4] == 0 else 1)
        if in_loc in (192, 512, 1024, 1536, 2048, 4096, 8192) and out_loc >= 16:
          rb = int(prod(int(d0) for d0 in p[1].uop.max_shard_shape))
          xf = x if x.dtype == dtypes.float32 else x.float()
          ax_o = 0 if p[4] == 1 else (2 if p[4] == 0 else None)
          out = ops.run_uop(K.gfx900_q8_lds_gemv(out_loc, in_loc, rb, T_x, ultra=bool(getenv("GFX900_Q8_ULTRA", 0))),
                            (_alloc((1, T_x, out_loc), ax=ax_o, d=p[1].device),), p[1], xf)[0]
          if p[4] == 1:
            out = out.reshape(ndev, 1, T_x, out_loc)
            if reduce: out = out.sum(0)
      elif reduce and key not in packed and (w := weights.get(key)) is not None and w.ndim == 2 and w.uop.axis is None and w.dtype in (dtypes.float32, dtypes.bfloat16):
        out_f, in_f = int(w.shape[0]), int(w.shape[1])
        if in_f % 512 == 0 and out_f % 2 == 0:
          xf = x if x.dtype == dtypes.float32 else x.float()
          out = ops.run_uop(K.gfx900_dense_gemv(out_f, in_f, w.dtype, T_x), (_alloc((1, T_x, out_f), w.dtype, d=w.device),), w, xf)[0]
    if (out is None and reduce and tgt == (9, 0, 0) and getenv("GFX900_FAST_PREFILL", 1) and x.ndim == 3 and int(x.shape[0]) == 1
        and x.uop.axis in (None, 1) and int(x.uop.max_shard_shape[1]) >= 16 and int(x.uop.max_shard_shape[1]) % 16 == 0
        and key not in packed and (w := weights.get(key)) is not None and w.ndim == 2
        and w.uop.axis is None and w.dtype in (dtypes.float32, dtypes.bfloat16, dtypes.half)
        and x.dtype in (dtypes.float32, dtypes.bfloat16, dtypes.half)):
      M_p, out_f, in_f = int(x.uop.max_shard_shape[1]), int(w.shape[0]), int(w.shape[1])
      if out_f % 64 == 0 and in_f % 32 == 0:
        vt = M_p if x.uop.axis is not None else (valid_tokens if valid_tokens is not None else M_p)
        out_dt = dtypes.float32 if w.dtype == dtypes.float32 else w.dtype
        out = ops.run_uop(K.gfx900_gemm_dense(M_p, out_f, in_f, w.dtype, x.dtype, out_dt, native_dt=True),
                          (_alloc((1, M_p, out_f), out_dt, ax=x.uop.axis, d=w.device),), w, x, vt)[0]
    if out is None: out = _lin_base(key, x, valid_tokens, reduce=reduce)
    if (lr := loras.get(key)) is not None: out = apply_lora_fast(x, out, lr, valid_tokens=valid_tokens, reduce=reduce)
    return out
  luts_by_dev = {(qt, d): Tensor(ops._iq_lut(qt, d)) for qt in sorted({p[0] for p in packed.values()}) for d in unique_devs}
  q8_up = {k: p for k, p in packed.items()
           if k.endswith(("hc_attn_up.weight", "hc_ffn_up.weight", "output_hc_up.weight", "hc_head_up.weight")) and p[0] == 8 and p[4] is None}

  # Copy tiny next-layer norm weights onto boundary layer devices once so hc_moe_res_norm stays single-device
  w_nx_map: dict[int, Tensor] = {}
  w_nx_extra: list[Tensor] = []
  w_a0_dev = weights["blk.0.hc_attn_norm.weight"]
  if w_a0_dev.device != dev:
    w_a0_dev = _pipe_to(w_a0_dev, dev).contiguous()
    w_nx_extra.append(w_a0_dev)
  for i in range(c.n_blk):
    w_nx = weights["output_hc_norm.weight" if i == c.n_blk - 1 else f"blk.{i + 1}.hc_attn_norm.weight"]
    if w_nx.device != layer_devs[i]:
      w_loc = _pipe_to(w_nx, layer_devs[i]).contiguous()
      w_nx_map[i] = w_loc
      w_nx_extra.append(w_loc)
    else:
      w_nx_map[i] = w_nx

  gdn_nd = ndev if gdn_sh else 1
  use_kv_q8 = bool(KV_Q8.value) and tgt == (9, 0, 0) and c.head_dim == 256 and c.rope_dim in (0, 64, 128) and not attn_kv_sh
  PAGE_SIZE = 64
  paged_kv_env = int(PAGED_KV.value)
  use_paged_kv = ((n_slots > 1) if paged_kv_env < 0 else bool(paged_kv_env)) and use_kv_q8 and (PAGE_SIZE % kp_i == 0)
  max_pages = max(1, (max_phys + PAGE_SIZE - 1) // PAGE_SIZE)
  kv_pool_pages = (int(getenv("KV_POOL_PAGES", 0)) or max_pages) if use_paged_kv else 0
  pool_phys = kv_pool_pages * PAGE_SIZE if use_paged_kv else max_phys
  pool_kg = kv_pool_pages * PAGE_SIZE if use_paged_kv else N_kg
  pool_kp = kv_pool_pages * (PAGE_SIZE // kp_i) if use_paged_kv else N_pools
  ple_dil = len(c.ple_multipliers) // len(c.ple_layers) if c.ple_layers else 1
  ple_hist = (c.ple_conv_kernel - 1) * ple_dil

  shared_kvs: dict[int, Tensor] = {}
  shared_kv_scales: dict[int, Tensor] = {}
  shared_kgs: dict[int, Tensor] = {}
  shared_kps: dict[int, Tensor] = {}
  bt_prefill_by_dev: dict[str|tuple[str, ...], Tensor] = {}
  page_manager: PageManager|None = None
  mtp_slots = min(n_slots, max(1, int(getenv("MTP_MAX_SLOTS", 8)))) if (has_mtp and use_paged_kv and n_slots > 1) else (1 if has_mtp else 0)
  max_batch_ple_rows = 6 if (has_mtp and use_paged_kv and mtp_slots >= 2 and max_draft >= 2) else 4
  if use_paged_kv:
    shared_kvs = {i: Tensor.zeros(2, 1, n_kv, pool_phys, c.head_dim, dtype=dtypes.int8, device=layer_devs[i])
                  for i in range(c.n_blk) if not c.ssm_layers[i]}
    shared_kv_scales = {i: Tensor.zeros(2, 1, n_kv, pool_phys, c.head_dim // 32, dtype=dtypes.half, device=layer_devs[i])
                        for i in range(c.n_blk) if not c.ssm_layers[i]}
    shared_kgs = {i: Tensor.zeros(1, pool_kg, c.indexer_head_dim, dtype=dtypes.half, device=layer_devs[i])
                  for i in range(c.n_blk) if not c.ssm_layers[i] and use_idx}
    shared_kps = {i: Tensor.zeros(1, pool_kp, c.indexer_head_dim, dtype=dtypes.half, device=layer_devs[i])
                  for i in range(c.n_blk) if not c.ssm_layers[i] and use_idx}
    if has_mtp:
      shared_kvs[mtp_blk] = Tensor.zeros(2, 1, n_kv, pool_phys, c.head_dim, dtype=dtypes.int8, device=out_dev)
      shared_kv_scales[mtp_blk] = Tensor.zeros(2, 1, n_kv, pool_phys, c.head_dim // 32, dtype=dtypes.half, device=out_dev)
      if use_idx:
        shared_kgs[mtp_blk] = Tensor.zeros(1, pool_kg, c.indexer_head_dim, dtype=dtypes.half, device=out_dev)
        shared_kps[mtp_blk] = Tensor.zeros(1, pool_kp, c.indexer_head_dim, dtype=dtypes.half, device=out_dev)
    attn_devs = list(dict.fromkeys(layer_devs[i] for i in range(c.n_blk) if not c.ssm_layers[i]))
    if has_mtp and out_dev not in attn_devs: attn_devs.append(out_dev)
    bt_prefill_by_dev = {d: Tensor.zeros(1, max_pages, dtype=dtypes.int32, device=d) for d in attn_devs}
    page_manager = PageManager(kv_pool_pages, page_size=PAGE_SIZE, max_pages_per_seq=max_pages)

  # Stacked GDN & PLE recurrent states when n_slots > 1 (zero-copy per-slot views for prefill/MTP/checkpointing)
  conv_states_all: dict[int, Tensor] = {}
  rec_states_all: dict[int, Tensor] = {}
  ple_states_all: dict[int, Tensor] = {}
  batch_ple_tables: dict[int, GGUFPackedTable] = {}
  if n_slots > 1:
    conv_states_all = {i: Tensor.zeros(n_slots, c.conv_kernel - 1, conv_ch_loc * gdn_nd, device=layer_devs[i], axis=2 if gdn_sh else None)
                       for i in range(c.n_blk) if c.ssm_layers[i]}
    rec_states_all = {i: Tensor.zeros(n_slots, n_v_gdn * gdn_nd, c.head_v_dim, c.head_k_dim, device=layer_devs[i], axis=1 if gdn_sh else None)
                      for i in range(c.n_blk) if c.ssm_layers[i]}
    if ple_entry is not None and c.ple_layers:
      h_per_b = len(c.ple_vocab_sizes) // len(c.ple_layers)
      for i in c.ple_layers:
        pt_b = GGUFPackedTable(ple_entry)
        pt_b.rows = Tensor.zeros(max_batch_ple_rows, h_per_b, pt_b.row_bytes, dtype=dtypes.uint8, device="CPU")
        batch_ple_tables[i] = pt_b
      ple_states_all = {i: Tensor.zeros(n_slots, ple_hist, C_hc * D, device=layer_devs[i]) for i in c.ple_layers}
    stacked_realize = [*conv_states_all.values(), *rec_states_all.values(), *ple_states_all.values(),
                       *(pt.rows for pt in batch_ple_tables.values())]
    if stacked_realize: Tensor.realize(*stacked_realize)

  def _make_bank(slot:int) -> _SlotBank:
    if use_paged_kv:
      b_kvs, b_kv_scales, b_kgs, b_kps = dict(shared_kvs), dict(shared_kv_scales), dict(shared_kgs), dict(shared_kps)
    else:
      b_kvs = {i: Tensor.zeros(2, 1, n_kv, max_phys, c.head_dim, dtype=dtypes.int8 if use_kv_q8 else dtypes.half,
                               device=layer_devs[i], axis=2 if attn_kv_sh else None)
               for i in range(c.n_blk) if not c.ssm_layers[i]}
      b_kv_scales = ({i: Tensor.zeros(2, 1, n_kv, max_phys, c.head_dim // 32, dtype=dtypes.half, device=layer_devs[i])
                      for i in range(c.n_blk) if not c.ssm_layers[i]} if use_kv_q8 else {})
      b_kgs = {i: Tensor.zeros(1, N_kg, c.indexer_head_dim, dtype=dtypes.half, device=layer_devs[i])
               for i in range(c.n_blk) if not c.ssm_layers[i] and use_idx}
      b_kps = {i: Tensor.zeros(1, N_pools, c.indexer_head_dim, dtype=dtypes.half, device=layer_devs[i])
               for i in range(c.n_blk) if not c.ssm_layers[i] and use_idx}
    if n_slots > 1:
      b_conv = {i: _slot_view(t, slot) for i, t in conv_states_all.items()}
      b_rec = {i: _slot_view(t, slot) for i, t in rec_states_all.items()}
    else:
      b_conv = {i: Tensor.zeros(1, c.conv_kernel - 1, conv_ch_loc * gdn_nd, device=layer_devs[i], axis=2 if gdn_sh else None)
                for i in range(c.n_blk) if c.ssm_layers[i]}
      b_rec = {i: Tensor.zeros(1, n_v_gdn * gdn_nd, c.head_v_dim, c.head_k_dim, device=layer_devs[i], axis=1 if gdn_sh else None)
               for i in range(c.n_blk) if c.ssm_layers[i]}
    b_ple_tables: dict[int, GGUFPackedTable] = {}
    if ple_entry is not None and c.ple_layers:
      h_per = len(c.ple_vocab_sizes) // len(c.ple_layers)
      for i in c.ple_layers:
        pt = GGUFPackedTable(ple_entry)
        pt.rows = Tensor.zeros(c.max_context + max_cs, h_per, pt.row_bytes, dtype=dtypes.uint8, device="CPU")
        b_ple_tables[i] = pt
    b_ple_states = ({i: _slot_view(ple_states_all[i], slot) for i in b_ple_tables} if n_slots > 1 else
                    {i: Tensor.zeros(1, ple_hist, C_hc * D, device=layer_devs[i]) for i in b_ple_tables})
    return _SlotBank(b_kvs, b_kv_scales, b_conv, b_rec, b_kgs, b_kps, b_ple_tables, b_ple_states)

  banks = [_make_bank(s) for s in range(n_slots)]
  bank0 = banks[0]
  kvs, kv_scales, conv_states, rec_states = bank0.kvs, bank0.kv_scales, bank0.conv_states, bank0.rec_states
  kgs, kps, ple_tables, ple_states = bank0.kgs, bank0.kps, bank0.ple_tables, bank0.ple_states
  frq_by_dev = {d: rope_freqs(c.rope_dim, f_len, c.rope_theta, d) for d in unique_devs}

  # Allocate MTP layer (blk.40) KV/indexer caches + zero-copy recurrent rollback snapshots for mtp_slots
  conv_snaps_all: dict[int, Tensor] = {}
  rec_snaps_all: dict[int, Tensor] = {}
  ple_snaps_all: dict[int, Tensor] = {}
  mtp_pending_h_all: Tensor|None = None
  mtp_verify_h_all: Tensor|None = None
  mtp_draft_h_all: Tensor|None = None
  bmtp_draft_h: Tensor|None = None
  if has_mtp:
    if not use_paged_kv:
      kvs[mtp_blk] = Tensor.zeros(2, 1, n_kv, max_phys, c.head_dim, dtype=dtypes.int8 if use_kv_q8 else dtypes.half,
                                  device=out_dev, axis=2 if attn_kv_sh else None)
      if use_kv_q8: kv_scales[mtp_blk] = Tensor.zeros(2, 1, n_kv, max_phys, c.head_dim // 32, dtype=dtypes.half, device=out_dev)
      if use_idx:
        kgs[mtp_blk] = Tensor.zeros(1, N_kg, c.indexer_head_dim, dtype=dtypes.half, device=out_dev)
        kps[mtp_blk] = Tensor.zeros(1, N_pools, c.indexer_head_dim, dtype=dtypes.half, device=out_dev)
    if mtp_slots > 1:
      conv_snaps_all = {i: Tensor.zeros(mtp_slots, max_draft, c.conv_kernel - 1, conv_ch_loc * gdn_nd, device=layer_devs[i],
                                        axis=3 if gdn_sh else None) for i in conv_states}
      rec_snaps_all = {i: Tensor.zeros(mtp_slots, max_draft, n_v_gdn * gdn_nd, c.head_v_dim, c.head_k_dim, device=layer_devs[i],
                                       axis=2 if gdn_sh else None) for i in rec_states}
      ple_snaps_all = {i: Tensor.zeros(mtp_slots, max_draft, ple_hist, C_hc * D, device=layer_devs[i]) for i in ple_states}
      mtp_pending_h_all = Tensor.zeros(mtp_slots, 1, C_hc, D, device=out_dev)
      mtp_verify_h_all = Tensor.zeros(mtp_slots, max_draft + 1, C_hc, D, device=out_dev)
      mtp_draft_h_all = Tensor.zeros(mtp_slots, 1, C_hc, D, device=out_dev)
      bmtp_draft_h = Tensor.zeros(2, 1, C_hc, D, device=out_dev)
      Tensor.realize(*conv_snaps_all.values(), *rec_snaps_all.values(), *ple_snaps_all.values(),
                     mtp_pending_h_all, mtp_verify_h_all, mtp_draft_h_all, bmtp_draft_h)
      for s in range(mtp_slots):
        bs = banks[s]
        bs.conv_snaps = {i: _slot_view_snap(t, s) for i, t in conv_snaps_all.items()}
        bs.rec_snaps = {i: _slot_view_snap(t, s) for i, t in rec_snaps_all.items()}
        bs.ple_snaps = {i: _slot_view_snap(t, s) for i, t in ple_snaps_all.items()}
        bs.mtp_pending_h = _slot_view(mtp_pending_h_all, s)
        bs.mtp_verify_h = _slot_view(mtp_verify_h_all, s)
        bs.mtp_draft_h = _slot_view(mtp_draft_h_all, s)
    else:
      bank0.conv_snaps = {i: Tensor.zeros(max_draft, 1, c.conv_kernel - 1, conv_ch_loc * gdn_nd, device=layer_devs[i],
                                          axis=3 if gdn_sh else None) for i in conv_states}
      bank0.rec_snaps = {i: Tensor.zeros(max_draft, 1, n_v_gdn * gdn_nd, c.head_v_dim, c.head_k_dim, device=layer_devs[i],
                                         axis=2 if gdn_sh else None) for i in rec_states}
      bank0.ple_snaps = {i: Tensor.zeros(max_draft, 1, ple_hist, C_hc * D, device=layer_devs[i]) for i in ple_states}
      bank0.mtp_pending_h = Tensor.zeros(1, 1, C_hc, D, device=out_dev)
      bank0.mtp_verify_h = Tensor.zeros(1, max_draft + 1, C_hc, D, device=out_dev)
      bank0.mtp_draft_h = Tensor.zeros(1, 1, C_hc, D, device=out_dev)

  def _bank_caches(b:_SlotBank) -> list[Tensor]:
    extra = ([b.mtp_pending_h, b.mtp_verify_h, b.mtp_draft_h, *b.conv_snaps.values(), *b.rec_snaps.values(), *b.ple_snaps.values()]
             if b.mtp_pending_h is not None and b.mtp_verify_h is not None and b.mtp_draft_h is not None else [])
    return [*b.kvs.values(), *b.kv_scales.values(), *b.conv_states.values(), *b.rec_states.values(), *b.kgs.values(), *b.kps.values(),
            *b.ple_states.values(), *extra, *(pt.rows for pt in b.ple_tables.values())]

  slot_cache_lists = [_bank_caches(b) for b in banks]
  caches: list[Tensor] = slot_cache_lists[0]
  all_caches: list[Tensor] = [t for lst in slot_cache_lists for t in lst]
  # Deduplicate by storage_base so shared pools / views are realized cleanly once
  _seen_c: set[UOp] = set()
  _uniq_c: list[Tensor] = []
  for t in [*all_caches, *bt_prefill_by_dev.values()]:
    sb = t.uop.storage_base
    if sb not in _seen_c:
      _seen_c.add(sb)
      _uniq_c.append(t)
  Tensor.realize(*_uniq_c, *luts_by_dev.values(), *frq_by_dev.values(), *w_nx_extra)

  _last_bt_synced: list[tuple[int, tuple[int, ...]]|None] = [None]
  def _sync_slot_bt(slot:int, pages:list[int]) -> None:
    if not bt_prefill_by_dev: return
    key = (slot, tuple(pages[:max_pages]))
    if _last_bt_synced[0] == key: return
    _last_bt_synced[0] = key
    arr = array.array("i", [0]) * max_pages
    for idx_p, pg in enumerate(pages[:max_pages]): arr[idx_p] = pg
    raw = memoryview(arr).cast("B")
    _copy_host_to_bufs([(b, raw) for bt_t in bt_prefill_by_dev.values() for b in _tensor_buffers(bt_t)])
  _sync_slot_bt.invalidate = lambda: _last_bt_synced.__setitem__(0, None)  # type: ignore[attr-defined]

  p2p_ar_state: tuple|None = None
  p2p_ar_va: Tensor|None = None
  if (tgt == (9, 0, 0) and sharded and D == 2048 and isinstance(dev, tuple)
      and all(d.startswith("AMD") for d in dev) and getenv("GFX900_P2P_AR", 1)):
    mbuf = Buffer(dev[0], 262144, options=BufferSpec(host=True, uncached=True, cpu_access=True, nolru=True), preallocate=True)
    mbuf._host_mv()[:] = bytes(262144)
    p2p_maps = [Device[d].allocator._map(mbuf) for d in dev[1:]]
    p2p_ar_va = Tensor([mbuf._buf], dtype=dtypes.uint64, device=dev).realize()
    p2p_ar_state = (mbuf, p2p_maps, p2p_ar_va)

  _host_out_bufs: dict[tuple[str, tuple[int, ...], DType], Tensor] = {}
  def _to_host_out(tag:str, t:Tensor) -> Tensor:
    t0 = _pipe_to(t, out_dev0) if t.device != out_dev0 else t
    if isinstance(out_dev0, str) and out_dev0.startswith("AMD"):
      key = (tag, tuple(int(s) for s in t0.shape), t0.dtype)
      if (dst := _host_out_bufs.get(key)) is None:
        b = Buffer(out_dev0, int(prod(key[1])) * t0.dtype.itemsize,
                   options=BufferSpec(host=True, uncached=True, cpu_access=True)).allocate()
        dst = Tensor(UOp.from_buffer(b, t0.dtype).reshape(key[1]))
        _host_out_bufs[key] = dst
      return dst.assign(t0.contiguous())
    return t0.contiguous()

  def _alloc(shape:tuple[int, ...], dt=dtypes.float32, ax:int|None=None, d=None) -> UOp:
    return UOp.alloc(shape, dt, device=dev if d is None else d, axis=ax if sharded else None)

  def _grouped_rmsnorm(x:Tensor, w:Tensor) -> Tensor:
    xf = x.float()
    return (xf * (xf.square().mean(-1, keepdim=True) + c.norm_eps).rsqrt() * w.float().reshape(1, 1, C_hc, D)).cast(x.dtype)

  def _moe(key:str, sel:Tensor, x:Tensor) -> Tensor:
    w = weights[key]
    if (mp := moe_packed.get(key)) is not None and (o := ops.expert_moe(mp[1], w, sel, x, mp[0])) is not None: return o
    return (x.unsqueeze(-2) @ w[sel.clamp(0, int(w.shape[0]) - 1)].transpose(-1, -2)).contiguous().squeeze(-2)

  def _dual_dec(k0:str, k1:str, h:Tensor, out_loc:int, do_swiglu:bool, T_pad:int=1) -> tuple[Tensor, ...]|None:
    if do_swiglu and (k0 in loras or k1 in loras): return None
    if (p0 := packed.get(k0)) is None or (p1 := packed.get(k1)) is None or h.dtype != dtypes.float32: return None
    if p0[4] != p1[4] or p0[2] != D or p1[2] != D: return None
    d = p0[1].device
    rb0, rb1 = int(prod(int(d0) for d0 in p0[1].uop.max_shard_shape)), int(prod(int(d1) for d1 in p1[1].uop.max_shard_shape))
    ax = 2 if (sharded and p0[4] == 0) else None
    outs = (_alloc((1, T_pad, out_loc), ax=ax, d=d),) if do_swiglu else (_alloc((1, T_pad, out_loc), ax=ax, d=d), _alloc((1, T_pad, out_loc), ax=ax, d=d))
    if tgt == (9, 0, 0) and p0[0] == p1[0] and p0[0] in (8, 14) and D == 2048 and T_pad in (1, 2, 3, 4, 6) and getenv("GFX900_DUAL_GEMV", 1):
      kd = K.gfx900_dual_quant_gemv(out_loc, D, p0[0], rb0, p1[0], rb1, do_swiglu=do_swiglu, T_pad=T_pad)
      res = ops.run_uop(kd, outs, p0[1], p1[1], h)
    else:
      if T_pad != 1: return None
      kd = K.dual_quant_gemv(out_loc, D, p0[0], rb0, p1[0], rb1, do_swiglu=do_swiglu, stream_w=True)
      res = ops.run_uop(kd, outs, p0[1], p1[1], h, luts_by_dev[(p0[0], d)], luts_by_dev[(p1[0], d)])
    if not do_swiglu:
      out0, out1 = res
      if (lr0 := loras.get(k0)) is not None: out0 = apply_lora(h, out0, lr0)
      if (lr1 := loras.get(k1)) is not None: out1 = apply_lora(h, out1, lr1)
      return (out0, out1)
    return res

  def _use_seq_par_mhc(T_pad:int) -> bool:
    return (sharded and ndev > 1 and not amd_pipe and tgt == (9, 0, 0)
            and T_pad >= 64 and T_pad % 16 == 0 and bool(GFX900_B2B_SEQ_PAR_MHC.value))

  def _hc_mix(xn:Tensor, di_k:str, up_k:str, T:int|UOp, T_pad:int, h_dt:DType) -> tuple[Tensor, Tensor]:
    d = xn.device
    ax_sp = 1 if (sharded and xn.uop.axis == 1) else None
    T_k = int(xn.uop.max_shard_shape[1]) if ax_sp is not None else T_pad
    vt_k: int|UOp = T_k if ax_sp is not None else T
    # Split (R+C)x(C*D) down_inject in prefill (T_k >= 16) via zero-copy slices so the R=256 rows hit clean aligned GEMM (N%64==0, Split-K on gfx900).
    if (T_k >= 16 and T_k % 16 == 0 and di_k not in loras and (pd := packed.get(di_k)) is not None and pd[4] is None
        and pd[3] == R_hc + C_hc and R_hc % 16 == 0 and pd[3] % 16 != 0 and int(prod(int(d0) for d0 in pd[1].uop.max_shard_shape)) % pd[3] == 0):
      rb = int(prod(int(d0) for d0 in pd[1].uop.max_shard_shape)) // pd[3]
      down_in = unwrap(ops.linear_quant(pd[1][:R_hc * rb].contiguous(), xn, pd[0], in_features=pd[2], out_features=R_hc, valid_tokens=vt_k))
      if tgt == (9, 0, 0) and pd[0] == 8 and C_hc == 4 and pd[2] % 256 == 0 and xn.dtype == dtypes.half and getenv("GFX900_FAST_PREFILL", 1):
        rb_tot = int(prod(int(d0) for d0 in pd[1].uop.max_shard_shape))
        k_inj = QK.gfx900_hc_inject_q8(C_hc, pd[2], R_hc, T_k, rb_tot)
        (inj_out,) = ops.run_uop(k_inj, (_alloc((1, T_k, C_hc), ax=ax_sp, d=d),), pd[1], xn, vt_k)
      else:
        inj_out = unwrap(ops.linear_quant(pd[1][R_hc * rb:].contiguous(), xn, pd[0], in_features=pd[2], out_features=C_hc, valid_tokens=vt_k))
    else:
      down_in = inj_out = _lin(di_k, xn, vt_k)
      if ax_sp is None and T_pad in (1, 2, 3, 4, 6) and up_k not in loras and (pu := q8_up.get(up_k)) is not None and R_hc % 32 == 0:
        rb = int(prod(int(d0) for d0 in pu[1].uop.max_shard_shape))
        if tgt == (9, 0, 0) and C_hc == 4 and R_hc == 256 and down_in.dtype == dtypes.float32 and xn.dtype == dtypes.float32 and getenv("GFX900_FAST_DEC", 1):
          k_up = QK.gfx900_hc_up_mix_q8(C_hc, D, R_hc, int(down_in.shape[-1]), rb, di_dt=down_in.dtype, xn_dt=xn.dtype, T_pad=T_pad, ultra=bool(getenv("GFX900_HC_UP_ULTRA", 1)))
          return ops.run_uop(k_up, (_alloc((1, T_pad, D), d=d),), pu[1], down_in, xn)[0], inj_out
        if T_pad == 1:
          k_up = QK.hc_up_mix_q8(C_hc, D, R_hc, int(down_in.shape[-1]), rb, di_dt=down_in.dtype, xn_dt=xn.dtype)
          return ops.run_uop(k_up, (_alloc((1, 1, D), d=d),), pu[1], down_in, xn)[0], inj_out
    (ds,) = ops.run_uop(QK.hc_down_silu(R_hc, C_hc, T_k, int(down_in.shape[-1]), di_dt=down_in.dtype, out_dt=h_dt),
                        (_alloc((1, T_k, R_hc), h_dt, ax=ax_sp, d=d),), down_in, vt_k)
    h_out_dt = h_dt if (tgt == (9, 0, 0) and getenv("GFX900_FAST_PREFILL", 1)) else dtypes.float32
    if (tgt == (9, 0, 0) and getenv("GFX900_FAST_PREFILL", 1) and T_k >= 16 and T_k % 16 == 0 and C_hc == 4 and 32 <= R_hc <= 256 and R_hc % 32 == 0 and D % 64 == 0
        and up_k not in loras and (pu := q8_up.get(up_k)) is not None and ds.dtype == dtypes.half and xn.dtype == dtypes.half):
      rb_u = int(prod(int(d0) for d0 in pu[1].uop.max_shard_shape))
      k_up_pf = QK.gfx900_hc_up_mix_q8_prefill(C_hc, D, R_hc, T_k, rb_u, out_dt=h_out_dt)
      (h,) = ops.run_uop(k_up_pf, (_alloc((1, T_k, D), h_out_dt, ax=ax_sp, d=d),), pu[1], ds, xn, vt_k)
      return h, inj_out
    up = _lin(up_k, ds, vt_k)
    (h,) = ops.run_uop(QK.hc_up_mix(C_hc, D, T_k, up_dt=up.dtype, xn_dt=xn.dtype, out_dt=h_out_dt),
                       (_alloc((1, T_k, D), h_out_dt, ax=ax_sp, d=d),), up, xn, vt_k)
    return h, inj_out

  def _embed_toks(t_in:Tensor, T:int|UOp, T_pad:int) -> Tensor:
    if (pe := packed.get("token_embd.weight")) is not None and (pe[4] is None or pe[4] == 0):
      v_loc = pe[3] // (ndev if pe[4] == 0 else 1)
      rb = int(prod(int(d0) for d0 in pe[1].uop.max_shard_shape))
      k_emb = QK.embd_shard(D, T_pad, pe[0], rb, v_loc, ndev if pe[4] == 0 else 1, c.vocab_size)
      (x0,) = ops.run_uop(k_emb, (_alloc((1, T_pad, D), ax=0 if pe[4] == 0 else None, d=dev),), pe[1], luts_by_dev[(pe[0], dev)], t_in.contiguous(), T)
      if pe[4] == 0 and sharded:
        if p2p_ar_va is not None and T_pad in (1, 2, 3, 4):
          (x0,) = ops.run_uop(K.gfx900_p2p_ar_f32(D, ndev, T_pad), (_alloc((1, T_pad, D), d=dev),), x0, p2p_ar_va)
        else:
          x0 = (x0.half().sum(0) if (tgt == (9, 0, 0) or gdn_sh) else x0.sum(0)).reshape(1, T_pad, D)
    else:
      x0 = embed(weights["token_embd.weight"], t_in).float().contiguous()
    if (lr := loras.get("token_embd.weight")) is not None: x0 = apply_embd_lora(t_in, x0, lr)
    return x0

  def _embed_from_x0(x0:Tensor, T:int|UOp, T_pad:int) -> tuple[Tensor, Tensor]:
    h_dt = dtypes.half if T_pad >= 16 and T_pad % 16 == 0 else dtypes.float32
    if _use_seq_par_mhc(T_pad):
      T_loc = _seq_par_t_loc(T_pad, ndev)
      x0_sp = _shard_sp(x0, T_pad, T_loc)
      k_init = QK.hc_res_norm(C_hc, D, T_loc, mode=2, eps=c.norm_eps, x_dt=x0_sp.dtype, w_dt=w_a0_dev.dtype, xn_dt=h_dt)
      x, xn = ops.run_uop(k_init, (_alloc((1, T_loc, C_hc, D), ax=1, d=dev), _alloc((1, T_loc, C_hc * D), h_dt, ax=1, d=dev)),
                          x0_sp, w_a0_dev, T_loc)
      return x, xn
    k_init = QK.hc_res_norm(C_hc, D, T_pad, mode=2, eps=c.norm_eps, x_dt=x0.dtype, w_dt=w_a0_dev.dtype, xn_dt=h_dt)
    x, xn = ops.run_uop(k_init, (_alloc((1, T_pad, C_hc, D), d=dev), _alloc((1, T_pad, C_hc * D), h_dt, d=dev)), x0, w_a0_dev, T)
    return x, xn

  def _embed(tokens:Tensor) -> tuple[Tensor, Tensor, Tensor, int|UOp, int]:
    T, T_pad = tokens.shape[1], int(tokens.max_shape[1])
    symbolic = isinstance(T, UOp)
    t_in = (tokens.pad_to((1, T_pad)) if symbolic else tokens).to(dev)
    x0 = _embed_toks(t_in, T, T_pad)
    x, xn = _embed_from_x0(x0, T, T_pad)
    return x, xn, x0, T, T_pad

  def _attn_out(p:str, ag:Tensor, T:int|UOp, T_pad:int, d_i:str|tuple[str, ...], sp_t_loc:int=0) -> Tensor:
    if attn_q_sh:
      sub_loc = _lin(p+"attn_output.weight", ag, T, reduce=False)
      if sp_t_loc > 0: return _reduce_scatter_sp(sub_loc, T_pad, sp_t_loc, vt=T)
      if p2p_ar_va is not None and T_pad in (1, 2, 3, 4) and sub_loc.dtype == dtypes.float32:
        (sub,) = ops.run_uop(K.gfx900_p2p_ar_f32(D, ndev, T_pad), (_alloc((1, T_pad, D), d=d_i),), sub_loc, p2p_ar_va)
      else:
        sub = sub_loc.half().sum(0) if (tgt == (9, 0, 0) or gdn_sh) else sub_loc.sum(0)
      return sub
    sub = _lin(p+"attn_output.weight", ag, T)
    return _shard_sp(sub, T_pad, sp_t_loc) if sp_t_loc > 0 else sub

  def _attn_core(i:int, p:str, qg:Tensor, k:Tensor, v:Tensor, iq_in:Tensor|None, ik_in:Tensor|None,
                 d_i:str|tuple[str, ...], frq_t:Tensor, T:int|UOp, T_pad:int, start_pos:int|UOp, bank:_SlotBank,
                 kv_state:tuple[Tensor, Tensor|None, Tensor|None, Tensor|None]|None=None) -> tuple[Tensor, tuple[Tensor, Tensor|None, Tensor|None, Tensor|None]]:
    ax_a1 = 1 if attn_q_sh else None
    kv_in, kvs_in, kg_in, kp_in = (bank.kvs[i], bank.kv_scales.get(i), bank.kgs.get(i), bank.kps.get(i)) if kv_state is None else kv_state
    w_q, w_k = weights[p+"attn_q_norm.weight"], weights[p+"attn_k_norm.weight"]
    assigned_kv_s: Tensor|None = None
    kg_up: Tensor|None = None
    kp_up: Tensor|None = None
    G_qsa = h_loc // kv_loc
    C_qsa = (48 if (T_pad == 1 and kv_loc <= 2 and max_phys >= 2048) else
             24 if (T_pad == 2 and kv_loc <= 2 and max_phys >= 2048) else
             16 if T_pad in (1, 2, 3, 4) else 1)
    if use_kv_q8:
      assert kvs_in is not None
      is_paged = use_paged_kv
      eff_phys = pool_phys if is_paged else max_phys
      eff_kg = pool_kg if is_paged else N_kg
      eff_kp = pool_kp if is_paged else N_pools
      bt_arg = (bt_prefill_by_dev[d_i],) if is_paged else ()
      k_qk = QK.gfx900_qk_norm_rope_kv_q8(h_loc, kv_loc, c.head_dim, c.rope_dim, T_pad, eff_phys, f_len, eps=c.norm_eps,
                                         qg_dt=qg.dtype, k_dt=k.dtype, v_dt=v.dtype, wq_dt=w_q.dtype, wk_dt=w_k.dtype,
                                         paged=is_paged, max_pages=max_pages)
      q_f16, assigned_kv, assigned_kv_s = ops.run_uop(
        k_qk, (_alloc((1, h_loc, T_pad, c.head_dim), dtypes.half, ax=ax_a1, d=d_i), kv_in, kvs_in),
        qg, k, v, w_q, w_k, frq_t, start_pos, T, *bt_arg)
      if use_idx:
        assert iq_in is not None and ik_in is not None and kg_in is not None and kp_in is not None
        w_iq, w_ik = weights[p+"indexer.q_norm.weight"], weights[p+"indexer.k_norm.weight"]
        k_qn = QK.qsa_q_norm_k_store(c.indexer_n_heads, c.indexer_head_dim, c.rope_dim, T_pad, eff_kg, f_len, eps=c.norm_eps,
                                     iq_dt=iq_in.dtype, ik_dt=ik_in.dtype, wq_dt=w_iq.dtype, paged=is_paged, max_pages=max_pages)
        iq, kg_up = ops.run_uop(k_qn, (_alloc((1, T_pad, c.indexer_n_heads, c.indexer_head_dim), dtypes.half, d=d_i), kg_in),
                                iq_in, ik_in, w_iq, frq_t, start_pos, T, *bt_arg)
        k_pk = QK.qsa_pool_k(c.indexer_head_dim, kp_i, c.rope_dim, T_pad, eff_kp, eff_kg, f_len, eps=c.norm_eps, wk_dt=w_ik.dtype,
                             paged=is_paged, max_pages=max_pages)
        (kp_up,) = ops.run_uop(k_pk, (kp_in,), kg_up, w_ik, frq_t, start_pos, T, *bt_arg)
        k_sc = (QK.gfx900_qsa_scores_tiled(T_pad, c.indexer_n_heads, c.indexer_head_dim, N_pools, kp_i, K_pools,
                                           paged=is_paged, max_pages=max_pages, N_p_phys=eff_kp)
                if (tgt == (9, 0, 0) and getenv("GFX900_QSA_SCORES_TILED", 1) and T_pad >= 32 and T_pad % 32 == 0 and c.indexer_head_dim == 128)
                else QK.qsa_scores(T_pad, c.indexer_n_heads, c.indexer_head_dim, N_pools, kp_i, K_pools,
                                   paged=is_paged, max_pages=max_pages, N_p_phys=eff_kp))
        (sc,) = ops.run_uop(k_sc, (_alloc((T_pad, N_pools), d=d_i),), iq, kp_up, start_pos, T, *bt_arg)
        req_sg = int(GFX900_QSA_SEL_GROUP.value)
        use_fast_sp = (C_qsa == 1) and bool(getenv("GFX900_FAST_PREFILL", 1)) and 1 <= G_qsa <= 16
        sel_group = (req_sg if (use_fast_sp and req_sg in (2, 4) and T_pad >= 64 and T_pad % req_sg == 0 and G_qsa <= 4) else
                     2 if (use_fast_sp and req_sg >= 2 and T_pad >= 64 and T_pad % 2 == 0 and 5 <= G_qsa <= 8) else 1)
        (sel_p,) = ops.run_uop(QK.qsa_indexer_topk(T_pad, N_pools, kp_i, K_pools, sel_group=sel_group),
                               (_alloc((1, T_pad, K_pools), dtypes.int32, d=d_i),), sc, start_pos, T)
        if C_qsa > 1:
          part, stats = ops.run_uop(
            QK.gfx900_qsa_flash_decode_q8(kv_loc, G_qsa, c.head_dim, eff_phys, kp_i, K_pools, N_pools, C_qsa,
                                          T_pad=T_pad, paged=is_paged, max_pages=max_pages),
            (_alloc((1, h_loc, T_pad * C_qsa, c.head_dim), dtypes.half, ax=ax_a1, d=d_i),
             _alloc((1, h_loc, T_pad * C_qsa, 2), ax=ax_a1, d=d_i)), q_f16, assigned_kv, assigned_kv_s, sel_p, start_pos, *bt_arg)
          (attn,) = ops.run_uop(QK.qsa_flash_combine(h_loc, c.head_dim, C_qsa, T_pad),
                                (_alloc((1, h_loc, T_pad, c.head_dim), ax=ax_a1, d=d_i),), part, stats)
        else:
          k_sp = QK.gfx900_qsa_flash_prefill_q8(kv_loc, G_qsa, c.head_dim, T_pad, eff_phys, kp_i, K_pools, N_pools,
                                                skip_sparse=use_fast_sp, paged=is_paged, max_pages=max_pages)
          (attn,) = ops.run_uop(k_sp, (_alloc((1, h_loc, T_pad, c.head_dim), ax=ax_a1, d=d_i),),
                                q_f16, assigned_kv, assigned_kv_s, sel_p, start_pos, T, *bt_arg)
          if use_fast_sp:
            k_sp2 = QK.gfx900_qsa_flash_sparse_prefill_q8(kv_loc, G_qsa, c.head_dim, T_pad, eff_phys, kp_i, K_pools, N_pools,
                                                          paged=is_paged, max_pages=max_pages, sel_group=sel_group)
            (attn,) = ops.run_uop(k_sp2, (attn,), q_f16, assigned_kv, assigned_kv_s, sel_p, start_pos, T, *bt_arg)
      elif C_qsa > 1:
        part, stats = ops.run_uop(
          QK.gfx900_qsa_flash_decode_q8(kv_loc, G_qsa, c.head_dim, eff_phys, kp_i, K_pools, N_pools, C_qsa,
                                        dense_only=True, T_pad=T_pad, paged=is_paged, max_pages=max_pages),
          (_alloc((1, h_loc, T_pad * C_qsa, c.head_dim), dtypes.half, ax=ax_a1, d=d_i),
           _alloc((1, h_loc, T_pad * C_qsa, 2), ax=ax_a1, d=d_i)),
          q_f16, assigned_kv, assigned_kv_s, start_pos, *bt_arg)
        (attn,) = ops.run_uop(QK.qsa_flash_combine(h_loc, c.head_dim, C_qsa, T_pad),
                              (_alloc((1, h_loc, T_pad, c.head_dim), ax=ax_a1, d=d_i),), part, stats)
      else:
        k_sp = QK.gfx900_qsa_flash_prefill_q8(kv_loc, G_qsa, c.head_dim, T_pad, eff_phys, kp_i, K_pools, N_pools,
                                              dense_only=True, paged=is_paged, max_pages=max_pages)
        (attn,) = ops.run_uop(k_sp, (_alloc((1, h_loc, T_pad, c.head_dim), ax=ax_a1, d=d_i),),
                              q_f16, assigned_kv, assigned_kv_s, start_pos, T, *bt_arg)
    else:
      k_qk = QK.qk_norm_rope_kv(h_loc, kv_loc, c.head_dim, c.rope_dim, T_pad, max_phys, f_len, eps=c.norm_eps,
                                qg_dt=qg.dtype, k_dt=k.dtype, v_dt=v.dtype, wq_dt=w_q.dtype, wk_dt=w_k.dtype)
      q_f16, assigned_kv = ops.run_uop(k_qk, (_alloc((1, h_loc, T_pad, c.head_dim), dtypes.half, ax=ax_a1, d=d_i), kv_in),
                                       qg, k, v, w_q, w_k, frq_t, start_pos, T)
      if use_idx:
        assert iq_in is not None and ik_in is not None and kg_in is not None and kp_in is not None
        w_iq, w_ik = weights[p+"indexer.q_norm.weight"], weights[p+"indexer.k_norm.weight"]
        k_qn = QK.qsa_q_norm_k_store(c.indexer_n_heads, c.indexer_head_dim, c.rope_dim, T_pad, N_kg, f_len, eps=c.norm_eps,
                                     iq_dt=iq_in.dtype, ik_dt=ik_in.dtype, wq_dt=w_iq.dtype)
        iq, kg_up = ops.run_uop(k_qn, (_alloc((1, T_pad, c.indexer_n_heads, c.indexer_head_dim), dtypes.half, d=d_i), kg_in),
                                iq_in, ik_in, w_iq, frq_t, start_pos, T)
        k_pk = QK.qsa_pool_k(c.indexer_head_dim, kp_i, c.rope_dim, T_pad, N_pools, N_kg, f_len, eps=c.norm_eps, wk_dt=w_ik.dtype)
        (kp_up,) = ops.run_uop(k_pk, (kp_in,), kg_up, w_ik, frq_t, start_pos, T)
        k_sc = (QK.gfx900_qsa_scores_tiled if (tgt == (9, 0, 0) and getenv("GFX900_QSA_SCORES_TILED", 1) and T_pad >= 32 and T_pad % 32 == 0 and c.indexer_head_dim == 128)
                else QK.qsa_scores_wmma if (arch == 11 and T_pad >= 16) else QK.qsa_scores)(
          T_pad, c.indexer_n_heads, c.indexer_head_dim, N_pools, kp_i, K_pools)
        (sc,) = ops.run_uop(k_sc, (_alloc((T_pad, N_pools), d=d_i),), iq, kp_up, start_pos, T)
        (sel_p,) = ops.run_uop(QK.qsa_indexer_topk(T_pad, N_pools, kp_i, K_pools),
                               (_alloc((1, T_pad, K_pools), dtypes.int32, d=d_i),), sc, start_pos, T)
        if C_qsa > 1:
          part, stats = ops.run_uop(QK.qsa_flash_partial(kv_loc, G_qsa, c.head_dim, T_pad, max_phys, kp_i, K_pools, N_pools, C_qsa, True),
                                    (_alloc((1, h_loc, T_pad * C_qsa, c.head_dim), dtypes.half, ax=ax_a1, d=d_i),
                                     _alloc((1, h_loc, T_pad * C_qsa, 2), ax=ax_a1, d=d_i)), q_f16, assigned_kv, sel_p, start_pos, T)
          (attn,) = ops.run_uop(QK.qsa_flash_combine(h_loc, c.head_dim, C_qsa, T_pad),
                                (_alloc((1, h_loc, T_pad, c.head_dim), ax=ax_a1, d=d_i),), part, stats)
        else:
          if (tgt == (9, 0, 0) and getenv("GFX900_FAST_PREFILL", 1) and T_pad >= 64 and T_pad % 64 == 0 and c.head_dim == 256
              and not attn_kv_sh):
            use_fast_sp = 1 <= G_qsa <= 16
            q_u16, kv_u16 = q_f16.bitcast(dtypes.uint16), assigned_kv.bitcast(dtypes.uint16)
            k_sp = QK.gfx900_qsa_flash_prefill(kv_loc, G_qsa, c.head_dim, T_pad, max_phys, kp_i, K_pools, N_pools, skip_sparse=use_fast_sp)
            (attn,) = ops.run_uop(k_sp, (_alloc((1, h_loc, T_pad, c.head_dim), ax=ax_a1, d=d_i),), q_u16, kv_u16, sel_p, start_pos, T)
            if use_fast_sp:
              k_sp2 = QK.gfx900_qsa_flash_sparse_prefill(kv_loc, G_qsa, c.head_dim, T_pad, max_phys, kp_i, K_pools, N_pools)
              (attn,) = ops.run_uop(k_sp2, (attn,), q_u16, kv_u16, sel_p, start_pos, T)
          else:
            k_sp = (QK.qsa_flash_wmma(kv_loc, G_qsa, c.head_dim, T_pad, max_phys, kp_i, K_pools, N_pools)
                    if (arch == 11 and T_pad > 1 and 2 <= G_qsa <= 16 and c.head_dim >= 128 and c.head_dim % 128 == 0) else
                    QK.qsa_flash_partial(kv_loc, G_qsa, c.head_dim, T_pad, max_phys, kp_i, K_pools, N_pools, 1, False))
            (attn,) = ops.run_uop(k_sp, (_alloc((1, h_loc, T_pad, c.head_dim), ax=ax_a1, d=d_i),), q_f16, assigned_kv, sel_p, start_pos, T)
      else:
        attn = unwrap(ops.flash_attn(q_f16, assigned_kv.transpose(0, 1), (start_pos,), sw=0, causal=True, ring=0, q_len=T))
    return attn, (assigned_kv, assigned_kv_s, kg_up, kp_up)

  def _attn_sub(i:int, p:str, h:Tensor, d_i:str|tuple[str, ...], frq_t:Tensor, T:int|UOp, T_pad:int, h_dt:DType, start_pos:int|UOp,
                bank:_SlotBank=bank0, kv_state:tuple[Tensor, Tensor|None, Tensor|None, Tensor|None]|None=None,
                sp_t_loc:int=0) -> tuple[Tensor, tuple[Tensor, Tensor|None, Tensor|None, Tensor|None]]:
    ax_a2 = 2 if attn_q_sh else None
    qg = _lin(p+"attn_q.weight", h, T)
    if T_pad in (1, 2, 3, 4) and (kv := _dual_dec(p+"attn_k.weight", p+"attn_v.weight", h, kv_loc * c.head_dim, False, T_pad)) is not None: k, v = kv
    else: k, v = _lin(p+"attn_k.weight", h, T), _lin(p+"attn_v.weight", h, T)
    iq_in = _lin(p+"indexer.q_proj.weight", h, T) if use_idx else None
    ik_in = _lin(p+"indexer.k_proj.weight", h, T) if use_idx else None
    attn, kv_out = _attn_core(i, p, qg, k, v, iq_in, ik_in, d_i, frq_t, T, T_pad, start_pos, bank, kv_state=kv_state)
    k_ag = K.attn_gate(h_loc, c.head_dim, T_pad, attn_dt=attn.dtype, gate_dt=qg.dtype, out_dt=h_dt, interleaved_qg=True)
    (ag,) = ops.run_uop(k_ag, (_alloc((1, T_pad, h_loc * c.head_dim), h_dt, ax=ax_a2, d=d_i),), attn, qg, T)
    return _attn_out(p, ag, T, T_pad, d_i, sp_t_loc=sp_t_loc), kv_out

  def _attn_sub_batch(i:int, p:str, h:Tensor, d_i:str|tuple[str, ...], frq_t:Tensor, B:int,
                      slot_ids:tuple[int, ...], sps:Sequence[int|UOp]) -> Tensor:
    ax_a2 = 2 if attn_q_sh else None
    qg = _lin(p+"attn_q.weight", h, B)
    if (kv := _dual_dec(p+"attn_k.weight", p+"attn_v.weight", h, kv_loc * c.head_dim, False, B)) is not None: k, v = kv
    else: k, v = _lin(p+"attn_k.weight", h, B), _lin(p+"attn_v.weight", h, B)
    iq_in = _lin(p+"indexer.q_proj.weight", h, B) if use_idx else None
    ik_in = _lin(p+"indexer.k_proj.weight", h, B) if use_idx else None
    attn_parts = []
    for bi, s in enumerate(slot_ids):
      qg_s, k_s, v_s = qg[:, bi:bi+1].contiguous(), k[:, bi:bi+1].contiguous(), v[:, bi:bi+1].contiguous()
      iq_s = iq_in[:, bi:bi+1].contiguous() if iq_in is not None else None
      ik_s = ik_in[:, bi:bi+1].contiguous() if ik_in is not None else None
      attn_s, _ = _attn_core(i, p, qg_s, k_s, v_s, iq_s, ik_s, d_i, frq_t, 1, 1, sps[bi], banks[s])
      attn_parts.append(attn_s)
    attn = Tensor.cat(*attn_parts, dim=2).contiguous()
    k_ag = K.attn_gate(h_loc, c.head_dim, B, attn_dt=attn.dtype, gate_dt=qg.dtype, out_dt=dtypes.float32, interleaved_qg=True)
    (ag,) = ops.run_uop(k_ag, (_alloc((1, B, h_loc * c.head_dim), dtypes.float32, ax=ax_a2, d=d_i),), attn, qg, B)
    return _attn_out(p, ag, B, B, d_i)

  def _attn_sub_paged_batch(i:int, p:str, h:Tensor, d_i:str|tuple[str, ...], frq_t:Tensor, B:int,
                            pos_i:Tensor, bt_i:Tensor, max_pos:int|UOp,
                            kv_state:tuple[Tensor, Tensor|None, Tensor|None, Tensor|None]|None=None,
                            return_kv:bool=False) -> Tensor|tuple[Tensor, tuple[Tensor, Tensor|None, Tensor|None, Tensor|None]]:
    ax_a1, ax_a2 = (1, 2) if attn_q_sh else (None, None)
    kv_in, kvs_in, kg_in, kp_in = (shared_kvs[i], shared_kv_scales[i], shared_kgs.get(i), shared_kps.get(i)) if kv_state is None else kv_state
    assert kvs_in is not None
    qg = _lin(p+"attn_q.weight", h, B)
    if (kv := _dual_dec(p+"attn_k.weight", p+"attn_v.weight", h, kv_loc * c.head_dim, False, B)) is not None: k, v = kv
    else: k, v = _lin(p+"attn_k.weight", h, B), _lin(p+"attn_v.weight", h, B)
    iq_in = _lin(p+"indexer.q_proj.weight", h, B) if use_idx else None
    ik_in = _lin(p+"indexer.k_proj.weight", h, B) if use_idx else None
    w_q, w_k = weights[p+"attn_q_norm.weight"], weights[p+"attn_k_norm.weight"]
    G_qsa = h_loc // kv_loc
    C_qsa = (48 if (B == 1 and kv_loc <= 2 and max_phys >= 2048) else
             24 if (B == 2 and kv_loc <= 2 and max_phys >= 2048) else 16)
    k_qk = QK.gfx900_qk_norm_rope_kv_q8(h_loc, kv_loc, c.head_dim, c.rope_dim, B, pool_phys, f_len, eps=c.norm_eps,
                                       qg_dt=qg.dtype, k_dt=k.dtype, v_dt=v.dtype, wq_dt=w_q.dtype, wk_dt=w_k.dtype,
                                       paged=True, batched=True, max_pages=max_pages)
    q_f16, assigned_kv, assigned_kv_s = ops.run_uop(
      k_qk, (_alloc((1, h_loc, B, c.head_dim), dtypes.half, ax=ax_a1, d=d_i), kv_in, kvs_in),
      qg, k, v, w_q, w_k, frq_t, pos_i, bt_i)
    kg_up: Tensor|None = None
    kp_up: Tensor|None = None
    if use_idx:
      assert iq_in is not None and ik_in is not None and kg_in is not None and kp_in is not None
      w_iq, w_ik = weights[p+"indexer.q_norm.weight"], weights[p+"indexer.k_norm.weight"]
      k_qn = QK.qsa_q_norm_k_store(c.indexer_n_heads, c.indexer_head_dim, c.rope_dim, B, pool_kg, f_len, eps=c.norm_eps,
                                   iq_dt=iq_in.dtype, ik_dt=ik_in.dtype, wq_dt=w_iq.dtype,
                                   paged=True, batched=True, max_pages=max_pages)
      iq, kg_up = ops.run_uop(k_qn, (_alloc((1, B, c.indexer_n_heads, c.indexer_head_dim), dtypes.half, d=d_i), kg_in),
                              iq_in, ik_in, w_iq, frq_t, pos_i, bt_i)
      k_pk = QK.qsa_pool_k(c.indexer_head_dim, kp_i, c.rope_dim, B, pool_kp, pool_kg, f_len, eps=c.norm_eps, wk_dt=w_ik.dtype,
                           paged=True, batched=True, max_pages=max_pages)
      (kp_up,) = ops.run_uop(k_pk, (kp_in,), kg_up, w_ik, frq_t, pos_i, bt_i)
      k_sc = QK.qsa_scores(B, c.indexer_n_heads, c.indexer_head_dim, N_pools, kp_i, K_pools,
                           paged=True, batched=True, max_pages=max_pages, N_p_phys=pool_kp)
      (sc,) = ops.run_uop(k_sc, (_alloc((B, N_pools), d=d_i),), iq, kp_up, max_pos, pos_i, bt_i)
      (sel_p,) = ops.run_uop(QK.qsa_indexer_topk(B, N_pools, kp_i, K_pools, batched=True),
                             (_alloc((1, B, K_pools), dtypes.int32, d=d_i),), sc, max_pos, pos_i)
      part, stats = ops.run_uop(
        QK.gfx900_qsa_flash_decode_q8(kv_loc, G_qsa, c.head_dim, pool_phys, kp_i, K_pools, N_pools, C_qsa,
                                      T_pad=B, paged=True, batched=True, max_pages=max_pages),
        (_alloc((1, h_loc, B * C_qsa, c.head_dim), dtypes.half, ax=ax_a1, d=d_i),
         _alloc((1, h_loc, B * C_qsa, 2), ax=ax_a1, d=d_i)), q_f16, assigned_kv, assigned_kv_s, sel_p, pos_i, bt_i)
    else:
      part, stats = ops.run_uop(
        QK.gfx900_qsa_flash_decode_q8(kv_loc, G_qsa, c.head_dim, pool_phys, kp_i, K_pools, N_pools, C_qsa,
                                      dense_only=True, T_pad=B, paged=True, batched=True, max_pages=max_pages),
        (_alloc((1, h_loc, B * C_qsa, c.head_dim), dtypes.half, ax=ax_a1, d=d_i),
         _alloc((1, h_loc, B * C_qsa, 2), ax=ax_a1, d=d_i)), q_f16, assigned_kv, assigned_kv_s, pos_i, bt_i)
    (attn,) = ops.run_uop(QK.qsa_flash_combine(h_loc, c.head_dim, C_qsa, B),
                          (_alloc((1, h_loc, B, c.head_dim), ax=ax_a1, d=d_i),), part, stats)
    k_ag = K.attn_gate(h_loc, c.head_dim, B, attn_dt=attn.dtype, gate_dt=qg.dtype, out_dt=dtypes.float32, interleaved_qg=True)
    (ag,) = ops.run_uop(k_ag, (_alloc((1, B, h_loc * c.head_dim), dtypes.float32, ax=ax_a2, d=d_i),), attn, qg, B)
    sub = _attn_out(p, ag, B, B, d_i)
    if return_kv: return sub, (assigned_kv, assigned_kv_s, kg_up, kp_up)
    return sub

  def _moe_sub(p:str, h:Tensor, d_i:str|tuple[str, ...], T:int|UOp, T_pad:int, h_dt:DType, sp_t_loc:int=0) -> tuple[Tensor, bool, Tensor, Tensor|None]:
    r_logits = _lin(p+"ffn_gate_inp.weight", h, T)
    k_tk = QK.moe_topk_softmax(num_experts, c.num_experts_per_tok, T_pad, lg_dt=r_logits.dtype)
    sel, probs = ops.run_uop(k_tk, (_alloc((1, T_pad, c.num_experts_per_tok), dtypes.int32, d=d_i),
                                    _alloc((1, T_pad, c.num_experts_per_tok), d=d_i)), r_logits, T)
    he, rt_outs = h.unsqueeze(2), None
    mp_g, mp_u = moe_packed.get(p+"ffn_gate_exps.weight"), moe_packed.get(p+"ffn_up_exps.weight")
    wg_t, wu_t = weights[p+"ffn_gate_exps.weight"], weights[p+"ffn_up_exps.weight"]
    use_soa = p in soa_prefixes
    ep_mo = wg_t.uop.axis == 0
    moe_dual_pf = bool(getenv("GFX900_MOE_DUAL_PREFILL", 0))
    if (T_pad in (1, 2, 3, 4, 6) and tgt == (9, 0, 0) and getenv("GFX900_MOE_SWIGLU", 1)
        and mp_g is not None and mp_u is not None and mp_g[0] == mp_u[0] and mp_g[0] in (14, 8) and D == 2048
        and wg_t.uop.axis in (None, 0) and wu_t.uop.axis == wg_t.uop.axis and D <= 2048):
      h_exp_loc, ne_loc = int(wg_t.shape[1]), int(wg_t.uop.shard_shape[0])
      rb_m = int(prod(int(d0) for d0 in mp_g[1].uop.max_shard_shape))
      k_md = K.gfx900_moe_dual_swiglu(ne_loc, c.num_experts_per_tok, h_exp_loc, D, mp_g[0], rb_m, T_pad, ndev=ndev if ep_mo else 1, soa=use_soa)
      (x_mid,) = ops.run_uop(k_md, (_alloc((1, T_pad, c.num_experts_per_tok, h_exp_loc), ax=0 if ep_mo else None, d=d_i),),
                             mp_g[1], mp_u[1], sel, h)
      if ep_mo: x_mid = x_mid.reshape(ndev, 1, T_pad, c.num_experts_per_tok, h_exp_loc)
    elif ((use_soa or (T_pad >= 512 and not ep_mo)) and T_pad >= 4 and tgt == (9, 0, 0) and getenv("GFX900_FAST_PREFILL", 1)
          and mp_g is not None and mp_u is not None and mp_g[0] == 14 and mp_u[0] == 14
          and (wg_t.uop.axis in (None, 0) if use_soa else wg_t.uop.axis is None) and wu_t.uop.axis == wg_t.uop.axis
          and int(wg_t.shape[2]) % 256 == 0 and int(wg_t.shape[1]) % (32 if moe_dual_pf else 128) == 0):
      ne_loc_rt = int(wg_t.uop.shard_shape[0])
      nd_ep = ndev if ep_mo else 1
      ax_ep = 0 if ep_mo else None
      bm_rt = 16 if use_soa else 32
      k_rt, mt_rt = K.gfx900_moe_route(T_pad * c.num_experts_per_tok, ne_loc_rt, bm_rt, ndev=nd_ep)
      rt_outs = ops.run_uop(k_rt, (_alloc((T_pad * c.num_experts_per_tok,), dtypes.int32, ax=ax_ep, d=d_i),
                                   _alloc((mt_rt,), dtypes.int32, ax=ax_ep, d=d_i), _alloc((mt_rt,), dtypes.int32, ax=ax_ep, d=d_i),
                                   _alloc((mt_rt,), dtypes.int32, ax=ax_ep, d=d_i), _alloc((2,), dtypes.int32, ax=ax_ep, d=d_i)), sel.flatten())
      rb_g = int(prod(int(d0) for d0 in mp_g[1].uop.max_shard_shape))
      rb_u = int(prod(int(d0) for d0 in mp_u[1].uop.max_shard_shape))
      moe_v3 = bool(getenv("GFX900_MOE_V3", 0))
      moe_gu_fuse = bool(getenv("GFX900_MOE_GU_FUSE", 1))
      mp_d_chk, wd_t_chk = moe_packed.get(p+"ffn_down_exps.weight"), weights[p+"ffn_down_exps.weight"]
      down_is_q6 = (mp_d_chk is not None and mp_d_chk[0] == 14 and wd_t_chk.uop.axis is None
                    and int(wd_t_chk.shape[1]) % 128 == 0 and int(wd_t_chk.shape[2]) % 256 == 0)
      def _moe_x_in(t:Tensor, rows:int, cols:int, want_dt:DType, as_u16:bool=False) -> Tensor:
        if t.dtype == want_dt and t.uop.has_buffer_identity(after_ok=True):
          r = t.reshape(rows, cols)
        else:
          r = (t.half() if want_dt == dtypes.half else t.float()).reshape(rows, cols).contiguous()
        return r.bitcast(dtypes.uint16) if (as_u16 and want_dt == dtypes.half) else r
      if use_soa:
        h_in_dt = dtypes.half if h.dtype == dtypes.half else dtypes.float32
        h_m = _moe_x_in(h, T_pad, D, h_in_dt)
        x_mid_dt = dtypes.half
        k_mgu = K.gfx900_moe_q6_soa(T_pad, c.num_experts_per_tok, 1, ne_loc_rt, int(wg_t.shape[1]), int(wg_t.shape[2]),
                                    rb_g, rb_u, mt_rt, bm=bm_rt, is_down=False, x_dt=h_in_dt, out_dt=x_mid_dt)
        (x_mid,) = ops.run_uop(k_mgu, (_alloc((1, T_pad, c.num_experts_per_tok, int(wg_t.shape[1])), x_mid_dt, ax=ax_ep, d=d_i),),
                               mp_g[1], mp_u[1], h_m, *rt_outs)
      elif moe_dual_pf:
        hf_m = _moe_x_in(h, T_pad, D, dtypes.float32)
        k_mdu = K.gfx900_moe_q6_dual_swiglu(T_pad, c.num_experts_per_tok, num_experts, int(wg_t.shape[1]), int(wg_t.shape[2]), rb_g, rb_u, mt_rt)
        (x_mid,) = ops.run_uop(k_mdu, (_alloc((1, T_pad, c.num_experts_per_tok, int(wg_t.shape[1])), d=d_i),), mp_g[1], mp_u[1], hf_m, *rt_outs)
      elif moe_v3:
        hh_m = _moe_x_in(h, T_pad, D, dtypes.half, as_u16=True)
        k_mg = K.gfx900_moe_q6_bn128_v3(T_pad, c.num_experts_per_tok, 1, num_experts, int(wg_t.shape[1]), int(wg_t.shape[2]), rb_g, mt_rt)
        k_mu = K.gfx900_moe_q6_bn128_v3(T_pad, c.num_experts_per_tok, 1, num_experts, int(wu_t.shape[1]), int(wu_t.shape[2]), rb_u, mt_rt)
        (ge,) = ops.run_uop(k_mg, (_alloc((1, T_pad, c.num_experts_per_tok, int(wg_t.shape[1])), d=d_i),), mp_g[1], hh_m, *rt_outs)
        (ue,) = ops.run_uop(k_mu, (_alloc((1, T_pad, c.num_experts_per_tok, int(wu_t.shape[1])), d=d_i),), mp_u[1], hh_m, *rt_outs)
        h_exp_loc, k_t = int(ge.shape[-1]), T_pad * c.num_experts_per_tok
        x_mid_dt = dtypes.half if down_is_q6 else dtypes.float32
        k_sw_e = QK.moe_swiglu(h_exp_loc, c.num_experts_per_tok, T_pad, gate_dt=ge.dtype, up_dt=ue.dtype, out_dt=x_mid_dt)
        (x_mid_f,) = ops.run_uop(k_sw_e, (_alloc((1, k_t, h_exp_loc), x_mid_dt, d=d_i),), ge.reshape(1, k_t, -1), ue.reshape(1, k_t, -1), T)
        x_mid = x_mid_f.reshape(1, T_pad, c.num_experts_per_tok, -1)
      elif moe_gu_fuse:
        h_in_dt = dtypes.half if h.dtype == dtypes.half else dtypes.float32
        h_m = _moe_x_in(h, T_pad, D, h_in_dt)
        x_mid_dt = dtypes.half if down_is_q6 else dtypes.float32
        k_mgu = K.gfx900_moe_q6_gu_swiglu(T_pad, c.num_experts_per_tok, num_experts, int(wg_t.shape[1]), int(wg_t.shape[2]),
                                          rb_g, rb_u, mt_rt, x_dt=h_in_dt, out_dt=x_mid_dt)
        (x_mid,) = ops.run_uop(k_mgu, (_alloc((1, T_pad, c.num_experts_per_tok, int(wg_t.shape[1])), x_mid_dt, d=d_i),),
                               mp_g[1], mp_u[1], h_m, *rt_outs)
      else:
        h_in_dt = dtypes.half if h.dtype == dtypes.half else dtypes.float32
        h_m = _moe_x_in(h, T_pad, D, h_in_dt)
        k_mg = K.gfx900_moe_q6_bn128(T_pad, c.num_experts_per_tok, 1, num_experts, int(wg_t.shape[1]), int(wg_t.shape[2]), rb_g, mt_rt, x_dt=h_in_dt)
        k_mu = K.gfx900_moe_q6_bn128(T_pad, c.num_experts_per_tok, 1, num_experts, int(wu_t.shape[1]), int(wu_t.shape[2]), rb_u, mt_rt, x_dt=h_in_dt)
        (ge,) = ops.run_uop(k_mg, (_alloc((1, T_pad, c.num_experts_per_tok, int(wg_t.shape[1])), d=d_i),), mp_g[1], h_m, *rt_outs)
        (ue,) = ops.run_uop(k_mu, (_alloc((1, T_pad, c.num_experts_per_tok, int(wu_t.shape[1])), d=d_i),), mp_u[1], h_m, *rt_outs)
        h_exp_loc, k_t = int(ge.shape[-1]), T_pad * c.num_experts_per_tok
        x_mid_dt = dtypes.half if down_is_q6 else dtypes.float32
        k_sw_e = QK.moe_swiglu(h_exp_loc, c.num_experts_per_tok, T_pad, gate_dt=ge.dtype, up_dt=ue.dtype, out_dt=x_mid_dt)
        (x_mid_f,) = ops.run_uop(k_sw_e, (_alloc((1, k_t, h_exp_loc), x_mid_dt, d=d_i),), ge.reshape(1, k_t, -1), ue.reshape(1, k_t, -1), T)
        x_mid = x_mid_f.reshape(1, T_pad, c.num_experts_per_tok, -1)
    else:
      ge, ue = _moe(p+"ffn_gate_exps.weight", sel, he), _moe(p+"ffn_up_exps.weight", sel, he)
      h_exp_loc, k_t = int(ge.uop.max_shard_shape[-1]), T_pad * c.num_experts_per_tok
      ep_sh = ge.ndim == 5
      k_sw_e = QK.moe_swiglu(h_exp_loc, c.num_experts_per_tok, T_pad, gate_dt=ge.dtype, up_dt=ue.dtype, out_dt=dtypes.float32)
      ax_sw = 0 if ep_sh else (2 if ge.uop.axis == 3 else None)
      ge_f, ue_f = (t.reshape(ndev if ep_sh else 1, k_t, -1) for t in (ge, ue))
      (x_mid_f,) = ops.run_uop(k_sw_e, (_alloc((1, k_t, h_exp_loc), ax=ax_sw, d=d_i),), ge_f, ue_f, T)
      x_mid = x_mid_f.reshape((ndev, 1, T_pad, c.num_experts_per_tok, -1) if ep_sh else (1, T_pad, c.num_experts_per_tok, -1))
    mp_d = moe_packed.get(p+"ffn_down_exps.weight")
    wd_t = weights[p+"ffn_down_exps.weight"]
    ep_dn = wd_t.uop.axis == 0
    if (T_pad in (1, 2, 3, 4, 6) and tgt == (9, 0, 0) and getenv("GFX900_FAST_DEC", 1) and mp_d is not None and mp_d[0] in (14, 8)
        and wd_t.uop.axis in (None, 0) and int(wd_t.shape[2]) == 512 and int(wd_t.shape[1]) % 8 == 0):
      ne_loc_d = int(wd_t.uop.shard_shape[0])
      rb_d = int(prod(int(d0) for d0 in mp_d[1].uop.max_shard_shape))
      k_mdf = K.gfx900_moe_down_fused(ne_loc_d, c.num_experts_per_tok, int(wd_t.shape[1]), int(wd_t.shape[2]), rb_d, mp_d[0], T_pad,
                                      ndev=ndev if ep_dn else 1, soa=use_soa)
      (x_down,) = ops.run_uop(k_mdf, (_alloc((1, T_pad, 1, int(wd_t.shape[1])), ax=0 if ep_dn else None, d=d_i),),
                              mp_d[1], sel, probs, x_mid)
      ep_red = True
    elif ((use_soa or (T_pad >= 512 and not ep_dn)) and T_pad >= 4 and tgt == (9, 0, 0) and getenv("GFX900_FAST_PREFILL", 1) and mp_d is not None and mp_d[0] == 14
          and (wd_t.uop.axis in (None, 0) if use_soa else wd_t.uop.axis is None) and wd_t.uop.axis == wg_t.uop.axis
          and int(wd_t.shape[1]) % 128 == 0 and int(wd_t.shape[2]) % 256 == 0 and rt_outs is not None):
      ne_loc_d = int(wd_t.uop.shard_shape[0])
      nd_ep_d = ndev if ep_dn else 1
      ax_ep_d = 0 if ep_dn else None
      rb_d = int(prod(int(d0) for d0 in mp_d[1].uop.max_shard_shape))
      xd_out_dt = dtypes.half if (use_soa and not ep_dn) else dtypes.float32
      if use_soa:
        xm_dt = dtypes.half if x_mid.dtype == dtypes.half else dtypes.float32
        k_md = K.gfx900_moe_q6_soa(T_pad, c.num_experts_per_tok, c.num_experts_per_tok, ne_loc_d,
                                   int(wd_t.shape[1]), int(wd_t.shape[2]), rb_d, rb_d, mt_rt, bm=bm_rt,
                                   is_down=True, x_dt=xm_dt, out_dt=xd_out_dt, ndev=nd_ep_d)
        xm_rows = nd_ep_d * T_pad * c.num_experts_per_tok
        if x_mid.dtype == xm_dt and x_mid.uop.has_buffer_identity(after_ok=True):
          xm_in = x_mid.reshape(xm_rows, int(wd_t.shape[2]))
        else:
          xm_in = (x_mid.half() if xm_dt == dtypes.half else x_mid.float()).reshape(xm_rows, int(wd_t.shape[2])).contiguous()
      elif getenv("GFX900_MOE_V3", 0):
        k_md = K.gfx900_moe_q6_bn128_v3(T_pad, c.num_experts_per_tok, c.num_experts_per_tok, num_experts,
                                        int(wd_t.shape[1]), int(wd_t.shape[2]), rb_d, mt_rt)
        if x_mid.dtype == dtypes.uint16 and x_mid.uop.has_buffer_identity(after_ok=True):
          xm_in = x_mid.reshape(T_pad * c.num_experts_per_tok, int(wd_t.shape[2]))
        elif x_mid.dtype == dtypes.half and x_mid.uop.has_buffer_identity(after_ok=True):
          xm_in = x_mid.reshape(T_pad * c.num_experts_per_tok, int(wd_t.shape[2])).bitcast(dtypes.uint16)
        else:
          xm_in = (x_mid if x_mid.dtype == dtypes.half else x_mid.half()).reshape(T_pad * c.num_experts_per_tok, int(wd_t.shape[2])).contiguous().bitcast(dtypes.uint16)
      else:
        xm_dt = dtypes.half if x_mid.dtype == dtypes.half else dtypes.float32
        k_md = K.gfx900_moe_q6_bn128(T_pad, c.num_experts_per_tok, c.num_experts_per_tok, num_experts,
                                     int(wd_t.shape[1]), int(wd_t.shape[2]), rb_d, mt_rt, x_dt=xm_dt)
        if x_mid.dtype == xm_dt and x_mid.uop.has_buffer_identity(after_ok=True):
          xm_in = x_mid.reshape(T_pad * c.num_experts_per_tok, int(wd_t.shape[2]))
        else:
          xm_in = (x_mid.half() if xm_dt == dtypes.half else x_mid.float()).reshape(T_pad * c.num_experts_per_tok, int(wd_t.shape[2])).contiguous()
      md_args = (mp_d[1], xm_in, *rt_outs, *((sel.flatten(),) if (use_soa and ep_dn) else ()))
      (x_down,) = ops.run_uop(k_md, (_alloc((1, T_pad, c.num_experts_per_tok, int(wd_t.shape[1])), xd_out_dt, ax=ax_ep_d, d=d_i),), *md_args)
      if ep_dn:
        x_down = (x_down.reshape(ndev, 1, T_pad, c.num_experts_per_tok, int(wd_t.shape[1])) * probs.unsqueeze(-1)).sum(-2, keepdim=True)
        ep_red = True
      else:
        ep_red = False
    else:
      x_down = _moe(p+"ffn_down_exps.weight", sel, x_mid)
      ep_red = x_down.ndim == 5
      if ep_red: x_down = (x_down * probs.unsqueeze(-1)).sum(-2, keepdim=True)
    sh_dim_loc, ax_sh = shared_expert_dim // (ndev if shexp_sh else 1), (2 if shexp_sh else None)
    if T_pad in (1, 2, 3, 4) and (sw_sh := _dual_dec(p+"ffn_gate_shexp.weight", p+"ffn_up_shexp.weight", h, sh_dim_loc, True, T_pad)) is not None:
      (sh_in,) = sw_sh
    else:
      sg_e, su_e = _lin(p+"ffn_gate_shexp.weight", h, T), _lin(p+"ffn_up_shexp.weight", h, T)
      (sh_in,) = ops.run_uop(QK.moe_swiglu(sh_dim_loc, 1, T_pad, gate_dt=sg_e.dtype, up_dt=su_e.dtype, out_dt=h_dt),
                             (_alloc((1, T_pad, sh_dim_loc), h_dt, ax=ax_sh, d=d_i),), sg_e, su_e, T)
    w_sg = weights[p+"ffn_gate_inp_shexp.weight"]
    def _shexp_gate_fn() -> Tensor:
      if (tgt == (9, 0, 0) and D % 256 == 0 and w_sg.uop.axis is None and w_sg.device == d_i
          and h.dtype in (dtypes.float32, dtypes.half, dtypes.bfloat16)
          and w_sg.dtype in (dtypes.float32, dtypes.half, dtypes.bfloat16)):
        return ops.run_uop(K.gfx900_shexp_gate(T_pad, D, h.dtype, w_sg.dtype),
                           (_alloc((1, T_pad, 1), dtypes.float32, d=d_i),), h, w_sg, T)[0]
      return (h.float() * w_sg.float()).sum(-1, keepdim=True).sigmoid()
    if ep_dn and shexp_sh:
      shexp_loc = _lin(p+"ffn_down_shexp.weight", sh_in, T, reduce=False)
      if sp_t_loc > 0:
        sg = _shexp_gate_fn()
        x_down = _reduce_scatter_sp(x_down.reshape(ndev, 1, T_pad, D), T_pad, sp_t_loc,
                                    shexp_loc=shexp_loc, sg=sg, vt=T)
      elif (p2p_ar_va is not None and T_pad in (1, 2, 3, 4) and x_down.dtype == dtypes.float32 and shexp_loc.dtype == dtypes.float32
            and h.dtype == dtypes.float32 and w_sg.dtype in (dtypes.float32, dtypes.half)):
        wsg_in = w_sg.bitcast(dtypes.uint16) if w_sg.dtype == dtypes.half else w_sg
        (x_down,) = ops.run_uop(K.gfx900_p2p_ar_moe_shexp(D, ndev, w_sg.dtype, T_pad), (_alloc((1, T_pad, 1, D), d=d_i),),
                                x_down, shexp_loc, h, wsg_in, p2p_ar_va)
      else:
        sg = _shexp_gate_fn()
        x_down = (x_down.reshape(ndev, 1, T_pad, D) + shexp_loc * sg.unsqueeze(0)).half().sum(0).unsqueeze(2)
      shexp: Tensor|None = None
    else:
      if ep_dn:
        if sp_t_loc > 0:
          x_down = _reduce_scatter_sp(x_down.reshape(ndev, 1, T_pad, D), T_pad, sp_t_loc, vt=T)
        else:
          x_down = ((x_down.half().sum(0) if (tgt == (9, 0, 0) or gdn_sh) else x_down.sum(0))
                    if x_down.ndim == 5 else x_down.reshape(ndev, 1, T_pad, 1, D).half().sum(0))
      elif sp_t_loc > 0:
        x_down = _shard_sp(x_down, T_pad, sp_t_loc)
      if shexp_sh:
        shexp_loc = _lin(p+"ffn_down_shexp.weight", sh_in, T, reduce=False)
        shexp = _reduce_scatter_sp(shexp_loc, T_pad, sp_t_loc, vt=T) if sp_t_loc > 0 else shexp_loc.half().sum(0)
      else:
        shexp = _lin(p+"ffn_down_shexp.weight", sh_in, T)
        if sp_t_loc > 0: shexp = _shard_sp(shexp, T_pad, sp_t_loc)
    return x_down, ep_red, probs, shexp

  def _run_blocks(x:Tensor, xn:Tensor|None, block_ids:Sequence[int], start_pos:int|UOp, T:int|UOp, T_pad:int,
                  save_snaps:bool=False, keep_all_last:bool=False, bank:_SlotBank=bank0,
                  rec_slot:int|UOp|None=None, x_out_buf:Tensor|None=None) -> tuple[Tensor, Tensor]:
    n_snap = (T_pad - 1) if save_snaps else 0
    h_dt = dtypes.half if T_pad >= 16 and T_pad % 16 == 0 else dtypes.float32
    seq_par = (sharded and ndev > 1 and x.uop.axis == 1)
    T_loc = int(x.uop.max_shard_shape[1]) if seq_par else T_pad
    T_sp = int(x.shape[1]) if seq_par else T_pad
    ax_sp = 1 if seq_par else None
    vt_mhc: int|UOp = T_loc if seq_par else T
    sp_t_loc = T_loc if seq_par else 0
    for i in block_ids:
      p, last, d_i = f"blk.{i}.", (i == c.n_blk - 1), layer_devs[i]
      if x.device != d_i:
        x = _pipe_to(x, d_i)
        xn = None if (T_pad >= 16 and T_pad % 16 == 0) else (_pipe_to(xn, d_i) if xn is not None else None)
      frq_t = frq_by_dev[d_i]
      if (pt := bank.ple_tables.get(i)) is not None:
        emb = pt.read(start_pos, T_pad, d_i).reshape(1, T_pad, -1).float()
        emb_in = _shard_sp(emb, T_pad, T_loc) if seq_par else emb
        pk, pv = _lin(p+"ple_key.weight", emb_in, vt_mhc).reshape(x.shape), _lin(p+"ple_value.weight", emb_in, vt_mhc)
        kq = _grouped_rmsnorm(pk, weights[p+"ple_norm_key.weight"]) * _grouped_rmsnorm(x, weights[p+"ple_norm_query.weight"])
        s = kq.sum(-1, keepdim=True) * (D ** -0.5)
        gated = (pv.unsqueeze(2) * (s.sign() * s.abs().clamp(min_=1e-6).sqrt()).sigmoid()).contiguous()
        nc_raw = _grouped_rmsnorm(gated, weights[p+"ple_norm_conv.weight"]).flatten(2)
        ps_t = bank.ple_states[i]
        nc_in = nc_raw.cast(ps_t.dtype)
        nc = _allgather_sp(nc_in, T_pad, T_loc, vt=T) if seq_par else nc_in
        if save_snaps and rec_slot is not None and i in bank.ple_snaps:
          rs_t = Tensor(rec_slot, device=d_i)
          ps_src = ps_t
          for _si in range(max_draft): ps_src = rs_t.eq(_si + 1).where(bank.ple_snaps[i][_si], ps_src)
        else:
          ps_src = ps_t
        pwin = Tensor(start_pos, device=d_i).eq(0).where(0, ps_src).cat(nc[:, :T], dim=1).pad_to((1, ple_hist + T_pad, C_hc * D)).contiguous()
        p_stores = [ps_t.uop.after(pwin.uop).store(pwin[:, T:T + ple_hist].uop)]
        if save_snaps and i in bank.ple_snaps:
          ps_stack = Tensor.stack(*[pwin[:, min(si + 1, T_pad - 1):min(si + 1, T_pad - 1) + ple_hist] for si in range(max_draft)], dim=0).contiguous()
          p_stores.append(bank.ple_snaps[i].uop.store(ps_stack.uop))
        pcw = weights[p+"ple_conv1d.weight"]
        pconv = functools.reduce(lambda a, b: a + b,
                                 (pwin[:, j * ple_dil:j * ple_dil + T_pad] * pcw[..., j] for j in range(c.ple_conv_kernel))).silu()
        pconv_in = _shard_sp(pconv, T_pad, T_loc) if seq_par else pconv
        x = Tensor((x + gated + pconv_in.reshape(x.shape)).contiguous().uop.after(*p_stores))
        w_an = weights[p+"hc_attn_norm.weight"]
        k_n0 = QK.hc_res_norm(C_hc, D, T_loc, mode=0, eps=c.norm_eps, x_dt=x.dtype, w_dt=w_an.dtype, xn_dt=h_dt)
        (xn,) = ops.run_uop(k_n0, (_alloc((1, T_loc, C_hc * D), h_dt, ax=ax_sp, d=d_i),), x, w_an, vt_mhc)
      elif xn is None:
        w_an = weights[p+"hc_attn_norm.weight"]
        k_n0 = QK.hc_res_norm(C_hc, D, T_loc, mode=0, eps=c.norm_eps, x_dt=x.dtype, w_dt=w_an.dtype, xn_dt=h_dt)
        (xn,) = ops.run_uop(k_n0, (_alloc((1, T_loc, C_hc * D), h_dt, ax=ax_sp, d=d_i),), x, w_an, vt_mhc)

      assert xn is not None
      h_a, di_a = _hc_mix(xn, p+"hc_attn_down_inject.weight", p+"hc_attn_up.weight", vt_mhc, T_loc, h_dt)
      h = _allgather_sp(h_a, T_pad, T_loc, vt=T) if seq_par else h_a
      if c.ssm_layers[i]:
        ax_g1, ax_g2 = (1, 2) if gdn_sh else (None, None)
        dtb, sa = weights[p+"ssm_dt.bias"], weights[p+"ssm_a"]
        p_q, p_ba = packed.get(p+"attn_qkv_gate.weight"), packed.get(p+"ssm_beta_alpha.weight")
        if (tgt == (9, 0, 0) and getenv("GFX900_FAST_DEC", 1) and getenv("GFX900_FUSE_QKVG_BA", 1)
            and T_pad in (1, 2, 3, 4) and isinstance(T, int) and T == T_pad
            and p+"attn_qkv_gate.weight" not in loras and p+"ssm_beta_alpha.weight" not in loras
            and p_q is not None and p_ba is not None and p_q[0] == 8 and p_ba[0] == 8
            and p_q[2] == 2048 and p_ba[2] == 2048 and p_q[4] == (0 if gdn_sh else None) and p_ba[4] == p_q[4]
            and p_q[1].device == p_ba[1].device == d_i and dtb.dtype == dtypes.float32 and sa.dtype == dtypes.float32):
          out_q_loc = p_q[3] // (ndev if gdn_sh else 1)
          rb_q = int(prod(int(d0) for d0 in p_q[1].uop.max_shard_shape))
          rb_ba = int(prod(int(d0) for d0 in p_ba[1].uop.max_shard_shape))
          hf = h if h.dtype == dtypes.float32 else h.float()
          k_qb = K.gfx900_q8_qkvg_ba(out_q_loc, n_v_gdn, 2048, rb_q, rb_ba, T_pad)
          qkvg, beta, alpha = ops.run_uop(k_qb, (_alloc((1, T_pad, out_q_loc), ax=ax_g2, d=d_i),
                                                 _alloc((1, n_v_gdn, T_pad), ax=ax_g1, d=d_i),
                                                 _alloc((1, n_v_gdn, T_pad, 1), ax=ax_g1, d=d_i)),
                                          p_q[1], p_ba[1], hf, dtb, sa)
          qkv_s = out_q_loc
        else:
          qkvg = _lin(p+"attn_qkv_gate.weight", h, T)
          qkv_s = int(qkvg.uop.max_shard_shape[-1])
          ba = _lin(p+"ssm_beta_alpha.weight", h, T)
          k_ba = QK.gdn_ba_act(n_v_gdn, T_pad, ba_dt=ba.dtype, dtb_dt=dtb.dtype, a_dt=sa.dtype)
          beta, alpha = ops.run_uop(k_ba, (_alloc((1, n_v_gdn, T_pad), ax=ax_g1, d=d_i),
                                           _alloc((1, n_v_gdn, T_pad, 1), ax=ax_g1, d=d_i)), ba, dtb, sa, T)
        cw_s = weights[p+"ssm_conv1d.weight"].flatten(1)
        if save_snaps:
          use_rs = rec_slot is not None
          k_cqk = QK.gdn_conv_qknorm(n_k_gdn, n_v_gdn, c.head_k_dim, c.conv_kernel, T_pad,
                                     qkv_dt=qkvg.dtype, w_dt=cw_s.dtype, qkv_stride=qkv_s,
                                     save_snaps=n_snap, max_snaps=max_draft, use_rec_slot=use_rs)
          cqk_args = (qkvg, cw_s, start_pos, T, rec_slot) if use_rs else (qkvg, cw_s, start_pos, T)
          q, k, v, _, conv_sn_dep = ops.run_uop(k_cqk, (_alloc((1, n_k_gdn, T_pad, c.head_k_dim), ax=ax_g1, d=d_i),
                                                        _alloc((1, n_k_gdn, T_pad, c.head_k_dim), ax=ax_g1, d=d_i),
                                                        _alloc((1, n_v_gdn, T_pad, c.head_v_dim), ax=ax_g1, d=d_i),
                                                        bank.conv_states[i], bank.conv_snaps[i]),
                                                *cqk_args)
          k_gd = QK.gdn_gated_delta_snap(n_k_gdn, n_v_gdn, c.head_k_dim, c.head_v_dim, T_pad,
                                         dpp=(arch >= 11), max_snaps=max_draft, use_rec_slot=use_rs)
          gd_args = (q, k, v, beta, alpha, start_pos, rec_slot) if use_rs else (q, k, v, beta, alpha, start_pos)
          core, _, rec_sn_dep = ops.run_uop(k_gd, (_alloc((1, n_v_gdn, T_pad, c.head_v_dim), ax=ax_g1, d=d_i),
                                                   bank.rec_states[i], bank.rec_snaps[i]),
                                            *gd_args)
          core = Tensor(core.uop.after(_effect_dep(conv_sn_dep), _effect_dep(rec_sn_dep)))
        else:
          k_cqk = QK.gdn_conv_qknorm(n_k_gdn, n_v_gdn, c.head_k_dim, c.conv_kernel, T_pad,
                                     qkv_dt=qkvg.dtype, w_dt=cw_s.dtype, qkv_stride=qkv_s)
          q, k, v, _ = ops.run_uop(k_cqk, (_alloc((1, n_k_gdn, T_pad, c.head_k_dim), ax=ax_g1, d=d_i),
                                           _alloc((1, n_k_gdn, T_pad, c.head_k_dim), ax=ax_g1, d=d_i),
                                           _alloc((1, n_v_gdn, T_pad, c.head_v_dim), ax=ax_g1, d=d_i), bank.conv_states[i]),
                                   qkvg, cw_s, start_pos, T)
          if (tgt == (9, 0, 0) and getenv("GFX900_GDN_CHUNKED", 1) and T_pad >= 32 and T_pad % 16 == 0
              and c.head_k_dim == 128 and c.head_v_dim % 32 == 0):
            k_gdc = (QK.gfx900_gdn_chunked_fp16 if getenv("GFX900_GDN_FP16", 1) else QK.gfx900_gdn_chunked)(n_k_gdn, n_v_gdn, c.head_k_dim, c.head_v_dim, T_pad)
            core, _ = ops.run_uop(k_gdc, (_alloc((1, n_v_gdn, T_pad, c.head_v_dim), ax=ax_g1, d=d_i), bank.rec_states[i]),
                                  q, k, v, beta, alpha, start_pos, T)
          else:
            core = unwrap(ops.gated_delta(q, k, v, beta, alpha, bank.rec_states[i], start_pos, T))
        w_sn = weights[p+"ssm_norm.weight"]
        k_ng = QK.gdn_norm_gate(n_v_gdn, c.head_v_dim, T_pad, eps=c.norm_eps, gate_dt=qkvg.dtype, w_dt=w_sn.dtype,
                                out_dt=h_dt, gate_stride=qkv_s, gate_off=conv_ch_loc)
        (z,) = ops.run_uop(k_ng, (_alloc((1, T_pad, vd_loc), h_dt, ax=ax_g2, d=d_i),), core, qkvg, w_sn, T)
        if gdn_sh:
          sub_loc = _lin(p+"ssm_out.weight", z, T, reduce=False)
          if seq_par:
            sub = _reduce_scatter_sp(sub_loc, T_pad, T_loc, vt=T)
          elif p2p_ar_va is not None and T_pad in (1, 2, 3, 4) and sub_loc.dtype == dtypes.float32:
            (sub,) = ops.run_uop(K.gfx900_p2p_ar_f32(D, ndev, T_pad), (_alloc((1, T_pad, D), d=d_i),), sub_loc, p2p_ar_va)
          else:
            sub = sub_loc.half().sum(0)
        else:
          sub = _lin(p+"ssm_out.weight", z, T)
          if seq_par: sub = _shard_sp(sub, T_pad, T_loc)
      else:
        sub, _ = _attn_sub(i, p, h, d_i, frq_t, T, T_pad, h_dt, start_pos, bank=bank, sp_t_loc=sp_t_loc)

      w_fn = weights[p+"hc_ffn_norm.weight"]
      k_rf = QK.hc_res_norm(C_hc, D, T_loc, R_hc, int(di_a.shape[-1]), mode=1, eps=c.norm_eps,
                            x_dt=x.dtype, sub_dt=sub.dtype, di_dt=di_a.dtype, w_dt=w_fn.dtype, xn_dt=h_dt)
      x, xn = ops.run_uop(k_rf, (_alloc((1, T_loc, C_hc, D), ax=ax_sp, d=d_i), _alloc((1, T_loc, C_hc * D), h_dt, ax=ax_sp, d=d_i)),
                          x, sub, di_a, w_fn, vt_mhc)

      h_f, di_f = _hc_mix(xn, p+"hc_ffn_down_inject.weight", p+"hc_ffn_up.weight", vt_mhc, T_loc, h_dt)
      h = _allgather_sp(h_f, T_pad, T_loc, vt=T) if seq_par else h_f
      x_down, ep_red, probs, shexp = _moe_sub(p, h, d_i, T, T_pad, h_dt, sp_t_loc=sp_t_loc)
      w_sg = weights[p+"ffn_gate_inp_shexp.weight"]
      w_nx = w_nx_map[i]
      last_only = last and not keep_all_last and not seq_par
      xn_next_dt = dtypes.float32 if last else h_dt
      probs_in = _shard_sp(probs, T_pad, T_loc) if (seq_par and not ep_red) else probs
      h_mr = h_f if seq_par else h
      k_mr = QK.hc_moe_res_norm(1 if ep_red else c.num_experts_per_tok, C_hc, D, R_hc, T_loc, int(di_f.shape[-1]), last_only=last_only, eps=c.norm_eps,
                                x_dt=x.dtype, xd_dt=x_down.dtype, prob_dt=None if ep_red else probs_in.dtype,
                                sh_dt=None if shexp is None else shexp.dtype, h_dt=h_mr.dtype,
                                wsg_dt=w_sg.dtype, di_dt=di_f.dtype, wn_dt=w_nx.dtype, xn_dt=xn_next_dt)
      mr_in = (x, x_down, *(() if ep_red else (probs_in,)), *(() if shexp is None else (shexp, h_mr, w_sg)), di_f, w_nx, vt_mhc)
      if last_only: (xn,) = ops.run_uop(k_mr, (_alloc((1, 1, C_hc * D), xn_next_dt, d=d_i),), *mr_in)
      else:
        x_dst = x_out_buf if (last and x_out_buf is not None and not seq_par and x_out_buf.device == d_i) else _alloc((1, T_loc, C_hc, D), ax=ax_sp, d=d_i)
        x, xn = ops.run_uop(k_mr, (x_dst, _alloc((1, T_loc, C_hc * D), xn_next_dt, ax=ax_sp, d=d_i)), *mr_in)
    if seq_par:
      xn = _select_last_sp(xn, T, T_sp)
      if keep_all_last: x = _allgather_sp(x, T_pad, T_loc)
    assert xn is not None
    return x, xn

  def _run_blocks_batch(x:Tensor, xn:Tensor, block_ids:Sequence[int], slot_ids:tuple[int, ...], sps:Sequence[int|UOp]) -> tuple[Tensor, Tensor]:
    B = len(slot_ids)
    h_dt = dtypes.float32
    for i in block_ids:
      p, d_i = f"blk.{i}.", layer_devs[i]
      if x.device != d_i:
        x, xn = _pipe_to(x, d_i), _pipe_to(xn, d_i)
      frq_t = frq_by_dev[d_i]
      if i in bank0.ple_tables:
        emb_parts = [banks[s].ple_tables[i].read(sps[bi], 1, d_i).reshape(1, 1, -1).float() for bi, s in enumerate(slot_ids)]
        emb = Tensor.cat(*emb_parts, dim=1).contiguous()
        pk, pv = _lin(p+"ple_key.weight", emb, B).reshape(x.shape), _lin(p+"ple_value.weight", emb, B)
        kq = _grouped_rmsnorm(pk, weights[p+"ple_norm_key.weight"]) * _grouped_rmsnorm(x, weights[p+"ple_norm_query.weight"])
        s_g = kq.sum(-1, keepdim=True) * (D ** -0.5)
        gated = (pv.unsqueeze(2) * (s_g.sign() * s_g.abs().clamp(min_=1e-6).sqrt()).sigmoid()).contiguous()
        nc = _grouped_rmsnorm(gated, weights[p+"ple_norm_conv.weight"]).flatten(2)
        p_stores: list[UOp] = []
        pconv_parts: list[Tensor] = []
        pcw = weights[p+"ple_conv1d.weight"]
        for bi, s in enumerate(slot_ids):
          ps_t = banks[s].ple_states[i]
          nc_s = nc[:, bi:bi+1].cast(ps_t.dtype)
          pwin = Tensor(sps[bi]).eq(0).where(0, ps_t).cat(nc_s, dim=1).contiguous()
          p_stores.append(ps_t.uop.after(pwin.uop).store(pwin[:, 1:1 + ple_hist].uop))
          pconv_s = functools.reduce(lambda a, b: a + b,
                                     (pwin[:, j * ple_dil:j * ple_dil + 1] * pcw[..., j] for j in range(c.ple_conv_kernel))).silu()
          pconv_parts.append(pconv_s)
        pconv = Tensor.cat(*pconv_parts, dim=1)
        x = Tensor((x + gated + pconv.reshape(x.shape)).contiguous().uop.after(*p_stores))
        w_an = weights[p+"hc_attn_norm.weight"]
        k_n0 = QK.hc_res_norm(C_hc, D, B, mode=0, eps=c.norm_eps, x_dt=x.dtype, w_dt=w_an.dtype, xn_dt=h_dt)
        (xn,) = ops.run_uop(k_n0, (_alloc((1, B, C_hc * D), h_dt, d=d_i),), x, w_an, B)

      h, di_a = _hc_mix(xn, p+"hc_attn_down_inject.weight", p+"hc_attn_up.weight", B, B, h_dt)
      if c.ssm_layers[i]:
        ax_g1, ax_g2 = (1, 2) if gdn_sh else (None, None)
        qkvg = _lin(p+"attn_qkv_gate.weight", h, B)
        qkv_s = int(qkvg.uop.max_shard_shape[-1])
        ba = _lin(p+"ssm_beta_alpha.weight", h, B)
        dtb, sa = weights[p+"ssm_dt.bias"], weights[p+"ssm_a"]
        k_ba = QK.gdn_ba_act(n_v_gdn, B, ba_dt=ba.dtype, dtb_dt=dtb.dtype, a_dt=sa.dtype)
        beta, alpha = ops.run_uop(k_ba, (_alloc((1, n_v_gdn, B), ax=ax_g1, d=d_i), _alloc((1, n_v_gdn, B, 1), ax=ax_g1, d=d_i)), ba, dtb, sa, B)
        cw_s = weights[p+"ssm_conv1d.weight"].flatten(1)
        k_cqk = QK.gdn_conv_qknorm(n_k_gdn, n_v_gdn, c.head_k_dim, c.conv_kernel, 1,
                                   qkv_dt=qkvg.dtype, w_dt=cw_s.dtype, qkv_stride=qkv_s)
        core_parts: list[Tensor] = []
        for bi, s in enumerate(slot_ids):
          qkvg_s = qkvg[:, bi:bi+1].contiguous()
          beta_s = beta[:, :, bi:bi+1].contiguous()
          alpha_s = alpha[:, :, bi:bi+1, :].contiguous()
          q_s, k_s, v_s, conv_dep = ops.run_uop(k_cqk, (_alloc((1, n_k_gdn, 1, c.head_k_dim), ax=ax_g1, d=d_i),
                                                        _alloc((1, n_k_gdn, 1, c.head_k_dim), ax=ax_g1, d=d_i),
                                                        _alloc((1, n_v_gdn, 1, c.head_v_dim), ax=ax_g1, d=d_i),
                                                        banks[s].conv_states[i]),
                                                qkvg_s, cw_s, sps[bi], 1)
          core_s = unwrap(ops.gated_delta(q_s, k_s, v_s, beta_s, alpha_s, banks[s].rec_states[i], sps[bi], 1))
          core_parts.append(Tensor(core_s.uop.after(_effect_dep(conv_dep))))
        core = Tensor.cat(*core_parts, dim=2).contiguous()
        w_sn = weights[p+"ssm_norm.weight"]
        k_ng = QK.gdn_norm_gate(n_v_gdn, c.head_v_dim, B, eps=c.norm_eps, gate_dt=qkvg.dtype, w_dt=w_sn.dtype,
                                out_dt=h_dt, gate_stride=qkv_s, gate_off=conv_ch_loc)
        (z,) = ops.run_uop(k_ng, (_alloc((1, B, vd_loc), h_dt, ax=ax_g2, d=d_i),), core, qkvg, w_sn, B)
        sub = _lin(p+"ssm_out.weight", z, B, reduce=False).half().sum(0) if gdn_sh else _lin(p+"ssm_out.weight", z, B)
      else:
        sub = _attn_sub_batch(i, p, h, d_i, frq_t, B, slot_ids, sps)

      w_fn = weights[p+"hc_ffn_norm.weight"]
      k_rf = QK.hc_res_norm(C_hc, D, B, R_hc, int(di_a.shape[-1]), mode=1, eps=c.norm_eps,
                            x_dt=x.dtype, sub_dt=sub.dtype, di_dt=di_a.dtype, w_dt=w_fn.dtype, xn_dt=h_dt)
      x, xn = ops.run_uop(k_rf, (_alloc((1, B, C_hc, D), d=d_i), _alloc((1, B, C_hc * D), h_dt, d=d_i)), x, sub, di_a, w_fn, B)

      h, di_f = _hc_mix(xn, p+"hc_ffn_down_inject.weight", p+"hc_ffn_up.weight", B, B, h_dt)
      x_down, ep_red, probs, shexp = _moe_sub(p, h, d_i, B, B, h_dt)
      w_sg = weights[p+"ffn_gate_inp_shexp.weight"]
      w_nx = w_nx_map[i]
      k_mr = QK.hc_moe_res_norm(1 if ep_red else c.num_experts_per_tok, C_hc, D, R_hc, B, int(di_f.shape[-1]), last_only=False, eps=c.norm_eps,
                                x_dt=x.dtype, xd_dt=x_down.dtype, prob_dt=None if ep_red else probs.dtype,
                                sh_dt=None if shexp is None else shexp.dtype, h_dt=h.dtype,
                                wsg_dt=w_sg.dtype, di_dt=di_f.dtype, wn_dt=w_nx.dtype, xn_dt=dtypes.float32)
      mr_in = (x, x_down, *(() if ep_red else (probs,)), *(() if shexp is None else (shexp, h, w_sg)), di_f, w_nx, B)
      x, xn = ops.run_uop(k_mr, (_alloc((1, B, C_hc, D), d=d_i), _alloc((1, B, C_hc * D), dtypes.float32, d=d_i)), *mr_in)
    return x, xn

  def _place_meta(t:Tensor, dst:str|tuple[str, ...]) -> Tensor:
    if t.device == dst: return t
    if isinstance(dst, tuple): return t.shard(dst)
    return _pipe_to(t, dst)

  def _run_blocks_static_batch(x:Tensor, xn:Tensor, block_ids:Sequence[int], B:int,
                               slot_ids_t:Tensor, pos_t:Tensor, bt_t:Tensor, max_pos:int|UOp, T_ver:int=1) -> tuple[Tensor, Tensor]:
    T_tot = B * T_ver
    h_dt = dtypes.float32
    meta_by_dev: dict[str|tuple[str, ...], tuple[Tensor, Tensor, Tensor]] = {}
    def _meta(d_i:str|tuple[str, ...]) -> tuple[Tensor, Tensor, Tensor]:
      if (m := meta_by_dev.get(d_i)) is None:
        m = (_place_meta(slot_ids_t, d_i), _place_meta(pos_t, d_i), _place_meta(bt_t, d_i))
        meta_by_dev[d_i] = m
      return m
    for i in block_ids:
      p, d_i = f"blk.{i}.", layer_devs[i]
      if x.device != d_i:
        x, xn = _pipe_to(x, d_i), _pipe_to(xn, d_i)
      frq_t = frq_by_dev[d_i]
      sids_i, pos_i, bt_i = _meta(d_i)
      if (pt_b := batch_ple_tables.get(i)) is not None:
        emb = pt_b.read(0, T_tot, d_i).reshape(1, T_tot, -1).float()
        pk, pv = _lin(p+"ple_key.weight", emb, T_tot).reshape(x.shape), _lin(p+"ple_value.weight", emb, T_tot)
        kq = _grouped_rmsnorm(pk, weights[p+"ple_norm_key.weight"]) * _grouped_rmsnorm(x, weights[p+"ple_norm_query.weight"])
        s = kq.sum(-1, keepdim=True) * (D ** -0.5)
        gated = (pv.unsqueeze(2) * (s.sign() * s.abs().clamp(min_=1e-6).sqrt()).sigmoid()).contiguous()
        nc = _grouped_rmsnorm(gated, weights[p+"ple_norm_conv.weight"]).flatten(2)
        pcw = weights[p+"ple_conv1d.weight"]
        if T_ver > 1:
          k_ple = QK.ple_conv_batch_snap(C_hc, D, ple_hist, ple_dil, c.ple_conv_kernel, B, T_ver, n_slots, mtp_slots, max_draft,
                                         nc_dt=nc.dtype, w_dt=pcw.dtype)
          pconv, ple_dep, ple_sn_dep = ops.run_uop(k_ple, (_alloc((1, T_tot, C_hc * D), dtypes.float32, d=d_i),
                                                           ple_states_all[i], ple_snaps_all[i]),
                                                   nc, pcw, sids_i, pos_i)
          x = Tensor((x + gated + pconv.reshape(x.shape)).contiguous().uop.after(_effect_dep(ple_dep), _effect_dep(ple_sn_dep)))
        else:
          k_ple = QK.ple_conv_batch(C_hc, D, ple_hist, ple_dil, c.ple_conv_kernel, T_tot, n_slots, nc_dt=nc.dtype, w_dt=pcw.dtype)
          pconv, ple_dep = ops.run_uop(k_ple, (_alloc((1, T_tot, C_hc * D), dtypes.float32, d=d_i), ple_states_all[i]),
                                       nc, pcw, sids_i, pos_i)
          x = Tensor((x + gated + pconv.reshape(x.shape)).contiguous().uop.after(_effect_dep(ple_dep)))
        w_an = weights[p+"hc_attn_norm.weight"]
        k_n0 = QK.hc_res_norm(C_hc, D, T_tot, mode=0, eps=c.norm_eps, x_dt=x.dtype, w_dt=w_an.dtype, xn_dt=h_dt)
        (xn,) = ops.run_uop(k_n0, (_alloc((1, T_tot, C_hc * D), h_dt, d=d_i),), x, w_an, T_tot)

      h, di_a = _hc_mix(xn, p+"hc_attn_down_inject.weight", p+"hc_attn_up.weight", T_tot, T_tot, h_dt)
      if c.ssm_layers[i]:
        ax_g1, ax_g2 = (1, 2) if gdn_sh else (None, None)
        dtb, sa = weights[p+"ssm_dt.bias"], weights[p+"ssm_a"]
        p_q, p_ba = packed.get(p+"attn_qkv_gate.weight"), packed.get(p+"ssm_beta_alpha.weight")
        if (tgt == (9, 0, 0) and getenv("GFX900_FAST_DEC", 1) and getenv("GFX900_FUSE_QKVG_BA", 1)
            and T_tot in (1, 2, 3, 4, 6) and p+"attn_qkv_gate.weight" not in loras and p+"ssm_beta_alpha.weight" not in loras
            and p_q is not None and p_ba is not None and p_q[0] == 8 and p_ba[0] == 8
            and p_q[2] == 2048 and p_ba[2] == 2048 and p_q[4] == (0 if gdn_sh else None) and p_ba[4] == p_q[4]
            and p_q[1].device == p_ba[1].device == d_i and dtb.dtype == dtypes.float32 and sa.dtype == dtypes.float32):
          out_q_loc = p_q[3] // (ndev if gdn_sh else 1)
          rb_q = int(prod(int(d0) for d0 in p_q[1].uop.max_shard_shape))
          rb_ba = int(prod(int(d0) for d0 in p_ba[1].uop.max_shard_shape))
          hf = h if h.dtype == dtypes.float32 else h.float()
          k_qb = K.gfx900_q8_qkvg_ba(out_q_loc, n_v_gdn, 2048, rb_q, rb_ba, T_tot)
          qkvg, beta, alpha = ops.run_uop(k_qb, (_alloc((1, T_tot, out_q_loc), ax=ax_g2, d=d_i),
                                                 _alloc((1, n_v_gdn, T_tot), ax=ax_g1, d=d_i),
                                                 _alloc((1, n_v_gdn, T_tot, 1), ax=ax_g1, d=d_i)),
                                          p_q[1], p_ba[1], hf, dtb, sa)
          qkv_s = out_q_loc
        else:
          qkvg = _lin(p+"attn_qkv_gate.weight", h, T_tot)
          qkv_s = int(qkvg.uop.max_shard_shape[-1])
          ba = _lin(p+"ssm_beta_alpha.weight", h, T_tot)
          k_ba = QK.gdn_ba_act(n_v_gdn, T_tot, ba_dt=ba.dtype, dtb_dt=dtb.dtype, a_dt=sa.dtype)
          beta, alpha = ops.run_uop(k_ba, (_alloc((1, n_v_gdn, T_tot), ax=ax_g1, d=d_i),
                                           _alloc((1, n_v_gdn, T_tot, 1), ax=ax_g1, d=d_i)), ba, dtb, sa, T_tot)
        cw_s = weights[p+"ssm_conv1d.weight"].flatten(1)
        if T_ver > 1:
          k_cqk = QK.gdn_conv_qknorm_batch_snap(n_k_gdn, n_v_gdn, c.head_k_dim, c.conv_kernel, B, T_ver, n_slots, mtp_slots, max_draft,
                                                qkv_dt=qkvg.dtype, w_dt=cw_s.dtype, qkv_stride=qkv_s)
          q, k, v, conv_dep, conv_sn_dep = ops.run_uop(k_cqk, (_alloc((1, n_k_gdn, T_tot, c.head_k_dim), ax=ax_g1, d=d_i),
                                                               _alloc((1, n_k_gdn, T_tot, c.head_k_dim), ax=ax_g1, d=d_i),
                                                               _alloc((1, n_v_gdn, T_tot, c.head_v_dim), ax=ax_g1, d=d_i),
                                                               conv_states_all[i], conv_snaps_all[i]),
                                                       qkvg, cw_s, sids_i, pos_i)
          k_gd = QK.gdn_gated_delta_batch_snap(n_k_gdn, n_v_gdn, c.head_k_dim, c.head_v_dim, B, T_ver, n_slots, mtp_slots, max_draft,
                                               dpp=(arch in (10, 11, 12)))
          core_raw, rec_dep, rec_sn_dep = ops.run_uop(k_gd, (_alloc((1, n_v_gdn, T_tot, c.head_v_dim), ax=ax_g1, d=d_i),
                                                             rec_states_all[i], rec_snaps_all[i]),
                                                      q, k, v, beta, alpha, sids_i, pos_i)
          core = Tensor(core_raw.uop.after(_effect_dep(conv_dep), _effect_dep(conv_sn_dep), _effect_dep(rec_dep), _effect_dep(rec_sn_dep)))
        else:
          k_cqk = QK.gdn_conv_qknorm(n_k_gdn, n_v_gdn, c.head_k_dim, c.conv_kernel, T_tot,
                                     qkv_dt=qkvg.dtype, w_dt=cw_s.dtype, qkv_stride=qkv_s, n_slots=n_slots, batched=True)
          q, k, v, conv_dep = ops.run_uop(k_cqk, (_alloc((1, n_k_gdn, T_tot, c.head_k_dim), ax=ax_g1, d=d_i),
                                                  _alloc((1, n_k_gdn, T_tot, c.head_k_dim), ax=ax_g1, d=d_i),
                                                  _alloc((1, n_v_gdn, T_tot, c.head_v_dim), ax=ax_g1, d=d_i),
                                                  conv_states_all[i]),
                                          qkvg, cw_s, sids_i, pos_i)
          k_gd = QK.gdn_gated_delta_batch(n_k_gdn, n_v_gdn, c.head_k_dim, c.head_v_dim, T_tot, n_slots, dpp=(arch in (10, 11, 12)))
          core_raw, rec_dep = ops.run_uop(k_gd, (_alloc((1, n_v_gdn, T_tot, c.head_v_dim), ax=ax_g1, d=d_i), rec_states_all[i]),
                                          q, k, v, beta, alpha, sids_i, pos_i)
          core = Tensor(core_raw.uop.after(_effect_dep(conv_dep), _effect_dep(rec_dep)))
        w_sn = weights[p+"ssm_norm.weight"]
        k_ng = QK.gdn_norm_gate(n_v_gdn, c.head_v_dim, T_tot, eps=c.norm_eps, gate_dt=qkvg.dtype, w_dt=w_sn.dtype,
                                out_dt=h_dt, gate_stride=qkv_s, gate_off=conv_ch_loc)
        (z,) = ops.run_uop(k_ng, (_alloc((1, T_tot, vd_loc), h_dt, ax=ax_g2, d=d_i),), core, qkvg, w_sn, T_tot)
        if gdn_sh:
          sub_loc = _lin(p+"ssm_out.weight", z, T_tot, reduce=False)
          if p2p_ar_va is not None and T_tot in (1, 2, 3, 4) and sub_loc.dtype == dtypes.float32:
            (sub,) = ops.run_uop(K.gfx900_p2p_ar_f32(D, ndev, T_tot), (_alloc((1, T_tot, D), d=d_i),), sub_loc, p2p_ar_va)
          else:
            sub = sub_loc.half().sum(0)
        else:
          sub = _lin(p+"ssm_out.weight", z, T_tot)
      else:
        sub = _attn_sub_paged_batch(i, p, h, d_i, frq_t, T_tot, pos_i, bt_i, max_pos)
        assert isinstance(sub, Tensor)

      w_fn = weights[p+"hc_ffn_norm.weight"]
      k_rf = QK.hc_res_norm(C_hc, D, T_tot, R_hc, int(di_a.shape[-1]), mode=1, eps=c.norm_eps,
                            x_dt=x.dtype, sub_dt=sub.dtype, di_dt=di_a.dtype, w_dt=w_fn.dtype, xn_dt=h_dt)
      x, xn = ops.run_uop(k_rf, (_alloc((1, T_tot, C_hc, D), d=d_i), _alloc((1, T_tot, C_hc * D), h_dt, d=d_i)), x, sub, di_a, w_fn, T_tot)

      h, di_f = _hc_mix(xn, p+"hc_ffn_down_inject.weight", p+"hc_ffn_up.weight", T_tot, T_tot, h_dt)
      x_down, ep_red, probs, shexp = _moe_sub(p, h, d_i, T_tot, T_tot, h_dt)
      w_sg = weights[p+"ffn_gate_inp_shexp.weight"]
      w_nx = w_nx_map[i]
      k_mr = QK.hc_moe_res_norm(1 if ep_red else c.num_experts_per_tok, C_hc, D, R_hc, T_tot, int(di_f.shape[-1]), last_only=False, eps=c.norm_eps,
                                x_dt=x.dtype, xd_dt=x_down.dtype, prob_dt=None if ep_red else probs.dtype,
                                sh_dt=None if shexp is None else shexp.dtype, h_dt=h.dtype,
                                wsg_dt=w_sg.dtype, di_dt=di_f.dtype, wn_dt=w_nx.dtype, xn_dt=dtypes.float32)
      mr_in = (x, x_down, *(() if ep_red else (probs,)), *(() if shexp is None else (shexp, h, w_sg)), di_f, w_nx, T_tot)
      x, xn = ops.run_uop(k_mr, (_alloc((1, T_tot, C_hc, D), d=d_i), _alloc((1, T_tot, C_hc * D), dtypes.float32, d=d_i)), *mr_in)
    return x, xn

  def _run_trunk_x0(x0:Tensor, T:int|UOp, T_pad:int, start_pos:int|UOp, save_snaps:bool=False,
                    keep_all_last:bool=False, bank:_SlotBank=bank0, rec_slot:int|UOp|None=None,
                    x_out_buf:Tensor|None=None) -> tuple[Tensor|None, Tensor, Tensor]:
    x, xn = _embed_from_x0(x0, T, T_pad)
    x, xn = _run_blocks(x, xn, range(c.n_blk), start_pos, T, T_pad, save_snaps=save_snaps, keep_all_last=keep_all_last, bank=bank,
                        rec_slot=rec_slot, x_out_buf=x_out_buf)
    if xn.device != out_dev:
      xn = _pipe_to(xn, out_dev)
      if keep_all_last: x = _pipe_to(x, out_dev)
    return (x if keep_all_last else None), xn, x0

  def _run_trunk(t_in:Tensor, T:int|UOp, T_pad:int, start_pos:int|UOp, save_snaps:bool=False,
                 keep_all_last:bool=False, bank:_SlotBank=bank0, rec_slot:int|UOp|None=None,
                 x_out_buf:Tensor|None=None) -> tuple[Tensor|None, Tensor, Tensor]:
    x0 = _embed_toks(t_in, T, T_pad)
    return _run_trunk_x0(x0, T, T_pad, start_pos, save_snaps=save_snaps, keep_all_last=keep_all_last, bank=bank,
                         rec_slot=rec_slot, x_out_buf=x_out_buf)

  def _sample_head(h_head:Tensor, temperature:Tensor, draft_vocab:int=0) -> Tensor:
    temp_d = _pipe_to(temperature, out_dev0)
    if (draft_vocab > 0 and draft_vocab < c.vocab_size and tgt == (9, 0, 0) and getenv("GFX900_FAST_DEC", 1)
        and (po := packed.get("output.weight")) is not None and po[0] == 8 and po[4] in (None, 0)):
      rb_o = int(prod(int(d0) for d0 in po[1].uop.max_shard_shape))
      lr_o = loras.get("output.weight")
      if po[4] is None:
        v_d = min(round_up(draft_vocab, 256), c.vocab_size)
        lg_3d = ops.run_uop(K.gfx900_q8_lds_gemv(v_d, po[2], rb_o, 1, ultra=bool(getenv("GFX900_Q8_ULTRA", 0))), (_alloc((1, 1, v_d), d=out_dev),), po[1], h_head)[0]
        if lr_o is not None: lg_3d = apply_lora(h_head, lg_3d, (lr_o[0], lr_o[1][:, :v_d], lr_o[2]))
        return sample(lg_3d[:, 0].float(), temp_d, v_d)
      v_loc = po[3] // ndev
      v_loc_d = min(round_up((draft_vocab + ndev - 1) // ndev, 256), v_loc)
      lg_3d = ops.run_uop(K.gfx900_q8_lds_gemv(v_loc_d, po[2], rb_o, 1, ultra=bool(getenv("GFX900_Q8_ULTRA", 0))), (_alloc((1, 1, v_loc_d), ax=2, d=out_dev),), po[1], h_head)[0]
      if lr_o is not None:
        r_tot = int(lr_o[1].shape[0])
        bt_sub = lr_o[1].reshape(r_tot, ndev, v_loc)[:, :, :v_loc_d].reshape(r_tot, ndev * v_loc_d)
        lg_3d = apply_lora(h_head, lg_3d, (lr_o[0], bt_sub, lr_o[2]))
      return sample(lg_3d[:, 0].float(), temp_d, c.vocab_size, dev_stride=v_loc)
    lg_d = _lin("output.weight", h_head)[:, 0].float()
    return sample(lg_d, temp_d, c.vocab_size)

  def _sample_head_batch(h_head:Tensor, temps:Tensor, B_h:int, draft_vocab:int=0) -> Tensor:
    temp_d = _pipe_to(temps, out_dev0)
    if (draft_vocab > 0 and draft_vocab < c.vocab_size and tgt == (9, 0, 0) and getenv("GFX900_FAST_DEC", 1)
        and (po := packed.get("output.weight")) is not None and po[0] == 8 and po[4] in (None, 0)):
      rb_o = int(prod(int(d0) for d0 in po[1].uop.max_shard_shape))
      lr_o = loras.get("output.weight")
      if po[4] is None:
        v_d = min(round_up(draft_vocab, 256), c.vocab_size)
        lg_3d = ops.run_uop(K.gfx900_q8_lds_gemv(v_d, po[2], rb_o, B_h, ultra=bool(getenv("GFX900_Q8_ULTRA", 0))), (_alloc((1, B_h, v_d), d=out_dev),), po[1], h_head)[0]
        if lr_o is not None: lg_3d = apply_lora(h_head, lg_3d, (lr_o[0], lr_o[1][:, :v_d], lr_o[2]))
        return sample_batch(lg_3d.float(), temp_d, v_d)
      v_loc = po[3] // ndev
      v_loc_d = min(round_up((draft_vocab + ndev - 1) // ndev, 256), v_loc)
      lg_3d = ops.run_uop(K.gfx900_q8_lds_gemv(v_loc_d, po[2], rb_o, B_h, ultra=bool(getenv("GFX900_Q8_ULTRA", 0))), (_alloc((1, B_h, v_loc_d), ax=2, d=out_dev),), po[1], h_head)[0]
      if lr_o is not None:
        r_tot = int(lr_o[1].shape[0])
        bt_sub = lr_o[1].reshape(r_tot, ndev, v_loc)[:, :, :v_loc_d].reshape(r_tot, ndev * v_loc_d)
        lg_3d = apply_lora(h_head, lg_3d, (lr_o[0], bt_sub, lr_o[2]))
      return sample_batch(lg_3d.float(), temp_d, c.vocab_size, dev_stride=v_loc)
    lg_d = _lin("output.weight", h_head, B_h).float()
    return sample_batch(lg_d, temp_d, c.vocab_size)

  def _mtp_block(t_in:Tensor|None, h_in:Tensor, start_pos:int|UOp, T:int|UOp, T_pad_d:int, compute_head:bool,
                 temperature:Tensor|None=None, e_raw:Tensor|None=None, save_draft_h:bool=True,
                 kv_state:tuple[Tensor, Tensor|None, Tensor|None, Tensor|None]|None=None,
                 bank:_SlotBank=bank0, draft_vocab:int=0, h_T:int=0, h_off:int=0, need_x_out:bool=True) -> tuple[Tensor, Tensor|None, tuple[Tensor, Tensor|None, Tensor|None, Tensor|None]]:
    p_m = f"blk.{mtp_blk}."
    h_dt = dtypes.half if T_pad_d >= 16 and T_pad_d % 16 == 0 else dtypes.float32
    if e_raw is None:
      assert t_in is not None
      e_raw = _embed_toks(t_in, T, T_pad_d)
    if e_raw.device != out_dev:
      e_raw = _pipe_to(e_raw, out_dev)
    w_e, w_h = weights[p_m+"nextn.enorm.weight"], weights[p_m+"nextn.hnorm.weight"]
    k_eh = QK.mtp_eh_norm_cat(C_hc, D, T_pad_d, eps=c.norm_eps, e_dt=e_raw.dtype, h_dt=h_in.dtype,
                              we_dt=w_e.dtype, wh_dt=w_h.dtype, out_dt=h_dt, h_T=h_T, h_off=h_off)
    (eh_in,) = ops.run_uop(k_eh, (_alloc((1, T_pad_d * C_hc, 2 * D), h_dt, d=out_dev),), e_raw, h_in, w_e, w_h, T)
    if tgt == (9, 0, 0) and getenv("GFX900_FAST_DEC", 1) and T_pad_d in (2, 3) and C_hc == 4:
      p_eh = packed.get(p_m+"nextn.eh_proj.weight")
      if (p_eh is not None and p_eh[0] == 8 and p_eh[4] in (None, 0, 1)
          and (p_eh[2] // (ndev if p_eh[4] == 1 else 1)) == 4096):
        out_loc = p_eh[3] // (ndev if p_eh[4] == 0 else 1)
        rb_eh = int(prod(int(d0) for d0 in p_eh[1].uop.max_shard_shape))
        eh_f = eh_in if eh_in.dtype == dtypes.float32 else eh_in.float()
        ax_o = 0 if p_eh[4] == 1 else (2 if p_eh[4] == 0 else None)
        eh_out = ops.run_uop(K.gfx900_q8_lds_gemv(out_loc, 4096, rb_eh, T_pad_d * C_hc, ultra=True),
                             (_alloc((1, T_pad_d * C_hc, out_loc), ax=ax_o, d=p_eh[1].device),), p_eh[1], eh_f)[0]
        if p_eh[4] == 1: eh_out = eh_out.reshape(ndev, 1, T_pad_d * C_hc, out_loc).sum(0)
        if (lr_eh := loras.get(p_m+"nextn.eh_proj.weight")) is not None:
          eh_out = apply_lora_fast(eh_f, eh_out, lr_eh, valid_tokens=T_pad_d * C_hc)
      else:
        eh_chunks = [_lin(p_m+"nextn.eh_proj.weight", eh_in[:, ti * C_hc:(ti + 1) * C_hc].contiguous(), C_hc) for ti in range(T_pad_d)]
        eh_out = Tensor.cat(*eh_chunks, dim=1)
    else:
      eh_out = _lin(p_m+"nextn.eh_proj.weight", eh_in, T_pad_d * C_hc)
    x = eh_out.reshape(1, T_pad_d, C_hc, D)
    w_an = weights[p_m+"hc_attn_norm.weight"]
    k_n0 = QK.hc_res_norm(C_hc, D, T_pad_d, mode=0, eps=c.norm_eps, x_dt=x.dtype, w_dt=w_an.dtype, xn_dt=h_dt)
    (xn,) = ops.run_uop(k_n0, (_alloc((1, T_pad_d, C_hc * D), h_dt, d=out_dev),), x, w_an, T)

    h, di_a = _hc_mix(xn, p_m+"hc_attn_down_inject.weight", p_m+"hc_attn_up.weight", T, T_pad_d, h_dt)
    sub, kv_out = _attn_sub(mtp_blk, p_m, h, out_dev, frq_by_dev[out_dev], T, T_pad_d, h_dt, start_pos, bank=bank, kv_state=kv_state)
    w_fn = weights[p_m+"hc_ffn_norm.weight"]
    k_rf = QK.hc_res_norm(C_hc, D, T_pad_d, R_hc, int(di_a.shape[-1]), mode=1, eps=c.norm_eps,
                          x_dt=x.dtype, sub_dt=sub.dtype, di_dt=di_a.dtype, w_dt=w_fn.dtype, xn_dt=h_dt)
    x, xn = ops.run_uop(k_rf, (_alloc((1, T_pad_d, C_hc, D), d=out_dev), _alloc((1, T_pad_d, C_hc * D), h_dt, d=out_dev)), x, sub, di_a, w_fn, T)

    h, di_f = _hc_mix(xn, p_m+"hc_ffn_down_inject.weight", p_m+"hc_ffn_up.weight", T, T_pad_d, h_dt)
    x_down, ep_red, probs, shexp = _moe_sub(p_m, h, out_dev, T, T_pad_d, h_dt)
    w_sg = weights[p_m+"ffn_gate_inp_shexp.weight"]
    w_hn = weights[p_m+"nextn.hc_head_norm.weight"]
    xn_out_dt = dtypes.float32 if compute_head else h_dt
    mr_last_only = compute_head and (not save_draft_h) and (not need_x_out)
    k_mr = QK.hc_moe_res_norm(1 if ep_red else c.num_experts_per_tok, C_hc, D, R_hc, T_pad_d, int(di_f.shape[-1]), last_only=mr_last_only, eps=c.norm_eps,
                              x_dt=x.dtype, xd_dt=x_down.dtype, prob_dt=None if ep_red else probs.dtype,
                              sh_dt=None if shexp is None else shexp.dtype, h_dt=h.dtype,
                              wsg_dt=w_sg.dtype, di_dt=di_f.dtype, wn_dt=w_hn.dtype, xn_dt=xn_out_dt)
    mr_in = (x, x_down, *(() if ep_red else (probs,)), *(() if shexp is None else (shexp, h, w_sg)), di_f, w_hn, T)
    if mr_last_only:
      (xn_out,) = ops.run_uop(k_mr, (_alloc((1, 1, C_hc * D), xn_out_dt, d=out_dev),), *mr_in)
      x_out = None
    else:
      x_out, xn_out = ops.run_uop(k_mr, (_alloc((1, T_pad_d, C_hc, D), d=out_dev), _alloc((1, T_pad_d, C_hc * D), xn_out_dt, d=out_dev)), *mr_in)
    if not compute_head:
      assert x_out is not None
      return x_out, None, kv_out
    assert bank.mtp_draft_h is not None and temperature is not None
    if save_draft_h:
      assert x_out is not None
      h_last_d = x_out if T_pad_d == 1 else x_out[:, T_pad_d - 1:T_pad_d].contiguous()
      dh_st = bank.mtp_draft_h.uop.after(_effect_dep(x_out)).store(h_last_d.uop)
    else:
      h_last_d = x_out
      dh_st = None
    xn_last = xn_out if (mr_last_only or T_pad_d == 1) else xn_out[:, T_pad_d - 1:T_pad_d].contiguous()
    h_head, _ = _hc_mix(xn_last, p_m+"nextn.hc_head_down.weight", p_m+"nextn.hc_head_up.weight", 1, 1, dtypes.float32)
    if dh_st is not None: h_head = Tensor(h_head.uop.after(dh_st))
    out_d = _sample_head(h_head, temperature, draft_vocab=draft_vocab)
    return out_d, h_last_d, kv_out

  def _mtp_block_paged_batch(t_in:Tensor, h_in:Tensor, pos_t:Tensor, bt_t:Tensor, max_pos:int|UOp, K_max:int,
                             temps_t:Tensor, save_draft_h:bool=True,
                             kv_state:tuple[Tensor, Tensor|None, Tensor|None, Tensor|None]|None=None,
                             draft_vocab:int=0, B:int=2,
                             ) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor|None, Tensor|None, Tensor|None]]:
    p_m = f"blk.{mtp_blk}."
    T_d = B * K_max
    h_dt = dtypes.float32
    e_raw = _embed_toks(t_in, T_d, T_d)
    if e_raw.device != out_dev: e_raw = _pipe_to(e_raw, out_dev)
    w_e, w_h = weights[p_m+"nextn.enorm.weight"], weights[p_m+"nextn.hnorm.weight"]
    k_eh = QK.mtp_eh_norm_cat(C_hc, D, T_d, eps=c.norm_eps, e_dt=e_raw.dtype, h_dt=h_in.dtype,
                              we_dt=w_e.dtype, wh_dt=w_h.dtype, out_dt=h_dt)
    (eh_in,) = ops.run_uop(k_eh, (_alloc((1, T_d * C_hc, 2 * D), h_dt, d=out_dev),), e_raw, h_in, w_e, w_h, T_d)
    if tgt == (9, 0, 0) and getenv("GFX900_FAST_DEC", 1) and C_hc == 4:
      eh_chunks = [_lin(p_m+"nextn.eh_proj.weight", eh_in[:, ti * C_hc:(ti + 1) * C_hc].contiguous(), C_hc) for ti in range(T_d)]
      eh_out = Tensor.cat(*eh_chunks, dim=1)
    else:
      eh_out = _lin(p_m+"nextn.eh_proj.weight", eh_in, T_d * C_hc)
    x = eh_out.reshape(1, T_d, C_hc, D)
    w_an = weights[p_m+"hc_attn_norm.weight"]
    k_n0 = QK.hc_res_norm(C_hc, D, T_d, mode=0, eps=c.norm_eps, x_dt=x.dtype, w_dt=w_an.dtype, xn_dt=h_dt)
    (xn,) = ops.run_uop(k_n0, (_alloc((1, T_d, C_hc * D), h_dt, d=out_dev),), x, w_an, T_d)

    h, di_a = _hc_mix(xn, p_m+"hc_attn_down_inject.weight", p_m+"hc_attn_up.weight", T_d, T_d, h_dt)
    pos_o, bt_o = _place_meta(pos_t, out_dev), _place_meta(bt_t, out_dev)
    sub_kv = _attn_sub_paged_batch(mtp_blk, p_m, h, out_dev, frq_by_dev[out_dev], T_d, pos_o, bt_o, max_pos, kv_state=kv_state, return_kv=True)
    assert isinstance(sub_kv, tuple)
    sub, kv_out = sub_kv
    w_fn = weights[p_m+"hc_ffn_norm.weight"]
    k_rf = QK.hc_res_norm(C_hc, D, T_d, R_hc, int(di_a.shape[-1]), mode=1, eps=c.norm_eps,
                          x_dt=x.dtype, sub_dt=sub.dtype, di_dt=di_a.dtype, w_dt=w_fn.dtype, xn_dt=h_dt)
    x, xn = ops.run_uop(k_rf, (_alloc((1, T_d, C_hc, D), d=out_dev), _alloc((1, T_d, C_hc * D), h_dt, d=out_dev)), x, sub, di_a, w_fn, T_d)

    h, di_f = _hc_mix(xn, p_m+"hc_ffn_down_inject.weight", p_m+"hc_ffn_up.weight", T_d, T_d, h_dt)
    x_down, ep_red, probs, shexp = _moe_sub(p_m, h, out_dev, T_d, T_d, h_dt)
    w_sg = weights[p_m+"ffn_gate_inp_shexp.weight"]
    w_hn = weights[p_m+"nextn.hc_head_norm.weight"]
    k_mr = QK.hc_moe_res_norm(1 if ep_red else c.num_experts_per_tok, C_hc, D, R_hc, T_d, int(di_f.shape[-1]), last_only=False, eps=c.norm_eps,
                              x_dt=x.dtype, xd_dt=x_down.dtype, prob_dt=None if ep_red else probs.dtype,
                              sh_dt=None if shexp is None else shexp.dtype, h_dt=h.dtype,
                              wsg_dt=w_sg.dtype, di_dt=di_f.dtype, wn_dt=w_hn.dtype, xn_dt=dtypes.float32)
    mr_in = (x, x_down, *(() if ep_red else (probs,)), *(() if shexp is None else (shexp, h, w_sg)), di_f, w_hn, T_d)
    x_out, xn_out = ops.run_uop(k_mr, (_alloc((1, T_d, C_hc, D), d=out_dev), _alloc((1, T_d, C_hc * D), dtypes.float32, d=out_dev)), *mr_in)
    if K_max == 1:
      h_last_b, xn_last_b = x_out, xn_out
    else:
      h_last_b = Tensor.cat(*[x_out[:, (bi + 1) * K_max - 1:(bi + 1) * K_max] for bi in range(B)], dim=1).contiguous()
      xn_last_b = Tensor.cat(*[xn_out[:, (bi + 1) * K_max - 1:(bi + 1) * K_max] for bi in range(B)], dim=1).contiguous()
    assert bmtp_draft_h is not None
    dh_st = bmtp_draft_h.uop.after(_effect_dep(x_out)).store(h_last_b.reshape(B, 1, C_hc, D).contiguous().uop) if save_draft_h else None
    h_head, _ = _hc_mix(xn_last_b, p_m+"nextn.hc_head_down.weight", p_m+"nextn.hc_head_up.weight", B, B, dtypes.float32)
    if dh_st is not None: h_head = Tensor(h_head.uop.after(dh_st))
    out_d = _sample_head_batch(h_head, temps_t, B, draft_vocab=draft_vocab)
    return out_d, h_last_b, kv_out

  def _mtp_post(x_all:Tensor, xn:Tensor, e_raw:Tensor, start_pos:int|UOp, T:int|UOp, T_pad:int, bank:_SlotBank=bank0) -> tuple[Tensor, list[UOp]]:
    assert bank.mtp_pending_h is not None and bank.mtp_verify_h is not None
    if x_all.device != out_dev: x_all = _pipe_to(x_all, out_dev)
    if xn.device != out_dev: xn = _pipe_to(xn, out_dev)
    h_prev = Tensor(start_pos, device=out_dev).eq(0).where(0, bank.mtp_pending_h)
    h_mtp_in = h_prev.contiguous() if T_pad == 1 else h_prev.cat(x_all[:, :T_pad - 1], dim=1).contiguous()
    mtp_warm, _, _ = _mtp_block(None, h_mtp_in, start_pos, T, T_pad, compute_head=False, e_raw=e_raw, bank=bank)
    if T_pad == 1:
      x_last, xn_last = x_all, xn
    else:
      k_sl = QK.select_last_row(C_hc * D, T_pad, dt=dtypes.float32)
      (x_last_f,) = ops.run_uop(k_sl, (_alloc((1, 1, C_hc * D), dtypes.float32, d=out_dev),), x_all.reshape(1, T_pad, C_hc * D), T)
      x_last = x_last_f.reshape(1, 1, C_hc, D)
      xn_last = xn if int(xn.shape[1]) == 1 else ops.run_uop(k_sl, (_alloc((1, 1, C_hc * D), dtypes.float32, d=out_dev),), xn, T)[0]
    warm_dep = _effect_dep(mtp_warm)
    p_st = bank.mtp_pending_h.uop.after(warm_dep).store(x_last.contiguous().uop)
    vh_val = x_last.cat(Tensor.zeros(1, max_draft, C_hc, D, device=out_dev), dim=1).contiguous()
    vh_st = bank.mtp_verify_h.uop.after(warm_dep).store(vh_val.uop)
    return xn_last, [warm_dep, p_st, vh_st]

  def _head(xn:Tensor, temperature:Tensor, T_pad:int, tokens_dev:str|tuple[str, ...]|None=None,
            deps:list[UOp]|None=None) -> Tensor:
    if xn.device != out_dev: xn = _pipe_to(xn, out_dev)
    h_out, _ = _hc_mix(xn, "output_hc_down.weight", "output_hc_up.weight", 1, 1, dtypes.float32)
    if deps: h_out = Tensor(h_out.uop.after(*deps))
    lg = _lin("output.weight", h_out)[:, 0].float()
    out_tok = sample(lg, _pipe_to(temperature, out_dev0), c.vocab_size)
    if sharded:
      return _to_host_out("step_cands", out_tok) if out_tok.dtype != dtypes.int32 else _pipe_to(out_tok, tokens_dev if tokens_dev is not None else out_dev0)
    if isinstance(out_tok.device, str) and out_tok.device.startswith("AMD"): return out_tok
    if T_pad > 1 and amd_pipe: return out_tok
    return out_tok.to("CPU") if out_tok.dtype != dtypes.int32 else _pipe_to(out_tok, tokens_dev if tokens_dev is not None else dev)

  def _make_step(bank:_SlotBank, use_mtp:bool=False) -> Callable:
    def _step(tokens:Tensor, temperature:Tensor, start_pos:int|UOp) -> Tensor:
      T, T_pad = tokens.shape[1], int(tokens.max_shape[1])
      symbolic = isinstance(T, UOp)
      t_in = (tokens.pad_to((1, T_pad)) if symbolic else tokens).to(dev)
      x_all, xn, x0 = _run_trunk(t_in, T, T_pad, start_pos, save_snaps=False, keep_all_last=use_mtp, bank=bank)
      deps: list[UOp]|None = None
      if use_mtp:
        assert x_all is not None
        xn, deps = _mtp_post(x_all, xn, x0, start_pos, T, T_pad, bank=bank)
      return _head(xn, temperature, T_pad, tokens.device, deps=deps)
    return _step

  def _make_batch_step(slot_ids:tuple[int, ...]) -> Callable:
    B = len(slot_ids)
    def _batch_step(tokens:Tensor, *temps_and_sps) -> tuple[Tensor, ...]:
      temps, sps = temps_and_sps[:B], temps_and_sps[B:]
      t_in = tokens.to(dev)
      x0 = _embed_toks(t_in, B, B)
      k_init = QK.hc_res_norm(C_hc, D, B, mode=2, eps=c.norm_eps, x_dt=x0.dtype, w_dt=w_a0_dev.dtype, xn_dt=dtypes.float32)
      x, xn = ops.run_uop(k_init, (_alloc((1, B, C_hc, D), d=dev), _alloc((1, B, C_hc * D), dtypes.float32, d=dev)), x0, w_a0_dev, B)
      _, xn = _run_blocks_batch(x, xn, range(c.n_blk), slot_ids, sps)
      if xn.device != out_dev: xn = _pipe_to(xn, out_dev)
      h_out, _ = _hc_mix(xn, "output_hc_down.weight", "output_hc_up.weight", B, B, dtypes.float32)
      lg_all = _lin("output.weight", h_out).float()
      outs: list[Tensor] = []
      for bi in range(B):
        out_bi = sample(lg_all[:, bi].contiguous(), _pipe_to(temps[bi], out_dev0), c.vocab_size)
        if not (isinstance(out_bi.device, str) and out_bi.device.startswith("AMD")):
          out_bi = out_bi.to("CPU") if out_bi.dtype != dtypes.int32 else _pipe_to(out_bi, tokens.device)
        outs.append(out_bi)
      return tuple(outs)
    return _batch_step

  def _make_static_batch_step(B:int) -> Callable:
    def _static_batch_step(tokens:Tensor, slot_ids_t:Tensor, pos_t:Tensor, bt_t:Tensor, temps:Tensor, max_pos:int|UOp) -> Tensor:
      t_in = tokens.to(dev)
      x0 = _embed_toks(t_in, B, B)
      k_init = QK.hc_res_norm(C_hc, D, B, mode=2, eps=c.norm_eps, x_dt=x0.dtype, w_dt=w_a0_dev.dtype, xn_dt=dtypes.float32)
      x, xn = ops.run_uop(k_init, (_alloc((1, B, C_hc, D), d=dev), _alloc((1, B, C_hc * D), dtypes.float32, d=dev)), x0, w_a0_dev, B)
      _, xn = _run_blocks_static_batch(x, xn, range(c.n_blk), B, slot_ids_t, pos_t, bt_t, max_pos)
      if xn.device != out_dev: xn = _pipe_to(xn, out_dev)
      h_out, _ = _hc_mix(xn, "output_hc_down.weight", "output_hc_up.weight", B, B, dtypes.float32)
      lg_all = _lin("output.weight", h_out).float()
      out_all = sample_batch(lg_all, _pipe_to(temps, out_dev0), c.vocab_size)
      if out_all.dtype == dtypes.int32: out_all = out_all.reshape(B)
      if sharded: return _to_host_out(f"sbatch_{B}", out_all)
      if isinstance(out_all.device, str) and out_all.device.startswith("AMD"): return out_all
      return out_all.to("CPU") if out_all.dtype != dtypes.int32 else _pipe_to(out_all, tokens.device)
    return _static_batch_step

  stages: list[tuple[str, list[int]]] = []
  if amd_pipe:
    for i, d_i in enumerate(layer_devs):
      if stages and stages[-1][0] == d_i: stages[-1][1].append(i)
      else: stages.append((d_i, [i]))
  def _embed_toks_pub(tokens:Tensor, T:int|UOp) -> Tensor:
    T_pad = int(tokens.max_shape[1])
    t_in = tokens.to(dev)
    return _embed_toks(t_in, T, T_pad).realize()

  def _make_embd_step(bank:_SlotBank, use_mtp:bool=False) -> Callable:
    def _embd_step(x0:Tensor, temperature:Tensor, start_pos:int|UOp, T:int|UOp) -> Tensor:
      T_pad = int(x0.max_shape[1])
      x0_d = x0.shard(dev) if sharded and x0.device != dev else (x0 if x0.device == dev else x0.to(dev))
      x_all, xn, x0_r = _run_trunk_x0(x0_d, T, T_pad, start_pos, save_snaps=False, keep_all_last=use_mtp, bank=bank)
      deps: list[UOp]|None = None
      if use_mtp:
        assert x_all is not None
        xn, deps = _mtp_post(x_all, xn, x0_r, start_pos, T, T_pad, bank=bank)
      return _head(xn, temperature, T_pad, x0.device, deps=deps)
    return _embd_step

  mrope_sections = tuple(int(x) for x in kv.get("qwen4exp.rope.dimension_sections", (11, 11, 10, 0)))
  def _set_mrope(image_spans:Sequence[tuple[int, int, int]]|None, prompt_len:int=0) -> None:
    if c.rope_dim <= 0: return
    tbl = compute_mrope_table(f_len, image_spans or (), rope_dim=c.rope_dim, sections=mrope_sections, theta=c.rope_theta)
    raw = memoryview(tbl).cast("B")
    for frq_t in frq_by_dev.values():
      for b in _tensor_buffers(frq_t):
        b.ensure_allocated()
        if Device.DEFAULT == "NULL" or (isinstance(b.device, str) and b.device.startswith("NULL")): continue
        b.allocator.dev.synchronize()
        if (host := b._host_mv()) is not None: host[:] = raw
        else: b.copy_from(Buffer("NPY", b.nbytes, opaque=raw))

  def _make_pipe_stage_fxns(bank:_SlotBank, use_mtp:bool=False) -> list[Callable]|None:
    if not (amd_pipe and len(stages) >= 2 and len(stages) == len({d for d, _ in stages})): return None
    def _make_stage0(blks:list[int]) -> Callable:
      def _s0(tokens:Tensor, start_pos:int|UOp) -> Tensor|tuple[Tensor, Tensor]:
        x, xn, x0, T, T_pad = _embed(tokens)
        x, _ = _run_blocks(x, xn, blks, start_pos, T, T_pad, bank=bank)
        if use_mtp: return x, (x0.half().contiguous() if T_pad >= 16 and T_pad % 16 == 0 else x0)
        return x
      return _s0
    def _make_stage_mid(d_st:str, blks:list[int]) -> Callable:
      if use_mtp:
        def _sm_mtp(x:Tensor, x0:Tensor, start_pos:int|UOp, T:int|UOp) -> tuple[Tensor, Tensor]:
          x, _ = _run_blocks(x, None, blks, start_pos, T, int(x.max_shape[1]), bank=bank)
          return x, _pipe_to(x0, d_st)
        return _sm_mtp
      def _sm(x:Tensor, start_pos:int|UOp, T:int|UOp) -> Tensor:
        x, _ = _run_blocks(x, None, blks, start_pos, T, int(x.max_shape[1]), bank=bank)
        return x
      return _sm
    def _make_stage_last(blks:list[int]) -> Callable:
      if use_mtp:
        def _sl_mtp(x:Tensor, x0:Tensor, temperature:Tensor, start_pos:int|UOp, T:int|UOp) -> Tensor:
          T_pad = int(x.max_shape[1])
          x_all, xn = _run_blocks(x, None, blks, start_pos, T, T_pad, keep_all_last=True, bank=bank)
          xn, deps = _mtp_post(x_all, xn, x0, start_pos, T, T_pad, bank=bank)
          return _head(xn, temperature, T_pad, deps=deps)
        return _sl_mtp
      def _sl(x:Tensor, temperature:Tensor, start_pos:int|UOp, T:int|UOp) -> Tensor:
        T_pad = int(x.max_shape[1])
        _, xn = _run_blocks(x, None, blks, start_pos, T, T_pad, bank=bank)
        return _head(xn, temperature, T_pad)
      return _sl
    return [_make_stage0(stages[0][1]),
            *(_make_stage_mid(d_st, blks) for d_st, blks in stages[1:-1]),
            _make_stage_last(stages[-1][1])]

  def _make_embd_stage0_fxn(bank:_SlotBank, use_mtp:bool=False) -> Callable|None:
    if not (amd_pipe and len(stages) >= 2 and len(stages) == len({d for d, _ in stages})): return None
    blks = stages[0][1]
    def _es0(x0:Tensor, start_pos:int|UOp, T:int|UOp) -> Tensor|tuple[Tensor, Tensor]:
      T_pad = int(x0.max_shape[1])
      x, xn = _embed_from_x0(x0, T, T_pad)
      x, _ = _run_blocks(x, xn, blks, start_pos, T, T_pad, bank=bank)
      if use_mtp: return x, (x0.half().contiguous() if T_pad >= 16 and T_pad % 16 == 0 else x0)
      return x
    return _es0

  pipe_stage_fxns: list[Callable]|None = _make_pipe_stage_fxns(bank0, use_mtp=has_mtp)
  embd_stage0_fxn: Callable|None = _make_embd_stage0_fxn(bank0, use_mtp=has_mtp)
  embd_step0: Callable = _make_embd_step(bank0, use_mtp=has_mtp)


  eff_draft_vocab = 0
  if has_mtp:
    _mdv_req = int(MTP_DRAFT_VOCAB.value)
    _po_out = packed.get("output.weight")
    _can_slice_v = (tgt == (9, 0, 0) and bool(getenv("GFX900_FAST_DEC", 1))
                    and _po_out is not None and _po_out[0] == 8 and _po_out[4] in (None, 0))
    _raw_dv = (98304 if (_can_slice_v and _po_out is not None and _po_out[4] is None and c.vocab_size > 98304) else 0) if _mdv_req < 0 else _mdv_req
    if _can_slice_v and 0 < _raw_dv < c.vocab_size and _po_out is not None:
      eff_draft_vocab = (min(round_up(_raw_dv, 256), c.vocab_size) if _po_out[4] is None
                         else min(round_up((_raw_dv + ndev - 1) // ndev, 256), _po_out[3] // ndev))
      if eff_draft_vocab >= c.vocab_size: eff_draft_vocab = 0

  def _sample_from_out_gpu(out_d:Tensor, temperature:Tensor) -> Tensor:
    if out_d.dtype == dtypes.int32: return out_d.reshape(1, 1)
    temp_d = _pipe_to(temperature, out_dev0)
    with Context(TOPK_SAMPLE=0):
      if out_d.dtype == dtypes.uint32 and out_d.ndim == 2 and int(out_d.shape[0]) == 2:
        n_c = int(out_d.shape[1])
        vals_raw = out_d[0].bitcast(dtypes.float32)
        vals = (vals_raw > -1e37).where(vals_raw, -math.inf).reshape(1, n_c)
        idxs = out_d[1].bitcast(dtypes.int32)
        best_i = sample(vals, temp_d, n_c)
        return idxs[best_i.reshape(1)].reshape(1, 1)
      return sample(out_d.reshape(1, -1).float(), temp_d, int(out_d.shape[-1]))

  def _sample_from_out_gpu_batch(out_d:Tensor, temps:Tensor) -> Tensor:
    if out_d.dtype == dtypes.int32: return out_d.reshape(1, 2)
    temp_d = _pipe_to(temps, out_dev0)
    with Context(TOPK_SAMPLE=0):
      if out_d.dtype == dtypes.uint32 and out_d.ndim == 3 and int(out_d.shape[0]) == 2 and int(out_d.shape[1]) == 2:
        n_c = int(out_d.shape[2])
        vals_raw = out_d[:, 0, :].bitcast(dtypes.float32)
        vals = (vals_raw > -1e37).where(vals_raw, -math.inf)
        idxs = out_d[:, 1, :].bitcast(dtypes.int32)
        best_i = sample_batch(vals, temp_d, n_c).reshape(2)
        t0 = idxs[0, best_i[0:1]].reshape(1, 1)
        t1 = idxs[1, best_i[1:2]].reshape(1, 1)
        return Tensor.cat(t0, t1, dim=1).contiguous()
      return sample_batch(out_d.reshape(2, -1).float(), temp_d, int(out_d.shape[-1])).reshape(1, 2)

  def _make_mtp_bundle(bank:_SlotBank, s_idx:int) -> MTPBundle:
    assert bank.mtp_pending_h is not None and bank.mtp_verify_h is not None and bank.mtp_draft_h is not None
    b_ph, b_vh, b_dh = bank.mtp_pending_h, bank.mtp_verify_h, bank.mtp_draft_h
    tag_p = f"s{s_idx}_" if s_idx > 0 else ""
    def _make_draft(k:int, d_vocab:int=0) -> TinyJit:
      tag = f"{tag_p}draft_{k}" if d_vocab == 0 else f"{tag_p}draft_{k}_v{d_vocab}"
      def _draft_fn(tokens:Tensor, temperature:Tensor, start_pos:int|UOp) -> Tensor:
        t_in = tokens.to(dev)
        out_d, _, _ = _mtp_block(t_in, b_vh, start_pos, k, k, compute_head=True, temperature=temperature, save_draft_h=True,
                                 bank=bank, draft_vocab=d_vocab, h_T=max_draft + 1, h_off=0)
        if not sharded and isinstance(out_dev0, str) and out_dev0.startswith("AMD"): return out_d
        return out_d if out_d.dtype == dtypes.int32 else _to_host_out(tag, out_d)
      return TinyJit(_draft_fn)

    def _make_draft_chain(d_vocab:int=0) -> TinyJit:
      tag = f"{tag_p}draft_chain" if d_vocab == 0 else f"{tag_p}draft_chain_v{d_vocab}"
      def _draft_chain_fn(tokens:Tensor, temperature:Tensor, start_pos:int|UOp) -> Tensor:
        t_in = tokens.to(dev)
        out_d, _, _ = _mtp_block(t_in, b_dh, start_pos, 1, 1, compute_head=True, temperature=temperature, save_draft_h=False,
                                 bank=bank, draft_vocab=d_vocab, need_x_out=False)
        if not sharded and isinstance(out_dev0, str) and out_dev0.startswith("AMD"): return out_d
        return out_d if out_d.dtype == dtypes.int32 else _to_host_out(tag, out_d)
      return TinyJit(_draft_chain_fn)

    def _make_draft2(k:int, d_vocab:int=0) -> TinyJit:
      tag = f"{tag_p}draft2_{k}" if d_vocab == 0 else f"{tag_p}draft2_{k}_v{d_vocab}"
      def _draft2_fn(tokens:Tensor, temperature:Tensor, start_pos:int|UOp, start_pos2:int|UOp) -> Tensor|tuple[Tensor, ...]:
        t_in = tokens.to(dev)
        d1_out, h_all_d, kv_st1 = _mtp_block(t_in, b_vh, start_pos, k, k, compute_head=True, temperature=temperature, save_draft_h=False,
                                             bank=bank, draft_vocab=d_vocab, h_T=max_draft + 1, h_off=0)
        assert h_all_d is not None
        d1_tok = _sample_from_out_gpu(d1_out, temperature)
        d2_out, _, _ = _mtp_block(d1_tok.to(dev), h_all_d, start_pos2, 1, 1, compute_head=True, temperature=temperature, save_draft_h=False,
                                  kv_state=kv_st1, bank=bank, draft_vocab=d_vocab, h_T=k, h_off=k - 1, need_x_out=False)
        d2_tok = _sample_from_out_gpu(d2_out, temperature)
        if d1_out.dtype == dtypes.int32:
          if not sharded and isinstance(out_dev0, str) and out_dev0.startswith("AMD"): return d1_tok, d2_tok
          out_12 = Tensor.cat(d1_tok.contiguous(), d2_tok.contiguous(), dim=1).contiguous()
          return _to_host_out(tag, out_12)
        out_12 = Tensor.cat(d1_tok.contiguous(), d2_tok.contiguous(), dim=1).contiguous()
        if not sharded and isinstance(out_dev0, str) and out_dev0.startswith("AMD"):
          return _to_host_out(f"{tag}_tok", out_12), d1_out, d2_out
        cands_12 = Tensor.stack(d1_out.contiguous(), d2_out.contiguous(), dim=0).contiguous()
        return _to_host_out(f"{tag}_tok", out_12), _to_host_out(f"{tag}_cands", cands_12)
      return TinyJit(_draft2_fn)

    def _make_draft3(k:int, d_vocab:int=0) -> TinyJit:
      tag = f"{tag_p}draft3_{k}" if d_vocab == 0 else f"{tag_p}draft3_{k}_v{d_vocab}"
      def _draft3_fn(tokens:Tensor, temperature:Tensor, start_pos:int|UOp, start_pos2:int|UOp, start_pos3:int|UOp) -> Tensor|tuple[Tensor, ...]:
        t_in = tokens.to(dev)
        d1_out, h1, kv_st1 = _mtp_block(t_in, b_vh, start_pos, k, k, compute_head=True, temperature=temperature, save_draft_h=False,
                                        bank=bank, draft_vocab=d_vocab, h_T=max_draft + 1, h_off=0)
        assert h1 is not None
        d1_tok = _sample_from_out_gpu(d1_out, temperature)
        d2_out, h2, kv_st2 = _mtp_block(d1_tok.to(dev), h1, start_pos2, 1, 1, compute_head=True, temperature=temperature, save_draft_h=False,
                                        kv_state=kv_st1, bank=bank, draft_vocab=d_vocab, h_T=k, h_off=k - 1, need_x_out=True)
        assert h2 is not None
        d2_tok = _sample_from_out_gpu(d2_out, temperature)
        d3_out, _, _ = _mtp_block(d2_tok.to(dev), h2, start_pos3, 1, 1, compute_head=True, temperature=temperature, save_draft_h=False,
                                  kv_state=kv_st2, bank=bank, draft_vocab=d_vocab, h_T=1, h_off=0, need_x_out=False)
        d3_tok = _sample_from_out_gpu(d3_out, temperature)
        if d1_out.dtype == dtypes.int32:
          if not sharded and isinstance(out_dev0, str) and out_dev0.startswith("AMD"): return d1_tok, d2_tok, d3_tok
          out_123 = Tensor.cat(d1_tok.contiguous(), d2_tok.contiguous(), d3_tok.contiguous(), dim=1).contiguous()
          return _to_host_out(tag, out_123)
        out_123 = Tensor.cat(d1_tok.contiguous(), d2_tok.contiguous(), d3_tok.contiguous(), dim=1).contiguous()
        if not sharded and isinstance(out_dev0, str) and out_dev0.startswith("AMD"):
          return _to_host_out(f"{tag}_tok", out_123), d1_out, d2_out, d3_out
        cands_123 = Tensor.stack(d1_out.contiguous(), d2_out.contiguous(), d3_out.contiguous(), dim=0).contiguous()
        return _to_host_out(f"{tag}_tok", out_123), _to_host_out(f"{tag}_cands", cands_123)
      return TinyJit(_draft3_fn)

    def _make_verify(T_ver:int) -> TinyJit:
      last_blk_dev = layer_devs[c.n_blk - 1]
      direct_vh = (T_ver == max_draft + 1 and not sharded and last_blk_dev == out_dev and b_vh.uop.contiguous_view_offset() == 0)
      def _ver_fn(tokens:Tensor, temperature:Tensor, start_pos:int|UOp, rec_slot:int|UOp=0) -> Tensor:
        t_in = tokens.to(dev)
        x_all, xn_all, _ = _run_trunk(t_in, T_ver, T_ver, start_pos, save_snaps=True, keep_all_last=True, bank=bank,
                                      rec_slot=rec_slot, x_out_buf=(b_vh if direct_vh else None))
        assert x_all is not None
        if direct_vh:
          vh_st = _effect_dep(x_all)
        else:
          if T_ver == max_draft + 1: vh_val = x_all.contiguous()
          else: vh_val = x_all.cat(Tensor.zeros(1, max_draft + 1 - T_ver, C_hc, D, device=out_dev), dim=1).contiguous()
          vh_st = b_vh.uop.store(vh_val.uop)
        h_out, _ = _hc_mix(xn_all, "output_hc_down.weight", "output_hc_up.weight", T_ver, T_ver, dtypes.float32)
        h_out = Tensor(h_out.uop.after(vh_st))
        lg_all = _lin("output.weight", h_out).float()  # (1, T_ver, vocab_pad) [sharded on axis=2 for B2b]
        temp_d = temperature if (TOPK_SAMPLE.value and not sharded) else _pipe_to(temperature, out_dev0)
        out_ver = sample_batch(lg_all, temp_d, c.vocab_size)
        if not sharded and getenv("GFX900_BATCH_SAMPLE", 1) and isinstance(out_dev0, str) and out_dev0.startswith("AMD"):
          return out_ver
        return _to_host_out(f"{tag_p}ver_{T_ver}", out_ver)
      return TinyJit(_ver_fn)

    def _make_rollback(slot:int) -> TinyJit:
      def _rb_fn():
        upd = [*(bank.conv_states[i].assign(bank.conv_snaps[i][slot]) for i in bank.conv_states),
               *(bank.rec_states[i].assign(bank.rec_snaps[i][slot]) for i in bank.rec_states),
               *(bank.ple_states[i].assign(bank.ple_snaps[i][slot]) for i in bank.ple_states)]
        if upd: Tensor.realize(*upd)
      return TinyJit(_rb_fn)

    def _make_sync_pending(slot:int) -> TinyJit:
      def _sp_fn():
        b_ph.assign(b_vh[:, slot:slot + 1].contiguous()).realize()
      return TinyJit(_sp_fn)

    draft_jits = {k: _make_draft(k, eff_draft_vocab) for k in range(1, max_draft + 2)}
    draft_chain_jit = _make_draft_chain(eff_draft_vocab) if max_draft >= 2 else None
    draft2_jits = {k: _make_draft2(k, eff_draft_vocab) for k in range(1, max_draft + 2)} if max_draft >= 2 else None
    draft3_jits = {k: _make_draft3(k, eff_draft_vocab) for k in range(1, max_draft + 2)} if max_draft >= 3 else None
    draft_full_jits = {k: _make_draft(k, 0) for k in range(1, max_draft + 2)} if eff_draft_vocab > 0 else None
    draft_chain_full_jit = _make_draft_chain(0) if (eff_draft_vocab > 0 and max_draft >= 2) else None
    draft2_full_jits = {k: _make_draft2(k, 0) for k in range(1, max_draft + 2)} if (eff_draft_vocab > 0 and max_draft >= 2) else None
    draft3_full_jits = {k: _make_draft3(k, 0) for k in range(1, max_draft + 2)} if (eff_draft_vocab > 0 and max_draft >= 3) else None
    verify_jits = {T_v: _make_verify(T_v) for T_v in range(2, max_draft + 2)}
    rollback_jits = {s: _make_rollback(s) for s in range(max_draft)}
    sync_pending_jits = {s: _make_sync_pending(s) for s in range(max_draft + 1)}
    tok_dev = dev if isinstance(dev, str) else dev[0]
    return MTPBundle(max_draft, draft_jits, draft_chain_jit, verify_jits, rollback_jits, sync_pending_jits, tok_dev,
                     draft2_jits=draft2_jits, draft3_jits=draft3_jits, draft_vocab=eff_draft_vocab,
                     draft_full_jits=draft_full_jits, draft_chain_full_jit=draft_chain_full_jit,
                     draft2_full_jits=draft2_full_jits, draft3_full_jits=draft3_full_jits,
                     draft2_stochastic=True, deferred_rollback=True)

  slot_mtp_bundles: list[MTPBundle|None] = [(_make_mtp_bundle(banks[s], s) if (has_mtp and s < mtp_slots) else None) for s in range(n_slots)]
  mtp_bundle: MTPBundle|None = slot_mtp_bundles[0]

  batch_mtp_bundle: BatchMTPBundle|None = None
  if has_mtp and use_paged_kv and mtp_slots >= 2:
    assert mtp_verify_h_all is not None and bmtp_draft_h is not None
    tok_dev_b = dev if isinstance(dev, str) else dev[0]
    def _make_b2_draft(K_max:int, d_vocab:int=0) -> TinyJit:
      T_d = 2 * K_max
      tag = f"bdraft_{K_max}" if d_vocab == 0 else f"bdraft_{K_max}_v{d_vocab}"
      def _bd_fn(tokens:Tensor, h_idx_t:Tensor, pos_t:Tensor, bt_t:Tensor, temps:Tensor, max_pos:int|UOp) -> Tensor:
        t_in = tokens.to(dev)
        h_idx_o = _place_meta(h_idx_t, out_dev)
        h_in = mtp_verify_h_all.reshape(mtp_slots * (max_draft + 1), C_hc * D)[h_idx_o].reshape(1, T_d, C_hc, D).contiguous()
        out_d, _, _ = _mtp_block_paged_batch(t_in, h_in, pos_t, bt_t, max_pos, K_max, temps, save_draft_h=True, draft_vocab=d_vocab)
        if out_d.dtype == dtypes.int32 and isinstance(out_d.device, str) and out_d.device.startswith("AMD"): return out_d
        return _to_host_out(tag, out_d)
      return TinyJit(_bd_fn)

    def _make_b2_draft_chain(d_vocab:int=0) -> TinyJit:
      tag = "bdraft_chain" if d_vocab == 0 else f"bdraft_chain_v{d_vocab}"
      def _b2_draft_chain_fn(tokens:Tensor, pos_t:Tensor, bt_t:Tensor, temps:Tensor, max_pos:int|UOp) -> Tensor:
        t_in = tokens.to(dev)
        h_in = bmtp_draft_h.reshape(1, 2, C_hc, D).contiguous()
        out_d, _, _ = _mtp_block_paged_batch(t_in, h_in, pos_t, bt_t, max_pos, 1, temps, save_draft_h=False, draft_vocab=d_vocab)
        if out_d.dtype == dtypes.int32 and isinstance(out_d.device, str) and out_d.device.startswith("AMD"): return out_d
        return _to_host_out(tag, out_d)
      return TinyJit(_b2_draft_chain_fn)

    def _make_b2_draft2(K_max:int, d_vocab:int=0) -> TinyJit:
      T_d = 2 * K_max
      tag = f"bdraft2_{K_max}" if d_vocab == 0 else f"bdraft2_{K_max}_v{d_vocab}"
      def _bd2_fn(tokens:Tensor, h_idx_t:Tensor, pos_t:Tensor, bt_t:Tensor, pos2_t:Tensor, bt2_t:Tensor,
                  temps:Tensor, max_pos:int|UOp, max_pos2:int|UOp) -> Tensor|tuple[Tensor, Tensor]:
        t_in = tokens.to(dev)
        h_idx_o = _place_meta(h_idx_t, out_dev)
        h_in = mtp_verify_h_all.reshape(mtp_slots * (max_draft + 1), C_hc * D)[h_idx_o].reshape(1, T_d, C_hc, D).contiguous()
        d1_out, h_last_2, kv_st1 = _mtp_block_paged_batch(t_in, h_in, pos_t, bt_t, max_pos, K_max, temps, save_draft_h=False, draft_vocab=d_vocab)
        d1_2 = _sample_from_out_gpu_batch(d1_out, temps).contiguous()
        d2_out, _, _ = _mtp_block_paged_batch(d1_2.to(dev), h_last_2, pos2_t, bt2_t, max_pos2, 1, temps, save_draft_h=False,
                                              kv_state=kv_st1, draft_vocab=d_vocab)
        d2_2 = _sample_from_out_gpu_batch(d2_out, temps).contiguous()
        out_12 = Tensor.cat(d1_2, d2_2, dim=1).contiguous()
        if d1_out.dtype == dtypes.int32:
          return _to_host_out(tag, out_12)
        cands_12 = Tensor.stack(d1_out.contiguous(), d2_out.contiguous(), dim=0).contiguous()
        return _to_host_out(f"{tag}_tok", out_12), _to_host_out(f"{tag}_cands", cands_12)
      return TinyJit(_bd2_fn)

    def _make_b2_verify(T_ver:int) -> TinyJit:
      T_tot = 2 * T_ver
      def _bv_fn(tokens:Tensor, slot_ids_t:Tensor, pos_t:Tensor, bt_t:Tensor, temps:Tensor, max_pos:int|UOp) -> Tensor:
        t_in = tokens.to(dev)
        x0 = _embed_toks(t_in, T_tot, T_tot)
        k_init = QK.hc_res_norm(C_hc, D, T_tot, mode=2, eps=c.norm_eps, x_dt=x0.dtype, w_dt=w_a0_dev.dtype, xn_dt=dtypes.float32)
        x, xn = ops.run_uop(k_init, (_alloc((1, T_tot, C_hc, D), d=dev), _alloc((1, T_tot, C_hc * D), dtypes.float32, d=dev)), x0, w_a0_dev, T_tot)
        x_all, xn_all = _run_blocks_static_batch(x, xn, range(c.n_blk), 2, slot_ids_t, pos_t, bt_t, max_pos, T_ver=T_ver)
        if x_all.device != out_dev: x_all = _pipe_to(x_all, out_dev)
        if xn_all.device != out_dev: xn_all = _pipe_to(xn_all, out_dev)
        x0_v, x1_v = x_all[:, :T_ver], x_all[:, T_ver:]
        if T_ver < max_draft + 1:
          pad_z = Tensor.zeros(1, max_draft + 1 - T_ver, C_hc, D, device=out_dev)
          x0_v, x1_v = x0_v.cat(pad_z, dim=1), x1_v.cat(pad_z, dim=1)
        if mtp_slots == 2:
          vh_both = Tensor.cat(x0_v, x1_v, dim=0).contiguous()
          vh_st = mtp_verify_h_all.uop.store(vh_both.uop)
        else:
          sids_o = _place_meta(slot_ids_t, out_dev)
          idx_s = Tensor(list(range(mtp_slots)), dtype=dtypes.int32, device=out_dev).reshape(mtp_slots, 1, 1, 1)
          vh_upd = (idx_s == sids_o[0]).where(x0_v, (idx_s == sids_o[1]).where(x1_v, mtp_verify_h_all)).contiguous()
          vh_st = mtp_verify_h_all.uop.after(vh_upd.uop).store(vh_upd.uop)
        h_out, _ = _hc_mix(xn_all, "output_hc_down.weight", "output_hc_up.weight", T_tot, T_tot, dtypes.float32)
        h_out = Tensor(h_out.uop.after(vh_st))
        lg_all = _lin("output.weight", h_out, T_tot).float()
        out_ver = sample_batch(lg_all, _pipe_to(temps, out_dev0), c.vocab_size)
        if out_ver.dtype == dtypes.int32 and getenv("GFX900_BATCH_SAMPLE", 1) and isinstance(out_dev0, str) and out_dev0.startswith("AMD"):
          return out_ver
        return _to_host_out(f"bver_{T_ver}", out_ver)
      return TinyJit(_bv_fn)

    b_max_draft = min(max_draft, 2)
    bd_jits = {K_m: _make_b2_draft(K_m, eff_draft_vocab) for K_m in range(1, b_max_draft + 2)}
    bdc_jit = _make_b2_draft_chain(eff_draft_vocab) if b_max_draft >= 2 else None
    bd2_jits = {K_m: _make_b2_draft2(K_m, eff_draft_vocab) for K_m in range(1, b_max_draft + 2)} if b_max_draft >= 2 else None
    bd_full_jits = {K_m: _make_b2_draft(K_m, 0) for K_m in range(1, b_max_draft + 2)} if eff_draft_vocab > 0 else None
    bdc_full_jit = _make_b2_draft_chain(0) if (eff_draft_vocab > 0 and b_max_draft >= 2) else None
    bd2_full_jits = {K_m: _make_b2_draft2(K_m, 0) for K_m in range(1, b_max_draft + 2)} if (eff_draft_vocab > 0 and b_max_draft >= 2) else None
    bv_jits = {T_v: _make_b2_verify(T_v) for T_v in range(2, b_max_draft + 2)}
    b3_draft_jits: dict[int, TinyJit]|None = None
    b3_draft_full_jits: dict[int, TinyJit]|None = None
    b3_verify_jit: TinyJit|None = None
    if mtp_slots >= 3:
      def _make_b3_draft(K_max:int, d_vocab:int=0) -> TinyJit:
        T_d = 3 * K_max
        tag = f"b3draft_{K_max}" if d_vocab == 0 else f"b3draft_{K_max}_v{d_vocab}"
        def _b3d_fn(tokens:Tensor, h_idx_t:Tensor, pos_t:Tensor, bt_t:Tensor, temps:Tensor, max_pos:int|UOp) -> Tensor:
          t_in = tokens.to(dev)
          h_idx_o = _place_meta(h_idx_t, out_dev)
          h_in = mtp_verify_h_all.reshape(mtp_slots * (max_draft + 1), C_hc * D)[h_idx_o].reshape(1, T_d, C_hc, D).contiguous()
          out_d, _, _ = _mtp_block_paged_batch(t_in, h_in, pos_t, bt_t, max_pos, K_max, temps, save_draft_h=False,
                                               draft_vocab=d_vocab, B=3)
          if out_d.dtype == dtypes.int32 and isinstance(out_d.device, str) and out_d.device.startswith("AMD"): return out_d
          return _to_host_out(tag, out_d)
        return TinyJit(_b3d_fn)

      def _make_b3_verify() -> TinyJit:
        T_ver, T_tot = 2, 6
        def _b3v_fn(tokens:Tensor, slot_ids_t:Tensor, pos_t:Tensor, bt_t:Tensor, temps:Tensor, max_pos:int|UOp) -> Tensor:
          t_in = tokens.to(dev)
          x0 = _embed_toks(t_in, T_tot, T_tot)
          k_init = QK.hc_res_norm(C_hc, D, T_tot, mode=2, eps=c.norm_eps, x_dt=x0.dtype, w_dt=w_a0_dev.dtype, xn_dt=dtypes.float32)
          x, xn = ops.run_uop(k_init, (_alloc((1, T_tot, C_hc, D), d=dev), _alloc((1, T_tot, C_hc * D), dtypes.float32, d=dev)), x0, w_a0_dev, T_tot)
          x_all, xn_all = _run_blocks_static_batch(x, xn, range(c.n_blk), 3, slot_ids_t, pos_t, bt_t, max_pos, T_ver=T_ver)
          if x_all.device != out_dev: x_all = _pipe_to(x_all, out_dev)
          if xn_all.device != out_dev: xn_all = _pipe_to(xn_all, out_dev)
          x_vs = [x_all[:, bi * T_ver:(bi + 1) * T_ver] for bi in range(3)]
          if T_ver < max_draft + 1:
            pad_z = Tensor.zeros(1, max_draft + 1 - T_ver, C_hc, D, device=out_dev)
            x_vs = [xv.cat(pad_z, dim=1) for xv in x_vs]
          sids_o = _place_meta(slot_ids_t, out_dev)
          idx_s = Tensor(list(range(mtp_slots)), dtype=dtypes.int32, device=out_dev).reshape(mtp_slots, 1, 1, 1)
          vh_upd = mtp_verify_h_all
          for bi in range(3): vh_upd = (idx_s == sids_o[bi]).where(x_vs[bi], vh_upd)
          vh_upd = vh_upd.contiguous()
          vh_st = mtp_verify_h_all.uop.after(vh_upd.uop).store(vh_upd.uop)
          h_out, _ = _hc_mix(xn_all, "output_hc_down.weight", "output_hc_up.weight", T_tot, T_tot, dtypes.float32)
          h_out = Tensor(h_out.uop.after(vh_st))
          lg_all = _lin("output.weight", h_out, T_tot).float()
          out_ver = sample_batch(lg_all, _pipe_to(temps, out_dev0), c.vocab_size)
          if out_ver.dtype == dtypes.int32 and getenv("GFX900_BATCH_SAMPLE", 1) and isinstance(out_dev0, str) and out_dev0.startswith("AMD"):
            return out_ver
          return _to_host_out("b3ver_2", out_ver)
        return TinyJit(_b3v_fn)

      b3_draft_jits = {K_m: _make_b3_draft(K_m, eff_draft_vocab) for K_m in (1, 2)}
      b3_draft_full_jits = {K_m: _make_b3_draft(K_m, 0) for K_m in (1, 2)} if eff_draft_vocab > 0 else None
      b3_verify_jit = _make_b3_verify()

    batch_mtp_bundle = BatchMTPBundle(b_max_draft, mtp_slots, bd_jits, bdc_jit, bv_jits, tok_dev_b,
                                      draft2_jits=bd2_jits, draft_vocab=eff_draft_vocab,
                                      draft_full_jits=bd_full_jits, draft_chain_full_jit=bdc_full_jit,
                                      draft2_full_jits=bd2_full_jits, draft2_stochastic=True,
                                      h_stride=max_draft + 1,
                                      b3_draft_jits=b3_draft_jits, b3_draft_full_jits=b3_draft_full_jits,
                                      b3_verify_jit=b3_verify_jit)

  def _write_ple(pt:GGUFPackedTable, li:int, tokens:list[int], sp:int, n_toks:int, chunk_size:int):
    pt.write(sp, ple_hash_ids(tokens, sp, n_toks, c, li), c.max_context + chunk_size)

  def _write_batch_ple(pt:GGUFPackedTable, li:int, slot_ids:tuple[int, ...], histories:list[list[int]], start_poses:list[int], B_pad:int,
                       n_toks_per_slot:int=1):
    batch_ids: list[list[int]] = []
    for bi in range(len(slot_ids)):
      batch_ids.extend(ple_hash_ids(histories[bi], start_poses[bi], n_toks_per_slot, c, li))
    if batch_ids: pt.write(0, batch_ids, max(max_batch_ple_rows, len(batch_ids)))

  ple_writes: list[Callable] = [functools.partial(_write_ple, pt, li) for li, pt in enumerate(ple_tables.values())]
  batch_ple_writes: list[Callable] = [functools.partial(_write_batch_ple, pt, li) for li, pt in enumerate(batch_ple_tables.values())]
  def _bank_rec_states(b:_SlotBank) -> list[Tensor]:
    rs = [*b.conv_states.values(), *b.rec_states.values(), *b.ple_states.values()]
    if b.mtp_pending_h is not None and b.mtp_verify_h is not None: rs += [b.mtp_pending_h, b.mtp_verify_h]
    return rs
  rec_state_tensors: list[Tensor] = _bank_rec_states(bank0)
  runner_weights = dict(weights)
  for k, (a, bt, sc) in loras.items():
    runner_weights[f"__lora__.{k}.a"], runner_weights[f"__lora__.{k}.bt"], runner_weights[f"__lora__.{k}.s"] = a, bt, sc
  vision_kernels = (K.gfx900_gemm_dense, K.gfx900_vit_flash_attn) if tgt == (9, 0, 0) else None
  n_pipe_stages = len(stages) if pipe_stage_fxns is not None else (len(unique_devs) if amd_pipe else 1)
  p_out_dev = out_dev if amd_pipe else None
  pipe_pf_chunk = 512 * max(2 * (n_pipe_stages + 1), 8) if (amd_pipe and n_pipe_stages >= 2 and 512 in cs_list) else 512
  default_pf_chunk = max_cs if (tgt == (9, 0, 0) and sharded) else (256 if sharded else pipe_pf_chunk)
  def _bank_kv_specs(b:_SlotBank) -> list[KVCacheSliceSpec]:
    if use_paged_kv:
      return [*(KVCacheSliceSpec(shared_kvs[i], 3, PAGE_SIZE) for i in sorted(shared_kvs) if i < c.n_blk),
              *(KVCacheSliceSpec(shared_kv_scales[i], 3, PAGE_SIZE) for i in sorted(shared_kv_scales) if i < c.n_blk),
              *(KVCacheSliceSpec(shared_kgs[i], 1, PAGE_SIZE) for i in sorted(shared_kgs) if i < c.n_blk),
              *(KVCacheSliceSpec(shared_kps[i], 1, PAGE_SIZE // kp_i) for i in sorted(shared_kps) if i < c.n_blk)]
    return [*(KVCacheSliceSpec(b.kvs[i], 3) for i in sorted(b.kvs) if i < c.n_blk),
            *(KVCacheSliceSpec(b.kv_scales[i], 3) for i in sorted(b.kv_scales) if i < c.n_blk),
            *(KVCacheSliceSpec(b.kgs[i], 1) for i in sorted(b.kgs) if i < c.n_blk),
            *(KVCacheSliceSpec(b.kps[i], 1, 0, kp_i) for i in sorted(b.kps) if i < c.n_blk)]
  def _bank_mtp_kv_specs(b:_SlotBank) -> list[KVCacheSliceSpec]:
    if not has_mtp: return []
    if use_paged_kv:
      return [*(KVCacheSliceSpec(shared_kvs[i], 3, PAGE_SIZE) for i in sorted(shared_kvs) if i == c.n_blk),
              *(KVCacheSliceSpec(shared_kv_scales[i], 3, PAGE_SIZE) for i in sorted(shared_kv_scales) if i == c.n_blk),
              *(KVCacheSliceSpec(shared_kgs[i], 1, PAGE_SIZE) for i in sorted(shared_kgs) if i == c.n_blk),
              *(KVCacheSliceSpec(shared_kps[i], 1, PAGE_SIZE // kp_i) for i in sorted(shared_kps) if i == c.n_blk)]
    return [*(KVCacheSliceSpec(b.kvs[i], 3) for i in sorted(b.kvs) if i == c.n_blk),
            *(KVCacheSliceSpec(b.kv_scales[i], 3) for i in sorted(b.kv_scales) if i == c.n_blk),
            *(KVCacheSliceSpec(b.kgs[i], 1) for i in sorted(b.kgs) if i == c.n_blk),
            *(KVCacheSliceSpec(b.kps[i], 1, 0, kp_i) for i in sorted(b.kps) if i == c.n_blk)]
  def _bank_n_mtp_rec(b:_SlotBank) -> int:
    return 2 if (b.mtp_pending_h is not None and b.mtp_verify_h is not None) else 0

  if n_slots == 1:
    step0 = _make_step(bank0, use_mtp=has_mtp)
    single_caches = [*caches, *bt_prefill_by_dev.values(), *frq_by_dev.values()] if use_paged_kv else [*caches, *frq_by_dev.values()]
    runner = LLMRunner({cs: TinyJit(step0) for cs in (1, *cs_list)}, runner_weights, c.max_context, recurrent=True, caches=single_caches,
                       ple_writes=ple_writes, recurrent_states=rec_state_tensors,
                       pipe_stages=n_pipe_stages, pipe_out_dev=p_out_dev, pipe_stage_fxns=pipe_stage_fxns, mtp=mtp_bundle,
                       embed_toks_fn=_embed_toks_pub, embd_stage0_fxn=embd_stage0_fxn, embd_step_fxn=embd_step0, set_mrope_fn=_set_mrope,
                       vision_kernels=vision_kernels,
                       page_manager=page_manager, max_pages=max_pages if use_paged_kv else 0,
                       sync_slot_bt_fn=_sync_slot_bt if use_paged_kv else None, slot_idx=0, prefill_chunk=default_pf_chunk,
                       kv_cache_specs=_bank_kv_specs(bank0), mtp_kv_cache_specs=_bank_mtp_kv_specs(bank0), n_mtp_rec_states=_bank_n_mtp_rec(bank0))
    if p2p_ar_state is not None: runner._p2p_ar_state = p2p_ar_state  # type: ignore[attr-defined]
    if _host_out_bufs: runner._mtp_host_bufs = _host_out_bufs  # type: ignore[attr-defined]
    if bt_prefill_by_dev: runner._bt_prefill_tensors = list(bt_prefill_by_dev.values())  # type: ignore[attr-defined]
    if frq_by_dev:
      runner._mrope_frq_tensors = list(frq_by_dev.values())  # type: ignore[attr-defined]
      runner._mrope_meta = [f_len, c.rope_dim, float(c.rope_theta), list(mrope_sections)]  # type: ignore[attr-defined]
    runner._embd_dim = D  # type: ignore[attr-defined]
    return runner
  slot_runners: list[LLMRunner] = []
  for s, b in enumerate(banks):
    s_use_mtp = has_mtp and s < mtp_slots
    s_step = _make_step(b, use_mtp=s_use_mtp)
    s_ple = [functools.partial(_write_ple, pt, li) for li, pt in enumerate(b.ple_tables.values())]
    s_rec = _bank_rec_states(b)
    s_pipe = pipe_stage_fxns if s == 0 else _make_pipe_stage_fxns(b, use_mtp=s_use_mtp)
    s_embd_s0 = embd_stage0_fxn if s == 0 else _make_embd_stage0_fxn(b, use_mtp=s_use_mtp)
    s_embd_step = embd_step0 if s == 0 else _make_embd_step(b, use_mtp=s_use_mtp)
    slot_runners.append(LLMRunner({cs: TinyJit(s_step) for cs in (1, *cs_list)}, {}, c.max_context, recurrent=True, caches=slot_cache_lists[s],
                                  ple_writes=s_ple, recurrent_states=s_rec,
                                  pipe_stages=n_pipe_stages, pipe_out_dev=p_out_dev, pipe_stage_fxns=s_pipe,
                                  mtp=slot_mtp_bundles[s],
                                  embed_toks_fn=_embed_toks_pub, embd_stage0_fxn=s_embd_s0, embd_step_fxn=s_embd_step, set_mrope_fn=_set_mrope,
                                  vision_kernels=vision_kernels,
                                  page_manager=page_manager, max_pages=max_pages if use_paged_kv else 0,
                                  sync_slot_bt_fn=_sync_slot_bt if use_paged_kv else None, slot_idx=s, prefill_chunk=default_pf_chunk,
                                  kv_cache_specs=_bank_kv_specs(b), mtp_kv_cache_specs=(_bank_mtp_kv_specs(b) if s_use_mtp else None), n_mtp_rec_states=(_bank_n_mtp_rec(b) if s_use_mtp else 0)))
  max_b_dec = min(n_slots, 4)
  static_batch_jits = ({B: TinyJit(_make_static_batch_step(B)) for B in range(1, max_b_dec + 1)} if use_paged_kv else {})
  batch_decode_jits = {} if use_paged_kv else {(0, 1): TinyJit(_make_batch_step((0, 1)))}
  batch_decode_factory = None if use_paged_kv else (lambda sids: TinyJit(_make_batch_step(sids)))
  root_extra_caches = ([*conv_states_all.values(), *rec_states_all.values(), *ple_states_all.values(),
                        *conv_snaps_all.values(), *rec_snaps_all.values(), *ple_snaps_all.values(),
                        *([mtp_pending_h_all, mtp_verify_h_all, mtp_draft_h_all, bmtp_draft_h]
                          if (mtp_pending_h_all is not None and mtp_verify_h_all is not None and mtp_draft_h_all is not None and bmtp_draft_h is not None) else []),
                        *bt_prefill_by_dev.values(), *(pt.rows for pt in batch_ple_tables.values()), *frq_by_dev.values()]
                       if use_paged_kv else [*frq_by_dev.values()])
  runner = LLMRunner(slot_runners[0].jits, runner_weights, c.max_context, recurrent=True, caches=root_extra_caches,
                     ple_writes=slot_runners[0].ple_writes, recurrent_states=slot_runners[0]._recurrent_states,
                     pipe_stages=n_pipe_stages, pipe_out_dev=p_out_dev, pipe_stage_fxns=slot_runners[0]._pipe_stage_fxns,
                     mtp=mtp_bundle, batch_mtp=batch_mtp_bundle,
                     slot_runners=slot_runners, batch_decode_jits=batch_decode_jits,
                     batch_decode_factory=batch_decode_factory, max_batch_decode=max_b_dec,
                     share_slot_jits=True,
                     embed_toks_fn=_embed_toks_pub, embd_stage0_fxn=embd_stage0_fxn, embd_step_fxn=embd_step0, set_mrope_fn=_set_mrope,
                     vision_kernels=vision_kernels,
                     static_batch_jits=static_batch_jits, page_manager=page_manager, max_pages=max_pages if use_paged_kv else 0,
                     sync_slot_bt_fn=_sync_slot_bt if use_paged_kv else None, batch_ple_writes=batch_ple_writes,
                     prefill_chunk=default_pf_chunk, kv_cache_specs=slot_runners[0]._kv_cache_specs)
  if p2p_ar_state is not None: runner._p2p_ar_state = p2p_ar_state  # type: ignore[attr-defined]
  if _host_out_bufs: runner._mtp_host_bufs = _host_out_bufs  # type: ignore[attr-defined]
  if bt_prefill_by_dev: runner._bt_prefill_tensors = list(bt_prefill_by_dev.values())  # type: ignore[attr-defined]
  if batch_ple_tables: runner._batch_ple_rows = [pt.rows for pt in batch_ple_tables.values()]  # type: ignore[attr-defined]
  if frq_by_dev:
    runner._mrope_frq_tensors = list(frq_by_dev.values())  # type: ignore[attr-defined]
    runner._mrope_meta = [f_len, c.rope_dim, float(c.rope_theta), list(mrope_sections)]  # type: ignore[attr-defined]
  runner._embd_dim = D  # type: ignore[attr-defined]
  return runner
