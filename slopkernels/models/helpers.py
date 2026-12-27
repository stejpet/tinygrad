from __future__ import annotations
from typing import Callable
from tinygrad import Tensor, UOp, dtypes
from tinygrad.device import BufferSpec
from tinygrad.helpers import ContextVar, getenv, round_up

TOPK_SAMPLE = ContextVar("TOPK_SAMPLE", 0)
KV_Q8 = ContextVar("KV_Q8", 0)
PAGED_KV = ContextVar("PAGED_KV", -1)
B2B_MAX_CS = ContextVar("B2B_MAX_CS", 64)
GFX900_FAST_LORA_PREFILL = ContextVar("GFX900_FAST_LORA_PREFILL", 1)
from tinygrad.llm import ops
from tinygrad.llm.gguf import find_packed
from tinygrad.llm.lora import apply_lora
from slopkernels.models import kernels as K
from slopkernels.specs.ops import finalize_logits, linear

def prefill_sizes(max_context:int, chunk_sizes:tuple[int, ...]|None) -> tuple[tuple[int, ...], int, int]:
  default_cs: tuple[int, ...] = ((64, 256) if max_context >= 512 else (32,) if max_context >= 32 else ())
  cs_list = tuple(sorted(set(chunk_sizes if chunk_sizes is not None else default_cs)))
  assert all(cs >= 32 and cs % 32 == 0 and cs <= max_context for cs in cs_list), f"invalid prefill chunk_sizes={cs_list}"
  return cs_list, max_context + max(cs_list, default=1) - 1, round_up(max_context, 64)

def embed(w:Tensor, idx:Tensor) -> Tensor:
  if w.uop.axis is None: return w[idx]
  return (Tensor.arange(w.shape[0]) == idx.unsqueeze(-1)).unsqueeze(-1).where(w, 0).sum(-2, dtype=w.dtype)

def kv_update(cache:Tensor, kv:Tensor, sp:int|UOp, ring:int=0) -> Tensor:
  p = sp % ring if ring else sp
  if not ring or kv.max_shape[3] == 1: return Tensor(cache.uop.after(cache[:, :, :, p:p + kv.shape[3]].uop.store(kv.cast(cache.dtype).uop)))
  in_range = ((Tensor.arange(ring) + Tensor(ring - p)) % ring < Tensor(kv.shape[3])).reshape(1, 1, 1, ring, 1)
  vp = kv.cast(cache.dtype).pad_to((*kv.shape[:3], ring, kv.shape[4]))
  rolled = vp.cat(vp, dim=3)[:, :, :, ring - p:2 * ring - p]
  return Tensor(cache.uop.after(cache.uop.store(in_range.where(rolled, cache).uop)))

def packed_weights(weights:dict[str, Tensor]) -> dict[str, tuple[int, Tensor, int, int, int|None]]:
  return {k: (fp[0], fp[1], int(w.shape[1]), int(w.shape[0]), w.uop.axis)
          for k, w in weights.items() if w.ndim == 2 and (fp := find_packed(w, int(w.shape[-1]))) is not None}

def apply_lora_fast(x:Tensor, out:Tensor, lora:tuple[Tensor, Tensor, Tensor], *,
                    valid_tokens:int|UOp|None=None, reduce:bool=True) -> Tensor:
  """gfx900 fast prefill LoRA path (Stage 1 + Stage 2 fused add); falls back cleanly to tinygrad.llm.lora.apply_lora."""
  if not GFX900_FAST_LORA_PREFILL.value or ops.amd_target(out.device) != (9, 0, 0):
    return apply_lora(x, out, lora, reduce=reduce)
  A_cat, B_t_cat, s_cat = lora
  if (x.device != out.device or A_cat.device != out.device or B_t_cat.device != out.device or s_cat.device != out.device
      or x.ndim != 3 or not all(isinstance(d, int) for d in x.shape) or not all(isinstance(d, int) for d in out.shape)
      or int(x.shape[0]) != 1 or A_cat.dtype != dtypes.half or B_t_cat.dtype != dtypes.half or s_cat.dtype != dtypes.float32
      or x.dtype not in (dtypes.float32, dtypes.bfloat16, dtypes.half)
      or out.dtype not in (dtypes.float32, dtypes.bfloat16, dtypes.half)
      or s_cat.uop.axis is not None or int(x.shape[-1]) != int(A_cat.shape[1]) or int(B_t_cat.shape[1]) != int(out.shape[-1])):
    return apply_lora(x, out, lora, reduce=reduce)
  R = int(A_cat.shape[0])
  if R < 1 or int(B_t_cat.shape[0]) != R or int(s_cat.shape[0]) != R:
    return apply_lora(x, out, lora, reduce=reduce)
  R_pad = round_up(R, 32)
  def _buf(t:Tensor) -> Tensor: return t if t.uop.has_buffer_identity(after_ok=True) else t.contiguous()
  if A_cat.uop.axis is None and B_t_cat.uop.axis is None:
    if (x.uop.axis in (None, 1) and out.ndim == 3 and out.uop.axis == x.uop.axis
        and int(out.shape[0]) == 1 and int(out.shape[1]) == int(x.shape[1])):
      M_loc, K_loc, N_loc = int(x.uop.max_shard_shape[1]), int(A_cat.shape[1]), int(B_t_cat.shape[1])
      if M_loc >= 16 and K_loc % 32 == 0 and N_loc % 64 == 0:
        vt = M_loc if x.uop.axis == 1 else (valid_tokens if valid_tokens is not None else M_loc)
        ax_m = x.uop.axis
        x_c, o_c, a_c, b_c, s_c = _buf(x), _buf(out), _buf(A_cat), _buf(B_t_cat), _buf(s_cat)
        h = ops.run_uop(K.gfx900_lora_a_prefill(M_loc, R, K_loc, x_c.dtype, dtypes.half),
                        (UOp.alloc((1, M_loc, R_pad), dtypes.half, device=out.device, axis=ax_m),), a_c, x_c, s_c, vt)[0]
        return ops.run_uop(K.gfx900_lora_b_add_prefill(M_loc, N_loc, R, R_pad, dtypes.half, o_c.dtype),
                           (UOp.alloc((1, M_loc, N_loc), o_c.dtype, device=out.device, axis=ax_m),), o_c, b_c, h, vt)[0]
  elif A_cat.uop.axis is None and B_t_cat.uop.axis == 1:
    if (isinstance(out.device, tuple) and x.uop.axis is None and out.ndim == 3 and out.uop.axis == 2
        and int(out.shape[0]) == 1 and int(out.shape[1]) == int(x.shape[1])):
      M_loc, K_loc, N_loc = int(x.shape[1]), int(A_cat.shape[1]), int(B_t_cat.uop.max_shard_shape[1])
      if int(out.uop.max_shard_shape[2]) == N_loc and M_loc >= 16 and K_loc % 32 == 0 and N_loc % 64 == 0:
        vt = valid_tokens if valid_tokens is not None else M_loc
        x_c, o_c, a_c, b_c, s_c = _buf(x), _buf(out), _buf(A_cat), _buf(B_t_cat), _buf(s_cat)
        h = ops.run_uop(K.gfx900_lora_a_prefill(M_loc, R, K_loc, x_c.dtype, dtypes.half),
                        (UOp.alloc((1, M_loc, R_pad), dtypes.half, device=out.device, axis=None),), a_c, x_c, s_c, vt)[0]
        return ops.run_uop(K.gfx900_lora_b_add_prefill(M_loc, N_loc, R, R_pad, dtypes.half, o_c.dtype),
                           (UOp.alloc((1, M_loc, N_loc), o_c.dtype, device=out.device, axis=2),), o_c, b_c, h, vt)[0]
  elif A_cat.uop.axis == 1 and B_t_cat.uop.axis is None:
    if isinstance(out.device, tuple) and x.uop.axis == 2:
      ndev = len(out.device)
      M_loc, K_loc, N_loc = int(x.shape[1]), int(A_cat.uop.max_shard_shape[1]), int(B_t_cat.shape[1])
      if int(x.uop.max_shard_shape[2]) == K_loc and M_loc >= 16 and K_loc % 32 == 0 and N_loc % 64 == 0:
        vt = valid_tokens if valid_tokens is not None else M_loc
        if (not reduce and out.uop.axis == 0 and out.ndim == 4
            and int(out.shape[0]) == ndev and int(out.shape[1]) == 1 and int(out.shape[2]) == M_loc and int(out.shape[3]) == N_loc):
          x_c, o_c, a_c, b_c, s_c = _buf(x), _buf(out).reshape(ndev, M_loc, N_loc), _buf(A_cat), _buf(B_t_cat), _buf(s_cat)
          h_loc = ops.run_uop(K.gfx900_lora_a_prefill(M_loc, R, K_loc, x_c.dtype, dtypes.half),
                              (UOp.alloc((1, M_loc, R_pad), dtypes.half, device=out.device, axis=0),), a_c, x_c, s_c, vt)[0]
          out_3d = ops.run_uop(K.gfx900_lora_b_add_prefill(M_loc, N_loc, R, R_pad, dtypes.half, o_c.dtype),
                               (UOp.alloc((1, M_loc, N_loc), o_c.dtype, device=out.device, axis=0),), o_c, b_c, h_loc, vt)[0]
          return out_3d.reshape(ndev, 1, M_loc, N_loc)
        if reduce and out.uop.axis is None and out.ndim == 3 and int(out.shape[0]) == 1 and int(out.shape[1]) == M_loc and int(out.shape[2]) == N_loc:
          x_c, o_c, a_c, b_c, s_c = _buf(x), _buf(out), _buf(A_cat), _buf(B_t_cat), _buf(s_cat)
          h_loc = ops.run_uop(K.gfx900_lora_a_prefill(M_loc, R, K_loc, x_c.dtype, dtypes.float32),
                              (UOp.alloc((1, M_loc, R_pad), dtypes.float32, device=out.device, axis=0),), a_c, x_c, s_c, vt)[0]
          h = _buf(h_loc.sum(0).reshape(1, M_loc, R_pad))
          return ops.run_uop(K.gfx900_lora_b_add_prefill(M_loc, N_loc, R, R_pad, dtypes.float32, o_c.dtype),
                             (UOp.alloc((1, M_loc, N_loc), o_c.dtype, device=out.device, axis=None),), o_c, b_c, h, vt)[0]
  return apply_lora(x, out, lora, reduce=reduce)

def make_lin(weights:dict[str, Tensor], packed:dict[str, tuple[int, Tensor, int, int, int|None]]|None=None,
             loras:dict[str, tuple[Tensor, Tensor, Tensor]]|None=None) -> Callable[..., Tensor]:
  packed = packed_weights(weights) if packed is None else packed
  loras = loras or {}
  def _lin(key:str, x:Tensor, valid_tokens:int|UOp|None=None, reduce:bool=True) -> Tensor:
    out: Tensor|None = None
    if (p := packed.get(key)) is not None:
      out = ops.linear_quant(p[1], x, p[0], in_features=p[2], out_features=p[3], shard_axis=p[4],
                             valid_tokens=valid_tokens, reduce=reduce)
    elif reduce:
      out = ops.linear_dense(weights[key], x)
    if out is None:
      assert reduce, f"reduce=False requires packed linear_quant for {key}"
      out = linear(x, weights[key])
    if (lr := loras.get(key)) is not None: out = apply_lora_fast(x, out, lr, valid_tokens=valid_tokens, reduce=reduce)
    return out
  return _lin

def sample(lg:Tensor, temperature:Tensor, vocab_size:int, scale:float=1.0, softcap:float=0.0, dev_stride:int=0) -> Tensor:
  dev0 = lg.device[0] if isinstance(lg.device, tuple) else lg.device
  out_spec = BufferSpec(host=True, uncached=True, cpu_access=True) if isinstance(dev0, str) and dev0.startswith("AMD") else None
  if isinstance(lg.device, tuple) and lg.uop.axis == 1:
    ndev, v_loc = len(lg.device), int(lg.uop.max_shard_shape[1])
    if (t := ops.amd_target(lg.device)) is not None and t[0] in (9, 11, 12) and lg.dtype == dtypes.float32 and lg.ndim == 2 and int(lg.shape[0]) == 1:
      if TOPK_SAMPLE.value and vocab_size >= 4096:
        chunks_loc = max(32, (128 + ndev - 1) // ndev)
        k = K.logits_top_cands(v_loc, vocab_size, scale=scale, softcap=softcap, chunks=chunks_loc, per_chunk=4, ndev=ndev, dev_stride=dev_stride)
        cands = ops.run_uop(k, (UOp.alloc((2, chunks_loc * 4), dtypes.uint32, device=lg.device, axis=1),), lg)[0]
        return cands.to(dev0)
      if not TOPK_SAMPLE.value:
        seed, cnt = Tensor._next_counter(dev0, 1)
        chunks_loc = 64 if v_loc >= 4096 else 32
        ks = K.logits_head_shard(v_loc, vocab_size, ndev, scale=scale, softcap=softcap, chunks=chunks_loc, dev_stride=dev_stride)
        li, lv = ops.run_uop(ks, (UOp.alloc((1, 1), dtypes.int32, device=lg.device, axis=0),
                                  UOp.alloc((1, 1), dtypes.float32, device=lg.device, axis=0)),
                             lg.contiguous(), temperature.to(lg.device).float().reshape(1), seed.to(lg.device), cnt.to(lg.device))
        return ops.run_uop(K.logits_head_merge(ndev), (UOp.alloc((1, 1), dtypes.int32, device=dev0, spec=out_spec),),
                           lv.to(dev0).reshape(1, ndev).contiguous(), li.to(dev0).reshape(1, ndev).contiguous())[0]
    lg = lg.to(dev0)
  if TOPK_SAMPLE.value:
    if (isinstance(lg.device, str) and (t := ops.amd_target(lg.device)) is not None and t[0] in (9, 11, 12)
        and lg.dtype == dtypes.float32 and lg.ndim == 2 and int(lg.shape[0]) == 1 and vocab_size >= 4096):
      k = K.logits_top_cands(int(lg.shape[1]), vocab_size, scale=scale, softcap=softcap, chunks=128, per_chunk=4)
      return ops.run_uop(k, (UOp.alloc((2, 512), dtypes.uint32, device=lg.device, spec=out_spec),), lg)[0]
    return finalize_logits(lg, vocab_size, scale, softcap)[:, :vocab_size].contiguous()
  if (isinstance(lg.device, str) and (t := ops.amd_target(lg.device)) is not None and t[0] in (9, 11, 12)
      and lg.dtype == dtypes.float32 and lg.ndim == 2 and int(lg.shape[0]) == 1):
    seed, cnt = Tensor._next_counter(lg.device, 1)
    k = K.logits_head(int(lg.shape[1]), vocab_size, scale=scale, softcap=softcap, chunks=128 if vocab_size >= 4096 else 32)
    return ops.run_uop(k, (UOp.alloc((1, 1), dtypes.int32, device=lg.device, spec=out_spec),),
                       lg.contiguous(), temperature.to(lg.device).float().reshape(1), seed, cnt)[0]
  logits = finalize_logits(lg, vocab_size, scale, softcap) / temperature.float().maximum(1e-12)
  gumbel = logits - Tensor.rand_like(logits).maximum(1e-12).log().neg().log()
  return (ret if (ret := ops.argmax(gumbel, keepdim=True)) is not None else gumbel.argmax(-1, keepdim=True)).cast(dtypes.int32)

def sample_batch(lg:Tensor, temperature:Tensor, vocab_size:int, scale:float=1.0, softcap:float=0.0, dev_stride:int=0) -> Tensor:
  lg2 = lg.reshape(int(lg.shape[1]), int(lg.shape[2])) if lg.ndim == 3 else lg
  T_ver = int(lg2.shape[0])
  per_tok_t = (int(temperature.numel()) == T_ver and T_ver > 1)
  if T_ver == 1:
    o = sample(lg2, temperature.reshape(1), vocab_size, scale=scale, softcap=softcap, dev_stride=dev_stride)
    return o if o.dtype == dtypes.int32 else o.unsqueeze(0)
  dev0 = lg2.device[0] if isinstance(lg2.device, tuple) else lg2.device
  out_spec = BufferSpec(host=True, uncached=True, cpu_access=True) if isinstance(dev0, str) and dev0.startswith("AMD") else None
  t_shape = (T_ver,) if per_tok_t else (1,)
  if getenv("GFX900_BATCH_SAMPLE", 1):
    if isinstance(lg2.device, tuple) and lg2.uop.axis == 1:
      ndev, v_loc = len(lg2.device), int(lg2.uop.max_shard_shape[1])
      if (t := ops.amd_target(lg2.device)) is not None and t[0] in (9, 11, 12) and lg2.dtype == dtypes.float32:
        if TOPK_SAMPLE.value and vocab_size >= 4096:
          chunks_loc = max(32, (128 + ndev - 1) // ndev)
          k = K.logits_top_cands(v_loc, vocab_size, scale=scale, softcap=softcap, chunks=chunks_loc, per_chunk=4,
                                 ndev=ndev, dev_stride=dev_stride, T_pad=T_ver)
          cands = ops.run_uop(k, (UOp.alloc((T_ver, 2, chunks_loc * 4), dtypes.uint32, device=lg2.device, axis=2),), lg2)[0]
          return cands.to(dev0)
        if not TOPK_SAMPLE.value:
          seed, cnt = Tensor._next_counter(dev0, 1)
          chunks_loc = 64 if v_loc >= 4096 else 32
          ks = K.logits_head_shard(v_loc, vocab_size, ndev, scale=scale, softcap=softcap, chunks=chunks_loc,
                                   dev_stride=dev_stride, T_pad=T_ver, per_tok_temp=per_tok_t)
          li, lv = ops.run_uop(ks, (UOp.alloc((T_ver, 1), dtypes.int32, device=lg2.device, axis=0),
                                    UOp.alloc((T_ver, 1), dtypes.float32, device=lg2.device, axis=0)),
                               lg2, temperature.to(lg2.device).float().reshape(t_shape), seed.to(lg2.device), cnt.to(lg2.device))
          return ops.run_uop(K.logits_head_merge(ndev, T_pad=T_ver),
                             (UOp.alloc((1, T_ver), dtypes.int32, device=dev0, spec=out_spec),),
                             lv.to(dev0).reshape(ndev, T_ver), li.to(dev0).reshape(ndev, T_ver))[0]
    elif isinstance(lg2.device, str) and (t := ops.amd_target(lg2.device)) is not None and t[0] in (9, 11, 12) and lg2.dtype == dtypes.float32:
      if TOPK_SAMPLE.value and vocab_size >= 4096:
        k = K.logits_top_cands(int(lg2.shape[1]), vocab_size, scale=scale, softcap=softcap, chunks=128, per_chunk=4, T_pad=T_ver)
        return ops.run_uop(k, (UOp.alloc((T_ver, 2, 512), dtypes.uint32, device=lg2.device, spec=out_spec),), lg2)[0]
      if not TOPK_SAMPLE.value:
        seed, cnt = Tensor._next_counter(lg2.device, 1)
        k = K.logits_head(int(lg2.shape[1]), vocab_size, scale=scale, softcap=softcap, chunks=128 if vocab_size >= 4096 else 32,
                          T_pad=T_ver, per_tok_temp=per_tok_t)
        return ops.run_uop(k, (UOp.alloc((T_ver, 1), dtypes.int32, device=lg2.device, spec=out_spec),),
                           lg2, temperature.to(lg2.device).float().reshape(t_shape), seed, cnt)[0].reshape(1, T_ver)
  outs = [sample(lg2[ti:ti+1].contiguous(), temperature[ti:ti+1] if per_tok_t else temperature, vocab_size,
                 scale=scale, softcap=softcap, dev_stride=dev_stride) for ti in range(T_ver)]
  if outs[0].dtype == dtypes.int32:
    return Tensor.cat(*(o.contiguous() for o in outs), dim=1).contiguous()
  return Tensor.stack(*(o.contiguous() for o in outs), dim=0).contiguous()
