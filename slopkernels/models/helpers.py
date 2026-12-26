from __future__ import annotations
from typing import Callable
from tinygrad import Tensor, UOp, dtypes
from tinygrad.device import BufferSpec
from tinygrad.helpers import ContextVar, round_up

TOPK_SAMPLE = ContextVar("TOPK_SAMPLE", 0)
KV_Q8 = ContextVar("KV_Q8", 0)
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

def make_lin(weights:dict[str, Tensor], packed:dict[str, tuple[int, Tensor, int, int, int|None]]|None=None,
             loras:dict[str, tuple[Tensor, Tensor, Tensor]]|None=None) -> Callable[..., Tensor]:
  packed = packed_weights(weights) if packed is None else packed
  loras = loras or {}
  def _lin(key:str, x:Tensor, valid_tokens:int|UOp|None=None) -> Tensor:
    if (p := packed.get(key)) is not None:
      o = ops.linear_quant(p[1], x, p[0], in_features=p[2], out_features=p[3], shard_axis=p[4], valid_tokens=valid_tokens)
      out = o if o is not None else linear(x, weights[key])
    elif (o := ops.linear_dense(weights[key], x)) is not None: out = o
    else: out = linear(x, weights[key])
    if (lr := loras.get(key)) is not None: out = apply_lora(x, out, lr)
    return out
  return _lin

def sample(lg:Tensor, temperature:Tensor, vocab_size:int, scale:float=1.0, softcap:float=0.0) -> Tensor:
  out_spec = BufferSpec(host=True, uncached=True, cpu_access=True) if isinstance(lg.device, str) and lg.device.startswith("AMD") else None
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
