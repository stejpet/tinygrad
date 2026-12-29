from __future__ import annotations
from typing import Callable
from tinygrad import Tensor
from tinygrad.llm import ops
from tinygrad.llm.runner import LLMRunner
from slopkernels.models import inkling2, muse, qwen35, qwen35moe, qwen4

MODELS: dict[str, Callable[..., LLMRunner]] = {
  "inkling2_loop": inkling2.build, "muse-glimmer": muse.build, "qwen35": qwen35.build, "qwen35moe": qwen35moe.build,
  "qwen4exp": qwen4.build,
}

def check_supported(arch:str, device:str|tuple[str, ...]|None) -> None:
  if arch not in MODELS: raise NotImplementedError(f"slopkernels.models has no prefill/decode JIT builder for {arch!r}")
  tgt = ops.amd_target(device)
  if tgt is None or tgt[0] not in (9, 11, 12):
    raise RuntimeError(f"slopkernels.models ({arch}) requires AMD RDNA3/4 with SLOP enabled (got device={device!r}, target={tgt!r})")

def load_model(arch:str, kv:dict, weights:dict[str, Tensor], max_context:int|None=None, chunk_sizes:tuple[int, ...]|None=None,
               ple_entry:tuple[Tensor, tuple[int, ...], int]|None=None,
               loras:dict[str, tuple[Tensor, Tensor, Tensor]]|None=None, mtp:int=0, n_slots:int=1,
               prepare_only:bool=False, vision_kernels_only:bool=False) -> LLMRunner:
  if prepare_only:
    if arch == "qwen4exp": qwen4.prepare_weights(weights)
    return None  # type: ignore[return-value]
  if vision_kernels_only:
    if arch == "qwen4exp":
      from slopkernels.models import kernels as _K
      return (_K.gfx900_gemm_dense, _K.gfx900_vit_flash_attn)  # type: ignore[return-value]
    return None  # type: ignore[return-value]
  check_supported(arch, weights["token_embd.weight"].device)
  extra: dict = {}
  if ple_entry is not None: extra["ple_entry"] = ple_entry
  if loras:
    if arch != "qwen4exp": raise NotImplementedError(f"slopkernels.models ({arch}) does not support LoRA adapters yet")
    extra["loras"] = loras
  if mtp and arch == "qwen4exp": extra["mtp"] = mtp
  if n_slots > 1:
    if arch != "qwen4exp": raise NotImplementedError(f"slopkernels.models ({arch}) does not support n_slots > 1 yet")
    extra["n_slots"] = n_slots
  return MODELS[arch](kv, weights, max_context=max_context, chunk_sizes=chunk_sizes, **extra)
