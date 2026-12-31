from __future__ import annotations
import array, os, sys, argparse, ast, functools, json, pathlib, time, tomllib, re
from typing import Any, Callable, TYPE_CHECKING
from tinygrad import nn, Device, Tensor, dtypes
from tinygrad.device import Buffer, MultiBuffer
from tinygrad.engine.jit import jit_load, jit_save
from tinygrad.uop.ops import UOp, Ops
from tinygrad.helpers import DEBUG, Timing, GlobalCounters, Context, ContextVar, fetch, profile_marker, getenv, round_up, unwrap
from tinygrad.llm.gguf import gguf_copy, gguf_parse, GGUFPackedTable
from tinygrad.llm.kv_pool import KVCacheSliceSpec, PageManager
from tinygrad.llm.lora import parse_lora_specs
from tinygrad.llm.model import PLEConfig, Transformer, default_pipe_splits, load_gguf_weights, make_batch_ple_writes, make_ple_writes, prepare_model_weights, get_vision_kernels
from tinygrad.llm.runner import BatchMTPBundle, LLMRunner, MTPBundle, _clone_jit, _clone_mtp_bundle, _clone_slot_jits, _tensor_buffers, _copy_host_to_bufs
from tinygrad.llm.tokenizer import SimpleTokenizer
if TYPE_CHECKING:
  import jinja2

models = {
  "llama3.2:1b": "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q6_K.gguf",
  "llama3.2:1b-q4": "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
  "llama3.2:3b": "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q6_K.gguf",
  "llama3.2:3b-f16": "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-f16.gguf",
  "llama3.1:8b": "https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct-Q8_0.gguf",
  "qwen3:0.6b": "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf",
  "qwen3:1.7b": "https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf",
  "qwen3:8b": "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf",
  "qwen3:30b-a3b": "https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q4_K_M.gguf",
  "qwen3.5:0.8b": "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q8_0.gguf",
  "qwen3.5:4b": "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf",
  "qwen3.5:9b": "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/Qwen3.5-9B-Q4_K_M.gguf",
  "qwen3.6:27b": "https://huggingface.co/unsloth/Qwen3.6-27B-GGUF/resolve/main/Qwen3.6-27B-Q4_K_M.gguf",
  "qwen3.6:35b-a3b": "https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/main/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
  # pinned to the last revision with the plain IQ4_XS quant (the replacement uses mixed UD quantization)
  "qwen3.8:27b": "https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/b62a80264f8b0c1bb849ee1c9c487415ebeca194/Qwen3.8-27B-IQ4_XS.gguf",
  "olmoe": "https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct-GGUF/resolve/main/olmoe-1b-7b-0924-instruct-q4_k_m.gguf",
  "moonlight": "https://huggingface.co/gabriellarson/Moonlight-16B-A3B-Instruct-GGUF/resolve/main/Moonlight-16B-A3B-Instruct-Q4_K_M.gguf",
  "glm-4.7-flash": "https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF/resolve/main/GLM-4.7-Flash-Q4_K_M.gguf",
}

class FallbackTemplate:
  # minimal jinja2.Template-compatible chat template without jinja2, no tool calling support
  def __init__(self, tok:SimpleTokenizer): self.tok = tok
  def role(self, role:str) -> str:
    if role == 'developer': role = 'system'
    if self.tok.preset == 'olmo': return "<|" + role + "|>\n"  # OLMoE Instruct format
    if self.tok.preset == 'kimi-k2': return "<|im_" + role + "|>" + role + "<|im_middle|>"
    if self.tok.preset == 'qwen2': return "<|im_start|>" + role + "\n"
    if self.tok.preset == 'glm4': return "<|" + role + "|>"
    if self.tok.preset == 'tekken':
      if role == 'user': return "[INST]"
      if role == 'assistant': return ""
      raise ValueError(f"Unsupported role '{role}' for tokenizer preset '{self.tok.preset}'")
    return "<|start_header_id|>" + role + "<|end_header_id|>\n\n"
  def end_turn(self) -> str:
    if self.tok.preset == 'olmo': return "\n"
    if self.tok.preset == 'kimi-k2': return self.tok.decode([self.tok.eos_id])
    if self.tok.preset == 'qwen2': return self.tok.decode([self.tok.eos_id]) + "\n"
    if self.tok.preset == 'glm4': return ""
    if self.tok.preset == 'tekken': return "[/INST]"
    return self.tok.decode([self.tok.eos_id])
  def render(self, messages:list[dict], tools=None, add_generation_prompt:bool=True, preserve_thinking:bool=False,
             continue_final_message:bool=False, **kwargs) -> str:
    out = self.tok.decode([self.tok.bos_id] if self.tok.add_bos and self.tok.bos_id is not None else [])
    out += "<sop>" if self.tok.preset == 'glm4' else ""
    for i, msg in enumerate(messages):
      out += self.role(msg["role"])
      content = msg.get("content")
      if isinstance(content, str): out += content
      elif isinstance(content, list):
        for c in content:
          if c["type"] == "text": out += c["text"]
          elif c["type"] in ("image", "image_url"): out += "<|vision_start|><|image_pad|><|vision_end|>"
          else: raise RuntimeError(f"unhandled type: {c['type']}")
      elif content is not None: raise RuntimeError(f"unknown content type: {type(content)}")
      if not (continue_final_message and i == len(messages) - 1): out += self.end_turn()
    return out + self.role("assistant") if (add_generation_prompt and not continue_final_message) else out

def _weight_buffer_refs(weights:dict[str, Tensor]) -> dict[str, Tensor]:
  seen: set[UOp] = set()
  out: dict[str, Tensor] = {}
  for k in sorted(weights):
    idx = 0
    for u in weights[k].uop.toposort():
      if u.op is Ops.BUFFER and u not in seen:
        seen.add(u)
        out[k if idx == 0 else f"{k}#{idx}"] = Tensor(u)
        idx += 1
  return out

def export_llm_jit(model:LLMRunner, fn:str, refs:dict[str, Any], *, arch:str="", pipe_splits:tuple[int, ...]=(), has_loras:bool=False) -> None:
  """Exports captured LLMRunner JITs (single-device, pipeline, pipe_stage_jits, MTP, multi-slot) to `fn`."""
  sr0 = model.slot_runners[0]
  caches = [Tensor(u.storage_base) for u in model.caches]
  jits: dict[str, Any] = {str(cs): jit for cs, jit in sr0.jits.items() if jit.captured is not None}
  if model.spec_jit is not None and model.spec_jit.captured is not None: jits["spec"] = model.spec_jit
  pipe_s_meta: dict[str, list[int]] = {}
  for cs, mb_list in sr0._pipe_stage_jits.items():
    if mb_list and all(sj.captured is not None for sj in mb_list[0]):
      pipe_s_meta[str(cs)] = [len(mb_list), len(mb_list[0])]
      for st, sj in enumerate(mb_list[0]): jits[f"pipe_s:{cs}:{st}"] = sj
  pipe_j_meta: dict[str, int] = {}
  for cs, pj_list in sr0._pipe_jits.items():
    if pj_list and pj_list[0].captured is not None:
      pipe_j_meta[str(cs)] = len(pj_list)
      jits[f"pipe:{cs}"] = pj_list[0]
  mtp_meta: dict[str, Any]|None = None
  if sr0.mtp is not None:
    mtp = sr0.mtp
    for k, dj in mtp.draft_jits.items():
      if dj.captured is not None: jits[f"mtp:draft:{k}"] = dj
    if mtp.draft_chain_jit is not None and mtp.draft_chain_jit.captured is not None: jits["mtp:draft_chain"] = mtp.draft_chain_jit
    if mtp.draft2_jits is not None:
      for k, d2j in mtp.draft2_jits.items():
        if d2j.captured is not None: jits[f"mtp:draft2:{k}"] = d2j
    if mtp.draft3_jits is not None:
      for k, d3j in mtp.draft3_jits.items():
        if d3j.captured is not None: jits[f"mtp:draft3:{k}"] = d3j
    if mtp.draft_full_jits is not None:
      for k, dj in mtp.draft_full_jits.items():
        if dj.captured is not None: jits[f"mtp:draft_full:{k}"] = dj
    if mtp.draft_chain_full_jit is not None and mtp.draft_chain_full_jit.captured is not None:
      jits["mtp:draft_chain_full"] = mtp.draft_chain_full_jit
    if mtp.draft2_full_jits is not None:
      for k, d2j in mtp.draft2_full_jits.items():
        if d2j.captured is not None: jits[f"mtp:draft2_full:{k}"] = d2j
    if mtp.draft3_full_jits is not None:
      for k, d3j in mtp.draft3_full_jits.items():
        if d3j.captured is not None: jits[f"mtp:draft3_full:{k}"] = d3j
    for T_v, vj in mtp.verify_jits.items():
      if vj.captured is not None: jits[f"mtp:verify:{T_v}"] = vj
    for s, rj in mtp.rollback_jits.items():
      if rj.captured is not None: jits[f"mtp:rollback:{s}"] = rj
    for s, sj in mtp.sync_pending_jits.items():
      if sj.captured is not None: jits[f"mtp:sync:{s}"] = sj
    mtp_meta = {"max_draft": mtp.max_draft, "tok_dev": mtp.tok_dev,
                "draft_vocab": mtp.draft_vocab, "draft2_stochastic": mtp.draft2_stochastic,
                "deferred_rollback": mtp.deferred_rollback}
  embd_s0_meta: dict[str, int] = {}
  for cs, ej in sr0._embed_toks_jits.items():
    if ej.captured is not None: jits[f"embd_tok:{cs}"] = ej
  for cs, ej in sr0._embd_step_jits.items():
    if ej.captured is not None: jits[f"embd_step:{cs}"] = ej
  for cs, es0_list in sr0._embd_stage0_jits.items():
    if es0_list and es0_list[0].captured is not None:
      embd_s0_meta[str(cs)] = len(es0_list)
      jits[f"embd_s0:{cs}"] = es0_list[0]
  for sids, bj in model.batch_decode_jits.items():
    if bj.captured is not None: jits[f"batch:{'_'.join(map(str, sids))}"] = bj
  for b_sz, sbj in model.static_batch_jits.items():
    if sbj.captured is not None: jits[f"sbatch:{b_sz}"] = sbj
  batch_mtp_meta: dict[str, Any]|None = None
  if model.batch_mtp is not None:
    bmtp = model.batch_mtp
    for k, dj in bmtp.draft_jits.items():
      if dj.captured is not None: jits[f"bmtp:draft:{k}"] = dj
    if bmtp.draft_chain_jit is not None and bmtp.draft_chain_jit.captured is not None: jits["bmtp:draft_chain"] = bmtp.draft_chain_jit
    if bmtp.draft2_jits is not None:
      for k, d2j in bmtp.draft2_jits.items():
        if d2j.captured is not None: jits[f"bmtp:draft2:{k}"] = d2j
    if bmtp.draft_full_jits is not None:
      for k, dj in bmtp.draft_full_jits.items():
        if dj.captured is not None: jits[f"bmtp:draft_full:{k}"] = dj
    if bmtp.draft_chain_full_jit is not None and bmtp.draft_chain_full_jit.captured is not None:
      jits["bmtp:draft_chain_full"] = bmtp.draft_chain_full_jit
    if bmtp.draft2_full_jits is not None:
      for k, d2j in bmtp.draft2_full_jits.items():
        if d2j.captured is not None: jits[f"bmtp:draft2_full:{k}"] = d2j
    for T_v, vj in bmtp.verify_jits.items():
      if vj.captured is not None: jits[f"bmtp:verify:{T_v}"] = vj
    if bmtp.b3_draft_jits is not None:
      for k, dj in bmtp.b3_draft_jits.items():
        if dj.captured is not None: jits[f"bmtp:b3_draft:{k}"] = dj
    if bmtp.b3_draft_full_jits is not None:
      for k, dj in bmtp.b3_draft_full_jits.items():
        if dj.captured is not None: jits[f"bmtp:b3_draft_full:{k}"] = dj
    if bmtp.b3_verify_jit is not None and bmtp.b3_verify_jit.captured is not None:
      jits["bmtp:b3_verify"] = bmtp.b3_verify_jit
    batch_mtp_meta = {"max_draft": bmtp.max_draft, "h_stride": bmtp.h_stride, "mtp_slots": bmtp.mtp_slots, "tok_dev": bmtp.tok_dev,
                      "draft_vocab": bmtp.draft_vocab, "draft2_stochastic": bmtp.draft2_stochastic}

  n_slots = model.n_slots
  slot_cache_counts: list[int] = []
  slot_rec_indices: list[list[int]] = []
  slot_kv_specs_meta: list[list[list[Any]]] = []
  for sr in model.slot_runners:
    sc = [t.uop.storage_base for t in sr._cache_tensors] if sr._cache_tensors else [u.storage_base for u in sr.caches]
    slot_cache_counts.append(len(sc))
    cidx = {b: i for i, b in enumerate(sc)}
    slot_rec_indices.append([cidx[t.uop.storage_base] for t in (sr._recurrent_states or []) if t.uop.storage_base in cidx])
    slot_kv_specs_meta.append([[cidx[sp.tensor.uop.storage_base], list(int(x) for x in (sp.shape or sp.tensor.shape)),
                                sp.seq_axis, sp.elems_per_page, sp.token_divisor]
                               for sp in sr._kv_cache_specs if sp.tensor.uop.storage_base in cidx])
  slot_mtp_kv_specs_meta: list[list[list[Any]]] = []
  slot_n_mtp_rec: list[int] = []
  for sr in model.slot_runners:
    sc = [t.uop.storage_base for t in sr._cache_tensors] if sr._cache_tensors else [u.storage_base for u in sr.caches]
    cidx = {b: i for i, b in enumerate(sc)}
    slot_mtp_kv_specs_meta.append([[cidx[sp.tensor.uop.storage_base], list(int(x) for x in (sp.shape or sp.tensor.shape)),
                                    sp.seq_axis, sp.elems_per_page, sp.token_divisor]
                                   for sp in sr._mtp_kv_cache_specs if sp.tensor.uop.storage_base in cidx])
    slot_n_mtp_rec.append(sr._n_mtp_rec_states)
  mtp_slots = sum(1 for sr in model.slot_runners if sr.mtp is not None)
  if n_slots > mtp_slots and mtp_slots > 0:
    sr_nm = model.slot_runners[mtp_slots]
    for cs, jit in sr_nm.jits.items():
      if jit.captured is not None: jits[f"s1:{cs}"] = jit
    for cs, mb_list in sr_nm._pipe_stage_jits.items():
      if mb_list and all(sj.captured is not None for sj in mb_list[0]):
        for st, sj in enumerate(mb_list[0]): jits[f"s1_pipe_s:{cs}:{st}"] = sj
    for cs, pj_list in sr_nm._pipe_jits.items():
      if pj_list and pj_list[0].captured is not None: jits[f"s1_pipe:{cs}"] = pj_list[0]
  # Record exact storage-base sharing and Buffer.view aliasing so paged KV pools & stacked GDN/PLE reload zero-copy
  sb_first: dict[UOp, int] = {}
  buf_owner: dict[int, int] = {}
  for idx_c, t in enumerate(caches):
    sb = t.uop.storage_base
    if sb not in sb_first: sb_first[sb] = idx_c
    b0 = sb.buffer.bufs[0] if isinstance(sb.buffer, MultiBuffer) else sb.buffer
    if getattr(b0, "_base", None) is None and id(b0) not in buf_owner: buf_owner[id(b0)] = idx_c
  cache_aliases: dict[str, list[Any]] = {}
  for idx_c, t in enumerate(caches):
    sb = t.uop.storage_base
    if sb_first[sb] != idx_c:
      cache_aliases[str(idx_c)] = ["same", sb_first[sb], 0]
      continue
    b0 = sb.buffer.bufs[0] if isinstance(sb.buffer, MultiBuffer) else sb.buffer
    if (parent_b := getattr(b0, "_base", None)) is not None and id(parent_b) in buf_owner:
      cache_aliases[str(idx_c)] = ["view", buf_owner[id(parent_b)], int(b0.offset)]
  bt_prefill_indices = [sb_first[t.uop.storage_base] for t in getattr(model, "_bt_prefill_tensors", []) if t.uop.storage_base in sb_first]
  batch_ple_indices = [sb_first[t.uop.storage_base] for t in getattr(model, "_batch_ple_rows", []) if t.uop.storage_base in sb_first]
  mrope_frq_indices = [sb_first[t.uop.storage_base] for t in getattr(model, "_mrope_frq_tensors", []) if t.uop.storage_base in sb_first]
  mrope_meta = getattr(model, "_mrope_meta", None)
  caches_per_slot = slot_cache_counts[0]
  rec_indices = slot_rec_indices[0]
  metadata: dict[str, str] = {"llm": str((model.max_context, model.n_draft, [(t.shape, t.dtype.name, t.device) for t in caches]))}
  use_ext = bool(pipe_splits or pipe_s_meta or pipe_j_meta or mtp_meta is not None or n_slots > 1 or has_loras
                 or arch == "qwen4exp" or model.page_manager is not None or model.static_batch_jits)
  if use_ext:
    pm = model.page_manager
    metadata["llm_ext"] = json.dumps({
      "arch": arch, "pipe_splits": list(pipe_splits), "pipe_stages": sr0._pipe_stages, "pipe_out_dev": sr0._pipe_out_dev,
      "n_slots": n_slots, "caches_per_slot": caches_per_slot, "slot_cache_counts": slot_cache_counts,
      "rec_indices": rec_indices, "slot_rec_indices": slot_rec_indices, "slot_kv_specs": slot_kv_specs_meta, "slot_mtp_kv_specs": slot_mtp_kv_specs_meta, "slot_n_mtp_rec": slot_n_mtp_rec,
      "pipe_s": pipe_s_meta, "pipe_j": pipe_j_meta, "mtp": mtp_meta, "mtp_slots": mtp_slots, "batch_mtp": batch_mtp_meta, "has_loras": has_loras,
      "use_weight_refs": bool(pipe_splits or has_loras or arch == "qwen4exp"),
      "paged_kv": pm is not None, "kv_pool_pages": pm.num_pages if pm is not None else 0,
      "page_size": pm.page_size if pm is not None else 64, "max_pages": model.max_pages,
      "max_batch_decode": model.max_batch_decode, "prefill_chunk": model.prefill_chunk,
      "cache_aliases": cache_aliases, "bt_prefill_indices": bt_prefill_indices, "batch_ple_indices": batch_ple_indices,
      "embd_s0": embd_s0_meta, "mrope_frq_indices": mrope_frq_indices, "mrope_meta": mrope_meta,
    })
  save_refs = {**refs, "caches": caches}
  if use_ext and (pipe_splits or has_loras or arch == "qwen4exp") and isinstance(getattr(model, "weights", None), dict) and model.weights:
    save_refs["w"] = _weight_buffer_refs(model.weights)
  return jit_save(jits, fn, metadata, refs=save_refs)

def load_llm_jit(fn:pathlib.Path|str, kv:dict, entries:dict[str, tuple[Tensor, tuple[int, ...], int]], refs:dict[str, Any], *,
                 shard:int=1, loras:list[tuple[pathlib.Path|str|Tensor, float]]|None=None,
                 meta:dict[str, str]|None=None) -> tuple[LLMRunner, int]:
  """Loads an exported LLMRunner JIT (supporting both legacy upstream and extended pipeline/MTP/parallel formats)."""
  t_j0 = time.perf_counter()
  if meta is None: meta = nn.state.safe_load_metadata(str(fn))[2]["__metadata__"]
  max_context, n_draft, shapes = ast.literal_eval(meta["llm"])
  ext = json.loads(meta["llm_ext"]) if "llm_ext" in meta else None
  cache_aliases = (ext.get("cache_aliases") or {}) if ext is not None else {}
  caches: list[Tensor|None] = [None] * len(shapes)
  real_caches: list[Tensor] = []
  for idx_c, (shape, dtype, device) in enumerate(shapes):
    if str(idx_c) not in cache_aliases:
      t_c = Tensor.zeros(shape, dtype=dtype, device=device)
      caches[idx_c] = t_c
      real_caches.append(t_c)
  if real_caches: Tensor.realize(*real_caches)
  for idx_s, (kind, parent_i, off_b) in cache_aliases.items():
    idx_c = int(idx_s)
    shape, dt_name, _ = shapes[idx_c]
    parent_t = unwrap(caches[int(parent_i)])
    if kind == "same":
      caches[idx_c] = parent_t
    else:
      dt = getattr(dtypes, dt_name)
      nb = int(functools.reduce(lambda a, b: a * b, shape, 1)) * dt.itemsize
      pbuf = parent_t.uop.storage_base.buffer
      if isinstance(pbuf, MultiBuffer):
        v_mb = MultiBuffer.__new__(MultiBuffer)
        v_mb.bufs = [b.view(nb, int(off_b)) for b in pbuf.bufs]
        caches[idx_c] = Tensor(UOp.from_buffer(v_mb, dt).reshape(shape))
      else:
        caches[idx_c] = Tensor(UOp.from_buffer(pbuf.view(nb, int(off_b)), dt).reshape(shape))
  caches_final: list[Tensor] = [unwrap(c_t) for c_t in caches]
  caches = caches_final
  t_caches = time.perf_counter()
  load_refs = {**refs, "caches": caches}
  weight_dict: dict[str, Tensor] = {}
  if ext is not None and ext.get("use_weight_refs"):
    pipe_splits = tuple(ext.get("pipe_splits") or ())
    state_dict, lora_map, _, _ = load_gguf_weights(kv, entries, shard=shard, pipeline=pipe_splits if len(pipe_splits) > 1 else 1,
                                                   loras=loras or None, keep_mtp=ext.get("mtp") is not None)
    if ext.get("arch") == "qwen4exp":
      prepare_model_weights("qwen4exp", kv, state_dict)
    weight_dict = dict(state_dict)
    for k, (a, bt, sc) in lora_map.items():
      weight_dict[f"__lora__.{k}.a"], weight_dict[f"__lora__.{k}.bt"], weight_dict[f"__lora__.{k}.s"] = a, bt, sc
    load_refs["w"] = _weight_buffer_refs(weight_dict)
  t_weights = time.perf_counter()
  jits = jit_load(str(fn), refs=load_refs)
  t_ir = time.perf_counter()
  ple_entry = entries.get('per_layer_token_embd.weight')
  vocab_size = len(kv['tokenizer.ggml.tokens'])

  if ext is None:
    ple_writes: list[Callable] = []
    if ple_entry is not None:
      ple = PLEConfig.from_kv(kv, ple_entry[1][1])
      for i, rows in zip(ple.layers, caches[-len(ple.layers):]):
        (table := GGUFPackedTable(ple_entry)).rows = rows
        ple_writes.append(functools.partial(unwrap(ple.layer(i)).write_rows, table, max_context))
    spec_jit = jits.pop("spec", None)
    return LLMRunner({int(cs): jit for cs, jit in jits.items()}, {**refs, "jit": Tensor(pathlib.Path(fn))}, max_context, recurrent=True,
                     caches=caches, ple_writes=ple_writes, spec_jit=spec_jit, n_draft=n_draft, vocab_size=vocab_size), max_context

  spec_jit = jits.pop("spec", None)
  pipe_stage_jits: dict[int, list[list[Any]]] = {}
  for cs_s, (n_mb, n_st) in (ext.get("pipe_s") or {}).items():
    cs = int(cs_s)
    mb0 = [jits.pop(f"pipe_s:{cs}:{st}") for st in range(n_st)]
    pipe_stage_jits[cs] = [mb0, *([_clone_jit(sj) for sj in mb0] for _ in range(n_mb - 1))]
  pipe_jits: dict[int, list[Any]] = {}
  for cs_s, n_mb in (ext.get("pipe_j") or {}).items():
    cs = int(cs_s)
    pj0 = jits.pop(f"pipe:{cs}")
    pipe_jits[cs] = [pj0, *(_clone_jit(pj0) for _ in range(n_mb - 1))]
  batch_decode_jits: dict[tuple[int, ...], Any] = {}
  for k in [k for k in jits if k.startswith("batch:")]:
    sids = tuple(int(x) for x in k[len("batch:"):].split("_"))
    batch_decode_jits[sids] = jits.pop(k)
  static_batch_jits: dict[int, Any] = {}
  for k in [k for k in jits if k.startswith("sbatch:")]:
    static_batch_jits[int(k[len("sbatch:"):])] = jits.pop(k)
  mtp_bundle: MTPBundle|None = None
  if (mtp_meta := ext.get("mtp")) is not None:
    draft_jits = {int(k.split(":")[-1]): jits.pop(k) for k in [k for k in jits if k.startswith("mtp:draft:")]}
    draft_chain_jit = jits.pop("mtp:draft_chain", None)
    draft2_jits = {int(k.split(":")[-1]): jits.pop(k) for k in [k for k in jits if k.startswith("mtp:draft2:")]}
    draft3_jits = {int(k.split(":")[-1]): jits.pop(k) for k in [k for k in jits if k.startswith("mtp:draft3:")]}
    draft_full_jits = {int(k.split(":")[-1]): jits.pop(k) for k in [k for k in jits if k.startswith("mtp:draft_full:")]}
    draft_chain_full_jit = jits.pop("mtp:draft_chain_full", None)
    draft2_full_jits = {int(k.split(":")[-1]): jits.pop(k) for k in [k for k in jits if k.startswith("mtp:draft2_full:")]}
    draft3_full_jits = {int(k.split(":")[-1]): jits.pop(k) for k in [k for k in jits if k.startswith("mtp:draft3_full:")]}
    verify_jits = {int(k.split(":")[-1]): jits.pop(k) for k in [k for k in jits if k.startswith("mtp:verify:")]}
    rollback_jits = {int(k.split(":")[-1]): jits.pop(k) for k in [k for k in jits if k.startswith("mtp:rollback:")]}
    sync_jits = {int(k.split(":")[-1]): jits.pop(k) for k in [k for k in jits if k.startswith("mtp:sync:")]}
    mtp_bundle = MTPBundle(mtp_meta["max_draft"], draft_jits, draft_chain_jit, verify_jits, rollback_jits, sync_jits,
                           mtp_meta["tok_dev"], draft2_jits=draft2_jits or None,
                           draft3_jits=draft3_jits or None,
                           draft_vocab=int(mtp_meta.get("draft_vocab", 0)),
                           draft_full_jits=draft_full_jits or None,
                           draft_chain_full_jit=draft_chain_full_jit,
                           draft2_full_jits=draft2_full_jits or None,
                           draft3_full_jits=draft3_full_jits or None,
                           draft2_stochastic=bool(mtp_meta.get("draft2_stochastic", False)),
                           deferred_rollback=bool(mtp_meta.get("deferred_rollback", False)))
  batch_mtp_bundle: BatchMTPBundle|None = None
  if (bmtp_meta := ext.get("batch_mtp")) is not None:
    bd_jits = {int(k.split(":")[-1]): jits.pop(k) for k in [k for k in jits if k.startswith("bmtp:draft:")]}
    bdc_jit = jits.pop("bmtp:draft_chain", None)
    bd2_jits = {int(k.split(":")[-1]): jits.pop(k) for k in [k for k in jits if k.startswith("bmtp:draft2:")]}
    bd_full_jits = {int(k.split(":")[-1]): jits.pop(k) for k in [k for k in jits if k.startswith("bmtp:draft_full:")]}
    bdc_full_jit = jits.pop("bmtp:draft_chain_full", None)
    bd2_full_jits = {int(k.split(":")[-1]): jits.pop(k) for k in [k for k in jits if k.startswith("bmtp:draft2_full:")]}
    bv_jits = {int(k.split(":")[-1]): jits.pop(k) for k in [k for k in jits if k.startswith("bmtp:verify:")]}
    b3d_jits = {int(k.split(":")[-1]): jits.pop(k) for k in [k for k in jits if k.startswith("bmtp:b3_draft:")]}
    b3df_jits = {int(k.split(":")[-1]): jits.pop(k) for k in [k for k in jits if k.startswith("bmtp:b3_draft_full:")]}
    b3v_jit = jits.pop("bmtp:b3_verify", None)
    batch_mtp_bundle = BatchMTPBundle(bmtp_meta["max_draft"], bmtp_meta["mtp_slots"], bd_jits, bdc_jit, bv_jits,
                                      bmtp_meta["tok_dev"], draft2_jits=bd2_jits or None,
                                      draft_vocab=int(bmtp_meta.get("draft_vocab", 0)),
                                      draft_full_jits=bd_full_jits or None,
                                      draft_chain_full_jit=bdc_full_jit,
                                      draft2_full_jits=bd2_full_jits or None,
                                      draft2_stochastic=bool(bmtp_meta.get("draft2_stochastic", False)),
                                      h_stride=int(bmtp_meta.get("h_stride", bmtp_meta["max_draft"] + 1)),
                                      b3_draft_jits=b3d_jits or None, b3_draft_full_jits=b3df_jits or None,
                                      b3_verify_jit=b3v_jit)

  s1_jits = {int(k[3:]): jits.pop(k) for k in [k for k in jits if k.startswith("s1:")]}
  s1_pipe_stage_jits: dict[int, list[list[Any]]] = {}
  for cs_s, (n_mb, n_st) in (ext.get("pipe_s") or {}).items():
    cs = int(cs_s)
    if f"s1_pipe_s:{cs}:0" in jits:
      mb0 = [jits.pop(f"s1_pipe_s:{cs}:{st}") for st in range(n_st)]
      s1_pipe_stage_jits[cs] = [mb0, *([_clone_jit(sj) for sj in mb0] for _ in range(n_mb - 1))]
  s1_pipe_jits: dict[int, list[Any]] = {}
  for cs_s, n_mb in (ext.get("pipe_j") or {}).items():
    cs = int(cs_s)
    if f"s1_pipe:{cs}" in jits:
      pj0 = jits.pop(f"s1_pipe:{cs}")
      s1_pipe_jits[cs] = [pj0, *(_clone_jit(pj0) for _ in range(n_mb - 1))]
  embed_toks_jits = {int(k.split(":")[-1]): jits.pop(k) for k in [k for k in jits if k.startswith("embd_tok:")]}
  embd_step_jits = {int(k.split(":")[-1]): jits.pop(k) for k in [k for k in jits if k.startswith("embd_step:")]}
  embd_stage0_jits: dict[int, list[Any]] = {}
  for cs_s, n_mb in (ext.get("embd_s0") or {}).items():
    cs = int(cs_s)
    if f"embd_s0:{cs}" in jits:
      es0 = jits.pop(f"embd_s0:{cs}")
      embd_stage0_jits[cs] = [es0, *(_clone_jit(es0) for _ in range(int(n_mb) - 1))]
  base_jits = {int(cs): jit for cs, jit in jits.items()}
  n_slots = int(ext.get("n_slots", 1))
  mtp_slots = int(ext.get("mtp_slots", 1 if mtp_bundle is not None else 0))
  caches_per_slot = int(ext.get("caches_per_slot", len(caches)))
  slot_cache_counts = [int(x) for x in ext.get("slot_cache_counts", [caches_per_slot] * n_slots)]
  rec_indices = [int(i) for i in (ext.get("rec_indices") or [])]
  slot_rec_indices = [[int(i) for i in lst] for lst in ext.get("slot_rec_indices", [rec_indices] * n_slots)]
  slot_kv_specs_raw = ext.get("slot_kv_specs") or [[] for _ in range(n_slots)]
  slot_mtp_kv_specs_raw = ext.get("slot_mtp_kv_specs") or [[] for _ in range(n_slots)]
  slot_n_mtp_rec_raw = ext.get("slot_n_mtp_rec") or [0] * n_slots
  arch = ext.get("arch", "")

  def _build_ple(slot_caches:list[Tensor]) -> list[Callable]:
    return make_ple_writes(kv, ple_entry, slot_caches, max_context)

  runner_weights = weight_dict if weight_dict else {**refs, "jit": Tensor(pathlib.Path(fn))}
  pipe_stages, pipe_out_dev = int(ext.get("pipe_stages", 1)), ext.get("pipe_out_dev")
  paged_kv = bool(ext.get("paged_kv", False))
  max_pages = int(ext.get("max_pages", 0))
  page_manager = (PageManager(int(ext.get("kv_pool_pages", max_pages)), page_size=int(ext.get("page_size", 64)),
                              max_pages_per_seq=max(max_pages, 1)) if paged_kv else None)
  bt_prefill_ts = [caches[int(i)] for i in (ext.get("bt_prefill_indices") or [])]
  _last_bt_loaded: list[tuple[int, tuple[int, ...]]|None] = [None]
  def _sync_slot_bt_loaded(slot:int, pages:list[int]) -> None:
    if not bt_prefill_ts or max_pages <= 0: return
    key = (slot, tuple(pages[:max_pages]))
    if _last_bt_loaded[0] == key: return
    _last_bt_loaded[0] = key
    arr = array.array("i", [0]) * max_pages
    for idx_p, pg in enumerate(pages[:max_pages]): arr[idx_p] = pg
    raw = memoryview(arr).cast("B")
    _copy_host_to_bufs([(b, raw) for bt_t in bt_prefill_ts for b in _tensor_buffers(bt_t)])
  _sync_slot_bt_loaded.invalidate = lambda: _last_bt_loaded.__setitem__(0, None)  # type: ignore[attr-defined]
  sync_fn = _sync_slot_bt_loaded if paged_kv else None
  batch_ple_writes = (make_batch_ple_writes(kv, ple_entry, [caches[int(ci)] for ci in b_ple_idxs])
                      if (b_ple_idxs := ext.get("batch_ple_indices")) else [])
  mrope_frq_ts = [caches[int(i)] for i in (ext.get("mrope_frq_indices") or [])]
  mrope_meta = ext.get("mrope_meta")
  set_mrope_fn = None
  if mrope_frq_ts and mrope_meta:
    from tinygrad.llm.runner import make_mrope_setter
    _mr_flen, _mr_rdim, _mr_theta, _mr_secs = int(mrope_meta[0]), int(mrope_meta[1]), float(mrope_meta[2]), tuple(int(x) for x in mrope_meta[3])
    set_mrope_fn = make_mrope_setter(mrope_frq_ts, _mr_flen, _mr_rdim, _mr_theta, _mr_secs, initialized=False)
    set_mrope_fn(None, 0)
  vision_kernels = get_vision_kernels(arch)
  prefill_chunk = ext.get("prefill_chunk")
  max_batch_decode = int(ext.get("max_batch_decode", min(n_slots, 4)))
  if n_slots <= 1:
    rec_states = [caches[i] for i in rec_indices] if rec_indices else None
    kv_specs0 = [KVCacheSliceSpec(caches[int(ci)], int(ax), int(epp), int(td), shape=tuple(int(x) for x in sh)) for ci, sh, ax, epp, td in (slot_kv_specs_raw[0] if slot_kv_specs_raw else ())]
    mtp_kv_specs0 = [KVCacheSliceSpec(caches[int(ci)], int(ax), int(epp), int(td), shape=tuple(int(x) for x in sh)) for ci, sh, ax, epp, td in (slot_mtp_kv_specs_raw[0] if slot_mtp_kv_specs_raw else ())]
    n_mtp_rec0 = int(slot_n_mtp_rec_raw[0]) if slot_n_mtp_rec_raw else 0
    loaded_r = LLMRunner(base_jits, runner_weights, max_context, recurrent=True, caches=caches, ple_writes=_build_ple(caches),
                         spec_jit=spec_jit, n_draft=n_draft, vocab_size=vocab_size, recurrent_states=rec_states,
                         pipe_stages=pipe_stages, pipe_out_dev=pipe_out_dev, mtp=mtp_bundle,
                         pipe_stage_jits=pipe_stage_jits, pipe_jits=pipe_jits,
                         page_manager=page_manager, max_pages=max_pages, sync_slot_bt_fn=sync_fn, prefill_chunk=prefill_chunk,
                         kv_cache_specs=kv_specs0, mtp_kv_cache_specs=mtp_kv_specs0, n_mtp_rec_states=n_mtp_rec0,
                         set_mrope_fn=set_mrope_fn, vision_kernels=vision_kernels,
                         embed_toks_jits=embed_toks_jits, embd_stage0_jits=embd_stage0_jits, embd_step_jits=embd_step_jits)
    loaded_r.prelink_jits()
    return loaded_r, max_context

  slot_runners: list[LLMRunner] = []
  c_off = 0
  for s in range(n_slots):
    cnt = slot_cache_counts[s]
    sc = caches[c_off:c_off + cnt]
    c_off += cnt
    s_rec_idx = slot_rec_indices[s]
    s_rec = [sc[i] for i in s_rec_idx] if s_rec_idx else None
    s_kv_raw = slot_kv_specs_raw[s] if s < len(slot_kv_specs_raw) else ()
    s_kv_specs = [KVCacheSliceSpec(sc[int(ci)], int(ax), int(epp), int(td), shape=tuple(int(x) for x in sh)) for ci, sh, ax, epp, td in s_kv_raw]
    s_mkv_raw = slot_mtp_kv_specs_raw[s] if s < len(slot_mtp_kv_specs_raw) else ()
    s_mtp_kv_specs = [KVCacheSliceSpec(sc[int(ci)], int(ax), int(epp), int(td), shape=tuple(int(x) for x in sh)) for ci, sh, ax, epp, td in s_mkv_raw]
    s_n_mtp_rec = int(slot_n_mtp_rec_raw[s]) if s < len(slot_n_mtp_rec_raw) else 0
    s_ple = _build_ple(sc)
    if s == 0:
      slot_runners.append(LLMRunner(base_jits, {}, max_context, recurrent=True, caches=sc, ple_writes=s_ple,
                                    vocab_size=vocab_size, recurrent_states=s_rec, pipe_stages=pipe_stages,
                                    pipe_out_dev=pipe_out_dev, mtp=mtp_bundle, pipe_stage_jits=pipe_stage_jits, pipe_jits=pipe_jits,
                                    page_manager=page_manager, max_pages=max_pages, sync_slot_bt_fn=sync_fn, slot_idx=s,
                                    prefill_chunk=prefill_chunk, kv_cache_specs=s_kv_specs,
                                    mtp_kv_cache_specs=s_mtp_kv_specs, n_mtp_rec_states=s_n_mtp_rec,
                                    set_mrope_fn=set_mrope_fn, vision_kernels=vision_kernels,
                                    embed_toks_jits=embed_toks_jits, embd_stage0_jits=embd_stage0_jits, embd_step_jits=embd_step_jits))
    elif s == mtp_slots and s1_jits:
      slot_runners.append(LLMRunner(s1_jits, {}, max_context, recurrent=True, caches=sc, ple_writes=s_ple,
                                    vocab_size=vocab_size, recurrent_states=s_rec, pipe_stages=pipe_stages,
                                    pipe_out_dev=pipe_out_dev, pipe_stage_jits=s1_pipe_stage_jits, pipe_jits=s1_pipe_jits,
                                    page_manager=page_manager, max_pages=max_pages, sync_slot_bt_fn=sync_fn, slot_idx=s,
                                    prefill_chunk=prefill_chunk, kv_cache_specs=s_kv_specs,
                                    mtp_kv_cache_specs=s_mtp_kv_specs, n_mtp_rec_states=s_n_mtp_rec))
    else:
      src = slot_runners[mtp_slots] if (s > mtp_slots and s1_jits and mtp_slots < len(slot_runners)) else slot_runners[0]
      buf_map = {a.uop.storage_base: b.uop.storage_base for a, b in zip(src._cache_tensors, sc)}
      s_jits = {cs: _clone_jit(j, buf_map=buf_map) for cs, j in src.jits.items()}
      s_ps = {cs: [[_clone_jit(sj, buf_map=buf_map) for sj in mb0] for _ in range(len(mb_list))]
              for cs, mb_list in src._pipe_stage_jits.items() for mb0 in (mb_list[0],)}
      s_pj = {cs: [_clone_jit(pj_list[0], buf_map=buf_map) for _ in range(len(pj_list))]
              for cs, pj_list in src._pipe_jits.items()}
      s_mtp = _clone_mtp_bundle(mtp_bundle, buf_map) if (s < mtp_slots and mtp_bundle is not None) else None
      slot_runners.append(LLMRunner(s_jits, {}, max_context, recurrent=True, caches=sc, ple_writes=s_ple,
                                    vocab_size=vocab_size, recurrent_states=s_rec, pipe_stages=pipe_stages,
                                    pipe_out_dev=pipe_out_dev, mtp=s_mtp, pipe_stage_jits=s_ps, pipe_jits=s_pj,
                                    page_manager=page_manager, max_pages=max_pages, sync_slot_bt_fn=sync_fn, slot_idx=s,
                                    prefill_chunk=prefill_chunk, kv_cache_specs=s_kv_specs,
                                    mtp_kv_cache_specs=s_mtp_kv_specs, n_mtp_rec_states=s_n_mtp_rec))
  root_extra = caches[c_off:]
  loaded_r = LLMRunner(slot_runners[0].jits, runner_weights, max_context, recurrent=True, caches=root_extra,
                       ple_writes=slot_runners[0].ple_writes, vocab_size=vocab_size,
                       recurrent_states=slot_runners[0]._recurrent_states, pipe_stages=pipe_stages, pipe_out_dev=pipe_out_dev,
                       mtp=mtp_bundle, batch_mtp=batch_mtp_bundle, slot_runners=slot_runners, batch_decode_jits=batch_decode_jits,
                       static_batch_jits=static_batch_jits, max_batch_decode=max_batch_decode, share_slot_jits=True,
                       page_manager=page_manager, max_pages=max_pages, sync_slot_bt_fn=sync_fn,
                       batch_ple_writes=batch_ple_writes, prefill_chunk=prefill_chunk,
                       kv_cache_specs=slot_runners[0]._kv_cache_specs, set_mrope_fn=set_mrope_fn, vision_kernels=vision_kernels)
  t_link0 = time.perf_counter()
  n_linked = loaded_r.prelink_jits()
  t_link1 = time.perf_counter()
  if DEBUG >= 1:
    print(f"jit load: {t_link1-t_j0:.2f}s (caches {t_caches-t_j0:.2f}s, weights {t_weights-t_caches:.2f}s, "
          f"ir {t_ir-t_weights:.2f}s, prelink {t_link1-t_link0:.2f}s [{n_linked} jits])")
  return loaded_r, max_context

from tinygrad.llm.serve import LLMServer

def load_config_file(path:str|pathlib.Path) -> dict[str, Any]:
  """Loads a TOML or JSON CLI configuration file using only stdlib parsers."""
  p = pathlib.Path(path)
  raw = p.read_bytes()
  data = json.loads(raw.decode("utf-8")) if p.suffix.lower() == ".json" else tomllib.loads(raw.decode("utf-8"))
  if not isinstance(data, dict): raise ValueError(f"config file {p} must contain a top-level table/object")
  return data

def apply_config_env(cfg:dict[str, Any], argv:list[str]|None=None, *, reexec:bool=True) -> bool:
  """Applies optional `[env]` entries via `os.environ.setdefault` (shell env always wins) and re-execs once if any new env vars were added."""
  env = cfg.get("env")
  if env is None: return False
  if not isinstance(env, dict): raise ValueError("config [env] section must be a table/object")
  changed = False
  for k, v in env.items():
    if not isinstance(k, str): raise ValueError(f"config [env] key must be str, got {type(k).__name__}")
    val = ("1" if v else "0") if isinstance(v, bool) else str(v)
    if k not in os.environ:
      os.environ[k] = val
      changed = True
  if changed and reexec and os.environ.get("_TINYGRAD_LLM_CONFIG_REEXEC") != "1":
    os.environ["_TINYGRAD_LLM_CONFIG_REEXEC"] = "1"
    av = list(sys.argv if argv is None else argv)
    cmd = ([sys.executable, "-m", "tinygrad.llm", *av[1:]]
           if av and av[0].endswith(("__main__.py", "cli.py")) else [sys.executable, *av])
    os.execv(sys.executable, cmd)
  return changed

def _parse_pipeline_val(v:Any) -> int|tuple[int, ...]:
  if isinstance(v, (list, tuple)): return tuple(int(x) for x in v)
  if isinstance(v, str): return tuple(int(x) for x in v.split(",")) if "," in v else int(v)
  if isinstance(v, int) and not isinstance(v, bool): return int(v)
  raise ValueError(f"invalid pipeline config value: {v!r}")

def _parse_benchmark_val(v:Any) -> tuple[int, ...]|None:
  if isinstance(v, bool): return (0, 20) if v else None
  if isinstance(v, (list, tuple)):
    if len(v) != 2: raise ValueError(f"benchmark list must have 2 elements [prefill, decode], got {v!r}")
    return (int(v[0]), int(v[1]))
  if isinstance(v, int): return (0, int(v))
  if isinstance(v, str): return tuple(int(x) for x in (v if "," in v else f"0,{v}").split(",", 1))
  raise ValueError(f"invalid benchmark config value: {v!r}")

def _coerce_config_defaults(cfg:dict[str, Any], valid_dests:set[str]) -> tuple[dict[str, Any], list[str]|None]:
  defaults: dict[str, Any] = {}
  cfg_lora: list[str]|None = None
  for raw_k, v in cfg.items():
    if raw_k in ("env", "config"): continue
    k = raw_k.replace("-", "_")
    if k == "repeat_penalty": k = "repetition_penalty"
    if k not in valid_dests: raise ValueError(f"unknown config option: {raw_k!r}")
    if k == "lora":
      if isinstance(v, str): cfg_lora = [v]
      elif isinstance(v, list): cfg_lora = [str(x) for x in v]
      else: raise ValueError(f"lora config value must be string or list of strings, got {type(v).__name__}")
    elif k == "pipeline": defaults[k] = _parse_pipeline_val(v)
    elif k == "serve":
      if isinstance(v, bool): defaults[k] = 8000 if v else None
      else: defaults[k] = int(v)
    elif k == "benchmark": defaults[k] = _parse_benchmark_val(v)
    elif k == "jit": defaults[k] = pathlib.Path(v) if v is not None else None
    elif k == "chat_template_kwargs": defaults[k] = json.dumps(v) if isinstance(v, dict) else str(v)
    elif k in ("warmup", "no_chat_template"): defaults[k] = bool(v)
    elif k == "loop_guard":
      if isinstance(v, bool): defaults[k] = "active" if v else "off"
      elif isinstance(v, str) and v.strip().lower() in ("off", "false", "0", "none", "shadow", "active", "true", "1", "auto"):
        lv = v.strip().lower()
        defaults[k] = "shadow" if lv == "shadow" else ("off" if lv in ("off", "false", "0", "none") else "active")
      else: raise ValueError(f"invalid loop_guard config value: {v!r}")
    elif k in ("max_context", "shard", "draft_tokens", "mtp", "top_k", "predict", "parallel", "cache_ram", "cache_disk_mb",
               "image_min_tokens", "image_max_tokens"):
      defaults[k] = int(v) if v is not None else None
    elif k == "presence_penalty" and isinstance(v, str) and v.strip().lower() in ("auto", "shadow"):
      defaults["presence_penalty"] = 0.0
      defaults["loop_guard"] = "shadow" if v.strip().lower() == "shadow" else "active"
    elif k in ("temp", "top_p", "min_p", "presence_penalty", "repetition_penalty", "cache_disk_ttl_days"): defaults[k] = float(v)
    elif k == "kv_quant":
      if v is not None and v not in ("f16", "q8_0"): raise ValueError(f"invalid kv_quant config value: {v!r}")
      defaults[k] = v
    else: defaults[k] = str(v) if v is not None else None
  return defaults, cfg_lora

def build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser()
  parser.add_argument("--config", "-c", default=None, metavar="FILE", help="Load CLI options and optional [env] from a TOML or JSON config file")
  parser.add_argument("--model", "-m", default=list(models.keys())[0],
                      help=f"Model choice ({', '.join(models.keys())}) or local GGUF file/HF checkpoint directory")
  parser.add_argument("--max_context", type=int, default=4096, help="Max Context Length")
  parser.add_argument("--serve", nargs='?', type=int, const=8000, metavar="PORT", help="Run OpenAI compatible API (optional port, default 8000)")
  parser.add_argument("--warmup", action="store_true", help="warmup the JIT")
  parser.add_argument("--benchmark", nargs='?', type=_parse_benchmark_val, const=(0, 20),
                      metavar="[PREFILL,]DECODE", help="Benchmark tok/s (PREFILL prompt tokens then DECODE new tokens, default 0,20)")
  parser.add_argument("--no_chat_template", action="store_true", help="Don't use the model's chat template, always use the fallback template")
  parser.add_argument("--export", metavar="FILE", help="Save the compiled model to FILE and exit, it links to the weights in --model")
  parser.add_argument("--jit", type=pathlib.Path, metavar="FILE", help="Load a model saved with --export, with the same --model")
  parser.add_argument("--shard", type=int, default=1, help="Tensor parallel device count")
  parser.add_argument("--pipeline", type=_parse_pipeline_val, default=1,
                      help="Pipeline/layer parallel device count (e.g. 3) or comma-separated layer counts (e.g. 12,14,14)")
  parser.add_argument("--draft", help="Draft model GGUF for speculative decoding")
  parser.add_argument("--draft_tokens", type=int, default=3, help="Tokens drafted per speculative step")
  parser.add_argument("--mtp", type=int, default=None, help="Native MTP speculative decoding depth (0=off, 1=MTP1, 2=adaptive MTP2; defaults to MTP env var)")
  parser.add_argument("--host", default="0.0.0.0", help="Host address to bind with --serve (default 0.0.0.0)")
  parser.add_argument("--api_key", default=None, help="Optional Bearer API key required for --serve")
  parser.add_argument("--alias", default=None, help="Model display name for --serve /v1/models")
  parser.add_argument("--temp", type=float, default=0.0, help="Default sampling temperature (0.0 for greedy)")
  parser.add_argument("--top_p", type=float, default=1.0, help="Default top-p (nucleus) sampling threshold")
  parser.add_argument("--top_k", type=int, default=0, help="Default top-k sampling limit (0 disables)")
  parser.add_argument("--min_p", type=float, default=0.0, help="Default min-p sampling threshold (0.0 disables)")
  parser.add_argument("--presence_penalty", "--presence-penalty", dest="presence_penalty", type=float, default=0.0,
                      help="Default presence penalty subtracted from logits of already-generated tokens (0.0 disables)")
  parser.add_argument("--repetition_penalty", "--repetition-penalty", "--repeat_penalty", "--repeat-penalty",
                      dest="repetition_penalty", type=float, default=1.0,
                      help="Default repetition penalty applied to recent tokens (1.0 disables)")
  parser.add_argument("--loop_guard", "--loop-guard", dest="loop_guard", nargs="?", const="active", default="off",
                      choices=("off", "shadow", "active"),
                      help="Dynamic <think> loop guard mode: off, shadow (calibrate telemetry only, 0 penalty), or active")
  parser.add_argument("--predict", type=int, default=None, help="Default maximum tokens to generate per request")
  parser.add_argument("--chat_template_kwargs", default=None, help="JSON object of extra kwargs passed to chat template.render()")
  parser.add_argument("--reasoning_effort", default=None, help="Default reasoning_effort passed to chat template (e.g. xhigh, high, low, off)")
  parser.add_argument("--kv_quant", choices=("f16", "q8_0"), default=None, help="KV cache quantization (f16 or q8_0; overrides KV_Q8)")
  parser.add_argument("--kv_compress", "--kv-compress", dest="kv_compress", default=None, metavar="MODE[:QP]",
                      help="Video-codec KV prefix cache compression (off, hevc[:26], h264[:26], hevc_cpu[:26]; overrides KV_COMPRESS)")
  parser.add_argument("--lora", action="append", default=None, metavar="PATH[:SCALE]",
                      help="LoRA adapter GGUF file or PEFT dir, optionally with :scale (repeatable or comma-separated)")
  parser.add_argument("--parallel", "-np", type=int, default=1,
                      help="Number of parallel request slots for continuous batching (default 1)")
  parser.add_argument("--cache_ram", "--cache-ram", dest="cache_ram", type=int, default=None,
                      help="Host RAM budget in MiB for idle-slot & system-prompt prefix caching (0=off; defaults to CACHE_RAM_MB)")
  parser.add_argument("--cache_dir", "--cache-dir", dest="cache_dir", default=None, metavar="PATH",
                      help="Directory for persistent on-disk system-prompt prefix cache across restarts (supports ~; disabled if unset)")
  parser.add_argument("--cache_disk_mb", "--cache-disk-mb", dest="cache_disk_mb", type=int, default=4096,
                      help="Disk quota in MiB for persistent prefix cache (default 4096)")
  parser.add_argument("--trace_sock", "--trace-sock", dest="trace_sock", default=None, metavar="PATH",
                      help="Unix domain socket path for live NDJSON trace events (default /tmp/tinygrad-llm-<port>.sock; '' or 0 disables)")
  parser.add_argument("--cache_disk_ttl_days", "--cache-disk-ttl-days", dest="cache_disk_ttl_days", type=float, default=14.0,
                      help="Automatically expire unused on-disk prefix cache entries after N days (default 14.0; 0 disables)")
  parser.add_argument("--mmproj", default=None, metavar="PATH",
                      help="Multimodal vision projector GGUF file (e.g. mmproj-F16.gguf)")
  parser.add_argument("--image-min-tokens", dest="image_min_tokens", type=int, default=1024,
                      help="Minimum merged image tokens per image (default 1024)")
  parser.add_argument("--image-max-tokens", dest="image_max_tokens", type=int, default=1120,
                      help="Maximum merged image tokens per image (default 1120)")
  return parser

def parse_args(argv:list[str]|None=None, *, reexec:bool=True) -> argparse.Namespace:
  pre = argparse.ArgumentParser(add_help=False)
  pre.add_argument("--config", "-c", default=None)
  pre_args, _ = pre.parse_known_args(argv)
  parser = build_arg_parser()
  cfg_lora: list[str]|None = None
  if pre_args.config is not None:
    cfg = load_config_file(pre_args.config)
    valid_dests = {a.dest for a in parser._actions if a.dest != "help"}
    if isinstance(cfg.get("env"), dict):
      misplaced = [k for k in cfg["env"] if k.replace("-", "_") in valid_dests]
      if misplaced:
        raise ValueError(f"CLI option(s) {misplaced} found inside [env] table — in TOML, top-level options must appear BEFORE [env]")
    full_argv = [sys.argv[0], *argv] if argv is not None else sys.argv
    apply_config_env(cfg, argv=full_argv, reexec=reexec)
    defaults, cfg_lora = _coerce_config_defaults(cfg, valid_dests)
    parser.set_defaults(**defaults)
  args = parser.parse_args(argv)
  if args.lora is None and cfg_lora is not None: args.lora = cfg_lora
  return args

def _pick_mmproj_device(model:Any) -> str:
  """Selects the model GPU with the lowest total allocated VRAM (weights + KV/state caches + JIT scratch)."""
  w_vals = list(model.weights.values()) if isinstance(getattr(model, "weights", None), dict) and model.weights else nn.state.get_parameters(model)
  first_dev = w_vals[0].device
  if isinstance(first_dev, tuple): return first_dev[0]
  model_devs: list[str] = []
  dev_bytes: dict[str, int] = {}
  seen_bufs: set[int] = set()
  extra_ts = list(getattr(model, "_cache_tensors", None) or ())
  for sr in getattr(model, "slot_runners", ()):
    if sr is not model: extra_ts.extend(getattr(sr, "_cache_tensors", None) or ())
  for t in (*w_vals, *extra_ts):
    d = getattr(t, "device", None)
    if isinstance(d, str) and not d.startswith(("DISK", "CPU", "PYTHON")):
      cd = Device.canonicalize(d)
      if cd not in model_devs: model_devs.append(cd)
      sb = t.uop.storage_base
      b = sb.buffer if sb.op is Ops.BUFFER else None
      if b is not None:
        b = getattr(b, "base", b)
        if id(b) not in seen_bufs:
          seen_bufs.add(id(b))
          dev_bytes[cd] = dev_bytes.get(cd, 0) + b.nbytes
  if len(model_devs) <= 1: return model_devs[0] if model_devs else first_dev
  live_used = {d: GlobalCounters.mem_used_per_device.get(d, 0) for d in model_devs}
  return min(model_devs, key=(lambda d: live_used[d]) if any(live_used.values()) else (lambda d: dev_bytes.get(d, 0)))

def main():
  parser = build_arg_parser()
  args = parse_args()
  if args.parallel < 1: parser.error("--parallel/-np must be at least 1")
  if args.cache_ram is not None and args.cache_ram < 0: parser.error("--cache_ram must be >= 0")
  if args.cache_disk_mb < 0: parser.error("--cache_disk_mb must be >= 0")
  if args.cache_disk_ttl_days < 0: parser.error("--cache_disk_ttl_days must be >= 0")
  chat_template_kwargs: dict[str, Any] = {}
  if args.chat_template_kwargs:
    chat_template_kwargs = json.loads(args.chat_template_kwargs)
    if not isinstance(chat_template_kwargs, dict): parser.error("--chat_template_kwargs must be a JSON object")
  if args.reasoning_effort is not None: chat_template_kwargs["reasoning_effort"] = args.reasoning_effort
  if args.kv_quant is not None:
    kv_q8 = 1 if args.kv_quant == "q8_0" else 0
    os.environ["KV_Q8"] = str(kv_q8)
    if "KV_Q8" in ContextVar._cache: ContextVar._cache["KV_Q8"].value = kv_q8
  if (args.serve or args.temp > 0 or args.top_k > 0 or args.top_p < 1.0 or args.min_p > 0.0 or args.presence_penalty != 0.0 or args.repetition_penalty != 1.0 or args.loop_guard == "active") and "TOPK_SAMPLE" not in os.environ:
    os.environ["TOPK_SAMPLE"] = "1"
    if "TOPK_SAMPLE" in ContextVar._cache: ContextVar._cache["TOPK_SAMPLE"].value = 1
  if args.benchmark: args.max_context = max(args.max_context, round_up(sum(args.benchmark)+1, 1024))
  loras = parse_lora_specs(args.lora)

  # load the model
  st = time.perf_counter()
  with Context(DEBUG=max(DEBUG.value, 1 if args.serve else 0)):
    path = fetch(models.get(args.model, args.model))
    assert not (args.draft and path.is_dir()), "draft model is only supported with GGUF models"
    jit_pipe_n = 1
    jmeta: dict[str, str]|None = None
    if args.jit:
      jmeta = nn.state.safe_load_metadata(args.jit)[2]["__metadata__"]
      if "llm_ext" in jmeta: jit_pipe_n = max(1, len(json.loads(jmeta["llm_ext"]).get("pipe_splits") or ()))
    n_devs = max(args.shard, len(args.pipeline) if isinstance(args.pipeline, tuple) else args.pipeline, jit_pipe_n)
    for i in range(n_devs): Tensor._next_counter(Device.canonicalize(f"{Device.DEFAULT}:{i}"), 0)[0].realize()
    refs: dict[str, Any] = dict(Tensor._device_seeds)
    ggufs: list[Any] = (files := [path, *([fetch(args.draft)] if args.draft else [])])
    is_pipe = isinstance(args.pipeline, tuple) or args.pipeline > 1
    if args.export or args.jit:
      ggufs = [gguf_parse(p) for p in files]
      jit_uses_wrefs = bool(jmeta is not None and "llm_ext" in jmeta and json.loads(jmeta["llm_ext"]).get("use_weight_refs"))
      exp_uses_wrefs = bool(is_pipe or loras or (ggufs and ggufs[0][0].get("general.architecture") == "qwen4exp"))
      if args.shard == 1 and not (jit_uses_wrefs if args.jit else exp_uses_wrefs):
        refs |= {f"{p.name} {p.stat().st_size}":gguf_copy(entries) for p, (_, entries) in zip(files, ggufs)}
    if args.jit:
      kv, entries = ggufs[0]
      model, args.max_context = load_llm_jit(args.jit, kv, entries, refs, shard=args.shard, loras=loras or None, meta=jmeta)
    elif path.is_dir(): model, kv = Transformer.from_hf(path, args.max_context, shard=args.shard)
    else:
      draft = ggufs[1] if args.draft else None
      model, kv = Transformer.from_gguf(ggufs[0], args.max_context, shard=args.shard, draft=draft, n_draft=args.draft_tokens,
                                        pipeline=args.pipeline, loras=loras or None, mtp=args.mtp, n_slots=args.parallel)
  model_name = args.alias or kv.get('general.name') or kv.get('general.basename') or kv.get('_name_or_path') or args.model
  model_params = list(model.weights.values()) if isinstance(getattr(model, "weights", None), dict) and model.weights else nn.state.get_parameters(model)
  file_sizes = [y.nbytes()*(args.shard if y.device and not isinstance(y.device, tuple) else 1) for y in UOp.sink(*[x.uop for x in model_params]).toposort() if y.op is Ops.BUFFER]
  print(f"loaded model \"{model_name}\" at {sum(file_sizes)*1e-9/(time.perf_counter()-st):.2f} GB/s with {sum(file_sizes):,} bytes "
        f"and {sum(x.numel() for x in model_params):,} params, "
        f"max context {args.max_context} on {model_params[0].device}")

  # get tokenizer
  tok = SimpleTokenizer.from_hf(path, preset='glm4') if path.is_dir() else SimpleTokenizer.from_gguf_kv(kv)

  # use the model's chat template if jinja2 is available (enables model-specific formatting)
  template: jinja2.Template|FallbackTemplate = FallbackTemplate(tok)
  if not args.no_chat_template and (ct := tok.chat_template) is not None:
    try:
      import jinja2
      # {% generation %} only marks training spans, keep it as a plain block
      ct = re.sub(r"(\{%-?\s*)(end)?generation\b", lambda m: m[1] + ("endif" if m[2] else "if true"), ct)
      env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=['jinja2.ext.loopcontrols'])  # (for {% break %})
      env.filters['tojson'] = lambda obj, **kwargs: json.dumps(obj, **kwargs)  # jinja2's tojson escapes <>& for HTML safety
      env.globals['raise_exception'] = lambda msg: (_ for _ in ()).throw(RuntimeError(msg))
      env.globals['strftime_now'] = lambda fmt: time.strftime(fmt)
      env.globals['bos_token'] = tok.decode([tok.bos_id]) if tok.bos_id is not None else ""
      env.globals['eos_token'] = tok.decode([tok.eos_id])
      template = env.from_string(ct)
      template._source = ct
    except ImportError: print("warning: jinja2 is not installed, the model's chat template is disabled")

  # warmup the JIT (skip when already loaded from --jit)
  if args.export or (not args.jit and (args.warmup or args.serve)):
    with Context(DEBUG=max(DEBUG.value, 1)): model.warmup(args.benchmark[0] if args.benchmark and not args.export else 1)

  if args.export:
    if args.mmproj:
      with Context(DEBUG=max(DEBUG.value, 1)): model.warmup_multimodal()
    arch = kv.get("general.architecture", "")
    num_blk = kv.get(f"{arch}.block_count", 0) - kv.get(f"{arch}.nextn_predict_layers", 0) if arch else 0
    pipe_splits = (tuple(args.pipeline) if isinstance(args.pipeline, tuple) else
      default_pipe_splits(num_blk, args.pipeline) if args.pipeline > 1 else ())
    return export_llm_jit(model, args.export, refs, arch=arch, pipe_splits=pipe_splits, has_loras=bool(loras))

  mmproj = None
  if args.mmproj:
    from tinygrad.llm.mmproj import Qwen3VLVisionEncoder
    mm_st = time.perf_counter()
    mm_dev = _pick_mmproj_device(model)
    if args.jit and not getattr(model.slot_runners[0], "_embed_toks_jits", None) and getattr(model.slot_runners[0], "_embed_toks_fn", None) is None:
      print("warning: --jit file was exported without --mmproj; re-export with --mmproj to enable image requests!", file=sys.stderr)
    mmproj = Qwen3VLVisionEncoder.from_gguf(args.mmproj, device=mm_dev,
                                            min_tokens=args.image_min_tokens, max_tokens=args.image_max_tokens, gfx900_kernels=getattr(model, "vision_kernels", None))
    print(f"loaded mmproj \"{args.mmproj}\" ({mmproj.cfg.projector_type}, {mmproj.cfg.n_layers}L, dim={mmproj.cfg.dim}) "
          f"on {mmproj.device} in {time.perf_counter()-mm_st:.2f}s (image tokens {args.image_min_tokens}..{args.image_max_tokens})")

  # start server
  if args.serve:
    import signal
    model._model_path = str(path)
    model._lora_specs = loras
    tsock = args.trace_sock if args.trace_sock is not None else os.environ.get("LLM_TRACE_SOCK")
    if tsock is None: tsock = f"/tmp/tinygrad-llm-{args.serve}.sock"
    elif tsock in ("", "0", "none", "off", "false"): tsock = None
    srv = LLMServer((args.host, args.serve), model, model_name, tok, template,
                    default_temp=args.temp, default_top_p=args.top_p, default_top_k=args.top_k, default_min_p=args.min_p,
                    default_presence_penalty=args.presence_penalty, default_repetition_penalty=args.repetition_penalty, default_loop_guard=args.loop_guard,
                    default_max_tokens=args.predict, api_key=args.api_key, chat_template_kwargs=chat_template_kwargs,
                    n_slots=args.parallel, mmproj=mmproj, cache_ram_mb=args.cache_ram,
                    cache_dir=args.cache_dir, cache_disk_mb=args.cache_disk_mb,
                    cache_disk_ttl_days=args.cache_disk_ttl_days, model_path=str(path), lora_specs=loras,
                    trace_sock=tsock, kv_compress=args.kv_compress)
    signal.signal(signal.SIGTERM, lambda *_: srv.shutdown())
    try:
      srv.serve_forever()
    except KeyboardInterrupt:
      pass
    finally:
      print("\n*** shutting down server", file=sys.stderr, flush=True)
      try: srv.shutdown()
      except Exception: pass
      try: srv.server_close()
      except Exception: pass
    return

  # do benchmark
  if args.benchmark is not None:
    keep, (n_pp, n_tg) = 20, args.benchmark
    if (log:=getenv("BENCHMARK_LOG", "")): from extra.bench_log import bench_log
    gen = model.generate(toks:=tok.encode(" ".join(map(str, range(n_pp))))[:n_pp] if n_pp else [tok.bos_id or 0], checkpoint=False)
    tg_st = 0.0
    for i in range(n_tg+1):
      if i == 1: tg_st = time.perf_counter()
      profile_marker(f"decode @ {i-1}" if i else "prefill")
      if i == keep+1 and n_tg > 2*keep: print("...")
      GlobalCounters.reset()
      with Timing(on_exit=lambda x: f", {(max(n_pp, 1) if i == 0 else 1)*1e9/x:8.2f} tok/s, {GlobalCounters.global_mem/x:7.2f} GB/s,"
                  f" {GlobalCounters.global_mem//1000000}/{GlobalCounters.mem_used//1000000} MB  --  "+\
                  tok.decode(toks[n_pp if i <= keep or n_tg <= 2*keep else max(n_pp, 1)+n_tg-keep+1:]).replace("\n", "\\n"),
                  prefix=f"prefill {max(n_pp, 1):5d}: " if i == 0 else f"decode {i-1:6d}: ", enabled=i <= keep or i > n_tg-keep) as t:
        next(gen)
      if log: bench_log("tg" if i else f"pp{max(n_pp, 1)}", t.et * 1e-9 / (1 if i else max(n_pp, 1)))
    if n_tg > 0 and model.mtp is not None:
      tg_dt = time.perf_counter() - tg_st
      st_m = model.mtp_stats
      acc_r = (st_m["accepted"] / st_m["drafts"] * 100.0) if st_m["drafts"] > 0 else 0.0
      avg_t = (st_m["tokens"] / st_m["steps"]) if st_m["steps"] > 0 else 1.0
      print(f"MTP summary: TG{n_tg} = {n_tg / tg_dt:.2f} tok/s ({tg_dt*1e3:.1f} ms), "
            f"steps={st_m['steps']}, drafts={st_m['drafts']}, accepted={st_m['accepted']} ({acc_r:.1f}%), "
            f"avg_toks/step={avg_t:.2f}, d1={st_m['depth1']}, d2={st_m['depth2']}")
    exit(0)

  # interactive chat
  messages: list[dict] = []
  while 1:
    try: messages.append({"role":"user", "content":input('>>> ')})
    except EOFError: break
    ids = tok.encode(template.render(messages=messages, add_generation_prompt=True, **chat_template_kwargs))
    reply, dec = "", tok.stream_decoder()
    for next_id in model.generate(ids, temperature=args.temp, top_k=args.top_k, top_p=args.top_p, min_p=args.min_p,
                                  presence_penalty=args.presence_penalty, repetition_penalty=args.repetition_penalty, loop_guard=args.loop_guard):
      if tok.is_end(next_id):
        sys.stdout.write(dec() + "\n\n")
        break
      reply += (piece := dec(next_id))
      sys.stdout.write(piece)
      sys.stdout.flush()
    messages.append({"role":"assistant", "content":reply})

if __name__ == "__main__": main()
