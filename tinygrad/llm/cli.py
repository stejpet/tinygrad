from __future__ import annotations
import os, sys, argparse, ast, functools, json, pathlib, time, re
from typing import Any, Callable, TYPE_CHECKING
from tinygrad import nn, Device, Tensor
from tinygrad.engine.jit import jit_load, jit_save
from tinygrad.uop.ops import UOp, Ops
from tinygrad.helpers import DEBUG, Timing, GlobalCounters, Context, ContextVar, fetch, profile_marker, getenv, round_up, unwrap
from tinygrad.llm.gguf import gguf_copy, gguf_parse, GGUFPackedTable
from tinygrad.llm.lora import parse_lora_specs
from tinygrad.llm.model import PLEConfig, Transformer
from tinygrad.llm.runner import LLMRunner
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

from tinygrad.llm.serve import LLMServer

def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--model", "-m", default=list(models.keys())[0],
                      help=f"Model choice ({', '.join(models.keys())}) or local GGUF file/HF checkpoint directory")
  parser.add_argument("--max_context", type=int, default=4096, help="Max Context Length")
  parser.add_argument("--serve", nargs='?', type=int, const=8000, metavar="PORT", help="Run OpenAI compatible API (optional port, default 8000)")
  parser.add_argument("--warmup", action="store_true", help="warmup the JIT")
  parser.add_argument("--benchmark", nargs='?', type=lambda s: tuple(int(x) for x in (s if "," in s else f"0,{s}").split(",", 1)), const=(0, 20),
                      metavar="[PREFILL,]DECODE", help="Benchmark tok/s (PREFILL prompt tokens then DECODE new tokens, default 0,20)")
  parser.add_argument("--no_chat_template", action="store_true", help="Don't use the model's chat template, always use the fallback template")
  parser.add_argument("--export", metavar="FILE", help="Save the compiled model to FILE and exit, it links to the weights in --model")
  parser.add_argument("--jit", type=pathlib.Path, metavar="FILE", help="Load a model saved with --export, with the same --model")
  parser.add_argument("--shard", type=int, default=1, help="Tensor parallel device count")
  parser.add_argument("--pipeline", type=lambda s: tuple(int(x) for x in s.split(",")) if "," in s else int(s), default=1,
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
  parser.add_argument("--predict", type=int, default=None, help="Default maximum tokens to generate per request")
  parser.add_argument("--chat_template_kwargs", default=None, help="JSON object of extra kwargs passed to chat template.render()")
  parser.add_argument("--reasoning_effort", default=None, help="Default reasoning_effort passed to chat template (e.g. xhigh, high, low, off)")
  parser.add_argument("--kv_quant", choices=("f16", "q8_0"), default=None, help="KV cache quantization (f16 or q8_0; overrides KV_Q8)")
  parser.add_argument("--lora", action="append", default=None, metavar="PATH[:SCALE]",
                      help="LoRA adapter GGUF file or PEFT dir, optionally with :scale (repeatable or comma-separated)")
  parser.add_argument("--parallel", "-np", type=int, default=1,
                      help="Number of parallel request slots for continuous batching (default 1)")
  parser.add_argument("--mmproj", default=None, metavar="PATH",
                      help="Multimodal vision projector GGUF file (e.g. mmproj-F16.gguf)")
  parser.add_argument("--image-min-tokens", dest="image_min_tokens", type=int, default=1024,
                      help="Minimum merged image tokens per image (default 1024)")
  parser.add_argument("--image-max-tokens", dest="image_max_tokens", type=int, default=1120,
                      help="Maximum merged image tokens per image (default 1120)")
  args = parser.parse_args()
  if args.parallel < 1: parser.error("--parallel/-np must be at least 1")
  chat_template_kwargs: dict[str, Any] = {}
  if args.chat_template_kwargs:
    chat_template_kwargs = json.loads(args.chat_template_kwargs)
    if not isinstance(chat_template_kwargs, dict): parser.error("--chat_template_kwargs must be a JSON object")
  if args.reasoning_effort is not None: chat_template_kwargs["reasoning_effort"] = args.reasoning_effort
  if args.kv_quant is not None:
    kv_q8 = 1 if args.kv_quant == "q8_0" else 0
    os.environ["KV_Q8"] = str(kv_q8)
    if "KV_Q8" in ContextVar._cache: ContextVar._cache["KV_Q8"].value = kv_q8
  if (args.serve or args.temp > 0 or args.top_k > 0 or args.top_p < 1.0 or args.min_p > 0.0) and "TOPK_SAMPLE" not in os.environ:
    os.environ["TOPK_SAMPLE"] = "1"
    if "TOPK_SAMPLE" in ContextVar._cache: ContextVar._cache["TOPK_SAMPLE"].value = 1
  if args.benchmark: args.max_context = max(args.max_context, round_up(sum(args.benchmark)+1, 1024))
  loras = parse_lora_specs(args.lora)

  # load the model
  st = time.perf_counter()
  with Context(DEBUG=max(DEBUG.value, 1 if args.serve else 0)):
    path = fetch(models.get(args.model, args.model))
    assert not (args.draft and path.is_dir()), "draft model is only supported with GGUF models"
    n_devs = max(args.shard, len(args.pipeline) if isinstance(args.pipeline, tuple) else args.pipeline)
    for i in range(n_devs): Tensor._next_counter(Device.canonicalize(f"{Device.DEFAULT}:{i}"), 0)[0].realize()
    refs: dict[str, Any] = dict(Tensor._device_seeds)
    ggufs: list[Any] = (files := [path, *([fetch(args.draft)] if args.draft else [])])
    if args.export or args.jit:
      ggufs = [gguf_parse(p) for p in files]
      if args.shard == 1: refs |= {f"{p.name} {p.stat().st_size}":gguf_copy(entries) for p, (_, entries) in zip(files, ggufs)}
    if args.jit:
      args.max_context, n_draft, shapes = ast.literal_eval(nn.state.safe_load_metadata(args.jit)[2]["__metadata__"]["llm"])
      caches = [Tensor.zeros(shape, dtype=dtype, device=device) for shape, dtype, device in shapes]
      jits, (kv, entries) = jit_load(args.jit, refs={**refs, "caches":caches}), ggufs[0]
      ple_writes: list[Callable] = []
      if (ple_entry := entries.get('per_layer_token_embd.weight')) is not None:
        ple = PLEConfig.from_kv(kv, ple_entry[1][1])
        for i, rows in zip(ple.layers, caches[-len(ple.layers):]):
          (table := GGUFPackedTable(ple_entry)).rows = rows
          ple_writes.append(functools.partial(unwrap(ple.layer(i)).write_rows, table, args.max_context))
      spec_jit = jits.pop("spec", None)
      model = LLMRunner({int(cs):jit for cs, jit in jits.items()}, {**refs, "jit":Tensor(args.jit)}, args.max_context, recurrent=True, caches=caches,
                        ple_writes=ple_writes, spec_jit=spec_jit, n_draft=n_draft, vocab_size=len(kv['tokenizer.ggml.tokens']))
    elif path.is_dir(): model, kv = Transformer.from_hf(path, args.max_context, shard=args.shard)
    else:
      draft = ggufs[1] if args.draft else None
      model, kv = Transformer.from_gguf(ggufs[0], args.max_context, shard=args.shard, draft=draft, n_draft=args.draft_tokens,
                                        pipeline=args.pipeline, loras=loras or None, mtp=args.mtp, n_slots=args.parallel)
  model_name = args.alias or kv.get('general.name') or kv.get('general.basename') or kv.get('_name_or_path') or args.model
  file_sizes = [y.nbytes()*args.shard for y in UOp.sink(*[x.uop for x in nn.state.get_parameters(model)]).toposort() if y.op is Ops.BUFFER]
  print(f"loaded model \"{model_name}\" at {sum(file_sizes)*1e-9/(time.perf_counter()-st):.2f} GB/s with {sum(file_sizes):,} bytes "
        f"and {sum(x.numel() for x in nn.state.get_parameters(model)):,} params, "
        f"max context {args.max_context} on {nn.state.get_parameters(model)[0].device}")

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

  # warmup the JIT
  if args.warmup or args.serve or args.export:
    with Context(DEBUG=max(DEBUG.value, 1)): model.warmup(args.benchmark[0] if args.benchmark and not args.export else 1)

  if args.export:
    caches = [Tensor(u.storage_base) for u in model.caches]
    metadata = {"llm":str((model.max_context, model.n_draft, [(t.shape, t.dtype.name, t.device) for t in caches]))}
    jits = {str(cs):jit for cs, jit in model.jits.items()}
    if model.spec_jit is not None: jits["spec"] = model.spec_jit
    return jit_save(jits, args.export, metadata, refs={**refs, "caches":caches})

  mmproj = None
  if args.mmproj:
    from tinygrad.llm.mmproj import Qwen3VLVisionEncoder
    mm_st = time.perf_counter()
    first_dev = (next(iter(model.weights.values())) if isinstance(getattr(model, "weights", None), dict) and model.weights else nn.state.get_parameters(model)[0]).device
    mm_dev = first_dev[0] if isinstance(first_dev, tuple) else first_dev
    mmproj = Qwen3VLVisionEncoder.from_gguf(args.mmproj, device=mm_dev,
                                            min_tokens=args.image_min_tokens, max_tokens=args.image_max_tokens, gfx900_kernels=getattr(model, "vision_kernels", None))
    print(f"loaded mmproj \"{args.mmproj}\" ({mmproj.cfg.projector_type}, {mmproj.cfg.n_layers}L, dim={mmproj.cfg.dim}) "
          f"on {mmproj.device} in {time.perf_counter()-mm_st:.2f}s (image tokens {args.image_min_tokens}..{args.image_max_tokens})")

  # start server
  if args.serve:
    LLMServer((args.host, args.serve), model, model_name, tok, template,
              default_temp=args.temp, default_top_p=args.top_p, default_top_k=args.top_k, default_min_p=args.min_p,
              default_max_tokens=args.predict, api_key=args.api_key, chat_template_kwargs=chat_template_kwargs,
              n_slots=args.parallel, mmproj=mmproj).serve_forever()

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
            f"steps={st_m['steps']}, drafts={st_m['drafts']}, accepted={st_m['accepted']} ({acc_r:.1f}%), avg_toks/step={avg_t:.2f}")
    exit(0)

  # interactive chat
  messages: list[dict] = []
  while 1:
    try: messages.append({"role":"user", "content":input('>>> ')})
    except EOFError: break
    ids = tok.encode(template.render(messages=messages, add_generation_prompt=True, **chat_template_kwargs))
    reply, dec = "", tok.stream_decoder()
    for next_id in model.generate(ids, temperature=args.temp, top_k=args.top_k, top_p=args.top_p, min_p=args.min_p):
      if tok.is_end(next_id):
        sys.stdout.write(dec() + "\n\n")
        break
      reply += (piece := dec(next_id))
      sys.stdout.write(piece)
      sys.stdout.flush()
    messages.append({"role":"assistant", "content":reply})

if __name__ == "__main__": main()
