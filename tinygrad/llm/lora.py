from __future__ import annotations
import json, math, pathlib, re
from typing import Any

from tinygrad import Device, Tensor, dtypes, nn
from tinygrad.helpers import dedup, prod, round_up
from tinygrad.llm.gguf import ggml_data_to_tensor, gguf_parse

LoraTensors = tuple[Tensor, Tensor, Tensor]  # (A_cat, B_t_cat, s_cat)

_HF_LAYER_MAP: dict[str, str] = {
  "self_attn.q_proj": "attn_q.weight",
  "self_attn.k_proj": "attn_k.weight",
  "self_attn.v_proj": "attn_v.weight",
  "self_attn.o_proj": "attn_output.weight",
  "self_attn.q_a_proj": "attn_q_a.weight",
  "self_attn.q_b_proj": "attn_q_b.weight",
  "self_attn.kv_a_proj_with_mqa": "attn_kv_a_mqa.weight",
  "self_attn.kv_b_proj": "attn_k_b.weight",
  "mlp.gate_proj": "ffn_gate.weight",
  "mlp.up_proj": "ffn_up.weight",
  "mlp.down_proj": "ffn_down.weight",
  "mlp.shared_expert.gate_proj": "ffn_gate_shexp.weight",
  "mlp.shared_expert.up_proj": "ffn_up_shexp.weight",
  "mlp.shared_expert.down_proj": "ffn_down_shexp.weight",
  "linear_attn.in_proj_qkvz": "attn_qkv_gate.weight",
  "linear_attn.out_proj": "ssm_out.weight",
}

def parse_lora_specs(specs:list[str]|None) -> list[tuple[pathlib.Path, float]]:
  """Parses repeatable/comma-separated CLI `--lora PATH[:SCALE]` specs into `(Path, scale)` pairs."""
  if not specs: return []
  out: list[tuple[pathlib.Path, float]] = []
  for raw in specs:
    for item in raw.split(","):
      s = item.strip()
      if not s: continue
      if ":" in s and not pathlib.Path(s).exists():
        path_str, scale_str = s.rsplit(":", 1)
        if not path_str: raise ValueError(f"invalid --lora spec {s!r}: empty path")
        try: scale = float(scale_str)
        except ValueError as e: raise ValueError(f"invalid --lora scale in {s!r}: {scale_str!r}") from e
        out.append((pathlib.Path(path_str), scale))
      else:
        out.append((pathlib.Path(s), 1.0))
  return out

def _stage_dev(t:Tensor) -> str|tuple[str, ...]:
  return "CPU" if isinstance(t.device, str) and t.device.startswith("DISK") else t.device

def _hf_to_gguf_key(module_name:str) -> str:
  name = module_name.removeprefix("base_model.model.")
  if name in ("model.embed_tokens", "embed_tokens", "token_embd", "token_embd.weight"): return "token_embd.weight"
  if name in ("lm_head", "output", "output.weight"): return "output.weight"
  if (m := re.fullmatch(r"(?:model\.)?layers\.(\d+)\.(.+)", name)) is not None:
    if (mapped := _HF_LAYER_MAP.get(m.group(2))) is not None: return f"blk.{m.group(1)}.{mapped}"
  if re.fullmatch(r"blk\.\d+\..+", name): return name if name.endswith(".weight") else f"{name}.weight"
  raise ValueError(f"unsupported PEFT LoRA target module: {module_name!r}")

def _peft_pattern_value(pattern:dict[str, Any], module_name:str, default:float) -> float:
  if not pattern: return default
  if module_name in pattern: return float(pattern[module_name])
  for pat, val in pattern.items():
    if module_name.endswith("." + pat) or re.fullmatch(rf"(?:.*\.)?{pat}", module_name): return float(val)
  return default

def parse_gguf_lora(path:pathlib.Path|str|Tensor) -> tuple[dict, dict[str, tuple[Tensor, Tensor, float]]]:
  """Parses a GGUF LoRA adapter into `(kv, {base_weight_key: (lora_a, lora_b, alpha_over_r)})`."""
  kv, entries = gguf_parse(path)
  if kv.get("general.type") != "adapter" or kv.get("adapter.type") != "lora":
    raise ValueError(f"{path}: expected GGUF LoRA adapter (general.type='adapter', adapter.type='lora'), "
                     f"got general.type={kv.get('general.type')!r}, adapter.type={kv.get('adapter.type')!r}")
  global_alpha = float(kv.get("adapter.lora.alpha", 0.0))
  a_entries: dict[str, tuple[Tensor, tuple[int, ...], int]] = {}
  b_entries: dict[str, tuple[Tensor, tuple[int, ...], int]] = {}
  alpha_entries: dict[str, tuple[Tensor, tuple[int, ...], int]] = {}
  for name, entry in entries.items():
    if name.endswith(".lora_a"): a_entries[name[:-7]] = entry
    elif name.endswith(".lora_b"): b_entries[name[:-7]] = entry
    elif name.endswith(".alpha"): alpha_entries[name[:-6]] = entry
  if set(a_entries) != set(b_entries):
    missing_b = sorted(set(a_entries) - set(b_entries))
    missing_a = sorted(set(b_entries) - set(a_entries))
    raise ValueError(f"{path}: unmatched LoRA tensors (missing lora_b={missing_b}, missing lora_a={missing_a})")

  pairs: dict[str, tuple[Tensor, Tensor, float]] = {}
  for key in sorted(a_entries):
    a_raw, a_shape, a_typ = a_entries[key]
    b_raw, b_shape, b_typ = b_entries[key]
    a_t = ggml_data_to_tensor(a_raw.to(_stage_dev(a_raw)).flatten(), prod(a_shape), a_typ).reshape(a_shape)
    b_t = ggml_data_to_tensor(b_raw.to(_stage_dev(b_raw)).flatten(), prod(b_shape), b_typ).reshape(b_shape)
    if key == "token_embd.weight":
      if len(a_shape) != 2 or len(b_shape) != 2 or a_shape[1] != b_shape[1]:
        raise ValueError(f"{path}: invalid token_embd LoRA shapes A={a_shape}, B={b_shape}")
      r = int(a_shape[1])
    elif len(a_shape) == 3 and len(b_shape) == 3 and a_shape[0] == b_shape[0] and a_shape[1] == b_shape[2]:
      r = int(a_shape[1])
    else:
      if len(a_shape) != 2 or len(b_shape) != 2 or a_shape[0] != b_shape[1]:
        raise ValueError(f"{path}: invalid LoRA shapes for {key}: A={a_shape}, B={b_shape}")
      r = int(a_shape[0])
    if (ae := alpha_entries.get(key)) is not None:
      alpha = float(ggml_data_to_tensor(ae[0].to(_stage_dev(ae[0])).flatten(), prod(ae[1]), ae[2]).float().item())
    else:
      alpha = global_alpha
    base_scale = (alpha / r) if alpha != 0.0 else 1.0
    pairs[key] = (a_t, b_t, base_scale)
  return kv, pairs

def parse_peft_lora(path:pathlib.Path|str) -> tuple[dict, dict[str, tuple[Tensor, Tensor, float]]]:
  """Parses a HuggingFace PEFT LoRA adapter directory (`adapter_config.json` + `adapter_model.safetensors`)."""
  p = pathlib.Path(path)
  cfg_path = p / "adapter_config.json"
  st_path = p / "adapter_model.safetensors"
  if not cfg_path.is_file() or not st_path.is_file():
    raise FileNotFoundError(f"{p}: PEFT LoRA directory must contain adapter_config.json and adapter_model.safetensors")
  cfg = json.loads(cfg_path.read_text())
  if str(cfg.get("peft_type", "LORA")).upper() != "LORA":
    raise ValueError(f"{p}: unsupported peft_type {cfg.get('peft_type')!r} (expected 'LORA')")
  default_r = int(cfg["r"])
  default_alpha = float(cfg.get("lora_alpha", default_r))
  use_rslora = bool(cfg.get("use_rslora", False))
  alpha_pattern: dict[str, Any] = cfg.get("alpha_pattern") or {}
  rank_pattern: dict[str, Any] = cfg.get("rank_pattern") or {}

  raw = nn.state.safe_load(st_path)
  grouped: dict[str, dict[str, Tensor]] = {}
  is_embd_mod: dict[str, bool] = {}
  for name, tensor in raw.items():
    clean = name.removeprefix("base_model.model.")
    if (m := re.fullmatch(r"(.+)\.lora_([AB])(?:\.[^.]+)?\.weight", clean)) is not None:
      mod, side, embd = m.group(1), m.group(2).lower(), False
    elif (m := re.fullmatch(r"(.+)\.lora_embedding_([AB])(?:\.[^.]+)?", clean)) is not None:
      mod, side, embd = m.group(1), m.group(2).lower(), True
    else:
      continue
    grouped.setdefault(mod, {})[side] = tensor.to(_stage_dev(tensor))
    is_embd_mod[mod] = is_embd_mod.get(mod, False) or embd

  pairs: dict[str, tuple[Tensor, Tensor, float]] = {}
  for mod in sorted(grouped):
    sides = grouped[mod]
    if "a" not in sides or "b" not in sides:
      raise ValueError(f"{p}: incomplete PEFT LoRA pair for module {mod!r}: got {sorted(sides)}")
    key = _hf_to_gguf_key(mod)
    a_t, b_t = sides["a"], sides["b"]
    if key == "token_embd.weight":
      # PEFT stores lora_embedding_A as (r, vocab) and lora_embedding_B as (dim, r); convert A to (vocab, r).
      if is_embd_mod[mod] or (int(a_t.shape[0]) == int(b_t.shape[1]) and int(a_t.shape[1]) != int(b_t.shape[1])):
        a_t = a_t.T.contiguous()
      if a_t.ndim != 2 or b_t.ndim != 2 or int(a_t.shape[1]) != int(b_t.shape[1]):
        raise ValueError(f"{p}: invalid PEFT token_embd LoRA shapes for {mod!r}: A={a_t.shape}, B={b_t.shape}")
      r = int(a_t.shape[1])
    else:
      if a_t.ndim != 2 or b_t.ndim != 2 or int(a_t.shape[0]) != int(b_t.shape[1]):
        raise ValueError(f"{p}: invalid PEFT LoRA shapes for {mod!r}: A={a_t.shape}, B={b_t.shape}")
      r = int(a_t.shape[0])
    r_pat = int(_peft_pattern_value(rank_pattern, mod, r))
    if r_pat != r:
      raise ValueError(f"{p}: rank_pattern rank {r_pat} does not match tensor rank {r} for {mod!r}")
    alpha = _peft_pattern_value(alpha_pattern, mod, default_alpha)
    denom = math.sqrt(r) if use_rslora else float(r)
    base_scale = (alpha / denom) if alpha != 0.0 else 1.0
    pairs[key] = (a_t, b_t, base_scale)
  return cfg, pairs

def parse_lora(path:pathlib.Path|str|Tensor) -> tuple[dict, dict[str, tuple[Tensor, Tensor, float]]]:
  if isinstance(path, (str, pathlib.Path)) and pathlib.Path(path).is_dir(): return parse_peft_lora(path)
  return parse_gguf_lora(path)

def _pad_interleave_lora(t:Tensor, n_dev:int, n_groups:int, g_heads:int, head_elems:int) -> Tensor:
  r_tot = int(t.shape[0])
  g_pad = round_up(g_heads, n_dev)
  g_loc = g_pad // n_dev
  t4 = t.reshape(r_tot, n_groups, g_heads, head_elems)
  if g_pad > g_heads: t4 = t4.pad((None, None, (0, g_pad - g_heads), None))
  return t4.reshape(r_tot, n_groups, n_dev, g_loc, head_elems).permute(0, 2, 1, 3, 4).reshape(r_tot, n_dev * n_groups * g_loc * head_elems).contiguous()

def load_loras(loras:list[tuple[pathlib.Path|str|Tensor, float]], *,
               device_map:dict[str, str]|None=None,
               devices:tuple[str, ...]|None=None,
               shard_map:dict[str, int]|None=None,
               repeats:dict[str, int]|None=None,
               target_shapes:dict[str, tuple[int, ...]]|None=None,
               head_interleave:dict[str, tuple[int, int, int]]|None=None) -> dict[str, LoraTensors]:
  """
  Loads and stacks 1+ LoRA adapters into rank-concatenated `(A_cat, B_t_cat, s_cat)` tuples placed to match base weights:
    - Standard 2D linear `W: (N, K)`: `A_cat: (r_tot, K) F16`, `B_t_cat: (r_tot, N) F16`, `s_cat: (r_tot,) F32`
    - `token_embd.weight` `(vocab, dim)`: `A_cat: (vocab, r_tot) F16`, `B_t_cat: (r_tot, dim) F16`, `s_cat: (r_tot,) F32`
  """
  grouped: dict[str, list[tuple[Tensor, Tensor, float]]] = {}
  for src, user_scale in loras:
    if float(user_scale) == 0.0: continue
    _, pairs = parse_lora(src)
    for key, (a_t, b_t, base_scale) in pairs.items():
      eff_scale = float(user_scale) * float(base_scale)
      if eff_scale == 0.0: continue
      grouped.setdefault(key, []).append((a_t, b_t, eff_scale))
  if not grouped: return {}

  lora_map: dict[str, LoraTensors] = {}
  to_realize: list[Tensor] = []
  used_devs: list[str] = []
  n_dev = len(devices) if devices is not None else 1

  for key, items in grouped.items():
    if target_shapes is not None and key not in target_shapes:
      if key.startswith("nextn."): continue
      raise ValueError(f"LoRA target key {key!r} not found in base model weights")
    is_embd = key == "token_embd.weight"
    is_exp = items[0][0].ndim == 3
    work_dev = items[0][0].device
    if is_embd:
      vocab, dim = int(items[0][0].shape[0]), int(items[0][1].shape[0])
      for a_t, b_t, _ in items[1:]:
        if int(a_t.shape[0]) != vocab or int(b_t.shape[0]) != dim:
          raise ValueError(f"mismatched token_embd LoRA dimensions: expected ({vocab}, {dim}), got ({a_t.shape[0]}, {b_t.shape[0]})")
      a_cat = Tensor.cat(*[a_t.cast(dtypes.half) for a_t, _, _ in items], dim=1).contiguous()
      b_t_cat = Tensor.cat(*[b_t.T.cast(dtypes.half) for _, b_t, _ in items], dim=0).contiguous()
      s_vals = [s_i for a_t, _, s_i in items for _ in range(int(a_t.shape[1]))]
    elif is_exp:
      n_exp, k_dim, n_dim = int(items[0][0].shape[0]), int(items[0][0].shape[2]), int(items[0][1].shape[1])
      for a_t, b_t, _ in items[1:]:
        if a_t.ndim != 3 or b_t.ndim != 3 or int(a_t.shape[0]) != n_exp or int(a_t.shape[2]) != k_dim or int(b_t.shape[1]) != n_dim:
          raise ValueError(f"mismatched expert LoRA dimensions for {key}: expected (E={n_exp}, N={n_dim}, K={k_dim}), "
                           f"got A={a_t.shape}, B={b_t.shape}")
      a_cat = Tensor.cat(*[a_t.cast(dtypes.half) for a_t, _, _ in items], dim=1).contiguous()
      b_t_cat = Tensor.cat(*[b_t.transpose(1, 2).cast(dtypes.half) for _, b_t, _ in items], dim=1).contiguous()
      s_vals = [s_i for a_t, _, s_i in items for _ in range(int(a_t.shape[1]))]
    else:
      k_dim, n_dim = int(items[0][0].shape[1]), int(items[0][1].shape[0])
      for a_t, b_t, _ in items[1:]:
        if a_t.ndim != 2 or b_t.ndim != 2 or int(a_t.shape[1]) != k_dim or int(b_t.shape[0]) != n_dim:
          raise ValueError(f"mismatched LoRA dimensions for {key}: expected (N={n_dim}, K={k_dim}), got (N={b_t.shape[0]}, K={a_t.shape[1]})")
      a_cat = Tensor.cat(*[a_t.cast(dtypes.half) for a_t, _, _ in items], dim=0).contiguous()
      b_t_cat = Tensor.cat(*[b_t.T.cast(dtypes.half) for _, b_t, _ in items], dim=0).contiguous()
      s_vals = [s_i for a_t, _, s_i in items for _ in range(int(a_t.shape[0]))]
    s_cat = Tensor(s_vals, dtype=dtypes.float32, device=work_dev)

    t_shape = target_shapes.get(key) if target_shapes is not None else None
    if device_map is not None:
      if key not in device_map: raise KeyError(f"LoRA key {key!r} missing from device_map")
      dst = device_map[key]
      if t_shape is not None:
        if is_embd and int(a_cat.shape[0]) < t_shape[0]:
          a_cat = a_cat.pad(((0, t_shape[0] - int(a_cat.shape[0])), None)).contiguous()
        elif is_exp:
          if int(a_cat.shape[0]) < t_shape[0]:
            pad_e = t_shape[0] - int(a_cat.shape[0])
            a_cat = a_cat.pad(((0, pad_e), None, None)).contiguous()
            b_t_cat = b_t_cat.pad(((0, pad_e), None, None)).contiguous()
          if int(b_t_cat.shape[2]) < t_shape[1]:
            b_t_cat = b_t_cat.pad((None, None, (0, t_shape[1] - int(b_t_cat.shape[2])))).contiguous()
          if int(a_cat.shape[2]) < t_shape[2]:
            a_cat = a_cat.pad((None, None, (0, t_shape[2] - int(a_cat.shape[2])))).contiguous()
        elif not is_embd and int(b_t_cat.shape[1]) < t_shape[0]:
          b_t_cat = b_t_cat.pad((None, (0, t_shape[0] - int(b_t_cat.shape[1])))).contiguous()
      a_cat, b_t_cat, s_cat = a_cat.to(dst).contiguous(), b_t_cat.to(dst).contiguous(), s_cat.to(dst).contiguous()
      used_devs.append(dst)
    elif devices is not None and n_dev > 1:
      axis = (shard_map or {}).get(key)
      if is_embd:
        if axis == 0:
          v_cur = int(a_cat.shape[0])
          v_tgt = max(t_shape[0] if t_shape is not None else v_cur, round_up(v_cur, n_dev))
          if v_cur < v_tgt: a_cat = a_cat.pad(((0, v_tgt - v_cur), None)).contiguous()
          a_cat = a_cat.shard(devices, 0).contiguous()
          b_t_cat, s_cat = b_t_cat.shard(devices).contiguous(), s_cat.shard(devices).contiguous()
        elif axis is None:
          a_cat, b_t_cat, s_cat = a_cat.shard(devices).contiguous(), b_t_cat.shard(devices).contiguous(), s_cat.shard(devices).contiguous()
        else:
          raise ValueError(f"unsupported shard axis {axis} for token_embd.weight")
      elif is_exp:
        if axis in (None, 0):
          # For EP (axis==0) replicate the compact low-rank expert tables on each device and mask local experts in apply_expert_lora.
          e_cur = int(a_cat.shape[0])
          e_tgt = max(t_shape[0] if t_shape is not None else e_cur, round_up(e_cur, n_dev) if axis == 0 else e_cur)
          if e_cur < e_tgt:
            a_cat = a_cat.pad(((0, e_tgt - e_cur), None, None)).contiguous()
            b_t_cat = b_t_cat.pad(((0, e_tgt - e_cur), None, None)).contiguous()
          a_cat, b_t_cat, s_cat = a_cat.shard(devices).contiguous(), b_t_cat.shard(devices).contiguous(), s_cat.shard(devices).contiguous()
        elif axis == 1:
          n_cur = int(b_t_cat.shape[2])
          n_tgt = max(t_shape[1] if t_shape is not None else n_cur, round_up(n_cur, n_dev))
          if n_cur < n_tgt: b_t_cat = b_t_cat.pad((None, None, (0, n_tgt - n_cur))).contiguous()
          a_cat = a_cat.shard(devices).contiguous()
          b_t_cat = b_t_cat.shard(devices, 2).contiguous()
          s_cat = s_cat.shard(devices).contiguous()
        elif axis == 2:
          k_cur = int(a_cat.shape[2])
          k_tgt = max(t_shape[2] if t_shape is not None else k_cur, round_up(k_cur, n_dev))
          if k_cur < k_tgt: a_cat = a_cat.pad((None, None, (0, k_tgt - k_cur))).contiguous()
          a_cat = a_cat.shard(devices, 2).contiguous()
          b_t_cat = b_t_cat.shard(devices).contiguous()
          s_cat = s_cat.shard(devices).contiguous()
        else:
          raise ValueError(f"unsupported shard axis {axis} for expert LoRA key {key!r}")
      elif axis is None:
        a_cat, b_t_cat, s_cat = a_cat.shard(devices).contiguous(), b_t_cat.shard(devices).contiguous(), s_cat.shard(devices).contiguous()
      elif axis == 0:
        if head_interleave and (hi := head_interleave.get(key)):
          b_t_cat = _pad_interleave_lora(b_t_cat, n_dev, *hi)
        elif repeats and (rep := repeats.get(key)):
          r_tot, n_cur = int(b_t_cat.shape[0]), int(b_t_cat.shape[1])
          if n_dev % rep or n_cur % (n_dev // rep):
            raise ValueError(f"{key}: can't repeat LoRA B_t {b_t_cat.shape} {rep} times over {n_dev} devices")
          b_t_cat = b_t_cat.reshape(r_tot, n_dev // rep, -1).repeat_interleave(rep, 1).reshape(r_tot, n_cur * rep).contiguous()
        n_cur = int(b_t_cat.shape[1])
        n_tgt = max(t_shape[0] if t_shape is not None else n_cur, round_up(n_cur, n_dev))
        if n_cur < n_tgt: b_t_cat = b_t_cat.pad((None, (0, n_tgt - n_cur))).contiguous()
        a_cat = a_cat.shard(devices).contiguous()
        b_t_cat = b_t_cat.shard(devices, 1).contiguous()
        s_cat = s_cat.shard(devices).contiguous()
      elif axis == 1:
        if head_interleave and (hi := head_interleave.get(key)):
          a_cat = _pad_interleave_lora(a_cat, n_dev, *hi)
        k_cur = int(a_cat.shape[1])
        k_tgt = max(t_shape[1] if t_shape is not None else k_cur, round_up(k_cur, n_dev))
        if k_cur < k_tgt: a_cat = a_cat.pad((None, (0, k_tgt - k_cur))).contiguous()
        a_cat = a_cat.shard(devices, 1).contiguous()
        b_t_cat = b_t_cat.shard(devices).contiguous()
        s_cat = s_cat.shard(devices).contiguous()
      else:
        raise ValueError(f"unsupported shard axis {axis} for LoRA key {key!r}")
      used_devs.extend(devices)
    else:
      dst = devices[0] if devices else Device.canonicalize(Device.DEFAULT)
      if t_shape is not None:
        if is_embd and int(a_cat.shape[0]) < t_shape[0]:
          a_cat = a_cat.pad(((0, t_shape[0] - int(a_cat.shape[0])), None)).contiguous()
        elif is_exp:
          if int(a_cat.shape[0]) < t_shape[0]:
            pad_e = t_shape[0] - int(a_cat.shape[0])
            a_cat = a_cat.pad(((0, pad_e), None, None)).contiguous()
            b_t_cat = b_t_cat.pad(((0, pad_e), None, None)).contiguous()
          if int(b_t_cat.shape[2]) < t_shape[1]:
            b_t_cat = b_t_cat.pad((None, None, (0, t_shape[1] - int(b_t_cat.shape[2])))).contiguous()
          if int(a_cat.shape[2]) < t_shape[2]:
            a_cat = a_cat.pad((None, None, (0, t_shape[2] - int(a_cat.shape[2])))).contiguous()
        elif not is_embd and int(b_t_cat.shape[1]) < t_shape[0]:
          b_t_cat = b_t_cat.pad((None, (0, t_shape[0] - int(b_t_cat.shape[1])))).contiguous()
      a_cat, b_t_cat, s_cat = a_cat.to(dst).contiguous(), b_t_cat.to(dst).contiguous(), s_cat.to(dst).contiguous()
      used_devs.append(dst)

    lora_map[key] = (a_cat, b_t_cat, s_cat)
    to_realize.extend((a_cat, b_t_cat, s_cat))

  if to_realize:
    Tensor.realize(*to_realize)
    for d in dedup(used_devs): Device[d].allocator.free_cache()
  return lora_map

def apply_lora(x:Tensor, out:Tensor, lora:LoraTensors, *, reduce:bool=True) -> Tensor:
  """Adds rank-concatenated LoRA delta `((x @ A_cat.T) * s_cat) @ B_t_cat` to `out`."""
  A_cat, B_t_cat, s_cat = lora
  n_tok = int(prod(int(d) for d in x.max_shape[:-1]))
  x_in = x
  if int(x_in.shape[-1]) < int(A_cat.shape[1]):
    x_in = x_in.pad((None,) * (x_in.ndim - 1) + ((0, int(A_cat.shape[1]) - int(x_in.shape[-1])),))
  local_split = (not reduce and A_cat.uop.axis == 1 and x_in.uop.axis == x_in.ndim - 1
                 and isinstance(A_cat.device, tuple) and out.uop.axis == 0
                 and out.ndim == x_in.ndim + 1 and int(out.shape[0]) == len(A_cat.device))
  if local_split:
    ndev, r_tot = len(A_cat.device), int(A_cat.shape[0])
    k_loc = int(A_cat.shape[1]) // ndev
    x_sh = x_in.reshape(*x_in.shape[:-1], ndev, k_loc).permute(x_in.ndim - 1, *range(x_in.ndim - 1), x_in.ndim)
    a_sh = A_cat.reshape(r_tot, ndev, k_loc).permute(1, 2, 0).reshape(ndev, *([1] * (x_in.ndim - 2)), k_loc, r_tot)
    if n_tok >= 16:
      xh = x_sh if x_sh.dtype == dtypes.half else x_sh.half()
      h = xh.matmul(a_sh, dtype=dtypes.float32)
      delta = (h * s_cat).half().matmul(B_t_cat, dtype=dtypes.float32)
    else:
      xf = x_sh if x_sh.dtype == dtypes.float32 else x_sh.float()
      h = xf.matmul(a_sh.float(), dtype=dtypes.float32)
      delta = (h * s_cat).matmul(B_t_cat.float(), dtype=dtypes.float32)
  elif n_tok >= 16:
    xh = x_in if x_in.dtype == dtypes.half else x_in.half()
    h = xh.matmul(A_cat.T, dtype=dtypes.float32)
    if A_cat.uop.axis == 1 and reduce and h.uop.axis is not None: h = h.sum(h.uop.axis)
    delta = (h * s_cat).half().matmul(B_t_cat, dtype=dtypes.float32)
  else:
    xf = x_in if x_in.dtype == dtypes.float32 else x_in.float()
    h = xf.matmul(A_cat.float().T, dtype=dtypes.float32)
    if A_cat.uop.axis == 1 and reduce and h.uop.axis is not None: h = h.sum(h.uop.axis)
    delta = (h * s_cat).matmul(B_t_cat.float(), dtype=dtypes.float32)
  if int(delta.shape[-1]) > int(out.shape[-1]): delta = delta[..., :int(out.shape[-1])]
  return out + delta.cast(out.dtype)

def apply_embd_lora(t_in:Tensor, x0:Tensor, lora:LoraTensors) -> Tensor:
  """Adds rank-concatenated embedding LoRA delta `(A_cat[t_in] * s_cat) @ B_t_cat` to `x0`."""
  A_cat, B_t_cat, s_cat = lora
  t = t_in if t_in.device == A_cat.device else t_in.to(A_cat.device)
  if A_cat.uop.axis is None: h = A_cat[t].float()
  else: h = (Tensor.arange(A_cat.shape[0]).to(A_cat.device) == t.unsqueeze(-1)).unsqueeze(-1).where(A_cat, 0).sum(-2, dtype=dtypes.float32)
  delta = (h * s_cat).matmul(B_t_cat.float(), dtype=dtypes.float32)
  return x0 + delta.cast(x0.dtype)

def apply_expert_lora(sel:Tensor, x:Tensor, out:Tensor, lora:LoraTensors, *, probs:Tensor|None=None) -> Tensor:
  """Adds 3D MoE expert LoRA delta for selected experts `sel` to `out`.
  `A_cat: (E, r_tot, K)`, `B_t_cat: (E, r_tot, N)`, `s_cat: (r_tot,)`.
  When `probs` is provided and `out.shape[-2] == 1`, fuses the router-probability weighted sum across the top-k dim."""
  A_cat, B_t_cat, s_cat = lora
  sel_c = sel.clamp(0, int(A_cat.shape[0]) - 1)
  x_in = x
  if int(x_in.shape[-1]) < int(A_cat.shape[2]):
    x_in = x_in.pad((None,) * (x_in.ndim - 1) + ((0, int(A_cat.shape[2]) - int(x_in.shape[-1])),))
  x_f = x_in if x_in.dtype == dtypes.float32 else x_in.float()
  ep_local = (out.uop.axis == 0 and isinstance(A_cat.device, tuple)
              and out.ndim in (sel.ndim + 1, sel.ndim + 2) and int(out.shape[0]) == len(A_cat.device))
  a_sel = A_cat[sel_c].float()
  b_sel = B_t_cat[sel_c].float()
  if ep_local:
    ndev = len(A_cat.device)
    e_loc = int(A_cat.shape[0]) // ndev
    dev_off = (Tensor.arange(ndev, dtype=dtypes.int32) * e_loc).shard(A_cat.device, 0).reshape(ndev, *([1] * sel.ndim))
    sel_ep = sel_c.unsqueeze(0)
    valid = ((sel_ep >= dev_off) & (sel_ep < (dev_off + e_loc))).float()
    x_ep = x_f if (x_f.ndim == sel.ndim + 2 and int(x_f.shape[0]) == ndev) else x_f.unsqueeze(0)
    h = (x_ep.unsqueeze(-2) * a_sel.unsqueeze(0)).sum(-1)
    h = h * s_cat * valid.unsqueeze(-1)
    if probs is not None: h = h * probs.float().unsqueeze(0).unsqueeze(-1)
    h = h.contiguous()
    if probs is not None and int(out.shape[-2]) == 1:
      delta = (h.unsqueeze(-1) * b_sel.unsqueeze(0)).sum((-3, -2)).unsqueeze(-2)
    else:
      delta = (h.unsqueeze(-1) * b_sel.unsqueeze(0)).sum(-2)
  else:
    h = (x_f.unsqueeze(-2) * a_sel).sum(-1)
    if A_cat.uop.axis == 2 and h.uop.axis is not None: h = h.sum(h.uop.axis)
    h = h * s_cat
    if probs is not None: h = h * probs.float().unsqueeze(-1)
    h = h.contiguous()
    if probs is not None and int(out.shape[-2]) == 1:
      delta = (h.unsqueeze(-1) * b_sel).sum((-3, -2)).unsqueeze(-2)
    else:
      delta = (h.unsqueeze(-1) * b_sel).sum(-2)
  if ep_local and delta.ndim == out.ndim + 1 and int(delta.shape[1]) == 1: delta = delta.squeeze(1)
  if int(delta.shape[-1]) > int(out.shape[-1]): delta = delta[..., :int(out.shape[-1])]
  return out + delta.cast(out.dtype)
