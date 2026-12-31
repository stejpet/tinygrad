from __future__ import annotations
import base64, hashlib, io, math, pathlib, urllib.parse
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Sequence
import numpy as np
from tinygrad import Device, Tensor, TinyJit, UOp, dtypes
from tinygrad.helpers import prod, round_up
from tinygrad.llm import ops
from tinygrad.llm.gguf import ggml_data_to_tensor, gguf_load_devices, gguf_parse

@dataclass(frozen=True)
class VisionConfig:
  projector_type: str
  use_gelu: bool
  n_layers: int
  dim: int
  n_heads: int
  head_dim: int
  ffn_dim: int
  norm_eps: float
  patch_size: int
  spatial_merge_size: int
  projection_dim: int
  image_size: int
  image_mean: tuple[float, float, float]
  image_std: tuple[float, float, float]
  is_deepstack_layers: tuple[bool, ...]

  @property
  def align_size(self) -> int: return self.patch_size * self.spatial_merge_size

  @classmethod
  def from_kv(cls, kv:dict) -> VisionConfig:
    projector_type = str(kv.get("clip.projector_type", "qwen3vl_merger"))
    n_layers = int(kv["clip.vision.block_count"])
    dim = int(kv["clip.vision.embedding_length"])
    n_heads = int(kv["clip.vision.attention.head_count"])
    assert dim % n_heads == 0, f"vision dim {dim} not divisible by n_heads {n_heads}"
    mean = tuple(float(x) for x in kv.get("clip.vision.image_mean", (0.5, 0.5, 0.5)))
    std = tuple(float(x) for x in kv.get("clip.vision.image_std", (0.5, 0.5, 0.5)))
    ds = tuple(bool(x) for x in kv.get("clip.vision.is_deepstack_layers", [False] * n_layers))
    assert len(mean) == 3 and len(std) == 3
    return cls(
      projector_type=projector_type,
      use_gelu=bool(kv.get("clip.use_gelu", True)),
      n_layers=n_layers,
      dim=dim,
      n_heads=n_heads,
      head_dim=dim // n_heads,
      ffn_dim=int(kv["clip.vision.feed_forward_length"]),
      norm_eps=float(kv.get("clip.vision.attention.layer_norm_epsilon", 1e-6)),
      patch_size=int(kv["clip.vision.patch_size"]),
      spatial_merge_size=int(kv.get("clip.vision.spatial_merge_size", 2)),
      projection_dim=int(kv["clip.vision.projection_dim"]),
      image_size=int(kv.get("clip.vision.image_size", 768)),
      image_mean=(mean[0], mean[1], mean[2]),
      image_std=(std[0], std[1], std[2]),
      is_deepstack_layers=ds,
    )

def _decode_image_bytes(url_or_b64:str, allow_file:bool=False) -> bytes:
  if not isinstance(url_or_b64, str) or not url_or_b64.strip():
    raise ValueError("image source must be a non-empty string")
  s = url_or_b64.strip()
  low = s.lower()
  if low.startswith(("http://", "https://")):
    raise ValueError("remote image URLs (http/https) are disabled; send a base64 data: URL")
  if low.startswith("data:"):
    header, sep, payload = s.partition(",")
    if not sep: raise ValueError("invalid data: image URL (missing comma)")
    hlow = header.lower()
    if not hlow.startswith("data:image/"):
      raise ValueError(f"unsupported data URL MIME type: {header}")
    if ";base64" not in hlow:
      raise ValueError("data: image URL must be base64-encoded")
    try: return base64.b64decode(payload, validate=False)
    except Exception as e: raise ValueError(f"invalid base64 image data: {e}") from e
  if low.startswith("file://"):
    if not allow_file: raise ValueError("file:// image URLs are disabled")
    p = pathlib.Path(urllib.parse.unquote(urllib.parse.urlparse(s).path))
    return p.read_bytes()
  if allow_file:
    p = pathlib.Path(s)
    if p.is_file(): return p.read_bytes()
  raise ValueError("unsupported image URL; expected data:image/...;base64,...")

def decode_image_with_hash(url_or_b64:str, allow_file:bool=False):
  from PIL import Image, ImageOps
  raw = _decode_image_bytes(url_or_b64, allow_file=allow_file)
  sha = hashlib.sha256(raw).hexdigest()
  try:
    img = Image.open(io.BytesIO(raw))
    img = ImageOps.exif_transpose(img).convert("RGB")
  except Exception as e:
    raise ValueError(f"failed to decode image: {e}") from e
  return img, sha

def decode_image(url_or_b64:str, allow_file:bool=False):
  return decode_image_with_hash(url_or_b64, allow_file=allow_file)[0]

def smart_resize(w:int, h:int, min_tokens:int=1024, max_tokens:int=1120, align:int=32) -> tuple[int, int]:
  """Match llama.cpp's calc_size_preserved_ratio (Qwen2-VL / Qwen3-VL smart_resize)."""
  assert align > 0
  if w <= 0 or h <= 0: raise ValueError(f"invalid image size: {w}x{h}")
  min_pixels = min_tokens * align * align if min_tokens > 0 else 0
  max_pixels = max_tokens * align * align if max_tokens > 0 else 0
  def _round_f(x:float) -> int: return int(math.floor(x / align + 0.5)) * align
  def _ceil_f(x:float) -> int: return int(math.ceil(x / align)) * align
  def _floor_f(x:float) -> int: return int(math.floor(x / align)) * align
  w_bar = max(align, _round_f(float(w)))
  h_bar = max(align, _round_f(float(h)))
  if max_pixels > 0 and h_bar * w_bar > max_pixels:
    beta = math.sqrt((float(h) * float(w)) / float(max_pixels))
    h_bar = max(align, _floor_f(float(h) / beta))
    w_bar = max(align, _floor_f(float(w) / beta))
  elif min_pixels > 0 and h_bar * w_bar < min_pixels:
    beta = math.sqrt(float(min_pixels) / (float(h) * float(w)))
    h_bar = max(align, _ceil_f(float(h) * beta))
    w_bar = max(align, _ceil_f(float(w) * beta))
  return w_bar, h_bar

def preprocess_image(img, cfg:VisionConfig, min_tokens:int=1024, max_tokens:int=1120) -> tuple[np.ndarray, int, int]:
  """Bicubic resize, normalize, and 2x2-block patchify directly to (n_patches, 3*p*p) float16."""
  from PIL import Image
  if img.mode != "RGB": img = img.convert("RGB")
  w_bar, h_bar = smart_resize(img.width, img.height, min_tokens=min_tokens, max_tokens=max_tokens, align=cfg.align_size)
  if (img.width, img.height) != (w_bar, h_bar):
    img = img.resize((w_bar, h_bar), Image.Resampling.BICUBIC)
  arr = np.asarray(img, dtype=np.float32) / 255.0
  mean = np.array(cfg.image_mean, dtype=np.float32).reshape(1, 1, 3)
  std = np.array(cfg.image_std, dtype=np.float32).reshape(1, 1, 3)
  arr = ((arr - mean) / std).transpose(2, 0, 1)  # (3, H, W)
  p, m = cfg.patch_size, cfg.spatial_merge_size
  grid_h, grid_w = h_bar // p, w_bar // p
  arr = arr.reshape(3, grid_h // m, m, p, grid_w // m, m, p)
  patches = arr.transpose(1, 4, 2, 5, 0, 3, 6).reshape(grid_h * grid_w, 3 * p * p)
  return np.ascontiguousarray(patches, dtype=np.float16), grid_h, grid_w

def compute_vision_pos_emb(pos_w_np:np.ndarray, grid_h:int, grid_w:int, merge_size:int=2) -> np.ndarray:
  """Bilinear align_corners=True interpolation from (base, base, dim) to (grid_h, grid_w, dim) + 2x2 block reorder."""
  if pos_w_np.ndim == 2:
    base = int(round(math.sqrt(pos_w_np.shape[0])))
    assert base * base == pos_w_np.shape[0], f"position_embd rows {pos_w_np.shape[0]} is not a square"
    grid = pos_w_np.reshape(base, base, -1).astype(np.float32, copy=False)
  else:
    base = pos_w_np.shape[0]
    assert pos_w_np.shape[1] == base
    grid = pos_w_np.astype(np.float32, copy=False)
  if grid_h == base and grid_w == base:
    out = grid
  else:
    ys = np.linspace(0.0, float(base - 1), grid_h, dtype=np.float32) if grid_h > 1 else np.zeros(1, dtype=np.float32)
    xs = np.linspace(0.0, float(base - 1), grid_w, dtype=np.float32) if grid_w > 1 else np.zeros(1, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, base - 1)
    x1 = np.minimum(x0 + 1, base - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]
    out = ((1.0 - wy) * (1.0 - wx) * grid[y0[:, None], x0[None, :]] +
           (1.0 - wy) * wx * grid[y0[:, None], x1[None, :]] +
           wy * (1.0 - wx) * grid[y1[:, None], x0[None, :]] +
           wy * wx * grid[y1[:, None], x1[None, :]])
  m = merge_size
  out = out.reshape(grid_h // m, m, grid_w // m, m, -1).transpose(0, 2, 1, 3, 4).reshape(grid_h * grid_w, -1)
  return np.ascontiguousarray(out, dtype=np.float32)

def compute_vision_rope(grid_h:int, grid_w:int, d_head:int=72, theta:float=10000.0, merge_size:int=2) -> tuple[np.ndarray, np.ndarray]:
  """Exact GGML_ROPE_TYPE_VISION: n_dims=d_head//2, inv_freq=theta**(-arange(q)/q), y in [0..q), x in [q..2q)."""
  assert d_head % 4 == 0
  half = d_head // 2
  quarter = half // 2
  inv_freq = (theta ** (-np.arange(quarter, dtype=np.float64) / float(quarter))).astype(np.float64)
  m = merge_size
  ys = np.arange(grid_h, dtype=np.float64).reshape(grid_h // m, m, 1, 1)
  xs = np.arange(grid_w, dtype=np.float64).reshape(1, 1, grid_w // m, m)
  pos_y = np.broadcast_to(ys, (grid_h // m, m, grid_w // m, m)).transpose(0, 2, 1, 3).reshape(-1)
  pos_x = np.broadcast_to(xs, (grid_h // m, m, grid_w // m, m)).transpose(0, 2, 1, 3).reshape(-1)
  ang = np.concatenate([pos_y[:, None] * inv_freq[None, :], pos_x[:, None] * inv_freq[None, :]], axis=-1)
  return np.ascontiguousarray(np.cos(ang), dtype=np.float32), np.ascontiguousarray(np.sin(ang), dtype=np.float32)

def compute_mrope_table(total_len:int, image_spans:Sequence[tuple[int, int, int]], rope_dim:int=64,
                        sections:Sequence[int]=(11, 11, 10), theta:float=1e7) -> np.ndarray:
  """Exact interleaved 3D IMRoPE (t, h, w) frequency table matching ggml_mrope_cache_init.
  image_spans: sequence of (tok_offset, ny, nx) where each image occupies ny*nx tokens and advances logical pos by max(nx, ny).
  Returns float32 array of shape (total_len, rope_dim) formatted as [cos(0..half-1), sin(0..half-1)].
  """
  assert rope_dim % 2 == 0 and total_len >= 0
  half = rope_dim // 2
  pos_t = np.empty(total_len, dtype=np.int64)
  pos_h = np.empty(total_len, dtype=np.int64)
  pos_w = np.empty(total_len, dtype=np.int64)
  spans = sorted(image_spans, key=lambda s: s[0])
  cur_tok, cur_p = 0, 0
  for off, ny, nx in spans:
    n_img = ny * nx
    if off > cur_tok:
      end = min(off, total_len)
      n = end - cur_tok
      ps = np.arange(cur_p, cur_p + n, dtype=np.int64)
      pos_t[cur_tok:end] = ps; pos_h[cur_tok:end] = ps; pos_w[cur_tok:end] = ps
      cur_p += n; cur_tok = end
    if cur_tok >= total_len: break
    end_img = min(off + n_img, total_len)
    cnt = end_img - cur_tok
    idx = np.arange(cnt, dtype=np.int64)
    pos_t[cur_tok:end_img] = cur_p
    pos_h[cur_tok:end_img] = cur_p + (idx // nx)
    pos_w[cur_tok:end_img] = cur_p + (idx % nx)
    cur_p += max(nx, ny)
    cur_tok = end_img
  if cur_tok < total_len:
    n = total_len - cur_tok
    ps = np.arange(cur_p, cur_p + n, dtype=np.int64)
    pos_t[cur_tok:] = ps; pos_h[cur_tok:] = ps; pos_w[cur_tok:] = ps
  inv_freq = 1.0 / (theta ** (np.arange(0, rope_dim, 2, dtype=np.float64) / float(rope_dim)))
  s_t, s_h, s_w = int(sections[0]), int(sections[1]), int(sections[2])
  pos_mat = np.empty((total_len, half), dtype=np.float64)
  for k in range(half):
    if k % 3 == 1 and k < 3 * s_h: pos_mat[:, k] = pos_h
    elif k % 3 == 2 and k < 3 * s_w: pos_mat[:, k] = pos_w
    elif k % 3 == 0 and k < 3 * s_t: pos_mat[:, k] = pos_t
    else: pos_mat[:, k] = pos_t
  ang = pos_mat * inv_freq[None, :]
  return np.ascontiguousarray(np.concatenate([np.cos(ang), np.sin(ang)], axis=-1), dtype=np.float32)

def compute_rope_1d_slice(start:int, end:int, rope_dim:int=64, theta:float=1e7) -> np.ndarray:
  """Exact 1D RoPE frequency rows [start, end) matching compute_mrope_table(..., image_spans=())."""
  assert rope_dim % 2 == 0 and end >= start
  if end <= start: return np.empty((0, rope_dim), dtype=np.float32)
  pos = np.arange(start, end, dtype=np.float64)[:, None]
  inv_freq = 1.0 / (theta ** (np.arange(0, rope_dim, 2, dtype=np.float64) / float(rope_dim)))
  ang = pos * inv_freq[None, :]
  return np.ascontiguousarray(np.concatenate([np.cos(ang), np.sin(ang)], axis=-1), dtype=np.float32)

def mrope_delta(image_spans:Sequence[tuple[int, int, int]]) -> int:
  return sum(ny * nx - max(nx, ny) for _, ny, nx in image_spans)

class Qwen3VLVisionEncoder:
  BUCKETS: tuple[int, ...] = (256, 512, 1024, 2048, 4096, 4608, 8192)
  CACHE_SIZE: int = 8

  def __init__(self, cfg:VisionConfig, weights:dict[str, Tensor], pos_emb_np:np.ndarray,
               device:str, min_tokens:int=1024, max_tokens:int=1120,
               gfx900_kernels:tuple[Callable, Callable]|None=None):
    if cfg.projector_type != "qwen3vl_merger":
      raise NotImplementedError(f"unsupported clip.projector_type: {cfg.projector_type}")
    if any(cfg.is_deepstack_layers):
      raise NotImplementedError("deepstack vision layers are not supported yet")
    self.cfg = cfg
    self.device = Device.canonicalize(device)
    self.min_tokens = min_tokens
    self.max_tokens = max_tokens
    self.pos_emb_np = np.ascontiguousarray(pos_emb_np, dtype=np.float32)
    self.ffn_pad = round_up(cfg.ffn_dim, 64)
    self._gfx900_kernels = gfx900_kernels
    tgt = ops.amd_target(self.device)
    self.use_gfx900 = (gfx900_kernels is not None and tgt == (9, 0, 0) and cfg.dim % 64 == 0 and cfg.head_dim % 8 == 0
                       and cfg.projection_dim % 64 == 0 and (3 * cfg.patch_size * cfg.patch_size) % 32 == 0)
    self.w = weights
    self._w_u16: dict[str, Tensor] = {}
    if self.use_gfx900:
      for k, t in self.w.items():
        if t.ndim == 2 and t.dtype == dtypes.half:
          self._w_u16[k] = t.bitcast(dtypes.uint16).contiguous()
      if self._w_u16: Tensor.realize(*self._w_u16.values())
    self._jits: dict[int, TinyJit] = {}
    self._cache: OrderedDict[tuple[str, int, int], tuple[Tensor, int, int]] = OrderedDict()

  @classmethod
  def from_gguf(cls, path:str|pathlib.Path, device:str|None=None,
                min_tokens:int=1024, max_tokens:int=1120,
                gfx900_kernels:tuple[Callable, Callable]|None=None) -> Qwen3VLVisionEncoder:
    dev = Device.canonicalize(device or Device.DEFAULT)
    kv, entries = gguf_parse(path)
    cfg = VisionConfig.from_kv(kv)
    if cfg.projector_type != "qwen3vl_merger":
      raise NotImplementedError(f"unsupported clip.projector_type: {cfg.projector_type}")
    if any(cfg.is_deepstack_layers):
      raise NotImplementedError("deepstack vision layers are not supported yet")

    # Keep position embeddings on CPU as float32 numpy for fast align_corners bilinear resize
    pos_data, pos_shape, pos_typ = entries["v.position_embd.weight"]
    pos_t = ggml_data_to_tensor(pos_data.to("CPU").flatten(), prod(pos_shape), pos_typ).reshape(pos_shape)
    pos_emb_np = (pos_t.cast(dtypes.float32) if pos_t.dtype != dtypes.float32 else pos_t).contiguous().numpy()

    # Coalesce and batch-load all device weights in one pass (avoids hundreds of uncoalesced DISK reads).
    dev_entries = {k: v for k, v in entries.items() if k != "v.position_embd.weight"}
    loaded_dev = gguf_load_devices(dev_entries, {k: dev for k in dev_entries})

    def _load_on(name:str, target_dev:str, dt:dtypes.DType|None=None) -> Tensor:
      t = loaded_dev[name]
      if dt is not None and t.dtype != dt: t = t.cast(dt)
      return t.contiguous()

    weights: dict[str, Tensor] = {}
    # Fold temporal patch weights w0 + w1 -> (dim, 3*p*p) F16
    w0 = _load_on("v.patch_embd.weight", dev)
    if "v.patch_embd.weight.1" in entries:
      w1 = _load_on("v.patch_embd.weight.1", dev)
      w_patch = (w0.float() + w1.float()).cast(dtypes.half).reshape(cfg.dim, -1).contiguous()
    else:
      w_patch = w0.cast(dtypes.half).reshape(cfg.dim, -1).contiguous()
    weights["w_patch"] = w_patch
    weights["b_patch"] = _load_on("v.patch_embd.bias", dev, dtypes.float32)

    ffn_pad = round_up(cfg.ffn_dim, 64)
    pad_f = ffn_pad - cfg.ffn_dim
    for i in range(cfg.n_layers):
      p = f"v.blk.{i}."
      weights[p+"ln1.weight"] = _load_on(p+"ln1.weight", dev, dtypes.float32)
      weights[p+"ln1.bias"] = _load_on(p+"ln1.bias", dev, dtypes.float32)
      weights[p+"attn_qkv.weight"] = _load_on(p+"attn_qkv.weight", dev, dtypes.half)
      weights[p+"attn_qkv.bias"] = _load_on(p+"attn_qkv.bias", dev, dtypes.float32)
      weights[p+"attn_out.weight"] = _load_on(p+"attn_out.weight", dev, dtypes.half)
      weights[p+"attn_out.bias"] = _load_on(p+"attn_out.bias", dev, dtypes.float32)
      weights[p+"ln2.weight"] = _load_on(p+"ln2.weight", dev, dtypes.float32)
      weights[p+"ln2.bias"] = _load_on(p+"ln2.bias", dev, dtypes.float32)
      fu_w = _load_on(p+"ffn_up.weight", dev, dtypes.half)
      fu_b = _load_on(p+"ffn_up.bias", dev, dtypes.float32)
      fd_w = _load_on(p+"ffn_down.weight", dev, dtypes.half)
      if pad_f > 0:
        fu_w = fu_w.pad(((0, pad_f), (0, 0))).contiguous()
        fu_b = fu_b.pad(((0, pad_f),)).contiguous()
        fd_w = fd_w.pad(((0, 0), (0, pad_f))).contiguous()
      weights[p+"ffn_up.weight"] = fu_w
      weights[p+"ffn_up.bias"] = fu_b
      weights[p+"ffn_down.weight"] = fd_w
      weights[p+"ffn_down.bias"] = _load_on(p+"ffn_down.bias", dev, dtypes.float32)

    weights["v.post_ln.weight"] = _load_on("v.post_ln.weight", dev, dtypes.float32)
    weights["v.post_ln.bias"] = _load_on("v.post_ln.bias", dev, dtypes.float32)
    weights["mm.0.weight"] = _load_on("mm.0.weight", dev, dtypes.half)
    weights["mm.0.bias"] = _load_on("mm.0.bias", dev, dtypes.float32)
    weights["mm.2.weight"] = _load_on("mm.2.weight", dev, dtypes.half)
    weights["mm.2.bias"] = _load_on("mm.2.bias", dev, dtypes.float32)
    Tensor.realize(*weights.values())
    return cls(cfg, weights, pos_emb_np, device=dev, min_tokens=min_tokens, max_tokens=max_tokens, gfx900_kernels=gfx900_kernels)

  def _ln(self, x:Tensor, w:Tensor, b:Tensor) -> Tensor:
    return x.float().layernorm(eps=self.cfg.norm_eps) * w + b

  def _act(self, x:Tensor) -> Tensor:
    return x.gelu() if self.cfg.use_gelu else x.quick_gelu()

  def _lin_g9(self, key:str, x:Tensor, valid_m:int|UOp, *, x_is_u16_f16:bool=False) -> Tensor:
    assert self._gfx900_kernels is not None
    gemm_fn = self._gfx900_kernels[0]
    w_u16 = self._w_u16[key]
    N, K_in = int(w_u16.shape[0]), int(w_u16.shape[1])
    M_pad = int(x.shape[1])
    if x_is_u16_f16:
      x_dt, x_arg = dtypes.half, x.contiguous()
    elif x.dtype == dtypes.half:
      x_dt, x_arg = dtypes.half, x.bitcast(dtypes.uint16).contiguous()
    else:
      x_dt, x_arg = dtypes.float32, x.float().contiguous()
    k_g = gemm_fn(M_pad, N, K_in, dtypes.half, x_dt, dtypes.float32)
    return ops.run_uop(k_g, (UOp.alloc((1, M_pad, N), dtypes.float32, device=self.device),), w_u16, x_arg, valid_m)[0]

  def _forward_gfx900_bucket(self, P_pad:int, patches_f16:Tensor, pos_emb:Tensor,
                             cos:Tensor, sin:Tensor, valid_p:int|UOp, valid_m:int|UOp) -> Tensor:
    assert self._gfx900_kernels is not None
    vit_fa_fn = self._gfx900_kernels[1]
    c = self.cfg
    H, D_h, D = c.n_heads, c.head_dim, c.dim
    half_r = D_h // 2
    x = self._lin_g9("w_patch", patches_f16, valid_p) + self.w["b_patch"] + pos_emb
    k_fa = vit_fa_fn(H, D_h, P_pad, out_dt=dtypes.half)
    for i in range(c.n_layers):
      p = f"v.blk.{i}."
      xn = self._ln(x, self.w[p+"ln1.weight"], self.w[p+"ln1.bias"])
      qkv = self._lin_g9(p+"attn_qkv.weight", xn, valid_p) + self.w[p+"attn_qkv.bias"]
      q, k, v = qkv.chunk(3, dim=-1)
      q = q.reshape(1, P_pad, H, D_h).transpose(1, 2)
      k = k.reshape(1, P_pad, H, D_h).transpose(1, 2)
      v = v.reshape(1, P_pad, H, D_h).transpose(1, 2)
      q0, q1 = q[..., :half_r], q[..., half_r:]
      k0, k1 = k[..., :half_r], k[..., half_r:]
      q = (q0 * cos - q1 * sin).cat(q0 * sin + q1 * cos, dim=-1)
      k = (k0 * cos - k1 * sin).cat(k0 * sin + k1 * cos, dim=-1)
      q_u16 = q.cast(dtypes.half).bitcast(dtypes.uint16).contiguous()
      k_u16 = k.cast(dtypes.half).bitcast(dtypes.uint16).contiguous()
      v_u16 = v.cast(dtypes.half).bitcast(dtypes.uint16).contiguous()
      (attn_u16,) = ops.run_uop(k_fa, (UOp.alloc((1, P_pad, D), dtypes.uint16, device=self.device),), q_u16, k_u16, v_u16, valid_p)
      x = x + self._lin_g9(p+"attn_out.weight", attn_u16, valid_p, x_is_u16_f16=True) + self.w[p+"attn_out.bias"]
      xn2 = self._ln(x, self.w[p+"ln2.weight"], self.w[p+"ln2.bias"])
      ff = self._act(self._lin_g9(p+"ffn_up.weight", xn2, valid_p) + self.w[p+"ffn_up.bias"])
      x = x + self._lin_g9(p+"ffn_down.weight", ff, valid_p) + self.w[p+"ffn_down.bias"]
    x = self._ln(x, self.w["v.post_ln.weight"], self.w["v.post_ln.bias"])
    m2 = c.spatial_merge_size * c.spatial_merge_size
    xm = x.reshape(1, P_pad // m2, D * m2)
    h = self._act(self._lin_g9("mm.0.weight", xm, valid_m) + self.w["mm.0.bias"])
    return (self._lin_g9("mm.2.weight", h, valid_m) + self.w["mm.2.bias"]).contiguous()

  def _get_jit(self, P_pad:int) -> TinyJit:
    if P_pad not in self._jits:
      def _fn(patches_f16:Tensor, pos_emb:Tensor, cos:Tensor, sin:Tensor, valid_p:int|UOp, valid_m:int|UOp) -> Tensor:
        return self._forward_gfx900_bucket(P_pad, patches_f16, pos_emb, cos, sin, valid_p, valid_m)
      self._jits[P_pad] = TinyJit(_fn)
    return self._jits[P_pad]

  def _forward_standard(self, patches_f16:Tensor, pos_emb:Tensor, cos:Tensor, sin:Tensor, valid_p:int) -> Tensor:
    c = self.cfg
    H, D_h, D = c.n_heads, c.head_dim, c.dim
    P = int(patches_f16.shape[1])
    half_r = D_h // 2
    attn_mask: Tensor|None = None
    if valid_p < P:
      k_idx = Tensor.arange(P, device=self.device).reshape(1, 1, 1, P)
      attn_mask = (k_idx < valid_p).where(0.0, -math.inf).float()
    x = patches_f16.float().linear(self.w["w_patch"].float().transpose(), self.w["b_patch"]) + pos_emb
    for i in range(c.n_layers):
      p = f"v.blk.{i}."
      xn = self._ln(x, self.w[p+"ln1.weight"], self.w[p+"ln1.bias"])
      qkv = xn.linear(self.w[p+"attn_qkv.weight"].float().transpose(), self.w[p+"attn_qkv.bias"])
      q, k, v = qkv.chunk(3, dim=-1)
      q = q.reshape(1, P, H, D_h).transpose(1, 2)
      k = k.reshape(1, P, H, D_h).transpose(1, 2)
      v = v.reshape(1, P, H, D_h).transpose(1, 2)
      q0, q1 = q[..., :half_r], q[..., half_r:]
      k0, k1 = k[..., :half_r], k[..., half_r:]
      q = (q0 * cos - q1 * sin).cat(q0 * sin + q1 * cos, dim=-1)
      k = (k0 * cos - k1 * sin).cat(k0 * sin + k1 * cos, dim=-1)
      attn = q.scaled_dot_product_attention(k, v, attn_mask=attn_mask)
      attn = attn.transpose(1, 2).reshape(1, P, D)
      x = x + attn.linear(self.w[p+"attn_out.weight"].float().transpose(), self.w[p+"attn_out.bias"])
      xn2 = self._ln(x, self.w[p+"ln2.weight"], self.w[p+"ln2.bias"])
      ff = self._act(xn2.linear(self.w[p+"ffn_up.weight"].float().transpose(), self.w[p+"ffn_up.bias"]))
      x = x + ff.linear(self.w[p+"ffn_down.weight"].float().transpose(), self.w[p+"ffn_down.bias"])
    x = self._ln(x, self.w["v.post_ln.weight"], self.w["v.post_ln.bias"])
    m2 = c.spatial_merge_size * c.spatial_merge_size
    xm = x.reshape(1, P // m2, D * m2)
    h = self._act(xm.linear(self.w["mm.0.weight"].float().transpose(), self.w["mm.0.bias"]))
    return h.linear(self.w["mm.2.weight"].float().transpose(), self.w["mm.2.bias"]).contiguous()

  def _pick_bucket(self, n_patches:int) -> int:
    for b in self.BUCKETS:
      if b >= n_patches: return b
    return round_up(n_patches, 256)

  def encode_preprocessed(self, patches:np.ndarray, grid_h:int, grid_w:int,
                          sha:str|None=None, *, min_tokens:int|None=None, max_tokens:int|None=None) -> tuple[Tensor, int, int]:
    m = self.cfg.spatial_merge_size
    ny, nx = grid_h // m, grid_w // m
    n_patches, n_merged = grid_h * grid_w, ny * nx
    mt = self.min_tokens if min_tokens is None else min_tokens
    xt = self.max_tokens if max_tokens is None else max_tokens
    cache_key = (sha, mt, xt) if sha is not None else None
    if cache_key is not None and cache_key in self._cache:
      self._cache.move_to_end(cache_key)
      return self._cache[cache_key]

    pos_np = compute_vision_pos_emb(self.pos_emb_np, grid_h, grid_w, merge_size=m)
    cos_np, sin_np = compute_vision_rope(grid_h, grid_w, d_head=self.cfg.head_dim, merge_size=m)

    if self.use_gfx900:
      P_pad = self._pick_bucket(n_patches)
      pad_p = P_pad - n_patches
      if pad_p > 0:
        patches_b = np.pad(patches, ((0, pad_p), (0, 0)), mode="constant")
        pos_b = np.pad(pos_np, ((0, pad_p), (0, 0)), mode="constant")
        cos_b = np.pad(cos_np, ((0, pad_p), (0, 0)), mode="constant", constant_values=1.0)
        sin_b = np.pad(sin_np, ((0, pad_p), (0, 0)), mode="constant", constant_values=0.0)
      else:
        patches_b, pos_b, cos_b, sin_b = patches, pos_np, cos_np, sin_np
      t_patches = Tensor(patches_b[None, :, :], dtype=dtypes.half, device=self.device).realize()
      t_pos = Tensor(pos_b[None, :, :], dtype=dtypes.float32, device=self.device).realize()
      t_cos = Tensor(cos_b[None, None, :, :], dtype=dtypes.float32, device=self.device).realize()
      t_sin = Tensor(sin_b[None, None, :, :], dtype=dtypes.float32, device=self.device).realize()
      vp = UOp.variable("valid_patches", 1, P_pad).bind(n_patches)
      vm = UOp.variable("valid_merged", 1, P_pad // (m * m)).bind(n_merged)
      out_pad = self._get_jit(P_pad)(t_patches, t_pos, t_cos, t_sin, vp, vm)
      emb = (out_pad[:, :n_merged, :].contiguous() if n_merged < int(out_pad.shape[1]) else out_pad.clone()).realize()
    else:
      t_patches = Tensor(patches[None, :, :], dtype=dtypes.half, device=self.device)
      t_pos = Tensor(pos_np[None, :, :], dtype=dtypes.float32, device=self.device)
      t_cos = Tensor(cos_np[None, None, :, :], dtype=dtypes.float32, device=self.device)
      t_sin = Tensor(sin_np[None, None, :, :], dtype=dtypes.float32, device=self.device)
      emb = self._forward_standard(t_patches, t_pos, t_cos, t_sin, n_patches).realize()

    res = (emb, ny, nx)
    if cache_key is not None:
      self._cache[cache_key] = res
      self._cache.move_to_end(cache_key)
      while len(self._cache) > self.CACHE_SIZE: self._cache.popitem(last=False)
    return res

  def encode(self, img_or_url, *, min_tokens:int|None=None, max_tokens:int|None=None,
             allow_file:bool=False) -> tuple[Tensor, int, int, str]:
    mt = self.min_tokens if min_tokens is None else min_tokens
    xt = self.max_tokens if max_tokens is None else max_tokens
    if isinstance(img_or_url, str):
      img, sha = decode_image_with_hash(img_or_url, allow_file=allow_file)
    else:
      img = img_or_url.convert("RGB") if img_or_url.mode != "RGB" else img_or_url
      sha = hashlib.sha256(img.tobytes() + f"|{img.width}x{img.height}".encode()).hexdigest()
    patches, gh, gw = preprocess_image(img, self.cfg, min_tokens=mt, max_tokens=xt)
    emb, ny, nx = self.encode_preprocessed(patches, gh, gw, sha=sha, min_tokens=mt, max_tokens=xt)
    return emb, ny, nx, sha
