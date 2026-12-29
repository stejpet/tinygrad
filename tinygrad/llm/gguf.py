import concurrent.futures, contextlib, ctypes, functools, gc, io, mmap, os, pathlib, re, struct, threading
from typing import Any, Callable, Callable

from tinygrad.tensor import Tensor
from tinygrad.device import Buffer, Device
from tinygrad.dtype import dtypes
from tinygrad.helpers import dedup, getenv, prod, round_up
from tinygrad.nn.state import TensorIO
from tinygrad.uop.ops import Ops, UOp

# ggml packs each iq grid entry as N bytes (N=4 for uint32 grids, N=8 for uint64 grids) in a single word. See ggml-common.h.
def _ggml_iq_grid(device: str|tuple[str, ...]|None, grid: tuple[int, ...], grid_shape: tuple[int, int]) -> Tensor:
  # Use 32-bit words for devices without uint64; keep word columns separate to avoid doubling the constant lookup depth.
  words = [Tensor.const(tuple((v >> shift) & 0xffffffff for v in grid), dtypes.uint32) for shift in range(0, 8*grid_shape[1], 32)]
  return Tensor.stack(*words, dim=1).to(device, force=True).bitcast(dtypes.uint8).float().reshape(grid_shape)

def _ggml_iq_signs(device: str|tuple[str, ...]|None) -> Tensor:
  return Tensor.const(tuple(i | (0x80 if i.bit_count() % 2 else 0) for i in range(128)), dtypes.uint8).to(device, force=True)

# native types {ggml_type: dtype}
_GGML_NATIVE = {0: dtypes.float32, 1: dtypes.float16, 24: dtypes.int8, 25: dtypes.int16,
                26: dtypes.int32, 27: dtypes.int64, 28: dtypes.float64, 30: dtypes.bfloat16}

# quant types {ggml_type: (number of elements, number of bytes)}
_GGML_QUANT = {2:(32,18), 3:(32,20), 6:(32,22), 7:(32,24), 8:(32,34),
               10:(256,84), 11:(256,110), 12:(256,144), 13:(256,176), 14:(256,210),
               16:(256,66), 17:(256,74), 18:(256,98), 19:(256,50), 20:(32,18), 21:(256,110), 22:(256,82), 23:(256,136),
               29:(256,56), 39:(32,17), 40:(64,36), 41:(128,18)}

def ggml_data_to_tensor(t: Tensor, n: int, ggml_type: int) -> Tensor:
  """
  Converts ggml tensor data to a tinygrad tensor.

  Supported native types: float32 (id: 0), float16 (id: 1), int8 (id: 24),
  int16 (id: 25), int32 (id: 26), int64 (id: 27), float64 (id: 28), bfloat16 (id: 30)
  Supported quantized types: Q4_0 (id: 2), Q4_1 (id: 3), Q5_0 (id: 6),
  Q5_1 (id: 7), Q8_0 (id: 8), Q2_K (id: 10), Q3_K (id: 11), Q4_K (id: 12), Q5_K (id: 13),
  Q6_K (id: 14), IQ2_XXS (id: 16), IQ2_XS (id: 17), IQ3_XXS (id: 18), IQ1_S (id: 19),
  IQ4_NL (id: 20), IQ3_S (id: 21), IQ2_S (id: 22), IQ4_XS (id: 23), IQ1_M (id: 29), MXFP4 (id: 39), NVFP4 (id: 40), Q1_0 (id: 41)
  """
  # https://github.com/ggerganov/ggml/blob/323951f1bdcdfbd5b5ff3a9a7c3770e63b1a560e/include/ggml.h#L356

  if (dtype := _GGML_NATIVE.get(ggml_type)) is not None:
    return t[:dtype.itemsize * n].contiguous().bitcast(dtype)

  def q_to_uint8(t: Tensor, b: int) -> Tensor:
    # TODO: rewrite with arange?
    shifts, bitmask = Tensor.const(tuple(i*b for i in range(8//b)), t.dtype), 0xff >> (8 - b)
    return (t.unsqueeze(-1) >> shifts).bitwise_and(bitmask).transpose(-1, -2).flatten(-2)

  if (nelements_nbytes := _GGML_QUANT.get(ggml_type)) is not None:
    from tinygrad.runtime.autogen import ggml_common as _ggml
    blocks = t[:(n//nelements_nbytes[0])*nelements_nbytes[1]].reshape((-1, nelements_nbytes[1])).contiguous()
    if ggml_type == 2: return (q_to_uint8(blocks[:,2:], 4).bitcast(dtypes.int8) - 8) * blocks[:,:2].bitcast(dtypes.float16).cast(dtypes.float32)
    if ggml_type == 3:
      d, m = (blocks[:,s:s+2].bitcast(dtypes.float16).cast(dtypes.float32) for s in [ 0, 2 ])
      return q_to_uint8(blocks[:,4:], 4).bitcast(dtypes.int8) * d + m
    if ggml_type in (6, 7):
      d = blocks[:,:2].bitcast(dtypes.float16).cast(dtypes.float32)
      qh_off = 2 if ggml_type == 6 else 4
      qh = q_to_uint8(blocks[:,qh_off:qh_off+4], 1).reshape((-1, 8, 4)).transpose(-1, -2).flatten(-2).bitcast(dtypes.int8)
      q = q_to_uint8(blocks[:,qh_off+4:], 4).bitcast(dtypes.int8) + qh * 16
      return q * d + (blocks[:,2:4].bitcast(dtypes.float16).cast(dtypes.float32) if ggml_type == 7 else -16 * d)
    if ggml_type == 8: return blocks[:,:2].bitcast(dtypes.float16).cast(dtypes.float32) * blocks[:,2:].bitcast(dtypes.int8)
    # Q2_K: 256 elements per 84-byte block (scales:16, qs:64, d:2, dmin:2)
    if ggml_type == 10:
      d, dmin = (blocks[:,i:i+2].bitcast(dtypes.float16).cast(dtypes.float32).unsqueeze(-1) for i in [80, 82])
      sc = blocks[:, :16]
      q = q_to_uint8(blocks[:, 16:80].reshape((-1, 2, 32)), 2).reshape((-1, 16, 16))
      return (d * sc.bitwise_and(0xF).unsqueeze(-1) * q - dmin * sc.rshift(4).unsqueeze(-1)).flatten(-2)
    # Q3_K: 256 elements per 110-byte block (hmask:32, qs:64, scales:12, d:2)
    if ggml_type == 11:
      d = blocks[:,-2:].bitcast(dtypes.float16).cast(dtypes.float32).unsqueeze(-1)
      sc = q_to_uint8(blocks[:,96:104], 4).bitwise_or(q_to_uint8(blocks[:,104:108], 2).lshift(4)).bitcast(dtypes.int8) - 32
      q = q_to_uint8(blocks[:,32:96].reshape((-1, 2, 32)), 2).reshape((-1, 16, 16))
      qh = q_to_uint8(blocks[:,:32], 1).reshape((-1, 16, 16))
      return (d * sc.unsqueeze(-1) * (q.bitcast(dtypes.int8) - qh.bitwise_xor(1).lshift(2).bitcast(dtypes.int8))).flatten(-2)
     # Q4_K: 256 elements per 144-byte block (d:2, dmin:2, scales:12, qs:128)
     # Q5_K: 256 elements per 176-byte block (d:2, dmin:2, scales:12, qh:32, qs:128)
    if ggml_type in (12, 13):
      d, dmin = (blocks[:,i:i+2].bitcast(dtypes.float16).cast(dtypes.float32).unsqueeze(-1) for i in [0, 2])
      s = blocks[:,4:16]  # 12 bytes: 6-bit scales[0-3], 6-bit mins[0-3], high bits[4-7]
      sc = s[:,0:4].bitwise_and(63).cat(s[:,8:12].bitwise_and(0xF).bitwise_or(s[:,0:4].rshift(6).lshift(4)), dim=-1)
      mn = s[:,4:8].bitwise_and(63).cat(s[:,8:12].rshift(4).bitwise_or(s[:,4:8].rshift(6).lshift(4)), dim=-1)
      qs_off = 48 if ggml_type == 13 else 16
      q = Tensor.stack((qs:=blocks[:,qs_off:qs_off+128].reshape(-1,4,32)).bitwise_and(0xF), qs.rshift(4), dim=2).reshape(-1,8,32)
      if ggml_type == 13: q = q + q_to_uint8(blocks[:,16:48], 1).reshape(-1, 8, 32) * 16
      return (d * sc.unsqueeze(-1) * q - dmin * mn.unsqueeze(-1)).flatten(-2)
    if ggml_type == 14:
      xl, xh = q_to_uint8(blocks[:,:128].reshape((-1, 2, 64)), 4), q_to_uint8(blocks[:,128:192].reshape((-1, 2, 32)), 2).lshift(4)
      scales = blocks[:,192:208].bitcast(dtypes.int8).unsqueeze(-1).expand((-1, 16, 16)).reshape((-1, 256))
      d = blocks[:,-2:].bitcast(dtypes.float16).cast(dtypes.float32)
      return d * (xl.bitwise_or(xh).bitcast(dtypes.int8) - 32).flatten(-2) * scales
    if ggml_type == 18:
      d = blocks[:, :2].bitcast(dtypes.float16).cast(dtypes.float32).reshape((-1, 1, 1, 1))
      scale_words = blocks[:, 66:98].bitcast(dtypes.uint32)
      db = d * (scale_words.rshift(28).cast(dtypes.float32) + 0.5).reshape((-1, 8, 1, 1)) * 0.5
      sign_idx = scale_words.unsqueeze(-1).rshift(Tensor.const((0, 7, 14, 21), dtypes.uint32)).bitwise_and(0x7F).reshape((-1, 32)).cast(dtypes.int32)
      signs = (q_to_uint8(_ggml_iq_signs(t.device)[sign_idx].reshape((-1, 32, 1)), 1) == 0).where(1.0, -1.0).reshape((-1, 8, 4, 8))
      grid = _ggml_iq_grid(t.device, _ggml.iq3xxs_grid, (256, 4))[blocks[:, 2:66]].reshape((-1, 8, 4, 8))
      return (db * grid * signs).flatten(-3)
    # IQ2_XXS: 256 elements per 66-byte block (d:2, qs:64). 8 groups of 32: 4 grid bytes + packed signs/scale.
    if ggml_type == 16:
      d = blocks[:, :2].bitcast(dtypes.float16).cast(dtypes.float32).reshape((-1, 1, 1, 1))
      qs_u32 = blocks[:, 2:].bitcast(dtypes.uint32).reshape((-1, 8, 2))
      db = d * (qs_u32[:, :, 1].rshift(28).cast(dtypes.float32) + 0.5).reshape((-1, 8, 1, 1)) * 0.25
      sign_idx = qs_u32[:, :, 1].unsqueeze(-1).rshift(Tensor.const((0, 7, 14, 21), dtypes.uint32))
      sign_idx = sign_idx.bitwise_and(0x7F).reshape((-1, 32)).cast(dtypes.int32)
      signs = (q_to_uint8(_ggml_iq_signs(t.device)[sign_idx].reshape((-1, 32, 1)), 1) == 0).where(1.0, -1.0).reshape((-1, 8, 4, 8))
      grid = _ggml_iq_grid(t.device, _ggml.iq2xxs_grid, (256, 8))[blocks[:, 2:].reshape((-1, 8, 8))[:, :, :4]].reshape((-1, 8, 4, 8))
      return (db * grid * signs).flatten(-3)
    # IQ2_XS: 256 elements per 74-byte block (d:2, qs:64 as uint16, scales:8)
    if ggml_type == 17:
      d = blocks[:, :2].bitcast(dtypes.float16).cast(dtypes.float32).reshape((-1, 1, 1, 1))
      db = d * (q_to_uint8(blocks[:, 66:74].reshape((-1, 8, 1)), 4).reshape((-1, 16)).cast(dtypes.float32) + 0.5).reshape((-1, 16, 1, 1)) * 0.25
      qs = blocks[:, 2:66].bitcast(dtypes.uint16)
      sign_idx = qs.rshift(9).cast(dtypes.int32)
      signs = (q_to_uint8(_ggml_iq_signs(t.device)[sign_idx].reshape((-1, 32, 1)), 1) == 0).where(1.0, -1.0).reshape((-1, 16, 2, 8))
      grid = _ggml_iq_grid(t.device, _ggml.iq2xs_grid, (512, 8))[qs.bitwise_and(511)].reshape((-1, 16, 2, 8))
      return (db * grid * signs).flatten(-3)
    # IQ1_S: 256 elements per 50-byte block (d:2, qs:32, qh:16). grid bytes are int8 {-1,0,1}.
    if ggml_type == 19:
      d = blocks[:, :2].bitcast(dtypes.float16).cast(dtypes.float32).reshape((-1, 1, 1, 1))
      qh = blocks[:, 34:50].bitcast(dtypes.uint16)
      dl = d * (qh.rshift(12).bitwise_and(7).cast(dtypes.float32) * 2 + 1).reshape((-1, 8, 1, 1))
      delta = (qh.bitwise_and(0x8000) == 0).where(0.125, -0.125).reshape((-1, 8, 1, 1))
      qh_hi = qh.unsqueeze(-1).rshift(Tensor.const((0, 3, 6, 9), dtypes.uint16)).bitwise_and(7).lshift(8)
      q = blocks[:, 2:34].cast(dtypes.uint16) + qh_hi.reshape((-1, 32))
      grid = _ggml_iq_grid(t.device, _ggml.iq1s_grid, (2048, 8))[q].reshape((-1, 8, 4, 8))
      grid = (grid > 127).where(grid - 256, grid)
      return (dl * (grid + delta)).flatten(-3)
    if ggml_type == 20:
      d = blocks[:, :2].bitcast(dtypes.float16).cast(dtypes.float32)
      return d * Tensor.const(tuple(_ggml.kvalues_iq4nl), dtypes.float32)[q_to_uint8(blocks[:, 2:], 4)]
    if ggml_type == 21:
      d = blocks[:, :2].bitcast(dtypes.float16).cast(dtypes.float32).reshape((-1, 1, 1, 1))
      scales = (1 + 2 * q_to_uint8(blocks[:, 106:110].reshape((-1, 4, 1)), 4).reshape((-1, 8))).cast(dtypes.float32).reshape((-1, 8, 1, 1))
      qh = q_to_uint8(blocks[:, 66:74].reshape((-1, 8, 1)), 1).reshape((-1, 64)).cast(dtypes.uint16)
      signs = (q_to_uint8(blocks[:, 74:106].reshape((-1, 32, 1)), 1).reshape((-1, 256)) == 0).where(1.0, -1.0).reshape((-1, 8, 4, 8))
      q = blocks[:, 2:66].cast(dtypes.uint16) + qh.lshift(8)
      return (d * scales * _ggml_iq_grid(t.device, _ggml.iq3s_grid, (512, 4))[q].reshape((-1, 8, 4, 8)) * signs).flatten(-3)
    if ggml_type == 22:
      d = blocks[:, :2].bitcast(dtypes.float16).cast(dtypes.float32).reshape((-1, 1, 1, 1))
      db = d * (q_to_uint8(blocks[:, 74:82].reshape((-1, 8, 1)), 4).reshape((-1, 16)).cast(dtypes.float32) + 0.5).reshape((-1, 16, 1, 1)) * 0.25
      signs = (q_to_uint8(blocks[:, 34:66].reshape((-1, 32, 1)), 1) == 0).where(1.0, -1.0).reshape((-1, 16, 2, 8))
      qh = q_to_uint8(blocks[:, 66:74].reshape((-1, 8, 1)), 2).reshape((-1, 32)).cast(dtypes.uint16)
      q = blocks[:, 2:34].cast(dtypes.uint16) + qh.lshift(8)
      return (db * _ggml_iq_grid(t.device, _ggml.iq2s_grid, (1024, 8))[q].reshape((-1, 16, 2, 8)) * signs).flatten(-3)
    if ggml_type == 23:
      d = blocks[:, :2].bitcast(dtypes.float16).cast(dtypes.float32).reshape((-1, 1, 1))
      scale_shifts = Tensor.const((0, 2, 4, 6, 8, 10, 12, 14), dtypes.uint16)
      iq4_xs_lut = Tensor.const(tuple(_ggml.kvalues_iq4nl), dtypes.float32).to(t.device, force=True)
      scales_l = Tensor.stack((sl:=blocks[:, 4:8]).bitwise_and(0xF), sl.rshift(4), dim=2).reshape((-1, 8))
      scales_h = blocks[:, 2:4].bitcast(dtypes.uint16).unsqueeze(-1).rshift(scale_shifts).bitwise_and(0x03).reshape((-1, 8)).cast(dtypes.uint8)
      scales = (scales_l.bitwise_or(scales_h.lshift(4)).bitcast(dtypes.int8) - 32).cast(dtypes.float32).reshape((-1, 8, 1))
      q = (qs:=blocks[:, 8:].reshape((-1, 8, 16))).bitwise_and(0xF).cat(qs.rshift(4), dim=2)
      return (d * scales * iq4_xs_lut[q]).flatten(-2)
    # IQ1_M: 256 elements per 56-byte block (qs:32, qh:16, scales:8). f16 scale packed in high nibbles.
    if ggml_type == 29:
      sc16 = blocks[:, 48:56].bitcast(dtypes.uint16)
      d = sc16.bitwise_and(0xF000).rshift(Tensor.const((12, 8, 4, 0), dtypes.uint16))
      d = d[:, 0:1].bitwise_or(d[:, 1:2]).bitwise_or(d[:, 2:3]).bitwise_or(d[:, 3:4])
      d = d.bitcast(dtypes.float16).cast(dtypes.float32).reshape((-1, 1, 1, 1, 1))
      scales = sc16.unsqueeze(-1).rshift(Tensor.const((0, 3, 6, 9), dtypes.uint16)).bitwise_and(7)
      dl = d * (scales.cast(dtypes.float32) * 2 + 1).reshape((-1, 8, 2, 1, 1))
      qh_n = Tensor.stack(blocks[:, 32:48].bitwise_and(0x0F), blocks[:, 32:48].rshift(4), dim=-1).reshape((-1, 32))
      q = blocks[:, :32].cast(dtypes.uint16) + qh_n.bitwise_and(7).cast(dtypes.uint16).lshift(8)
      delta = (qh_n.bitwise_and(0x08) == 0).where(0.125, -0.125).reshape((-1, 8, 2, 2, 1))
      grid = _ggml_iq_grid(t.device, _ggml.iq1s_grid, (2048, 8))[q].reshape((-1, 8, 2, 2, 8))
      grid = (grid > 127).where(grid - 256, grid)
      return (dl * (grid + delta)).flatten(-4)
    if ggml_type in (39, 40):
      if ggml_type == 39:
        e = blocks[:, :1].cast(dtypes.uint32)
        small_bits = Tensor.const((0x00200000, 0x00400000), dtypes.uint32).to(t.device, force=True)[e.clip(0, 1).cast(dtypes.int32)] # e < 2
        d, codes = (e < 2).where(small_bits, (e - 1) * 0x00800000).bitcast(dtypes.float32), blocks[:, 1:]
      else:
        e = blocks[:, :4].cast(dtypes.uint32).unsqueeze(-1)
        normal = (((e >> 3 & 0xF) + 119) << 23 | (e & 7) << 20).bitcast(dtypes.float32)
        d, codes = (e == 0x7F).where(0, (e & 0x78 == 0).where((e & 7).cast(dtypes.float32) * 2**-10, normal)), blocks[:, 4:].reshape(-1, 4, 8)
      fp4_lut = Tensor.const(_ggml.kvalues_mxfp4, dtypes.float32).to(t.device, force=True)
      return (fp4_lut[q_to_uint8(codes, 4)] * d).flatten(-2)
    if ggml_type == 41:
      d = blocks[:,:2].bitcast(dtypes.float16)
      bits = q_to_uint8(blocks[:,2:], 1).reshape(-1, 8, 16).transpose(-1, -2).flatten(-2).bitcast(dtypes.int8)
      return d * (bits * 2 - 1)
  raise ValueError(f"GGML type '{ggml_type}' is not supported!")

_SCALAR_FMTS: dict[int, tuple[str, int]] = {
  0: ("c", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2), 4: ("I", 4), 5: ("i", 4),
  6: ("f", 4), 7: ("?", 1), 10: ("Q", 8), 11: ("q", 8), 12: ("d", 8),
}
_UNPACK_U64 = struct.Struct("<Q").unpack
def _read_unpack(fmt: str, n: int, r:io.BufferedIOBase): return struct.unpack(fmt, r.read(n))[0]
def read_str(r:io.BufferedIOBase): return str(r.read(_UNPACK_U64(r.read(8))[0]), "utf-8")
def read_arr(r:io.BufferedIOBase):
  typ, n = read_int32(r), read_uint64(r)
  if (fmt_nb := _SCALAR_FMTS.get(typ)) is not None:
    return list(struct.unpack(f"<{n}{fmt_nb[0]}", r.read(n * fmt_nb[1]))) if n else []
  if typ == 8:
    r_read, u64 = r.read, _UNPACK_U64
    return [r_read(u64(r_read(8))[0]).decode("utf-8") for _ in range(n)]
  item_reader = readers[typ]
  return [item_reader(r) for _ in range(n)]

readers: dict[int, Callable[[io.BufferedIOBase], Any]] = { 8: read_str, 9: read_arr,
  **{ t: functools.partial(_read_unpack, "<"+f, nb) for t, (f, nb) in _SCALAR_FMTS.items() } }
read_uint32, read_int32, read_uint64, read_int64 = readers[4], readers[5], readers[10], readers[11]

def gguf_parse(fn: Tensor|str|pathlib.Path) -> tuple[dict, dict[str, tuple[Tensor, tuple[int, ...], int]]]:
  """
  Parses a .gguf file, returning metadata and `(data, shape, ggml_type)` entries without decoding the weights.
  Each `data` tensor is a bounded byte view on the source device; paths yield lazy DISK views.
  Multi-part splits are auto-merged when loaded by path.
  """
  files, state_dict = [fn], {}
  for i, file in enumerate(files):
    tensor = file if isinstance(file, Tensor) else Tensor(pathlib.Path(file))
    r = io.BufferedReader(TensorIO(tensor), 1_000_000)
    magic, version, n_tensors, n_kv = r.read(4), read_int32(r), read_int64(r), read_int64(r)
    if magic != b"GGUF" or version not in [2, 3]: raise ValueError("Invalid GGUF format!")

    kv = {}
    for _ in range(n_kv):
      k, typ = read_str(r), read_int32(r)
      kv[k] = readers[typ](r)
    if i == 0:
      kv_data = kv
      if (total := kv.get('split.count', 1)) > 1:
        if isinstance(fn, Tensor): raise ValueError("multi-part GGUF requires a path argument (got Tensor)")
        if kv.get('split.no', 0) != 0: raise ValueError(f"multi-part GGUF must be loaded from the first split, got split.no={kv['split.no']}")
        if not (m := re.match(r"^(.*)-00001-of-\d{5}\.gguf$", str(fn))): raise ValueError(f"first split must end with -00001-of-NNNNN.gguf: {fn}")
        files.extend(pathlib.Path(f"{m.group(1)}-{part:05d}-of-{total:05d}.gguf") for part in range(2, total+1))

    t_infos = [ (read_str(r), tuple(read_uint64(r) for _ in range(read_uint32(r))), read_int32(r), read_uint64(r)) for _ in range(n_tensors) ]
    data_start = round_up(r.tell(), kv.get("general.alignment", 32))
    for name, dims, typ, off in t_infos:
      if typ in _GGML_NATIVE: block, size = 1, _GGML_NATIVE[typ].itemsize
      elif typ in _GGML_QUANT: block, size = _GGML_QUANT[typ]
      else: raise ValueError(f"GGML type '{typ}' is not supported!")
      start, nbytes = data_start + off, prod(dims)//block*size
      state_dict[name] = (tensor[start:start+nbytes], tuple(reversed(dims)), typ)
  return kv_data, state_dict

def gguf_copy(entries:dict[str, tuple[Tensor, tuple[int, ...], int]]) -> dict[str, Tensor]:
  """
  Copies the packed weights to the default device and points `entries` at the copies. The per-layer embeddings stay on disk.
  A file is one copy, only the tensors that share a file with the per-layer embeddings are copied one by one.
  """
  files = {name:data.uop.storage_base for name, (data, _, _) in entries.items()}
  ple_file = files.pop('per_layer_token_embd.weight', None)
  sources = {name:entries[name][0].uop if f is ple_file else f for name, f in files.items()}
  copies = {src:Tensor(src).to(None) for src in dedup(sources.values())}
  Tensor.realize(*copies.values())
  for name, src in sources.items():
    data, shape, typ = entries[name]
    entries[name] = (Tensor(data.uop.substitute({src:copies[src].uop})), shape, typ)
  return {str(i):copy for i, copy in enumerate(copies.values())}

def gguf_load(fn: Tensor|str|pathlib.Path) -> tuple[dict, dict[str, Tensor]]:
  """
  Loads a .gguf file, returning the `kv_data` and `state_dict`. Multi-part splits are auto-merged when loaded by path.

  ```python
  import pathlib
  from tinygrad import Device, Tensor
  from tinygrad.llm.gguf import gguf_load

  gguf_tensor = Tensor(pathlib.Path("Meta-Llama-3-8B-Instruct.Q4_0.gguf")).to(Device.DEFAULT)
  kv_data, state_dict = gguf_load(gguf_tensor)
  ```

  Packed weights are copied to the default device before constructing the lazy decoding expressions.
  """
  kv, entries = gguf_parse(fn)
  return kv, gguf_shard(entries, (Device.DEFAULT,))

_PLE_WARMED: set[tuple[str, int, int]] = set()

def _warm_ple_table(filename:str|None, mem:mmap.mmap|None, off_a:int, length:int) -> None:
  with contextlib.suppress(Exception):
    if filename is not None and not filename.startswith("shm:") and length > 0:
      # Read via a separate non-O_DIRECT fd into a reusable buffer: releases the GIL and warms the OS page cache.
      fd = os.open(filename, os.O_RDONLY)
      with io.FileIO(fd, "rb", closefd=True) as f:
        f.seek(off_a)
        buf, rem = bytearray(min(4 << 20, length)), length
        mv = memoryview(buf)
        while rem > 0:
          n = f.readinto(mv[:min(len(buf), rem)])
          if not n: break
          rem -= n
      return
    if mem is not None and (willneed := getattr(mmap, "MADV_WILLNEED", None)) is not None and hasattr(mem, "madvise"):
      chunk = 64 << 20
      for pos in range(0, length, chunk):
        c_len = min(chunk, length - pos)
        if c_len > 0:
          with contextlib.suppress(OSError): mem.madvise(willneed, off_a + pos, c_len)

def _drop_disk_pages(data:Tensor) -> None:
  if not (getenv("GGUF_DROP_CACHE", 1) and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")): return
  with contextlib.suppress(Exception):
    if isinstance(data.device, str) and data.device.startswith("DISK:"):
      fd, off, nb = getattr(Device[data.device], "fd", None), data.uop.contiguous_view_offset(), data.nbytes()
      if fd is not None and off is not None and nb > 0:
        pg = getattr(mmap, "PAGESIZE", 4096)
        s_off, e_off = round_up(off, pg), (off + nb) & ~(pg - 1)
        if e_off > s_off: os.posix_fadvise(fd, s_off, e_off - s_off, os.POSIX_FADV_DONTNEED)

def _realize_batches(tensors:list[Tensor], max_bytes:int, max_count:int=64, free_devs:tuple[str, ...]=()) -> None:
  batch, batch_bytes = [], 0
  for t in tensors:
    nb = t.nbytes()
    if batch and (len(batch) >= max_count or (max_bytes > 0 and batch_bytes + nb > max_bytes)):
      Tensor.realize(*batch)
      for d in free_devs: Device[d].allocator.free_cache()
      batch, batch_bytes = [], 0
    batch.append(t)
    batch_bytes += nb
  if batch:
    Tensor.realize(*batch)
    for d in free_devs: Device[d].allocator.free_cache()

class _PyBuffer(ctypes.Structure):
  _fields_ = [
    ("buf", ctypes.c_void_p), ("obj", ctypes.py_object), ("len", ctypes.c_ssize_t),
    ("itemsize", ctypes.c_ssize_t), ("readonly", ctypes.c_int), ("ndim", ctypes.c_int),
    ("format", ctypes.c_char_p), ("shape", ctypes.POINTER(ctypes.c_ssize_t)),
    ("strides", ctypes.POINTER(ctypes.c_ssize_t)), ("suboffsets", ctypes.POINTER(ctypes.c_ssize_t)),
    ("internal", ctypes.c_void_p),
  ]

def _mv_addr(mv:memoryview) -> int|None:
  try:
    pb = _PyBuffer()
    if ctypes.pythonapi.PyObject_GetBuffer(ctypes.py_object(mv), ctypes.byref(pb), 0) != 0: return None
    addr = int(pb.buf) if pb.buf else None
    ctypes.pythonapi.PyBuffer_Release(ctypes.byref(pb))
    return addr
  except Exception:
    return None

_PLE_COPY_POOL: concurrent.futures.ThreadPoolExecutor|None = None
_PLE_COPY_POOL_LOCK = threading.Lock()
def _get_ple_copy_pool() -> concurrent.futures.ThreadPoolExecutor:
  global _PLE_COPY_POOL
  if _PLE_COPY_POOL is None:
    with _PLE_COPY_POOL_LOCK:
      if _PLE_COPY_POOL is None:
        _PLE_COPY_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=max(2, min(8, os.cpu_count() or 4)), thread_name_prefix="ple-copy")
  return _PLE_COPY_POOL

class GGUFPackedTable:
  """
  Quantized rows mmapped from the GGUF file: `write` copies rows into host memory slots, `read` decodes the slots on device.
  """
  __slots__ = ("data", "width", "typ", "row_bytes", "table", "rows", "_rows_ref", "_rows_mv", "_tbl_addr", "_rows_addr")
  def __init__(self, entry:tuple[Tensor, tuple[int, ...], int]):
    data, (n_rows, self.width), self.typ = entry
    self.data, self.row_bytes, self.table = data, data.nbytes() // n_rows, data._buffer().as_memoryview(allow_zero_copy=True)
    self._tbl_addr: int|None = _mv_addr(self.table)
    self._rows_addr: int|None = None
    with contextlib.suppress(Exception):
      if isinstance(data.device, str) and data.device.startswith("DISK:"):
        mem = getattr(Device[data.device], "mem", None)
        off, nbytes = data.uop.contiguous_view_offset() or 0, data.nbytes()
        pg = getattr(mmap, "PAGESIZE", 4096)
        off_a = off - (off % pg)
        length = min(len(mem) - off_a, ((off + nbytes - off_a + pg - 1) // pg) * pg) if mem is not None else nbytes
        if mem is not None and hasattr(mem, "madvise") and hasattr(mmap, "MADV_RANDOM") and length > 0:
          mem.madvise(mmap.MADV_RANDOM, off_a, length)
        if getenv("PLE_WARM", 1) and nbytes > 0 and (key := (data.device, off, nbytes)) not in _PLE_WARMED:
          _PLE_WARMED.add(key)
          filename = data.device[len("DISK:"):] if len(data.device) > len("DISK:") else None
          threading.Thread(target=_warm_ple_table, args=(filename, mem, off_a, length), daemon=True).start()
  def write(self, start:int, ids:list[list[int]], slots:int):
    n_tok = len(ids)
    if n_tok == 0: return
    n_h = len(ids[0])
    if not hasattr(self, "rows"): self.rows = Tensor.empty(slots, n_h, self.row_bytes, dtype=dtypes.uint8, device="CPU").realize()
    if getattr(self, "_rows_ref", None) is not self.rows:
      self._rows_ref = self.rows
      self._rows_mv = self.rows._buffer().as_memoryview(allow_zero_copy=True)
      self._rows_addr = _mv_addr(self._rows_mv)
    rows, rb = self._rows_mv, self.row_bytes
    sa, da = self._tbl_addr, self._rows_addr
    if sa is not None and da is not None and n_tok >= 64:
      # Parallel GIL-releasing ctypes.memmove across worker threads: eliminates temporary bytes alloc and runs NVMe page faults concurrently.
      stride_tok = n_h * rb
      base_d = da + start * stride_tok
      mmv = ctypes.memmove
      def _copy_range(lo:int, hi:int):
        d = base_d + lo * stride_tok
        for ti in range(lo, hi):
          for idx in ids[ti]:
            mmv(d, sa + idx * rb, rb)
            d += rb
      n_workers = min(8, max(2, n_tok // 64))
      step = (n_tok + n_workers - 1) // n_workers
      pool = _get_ple_copy_pool()
      futs = [pool.submit(_copy_range, lo, min(lo + step, n_tok)) for lo in range(0, n_tok, step)]
      for fut in futs: fut.result()
      return
    rows[start*n_h*rb:(start+n_tok)*n_h*rb] = b"".join(self.table[i*rb:(i+1)*rb] for slot in ids for i in slot)
  def read(self, start:int|UOp, n:int, device:str|tuple[str, ...]|None) -> Tensor:
    return ggml_data_to_tensor(self.rows[start:start+n].to(device).flatten(), n*int(self.rows.shape[1])*self.width, self.typ)

def gguf_load_devices(entries:dict[str, tuple[Tensor, tuple[int, ...], int]], device_map:dict[str, str]) -> dict[str, Tensor]:
  """Loads parsed `entries` onto individual target devices (pipeline / layer split) without duplicating weights."""
  if not entries: return {}
  max_span = getenv("GGUF_COALESCE_MB", 512) << 20
  batch_bytes = getenv("GGUF_LOAD_BATCH_MB", 2048) << 20
  packed: dict[str, Tensor] = {}
  disk_items: list[tuple[str, int, int, str, str, UOp]] = []
  direct: list[Tensor] = []
  for name, (data, _, _) in entries.items():
    dst = device_map[name]
    if (max_span > 0 and isinstance(data.device, str) and data.device.startswith("DISK:")
        and (off := data.uop.contiguous_view_offset()) is not None and (nb := data.nbytes()) > 0):
      disk_items.append((data.device, off, nb, dst, name, data.uop.storage_base))
    else:
      packed[name] = data.to(dst)
      direct.append(packed[name])

  # Coalesce contiguous DISK runs targeting the same device into large streaming copies (zero-copy SHRINK views).
  to_realize: list[Tensor] = []
  if disk_items:
    disk_items.sort(key=lambda x: (x[0], x[1]))
    runs: list[list[Any]] = []
    for disk_dev, off, nb, dst, name, base_uop in disk_items:
      if (runs and runs[-1][0] == disk_dev and runs[-1][1] is base_uop and runs[-1][2] == dst
          and 0 <= off - runs[-1][4] <= 4096 and (off - runs[-1][3]) % 32 == 0 and (off + nb) - runs[-1][3] <= max_span):
        runs[-1][4] = max(runs[-1][4], off + nb)
        runs[-1][5].append((name, off, nb))
      else:
        runs.append([disk_dev, base_uop, dst, off, off + nb, [(name, off, nb)]])
    fast_disk = bool(getenv("GGUF_FAST_DISK_LOAD", 1))
    fast_by_cls: dict[type, dict[Any, list[tuple[str, int, Buffer, int, int]]]] = {}
    file_sizes: dict[str, int] = {}
    def _can_fast_run(disk_dev:str, dst:str, run_end:int) -> str|None:
      if not fast_disk or not disk_dev.startswith("DISK:") or disk_dev.startswith("DISK:shm:"): return None
      dev_obj = Device[dst]
      if not (hasattr(dev_obj, "copy_from_disk_multi") and hasattr(dev_obj, "can_batch_copy_host") and dev_obj.can_batch_copy_host()):
        return None
      fpath = disk_dev[5:]
      fsz = file_sizes.get(fpath)
      if fsz is None:
        fsz = os.path.getsize(fpath) if os.path.isfile(fpath) else -1
        file_sizes[fpath] = fsz
      return fpath if (fsz >= run_end) else None

    for disk_dev, base_uop, dst, run_start, run_end, members in runs:
      if (fpath := _can_fast_run(disk_dev, dst, run_end)) is not None:
        buf = Buffer(dst, run_end - run_start).allocate()
        base = Tensor(UOp.from_buffer(buf, dtypes.uint8))
        dev_obj = Device[dst]
        fast_by_cls.setdefault(type(dev_obj), {}).setdefault(dev_obj, []).append((fpath, run_start, buf, 0, run_end - run_start))
      else:
        base = Tensor(base_uop)[run_start:run_end].to(dst)
        to_realize.append(base)
      if len(members) == 1 and members[0][1] == run_start and members[0][2] == run_end - run_start:
        packed[members[0][0]] = base
      else:
        for name, off, nb in members:
          packed[name] = base[off - run_start : off - run_start + nb]
    for cls, by_dev in fast_by_cls.items():
      cls.copy_from_disk_multi(by_dev)
  to_realize.extend(direct)
  if to_realize: _realize_batches(to_realize, batch_bytes)
  for d in dedup(device_map.values()):
    Device[d].synchronize()
    Device[d].allocator.free_cache()
  for data, _, _ in entries.values(): _drop_disk_pages(data)
  return {name: ggml_data_to_tensor(packed[name].flatten(), prod(shape), typ).reshape(shape) for name, (_, shape, typ) in entries.items()}

def _gguf_blk_info(typ:int) -> tuple[int, int]:
  if (q := _GGML_QUANT.get(typ)) is not None: return q
  return 1, _GGML_NATIVE[typ].itemsize

def _raw_mv(data:Tensor) -> memoryview:
  buf = data._buffer() if data.uop.has_buffer_identity() else data.to("CPU").realize()._buffer()
  return buf.as_memoryview(allow_zero_copy=True).cast("B")

def _bytes_tensor(ba:bytearray) -> Tensor:
  b = Buffer("CPU", len(ba)).allocate(); b.as_memoryview(allow_zero_copy=True)[:] = ba; return Tensor(UOp.from_buffer(b, dtypes.uint8))

def gguf_pad_entry(entry:tuple[Tensor, tuple[int, ...], int], axis:int, target:int) -> tuple[Tensor, tuple[int, ...], int]:
  """Zero-pads a raw GGUF entry along `axis` to `target` elements (preserving exact quant block layout)."""
  data, shape, typ = entry
  if target == shape[axis]: return entry
  assert target > shape[axis], f"target {target} < shape[{axis}]={shape[axis]}"
  blk_e, blk_b = _gguf_blk_info(typ)
  assert shape[-1] % blk_e == 0, f"last dim {shape[-1]} not divisible by quant block {blk_e}"
  raw = _raw_mv(data)
  if axis == len(shape) - 1:
    assert target % blk_e == 0, f"target {target} not divisible by quant block {blk_e}"
    outer, cur_b, tgt_b = prod(shape[:-1]), (shape[-1] // blk_e) * blk_b, (target // blk_e) * blk_b
    out = bytearray(outer * tgt_b)
    mv = memoryview(out)
    for o in range(outer): mv[o * tgt_b : o * tgt_b + cur_b] = raw[o * cur_b : (o + 1) * cur_b]
  else:
    outer, unit_b = prod(shape[:axis]), (prod(shape[axis+1:]) // blk_e) * blk_b
    cur_b, tgt_b = shape[axis] * unit_b, target * unit_b
    out = bytearray(outer * tgt_b)
    mv = memoryview(out)
    if outer == 1: mv[:cur_b] = raw[:cur_b]
    else:
      for o in range(outer): mv[o * tgt_b : o * tgt_b + cur_b] = raw[o * cur_b : (o + 1) * cur_b]
  return (_bytes_tensor(out), (*shape[:axis], target, *shape[axis+1:]), typ)

def _pad_head_group_mv(raw:memoryview, outer:int, g:int, h_k:int, unit_b:int, n:int) -> list[bytearray]:
  # Returns [outer * g * h_loc * unit_b] per shard (or flat per-outer shard list)
  h_pad = round_up(h_k, n)
  h_loc = h_pad // n
  shard_row = g * h_loc * unit_b
  out = [bytearray(outer * shard_row) for _ in range(n)]
  mvs = [memoryview(b) for b in out]
  in_o_stride = g * h_k * unit_b
  for o in range(outer):
    o_src = o * in_o_stride
    o_dst = o * shard_row
    for gi in range(g):
      g_src = o_src + gi * h_k * unit_b
      for hi in range(h_k):
        si, lh = divmod(hi, h_loc)
        dst = o_dst + (gi * h_loc + lh) * unit_b
        src = g_src + hi * unit_b
        mvs[si][dst : dst + unit_b] = raw[src : src + unit_b]
  return out

def _cat_shards_flat(groups:list[list[bytearray]], outer:int, n:int) -> bytearray:
  out = bytearray(sum(len(b) for grp in groups for b in grp))
  mv, pos = memoryview(out), 0
  for o in range(outer):
    for si in range(n):
      for grp in groups:
        sz = len(grp[si]) // outer
        mv[pos : pos + sz] = memoryview(grp[si])[o * sz : (o + 1) * sz]
        pos += sz
  return out

def gguf_pad_interleave_gdn(entry:tuple[Tensor, tuple[int, ...], int], kind:str, n:int,
                            h_k:int, d_k:int, h_v:int, d_v:int) -> tuple[Tensor, tuple[int, ...], int]:
  """Pads and per-shard head-interleaves a GDN weight entry for `n`-way TP while preserving `h_v % h_k` head pairing."""
  data, shape, typ = entry
  blk_e, blk_b = _gguf_blk_info(typ)
  g, h_pad = h_v // h_k, round_up(h_k, n)
  h_k_loc = h_pad // n
  h_v_loc = g * h_k_loc
  assert h_v == g * h_k, f"h_v={h_v} must be a multiple of h_k={h_k}"
  raw = _raw_mv(data)
  if kind == "qkv_gate":
    rb = (shape[-1] // blk_e) * blk_b
    qb, kb, vb, gb = h_k * d_k * rb, h_k * d_k * rb, h_v * d_v * rb, h_v * d_v * rb
    out = _cat_shards_flat([
      _pad_head_group_mv(raw[:qb], 1, 1, h_k, d_k * rb, n),
      _pad_head_group_mv(raw[qb:qb+kb], 1, 1, h_k, d_k * rb, n),
      _pad_head_group_mv(raw[qb+kb:qb+kb+vb], 1, g, h_k, d_v * rb, n),
      _pad_head_group_mv(raw[qb+kb+vb:qb+kb+vb+gb], 1, g, h_k, d_v * rb, n)], 1, n)
    return (_bytes_tensor(out), (n * (2 * h_k_loc * d_k + 2 * h_v_loc * d_v), *shape[1:]), typ)
  if kind == "conv1d":
    rb = (shape[-1] // blk_e) * blk_b
    qb, kb, vb = h_k * d_k * rb, h_k * d_k * rb, h_v * d_v * rb
    out = _cat_shards_flat([
      _pad_head_group_mv(raw[:qb], 1, 1, h_k, d_k * rb, n),
      _pad_head_group_mv(raw[qb:qb+kb], 1, 1, h_k, d_k * rb, n),
      _pad_head_group_mv(raw[qb+kb:qb+kb+vb], 1, g, h_k, d_v * rb, n)], 1, n)
    return (_bytes_tensor(out), (n * (2 * h_k_loc * d_k + h_v_loc * d_v), *shape[1:]), typ)
  if kind == "beta_alpha":
    rb = (shape[-1] // blk_e) * blk_b
    bb = h_v * rb
    out = _cat_shards_flat([
      _pad_head_group_mv(raw[:bb], 1, g, h_k, rb, n),
      _pad_head_group_mv(raw[bb:2*bb], 1, g, h_k, rb, n)], 1, n)
    return (_bytes_tensor(out), (2 * n * h_v_loc, *shape[1:]), typ)
  if kind == "head_vec":
    assert len(shape) == 1 and blk_e == 1
    out = _cat_shards_flat([_pad_head_group_mv(raw, 1, g, h_k, blk_b, n)], 1, n)
    return (_bytes_tensor(out), (n * h_v_loc,), typ)
  if kind == "ssm_out":
    assert d_v % blk_e == 0, f"ssm_out head_v_dim={d_v} not divisible by quant block {blk_e}"
    unit_b = (d_v // blk_e) * blk_b
    out = _cat_shards_flat([_pad_head_group_mv(raw, shape[0], g, h_k, unit_b, n)], shape[0], n)
    return (_bytes_tensor(out), (shape[0], n * h_v_loc * d_v), typ)
  raise ValueError(f"unknown GDN pad kind: {kind}")

def gguf_pad_interleave_qsa(entry:tuple[Tensor, tuple[int, ...], int], kind:str, n:int,
                            n_heads:int, n_kv_heads:int, head_dim:int) -> tuple[Tensor, tuple[int, ...], int]:
  """Pads and per-shard Q-head-interleaves a QSA weight entry for `n`-way Q-head TP with replicated KV (`n_kv_heads`)."""
  data, shape, typ = entry
  blk_e, blk_b = _gguf_blk_info(typ)
  assert n_heads % n_kv_heads == 0, f"n_heads={n_heads} must be a multiple of n_kv_heads={n_kv_heads}"
  g = n_heads // n_kv_heads
  g_pad = round_up(g, n)
  g_loc = g_pad // n
  raw = _raw_mv(data)
  if kind == "attn_q":
    assert shape[0] == 2 * n_heads * head_dim and shape[-1] % blk_e == 0
    rb = (shape[-1] // blk_e) * blk_b
    out = _cat_shards_flat([_pad_head_group_mv(raw, 1, n_kv_heads, g, 2 * head_dim * rb, n)], 1, n)
    return (_bytes_tensor(out), (n * n_kv_heads * g_loc * 2 * head_dim, *shape[1:]), typ)
  if kind == "attn_output":
    assert shape[1] == n_heads * head_dim and head_dim % blk_e == 0, f"attn_output head_dim={head_dim} not divisible by quant block {blk_e}"
    unit_b = (head_dim // blk_e) * blk_b
    out = _cat_shards_flat([_pad_head_group_mv(raw, shape[0], n_kv_heads, g, unit_b, n)], shape[0], n)
    return (_bytes_tensor(out), (shape[0], n * n_kv_heads * g_loc * head_dim), typ)
  raise ValueError(f"unknown QSA pad kind: {kind}")

def gguf_shard(entries:dict[str, tuple[Tensor, tuple[int, ...], int]], devices:tuple[str, ...],
               shard_map:dict[str, int]|None=None, repeats:dict[str, int]|None=None,
               transform:Callable[[str, tuple[Tensor, tuple[int, ...], int]], tuple[tuple[Tensor, tuple[int, ...], int], int|None]]|None=None) -> dict[str, Tensor]:
  """
  Loads the parsed `entries` on `devices`: a tensor in `shard_map` is sharded on the given axis, the others are copied to every device.
  A tensor in `repeats` is first cut into `len(devices)//repeats` row blocks that are each repeated `repeats` times.
  """
  n, packed, meta, shard_map = len(devices), {}, {}, dict(shard_map or {})
  for name, r in (repeats or {}).items():
    data, shape, typ = entries[name]
    if n % r or shape[0] % (n//r): raise ValueError(f"{name}: can't repeat {shape} {r} times over {n} devices")
    entries[name] = (data.to("CPU").reshape(n//r, -1).repeat_interleave(r, 0).flatten(), (shape[0]*r, *shape[1:]), typ)
  if transform is None:
    uses_cpu = bool(repeats)
    for name, (data, shape, typ) in entries.items():
      meta[name] = (shape, typ)
      if (axis:=shard_map.get(name)) is None: packed[name] = data.shard(devices)
      else:
        if shape[axis] % n or (axis == len(shape)-1 and shape[axis]//n % _GGML_QUANT.get(typ, (1,))[0]):
          raise ValueError(f"{name}: can't split {shape} on axis {axis} over {n} devices")
        if prod(shape[:axis]) > 1: uses_cpu = True
        parts = (data.to("CPU") if prod(shape[:axis]) > 1 else data).reshape(*shape[:axis], n, -1)
        packed[name] = parts.permute(axis, *range(axis), axis+1).shard(devices, 0)
    batch_bytes = getenv("GGUF_SHARD_BATCH_MB", 512) << 20
    _realize_batches(list(packed.values()), batch_bytes, free_devs=("CPU",) if uses_cpu else ())
    for d in devices:
      Device[d].synchronize()
      Device[d].allocator.free_cache()
    for data, _, _ in entries.values(): _drop_disk_pages(data)
  else:
    _pending: list[Tensor] = []
    _pending_bytes = 0
    for name, ent in entries.items():
      orig_data = ent[0]
      ent, tr_ax = transform(name, ent)
      if tr_ax is not None: shard_map[name] = tr_ax
      data, shape, typ = ent
      meta[name] = (shape, typ)
      if (axis:=shard_map.get(name)) is None:
        if isinstance(data.device, str) and data.device.startswith("DISK"): data = data.to("CPU").realize()
        t = data.shard(devices)
      else:
        if shape[axis] % n or (axis == len(shape)-1 and shape[axis]//n % _GGML_QUANT.get(typ, (1,))[0]):
          raise ValueError(f"{name}: can't split {shape} on axis {axis} over {n} devices")
        if prod(shape[:axis]) > 1:
          raw = _raw_mv(data)
          outer = prod(shape[:axis])
          shard_row = len(raw) // (outer * n)
          out = bytearray(len(raw))
          mv = memoryview(out)
          for o in range(outer):
            for si in range(n):
              dst = (si * outer + o) * shard_row
              src = (o * n + si) * shard_row
              mv[dst : dst + shard_row] = raw[src : src + shard_row]
          t = _bytes_tensor(out).reshape(n, -1).shard(devices, 0)
        else:
          if isinstance(data.device, str) and data.device.startswith("DISK"): data = data.to("CPU").realize()
          t = data.reshape(n, -1).shard(devices, 0)
      packed[name] = t.realize()
      _pending.append(data)
      _pending_bytes += packed[name].nbytes()
      if _pending_bytes >= (16 << 20):
        for d in devices: Device[d].synchronize()
        _pending.clear(); _pending_bytes = 0
        _drop_disk_pages(orig_data)
        gc.collect()
      del orig_data, data, ent, t
    for d in devices: Device[d].synchronize(); Device[d].allocator.free_cache()
    _pending.clear()
    gc.collect()
    Device["CPU"].allocator.free_cache()
  def decode(name:str, shape:tuple[int, ...], typ:int) -> Tensor:
    decoded = ggml_data_to_tensor(packed[name].flatten(), prod(shape), typ)
    if (axis:=shard_map.get(name)) is None: return decoded.reshape(shape)
    local = decoded.reshape(n, *shape[:axis], shape[axis]//n, *shape[axis+1:])
    return local.permute(*range(1, axis+1), 0, *range(axis+1, local.ndim)).reshape(shape)
  return {name: decode(name, shape, typ) for name, (shape, typ) in meta.items()}

Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K = 8, 10, 11, 12, 13, 14
IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, MXFP4, NVFP4 = 16, 17, 18, 19, 20, 21, 22, 23, 39, 40
QUANT_SIZES = {t: 256 // b * s for t, (b, s) in _GGML_QUANT.items()
               if t in (Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, MXFP4, NVFP4)}
HALFWORD_QUANTS = (Q8_0, Q6_K, Q2_K, Q3_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S)
SMALL_BLOCK_QUANTS = {Q8_0: 17, IQ4_NL: 9, MXFP4: 17}

def find_packed(decoded:Tensor, in_features:int) -> tuple[int, Tensor]|None:
  """(ggml type, packed words) if `decoded` is the lazy dequantization of packed ggml weights, rows of in_features."""
  packed_sizes = {t: decoded.numel() * sz // 256 for t, sz in QUANT_SIZES.items() if in_features % _GGML_QUANT[t][0] == 0}
  if not packed_sizes: return None
  ops = (Ops.MAP,) if decoded.uop.axis is not None else (Ops.SHRINK, Ops.BUFFER)
  raw = next((u for u in decoded.uop.toposort() if u.op in ops and u.dtype == dtypes.uint8 and prod(u.shape) in packed_sizes.values()), None)
  if raw is None: return None
  def unwrapped(u:UOp) -> UOp:
    while u.op in (Ops.RESHAPE, Ops.STAGE) or (u.op is Ops.CAST and dtypes.is_float(u.dtype) and dtypes.is_float(u.src[0].dtype)) or \
      (u.op is Ops.PERMUTE and (kept:=[a for a in u.marg if u.src[0].shard_shape[a] != 1]) == sorted(kept)): u = u.src[0]
    return u
  for ggml_type, size in packed_sizes.items():
    if size != prod(raw.shape): continue
    expected = ggml_data_to_tensor(Tensor(raw).flatten(), int(decoded.numel()), ggml_type)
    if unwrapped(decoded.uop).key == unwrapped(expected.uop).key: break
  else: return None
  align = 1 if ggml_type == MXFP4 else 2 if ggml_type in HALFWORD_QUANTS else 4
  if (off:=raw.contiguous_view_offset()) is None or off % align or raw.buf_uop.dtype != dtypes.uint8: return None
  return ggml_type, Tensor(raw).flatten().contiguous()
