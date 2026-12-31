from __future__ import annotations
import concurrent.futures, glob, os, shutil, subprocess, time
from typing import Any, Sequence
import numpy as np

_VAAPI_DEVS_CACHE: list[str]|None = None

def parse_kv_compress(spec:str|None) -> tuple[str, int]:
  """Parses `--kv-compress` / `kv_compress` value (e.g. 'off', 'hevc', 'hevc:26', 'hevc_cpu:26', 'h264:26').
  Returns `(mode, qp)` where `mode` is '' (off), 'hevc_vaapi', 'h264_vaapi', 'hevc_cpu', or 'h264_cpu'."""
  if not spec: return "", 0
  s = str(spec).strip().lower()
  if s in ("0", "false", "off", "none", ""): return "", 0
  parts = s.split(":", 1)
  name = parts[0]
  qp = int(parts[1]) if len(parts) == 2 and parts[1] else 26
  if not 0 <= qp <= 51: raise ValueError(f"kv_compress QP must be in [0, 51], got {qp}")
  if name in ("hevc", "h265", "hevc_vaapi", "vaapi"): return "hevc_vaapi", qp
  if name in ("h264", "avc", "h264_vaapi"): return "h264_vaapi", qp
  if name in ("hevc_cpu", "x265", "libx265"): return "hevc_cpu", qp
  if name in ("h264_cpu", "x264", "libx264"): return "h264_cpu", qp
  raise ValueError(f"unsupported kv_compress mode {spec!r}; expected off, hevc[:QP], h264[:QP], hevc_cpu[:QP], or h264_cpu[:QP]")

def detect_vaapi_devices() -> list[str]:
  """Returns DRM render nodes (/dev/dri/renderD*) supporting VA-API video encode/decode."""
  global _VAAPI_DEVS_CACHE
  if (env := os.environ.get("KV_VIDEO_DEVS")):
    return [d.strip() for d in env.split(",") if d.strip()]
  if _VAAPI_DEVS_CACHE is not None: return list(_VAAPI_DEVS_CACHE)
  if shutil.which("ffmpeg") is None:
    _VAAPI_DEVS_CACHE = []
    return []
  nodes = sorted(glob.glob("/dev/dri/renderD*"))
  ok: list[str] = []
  vainfo = shutil.which("vainfo")
  for node in nodes:
    if not os.access(node, os.R_OK | os.W_OK): continue
    if vainfo is not None:
      try:
        r = subprocess.run([vainfo, "--display", "drm", "--device", node], capture_output=True, text=True, timeout=3)
        if r.returncode == 0 and "VAEntrypointEncSlice" in r.stdout and "VAEntrypointVLD" in r.stdout:
          ok.append(node)
      except Exception:
        continue
    else:
      ok.append(node)
  _VAAPI_DEVS_CACHE = ok
  return list(ok)

def _pack_chunks_nv12(chunks:np.ndarray, chunk_h:int, *, xor_sign:bool=False) -> bytes:
  """Packs `(6*N, chunk_h, 256)` uint8/int8 chunks into `N` full NV12 `(chunk_h, 1024)` frames (Y+U+V = 100% utilized)."""
  N = len(chunks) // 6
  if N <= 0: return b""
  # Y: (N, 4, chunk_h, 256) -> transpose(0, 2, 1, 3) -> (N, chunk_h, 1024)
  ch = chunks[:N * 6].view(np.uint8).reshape(N, 6, chunk_h, 256)
  if xor_sign: ch = np.bitwise_xor(ch, np.uint8(0x80))
  y = np.ascontiguousarray(ch[:, :4].transpose(0, 2, 1, 3).reshape(N, chunk_h, 1024))
  # U, V: each gets 1 chunk of (chunk_h, 256) reshaped to (2, chunk_h//2, 256) -> (chunk_h//2, 512)
  half_h = chunk_h // 2
  u = ch[:, 4].reshape(N, 2, half_h, 256).transpose(0, 2, 1, 3).reshape(N, half_h, 512)
  v = ch[:, 5].reshape(N, 2, half_h, 256).transpose(0, 2, 1, 3).reshape(N, half_h, 512)
  uv = np.empty((N, half_h, 1024), dtype=np.uint8)
  uv[:, :, 0::2] = u
  uv[:, :, 1::2] = v
  # Concatenate Y and UV per frame: (N, chunk_h + half_h, 1024)
  return np.ascontiguousarray(np.concatenate([y, uv], axis=1)).tobytes()

def _unpack_nv12_chunks(raw:bytes, n_frames:int, chunk_h:int) -> np.ndarray:
  """Unpacks `n_frames` NV12 `(chunk_h, 1024)` frames back into `(6*n_frames, chunk_h, 256)` uint8 chunks."""
  half_h = chunk_h // 2
  frames = np.frombuffer(raw, dtype=np.uint8).reshape(n_frames, chunk_h + half_h, 1024)
  y = frames[:, :chunk_h, :]
  uv = frames[:, chunk_h:, :]
  out = np.empty((n_frames, 6, chunk_h, 256), dtype=np.uint8)
  out[:, :4] = y.reshape(n_frames, chunk_h, 4, 256).transpose(0, 2, 1, 3)
  u = uv[:, :, 0::2].reshape(n_frames, half_h, 2, 256).transpose(0, 2, 1, 3).reshape(n_frames, chunk_h, 256)
  v = uv[:, :, 1::2].reshape(n_frames, half_h, 2, 256).transpose(0, 2, 1, 3).reshape(n_frames, chunk_h, 256)
  out[:, 4] = u
  out[:, 5] = v
  return out.reshape(n_frames * 6, chunk_h, 256)

def _encode_slice(raw_nv12:bytes, *, chunk_h:int, mode:str, qp:int, dev:str|None) -> bytes:
  fmt = "hevc" if "hevc" in mode else "h264"
  if mode.endswith("_vaapi"):
    assert dev is not None
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-vaapi_device", dev,
           "-f", "rawvideo", "-pix_fmt", "nv12", "-s", f"1024x{chunk_h}", "-color_range", "pc", "-i", "pipe:0",
           "-vf", "format=nv12,hwupload", "-c:v", mode, "-rc_mode", "CQP", "-qp", str(qp),
           "-g", "1", "-bf", "0", "-color_range", "pc", "-f", fmt, "pipe:1"]
  elif mode == "hevc_cpu":
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "nv12", "-s", f"1024x{chunk_h}", "-color_range", "pc", "-i", "pipe:0",
           "-c:v", "libx265", "-preset", "ultrafast", "-x265-params", f"log-level=error:qp={qp}:keyint=1:aq-mode=0:no-deblock=1:no-sao=1",
           "-color_range", "pc", "-f", "hevc", "pipe:1"]
  else:
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "nv12", "-s", f"1024x{chunk_h}", "-color_range", "pc", "-i", "pipe:0",
           "-c:v", "libx264", "-preset", "ultrafast", "-qp", str(qp), "-x264-params", "keyint=1:aq-mode=0:no-deblock=1",
           "-color_range", "pc", "-f", "h264", "pipe:1"]
  p = subprocess.run(cmd, input=raw_nv12, capture_output=True, check=True)
  return p.stdout

def _decode_slice(bitstream:bytes, *, mode:str, dev:str|None) -> bytes:
  fmt = "hevc" if "hevc" in mode else "h264"
  if mode.endswith("_vaapi") and dev is not None:
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-hwaccel", "vaapi", "-hwaccel_device", dev,
           "-hwaccel_output_format", "vaapi", "-f", fmt, "-i", "pipe:0",
           "-vf", "hwdownload,format=nv12", "-f", "rawvideo", "-pix_fmt", "nv12", "pipe:1"]
  else:
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", fmt, "-i", "pipe:0",
           "-f", "rawvideo", "-pix_fmt", "nv12", "pipe:1"]
  p = subprocess.run(cmd, input=bitstream, capture_output=True, check=True)
  return p.stdout

def compress_kv_blobs(kv_blobs:list[list[memoryview]], int8_indices:Sequence[int], *,
                      n_pages:int, page_size:int=64, mode:str="hevc_vaapi", qp:int=26,
                      min_bytes:int=4 * 1024 * 1024, devices:Sequence[str]|None=None) -> tuple[list[list[memoryview]], dict[str, Any]|None, int, int, float]:
  """Compresses eligible int8 paged KV blobs in `kv_blobs` using parallel hardware VCE 4.0 / HEVC (or CPU fallback).
  Returns `(new_kv_blobs, codec_meta, raw_bytes, comp_bytes, elapsed_ms)`. On skip/ineligible, returns `(kv_blobs, None, 0, 0, 0.0)`."""
  if not mode or not int8_indices or n_pages <= 0:
    return kv_blobs, None, 0, 0, 0.0
  rows_per_plane = n_pages * page_size
  eligible: list[tuple[int, int, int]] = []  # (blob_idx, n_planes, orig_nbytes)
  raw_bytes = 0
  for idx in int8_indices:
    if not (0 <= idx < len(kv_blobs)) or len(kv_blobs[idx]) != 1: continue
    sz = kv_blobs[idx][0].nbytes
    plane_bytes = rows_per_plane * 256
    if sz <= 0 or sz % plane_bytes != 0: continue
    n_planes = sz // plane_bytes
    if n_planes < 1: continue
    eligible.append((idx, n_planes, sz))
    raw_bytes += sz
  if not eligible or raw_bytes < min_bytes:
    return kv_blobs, None, 0, 0, 0.0

  use_vaapi = mode.endswith("_vaapi")
  devs: list[str|None] = list(devices) if devices is not None else (detect_vaapi_devices() if use_vaapi else [None])
  if use_vaapi and not devs:
    return kv_blobs, None, 0, 0, 0.0

  t0 = time.perf_counter()
  # Choose chunk height aligned to 64 (HEVC CTU) to minimize padding overhead on both 5K and 100K+ prompts.
  chunk_h = 1024 if rows_per_plane >= 4096 else (512 if rows_per_plane >= 1024 else 256)
  chunks_per_plane = (rows_per_plane + chunk_h - 1) // chunk_h
  padded_rows = chunks_per_plane * chunk_h

  # Gather all (n_planes, padded_rows, 256) raw int8 views (defer XOR 0x80 shift into parallel worker threads, zero int16!)
  total_chunks = sum(n_planes * chunks_per_plane for _, n_planes, _ in eligible)
  n_frames = (total_chunks + 5) // 6
  chunks_cat = np.zeros((n_frames * 6, chunk_h, 256), dtype=np.int8)  # 0 in int8 == 128 after ^0x80!
  cur_ch = 0
  for idx, n_planes, _ in eligible:
    arr = np.frombuffer(kv_blobs[idx][0], dtype=np.int8).reshape(n_planes, rows_per_plane, 256)
    cnt = n_planes * chunks_per_plane
    if padded_rows == rows_per_plane:
      chunks_cat[cur_ch : cur_ch + cnt] = arr.reshape(cnt, chunk_h, 256)
    else:
      dst = chunks_cat[cur_ch : cur_ch + cnt].reshape(n_planes, padded_rows, 256)
      dst[:, :rows_per_plane, :] = arr
    cur_ch += cnt

  # Split frames evenly across available GPUs (or 1 worker for CPU mode)
  n_workers = min(len(devs), n_frames) if devs else 1
  base_f, rem_f = divmod(n_frames, n_workers)
  splits: list[tuple[int, int]] = []
  cur = 0
  for w in range(n_workers):
    cnt = base_f + (1 if w < rem_f else 0)
    splits.append((cur, cur + cnt))
    cur += cnt

  def _run_enc(w:int) -> bytes:
    a, b = splits[w]
    raw_nv12 = _pack_chunks_nv12(chunks_cat[a * 6 : b * 6], chunk_h, xor_sign=True)
    return _encode_slice(raw_nv12, chunk_h=chunk_h, mode=mode, qp=qp, dev=devs[w] if use_vaapi else None)

  if n_workers == 1:
    bitstreams = [_run_enc(0)]
  else:
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
      bitstreams = list(ex.map(_run_enc, range(n_workers)))

  comp_bytes = sum(len(bs) for bs in bitstreams)
  if comp_bytes <= 0 or comp_bytes >= raw_bytes:
    return kv_blobs, None, 0, 0, 0.0

  # Store bitstreams in first eligible slot of kv_blobs (preserves DiskPrefixStore binary format automatically!)
  new_kv: list[list[memoryview]] = list(kv_blobs)
  first_idx = eligible[0][0]
  new_kv[first_idx] = [memoryview(bs) for bs in bitstreams]
  for idx, _, _ in eligible[1:]:
    new_kv[idx] = []

  codec_meta: dict[str, Any] = {
    "v": 1,
    "mode": mode,
    "qp": int(qp),
    "indices": [idx for idx, _, _ in eligible],
    "n_planes": [np_ for _, np_, _ in eligible],
    "rows_per_plane": int(rows_per_plane),
    "chunk_h": int(chunk_h),
    "chunks_per_plane": int(chunks_per_plane),
    "total_chunks": int(total_chunks),
    "splits": [list(sp) for sp in splits],
    "raw_bytes": int(raw_bytes),
    "comp_bytes": int(comp_bytes),
  }
  return new_kv, codec_meta, raw_bytes, comp_bytes, (time.perf_counter() - t0) * 1e3

def decompress_kv_blobs(kv_blobs:list[list[memoryview]], codec_meta:dict[str, Any], *,
                        devices:Sequence[str]|None=None) -> tuple[list[list[memoryview]], float]:
  """Decompresses HEVC/H.264 video-compressed int8 KV blobs back into exact original `kv_blobs` memoryviews."""
  t0 = time.perf_counter()
  mode = str(codec_meta["mode"])
  indices: list[int] = list(codec_meta["indices"])
  n_planes_list: list[int] = list(codec_meta["n_planes"])
  rows_per_plane = int(codec_meta["rows_per_plane"])
  chunk_h = int(codec_meta["chunk_h"])
  chunks_per_plane = int(codec_meta["chunks_per_plane"])
  total_chunks = int(codec_meta["total_chunks"])
  splits: list[tuple[int, int]] = [(int(a), int(b)) for a, b in codec_meta["splits"]]

  bitstreams = [bytes(mv) for mv in kv_blobs[indices[0]]]
  assert len(bitstreams) == len(splits), f"bitstream count {len(bitstreams)} != splits {len(splits)}"

  use_vaapi = mode.endswith("_vaapi")
  devs: list[str|None] = list(devices) if devices is not None else (detect_vaapi_devices() if use_vaapi else [None])
  n_workers = len(bitstreams)
  dec_devs: list[str|None] = [(devs[w % len(devs)] if (use_vaapi and devs) else None) for w in range(n_workers)]

  def _run_dec(w:int) -> np.ndarray:
    a, b = splits[w]
    raw_nv12 = _decode_slice(bitstreams[w], mode=mode, dev=dec_devs[w])
    return _unpack_nv12_chunks(raw_nv12, b - a, chunk_h)

  if n_workers == 1:
    parts = [_run_dec(0)]
  else:
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
      parts = list(ex.map(_run_dec, range(n_workers)))

  rec_u8 = np.concatenate(parts, axis=0)[:total_chunks]
  np.maximum(rec_u8, np.uint8(1), out=rec_u8)
  np.bitwise_xor(rec_u8, np.uint8(0x80), out=rec_u8)
  rec_i8 = rec_u8.view(np.int8)

  out_kv: list[list[memoryview]] = list(kv_blobs)
  cur = 0
  for idx, n_planes in zip(indices, n_planes_list):
    cnt = n_planes * chunks_per_plane
    sub = rec_i8[cur : cur + cnt].reshape(n_planes, chunks_per_plane * chunk_h, 256)[:, :rows_per_plane, :]
    cur += cnt
    buf = bytearray(np.ascontiguousarray(sub).tobytes())
    out_kv[idx] = [memoryview(buf)]
  return out_kv, (time.perf_counter() - t0) * 1e3
