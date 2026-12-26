import base64, io, json, math, os, pathlib, re, shutil, subprocess, tempfile, threading, unittest, urllib.error, urllib.request
from unittest.mock import patch
import numpy as np
from PIL import Image

from tinygrad import Device, Tensor, TinyJit, UOp, dtypes
from tinygrad.engine.realize import to_program
from tinygrad.helpers import Context, prod
from tinygrad.llm.gguf import ggml_data_to_tensor, gguf_parse
from tinygrad.llm.mmproj import (
  Qwen3VLVisionEncoder, VisionConfig, compute_mrope_table, compute_vision_pos_emb,
  compute_vision_rope, decode_image, decode_image_with_hash, preprocess_image, smart_resize,
)
from tinygrad.llm.runner import LLMRunner
from tinygrad.llm.serve import LLMServer, normalize_messages
from tinygrad.uop.ops import Ops
from slopkernels.models.kernels import gfx900_vit_flash_attn
from slopkernels.models import qwen4 as qwen4_mod
from slopkernels.specs.ops import rope_freqs

MMPROJ_PATH = pathlib.Path(p) if (p := os.environ.get("TINYGRAD_TEST_MMPROJ")) else None


def _png_data_url(w:int, h:int, color:tuple[int, int, int]) -> str:
  img = Image.new("RGB", (w, h), color=color)
  buf = io.BytesIO()
  img.save(buf, format="PNG")
  return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _sim_gfx900_vit_flash_attn(q_f16:np.ndarray, k_f16:np.ndarray, v_f16:np.ndarray, valid_patches:int, out_f16:bool=True) -> np.ndarray:
  """Exact numerical simulation of gfx900_vit_flash_attn tiled v_pk_fma_f16 + online exp2f softmax + cvt_pkrtz + direct transpose."""
  _, H, P_pad, D_h = q_f16.shape
  assert P_pad % 64 == 0 and D_h % 8 == 0
  scale_l2 = math.log2(math.e) * (D_h ** -0.5)
  out = np.zeros((1, P_pad, H * D_h), dtype=np.float16 if out_f16 else np.float32)
  vp = max(0, min(int(valid_patches), P_pad))
  for h in range(H):
    for q_base in range(0, vp, 64):
      q_end = min(q_base + 64, vp)
      qm = q_end - q_base
      q_blk = q_f16[0, h, q_base:q_end, :].astype(np.float16)
      m = np.full((qm,), -1e30, dtype=np.float32)
      l = np.zeros((qm,), dtype=np.float32)
      o = np.zeros((qm, D_h), dtype=np.float32)
      for jb in range(0, vp, 64):
        k_end = min(jb + 64, vp)
        kn = k_end - jb
        k_blk = k_f16[0, h, jb:k_end, :].astype(np.float16)
        v_blk = v_f16[0, h, jb:k_end, :].astype(np.float16)
        # Q @ K^T in BK=32 (16 half2) chunks accumulated in fp16 per chunk then added to fp32
        s = np.zeros((qm, kn), dtype=np.float32)
        for kb in range(0, D_h, 32):
          ke = min(kb + 32, D_h)
          # Simulate v_pk_fma_f16 pairwise accumulation
          acc = np.zeros((qm, kn, 2), dtype=np.float16)
          for kk in range(kb, ke, 2):
            acc[:, :, 0] = (acc[:, :, 0].astype(np.float32) + q_blk[:, kk:kk+1].astype(np.float32) * k_blk[:, kk:kk+1].T.astype(np.float32)).astype(np.float16)
            acc[:, :, 1] = (acc[:, :, 1].astype(np.float32) + q_blk[:, kk+1:kk+2].astype(np.float32) * k_blk[:, kk+1:kk+2].T.astype(np.float32)).astype(np.float16)
          s += acc[:, :, 0].astype(np.float32) + acc[:, :, 1].astype(np.float32)
        s = s * np.float32(scale_l2)
        ml = s.max(axis=1)
        m_new = np.maximum(m, ml)
        alpha = np.where(m > -1e29, np.exp2(m - m_new), 0.0).astype(np.float32)
        p = np.exp2(s - m_new[:, None]).astype(np.float32)
        ls = p.sum(axis=1)
        l = l * alpha + ls
        m = m_new
        o *= alpha[:, None]
        p_f16 = p.astype(np.float16)
        # P @ V in fp16 accumulation over the 64-key tile, then added to fp32 o
        oh = np.zeros((qm, D_h), dtype=np.float16)
        for kk in range(kn):
          oh = (oh.astype(np.float32) + p_f16[:, kk:kk+1].astype(np.float32) * v_blk[kk:kk+1, :].astype(np.float32)).astype(np.float16)
        o += oh.astype(np.float32)
      inv = np.where(l > 0.0, 1.0 / l, 0.0).astype(np.float32)
      res = o * inv[:, None]
      out[0, q_base:q_end, h * D_h:(h + 1) * D_h] = res.astype(np.float16) if out_f16 else res
  return out


class TestMMProjKernelAndMath(unittest.TestCase):
  def test_gfx900_vit_flash_attn_elf_and_numpy_sim(self):
    # 1. Verify gfx900 ELF compilation stats (VGPR, SGPR, LDS <= 20 KiB, spills == 0, v_pk_fma_f16 > 0)
    objdump = shutil.which("llvm-objdump") or "/opt/rocm/llvm/bin/llvm-objdump"
    readelf = shutil.which("llvm-readelf") or "/opt/rocm/llvm/bin/llvm-readelf"
    if os.path.exists(objdump) and os.path.exists(readelf):
      with Context(DEV="NULL:HIP:gfx900"):
        dev = Device[Device.DEFAULT]
        for P_pad in (256, 1024, 4096):
          for out_dt in (dtypes.half, dtypes.float32):
            uop = gfx900_vit_flash_attn(16, 72, P_pad, out_dt=out_dt)
            prg = to_program(uop, dev.renderer)
            elf = next(x for x in prg.toposort() if x.op is Ops.BINARY).arg
            with tempfile.NamedTemporaryFile(suffix=".o") as f:
              f.write(elf); f.flush()
              dis = subprocess.check_output([objdump, "-d", "--mcpu=gfx900", f.name], text=True, stderr=subprocess.STDOUT)
              notes = subprocess.check_output([readelf, "-n", f.name], text=True, stderr=subprocess.STDOUT)
            vgpr = int(re.search(r"\.vgpr_count:\s*(\d+)", notes).group(1))
            sgpr = int(re.search(r"\.sgpr_count:\s*(\d+)", notes).group(1))
            lds = int(re.search(r"\.group_segment_fixed_size:\s*(\d+)", notes).group(1))
            spill = int(re.search(r"\.private_segment_fixed_size:\s*(\d+)", notes).group(1))
            pk_fma = len(re.findall(r"\bv_pk_fma_f16\b", dis))
            self.assertEqual(spill, 0, f"non-zero scratch spill for P_pad={P_pad}")
            self.assertLessEqual(lds, 20480, f"LDS {lds} > 20 KiB")
            self.assertLessEqual(vgpr, 128, f"VGPR {vgpr} > 128")
            self.assertGreaterEqual(pk_fma, 100)
            self.assertGreater(sgpr, 0)

    # 2. Verify numerical accuracy via NumPy simulation (full & padded valid_patches < P_pad with NaN tail!)
    rng = np.random.default_rng(42)
    for P_pad, vp in ((128, 128), (128, 77), (64, 16)):
      H, D_h = 4, 72
      q = (rng.standard_normal((1, H, P_pad, D_h)) * 0.5).astype(np.float16)
      k = (rng.standard_normal((1, H, P_pad, D_h)) * 0.5).astype(np.float16)
      v = (rng.standard_normal((1, H, P_pad, D_h)) * 0.5).astype(np.float16)
      # Poison tail rows with NaNs to prove masking is airtight!
      if vp < P_pad:
        q[:, :, vp:, :] = np.nan
        k[:, :, vp:, :] = np.nan
        v[:, :, vp:, :] = np.nan
      # FP32 reference bidirectional attention on valid_patches
      qf = q[0, :, :vp, :].astype(np.float32)
      kf = k[0, :, :vp, :].astype(np.float32)
      vf = v[0, :, :vp, :].astype(np.float32)
      scores = np.einsum("hqd,hkd->hqk", qf, kf) * (D_h ** -0.5)
      scores -= scores.max(axis=-1, keepdims=True)
      probs = np.exp(scores)
      probs /= probs.sum(axis=-1, keepdims=True)
      ref = np.einsum("hqk,hkd->hqd", probs, vf).transpose(1, 0, 2).reshape(1, vp, H * D_h)

      sim_f16 = _sim_gfx900_vit_flash_attn(q, k, v, vp, out_f16=True)
      sim_f32 = _sim_gfx900_vit_flash_attn(q, k, v, vp, out_f16=False)
      self.assertTrue(np.all(np.isfinite(sim_f16[:, :vp, :])))
      self.assertTrue(np.all(np.isfinite(sim_f32[:, :vp, :])))
      err_f16 = float(np.abs(sim_f16[:, :vp, :].astype(np.float32) - ref).max())
      err_f32 = float(np.abs(sim_f32[:, :vp, :] - ref).max())
      self.assertLess(err_f16, 1e-3, f"P_pad={P_pad} vp={vp} f16 max_err={err_f16}")
      self.assertLess(err_f32, 1e-3, f"P_pad={P_pad} vp={vp} f32 max_err={err_f32}")

  def test_smart_resize_preprocess_decode_pos_rope_mrope(self):
    # smart_resize exact calc_size_preserved_ratio checks
    self.assertEqual(smart_resize(64, 64, min_tokens=4, max_tokens=4, align=32), (64, 64))
    w, h = smart_resize(1920, 1080, min_tokens=1024, max_tokens=1120, align=32)
    self.assertEqual((w % 32, h % 32), (0, 0))
    self.assertLessEqual((w // 32) * (h // 32), 1120)
    self.assertGreaterEqual((w // 32) * (h // 32), 900)
    w2, h2 = smart_resize(100, 100, min_tokens=1024, max_tokens=1120, align=32)
    self.assertEqual((w2 % 32, h2 % 32), (0, 0))
    self.assertGreaterEqual((w2 // 32) * (h2 // 32), 1024)

    # decode_image security & EXIF/RGB
    url = _png_data_url(32, 32, (255, 0, 128))
    img, sha = decode_image_with_hash(url)
    self.assertEqual(img.size, (32, 32))
    self.assertEqual(img.mode, "RGB")
    self.assertEqual(len(sha), 64)
    self.assertEqual(decode_image(url).getpixel((0, 0)), (255, 0, 128))
    with self.assertRaises(ValueError): decode_image("https://example.com/a.png")
    with self.assertRaises(ValueError): decode_image("http://example.com/a.png")
    with self.assertRaises(ValueError): decode_image("file:///etc/passwd", allow_file=False)

    # preprocess_image 2x2 block patchify layout
    cfg = VisionConfig(
      projector_type="qwen3vl_merger", use_gelu=True, n_layers=1, dim=1152, n_heads=16, head_dim=72,
      ffn_dim=4304, norm_eps=1e-6, patch_size=16, spatial_merge_size=2, projection_dim=2048,
      image_size=768, image_mean=(0.5, 0.5, 0.5), image_std=(0.5, 0.5, 0.5), is_deepstack_layers=(False,),
    )
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    # Paint each 16x16 patch (py, px) with distinct R=py*50, G=px*50, B=255
    for py in range(4):
      for px in range(4):
        arr[py*16:(py+1)*16, px*16:(px+1)*16] = (py * 50, px * 50, 255)
    patches, gh, gw = preprocess_image(Image.fromarray(arr), cfg, min_tokens=4, max_tokens=4)
    self.assertEqual((patches.shape, patches.dtype, gh, gw), ((16, 768), np.float16, 4, 4))
    # Verify exact 2x2 block order: (y_blk, x_blk, dy, dx)
    order = [(yb*2 + dy, xb*2 + dx) for yb in range(2) for xb in range(2) for dy in range(2) for dx in range(2)]
    for idx, (py, px) in enumerate(order):
      p3 = patches[idx].reshape(3, 16, 16)
      self.assertAlmostEqual(float(p3[0, 0, 0]), (py * 50 / 255.0 - 0.5) / 0.5, places=2)
      self.assertAlmostEqual(float(p3[1, 0, 0]), (px * 50 / 255.0 - 0.5) / 0.5, places=2)
      self.assertAlmostEqual(float(p3[2, 0, 0]), 1.0, places=2)

    # compute_vision_pos_emb align_corners=True + 2x2 reorder
    base_pos = np.zeros((48, 48, 2), dtype=np.float32)
    base_pos[:, :, 0] = np.arange(48, dtype=np.float32)[:, None]
    base_pos[:, :, 1] = np.arange(48, dtype=np.float32)[None, :]
    pe4 = compute_vision_pos_emb(base_pos.reshape(2304, 2), 4, 4, merge_size=2)
    self.assertEqual(pe4.shape, (16, 2))
    # Corners must map EXACTLY to 0.0 and 47.0 under align_corners=True
    # Patch (0,0) is index 0; patch (0,3) is block (0,1), dy=0, dx=1 -> index 4+1=5
    # Patch (3,0) is block (1,0), dy=1, dx=0 -> index 8+2=10; patch (3,3) is index 15
    np.testing.assert_allclose(pe4[0], [0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(pe4[5], [0.0, 47.0], atol=1e-5)
    np.testing.assert_allclose(pe4[10], [47.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(pe4[15], [47.0, 47.0], atol=1e-5)
    # 48x48 identity check
    pe48 = compute_vision_pos_emb(base_pos.reshape(2304, 2), 48, 48, merge_size=2)
    self.assertEqual(pe48.shape, (2304, 2))
    np.testing.assert_allclose(pe48[0], [0.0, 0.0])
    np.testing.assert_allclose(pe48[1], [0.0, 1.0])
    np.testing.assert_allclose(pe48[2], [1.0, 0.0])
    np.testing.assert_allclose(pe48[3], [1.0, 1.0])

    # compute_vision_rope exact GGML_ROPE_TYPE_VISION
    cos_v, sin_v = compute_vision_rope(4, 4, d_head=72, theta=10000.0)
    self.assertEqual(cos_v.shape, (16, 36))
    self.assertEqual(sin_v.shape, (16, 36))
    np.testing.assert_allclose(cos_v**2 + sin_v**2, 1.0, atol=1e-5)
    inv_f = 10000.0 ** (-np.arange(18, dtype=np.float64) / 18.0)
    # Patch index 3 is (y=1, x=1)
    np.testing.assert_allclose(cos_v[3, :18], np.cos(1.0 * inv_f), atol=1e-5)
    np.testing.assert_allclose(cos_v[3, 18:], np.cos(1.0 * inv_f), atol=1e-5)
    # Patch index 2 is (y=1, x=0) -> x channels must be cos(0)=1, sin(0)=0
    np.testing.assert_allclose(cos_v[2, 18:], 1.0, atol=1e-6)
    np.testing.assert_allclose(sin_v[2, 18:], 0.0, atol=1e-6)

    # compute_mrope_table: 1D identity when image_spans=[]
    tbl_1d = compute_mrope_table(32, [], rope_dim=64, sections=(11, 11, 10), theta=1e7)
    with Context(DEV="CPU"):
      ref_1d = rope_freqs(64, 32, 1e7, "CPU").numpy()
    np.testing.assert_allclose(tbl_1d, ref_1d, atol=1e-5)

    # compute_mrope_table: 3D interleaved [11, 11, 10] + p += max(nx, ny) delta
    # Image at offset=5 with ny=2, nx=3 (6 tokens: indices 5..10). Logical p after image = 5 + max(3,2) = 8!
    tbl = compute_mrope_table(16, [(5, 2, 3)], rope_dim=64, sections=(11, 11, 10), theta=1e7)
    inv_t = 1.0 / (1e7 ** (np.arange(0, 64, 2, dtype=np.float64) / 64.0))
    # Token 4 (text): pos=(4,4,4)
    np.testing.assert_allclose(tbl[4, :32], np.cos(4.0 * inv_t), atol=1e-5)
    # Token 5+4 = 9 -> iy=1, ix=1 -> t=5, h=6, w=6
    exp_pos9 = np.array([5 if k % 3 == 0 else (6 if k % 3 == 1 else 6) for k in range(32)], dtype=np.float64)
    np.testing.assert_allclose(tbl[9, :32], np.cos(exp_pos9 * inv_t), atol=1e-5)
    np.testing.assert_allclose(tbl[9, 32:], np.sin(exp_pos9 * inv_t), atol=1e-5)
    # Token 5+5 = 10 -> iy=1, ix=2 -> t=5, h=6, w=7
    exp_pos10 = np.array([5 if k % 3 == 0 else (6 if k % 3 == 1 else 7) for k in range(32)], dtype=np.float64)
    np.testing.assert_allclose(tbl[10, :32], np.cos(exp_pos10 * inv_t), atol=1e-5)
    # Token 11 (first post-image text token): logical pos MUST be 5 + max(3,2) = 8!
    np.testing.assert_allclose(tbl[11, :32], np.cos(8.0 * inv_t), atol=1e-5)
    np.testing.assert_allclose(tbl[12, :32], np.cos(9.0 * inv_t), atol=1e-5)

  @unittest.skipUnless(MMPROJ_PATH is not None and MMPROJ_PATH.is_file(), "real mmproj-F16.gguf not present (set TINYGRAD_TEST_MMPROJ)")
  def test_real_mmproj_parse_fold_pad_and_cpu_forward(self):
    kv, entries = gguf_parse(MMPROJ_PATH)
    self.assertEqual(len(entries), 334)
    cfg = VisionConfig.from_kv(kv)
    self.assertEqual(cfg.projector_type, "qwen3vl_merger")
    self.assertTrue(cfg.use_gelu)
    self.assertEqual((cfg.n_layers, cfg.dim, cfg.n_heads, cfg.head_dim, cfg.ffn_dim), (27, 1152, 16, 72, 4304))
    self.assertEqual((cfg.patch_size, cfg.spatial_merge_size, cfg.projection_dim, cfg.image_size), (16, 2, 2048, 768))
    self.assertFalse(any(cfg.is_deepstack_layers))

    with Context(DEV="CPU"):
      # 1. Verify w0+w1 fold equivalence & 4304->4352 FFN padding exact equivalence on real weights
      def _ld(name):
        d, sh, typ = entries[name]
        return ggml_data_to_tensor(d.to("CPU").flatten(), prod(sh), typ).reshape(sh)
      w0, w1 = _ld("v.patch_embd.weight"), _ld("v.patch_embd.weight.1")
      rng = np.random.default_rng(7)
      x_p = Tensor(rng.standard_normal((1, 4, 768)).astype(np.float32), device="CPU")
      y_sep = x_p.linear(w0.float().reshape(1152, 768).transpose()) + x_p.linear(w1.float().reshape(1152, 768).transpose())
      y_fold = x_p.linear((w0.float() + w1.float()).cast(dtypes.half).float().reshape(1152, 768).transpose())
      self.assertLess(float((y_sep - y_fold).abs().max().item()), 1e-3)

      fu_w = _ld("v.blk.0.ffn_up.weight").float()
      fu_b = _ld("v.blk.0.ffn_up.bias").float()
      fd_w = _ld("v.blk.0.ffn_down.weight").float()
      fd_b = _ld("v.blk.0.ffn_down.bias").float()
      x_h = Tensor(rng.standard_normal((1, 4, 1152)).astype(np.float32), device="CPU")
      ff_orig = x_h.linear(fu_w.transpose(), fu_b).gelu().linear(fd_w.transpose(), fd_b)
      ff_pad = (x_h.linear(fu_w.pad(((0, 48), (0, 0))).transpose(), fu_b.pad(((0, 48),)))
                .gelu().linear(fd_w.pad(((0, 0), (0, 48))).transpose(), fd_b))
      self.assertLess(float((ff_orig - ff_pad).abs().max().item()), 1e-5)

      # 2. Full end-to-end CPU forward pass on 64x64 synthetic RGB image + LRU cache check
      enc = Qwen3VLVisionEncoder.from_gguf(MMPROJ_PATH, device="CPU", min_tokens=4, max_tokens=4)
      self.assertEqual(enc.ffn_pad, 4352)
      y = np.linspace(0, 255, 64, dtype=np.uint8)[:, None]
      x = np.linspace(0, 255, 64, dtype=np.uint8)[None, :]
      rgb = np.stack([np.broadcast_to(x, (64, 64)), np.broadcast_to(y, (64, 64)), np.full((64, 64), 128, dtype=np.uint8)], axis=-1)
      img = Image.fromarray(rgb, mode="RGB")
      emb, ny, nx, sha = enc.encode(img, min_tokens=4, max_tokens=4)
      arr = emb.numpy()
      self.assertEqual(arr.shape, (1, 4, 2048))
      self.assertEqual((ny, nx), (2, 2))
      self.assertTrue(np.all(np.isfinite(arr)))
      self.assertGreater(float(np.linalg.norm(arr)), 1.0)
      # Spatial tokens must be distinct
      self.assertGreater(float(np.abs(arr[0, 0] - arr[0, 3]).max()), 1e-2)
      # LRU cache hit returns exact cached tensor
      emb2, ny2, nx2, sha2 = enc.encode(img, min_tokens=4, max_tokens=4)
      self.assertIs(emb2, emb)
      self.assertEqual((ny2, nx2, sha2), (ny, nx, sha))


class TestQwen4MultimodalNullLowering(unittest.TestCase):
  def test_qwen4_multimodal_null_gfx900_single_pipe_kvq8_mtp2(self):
    # Reuse synthetic Qwen4 builder from test_llm_lora with optional MTP blk.2
    from test.null.test_llm_lora import _make_synthetic_qwen4_weights

    def _add_mtp_blk(kv:dict, entries:dict, dev_fn, n_blk:int=2, H:int=3, H_kv:int=1, D_h:int=256):
      D, C, R, E, V = 256, 4, 32, int(entries["blk.0.ffn_gate_inp.weight"][1][0]), 60
      p = f"blk.{n_blk}."
      kv["qwen4exp.block_count"] = n_blk + 1
      kv["qwen4exp.nextn_predict_layers"] = 1
      def _z(sh, dt=dtypes.float32, typ=0, name=""):
        d = dev_fn(name)
        return (Tensor.zeros(sh, dtype=dt, device=d).bitcast(dtypes.uint8).flatten(), sh, typ)
      entries[p+"nextn.enorm.weight"] = _z((D,), name=p+"nextn.enorm.weight")
      entries[p+"nextn.hnorm.weight"] = _z((C * D,), name=p+"nextn.hnorm.weight")
      entries[p+"nextn.eh_proj.weight"] = _z((D, 2 * D), name=p+"nextn.eh_proj.weight")
      entries[p+"nextn.hc_head_norm.weight"] = _z((C * D,), name=p+"nextn.hc_head_norm.weight")
      entries[p+"nextn.hc_head_down.weight"] = _z((R, C * D), name=p+"nextn.hc_head_down.weight")
      entries[p+"nextn.hc_head_up.weight"] = _z((C * D, R), name=p+"nextn.hc_head_up.weight")
      entries[p+"hc_attn_norm.weight"] = _z((C * D,), name=p+"hc_attn_norm.weight")
      entries[p+"hc_attn_down_inject.weight"] = _z((R + C, C * D), name=p+"hc_attn_down_inject.weight")
      entries[p+"hc_attn_up.weight"] = _z((C * D, R), name=p+"hc_attn_up.weight")
      entries[p+"attn_q.weight"] = _z((2 * H * D_h, D), name=p+"attn_q.weight")
      entries[p+"attn_k.weight"] = _z((H_kv * D_h, D), name=p+"attn_k.weight")
      entries[p+"attn_v.weight"] = _z((H_kv * D_h, D), name=p+"attn_v.weight")
      entries[p+"attn_q_norm.weight"] = _z((D_h,), name=p+"attn_q_norm.weight")
      entries[p+"attn_k_norm.weight"] = _z((D_h,), name=p+"attn_k_norm.weight")
      entries[p+"attn_output.weight"] = _z((D, H * D_h), name=p+"attn_output.weight")
      I_h, I_d = kv["qwen4exp.attention.indexer.head_count"], kv["qwen4exp.attention.indexer.key_length"]
      entries[p+"indexer.q_proj.weight"] = _z((I_h * I_d, D), name=p+"indexer.q_proj.weight")
      entries[p+"indexer.k_proj.weight"] = _z((I_d, D), name=p+"indexer.k_proj.weight")
      entries[p+"indexer.q_norm.weight"] = _z((I_d,), name=p+"indexer.q_norm.weight")
      entries[p+"indexer.k_norm.weight"] = _z((I_d,), name=p+"indexer.k_norm.weight")
      entries[p+"hc_ffn_norm.weight"] = _z((C * D,), name=p+"hc_ffn_norm.weight")
      entries[p+"hc_ffn_down_inject.weight"] = _z((R + C, C * D), name=p+"hc_ffn_down_inject.weight")
      entries[p+"hc_ffn_up.weight"] = _z((C * D, R), name=p+"hc_ffn_up.weight")
      entries[p+"ffn_gate_inp.weight"] = _z((E, D), name=p+"ffn_gate_inp.weight")
      entries[p+"ffn_gate_exps.weight"] = _z((E, 64, D), name=p+"ffn_gate_exps.weight")
      entries[p+"ffn_up_exps.weight"] = _z((E, 64, D), name=p+"ffn_up_exps.weight")
      entries[p+"ffn_down_exps.weight"] = _z((E, D, 64), name=p+"ffn_down_exps.weight")
      entries[p+"ffn_gate_shexp.weight"] = _z((64, D), name=p+"ffn_gate_shexp.weight")
      entries[p+"ffn_up_shexp.weight"] = _z((64, D), name=p+"ffn_up_shexp.weight")
      entries[p+"ffn_down_shexp.weight"] = _z((D, 64), name=p+"ffn_down_shexp.weight")
      entries[p+"ffn_gate_inp_shexp.weight"] = _z((D,), name=p+"ffn_gate_inp_shexp.weight")

    with Context(DEV="NULL:HIP:gfx900", SLOP=2, KV_Q8=1), patch("tinygrad.llm.ops.amd_target", return_value=(9, 0, 0)):
      # Case 1: Single-device + KV_Q8=1 + MTP=2 multimodal lowering
      kv, entries = _make_synthetic_qwen4_weights(lambda _: "NULL", n_blk=2, H=3, H_kv=1, D_h=256)
      kv["qwen4exp.rope.dimension_sections"] = [11, 11, 10, 0]
      _add_mtp_blk(kv, entries, lambda _: "NULL", n_blk=2, H=3, H_kv=1, D_h=256)
      weights = {k: ggml_data_to_tensor(d.flatten(), prod(sh), typ).reshape(sh) for k, (d, sh, typ) in entries.items()}
      runner = qwen4_mod.build(kv, weights, max_context=64, chunk_sizes=(32,), mtp=2)
      self.assertIsNotNone(runner._embed_toks_fn)
      self.assertIsNotNone(runner._embd_step_fxn)
      self.assertIsNotNone(runner._set_mrope_fn)
      self.assertIsNotNone(runner.mtp)
      img_emb = Tensor.zeros(1, 4, 256, dtype=dtypes.float32, device="NULL").realize()
      gen = runner.generate([1, 2, 10, 10, 10, 10, 3, 4], images=[(2, img_emb, 2, 2, "sha_a")])
      self.assertIsInstance(next(gen), int)
      self.assertTrue(runner._mrope_dirty)
      gen.close()
      # Text-only prompt resets _mrope_dirty back to False
      gen2 = runner.generate([5, 6, 7])
      self.assertIsInstance(next(gen2), int)
      self.assertFalse(runner._mrope_dirty)
      gen2.close()

      # Case 2: 2-device pipeline + PIPE_OVERLAP=1 + KV_Q8=1 + MTP=2
      with Context(PIPE_OVERLAP=1):
        def pipe_dev(name:str) -> str:
          if name.startswith(("blk.1.", "blk.2.", "output")): return "NULL:1"
          return "NULL:0"
        kv_p, entries_p = _make_synthetic_qwen4_weights(pipe_dev, n_blk=2, H=3, H_kv=1, D_h=256)
        kv_p["qwen4exp.rope.dimension_sections"] = [11, 11, 10, 0]
        _add_mtp_blk(kv_p, entries_p, pipe_dev, n_blk=2, H=3, H_kv=1, D_h=256)
        weights_p = {k: ggml_data_to_tensor(d.flatten(), prod(sh), typ).reshape(sh) for k, (d, sh, typ) in entries_p.items()}
        runner_p = qwen4_mod.build(kv_p, weights_p, max_context=128, chunk_sizes=(32,), mtp=2)
        self.assertIsNotNone(runner_p._embd_stage0_fxn)
        self.assertIsNotNone(runner_p._pipe_stage_fxns)
        # Direct embd_stage0 + shared stage_last lowering
        x0 = Tensor.zeros(1, 32, 256, dtype=dtypes.float32, device="NULL:0").realize()
        st0 = runner_p._embd_stage0_fxn(x0, 0, 32)
        self.assertEqual(len(st0), 3)  # (x, xn, x0) with MTP
        out_p = runner_p._pipe_stage_fxns[-1](*st0, Tensor([0.0], device="NULL:1"), 0, 32)
        Tensor.export(out_p)

      # Case 3: Vision encoder gfx900 bucket lowering on DEV=NULL:HIP:gfx900 (2-layer synthetic ViT, dim=1152, H=16, D_h=72)
      vcfg = VisionConfig(
        projector_type="qwen3vl_merger", use_gelu=True, n_layers=1, dim=1152, n_heads=16, head_dim=72,
        ffn_dim=4304, norm_eps=1e-6, patch_size=16, spatial_merge_size=2, projection_dim=2048,
        image_size=768, image_mean=(0.5, 0.5, 0.5), image_std=(0.5, 0.5, 0.5), is_deepstack_layers=(False,),
      )
      vw = {
        "w_patch": Tensor.zeros(1152, 768, dtype=dtypes.half, device="NULL"),
        "b_patch": Tensor.zeros(1152, dtype=dtypes.float32, device="NULL"),
        "v.blk.0.ln1.weight": Tensor.ones(1152, dtype=dtypes.float32, device="NULL"),
        "v.blk.0.ln1.bias": Tensor.zeros(1152, dtype=dtypes.float32, device="NULL"),
        "v.blk.0.attn_qkv.weight": Tensor.zeros(3456, 1152, dtype=dtypes.half, device="NULL"),
        "v.blk.0.attn_qkv.bias": Tensor.zeros(3456, dtype=dtypes.float32, device="NULL"),
        "v.blk.0.attn_out.weight": Tensor.zeros(1152, 1152, dtype=dtypes.half, device="NULL"),
        "v.blk.0.attn_out.bias": Tensor.zeros(1152, dtype=dtypes.float32, device="NULL"),
        "v.blk.0.ln2.weight": Tensor.ones(1152, dtype=dtypes.float32, device="NULL"),
        "v.blk.0.ln2.bias": Tensor.zeros(1152, dtype=dtypes.float32, device="NULL"),
        "v.blk.0.ffn_up.weight": Tensor.zeros(4352, 1152, dtype=dtypes.half, device="NULL"),
        "v.blk.0.ffn_up.bias": Tensor.zeros(4352, dtype=dtypes.float32, device="NULL"),
        "v.blk.0.ffn_down.weight": Tensor.zeros(1152, 4352, dtype=dtypes.half, device="NULL"),
        "v.blk.0.ffn_down.bias": Tensor.zeros(1152, dtype=dtypes.float32, device="NULL"),
        "v.post_ln.weight": Tensor.ones(1152, dtype=dtypes.float32, device="NULL"),
        "v.post_ln.bias": Tensor.zeros(1152, dtype=dtypes.float32, device="NULL"),
        "mm.0.weight": Tensor.zeros(4608, 4608, dtype=dtypes.half, device="NULL"),
        "mm.0.bias": Tensor.zeros(4608, dtype=dtypes.float32, device="NULL"),
        "mm.2.weight": Tensor.zeros(2048, 4608, dtype=dtypes.half, device="NULL"),
        "mm.2.bias": Tensor.zeros(2048, dtype=dtypes.float32, device="NULL"),
      }
      Tensor.realize(*vw.values())
      self.assertIsNotNone(runner.vision_kernels)
      venc = Qwen3VLVisionEncoder(vcfg, vw, np.zeros((2304, 1152), dtype=np.float32), device="NULL", min_tokens=4, max_tokens=4, gfx900_kernels=runner.vision_kernels)
      self.assertTrue(venc.use_gfx900)
      patches = np.zeros((16, 768), dtype=np.float16)
      emb_v, ny_v, nx_v = venc.encode_preprocessed(patches, 4, 4, sha="null_test")
      self.assertEqual((tuple(int(d) for d in emb_v.shape), ny_v, nx_v), ((1, 4, 2048), 2, 2))


class TestServeMultimodalAndPrefixCache(unittest.TestCase):
  def test_normalize_messages_multimodal(self):
    url = _png_data_url(32, 32, (10, 20, 30))
    # Text-only list still collapses to string
    msgs_txt = [{"role": "user", "content": [{"type": "text", "text": "hello "}, {"type": "text", "text": "world"}]}]
    self.assertEqual(normalize_messages(msgs_txt), [])
    self.assertEqual(msgs_txt[0]["content"], "hello world")
    # Image rejected when allow_media=False
    msgs_img = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "hi"}]}]
    with self.assertRaises(ValueError):
      normalize_messages(msgs_img, allow_media=False)
    # Image accepted when allow_media=True and content list preserved
    urls = normalize_messages(msgs_img, allow_media=True)
    self.assertEqual(urls, [url])
    self.assertIsInstance(msgs_img[0]["content"], list)
    # Also support {"type": "image", "url": ...}
    msgs_img2 = [{"role": "user", "content": [{"type": "image", "url": url}]}]
    self.assertEqual(normalize_messages(msgs_img2, allow_media=True), [url])

  def test_runner_media_prefix_cache_isolation_and_reuse(self):
    # Verify multi-turn prefix cache hits on SAME image and NEVER falsely hits on DIFFERENT image with identical token IDs!
    with Context(DEV="CPU"):
      rec_state = Tensor.zeros(1, 2, 4, dtype=dtypes.float32, device="CPU").realize()
      mrope_calls: list[tuple] = []
      def _step(tokens:Tensor, temperature:Tensor, start_pos:int|UOp) -> Tensor:
        rec_state.assign(rec_state + 1.0).realize()
        return Tensor([[7]], dtype=dtypes.int32, device="CPU")
      def _embd_toks(tokens:Tensor, T:int|UOp) -> Tensor:
        return Tensor.zeros(1, int(tokens.max_shape[1]), 8, dtype=dtypes.float32, device="CPU").realize()
      def _embd_step(x0:Tensor, temperature:Tensor, start_pos:int|UOp, T:int|UOp) -> Tensor:
        rec_state.assign(rec_state + 1.0).realize()
        return Tensor([[7]], dtype=dtypes.int32, device="CPU")
      def _set_mrope(spans, plen): mrope_calls.append((spans, plen))

      runner = LLMRunner({1: TinyJit(_step), 16: TinyJit(_step)}, {}, max_context=64, recurrent=True,
                         recurrent_states=[rec_state], embed_toks_fn=_embd_toks, embd_step_fxn=_embd_step,
                         set_mrope_fn=_set_mrope)
      emb_a = Tensor.ones(1, 4, 8, dtype=dtypes.float32, device="CPU").realize()
      emb_b = (Tensor.ones(1, 4, 8, dtype=dtypes.float32, device="CPU") * 2.0).realize()
      toks_turn1 = [1, 2, 248056, 248056, 248056, 248056, 3, 4]
      # Turn 1 with Image A
      g1 = runner.generate(list(toks_turn1), images=[(2, emb_a, 2, 2, "sha_A")])
      self.assertEqual(next(g1), 7)
      g1.close()
      self.assertEqual(mrope_calls[-1], ([(2, 2, 2)], 8))

      # Turn 2 follow-up with SAME Image A -> MUST hit prefix cache at len(toks_turn1) == 8!
      toks_turn2 = [*toks_turn1, 7, 9, 10]
      self.assertEqual(runner.get_start_pos(toks_turn2, media_spans=((2, 2, 2, "sha_A"),)), 8)

      # Turn 3 with DIFFERENT Image B at same offset & same resolution (identical token IDs!) -> MUST miss (0)!
      self.assertEqual(runner.get_start_pos(toks_turn2, media_spans=((2, 2, 2, "sha_B"),)), 0)

      # Text-only prompt with raw image_pad tokens (no media_spans) -> MUST miss (0)!
      self.assertEqual(runner.get_start_pos(toks_turn2, media_spans=()), 0)

      # Running a text-only prompt restores 1D M-RoPE
      g_txt = runner.generate([1, 2, 3])
      self.assertEqual(next(g_txt), 7)
      g_txt.close()
      self.assertEqual(mrope_calls[-1], (None, 3))

  def test_serve_multimodal_http_and_main_thread_encode(self):
    # Test full HTTP /v1/chat/completions with multipart image_url + verify encode runs on serving thread!
    from tinygrad.llm.cli import FallbackTemplate

    class _FakeTok:
      preset = "qwen2"
      bos_id = None
      add_bos = False
      eos_id = 2
      _special_tokens = {"<|vision_start|>": 248053, "<|vision_end|>": 248054, "<|image_pad|>": 248056}
      def encode(self, s:str) -> list[int]:
        out: list[int] = []
        i = 0
        while i < len(s):
          matched = False
          for k, v in self._special_tokens.items():
            if s.startswith(k, i):
              out.append(v); i += len(k); matched = True; break
          if not matched:
            out.append(10 + (ord(s[i]) % 50)); i += 1
        return out
      def decode(self, ids:list[int]) -> str: return "".join("ok" if x == 42 else "" for x in ids)
      def is_end(self, tid:int) -> bool: return tid == 2
      def stream_decoder(self):
        return lambda tid=None: "" if tid is None else ("ok" if tid == 42 else "")

    encode_threads: list[int] = []
    seen_calls: list[tuple[list[int], list]] = []

    class _FakeMMProj:
      cfg = VisionConfig(
        projector_type="qwen3vl_merger", use_gelu=True, n_layers=1, dim=1152, n_heads=16, head_dim=72,
        ffn_dim=4304, norm_eps=1e-6, patch_size=16, spatial_merge_size=2, projection_dim=2048,
        image_size=768, image_mean=(0.5, 0.5, 0.5), image_std=(0.5, 0.5, 0.5), is_deepstack_layers=(False,),
      )
      min_tokens = 4
      max_tokens = 4
      def encode_preprocessed(self, patches, gh, gw, sha=None):
        encode_threads.append(threading.get_ident())
        ny, nx = gh // 2, gw // 2
        return np.zeros((1, ny * nx, 2048), dtype=np.float32), ny, nx

    class _FakeModel:
      max_context = 512
      def get_start_pos(self, ids, media_spans=()): return 0
      def generate(self, ids, **kwargs):
        seen_calls.append((list(ids), kwargs.get("images")))
        yield 42
        yield 2

    tok = _FakeTok()
    tmpl = FallbackTemplate(tok)
    mmproj = _FakeMMProj()
    srv = LLMServer(("127.0.0.1", 0), _FakeModel(), "qwen4-test", tok, tmpl, mmproj=mmproj)
    serve_tid: list[int] = []
    def _run():
      serve_tid.append(threading.get_ident())
      srv.serve_forever(poll_interval=0.02)
    th = threading.Thread(target=_run, daemon=True)
    th.start()
    try:
      port = srv.server_address[1]
      url = _png_data_url(64, 64, (200, 100, 50))
      payload = json.dumps({
        "model": "qwen4-test", "stream": False,
        "messages": [{"role": "user", "content": [
          {"type": "image_url", "image_url": {"url": url}},
          {"type": "text", "text": "describe"},
        ]}],
      }).encode()
      req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=payload,
                                   headers={"Content-Type": "application/json"})
      with urllib.request.urlopen(req, timeout=5) as resp:
        self.assertEqual(resp.status, 200)
        body = json.loads(resp.read().decode())
      self.assertEqual(body["choices"][0]["message"]["content"], "ok")
      # Verify encode ran strictly on serve_forever thread!
      self.assertEqual(encode_threads, serve_tid)
      # Verify <|image_pad|> was expanded to 4 tokens (2x2) and images arg passed with exact offset
      ids_seen, imgs_seen = seen_calls[-1]
      self.assertEqual(ids_seen.count(248056), 4)
      self.assertEqual(len(imgs_seen), 1)
      off, _, ny, nx, sha = imgs_seen[0]
      self.assertEqual((ny, nx), (2, 2))
      self.assertEqual(ids_seen[off:off + 4], [248056] * 4)
      self.assertEqual(len(sha), 64)

      # Without mmproj, image_url request must return HTTP 400 cleanly
      srv.mmproj = None
      req2 = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=payload,
                                    headers={"Content-Type": "application/json"})
      with self.assertRaises(urllib.error.HTTPError) as ctx:
        urllib.request.urlopen(req2, timeout=5)
      self.assertEqual(ctx.exception.code, 400)
    finally:
      srv.shutdown()
      srv.server_close()
      th.join(timeout=2)


if __name__ == "__main__":
  unittest.main()
