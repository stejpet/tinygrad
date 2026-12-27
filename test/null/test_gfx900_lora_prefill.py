import ctypes, io, os, re, subprocess, tempfile, unittest
from contextlib import redirect_stdout
from unittest.mock import patch
import numpy as np

from tinygrad import Device, Tensor, dtypes
from tinygrad.codegen import to_program
from tinygrad.helpers import Context
from tinygrad.llm.model import load_gguf_weights
from tinygrad.uop.ops import AxisType, Ops
from slopkernels.models import kernels as K
from slopkernels.models import qwen4 as qwen4_mod
from slopkernels.models.helpers import apply_lora_fast
from test.null.test_qwen4_b2b_pp_v6 import _make_b2b_model, _write_gguf_lora


_HOST_PREAMBLE = r"""
#include <cstdint>
#include <cstring>
#include <cmath>
#include <pthread.h>
#include <vector>

typedef _Float16 half;
#define __hip_bfloat16 unsigned short
#define bfloat16 unsigned short
typedef _Float16 _tg_h2_host __attribute__((ext_vector_type(2)));

static inline _tg_h2_host __builtin_amdgcn_cvt_pkrtz(float a, float b) {
  _tg_h2_host r;
  r[0] = (_Float16)a;
  r[1] = (_Float16)b;
  return r;
}

static thread_local int _tl_gidx0 = 0;
static thread_local int _tl_lidx0 = 0;
static int _wg_lsize = 1;
static pthread_barrier_t _wg_bar;

static inline size_t __ockl_get_group_id(unsigned int) { return (size_t)_tl_gidx0; }
static inline size_t __ockl_get_local_id(unsigned int) { return (size_t)_tl_lidx0; }
static inline size_t __ockl_get_local_size(unsigned int) { return (size_t)_wg_lsize; }
static inline void __builtin_amdgcn_s_barrier() { pthread_barrier_wait(&_wg_bar); }
"""


def _to_bf16_u16(arr: np.ndarray) -> np.ndarray:
  u = arr.astype(np.float32).view(np.uint32)
  return (((u + 0x7fff + ((u >> 16) & 1)) >> 16) & 0xffff).astype(np.uint16)


def _from_bf16_u16(arr: np.ndarray) -> np.ndarray:
  return (arr.astype(np.uint32) << 16).view(np.float32)


def _encode(arr_f32: np.ndarray, dt) -> np.ndarray:
  if dt == dtypes.float32: return np.ascontiguousarray(arr_f32, dtype=np.float32)
  if dt == dtypes.half: return np.ascontiguousarray(arr_f32, dtype=np.float16)
  if dt == dtypes.bfloat16: return np.ascontiguousarray(_to_bf16_u16(arr_f32))
  raise ValueError(dt)


def _decode(arr: np.ndarray, dt) -> np.ndarray:
  if dt == dtypes.bfloat16: return _from_bf16_u16(arr)
  return arr.astype(np.float32)


def _run_rendered_uop_cpu(u, renderer, bufs: list[np.ndarray], valid_tokens: int) -> None:
  """Compiles and executes the exact rendered HIP kernel source on host CPU with pthreads + barrier."""
  prg = to_program(u, renderer)
  src = next(x.arg for x in prg.src if x.op is Ops.SOURCE)
  gdim = next((int(r.src[0].arg) for r in u.toposort() if r.op is Ops.RANGE and AxisType.GLOBAL in r.arg), 1)
  ldim = next((int(r.src[0].arg) for r in u.toposort() if r.op is Ops.RANGE and AxisType.LOCAL in r.arg), 1)
  m = re.search(
    r'extern "C" __attribute__\(\(global\)\) void __attribute__\(\(amdgpu_flat_work_group_size\([^)]+\)\)\)\s+(\w+)\(([^)]*)\)\s*\{', src)
  assert m is not None, f"Cannot parse kernel header:\n{src}"
  kname, params_str = m.group(1), m.group(2)
  body = src[m.end():].replace("__attribute__((shared))", "static")
  params = [p.strip() for p in params_str.split(",")]
  assert len(params) == 5, f"Expected 5 params, got {params}"
  ptypes = [p.rsplit(" ", 1)[0] for p in params[:4]]
  cpp = _HOST_PREAMBLE + f"""
static void {kname}({params_str}) {{
{body}

struct _Args {{ void *p0, *p1, *p2, *p3; int vt, bid, tid; }};

static void* _thread_fn(void* vp) {{
  _Args* a = (_Args*)vp;
  _tl_gidx0 = a->bid; _tl_lidx0 = a->tid;
  {kname}(({ptypes[0]})a->p0, ({ptypes[1]})a->p1, ({ptypes[2]})a->p2, ({ptypes[3]})a->p3, a->vt);
  return nullptr;
}}

extern "C" void run_kernel(void* p0, void* p1, void* p2, void* p3, int vt, int gdim, int ldim) {{
  _wg_lsize = ldim;
  pthread_barrier_init(&_wg_bar, nullptr, (unsigned)ldim);
  std::vector<pthread_t> ts(ldim);
  std::vector<_Args> args(ldim);
  for (int bid = 0; bid < gdim; ++bid) {{
    for (int t = 0; t < ldim; ++t) {{
      args[t] = {{p0, p1, p2, p3, vt, bid, t}};
      pthread_create(&ts[t], nullptr, _thread_fn, &args[t]);
    }}
    for (int t = 0; t < ldim; ++t) pthread_join(ts[t], nullptr);
  }}
  pthread_barrier_destroy(&_wg_bar);
}}
"""
  with tempfile.TemporaryDirectory() as td:
    cpath, sopath = os.path.join(td, "k.cpp"), os.path.join(td, "k.so")
    with open(cpath, "w") as f: f.write(cpp)
    clangxx = "/opt/rocm/llvm/bin/clang++" if os.path.exists("/opt/rocm/llvm/bin/clang++") else "clang++"
    subprocess.check_call([clangxx, "-O2", "-shared", "-fPIC", "-pthread", cpath, "-o", sopath])
    lib = ctypes.CDLL(sopath)
    lib.run_kernel.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3
    lib.run_kernel(*(b.ctypes.data for b in bufs), valid_tokens, gdim, ldim)


def _capture_kernels(fn) -> str:
  buf = io.StringIO()
  with Context(DEBUG=2), redirect_stdout(buf): fn()
  return re.sub(r"\x1b\[[0-9;]*m", "", buf.getvalue())


class TestGfx900LoraPrefill(unittest.TestCase):
  def test_gfx900_elf_audit(self):
    """Offline comgr compile (CPU only, no GPU) verifying <=64 VGPRs, 0 spills, 0 scratch, 0 flat ops, v_pk_fma_f16."""
    from tinygrad.runtime.support.compiler_amd import compile_hip
    with Context(DEV="NULL:HIP:gfx900"):
      renderer = Device["NULL"].renderer

      def check_elf(u, max_vgpr: int, label: str):
        prg = to_program(u, renderer)
        src = next(x.arg for x in prg.src if x.op is Ops.SOURCE)
        elf = compile_hip(src, "gfx900")
        with tempfile.NamedTemporaryFile(suffix=".elf") as f:
          f.write(elf); f.flush()
          notes = subprocess.check_output(["/opt/rocm/llvm/bin/llvm-readobj", "--notes", f.name], text=True)
          dis = subprocess.check_output(["/opt/rocm/llvm/bin/llvm-objdump", "-d", f.name], text=True)
        info = {}
        for ln in notes.splitlines():
          for k in (".vgpr_count:", ".sgpr_count:", ".group_segment_fixed_size:",
                    ".private_segment_fixed_size:", ".vgpr_spill_count:", ".sgpr_spill_count:"):
            if k in ln: info[k.strip(".:")] = int(ln.split(k, 1)[1].strip())
        n_flat = sum(1 for ln in dis.splitlines() if "\tflat_" in ln)
        n_pkfma = sum(1 for ln in dis.splitlines() if "v_pk_fma_f16" in ln)
        self.assertEqual(info["private_segment_fixed_size"], 0, f"{label}: {info}")
        self.assertEqual(info["vgpr_spill_count"], 0, f"{label}: {info}")
        self.assertEqual(info["sgpr_spill_count"], 0, f"{label}: {info}")
        self.assertEqual(n_flat, 0, f"{label}: flat={n_flat}")
        self.assertGreater(n_pkfma, 0, f"{label}: missing v_pk_fma_f16")
        self.assertLessEqual(info["vgpr_count"], max_vgpr, f"{label}: vgpr={info['vgpr_count']} > {max_vgpr}")

      for x_dt in (dtypes.half, dtypes.bfloat16, dtypes.float32):
        for out_dt in (dtypes.half, dtypes.float32):
          check_elf(K.gfx900_lora_a_prefill(512, 32, 2048, x_dt, out_dt), 48, f"lora_a_bk64_{x_dt.name}_{out_dt.name}")
      check_elf(K.gfx900_lora_a_prefill(176, 37, 1536, dtypes.half, dtypes.half), 48, "lora_a_m176_r37_k1536")
      check_elf(K.gfx900_lora_a_prefill(64, 16, 96, dtypes.half, dtypes.half), 48, "lora_a_bk32_r16_k96")
      for h_dt in (dtypes.half, dtypes.float32):
        for out_dt in (dtypes.float32, dtypes.bfloat16, dtypes.half):
          check_elf(K.gfx900_lora_b_add_prefill(512, 2048, 32, 32, h_dt, out_dt), 64, f"lora_b_r32_{h_dt.name}_{out_dt.name}")
      check_elf(K.gfx900_lora_b_add_prefill(512, 3072, 64, 64, dtypes.half, dtypes.float32), 64, "lora_b_r64_n3072")
      check_elf(K.gfx900_lora_b_add_prefill(176, 2048, 37, 64, dtypes.half, dtypes.half), 64, "lora_b_m176_r37")

  def test_exact_rendered_c_numerical_parity(self):
    """Compiles and executes the literal rendered HIP C bodies on CPU across R, M_pad, valid_tokens, dtypes, and 3-shard modes."""
    rng = np.random.default_rng(12345)
    with Context(DEV="NULL:HIP:gfx900"):
      renderer = Device["NULL"].renderer
      cases = [
        (16,  16,  8,   96,   64,  dtypes.half,     dtypes.half,    dtypes.float32),
        (64,  53,  16,  96,   128, dtypes.float32,  dtypes.half,    dtypes.half),
        (64,  64,  32,  128,  128, dtypes.half,     dtypes.half,    dtypes.float32),
        (64,  45,  32,  128,  128, dtypes.bfloat16, dtypes.half,    dtypes.bfloat16),
        (64,  64,  32,  128,  128, dtypes.float32,  dtypes.float32, dtypes.float32),
        (176, 176, 37,  128,  128, dtypes.half,     dtypes.half,    dtypes.half),
        (176, 131, 37,  192,  192, dtypes.bfloat16, dtypes.float32, dtypes.bfloat16),
        (128, 100, 64,  256,  256, dtypes.half,     dtypes.half,    dtypes.float32),
        (512, 512, 32,  256,  256, dtypes.half,     dtypes.half,    dtypes.float32),
      ]
      for (M_pad, vtok, R, K_d, N_d, x_dt, h_dt, out_dt) in cases:
        R_pad = ((R + 31) // 32) * 32
        x_f = (rng.standard_normal((1, M_pad, K_d)) * 0.25).astype(np.float32)
        A_f = (rng.standard_normal((R, K_d)) * 0.1).astype(np.float32)
        Bt_f = (rng.standard_normal((R, N_d)) * 0.1).astype(np.float32)
        s_f = rng.uniform(0.25, 2.0, size=(R,)).astype(np.float32)
        oold_f = (rng.standard_normal((1, M_pad, N_d)) * 0.5).astype(np.float32)

        x_buf, A_buf, Bt_buf = _encode(x_f, x_dt), _encode(A_f, dtypes.half), _encode(Bt_f, dtypes.half)
        s_buf, oold_buf = np.ascontiguousarray(s_f, dtype=np.float32), _encode(oold_f, out_dt)
        H_buf = np.full((1, M_pad, R_pad), np.nan, dtype=(np.float32 if h_dt == dtypes.float32 else np.float16))
        onew_buf = _encode(np.full((1, M_pad, N_d), -999.0, dtype=np.float32), out_dt)

        _run_rendered_uop_cpu(K.gfx900_lora_a_prefill(M_pad, R, K_d, x_dt, h_dt), renderer, [H_buf, A_buf, x_buf, s_buf], vtok)
        if R_pad > R:
          self.assertEqual(float(np.max(np.abs(H_buf[0, :vtok, R:].astype(np.float32)))), 0.0)
        H_ref = (_decode(x_buf, x_dt)[0, :vtok] @ A_buf.astype(np.float32).T) * s_f[None, :]
        self.assertLess(float(np.max(np.abs(H_buf[0, :vtok, :R].astype(np.float32) - H_ref))), 5e-3)

        _run_rendered_uop_cpu(K.gfx900_lora_b_add_prefill(M_pad, N_d, R, R_pad, h_dt, out_dt), renderer, [onew_buf, oold_buf, Bt_buf, H_buf], vtok)
        out_ref = _decode(oold_buf, out_dt)[0, :vtok] + H_ref @ Bt_buf.astype(np.float32)
        tol = 2e-2 if out_dt == dtypes.bfloat16 else (8e-3 if out_dt == dtypes.half else 6e-3)
        self.assertLess(float(np.max(np.abs(_decode(onew_buf, out_dt)[0, :vtok] - out_ref))), tol)
        if vtok < M_pad:
          self.assertTrue(np.allclose(_decode(onew_buf, out_dt)[0, vtok:], -999.0, atol=8.0))

      # 3-shard row-sharded reduce=True and reduce=False parity
      M_pad, vtok, R, K_loc, N_d, R_pad = 64, 57, 37, 128, 128, 64
      x_full = (rng.standard_normal((1, M_pad, 3 * K_loc)) * 0.25).astype(np.float16)
      A_full = (rng.standard_normal((R, 3 * K_loc)) * 0.1).astype(np.float16)
      Bt_full = (rng.standard_normal((R, N_d)) * 0.1).astype(np.float16)
      s_full = rng.uniform(0.5, 1.5, size=(R,)).astype(np.float32)
      o_parts = [(rng.standard_normal((1, M_pad, N_d)) * 0.3).astype(np.float32) for _ in range(3)]
      o_sum = sum(o_parts)
      ref_full = o_sum[0, :vtok] + ((x_full[0, :vtok].astype(np.float32) @ A_full.astype(np.float32).T) * s_full[None, :]) @ Bt_full.astype(np.float32)

      ka_r, kb_r = K.gfx900_lora_a_prefill(M_pad, R, K_loc, dtypes.half, dtypes.float32), K.gfx900_lora_b_add_prefill(M_pad, N_d, R, R_pad, dtypes.float32, dtypes.float32)
      H_parts = []
      for d in range(3):
        H_d = np.full((1, M_pad, R_pad), np.nan, dtype=np.float32)
        _run_rendered_uop_cpu(ka_r, renderer, [H_d, np.ascontiguousarray(A_full[:, d*K_loc:(d+1)*K_loc]),
                                               np.ascontiguousarray(x_full[:, :, d*K_loc:(d+1)*K_loc]), s_full], vtok)
        H_parts.append(H_d)
      out_rt = np.zeros_like(o_sum)
      _run_rendered_uop_cpu(kb_r, renderer, [out_rt, o_sum, Bt_full, sum(H_parts)], vtok)
      self.assertLess(float(np.max(np.abs(out_rt[0, :vtok] - ref_full))), 5e-3)

      ka_f, kb_f = K.gfx900_lora_a_prefill(M_pad, R, K_loc, dtypes.half, dtypes.half), K.gfx900_lora_b_add_prefill(M_pad, N_d, R, R_pad, dtypes.half, dtypes.float32)
      o_news = []
      for d in range(3):
        H_d = np.full((1, M_pad, R_pad), np.nan, dtype=np.float16)
        _run_rendered_uop_cpu(ka_f, renderer, [H_d, np.ascontiguousarray(A_full[:, d*K_loc:(d+1)*K_loc]),
                                               np.ascontiguousarray(x_full[:, :, d*K_loc:(d+1)*K_loc]), s_full], vtok)
        o_d = np.zeros_like(o_parts[d])
        _run_rendered_uop_cpu(kb_f, renderer, [o_d, o_parts[d], Bt_full, H_d], vtok)
        o_news.append(o_d)
      self.assertLess(float(np.max(np.abs(sum(o_news)[0, :vtok] - ref_full))), 5e-3)

  def test_sharding_modes_and_qwen4_b2b_two_loras_null(self):
    """Verifies DEV=NULL:HIP:gfx900 graph lowering across all sharding modes, kill switch, and full Qwen4 B2b 2-LoRA prefill."""
    with Context(DEV="NULL:HIP:gfx900"), patch("tinygrad.llm.ops.amd_target", return_value=(9, 0, 0)):
      devs = ("NULL:0", "NULL:1", "NULL:2")
      # Unsharded
      x = Tensor.empty(1, 64, 256, dtype=dtypes.half).realize()
      out = Tensor.empty(1, 64, 128, dtype=dtypes.float32).realize()
      A, Bt, s = Tensor.empty(32, 256, dtype=dtypes.half).realize(), Tensor.empty(32, 128, dtype=dtypes.half).realize(), Tensor.empty(32, dtype=dtypes.float32).realize()
      log = _capture_kernels(lambda: apply_lora_fast(x, out, (A, Bt, s), valid_tokens=50).realize())
      self.assertIn("gfx900_lora_a_prefill_f16_f16", log)
      self.assertIn("gfx900_lora_b_add_prefill_f16_f32", log)

      # Seq-par mHC (axis=1, T_loc=176, R=37)
      xs = Tensor.empty(1, 3 * 176, 256, dtype=dtypes.half).shard(devs, axis=1).realize()
      os_ = Tensor.empty(1, 3 * 176, 128, dtype=dtypes.half).shard(devs, axis=1).realize()
      As, Bts, ss = Tensor.empty(37, 256, dtype=dtypes.half).shard(devs).realize(), Tensor.empty(37, 128, dtype=dtypes.half).shard(devs).realize(), Tensor.empty(37, dtype=dtypes.float32).shard(devs).realize()
      log = _capture_kernels(lambda: apply_lora_fast(xs, os_, (As, Bts, ss), valid_tokens=512).realize())
      self.assertIn("gfx900_lora_a_prefill_f16_f16", log)
      self.assertIn("gfx900_lora_b_add_prefill_f16_f16", log)

      # Column-sharded
      xc = Tensor.empty(1, 64, 256, dtype=dtypes.half).shard(devs).realize()
      oc = Tensor.empty(1, 64, 3 * 128, dtype=dtypes.float32).shard(devs, axis=2).realize()
      Ac, Btc, sc = Tensor.empty(32, 256, dtype=dtypes.half).shard(devs).realize(), Tensor.empty(32, 3 * 128, dtype=dtypes.half).shard(devs, axis=1).realize(), Tensor.empty(32, dtype=dtypes.float32).shard(devs).realize()
      log = _capture_kernels(lambda: apply_lora_fast(xc, oc, (Ac, Btc, sc), valid_tokens=64).realize())
      self.assertIn("gfx900_lora_a_prefill_f16_f16", log)
      self.assertIn("gfx900_lora_b_add_prefill_f16_f32", log)

      # Row-sharded reduce=False (local_split)
      xr = Tensor.empty(1, 64, 3 * 128, dtype=dtypes.half).shard(devs, axis=2).realize()
      or0 = Tensor.empty(3, 1, 64, 128, dtype=dtypes.float32).shard(devs, axis=0).realize()
      Ar, Btr, sr = Tensor.empty(32, 3 * 128, dtype=dtypes.half).shard(devs, axis=1).realize(), Tensor.empty(32, 128, dtype=dtypes.half).shard(devs).realize(), Tensor.empty(32, dtype=dtypes.float32).shard(devs).realize()
      res_rf = apply_lora_fast(xr, or0, (Ar, Btr, sr), valid_tokens=64, reduce=False)
      self.assertEqual((res_rf.shape, res_rf.uop.axis), ((3, 1, 64, 128), 0))
      log = _capture_kernels(lambda: res_rf.realize())
      self.assertIn("gfx900_lora_a_prefill_f16_f16", log)
      self.assertIn("gfx900_lora_b_add_prefill_f16_f32", log)

      # Row-sharded reduce=True
      xr2 = Tensor.empty(1, 64, 3 * 128, dtype=dtypes.bfloat16).shard(devs, axis=2).realize()
      or1 = Tensor.empty(1, 64, 128, dtype=dtypes.bfloat16).shard(devs).realize()
      Ar2, Btr2, sr2 = Tensor.empty(48, 3 * 128, dtype=dtypes.half).shard(devs, axis=1).realize(), Tensor.empty(48, 128, dtype=dtypes.half).shard(devs).realize(), Tensor.empty(48, dtype=dtypes.float32).shard(devs).realize()
      res_rt = apply_lora_fast(xr2, or1, (Ar2, Btr2, sr2), valid_tokens=64, reduce=True)
      self.assertEqual((res_rt.shape, res_rt.uop.axis), ((1, 64, 128), None))
      log = _capture_kernels(lambda: res_rt.realize())
      self.assertIn("gfx900_lora_a_prefill_bf16_f32", log)
      self.assertIn("gfx900_lora_b_add_prefill_f32_bf16", log)

      # Kill switch
      with Context(GFX900_FAST_LORA_PREFILL=0):
        log_off = _capture_kernels(lambda: apply_lora_fast(x, out, (A, Bt, s), valid_tokens=64).realize())
        self.assertNotIn("gfx900_lora_a_prefill", log_off)
        self.assertNotIn("gfx900_lora_b_add_prefill", log_off)

    # Full 2-layer Qwen4 B2b model with 2 stacked LoRAs (R=32+16=48)
    with Context(DEV="NULL:HIP:gfx900", SLOP=2, KV_Q8=1, TOPK_SAMPLE=1, B2B_MAX_CS=1024,
                 QWEN4_B2B_SHARD_QSA=1, GFX900_B2B_SEQ_PAR_MHC=1, GFX900_QSA_SEL_GROUP=4), \
         patch("tinygrad.llm.ops.amd_target", return_value=(9, 0, 0)):
      kv, entries, _ = _make_b2b_model(ctx=4096, n_blk=2, with_ple=False, with_mtp=False)
      D, H, H_kv, D_h = 2048, 16, 2, 256
      with tempfile.TemporaryDirectory() as td:
        p1, p2 = os.path.join(td, "lora1.gguf"), os.path.join(td, "lora2.gguf")
        def mk_tensors(r):
          return {
            "blk.1.attn_q.weight.lora_a": np.zeros((r, D), dtype=np.float16),
            "blk.1.attn_q.weight.lora_b": np.zeros((2 * H * D_h, r), dtype=np.float16),
            "blk.1.attn_k.weight.lora_a": np.zeros((r, D), dtype=np.float16),
            "blk.1.attn_k.weight.lora_b": np.zeros((H_kv * D_h, r), dtype=np.float16),
            "blk.1.attn_v.weight.lora_a": np.zeros((r, D), dtype=np.float16),
            "blk.1.attn_v.weight.lora_b": np.zeros((H_kv * D_h, r), dtype=np.float16),
            "blk.1.attn_output.weight.lora_a": np.zeros((r, H * D_h), dtype=np.float16),
            "blk.1.attn_output.weight.lora_b": np.zeros((D, r), dtype=np.float16),
            "blk.0.ffn_down_shexp.weight.lora_a": np.zeros((r, 1536), dtype=np.float16),
            "blk.0.ffn_down_shexp.weight.lora_b": np.zeros((D, r), dtype=np.float16),
          }
        _write_gguf_lora(p1, mk_tensors(32), alpha=32.0)
        _write_gguf_lora(p2, mk_tensors(16), alpha=16.0)
        w, loras, _, _ = load_gguf_weights(kv, entries, shard=3, keep_mtp=False, loras=[(p1, 1.0), (p2, 0.5)])
        r = qwen4_mod.build(kv, w, max_context=4096, mtp=0, n_slots=1, loras=loras)
        log_pp512 = _capture_kernels(lambda: r.prefill_range([1] * 512, 0, 512, 0.0, chunk_size=512))
        log_pp1024 = _capture_kernels(lambda: r.prefill_range([1] * 1024, 0, 1024, 0.0, chunk_size=1024))
        log_dec = _capture_kernels(lambda: r.decode_one(1, 512, [1] * 513, 0.0))
        self.assertEqual(log_pp512.count("gfx900_lora_a_prefill"), 15)
        self.assertEqual(log_pp512.count("gfx900_lora_b_add_prefill"), 15)
        self.assertEqual(log_pp1024.count("gfx900_lora_a_prefill"), 15)
        self.assertEqual(log_pp1024.count("gfx900_lora_b_add_prefill"), 15)
        self.assertNotIn("gfx900_lora_a_prefill", log_dec)
        self.assertNotIn("gfx900_lora_b_add_prefill", log_dec)


if __name__ == "__main__":
  unittest.main()
