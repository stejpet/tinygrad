import ctypes, io, os, re, shutil, subprocess, tempfile, unittest
from collections import Counter
from contextlib import redirect_stdout
from unittest.mock import patch
import numpy as np

from tinygrad import Device, dtypes
from tinygrad.codegen import to_program
from tinygrad.helpers import Context
from tinygrad.llm.model import load_gguf_weights
from tinygrad.uop.ops import AxisType, Ops
from slopkernels.models import kernels as K
from slopkernels.models import qwen4 as qwen4_mod
from test.null.test_qwen4_b2b_pp_v6 import _make_b2b_model


_HOST_WAVE64_PREAMBLE = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
#include <ucontext.h>
#include <functional>

typedef _Float16 half;
typedef uint16_t bfloat16;
static inline float __builtin_amdgcn_exp2f(float x) { return std::exp2(x); }

static constexpr int WG_SZ = 256;
static ucontext_t g_main_ctx, g_lane_ctx[WG_SZ];
alignas(16) static char g_stacks[WG_SZ][16384];
static volatile int g_cur_gid = 0, g_cur_tid = 0;
static volatile int g_wave_vals[4][64];
static volatile int g_lane_done[WG_SZ];
static std::function<void()> g_kernel_fn;

static inline unsigned int __builtin_amdgcn_mbcnt_lo(unsigned int mask, unsigned int init) {
  unsigned int lane = (unsigned int)(g_cur_tid & 63);
  unsigned int lo = lane < 32 ? ((1u << lane) - 1u) : 0xffffffffu;
  return init + (unsigned int)__builtin_popcount(mask & lo);
}

static inline size_t __ockl_get_group_id(unsigned int) { return (size_t)g_cur_gid; }
static inline size_t __ockl_get_local_id(unsigned int) { return (size_t)g_cur_tid; }
static inline size_t __ockl_get_local_size(unsigned int) { return (size_t)WG_SZ; }

static __attribute__((noinline)) void _yield_to_main() {
  asm volatile("" ::: "memory");
  swapcontext(&g_lane_ctx[g_cur_tid], &g_main_ctx);
  asm volatile("" ::: "memory");
}

static __attribute__((noinline)) int __builtin_amdgcn_ds_swizzle(int val, int pattern) {
  int w = g_cur_tid >> 6, l = g_cur_tid & 63;
  g_wave_vals[w][l] = val;
  _yield_to_main();
  int xor_m = (pattern >> 10) & 31;
  int res = g_wave_vals[w][l ^ xor_m];
  _yield_to_main();
  return res;
}

static __attribute__((noinline)) int _host_raw_bpermute(int addr, int val) {
  int w = g_cur_tid >> 6, l = g_cur_tid & 63;
  g_wave_vals[w][l] = val;
  _yield_to_main();
  int res = g_wave_vals[w][(addr >> 2) & 63];
  _yield_to_main();
  return res;
}

// Mirrors tinygrad's gfx900 _tg_bpermute_w32 preamble macro.
static inline int _tg_bpermute_w32(int addr, int val) {
  return _host_raw_bpermute(addr | ((int)(__builtin_amdgcn_mbcnt_lo(~0u, 0u) & 32u) << 2), val);
}
#define __builtin_amdgcn_ds_bpermute(addr, val) _tg_bpermute_w32((addr), (val))

static __attribute__((noinline)) int __builtin_amdgcn_readfirstlane(int val) {
  int w = g_cur_tid >> 6, l = g_cur_tid & 63;
  g_wave_vals[w][l] = val;
  _yield_to_main();
  int res = g_wave_vals[w][0];
  _yield_to_main();
  return res;
}

static __attribute__((noinline)) void __builtin_amdgcn_s_barrier() {
  _yield_to_main();
}

static void _lane_trampoline() {
  g_kernel_fn();
  g_lane_done[g_cur_tid] = 1;
  swapcontext(&g_lane_ctx[g_cur_tid], &g_main_ctx);
}

static void _run_grid(int n_wg, std::function<void()> fn) {
  g_kernel_fn = std::move(fn);
  for (int g = 0; g < n_wg; ++g) {
    g_cur_gid = g;
    for (int t = 0; t < WG_SZ; ++t) {
      g_lane_done[t] = 0;
      getcontext(&g_lane_ctx[t]);
      g_lane_ctx[t].uc_stack.ss_sp = g_stacks[t];
      g_lane_ctx[t].uc_stack.ss_size = sizeof(g_stacks[t]);
      g_lane_ctx[t].uc_link = nullptr;
      makecontext(&g_lane_ctx[t], _lane_trampoline, 0);
    }
    for (;;) {
      int any_active = 0;
      for (int t = 0; t < WG_SZ; ++t) {
        if (!g_lane_done[t]) {
          any_active = 1;
          g_cur_tid = t;
          swapcontext(&g_main_ctx, &g_lane_ctx[t]);
        }
      }
      if (!any_active) break;
    }
  }
}
"""


def _extract_host_kernel(u, renderer, cname: str) -> str:
  prg = to_program(u, renderer)
  src = next(x.arg for x in prg.src if x.op is Ops.SOURCE)
  m = re.search(
    r'extern "C" __attribute__\(\(global\)\) void __attribute__\(\(amdgpu_flat_work_group_size\([^)]+\)\)\)\s+(\w+)\(([^)]*)\)\s*\{',
    src,
  )
  assert m, f"could not parse HIP kernel signature for {cname}"
  params_h = m.group(2).replace("__hip_bfloat16", "uint16_t")
  body = src[m.end():].replace("__attribute__((shared))", "static volatile")
  p_names = [p.strip().split()[-1].lstrip("*") for p in params_h.split(",")]
  n_wg = next(int(r.vmax) + 1 for r in u.toposort() if r.op is Ops.RANGE and r.axis_type == AxisType.GLOBAL)
  return (
    f"static void _kern_{cname}({params_h}) {{\n{body}\n"
    f'extern "C" void run_{cname}({params_h}) {{\n'
    f'  _run_grid({n_wg}, [=]() {{ _kern_{cname}({", ".join(p_names)}); }});\n}}\n'
  )


def _f32_to_bf16(a: np.ndarray) -> np.ndarray:
  u = a.astype(np.float32).view(np.uint32)
  return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def _bf16_to_f32(u: np.ndarray) -> np.ndarray:
  return (u.astype(np.uint32) << 16).view(np.float32)


def _to_buf(a: np.ndarray, dt) -> np.ndarray:
  if dt == dtypes.float32: return np.ascontiguousarray(a.astype(np.float32))
  if dt == dtypes.half: return np.ascontiguousarray(a.astype(np.float16).view(np.uint16))
  return np.ascontiguousarray(_f32_to_bf16(a))


def _from_buf(b: np.ndarray, dt) -> np.ndarray:
  if dt == dtypes.float32: return b.astype(np.float32)
  if dt == dtypes.half: return b.view(np.float16).astype(np.float32)
  return _bf16_to_f32(b)


class TestQwen4B2bQ8P2P(unittest.TestCase):
  def test_q8_p2p_and_shexp_gate_gfx900_elf_audit(self):
    """Offline comgr compile of all 5 kernels verifying <=32 VGPRs, 0 B scratch, 0 spills, 0 flat ops."""
    from tinygrad.runtime.support.compiler_amd import compile_hip
    with Context(DEV="NULL:HIP:gfx900"):
      renderer = Device["NULL"].renderer

      def check_elf(u, max_vgpr: int, max_lds: int, label: str):
        prg = to_program(u, renderer)
        src = next(x.arg for x in prg.src if x.op is Ops.SOURCE)
        elf = compile_hip(src, "gfx900")
        with tempfile.NamedTemporaryFile(suffix=".elf") as f:
          f.write(elf); f.flush()
          notes = subprocess.check_output(["/opt/rocm/llvm/bin/llvm-readobj", "--notes", f.name], text=True)
          dis = subprocess.check_output(["/opt/rocm/llvm/bin/llvm-objdump", "-d", f.name], text=True)
        info = {}
        for ln in notes.splitlines():
          for k in (".vgpr_count:", ".sgpr_count:", ".group_segment_fixed_size:", ".private_segment_fixed_size:", ".vgpr_spill_count:", ".sgpr_spill_count:"):
            if k in ln: info[k.strip(".:")] = int(ln.split(k, 1)[1].strip())
        n_flat = sum(1 for ln in dis.splitlines() if "\tflat_" in ln)
        self.assertEqual(info["private_segment_fixed_size"], 0, f"{label}: scratch={info}")
        self.assertEqual(info["vgpr_spill_count"], 0, f"{label}: vgpr_spill={info}")
        self.assertEqual(info["sgpr_spill_count"], 0, f"{label}: sgpr_spill={info}")
        self.assertEqual(n_flat, 0, f"{label}: flat={n_flat}")
        self.assertLessEqual(info["vgpr_count"], max_vgpr, f"{label}: vgpr={info['vgpr_count']} > {max_vgpr}")
        self.assertLessEqual(info["group_segment_fixed_size"], max_lds, f"{label}: lds={info['group_segment_fixed_size']} > {max_lds}")

      for h_dt, w_dt in ((dtypes.half, dtypes.float32), (dtypes.half, dtypes.half),
                         (dtypes.float32, dtypes.float32), (dtypes.bfloat16, dtypes.bfloat16)):
        check_elf(K.gfx900_shexp_gate(1024, 2048, h_dt, w_dt), 32, 16, f"shexp_gate_{h_dt.name}_{w_dt.name}")
      for in_dt in (dtypes.float32, dtypes.half, dtypes.bfloat16):
        for hs in (False, True):
          check_elf(K.gfx900_q8_p2p_pack(1024, 352, 352, 352, 2048, in_dt, has_shexp=hs, sh_dt=in_dt), 32, 0, f"pack_{in_dt.name}_sh{int(hs)}")
          check_elf(K.gfx900_q8_p2p_add_pack(1024, 352, 352, 2048, in_dt, has_shexp=hs, sh_dt=in_dt), 32, 0, f"add_pack_{in_dt.name}_sh{int(hs)}")
          check_elf(K.gfx900_q8_p2p_add_unpack(1024, 704, 320, 352, 2048, in_dt, dtypes.half, has_shexp=hs, sh_dt=in_dt), 32, 0, f"add_unpack_{in_dt.name}_sh{int(hs)}")
      for out_dt in (dtypes.half, dtypes.float32, dtypes.bfloat16):
        check_elf(K.gfx900_q8_p2p_unpack_cat(1024, (352, 352, 320), 2048, out_dt), 32, 0, f"unpack_cat_n3_{out_dt.name}")
      check_elf(K.gfx900_q8_p2p_unpack_cat(64, (32, 32), 2048, dtypes.half), 32, 0, "unpack_cat_n2_half")
      check_elf(K.gfx900_q8_p2p_unpack_cat(1024, (352, 352, 320), 8192, dtypes.float32), 32, 0, "unpack_cat_ple8192_f32")

  def test_host_clang_literal_hip_numerical_parity(self):
    """Compile and execute the literal rendered HIP C of all 5 kernels on host CPU via Wave64 fiber simulation."""
    cxx = shutil.which("clang++") or "/opt/rocm/llvm/bin/clang++"
    if not os.path.exists(cxx): self.skipTest("clang++ not available")
    with Context(DEV="NULL:HIP:gfx900"):
      renderer = Device["NULL"].renderer
      specs = {
        "sg_f16_f32": K.gfx900_shexp_gate(64, 2048, dtypes.half, dtypes.float32),
        "sg_f16_f16": K.gfx900_shexp_gate(64, 2048, dtypes.half, dtypes.half),
        "sg_f32_f32": K.gfx900_shexp_gate(64, 2048, dtypes.float32, dtypes.float32),
        "sg_bf16_bf16": K.gfx900_shexp_gate(64, 2048, dtypes.bfloat16, dtypes.bfloat16),
      }
      # Test exact T_pad=64 (D=2048), T_pad=512 (D=128), T_pad=1024 (D=128) for fast (<5s) exact uneven-shard coverage!
      cfgs = [
        (64, 32, [(0, 32), (32, 32)], 2048, "t64", [45, 64]),
        (512, 176, [(0, 176), (176, 176), (352, 160)], 128, "t512", [300, 512]),
        (1024, 352, [(0, 352), (352, 352), (704, 320)], 128, "t1024", [600, 1024]),
      ]
      for T_pad, T_loc, chunks, D, pfx, _ in cfgs:
        for i, (s, tc) in enumerate(chunks):
          for hs in (False, True):
            for dt, dtag in ((dtypes.float32, "f32"), (dtypes.half, "f16"), (dtypes.bfloat16, "bf16")):
              if T_pad > 64 and dtag != "f32": continue
              specs[f"pk_{pfx}_c{i}_{dtag}_sh{int(hs)}"] = K.gfx900_q8_p2p_pack(T_pad, s, s, tc, D, dt, has_shexp=hs, sh_dt=dt)
              specs[f"ap_{pfx}_c{i}_{dtag}_sh{int(hs)}"] = K.gfx900_q8_p2p_add_pack(T_pad, s, tc, D, dt, has_shexp=hs, sh_dt=dt)
              specs[f"au_{pfx}_c{i}_{dtag}_sh{int(hs)}"] = K.gfx900_q8_p2p_add_unpack(T_pad, s, tc, T_loc, D, dt, dtypes.half, has_shexp=hs, sh_dt=dt)
          specs[f"agpk_{pfx}_c{i}_f16"] = K.gfx900_q8_p2p_pack(T_loc, 0, s, tc, D, dtypes.half)
        specs[f"aguc_{pfx}_f16"] = K.gfx900_q8_p2p_unpack_cat(T_pad, tuple(tc for _, tc in chunks), D, dtypes.half)
      # PLE D=8192 f32 AllGather
      specs["ple_pk0"] = K.gfx900_q8_p2p_pack(16, 0, 0, 16, 8192, dtypes.float32)
      specs["ple_pk1"] = K.gfx900_q8_p2p_pack(16, 0, 16, 16, 8192, dtypes.float32)
      specs["ple_uc"] = K.gfx900_q8_p2p_unpack_cat(32, (16, 16), 8192, dtypes.float32)

      full_cpp = "\n".join([_HOST_WAVE64_PREAMBLE, *(_extract_host_kernel(u, renderer, k) for k, u in specs.items())])

    with tempfile.TemporaryDirectory() as td:
      cpp_f, so_f = os.path.join(td, "sim.cpp"), os.path.join(td, "sim.so")
      with open(cpp_f, "w") as f: f.write(full_cpp)
      subprocess.check_call([cxx, "-O2", "-shared", "-fPIC", "-Wno-deprecated-declarations", cpp_f, "-o", so_f])
      lib = ctypes.CDLL(so_f)
      rng = np.random.default_rng(123)

      # 1. gfx900_shexp_gate
      for h_dt, w_dt, tag in ((dtypes.half, dtypes.float32, "sg_f16_f32"), (dtypes.half, dtypes.half, "sg_f16_f16"),
                              (dtypes.float32, dtypes.float32, "sg_f32_f32"), (dtypes.bfloat16, dtypes.bfloat16, "sg_bf16_bf16")):
        hb = _to_buf(rng.standard_normal((1, 64, 2048)) * 0.1, h_dt)
        wb = _to_buf(rng.standard_normal((2048,)) * 0.1, w_dt)
        for vtok in (37, 64):
          out = np.full((1, 64, 1), 99.0, dtype=np.float32)
          getattr(lib, f"run_{tag}")(out.ctypes.data_as(ctypes.c_void_p), hb.ctypes.data_as(ctypes.c_void_p),
                                     wb.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(vtok))
          ref = 1.0 / (1.0 + np.exp(-np.sum(_from_buf(hb, h_dt) * _from_buf(wb, w_dt), axis=-1, keepdims=True)))
          ref[:, vtok:, :] = 0.0
          self.assertLess(float(np.max(np.abs(out - ref))), 1e-5, f"{tag} vtok={vtok}")

      # 2. 3-GPU Ring Reduce-Scatter (Gaussian + 20x Outlier, plain + fused shexp, NaN poison beyond vtok)
      for dist in ("gaussian", "outlier_20x"):
        for T_pad, T_loc, chunks, D, pfx, vtoks in cfgs:
          rb = K.q8_p2p_row_bytes(D)
          for hs in (False, True):
            for dt, dtag in ((dtypes.float32, "f32"), (dtypes.half, "f16"), (dtypes.bfloat16, "bf16")):
              if T_pad > 64 and dtag != "f32": continue
              x_all = rng.standard_normal((3, 1, T_pad, D)).astype(np.float32) * 0.5
              sh_all = rng.standard_normal((3, 1, T_pad, D)).astype(np.float32) * 0.5
              if dist == "outlier_20x":
                oc = rng.choice(D, size=max(4, D // 64), replace=False)
                x_all[:, :, :, oc] *= 20.0
                sh_all[:, :, :, oc] *= 20.0
              sg_np = rng.uniform(0.1, 0.9, size=(1, T_pad, 1)).astype(np.float32)
              xb_orig = [_to_buf(x_all[d], dt) for d in range(3)]
              shb_orig = [_to_buf(sh_all[d], dt) for d in range(3)]
              for vtok in vtoks:
                xb = [b.copy() for b in xb_orig]
                shb = [b.copy() for b in shb_orig]
                if vtok < T_pad and dt == dtypes.float32:
                  for d in range(3):
                    xb[d][:, vtok:, :] = np.nan
                    shb[d][:, vtok:, :] = np.nan
                got_chunks = []
                for i, (s, tc) in enumerate(chunks):
                  src0, d1 = (i + 1) % 3, (i + 2) % 3
                  q0 = np.full((tc * rb,), 0xA5, dtype=np.uint8)
                  q1 = np.full((tc * rb,), 0x5A, dtype=np.uint8)
                  out_i = np.full((1, T_loc, D), 0x7E00, dtype=np.uint16)
                  pk_fn = getattr(lib, f"run_pk_{pfx}_c{i}_{dtag}_sh{int(hs)}")
                  ap_fn = getattr(lib, f"run_ap_{pfx}_c{i}_{dtag}_sh{int(hs)}")
                  au_fn = getattr(lib, f"run_au_{pfx}_c{i}_{dtag}_sh{int(hs)}")
                  if hs:
                    pk_fn(q0.ctypes.data_as(ctypes.c_void_p), xb[src0].ctypes.data_as(ctypes.c_void_p), shb[src0].ctypes.data_as(ctypes.c_void_p), sg_np.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(vtok))
                    ap_fn(q1.ctypes.data_as(ctypes.c_void_p), q0.ctypes.data_as(ctypes.c_void_p), xb[d1].ctypes.data_as(ctypes.c_void_p), shb[d1].ctypes.data_as(ctypes.c_void_p), sg_np.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(vtok))
                    au_fn(out_i.ctypes.data_as(ctypes.c_void_p), q1.ctypes.data_as(ctypes.c_void_p), xb[i].ctypes.data_as(ctypes.c_void_p), shb[i].ctypes.data_as(ctypes.c_void_p), sg_np.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(vtok))
                  else:
                    pk_fn(q0.ctypes.data_as(ctypes.c_void_p), xb[src0].ctypes.data_as(ctypes.c_void_p), ctypes.c_int(vtok))
                    ap_fn(q1.ctypes.data_as(ctypes.c_void_p), q0.ctypes.data_as(ctypes.c_void_p), xb[d1].ctypes.data_as(ctypes.c_void_p), ctypes.c_int(vtok))
                    au_fn(out_i.ctypes.data_as(ctypes.c_void_p), q1.ctypes.data_as(ctypes.c_void_p), xb[i].ctypes.data_as(ctypes.c_void_p), ctypes.c_int(vtok))
                  got_f = out_i.view(np.float16).astype(np.float32)
                  self.assertFalse(np.any(np.isnan(got_f)))
                  if tc < T_loc: self.assertTrue(np.all(got_f[:, tc:, :] == 0.0))
                  vh = max(0, min(tc, vtok - s))
                  if vh < tc: self.assertTrue(np.all(got_f[:, vh:, :] == 0.0))
                  got_chunks.append(got_f[:, :tc, :])
                got = np.concatenate(got_chunks, axis=1)
                ref_sum = sum(_from_buf(xb[d], dt)[:, :vtok, :] + (_from_buf(shb[d], dt)[:, :vtok, :] * sg_np[:, :vtok, :] if hs else 0.0) for d in range(3))
                rel_rms = float(np.sqrt(np.mean((got[:, :vtok, :] - ref_sum) ** 2)) / np.sqrt(np.mean(ref_sum ** 2)))
                self.assertLess(rel_rms, 0.007 if dist == "gaussian" else 0.025, f"RS {dist} {pfx} {dtag} sh={hs}: {rel_rms}")

      # 3. 3-GPU Ring AllGather + PLE D=8192
      for T_pad, T_loc, chunks, D, pfx, vtoks in cfgs:
        rb = K.q8_p2p_row_bytes(D)
        full = rng.standard_normal((1, T_pad, D)).astype(np.float16).astype(np.float32)
        for vtok in vtoks:
          qs = []
          for i, (s, tc) in enumerate(chunks):
            loc = np.zeros((1, T_loc, D), dtype=np.float32)
            loc[:, :tc, :] = full[:, s:s + tc, :]
            loc_b = _to_buf(loc, dtypes.half)
            q_i = np.full((tc * rb,), 0xCC, dtype=np.uint8)
            getattr(lib, f"run_agpk_{pfx}_c{i}_f16")(q_i.ctypes.data_as(ctypes.c_void_p), loc_b.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(vtok))
            qs.append(q_i)
          out_ag = np.full((1, T_pad, D), 0x7E00, dtype=np.uint16)
          getattr(lib, f"run_aguc_{pfx}_f16")(out_ag.ctypes.data_as(ctypes.c_void_p), *(q.ctypes.data_as(ctypes.c_void_p) for q in qs), ctypes.c_int(vtok))
          got = out_ag.view(np.float16).astype(np.float32)
          if vtok < T_pad: self.assertTrue(np.all(got[:, vtok:, :] == 0.0))
          rel_rms = float(np.sqrt(np.mean((got[:, :vtok, :] - full[:, :vtok, :]) ** 2)) / np.sqrt(np.mean(full[:, :vtok, :] ** 2)))
          self.assertLess(rel_rms, 0.007, f"AG {pfx}: {rel_rms}")

      rb_ple = K.q8_p2p_row_bytes(8192)
      ple_full = rng.standard_normal((1, 32, 8192)).astype(np.float32)
      q0, q1 = np.zeros((16 * rb_ple,), dtype=np.uint8), np.zeros((16 * rb_ple,), dtype=np.uint8)
      c0, c1 = np.ascontiguousarray(ple_full[:, :16, :]), np.ascontiguousarray(ple_full[:, 16:, :])
      lib.run_ple_pk0(q0.ctypes.data_as(ctypes.c_void_p), c0.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(32))
      lib.run_ple_pk1(q1.ctypes.data_as(ctypes.c_void_p), c1.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(32))
      out_ple = np.zeros((1, 32, 8192), dtype=np.float32)
      lib.run_ple_uc(out_ple.ctypes.data_as(ctypes.c_void_p), q0.ctypes.data_as(ctypes.c_void_p), q1.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(32))
      ple_rms = float(np.sqrt(np.mean((out_ple - ple_full) ** 2)) / np.sqrt(np.mean(ple_full ** 2)))
      self.assertLess(ple_rms, 0.007)

  def test_qwen4_b2b_q8_p2p_lowering_copy_sizes_and_kill_switch(self):
    """Verify full 2-layer B2b lowering (cs=64,256,512,1024 + decode T=1..4), exact 1.94x P2P byte drop,
    gfx900_shexp_gate scheduling, zero shexp r_128 fallback, and GFX900_B2B_Q8_P2P=0 kill switch."""
    def capture(q8_p2p: int, cs: int, with_ple: bool = True, run_decode: bool = False):
      buf = io.StringIO()
      with Context(DEV="NULL:HIP:gfx900", SLOP=2, KV_Q8=1, TOPK_SAMPLE=1, B2B_MAX_CS=1024,
                   QWEN4_B2B_SHARD_QSA=1, GFX900_B2B_SEQ_PAR_MHC=1, GFX900_QSA_SEL_GROUP=4,
                   GFX900_B2B_Q8_P2P=q8_p2p), \
           patch("tinygrad.llm.ops.amd_target", return_value=(9, 0, 0)):
        kv, entries, ple_entry = _make_b2b_model(ctx=4096, n_blk=2, with_ple=with_ple, with_mtp=False)
        w, _, _, _ = load_gguf_weights(kv, entries, shard=3, keep_mtp=False)
        r = qwen4_mod.build(kv, w, max_context=4096, ple_entry=ple_entry, mtp=0, n_slots=1)
        with Context(DEBUG=2), redirect_stdout(buf):
          r.prefill_range([1] * cs, 0, cs, 0.0, chunk_size=cs)
        if run_decode:
          for T_d in range(1, 5):
            r.decode_one(1, cs + T_d - 1, [1] * (cs + T_d), 0.0)
      clean = re.sub(r"\x1b\[[0-9;]*m", "", buf.getvalue())
      sizes = Counter()
      tot_b = 0.0
      kernels = Counter()
      for l in clean.splitlines():
        if not l.startswith("*** NULL"): continue
        if " copy " in l and "CPU" not in l and "NPY" not in l and "PYTHON" not in l:
          m = re.search(r"copy\s+([\d.]+)\s*(B|KB|MB|GB)", l)
          if m:
            v, u = float(m.group(1)), m.group(2)
            tot_b += v * (1024**3 if u == "GB" else 1024**2 if u == "MB" else 1024 if u == "KB" else 1)
            sizes[f"{m.group(1)} {u}"] += 1
        elif " copy " not in l:
          parts = l.split()
          if len(parts) >= 4: kernels[parts[3]] += 1
      return tot_b, sizes, kernels

    # Check cs=1024 with PLE: exact 1.94x per-layer hop drop (726 KB = 743,424 B & 660 KB = 675,840 B) + 3.88x PLE drop
    b0, sz0, k0 = capture(0, 1024, with_ple=True)
    b1, sz1, k1 = capture(1, 1024, with_ple=True, run_decode=True)
    self.assertEqual(sz0.get("1.38 MB", 0), 32)
    self.assertEqual(sz0.get("1.25 MB", 0), 16)
    self.assertEqual(sz0.get("11.00 MB", 0), 4)
    self.assertEqual(sz0.get("10.00 MB", 0), 2)
    self.assertEqual(sz1.get("726.00 KB", 0), 32)
    self.assertEqual(sz1.get("660.00 KB", 0), 16)
    self.assertEqual(sz1.get("2.84 MB", 0), 4)
    self.assertEqual(sz1.get("2.58 MB", 0), 2)
    self.assertEqual(sz1.get("1.38 MB", 0), 0)
    self.assertEqual(sz1.get("1.25 MB", 0), 0)
    self.assertEqual(sz1.get("11.00 MB", 0), 0)
    self.assertLess(b1, b0 * 0.50, f"Expected >2x total P2P reduction with PLE: {b1/1e6:.2f} vs {b0/1e6:.2f} MB")

    # Verify gfx900_shexp_gate scheduled and zero r_128_32_8_16_4_8 shexp fallback
    self.assertGreater(k1.get("gfx900_shexp_gate_f16_f32", 0), 0)
    self.assertEqual(k1.get("r_128_32_8_16_4_8", 0), 0)
    self.assertGreater(k1.get("gfx900_q8_p2p_pack_f32_sh1", 0), 0)
    self.assertGreater(k1.get("gfx900_q8_p2p_add_pack_f32_sh1", 0), 0)
    self.assertGreater(k1.get("gfx900_q8_p2p_add_unpack_f32_f16_sh1", 0), 0)
    self.assertGreater(k1.get("gfx900_q8_p2p_unpack_cat_n3_f16", 0), 0)
    self.assertGreater(k1.get("gfx900_q8_p2p_unpack_cat_n3_f32", 0), 0)
    # Kill switch Q8_P2P=0 must have zero q8_p2p kernels
    self.assertFalse(any("q8_p2p" in k for k in k0))

    # Lower cleanly across cs=64, 256, 512 with Q8_P2P=1
    for cs in (64, 256, 512):
      _, sz_c, k_c = capture(1, cs, with_ple=False)
      self.assertGreater(k_c.get("gfx900_shexp_gate_f16_f32", 0), 0)
      self.assertTrue(any("gfx900_q8_p2p_unpack_cat" in k for k in k_c))


if __name__ == "__main__":
  unittest.main()
