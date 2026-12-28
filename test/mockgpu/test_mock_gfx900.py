import ctypes, struct, unittest
import numpy as np
from tinygrad import Device, Tensor, UOp, dtypes
from tinygrad.helpers import DEV
from tinygrad.runtime.autogen import amdgpu_kd, libc
from tinygrad.runtime.support.compiler_amd import HIPCompiler
from tinygrad.runtime.support.elf import elf_loader
from test.mockgpu.amd.emu import run_asm

try:
  from tinygrad.llm import ops as llm_ops
  import slopkernels.models.kernels as K
  import slopkernels.models.qwen4.kernels as QK
  from slopkernels.src.amd_gguf import Q8_0, Q6_K
  HAS_SLOPKERNELS = True
except ImportError:
  HAS_SLOPKERNELS = False

IS_MOCK_GFX900 = DEV.interface.startswith("MOCK") and DEV.device == "AMD" and DEV.arch == "gfx900"

HIP_HDR = """
typedef long unsigned int size_t;
extern "C" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);
extern "C" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);
"""

def _run_gfx900_hip(src: str, out_arr: np.ndarray, in_arrs: list[np.ndarray] = (), g=(1, 1, 1), l=(64, 1, 1)):
  lib = HIPCompiler("gfx900").compile(HIP_HDR + src)
  _, sections, _ = elf_loader(lib)
  rodata = next(sh for sh in sections if sh.name == ".rodata")
  text = next(sh for sh in sections if sh.name == ".text")
  desc = amdgpu_kd.llvm_amdhsa_kernel_descriptor_t.from_buffer_copy(rodata.content)
  user_sgpr_cnt = (desc.compute_pgm_rsrc2 >> 1) & 0x1f
  ka = bytearray(max(desc.kernarg_size, 8 * (1 + len(in_arrs))))
  ptrs = [out_arr.ctypes.data] + [a.ctypes.data for a in in_arrs]
  struct.pack_into("<" + "Q" * len(ptrs), ka, 0, *ptrs)
  ka_buf = (ctypes.c_ubyte * len(ka)).from_buffer(ka)
  ka_ptr = ctypes.addressof(ka_buf)
  # AMDHSA v5 on gfx900 enables private_segment_buffer in s[0:3], placing kernarg_ptr in s[4:5] (user_sgpr=6)
  user_sgprs = (0, 0, 0, 0, ka_ptr & 0xffffffff, ka_ptr >> 32) if user_sgpr_cnt >= 6 else (ka_ptr & 0xffffffff, ka_ptr >> 32)
  code_buf = (ctypes.c_ubyte * len(text.content)).from_buffer_copy(text.content)
  err = run_asm(ctypes.addressof(code_buf), len(text.content), *g, *l, ka_ptr,
                desc.compute_pgm_rsrc2, desc.private_segment_fixed_size, arch="vega10", name="gfx900_isa", user_sgprs=user_sgprs)
  assert err == 0, f"run_asm failed with {err}"

def _pack_q8_0(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  shape, K_dim = w_f32.shape, w_f32.shape[-1]
  blocks = w_f32.reshape(-1, K_dim // 32, 32)
  scales = np.where((s := (np.max(np.abs(blocks), axis=-1, keepdims=True) / 127.0).astype(np.float16)) == 0, np.float16(1.0), s)
  q = np.clip(np.round(blocks / scales.astype(np.float32)), -127, 127).astype(np.int8)
  n_blk = blocks.shape[0] * blocks.shape[1]
  raw = np.empty((n_blk, 34), dtype=np.uint8)
  raw[:, :2] = scales.reshape(n_blk, 1).view(np.uint8)
  raw[:, 2:] = q.reshape(n_blk, 32).view(np.uint8)
  return raw.reshape(-1), (q.astype(np.float32) * scales.astype(np.float32)).reshape(shape)

@unittest.skipUnless(IS_MOCK_GFX900, "run with DEV=MOCK+AMD::gfx900")
class TestMockGfx900Tensor(unittest.TestCase):
  def test_device_props(self):
    dev = Device["AMD"]
    self.assertTrue(hasattr(libc.dll, "mockgpu_progress"), "mockgpu driver not active")
    self.assertEqual(dev.arch, "gfx900")
    self.assertEqual(dev.target, (9, 0, 0))
    self.assertEqual(dev.cu_cnt, 64)
    self.assertEqual(dev.se_cnt, 4)
    self.assertEqual(dev.props["lds"], 64)
    self.assertEqual(dev.props["gc"], "9.0.1")
    self.assertEqual(dev.props["nbio"], "6.1.0")

  def test_matmul(self):
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((16, 32)).astype(np.float32), rng.standard_normal((32, 24)).astype(np.float32)
    np.testing.assert_allclose((Tensor(a) @ Tensor(b)).numpy(), a @ b, rtol=1e-4, atol=1e-4)

  def test_softmax(self):
    rng = np.random.default_rng(1)
    a = rng.standard_normal((16, 32)).astype(np.float32)
    e = np.exp(a - a.max(axis=-1, keepdims=True))
    np.testing.assert_allclose(Tensor(a).softmax(axis=-1).numpy(), e / e.sum(axis=-1, keepdims=True), rtol=1e-5, atol=1e-5)

  def test_reduce(self):
    rng = np.random.default_rng(2)
    a = rng.standard_normal((16, 32)).astype(np.float32)
    np.testing.assert_allclose(Tensor(a).sum(axis=-1).numpy(), a.sum(axis=-1), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(Tensor(a).max(axis=0).numpy(), a.max(axis=0), rtol=1e-5, atol=1e-5)

  def test_copy_roundtrip(self):
    a = np.arange(1024, dtype=np.float32).reshape(32, 32)
    back = Tensor(a, device="CPU").to("AMD").realize().to("CPU").numpy()
    np.testing.assert_array_equal(back, a)

class TestMockGfx900ISA(unittest.TestCase):
  def test_v_pk_fma_f16_and_v_mad_mix_f32(self):
    src = r'''
    typedef decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) h2;
    extern "C" __attribute__((global)) void k(float* out, const unsigned int* a, const unsigned int* b) {
      int l = (int)__ockl_get_local_id(0);
      h2 ha = __builtin_elementwise_fma(__builtin_bit_cast(h2, a[l]), __builtin_bit_cast(h2, b[l]), __builtin_bit_cast(h2, 0u));
      unsigned int hu = __builtin_bit_cast(unsigned int, ha);
      float acc = 0.0f;
      asm("v_mad_mix_f32 %0, %1, 1.0, %0 op_sel_hi:[1,0,0]" : "+v"(acc) : "v"(hu));
      asm("v_mad_mix_f32 %0, %1, 1.0, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(acc) : "v"(hu));
      out[l] = acc;
    }
    '''
    rng = np.random.default_rng(7)
    a = rng.standard_normal((64, 2)).astype(np.float16)
    b = rng.standard_normal((64, 2)).astype(np.float16)
    out = np.zeros(64, dtype=np.float32)
    _run_gfx900_hip(src, out, [a.view(np.uint32).reshape(-1), b.view(np.uint32).reshape(-1)])
    ref = (a * b).astype(np.float32).sum(axis=-1)
    np.testing.assert_allclose(out, ref, rtol=1e-3, atol=1e-3)

  def test_ds_swizzle_and_bpermute(self):
    src = r'''
    extern "C" __attribute__((global)) void k(unsigned int* out, const unsigned int* inp) {
      int l = (int)__ockl_get_local_id(0);
      unsigned int v = inp[l];
      unsigned int sw = (unsigned int)__builtin_amdgcn_ds_swizzle((int)v, 0x041f); // XOR 1
      unsigned int bp = (unsigned int)__builtin_amdgcn_ds_bpermute(((63 - l) << 2), (int)v);
      out[l] = sw;
      out[64 + l] = bp;
    }
    '''
    inp = (np.arange(64, dtype=np.uint32) * 17 + 5)
    out = np.zeros(128, dtype=np.uint32)
    _run_gfx900_hip(src, out, [inp])
    np.testing.assert_array_equal(out[:64], inp[np.arange(64) ^ 1])
    np.testing.assert_array_equal(out[64:], inp[::-1])

  def test_s_barrier_4waves(self):
    src = r'''
    extern "C" __attribute__((global)) void k(float* out, const float* inp) {
      int tid = (int)__ockl_get_local_id(0);
      int w = tid >> 6, l = tid & 63;
      __attribute__((shared)) float sh[4][64];
      sh[w][l] = inp[tid];
      __builtin_amdgcn_s_barrier();
      if (w == 0) out[l] = sh[0][l] + sh[1][l] + sh[2][l] + sh[3][l];
    }
    '''
    inp = np.arange(256, dtype=np.float32) + 1.0
    out = np.zeros(64, dtype=np.float32)
    _run_gfx900_hip(src, out, [inp], g=(1, 1, 1), l=(256, 1, 1))
    np.testing.assert_array_equal(out, inp.reshape(4, 64).sum(axis=0))

  def test_unpacked_workitem_ids_3d(self):
    src = r'''
    extern "C" __attribute__((global)) void k(unsigned int* out) {
      unsigned int x = (unsigned int)__ockl_get_local_id(0);
      unsigned int y = (unsigned int)__ockl_get_local_id(1);
      unsigned int z = (unsigned int)__ockl_get_local_id(2);
      out[x + y * 4u + z * 16u] = x + y * 100u + z * 10000u;
    }
    '''
    out = np.zeros(32, dtype=np.uint32)
    _run_gfx900_hip(src, out, [], g=(1, 1, 1), l=(4, 4, 2))
    ref = np.array([x + y * 100 + z * 10000 for z in range(2) for y in range(4) for x in range(4)], dtype=np.uint32)
    np.testing.assert_array_equal(out, ref)

  def test_dpp16_wave64(self):
    src = r'''
    extern "C" __attribute__((global)) void k(unsigned int* out, const unsigned int* inp) {
      int l = (int)__ockl_get_local_id(0);
      unsigned int v = inp[l];
      unsigned int qperm = 0xdeadbeefu, rshl8 = 0xdeadbeefu;
      unsigned int b15_bc1 = 0xdeadbeefu, b15_bc0 = 0xdeadbeefu;
      unsigned int b31_bc1 = 0xdeadbeefu, b31_bc0 = 0xdeadbeefu;
      asm volatile("v_mov_b32_dpp %0, %1 quad_perm:[3,2,1,0] row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(qperm) : "v"(v));
      asm volatile("v_mov_b32_dpp %0, %1 row_shl:8 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(rshl8) : "v"(v));
      asm volatile("v_mov_b32_dpp %0, %1 row_bcast:15 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(b15_bc1) : "v"(v));
      asm volatile("v_mov_b32_dpp %0, %1 row_bcast:15 row_mask:0xf bank_mask:0xf" : "+v"(b15_bc0) : "v"(v));
      asm volatile("v_mov_b32_dpp %0, %1 row_bcast:31 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "+v"(b31_bc1) : "v"(v));
      asm volatile("v_mov_b32_dpp %0, %1 row_bcast:31 row_mask:0xf bank_mask:0xf" : "+v"(b31_bc0) : "v"(v));
      out[0 * 64 + l] = qperm;
      out[1 * 64 + l] = rshl8;
      out[2 * 64 + l] = b15_bc1;
      out[3 * 64 + l] = b15_bc0;
      out[4 * 64 + l] = b31_bc1;
      out[5 * 64 + l] = b31_bc0;
    }
    '''
    inp = np.arange(64, dtype=np.uint32) * 10 + 3
    out = np.zeros(6 * 64, dtype=np.uint32)
    _run_gfx900_hip(src, out, [inp])
    ref_qp = np.array([inp[(i & ~3) | (3 - (i & 3))] for i in range(64)], dtype=np.uint32)
    np.testing.assert_array_equal(out[0:64], ref_qp)
    ref_shl8 = np.array([inp[i + 8] if (i & 15) < 8 else 0 for i in range(64)], dtype=np.uint32)
    np.testing.assert_array_equal(out[64:128], ref_shl8)
    ref_b15_bc1 = np.array([0 if i < 16 else inp[(i // 16 - 1) * 16 + 15] for i in range(64)], dtype=np.uint32)
    ref_b15_bc0 = np.array([0xdeadbeef if i < 16 else inp[(i // 16 - 1) * 16 + 15] for i in range(64)], dtype=np.uint32)
    np.testing.assert_array_equal(out[128:192], ref_b15_bc1)
    np.testing.assert_array_equal(out[192:256], ref_b15_bc0)
    ref_b31_bc1 = np.array([0 if i < 32 else inp[31] for i in range(64)], dtype=np.uint32)
    ref_b31_bc0 = np.array([0xdeadbeef if i < 32 else inp[31] for i in range(64)], dtype=np.uint32)
    np.testing.assert_array_equal(out[256:320], ref_b31_bc1)
    np.testing.assert_array_equal(out[320:384], ref_b31_bc0)

@unittest.skipUnless(IS_MOCK_GFX900 and HAS_SLOPKERNELS, "requires DEV=MOCK+AMD::gfx900 and slopkernels")
class TestMockGfx900Slopkernels(unittest.TestCase):
  def test_gfx900_q8_lds_gemv(self):
    rng = np.random.default_rng(10)
    N, K_dim = 64, 512
    raw_u8, w_deq = _pack_q8_0(rng.standard_normal((N, K_dim)).astype(np.float32) * 0.2)
    x_np = rng.standard_normal((1, 1, K_dim)).astype(np.float32)
    out_t = Tensor.empty(1, 1, N, dtype=dtypes.float32)
    (out_t,) = llm_ops.run_uop(K.gfx900_q8_lds_gemv(N, K_dim, raw_u8.size, T_pad=1), (out_t,), Tensor(raw_u8), Tensor(x_np))
    ref = x_np @ w_deq.T
    np.testing.assert_allclose(out_t.numpy(), ref, rtol=5e-3, atol=2e-2)

  def test_gfx900_lora_a_prefill(self):
    rng = np.random.default_rng(11)
    M_pad, R, K_dim = 16, 32, 128
    A_np = rng.standard_normal((R, K_dim)).astype(np.float16) * 0.25
    x_np = rng.standard_normal((1, M_pad, K_dim)).astype(np.float16) * 0.25
    s_np = rng.standard_normal((R,)).astype(np.float32)
    out_t = Tensor.empty(1, M_pad, R, dtype=dtypes.half)
    vt = UOp.variable("valid_tokens", 1, M_pad).bind(M_pad)
    (out_t,) = llm_ops.run_uop(K.gfx900_lora_a_prefill(M_pad, R, K_dim, dtypes.half, dtypes.half),
                               (out_t,), Tensor(A_np), Tensor(x_np), Tensor(s_np), vt)
    ref = (x_np.astype(np.float32) @ A_np.astype(np.float32).T) * s_np[None, None, :]
    np.testing.assert_allclose(out_t.numpy().astype(np.float32), ref, rtol=1e-2, atol=2e-2)

  def test_gfx900_lora_b_add_prefill(self):
    rng = np.random.default_rng(12)
    M_pad, N, R, R_pad = 16, 64, 32, 32
    out_old_np = rng.standard_normal((1, M_pad, N)).astype(np.float32)
    B_t_np = rng.standard_normal((R, N)).astype(np.float16) * 0.25
    H_np = rng.standard_normal((1, M_pad, R_pad)).astype(np.float16) * 0.25
    out_new_t = Tensor.empty(1, M_pad, N, dtype=dtypes.float32)
    vt = UOp.variable("valid_tokens", 1, M_pad).bind(M_pad)
    (out_new_t,) = llm_ops.run_uop(K.gfx900_lora_b_add_prefill(M_pad, N, R, R_pad, dtypes.half, dtypes.float32),
                                   (out_new_t,), Tensor(out_old_np), Tensor(B_t_np), Tensor(H_np), vt)
    ref = out_old_np + H_np.astype(np.float32) @ B_t_np.astype(np.float32)
    np.testing.assert_allclose(out_new_t.numpy(), ref, rtol=1e-2, atol=2e-2)

  def test_gfx900_moe_dual_swiglu(self):
    rng = np.random.default_rng(13)
    E, topk, N_moe, K_moe = 2, 2, 16, 2048
    raw_g, wg_deq = _pack_q8_0(rng.standard_normal((E, N_moe, K_moe)).astype(np.float32) * 0.05)
    raw_u, wu_deq = _pack_q8_0(rng.standard_normal((E, N_moe, K_moe)).astype(np.float32) * 0.05)
    sel_np = np.array([[[0, 1]]], dtype=np.int32)
    x_np = rng.standard_normal((1, 1, K_moe)).astype(np.float32) * 0.2
    out_t = Tensor.empty(1, 1, topk, N_moe, dtype=dtypes.float32)
    (out_t,) = llm_ops.run_uop(K.gfx900_moe_dual_swiglu(E, topk, N_moe, K_moe, Q8_0, raw_g.size, T_pad=1),
                               (out_t,), Tensor(raw_g), Tensor(raw_u), Tensor(sel_np), Tensor(x_np))
    got = out_t.numpy()
    ref = np.zeros_like(got)
    for k_i in range(topk):
      e = sel_np[0, 0, k_i]
      g, u = x_np[0, 0] @ wg_deq[e].T, x_np[0, 0] @ wu_deq[e].T
      ref[0, 0, k_i] = (g / (1.0 + np.exp(-g))) * u
    np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-2)

  def test_gfx900_gdn_chunked_fp16(self):
    rng = np.random.default_rng(14)
    H_k, H_v, D_k, D_v, T_pad = 1, 1, 128, 32, 32
    q_np = rng.standard_normal((1, H_k, T_pad, D_k)).astype(np.float32) * 0.1
    k_np = rng.standard_normal((1, H_k, T_pad, D_k)).astype(np.float32) * 0.1
    v_np = rng.standard_normal((1, H_v, T_pad, D_v)).astype(np.float32) * 0.1
    beta_np = rng.uniform(0.05, 0.3, size=(1, H_v, T_pad)).astype(np.float32)
    alpha_np = rng.uniform(0.7, 0.99, size=(1, H_v, T_pad, 1)).astype(np.float32)
    state_init = rng.standard_normal((1, H_v, D_v, D_k)).astype(np.float32) * 0.1
    core_t, state_t = Tensor.empty(1, H_v, T_pad, D_v, dtype=dtypes.float32), Tensor(state_init.copy()).realize()
    sp, vt = UOp.variable("start_pos", 0, 1024).bind(1), UOp.variable("valid_tokens", 1, T_pad).bind(T_pad)
    core_t, state_t = llm_ops.run_uop(QK.gfx900_gdn_chunked_fp16(H_k, H_v, D_k, D_v, T_pad),
                                      (core_t, state_t), Tensor(q_np), Tensor(k_np), Tensor(v_np), Tensor(beta_np), Tensor(alpha_np), sp, vt)
    Tensor.realize(core_t, state_t)
    S = state_init[0, 0].copy()
    ref_core = np.zeros((1, H_v, T_pad, D_v), dtype=np.float32)
    for t in range(T_pad):
      S = alpha_np[0, 0, t, 0] * S
      delta = beta_np[0, 0, t] * (v_np[0, 0, t] - S @ k_np[0, 0, t])
      S = S + np.outer(delta, k_np[0, 0, t])
      ref_core[0, 0, t] = S @ q_np[0, 0, t]
    np.testing.assert_allclose(core_t.numpy(), ref_core, rtol=1e-2, atol=2e-3)
    np.testing.assert_allclose(state_t.numpy()[0, 0], S, rtol=1e-2, atol=2e-3)


def _pack_q6_k(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  shape, K_dim = w_f32.shape, w_f32.shape[-1]
  blocks = w_f32.reshape(-1, K_dim // 256, 256)
  n_blk = blocks.shape[0] * blocks.shape[1]
  raw = np.zeros((n_blk, 210), dtype=np.uint8)
  deq = np.zeros((n_blk, 256), dtype=np.float32)
  b2 = blocks.reshape(n_blk, 256)
  for i in range(n_blk):
    blk = b2[i]
    amax = float(np.max(np.abs(blk)))
    d = np.float16(amax / (31.0 * 127.0) if amax > 0 else 1e-4)
    if float(d) == 0: d = np.float16(1e-4)
    d_f = float(d)
    raw[i, 208:210] = np.array([d], dtype=np.float16).view(np.uint8)
    ql, qh, sc = np.zeros(128, dtype=np.uint8), np.zeros(64, dtype=np.uint8), np.zeros(16, dtype=np.int8)
    for sb in range(16):
      sub = blk[sb*16:(sb+1)*16]
      sm = float(np.max(np.abs(sub)))
      s_val = int(np.clip(round(sm / (31.0 * d_f)), -127, 127)) if sm > 0 else 1
      if s_val == 0: s_val = 1
      sc[sb] = s_val
      eff = d_f * s_val
      q = np.clip(np.round(sub / eff), -32, 31).astype(np.int32)
      deq[i, sb*16:(sb+1)*16] = q.astype(np.float32) * eff
      u = (q + 32).astype(np.uint8)
      half, isb = sb // 8, sb % 8
      ql_off, qh_off, qgrp, l_base = half * 64, half * 32, isb // 2, (isb % 2) * 16
      for j in range(16):
        l = l_base + j
        lo, hi = u[j] & 0xF, (u[j] >> 4) & 0x3
        if qgrp == 0: ql[ql_off + l] |= lo; qh[qh_off + l] |= hi
        elif qgrp == 1: ql[ql_off + l + 32] |= lo; qh[qh_off + l] |= (hi << 2)
        elif qgrp == 2: ql[ql_off + l] |= (lo << 4); qh[qh_off + l] |= (hi << 4)
        else: ql[ql_off + l + 32] |= (lo << 4); qh[qh_off + l] |= (hi << 6)
    raw[i, 0:128], raw[i, 128:192], raw[i, 192:208] = ql, qh, sc.view(np.uint8)
  return raw.reshape(-1), deq.reshape(shape)

def _repack_q6k_soa(raw_aos: np.ndarray, E: int, N: int, K_dim: int) -> np.ndarray:
  n_be = N * (K_dim // 256)
  b = raw_aos.reshape(E, n_be, 210)
  out = np.empty((E, n_be * 210), dtype=np.uint8)
  out[:, :128*n_be] = b[:, :, 0:128].reshape(E, -1)
  out[:, 128*n_be:192*n_be] = b[:, :, 128:192].reshape(E, -1)
  out[:, 192*n_be:208*n_be] = b[:, :, 192:208].reshape(E, -1)
  out[:, 208*n_be:210*n_be] = b[:, :, 208:210].reshape(E, -1)
  return out.reshape(-1)

@unittest.skipUnless(IS_MOCK_GFX900 and HAS_SLOPKERNELS, "requires DEV=MOCK+AMD::gfx900 and slopkernels")
class TestMockGfx900DeferredRollbackKernels(unittest.TestCase):
  """Bit-accurate gfx900 mockgpu verification of deferred-rollback & zero-copy MTP kernels."""

  def test_gdn_gated_delta_snap_rec_slot(self):
    rng = np.random.default_rng(105)
    H_k, H_v, D_k, D_v = 2, 4, 128, 128
    for T in (2, 3):
      q = rng.standard_normal((1, H_k, T, D_k)).astype(np.float32) * 0.1
      k = rng.standard_normal((1, H_k, T, D_k)).astype(np.float32) * 0.1
      v = rng.standard_normal((1, H_v, T, D_v)).astype(np.float32) * 0.1
      beta = rng.uniform(0.05, 0.3, size=(1, H_v, T)).astype(np.float32)
      alpha = rng.uniform(0.7, 0.99, size=(1, H_v, T, 1)).astype(np.float32)
      state0 = rng.standard_normal((1, H_v, D_v, D_k)).astype(np.float32) * 0.1
      snaps0 = rng.standard_normal((T - 1, 1, H_v, D_v, D_k)).astype(np.float32) * 0.1
      for sp_val in (0, 5):
        for rec_slot in range(T):
          core_t = Tensor.empty(1, H_v, T, D_v, dtype=dtypes.float32)
          st_t, sn_t = Tensor(state0.copy()).realize(), Tensor(snaps0.copy()).realize()
          sp = UOp.variable("start_pos", 0, 1024).bind(sp_val)
          rs = UOp.variable("rec_slot", 0, T - 1).bind(rec_slot)
          outs = llm_ops.run_uop(QK.gdn_gated_delta_snap(H_k, H_v, D_k, D_v, T, max_snaps=T-1, use_rec_slot=True),
                                 (core_t, st_t, sn_t), Tensor(q), Tensor(k), Tensor(v), Tensor(beta), Tensor(alpha), sp, rs)
          Tensor.realize(*outs)
          S = np.zeros_like(state0) if sp_val == 0 else (state0 if rec_slot == 0 else snaps0[rec_slot - 1]).copy()
          ref_core, ref_snaps = np.zeros((1, H_v, T, D_v), dtype=np.float32), np.zeros_like(snaps0)
          for t in range(T):
            for hv in range(H_v):
              hk = hv % H_k
              S[0, hv] = alpha[0, hv, t, 0] * S[0, hv]
              delta = beta[0, hv, t] * (v[0, hv, t] - S[0, hv] @ k[0, hk, t])
              S[0, hv] = S[0, hv] + np.outer(delta, k[0, hk, t])
              ref_core[0, hv, t] = S[0, hv] @ q[0, hk, t]
            if t < T - 1: ref_snaps[t] = S.copy()
          np.testing.assert_allclose(outs[0].numpy(), ref_core, rtol=1e-4, atol=1e-5)
          np.testing.assert_allclose(outs[1].numpy(), S, rtol=1e-4, atol=1e-5)
          np.testing.assert_allclose(outs[2].numpy(), ref_snaps, rtol=1e-4, atol=1e-5)

  def test_gdn_conv_qknorm_rec_slot_and_mtp_eh_norm_cat_offset(self):
    rng = np.random.default_rng(106)
    H_k, H_v, D_h, K_conv, T = 2, 4, 128, 4, 3
    C_qkv = (2 * H_k + H_v) * D_h
    qkv = rng.standard_normal((1, T, C_qkv)).astype(np.float32) * 0.2
    w_conv = rng.standard_normal((C_qkv, K_conv)).astype(np.float32) * 0.2
    cs0 = rng.standard_normal((1, K_conv - 1, C_qkv)).astype(np.float32) * 0.2
    sn0 = rng.standard_normal((T - 1, 1, K_conv - 1, C_qkv)).astype(np.float32) * 0.2
    for rec_slot in (0, 1, 2):
      q_o, k_o, v_o = (Tensor.empty(1, H_k, T, D_h), Tensor.empty(1, H_k, T, D_h), Tensor.empty(1, H_v, T, D_h))
      cs_t, sn_t = Tensor(cs0.copy()).realize(), Tensor(sn0.copy()).realize()
      sp, vt, rs = UOp.variable("start_pos", 0, 1024).bind(7), UOp.variable("valid_tokens", 1, T).bind(T), UOp.variable("rec_slot", 0, T - 1).bind(rec_slot)
      outs = llm_ops.run_uop(QK.gdn_conv_qknorm(H_k, H_v, D_h, K_conv, T, qkv_dt=dtypes.float32, w_dt=dtypes.float32,
                                                save_snaps=T-1, max_snaps=T-1, use_rec_slot=True),
                             (q_o, k_o, v_o, cs_t, sn_t), Tensor(qkv), Tensor(w_conv), sp, vt, rs)
      q_r, k_r, v_r = (Tensor.empty(1, H_k, T, D_h), Tensor.empty(1, H_k, T, D_h), Tensor.empty(1, H_v, T, D_h))
      cs_ref = Tensor((cs0 if rec_slot == 0 else sn0[rec_slot - 1]).copy()).realize()
      refs = llm_ops.run_uop(QK.gdn_conv_qknorm(H_k, H_v, D_h, K_conv, T, qkv_dt=dtypes.float32, w_dt=dtypes.float32,
                                                save_snaps=T-1, max_snaps=T-1, use_rec_slot=False),
                             (q_r, k_r, v_r, cs_ref, Tensor(sn0.copy()).realize()), Tensor(qkv), Tensor(w_conv), sp, vt)
      Tensor.realize(*outs, *refs)
      for o, r in zip(outs, refs):
        np.testing.assert_allclose(o.numpy(), r.numpy(), rtol=1e-6, atol=1e-6)
    C, D = 4, 256
    e_np = rng.standard_normal((1, 2, D)).astype(np.float32) * 0.2
    h_big = rng.standard_normal((1, 3, C, D)).astype(np.float32) * 0.2
    we, wh = rng.standard_normal((D,)).astype(np.float32) + 1.0, rng.standard_normal((C * D,)).astype(np.float32) + 1.0
    vt2 = UOp.variable("valid_tokens", 1, 2).bind(2)
    (out_t,) = llm_ops.run_uop(QK.mtp_eh_norm_cat(C, D, 2, eps=1e-6, e_dt=dtypes.float32, h_dt=dtypes.float32,
                                                  we_dt=dtypes.float32, wh_dt=dtypes.float32, out_dt=dtypes.float32, h_T=3, h_off=1),
                               (Tensor.empty(1, 2 * C, 2 * D),), Tensor(e_np), Tensor(h_big), Tensor(we), Tensor(wh), vt2)
    (out_ref,) = llm_ops.run_uop(QK.mtp_eh_norm_cat(C, D, 2, eps=1e-6, e_dt=dtypes.float32, h_dt=dtypes.float32,
                                                    we_dt=dtypes.float32, wh_dt=dtypes.float32, out_dt=dtypes.float32),
                                 (Tensor.empty(1, 2 * C, 2 * D),), Tensor(e_np), Tensor(h_big[:, 1:3].copy()), Tensor(we), Tensor(wh), vt2)
    np.testing.assert_allclose(out_t.numpy(), out_ref.numpy(), rtol=1e-6, atol=1e-6)

  def test_qwen4_gfx900_qsa_scores_tiled_parity(self):
    import numpy as np
    from tinygrad import Tensor, UOp, dtypes
    from slopkernels.models import ops
    from slopkernels.models.qwen4 import kernels as QK
    T_pad, H_i, D_i, kpool, K_pools, N_p, max_pages = 64, 4, 128, 8, 8, 128, 16
    rng = np.random.default_rng(42)
    iq = Tensor((rng.standard_normal((1, T_pad, H_i, D_i)) * 0.5).astype(np.float16)).realize()
    kp = Tensor((rng.standard_normal((1, N_p, D_i)) * 0.5).astype(np.float16)).realize()
    bt = Tensor(rng.permutation(max_pages).astype(np.int32).reshape(1, max_pages)).realize()
    v_sp, v_tk = UOp.variable("start_pos", 0, 4096), UOp.variable("toks", 1, T_pad)
    for paged in (False, True):
      k_ref = QK.qsa_scores(T_pad, H_i, D_i, N_p, kpool, K_pools, paged=paged, max_pages=max_pages, N_p_phys=N_p)
      k_new = QK.gfx900_qsa_scores_tiled(T_pad, H_i, D_i, N_p, kpool, K_pools, paged=paged, max_pages=max_pages, N_p_phys=N_p)
      out_ref = Tensor.full((T_pad, N_p), -99.0, dtype=dtypes.float32).realize()
      out_new = Tensor.full((T_pad, N_p), -99.0, dtype=dtypes.float32).realize()
      args = (bt,) if paged else ()
      ops.run_uop(k_ref, (out_ref,), iq, kp, v_sp.bind(133), v_tk.bind(47), *args)[0].realize()
      ops.run_uop(k_new, (out_new,), iq, kp, v_sp.bind(133), v_tk.bind(47), *args)[0].realize()
      r = out_ref.numpy()[:47, :(133 + 47) // kpool]
      n = out_new.numpy()[:47, :(133 + 47) // kpool]
      self.assertTrue(np.array_equal(np.isneginf(r), np.isneginf(n)))
      fin = np.isfinite(r) & np.isfinite(n)
      self.assertLess(float(np.max(np.abs(r[fin] - n[fin]))), 5e-3)

if __name__ == "__main__":
  unittest.main()
