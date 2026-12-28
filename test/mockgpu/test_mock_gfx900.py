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
  from slopkernels.src.amd_gguf import Q8_0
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

if __name__ == "__main__":
  unittest.main()
