import unittest
from types import SimpleNamespace
from unittest.mock import patch
from tinygrad import Context, UOp, dtypes
from tinygrad.helpers import ContextVar
from tinygrad.runtime.ops_amd import (
  AMD_PREFILL_CU_MASK, AMD_PREFILL_CU_ONLY_GEMM, AMD_PREFILL_WAVES,
  MECCtx, amd_ip, mec_exec, mec_start, wreg,
)
from tinygrad.uop.ops import KernelInfo, Ops, ProgramInfo

def _fake_prg(name:str) -> UOp:
  sink = UOp(Ops.SINK, arg=KernelInfo(name=name))
  return UOp(Ops.PROGRAM, src=(sink,), arg=ProgramInfo(global_size=(1, 1, 1), local_size=(64, 1, 1)))

def _fake_call(prg:UOp) -> UOp:
  return UOp(Ops.CALL, src=(prg,))

def _fake_build_program(prg:UOp, devs:tuple[str, ...]):
  data = SimpleNamespace(
    entry_point_offset=0, private_segment_size=0, enable_private_segment_sgpr=False,
    enable_dispatch_ptr=False, kernargs_segment_size=0, wave32=False, rsrc1=0, rsrc2=0, rsrc3=0,
  )
  lib = UOp.extern((0x1000,), dtypes.uint8, devs[0], f"lib_{prg.src[0].arg.name}")
  return data, lib

def _extract_wreg_vals(pkts:list, reg) -> list[int]:
  hdr, off = wreg(reg, 0)[:2]
  vals = []
  for i in range(len(pkts) - 2):
    if pkts[i] == hdr and pkts[i + 1] == off:
      vals.append(pkts[i + 2])
  return vals

class TestAMDPrefillCUMask(unittest.TestCase):
  def setUp(self):
    self.gc = amd_ip("gc", "9.0.1", "gfx900")
    self.ctx = MECCtx(("AMD",), self.gc, 1, iter(range(100)))

  def _run_exec(self, name:str) -> list:
    prg = _fake_prg(name)
    call = _fake_call(prg)
    with patch("tinygrad.runtime.ops_amd.amd_build_program", side_effect=_fake_build_program),          patch("tinygrad.runtime.ops_amd.amd_kernargs", return_value=UOp.const(0x1000, dtypes.uint64)),          patch("tinygrad.runtime.ops_amd.pmc_on", return_value=False),          patch("tinygrad.runtime.ops_amd.sqtt_on", return_value=False):
      return mec_exec(self.ctx, call, prg)

  def _run_start(self) -> list:
    with patch("tinygrad.runtime.ops_amd.pmc_on", return_value=False):
      return mec_start(self.ctx)

  def test_zero_overhead_when_disabled(self):
    with Context(AMD_PREFILL_CU_MASK=0, AMD_PREFILL_CU_ONLY_GEMM=0, AMD_PREFILL_WAVES=0):
      start_pkts = self._run_start()
      gemm_pkts = self._run_exec("gfx900_gemm_f16_v4")
      dec_pkts = self._run_exec("gfx900_q8_lds_gemv")
      for se in range(4):
        reg = getattr(self.gc, f"regCOMPUTE_STATIC_THREAD_MGMT_SE{se}")
        self.assertEqual(_extract_wreg_vals(start_pkts, reg), [])
        self.assertEqual(_extract_wreg_vals(gemm_pkts, reg), [])
        self.assertEqual(_extract_wreg_vals(dec_pkts, reg), [])
      self.assertEqual(len(gemm_pkts), len(dec_pkts))

  def test_cu_mask_only_gemm(self):
    with Context(AMD_PREFILL_CU_MASK=0x5555, AMD_PREFILL_CU_ONLY_GEMM=1, AMD_PREFILL_WAVES=0):
      start_pkts = self._run_start()
      gemm_pkts = self._run_exec("gfx900_gemm_f16_v4")
      moe_pkts = self._run_exec("gfx900_moe_q6_soa_gu_bm16")
      dec_pkts = self._run_exec("gfx900_q8_lds_gemv")
      for se in range(4):
        reg = getattr(self.gc, f"regCOMPUTE_STATIC_THREAD_MGMT_SE{se}")
        self.assertEqual(_extract_wreg_vals(start_pkts, reg), [0xffffffff])
        self.assertEqual(_extract_wreg_vals(gemm_pkts, reg), [0x5555])
        self.assertEqual(_extract_wreg_vals(moe_pkts, reg), [0xffffffff])
        self.assertEqual(_extract_wreg_vals(dec_pkts, reg), [0xffffffff])

  def test_cu_mask_all_heavy_prefill(self):
    with Context(AMD_PREFILL_CU_MASK=0x0fff, AMD_PREFILL_CU_ONLY_GEMM=0, AMD_PREFILL_WAVES=0):
      for heavy in ("gfx900_gemm_f16_v4", "gfx900_moe_gemm_m16", "gfx900_moe_q6_soa_gu_bm16",
                    "gfx900_moe_q6_soa_down_bm16_ep", "gfx900_gdn_chunked",
                    "gfx900_qsa_flash_prefill", "gfx900_qsa_flash_sparse_prefill"):
        pkts = self._run_exec(heavy)
        for se in range(4):
          reg = getattr(self.gc, f"regCOMPUTE_STATIC_THREAD_MGMT_SE{se}")
          self.assertEqual(_extract_wreg_vals(pkts, reg), [0x0fff], f"failed on {heavy} SE{se}")
      for light in ("gfx900_q8_lds_gemv", "gfx900_moe_dual_swiglu_soa", "gfx900_moe_down_fused_soa", "amd_moe_route"):
        pkts = self._run_exec(light)
        for se in range(4):
          reg = getattr(self.gc, f"regCOMPUTE_STATIC_THREAD_MGMT_SE{se}")
          self.assertEqual(_extract_wreg_vals(pkts, reg), [0xffffffff], f"failed on {light} SE{se}")

  def test_prefill_waves(self):
    with Context(AMD_PREFILL_CU_MASK=0, AMD_PREFILL_CU_ONLY_GEMM=0, AMD_PREFILL_WAVES=4):
      gemm_pkts = self._run_exec("gfx900_gemm_f16_v4")
      dec_pkts = self._run_exec("gfx900_q8_lds_gemv")
      reg = self.gc.regCOMPUTE_RESOURCE_LIMITS
      self.assertEqual(_extract_wreg_vals(gemm_pkts, reg), [reg.encode(waves_per_sh=4)])
      self.assertEqual(_extract_wreg_vals(dec_pkts, reg), [reg.encode(waves_per_sh=0)])

  def test_contextvars_registered(self):
    for name in ("AMD_PREFILL_CU_MASK", "AMD_PREFILL_CU_ONLY_GEMM", "AMD_PREFILL_WAVES"):
      self.assertIn(name, ContextVar._cache)
    self.assertIs(ContextVar._cache["AMD_PREFILL_CU_MASK"], AMD_PREFILL_CU_MASK)
    self.assertIs(ContextVar._cache["AMD_PREFILL_CU_ONLY_GEMM"], AMD_PREFILL_CU_ONLY_GEMM)
    self.assertIs(ContextVar._cache["AMD_PREFILL_WAVES"], AMD_PREFILL_WAVES)

  def test_compile_linear_cache_key_hashes_prefill_ctxvars(self):
    from tinygrad.codegen import compile as tcompile
    from tinygrad.codegen import schedule_cache
    lin = UOp(Ops.LINEAR, src=())
    calls = []
    def fake_lower(x, prof):
      calls.append((AMD_PREFILL_CU_MASK.value, AMD_PREFILL_CU_ONLY_GEMM.value, AMD_PREFILL_WAVES.value))
      return UOp(Ops.LINEAR, src=(UOp.const(len(calls), dtypes.int32),))
    saved = dict(schedule_cache)
    try:
      schedule_cache.clear()
      with patch.object(tcompile, "lower_linear", side_effect=fake_lower), Context(SCACHE=1):
        with Context(AMD_PREFILL_CU_MASK=0, AMD_PREFILL_CU_ONLY_GEMM=0, AMD_PREFILL_WAVES=0):
          r0 = tcompile.compile_linear(lin, cache=True)
          r0b = tcompile.compile_linear(lin, cache=True)
          self.assertIs(r0, r0b)
        with Context(AMD_PREFILL_CU_MASK=0x5555, AMD_PREFILL_CU_ONLY_GEMM=1, AMD_PREFILL_WAVES=0):
          r1 = tcompile.compile_linear(lin, cache=True)
          self.assertIsNot(r1, r0)
        with Context(AMD_PREFILL_CU_MASK=0x5555, AMD_PREFILL_CU_ONLY_GEMM=0, AMD_PREFILL_WAVES=0):
          r2 = tcompile.compile_linear(lin, cache=True)
          self.assertIsNot(r2, r1)
        with Context(AMD_PREFILL_CU_MASK=0, AMD_PREFILL_CU_ONLY_GEMM=0, AMD_PREFILL_WAVES=4):
          r3 = tcompile.compile_linear(lin, cache=True)
          self.assertIsNot(r3, r0)
      self.assertEqual(len(calls), 4)
    finally:
      schedule_cache.clear()
      schedule_cache.update(saved)

if __name__ == "__main__":
  unittest.main()
