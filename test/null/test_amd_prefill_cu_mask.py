import unittest
from tinygrad import Tensor, TinyJit, UOp, dtypes
from tinygrad.helpers import Context
from tinygrad.uop.ops import KernelInfo, Ops, ProgramInfo, UPat
from tinygrad.runtime.ops_amd import AMD_CU_MASK, AMD_PREFILL_CU_MASK, AMD_PREFILL_WAVES, MECCtx, gc_for, mec_start
from tinygrad.llm.runner import LLMRunner


def _se_mask_writes(pkts:list, gc) -> list[tuple[int, int]]:
  se_addrs = {getattr(gc, f"regCOMPUTE_STATIC_THREAD_MGMT_SE{se}").addr[0]: se for se in range(4)}
  out = []
  i = 0
  while i < len(pkts):
    p = pkts[i]
    if isinstance(p, int) and p == 0xc0017600 and i + 2 < len(pkts):
      reg = pkts[i + 1]
      if isinstance(reg, int) and (reg + 0x2c00) in se_addrs:
        out.append((se_addrs[reg + 0x2c00], pkts[i + 2]))
      i += 3
    else:
      i += 1
  return out


class TestUniversalAmdCuMask(unittest.TestCase):
  def test_default_emits_zero_mask_packets(self):
    gc = gc_for("AMD")
    ctx = MECCtx(("AMD",), gc, 1, iter(range(100)))
    with Context(AMD_CU_MASK=0, AMD_PREFILL_CU_MASK=0, AMD_PREFILL_WAVES=0):
      pkts = mec_start(ctx)
    self.assertEqual(_se_mask_writes(pkts, gc), [])

  def test_graph_level_prefill_mask_applies_universally_in_mec_start(self):
    gc = gc_for("AMD")
    ctx = MECCtx(("AMD",), gc, 1, iter(range(100)))
    # Prefill graph: AMD_CU_MASK=0x5555 -> sets SE0..3 = 0x5555 once in mec_start (covers ALL kernels & LoRAs!)
    with Context(AMD_CU_MASK=0x5555, AMD_PREFILL_CU_MASK=0x5555, AMD_PREFILL_WAVES=0):
      pf_writes = _se_mask_writes(mec_start(ctx), gc)
    self.assertEqual(pf_writes, [(0, 0x5555), (1, 0x5555), (2, 0x5555), (3, 0x5555)])
    # Decode graph: AMD_CU_MASK=0 while AMD_PREFILL_CU_MASK=0x5555 -> restores SE0..3 = 0xffffffff once in mec_start!
    with Context(AMD_CU_MASK=0, AMD_PREFILL_CU_MASK=0x5555, AMD_PREFILL_WAVES=0):
      dec_writes = _se_mask_writes(mec_start(ctx), gc)
    self.assertEqual(dec_writes, [(0, 0xffffffff), (1, 0xffffffff), (2, 0xffffffff), (3, 0xffffffff)])

  def test_runner_activates_cu_mask_only_on_prefill_buckets(self):
    seen: dict[int, int] = {}
    def _mk(cs:int):
      def fn(toks, temp, *sp):
        seen[cs] = AMD_CU_MASK.value
        return Tensor([0], dtype=dtypes.int32)
      return fn
    # Lightweight runner wrapper checking _prefill_cu_ctx behavior for cs=1 vs cs=64/512
    runner = LLMRunner({1: TinyJit(_mk(1)), 64: TinyJit(_mk(64)), 512: TinyJit(_mk(512))}, {}, 1024)
    with Context(AMD_PREFILL_CU_MASK=0x5555):
      with runner._prefill_cu_ctx(1): seen[1] = AMD_CU_MASK.value
      with runner._prefill_cu_ctx(64): seen[64] = AMD_CU_MASK.value
      with runner._prefill_cu_ctx(512): seen[512] = AMD_CU_MASK.value
    self.assertEqual(seen, {1: 0, 64: 0x5555, 512: 0x5555})



  def test_pipe_stage_overlap_activates_prefill_cu_mask(self):
    seen_warm: list[int] = []
    seen_pf: list[int] = []
    def s0(toks, sp):
      seen_warm.append(AMD_CU_MASK.value)
      return (toks + 1).contiguous()
    def s1(x, temp, sp, tok_b):
      seen_pf.append(AMD_CU_MASK.value)
      return (x[:, :1] + 0).contiguous()
    # Provide dummy non-empty cache dict so _pipe_overlap_cs activates for pcs=256
    runner = LLMRunner({1: TinyJit(lambda t, temp, *sp: t[:, :1]), 256: TinyJit(lambda t, temp, *sp: t[:, :1])},
                       {"k": Tensor.zeros(1, device="NULL")}, 1024, pipe_stage_fxns=[s0, s1])
    with Context(AMD_PREFILL_CU_MASK=0x7f7f, PIPE_OVERLAP=1):
      runner._warm_pipe_stage_slot0(256)
    self.assertTrue(len(seen_warm) >= 2 and all(v == 0x7f7f for v in seen_warm), f"warm saw {seen_warm}")
    self.assertTrue(len(seen_pf) >= 2 and all(v == 0x7f7f for v in seen_pf), f"pf saw {seen_pf}")

if __name__ == "__main__":
  unittest.main()
