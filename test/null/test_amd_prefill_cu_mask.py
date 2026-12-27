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
    if isinstance(p, int) and (p & 0xffff0000) == 0xc0017600 and i + 2 < len(pkts):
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


if __name__ == "__main__":
  unittest.main()
