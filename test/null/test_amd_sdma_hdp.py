import unittest
from types import SimpleNamespace
from unittest.mock import patch, MagicMock
from tinygrad.dtype import dtypes
from tinygrad.helpers import Target
from tinygrad.runtime.ops_amd import SDMARenderer, KFDIface, sdma_memory_barrier
from tinygrad.runtime.support.amd import AMDReg
from tinygrad.uop.ops import Ops, UOp

def _make_hdp_regs(fields):
  bases = {0: (0, 0, 0x1000)}
  req = AMDReg("regBIF_BX_PF0_GPU_HDP_FLUSH_REQ", 0x106, 2, fields, bases)
  done = AMDReg("regBIF_BX_PF0_GPU_HDP_FLUSH_DONE", 0x107, 2, fields, bases)
  return [req, done]

def _make_sdma():
  return SimpleNamespace(
    SDMA_OP_POLL_REGMEM=0x8,
    SDMA_PKT_POLL_REGMEM_HEADER_HDP_FLUSH=lambda x: x << 26,
    SDMA_PKT_POLL_REGMEM_HEADER_FUNC=lambda x: x << 28,
    SDMA_PKT_POLL_REGMEM_DW5_INTERVAL=lambda x: x,
    SDMA_PKT_POLL_REGMEM_DW5_RETRY_COUNT=lambda x: x << 16,
  )

class TestAMDSDMAHDPFlush(unittest.TestCase):
  def test_sdma_memory_barrier_selects_queue_bit(self):
    regs, sdma = _make_hdp_regs({"cp0": (0, 0), "sdma0": (10, 10), "sdma1": (11, 11)}), _make_sdma()
    with patch("tinygrad.runtime.ops_amd.hdp_flush_for", return_value=regs), \
         patch("tinygrad.runtime.ops_amd.sdma_for", return_value=sdma):
      p0 = sdma_memory_barrier(("AMD",), 0)
      p1 = sdma_memory_barrier(("AMD",), 1)
      p2 = sdma_memory_barrier(("AMD",), 2)
      p3 = sdma_memory_barrier(("AMD",), 3)
      self.assertEqual(p0[3], 1 << 10)
      self.assertEqual(p0[4], 1 << 10)
      self.assertEqual(p1[3], 1 << 11)
      self.assertEqual(p1[4], 1 << 11)
      self.assertEqual(p2[3], 1 << 10)
      self.assertEqual(p3[3], 1 << 11)

  def test_sdma_memory_barrier_falls_back_to_sdma0(self):
    regs, sdma = _make_hdp_regs({"cp0": (0, 0), "sdma0": (10, 10)}), _make_sdma()
    with patch("tinygrad.runtime.ops_amd.hdp_flush_for", return_value=regs), \
         patch("tinygrad.runtime.ops_amd.sdma_for", return_value=sdma):
      p1 = sdma_memory_barrier(("AMD",), 1)
      self.assertEqual(p1[3], 1 << 10)
      self.assertEqual(p1[4], 1 << 10)

  def test_sdma_renderer_ctx_and_barrier(self):
    regs, sdma = _make_hdp_regs({"cp0": (0, 0), "sdma0": (10, 10), "sdma1": (11, 11)}), _make_sdma()
    renderer = SDMARenderer(Target("AMD"))
    q0 = UOp.param(0, dtypes.uint8, 1, device="AMD", name="COPY:0")
    q1 = UOp.param(0, dtypes.uint8, 1, device="AMD", name="COPY:1")
    q_plain = UOp.param(0, dtypes.uint8, 1, device="AMD", name="COPY")
    self.assertEqual(renderer.ctx(q0), (("AMD",), 0))
    self.assertEqual(renderer.ctx(q1), (("AMD",), 1))
    self.assertEqual(renderer.ctx(q_plain), (("AMD",), 0))
    barrier = UOp(Ops.BARRIER, arg="system")
    with patch("tinygrad.runtime.ops_amd.hdp_flush_for", return_value=regs), \
         patch("tinygrad.runtime.ops_amd.sdma_for", return_value=sdma):
      self.assertEqual(renderer.select(q0, (barrier,))[3], 1 << 10)
      self.assertEqual(renderer.select(q1, (barrier,))[3], 1 << 11)

  def test_kfd_doorbell_maps_per_window(self):
    iface = object.__new__(KFDIface)
    iface.dev = SimpleNamespace(xccs=1, device="AMD")
    iface.gpu_id = 1
    iface.queue_event_arr = MagicMock()

    ring = SimpleNamespace(_buf=0x100000, nbytes=0x1000)
    gart = SimpleNamespace(_buf=0x200000, view=lambda size, off: SimpleNamespace(ensure_allocated=lambda: MagicMock()))

    offsets = iter([0x40000 + 0x10, 0x40000 + 0x20, 0x42000 + 0x18])
    mmaps = {0x40000: 0x70000000, 0x42000: 0x70010000}
    mock_kfd = MagicMock()
    mock_kfd.mmap.side_effect = lambda addr, length, prot, flags, offset: mmaps[offset]

    with patch.object(KFDIface, "kfd", mock_kfd), \
         patch("tinygrad.runtime.ops_amd.kfd.AMDKFD_IOC_CREATE_QUEUE",
               side_effect=lambda *a, **kw: SimpleNamespace(doorbell_offset=next(offsets))):
      q0 = iface.create_queue(0, ring, gart, 0, 8)
      q1 = iface.create_queue(0, ring, gart, 0, 8)
      q2 = iface.create_queue(0, ring, gart, 0, 8)

    self.assertEqual(mock_kfd.mmap.call_count, 2)
    self.assertEqual(q0.doorbell.options.external_ptr, 0x70000010)
    self.assertEqual(q1.doorbell.options.external_ptr, 0x70000020)
    self.assertEqual(q2.doorbell.options.external_ptr, 0x70010018)

if __name__ == "__main__":
  unittest.main()
