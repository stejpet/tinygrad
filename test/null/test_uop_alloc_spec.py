import unittest
from tinygrad import Tensor, dtypes
from tinygrad.device import BufferSpec
from tinygrad.engine.realize import LinkCtx, bufferize_buf, link_linear
from tinygrad.uop.ops import Ops, UOp

class TestUOpAllocSpec(unittest.TestCase):
  def test_new_buffer_preserves_options(self):
    spec = BufferSpec(host=True, uncached=True, cpu_access=True, nolru=True)
    buf = UOp.new_buffer("NULL", 8, dtypes.float32, options=spec)
    self.assertEqual(buf.buffer.options, spec)

  def test_new_buffer_multi_preserves_options(self):
    spec = BufferSpec(host=True, nolru=True)
    buf = UOp.new_buffer(("NULL", "NULL:1"), 8, dtypes.float32, options=spec)
    self.assertEqual([b.options for b in buf.buffer.bufs], [spec, spec])

  def test_bufferize_buf_unnamed_alloc_preserves_spec(self):
    spec = BufferSpec(host=True, uncached=True, cpu_access=True)
    alloc = UOp.alloc((16,), dtypes.float32, device="NULL", spec=spec)
    linked = bufferize_buf(LinkCtx([]), alloc.base)
    self.assertEqual(linked.buffer.options, spec)

  def test_link_linear_unnamed_alloc_preserves_spec(self):
    spec = BufferSpec(host=True, uncached=True, cpu_access=True)
    alloc = UOp.alloc((16,), dtypes.float32, device="NULL", spec=spec)
    linked = link_linear(UOp(Ops.LINEAR, src=(alloc,)))
    bufs = [u for u in linked.toposort() if u.op is Ops.BUFFER]
    self.assertEqual(len(bufs), 1)
    self.assertEqual(bufs[0].buffer.options, spec)

  def test_tensor_realize_alloc_preserves_spec(self):
    spec = BufferSpec(host=True, uncached=True, cpu_access=True, nolru=True)
    t = Tensor(UOp.alloc((4,), dtypes.float32, device="NULL", spec=spec, bind_on_realize=True))
    t.realize()
    self.assertEqual(t.uop.buffer.options, spec)

if __name__ == "__main__":
  unittest.main()
