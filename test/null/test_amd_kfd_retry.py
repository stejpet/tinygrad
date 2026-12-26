import errno, unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from tinygrad.runtime.ops_amd import KFDIface

class TestKFDAllocRetry(unittest.TestCase):
  def _make_iface(self):
    iface = object.__new__(KFDIface)
    iface.gpu_id = 1
    iface._map_handle = MagicMock()
    return iface

  def test_retry_transient_eagain_and_eintr(self):
    iface = self._make_iface()
    mem = SimpleNamespace(va_addr=0x100000, size=0x1000, handle=42, mmap_offset=0x100000)
    calls = [BlockingIOError(errno.EAGAIN, "temporarily unavailable"), OSError(errno.EINTR, "interrupted"), mem]
    def fake_alloc(*a, **kw):
      res = calls.pop(0)
      if isinstance(res, BaseException): raise res
      return res

    with patch.object(KFDIface, "kfd", MagicMock()), \
         patch("tinygrad.runtime.ops_amd.kfd.AMDKFD_IOC_ALLOC_MEMORY_OF_GPU", side_effect=fake_alloc) as mock_alloc, \
         patch("tinygrad.runtime.ops_amd.MMIOInterface", return_value="mmio"), \
         patch("time.sleep") as mock_sleep:
      st = iface.alloc(0x1000, host=True, cpu_addr=0x100000)

    self.assertEqual(st.buf, 0x100000)
    self.assertEqual(st.meta, mem)
    self.assertEqual(mock_alloc.call_count, 3)
    self.assertEqual(mock_sleep.call_count, 2)
    iface._map_handle.assert_called_once_with(42)

  def test_exhausted_eagain_raises_memory_error(self):
    iface = self._make_iface()
    with patch.object(KFDIface, "kfd", MagicMock()), \
         patch("tinygrad.runtime.ops_amd.kfd.AMDKFD_IOC_ALLOC_MEMORY_OF_GPU",
               side_effect=BlockingIOError(errno.EAGAIN, "temporarily unavailable")) as mock_alloc, \
         patch("time.sleep") as mock_sleep:
      with self.assertRaises(MemoryError):
        iface.alloc(0x1000, host=True, cpu_addr=0x100000)

    self.assertGreater(mock_alloc.call_count, 1)
    self.assertEqual(mock_sleep.call_count, mock_alloc.call_count - 1)
    iface._map_handle.assert_not_called()

  def test_enomem_raises_memory_error_without_retry(self):
    iface = self._make_iface()
    with patch.object(KFDIface, "kfd", MagicMock()), \
         patch("tinygrad.runtime.ops_amd.kfd.AMDKFD_IOC_ALLOC_MEMORY_OF_GPU",
               side_effect=OSError(errno.ENOMEM, "out of memory")) as mock_alloc, \
         patch("time.sleep") as mock_sleep:
      with self.assertRaises(MemoryError):
        iface.alloc(0x1000, host=True, cpu_addr=0x100000)

    self.assertEqual(mock_alloc.call_count, 1)
    mock_sleep.assert_not_called()

  def test_other_oserror_reraises_without_retry(self):
    iface = self._make_iface()
    with patch.object(KFDIface, "kfd", MagicMock()), \
         patch("tinygrad.runtime.ops_amd.kfd.AMDKFD_IOC_ALLOC_MEMORY_OF_GPU",
               side_effect=OSError(errno.EFAULT, "bad address")) as mock_alloc, \
         patch("time.sleep") as mock_sleep:
      with self.assertRaises(OSError) as ctx:
        iface.alloc(0x1000, host=True, cpu_addr=0x100000)
      self.assertEqual(ctx.exception.errno, errno.EFAULT)

    self.assertEqual(mock_alloc.call_count, 1)
    mock_sleep.assert_not_called()

if __name__ == "__main__":
  unittest.main()
