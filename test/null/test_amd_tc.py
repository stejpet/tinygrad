import unittest
from tinygrad.renderer import tc

class TestAMDGetTC(unittest.TestCase):
  def test_no_wmma_arches_return_empty(self):
    for arch in ("gfx900", "gfx906", "gfx1010", "gfx1030"):
      self.assertEqual(tc.get_amd(arch), [], f"unexpected tensor cores for {arch}")

  def test_rdna3_arches(self):
    for arch in ("gfx1100", "gfx1101", "gfx1102", "gfx1151"):
      self.assertEqual(tc.get_amd(arch), tc.amd_rdna3)

  def test_rdna4_and_cdna_arches(self):
    self.assertEqual(tc.get_amd("gfx1200"), tc.amd_rdna4)
    self.assertEqual(tc.get_amd("gfx1201"), tc.amd_rdna4)
    self.assertEqual(tc.get_amd("gfx942"), tc.amd_cdna3)
    self.assertEqual(tc.get_amd("gfx950"), tc.amd_cdna4)

if __name__ == "__main__":
  unittest.main()
