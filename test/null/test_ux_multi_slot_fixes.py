from __future__ import annotations
import io, os, socket, struct, subprocess, sys, unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from tinygrad import Context, Device, Tensor, TinyJit, UOp, dtypes
from tinygrad.device import Buffer, BufferSpec, MultiBuffer
from tinygrad.engine.realize import link_linear, run_linear
from tinygrad.codegen.compile import compile_linear
from tinygrad.llm.kv_pool import PageManager
from tinygrad.llm.runner import (
  KVCacheSliceSpec, LLMRunner, RunnerAdapter,
  _read_kv_slices, _restore_states, _snapshot_states, _write_kv_slices,
)
from tinygrad.llm.scheduler import Request as SchedulerRequest, Scheduler, StepResult
from tinygrad.llm.serve import Handler
from tinygrad.runtime.ops_amd import AMDDevice, AMDQueueDesc, WAIT_REG_MEM_FUNCTION_EQ, gc_for, hdp_flush_for, sdma_for
from tinygrad.runtime.support.system import System
from tinygrad.uop.ops import Ops


class _FakeMMIO:
  """Minimal MMIOInterface stand-in backed by a bytearray, optionally recording writes."""
  def __init__(self, nbytes:int, log:list|None=None, tag:str=""):
    self._buf = bytearray(nbytes)
    self._mv = memoryview(self._buf)
    self._log = log
    self._tag = tag

  def view(self, offset:int=0, size:int|None=None, fmt:str='B'):
    end = len(self._buf) if size is None else offset + size
    return _FakeMMIOView(self._mv[offset:end].cast(fmt), self._log, self._tag, fmt)


class _FakeMMIOView:
  def __init__(self, mv:memoryview, log:list|None, tag:str, fmt:str):
    self.mv = mv
    self._log = log
    self._tag = tag
    self._fmt = fmt

  def __getitem__(self, k): return self.mv[k]

  def __setitem__(self, k, v):
    if self._log is not None:
      if self._tag == "ring" and isinstance(k, slice):
        is_zero = all(b == 0 for b in v) if len(v) > 0 else True
        self._log.append(("ring_zero" if is_zero else "ring_write", k.start, k.stop))
      else:
        self._log.append((self._tag, k, v))
    self.mv[k] = v


class _FakeBuf:
  def __init__(self, nbytes:int, gpu_addr:int, log:list|None=None, tag:str=""):
    self.nbytes = nbytes
    self._addr = gpu_addr
    self.host = _FakeMMIO(nbytes, log=log, tag=tag)

  def ensure_allocated(self): return self
  def get_buf(self, dev:str) -> int: return self._addr


class _MockAMDDevice:
  """Lightweight host-side stand-in binding real AMDDevice SDMA methods for offline verification."""
  can_batch_copy_host = AMDDevice.can_batch_copy_host
  _sdma_build_host_copy_dwords = AMDDevice._sdma_build_host_copy_dwords
  _sdma_submit_raw = AMDDevice._sdma_submit_raw
  batch_copy_host = AMDDevice.batch_copy_host

  def __init__(self, device:str="AMD", ring_bytes:int=4096, staging_bytes:int=65536,
               vram_base:int=0x10_0000_0000, staging_addr:int=0x20_0000_0000, tl_addr:int=0x30_0000_0000,
               log:list|None=None, vram_store:dict[int, bytearray]|None=None):
    self.device = device
    self.is_usb = False
    self._log = log
    self._vram_store = vram_store if vram_store is not None else {}
    self.timeline = _FakeBuf(16, tl_addr, log=log, tag="timeline")
    self._q = AMDQueueDesc(
      ring=_FakeBuf(ring_bytes, 0x40_0000_0000, log=log, tag="ring"),
      read_ptr=_FakeBuf(8, 0x41_0000_0000),
      write_ptr=_FakeBuf(8, 0x42_0000_0000, log=log, tag="write_ptr"),
      doorbell=_FakeBuf(8, 0x43_0000_0000, log=log, tag="doorbell"),
      put_value=_FakeBuf(8, 0x44_0000_0000, log=log, tag="put_value"),
    )
    self._staging = _FakeBuf(staging_bytes, staging_addr)
    self._staging_addr = staging_addr
    self._vram_base = vram_base
    self.submitted_cmds: list[bytes] = []
    self.sync_calls: int = 0

  def sdma_queue(self, idx:int): return self._q if idx == 0 else None
  def _get_host_copy_staging(self): return self._staging

  def _exec_sdma_cmd(self, cmd_bytes:bytes) -> None:
    """Parse SDMA_OP_COPY packets from cmd_bytes and execute byte copies between staging and vram_store."""
    dwords = struct.unpack(f"<{len(cmd_bytes)//4}I", cmd_bytes)
    sdma = sdma_for(self.device)
    copy_op = sdma.SDMA_OP_COPY | sdma.SDMA_PKT_COPY_LINEAR_HEADER_SUB_OP(sdma.SDMA_SUBOP_COPY_LINEAR)
    fence_op = sdma.SDMA_OP_FENCE
    i = 0
    st_mv = self._staging.host.view(fmt='B').mv
    while i < len(dwords):
      op = dwords[i]
      if op == copy_op:
        count = dwords[i + 1] + 1
        src = dwords[i + 3] | (dwords[i + 4] << 32)
        dst = dwords[i + 5] | (dwords[i + 6] << 32)
        if self._staging_addr <= src < self._staging_addr + self._staging.nbytes:
          # Staging -> VRAM
          s_off = src - self._staging_addr
          self._write_vram(dst, st_mv[s_off:s_off + count])
        else:
          # VRAM -> Staging
          d_off = dst - self._staging_addr
          st_mv[d_off:d_off + count] = self._read_vram(src, count)
        i += 7
      elif (op & 0xff) == sdma.SDMA_OP_POLL_REGMEM:
        i += 6
      elif (op & 0xff) == fence_op:
        tl_val = dwords[i + 3]
        self.timeline.host.view(fmt='Q')[0] = tl_val
        i += 4
      elif (op & 0xff) == sdma.SDMA_OP_TRAP:
        i += 2
      else:
        raise AssertionError(f"unexpected SDMA dword {op:#x} at {i}")

  def _write_vram(self, addr:int, data:memoryview) -> None:
    for base, buf in self._vram_store.items():
      if base <= addr and addr + len(data) <= base + len(buf):
        off = addr - base
        buf[off:off + len(data)] = data
        return
    raise AssertionError(f"VRAM write out of bounds: {addr:#x} len={len(data)}")

  def _read_vram(self, addr:int, n:int) -> memoryview:
    for base, buf in self._vram_store.items():
      if base <= addr and addr + n <= base + len(buf):
        off = addr - base
        return memoryview(buf)[off:off + n]
    raise AssertionError(f"VRAM read out of bounds: {addr:#x} len={n}")

  def synchronize(self, timeout=None):
    self.sync_calls += 1
    if self._log is not None: self._log.append(("sync", self.device))
    while self.submitted_cmds:
      self._exec_sdma_cmd(self.submitted_cmds.pop(0))


def _patch_gfx900_target():
  """Patch Device.target_for so AMDDevice SDMA packet builders resolve gfx900 metadata offline."""
  from tinygrad.helpers import Target
  t = Target(device="AMD", arch="gfx900", interface="KFD")
  return patch.object(Device, "target_for", return_value=t)


# ==================== FIX 1 TESTS ====================

class TestFix1BatchedSDMA(unittest.TestCase):
  def test_sdma_build_dwords_and_4mb_split(self):
    with _patch_gfx900_target():
      dev = _MockAMDDevice(device="AMD", tl_addr=0x1_2345_6780)
      sz1 = (6 << 20) + 128  # > 4 MiB on gfx900 -> splits into 4 MiB + (2 MiB + 128)
      sz2 = 512
      cmd = dev._sdma_build_host_copy_dwords([
        (0x10_0000_0000, 0x20_0000_0000, sz1),
        (0x10_0100_0000, 0x20_0100_0000, sz2),
      ], next_tl=7)
      dwords = struct.unpack(f"<{len(cmd)//4}I", cmd)
      # 6 (HDP flush) + 3*7 (3 linear copies) + 6 (fence + trap) = 33 dwords
      self.assertEqual(len(dwords), 6 + 3 * 7 + 6)

      sdma = sdma_for("AMD")
      req, done = hdp_flush_for("AMD")
      m = req.fields_mask("sdma0")
      # Check HDP flush packet
      self.assertEqual(dwords[0], sdma.SDMA_OP_POLL_REGMEM | sdma.SDMA_PKT_POLL_REGMEM_HEADER_HDP_FLUSH(1)
                       | sdma.SDMA_PKT_POLL_REGMEM_HEADER_FUNC(WAIT_REG_MEM_FUNCTION_EQ))
      self.assertEqual(dwords[1], done.addr[0] << 2)
      self.assertEqual(dwords[2], req.addr[0] << 2)
      self.assertEqual(dwords[3], m)
      self.assertEqual(dwords[4], m)

      # Check 3 copy packets
      copy_op = sdma.SDMA_OP_COPY | sdma.SDMA_PKT_COPY_LINEAR_HEADER_SUB_OP(sdma.SDMA_SUBOP_COPY_LINEAR)
      max_copy = 1 << 22
      # Copy 0: first 4 MiB
      c0 = dwords[6:13]
      self.assertEqual(c0[0], copy_op)
      self.assertEqual(c0[1], max_copy - 1)
      self.assertEqual(c0[3] | (c0[4] << 32), 0x10_0000_0000)
      self.assertEqual(c0[5] | (c0[6] << 32), 0x20_0000_0000)
      # Copy 1: remaining 2 MiB + 128
      c1 = dwords[13:20]
      self.assertEqual(c1[0], copy_op)
      self.assertEqual(c1[1], (sz1 - max_copy) - 1)
      self.assertEqual(c1[3] | (c1[4] << 32), 0x10_0000_0000 + max_copy)
      self.assertEqual(c1[5] | (c1[6] << 32), 0x20_0000_0000 + max_copy)
      # Copy 2: 512 bytes
      c2 = dwords[20:27]
      self.assertEqual(c2[0], copy_op)
      self.assertEqual(c2[1], sz2 - 1)
      self.assertEqual(c2[3] | (c2[4] << 32), 0x10_0100_0000)
      self.assertEqual(c2[5] | (c2[6] << 32), 0x20_0100_0000)

      # Check fence + trap (gfx9 -> mtype=0)
      f = dwords[27:33]
      self.assertEqual(f[0], sdma.SDMA_OP_FENCE)
      self.assertEqual(f[1] | (f[2] << 32), 0x1_2345_6780)
      self.assertEqual(f[3], 7)
      self.assertEqual(f[4], sdma.SDMA_OP_TRAP)
      self.assertEqual(f[5], 0)

  def test_sdma_submit_raw_ring_wrap_and_barrier_ordering(self):
    log: list = []
    dev = _MockAMDDevice(device="AMD", ring_bytes=256, log=log)
    with patch.object(System, "memory_barrier", side_effect=lambda: log.append(("barrier",))):
      # 1) 80 bytes at put=0 -> fits at [0:80]
      cmd1 = bytes([0x11]) * 80
      dev._sdma_submit_raw(dev._q, cmd1, next_tl=1)
      self.assertEqual(int(dev._q.put_value.host.view(fmt='Q')[0]), 80)
      self.assertEqual(int(dev._q.write_ptr.host.view(fmt='Q')[0]), 80)
      self.assertEqual(int(dev._q.doorbell.host.view(fmt='Q')[0]), 80)
      self.assertEqual(int(dev.timeline.host.view(fmt='Q')[1]), 1)
      self.assertEqual(bytes(dev._q.ring.host.view(fmt='B').mv[0:80]), cmd1)

      # 2) 120 bytes at put=80 -> fits at [80:200]
      cmd2 = bytes([0x22]) * 120
      dev._sdma_submit_raw(dev._q, cmd2, next_tl=2)
      self.assertEqual(int(dev._q.put_value.host.view(fmt='Q')[0]), 200)
      self.assertEqual(bytes(dev._q.ring.host.view(fmt='B').mv[80:200]), cmd2)

      # 3) 96 bytes at put=200 (only 56 bytes left in 256-byte ring -> must zero [200:256] and wrap to [0:96])
      log.clear()
      cmd3 = bytes([0x33]) * 96
      dev._sdma_submit_raw(dev._q, cmd3, next_tl=3)
      self.assertEqual(int(dev._q.put_value.host.view(fmt='Q')[0]), 352)  # 200 + 56 + 96
      self.assertEqual(int(dev._q.write_ptr.host.view(fmt='Q')[0]), 352)
      self.assertEqual(int(dev._q.doorbell.host.view(fmt='Q')[0]), 352)
      self.assertEqual(int(dev.timeline.host.view(fmt='Q')[1]), 3)
      self.assertEqual(bytes(dev._q.ring.host.view(fmt='B').mv[200:256]), bytes(56))
      self.assertEqual(bytes(dev._q.ring.host.view(fmt='B').mv[0:96]), cmd3)

      # Strict barrier ordering on Vega 10: ring_zero -> ring_write -> barrier -> wptr -> barrier -> put -> doorbell -> barrier -> timeline
      tags = [e[0] for e in log]
      self.assertEqual(tags, ["ring_zero", "ring_write", "barrier", "write_ptr", "barrier", "put_value", "doorbell", "barrier", "timeline"])

  def test_batch_copy_host_multi_parallel_and_chunking(self):
    log: list = []
    vram0 = bytearray(200_000)
    vram1 = bytearray(200_000)
    d0 = _MockAMDDevice("AMD", ring_bytes=8192, staging_bytes=32768, vram_base=0x10_0000,
                        staging_addr=0x50_0000, tl_addr=0x70_0000, log=log, vram_store={0x10_0000: vram0})
    d1 = _MockAMDDevice("AMD:1", ring_bytes=8192, staging_bytes=32768, vram_base=0x20_0000,
                        staging_addr=0x60_0000, tl_addr=0x80_0000, log=log, vram_store={0x20_0000: vram1})

    # Intercept _sdma_submit_raw so commands are recorded and executed when synchronize() runs
    def _wrap_submit(dev):
      orig = dev._sdma_submit_raw
      def _sub(q, cmd_bytes, next_tl):
        orig(q, cmd_bytes, next_tl)
        dev.submitted_cmds.append(cmd_bytes)
        log.append(("submit", dev.device))
      dev._sdma_submit_raw = _sub
    _wrap_submit(d0)
    _wrap_submit(d1)

    b0 = _FakeBuf(200_000, 0x10_0000)
    b1 = _FakeBuf(200_000, 0x20_0000)
    rng = np.random.default_rng(7)
    src0_a = memoryview(bytearray(rng.integers(0, 256, 80_000, dtype=np.uint8).tobytes()))  # > 32 KiB staging!
    src0_b = memoryview(bytearray(rng.integers(0, 256, 12_345, dtype=np.uint8).tobytes()))
    src1_a = memoryview(bytearray(rng.integers(0, 256, 75_000, dtype=np.uint8).tobytes()))

    with _patch_gfx900_target():
      AMDDevice.batch_copy_host_multi({
        d0: [(b0, 1024, src0_a, len(src0_a)), (b0, 100_000, src0_b, len(src0_b))],
        d1: [(b1, 4096, src1_a, len(src1_a))],
      }, to_device=True)
      self.assertEqual(bytes(vram0[1024:1024 + len(src0_a)]), bytes(src0_a))
      self.assertEqual(bytes(vram0[100_000:100_000 + len(src0_b)]), bytes(src0_b))
      self.assertEqual(bytes(vram1[4096:4096 + len(src1_a)]), bytes(src1_a))

      # Verify parallel submission before sync on batch 0 (both AMD and AMD:1 submit before first sync!)
      sub_sync = [e for e in log if e[0] in ("submit", "sync")]
      self.assertEqual(sub_sync[:4], [("submit", "AMD"), ("submit", "AMD:1"), ("sync", "AMD"), ("sync", "AMD:1")])

      # Now round-trip GPU -> CPU
      log.clear()
      dst0_a = memoryview(bytearray(len(src0_a)))
      dst0_b = memoryview(bytearray(len(src0_b)))
      dst1_a = memoryview(bytearray(len(src1_a)))
      AMDDevice.batch_copy_host_multi({
        d0: [(b0, 1024, dst0_a, len(dst0_a)), (b0, 100_000, dst0_b, len(dst0_b))],
        d1: [(b1, 4096, dst1_a, len(dst1_a))],
      }, to_device=False)
      self.assertEqual(bytes(dst0_a), bytes(src0_a))
      self.assertEqual(bytes(dst0_b), bytes(src0_b))
      self.assertEqual(bytes(dst1_a), bytes(src1_a))
      sub_sync_r = [e for e in log if e[0] in ("submit", "sync")]
      self.assertEqual(sub_sync_r[:4], [("submit", "AMD"), ("submit", "AMD:1"), ("sync", "AMD"), ("sync", "AMD:1")])

  def test_runner_kv_and_state_copy_batched_parity(self):
    # Verify _read_kv_slices, _write_kv_slices, _snapshot_states, _restore_states via batch_copy_host
    # match the CPU host_mv path bit-for-bit with ZERO Buffer.copy_from calls!
    with Context(DEV="CPU"):
      rng = np.random.default_rng(123)
      kv_paged = Tensor(rng.integers(-120, 120, (2, 1, 2, 16, 8), dtype=np.int8), device="CPU").realize()
      kv_unpaged = Tensor(rng.normal(size=(1, 12, 8)).astype(np.float16), device="CPU").realize()
      rec_st = Tensor(rng.normal(size=(1, 4, 8)).astype(np.float32), device="CPU").realize()
      specs = [KVCacheSliceSpec(kv_paged, seq_axis=3, elems_per_page=4), KVCacheSliceSpec(kv_unpaged, seq_axis=1)]

      # Reference read via CPU host_mv
      ref_kv_blobs, ref_kv_bytes = _read_kv_slices(specs, n_tokens=10, pages=[1, 3])
      ref_rec_snap = _snapshot_states([rec_st])

      # Now force the batched device path by hiding _host_mv and attaching batch_copy_host on CPU device
      cpu_dev = Device["CPU"]
      batch_calls: list[tuple[bool, int]] = []
      def _fake_batch_copy(ops, *, to_device:bool):
        batch_calls.append((to_device, len(ops)))
        for buf, off, hmv, n in ops:
          raw = buf.host.view(fmt='B').mv
          if to_device: raw[off:off + n] = hmv[:n]
          else: hmv[:n] = raw[off:off + n]

      with patch.object(Buffer, "_host_mv", return_value=None), \
           patch.object(Buffer, "copy_from", side_effect=AssertionError("copy_from must not be called")), \
           patch.object(cpu_dev, "batch_copy_host", side_effect=_fake_batch_copy, create=True):
        got_kv_blobs, got_kv_bytes = _read_kv_slices(specs, n_tokens=10, pages=[1, 3])
        got_rec_snap = _snapshot_states([rec_st])

      self.assertEqual(got_kv_bytes, ref_kv_bytes)
      for r_row, g_row in zip(ref_kv_blobs, got_kv_blobs):
        for r_mv, g_mv in zip(r_row, g_row): self.assertEqual(bytes(g_mv), bytes(r_mv))
      self.assertEqual(bytes(got_rec_snap[0][0]), bytes(ref_rec_snap[0][0]))
      self.assertEqual(len(batch_calls), 2)
      self.assertTrue(all(to_dev is False for to_dev, _ in batch_calls))

      # Zero out caches and restore via batch_copy_host into different pages [2, 0]
      kv_paged_dst = Tensor.zeros(2, 1, 2, 16, 8, dtype=dtypes.int8, device="CPU").realize()
      kv_unpaged_dst = Tensor.zeros(1, 12, 8, dtype=dtypes.half, device="CPU").realize()
      rec_dst = Tensor.zeros(1, 4, 8, dtype=dtypes.float32, device="CPU").realize()
      dst_specs = [KVCacheSliceSpec(kv_paged_dst, seq_axis=3, elems_per_page=4), KVCacheSliceSpec(kv_unpaged_dst, seq_axis=1)]

      batch_calls.clear()
      with patch.object(Buffer, "_host_mv", return_value=None), \
           patch.object(Buffer, "copy_from", side_effect=AssertionError("copy_from must not be called")), \
           patch.object(cpu_dev, "batch_copy_host", side_effect=_fake_batch_copy, create=True):
        _write_kv_slices(dst_specs, got_kv_blobs, entry_tokens=10, entry_pages=2, restore_tokens=10, dst_pages=[2, 0])
        _restore_states([rec_dst], got_rec_snap)

      self.assertEqual(len(batch_calls), 2)
      self.assertTrue(all(to_dev is True for to_dev, _ in batch_calls))
      np.testing.assert_array_equal(kv_paged_dst.numpy()[:, :, :, 8:12, :], kv_paged.numpy()[:, :, :, 4:8, :])
      np.testing.assert_array_equal(kv_paged_dst.numpy()[:, :, :, 0:4, :], kv_paged.numpy()[:, :, :, 12:16, :])
      np.testing.assert_array_equal(kv_unpaged_dst.numpy()[:, :10, :], kv_unpaged.numpy()[:, :10, :])
      np.testing.assert_array_equal(rec_dst.numpy(), rec_st.numpy())


# ==================== FIX 2 TESTS ====================

class TestFix2SharedScratchPool(unittest.TestCase):
  def test_scratch_pool_reuse_no_aliasing_and_cpu_parity(self):
    with Context(DEV="CPU"):
      rng = np.random.default_rng(99)
      w1 = Tensor(rng.normal(size=(32, 32)).astype(np.float32), device="CPU").realize()
      w2 = Tensor(rng.normal(size=(32, 32)).astype(np.float32), device="CPU").realize()
      w3 = Tensor(rng.normal(size=(32, 32)).astype(np.float32), device="CPU").realize()
      weight_buf_ids = {id(w1.uop.buffer), id(w2.uop.buffer), id(w3.uop.buffer)}

      def fn_body(x:Tensor) -> Tensor:
        a = (x @ w1).relu().contiguous()
        b = (x @ w2).silu().contiguous()
        c = ((a + b) @ w3).contiguous()
        return (c * a + b).sum(axis=-1).contiguous()

      pool: dict = {}
      jit_big = TinyJit(fn_body)
      jit_small = TinyJit(fn_body)
      jit_big._scratch_pool = pool
      jit_small._scratch_pool = pool

      # Warm up big (64x32) first -> populates scratch pool at max size
      for i in range(2):
        xb = Tensor(rng.normal(size=(64, 32)).astype(np.float32), device="CPU").realize()
        out_b = jit_big(xb)
        np.testing.assert_allclose(out_b.numpy(), fn_body(xb).numpy(), rtol=1e-5, atol=1e-5)

      pool_after_big = {k: list(v) for k, v in pool.items()}
      n_pooled_after_big = sum(len(v) for v in pool_after_big.values())
      self.assertGreater(n_pooled_after_big, 0, "expected anonymous scratch buffers in pool")

      # Warm up small (16x32) -> must reuse exact same base buffers with ZERO new base allocations!
      for i in range(2):
        xs = Tensor(rng.normal(size=(16, 32)).astype(np.float32), device="CPU").realize()
        out_s = jit_small(xs)
        np.testing.assert_allclose(out_s.numpy(), fn_body(xs).numpy(), rtol=1e-5, atol=1e-5)

      n_pooled_after_small = sum(len(v) for v in pool.values())
      self.assertEqual(n_pooled_after_small, n_pooled_after_big, "smaller JIT should allocate 0 extra base scratch buffers")

      # Weights and return outputs must NEVER be in the scratch pool
      all_pooled_ids = {id(b) for bs in pool.values() for b in bs}
      self.assertTrue(all_pooled_ids.isdisjoint(weight_buf_ids))
      self.assertNotIn(id(out_b.uop.buffer.base), all_pooled_ids)
      self.assertNotIn(id(out_s.uop.buffer.base), all_pooled_ids)

      # Verify within each linked linear no two distinct Ops.ALLOC buffers alias the same base Buffer
      for j in (jit_big, jit_small):
        assert j._linked is not None
        seen_bufs = [u.buffer for u in j._linked.toposort() if u.op is Ops.BUFFER and id(u.buffer.base) in all_pooled_ids]
        base_ids = [id(b.base) for b in seen_bufs]
        self.assertEqual(len(base_ids), len(set(base_ids)), "intra-linear scratch buffers must never alias")

      # Interleaved sequential execution (big -> small -> big -> small) must remain bit-exact!
      for _ in range(3):
        xb = Tensor(rng.normal(size=(64, 32)).astype(np.float32), device="CPU").realize()
        xs = Tensor(rng.normal(size=(16, 32)).astype(np.float32), device="CPU").realize()
        ref_b = fn_body(xb).numpy()
        ref_s = fn_body(xs).numpy()
        np.testing.assert_array_equal(jit_big(xb).numpy(), ref_b)
        np.testing.assert_array_equal(jit_small(xs).numpy(), ref_s)
        np.testing.assert_array_equal(jit_big(xb).numpy(), ref_b)

  def test_scratch_pool_multibuffer_sharded(self):
    # Verify MultiBuffer Ops.ALLOC (sharded 3-GPU arenas) are pooled per-device and reused cleanly!
    devs = ("NULL:0", "NULL:1", "NULL:2")
    a1 = UOp.alloc((256,), dtypes.int8, device=devs)
    a2 = UOp.alloc((128,), dtypes.int8, device=devs)
    # Build two minimal linears referencing a1 and a2
    l1 = UOp(Ops.LINEAR, src=(UOp(Ops.NOOP, src=(a1,)),))
    l2 = UOp(Ops.LINEAR, src=(UOp(Ops.NOOP, src=(a2,)),))
    pool: dict = {}
    lk1 = link_linear(l1, scratch_pool=pool)
    self.assertEqual(sum(len(v) for v in pool.values()), 3)
    lk2 = link_linear(l2, scratch_pool=pool)
    self.assertEqual(sum(len(v) for v in pool.values()), 3, "second sharded linear should reuse exact same 3 base buffers")
    b1 = next(u.buffer for u in lk1.toposort() if u.op is Ops.BUFFER)
    b2 = next(u.buffer for u in lk2.toposort() if u.op is Ops.BUFFER)
    self.assertIsInstance(b1, MultiBuffer)
    self.assertIsInstance(b2, MultiBuffer)
    for s1, s2 in zip(b1.bufs, b2.bufs):
      self.assertIs(s2.base, s1.base)
      self.assertEqual(s2.nbytes, 128)
      self.assertEqual(s1.nbytes, 256)

  def test_qwen4_4slot_b2b_cs1024_shared_prefill_scratch_pool(self):
    # Full 2-layer Qwen4 DEV=NULL:HIP:gfx900 with n_slots=4, B2B_MAX_CS=1024 warms up cleanly with shared _prefill_scratch_pool!
    code = r'''
from unittest.mock import patch
from tinygrad import Context, Device
from tinygrad.helpers import prod
from tinygrad.llm.gguf import ggml_data_to_tensor
from slopkernels.models import qwen4 as qwen4_mod
from test.null.test_llm_parallel import _make_full_gfx900_qwen4_entries

with Context(DEV="NULL:HIP:gfx900", SLOP=2, KV_Q8=1, TOPK_SAMPLE=1, B2B_MAX_CS=1024), \
     patch("tinygrad.llm.ops.amd_target", return_value=(9, 0, 0)):
  kv, entries, ple_entry = _make_full_gfx900_qwen4_entries(lambda _: "NULL", ctx=2048, V=4096)
  weights = {k: ggml_data_to_tensor(d.flatten(), prod(sh), typ).reshape(sh) for k, (d, sh, typ) in entries.items()}
  runner = qwen4_mod.build(kv, weights, max_context=2048, chunk_sizes=(64, 256, 512, 1024), ple_entry=ple_entry, n_slots=4)
  assert runner.n_slots == 4
  assert runner._buckets == [64, 256, 512, 1024]
  pool = runner._prefill_scratch_pool
  for sr in runner.slot_runners:
    assert sr._prefill_scratch_pool is pool
    assert sr.jits[1]._scratch_pool is None, "decode cs=1 must not share prefill scratch pool"
    for cs, j in sr.jits.items():
      if cs > 1:
        assert j._scratch_pool is pool, f"slot prefill cs={cs} must share _prefill_scratch_pool"
  for bj in runner.static_batch_jits.values():
    assert bj._scratch_pool is None, "static batch decode JIT must not share prefill scratch pool"
  runner.warmup()
  assert len(pool) > 0, "expected prefill warmup to populate shared scratch pool"
  for sr in runner.slot_runners:
    for cs, j in sr.jits.items():
      if cs > 1:
        assert j._scratch_pool is pool
  print("QWEN4_4SLOT_POOL_OK", sum(len(v) for v in pool.values()))
'''
    env = {**os.environ, "DEV": "NULL:HIP:gfx900"}
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=180)
    self.assertEqual(res.returncode, 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}")
    self.assertIn("QWEN4_4SLOT_POOL_OK", res.stdout)


# ==================== FIX 3 TESTS ====================

class TestFix3ColdBurstRamPromotion(unittest.TestCase):
  def test_cold_4_agent_burst_ram_promotion(self):
    from test.null.test_llm_parallel import _make_cpu_stateful_runner, _run_seq_reference
    with Context(DEV="CPU"):
      ref_runner = _make_cpu_stateful_runner(n_slots=1, max_context=64, seed=77)
      runner = _make_cpu_stateful_runner(n_slots=4, max_context=64, seed=77)
      runner.warmup(1)
      for sr in runner.slot_runners:
        sr._recurrent_states = [sr._cache_tensors[0]]
        sr._kv_cache_specs = [KVCacheSliceSpec(sr._cache_tensors[1], seq_axis=1)]
      adapter = RunnerAdapter(runner, ram_cache_bytes=64 * 1024 * 1024)
      # Record every prefill call (req, start, end)
      prefill_log: list[tuple[SchedulerRequest, int, int]] = []
      orig_prefill = adapter.prefill
      def _tracked_prefill(req, end, *, replay=False):
        prefill_log.append((req, req.n, end))
        return orig_prefill(req, end, replay=replay)
      adapter.prefill = _tracked_prefill  # type: ignore[method-assign]

      # Shared uncached 20-token system prompt + 4 distinct user tails (note: Sub2 is shorter than Sub1!)
      sys_prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
      prompts = [
        sys_prompt + [21, 22, 23, 24, 25, 26, 27, 28],  # len 28
        sys_prompt + [31, 32, 33, 34],                  # len 24 (shortest -> chosen as leader!)
        sys_prompt + [41, 42, 43, 44, 45, 46],          # len 26
        sys_prompt + [51, 52, 53, 54, 55, 56, 57, 58, 59, 60],  # len 30
      ]
      refs = [_run_seq_reference(ref_runner, p, max_tokens=3) for p in prompts]

      # prefill_chunk=12 -> leader must take 2 chunks (0->12, 12->20) to reach spl=20; siblings must wait & promote!
      sched = Scheduler(adapter, prefill_chunk=12, decode_burst=0, decode_prefill_chunk=0)
      reqs = [SchedulerRequest(p, max_tokens=3, system_prefix_len=len(sys_prompt)) for p in prompts]
      for r in reqs: sched.submit(r)
      for _ in range(200):
        if sched.idle: break
        sched.step()

      self.assertTrue(sched.idle)
      # All 3 siblings promoted 0 -> 20 from RAM!
      self.assertEqual(adapter.ram_cache_hits, 3)
      # Only the single leader (prompts[1]) ever prefilled tokens < 20!
      prefix_prefillers = {id(r) for r, start, end in prefill_log if start < len(sys_prompt)}
      self.assertEqual(len(prefix_prefillers), 1, f"expected exactly 1 leader to prefill system prefix, got {prefill_log}")
      # Every sibling started prefilling at n == 20 (ZERO redundant prefix prefill tokens!)
      for idx, r in enumerate(reqs):
        self.assertEqual(r.generated, refs[idx])
        if id(r) not in prefix_prefillers:
          r_calls = [(s, e) for rr, s, e in prefill_log if rr is r]
          self.assertEqual(r_calls[0][0], len(sys_prompt))


# ==================== FIX 4 TESTS ====================

class TestFix4AdaptiveDecodePrefillChunk(unittest.TestCase):
  class _StubAdapter:
    def __init__(self, slots:int=2, max_context:int=8192):
      self.max_context = max_context
      self.free = list(range(slots))
      self.prefill_chunks: list[tuple[SchedulerRequest, int, int]] = []
    def attach(self, req:SchedulerRequest) -> bool:
      if not self.free: return False
      req.state = self.free.pop(0)
      req.n = 0
      return True
    def prefill(self, req:SchedulerRequest, end:int, *, replay:bool=False) -> StepResult:
      self.prefill_chunks.append((req, req.n, end))
      toks = [42] if (end == req.prefill_target and not replay) else []
      return StepResult(tokens=toks, n=end)
    def decode(self, reqs:list[SchedulerRequest]) -> list[StepResult]:
      return [StepResult(tokens=[43], n=r.n + 1) for r in reqs]
    def release(self, req:SchedulerRequest, *, keep:bool) -> None:
      self.free.append(req.state)
      req.state = None

  def test_adaptive_chunk_idle_vs_decoding_and_override(self):
    adapter = self._StubAdapter(slots=2)
    sched = Scheduler(adapter, prefill_chunk=1024, decode_burst=0, decode_prefill_chunk=256)
    # 1) No active decode -> full 1024-tok prefill chunk!
    r1 = SchedulerRequest([1] * 1500, max_tokens=10)
    sched.submit(r1)
    sched.step()
    self.assertEqual(adapter.prefill_chunks[-1], (r1, 0, 1024))
    sched.step()
    self.assertEqual(adapter.prefill_chunks[-1], (r1, 1024, 1500))
    self.assertIn(r1, sched.decoding)

    # 2) r1 is actively decoding -> r2 steps down to 256-tok chunks!
    r2 = SchedulerRequest([2] * 700, max_tokens=2)
    sched.submit(r2)
    sched.step()
    self.assertEqual(adapter.prefill_chunks[-1], (r2, 0, 256))
    sched.step()
    self.assertEqual(adapter.prefill_chunks[-1], (r2, 256, 512))
    sched.step()
    self.assertEqual(adapter.prefill_chunks[-1], (r2, 512, 700))

    # 3) SCHED_DECODE_PREFILL_CHUNK=0 disables stepping down -> uses full 1024 even while decoding!
    adapter2 = self._StubAdapter(slots=2)
    with patch.dict(os.environ, {"SCHED_DECODE_PREFILL_CHUNK": "0"}):
      sched2 = Scheduler(adapter2, prefill_chunk=1024, decode_burst=0)
    self.assertEqual(sched2.decode_prefill_chunk, 0)
    r3 = SchedulerRequest([3] * 100, max_tokens=5)
    sched2.submit(r3)
    sched2.step()
    self.assertIn(r3, sched2.decoding)
    r4 = SchedulerRequest([4] * 1500, max_tokens=2)
    sched2.submit(r4)
    sched2.step()
    self.assertEqual(adapter2.prefill_chunks[-1], (r4, 0, 1024))


# ==================== FIX 5 TESTS ====================

class TestFix5ServeTcpNoDelay(unittest.TestCase):
  def test_serve_handler_tcp_nodelay(self):
    self.assertTrue(getattr(Handler, "disable_nagle_algorithm", False))
    calls: list[tuple[int, int, int]] = []
    fake_sock = SimpleNamespace(setsockopt=lambda lvl, opt, val: calls.append((lvl, opt, val)))
    h = Handler.__new__(Handler)
    h.request = fake_sock
    h.wfile = io.BytesIO()
    h.send_response = lambda code, message=None: None  # type: ignore[method-assign]
    h.send_header = lambda k, v: None                  # type: ignore[method-assign]
    h.end_headers = lambda: None                       # type: ignore[method-assign]
    h.stream_json(iter([{"ok": True}]))
    self.assertIn((socket.IPPROTO_TCP, socket.TCP_NODELAY, 1), calls)
    self.assertIn(b"data: [DONE]\n\n", h.wfile.getvalue())


if __name__ == "__main__":
  unittest.main()
