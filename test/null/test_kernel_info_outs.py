import pickle, unittest
from unittest.mock import patch
from tinygrad import Device, Tensor, dtypes
from tinygrad.codegen import to_program
from tinygrad.codegen.compile import compile_linear, lower_and_compile
from tinygrad.codegen.opt.postrange import Scheduler
import tinygrad.codegen.hcq2 as hcq2
from tinygrad.dtype import AddrSpace
from tinygrad.helpers import Context, unwrap
from tinygrad.uop.ops import KernelInfo, Ops, ProgramInfo, UOp, graph_rewrite, pm_flatten_linear
from tinygrad.uop.uir import parse_uir, render_uir

def scheduled(*ts:Tensor) -> list[UOp]:
  batches, orig = list[UOp](), hcq2.sched_batches
  def track(l, profile):
    lin = orig(l, profile)
    batches.extend(c for c in lin.src if c.op is Ops.CALL and c.arg.hcq is not None)
    return lin
  with patch("tinygrad.codegen.compile.sched_batches", track): compile_linear(ts[0].linear_with_externs(*ts[1:])[0])
  return batches

def sched_calls(*calls:UOp) -> UOp:
  lin = UOp(Ops.LINEAR, src=calls)
  lin = lower_and_compile(graph_rewrite(lin, hcq2.pm_unwrap_multi + hcq2.pm_insert_copy_staging + pm_flatten_linear))
  batches = [c for c in hcq2.sched_batches(lin, profile=False).src if c.op is Ops.CALL and c.arg.hcq is not None]
  return unwrap(batches[0])

def queues(batch:UOp) -> dict[tuple[str, str], list[UOp]]:
  submits, s = list[UOp](), batch.body.src[0]
  while s.op is Ops.AFTER: submits, s = [s.src[0]] + submits, s.src[-1]
  return {(c.src[1].device, c.src[1].arg.name): list(c.body.src) for c in submits}

def compute_ops(batch:UOp) -> list[str]:
  return ["kernel" if c.op is Ops.CALL else "exec_barrier" for c in queues(batch)[("NULL", "COMPUTE:0")]
          if c.op is Ops.CALL or (c.op is Ops.BARRIER and c.arg is None)]

def native_copy_kernel(name:str, outs:tuple[int, ...]|None=None, opts_to_apply:tuple|None=()):
  def fxn(out:UOp, inp:UOp) -> UOp:
    return UOp.native("{0}[0] = {1}[0];", fmt=True).call(out, inp).sink(arg=KernelInfo(name=name, opts_to_apply=opts_to_apply, outs=outs))
  return fxn

def native_inplace_kernel(name:str, outs:tuple[int, ...]|None=None):
  def fxn(state:UOp, inp:UOp) -> UOp:
    return UOp.native("{0}[0] += {1}[0];", fmt=True).call(state, inp).sink(arg=KernelInfo(name=name, opts_to_apply=(), outs=outs))
  return fxn

def native_two_out_kernel(name:str, outs:tuple[int, ...]|None=None):
  def fxn(out0:UOp, out1:UOp, inp:UOp) -> UOp:
    return UOp.native("{0}[0] = {2}[0]; {1}[0] = {2}[0];", fmt=True).call(out0, out1, inp).sink(
      arg=KernelInfo(name=name, opts_to_apply=(), outs=outs))
  return fxn

class TestProgramInfoOuts(unittest.TestCase):
  def setUp(self): self.enterContext(Context(DEV="NULL"))

  def test_default_outs_none_opaque_fallback(self):
    p0, p1, p2 = [UOp.param(i, dtypes.float32, 4) for i in range(3)]
    info = ProgramInfo.from_sink(UOp.sink(p0, p1, p2, arg=KernelInfo()))
    self.assertEqual(info.globals, (0, 1, 2))
    self.assertEqual(info.outs, (0, 1, 2))
    self.assertEqual(info.ins, (0, 1, 2))

  def test_default_outs_none_native_call_marks_all_written(self):
    p0, p1, p2 = [UOp.param(i, dtypes.float32, 4) for i in range(3)]
    sink = UOp.native("{0}[0] = {1}[0] + {2}[0];", fmt=True).call(p0, p1, p2).sink(arg=KernelInfo())
    info = ProgramInfo.from_sink(sink)
    self.assertEqual(info.globals, (0, 1, 2))
    self.assertEqual(info.outs, (0, 1, 2))
    self.assertEqual(info.ins, ())

  def test_explicit_single_out(self):
    p0, p1, p2 = [UOp.param(i, dtypes.float32, 4) for i in range(3)]
    n = UOp.param(3, dtypes.int32, addrspace=AddrSpace.ALU, name="n")
    sink = UOp.native("{0}[0] = {1}[0] + {2}[0] + {3};", fmt=True).call(p0, p1, p2, n).sink(arg=KernelInfo(outs=(0,)))
    info = ProgramInfo.from_sink(sink)
    self.assertEqual(info.globals, (0, 1, 2))
    self.assertEqual(info.outs, (0,))
    self.assertEqual(info.ins, (1, 2))

  def test_explicit_multiple_outs_sorted_and_deduped(self):
    p0, p1, p2, p3 = [UOp.param(i, dtypes.float32, 4) for i in range(4)]
    sink = UOp.native("", fmt=True).call(p0, p1, p2, p3).sink(arg=KernelInfo(outs=(2, 0, 2)))
    info = ProgramInfo.from_sink(sink)
    self.assertEqual(info.globals, (0, 1, 2, 3))
    self.assertEqual(info.outs, (0, 2))
    self.assertEqual(info.ins, (1, 3))

  def test_explicit_empty_outs(self):
    p0, p1 = [UOp.param(i, dtypes.float32, 4) for i in range(2)]
    sink = UOp.native("", fmt=True).call(p0, p1).sink(arg=KernelInfo(outs=()))
    info = ProgramInfo.from_sink(sink)
    self.assertEqual(info.globals, (0, 1))
    self.assertEqual(info.outs, ())
    self.assertEqual(info.ins, (0, 1))

  def test_scalar_param_before_buffers(self):
    n = UOp.param(0, dtypes.int32, addrspace=AddrSpace.ALU, name="n")
    p1, p2 = UOp.param(1, dtypes.float32, 4), UOp.param(2, dtypes.float32, 4)
    sink = UOp.native("", fmt=True).call(n, p1, p2).sink(arg=KernelInfo(outs=(1,)))
    info = ProgramInfo.from_sink(sink)
    self.assertEqual(info.globals, (1, 2))
    self.assertEqual(info.outs, (1,))
    self.assertEqual(info.ins, (2,))

  def test_mixed_store_and_native_helper(self):
    p0, p1 = UOp.param(0, dtypes.float32, 4), UOp.param(1, dtypes.float32, 4)
    body = UOp.group(p0[0].store(UOp.const(1.0, dtypes.float32)), UOp.native("{0}[0];", fmt=True).call(p1))
    # without outs, the opaque CALL conservatively marks p1 as written
    self.assertEqual(ProgramInfo.from_sink(body.sink(arg=KernelInfo())).outs, (0, 1))
    # with explicit outs=(0,), p1 is read-only
    info = ProgramInfo.from_sink(body.sink(arg=KernelInfo(outs=(0,))))
    self.assertEqual(info.outs, (0,))
    self.assertEqual(info.ins, (1,))

  def test_postrange_and_to_program_preserve_outs(self):
    ren = Device["NULL"].renderer
    p0, p1, p2 = [UOp.param(i, dtypes.float32, 4) for i in range(3)]
    sink = UOp.native("{0}[0] = {1}[0] + {2}[0];", fmt=True).call(p0, p1, p2).sink(arg=KernelInfo(name="nat_add", opts_to_apply=(), outs=(0,)))
    opt_sink = Scheduler(sink, ren).get_optimized_ast(name_override="nat_add")
    self.assertEqual(opt_sink.arg.outs, (0,))
    prg = to_program(sink, ren)
    self.assertEqual(prg.src[0].arg.outs, (0,))
    self.assertEqual(prg.arg.outs, (0,))
    self.assertEqual(prg.arg.ins, (1, 2))

  def test_uir_and_pickle_roundtrip(self):
    p0, p1 = UOp.param(0, dtypes.float32, 4), UOp.param(1, dtypes.float32, 4)
    for outs in (None, (), (0,), (0, 1)):
      sink = UOp.native("", fmt=True).call(p0, p1).sink(arg=KernelInfo(name="k", outs=outs))
      self.assertIs(parse_uir(render_uir(sink, color=False)), sink)
      self.assertEqual(pickle.loads(pickle.dumps(sink)), sink)

class TestHCQ2KernelInfoOuts(unittest.TestCase):
  def setUp(self):
    self.enterContext(Context(DEV="NULL"))
    self.x = Tensor.ones(4, device="NULL").contiguous().realize()
    self.y = Tensor.ones(4, device="NULL").contiguous().realize()

  def test_shared_readonly_input_eliminates_false_barrier(self):
    # without outs=(0,), opaque native calls conservatively mark x as written -> false barrier between k1 and k2
    o1 = Tensor.custom_kernel(Tensor.empty(4), self.x, fxn=native_copy_kernel("k1", outs=None))[0]
    o2 = Tensor.custom_kernel(Tensor.empty(4), self.x, fxn=native_copy_kernel("k2", outs=None))[0]
    self.assertEqual(compute_ops(unwrap(scheduled(o1, o2)[0])), ["kernel", "exec_barrier", "kernel"])

    # with outs=(0,), x is read-only for both k1 and k2 -> no false barrier
    o1 = Tensor.custom_kernel(Tensor.empty(4), self.x, fxn=native_copy_kernel("k1", outs=(0,)))[0]
    o2 = Tensor.custom_kernel(Tensor.empty(4), self.x, fxn=native_copy_kernel("k2", outs=(0,)))[0]
    self.assertEqual(compute_ops(unwrap(scheduled(o1, o2)[0])), ["kernel", "kernel"])

  def test_raw_hazard_still_barriers(self):
    a = Tensor.custom_kernel(Tensor.empty(4), self.x, fxn=native_copy_kernel("prod", outs=(0,)))[0]
    b = Tensor.custom_kernel(Tensor.empty(4), a, fxn=native_copy_kernel("cons", outs=(0,)))[0]
    self.assertEqual(compute_ops(unwrap(scheduled(b)[0])), ["kernel", "exec_barrier", "kernel"])

  def test_war_hazard_still_barriers(self):
    # k1 reads x (outs=(0,)); k2 then writes x in-place (outs=(0,))
    o1, x_after_read = Tensor.custom_kernel(Tensor.empty(4), self.x, fxn=native_copy_kernel("reader", outs=(0,)))
    x_updated = Tensor.custom_kernel(x_after_read, self.y, fxn=native_inplace_kernel("writer", outs=(0,)))[0]
    self.assertEqual(compute_ops(unwrap(scheduled(o1, x_updated)[0])), ["kernel", "exec_barrier", "kernel"])

  def test_waw_and_inplace_chain_still_barriers(self):
    s1 = Tensor.custom_kernel(self.x, self.y, fxn=native_inplace_kernel("upd1", outs=(0,)))[0]
    s2 = Tensor.custom_kernel(s1, self.y, fxn=native_inplace_kernel("upd2", outs=(0,)))[0]
    out = Tensor.custom_kernel(Tensor.empty(4), s2, fxn=native_copy_kernel("read_s2", outs=(0,)))[0]
    self.assertEqual(compute_ops(unwrap(scheduled(out)[0])), ["kernel", "exec_barrier", "kernel", "exec_barrier", "kernel"])

  def test_parallel_readers_then_inplace_writer(self):
    # two concurrent readers of x (no barrier between them), followed by an in-place writer of x (barrier before writer)
    x, y = UOp.alloc((4,), dtypes.float32, device="NULL"), UOp.alloc((4,), dtypes.float32, device="NULL")
    o1, o2 = UOp.alloc((4,), dtypes.float32, device="NULL"), UOp.alloc((4,), dtypes.float32, device="NULL")
    p0, p1 = UOp.param(0, dtypes.float32, 4), UOp.param(1, dtypes.float32, 4)
    c1 = native_copy_kernel("r1", outs=(0,))(p0, p1).call(o1, x)
    c2 = native_copy_kernel("r2", outs=(0,))(p0, p1).call(o2, x)
    c3 = native_inplace_kernel("w", outs=(0,))(p0, p1).call(x, y)
    self.assertEqual(compute_ops(sched_calls(c1, c2, c3)), ["kernel", "kernel", "exec_barrier", "kernel"])

  def test_multi_out_hazard_still_barriers(self):
    o0, o1 = Tensor.custom_kernel(Tensor.empty(4), Tensor.empty(4), self.x, fxn=native_two_out_kernel("two_out", outs=(0, 1)))[:2]
    o2 = Tensor.custom_kernel(Tensor.empty(4), o1, fxn=native_copy_kernel("cons_o1", outs=(0,)))[0]
    self.assertEqual(compute_ops(unwrap(scheduled(o0, o2)[0])), ["kernel", "exec_barrier", "kernel"])

  def test_cross_queue_copy_shares_readonly_input_without_sync(self):
    # compute kernel reading x with outs=(0,) and a peer copy of x have no cross-queue dependency
    x = UOp.alloc((4,), dtypes.float32, device="NULL")
    y = UOp.alloc((4,), dtypes.float32, device="NULL")
    o1 = UOp.alloc((4,), dtypes.float32, device="NULL")
    dst = UOp.alloc((4,), dtypes.float32, device="NULL:1")
    p0, p1 = UOp.param(0, dtypes.float32, 4), UOp.param(1, dtypes.float32, 4)

    # without outs=(0,), compute kernel conservatively marks x as written -> COPY:0 waits on COMPUTE:0
    qs_default = queues(sched_calls(native_copy_kernel("k_read", outs=None)(p0, p1).call(o1, x), dst.store_call(x)))
    self.assertEqual(len([u for u in qs_default[("NULL", "COPY:0")] if u.op is Ops.BARRIER and u.arg == "system"]), 2)

    # with outs=(0,), both read x -> no cross-queue wait on COPY:0 (only initial timeline sync)
    qs_ro = queues(sched_calls(native_copy_kernel("k_read", outs=(0,))(p0, p1).call(o1, x), dst.store_call(x)))
    self.assertEqual(len([u for u in qs_ro[("NULL", "COMPUTE:0")] if u.op is Ops.BARRIER and u.arg == "system"]), 1)
    self.assertEqual(len([u for u in qs_ro[("NULL", "COPY:0")] if u.op is Ops.BARRIER and u.arg == "system"]), 1)

    # with an in-place writer of x (outs=(0,)), COPY:0 still waits via a cross-queue system barrier
    qs_rw = queues(sched_calls(native_inplace_kernel("k_write", outs=(0,))(p0, p1).call(x, y), dst.store_call(x)))
    self.assertEqual(len([u for u in qs_rw[("NULL", "COPY:0")] if u.op is Ops.BARRIER and u.arg == "system"]), 2)

if __name__ == "__main__":
  unittest.main()
