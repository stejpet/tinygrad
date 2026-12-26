from typing import Any
from types import SimpleNamespace
import ctypes, hashlib, os, pathlib, subprocess, tempfile
from tinygrad.helpers import DEV, DEBUG, PROFILE, getenv, cache_dir
from tinygrad.dtype import dtypes
from tinygrad.device import Compiled, Device, host_of
from tinygrad.uop.ops import UOp, UPat, PatternMatcher, KernelInfo, Ops
from tinygrad.renderer.cstyle import HIPRenderer
from tinygrad.runtime.autogen import hip
from tinygrad.runtime.support.c import init_c_var, DLL
from tinygrad.runtime.ops_cuda import cuda_submit, CUDADevice, check, pm_cuda
from tinygrad.codegen.hcq2 import layout_args, patch, make_program, get_call_kernel_args, _is_link_patch
if getenv("IOCTL"): import extra.hip_gpu_driver.hip_ioctl  # noqa: F401 # pylint: disable=unused-import

HIPIFY = dict(CUdevice=hip.hipDevice_t, CUcontext=hip.hipCtx_t, CUstream=hip.hipStream_t, CUdeviceptr=hip.hipDeviceptr_t, CUmodule=hip.hipModule_t,
  CUfunction=hip.hipFunction_t, cuInit=hip.hipInit, cuDeviceGet=hip.hipDeviceGet, cuDeviceGetCount=hip.hipGetDeviceCount,
  cuCtxCreate_v2=hip.hipCtxCreate, cuCtxSetCurrent=hip.hipCtxSetCurrent, cuCtxSynchronize=hip.hipDeviceSynchronize, cuMemAlloc_v2=hip.hipMalloc,
  cuStreamCreate=hip.hipStreamCreateWithFlags, cuMemHostGetDevicePointer_v2=hip.hipHostGetDevicePointer, cuMemFree_v2=hip.hipFree,
  cuMemHostAlloc=lambda p, sz, _: hip.hipHostMalloc(p, sz, hip.hipHostMallocCoherent), cuMemFreeHost=hip.hipHostFree,
  cuMemHostRegister_v2=hip.hipHostRegister, cuMemHostUnregister=hip.hipHostUnregister, cuModuleLoadData=hip.hipModuleLoadData,
  cuModuleGetFunction=hip.hipModuleGetFunction, cuLaunchKernel=hip.hipModuleLaunchKernel, cuMemcpyAsync=hip.hipMemcpyAsync,
  cuStreamWaitValue32_v2=hip.hipStreamWaitValue32, cuStreamWriteValue32_v2=hip.hipStreamWriteValue32, cuLaunchHostFunc=hip.hipLaunchHostFunc)
if DEV.target("HIP").interface == "MOCK": import test.mockgpu.hip.hip  # noqa: F401  # pylint: disable=unused-import

_HIP_GRAPH_HELPER_SRC = r'''
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <dlfcn.h>

typedef struct { uint32_t x, y, z; } dim3_t;
typedef struct {
  dim3_t blockDim;
  uint32_t _pad0;
  void** extra;
  void* func;
  dim3_t gridDim;
  uint32_t _pad1;
  void** kernelParams;
  uint32_t sharedMemBytes;
  uint32_t _pad2;
} hipKernelNodeParams_t;

typedef struct {
  uint64_t func;
  uint64_t extra;
  uint32_t gx, gy, gz;
  uint32_t lx, ly, lz;
  uint32_t is_dirty;
  uint32_t _pad;
} node_desc_t;

typedef struct {
  uint64_t initialized;
  void* graph;
  void* gexec;
  void** nodes;
  hipKernelNodeParams_t* params;
  uint32_t* dirty_idx;
  uint32_t n_dirty;
  uint32_t _pad;
} graph_state_t;

typedef int (*fn_Launch)(void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*, void**, void**);
typedef int (*fn_BeginCap)(void*, uint32_t);
typedef int (*fn_EndCap)(void*, void**);
typedef int (*fn_GetRoots)(void*, void**, size_t*);
typedef int (*fn_GetDep)(void*, void**, size_t*);
typedef int (*fn_GetParams)(void*, hipKernelNodeParams_t*);
typedef int (*fn_Inst)(void**, void*, void**, char*, size_t);
typedef int (*fn_Upload)(void*, void*);
typedef int (*fn_LaunchG)(void*, void*);
typedef int (*fn_SetParams)(void*, void*, const hipKernelNodeParams_t*);

static fn_Launch p_launch = NULL;
static fn_BeginCap p_begin_cap = NULL;
static fn_EndCap p_end_cap = NULL;
static fn_GetRoots p_get_roots = NULL;
static fn_GetDep p_get_dep = NULL;
static fn_GetParams p_get_params = NULL;
static fn_Inst p_inst = NULL;
static fn_Upload p_upload = NULL;
static fn_LaunchG p_launch_g = NULL;
static fn_SetParams p_set_params = NULL;

static void init_syms(void) {
  if (p_launch) return;
  void* h = dlopen("libamdhip64.so", RTLD_NOW | RTLD_GLOBAL);
  if (!h) h = dlopen("/opt/rocm/lib/libamdhip64.so", RTLD_NOW | RTLD_GLOBAL);
  p_launch = (fn_Launch)dlsym(h, "hipModuleLaunchKernel");
  p_begin_cap = (fn_BeginCap)dlsym(h, "hipStreamBeginCapture");
  p_end_cap = (fn_EndCap)dlsym(h, "hipStreamEndCapture");
  p_get_roots = (fn_GetRoots)dlsym(h, "hipGraphGetRootNodes");
  p_get_dep = (fn_GetDep)dlsym(h, "hipGraphNodeGetDependentNodes");
  p_get_params = (fn_GetParams)dlsym(h, "hipGraphKernelNodeGetParams");
  p_inst = (fn_Inst)dlsym(h, "hipGraphInstantiate");
  p_upload = (fn_Upload)dlsym(h, "hipGraphUpload");
  p_launch_g = (fn_LaunchG)dlsym(h, "hipGraphLaunch");
  p_set_params = (fn_SetParams)dlsym(h, "hipGraphExecKernelNodeSetParams");
}

int tg_hip_graph_run(void* stream, void* state_buf, uint32_t n_nodes) {
  init_syms();
  graph_state_t* st = (graph_state_t*)state_buf;
  node_desc_t* descs = (node_desc_t*)((uint8_t*)state_buf + 64);

  if (!st->initialized) {
    int err = p_begin_cap(stream, 1 /* hipStreamCaptureModeThreadLocal */);
    if (err != 0) goto fallback;
    for (uint32_t i = 0; i < n_nodes; i++) {
      node_desc_t* d = &descs[i];
      err = p_launch((void*)d->func, d->gx, d->gy, d->gz, d->lx, d->ly, d->lz, 0, stream, NULL, (void**)d->extra);
      if (err != 0) { void* gtmp = NULL; p_end_cap(stream, &gtmp); goto fallback; }
    }
    void* graph = NULL;
    err = p_end_cap(stream, &graph);
    if (err != 0 || !graph) goto fallback;

    void** nodes = (void**)calloc(n_nodes, sizeof(void*));
    hipKernelNodeParams_t* params = (hipKernelNodeParams_t*)calloc(n_nodes, sizeof(hipKernelNodeParams_t));
    uint32_t* dirty_idx = (uint32_t*)calloc(n_nodes, sizeof(uint32_t));
    uint32_t n_dirty = 0;

    // Walk linear chain from root node to guarantee exact sequential node ordering 0..n_nodes-1
    size_t n_roots = 1;
    void* cur = NULL;
    err = p_get_roots(graph, &cur, &n_roots);
    if (err != 0 || n_roots != 1 || !cur) { free(nodes); free(params); free(dirty_idx); goto fallback; }
    uint32_t count = 0;
    while (cur && count < n_nodes) {
      nodes[count] = cur;
      if (descs[count].is_dirty) {
        p_get_params(cur, &params[count]);
        dirty_idx[n_dirty++] = count;
      }
      count++;
      if (count < n_nodes) {
        size_t n_dep = 1;
        void* nxt = NULL;
        p_get_dep(cur, &nxt, &n_dep);
        cur = (n_dep == 1) ? nxt : NULL;
      }
    }
    if (count != n_nodes) { free(nodes); free(params); free(dirty_idx); goto fallback; }

    void* gexec = NULL;
    err = p_inst(&gexec, graph, NULL, NULL, 0);
    if (err != 0 || !gexec) { free(nodes); free(params); free(dirty_idx); goto fallback; }
    p_upload(gexec, stream);

    st->graph = graph;
    st->gexec = gexec;
    st->nodes = nodes;
    st->params = params;
    st->dirty_idx = dirty_idx;
    st->n_dirty = n_dirty;
    st->initialized = 1;
    if (getenv("DEBUG_HIP_GRAPH")) fprintf(stderr, "[HIP_GRAPH] CAPTURED n=%u dirty=%u\n", n_nodes, n_dirty);
    return p_launch_g(gexec, stream);
  }

  for (uint32_t k = 0; k < st->n_dirty; k++) {
    uint32_t i = st->dirty_idx[k];
    node_desc_t* d = &descs[i];
    hipKernelNodeParams_t* p = &st->params[i];
    p->gridDim.x = d->gx; p->gridDim.y = d->gy; p->gridDim.z = d->gz;
    p->blockDim.x = d->lx; p->blockDim.y = d->ly; p->blockDim.z = d->lz;
    p->extra = (void**)d->extra;
    p->kernelParams = NULL;
    int err = p_set_params(st->gexec, st->nodes[i], p);
    if (err != 0) goto fallback;
  }
  return p_launch_g(st->gexec, stream);

fallback:
  if (getenv("DEBUG_HIP_GRAPH")) fprintf(stderr, "[HIP_GRAPH] FALLBACK n=%u\n", n_nodes);
  for (uint32_t i = 0; i < n_nodes; i++) {
    node_desc_t* d = &descs[i];
    p_launch((void*)d->func, d->gx, d->gy, d->gz, d->lx, d->ly, d->lz, 0, stream, NULL, (void**)d->extra);
  }
  return 0;
}
'''

_tg_hip_graph_dll: DLL|None = None
_tg_hip_graph_fn: Any = None
def _get_hip_graph_run():
  global _tg_hip_graph_dll, _tg_hip_graph_fn
  if _tg_hip_graph_fn is None:
    h = hashlib.sha256(_HIP_GRAPH_HELPER_SRC.encode()).hexdigest()[:12]
    so_path = pathlib.Path(cache_dir) / f"tg_hip_graph_{h}.so"
    so_path.parent.mkdir(parents=True, exist_ok=True)
    if not so_path.exists():
      with tempfile.NamedTemporaryFile(suffix=".c", mode="w", delete=False) as f:
        f.write(_HIP_GRAPH_HELPER_SRC)
        c_path = f.name
      tmp_so = f"{so_path}.{os.getpid()}.tmp"
      cc = "clang" if subprocess.run(["which", "clang"], capture_output=True).returncode == 0 else "gcc"
      subprocess.run([cc, "-O2", "-shared", "-fPIC", "-o", tmp_so, c_path, "-ldl"], check=True)
      os.replace(tmp_so, so_path)
      os.unlink(c_path)
    _tg_hip_graph_dll = DLL("tg_hip_graph", str(so_path))
    _tg_hip_graph_fn = _tg_hip_graph_dll.bind(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32)(lambda stream, st, n: 0)
    _tg_hip_graph_fn.__name__ = "tg_hip_graph_run"
    # rebind cleanly with exact symbol name
    def tg_hip_graph_run(stream, st, n): ...
    _tg_hip_graph_fn = _tg_hip_graph_dll.bind(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32)(tg_hip_graph_run)
  return _tg_hip_graph_fn

def hipify(cufn:Any, *cuargs:UOp):
  if (fn:=HIPIFY.get(cufn.__name__)) is None: return None
  args = list(cuargs)
  if fn is hip.hipMemcpyAsync: args.insert(3, UOp.const(hip.hipMemcpyDefault, dtypes.int))
  if fn is hip.hipStreamWaitValue32: args.append(UOp.const((1<<32)-1, dtypes.uint32))
  return UOp.ccall(fn, *args)

def _emit_hip_graph_segment(ctx:str, rt_vars:UOp, kcalls:list[UOp], h:UOp) -> UOp:
  # Each node_desc_t is 48 bytes: [func(8), extra(8), gx,gy,gz,lx,ly,lz(24), is_dirty(4), pad(4)]
  n = len(kcalls)
  st_buf = UOp.alloc((64 + n * 48,), dtypes.uint8, device=host_of(), name="hip_graph_st")
  st_writes: list[tuple[int, UOp]] = [(0, UOp.const(0, dtypes.uint64))]  # zero initialized flag at link time
  k_deps: list[UOp] = [h]
  for i, call in enumerate(kcalls):
    prg = call.src[0]
    rows = layout_args(get_call_kernel_args(call, prg, (ctx,)), 48)
    kbuf = UOp.alloc((max([o + w.dtype.itemsize for o, w in rows], default=48),), dtypes.uint8, device=host_of(), name="kernargs")
    kaddr = kbuf.getaddr(host_of())
    hdr = layout_args([UOp.const(v, dtypes.uint64) if isinstance(v, int) else v
                       for v in (1, kaddr+48, 2, kaddr+40, Device.get_class(ctx).launch_end, kbuf.max_numel()-48)])
    func = (p:=make_program(prg, 8, ctx)).after(p.store(prg)).bitcast(dtypes.u64).index(0).load()
    gs, ls = prg.arg.launch_dims(call)
    dims = [UOp.const(v, dtypes.uint32) if isinstance(v, int) else v.cast(dtypes.uint32) for v in (*gs, *ls)]
    is_dirty = any(not _is_link_patch(w) for _, w in rows) or any(not _is_link_patch(d) for d in dims)
    k_deps.append(patch(kbuf, hdr + rows))
    base = 64 + i * 48
    st_writes.append((base + 0, func))
    st_writes.append((base + 8, kaddr))
    for j, dv in enumerate(dims): st_writes.append((base + 16 + j * 4, dv))
    st_writes.append((base + 40, UOp.const(1 if is_dirty else 0, dtypes.uint32)))
  patched_st = patch(st_buf, st_writes)
  stream = rt_vars.after(*k_deps).index(1).load()
  return UOp.ccall(_get_hip_graph_run(), stream, patched_st.index(0), UOp.const(n, dtypes.uint32))

def hip_submit(s:UOp)->UOp:
  if not (getenv("HIP_GRAPH", 1) and not PROFILE and DEBUG < 2 and DEV.target("HIP").interface != "MOCK"):
    return cuda_submit(s, hipify)
  (call, *deps), q = s.src, s.src[0].src[1]
  if q.arg.name.startswith("COPY"): return cuda_submit(s, hipify)
  # Check if there is at least one run of >= 4 kernel launches worth graphing
  ops_list = [op for op in call.body.src if op.op is not Ops.BARRIER]
  rt_vars = UOp.param(0, dtypes.uint64, 3, q.device, name="rt_vars")
  h = hipify(HIPIFY["cuCtxSetCurrent"] if False else __import__("tinygrad.runtime.autogen.cuda", fromlist=["cuCtxSetCurrent"]).cuCtxSetCurrent,
             rt_vars.index(0).load())
  i, total = 0, len(ops_list)
  while i < total:
    # Collect contiguous kernel launch run
    if ops_list[i].op is Ops.CALL and len(ops_list[i].src) > 0 and ops_list[i].src[0].op is Ops.PROGRAM:
      j = i
      while j < total and ops_list[j].op is Ops.CALL and len(ops_list[j].src) > 0 and ops_list[j].src[0].op is Ops.PROGRAM: j += 1
      if j - i >= 4:
        h = _emit_hip_graph_segment(q.device, rt_vars, ops_list[i:j], h)
        i = j
        continue
    if (x := pm_cuda.rewrite(ops_list[i], ctx=q.device)) is not None:
      fn, *args = x
      stream = rt_vars.after(h).index(1).load()
      h = hipify(fn, *[stream if a is None else UOp.const(a, dtypes.uint64) if isinstance(a, int) else a for a in args])
    i += 1
  return h.sink(arg=KernelInfo(call.body.arg.name)).call(UOp.extern((3,), dtypes.uint64, q.device, "handles").after(*deps))

Compiled.pm_encode += PatternMatcher([
  (UPat.sink(arg=KernelInfo("hip_compute_submit")).call(UPat()).after(allow_any_len=True, name="s"), hip_submit),
  (UPat.sink(arg=KernelInfo("hip_copy_submit")).call(UPat()).after(allow_any_len=True, name="s"), hip_submit),
])

class HIPDevice(CUDADevice):
  api, launch_end, renderers = SimpleNamespace(**HIPIFY), 3, [HIPRenderer]
  def __init__(self, device:str=""):
    if getenv("HIP_GRAPH", 1) and DEV.target("HIP").interface != "MOCK": _get_hip_graph_run()
    super().__init__(device)

  def get_arch(self, device_id:int) -> str:
    return init_c_var(hip.hipDeviceProp_t, lambda x: check(hip.hipGetDeviceProperties(x, device_id))).gcnArchName.decode().split(":")[0]
