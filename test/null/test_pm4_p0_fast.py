from __future__ import annotations
import math, random, unittest
import numpy as np
from tinygrad import Context, Device, Tensor, UOp, dtypes
from tinygrad.codegen import to_program
from tinygrad.device import BufferSpec
from tinygrad.uop.ops import Ops, ProgramInfo
from tinygrad.codegen.hcq2 import hcq_fence, timeline
from tinygrad.runtime import ops_amd
from tinygrad.runtime.autogen.am import pm4_nv as pm4, pm4_soc15
from tinygrad.llm.runner import LLMRunner, MTPBundle, RunnerAdapter, _DraftVocabWindow, _cands_dist
from tinygrad.llm.scheduler import Request as SchedulerRequest
import slopkernels
from slopkernels.models.qwen4 import MTP_DRAFT_VOCAB, kernels as QK


def _find_pkt3(words, opcode:int) -> list[int]:
  return [i for i, w in enumerate(words) if isinstance(w, int) and ((w >> 30) & 3) == 3 and ((w >> 8) & 0xff) == opcode]


class TestPM4FastSubmit(unittest.TestCase):

  def test_gpu_signal_vs_timeline_interrupts(self):
    with Context(DEV="NULL:AMD:gfx900"):
      sdma = ops_amd.sdma_for("AMD:0")
      q = UOp.param(0, dtypes.u8, 1, "AMD:0", name="COMPUTE:0")
      ren = ops_amd.MECRenderer(Device.target_for("AMD:0"))
      val = UOp.const(1, dtypes.u64)

      tl_ext = timeline("AMD:0")
      tl_param = UOp.param(0, dtypes.u64, 2, "AMD:0", name="timeline_0")
      disk_sig = UOp.extern((16,), dtypes.uint8, "AMD:0", "disk_stage")[:16].bitcast(dtypes.uint64)[1:]
      gpu_sig = UOp.alloc((6,), dtypes.u64, device="AMD:0",
                          spec=BufferSpec(host=True, uncached=True, cpu_access=True), name="slots").shrink(((0, 2),))

      # Host-polled signals MUST ALWAYS keep interrupts enabled (MEC INT_SEL=2, SDMA_OP_TRAP)
      for sig in (tl_ext, tl_param, disk_sig):
        self.assertFalse(ops_amd._is_gpu_signal(sig))
        mec_w = ren.select_line(sig.index(0).store(val), ren.ctx(q))
        rel_idx = _find_pkt3(mec_w, pm4.PACKET3_RELEASE_MEM)
        self.assertEqual(len(rel_idx), 1)
        memsel_dw = mec_w[rel_idx[0] + 2]
        self.assertEqual(memsel_dw & pm4_soc15.INT_SEL(3), pm4_soc15.INT_SEL(pm4.int_sel__mec_release_mem__send_interrupt_after_write_confirm))
        sdma_w = ops_amd.sdma_signal(("AMD:0",), sig, val)
        self.assertIn(sdma.SDMA_OP_TRAP, sdma_w)

      # Pure GPU->GPU slots signal suppresses interrupt while keeping L2 writeback on MEC
      self.assertTrue(ops_amd._is_gpu_signal(gpu_sig))
      mec_g = ren.select_line(gpu_sig.index(0).store(val), ren.ctx(q))
      rel_idx = _find_pkt3(mec_g, pm4.PACKET3_RELEASE_MEM)
      self.assertEqual(len(rel_idx), 1)
      event_dw, memsel_dw = mec_g[rel_idx[0] + 1], mec_g[rel_idx[0] + 2]
      self.assertEqual(memsel_dw & pm4_soc15.INT_SEL(3), pm4_soc15.INT_SEL(pm4.int_sel__mec_release_mem__none))
      self.assertNotEqual(event_dw & pm4_soc15.EOP_TC_WB_ACTION_EN, 0)
      sdma_g = ops_amd.sdma_signal(("AMD:0",), gpu_sig, val)
      self.assertNotIn(sdma.SDMA_OP_TRAP, sdma_g)

  def test_hcq_fence_fast_path_codegen(self):
    # Verify hcq_fence compiles on CPU with a 0-syscall fast-path guard before do_get_time_ms
    slot = UOp.param(0, dtypes.u64, 1)
    tl = UOp.param(1, dtypes.u64, 2)
    f_body = hcq_fence(slot, tl).body
    ranges = [u for u in f_body.toposort() if u.op is Ops.RANGE]
    self.assertGreaterEqual(len(ranges), 2)
    prg = to_program(f_body, Device.renderer_for("CPU", True))
    src = prg.src[2].arg
    # Fast-path volatile load + comparison happens BEFORE the first do_get_time_ms call
    self.assertIn("do_get_time_ms", src)
    self.assertLess(src.index("load volatile"), src.index("call void @do_get_time_ms"))


class TestKernelInfoOuts(unittest.TestCase):
  def test_amd_gguf_gfx900_kernel_outs(self):
    seen = {}
    for root in (slopkernels._b_gfx900_gemm(), slopkernels._b_gfx900_gemm_v3(),
                 slopkernels._b_gfx900_gemm_v4(), slopkernels._b_qgemv()):
      for u in root.toposort(enter_calls=True):
        if u.op is Ops.SINK and hasattr(u.arg, "name") and str(u.arg.name).startswith("gfx900_"):
          pi = ProgramInfo.from_sink(u)
          seen[u.arg.name] = (pi.globals, pi.outs, pi.ins)
    expected = {
      "gfx900_gemm_f16", "gfx900_gemm_v3_q8", "gfx900_gemm_v4_q8", "gfx900_gemm_v3_q6",
      "gfx900_splitk_reduce", "gfx900_moe_gemm_m16", "gfx900_moe_gemm_m32",
      "gfx900_gemv_quant", "gfx900_gemv_quant_wg256",
    }
    self.assertEqual(set(seen.keys()), expected)
    for kname, (gl, outs, ins) in seen.items():
      self.assertEqual(outs, (0,), f"{kname}: expected outs=(0,), got {outs}")
      self.assertNotIn(0, ins, f"{kname}: out slot 0 should not be in ins")
      for g in gl:
        if g != 0: self.assertIn(g, ins, f"{kname}: read-only slot {g} missing from ins={ins}")

  def test_qwen4_kernel_outs_and_mutated_state_safety(self):
    # Read-only raw weight slot 1 must NOT be in outs
    for name, k in (
      ("embd_shard", QK.embd_shard(2048, 1, 8, 1024 * 2048 // 32 * 34, 1024, 3, 3072)),
      ("hc_up_mix_q8", QK.hc_up_mix_q8(4, 2048, 64, 260, 4 * 2048 * 64 // 32 * 34, di_dt=dtypes.float32, xn_dt=dtypes.float32)),
    ):
      pi = ProgramInfo.from_sink(k)
      self.assertEqual(pi.outs, (0,), f"{name}: expected outs=(0,), got {pi.outs}")
      self.assertIn(1, pi.ins, f"{name}: weight slot 1 must be read-only")

    # Multi-output / in-place mutated state kernels must keep ALL written buffer slots in outs
    pi_rn = ProgramInfo.from_sink(QK.hc_res_norm(4, 2048, 1, 64, 260, mode=1, eps=1e-6,
                                                 x_dt=dtypes.float32, sub_dt=dtypes.float32, di_dt=dtypes.float32,
                                                 w_dt=dtypes.float32, xn_dt=dtypes.float32))
    self.assertEqual(pi_rn.outs, (0, 1))
    pi_conv = ProgramInfo.from_sink(QK.gdn_conv_qknorm(16, 32, 128, 4, 1, qkv_dt=dtypes.float32, w_dt=dtypes.float32))
    self.assertEqual(pi_conv.outs, (0, 1, 2, 3))
    pi_kv = ProgramInfo.from_sink(QK.qk_norm_rope_kv(16, 2, 256, 64, 1, 1024, 1024, eps=1e-6,
                                                     qg_dt=dtypes.float32, k_dt=dtypes.float32, v_dt=dtypes.float32,
                                                     wq_dt=dtypes.float32, wk_dt=dtypes.float32))
    self.assertEqual(pi_kv.outs, (0, 1))
    pi_snap = ProgramInfo.from_sink(QK.gdn_gated_delta_snap(16, 32, 128, 128, 3, max_snaps=3))
    self.assertEqual(pi_snap.outs, (0, 1, 2))


class TestMTPDraftVocabAndStochasticDraft2(unittest.TestCase):
  def test_mtp_draft_vocab_contextvar_default(self):
    self.assertEqual(MTP_DRAFT_VOCAB.value, -1)
    with Context(MTP_DRAFT_VOCAB=0):
      self.assertEqual(MTP_DRAFT_VOCAB.value, 0)
    with Context(MTP_DRAFT_VOCAB=98304):
      self.assertEqual(MTP_DRAFT_VOCAB.value, 98304)

  def test_draft_vocab_window_hysteresis(self):
    w = _DraftVocabWindow(draft_vocab=98304, window=64, hi_thresh=4, lo_thresh=2)
    self.assertFalse(w.use_full)
    # 3 high-ID tokens stay in fast mode
    self.assertFalse(w.observe([100, 98304, 200, 99000, 300, 120000]))
    self.assertEqual(w.hi_cnt, 3)
    # 4th high-ID token switches to full-vocab mode
    self.assertTrue(w.observe([150000]))
    self.assertEqual(w.hi_cnt, 4)
    # Hysteresis: stays in full mode while >=2 high-ID tokens remain, switches back to fast at <2
    w2 = _DraftVocabWindow(draft_vocab=98304, window=8, hi_thresh=4, lo_thresh=2)
    self.assertTrue(w2.observe([98304, 98305, 98306, 98307]))
    self.assertTrue(w2.observe([1, 2, 3, 4]))      # hi_cnt=4
    self.assertTrue(w2.observe([5, 6]))            # hi_cnt=2 -> still full!
    self.assertFalse(w2.observe([7]))              # hi_cnt=1 (<2) -> back to fast!

  def test_cjk_sliding_window_fallback_generate_and_adapter(self):
    DRAFT_VOCAB = 32

    def _build_model():
      # Deterministic schedule: English (<32) for pos 0..19, CJK (>=32) for pos 20..59, English (<32) for pos 60..219
      def target_tok(pos:int) -> int:
        if 20 <= pos < 60: return 32 + (pos % 30)
        return pos % 30

      state = Tensor([0], dtype=dtypes.int32, device="CPU").realize()
      snaps = [Tensor([0], dtype=dtypes.int32, device="CPU").realize(),
               Tensor([0], dtype=dtypes.int32, device="CPU").realize()]
      counts = {"fast_d1": 0, "fast_d2": 0, "full_d1": 0, "full_d2": 0}

      def _step(tokens:Tensor, temp:Tensor, sp:UOp) -> Tensor:
        sp_i = int(sp.unbind()[1]) if isinstance(sp, UOp) else int(sp)
        n = int(tokens.shape[1])
        pos_end = sp_i + n
        state.assign(Tensor([pos_end], dtype=dtypes.int32, device="CPU")).realize()
        return Tensor([[target_tok(pos_end)]], dtype=dtypes.int32, device="CPU").realize()

      def _mk_d1(full:bool):
        def _fn(tokens:Tensor, temp:Tensor, sp:UOp) -> Tensor:
          counts["full_d1" if full else "fast_d1"] += 1
          sp_i = int(sp.unbind()[1]) if isinstance(sp, UOp) else int(sp)
          k = int(tokens.shape[1])
          t = target_tok(sp_i + k)
          if not full and t >= DRAFT_VOCAB: t = t % DRAFT_VOCAB
          return Tensor([[t]], dtype=dtypes.int32, device="CPU").realize()
        return _fn

      def _mk_d2(full:bool):
        def _fn(tokens:Tensor, temp:Tensor, sp:UOp, sp2:UOp) -> Tensor:
          counts["full_d2" if full else "fast_d2"] += 1
          sp2_i = int(sp2.unbind()[1]) if isinstance(sp2, UOp) else int(sp2)
          t1, t2 = target_tok(sp2_i), target_tok(sp2_i + 1)
          if not full:
            if t1 >= DRAFT_VOCAB: t1 = t1 % DRAFT_VOCAB
            if t2 >= DRAFT_VOCAB: t2 = t2 % DRAFT_VOCAB
          return Tensor([[t1, t2]], dtype=dtypes.int32, device="CPU").realize()
        return _fn

      def _mk_ver(tv:int):
        def _fn(tokens:Tensor, temp:Tensor, sp:UOp) -> Tensor:
          sp_i = int(sp.unbind()[1]) if isinstance(sp, UOp) else int(sp)
          outs = [target_tok(sp_i + i + 1) for i in range(tv)]
          for i in range(tv - 1):
            snaps[i].assign(Tensor([sp_i + i + 1], dtype=dtypes.int32, device="CPU")).realize()
          state.assign(Tensor([sp_i + tv], dtype=dtypes.int32, device="CPU")).realize()
          return Tensor([outs], dtype=dtypes.int32, device="CPU").realize()
        return _fn

      bundle = MTPBundle(
        max_draft=2,
        draft_jits={k: _mk_d1(False) for k in (1, 2, 3)},
        draft_chain_jit=_mk_d1(False),
        verify_jits={tv: _mk_ver(tv) for tv in (2, 3)},
        rollback_jits={s: (lambda s=s: state.assign(snaps[s]).realize()) for s in (0, 1)},
        sync_pending_jits={s: (lambda: None) for s in (0, 1, 2)},
        tok_dev="CPU",
        draft2_jits={k: _mk_d2(False) for k in (1, 2, 3)},
        draft_vocab=DRAFT_VOCAB,
        draft_full_jits={k: _mk_d1(True) for k in (1, 2, 3)},
        draft_chain_full_jit=_mk_d1(True),
        draft2_full_jits={k: _mk_d2(True) for k in (1, 2, 3)},
      )
      mtp_runner = LLMRunner({1: _step}, {}, max_context=256, recurrent=True, caches=[state], recurrent_states=[state], mtp=bundle)
      return mtp_runner, counts, target_tok

    with Context(DEV="CPU", MTP_ADAPTIVE=1):
      prompt = [1, 2, 3, 4]
      N_GEN = 180
      mtp_r, counts, target_tok = _build_model()
      ref_toks = [target_tok(len(prompt) + i) for i in range(N_GEN)]

      # 1. Test LLMRunner.generate()
      gen = mtp_r.generate(list(prompt), checkpoint=False)
      got = [next(gen) for _ in range(N_GEN)]
      gen.close()
      self.assertEqual(got, ref_toks)
      self.assertGreater(mtp_r.mtp_stats["full_vocab_steps"], 20)
      self.assertGreater(counts["fast_d2"], 15)
      self.assertGreater(counts["full_d2"], 20)
      # Must switch back to fast mode after 64-tok window drains CJK tokens!
      self.assertLess(mtp_r.mtp_stats["full_vocab_steps"], mtp_r.mtp_stats["steps"] - 20)

      # 2. Test RunnerAdapter (_SlotLease)
      mtp_r2, counts2, _ = _build_model()
      adapter = RunnerAdapter(mtp_r2)
      req = SchedulerRequest(ids=list(prompt), max_tokens=N_GEN, temperature=0.0)
      self.assertTrue(adapter.attach(req))
      res_pf = adapter.prefill(req, len(prompt))
      req.n = res_pf.n
      req.generated.extend(res_pf.tokens)
      while len(req.generated) < N_GEN:
        res_d = adapter.decode([req])[0]
        req.n = res_d.n
        req.generated.extend(res_d.tokens)
      self.assertEqual(req.generated[:N_GEN], ref_toks)
      self.assertGreater(counts2["fast_d2"], 15)
      self.assertGreater(counts2["full_d2"], 20)
      self.assertFalse(req.state.mtp_vocab_win.use_full)  # switched back to fast on English tail!
      adapter.release(req, keep=False)

  def test_fused_draft2_temp_gt_0_stochastic_exactness(self):
    # Verify fused draft2_jits works for temperature > 0 (NOT falling back to draft1 + draft_chain)
    # and preserves the EXACT target distribution p(x) under speculative rejection sampling!
    p_logits = np.array([2.2, 1.8, 1.3, 0.7, -0.5, -2.0, -5.0, -5.0], dtype=np.float32)
    q_logits = np.array([1.7, 2.1, 1.0, 0.9, -0.2, -1.5, -5.0, -5.0], dtype=np.float32)
    T = 0.8
    top_k, top_p = 4, 0.92

    def _pack_cands(lg:np.ndarray) -> np.ndarray:
      idxs = np.arange(lg.size, dtype=np.int32)
      return np.stack([lg.astype(np.float32).view(np.uint32), idxs.view(np.uint32)], axis=0)

    p_cands_np = _pack_cands(p_logits)
    q_cands_np = _pack_cands(q_logits)
    p_idxs, p_probs = _cands_dist(p_cands_np, temperature=T, top_k=top_k, top_p=top_p)
    p_exact = {int(i): float(p) for i, p in zip(p_idxs, p_probs)}

    q_idxs, q_probs = _cands_dist(q_cands_np, temperature=T, top_k=0, top_p=1.0)
    rng = np.random.default_rng(12345)
    calls = {"d1": 0, "dchain": 0, "d2": 0}

    def _step(tokens:Tensor, temp:Tensor, sp:UOp) -> Tensor:
      return Tensor(p_cands_np, dtype=dtypes.uint32, device="CPU").realize()

    def _d1(tokens:Tensor, temp:Tensor, sp:UOp) -> Tensor:
      calls["d1"] += 1
      return Tensor(q_cands_np, dtype=dtypes.uint32, device="CPU").realize()

    def _dchain(tokens:Tensor, temp:Tensor, sp:UOp) -> Tensor:
      calls["dchain"] += 1
      return Tensor(q_cands_np, dtype=dtypes.uint32, device="CPU").realize()

    def _d2(tokens:Tensor, temp:Tensor, sp:UOp, sp2:UOp) -> tuple[Tensor, Tensor]:
      calls["d2"] += 1
      t1 = int(rng.choice(q_idxs, p=q_probs))
      t2 = int(rng.choice(q_idxs, p=q_probs))
      toks_t = Tensor([[t1, t2]], dtype=dtypes.int32, device="CPU").realize()
      cands_t = Tensor(np.stack([q_cands_np, q_cands_np], axis=0), dtype=dtypes.uint32, device="CPU").realize()
      return toks_t, cands_t

    def _ver(tv:int):
      def _fn(tokens:Tensor, temp:Tensor, sp:UOp) -> tuple[Tensor, ...]:
        return tuple(Tensor(p_cands_np, dtype=dtypes.uint32, device="CPU").realize() for _ in range(tv))
      return _fn

    bundle = MTPBundle(
      max_draft=2,
      draft_jits={k: _d1 for k in (1, 2, 3)},
      draft_chain_jit=_dchain,
      verify_jits={tv: _ver(tv) for tv in (2, 3)},
      rollback_jits={s: (lambda: None) for s in (0, 1)},
      sync_pending_jits={s: (lambda: None) for s in (0, 1, 2)},
      tok_dev="CPU",
      draft2_jits={k: _d2 for k in (1, 2, 3)},
      draft2_stochastic=True,
    )

    with Context(DEV="CPU", MTP_ADAPTIVE=0):
      random.seed(42)
      runner = LLMRunner({1: _step}, {}, max_context=4096, recurrent=True, mtp=bundle)
      gen = runner.generate([0, 1], temperature=T, top_k=top_k, top_p=top_p, checkpoint=False)
      _ = next(gen)
      samples = [next(gen) for _ in range(2000)]
      gen.close()

      # Fused draft2 MUST have been used for every MTP=2 step, with ZERO draft_chain calls!
      self.assertGreater(calls["d2"], 500)
      self.assertEqual(calls["dchain"], 0)
      self.assertEqual(calls["d1"], 0)

      # Empirical distribution MUST match exact p(x) (no out-of-nucleus leakage + within 4 sigma)
      hist = {k: 0 for k in p_exact}
      for s in samples:
        self.assertIn(s, p_exact, f"token {s} outside top_k/top_p nucleus {sorted(p_exact)}")
        hist[s] += 1
      n = len(samples)
      for tok, p_true in p_exact.items():
        emp = hist[tok] / n
        se = math.sqrt(max(p_true * (1.0 - p_true), 1e-4) / n)
        self.assertLess(abs(emp - p_true), 4.0 * se, f"tok={tok}: emp={emp:.4f} vs true={p_true:.4f}")

      # Also verify RunnerAdapter.decode() uses fused draft2 for temp > 0!
      calls_before = calls["d2"]
      adapter = RunnerAdapter(runner)
      req = SchedulerRequest(ids=[0, 1], max_tokens=20, temperature=T, top_k=top_k, top_p=top_p)
      self.assertTrue(adapter.attach(req))
      res_pf = adapter.prefill(req, 2)
      req.n = res_pf.n
      req.generated.extend(res_pf.tokens)
      res_d = adapter.decode([req])[0]
      self.assertGreater(calls["d2"], calls_before)
      self.assertEqual(calls["dchain"], 0)
      self.assertTrue(all(t in p_exact for t in res_d.tokens))
      adapter.release(req, keep=False)


if __name__ == "__main__":
  unittest.main()
