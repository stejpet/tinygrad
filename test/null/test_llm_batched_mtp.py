from __future__ import annotations
import ast, io, pathlib, struct, unittest
from contextlib import redirect_stdout
from unittest.mock import patch
import numpy as np
from tinygrad import Context, Device, Tensor, TinyJit, UOp, dtypes
from tinygrad.engine.realize import to_program
from tinygrad.helpers import prod
from tinygrad.llm import ops
from tinygrad.llm.gguf import ggml_data_to_tensor
from tinygrad.llm.kv_pool import PageManager
from tinygrad.llm.runner import BatchMTPBundle, LLMRunner, MTPBundle, RunnerAdapter, _AdaptiveMTP, _JointAdaptiveMTP
from tinygrad.llm.scheduler import Request as SchedulerRequest, Scheduler
from tinygrad.runtime.support.elf import elf_loader
from tinygrad.uop.ops import Ops
import slopkernels.models.kernels as K
import slopkernels.models.qwen4 as qwen4_mod
import slopkernels.models.qwen4.kernels as QK


def _cands_rows(tok_ids:list[int], secondary:list[int]|None=None, probs_hi:float=10.0, probs_lo:float=1.0) -> Tensor:
  rows = []
  for i, tid in enumerate(tok_ids):
    s_id = secondary[i] if secondary is not None else ((tid + 1) % 100)
    v = np.array([probs_hi, probs_lo, -3.4e38, -3.4e38], dtype=np.float32)
    idx = np.array([tid, s_id, 0, 0], dtype=np.int32)
    rows.append(np.stack([v.view(np.uint32), idx.view(np.uint32)], axis=0))
  return Tensor(np.stack(rows, axis=0), dtype=dtypes.uint32, device="CPU").realize()


def _make_mock_batched_mtp_runner(
  *,
  vocab:int=100,
  max_context:int=64,
  n_slots:int=4,
  max_draft:int=2,
  use_cands:bool=False,
  draft_offset_fn=None,
  mtp_slots:int=2,
):
  """Builds a deterministic stateful 2-slot-MTP mock LLMRunner whose trunk oracle is
  next_tok(slot_id, prev_tok, pos) = (prev_tok * 3 + pos + 7 + slot_bias) % vocab (or custom)."""
  state: dict[str, object] = {
    "slot_pos": [0] * n_slots,
    "slot_tok": [0] * n_slots,
    "slot_snaps": [{} for _ in range(n_slots)],  # slot -> {snap_idx: (pos, tok)}
    "rollbacks": [[] for _ in range(n_slots)],
    "syncs": [[] for _ in range(n_slots)],
    "draft_calls": [],
    "draft2_calls": [],
    "draft_chain_calls": [],
    "verify_calls": [],
    "b1_mtp_calls": [[] for _ in range(n_slots)],
  }

  def oracle(slot:int, tok:int, pos:int) -> int:
    # Pure deterministic function of (tok, pos) independent of slot so B=1/B=2/non-MTP match identically!
    return int((tok * 5 + pos * 3 + 11) % vocab)

  def draft_pred(slot:int, tok:int, pos:int, step_j:int) -> int:
    t_true = oracle(slot, tok, pos)
    if draft_offset_fn is not None:
      return (t_true + int(draft_offset_fn(slot, pos, step_j))) % vocab
    return t_true

  def _ret_toks(toks:list[int], multi:bool) -> Tensor:
    if use_cands:
      t = _cands_rows(toks)
      return t[0] if not multi else t
    arr = Tensor([toks], dtype=dtypes.int32, device="CPU").realize()
    return arr

  pm = PageManager(num_pages=16, page_size=64, max_pages_per_seq=4)
  slot_runners: list[LLMRunner] = []
  for s in range(n_slots):
    def _make_step_s(sid:int):
      def _step(tokens:Tensor, temp:Tensor, sp:int|UOp) -> Tensor:
        sp_i = int(sp.unbind()[1]) if isinstance(sp, UOp) else int(sp)
        toks = [int(x) for x in tokens.numpy().reshape(-1)]
        last = toks[-1]
        end_p = sp_i + len(toks) - 1
        state["slot_pos"][sid] = end_p
        state["slot_tok"][sid] = last
        nxt = oracle(sid, last, end_p)
        return _ret_toks([nxt], multi=False)
      return _step

    mtp_s: MTPBundle|None = None
    if s < mtp_slots:
      def _make_s_mtp(sid:int) -> MTPBundle:
        def _d(k:int):
          def _fn(toks:Tensor, temp:Tensor, sp:int|UOp) -> Tensor:
            sp_i = int(sp.unbind()[1]) if isinstance(sp, UOp) else int(sp)
            t_list = [int(x) for x in toks.numpy().reshape(-1)]
            p_last = sp_i + len(t_list) - 1
            d1 = draft_pred(sid, t_list[-1], p_last, 0)
            state["b1_mtp_calls"][sid].append(("draft", k, sp_i, t_list))
            return _ret_toks([d1], multi=False)
          return _fn
        def _dc(toks:Tensor, temp:Tensor, sp:int|UOp) -> Tensor:
          sp_i = int(sp.unbind()[1]) if isinstance(sp, UOp) else int(sp)
          t0 = int(toks.numpy().reshape(-1)[0])
          d2 = draft_pred(sid, t0, sp_i, 1)
          return _ret_toks([d2], multi=False)
        def _d2(k:int):
          def _fn(toks:Tensor, temp:Tensor, sp:int|UOp, sp2:int|UOp) -> Tensor:
            sp_i = int(sp.unbind()[1]) if isinstance(sp, UOp) else int(sp)
            sp2_i = int(sp2.unbind()[1]) if isinstance(sp2, UOp) else int(sp2)
            t_list = [int(x) for x in toks.numpy().reshape(-1)]
            d1 = draft_pred(sid, t_list[-1], sp_i + len(t_list) - 1, 0)
            d2 = draft_pred(sid, d1, sp2_i, 1)
            state["b1_mtp_calls"][sid].append(("draft2", k, sp_i, sp2_i, t_list))
            return Tensor([[d1, d2]], dtype=dtypes.int32, device="CPU").realize()
          return _fn
        def _ver(T_v:int):
          def _fn(toks:Tensor, temp:Tensor, sp:int|UOp) -> Tensor:
            sp_i = int(sp.unbind()[1]) if isinstance(sp, UOp) else int(sp)
            t_list = [int(x) for x in toks.numpy().reshape(-1)]
            outs = []
            for j, tk in enumerate(t_list):
              outs.append(oracle(sid, tk, sp_i + j))
              if j < T_v - 1: state["slot_snaps"][sid][j] = (sp_i + j, tk)
            state["slot_pos"][sid] = sp_i + T_v - 1
            state["slot_tok"][sid] = t_list[-1]
            state["b1_mtp_calls"][sid].append(("verify", T_v, sp_i, t_list))
            return _ret_toks(outs, multi=True)
          return _fn
        def _rb(snap_i:int):
          def _fn():
            state["rollbacks"][sid].append(snap_i)
            if snap_i in state["slot_snaps"][sid]:
              state["slot_pos"][sid], state["slot_tok"][sid] = state["slot_snaps"][sid][snap_i]
          return _fn
        def _sp_fn(snap_i:int):
          def _fn():
            state["syncs"][sid].append(snap_i)
          return _fn
        return MTPBundle(
          max_draft=max_draft,
          draft_jits={k: _d(k) for k in range(1, max_draft + 2)},
          draft_chain_jit=_dc if max_draft >= 2 else None,
          verify_jits={tv: _ver(tv) for tv in range(2, max_draft + 2)},
          rollback_jits={si: _rb(si) for si in range(max_draft)},
          sync_pending_jits={si: _sp_fn(si) for si in range(max_draft + 1)},
          tok_dev="CPU",
          draft2_jits={k: _d2(k) for k in range(1, max_draft + 2)} if max_draft >= 2 else None,
        )
      mtp_s = _make_s_mtp(s)

    slot_runners.append(LLMRunner({1: _make_step_s(s)}, {}, max_context=max_context, recurrent=True,
                                  mtp=mtp_s, page_manager=pm, max_pages=4, slot_idx=s))

  def _make_sb(B:int):
    def _fn(tokens:Tensor, sids:Tensor, pos:Tensor, bt:Tensor, temps:Tensor, max_pos:int|UOp) -> Tensor:
      toks = [int(x) for x in tokens.numpy().reshape(-1)]
      sl = [int(x) for x in sids.numpy().reshape(-1)]
      ps = [int(x) for x in pos.numpy().reshape(-1)]
      outs = []
      for bi in range(B):
        sid = sl[bi]
        if sid >= 0:
          state["slot_pos"][sid] = ps[bi]
          state["slot_tok"][sid] = toks[bi]
          outs.append(oracle(sid, toks[bi], ps[bi]))
        else:
          outs.append(0)
      return _ret_toks(outs, multi=True) if use_cands else Tensor(outs, dtype=dtypes.int32, device="CPU").realize()
    return _fn

  # BatchMTPBundle for B=2
  def _make_bd(K_m:int):
    def _fn(toks:Tensor, hidx:Tensor, pos:Tensor, bt:Tensor, temps:Tensor, max_pos:int|UOp) -> Tensor:
      t_list = [int(x) for x in toks.numpy().reshape(-1)]
      p_list = [int(x) for x in pos.numpy().reshape(-1)]
      h_list = [int(x) for x in hidx.numpy().reshape(-1)]
      state["draft_calls"].append((K_m, list(t_list), list(p_list), list(h_list)))
      d0 = draft_pred(0, t_list[K_m - 1], p_list[K_m - 1], 0)
      d1 = draft_pred(1, t_list[2 * K_m - 1], p_list[2 * K_m - 1], 0)
      return _ret_toks([d0, d1], multi=True)
    return _fn

  def _bdc(toks:Tensor, pos:Tensor, bt:Tensor, temps:Tensor, max_pos:int|UOp) -> Tensor:
    t_list = [int(x) for x in toks.numpy().reshape(-1)]
    p_list = [int(x) for x in pos.numpy().reshape(-1)]
    state["draft_chain_calls"].append((list(t_list), list(p_list)))
    d0 = draft_pred(0, t_list[0], p_list[0], 1)
    d1 = draft_pred(1, t_list[1], p_list[1], 1)
    return _ret_toks([d0, d1], multi=True)

  def _make_bd2(K_m:int):
    def _fn(toks:Tensor, hidx:Tensor, pos:Tensor, bt:Tensor, pos2:Tensor, bt2:Tensor, temps:Tensor, max_pos:int|UOp, max_pos2:int|UOp) -> Tensor:
      t_list = [int(x) for x in toks.numpy().reshape(-1)]
      p_list = [int(x) for x in pos.numpy().reshape(-1)]
      p2_list = [int(x) for x in pos2.numpy().reshape(-1)]
      h_list = [int(x) for x in hidx.numpy().reshape(-1)]
      state["draft2_calls"].append((K_m, list(t_list), list(p_list), list(p2_list), list(h_list)))
      d1_0 = draft_pred(0, t_list[K_m - 1], p_list[K_m - 1], 0)
      d1_1 = draft_pred(1, t_list[2 * K_m - 1], p_list[2 * K_m - 1], 0)
      d2_0 = draft_pred(0, d1_0, p2_list[0], 1)
      d2_1 = draft_pred(1, d1_1, p2_list[1], 1)
      return Tensor([[d1_0, d1_1, d2_0, d2_1]], dtype=dtypes.int32, device="CPU").realize()
    return _fn

  def _make_bv(T_v:int):
    def _fn(toks:Tensor, sids:Tensor, pos:Tensor, bt:Tensor, temps:Tensor, max_pos:int|UOp) -> Tensor:
      t_list = [int(x) for x in toks.numpy().reshape(-1)]
      sl = [int(x) for x in sids.numpy().reshape(-1)]
      p_list = [int(x) for x in pos.numpy().reshape(-1)]
      state["verify_calls"].append((T_v, list(sl), list(t_list), list(p_list)))
      outs = []
      for bi in range(2):
        sid = sl[bi]
        base = bi * T_v
        for j in range(T_v):
          tk, pj = t_list[base + j], p_list[base + j]
          outs.append(oracle(sid, tk, pj))
          if j < T_v - 1: state["slot_snaps"][sid][j] = (pj, tk)
        state["slot_pos"][sid] = p_list[base + T_v - 1]
        state["slot_tok"][sid] = t_list[base + T_v - 1]
      return _ret_toks(outs, multi=True)
    return _fn

  def _make_b3d(K_m:int):
    def _fn(toks:Tensor, hidx:Tensor, pos:Tensor, bt:Tensor, temps:Tensor, max_pos:int|UOp) -> Tensor:
      t_list = [int(x) for x in toks.numpy().reshape(-1)]
      p_list = [int(x) for x in pos.numpy().reshape(-1)]
      h_list = [int(x) for x in hidx.numpy().reshape(-1)]
      state.setdefault("b3_draft_calls", []).append((K_m, list(t_list), list(p_list), list(h_list)))
      ds = [draft_pred(bi, t_list[(bi + 1) * K_m - 1], p_list[(bi + 1) * K_m - 1], 0) for bi in range(3)]
      return _ret_toks(ds, multi=True)
    return _fn

  def _b3v(toks:Tensor, sids:Tensor, pos:Tensor, bt:Tensor, temps:Tensor, max_pos:int|UOp) -> Tensor:
    t_list = [int(x) for x in toks.numpy().reshape(-1)]
    sl = [int(x) for x in sids.numpy().reshape(-1)]
    p_list = [int(x) for x in pos.numpy().reshape(-1)]
    state.setdefault("b3_verify_calls", []).append((2, list(sl), list(t_list), list(p_list)))
    outs = []
    for bi in range(3):
      sid = sl[bi]
      base = bi * 2
      for j in range(2):
        tk, pj = t_list[base + j], p_list[base + j]
        outs.append(oracle(sid, tk, pj))
        if j < 1: state["slot_snaps"][sid][j] = (pj, tk)
      state["slot_pos"][sid] = p_list[base + 1]
      state["slot_tok"][sid] = t_list[base + 1]
    return _ret_toks(outs, multi=True)

  bmtp = BatchMTPBundle(
    max_draft=max_draft, mtp_slots=mtp_slots,
    draft_jits={k: _make_bd(k) for k in range(1, max_draft + 2)},
    draft_chain_jit=_bdc if max_draft >= 2 else None,
    verify_jits={tv: _make_bv(tv) for tv in range(2, max_draft + 2)},
    tok_dev="CPU",
    draft2_jits={k: _make_bd2(k) for k in range(1, max_draft + 2)} if max_draft >= 2 else None,
    b3_draft_jits=({1: _make_b3d(1), 2: _make_b3d(2)} if mtp_slots >= 3 else None),
    b3_verify_jit=(_b3v if mtp_slots >= 3 else None),
  )
  runner = LLMRunner(
    slot_runners[0].jits, {}, max_context=max_context, recurrent=True,
    mtp=slot_runners[0].mtp, batch_mtp=bmtp, slot_runners=slot_runners,
    static_batch_jits={b: _make_sb(b) for b in range(1, min(n_slots, 4) + 1)},
    page_manager=pm, max_pages=4,
  )
  return runner, state, oracle


class TestBatchedMTPB2(unittest.TestCase):
  def test_batched_snap_kernels_compile_and_zero_spill_gfx900(self):
    """Verifies gdn_conv_qknorm_batch_snap, gdn_gated_delta_batch_snap, and ple_conv_batch_snap lower & compile cleanly with 0 spills on gfx900."""
    with Context(DEV="NULL:HIP:gfx900"):
      dev = Device["NULL:HIP:gfx900"]
      H_k, H_v, D_h, K_c, B, n_slots, mtp_slots, max_snaps = 16, 32, 128, 4, 2, 4, 2, 2
      conv_ch, hist = (2 * H_k + H_v) * D_h, K_c - 1
      for T_ver in (2, 3):
        T_tot = B * T_ver
        conv_st = Tensor.zeros(n_slots, hist, conv_ch).realize()
        conv_sn = Tensor.zeros(mtp_slots, max_snaps, hist, conv_ch).realize()
        qkv = Tensor.zeros(1, T_tot, conv_ch).realize()
        cw = Tensor.zeros(conv_ch, K_c).realize()
        sids = Tensor([0, 1], dtype=dtypes.int32).realize()
        pos = Tensor([5 + j for j in range(T_ver)] + [9 + j for j in range(T_ver)], dtype=dtypes.int32).realize()
        k_cb = QK.gdn_conv_qknorm_batch_snap(H_k, H_v, D_h, K_c, B, T_ver, n_slots, mtp_slots, max_snaps,
                                             qkv_dt=dtypes.float32, w_dt=dtypes.float32)
        qb, kb, vb, _, _ = ops.run_uop(k_cb, (UOp.alloc((1, H_k, T_tot, D_h), dtypes.float32),
                                              UOp.alloc((1, H_k, T_tot, D_h), dtypes.float32),
                                              UOp.alloc((1, H_v, T_tot, D_h), dtypes.float32),
                                              conv_st, conv_sn), qkv, cw, sids, pos)
        rec_st = Tensor.zeros(n_slots, H_v, D_h, D_h).realize()
        rec_sn = Tensor.zeros(mtp_slots, max_snaps, H_v, D_h, D_h).realize()
        beta = Tensor.zeros(1, H_v, T_tot).realize()
        alpha = Tensor.zeros(1, H_v, T_tot, 1).realize()
        k_gb = QK.gdn_gated_delta_batch_snap(H_k, H_v, D_h, D_h, B, T_ver, n_slots, mtp_slots, max_snaps, dpp=False)
        core, _, _ = ops.run_uop(k_gb, (UOp.alloc((1, H_v, T_tot, D_h), dtypes.float32), rec_st, rec_sn),
                                 qb, kb, vb, beta, alpha, sids, pos)
        C_hc, D_p, ple_dil, ple_k = 4, 2048, 3, 3
        ple_hist = (ple_k - 1) * ple_dil
        width = C_hc * D_p
        ple_st = Tensor.zeros(n_slots, ple_hist, width).realize()
        ple_sn = Tensor.zeros(mtp_slots, max_snaps, ple_hist, width).realize()
        nc = Tensor.zeros(1, T_tot, width).realize()
        pcw = Tensor.zeros(width, ple_k).realize()
        k_pb = QK.ple_conv_batch_snap(C_hc, D_p, ple_hist, ple_dil, ple_k, B, T_ver, n_slots, mtp_slots, max_snaps,
                                      nc_dt=dtypes.float32, w_dt=dtypes.float32)
        pconv, _, _ = ops.run_uop(k_pb, (UOp.alloc((1, T_tot, width), dtypes.float32), ple_st, ple_sn),
                                  nc, pcw, sids, pos)
        Tensor.realize(core, pconv, conv_st, conv_sn, rec_st, rec_sn, ple_st, ple_sn)
        self.assertEqual(tuple(core.shape), (1, H_v, T_tot, D_h))
        self.assertEqual(tuple(pconv.shape), (1, T_tot, width))
        for k_uop in (k_cb, k_gb, k_pb):
          p_uop = to_program(k_uop, dev.renderer)
          ksrc = [x.arg for x in p_uop.src if x.op is Ops.SOURCE][0]
          lib = dev.compiler.compile(ksrc)
          scratch = -1
          for sec in elf_loader(lib)[1]:
            if sec.name == ".rodata" and len(sec.content) >= 64:
              _, scratch = struct.unpack_from("<II", sec.content, 0)
              break
          self.assertEqual(scratch, 0)

  def test_independent_per_slot_acceptance_and_rollback(self):
    """Tests (acc_0=1, acc_1=0), (acc_0=0, acc_1=1), (acc_0=2, acc_1=2 -> 0 rollbacks!), and right-aligned K_max catch-up."""
    with Context(DEV="CPU"):
      # Case 1: slot 0 accepts 1, slot 1 accepts 0 at d=1 -> ONLY slot 1 rolls back!
      runner, st, _ = _make_mock_batched_mtp_runner(
        max_draft=2,
        draft_offset_fn=lambda sid, pos, j: 0 if sid == 0 else 1,
      )
      ctrl = _JointAdaptiveMTP(max_draft=2, enabled=True)  # step 0 -> d=1
      res = runner.decode_mtp_batch2_step(
        (0, 1), [10, 20], [3, 5], [[1, 2, 3, 10], [1, 2, 3, 4, 5, 20]],
        ctrl, [0, 0], [[], []], [0.0, 0.0], [0, 0], [1.0, 1.0], [0.0, 0.0],
      )
      assert res is not None
      (toks0, acc0, d0, dep0), (toks1, acc1, d1, dep1) = res
      self.assertEqual((dep0, dep1), (1, 1))
      self.assertEqual((acc0, acc1), (1, 0))
      self.assertEqual(len(toks0), 2)
      self.assertEqual(len(toks1), 1)
      self.assertEqual(st["rollbacks"][0], [])   # slot 0 full accept -> SKIPPED rollback!
      self.assertEqual(st["rollbacks"][1], [0])  # slot 1 rejected -> rolled back to snap 0!

      # Case 2: slot 0 accepts 0, slot 1 accepts 1 at d=1 -> ONLY slot 0 rolls back!
      runner2, st2, _ = _make_mock_batched_mtp_runner(
        max_draft=2,
        draft_offset_fn=lambda sid, pos, j: 1 if sid == 0 else 0,
      )
      ctrl2 = _JointAdaptiveMTP(max_draft=2, enabled=True)
      res2 = runner2.decode_mtp_batch2_step(
        (0, 1), [10, 20], [3, 5], [[1, 2, 3, 10], [1, 2, 3, 4, 5, 20]],
        ctrl2, [0, 0], [[], []], [0.0, 0.0], [0, 0], [1.0, 1.0], [0.0, 0.0],
      )
      assert res2 is not None
      self.assertEqual((res2[0][1], res2[1][1]), (0, 1))
      self.assertEqual(st2["rollbacks"][0], [0])
      self.assertEqual(st2["rollbacks"][1], [])

      # Case 3: Both accept full at d=2 -> 0 rollbacks + fused draft2 used!
      runner3, st3, _ = _make_mock_batched_mtp_runner(max_draft=2, draft_offset_fn=lambda sid, pos, j: 0)
      ctrl3 = _JointAdaptiveMTP(max_draft=2, enabled=False)  # fixed d=2
      res3 = runner3.decode_mtp_batch2_step(
        (0, 1), [10, 20], [4, 7], [[1, 2, 3, 4, 10], [1, 2, 3, 4, 5, 6, 7, 20]],
        ctrl3, [2, 1], [[8, 9], [19]], [0.0, 0.0], [0, 0], [1.0, 1.0], [0.0, 0.0],
      )
      assert res3 is not None
      self.assertEqual((res3[0][1], res3[1][1]), (2, 2))
      self.assertEqual((len(res3[0][0]), len(res3[1][0])), (3, 3))
      self.assertEqual(st3["rollbacks"][0], [])
      self.assertEqual(st3["rollbacks"][1], [])
      self.assertEqual(len(st3["draft2_calls"]), 1)
      self.assertEqual(len(st3["draft_calls"]), 0)
      # Verify right-alignment for K_max=3 (slot 0 k_catch=3, slot 1 k_catch=2 -> 1 leading pad pos=-1 for slot 1!)
      K_m, d_toks, d_pos, d_pos2, d_hidx = st3["draft2_calls"][0]
      self.assertEqual(K_m, 3)
      self.assertEqual(d_toks, [8, 9, 10, 0, 19, 20])
      self.assertEqual(d_pos, [2, 3, 4, -1, 6, 7])
      self.assertEqual(d_pos2, [5, 8])
      self.assertEqual(d_hidx, [0, 1, 2, 0, 3, 4])

  def test_exact_token_and_frontier_parity_vs_non_mtp_and_mixed_sampling(self):
    """Verifies MTP_BATCH2=1 generates byte-identical token streams & req.n frontiers vs MTP_BATCH2=0, including mixed greedy+cands."""
    with Context(DEV="CPU"):
      def _run(batch_mtp_on:int, use_cands:bool, offset_fn):
        runner, st, _ = _make_mock_batched_mtp_runner(max_draft=2, use_cands=use_cands, draft_offset_fn=offset_fn)
        with Context(MTP_BATCH2=batch_mtp_on, MTP_ADAPTIVE=1):
          adapter = RunnerAdapter(runner, ram_cache_bytes=0)
          sched = Scheduler(adapter, prefill_chunk=8, is_end=lambda _: False)
          r0 = SchedulerRequest([1, 2, 3, 4], max_tokens=15, temperature=0.0)
          r1 = SchedulerRequest([5, 6, 7, 8, 9], max_tokens=15, temperature=0.0)
          sched.submit(r0); sched.submit(r1)
          while not (r0.done and r1.done):
            sched.step()
            for r in (r0, r1):
              if not r.done and r.generated:
                self.assertEqual(r.n, len(r.ids) + len(r.generated) - 1)
          self.assertIsNone(r0.error); self.assertIsNone(r1.error)
          return (list(r0.generated), list(r1.generated),
                  list(runner.slot_runners[0]._cached_tokens), list(runner.slot_runners[1]._cached_tokens),
                  adapter.batch_mtp_decode_calls, adapter.batch_decode_calls)

      # Imperfect drafts (frequent partial & zero acceptances!) must STILL match non-MTP token-for-token!
      noisy = lambda sid, pos, j: (1 if ((pos + sid + j) % 3 == 0) else 0)
      for use_cands in (False, True):
        g0_on, g1_on, c0_on, c1_on, bmtp_on, bdec_on = _run(1, use_cands, noisy)
        g0_off, g1_off, c0_off, c1_off, bmtp_off, bdec_off = _run(0, use_cands, noisy)
        self.assertEqual(g0_on, g0_off)
        self.assertEqual(g1_on, g1_off)
        self.assertEqual(c0_on, c0_off)
        self.assertEqual(c1_on, c1_off)
        self.assertGreater(bmtp_on, 0)
        self.assertEqual(bmtp_off, 0)
        self.assertGreater(bdec_off, 0)

      # Mixed greedy (r0 temp=0.0) + sampling (r1 temp=0.7) with topk cands runs cleanly through draft_jits + draft_chain_jit!
      runner_m, st_m, _ = _make_mock_batched_mtp_runner(max_draft=2, use_cands=True)
      with Context(MTP_BATCH2=1, MTP_ADAPTIVE=0):
        adapter_m = RunnerAdapter(runner_m, ram_cache_bytes=0)
        sched_m = Scheduler(adapter_m, prefill_chunk=8, is_end=lambda _: False)
        r0 = SchedulerRequest([1, 2, 3], max_tokens=8, temperature=0.0)
        r1 = SchedulerRequest([4, 5, 6], max_tokens=8, temperature=0.7, top_p=0.9)
        sched_m.submit(r0); sched_m.submit(r1)
        while not (r0.done and r1.done):
          sched_m.step()
        self.assertEqual(len(r0.generated), 8)
        self.assertEqual(len(r1.generated), 8)
        self.assertGreater(adapter_m.batch_mtp_decode_calls, 0)
        self.assertGreater(len(st_m["draft_calls"]), 0)
        self.assertEqual(len(st_m["draft2_calls"]), 0)  # mixed sampling uses topk cands path, not greedy draft2!

  def test_seamless_b1_slot0_to_b2_batched_to_b1_slot1_mtp(self):
    """Verifies B=1 (slot 0 MTP) -> B=2 (batched MTP) -> B=1 (slot 1 MTP!) with 0 single non-MTP fallbacks and exact parity."""
    with Context(DEV="CPU"):
      # Reference single-request outputs
      ref_runner, _, _ = _make_mock_batched_mtp_runner(max_draft=2)
      with Context(MTP_BATCH2=0):
        ref_a = RunnerAdapter(ref_runner, ram_cache_bytes=0)
        ref_s = Scheduler(ref_a, prefill_chunk=8, is_end=lambda _: False)
        rr0 = SchedulerRequest([1, 2, 3, 4], max_tokens=12, temperature=0.0)
        ref_s.submit(rr0)
        while not rr0.done: ref_s.step()
        rr1 = SchedulerRequest([20, 21, 22, 23], max_tokens=20, temperature=0.0)
        ref_s.submit(rr1)
        while not rr1.done: ref_s.step()
        exp0, exp1 = list(rr0.generated), list(rr1.generated)

      runner, st, _ = _make_mock_batched_mtp_runner(max_draft=2, draft_offset_fn=lambda sid, pos, j: (1 if (pos % 4 == 0 and j == 1) else 0))
      with Context(MTP_BATCH2=1, MTP_ADAPTIVE=1):
        adapter = RunnerAdapter(runner, ram_cache_bytes=0)
        sched = Scheduler(adapter, prefill_chunk=8, is_end=lambda _: False)
        r0 = SchedulerRequest([1, 2, 3, 4], max_tokens=12, temperature=0.0)
        sched.submit(r0)
        # Phase 1: B=1 MTP on slot 0
        for _ in range(3): sched.step()
        self.assertGreater(len(st["b1_mtp_calls"][0]), 0)
        self.assertEqual(adapter.batch_mtp_decode_calls, 0)
        # Phase 2: r1 arrives -> attaches to slot 1 -> B=2 batched MTP!
        r1 = SchedulerRequest([20, 21, 22, 23], max_tokens=20, temperature=0.0)
        sched.submit(r1)
        while not r0.done:
          sched.step()
        self.assertGreater(adapter.batch_mtp_decode_calls, 0)
        self.assertGreater(len(st["syncs"][0]), 0)  # slot 0 synced on exit!
        # Phase 3: r0 finished -> r1 continues ALONE on slot 1 via B=1 MTP!
        b1_s1_before = len(st["b1_mtp_calls"][1])
        while not r1.done:
          sched.step()
        self.assertGreater(len(st["b1_mtp_calls"][1]), b1_s1_before)
        self.assertEqual(adapter.single_decode_calls, 0)
        self.assertEqual(adapter.batch_decode_calls, 0)
        self.assertEqual(list(r0.generated), exp0)
        self.assertEqual(list(r1.generated), exp1)

  def test_joint_adaptive_mtp_controller(self):
    """Tests _JointAdaptiveMTP calibration, d=1->d=2 upgrade, d=2->d=1 drop, re-probe, d=0 disable, and reset_pair."""
    ctrl = _JointAdaptiveMTP(max_draft=2, enabled=True, probe_interval=4, default_ratio=1.24, drop_p1_thresh=0.25, min_drop_steps=6)
    self.assertEqual(ctrl.next_depth(), 1)  # step 0 calibration
    ctrl.update(1, (1, 1), dt=0.026)
    ctrl.update(1, (1, 1), dt=0.026)
    self.assertEqual(ctrl.next_depth(), 2)  # high p1 -> upgrades to d=2
    # Low p2 -> drops back to d=1
    for _ in range(6):
      ctrl.update(2, (1, 1), dt=0.033)
    self.assertEqual(ctrl.cur_depth, 1)
    self.assertAlmostEqual(ctrl.ratio, 0.033 / 0.026, places=2)
    # Re-probes d=2 after probe_interval when max_gain > 1 + hyst
    probed = any(ctrl.next_depth() == 2 for _ in range(6))
    self.assertTrue(probed)
    # Sustained zero acceptance -> drops to d=0 (disabled)
    for _ in range(10):
      ctrl.update(1, (0, 0), dt=0.026)
    self.assertTrue(ctrl.disabled)
    self.assertEqual(ctrl.next_depth(), 0)
    # reset_pair restores d=1 & acceptance EMAs while preserving calibrated hardware timings ema_t1, ema_t2
    t1_saved, t2_saved = ctrl.ema_t1, ctrl.ema_t2
    ctrl.reset_pair()
    self.assertFalse(ctrl.disabled)
    self.assertEqual(ctrl.next_depth(), 1)
    self.assertEqual((ctrl.ema_t1, ctrl.ema_t2), (t1_saved, t2_saved))

  def test_qwen4_pipeline_batched_mtp_null_gfx900_and_zero_spills(self):
    """End-to-end Qwen4 n_slots=4 paged-KV MTP=2 build + warmup + B=2 d=1(T=4)/d=2(T=6) + slot 1 B=1 MTP + 0-spill ELF verification."""
    from test.null.test_llm_parallel import _make_full_gfx900_qwen4_entries
    with Context(DEV="NULL:HIP:gfx900", SLOP=2, KV_Q8=1, TOPK_SAMPLE=1), patch("tinygrad.llm.ops.amd_target", return_value=(9, 0, 0)):
      D, C_hc, R_hc, H, H_kv, D_h, V, ctx = 2048, 4, 256, 16, 2, 256, 4096, 2048
      H_e, H_sh, E, I_h, I_d = 512, 512, 16, 4, 128
      kv, entries, ple_entry = _make_full_gfx900_qwen4_entries(lambda _: "NULL", ctx=ctx, V=V)
      kv["qwen4exp.block_count"] = 3
      kv["qwen4exp.nextn_predict_layers"] = 1
      def add_q8(name, shape):
        entries[name] = (Tensor.empty((prod(shape) // 32) * 34, dtype=dtypes.uint8, device="NULL").realize(), shape, 8)
      def add_q6k(name, shape):
        entries[name] = (Tensor.empty((prod(shape) // 256) * 210, dtype=dtypes.uint8, device="NULL").realize(), shape, 14)
      def add_f(name, shape, bf16=False):
        entries[name] = (Tensor.empty(prod(shape) * (2 if bf16 else 4), dtype=dtypes.uint8, device="NULL").realize(), shape, 30 if bf16 else 0)
      p = "blk.2."
      add_f(p + "nextn.enorm.weight", (D,))
      add_f(p + "nextn.hnorm.weight", (C_hc * D,))
      add_q8(p + "nextn.eh_proj.weight", (D, 2 * D))
      add_f(p + "nextn.hc_head_norm.weight", (C_hc * D,))
      add_q8(p + "nextn.hc_head_down.weight", (R_hc, C_hc * D))
      add_q8(p + "nextn.hc_head_up.weight", (C_hc * D, R_hc))
      add_f(p + "hc_attn_norm.weight", (C_hc * D,))
      add_q8(p + "hc_attn_down_inject.weight", (R_hc + C_hc, C_hc * D))
      add_q8(p + "hc_attn_up.weight", (C_hc * D, R_hc))
      add_f(p + "hc_ffn_norm.weight", (C_hc * D,))
      add_q8(p + "hc_ffn_down_inject.weight", (R_hc + C_hc, C_hc * D))
      add_q8(p + "hc_ffn_up.weight", (C_hc * D, R_hc))
      add_q8(p + "attn_q.weight", (H * 2 * D_h, D))
      add_q8(p + "attn_k.weight", (H_kv * D_h, D))
      add_q8(p + "attn_v.weight", (H_kv * D_h, D))
      add_q8(p + "attn_output.weight", (D, H * D_h))
      for k in ("attn_q_norm", "attn_k_norm"): add_f(p + k + ".weight", (D_h,))
      add_f(p + "indexer.q_proj.weight", (I_h * I_d, D), bf16=True)
      add_f(p + "indexer.k_proj.weight", (I_d, D), bf16=True)
      for k in ("indexer.q_norm", "indexer.k_norm"): add_f(p + k + ".weight", (I_d,))
      add_f(p + "ffn_gate_inp.weight", (E, D))
      add_q6k(p + "ffn_gate_exps.weight", (E, H_e, D))
      add_q6k(p + "ffn_up_exps.weight", (E, H_e, D))
      add_q6k(p + "ffn_down_exps.weight", (E, D, H_e))
      add_q8(p + "ffn_gate_shexp.weight", (H_sh, D))
      add_q8(p + "ffn_up_shexp.weight", (H_sh, D))
      add_q8(p + "ffn_down_shexp.weight", (D, H_sh))
      add_f(p + "ffn_gate_inp_shexp.weight", (D,))
      weights = {k: ggml_data_to_tensor(d.flatten(), prod(sh), typ).reshape(sh) for k, (d, sh, typ) in entries.items()}
      runner = qwen4_mod.build(kv, weights, max_context=ctx, chunk_sizes=(64,), ple_entry=ple_entry, mtp=2, n_slots=4)
      self.assertEqual(runner.n_slots, 4)
      for s_i in range(4):
        self.assertIsNotNone(runner.slot_runners[s_i].mtp)
      self.assertIsNotNone(runner.batch_mtp)
      self.assertEqual(runner.batch_mtp.mtp_slots, 4)
      self.assertEqual(sorted(runner.batch_mtp.verify_jits.keys()), [2, 3])
      self.assertEqual(sorted(runner.batch_mtp.draft_jits.keys()), [1, 2, 3])
      self.assertEqual(sorted(runner.batch_mtp.draft2_jits.keys()), [1, 2, 3])
      # kv_cache_specs excludes blk.40 (mtp_blk) -> 1 QSA layer * 4 (kv, kvs, kg, kp) = 4 specs
      self.assertEqual(len(runner.slot_runners[0]._kv_cache_specs), 4)

      # Exercise B=2 batched MTP d=1 (T=4) and d=2 (T=6) on NULL:HIP:gfx900 and verify T=6 + bsnap kernels fire!
      ctrl_d1 = _JointAdaptiveMTP(max_draft=2, enabled=True)   # step 0 -> d=1 (T=4)
      ctrl_d2 = _JointAdaptiveMTP(max_draft=2, enabled=False)  # fixed d=2 (T=6)
      buf = io.StringIO()
      with Context(DEBUG=2), redirect_stdout(buf):
        res1 = runner.decode_mtp_batch2_step((0, 1), [1, 2], [4, 7], [[0]*5, [0]*8], ctrl_d1, [0, 0], [[], []],
                                             [0.0, 0.0], [0, 0], [1.0, 1.0], [0.0, 0.0])
        res2 = runner.decode_mtp_batch2_step((0, 1), [3, 4], [6, 9], [[0]*7, [0]*10], ctrl_d2, [1, 0], [[5], []],
                                             [0.0, 0.0], [0, 0], [1.0, 1.0], [0.0, 0.0])
      log = buf.getvalue()
      self.assertIsNotNone(res1)
      self.assertIsNotNone(res2)
      for req_k in ("gfx900_q8_qkvg_ba_t6", "gfx900_hc_up_mix_q8_t6", "gfx900_moe_dual_swiglu_q14_t6",
                    "gfx900_moe_down_fused_q14_t6", "qwen4_gdn_conv_bsnap_b2_t3", "qwen4_gdn_bsnap_b2_t3",
                    "qwen4_ple_conv_bsnap_b2_t3"):
        self.assertIn(req_k, log, f"missing B=2 d=2 kernel {req_k}")

      # Exercise non-(0,1) B=2 pairs (1,3) and (2,3) and slot 3 B=1 MTP directly!
      res3 = runner.decode_mtp_batch2_step((1, 3), [3, 4], [6, 9], [[0]*7, [0]*10], ctrl_d2, [0, 0], [[], []],
                                           [0.0, 0.0], [0, 0], [1.0, 1.0], [0.0, 0.0])
      self.assertIsNotNone(res3)
      s3_res = runner.slot_runners[3].decode_mtp_step(5, 10, [0]*11, _AdaptiveMTP(max_draft=2, enabled=True), 0, [], temperature=0.0)
      self.assertGreaterEqual(len(s3_res[0]), 1)
      # Verify warmup() captures slot 0, clones MTP JITs to all slots 1..3, warms batch_mtp (d=1 & d=2), and prelinks cleanly!
      runner.warmup(1)
      for s_i in range(1, 4):
        self.assertIsNotNone(runner.slot_runners[s_i].mtp.verify_jits[2].captured)
        self.assertIsNotNone(runner.slot_runners[s_i].mtp.verify_jits[3].captured)
      self.assertIsNotNone(runner.batch_mtp.verify_jits[2].captured)
      self.assertIsNotNone(runner.batch_mtp.verify_jits[3].captured)
      self.assertIsNotNone(runner.batch_mtp.draft2_jits[1].captured)

      # Verify --export / --jit roundtrip preserves mtp_slots=4 (cloned slots 1..3 MTP) and batch_mtp JITs on any pair!
      import tempfile
      from tinygrad.llm.cli import export_llm_jit, load_llm_jit
      with tempfile.TemporaryDirectory() as td:
        fn = f"{td}/qwen4_bmtp.jit"
        export_llm_jit(runner, fn, weights, arch="qwen4exp", pipe_splits=())
        loaded = load_llm_jit(fn, kv, entries, weights)[0]
        for s_i in range(4):
          self.assertIsNotNone(loaded.slot_runners[s_i].mtp)
        self.assertIsNotNone(loaded.batch_mtp)
        self.assertEqual(loaded.batch_mtp.mtp_slots, 4)
        self.assertIsNot(loaded.slot_runners[0].mtp.verify_jits[2], loaded.slot_runners[3].mtp.verify_jits[2])
        self.assertIsNotNone(loaded.decode_mtp_batch2_step((2, 3), [1, 2], [4, 7], [[0]*5, [0]*8],
                                                           _JointAdaptiveMTP(max_draft=2, enabled=False),
                                                           [0, 0], [[], []], [0.0, 0.0], [0, 0], [1.0, 1.0], [0.0, 0.0]))

      # Verify 0 B spills on gfx900 ELF for all T_pad=6 and batched-snap kernels!
      dev = Device["NULL:HIP:gfx900"]
      for name, uop in [
        ("q8_lds_gemv_t6", K.gfx900_q8_lds_gemv(2048, 2048, 2048*64*34, T_pad=6)),
        ("q8_qkvg_ba_t6", K.gfx900_q8_qkvg_ba(8192, 32, 2048, 8192*64*34, 64*64*34, T_pad=6)),
        ("moe_dual_swiglu_t6", K.gfx900_moe_dual_swiglu(128, 8, 512, 2048, 14, 128*512*8*210, T_pad=6, soa=True)),
        ("moe_down_fused_t3", K.gfx900_moe_down_fused(128, 8, 2048, 512, 128*2048*2*210, 14, T_pad=3, soa=True)),
        ("moe_down_fused_t6", K.gfx900_moe_down_fused(128, 8, 2048, 512, 128*2048*2*210, 14, T_pad=6, soa=True)),
        ("hc_up_mix_q8_t6", QK.gfx900_hc_up_mix_q8(4, 2048, 256, 260, 8192*8*34, di_dt=dtypes.float32, xn_dt=dtypes.float32, T_pad=6, ultra=True)),
        ("qsa_flash_decode_q8_t6", QK.gfx900_qsa_flash_decode_q8(2, 8, 256, 262144, 16, 128, 16384, 16, T_pad=6, paged=True, batched=True)),
        ("gdn_conv_bsnap_t3", QK.gdn_conv_qknorm_batch_snap(16, 32, 128, 4, 2, 3, 4, 2, 2, qkv_dt=dtypes.float32, w_dt=dtypes.float32)),
        ("gdn_bsnap_t3", QK.gdn_gated_delta_batch_snap(16, 32, 128, 128, 2, 3, 4, 2, 2, dpp=False)),
        ("ple_bsnap_t3", QK.ple_conv_batch_snap(4, 2048, 6, 3, 3, 2, 3, 4, 2, 2, nc_dt=dtypes.float32, w_dt=dtypes.float32)),
      ]:
        p_uop = to_program(uop, dev.renderer)
        src = [x.arg for x in p_uop.src if x.op is Ops.SOURCE][0]
        lib = dev.compiler.compile(src)
        scratch = -1
        for sec in elf_loader(lib)[1]:
          if sec.name == ".rodata" and len(sec.content) >= 64:
            _, scratch = struct.unpack_from("<II", sec.content, 0)
            break
        self.assertEqual(scratch, 0, f"{name} spilled {scratch}B to scratch!")

  def test_pure_uop_kernels_and_stdlib_only_llm_modules(self):
    """Ensures slopkernels kernel files stay pure UOp (zero getenv) and stdlib-only llm modules have zero numpy imports."""
    for kf in ("slopkernels/models/kernels.py", "slopkernels/models/qwen4/kernels.py"):
      tree = ast.parse(pathlib.Path(kf).read_text())
      for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == "getenv":
          self.fail(f"{kf} must stay pure UOp with zero getenv")
    for mod in ("kv_pool.py", "serve.py", "cli.py", "scheduler.py", "gguf.py", "lora.py"):
      tree = ast.parse(pathlib.Path("tinygrad/llm", mod).read_text())
      for node in ast.walk(tree):
        if isinstance(node, ast.Import):
          for alias in node.names: self.assertNotEqual(alias.name.split(".")[0], "numpy", mod)
        elif isinstance(node, ast.ImportFrom) and node.module:
          self.assertNotEqual(node.module.split(".")[0], "numpy", mod)


  def test_gfx900_moe_dedup_wave64_isa_and_sim(self):
    """Regression test for gfx900 M>32 (T_pad=6) MoE expert dedup: must NOT use _tg_bpermute_w32 (which corrupts lanes 32..63 = slot 1!)."""
    import io, struct
    from contextlib import redirect_stdout
    from tinygrad import Device
    from tinygrad.uop.ops import Ops
    from tinygrad.engine.realize import to_program
    from tinygrad.runtime.support.elf import elf_loader
    from slopkernels.models import kernels as K

    dev = Device["NULL:HIP:gfx900"]
    for soa in (True, False):
      uop = K.gfx900_moe_dual_swiglu(128, 8, 512, 2048, 14, 128 * 512 * 8 * 210, T_pad=6, soa=soa)
      p_uop = to_program(uop, dev.renderer)
      csrc = [x.arg for x in p_uop.src if x.op is Ops.SOURCE][0]
      # Verify M=48 dedup uses v_readlane_b32 + raw inline-asm ds_bpermute_b32 (not macro-wrapped __builtin_amdgcn_ds_bpermute)
      self.assertIn("__builtin_amdgcn_readlane(_ei_v, _j)", csrc)
      self.assertIn('"ds_bpermute_b32 %0, %3, %4', csrc)
      lib = dev.compiler.compile(csrc)
      scratch = -1
      for sec in elf_loader(lib)[1]:
        if sec.name == ".rodata" and len(sec.content) >= 64:
          _, scratch = struct.unpack_from("<II", sec.content, 0)
          break
      self.assertEqual(scratch, 0, f"gfx900_moe_dual_swiglu T=6 soa={soa} spilled {scratch}B")
      buf = io.StringIO()
      with redirect_stdout(buf): dev.compiler.disassemble(lib)
      dis = buf.getvalue()
      self.assertEqual(dis.count("v_mbcnt_lo_u32_b32"), 0, "unexpected _tg_bpermute_w32 mbcnt in M=48 dedup")
      self.assertGreaterEqual(dis.count("v_readlane_b32"), 48)
      raw_bp = [ln for ln in dis.splitlines() if "ds_bpermute_b32" in ln and "offset:128" not in ln]
      self.assertEqual(len(raw_bp), 3, f"expected 3 unmasked Wave64 ds_bpermute_b32 instructions, got {len(raw_bp)}")

    # Exact 64-lane Wave64 algorithmic parity simulation for M=48 (including _n_uniq > 32, shared slot0/slot1 experts, expert 0, & invalid EP slots)
    rng = np.random.default_rng(123)
    for case in (
      list(range(48)),                                            # 48 unique experts (_n_uniq=48 > 32!)
      [0, 1, 2, 3, 4, 5, 6, 7] * 6,                               # full sharing across slot 0 (0..23) & slot 1 (24..47)
      [0] * 8 + [-1] * 8 + [0, 5, 10, 15, 20, 25, 30, 35] + list(range(30, 54)),  # expert 0 + invalid EP slots + cross-half-wave duplicates
      rng.integers(0, 64, size=48).tolist(),
      rng.integers(-4, 132, size=48).tolist(),                    # out-of-range EP experts mixed with valid
    ):
      M, num_experts = 48, 128
      ei = [case[l] if l < M else -1 for l in range(64)]
      ok_e = [0 <= ei[l] < num_experts for l in range(64)]
      ei_v = [ei[l] if ok_e[l] else -1 for l in range(64)]
      match = [0] * 64
      for l in range(64):
        for j in range(M):
          if ok_e[l] and ei_v[j] == ei_v[l]: match[l] |= (1 << j)
      is_first = [ok_e[l] and ((match[l] & ((1 << l) - 1)) == 0) for l in range(64)]
      fmask = sum((1 << l) for l in range(64) if is_first[l])
      zmask = sum((1 << l) for l in range(64) if (l < M and not ok_e[l]))
      n_uniq = fmask.bit_count()
      pos = []
      for l in range(64):
        fm, rem, p_i = fmask, l, 0
        c = (fm & 0xffffffff).bit_count()
        if rem >= c: rem -= c; p_i += 32; fm >>= 32
        fm32 = fm & 0xffffffff
        for sh, msk in ((16, 0xffff), (8, 0xff), (4, 0xf), (2, 0x3)):
          c = (fm32 & msk).bit_count()
          if rem >= c: rem -= c; p_i += sh; fm32 >>= sh
        if rem >= (fm32 & 1): p_i += 1
        pos.append(p_i)
      my_uexp = [ei_v[pos[l]] for l in range(64)]
      my_umask = [match[pos[l]] for l in range(64)]
      # Reconstruct slot -> expert mapping from dedup table and verify 100% parity on ALL 48 slots (slot 0 AND slot 1!)
      recon = [-999] * M
      for u in range(n_uniq):
        ue, um = my_uexp[u], my_umask[u]
        for slot in range(M):
          if (um >> slot) & 1:
            self.assertEqual(recon[slot], -999, f"duplicate write to slot {slot}")
            recon[slot] = ue
      for slot in range(M):
        if (zmask >> slot) & 1:
          self.assertEqual(recon[slot], -999)
          recon[slot] = -1
      expected = [case[s] if 0 <= case[s] < num_experts else -1 for s in range(M)]
      self.assertEqual(recon, expected)

  def test_slot1_rollback_buffers_and_batch_snap_strides_multigpu(self):
    """Verifies multi-GPU pipeline slot-1 cloned rollback/sync/MTP JITs have 0 leaked slot-0 buffers & exact slot-1 byte offsets."""
    from test.null.test_llm_parallel import _make_full_gfx900_qwen4_entries
    from tinygrad.uop.ops import Ops
    from tinygrad.engine.realize import to_program
    from slopkernels.models.qwen4 import kernels as QK
    with Context(DEV="NULL:HIP:gfx900", SLOP=2, KV_Q8=1, TOPK_SAMPLE=1), patch("tinygrad.llm.ops.amd_target", return_value=(9, 0, 0)):
      D, C_hc, R_hc, H, H_kv, D_h, V, ctx = 2048, 4, 256, 16, 2, 256, 4096, 2048
      H_e, H_sh, E, I_h, I_d = 512, 512, 16, 4, 128
      def dev_fn(name:str):
        if name.startswith("blk.0.") or name == "token_embd.weight": return "NULL:0"
        return "NULL:1"
      kv, entries, ple_entry = _make_full_gfx900_qwen4_entries(dev_fn, ctx=ctx, V=V)
      kv["qwen4exp.block_count"] = 3
      kv["qwen4exp.nextn_predict_layers"] = 1
      def add_q8(name, shape): entries[name] = (Tensor.empty((prod(shape) // 32) * 34, dtype=dtypes.uint8, device="NULL:1").realize(), shape, 8)
      def add_q6k(name, shape): entries[name] = (Tensor.empty((prod(shape) // 256) * 210, dtype=dtypes.uint8, device="NULL:1").realize(), shape, 14)
      def add_f(name, shape, bf16=False):
        entries[name] = (Tensor.empty(prod(shape) * (2 if bf16 else 4), dtype=dtypes.uint8, device="NULL:1").realize(), shape, 30 if bf16 else 0)
      p = "blk.2."
      for k, sh in [("nextn.enorm.weight",(D,)),("nextn.hnorm.weight",(C_hc*D,)),("nextn.hc_head_norm.weight",(C_hc*D,)),
                    ("hc_attn_norm.weight",(C_hc*D,)),("hc_ffn_norm.weight",(C_hc*D,)),
                    ("attn_q_norm.weight",(D_h,)),("attn_k_norm.weight",(D_h,)),
                    ("indexer.q_norm.weight",(I_d,)),("indexer.k_norm.weight",(I_d,)),
                    ("ffn_gate_inp.weight",(E,D)),("ffn_gate_inp_shexp.weight",(D,))]: add_f(p + k, sh)
      for k, sh in [("indexer.q_proj.weight",(I_h*I_d,D)),("indexer.k_proj.weight",(I_d,D))]: add_f(p + k, sh, bf16=True)
      for k, sh in [("nextn.eh_proj.weight",(D,2*D)),("nextn.hc_head_down.weight",(R_hc,C_hc*D)),("nextn.hc_head_up.weight",(C_hc*D,R_hc)),
                    ("hc_attn_down_inject.weight",(R_hc+C_hc,C_hc*D)),("hc_attn_up.weight",(C_hc*D,R_hc)),
                    ("hc_ffn_down_inject.weight",(R_hc+C_hc,C_hc*D)),("hc_ffn_up.weight",(C_hc*D,R_hc)),
                    ("attn_q.weight",(H*2*D_h,D)),("attn_k.weight",(H_kv*D_h,D)),("attn_v.weight",(H_kv*D_h,D)),
                    ("attn_output.weight",(D,H*D_h)),("ffn_gate_shexp.weight",(H_sh,D)),("ffn_up_shexp.weight",(H_sh,D)),
                    ("ffn_down_shexp.weight",(D,H_sh))]: add_q8(p + k, sh)
      for k, sh in [("ffn_gate_exps.weight",(E,H_e,D)),("ffn_up_exps.weight",(E,H_e,D)),("ffn_down_exps.weight",(E,D,H_e))]: add_q6k(p + k, sh)
      weights = {k: ggml_data_to_tensor(d.flatten(), prod(sh), typ).reshape(sh) for k, (d, sh, typ) in entries.items()}
      runner = qwen4_mod.build(kv, weights, max_context=ctx, chunk_sizes=(64,), ple_entry=ple_entry, mtp=2, n_slots=4)
      runner.warmup(1)

      sr0, sr1 = runner.slot_runners[0], runner.slot_runners[1]
      s0_priv = {a.uop.storage_base.buffer for a, b in zip(sr0._cache_tensors, sr1._cache_tensors)
                 if a.uop.storage_base.buffer is not b.uop.storage_base.buffer}
      self.assertGreater(len(s0_priv), 0)
      for name, j in [("rb0", sr1.mtp.rollback_jits[0]), ("rb1", sr1.mtp.rollback_jits[1]),
                      ("sp0", sr1.mtp.sync_pending_jits[0]), ("sp1", sr1.mtp.sync_pending_jits[1]),
                      ("ver2", sr1.mtp.verify_jits[2]), ("ver3", sr1.mtp.verify_jits[3]),
                      ("d1", sr1.mtp.draft_jits[1]), ("d2", sr1.mtp.draft2_jits[1]),
                      ("step1", sr1.jits[1]), ("step64", sr1.jits[64])]:
        leaked = [b.buffer for b in j.captured.src[2].src if b.op is Ops.BUFFER and b.buffer in s0_priv]
        self.assertEqual(len(leaked), 0, f"slot 1 {name} leaked slot 0 buffer(s): {leaked}")
      # Confirm exact slot-1 view offsets == 1 * nbytes (matching stacked *_all[1] stride!)
      for s_rb in (0, 1):
        h0, h1 = sr0.mtp.rollback_jits[s_rb].captured.src[2].src, sr1.mtp.rollback_jits[s_rb].captured.src[2].src
        self.assertEqual(len(h0), len(h1))
        for b0, b1 in zip(h0, h1):
          self.assertEqual(getattr(b0.buffer, "offset", 0), 0)
          self.assertEqual(getattr(b1.buffer, "offset", 0), b1.buffer.nbytes)
          self.assertIs(getattr(b0.buffer, "base", b0.buffer), getattr(b1.buffer, "base", b1.buffer))
      # Confirm batch_snap kernels emit exact slot-1 strides (49152 floats for conv_snap, 1<<20 floats for rec_snap, 98304 floats for ple_snap)
      dev = Device["NULL:HIP:gfx900"]
      conv_src = [x.arg for x in to_program(QK.gdn_conv_qknorm_batch_snap(16, 32, 128, 4, 2, 3, 4, 2, 2, qkv_dt=dtypes.float32, w_dt=dtypes.float32, qkv_stride=12288), dev.renderer).src if x.op is Ops.SOURCE][0]
      rec_src = [x.arg for x in to_program(QK.gdn_gated_delta_batch_snap(16, 32, 128, 128, 2, 3, 4, 2, 2, dpp=False), dev.renderer).src if x.op is Ops.SOURCE][0]
      ple_src = [x.arg for x in to_program(QK.ple_conv_batch_snap(4, 2048, 6, 3, 3, 2, 3, 4, 2, 2, nc_dt=dtypes.float32, w_dt=dtypes.float32), dev.renderer).src if x.op is Ops.SOURCE][0]
      self.assertIn("*49152", conv_src)
      self.assertIn("*24576", conv_src)
      self.assertIn("<<20l", rec_src)
      self.assertIn("<<19l", rec_src)
      self.assertIn("*98304", ple_src)
      self.assertIn("*49152", ple_src)


  def test_batch_mtp_draft_vocab_cjk_fallback_and_stochastic_draft2(self):
    """Verifies eff_draft_vocab, CJK _DraftVocabWindow full-vocab fallback, temp>0 fused draft2, and slot-1 _clone_mtp_bundle."""
    from tinygrad.llm.runner import _DraftVocabWindow
    from test.null.test_llm_parallel import _make_full_gfx900_qwen4_entries
    from slopkernels.models import qwen4 as qwen4_mod
    import tempfile
    from tinygrad.llm.cli import export_llm_jit, load_llm_jit

    # 1. Mock runner unit test: CJK fallback switches to draft2_full_jits when EITHER slot triggers use_full, AND stochastic draft2 works!
    calls = {"fast": 0, "full": 0}
    runner = _make_mock_batched_mtp_runner(vocab=64, max_draft=2)[0]
    bmtp = runner.batch_mtp
    assert bmtp is not None
    orig_d2 = bmtp.draft2_jits[1]
    def _wrap_fast(*a): calls["fast"] += 1; return orig_d2(*a)
    def _wrap_full(*a): calls["full"] += 1; return orig_d2(*a)
    bmtp.draft2_jits = {k: _wrap_fast for k in bmtp.draft2_jits}
    bmtp.draft_full_jits = dict(bmtp.draft_jits)
    bmtp.draft_chain_full_jit = bmtp.draft_chain_jit
    bmtp.draft2_full_jits = {k: _wrap_full for k in bmtp.draft2_jits}
    bmtp.draft_vocab = 32
    bmtp.draft2_stochastic = True
    vw0, vw1 = _DraftVocabWindow(32), _DraftVocabWindow(32)
    ctrl = _JointAdaptiveMTP(max_draft=2, enabled=False)
    # Normal ASCII (all < 32) -> uses fast sliced vocab
    runner.decode_mtp_batch2_step((0, 1), [1, 2], [4, 4], [[0]*5, [0]*5], ctrl, [0, 0], [[], []],
                                  [0.6, 0.6], [0, 0], [1.0, 1.0], [0.0, 0.0], vocab_wins=[vw0, vw1])
    self.assertEqual(calls["fast"], 1)
    self.assertEqual(calls["full"], 0)
    # Slot 1 sees CJK high token IDs (>= 32) -> switches BOTH slots to full-vocab fallback!
    vw1.observe([40, 41, 42, 43])
    self.assertTrue(vw1.use_full)
    runner.decode_mtp_batch2_step((0, 1), [1, 2], [4, 4], [[0]*5, [0]*5], ctrl, [0, 0], [[], []],
                                  [0.0, 0.6], [0, 0], [1.0, 1.0], [0.0, 0.0], vocab_wins=[vw0, vw1])
    self.assertEqual(calls["full"], 1)
    self.assertGreaterEqual(runner.mtp_stats["full_vocab_steps"], 1)

    # 2. Full Qwen4 NULL:HIP:gfx900 build with MTP_DRAFT_VOCAB=2048 -> verifies eff_draft_vocab, draft_full_jits, temp>0 draft2, & export/load!
    with Context(DEV="NULL:HIP:gfx900", SLOP=2, KV_Q8=1, TOPK_SAMPLE=1, MTP_DRAFT_VOCAB=2048), patch("tinygrad.llm.ops.amd_target", return_value=(9, 0, 0)):
      D, C_hc, R_hc, H, H_kv, D_h, V, ctx = 2048, 4, 256, 16, 2, 256, 4096, 2048
      H_e, H_sh, E, I_h, I_d = 512, 512, 16, 4, 128
      kv, entries, ple_entry = _make_full_gfx900_qwen4_entries(lambda _: "NULL", ctx=ctx, V=V)
      kv["qwen4exp.block_count"] = 3
      kv["qwen4exp.nextn_predict_layers"] = 1
      def add_q8(name, shape): entries[name] = (Tensor.empty((prod(shape) // 32) * 34, dtype=dtypes.uint8, device="NULL").realize(), shape, 8)
      def add_q6k(name, shape): entries[name] = (Tensor.empty((prod(shape) // 256) * 210, dtype=dtypes.uint8, device="NULL").realize(), shape, 14)
      def add_f(name, shape, bf16=False):
        entries[name] = (Tensor.empty(prod(shape) * (2 if bf16 else 4), dtype=dtypes.uint8, device="NULL").realize(), shape, 30 if bf16 else 0)
      p_m = "blk.2."
      for k, sh in [("nextn.enorm.weight",(D,)),("nextn.hnorm.weight",(C_hc*D,)),("nextn.hc_head_norm.weight",(C_hc*D,)),
                    ("hc_attn_norm.weight",(C_hc*D,)),("hc_ffn_norm.weight",(C_hc*D,)),
                    ("attn_q_norm.weight",(D_h,)),("attn_k_norm.weight",(D_h,)),
                    ("indexer.q_norm.weight",(I_d,)),("indexer.k_norm.weight",(I_d,)),
                    ("ffn_gate_inp.weight",(E,D)),("ffn_gate_inp_shexp.weight",(D,))]: add_f(p_m + k, sh)
      for k, sh in [("indexer.q_proj.weight",(I_h*I_d,D)),("indexer.k_proj.weight",(I_d,D))]: add_f(p_m + k, sh, bf16=True)
      for k, sh in [("nextn.eh_proj.weight",(D,2*D)),("nextn.hc_head_down.weight",(R_hc,C_hc*D)),("nextn.hc_head_up.weight",(C_hc*D,R_hc)),
                    ("hc_attn_down_inject.weight",(R_hc+C_hc,C_hc*D)),("hc_attn_up.weight",(C_hc*D,R_hc)),
                    ("hc_ffn_down_inject.weight",(R_hc+C_hc,C_hc*D)),("hc_ffn_up.weight",(C_hc*D,R_hc)),
                    ("attn_q.weight",(H*2*D_h,D)),("attn_k.weight",(H_kv*D_h,D)),("attn_v.weight",(H_kv*D_h,D)),
                    ("attn_output.weight",(D,H*D_h)),("ffn_gate_shexp.weight",(H_sh,D)),("ffn_up_shexp.weight",(H_sh,D)),
                    ("ffn_down_shexp.weight",(D,H_sh))]: add_q8(p_m + k, sh)
      for k, sh in [("ffn_gate_exps.weight",(E,H_e,D)),("ffn_up_exps.weight",(E,H_e,D)),("ffn_down_exps.weight",(E,D,H_e))]: add_q6k(p_m + k, sh)
      weights = {k: ggml_data_to_tensor(d.flatten(), prod(sh), typ).reshape(sh) for k, (d, sh, typ) in entries.items()}
      q_runner = qwen4_mod.build(kv, weights, max_context=ctx, chunk_sizes=(64,), ple_entry=ple_entry, mtp=2, n_slots=4)
      self.assertEqual(q_runner.slot_runners[0].mtp.draft_vocab, 2048)
      self.assertEqual(q_runner.slot_runners[1].mtp.draft_vocab, 2048)
      self.assertTrue(q_runner.slot_runners[1].mtp.has_full_vocab_fallback)
      self.assertTrue(q_runner.slot_runners[1].mtp.draft2_stochastic)
      self.assertEqual(q_runner.batch_mtp.draft_vocab, 2048)
      self.assertTrue(q_runner.batch_mtp.has_full_vocab_fallback)
      self.assertTrue(q_runner.batch_mtp.draft2_stochastic)
      q_runner.warmup(1)
      # Exercise temp>0 fused draft2 on batch_mtp (sliced + full-vocab fallback!)
      res_st = q_runner.decode_mtp_batch2_step((0, 1), [1, 2], [4, 7], [[0]*5, [0]*8], _JointAdaptiveMTP(max_draft=2, enabled=False),
                                               [0, 0], [[], []], [0.6, 0.6], [0, 0], [1.0, 1.0], [0.0, 0.0])
      for _ in range(2):
        res_fv = q_runner.decode_mtp_batch2_step((0, 1), [1, 2], [4, 7], [[0]*5, [0]*8], _JointAdaptiveMTP(max_draft=2, enabled=False),
                                                 [0, 0], [[], []], [0.6, 0.6], [0, 0], [1.0, 1.0], [0.0, 0.0], use_full_vocab=True)
      self.assertIsNotNone(res_st)
      self.assertIsNotNone(res_fv)
      with tempfile.TemporaryDirectory() as td:
        fn = f"{td}/qwen4_bmtp_dv.jit"
        export_llm_jit(q_runner, fn, weights, arch="qwen4exp", pipe_splits=())
        loaded = load_llm_jit(fn, kv, entries, weights)[0]
        self.assertEqual(loaded.slot_runners[1].mtp.draft_vocab, 2048)
        self.assertTrue(loaded.slot_runners[1].mtp.draft2_stochastic)
        self.assertEqual(loaded.batch_mtp.draft_vocab, 2048)
        self.assertTrue(loaded.batch_mtp.draft2_stochastic)
        self.assertIsNotNone(loaded.batch_mtp.draft2_full_jits)


  def test_slot_swap_to_mtp_and_post_b3_rearm_and_progress(self):
    with Context(DEV="CPU"):
      from tinygrad.llm.kv_pool import KVCacheSliceSpec, PageManager
      from tinygrad.llm.scheduler import Request as SchedulerRequest, Scheduler
      # Build a 3-slot paged runner where slots 0, 1 have MTP and slot 2 does not
      pm = PageManager(num_pages=64, page_size=8, max_pages_per_seq=32)
      mtp_kgs = Tensor.ones(1, 64 * 8, 4, dtype=dtypes.float32, device="CPU").realize()
      mtp_specs = [KVCacheSliceSpec(mtp_kgs, seq_axis=1, elems_per_page=8)]

      states = [Tensor.zeros(1, dtype=dtypes.int32, device="CPU").realize() for _ in range(3)]
      def _next(st:Tensor, tok:Tensor, pos:Tensor) -> Tensor: return (st * 3 + tok * 5 + pos + 1) % 29
      def _pred(st:Tensor) -> Tensor: return (st % 29).reshape(1, 1)

      srs = []
      for sid in range(3):
        def _mk_step(s_i=sid):
          def _step(tokens:Tensor, temp:Tensor, sp:UOp) -> Tensor:
            st = states[s_i]
            sp_t = Tensor(sp)
            for j in range(int(tokens.max_shape[1])):
              st = _next(st, tokens[0, j:j+1], sp_t + j)
            return Tensor(_pred(st).uop.after(states[s_i].assign(st).uop))
          return _step
        mtp_b = None
        if sid < 2:
          snaps = [Tensor.zeros(1, dtype=dtypes.int32, device="CPU").realize() for _ in range(2)]
          def _mk_d1(k:int, s_i=sid):
            return TinyJit(lambda tokens, temp, sp: _pred(_next(states[s_i], tokens[0, k-1:k], Tensor(sp) + (k - 1))))
          def _mk_ver(tv:int, s_i=sid, sn=snaps):
            def _fn(tokens:Tensor, temp:Tensor, sp:UOp) -> tuple[Tensor, ...]:
              sp_t, st, outs, deps = Tensor(sp), states[s_i], [], []
              for j in range(tv):
                st = _next(st, tokens[0, j:j+1], sp_t + j)
                if j < tv - 1: deps.append(sn[j].assign(st).uop)
                outs.append(_pred(st))
              deps.append(states[s_i].assign(st).uop)
              outs[0] = Tensor(outs[0].uop.after(*deps))
              return tuple(outs)
            return TinyJit(_fn)
          mtp_b = MTPBundle(
            max_draft=1, draft_jits={k: _mk_d1(k) for k in (1, 2)}, draft_chain_jit=None,
            verify_jits={2: _mk_ver(2)}, rollback_jits={0: TinyJit(lambda s_i=sid, sn=snaps: states[s_i].assign(sn[0]).realize())},
            sync_pending_jits={0: (lambda: None), 1: (lambda: None)}, tok_dev="CPU",
          )
        srs.append(LLMRunner({1: TinyJit(_mk_step()), 4: TinyJit(_mk_step())}, {}, max_context=96, recurrent=True,
                             recurrent_states=[states[sid]], page_manager=pm, slot_idx=sid, mtp=mtp_b,
                             mtp_kv_cache_specs=(mtp_specs if sid < 2 else None)))

      root = LLMRunner(srs[0].jits, {}, max_context=96, recurrent=True, slot_runners=srs, page_manager=pm, mtp=srs[0].mtp)
      # 1. Test prefill_range on_progress callback
      prog_seen: list[int] = []
      srs[0].prefill_range([1, 2, 3, 4, 5, 6, 7, 8], 0, 8, chunk_size=4, on_progress=prog_seen.append)
      self.assertEqual(prog_seen, [4, 8])
      srs[0]._cached_tokens.clear(); pm.free_slot(0); states[0].assign(Tensor.zeros(1, dtype=dtypes.int32, device="CPU")).realize()

      # 2. Test zero-copy slot 2 -> idle slot 0 swap + MTP re-arm + skipped indexer zeroing
      adapter = RunnerAdapter(root)
      # Seed idle slot 0 with a cached conversation to verify it gets preserved in slot 2!
      srs[0]._cached_tokens = [9, 9, 9, 9]
      pm.allocate_for_range(0, 0, 4)
      saved_s0_pages = list(pm.get_block_table(0))
      # Manually attach a request on slot 2 (non-MTP) with 8 prefilled tokens
      prompt = [2, 4, 6, 8, 10, 12, 14, 16]
      srs[2].prefill_range(prompt, 0, len(prompt), chunk_size=4)
      pm.allocate_for_range(2, 0, len(prompt))
      saved_s2_pages = list(pm.get_block_table(2))
      from tinygrad.llm.runner import _SlotLease
      req = SchedulerRequest(list(prompt), max_tokens=10)
      req.n = len(prompt)
      req.generated = [int(_pred(states[2]).item())]
      req.state = _SlotLease(slot=2, cached_tokens=0, cache_source="miss", base_checkpoints=0, mtp_ready=False)
      adapter.active[2] = req
      adapter.free_slots.remove(2)

      # First solo decode step: swaps slot 2 -> slot 0 (or 1), zeros skipped blk.40 indexer pages, runs 1 decode_one to re-arm MTP!
      res1 = adapter.decode([req])
      self.assertEqual(adapter.mtp_slot_swaps, 1)
      self.assertEqual(adapter.mtp_rearms, 1)
      new_slot = req.state.slot
      self.assertIn(new_slot, (0, 1))
      self.assertTrue(req.state.mtp_ready)
      self.assertEqual(pm.get_block_table(new_slot)[:len(saved_s2_pages)], saved_s2_pages)
      # Verify skipped blk.40 indexer pages were zeroed!
      self.assertEqual(float(mtp_kgs[0, saved_s2_pages[0] * 8:saved_s2_pages[0] * 8 + 8].abs().sum().item()), 0.0)
      req.generated.extend(res1[0].tokens); req.n = res1[0].n
      # Next step runs full MTP!
      res2 = adapter.decode([req])
      self.assertGreaterEqual(adapter.mtp_decode_calls, 1)
      self.assertEqual(len(res2[0].tokens), 2)

  def test_batch_mtp_any_slot_pair_with_reserve_slot0(self):
    # With mtp_slots=4 and reserve_slot0_for_media=True, 2 concurrent text requests land on slots (1, 2)
    # and MUST use B=2 Batched MTP (not fall back to non-MTP batch decode) with bit-exact greedy parity!
    with Context(DEV="CPU", MTP_BATCH2=1, MTP_ADAPTIVE=1):
      ref_runner, _, _ = _make_mock_batched_mtp_runner(n_slots=4, max_draft=2, use_cands=False, mtp_slots=4)
      ref_adapter = RunnerAdapter(ref_runner, reserve_slot0_for_media=False)
      ref_sched = Scheduler(ref_adapter, prefill_chunk=8)
      ref1 = SchedulerRequest([3, 7, 11, 15], max_tokens=10, temperature=0.0)
      ref2 = SchedulerRequest([4, 8, 12, 16], max_tokens=10, temperature=0.0)
      ref_sched.submit(ref1)
      while not ref1.done: ref_sched.step()
      ref_sched.submit(ref2)
      while not ref2.done: ref_sched.step()

      runner, st, _ = _make_mock_batched_mtp_runner(n_slots=4, max_draft=2, use_cands=False, mtp_slots=4)
      adapter = RunnerAdapter(runner, reserve_slot0_for_media=True)
      sched = Scheduler(adapter, prefill_chunk=8)
      r1 = SchedulerRequest([3, 7, 11, 15], max_tokens=10, temperature=0.0)
      r2 = SchedulerRequest([4, 8, 12, 16], max_tokens=10, temperature=0.0)
      sched.submit(r1)
      sched.submit(r2)
      slots_seen = set()
      while not (r1.done and r2.done):
        sched.step()
        for r in (r1, r2):
          if r.state is not None: slots_seen.add(r.state.slot)
      self.assertEqual(slots_seen, {1, 2})
      self.assertGreater(adapter.batch_mtp_decode_calls, 0)
      self.assertEqual(adapter.batch_decode_calls, 0)
      self.assertTrue(any(sl == [1, 2] for _, sl, _, _ in st["verify_calls"]))
      self.assertEqual(r1.generated, ref1.generated)
      self.assertEqual(r2.generated, ref2.generated)


  def test_batch_mtp_b3_and_b4_paired_exact_parity(self):
    # Verify B=3 native Batched MTP (d=1, T=6) and B=4 paired 2x B=2 Batched MTP (d<=2) match solo reference bit-for-bit,
    # never fall back to non-MTP batch decode, and preserve MTP across 1->3->4->2->1 transitions (including mixed finishing)!
    with Context(DEV="CPU", MTP_BATCH2=1, MTP_ADAPTIVE=1):
      prompts = [[3, 7, 11, 15], [4, 8, 12, 16], [5, 9, 13, 17], [6, 10, 14, 18]]
      lens = [10, 12, 8, 11]
      refs = []
      for pr, ml in zip(prompts, lens):
        rr, _, _ = _make_mock_batched_mtp_runner(n_slots=4, max_draft=2, use_cands=False, mtp_slots=4)
        ra = RunnerAdapter(rr)
        rs = Scheduler(ra, prefill_chunk=8)
        rq = SchedulerRequest(list(pr), max_tokens=ml, temperature=0.0)
        rs.submit(rq)
        while not rq.done: rs.step()
        refs.append(rq.generated)

      # 1) B=3 concurrent on slots (1, 2, 3) with reserve_slot0_for_media=True
      r3, st3, _ = _make_mock_batched_mtp_runner(n_slots=4, max_draft=2, use_cands=False, mtp_slots=4)
      ad3 = RunnerAdapter(r3, reserve_slot0_for_media=True)
      sc3 = Scheduler(ad3, prefill_chunk=8)
      reqs3 = [SchedulerRequest(list(prompts[i]), max_tokens=lens[i], temperature=0.0) for i in range(3)]
      for rq in reqs3: sc3.submit(rq)
      while not all(rq.done for rq in reqs3): sc3.step()
      self.assertGreater(len(st3.get("b3_verify_calls", [])), 0)
      self.assertTrue(any(sl == [1, 2, 3] for _, sl, _, _ in st3["b3_verify_calls"]))
      for i in range(3): self.assertEqual(reqs3[i].generated, refs[i])

      # 2) B=4 concurrent (staggered lengths -> B=4 paired 2x B=2 -> B=3 -> B=2 -> B=1!)
      r4, st4, _ = _make_mock_batched_mtp_runner(n_slots=4, max_draft=2, use_cands=False, mtp_slots=4)
      ad4 = RunnerAdapter(r4)
      sc4 = Scheduler(ad4, prefill_chunk=8)
      reqs4 = [SchedulerRequest(list(prompts[i]), max_tokens=lens[i], temperature=0.0) for i in range(4)]
      for rq in reqs4: sc4.submit(rq)
      while not all(rq.done for rq in reqs4): sc4.step()
      self.assertGreater(ad4.batch_mtp_decode_calls, 0)
      self.assertEqual(ad4.batch_decode_calls, 0)
      self.assertTrue(any(sl == [0, 1] for _, sl, _, _ in st4["verify_calls"]))
      self.assertTrue(any(sl == [2, 3] for _, sl, _, _ in st4["verify_calls"]))
      for i in range(4): self.assertEqual(reqs4[i].generated, refs[i])

  def test_solo_d3_to_b2_and_b3_catchup_transition(self):
    # Transitioning from solo d=3 (prev_acc=3 -> K_max=4) into B=2 (draft_jits={1,2,3}) or B=3 (b3_draft_jits={1,2})
    # must seamlessly catch up via solo draft JITs instead of disabling MTP!
    with Context(DEV="CPU", MTP_BATCH2=1, MTP_ADAPTIVE=0):
      runner, st, _ = _make_mock_batched_mtp_runner(n_slots=4, max_draft=2, use_cands=False, mtp_slots=4)
      runner.slot_runners[0].mtp.draft_jits[4] = runner.slot_runners[0].mtp.draft_jits[3]
      ctrl = _JointAdaptiveMTP(2, enabled=False)
      res2 = runner.decode_mtp_batch2_step(
        (0, 1), [15, 16], [5, 3], [[1, 2, 3, 4, 5, 15], [1, 2, 3, 16]], ctrl,
        [3, 0], [[3, 4, 5], []], [0.0, 0.0], [0, 0], [1.0, 1.0], [0.0, 0.0],
      )
      self.assertIsNotNone(res2)
      self.assertEqual(len(res2), 2)
      # Regression: B=3 MTP decode must NOT wipe historical GDN checkpoints on active slots!
      for s in (0, 1, 2): runner.slot_runners[s]._checkpoints = [([1, 2, 3], (), [])]
      res3 = runner.decode_mtp_batch3_step(
        (0, 1, 2), [15, 16, 17], [5, 3, 3], [[1, 2, 3, 4, 5, 15], [1, 2, 3, 16], [1, 2, 3, 17]],
        [2, 0, 1], [[4, 5], [], [3]], [0.0, 0.0, 0.0], [0, 0, 0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0],
      )
      self.assertIsNotNone(res3)
      self.assertEqual(len(res3), 3)
      self.assertEqual(len(st.get("b3_verify_calls", [])), 1)
      for s in (0, 1, 2): self.assertEqual(len(runner.slot_runners[s]._checkpoints), 1)


if __name__ == "__main__":
  unittest.main()
