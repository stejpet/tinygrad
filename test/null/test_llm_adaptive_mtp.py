from __future__ import annotations
import random, unittest
from typing import Callable
from unittest.mock import patch
import numpy as np
from tinygrad import Context, Device, Tensor, TinyJit, UOp, dtypes
from tinygrad.llm.runner import LLMRunner, MTPBundle, _AdaptiveMTP

VOCAB = 64

class _StatefulMTPModel:
  """Minimal deterministic CPU recurrent trunk + position-checked MTP blk.40 model.
  Verifies trunk snapshots, verify_h, pending_h, and blk.40 KV positions across every d=1 <-> d=2 transition."""
  def __init__(self, regime_fn:Callable[[int], tuple[int, int]], topk_cands:bool=False, max_context:int=256):
    self.regime_fn = regime_fn
    self.topk_cands = topk_cands
    self.max_context = max_context
    self.state = Tensor([0], dtype=dtypes.int32, device="CPU").realize()
    self.snaps = [Tensor([0], dtype=dtypes.int32, device="CPU").realize(),
                  Tensor([0], dtype=dtypes.int32, device="CPU").realize()]
    self.verify_h = [0, 0, 0]
    self.pending_h = 0
    self.mtp_kv: dict[int, tuple[int, int]] = {}
    self.draft_h = 0
    self.draft1_calls = 0
    self.draft2_calls = 0
    self.draft_chain_calls = 0
    self.verify_calls: dict[int, int] = {2: 0, 3: 0}
    self.rollback_calls: dict[int, int] = {0: 0, 1: 0}
    self.sync_calls: dict[int, int] = {0: 0, 1: 0, 2: 0}

  @staticmethod
  def _next_int(st:int, tok:int, pos:int) -> int:
    return (st * 31 + tok * 17 + pos * 7 + 13) % 997

  @staticmethod
  def _pred_int(st:int, bias:int=0) -> int:
    return (st * 13 + 5 + bias) % VOCAB

  @staticmethod
  def _cands_for(tok:int, alt_tok:int|None=None, alt_logit:float=0.0) -> Tensor:
    vals = np.full(8, -1e9, dtype=np.float32)
    idxs = np.arange(8, dtype=np.int32)
    idxs[0], vals[0] = tok, 10.0
    if alt_tok is not None and alt_tok != tok:
      idxs[1], vals[1] = alt_tok, alt_logit
    else:
      idxs[1], vals[1] = (tok + 1) % VOCAB, -10.0
    out = np.stack([vals.view(np.uint32), idxs.view(np.uint32)], axis=0)
    return Tensor(out, dtype=dtypes.uint32, device="CPU").realize()

  def _out_tensor(self, tok:int, alt_tok:int|None=None, alt_logit:float=0.0) -> Tensor:
    if self.topk_cands: return self._cands_for(tok, alt_tok=alt_tok, alt_logit=alt_logit)
    return Tensor([[tok]], dtype=dtypes.int32, device="CPU").realize()

  def runner(self, with_mtp:bool=True, max_draft:int=2, use_draft2:bool=True) -> LLMRunner:
    def _step(tokens:Tensor, temp:Tensor, sp:UOp) -> Tensor:
      sp_i = int(sp.unbind()[1]) if isinstance(sp, UOp) else int(sp)
      toks = [int(x) for x in tokens.to("CPU").numpy().reshape(-1)]
      st = 0 if sp_i == 0 else int(self.state.numpy().reshape(-1)[0])
      for i, t in enumerate(toks):
        pos = sp_i + i
        if with_mtp and pos > 0:
          h_in = self.pending_h if i == 0 else st
          self.mtp_kv[pos] = (t, h_in)
        st = self._next_int(st, t, pos)
      self.state.assign(Tensor([st], dtype=dtypes.int32, device="CPU")).realize()
      self.pending_h = st
      self.verify_h[0] = st
      return self._out_tensor(self._pred_int(st))

    if not with_mtp:
      return LLMRunner({1: _step}, {}, max_context=self.max_context, recurrent=True)

    def _mk_d1(k:int):
      def _fn(tokens:Tensor, temp:Tensor, sp:UOp) -> Tensor:
        self.draft1_calls += 1
        sp_i = int(sp.unbind()[1]) if isinstance(sp, UOp) else int(sp)
        toks = [int(x) for x in tokens.to("CPU").numpy().reshape(-1)]
        assert len(toks) == k
        for j in range(k):
          self.mtp_kv[sp_i + j] = (toks[j], self.verify_h[j])
        st1 = self._next_int(self.verify_h[k - 1], toks[k - 1], sp_i + k - 1)
        self.draft_h = st1
        b1, _ = self.regime_fn(sp_i + k - 1)
        d1 = self._pred_int(st1, b1)
        return self._out_tensor(d1, alt_tok=self._pred_int(st1, 0), alt_logit=9.0 if b1 else -10.0)
      return _fn

    def _mk_d2(k:int):
      def _fn(tokens:Tensor, temp:Tensor, sp:UOp, sp2:UOp) -> tuple[Tensor, Tensor]:
        self.draft2_calls += 1
        sp_i = int(sp.unbind()[1]) if isinstance(sp, UOp) else int(sp)
        sp2_i = int(sp2.unbind()[1]) if isinstance(sp2, UOp) else int(sp2)
        toks = [int(x) for x in tokens.to("CPU").numpy().reshape(-1)]
        assert len(toks) == k and sp2_i == sp_i + k
        for j in range(k):
          self.mtp_kv[sp_i + j] = (toks[j], self.verify_h[j])
        st1 = self._next_int(self.verify_h[k - 1], toks[k - 1], sp_i + k - 1)
        b1, b2 = self.regime_fn(sp_i + k - 1)
        d1 = self._pred_int(st1, b1)
        self.mtp_kv[sp2_i] = (d1, st1)
        st2 = self._next_int(st1, d1, sp2_i)
        self.draft_h = st2
        d2 = self._pred_int(st2, b2)
        return Tensor([[d1]], dtype=dtypes.int32, device="CPU").realize(), Tensor([[d2]], dtype=dtypes.int32, device="CPU").realize()
      return _fn

    def _dchain(tokens:Tensor, temp:Tensor, sp:UOp) -> Tensor:
      self.draft_chain_calls += 1
      sp_i = int(sp.unbind()[1]) if isinstance(sp, UOp) else int(sp)
      d1 = int(tokens.to("CPU").numpy().reshape(-1)[0])
      self.mtp_kv[sp_i] = (d1, self.draft_h)
      st2 = self._next_int(self.draft_h, d1, sp_i)
      self.draft_h = st2
      _, b2 = self.regime_fn(sp_i - 1)
      d2 = self._pred_int(st2, b2)
      return self._out_tensor(d2, alt_tok=self._pred_int(st2, 0), alt_logit=9.0 if b2 else -10.0)

    def _mk_ver(tv:int):
      def _fn(tokens:Tensor, temp:Tensor, sp:UOp) -> tuple[Tensor, ...]:
        self.verify_calls[tv] += 1
        sp_i = int(sp.unbind()[1]) if isinstance(sp, UOp) else int(sp)
        toks = [int(x) for x in tokens.to("CPU").numpy().reshape(-1)]
        assert len(toks) == tv
        st = int(self.state.numpy().reshape(-1)[0])
        outs = []
        self.verify_h = [0, 0, 0]
        for i in range(tv):
          st = self._next_int(st, toks[i], sp_i + i)
          self.verify_h[i] = st
          if i < tv - 1:
            self.snaps[i].assign(Tensor([st], dtype=dtypes.int32, device="CPU")).realize()
          outs.append(self._out_tensor(self._pred_int(st)))
        self.state.assign(Tensor([st], dtype=dtypes.int32, device="CPU")).realize()
        return tuple(outs)
      return _fn

    def _mk_rb(s:int):
      def _fn():
        self.rollback_calls[s] += 1
        self.state.assign(self.snaps[s]).realize()
      return _fn

    def _mk_sync(s:int):
      def _fn():
        self.sync_calls[s] += 1
        self.pending_h = self.verify_h[s]
      return _fn

    bundle = MTPBundle(
      max_draft=max_draft,
      draft_jits={k: _mk_d1(k) for k in range(1, max_draft + 2)},
      draft_chain_jit=_dchain if max_draft >= 2 else None,
      verify_jits={tv: _mk_ver(tv) for tv in range(2, max_draft + 2)},
      rollback_jits={s: _mk_rb(s) for s in range(max_draft)},
      sync_pending_jits={s: _mk_sync(s) for s in range(max_draft + 1)},
      tok_dev="CPU",
      draft2_jits={k: _mk_d2(k) for k in range(1, max_draft + 2)} if (max_draft >= 2 and use_draft2 and not self.topk_cands) else None,
    )
    return LLMRunner({1: _step}, {}, max_context=self.max_context, recurrent=True, caches=[self.state],
                     recurrent_states=[self.state], mtp=bundle)


class TestAdaptiveMTPController(unittest.TestCase):
  def test_disabled_and_max_draft1(self):
    c_off = _AdaptiveMTP(max_draft=2, enabled=False)
    for _ in range(30):
      self.assertEqual(c_off.next_depth(), 2)
      c_off.update(2, 0, 0.02)
    c_d1 = _AdaptiveMTP(max_draft=1, enabled=True)
    for _ in range(20):
      self.assertEqual(c_d1.next_depth(), 1)
      c_d1.update(1, 1, 0.01)

  def test_drops_to_d1_on_low_p2_without_oscillation(self):
    # p1=1.0, p2=0.0: d=1 always wins; old n_acc/depth controller oscillated endlessly!
    c = _AdaptiveMTP(max_draft=2, enabled=True, probe_interval=16)
    depths = []
    for _ in range(60):
      d = c.next_depth()
      depths.append(d)
      c.update(d, 1, 0.0)
    self.assertEqual(depths[0], 1)  # step 0 calibrates t1
    self.assertEqual(depths[1], 2)  # step 1 promotes to test d=2
    self.assertIn(1, depths[2:6])   # drops back to d=1 quickly
    self.assertGreater(depths.count(1), 45)
    # Probes d=2 periodically (never thrashing every other step)
    d2_after_drop = [i for i, d in enumerate(depths[6:], 6) if d == 2]
    self.assertGreaterEqual(len(d2_after_drop), 2)
    for a, b in zip(d2_after_drop, d2_after_drop[1:]):
      self.assertGreaterEqual(b - a, 16)

  def test_drops_to_d1_on_low_p1_no_wasted_probes(self):
    # p1=0.0: even if p2=1.0, d=2 cannot beat d=1, so zero wasted probes once ema_p1 is low
    c = _AdaptiveMTP(max_draft=2, enabled=True, probe_interval=8)
    depths = []
    for _ in range(50):
      d = c.next_depth()
      depths.append(d)
      c.update(d, 0, 0.0)
    self.assertEqual(depths[10:], [1] * 40)

  def test_probes_and_recovers_to_d2_on_high_acceptance(self):
    # Phase 1: low-p2 drops to d=1; Phase 2: high-acceptance recovers and stays in d=2
    c = _AdaptiveMTP(max_draft=2, enabled=True, probe_interval=12)
    for _ in range(30):
      d = c.next_depth()
      c.update(d, 1, 0.0)
    self.assertEqual(c.cur_depth, 1)
    rec_depths = []
    for _ in range(40):
      d = c.next_depth()
      rec_depths.append(d)
      c.update(d, d, 0.0)
    self.assertEqual(rec_depths[-20:], [2] * 20)

    # Recovery from p1=0.0 drought: immediately probes once ema_p1 recovers!
    c2 = _AdaptiveMTP(max_draft=2, enabled=True, probe_interval=16)
    for _ in range(30):
      d = c2.next_depth()
      c2.update(d, 0, 0.0)
    self.assertEqual(c2.cur_depth, 1)
    d_after = []
    for _ in range(15):
      d = c2.next_depth()
      d_after.append(d)
      c2.update(d, d, 0.0)
    self.assertIn(2, d_after[:5])
    self.assertEqual(d_after[-8:], [2] * 8)

  def test_online_step_time_ratio_and_outlier_rejection(self):
    c = _AdaptiveMTP(max_draft=2, enabled=True)
    # Fast DEV=NULL / CPU timings (<3ms) keep default_ratio (deterministic)
    c.update(2, 2, 1.5e-3)
    c.update(1, 1, 0.8e-3)
    self.assertAlmostEqual(c.ratio, c.default_ratio)

    # Cold-compile spike (500ms) heals immediately on next normal step (20ms)
    c.update(2, 2, 0.500)
    self.assertAlmostEqual(c.ema_t2, 0.500)
    c.update(2, 2, 0.020)
    self.assertAlmostEqual(c.ema_t2, 0.020)
    # GC outlier (300ms) is clamped to 2x current EMA
    c.update(2, 2, 0.300)
    self.assertAlmostEqual(c.ema_t2, 0.85 * 0.020 + 0.15 * 0.040)

    # Cheap T=3 (ratio=1.08) vs expensive T=3 (ratio=1.38)
    c_cheap = _AdaptiveMTP(max_draft=2, enabled=True)
    c_exp = _AdaptiveMTP(max_draft=2, enabled=True)
    for ctrl, t1, t2 in ((c_cheap, 0.015, 0.0162), (c_exp, 0.015, 0.0207)):
      ctrl.cur_depth = 2
      ctrl.ema_t1, ctrl.ema_t2 = t1, t2
      ctrl.ema_p1, ctrl.ema_p2 = 0.70, 0.35
      ctrl.update(2, 1, t2)
    self.assertAlmostEqual(c_cheap.ratio, 1.08, places=2)
    self.assertAlmostEqual(c_exp.ratio, 1.38, places=2)
    self.assertEqual(c_exp.cur_depth, 1)

    # Zero / negative / extreme dt never raises or produces NaN and respects [1.05, 1.40] clamp
    for dt in (0.0, -1.0, 1e-9, 100.0):
      c.update(2, 0, dt)
      c.update(1, 0, dt)
      self.assertTrue(1.05 <= c.ratio <= 1.40)

  def test_hysteresis_deadband(self):
    c = _AdaptiveMTP(max_draft=2, enabled=True, cost_ratio=1.20, hyst=0.03)
    c.steps = 5
    c.ema_p1, c.ema_p2 = 1.0, 0.40  # gain == 1.00 inside [0.97, 1.03] deadband
    c.cur_depth = 1
    c.probe_cnt = 0
    self.assertEqual(c.next_depth(), 1)


class TestAdaptiveMTPRunner(unittest.TestCase):
  def _reference_tokens(self, prompt:list[int], n_gen:int) -> list[int]:
    m = _StatefulMTPModel(lambda pos: (0, 0))
    gen = m.runner(with_mtp=False).generate(list(prompt), checkpoint=False)
    return [next(gen) for _ in range(n_gen)]

  def _expected_kv(self, full_tokens:list[int]) -> dict[int, tuple[int, int]]:
    st = 0
    kv = {}
    for pos, tok in enumerate(full_tokens):
      if pos > 0: kv[pos] = (tok, st)
      st = _StatefulMTPModel._next_int(st, tok, pos)
    return kv

  def test_adaptive_drops_to_d1_and_recovers_to_d2(self):
    with Context(DEV="CPU"):
      prompt = [3, 7, 11, 5]
      def regime(pos:int) -> tuple[int, int]:
        return (0, 1) if pos < 45 else (0, 0)

      n_gen = 95
      ref = self._reference_tokens(prompt, n_gen)

      m_adapt = _StatefulMTPModel(regime)
      r_adapt = m_adapt.runner(with_mtp=True)
      with Context(MTP_ADAPTIVE=1, MTP_COST_RATIO=0.0):
        gen_a = r_adapt.generate(list(prompt), checkpoint=False)
        out_a = [next(gen_a) for _ in range(n_gen)]
        gen_a.close()

      m_static = _StatefulMTPModel(regime)
      r_static = m_static.runner(with_mtp=True)
      with Context(MTP_ADAPTIVE=0):
        gen_s = r_static.generate(list(prompt), checkpoint=False)
        out_s = [next(gen_s) for _ in range(n_gen)]
        gen_s.close()

      self.assertEqual(out_a, ref)
      self.assertEqual(out_s, ref)

      st_a, st_s = r_adapt.mtp_stats, r_static.mtp_stats
      self.assertGreater(st_a["depth1"], 15)
      self.assertGreater(st_a["depth2"], 8)
      self.assertLess(m_adapt.verify_calls[3], m_static.verify_calls[3])
      self.assertGreater(m_adapt.verify_calls[2], 15)
      self.assertEqual(st_s["depth1"], 0)
      self.assertEqual(m_static.verify_calls[2], 0)
      self.assertEqual(st_s["depth2"], st_s["steps"])

      for st in (st_a, st_s):
        self.assertEqual(st["depth1"] + st["depth2"], st["steps"])
        self.assertEqual(st["drafts"], st["depth1"] + 2 * st["depth2"])
        self.assertEqual(st["tokens"], st["steps"] + st["accepted"])
        self.assertGreaterEqual(st["accepted"], 0)
        self.assertLessEqual(st["accepted"], st["drafts"])

  def test_exact_parity_mixed_regimes_and_midstep_exit_continuation(self):
    with Context(DEV="CPU"):
      def mixed_regime(pos:int) -> tuple[int, int]:
        if pos < 15: return (0, 0)
        if pos < 35: return (0, 1)
        if pos < 50: return (1, 1)
        return (0, 0)

      prompt = [2, 9, 14, 1, 6]
      turn2_suffix = [21, 33, 4]
      for stop_n in (1, 2, 3, 4, 17, 18, 25, 42, 61, 62):
        m_ref = _StatefulMTPModel(mixed_regime)
        r_ref = m_ref.runner(with_mtp=False)
        g1_ref = r_ref.generate(list(prompt), checkpoint=False)
        t1_ref = [next(g1_ref) for _ in range(stop_n)]
        g1_ref.close()
        p2 = prompt + t1_ref + turn2_suffix
        g2_ref = r_ref.generate(list(p2), checkpoint=False)
        t2_ref = [next(g2_ref) for _ in range(20)]
        g2_ref.close()

        m_mtp = _StatefulMTPModel(mixed_regime)
        r_mtp = m_mtp.runner(with_mtp=True)
        with Context(MTP_ADAPTIVE=1):
          g1 = r_mtp.generate(list(prompt), checkpoint=False)
          t1 = [next(g1) for _ in range(stop_n)]
          g1.close()
          self.assertEqual(t1, t1_ref, f"turn 1 mismatch at stop_n={stop_n}")
          self.assertEqual(r_mtp._cached_tokens, (prompt + t1)[:-1])
          exp_kv = self._expected_kv(r_mtp._cached_tokens)
          for pos, expected in exp_kv.items():
            self.assertEqual(m_mtp.mtp_kv[pos], expected, f"blk.40 KV drift at pos={pos}, stop_n={stop_n}")
          exp_st = 0
          for pos, tok in enumerate(r_mtp._cached_tokens):
            exp_st = _StatefulMTPModel._next_int(exp_st, tok, pos)
          self.assertEqual(m_mtp.pending_h, exp_st, f"pending_h drift at stop_n={stop_n}")

          g2 = r_mtp.generate(list(p2), checkpoint=False)
          t2 = [next(g2) for _ in range(20)]
          g2.close()
          self.assertEqual(t2, t2_ref, f"turn 2 mismatch at stop_n={stop_n}")

  def test_mtp_adaptive_0_static_max_draft2_on_zero_acceptance(self):
    with Context(DEV="CPU"):
      prompt = [4, 8, 12]
      n_gen = 30
      ref = self._reference_tokens(prompt, n_gen)

      m = _StatefulMTPModel(lambda pos: (1, 1))
      r = m.runner(with_mtp=True)
      with Context(MTP_ADAPTIVE=0):
        gen = r.generate(list(prompt), checkpoint=False)
        out = [next(gen) for _ in range(n_gen)]
        gen.close()

      self.assertEqual(out, ref)
      self.assertEqual(r.mtp_stats["depth1"], 0)
      self.assertEqual(r.mtp_stats["depth2"], r.mtp_stats["steps"])
      self.assertEqual(m.verify_calls[2], 0)
      self.assertEqual(m.verify_calls[3], r.mtp_stats["steps"])
      self.assertEqual(r.mtp_stats["accepted"], 0)
      self.assertEqual(r.mtp_stats["drafts"], 2 * r.mtp_stats["steps"])

  def test_stochastic_cands_adaptive_skips_draft_chain_and_deterministic(self):
    with Context(DEV="CPU"):
      prompt = [5, 10, 15, 20]
      def run_once():
        random.seed(12345)
        m = _StatefulMTPModel(lambda pos: (0, 1), topk_cands=True)
        r = m.runner(with_mtp=True)
        with Context(MTP_ADAPTIVE=1):
          gen = r.generate(list(prompt), temperature=0.8, top_k=8, checkpoint=False)
          toks = [next(gen) for _ in range(40)]
          gen.close()
        return toks, m, dict(r.mtp_stats)

      toks1, m1, st1 = run_once()
      toks2, m2, st2 = run_once()
      self.assertEqual(toks1, toks2)
      self.assertEqual(st1, st2)
      self.assertGreater(st1["depth1"], 10)
      self.assertEqual(m1.draft_chain_calls, st1["depth2"])
      self.assertEqual(m1.verify_calls[2], st1["depth1"])
      self.assertEqual(m1.verify_calls[3], st1["depth2"])

  def test_online_timing_perf_counter_integration(self):
    with Context(DEV="CPU"):
      # True 50% p2 per d=2 step (p1=1.0, p2=0.5 -> expected tokens ratio = 2.5 / 2.0 = 1.25):
      # Under slow T=3 (t1=10ms, t2=13.8ms -> ratio=1.38), d=1 wins -> drops to d=1!
      # Under fast T=3 (t1=10ms, t2=10.8ms -> ratio=1.08), d=2 wins -> stays in d=2 after step-0 calibration!
      prompt = [1, 2, 3, 4]
      ref = self._reference_tokens(prompt, 60)

      def run_with_times(t1_s:float, t2_s:float):
        d2_seen = [0]
        def alt_step_p2(pos:int) -> tuple[int, int]:
          d2_seen[0] += 1
          return (0, 0 if (d2_seen[0] % 2 == 1) else 1)
        m = _StatefulMTPModel(alt_step_p2)
        r = m.runner(with_mtp=True)
        now = [0.0]
        orig_v2, orig_v3 = r.mtp.verify_jits[2], r.mtp.verify_jits[3]
        def wrap_v(fn, dt):
          def _w(*a, **kw):
            now[0] += dt
            return fn(*a, **kw)
          return _w
        r.mtp.verify_jits[2] = wrap_v(orig_v2, t1_s)
        r.mtp.verify_jits[3] = wrap_v(orig_v3, t2_s)
        with patch("tinygrad.llm.runner.time.perf_counter", side_effect=lambda: now[0]), \
             Context(MTP_ADAPTIVE=1, MTP_COST_RATIO=0.0):
          gen = r.generate(list(prompt), checkpoint=False)
          toks = [next(gen) for _ in range(60)]
          gen.close()
        return toks, dict(r.mtp_stats)

      toks_slow, st_slow = run_with_times(0.010, 0.0138)
      toks_fast, st_fast = run_with_times(0.010, 0.0108)
      self.assertEqual(toks_slow, ref)
      self.assertEqual(toks_fast, ref)
      self.assertGreater(st_slow["depth1"], 15)  # slow T=3 drops to d=1
      self.assertEqual(st_fast["depth1"], 1)     # fast T=3 stays in d=2 after step-0 calibration!
      self.assertGreater(st_fast["depth2"], 20)

  def test_tinyjit_captured_adaptive_parity(self):
    with Context(DEV="CPU"):
      class _JitMTP:
        def __init__(self, b1:int, b2:int):
          self.state = Tensor([0], dtype=dtypes.int32).realize()
          self.snaps = [Tensor([0], dtype=dtypes.int32).realize(), Tensor([0], dtype=dtypes.int32).realize()]
          self.b1, self.b2 = b1, b2
        def _next(self, st:Tensor, tok:Tensor, pos:Tensor) -> Tensor:
          return ((st * 31 + tok * 17 + pos * 7 + 13) % 997).cast(dtypes.int32).contiguous()
        def _pred(self, st:Tensor, bias:int=0) -> Tensor:
          return ((st * 13 + 5 + bias) % VOCAB).cast(dtypes.int32).reshape(1, 1).contiguous()
        def runner(self, with_mtp:bool=True) -> LLMRunner:
          def _step(tokens:Tensor, temp:Tensor, sp:UOp) -> Tensor:
            sp_t = Tensor(sp)
            st = sp_t.eq(0).where(Tensor([0], dtype=dtypes.int32), self.state)
            for i in range(tokens.shape[1]): st = self._next(st, tokens[0, i:i+1], sp_t + i)
            return Tensor(self._pred(st).uop.after(self.state.assign(st).uop))
          if not with_mtp: return LLMRunner({1: TinyJit(_step)}, {}, max_context=96, recurrent=True)
          def _mk_d1(k:int):
            return TinyJit(lambda tokens, temp, sp: self._pred(self._next(self.state, tokens[0, k-1:k], Tensor(sp) + (k - 1)), self.b1))
          def _mk_d2(k:int):
            def _fn(tokens:Tensor, temp:Tensor, sp:UOp, sp2:UOp) -> tuple[Tensor, Tensor]:
              st1 = self._next(self.state, tokens[0, k-1:k], Tensor(sp) + (k - 1)).realize()
              d1 = self._pred(st1, self.b1).realize()
              st2 = self._next(st1, d1[0, 0:1], Tensor(sp2)).realize()
              return d1, self._pred(st2, self.b2).realize()
            return TinyJit(_fn)
          def _mk_ver(tv:int):
            def _fn(tokens:Tensor, temp:Tensor, sp:UOp) -> tuple[Tensor, ...]:
              sp_t, st, outs, deps = Tensor(sp), self.state, [], []
              for i in range(tv):
                st = self._next(st, tokens[0, i:i+1], sp_t + i)
                if i < tv - 1: deps.append(self.snaps[i].assign(st).uop)
                outs.append(self._pred(st))
              deps.append(self.state.assign(st).uop)
              outs[0] = Tensor(outs[0].uop.after(*deps))
              return tuple(outs)
            return TinyJit(_fn)
          bundle = MTPBundle(
            max_draft=2,
            draft_jits={k: _mk_d1(k) for k in (1, 2, 3)},
            draft_chain_jit=TinyJit(lambda tokens, temp, sp: self._pred(self._next(self.state, tokens[0, 0:1], Tensor(sp)), self.b2)),
            verify_jits={tv: _mk_ver(tv) for tv in (2, 3)},
            rollback_jits={s: TinyJit(lambda s=s: self.state.assign(self.snaps[s]).realize()) for s in (0, 1)},
            sync_pending_jits={s: (lambda: None) for s in (0, 1, 2)},
            tok_dev=Device.DEFAULT,
            draft2_jits={k: _mk_d2(k) for k in (1, 2, 3)},
          )
          return LLMRunner({1: TinyJit(_step)}, {}, max_context=96, recurrent=True, mtp=bundle)

      prompt = [3, 7, 11, 5]
      ref = [next(g) for g in [_JitMTP(0, 0).runner(False).generate(list(prompt), checkpoint=False)] for _ in range(36)]
      for (b1, b2), expect_d1_dom in (((0, 0), False), ((0, 1), True), ((1, 1), True)):
        r = _JitMTP(b1, b2).runner(True)
        r.warmup()
        with Context(MTP_ADAPTIVE=1):
          gen = r.generate(list(prompt), checkpoint=False)
          toks = [next(gen) for _ in range(36)]
          gen.close()
        self.assertEqual(toks, ref)
        if expect_d1_dom:
          self.assertGreater(r.mtp_stats["depth1"], r.mtp_stats["depth2"])
        else:
          self.assertGreater(r.mtp_stats["depth2"], r.mtp_stats["depth1"])


  def test_adaptive_depth3_promote_probe_and_demote(self):
    # High-acceptance code: calibrates d=1, promotes 1->2, probes & locks into d=3
    c = _AdaptiveMTP(max_draft=3, enabled=True, probe_interval=8, cost_ratio=1.18)
    depths = []
    for _ in range(30):
      d = c.next_depth()
      depths.append(d)
      c.update(d, d, dt=0.020 * (1.18 ** (d - 1)))
    self.assertEqual(depths[0], 1)
    self.assertIn(2, depths)
    self.assertIn(3, depths)
    self.assertEqual(depths[-1], 3)

    # Prose regime (p1=0.68, p2=0.50): even optimistic p3=1.0 cannot beat d=2 -> zero wasted d=3 probes
    c_prose = _AdaptiveMTP(max_draft=3, enabled=True, probe_interval=8, cost_ratio=1.18)
    c_prose.steps = 10
    c_prose.cur_depth = 2
    c_prose.ema_p = [0.68, 0.50, 0.25]
    for _ in range(40):
      self.assertEqual(c_prose.next_depth(), 2)
      c_prose.update(2, 1, dt=0.025)
      c_prose.ema_p[0], c_prose.ema_p[1] = 0.68, 0.50

    # Transition from code (d=3) back into prose (n_acc=2 only): demotes 3->2 cleanly
    for _ in range(6):
      d = c.next_depth()
      c.update(d, min(d, 2), dt=0.029 if d == 3 else 0.025)
    self.assertEqual(c.cur_depth, 2)

    # Full collapse (n_acc=0): demotes all the way to d=1
    for _ in range(12):
      d = c.next_depth()
      c.update(d, 0, dt=0.025)
    self.assertEqual(c.cur_depth, 1)

  def test_depth3_draft3_jits_lossless_and_stats(self):
    with Context(DEV="CPU"):
      self._run_depth3_draft3_jits_lossless_and_stats()

  def _run_depth3_draft3_jits_lossless_and_stats(self):
    class _Stub3:
      def __init__(self, b3:int=0):
        self.b3 = b3
        self.state = Tensor.zeros(1, dtype=dtypes.int32).realize()
        self.snaps = [Tensor.zeros(1, dtype=dtypes.int32).realize() for _ in range(3)]
      def _next(self, st:Tensor, tok:Tensor, pos:Tensor) -> Tensor:
        return (st * 5 + tok * 3 + pos + 1) % 31
      def _pred(self, st:Tensor, bias:int=0) -> Tensor:
        return ((st + bias) % 31).reshape(1, 1)
      def runner(self, with_mtp:bool) -> LLMRunner:
        def _step(tokens:Tensor, temp:Tensor, sp:UOp) -> Tensor:
          st = self._next(self.state, tokens[0, 0:1], Tensor(sp))
          return Tensor(self._pred(st).uop.after(self.state.assign(st).uop))
        if not with_mtp: return LLMRunner({1: TinyJit(_step)}, {}, max_context=96, recurrent=True)
        def _mk_d1(k:int):
          def _fn(tokens:Tensor, temp:Tensor, sp:UOp) -> Tensor:
            st = self._next(self.state, tokens[0, k-1:k], Tensor(sp) + (k - 1))
            return self._pred(st)
          return TinyJit(_fn)
        def _mk_d2(k:int):
          def _fn(tokens:Tensor, temp:Tensor, sp:UOp, sp2:UOp) -> tuple[Tensor, Tensor]:
            st1 = self._next(self.state, tokens[0, k-1:k], Tensor(sp) + (k - 1))
            d1 = self._pred(st1).realize()
            st2 = self._next(st1, d1[0, 0:1], Tensor(sp2)).realize()
            return d1, self._pred(st2).realize()
          return TinyJit(_fn)
        def _mk_d3(k:int):
          def _fn(tokens:Tensor, temp:Tensor, sp:UOp, sp2:UOp, sp3:UOp) -> tuple[Tensor, Tensor, Tensor]:
            st1 = self._next(self.state, tokens[0, k-1:k], Tensor(sp) + (k - 1))
            d1 = self._pred(st1).realize()
            st2 = self._next(st1, d1[0, 0:1], Tensor(sp2)).realize()
            d2 = self._pred(st2).realize()
            st3 = self._next(st2, d2[0, 0:1], Tensor(sp3)).realize()
            return d1, d2, self._pred(st3, self.b3).realize()
          return TinyJit(_fn)
        def _mk_ver(tv:int):
          def _fn(tokens:Tensor, temp:Tensor, sp:UOp) -> tuple[Tensor, ...]:
            sp_t, st, outs, deps = Tensor(sp), self.state, [], []
            for i in range(tv):
              st = self._next(st, tokens[0, i:i+1], sp_t + i)
              if i < tv - 1: deps.append(self.snaps[i].assign(st).uop)
              outs.append(self._pred(st))
            deps.append(self.state.assign(st).uop)
            outs[0] = Tensor(outs[0].uop.after(*deps))
            return tuple(outs)
          return TinyJit(_fn)
        bundle = MTPBundle(
          max_draft=3,
          draft_jits={k: _mk_d1(k) for k in (1, 2, 3, 4)},
          draft_chain_jit=None,
          verify_jits={tv: _mk_ver(tv) for tv in (2, 3, 4)},
          rollback_jits={s: TinyJit(lambda s=s: self.state.assign(self.snaps[s]).realize()) for s in (0, 1, 2)},
          sync_pending_jits={s: (lambda: None) for s in (0, 1, 2, 3)},
          tok_dev=Device.DEFAULT,
          draft2_jits={k: _mk_d2(k) for k in (1, 2, 3, 4)},
          draft3_jits={k: _mk_d3(k) for k in (1, 2, 3, 4)},
        )
        return LLMRunner({1: TinyJit(_step)}, {}, max_context=96, recurrent=True, mtp=bundle)

    prompt = [3, 7, 11, 5]
    ref = [next(g) for g in [_Stub3(0).runner(False).generate(list(prompt), checkpoint=False)] for _ in range(48)]
    for adapt, b3 in ((0, 0), (1, 0), (1, 1)):
      r = _Stub3(b3).runner(True)
      with Context(MTP_ADAPTIVE=adapt):
        gen = r.generate(list(prompt), checkpoint=False)
        toks = [next(gen) for _ in range(48)]
        gen.close()
      self.assertEqual(toks, ref)
      if b3 == 0:
        self.assertGreater(r.mtp_stats["depth3"], 0)
      else:
        # b3=1 causes d3 to reject -> adaptive drops back to d2 and stays there
        self.assertGreater(r.mtp_stats["depth2"], r.mtp_stats["depth3"])

  def test_format_mtp_acc_stdout_log(self):
    from tinygrad.llm.serve import _format_mtp_acc
    self.assertEqual(_format_mtp_acc(0, 0), "")
    s_hi = _format_mtp_acc(100, 82)
    self.assertIn("mtp:", s_hi)
    self.assertIn("82%", s_hi)
    s_lo = _format_mtp_acc(50, 15)
    self.assertIn("30%", s_lo)

if __name__ == "__main__":
  unittest.main()
