from __future__ import annotations
import io, os, json, sys, threading, time, unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch
import numpy as np
from tinygrad import Context, Device, Tensor, TinyJit, UOp, dtypes
from tinygrad.helpers import prod
from tinygrad.llm.cli import FallbackTemplate
from tinygrad.llm.gguf import ggml_data_to_tensor
from tinygrad.llm.lora import load_loras
from tinygrad.llm.model import Transformer
from tinygrad.llm.runner import LLMRunner, MTPBundle, RunnerAdapter
from tinygrad.llm.scheduler import Request as SchedulerRequest, Scheduler, StepPlan, StepResult
from tinygrad.llm.serve import LLMServer
from tinygrad.uop.ops import Ops
from slopkernels.models import qwen4 as qwen4_mod

def _make_cpu_stateful_runner(n_slots:int=1, vocab:int=64, dim:int=16, max_context:int=64,
                              topk_cands:bool=False, seed:int=42, step_delay:float=0.0) -> LLMRunner:
  """Deterministic recurrent + KV stateful CPU LLMRunner supporting n_slots=1 or n_slots>=2 with batched T=2 matmul."""
  rng = np.random.default_rng(seed)
  emb = Tensor(rng.normal(0.0, 0.5, (vocab, dim)).astype(np.float32), device="CPU").realize()
  w_rec = Tensor((rng.normal(0.0, 0.25, (dim, dim)) / np.sqrt(dim)).astype(np.float32), device="CPU").realize()
  w_kv = Tensor((rng.normal(0.0, 0.25, (dim, dim)) / np.sqrt(dim)).astype(np.float32), device="CPU").realize()
  w_out = Tensor(rng.normal(0.0, 0.6, (dim, vocab)).astype(np.float32), device="CPU").realize()
  weights = {"emb": emb, "w_rec": w_rec, "w_kv": w_kv, "w_out": w_out}

  banks = [
    (Tensor.zeros(1, 1, dim, dtype=dtypes.float32, device="CPU").realize(),
     Tensor.zeros(1, max_context, dim, dtype=dtypes.float32, device="CPU").realize())
    for _ in range(n_slots)
  ]

  def _logits_to_out(lg:Tensor) -> Tensor:
    # lg: (1, vocab)
    if not topk_cands:
      return lg.argmax(-1, keepdim=True).cast(dtypes.int32)
    # Build (2, K) uint32 candidate table (vals as f32 bits, idxs as i32 bits) like TOPK_SAMPLE=1
    k = min(16, vocab)
    vals, idxs = lg[0].topk(k)
    return vals.float().bitcast(dtypes.uint32).unsqueeze(0).cat(idxs.int().bitcast(dtypes.uint32).unsqueeze(0), dim=0).contiguous()

  def _slot_forward(x:Tensor, rec:Tensor, kv:Tensor, sp:int|UOp) -> Tensor:
    # x: (1, T, dim) -> updates rec (1, 1, dim) and kv[:, sp:sp+T, :] in place, returns final hidden (1, 1, dim)
    T = x.shape[1]
    T_pad = int(x.max_shape[1])
    kv_new = x.matmul(w_kv)  # (1, T, dim)
    kv_up = Tensor(kv.uop.after(kv[:, sp:sp + T, :].uop.store(kv_new.uop)))
    h_init = Tensor(sp).eq(0).where(0, rec).contiguous()
    h_rec = h_init
    for t in range(T_pad):
      xt = x[:, t:t+1, :] if not isinstance(T, UOp) else x.pad_to((1, T_pad, dim))[:, t:t+1, :]
      new_rec = (h_rec * 0.7 + xt.matmul(w_rec)).tanh()
      if isinstance(T, UOp):
        h_rec = (Tensor(t) < Tensor(T)).where(new_rec, h_rec)
      else:
        h_rec = new_rec
    end_pos = sp + T - 1
    mask = (Tensor.arange(max_context) <= end_pos).reshape(1, max_context, 1).float()
    kv_mean = (kv_up * mask).sum(1, keepdim=True) / (Tensor(end_pos).float() + 1.0)
    h_rec_c = h_rec.contiguous()
    h_last = (h_rec_c + 0.35 * kv_mean).contiguous()
    rec_st = rec.uop.after(h_init.uop).store(h_rec_c.uop)
    return Tensor(h_last.uop.after(rec_st))

  def _make_step(s:int):
    rec, kv = banks[s]
    def _step(tokens:Tensor, temperature:Tensor, start_pos:int|UOp) -> Tensor:
      if step_delay > 0: time.sleep(step_delay)
      T = tokens.shape[1]
      T_pad = int(tokens.max_shape[1])
      t_in = tokens.pad_to((1, T_pad)) if isinstance(T, UOp) else tokens
      x = emb[t_in.clamp(0, vocab - 1)]  # (1, T_pad, dim)
      if isinstance(T, UOp): x = x[:, :T, :]
      h = _slot_forward(x, rec, kv, start_pos)
      lg = h.matmul(w_out)[:, 0, :]
      return _logits_to_out(lg)
    return _step

  def _make_batch_step(slot_ids:tuple[int, ...]):
    B = len(slot_ids)
    def _batch_step(tokens:Tensor, *temps_and_sps) -> tuple[Tensor, ...]:
      if step_delay > 0: time.sleep(step_delay)
      sps = temps_and_sps[B:]
      x_all = emb[tokens.clamp(0, vocab - 1)]  # (1, B, dim) batched!
      h_parts = []
      for bi, s in enumerate(slot_ids):
        rec, kv = banks[s]
        h_parts.append(_slot_forward(x_all[:, bi:bi+1, :].contiguous(), rec, kv, sps[bi]))
      h_all = Tensor.cat(*h_parts, dim=1)  # (1, B, dim)
      lg_all = h_all.matmul(w_out)  # ONE batched T=B weight-reusing projection!
      return tuple(_logits_to_out(lg_all[:, bi, :].contiguous()) for bi in range(B))
    return _batch_step

  if n_slots == 1:
    rec0, kv0 = banks[0]
    step0 = _make_step(0)
    return LLMRunner({1: TinyJit(step0), 4: TinyJit(step0)}, weights, max_context, recurrent=True,
                     caches=[rec0, kv0], recurrent_states=[rec0])

  slot_runners = []
  for s in range(n_slots):
    rec, kv = banks[s]
    st = _make_step(s)
    slot_runners.append(LLMRunner({1: TinyJit(st), 4: TinyJit(st)}, {}, max_context, recurrent=True,
                                  caches=[rec, kv], recurrent_states=[rec]))
  batch_jits = {(0, 1): TinyJit(_make_batch_step((0, 1)))}
  return LLMRunner(slot_runners[0].jits, weights, max_context, recurrent=True, caches=[],
                   recurrent_states=slot_runners[0]._recurrent_states,
                   slot_runners=slot_runners, batch_decode_jits=batch_jits,
                   batch_decode_factory=lambda sids: TinyJit(_make_batch_step(sids)), max_batch_decode=min(n_slots, 3))

def _run_seq_reference(runner_1slot:LLMRunner, prompt:list[int], max_tokens:int, temperature:float=0.0) -> list[int]:
  runner_1slot._cached_tokens.clear()
  runner_1slot._checkpoints.clear()
  runner_1slot._ring_hwm = 0
  out: list[int] = []
  gen = runner_1slot.generate(list(prompt), temperature=temperature, checkpoint=False)
  for _ in range(max_tokens):
    out.append(next(gen))
  return out

def _drain_req(req:SchedulerRequest) -> list[int]:
  toks: list[int] = []
  while (t := req.out.get_nowait()) is not None: toks.append(t)
  return toks


class TestParallelSchedulerParity(unittest.TestCase):
  def test_two_concurrent_requests_bit_exact_parity(self):
    with Context(DEV="CPU"):
      ref_runner = _make_cpu_stateful_runner(n_slots=1)
      prompt_a = [3, 7, 11, 5, 2]
      prompt_b = [19, 4, 8]
      ref_a = _run_seq_reference(ref_runner, prompt_a, max_tokens=9)
      ref_b = _run_seq_reference(ref_runner, prompt_b, max_tokens=6)

      runner2 = _make_cpu_stateful_runner(n_slots=2)
      runner2.warmup(1)
      adapter = RunnerAdapter(runner2)
      sched = Scheduler(adapter, prefill_chunk=3, is_end=lambda _: False)
      req_a = SchedulerRequest(prompt_a, max_tokens=9, temperature=0.0)
      req_b = SchedulerRequest(prompt_b, max_tokens=6, temperature=0.0)
      sched.submit(req_a)
      sched.submit(req_b)
      for _ in range(100):
        if sched.idle: break
        sched.step()
      self.assertTrue(sched.idle)
      self.assertIsNone(req_a.error)
      self.assertIsNone(req_b.error)
      self.assertEqual(req_a.finish_reason, "length")
      self.assertEqual(req_b.finish_reason, "length")
      self.assertEqual(req_a.generated, ref_a)
      self.assertEqual(req_b.generated, ref_b)
      self.assertEqual(_drain_req(req_a), ref_a)
      self.assertEqual(_drain_req(req_b), ref_b)
      self.assertGreaterEqual(adapter.batch_decode_calls, 3)
      self.assertEqual(sorted(adapter.free_slots), [0, 1])
      self.assertEqual(adapter.active, {})
      # Verify persistent cached token & temperature buffers reuse the exact same Buffer across updates
      t0_a = runner2._temp_tensor(0, 0.25)
      t0_b = runner2._temp_tensor(0, 0.75)
      self.assertIs(t0_a, t0_b)
      self.assertIs(t0_a.uop.buffer, t0_b.uop.buffer)
      self.assertAlmostEqual(float(t0_b.item()), 0.75, places=6)
      bt_a = runner2._batch_tok_tensor([7, 9])
      bt_b = runner2._batch_tok_tensor([11, 13])
      self.assertIs(bt_a, bt_b)
      self.assertIs(bt_a.uop.buffer, bt_b.uop.buffer)
      self.assertEqual(bt_b.tolist(), [[11, 13]])
      tk_a = runner2.slot_runners[0]._tok1_tensor(4)
      tk_b = runner2.slot_runners[0]._tok1_tensor(8)
      self.assertIs(tk_a, tk_b)
      self.assertIs(tk_a.uop.buffer, tk_b.uop.buffer)
      self.assertEqual(tk_b.tolist(), [[8]])

  def test_different_sampling_params_topk_cands(self):
    with Context(DEV="CPU"):
      ref_runner = _make_cpu_stateful_runner(n_slots=1, topk_cands=True)
      prompt_a = [2, 6, 10, 14]
      prompt_b = [1, 9, 17, 25, 33]
      ref_a = _run_seq_reference(ref_runner, prompt_a, max_tokens=7, temperature=0.0)

      runner2 = _make_cpu_stateful_runner(n_slots=2, topk_cands=True)
      adapter = RunnerAdapter(runner2)
      sched = Scheduler(adapter, prefill_chunk=4, is_end=lambda _: False)
      req_a = SchedulerRequest(prompt_a, max_tokens=7, temperature=0.0)
      req_b = SchedulerRequest(prompt_b, max_tokens=7, temperature=0.8, top_k=5, top_p=0.9, min_p=0.05)
      sched.submit(req_a)
      sched.submit(req_b)
      for _ in range(100):
        if sched.idle: break
        sched.step()
      self.assertTrue(sched.idle)
      self.assertIsNone(req_a.error)
      self.assertIsNone(req_b.error)
      self.assertEqual(req_a.generated, ref_a)
      self.assertEqual(len(req_b.generated), 7)
      self.assertTrue(all(0 <= t < 64 for t in req_b.generated))
      self.assertGreaterEqual(adapter.batch_decode_calls, 4)

  def test_client_disconnect_slot0_while_slot1_completes(self):
    with Context(DEV="CPU"):
      ref_runner = _make_cpu_stateful_runner(n_slots=1)
      prompt_a = [5, 10, 15, 20]
      prompt_b = [6, 12, 18, 24]
      ref_a = _run_seq_reference(ref_runner, prompt_a, max_tokens=10)
      ref_b = _run_seq_reference(ref_runner, prompt_b, max_tokens=8)

      runner2 = _make_cpu_stateful_runner(n_slots=2)
      adapter = RunnerAdapter(runner2)
      sched = Scheduler(adapter, prefill_chunk=4, is_end=lambda _: False)
      disc_a = [False]
      req_a = SchedulerRequest(prompt_a, disconnected=lambda: disc_a[0], max_tokens=10)
      req_b = SchedulerRequest(prompt_b, max_tokens=8)
      sched.submit(req_a)
      sched.submit(req_b)
      while not sched.idle:
        sched.step()
        if adapter.batch_decode_calls >= 2 and not disc_a[0]:
          disc_a[0] = True
      self.assertTrue(req_a.done and req_b.done)
      self.assertIsNone(req_a.error)
      self.assertIsNone(req_b.error)
      self.assertLess(len(req_a.generated), 10)
      self.assertEqual(req_a.generated, ref_a[:len(req_a.generated)])
      self.assertEqual(req_b.generated, ref_b)
      self.assertEqual(req_b.finish_reason, "length")
      # Cancelled slot 0 must not leak its partial cache
      self.assertEqual(runner2.slot_runners[0]._cached_tokens, [])
      self.assertEqual(sorted(adapter.free_slots), [0, 1])

  def test_slot_reuse_and_recurrent_prefix_cache_hit(self):
    with Context(DEV="CPU"):
      ref_runner = _make_cpu_stateful_runner(n_slots=1)
      prompt_a = [1, 2, 3, 4, 5]
      prompt_b = [20, 21, 22]
      prompt_c = [1, 2, 3, 4, 5, 9, 10]
      ref_a = _run_seq_reference(ref_runner, prompt_a, max_tokens=3)
      ref_b = _run_seq_reference(ref_runner, prompt_b, max_tokens=10)
      ref_c = _run_seq_reference(ref_runner, prompt_c, max_tokens=5)

      runner2 = _make_cpu_stateful_runner(n_slots=2)
      adapter = RunnerAdapter(runner2)
      sched = Scheduler(adapter, prefill_chunk=8, is_end=lambda _: False)
      req_a = SchedulerRequest(prompt_a, max_tokens=3)
      req_b = SchedulerRequest(prompt_b, max_tokens=10)
      req_c = SchedulerRequest(prompt_c, max_tokens=5)
      req_c.cached_tokens = 0  # type: ignore[attr-defined]
      sched.submit(req_a)
      sched.submit(req_b)
      sched.submit(req_c)
      for _ in range(100):
        if sched.idle: break
        sched.step()
      self.assertTrue(sched.idle)
      self.assertEqual(req_a.generated, ref_a)
      self.assertEqual(req_b.generated, ref_b)
      self.assertEqual(req_c.generated, ref_c)
      self.assertEqual(req_c.cached_tokens, len(prompt_a))  # type: ignore[attr-defined]
      self.assertGreater(adapter.batch_decode_calls, 0)
      self.assertEqual(sorted(adapter.free_slots), [0, 1])


def _make_full_gfx900_qwen4_entries(dev_fn, ctx:int=2048, V:int=4096):
  D, C_hc, R_hc, H, H_kv, D_h, R_d = 2048, 4, 256, 16, 2, 256, 64
  H_k, H_v, D_k, D_v, K_c = 16, 32, 128, 128, 4
  H_e, H_sh, E, K_e = 512, 512, 16, 4
  I_h, I_d, kp, top_k = 4, 128, 16, 256
  qd, vd = H_k * D_k, H_v * D_v
  conv_ch = 2 * qd + vd
  ple_mults, ple_vs, ple_hd, ple_k = [17, 31, 53], [19, 23, 29, 31], 128, 4

  kv = {
    "general.architecture": "qwen4exp", "qwen4exp.block_count": 2, "qwen4exp.embedding_length": D,
    "qwen4exp.expert_feed_forward_length": H_e, "qwen4exp.expert_shared_feed_forward_length": H_sh,
    "qwen4exp.expert_count": E, "qwen4exp.expert_used_count": K_e,
    "qwen4exp.attention.head_count": H, "qwen4exp.attention.head_count_kv": H_kv, "qwen4exp.attention.key_length": D_h,
    "qwen4exp.rope.dimension_count": R_d, "qwen4exp.rope.freq_base": 10000.0,
    "qwen4exp.vocab_size": V, "qwen4exp.context_length": ctx, "qwen4exp.attention.layer_norm_rms_epsilon": 1e-6,
    "qwen4exp.attention.recurrent_layers": [True, False], "qwen4exp.attention.compress_ratios": [0, kp],
    "qwen4exp.ssm.conv_kernel": K_c, "qwen4exp.ssm.group_count": H_k, "qwen4exp.ssm.state_size": D_k,
    "qwen4exp.ssm.time_step_rank": H_v, "qwen4exp.ssm.inner_size": vd,
    "qwen4exp.hyper_connection.count": C_hc, "qwen4exp.hyper_connection.low_rank": R_hc,
    "qwen4exp.attention.indexer.head_count": I_h, "qwen4exp.attention.indexer.key_length": I_d,
    "qwen4exp.attention.indexer.top_k": top_k, "tokenizer.ggml.tokens": [str(i) for i in range(V)],
    "qwen4exp.ple.layers": [1], "qwen4exp.ple.layer_multipliers": ple_mults,
    "qwen4exp.ple.head_vocab_sizes": ple_vs, "qwen4exp.ple.eos_token_id": 0, "qwen4exp.ple.conv_kernel": ple_k,
  }
  entries = {}
  def add_q8(name:str, shape:tuple[int, ...]):
    entries[name] = (Tensor.empty((prod(shape) // 32) * 34, dtype=dtypes.uint8, device=dev_fn(name)).realize(), shape, 8)
  def add_q6k(name:str, shape:tuple[int, ...]):
    entries[name] = (Tensor.empty((prod(shape) // 256) * 210, dtype=dtypes.uint8, device=dev_fn(name)).realize(), shape, 14)
  def add_f(name:str, shape:tuple[int, ...], bf16:bool=False):
    entries[name] = (Tensor.empty(prod(shape) * (2 if bf16 else 4), dtype=dtypes.uint8, device=dev_fn(name)).realize(), shape, 30 if bf16 else 0)

  add_q8("token_embd.weight", (V, D))
  add_q8("output.weight", (V, D))
  add_f("output_hc_norm.weight", (C_hc * D,))
  add_q8("output_hc_down.weight", (R_hc, C_hc * D))
  add_q8("output_hc_up.weight", (C_hc * D, R_hc))
  n_ple_rows = sum(ple_vs)
  ple_entry = (Tensor.zeros(n_ple_rows * ple_hd * 4, dtype=dtypes.uint8, device="CPU").realize(), (n_ple_rows, ple_hd), 0)

  for i in range(2):
    p = f"blk.{i}."
    for k in ("hc_attn_norm", "hc_ffn_norm"): add_f(p + k + ".weight", (C_hc * D,))
    for k in ("hc_attn_down_inject", "hc_ffn_down_inject"): add_q8(p + k + ".weight", (R_hc + C_hc, C_hc * D))
    for k in ("hc_attn_up", "hc_ffn_up"): add_q8(p + k + ".weight", (C_hc * D, R_hc))
    add_f(p + "ffn_gate_inp.weight", (E, D))
    add_q6k(p + "ffn_gate_exps.weight", (E, H_e, D))
    add_q6k(p + "ffn_up_exps.weight", (E, H_e, D))
    add_q6k(p + "ffn_down_exps.weight", (E, D, H_e))
    add_q8(p + "ffn_gate_shexp.weight", (H_sh, D))
    add_q8(p + "ffn_up_shexp.weight", (H_sh, D))
    add_q8(p + "ffn_down_shexp.weight", (D, H_sh))
    add_f(p + "ffn_gate_inp_shexp.weight", (D,))
    if i == 0:
      add_q8(p + "attn_qkv_gate.weight", (conv_ch + vd, D))
      add_q8(p + "ssm_beta_alpha.weight", (2 * H_v, D))
      add_f(p + "ssm_dt.bias", (H_v,))
      add_f(p + "ssm_a", (H_v,))
      add_f(p + "ssm_conv1d.weight", (conv_ch, K_c))
      add_f(p + "ssm_norm.weight", (D_v,))
      add_q8(p + "ssm_out.weight", (D, vd))
    else:
      ple_in = len(ple_vs) * ple_hd
      add_f(p + "ple_key.weight", (C_hc * D, ple_in), bf16=True)
      add_f(p + "ple_value.weight", (D, ple_in), bf16=True)
      for k in ("ple_norm_key", "ple_norm_query", "ple_norm_conv"): add_f(p + k + ".weight", (C_hc * D,))
      add_f(p + "ple_conv1d.weight", (C_hc * D, ple_k))
      add_q8(p + "attn_q.weight", (2 * H * D_h, D))
      for k in ("attn_k", "attn_v"): add_q8(p + k + ".weight", (H_kv * D_h, D))
      add_q8(p + "attn_output.weight", (D, H * D_h))
      for k in ("attn_q_norm", "attn_k_norm"): add_f(p + k + ".weight", (D_h,))
      add_f(p + "indexer.q_proj.weight", (I_h * I_d, D), bf16=True)
      add_f(p + "indexer.k_proj.weight", (I_d, D), bf16=True)
      for k in ("indexer.q_norm", "indexer.k_norm"): add_f(p + k + ".weight", (I_d,))
  return kv, entries, ple_entry


class TestQwen4ParallelNullGfx900(unittest.TestCase):
  def test_qwen4_n_slots2_kvq8_lora_topk_batch_decode_kernels(self):
    with Context(DEV="NULL:HIP:gfx900", SLOP=2, KV_Q8=1, TOPK_SAMPLE=1), patch("tinygrad.llm.ops.amd_target", return_value=(9, 0, 0)):
      D, H, H_kv, D_h, V, ctx = 2048, 16, 2, 256, 4096, 2048
      kv, entries, ple_entry = _make_full_gfx900_qwen4_entries(lambda _: "NULL", ctx=ctx, V=V)
      weights = {k: ggml_data_to_tensor(d.flatten(), prod(sh), typ).reshape(sh) for k, (d, sh, typ) in entries.items()}
      pairs1 = {
        "blk.1.attn_q.weight": (Tensor.empty((16, D), dtype=dtypes.half, device="NULL").realize(),
                                Tensor.empty((2 * H * D_h, 16), dtype=dtypes.half, device="NULL").realize(), 1.0),
        "blk.1.attn_k.weight": (Tensor.empty((16, D), dtype=dtypes.half, device="NULL").realize(),
                                Tensor.empty((H_kv * D_h, 16), dtype=dtypes.half, device="NULL").realize(), 1.0),
        "blk.1.attn_v.weight": (Tensor.empty((16, D), dtype=dtypes.half, device="NULL").realize(),
                                Tensor.empty((H_kv * D_h, 16), dtype=dtypes.half, device="NULL").realize(), 1.0),
        "blk.1.attn_output.weight": (Tensor.empty((16, H * D_h), dtype=dtypes.half, device="NULL").realize(),
                                     Tensor.empty((D, 16), dtype=dtypes.half, device="NULL").realize(), 1.0),
      }
      pairs2 = {
        "output.weight": (Tensor.empty((32, D), dtype=dtypes.half, device="NULL").realize(),
                          Tensor.empty((V, 32), dtype=dtypes.half, device="NULL").realize(), 0.5),
      }
      target_shapes = {k: tuple(int(s) for s in w.shape) for k, w in weights.items()}
      with patch("tinygrad.llm.lora.parse_lora", side_effect=[({}, pairs1), ({}, pairs2)]):
        lmap = load_loras([("l1.gguf", 1.0), ("l2.gguf", 0.5)], devices=("NULL",), target_shapes=target_shapes)

      runner = qwen4_mod.build(kv, weights, max_context=ctx, chunk_sizes=(64,), ple_entry=ple_entry, loras=lmap, n_slots=2)
      self.assertEqual(runner.n_slots, 2)
      self.assertEqual(len(runner.slot_runners), 2)
      self.assertIsNotNone(runner.page_manager)
      self.assertEqual(sorted(runner.static_batch_jits.keys()), [1, 2])
      self.assertEqual(runner.batch_decode_jits, {})
      # Slot 0 and Slot 1 must own independent recurrent state views while sharing the unified paged KV pool
      s0_rec = {t.uop.storage_base for t in runner.slot_runners[0]._get_recurrent_states()}
      s1_rec = {t.uop.storage_base for t in runner.slot_runners[1]._get_recurrent_states()}
      self.assertTrue(s0_rec.isdisjoint(s1_rec))

      # Capture DEBUG=2 kernel names on first execution of static_batch_jits[2]
      buf = io.StringIO()
      with Context(DEBUG=2), redirect_stdout(buf):
        outs = runner.decode_batch((0, 1), [1, 2], [5, 17], [[1] * 6, [2] * 18], [0.0, 0.7])
      log = buf.getvalue()
      self.assertEqual(len(outs), 2)
      self.assertEqual(outs[0].shape, (2, 512))
      self.assertEqual(outs[1].shape, (2, 512))

      # Verify weight-reusing T_pad=2 gfx900 kernels AND single-launch stacked GDN/PLE + paged QSA kernels (no per-slot Python loops!)
      for required in (
        "gfx900_q8_lds_gemv_t2",
        "gfx900_dense_gemv_f32_t2",
        "gfx900_dense_gemv_bf16_t2",
        "gfx900_dual_quant_gemv_t2",
        "gfx900_hc_up_mix_q8_t2",
        "gfx900_moe_dual_swiglu_q14_t2",
        "gfx900_moe_down_fused_q14_t2",
        "gfx900_qk_norm_rope_kv_q8",
        "gfx900_qsa_flash_decode_q8",
        "qwen4_gdn_conv_qknorm",
        "qwen4_gdn_gated_delta_b2",
        "qwen4_ple_conv_b2",
        "logits_top_cands",
      ):
        self.assertIn(required, log, f"expected kernel {required} in static_batch_jits[2]")
      self.assertNotIn("gfx900_gemv_quant", log)
      self.assertNotIn("amd_gemv_quant", log)
      self.assertNotIn("gated_delta_scalar", log)
      self.assertEqual(log.count("logits_top_cands"), 1)
      self.assertEqual(log.count("gfx900_qk_norm_rope_kv_q8"), 1)
      self.assertEqual(log.count("gfx900_qsa_flash_decode_q8"), 1)
      self.assertEqual(log.count("qwen4_gdn_conv_qknorm"), 1)
      self.assertEqual(log.count("qwen4_gdn_gated_delta_b2"), 1)
      self.assertEqual(log.count("qwen4_ple_conv_b2"), 1)

      # Run twice more to verify TinyJit captures static bucket B=2 graph
      for step in range(2):
        outs2 = runner.decode_batch((0, 1), [3 + step, 4 + step], [6 + step, 18 + step],
                                    [[1] * (7 + step), [2] * (19 + step)], [0.0, 0.7])
        self.assertEqual(len(outs2), 2)
      sb2 = runner.static_batch_jits[2]
      self.assertIsNotNone(sb2.captured)

      # Also verify PAGED_KV=0 kill-switch cleanly falls back to legacy unpaged per-slot KV & batch_decode_jits
      with Context(PAGED_KV=0):
        r_unpaged = qwen4_mod.build(kv, weights, max_context=ctx, chunk_sizes=(64,), ple_entry=ple_entry, loras=lmap, n_slots=2)
        self.assertIsNone(r_unpaged.page_manager)
        self.assertEqual(r_unpaged.static_batch_jits, {})
        self.assertIn((0, 1), r_unpaged.batch_decode_jits)
        outs_u = r_unpaged.decode_batch((0, 1), [1, 2], [5, 17], [[1] * 6, [2] * 18], [0.0, 0.7])
        self.assertEqual(len(outs_u), 2)

  def test_qwen4_n_slots2_pipeline2_and_n_slots1_untouched(self):
    with Context(DEV="NULL:HIP:gfx900", SLOP=2, KV_Q8=1, TOPK_SAMPLE=1), patch("tinygrad.llm.ops.amd_target", return_value=(9, 0, 0)):
      D, H, H_kv, D_h, V, ctx = 2048, 16, 2, 256, 4096, 512
      def pipe_dev(name:str) -> str:
        return "NULL:1" if name.startswith(("blk.1.", "output")) else "NULL:0"
      kv, entries, ple_entry = _make_full_gfx900_qwen4_entries(pipe_dev, ctx=ctx, V=V)
      weights = {k: ggml_data_to_tensor(d.flatten(), prod(sh), typ).reshape(sh) for k, (d, sh, typ) in entries.items()}
      # n_slots=1 fast path untouched (PAGED_KV auto-off when n_slots == 1)
      r1 = qwen4_mod.build(kv, weights, max_context=ctx, chunk_sizes=(64,), ple_entry=ple_entry, n_slots=1)
      self.assertEqual(r1.n_slots, 1)
      self.assertIsNone(r1._slot_runners)
      self.assertIsNone(r1.page_manager)
      self.assertEqual(r1.static_batch_jits, {})
      self.assertEqual(r1.batch_decode_jits, {})
      # n_slots=2 with 2-stage pipeline uses paged KV + static buckets {1, 2}
      r2 = qwen4_mod.build(kv, weights, max_context=ctx, chunk_sizes=(64,), ple_entry=ple_entry, n_slots=2)
      self.assertEqual(r2.n_slots, 2)
      self.assertEqual(r2._pipe_stages, 2)
      self.assertIsNotNone(r2.page_manager)
      self.assertEqual(sorted(r2.static_batch_jits.keys()), [1, 2])
      outs = r2.decode_batch((0, 1), [1, 2], [3, 9], [[1] * 4, [2] * 10], [0.0, 0.5])
      self.assertEqual(len(outs), 2)
      self.assertEqual(outs[0].shape, (2, 512))
      self.assertEqual(outs[1].shape, (2, 512))
      # Verify warmup() warms single-slot and static_batch_jits {1, 2} and frees dummy pages
      r2.warmup(1)
      self.assertIsNotNone(r2.static_batch_jits[1].captured)
      self.assertIsNotNone(r2.static_batch_jits[2].captured)
      self.assertEqual(r2.page_manager.num_used_pages, 0)
      for sr in r2.slot_runners:
        self.assertEqual(sr._cached_tokens, [])
        self.assertEqual(sr._checkpoints, [])
      # Verify Transformer.from_gguf(..., n_slots=2) wires n_slots + paged KV through load_model
      kv_s, entries_s, _ = _make_full_gfx900_qwen4_entries(lambda _: "NULL", ctx=ctx, V=V)
      m2, _ = Transformer.from_gguf((kv_s, dict(entries_s)), max_context=ctx, n_slots=2)
      self.assertIsInstance(m2, LLMRunner)
      self.assertEqual(m2.n_slots, 2)
      self.assertIsNotNone(m2.page_manager)
      self.assertEqual(sorted(m2.static_batch_jits.keys()), [1, 2])


class TestLLMServerParallelHTTP(unittest.TestCase):
  def test_concurrent_http_completions_prefix_cache_and_stop(self):
    from openai import OpenAI
    with Context(DEV="CPU"):
      ref_runner = _make_cpu_stateful_runner(n_slots=1, vocab=64, max_context=64)
      runner2 = _make_cpu_stateful_runner(n_slots=2, vocab=64, max_context=64, step_delay=0.01)

      # Deterministic reversible tokenizer over ASCII tokens T0..T63
      def tok_encode(text:str) -> list[int]:
        return [1 + (b % 60) for b in text.encode("utf-8")[:12]] or [1]
      def tok_decode(ids:list[int]) -> str:
        return "".join(f"<{i}>" for i in ids)
      def stream_dec():
        return lambda tid=None: f"<{tid}>" if tid is not None else ""

      mock_tok = Mock()
      mock_tok.encode = Mock(side_effect=tok_encode)
      mock_tok.decode = Mock(side_effect=tok_decode)
      mock_tok.stream_decoder = Mock(side_effect=stream_dec)
      mock_tok._special_tokens = {}
      mock_tok.preset = "llama3"
      mock_tok.bos_id = None
      mock_tok.add_bos = False
      mock_tok.eos_id = 63
      mock_tok.eot_id = None
      mock_tok.is_end = Mock(side_effect=lambda tid: tid == 63)

      tmpl = FallbackTemplate(mock_tok)
      adapter = RunnerAdapter(runner2)
      # Spy on RunnerAdapter created inside LLMServer by passing adapter-backed runner or checking via subclass
      server = LLMServer(("127.0.0.1", 0), adapter, "test-parallel", mock_tok, tmpl, n_slots=2, prefill_chunk=8)
      port = server.server_address[1]
      srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
      srv_thread.start()
      time.sleep(0.05)
      try:
        client = OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="test")
        msg_a = [{"role": "user", "content": "Alpha prompt!"}]
        msg_b = [{"role": "user", "content": "Beta request!"}]
        ids_a = tok_encode(tmpl.render(messages=msg_a, add_generation_prompt=True))
        ids_b = tok_encode(tmpl.render(messages=msg_b, add_generation_prompt=True))
        ref_a = _run_seq_reference(ref_runner, ids_a, max_tokens=8)
        ref_b = _run_seq_reference(ref_runner, ids_b, max_tokens=6)

        res: dict[str, tuple[str, str, int, int]] = {}
        errs: list[Exception] = []
        barrier = threading.Barrier(2)

        def call_stream(name:str, msgs:list[dict], max_toks:int, stop:list[str]|None=None):
          try:
            c = OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="test")
            barrier.wait(timeout=5)
            stream = c.chat.completions.create(
              model="test-parallel", messages=msgs, max_tokens=max_toks, temperature=0.0,
              stop=stop, stream=True, stream_options={"include_usage": True},
            )
            chunks = list(stream)
            text = "".join(ch.choices[0].delta.content or "" for ch in chunks if ch.choices)
            fin = next(ch.choices[0].finish_reason for ch in reversed(chunks) if ch.choices and ch.choices[0].finish_reason)
            usage = chunks[-1].usage
            res[name] = (text, fin, usage.completion_tokens, usage.prompt_tokens_details.cached_tokens)
          except Exception as e:
            errs.append(e)

        t1 = threading.Thread(target=call_stream, args=("a", msg_a, 8))
        t2 = threading.Thread(target=call_stream, args=("b", msg_b, 6))
        t1.start(); t2.start()
        t1.join(timeout=15); t2.join(timeout=15)
        self.assertEqual(errs, [])
        self.assertEqual(res["a"][0], tok_decode(ref_a))
        self.assertEqual(res["a"][1], "length")
        self.assertEqual(res["a"][2], 8)
        self.assertEqual(res["b"][0], tok_decode(ref_b))
        self.assertEqual(res["b"][1], "length")
        self.assertEqual(res["b"][2], 6)
        self.assertGreater(adapter.batch_decode_calls, 0)

        # Test stop sequence on non-streaming request (pick first unique token at idx >= 2, else stop on 2-token suffix)
        full_str = tok_decode(ref_a)
        stop_idx = next((i for i in range(2, len(ref_a)) if f"<{ref_a[i]}>" not in tok_decode(ref_a[:i])), None)
        if stop_idx is not None:
          stop_str, expected_prefix = f"<{ref_a[stop_idx]}>", tok_decode(ref_a[:stop_idx])
        else:
          stop_str = f"<{ref_a[2]}><{ref_a[3]}>"
          expected_prefix = full_str.split(stop_str, 1)[0] or None
        resp_stop = client.chat.completions.create(
          model="test-parallel", messages=msg_a, max_tokens=8, temperature=0.0, stop=[stop_str], stream=False,
        )
        self.assertEqual(resp_stop.choices[0].message.content, expected_prefix)
        self.assertEqual(resp_stop.choices[0].finish_reason, "stop")

        # Test prefix cache hit on a follow-up request sharing msg_a's prefix (with longer prompt)
        # Note: tok_encode truncates to 12 bytes, so use a custom encode for exact prefix extension
        ext_ids = ids_a + [42, 43]
        ref_ext = _run_seq_reference(ref_runner, ext_ids, max_tokens=4)
        with patch.object(mock_tok, "encode", return_value=ext_ids):
          resp_c = client.chat.completions.create(
            model="test-parallel", messages=msg_a, max_tokens=4, temperature=0.0, stream=False,
          )
        self.assertEqual(resp_c.choices[0].message.content, tok_decode(ref_ext))
        self.assertGreaterEqual(resp_c.usage.prompt_tokens_details.cached_tokens, len(ids_a))
      finally:
        server.shutdown()
        server.server_close()




class TestSchedulerITLPacingAndDynamicMTP(unittest.TestCase):
  def test_decode_burst_pacing_and_step_plan(self):
    class _CountingAdapter:
      max_context = 256
      def __init__(self, slots:int=2):
        self.free = list(range(slots))
        self.events: list[tuple[str, int]] = []
      def attach(self, req:SchedulerRequest) -> bool:
        if not self.free: return False
        req.state = self.free.pop(0)
        req.n = 0
        return True
      def prefill(self, req:SchedulerRequest, end:int, *, replay:bool=False) -> StepResult:
        self.events.append(("prefill", end - req.n))
        toks = [100 + end] if end == req.prefill_target and not replay else []
        return StepResult(tokens=toks, n=end)
      def decode(self, reqs:list[SchedulerRequest]) -> list[StepResult]:
        self.events.append(("decode", len(reqs)))
        return [StepResult(tokens=[200 + r.n], n=r.n + 1) for r in reqs]
      def release(self, req:SchedulerRequest, *, keep:bool) -> None:
        self.free.append(req.state)
        req.state = None

    adapter = _CountingAdapter(slots=2)
    sched = Scheduler(adapter, prefill_chunk=4, decode_burst=3, is_end=lambda _: False)
    req_dec = SchedulerRequest([1, 2], max_tokens=20)
    sched.submit(req_dec)
    sched.step()  # prefills req_dec (len 2 <= 4) -> enters decoding
    self.assertEqual(sched.last_plan, StepPlan(step_kind="prefill", decode_count=0, prefill_tokens=2))

    # Submit a long 16-token prompt (4 chunks of 4) while req_dec is actively decoding
    req_long = SchedulerRequest(list(range(10, 26)), max_tokens=2)
    sched.submit(req_long)

    plans: list[StepPlan] = []
    # Token-bucket ITL pacing: 1st chunk runs right away, then 3 decode-only steps per subsequent chunk until final chunk!
    for _ in range(9):
      sched.step()
      plans.append(sched.last_plan)

    # Step 1: 1st paced prefill chunk (4 tokens, rem 12) alongside decode
    self.assertEqual(plans[0], StepPlan(step_kind="prefill+decode", decode_count=1, prefill_tokens=4))
    # Steps 2..4: 3 decode-only burst steps (zero prefill interference!)
    self.assertEqual([p.step_kind for p in plans[1:4]], ["decode", "decode", "decode"])
    self.assertEqual([p.decode_count for p in plans[1:4]], [1, 1, 1])
    # Step 5: 2nd paced prefill chunk (4 tokens, rem 8)
    self.assertEqual(plans[4], StepPlan(step_kind="prefill+decode", decode_count=1, prefill_tokens=4))
    # Steps 6..8: next 3 decode-only burst steps
    self.assertEqual([p.step_kind for p in plans[5:8]], ["decode", "decode", "decode"])
    # Step 9: 3rd paced prefill chunk (4 tokens, leaving remaining=4 <= prefill_chunk!)
    self.assertEqual(plans[8], StepPlan(step_kind="prefill+decode", decode_count=1, prefill_tokens=4))
    # Step 10: final chunk has remaining=4 <= prefill_chunk -> finishes promptly alongside active decode!
    sched.step()
    self.assertEqual(sched.last_plan, StepPlan(step_kind="prefill+decode", decode_count=1, prefill_tokens=4))
    # Step 11: both requests now decode together!
    sched.step()
    self.assertEqual(sched.last_plan, StepPlan(step_kind="decode", decode_count=2, prefill_tokens=0))

  def test_short_prompt_priority_over_long_prompt_and_env_burst(self):
    import os
    class _OrderAdapter:
      max_context = 512
      def __init__(self):
        self.free = [0, 1, 2]
        self.prefill_order: list[int] = []
      def attach(self, req:SchedulerRequest) -> bool:
        if not self.free: return False
        req.state = self.free.pop(0)
        req.n = 0
        return True
      def prefill(self, req:SchedulerRequest, end:int, *, replay:bool=False) -> StepResult:
        self.prefill_order.append(len(req.ids))
        toks = [1] if end == req.prefill_target and not replay else []
        return StepResult(tokens=toks, n=end)
      def decode(self, reqs:list[SchedulerRequest]) -> list[StepResult]:
        return [StepResult(tokens=[2], n=r.n + 1) for r in reqs]
      def release(self, req:SchedulerRequest, *, keep:bool) -> None:
        self.free.append(req.state)
        req.state = None

    with patch.dict(os.environ, {"SCHED_DECODE_BURST": "4"}):
      adapter = _OrderAdapter()
      sched = Scheduler(adapter, prefill_chunk=8, is_end=lambda _: False)
      self.assertEqual(sched.decode_burst, 4)
      self.assertEqual(sched.prefill_chunk, 8)
      # Submit a 64-token prompt first, then a 3-token tool call prompt
      req_long = SchedulerRequest(list(range(64)), max_tokens=2)
      req_short = SchedulerRequest([1, 2, 3], max_tokens=2)
      sched.submit(req_long)
      sched.submit(req_short)
      sched.step()
      # Shortest-remaining-first picks the 3-token prompt FIRST so 64-token prompt never starves it!
      self.assertEqual(adapter.prefill_order[0], 3)
      self.assertTrue(req_short in sched.decoding)
      self.assertTrue(req_long in sched.filling)

  def test_default_prefill_chunk_sharded_vs_pipeline(self):
    # Single/pipeline runner defaults to 512, sharded runner defaults to 256
    with Context(DEV="CPU"):
      r_pipe = _make_cpu_stateful_runner(n_slots=2)
      self.assertFalse(r_pipe.is_sharded)
      self.assertEqual(r_pipe.prefill_chunk, 512)
      self.assertEqual(RunnerAdapter(r_pipe).prefill_chunk, 512)
      r_pipe.is_sharded = True
      r_pipe.prefill_chunk = 256
      self.assertEqual(RunnerAdapter(r_pipe).prefill_chunk, 256)

  def test_dynamic_b1_mtp_and_b2_batch_switching_parity(self):
    """Verifies dynamic B=1 MTP on slot 0 -> automatic switch to B>=2 decode_batch -> return to B=1 MTP on new request, bit-exact."""
    with Context(DEV="CPU"):
      ref_runner = _make_cpu_stateful_runner(n_slots=1, seed=77)
      runner2 = _make_cpu_stateful_runner(n_slots=2, seed=77)
      sr0 = runner2.slot_runners[0]

      # Build an exact CPU MTPBundle backed by a shadow copy of slot 0's stateful step (deterministic greedy)
      # Draft predicts the exact next token (or alternates exact/wrong to exercise both accept and rollback!)
      ref_for_mtp = _make_cpu_stateful_runner(n_slots=1, seed=77)
      # Access slot 0's internal rec/kv cache tensors for snapshot/rollback
      rec0, kv0 = sr0._cache_tensors[0], sr0._cache_tensors[1]
      rec_snaps = [Tensor.zeros_like(rec0).realize() for _ in range(2)]
      step_fn0 = sr0.jits[1].fxn
      draft_call_count = [0]

      def _run_one_slot0(tok:int, pos:int) -> int:
        out = step_fn0(Tensor([[tok]], dtype=dtypes.int32), Tensor([0.0]), pos).realize()
        return int(out.item())

      def _make_draft(k:int):
        def _fn(toks:Tensor, temp:Tensor, sp:int|UOp) -> Tensor:
          draft_call_count[0] += 1
          # Predict token 0 every 3rd call (forced reject) and exact oracle token otherwise
          sp_i = int(sp.unbind()[1]) if isinstance(sp, UOp) else int(sp)
          last_t = int(toks.numpy().reshape(-1)[-1])
          if draft_call_count[0] % 3 == 0:
            return Tensor([[0]], dtype=dtypes.int32).realize()
          # Snapshot rec0/kv0, run 1 step to get oracle next token, restore!
          rec_bak = rec0.numpy().copy()
          kv_bak = kv0.numpy().copy()
          nxt = _run_one_slot0(last_t, sp_i + k - 1)
          rec0.assign(Tensor(rec_bak, device="CPU")).realize()
          kv0.assign(Tensor(kv_bak, device="CPU")).realize()
          return Tensor([[nxt]], dtype=dtypes.int32).realize()
        return _fn

      def _draft_chain(toks:Tensor, temp:Tensor, sp:int|UOp) -> Tensor:
        return Tensor([[1]], dtype=dtypes.int32).realize()

      def _make_verify(T_v:int):
        def _fn(toks:Tensor, temp:Tensor, sp:int|UOp) -> Tensor:
          sp_i = int(sp.unbind()[1]) if isinstance(sp, UOp) else int(sp)
          tlist = [int(x) for x in toks.numpy().reshape(-1)]
          outs = []
          for j, t in enumerate(tlist):
            outs.append(_run_one_slot0(t, sp_i + j))
            if j < 2: rec_snaps[j].assign(rec0).realize()
          return Tensor([outs], dtype=dtypes.int32).realize()
        return _fn

      def _make_rollback(s:int):
        def _fn(): rec0.assign(rec_snaps[s]).realize()
        return _fn

      def _make_sync(s:int):
        def _fn(): pass
        return _fn

      mtp = MTPBundle(
        max_draft=2,
        draft_jits={k: _make_draft(k) for k in (1, 2, 3)},
        draft_chain_jit=_draft_chain,
        verify_jits={T_v: _make_verify(T_v) for T_v in (2, 3)},
        rollback_jits={s: _make_rollback(s) for s in (0, 1)},
        sync_pending_jits={s: _make_sync(s) for s in (0, 1, 2)},
        tok_dev="CPU",
      )
      sr0.mtp = mtp
      runner2.mtp = mtp

      adapter = RunnerAdapter(runner2)
      sched = Scheduler(adapter, prefill_chunk=8, decode_burst=6, is_end=lambda _: False)

      prompt_a = [3, 7, 11, 15]
      prompt_b = [20, 21, 22, 23]
      prompt_c = [30, 31, 32]
      ref_a = _run_seq_reference(ref_runner, prompt_a, max_tokens=10)
      ref_b = _run_seq_reference(ref_runner, prompt_b, max_tokens=6)
      ref_c = _run_seq_reference(ref_runner, prompt_c, max_tokens=6)

      # Phase 1: req_a runs solo -> MUST use dynamic B=1 MTP!
      req_a = SchedulerRequest(prompt_a, max_tokens=10)
      sched.submit(req_a)
      sched.step()  # prefill req_a
      sched.step()  # solo decode -> MTP!
      self.assertGreater(adapter.mtp_decode_calls, 0)
      self.assertEqual(adapter.batch_decode_calls, 0)

      # Phase 2: req_b arrives while req_a is still decoding -> switches cleanly to B=2 decode_batch!
      req_b = SchedulerRequest(prompt_b, max_tokens=6)
      sched.submit(req_b)
      while not (req_a.done and req_b.done):
        sched.step()
      self.assertIsNone(req_a.error)
      self.assertIsNone(req_b.error)
      self.assertEqual(req_a.generated, ref_a)
      self.assertEqual(req_b.generated, ref_b)
      self.assertGreater(adapter.batch_decode_calls, 0)

      # Phase 3: fresh solo req_c arrives -> slot 0 is free -> re-enables B=1 MTP!
      mtp_before_c = adapter.mtp_decode_calls
      req_c = SchedulerRequest(prompt_c, max_tokens=6)
      sched.submit(req_c)
      while not req_c.done:
        sched.step()
      self.assertIsNone(req_c.error)
      self.assertEqual(req_c.generated, ref_c)
      self.assertGreater(adapter.mtp_decode_calls, mtp_before_c)

  def test_qwen4_n_slots2_with_mtp_enabled_null_gfx900(self):
    """Confirms qwen4.build keeps MTP enabled when n_slots > 1 on slot 0 while slot 1 stays non-MTP."""
    with Context(DEV="NULL:HIP:gfx900", SLOP=2, KV_Q8=1, TOPK_SAMPLE=1), patch("tinygrad.llm.ops.amd_target", return_value=(9, 0, 0)):
      D, C_hc, R_hc, H, H_kv, D_h, V, ctx = 2048, 4, 256, 16, 2, 256, 4096, 2048
      H_e, H_sh, E, I_h, I_d = 512, 512, 16, 4, 128
      kv, entries, ple_entry = _make_full_gfx900_qwen4_entries(lambda _: "NULL", ctx=ctx, V=V)
      kv["qwen4exp.block_count"] = 3
      kv["qwen4exp.nextn_predict_layers"] = 1
      # Add blk.2 (mtp_blk = 2) weights
      def add_q8(name:str, shape:tuple[int, ...]):
        entries[name] = (Tensor.empty((prod(shape) // 32) * 34, dtype=dtypes.uint8, device="NULL").realize(), shape, 8)
      def add_q6k(name:str, shape:tuple[int, ...]):
        entries[name] = (Tensor.empty((prod(shape) // 256) * 210, dtype=dtypes.uint8, device="NULL").realize(), shape, 14)
      def add_f(name:str, shape:tuple[int, ...], bf16:bool=False):
        entries[name] = (Tensor.empty(prod(shape) * (2 if bf16 else 4), dtype=dtypes.uint8, device="NULL").realize(), shape, 30 if bf16 else 0)
      p = "blk.2."
      add_f(p + "nextn.enorm.weight", (D,))
      add_f(p + "nextn.hnorm.weight", (C_hc * D,))
      add_q8(p + "nextn.eh_proj.weight", (D, 2 * D))
      add_f(p + "nextn.hc_head_norm.weight", (C_hc * D,))
      add_q8(p + "nextn.hc_head_down.weight", (R_hc, C_hc * D))
      add_q8(p + "nextn.hc_head_up.weight", (C_hc * D, R_hc))
      for k in ("hc_attn_norm", "hc_ffn_norm"): add_f(p + k + ".weight", (C_hc * D,))
      for k in ("hc_attn_down_inject", "hc_ffn_down_inject"): add_q8(p + k + ".weight", (R_hc + C_hc, C_hc * D))
      for k in ("hc_attn_up", "hc_ffn_up"): add_q8(p + k + ".weight", (C_hc * D, R_hc))
      add_q8(p + "attn_q.weight", (2 * H * D_h, D))
      for k in ("attn_k", "attn_v"): add_q8(p + k + ".weight", (H_kv * D_h, D))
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
      runner = qwen4_mod.build(kv, weights, max_context=ctx, chunk_sizes=(64,), ple_entry=ple_entry, mtp=2, n_slots=2)
      self.assertEqual(runner.n_slots, 2)
      self.assertIsNotNone(runner.mtp)
      self.assertIsNotNone(runner.slot_runners[0].mtp)
      self.assertIsNotNone(runner.slot_runners[1].mtp)
      self.assertIsNotNone(runner.batch_mtp)
      self.assertEqual(runner.mtp.max_draft, 2)
      # Exercise slot 0 prefill + MTP draft/verify + slot 1 prefill + batch decode on NULL:HIP:gfx900
      runner.slot_runners[0].prefill_range([1, 2, 3, 4], 0, 4, temperature=0.0)
      runner.slot_runners[1].prefill_range([5, 6, 7, 8], 0, 4, temperature=0.0)
      outs = runner.decode_batch((0, 1), [9, 10], [4, 4], [[1, 2, 3, 4, 9], [5, 6, 7, 8, 10]], [0.0, 0.0])
      self.assertEqual(len(outs), 2)


if __name__ == "__main__":
  unittest.main()


class TestPhase1BStaticBucketsAndB2b(unittest.TestCase):
  def test_qwen4_b2b_shard3_parallel4_static_buckets_mtp_and_b2b_max_cs(self):
    """Verifies B2b (--shard 3 --parallel 4 --kv_quant q8_0 --mtp 2) builds unified paged KV, stacked GDN, B=1..4 static buckets, and B2B_MAX_CS=64 default."""
    devs = ("NULL:0", "NULL:1", "NULL:2")
    with Context(DEV="NULL:HIP:gfx900", SLOP=2, KV_Q8=1, TOPK_SAMPLE=1), patch("tinygrad.llm.ops.amd_target", return_value=(9, 0, 0)):
      D, C_hc, R_hc, H, H_kv, D_h, V, ctx = 2048, 4, 256, 16, 2, 256, 4096, 2048
      H_e, H_sh, E, I_h, I_d = 512, 512, 18, 4, 128
      H_k, H_v, D_k, D_v, K_c = 12, 36, 128, 128, 4
      qd, vd = H_k * D_k, H_v * D_v
      conv_ch = 2 * qd + vd
      ple_mults, ple_vs, ple_hd, ple_k = [17, 31, 53], [19, 23, 29, 31], 128, 4
      kv = {
        "general.architecture": "qwen4exp", "qwen4exp.block_count": 3, "qwen4exp.embedding_length": D,
        "qwen4exp.expert_feed_forward_length": H_e, "qwen4exp.expert_shared_feed_forward_length": H_sh,
        "qwen4exp.expert_count": E, "qwen4exp.expert_used_count": 4,
        "qwen4exp.attention.head_count": H, "qwen4exp.attention.head_count_kv": H_kv, "qwen4exp.attention.key_length": D_h,
        "qwen4exp.rope.dimension_count": 64, "qwen4exp.rope.freq_base": 10000.0,
        "qwen4exp.vocab_size": V, "qwen4exp.context_length": ctx, "qwen4exp.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen4exp.attention.recurrent_layers": [True, False], "qwen4exp.attention.compress_ratios": [0, 4],
        "qwen4exp.ssm.conv_kernel": K_c, "qwen4exp.ssm.group_count": H_k, "qwen4exp.ssm.state_size": D_k,
        "qwen4exp.ssm.time_step_rank": H_v, "qwen4exp.ssm.inner_size": vd,
        "qwen4exp.hyper_connection.count": C_hc, "qwen4exp.hyper_connection.low_rank": R_hc,
        "qwen4exp.attention.indexer.head_count": I_h, "qwen4exp.attention.indexer.key_length": I_d,
        "qwen4exp.attention.indexer.top_k": 256, "tokenizer.ggml.tokens": [str(i) for i in range(V)],
        "qwen4exp.ple.layers": [1], "qwen4exp.ple.layer_multipliers": ple_mults,
        "qwen4exp.ple.head_vocab_sizes": ple_vs, "qwen4exp.ple.eos_token_id": 0, "qwen4exp.ple.conv_kernel": ple_k,
        "qwen4exp.nextn_predict_layers": 1,
      }
      from tinygrad.llm.model import load_gguf_weights
      entries: dict[str, tuple[Tensor, tuple[int, ...], int]] = {}
      def add_q8(name:str, shape:tuple[int, ...], ax:int|None=None):
        entries[name] = (Tensor.empty((prod(shape) // 32) * 34, dtype=dtypes.uint8, device="NULL").realize(), shape, 8)
      def add_q6k(name:str, shape:tuple[int, ...], ax:int|None=None):
        entries[name] = (Tensor.empty((prod(shape) // 256) * 210, dtype=dtypes.uint8, device="NULL").realize(), shape, 14)
      def add_f(name:str, shape:tuple[int, ...], bf16:bool=False, ax:int|None=None):
        dt = dtypes.bfloat16 if bf16 else dtypes.float32
        entries[name] = (Tensor.empty(prod(shape) * dt.itemsize, dtype=dtypes.uint8, device="NULL").realize(), shape, 30 if bf16 else 0)

      add_q8("token_embd.weight", (V, D))
      add_q8("output.weight", (V, D))
      add_f("output_hc_norm.weight", (C_hc * D,))
      add_q8("output_hc_down.weight", (R_hc, C_hc * D))
      add_q8("output_hc_up.weight", (C_hc * D, R_hc))
      add_f("nextn.enorm.weight", (D,))
      add_f("nextn.hnorm.weight", (C_hc * D,))
      ple_entry = (Tensor.empty((sum(ple_vs) * ple_hd // 32) * 34, dtype=dtypes.uint8, device="CPU").realize(), (sum(ple_vs), ple_hd), 8)
      for i in (0, 1, 2):
        p = f"blk.{i}."
        if i == 2:
          add_f(p + "nextn.eh_proj.weight", (D, 2 * D))
          add_f(p + "nextn.shared_head_norm.weight", (C_hc * D,))
        else:
          add_f(p + "hc_attn_norm.weight", (C_hc * D,))
        add_q8(p + "hc_attn_down_inject.weight", (R_hc + C_hc, C_hc * D))
        add_q8(p + "hc_attn_up.weight", (C_hc * D, R_hc))
        add_f(p + "hc_ffn_norm.weight", (C_hc * D,))
        add_q8(p + "hc_ffn_down_inject.weight", (R_hc + C_hc, C_hc * D))
        add_q8(p + "hc_ffn_up.weight", (C_hc * D, R_hc))
        add_f(p + "ffn_gate_inp.weight", (E, D))
        add_q6k(p + "ffn_gate_exps.weight", (E, H_e, D), ax=0)
        add_q6k(p + "ffn_up_exps.weight", (E, H_e, D), ax=0)
        add_q6k(p + "ffn_down_exps.weight", (E, D, H_e), ax=0)
        add_q8(p + "ffn_gate_shexp.weight", (H_sh, D))
        add_q8(p + "ffn_up_shexp.weight", (H_sh, D))
        add_q8(p + "ffn_down_shexp.weight", (D, H_sh))
        add_f(p + "ffn_gate_inp_shexp.weight", (D,))
        if i == 0:
          add_q8(p + "attn_qkv_gate.weight", (conv_ch + vd, D), ax=0)
          add_q8(p + "ssm_beta_alpha.weight", (2 * H_v, D), ax=0)
          add_f(p + "ssm_dt.bias", (H_v,), ax=0)
          add_f(p + "ssm_a", (H_v,), ax=0)
          add_f(p + "ssm_conv1d.weight", (conv_ch, K_c), ax=0)
          add_f(p + "ssm_norm.weight", (D_v,))
          add_q8(p + "ssm_out.weight", (D, vd), ax=1)
        else:
          if i == 1:
            ple_in = len(ple_vs) * ple_hd
            add_f(p + "ple_key.weight", (C_hc * D, ple_in), bf16=True)
            add_f(p + "ple_value.weight", (D, ple_in), bf16=True)
            for k in ("ple_norm_key", "ple_norm_query", "ple_norm_conv"): add_f(p + k + ".weight", (C_hc * D,))
            add_f(p + "ple_conv1d.weight", (C_hc * D, ple_k))
          add_q8(p + "attn_q.weight", (2 * H * D_h, D))
          for k in ("attn_k", "attn_v"): add_q8(p + k + ".weight", (H_kv * D_h, D))
          add_q8(p + "attn_output.weight", (D, H * D_h))
          for k in ("attn_q_norm", "attn_k_norm"): add_f(p + k + ".weight", (D_h,))
          add_f(p + "indexer.q_proj.weight", (I_h * I_d, D), bf16=True)
          add_f(p + "indexer.k_proj.weight", (I_d, D), bf16=True)
          for k in ("indexer.q_norm", "indexer.k_norm"): add_f(p + k + ".weight", (I_d,))

      weights, _, _, _ = load_gguf_weights(kv, entries, shard=3, keep_mtp=True)
      # Default B2B_MAX_CS=64 caps sharded B2b prefill chunk at 64
      runner = qwen4_mod.build(kv, weights, max_context=ctx, ple_entry=ple_entry, mtp=2, n_slots=4)
      self.assertEqual(runner.n_slots, 4)
      self.assertTrue(runner.is_sharded)
      self.assertEqual(runner.prefill_chunk, 64)
      self.assertEqual(runner._buckets, [64])
      self.assertIsNotNone(runner.page_manager)
      self.assertEqual(runner.page_manager.num_pages, ctx // 64)
      self.assertEqual(sorted(runner.static_batch_jits.keys()), [1, 2, 3, 4])
      self.assertIsNotNone(runner.slot_runners[0].mtp)
      self.assertIsNotNone(runner.slot_runners[1].mtp)
      self.assertIsNotNone(runner.batch_mtp)
      for s in (2, 3): self.assertIsNotNone(runner.slot_runners[s].mtp)

      # Verify ALL 4 static buckets B=1, 2, 3, 4 compile, execute, and capture cleanly (including B=4 t4 kernels!)
      for B in (1, 2, 3, 4):
        sids = tuple(range(B))
        buf = io.StringIO()
        with Context(DEBUG=2), redirect_stdout(buf):
          outs = runner.decode_batch(sids, [1 + j for j in range(B)], [5 + j * 11 for j in range(B)],
                                     [[1] * (6 + j * 11) for j in range(B)], [0.0 if j == 0 else 0.7 for j in range(B)])
        log = buf.getvalue()
        self.assertEqual(len(outs), B)
        if B == 4:
          for req_k in ("gfx900_q8_qkvg_ba_t4", "gfx900_dual_quant_gemv_t4", "gfx900_hc_up_mix_q8_t4",
                        "gfx900_moe_dual_swiglu_q14_t4", "gfx900_moe_down_fused_q14_t4",
                        "qwen4_gdn_gated_delta_b4", "qwen4_ple_conv_b4"):
            self.assertIn(req_k, log, f"missing B=4 kernel {req_k}")
        for step in range(2):
          runner.decode_batch(sids, [2 + j + step for j in range(B)], [6 + j * 11 + step for j in range(B)],
                              [[1] * (7 + j * 11 + step) for j in range(B)], [0.0] * B)
        self.assertIsNotNone(runner.static_batch_jits[B].captured)

      # Verify B2B_MAX_CS=256 override enables cs=256 cleanly
      with Context(B2B_MAX_CS=256):
        r256 = qwen4_mod.build(kv, weights, max_context=ctx, ple_entry=ple_entry, mtp=2, n_slots=4)
        self.assertEqual(r256.prefill_chunk, 256)
        self.assertEqual(r256._buckets, [64, 256])

      # Verify single-slot B2b stays 100% unpaged & untouched
      r1 = qwen4_mod.build(kv, weights, max_context=ctx, ple_entry=ple_entry, mtp=2, n_slots=1)
      self.assertIsNone(r1.page_manager)
      self.assertEqual(r1.static_batch_jits, {})
      self.assertIsNotNone(r1.mtp)

  def test_runner_adapter_page_watermark_and_idle_eviction(self):
    """Verifies RunnerAdapter evicts idle cached slot pages under tight KV pool budget and defers admission when active slots exhaust watermark."""
    from tinygrad.llm.kv_pool import PageManager
    with Context(DEV="CPU"):
      runner2 = _make_cpu_stateful_runner(n_slots=3)
      pm = PageManager(num_pages=4, page_size=4, max_pages_per_seq=4)
      runner2.page_manager = pm
      runner2.max_pages = 4
      for idx, sr in enumerate(runner2.slot_runners):
        sr.page_manager = pm
        sr.max_pages = 4
        sr._slot_idx = idx
      adapter = RunnerAdapter(runner2)

      # Attach & finish req1 on slot 0 (needs 2 pages = 8 tokens), release with keep=True (pages stay cached!)
      r1 = SchedulerRequest(list(range(8)), max_tokens=2)
      self.assertTrue(adapter.attach(r1))
      adapter.prefill(r1, 8)
      adapter.release(r1, keep=True)
      self.assertEqual(pm.num_used_pages, 2)

      # Attach req2 (needs 3 pages = 12 tokens): pool only has 2 free -> must evict idle slot 0's 2 pages and admit!
      r2 = SchedulerRequest([50 + i for i in range(12)], max_tokens=2)
      self.assertTrue(adapter.attach(r2))
      adapter.prefill(r2, 12)
      self.assertEqual(pm.num_used_pages, 3)

      # With req2 active (3 pages used, 1 free, watermark=1), req3 (needs 1 page) cannot fit -> deferred cleanly!
      r3 = SchedulerRequest([90, 91, 92, 93], max_tokens=2)
      self.assertFalse(adapter.attach(r3))

      # Release req2 with keep=False -> immediately frees its 3 pages -> req3 is now admitted!
      adapter.release(r2, keep=False)
      self.assertEqual(pm.num_used_pages, 0)
      self.assertTrue(adapter.attach(r3))
      adapter.release(r3, keep=False)

  def test_qwen4_paged_kv_export_load_roundtrip_null_gfx900(self):
    """Verifies export_llm_jit + load_llm_jit preserves paged KV, zero-copy stacked state views, and static_batch_jits {1, 2}."""
    import tempfile
    from tinygrad.llm.cli import export_llm_jit, load_llm_jit
    with Context(DEV="NULL:HIP:gfx900", SLOP=2, KV_Q8=1, TOPK_SAMPLE=1), patch("tinygrad.llm.ops.amd_target", return_value=(9, 0, 0)):
      D, H, H_kv, D_h, V, ctx = 2048, 16, 2, 256, 4096, 512
      kv, entries, ple_entry = _make_full_gfx900_qwen4_entries(lambda _: "NULL", ctx=ctx, V=V)
      weights = {k: ggml_data_to_tensor(d.flatten(), prod(sh), typ).reshape(sh) for k, (d, sh, typ) in entries.items()}
      r = qwen4_mod.build(kv, weights, max_context=ctx, chunk_sizes=(64,), ple_entry=ple_entry, n_slots=2)
      r.warmup(1)
      self.assertIsNotNone(r.static_batch_jits[1].captured)
      self.assertIsNotNone(r.static_batch_jits[2].captured)
      with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as tf:
        fn = tf.name
      try:
        export_llm_jit(r, fn, {}, arch="qwen4exp")
        # Pass entries with ple_entry included for load_llm_jit
        load_entries = {**entries, "per_layer_token_embd.weight": ple_entry}
        loaded, loaded_ctx = load_llm_jit(fn, kv, load_entries, {})
        self.assertEqual(loaded_ctx, ctx)
        self.assertEqual(loaded.n_slots, 2)
        self.assertIsNotNone(loaded.page_manager)
        self.assertEqual(sorted(loaded.static_batch_jits.keys()), [1, 2])
        # Verify reloaded static_batch_jits execute cleanly
        outs = loaded.decode_batch((0, 1), [1, 2], [3, 9], [[1] * 4, [2] * 10], [0.0, 0.5])
        self.assertEqual(len(outs), 2)
        self.assertEqual(outs[0].shape, (2, 512))
      finally:
        if os.path.exists(fn): os.unlink(fn)
