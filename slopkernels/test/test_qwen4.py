from __future__ import annotations
import ast, functools, pathlib, tempfile, unittest
from typing import Callable
from unittest.mock import patch
import numpy as np
from tinygrad import Context, Device, Tensor, dtypes, nn
from tinygrad.engine.jit import jit_load, jit_save
from tinygrad.helpers import DEV, unwrap
from tinygrad.llm.gguf import GGUFPackedTable
from tinygrad.llm.model import PLEConfig, Transformer
from tinygrad.llm.runner import LLMRunner
from tinygrad.renderer.cstyle import HIPRenderer
from slopkernels.models import qwen4 as qwen4_mod
from slopkernels.specs.ops import finalize_logits
from slopkernels.specs.qwen4 import Qwen4Config, qwen4_spec

def _require_rdna(tc:unittest.TestCase, n_dev:int=1) -> None:
  dev = Tensor.empty(1).device
  if not isinstance(dev, str) or dev.split(":")[0] != "AMD": tc.skipTest("RDNA3/4 HIP renderer required")
  t = getattr(Device[dev], "target", None)
  if t is None or t[0] not in (11, 12) or not isinstance(Device[dev].renderer, HIPRenderer): tc.skipTest("RDNA3/4 HIP renderer required")
  for i in range(1, n_dev):
    try: Device[f"AMD:{i}"]
    except Exception: tc.skipTest(f"{n_dev} AMD GPUs required")

def _spy_logits(vocab_size:int):
  orig, buf = qwen4_mod.sample, Tensor.empty(1, vocab_size, dtype=dtypes.float32).realize()
  def _s(lg:Tensor, temp:Tensor, vs:int, scale:float=1.0, softcap:float=0.0) -> Tensor:
    st = buf.assign(finalize_logits(lg, vs, scale, softcap)[:, :vs]).uop
    return Tensor(orig(lg, temp, vs, scale, softcap).uop.after(st))
  return patch.object(qwen4_mod, "sample", _s), buf

def _make_qwen4_entries(rng:np.random.Generator, ctx:int=96, top_k:int=16, use_ple:bool=True, n_heads:int=2, n_kv:int=1, E:int=20, K_e:int=4):
  D, C_hc, R_hc, H, H_kv, D_h, R_d = 64, 4, 32, n_heads, n_kv, 128, 32
  H_k, H_v, D_k, D_v, K_c = 1, 2, 32, 32, 4
  H_e, H_sh = 32, 32
  I_h, I_d, kp = 2, 64, 4
  V, PV, n_blk = 60, 64, 2
  qd, vd = H_k * D_k, H_v * D_v
  conv_ch = 2 * qd + vd
  ple_mults, ple_vs, ple_hd, ple_k = [17, 31, 53], [19, 23, 29, 31], 16, 4

  kv: dict = {
    "general.architecture": "qwen4exp", "qwen4exp.block_count": n_blk, "qwen4exp.embedding_length": D,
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
  }
  entries, w_ref = {}, {}

  def add_q(name:str, shape:tuple[int, ...], scale:float=0.02):
    n_el = int(np.prod(shape))
    raw = np.zeros((n_el // 32, 34), dtype=np.uint8)
    raw[:, :2] = np.array([scale], dtype=np.float16).view(np.uint8)
    q = rng.integers(-40, 40, size=(n_el // 32, 32), dtype=np.int8)
    raw[:, 2:] = q.view(np.uint8)
    w_ref[name] = Tensor((q.astype(np.float32) * np.float32(np.float16(scale))).reshape(shape), device="CPU").realize()
    entries[name] = (Tensor(raw.reshape(-1), device="CPU").realize(), shape, 8)

  def add_f(name:str, shape:tuple[int, ...], mean:float=1.0, std:float=0.08, bf16:bool=False):
    arr = rng.normal(mean, std, shape).astype(np.float32)
    if bf16:
      raw16 = (arr.view(np.uint32) >> 16).astype(np.uint16)
      f32 = (raw16.astype(np.uint32) << 16).view(np.float32)
      w_ref[name] = Tensor(f32, device="CPU").realize()
      entries[name] = (Tensor(raw16.view(np.uint8).reshape(-1), device="CPU").realize(), shape, 30)
    else:
      w_ref[name] = Tensor(arr if len(shape) == 2 else arr.astype(np.float16).astype(np.float32), device="CPU").realize()
      entries[name] = (Tensor(arr.view(np.uint8).reshape(-1), device="CPU").realize(), shape, 0)

  add_q("token_embd.weight", (PV, D))
  add_q("output.weight", (PV, D))
  add_f("output_hc_norm.weight", (C_hc * D,))
  add_q("output_hc_down.weight", (R_hc, C_hc * D))
  add_q("output_hc_up.weight", (C_hc * D, R_hc))

  ple_ref: Tensor|None = None
  if use_ple:
    kv.update({"qwen4exp.ple.layers": [1], "qwen4exp.ple.layer_multipliers": ple_mults,
               "qwen4exp.ple.head_vocab_sizes": ple_vs, "qwen4exp.ple.eos_token_id": 0, "qwen4exp.ple.conv_kernel": ple_k})
    n_rows = sum(ple_vs)
    ple_arr = rng.normal(0.0, 0.2, (n_rows, ple_hd)).astype(np.float32)
    ple_ref = Tensor(ple_arr, device="CPU").realize()
    entries["per_layer_token_embd.weight"] = (Tensor(ple_arr.view(np.uint8).reshape(-1), device="CPU").realize(), (n_rows, ple_hd), 0)

  for i in range(n_blk):
    p = f"blk.{i}."
    for k in ("hc_attn_norm", "hc_ffn_norm"): add_f(p + k + ".weight", (C_hc * D,))
    for k in ("hc_attn_down_inject", "hc_ffn_down_inject"): add_q(p + k + ".weight", (R_hc + C_hc, C_hc * D))
    for k in ("hc_attn_up", "hc_ffn_up"): add_q(p + k + ".weight", (C_hc * D, R_hc))
    add_f(p + "ffn_gate_inp.weight", (E, D), 0.0, 0.2)
    add_q(p + "ffn_gate_exps.weight", (E, H_e, D))
    add_q(p + "ffn_up_exps.weight", (E, H_e, D))
    add_q(p + "ffn_down_exps.weight", (E, D, H_e))
    add_q(p + "ffn_gate_shexp.weight", (H_sh, D))
    add_q(p + "ffn_up_shexp.weight", (H_sh, D))
    add_q(p + "ffn_down_shexp.weight", (D, H_sh))
    add_f(p + "ffn_gate_inp_shexp.weight", (D,), 0.0, 0.2)
    if i == 0:
      add_q(p + "attn_qkv_gate.weight", (conv_ch + vd, D))
      add_q(p + "ssm_beta_alpha.weight", (2 * H_v, D))
      add_f(p + "ssm_dt.bias", (H_v,), 0.0, 0.2)
      add_f(p + "ssm_a", (H_v,), -0.5, 0.1)
      add_f(p + "ssm_conv1d.weight", (conv_ch, K_c), 0.0, 0.2)
      add_f(p + "ssm_norm.weight", (D_v,))
      add_q(p + "ssm_out.weight", (D, vd))
    else:
      if use_ple:
        ple_in = len(ple_vs) * ple_hd
        add_f(p + "ple_key.weight", (C_hc * D, ple_in), 0.0, 0.1, bf16=True)
        add_f(p + "ple_value.weight", (D, ple_in), 0.0, 0.1, bf16=True)
        for k in ("ple_norm_key", "ple_norm_query", "ple_norm_conv"): add_f(p + k + ".weight", (C_hc * D,))
        add_f(p + "ple_conv1d.weight", (C_hc * D, ple_k), 0.0, 0.2)
      add_q(p + "attn_q.weight", (2 * H * D_h, D))
      for k in ("attn_k", "attn_v"): add_q(p + k + ".weight", (H_kv * D_h, D))
      add_q(p + "attn_output.weight", (D, H * D_h))
      for k in ("attn_q_norm", "attn_k_norm"): add_f(p + k + ".weight", (D_h,))
      add_f(p + "indexer.q_proj.weight", (I_h * I_d, D), 0.0, 0.2, bf16=True)
      add_f(p + "indexer.k_proj.weight", (I_d, D), 0.0, 0.2, bf16=True)
      for k in ("indexer.q_norm", "indexer.k_norm"): add_f(p + k + ".weight", (I_d,))
  return kv, entries, w_ref, ple_ref

class TestQwen4TrackA(unittest.TestCase):
  def test_qwen4_spec_smoke(self):
    kv, _, w_ref, ple_ref = _make_qwen4_entries(np.random.default_rng(401), ctx=16, top_k=8, use_ple=True)
    cfg = Qwen4Config.from_kv(kv, w_ref, max_context=16)
    with Context(DEV="CPU"):
      out = qwen4_spec(Tensor([[1, 2]], dtype=dtypes.int32, device="CPU"), w_ref, cfg, ple_table=ple_ref).numpy()
    self.assertEqual(out.shape, (1, 2, 64))
    self.assertTrue(np.isfinite(out[:, :, :cfg.vocab_size]).all())

  @unittest.skipIf(DEV.interface.startswith("MOCK"), "slow on MOCKGPU")
  def test_qwen4_qsa_ple_equiv_to_spec(self):
    _require_rdna(self)
    kv, entries, w_ref, ple_ref = _make_qwen4_entries(np.random.default_rng(401), ctx=96, top_k=16, use_ple=True)
    cfg = Qwen4Config.from_kv(kv, w_ref, max_context=96)
    spy, lg_buf = _spy_logits(cfg.vocab_size)
    with patch("tinygrad.llm.model.gguf_parse", side_effect=lambda *_: (kv, dict(entries))), spy, Context(SLOP=2):
      model, _ = Transformer.from_gguf("fake.gguf", max_context=96)
      assert isinstance(model, LLMRunner)
      self.assertTrue(model.recurrent)
      self.assertEqual(sorted(model.jits), [1, 32])
      self.assertEqual(len(model.ple_writes), 1)
      # Last cache entry is the CPU uint8 PLE row buffer (matches cli.py --export / --jit)
      self.assertEqual((model.caches[-1].device, model.caches[-1].dtype), ("CPU", dtypes.uint8))
      # Multi-chunk prefill (32 + 8 = 40 tokens, exercises QSA topk + PLE conv + GDN + MoE topk_indices) + 3 decode steps
      prompt = [int(x) for x in np.random.default_rng(14).integers(0, cfg.vocab_size, size=40)]
      got, checks = list(prompt), []
      gen = model.generate(got, temperature=0.0)
      for i in range(4):
        tok = next(gen)
        checks.append((len(prompt) - 1 + i, tok, lg_buf.numpy()[0].copy()))
      # Prefix reuse on extension + full reset on divergence
      self.assertEqual((model.get_start_pos(got + [5]), model.get_start_pos(prompt[:7])), (len(got) - 1, 0))
      seq = list(got)
      for extra in ([5, 6, 7], [8, 9]):
        seq = seq + extra
        tok = next(model.generate(list(seq), temperature=0.0))
        checks.append((len(seq) - 1, tok, lg_buf.numpy()[0].copy()))
        seq = seq + [tok]
      # start_pos == 0 reset must reproduce first run identically
      tok_reset = next(model.generate(list(prompt), temperature=0.0))
      lg_reset = lg_buf.numpy()[0].copy()
      # Native PR #19979 jit_save / jit_load + PLEConfig.write_rows round-trip (exact cli.py --export / --jit flow)
      with tempfile.TemporaryDirectory() as td:
        fn = pathlib.Path(td) / "qwen4.safetensors"
        caches = [Tensor(u.storage_base) for u in model.caches]
        meta = {"llm": str((model.max_context, model.n_draft, [(t.shape, t.dtype.name, t.device) for t in caches]))}
        jit_save({str(cs): j for cs, j in model.jits.items()}, str(fn), meta, refs={"caches": caches})
        max_ctx, n_draft, shapes = ast.literal_eval(nn.state.safe_load_metadata(fn)[2]["__metadata__"]["llm"])
        new_caches = [Tensor.zeros(sh, dtype=dt, device=dev) for sh, dt, dev in shapes]
        jits = jit_load(str(fn), refs={"caches": new_caches})
        ple_entry = entries["per_layer_token_embd.weight"]
        ple = PLEConfig.from_kv(kv, ple_entry[1][1])
        ple_writes: list[Callable] = []
        for i, rows in zip(ple.layers, new_caches[-len(ple.layers):]):
          (table := GGUFPackedTable(ple_entry)).rows = rows
          ple_writes.append(functools.partial(unwrap(ple.layer(i)).write_rows, table, max_ctx))
        loaded = LLMRunner({int(cs): j for cs, j in jits.items()}, {"jit": Tensor(fn)}, max_ctx, recurrent=True,
                           caches=new_caches, ple_writes=ple_writes, n_draft=n_draft, vocab_size=cfg.vocab_size)
        loaded_gen = loaded.generate(list(prompt), temperature=0.0)
        loaded_toks = [next(loaded_gen) for _ in range(4)]
      self.assertEqual(loaded_toks, [c[1] for c in checks[:4]])

    ref_lg = qwen4_spec(Tensor([seq[:-1]], dtype=dtypes.int32, device="CPU"), w_ref, cfg, ple_table=ple_ref)[0, :, :cfg.vocab_size].numpy()
    for pos, tok, got_lg in checks:
      np.testing.assert_allclose(got_lg, ref_lg[pos], rtol=2e-2, atol=5e-2)
      self.assertLess(float(ref_lg[pos].max() - ref_lg[pos, tok]), 0.05)
    self.assertEqual(tok_reset, checks[0][1])
    np.testing.assert_allclose(lg_reset, checks[0][2], rtol=1e-5, atol=1e-5)
    self.assertTrue(all(j.cnt >= 3 for j in model.jits.values()))

  @unittest.skipIf(DEV.interface.startswith("MOCK"), "slow on MOCKGPU")
  def test_qwen4_flash_attn_no_ple_equiv_to_spec(self):
    _require_rdna(self)
    kv, entries, w_ref, _ = _make_qwen4_entries(np.random.default_rng(402), ctx=32, top_k=32, use_ple=False)
    cfg = Qwen4Config.from_kv(kv, w_ref, max_context=32)
    spy, lg_buf = _spy_logits(cfg.vocab_size)
    with patch("tinygrad.llm.model.gguf_parse", side_effect=lambda *_: (kv, dict(entries))), spy, Context(SLOP=2):
      model, _ = Transformer.from_gguf("fake.gguf", max_context=32)
      self.assertEqual(len(model.ple_writes), 0)
      prompt = [int(x) for x in np.random.default_rng(17).integers(0, cfg.vocab_size, size=10)]
      got, checks = list(prompt), []
      gen = model.generate(got, temperature=0.0)
      for i in range(4):
        tok = next(gen)
        checks.append((len(prompt) - 1 + i, tok, lg_buf.numpy()[0].copy()))
      # Warm & verify captured prefill JIT reuse + start_pos == 0 reset
      for _ in range(2):
        tok_r = next(model.generate(list(prompt), temperature=0.0))
        lg_r = lg_buf.numpy()[0].copy()

    ref_lg = qwen4_spec(Tensor([got[:-1]], dtype=dtypes.int32, device="CPU"), w_ref, cfg)[0, :, :cfg.vocab_size].numpy()
    for pos, tok, got_lg in checks:
      np.testing.assert_allclose(got_lg, ref_lg[pos], rtol=2e-2, atol=5e-2)
      self.assertLess(float(ref_lg[pos].max() - ref_lg[pos, tok]), 0.05)
    self.assertEqual(tok_r, checks[0][1])
    np.testing.assert_allclose(lg_r, checks[0][2], rtol=1e-5, atol=1e-5)
    self.assertTrue(all(j.cnt >= 3 for j in model.jits.values()))

  @unittest.skipIf(DEV.interface.startswith("MOCK"), "slow on MOCKGPU")
  def test_qwen4_shard2_equiv_to_spec(self):
    _require_rdna(self, n_dev=2)
    cases = (
      ("qsa_ple", 403, 16, 8, True, 4, 2),
      ("flash_no_ple_rep", 404, 16, 16, False, 2, 1),
    )
    for name, seed, ctx, top_k, use_ple, n_heads, n_kv in cases:
      with self.subTest(case=name):
        kv, entries, w_ref, ple_ref = _make_qwen4_entries(
          np.random.default_rng(seed), ctx=ctx, top_k=top_k, use_ple=use_ple, n_heads=n_heads, n_kv=n_kv, E=8, K_e=2)
        cfg = Qwen4Config.from_kv(kv, w_ref, max_context=ctx)
        spy, lg_buf = _spy_logits(cfg.vocab_size)
        with patch("tinygrad.llm.model.gguf_parse", side_effect=lambda *_: (kv, dict(entries))), spy, Context(SLOP=2):
          model, _ = Transformer.from_gguf("fake.gguf", max_context=ctx, shard=2)
          assert isinstance(model, LLMRunner)
          self.assertEqual(model.caches[0].axis, 2)
          prompt = [int(x) for x in np.random.default_rng(seed + 10).integers(0, cfg.vocab_size, size=4)]
          got, checks = list(prompt), []
          gen = model.generate(got, temperature=0.0)
          for i in range(2):
            tok = next(gen)
            checks.append((len(prompt) - 1 + i, tok, lg_buf.numpy()[0].copy()))
        ref_lg = qwen4_spec(Tensor([got[:-1]], dtype=dtypes.int32, device="CPU"), w_ref, cfg, ple_table=ple_ref)[0, :, :cfg.vocab_size].numpy()
        for pos, tok, got_lg in checks:
          np.testing.assert_allclose(got_lg, ref_lg[pos], rtol=2e-2, atol=5e-2)
          self.assertLess(float(ref_lg[pos].max() - ref_lg[pos, tok]), 0.05)

  def test_qwen4_pipe_3stage_hcq2(self):
    if Device.DEFAULT != "NULL" or Device["NULL"].renderer.__class__.__name__ != "HIPRenderer":
      self.skipTest("requires DEV=NULL:HIP:gfx900")
    from tinygrad.codegen import hcq2
    from tinygrad.uop.ops import Ops, UOp
    kv, entries, _, _ = _make_qwen4_entries(np.random.default_rng(405), ctx=2048, top_k=256, use_ple=True)
    kv["qwen4exp.block_count"] = 4
    kv["qwen4exp.attention.recurrent_layers"] = [True, False, True, False]
    kv["qwen4exp.attention.compress_ratios"] = [0, 4, 0, 4]
    for k, v in list(entries.items()):
      if k.startswith("blk.0."): entries["blk.2." + k[6:]] = v
      elif k.startswith("blk.1.") and ".ple_" not in k: entries["blk.3." + k[6:]] = v

    def bname(u:UOp) -> tuple[str, str]:
      while u.op in (Ops.INDEX, Ops.SHRINK, Ops.AFTER, Ops.BITCAST, Ops.CAST): u = u.src[0]
      nm = getattr(u.arg, "name", None) if u.arg is not None else None
      return (nm or u.op.name, str(u.device))

    def submits(b:UOp) -> list[UOp]:
      cs, s = [], b.src[0]
      while s.op is Ops.AFTER: cs, s = [s.src[0]] + cs, s.src[-1]
      return cs

    with (patch("tinygrad.llm.model.gguf_parse", side_effect=lambda *_: (kv, dict(entries))),
          patch("tinygrad.llm.ops.amd_target", return_value=(9, 0, 0)),
          patch("tinygrad.llm.ops.expert_moe", return_value=None),
          patch("slopkernels.models.check_supported", return_value=None),
          Context(SLOP=2, PIPE_OVERLAP=1, NULL_ALLOW_COPYOUT=1)):
      model, _ = Transformer.from_gguf("fake.gguf", max_context=2048, pipeline=(2, 1, 1))
      assert isinstance(model, LLMRunner)
      self.assertEqual(model._pipe_stages, 3)
      self.assertIsNotNone(model._pipe_stage_fxns)
      self.assertEqual(len(unwrap(model._pipe_stage_fxns)), 3)
      next(model.generate([1] * 1536, chunk_size=512, checkpoint=False))
      model._cached_tokens.clear()

      orig_merge = hcq2.merge_batch
      captured: dict[str, list[UOp]] = {"stage0": [], "stage1": [], "stage2": []}
      cur = [""]
      def spy_merge(batch, profile):
        res = orig_merge(batch, profile)
        if cur[0]: captured[cur[0]].append(res)
        return res

      pcs = next(iter(model._pipe_stage_jits))
      st_jits = model._pipe_stage_jits[pcs][0]
      v_sp, v_t = UOp.variable("start_pos", 0, model.max_context - 1), UOp.variable("toks", 1, pcs)
      inp = Tensor([[2] * pcs], dtype="int32")[:, :v_t.bind(pcs)].contiguous()
      temp_pf = Tensor([0.0], device=model._pipe_out_dev).realize()

      for sj in st_jits: sj.reset(); sj.cnt = 1
      with patch("tinygrad.codegen.hcq2.merge_batch", spy_merge), Context(SCACHE=0):
        cur[0] = "stage0"
        st0 = st_jits[0](inp, v_sp.bind(0))
        cur[0] = "stage1"
        st1 = st_jits[1](*(st0 if isinstance(st0, tuple) else (st0,)), v_sp.bind(0), v_t.bind(pcs))
        cur[0] = "stage2"
        st_jits[2](*(st1 if isinstance(st1, tuple) else (st1,)), temp_pf, v_sp.bind(0), v_t.bind(pcs))
        cur[0] = ""

      for b in captured["stage0"]:
        self.assertNotIn("NULL:1", b.arg.hcq.device)
        self.assertNotIn("NULL:2", b.arg.hcq.device)
      self.assertEqual(len(captured["stage1"]), 1)
      b1 = captured["stage1"][0]
      self.assertEqual(set(b1.arg.hcq.device), {"NULL", "NULL:1"})
      qs1 = {(c.src[1].device, c.src[1].arg.name): list(c.body.src) for c in submits(b1.body)}
      self.assertIn(("timeline", "NULL"), [bname(c.src[0]) for c in qs1[("NULL", "COPY:0")] if c.op is Ops.STORE])
      self.assertNotIn(("slots", "NULL:1"), [bname(c.src[0].src[0]) for c in qs1[("NULL", "COPY:0")] if c.op is Ops.BACKEDGE])
      self.assertEqual(len(captured["stage2"]), 1)
      b2 = captured["stage2"][0]
      self.assertNotIn("NULL", b2.arg.hcq.device)
      qs2 = {(c.src[1].device, c.src[1].arg.name): list(c.body.src) for c in submits(b2.body)}
      self.assertIn(("timeline", "NULL:1"), [bname(c.src[0]) for c in qs2[("NULL:1", "COPY:0")] if c.op is Ops.STORE])
      self.assertNotIn(("slots", "NULL:2"), [bname(c.src[0].src[0]) for c in qs2[("NULL:1", "COPY:0")] if c.op is Ops.BACKEDGE])

  def test_mtp_draft2_and_tuple_verify(self):
    from tinygrad import TinyJit, UOp
    from tinygrad.llm.runner import MTPBundle
    VOCAB = 64
    class _JitMTP:
      def __init__(self, bias:int):
        self.state = Tensor([0], dtype=dtypes.int32).realize()
        self.snaps = [Tensor([0], dtype=dtypes.int32).realize(), Tensor([0], dtype=dtypes.int32).realize()]
        self.bias, self.draft2_calls, self.draft_chain_calls = bias, 0, 0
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
        if not with_mtp: return LLMRunner({1: TinyJit(_step)}, {}, max_context=64, recurrent=True)
        def _mk_d1(k:int):
          return TinyJit(lambda tokens, temp, sp: self._pred(self._next(self.state, tokens[0, k-1:k], Tensor(sp) + (k - 1)), self.bias))
        def _mk_d2(k:int):
          def _fn(tokens:Tensor, temp:Tensor, sp:UOp, sp2:UOp) -> tuple[Tensor, Tensor]:
            self.draft2_calls += 1
            st1 = self._next(self.state, tokens[0, k-1:k], Tensor(sp) + (k - 1)).realize()
            d1 = self._pred(st1, self.bias).realize()
            st2 = self._next(st1, d1[0, 0:1], Tensor(sp2)).realize()
            return d1, self._pred(st2).realize()
          return TinyJit(_fn)
        def _dchain(tokens:Tensor, temp:Tensor, sp:UOp) -> Tensor:
          self.draft_chain_calls += 1
          return self._pred(self._next(self.state, tokens[0, 0:1], Tensor(sp)))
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
          max_draft=2, draft_jits={k: _mk_d1(k) for k in (1, 2, 3)}, draft_chain_jit=TinyJit(_dchain),
          verify_jits={tv: _mk_ver(tv) for tv in (2, 3)},
          rollback_jits={s: TinyJit(lambda s=s: self.state.assign(self.snaps[s]).realize()) for s in (0, 1)},
          sync_pending_jits={s: (lambda: None) for s in (0, 1, 2)}, tok_dev=Device.DEFAULT,
          draft2_jits={k: _mk_d2(k) for k in (1, 2, 3)},
        )
        return LLMRunner({1: TinyJit(_step)}, {}, max_context=64, recurrent=True, mtp=bundle)
    prompt = [3, 7, 11, 5]
    ref_gen = _JitMTP(0).runner(with_mtp=False).generate(list(prompt), checkpoint=False)
    ref_toks = [next(ref_gen) for _ in range(18)]
    for bias in (0, 1):
      m = _JitMTP(bias)
      r = m.runner(with_mtp=True)
      r.warmup()
      gen = r.generate(list(prompt), checkpoint=False)
      self.assertEqual([next(gen) for _ in range(18)], ref_toks)
      self.assertGreater(m.draft2_calls, 0)
      self.assertEqual(m.draft_chain_calls, 2)  # warmup only; greedy MTP=2 uses fused draft2_jits

  def test_gfx900_q8_lds_gemv_chunked_k_spec(self):
    import re
    from slopkernels.models import kernels as K
    for out_f, in_f in ((2048, 512), (260, 8192), (256, 8192), (2048, 4096), (8192, 4096), (248320, 2048)):
      rb = out_f * (in_f // 32) * 34
      for T in (1, 2, 3, 4):
        u = K.gfx900_q8_lds_gemv(out_f, in_f, rb, T)
        custom = [x.arg.code for x in u.toposort(enter_calls=True) if hasattr(x.arg, "code") and "_xl[" in x.arg.code]
        self.assertEqual(len(custom), 1)
        m = re.search(r"_xl\[(\d+)\]", custom[0])
        self.assertIsNotNone(m)
        lds_bytes = int(m.group(1)) * 4
        self.assertLessEqual(lds_bytes, 16384, f"LDS > 16 KiB for ({out_f}, {in_f}, T={T}): {lds_bytes}")

  def test_qwen4_ep3_soa_roundtrip_and_numpy_parity(self):
    from tinygrad.llm.gguf import ggml_data_to_tensor
    rng = np.random.default_rng(2026)
    E_real, ndev, N_gu, D = 256, 3, 256, 512
    E_pad = ((E_real + ndev - 1) // ndev) * ndev
    E_loc = E_pad // ndev
    def _mk_q6(E:int, N:int, K:int) -> np.ndarray:
      n_blks = E * N * (K // 256)
      raw = np.zeros((n_blks, 210), dtype=np.uint8)
      raw[:, 0:128] = rng.integers(0, 256, size=(n_blks, 128), dtype=np.uint8)
      raw[:, 128:192] = rng.integers(0, 256, size=(n_blks, 64), dtype=np.uint8)
      raw[:, 192:208] = rng.integers(-16, 16, size=(n_blks, 16), dtype=np.int8).view(np.uint8)
      raw[:, 208:210] = rng.uniform(0.0002, 0.0006, size=(n_blks, 1)).astype(np.float16).view(np.uint8)
      return raw.reshape(E, N * (K // 256) * 210)
    def _pad_e(arr:np.ndarray) -> np.ndarray:
      out = np.zeros((E_pad, arr.shape[1]), dtype=np.uint8); out[:E_real] = arr; return out
    def _repack(src:np.ndarray, n_be:int, n_exp:int, reverse:bool=False) -> np.ndarray:
      u16 = np.frombuffer(src.tobytes(), dtype=np.uint16).reshape(n_exp, n_be * 105)
      if not reverse:
        b = u16.reshape(n_exp, n_be, 105)
        dst = np.concatenate([b[:, :, 0:64].reshape(n_exp, -1), b[:, :, 64:96].reshape(n_exp, -1),
                              b[:, :, 96:104].reshape(n_exp, -1), b[:, :, 104:105].reshape(n_exp, -1)], axis=1)
      else:
        b = np.empty((n_exp, n_be, 105), dtype=np.uint16)
        b[:, :, 0:64] = u16[:, :n_be * 64].reshape(n_exp, n_be, 64)
        b[:, :, 64:96] = u16[:, n_be * 64:n_be * 96].reshape(n_exp, n_be, 32)
        b[:, :, 96:104] = u16[:, n_be * 96:n_be * 104].reshape(n_exp, n_be, 8)
        b[:, :, 104:105] = u16[:, n_be * 104:n_be * 105].reshape(n_exp, n_be, 1)
        dst = b.reshape(n_exp, n_be * 105)
      return dst.view(np.uint8).reshape(n_exp, n_be * 210)
    def _dequant_soa_f16(exp_b:np.ndarray, N:int, K:int) -> np.ndarray:
      n_sb, n_blks = K // 256, N * (K // 256)
      u8 = exp_b.reshape(-1)
      ql = u8[0:n_blks * 128].reshape(N, n_sb, 2, 64)
      qh = u8[n_blks * 128:n_blks * 192].reshape(N, n_sb, 2, 32)
      sc = u8[n_blks * 192:n_blks * 208].view(np.int8).reshape(N, n_sb, 2, 8)
      d = u8[n_blks * 208:n_blks * 210].view(np.float16).reshape(N, n_sb, 1, 1)
      ql0, ql1 = ql[..., :32], ql[..., 32:]
      qs = np.stack([((ql0 & 0xF) | ((qh & 3) << 4)).astype(np.int16) - 32,
                     ((ql1 & 0xF) | (((qh >> 2) & 3) << 4)).astype(np.int16) - 32,
                     (((ql0 >> 4) & 0xF) | (((qh >> 4) & 3) << 4)).astype(np.int16) - 32,
                     (((ql1 >> 4) & 0xF) | (((qh >> 6) & 3) << 4)).astype(np.int16) - 32], axis=3).reshape(N, n_sb, 2, 8, 16)
      return (qs.astype(np.float16) * (d.astype(np.float16) * sc.astype(np.float16))[..., None]).reshape(N, K)

    raw_gp, raw_up, raw_dp = _pad_e(_mk_q6(E_real, N_gu, D)), _pad_e(_mk_q6(E_real, N_gu, D)), _pad_e(_mk_q6(E_real, D, N_gu))
    # 1) Sharded 3-device repack round-trip bit-equality in chunks of ce=43
    soa_shards: dict[str, list[np.ndarray]] = {"g": [], "u": [], "d": []}
    for key, arr, n_be in (("g", raw_gp, N_gu * (D // 256)), ("u", raw_up, N_gu * (D // 256)), ("d", raw_dp, D * (N_gu // 256))):
      for r in range(ndev):
        sh = arr[r * E_loc:(r + 1) * E_loc]
        soa = np.concatenate([_repack(sh[e0:e0 + 43], n_be, 43, False) for e0 in range(0, E_loc, 43)], axis=0)
        rev = np.concatenate([_repack(soa[e0:e0 + 43], n_be, 43, True) for e0 in range(0, E_loc, 43)], axis=0)
        np.testing.assert_array_equal(sh, rev)
        soa_shards[key].append(soa)

    # 2) EP=3 3-rank summed prefill SoA (GU+SwiGLU + Down + non-local zeroing + probs) vs 1-GPU SoA & AoS dense ref
    wg_ref = ggml_data_to_tensor(Tensor(raw_gp[:E_real].reshape(-1), device="CPU"), E_real * N_gu * D, 14).reshape(E_real, N_gu, D).numpy()
    wu_ref = ggml_data_to_tensor(Tensor(raw_up[:E_real].reshape(-1), device="CPU"), E_real * N_gu * D, 14).reshape(E_real, N_gu, D).numpy()
    wd_ref = ggml_data_to_tensor(Tensor(raw_dp[:E_real].reshape(-1), device="CPU"), E_real * D * N_gu, 14).reshape(E_real, D, N_gu).numpy()
    T_pad, topk = 32, 8
    h = rng.normal(0.0, 0.5, size=(T_pad, D)).astype(np.float32)
    h_f16 = h.astype(np.float16)
    probs = rng.uniform(0.05, 0.25, size=(T_pad, topk)).astype(np.float32)
    probs /= probs.sum(axis=-1, keepdims=True)
    sel_cases = [
      rng.integers(0, E_real, size=(T_pad, topk), dtype=np.int32),
      np.where(rng.random((T_pad, topk)) < 0.5, rng.integers(0, 86, (T_pad, topk)), rng.integers(172, 256, (T_pad, topk))).astype(np.int32),
    ]
    sel_cases[0][0] = [0, 1, 85, 86, 171, 172, 254, 255]
    sel_cases[0][:24, 0] = 86  # multi-tile expert on rank 1

    def _run_rank(sg, su, sd, sel, e_loc, bm, rank, nd):
      sel_f = sel.reshape(-1)
      loc_e = sel_f - rank * e_loc
      mask = (loc_e >= 0) & (loc_e < e_loc)
      tok_idx, t_exp, t_off, t_cnt = [], [], [], []
      for e in range(e_loc):
        idxs = np.where(mask & (loc_e == e))[0]
        if len(idxs) == 0: continue
        off = len(tok_idx); tok_idx.extend(idxs.tolist())
        for j in range(0, len(idxs), bm):
          t_exp.append(e); t_off.append(off + j); t_cnt.append(min(bm, len(idxs) - j))
      x_mid = np.full((T_pad * topk, N_gu), np.nan, dtype=np.float16)
      x_dn = np.full((T_pad * topk, D), 12345.0, dtype=np.float32)
      for tl in range(len(t_exp)):
        wg_e, wu_e = _dequant_soa_f16(sg[t_exp[tl]], N_gu, D), _dequant_soa_f16(su[t_exp[tl]], N_gu, D)
        for c in range(t_cnt[tl]):
          ti = tok_idx[t_off[tl] + c]; xr = ti // topk
          gv, uv = wg_e.astype(np.float32) @ h_f16[xr].astype(np.float32), wu_e.astype(np.float32) @ h_f16[xr].astype(np.float32)
          x_mid[ti] = ((gv / (1.0 + np.exp(-gv))) * uv).astype(np.float16)
      if nd > 1 and len(tok_idx) < T_pad * topk:
        for r in range(T_pad * topk):
          e = int(sel_f[r]) - rank * e_loc
          if e < 0 or e >= e_loc: x_dn[r] = 0.0
      for tl in range(len(t_exp)):
        wd_e = _dequant_soa_f16(sd[t_exp[tl]], D, N_gu)
        for c in range(t_cnt[tl]):
          ti = tok_idx[t_off[tl] + c]
          x_dn[ti] = wd_e.astype(np.float32) @ x_mid[ti].astype(np.float32)
      return x_dn.reshape(T_pad, topk, D)

    soa_g_all, soa_u_all, soa_d_all = (np.concatenate(soa_shards[k], axis=0)[:E_real] for k in ("g", "u", "d"))
    for sel in sel_cases:
      ref_out = np.zeros((T_pad, D), dtype=np.float32)
      for t in range(T_pad):
        for k in range(topk):
          e = int(sel[t, k]); g, u = wg_ref[e] @ h[t], wu_ref[e] @ h[t]
          ref_out[t] += probs[t, k] * (wd_ref[e] @ ((g / (1.0 + np.exp(-g))) * u))
      for bm in (16, 32):
        dn_1 = _run_rank(soa_g_all, soa_u_all, soa_d_all, sel, E_real, bm, 0, 1)
        dn_ep = [_run_rank(soa_shards["g"][r], soa_shards["u"][r], soa_shards["d"][r], sel, E_loc, bm, r, ndev) for r in range(ndev)]
        np.testing.assert_array_equal(sum(dn_ep), dn_1)
        ep3_out = sum((dn_r * probs[..., None]).sum(axis=1) for dn_r in dn_ep)
        self.assertLessEqual(float(np.max(np.abs(ep3_out - ref_out))), 1.5e-3)

  def test_qwen4_ep3_soa_prepare_weights_and_elf_audit(self):
    if Device.DEFAULT != "NULL" or Device["NULL"].renderer.__class__.__name__ != "HIPRenderer":
      self.skipTest("requires DEV=NULL:HIP:gfx900")
    import os, re, subprocess
    from tinygrad.codegen import compile as tcompile
    from tinygrad.helpers import getenv, round_up
    from tinygrad.llm.gguf import gguf_pad_entry, gguf_shard
    from tinygrad.uop.ops import Ops

    E, H_e, D = 256, 512, 2048
    def _q6(shape): return (Tensor.empty((int(np.prod(shape)) // 256) * 210, dtype=dtypes.uint8, device="CPU").realize(), shape, 14)
    entries = {
      "token_embd.weight": (Tensor.empty(64 * D * 4, dtype=dtypes.uint8, device="CPU").realize(), (64, D), 0),
      "blk.0.ffn_gate_exps.weight": _q6((E, H_e, D)),
      "blk.0.ffn_up_exps.weight": _q6((E, H_e, D)),
      "blk.0.ffn_down_exps.weight": _q6((E, D, H_e)),
    }
    devs = ("NULL", "NULL:1", "NULL:2")
    weights = gguf_shard(entries, devs, transform=lambda n, e: (gguf_pad_entry(e, 0, round_up(e[1][0], 3)), 0) if "_exps." in n else (e, None))
    captured: list[str] = []
    orig_lower = tcompile.lower_and_compile
    def spy_lower(lin, verbose=True):
      res = orig_lower(lin, verbose=verbose)
      for u in res.toposort(enter_calls=True):
        if u.op is Ops.PROGRAM: captured.append(getattr(u.src[0].arg, "name", ""))
      return res
    with patch("tinygrad.llm.ops.amd_target", return_value=(9, 0, 0)),          patch.object(tcompile, "lower_and_compile", side_effect=spy_lower),          Context(SLOP=2, SCACHE=0):
      _, moe_packed, soa_prefixes = qwen4_mod.prepare_weights(weights)
      self.assertIn("blk.0.", soa_prefixes)
      self.assertIn("gfx900_q6k_repack_soa", captured)
      self.assertIn("gfx900_copy_chunk_back", captured)
      for k in ("blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"):
        for b in moe_packed[k][1].uop.storage_base.buffer.bufs:
          self.assertIn(0, getattr(b, "_q6k_soa_offs", set()))
      # Repeat call must NOT double-repack
      captured.clear()
      _, _, soa_prefixes2 = qwen4_mod.prepare_weights(weights)
      self.assertEqual(soa_prefixes2, soa_prefixes)
      self.assertEqual(captured, [])
      # Reverse repack clears per-shard _q6k_soa_offs
      old_env = os.environ.get("GFX900_Q6K_SOA")
      try:
        os.environ["GFX900_Q6K_SOA"] = "0"; getenv.cache_clear()
        _, _, soa_prefixes3 = qwen4_mod.prepare_weights(weights)
        self.assertEqual(soa_prefixes3, set())
        self.assertIn("gfx900_q6k_repack_soa_rev", captured)
        for k in ("blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"):
          for b in moe_packed[k][1].uop.storage_base.buffer.bufs:
            self.assertNotIn(0, getattr(b, "_q6k_soa_offs", set()))
      finally:
        if old_env is None: os.environ.pop("GFX900_Q6K_SOA", None)
        else: os.environ["GFX900_Q6K_SOA"] = old_env
        getenv.cache_clear()

    # ELF audit: 0 B scratch spills, 0 flat ops for EP=3 SoA prefill (bm=16, 32) & decode (T=1, 2, 3)
    from slopkernels.models import kernels as K
    from tinygrad.codegen import to_program
    from tinygrad.uop.ops import AxisType, UOp
    ren = Device["NULL"].renderer
    rb_ep = 86 * 4096 * 210
    def _audit(sink):
      subs = {u: UOp.const(1, u.dtype) for u in sink.toposort() if u.op is Ops.RANGE and u.arg[0] is AxisType.DEVICE}
      prg = to_program(sink.substitute(subs) if subs else sink, ren)
      lib = prg.src[-1].arg
      with tempfile.NamedTemporaryFile(suffix=".elf") as f:
        f.write(lib); f.flush()
        out = subprocess.check_output(["/opt/rocm/llvm/bin/llvm-objdump", "-d", "--disassemble-zeroes", f.name], text=True, stderr=subprocess.DEVNULL)
        notes = subprocess.check_output(["/opt/rocm/llvm/bin/llvm-readelf", "--notes", f.name], text=True, stderr=subprocess.DEVNULL)
      self.assertEqual(re.findall(r"\bflat_(?:load|store|atomic)\w*", out), [])
      m = re.search(r"\.private_segment_fixed_size:\s*(\d+)", notes)
      self.assertIsNotNone(m); self.assertEqual(int(m.group(1)), 0)
    for cs, bm in ((64, 16), (256, 16), (512, 16), (1024, 32)):
      k_rt, mt = K.gfx900_moe_route(cs * 8, 86, bm, ndev=3)
      _audit(k_rt)
      _audit(K.gfx900_moe_q6_soa(cs, 8, 1, 86, 512, 2048, rb_ep, rb_ep, mt, bm=bm, is_down=False, x_dt=dtypes.half, out_dt=dtypes.half))
      _audit(K.gfx900_moe_q6_soa(cs, 8, 8, 86, 2048, 512, rb_ep, rb_ep, mt, bm=bm, is_down=True, x_dt=dtypes.half, out_dt=dtypes.float32, ndev=3))
    for T in (1, 2, 3):
      _audit(K.gfx900_moe_dual_swiglu(86, 8, 512, 2048, 14, rb_ep, T, ndev=3, soa=True))
      _audit(K.gfx900_moe_down_fused(86, 8, 2048, 512, rb_ep, 14, T, ndev=3, soa=True))

if __name__ == "__main__":
  unittest.main()
