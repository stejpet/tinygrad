from __future__ import annotations
import json, math, os, pathlib, tempfile, unittest
from unittest.mock import patch

from tinygrad import Context, Device, Tensor, UOp, dtypes, nn
from tinygrad.helpers import prod
from tinygrad.llm.gguf import ggml_data_to_tensor, gguf_parse
from tinygrad.llm.lora import apply_embd_lora, apply_expert_lora, apply_lora, load_loras, parse_gguf_lora, parse_lora_specs, parse_peft_lora
from tinygrad.llm.model import ExpertWeights, Linear, Transformer, TransformerConfig
from tinygrad.llm.runner import LLMRunner
from slopkernels.models import qwen4 as qwen4_mod

REAL_LORA_DIR = pathlib.Path(p) if (p := os.environ.get("TINYGRAD_TEST_LORA_DIR")) else None
OPENCODE_LORA = (REAL_LORA_DIR / "Qwen4-35B-A3B-opencode-adapted-lora-F16.gguf") if REAL_LORA_DIR is not None else None
MULTILINGUAL_LORA = (REAL_LORA_DIR / "qwen4-35b-a3b-multilingual-fix.gguf") if REAL_LORA_DIR is not None else None


def _make_synthetic_qwen4_weights(dev_fn, *, n_blk:int=2, D:int=256, H:int=3, H_kv:int=1, D_h:int=256,
                                  R_d:int=64, C_hc:int=4, R_hc:int=32, V:int=60, ctx:int=64, top_k:int=16,
                                  E:int=6, K_e:int=2, H_e:int=256, H_sh:int=64, shard:int=1):
  H_k, H_v, D_k, D_v, K_c = 1, 2, 32, 32, 4
  I_h, I_d, kp = 2, 64, 4
  qd, vd = H_k * D_k, H_v * D_v
  conv_ch = 2 * qd + vd
  kv: dict = {
    "general.architecture": "qwen4exp", "qwen4exp.block_count": n_blk, "qwen4exp.embedding_length": D,
    "qwen4exp.expert_feed_forward_length": H_e, "qwen4exp.expert_shared_feed_forward_length": H_sh,
    "qwen4exp.expert_count": E, "qwen4exp.expert_used_count": K_e,
    "qwen4exp.attention.head_count": H, "qwen4exp.attention.head_count_kv": H_kv, "qwen4exp.attention.key_length": D_h,
    "qwen4exp.rope.dimension_count": R_d, "qwen4exp.rope.freq_base": 10000.0,
    "qwen4exp.vocab_size": V, "qwen4exp.context_length": ctx, "qwen4exp.attention.layer_norm_rms_epsilon": 1e-6,
    "qwen4exp.attention.recurrent_layers": [i % 2 == 0 for i in range(n_blk)],
    "qwen4exp.attention.compress_ratios": [0 if i % 2 == 0 else kp for i in range(n_blk)],
    "qwen4exp.ssm.conv_kernel": K_c, "qwen4exp.ssm.group_count": H_k, "qwen4exp.ssm.state_size": D_k,
    "qwen4exp.ssm.time_step_rank": H_v, "qwen4exp.ssm.inner_size": vd,
    "qwen4exp.hyper_connection.count": C_hc, "qwen4exp.hyper_connection.low_rank": R_hc,
    "qwen4exp.attention.indexer.head_count": I_h, "qwen4exp.attention.indexer.key_length": I_d,
    "qwen4exp.attention.indexer.top_k": top_k, "tokenizer.ggml.tokens": [str(i) for i in range(V)],
  }
  entries: dict[str, tuple[Tensor, tuple[int, ...], int]] = {}

  def add_q8(name:str, shape:tuple[int, ...]):
    n_blk_q = prod(shape) // 32
    entries[name] = (Tensor.zeros(n_blk_q * 34, dtype=dtypes.uint8, device=dev_fn(name)).realize(), shape, 8)

  def add_f(name:str, shape:tuple[int, ...]):
    entries[name] = (Tensor.zeros(prod(shape) * 4, dtype=dtypes.uint8, device=dev_fn(name)).realize(), shape, 0)

  add_q8("token_embd.weight", (V, D))
  add_q8("output.weight", (V, D))
  add_f("output_hc_norm.weight", (C_hc * D,))
  add_q8("output_hc_down.weight", (R_hc, C_hc * D))
  add_q8("output_hc_up.weight", (C_hc * D, R_hc))
  for i in range(n_blk):
    p = f"blk.{i}."
    for k in ("hc_attn_norm", "hc_ffn_norm"): add_f(p + k + ".weight", (C_hc * D,))
    for k in ("hc_attn_down_inject", "hc_ffn_down_inject"): add_q8(p + k + ".weight", (R_hc + C_hc, C_hc * D))
    for k in ("hc_attn_up", "hc_ffn_up"): add_q8(p + k + ".weight", (C_hc * D, R_hc))
    add_f(p + "ffn_gate_inp.weight", (E, D))
    add_q8(p + "ffn_gate_exps.weight", (E, H_e, D))
    add_q8(p + "ffn_up_exps.weight", (E, H_e, D))
    add_q8(p + "ffn_down_exps.weight", (E, D, H_e))
    add_q8(p + "ffn_gate_shexp.weight", (H_sh, D))
    add_q8(p + "ffn_up_shexp.weight", (H_sh, D))
    add_q8(p + "ffn_down_shexp.weight", (D, H_sh))
    add_f(p + "ffn_gate_inp_shexp.weight", (D,))
    if i % 2 == 0:
      add_q8(p + "attn_qkv_gate.weight", (conv_ch + vd, D))
      add_q8(p + "ssm_beta_alpha.weight", (2 * H_v, D))
      add_f(p + "ssm_dt.bias", (H_v,))
      add_f(p + "ssm_a", (H_v,))
      add_f(p + "ssm_conv1d.weight", (conv_ch, K_c))
      add_f(p + "ssm_norm.weight", (D_v,))
      add_q8(p + "ssm_out.weight", (D, vd))
    else:
      add_q8(p + "attn_q.weight", (2 * H * D_h, D))
      for k in ("attn_k", "attn_v"): add_q8(p + k + ".weight", (H_kv * D_h, D))
      add_q8(p + "attn_output.weight", (D, H * D_h))
      for k in ("attn_q_norm", "attn_k_norm"): add_f(p + k + ".weight", (D_h,))
      add_f(p + "indexer.q_proj.weight", (I_h * I_d, D))
      add_f(p + "indexer.k_proj.weight", (I_d, D))
      for k in ("indexer.q_norm", "indexer.k_norm"): add_f(p + k + ".weight", (I_d,))
  return kv, entries


def _build_stacked_lora_tuple(pairs:list[tuple[Tensor, Tensor, float]], *, is_embd:bool=False) -> tuple[Tensor, Tensor, Tensor]:
  if is_embd:
    a_cat = Tensor.cat(*[a.half() for a, _, _ in pairs], dim=1).contiguous()
    b_t_cat = Tensor.cat(*[b.T.half() for _, b, _ in pairs], dim=0).contiguous()
    s_cat = Tensor([s for a, _, s in pairs for _ in range(int(a.shape[1]))], dtype=dtypes.float32, device=a_cat.device)
  else:
    a_cat = Tensor.cat(*[a.half() for a, _, _ in pairs], dim=0).contiguous()
    b_t_cat = Tensor.cat(*[b.T.half() for _, b, _ in pairs], dim=0).contiguous()
    s_cat = Tensor([s for a, _, s in pairs for _ in range(int(a.shape[0]))], dtype=dtypes.float32, device=a_cat.device)
  Tensor.realize(a_cat, b_t_cat, s_cat)
  return (a_cat, b_t_cat, s_cat)


class TestLLMLora(unittest.TestCase):
  def test_cli_parse_lora_specs(self):
    self.assertEqual(parse_lora_specs(None), [])
    self.assertEqual(parse_lora_specs([]), [])
    self.assertEqual(parse_lora_specs(["adapter.gguf"]), [(pathlib.Path("adapter.gguf"), 1.0)])
    self.assertEqual(parse_lora_specs(["adapter.gguf:0.5"]), [(pathlib.Path("adapter.gguf"), 0.5)])
    self.assertEqual(parse_lora_specs(["a.gguf:0.75", "b.gguf:1.5"]),
                     [(pathlib.Path("a.gguf"), 0.75), (pathlib.Path("b.gguf"), 1.5)])
    self.assertEqual(parse_lora_specs(["a.gguf:0.5,b.gguf,c_dir:-0.25"]),
                     [(pathlib.Path("a.gguf"), 0.5), (pathlib.Path("b.gguf"), 1.0), (pathlib.Path("c_dir"), -0.25)])
    with self.assertRaises(ValueError):
      parse_lora_specs(["bad.gguf:not_a_float"])
    with self.assertRaises(ValueError):
      parse_lora_specs([":1.0"])

  def test_apply_lora_math_parity_cpu(self):
    with Context(DEV="CPU"):
      Tensor.manual_seed(1337)
      K, N = 64, 48
      for T in (1, 16):
        x = (Tensor.randn(1, T, K, device="CPU") * 0.2).realize()
        base = (Tensor.randn(1, T, N, device="CPU") * 0.2).realize()

        # Single LoRA with odd/prime rank r=37
        A1 = (Tensor.randn(37, K, device="CPU") * 0.1).half().realize()
        B1 = (Tensor.randn(N, 37, device="CPU") * 0.1).half().realize()
        s1 = 1.75
        ref1 = base.float() + ((x.float() @ A1.float().T) @ B1.float().T) * s1
        got1 = apply_lora(x, base, _build_stacked_lora_tuple([(A1, B1, s1)]))
        err1 = (got1.float() - ref1).abs().max().item()
        self.assertLess(err1, 1e-3, f"single odd r=37 T={T} err={err1}")

        # 2 stacked LoRAs with different ranks (32 + 37 = 69, odd!) and independent scales
        A2 = (Tensor.randn(32, K, device="CPU") * 0.1).half().realize()
        B2 = (Tensor.randn(N, 32, device="CPU") * 0.1).half().realize()
        s2 = 0.6
        ref2 = base.float() + ((x.float() @ A1.float().T) @ B1.float().T) * s1 + ((x.float() @ A2.float().T) @ B2.float().T) * s2
        got2 = apply_lora(x, base, _build_stacked_lora_tuple([(A1, B1, s1), (A2, B2, s2)]))
        err2 = (got2.float() - ref2).abs().max().item()
        self.assertLess(err2, 1e-3, f"stacked r=37+32=69 T={T} err={err2}")
        self.assertEqual(got2.dtype, base.dtype)

        # Output dtype preservation when base is float16
        base_f16 = base.half().realize()
        got_f16 = apply_lora(x.half(), base_f16, _build_stacked_lora_tuple([(A1, B1, s1), (A2, B2, s2)]))
        self.assertEqual(got_f16.dtype, dtypes.half)
        self.assertLess((got_f16.float() - ref2).abs().max().item(), 2e-3)

  def test_apply_lora_sharded_and_embd_cpu(self):
    with Context(DEV="CPU"):
      Tensor.manual_seed(2026)
      devs = ("CPU:0", "CPU:1", "CPU:2")
      K, N, V, D = 36, 48, 30, 24

      # Row-sharded (axis=0 on W -> B_t_cat sharded on axis=1)
      x = (Tensor.randn(1, 2, K, device="CPU") * 0.2).realize()
      base = (Tensor.randn(1, 2, N, device="CPU") * 0.2).realize()
      A = (Tensor.randn(11, K, device="CPU") * 0.1).half().realize()
      B = (Tensor.randn(N, 11, device="CPU") * 0.1).half().realize()
      s = 1.25
      ref = base + ((x @ A.float().T) @ B.float().T) * s
      a_c, bt_c, s_c = _build_stacked_lora_tuple([(A, B, s)])
      got_row = apply_lora(x.shard(devs), base.shard(devs, 2), (a_c.shard(devs), bt_c.shard(devs, 1), s_c.shard(devs)))
      self.assertEqual(got_row.uop.axis, 2)
      self.assertLess((got_row.to("CPU") - ref).abs().max().item(), 1e-3)

      # Col-sharded (axis=1 on W -> A_cat sharded on axis=1, x sharded on axis=2)
      got_col = apply_lora(x.shard(devs, 2), base.shard(devs), (a_c.shard(devs, 1), bt_c.shard(devs), s_c.shard(devs)))
      self.assertIsNone(got_col.uop.axis)
      self.assertLess((got_col.to("CPU") - ref).abs().max().item(), 1e-3)

      # Embedding LoRA (stacked r=5+7=12, unsharded + sharded on vocab axis=0)
      idx = Tensor([[1, 14, 27]], dtype=dtypes.int32, device="CPU").realize()
      x0 = (Tensor.randn(1, 3, D, device="CPU") * 0.2).realize()
      Ae1, Be1, se1 = (Tensor.randn(V, 5, device="CPU") * 0.1).half().realize(), (Tensor.randn(D, 5, device="CPU") * 0.1).half().realize(), 2.0
      Ae2, Be2, se2 = (Tensor.randn(V, 7, device="CPU") * 0.1).half().realize(), (Tensor.randn(D, 7, device="CPU") * 0.1).half().realize(), 0.5
      ref_e = x0 + (Ae1[idx].float() @ Be1.float().T) * se1 + (Ae2[idx].float() @ Be2.float().T) * se2
      ae_c, bte_c, se_c = _build_stacked_lora_tuple([(Ae1, Be1, se1), (Ae2, Be2, se2)], is_embd=True)
      got_e = apply_embd_lora(idx, x0, (ae_c, bte_c, se_c))
      self.assertLess((got_e - ref_e).abs().max().item(), 1e-3)
      got_e_sh = apply_embd_lora(idx.shard(devs), x0.shard(devs), (ae_c.shard(devs, 0), bte_c.shard(devs), se_c.shard(devs)))
      self.assertIsNone(got_e_sh.uop.axis)
      self.assertLess((got_e_sh.to("CPU") - ref_e).abs().max().item(), 1e-3)

  def test_peft_directory_loading_rslora_and_patterns_cpu(self):
    with Context(DEV="CPU"), tempfile.TemporaryDirectory() as td:
      Tensor.manual_seed(99)
      p = pathlib.Path(td)
      cfg = {
        "peft_type": "LORA",
        "r": 4,
        "lora_alpha": 8,
        "use_rslora": True,
        "rank_pattern": {"self_attn.v_proj": 6},
        "alpha_pattern": {"self_attn.v_proj": 12, "lm_head": 16},
      }
      (p / "adapter_config.json").write_text(json.dumps(cfg))
      q_a = (Tensor.randn(4, 16, device="CPU") * 0.1).half().realize()
      q_b = (Tensor.randn(32, 4, device="CPU") * 0.1).half().realize()
      v_a = (Tensor.randn(6, 16, device="CPU") * 0.1).half().realize()
      v_b = (Tensor.randn(8, 6, device="CPU") * 0.1).half().realize()
      o_a = (Tensor.randn(4, 16, device="CPU") * 0.1).half().realize()
      o_b = (Tensor.randn(20, 4, device="CPU") * 0.1).half().realize()
      e_a = (Tensor.randn(4, 20, device="CPU") * 0.1).half().realize()  # PEFT embedding_A is (r, vocab)
      e_b = (Tensor.randn(16, 4, device="CPU") * 0.1).half().realize()  # PEFT embedding_B is (dim, r)
      nn.state.safe_save({
        "base_model.model.model.layers.3.self_attn.q_proj.lora_A.default.weight": q_a,
        "base_model.model.model.layers.3.self_attn.q_proj.lora_B.default.weight": q_b,
        "base_model.model.model.layers.3.self_attn.v_proj.lora_A.weight": v_a,
        "base_model.model.model.layers.3.self_attn.v_proj.lora_B.weight": v_b,
        "base_model.model.lm_head.lora_A.default.weight": o_a,
        "base_model.model.lm_head.lora_B.default.weight": o_b,
        "base_model.model.model.embed_tokens.lora_embedding_A.default": e_a,
        "base_model.model.model.embed_tokens.lora_embedding_B.default": e_b,
      }, str(p / "adapter_model.safetensors"))

      _, pairs = parse_peft_lora(p)
      self.assertEqual(set(pairs.keys()), {"blk.3.attn_q.weight", "blk.3.attn_v.weight", "output.weight", "token_embd.weight"})
      self.assertAlmostEqual(pairs["blk.3.attn_q.weight"][2], 8.0 / math.sqrt(4), places=6)
      self.assertAlmostEqual(pairs["blk.3.attn_v.weight"][2], 12.0 / math.sqrt(6), places=6)
      self.assertAlmostEqual(pairs["output.weight"][2], 16.0 / math.sqrt(4), places=6)
      self.assertAlmostEqual(pairs["token_embd.weight"][2], 8.0 / math.sqrt(4), places=6)
      self.assertEqual(pairs["token_embd.weight"][0].shape, (20, 4))  # transposed to (vocab, r)

      loaded = load_loras([(p, 0.5), (p, 0.0)], devices=("CPU",))
      self.assertEqual(loaded["blk.3.attn_q.weight"][0].shape, (4, 16))
      self.assertEqual(loaded["blk.3.attn_q.weight"][1].shape, (4, 32))  # B_t_cat
      self.assertAlmostEqual(loaded["blk.3.attn_q.weight"][2][0].item(), 0.5 * 8.0 / math.sqrt(4), places=5)
      self.assertEqual(loaded["token_embd.weight"][0].shape, (20, 4))
      self.assertEqual(loaded["token_embd.weight"][1].shape, (4, 16))

  def test_linear_and_transformer_slop0_lora_cpu(self):
    with Context(DEV="CPU"):
      Tensor.manual_seed(77)
      lin = Linear(16, 12, bias=False)
      lin.weight = (Tensor.randn(12, 16, device="CPU") * 0.2).realize()
      x = (Tensor.randn(1, 4, 16, device="CPU") * 0.2).realize()
      base = lin(x).realize()
      A = (Tensor.randn(5, 16, device="CPU") * 0.1).half().realize()
      B = (Tensor.randn(12, 5, device="CPU") * 0.1).half().realize()
      lin.lora = _build_stacked_lora_tuple([(A, B, 1.5)])
      got = lin(x).realize()
      ref = base + ((x @ A.float().T) @ B.float().T) * 1.5
      self.assertLess((got - ref).abs().max().item(), 1e-3)

  @unittest.skipUnless(OPENCODE_LORA is not None and MULTILINGUAL_LORA is not None and OPENCODE_LORA.is_file() and MULTILINGUAL_LORA.is_file(), "real Qwen4 LoRA files not present (set TINYGRAD_TEST_LORA_DIR)")
  def test_real_qwen4_loras_parse_stack_and_layout(self):
    # 1. Verify raw GGUF parsing metadata & tensor counts on CPU
    with Context(DEV="CPU"):
      kv_oc, pairs_oc = parse_gguf_lora(OPENCODE_LORA)
      self.assertEqual(kv_oc["general.type"], "adapter")
      self.assertEqual(kv_oc["adapter.type"], "lora")
      self.assertAlmostEqual(float(kv_oc["adapter.lora.alpha"]), 64.0)
      self.assertEqual(len(pairs_oc), 40)  # 80 tensors = 40 (lora_a, lora_b) pairs across 10 QSA blocks * 4 projs
      expected_oc_keys = {f"blk.{b}.attn_{p}.weight" for b in (3, 7, 11, 15, 19, 23, 27, 31, 35, 39) for p in ("q", "k", "v", "output")}
      self.assertEqual(set(pairs_oc.keys()), expected_oc_keys)
      for k, (a, b, sc) in pairs_oc.items():
        self.assertEqual(a.shape[0], 32)
        self.assertEqual(b.shape[1], 32)
        self.assertAlmostEqual(sc, 2.0, places=6)

      kv_ml, pairs_ml = parse_gguf_lora(MULTILINGUAL_LORA)
      self.assertEqual(kv_ml["general.type"], "adapter")
      self.assertEqual(kv_ml["adapter.type"], "lora")
      self.assertAlmostEqual(float(kv_ml["adapter.lora.alpha"]), 37.0)
      self.assertEqual(list(pairs_ml.keys()), ["output.weight"])
      ml_a, ml_b, ml_sc = pairs_ml["output.weight"]
      self.assertEqual(ml_a.shape, (37, 2048))
      self.assertEqual(ml_b.shape, (248320, 37))
      self.assertAlmostEqual(ml_sc, 1.0, places=6)

      # 2. Load stacked (opencode @ 1.0 + multilingual @ 1.0 + zero-scale skipped) on CPU and verify B_t_cat exact transpose
      stacked = load_loras([(OPENCODE_LORA, 1.0), (MULTILINGUAL_LORA, 1.0), (MULTILINGUAL_LORA, 0.0)], devices=("CPU",))
      self.assertEqual(len(stacked), 41)
      a_q, bt_q, s_q = stacked["blk.3.attn_q.weight"]
      self.assertEqual((a_q.shape, a_q.dtype), ((32, 2048), dtypes.half))
      self.assertEqual((bt_q.shape, bt_q.dtype), ((32, 8192), dtypes.half))
      self.assertEqual((s_q.shape, s_q.dtype), ((32,), dtypes.float32))
      self.assertAlmostEqual(s_q[0].item(), 2.0, places=6)
      # Verify B_t_cat is the exact transpose of raw lora_b
      self.assertEqual((bt_q - pairs_oc["blk.3.attn_q.weight"][1].T.half()).abs().max().item(), 0.0)

      a_o, bt_o, s_o = stacked["output.weight"]
      self.assertEqual((a_o.shape, a_o.dtype), ((37, 2048), dtypes.half))
      self.assertEqual((bt_o.shape, bt_o.dtype), ((37, 248320), dtypes.half))
      self.assertEqual((s_o.shape, s_o.dtype), ((37,), dtypes.float32))
      self.assertAlmostEqual(s_o[0].item(), 1.0, places=6)
      # Spot-check B_t_cat transpose on output.weight (first 64 vocab columns)
      self.assertEqual((bt_o[:, :64] - ml_b[:64, :].T.half()).abs().max().item(), 0.0)

      # Verify reference math on real blk.3.attn_k LoRA (small N=512, fast on CPU)
      Tensor.manual_seed(7)
      x_k = (Tensor.randn(1, 1, 2048, device="CPU") * 0.1).realize()
      out_k = Tensor.zeros(1, 1, 512, device="CPU").realize()
      got_k = apply_lora(x_k, out_k, stacked["blk.3.attn_k.weight"]).realize()
      ref_k = ((x_k @ pairs_oc["blk.3.attn_k.weight"][0].float().T) @ pairs_oc["blk.3.attn_k.weight"][1].float().T) * 2.0
      self.assertLess((got_k - ref_k).abs().max().item(), 1e-3)

    # 3. Also load both real LoRAs stacked on DEV=NULL (zero GPU touch)
    with Context(DEV="NULL"):
      stacked_null = load_loras([(OPENCODE_LORA, 0.5), (MULTILINGUAL_LORA, 1.0)], devices=("NULL",))
      self.assertEqual(len(stacked_null), 41)
      self.assertEqual(stacked_null["output.weight"][1].shape, (37, 248320))
      self.assertEqual(stacked_null["blk.39.attn_output.weight"][1].shape, (32, 2048))

  def test_qwen4_build_null_single_kvq8_pipe_and_shard3(self):
    with Context(DEV="NULL", SLOP=2), patch("tinygrad.llm.ops.amd_target", return_value=(9, 0, 0)):
      # Helper to create synthetic stacked LoRA map matching Qwen4 weights
      def _make_lora_map(weights:dict[str, Tensor], *, devices:tuple[str, ...]|None=None,
                         shard_map:dict[str, int]|None=None, repeats:dict[str, int]|None=None,
                         device_map:dict[str, str]|None=None):
        D, H, H_kv, D_h, V = 256, 3, 1, 256, 60
        raw_specs: dict[str, tuple[tuple[int, int], tuple[int, int]]] = {
          "blk.1.attn_q.weight": ((7, D), (2 * H * D_h, 7)),
          "blk.1.attn_k.weight": ((7, D), (H_kv * D_h, 7)),
          "blk.1.attn_v.weight": ((7, D), (H_kv * D_h, 7)),
          "blk.1.attn_output.weight": ((7, H * D_h), (D, 7)),
          "blk.1.ffn_gate_shexp.weight": ((5, D), (64, 5)),
          "blk.1.hc_attn_down_inject.weight": ((5, 4 * D), (36, 5)),
          "blk.1.hc_attn_up.weight": ((5, 32), (4 * D, 5)),
          "output.weight": ((37, D), (V, 37)),
          "token_embd.weight": ((V, 5), (D, 5)),
        }
        pairs1 = {k: (Tensor.zeros(sa, dtype=dtypes.half, device="NULL"), Tensor.zeros(sb, dtype=dtypes.half, device="NULL"), 1.0)
                  for k, (sa, sb) in raw_specs.items()}
        pairs2 = {"output.weight": (Tensor.zeros((4, D), dtype=dtypes.half, device="NULL"),
                                    Tensor.zeros((V, 4), dtype=dtypes.half, device="NULL"), 0.5)}
        target_shapes = {k: tuple(int(s) for s in w.shape) for k, w in weights.items()}
        with patch("tinygrad.llm.lora.parse_lora", side_effect=[({}, pairs1), ({}, pairs2)]):
          return load_loras([("l1.gguf", 1.0), ("l2.gguf", 0.5)], device_map=device_map, devices=devices,
                            shard_map=shard_map, repeats=repeats, target_shapes=target_shapes)

      # Case 1: Single device + KV_Q8=1 (exercises _dual_dec K/V + _lin + _hc_mix + token_embd + output r=37+4=41)
      with Context(KV_Q8=1):
        kv, entries = _make_synthetic_qwen4_weights(lambda _: "NULL", n_blk=2, H=3, H_kv=1, D_h=256)
        weights = {k: ggml_data_to_tensor(d.flatten(), prod(sh), typ).reshape(sh) for k, (d, sh, typ) in entries.items()}
        lmap = _make_lora_map(weights, devices=("NULL",))
        self.assertEqual(lmap["output.weight"][0].shape, (41, 256))
        self.assertEqual(lmap["output.weight"][1].shape, (41, 60))
        runner = qwen4_mod.build(kv, weights, max_context=64, chunk_sizes=(32,), loras=lmap)
        self.assertIsInstance(runner, LLMRunner)
        self.assertIn("__lora__.output.weight.bt", runner.weights)
        self.assertIn("__lora__.blk.1.attn_k.weight.bt", runner.weights)
        # Execute graph build on decode (T=1, hits _dual_dec K/V) and prefill (T=32, hits _lin + _hc_mix)
        step_fn = runner.jits[1].fxn
        assert step_fn is not None
        out_dec = step_fn(Tensor([[1]], dtype=dtypes.int32, device="NULL"), Tensor([0.0], device="NULL"), 0)
        self.assertEqual(out_dec.shape, (1, 1))
        Tensor.export(out_dec)
        out_pf = step_fn(Tensor.zeros(1, 32, dtype=dtypes.int32, device="NULL"), Tensor([0.0], device="NULL"), 0)
        self.assertEqual(out_pf.shape, (1, 1))
        Tensor.export(out_pf)

      # Case 2: 2-device pipeline + PIPE_OVERLAP=1 + KV_Q8=1
      with Context(PIPE_OVERLAP=1, KV_Q8=1):
        def pipe_dev(name:str) -> str:
          if name.startswith("blk.1.") or name.startswith("output"): return "NULL:1"
          return "NULL:0"
        kv_p, entries_p = _make_synthetic_qwen4_weights(pipe_dev, n_blk=2, H=3, H_kv=1, D_h=256)
        weights_p = {k: ggml_data_to_tensor(d.flatten(), prod(sh), typ).reshape(sh) for k, (d, sh, typ) in entries_p.items()}
        dmap = {k: str(w.device) for k, w in weights_p.items()}
        lmap_p = _make_lora_map(weights_p, device_map=dmap)
        self.assertEqual(lmap_p["token_embd.weight"][0].device, "NULL")
        self.assertEqual(lmap_p["blk.1.attn_k.weight"][0].device, "NULL:1")
        self.assertEqual(lmap_p["output.weight"][1].device, "NULL:1")
        runner_p = qwen4_mod.build(kv_p, weights_p, max_context=64, chunk_sizes=(32,), loras=lmap_p)
        step_p = runner_p.jits[1].fxn
        assert step_p is not None
        out_p_dec = step_p(Tensor([[1]], dtype=dtypes.int32, device="NULL"), Tensor([0.0], device="NULL"), 0)
        self.assertEqual(out_p_dec.shape, (1, 1))
        Tensor.export(out_p_dec)
        out_p_pf = step_p(Tensor.zeros(1, 32, dtype=dtypes.int32, device="NULL"), Tensor([0.0], device="NULL"), 0)
        self.assertEqual(out_p_pf.shape, (1, 1))
        Tensor.export(out_p_pf)

      # Case 3: shard=3 (repeats=3 for attn_k/v, axis=0 for attn_q/k/v & output & token_embd, axis=1 for attn_output)
      with Context(KV_Q8=0):
        kv_s, entries_s = _make_synthetic_qwen4_weights(lambda _: "NULL", n_blk=2, H=3, H_kv=1, D_h=256, shard=3)
        from tinygrad.llm.gguf import gguf_shard
        devs3 = ("NULL:0", "NULL:1", "NULL:2")
        smap = {
          "token_embd.weight": 0, "output.weight": 0,
          "blk.1.attn_q.weight": 0, "blk.1.attn_k.weight": 0, "blk.1.attn_v.weight": 0, "blk.1.attn_output.weight": 1,
          "blk.0.ffn_gate_exps.weight": 0, "blk.0.ffn_up_exps.weight": 0, "blk.0.ffn_down_exps.weight": 0,
          "blk.1.ffn_gate_exps.weight": 0, "blk.1.ffn_up_exps.weight": 0, "blk.1.ffn_down_exps.weight": 0,
        }
        reps = {"blk.1.attn_k.weight": 3, "blk.1.attn_v.weight": 3}
        weights_s = gguf_shard(dict(entries_s), devs3, smap, reps)
        lmap_s = _make_lora_map(weights_s, devices=devs3, shard_map=smap, repeats=reps)
        # Verify sharding axes and repeated shapes
        self.assertEqual(lmap_s["output.weight"][1].uop.axis, 1)
        self.assertEqual(lmap_s["output.weight"][1].shape, (41, 60))
        self.assertEqual(lmap_s["blk.1.attn_k.weight"][1].uop.axis, 1)
        self.assertEqual(lmap_s["blk.1.attn_k.weight"][1].shape, (7, 3 * 256))
        self.assertEqual(lmap_s["blk.1.attn_output.weight"][0].uop.axis, 1)
        self.assertIsNone(lmap_s["blk.1.attn_output.weight"][1].uop.axis)
        self.assertEqual(lmap_s["token_embd.weight"][0].uop.axis, 0)
        runner_s = qwen4_mod.build(kv_s, weights_s, max_context=64, chunk_sizes=(32,), loras=lmap_s)
        step_s = runner_s.jits[1].fxn
        assert step_s is not None
        out_s_dec = step_s(Tensor([[1]], dtype=dtypes.int32, device="NULL"), Tensor([0.0], device="NULL"), 0)
        self.assertEqual(out_s_dec.shape, (1, 1))
        Tensor.export(out_s_dec)
        out_s_pf = step_s(Tensor.zeros(1, 32, dtype=dtypes.int32, device="NULL"), Tensor([0.0], device="NULL"), 0)
        self.assertEqual(out_s_pf.shape, (1, 1))
        Tensor.export(out_s_pf)



  def test_transformer_from_gguf_loras_slop2_and_slop0_null(self):
    kv, entries = _make_synthetic_qwen4_weights(lambda _: "NULL", n_blk=2, D=256, H=3, H_kv=1, D_h=256)
    D, H, H_kv, D_h, V = 256, 3, 1, 256, 60
    pairs1 = {
      "blk.1.attn_q.weight": (Tensor.zeros((7, D), dtype=dtypes.half, device="NULL"),
                              Tensor.zeros((2 * H * D_h, 7), dtype=dtypes.half, device="NULL"), 2.0),
      "blk.1.attn_k.weight": (Tensor.zeros((7, D), dtype=dtypes.half, device="NULL"),
                              Tensor.zeros((H_kv * D_h, 7), dtype=dtypes.half, device="NULL"), 2.0),
      "blk.1.attn_v.weight": (Tensor.zeros((7, D), dtype=dtypes.half, device="NULL"),
                              Tensor.zeros((H_kv * D_h, 7), dtype=dtypes.half, device="NULL"), 2.0),
      "blk.1.attn_output.weight": (Tensor.zeros((7, H * D_h), dtype=dtypes.half, device="NULL"),
                                   Tensor.zeros((D, 7), dtype=dtypes.half, device="NULL"), 2.0),
    }
    pairs2 = {
      "output.weight": (Tensor.zeros((37, D), dtype=dtypes.half, device="NULL"),
                        Tensor.zeros((V, 37), dtype=dtypes.half, device="NULL"), 1.0),
    }
    # SLOP=2 via Transformer.from_gguf (single, pipeline=2, shard=3)
    with Context(DEV="NULL", SLOP=2), patch("tinygrad.llm.ops.amd_target", return_value=(9, 0, 0)):
      with patch("tinygrad.llm.lora.parse_lora", side_effect=[({}, pairs1), ({}, pairs2)]):
        m, _ = Transformer.from_gguf((kv, dict(entries)), max_context=64, loras=[("a.gguf", 1.0), ("b.gguf", 0.5)])
        self.assertIsInstance(m, LLMRunner)
        self.assertIn("__lora__.output.weight.bt", m.weights)
        self.assertIn("__lora__.blk.1.attn_q.weight.bt", m.weights)
      with patch("tinygrad.llm.lora.parse_lora", side_effect=[({}, pairs1), ({}, pairs2)]):
        m_p, _ = Transformer.from_gguf((kv, dict(entries)), max_context=64, pipeline=2, loras=[("a.gguf", 1.0), ("b.gguf", 0.5)])
        self.assertIsInstance(m_p, LLMRunner)
        self.assertEqual(m_p.weights["__lora__.output.weight.bt"].device, "NULL:1")
        self.assertEqual(m_p.weights["__lora__.blk.1.attn_q.weight.bt"].device, "NULL:1")
      with patch("tinygrad.llm.lora.parse_lora", side_effect=[({}, pairs1), ({}, pairs2)]):
        m_s, _ = Transformer.from_gguf((kv, dict(entries)), max_context=64, shard=3, loras=[("a.gguf", 1.0), ("b.gguf", 0.5)])
        self.assertIsInstance(m_s, LLMRunner)
        self.assertEqual(m_s.weights["__lora__.blk.1.attn_k.weight.bt"].shape, (7, 3 * D_h))
        self.assertEqual(m_s.weights["__lora__.blk.1.attn_k.weight.bt"].uop.axis, 1)
        self.assertEqual(m_s.weights["__lora__.blk.1.attn_output.weight.a"].uop.axis, 1)
    # SLOP=0 via Transformer.from_gguf (attaches Linear.lora)
    with Context(DEV="NULL", SLOP=0):
      with patch("tinygrad.llm.lora.parse_lora", side_effect=[({}, pairs1), ({}, pairs2)]):
        m0, _ = Transformer.from_gguf((kv, dict(entries)), max_context=64, loras=[("a.gguf", 1.0), ("b.gguf", 0.5)])
        self.assertIsInstance(m0, Transformer)
        self.assertIsNotNone(m0.output.lora)
        self.assertEqual(m0.output.lora[1].shape, (37, V))
        self.assertIsNotNone(m0.blk[1].attn_q.lora)
        self.assertEqual(m0.blk[1].attn_q.lora[0].shape, (7, D))

  def test_expert_lora_math_parity_and_ep_cpu(self):
    import numpy as np
    rng = np.random.default_rng(42)
    E, N, K, B, T, k = 6, 16, 12, 1, 3, 2
    with Context(DEV="CPU"):
      W = Tensor(rng.normal(0, 0.2, (E, N, K)).astype(np.float32))
      A1 = Tensor(rng.normal(0, 0.2, (E, 2, K)).astype(np.float16))
      B1 = Tensor(rng.normal(0, 0.2, (E, N, 2)).astype(np.float16))
      A2 = Tensor(rng.normal(0, 0.2, (E, 3, K)).astype(np.float16))
      B2 = Tensor(rng.normal(0, 0.2, (E, N, 3)).astype(np.float16))
      s1, s2 = 1.5, 0.75
      sel = Tensor(np.array([[[0, 4], [2, 5], [1, 3]]], dtype=np.int32))
      probs = Tensor(np.array([[[0.6, 0.4], [0.3, 0.7], [0.8, 0.2]]], dtype=np.float32))
      x_dn = Tensor(rng.normal(0, 0.5, (B, T, k, K)).astype(np.float32))
      x_gu = Tensor(rng.normal(0, 0.5, (B, T, 1, K)).astype(np.float32))
      with patch("tinygrad.llm.lora.parse_lora", side_effect=[
        ({}, {"blk.0.ffn_down_exps.weight": (A1, B1, 1.0)}),
        ({}, {"blk.0.ffn_down_exps.weight": (A2, B2, 0.5)}),
      ]):
        lmap = load_loras([("a.gguf", s1), ("b.gguf", s2 * 2.0)], target_shapes={"blk.0.ffn_down_exps.weight": (E, N, K)})
      lora = lmap["blk.0.ffn_down_exps.weight"]
      self.assertEqual(lora[0].shape, (E, 5, K))
      self.assertEqual(lora[1].shape, (E, 5, N))

      W_eff = W.numpy() + s1 * (B1.float().numpy() @ A1.float().numpy()) + s2 * (B2.float().numpy() @ A2.float().numpy())
      sel_np, probs_np, x_dn_np, x_gu_np = sel.numpy(), probs.numpy(), x_dn.numpy(), x_gu.numpy()
      ref_unred = np.einsum("btkj,btkij->btki", x_dn_np, W_eff[sel_np])
      ref_red = np.sum(ref_unred * probs_np[..., None], axis=-2, keepdims=True)
      ref_gu = np.einsum("btkj,btkij->btki", np.broadcast_to(x_gu_np, (B, T, k, K)), W_eff[sel_np])

      # 1. Unreduced per-expert (down + ExpertWeights)
      ew = ExpertWeights(E, K, N)
      ew.weight = W
      ew.lora = lora
      got_ew = ew(sel, x_dn).numpy()
      self.assertLess(float(np.max(np.abs(got_ew - ref_unred))), 2e-3)

      # 2. Broadcast input x: (B, T, 1, K) (gate/up style)
      got_gu = ew(sel, x_gu).numpy()
      self.assertLess(float(np.max(np.abs(got_gu - ref_gu))), 2e-3)

      # 3. Fused probs-reduced path (gfx900_moe_down_fused style)
      base_red = Tensor(np.sum(np.einsum("btkj,btkij->btki", x_dn_np, W.numpy()[sel_np]) * probs_np[..., None], axis=-2, keepdims=True))
      got_red = apply_expert_lora(sel, x_dn, base_red, lora, probs=probs).numpy()
      self.assertLess(float(np.max(np.abs(got_red - ref_red))), 2e-3)

      # 4. EP (axis=0) 2-device sharded path (both 5D and 4D out)
      devs = ("CPU:0", "CPU:1")
      with patch("tinygrad.llm.lora.parse_lora", side_effect=[
        ({}, {"blk.0.ffn_down_exps.weight": (A1, B1, 1.0)}),
        ({}, {"blk.0.ffn_down_exps.weight": (A2, B2, 0.5)}),
      ]):
        lmap_ep = load_loras([("a.gguf", s1), ("b.gguf", s2 * 2.0)], devices=devs,
                             shard_map={"blk.0.ffn_down_exps.weight": 0}, target_shapes={"blk.0.ffn_down_exps.weight": (E, N, K)})
      lora_ep = lmap_ep["blk.0.ffn_down_exps.weight"]
      W_np = W.numpy()
      base_ep_parts = []
      for d in range(2):
        lo, hi = d * (E // 2), (d + 1) * (E // 2)
        mask = ((sel_np >= lo) & (sel_np < hi)).astype(np.float32)
        part = np.sum(np.einsum("btkj,btkij->btki", x_dn_np, W_np[sel_np]) * (probs_np * mask)[..., None], axis=-2, keepdims=True)
        base_ep_parts.append(part)
      base_ep5 = Tensor(np.stack(base_ep_parts, axis=0)).shard(devs, 0).realize()
      x_ep = Tensor(np.stack([x_dn_np, x_dn_np], axis=0)).shard(devs, 0).realize()
      sel_sh = sel.shard(devs).realize()
      probs_sh = probs.shard(devs).realize()
      got_ep5 = apply_expert_lora(sel_sh, x_ep, base_ep5, lora_ep, probs=probs_sh).sum(0).numpy()
      self.assertLess(float(np.max(np.abs(got_ep5 - ref_red))), 2e-3)
      got_ep4 = apply_expert_lora(sel_sh, x_ep, base_ep5.squeeze(1), lora_ep, probs=probs_sh).sum(0).unsqueeze(0).numpy()
      self.assertLess(float(np.max(np.abs(got_ep4 - ref_red))), 2e-3)

  def test_expert_lora_qwen4_build_single_pipe_and_shard3_null(self):
    kv, entries = _make_synthetic_qwen4_weights(lambda _: "NULL", n_blk=2, D=256, H=3, H_kv=1, D_h=256, E=6, K_e=2, H_e=256, H_sh=64)
    E, D, H_e = 6, 256, 256
    pairs = {
      "blk.0.ffn_down_exps.weight": (Tensor.zeros((E, 2, H_e), dtype=dtypes.half, device="NULL"),
                                     Tensor.zeros((E, D, 2), dtype=dtypes.half, device="NULL"), 1.0),
      "blk.1.ffn_down_exps.weight": (Tensor.zeros((E, 2, H_e), dtype=dtypes.half, device="NULL"),
                                     Tensor.zeros((E, D, 2), dtype=dtypes.half, device="NULL"), 1.0),
      "blk.1.attn_output.weight": (Tensor.zeros((2, 3 * 256), dtype=dtypes.half, device="NULL"),
                                   Tensor.zeros((D, 2), dtype=dtypes.half, device="NULL"), 1.0),
    }
    with Context(DEV="NULL", SLOP=2), patch("tinygrad.llm.ops.amd_target", return_value=(9, 0, 0)):
      for kw, exp_dev in [({}, "NULL"), ({"pipeline": 2}, "NULL:1"), ({"shard": 3}, ("NULL", "NULL:1", "NULL:2"))]:
        with patch("tinygrad.llm.lora.parse_lora", return_value=({}, pairs)):
          m, _ = Transformer.from_gguf((kv, dict(entries)), max_context=64, loras=[("exp.gguf", 1.0)], **kw)
          self.assertIsInstance(m, LLMRunner)
          self.assertIn("__lora__.blk.1.ffn_down_exps.weight.a", m.weights)
          self.assertEqual(m.weights["__lora__.blk.1.ffn_down_exps.weight.a"].shape, (E, 2, H_e))
          self.assertEqual(m.weights["__lora__.blk.1.ffn_down_exps.weight.bt"].shape, (E, 2, D))
          self.assertEqual(m.weights["__lora__.blk.1.ffn_down_exps.weight.a"].device, exp_dev)
          step = m.jits[1].fxn
          assert step is not None
          out_dec = step(Tensor([[1]], dtype=dtypes.int32, device="NULL"),
                         Tensor([0.0], device="NULL"), 0)
          Tensor.export(out_dec)
    with Context(DEV="NULL", SLOP=0):
      with patch("tinygrad.llm.lora.parse_lora", return_value=({}, pairs)):
        m0, _ = Transformer.from_gguf((kv, dict(entries)), max_context=64, loras=[("exp.gguf", 1.0)])
        self.assertIsInstance(m0, Transformer)
        self.assertIsNotNone(m0.blk[1].ffn_down_exps.lora)
        self.assertEqual(m0.blk[1].ffn_down_exps.lora[0].shape, (E, 2, H_e))

if __name__ == "__main__":
  unittest.main()
