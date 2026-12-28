from __future__ import annotations
import json, os, pathlib, sys, tempfile, unittest
from unittest.mock import patch

from tinygrad.llm.cli import apply_config_env, load_config_file, parse_args


class TestLLMConfig(unittest.TestCase):
  def _write(self, td:str, name:str, text:str) -> pathlib.Path:
    p = pathlib.Path(td) / name
    p.write_text(text, encoding="utf-8")
    return p

  def test_toml_full_config_and_types(self):
    with tempfile.TemporaryDirectory() as td:
      cfg_p = self._write(td, "prod.toml", """
model = "/models/qwen4.gguf"
pipeline = [13, 13, 14]
shard = 1
max_context = 32768
kv_quant = "q8_0"
parallel = 2
mtp = 2
serve = 8080
host = "127.0.0.1"
alias = "qwen4-prod"
api_key = "secret"
warmup = true
jit = "/tmp/model.jit"
mmproj = "/models/mmproj.gguf"
lora = ["/loras/a.gguf:1.0", "/loras/b.gguf:0.5"]
temp = 0.6
top_p = 0.95
top_k = 40
min_p = 0.05
predict = 4096
reasoning_effort = "high"
image-min-tokens = 512
image-max-tokens = 1024

[chat_template_kwargs]
enable_thinking = true
""")
      args = parse_args(["--config", str(cfg_p)], reexec=False)
      self.assertEqual(args.model, "/models/qwen4.gguf")
      self.assertEqual(args.pipeline, (13, 13, 14))
      self.assertEqual(args.shard, 1)
      self.assertEqual(args.max_context, 32768)
      self.assertEqual(args.kv_quant, "q8_0")
      self.assertEqual(args.parallel, 2)
      self.assertEqual(args.mtp, 2)
      self.assertEqual(args.serve, 8080)
      self.assertEqual(args.host, "127.0.0.1")
      self.assertEqual(args.alias, "qwen4-prod")
      self.assertEqual(args.api_key, "secret")
      self.assertTrue(args.warmup)
      self.assertEqual(args.jit, pathlib.Path("/tmp/model.jit"))
      self.assertEqual(args.mmproj, "/models/mmproj.gguf")
      self.assertEqual(args.lora, ["/loras/a.gguf:1.0", "/loras/b.gguf:0.5"])
      self.assertAlmostEqual(args.temp, 0.6)
      self.assertAlmostEqual(args.top_p, 0.95)
      self.assertEqual(args.top_k, 40)
      self.assertAlmostEqual(args.min_p, 0.05)
      self.assertEqual(args.predict, 4096)
      self.assertEqual(args.reasoning_effort, "high")
      self.assertEqual(args.image_min_tokens, 512)
      self.assertEqual(args.image_max_tokens, 1024)
      self.assertEqual(json.loads(args.chat_template_kwargs), {"enable_thinking": True})

  def test_json_config_variants(self):
    with tempfile.TemporaryDirectory() as td:
      cfg_p = self._write(td, "b2b.json", json.dumps({
        "model": "/models/qwen4.gguf",
        "shard": 3,
        "pipeline": "12,14,14",
        "serve": True,
        "lora": "/loras/single.gguf:0.75",
        "benchmark": [2048, 50],
      }))
      args = parse_args(["-c", str(cfg_p)], reexec=False)
      self.assertEqual(args.shard, 3)
      self.assertEqual(args.pipeline, (12, 14, 14))
      self.assertEqual(args.serve, 8000)
      self.assertEqual(args.lora, ["/loras/single.gguf:0.75"])
      self.assertEqual(args.benchmark, (2048, 50))

      cfg_p2 = self._write(td, "p_int.json", json.dumps({"pipeline": 3, "serve": False, "benchmark": "512,20"}))
      args2 = parse_args(["--config", str(cfg_p2)], reexec=False)
      self.assertEqual(args2.pipeline, 3)
      self.assertIsNone(args2.serve)
      self.assertEqual(args2.benchmark, (512, 20))

  def test_cli_flags_override_config(self):
    with tempfile.TemporaryDirectory() as td:
      cfg_p = self._write(td, "base.toml", """
model = "/models/base.gguf"
pipeline = [12, 14, 14]
serve = 8000
temp = 0.7
mtp = 2
lora = ["/loras/a.gguf", "/loras/b.gguf"]
""")
      args = parse_args([
        "--config", str(cfg_p),
        "--model", "/models/override.gguf",
        "--pipeline", "13,13,14",
        "--serve", "9000",
        "--temp", "0.0",
        "--mtp", "1",
        "--lora", "/loras/cli.gguf:0.25",
      ], reexec=False)
      self.assertEqual(args.model, "/models/override.gguf")
      self.assertEqual(args.pipeline, (13, 13, 14))
      self.assertEqual(args.serve, 9000)
      self.assertEqual(args.temp, 0.0)
      self.assertEqual(args.mtp, 1)
      self.assertEqual(args.lora, ["/loras/cli.gguf:0.25"])

  def test_env_precedence_and_reexec_guard(self):
    cfg = {"env": {"DEV": "AMD", "SLOP": 2, "KV_Q8": True, "GFX900_Q8_ULTRA": False}}

    # 1. Shell env beats config [env]; new keys trigger a single re-exec with -m tinygrad.llm
    with patch.dict(os.environ, {"DEV": "NULL"}, clear=True), patch("os.execv") as m_exec:
      changed = apply_config_env(cfg, argv=["/repo/tinygrad/llm/__main__.py", "--config", "c.toml", "--serve"], reexec=True)
      self.assertTrue(changed)
      self.assertEqual(os.environ["DEV"], "NULL")  # shell env wins!
      self.assertEqual(os.environ["SLOP"], "2")
      self.assertEqual(os.environ["KV_Q8"], "1")
      self.assertEqual(os.environ["GFX900_Q8_ULTRA"], "0")
      self.assertEqual(os.environ["_TINYGRAD_LLM_CONFIG_REEXEC"], "1")
      m_exec.assert_called_once_with(sys.executable, [sys.executable, "-m", "tinygrad.llm", "--config", "c.toml", "--serve"])

    # 2. Re-exec guard prevents any loop even if keys were missing
    with patch.dict(os.environ, {"_TINYGRAD_LLM_CONFIG_REEXEC": "1"}, clear=True), patch("os.execv") as m_exec:
      changed = apply_config_env(cfg, argv=["/repo/tinygrad/llm/cli.py", "--config", "c.toml"], reexec=True)
      self.assertTrue(changed)
      self.assertEqual(os.environ["DEV"], "AMD")
      m_exec.assert_not_called()

    # 3. No re-exec when all [env] keys are already present in os.environ
    with patch.dict(os.environ, {"DEV": "NULL", "SLOP": "2", "KV_Q8": "1", "GFX900_Q8_ULTRA": "0"}, clear=True), patch("os.execv") as m_exec:
      changed = apply_config_env(cfg, argv=["/repo/tinygrad/llm/__main__.py", "--config", "c.toml"], reexec=True)
      self.assertFalse(changed)
      m_exec.assert_not_called()

    # 4. Non-module entry point keeps argv verbatim
    with patch.dict(os.environ, {}, clear=True), patch("os.execv") as m_exec:
      apply_config_env({"env": {"SLOP": 2}}, argv=["/usr/local/bin/tinygrad-llm", "--config", "c.toml"], reexec=True)
      m_exec.assert_called_once_with(sys.executable, [sys.executable, "/usr/local/bin/tinygrad-llm", "--config", "c.toml"])

  def test_invalid_config_raises(self):
    with tempfile.TemporaryDirectory() as td:
      bad_key = self._write(td, "bad.toml", "unknown_option = 123\n")
      with self.assertRaises(ValueError):
        parse_args(["--config", str(bad_key)], reexec=False)
      bad_kv = self._write(td, "badkv.toml", "kv_quant = \"int4\"\n")
      with self.assertRaises(ValueError):
        parse_args(["--config", str(bad_kv)], reexec=False)

  def test_cache_ram_cli_and_toml(self):
    # Default is None (falls back to CACHE_RAM_MB env var, default 0)
    self.assertIsNone(parse_args([], reexec=False).cache_ram)
    self.assertEqual(parse_args(["--cache_ram", "8192"], reexec=False).cache_ram, 8192)
    self.assertEqual(parse_args(["--cache-ram", "4096"], reexec=False).cache_ram, 4096)
    with tempfile.TemporaryDirectory() as td:
      p1 = self._write(td, "ram1.toml", "cache_ram = 8192\n")
      self.assertEqual(parse_args(["--config", str(p1)], reexec=False).cache_ram, 8192)
      # CLI overrides TOML (including 0 to disable)
      self.assertEqual(parse_args(["--config", str(p1), "--cache_ram", "0"], reexec=False).cache_ram, 0)
      p2 = self._write(td, "ram2.toml", "cache-ram = 2048\n")
      self.assertEqual(parse_args(["--config", str(p2)], reexec=False).cache_ram, 2048)
      # Misplaced under [env] is rejected
      p_bad = self._write(td, "bad_ram.toml", "[env]\ncache_ram = 8192\n")
      with self.assertRaises(ValueError):
        parse_args(["--config", str(p_bad)], reexec=False)


  def test_disk_cache_cli_and_toml(self):
    # Defaults
    d = parse_args([], reexec=False)
    self.assertIsNone(d.cache_dir)
    self.assertEqual(d.cache_disk_mb, 4096)
    self.assertEqual(d.cache_disk_ttl_days, 14.0)

    # CLI flags (both underscore and hyphen variants)
    a1 = parse_args(["--cache_dir", "~/kv-cache", "--cache_disk_mb", "2048", "--cache_disk_ttl_days", "7.5"], reexec=False)
    self.assertEqual(a1.cache_dir, "~/kv-cache")
    self.assertEqual(a1.cache_disk_mb, 2048)
    self.assertEqual(a1.cache_disk_ttl_days, 7.5)

    a2 = parse_args(["--cache-dir", "/tmp/kvc", "--cache-disk-mb", "1024", "--cache-disk-ttl-days", "0"], reexec=False)
    self.assertEqual(a2.cache_dir, "/tmp/kvc")
    self.assertEqual(a2.cache_disk_mb, 1024)
    self.assertEqual(a2.cache_disk_ttl_days, 0.0)

    # TOML config + CLI override
    with tempfile.TemporaryDirectory() as td:
      p1 = self._write(td, "disk.toml", """
cache_dir = "~/.cache/tg-kv"
cache_disk_mb = 8192
cache_disk_ttl_days = 30
""")
      t1 = parse_args(["--config", str(p1)], reexec=False)
      self.assertEqual(t1.cache_dir, "~/.cache/tg-kv")
      self.assertEqual(t1.cache_disk_mb, 8192)
      self.assertEqual(t1.cache_disk_ttl_days, 30.0)

      # Hyphen keys in TOML + CLI override
      p2 = self._write(td, "disk2.toml", """
cache-dir = "/var/tmp/tg-kv"
cache-disk-mb = 512
cache-disk-ttl-days = 3.5
""")
      t2 = parse_args(["--config", str(p2), "--cache_disk_mb", "1024", "--cache_disk_ttl_days", "0"], reexec=False)
      self.assertEqual(t2.cache_dir, "/var/tmp/tg-kv")
      self.assertEqual(t2.cache_disk_mb, 1024)
      self.assertEqual(t2.cache_disk_ttl_days, 0.0)

      # Misplaced under [env] is rejected
      p_bad = self._write(td, "bad_disk.toml", "[env]\ncache_dir = \"/tmp/x\"\n")
      with self.assertRaises(ValueError):
        parse_args(["--config", str(p_bad)], reexec=False)


if __name__ == "__main__":
  unittest.main()
