from __future__ import annotations
import os, pathlib, struct, tempfile, unittest
from unittest.mock import patch
import numpy as np
from tinygrad import Context, Device, Tensor, TinyJit, UOp, dtypes
from tinygrad.helpers import prod
from tinygrad.llm.cli import export_llm_jit, load_llm_jit
from tinygrad.llm.gguf import (
  GGUFPackedTable, _warm_ple_table, find_packed, gguf_load_devices, gguf_parse, gguf_shard,
)
from tinygrad.llm.model import Transformer
from tinygrad.llm.runner import LLMRunner, _clone_jit, _clone_slot_jits
from tinygrad.uop.ops import Ops
from test.null.test_llm_parallel import _make_cpu_stateful_runner, _run_seq_reference


def _write_minimal_gguf(path:pathlib.Path, kv:dict[str, tuple[int, object]], tensors:list[tuple[str, tuple[int, ...], int, bytes]]) -> None:
  """Writes a minimal valid GGUF v3 file with scalar/string/array metadata and 32-byte aligned tensor payloads."""
  out = bytearray(b"GGUF")
  out += struct.pack("<iqq", 3, len(tensors), len(kv))
  def _wstr(s:str) -> None:
    b = s.encode("utf-8")
    out.extend(struct.pack("<Q", len(b)))
    out.extend(b)
  for k, (typ, val) in kv.items():
    _wstr(k)
    out += struct.pack("<i", typ)
    if typ == 8:
      assert isinstance(val, str)
      _wstr(val)
    elif typ == 9:
      assert isinstance(val, tuple)
      et, arr = val
      out += struct.pack("<iQ", et, len(arr))
      if et == 8:
        for s in arr: _wstr(s)
      elif et == 4:
        out += struct.pack(f"<{len(arr)}I", *arr)
      elif et == 5:
        out += struct.pack(f"<{len(arr)}i", *arr)
      elif et == 6:
        out += struct.pack(f"<{len(arr)}f", *arr)
      else:
        raise ValueError(f"unsupported test array elem type {et}")
    elif typ == 4:
      out += struct.pack("<I", val)
    elif typ == 5:
      out += struct.pack("<i", val)
    elif typ == 6:
      out += struct.pack("<f", val)
    else:
      raise ValueError(f"unsupported test kv type {typ}")
  offs: list[int] = []
  pos = 0
  for _, _, _, payload in tensors:
    pad = (-pos) % 32
    pos += pad
    offs.append(pos)
    pos += len(payload)
  for (name, dims, typ, _), off in zip(tensors, offs):
    _wstr(name)
    out += struct.pack("<I", len(dims))
    for d in reversed(dims): out += struct.pack("<Q", d)
    out += struct.pack("<iQ", typ, off)
  pad = (-len(out)) % 32
  if pad: out += bytes(pad)
  data_base = len(out)
  for (_, _, _, payload), off in zip(tensors, offs):
    while len(out) < data_base + off: out.append(0)
    out += payload
  path.write_bytes(bytes(out))


class TestFastGGUFLoading(unittest.TestCase):
  def test_gguf_parse_fast_arrays(self):
    with tempfile.TemporaryDirectory() as td:
      p = pathlib.Path(td) / "meta.gguf"
      tokens = [f"tok_{i}" for i in range(512)]
      ttypes = [i % 4 for i in range(512)]
      scores = [float(i) * 0.25 for i in range(512)]
      raw_w = np.arange(32, dtype=np.float32).tobytes()
      _write_minimal_gguf(p, {
        "general.architecture": (8, "llama"),
        "tokenizer.ggml.tokens": (9, (8, tokens)),
        "tokenizer.ggml.token_type": (9, (5, ttypes)),
        "tokenizer.ggml.scores": (9, (6, scores)),
        "llama.block_count": (4, 1),
      }, [("blk.0.w", (32,), 0, raw_w)])
      kv, entries = gguf_parse(p)
      self.assertEqual(kv["tokenizer.ggml.tokens"], tokens)
      self.assertEqual(kv["tokenizer.ggml.token_type"], ttypes)
      self.assertEqual(kv["tokenizer.ggml.scores"], scores)
      self.assertEqual(kv["llama.block_count"], 1)
      self.assertIn("blk.0.w", entries)

  def test_gguf_load_devices_coalesced_parity_and_sync_before_fadvise(self):
    with Context(DEV="CPU"):
      rng = np.random.default_rng(7)
      # Build mixed F32, F16, and Q8_0 (34 bytes per 32 elements) tensors in a real DISK GGUF file
      w0 = rng.standard_normal((16, 32)).astype(np.float32)
      w1 = rng.standard_normal((8, 32)).astype(np.float16)
      # Q8_0: 2 bytes f16 scale + 32 bytes int8 per block (shape (4, 64) -> 8 blocks -> 272 bytes)
      q8_blocks = bytearray()
      for _ in range(8):
        q8_blocks += np.float16(0.125).tobytes()
        q8_blocks += rng.integers(-64, 64, size=32, dtype=np.int8).tobytes()
      w2 = rng.standard_normal((12, 32)).astype(np.float32)
      tensors = [
        ("t0", (16, 32), 0, w0.tobytes()),
        ("t1", (8, 32), 1, w1.tobytes()),
        ("t2_q8", (4, 64), 8, bytes(q8_blocks)),
        ("t3", (12, 32), 0, w2.tobytes()),
      ]
      with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "weights.gguf"
        _write_minimal_gguf(p, {"general.architecture": (8, "test")}, tensors)
        _, entries = gguf_parse(p)
        dmap = {k: "CPU" for k in entries}

        # Verify sync-before-fadvise ordering (09133bfa9 safety invariant!)
        events: list[str] = []
        orig_sync = Device["CPU"].synchronize
        def spy_sync(*a, **kw):
          events.append("sync")
          return orig_sync(*a, **kw)
        def spy_drop(data):
          events.append("drop")

        with patch.object(Device["CPU"], "synchronize", side_effect=spy_sync), \
             patch("tinygrad.llm.gguf._drop_disk_pages", side_effect=spy_drop), \
             patch.dict(os.environ, {"GGUF_COALESCE_MB": "64"}):
          coalesced = gguf_load_devices(entries, dmap)

        self.assertIn("sync", events)
        self.assertIn("drop", events)
        self.assertLess(events.index("sync"), events.index("drop"), "MUST synchronize before dropping disk pages!")

        # Compare against uncoalesced load
        with patch.dict(os.environ, {"GGUF_COALESCE_MB": "0"}):
          uncoalesced = gguf_load_devices(entries, dmap)

        # Verify coalescing shared a single underlying base buffer for all 4 adjacent tensors (before .numpy() realizes decoded tensors)
        bases = {u for k in entries for u in coalesced[k].uop.toposort() if u.op is Ops.BUFFER}
        self.assertEqual(len(bases), 1)
        # Verify find_packed works zero-copy on coalesced Q8_0 weight
        fp = find_packed(coalesced["t2_q8"], 64)
        self.assertIsNotNone(fp)
        assert fp is not None
        self.assertEqual(fp[0], 8)
        self.assertIsNotNone(fp[1].uop.contiguous_view())
        for k in entries:
          np.testing.assert_allclose(coalesced[k].numpy(), uncoalesced[k].numpy(), rtol=0, atol=0)

  def test_gguf_shard_batched_parity_and_sync_before_fadvise(self):
    with Context(DEV="CPU"):
      rng = np.random.default_rng(11)
      w0 = rng.standard_normal((8, 32)).astype(np.float32)
      w1 = rng.standard_normal((16, 32)).astype(np.float32)
      with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "shard.gguf"
        _write_minimal_gguf(p, {"general.architecture": (8, "test")}, [
          ("w0", (8, 32), 0, w0.tobytes()),
          ("w1", (16, 32), 0, w1.tobytes()),
        ])
        _, entries = gguf_parse(p)
        events: list[str] = []
        orig_sync = Device["CPU"].synchronize
        with patch.object(Device["CPU"], "synchronize", side_effect=lambda *a, **kw: (events.append("sync"), orig_sync(*a, **kw))[1]), \
             patch("tinygrad.llm.gguf._drop_disk_pages", side_effect=lambda _: events.append("drop")), \
             patch.dict(os.environ, {"GGUF_SHARD_BATCH_MB": "1"}):
          loaded = gguf_shard(entries, ("CPU",))
        self.assertLess(events.index("sync"), events.index("drop"))
        np.testing.assert_allclose(loaded["w0"].numpy(), w0)
        np.testing.assert_allclose(loaded["w1"].numpy(), w1)

  def test_warm_ple_table_gil_free_file_read(self):
    with tempfile.TemporaryDirectory() as td:
      p = pathlib.Path(td) / "ple.bin"
      p.write_bytes(bytes(range(256)) * 512)
      # Should read the full slice cleanly via non-O_DIRECT FileIO without raising
      _warm_ple_table(str(p), None, 0, p.stat().st_size)


class TestFastWarmupAndJitCloning(unittest.TestCase):
  def test_slot_jit_cloning_bit_exact_cpu_parity(self):
    with Context(DEV="CPU"):
      ref = _make_cpu_stateful_runner(n_slots=1, seed=101)
      prompt_a = [3, 7, 11, 5, 2]
      prompt_b = [19, 4, 8, 12]
      ref_a = _run_seq_reference(ref, prompt_a, max_tokens=6)
      ref_b = _run_seq_reference(ref, prompt_b, max_tokens=6)

      multi = _make_cpu_stateful_runner(n_slots=2, seed=101)
      multi._share_slot_jits = True
      multi.warmup(1)

      sr0, sr1 = multi.slot_runners[0], multi.slot_runners[1]
      self.assertIsNotNone(sr0.jits[1].captured)
      self.assertIsNotNone(sr1.jits[1].captured)
      self.assertIsNotNone(sr0.jits[4].captured)
      self.assertIsNotNone(sr1.jits[4].captured)
      # Same compiled linear shared, distinct cache/output buffers!
      self.assertIs(sr0.jits[1].captured.src[0], sr1.jits[1].captured.src[0])
      self.assertIsNot(sr0.jits[1].captured.src[2], sr1.jits[1].captured.src[2])

      # Interleave prefill and decode across slot 0 and slot 1; outputs MUST be bit-exact with 1-slot reference!
      out_a = [int(sr0.prefill_range(prompt_a, 0, len(prompt_a)).item())]
      out_b = [int(sr1.prefill_range(prompt_b, 0, len(prompt_b)).item())]
      ha, hb = list(prompt_a) + out_a, list(prompt_b) + out_b
      for _ in range(5):
        ta, tb = multi.decode_batch((0, 1), [out_a[-1], out_b[-1]], [len(ha) - 1, len(hb) - 1], [ha, hb], [0.0, 0.0])
        out_a.append(int(ta.item()))
        out_b.append(int(tb.item()))
        ha.append(out_a[-1])
        hb.append(out_b[-1])
      self.assertEqual(out_a, ref_a)
      self.assertEqual(out_b, ref_b)

  def test_export_and_load_llm_jit_multislot_cpu_parity(self):
    with Context(DEV="CPU"):
      multi = _make_cpu_stateful_runner(n_slots=2, seed=202)
      multi._share_slot_jits = True
      multi.warmup(1)
      prompt_a = [1, 9, 4, 15, 6]
      prompt_b = [22, 3, 17]
      # Compute reference outputs from original multi-slot runner
      sr0, sr1 = multi.slot_runners[0], multi.slot_runners[1]
      ref_a = [int(sr0.prefill_range(prompt_a, 0, len(prompt_a)).item())]
      ref_b = [int(sr1.prefill_range(prompt_b, 0, len(prompt_b)).item())]
      ha, hb = list(prompt_a) + ref_a, list(prompt_b) + ref_b
      for _ in range(4):
        ta, tb = multi.decode_batch((0, 1), [ref_a[-1], ref_b[-1]], [len(ha) - 1, len(hb) - 1], [ha, hb], [0.0, 0.0])
        ref_a.append(int(ta.item())); ref_b.append(int(tb.item()))
        ha.append(ref_a[-1]); hb.append(ref_b[-1])

      with tempfile.TemporaryDirectory() as td:
        jit_fn = str(pathlib.Path(td) / "multi.jit")
        export_llm_jit(multi, jit_fn, refs={}, arch="test")
        kv = {"general.architecture": "test", "tokenizer.ggml.tokens": [str(i) for i in range(64)]}
        loaded, max_ctx = load_llm_jit(jit_fn, kv, {}, refs={})
        self.assertEqual(max_ctx, multi.max_context)
        self.assertEqual(loaded.n_slots, 2)
        self.assertIn((0, 1), loaded.batch_decode_jits)

        lsr0, lsr1 = loaded.slot_runners[0], loaded.slot_runners[1]
        got_a = [int(lsr0.prefill_range(prompt_a, 0, len(prompt_a)).item())]
        got_b = [int(lsr1.prefill_range(prompt_b, 0, len(prompt_b)).item())]
        lha, lhb = list(prompt_a) + got_a, list(prompt_b) + got_b
        for _ in range(4):
          ta, tb = loaded.decode_batch((0, 1), [got_a[-1], got_b[-1]], [len(lha) - 1, len(lhb) - 1], [lha, lhb], [0.0, 0.0])
          got_a.append(int(ta.item())); got_b.append(int(tb.item()))
          lha.append(got_a[-1]); lhb.append(got_b[-1])
        self.assertEqual(got_a, ref_a)
        self.assertEqual(got_b, ref_b)

  def test_qwen4_fast_warmup_pipe_cloning_and_export_reload(self):
    if Device.DEFAULT != "NULL" or Device["NULL"].renderer.__class__.__name__ != "HIPRenderer":
      self.skipTest("requires DEV=NULL:HIP:gfx900")
    from slopkernels.test.test_qwen4 import _make_qwen4_entries

    kv, entries, _, _ = _make_qwen4_entries(np.random.default_rng(405), ctx=2048, top_k=256, use_ple=True)
    kv["qwen4exp.block_count"] = 4
    kv["qwen4exp.attention.recurrent_layers"] = [True, False, True, False]
    kv["qwen4exp.attention.compress_ratios"] = [0, 4, 0, 4]
    kv["tokenizer.ggml.tokens"] = [str(i) for i in range(kv["qwen4exp.vocab_size"] if "qwen4exp.vocab_size" in kv else int(entries["token_embd.weight"][1][0]))]
    for k, v in list(entries.items()):
      if k.startswith("blk.0."): entries["blk.2." + k[6:]] = v
      elif k.startswith("blk.1.") and ".ple_" not in k: entries["blk.3." + k[6:]] = v

    # Pack entries into a real temporary DISK file so coalesced gguf_load_devices + --export/--jit run end-to-end
    chunks, offs, pos = [], {}, 0
    for k, (d, sh, typ) in entries.items():
      b = d.realize().data().tobytes()
      pad = (-pos) % 32
      if pad: chunks.append(bytes(pad)); pos += pad
      offs[k] = (pos, len(b), sh, typ)
      chunks.append(b); pos += len(b)

    with tempfile.TemporaryDirectory() as td:
      blob_p = pathlib.Path(td) / "qwen4.bin"
      blob_p.write_bytes(b"".join(chunks))
      disk_t = Tensor(blob_p)
      disk_entries = {k: (disk_t[off:off+nb], sh, typ) for k, (off, nb, sh, typ) in offs.items()}

      with (patch("tinygrad.llm.model.gguf_parse", side_effect=lambda *_: (dict(kv), dict(disk_entries))),
            patch("tinygrad.llm.ops.amd_target", return_value=(9, 0, 0)),
            patch("tinygrad.llm.ops.expert_moe", return_value=None),
            patch("slopkernels.models.check_supported", return_value=None),
            patch.dict(os.environ, {"PLE_WARM": "0", "WARMUP_FULL": "0"}), Context(SLOP=2, PIPE_OVERLAP=1, NULL_ALLOW_COPYOUT=1)):
        model, _ = Transformer.from_gguf("fake.gguf", max_context=2048, pipeline=(2, 1, 1), n_slots=2)
        assert isinstance(model, LLMRunner)
        model.warmup(1)

        sr0, sr1 = model.slot_runners[0], model.slot_runners[1]
        # Default fast warmup skips unreachable cs=1024, warms pipe cs=512 & 256 + clones & pre-links all 3 mb slots & slot 1!
        self.assertIsNotNone(sr0.jits[1].captured)
        self.assertIsNotNone(sr0.jits[64].captured)
        self.assertIsNotNone(sr0.jits[256].captured)
        self.assertIsNotNone(sr0.jits[512].captured)
        self.assertIsNone(sr0.jits[1024].captured)
        self.assertIn(512, sr0._pipe_stage_jits)
        self.assertIn(256, sr0._pipe_stage_jits)
        self.assertEqual(len(sr0._pipe_stage_jits[512]), 3)
        self.assertEqual(len(sr0._pipe_stage_jits[256]), 3)
        for pcs in (512, 256):
          for mb in range(3):
            for st in range(3):
              self.assertIsNotNone(sr0._pipe_stage_jits[pcs][mb][st].captured)
              self.assertIsNotNone(sr1._pipe_stage_jits[pcs][mb][st].captured)
              self.assertIsNotNone(sr1._pipe_stage_jits[pcs][mb][st]._linked)
        for cs in (1, 64, 256, 512):
          self.assertIsNotNone(sr1.jits[cs]._linked)
        # Distinct output buffers across microbatch slots 0, 1, 2
        self.assertIsNot(sr0._pipe_stage_jits[512][0][0].captured.src[2], sr0._pipe_stage_jits[512][1][0].captured.src[2])
        # Slot 1 cloned from Slot 0 with shared linear and distinct caches
        self.assertIs(sr0.jits[1].captured.src[0], sr1.jits[1].captured.src[0])
        self.assertIsNot(sr0.jits[1].captured.src[2], sr1.jits[1].captured.src[2])

        # Export & reload via --export / --jit (ZERO warmup, pre-linked on load!)
        jit_fn = str(pathlib.Path(td) / "qwen4_pipe.jit")
        export_llm_jit(model, jit_fn, refs={}, arch="qwen4exp", pipe_splits=(2, 1, 1))
        loaded, max_ctx = load_llm_jit(jit_fn, dict(kv), dict(disk_entries), refs={})
        self.assertEqual(max_ctx, 2048)
        self.assertEqual(loaded.n_slots, 2)
        for pcs in (512, 256):
          self.assertIn(pcs, loaded.slot_runners[0]._pipe_stage_jits)
          self.assertEqual(len(loaded.slot_runners[0]._pipe_stage_jits[pcs]), 3)
          self.assertEqual(len(loaded.slot_runners[1]._pipe_stage_jits[pcs]), 3)
          for mb in range(3):
            for st in range(3):
              self.assertIsNotNone(loaded.slot_runners[0]._pipe_stage_jits[pcs][mb][st]._linked)
              self.assertIsNotNone(loaded.slot_runners[1]._pipe_stage_jits[pcs][mb][st]._linked)
        self.assertIn((0, 1), loaded.batch_decode_jits)
        # Execute reloaded model directly without any warmup!
        next(loaded.slot_runners[0].generate([1] * 1024, chunk_size=512, checkpoint=False))
        next(loaded.slot_runners[1].generate([2] * 64, chunk_size=64, checkpoint=False))
        loaded.decode_batch((0, 1), [3, 4], [1, 1], [[1, 3], [2, 4]], [0.0, 0.0])


if __name__ == "__main__":
  unittest.main()
