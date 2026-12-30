# tinygrad.llm

Local OpenAI-compatible inference server and CLI for GGUF / HuggingFace LLMs.

```bash
python3 -m tinygrad.llm -m <model.gguf> --serve 8080
```

# Live trace socket

`LLMServer` exposes a zero-overhead Unix domain socket (`AF_UNIX`, `SOCK_STREAM`, mode `0600`) that streams newline-delimited JSON (**NDJSON**) events for live debugging of requests, slots, KV/RAM cache hits, prefix divergences, and MTP acceptance.

- **Zero overhead when idle**: nothing is formatted, hashed, buffered, or written to disk unless at least one subscriber is connected.
- **Non-blocking broadcast**: stalled or disconnected subscribers are dropped immediately so tracing never slows down inference.
- **Default path**: `/tmp/tinygrad-llm-<port>.sock` (printed at startup as `*** trace sock: ...` and unlinked on shutdown).

## CLI (`tinygrad.llm.trace`)

Use `python3 -m tinygrad.llm.trace` (auto-discovers `/tmp/tinygrad-llm-*.sock`; add `--json` for raw NDJSON).

### Examples

Instant live snapshot of active slots, KV pages, and RAM cache

```bash
python3 -m tinygrad.llm.trace --snapshot
```

Bounded 15-second capture with a summary (safe for scripts and agents)

```bash
python3 -m tinygrad.llm.trace -t 15 --summary
```

Wait for 3 completed requests, hiding 1 Hz progress ticks

```bash
python3 -m tinygrad.llm.trace -r 3 --no-progress
```

Find cache busts (`cache < 80%`) and print exact token divergence (`prefix_diff`)

```bash
python3 -m tinygrad.llm.trace --cache-miss-only
```

Wait silently for a specific event/pattern (e.g. a COW prefix fork) and exit once that request finishes

```bash
python3 -m tinygrad.llm.trace -m COW --no-progress --until-done
```

Filter by slot or client session header (`x-session-id` / `x-opencode-session`)

```bash
python3 -m tinygrad.llm.trace --slot 1 --session ses_
```

Raw NDJSON output for `jq` or scripts

```bash
python3 -m tinygrad.llm.trace --json -t 10 | jq 'select(.event == "req_done")'
```

## Events

Every line is a JSON object with `ts` (Unix epoch seconds) and `event`:

| Event | When | Key fields |
|---|---|---|
| `hello` | Immediately on connect | `model`, `n_slots`, `max_context`, `active_requests`, `active_slots`, `media_queued`, `kv_used_toks`, `kv_total_toks`, `ram_used_mb`, `ram_max_mb`, `ram_entries`, `preemptions` |
| `req_received` | Request parsed & tokenized | `req_id`, `path`, `client`, `headers` (auth/cookie redacted to `***`), `model`, `eff`, `stream`, `max_tokens`, `temperature`, `tools_count`, `tool_names`, `tool_choice`, `n_messages`, `roles`, `has_reasoning_history`, `n_images`, `in_tokens`, `sys_prefix_len`, `prep_ms`, `sys_sha`, `prompt_sha`, `first_msg`, `last_msg` |
| `req_attached` | Slot assigned | `req_id`, `slot`, `in_tokens`, `cached_tokens`, `new_in`, `cache_pct`, `cache_source` (`VRAM`/`RAM`/`miss`), `prep_ms`, `restore_ms`, `mtp_ready`, `active_slots`, `kv_used_pages`, `kv_total_pages`, `prefix_diff` (when `cache_pct < 80%` and `new_in > 64`: `peer_slot`, `common_prefix`, `peer_len`, `req_at_div`, `peer_at_div`) |
| `req_progress` | ~1 Hz while prefilling or decoding | `req_id`, `slot`, `eff`, `phase` (`encoding_image`/`prefilling`/`decoding`), `pf_done`/`new_in`/`pp_tok_s` or `out_tokens`/`tg_tok_s`/`mtp_pct`, `elapsed_s`, live KV/RAM/slot stats |
| `prefill_done` | First token emitted | `req_id`, `slot`, `media`, `cached_tokens`, `new_in`, `prompt_ms`, `pp_tok_s` |
| `req_done` | Request finished / aborted | `req_id`, `slot`, `media`, `eff`, `in_tokens`, `cached_tokens`, `new_in`, `cache_pct`, `cache_source`, `prep_ms`, `restore_ms`, `prompt_ms`, `pp_tok_s`, `tg_tok_s`, `out_tokens`, `draft_n`, `draft_n_accepted`, `mtp_pct`, `total_ms`, `finish_reason`, `disconnected`, `error`, live KV/RAM/slot stats |
| `req_cancelled` | Client disconnected while queued | `req_id`, `stage` (`queue`/`media_queue`) |
| `req_error` | Prompt rejected before scheduling | `path`, `code` (`context_length_exceeded`), `in_tokens`, `max_context` |
| `tool_parse_failed` | Malformed model tool call | `snippet` |

## Configuration

| Option / Env var | Default | Description |
|---|---|---|
| `--trace_sock PATH` / `LLM_TRACE_SOCK` | `/tmp/tinygrad-llm-<port>.sock` | Override Unix socket path; set to `""` or `0` to disable |
