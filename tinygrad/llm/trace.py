"""CLI subscriber for tinygrad.llm's Unix domain socket trace broadcaster (_TraceBus).

Examples:
  python3 -m tinygrad.llm.trace --snapshot          # instant active-slot / KV / RAM snapshot and exit
  python3 -m tinygrad.llm.trace -t 15               # capture live events for 15s (LLM-friendly bounded run)
  python3 -m tinygrad.llm.trace -r 3 --no-progress  # capture until 3 requests finish, hiding 1 Hz progress ticks
  python3 -m tinygrad.llm.trace --cache-miss-only   # highlight cache misses / prefix_diff divergences
  python3 -m tinygrad.llm.trace --json -t 10        # raw NDJSON output for scripting / jq
"""
from __future__ import annotations
import argparse, collections, glob, json, os, re, select, socket, sys, time, typing

def _discover_sock(sock:str|None, port:int|None) -> str:
  if sock: return os.path.expanduser(sock)
  if port is not None: return f"/tmp/tinygrad-llm-{port}.sock"
  cands = sorted(glob.glob("/tmp/tinygrad-llm-*.sock"), key=lambda p: os.path.getmtime(p) if os.path.exists(p) else 0.0, reverse=True)
  return cands[0] if cands else "/tmp/tinygrad-llm-8080.sock"

def _session_id(ev:dict[str, typing.Any]) -> str|None:
  hdrs = ev.get("headers")
  if not isinstance(hdrs, dict): return None
  for k, v in hdrs.items():
    if k.lower() in ("x-opencode-session", "x-opencode-session-id", "x-session-id", "x-session-affinity") and v:
      return str(v)
  return None

def format_event(ev:dict[str, typing.Any], req_sessions:dict[str, str]) -> str:
  ts = time.strftime("%H:%M:%S", time.localtime(ev.get("ts", time.time())))
  name = str(ev.get("event", "unknown"))
  rid = ev.get("req_id")
  if isinstance(rid, str) and (sid := _session_id(ev)): req_sessions[rid] = sid
  sid = req_sessions.get(rid, "") if isinstance(rid, str) else ""
  sid_tag = f" ses={sid[:14]}" if sid else ""
  rid_tag = f" [{rid}]" if rid else ""
  if "trace_error" in ev:
    return f"{ts} {name:14s}{rid_tag} trace_error={ev['trace_error']}"

  if name == "hello":
    kv = f"{ev['kv_used_toks']/1e3:.1f}K/{ev['kv_total_toks']/1e3:.1f}K" if ev.get("kv_used_toks") is not None and ev.get("kv_total_toks") else "n/a"
    ram = f"{ev['ram_used_mb']:.0f}/{ev['ram_max_mb']:.0f}MB ({ev.get('ram_entries')})" if ev.get("ram_used_mb") is not None and ev.get("ram_max_mb") is not None else "off"
    act = ev.get("active_requests") or []
    lines = [f"{ts} {'hello':14s} model={ev.get('model')} slots={len(act)}/{ev.get('n_slots')} ctx={ev.get('max_context')} kv={kv} ram={ram} media_q={ev.get('media_queued', 0)}"]
    for a in act:
      if isinstance(arid := a.get("req_id"), str) and isinstance(asid := a.get("session_id"), str) and asid:
        req_sessions[arid] = asid
      asid_tag = f" ses={str(a['session_id'])[:14]}" if a.get("session_id") else ""
      cs = f" ({a['cache_source']})" if a.get("cache_source") else ""
      meta = [f"sys={a['sys_prefix_len']}" for _ in (1,) if a.get("sys_prefix_len")]
      if a.get("n_messages"): meta.append(f"msgs={a['n_messages']}")
      if a.get("tools_count"): meta.append(f"tools={a['tools_count']}")
      meta_tag = (" " + " ".join(meta)) if meta else ""
      lines.append(f"  active [slot {a.get('slot')}] [{a.get('req_id')}]{asid_tag} eff={a.get('eff')} in={a.get('cached',0)}+{int(a.get('in',0))-int(a.get('cached',0))}{cs} n={a.get('n')} out={a.get('out')} t={a.get('elapsed_s')}s{meta_tag}{' (media)' if a.get('media') else ''}")
      if a.get("last_msg"): lines.append(f"    last_msg={a['last_msg']!r}")
    return "\n".join(lines)

  if name == "req_received":
    hdrs = ev.get("headers") or {}
    ua = next((v for k, v in hdrs.items() if k.lower() == "user-agent"), "")
    roles = ",".join(str(r) for r in (ev.get("roles") or [])[-8:])
    lines = [f"{ts} {'req_received':14s}{rid_tag}{sid_tag} {ev.get('path')} eff={ev.get('eff')} in={ev.get('in_tokens')} sys={ev.get('sys_prefix_len')} prep={ev.get('prep_ms')}ms msgs={ev.get('n_messages')} tools={ev.get('tools_count', 0)} imgs={ev.get('n_images', 0)} ua={ua!r}"]
    if roles: lines.append(f"  roles=[{roles}] sys_sha={ev.get('sys_sha')} prompt_sha={ev.get('prompt_sha')} think_hist={ev.get('has_reasoning_history')}")
    if ev.get("last_msg"): lines.append(f"  last_msg={ev['last_msg']!r}")
    return "\n".join(lines)

  if name == "req_attached":
    lines = [f"{ts} {'req_attached':14s}{rid_tag}{sid_tag} [slot {ev.get('slot')}] in={ev.get('cached_tokens')}+{ev.get('new_in')} cache={ev.get('cache_pct')}% ({ev.get('cache_source')}) restore={ev.get('restore_ms')}ms mtp={ev.get('mtp_ready')} active={ev.get('active_slots')} kv={ev.get('kv_used_pages')}/{ev.get('kv_total_pages')}p"]
    if isinstance(pd := ev.get("prefix_diff"), dict):
      extra = ""
      if pd.get("peer_n") is not None: extra += f" peer_n={pd['peer_n']}"
      if isinstance(pd.get("peer_checkpoints"), list): extra += f" peer_cps={pd['peer_checkpoints']}"
      lines.append(f"  prefix_diff vs slot {pd.get('peer_slot')}: lcp={pd.get('common_prefix')}/{pd.get('peer_len')}{extra}")
      lines.append(f"    req : {pd.get('req_at_div')!r}")
      lines.append(f"    peer: {pd.get('peer_at_div')!r}")
    return "\n".join(lines)

  if name == "req_progress":
    phase = ev.get("phase")
    kv = f" kv={ev['kv_used_toks']/1e3:.1f}K/{ev['kv_total_toks']/1e3:.1f}K" if ev.get("kv_used_toks") is not None and ev.get("kv_total_toks") else ""
    ram = f" ram={ev['ram_used_mb']:.0f}/{ev['ram_max_mb']:.0f}MB" if ev.get("ram_used_mb") is not None and ev.get("ram_max_mb") is not None else ""
    if phase == "decoding":
      d_tag = f"(d{ev['mtp_depth']})" if ev.get("mtp_depth") else ""
      mtp = f" mtp={ev['mtp_pct']}%{d_tag}" if ev.get("mtp_pct") is not None else ""
      return f"{ts} {'req_progress':14s}{rid_tag}{sid_tag} [slot {ev.get('slot')}] decode out={ev.get('out_tokens')} tg={ev.get('tg_tok_s')}t/s{mtp} t={ev.get('elapsed_s')}s{kv}{ram}"
    return f"{ts} {'req_progress':14s}{rid_tag}{sid_tag} [slot {ev.get('slot')}] {phase} {ev.get('pf_done', 0)}/{ev.get('new_in', 0)} pp={ev.get('pp_tok_s')}t/s t={ev.get('elapsed_s')}s{kv}{ram}"

  if name == "prefill_done":
    return f"{ts} {'prefill_done':14s}{rid_tag}{sid_tag} [slot {ev.get('slot')}] cached={ev.get('cached_tokens')} new={ev.get('new_in')} prompt={ev.get('prompt_ms')}ms pp={ev.get('pp_tok_s')}t/s{' (media)' if ev.get('media') else ''}"

  if name == "loop_guard":
    pv = f" P={ev['pressure']} vel={ev['vel_128']}%" if ev.get("pressure") is not None else ""
    snip = f" snippet={ev['snippet']!r}" if ev.get("snippet") else ""
    return f"{ts} {'loop_guard':14s}{rid_tag}{sid_tag} [slot {ev.get('slot')}] level={ev.get('level')} pp={ev.get('pp')} rp={ev.get('rp')}{pv} reason={ev.get('reason')} out={ev.get('out_tokens')} triggers={ev.get('triggers')}{snip}"

  if name == "loop_shadow":
    snip = f" snippet={ev['snippet']!r}" if ev.get("snippet") else ""
    return f"{ts} {'loop_shadow':14s}{rid_tag}{sid_tag} [slot {ev.get('slot')}] z={ev.get('zone')} P={ev.get('pressure')} nov={ev.get('nov4_128')}%/{ev.get('nov4_384')}% vel={ev.get('vel_128')}% zlib={ev.get('zlib_256')}% would=({ev.get('would_pp')},{ev.get('would_rp')}) think={ev.get('think_toks')}t{snip}"

  if name == "req_done":
    d_tag = f"(d{float(ev['mtp_avg_depth']):.1f})" if ev.get("mtp_avg_depth") else ""
    mtp = f" mtp={ev['mtp_pct']}%{d_tag}" if ev.get("mtp_pct") is not None else ""
    lg = f" loop=L{ev.get('loop_max_level')}({ev.get('loop_triggers')}x)" if ev.get("loop_triggers") else ""
    tc_str = ""
    if isinstance(tc := ev.get("think_cal"), dict):
      tc_str = f" think={tc.get('think_toks')}t(nov={tc.get('min_nov4_128')}/{tc.get('min_nov4_384')}% vel={tc.get('min_vel_128')}% z={tc.get('min_zlib_256')}% P={tc.get('peak_pressure')})"
    err = f" ERROR={ev['error']}" if ev.get("error") else ""
    disc = " DISCONNECTED" if ev.get("disconnected") else ""
    line = f"{ts} {'req_done':14s}{rid_tag}{sid_tag} [slot {ev.get('slot')}] eff={ev.get('eff')} in={ev.get('cached_tokens')}+{ev.get('new_in')} ({ev.get('cache_pct')}% {ev.get('cache_source')}) pp={ev.get('pp_tok_s')} tg={ev.get('tg_tok_s')}{mtp}{lg}{tc_str} out={ev.get('out_tokens')} tot={float(ev.get('total_ms',0))/1e3:.2f}s reason={ev.get('finish_reason')}{disc}{err}"
    if isinstance(tc := ev.get("think_cal"), dict) and tc.get("peak_snippet"):
      line += f"\n  think_peak_snippet={tc['peak_snippet']!r}"
    return line

  return f"{ts} {name:14s}{rid_tag}{sid_tag} {json.dumps({k: v for k, v in ev.items() if k not in ('ts', 'event', 'req_id')}, ensure_ascii=False)}"

def build_arg_parser() -> argparse.ArgumentParser:
  p = argparse.ArgumentParser(
    prog="python3 -m tinygrad.llm.trace",
    description="Subscribe to tinygrad.llm's Unix domain trace socket (zero overhead when idle).",
    epilog="examples:\n"
           "  python3 -m tinygrad.llm.trace --snapshot\n"
           "  python3 -m tinygrad.llm.trace -t 15 --summary\n"
           "  python3 -m tinygrad.llm.trace -r 3 --no-progress\n"
           "  python3 -m tinygrad.llm.trace --cache-miss-only\n"
           "  python3 -m tinygrad.llm.trace -m COW --no-progress --until-done\n"
           "  python3 -m tinygrad.llm.trace --json -t 10",
    formatter_class=argparse.RawDescriptionHelpFormatter,
  )
  p.add_argument("--sock", "-s", default=None, help="Unix socket path (auto-discovers /tmp/tinygrad-llm-*.sock if omitted)")
  p.add_argument("--port", "-p", type=int, default=None, help="Server HTTP port (connects to /tmp/tinygrad-llm-<port>.sock)")
  p.add_argument("--snapshot", action="store_true", help="Print the immediate live 'hello' snapshot and exit")
  p.add_argument("--seconds", "-t", type=float, default=None, help="Stop after N seconds")
  p.add_argument("--count", "-n", type=int, default=None, help="Stop after N matching events (excluding hello)")
  p.add_argument("--requests", "-r", type=int, default=None, help="Stop after N req_done events")
  p.add_argument("--events", "-e", default=None, help="Comma-separated event types to include (e.g. req_received,req_attached,req_done)")
  p.add_argument("--no-progress", "-q", action="store_true", help="Hide 1 Hz req_progress ticks")
  p.add_argument("--slot", type=int, default=None, help="Filter to a single slot index")
  p.add_argument("--session", default=None, help="Filter to requests whose session header contains this substring")
  p.add_argument("--cache-miss-only", action="store_true", help="Only print req_attached/req_done events with cache_pct < 80 or prefix_diff")
  p.add_argument("--match", "-m", default=None, metavar="REGEX", help="Wait for / only print events matching REGEX (case-insensitive against JSON or text)")
  p.add_argument("--until-done", action="store_true", help="After a request matches (--match or --cache-miss-only), follow its req_id until req_done and exit")
  p.add_argument("--json", dest="as_json", action="store_true", help="Emit raw NDJSON lines instead of compact text")
  p.add_argument("--summary", action="store_true", help="Print a brief summary on exit")
  return p

def main(argv:list[str]|None=None) -> int:
  args = build_arg_parser().parse_args(argv)
  sock_path = _discover_sock(args.sock, args.port)
  if not os.path.exists(sock_path):
    print(f"error: trace socket not found: {sock_path}", file=sys.stderr)
    return 1
  ev_filter = {x.strip() for x in args.events.split(",") if x.strip()} if args.events else None
  match_re = re.compile(args.match, re.IGNORECASE) if args.match else None
  s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
  s.settimeout(2.0)
  try:
    s.connect(sock_path)
  except OSError as e:
    print(f"error: failed to connect to {sock_path}: {e}", file=sys.stderr)
    return 1
  s.setblocking(False)
  t0 = time.monotonic()
  req_sessions: dict[str, str] = {}
  recent_recv: collections.OrderedDict[str, dict[str, typing.Any]] = collections.OrderedDict()
  followed_rid: str|None = None
  emitted = 0
  done_count = 0
  seen_reqs: set[str] = set()
  cache_misses = 0
  errors = 0
  buf = b""
  stop = False
  def _lines():
    nonlocal buf
    while not stop:
      if b"\n" in buf:
        raw, buf = buf.split(b"\n", 1)
        yield raw.decode("utf-8", errors="replace")
        continue
      if args.seconds is not None:
        rem = args.seconds - (time.monotonic() - t0)
        if rem <= 0: return
        wait = min(0.25, rem)
      else:
        wait = 2.0 if args.snapshot else 0.25
      r, _, _ = select.select([s], [], [], wait)
      if not r:
        if args.snapshot: return
        continue
      try: chunk = s.recv(65536)
      except BlockingIOError: continue
      if not chunk: return
      buf += chunk
  try:
    for line in _lines():
      try: ev = json.loads(line)
      except json.JSONDecodeError: continue
      name = str(ev.get("event", ""))
      rid = ev.get("req_id")
      if isinstance(rid, str):
        if (sid := _session_id(ev)): req_sessions[rid] = sid
        seen_reqs.add(rid)
        if name == "req_received":
          recent_recv[rid] = ev
          while len(recent_recv) > 32: recent_recv.popitem(last=False)
      if name == "hello":
        for a in (ev.get("active_requests") or []):
          if isinstance(arid := a.get("req_id"), str) and isinstance(asid := a.get("session_id"), str) and asid:
            req_sessions[arid] = asid
        quiet_hello = (match_re is not None or args.cache_miss_only) and not args.snapshot and (ev_filter is None or "hello" not in ev_filter)
        if not quiet_hello and (ev_filter is None or "hello" in ev_filter):
          print(json.dumps(ev, ensure_ascii=False) if args.as_json else format_event(ev, req_sessions), flush=True)
        if args.snapshot: break
        continue
      if args.no_progress and name == "req_progress": continue
      following = (followed_rid is not None and rid == followed_rid)
      if not following:
        if followed_rid is not None: continue
        if ev_filter is not None and name not in ev_filter: continue
        if args.slot is not None and ev.get("slot") is not None and ev.get("slot") != args.slot: continue
        if args.session is not None:
          sid = req_sessions.get(rid, "") if isinstance(rid, str) else ""
          if args.session not in sid: continue
        if args.cache_miss_only:
          if name not in ("req_attached", "req_done"): continue
          if float(ev.get("cache_pct", 100.0)) >= 80.0 and not ev.get("prefix_diff"): continue
        if match_re is not None:
          fmt_preview = format_event(ev, req_sessions)
          if not (match_re.search(line) or match_re.search(fmt_preview)): continue
        if (match_re is not None or args.cache_miss_only) and isinstance(rid, str) and name != "req_received":
          if (prev := recent_recv.pop(rid, None)) is not None:
            print(json.dumps(prev, ensure_ascii=False) if args.as_json else format_event(prev, req_sessions), flush=True)
        if args.until_done and isinstance(rid, str) and name not in ("req_done", "req_cancelled", "req_error"):
          followed_rid = rid
      if name in ("req_attached", "req_done") and (float(ev.get("cache_pct", 100.0)) < 80.0 or ev.get("prefix_diff")):
        cache_misses += 1
      if name in ("req_error", "tool_parse_failed") or ev.get("error"): errors += 1
      print(json.dumps(ev, ensure_ascii=False) if args.as_json else format_event(ev, req_sessions), flush=True)
      emitted += 1
      if name == "req_done": done_count += 1
      if args.until_done and name in ("req_done", "req_cancelled", "req_error") and (followed_rid is None or rid == followed_rid):
        break
      if args.count is not None and emitted >= args.count: break
      if args.requests is not None and done_count >= args.requests: break
  except KeyboardInterrupt:
    pass
  finally:
    s.close()
  if args.summary:
    dt = time.monotonic() - t0
    sessions = sorted(set(req_sessions.values()))
    print(f"--- trace summary ({dt:.1f}s): events={emitted} reqs={len(seen_reqs)} done={done_count} sessions={len(sessions)} cache_misses={cache_misses} errors={errors} ---", flush=True)
  return 0

if __name__ == "__main__":
  raise SystemExit(main())
