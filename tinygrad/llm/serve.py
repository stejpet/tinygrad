from __future__ import annotations
import collections, functools, hashlib, hmac, html, inspect, json, os, pathlib, queue, re, select, shutil, socket, socketserver, sys, threading, time, traceback, typing, urllib.parse, uuid
from tinygrad.helpers import DEBUG, colored, getenv, stderr_log
from tinygrad.viz.serve import TCPServerWithReuse, Handler as VizHandler
from tinygrad.llm.tokenizer import SimpleTokenizer
from dataclasses import dataclass, field
from tinygrad.llm.mmproj import Qwen3VLVisionEncoder, decode_image_with_hash, preprocess_image
from tinygrad.llm.model import Transformer
from tinygrad.llm.runner import LLMRunner, RunnerAdapter, _LoopGuard
from tinygrad.llm.scheduler import Request as SchedulerRequest, Scheduler

DSML = "\uff5cDSML\uff5c"  # the DeepSeek tool call tags, between fullwidth bars

def _parse_arg(value:str, prop:dict|None=None) -> typing.Any:
  t = prop.get("type") if isinstance(prop, dict) else None
  is_str = t == "string" or (isinstance(t, list) and "string" in t and set(t) <= {"string", "null"})
  if is_str and not (isinstance(t, list) and "null" in t and value == "null"):
    try: parsed = json.loads(value)
    except json.JSONDecodeError: return value
    return parsed if isinstance(parsed, str) else value
  try: return json.loads(value)
  except json.JSONDecodeError: return value

def _tool_schemas(tools:list[dict]|None) -> dict[str, dict]|None:
  if not tools: return None
  schemas: dict[str, dict] = {}
  for t in tools:
    fn = t.get("function") if isinstance(t, dict) else None
    if isinstance(fn, dict) and isinstance(fn.get("name"), str):
      props = (fn.get("parameters") or {}).get("properties")
      if isinstance(props, dict): schemas[fn["name"]] = props
  return schemas or None

def _accepts_kwarg(fn, name:str) -> bool:
  try: sig = inspect.signature(fn)
  except (TypeError, ValueError): return False
  return name in sig.parameters or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

_REASONING_EFFORT_CANDIDATES = ("off", "none", "minimal", "low", "medium", "high", "xhigh", "max")

def probe_chat_template_caps(template:typing.Any) -> dict[str, typing.Any]:
  """Probes a Jinja chat template to discover supported & rejected reasoning_effort levels (llama.cpp /props parity)."""
  caps: dict[str, typing.Any] = {"reasoning_effort_levels": [], "reasoning_effort_rejected": [], "default_reasoning_effort": None}
  if template is None or not hasattr(template, "render"): return caps
  probe_msgs = [{"role": "user", "content": "hi"}]
  try:
    base_out = template.render(messages=probe_msgs, add_generation_prompt=True)
  except Exception:
    return caps
  seen: dict[str, str] = {}
  levels: list[str] = []
  rejected: list[str] = []
  default_lvl: str|None = None
  for lvl in _REASONING_EFFORT_CANDIDATES:
    try:
      out = template.render(messages=probe_msgs, add_generation_prompt=True, reasoning_effort=lvl)
    except Exception:
      rejected.append(lvl)
      continue
    if out not in seen.values():
      seen[lvl] = out
      levels.append(lvl)
      if out == base_out and default_lvl is None:
        default_lvl = lvl
  if len(levels) >= 2:
    caps["reasoning_effort_levels"] = levels
    caps["reasoning_effort_rejected"] = rejected
    caps["default_reasoning_effort"] = default_lvl
  return caps


def parse_tool_call(s:str, tool_schemas:dict[str, dict]|None=None) -> tuple[str, typing.Any]|None:
  s = s.strip()
  # Kimi-K3 format: tool="name" index="1"<|sep|><|open|>argument key="key" type="string"<|sep|>value<|close|>argument<|sep|>...
  if (m := re.fullmatch(r'tool="([^"]+)"(?: index="\d+")?<\|sep\|>(.*)', s, re.DOTALL)):
    pattern = r'<\|open\|>argument key="([^"]+)" type="([^"]+)"<\|sep\|>(.*?)<\|close\|>argument<\|sep\|>'
    if re.sub(pattern, '', m[2], flags=re.DOTALL).strip(): return None
    def unescape(v:str) -> str: return v.replace('&quot;', '"').replace('&amp;', '&')
    try: return unescape(m[1]), {unescape(a[1]): a[3] if a[2] == "string" else json.loads(a[3]) for a in re.finditer(pattern, m[2], re.DOTALL)}
    except json.JSONDecodeError: return None
  # DeepSeek DSML format: name="name">\n<{DSML}parameter name="key" string="true|false">value</{DSML}parameter>..., V4.1 puts a space after DSML
  if (m := re.fullmatch(r'name="([^"]+)">(.*)', s, re.DOTALL)):
    pattern = rf'<{DSML} ?parameter name="([^"]+)" string="(true|false)">(.*?)</{DSML} ?parameter>'
    if re.sub(pattern, '', m[2], flags=re.DOTALL).strip(): return None
    try: return m[1], {a[1]: a[3] if a[2] == "true" else json.loads(a[3]) for a in re.finditer(pattern, m[2], re.DOTALL)}
    except json.JSONDecodeError: return None
  # Muse-Glimmer ATEM: <atem:function_calls><atem:invoke name="n"><atem:parameter name="k">v</atem:parameter></atem:invoke></atem:function_calls>
  if (m := re.fullmatch(r'<atem:function_calls>\s*<atem:invoke name="([^"]+)">\s*(.*?)\s*</atem:invoke>\s*</atem:function_calls>', s, re.DOTALL)):
    pattern = r'<atem:parameter name="([^"]+)">(.*?)</atem:parameter>'
    if re.sub(pattern, '', m[2], flags=re.DOTALL).strip(): return None
    fn_name = html.unescape(m[1])
    props = (tool_schemas or {}).get(fn_name) or {}
    args: dict[str, typing.Any] = {}
    for a in re.finditer(pattern, m[2], re.DOTALL):
      k = html.unescape(a[1])
      args[k] = _parse_arg(a[2], props.get(k))
    return fn_name, args
  if s.startswith("{"):  # hermes JSON format: {"name": ..., "arguments"|"parameters"|"args": {...}}
    try:
      call = json.loads(s)
      return call["name"], call.get("arguments", call.get("parameters", call.get("args", {})))
    except (json.JSONDecodeError, KeyError): return None
  # XML format: <function=name>\n<parameter=key>\nvalue\n</parameter>...</function>
  # GLM format: name<arg_key>key</arg_key><arg_value>value</arg_value>...
  patterns = (
    (r"<function=([^>]+)>\s*(.*?)\s*(?:</function>)?$", r"<parameter=([^>]+)>(.*?)</parameter>"),
    (r"([\w.-]+)\s*((?:<arg_key>[^<]+</arg_key>\s*<arg_value>.*?</arg_value>\s*)*)$", r"<arg_key>([^<]+)</arg_key>\s*<arg_value>(.*?)</arg_value>"))
  for call_pattern, arg_pattern in patterns:
    if (fm := re.match(call_pattern, s, re.DOTALL)):
      fn_name = fm.group(1)
      props = (tool_schemas or {}).get(fn_name) or {}
      args = {}
      for pm in re.finditer(arg_pattern, fm.group(2), re.DOTALL):
        value = re.sub(r"^\r?\n|\r?\n\Z", "", pm.group(2))
        args[pm.group(1)] = _parse_arg(value, props.get(pm.group(1)))
      return fn_name, args
  return None

def normalize_messages(messages:list[dict], *, allow_media:bool=False, map_developer:bool=False) -> list[str]:
  # chat templates expect tool_call arguments as dicts (OpenAI clients send JSON strings)
  image_urls: list[str] = []
  for m in messages:
    if map_developer and m.get("role") == "developer": m["role"] = "system"
    for tc in m.get("tool_calls") or []:
      if "function" in tc and isinstance(args := tc["function"].get("arguments"), str):
        if not args.strip(): tc["function"]["arguments"] = {}
        else:
          try: tc["function"]["arguments"] = json.loads(args)
          except json.JSONDecodeError: pass
    # string-only templates need text parts joined and explicit null content emptied
    if m.get("content", "") is None: m["content"] = ""
    elif isinstance(c := m.get("content"), list):
      if all(isinstance(p, dict) and p.get("type") == "text" for p in c):
        m["content"] = "".join(p.get("text") or "" for p in c)
      else:
        for p in c:
          if isinstance(p, dict) and p.get("type") == "text" and p.get("text") is None: p["text"] = ""
          if isinstance(p, dict) and p.get("type") in ("image_url", "image"):
            if not allow_media:
              raise ValueError("image inputs are not enabled; start the server with --mmproj")
            img_ref = p.get("image_url") if p.get("type") == "image_url" else (p.get("url") or p.get("image") or p.get("image_url"))
            url = img_ref.get("url") if isinstance(img_ref, dict) else img_ref
            if not isinstance(url, str) or not url.strip():
              raise ValueError("image content item missing 'url'")
            image_urls.append(url)
  return image_urls

def disconnected(conn:socket.socket) -> bool:
  # non-blocking peek, b'' means the client closed (or half-closed). assumes no socket timeout is set.
  try: return conn.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b''
  except BlockingIOError: return False
  except OSError: return True

class StreamRouter:
  # routes streamed output text to (field, text) deltas, keeping tool_call regions in .buf for the final parse
  # (start think, end think, start content, end content, tool call, special token that selects the format)
  # with a start content tag, think and content blocks repeat in any order until the tool calls
  FORMATS = (("<think>", "</think>", "", "<tool_call>", r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", "<tool_call>"),
             ("<|open|>think<|sep|>", "<|close|>think<|sep|><|open|>response<|sep|>", "", "<|close|>response<|sep|>",
              r"<\|open\|>call \s*(.*?)\s*(?:<\|close\|>call<\|sep\|>|$)", "<|close|>"),
             # the calls block is function_calls (V3.2), tool_calls (V4) or " calls" (V4.1)
             ("<think>", "</think>", "", f"\n\n<{DSML}", rf"<{DSML} ?invoke (.*?)\s*(?:</{DSML} ?invoke>|$)", DSML),
             # Inkling: thinking and text blocks have no name after <|message_model|>, only tool call blocks do
             ("<|message_model|><|content_thinking|>", "<|end_message|>", "<|message_model|><|content_text|>", "<|end_message|>",
              r"<\|content_invoke_tool_json\|>(.*?)(?:<\|end_message\|>|$)", "<|content_invoke_tool_json|>"),
             # Muse-Glimmer: recipient header selects self (reasoning), commentary/user (content), or tool name (ATEM call)
             ("<|start|>assistant to=self<|message|>", "<|eom|>", "<|start|>assistant", "<|eom|>",
              r"(<atem:function_calls>.*?(?:</atem:function_calls>|$))", "<|eom|>"))
  def __init__(self, special_tokens:dict[str, int], reasoning:bool=False, enable_tools:bool=True, parse_reasoning:bool=True):
    self.think, self.end_think, self.start_content, self.end_content, self.call = next((f for f in self.FORMATS if f[-1] in special_tokens),
                                                                                       self.FORMATS[0])[:-1]
    self.call_closed = self.call.replace("|$)", ")")
    self.enable_tools, self.parse_reasoning = enable_tools, parse_reasoning
    self.buf = ""
    self.mode = "content" if not parse_reasoning else ("reasoning" if reasoning else "undecided")
  def split(self, tag:str, final:bool) -> tuple[str, bool]:
    # split buf on the first full tag, holding back a partial tag at the end unless final
    if tag in self.buf:
      before, self.buf = self.buf.split(tag, 1)
      return before, True
    hold = max((i for i in range(1, min(len(self.buf), len(tag))+1) if tag.startswith(self.buf[-i:])), default=0) if not final else 0
    emit, self.buf = self.buf[:len(self.buf)-hold], self.buf[len(self.buf)-hold:]
    return emit, False
  def route(self, piece:str, final:bool=False) -> typing.Iterator[tuple[str, str]]:
    self.buf += piece
    if self.mode == "undecided" and self.end_think == "<|eom|>":
      if "<|message|>" not in self.buf:
        if not final: return
        self.mode = "tool" if self.enable_tools and self.buf.lstrip().startswith("<atem:function_calls>") else "content"
      else:
        header, rest = self.buf.split("<|message|>", 1)
        if (h := header.strip().removeprefix(self.start_content).strip()).startswith("to="):
          recipient, self.buf = h[3:], rest
          self.mode = "reasoning" if recipient == "self" else "content" if (recipient in ("user", "commentary") or not self.enable_tools) else "tool"
        else: self.mode = "content"
    elif self.mode == "undecided":  # decide whether the next block is a think block, the content or tool calls
      if not self.start_content:
        stripped = self.buf.lstrip()
        if not final and ((not stripped and len(self.buf) <= len(self.think)) or
                          (stripped and len(stripped) < len(self.think) and self.think.startswith(stripped))): return
        if stripped.startswith(self.think): self.mode, self.buf = "reasoning", stripped[len(self.think):]
        else: self.mode = "content"
      else:
        if not final and any(len(self.buf) < len(t) and t.startswith(self.buf) for t in (self.think, self.start_content)): return
        if self.buf.startswith(self.think): self.mode, self.buf = "reasoning", self.buf[len(self.think):]
        elif self.buf.startswith(self.start_content): self.mode, self.buf = "content", self.buf[len(self.start_content):]
        else: self.mode = "tool" if self.enable_tools else "content"
    if self.mode == "reasoning":
      emit, done = self.split(self.end_think, final)
      if emit: yield "reasoning_content", emit
      if not done: return
      self.mode = "undecided" if self.start_content else "content"
    if self.mode == "content":
      if not self.enable_tools and not self.start_content:
        if self.buf:
          emit, self.buf = self.buf, ""
          yield "content", emit
      else:
        emit, found = self.split(self.end_content, final)
        if emit: yield "content", emit
        if found: self.mode, self.buf = ("undecided", self.buf) if self.start_content else ("tool", self.end_content + self.buf)
    if self.mode == "undecided": yield from self.route("", final)
  def pop_tool_calls(self, final:bool=False) -> list[tuple[str, str]]:
    if not self.enable_tools or self.mode != "tool": return []
    if final:
      calls = [(m.group(0), m.group(1)) for m in re.finditer(self.call, self.buf, re.DOTALL)]
      self.buf = ""
      return calls
    calls: list[tuple[str, str]] = []
    while (m := re.search(self.call_closed, self.buf, re.DOTALL)):
      calls.append((m.group(0), m.group(1)))
      self.buf = self.buf[m.end():]
    return calls

def _make_stop_filter(stops:list[str]):
  stop_buf, stopped = "", False
  def filter_stop(piece:str, final:bool=False) -> tuple[str, bool]:
    nonlocal stop_buf, stopped
    if not stops: return piece, False
    if stopped: return "", True
    stop_buf += piece
    hit_pos = min((pos for s in stops if (pos := stop_buf.find(s)) != -1), default=-1)
    if hit_pos != -1:
      emit, stop_buf, stopped = stop_buf[:hit_pos], "", True
      return emit, True
    if final:
      emit, stop_buf = stop_buf, ""
      return emit, False
    hold = max((i for s in stops for i in range(1, min(len(stop_buf), len(s) - 1) + 1) if s.startswith(stop_buf[-i:])), default=0)
    emit, stop_buf = stop_buf[:len(stop_buf)-hold], stop_buf[len(stop_buf)-hold:]
    return emit, False
  return filter_stop

def _detect_system_prefix_len(rendered:str, ids:list[int], messages:list[dict], tools:list[dict]|None,
                              template:typing.Any, tok:SimpleTokenizer, tmpl_kwargs:dict[str, typing.Any],
                              min_tokens:int=256) -> int:
  """Detects the exact token boundary of a leading system/developer/tools prefix for cross-slot RAM caching."""
  n_lead_sys = 0
  while n_lead_sys < len(messages) and isinstance(messages[n_lead_sys], dict) and messages[n_lead_sys].get("role") in ("system", "developer"):
    n_lead_sys += 1
  if n_lead_sys == 0 and not tools: return 0
  if len(ids) <= min_tokens: return 0
  # 1. Exact template render of leading system/developer message(s) (with tools if present).
  if 0 < n_lead_sys < len(messages):
    try:
      sys_only = template.render(messages=messages[:n_lead_sys], tools=tools, add_generation_prompt=False, **tmpl_kwargs)
      if isinstance(sys_only, str) and sys_only and rendered.startswith(sys_only):
        sys_ids = tok.encode(sys_only)
        if min_tokens <= len(sys_ids) < len(ids) and ids[:len(sys_ids)] == sys_ids:
          return len(sys_ids)
    except Exception: pass
  # 2. ChatML (<|im_start|>system ... <|im_end|>\n) or Llama (<|start_header_id|>system ... <|eot_id|>) delimiter fallback.
  for start_tag, end_tag, eat_nl in (("<|im_start|>system", "<|im_end|>", True),
                                     ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>", "<|eot_id|>", False),
                                     ("<|start_header_id|>system<|end_header_id|>", "<|eot_id|>", False)):
    if rendered.startswith(start_tag) and (end_pos := rendered.find(end_tag, len(start_tag))) >= 0:
      cut = end_pos + len(end_tag)
      if eat_nl and cut < len(rendered) and rendered[cut] == "\n": cut += 1
      sys_ids = tok.encode(rendered[:cut])
      if min_tokens <= len(sys_ids) < len(ids) and ids[:len(sys_ids)] == sys_ids:
        return len(sys_ids)
  return 0

def _format_cache_hit(cached:int, total_in:int, source:str="miss") -> str:
  src = source if cached > 0 and source in ("RAM", "VRAM", "COW") else ("VRAM" if cached > 0 else "miss")
  pct = min(100.0, max(0.0, 100.0 * cached / total_in)) if total_in > 0 else 0.0
  tag = f"{pct:3.0f}% {f'({src})':6s}"
  color = "BLACK" if cached <= 0 else ("green" if pct >= 80.0 else ("yellow" if pct >= 50.0 else "red"))
  return f"cache:{colored(tag, color)}"

def _log_sep() -> str: return f" {colored('|', 'BLACK')} "

_TG_WINDOW_S = 3.0

def _window_rate(hist:collections.deque[tuple[float, int]], now:float, count:int, window_s:float=_TG_WINDOW_S, min_count:int=1) -> float:
  while len(hist) > 1 and now - hist[1][0] >= window_s: hist.popleft()
  if not hist or count < min_count: return 0.0
  t0, n0 = hist[0]
  dt = now - t0
  return (count - n0) / dt if dt > 1e-9 and count > n0 else 0.0

def _window_tg(hist:collections.deque[tuple[float, int]], now:float, n:int, window_s:float=_TG_WINDOW_S) -> float:
  return _window_rate(hist, now, n, window_s=window_s, min_count=2)

def _format_mtp_acc(draft_n:int, draft_n_accepted:int, depth:int|float|None=None) -> str:
  if draft_n <= 0: return ""
  pct = min(100.0, max(0.0, 100.0 * draft_n_accepted / draft_n))
  color = "green" if pct >= 70.0 else ("yellow" if pct >= 45.0 else "red")
  d_tag = (f"(d{depth})" if isinstance(depth, int) else f"(d{depth:.1f})") if depth else ""
  return f"mtp:{colored(f'{pct:3.0f}%', color)}{d_tag}{_log_sep()}"

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

def _ansi_trunc(s:str, max_w:int) -> str:
  if max_w <= 1: return ""
  vis, out, pos = 0, [], 0
  for m in _ANSI_RE.finditer(s):
    seg = s[pos:m.start()]
    if vis + len(seg) >= max_w:
      out.append(seg[:max_w - 1 - vis] + "…\x1b[0m")
      return "".join(out)
    out.append(seg); vis += len(seg)
    out.append(m.group(0))
    pos = m.end()
  tail = s[pos:]
  if vis + len(tail) > max_w:
    out.append(tail[:max_w - 1 - vis] + "…\x1b[0m")
    return "".join(out)
  out.append(tail)
  return "".join(out)

class _LiveLog:
  """In-place multi-line live status on TTYs (updates active requests on the same line, commits 1 complete line on finish)."""
  def __init__(self, tty:bool|None=None, footer_fn:typing.Callable[[], str]|None=None):
    self.tty = sys.stderr.isatty() if tty is None else tty
    self.footer_fn = footer_fn
    self.active: list[tuple[typing.Any, str]] = []
    self._drawn: int = 0

  def _clear(self) -> None:
    if self.tty and self._drawn > 0:
      stderr_log(f"\x1b[{self._drawn}A\r\x1b[J")
      self._drawn = 0

  def _redraw(self) -> None:
    if not self.tty or not self.active: return
    cols = max(shutil.get_terminal_size((200, 24)).columns - 1, 20)
    lines = [_ansi_trunc(line, cols) + "\n" for _, line in self.active]
    if self.footer_fn is not None and (foot := self.footer_fn()):
      lines.append(_ansi_trunc(foot, cols) + "\n")
    stderr_log("".join(lines))
    self._drawn = len(lines)

  def update(self, key:typing.Any, line:str) -> None:
    if not self.tty: return
    for i, (k, _) in enumerate(self.active):
      if k is key:
        self.active[i] = (key, line)
        break
    else:
      self.active.append((key, line))
    self._clear()
    self._redraw()

  def finish(self, key:typing.Any, line:str) -> None:
    self.active = [(k, l) for k, l in self.active if k is not key]
    self._clear()
    stderr_log(line + "\n")
    self._redraw()

  def emit(self, msg:str) -> None:
    self._clear()
    stderr_log(msg)
    self._redraw()

  def clear_all(self) -> None:
    self.active.clear()
    self._clear()

_REDACT_HEADERS = frozenset({"authorization", "x-api-key", "proxy-authorization", "cookie"})

def _redact_headers(headers:typing.Any) -> dict[str, str]:
  out: dict[str, str] = {}
  if headers is None: return out
  for k, v in headers.items():
    out[k] = "***" if k.lower() in _REDACT_HEADERS else v
  return out

_SESSION_HEADERS = frozenset({"x-opencode-session", "x-opencode-session-id", "x-session-id", "x-session-affinity"})

def _extract_session_id(headers:typing.Any) -> str|None:
  if headers is None: return None
  for k, v in headers.items():
    if k.lower() in _SESSION_HEADERS and v: return str(v)
  return None

def _msg_preview(m:dict, tail:bool=False) -> str:
  c = m.get("content")
  s = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
  return (s[-200:] if tail else s[:160]) if s else ""

def _tok_sha(ids:typing.Sequence[int]) -> str:
  h = hashlib.sha256()
  for t in ids: h.update(int(t).to_bytes(4, "little", signed=True))
  return h.hexdigest()[:12]

class _TraceBus:
  """Zero-overhead Unix domain socket NDJSON trace broadcaster (does no work when no subscriber is connected)."""
  def __init__(self, path:str|os.PathLike[str]|None=None, hello:dict[str, typing.Any]|None=None):
    self.path: str|None = os.path.expanduser(os.fspath(path)) if path else None
    self._hello: dict[str, typing.Any] = dict(hello or {})
    self.snapshot_fn: typing.Callable[[], dict[str, typing.Any]]|None = None
    self._subs: list[socket.socket] = []
    self._lock = threading.Lock()
    self._stop = threading.Event()
    self._srv: socket.socket|None = None
    self._th: threading.Thread|None = None
    if self.path and hasattr(socket, "AF_UNIX"):
      try:
        if os.path.exists(self.path): os.unlink(self.path)
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.bind(self.path)
        os.chmod(self.path, 0o600)
        s.listen(8)
        s.setblocking(False)
        self._srv = s
        self._th = threading.Thread(target=self._accept_loop, daemon=True, name="TraceSocket")
        self._th.start()
      except OSError as e:
        stderr_log(f"*** trace sock disabled ({self.path}): {e}\n")
        self.path = None
        if self._srv is not None:
          try: self._srv.close()
          except OSError: pass
          self._srv = None

  @property
  def has_subscribers(self) -> bool: return bool(self._subs)

  def _accept_loop(self) -> None:
    srv = self._srv
    while srv is not None and not self._stop.is_set():
      try:
        r, _, _ = select.select([srv], [], [], 0.25)
        if not r: continue
        conn, _ = srv.accept()
        conn.setblocking(False)
        if self._hello or self.snapshot_fn is not None:
          payload = dict(self._hello)
          if self.snapshot_fn is not None:
            try: payload.update(self.snapshot_fn())
            except Exception: pass
          msg = (json.dumps({"ts": round(time.time(), 3), "event": "hello", **payload}, default=str) + "\n").encode("utf-8")
          try: conn.sendall(msg)
          except OSError:
            try: conn.close()
            except OSError: pass
            continue
        with self._lock: self._subs.append(conn)
      except OSError:
        if self._stop.is_set(): break

  def emit(self, event:str, **data:typing.Any) -> None:
    if not self._subs: return
    line = (json.dumps({"ts": round(time.time(), 3), "event": event, **data}, default=str) + "\n").encode("utf-8")
    dead: list[socket.socket] = []
    with self._lock:
      for c in self._subs:
        try: c.sendall(line)
        except BlockingIOError: pass
        except OSError: dead.append(c)
      if dead:
        for c in dead:
          try: c.close()
          except OSError: pass
        self._subs = [c for c in self._subs if c not in dead]

  def emit_lazy(self, event:str, fn:typing.Callable[[], dict[str, typing.Any]]) -> None:
    if not self._subs: return
    try: data = fn()
    except Exception as e: data = {"trace_error": str(e)}
    self.emit(event, **data)

  def close(self) -> None:
    self._stop.set()
    srv, self._srv = self._srv, None
    if srv is not None:
      try: srv.close()
      except OSError: pass
    with self._lock:
      for c in self._subs:
        try: c.close()
        except OSError: pass
      self._subs.clear()
    if self.path:
      try:
        if os.path.exists(self.path): os.unlink(self.path)
      except OSError: pass

class Request(SchedulerRequest):
  def __init__(self, ids:list[int], disconnected:typing.Callable[[], bool], max_tokens:int|None=None, temperature:float=0.0,
               top_k:int=0, top_p:float=1.0, min_p:float=0.0, presence_penalty:float=0.0, repetition_penalty:float=1.0,
               loop_guard:bool|str=False, stop:list[str]|None=None, log_prefix:str="",
               image_specs:list[tuple[int, typing.Any, int, int, str]]|None=None, system_prefix_len:int=0,
               log_path:str="", prep_ms:float=0.0, log_eff:str|None=None):
    super().__init__(ids, disconnected=disconnected, max_tokens=max_tokens, temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p,
                     presence_penalty=presence_penalty, repetition_penalty=repetition_penalty, loop_guard=loop_guard, system_prefix_len=system_prefix_len)
    self.stop, self.log_prefix = stop or [], log_prefix
    self.log_path, self.prep_ms, self.log_eff = log_path, prep_ms, log_eff
    self.restore_ms = 0.0
    self.image_specs = image_specs
    self.cached_tokens = 0
    self.cache_source = "miss"
    self.prompt_ms = 0.0
    self.predicted_ms = 0.0
    self.predicted_n = 0
    self.draft_n = 0
    self.draft_n_accepted = 0
    self.draft_steps = 0
    self.mtp_depth = 0
    self._submit_t = time.perf_counter()
    self._attach_t: float|None = None
    self.req_id: str = uuid.uuid4().hex[:8]
    self._live_managed: bool = False
    self._media_mrope_spans: list[tuple[int, int, int]] = []
    self.trace_meta: dict[str, typing.Any] = {}

  def format_log_prefix(self) -> str:
    if not self.log_path: return self.log_prefix
    s = f"{self.log_path}{_log_sep()}prep:{self.prep_ms + self.restore_ms:5.0f} ms{_log_sep()}"
    if self.log_eff is not None: s += f"eff:{colored(f'{self.log_eff:5s}', 'cyan')}{_log_sep()}"
    return s

  def timings(self, n_out:int|None=None) -> dict[str, typing.Any]:
    prompt_n = len(self.ids) - self.cached_tokens
    pred_n = self.predicted_n if n_out is None else n_out
    t: dict[str, typing.Any] = {
      "cache_n": self.cached_tokens, "prompt_n": prompt_n, "prompt_ms": round(self.prompt_ms, 2),
      "prompt_per_second": round(prompt_n / (self.prompt_ms / 1e3), 2) if self.prompt_ms > 0 and prompt_n > 0 else 0.0,
      "predicted_n": pred_n, "predicted_ms": round(self.predicted_ms, 2),
      "predicted_per_second": round(pred_n / (self.predicted_ms / 1e3), 2) if self.predicted_ms > 0 and pred_n > 0 else 0.0,
    }
    if self.draft_n > 0:
      t["draft_n"] = self.draft_n
      t["draft_n_accepted"] = self.draft_n_accepted
    return t

class Handler(VizHandler):
  server: LLMServer
  disable_nagle_algorithm = True
  def log_request(self, code='-', size='-'): pass
  def send_response(self, code, message=None):
    self._responded = True
    super().send_response(code, message)
  def end_headers(self):
    self.send_header("Access-Control-Allow-Origin", "*")
    super().end_headers()
  def _send_error(self, status_code:int, message:str, err_type:str="invalid_request_error", param:str|None=None, code:str|None=None):
    err: dict[str, typing.Any] = {"message": message, "type": err_type}
    if param is not None: err["param"] = param
    if code is not None: err["code"] = code
    try: self.send_data(json.dumps({"error": err}).encode(), status_code=status_code)
    except (BrokenPipeError, ConnectionResetError): pass
  def _check_auth(self) -> bool:
    if not self.server.api_key: return True
    parts = self.headers.get("Authorization", "").split(None, 1)
    token = parts[1] if len(parts) == 2 and parts[0].lower() == "bearer" else self.headers.get("X-Api-Key", "")
    if token and hmac.compare_digest(token, self.server.api_key): return True
    self._send_error(401, "Invalid API key", err_type="authentication_error", code="invalid_api_key")
    return False
  def _model_obj(self) -> dict[str, typing.Any]:
    meta: dict[str, typing.Any] = {"n_ctx": getattr(self.server.model, "max_context", 0)}
    if (levels := self.server.chat_template_caps.get("reasoning_effort_levels")):
      meta["reasoning_effort_levels"] = levels
      if (def_re := self.server.chat_template_caps.get("default_reasoning_effort")) is not None:
        meta["default_reasoning_effort"] = def_re
    return {"id":self.server.model_name, "object":"model", "created":self.server.created,
            "owned_by":"tinygrad", "meta":meta}
  def _read_body(self) -> bytes:
    if "chunked" in self.headers.get("Transfer-Encoding", "").lower():
      chunks: list[bytes] = []
      while True:
        line = self.rfile.readline()
        if not line or not line.endswith(b"\n"): raise ValueError("malformed chunked encoding")
        size = int(line.split(b";", 1)[0].strip(), 16)
        if size < 0: raise ValueError("negative chunk size")
        if size == 0:
          while self.rfile.readline() not in (b"\r\n", b"\n", b""): pass
          return b"".join(chunks)
        data = self.rfile.read(size)
        if len(data) != size: raise ValueError("truncated chunk")
        if self.rfile.readline() not in (b"\r\n", b"\n"): raise ValueError("missing chunk CRLF")
        chunks.append(data)
    content_length = int(self.headers.get("Content-Length", "0"))
    if content_length < 0: raise ValueError("negative Content-Length")
    return self.rfile.read(content_length)
  def stream_json(self, source):
    errored = False
    try:
      try: self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
      except (OSError, AttributeError): pass
      self.send_response(200)
      self.send_header("Content-Type", "text/event-stream")
      self.send_header("Cache-Control", "no-cache")
      self.send_header("X-Accel-Buffering", "no")
      self.end_headers()
      for r in source:
        if isinstance(r, str): self.wfile.write(r.encode("utf-8"))
        else:
          if isinstance(r, dict):
            if "error" in r: errored = True
            payload = {k:v for k, v in r.items() if not k.startswith('_')} if any(k.startswith('_') for k in r) else r
          else: payload = r
          self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))
        self.wfile.flush()
      if not errored:
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
    except (BrokenPipeError, ConnectionResetError): source.close()
  def do_OPTIONS(self):
    self.send_response(204)
    self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
    self.send_header("Access-Control-Allow-Headers", self.headers.get("Access-Control-Request-Headers") or "*")
    self.send_header("Content-Length", "0")
    self.end_headers()
  def do_HEAD(self):
    path = self.path.split("?", 1)[0]
    if path in ("/health", "/v1/health"):
      data = json.dumps({"status":"ok"}).encode()
      self.send_response(200)
      self.send_header("Content-Type", "application/json")
      self.send_header("Content-Length", str(len(data)))
      self.end_headers()
    else:
      self.send_response(404)
      self.send_header("Content-Length", "0")
      self.end_headers()
  def do_GET(self):
    self._responded = False
    try: self._handle_get()
    except (BrokenPipeError, ConnectionResetError): pass
    except Exception as e:
      traceback.print_exc()
      if not self._responded: self._send_error(500, f"{type(e).__name__}: {e}", err_type="server_error", code="internal_error")
  def _handle_get(self):
    path = self.path.split("?", 1)[0]
    if path in ("/health", "/v1/health"): self.send_data(json.dumps({"status":"ok"}).encode())
    elif path in ("/v1/models", "/models"):
      if not self._check_auth(): return
      self.send_data(json.dumps({"object":"list", "data":[self._model_obj()]}).encode())
    elif path.startswith(("/v1/models/", "/models/")):
      if not self._check_auth(): return
      prefix = "/v1/models/" if path.startswith("/v1/models/") else "/models/"
      mid = urllib.parse.unquote(path[len(prefix):])
      if mid == self.server.model_name: self.send_data(json.dumps(self._model_obj()).encode())
      else: self._send_error(404, f"The model '{mid}' does not exist", code="model_not_found")
    elif path == "/props":
      if not self._check_auth(): return
      n_ctx = getattr(self.server.model, "max_context", 0)
      self.send_data(json.dumps({
        "default_generation_settings": {"n_ctx": n_ctx, "params": {
          "temperature": self.server.default_temp, "top_p": self.server.default_top_p,
          "top_k": self.server.default_top_k, "min_p": self.server.default_min_p,
          "presence_penalty": self.server.default_presence_penalty, "repetition_penalty": self.server.default_repetition_penalty,
          "loop_guard": self.server.default_loop_guard,
          "n_predict": self.server.default_max_tokens if self.server.default_max_tokens is not None else -1,
        }},
        "total_slots": self.server.n_slots, "model_alias": self.server.model_name,
        "modalities": {"vision": self.server.mmproj is not None, "audio": False}, "n_ctx": n_ctx,
        "chat_template_caps": self.server.chat_template_caps,
        "ram_cache": self.server.ram_cache_stats(),
      }).encode())
    elif path == "/slots":
      if not self._check_auth(): return
      n_ctx = getattr(self.server.model, "max_context", 0)
      self.send_data(json.dumps([{"id": i, "is_processing": self.server._slot_busy[i], "n_ctx": n_ctx}
                                 for i in range(self.server.n_slots)]).encode())
    elif path.startswith("/assets/"): super().do_GET()
    elif path in ("/", "/index.html"): self.send_data((pathlib.Path(__file__).parent / "chat.html").read_bytes(), content_type="text/html")
    else: self._send_error(404, f"Unknown endpoint {path}", code="not_found")
  def _parse_sampling(self, body:dict[str, typing.Any]):
    if (n_raw := body.get("n")) is not None:
      if isinstance(n_raw, bool) or not isinstance(n_raw, int) or n_raw != 1:
        self._send_error(400, "Only n=1 is supported", param="n")
        return None
    try:
      if body.get("max_completion_tokens") is not None: max_tokens_raw = body["max_completion_tokens"]
      elif body.get("max_tokens") is not None: max_tokens_raw = body["max_tokens"]
      elif body.get("n_predict") is not None: max_tokens_raw = None if body["n_predict"] == -1 else body["n_predict"]
      else: max_tokens_raw = self.server.default_max_tokens
      max_tokens = int(max_tokens_raw) if max_tokens_raw is not None else None
      if max_tokens is not None and max_tokens < 0: raise ValueError("max_tokens must be nonnegative")
      temperature = self.server.default_temp if body.get("temperature") is None else float(body["temperature"])
      top_p = self.server.default_top_p if body.get("top_p") is None else float(body["top_p"])
      top_k = self.server.default_top_k if body.get("top_k") is None else int(body["top_k"])
      min_p = self.server.default_min_p if body.get("min_p") is None else float(body["min_p"])
      pp_raw = body.get("presence_penalty")
      if isinstance(pp_raw, str) and pp_raw.strip().lower() in ("auto", "shadow"):
        presence_penalty = 0.0
        loop_guard: bool|str = "shadow" if pp_raw.strip().lower() == "shadow" else "active"
      else:
        presence_penalty = self.server.default_presence_penalty if pp_raw is None else float(pp_raw)
        lg_raw = body.get("loop_guard")
        if lg_raw is None: loop_guard = self.server.default_loop_guard
        elif isinstance(lg_raw, str) and lg_raw.strip().lower() in ("off", "shadow", "active"): loop_guard = lg_raw.strip().lower()
        else: loop_guard = "active" if bool(lg_raw) else "off"
      rp_raw = body.get("repetition_penalty") if body.get("repetition_penalty") is not None else body.get("repeat_penalty")
      repetition_penalty = self.server.default_repetition_penalty if rp_raw is None else float(rp_raw)
      if repetition_penalty <= 0.0: raise ValueError("repetition_penalty must be positive")
    except (TypeError, ValueError) as e:
      self._send_error(400, f"Invalid request parameter: {e}")
      return None
    stop_raw = body.get("stop")
    if stop_raw is None: stop: list[str] = []
    elif isinstance(stop_raw, str): stop = [stop_raw] if stop_raw else []
    elif isinstance(stop_raw, list) and all(isinstance(s, str) for s in stop_raw): stop = [s for s in stop_raw if s]
    else:
      self._send_error(400, "'stop' must be a string or list of strings", param="stop")
      return None
    return max_tokens, temperature, top_p, top_k, min_p, presence_penalty, repetition_penalty, loop_guard, stop
  def run_model(self, req:Request, model_name:str, include_usage:bool=False, reasoning:bool=False, continuous_usage:bool=False,
                tool_schemas:dict[str, dict]|None=None, enable_tools:bool=True, ping_interval:float|None=None,
                parse_reasoning:bool=True, timings_per_token:bool=False):
    tok = self.server.tok
    prompt_tokens = len(req.ids)
    tmpl = {"id":f"chatcmpl-{uuid.uuid4().hex[:24]}", "object":"chat.completion.chunk", "created":int(time.time()),
            "model":model_name, "system_fingerprint":self.server.system_fingerprint}
    out: list[int] = []
    reasoning_tokens = 0
    def usage():
      u: dict[str, typing.Any] = {"prompt_tokens": prompt_tokens, "completion_tokens": len(out), "total_tokens": prompt_tokens + len(out),
                                  "prompt_tokens_details": {"cached_tokens": req.cached_tokens}}
      if reasoning_tokens > 0: u["completion_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
      return u
    def chunk(d:dict, finish_reason:str|None=None):
      ret = {"choices": [{"index":0, "delta":d, "logprobs":None, "finish_reason":finish_reason}], **tmpl}
      if continuous_usage: ret["usage"] = usage()
      if timings_per_token or finish_reason is not None: ret["timings"] = req.timings(len(out))
      return ret
    dec = tok.stream_decoder()
    router = StreamRouter(tok._special_tokens, reasoning, enable_tools=enable_tools, parse_reasoning=parse_reasoning)
    filter_stop = _make_stop_filter(req.stop)
    stopped = False
    tool_call_count = 0
    use_ping = bool(ping_interval and ping_interval > 0)
    last_emit = time.monotonic() if use_ping else 0.0
    def emit_tool_calls(final:bool=False):
      nonlocal tool_call_count, last_emit
      for raw, inner in router.pop_tool_calls(final=final):
        if use_ping: last_emit = time.monotonic()
        if (parsed := parse_tool_call(inner, tool_schemas)) is None:
          stderr_log(f"{colored('failed to parse tool call', 'red')}: {inner[:200]}\n")
          self.server.trace.emit("tool_parse_failed", snippet=inner[:300])
          yield chunk({"content":raw})  # don't silently drop output the client can't use
        else:
          name, args = parsed
          tc = {"index":tool_call_count, "id":f"call_{uuid.uuid4().hex[:24]}", "type":"function",
                "function":{"name":name, "arguments":args if isinstance(args, str) else json.dumps(args)}}
          tool_call_count += 1
          yield chunk({"tool_calls":[tc]})
    self.server.waiting.put(req)
    yield chunk({"role":"assistant", "content":""})
    if use_ping: last_emit = time.monotonic()
    while True:
      if use_ping:
        try: next_id = req.out.get(timeout=ping_interval)
        except queue.Empty:
          yield ": keep-alive\n\n"
          last_emit = time.monotonic()
          continue
      else: next_id = req.out.get()
      if next_id is None: break
      out.append(next_id)
      emitted, has_reasoning = False, False
      if not stopped:
        piece, stopped = filter_stop(dec(next_id))
        if piece or not req.stop:
          for field, delta in router.route(piece):
            emitted = True
            if field == "reasoning_content": has_reasoning = True
            if use_ping: last_emit = time.monotonic()
            yield chunk({field:delta})
          for tc_chunk in emit_tool_calls(final=False):
            emitted = True
            yield tc_chunk
      if has_reasoning or (not emitted and router.mode == "reasoning"): reasoning_tokens += 1
      if not emitted and use_ping and time.monotonic() - last_emit >= ping_interval:
        yield ": keep-alive\n\n"
        last_emit = time.monotonic()
    if req.error is not None:
      yield {"error":{"message":f"{type(req.error).__name__}: {req.error}", "type":"server_error", "code":"generation_failed"}}
      return
    finish_reason = req.finish_reason
    tail, _ = filter_stop(dec(), final=True)
    for field, delta in router.route(tail, final=True): yield chunk({field:delta})
    yield from emit_tool_calls(final=True)
    if tool_call_count and finish_reason == "stop": finish_reason = "tool_calls"
    yield chunk({}, finish_reason)
    if include_usage: yield {"choices": [], "usage": usage(), "timings": req.timings(len(out)), **tmpl}
  def run_completion(self, req:Request, model_name:str, include_usage:bool=False, continuous_usage:bool=False,
                     ping_interval:float|None=None, timings_per_token:bool=False):
    tok = self.server.tok
    prompt_tokens = len(req.ids)
    tmpl = {"id":f"cmpl-{uuid.uuid4().hex[:24]}", "object":"text_completion", "created":int(time.time()),
            "model":model_name, "system_fingerprint":self.server.system_fingerprint}
    out: list[int] = []
    def usage():
      return {"prompt_tokens": prompt_tokens, "completion_tokens": len(out), "total_tokens": prompt_tokens + len(out),
              "prompt_tokens_details": {"cached_tokens": req.cached_tokens}}
    def chunk(text:str, finish_reason:str|None=None):
      ret = {"choices": [{"index":0, "text":text, "logprobs":None, "finish_reason":finish_reason}], **tmpl}
      if continuous_usage: ret["usage"] = usage()
      if timings_per_token or finish_reason is not None: ret["timings"] = req.timings(len(out))
      return ret
    dec, filter_stop, stopped = tok.stream_decoder(), _make_stop_filter(req.stop), False
    self.server.waiting.put(req)
    last_emit = time.monotonic()
    while True:
      if ping_interval and ping_interval > 0:
        try: next_id = req.out.get(timeout=ping_interval)
        except queue.Empty:
          yield ": keep-alive\n\n"
          last_emit = time.monotonic()
          continue
      else: next_id = req.out.get()
      if next_id is None: break
      out.append(next_id)
      emitted = False
      if not stopped:
        piece, stopped = filter_stop(dec(next_id))
        if piece:
          emitted = True
          last_emit = time.monotonic()
          yield chunk(piece)
      if not emitted and ping_interval and ping_interval > 0 and time.monotonic() - last_emit >= ping_interval:
        yield ": keep-alive\n\n"
        last_emit = time.monotonic()
    if req.error is not None:
      yield {"error":{"message":f"{type(req.error).__name__}: {req.error}", "type":"server_error", "code":"generation_failed"}}
      return
    tail, _ = filter_stop(dec(), final=True)
    if tail: yield chunk(tail)
    yield chunk("", req.finish_reason)
    if include_usage: yield {"choices": [], "usage": usage(), "timings": req.timings(len(out)), **tmpl}
  def do_POST(self):
    self._responded = False
    try: self._handle_post()
    except (BrokenPipeError, ConnectionResetError): pass
    except Exception as e:
      traceback.print_exc()
      if not self._responded: self._send_error(500, f"{type(e).__name__}: {e}", err_type="server_error", code="internal_error")
  def _handle_post(self):
    request_st = time.perf_counter()
    path = self.path.split("?", 1)[0]
    log_prefix = f"{path}{_log_sep()}"
    if path not in ("/v1/chat/completions", "/chat/completions", "/v1/completions", "/completions", "/tokenize", "/detokenize"):
      return self._send_error(404, f"Unknown endpoint {path}", code="not_found")
    if not self._check_auth(): return
    try:
      raw_body = self._read_body()
      body: dict[str, typing.Any] = json.loads(raw_body.decode("utf-8"))
      if not isinstance(body, dict): raise ValueError("request body must be a JSON object")
    except Exception as e:
      return self._send_error(400, f"Invalid JSON request body: {e}")
    if DEBUG >= 1: print(json.dumps(body, indent=2))
    if path == "/tokenize":
      if not isinstance(content := body.get("content"), str):
        return self._send_error(400, "'content' must be a string", param="content")
      return self.send_data(json.dumps({"tokens": self.server.tok.encode(content)}).encode())
    if path == "/detokenize":
      tokens = body.get("tokens")
      if not isinstance(tokens, list) or not all(isinstance(t, int) and not isinstance(t, bool) for t in tokens):
        return self._send_error(400, "'tokens' must be a list of integers", param="tokens")
      return self.send_data(json.dumps({"content": self.server.tok.decode(tokens)}).encode())
    if path in ("/v1/completions", "/completions"):
      prompt = body.get("prompt")
      if isinstance(prompt, str): ids = self.server.tok.encode(prompt)
      elif isinstance(prompt, list) and prompt and all(isinstance(t, int) and not isinstance(t, bool) for t in prompt): ids = list(prompt)
      elif isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], str): ids = self.server.tok.encode(prompt[0])
      else: return self._send_error(400, "'prompt' must be a string, single-element string list, or token id list", param="prompt")
      if not ids: return self._send_error(400, "'prompt' must not be empty", param="prompt")
      if (params := self._parse_sampling(body)) is None: return
      max_tokens, temperature, top_p, top_k, min_p, presence_penalty, repetition_penalty, loop_guard, stop = params
      prep_ms = (time.perf_counter() - request_st) * 1e3
      log_prefix += f"prep:{prep_ms:5.0f} ms{_log_sep()}"
      if len(ids) >= self.server.model.max_context:
        stderr_log(log_prefix + f"{colored('context length exceeded', 'red')}  in:{len(ids):5d}  max:{self.server.model.max_context:5d}\n")
        self.server.trace.emit("req_error", path=path, code="context_length_exceeded", in_tokens=len(ids), max_context=self.server.model.max_context)
        return self._send_error(400, f"prompt has {len(ids)} tokens, but the model context is {self.server.model.max_context}",
                                param="prompt", code="context_length_exceeded")
      req = Request(ids, functools.partial(disconnected, self.connection), max_tokens=max_tokens, temperature=temperature,
                    top_k=top_k, top_p=top_p, min_p=min_p, presence_penalty=presence_penalty, repetition_penalty=repetition_penalty,
                    loop_guard=loop_guard, stop=stop, log_prefix=log_prefix, log_path=path, prep_ms=prep_ms)
      if (sid := _extract_session_id(self.headers)): req.trace_meta["session_id"] = sid
      self.server.trace.emit_lazy("req_received", lambda: {
        "req_id": req.req_id, "path": path, "client": f"{self.client_address[0]}:{self.client_address[1]}",
        "headers": _redact_headers(self.headers), "model": body.get("model") or self.server.model_name,
        "stream": bool(body.get("stream")), "max_tokens": max_tokens, "temperature": temperature,
        "in_tokens": len(ids), "prep_ms": round(prep_ms, 1), "prompt_sha": _tok_sha(ids),
      })
      stream_options = body.get("stream_options") or {}
      include_usage = not body.get("stream") or stream_options.get("include_usage", False)
      continuous_usage = include_usage and stream_options.get("continuous_usage_stats", False)
      model_name = body.get("model") or self.server.model_name
      chunks = self.run_completion(req, model_name, include_usage, continuous_usage=continuous_usage,
                                   ping_interval=self.server.sse_ping_interval if body.get("stream") else None,
                                   timings_per_token=bool(body.get("timings_per_token", False)))
      if body.get("stream"): self.stream_json(chunks)
      else:
        texts, finish_reason = [], "stop"
        for c in chunks:
          if isinstance(c, str): continue
          if "error" in c: return self.send_data(json.dumps(c).encode(), status_code=500)
          if not c["choices"]: continue
          ch = c["choices"][0]
          if ch.get("text"): texts.append(ch["text"])
          if ch.get("finish_reason"): finish_reason = ch["finish_reason"]
        try:
          self.send_data(json.dumps({**c, "object":"text_completion",
            "choices":[{"index":0, "text":"".join(texts), "logprobs":None, "finish_reason":finish_reason}]}).encode())
        except (BrokenPipeError, ConnectionResetError): pass
      return
    messages = body.get("messages")
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
      return self._send_error(400, "'messages' must be a list of message objects", param="messages")
    req_ctk = body.get("chat_template_kwargs")
    if req_ctk is not None and not isinstance(req_ctk, dict):
      return self._send_error(400, "'chat_template_kwargs' must be an object", param="chat_template_kwargs")
    tmpl_kwargs: dict[str, typing.Any] = {"preserve_thinking": True, **self.server.chat_template_kwargs}
    if req_ctk: tmpl_kwargs.update(req_ctk)
    if "preserve-thinking" in tmpl_kwargs: tmpl_kwargs["preserve_thinking"] = tmpl_kwargs.pop("preserve-thinking")
    if body.get("reasoning_effort") is not None: tmpl_kwargs["reasoning_effort"] = body["reasoning_effort"]
    if body.get("enable_thinking") is not None: tmpl_kwargs["enable_thinking"] = body["enable_thinking"]
    continue_final = bool(body.get("continue_final_message", tmpl_kwargs.pop("continue_final_message", False)))
    if continue_final and body.get("add_generation_prompt") is True:
      return self._send_error(400, "Cannot set both continue_final_message=true and add_generation_prompt=true", param="continue_final_message")
    add_gen_prompt = bool(body.get("add_generation_prompt", tmpl_kwargs.pop("add_generation_prompt", not continue_final)))
    if continue_final and _accepts_kwarg(self.server.template.render, "continue_final_message"):
      tmpl_kwargs["continue_final_message"] = True
    req_et = body.get("enable_thinking") if body.get("enable_thinking") is not None else (req_ctk.get("enable_thinking") if req_ctk else None)
    req_re = body.get("reasoning_effort") if body.get("reasoning_effort") is not None else (req_ctk.get("reasoning_effort") if req_ctk else None)
    re_val = tmpl_kwargs.get("reasoning_effort")
    sup_levels = self.server.chat_template_caps.get("reasoning_effort_levels") or []
    if isinstance(re_val, str) and re_val.lower() in ("none", "off"):
      if re_val.lower() in sup_levels:
        tmpl_kwargs["reasoning_effort"] = re_val.lower()
        tmpl_kwargs.pop("enable_thinking", None)
      else:
        tmpl_kwargs["enable_thinking"] = False
        tmpl_kwargs.pop("reasoning_effort", None)
    elif tmpl_kwargs.get("enable_thinking") is False:
      if req_re is not None and req_et is None: tmpl_kwargs["enable_thinking"] = True
      else: tmpl_kwargs.pop("reasoning_effort", None)
    if (resp_fmt := body.get("response_format")) is not None:
      if not isinstance(resp_fmt, dict): return self._send_error(400, "'response_format' must be an object", param="response_format")
      if _accepts_kwarg(self.server.template.render, "response_format"): tmpl_kwargs["response_format"] = resp_fmt
    tools = body.get("tools")
    if tools is not None and not isinstance(tools, list):
      return self._send_error(400, "'tools' must be a list", param="tools")
    tool_choice = body.get("tool_choice")
    enable_tools = True
    if tool_choice == "none":
      tools, enable_tools = None, False
    elif isinstance(tool_choice, dict):
      tc_type = tool_choice.get("type")
      if tc_type == "function":
        fn_name = (tool_choice.get("function") or {}).get("name") if isinstance(tool_choice.get("function"), dict) else None
        if not isinstance(fn_name, str) or not fn_name:
          return self._send_error(400, "tool_choice function missing name", param="tool_choice")
        tools = [t for t in (tools or []) if isinstance(t, dict) and (t.get("function") or {}).get("name") == fn_name]
        if not tools: return self._send_error(400, f"Unknown tool_choice function '{fn_name}'", param="tool_choice")
      elif tc_type == "allowed_tools":
        allowed_obj = tool_choice.get("allowed_tools")
        if not isinstance(allowed_obj, dict) or not isinstance(allowed_obj.get("tools"), list):
          return self._send_error(400, "invalid allowed_tools", param="tool_choice")
        if allowed_obj.get("mode") == "none": tools, enable_tools = None, False
        else:
          allowed = {((a.get("function") or {}).get("name") or a.get("name")) if isinstance(a, dict) else a for a in allowed_obj["tools"]}
          if tools is not None:
            tools = [t for t in tools if isinstance(t, dict) and (t.get("function") or {}).get("name") in allowed]
    elif tool_choice is not None and tool_choice not in ("auto", "required"):
      return self._send_error(400, f"Invalid tool_choice: {tool_choice}", param="tool_choice")
    if tool_choice not in (None, "none") and _accepts_kwarg(self.server.template.render, "tool_choice"):
      tmpl_kwargs["tool_choice"] = tool_choice
    if (params := self._parse_sampling(body)) is None: return
    max_tokens, temperature, top_p, top_k, min_p, presence_penalty, repetition_penalty, loop_guard, stop = params
    # render and tokenize (decode/preprocess any images on HTTP thread; GPU encode runs strictly on main inference thread)
    image_specs: list[tuple[int, typing.Any, int, int, str]]|None = None
    tmpl_src = getattr(self.server.template, "_source", None) or (ct if isinstance(ct := getattr(self.server.tok, "chat_template", None), str) else None)
    if tmpl_kwargs.get("reasoning_effort") == "medium" and tmpl_src and "xhigh" in tmpl_src and "medium" not in tmpl_src:
      tmpl_kwargs["reasoning_effort"] = "high"
    try:
      mmproj = self.server.mmproj
      image_urls = normalize_messages(messages, allow_media=(mmproj is not None), map_developer=(tmpl_src is None or "developer" not in tmpl_src))
      pre_images: list[tuple[typing.Any, int, int, str]] = []
      if image_urls:
        assert mmproj is not None
        pre_cache = getattr(mmproj, "_pre_cache", None)
        pre_lock = getattr(mmproj, "_pre_cache_lock", None)
        if pre_cache is None:
          pre_cache, pre_lock = collections.OrderedDict(), threading.Lock()
          mmproj._pre_cache, mmproj._pre_cache_lock = pre_cache, pre_lock
        for url in image_urls:
          ukey = (hashlib.sha256(url.encode("utf-8")).hexdigest(), mmproj.min_tokens, mmproj.max_tokens)
          with pre_lock:
            hit = pre_cache.get(ukey)
            if hit is not None: pre_cache.move_to_end(ukey)
          if hit is None:
            img, sha = decode_image_with_hash(url, allow_file=False)
            patches, gh, gw = preprocess_image(img, mmproj.cfg, mmproj.min_tokens, mmproj.max_tokens)
            hit = (patches, gh, gw, sha)
            with pre_lock:
              pre_cache[ukey] = hit
              pre_cache.move_to_end(ukey)
              while len(pre_cache) > 16: pre_cache.popitem(last=False)
          pre_images.append(hit)
      try:
        rendered = self.server.template.render(messages=messages, tools=tools, add_generation_prompt=add_gen_prompt, **tmpl_kwargs)
      except Exception:
        if tmpl_kwargs.get("reasoning_effort") == "medium":
          tmpl_kwargs["reasoning_effort"] = "high"
          rendered = self.server.template.render(messages=messages, tools=tools, add_generation_prompt=add_gen_prompt, **tmpl_kwargs)
        else: raise
      raw_ids: list[int] = self.server.tok.encode(rendered)
      if pre_images:
        assert mmproj is not None
        pad_id = self.server.image_pad_id
        n_placeholders = sum(1 for t in raw_ids if t == pad_id)
        if n_placeholders != len(pre_images):
          raise ValueError(f"template produced {n_placeholders} <|image_pad|> placeholders for {len(pre_images)} images")
        m_merge = mmproj.cfg.spatial_merge_size
        ids = []
        image_specs = []
        img_i = 0
        for t in raw_ids:
          if t == pad_id:
            patches, gh, gw, sha = pre_images[img_i]; img_i += 1
            ny, nx = gh // m_merge, gw // m_merge
            image_specs.append((len(ids), patches, gh, gw, sha))
            ids.extend([pad_id] * (ny * nx))
          else:
            ids.append(t)
      else:
        ids = raw_ids
    except Exception as e:
      return self._send_error(400, f"Failed to render/tokenize prompt: {e}", param="messages")
    eff_re = ("off" if tmpl_kwargs.get("enable_thinking") is False
              else (tmpl_kwargs.get("reasoning_effort") or self.server.chat_template_caps.get("default_reasoning_effort")))
    prep_ms = (time.perf_counter() - request_st) * 1e3
    log_prefix += f"prep:{prep_ms:5.0f} ms{_log_sep()}"
    if eff_re is not None:
      log_prefix += f"eff:{colored(f'{eff_re:5s}', 'cyan')}{_log_sep()}"
    if len(ids) >= self.server.model.max_context:
      stderr_log(log_prefix + f"{colored('context length exceeded', 'red')}  in:{len(ids):5d}  max:{self.server.model.max_context:5d}\n")
      self.server.trace.emit("req_error", path=path, code="context_length_exceeded", eff=eff_re, in_tokens=len(ids), max_context=self.server.model.max_context)
      return self._send_error(400, f"prompt has {len(ids)} tokens, but the model context is {self.server.model.max_context}",
                              param="messages", code="context_length_exceeded")

    sys_prefix_len = (_detect_system_prefix_len(rendered, ids, messages, tools, self.server.template, self.server.tok, tmpl_kwargs)
                      if (self.server.cache_ram_bytes > 0 or pre_images) else 0)
    if image_specs and sys_prefix_len > 0:
      first_img_off = min(off for off, *_ in image_specs)
      if sys_prefix_len > first_img_off: sys_prefix_len = 0
    # reply
    req = Request(ids, functools.partial(disconnected, self.connection), max_tokens=max_tokens, temperature=temperature,
                  top_k=top_k, top_p=top_p, min_p=min_p, presence_penalty=presence_penalty, repetition_penalty=repetition_penalty,
                  loop_guard=loop_guard, stop=stop, log_prefix=log_prefix, image_specs=image_specs,
                  system_prefix_len=sys_prefix_len, log_path=path, prep_ms=prep_ms, log_eff=eff_re)
    _sp_toks = getattr(self.server.tok, "_special_tokens", {}) or {}
    _fmt_tags = next((f[:2] for f in StreamRouter.FORMATS if f[-1] in _sp_toks), StreamRouter.FORMATS[0][:2])
    req.think_start_id = _sp_toks.get(_fmt_tags[0])
    req.think_end_id = _sp_toks.get(_fmt_tags[1])
    req.start_in_think = rendered.rstrip().endswith(tuple(f[0] for f in StreamRouter.FORMATS))
    req.trace_meta = {
      "session_id": _extract_session_id(self.headers),
      "tools_count": len(tools) if isinstance(tools, list) else 0,
      "n_messages": len(messages),
      "sys_prefix_len": sys_prefix_len,
      "last_msg": _msg_preview(messages[-1], tail=True) if messages else "",
    }
    if self.server.trace.has_subscribers:
      self.server.trace.emit_lazy("req_received", lambda: {
        "req_id": req.req_id, "path": path, "client": f"{self.client_address[0]}:{self.client_address[1]}",
        "headers": _redact_headers(self.headers), "model": body.get("model") or self.server.model_name,
        "eff": eff_re, "stream": bool(body.get("stream")), "max_tokens": max_tokens, "temperature": temperature,
        "tools_count": len(tools) if isinstance(tools, list) else 0,
        "tool_names": [(t.get("function") or {}).get("name") for t in (tools or []) if isinstance(t, dict)][:32],
        "tool_choice": tool_choice, "n_messages": len(messages),
        "roles": [m.get("role") for m in messages[-16:]],
        "has_reasoning_history": any(bool(m.get("reasoning_content")) for m in messages),
        "n_images": len(image_specs) if image_specs else 0, "in_tokens": len(ids),
        "sys_prefix_len": sys_prefix_len, "prep_ms": round(prep_ms, 1),
        "sys_sha": _tok_sha(ids[:sys_prefix_len]) if sys_prefix_len > 0 else None, "prompt_sha": _tok_sha(ids),
        "first_msg": _msg_preview(messages[0]) if messages else "",
        "last_msg": _msg_preview(messages[-1], tail=True) if messages else "",
      })
    stream_options = body.get("stream_options") or {}
    include_usage = not body.get("stream") or stream_options.get("include_usage", False)
    continuous_usage = include_usage and stream_options.get("continuous_usage_stats", False)
    model_name = body.get("model") or self.server.model_name
    parse_reasoning = body.get("reasoning_format") != "none"
    chunks = self.run_model(req, model_name, include_usage, continuous_usage=continuous_usage,
                            reasoning=parse_reasoning and rendered.rstrip().endswith(tuple(f[0] for f in StreamRouter.FORMATS)),
                            tool_schemas=_tool_schemas(tools), enable_tools=enable_tools,
                            ping_interval=self.server.sse_ping_interval if body.get("stream") else None,
                            parse_reasoning=parse_reasoning, timings_per_token=bool(body.get("timings_per_token", False)))
    if body.get("stream"): self.stream_json(chunks)
    else:
      out, reasoning, tool_calls, finish_reason = [], [], [], "stop"
      for c in chunks:
        if isinstance(c, str): continue
        if "error" in c: return self.send_data(json.dumps(c).encode(), status_code=500)
        if not c["choices"]: continue
        choice = c["choices"][0]
        if (delta := choice.get("delta", {})):
          if delta.get("content"): out.append(delta["content"])
          if delta.get("reasoning_content"): reasoning.append(delta["reasoning_content"])
          tool_calls += [{k:v for k, v in tc.items() if k != "index"} for tc in delta.get("tool_calls", [])]
        if choice.get("finish_reason"): finish_reason = choice["finish_reason"]
      message: dict[str, typing.Any] = {"role":"assistant", "content":"".join(out) or None}
      if reasoning: message["reasoning_content"] = "".join(reasoning)
      if tool_calls: message["tool_calls"] = tool_calls
      try:
        self.send_data(json.dumps({**c, "object":"chat.completion",
          "choices":[{"index":0, "message":message, "logprobs":None, "finish_reason":finish_reason}]}).encode())
      except (BrokenPipeError, ConnectionResetError): pass

@dataclass
class _ParallelReqMeta:
  st: float
  attach_t: float|None = None
  pt: float|None = None
  slot: int|None = None
  stop_dec: typing.Callable|None = None
  stop_tail: str = ""
  max_stop: int = 0
  stop_checked: int = 0
  last_live_t: float = 0.0
  tg_hist: collections.deque[tuple[float, int]] = field(default_factory=collections.deque)
  pp_hist: collections.deque[tuple[float, int]] = field(default_factory=collections.deque)
  trace_attached: bool = False
  last_trace_t: float = 0.0
  last_lg_level: int = 0
  last_lg_shadow_zone: int = 0

@dataclass
class _ActiveMedia:
  req: Request
  meta: _ParallelReqMeta
  gen: typing.Iterator[int]
  spans: list[tuple[int, int, int]] = field(default_factory=list)
  slot0: typing.Any = None
  mrope_active: bool = False
  mrope_hi: int = 0
  reserved_slot0: bool = False

class LLMServer(socketserver.ThreadingMixIn, TCPServerWithReuse):
  daemon_threads = True
  def __init__(self, server_address:tuple, model:Transformer|LLMRunner, model_name:str, tok:SimpleTokenizer, template:typing.Any,
               default_temp:float=0.0, default_top_p:float=1.0, default_top_k:int=0, default_min_p:float=0.0,
               default_presence_penalty:float=0.0, default_repetition_penalty:float=1.0, default_loop_guard:bool|str='off',
               default_max_tokens:int|None=None, api_key:str|None=None, chat_template_kwargs:dict[str, typing.Any]|None=None,
               n_slots:int|None=None, prefill_chunk:int|None=None, decode_burst:int|None=None,
               mmproj:Qwen3VLVisionEncoder|None=None, image_pad_id:int|None=None, cache_ram_mb:int|None=None,
               cache_dir:str|os.PathLike[str]|None=None, cache_disk_mb:int=4096, cache_disk_ttl_days:float=14.0,
               model_path:str|os.PathLike[str]|None=None, lora_specs:typing.Sequence[typing.Any]|None=None,
               trace_sock:str|os.PathLike[str]|None=None, kv_compress:str|None=None):
    self.model, self.model_name, self.tok, self.template = model, model_name, tok, template
    self.default_temp, self.default_top_p, self.default_top_k, self.default_min_p = default_temp, default_top_p, default_top_k, default_min_p
    self.default_presence_penalty, self.default_repetition_penalty = default_presence_penalty, default_repetition_penalty
    self.default_loop_guard = (default_loop_guard.strip().lower() if isinstance(default_loop_guard, str) else ('active' if default_loop_guard else 'off'))
    self.default_max_tokens = default_max_tokens
    self.api_key = api_key
    self.chat_template_kwargs = dict(chat_template_kwargs or {})
    self.chat_template_caps = probe_chat_template_caps(template)
    if self.chat_template_caps.get("reasoning_effort_levels"):
      def_eff = ("off" if self.chat_template_kwargs.get("enable_thinking") is False
                 else (self.chat_template_kwargs.get("reasoning_effort") or self.chat_template_caps.get("default_reasoning_effort")))
      stderr_log(f"*** reasoning_effort levels: {self.chat_template_caps['reasoning_effort_levels']} (default: {def_eff})\n")
    ms = getattr(model, "n_slots", 1)
    model_slots = ms if isinstance(ms, int) else 1
    self.n_slots = model_slots if n_slots is None else int(n_slots)
    self._explicit_prefill_chunk = prefill_chunk
    pc = getattr(model, "prefill_chunk", None)
    is_sh = getattr(model, "is_sharded", False)
    default_pc = pc if isinstance(pc, int) else (256 if (isinstance(is_sh, bool) and is_sh) else 512)
    self.prefill_chunk = int(prefill_chunk) if prefill_chunk is not None else default_pc
    self.decode_burst = decode_burst
    self.mmproj = mmproj
    self.image_pad_id = (image_pad_id if image_pad_id is not None else
                         (getattr(tok, "_special_tokens", None) or getattr(tok, "special_tokens", None) or {}).get("<|image_pad|>", 248056))
    self.created = int(time.time())
    self.system_fingerprint = f"fp_tinygrad_{self.created}"
    self.sse_ping_interval = float(os.environ.get("SSE_PING_INTERVAL", "15.0"))
    self.cache_dir: str|None = os.path.expanduser(os.fspath(cache_dir)) if cache_dir else None
    self.cache_disk_bytes: int = max(0, int(cache_disk_mb)) * 1024 * 1024 if self.cache_dir is not None else 0
    self.cache_disk_ttl_days: float = max(0.0, float(cache_disk_ttl_days))
    self.model_path: str|None = os.fspath(model_path) if model_path is not None else getattr(model, "_model_path", None)
    self.lora_specs = lora_specs if lora_specs is not None else getattr(model, "_lora_specs", None)
    if cache_ram_mb is None:
      if "CACHE_RAM_MB" in os.environ: ram_mb = max(0, int(os.environ["CACHE_RAM_MB"]))
      elif self.cache_dir is not None and self.cache_disk_bytes > 0: ram_mb = 2048
      else: ram_mb = 0
    else:
      ram_mb = max(0, int(cache_ram_mb))
    self.cache_ram_bytes: int = ram_mb * 1024 * 1024
    self.kv_compress: str|None = kv_compress
    self._adapter: typing.Any = None
    self._slot_busy = [False] * self.n_slots
    self.waiting: queue.Queue[Request|None] = queue.Queue()
    gen_m = self.model.runner if isinstance(self.model, RunnerAdapter) else self.model
    if isinstance(gen_m, LLMRunner):
      sum_parts: list[str] = [f"model: {self.model_name}"]
      mtp_s = [i for i, sr in enumerate(gen_m.slot_runners) if sr.mtp is not None]
      mtp_tag = (f" (MTP d<={gen_m.slot_runners[mtp_s[0]].mtp.max_draft} on slots {mtp_s[0]}-{mtp_s[-1]})" if len(mtp_s) > 1 else
                 f" (MTP d<={gen_m.slot_runners[mtp_s[0]].mtp.max_draft})" if mtp_s else "")
      sum_parts.append(f"slots: {self.n_slots}{mtp_tag}")
      pm = gen_m.page_manager
      kv_tag = f"{pm.num_pages * pm.page_size:,} paged" if pm is not None else f"{gen_m.max_context:,}"
      sum_parts.append(f"ctx: {kv_tag}")
      if self.cache_ram_bytes > 0:
        kvc_tag = f" ({self.kv_compress})" if self.kv_compress and self.kv_compress.lower() not in ("off", "0", "false", "none") else ""
        sum_parts.append(f"ram cache: {self.cache_ram_bytes // (1024 * 1024)} MB{kvc_tag}")
      if self.mmproj is not None: sum_parts.append(f"mmproj: {self.mmproj.device}")
      stderr_log(f"*** {'  |  '.join(sum_parts)}\n")
      if self.lora_specs:
        lora_s = ", ".join(f"{os.path.basename(str(item[0]))} ({float(item[1]):g})" if isinstance(item, (tuple, list)) and len(item) >= 2 else str(item)
                           for item in self.lora_specs)
        stderr_log(f"*** loras: {lora_s}\n")
    super().__init__(server_address, Handler)
    self.trace = _TraceBus(trace_sock, hello={"model": self.model_name, "n_slots": self.n_slots,
                                              "max_context": getattr(self.model, "max_context", 0)})
    if self.trace.path: stderr_log(f"*** trace sock: {self.trace.path}\n")

  def ram_cache_stats(self) -> dict[str, int]:
    if self._adapter is not None and hasattr(self._adapter, "ram_cache_stats"):
      return self._adapter.ram_cache_stats()
    return {
      "ram_cache_max_bytes": self.cache_ram_bytes, "ram_cache_bytes": 0, "ram_cache_entries": 0,
      "ram_cache_hits": 0, "ram_cache_saves": 0, "ram_cache_evictions": 0, "ram_cache_skipped_oversize": 0,
      "disk_cache_entries": 0, "disk_cache_bytes": 0, "disk_cache_loaded": 0,
      "disk_cache_saves": 0, "disk_cache_evictions": 0, "disk_cache_expired": 0,
    }

  def _ensure_parallel_adapter(self) -> typing.Any:
    if self._adapter is not None: return self._adapter
    adapter = (self.model if (hasattr(self.model, "attach") and hasattr(self.model, "decode"))
               else RunnerAdapter(self.model, ram_cache_bytes=self.cache_ram_bytes,
                                  disk_cache_dir=self.cache_dir, disk_cache_bytes=self.cache_disk_bytes,
                                  disk_cache_ttl_days=self.cache_disk_ttl_days,
                                  model_path=self.model_path, lora_specs=self.lora_specs,
                                  reserve_slot0_for_media=(self.mmproj is not None),
                                  kv_compress=self.kv_compress))
    self._adapter = adapter
    if getattr(adapter, "disk_store", None) is not None and getattr(adapter, "disk_preload_summary", None) is not None:
      loaded, matching, loaded_bytes, pruned = adapter.disk_preload_summary
      pruned_s = f" (pruned {pruned} expired)" if pruned > 0 else ""
      stderr_log(f"*** disk prefix cache: loaded {loaded}/{matching} system prompts "
                 f"({loaded_bytes / (1024 * 1024):.1f} MB) from {adapter.disk_store.cache_dir}{pruned_s}\n")
    return adapter

  def serve_forever(self, poll_interval:float=0.5):
    use_parallel = self.n_slots > 1 or (self.cache_ram_bytes > 0 and isinstance(self.model, LLMRunner))
    if use_parallel: self._ensure_parallel_adapter()
    # inference runs on the caller's thread: BEAM with PARALLEL=0 uses SIGALRM, which only works on the main thread
    threading.Thread(target=super().serve_forever, args=(poll_interval,), daemon=True, name="HTTPServer").start()
    if use_parallel:
      self._serve_parallel()
      return
    try:
      while (req := self.waiting.get()) is not None:
        self._slot_busy[0] = True
        try:
          if req.disconnected(): stderr_log(req.format_log_prefix() + f"{colored('cancelled while queued', 'red')}\n")
          else:
            for next_id in self.generate(req): req.out.put(next_id)
        except Exception as e:
          traceback.print_exc()
          req.error = e
        finally: self._slot_busy[0] = False
        req.out.put(None)
    except KeyboardInterrupt:
      pass

  def _serve_parallel(self):
    adapter = self._ensure_parallel_adapter()
    pf_chunk = self.prefill_chunk if self._explicit_prefill_chunk is not None else int(getattr(adapter, "prefill_chunk", self.prefill_chunk))
    dec_pf_chunk = (int(os.environ["SCHED_DECODE_PREFILL_CHUNK"]) if "SCHED_DECODE_PREFILL_CHUNK" in os.environ
                    else getattr(adapter, "decode_prefill_chunk", None))
    dec_burst = (self.decode_burst if self.decode_burst is not None else
                 (int(os.environ["SCHED_DECODE_BURST"]) if "SCHED_DECODE_BURST" in os.environ
                  else getattr(adapter, "decode_burst", None)))
    tracked: dict[Request, _ParallelReqMeta] = {}
    media_queue: list[Request] = []
    shutting_down = False
    def _live_footer() -> str:
      parts = [f"slots: {len(adapter.active)}/{self.n_slots}"]
      if (pm := adapter.runner.page_manager) is not None:
        used_k = pm.num_used_pages * pm.page_size / 1000.0
        tot_k = pm.num_pages * pm.page_size / 1000.0
        parts.append(f"kv: {used_k:.1f}K/{tot_k:.1f}K ({100.0 * pm.utilization:.0f}%)")
      if adapter.ram_cache.enabled:
        mb_u = adapter.ram_cache.total_bytes / (1024 * 1024)
        mb_t = adapter.ram_cache.max_bytes / (1024 * 1024)
        parts.append(f"ram: {mb_u:.0f}/{mb_t:.0f} MB ({adapter.ram_cache.num_entries})")
      if media_queue or sched.pending:
        q_parts = []
        if sched.pending: q_parts.append(f"{len(sched.pending)} text")
        if media_queue: q_parts.append(f"{len(media_queue)} media")
        parts.append(f"queued: {', '.join(q_parts)}")
      if getattr(adapter, "preemptions", 0) > 0:
        parts.append(f"preempts: {adapter.preemptions}")
      return colored("  [live] " + "  |  ".join(parts), "BLACK")

    live = _LiveLog(footer_fn=_live_footer)

    def _prefix_diff_info(req:Request, cur_slot:int|None) -> dict[str, typing.Any]|None:
      ids = req.ids
      if not ids or len(ids) - req.cached_tokens <= 64 or (req.cached_tokens / len(ids)) >= 0.80 or not hasattr(adapter, "runner"): return None
      best_lcp, best_slot, best_peer = -1, None, None
      for s, sr in enumerate(adapter.runner.slot_runners):
        if s == cur_slot: continue
        cand = adapter.active[s].ids if (s in adapter.active and hasattr(adapter.active[s], "ids")) else getattr(sr, "_cached_tokens", None)
        if not cand: continue
        lim = min(len(ids), len(cand))
        lcp = 0
        while lcp < lim and ids[lcp] == cand[lcp]: lcp += 1
        if lcp > best_lcp: best_lcp, best_slot, best_peer = lcp, s, cand
      if best_peer is None or best_lcp <= 0: return None
      lo = max(0, best_lcp - 12)
      hi_r = min(len(ids), best_lcp + 24)
      hi_p = min(len(best_peer), best_lcp + 24)
      try:
        req_snip = self.tok.decode(list(ids[lo:hi_r]))
        peer_snip = self.tok.decode(list(best_peer[lo:hi_p]))
      except Exception:
        req_snip, peer_snip = str(list(ids[lo:hi_r])), str(list(best_peer[lo:hi_p]))
      peer_sr = adapter.runner.slot_runners[best_slot]
      peer_n = adapter.active[best_slot].n if best_slot in adapter.active else len(getattr(peer_sr, "_cached_tokens", ()))
      peer_cps = [len(cp[0]) for cp in getattr(peer_sr, "_checkpoints", ())]
      return {"peer_slot": best_slot, "common_prefix": best_lcp, "peer_len": len(best_peer),
              "peer_n": peer_n, "peer_checkpoints": peer_cps,
              "req_at_div": req_snip[-160:], "peer_at_div": peer_snip[-160:]}

    def _footer_stats() -> dict[str, typing.Any]:
      pm = adapter.runner.page_manager if hasattr(adapter, "runner") else None
      rc = getattr(adapter, "ram_cache", None)
      return {
        "active_slots": sorted(adapter.active.keys()) if hasattr(adapter, "active") else [],
        "kv_used_toks": (pm.num_used_pages * pm.page_size) if pm is not None else None,
        "kv_total_toks": (pm.num_pages * pm.page_size) if pm is not None else None,
        "ram_used_mb": round(rc.total_bytes / (1024 * 1024), 1) if (rc is not None and rc.enabled) else None,
        "ram_max_mb": round(rc.max_bytes / (1024 * 1024), 1) if (rc is not None and rc.enabled) else None,
        "ram_entries": rc.num_entries if (rc is not None and rc.enabled) else None,
        "preemptions": getattr(adapter, "preemptions", 0),
      }

    def _trace_progress(req:Request, meta:_ParallelReqMeta, now:float, *, force:bool=False) -> None:
      if not self.trace.has_subscribers: return
      if not force and now - meta.last_trace_t < 1.0: return
      meta.last_trace_t = now
      def _build():
        cached = req.cached_tokens
        new_in = len(req.ids) - cached
        n_out = len(req.generated)
        if meta.pt is None:
          pf_done = max(0, req.n - cached)
          phase = "encoding_image" if (req._live_managed and req._attach_t is None) else "prefilling"
          pp_live = round(_window_rate(meta.pp_hist, now, pf_done), 1) if pf_done > 0 else 0.0
          return {"req_id": req.req_id, "slot": meta.slot, "eff": req.log_eff, "phase": phase,
                  "cached_tokens": cached, "pf_done": pf_done, "new_in": new_in, "pp_tok_s": pp_live,
                  "elapsed_s": round(now - meta.st, 2), **_footer_stats()}
        tg_live = round(_window_tg(meta.tg_hist, now, n_out), 1)
        mtp_pct = round(100.0 * req.draft_n_accepted / req.draft_n, 1) if req.draft_n > 0 else None
        return {"req_id": req.req_id, "slot": meta.slot, "eff": req.log_eff, "phase": "decoding",
                "out_tokens": n_out, "tg_tok_s": tg_live, "mtp_pct": mtp_pct,
                "mtp_depth": req.mtp_depth if req.mtp_depth > 0 else None,
                "elapsed_s": round(now - meta.st, 2), **_footer_stats()}
      self.trace.emit_lazy("req_progress", _build)

    def _build_think_cal(req:Request) -> dict[str, typing.Any]:
      g = req._loop_guard_state
      g.sync(req.generated)
      d = g.cal_summary()
      if g.peak_pressure >= 0.25 and g.peak_tokens:
        try: d["peak_snippet"] = self.tok.decode(list(g.peak_tokens))[-140:]
        except Exception: pass
      return d

    def _trace_done(req:Request, meta:_ParallelReqMeta, now:float, *, media:bool=False) -> None:
      if not self.trace.has_subscribers: return
      def _build():
        pt = meta.pt if meta.pt is not None else now
        pf_st = meta.attach_t if meta.attach_t is not None and meta.attach_t < pt else meta.st
        new_in = len(req.ids) - req.cached_tokens
        n_out = len(req.generated)
        pp_s = round(new_in / max(pt - pf_st, 1e-9), 1) if new_in > 0 else 0.0
        tg_s = round(n_out / (now - pt), 1) if n_out > 1 and now > pt else 0.0
        mtp_pct = round(100.0 * req.draft_n_accepted / req.draft_n, 1) if req.draft_n > 0 else None
        return {
          "req_id": req.req_id, "slot": meta.slot, "media": media, "eff": req.log_eff,
          "in_tokens": len(req.ids), "cached_tokens": req.cached_tokens, "new_in": new_in,
          "cache_pct": round(100.0 * req.cached_tokens / max(len(req.ids), 1), 1), "cache_source": req.cache_source,
          "prep_ms": round(req.prep_ms, 1), "restore_ms": round(req.restore_ms, 1),
          "prompt_ms": round(req.prompt_ms, 1), "pp_tok_s": pp_s, "tg_tok_s": tg_s,
          "out_tokens": n_out, "draft_n": req.draft_n, "draft_n_accepted": req.draft_n_accepted, "mtp_pct": mtp_pct,
          "mtp_avg_depth": round(req.draft_n / req.draft_steps, 2) if req.draft_steps > 0 else None,
          "total_ms": round((now - meta.st) * 1e3, 1), "finish_reason": req.finish_reason,
          "disconnected": bool(req.disconnected()), "error": str(req.error) if req.error else None,
          **({"loop_triggers": req.loop_guard_triggers, "loop_max_level": req.loop_guard_max_level} if req.loop_guard_triggers > 0 else {}),
          **({"think_cal": _build_think_cal(req)} if getattr(req, "_loop_guard_state", None) is not None and getattr(req._loop_guard_state, "think_tokens", 0) >= 64 else {}),
          **_footer_stats(),
        }
      self.trace.emit_lazy("req_done", _build)

    def _trace_attached(req:Request, meta:_ParallelReqMeta) -> None:
      if meta.trace_attached or not self.trace.has_subscribers: return
      meta.trace_attached = True
      def _build():
        pm = adapter.runner.page_manager if hasattr(adapter, "runner") else None
        new_in = len(req.ids) - req.cached_tokens
        return {
          "req_id": req.req_id, "slot": meta.slot, "in_tokens": len(req.ids),
          "cached_tokens": req.cached_tokens, "new_in": new_in,
          "cache_pct": round(100.0 * req.cached_tokens / max(len(req.ids), 1), 1),
          "cache_source": req.cache_source, "prep_ms": round(req.prep_ms, 1), "restore_ms": round(req.restore_ms, 1),
          "mtp_ready": bool(getattr(req.state, "mtp_ready", False)) if req.state is not None else None,
          "active_slots": sorted(adapter.active.keys()) if hasattr(adapter, "active") else [],
          "kv_used_pages": pm.num_used_pages if pm is not None else None,
          "kv_total_pages": pm.num_pages if pm is not None else None,
          "prefix_diff": _prefix_diff_info(req, meta.slot),
        }
      self.trace.emit_lazy("req_attached", _build)

    def _sync_slot(req:Request, meta:_ParallelReqMeta, now:float) -> str:
      if req._live_managed:
        if req._attach_t is not None: meta.attach_t = req._attach_t
        return f"[slot {meta.slot}] " if meta.slot is not None else ""
      if req.state is not None and hasattr(req.state, "slot"):
        meta.slot = req.state.slot
        if req._attach_t is not None: meta.attach_t = req._attach_t
        elif meta.attach_t is None: meta.attach_t = now
      elif not req.done and meta.attach_t is not None:
        meta.slot = None
      return f"[slot {meta.slot}] " if meta.slot is not None else ("[paused] " if (not req.done and meta.attach_t is not None) else "")

    def _format_req_line(req:Request, meta:_ParallelReqMeta, now:float, done:bool=False) -> str:
      slot_s = _sync_slot(req, meta, now)
      cached = req.cached_tokens
      new_in = len(req.ids) - cached
      cache_s = _format_cache_hit(cached, len(req.ids), req.cache_source)
      head = f"{req.format_log_prefix()}{slot_s}in:{colored(f'{cached:5d}', 'yellow')} +{new_in:5d}{_log_sep()}{cache_s}{_log_sep()}"
      if not done and not req._live_managed and req.state is None and meta.attach_t is not None:
        return head + colored(f"paused (waiting for KV, out:{len(req.generated)})...", "yellow")
      if meta.pt is None and not done:
        if req._live_managed and req._attach_t is None:
          return head + colored("encoding image...", "yellow")
        pf_done = max(0, req.n - cached)
        pp_live = _window_rate(meta.pp_hist, now, pf_done) if pf_done > 0 else 0.0
        pp_part = f"pp:{pp_live:4.0f} tok/s{_log_sep()}" if pp_live > 0 else ""
        prog = f"prefilling {pf_done}/{new_in}..." if pf_done > 0 and new_in > 0 else "prefilling..."
        return head + pp_part + colored(prog, "yellow")
      pt = meta.pt if meta.pt is not None else now
      pf_st = meta.attach_t if meta.attach_t is not None and meta.attach_t < pt else meta.st
      pf_tok_s = new_in / max(pt - pf_st, 1e-9) if new_in > 0 else 0.0
      n = len(req.generated)
      gen_tok_s = (n / (now - pt) if n > 1 and now > pt else 0.0) if done else _window_tg(meta.tg_hist, now, n)
      total = f"tot:{now - meta.st:6.2f}s"
      finished = not req.disconnected() and req.error is None
      total_s = colored(total, "red") if (done and not finished) else (total if done else colored(total, "cyan"))
      return (head + f"pp:{pf_tok_s:4.0f} tok/s{_log_sep()}"
              f"tg:{gen_tok_s:4.0f} tok/s{_log_sep()}"
              f"{_format_mtp_acc(req.draft_n, req.draft_n_accepted, (req.draft_n / req.draft_steps if (done and req.draft_steps > 0) else (req.mtp_depth if req.mtp_depth > 0 else None)))}"
              f"out:{n:5d}{_log_sep()}{total_s}")

    def _record_pp(req:Request, meta:_ParallelReqMeta, now:float, pos:int) -> None:
      pf_done = max(0, pos - req.cached_tokens)
      if not meta.pp_hist:
        pf_st = meta.attach_t if meta.attach_t is not None and meta.attach_t <= now else now
        meta.pp_hist.append((pf_st, 0))
      if pf_done > meta.pp_hist[-1][1]: meta.pp_hist.append((now, pf_done))

    def _on_prefill_start(req:Request) -> None:
      if (meta := tracked.get(req)) is not None:
        now = time.perf_counter()
        _sync_slot(req, meta, now)
        _trace_attached(req, meta)
        _record_pp(req, meta, now, req.n)
        meta.last_live_t = now
        line = _format_req_line(req, meta, now, done=False)
        if meta.slot is not None and 0 <= meta.slot < self.n_slots: self._slot_busy[meta.slot] = True
        live.update(req, line)

    def _on_prefill_progress(req:Request, pos:int) -> None:
      if not live.tty and not self.trace.has_subscribers: return
      if (meta := tracked.get(req)) is not None:
        now = time.perf_counter()
        _record_pp(req, meta, now, pos)
        req.n = pos
        if live.tty and now - meta.last_live_t >= 0.25:
          meta.last_live_t = now
          live.update(req, _format_req_line(req, meta, now, done=False))
        _trace_progress(req, meta, now)

    auto_pace = (self.decode_burst is None and "SCHED_DECODE_BURST" not in os.environ
                 and "SCHED_DECODE_PREFILL_CHUNK" not in os.environ)
    sched = Scheduler(adapter, prefill_chunk=pf_chunk, is_end=self.tok.is_end, prefill_zero=True,
                      decode_burst=dec_burst, decode_prefill_chunk=dec_pf_chunk,
                      external_waiting=lambda: not self.waiting.empty(),
                      on_prefill_start=_on_prefill_start, on_prefill_progress=_on_prefill_progress,
                      adaptive_pacing=auto_pace)

    def _enqueue(req:Request) -> None:
      if req.disconnected():
        live.emit(req.format_log_prefix() + f"{colored('cancelled while queued', 'red')}\n")
        self.trace.emit("req_cancelled", req_id=req.req_id, stage="queue")
        req.out.put(None)
        return
      if req.image_specs:
        media_queue.append(req)
        return
      meta = _ParallelReqMeta(st=time.perf_counter(), stop_dec=self.tok.stream_decoder() if req.stop else None,
                              max_stop=max((len(s) for s in req.stop), default=0))
      tracked[req] = meta
      sched.submit(req)

    def _prune_media_queue() -> None:
      if not media_queue: return
      kept: list[Request] = []
      for r in media_queue:
        if r.disconnected():
          live.emit(r.format_log_prefix() + f"{colored('cancelled while queued', 'red')}\n")
          self.trace.emit("req_cancelled", req_id=r.req_id, stage="media_queue")
          r.out.put(None)
        else:
          kept.append(r)
      media_queue[:] = kept

    def _can_run_media_now() -> bool:
      if not media_queue: return False
      if hasattr(adapter, "can_run_media_on_slot0"):
        return bool(adapter.can_run_media_on_slot0(media_queue[0].ids))
      return bool(sched.idle)

    active_media: _ActiveMedia|None = None

    def _trace_snapshot() -> dict[str, typing.Any]:
      now = time.perf_counter()
      def _req_snap(r:Request, slot:int|None, st:float, media:bool=False) -> dict[str, typing.Any]:
        d: dict[str, typing.Any] = {"req_id": r.req_id, "slot": slot, "eff": r.log_eff, "in": len(r.ids),
                                    "cached": r.cached_tokens, "cache_source": r.cache_source, "n": r.n,
                                    "out": len(r.generated), "elapsed_s": round(now - st, 2)}
        if media: d["media"] = True
        for k in ("session_id", "tools_count", "n_messages", "sys_prefix_len", "last_msg"):
          if (v := r.trace_meta.get(k)) not in (None, ""): d[k] = v
        return d
      reqs_snap = [_req_snap(r, m.slot, m.st) for r, m in list(tracked.items())]
      if active_media is not None:
        reqs_snap.append(_req_snap(active_media.req, 0, active_media.meta.st, media=True))
      return {"active_requests": reqs_snap, "media_queued": len(media_queue), **_footer_stats()}
    self.trace.snapshot_fn = _trace_snapshot

    def _inv_slot0_bt(slot0:typing.Any) -> None:
      if (inv := getattr(getattr(slot0, "_sync_slot_bt_fn", None), "invalidate", None)) is not None: inv()

    def _media_restore_1d(am:_ActiveMedia) -> None:
      s0 = am.slot0
      if s0 is not None and (am.mrope_active or getattr(s0, "_mrope_dirty", False)):
        if getattr(s0, "_set_mrope_fn", None) is not None: s0._set_mrope_fn(None, 0)
        s0._mrope_dirty = False
      am.mrope_active = False
      am.mrope_hi = 0
      if s0 is not None: _inv_slot0_bt(s0)

    def _media_apply_mrope(am:_ActiveMedia, window:int) -> None:
      s0 = am.slot0
      if s0 is None: return
      if am.spans and getattr(s0, "_set_mrope_fn", None) is not None:
        cur_pos = len(am.req.ids) + len(am.req.generated)
        if not (am.mrope_active and cur_pos + 16 < am.mrope_hi):
          patch_fn = getattr(s0._set_mrope_fn, "patch_slice", None)
          if patch_fn is not None:
            _, hi = patch_fn(max(0, cur_pos - 4), cur_pos + window, am.spans)
            am.mrope_hi = hi
          else:
            s0._set_mrope_fn(am.spans, cur_pos + window)
            am.mrope_hi = cur_pos + window
          s0._mrope_dirty = True
          am.mrope_active = True
      _inv_slot0_bt(s0)

    def _finish_media(am:_ActiveMedia) -> None:
      try: am.gen.close()
      except Exception: pass
      _media_restore_1d(am)
      if isinstance(adapter, RunnerAdapter) and isinstance(am.slot0, LLMRunner):
        adapter._slot_mtp_pos[0] = len(am.slot0._cached_tokens)
      if am.reserved_slot0:
        adapter.active.pop(0, None)
        if 0 not in adapter.free_slots: adapter.free_slots.append(0)
      self._slot_busy[0] = False
      am.req.done = True
      now = time.perf_counter()
      live.finish(am.req, _format_req_line(am.req, am.meta, now, done=True))
      _trace_done(am.req, am.meta, now, media=True)
      am.req.out.put(None)

    def _start_media(req:Request) -> _ActiveMedia|None:
      if req.disconnected():
        live.emit(req.format_log_prefix() + f"{colored('cancelled while queued', 'red')}\n")
        self.trace.emit("req_cancelled", req_id=req.req_id, stage="media_queue")
        req.out.put(None)
        return None
      gen_runner = self.model.runner if isinstance(self.model, RunnerAdapter) else self.model
      slot0 = gen_runner.slot_runners[0] if isinstance(gen_runner, LLMRunner) else gen_runner
      reserved = False
      if isinstance(adapter, RunnerAdapter) and 0 in adapter.free_slots:
        adapter.free_slots.remove(0)
        adapter.active[0] = req
        reserved = True
      self._slot_busy[0] = True
      req._live_managed = True
      now = time.perf_counter()
      meta = _ParallelReqMeta(st=now, slot=0, last_live_t=now)
      live.update(req, _format_req_line(req, meta, now, done=False))
      gen = self.generate(req)
      am = _ActiveMedia(req=req, meta=meta, gen=gen, slot0=slot0, reserved_slot0=reserved)
      prev_n = len(req.generated)
      try:
        tok0 = next(gen)
      except StopIteration:
        meta.pt = time.perf_counter()
        _finish_media(am)
        return None
      except Exception as e:
        traceback.print_exc()
        req.error = e
        meta.pt = time.perf_counter()
        _finish_media(am)
        return None
      t1 = time.perf_counter()
      if req._attach_t is not None: meta.attach_t = req._attach_t
      meta.pt = t1
      am.spans = list(req._media_mrope_spans)
      am.mrope_active = bool(getattr(slot0, "_mrope_dirty", False))
      am.mrope_hi = len(req.ids) + 256 if am.mrope_active else 0
      if len(req.generated) == prev_n: req.generated.append(tok0)
      meta.tg_hist.append((t1, len(req.generated)))
      req.out.put(tok0)
      _trace_attached(req, meta)
      self.trace.emit_lazy("prefill_done", lambda: {
        "req_id": req.req_id, "slot": 0, "media": True, "cached_tokens": req.cached_tokens,
        "new_in": len(req.ids) - req.cached_tokens, "prompt_ms": round(req.prompt_ms, 1),
      })
      if not sched.idle: _media_restore_1d(am)
      meta.last_live_t = t1
      live.update(req, _format_req_line(req, meta, t1, done=False))
      return am

    def _trace_loop_guard(req:Request, meta:_ParallelReqMeta) -> None:
      if req.loop_guard_level != meta.last_lg_level:
        meta.last_lg_level = req.loop_guard_level
        def _lg_ev(r=req, m=meta):
          snip = ""
          if r.loop_guard_hit_tokens:
            try: snip = self.tok.decode(list(r.loop_guard_hit_tokens))[-120:]
            except Exception: snip = ""
          g = getattr(r, "_loop_guard_state", None)
          d = {"req_id": r.req_id, "slot": m.slot, "level": r.loop_guard_level,
               "pp": r.loop_guard_pp, "rp": r.loop_guard_rp, "reason": r.loop_guard_reason,
               "pressure": round(g.pressure, 3) if g is not None else 0.0,
               "vel_128": round(g.vel_128, 1) if g is not None else 100.0,
               "think_toks": g.think_tokens if g is not None else 0,
               "out_tokens": len(r.generated), "triggers": r.loop_guard_triggers}
          if snip: d["snippet"] = snip
          return d
        self.trace.emit_lazy("loop_guard", _lg_ev)
      if req.loop_guard_mode == "shadow" and req.loop_guard_shadow_zone != meta.last_lg_shadow_zone:
        meta.last_lg_shadow_zone = req.loop_guard_shadow_zone
        def _lgs_ev(r=req, m=meta):
          g = getattr(r, "_loop_guard_state", None)
          w_pp, w_rp = g.shadow_would_penalties() if g is not None else (0.0, 1.0)
          snip = ""
          if g is not None and g.buf:
            try: snip = self.tok.decode(list(g.buf[-48:]))[-140:]
            except Exception: snip = ""
          d = {"req_id": r.req_id, "slot": m.slot, "zone": r.loop_guard_shadow_zone,
               "think_toks": g.think_tokens if g is not None else 0,
               "pressure": round(g.pressure, 3) if g is not None else 0.0,
               "nov4_128": round(g.nov4_128, 1) if g is not None else 100.0,
               "nov4_384": round(g.nov4_384, 1) if g is not None else 100.0,
               "vel_128": round(g.vel_128, 1) if g is not None else 100.0,
               "zlib_256": round(g.zlib_256, 1) if g is not None else 100.0,
               "would_pp": w_pp, "would_rp": w_rp, "out_tokens": len(r.generated)}
          if snip: d["snippet"] = snip
          return d
        self.trace.emit_lazy("loop_shadow", _lgs_ev)

    def _step_media_burst(am:_ActiveMedia, max_toks:int, max_s:float, restore_after:bool) -> _ActiveMedia|None:
      if am.req.disconnected():
        _finish_media(am)
        return None
      _media_apply_mrope(am, window=64 if restore_after else 512)
      burst_st = time.perf_counter()
      produced = 0
      while produced < max_toks:
        if isinstance(adapter, RunnerAdapter) and (pm_m := adapter.runner.page_manager) is not None:
          end_need = min(len(am.req.ids) + len(am.req.generated) + adapter.decode_page_lookahead + 1, adapter.max_context)
          if pm_m.logical_pages_for_tokens(end_need) > len(pm_m.get_block_table(0)) + pm_m.num_free_pages:
            _media_restore_1d(am)
            pre_m = adapter.ensure_slot0_media_capacity(end_need, [*sched.decoding, *sched.filling])
            for pr in pre_m:
              if pr in sched.decoding: sched.decoding.remove(pr)
              if pr in sched.filling: sched.filling.remove(pr)
              sched.pending.appendleft(pr)
            _media_apply_mrope(am, window=64 if restore_after else 512)
        prev_n = len(am.req.generated)
        try:
          tok = next(am.gen)
        except StopIteration:
          _finish_media(am)
          return None
        except Exception as e:
          traceback.print_exc()
          am.req.error = e
          _finish_media(am)
          return None
        if len(am.req.generated) == prev_n: am.req.generated.append(tok)
        am.req.out.put(tok)
        produced += 1
        now = time.perf_counter()
        if not am.meta.tg_hist or len(am.req.generated) > am.meta.tg_hist[-1][1]:
          am.meta.tg_hist.append((now, len(am.req.generated)))
        if am.req.disconnected():
          _finish_media(am)
          return None
        if now - burst_st >= max_s: break
      now = time.perf_counter()
      if restore_after: _media_restore_1d(am)
      if live.tty and now - am.meta.last_live_t >= 0.25:
        am.meta.last_live_t = now
        live.update(am.req, _format_req_line(am.req, am.meta, now, done=False))
      _trace_loop_guard(am.req, am.meta)
      _trace_progress(am.req, am.meta, now)
      return am

    def _check_tracked() -> None:
      now = time.perf_counter()
      busy = set()
      stopped_any = False
      for req, meta in list(tracked.items()):
        _sync_slot(req, meta, now)
        just_prefilled = False
        if meta.pt is None and not req.done and meta.attach_t is not None:
          _record_pp(req, meta, now, req.n)
        if meta.slot is not None: _trace_attached(req, meta)
        if meta.pt is None and (req.generated or req.done):
          meta.pt = now
          pf_st = meta.attach_t if meta.attach_t is not None and meta.attach_t < now else meta.st
          req.prompt_ms = (now - pf_st) * 1e3
          if req.generated: meta.tg_hist.append((now, len(req.generated)))
          just_prefilled = True
          self.trace.emit_lazy("prefill_done", lambda r=req, m=meta: {
            "req_id": r.req_id, "slot": m.slot, "cached_tokens": r.cached_tokens,
            "new_in": len(r.ids) - r.cached_tokens, "prompt_ms": round(r.prompt_ms, 1),
            "pp_tok_s": round((len(r.ids) - r.cached_tokens) / max(r.prompt_ms / 1e3, 1e-9), 1) if len(r.ids) > r.cached_tokens else 0.0,
          })
        if req.generated:
          req.predicted_n = len(req.generated)
          if meta.pt is not None:
            req.predicted_ms = (now - meta.pt) * 1e3
            if not meta.tg_hist or req.predicted_n > meta.tg_hist[-1][1]:
              meta.tg_hist.append((now, req.predicted_n))
        _trace_loop_guard(req, meta)
        if not req.done and meta.slot is not None: busy.add(meta.slot)
        if not req.done and meta.stop_dec is not None and len(req.generated) > meta.stop_checked:
          for tid in req.generated[meta.stop_checked:]:
            meta.stop_tail += meta.stop_dec(tid)
            if any(s in meta.stop_tail for s in req.stop):
              sched._finish(req, keep=True, reason="stop")
              stopped_any = True
              break
            if len(meta.stop_tail) > meta.max_stop: meta.stop_tail = meta.stop_tail[-meta.max_stop:]
          meta.stop_checked = len(req.generated)
        if req.done:
          tracked.pop(req, None)
          live.finish(req, _format_req_line(req, meta, now, done=True))
          _trace_done(req, meta, now, media=False)
          if req.error is not None: traceback.print_exception(type(req.error), req.error, req.error.__traceback__)
        else:
          if live.tty and (meta.slot is not None or meta.attach_t is not None) and (just_prefilled or now - meta.last_live_t >= 0.25):
            meta.last_live_t = now
            live.update(req, _format_req_line(req, meta, now, done=False))
          if meta.slot is not None or meta.attach_t is not None:
            _trace_progress(req, meta, now)
      if active_media is not None: busy.add(0)
      for i in range(self.n_slots): self._slot_busy[i] = i in busy
      if stopped_any:
        sched.pending = [r for r in sched.pending if not r.done]
        sched.filling = [r for r in sched.filling if not r.done]
        sched.decoding = [r for r in sched.decoding if not r.done]

    try:
      while not shutting_down:
        if sched.idle and active_media is None and not media_queue:
          item = self.waiting.get()
          if item is None: break
          _enqueue(item)
        while True:
          try: item = self.waiting.get_nowait()
          except queue.Empty: break
          if item is None:
            shutting_down = True
            break
          _enqueue(item)
        if shutting_down: break
        _prune_media_queue()
        if active_media is None and _can_run_media_now():
          active_media = _start_media(media_queue.pop(0))
          if shutting_down: break
          if active_media is not None and sched.idle: continue
        if active_media is not None:
          if not sched.idle:
            if active_media.mrope_active: _media_restore_1d(active_media)
            txt_st = time.perf_counter()
            while not sched.idle and not shutting_down:
              for req, meta in tracked.items():
                if req.state is not None:
                  if req._attach_t is not None: meta.attach_t = req._attach_t
                  elif meta.attach_t is None: meta.attach_t = time.perf_counter()
              changed = sched.step()
              _check_tracked()
              if not changed or time.perf_counter() - txt_st >= 0.25 or not self.waiting.empty(): break
            active_media = _step_media_burst(active_media, max_toks=16, max_s=0.25, restore_after=True)
          else:
            active_media = _step_media_burst(active_media, max_toks=32, max_s=0.25, restore_after=False)
          continue
        for req, meta in tracked.items():
          if req.state is not None:
            if req._attach_t is not None: meta.attach_t = req._attach_t
            elif meta.attach_t is None: meta.attach_t = time.perf_counter()
        changed = sched.step()
        _check_tracked()
        if not changed and (not sched.idle or media_queue): time.sleep(0.001)
    except KeyboardInterrupt:
      pass
    finally:
      if active_media is not None:
        _finish_media(active_media)
        active_media = None
      live.clear_all()
      for req in list(tracked):
        sched._finish(req, keep=False)
        tracked.pop(req, None)
      for req in media_queue:
        req.out.put(None)
      if getattr(adapter, "disk_store", None) is not None:
        adapter.disk_store.close()
      self.trace.close()

  def shutdown(self):
    # a request queued after the sentinel is never picked up, so its handler thread waits forever. fine since handlers are daemon threads
    super().shutdown()
    self.waiting.put(None)
    self.trace.close()

  def generate(self, req:Request):
    n, finished = 0, False
    adapter = self._adapter if self._adapter is not None else (self.model if isinstance(self.model, RunnerAdapter) else None)
    gen_model = self.model.runner if isinstance(self.model, RunnerAdapter) else self.model
    restore_t0 = time.perf_counter()
    images = None
    media_spans: tuple = ()
    if req.image_specs:
      assert self.mmproj is not None
      m_merge = self.mmproj.cfg.spatial_merge_size
      media_spans = tuple((off, gh // m_merge, gw // m_merge, sha) for off, _, gh, gw, sha in req.image_specs)
      if adapter is not None and isinstance(gen_model, LLMRunner):
        cache_start_pos, cache_src = adapter.prepare_slot0_for_media(req.ids, media_spans)
      else:
        cache_start_pos = (gen_model.get_start_pos(req.ids, media_spans=media_spans)
                           if isinstance(gen_model, LLMRunner) else gen_model.get_start_pos(req.ids))
        cache_src = "VRAM" if cache_start_pos > 0 else "miss"
      images = []
      for (off, patches, gh, gw, sha), (_, ny, nx, _) in zip(req.image_specs, media_spans):
        if off + ny * nx <= cache_start_pos:
          emb = None
        else:
          emb, ny, nx = self.mmproj.encode_preprocessed(patches, gh, gw, sha=sha)
        images.append((off, emb, ny, nx, sha))
    else:
      cache_start_pos = gen_model.get_start_pos(req.ids)
      cache_src = "VRAM" if cache_start_pos > 0 else "miss"
    req.restore_ms += (time.perf_counter() - restore_t0) * 1e3
    req.cached_tokens = cache_start_pos
    req.cache_source = cache_src
    if images is not None: req._media_mrope_spans = [(off, ny, nx) for off, _, ny, nx, _ in images]
    cache_s = _format_cache_hit(cache_start_pos, len(req.ids), req.cache_source)
    slot_s = "[slot 0] " if self.n_slots > 1 else ""
    if not req._live_managed:
      stderr_log(req.format_log_prefix() + f"{slot_s}in:{colored(f'{cache_start_pos:5d}', 'yellow')} +{len(req.ids)-cache_start_pos:5d}"
                 f"{_log_sep()}{cache_s}{_log_sep()}")
    prompt_tokens = len(req.ids)
    stop_dec = self.tok.stream_decoder() if req.stop else None
    stop_tail, max_stop = "", max((len(s) for s in req.stop), default=0)
    st = pt = time.perf_counter()
    req._attach_t = st
    # If this multimodal request has an uncached pure-text system prompt before the first image,
    # prefill & checkpoint/pin that system prefix FIRST so future text and image sessions reuse it!
    if images is not None and isinstance(gen_model, LLMRunner):
      first_img_off = min(off for off, *_ in images)
      pref_end = req.system_prefix_len if (0 < req.system_prefix_len <= first_img_off) else 0
      if pref_end == 0 and first_img_off - cache_start_pos >= 256:
        pref_end = first_img_off
      if pref_end > cache_start_pos:
        if adapter is not None:
          adapter.prefill_slot0_text_prefix(req.ids, cache_start_pos, pref_end, temperature=req.temperature)
        else:
          if gen_model._mrope_dirty:
            if gen_model._set_mrope_fn is not None: gen_model._set_mrope_fn(None, pref_end)
            gen_model._mrope_dirty = False
          gen_model.prefill_range(req.ids, cache_start_pos, pref_end, temperature=req.temperature)
          gen_model._cached_tokens = list(req.ids[:pref_end])
          gen_model._cached_media = ()
          if gen_model.recurrent: gen_model._save_checkpoint(gen_model._cached_tokens, ())
    _srs = getattr(gen_model, "_slot_runners", None)
    stats_src = _srs[0] if (isinstance(_srs, list) and _srs) else gen_model
    def _sync_mtp_stats():
      ms = getattr(stats_src, "mtp_stats", None)
      if isinstance(ms, dict) and ms.get("drafts", 0) > 0:
        req.draft_n, req.draft_n_accepted, req.draft_steps = int(ms["drafts"]), int(ms.get("accepted", 0)), int(ms.get("steps", 0))
        if ms.get("last_depth"): req.mtp_depth = int(ms["last_depth"])
      lg = getattr(stats_src, "_last_loop_guard", None)
      if isinstance(lg, _LoopGuard):
        req._loop_guard_state = lg
        req.loop_guard_level = lg.level
        req.loop_guard_triggers = lg.triggers
        req.loop_guard_max_level = lg.max_level
        req.loop_guard_pp, req.loop_guard_rp = lg.pressure_penalties()
        req.loop_guard_reason = lg.last_reason
        req.loop_guard_hit_tokens = lg.last_hit_tokens
        req.loop_guard_shadow_zone = lg.shadow_zone
    gen_kwargs: dict[str, typing.Any] = {"temperature": req.temperature, "top_k": req.top_k, "top_p": req.top_p,
                                         "min_p": req.min_p, "presence_penalty": req.presence_penalty,
                                         "repetition_penalty": req.repetition_penalty, "loop_guard": req.loop_guard_mode,
                                         "cancelled": req.disconnected}
    if req.loop_guard:
      gen_kwargs.update({"think_start_id": req.think_start_id, "think_end_id": req.think_end_id, "start_in_think": req.start_in_think})
    if images is not None: gen_kwargs["images"] = images
    try:
      for next_id in gen_model.generate(list(req.ids), **gen_kwargs):
        if n == 0:
          pt = time.perf_counter()
          req.prompt_ms = (pt - st) * 1e3
          if not req._live_managed:
            stderr_log(f"pp:{(prompt_tokens-cache_start_pos)/max(pt-st, 1e-9):4.0f} tok/s{_log_sep()}")
        if req.max_tokens == 0:
          req.finish_reason = "length"
          break
        if self.tok.is_end(next_id): break
        if req.disconnected(): return
        if req._live_managed:
          req.generated.append(next_id)
          _sync_mtp_stats()
        yield next_id
        n += 1
        req.predicted_n = n
        req.predicted_ms = (time.perf_counter() - pt) * 1e3
        if stop_dec is not None:
          stop_tail += stop_dec(next_id)
          if any(s in stop_tail for s in req.stop): break
          if len(stop_tail) > max_stop: stop_tail = stop_tail[-max_stop:]
        if req.max_tokens is not None and n >= req.max_tokens:
          req.finish_reason = "length"
          break
      else:
        if prompt_tokens + n == gen_model.max_context or (isinstance(gen_model, LLMRunner) and prompt_tokens + n >= gen_model.max_context):
          req.finish_reason = "length"
      finished = not req.disconnected()
    finally:
      et = time.perf_counter()
      if req.prompt_ms == 0.0: req.prompt_ms = (et - st) * 1e3
      req.predicted_n = n
      req.predicted_ms = (et - pt) * 1e3 if n > 0 else 0.0
      _sync_mtp_stats()
      total = f"tot:{et-st:6.2f}s"
      if not req._live_managed:
        stderr_log(f"tg:{n/(et-pt) if n > 1 else 0:4.0f} tok/s{_log_sep()}"
                   f"{_format_mtp_acc(req.draft_n, req.draft_n_accepted, (req.draft_n / req.draft_steps if req.draft_steps > 0 else (req.mtp_depth if req.mtp_depth > 0 else None)))}"
                   f"out:{n:5d}{_log_sep()}{colored(total, 'red') if not finished else total}\n")
