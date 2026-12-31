import unittest, threading, time, json, socket, re
from unittest.mock import Mock, patch
from tinygrad.llm.model import Transformer, TransformerConfig
from tinygrad.llm.serve import Request, StreamRouter, disconnected, parse_tool_call, DSML

TEST_CONFIG = TransformerConfig(num_blocks=1, dim=64, hidden_dim=128, n_heads=2, n_kv_heads=2,
                           norm_eps=1e-5, vocab_size=100, head_dim=32, rope_theta=10000.0, rope_dim=32, v_head_dim=32, max_context=32)

class TestParseToolCall(unittest.TestCase):
  def test_argument_newlines(self):
    for value in ("", "text", " text ", "\n", "\nfirst\nsecond\n\n", "\r\nfirst\r\nsecond\r\n\r\n"):
      for newline in ("\n", "\r\n"):
        self.assertEqual(parse_tool_call(f"write<arg_key>content</arg_key><arg_value>{newline}{value}{newline}</arg_value>"),
                         ("write", {"content":value}))
        self.assertEqual(parse_tool_call(f"<function=write><parameter=content>{newline}{value}{newline}</parameter></function>"),
                         ("write", {"content":value}))

  def test_json_arguments(self):
    for value in ('"text"', '42', 'true', 'null', '[1, "two"]', '{"nested":{"ok":true}}'):
      for call in (f"read<arg_key>value</arg_key><arg_value>{value}</arg_value>",
                   f"<function=read><parameter=value>{value}</parameter></function>"):
        self.assertEqual(parse_tool_call(call), ("read", {"value":json.loads(value)}))

  def test_glm_multiple_arguments(self):
    for separator in ("", "\n"):
      call = separator.join(("write", "<arg_key>path</arg_key>", "<arg_value>out.txt</arg_value>",
                             "<arg_key>content</arg_key>", "<arg_value>\nhello\n</arg_value>"))
      self.assertEqual(parse_tool_call(call), ("write", {"path":"out.txt", "content":"hello"}))

  def test_glm_no_arguments(self):
    self.assertEqual(parse_tool_call("tools.ping-v1"), ("tools.ping-v1", {}))

  def test_invalid_glm_call(self):
    for call in ("not a call", "read<arg_key>path</arg_key>", "read<arg_key>path</arg_key><arg_value>unfinished",
                 "read<arg_key>path</arg_key><arg_value>a</arg_value>trailing junk"):
      self.assertIsNone(parse_tool_call(call))

  def test_invalid_dsml_call(self):
    # a parameter cut off by the end of generation must not turn into a call without it
    param = f'<{DSML}parameter name="path" string="true">a</{DSML}parameter>'
    for args in (f'<{DSML}parameter name="path" string="true">REA', f'{param}\n<{DSML}parameter name="n" str', f'{param}trailing junk'):
      self.assertIsNone(parse_tool_call(f'name="read">\n{args}'))

class TestDisconnected(unittest.TestCase):
  def setUp(self):
    self.client, self.server = socket.socketpair()
    self.addCleanup(self.client.close)
    self.addCleanup(self.server.close)

  def test_idle(self):
    self.assertFalse(disconnected(self.server))

  def test_client_closed(self):
    self.client.close()
    self.assertTrue(disconnected(self.server))

  def test_server_closed(self):
    self.server.close()
    self.assertTrue(disconnected(self.server))

  def test_peeks(self):
    self.client.send(b"a")
    self.assertFalse(disconnected(self.server))
    self.assertEqual(self.server.recv(1, socket.MSG_DONTWAIT), b"a")

class TestLLMServer(unittest.TestCase):
  """Integration tests using the real OpenAI client."""

  @classmethod
  def setUpClass(cls):
    cls.mock_tok = Mock()
    cls.mock_tok.encode = Mock(return_value=[200, 201, 202])
    cls.mock_tok.decode = Mock(return_value="Hello")
    cls.mock_tok.stream_decoder = Mock(return_value=lambda tid=None: "Hello" if tid is not None else "")
    cls.mock_tok._special_tokens = {}
    cls.mock_tok.preset = "llama3"
    cls.mock_tok.bos_id = 1
    cls.mock_tok.eos_id = 999
    cls.mock_tok.eot_id = None
    cls.mock_tok.is_end = Mock(side_effect=lambda tid: tid in (999,))

    cls.mock_model = Mock()
    cls.mock_model.max_context = 4
    cls.mock_model.generate = Mock(side_effect=lambda ids, **kwargs: iter([300, 301, 999]))
    cls.mock_model.get_start_pos = Mock(return_value=0)

    from tinygrad.llm.cli import FallbackTemplate
    from tinygrad.llm.serve import LLMServer

    cls.server = LLMServer(('127.0.0.1', 0), cls.mock_model, "test-model", cls.mock_tok, FallbackTemplate(cls.mock_tok))
    cls.port = cls.server.server_address[1]
    cls.server_thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
    cls.server_thread.start()
    time.sleep(0.1)

    from openai import OpenAI
    cls.client = OpenAI(base_url=f"http://127.0.0.1:{cls.port}/v1", api_key="test")

  @classmethod
  def tearDownClass(cls):
    cls.server.shutdown()
    cls.server.server_close()

  def test_chat_completion_stream(self):
    stream = self.client.chat.completions.create(
      model="test",
      messages=[{"role": "user", "content": "Hello"}],
      stream=True
    )

    chunks = list(stream)
    self.assertGreater(len(chunks), 0)
    self.assertEqual(chunks[0].choices[0].delta.role, "assistant")
    self.assertEqual(chunks[-1].choices[0].finish_reason, "stop")

  def test_openai_response_structure(self):
    stream = self.client.chat.completions.create(
      model="test-model",
      messages=[{"role": "user", "content": "Test"}],
      stream=True
    )

    for chunk in stream:
      self.assertTrue(chunk.id.startswith("chatcmpl-"))
      self.assertEqual(chunk.object, "chat.completion.chunk")
      self.assertIsNotNone(chunk.choices)
      self.assertIsNotNone(chunk.created)
      self.assertIsInstance(chunk.created, int)
      self.assertEqual(chunk.model, "test-model")

  def test_stream_with_usage(self):
    def generate(ids, **kwargs):
      for token in (300, 301, 999):
        ids.append(token)
        yield token
    with patch.object(self.mock_model, "generate", side_effect=generate), patch.object(self.mock_model, "get_start_pos", return_value=2):
      chunks = list(self.client.chat.completions.create(
        model="test", messages=[{"role": "user", "content": "Hello"}], stream=True, stream_options={"include_usage": True}))
    last_chunk = chunks[-1]
    self.assertEqual(last_chunk.usage.prompt_tokens, 3)
    self.assertEqual(last_chunk.usage.completion_tokens, 2)
    self.assertEqual(last_chunk.usage.total_tokens, 5)
    self.assertEqual(last_chunk.usage.prompt_tokens_details.cached_tokens, 2)

  def test_stream_with_continuous_usage(self):
    with patch.object(self.mock_model, "generate", side_effect=lambda ids, **kwargs: iter([300, 301, 999])):
      chunks = list(self.client.chat.completions.create(model="test", messages=[{"role": "user", "content": "Hello"}],
                                                        stream=True, stream_options={"include_usage": True, "continuous_usage_stats": True}))
    self.assertTrue(all(c.usage is not None for c in chunks))
    self.assertEqual([c.usage.completion_tokens for c in chunks], [0, 1, 2, 2, 2])

  def test_multi_turn_conversation(self):
    stream = self.client.chat.completions.create(
      model="test",
      messages=[
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi!"},
        {"role": "user", "content": "How are you?"}
      ],
      stream=True
    )

    chunks = list(stream)
    self.assertGreater(len(chunks), 0)
    self.assertEqual(chunks[-1].choices[0].finish_reason, "stop")

  def test_text_parts_with_string_template(self):
    import jinja2
    # Qwen3's template concatenates content with strings, so a content array raises TypeError without normalization.
    template = jinja2.Template("{% for m in messages %}{{ '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' }}{% endfor %}")
    with patch.object(self.server, "template", template), patch.object(self.mock_tok, "encode", side_effect=lambda text: [200, 201, 202]):
      response = self.client.chat.completions.create(model="test", messages=[
        {"role":"user", "content":[{"type":"text", "text":"Hello"}, {"type":"text", "text":" world"}]},
        {"role":"assistant", "content":None, "tool_calls":[
          {"id":"call_1", "type":"function", "function":{"name":"read", "arguments":"{}"}}]},
        {"role":"tool", "tool_call_id":"call_1", "content":"result"},
      ], stream=True)
      self.assertEqual(list(response)[-1].choices[0].finish_reason, "stop")
      self.mock_tok.encode.assert_called_with('<|im_start|>user\nHello world<|im_end|>\n'
                                              '<|im_start|>assistant\n<|im_end|>\n<|im_start|>tool\nresult<|im_end|>\n')

  def test_content_is_streamed(self):
    stream = self.client.chat.completions.create(
      model="test",
      messages=[{"role": "user", "content": "Hello"}],
      stream=True
    )

    contents = []
    for chunk in stream:
      if chunk.choices and chunk.choices[0].delta.content:
        contents.append(chunk.choices[0].delta.content)

    self.assertGreater(len(contents), 0)

  def test_interrupted_stream_logs_tokens(self):
    gate, client_disconnected, interrupted = threading.Event(), threading.Event(), threading.Event()
    def slow_generate(ids, **kwargs):
      yield 300
      gate.wait(2)
      yield 301
    def log(s):
      if "tot:" in s: interrupted.set()
    with patch.object(self.mock_model, "generate", side_effect=slow_generate), \
         patch("tinygrad.llm.serve.stderr_log", side_effect=log) as log_mock, \
         patch("tinygrad.llm.serve.colored", side_effect=lambda text, color: text) as color:
      req = Request([200, 201, 202], client_disconnected.is_set)
      stream = self.server.RequestHandlerClass.run_model(Mock(server=self.server), req, "test")
      next(stream)
      next(stream)
      client_disconnected.set()
      gate.set()
      self.assertTrue(interrupted.wait(2))
    interrupt = log_mock.call_args.args[0]
    self.assertFalse(interrupt.startswith("\n"))
    self.assertTrue(interrupt.endswith("\n"))
    self.assertIn("tg:", interrupt)
    self.assertIn("out:    1", interrupt)
    self.assertTrue(any(args[0].startswith("tot:") and args[1] == "red" for args, _ in color.call_args_list))

  def test_stream_disconnect_closes_source(self):
    from tinygrad.llm.serve import Handler
    source, handler = Mock(), Mock()
    source.__iter__ = Mock(return_value=iter([{}]))
    handler.wfile.write.side_effect = BrokenPipeError
    Handler.stream_json(handler, source)
    source.close.assert_called_once()

  def test_non_streaming(self):
    with patch.object(self.mock_model, "get_start_pos", return_value=2):
      resp = self.client.chat.completions.create(
        model="test-model",
        messages=[{"role": "user", "content": "Hello"}],
        stream=False
      )

    self.assertTrue(resp.id.startswith("chatcmpl-"))
    self.assertEqual(resp.object, "chat.completion")
    self.assertEqual(resp.model, "test-model")
    self.assertIsNotNone(resp.created)
    self.assertEqual(len(resp.choices), 1)
    self.assertEqual(resp.choices[0].message.role, "assistant")
    self.assertIsNotNone(resp.choices[0].message.content)
    self.assertEqual(resp.choices[0].finish_reason, "stop")
    self.assertIsNotNone(resp.usage)
    self.assertIsNotNone(resp.usage.prompt_tokens)
    self.assertIsNotNone(resp.usage.completion_tokens)
    self.assertEqual(resp.usage.prompt_tokens_details.cached_tokens, 2)

  def test_context_length_error(self):
    from openai import BadRequestError
    self.mock_tok.encode.return_value = [200, 201, 202, 203]
    try:
      with self.assertRaises(BadRequestError) as err:
        self.client.chat.completions.create(model="test-model", messages=[{"role":"user", "content":"too long"}])
      self.assertEqual(err.exception.code, "context_length_exceeded")
    finally:
      self.mock_tok.encode.return_value = [200, 201, 202]

  def test_max_tokens_streaming(self):
    self.mock_model.generate = Mock(side_effect=lambda ids, **kwargs: iter([300, 301, 302, 303, 999]))
    stream = self.client.chat.completions.create(
      model="test", messages=[{"role": "user", "content": "Hello"}], stream=True, max_tokens=2
    )
    chunks = list(stream)
    content_chunks = [c for c in chunks if c.choices and c.choices[0].delta.content]
    self.assertEqual(len(content_chunks), 2)
    self.assertEqual(chunks[-1].choices[0].finish_reason, "length")

  def test_max_tokens_non_streaming(self):
    self.mock_model.generate = Mock(side_effect=lambda ids, **kwargs: iter([300, 301, 302, 303, 999]))
    resp = self.client.chat.completions.create(
      model="test", messages=[{"role": "user", "content": "Hello"}], stream=False, max_tokens=2
    )
    self.assertEqual(resp.choices[0].finish_reason, "length")
    self.assertEqual(resp.usage.completion_tokens, 2)

  def test_models_endpoint(self):
    import requests as req
    resp = req.get(f"http://127.0.0.1:{self.port}/v1/models")
    self.assertEqual(resp.status_code, 200)
    data = resp.json()
    self.assertEqual(data["object"], "list")
    self.assertEqual(len(data["data"]), 1)
    self.assertEqual(data["data"][0]["id"], "test-model")
    self.assertEqual(data["data"][0]["object"], "model")

  def test_concurrent_requests(self):
    # the server accepts and tokenizes a second request while the first is generating, but the inference loop runs them one at a time
    gate, generating, encoded, calls = threading.Event(), threading.Event(), threading.Event(), []
    def gated_generate(ids, **kwargs):
      calls.append(ids)
      generating.set()
      if len(calls) == 1: gate.wait(5)
      yield from (300, 999)
    def encode(text):
      if generating.is_set(): encoded.set()
      return [200, 201, 202]
    results: dict[str, str] = {}
    def chat(prompt):
      resp = self.client.chat.completions.create(model="test", messages=[{"role":"user", "content":prompt}])
      results[prompt] = resp.choices[0].message.content
    first, second = (threading.Thread(target=chat, args=(p,)) for p in ("first", "second"))
    with patch.object(self.mock_model, "generate", side_effect=gated_generate), patch.object(self.mock_tok, "encode", side_effect=encode):
      first.start()
      try:
        self.assertTrue(generating.wait(2))
        second.start()
        self.assertTrue(encoded.wait(2))
        self.assertEqual(len(calls), 1)
      finally: gate.set()  # release the shared inference thread even if an assertion above fails, so later tests don't queue behind it
      first.join(5)
      second.join(5)
    self.assertEqual(results, {"first":"Hello", "second":"Hello"})

  def test_client_disconnect_stops_generation(self):
    # once the client's socket closes, generate() must stop at its disconnect check instead of running the model to the end
    client, server = socket.socketpair()
    self.addCleanup(server.close)
    client_closed, tokens_generated = threading.Event(), []
    def generate(ids, **kwargs):
      for token in range(300, 310):
        tokens_generated.append(token)
        yield token
        client_closed.wait(5)
    with patch.object(self.mock_model, "generate", side_effect=generate):
      req = Request([200, 201, 202], lambda: disconnected(server))
      stream = self.server.RequestHandlerClass.run_model(Mock(server=self.server), req, "test")
      next(stream)
      next(stream)
      client.close()
      client_closed.set()
      self.assertIsNone(req.out.get(timeout=2))
    self.assertEqual(tokens_generated, [300, 301])

  def test_disconnected_while_queued(self):
    # a request whose client went away while it was still queued must not reach the model
    req = Request([200, 201, 202], lambda: True)
    with patch.object(self.mock_model, "generate") as generate:
      self.server.waiting.put(req)
      self.assertIsNone(req.out.get(timeout=2))
    generate.assert_not_called()

  def test_model_generation_failure(self):
    from openai import APIError, InternalServerError
    def failing_generate(ids, **kwargs):
      yield 300
      raise RuntimeError("fake generate error")
    client = self.client.with_options(max_retries=0)  # the default client retries 500s, which would just rerun the failure
    with patch.object(self.mock_model, "generate", side_effect=failing_generate):
      # non-streaming: a 500 instead of a 200 with finish_reason "stop"
      with self.assertRaises(InternalServerError):
        client.chat.completions.create(model="test", messages=[{"role":"user","content":"Hello"}])
      # streaming: the client raises on the error chunk instead of returning the partial text
      with self.assertRaises(APIError):
        for _ in client.chat.completions.create(model="test", messages=[{"role":"user","content":"Hello"}], stream=True): pass

  def test_generate_runs_on_serving_thread(self):
    threads = []
    def generate(ids, **kwargs):
      threads.append(threading.current_thread())
      yield from (300, 999)
    with patch.object(self.mock_model, "generate", side_effect=generate):
      self.client.chat.completions.create(model="test-model", messages=[{"role":"user","content":"Hello"}])
    self.assertEqual(threads, [self.server_thread])

class TestLLMToolCalls(unittest.TestCase):
  """Tool calling through the OpenAI-compatible HTTP API."""

  @classmethod
  def setUpClass(cls):
    cls.mock_tok = Mock()
    cls.mock_tok.encode = Mock(return_value=[200, 201, 202])
    cls.mock_tok.decode = Mock(return_value="")
    cls.mock_tok._special_tokens = {}
    cls.mock_tok.preset = "qwen2"
    cls.mock_tok.bos_id, cls.mock_tok.eos_id, cls.mock_tok.eot_id = None, 999, None
    cls.mock_tok.is_end = Mock(return_value=False)

    cls.mock_model = Mock()
    cls.mock_model.max_context = 4
    cls.mock_model.get_start_pos = Mock(return_value=0)

    from tinygrad.llm.serve import LLMServer
    import jinja2
    # .items() matches tool-aware templates and ensures OpenAI JSON argument strings are normalized before rendering the next turn.
    template = jinja2.Template("""{% for m in messages %}{{ m.content or '' }}{% for tc in m.tool_calls or [] %}
      {% for key, value in tc.function.arguments.items() %}{{ key }}={{ value }}{% endfor %}{% endfor %}{% endfor %}""")
    cls.server = LLMServer(('127.0.0.1', 0), cls.mock_model, "tool-model", cls.mock_tok, template)
    cls.port = cls.server.server_address[1]
    cls.server_thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
    cls.server_thread.start()
    time.sleep(0.1)

    from openai import OpenAI
    cls.client = OpenAI(base_url=f"http://127.0.0.1:{cls.port}/v1", api_key="test")

  @classmethod
  def tearDownClass(cls):
    cls.server.shutdown()
    cls.server.server_close()

  def set_output(self, text:str):
    pieces = dict(enumerate(text, 1))
    self.mock_tok.stream_decoder = Mock(return_value=lambda tid=None: pieces[tid] if tid is not None else "")
    self.mock_model.generate = Mock(side_effect=lambda ids, **kwargs: iter(pieces))

  @staticmethod
  def tools():
    return [{"type":"function", "function":{"name":"read", "description":"Read a file",
      "parameters":{"type":"object", "properties":{"path":{"type":"string"}}, "required":["path"]}}}]

  def test_streaming_tool_call(self):
    self.set_output('before<tool_call>{"name":"read","arguments":{"path":"README.md"}}</tool_call>')
    chunks = list(self.client.chat.completions.create(model="tool-model", messages=[{"role":"user", "content":"Read README.md"}],
                                                     tools=self.tools(), stream=True))
    self.assertEqual("".join(c.choices[0].delta.content or "" for c in chunks if c.choices), "before")
    calls = [tc for c in chunks if c.choices for tc in c.choices[0].delta.tool_calls or []]
    self.assertEqual(len(calls), 1)
    self.assertEqual(calls[0].function.name, "read")
    self.assertEqual(json.loads(calls[0].function.arguments), {"path":"README.md"})
    self.assertEqual(chunks[-1].choices[0].finish_reason, "tool_calls")

  def test_multiple_xml_tool_calls(self):
    self.set_output("<tool_call><function=read><parameter=path>\"a\"</parameter></function></tool_call>"
                    "<tool_call><function=read><parameter=path>\"b\"</parameter></function></tool_call>")
    response = self.client.chat.completions.create(model="tool-model", messages=[{"role":"user", "content":"Read a and b"}],
                                                   tools=self.tools())
    self.assertEqual([json.loads(tc.function.arguments)["path"] for tc in response.choices[0].message.tool_calls], ["a", "b"])
    self.assertEqual(response.choices[0].finish_reason, "tool_calls")

  def test_streaming_glm_tool_calls(self):
    self.set_output("before<tool_call>read<arg_key>path</arg_key><arg_value>a</arg_value></tool_call>"
                    "<tool_call>read\n<arg_key>path</arg_key>\n<arg_value>\nb\n</arg_value>\n</tool_call>")
    chunks = list(self.client.chat.completions.create(model="tool-model", messages=[{"role":"user", "content":"Read files"}],
                                                     tools=self.tools(), stream=True))
    self.assertEqual("".join(c.choices[0].delta.content or "" for c in chunks if c.choices), "before")
    calls = [tc for c in chunks if c.choices for tc in c.choices[0].delta.tool_calls or []]
    self.assertEqual([tc.function.name for tc in calls], ["read", "read"])
    self.assertEqual([json.loads(tc.function.arguments) for tc in calls], [{"path":"a"}, {"path":"b"}])
    self.assertEqual([tc.index for tc in calls], [0, 1])
    self.assertEqual(chunks[-1].choices[0].finish_reason, "tool_calls")

  def test_multiline_tool_argument_preserves_trailing_newline(self):
    self.set_output("<tool_call>\n<function=write>\n<parameter=content>\nfirst\nsecond\n\n</parameter>\n"
                    "<parameter=filePath>\nout.txt\n</parameter>\n</function>\n</tool_call>")
    response = self.client.chat.completions.create(model="tool-model", messages=[{"role":"user", "content":"Write out.txt"}], tools=self.tools())
    args = json.loads(response.choices[0].message.tool_calls[0].function.arguments)
    self.assertEqual(args, {"content":"first\nsecond\n", "filePath":"out.txt"})

  def test_invalid_tool_call_becomes_content(self):
    self.set_output("<tool_call>not a call</tool_call>")
    response = self.client.chat.completions.create(model="tool-model", messages=[{"role":"user", "content":"Hello"}], tools=self.tools())
    self.assertEqual(response.choices[0].message.content, "<tool_call>not a call</tool_call>")
    self.assertIsNone(response.choices[0].message.tool_calls)
    self.assertEqual(response.choices[0].finish_reason, "stop")

  def test_tool_call_in_reasoning_is_not_executed(self):
    self.set_output('<think>draft <tool_call>{"name":"wrong","arguments":{}}</tool_call></think>answer')
    response = self.client.chat.completions.create(model="tool-model", messages=[{"role":"user", "content":"Hello"}], tools=self.tools())
    self.assertEqual(response.choices[0].message.content, "answer")
    self.assertIsNone(response.choices[0].message.tool_calls)
    self.assertEqual(response.choices[0].finish_reason, "stop")

  def test_tool_result_round_trip(self):
    self.set_output('<tool_call>{"name":"read","arguments":{"path":"README.md"}}</tool_call>')
    first = self.client.chat.completions.create(model="tool-model", messages=[{"role":"user", "content":"Read README.md"}], tools=self.tools())
    call = first.choices[0].message.tool_calls[0]
    self.set_output("done")
    second = self.client.chat.completions.create(model="tool-model", messages=[
      {"role":"user", "content":"Read README.md"},
      {"role":"assistant", "content":None, "tool_calls":[call.model_dump()]},
      {"role":"tool", "tool_call_id":call.id, "content":"file contents"},
    ], tools=self.tools())
    self.assertEqual(second.choices[0].message.content, "done")
    self.assertEqual(second.choices[0].finish_reason, "stop")

  def test_kimi_tool_call(self):
    self.set_output('a </think> b<|close|>think<|sep|><|open|>response<|sep|>c <tool_call>{}</tool_call> d<|close|>response<|sep|>'
      '<|open|>tools<|sep|><|open|>call tool="read" index="1"<|sep|><|open|>argument key="x&quot;y" type="string"<|sep|>\n</tool_call>\n'
      '<|close|>argument<|sep|><|open|>argument key="n" type="number"<|sep|>3<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|>')
    with (patch.object(self.mock_tok, "_special_tokens", {"<|close|>": 0}),
          patch.object(self.server.template, "render", return_value='<|open|>message role="assistant"<|sep|><|open|>think<|sep|>')):
      chunks = list(self.client.chat.completions.create(model="tool-model", messages=[{"role":"user", "content":"hi"}], tools=self.tools(),
                                                       stream=True))
    self.assertEqual(''.join(getattr(c.choices[0].delta, 'reasoning_content', '') for c in chunks if c.choices), 'a </think> b')
    self.assertEqual(''.join(c.choices[0].delta.content or '' for c in chunks if c.choices), 'c <tool_call>{}</tool_call> d')
    calls = [tc for c in chunks if c.choices for tc in c.choices[0].delta.tool_calls or []]
    self.assertEqual([(tc.function.name, json.loads(tc.function.arguments)) for tc in calls], [('read', {'x"y':'\n</tool_call>\n', 'n':3})])
    self.assertEqual(chunks[-1].choices[0].finish_reason, 'tool_calls')

  def test_dsml_tool_call(self):
    # V3.2 calls the block function_calls, V4.1 calls it calls and puts a space after each DSML token
    for block, dsml in (("function_calls", DSML), ("tool_calls", DSML), ("calls", DSML + " ")):
      with self.subTest(block=block):
        self.set_output(('a\n\n<|DSML|tool_calls>\n<|DSML|invoke name="read">\n<|DSML|parameter name="path" string="true">3</|DSML|parameter>\n'
          '<|DSML|parameter name="n" string="false">3</|DSML|parameter>\n</|DSML|invoke>\n'
          '<|DSML|invoke name="ping">\n</|DSML|invoke>\n</|DSML|tool_calls>').replace('tool_calls', block).replace('|DSML|', dsml))
        with patch.object(self.mock_tok, "_special_tokens", {DSML: 0}):
          chunks = list(self.client.chat.completions.create(model="tool-model", messages=[{"role":"user", "content":"hi"}], tools=self.tools(),
                                                           stream=True))
        self.assertEqual(''.join(c.choices[0].delta.content or '' for c in chunks if c.choices), 'a')
        calls = [tc for c in chunks if c.choices for tc in c.choices[0].delta.tool_calls or []]
        self.assertEqual([(tc.function.name, json.loads(tc.function.arguments)) for tc in calls], [('read', {'path':'3', 'n':3}), ('ping', {})])
        self.assertEqual(chunks[-1].choices[0].finish_reason, 'tool_calls')

class TestTransformerGenerate(unittest.TestCase):
  def test_warmup(self):
    model, calls = Transformer(TEST_CONFIG), []
    def generate(tokens, **kwargs):
      calls.append(tokens)
      yield from (1, 2)
    with patch.object(model, "generate", generate): model.warmup()
    self.assertEqual(calls, [[0], [0]])

  def test_template_starts_reasoning(self):
    router = StreamRouter({}, reasoning=True)
    self.assertEqual(list(router.route("reasoning</think>answer")),
                     [("reasoning_content", "reasoning"), ("content", "answer")])

  def test_inkling_output(self):
    def msg(kind, body, name=''): return f'<|message_model|>{name}<|content_{kind}|>{body}<|end_message|>'
    calls = msg('invoke_tool_json', '{"name":"read","args":{"n":3}}', 'read') + msg('invoke_tool_json', '{"name":"ls","args":{}}', 'ls')
    output = msg('thinking', 'a') + msg('text', 'b') + msg('text', 'c') + msg('thinking', 'd') + msg('text', 'e') + calls
    router = StreamRouter({"<|content_invoke_tool_json|>": 0})
    deltas = [d for ch in output for d in router.route(ch)] + list(router.route("", final=True))
    self.assertEqual(''.join(t for f, t in deltas if f == 'reasoning_content'), 'ad')
    self.assertEqual(''.join(t for f, t in deltas if f == 'content'), 'bce')
    self.assertEqual([parse_tool_call(m.group(1)) for m in re.finditer(router.call, router.buf, re.DOTALL)], [('read', {'n':3}), ('ls', {})])

  def test_muse_glimmer_output(self):
    def msg(to, body): return f'<|start|>assistant to={to}<|message|>{body}<|eom|>'
    def atem(name, params=''): return f'<atem:function_calls>\n<atem:invoke name="{name}">\n{params}</atem:invoke>\n</atem:function_calls>'
    fake = atem('wrong')
    read = atem('read', '<atem:parameter name="path">a.py</atem:parameter>\n<atem:parameter name="n">3</atem:parameter>\n'
                        '<atem:parameter name="a&quot;b">x\ny\n</atem:parameter>\n')
    output = f' to=self<|message|>plan {fake}<|eom|>' + msg('commentary', 'Checking.') + msg('read', read) + msg('ls', atem('ls'))
    router = StreamRouter({"<|eom|>": 0})
    deltas = [d for ch in output for d in router.route(ch)] + list(router.route("", final=True))
    self.assertEqual(''.join(t for f, t in deltas if f == 'reasoning_content'), f'plan {fake}')
    self.assertEqual(''.join(t for f, t in deltas if f == 'content'), 'Checking.')
    self.assertEqual([parse_tool_call(m.group(1)) for m in re.finditer(router.call, router.buf, re.DOTALL)],
                     [('read', {'path':'a.py', 'n':3, 'a"b':'x\ny\n'}), ('ls', {})])
    self.assertIsNone(parse_tool_call(
      '<atem:function_calls><atem:invoke name="read"><atem:parameter name="path">a</atem:invoke></atem:function_calls>'))
    router = StreamRouter({"<|eom|>": 0})
    deltas = [d for ch in ' to=self<|message|>think<|eom|>\n<|start|>assistant to=user<|message|>answer' for d in router.route(ch)]
    deltas += list(router.route("", final=True))
    self.assertEqual((''.join(t for f, t in deltas if f == 'reasoning_content'), ''.join(t for f, t in deltas if f == 'content')),
                     ('think', 'answer'))
    for text in ('plain text', 'hello <atem:function_calls> here', 'use <|message|> as delimiter'):
      router = StreamRouter({"<|eom|>": 0})
      deltas = [d for ch in text for d in router.route(ch)] + list(router.route("", final=True))
      self.assertEqual(''.join(t for f, t in deltas if f == 'content'), text)
    # truncated ATEM call still matches router.call so run_model preserves it as raw content instead of dropping it
    truncated = '<atem:function_calls><atem:invoke name="read"><atem:parameter name="path">a'
    router = StreamRouter({"<|eom|>": 0})
    deltas = [d for ch in f' to=read<|message|>{truncated}' for d in router.route(ch)] + list(router.route("", final=True))
    self.assertEqual((deltas, [m.group(1) for m in re.finditer(router.call, router.buf, re.DOTALL)]), ([], [truncated]))
    self.assertIsNone(parse_tool_call(truncated))


class TestOpenAIParityP0(unittest.TestCase):
  """Tests for P0 OpenAI SDK / OpenCode protocol and correctness fixes."""

  @classmethod
  def setUpClass(cls):
    cls.mock_tok = Mock()
    cls.mock_tok.encode = Mock(return_value=[200, 201, 202])
    cls.mock_tok.decode = Mock(return_value="Hello")
    cls.mock_tok.stream_decoder = Mock(return_value=lambda tid=None: "Hello" if tid is not None else "")
    cls.mock_tok._special_tokens = {}
    cls.mock_tok.chat_template = None
    cls.mock_tok.preset = "llama3"
    cls.mock_tok.bos_id, cls.mock_tok.eos_id, cls.mock_tok.eot_id = 1, 999, None
    cls.mock_tok.is_end = Mock(side_effect=lambda tid: tid == 999)

    cls.mock_model = Mock()
    cls.mock_model.max_context = 128
    cls.mock_model.generate = Mock(side_effect=lambda ids, **kwargs: iter([300, 999]))
    cls.mock_model.get_start_pos = Mock(return_value=0)

    from tinygrad.llm.cli import FallbackTemplate
    from tinygrad.llm.serve import LLMServer
    cls.server = LLMServer(('127.0.0.1', 0), cls.mock_model, "test-model", cls.mock_tok, FallbackTemplate(cls.mock_tok))
    cls.port = cls.server.server_address[1]
    cls.server_thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
    cls.server_thread.start()
    time.sleep(0.1)

    from openai import OpenAI
    cls.client = OpenAI(base_url=f"http://127.0.0.1:{cls.port}/v1", api_key="test")

  @classmethod
  def tearDownClass(cls):
    cls.server.shutdown()
    cls.server.server_close()

  def set_output(self, text:str):
    pieces = dict(enumerate(text, 1))
    self.mock_tok.stream_decoder = Mock(return_value=lambda tid=None: pieces[tid] if tid is not None else "")
    self.mock_model.generate = Mock(side_effect=lambda ids, **kwargs: iter([*pieces, 999]))

  def test_p0_1_schema_aware_tool_call_parsing(self):
    schemas = {"edit": {
      "flag": {"type": "string"}, "num": {"type": "string"}, "raw_null": {"type": "string"},
      "opt": {"type": ["string", "null"]}, "opt2": {"type": ["string", "null"]},
      "count": {"type": "integer"}, "enabled": {"type": "boolean"},
    }}
    xml_call = ("<function=edit><parameter=flag>true</parameter><parameter=num>123</parameter>"
                "<parameter=raw_null>null</parameter><parameter=opt>null</parameter><parameter=opt2>456</parameter>"
                "<parameter=count>42</parameter><parameter=enabled>true</parameter><parameter=extra>true</parameter></function>")
    self.assertEqual(parse_tool_call(xml_call, schemas), ("edit", {
      "flag": "true", "num": "123", "raw_null": "null", "opt": None, "opt2": "456", "count": 42, "enabled": True, "extra": True,
    }))
    atem_call = ('<atem:function_calls><atem:invoke name="edit">'
                 '<atem:parameter name="flag">true</atem:parameter><atem:parameter name="num">123</atem:parameter>'
                 '<atem:parameter name="opt">null</atem:parameter><atem:parameter name="opt2">789</atem:parameter>'
                 '<atem:parameter name="count">42</atem:parameter></atem:invoke></atem:function_calls>')
    self.assertEqual(parse_tool_call(atem_call, schemas), ("edit", {
      "flag": "true", "num": "123", "opt": None, "opt2": "789", "count": 42,
    }))
    # HTTP integration with string-typed parameters
    tools = [{"type": "function", "function": {"name": "edit", "parameters": {"type": "object", "properties": {
      "val": {"type": "string"}, "n": {"type": "integer"},
    }}}}]
    self.set_output("<tool_call><function=edit><parameter=val>123</parameter><parameter=n>123</parameter></function></tool_call>")
    resp = self.client.chat.completions.create(model="test-model", messages=[{"role": "user", "content": "hi"}], tools=tools)
    self.assertEqual(json.loads(resp.choices[0].message.tool_calls[0].function.arguments), {"val": "123", "n": 123})

  def test_p0_2_sse_keepalive_and_incremental_tool_call_streaming(self):
    import requests as req_lib
    # 1. Keepalive during slow prefill
    gate = threading.Event()
    def slow_gen(ids, **kwargs):
      gate.wait(2)
      yield from (300, 999)
    with (patch.object(self.server, "sse_ping_interval", 0.03),
          patch.object(self.mock_model, "generate", side_effect=slow_gen),
          patch.object(self.mock_tok, "stream_decoder", return_value=lambda tid=None: "hi" if tid is not None else "")):
      t = threading.Timer(0.1, gate.set)
      t.start()
      try:
        r = req_lib.post(f"http://127.0.0.1:{self.port}/v1/chat/completions",
                         json={"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "stream": True})
      finally: t.cancel(); gate.set()
      self.assertEqual(r.status_code, 200)
      self.assertIn(": keep-alive\n\n", r.text)
      self.assertIn("data: [DONE]\n\n", r.text)

    # 2. Incremental tool-call emission before EOS
    tc1 = '<tool_call>{"name":"read","arguments":{"path":"a.py"}}</tool_call>'
    tc2 = '<tool_call>{"name":"read","arguments":{"path":"b.py"}}</tool_call>'
    pieces = dict(enumerate(tc1 + tc2, 1))
    split_at = len(tc1)
    gate2 = threading.Event()
    def gated_tc_gen(ids, **kwargs):
      for i in range(1, split_at + 1): yield i
      gate2.wait(3)
      for i in range(split_at + 1, len(pieces) + 1): yield i
      yield 999
    received_before_gate: list[str] = []
    with (patch.object(self.mock_model, "generate", side_effect=gated_tc_gen),
          patch.object(self.mock_tok, "stream_decoder", return_value=lambda tid=None: pieces[tid] if tid is not None else "")):
      stream = self.client.chat.completions.create(model="test-model", messages=[{"role": "user", "content": "hi"}], stream=True)
      calls = []
      for ch in stream:
        if ch.choices and ch.choices[0].delta.tool_calls:
          for tc in ch.choices[0].delta.tool_calls:
            calls.append((tc.index, tc.function.name, json.loads(tc.function.arguments)))
            if len(calls) == 1:
              received_before_gate.append(tc.function.name)
              gate2.set()
      self.assertEqual(received_before_gate, ["read"])
      self.assertEqual(calls, [(0, "read", {"path": "a.py"}), (1, "read", {"path": "b.py"})])

  def test_p0_3_tool_choice(self):
    import requests as req_lib
    tools = [
      {"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {}}}},
      {"type": "function", "function": {"name": "write", "parameters": {"type": "object", "properties": {}}}},
    ]
    seen_tools: list = []
    def spy_render(messages, tools=None, **kwargs):
      seen_tools.append(tools)
      return "prompt"
    with patch.object(self.server.template, "render", side_effect=spy_render):
      # tool_choice="none": tools omitted + tool_call not parsed
      self.set_output('<tool_call>{"name":"read","arguments":{}}</tool_call>')
      resp = self.client.chat.completions.create(model="test-model", messages=[{"role": "user", "content": "hi"}],
                                                 tools=tools, tool_choice="none")
      self.assertIsNone(seen_tools[-1])
      self.assertIsNone(resp.choices[0].message.tool_calls)
      self.assertEqual(resp.choices[0].message.content, '<tool_call>{"name":"read","arguments":{}}</tool_call>')
      self.assertEqual(resp.choices[0].finish_reason, "stop")

      # tool_choice function filter
      self.set_output("ok")
      self.client.chat.completions.create(model="test-model", messages=[{"role": "user", "content": "hi"}],
                                          tools=tools, tool_choice={"type": "function", "function": {"name": "read"}})
      self.assertEqual([t["function"]["name"] for t in seen_tools[-1]], ["read"])

      # unknown function -> 400
      r = req_lib.post(f"http://127.0.0.1:{self.port}/v1/chat/completions", json={
        "model": "test-model", "messages": [{"role": "user", "content": "hi"}],
        "tools": tools, "tool_choice": {"type": "function", "function": {"name": "nope"}},
      })
      self.assertEqual(r.status_code, 400)

      # allowed_tools filter
      r = req_lib.post(f"http://127.0.0.1:{self.port}/v1/chat/completions", json={
        "model": "test-model", "messages": [{"role": "user", "content": "hi"}],
        "tools": tools, "tool_choice": {"type": "allowed_tools", "allowed_tools": {"tools": [{"type": "function", "function": {"name": "write"}}]}},
      })
      self.assertEqual(r.status_code, 200)
      self.assertEqual([t["function"]["name"] for t in seen_tools[-1]], ["write"])

  def test_p0_4_enable_thinking_and_reasoning_effort(self):
    import jinja2, requests as req_lib
    captured: list[dict] = []
    def spy_render(messages, tools=None, **kwargs):
      captured.append(dict(kwargs))
      return "prompt"
    with (patch.object(self.server, "chat_template_kwargs", {"reasoning_effort": "high"}),
          patch.object(self.server.template, "render", side_effect=spy_render)):
      self.set_output("ok")
      # enable_thinking=False inside chat_template_kwargs pops server reasoning_effort=high
      r = req_lib.post(f"http://127.0.0.1:{self.port}/v1/chat/completions", json={
        "model": "test-model", "messages": [{"role": "user", "content": "hi"}],
        "chat_template_kwargs": {"enable_thinking": False, "preserve-thinking": False},
      })
      self.assertEqual(r.status_code, 200)
      self.assertIs(captured[-1]["enable_thinking"], False)
      self.assertIs(captured[-1]["preserve_thinking"], False)
      self.assertNotIn("reasoning_effort", captured[-1])
      self.assertNotIn("preserve-thinking", captured[-1])

      # reasoning_effort="none" and "off" set enable_thinking=False and pop reasoning_effort
      for level in ("none", "off"):
        r = req_lib.post(f"http://127.0.0.1:{self.port}/v1/chat/completions", json={
          "model": "test-model", "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": level,
        })
        self.assertEqual(r.status_code, 200)
        self.assertIs(captured[-1]["enable_thinking"], False)
        self.assertNotIn("reasoning_effort", captured[-1])

    # Qwen4-style template rejecting "medium" maps to "high" cleanly
    env = jinja2.Environment()
    env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(RuntimeError(msg))
    qwen4_tmpl = env.from_string(
      "{% if reasoning_effort is defined and reasoning_effort not in ['xhigh', 'high', 'low', 'off'] %}"
      "{{ raise_exception('Invalid reasoning_effort') }}{% endif %}effort={{ reasoning_effort | default('unset') }}"
    )
    with patch.object(self.server, "template", qwen4_tmpl), patch.object(self.mock_tok, "encode", return_value=[200, 201, 202]) as enc:
      self.set_output("ok")
      r = req_lib.post(f"http://127.0.0.1:{self.port}/v1/chat/completions", json={
        "model": "test-model", "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "medium",
      })
      self.assertEqual(r.status_code, 200)
      enc.assert_called_with("effort=high")

  def test_p0_5_chunked_request_body(self):
    self.set_output("ok")
    payload = json.dumps({"model": "test-model", "messages": [{"role": "user", "content": "chunked"}]}).encode()
    parts = [payload[:15], payload[15:40], payload[40:]]
    chunked = b"".join(f"{len(c):x}\r\n".encode() + c + b"\r\n" for c in parts) + b"0\r\n\r\n"
    req_bytes = (f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\n"
                 "Content-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n").encode() + chunked
    with socket.create_connection(("127.0.0.1", self.port), timeout=5) as s:
      s.sendall(req_bytes)
      resp = b"".join(iter(lambda: s.recv(4096), b""))
    head, body = resp.split(b"\r\n\r\n", 1)
    self.assertIn(b"200 OK", head)
    self.assertEqual(json.loads(body)["choices"][0]["message"]["content"], "ok")

    # Malformed chunked framing -> 400 JSON
    bad = (f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\n"
           "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\nZZ\r\nbad\r\n").encode()
    with socket.create_connection(("127.0.0.1", self.port), timeout=5) as s:
      s.sendall(bad)
      resp = b"".join(iter(lambda: s.recv(4096), b""))
    head, body = resp.split(b"\r\n\r\n", 1)
    self.assertIn(b"400", head)
    self.assertIn("error", json.loads(body))

  def test_p0_6_strict_get_routing_and_model_fields(self):
    import requests as req_lib
    base = f"http://127.0.0.1:{self.port}"
    self.assertEqual(req_lib.get(f"{base}/").status_code, 200)
    self.assertEqual(req_lib.get(f"{base}/index.html").status_code, 200)
    r404 = req_lib.get(f"{base}/does-not-exist")
    self.assertEqual(r404.status_code, 404)
    self.assertIn("error", r404.json())
    self.assertEqual(req_lib.get(f"{base}/v1/health").json(), {"status": "ok"})
    for ep in ("/v1/models", "/models"):
      data = req_lib.get(f"{base}{ep}").json()["data"][0]
      self.assertEqual(data["id"], "test-model")
      self.assertIsInstance(data["created"], int)
      self.assertEqual(data["owned_by"], "tinygrad")
      self.assertEqual(data["meta"]["n_ctx"], 128)
    m_ok = req_lib.get(f"{base}/v1/models/test-model")
    self.assertEqual(m_ok.status_code, 200)
    self.assertEqual(m_ok.json()["id"], "test-model")
    self.assertEqual(req_lib.get(f"{base}/v1/models/missing").status_code, 404)
    self.set_output("alias")
    r_alias = req_lib.post(f"{base}/chat/completions", json={"model": "test-model", "messages": [{"role": "user", "content": "hi"}]})
    self.assertEqual(r_alias.status_code, 200)
    self.assertEqual(r_alias.json()["choices"][0]["message"]["content"], "alias")

  def test_p0_7_cors_options(self):
    import requests as req_lib
    base = f"http://127.0.0.1:{self.port}/v1/chat/completions"
    r1 = req_lib.options(base, headers={"Access-Control-Request-Headers": "authorization, x-stainless-os"})
    self.assertEqual(r1.status_code, 204)
    self.assertEqual(r1.headers["Access-Control-Allow-Headers"], "authorization, x-stainless-os")
    self.assertIn("DELETE", r1.headers["Access-Control-Allow-Methods"])
    r2 = req_lib.options(base)
    self.assertEqual(r2.headers["Access-Control-Allow-Headers"], "*")

  def test_p0_8_normalize_messages_edge_cases(self):
    from tinygrad.llm.serve import normalize_messages
    from tinygrad.llm.cli import FallbackTemplate
    msgs = [
      {"role": "developer", "content": "be concise"},
      {"role": "user", "content": [{"type": "text", "text": None}, {"type": "text"}, {"type": "text", "text": "hi"}]},
      {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "ping", "arguments": "   "}},
      ]},
    ]
    normalize_messages(msgs, map_developer=True)
    self.assertEqual(msgs[0]["role"], "system")
    self.assertEqual(msgs[1]["content"], "hi")
    self.assertEqual(msgs[2]["tool_calls"][0]["function"]["arguments"], {})
    # FallbackTemplate handles developer role directly
    ft = FallbackTemplate(self.mock_tok)
    self.assertIn("system", ft.render([{"role": "developer", "content": "sys"}]))

  def test_p0_9_whitespace_think_error_no_done_and_json_500(self):
    import requests as req_lib
    # Leading whitespace before <think>
    router = StreamRouter({})
    deltas = [d for ch in "  \n<think>plan</think>answer" for d in router.route(ch)] + list(router.route("", final=True))
    self.assertEqual("".join(t for f, t in deltas if f == "reasoning_content"), "plan")
    self.assertEqual("".join(t for f, t in deltas if f == "content"), "answer")
    # Normal leading whitespace preserved
    router2 = StreamRouter({})
    deltas2 = [d for ch in "  hello" for d in router2.route(ch)] + list(router2.route("", final=True))
    self.assertEqual("".join(t for f, t in deltas2 if f == "content"), "  hello")

    # Streaming error does NOT emit data: [DONE]
    def failing_gen(ids, **kwargs):
      yield 300
      raise RuntimeError("boom")
    with patch.object(self.mock_model, "generate", side_effect=failing_gen), patch.object(self.mock_tok, "stream_decoder", return_value=lambda tid=None: "a" if tid is not None else ""):
      r = req_lib.post(f"http://127.0.0.1:{self.port}/v1/chat/completions",
                       json={"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "stream": True})
      self.assertIn('"error"', r.text)
      self.assertNotIn("data: [DONE]", r.text)

    # Top-level 500 JSON wrapper on unexpected error in GET
    with patch.object(self.server.RequestHandlerClass, "_model_obj", side_effect=RuntimeError("boom")):
      r = req_lib.get(f"http://127.0.0.1:{self.port}/v1/models")
      self.assertEqual(r.status_code, 500)
      self.assertEqual(r.json()["error"]["type"], "server_error")


class TestOpenAIParityP1(unittest.TestCase):
  """Tests for P1 OpenAI / llama-server parity features."""

  @classmethod
  def setUpClass(cls):
    cls.mock_tok = Mock()
    cls.mock_tok.encode = Mock(return_value=[200, 201, 202])
    cls.mock_tok.decode = Mock(return_value="Hello")
    cls.mock_tok.stream_decoder = Mock(return_value=lambda tid=None: "Hello" if tid is not None else "")
    cls.mock_tok._special_tokens = {}
    cls.mock_tok.chat_template = None
    cls.mock_tok.preset = "llama3"
    cls.mock_tok.bos_id, cls.mock_tok.eos_id, cls.mock_tok.eot_id = 1, 999, None
    cls.mock_tok.is_end = Mock(side_effect=lambda tid: tid == 999)

    cls.mock_model = Mock()
    cls.mock_model.max_context = 128
    cls.mock_model.generate = Mock(side_effect=lambda ids, **kwargs: iter([300, 301, 999]))
    cls.mock_model.get_start_pos = Mock(return_value=0)
    cls.mock_model.mtp_stats = None

    from tinygrad.llm.cli import FallbackTemplate
    from tinygrad.llm.serve import LLMServer
    cls.server = LLMServer(('127.0.0.1', 0), cls.mock_model, "p1-model", cls.mock_tok, FallbackTemplate(cls.mock_tok))
    cls.port = cls.server.server_address[1]
    cls.server_thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
    cls.server_thread.start()
    time.sleep(0.1)

  @classmethod
  def tearDownClass(cls):
    cls.server.shutdown()
    cls.server.server_close()

  def set_output(self, text:str):
    pieces = dict(enumerate(text, 1))
    self.mock_tok.stream_decoder = Mock(return_value=lambda tid=None: pieces[tid] if tid is not None else "")
    self.mock_model.generate = Mock(side_effect=lambda ids, **kwargs: iter([*pieces, 999]))

  def test_p1_1_timings_and_mtp_stats(self):
    import requests as req_lib
    base = f"http://127.0.0.1:{self.port}"
    self.set_output("abc")
    with patch.object(self.mock_model, "get_start_pos", return_value=1),          patch.object(self.mock_model, "mtp_stats", {"drafts": 10, "accepted": 7}):
      r = req_lib.post(f"{base}/v1/chat/completions", json={"model": "p1-model", "messages": [{"role": "user", "content": "hi"}]})
    data = r.json()
    self.assertEqual(r.status_code, 200)
    t = data["timings"]
    self.assertEqual((t["cache_n"], t["prompt_n"], t["predicted_n"]), (1, 2, 3))
    self.assertEqual((t["draft_n"], t["draft_n_accepted"]), (10, 7))
    for k in ("prompt_ms", "predicted_ms", "prompt_per_second", "predicted_per_second"):
      self.assertIn(k, t)
    # Streaming with timings_per_token=True
    self.set_output("ab")
    r_s = req_lib.post(f"{base}/v1/chat/completions", json={
      "model": "p1-model", "messages": [{"role": "user", "content": "hi"}], "stream": True, "timings_per_token": True,
    })
    events = [json.loads(line[6:]) for line in r_s.text.splitlines() if line.startswith("data: ") and line != "data: [DONE]"]
    self.assertGreaterEqual(len(events), 3)
    self.assertTrue(all("timings" in ev for ev in events))

  def test_p1_2_length_max_tokens_zero_n_predict_and_parallel_zero(self):
    import requests as req_lib
    from tinygrad.llm.serve import LLMServer
    from tinygrad.llm.scheduler import StepResult
    from tinygrad.llm.cli import FallbackTemplate
    base = f"http://127.0.0.1:{self.port}"

    # 1. Single-slot hitting max_context sets finish_reason="length"
    with (patch.object(self.mock_model, "max_context", 5),
          patch.object(self.mock_model, "generate", side_effect=lambda ids, **kwargs: iter([300, 301])),
          patch.object(self.mock_tok, "stream_decoder", return_value=lambda tid=None: "x" if tid is not None else "")):
      r = req_lib.post(f"{base}/v1/chat/completions", json={"model": "p1-model", "messages": [{"role": "user", "content": "hi"}]})
      self.assertEqual(r.json()["choices"][0]["finish_reason"], "length")

    # 2. Single-slot max_tokens=0 evaluates prompt into KV cache and emits 0 tokens
    called = []
    def gen_zero(ids, **kwargs):
      called.append(list(ids))
      yield 300
    with patch.object(self.mock_model, "generate", side_effect=gen_zero):
      r = req_lib.post(f"{base}/v1/chat/completions", json={
        "model": "p1-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 0,
      })
    d = r.json()
    self.assertEqual(len(called), 1)
    self.assertIsNone(d["choices"][0]["message"]["content"])
    self.assertEqual(d["choices"][0]["finish_reason"], "length")
    self.assertEqual(d["usage"]["completion_tokens"], 0)

    # 3. n_predict alias & default_max_tokens
    self.set_output("abcdef")
    r_np = req_lib.post(f"{base}/v1/chat/completions", json={
      "model": "p1-model", "messages": [{"role": "user", "content": "hi"}], "n_predict": 2,
    })
    self.assertEqual(r_np.json()["choices"][0]["message"]["content"], "ab")
    self.assertEqual(r_np.json()["choices"][0]["finish_reason"], "length")
    self.set_output("abcdef")
    with patch.object(self.server, "default_max_tokens", 3):
      r_def = req_lib.post(f"{base}/v1/chat/completions", json={"model": "p1-model", "messages": [{"role": "user", "content": "hi"}]})
      self.assertEqual(r_def.json()["choices"][0]["message"]["content"], "abc")
      self.assertEqual(r_def.json()["choices"][0]["finish_reason"], "length")

    # 4. Parallel mode max_tokens=0 prefills into KV cache and emits 0 tokens
    events: list[tuple] = []
    class FakeAdapter:
      max_context = 64
      n_slots = 2
      def attach(self, req):
        req.n = 0
        req.state = Mock(slot=0)
        events.append(("attach", list(req.ids)))
        return True
      def prefill(self, req, end, *, replay=False):
        events.append(("prefill", end))
        return StepResult(tokens=[300], n=end)
      def decode(self, reqs): raise AssertionError("decode must not run for max_tokens=0")
      def release(self, req, *, keep):
        events.append(("release", keep, req.n))
        req.state = None
    p_srv = LLMServer(("127.0.0.1", 0), FakeAdapter(), "par-model", self.mock_tok, FallbackTemplate(self.mock_tok), n_slots=2)
    t = threading.Thread(target=p_srv.serve_forever, daemon=True)
    t.start()
    time.sleep(0.05)
    try:
      rp = req_lib.post(f"http://127.0.0.1:{p_srv.server_address[1]}/v1/chat/completions", json={
        "model": "par-model", "messages": [{"role": "user", "content": "warm cache"}], "max_tokens": 0,
      })
      dp = rp.json()
      self.assertEqual(rp.status_code, 200)
      self.assertIsNone(dp["choices"][0]["message"]["content"])
      self.assertEqual(dp["choices"][0]["finish_reason"], "length")
      self.assertEqual(dp["usage"]["completion_tokens"], 0)
      self.assertEqual(events, [("attach", [200, 201, 202]), ("prefill", 3), ("release", True, 3)])
    finally:
      p_srv.shutdown()
      p_srv.server_close()

  def test_p1_3_text_completions(self):
    import requests as req_lib
    base = f"http://127.0.0.1:{self.port}"
    self.set_output(" world!")
    r = req_lib.post(f"{base}/v1/completions", json={"model": "p1-model", "prompt": "Hello"})
    self.assertEqual(r.status_code, 200)
    d = r.json()
    self.assertTrue(d["id"].startswith("cmpl-"))
    self.assertEqual(d["object"], "text_completion")
    self.assertEqual(d["choices"][0]["text"], " world!")
    self.assertIsNone(d["choices"][0]["logprobs"])
    self.assertEqual(d["choices"][0]["finish_reason"], "stop")
    self.assertIn("timings", d)
    self.assertIn("system_fingerprint", d)

    # Streaming on /completions alias with token-id prompt
    self.set_output("ok")
    rs = req_lib.post(f"{base}/completions", json={"model": "p1-model", "prompt": [10, 11], "stream": True})
    self.assertEqual(rs.status_code, 200)
    self.assertIn("data: [DONE]", rs.text)
    chunks = [json.loads(l[6:]) for l in rs.text.splitlines() if l.startswith("data: ") and l != "data: [DONE]"]
    self.assertEqual("".join(c["choices"][0]["text"] for c in chunks if c["choices"]), "ok")
    self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")

  def test_p1_4_props_slots_tokenize_detokenize(self):
    import requests as req_lib
    base = f"http://127.0.0.1:{self.port}"
    props = req_lib.get(f"{base}/props").json()
    self.assertEqual(props["model_alias"], "p1-model")
    self.assertEqual(props["total_slots"], 1)
    self.assertEqual(props["modalities"], {"vision": False, "audio": False})
    self.assertEqual(props["n_ctx"], 128)
    self.assertIn("default_generation_settings", props)

    # Check /slots idle and busy
    self.assertEqual(req_lib.get(f"{base}/slots").json(), [{"id": 0, "is_processing": False, "n_ctx": 128}])
    entered, release = threading.Event(), threading.Event()
    def busy_gen(ids, **kwargs):
      entered.set()
      release.wait(3)
      yield 999
    with patch.object(self.mock_model, "generate", side_effect=busy_gen):
      th = threading.Thread(target=lambda: req_lib.post(f"{base}/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]}))
      th.start()
      try:
        self.assertTrue(entered.wait(2))
        self.assertTrue(req_lib.get(f"{base}/slots").json()[0]["is_processing"])
      finally:
        release.set()
        th.join(3)
    self.assertFalse(req_lib.get(f"{base}/slots").json()[0]["is_processing"])

    # /tokenize and /detokenize
    self.assertEqual(req_lib.post(f"{base}/tokenize", json={"content": "hello"}).json(), {"tokens": [200, 201, 202]})
    self.assertEqual(req_lib.post(f"{base}/detokenize", json={"tokens": [200, 201]}).json(), {"content": "Hello"})
    self.assertEqual(req_lib.post(f"{base}/tokenize", json={"content": 123}).status_code, 400)
    self.assertEqual(req_lib.post(f"{base}/detokenize", json={"tokens": ["bad"]}).status_code, 400)

  def test_p1_5_auth_head_reasoning_format_n_and_template_flags(self):
    import requests as req_lib
    base = f"http://127.0.0.1:{self.port}"

    # HEAD /health and /v1/health
    for ep in ("/health", "/v1/health"):
      rh = req_lib.head(f"{base}{ep}")
      self.assertEqual(rh.status_code, 200)
      self.assertEqual(rh.content, b"")
    self.assertEqual(req_lib.head(f"{base}/nope").status_code, 404)

    # X-Api-Key and case-insensitive Bearer auth
    with patch.object(self.server, "api_key", "secret123"):
      self.assertEqual(req_lib.get(f"{base}/v1/models").status_code, 401)
      self.assertEqual(req_lib.get(f"{base}/v1/models", headers={"X-Api-Key": "secret123"}).status_code, 200)
      self.assertEqual(req_lib.get(f"{base}/v1/models", headers={"Authorization": "bearer secret123"}).status_code, 200)
      self.assertEqual(req_lib.get(f"{base}/v1/models", headers={"X-Api-Key": "wrong"}).status_code, 401)

    # reasoning_format="none" skips think splitting
    self.set_output("<think>secret</think>answer")
    r_none = req_lib.post(f"{base}/v1/chat/completions", json={
      "messages": [{"role": "user", "content": "hi"}], "reasoning_format": "none",
    }).json()
    self.assertEqual(r_none["choices"][0]["message"]["content"], "<think>secret</think>answer")
    self.assertNotIn("reasoning_content", r_none["choices"][0]["message"])

    # Default reasoning reports completion_tokens_details.reasoning_tokens, logprobs=None, system_fingerprint
    self.set_output("<think>plan</think>answer")
    r_think = req_lib.post(f"{base}/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]}).json()
    self.assertEqual(r_think["choices"][0]["message"]["reasoning_content"], "plan")
    self.assertEqual(r_think["choices"][0]["message"]["content"], "answer")
    self.assertIsNone(r_think["choices"][0]["logprobs"])
    self.assertIn("system_fingerprint", r_think)
    self.assertGreater(r_think["usage"]["completion_tokens_details"]["reasoning_tokens"], 0)

    # n != 1 -> 400
    self.assertEqual(req_lib.post(f"{base}/v1/chat/completions", json={
      "messages": [{"role": "user", "content": "hi"}], "n": 2,
    }).status_code, 400)

    # response_format, add_generation_prompt, continue_final_message passthrough
    seen_kwargs: list[dict] = []
    def spy_render(messages, tools=None, **kwargs):
      seen_kwargs.append(dict(kwargs))
      return "prompt"
    with patch.object(self.server.template, "render", side_effect=spy_render):
      self.set_output("ok")
      r_rf = req_lib.post(f"{base}/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "pre"}],
        "response_format": {"type": "json_object"}, "continue_final_message": True,
      })
      self.assertEqual(r_rf.status_code, 200)
      self.assertEqual(seen_kwargs[-1]["response_format"], {"type": "json_object"})
      self.assertIs(seen_kwargs[-1]["add_generation_prompt"], False)
      self.assertIs(seen_kwargs[-1]["continue_final_message"], True)
    # Conflicting continue_final_message=True + add_generation_prompt=True -> 400
    self.assertEqual(req_lib.post(f"{base}/v1/chat/completions", json={
      "messages": [{"role": "user", "content": "hi"}], "continue_final_message": True, "add_generation_prompt": True,
    }).status_code, 400)

class TestServeCacheHitLog(unittest.TestCase):
  def test_format_cache_hit_alignment_and_colors(self):
    from tinygrad.helpers import ansilen, ansistrip
    from tinygrad.llm.serve import _format_cache_hit

    colors_seen: list[tuple[str, str|None]] = []
    def spy_color(text, color):
      colors_seen.append((text, color))
      return text

    with patch("tinygrad.llm.serve.colored", side_effect=spy_color):
      s_miss = _format_cache_hit(0, 555, "miss")
      s_low = _format_cache_hit(30, 100, "RAM")
      s_ram = _format_cache_hit(1582, 2137, "RAM")
      s_vram = _format_cache_hit(1966, 2137, "VRAM")
      s_full = _format_cache_hit(2136, 2137, "VRAM")
      s_fallback = _format_cache_hit(50, 100, "miss")
      s_edge80 = _format_cache_hit(80, 100, "VRAM")
      s_cow = _format_cache_hit(98, 100, "COW")

    self.assertEqual(s_miss, "cache:  0% (miss)")
    self.assertEqual(s_low, "cache: 30% (RAM) ")
    self.assertEqual(s_ram, "cache: 74% (RAM) ")
    self.assertEqual(s_vram, "cache: 92% (VRAM)")
    self.assertEqual(s_full, "cache:100% (VRAM)")
    self.assertEqual(s_fallback, "cache: 50% (VRAM)")
    self.assertEqual(s_edge80, "cache: 80% (VRAM)")
    self.assertEqual(s_cow, "cache: 98% (COW) ")
    self.assertEqual({len(s) for s in (s_miss, s_low, s_ram, s_vram, s_full, s_fallback, s_edge80, s_cow)}, {17})
    self.assertEqual([c for _, c in colors_seen], ["BLACK", "red", "yellow", "green", "green", "yellow", "green", "green"])

    # Real ANSI output preserves fixed visible column width
    real_lens = {ansilen(_format_cache_hit(c, t, s)) for c, t, s in ((0, 555, "miss"), (1582, 2137, "RAM"), (1966, 2137, "VRAM"))}
    self.assertEqual(real_lens, {17})
    self.assertEqual(ansistrip(_format_cache_hit(1582, 2137, "RAM")), "cache: 74% (RAM) ")

  def test_single_slot_cache_log_miss_and_vram(self):
    import requests as req_lib
    from tinygrad.helpers import ansistrip
    from tinygrad.llm.cli import FallbackTemplate
    from tinygrad.llm.serve import LLMServer

    mock_tok = Mock()
    mock_tok.encode = Mock(return_value=list(range(100, 110)))  # 10 prompt tokens
    mock_tok.decode = Mock(return_value="ok")
    mock_tok.stream_decoder = Mock(return_value=lambda tid=None: "ok" if tid is not None else "")
    mock_tok._special_tokens = {}
    mock_tok.preset = "llama3"
    mock_tok.bos_id = 1
    mock_tok.eos_id = 999
    mock_tok.eot_id = None
    mock_tok.is_end = Mock(side_effect=lambda tid: tid == 999)

    mock_model = Mock()
    mock_model.max_context = 64
    mock_model.generate = Mock(side_effect=lambda ids, **kwargs: iter([300, 999]))
    mock_model.get_start_pos = Mock(return_value=0)

    srv = LLMServer(("127.0.0.1", 0), mock_model, "single-log-model", mock_tok, FallbackTemplate(mock_tok))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    time.sleep(0.05)
    try:
      base = f"http://127.0.0.1:{srv.server_address[1]}"
      for start_pos, expected in ((0, "cache:  0% (miss)"), (8, "cache: 80% (VRAM)")):
        chunks: list[str] = []
        done_ev = threading.Event()
        def _cap(s, _chunks=chunks, _ev=done_ev):
          _chunks.append(s)
          if s.endswith("\n"): _ev.set()
        with patch.object(mock_model, "get_start_pos", return_value=start_pos),              patch("tinygrad.llm.serve.stderr_log", side_effect=_cap):
          r = req_lib.post(f"{base}/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
          self.assertEqual(r.status_code, 200)
          self.assertTrue(done_ev.wait(2))
        line = ansistrip("".join(chunks))
        i_in = line.index("in:")
        i_cache = line.index(expected)
        i_pf = line.index("pp:")
        self.assertLess(i_in, i_cache)
        self.assertLess(i_cache, i_pf)
    finally:
      srv.shutdown()
      th.join(5)
      srv.server_close()

  def test_parallel_cache_log_miss_vram_and_ram(self):
    import requests as req_lib
    from tinygrad.helpers import Context, ansistrip
    from tinygrad.llm.runner import RunnerAdapter
    from tinygrad.llm.scheduler import Scheduler
    from tinygrad.llm.serve import LLMServer, Request
    from test.null.test_llm_ram_cache import _make_paged_stateful_cpu_runner

    with Context(DEV="CPU"):
      runner, _, _, _, _, _ = _make_paged_stateful_cpu_runner(
        n_slots=2, num_pages=64, page_size=16, max_pages=32, max_context=512, chunk_sizes=(128,))

      class _ByteTok:
        eos_id, bos_id = 0, None
        _special_tokens: dict[str, int] = {}
        def encode(self, s:str) -> list[int]: return [max(1, ord(c)) for c in s]
        def decode(self, toks:list[int]) -> str: return "".join(chr(max(32, min(126, t))) for t in toks)
        def is_end(self, tid:int) -> bool: return tid == 0
        def stream_decoder(self): return lambda tid=None: "" if tid is None else self.decode([tid])

      class _Tmpl:
        def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
          s = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
          return s + ("<|im_start|>assistant\n" if add_generation_prompt else "")

      logs: list[str] = []
      log_ev = threading.Event()
      def _cap(s:str):
        logs.append(s)
        if "tot:" in s: log_ev.set()

      srv = LLMServer(("127.0.0.1", 0), runner, "par-log-model", _ByteTok(), _Tmpl(), n_slots=2, prefill_chunk=128, cache_ram_mb=4)
      th = threading.Thread(target=srv.serve_forever, daemon=True)
      th.start()
      time.sleep(0.05)
      try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        sys_text = "S" * 280
        with patch("tinygrad.llm.serve.stderr_log", side_effect=_cap):
          # 1. Cold miss: snapshots system prefix to RAM and fills slot 0 VRAM
          logs.clear(); log_ev.clear()
          r1 = req_lib.post(f"{base}/v1/chat/completions", json={
            "messages": [{"role": "system", "content": sys_text}, {"role": "user", "content": "first"}],
            "max_tokens": 2,
          }, timeout=10).json()
          self.assertIn("choices", r1)
          self.assertTrue(log_ev.wait(2))
          line1 = ansistrip("".join(logs))
          self.assertEqual(len(logs), 1)  # non-TTY emits one clean complete line per request
          self.assertLess(line1.index("in:"), line1.index("cache:  0% (miss)"))
          self.assertLess(line1.index("cache:  0% (miss)"), line1.index("pp:"))

          # 2. Multi-turn continuation of r1: hits slot 0 directly in VRAM (longer than RAM system prefix)
          logs.clear(); log_ev.clear()
          r1_reply = r1["choices"][0]["message"]["content"] or ""
          r2 = req_lib.post(f"{base}/v1/chat/completions", json={
            "messages": [
              {"role": "system", "content": sys_text}, {"role": "user", "content": "first"},
              {"role": "assistant", "content": r1_reply}, {"role": "user", "content": "followup"},
            ],
            "max_tokens": 2,
          }, timeout=10).json()
          self.assertIn("choices", r2)
          self.assertTrue(log_ev.wait(2))
          line2 = ansistrip("".join(logs))
          self.assertIn("(VRAM)", line2)
          self.assertLess(line2.index("in:"), line2.index("cache:"))
          self.assertLess(line2.index("cache:"), line2.index("pp:"))

          # 3. Sibling conversation sharing only system prefix: restores from RAM cache
          logs.clear(); log_ev.clear()
          r3 = req_lib.post(f"{base}/v1/chat/completions", json={
            "messages": [{"role": "system", "content": sys_text}, {"role": "user", "content": "second"}],
            "max_tokens": 2,
          }, timeout=10).json()
          self.assertIn("choices", r3)
          self.assertTrue(log_ev.wait(2))
          line3 = ansistrip("".join(logs))
          self.assertIn("(RAM) ", line3)
          self.assertLess(line3.index("in:"), line3.index("cache:"))
          self.assertLess(line3.index("cache:"), line3.index("pp:"))
      finally:
        srv.shutdown()
        th.join(5)
        srv.server_close()

      # 4. Cold-burst try_promote_from_ram also marks cache_source="RAM" on both Request and _SlotLease
      runner2, _, _, _, _, _ = _make_paged_stateful_cpu_runner(
        n_slots=2, num_pages=64, page_size=16, max_pages=32, max_context=512, chunk_sizes=(128,))
      adapter = RunnerAdapter(runner2, ram_cache_bytes=4 * 1024 * 1024)
      sched = Scheduler(adapter, prefill_chunk=128)
      sys_ids = [10 + (i % 50) for i in range(160)]
      req_a = Request(sys_ids + [71, 72, 73, 74], lambda: False, max_tokens=1, system_prefix_len=len(sys_ids))
      req_b = Request(sys_ids + [81, 82, 83, 84], lambda: False, max_tokens=1, system_prefix_len=len(sys_ids))
      sched.submit(req_a)
      sched.submit(req_b)
      while not (req_a.done and req_b.done):
        if not sched.step(): break
      self.assertEqual(req_a.cache_source, "miss")
      self.assertEqual(req_a.cached_tokens, 0)
      self.assertEqual(req_b.cache_source, "RAM")
      self.assertEqual(req_b.cached_tokens, len(sys_ids))

  def test_live_log_tty_inplace_and_concurrent(self):
    from tinygrad.helpers import ansistrip, colored
    from tinygrad.llm.serve import _LiveLog, _ansi_trunc
    out: list[str] = []
    with patch("tinygrad.llm.serve.stderr_log", side_effect=out.append):
      ll = _LiveLog(tty=True)
      r0, r1 = object(), object()
      ll.update(r0, "[slot 0] prefilling...")
      ll.update(r1, "[slot 1] prefilling...")
      ll.update(r0, "[slot 0] prefill:2100 tok/s  --  gen:  80 tok/s  --  out:   10")
      self.assertTrue(any("\x1b[2A\r\x1b[J" in chunk for chunk in out))
      ll.finish(r1, "[slot 1] DONE full line")
      self.assertEqual(len(ll.active), 1)
      self.assertIs(ll.active[0][0], r0)
      ll.finish(r0, "[slot 0] DONE full line")
      self.assertEqual(len(ll.active), 0)
      self.assertEqual(ll._drawn, 0)
    tr = _ansi_trunc(colored("hello world", "green"), 6)
    self.assertEqual(len(ansistrip(tr)), 6)
    self.assertTrue(ansistrip(tr).endswith("…"))

  def test_window_tg_sliding_3s_and_prep_includes_restore(self):
    import collections
    from tinygrad.helpers import ansistrip
    from tinygrad.llm.serve import Request, _window_rate, _window_tg

    # Sliding 3s window: fast burst (100 tok/s) for 3s, then slows to 20 tok/s for 3s
    h: collections.deque[tuple[float, int]] = collections.deque([(0.0, 1)])
    self.assertEqual(_window_tg(h, 0.0, 1), 0.0)
    h.append((1.0, 101))
    self.assertAlmostEqual(_window_tg(h, 1.0, 101), 100.0, places=3)
    h.append((2.0, 201))
    h.append((3.0, 301))
    self.assertAlmostEqual(_window_tg(h, 3.0, 301), 100.0, places=3)
    # Slow down to 20 tok/s for next 3s -> old 100 tok/s samples drop out of 3s window
    h.append((4.0, 321))
    h.append((5.0, 341))
    h.append((6.0, 361))
    self.assertAlmostEqual(_window_tg(h, 6.0, 361), 20.0, places=3)
    # Stall for 4s without new tokens -> drops to 0 tok/s
    self.assertEqual(_window_tg(h, 10.0, 361), 0.0)

    # Request.format_log_prefix adds restore_ms into prep
    r = Request([1, 2, 3], lambda: False, log_path="/v1/chat/completions", prep_ms=12.0, log_eff="high")
    self.assertIn("prep:   12 ms", ansistrip(r.format_log_prefix()))
    r.restore_ms += 188.0
    self.assertIn("prep:  200 ms", ansistrip(r.format_log_prefix()))

    # Sliding 3s window for live prefill progress (pp)
    ph: collections.deque[tuple[float, int]] = collections.deque([(0.0, 0)])
    ph.append((1.0, 2000))
    self.assertAlmostEqual(_window_rate(ph, 1.0, 2000), 2000.0, places=3)
    ph.append((2.0, 4000))
    ph.append((3.0, 6000))
    ph.append((4.0, 6800))
    ph.append((5.0, 7600))
    ph.append((6.0, 8400))
    self.assertAlmostEqual(_window_rate(ph, 6.0, 8400), 800.0, places=3)

  def test_media_queue_no_hol_blocking_and_immediate_slot0(self):
    from tinygrad import Context, Tensor
    from tinygrad.helpers import ansistrip
    from tinygrad.llm.runner import RunnerAdapter
    from tinygrad.llm.scheduler import Scheduler, Request as SchedulerRequest
    from tinygrad.llm.serve import LLMServer, Request
    from test.null.test_llm_ram_cache import _make_paged_stateful_cpu_runner

    class _DummyMMProj:
      device = "CPU"
      def encode_preprocessed(self, patches, gh, gw, sha=None):
        return Tensor.zeros(1, 2, 4, device="CPU"), 1, 2
    class _ByteTok:
      eos_id, bos_id = 0, None
      _special_tokens: dict[str, int] = {}
      def encode(self, s:str) -> list[int]: return [max(1, ord(c)) for c in s]
      def decode(self, toks:list[int]) -> str: return "".join(chr(max(32, min(126, t))) for t in toks)
      def is_end(self, tid:int) -> bool: return tid == 0
      def stream_decoder(self): return lambda tid=None: "" if tid is None else self.decode([tid])
    class _Tmpl:
      def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        return "".join(f"{m['role']}:{m['content']}" for m in messages)

    with Context(DEV="CPU"):
      # 1. reserve_slot0_for_media prefers slots 1..3 for text, protects warm media cache on slot 0,
      #    and still uses slot 0 as the 4th concurrent text slot.
      runner, _, _, _, _, _ = _make_paged_stateful_cpu_runner(
        n_slots=4, num_pages=64, page_size=16, max_pages=32, max_context=512, chunk_sizes=(16,))
      ad = RunnerAdapter(runner, ram_cache_bytes=4 * 1024 * 1024, reserve_slot0_for_media=True)
      r_t1 = SchedulerRequest([10, 11, 12, 13], max_tokens=2)
      r_t2 = SchedulerRequest([20, 21, 22, 23], max_tokens=2)
      r_t3 = SchedulerRequest([30, 31, 32, 33], max_tokens=2)
      r_t4 = SchedulerRequest([40, 41, 42, 43], max_tokens=2)
      self.assertTrue(ad.attach(r_t1)); self.assertEqual(r_t1.state.slot, 1)
      self.assertTrue(ad.attach(r_t2)); self.assertEqual(r_t2.state.slot, 2)
      self.assertTrue(ad.attach(r_t3)); self.assertEqual(r_t3.state.slot, 3)
      self.assertTrue(ad.can_run_media_on_slot0([1, 2, 3, 4]))
      self.assertTrue(ad.attach(r_t4)); self.assertEqual(r_t4.state.slot, 0)
      self.assertFalse(ad.can_run_media_on_slot0([1, 2, 3, 4]))
      for r in (r_t1, r_t2, r_t3, r_t4): ad.release(r, keep=False)
      # Warm media session on slot 0 must not be clobbered by a text request sharing its prefix when another slot is free.
      runner.slot_runners[0]._cached_tokens = [10, 11, 12, 13, 99]
      runner.slot_runners[0]._cached_media = ((4, 1, 2, "sha_img"),)
      r_t5 = SchedulerRequest([10, 11, 12, 13, 55], max_tokens=2)
      self.assertTrue(ad.attach(r_t5))
      self.assertNotEqual(r_t5.state.slot, 0)
      self.assertEqual(runner.slot_runners[0]._cached_media, ((4, 1, 2, "sha_img"),))
      ad.release(r_t5, keep=False)

      # 2. Live _serve_parallel: image request runs immediately on free slot 0 while slot 1 is actively decoding,
      #    resets M-RoPE in finally, and does not disturb slot 1 output!
      runner2, _, _, _, _, _ = _make_paged_stateful_cpu_runner(
        n_slots=4, num_pages=64, page_size=16, max_pages=32, max_context=512, chunk_sizes=(16,))
      mrope_calls: list[tuple] = []
      def _spy_mrope(pos, n):
        mrope_calls.append((pos, n))
      runner2.slot_runners[0]._set_mrope_fn = _spy_mrope

      # Capture reference output for the text request
      ref_runner, _, _, _, _, _ = _make_paged_stateful_cpu_runner(
        n_slots=4, num_pages=64, page_size=16, max_pages=32, max_context=512, chunk_sizes=(16,))
      ref_ad = RunnerAdapter(ref_runner, reserve_slot0_for_media=True)
      ref_sched = Scheduler(ref_ad, prefill_chunk=16)
      ref_req = SchedulerRequest([10, 11, 12, 13, 14, 15], max_tokens=16)
      ref_sched.submit(ref_req)
      while not ref_req.done: ref_sched.step()

      srv = LLMServer(("127.0.0.1", 0), runner2, "mock-mm", _ByteTok(), _Tmpl(),
                      n_slots=4, prefill_chunk=16, mmproj=_DummyMMProj(), cache_ram_mb=4)
      orig_gen = srv.generate
      media_ran_while_slot1_active = [False]
      def _wrapped_gen(req):
        if req.image_specs:
          media_ran_while_slot1_active[0] = (1 in srv._adapter.active)
          runner2.slot_runners[0]._mrope_dirty = True
          yield 42
          return
        yield from orig_gen(req)
      srv.generate = _wrapped_gen

      # Gate slot 1 decode slightly so the image request arrives mid-decode on slot 1
      ad2 = srv._ensure_parallel_adapter()
      orig_decode = ad2.decode
      slot1_decoding_ev = threading.Event()
      img_submitted_ev = threading.Event()
      def _gated_decode(reqs):
        res = orig_decode(reqs)
        if any(r.state is not None and r.state.slot == 1 for r in reqs) and not slot1_decoding_ev.is_set():
          slot1_decoding_ev.set()
          img_submitted_ev.wait(timeout=2.0)
        return res
      ad2.decode = _gated_decode

      th = threading.Thread(target=srv.serve_forever, daemon=True)
      th.start()
      try:
        t_req = Request([10, 11, 12, 13, 14, 15], lambda: False, max_tokens=16)
        srv.waiting.put(t_req)
        self.assertTrue(slot1_decoding_ev.wait(timeout=3.0))
        img_req = Request([20, 21, 22, 23], lambda: False, max_tokens=2,
                          image_specs=[(2, None, 1, 2, "sha_img_live")])
        srv.waiting.put(img_req)
        img_submitted_ev.set()

        # Drain image request output — must finish BEFORE or alongside slot 1 without hanging!
        img_toks = []
        while (tk := img_req.out.get(timeout=5.0)) is not None: img_toks.append(tk)
        t_toks = []
        while (tk := t_req.out.get(timeout=5.0)) is not None: t_toks.append(tk)
        self.assertEqual(img_toks, [42])
        self.assertTrue(media_ran_while_slot1_active[0], "image request should run on free slot 0 while slot 1 is active")
        self.assertIn((None, 0), mrope_calls, "M-RoPE must be reset to 1D in _run_media finally")
        self.assertFalse(runner2.slot_runners[0]._mrope_dirty)
        self.assertEqual(t_toks, ref_req.generated)

        # 3. When slot 0 IS busy, a queued image request MUST NOT HOL-block new text requests,
        #    and cancelling the queued image must prune it immediately!
        logs: list[str] = []
        cancel_ev = threading.Event()
        with patch("tinygrad.llm.serve.stderr_log", side_effect=lambda s: (logs.append(s), cancel_ev.set() if "cancelled while queued" in ansistrip(s) else None)):
          # Temporarily hold slot 0 out of free_slots to simulate slot 0 busy serving a 4th text session
          ad2.free_slots.remove(0)
          try:
            img_disc = [False]
            img_q = Request([30, 31, 32, 33], lambda: img_disc[0], max_tokens=2,
                            image_specs=[(2, None, 1, 2, "sha_img_queued")])
            text_after = Request([50, 51, 52, 53], lambda: False, max_tokens=4)
            srv.waiting.put(img_q)
            srv.waiting.put(text_after)
            # text_after MUST complete immediately on a free slot even while img_q is queued waiting for slot 0!
            after_toks = []
            while (tk := text_after.out.get(timeout=5.0)) is not None: after_toks.append(tk)
            self.assertEqual(len(after_toks), 4)
            # Now disconnect img_q while slot 0 is STILL busy — must be pruned immediately!
            img_disc[0] = True
            self.assertIsNone(img_q.out.get(timeout=3.0))
            self.assertTrue(cancel_ev.wait(timeout=2.0))
            self.assertIn("cancelled while queued", ansistrip("".join(logs)))
          finally:
            if 0 not in ad2.free_slots: ad2.free_slots.append(0)
      finally:
        srv.shutdown()
        th.join(5)
        srv.server_close()

  def test_mrope_setter_patch_slice_bit_exact(self):
    import numpy as np
    from tinygrad import Context, Tensor, dtypes
    from tinygrad.llm.mmproj import compute_mrope_table
    from tinygrad.llm.runner import make_mrope_setter

    with Context(DEV="CPU"):
      f_len, rope_dim, theta, secs = 256, 64, 1e7, (11, 11, 10)
      spans = [(10, 4, 8)]  # occupies [10, 42), delta = 32 - 8 = 24
      ref_1d = compute_mrope_table(f_len, (), rope_dim=rope_dim, sections=secs, theta=theta)
      ref_mr = compute_mrope_table(f_len, spans, rope_dim=rope_dim, sections=secs, theta=theta)

      frq = Tensor.zeros(f_len, rope_dim, dtype=dtypes.float32, device="CPU").realize()
      setter = make_mrope_setter([frq], f_len, rope_dim, theta, secs, initialized=False)
      setter(None, 0)
      np.testing.assert_allclose(frq.numpy(), ref_1d, atol=0.0, rtol=0.0)

      # Full multimodal prefill set + restore
      setter(spans, 64)
      np.testing.assert_allclose(frq.numpy()[:64], ref_mr[:64], atol=0.0, rtol=0.0)
      setter(None, 0)
      np.testing.assert_allclose(frq.numpy(), ref_1d, atol=0.0, rtol=0.0)

      # Fast decode slice strictly after image end (uses 1D shifted delta)
      lo, hi = setter.patch_slice(96, 160, spans)
      self.assertEqual((lo, hi), (96, 160))
      arr = frq.numpy()
      np.testing.assert_allclose(arr[lo:hi], ref_mr[lo:hi], atol=0.0, rtol=0.0)
      np.testing.assert_allclose(arr[:lo], ref_1d[:lo], atol=0.0, rtol=0.0)
      np.testing.assert_allclose(arr[hi:], ref_1d[hi:], atol=0.0, rtol=0.0)
      setter(None, 0)
      np.testing.assert_allclose(frq.numpy(), ref_1d, atol=0.0, rtol=0.0)

      # Slice overlapping image tail (uses exact 3D IMRoPE fallback)
      lo2, hi2 = setter.patch_slice(38, 80, spans)
      arr2 = frq.numpy()
      np.testing.assert_allclose(arr2[lo2:hi2], ref_mr[lo2:hi2], atol=0.0, rtol=0.0)
      np.testing.assert_allclose(arr2[:lo2], ref_1d[:lo2], atol=0.0, rtol=0.0)
      np.testing.assert_allclose(arr2[hi2:], ref_1d[hi2:], atol=0.0, rtol=0.0)
      setter(None, 0)
      np.testing.assert_allclose(frq.numpy(), ref_1d, atol=0.0, rtol=0.0)

  def test_media_interleaves_with_text_and_keeps_live_log(self):
    from tinygrad import Context, Tensor
    from tinygrad.llm.serve import LLMServer, Request
    from test.null.test_llm_ram_cache import _make_paged_stateful_cpu_runner

    class _DummyMMProj:
      device = "CPU"
      def encode_preprocessed(self, patches, gh, gw, sha=None):
        return Tensor.zeros(1, 2, 4, device="CPU"), 1, 2
    class _ByteTok:
      eos_id, bos_id = 0, None
      _special_tokens: dict[str, int] = {}
      def encode(self, s:str) -> list[int]: return [max(1, ord(c)) for c in s]
      def decode(self, toks:list[int]) -> str: return "".join(chr(max(32, min(126, t))) for t in toks)
      def is_end(self, tid:int) -> bool: return tid == 0
      def stream_decoder(self): return lambda tid=None: "" if tid is None else self.decode([tid])
    class _Tmpl:
      def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        return "".join(f"{m['role']}:{m['content']}" for m in messages)

    with Context(DEV="CPU"):
      runner, _, _, _, _, _ = _make_paged_stateful_cpu_runner(
        n_slots=4, num_pages=64, page_size=16, max_pages=32, max_context=512, chunk_sizes=(16,))
      mrope_state = [False]
      def _spy_mrope(spans, n=0):
        mrope_state[0] = bool(spans)
      patch_ranges: list[tuple[int, int]] = []
      def _spy_patch(lo, hi, spans):
        mrope_state[0] = True
        patch_ranges.append((lo, hi))
        return (lo, hi)
      _spy_mrope.patch_slice = _spy_patch
      runner.slot_runners[0]._set_mrope_fn = _spy_mrope

      srv = LLMServer(("127.0.0.1", 0), runner, "mock-mm-interleave", _ByteTok(), _Tmpl(),
                      n_slots=4, prefill_chunk=16, mmproj=_DummyMMProj(), cache_ram_mb=4)
      events: list[str] = []
      orig_gen = srv.generate
      def _slow_media_gen(req):
        if req.image_specs:
          req._media_mrope_spans = [(2, 1, 2)]
          runner.slot_runners[0]._mrope_dirty = True
          mrope_state[0] = True
          for k in range(32):
            events.append("M")
            time.sleep(0.02)
            yield 100 + k
          return
        yield from orig_gen(req)
      srv.generate = _slow_media_gen

      ad = srv._ensure_parallel_adapter()
      orig_decode = ad.decode
      text_saw_dirty_mrope = [False]
      def _spy_decode(reqs):
        if mrope_state[0]: text_saw_dirty_mrope[0] = True
        events.append("T")
        time.sleep(0.02)
        return orig_decode(reqs)
      ad.decode = _spy_decode

      th = threading.Thread(target=srv.serve_forever, daemon=True)
      th.start()
      try:
        t_req = Request([10, 11, 12, 13, 14, 15], lambda: False, max_tokens=20)
        img_req = Request([20, 21, 22, 23], lambda: False, max_tokens=32,
                          image_specs=[(2, None, 1, 2, "sha_img_interleave")])
        srv.waiting.put(t_req)
        srv.waiting.put(img_req)
        t_toks, m_toks = [], []
        while (tk := t_req.out.get(timeout=10.0)) is not None: t_toks.append(tk)
        while (tk := img_req.out.get(timeout=10.0)) is not None: m_toks.append(tk)
        self.assertEqual(len(t_toks), 20)
        self.assertEqual(m_toks, list(range(100, 132)))
        self.assertEqual(len(img_req.ids), 4, "media generation must never mutate req.ids")
        for lo, hi in patch_ranges:
          self.assertLessEqual(lo, 4 + 32, f"patch_slice lo={lo} drifted past prompt+gen")
        self.assertFalse(text_saw_dirty_mrope[0], "text decode must ALWAYS see 1D RoPE, never slot-0 mRoPE")
        self.assertFalse(mrope_state[0], "mRoPE must be restored to 1D after media finishes")
        transitions = sum(1 for a, b in zip(events, events[1:]) if a != b)
        self.assertGreaterEqual(transitions, 2, f"expected interleaved M/T bursts, got {''.join(events)}")
      finally:
        srv.shutdown()
        th.join(5)
        srv.server_close()

  def test_trace_bus_unix_socket_zero_overhead_and_pubsub(self):
    import os, socket, tempfile, requests as req_lib
    from tinygrad.helpers import Context
    from tinygrad.llm.serve import LLMServer
    from test.null.test_llm_ram_cache import _make_paged_stateful_cpu_runner

    class _ByteTok:
      eos_id, bos_id = 0, None
      _special_tokens: dict[str, int] = {}
      def encode(self, s:str) -> list[int]: return [max(1, ord(c)) for c in s]
      def decode(self, toks:list[int]) -> str: return "".join(chr(max(32, min(126, t))) for t in toks)
      def is_end(self, tid:int) -> bool: return tid == 0
      def stream_decoder(self): return lambda tid=None: "" if tid is None else self.decode([tid])
    class _Tmpl:
      def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)

    with tempfile.TemporaryDirectory() as td, Context(DEV="CPU"):
      sock_path = os.path.join(td, "trace.sock")
      runner, _, _, _, _, _ = _make_paged_stateful_cpu_runner(
        n_slots=2, num_pages=64, page_size=16, max_pages=32, max_context=512, chunk_sizes=(128,))
      srv = LLMServer(("127.0.0.1", 0), runner, "trace-model", _ByteTok(), _Tmpl(),
                      n_slots=2, prefill_chunk=128, cache_ram_mb=4, api_key="secret123", trace_sock=sock_path)
      th = threading.Thread(target=srv.serve_forever, daemon=True)
      th.start()
      time.sleep(0.05)
      try:
        self.assertFalse(srv.trace.has_subscribers)
        called = [False]
        srv.trace.emit_lazy("noop", lambda: (called.__setitem__(0, True), {})[1])
        self.assertFalse(called[0])

        cli = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        cli.settimeout(3.0)
        cli.connect(sock_path)
        f = cli.makefile("r", encoding="utf-8")
        hello = json.loads(f.readline())
        self.assertEqual(hello["event"], "hello")
        self.assertEqual(hello["model"], "trace-model")
        for _ in range(50):
          if srv.trace.has_subscribers: break
          time.sleep(0.01)
        self.assertTrue(srv.trace.has_subscribers)

        base = f"http://127.0.0.1:{srv.server_address[1]}"
        hdrs = {"Authorization": "Bearer secret123", "User-Agent": "opencode-test/1.0"}
        sys_txt = "S" * 160
        r1 = req_lib.post(f"{base}/v1/chat/completions", headers=hdrs, json={
          "messages": [{"role": "system", "content": sys_txt}, {"role": "user", "content": "A" * 100}],
          "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}],
          "max_tokens": 2,
        }, timeout=10)
        self.assertEqual(r1.status_code, 200)

        evts: list[dict] = []
        deadline = time.time() + 3.0
        while time.time() < deadline:
          ev = json.loads(f.readline())
          evts.append(ev)
          if ev["event"] == "req_done": break
        names = [e["event"] for e in evts]
        self.assertIn("req_received", names)
        self.assertIn("req_attached", names)
        self.assertIn("prefill_done", names)
        self.assertIn("req_done", names)
        for e in evts: self.assertNotIn("trace_error", e)
        done_ev = next(e for e in evts if e["event"] == "req_done")
        self.assertIsNotNone(done_ev.get("ram_used_mb"))
        recv = next(e for e in evts if e["event"] == "req_received")
        self.assertEqual(recv["headers"].get("Authorization"), "***")
        self.assertEqual(recv["headers"].get("User-Agent"), "opencode-test/1.0")
        self.assertEqual(recv["tool_names"], ["read_file"])

        # Also exercise tinygrad.llm.trace CLI (--snapshot and --json)
        import io, contextlib
        from tinygrad.llm.trace import main as trace_main
        cap = io.StringIO()
        with contextlib.redirect_stdout(cap):
          self.assertEqual(trace_main(["--sock", sock_path, "--snapshot", "--json"]), 0)
        snap = json.loads(cap.getvalue().strip())
        self.assertEqual(snap["event"], "hello")
        self.assertEqual(snap["model"], "trace-model")

        # Verify hello active_requests snapshot formatting includes mid-flight session/cache/tools/last_msg metadata
        from tinygrad.llm.trace import format_event
        rs_map: dict[str, str] = {}
        hello_fmt = format_event({
          "event": "hello", "model": "trace-model", "n_slots": 4, "max_context": 4096,
          "active_requests": [{"req_id": "abcd1234", "slot": 3, "eff": "high", "in": 500, "cached": 400, "cache_source": "COW",
                               "n": 510, "out": 10, "elapsed_s": 1.2, "session_id": "ses_xyz987654321", "sys_prefix_len": 120,
                               "n_messages": 8, "tools_count": 11, "last_msg": "hello from slot 3"}],
        }, rs_map)
        self.assertIn("ses=ses_xyz9876543", hello_fmt)
        self.assertIn("(COW)", hello_fmt)
        self.assertIn("sys=120 msgs=8 tools=11", hello_fmt)
        self.assertIn("last_msg='hello from slot 3'", hello_fmt)
        self.assertEqual(rs_map.get("abcd1234"), "ses_xyz987654321")

        # Verify prefix_diff formatting includes peer_n and peer_cps
        att_fmt = format_event({
          "event": "req_attached", "req_id": "abcd1234", "slot": 0, "cached_tokens": 100, "new_in": 900,
          "cache_pct": 10.0, "cache_source": "RAM", "restore_ms": 5.0, "mtp_ready": True, "active_slots": [0, 1],
          "kv_used_pages": 10, "kv_total_pages": 100,
          "prefix_diff": {"peer_slot": 1, "common_prefix": 950, "peer_len": 1000, "peer_n": 1000,
                          "peer_checkpoints": [600, 900], "req_at_div": "user", "peer_at_div": "asst"},
        }, rs_map)
        self.assertIn("peer_n=1000 peer_cps=[600, 900]", att_fmt)
        prog_fmt = format_event({"event": "req_progress", "req_id": "abcd1234", "slot": 1, "phase": "decoding",
                                 "out_tokens": 50, "tg_tok_s": 70.0, "mtp_pct": 84.5, "mtp_depth": 3, "elapsed_s": 1.0}, rs_map)
        self.assertIn("mtp=84.5%(d3)", prog_fmt)
        done_fmt = format_event({"event": "req_done", "req_id": "abcd1234", "slot": 1, "eff": "high",
                                 "cached_tokens": 100, "new_in": 10, "cache_pct": 90.9, "cache_source": "VRAM",
                                 "pp_tok_s": 500.0, "tg_tok_s": 70.0, "mtp_pct": 84.5, "mtp_avg_depth": 2.75,
                                 "out_tokens": 100, "total_ms": 1500.0, "finish_reason": "stop"}, rs_map)
        self.assertIn("mtp=84.5%(d2.8)", done_fmt)
        from tinygrad.llm.serve import _format_mtp_acc, _ANSI_RE
        self.assertIn("mtp: 85%(d3)", _ANSI_RE.sub("", _format_mtp_acc(20, 17, 3)))
        self.assertIn("mtp: 85%(d2.8)", _ANSI_RE.sub("", _format_mtp_acc(20, 17, 2.75)))

        # Exercise --match + --until-done waiting in background for a matching request
        cap2 = io.StringIO()
        rc_box = [-1]
        def _run_waiter():
          with contextlib.redirect_stdout(cap2):
            rc_box[0] = trace_main(["--sock", sock_path, "-m", "read_file", "--no-progress", "--until-done", "-t", "5"])
        wt = threading.Thread(target=_run_waiter, daemon=True)
        wt.start()
        time.sleep(0.05)
        r_w = req_lib.post(f"{base}/v1/chat/completions", headers=hdrs, json={
          "messages": [{"role": "system", "content": sys_txt}, {"role": "user", "content": "C" * 80}],
          "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}],
          "max_tokens": 2,
        }, timeout=10)
        self.assertEqual(r_w.status_code, 200)
        wt.join(5)
        self.assertEqual(rc_box[0], 0)
        self.assertIn("req_received", cap2.getvalue())
        self.assertIn("req_done", cap2.getvalue())

        # Disconnect subscriber -> must clean up without affecting subsequent requests
        f.close(); cli.close()
        r2 = req_lib.post(f"{base}/v1/chat/completions", headers=hdrs, json={
          "messages": [{"role": "system", "content": sys_txt}, {"role": "user", "content": "B" * 100}],
          "max_tokens": 2,
        }, timeout=10)
        self.assertEqual(r2.status_code, 200)
      finally:
        srv.shutdown()
        th.join(5)
        srv.server_close()
      self.assertFalse(os.path.exists(sock_path), "trace socket must be unlinked on shutdown")

class TestSamplingPenalties(unittest.TestCase):
  def test_presence_and_repetition_penalty_full_and_cands(self):
    import numpy as np
    from tinygrad.llm.runner import sample_logits, _cands_dist
    # Full logits: token 1 has highest logit (4.0), token 2 has 3.0, token 3 has -2.0
    logits = np.array([0.0, 4.0, 3.0, -2.0], dtype=np.float32)
    self.assertEqual(sample_logits(logits, temperature=0.0), 1)
    # presence_penalty=1.5 drops token 1 from 4.0 -> 2.5 < 3.0 => picks token 2
    self.assertEqual(sample_logits(logits, temperature=0.0, presence_penalty=1.5, pen_tokens={1}), 2)
    # repetition_penalty=2.0 divides positive logit 4.0 -> 2.0 < 3.0 => picks token 2
    self.assertEqual(sample_logits(logits, temperature=0.0, repetition_penalty=2.0, rep_tokens=[1]), 2)
    # Negative logits get multiplied by repetition_penalty (more negative)
    neg = np.array([-1.0, -1.2], dtype=np.float32)
    self.assertEqual(sample_logits(neg, temperature=0.0), 0)
    self.assertEqual(sample_logits(neg, temperature=0.0, repetition_penalty=1.5, rep_tokens=[0]), 1)

    # Packed uint32 top-K candidate representation (TOPK_SAMPLE=1)
    vals = np.array([4.0, 3.0, 1.0], dtype=np.float32)
    idxs = np.array([10, 20, 30], dtype=np.int32)
    cands = np.stack([vals.view(np.uint32), idxs.view(np.uint32)], axis=0)
    self.assertEqual(sample_logits(cands, temperature=0.0), 10)
    self.assertEqual(sample_logits(cands, temperature=0.0, presence_penalty=1.5, pen_tokens={10}), 20)
    self.assertEqual(sample_logits(cands, temperature=0.0, repetition_penalty=2.0, rep_tokens=[10]), 20)
    # Stochastic _cands_dist: token 20 probability must exceed token 10 after presence_penalty=1.5
    d_idxs, d_probs = _cands_dist(cands, temperature=1.0, presence_penalty=1.5, pen_tokens={10})
    pmap = {int(i): float(p) for i, p in zip(d_idxs, d_probs)}
    self.assertGreater(pmap[20], pmap[10])

  def test_cli_config_and_server_sampling_penalties(self):
    import threading, requests as req_lib
    from tinygrad.llm.serve import LLMServer
    from tinygrad.llm.cli import build_arg_parser, _coerce_config_defaults
    parser = build_arg_parser()
    valid_dests = {a.dest for a in parser._actions if a.dest != "help"}
    defs, _ = _coerce_config_defaults({"min_p": 0.01, "presence_penalty": 1.5, "repetition_penalty": 1.1}, valid_dests)
    self.assertAlmostEqual(defs["min_p"], 0.01)
    self.assertAlmostEqual(defs["presence_penalty"], 1.5)
    self.assertAlmostEqual(defs["repetition_penalty"], 1.1)
    # Alias repeat_penalty in TOML also works
    defs2, _ = _coerce_config_defaults({"repeat_penalty": 1.15}, valid_dests)
    self.assertAlmostEqual(defs2["repetition_penalty"], 1.15)

    # End-to-end HTTP server defaults, /props advertisement, per-request overrides, and validation
    seen_kwargs: list[dict] = []
    class FakeModel:
      max_context = 256
      def get_start_pos(self, ids): return 0
      def generate(self, ids, **kwargs):
        seen_kwargs.append(dict(kwargs))
        yield 1
    class _Tok:
      _special_tokens: dict[str, int] = {}
      def encode(self, s:str) -> list[int]: return [ord(c) for c in s] or [65]
      def decode(self, ids:list[int]) -> str: return "".join(chr(max(32, min(126, i))) for i in ids)
      def is_end(self, i:int) -> bool: return i == 0
      def stream_decoder(self): return lambda i=None: "" if i is None else chr(max(32, min(126, i)))
    tok = _Tok()
    class _Tmpl:
      def render(self, messages, **kw): return "".join(str(m.get("content", "")) for m in messages)
    srv = LLMServer(("127.0.0.1", 0), FakeModel(), "pen-model", tok, _Tmpl(),
                    default_temp=0.6, default_min_p=0.01, default_presence_penalty=1.5, default_repetition_penalty=1.1)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
      base = f"http://127.0.0.1:{srv.server_address[1]}"
      props = req_lib.get(f"{base}/props", timeout=5).json()
      params = props["default_generation_settings"]["params"]
      self.assertAlmostEqual(params["min_p"], 0.01)
      self.assertAlmostEqual(params["presence_penalty"], 1.5)
      self.assertAlmostEqual(params["repetition_penalty"], 1.1)
      # Default values flow to generate()
      r1 = req_lib.post(f"{base}/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}, timeout=5)
      self.assertEqual(r1.status_code, 200)
      self.assertAlmostEqual(seen_kwargs[-1]["presence_penalty"], 1.5)
      self.assertAlmostEqual(seen_kwargs[-1]["repetition_penalty"], 1.1)
      # Per-request overrides (including repeat_penalty alias)
      r2 = req_lib.post(f"{base}/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}],
                                                             "presence_penalty": 0.5, "repeat_penalty": 1.2, "max_tokens": 1}, timeout=5)
      self.assertEqual(r2.status_code, 200)
      self.assertAlmostEqual(seen_kwargs[-1]["presence_penalty"], 0.5)
      self.assertAlmostEqual(seen_kwargs[-1]["repetition_penalty"], 1.2)
      # Invalid repetition_penalty <= 0 returns 400
      r3 = req_lib.post(f"{base}/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}],
                                                             "repetition_penalty": 0.0, "max_tokens": 1}, timeout=5)
      self.assertEqual(r3.status_code, 400)
    finally:
      srv.shutdown(); th.join(5); srv.server_close()

  def test_dynamic_loop_guard_escalation_decay_and_false_positive_immunity(self):
    from tinygrad.llm.runner import _LoopGuard, _effective_penalties
    from tinygrad.llm.scheduler import Request as SchedReq
    from tinygrad.llm.cli import build_arg_parser, _coerce_config_defaults
    from tinygrad.llm.trace import format_event

    # 1. Healthy thinking + dense /proc/maps hex-range listing (6 repeated prefix/suffix tokens + 2 unique digits per 8-tok record)
    # Previously fooled 4-gram vel (~12%), but 8-gram vel stays high with zero pressure!
    g = _LoopGuard()
    gen = list(range(100, 260))
    for k in range(60):
      gen.extend([10, 11, 12, 13, 14, 15, 3000 + k * 2, 3001 + k * 2])
    pp, rp = g.sync(gen)
    self.assertEqual((g.level, pp, rp, g.triggers), (0, 0.0, 1.0, 0))
    self.assertEqual(g.peak_pressure, 0.0)
    self.assertGreater(g.min_vel_128, 90.0)

    # 1b. Short 5-token phrase loop STILL gets caught by 8-gram velocity -> L2
    g_short = _LoopGuard()
    short_seq = list(range(100, 240)) + [701, 702, 703, 704, 705] * 40
    self.assertEqual(g_short.sync(short_seq), (2.0, 1.12))
    self.assertTrue(g_short.last_reason.startswith("vel8_"))

    # 2. Long 200-token paragraph loop (like real 18K runaway) drives vel_128 -> 0% and escalates L1 -> L2
    para = list(range(5000, 5200))
    gen.extend(para)
    gen.extend(para)  # 2nd copy: vel_128 plunges to 0% -> pressure crosses 0.50 (L1) and 0.85 (L2)
    pp2, rp2 = g.sync(gen)
    self.assertEqual(g.level, 2)
    self.assertEqual((pp2, rp2), (2.0, 1.12))
    self.assertLess(g.min_vel_128, 5.0)
    self.assertTrue(g.last_reason.startswith("vel8_"))

    # 3. Fresh non-repeating tokens drain pressure back below 0.35 -> L0 (0.0, 1.0)
    gen.extend(range(9000, 9220))
    pp_after, rp_after = g.sync(gen)
    self.assertEqual((g.level, pp_after, rp_after), (0, 0.0, 1.0))

    # 4. _effective_penalties surgically targets ONLY repeated 4-gram tokens (not unique token 999)
    req = SchedReq([1, 2], loop_guard="active")
    req.generated = [999] + list(range(100, 240)) + para + para
    epp, erp, pen_t, rep_t = _effective_penalties(req)
    self.assertEqual((req.loop_guard_level, epp, erp), (2, 2.0, 1.12))
    self.assertIsNotNone(pen_t)
    self.assertNotIn(999, pen_t)   # non-looping token untouched!
    self.assertIn(5000, pen_t)     # looping paragraph token targeted!
    self.assertIsNotNone(rep_t)

    # 5. TOML config supports loop_guard = true/"shadow" and presence_penalty = "auto"/"shadow"
    parser = build_arg_parser()
    valid_dests = {a.dest for a in parser._actions if a.dest != "help"}
    self.assertEqual(_coerce_config_defaults({"loop_guard": True}, valid_dests)[0]["loop_guard"], "active")
    self.assertEqual(_coerce_config_defaults({"presence_penalty": "auto"}, valid_dests)[0]["loop_guard"], "active")
    self.assertEqual(_coerce_config_defaults({"presence_penalty": "shadow"}, valid_dests)[0]["loop_guard"], "shadow")
    self.assertEqual(_coerce_config_defaults({"loop_guard": "shadow"}, valid_dests)[0]["loop_guard"], "shadow")

    # 6. Shadow mode tracks pressure & velocity identically but applies ZERO penalty
    gs = _LoopGuard(shadow=True)
    self.assertEqual(gs.sync(list(range(100, 260)) + para + para), (0.0, 1.0))
    self.assertGreaterEqual(gs.peak_pressure, 0.85)
    self.assertGreaterEqual(gs.shadow_hits, 1)

    # 7. Think-only gating: </think> immediately resets L2 -> L0 and ignores loops outside <think>
    THINK_START, THINK_END = 90001, 90002
    gt = _LoopGuard(think_start_id=THINK_START, think_end_id=THINK_END, start_in_think=True)
    seq = list(range(100, 240)) + para + para
    gt.sync(seq)
    self.assertEqual(gt.level, 2)
    seq.append(THINK_END)
    self.assertEqual(gt.sync(seq), (0.0, 1.0))
    self.assertEqual((gt.level, gt.last_reason), (0, "end_think"))
    seq.extend(para * 3)
    self.assertEqual(gt.sync(seq), (0.0, 1.0))
    self.assertEqual(gt.level, 0)

    # 8. Trace CLI formats loop_guard (with P, vel, snippet) and loop_shadow
    lg_line = format_event({"event": "loop_guard", "req_id": "deadbeef", "slot": 1, "level": 2, "pp": 2.0, "rp": 1.12,
                            "pressure": 0.92, "vel_128": 0.0, "reason": "vel_0pct", "out_tokens": 900, "triggers": 2,
                            "snippet": "Okay, I'm confident. Final answer:"}, {})
    self.assertIn("P=0.92 vel=0.0%", lg_line)
    self.assertIn("Okay, I'm confident. Final answer:", lg_line)

  def test_cached_images_skip_vision_encode(self):
    """Images strictly before cache_start_pos must NOT call mmproj.encode_preprocessed; only new images past cache_start_pos are encoded."""
    from types import SimpleNamespace
    from tinygrad.llm.serve import LLMServer, Request

    enc_calls: list[str] = []
    mmproj = SimpleNamespace(
      cfg=SimpleNamespace(spatial_merge_size=2),
      encode_preprocessed=lambda patches, gh, gw, sha=None: (enc_calls.append(sha) or ("EMB", gh // 2, gw // 2)),
    )
    gen_seen_images: list = []
    class _FakeModel:
      max_context = 512
      def get_start_pos(self, ids, media_spans=()): return 120
      def generate(self, ids, **kw):
        gen_seen_images.append(kw.get("images"))
        yield 99
    tok = SimpleNamespace(is_end=lambda x: x == 99)
    srv = SimpleNamespace(_adapter=None, model=_FakeModel(), mmproj=mmproj, tok=tok, n_slots=1)

    # Image 1 ends at 10 + 4*4 = 26 <= 120 (cached!), Image 2 ends at 140 + 4*4 = 156 > 120 (new!)
    req = Request(
      ids=list(range(200)), disconnected=lambda: False, max_tokens=4,
      image_specs=[(10, "p1", 8, 8, "sha_cached"), (140, "p2", 8, 8, "sha_new")],
    )
    out = list(LLMServer.generate(srv, req))
    self.assertEqual(out, [])
    self.assertEqual(enc_calls, ["sha_new"])
    self.assertEqual(len(gen_seen_images), 1)
    self.assertIsNone(gen_seen_images[0][0][1])       # cached image passed emb=None
    self.assertEqual(gen_seen_images[0][1][1], "EMB") # new image was encoded
    self.assertEqual(req._media_mrope_spans, [(10, 4, 4), (140, 4, 4)])

if __name__ == '__main__':
  unittest.main()
