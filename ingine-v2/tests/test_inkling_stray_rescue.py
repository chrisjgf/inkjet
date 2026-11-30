"""Unit tests for Inkling 2 stray tool-call rescue (port of TensorFold patch 0050)."""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

# Allow running standalone on hosts without vLLM installed by stubbing the two
# tiny protocol/encoding imports when vLLM isn't present.
try:
    import vllm.renderers.inkling_encoding  # noqa: F401
except Exception:
    vllm_pkg = types.ModuleType("vllm")
    enc_mod = types.ModuleType("vllm.renderers.inkling_encoding")
    enc_mod.MESSAGE_MODEL = "<|message_model|>"
    enc_mod.CONTENT_THINKING = "<|content_thinking|>"
    enc_mod.CONTENT_TEXT = "<|content_text|>"
    enc_mod.CONTENT_INVOKE_TOOL_JSON = "<|content_invoke_tool_json|>"
    enc_mod.CONTENT_INVOKE_TOOL_TEXT = "<|content_invoke_tool_text|>"
    enc_mod.CONTENT_TOOL_ERROR = "<|content_tool_error|>"
    enc_mod.CONTENT_MODEL_END_SAMPLING = "<|content_model_end_sampling|>"
    enc_mod.END_MESSAGE = "<|end_message|>"
    proto_mod = types.ModuleType("vllm.entrypoints.generate.base.protocol")

    class _DeltaMessage:
        def __init__(self, reasoning=None, content=None, tool_calls=None):
            self.reasoning = reasoning
            self.content = content
            self.tool_calls = tool_calls or []

    proto_mod.DeltaMessage = _DeltaMessage
    sys.modules["vllm"] = vllm_pkg
    sys.modules["vllm.renderers"] = types.ModuleType("vllm.renderers")
    sys.modules["vllm.renderers.inkling_encoding"] = enc_mod
    sys.modules["vllm.entrypoints"] = types.ModuleType("vllm.entrypoints")
    sys.modules["vllm.entrypoints.generate"] = types.ModuleType("vllm.entrypoints.generate")
    sys.modules["vllm.entrypoints.generate.base"] = types.ModuleType("vllm.entrypoints.generate.base")
    sys.modules["vllm.entrypoints.generate.base.protocol"] = proto_mod

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import inkling_stray_rescue as sr  # noqa: E402


class _FakeReq:
    def __init__(self, tools=None, include_reasoning=True):
        self.tools = tools
        self.include_reasoning = include_reasoning


class _FakeEngine:
    vocab = {
        "<|message_model|>": 1,
        "<|content_thinking|>": 2,
        "<|content_text|>": 3,
        "<|end_message|>": 4,
    }


def test_header_rescue_matches_upstream():
    assert (
        sr.rescue_header("I'll look first.", "apis.api_docs.show_api_descriptions(app_name='amazon')")
        == "\n\n```python\nprint(apis.api_docs.show_api_descriptions(app_name='amazon'))\n```\n"
    )
    assert sr.rescue_header("", "x = f(1)\nprint(x)\n") == "```python\nx = f(1)\nprint(x)\n```\n"
    assert sr.rescue_header("ok\n", "print(1)") == "\n```python\nprint(1)\n```\n"
    assert sr.rescue_header("Now.", "apis.x.y(a=1)\n```") == "\n\n```python\nprint(apis.x.y(a=1))\n```\n"
    assert sr.rescue_header("Now.", "code\nprint(apis.x())") == "\n\n```python\nprint(apis.x())\n```\n"
    for text in ("Sure, here it is", "code\n```python\nprint(1)\n```", "  ", "Let me look."):
        assert sr.rescue_header("x", text) is None


def test_named_call_rescue_matches_upstream():
    cases = [
        ("python", '{"name":"python","args":{"code":"print(2)"}}', "\n\n```python\nprint(2)\n```\n"),
        ("bash", '{"name":"bash","args":{"command":"ls /tmp"}}', "\n\n```bash\nls /tmp\n```\n"),
        ("shell", '{"name":"shell","args":{"command":"print(apis.x())"}}', "\n\n```python\nprint(apis.x())\n```\n"),
        ("code", '{"name":"code","args":{"language":"python","code":"a = 1\\nprint(a)"}}', "\n\n```python\na = 1\nprint(a)\n```\n"),
        ("ipython", '{"name":"ipython","args":{"snippet":"print(3)"}}', "\n\n```python\nprint(3)\n```\n"),
        ("bash", '{"name"""bash","args":{"command":"print(apis.y(app_name=\'a\'))"}}', "\n\n```python\nprint(apis.y(app_name='a'))\n```\n"),
    ]
    for named, payload, expected in cases:
        assert sr.rescue_call("I'll check.", named, payload) == expected


def test_non_code_call_and_fenced_payload():
    w = '{"name":"write","args":{"file_path":"/tmp/a","content":"x"}}'
    assert sr.rescue_call("Done.", "write", w) == (
        f"\n\n(tool call `write` not run: this request declares no tools)\n{w}\n"
    )
    q = '{"name":"search","args":{"input":"cats"}}'
    assert sr.rescue_call("", "search", q) == (
        f"(tool call `search` not run: this request declares no tools)\n{q}\n"
    )
    assert sr.rescue_call("x", "write", '{"name":"write","args":{"content":"```python\nprint(1)\n```"}}') is None
    e = '{"name":"write","args":{"content":"```python\\nprint(1)\\n```"}}'
    assert sr.rescue_call("x", "write", e) == (
        f"\n\n(tool call `write` not run: this request declares no tools)\n{e}\n"
    )


def test_looks_python_and_bare_call():
    for s in ("print(1)", "apis.a.b(c=1)", "x = 1", "x[0] = 2", "import os", "total += 3", "for i in range(3):"):
        assert sr.looks_python(s), s
    for s in ("Hello there", "a == b", "ls -la /tmp", "cd /tmp && ls", "code", "Sure (yes)"):
        assert not sr.looks_python(s), s
    assert sr.bare_call("apis.x.y(a='(', b=[1, 2])")
    assert sr.bare_call("f(')')")
    for s in ("f(1) + g(2)", "print(f(1))", "x = f(1)", "f(1)\ng(2)", "f(')'"):
        assert not sr.bare_call(s), s


def test_streaming_equals_non_streaming_across_chunk_sizes():
    samples = [
        "<|content_thinking|>think<|end_message|><|message_model|><|content_text|>I will look first.<|end_message|><|message_model|>apis.api_docs.show(x=1)<|end_message|>",
        "<|content_thinking|>think<|end_message|><|message_model|><|content_text|>I will check.<|end_message|><|message_model|>python<|content_invoke_tool_json|>{\"name\":\"python\",\"args\":{\"code\":\"print(2)\"}}<|end_message|>",
        "<|content_thinking|>think<|end_message|><|message_model|><|content_text|>Done.<|end_message|><|message_model|>write<|content_invoke_tool_json|>{\"name\":\"write\",\"args\":{\"file_path\":\"/tmp/a\",\"content\":\"x\"}}<|end_message|>",
        "<|content_thinking|>think<|end_message|><|message_model|>python<|content_invoke_tool_json|>{\"name\":\"python\",\"args\":{\"code\":\"print(9)\"}}<|end_message|>",
        "<|content_thinking|>think<|end_message|><|message_model|>print(42)<|end_message|>",
        "<|content_thinking|>think<|end_message|><|message_model|><|content_text|>Normal text with <|not_a_marker|> and 1 < 2.<|end_message|>",
    ]
    req = _FakeReq(tools=None)
    for raw in samples:
        full_r, full_c, full_tcs = sr.parse_full_no_tools(raw, req, _FakeEngine.vocab)
        assert full_tcs == []
        for step in (1, 3, 7, 19):
            eng = _FakeEngine()
            chunks = [raw[i : i + step] for i in range(0, len(raw), step)]
            acc_r, acc_c = [], []
            for idx, ch in enumerate(chunks):
                dm = sr.parse_delta_no_tools(eng, ch, req, finished=(idx == len(chunks) - 1))
                if dm is not None:
                    if dm.reasoning:
                        acc_r.append(dm.reasoning)
                    if dm.content:
                        acc_c.append(dm.content)
            assert ("".join(acc_r).rstrip() or None) == full_r, (step, raw)
            assert ("".join(acc_c) or None) == full_c, (step, raw)


def test_bypass_when_tools_declared_or_disabled():
    raw = "<|content_thinking|>t<|end_message|><|message_model|>python<|content_invoke_tool_json|>{\"name\":\"python\",\"args\":{\"code\":\"print(1)\"}}<|end_message|>"
    req_with_tools = _FakeReq(tools=[{"type": "function", "function": {"name": "python"}}])
    assert sr.parse_full_no_tools(raw, req_with_tools, _FakeEngine.vocab) is None
    assert sr.parse_delta_no_tools(_FakeEngine(), raw, req_with_tools, finished=True) is sr.PASSTHROUGH

    os.environ["INKLING2_STRAY_CALL_RESCUE"] = "0"
    try:
        req_no_tools = _FakeReq(tools=None)
        assert sr.parse_full_no_tools(raw, req_no_tools, _FakeEngine.vocab) is None
        assert sr.parse_delta_no_tools(_FakeEngine(), raw, req_no_tools, finished=True) is sr.PASSTHROUGH
    finally:
        os.environ.pop("INKLING2_STRAY_CALL_RESCUE", None)


if __name__ == "__main__":
    test_header_rescue_matches_upstream()
    test_named_call_rescue_matches_upstream()
    test_non_code_call_and_fenced_payload()
    test_looks_python_and_bare_call()
    test_streaming_equals_non_streaming_across_chunk_sizes()
    test_bypass_when_tools_declared_or_disabled()
    print("ALL_STRAY_RESCUE_UNIT_TESTS_PASS")
