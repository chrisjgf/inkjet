"""Inkling 2 stray tool-call rescue for requests that declare no tools.

Port of TensorFold patch 0050 (`inkling_stray.zig`, originally by professorpalmer /
kintsugi-method, shipped in MiaAI-Lab Inkling-2-Mini v3.5) to vLLM's Inkling parser.

When a chat completion request declares no tools (`request.tools` is empty/None),
Inkling 2 Mini still occasionally emits its code inside a tool-call block:
  1. A header-only block: `<|message_model|>apis.foo(x=1)<|end_message|>`
  2. A named tool block:  `<|message_model|>python<|content_invoke_tool_json|>{"name":"python","args":{"code":"..."}}<|end_message|>`

In stock vLLM, (1) is glued onto the preceding sentence with no code fence, and (2)
is parsed as a tool call and then dropped when `tool_choice == "none"`, losing the
model's code completely. This module rescues both into runnable fenced code blocks
(or a clear one-line note for non-code calls) identically across streaming and
non-streaming paths. Requests with declared `tools` bypass this module completely.

Toggle: `INKLING2_STRAY_CALL_RESCUE=0` disables rescue and restores stock vLLM output.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from vllm.entrypoints.generate.base.protocol import DeltaMessage
from vllm.renderers.inkling_encoding import (
    CONTENT_INVOKE_TOOL_JSON,
    CONTENT_INVOKE_TOOL_TEXT,
    CONTENT_MODEL_END_SAMPLING,
    CONTENT_TEXT,
    CONTENT_THINKING,
    CONTENT_TOOL_ERROR,
    END_MESSAGE,
    MESSAGE_MODEL,
)

logger = logging.getLogger(__name__)

# Sentinel returned by streaming hook when rescue is disabled / not applicable.
PASSTHROUGH = object()

CODE_KEYS = ("code", "python", "script", "source", "command", "cmd", "input")
PYTHON_NAMES = frozenset(
    {
        "python",
        "ipython",
        "py",
        "code",
        "code_block",
        "code_interpreter",
        "execute_code",
        "run_code",
        "run_python",
        "python_exec",
        "exec",
        "execute",
        "jupyter",
        "repl",
    }
)
SHELL_NAMES = frozenset(
    {
        "bash",
        "shell",
        "sh",
        "zsh",
        "terminal",
        "run_shell_command",
        "shell_command",
        "run_command",
        "execute_command",
    }
)
_PYTHON_LANGS = frozenset({"python", "py", "python3"})
_SHELL_LANGS = frozenset({"bash", "sh", "shell", "zsh"})
_PYTHON_STARTS = (
    "print(",
    "import ",
    "from ",
    "def ",
    "class ",
    "for ",
    "while ",
    "if ",
    "with ",
    "try:",
    "return ",
    "async ",
    "await ",
    "#",
    "@",
)

_MARKERS: tuple[str, ...] = (
    CONTENT_MODEL_END_SAMPLING,
    CONTENT_INVOKE_TOOL_JSON,
    CONTENT_INVOKE_TOOL_TEXT,
    CONTENT_TOOL_ERROR,
    CONTENT_THINKING,
    MESSAGE_MODEL,
    CONTENT_TEXT,
    END_MESSAGE,
)
_MAX_MARKER_LEN = max(len(m) for m in _MARKERS)
_MARKER_PREFIXES: frozenset[str] = frozenset(
    m[:i] for m in _MARKERS for i in range(1, len(m))
)


def is_rescue_enabled() -> bool:
    val = os.environ.get("INKLING2_STRAY_CALL_RESCUE", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


def _sep(tail: str) -> str:
    if not tail or tail.endswith("\n\n"):
        return ""
    return "\n" if tail.endswith("\n") else "\n\n"


def _fenced(tail: str, lang: str, code: str) -> str:
    return f"{_sep(tail)}```{lang}\n{code.rstrip(' \t\r\n')}\n```\n"


def has_fence(s: str) -> bool:
    """True when `s` holds a real multi-line fenced block: ```lang\\n...```."""
    pos = 0
    while True:
        at = s.find("```", pos)
        if at < 0:
            return False
        i = at + 3
        while i < len(s) and (s[i].isalnum() or s[i] in "_-+"):
            i += 1
        if i < len(s) and s[i] == "\n" and s.find("```", i) >= 0:
            return True
        pos = at + 3


def is_identifier(s: str) -> bool:
    if not s or not (s[0].isalpha() or s[0] == "_"):
        return False
    return all(c.isalnum() or c in "_-." for c in s)


def _dotted(s: str) -> int:
    i = 0
    n = len(s)
    while True:
        if i >= n or not (s[i].isalpha() or s[i] == "_"):
            return i - 1 if i > 0 and s[i - 1] == "." else i
        while i < n and (s[i].isalnum() or s[i] == "_"):
            i += 1
        if i < n and s[i] == ".":
            i += 1
        else:
            return i


def looks_python(text: str) -> bool:
    nl = text.find("\n")
    first = (text if nl < 0 else text[:nl]).strip(" \t\r")
    if any(first.startswith(p) for p in _PYTHON_STARTS):
        return True
    n = _dotted(first)
    if n == 0 or n >= len(first):
        return False
    if first[n] in "([":
        return True
    i = n
    while i < len(first) and first[i] == " ":
        i += 1
    if i + 1 < len(first) and first[i] in "+-*/%|&" and first[i + 1] == "=":
        return True
    return i < len(first) and first[i] == "=" and (i + 1 >= len(first) or first[i + 1] != "=")


def bare_call(body: str) -> bool:
    """Single-line call `a.b(...)` whose first `(` closes at the last character."""
    if "\n" in body or body.startswith("print("):
        return False
    n = _dotted(body)
    if n == 0 or n >= len(body) or body[n] != "(" or body[-1] != ")":
        return False
    depth = 0
    i = n
    end = len(body)
    while i < end:
        c = body[i]
        if c in "'\"":
            i += 1
            while i < end and body[i] != c:
                i += 2 if body[i] == "\\" else 1
            if i >= end:
                return False
            i += 1
            continue
        if c in "([{":
            depth += 1
        elif c in ")]}":
            if depth == 0:
                return False
            depth -= 1
            if depth == 0:
                return i == end - 1
        i += 1
    return False


@dataclass(frozen=True)
class _FoundCode:
    key: str
    code: str
    lang: str | None = None


def _string_after(s: str, key: str) -> str | None:
    """Decode the JSON string value after the first `"key":` in `s`."""
    quoted = f'"{key}"'
    pos = 0
    n = len(s)
    while True:
        at = s.find(quoted, pos)
        if at < 0:
            return None
        pos = at + len(quoted)
        i = pos
        while i < n and s[i].isspace():
            i += 1
        if i >= n or s[i] != ":":
            continue
        i += 1
        while i < n and s[i].isspace():
            i += 1
        if i >= n or s[i] != '"':
            continue
        j = i + 1
        while j < n and s[j] != '"':
            j += 2 if s[j] == "\\" else 1
        if j >= n:
            return None
        try:
            val = json.loads(s[i : j + 1])
        except Exception:
            return None
        if isinstance(val, str):
            return val
    return None


def _strict_extract(payload: str, code_tool: bool) -> _FoundCode | None:
    try:
        doc = json.loads(payload)
    except Exception:
        return None
    if not isinstance(doc, dict):
        return None
    args = None
    for wrapper_key in ("args", "arguments", "parameters"):
        cand = doc.get(wrapper_key)
        if isinstance(cand, dict):
            args = cand
            break
    if args is None:
        return None
    lang_raw = args.get("language")
    lang = lang_raw if isinstance(lang_raw, str) else None
    for k in CODE_KEYS:
        v = args.get(k)
        if isinstance(v, str):
            return _FoundCode(key=k, code=v, lang=lang)
    if code_tool and len(args) == 1:
        only_val = next(iter(args.values()))
        if isinstance(only_val, str):
            return _FoundCode(key="", code=only_val, lang=lang)
    return None


def _lenient_extract(payload: str) -> _FoundCode | None:
    lang = _string_after(payload, "language")
    for k in CODE_KEYS:
        v = _string_after(payload, k)
        if v is not None:
            return _FoundCode(key=k, code=v, lang=lang)
    return None


def _choose_language(tool: str, found: _FoundCode) -> str:
    if found.lang:
        low = found.lang.lower()
        if low in _PYTHON_LANGS:
            return "python"
        if low in _SHELL_LANGS:
            return "bash"
    tlow = tool.lower()
    if tlow in PYTHON_NAMES:
        return "python"
    shell = tlow in SHELL_NAMES or found.key in ("command", "cmd")
    return "bash" if (shell and not looks_python(found.code.strip(" \t\r\n"))) else "python"


def rescue_header(before_tail: str, text: str) -> str | None:
    """Rescue a header-only `<|message_model|>...<|end_message|>` block as fenced Python."""
    body = text.strip(" \t\r\n")
    nl = body.find("\n")
    if nl >= 0 and body[:nl].strip(" \t\r").lower() in PYTHON_NAMES:
        body = body[nl + 1 :].strip(" \t\r\n")
    if has_fence(body):
        return None
    if body.count("```") == 1 and body.endswith("```"):
        body = body[:-3].rstrip(" \t\r\n")
    if not body or "```" in body or not looks_python(body):
        return None
    code = f"print({body})" if bare_call(body) else body
    return _fenced(before_tail, "python", code)


def rescue_call(before_tail: str, named: str, payload: str) -> str | None:
    """Rescue a `<|message_model|>NAME<|content_invoke_tool_json|>PAYLOAD` block."""
    if has_fence(payload):
        return None
    tool = named.strip(" \t\r\n")
    if not is_identifier(tool):
        tool = _string_after(payload, "name") or ""
    tlow = tool.lower()
    code_tool = tlow in PYTHON_NAMES or tlow in SHELL_NAMES
    found = _strict_extract(payload, code_tool) or _lenient_extract(payload)
    if found is not None and found.code.strip(" \t\r\n"):
        known_key = found.key not in ("input", "")
        if code_tool or known_key:
            return _fenced(before_tail, _choose_language(tool, found), found.code)
    if tool:
        note = f"(tool call `{tool}` not run: this request declares no tools)\n"
    else:
        note = "(tool call not run: this request declares no tools)\n"
    return f"{_sep(before_tail)}{note}{payload}\n"


class InklingStrayRescueParser:
    """Incremental + full parser for Inkling replies when a request declares no tools.

    Guarantees streaming output == non-streaming output byte-for-byte.
    """

    REASONING = "reasoning"
    CONTENT = "content"
    HEADER = "header"
    TOOL_JSON = "tool_json"

    def __init__(self, initial_state: str = HEADER) -> None:
        self.state = initial_state
        self._carry = ""
        self._header_buf = ""
        self._tool_header = ""
        self._tool_buf = ""
        self._content_tail = ""
        self.rescued_count = 0

    def _emit_content(self, out_c: list[str], chunk: str) -> None:
        if not chunk:
            return
        out_c.append(chunk)
        combined = self._content_tail + chunk
        self._content_tail = combined[-2:]

    def _flush_header_as_block(self, out_c: list[str]) -> None:
        raw = self._header_buf
        self._header_buf = ""
        if not raw:
            return
        rescued = rescue_header(self._content_tail, raw)
        if rescued is not None:
            self.rescued_count += 1
            self._emit_content(out_c, rescued)
        else:
            self._emit_content(out_c, raw)

    def _flush_tool_json(self, out_c: list[str]) -> None:
        named = self._tool_header
        payload = self._tool_buf
        self._tool_header = ""
        self._tool_buf = ""
        if not payload and not named:
            return
        rescued = rescue_call(self._content_tail, named, payload)
        if rescued is not None:
            self.rescued_count += 1
            self._emit_content(out_c, rescued)
        else:
            self._emit_content(out_c, payload)

    def _push_text(self, text: str, out_r: list[str], out_c: list[str]) -> None:
        if not text:
            return
        if self.state == self.REASONING:
            out_r.append(text)
        elif self.state == self.CONTENT:
            self._emit_content(out_c, text)
        elif self.state == self.HEADER:
            self._header_buf += text
        elif self.state == self.TOOL_JSON:
            self._tool_buf += text

    def _handle_marker(self, marker: str, out_r: list[str], out_c: list[str]) -> None:
        if self.state == self.TOOL_JSON:
            self._flush_tool_json(out_c)
            if marker in (END_MESSAGE, CONTENT_MODEL_END_SAMPLING, CONTENT_TEXT, CONTENT_INVOKE_TOOL_TEXT, CONTENT_TOOL_ERROR):
                self.state = self.CONTENT
            elif marker == MESSAGE_MODEL:
                self.state = self.HEADER
                self._header_buf = ""
            elif marker == CONTENT_THINKING:
                self.state = self.REASONING
            elif marker == CONTENT_INVOKE_TOOL_JSON:
                self.state = self.TOOL_JSON
            return

        if self.state == self.HEADER:
            if marker == CONTENT_THINKING:
                self._header_buf = ""
                self.state = self.REASONING
            elif marker in (CONTENT_TEXT, CONTENT_INVOKE_TOOL_TEXT, CONTENT_TOOL_ERROR):
                self._header_buf = ""
                self.state = self.CONTENT
            elif marker == CONTENT_INVOKE_TOOL_JSON:
                self._tool_header = self._header_buf
                self._header_buf = ""
                self._tool_buf = ""
                self.state = self.TOOL_JSON
            elif marker == MESSAGE_MODEL:
                self._flush_header_as_block(out_c)
                self.state = self.HEADER
            elif marker in (END_MESSAGE, CONTENT_MODEL_END_SAMPLING):
                self._flush_header_as_block(out_c)
                self.state = self.CONTENT
            return

        if self.state == self.REASONING:
            if marker == CONTENT_THINKING:
                return
            if marker in (END_MESSAGE, CONTENT_MODEL_END_SAMPLING, CONTENT_TEXT, CONTENT_INVOKE_TOOL_TEXT, CONTENT_TOOL_ERROR):
                self.state = self.CONTENT
            elif marker == MESSAGE_MODEL:
                self.state = self.HEADER
                self._header_buf = ""
            elif marker == CONTENT_INVOKE_TOOL_JSON:
                self._tool_header = ""
                self._tool_buf = ""
                self.state = self.TOOL_JSON
            return

        # self.state == self.CONTENT
        if marker == MESSAGE_MODEL:
            self.state = self.HEADER
            self._header_buf = ""
        elif marker == CONTENT_THINKING:
            self.state = self.REASONING
        elif marker == CONTENT_INVOKE_TOOL_JSON:
            self._tool_header = ""
            self._tool_buf = ""
            self.state = self.TOOL_JSON
        # CONTENT_TEXT / CONTENT_INVOKE_TOOL_TEXT / CONTENT_TOOL_ERROR / END_MESSAGE / END_SAMPLING stay in CONTENT

    def feed(self, chunk: str, *, finished: bool = False) -> tuple[str, str]:
        data = self._carry + chunk
        self._carry = ""
        out_r: list[str] = []
        out_c: list[str] = []

        i = 0
        n = len(data)
        while i < n:
            lt = data.find("<|", i)
            if lt < 0:
                # Check if data ends with "<" (possible start of "<|...")
                if not finished and data.endswith("<"):
                    self._push_text(data[i : n - 1], out_r, out_c)
                    self._carry = "<"
                else:
                    self._push_text(data[i:], out_r, out_c)
                break

            if lt > i:
                self._push_text(data[i:lt], out_r, out_c)

            matched = None
            for m in _MARKERS:
                if data.startswith(m, lt):
                    matched = m
                    break
            if matched is not None:
                self._handle_marker(matched, out_r, out_c)
                i = lt + len(matched)
                continue

            rem = data[lt:]
            if not finished and len(rem) < _MAX_MARKER_LEN and rem in _MARKER_PREFIXES:
                self._carry = rem
                break

            # Not a known Inkling marker; emit "<|" literally and advance.
            self._push_text("<|", out_r, out_c)
            i = lt + 2

        if finished:
            if self._carry:
                self._push_text(self._carry, out_r, out_c)
                self._carry = ""
            if self.state == self.HEADER:
                self._flush_header_as_block(out_c)
            elif self.state == self.TOOL_JSON:
                self._flush_tool_json(out_c)
            if self.rescued_count > 0:
                logger.info(
                    "inkling2: rescued %d stray tool-call block(s) on request with no tools",
                    self.rescued_count,
                )

        return "".join(out_r), "".join(out_c)


def initial_state_from_prompt(
    vocab: dict[str, int],
    prompt_token_ids: Sequence[int] | None,
) -> str:
    if not prompt_token_ids:
        return InklingStrayRescueParser.HEADER
    thinking_id = vocab.get(CONTENT_THINKING)
    text_id = vocab.get(CONTENT_TEXT)
    model_id = vocab.get(MESSAGE_MODEL)
    special_ids = {
        vocab[t]
        for t in _MARKERS
        if t in vocab
    }
    for token_id in reversed(prompt_token_ids):
        if token_id == thinking_id:
            return InklingStrayRescueParser.REASONING
        if token_id == text_id:
            return InklingStrayRescueParser.CONTENT
        if token_id == model_id:
            return InklingStrayRescueParser.HEADER
        if token_id in special_ids:
            break
    return InklingStrayRescueParser.HEADER


def parse_full_no_tools(
    model_output: str,
    request: Any,
    vocab: dict[str, int],
    prompt_token_ids: Sequence[int] | None = None,
) -> tuple[str | None, str | None, list[Any]] | None:
    if not is_rescue_enabled() or getattr(request, "tools", None):
        return None
    init_state = initial_state_from_prompt(vocab, prompt_token_ids)
    parser = InklingStrayRescueParser(initial_state=init_state)
    r_text, c_text = parser.feed(model_output, finished=True)
    r_out = r_text.rstrip() or None
    c_out = c_text if c_text else None
    if not getattr(request, "include_reasoning", True):
        r_out = None
    return r_out, c_out, []


def parse_delta_no_tools(
    engine: Any,
    delta_text: str,
    request: Any,
    prompt_token_ids: Sequence[int] | None = None,
    *,
    finished: bool,
) -> DeltaMessage | None | object:
    if not is_rescue_enabled() or getattr(request, "tools", None):
        return PASSTHROUGH
    stream: InklingStrayRescueParser | None = getattr(engine, "_stray_stream", None)
    if stream is None:
        pids = prompt_token_ids if prompt_token_ids is not None else getattr(engine, "_stray_prompt_token_ids", None)
        init_state = initial_state_from_prompt(engine.vocab, pids)
        stream = InklingStrayRescueParser(initial_state=init_state)
        engine._stray_stream = stream

    r_text, c_text = stream.feed(delta_text, finished=finished)
    if not getattr(request, "include_reasoning", True):
        r_text = ""
    if not r_text and not c_text:
        return None
    return DeltaMessage(
        reasoning=r_text or None,
        content=c_text or None,
    )
