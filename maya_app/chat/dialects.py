# Spec: docs/maya-core/spec/model-template.md
# Image reference contract: docs/app/image-references.md
# SPDX-License-Identifier: MIT
"""Clean-room per-model chat dialect plugins across all 6 in-scope Maya models.

In-scope dialects:
- `qwen4moe`: ChatML `<|im_start|>`/`<|im_end|>`, `<think>`/`</think>`, XML `<tool_call><function=...><parameter=...>`
- `ik2`: `<|message_*|>` / `<|content_thinking|>` / `<|content_text|>` / `<|content_invoke_tool_json|>`
- `nemochonk`: `[INST]`/`[/INST]`, `[THINK]`/`[/THINK]`, `[TOOL_CALLS]name[ARGS]{...}` with:
    * #1989 `MAYA_NC_THINK_OFF=1` empty `[THINK][/THINK]` mode
    * #1993 `preserve_thinking` / `clear_thinking` history stripping
    * #2235 streamed `[TOOL_CALLS]...[ARGS]...` parser never fabricating silent empty `{}` on
      truncated calls, handling literal newlines in array/object args and missing closing `}`
- `glm53`: `[gMASK]<sop>`, `<|system|>`/`<|user|>`/`<|assistant|>`/`<|observation|>`, `<think>`, `<tool_call>...<arg_key>...<arg_value>`
- `ds4`: `<｜begin▁of▁sentence｜>`, `<｜System｜>`/`<｜User｜>`/`<｜Assistant｜>`, `<think>`, DSML `<｜DSML｜ calls>`
- `hy4`: Hy4.1-Flash `<｜hy_start:opensource｜>`/`<｜hy_middle:opensource｜>`/`<｜hy_end:opensource｜>`,
    `<think:opensource>`/`</think:opensource>` + `<tool_calls:opensource>`/`<tool_call:opensource>`/`<arg_key:opensource>`/`<arg_value:opensource>`
"""
from __future__ import annotations

import copy
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .renderer import ChatTemplateRenderer, TemplateRenderError


# ---------------------------------------------------------------------------
# Common data structures & streaming helpers
# ---------------------------------------------------------------------------

@dataclass
class ToolCall:
    """Normalized parsed tool invocation."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    id: str = ""


@dataclass
class ParseEvent:
    """Incremental parser event emitted during streaming."""

    kind: str  # "reasoning" | "content" | "tool_start" | "tool_args" | "tool_call"
    text: str = ""
    tool_call: ToolCall | None = None
    name: str = ""
    call_id: str = ""


@dataclass
class ParsedMessage:
    """Aggregated result of parsing a complete model generation."""

    content: str = ""
    reasoning_content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw_text: str = ""


class StreamParser:
    """Base interface for incremental streaming chat-output parsers."""

    def feed(self, chunk: str) -> list[ParseEvent]:
        raise NotImplementedError

    def finish(self) -> list[ParseEvent]:
        raise NotImplementedError


def collect_parsed_message(parser: StreamParser, text: str, *, chunk_size: int | None = None) -> ParsedMessage:
    """Feed `text` through `parser` (in optional chunks) and collect a ParsedMessage."""
    events: list[ParseEvent] = []
    if chunk_size is None or chunk_size <= 0:
        events.extend(parser.feed(text))
    else:
        for i in range(0, len(text), chunk_size):
            events.extend(parser.feed(text[i : i + chunk_size]))
    events.extend(parser.finish())

    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    calls: list[ToolCall] = []
    for ev in events:
        if ev.kind == "content" and ev.text:
            content_parts.append(ev.text)
        elif ev.kind == "reasoning" and ev.text:
            reasoning_parts.append(ev.text)
        elif ev.kind == "tool_call" and ev.tool_call is not None:
            calls.append(ev.tool_call)
    return ParsedMessage(
        content="".join(content_parts),
        reasoning_content="".join(reasoning_parts),
        tool_calls=calls,
        raw_text=text,
    )


def _partial_suffix_len(buf: str, markers: Sequence[str]) -> int:
    """Return length of the longest suffix of `buf` that is a strict prefix of any marker."""
    best = 0
    for marker in markers:
        limit = min(len(buf), len(marker) - 1)
        for n in range(limit, best, -1):
            if buf.endswith(marker[:n]):
                best = n
                break
    return best


def _build_tool_schemas(tools: Sequence[Mapping[str, Any]] | None) -> dict[str, dict[str, Any]]:
    schemas: dict[str, dict[str, Any]] = {}
    for tool in tools or ():
        fn = tool.get("function") if isinstance(tool, Mapping) and "function" in tool else tool
        if isinstance(fn, Mapping) and isinstance(fn.get("name"), str):
            params = fn.get("parameters")
            props = params.get("properties") if isinstance(params, Mapping) else None
            schemas[fn["name"]] = dict(props) if isinstance(props, Mapping) else {}
    return schemas


def _schema_allows_string(prop: Mapping[str, Any] | None, *, allow_union: bool = True) -> bool:
    if not isinstance(prop, Mapping):
        return False
    ptype = prop.get("type")
    if ptype == "string":
        return True
    if allow_union and isinstance(ptype, list) and "string" in ptype:
        return True
    if allow_union:
        for key in ("anyOf", "oneOf"):
            variants = prop.get(key)
            if isinstance(variants, list) and any(
                isinstance(v, Mapping) and v.get("type") == "string" for v in variants
            ):
                return True
    return False


def _coerce_arg_value(
    raw: str,
    prop_schema: Mapping[str, Any] | None = None,
    *,
    allow_string_union: bool = True,
) -> Any:
    if _schema_allows_string(prop_schema, allow_union=allow_string_union):
        return raw
    stripped = raw.strip()
    if not stripped:
        return raw
    try:
        return json.loads(stripped)
    except ValueError:
        return raw


def _parse_args_dict(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, Mapping):
        return dict(raw_args)
    if isinstance(raw_args, str):
        s = raw_args.strip()
        if not s:
            return {}
        parsed = json.loads(s)
        if isinstance(parsed, Mapping):
            return dict(parsed)
        raise TemplateRenderError("Tool call arguments JSON must decode to an object")
    if raw_args is None:
        return {}
    raise TemplateRenderError(f"Unsupported tool call arguments type: {type(raw_args).__name__}")


def _extract_kwarg(kwargs: Mapping[str, Any], key: str, default: Any = None) -> Any:
    if key in kwargs:
        return kwargs[key]
    ctk = kwargs.get("chat_template_kwargs")
    if isinstance(ctk, Mapping) and key in ctk:
        return ctk[key]
    return default


def _is_env_truthy(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return False
    return str(val).strip().lower() in ("1", "true", "yes", "on")


VISION_IMAGE_MARKER = "<|maya_image|>"


def _extract_image_item(item: Mapping[str, Any]) -> dict[str, Any] | None:
    """Normalize an OpenAI ``image_url`` or Anthropic ``image`` content block."""
    btype = str(item.get("type") or "").strip().lower()
    if btype in ("image_url", "input_image") and "uuid" in item:
        image_id = item["uuid"]
        if not isinstance(image_id, str) or not image_id or len(image_id) > 256:
            raise ValueError("image uuid must be a nonempty string of at most 256 characters")
        source = _extract_image_item({k: v for k, v in item.items() if k != "uuid"})
        return {**(source or {"kind": "reference"}), "uuid": image_id}
    if btype in ("image_url", "input_image"):
        raw_url = item.get("image_url")
        if isinstance(raw_url, Mapping):
            url = str(raw_url.get("url") or "")
            detail = str(raw_url.get("detail") or "auto")
        else:
            url = str(raw_url or item.get("url") or "")
            detail = str(item.get("detail") or "auto")
        if url:
            return {"kind": "url", "url": url, "detail": detail}
    elif btype == "image":
        src = item.get("source")
        if isinstance(src, Mapping):
            stype = str(src.get("type") or "").strip().lower()
            if stype == "base64" and src.get("data"):
                mt = str(src.get("media_type") or "image/png")
                return {"kind": "base64", "media_type": mt, "data": str(src["data"])}
            if stype == "url" and src.get("url"):
                return {"kind": "url", "url": str(src["url"]), "detail": "auto"}
        if item.get("url"):
            return {"kind": "url", "url": str(item["url"]), "detail": "auto"}
    return None


def extract_prompt_images(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Extract all vision image blocks across OpenAI and Anthropic message arrays."""
    found: list[dict[str, Any]] = []
    for msg_idx, msg in enumerate(messages):
        content = msg.get("content") if isinstance(msg, Mapping) else None
        if not isinstance(content, list):
            continue
        for blk_idx, item in enumerate(content):
            if not isinstance(item, Mapping):
                continue
            norm = _extract_image_item(item)
            if norm is not None:
                norm["message_index"] = msg_idx
                norm["block_index"] = blk_idx
                found.append(norm)
    return found


def _flatten_text(content: Any, *, include_image_markers: bool = False) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                btype = item.get("type")
                if btype in ("text", "input_text"):
                    parts.append(str(item.get("text", "")))
                elif include_image_markers and _extract_image_item(item) is not None:
                    parts.append(VISION_IMAGE_MARKER)
        return "".join(parts)
    return str(content)


def late_close_enabled(override: bool | None = None) -> bool:
    """Return whether ``MAYA_LATE_CLOSE`` runaway-thinking repair is enabled (default True)."""
    if override is not None:
        return bool(override)
    raw = os.environ.get("MAYA_LATE_CLOSE")
    if raw is None or not raw.strip():
        return True
    return raw.strip().lower() not in ("0", "false", "no", "off")


def repair_late_close_thinking(
    answer_text: str,
    reasoning_text: str = "",
    *,
    close_tags: Sequence[str] = ("</think>", "</thought>"),
    enabled: bool | None = None,
) -> tuple[str, str, bool]:
    """Repair runaway thinking that continued into the answer and emitted a late close tag (#1286).

    When ``MAYA_LATE_CLOSE`` is enabled and ``answer_text`` contains a closing think tag
    (for example after a budget-forced early ``</think>``), moves the pre-close prefix
    into ``reasoning_text`` and returns ``(repaired_answer, repaired_reasoning, was_repaired)``.
    """
    if not late_close_enabled(enabled) or not answer_text:
        return answer_text, reasoning_text, False
    best_idx = -1
    best_tag = ""
    for tag in close_tags:
        if not tag:
            continue
        idx = answer_text.rfind(tag)
        if idx > best_idx:
            best_idx = idx
            best_tag = tag
    if best_idx < 0:
        return answer_text, reasoning_text, False
    spilled = answer_text[:best_idx]
    repaired_answer = answer_text[best_idx + len(best_tag):].lstrip("\r\n")
    if reasoning_text and spilled:
        sep = "" if reasoning_text.endswith(("\n", " ")) or spilled.startswith(("\n", " ")) else "\n"
        repaired_reasoning = f"{reasoning_text}{sep}{spilled}"
    else:
        repaired_reasoning = reasoning_text + spilled
    return repaired_answer, repaired_reasoning, True


# ---------------------------------------------------------------------------
# Base Dialect
# ---------------------------------------------------------------------------

class ChatDialect:
    """Base class for per-model chat rendering and streaming output parsing plugins."""

    name: str = ""
    aliases: tuple[str, ...] = ()
    thinking_tags: tuple[str, str] = ("<think>", "</think>")
    bos_token: str = ""
    eos_token: str = ""
    default_template: str = ""

    def normalize_messages(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        **kwargs: Any,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, dict[str, Any]]:
        """Normalize messages, tools, and template keyword arguments for this dialect."""
        norm_msgs = [copy.deepcopy(dict(m)) for m in messages]
        norm_tools = [copy.deepcopy(dict(t)) for t in tools] if tools is not None else None
        return norm_msgs, norm_tools, dict(kwargs)

    def render(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        template_source: str | None = None,
        force_fallback: bool = False,
        **kwargs: Any,
    ) -> str:
        norm_msgs, norm_tools, tpl_kwargs = self.normalize_messages(messages, tools=tools, **kwargs)
        src = template_source if template_source is not None else self.default_template
        renderer = ChatTemplateRenderer(src, force_fallback=force_fallback)
        return renderer.render(
            norm_msgs,
            tools=norm_tools,
            add_generation_prompt=add_generation_prompt,
            bos_token=self.bos_token,
            eos_token=self.eos_token,
            **tpl_kwargs,
        )

    def create_stream_parser(
        self,
        *,
        thinking: bool = False,
        tools: Sequence[Mapping[str, Any]] | None = None,
        **kwargs: Any,
    ) -> StreamParser:
        raise NotImplementedError

    def parse(
        self,
        text: str,
        *,
        thinking: bool = False,
        tools: Sequence[Mapping[str, Any]] | None = None,
        chunk_size: int | None = None,
        **kwargs: Any,
    ) -> ParsedMessage:
        parser = self.create_stream_parser(thinking=thinking, tools=tools, **kwargs)
        return collect_parsed_message(parser, text, chunk_size=chunk_size)


# ---------------------------------------------------------------------------
# 1. NemoChonk Dialect (#1989, #1993, #2235)
# ---------------------------------------------------------------------------

_NC_THINK_BLOCK_RE = re.compile(r"\[THINK\].*?\[/THINK\]", re.DOTALL)

_NEMOCHONK_TEMPLATE = r"""{{- bos_token -}}
{%- if messages | length == 0 -%}
    {{- raise_exception('Conversation must have at least one message') -}}
{%- endif -%}
{%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 'high' -%}
{%- if eff not in ['low', 'high', 'max'] -%}
    {{- raise_exception('reasoning_effort must be one of "low", "high", or "max"') -}}
{%- endif -%}
{%- set ns_meta = namespace(emitted=false) -%}
{%- for message in messages -%}
    {%- if message.role == 'system' -%}
        {{- '[SYSTEM_PROMPT]' ~ message.content ~ '[/SYSTEM_PROMPT]' -}}
    {%- elif message.role == 'user' -%}
        {%- if not ns_meta.emitted -%}
            {%- if tools -%}
                {{- '[AVAILABLE_TOOLS]' ~ (tools | tojson) ~ '[/AVAILABLE_TOOLS]' -}}
            {%- endif -%}
            {{- '[MODEL_SETTINGS]{' -}}
            {%- if json_schema is defined and json_schema is not none -%}
                {{- '"json_schema": ' ~ (json_schema | tojson) ~ ', ' -}}
            {%- endif -%}
            {{- '"reasoning_effort": "' ~ eff ~ '"}[/MODEL_SETTINGS]' -}}
            {%- set ns_meta.emitted = true -%}
        {%- endif -%}
        {{- '[INST]' -}}
        {%- if message.content is string -%}
            {{- message.content -}}
        {%- else -%}
            {%- for blk in message.content -%}
                {%- if blk.type == 'text' -%}
                    {{- blk.text -}}
                {%- elif blk.type in ['image', 'image_url'] -%}
                    {{- '[IMG]' -}}
                {%- endif -%}
            {%- endfor -%}
        {%- endif -%}
        {{- '[/INST]' -}}
    {%- elif message.role == 'assistant' -%}
        {%- if message.reasoning_content is defined and message.reasoning_content -%}
            {{- '[THINK]' ~ message.reasoning_content ~ '[/THINK]' -}}
        {%- endif -%}
        {%- if message.content is string -%}
            {{- message.content -}}
        {%- elif message.content -%}
            {%- for blk in message.content -%}
                {%- if blk.type == 'thinking' -%}
                    {{- '[THINK]' ~ blk.thinking ~ '[/THINK]' -}}
                {%- elif blk.type == 'text' -%}
                    {{- blk.text -}}
                {%- endif -%}
            {%- endfor -%}
        {%- endif -%}
        {%- if message.tool_calls is defined and message.tool_calls -%}
            {%- for tc in message.tool_calls -%}
                {%- set fn = tc.function if tc.function is defined else tc -%}
                {%- set raw_args = fn.arguments if fn.arguments is defined and fn.arguments is not none else '{}' -%}
                {%- set args_str = raw_args if raw_args is string else (raw_args | tojson) -%}
                {%- if args_str == '' -%}{%- set args_str = '{}' -%}{%- endif -%}
                {{- '[TOOL_CALLS]' ~ fn.name ~ '[ARGS]' ~ args_str -}}
            {%- endfor -%}
        {%- endif -%}
        {{- eos_token -}}
    {%- elif message.role == 'tool' -%}
        {{- '[TOOL_RESULTS]' -}}
        {%- if message.content is string -%}
            {{- message.content -}}
        {%- else -%}
            {%- for blk in message.content -%}
                {%- if blk.type == 'text' -%}
                    {{- blk.text -}}
                {%- elif blk.type in ['image', 'image_url'] -%}
                    {{- '[IMG]' -}}
                {%- endif -%}
            {%- endfor -%}
        {%- endif -%}
        {{- '[/TOOL_RESULTS]' -}}
    {%- else -%}
        {{- raise_exception('Unsupported role: ' ~ message.role) -}}
    {%- endif -%}
{%- endfor -%}"""


class NemoChonkStreamParser(StreamParser):
    """Streaming parser for NemoChonk (`[THINK]...[/THINK]` + `[TOOL_CALLS]name[ARGS]{...}`).

    Enforces all #2235 guarantees:
    1. Never fabricates a silent empty `{}` tool call on truncated or malformed streams;
       only emits `{}` when an explicit empty `{}` object closes.
    2. Decodes JSON values with `strict=False`, allowing literal newlines/tabs inside
       string values and array/object elements.
    3. Commits self-delimited container arguments (`[...]`, `{...}`) immediately once parsed,
       recovering calls whose outer closing `}` was omitted before EOF or before a
       following `[TOOL_CALLS]`.
    4. Accepts primitive values at EOF (`finish()`) even when outer `}` is omitted.
    """

    MARK_THINK = "[THINK]"
    MARK_THINK_END = "[/THINK]"
    MARK_CALL = "[TOOL_CALLS]"
    MARK_ARGS = "[ARGS]"
    _WS = " \t\r\n"

    def __init__(self, *, thinking: bool = False) -> None:
        self._mode = "think" if thinking else "text"  # text | think | call_name | call_body
        self._buf = ""
        self._call_name = ""
        self._body = ""
        self._body_pos = 0
        self._call_state = "lbrace"  # lbrace | key | colon | value | strval
        self._cur_key = ""
        self._cur_str_chars: list[str] = []
        self._cur_str_esc = False
        self._call_args: dict[str, Any] = {}
        self._has_arg = False
        self._tool_started = False
        self._call_seq = 0
        self._decoder = json.JSONDecoder(strict=False)

    def _next_call_id(self) -> str:
        self._call_seq += 1
        return f"nc_call_{self._call_seq}"

    def _reset_call(self) -> None:
        self._call_name = ""
        self._body = ""
        self._body_pos = 0
        self._call_state = "lbrace"
        self._cur_key = ""
        self._cur_str_chars = []
        self._cur_str_esc = False
        self._call_args = {}
        self._has_arg = False
        self._tool_started = False

    def _commit_tool_call(self, events: list[ParseEvent]) -> None:
        cid = self._next_call_id()
        if not self._tool_started:
            events.append(ParseEvent(kind="tool_start", name=self._call_name, call_id=cid))
            self._tool_started = True
        events.append(
            ParseEvent(
                kind="tool_call",
                tool_call=ToolCall(name=self._call_name, arguments=dict(self._call_args), id=cid),
                name=self._call_name,
                call_id=cid,
            )
        )

    @staticmethod
    def _json_incomplete(b: str, sp: int, err: json.JSONDecodeError, eof: bool) -> bool:
        """Return True only when `b[sp:]` could still become valid JSON as more bytes arrive."""
        if eof:
            return False
        if err.pos >= len(b):
            return True
        if err.msg.startswith("Unterminated string"):
            return True
        tail = b[err.pos:]
        if err.msg.startswith("Invalid \\"):
            if tail == "\\":
                return True
            if tail.startswith("\\u") and len(tail) < 6 and all(c in "0123456789abcdefABCDEF" for c in tail[2:]):
                return True
            return False
        if err.msg.startswith("Expecting value"):
            t = tail.lstrip(" \t\r\n")
            if not t:
                return True
            return any(lit.startswith(t) for lit in ("true", "false", "null", "-"))
        return False

    def _find_complete_sibling_boundary(
        self,
        text: str,
        start: int,
    ) -> int:
        """Find next MARK_CALL strictly outside JSON strings where it begins a complete valid sibling call (P1-05).

        Never reinterprets a marker inside a JSON string literal regardless of later malformed
        trailing text or EOF truncation.
        """
        n = len(text)
        min_pos = max(0, start)
        in_str = False
        esc = False
        for i in range(n):
            if i >= min_pos and not in_str and text.startswith(self.MARK_CALL, i):
                if self._has_complete_sibling_at(text, i):
                    return i
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
        return -1

    def _has_complete_sibling_at(self, text: str, pos: int) -> bool:
        """Return True iff ``text[pos:]`` begins with a complete valid ``[TOOL_CALLS]name[ARGS]{...}``."""
        if not text.startswith(self.MARK_CALL, pos):
            return False
        args_idx = text.find(self.MARK_ARGS, pos + len(self.MARK_CALL))
        if args_idx < 0:
            return False
        name = text[pos + len(self.MARK_CALL) : args_idx].strip()
        if not name or self.MARK_CALL in name:
            return False
        body_start = args_idx + len(self.MARK_ARGS)
        n = len(text)
        while body_start < n and text[body_start] in self._WS:
            body_start += 1
        if body_start >= n or text[body_start] != "{":
            return False
        depth = 0
        in_str = False
        esc = False
        for i in range(body_start, n):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch in "{[":
                    depth += 1
                elif ch in "}]":
                    depth -= 1
                    if depth == 0:
                        if ch != "}":
                            return False
                        candidate = text[body_start : i + 1]
                        try:
                            val, end_pos = self._decoder.raw_decode(candidate, 0)
                        except ValueError:
                            return False
                        return isinstance(val, dict) and end_pos == len(candidate)
        return False

    def _abort_call_to_text(
        self,
        events: list[ParseEvent],
        *,
        remaining: str = "",
        raw_fallback: bool = True,
        eof: bool = False,
    ) -> None:
        """Transactional abort: NEVER commit partial/unclosed arguments; preserve raw text and requeue only complete siblings (P1-05)."""
        if raw_fallback:
            next_call = self._find_complete_sibling_boundary(self._body, 0)
            if next_call >= 0:
                raw = self.MARK_CALL + self._call_name + self.MARK_ARGS + self._body[:next_call]
                events.append(ParseEvent(kind="content", text=raw))
                tail = self._body[next_call:] + remaining
                self._reset_call()
                self._mode = "text"
                self._buf = tail + self._buf
                return
            raw = self.MARK_CALL + self._call_name + self.MARK_ARGS + self._body
            events.append(ParseEvent(kind="content", text=raw))
        self._reset_call()
        self._mode = "text"
        if remaining:
            self._buf = remaining + self._buf

    def _step_call_body(self, events: list[ParseEvent], *, eof: bool = False) -> None:
        """Full-call buffering tracking string, escape, and nesting depth across arbitrary chunk splits (P1-05).

        Requires a complete valid outer JSON object ``{...}`` with valid separators before dispatching.
        Preserves malformed or truncated calls as plain text and requeues only complete siblings.
        """
        b = self._body
        n = len(b)

        # Skip leading whitespace before outer '{'.
        start = 0
        while start < n and b[start] in self._WS:
            start += 1
        if start >= n:
            if eof:
                self._abort_call_to_text(events)
            return
        if b[start] != "{":
            rem = b[start:]
            raw = self.MARK_CALL + self._call_name + self.MARK_ARGS + b[:start]
            events.append(ParseEvent(kind="content", text=raw))
            self._reset_call()
            self._mode = "text"
            self._buf = rem + self._buf
            return

        # Scan full outer {...} tracking string, escape, and brace/bracket nesting depth.
        depth = 0
        stack: list[str] = []
        in_str = False
        esc = False
        outer_end = -1
        structural_error = False

        for i in range(start, n):
            ch = b[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                    stack.append("}")
                elif ch == "[":
                    depth += 1
                    stack.append("]")
                elif ch in "}]":
                    if not stack or stack[-1] != ch:
                        structural_error = True
                        break
                    stack.pop()
                    depth -= 1
                    if depth == 0:
                        outer_end = i + 1
                        break

        if outer_end >= 0:
            candidate = b[start:outer_end]
            tail = b[outer_end:]
            try:
                parsed_obj, end_pos = self._decoder.raw_decode(candidate, 0)
            except ValueError:
                parsed_obj = None
                end_pos = -1
            if isinstance(parsed_obj, dict) and end_pos == len(candidate):
                self._call_args = dict(parsed_obj)
                self._has_arg = True
                self._commit_tool_call(events)
                self._reset_call()
                self._mode = "text"
                self._buf = tail + self._buf
                return
            # Outer braces balanced but JSON inside is invalid (e.g. missing comma, bad token).
            raw = self.MARK_CALL + self._call_name + self.MARK_ARGS + b[:outer_end]
            events.append(ParseEvent(kind="content", text=raw))
            self._reset_call()
            self._mode = "text"
            self._buf = tail + self._buf
            return

        if structural_error:
            # Wait until EOF or a complete sibling arrives so we don't split mid-sibling across chunks.
            sib = self._find_complete_sibling_boundary(b, start + 1)
            if sib >= 0 or eof:
                self._abort_call_to_text(events, eof=eof)
            return

        # Still inside unclosed outer '{...}' (depth > 0): wait for closing '}' unless EOF.
        if eof:
            self._abort_call_to_text(events, eof=True)
            return
        # If a complete sibling already arrived outside any string, abort the unclosed call now.
        if not in_str:
            sib = self._find_complete_sibling_boundary(b, start + 1)
            if sib >= 0:
                self._abort_call_to_text(events, eof=False)
                return

    def feed(self, chunk: str) -> list[ParseEvent]:
        if not chunk:
            return []
        events: list[ParseEvent] = []
        self._buf += chunk
        self._drain(events, eof=False)
        return events

    def finish(self) -> list[ParseEvent]:
        events: list[ParseEvent] = []
        self._drain(events, eof=True)
        return events

    def _drain(self, events: list[ParseEvent], *, eof: bool) -> None:
        while True:
            if self._mode == "call_body":
                if self._buf:
                    self._body += self._buf
                    self._buf = ""
                self._step_call_body(events, eof=eof)
                if self._mode == "call_body":
                    return
                continue

            if self._mode == "think":
                idx = self._buf.find(self.MARK_THINK_END)
                if idx >= 0:
                    if idx > 0:
                        events.append(ParseEvent(kind="reasoning", text=self._buf[:idx]))
                    self._buf = self._buf[idx + len(self.MARK_THINK_END) :]
                    self._mode = "text"
                    continue
                if eof:
                    if self._buf:
                        events.append(ParseEvent(kind="reasoning", text=self._buf))
                        self._buf = ""
                    return
                hold = _partial_suffix_len(self._buf, (self.MARK_THINK_END,))
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    events.append(ParseEvent(kind="reasoning", text=self._buf[:emit_len]))
                    self._buf = self._buf[emit_len:]
                return

            if self._mode == "call_name":
                idx_args = self._buf.find(self.MARK_ARGS)
                idx_call = self._buf.find(self.MARK_CALL)
                if idx_call >= 0 and (idx_args < 0 or idx_call < idx_args):
                    # Aborted call name before [ARGS]; flush as plain content.
                    raw = self.MARK_CALL + self._call_name + self._buf[:idx_call]
                    events.append(ParseEvent(kind="content", text=raw))
                    self._call_name = ""
                    self._buf = self._buf[idx_call + len(self.MARK_CALL) :]
                    continue
                if idx_args >= 0:
                    self._call_name = (self._call_name + self._buf[:idx_args]).strip()
                    self._buf = self._buf[idx_args + len(self.MARK_ARGS) :]
                    self._body = ""
                    self._body_pos = 0
                    self._call_state = "lbrace"
                    self._call_args = {}
                    self._has_arg = False
                    self._tool_started = False
                    self._mode = "call_body"
                    continue
                if eof:
                    raw = self.MARK_CALL + self._call_name + self._buf
                    events.append(ParseEvent(kind="content", text=raw))
                    self._call_name = ""
                    self._buf = ""
                    self._mode = "text"
                    return
                hold = _partial_suffix_len(self._buf, (self.MARK_ARGS, self.MARK_CALL))
                keep = len(self._buf) - hold
                if keep > 0:
                    self._call_name += self._buf[:keep]
                    self._buf = self._buf[keep:]
                return

            # self._mode == "text"
            if not self._buf:
                return
            markers = (self.MARK_CALL, self.MARK_THINK, self.MARK_THINK_END)
            hits = [(self._buf.find(m), m) for m in markers]
            hits = [(i, m) for i, m in hits if i >= 0]
            if not hits:
                if eof:
                    events.append(ParseEvent(kind="content", text=self._buf))
                    self._buf = ""
                    return
                hold = _partial_suffix_len(self._buf, markers)
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    events.append(ParseEvent(kind="content", text=self._buf[:emit_len]))
                    self._buf = self._buf[emit_len:]
                return

            pos, marker = min(hits, key=lambda x: x[0])
            if pos > 0:
                events.append(ParseEvent(kind="content", text=self._buf[:pos]))
            self._buf = self._buf[pos + len(marker) :]
            if marker == self.MARK_THINK:
                self._mode = "think"
            elif marker == self.MARK_THINK_END:
                # Stray closing tag ignored in text mode.
                continue
            elif marker == self.MARK_CALL:
                self._reset_call()
                self._mode = "call_name"


class NemoChonkDialect(ChatDialect):
    """NemoChonk / Mistral 5 chat dialect plugin (#1989, #1993, #2235)."""

    name = "nemochonk"
    aliases = ("nc", "mistral5", "nemochonk-nano")
    thinking_tags = ("[THINK]", "[/THINK]")
    bos_token = "<s>"
    eos_token = "</s>"
    default_template = _NEMOCHONK_TEMPLATE

    @staticmethod
    def _normalize_effort(kwargs: Mapping[str, Any]) -> tuple[str, bool]:
        """Map client effort/enable_thinking into ('low'|'high'|'max', think_requested_off)."""
        enable_thinking = _extract_kwarg(kwargs, "enable_thinking", None)
        raw_effort = _extract_kwarg(kwargs, "reasoning_effort", None)
        if enable_thinking is False:
            return "low", True
        if raw_effort is None:
            return "high", False
        key = str(raw_effort).strip().lower()
        if key in ("none", "off", "disabled", "no_think", "false"):
            return "low", True
        if key == "low":
            return "low", False
        if key in ("medium", "high", "auto", "default"):
            return "high", False
        if key in ("xhigh", "max", "maximum"):
            return "max", False
        raise TemplateRenderError(f"Unsupported NemoChonk reasoning_effort: {raw_effort!r}")

    @staticmethod
    def _strip_history_thinking(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """#1993: Strip thinking from assistant turns preceding the last user turn."""
        last_user_idx = -1
        for idx, msg in enumerate(messages):
            if msg.get("role") == "user":
                last_user_idx = idx
        if last_user_idx < 0:
            return messages

        for idx, msg in enumerate(messages):
            if idx >= last_user_idx or msg.get("role") != "assistant":
                continue
            msg.pop("reasoning_content", None)
            msg.pop("reasoning", None)
            content = msg.get("content")
            if isinstance(content, str):
                msg["content"] = _NC_THINK_BLOCK_RE.sub("", content)
            elif isinstance(content, list):
                kept: list[Any] = []
                for blk in content:
                    if isinstance(blk, Mapping) and blk.get("type") == "thinking":
                        continue
                    if isinstance(blk, Mapping) and blk.get("type") == "text" and isinstance(blk.get("text"), str):
                        cleaned = _NC_THINK_BLOCK_RE.sub("", blk["text"])
                        if cleaned:
                            new_blk = dict(blk)
                            new_blk["text"] = cleaned
                            kept.append(new_blk)
                    else:
                        kept.append(blk)
                msg["content"] = kept if kept else ""
        return messages

    def normalize_messages(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        **kwargs: Any,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, dict[str, Any]]:
        norm_msgs = [copy.deepcopy(dict(m)) for m in messages]
        for msg in norm_msgs:
            if msg.get("role") == "developer":
                msg["role"] = "system"
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    fn = tc.get("function") if isinstance(tc, Mapping) and "function" in tc else tc
                    if isinstance(fn, dict) and "arguments" in fn:
                        args = fn["arguments"]
                        if isinstance(args, Mapping):
                            fn["arguments"] = json.dumps(args, ensure_ascii=False)
                        elif args is None or args == "":
                            fn["arguments"] = "{}"

        # #1993: preserve_thinking / clear_thinking
        preserve = _extract_kwarg(kwargs, "preserve_thinking", None)
        clear = _extract_kwarg(kwargs, "clear_thinking", None)
        if preserve is not None and not isinstance(preserve, bool):
            raise TemplateRenderError(f"Unexpected preserve_thinking {preserve!r}. Expected true, false or none.")
        if clear is not None and not isinstance(clear, bool):
            raise TemplateRenderError(f"Unexpected clear_thinking {clear!r}. Expected true, false or none.")
        if preserve is False or clear is True:
            norm_msgs = self._strip_history_thinking(norm_msgs)

        effort, think_requested_off = self._normalize_effort(kwargs)
        norm_tools = None
        if tools:
            norm_tools = []
            for t in tools:
                fn = t.get("function") if isinstance(t, Mapping) and "function" in t else t
                norm_tools.append(
                    {
                        "type": t.get("type", "function") if isinstance(t, Mapping) else "function",
                        "function": {
                            "name": fn["name"],
                            "description": fn.get("description") or "",
                            "parameters": fn.get("parameters") or {},
                        },
                    }
                )

        # response_format -> json_schema
        json_schema = None
        resp_fmt = kwargs.get("response_format")
        if isinstance(resp_fmt, Mapping):
            rtype = resp_fmt.get("type", "text")
            if rtype == "json_object":
                json_schema = {"anyOf": [{"type": "object"}, {"type": "array"}]}
            elif rtype == "json_schema":
                js = resp_fmt.get("json_schema")
                if not isinstance(js, Mapping) or not js.get("schema"):
                    raise TemplateRenderError("Response format `json_schema` must define the schema")
                json_schema = js["schema"]
            elif rtype != "text":
                raise TemplateRenderError(f"Unsupported response_format type: {rtype!r}")

        tpl_kwargs: dict[str, Any] = {
            "reasoning_effort": effort,
            "json_schema": json_schema,
            "_think_requested_off": think_requested_off,
        }
        if resp_fmt is not None:
            tpl_kwargs["response_format"] = resp_fmt
        return norm_msgs, norm_tools, tpl_kwargs

    def render(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        template_source: str | None = None,
        force_fallback: bool = False,
        think_off_env: bool | str | None = None,
        prefill: str | None = None,
        **kwargs: Any,
    ) -> str:
        norm_msgs, norm_tools, tpl_kwargs = self.normalize_messages(messages, tools=tools, **kwargs)
        think_requested_off = bool(tpl_kwargs.pop("_think_requested_off", False))
        src = template_source if template_source is not None else self.default_template
        renderer = ChatTemplateRenderer(src, force_fallback=force_fallback)
        out = renderer.render(
            norm_msgs,
            tools=norm_tools,
            add_generation_prompt=add_generation_prompt,
            bos_token=self.bos_token,
            eos_token=self.eos_token,
            **tpl_kwargs,
        )

        # #1989: opt-in MAYA_NC_THINK_OFF=1 appends empty [THINK][/THINK] when thinking is off,
        # no tools are present, and no prefill is active.
        env_flag = os.environ.get("MAYA_NC_THINK_OFF") if think_off_env is None else think_off_env
        if (
            _is_env_truthy(env_flag)
            and think_requested_off
            and add_generation_prompt
            and not norm_tools
            and not prefill
        ):
            out += "[THINK][/THINK]"
        elif prefill:
            out += prefill
        return out

    def create_stream_parser(
        self,
        *,
        thinking: bool = False,
        tools: Sequence[Mapping[str, Any]] | None = None,
        **kwargs: Any,
    ) -> StreamParser:
        return NemoChonkStreamParser(thinking=thinking)


# ---------------------------------------------------------------------------
# 2. Hy4.1-Flash Dialect (serve/fixtures/hy4_flash/chat_template.jinja)
# ---------------------------------------------------------------------------

_HY4_TEMPLATE = r"""{%- set HYTK = tag_suffix if tag_suffix is defined else ':opensource' -%}
{%- set hy_start = '<｜hy_start' ~ HYTK ~ '｜>' -%}
{%- set hy_middle = '<｜hy_middle' ~ HYTK ~ '｜>' -%}
{%- set hy_end = '<｜hy_end' ~ HYTK ~ '｜>' -%}
{%- set think_open = '<think' ~ HYTK ~ '>' -%}
{%- set think_close = '</think' ~ HYTK ~ '>' -%}
{%- set tcs_open = '<tool_calls' ~ HYTK ~ '>' -%}
{%- set tcs_close = '</tool_calls' ~ HYTK ~ '>' -%}
{%- set tc_open = '<tool_call' ~ HYTK ~ '>' -%}
{%- set tc_close = '</tool_call' ~ HYTK ~ '>' -%}
{%- set ak_open = '<arg_key' ~ HYTK ~ '>' -%}
{%- set ak_close = '</arg_key' ~ HYTK ~ '>' -%}
{%- set av_open = '<arg_value' ~ HYTK ~ '>' -%}
{%- set av_close = '</arg_value' ~ HYTK ~ '>' -%}
{%- set tr_open = '<tool_response' ~ HYTK ~ '>' -%}
{%- set tr_close = '</tool_response' ~ HYTK ~ '>' -%}
{%- set rmode = '<｜reasoning_mode' ~ HYTK ~ '｜>' -%}
{%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 'high' -%}
{%- if eff not in ['no_think', 'high'] -%}
    {{- raise_exception('reasoning_effort error : ' ~ eff ~ ', should be no_think/high') -}}
{%- endif -%}
{%- set keep_think = preserved_thinking if preserved_thinking is defined else (true if tools else false) -%}
{%- set ns = namespace(last_user=-1, has_sys=false) -%}
{%- if messages and messages[0].role == 'system' -%}{%- set ns.has_sys = true -%}{%- endif -%}
{%- for m in messages -%}
    {%- if m.role == 'user' -%}{%- set ns.last_user = loop.index0 -%}{%- endif -%}
{%- endfor -%}
{%- if not ns.has_sys -%}
    {{- hy_start ~ 'system' ~ hy_middle -}}
    {%- if tools -%}
        {{- '# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n' -}}
        {%- for t in tools -%}
            {%- set fn = t.function if t.function is defined else t -%}
            {{- fn | tojson(ensure_ascii=False) -}}{%- if not loop.last -%}{{- '\n' -}}{%- endif -%}
        {%- endfor -%}
        {{- '\n</tools>\n\nFor function call returns, you should first print ' ~ tcs_open ~ '\nFor each function call, you should return object like:\n' ~ tc_open ~ '{function-name}' ~ ak_open ~ '{arg-key-1}' ~ ak_close ~ av_open ~ '{arg-value-1}' ~ av_close ~ tc_close ~ '\nAt the end of function call returns, you should print ' ~ tcs_close -}}
    {%- endif -%}
    {{- rmode ~ 'reasoning_effort:' ~ eff ~ hy_end -}}
{%- endif -%}
{%- for m in messages -%}
    {%- if m.role == 'system' -%}
        {{- hy_start ~ 'system' ~ hy_middle -}}
        {%- if loop.first -%}
            {%- if tools -%}
                {{- '# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n' -}}
                {%- for t in tools -%}
                    {%- set fn = t.function if t.function is defined else t -%}
                    {{- fn | tojson(ensure_ascii=False) -}}{%- if not loop.last -%}{{- '\n' -}}{%- endif -%}
                {%- endfor -%}
                {{- '\n</tools>\n\nFor function call returns, you should first print ' ~ tcs_open ~ '\nFor each function call, you should return object like:\n' ~ tc_open ~ '{function-name}' ~ ak_open ~ '{arg-key-1}' ~ ak_close ~ av_open ~ '{arg-value-1}' ~ av_close ~ tc_close ~ '\nAt the end of function call returns, you should print ' ~ tcs_close -}}
                {%- if m.content -%}{{- '\n\n' -}}{%- endif -%}
            {%- endif -%}
            {{- m.content ~ rmode ~ 'reasoning_effort:' ~ eff -}}
        {%- else -%}
            {{- m.content -}}
        {%- endif -%}
        {{- hy_end -}}
    {%- elif m.role == 'user' -%}
        {{- hy_start ~ 'user' ~ hy_middle ~ m.content ~ hy_end -}}
    {%- elif m.role == 'assistant' -%}
        {{- hy_start ~ 'assistant' ~ hy_middle -}}
        {%- set rtxt = m.reasoning if (m.reasoning is defined and m.reasoning) else (m.reasoning_content if (m.reasoning_content is defined and m.reasoning_content) else '') -%}
        {%- if eff != 'no_think' and (keep_think or loop.index0 > ns.last_user) and rtxt -%}
            {{- think_open ~ rtxt ~ think_close -}}
        {%- else -%}
            {{- think_open ~ think_close -}}
        {%- endif -%}
        {{- m.content if m.content else '' -}}
        {%- if m.tool_calls is defined and m.tool_calls -%}
            {{- tcs_open -}}
            {%- for tc in m.tool_calls -%}
                {%- set fn = tc.function if tc.function is defined else tc -%}
                {{- tc_open ~ fn.name -}}
                {%- for k, v in fn.arguments | items -%}
                    {{- ak_open ~ k ~ ak_close ~ av_open ~ (v if v is string else (v | tojson(ensure_ascii=False))) ~ av_close -}}
                {%- endfor -%}
                {{- tc_close -}}
            {%- endfor -%}
            {{- tcs_close -}}
        {%- endif -%}
        {{- hy_end -}}
    {%- elif m.role == 'tool' -%}
        {{- hy_start ~ 'tool' ~ hy_middle -}}
        {%- if m.responses is defined -%}
            {%- for r in m.responses -%}{{- tr_open ~ r ~ tr_close -}}{%- endfor -%}
        {%- else -%}
            {{- tr_open ~ m.content ~ tr_close -}}
        {%- endif -%}
        {{- hy_end -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {%- if eff == 'no_think' -%}
        {{- hy_start ~ 'assistant' ~ hy_middle ~ think_open ~ think_close -}}
    {%- else -%}
        {{- hy_start ~ 'assistant' ~ hy_middle ~ think_open -}}
    {%- endif -%}
{%- endif -%}"""


class _ArgTagStreamParser(StreamParser):
    """Shared streaming parser for `<think>...</think>` + `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>`.

    Used by both `hy4` (supporting both `:opensource` suffixed tags and unsuffixed alias tags,
    plus `<tool_calls>` wrappers) and `glm53`.
    """

    def __init__(
        self,
        *,
        thinking: bool = False,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tag_suffix: str = "",
        accept_unsuffixed: bool = True,
        allow_string_union: bool = True,
    ) -> None:
        self._mode = "think" if thinking else "text"  # text | think | call
        self._buf = ""
        self._call_buf = ""
        self._schemas = _build_tool_schemas(tools)
        self._allow_string_union = allow_string_union
        self._call_seq = 0

        suffixes = [tag_suffix] if tag_suffix else [""]
        if accept_unsuffixed and "" not in suffixes:
            suffixes.append("")
        self._think_opens = tuple(f"<think{s}>" for s in suffixes)
        self._think_closes = tuple(f"</think{s}>" for s in suffixes)
        self._call_opens = tuple(f"<tool_call{s}>" for s in suffixes)
        self._call_closes = tuple(f"</tool_call{s}>" for s in suffixes)
        self._wrapper_tags = tuple(
            f"<{sl}tool_calls{s}>" for s in suffixes for sl in ("", "/")
        )
        # Regex to parse <arg_key[suf]>K</arg_key[suf]><arg_value[suf]>V</arg_value[suf]>
        suf_pat = "|".join(re.escape(s) for s in suffixes)
        self._arg_re = re.compile(
            rf"<arg_key(?:{suf_pat})>(.*?)</arg_key(?:{suf_pat})>\s*"
            rf"<arg_value(?:{suf_pat})>(.*?)</arg_value(?:{suf_pat})>",
            re.DOTALL,
        )
        self._arg_key_re = re.compile(rf"<arg_key(?:{suf_pat})>")

    def _parse_call_body(self, body: str) -> ToolCall | None:
        first_key = self._arg_key_re.search(body)
        name = (body[: first_key.start()] if first_key else body).strip()
        if not name:
            return None
        schema = self._schemas.get(name, {})
        args: dict[str, Any] = {}
        for m in self._arg_re.finditer(body):
            key = m.group(1).strip()
            raw_val = m.group(2)
            args[key] = _coerce_arg_value(raw_val, schema.get(key), allow_string_union=self._allow_string_union)
        self._call_seq += 1
        return ToolCall(name=name, arguments=args, id=f"call_{self._call_seq}")

    def feed(self, chunk: str) -> list[ParseEvent]:
        if not chunk:
            return []
        events: list[ParseEvent] = []
        self._buf += chunk
        self._drain(events, eof=False)
        return events

    def finish(self) -> list[ParseEvent]:
        events: list[ParseEvent] = []
        self._drain(events, eof=True)
        return events

    def _drain(self, events: list[ParseEvent], *, eof: bool) -> None:
        while True:
            if self._mode == "think":
                hits = [(self._buf.find(m), m) for m in self._think_closes if self._buf.find(m) >= 0]
                if hits:
                    idx, m = min(hits, key=lambda x: x[0])
                    if idx > 0:
                        events.append(ParseEvent(kind="reasoning", text=self._buf[:idx]))
                    self._buf = self._buf[idx + len(m) :]
                    self._mode = "text"
                    continue
                if eof:
                    if self._buf:
                        events.append(ParseEvent(kind="reasoning", text=self._buf))
                        self._buf = ""
                    return
                hold = _partial_suffix_len(self._buf, self._think_closes)
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    events.append(ParseEvent(kind="reasoning", text=self._buf[:emit_len]))
                    self._buf = self._buf[emit_len:]
                return

            if self._mode == "call":
                hits = [(self._buf.find(m), m) for m in self._call_closes if self._buf.find(m) >= 0]
                if hits:
                    idx, m = min(hits, key=lambda x: x[0])
                    body = self._call_buf + self._buf[:idx]
                    self._call_buf = ""
                    self._buf = self._buf[idx + len(m) :]
                    self._mode = "text"
                    tc = self._parse_call_body(body)
                    if tc is not None:
                        events.append(ParseEvent(kind="tool_call", tool_call=tc, name=tc.name, call_id=tc.id))
                    continue
                if eof:
                    # Truncated tool call -> recover as content rather than fabricating empty call.
                    raw = self._call_opens[0] + self._call_buf + self._buf
                    events.append(ParseEvent(kind="content", text=raw))
                    self._call_buf = ""
                    self._buf = ""
                    self._mode = "text"
                    return
                hold = _partial_suffix_len(self._buf, self._call_closes)
                keep = len(self._buf) - hold
                if keep > 0:
                    self._call_buf += self._buf[:keep]
                    self._buf = self._buf[keep:]
                return

            # self._mode == "text"
            if not self._buf:
                return
            all_marks = self._think_opens + self._think_closes + self._call_opens + self._wrapper_tags
            hits = [(self._buf.find(m), m) for m in all_marks if self._buf.find(m) >= 0]
            if not hits:
                if eof:
                    events.append(ParseEvent(kind="content", text=self._buf))
                    self._buf = ""
                    return
                hold = _partial_suffix_len(self._buf, all_marks)
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    events.append(ParseEvent(kind="content", text=self._buf[:emit_len]))
                    self._buf = self._buf[emit_len:]
                return

            pos, marker = min(hits, key=lambda x: (x[0], -len(x[1])))
            if pos > 0:
                events.append(ParseEvent(kind="content", text=self._buf[:pos]))
            self._buf = self._buf[pos + len(marker) :]
            if marker in self._think_opens:
                self._mode = "think"
            elif marker in self._think_closes or marker in self._wrapper_tags:
                continue
            elif marker in self._call_opens:
                self._call_buf = ""
                self._mode = "call"


class Hy4Dialect(ChatDialect):
    """Hy4.1-Flash chat dialect plugin (matching serve/fixtures/hy4_flash/chat_template.jinja)."""

    name = "hy4"
    aliases = ("hy4-flash", "hy4.1", "hy4.1-flash")
    thinking_tags = ("<think:opensource>", "</think:opensource>")
    eos_token = "<｜hy_end:opensource｜>"
    default_template = _HY4_TEMPLATE

    def __init__(self, tag_suffix: str = ":opensource") -> None:
        self.tag_suffix = tag_suffix
        self.thinking_tags = (f"<think{tag_suffix}>", f"</think{tag_suffix}>")
        self.eos_token = f"<｜hy_end{tag_suffix}｜>"

    @staticmethod
    def _normalize_effort(kwargs: Mapping[str, Any]) -> str:
        enable_thinking = _extract_kwarg(kwargs, "enable_thinking", None)
        raw = _extract_kwarg(kwargs, "reasoning_effort", None)
        if enable_thinking is False:
            return "no_think"
        if raw is None:
            return "high"
        key = str(raw).strip().lower()
        if key in ("no_think", "none", "off", "minimal", "disabled", "false"):
            return "no_think"
        if key in ("low", "medium", "high", "xhigh", "max", "auto", "default"):
            return "high"
        raise TemplateRenderError(f"reasoning_effort error : {raw}, should be no_think/high")

    @staticmethod
    def _cluster_tool_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Cluster consecutive tool messages and reorder by preceding assistant tool_call ids."""
        out: list[dict[str, Any]] = []
        i = 0
        n = len(messages)
        while i < n:
            if messages[i].get("role") != "tool":
                out.append(messages[i])
                i += 1
                continue
            cluster: list[dict[str, Any]] = []
            while i < n and messages[i].get("role") == "tool":
                cluster.append(messages[i])
                i += 1
            # Reorder cluster if preceded by an assistant turn with complete matching tool_call ids.
            ordered = cluster
            if out and out[-1].get("role") == "assistant" and out[-1].get("tool_calls"):
                tc_ids = [tc.get("id") or tc.get("tool_call_id") for tc in out[-1]["tool_calls"]]
                if all(tc_ids) and len(tc_ids) == len(cluster):
                    by_id: dict[str, list[dict[str, Any]]] = {}
                    for cm in cluster:
                        mid = cm.get("tool_call_id") or cm.get("id")
                        if mid:
                            by_id.setdefault(mid, []).append(cm)
                    if all(len(by_id.get(tid, [])) == 1 for tid in tc_ids):
                        ordered = [by_id[tid][0] for tid in tc_ids]
            out.append({"role": "tool", "responses": [_flatten_text(m.get("content")) for m in ordered]})
        return out

    def normalize_messages(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        **kwargs: Any,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, dict[str, Any]]:
        norm_msgs: list[dict[str, Any]] = []
        for m in messages:
            mc = copy.deepcopy(dict(m))
            if mc.get("role") == "developer":
                mc["role"] = "system"
            if mc.get("role") == "assistant" and mc.get("tool_calls"):
                for tc in mc["tool_calls"]:
                    fn = tc.get("function") if isinstance(tc, Mapping) and "function" in tc else tc
                    if isinstance(fn, dict):
                        fn["arguments"] = _parse_args_dict(fn.get("arguments"))
            if mc.get("role") != "tool":
                mc["content"] = _flatten_text(mc.get("content"))
            norm_msgs.append(mc)

        effort = self._normalize_effort(kwargs)
        preserved = _extract_kwarg(kwargs, "preserved_thinking", None)
        if preserved is None:
            preserved = _extract_kwarg(kwargs, "preserve_thinking", None)
        if preserved is None:
            clear = _extract_kwarg(kwargs, "clear_thinking", None)
            if isinstance(clear, bool):
                preserved = not clear
        if preserved is None:
            preserved = bool(tools)

        norm_tools = [copy.deepcopy(dict(t)) for t in tools] if tools else None
        tpl_kwargs: dict[str, Any] = {
            "reasoning_effort": effort,
            "preserved_thinking": bool(preserved),
            "tag_suffix": kwargs.get("tag_suffix", self.tag_suffix),
        }
        return norm_msgs, norm_tools, tpl_kwargs

    def render(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        template_source: str | None = None,
        force_fallback: bool = False,
        **kwargs: Any,
    ) -> str:
        norm_msgs, norm_tools, tpl_kwargs = self.normalize_messages(messages, tools=tools, **kwargs)
        if template_source is None:
            # Built-in template expects pre-clustered tool responses for fallback compatibility.
            render_msgs = self._cluster_tool_messages(norm_msgs)
            src = self.default_template
        else:
            # External fixture template (e.g. serve/fixtures/hy4_flash/chat_template.jinja) clusters tools itself.
            render_msgs = norm_msgs
            tpl_kwargs.pop("tag_suffix", None)
            src = template_source
        renderer = ChatTemplateRenderer(src, force_fallback=force_fallback)
        return renderer.render(
            render_msgs,
            tools=norm_tools,
            add_generation_prompt=add_generation_prompt,
            bos_token=self.bos_token,
            eos_token=self.eos_token,
            **tpl_kwargs,
        )

    def create_stream_parser(
        self,
        *,
        thinking: bool = False,
        tools: Sequence[Mapping[str, Any]] | None = None,
        **kwargs: Any,
    ) -> StreamParser:
        return _ArgTagStreamParser(
            thinking=thinking,
            tools=tools,
            tag_suffix=str(kwargs.get("tag_suffix", self.tag_suffix)),
            accept_unsuffixed=True,
        )


# ---------------------------------------------------------------------------
# 3. Qwen4MoE Dialect
# ---------------------------------------------------------------------------

_QWEN4_TEMPLATE = r"""{%- if not messages -%}
    {{- raise_exception('No messages provided.') -}}
{%- endif -%}
{%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 'xhigh' -%}
{%- set think_on = (enable_thinking is not defined) or (enable_thinking is true) -%}
{%- set keep_think = (preserve_thinking is not defined) or (preserve_thinking is true) or (preserve_thinking is none) -%}
{%- set sysns = namespace(count=0, text='') -%}
{%- for m in messages -%}
    {%- if sysns.count == loop.index0 and (m.role == 'system' or m.role == 'developer') -%}
        {%- set st = m.content | trim -%}
        {%- if st -%}
            {%- set sysns.text = sysns.text ~ ('\n' if sysns.text else '') ~ st -%}
        {%- endif -%}
        {%- set sysns.count = sysns.count + 1 -%}
    {%- endif -%}
{%- endfor -%}
{%- set ri = '' -%}
{%- if think_on -%}
    {%- if eff == 'xhigh' -%}
        {%- set ri = 'Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.' -%}
    {%- elif eff == 'low' -%}
        {%- set ri = 'Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.' -%}
    {%- endif -%}
{%- endif -%}
{%- if tools -%}
    {{- '<|im_start|>system\n' -}}
    {%- if ri -%}{{- ri ~ '\n\n' -}}{%- endif -%}
    {{- '# Tools\n\nYou have access to the following functions:\n\n<tools>' -}}
    {%- for t in tools -%}{{- '\n' ~ (t | tojson) -}}{%- endfor -%}
    {{- '\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n</tool_call>' -}}
    {%- if sysns.text -%}{{- '\n\n' ~ sysns.text -}}{%- endif -%}
    {{- '<|im_end|>\n' -}}
{%- elif sysns.text or ri -%}
    {{- '<|im_start|>system\n' ~ (ri ~ '\n\n' if (ri and sysns.text) else ri) ~ sysns.text ~ '<|im_end|>\n' -}}
{%- endif -%}
{%- set qns = namespace(last_user=-1) -%}
{%- for m in messages -%}
    {%- if m.role == 'user' -%}{{- '' -}}{%- set qns.last_user = loop.index0 -%}{%- endif -%}
{%- endfor -%}
{%- for m in messages -%}
    {%- if loop.index0 >= sysns.count -%}
        {%- if m.role == 'system' or m.role == 'developer' -%}
            {{- raise_exception('System message must be at the beginning.') -}}
        {%- elif m.role == 'user' -%}
            {{- '<|im_start|>user\n' ~ (m.content | trim) ~ '<|im_end|>\n' -}}
        {%- elif m.role == 'assistant' -%}
            {%- set rc = (m.reasoning_content | trim) if (m.reasoning_content is defined and m.reasoning_content is string) else '' -%}
            {%- set body = m.content | trim -%}
            {%- if keep_think or loop.index0 > qns.last_user -%}
                {{- '<|im_start|>assistant\n<think>\n' ~ rc ~ '\n</think>\n\n' ~ body -}}
            {%- else -%}
                {{- '<|im_start|>assistant\n' ~ body -}}
            {%- endif -%}
            {%- if m.tool_calls is defined and m.tool_calls -%}
                {%- for tc in m.tool_calls -%}
                    {%- set fn = tc.function if tc.function is defined else tc -%}
                    {{- ('\n\n' if (loop.first and body) else ('' if loop.first else '\n')) ~ '<tool_call>\n<function=' ~ fn.name ~ '>\n' -}}
                    {%- for k, v in fn.arguments | items -%}
                        {{- '<parameter=' ~ k ~ '>\n' ~ (v if v is string else (v | tojson)) ~ '\n</parameter>\n' -}}
                    {%- endfor -%}
                    {{- '</function>\n</tool_call>' -}}
                {%- endfor -%}
            {%- endif -%}
            {{- '<|im_end|>\n' -}}
        {%- elif m.role == 'tool' -%}
            {%- if loop.first or loop.previtem.role != 'tool' -%}{{- '<|im_start|>user' -}}{%- endif -%}
            {{- '\n<tool_response>\n' ~ (m.content | trim) ~ '\n</tool_response>' -}}
            {%- if loop.last or loop.nextitem.role != 'tool' -%}{{- '<|im_end|>\n' -}}{%- endif -%}
        {%- else -%}
            {{- raise_exception('Unexpected message role.') -}}
        {%- endif -%}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n' -}}
    {%- if think_on -%}{{- '<think>\n' -}}{%- else -%}{{- '<think>\n\n</think>\n\n' -}}{%- endif -%}
{%- endif -%}"""


class Qwen4StreamParser(StreamParser):
    """Streaming parser for Qwen4MoE (`<think>...</think>` + XML `<tool_call><function=...><parameter=...>`)."""

    _FUNC_RE = re.compile(r"<function=([^>\n]+)>\s*(.*?)\s*</function>", re.DOTALL)
    _PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.DOTALL)

    def __init__(self, *, thinking: bool = True, tools: Sequence[Mapping[str, Any]] | None = None) -> None:
        self._mode = "think" if thinking else "text"
        self._buf = ""
        self._call_buf = ""
        self._schemas = _build_tool_schemas(tools)
        self._call_seq = 0
        self._strip_lead_content = False

    def _parse_call(self, body: str) -> ToolCall | None:
        fm = self._FUNC_RE.search(body)
        if not fm:
            return None
        name = fm.group(1).strip()
        inner = fm.group(2)
        schema = self._schemas.get(name, {})
        args: dict[str, Any] = {}
        for pm in self._PARAM_RE.finditer(inner):
            key = pm.group(1).strip()
            raw_val = pm.group(2)
            args[key] = _coerce_arg_value(raw_val, schema.get(key))
        self._call_seq += 1
        return ToolCall(name=name, arguments=args, id=f"q4_call_{self._call_seq}")

    def feed(self, chunk: str) -> list[ParseEvent]:
        if not chunk:
            return []
        events: list[ParseEvent] = []
        self._buf += chunk
        self._drain(events, eof=False)
        return events

    def finish(self) -> list[ParseEvent]:
        events: list[ParseEvent] = []
        self._drain(events, eof=True)
        return events

    def _emit_content(self, events: list[ParseEvent], text: str) -> None:
        if self._strip_lead_content:
            text = text.lstrip("\r\n")
            if text:
                self._strip_lead_content = False
        if text:
            events.append(ParseEvent(kind="content", text=text))

    def _drain(self, events: list[ParseEvent], *, eof: bool) -> None:
        while True:
            if self._mode == "think":
                # </think> or <tool_call> ends reasoning in Qwen4.
                marks = ("</think>", "<tool_call>")
                hits = [(self._buf.find(m), m) for m in marks if self._buf.find(m) >= 0]
                if hits:
                    idx, m = min(hits, key=lambda x: x[0])
                    if idx > 0:
                        events.append(ParseEvent(kind="reasoning", text=self._buf[:idx]))
                    if m == "</think>":
                        self._buf = self._buf[idx + len(m) :]
                        self._mode = "text"
                        self._strip_lead_content = True
                    else:
                        self._buf = self._buf[idx + len(m) :]
                        self._call_buf = ""
                        self._mode = "call"
                    continue
                if eof:
                    if self._buf:
                        events.append(ParseEvent(kind="reasoning", text=self._buf))
                        self._buf = ""
                    return
                hold = _partial_suffix_len(self._buf, marks)
                keep = len(self._buf) - hold
                if keep > 0:
                    events.append(ParseEvent(kind="reasoning", text=self._buf[:keep]))
                    self._buf = self._buf[keep:]
                return

            if self._mode == "call":
                end_tag = "</tool_call>"
                idx = self._buf.find(end_tag)
                if idx >= 0:
                    body = self._call_buf + self._buf[:idx]
                    self._call_buf = ""
                    self._buf = self._buf[idx + len(end_tag) :]
                    self._mode = "text"
                    tc = self._parse_call(body)
                    if tc is not None:
                        events.append(ParseEvent(kind="tool_call", tool_call=tc, name=tc.name, call_id=tc.id))
                    continue
                if eof:
                    self._emit_content(events, "<tool_call>" + self._call_buf + self._buf)
                    self._call_buf = ""
                    self._buf = ""
                    self._mode = "text"
                    return
                hold = _partial_suffix_len(self._buf, (end_tag,))
                keep = len(self._buf) - hold
                if keep > 0:
                    self._call_buf += self._buf[:keep]
                    self._buf = self._buf[keep:]
                return

            # self._mode == "text"
            if not self._buf:
                return
            marks = ("<think>", "</think>", "<tool_call>")
            hits = [(self._buf.find(m), m) for m in marks if self._buf.find(m) >= 0]
            if not hits:
                if eof:
                    self._emit_content(events, self._buf)
                    self._buf = ""
                    return
                hold = _partial_suffix_len(self._buf, marks)
                keep = len(self._buf) - hold
                if keep > 0:
                    self._emit_content(events, self._buf[:keep])
                    self._buf = self._buf[keep:]
                return

            pos, m = min(hits, key=lambda x: x[0])
            if pos > 0:
                self._emit_content(events, self._buf[:pos])
            self._buf = self._buf[pos + len(m) :]
            if m == "<think>":
                self._mode = "think"
            elif m == "</think>":
                self._strip_lead_content = True
            elif m == "<tool_call>":
                self._call_buf = ""
                self._mode = "call"


class Qwen4MoEDialect(ChatDialect):
    """Qwen4MoE ChatML + XML tool-call dialect plugin."""

    name = "qwen4moe"
    aliases = ("qwen4", "qwen4-moe", "qwen")
    thinking_tags = ("<think>", "</think>")
    eos_token = "<|im_end|>"
    default_template = _QWEN4_TEMPLATE

    def normalize_messages(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        **kwargs: Any,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, dict[str, Any]]:
        norm_msgs: list[dict[str, Any]] = []
        for m in messages:
            mc = copy.deepcopy(dict(m))
            mc["content"] = _flatten_text(mc.get("content"))
            if mc.get("role") == "assistant" and mc.get("tool_calls"):
                for tc in mc["tool_calls"]:
                    fn = tc.get("function") if isinstance(tc, Mapping) and "function" in tc else tc
                    if isinstance(fn, dict):
                        fn["arguments"] = _parse_args_dict(fn.get("arguments"))
            norm_msgs.append(mc)

        enable_thinking = _extract_kwarg(kwargs, "enable_thinking", True)
        if not isinstance(enable_thinking, bool):
            raise TemplateRenderError(f"Unexpected enable_thinking {enable_thinking!r}.")

        preserve = _extract_kwarg(kwargs, "preserve_thinking", None)
        clear = _extract_kwarg(kwargs, "clear_thinking", None)
        if preserve is None and isinstance(clear, bool):
            preserve = not clear
        if preserve is not None and not isinstance(preserve, bool):
            raise TemplateRenderError(f"Unexpected preserve_thinking {preserve}. Expected true, false or none.")

        raw_eff = _extract_kwarg(kwargs, "reasoning_effort", None)
        eff = "xhigh"
        if raw_eff is not None:
            key = str(raw_eff).strip().lower()
            if key in ("none", "off", "disabled"):
                enable_thinking = False
            elif key in ("high", "xhigh", "max", "auto"):
                eff = "xhigh"
            elif key in ("medium", "low"):
                eff = key
            else:
                raise TemplateRenderError(
                    f"Unexpected reasoning effort {raw_eff}. Supported types are xhigh (default), medium, and low."
                )

        norm_tools = [copy.deepcopy(dict(t)) for t in tools] if tools else None
        tpl_kwargs: dict[str, Any] = {
            "enable_thinking": enable_thinking,
            "reasoning_effort": eff,
            "preserve_thinking": True if preserve is None else preserve,
        }
        return norm_msgs, norm_tools, tpl_kwargs

    def create_stream_parser(
        self,
        *,
        thinking: bool = True,
        tools: Sequence[Mapping[str, Any]] | None = None,
        **kwargs: Any,
    ) -> StreamParser:
        return Qwen4StreamParser(thinking=thinking, tools=tools)


# ---------------------------------------------------------------------------
# 4. IK2 (Inkling 2) Dialect
# ---------------------------------------------------------------------------

_IK2_EFFORT_MAP: dict[str, float] = {
    "none": 0.0,
    "minimal": 0.1,
    "low": 0.2,
    "medium": 0.7,
    "high": 0.9,
    "xhigh": 0.99,
    "max": 0.99,
}

_IK2_TEMPLATE = r"""{%- set role_tok = {'user': '<|message_user|>', 'assistant': '<|message_model|>', 'system': '<|message_system|>', 'tool': '<|message_tool|>'} -%}
{%- if tools -%}
    {{- '<|message_system|>tool_declare<|content_xml|>' ~ (tools | tojson(sort_keys=true, separators=(',', ':'))) ~ '<|end_message|>' -}}
{%- endif -%}
{%- set st = namespace(effort_emitted=false) -%}
{%- for m in messages -%}
    {%- if not st.effort_emitted and m.role != 'system' -%}
        {{- '<|message_system|><|content_text|>Thinking effort level: ' ~ effort_display ~ '<|end_message|>' -}}
        {%- set st.effort_emitted = true -%}
    {%- endif -%}
    {%- set rtok = role_tok[m.role] ~ (m.name if (m.name is defined and m.name) else '') -%}
    {%- if m.role == 'assistant' and m.reasoning_content is defined and m.reasoning_content -%}
        {{- rtok ~ '<|content_thinking|>' ~ m.reasoning_content ~ '<|end_message|>' -}}
    {%- endif -%}
    {%- if m.content or not (m.role == 'assistant' and (m.tool_calls or m.reasoning_content)) -%}
        {{- rtok ~ '<|content_text|>' ~ m.content ~ '<|end_message|>' -}}
    {%- endif -%}
    {%- if m.role == 'assistant' and m.tool_calls is defined and m.tool_calls -%}
        {%- for tc in m.tool_calls -%}
            {%- set fn = tc.function if tc.function is defined else tc -%}
            {{- '<|message_model|>' ~ fn.name ~ '<|content_invoke_tool_json|>' ~ ({'name': fn.name, 'args': fn.arguments} | tojson(sort_keys=false, separators=(',', ':'))) ~ '<|end_message|>' -}}
        {%- endfor -%}
    {%- endif -%}
    {%- if m.role == 'assistant' -%}
        {{- '<|content_model_end_sampling|>' -}}
    {%- endif -%}
{%- endfor -%}
{%- if not st.effort_emitted -%}
    {{- '<|message_system|><|content_text|>Thinking effort level: ' ~ effort_display ~ '<|end_message|>' -}}
{%- endif -%}"""


class IK2StreamParser(StreamParser):
    """Streaming parser for IK2 (`<|message_model|><|content_thinking|>` / `<|content_text|>` / `<|content_invoke_tool_json|>`)."""

    MARK_MODEL = "<|message_model|>"
    MARK_THINK = "<|content_thinking|>"
    MARK_TEXT = "<|content_text|>"
    MARK_TOOL = "<|content_invoke_tool_json|>"
    MARK_END = "<|end_message|>"
    MARK_STOP = "<|content_model_end_sampling|>"

    def __init__(self, *, thinking: bool = False) -> None:
        self._mode = "think" if thinking else "idle"  # idle | header | think | text | tool
        self._buf = ""
        self._header = ""
        self._tool_buf = ""
        self._call_seq = 0
        self._decoder = json.JSONDecoder(strict=False)

    def feed(self, chunk: str) -> list[ParseEvent]:
        if not chunk:
            return []
        events: list[ParseEvent] = []
        self._buf += chunk
        self._drain(events, eof=False)
        return events

    def finish(self) -> list[ParseEvent]:
        events: list[ParseEvent] = []
        self._drain(events, eof=True)
        return events

    def _drain(self, events: list[ParseEvent], *, eof: bool) -> None:
        while True:
            if self._mode in ("think", "text"):
                marks = (self.MARK_END, self.MARK_STOP)
                hits = [(self._buf.find(m), m) for m in marks if self._buf.find(m) >= 0]
                kind = "reasoning" if self._mode == "think" else "content"
                if hits:
                    idx, m = min(hits, key=lambda x: x[0])
                    if idx > 0:
                        events.append(ParseEvent(kind=kind, text=self._buf[:idx]))
                    self._buf = self._buf[idx + len(m) :]
                    self._mode = "idle"
                    continue
                if eof:
                    if self._buf:
                        events.append(ParseEvent(kind=kind, text=self._buf))
                        self._buf = ""
                    return
                hold = _partial_suffix_len(self._buf, marks)
                keep = len(self._buf) - hold
                if keep > 0:
                    events.append(ParseEvent(kind=kind, text=self._buf[:keep]))
                    self._buf = self._buf[keep:]
                return

            if self._mode == "tool":
                marks = (self.MARK_END, self.MARK_STOP)
                hits = [(self._buf.find(m), m) for m in marks if self._buf.find(m) >= 0]
                if hits:
                    idx, m = min(hits, key=lambda x: x[0])
                    raw_json = (self._tool_buf + self._buf[:idx]).strip()
                    self._tool_buf = ""
                    self._buf = self._buf[idx + len(m) :]
                    self._mode = "idle"
                    try:
                        payload = self._decoder.decode(raw_json)
                        if isinstance(payload, Mapping):
                            name = str(payload.get("name") or self._header.strip())
                            args = payload.get("args")
                            if isinstance(args, Mapping) and name:
                                self._call_seq += 1
                                tc = ToolCall(name=name, arguments=dict(args), id=f"ik2_call_{self._call_seq}")
                                events.append(ParseEvent(kind="tool_call", tool_call=tc, name=tc.name, call_id=tc.id))
                                continue
                    except ValueError:
                        pass
                    if raw_json:
                        events.append(ParseEvent(kind="content", text=raw_json))
                    continue
                if eof:
                    raw = (self._tool_buf + self._buf).strip()
                    if raw:
                        events.append(ParseEvent(kind="content", text=raw))
                    self._tool_buf = ""
                    self._buf = ""
                    self._mode = "idle"
                    return
                hold = _partial_suffix_len(self._buf, marks)
                keep = len(self._buf) - hold
                if keep > 0:
                    self._tool_buf += self._buf[:keep]
                    self._buf = self._buf[keep:]
                return

            # self._mode in ("idle", "header")
            if not self._buf:
                return
            marks = (self.MARK_MODEL, self.MARK_THINK, self.MARK_TEXT, self.MARK_TOOL, self.MARK_STOP, self.MARK_END)
            hits = [(self._buf.find(m), m) for m in marks if self._buf.find(m) >= 0]
            if not hits:
                if eof:
                    if self._mode == "idle" and self._buf:
                        events.append(ParseEvent(kind="content", text=self._buf))
                    self._buf = ""
                    return
                hold = _partial_suffix_len(self._buf, marks)
                keep = len(self._buf) - hold
                if keep > 0:
                    if self._mode == "header":
                        self._header += self._buf[:keep]
                    else:
                        events.append(ParseEvent(kind="content", text=self._buf[:keep]))
                    self._buf = self._buf[keep:]
                return

            pos, m = min(hits, key=lambda x: x[0])
            if pos > 0:
                if self._mode == "header":
                    self._header += self._buf[:pos]
                else:
                    events.append(ParseEvent(kind="content", text=self._buf[:pos]))
            self._buf = self._buf[pos + len(m) :]
            if m == self.MARK_MODEL:
                self._header = ""
                self._mode = "header"
            elif m == self.MARK_THINK:
                self._mode = "think"
            elif m == self.MARK_TEXT:
                self._mode = "text"
            elif m == self.MARK_TOOL:
                self._tool_buf = ""
                self._mode = "tool"
            else:
                self._mode = "idle"


class IK2Dialect(ChatDialect):
    """IK2 (Inkling 2) structured message-block dialect plugin."""

    name = "ik2"
    aliases = ("inkling2", "inkling-2")
    thinking_tags = ("<|content_thinking|>", "<|end_message|>")
    eos_token = "<|content_model_end_sampling|>"
    default_template = _IK2_TEMPLATE

    def normalize_messages(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        **kwargs: Any,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, dict[str, Any]]:
        call_id_to_name: dict[str, str] = {}
        norm_msgs: list[dict[str, Any]] = []
        for m in messages:
            mc = copy.deepcopy(dict(m))
            if mc.get("role") == "developer":
                mc["role"] = "system"
            mc["content"] = _flatten_text(mc.get("content"))
            if mc.get("role") == "assistant" and mc.get("tool_calls"):
                for tc in mc["tool_calls"]:
                    fn = tc.get("function") if isinstance(tc, Mapping) and "function" in tc else tc
                    if isinstance(fn, dict):
                        fn["arguments"] = dict(sorted(_parse_args_dict(fn.get("arguments")).items()))
                        if tc.get("id") and fn.get("name"):
                            call_id_to_name[str(tc["id"])] = str(fn["name"])
            if mc.get("role") == "tool" and not mc.get("name"):
                tcid = mc.get("tool_call_id")
                if tcid and str(tcid) in call_id_to_name:
                    mc["name"] = call_id_to_name[str(tcid)]
            norm_msgs.append(mc)

        enable_thinking = _extract_kwarg(kwargs, "enable_thinking", True)
        raw_eff = _extract_kwarg(kwargs, "reasoning_effort", None)
        if enable_thinking is False:
            num = 0.0
        elif raw_eff is None:
            num = 0.9
        elif isinstance(raw_eff, (int, float)) and not isinstance(raw_eff, bool):
            num = float(raw_eff)
        else:
            key = str(raw_eff).strip().lower()
            if key not in _IK2_EFFORT_MAP:
                raise TemplateRenderError(f"Unknown reasoning_effort: {raw_eff}")
            num = _IK2_EFFORT_MAP[key]
        if num < 0.0 or num > 0.99:
            raise TemplateRenderError("reasoning_effort must be in [0.0, 0.99]")
        effort_display = "0" if num == 0.0 else str(num)

        norm_tools = None
        if tools:
            norm_tools = []
            for t in tools:
                fn = t.get("function") if isinstance(t, Mapping) and "function" in t else t
                norm_tools.append(
                    {
                        "description": fn.get("description") or "",
                        "name": fn["name"],
                        "parameters": fn.get("parameters") or {},
                        "type": t.get("type", "function") if isinstance(t, Mapping) else "function",
                    }
                )
        return norm_msgs, norm_tools, {"reasoning_effort": num, "effort_display": effort_display}

    def create_stream_parser(
        self,
        *,
        thinking: bool = False,
        tools: Sequence[Mapping[str, Any]] | None = None,
        **kwargs: Any,
    ) -> StreamParser:
        return IK2StreamParser(thinking=thinking)


# ---------------------------------------------------------------------------
# 5. GLM-5.3 Dialect
# ---------------------------------------------------------------------------

_GLM53_TEMPLATE = r"""[gMASK]<sop><|system|>Reasoning Effort: {{ effective_effort | capitalize }}
{%- if tools -%}
<|system|>
# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{%- for t in tools -%}
{%- set fn = t.function if t.function is defined else t %}
{{ fn | tojson(ensure_ascii=False) }}
{%- endfor %}
</tools>

For each function call, output the function name and arguments within the following XML format:
<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value></tool_call>
{%- endif -%}
{%- set ns = namespace(last_user=-1) -%}
{%- for m in messages -%}
    {%- if m.role == 'user' -%}{%- set ns.last_user = loop.index0 -%}{%- endif -%}
{%- endfor -%}
{%- for m in messages -%}
    {%- if m.role == 'system' -%}
        {{- '<|system|>' ~ m.content -}}
    {%- elif m.role == 'user' -%}
        {{- '<|user|>' ~ m.content -}}
    {%- elif m.role == 'assistant' -%}
        {{- '<|assistant|>' -}}
        {%- set rc = m.reasoning_content if (m.reasoning_content is defined and m.reasoning_content is string) else none -%}
        {%- if (not clear_thinking or loop.index0 > ns.last_user) and rc is not none -%}
            {{- '<think>' ~ rc ~ '</think>' -}}
        {%- else -%}
            {{- '<think></think>' -}}
        {%- endif -%}
        {%- set body = m.content | trim -%}
        {%- if body -%}{{- body -}}{%- endif -%}
        {%- if m.tool_calls is defined and m.tool_calls -%}
            {%- for tc in m.tool_calls -%}
                {%- set fn = tc.function if tc.function is defined else tc -%}
                {{- '<tool_call>' ~ fn.name -}}
                {%- for k, v in fn.arguments | items -%}
                    {{- '<arg_key>' ~ k ~ '</arg_key><arg_value>' ~ (v if v is string else (v | tojson(ensure_ascii=False))) ~ '</arg_value>' -}}
                {%- endfor -%}
                {{- '</tool_call>' -}}
            {%- endfor -%}
        {%- endif -%}
    {%- elif m.role == 'tool' -%}
        {%- if loop.first or loop.previtem.role != 'tool' -%}{{- '<|observation|>' -}}{%- endif -%}
        {{- '<tool_response>' ~ m.content ~ '</tool_response>' -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {%- if enable_thinking is defined and enable_thinking is false -%}
        {{- '<|assistant|><think></think>' -}}
    {%- else -%}
        {{- '<|assistant|><think>' -}}
    {%- endif -%}
{%- endif -%}"""


class GLM53Dialect(ChatDialect):
    """GLM-5.3 chat dialect plugin."""

    name = "glm53"
    aliases = ("glm-5.3", "glm5", "glm_dsa")
    thinking_tags = ("<think>", "</think>")
    eos_token = "<|user|>"
    default_template = _GLM53_TEMPLATE

    def normalize_messages(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        **kwargs: Any,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, dict[str, Any]]:
        norm_msgs: list[dict[str, Any]] = []
        for m in messages:
            mc = copy.deepcopy(dict(m))
            if mc.get("role") == "developer":
                mc["role"] = "system"
            mc["content"] = _flatten_text(mc.get("content"))
            if mc.get("role") == "assistant" and mc.get("tool_calls"):
                for tc in mc["tool_calls"]:
                    fn = tc.get("function") if isinstance(tc, Mapping) and "function" in tc else tc
                    if isinstance(fn, dict):
                        fn["arguments"] = _parse_args_dict(fn.get("arguments"))
            norm_msgs.append(mc)

        clear = _extract_kwarg(kwargs, "clear_thinking", None)
        if clear is None:
            preserve = _extract_kwarg(kwargs, "preserve_thinking", None)
            clear = (not preserve) if isinstance(preserve, bool) else False

        enable_thinking = _extract_kwarg(kwargs, "enable_thinking", True)
        raw_eff = _extract_kwarg(kwargs, "reasoning_effort", None)
        eff = "max"
        if raw_eff is not None:
            key = str(raw_eff).strip().lower()
            if key in ("low", "high", "max"):
                eff = key
            elif key in ("medium",):
                eff = "high"
            elif key in ("none", "off", "disabled"):
                enable_thinking = False
                eff = "low"

        norm_tools = [copy.deepcopy(dict(t)) for t in tools] if tools else None
        return norm_msgs, norm_tools, {
            "effective_effort": eff,
            "reasoning_effort": eff,
            "clear_thinking": bool(clear),
            "enable_thinking": bool(enable_thinking),
        }

    def create_stream_parser(
        self,
        *,
        thinking: bool = True,
        tools: Sequence[Mapping[str, Any]] | None = None,
        **kwargs: Any,
    ) -> StreamParser:
        return _ArgTagStreamParser(
            thinking=thinking,
            tools=tools,
            tag_suffix="",
            accept_unsuffixed=True,
            allow_string_union=True,
        )


# ---------------------------------------------------------------------------
# 6. DS4 (DeepSeek-V4.1) Dialect
# ---------------------------------------------------------------------------

_DS4_TEMPLATE = r"""{{- '<｜begin▁of▁sentence｜>' -}}
{%- set think_on = (enable_thinking is not defined) or (enable_thinking is true) -%}
{%- set keep_think = preserve_thinking if preserve_thinking is defined else (true if tools else false) -%}
{%- set effort_line = ('Reasoning Effort: ' ~ budget ~ ' (range 1-100, the higher the value, the more thorough the reasoning)\n\n') if think_on else '' -%}
{%- set ns = namespace(last_user=-1) -%}
{%- for m in messages -%}
    {%- if m.role == 'user' -%}{%- set ns.last_user = loop.index0 -%}{%- endif -%}
{%- endfor -%}
{%- if messages and messages[0].role == 'system' -%}
    {{- '<｜System｜>' ~ effort_line ~ messages[0].content -}}
    {%- if tools -%}
        {{- '\n\n## Tools\n\n<｜DSML｜ calls>\n' -}}
        {%- for t in tools -%}{{- (t | tojson) ~ ('' if loop.last else '\n') -}}{%- endfor -%}
    {%- endif -%}
{%- elif tools or think_on -%}
    {{- '<｜System｜>' ~ effort_line -}}
    {%- if tools -%}
        {{- '## Tools\n\n<｜DSML｜ calls>\n' -}}
        {%- for t in tools -%}{{- (t | tojson) ~ ('' if loop.last else '\n') -}}{%- endfor -%}
    {%- endif -%}
{%- endif -%}
{%- for m in messages -%}
    {%- set i = loop.index0 -%}
    {%- if m.role == 'system' and i == 0 -%}
    {%- elif m.role in ['user', 'tool', 'system'] -%}
        {%- set prev_role = loop.previtem.role if (not loop.first) else '' -%}
        {%- set next_role = loop.nextitem.role if (not loop.last) else '' -%}
        {%- if prev_role in ['user', 'tool'] or (prev_role == 'system' and i - 1 > 0) -%}
            {{- '\n\n' -}}
        {%- else -%}
            {{- '<｜User｜>' -}}
        {%- endif -%}
        {%- if m.role == 'tool' -%}
            {{- '<tool_result>' ~ m.content ~ '</tool_result>' -}}
        {%- else -%}
            {{- m.content -}}
        {%- endif -%}
        {%- if next_role not in ['user', 'tool', 'system'] -%}
            {%- if (not loop.last) or add_generation_prompt -%}
                {%- if think_on and (keep_think or i >= ns.last_user) -%}
                    {{- '<｜Assistant｜><think>' -}}
                {%- else -%}
                    {{- '<｜Assistant｜></think>' -}}
                {%- endif -%}
            {%- endif -%}
        {%- endif -%}
    {%- elif m.role == 'assistant' -%}
        {%- if think_on and (keep_think or i > ns.last_user) -%}
            {{- (m.reasoning_content if (m.reasoning_content is defined and m.reasoning_content) else '') ~ '</think>' -}}
        {%- endif -%}
        {{- m.content -}}
        {%- if m.tool_calls is defined and m.tool_calls -%}
            {{- '\n\n<｜DSML｜ calls>\n' -}}
            {%- for tc in m.tool_calls -%}
                {%- set fn = tc.function if tc.function is defined else tc -%}
                {{- '<｜DSML｜ invoke name="' ~ fn.name ~ '">\n' -}}
                {%- for k, v in fn.arguments | items -%}
                    {{- '<｜DSML｜ parameter name="' ~ k ~ '" string="' ~ ('true' if v is string else 'false') ~ '">' ~ (v if v is string else (v | tojson)) ~ '</｜DSML｜ parameter>' -}}
                    {%- if not loop.last -%}{{- '\n' -}}{%- endif -%}
                {%- endfor -%}
                {{- '\n</｜DSML｜ invoke>' -}}{%- if not loop.last -%}{{- '\n' -}}{%- endif -%}
            {%- endfor -%}
            {{- '\n</｜DSML｜ calls>' -}}
        {%- endif -%}
        {{- '<｜end▁of▁sentence｜>' -}}
    {%- endif -%}
{%- endfor -%}"""


class DS4StreamParser(StreamParser):
    """Streaming parser for DeepSeek-V4.1 (`<think>...</think>` + `<｜DSML｜ calls>...</｜DSML｜ calls>`).

    Enforces all #2143 guarantees:
    1. Inside a DSML parameter value, a balanced `<｜DSML｜ invoke ...>...</｜DSML｜ invoke>`
       block (when the outer `</｜DSML｜ parameter>` still closes after it) is kept as literal
       parameter data rather than flattening it into outer arguments.
    2. An unclosed `<｜DSML｜ invoke ...>` is closed cleanly when the next `<｜DSML｜ invoke`
       or `</｜DSML｜ calls>` opens (or at EOF when complete parameters exist), and stray
       `</｜DSML｜ parameter>` closers are dropped cleanly.
    3. Native DSML written inside reasoning is preserved verbatim, and if the turn produces
       no answer content and no tool calls, the last complete DSML invoke in reasoning is
       salvaged at `finish()`.
    """

    MARK_DSML_OPEN = "<｜DSML｜ calls>"
    MARK_DSML_CLOSE = "</｜DSML｜ calls>"
    MARK_INVOKE_OPEN = "<｜DSML｜ invoke"
    MARK_INVOKE_CLOSE = "</｜DSML｜ invoke>"
    MARK_PARAM_OPEN = "<｜DSML｜ parameter"
    MARK_PARAM_CLOSE = "</｜DSML｜ parameter>"

    _INVOKE_HEAD_RE = re.compile(r'\s*name="([^"]+)"\s*>', re.DOTALL)
    _PARAM_HEAD_RE = re.compile(
        r'\s*name="([^"]+)"(?:\s+string="(true|false)")?\s*>',
        re.DOTALL,
    )

    def __init__(self, *, thinking: bool = True) -> None:
        self._mode = "think" if thinking else "text"  # think | text | dsml
        self._buf = ""
        self._dsml_buf = ""
        self._call_seq = 0
        self._reasoning_parts: list[str] = []
        self._saw_answer_content = False
        self._emitted_tool_calls = 0

    def _decode_param_value(self, raw_val: str, is_str: bool) -> Any:
        if is_str:
            return raw_val
        try:
            return json.loads(raw_val)
        except ValueError:
            return raw_val

    def _parse_dsml_block(self, body: str, *, allow_unclosed_tail: bool = False) -> list[ToolCall]:
        """Parse DSML invoke blocks honoring #2143 quoted nested calls and unclosed invokes."""
        calls: list[ToolCall] = []
        n = len(body)
        pos = 0

        def _commit_invoke(name: str, args: dict[str, Any]) -> None:
            if not name:
                return
            self._call_seq += 1
            calls.append(ToolCall(name=name, arguments=dict(args), id=f"ds4_call_{self._call_seq}"))

        while pos < n:
            inv_idx = body.find(self.MARK_INVOKE_OPEN, pos)
            if inv_idx < 0:
                break
            after_open = inv_idx + len(self.MARK_INVOKE_OPEN)
            hm = self._INVOKE_HEAD_RE.match(body, after_open)
            if hm is None:
                pos = after_open
                continue
            inv_name = hm.group(1).strip()
            cur = hm.end()
            args: dict[str, Any] = {}
            closed_properly = False

            while cur < n:
                # Find next structural tag at invoke level.
                p_idx = body.find(self.MARK_PARAM_OPEN, cur)
                ic_idx = body.find(self.MARK_INVOKE_CLOSE, cur)
                ni_idx = body.find(self.MARK_INVOKE_OPEN, cur)
                sp_idx = body.find(self.MARK_PARAM_CLOSE, cur)

                candidates: list[tuple[int, str]] = []
                if p_idx >= 0:
                    candidates.append((p_idx, "param_open"))
                if ic_idx >= 0:
                    candidates.append((ic_idx, "invoke_close"))
                if ni_idx >= 0:
                    candidates.append((ni_idx, "next_invoke"))
                if sp_idx >= 0:
                    candidates.append((sp_idx, "stray_param_close"))

                if not candidates:
                    cur = n
                    break

                nxt_pos, kind = min(candidates, key=lambda x: x[0])

                if kind == "stray_param_close":
                    # #2143: drop stray </｜DSML｜ parameter> closers cleanly.
                    cur = nxt_pos + len(self.MARK_PARAM_CLOSE)
                    continue

                if kind == "invoke_close":
                    cur = nxt_pos + len(self.MARK_INVOKE_CLOSE)
                    closed_properly = True
                    break

                if kind == "next_invoke":
                    # #2143: close unclosed invoke cleanly when next invoke opens.
                    cur = nxt_pos
                    closed_properly = True
                    break

                # kind == "param_open"
                pm = self._PARAM_HEAD_RE.match(body, nxt_pos + len(self.MARK_PARAM_OPEN))
                if pm is None:
                    cur = nxt_pos + len(self.MARK_PARAM_OPEN)
                    continue
                p_name = pm.group(1)
                is_str = (pm.group(2) != "false")
                val_start = pm.end()

                # Locate the matching </｜DSML｜ parameter>, treating balanced nested
                # <｜DSML｜ invoke>...</｜DSML｜ invoke> blocks inside the value as literal data
                # whenever the outer </｜DSML｜ parameter> still closes after them (#2143).
                scan = val_start
                nested_invoke_depth = 0
                nested_param_depth = 0
                param_end = -1
                while scan < n:
                    pc = body.find(self.MARK_PARAM_CLOSE, scan)
                    po = body.find(self.MARK_PARAM_OPEN, scan)
                    io = body.find(self.MARK_INVOKE_OPEN, scan)
                    ic = body.find(self.MARK_INVOKE_CLOSE, scan)

                    ev_list: list[tuple[int, str]] = []
                    if pc >= 0:
                        ev_list.append((pc, "pc"))
                    if po >= 0:
                        ev_list.append((po, "po"))
                    if io >= 0:
                        ev_list.append((io, "io"))
                    if ic >= 0:
                        ev_list.append((ic, "ic"))
                    if not ev_list:
                        break

                    ep, ek = min(ev_list, key=lambda x: x[0])
                    if ek == "io":
                        nested_invoke_depth += 1
                        scan = ep + len(self.MARK_INVOKE_OPEN)
                    elif ek == "po":
                        if nested_invoke_depth > 0:
                            # Only treat nested <｜DSML｜ parameter> as nested when another
                            # </｜DSML｜ parameter> exists later to close the outer parameter.
                            first_pc = body.find(self.MARK_PARAM_CLOSE, ep + len(self.MARK_PARAM_OPEN))
                            if first_pc >= 0 and body.find(self.MARK_PARAM_CLOSE, first_pc + len(self.MARK_PARAM_CLOSE)) >= 0:
                                nested_param_depth += 1
                        scan = ep + len(self.MARK_PARAM_OPEN)
                    elif ek == "ic":
                        if nested_invoke_depth > 0:
                            nested_invoke_depth -= 1
                            scan = ep + len(self.MARK_INVOKE_CLOSE)
                        else:
                            # Outer invoke closed before parameter closed -> truncated parameter.
                            break
                    else:  # ek == "pc"
                        if nested_param_depth > 0:
                            nested_param_depth -= 1
                            scan = ep + len(self.MARK_PARAM_CLOSE)
                        else:
                            param_end = ep
                            break

                if param_end < 0:
                    # Unclosed parameter: stop scanning this invoke cleanly.
                    cur = n
                    break

                raw_val = body[val_start:param_end]
                args[p_name] = self._decode_param_value(raw_val, is_str)
                cur = param_end + len(self.MARK_PARAM_CLOSE)

            if closed_properly or allow_unclosed_tail:
                _commit_invoke(inv_name, args)
            pos = cur

        return calls

    def _parse_dsml(self, body: str) -> list[ToolCall]:
        return self._parse_dsml_block(body, allow_unclosed_tail=True)

    def salvage_reasoning_tool_calls(self, reasoning_text: str) -> list[ToolCall]:
        """Salvage the last complete DSML invoke written inside reasoning (#2143)."""
        if not reasoning_text or self.MARK_INVOKE_OPEN not in reasoning_text:
            return []
        found = self._parse_dsml_block(reasoning_text, allow_unclosed_tail=False)
        if not found:
            return []
        return [found[-1]]

    def feed(self, chunk: str) -> list[ParseEvent]:
        if not chunk:
            return []
        events: list[ParseEvent] = []
        self._buf += chunk
        self._drain(events, eof=False)
        return events

    def finish(self) -> list[ParseEvent]:
        events: list[ParseEvent] = []
        self._drain(events, eof=True)
        # #2143: salvage last complete DSML call written in reasoning when the turn has no answer/calls.
        if not self._saw_answer_content and self._emitted_tool_calls == 0 and self._reasoning_parts:
            salvaged = self.salvage_reasoning_tool_calls("".join(self._reasoning_parts))
            for tc in salvaged:
                self._emitted_tool_calls += 1
                events.append(ParseEvent(kind="tool_call", tool_call=tc, name=tc.name, call_id=tc.id))
        return events

    def _emit_reasoning(self, events: list[ParseEvent], text: str) -> None:
        if text:
            self._reasoning_parts.append(text)
            events.append(ParseEvent(kind="reasoning", text=text))

    def _emit_content(self, events: list[ParseEvent], text: str) -> None:
        if text:
            if text.strip():
                self._saw_answer_content = True
            events.append(ParseEvent(kind="content", text=text))

    def _drain(self, events: list[ParseEvent], *, eof: bool) -> None:
        while True:
            if self._mode == "think":
                idx = self._buf.find("</think>")
                if idx >= 0:
                    if idx > 0:
                        self._emit_reasoning(events, self._buf[:idx])
                    self._buf = self._buf[idx + len("</think>") :]
                    self._mode = "text"
                    continue
                if eof:
                    if self._buf:
                        self._emit_reasoning(events, self._buf)
                        self._buf = ""
                    return
                hold = _partial_suffix_len(self._buf, ("</think>",))
                keep = len(self._buf) - hold
                if keep > 0:
                    self._emit_reasoning(events, self._buf[:keep])
                    self._buf = self._buf[keep:]
                return

            if self._mode == "dsml":
                idx = self._buf.find(self.MARK_DSML_CLOSE)
                if idx >= 0:
                    body = self._dsml_buf + self._buf[:idx]
                    self._dsml_buf = ""
                    self._buf = self._buf[idx + len(self.MARK_DSML_CLOSE) :]
                    self._mode = "text"
                    for tc in self._parse_dsml(body):
                        self._emitted_tool_calls += 1
                        events.append(ParseEvent(kind="tool_call", tool_call=tc, name=tc.name, call_id=tc.id))
                    continue
                if eof:
                    body = self._dsml_buf + self._buf
                    salvaged = self._parse_dsml_block(body, allow_unclosed_tail=False)
                    if salvaged:
                        for tc in salvaged:
                            self._emitted_tool_calls += 1
                            events.append(ParseEvent(kind="tool_call", tool_call=tc, name=tc.name, call_id=tc.id))
                    else:
                        raw = self.MARK_DSML_OPEN + body
                        self._emit_content(events, raw)
                    self._dsml_buf = ""
                    self._buf = ""
                    self._mode = "text"
                    return
                hold = _partial_suffix_len(self._buf, (self.MARK_DSML_CLOSE,))
                keep = len(self._buf) - hold
                if keep > 0:
                    self._dsml_buf += self._buf[:keep]
                    self._buf = self._buf[keep:]
                return

            # self._mode == "text"
            if not self._buf:
                return
            marks = (
                "<think>",
                "</think>",
                self.MARK_DSML_OPEN,
                self.MARK_PARAM_CLOSE,
                "<｜end▁of▁sentence｜>",
            )
            hits = [(self._buf.find(m), m) for m in marks if self._buf.find(m) >= 0]
            if not hits:
                if eof:
                    self._emit_content(events, self._buf)
                    self._buf = ""
                    return
                hold = _partial_suffix_len(self._buf, marks)
                keep = len(self._buf) - hold
                if keep > 0:
                    self._emit_content(events, self._buf[:keep])
                    self._buf = self._buf[keep:]
                return

            pos, m = min(hits, key=lambda x: x[0])
            if pos > 0:
                self._emit_content(events, self._buf[:pos])
            self._buf = self._buf[pos + len(m) :]
            if m == "<think>":
                self._mode = "think"
            elif m == self.MARK_DSML_OPEN:
                self._dsml_buf = ""
                self._mode = "dsml"
            else:
                # Drop stray </think>, </｜DSML｜ parameter>, or EOS markers cleanly.
                continue


class DS4Dialect(ChatDialect):
    """DeepSeek-V4.1 chat + DSML tool-call dialect plugin."""

    name = "ds4"
    aliases = ("ds41", "deepseek", "deepseek-v4", "deepseek-v4.1")
    thinking_tags = ("<think>", "</think>")
    bos_token = "<｜begin▁of▁sentence｜>"
    eos_token = "<｜end▁of▁sentence｜>"
    default_template = _DS4_TEMPLATE

    _EFFORT_BUDGETS = {"low": 50, "medium": 75, "high": 75, "xhigh": 100, "max": 100}

    def normalize_messages(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        **kwargs: Any,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, dict[str, Any]]:
        norm_msgs: list[dict[str, Any]] = []
        for m in messages:
            mc = copy.deepcopy(dict(m))
            if mc.get("role") == "developer":
                mc["role"] = "system"
            mc["content"] = _flatten_text(mc.get("content"))
            if mc.get("role") == "assistant" and mc.get("tool_calls"):
                for tc in mc["tool_calls"]:
                    fn = tc.get("function") if isinstance(tc, Mapping) and "function" in tc else tc
                    if isinstance(fn, dict):
                        fn["arguments"] = _parse_args_dict(fn.get("arguments"))
            norm_msgs.append(mc)

        enable_thinking = _extract_kwarg(kwargs, "enable_thinking", True)
        raw_eff = _extract_kwarg(kwargs, "reasoning_effort", None)
        budget = 75
        if raw_eff is not None:
            if isinstance(raw_eff, (int, float)) and not isinstance(raw_eff, bool):
                budget = int(raw_eff)
            else:
                key = str(raw_eff).strip().lower()
                if key in ("none", "off", "disabled"):
                    enable_thinking = False
                elif key in self._EFFORT_BUDGETS:
                    budget = self._EFFORT_BUDGETS[key]

        preserve = _extract_kwarg(kwargs, "preserve_thinking", None)
        if preserve is None:
            clear = _extract_kwarg(kwargs, "clear_thinking", None)
            if isinstance(clear, bool):
                preserve = not clear
        if preserve is None:
            preserve = bool(tools)

        norm_tools = [copy.deepcopy(dict(t)) for t in tools] if tools else None
        return norm_msgs, norm_tools, {
            "enable_thinking": bool(enable_thinking),
            "budget": budget,
            "reasoning_effort": budget,
            "preserve_thinking": bool(preserve),
        }

    def create_stream_parser(
        self,
        *,
        thinking: bool = True,
        tools: Sequence[Mapping[str, Any]] | None = None,
        **kwargs: Any,
    ) -> StreamParser:
        return DS4StreamParser(thinking=thinking)


# ---------------------------------------------------------------------------
# Registry & Auto-Detection
# ---------------------------------------------------------------------------

ALL_DIALECTS: tuple[type[ChatDialect], ...] = (
    Qwen4MoEDialect,
    IK2Dialect,
    NemoChonkDialect,
    GLM53Dialect,
    DS4Dialect,
    Hy4Dialect,
)

_REGISTRY: dict[str, type[ChatDialect]] = {}
for _cls in ALL_DIALECTS:
    _REGISTRY[_cls.name] = _cls
    for _alias in _cls.aliases:
        _REGISTRY[_alias.lower()] = _cls


def list_dialects() -> list[str]:
    """Return canonical names of all registered chat dialects."""
    return [cls.name for cls in ALL_DIALECTS]


def get_dialect(name: str, **kwargs: Any) -> ChatDialect:
    """Instantiate a dialect plugin by canonical name or alias."""
    key = name.strip().lower()
    cls = _REGISTRY.get(key)
    if cls is None:
        raise KeyError(f"Unknown chat dialect {name!r}; available: {', '.join(list_dialects())}")
    return cls(**kwargs)


def detect_dialect(*, template_source: str = "", model_name: str = "") -> ChatDialect:
    """Auto-detect the appropriate chat dialect from a Jinja template or model name."""
    if template_source:
        if "<｜hy_start" in template_source or "hy_start_token" in template_source:
            m = re.search(r"HYTK\s*=\s*['\"]([^'\"]+)['\"]", template_source)
            return Hy4Dialect(tag_suffix=m.group(1) if m else ":opensource")
        if "[MODEL_SETTINGS]" in template_source or "[TOOL_CALLS]" in template_source:
            return NemoChonkDialect()
        if "<|message_model|>" in template_source or "<|content_invoke_tool_json|>" in template_source:
            return IK2Dialect()
        if "[gMASK]<sop>" in template_source or "<|observation|>" in template_source:
            return GLM53Dialect()
        if "<｜DSML｜" in template_source or "<｜begin▁of▁sentence｜>" in template_source:
            return DS4Dialect()
        if "<|im_start|>" in template_source:
            return Qwen4MoEDialect()

    if model_name:
        low = model_name.lower()
        for key, cls in _REGISTRY.items():
            if key in low:
                return cls()

    raise ValueError(f"Could not detect chat dialect from model_name={model_name!r}")
