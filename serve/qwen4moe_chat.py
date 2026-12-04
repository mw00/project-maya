# Project Maya - qwen4moe
"""serve/qwen4moe_chat.py - Qwen4 (qwen4moe) in the server's chat layer, as tests/qwen4moe/chat/ specifies it:

  * the model's own chat template, told apart from the other templates (is_qwen4_template), compiled with the no-op
    {% generation %} tag it uses (GenerationBlock) and given only the options it takes (template_kwargs);
  * a request's messages and thinking settings in the form that template reads (request_messages, request_kwargs):
    the server's effort words become Qwen4's efforts (off, low, high, xhigh), and what is not the server's word reaches
    the template as given, so the template's own refusals are the request's 400;
  * the rules the output parser reads Qwen4's answers by (ParseRules): compact thinking (<think>...</think>, no
    separators; a <tool_call> also ends it), Qwen3-Coder XML tool calls, parameter values typed by the tools' schemas.

serve/frontend.py and serve/server.py call into this module.  It imports only the standard library and jinja2.
"""
from __future__ import annotations

import json
from pathlib import Path

from jinja2.exceptions import TemplateError
from jinja2.ext import Extension

ROOT = Path(__file__).resolve().parents[1]
# llama.cpp's models/templates/Qwen4-35B-A3B.jinja (PR #33626, c1ba741d), byte for byte (its pinned sha256)
TEMPLATE_FILE = ROOT / "tools" / "qwen4" / "chat_template.jinja"
TEMPLATE_SHA256 = "50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78"

EFFORTS = ("xhigh", "high", "low", "off")           # the template's words; it writes "high" when none is given
LEVELS = ("none", "low", "high", "max")             # the same four in the server's words (/health thinking_levels)
DEFAULT_LEVEL = "high"
AUTO = "auto"                                       # the server's "the model's own default"
TEMPLATE_KEYS = ("enable_thinking", "reasoning_effort", "preserve_thinking")

# content parts: what reaches the template as text, and audio (no Maya engine reads it)
TEXT_PARTS = ("input_text", "output_text")
AUDIO_PARTS = ("audio", "audio_url", "input_audio")
AUDIO_REFUSED = "audio is not supported for Qwen4"

SPACE = " \t\n\v\f\r"                               # the white space skipped after <think> and </think>
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
CALL_OPEN = "<tool_call>"
VALUE_END = "\n</parameter>\n"                      # a parameter value ends here (an inline </parameter> is text)

TYPES = frozenset(("string", "number", "integer", "boolean", "null", "object", "array"))
STRING_ONLY = frozenset(("string",))


# ------------------------------------------------------------------------------------------------ the template
def is_qwen4_template(source: str) -> bool:
    """Qwen4's template: it writes the effort line itself and gives each tool result a `tool` turn of its own.  (The
    Qwen3.x templates write a similar effort sentence, but put tool results in a user turn.)"""
    return "Reasoning effort is set to " in source and any(
        "<|im_start|>tool" + nl in source for nl in ("\\n", "\n"))


class GenerationBlock(Extension):
    """{% generation %}...{% endgeneration %} (transformers' assistant-token mask) renders what it holds, as llama.cpp's
    template engine does.  Without the tag Qwen4's template does not compile."""

    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)                         # (the tag's name)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


def template_kwargs(kwargs: dict) -> dict:
    """The server's template kwargs -> the ones Qwen4's template takes (enable_thinking, reasoning_effort,
    preserve_thinking).  The server's level "max" is the template's "xhigh", "auto" names none (the template's default,
    high); every other value goes as it is - one the template does not take is its error, with its message."""
    out = {k: kwargs[k] for k in TEMPLATE_KEYS if k in kwargs}
    effort = out.get("reasoning_effort")
    if effort == AUTO:
        del out["reasoning_effort"]
    elif effort == "max":
        out["reasoning_effort"] = "xhigh"
    return out


def shown_level(level: str | None) -> str | None:
    """A level as the server names it (frontend.effort_level) -> the level Qwen4 runs it at: auto is the template's
    default, high; the others are their own (none, low, high, max)."""
    return DEFAULT_LEVEL if level == AUTO else level


# ------------------------------------------------------------------------------------------------ requests
def request_kwargs(field: dict, ctk, level_of) -> dict:
    """A request's thinking settings for Qwen4's template.  `field`: what its reasoning_effort (or reasoning.effort)
    gave (frontend.effort_kwargs); `ctk`: its chat_template_kwargs; `level_of`: a client's word -> the server's level
    (frontend.effort_level).  What chat_template_kwargs name replaces the field's level.  enable_thinking and
    preserve_thinking go as given; a reasoning_effort that is one of the server's words is that level (none/off is
    thinking off), any other value goes as given - so conflicting or invalid settings are the template's 400."""
    kwargs = dict(field)
    if not isinstance(ctk, dict):
        return kwargs
    named = "enable_thinking" in ctk
    if named:
        if ctk["enable_thinking"] is False:         # thinking off: the field's level goes with it
            kwargs.pop("reasoning_effort", None)
            kwargs.pop("effort_name", None)
        kwargs["enable_thinking"] = ctk["enable_thinking"]
    effort = ctk.get("reasoning_effort")
    if effort is not None and effort != "":
        kwargs.pop("reasoning_effort", None)
        kwargs.pop("effort_name", None)
        if not named:
            kwargs.pop("enable_thinking", None)     # (the field's "off" is a level too)
        level = level_of(effort)
        if level is None:
            kwargs["reasoning_effort"] = effort     # (no word of the server's: the template says what is wrong)
        elif level == "none":
            if named:
                kwargs["reasoning_effort"] = "off"  # (beside an explicit switch: the template judges the pair)
            else:
                kwargs["enable_thinking"] = False
        elif level != AUTO:
            kwargs["reasoning_effort"] = level
    if "preserve_thinking" in ctk:
        kwargs["preserve_thinking"] = ctk["preserve_thinking"]
    if kwargs.get("reasoning_effort") == "off" and kwargs.get("enable_thinking") is None:
        kwargs["enable_thinking"] = False           # (the server's own flag then says thinking off, as the prompt)
    return kwargs


def request_messages(messages: list, media) -> list[dict]:
    """A Chat Completions request's messages -> the form Qwen4's template reads.  `media(part)`: an image or video part
    in the server's own form (its source, for the vision path), None for any other part.  developer is system; an
    assistant message keeps its reasoning keys, its tool calls (ids included) and a leading inline <think> block as
    its reasoning; a tool message keeps its tool_call_id (the template orders a run of results by the calls).  An empty
    assistant turn is left out, as the server does for every model."""
    out = []
    for m in messages:
        role = m.get("role")
        msg = {"role": "system" if role == "developer" else role, "content": template_content(m.get("content"), media)}
        if role == "assistant":
            for key in ("reasoning_content", "reasoning"):
                if key in m:
                    msg[key] = m[key]
            if "reasoning_content" not in m and "reasoning" not in m:
                _inline_reasoning(msg)
            if m.get("tool_calls"):
                msg["tool_calls"] = [template_call(c) for c in m["tool_calls"]]
            if not msg.get("tool_calls") and all(_blank(msg.get(k)) for k in ("content", "reasoning_content",
                                                                              "reasoning")):
                continue
        elif role == "tool" and m.get("tool_call_id") is not None:
            msg["tool_call_id"] = m["tool_call_id"]
        out.append(msg)
    return out


def check_tools(tools) -> None:
    """A tool spec that is not a mapping is refused with the template's own message, before the server reads the
    tools' names (its Chat Completions handler does, before the template sees them)."""
    for tool in tools or []:
        if not isinstance(tool, dict):
            raise TemplateError(f"Unexpected tool spec {tool}. Expected a function schema dict.")


def _blank(value) -> bool:
    return value is None or value == "" or value == []


def _inline_reasoning(msg: dict) -> None:
    """An assistant message whose content opens with a whole <think>...</think> block (clients that send the reasoning
    inline): the block is its reasoning, so the template writes it once, in its own place."""
    content = msg.get("content")
    if not isinstance(content, str) or not content.lstrip().startswith(THINK_OPEN) or THINK_CLOSE not in content:
        return
    start = content.index(THINK_OPEN) + len(THINK_OPEN)
    end = content.index(THINK_CLOSE, start) if THINK_CLOSE in content[start:] else -1
    if end < 0:
        return
    msg["reasoning_content"] = content[start:end]
    msg["content"] = content[end + len(THINK_CLOSE):]


def template_content(content, media):
    """Message content for the template.  A list's strings become text parts, input_text / output_text parts and
    untyped parts with a text are text parts, image and video parts the server's media items; an audio part is a
    ValueError (AUDIO_REFUSED, a 400).  Any other part, and content that is no list, goes as it is: the template writes
    null as nothing and other values as JSON, and refuses a part type it does not know."""
    if not isinstance(content, list):
        return content
    parts = []
    for part in content:
        if isinstance(part, str):
            parts.append({"type": "text", "text": part})
            continue
        if not isinstance(part, dict):
            parts.append(part)
            continue
        kind = part.get("type")
        if kind in AUDIO_PARTS:
            raise ValueError(AUDIO_REFUSED)
        if kind in TEXT_PARTS or (kind is None and "text" in part):
            parts.append({"type": "text", "text": part.get("text", "")})
            continue
        item = media(part) if kind != "text" else None
        parts.append(item if item is not None else part)
    return parts


def template_call(call):
    """An assistant message's tool call -> {"type": "function", "function": {...}} with its id where it has one.  JSON
    text arguments are decoded (blank text is no arguments; text that is not JSON is a 400); other values go as they
    are, so the template refuses arguments that are not an object."""
    if not isinstance(call, dict):
        return call
    fn = dict(call["function"] if isinstance(call.get("function"), dict) else call)
    fn.pop("id", None)
    fn.pop("type", None)
    args = fn.get("arguments")
    if isinstance(args, str):
        if not args.strip():
            fn["arguments"] = {}
        else:
            try:
                fn["arguments"] = json.loads(args)
            except ValueError as e:
                raise ValueError(f"tool call arguments of {fn.get('name')!r} are not JSON ({e})") from None
    out = {"type": "function", "function": fn}
    if call.get("id") is not None:
        out["id"] = call["id"]
    return out


# ------------------------------------------------------------------------------------------------ answers
def value_kinds(schema, root=None, seen: frozenset = frozenset()) -> frozenset:
    """The JSON types a parameter's schema lets its value take: its "type" (one or a list), the union of an anyOf /
    oneOf, what every part of an allOf allows, the types of its enum values or const, or those of the schema a local
    "$ref" points to (within `root`, the tool's parameters).  A schema that restricts none allows every type."""
    if not isinstance(schema, dict):
        return TYPES
    kind = schema.get("type")
    if isinstance(kind, str):
        return frozenset((kind,)) if kind in TYPES else TYPES
    if isinstance(kind, list):
        return frozenset(k for k in kind if k in TYPES) or TYPES
    for key in ("anyOf", "oneOf"):
        alternatives = schema.get(key)
        if isinstance(alternatives, list) and alternatives:
            return frozenset().union(*(value_kinds(a, root, seen) for a in alternatives))
    parts = schema.get("allOf")
    if isinstance(parts, list) and parts:
        common = TYPES
        for part in parts:
            common = common & value_kinds(part, root, seen)
        return common or TYPES
    if "const" in schema:
        return frozenset((_kind_of(schema["const"]),))
    values = schema.get("enum")
    if isinstance(values, list) and values:
        return frozenset(_kind_of(v) for v in values)
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/") and ref not in seen:
        target = root
        for step in ref[2:].split("/"):
            target = target.get(step.replace("~1", "/").replace("~0", "~")) if isinstance(target, dict) else None
        if isinstance(target, dict):
            return value_kinds(target, root, seen | {ref})
    return TYPES


def _kind_of(value) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    return "null"


def _no_constant(name):
    raise ValueError(f"{name} is not JSON")


def _fits(value, kinds: frozenset) -> bool:
    """A decoded value is of a type `kinds` holds (a string never is: the raw text is the string)."""
    kind = _kind_of(value)
    if kind in ("integer", "number"):
        return "integer" in kinds or "number" in kinds
    return kind != "string" and kind in kinds


def held(text: str, tags) -> int:
    """The length of the longest end of `text` that may be the start of one of `tags` (held back while streaming)."""
    best = 0
    for tag in tags:
        for n in range(min(len(tag) - 1, len(text)), best, -1):
            if text.endswith(tag[:n]):
                best = n
                break
    return best


class ParseRules:
    """How Qwen4's answer is read, for frontend.OutputParser (its `q4`).  `tools`: the request's tools (the server's
    flat form, or OpenAI's); without any, the answer is all reasoning and text - a call's text included."""

    def __init__(self, tools):
        self.calls = bool(tools)
        self.kinds: dict[str, dict] = {}
        for tool in tools or ():
            fn = tool.get("function") if isinstance(tool, dict) and isinstance(tool.get("function"), dict) else tool
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                continue
            params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
            props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
            self.kinds[fn["name"]] = {k: value_kinds(v, params) for k, v in props.items()}

    def params(self, name: str) -> dict:
        """{parameter: "string" (its value is the text as written) or the JSON types it may take} for a tool."""
        return {k: "string" if v == STRING_ONLY else v for k, v in self.kinds.get(name, {}).items()}

    @staticmethod
    def value(text: str, kind):
        """A parameter's text -> its value.  "string": the text.  Types without string: the text as JSON, else the text
        itself (the server keeps a call the model got slightly wrong).  A union with string, or an unknown parameter
        (None): the JSON value when the whole text is one of the union's other types, else the text."""
        if kind == "string":
            return text
        if kind is not None and "string" not in kind:
            try:
                return json.loads(text, parse_constant=_no_constant)
            except ValueError:
                return text
        if not text or text != text.strip(" \t\n\r"):
            return text
        try:
            value = json.loads(text, parse_constant=_no_constant)
        except ValueError:
            return text
        return value if _fits(value, kind if kind is not None else TYPES) else text

    @staticmethod
    def reasoning(buf: str) -> tuple[str, str, str | None]:
        """Reasoning text -> (what goes out as reasoning, what is left, how it ended).  It ends at </think> ("think";
        one newline right before the tag is the template's, not the reasoning's) or at a <tool_call> ("call"; the tag
        stays for the answer).  None: not ended yet - the end of `buf` that may start either tag is held back."""
        close, call = buf.find(THINK_CLOSE), buf.find(CALL_OPEN)
        if close >= 0 and (call < 0 or close < call):
            text = buf[:close]
            return (text[:-1] if text.endswith("\n") else text), buf[close + len(THINK_CLOSE):], "think"
        if call >= 0:
            return buf[:call], buf[call:], "call"
        keep = held(buf, ("\n" + THINK_CLOSE, THINK_CLOSE, CALL_OPEN))
        return buf[:len(buf) - keep], buf[len(buf) - keep:], None

    @staticmethod
    def content_safe(buf: str) -> int:
        """How much of the answer's text may go out before any call: all but a possible start of <tool_call> and the
        (at most two) newlines before it, which are the template's separator when a call follows."""
        end = len(buf) - held(buf, (CALL_OPEN,))
        for _ in range(2):
            if end > 0 and buf[end - 1] == "\n":
                end -= 1
        return end

    @staticmethod
    def before_call(text: str) -> str:
        """The answer's text before a <tool_call>, without the (at most two) newlines that separate them."""
        for _ in range(2):
            if text.endswith("\n"):
                text = text[:-1]
        return text

    @staticmethod
    def value_text(rest: str) -> str:
        """The text of a value the answer stopped inside: without the newline that opens it and a possible start of
        its end (the newline and </parameter>)."""
        if rest.startswith("\n"):
            rest = rest[1:]
        return rest[:len(rest) - held(rest, (VALUE_END,))]
