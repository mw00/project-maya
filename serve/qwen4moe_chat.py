# Project Maya - qwen4moe
"""serve/qwen4moe_chat.py - Qwen4 (qwen4moe) in the server's chat layer, as tests/qwen4moe/chat/ specifies it:

  * the model's own chat template, told apart from the other templates (is_qwen4_template), compiled with the no-op
    {% generation %} tag it uses (GenerationBlock) and given only the options it takes (template_kwargs);
  * a request's messages and thinking settings in the form that template reads (request_messages, request_kwargs):
    the server's effort words become Qwen4's efforts (off, low, high, xhigh), and what is not the server's word reaches
    the template as given, so the template's own refusals are the request's 400;
  * the rules the output parser reads Qwen4's answers by (ParseRules): compact thinking (<think>...</think>, no
    separators; a <tool_call> also ends it), Qwen3-Coder XML tool calls, parameter values typed by the tools' schemas;
  * where an answer ends (stop_sets): the engine's end set, INFO eos (docs/qwen4moe/PROTOCOL.md 4.4), so the finish
    reasons, ignore_eos and the stops inside the reasoning agree with the engine;
  * the thinking budget closed by the engine at a sentence's or line's end (engine_closes_thinking);
  * the restore points of a prompt at its turn boundaries (Turns: GEN marks, tail, shared; PROTOCOL.md 7.4).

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
# ... and the newline after </parameter> may be the second half of a Windows line end: a model that writes CRLF writes
# "VALUE\r\n</parameter>\r\n" (the \r before </parameter> is the end's too, not the value's)
VALUE_ENDS = (VALUE_END, "\n</parameter>\r\n")
# ... and while the value streams, a trailing "\r" may be the start of one of those ends: held back with them
VALUE_HOLDS = VALUE_ENDS + tuple("\r" + end for end in VALUE_ENDS)


def value_end(text: str) -> tuple[int, int]:
    """(where the end of a parameter's value in `text` starts, the end's length), or (-1, 0) while none has arrived.
    A "\r" right before the newline goes with the end, so the value does not keep the first half of a Windows line
    end."""
    best, size = -1, 0
    for end in VALUE_ENDS:
        at = text.find(end)
        if at >= 0 and (best < 0 or at < best):
            best, size = at, len(end)
    if best < 0:
        return -1, 0
    if best > 0 and text[best - 1] == "\r":
        return best - 1, size + 1
    return best, size


class UnencodableValue(ValueError):
    """A parameter value the answer wrote that cannot be encoded as UTF-8: a lone surrogate, from a byte token the
    vocabulary splits or from a \\uD800-style JSON escape.  A client's messages are written as UTF-8, so the value can
    never go out; the call that holds it is refused instead of being passed on."""


def encodable(text: str) -> str:
    """`text`, or UnencodableValue when it cannot be encoded as UTF-8."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise UnencodableValue("tool call: a parameter value is not UTF-8 text (a lone surrogate)") from None
    return text


def _utf8_json(value) -> None:
    """UnencodableValue when a decoded value (an object or array, and its keys) cannot be written as UTF-8: the JSON
    the client is given carries every string inside it, escaped or not."""
    try:
        json.dumps(value, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError:
        raise UnencodableValue("tool call: a parameter value is not UTF-8 text (a lone surrogate)") from None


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


def template_tools(tools):
    """The tools as the template takes them: a flat function tool that still says "type": "function" (the Responses
    API's, serve/responses.py flat_tools) loses that key - the template wraps a flat tool whole, and the prompt would
    say {"type": "function", "function": {"type": "function", ...}}, a tools block other than Chat Completions' one."""
    if not tools:
        return tools
    return [{k: v for k, v in t.items() if k != "type"}
            if isinstance(t, dict) and t.get("type") == "function" and "function" not in t else t for t in tools]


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
        (None): the JSON value when the whole text is one of the union's other types, else the text.  A value that
        cannot be encoded as UTF-8 (a lone surrogate, in the text or behind a \\uD800-style escape) is refused with
        UnencodableValue: no client could be given it."""
        v = ParseRules._value(text, kind)
        if isinstance(v, str):
            encodable(v)
        else:
            _utf8_json(v)
        return v

    @staticmethod
    def _value(text: str, kind):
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
        """The text of a value the answer stopped inside: without the newline that opens it (or both halves of a
        Windows one) and a possible start of its end (the newline and </parameter>)."""
        if rest.startswith("\r\n"):
            rest = rest[2:]
        elif rest.startswith("\n"):
            rest = rest[1:]
        return rest[:len(rest) - held(rest, VALUE_HOLDS)]


# ------------------------------------------------------------------------------------------------ where answers end
# llama.cpp's end-of-generation set for Qwen4's vocabulary (c1ba741d: eos / eot / eom, the end texts, the FIM pad, repo
# and file-separator tokens; docs/qwen4moe/PROTOCOL.md 4.4): the engine ends an answer at these unless its --eos says
END_TEXTS = ("<|endoftext|>", "<|im_end|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>")


def info_ids(value, n_vocab=None) -> list[int] | None:
    """An INFO value that lists token ids -> the ids, ascending.  The server reads `eos=558` as a number and
    `eos=556,558` as text.  None for a value that is no such list: absent, empty, a word, an id outside the vocabulary
    (`n_vocab`: its size, when known)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        ids = [value]
    elif isinstance(value, str):
        try:
            ids = [int(part) for part in value.split(",")]
        except ValueError:
            return None
    else:
        return None
    if any(i < 0 or (isinstance(n_vocab, int) and i >= n_vocab) for i in ids):
        return None
    return sorted(set(ids))


def end_ids(tok, info=None) -> set[int]:
    """The ids the Qwen4 engine ends an answer at by itself: its INFO eos (its --eos, else llama.cpp's end set for the
    GGUF's vocabulary).  An engine that does not say (the tests' scripted one): that set as the server's tokenizer
    computes it (eog_ids), else the eos a stand-in tokenizer names, else the END_TEXTS that are one token of it."""
    ids = info_ids((info or {}).get("eos"), getattr(tok, "n_vocab", None))
    if ids is not None:
        return set(ids)
    eog = getattr(tok, "eog_ids", None)
    if eog:
        return {int(i) for i in eog}
    named = (getattr(tok, "special_ids", None) or {}).get("eos")
    if isinstance(named, int) and not isinstance(named, bool):
        return {named}
    out = set()
    for text in END_TEXTS:
        one = tok.encode(text, parse_special=True)
        if len(one) == 1:
            out.add(one[0])
    return out


def stop_sets(tok, info, stop_ids) -> tuple[set[int], set[int]]:
    """(stop_ids, eos_ids) of a Qwen4 model, `stop_ids` the server's own (<|im_end|>, <|endoftext|>).  The engine's
    ends are eos_ids, and stop ids too: an answer the engine ends at the FIM pad, repo or file-separator token ends
    with finish "stop", not "length", and ignore_eos bans every one.  With a narrower --eos the server's own ids the
    engine does not end at stay stop ids: skipped inside the reasoning, the answer's end after it (STOP)."""
    ends = end_ids(tok, info)
    return set(stop_ids) | ends, ends


# ------------------------------------------------------------------------------------------------ the thinking budget
def engine_soft_closes(template, info) -> bool:
    """A Qwen4 engine that closes the thinking itself at a sentence's or line's end past GEN think_soft: one that says
    so, INFO think_soft=1 (maya-qwen4moe does).  An engine that does not say so gets no stop tables and the server
    closes at the sentence's end itself."""
    return bool(getattr(template, "qwen4", False)) and (info or {}).get("think_soft") in (1, "1")


def engine_closes_thinking(template, sampling, info=None) -> bool:
    """A Qwen4 request whose thinking the engine closes itself at a sentence's or line's end past the soft budget
    (GEN think_soft with the stop tables, the server's `_think_stops`; the forced end is a bare </think>), from an
    engine that says it does (engine_soft_closes).  The server's own close is not used then: it stops the engine and
    calls it again from inside the answer, which a recurrent state goes on from cheaply only at a checkpoint."""
    stops = (sampling or {}).get("_think_stops")
    return engine_soft_closes(template, info) and isinstance(stops, str) and bool(stops)


def call_open_id(tok):
    """The id of <tool_call> when it is one token of the vocabulary, else None.  llama.cpp c1ba741d ends Qwen4's
    reasoning at </think> or <tool_call> (its thinking_end_tags) and the thinking budget stops counting there."""
    try:
        ids = tok.encode(CALL_OPEN, parse_special=True)
    except Exception:  # noqa: BLE001  (a stand-in tokenizer without it)
        return None
    return ids[0] if len(ids) == 1 else None


# ------------------------------------------------------------------------------------------------ restore points
ROLES = ("system", "user", "assistant", "tool")
INPUT_ROLES = ("system", "user", "tool")             # the turns of input: what the client sent, not the model


class Turns:
    """The turns of a Qwen4 prompt in token space, and the restore points the engine keeps for it (GEN marks, tail,
    shared: docs/qwen4moe/PROTOCOL.md 7.4).  The template opens every turn with <|im_start|> and its role's word
    (`<|im_start|>user\\n`, `<|im_start|>tool\\n`, ...) and ends it with `<|im_end|>\\n`, and text inside a message
    never encodes to <|im_start|> (the server's render_ids): each <|im_start|> of a prompt starts a turn, and its
    position (a count of tokens) is the end of the turn before.  `tok`: the model's tokenizer."""

    def __init__(self, tok):
        def one(text):
            ids = tok.encode(text, parse_special=True)
            return ids[0] if len(ids) == 1 else None
        self.opener = one("<|im_start|>")
        # a role's word is a piece of its own (a newline follows it); the longest first, so that a role whose ids
        # start another's is not taken for it
        self.roles = sorted(((role, list(tok.encode(role))) for role in ROLES), key=lambda r: -len(r[1]))
        self.picture = (one("<|vision_start|>"), one("<|vision_end|>"))

    def turns(self, ids) -> list[tuple[int, str | None]]:
        """[(the position of a turn's <|im_start|>, its role or None), ...] in order; the generation prompt's assistant
        turn is the last."""
        out, at = [], 0
        if self.opener is None:
            return out
        while True:
            try:
                at = ids.index(self.opener, at)
            except ValueError:
                return out
            role = next((r for r, seq in self.roles if seq and list(ids[at + 1:at + 1 + len(seq)]) == seq), None)
            out.append((at, role))
            at += 1

    def restore_points(self, ids, tail: int = 512, least: int = 1024) -> dict:
        """{"marks": [pos], "tail": pos, "shared": pos} for a prompt of the template (any may be missing; {}: none).

        - "shared": the end of the system turns (the effort line, the tools, a system prompt), the first other turn's
          start: another conversation with the same start goes back there;
        - "marks": the start of the last user turn: the prompt with that message edited goes back there, and the next
          turn's prompt holds this one up to there whether the template keeps the earlier turns' reasoning
          (preserve_thinking) or not (the same prompt asked again: the engine's own point at its end, 7.2);
        - "tail": `tail` tokens before the end, when the last turn of input (user, tool or system) is longer than that
          - a new question after the same long document; a tail that would cut a picture goes to the picture's start
          (the engine reads a picture whole).
        Positions under `least` are left out: so short a start is read again in about the time a point costs."""
        turns = self.turns(ids)
        if not turns:
            return {}
        first = next((at for at, role in turns if role != "system"), None)
        users = [at for at, role in turns if role == "user"]
        inputs = [at for at, role in turns if role in INPUT_ROLES]
        last_user, last_input = (users[-1] if users else None), (inputs[-1] if inputs else 0)
        out = {}
        if first is not None and first >= least:
            out["shared"] = first
        if last_user is not None and last_user >= least and last_user != first:
            out["marks"] = [last_user]
        at = len(ids) - tail
        if tail > 0 and at >= least and at > last_input:
            at = self.outside_pictures(ids, at, last_input)
            if at >= least and at > last_input:
                out["tail"] = at
        return out

    def outside_pictures(self, ids, pos: int, lo: int = 0) -> int:
        """`pos`, or the start of the picture it would cut: the <|vision_start|> of the outermost span open there (a
        video's frames are spans inside its own).  `lo`: a position before it that is outside every picture."""
        start, end = self.picture
        if start is None or end is None or pos <= lo:
            return pos
        part = ids[lo:pos]
        depth = part.count(start) - part.count(end)
        if depth <= 0:
            return pos
        for i in range(pos - 1, lo - 1, -1):
            if ids[i] == end:
                depth += 1
            elif ids[i] == start:
                depth -= 1
                if depth == 0:
                    return i
        return lo
