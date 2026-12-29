"""serve/frontend.py - plan v0.3 P8: the request/response layer between API clients and the engine.

Everything here is text: no model, no GPU. The engine consumes token ids and produces text deltas; this module

  * normalizes OpenAI Chat Completions and Anthropic Messages requests into the chat template's message form,
  * renders the model's own Jinja chat template (pack `tokenizer/chat_template.jinja`) exactly as Hugging Face
    does (checked against the pack's `chat_golden.json`, 10 cases incl. thinking and tools),
  * parses the streamed output incrementally into reasoning (`<think>...</think>`), content and tool calls in
    either template's XML form - GLM's (`<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>`)
    or Qwen's (`<tool_call><function=NAME><parameter=P>VALUE</parameter>...</function></tool_call>`) - never
    emitting a partial tag to the client.

Design note: plan v0.3 describes a single C++ process. The frontend is Python first because the template is Jinja
and the formats change often; the engine boundary is token ids in, text deltas out, which keeps a later C++ port
(or a pybind wrapper) a local change.
"""
from __future__ import annotations

import html
import json
import copy
import math
import os
import re
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment

from serve.response_schema import json_instruction, with_system_note
from serve.glm_dsa_template import effort_dialect
from serve import qwen4moe_chat

# What the chat template refuses a request with (its `raise_exception` global, ChatTemplate below).  jinja2's exception
# is no ValueError, so an uncaught one escapes the server's except clauses and the connection is dropped with no answer:
# the handler catches it and answers a 400 with its message.
TemplateError = jinja2.exceptions.TemplateError


# ------------------------------------------------------------------------------------------------ template
class ChatTemplate:
    """The model's chat template, rendered with the same Jinja settings as transformers' apply_chat_template."""

    def __init__(self, path: str | Path, glm_dsa: bool = False):
        def raise_exception(message):
            raise jinja2.exceptions.TemplateError(message)

        def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

        # (Qwen4's template marks the assistant's tokens with {% generation %}: a tag that renders its body)
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                            extensions=["jinja2.ext.loopcontrols", qwen4moe_chat.GenerationBlock])
        env.filters["tojson"] = tojson
        env.globals["raise_exception"] = raise_exception
        self.source = Path(path).read_text(encoding="utf-8")
        self.template = env.from_string(self.source)
        # Qwen4 (qwen4moe, tools/qwen4/chat_template.jinja): told apart first - the Qwen3.x heuristics below would claim
        # it, and their <think>\n rules do not hold for it.  Its prompt is its template's own (serve/qwen4moe_chat.py)
        self.qwen4 = qwen4moe_chat.is_qwen4_template(self.source)
        # GLM-5.x: the template knows reasoning_effort "low" and "high" only - anything else, an absent one included,
        # is "Max", its most verbose - and it always opens <think> (no enable_thinking).  The server's levels are
        # GLM's own (low / high / max, or thinking off: the think block closed the way the template writes a turn
        # without reasoning).  Another model's template gets them in its own words (Qwen: low / medium / xhigh).
        self.glm_effort = "reasoning_effort in ['low', 'high']" in self.source
        # DeepSeek-V4.1 (tools/ds4/chat_template.jinja): the levels by their own names (its budgets 50 / 75 / 100), tool
        # calls in DSML (OutputParser(dsml=True) reads them)
        self.deepseek = "｜DSML｜" in self.source
        # MiniMax-M3.1 (tools/mm3/chat_template.jinja: MiniMax's own plus thinking_mode "disabled"): reasoning_effort
        # low .. max; <mm:think> reasoning and ]<]minimax[>[-tagged tool calls (OutputParser(minimax=True) reads them)
        self.minimax = MINIMAX_NS in self.source
        # CYBER-FROST-3.8-PS (a Qwen3.8 template that sets enable_thinking = true itself): it opens <think> whatever it
        # is told.  Thinking off (a client's, or a forced tool call's) closes the block the way its Qwen base's template
        # writes thinking off - <think>\n\n</think>\n\n - so the prompt and the server's parser agree
        self.forced_thinking = bool(re.search(r"set\s+enable_thinking\s*=\s*true", self.source))
        # A Qwen3.x template (Qwen3.8-Flash-Next's - unsloth's GGUF copy - and CYBER-FROST's): it writes each tool as
        # `tool | tojson`, and Qwen's reference render (transformers' apply_chat_template, the pack's chat_golden.json)
        # gets the tools in OpenAI's form - {"type": "function", "function": {...}} - so that is how they go in.
        self.qwen = (not self.qwen4 and not self.glm_effort and not self.deepseek and not self.minimax
                     and "<|im_start|>" in self.source and "<function=" in self.source and "tool | tojson" in self.source)
        # ... and it keeps a past turn's thinking (reasoning_content) unless told preserve_thinking=false: a client that
        # sends the reasoning back gets the conversation as the model wrote it (the engine then goes on from it).
        # Qwen4's does too (its preserve_thinking defaults to true)
        self.keeps_thinking = self.qwen4 or (
            self.qwen and "preserve_thinking is undefined or preserve_thinking is true" in self.source)
        # GLM-5.3 (744B, glm-dsa: the server sets it from the pack): text only; its template gets the tool call ids
        # (it orders parallel results by them) and clear_thinking, and a parameter whose schema allows a string stays
        # one (openai_to_messages / anthropic_to_messages / OutputParser with glm_dsa).  Its effort words are read from
        # the template (serve/glm_dsa_template.py): a GLM template without the phrase above (GLM-5.2's high / max)
        # gets the nearest level it knows.  Every other model renders exactly as before.
        self.glm_dsa = bool(glm_dsa)
        self.dialect = effort_dialect(self.source)
        # Hy4.1-Flash (tencent/Hy4.1-flash template, the GGUF's): every tag carries the template's suffix (HYTK, ':opensource' -
        # <think:6124c78e>, <tool_call:6124c78e>, <｜hy_end:6124c78e｜>), reasoning_effort no_think / low / high / max
        # beside a reasoning_mode token, tool calls in GLM's form (NAME<arg_key>K</arg_key><arg_value>V...) inside a
        # <tool_calls> wrapper.  The pack's tokenizer names each suffixed tag token by GLM's spelling (its aliases), so
        # the parser reads Hy4's answers as GLM's.
        hytk = re.search(r"set\s+HYTK\s*=\s*'([^']*)'", self.source)
        self.hy4 = bool(hytk) and "reasoning_mode" in self.source and "hy_start" in self.source
        self.hy4_tag = hytk.group(1) if hytk else ""
        # Inkling 2 (thinkingmachines' own template, tools/ik2/chat_template.jinja): typed segments in place of tags -
        # <|content_thinking|>, <|content_text|>, a tool call <|message_model|>NAME<|content_invoke_tool_json|>{"name",
        # "args"}<|end_message|> - which InklingRewriter turns into what OutputParser reads; reasoning_effort by name
        # (none .. max, its effort_map) or a number; tool call arguments must be objects
        self.inkling = "<|content_invoke_tool_json|>" in self.source and "effort_map" in self.source
        self.ling = "<|role_end|>" in self.source and "detailed thinking on" in self.source
        if self.ling:   # (Ling's sets enable_thinking = true only as its default when none is given: not CYBER-FROST's)
            self.forced_thinking = False
        # NemoChonk / Mistral 5 (tools/nemochonk): [MODEL_SETTINGS]{...}[/MODEL_SETTINGS][INST]...[/INST]; the model
        # writes [THINK]...[/THINK] as its reasoning markers (single tokens 34 / 35 in the GGUF vocabulary)
        self.nemochonk = "MODEL_SETTINGS" in self.source and "[INST]" in self.source
        if self.nemochonk and "[THINK]" in self.source:
            self.keeps_thinking = True
        # Muse Glimmer 1.5 (maya-glimmer): recipient-routed turns (`<|start|>assistant to=self|user|commentary|<tool>
        # <|message|>...<|eom|>/<|eot|>`) and ATEM XML tool calls (`<atem:function_calls>`), reasoning_effort_map
        # low / medium / high / xhigh.
        self.glimmer = "<atem:function_calls>" in self.source and "to=self" in self.source
        if self.glimmer:
            self.keeps_thinking = True

    def effort_shown(self, value) -> str | None:
        """Hy4.1-Flash / Ling-3.2-air: a thinking level as given (a config's, a client's) -> the level this model really
        runs it at, in the server's words: "none", or "high" for every other level (render's rule) - what /health and
        the start's line report.  None for another model's template, or a value that is no level.  Qwen4: its four
        levels (none, low, high, max), auto being its default, high."""
        if self.qwen4:
            return qwen4moe_chat.shown_level(effort_level(value))
        if self.nemochonk:
            level = effort_level(value)
            if level is None:
                return None
            if level == "auto":
                return "high"
            return "low" if level in ("none", "low") else level
        if self.glimmer:
            raw = str(value).strip().lower() if isinstance(value, str) else ""
            if raw == "medium":
                return "medium"
            if raw in ("xhigh", "max"):
                return "max"
            level = effort_level(value)
            if level is None:
                return None
            if level == "auto":
                return "max"
            return level
        level = effort_level(value) if (self.hy4 or self.ling) else None
        if level is None:
            return None
        return "none" if level == "none" else "high"

    def thinking_levels(self) -> list | None:
        """Hy4.1-Flash / Ling-3.2-air: the two levels they are made for, in the server's words (none / high) - /health's
        "thinking_levels".  Qwen4: none, low, high and max.  NemoChonk: low, high and max.  None for every other model."""
        if self.qwen4:
            return list(qwen4moe_chat.LEVELS)
        if self.nemochonk:
            return ["low", "high", "max"]
        if self.glimmer:
            return ["none", "low", "medium", "high", "max"]
        return ["none", "high"] if (self.hy4 or self.ling) else None

    def opens_thinking(self, prompt: str) -> bool:
        """Whether a rendered prompt ends in an open thinking block (Hy4.1-Flash: its suffixed <think:..>)."""
        end = prompt.rstrip()
        return end.endswith("<think>") or (self.hy4 and end.endswith("<think%s>" % self.hy4_tag))

    def hy4_call_open(self, name: str = "") -> str:
        """Hy4.1-Flash: a tool call's opening as its template writes one (the wrapper, the call, the tool's name) - what
        a required call's prompt ends with.  (The parser reads the same opening in GLM's spelling, CALL_START + name.)"""
        return "<tool_calls%s><tool_call%s>%s" % (self.hy4_tag, self.hy4_tag, name or "")

    def render(self, messages: list[dict], tools: list[dict] | None = None, add_generation_prompt: bool = True,
               **kwargs) -> str:
        name = kwargs.pop("effort_name", None)   # (effort_kwargs: the client's level where it is not GLM's - MiniMax's)
        if kwargs.get("reasoning_effort") == AUTO:   # "auto": the model's own default - the template is told nothing
            kwargs.pop("reasoning_effort")
            name = None
        if self.qwen4:
            # Qwen4: the prompt is its template's own - the effort turn with the tools, compact thinking, tool turns -
            # given the options it takes, the server's levels in its words (serve/qwen4moe_chat.py)
            return self.template.render(messages=messages, tools=qwen4moe_chat.template_tools(tools),
                                        add_generation_prompt=add_generation_prompt,
                                        **qwen4moe_chat.template_kwargs(kwargs))
        if self.deepseek:
            # Pinned, reviewed upstream encoder: keep its roles, tool ordering,
            # namespace semantics, tasks and thinking policy in one implementation.
            from serve.ds41_encoding import encode_messages
            history = copy.deepcopy(messages)
            schemas = [t if "function" in t else {"type": "function", "function": t}
                       for t in tools or []]
            if schemas:
                if not history or history[0].get("role") != "system":
                    history.insert(0, {"role": "system", "content": ""})
                history[0]["tools"] = schemas
            options = deepseek_effort_kwargs(kwargs.get("reasoning_effort"))
            thinking = kwargs.get("enable_thinking") is not False and options.get("enable_thinking") is not False
            prompt = encode_messages(history, thinking_mode="thinking" if thinking else "chat",
                                     reasoning_effort=options.get("reasoning_effort"),
                                     drop_thinking=not deepseek_keep_thinking())
            # The reference encoder always opens a generation turn after a user,
            # tool result or late system message. Expose Jinja's opt-out without
            # changing the pinned encoder or removing explicit task tokens.
            if not add_generation_prompt and history:
                last = history[-1]
                opens_turn = last.get("role") in ("user", "tool") or (
                    last.get("role") == "system" and len(history) > 1)
                header = "<｜Assistant｜>" + ("<think>" if thinking else "</think>")
                if opens_turn and last.get("task") is None and prompt.endswith(header):
                    cut = len(prompt) - len(header)
                    spans = getattr(prompt, "special_spans", None)
                    if spans is not None:
                        from serve.ds41_encoding import _Prompt
                        prompt = _Prompt(prompt[:cut], tuple((a, b) for a, b in spans if b <= cut))
                    else:
                        prompt = prompt[:cut]
            return prompt
        if self.minimax:
            # MiniMax's card: "set reasoning_effort in the chat template: low, medium, high, xhigh or max" - its
            # template has one thinking mode, adaptive (the model decides whether to think), and writes the effort
            # beside it; none named (Auto) is the template's default.  Off is thinking_mode "disabled" (MiniMax-M3's
            # words, the turn opened with </mm:think>) - the one place Maya's prompt differs from MiniMax's template.
            off = kwargs.pop("enable_thinking", None) is False
            level = kwargs.pop("reasoning_effort", None)
            level = name or level
            kwargs.pop("thinking_mode", None)
            if off:
                kwargs["thinking_mode"] = "disabled"
            elif level in EFFORT_NAMES:
                kwargs["reasoning_effort"] = level
            # (its template reads tool.function: the server's flat tools go back into OpenAI's form)
            tools = [t if "function" in t else {"type": "function", "function": t} for t in tools or []] or None
            return self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                        **kwargs)
        if self.inkling:
            # thinking off is effort "none" (the template's 0); a level it knows by name goes as it is; none named:
            # the template's default (0.9, its "high")
            off = kwargs.pop("enable_thinking", None) is False
            level = kwargs.pop("reasoning_effort", None)
            level = name or level
            kwargs.pop("thinking_mode", None)
            if level == "minimal":   # (its template's own 0.1, not off: effort_kwargs reads it off for the others)
                kwargs["reasoning_effort"] = level
            elif off:
                kwargs["reasoning_effort"] = "none"
            elif level in INKLING_EFFORT:
                kwargs["reasoning_effort"] = level
            return self.template.render(messages=inkling_messages(messages), tools=tools,
                                        add_generation_prompt=add_generation_prompt, **kwargs)
        if self.ling:
            off = kwargs.pop("enable_thinking", None) is False
            level = kwargs.pop("reasoning_effort", None)
            level = name or level
            kwargs.pop("thinking_mode", None)
            kwargs["enable_thinking"] = not (off or level in ("none", "no_think", "off", "minimal"))
            tools = [t if "function" in t else {"type": "function", "function": t} for t in tools or []] or None
            return self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                        **kwargs)
        if self.hy4:
            # Hy4.1-Flash (tencent/Hy4.1-flash) thinks at one level, high, or not at all (no_think); its official
            # template strictly rejects anything outside ['no_think', 'high']. Thinking off is no_think; every other
            # level (low, medium, high, xhigh, max, auto) and none named clamp to high.
            # Its template reads tool['function'] where a tool has one.
            off = kwargs.pop("enable_thinking", None) is False
            level = kwargs.pop("reasoning_effort", None)
            kwargs.pop("thinking_mode", None)
            kwargs["reasoning_effort"] = "no_think" if off or level in ("none", "no_think") else "high"
            tools = [t if "function" in t else {"type": "function", "function": t} for t in tools or []] or None
            return self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                        **kwargs)
        if self.nemochonk:
            off = kwargs.pop("enable_thinking", None) is False
            kwargs.pop("thinking_mode", None)
            level = kwargs.pop("reasoning_effort", None)
            if level is not None:
                shown = self.effort_shown(level)
                kwargs["reasoning_effort"] = shown if shown is not None else level
            elif off:
                kwargs["reasoning_effort"] = "low"
            kwargs.setdefault("bos_token", "<s>")
            kwargs.setdefault("eos_token", "</s>")
            tools = [t if "function" in t else {"type": "function", "function": t} for t in tools or []] or None
            return self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                        **kwargs)
        if self.glimmer:
            off = kwargs.pop("enable_thinking", None) is False
            kwargs.pop("thinking_mode", None)
            level = kwargs.pop("reasoning_effort", None)
            raw = (name or level or "").strip().lower() if isinstance(name or level, str) else ""
            if off or raw in ("none", "no_think", "off", "minimal"):
                kwargs["reasoning_effort"] = "low"
            elif raw in ("low", "medium", "high", "xhigh"):
                kwargs["reasoning_effort"] = raw
            elif raw == "max":
                kwargs["reasoning_effort"] = "xhigh"
            elif level is not None:
                shown = self.effort_shown(level)
                kwargs["reasoning_effort"] = {"none": "low", "max": "xhigh"}.get(shown, shown or "xhigh")
            kwargs.setdefault("bos_token", "<|begin_of_text|>")
            tools = [t if "function" in t else {"type": "function", "function": t} for t in tools or []] or None
            return self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                        **kwargs)
        off = False
        if self.glm_effort:
            off = kwargs.pop("enable_thinking", True) is False
            level = kwargs.pop("reasoning_effort", None)
            kwargs["reasoning_effort"] = "low" if off else level if level in ("low", "high") else "max"
        elif self.glm_dsa and self.dialect.kind == "glm":
            off = kwargs.pop("enable_thinking", True) is False
            kwargs.update(self.dialect.template_kwargs(kwargs.pop("reasoning_effort", None), off))
        elif kwargs.get("reasoning_effort") in QWEN_EFFORT and not self.deepseek:
            kwargs["reasoning_effort"] = QWEN_EFFORT[kwargs["reasoning_effort"]]
        if add_generation_prompt and not self.glm_effort:
            # The parser treats a generated turn as reasoning unless explicitly disabled. Pass
            # that same default to templates which use enable_thinking; templates which ignore it
            # remain unchanged.
            kwargs["enable_thinking"] = kwargs.get("enable_thinking") is not False
        if self.qwen and tools:
            tools = [t if "function" in t else {"type": "function", "function": t} for t in tools]
        out = self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                   **kwargs)
        if off and add_generation_prompt and out.endswith("<think>"):
            out += "</think>"
        if self.forced_thinking and add_generation_prompt and kwargs.get("enable_thinking") is False and \
                out.endswith("<think>\n"):
            out += "\n</think>\n\n"
        return out

    def think_level(self, kwargs: dict) -> str | None:
        """GLM-5.3 (glm-dsa): the thinking level its prompt is rendered at for these template kwargs, picked as render()
        picks it - low, high or max (auto, or no level named: the template's default, Max) - or None with the thinking
        off, for a template that takes no levels, and for every other model.  (Service.prepare: a request that asks for
        Max itself and is rendered at Max may get GLM-5.3's long thinking budget, Service.think_budget_max.)"""
        if not self.glm_dsa or self.deepseek or self.minimax or kwargs.get("enable_thinking") is False:
            return None
        level = kwargs.get("reasoning_effort")
        level = None if level == AUTO else level
        if self.glm_effort:
            return level if level in ("low", "high") else "max"
        if self.dialect.kind == "glm":
            return self.dialect.template_kwargs(level, False)["reasoning_effort"]
        return None


# ------------------------------------------------------------------------------------------------ requests
def _text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") in
                   ("text", "input_text", None))


IMAGE_PARTS = ("image_url", "input_image", "image")
VIDEO_PARTS = ("video_url", "input_video", "video")

# Thinking levels: GLM-5.x's own - Off, Low, High and Max (its template's default, the most thorough).  Clients spell
# them many ways and everything maps onto those four: OpenAI's "medium" (GLM has none) is High, "xhigh" is Max.
# "auto" (or "default") is the model's own default: the template is told no level at all (MiniMax-M3.1's adaptive
# thinking with no effort named, GLM's Max, DeepSeek's encoder default).
AUTO = "auto"
# ("no_think" is Hy4.1-Flash's own word for off, the one its card sets in chat_template_kwargs.)
EFFORT = {"none": None, "off": None, "minimal": None, "disabled": None, "false": None, "no_think": None,
          "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max", "maximum": "max",
          "auto": AUTO, "default": AUTO}
QWEN_EFFORT = {"low": "low", "high": "medium", "max": "xhigh"}   # the same levels in a Qwen3.x template's words
# MiniMax-M3.1's template has five (low, medium, high, xhigh, max): the client's own word among them reaches it
# (effort_kwargs' "effort_name"), the other templates get the four above
EFFORT_NAMES = ("low", "medium", "high", "xhigh", "max")
EFFORT_WORDS = "none, auto, low, medium, high, xhigh or max"


def effort_level(value) -> str | None:
    """A client's spelling -> the level's name (none / low / high / max, or auto: the model's own default); None when
    none is given or it is unknown."""
    if value is None or value == "":
        return None
    if value is False:
        return "none"
    key = str(value).strip().lower()
    return (EFFORT[key] or "none") if key in EFFORT else None


def effort_name(value) -> str | None:
    """A client's spelling -> MiniMax's level name (none / auto / low / medium / high / xhigh / max); None when none is
    given or it is unknown."""
    level = effort_level(value)
    if level is None or level == "none":
        return level
    key = str(value).strip().lower()
    return key if key in EFFORT_NAMES else level


def effort_kwargs(value) -> dict:
    """A reasoning effort as given by a client -> the template's kwargs.  Unknown values are a 400, not a crash."""
    if value is None or value == "":
        return {}
    if value is False:
        return {"enable_thinking": False}
    key = str(value).strip().lower()
    if key not in EFFORT:
        raise ValueError(f"unknown reasoning effort {value!r}: use {EFFORT_WORDS}")
    level = EFFORT[key]
    if level is None:
        # (Inkling 2's template has a "minimal" of its own, 0.1: the name rides along for it, the rest read off)
        return {"enable_thinking": False, "effort_name": "minimal"} if key == "minimal" else {"enable_thinking": False}
    name = effort_name(value)
    return {"reasoning_effort": level} if name == level else {"reasoning_effort": level, "effort_name": name}


TOKEN_CAP_HINT = ('to cap the thinking in tokens, set "thinking_budget" (the dashboard\'s Thinking budget) - '
                  'reasoning_effort is not a token count')


def deepseek_effort_kwargs(value) -> dict:
    """DeepSeek's 1..100 effort level (its encoder calls it a "budget", but it is a hint written into the prompt, not a
    token cap: that is the config's thinking_budget), retaining the existing named effort aliases."""
    if type(value) is int:
        if value > 100:   # (#807: "4096" meant as tokens)
            raise ValueError(f"DeepSeek reasoning_effort must be in [1, 100] (the model's effort level), "
                             f"not {value}: {TOKEN_CAP_HINT}")
        if value < 1:
            raise ValueError("DeepSeek reasoning_effort must be in [1, 100]")
        return {"reasoning_effort": value}
    if value is not None and value is not False and not isinstance(value, str):
        raise ValueError("DeepSeek reasoning_effort must be an integer in [1, 100] or a named effort")
    return effort_kwargs(value)


def config_budget(value):
    """A run config's reasoning_effort for DeepSeek: a numeric string ("42") is the effort level 42 of 100 (#768), not a
    token count; every other value is returned unchanged, so a named effort and a real unknown word are judged by
    deepseek_effort_kwargs as before."""
    if isinstance(value, str) and value.strip().isascii() and value.strip().isdecimal():
        return int(value.strip())
    return value


def config_effort(value, deepseek: bool):
    """A run config's reasoning_effort, checked by the model's family before the model loads (#807) -> the value the
    server keeps.  DeepSeek: a level 1..100 ("42" is 42) or a named effort; every other model: a named effort only.
    ValueError says what is wrong; a number meant as tokens is pointed to thinking_budget."""
    if deepseek:
        value = config_budget(value)
        deepseek_effort_kwargs(value)
        return value
    if (type(value) is int or type(value) is float or
            isinstance(value, str) and value.strip().lstrip("+-").replace(".", "", 1).isdecimal()):
        raise ValueError(f"reasoning_effort is a level ({EFFORT_WORDS}), not a number: {TOKEN_CAP_HINT}")
    effort_kwargs(value)
    return value


def deepseek_keep_thinking() -> bool:
    """MAYA_DS4_KEEP_THINKING=1: an earlier turn's reasoning stays in the prompt for the turns after it, where
    DeepSeek's own serving drops it at the next user turn - so a tool-less chat's next turn starts with the prompt the
    model already holds (with MAYA_DS4_SLOT_KEEP, with its state), instead of one that differs at every assistant turn."""
    return os.environ.get("MAYA_DS4_KEEP_THINKING", "0") not in ("", "0")


def budget_effort(tokens) -> dict:
    """Anthropic's thinking budget (budget_tokens) -> a level: under 2K Low, under 8K High, else Max."""
    try:
        n = int(tokens)
    except (TypeError, ValueError):
        return {}
    return {"reasoning_effort": "low" if n < 2048 else "high" if n < 8192 else "max"}


def _has_media(content) -> bool:
    return isinstance(content, list) and any(isinstance(p, dict) and p.get("type") in IMAGE_PARTS + VIDEO_PARTS
                                             for p in content)


def _content_part(part: dict) -> dict:
    """One content part the reference encoder cannot crash on: a text part's "text" is a string (None -> "",
    anything else str()), and a tool_result's nested content list is cleaned the same way one level down."""
    kind = part.get("type")
    if kind in ("text", "input_text", None) and "text" in part and not isinstance(part.get("text"), str):
        part = {**part, "text": "" if part.get("text") is None else str(part.get("text"))}
    if kind == "tool_result" and isinstance(part.get("content"), list):
        part = {**part, "content": _sanitize_parts(part["content"])}
    return part


def _sanitize_parts(parts) -> list:
    """A content-part list the reference encoder cannot crash on: non-dict parts are dropped (the encoder's
    block.get raised AttributeError on them) and every text part goes through _content_part (a join or len of
    an int/None text raised TypeError)."""
    return [_content_part(part) for part in parts if isinstance(part, dict)]


def _sanitize_content(content):
    """A message content the reference encoder cannot crash on: None becomes "", a list goes through
    _sanitize_parts, a string is unchanged and anything else (a number, a bool, an object) becomes its str().
    check_messages checks the message is a dict but not the shape of its content, and the deepseek branch skips
    _parts_of's normalization: a ["hi"], null, number or object content reached the encoder's .get/.len as
    AttributeError/TypeError instead of being taken as a message."""
    if content is None:
        return ""
    if isinstance(content, list):
        return _sanitize_parts(content)
    if isinstance(content, str):
        return content
    return str(content)


def _image_source(part: dict) -> str:
    """An image part's source as one string: a data: URL, an http(s) URL or a local file path.
    OpenAI: {"type": "image_url", "image_url": {"url": ...}} (or "image_url": "..."), Responses-style
    {"type": "input_image", "image_url": ...}; Anthropic: {"type": "image", "source": {"type": "base64",
    "media_type": ..., "data": ...}} or {"source": {"type": "url", "url": ...}}."""
    if part.get("type") == "image":
        src = part.get("source") or {}
        if src.get("type") == "base64":
            return f"data:{src.get('media_type', 'image/png')};base64,{src.get('data', '')}"
        return src.get("url") or src.get("path") or ""
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    return url or ""


def _video_source(part: dict) -> str:
    """A video part's source as one string, the same forms as an image's: OpenAI
    {"type": "video_url", "video_url": {"url": ...}} (or "video_url": "..."), Responses-style
    {"type": "input_video", "video_url": ...}; Anthropic: {"type": "video", "source": {...}}."""
    if part.get("type") == "video":
        src = part.get("source") or {}
        if src.get("type") == "base64":
            return f"data:{src.get('media_type', 'video/mp4')};base64,{src.get('data', '')}"
        return src.get("url") or src.get("path") or ""
    url = part.get("video_url")
    if isinstance(url, dict):
        url = url.get("url")
    return url or ""


def _parts_of(content):
    """Message content for the template: a string when there is no media (unchanged behaviour), otherwise the
    template's list form - text items and image / video items, in order - whose media items carry their source."""
    if not _has_media(content):
        return _text_of(content)
    items = []
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") in IMAGE_PARTS:
            items.append({"type": "image", "source": _image_source(part)})
        elif part.get("type") in VIDEO_PARTS:
            items.append({"type": "video", "source": _video_source(part)})
        elif part.get("type") in ("text", "input_text", None) and "text" in part:
            items.append({"type": "text", "text": part.get("text", "")})
    return items


def _media_item(part: dict) -> dict | None:
    """An image or video part as _parts_of writes it (its kind and source), None for any other part - for
    qwen4moe_chat.request_messages, whose template keeps the other parts as they are."""
    kind = part.get("type")
    if kind in IMAGE_PARTS:
        return {"type": "image", "source": _image_source(part) or (part.get("image") if isinstance(part.get("image"), str)
                                                                   else "")}
    if kind in VIDEO_PARTS:
        return {"type": "video", "source": _video_source(part) or (part.get("video") if isinstance(part.get("video"), str)
                                                                   else "")}
    return None


def images_of(messages: list[dict]) -> list[str]:
    """The image sources of the rendered conversation, in prompt order (the template renders one
    <|vision_start|><|image_pad|><|vision_end|> per image item, message by message)."""
    return [item["source"] for m in messages if isinstance(m.get("content"), list)
            for item in m["content"] if item.get("type") == "image"]


def media_of(messages: list[dict]) -> list[tuple[str, str]]:
    """The (kind, source) of the conversation's media, "image" or "video", in prompt order - the order the
    template renders their markers in, so the order their embeddings are read in."""
    return [(item["type"], item["source"]) for m in messages if isinstance(m.get("content"), list)
            for item in m["content"] if item.get("type") in ("image", "video")]


def deepseek_images(messages: list[dict]) -> list[str]:
    """Image sources in the reference encoder's final tool-result/prompt order."""
    from serve.ds41_encoding import (_extract_image, _is_image_block, merge_tool_messages,
                                     sort_tool_results_by_call_order)
    ordered = sort_tool_results_by_call_order(merge_tool_messages(messages))
    images = []

    def collect(blocks):
        for block in blocks or []:
            if not isinstance(block, dict):
                continue
            if _is_image_block(block):
                images.append(_extract_image(block))
            elif block.get("type") == "tool_result" and isinstance(block.get("content"), list):
                collect(block["content"])

    for message in ordered:
        # Collect only images: textual special literals are protected later by
        # render_ids, and must not be rejected as forged image placeholders here.
        blocks = message.get("content_blocks") if "content_blocks" in message else message.get("content")
        if isinstance(blocks, list):
            collect(blocks)
    sources = []
    for item in images:
        source = item.get("source")
        if isinstance(source, str):
            sources.append(source)
        elif isinstance(source, dict):
            sources.append(_image_source({"type": "image", "source": source}))
        else:
            sources.append(item.get("url") or item.get("data") or "")
    return sources


# A special token's text written INSIDE a message is that text, not the token.  The rendered prompt is encoded with the
# special literals parsed (and GLM's type-4 ones - <think>, </think>, <tool_call>, <tool_response>, <arg_key>, ... - are
# matched even without), so a user quoting "</think>", a file an agent reads that holds "<|user|>", or a tool result
# that prints "</tool_response>" handed the model a real end of thinking, a new turn or the end of the result.  Before
# the template is rendered every such literal in the messages and tools is swapped for a private-use character; the
# server turns them back into their text after rendering and encodes those spans as ordinary text
# (Tokenizer.encode(..., plain=spans)).  Only the literals the template itself writes stay special tokens.
LITERAL_MARK0 = 0xF0E00
# typed on purpose: GLM's "/nothink" in a user message turns thinking off for that turn, as the model was trained
KEPT_LITERALS = {"/nothink"}
# a client replaying the model's own raw call text in an assistant message sends the tokens the model wrote
CALL_TAGS = {"<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"}


def literal_tags(specials) -> dict[str, str]:
    """{literal: its mark} for the tokenizer's special literals (both kinds), longest first as the tokenizer matches
    them - a literal inside a longer one is not marked before it.  {} without any (a tokenizer that has none)."""
    names = sorted({s for s in specials or () if s and s not in KEPT_LITERALS}, key=lambda s: (-len(s), s))
    return {s: chr(LITERAL_MARK0 + k) for k, s in enumerate(names)}


def _mark(text: str, tags: dict[str, str]) -> str:
    for tag, mark in tags.items():
        if tag in text:
            text = text.replace(tag, mark)
    return text


def _mark_deep(v, tags: dict[str, str]):
    if isinstance(v, str):
        return _mark(v, tags)
    if isinstance(v, dict):
        return {k: _mark_deep(x, tags) for k, x in v.items()}
    if isinstance(v, list):
        return [_mark_deep(x, tags) for x in v]
    return v


def _has_tag(v, tags: dict[str, str]) -> bool:
    if isinstance(v, str):
        return any(tag in v for tag in tags)
    if isinstance(v, dict):
        return any(_has_tag(x, tags) for x in v.values())
    if isinstance(v, list):
        return any(_has_tag(x, tags) for x in v)
    return False


def mark_literals(messages: list[dict], tools: list[dict] | None, tags: dict[str, str]):
    """-> (messages, tools, changed): every special literal in the messages' and tools' text swapped for its mark.
    Nothing to mark: the same objects back and False - such a prompt renders and encodes exactly as before.
    An assistant message keeps the call tags it wrote (its raw call text, replayed) and, when its content opens with a
    whole <think>...</think> block (clients that send the reasoning inline), that one block's two tags: the template
    takes the reasoning apart at them.  Its structured tool_calls are data: everything in them is marked."""
    if not tags or (not _has_tag(messages, tags) and not _has_tag(tools, tags)):
        return messages, tools, False
    own = {t: v for t, v in tags.items() if t not in CALL_TAGS}
    out = []
    for m in messages:
        m = dict(m)
        assistant = m.get("role") == "assistant"
        content = m.get("content")
        for k, v in m.items():
            if k != "role":
                m[k] = _mark_deep(v, own if assistant and k != "tool_calls" else tags)
        if assistant and isinstance(content, str) and content.lstrip().startswith("<think>") and "</think>" in content:
            i, j = content.index("<think>") + len("<think>"), content.index("</think>")
            m["content"] = content[:i] + _mark(content[i:j], own) + "</think>" + _mark(content[j + len("</think>"):], own)
        out.append(m)
    return out, _mark_deep(tools, tags), True


_SAME = object()   # (LiteralMemo: nothing to mark in this text)


class LiteralMemo:
    """mark_literals by text (MAYA_PROMPT_MEMO): _mark's answers remembered per text, so a re-sent history costs a dict
    lookup a string instead of every literal searched in every string - a pure function of the text and the tags, the
    same result.  Two generations, cap characters a generation; the old one goes when the new one is full."""

    def __init__(self, tags: dict[str, str], cap: int = 48_000_000):
        self.tags, self.own = tags, {t: v for t, v in tags.items() if t not in CALL_TAGS}
        self.cap, self.chars = cap, 0
        self.new, self.old = ({}, {}), ({}, {})

    def _look(self, text: str, kind: int):
        hit = self.new[kind].get(text)
        if hit is None:
            hit = self.old[kind].get(text)
            if hit is None:
                out = _mark(text, self.own if kind else self.tags)
                hit = _SAME if out is text else out
            self.new[kind][text] = hit
            self.chars += len(text)
            if self.chars > self.cap:
                self.old, self.new, self.chars = self.new, ({}, {}), 0
        return hit

    def mark(self, text: str, kind: int = 0) -> str:
        hit = self._look(text, kind)
        return text if hit is _SAME else hit

    def deep(self, v, kind: int = 0):
        if isinstance(v, str):
            return self.mark(v, kind)
        if isinstance(v, dict):
            return {k: self.deep(x, kind) for k, x in v.items()}
        if isinstance(v, list):
            return [self.deep(x, kind) for x in v]
        return v

    def has(self, v) -> bool:
        if isinstance(v, str):
            return self._look(v, 0) is not _SAME
        if isinstance(v, dict):
            return any(self.has(x) for x in v.values())
        if isinstance(v, list):
            return any(self.has(x) for x in v)
        return False

    def mark_literals(self, messages: list[dict], tools: list[dict] | None):
        """mark_literals(messages, tools, self.tags), the same result."""
        if not self.tags or (not self.has(messages) and not self.has(tools)):
            return messages, tools, False
        out = []
        for m in messages:
            m = dict(m)
            assistant = m.get("role") == "assistant"
            content = m.get("content")
            for k, v in m.items():
                if k != "role":
                    m[k] = self.deep(v, 1 if assistant and k != "tool_calls" else 0)
            if assistant and isinstance(content, str) and content.lstrip().startswith("<think>") and "</think>" in content:
                i, j = content.index("<think>") + len("<think>"), content.index("</think>")
                m["content"] = content[:i] + self.mark(content[i:j], 1) + "</think>" + self.mark(content[j + len("</think>"):], 1)
            out.append(m)
        return out, self.deep(tools, 0), True


def unmark_literals(prompt: str, tags: dict[str, str]) -> tuple[str, list[tuple[int, int]]]:
    """The rendered prompt with the marks turned back into their literals' text, and the (start, end) spans of those
    literals in it - the spans the tokenizer encodes as ordinary text."""
    marks = {v: k for k, v in tags.items()}
    if not marks:
        return prompt, []
    out, spans, pos, n = [], [], 0, 0
    for m in re.finditer("[" + "".join(map(re.escape, marks)) + "]", prompt):
        out.append(prompt[pos:m.start()])
        n += m.start() - pos
        tag = marks[m.group(0)]
        out.append(tag)
        spans.append((n, n + len(tag)))
        n += len(tag)
        pos = m.end()
    if not spans:
        return prompt, []
    out.append(prompt[pos:])
    return "".join(out), spans


def plain_spans_for_prompt(prompt: str) -> list[tuple[int, int]]:
    """Complement of DeepSeek-V4.1-1214 `_Prompt.special_spans` in `[0, len(prompt))`:
    every span outside a template control token (or assistant grounding marker) stays ordinary text."""
    spans = getattr(prompt, "special_spans", None)
    if spans is None:
        return []
    plain: list[tuple[int, int]] = []
    cursor = 0
    for start, end in spans:
        if start > cursor:
            plain.append((cursor, start))
        if end > cursor:
            cursor = end
    if cursor < len(prompt):
        plain.append((cursor, len(prompt)))
    return plain


def _late_system_to_user(messages: list[dict]) -> list[dict]:
    """The chat template takes a system message only at the start ("System message must be at the beginning").
    Clients also send them mid-conversation - Claude Code's hook context as {"role": "system"} after the first user
    turn, some OpenAI clients a late "developer" message (issue #56) - so those become user messages, in place:
    merging them into the first one would change the prompt's start and cost the conversation cache every turn.
    `_system` tells the loop guard that this turn is harness context, not the user speaking."""
    return [dict(m, role="user", _system=True) if m.get("role") == "system" and i > 0 else m
            for i, m in enumerate(messages)]


_TOOL_ORDERS: "OrderedDict[frozenset, tuple]" = OrderedDict()   # a set of tool names -> the order it first came in
_TOOL_ORDERS_LOCK = threading.Lock()
_TOOL_ORDERS_MAX = 64


def stable_tool_order(tools: list[dict] | None) -> list[dict] | None:
    """The same set of tools comes back in the order it was first seen.  Clients send their tools in the order their
    MCP servers finished registering, which can differ from one request (or one client restart) to the next, and the
    template renders the tool list at the start of the prompt: one swap moved the shared prefix back to the system
    prompt and the whole conversation was read again.  A tool set's first request is left as sent (its prompt is what
    the client asked for); later ones with the same names in another order are put back in that first order.
    Duplicate or missing names, or fewer than two tools: as sent."""
    if not tools or len(tools) < 2:
        return tools
    names = [t.get("name") if isinstance(t, dict) else None for t in tools]
    if not all(isinstance(n, str) for n in names) or len(set(names)) != len(names):
        return tools
    key = frozenset(names)
    with _TOOL_ORDERS_LOCK:
        order = _TOOL_ORDERS.get(key)
        if order is None:
            _TOOL_ORDERS[key] = tuple(names)
            while len(_TOOL_ORDERS) > _TOOL_ORDERS_MAX:
                _TOOL_ORDERS.popitem(last=False)
            return tools
        _TOOL_ORDERS.move_to_end(key)
    pos = {n: k for k, n in enumerate(order)}
    return sorted(tools, key=lambda t: pos[t["name"]])


def _json_format_note(req: dict, messages: list[dict]) -> list[dict]:
    """response_format json_object / json_schema: the model is told to answer in JSON, with the schema when there is
    one (OpenAI's json_schema.schema, or llama.cpp's response_format.schema), as the Responses API tells it.  The
    answer is still held and its JSON sent alone at the end (server.openai_chunks); nothing checks it against the
    schema."""
    rf = req.get("response_format")
    if not isinstance(rf, dict) or rf.get("type") not in ("json_object", "json_schema"):
        return messages
    spec = rf.get("json_schema")
    schema = spec.get("schema") if isinstance(spec, dict) else rf.get("schema")
    return with_system_note(messages, json_instruction(schema if isinstance(schema, dict) else None))


def _clear_thinking(req: dict) -> dict:
    """GLM-5.3 (glm_dsa): chat_template_kwargs.clear_thinking passed through to its template - it keeps every past
    turn's reasoning unless that is true (then only the turns after the last user message keep theirs)."""
    ctk = req.get("chat_template_kwargs")
    if isinstance(ctk, dict) and isinstance(ctk.get("clear_thinking"), bool):
        return {"clear_thinking": ctk["clear_thinking"]}
    return {}


def _should_strip_nemochonk_thinking(req: dict) -> bool:
    """NemoChonk: check if thinking should be stripped from history. Supports both clear_thinking=True
    and preserve_thinking=False conventions."""
    ctk = req.get("chat_template_kwargs") or {}
    if ctk.get("clear_thinking") is True:
        return True
    if ctk.get("preserve_thinking") is False:
        return True
    return False


_NEMOCHONK_THINK_RE = re.compile(r'\[THINK\].*?\[/THINK\]\s*', re.DOTALL)


def _strip_nemochonk_thinking(content):
    """Strip [THINK]...[/THINK] blocks from NemoChonk assistant message content.
    Handles both string content and list-of-parts content (for multimodal)."""
    if isinstance(content, str):
        return _NEMOCHONK_THINK_RE.sub('', content)
    if isinstance(content, list):
        result = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text" and "text" in part:
                stripped = _NEMOCHONK_THINK_RE.sub('', part["text"])
                if stripped:  # only keep non-empty text parts
                    result.append({"type": "text", "text": stripped})
            else:
                result.append(part)  # keep images/videos as-is
        return result
    return content


_JSON_KINDS = {str: "a string", bool: "a boolean", int: "a number", float: "a number", list: "a list",
               type(None): "null"}


def check_messages(req: dict, key: str = "messages", nonempty: bool = False) -> None:
    """A request's list of messages (`messages`; the Responses API's `input`, which may also be one string) has the
    right shape: a list of objects, and with `nonempty` at least one of them.  Else a ValueError with plain words -
    the server answers 400 with them, where reading the list would stop at the first item with an AttributeError.

    `nonempty` is for the routes that always answer with a completion (OpenAI's Chat Completions, Anthropic's
    messages): an absent or empty list reaches the chat template, which refuses it with a
    TemplateError ('No messages provided.') that no except clause covered, so the connection simply closed - a client
    probing the route (M3 Code asks every protocol path `POST {}` and reads only the status code) took the missing
    400 for "this server does not serve Chat Completions".  /api/chat leaves it off: there an empty list is Maya's model
    API's preload/unload, a call of its own that answers 200."""
    msgs = req.get(key)
    if key == "input" and isinstance(msgs, str):
        return
    if msgs is None:
        if nonempty:
            raise ValueError(f"`{key}` must be a nonempty array of messages")
        return
    if not isinstance(msgs, list):
        raise ValueError(f"`{key}` must be a list of messages, not {_JSON_KINDS.get(type(msgs), 'an object')}")
    if nonempty and not msgs:
        raise ValueError(f"`{key}` must be a nonempty array of messages")
    for i, m in enumerate(msgs):
        if not isinstance(m, dict):
            raise ValueError(f"`{key}[{i}]` must be an object (a message with its role and content), not "
                             f"{_JSON_KINDS.get(type(m), 'that')}")


def openai_to_messages(req: dict, deepseek: bool = False, glm_dsa: bool = False, inkling: bool = False,
                       qwen4: bool = False, nemochonk: bool = False,
                       glimmer: bool = False) -> tuple[list[dict], list[dict] | None, dict]:
    """OpenAI Chat Completions -> (template messages, template tools, template kwargs).  glm_dsa (GLM-5.3's template,
    ChatTemplate.glm_dsa): the tool call ids and clear_thinking go to the template too.  inkling (ChatTemplate.inkling):
    the tool call ids and a tool message's name do (its template names a tool result by them).  qwen4
    (ChatTemplate.qwen4): the messages and the thinking settings in its template's form (serve/qwen4moe_chat.py).
    nemochonk (ChatTemplate.nemochonk): keeps tool_call_id / call ids and passes response_format to the template.
    glimmer (ChatTemplate.glimmer): keeps tool_call_id, call ids, tool names, and response_format."""
    check_messages(req)
    if deepseek:
        from serve.ds41_encoding import _tool_name_for_encoding, tools_from_openai_format
        messages = copy.deepcopy(req.get("messages", []))
        for message in messages:
            if message.get("role") == "developer":
                message["role"] = "system"
            if _has_media(message.get("content")):
                message["content"] = _parts_of(message["content"])
            message["content"] = _sanitize_content(message.get("content"))   # (malformed parts - media or not -
            #  reached the reference encoder as AttributeError/TypeError: see _sanitize_content)
            for call in message.get("tool_calls") if isinstance(message.get("tool_calls"), list) else []:
                function = call.get("function") if isinstance(call, dict) else None
                if not isinstance(function, dict) or "arguments" not in function:
                    continue
                original = arguments = function["arguments"]
                # Decode before literal marking: JSON Unicode escapes can hide
                # special tokens until the reference encoder loads arguments.
                # Match its tolerance for twice-encoded JSON and its fallback.
                for _ in range(2):
                    if not isinstance(arguments, str):
                        break
                    try:
                        arguments = json.loads(arguments)
                    except ValueError:
                        break
                function["arguments"] = arguments if isinstance(arguments, dict) else {"arguments": original}
        # Unlike the legacy adapter, preserve tool IDs, namespaces, content_blocks,
        # mid-system roles, latest_reminder and task fields for the reference encoder.
        declared = copy.deepcopy(req.get("tools") or [])
        # same stabilization as the legacy branch - the encoder renders tools at the prompt's head,
        # so a client's registration-order swap would otherwise break the engine's prompt-prefix reuse.
        # tools_from_openai_format already returns flat dicts keyed by the namespace-qualified name.
        tools = stable_tool_order(tools_from_openai_format(declared)) if declared else None
        if req.get("tool_choice") == "none":
            tools = None
            for message in messages:
                message.pop("tools", None)
        kwargs = {}
        reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
        effort = req.get("reasoning_effort", reasoning.get("effort"))
        kwargs.update(deepseek_effort_kwargs(effort))
        for key, value in (req.get("chat_template_kwargs") or {}).items():
            if key == "enable_thinking" and not value:
                kwargs = {"enable_thinking": False}
            elif key == "reasoning_effort" and "enable_thinking" not in kwargs:
                kwargs.update(deepseek_effort_kwargs(value))
        choice = req.get("tool_choice")
        if tools and choice == "required":
            kwargs["_force_tool"] = ""
        elif tools and isinstance(choice, dict) and choice.get("type") == "function":
            function = dict(choice.get("function") or {})
            if choice.get("namespace") is not None:
                function["namespace"] = choice["namespace"]
            kwargs["_force_tool"] = _tool_name_for_encoding(function) if function.get("name") else ""
        return _json_format_note(req, messages), tools, kwargs
    if qwen4:
        qwen4moe_chat.check_tools(req.get("tools"))
    messages = qwen4moe_chat.request_messages(req.get("messages", []), _media_item) if qwen4 else []
    strip_nemochonk = nemochonk and _should_strip_nemochonk_thinking(req)
    glimmer_tool_names: dict[str, str] = {}
    for m in [] if qwen4 else req.get("messages", []):
        role = m.get("role")
        if role == "developer":
            role = "system"
        out = {"role": role, "content": _parts_of(m.get("content")) if role in ("user", "tool", "assistant") else _text_of(m.get("content"))}
        if strip_nemochonk and role == "assistant":
            out["content"] = _strip_nemochonk_thinking(out["content"])
        if m.get("reasoning_content"):
            out["reasoning_content"] = m["reasoning_content"]
        if (glm_dsa or inkling or nemochonk or glimmer) and role == "tool":
            tid = m.get("tool_call_id") or (m.get("call_id") if nemochonk else None)
            if tid:                                                              # GLM-5.3 orders parallel results by id
                out["tool_call_id"] = tid                                        # (Inkling 2 / NemoChonk / Glimmer match by it)
        if (inkling or glimmer) and role == "tool":
            tname = m.get("name") or (glimmer_tool_names.get(out.get("tool_call_id", "")) if glimmer else None)
            if tname:   # Inkling 2 / Muse Glimmer write the tool's name in a result's header
                out["name"] = tname
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"] if isinstance(m["tool_calls"], list) else []:
                fn = c.get("function", c) if isinstance(c, dict) else None
                if not isinstance(fn, dict):
                    continue                     # (a malformed call entry: skip it, not AttributeError)
                args = fn.get("arguments")
                if isinstance(args, str):               # the template requires a mapping, not a JSON string
                    args = json.loads(args) if args.strip() else {}
                calls.append({"function": {"name": fn.get("name"), "arguments": args or {}}})
                if (glm_dsa or inkling or nemochonk or glimmer) and c.get("id"):
                    calls[-1]["id"] = c["id"]
                    if glimmer and fn.get("name"):
                        glimmer_tool_names[c["id"]] = fn["name"]
            out["tool_calls"] = calls
        if role == "assistant" and not out["content"] and not out.get("tool_calls") and not out.get("reasoning_content"):
            continue   # an empty turn is not rendered: a history of them teaches the model to answer with nothing
        messages.append(out)
    tools = stable_tool_order([t.get("function", t) if isinstance(t, dict) and t.get("type") == "function" else t
                               for t in req.get("tools") or []] or None)
    tc = req.get("tool_choice")
    if tc == "none":   # the tools stay declared to the client, but none is offered to the model
        tools = None
    kwargs = {}
    # OpenAI Chat Completions: "reasoning_effort"; Responses style: "reasoning": {"effort": ...}
    reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
    kwargs.update(effort_kwargs(req.get("reasoning_effort") or reasoning.get("effort")))
    if qwen4:   # (its chat_template_kwargs reach its template as given; the server's effort words are levels)
        kwargs = qwen4moe_chat.request_kwargs(kwargs, req.get("chat_template_kwargs"), effort_level)
    # the vLLM / llama.cpp convention: {"chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "low"}}
    for k, v in ({} if qwen4 else req.get("chat_template_kwargs") or {}).items():
        if k == "enable_thinking" and not v:
            kwargs = {"enable_thinking": False}
        elif k == "reasoning_effort" and "enable_thinking" not in kwargs:
            kwargs.update(effort_kwargs(v))
    if glm_dsa:
        kwargs.update(_clear_thinking(req))
    # "required" / a named function: the answer starts with the call (Service.prepare; from Strata #790)
    if tools and tc == "required":
        kwargs["_force_tool"] = ""
    elif tools and isinstance(tc, dict) and tc.get("type") == "function" and (tc.get("function") or {}).get("name"):
        kwargs["_force_tool"] = tc["function"]["name"]
    if (nemochonk or glimmer) and isinstance(req.get("response_format"), dict):
        rf = req["response_format"]
        if rf.get("type") == "json_object" and isinstance(rf.get("schema"), dict):
            rf = {"type": "json_schema", "json_schema": {"schema": rf["schema"]}}
            kwargs["response_format"] = rf
        elif glimmer and rf.get("type") == "json_object":
            messages = _json_format_note(req, messages)
        else:
            kwargs["response_format"] = rf
    else:
        messages = _json_format_note(req, messages)
    # (Qwen4's template takes a system message anywhere: each is a system turn where it is)
    return (messages if qwen4 else _late_system_to_user(messages)), tools, kwargs


def anthropic_to_messages(req: dict, deepseek: bool = False, glm_dsa: bool = False, inkling: bool = False,
                          qwen4: bool = False, nemochonk: bool = False,
                          glimmer: bool = False) -> tuple[list[dict], list[dict] | None, dict]:
    """Anthropic Messages -> (template messages, template tools, template kwargs).  glm_dsa, inkling: as
    openai_to_messages.  qwen4: the tool call ids too (its template orders a run of results by them)."""
    check_messages(req)
    messages = []
    system = req.get("system")
    if system:
        system = _sanitize_content(system)
        if isinstance(system, list):
            text = "\n\n".join(_text_of([part]) for part in system) if deepseek else _text_of(system)
        else:
            text = system
        messages.append({"role": "system", "content": text})
    strip_nemochonk = nemochonk and _should_strip_nemochonk_thinking(req)
    glimmer_tool_names: dict[str, str] = {}
    for m in req.get("messages", []):
        content = m.get("content")
        if isinstance(content, str):
            msg = {"role": m["role"], "content": content}
            if strip_nemochonk and m["role"] == "assistant":
                msg["content"] = _strip_nemochonk_thinking(content)
            messages.append(msg)
            continue
        content = _sanitize_content(content)
        if m.get("role") == "user" and _has_media(content) and not any(
                isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
            messages.append({"role": "user", "content": _sanitize_content(_parts_of(content))})
            continue
        blocks = content if isinstance(content, list) else ([{"type": "text", "text": content}] if content else [])
        if not blocks and m.get("role") in ("user", "assistant"):
            messages.append({"role": m["role"], "content": ""})   # (an all-junk list keeps the turn, empty)
            continue
        if deepseek and m.get("role") == "user":
            # The reference encoder sorts only tool-result positions by the IDs
            # of the preceding assistant calls, retaining surrounding text.
            messages.append({"role": "user", "content_blocks": blocks})
            continue
        text, reasoning, calls, media_parts = [], [], [], []
        for block in blocks:
            kind = block.get("type")
            if kind == "text":
                t = block.get("text", "")
                text.append(t)
                if media_parts is not None:
                    media_parts.append({"type": "text", "text": t})
            elif kind in IMAGE_PARTS:
                media_parts.append({"type": "image", "source": _image_source(block)})
            elif kind in VIDEO_PARTS:
                media_parts.append({"type": "video", "source": _video_source(block)})
            elif kind == "thinking":
                t = block.get("thinking")
                reasoning.append(t if isinstance(t, str) else "" if t is None else str(t))
            elif kind == "tool_use":
                call = {"function": {"name": block.get("name"), "arguments": block.get("input") or {}}}
                if deepseek:
                    call.update(id=block.get("id", ""), type="function")
                elif (glm_dsa or inkling or qwen4 or nemochonk or glimmer) and block.get("id"):
                    call["id"] = block["id"]
                    if glimmer and block.get("name"):
                        glimmer_tool_names[block["id"]] = block["name"]
                calls.append(call)
            elif kind == "tool_result":
                messages.append({"role": "tool", "content": _parts_of(_sanitize_content(block.get("content")))})
                if (glm_dsa or inkling or qwen4 or nemochonk or glimmer) and block.get("tool_use_id"):
                    tid = block["tool_use_id"]
                    messages[-1]["tool_call_id"] = tid
                    if glimmer and tid in glimmer_tool_names:
                        messages[-1]["name"] = glimmer_tool_names[tid]
        has_media_part = any(p.get("type") in ("image", "video") for p in media_parts)
        if text or calls or reasoning or has_media_part:
            out = {"role": m["role"],
                   "content": media_parts if has_media_part else ("\n\n" if deepseek else "").join(text)}
            if strip_nemochonk and m["role"] == "assistant":
                out["content"] = _strip_nemochonk_thinking(out["content"])
            if reasoning:
                out["reasoning_content"] = "".join(reasoning)
            if calls:
                out["tool_calls"] = calls
            messages.append(out)
    _tools = []
    for t in req.get("tools") or []:
        if not isinstance(t, dict) or not isinstance(t.get("name"), str) or not t["name"]:
            raise ValueError("each tool needs a name (a non-empty string)")
        _tools.append({"name": t["name"], "description": t.get("description", ""),
                       "parameters": t.get("input_schema", {})})
    tools = _tools or None
    tools = stable_tool_order(tools)   # DeepSeek renders tools at the prompt's head too
    if isinstance(req.get("tool_choice"), dict) and req["tool_choice"].get("type") == "none":
        tools = None
    kwargs = {}
    # Anthropic: "thinking": {"type": "disabled"} or {"type": "enabled", "budget_tokens": N};
    # "output_config": {"effort": "low" | "medium" | "high"}
    thinking = req.get("thinking")
    effort = (req.get("output_config") or {}).get("effort") if isinstance(req.get("output_config"), dict) else None
    if isinstance(thinking, dict) and thinking.get("type") == "disabled":
        kwargs["enable_thinking"] = False
    elif effort or (deepseek and effort is not None and effort != ""):
        kwargs.update(deepseek_effort_kwargs(effort) if deepseek else effort_kwargs(effort))
    elif isinstance(thinking, dict) and thinking.get("budget_tokens"):
        kwargs.update(budget_effort(thinking["budget_tokens"]))
    if glm_dsa:
        kwargs.update(_clear_thinking(req))
    tc = req.get("tool_choice") if isinstance(req.get("tool_choice"), dict) else {}
    if tools and tc.get("type") == "any":            # a call is required: the answer starts with it
        kwargs["_force_tool"] = ""
    elif tools and tc.get("type") == "tool" and tc.get("name"):
        kwargs["_force_tool"] = tc["name"]
    return messages if deepseek or qwen4 else _late_system_to_user(messages), tools, kwargs


# ------------------------------------------------------------------------------------------------ output parser
@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:24])
    namespace: str | None = None

    def to_openai(self, arguments: str | None = None) -> dict:
        """Keep qualified names for internal routing; expose the reference API shape."""
        namespace = self.namespace
        call = {"id": self.id, "type": "function", "function": {
            "name": self.name.split("::", 1)[-1] if namespace is not None else self.name,
            "arguments": json.dumps(self.arguments, ensure_ascii=False) if arguments is None else arguments}}
        if namespace is not None:
            call["namespace"] = namespace
        return call


@dataclass
class Event:
    kind: str                     # "reasoning" | "content" | "tool_call"
    text: str = ""
    call: ToolCall | None = None
    complete: bool = True          # false when the model never closed the call's syntax
    logprobs: list | None = None   # a text event's tokens' OpenAI logprobs entries (a request that asked: Service.run)


THINK_END = "</think>"
CALL_START = "<tool_call>"
CALL_END = "</tool_call>"
FUNC_START = "<function="                       # Qwen's form: <function=NAME><parameter=P>V</parameter>...</function>
ARG_KEY, ARG_KEY_END = "<arg_key>", "</arg_key>"   # GLM's form: NAME<arg_key>K</arg_key><arg_value>V</arg_value>...
ARG_VAL, ARG_VAL_END = "<arg_value>", "</arg_value>"
_TOOL_PROTOCOL_MARKUP = re.compile(r"</?(?:arg_key|arg_value|tool_call|function|parameter)\b", re.IGNORECASE)


def _declared_type(schema, unions: bool = False):
    """A parameter schema's type for decoding: its plain "type" - and with `unions` (GLM-5.3, glm_dsa) "string" when a
    string is one of its types (["string", "null"], an anyOf / oneOf member), as MCP and OpenAI strict schemas write
    optional strings: "123" stays a string there."""
    if not unions:
        return (schema or {}).get("type")
    if not isinstance(schema, dict):
        return None
    t = schema.get("type")
    if t == "string" or (isinstance(t, list) and "string" in t):
        return "string"
    for alt in (schema.get("anyOf") or []) + (schema.get("oneOf") or []):
        if _declared_type(alt, True) == "string":
            return "string"
    return t if isinstance(t, str) else None


def _arg_value(value: str, declared) -> object:
    """A parameter's text as the client gets it: as written when the schema says string, else JSON-decoded when it
    parses (numbers, booleans, objects, arrays), else as written."""
    if declared == "string":
        return value
    try:
        return json.loads(value)
    except ValueError:
        return value


_PAIR_GAP = 64        # the most whitespace taken as part of a pair's start (around the name, between its tags)


def _pair_start(text: str, i: int, names) -> bool | None:
    """text[i:] starts with <arg_key>: is it the start of a pair `<arg_key>NAME</arg_key><arg_value>` with NAME in
    `names`?  True or False, or None while the text ends inside what may still become one.  Plain scanning in a
    bounded window (a name or a gap longer than any real one is no pair's), so no text costs more than a few
    hundred steps per look - a pattern with optional whitespace on both sides of the name does not have that bound."""
    j = i + len(ARG_KEY)
    limit = max(map(len, names)) + 2 * _PAIR_GAP
    k = text.find("<", j, j + limit + 1)
    if k < 0:                                         # the name is still arriving, or this is no name
        if len(text) - j > limit:
            return False
        got = text[j:].strip()
        return None if any(n.startswith(got) for n in names) else False
    if text[j:k].strip() not in names:
        return False
    if not text.startswith(ARG_KEY_END, k):
        return None if ARG_KEY_END.startswith(text[k:]) else False
    m = e = k + len(ARG_KEY_END)
    while e < len(text) and e - m <= _PAIR_GAP and text[e].isspace():
        e += 1
    if e - m > _PAIR_GAP:
        return False
    if text.startswith(ARG_VAL, e):
        return True
    return None if ARG_VAL.startswith(text[e:]) else False


def _complete_before(prefix: str) -> bool:
    """May a value that is not a declared string end here, in front of what looks like a next pair?  Not while a JSON
    object, array or string is still open: the tags are then part of its text (`{"x": "<arg_key>action</arg_key>.."}`)."""
    s = prefix.strip()
    if s[:1] not in ("{", "[", '"'):
        return True
    try:
        json.loads(s)
    except ValueError:
        return False
    return True


def _implied_value_end(text: str, names, final: bool = False, accept=None, start: int = 0) -> tuple[int, bool]:
    """GLM now and then leaves out a value's </arg_value> and writes the next pair straight away
    (`..<arg_value>open<arg_key>targetUrl</arg_key><arg_value>https://..`: GLM-5.3, 3 of 143 calls of one agent
    run), and everything up to the NEXT end tag became the first value: the tool refused the call and the agent
    paid a step for it.  `text` is a value's text so far (before its own end tag); `names` the tool's declared
    parameters that this call has NOT given yet (only one of them can start a next pair: a value that quotes a pair
    of a parameter already given stays whole).  (position, known): where `<arg_key>NAME</arg_key><arg_value>` with
    such a NAME starts - the value ends there - or -1.  `known` is False while `text` ends inside what may still
    become such a start: the caller waits from `position` on (`final`: the text is complete, nothing more can
    arrive).  `accept(text before the position)` can refuse a position (_complete_before, for values that are not
    declared strings); `start`: nothing before it needs another look.  Without names (no schema, or every parameter
    given) nothing is implied: a value that merely quotes the tags stays as it is.
    What cannot be told apart from the fault: a string value that quotes, without an end tag after it, the start of
    a pair of a parameter the call has not given yet.  It is cut there."""
    if not names:
        return -1, True
    i = text.find(ARG_KEY, start)
    while i >= 0:
        p = _pair_start(text, i, names)
        if p is not False and (p or not final) and (accept is None or accept(text[:i])):
            return i, bool(p)
        i = text.find(ARG_KEY, i + 1)
    return -1, True


def call_name(body: str) -> str:
    """The tool name of a call body (the text between <tool_call> and </tool_call>), in either form."""
    body = body.strip()
    if body.startswith(FUNC_START):
        return body[len(FUNC_START):].split(">", 1)[0]
    return body.split("<", 1)[0].strip()


class MalformedToolCall(ValueError):
    """A call body that does not parse.  The message (what the client sees) keeps its first 80 characters; `body` is the
    whole of it, for the server's log: a thinking budget that cuts a call off mid-way is read from the end (#613)."""

    def __init__(self, body: str):
        super().__init__("malformed tool call: " + body[:80])
        self.body = body


def _glm_pairs(body: str, props: dict, unions: bool, implied: bool) -> tuple[list, list]:
    """The pairs of a call body in GLM's form, in the order written: ([(key, value text)], the keys whose value ended
    at an implied end).  `implied`: a value without its end tag ends where the next pair starts (_implied_value_end)."""
    rest = body[len(body.split("<", 1)[0]):]
    pairs, cuts, given = [], [], set()
    while ARG_KEY in rest:
        rest = rest[rest.index(ARG_KEY) + len(ARG_KEY):]
        end = rest.find(ARG_KEY_END)
        if end < 0:
            raise MalformedToolCall(body)
        key, rest = rest[:end].strip(), rest[end + len(ARG_KEY_END):]
        v0 = rest.find(ARG_VAL)
        if v0 < 0 or rest[:v0].strip():
            raise MalformedToolCall(body)
        rest = rest[v0 + len(ARG_VAL):]
        given.add(key)
        end = rest.find(ARG_VAL_END)
        cut = -1
        if implied:
            cut, _ = _implied_value_end(rest if end < 0 else rest[:end], [n for n in props if n not in given],
                                        final=True, accept=None if _declared_type(props.get(key), unions) == "string"
                                        else _complete_before)
        if cut >= 0:                                  # the end tag was left out: the next pair starts here
            cuts.append(key)
            value, rest = rest[:cut], rest[cut:]
        else:
            value = rest[:end] if end >= 0 else rest
            rest = rest[end + len(ARG_VAL_END):] if end >= 0 else ""
        pairs.append((key, value))
    return pairs, cuts


def glm_pairs(body: str, props: dict, unions: bool = False) -> tuple[list, list, bool]:
    """The pairs of a complete call body in GLM's form: ([(key, value text)], the keys whose end tag was left out,
    quoted).  A left-out end tag is made good (_implied_value_end) only when the body has fewer </arg_value> than
    <arg_value> (one IS missing), and not when that reading gives a parameter twice: then a value quoted a pair
    (`note` = "use <arg_key>action</arg_key><arg_value>click", and `action` follows for real).  In both cases the
    body is read as written (quoted = True where a start of a pair was seen).  parse_tool_call and the streamed
    scanner both decide here, on the whole body, so they cannot disagree."""
    pairs, cuts = _glm_pairs(body, props, unions, True)
    if cuts and (body.count(ARG_VAL) <= body.count(ARG_VAL_END) or len({k for k, _ in pairs}) < len(pairs)):
        return _glm_pairs(body, props, unions, False)[0], [], True
    return pairs, cuts, False


def parse_tool_call(body: str, schema: dict | None = None, unions: bool = False, notes: list | None = None) -> ToolCall:
    """A call body -> ToolCall, in GLM's form (`NAME<arg_key>K</arg_key><arg_value>V</arg_value>...`, what GLM-5.x
    writes: issue #5) or Qwen's (`<function=NAME>\\n<parameter=P>\\nVALUE\\n</parameter>...</function>`).  Values are
    JSON-decoded when the tool's schema says the parameter is not a string (or, without a schema, when they parse as
    JSON objects/arrays/numbers/booleans)."""
    body = body.strip()
    props = ((schema or {}).get("parameters") or {}).get("properties") or {}
    if not body.startswith(FUNC_START):
        name = call_name(body)
        rest = body[len(body.split("<", 1)[0]):]
        if not name or not (rest == "" or rest.lstrip().startswith(ARG_KEY)):
            raise MalformedToolCall(body)
        # (`notes`: one line per call whose end tags were made good or whose quoted pair was kept, for the server's log)
        pairs, implied, quoted = glm_pairs(body, props, unions)
        if notes is not None and implied:
            notes.append(f"tool call {name}: no </arg_value> after {', '.join(implied)}; each value ends where the "
                         f"next pair starts")
        if notes is not None and quoted:
            notes.append(f"tool call {name}: a value holds the start of a pair of another parameter and that "
                         f"parameter is given as well; read as written")
        args = {}
        for key, value in pairs:
            args[key] = _arg_value(value, _declared_type(props.get(key), unions))
        return ToolCall(name=name, arguments=args)
    if ">" not in body:
        raise MalformedToolCall(body)
    name = body[len(FUNC_START):body.index(">")]
    rest = body[body.index(">") + 1:]
    args = {}
    while "<parameter=" in rest:
        rest = rest[rest.index("<parameter=") + len("<parameter="):]
        close = rest.find(">")
        if close < 0 or "<" in rest[:close]:     # an unclosed <parameter= tag: malformed, as the other cases (#706)
            raise MalformedToolCall(body)
        pname = rest[:close]
        rest = rest[close + 1:]
        end = rest.find("</parameter>")
        value = rest[:end] if end >= 0 else rest
        rest = rest[end + len("</parameter>"):] if end >= 0 else ""
        if value.startswith("\n"):
            value = value[1:]
        if value.endswith("\n"):
            value = value[:-1]
        declared = _declared_type(props.get(pname), unions)
        if declared == "string":
            args[pname] = value
        else:
            try:
                args[pname] = json.loads(value)
            except ValueError:
                args[pname] = value
    return ToolCall(name=name, arguments=args)


DSML = "｜DSML｜"
_DSML_ATTR = re.compile(r'(\w+)="([^"]*)"')


class DsmlRewriter:
    """DeepSeek-V4.1's tool calls (DSML: `<｜DSML｜ calls>` around `<｜DSML｜ invoke name="N">` blocks of
    `<｜DSML｜ parameter name="K" string="true|false">V</｜DSML｜ parameter>`) rewritten, as they stream, into GLM's form
    (`<tool_call>N<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>`) for OutputParser.  A tag split across
    deltas is held until it is whole; the whitespace between the tags of a calls block is dropped.  A value is passed
    as written; string="true" is JSON-quoted so the parser preserves the model's
    string-vs-JSON flag independently of the tool's schema."""

    def __init__(self):
        self.buf = ""
        self.in_calls = self.in_param = self.in_invoke = False
        self._pv = None                     # (#030) a parameter value's quoted-call decision state
        self.parameter_text = ""
        self.parameter_string = False

    @staticmethod
    def _esc(s: str) -> str:
        """s as JSON string content - character by character, so pieces of a value escape to the whole's escape
        (issue #403) - with `<` as \\u003c (see _tag)."""
        return json.dumps(s, ensure_ascii=False)[1:-1].replace("<", "\\u003c")

    CLOSER = "</" + DSML + " parameter>"    # the only structural token inside a value

    _OP_PARAM = "<" + DSML + " parameter"
    _OP_INVOKE = "<" + DSML + " invoke"
    _CL_INVOKE = "</" + DSML + " invoke>"

    def _find_tag(self, s: str, tag: str, start: int = 0) -> int:
        """The next complete `tag` opener at/after start (-1: none): the character after the tag's
        name must end it (a space, or the tag's '>'), so "<｜DSML｜ parameters" is not one."""
        i = s.find(tag, start)
        while i >= 0:
            nxt = s[i + len(tag):i + len(tag) + 1]
            if nxt and not (nxt.isspace() or nxt == ">"):
                i = s.find(tag, i + 1)
                continue
            return i
        return -1

    def _count_region(self, s: str):
        """The parameter openers and closers of s (its positions kept for the closers)."""
        opens = []
        p = self._find_tag(s, self._OP_PARAM)
        while p >= 0:
            opens.append(p)
            p = self._find_tag(s, self._OP_PARAM, p + 1)
        closes = []
        c = s.find(self.CLOSER)
        while c >= 0:
            closes.append(c)
            c = s.find(self.CLOSER, c + len(self.CLOSER))
        return opens, closes

    def _param_value_step(self):
        """(#030) One decision inside a parameter value: a chunk of the value's data, or None when
        nothing can be decided yet (a partial tag or an undecided quoted call is held).  The value
        ends at its first parameter closer - unless that closer is inside a quoted call: an invoke
        opener whose closing tag follows, whose region is parameter-balanced and whose value still
        closes after the pair (a quoted call is a nested block only as a whole; a lone invoke or
        parameter tag stays literal data, the conformance tests' reference rule)."""
        buf = self.buf
        if self._pv is None:
            inv = self._find_tag(buf, self._OP_INVOKE)
            c1 = buf.find(self.CLOSER)
            if inv >= 0 and (c1 < 0 or inv < c1):
                # a quoted call may start here: everything up to the closer after it is data under
                # every reading - stream it, counting the region's parameters as it goes
                self._pv = {"held": False, "opens": []}
                return self._stream_counted(None)
            if c1 >= 0:
                data, self.buf = buf[:c1], buf[c1 + len(self.CLOSER):]
                return self._plain(data) + self._close()
            return self._hold_tail()
        if not self._pv["held"]:
            # the invoke opener is behind us; the value's data streams while its closer is awaited
            return self._stream_counted(None)
        # held at the value's candidate closer: the quoted call's own closer decides its meaning
        q = buf.find(self._CL_INVOKE)
        if q < 0:
            return None                     # (held: the value's data is out; this waits for the pair)
        extra_opens, extra_closes = self._count_region(buf[:q])
        opens = len(self._pv["opens"]) + len(extra_opens)
        closes = len(extra_closes)   # (the held closer itself is buf[0]: already among them)
        q_end = q + len(self._CL_INVOKE)
        post = buf.find(self.CLOSER, q_end)
        if closes <= opens and post < 0:
            return None        # (balanced: a nested reading needs the value's own closer after the
                               #  pair - it may still be streaming; the value's data is out already)
        if closes <= opens and post >= 0:
            # a quoted whole call: everything through its closing tag is the value's own data
            data, self.buf = buf[:q_end], buf[q_end:]
            self._pv = None
            return self._plain(data)
        # not a quoted call: the value ends at its first closer not matched by an opener - the held
        # one when no opener precedes it, else the first unmatched one after (the rest, from the
        # value's closer on, is top-level structure again: the outer call goes on to read it)
        if not self._pv["opens"]:
            self.buf = buf[len(self.CLOSER):]
            self._pv = None
            return self._close()
        depth = len(self._pv["opens"]) - 1  # (the held closer matched the last opener before it)
        for c in extra_closes:
            if depth == 0:
                data, self.buf = buf[:c], buf[c + len(self.CLOSER):]
                self._pv = None
                return self._plain(data) + self._close()
            depth -= 1
        # every closer matched inside the region but the value never closes after the pair: the
        # region is the value's data after all (the outer call's own closer is still to come)
        data, self.buf = buf[:q_end], buf[q_end:]
        self._pv = None
        return self._plain(data)

    def _stream_counted(self, _):
        """Stream the value's data up to (not including) its first parameter closer, counting the
        parameter openers passed (their distances from the closer are kept); hold the closer."""
        buf = self.buf
        c1 = buf.find(self.CLOSER)
        if c1 >= 0:
            head = buf[:c1]
            opens, _ = self._count_region(head)
            self._pv["opens"] += opens
            self.buf = buf[c1:]
            self._pv["held"] = True
            chunk = self._plain(head)
            return chunk or None
        # no closer yet: hold a suffix that may still grow into the closer or a DSML tag (an opener
        # straddling the hold is counted once, whole, when it streams past - never twice: the count
        # and the data take the same emitted span)
        head = buf
        hold = 0
        k = head.rfind("<")
        while k >= 0:
            tail = head[k:]
            if ">" not in tail and (self.CLOSER.startswith(tail) or self._OP_INVOKE.startswith(tail)
                                    or tail.startswith("<" + DSML)):
                hold = len(tail)
                break
            k = head.rfind("<", 0, k)
        emit, self.buf = head[:len(head) - hold], head[len(head) - hold:]
        opens, _ = self._count_region(emit)
        self._pv["opens"] += opens
        chunk = self._plain(emit)
        return chunk or None

    def _hold_tail(self):
        buf = self.buf
        hold = 0
        k = buf.rfind("<")
        while k >= 0:
            tail = buf[k:]
            if ">" not in tail and (self.CLOSER.startswith(tail) or self._OP_INVOKE.startswith(tail)
                                    or tail.startswith("<" + DSML)):
                hold = len(tail)
                break
            k = buf.rfind("<", 0, k)
        if len(buf) > hold:
            data, self.buf = buf[:len(buf) - hold], buf[len(buf) - hold:]
            return self._plain(data)
        return None

    def feed(self, text: str) -> str:
        self.buf += text
        out = []
        while self.buf:
            if self.in_param:
                # (#030) Inside a parameter value the reference decoder's rule reads until the first closing
                # tag - which flattened a nested call quoted in the value into the outer call's arguments.
                # A quoted call is a nested block only as a whole: an "<｜DSML｜ invoke" opener pairs with a
                # closing invoke tag AFTER it whose region is parameter-balanced (every parameter closer in
                # it matched by an opener of its own - the outer value's own closer is what makes a lone
                # invoke or parameter tag, as the conformance tests have it, literal data instead).
                moved = self._param_value_step()
                if moved is None:
                    break                    # nothing decided: a partial tag is held in self.buf
                out.append(moved)
                continue
            i = self.buf.find("<")
            if i < 0:
                out.append(self._plain(self.buf))
                self.buf = ""
                break
            if i > 0:
                out.append(self._plain(self.buf[:i]))
                self.buf = self.buf[i:]
            opener = next((o for o in ("<" + DSML, "</" + DSML) if self.buf.startswith(o)), None)
            if opener is None:
                if any(o.startswith(self.buf) for o in ("<" + DSML, "</" + DSML)):
                    break                                   # could still become a tag: hold it
                out.append(self._plain("<"))
                self.buf = self.buf[1:]
                continue
            j = self.buf.find(">")
            if j < 0:
                break                                       # the tag is not whole yet
            tag, self.buf = self.buf[:j + 1], self.buf[j + 1:]
            out.append(self._tag(tag, opener.startswith("</"), tag[len(opener):-1]))
        return "".join(out)

    def finish(self) -> str:
        tail = ""
        if self._pv is not None and self._pv.get("held") and self.buf.startswith(self.CLOSER):
            # (a quoted call the stream ended inside: the closer held on to is the value's own;
            #  the tags after it go through the scanner, as feed's own loop would take them)
            self.buf = self.buf[len(self.CLOSER):]
            self._pv = None
            tail = self._close() + self.feed("")
        rest, self.buf = self.buf, ""
        return tail + self._plain(rest)

    def _close(self) -> str:
        """The parameter's closing tag: end the value - a streamed string's closing quote (its pieces went
        out as they were written), or a raw value whole, escaped (see _tag)."""
        self.in_param = False
        if self.parameter_string:
            self.parameter_text = ""
            return '"' + ARG_VAL_END
        value = self.parameter_text.replace("<", "\\u003c")
        self.parameter_text = ""
        return value + ARG_VAL_END

    def _plain(self, s: str) -> str:
        if self.in_param:
            if self.parameter_string:    # a string value goes out as it is written (issue #403: a long file's
                return self._esc(s)      # content held to its closing tag left clients without data for minutes)
            self.parameter_text += s
            return ""
        return "" if self.in_calls and not self.in_param and not s.strip() else s

    def _tag(self, tag: str, closing: bool, body: str) -> str:
        kind = body.split(None, 1)[0] if body.strip() else ""
        if self.in_param and not (closing and kind == "parameter"):
            # Like the reference decoder, only the parameter's closing tag is
            # structural here. Other DSML tags can be literal argument data.
            return self._plain(tag)
        attrs = dict(_DSML_ATTR.findall(body))
        if kind == "calls":
            self.in_calls = not closing
            if closing and self.in_invoke:
                self.in_invoke = False
                return CALL_END
            return ""
        if kind == "invoke":
            if closing:
                if not self.in_invoke:
                    return ""
                self.in_invoke = False
                return CALL_END
            # (#030) an invoke left open when the next one opens: the first call ends there (made
            # good), not swallowed - the model losing a closing tag must not lose the call after it
            out = CALL_END if self.in_invoke else ""
            self.in_invoke = True
            return out + CALL_START + attrs.get("name", "")
        if kind == "parameter":
            if closing and not self.in_param:
                return ""    # (#030) a stray closer: the value already ended at an earlier one (the
                             #  model wrote one closer too many), as an unclosed invoke's is dropped
            self.in_param = not closing
            if closing:
                # A JSON string can contain a literal legacy parser delimiter
                # (e.g. a tool writing an XML example). JSON's Unicode escape
                # keeps those values intact across this internal rewrite.
                # (a string value: its quotes around the pieces _plain sent as they came)
                value = '"' if self.parameter_string else self.parameter_text.replace("<", "\\u003c")
                self.parameter_text = ""
                return value + ARG_VAL_END
            self.parameter_string = attrs.get("string") == "true"
            self.parameter_text = ""
            return ARG_KEY + attrs.get("name", "") + ARG_KEY_END + ARG_VAL + ('"' if self.parameter_string else "")
        return tag


MINIMAX_NS = "]<]minimax[>["
MM_THINK, MM_THINK_END = "<mm:think>", "</mm:think>"
THINK_AGAIN = "\x00think\x00"   # MinimaxRewriter -> OutputParser: a reasoning block opens (never in model text)
THINK_CLOSE = "\x00/think\x00"  # GlimmerRewriter -> OutputParser: a reasoning block closes (never in model text)


def may_be_string(schema, defs: dict | None = None, seen: frozenset = frozenset()) -> bool:
    """Whether a JSON schema admits a string (llama.cpp's common_chat_schema::may_be_string): "type" "string" or a
    list holding it, an anyOf / oneOf with such an alternative, an allOf whose every constraining part admits one, a
    string enum value or const, a "$ref" into defs (a cycle: no).  A schema without a type admits anything and is not
    taken as a string - its value is read as JSON when it parses."""
    if not isinstance(schema, dict):
        return False
    t = schema.get("type")
    if t == "string" or (isinstance(t, list) and "string" in t):
        return True
    for key in ("anyOf", "oneOf"):
        if any(may_be_string(s, defs, seen) for s in schema.get(key) or []):
            return True
    parts = [s for s in schema.get("allOf") or [] if isinstance(s, dict) and s]
    if parts and all(may_be_string(s, defs, seen) for s in parts):
        return True
    if any(isinstance(v, str) for v in schema.get("enum") or []) or isinstance(schema.get("const"), str):
        return True
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref not in seen:
        name = ref.rsplit("/", 1)[-1]
        return may_be_string((defs or {}).get(name), defs, seen | {ref})
    return False


class MinimaxRewriter:
    """MiniMax-M3.1's output rewritten, as it streams, into what OutputParser reads (DeepSeek's path: GLM's tool-call
    form with JSON values).  `<mm:think>` opens reasoning: THINK_AGAIN for the parser, which drops it while it is
    in the reasoning already and goes back into it after an answer part (MiniMax thinks again between tool calls and
    text: that is reasoning, not answer text); `</mm:think>` is </think>.  Tool calls - `NS<tool_call>` around `NS<invoke name="N">` blocks of `NS<K>V NS</K>` (NS =
    ]<]minimax[>[), a value that holds `NS<k>` elements being an object (or, all `item`, an array) - become
    `<tool_call>N<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>` with V JSON: a string parameter (the
    tool's schema admits a string: may_be_string, a nullable string or a union with one included) JSON-quoted piece
    by piece as it streams, any other value whole at its end (a nested one as the object / array it spells, a plain
    one as JSON when it parses - a number, a boolean - else as a string).  A tag split across deltas is held until it
    is whole."""

    MARKS = (MINIMAX_NS, MM_THINK, MM_THINK_END)

    def __init__(self, tools: list[dict] | None = None):
        self.types = {}
        for t in tools or []:
            f = t.get("function", t)
            params = f.get("parameters") or {}
            props = params.get("properties") or {}
            defs = {**(params.get("definitions") or {}), **(params.get("$defs") or {})}
            self.types[f.get("name")] = {k: may_be_string(v, defs) for k, v in props.items()}
        self.buf = ""
        self.in_calls = False
        self.call = None             # the invoke's tool name
        self.key = None              # the parameter whose value is being read
        self.depth = 0
        self.vtext = ""
        self.vstring = self.vnested = False

    @staticmethod
    def _esc(s: str) -> str:
        return json.dumps(s, ensure_ascii=False)[1:-1].replace("<", "\\u003c")

    def feed(self, text: str) -> str:
        self.buf += text
        out = []
        while self.buf:
            hits = [i for i in (self.buf.find(m) for m in self.MARKS) if i >= 0]
            if not hits:
                keep = max((n for m in self.MARKS for n in range(1, len(m)) if self.buf.endswith(m[:n])), default=0)
                out.append(self._plain(self.buf[:len(self.buf) - keep]))
                self.buf = self.buf[len(self.buf) - keep:]
                break
            i = min(hits)
            if i:
                out.append(self._plain(self.buf[:i]))
                self.buf = self.buf[i:]
            if self.buf.startswith(MM_THINK) or self.buf.startswith(MM_THINK_END):
                end = self.buf.startswith(MM_THINK_END)
                tag = MM_THINK_END if end else MM_THINK
                self.buf = self.buf[len(tag):]
                out.append(self._plain(tag) if self.key is not None else ("</think>" if end else THINK_AGAIN))
                continue
            rest = self.buf[len(MINIMAX_NS):]
            if not rest:
                break                                   # what follows the namespace token: not here yet
            if not rest.startswith("<"):
                out.append(self._plain(MINIMAX_NS))
                self.buf = rest
                continue
            j = rest.find(">")
            if j < 0:
                break                                   # the tag is not whole yet
            tag, self.buf = rest[:j + 1], rest[j + 1:]
            out.append(self._tag(tag))
        return "".join(out)

    def finish(self) -> str:
        rest, self.buf = self.buf, ""
        out = self._plain(rest)
        if self.key is not None:
            out += self._close_value()
        if self.call is not None:
            out += "</tool_call>"
            self.call = None
        return out

    def _plain(self, s: str) -> str:
        if not s:
            return ""
        if self.key is not None:
            if self.vstring and not self.vnested:
                return self._esc(s)
            self.vtext += s
            return ""
        if self.in_calls:
            return ""                                   # (between the calls' tags: whitespace)
        return s

    def _tag(self, tag: str) -> str:
        closing = tag.startswith("</")
        body = tag[2:-1] if closing else tag[1:-1]
        name = body.split(None, 1)[0] if body.strip() else ""
        if self.key is not None:                         # inside a value: only its own closing tag ends it
            if closing and name == self.key and self.depth == 0:
                return self._close_value()
            if self.vstring:
                return self._esc(MINIMAX_NS + tag)       # (a string: the tags are its text)
            self.depth += -1 if closing else 1
            self.vnested = True
            self.vtext += MINIMAX_NS + tag
            return ""
        if name == "tool_call":
            self.in_calls = not closing
            return ""
        if name == "invoke":
            if closing:
                self.call = None
                return "</tool_call>"
            m = re.search(r'name="([^"]*)"', body)
            self.call = m.group(1) if m else ""
            return "<tool_call>" + self.call
        if self.call is not None and not closing:
            self.key, self.depth, self.vtext, self.vnested = name, 0, "", False
            self.vstring = (self.types.get(self.call) or {}).get(name) is True
            return "<arg_key>" + name + "</arg_key><arg_value>" + ('"' if self.vstring else "")
        return self._plain(MINIMAX_NS + tag)

    def _close_value(self) -> str:
        if self.vstring:
            v = '"'
        elif self.vnested:
            v = json.dumps(self._parse(self.vtext), ensure_ascii=False).replace("<", "\\u003c")
        else:
            v = json.dumps(self._scalar(self.vtext), ensure_ascii=False).replace("<", "\\u003c")
        self.key = None
        return v + "</arg_value>"

    @staticmethod
    def _scalar(text: str):
        t = text.strip()
        if t in ("true", "false", "null") or re.fullmatch(r"-?\d+(\.\d+)?([eE][-+]?\d+)?", t):
            return json.loads(t)
        return text

    def _parse(self, text: str):
        """The XML a nested value spells (NS<k>..NS</k> elements) -> an object, or an array when every one is `item`;
        text without elements -> a scalar."""
        items, pos, open_tag = [], 0, MINIMAX_NS + "<"
        while True:
            a = text.find(open_tag, pos)
            if a < 0:
                break
            b = text.find(">", a + len(open_tag))        # (past the namespace token's own '>')
            if b < 0:
                break
            name = text[a + len(open_tag):b]
            if name.startswith("/"):
                pos = b + 1
                continue
            # its matching close, past nested elements of the same name
            depth, k, close, opener = 1, b + 1, MINIMAX_NS + "</" + name + ">", MINIMAX_NS + "<" + name + ">"
            while depth:
                c, o = text.find(close, k), text.find(opener, k)
                if c < 0:
                    c = len(text)
                    depth = 0
                    break
                if 0 <= o < c:
                    depth, k = depth + 1, o + len(opener)
                else:
                    depth, k = depth - 1, c + len(close)
            inner = text[b + 1:c]
            items.append((name, self._parse(inner)))
            pos = c + len(close)
        if not items:
            return self._scalar(text)
        if all(n == "item" for n, _ in items):
            return [v for _, v in items]
        return {n: v for n, v in items}


INKLING_EFFORT = ("none", "minimal", "low", "medium", "high", "xhigh", "max")   # (its template's effort_map)


def inkling_messages(messages: list[dict]) -> list[dict]:
    """The messages as Inkling 2's template takes them: a tool call's arguments an object (it refuses a JSON string),
    no None content, a developer message a system one, reasoning as reasoning_content."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("content") is None:
            m["content"] = ""
        if m.get("role") == "developer":
            m["role"] = "system"
        if m.get("reasoning") and not m.get("reasoning_content"):
            m["reasoning_content"] = m["reasoning"]
        if m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                tc = copy.deepcopy(tc)
                fn = tc.setdefault("function", {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        fn["arguments"] = json.loads(args) if args.strip() else {}
                    except ValueError:
                        fn["arguments"] = {"_raw": args}
                elif args is None:
                    fn["arguments"] = {}
                calls.append(tc)
            m["tool_calls"] = calls
        out.append(m)
    return out


INK_THINK, INK_TEXT, INK_CALL = "<|content_thinking|>", "<|content_text|>", "<|content_invoke_tool_json|>"
INK_MODEL, INK_END, INK_EOS = "<|message_model|>", "<|end_message|>", "<|content_model_end_sampling|>"
INK_OTHER_TEXT = ("<|content_tool_error|>", "<|content_invoke_tool_text|>")
# Inkling 2, thinking off with the answer's text segment opened by the prompt (InklingRewriter's `note`): how much of
# that first segment is held while it may still be the model's note of its reasoning.  A longer one is the answer's.
IK2_NOTE_MAX = 1024
# ... and how such a note opens: the model writes it in English, about the request ("The user is asking ...", "The
# user wants ..."), whatever the conversation's language - every note recorded or sampled so far.  A first segment
# that opens any other way is the answer's own text and goes out with its first piece, so an answer's first token
# waits for nothing but the prompt; one that opens as a note does is held as above.
IK2_NOTE_OPENINGS = ("The user",)


def ik2_may_be_note(text: str) -> bool:
    """Whether a first text segment that reads `text` so far may still be the model's note of its reasoning: nothing
    but blanks yet, or what stands there opens as a note does (or is still the beginning of such an opening)."""
    t = text.lstrip()
    return not t or any(t.startswith(o) or o.startswith(t) for o in IK2_NOTE_OPENINGS)


class InklingRewriter:
    """Inkling 2's output rewritten, as it streams, into what OutputParser reads (DeepSeek's and MiniMax's path: GLM's
    tool-call form with JSON values).  The model writes typed segments: <|content_thinking|> opens reasoning
    (THINK_AGAIN), <|content_text|> (and the tool-error / text-invoke kinds) opens answer text (</think> while
    reasoning is open), and a tool call is <|message_model|>NAME<|content_invoke_tool_json|>{"name": .., "args": {..}}
    <|end_message|>, which goes out as <tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>..</tool_call> with V
    JSON.  The call streams as it is written (_stream): <tool_call>NAME once the name and the opening of "args" are
    there, then each argument - a string value piece by piece (OutputParser's "jstr" path sends those pieces on as the
    call's tool_args), any other value once it is whole - so a client sees a long file being written instead of a
    reasoning that seems to have stalled for minutes.  A body of any other shape goes out whole at its end, as before.
    What stands between segments (the tool's name after <|message_model|>, <|end_message|>) is dropped.  A mark split
    across deltas is held until it is whole.

    `note` (thinking off, the prompt opened the answer's text segment: the server's IK2_TEXT_PREFILL): at effort 0 the
    model - the original too - may still reason first, in that text segment, then close it and answer in a message of
    its own: "The user is asking ... Paris.<|end_message|><|message_model|><|content_text|>Paris".  The first text
    segment is held while it may be that note.  Another model message after it makes it the reasoning, read as with
    thinking on (open until the next segment: </think> at its text, THINK_AGAIN never twice, a call closes it).  The
    answer's end, a line break in it or IK2_NOTE_MAX characters make it the answer's text, as it always was (release()
    lets it go early) - and so does an opening no note has (ik2_may_be_note): an answer that does not begin as a note
    does streams from its first token.  The answer's text is the same either way; only when it goes out differs."""

    MARKS = (INK_THINK, INK_TEXT, INK_CALL, INK_MODEL, INK_END, INK_EOS) + INK_OTHER_TEXT

    def __init__(self, thinking: bool = True, note: bool = False):
        self.buf = ""
        self.mode = "lead"           # lead (before any segment) | think | text | name | call | between
        self.open = thinking         # the parser is in its reasoning state (it starts there when thinking)
        self.name = ""
        self.body = ""
        self.streamed_calls = 0      # calls that went out as they were written (_stream)
        self.armed = bool(note) and not thinking   # (the first segment, if it is text, is held: see the docstring)
        self.note = None             # that segment's text while it is held, else None
        self.noted = False           # a held segment went out as the reasoning
        self._reset_stream()

    def release(self) -> str:
        """The held segment (`note`) as the answer's text - "" when none is held; nothing is held after it."""
        self.armed = False
        held, self.note = self.note, None
        return held or ""

    def _reset_stream(self):
        self.sp = 0                  # how much of self.body the streaming scan has consumed
        self.st = "head"             # head -> akey -> acolon -> aval -> astr -> ... -> after | off (whole at its end) | broken
        self.streamed = False        # <tool_call>NAME has gone out: the call is being streamed
        self.akey = ""               # the argument whose value comes next
        self.esc = False             # (astr) the last character was a backslash

    def feed(self, text: str) -> str:
        self.buf += text
        out = []
        while self.buf:
            hits = [(i, m) for m in self.MARKS for i in (self.buf.find(m),) if i >= 0]
            if not hits:
                keep = max((n for m in self.MARKS for n in range(1, len(m)) if self.buf.endswith(m[:n])), default=0)
                out.append(self._text(self.buf[:len(self.buf) - keep]))
                self.buf = self.buf[len(self.buf) - keep:]
                break
            i, m = min(hits)
            if i:
                out.append(self._text(self.buf[:i]))
            self.buf = self.buf[i + len(m):]
            out.append(self._mark(m))
        return "".join(out)

    def _text(self, s: str) -> str:
        if self.mode == "name":
            self.name += s
            return ""
        if self.mode == "call":
            self.body += s
            return self._stream()
        if self.mode == "lead":      # (no segment opened: a model that answers plainly)
            self.mode = "text" if s.strip() else "lead"
            if self.mode == "text":
                self.armed = False   # (no segment of its own to hold)
            return (self._close() + s) if self.mode == "text" else ""
        if self.note is not None and self.mode == "text":
            # (the held segment: a line break, IK2_NOTE_MAX or an opening no note has makes it the answer's text)
            self.note += s
            done = "\n" in s or len(self.note) >= IK2_NOTE_MAX or not ik2_may_be_note(self.note)
            return self.release() if done else ""
        return s if self.mode in ("think", "text") else ""

    def _close(self) -> str:
        if self.open:
            self.open = False
            return "</think>"
        return ""

    def _mark(self, m: str) -> str:
        if self.note is not None:
            if m == INK_END:
                self.mode = "between"  # (still held: what comes next decides)
                return ""
            if m == INK_MODEL:
                # another model message after the held segment: that segment was the model's reasoning, open until
                # the next segment closes it (its text, a call) - as with thinking on
                held, self.note, self.noted, self.open = self.note, None, True, True
                self.mode, self.name = "name", ""
                return THINK_AGAIN + held
            return self.release() + self._mark(m)   # (any other mark: the held text is the answer's, as before)
        if self.armed and m != INK_MODEL:
            self.armed = False         # (the prompt's own opening: its message, then its text segment - held)
            if m == INK_TEXT:
                self.mode, self.note = "text", ""
                return self._close()
        if m == INK_THINK:
            self.mode = "think"
            if self.open:
                return ""
            self.open = True
            return THINK_AGAIN
        if m == INK_TEXT or m in INK_OTHER_TEXT:
            self.mode = "text"
            return self._close()
        if m == INK_MODEL:
            self.mode, self.name = "name", ""
            return ""
        if m == INK_CALL:
            self.mode, self.body = "call", ""
            self._reset_stream()
            return ""
        out = self._end_call(final=False) if self.mode == "call" else ""
        self.mode = "between"          # <|end_message|> / the end of sampling: the segment is over
        return out

    def finish(self) -> str:
        """The end of the answer: a mark's partial text held back is text; a call still open goes out as far as it is
        whole (an unfinished one as its text - or, already streaming, left open for OutputParser.finish, which ends a
        call that was announced the way it ends any model's)."""
        rest, self.buf = self.buf, ""
        out = self._text(rest) + self.release()   # (a segment still held: the answer's text, as before)
        if self.mode == "call":
            out += self._end_call(final=True)
            self.mode = "between"
        return out

    # The streaming scan of a call body (see the class docstring).  It starts on the usual shape only - the name first,
    # then , "args": and its opening brace; on anything else the body waits for its end and _call reads it whole.
    _HEAD = re.compile(r'\s*\{\s*"name"\s*:\s*"((?:[^"\\]|\\.)*)"')
    _ARGS_OPEN = re.compile(r'\s*,\s*"args"\s*:\s*\{')
    _STR = re.compile(r'"(?:[^"\\]|\\.)*"')
    _WS = " \t\r\n"

    def _stream(self) -> str:
        b, out = self.body, []
        dec = json.JSONDecoder()
        while True:
            if self.st == "head":
                m = self._HEAD.match(b)
                if m is None:
                    if len(b) > 256 or (b.lstrip() and not b.lstrip().startswith("{")):
                        self.st = "off"          # not the usual head: the whole body at its end
                    return ""
                a = self._ARGS_OPEN.match(b, m.end())
                if a is None:
                    if len(b) - m.end() > 32:    # (', "args": {' is far shorter: another shape)
                        self.st = "off"
                    return ""
                name = json.loads('"' + m.group(1) + '"') or self.name.strip()
                if not name:
                    self.st = "off"
                    return ""
                out.append(self._close() + CALL_START + name)
                self.streamed, self.sp, self.st = True, a.end(), "akey"
                self.streamed_calls += 1
            elif self.st == "akey":
                while self.sp < len(b) and (b[self.sp] in self._WS or b[self.sp] == ","):
                    self.sp += 1
                if self.sp >= len(b):
                    break
                if b[self.sp] == "}":
                    self.sp += 1
                    self.st = "after"
                    break
                k = self._STR.match(b, self.sp)
                if k is None:
                    if b[self.sp] != '"':
                        self.st = "broken"
                    break                        # (a key still arriving)
                try:
                    self.akey = json.loads(k.group())
                except ValueError:
                    self.st = "broken"
                    break
                self.sp, self.st = k.end(), "acolon"
            elif self.st == "acolon":
                while self.sp < len(b) and b[self.sp] in self._WS:
                    self.sp += 1
                if self.sp >= len(b):
                    break
                if b[self.sp] != ":":
                    self.st = "broken"
                    break
                self.sp, self.st = self.sp + 1, "aval"
            elif self.st == "aval":
                while self.sp < len(b) and b[self.sp] in self._WS:
                    self.sp += 1
                if self.sp >= len(b):
                    break
                head = ARG_KEY + self.akey + ARG_KEY_END + ARG_VAL
                if b[self.sp] == '"':            # a string: its JSON goes out as it is written
                    out.append(head + '"')
                    self.sp, self.st, self.esc = self.sp + 1, "astr", False
                    continue
                try:                             # anything else whole, once what ends a member follows it: "1500" may
                    v, e = dec.raw_decode(b, self.sp)   # still become 1500.5, "tr" true (a prefix decodes, or fails)
                except ValueError:
                    break
                j = e
                while j < len(b) and b[j] in self._WS:
                    j += 1
                if j >= len(b) or b[j] not in ",}":
                    break
                out.append(head + json.dumps(v, ensure_ascii=False).replace("<", "\\u003c") + ARG_VAL_END)
                self.sp, self.st = e, "akey"
            elif self.st == "astr":
                j, esc = self.sp, self.esc
                while j < len(b):
                    c = b[j]
                    if esc:
                        esc = False
                    elif c == "\\":
                        esc = True
                    elif c == '"':
                        break
                    j += 1
                # "<" only ever stands in a string: as \u003c it can never be read as the start of a tag
                out.append(b[self.sp:j].replace("<", "\\u003c"))
                self.esc = esc
                if j >= len(b):
                    self.sp = j
                    break
                out.append('"' + ARG_VAL_END)
                self.sp, self.st = j + 1, "akey"
            else:                                # after / off / broken: nothing more streams
                break
        return "".join(out)

    def _end_call(self, final: bool) -> str:
        """The call's segment is over (<|end_message|>, or the end of the answer when `final`)."""
        if not self.streamed:
            return self._call()                  # the whole body, as before: a call, or its text
        out = self._stream()
        if final:
            return out                           # (cut off inside: OutputParser.finish closes the announced call)
        if self.st == "astr":
            out += '"' + ARG_VAL_END             # (the message ended inside a string: it ends there)
        return out + CALL_END

    def _call(self) -> str:
        try:
            j = json.loads(self.body)
            name = (j.get("name") if isinstance(j, dict) else None) or self.name.strip()
            args = (j.get("args") if isinstance(j, dict) else None) or {}
            if not name or not isinstance(args, dict):
                raise ValueError(self.body)
        except ValueError:
            return self._close() + self.body   # (not a call the parser can read: its text, as the answer's)
        val = lambda v: json.dumps(v, ensure_ascii=False).replace("<", "\\u003c")   # ("<" occurs in strings only)
        return (self._close() + CALL_START + name +
                "".join(ARG_KEY + k + ARG_KEY_END + ARG_VAL + val(v) + ARG_VAL_END for k, v in args.items()) + CALL_END)


NC_THINK, NC_THINK_END = "[THINK]", "[/THINK]"
NC_CALL, NC_ARGS = "[TOOL_CALLS]", "[ARGS]"


class NemoChonkRewriter:
    """NemoChonk / Mistral 5 output rewritten, as it streams, into what OutputParser reads:
    `[THINK]...[/THINK]` -> `THINK_AGAIN ... </think>` (when `token_only_end` is False; in Service._answer,
    real special tokens drive THINK_AGAIN / close_reasoning so literal quoted tags stay text), and
    `[TOOL_CALLS]NAME[ARGS]{...}` -> `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>`.
    JSON object arguments stream piece-by-piece as InklingRewriter does; tags split across deltas are held."""

    _STR = re.compile(r'"(?:[^"\\]|\\.)*"')
    _WS = " \t\r\n"

    def __init__(self, thinking: bool = False, token_only_end: bool = False):
        self.token_only_end = token_only_end
        self.marks = (NC_CALL, THINK_AGAIN) if token_only_end else (NC_CALL, NC_THINK, NC_THINK_END)
        self.mode = "think" if thinking else "text"   # text | think | name | call
        self.open = bool(thinking)
        self.buf = ""
        self.name = ""
        self.body = ""
        self._reset_stream()

    def _reset_stream(self):
        self.sp = 0
        self.st = "head"     # head -> akey -> acolon -> aval -> astr -> ... -> done | broken
        self.streamed = False
        self.akey = ""
        self.esc = False

    def _close(self) -> str:
        if self.open:
            self.open = False
            return "</think>"
        return ""

    def close_reasoning(self) -> str:
        """Service._answer closed reasoning on the real [/THINK] token."""
        self.mode = "text"
        self.open = False
        rest, self.buf = self.buf, ""
        return rest

    def feed(self, text: str) -> str:
        if self.token_only_end and self.mode == "think":
            return text
        self.buf += text
        out = []
        while self.buf:
            if self.mode == "think":
                i = self.buf.find(NC_THINK_END)
                if i < 0:
                    hold = max((n for n in range(1, len(NC_THINK_END)) if self.buf.endswith(NC_THINK_END[:n])), default=0)
                    keep = len(self.buf) - hold
                    if keep > 0:
                        out.append(self.buf[:keep])
                        self.buf = self.buf[keep:]
                    break
                if i:
                    out.append(self.buf[:i])
                self.buf = self.buf[i + len(NC_THINK_END):]
                self.mode = "text"
                out.append(self._close())
                continue
            if self.mode == "name":
                a = self.buf.find(NC_ARGS)
                c = self.buf.find(NC_CALL)
                if c >= 0 and (a < 0 or c < a):
                    out.append(self._close() + NC_CALL + self.name + self.buf[:c])
                    self.name = ""
                    self.buf = self.buf[c + len(NC_CALL):]
                    continue
                if a < 0:
                    hold = max((n for m in (NC_ARGS, NC_CALL) for n in range(1, len(m)) if self.buf.endswith(m[:n])),
                               default=0)
                    keep = len(self.buf) - hold
                    if keep > 0:
                        self.name += self.buf[:keep]
                        self.buf = self.buf[keep:]
                    break
                self.name = (self.name + self.buf[:a]).strip()
                self.buf = self.buf[a + len(NC_ARGS):]
                self.mode, self.body = "call", ""
                self._reset_stream()
                continue
            if self.mode == "call":
                self.body += self.buf
                self.buf = ""
                out.append(self._stream())
                break
            hits = [(i, m) for m in self.marks for i in (self.buf.find(m),) if i >= 0]
            if not hits:
                hold = max((n for m in self.marks for n in range(1, len(m)) if self.buf.endswith(m[:n])), default=0)
                keep = len(self.buf) - hold
                if keep > 0:
                    out.append(self.buf[:keep])
                    self.buf = self.buf[keep:]
                break
            i, m = min(hits)
            if i:
                out.append(self.buf[:i])
            self.buf = self.buf[i + len(m):]
            if m == THINK_AGAIN:
                self.mode = "think"
                self.open = True
                out.append(THINK_AGAIN)
                if self.token_only_end:
                    rest, self.buf = self.buf, ""
                    out.append(rest)
                    break
            elif m == NC_THINK:
                self.mode = "think"
                if not self.open:
                    self.open = True
                    out.append(THINK_AGAIN)
            elif m == NC_THINK_END:
                out.append(self._close())
            elif m == NC_CALL:
                self.mode, self.name = "name", ""
        return "".join(out)

    def _open_call(self) -> str:
        if not self.streamed:
            self.streamed = True
            return self._close() + CALL_START + self.name
        return ""

    @staticmethod
    def _json_incomplete(b: str, sp: int, err: json.JSONDecodeError, final: bool) -> bool:
        """True only when `b[sp:]` could still become valid JSON as more text streams in."""
        if final:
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

    def finish(self) -> str:
        rest, self.buf = self.buf, ""
        out = []
        while True:
            if self.mode == "name":
                self.mode = "text"
                out.append(self._close() + NC_CALL + self.name + rest)
                break
            if self.mode == "call":
                if rest:
                    self.body += rest
                    rest = ""
                snap = (self.name, self.body, self.sp, self.st, self.streamed)
                out.append(self._stream(final=True))
                if self.mode != "call" or (self.name, self.body, self.sp, self.st, self.streamed) != snap:
                    continue
                if not self.streamed:
                    self.mode = "text"
                    out.append(self._close() + NC_CALL + self.name + NC_ARGS + self.body)
                    self.body = ""
                    break
                if self.st == "astr":
                    out.append('"' + ARG_VAL_END)
                if self.st != "done":
                    out.append(CALL_END)
                self.mode = "text"
                self.body = ""
                break
            if rest:
                out.append(rest)
            break
        return "".join(out)

    def _stream(self, final: bool = False) -> str:
        b, out = self.body, []
        dec = json.JSONDecoder(strict=False)
        while True:
            if self.st == "head":
                while self.sp < len(b) and b[self.sp] in self._WS:
                    self.sp += 1
                if self.sp >= len(b):
                    break
                if b[self.sp] != "{":
                    out.append(self._close() + NC_CALL + self.name + NC_ARGS)
                    self.buf = b[self.sp:] + self.buf
                    self.body = ""
                    self.mode = "text"
                    break
                self.sp, self.st = self.sp + 1, "akey"
            elif self.st == "akey":
                while self.sp < len(b) and (b[self.sp] in self._WS or b[self.sp] == ","):
                    self.sp += 1
                if self.sp >= len(b):
                    break
                if b[self.sp] == "}":
                    self.sp += 1
                    out.append(self._open_call() + CALL_END)
                    self.buf = b[self.sp:] + self.buf
                    self.body = ""
                    self.mode = "text"
                    self.st = "done"
                    break
                k = self._STR.match(b, self.sp)
                if k is None:
                    if b[self.sp] != '"':
                        self.st = "broken"
                        continue
                    break
                try:
                    self.akey = json.loads(k.group())
                except ValueError:
                    self.st = "broken"
                    continue
                self.sp, self.st = k.end(), "acolon"
            elif self.st == "acolon":
                while self.sp < len(b) and b[self.sp] in self._WS:
                    self.sp += 1
                if self.sp >= len(b):
                    break
                if b[self.sp] != ":":
                    self.st = "broken"
                    continue
                self.sp, self.st = self.sp + 1, "aval"
            elif self.st == "aval":
                while self.sp < len(b) and b[self.sp] in self._WS:
                    self.sp += 1
                if self.sp >= len(b):
                    break
                head = ARG_KEY + self.akey + ARG_KEY_END + ARG_VAL
                if b[self.sp] == '"':
                    out.append(self._open_call() + head + '"')
                    self.sp, self.st, self.esc = self.sp + 1, "astr", False
                    continue
                try:
                    v, e = dec.raw_decode(b, self.sp)
                except json.JSONDecodeError as err:
                    if self._json_incomplete(b, self.sp, err, final):
                        break
                    self.st = "broken"
                    continue
                except ValueError:
                    self.st = "broken"
                    continue
                # Containers ([...], {...}) are self-delimited once raw_decode succeeds; primitives (numbers,
                # booleans, null) wait for a delimiter unless the stream has ended (final=True).
                if b[self.sp] not in "[{":
                    j = e
                    while j < len(b) and b[j] in self._WS:
                        j += 1
                    if not final and j >= len(b):
                        break
                    if j < len(b) and b[j] not in ",}" and not b[j:].startswith(NC_CALL):
                        if not final and (NC_CALL.startswith(b[j:]) or
                                          (j == e and b[self.sp] in "-0123456789" and b[j] in ".eE")):
                            break
                        self.st = "broken"
                        continue
                out.append(self._open_call() + head + json.dumps(v, ensure_ascii=False).replace("<", "\\u003c") + ARG_VAL_END)
                self.sp, self.st = e, "akey"
            elif self.st == "astr":
                j, esc = self.sp, self.esc
                while j < len(b):
                    c = b[j]
                    if esc:
                        esc = False
                    elif c == "\\":
                        esc = True
                    elif c == '"':
                        break
                    j += 1
                out.append(b[self.sp:j].replace("<", "\\u003c"))
                self.esc = esc
                if j >= len(b):
                    self.sp = j
                    break
                out.append('"' + ARG_VAL_END)
                self.sp, self.st = j + 1, "akey"
            elif self.st == "broken":
                if self.streamed:
                    out.append(CALL_END)
                else:
                    out.append(self._close() + NC_CALL + self.name + NC_ARGS + b[:self.sp])
                self.buf = b[self.sp:] + self.buf
                self.body = ""
                self.mode = "text"
                self.st = "done"
                break
            else:
                break
        if self.mode == "text" and self.buf:
            # Continue scanning any tail after '}' (e.g. a second [TOOL_CALLS] or trailing text)
            tail, self.buf = self.buf, ""
            out.append(self.feed(tail))
        return "".join(out)


class GlimmerRewriter:
    """Muse Glimmer 1.5 recipient-routed ATEM output rewritten, as it streams, into what OutputParser reads:
    `to=self<|message|>...<|eom|>` -> `THINK_AGAIN ... </think>`,
    `to=user|commentary<|message|>...<|eom|>/<|eot|>` -> content text,
    `to=<tool><|message|><atem:function_calls><atem:invoke name="N"><atem:parameter name="K">V</atem:parameter>...</atem:invoke></atem:function_calls>` ->
    `<tool_call>N<arg_key>K</arg_key><arg_value>JSON_V</arg_value>...</tool_call>`.
    Schema-aware coercion keeps string parameter values verbatim (preserving whitespace) and parses scalars/JSON
    for non-string parameters; unclosed/malformed ATEM falls back cleanly to plain content."""

    _HDR_START = re.compile(r"^[ \t\r\n]*<\|start\|>assistant[ \t\r\n]+to=([^\s<]+)<\|message\|>")
    _HDR_START_PLAIN = re.compile(r"^[ \t\r\n]*<\|start\|>assistant<\|message\|>")
    _HDR_BARE = re.compile(r"^[ \t\r\n]*to=([^\s<]+)<\|message\|>")
    _HDR_MSG_ONLY = re.compile(r"^[ \t\r\n]*<\|message\|>")
    _INVOKE_OPEN_RE = re.compile(r'<atem:invoke\s+name="[^"]*"\s*>')
    _INVOKE_RE = re.compile(r'<atem:invoke\s+name="([^"]*)"\s*>(.*?)</atem:invoke>', re.DOTALL)
    _PARAM_RE = re.compile(r'<atem:parameter\s+name="([^"]*)"\s*>(.*?)</atem:parameter>', re.DOTALL)
    _TURN_MARKS = ("<|eom|>", "<|eot|>", "<|start|>")
    _TEXT_MARKS = ("<|eom|>", "<|eot|>", "<|start|>", "<atem:function_calls>")
    _ATEM_OPEN = "<atem:function_calls>"
    _ATEM_CLOSE = "</atem:function_calls>"

    def __init__(self, thinking: bool = False, tools: list[dict] | None = None):
        self.has_tools = bool(tools)
        self.types: dict[str, dict[str, bool]] = {}
        for t in tools or []:
            f = t.get("function", t) if isinstance(t, dict) else {}
            if not isinstance(f, dict):
                continue
            params = f.get("parameters") or {}
            props = params.get("properties") or {}
            defs = {**(params.get("definitions") or {}), **(params.get("$defs") or {})}
            self.types[f.get("name", "")] = {k: may_be_string(v, defs) for k, v in props.items()}
        self.mode = "think" if thinking else "header"   # header | think | text | tool
        self.open = bool(thinking)
        self.in_atem = False
        self.atem_emitted = False
        self.tool_from_text = False
        self.fence = ""
        self.line = ""
        self.buf = ""

    def _reset_fence(self) -> None:
        self.fence = ""
        self.line = ""

    def _track_text(self, s: str) -> None:
        for ch in s:
            if ch == "\n":
                stripped = self.line.lstrip(" ")
                if len(self.line) - len(stripped) <= 3:
                    if not self.fence:
                        if stripped.startswith("```"):
                            n = len(stripped) - len(stripped.lstrip("`"))
                            if "`" not in stripped[n:]:
                                self.fence = "`" * n
                        elif stripped.startswith("~~~"):
                            n = len(stripped) - len(stripped.lstrip("~"))
                            self.fence = "~" * n
                    else:
                        c = self.fence[0]
                        if stripped.startswith(self.fence) and stripped.rstrip(" \t\r").lstrip(c) == "":
                            self.fence = ""
                self.line = ""
            elif len(self.line) < 64:
                self.line += ch

    @staticmethod
    def _is_partial_header(ls: str) -> bool:
        if not ls:
            return True
        if any(tok.startswith(ls) for tok in (
                "<|eom|>", "<|eot|>", "<|start|>assistant to=",
                "<|start|>assistant<|message|>", "to=", "<|message|>")):
            return True
        if (ls.startswith("<|start|>assistant") or ls.startswith("to=")) and \
                "<|message|>" not in ls and "\n" not in ls and len(ls) < 160:
            return True
        return False

    def _close(self) -> str:
        if self.open:
            self.open = False
            return THINK_CLOSE
        return ""

    @staticmethod
    def _hold(text: str, marks: tuple[str, ...]) -> int:
        keep = 0
        for m in marks:
            lim = min(len(text), len(m) - 1)
            for k in range(lim, keep, -1):
                if text.endswith(m[:k]):
                    keep = k
                    break
        return keep

    def _coerce(self, tool_name: str, key: str, raw: str) -> str:
        tmap = self.types.get(tool_name)
        is_str = tmap.get(key, False) if tmap is not None else False
        if is_str:
            return json.dumps(raw, ensure_ascii=False)
        s = raw.strip()
        if s:
            try:
                v = json.loads(s)
                if not (isinstance(v, float) and not math.isfinite(v)):
                    return json.dumps(v, ensure_ascii=False)
            except ValueError:
                pass
        return json.dumps(raw, ensure_ascii=False)

    def _emit_invoke(self, name: str, body: str) -> str:
        tname = html.unescape(name)
        parts = [CALL_START, tname]
        for pm in self._PARAM_RE.finditer(body):
            k = html.unescape(pm.group(1))
            v = self._coerce(tname, k, pm.group(2)).replace("<", "\\u003c")
            parts.append(ARG_KEY + k + ARG_KEY_END + ARG_VAL + v + ARG_VAL_END)
        parts.append(CALL_END)
        return "".join(parts)

    def _enter_recipient(self, recip: str) -> str:
        if recip == "self":
            self.mode = "think"
            if not self.open:
                self.open = True
                return THINK_AGAIN
            return ""
        out = self._close()
        if recip in ("user", "commentary") or not self.has_tools:
            self.mode = "text"
            self._reset_fence()
        else:
            self.mode = "tool"
            self.in_atem = False
            self.atem_emitted = False
            self.tool_from_text = False
        return out

    def _find_first(self, marks: tuple[str, ...]) -> tuple[int, str]:
        best_i, best_m = -1, ""
        for m in marks:
            i = self.buf.find(m)
            if i >= 0 and (best_i < 0 or i < best_i):
                best_i, best_m = i, m
        return best_i, best_m

    def feed(self, text: str) -> str:
        if not text:
            return ""
        self.buf += text
        out: list[str] = []
        while self.buf:
            if self.mode == "header":
                ls = self.buf.lstrip(" \t\r\n")
                if ls.startswith("<|eom|>"):
                    self.buf = ls[7:]
                    continue
                if ls.startswith("<|eot|>"):
                    self.buf = ls[7:]
                    continue
                m = self._HDR_START.match(self.buf)
                if m:
                    self.buf = self.buf[m.end():]
                    out.append(self._enter_recipient(m.group(1)))
                    continue
                m = self._HDR_START_PLAIN.match(self.buf)
                if m:
                    self.buf = self.buf[m.end():]
                    out.append(self._enter_recipient("user"))
                    continue
                m = self._HDR_BARE.match(self.buf)
                if m:
                    self.buf = self.buf[m.end():]
                    out.append(self._enter_recipient(m.group(1)))
                    continue
                m = self._HDR_MSG_ONLY.match(self.buf)
                if m:
                    self.buf = self.buf[m.end():]
                    out.append(self._enter_recipient("user"))
                    continue
                # Hold while buffer can still complete a turn marker or recipient header.
                if not ls:
                    if len(self.buf) < 16:
                        break
                elif self._is_partial_header(ls):
                    break
                out.append(self._close())
                self._reset_fence()
                if ls.startswith("<|start|>"):
                    # Consume the literal <|start|> as plain text before switching to text mode,
                    # otherwise text mode immediately bounces back to header mode on the same token.
                    cut = len(self.buf) - len(ls) + 9
                    chunk = self.buf[:cut]
                    self._track_text(chunk)
                    out.append(chunk)
                    self.buf = self.buf[cut:]
                self.mode = "text"
            elif self.mode == "think":
                i, mk = self._find_first(self._TURN_MARKS)
                if i < 0:
                    keep = self._hold(self.buf, self._TURN_MARKS)
                    if len(self.buf) > keep:
                        out.append(self.buf[:len(self.buf) - keep])
                        self.buf = self.buf[len(self.buf) - keep:]
                    break
                if i:
                    out.append(self.buf[:i])
                out.append(self._close())
                self.buf = self.buf[i + (0 if mk == "<|start|>" else len(mk)):]
                self.mode = "header"
            elif self.mode == "text":
                marks = self._TEXT_MARKS if self.has_tools else self._TURN_MARKS
                i, mk = self._find_first(marks)
                if i < 0:
                    keep = self._hold(self.buf, marks)
                    if len(self.buf) > keep:
                        chunk = self.buf[:len(self.buf) - keep]
                        self._track_text(chunk)
                        out.append(chunk)
                        self.buf = self.buf[len(self.buf) - keep:]
                    break
                if i:
                    chunk = self.buf[:i]
                    self._track_text(chunk)
                    out.append(chunk)
                if mk == self._ATEM_OPEN:
                    if self.fence:
                        self._track_text(self._ATEM_OPEN)
                        out.append(self._ATEM_OPEN)
                        self.buf = self.buf[i + len(self._ATEM_OPEN):]
                        continue
                    self.buf = self.buf[i:]
                    self.mode = "tool"
                    self.in_atem = False
                    self.atem_emitted = False
                    self.tool_from_text = True
                else:
                    self.buf = self.buf[i + (0 if mk == "<|start|>" else len(mk)):]
                    self.mode = "header"
            else:  # self.mode == "tool"
                if not self.in_atem:
                    ls = self.buf.lstrip(" \t\r\n")
                    if not ls:
                        break
                    if ls.startswith(self._ATEM_OPEN):
                        self.buf = ls[len(self._ATEM_OPEN):]
                        self.in_atem = True
                        self.atem_emitted = False
                        continue
                    if ls.startswith("<|eom|>") or ls.startswith("<|eot|>"):
                        self.buf = ls[7:]
                        self.mode = "header"
                        continue
                    if ls.startswith("<|start|>"):
                        self.buf = ls
                        self.mode = "header"
                        continue
                    if any(tok.startswith(ls) for tok in (self._ATEM_OPEN, "<|eom|>", "<|eot|>", "<|start|>")):
                        break
                    self.mode = "text"
                    self._reset_fence()
                    continue
                ci = self.buf.find(self._ATEM_CLOSE)
                m = self._INVOKE_RE.search(self.buf)
                ti, tmk = self._find_first(self._TURN_MARKS)
                if m and (ci < 0 or m.start() < ci) and (ti < 0 or m.end() <= ti):
                    pre = self.buf[:m.start()]
                    if pre.strip():
                        out.append(pre)
                    out.append(self._emit_invoke(m.group(1), m.group(2)))
                    self.atem_emitted = True
                    self.buf = self.buf[m.end():]
                    continue
                if ci >= 0 and (ti < 0 or ci < ti):
                    # Do not close on a literal </atem:function_calls> inside an unclosed <atem:invoke>.
                    if self._INVOKE_OPEN_RE.search(self.buf, 0, ci) is not None:
                        if ti < 0:
                            break
                    else:
                        pre = self.buf[:ci]
                        if not self.atem_emitted and (pre.strip() or self.tool_from_text):
                            lit = self._ATEM_OPEN + pre + self._ATEM_CLOSE
                            if self.tool_from_text:
                                self._track_text(lit)
                            out.append(lit)
                        elif pre.strip():
                            if self.tool_from_text:
                                self._track_text(pre)
                            out.append(pre)
                        self.buf = self.buf[ci + len(self._ATEM_CLOSE):]
                        self.in_atem = False
                        self.atem_emitted = False
                        self.mode = "text" if self.tool_from_text else "header"
                        self.tool_from_text = False
                        continue
                if ti >= 0:
                    pre = self.buf[:ti]
                    if not self.atem_emitted:
                        out.append(self._ATEM_OPEN + pre)
                    elif pre:
                        out.append(pre)
                    self.buf = self.buf[ti + (0 if tmk == "<|start|>" else len(tmk)):]
                    self.in_atem = False
                    self.atem_emitted = False
                    self.tool_from_text = False
                    self.mode = "header"
                    continue
                break
        return "".join(out)

    def finish(self) -> str:
        out: list[str] = []
        if self.mode == "think":
            if self.buf:
                out.append(self.buf)
            out.append(self._close())
        elif self.mode == "header":
            ls = self.buf.lstrip(" \t\r\n")
            if ls and not self._is_partial_header(ls):
                out.append(self.buf)
            out.append(self._close())
        else:
            out.append(self._close())
            if self.in_atem and not self.atem_emitted:
                out.append(self._ATEM_OPEN + self.buf)
            elif self.buf:
                out.append(self.buf)
        self.buf = ""
        self.in_atem = False
        self.atem_emitted = False
        self.tool_from_text = False
        self._reset_fence()
        return "".join(out)


class OutputParser:
    """Incremental parser of the model's text. Feed deltas; get events. A tag split across deltas is held back
    until it is complete, so clients never see `<tool_` or `</thi`."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 dsml: bool = False, strict_tools: bool = False, single_tool: bool = False, minimax: bool = False,
                 token_only_end: bool = False, unions: bool = False, inkling: bool = False,
                 inkling_note: bool = False, quoted_think_end: bool = False, qwen4: bool = False,
                 reject_tool_protocol: bool = False, nemochonk: bool = False, glimmer: bool = False):
        self.state = "reasoning" if thinking else "content"
        # token_only_end: the vocabulary has the end of thinking as a token (DeepSeek's), so only that token closes the
        # reasoning - the text "</think>" in it does not (a model that quotes the tag while it talks about it, as in
        # the server's own code, would have its reasoning cut there and spill into the answer).  The server closes it
        # through close_reasoning(), at the token.  A template that spells the end as text (GLM's, Qwen's) keeps the
        # text search.
        self.token_only_end = token_only_end
        self.quoted_think_end = quoted_think_end
        self._think_tail = ""
        self.late_close = False   # (#1286) armed by the server when it closed the thinking at its budget
        self.reject_tool_protocol = reject_tool_protocol
        self.unions = unions   # GLM-5.3 (glm_dsa): a parameter whose schema allows a string stays one (_declared_type)
        # DeepSeek-V4.1's tool calls, read as GLM's (DsmlRewriter); MiniMax-M3.1's the same way (MinimaxRewriter):
        # both send JSON values, so the parser takes them without the tools' schemas
        self.dsml = DsmlRewriter() if dsml else MinimaxRewriter(tools) if minimax else \
            InklingRewriter(thinking, note=inkling_note) if inkling else \
            NemoChonkRewriter(thinking, token_only_end=token_only_end) if nemochonk else \
            GlimmerRewriter(thinking, tools=tools) if glimmer else None
        self.buf = ""
        self._call_resume = 0        # where the CALL_END search in call state resumes (see _feed)
        self.lead = False
        self.schemas = {} if dsml or minimax or inkling or nemochonk or glimmer else {t.get("name"): t for t in tools or []}
        # stream_tools: a tool call is also reported while it is being written - "tool_start" (its name and id) as
        # soon as the name is known, then "tool_args" pieces of its JSON arguments (string parameters character by
        # character; other types whole, once complete) - before the final "tool_call".  Without it, a client sees
        # nothing until the call is complete, which for a large file write can be many minutes.
        self.stream_tools = stream_tools
        self.strict_tools, self.single_tool, self.finished = strict_tools, single_tool, False
        # the answer text that has gone out, followed to tell a call from a quoted one (Strata #1058): the open code
        # fence, the current line, and the backticks of the current paragraph
        self.fence, self.line, self.ticks = "", "", 0
        self.implied: list[str] = []     # calls whose left-out end tags were made good, one line each, for the log
        self.malformed: list[str] = []   # the bodies of calls that did not parse (#613), for the server's log
        # Qwen4 (qwen4moe): its answer read by its rules (qwen4moe_chat.ParseRules) - white space after <think> and
        # </think> skipped (the prompt's own <think></think> too, thinking off), a <tool_call> ends the reasoning as
        # </think> does, calls only with tools and only in Qwen's XML form, each value up to "\n</parameter>\n" and
        # typed by its schema.  Its calls always stream (the final arguments are the streamed ones)
        self.q4 = qwen4moe_chat.ParseRules(tools) if qwen4 else None
        self._q4_fresh = bool(qwen4 and thinking)   # (the reasoning's start: its white space is not reasoning)
        if self.q4 is not None:
            self.stream_tools, self.lead = True, not thinking
        self._reset_scan()

    def _track(self, text: str) -> str:
        """Follow answer text that goes out (see fence above).  Returns the text."""
        parts = text.split("\n")
        for k, part in enumerate(parts):
            if k < len(parts) - 1:
                line, self.line = self.line + part, ""
                s = line.lstrip()
                if self.fence:
                    if s.startswith(self.fence * 3):
                        self.fence = ""
                elif s[:3] in ("```", "~~~") and (s[0] * 3) not in s[3:]:
                    self.fence = s[0]
                elif not s:
                    self.ticks = 0
                else:
                    self.ticks += line.count("`")
            else:
                self.line += part
        return text

    def _in_code(self) -> bool:
        """The answer so far leaves the next character inside a code fence or inline code."""
        return bool(self.fence) or (self.ticks + self.line.count("`")) % 2 == 1

    def in_code_after(self, text: str) -> bool:
        """Would `text` - the text held back from the stop-marker scan, which has not been fed yet - leave the next
        character inside code?  The scan runs before feed(), so _in_code() alone is the state before this piece.  Tracks
        it on a copy of the state and restores (the answer's own tracking sees the text only in feed)."""
        snap = (self.fence, self.line, self.ticks)
        try:
            self._track(text)
            return self._in_code()
        finally:
            self.fence, self.line, self.ticks = snap

    @property
    def holding(self) -> bool:
        """Inkling 2, thinking off: the answer's first text segment is held while it may be the model's note of its
        reasoning (InklingRewriter's `note`)."""
        return isinstance(self.dsml, InklingRewriter) and self.dsml.note is not None

    @property
    def noted(self) -> bool:
        """... and a held segment went out as the reasoning (another model message followed it)."""
        return isinstance(self.dsml, InklingRewriter) and self.dsml.noted

    def release(self) -> list[Event]:
        """A held segment (holding) goes out now, as the answer's text - where the server ends or judges the answer
        before finish() (the loop guard's stop, an engine error).  [] when nothing is held."""
        if self.finished or not self.holding:
            return []
        return self._feed(self.dsml.release())

    @property
    def call_opened(self) -> bool:
        """A tool call is being read (its body): inside one, even quoted markers are the call's text."""
        return self.state == "call"

    def _reset_scan(self):
        self.sp = 0                  # how much of self.buf (the call body) the scanner has consumed
        self.ss = "name"             # name -> between -> str|raw -> ... -> done; GLM's form also: -> wait
        self.scall = None            # the ToolCall being streamed (its id is reused by the final event)
        self.sfirst = True
        self.sval_started = False
        self.sdeclared = {}
        self.sunknown = None
        self.sgiven = set()          # the parameters this call has given so far (GLM's form)
        self.sopen = []              # ... and the declared ones it has not: only one of them can start a next pair
        self.sskip = 0               # a value that is emitted whole: no start of a pair before this offset in it
        self.spairs = 0              # how many pairs of this call the scanner has started
        self.svstart = 0             # where the value being read starts in self.buf
        self.swait = ""              # "str" | "raw": what the value was when the scanner went to "wait"
        self.glm = False             # the call is in GLM's form (NAME<arg_key>..), not Qwen's (<function=NAME>..)
        self.vend = "</parameter>"   # what ends the value being streamed
        self.sfinal = False          # the body in self.buf is complete (its </tool_call> arrived, or the output ended)
        if self.q4 is not None:      # (Qwen4: the value's end, its kind, the arguments' JSON as streamed)
            self.vend, self.skind, self.sparts = qwen4moe_chat.VALUE_END, None, []

    def _start_call(self, name: str, out: list, args) -> None:
        self.scall = ToolCall(name=name, arguments={})
        if self.dsml is not None and "::" in name:
            self.scall.namespace = name.split("::", 1)[0]
        parameters = (self.schemas.get(name) or {}).get("parameters") or {}
        props = parameters.get("properties") or {}
        self.sdeclared = {k: _declared_type(v, self.unions) for k, v in props.items()} if self.q4 is None else \
            self.q4.params(name)
        self.scheck_unknown = (self.reject_tool_protocol and bool(props)
                               and parameters.get("additionalProperties", False) is False
                               and not parameters.get("patternProperties"))
        out.append(Event("tool_start", call=self.scall))
        args("{")

    def _raw_prefix(self, value) -> str:
        if self.sunknown is None:
            return ""
        name, prefix = self.sunknown
        self.sunknown = None
        if isinstance(value, str) and _TOOL_PROTOCOL_MARKUP.search(value):
            raise ValueError("Generated tool call does not match the expected arguments: "
                             f"undeclared field {name[:80]!r} contains serialized tool markup")
        return prefix

    def _scan(self) -> list[Event]:
        """Advance the streaming view of the call body in self.buf (see stream_tools)."""
        out = []

        def args(s):
            if s:
                out.append(Event("tool_args", s, call=self.scall))
                if self.q4 is not None:
                    self.sparts.append(s)
        while True:
            rest = self.buf[self.sp:]
            if self.ss == "name":
                lead = rest.lstrip()
                if not lead or FUNC_START.startswith(lead):
                    return out          # which form it is: not known yet
                if lead.startswith(FUNC_START):
                    a = rest.find(FUNC_START)
                    b = rest.find(">", a + len(FUNC_START))
                    if b < 0:
                        return out
                    self._start_call(rest[a + len(FUNC_START):b], out, args)
                    self.sp += b + 1
                    self.ss = "between"
                elif self.q4 is not None:
                    self.ss = "bad"     # (Qwen4 calls only in Qwen's form: this one is the answer's text)
                    return out
                else:
                    # GLM: the name runs to the first tag (or the line's end); until one has arrived it may go on
                    b = min((i for i in (rest.find("<"), rest.find("\n", len(rest) - len(lead))) if i >= 0),
                            default=-1)
                    if b < 0 or not rest[:b].strip():
                        return out      # (no name before a tag: malformed - the whole call's parse says so)
                    self._start_call(rest[:b].strip(), out, args)
                    self.sp += b
                    self.glm, self.vend, self.ss = True, ARG_VAL_END, "between"
            elif self.ss == "between" and self.glm:
                stripped = rest.lstrip()
                if not stripped.startswith(ARG_KEY):
                    return out          # the next pair still arriving (or the call's end: the caller closes it)
                k1 = stripped.find(ARG_KEY_END)
                if k1 < 0:
                    return out
                after = stripped[k1 + len(ARG_KEY_END):]
                v0 = len(after) - len(after.lstrip())
                if not after[v0:].startswith(ARG_VAL):
                    return out
                pname = stripped[len(ARG_KEY):k1].strip()
                self.sgiven.add(pname)
                self.sopen, self.sskip = [n for n in self.sdeclared if n not in self.sgiven], 0
                prefix = ("" if self.sfirst else ",") + json.dumps(pname) + ":"
                if self.scheck_unknown and pname not in self.sdeclared:
                    # Wait for the value before sending an undeclared field to the client.
                    self.sunknown = (pname, prefix)
                else:
                    args(prefix)
                self.sfirst = False
                self.sp += (len(rest) - len(stripped)) + k1 + len(ARG_KEY_END) + v0 + len(ARG_VAL)
                self.spairs, self.svstart = self.spairs + 1, self.sp
                if self.sdeclared.get(pname) == "string":
                    args('"')
                    self.ss, self.sval_started = "str", True     # GLM's values are written as they are
                elif self.dsml is not None:   # DeepSeek's: a string="true" value arrives JSON-quoted, piece by piece
                    self.ss, self.sval_started = "jstr", False
                else:
                    self.ss = "raw"
            elif self.ss == "between":
                stripped = rest.lstrip()
                self.sp += len(rest) - len(stripped)
                if stripped.startswith("<parameter="):
                    b = stripped.find(">")
                    if b < 0:
                        return out
                    pname = stripped[11:b]
                    args(("" if self.sfirst else ",") + json.dumps(pname) + ":")
                    self.sfirst = False
                    self.sp += b + 1
                    if self.sdeclared.get(pname) == "string":
                        args('"')
                        self.ss, self.sval_started = "str", False
                    else:
                        self.ss = "raw"
                        if self.q4 is not None:
                            self.skind = self.sdeclared.get(pname)
                elif stripped.startswith("</function>"):
                    args("}")
                    self.sp += len("</function>")
                    self.ss = "done"
                elif self.q4 is not None and stripped.startswith(CALL_END):
                    args("}")           # (Qwen4: the call's end without </function> closes it too)
                    self.ss = "done"
                else:
                    return out          # a tag still arriving (or trailing text): wait
            elif self.ss == "str":
                if not self.sval_started:
                    if not rest or (self.q4 is not None and rest == "\r"):
                        return out               # (Qwen4: a lone \r may be the first half of the value's line end)
                    if self.q4 is not None and rest.startswith("\r\n"):
                        self.sp += 2             # (the value's leading line end is not part of it, Windows or not)
                        rest = rest[2:]
                    elif rest[0] == "\n":
                        self.sp += 1
                        rest = rest[1:]
                    self.sval_started = True
                end, end_len = self._value_end(rest)
                cut, known = (_implied_value_end(rest if end < 0 else rest[:end], self.sopen,
                                                 final=end >= 0 or self.sfinal) if self.glm else (-1, True))
                if cut >= 0 and known:               # the start of a next pair inside the value: GLM left the end tag
                    if cut:                          # out, or the value quotes one - decided on the whole body ("wait")
                        args(json.dumps(rest[:cut])[1:-1])
                        self.sp += cut
                    self.ss, self.swait = "wait", "str"
                    continue
                if end >= 0:
                    value = rest[:end]
                    if value.endswith("\n") and not self.glm and self.q4 is None:
                        value = value[:-1]
                    args(json.dumps(value)[1:-1] + '"')
                    self.sp += end + end_len
                    self.ss = "between"
                    continue
                # (GLM: also the start of a next pair, and the call's own end after a last value without its end tag.
                # A complete body has nothing more to wait for: all of it is the value's.)
                safe = (cut if cut >= 0 else len(rest) if self.glm and self.sfinal else len(rest) - self._hold(
                    rest, self._value_holds() + ((ARG_KEY, CALL_END) if self.glm else ())))
                if safe > 0 and rest[safe - 1] == "\n" and not self.glm and self.q4 is None:   # may be the newline before </parameter>
                    safe -= 1
                if safe > 0:
                    args(json.dumps(rest[:safe])[1:-1])
                    self.sp += safe
                return out
            elif self.ss == "wait":
                # The value in hand holds the start of a pair of a parameter not given yet.  Whether the model left
                # an end tag out or the value quotes a pair is decided on the whole body, by the rule the call's own
                # parse uses (glm_pairs), so nothing more goes out before the body is complete - then all at once.
                if not self.sfinal or not self._resolve_wait(args):
                    return out
            elif self.ss == "jstr":
                # DsmlRewriter's value: JSON string content between quotes as it is written (its closing quote comes
                # with the end tag), or a string="false" value whole.  A value that is not complete yet is a string's:
                # its pieces go out as they are (issue #403); one that arrives complete takes the raw path.
                end = rest.find(self.vend)
                if end >= 0 and self.sval_started:
                    args(rest[:end])                 # (its last piece and the closing quote)
                    self.sp += end + len(self.vend)
                    self.ss = "between"
                    continue
                if end >= 0:
                    self.ss = "raw"
                    continue
                if not rest or (not self.sval_started and rest[0] != '"'):
                    return out                       # (a string="false" value: complete at its end tag)
                args(rest)
                self.sp += len(rest)
                self.sval_started = True
                return out
            elif self.ss == "raw":
                end, end_len = self._value_end(rest)
                seen = rest if end < 0 else rest[:end]
                cut, known = (_implied_value_end(seen, self.sopen, final=end >= 0 or self.sfinal,
                                                 accept=_complete_before, start=self.sskip)
                              if self.glm else (-1, True))
                if cut < 0:                          # every start in `seen` is ruled out for good
                    self.sskip = max(self.sskip, len(seen) - len(ARG_KEY) + 1)
                if cut >= 0 and known:               # (as for a string value)
                    self.ss, self.swait = "wait", "raw"
                    continue
                if end < 0:
                    return out
                value = rest[:end]
                if self.q4 is not None:     # (Qwen4: the value's last newline is its end's; the schema types it)
                    if value.startswith("\r\n"):        # (the line end that opens it, Windows or not)
                        value = value[2:]
                    elif value.startswith("\n"):
                        value = value[1:]
                    v = self.q4.value(value, self.skind)
                    args(json.dumps(v, ensure_ascii=False))
                    self.sp += end + end_len
                    self.ss = "between"
                    continue
                if not self.glm:
                    if value.startswith("\n"):
                        value = value[1:]
                    if value.endswith("\n"):
                        value = value[:-1]
                try:
                    v = json.loads(value)
                except ValueError:
                    v = value
                args(self._raw_prefix(v) + json.dumps(v, ensure_ascii=False))
                self.sp += end + len(self.vend)
                self.ss = "between"
            else:
                return out

    def _resolve_wait(self, args) -> bool:
        """The body is complete and the scanner waits inside a value ("wait"): the rest of the arguments, from the
        whole body's pairs.  False: the body does not parse (the caller closes the call as written so far)."""
        props = ((self.schemas.get(self.scall.name) or {}).get("parameters") or {}).get("properties") or {}
        try:
            pairs, _, _ = glm_pairs(self.buf, props, self.unions)
        except MalformedToolCall:
            return False
        sent = self.buf[self.svstart:self.sp]        # what of the value in hand has gone out (a string's start)
        if len(pairs) < self.spairs or not pairs[self.spairs - 1][1].startswith(sent):
            return False

        def whole(key, value):
            if self.sdeclared.get(key) != "string":
                try:
                    value = json.loads(value)
                except ValueError:
                    pass
            return value, json.dumps(value, ensure_ascii=False)
        key, value = pairs[self.spairs - 1]
        if self.swait == "str":
            args(json.dumps(value[len(sent):])[1:-1] + '"')
        else:
            v, text = whole(key, value)
            args(self._raw_prefix(v) + text)         # (an undeclared field's name was held back until now)
        for key, value in pairs[self.spairs:]:
            v, text = whole(key, value)
            prefix = "," + json.dumps(key) + ":"
            if self.scheck_unknown and key not in self.sdeclared:
                self.sunknown = (key, prefix)        # the same check an undeclared field gets when it streams
                prefix = self._raw_prefix(v)
            args(prefix + text)
        self.spairs, self.sp, self.ss = len(pairs), len(self.buf), "between"
        return True

    def _close_scan(self) -> list[Event]:
        """A streamed call that ended without a clean </function>: close its JSON so clients can still parse it."""
        out = []
        if self.scall is None or self.ss == "done":
            return out
        tail = ""
        if self.ss == "wait":                         # (a body that does not parse: the rest is the value's, as written)
            rest = self.buf[self.sp:].strip("\n")
            tail += json.dumps(rest)[1:-1] + '"' if self.swait == "str" else self._raw_prefix(rest) + json.dumps(rest)
        elif self.ss == "str" or (self.ss == "jstr" and self.sval_started):
            tail += '"'
        elif self.ss == "raw" and self.q4 is not None:
            tail += json.dumps(self.q4.value(self.q4.value_text(self.buf[self.sp:]), self.skind), ensure_ascii=False)
        elif self.ss == "raw" and self.glm and self.dsml is None:
            rest = self.buf[self.sp:].strip("\n")      # a last value without its end tag: what the call's parse gives
            try:
                v = json.loads(rest)
            except ValueError:
                v = rest
            tail += self._raw_prefix(v) + json.dumps(v, ensure_ascii=False)
        elif self.ss in ("raw", "jstr"):
            value = self.buf[self.sp:].strip("\n")
            tail += self._raw_prefix(value) + json.dumps(value)
        tail += "}"
        out.append(Event("tool_args", tail, call=self.scall))
        if self.q4 is not None:
            self.sparts.append(tail)
        self.ss = "done"
        return out

    def _hold(self, text: str, tags: tuple[str, ...]) -> int:
        """Length of the longest suffix of `text` that is a proper prefix of one of `tags`."""
        best = 0
        for tag in tags:
            for n in range(1, len(tag)):
                if text.endswith(tag[:n]):
                    best = max(best, n)
        return best

    def _value_holds(self) -> tuple[str, ...]:
        """What may end the value being streamed: Qwen4's ends (a Windows line end too) or the one string."""
        return qwen4moe_chat.VALUE_HOLDS if self.q4 is not None else (self.vend,)

    def _value_end(self, rest: str) -> tuple[int, int]:
        """(where the streamed value's end starts in `rest`, the end's length), or (-1, 0): Qwen4 reads a value up to
        the newline before </parameter>, which may be the second half of a Windows line end."""
        if self.q4 is not None:
            return qwen4moe_chat.value_end(rest)
        end = rest.find(self.vend)
        return end, len(self.vend)

    def close_reasoning(self) -> list[Event]:
        """The model's end-of-thinking token arrived: the reasoning ends there (token_only_end parsers; a text template
        closes its own through the text).  Returns the events this close makes, if any."""
        if self.state != "reasoning" or self.finished:
            return []
        tail = self.dsml.close_reasoning() if hasattr(self.dsml, "close_reasoning") else ""
        if tail:
            self.buf += tail
        out = [Event("reasoning", self.buf)] if self.buf else []
        self.buf = ""
        self.state, self.lead = "content", True
        self.fence, self.line, self.ticks = "", "", 0
        return out

    def feed(self, delta: str) -> list[Event]:
        if self.finished:
            return []
        if self.dsml is not None:
            if self.state == "reasoning" and isinstance(self.dsml, DsmlRewriter):
                return self._feed(delta)   # keep the model's own DSML in reasoning (never the GLM rewrite)
            delta = self.dsml.feed(delta)
        return self._feed(delta)

    def _reasoning(self, text: str) -> Event:
        self._think_tail = (self._think_tail + text[-2:])[-2:]
        return Event("reasoning", text)

    def _feed(self, delta: str, *, final: bool = False) -> list[Event]:
        if self.finished:
            return []
        self.buf += delta
        out: list[Event] = []
        while True:
            if self.state == "reasoning" and THINK_AGAIN in self.buf:
                if self.token_only_end:
                    self.buf = self.buf.replace(THINK_AGAIN, "")
                elif self.q4 is None:
                    te = THINK_CLOSE if isinstance(self.dsml, GlimmerRewriter) else THINK_END
                    ti = self.buf.find(te)
                    if ti < 0:
                        self.buf = self.buf.replace(THINK_AGAIN, "")
                    elif THINK_AGAIN in self.buf[:ti]:
                        self.buf = self.buf[:ti].replace(THINK_AGAIN, "") + self.buf[ti:]
            elif self.state == "call" and THINK_AGAIN in self.buf:
                ci = self.buf.find(CALL_END, self._call_resume)
                if ci < 0:
                    self.buf = self.buf.replace(THINK_AGAIN, "")
                    self._call_resume = 0
                elif THINK_AGAIN in self.buf[:ci]:
                    self.buf = self.buf[:ci].replace(THINK_AGAIN, "") + self.buf[ci:]
                    self._call_resume = 0
            if self.state == "reasoning":
                if self.token_only_end:
                    if self.buf:
                        out.append(Event("reasoning", self.buf))
                        self.buf = ""
                    return out
                if self.q4 is not None:
                    if self._q4_fresh:
                        stripped = self.buf.lstrip(qwen4moe_chat.SPACE)
                        if not stripped:
                            self.buf = ""
                            return out
                        self.buf, self._q4_fresh = stripped, False
                    text, self.buf, how = self.q4.reasoning(self.buf)
                    if text:
                        out.append(self._reasoning(text))
                    if how is None:
                        return out
                    self.state, self.lead = "content", how == "think"   # (at a <tool_call>: the call comes next)
                    self.fence, self.line, self.ticks = "", "", 0
                    continue
                think_end = THINK_CLOSE if isinstance(self.dsml, GlimmerRewriter) else THINK_END
                i = self.buf.find(think_end)
                if i < 0:
                    keep = self._hold(self.buf, (think_end,))
                    if len(self.buf) > keep:
                        out.append(self._reasoning(self.buf[:len(self.buf) - keep]))
                        self.buf = self.buf[len(self.buf) - keep:]
                    return out
                if i:
                    out.append(self._reasoning(self.buf[:i]))
                    self.buf = self.buf[i:]
                after = self.buf[len(think_end):]
                if self.quoted_think_end:
                    # GLM can use the same token for a literal and for the protocol boundary.
                    before, quote = self._think_tail[-2:-1], self._think_tail[-1:]
                    if quote in ("`", '"', "'") and (not before or before.isspace() or before in "([{<=:,;"):
                        if not after and not final:
                            return out
                        if after.startswith(quote):
                            out.append(self._reasoning(think_end))
                            self.buf = after
                            continue
                self.buf = after
                self.state, self.lead = "content", True
                self.fence, self.line, self.ticks = "", "", 0
                if isinstance(self.dsml, DsmlRewriter):
                    # (only the DSML rewriter is bypassed while reasoning - its text arrives raw;
                    # the other rewriters were fed all along, their buf is already rewritten)
                    self.buf = self.dsml.feed(self.buf)
            elif self.state == "content":
                if self.lead and self.dsml is None:              # legacy GLM/Qwen newline policy
                    stripped = self.buf.lstrip("\n" if self.q4 is None else qwen4moe_chat.SPACE)
                    if not stripped:
                        self.buf = ""
                        return out
                    self.buf, self.lead = stripped, False
                if self.q4 is not None and not self.q4.calls:   # (Qwen4 without tools: a call's text is text too)
                    if self.buf:
                        out.append(Event("content", self._track(self.buf)))
                        self.buf = ""
                    return out
                m = self.buf.find(THINK_AGAIN)
                if m >= 0 and CALL_START not in self.buf[:m]:
                    # MiniMax thinks again after an answer part: what follows is reasoning until its next </think>
                    text = self.buf[:m].rstrip("\n")
                    if text:
                        out.append(Event("content", self._track(text)))
                    self.buf, self.state = self.buf[m + len(THINK_AGAIN):], "reasoning"
                    continue
                if self.late_close:
                    # #1286: the thinking was closed at its budget mid-work; GLM goes on with the working in the
                    # answer and closes it with a </think> of its own.  That tag (outside a code span, before any
                    # call) ends the late thinking: it is dropped, and a "late_close" event tells the server that the
                    # answer's text so far was thinking (a whole reply moves it there; a stream already sent it)
                    k = self.buf.find(THINK_END)
                    c = self.buf.find(CALL_START)
                    if k >= 0 and (c < 0 or k < c):
                        snap = (self.fence, self.line, self.ticks)
                        self._track(self.buf[:k])
                        in_code = self._in_code()
                        self.fence, self.line, self.ticks = snap
                        if not in_code:
                            if self.buf[:k]:
                                out.append(Event("content", self._track(self.buf[:k])))
                            out.append(Event("late_close"))
                            self.buf, self.late_close = self.buf[k + len(THINK_END):], False
                            self.fence, self.line, self.ticks, self.lead = "", "", 0, True
                            continue
                        out.append(Event("content", self._track(self.buf[:k + len(THINK_END)])))
                        self.buf = self.buf[k + len(THINK_END):]
                        continue
                i = self.buf.find(CALL_START)
                if i < 0:
                    # Hold a partial tag AND the newlines before it: if a tool call follows, they are dropped,
                    # so emitting them early would make streamed and whole outputs differ.
                    j = len(self.buf) - self._hold(self.buf, (CALL_START, THINK_AGAIN, THINK_END) if self.late_close
                                                   else (CALL_START, THINK_AGAIN))
                    while j > 0 and self.buf[j - 1] == "\n" and self.q4 is None:
                        j -= 1
                    if self.q4 is not None:      # (Qwen4: at most two newlines are the separator)
                        j = self.q4.content_safe(self.buf)
                    if j > 0:
                        out.append(Event("content", self._track(self.buf[:j])))
                        self.buf = self.buf[j:]
                    return out
                # Strata #1058: a <tool_call> inside a code fence or inline code of the answer is a quoted example -
                # text, never a call (an example `rm -rf` must not run).  The text before it decides, so streamed and
                # whole outputs agree; one at the top level, mid-sentence too, is a call as before.
                snap = (self.fence, self.line, self.ticks)
                self._track(self.buf[:i])
                in_code = self._in_code()
                self.fence, self.line, self.ticks = snap
                if in_code:
                    out.append(Event("content", self._track(self.buf[:i + len(CALL_START)])))
                    self.buf = self.buf[i + len(CALL_START):]
                    continue
                if self.dsml is not None:
                    prefix = self.buf[:i]
                    if prefix.endswith("\n\n"):
                        prefix = prefix[:-2]
                    if prefix:
                        out.append(Event("content", self._track(prefix)))
                elif self.q4 is not None:
                    prefix = self.q4.before_call(self.buf[:i])
                    if prefix:
                        out.append(Event("content", self._track(prefix)))
                elif i and self.buf[:i].strip():
                    out.append(Event("content", self._track(self.buf[:i].rstrip("\n"))))
                self.buf = self.buf[i + len(CALL_START):]
                self.state = "call"
                self._call_resume = 0
                self.late_close = False   # (#1286: a call came first - a later </think> is not the thinking's)
            elif self.q4 is not None:
                out += self._q4_call()
                if self.state == "call" or self.finished:
                    return out
            else:
                # the body accumulates in buf until the call closes, so searching from 0 every
                # delta is O(body) per token.  In call state buf only grows, and a failed search over
                # L chars rules out every start position up to L - len(CALL_END): resume there.
                i = self.buf.find(CALL_END, self._call_resume)
                if i < 0:
                    self._call_resume = max(0, len(self.buf) - len(CALL_END) + 1)
                complete = True
                if self.stream_tools:
                    if i >= 0:
                        whole, self.buf = self.buf, self.buf[:i]     # scan only the body
                        self.sfinal = True
                        out += self._scan()
                        if self.strict_tools and self.scall is not None:
                            if self.glm:
                                complete = self.ss == "between" and not self.buf[self.sp:].strip()
                            else:
                                complete = self.ss == "done" and not self.buf[self.sp:].strip()
                        if complete or not self.strict_tools:
                            out += self._close_scan()
                        self.buf = whole
                    else:
                        out += self._scan()
                if i < 0:
                    return out
                body = self.buf[:i]
                self.buf = self.buf[i + len(CALL_END):]
                try:
                    call = parse_tool_call(body, self.schemas.get(call_name(body)), self.unions, self.implied)
                except MalformedToolCall as e:
                    # a call that does not parse never fails the whole answer (#613: 24K tokens lost to one): one
                    # already announced goes out as written so far, marked incomplete (as one the output ended
                    # inside); one that never got that far is the answer's text, as the model wrote it.  `malformed`
                    # keeps the body for the server's log
                    self.malformed.append(e.body)
                    if self.scall is not None:
                        rest, self.buf = self.buf, body          # (_close_scan reads the body's unscanned rest)
                        out += self._close_scan()
                        self.buf = rest
                        out.append(Event("tool_call", call=self.scall, complete=False))
                    else:
                        out.append(Event("content", self._track(CALL_START + body + CALL_END)))
                    self._reset_scan()
                    self.state, self.lead = "content", True
                    continue
                if self.dsml is not None and "::" in call.name:
                    call.namespace = call.name.split("::", 1)[0]
                if self.scall is not None:
                    call.id = self.scall.id
                out.append(Event("tool_call", call=call, complete=complete))
                self._reset_scan()
                self.state, self.lead = "content", True
                if self.single_tool and complete:
                    self.buf, self.finished = "", True
                    return out

    def _q4_call(self) -> list[Event]:
        """Qwen4, inside a call: its body streamed as far as it has arrived, and the call ended at the </tool_call> after
        its </function> (one inside a value is the value's text).  A body not in Qwen's form is the answer's text up
        to its </tool_call>, as the model wrote it."""
        out = self._scan()
        if self.ss in ("str", "raw"):
            return out
        i = self.buf.find(CALL_END, 0 if self.ss == "bad" else self.sp)
        if i < 0:
            return out
        body, self.buf = self.buf[:i], self.buf[i + len(CALL_END):]
        if self.scall is None:
            self.malformed.append(body)
            out.append(Event("content", self._track(CALL_START + body + CALL_END)))
            self._reset_scan()
            self.state, self.lead = "content", True
            return out
        complete = self.ss == "done" and not body[self.sp:].strip()
        if complete or not self.strict_tools:
            rest, self.buf = self.buf, body          # (_close_scan reads the body's unscanned rest)
            out += self._close_scan()
            self.buf = rest
        self._q4_arguments()
        out.append(Event("tool_call", call=self.scall, complete=complete or not self.strict_tools))
        self._reset_scan()
        self.state, self.lead = "content", True
        if self.single_tool and complete:
            self.buf, self.finished = "", True
        return out

    def _q4_arguments(self) -> None:
        """Qwen4: a call's arguments are the JSON it streamed (the client's view of the call).  A value that cannot be
        encoded as UTF-8 (a lone surrogate) refuses the call here: the client's messages are written as UTF-8, so
        passing it on could only fail later, mid-answer."""
        try:
            args = json.loads("".join(self.sparts))
        except ValueError:
            return
        if isinstance(args, dict):
            qwen4moe_chat.encodable(json.dumps(args, ensure_ascii=False))
            self.scall.arguments = args

    def finish(self) -> list[Event]:
        """End of generation: flush whatever is held (an unterminated tool call is returned as content)."""
        if self.finished:
            return []
        out = self._feed(self.dsml.finish()) if self.dsml is not None else []
        if self.state == "reasoning" and self.quoted_think_end and self.buf:
            out += self._feed("", final=True)
        if self.finished:
            return out
        if self.state == "call" and self.stream_tools and self.scall is not None:
            self.sfinal = True
            out += self._scan()                 # the output ended inside a call that was already announced
            if not self.strict_tools:
                out += self._close_scan()
            if self.q4 is not None:
                self._q4_arguments()
            out.append(Event("tool_call", call=self.scall, complete=not self.strict_tools))
            self.buf = ""
            self._reset_scan()
            return out
        if self.buf:
            if self.strict_tools and self.state == "call":
                out.append(Event("tool_incomplete", complete=False))
                self.buf = ""
                return out
            kind = {"reasoning": "reasoning", "content": "content"}.get(self.state, "content")
            text = self.buf if self.state != "call" else CALL_START + self.buf
            out.append(Event(kind, text))
            self.buf = ""
        return out
