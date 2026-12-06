# Project Maya - qwen4moe
"""serve/test_qwen4moe_frontend.py - Qwen4 in the server's chat layer, against the goldens of tests/qwen4moe/chat/:

  * render: every case of render_cases.json, rendered by the server's ChatTemplate, is its golden byte for byte (or
    the template's error, word for word); and every case sent as a request (openai_to_messages, Service.render_ids,
    the prompt's ids read back; and over HTTP, /tokenize) gives the golden's prompt or error, except where the server
    reads a request its own way (a documented list below: REQUEST_RENDER);
  * parse: every case of parse_cases.json through the server's answer path (Service.prepare, Service.run with a
    scripted engine, openai_chunks merged by openai_collect), and over HTTP as a client sees it (Chat Completions and
    Anthropic Messages, whole and streamed); its partial states from the server parser's events while the answer
    streams; and the parser fed whole, a character and three characters at a time.  The server's own choices where
    llama.cpp's parser differs are listed in PARSE_DEVIATIONS;
  * the effort map (the server's words -> Qwen4's off / low / high / xhigh), and "off" read like "none" for every model;
  * every template-error golden over HTTP: a 400 with the template's message; /health shows Qwen4's levels;
  * beyond the goldens: outputs llama.cpp's parser reads otherwise, read as the server reads them for every model
    (ServerChoices); the loop guard's own turns in Qwen4's form; the template the GGUFs carry is this one.

    python -m unittest serve.test_qwen4moe_frontend

Offline: the tokenizer is a stand-in written here (one id per byte, Qwen4's special tokens whole), the engine the
server's scripted MockEngine.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import re
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve import frontend, loop_guard, qwen4moe_chat, server
from serve.frontend import (ChatTemplate, OutputParser, TemplateError, anthropic_to_messages, deepseek_effort_kwargs,
                            effort_kwargs, effort_level, openai_to_messages)
from serve.server import THINK_STOP_NOTE, MockEngine, Service, openai_chunks, openai_collect

ROOT = Path(__file__).resolve().parents[1]
CHAT = ROOT / "tests" / "qwen4moe" / "chat"
REFERENCE = ROOT / "ref" / "llama.cpp-qwen4" / "models" / "templates" / "Qwen4-35B-A3B.jinja"
RENDER = json.loads((CHAT / "render_cases.json").read_text(encoding="utf-8"))
GOLDENS = json.loads((CHAT / "render_goldens.json").read_text(encoding="utf-8"))
PARSE = json.loads((CHAT / "parse_cases.json").read_text(encoding="utf-8"))
TOOLS = PARSE["tools"]
CONTINUE_TAG = "CONTINUE_FINAL_MESSAGE_TAG "        # (transformers' continue_final_message marker)
HEAD = "<|im_start|>assistant\n"
OPEN, OFF = HEAD + "<think>", HEAD + "<think></think>"

# the other models' templates: none of them is Qwen4's
OTHER_TEMPLATES = ("serve/chat_template.jinja", "serve/glm5_chat_template.jinja", "tools/glm_chat_template.jinja",
                   "tools/ds4/chat_template.jinja", "tools/mm3/chat_template.jinja", "tools/ik2/chat_template.jinja",
                   "tools/ling/chat_template.jinja", "serve/fixtures/hy4_flash/chat_template.jinja")
QWEN38 = ROOT / "serve" / "chat_template.jinja"

SPECIALS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
            "<tool_response>", "</tool_response>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>",
            "<|video_pad|>", "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>")


class Q4Bytes:
    """A stand-in for Qwen4's tokenizer: one id per UTF-8 byte, the template's special tokens as ids from 256 up (a
    special token's text inside a message stays bytes: `plain`), <|im_end|> its eos."""

    def __init__(self):
        self.special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}
        self.special_ids = {"eos": self.special_tokens["<|im_end|>"]}
        self.names = {k: s for s, k in self.special_tokens.items()}
        self.pattern = re.compile("|".join(re.escape(s) for s in sorted(SPECIALS, key=len, reverse=True)))

    def encode(self, text, parse_special=False, plain=()):
        ids, at = [], 0
        for m in self.pattern.finditer(text) if parse_special else ():
            if any(a <= m.start() < b for a, b in plain):
                continue
            ids.extend(text[at:m.start()].encode("utf-8"))
            ids.append(self.special_tokens[m.group()])
            at = m.end()
        ids.extend(text[at:].encode("utf-8"))
        return ids

    def token_bytes(self, t):
        return self.names[t].encode("utf-8") if t in self.names else bytes((t,))

    def decode(self, ids, errors="replace"):
        return b"".join(self.token_bytes(t) for t in ids).decode("utf-8", errors=errors)


def qwen4_template() -> ChatTemplate:
    return ChatTemplate(qwen4moe_chat.TEMPLATE_FILE)


def service(script="", template=None):
    tok = Q4Bytes()
    return Service(MockEngine(tok, script), tok, template or qwen4_template()), tok


# ------------------------------------------------------------------------------------------------ render
def template_render(template: ChatTemplate, case: dict):
    """A render case as the goldens were made (tools/qwen4/make_chat_goldens.py): the prompt, or {"error": message}."""
    messages, tools = copy.deepcopy(case["messages"]), copy.deepcopy(case.get("tools"))
    final_text = None
    if case.get("continue_final_message"):
        final_text = messages[-1]["content"]
        messages[-1]["content"] = final_text + CONTINUE_TAG
    try:
        text = template.render(messages, tools=tools, add_generation_prompt=bool(case.get("add_generation_prompt")),
                               **case.get("kwargs", {}))
    except TemplateError as e:
        return {"error": str(e)}
    if final_text is not None:
        at = text.rindex(CONTINUE_TAG.strip())
        text = text[:at] if text[at:at + len(CONTINUE_TAG)] == CONTINUE_TAG else text[:at].rstrip()
    return text


def request_of(case: dict) -> dict:
    """A render case as a Chat Completions request: its keyword arguments as chat_template_kwargs."""
    req = {"messages": copy.deepcopy(case["messages"])}
    if "tools" in case:
        req["tools"] = copy.deepcopy(case["tools"])
    if case.get("kwargs"):
        req["chat_template_kwargs"] = dict(case["kwargs"])
    return req


def server_render(svc, tok, req: dict) -> str:
    """The prompt the server builds for a request (its ids, read back)."""
    frontend._TOOL_ORDERS.clear()                   # (stable_tool_order remembers a tool set's first order)
    messages, tools, kwargs = openai_to_messages(req, qwen4=True)
    return tok.decode(svc.render_ids(messages, tools, kwargs))


def _case(case_id: str) -> dict:
    return next(c for c in RENDER["cases"] if c["id"] == case_id)


def _with(case_id: str, **changes) -> dict:
    return {**copy.deepcopy(_case(case_id)), **changes}


def _decoded_arguments(case_id: str) -> dict:
    case = copy.deepcopy(_case(case_id))
    for m in case["messages"]:
        for call in m.get("tool_calls") or []:
            call["function"]["arguments"] = json.loads(call["function"]["arguments"])
    return case


# Where the server reads a request its own way - as it does for every model, and audio as docs/QWEN4MOE_PLAN.md has
# it - the case the request renders as (the template's prompt of that case); a string is the 400's message.
REQUEST_RENDER = {
    # the server's effort words: medium is high, none is off, any letter case
    "effort-invalid-medium": lambda: _with("effort-invalid-medium", kwargs={"reasoning_effort": "high"}),
    "effort-invalid-none": lambda: _with("effort-invalid-none", kwargs={"reasoning_effort": "off"}),
    "effort-invalid-uppercase": lambda: _with("effort-invalid-uppercase", kwargs={"reasoning_effort": "high"}),
    # JSON text arguments are decoded (as llama.cpp's server does too)
    "tool-call-string-arguments": lambda: _decoded_arguments("tool-call-string-arguments"),
    # an empty assistant turn is left out of the prompt
    "history-assistant-empty": lambda: _with("history-assistant-empty",
                                             messages=[m for m in _case("history-assistant-empty")["messages"]
                                                       if m["role"] != "assistant"]),
    # audio: no Maya engine reads it (OpenAI's input_audio is audio too)
    "media-audio": lambda: qwen4moe_chat.AUDIO_REFUSED,
    "media-audio-url": lambda: qwen4moe_chat.AUDIO_REFUSED,
    "media-unknown-part-type": lambda: qwen4moe_chat.AUDIO_REFUSED,
    "media-mixed": lambda: qwen4moe_chat.AUDIO_REFUSED,
    # no continue_final_message: a trailing assistant message is a turn of the history like any other
    "continue-final-message": lambda: _with("continue-final-message", continue_final_message=False),
    "continue-final-message-reasoning-only": lambda: _with("continue-final-message-reasoning-only",
                                                           continue_final_message=False),
}


class TemplateFile(unittest.TestCase):
    def test_the_reference_copy(self):
        data = qwen4moe_chat.TEMPLATE_FILE.read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), qwen4moe_chat.TEMPLATE_SHA256)
        self.assertEqual(RENDER["template"]["sha256"], qwen4moe_chat.TEMPLATE_SHA256)
        if REFERENCE.exists():
            self.assertEqual(data, REFERENCE.read_bytes())

    def test_detected_before_the_qwen3_heuristics(self):
        t = qwen4_template()
        self.assertEqual((t.qwen4, t.qwen, t.keeps_thinking, t.forced_thinking, t.glm_effort, t.hy4, t.ling,
                          t.inkling, t.deepseek, t.minimax), (True, False, True, False, False, False, False, False,
                                                             False, False))

    def test_other_templates_are_not_qwen4(self):
        for rel in OTHER_TEMPLATES:
            with self.subTest(rel):
                self.assertFalse(ChatTemplate(ROOT / rel).qwen4)
        q = ChatTemplate(QWEN38)                    # (Qwen3.8's flags as before)
        self.assertEqual((q.qwen, q.keeps_thinking), (True, True))

    def test_generation_tag_renders_its_body(self):
        src = "{% for m in messages %}[{% generation %}{{ m.content }}{% endgeneration %}]{% endfor %}"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chat_template.jinja"
            path.write_text(src, encoding="utf-8")
            self.assertEqual(ChatTemplate(path).render([{"role": "user", "content": "a"}, {"role": "user",
                                                                                          "content": "b"}]), "[a][b]")

    def test_levels(self):
        t = qwen4_template()
        self.assertEqual(t.thinking_levels(), ["none", "low", "high", "max"])
        shown = {w: t.effort_shown(w) for w in ("none", "off", "minimal", "low", "medium", "high", "xhigh", "max",
                                                "auto", "bogus")}
        self.assertEqual(shown, {"none": "none", "off": "none", "minimal": "none", "low": "low", "medium": "high",
                                 "high": "high", "xhigh": "max", "max": "max", "auto": "high", "bogus": None})
        self.assertIsNone(ChatTemplate(QWEN38).thinking_levels())


class RenderGoldens(unittest.TestCase):
    def test_every_golden_from_the_template(self):
        t, n = qwen4_template(), 0
        for case in RENDER["cases"]:
            with self.subTest(case["id"]):
                self.assertEqual(template_render(t, case), GOLDENS[case["id"]])
                n += 1
        self.assertEqual(n, 110)
        self.assertEqual(sum(1 for c in RENDER["cases"] if "expect_error" in c), 13)

    def test_every_golden_as_a_request(self):
        svc, tok = service()
        t, same, own = svc.template, 0, 0
        for case in RENDER["cases"]:
            with self.subTest(case["id"]):
                want_case = REQUEST_RENDER[case["id"]]() if case["id"] in REQUEST_RENDER else case
                if isinstance(want_case, str):
                    with self.assertRaises(ValueError) as e:
                        server_render(svc, tok, request_of(case))
                    self.assertIn(want_case, str(e.exception))
                    own += 1
                    continue
                want = template_render(t, want_case)
                if isinstance(want, dict):              # the template's refusal, its message word for word
                    with self.assertRaises(TemplateError) as e:
                        server_render(svc, tok, request_of(case))
                    self.assertEqual(str(e.exception), want["error"])
                else:
                    if not want_case.get("add_generation_prompt") or want_case.get("continue_final_message") is False:
                        # the server always opens the answer's turn
                        want = template_render(t, {**want_case, "add_generation_prompt": True,
                                                   "continue_final_message": False})
                    self.assertEqual(server_render(svc, tok, request_of(case)), want)
                if want_case is case:
                    same += 1
                else:
                    own += 1
        self.assertEqual((same, own), (99, 11))

    def test_media_without_audio(self):
        """media-mixed less its audio part: its golden less the audio marker, the pictures and the video in order."""
        svc, tok = service()
        case = copy.deepcopy(_case("media-mixed"))
        user = case["messages"][1]
        user["content"] = [p for p in user["content"] if p.get("type") != "audio"]
        messages, _, _ = openai_to_messages(request_of(case), qwen4=True)
        self.assertEqual(frontend.media_of(messages), [("image", ""), ("video", ""),
                                                       ("image", "https://example.com/b.png")])
        self.assertEqual(server_render(svc, tok, request_of(case)),
                         GOLDENS["media-mixed"].replace("<|audio_start|><|audio_pad|><|audio_end|>", "", 1))

    def test_goldens_without_a_generation_prompt_are_the_requests_history(self):
        """A case rendered without a generation prompt is the start of the server's prompt for the same request."""
        svc, tok = service()
        for case in RENDER["cases"]:
            golden = GOLDENS[case["id"]]
            if case.get("add_generation_prompt") or isinstance(golden, dict) or case.get("continue_final_message"):
                continue
            with self.subTest(case["id"]):
                prompt = server_render(svc, tok, request_of(case))
                self.assertTrue(prompt.startswith(golden))
                self.assertIn(prompt[len(golden):], (OPEN, OFF))

    def test_anthropic_request(self):
        svc, tok = service()
        req = {"system": "Be brief.", "messages": [
            {"role": "user", "content": "Weather in Paris and Tokyo?"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "Two cities."},
                {"type": "tool_use", "id": "call_1", "name": "get_time", "input": {"city": "Paris"}},
                {"type": "tool_use", "id": "call_2", "name": "get_time", "input": {"city": "Tokyo"}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call_2", "content": "Tokyo: 9:00"},
                {"type": "tool_result", "tool_use_id": "call_1", "content": "Paris: 2:00"}]}],
               "tools": [{"name": "get_time", "description": TOOLS["get_time"]["function"]["description"],
                          "input_schema": TOOLS["get_time"]["function"]["parameters"]}],
               "output_config": {"effort": "low"}}
        messages, tools, kwargs = anthropic_to_messages(req, qwen4=True)
        prompt = tok.decode(svc.render_ids(messages, tools, kwargs))
        self.assertTrue(prompt.startswith("<|im_start|>system\nReasoning effort is set to low.\n\n# Tools"))
        self.assertIn("<|im_start|>system\nBe brief.<|im_end|>\n", prompt)
        # the results in the order of the calls (their ids reach the template)
        self.assertLess(prompt.index("Paris: 2:00"), prompt.index("Tokyo: 9:00"))
        self.assertIn("<think>Two cities.</think><tool_call>\n<function=get_time>\n<parameter=city>\nParis\n"
                      "</parameter>\n</function>\n</tool_call>", prompt)
        self.assertTrue(prompt.endswith("<|im_start|>tool\nParis: 2:00\n<|im_end|>\n<|im_start|>tool\nTokyo: 9:00\n"
                                        "<|im_end|>\n" + OPEN))

    def test_inline_reasoning_and_images(self):
        svc, tok = service()
        req = {"messages": [
            {"role": "user", "content": [{"type": "text", "text": "What is it?"},
                                         {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]},
            {"role": "assistant", "content": "<think>A cat, likely.</think>A cat."},
            {"role": "user", "content": "Sure?"}]}
        messages, tools, kwargs = openai_to_messages(req, qwen4=True)
        self.assertEqual(frontend.media_of(messages), [("image", "data:image/png;base64,AAAA")])
        prompt = tok.decode(svc.render_ids(messages, tools, kwargs))
        self.assertIn("<|im_start|>user\nWhat is it?<|vision_start|><|image_pad|><|vision_end|><|im_end|>", prompt)
        self.assertIn("<|im_start|>assistant\n<think>A cat, likely.</think>A cat.<|im_end|>", prompt)

    def test_special_tokens_in_a_message_stay_text(self):
        svc, tok = service()
        case = _case("special-tokens-as-text")
        messages, tools, kwargs = openai_to_messages(request_of(case), qwen4=True)
        ids = svc.render_ids(messages, tools, kwargs)
        self.assertEqual(tok.decode(ids), GOLDENS[case["id"]])
        user = ids[ids.index(tok.special_tokens["<|im_start|>"], 1):]
        self.assertEqual([t for t in user if t >= 256][:2], [tok.special_tokens["<|im_start|>"],
                                                            tok.special_tokens["<|im_end|>"]])


# ------------------------------------------------------------------------------------------------ efforts
class EffortMap(unittest.TestCase):
    def prompt(self, **req):
        svc, tok = service()
        req = {"messages": [{"role": "user", "content": "Hi"}], **req}
        messages, tools, kwargs = openai_to_messages(req, qwen4=True)
        ids, thinking, _ = svc.prepare(messages, tools, kwargs, 100)
        return tok.decode(ids), thinking

    def effort(self, **req):
        prompt, thinking = self.prompt(**req)
        effort = re.match(r"<\|im_start\|>system\nReasoning effort is set to (\w+)\.", prompt).group(1)
        self.assertEqual(prompt.endswith(OFF), effort == "off")
        self.assertEqual(thinking, effort != "off")     # (the parser starts in the reasoning exactly then)
        return effort

    def test_request_words(self):
        want = {None: "high", "auto": "high", "default": "high", "none": "off", "off": "off", "minimal": "off",
                "disabled": "off", "no_think": "off", "low": "low", "medium": "high", "high": "high",
                "xhigh": "xhigh", "max": "xhigh", "maximum": "xhigh", "LOW": "low", " High ": "high"}
        for word, effort in want.items():
            with self.subTest(word):
                self.assertEqual(self.effort(reasoning_effort=word), effort)
                self.assertEqual(self.effort(reasoning={"effort": word}), effort)
                self.assertEqual(self.effort(chat_template_kwargs={"reasoning_effort": word}), effort)

    def test_unknown_word_is_a_400(self):
        with self.assertRaises(ValueError):
            self.prompt(reasoning_effort="bogus")
        with self.assertRaises(TemplateError) as e:     # (chat_template_kwargs: the template's own words)
            self.prompt(chat_template_kwargs={"reasoning_effort": "bogus"})
        self.assertEqual(str(e.exception), "Unexpected reasoning effort bogus. Supported efforts are xhigh, high, "
                                           "low and off.")

    def test_chat_template_kwargs_table(self):
        """README's table, through chat_template_kwargs: the pair reaches the template, whose refusals are the 400."""
        table = [({}, "high"), ({"enable_thinking": None}, "high"), ({"enable_thinking": True}, "high"),
                 ({"enable_thinking": True, "reasoning_effort": "low"}, "low"),
                 ({"enable_thinking": True, "reasoning_effort": "xhigh"}, "xhigh"),
                 ({"enable_thinking": True, "reasoning_effort": "off"},
                  "Conflicting thinking settings: enable_thinking=true with reasoning_effort=off."),
                 ({"enable_thinking": False}, "off"), ({"enable_thinking": False, "reasoning_effort": "off"}, "off"),
                 ({"enable_thinking": False, "reasoning_effort": "high"},
                  "Conflicting thinking settings: enable_thinking=false with reasoning_effort=high."),
                 ({"enable_thinking": None, "reasoning_effort": "off"}, "off"),
                 ({"enable_thinking": "false"}, "Unexpected enable_thinking false. Expected true, false or none."),
                 ({"enable_thinking": 1}, "Unexpected enable_thinking 1. Expected true, false or none."),
                 ({"preserve_thinking": "no"}, "Unexpected preserve_thinking no. Expected true, false or none.")]
        for ctk, want in table:
            with self.subTest(ctk):
                if want in qwen4moe_chat.EFFORTS:
                    self.assertEqual(self.effort(chat_template_kwargs=ctk), want)
                else:
                    with self.assertRaises(TemplateError) as e:
                        self.prompt(chat_template_kwargs=ctk)
                    self.assertEqual(str(e.exception), want)

    def test_request_field_and_chat_template_kwargs(self):
        # chat_template_kwargs win for what they name; thinking switched off there takes the field's level with it
        self.assertEqual(self.effort(reasoning_effort="low", chat_template_kwargs={"reasoning_effort": "xhigh"}),
                         "xhigh")
        self.assertEqual(self.effort(reasoning_effort="low", chat_template_kwargs={"enable_thinking": False}), "off")
        self.assertEqual(self.effort(reasoning_effort="low", chat_template_kwargs={"enable_thinking": True}), "low")
        self.assertEqual(self.effort(reasoning_effort="none", chat_template_kwargs={"enable_thinking": True}), "high")
        self.assertEqual(self.effort(reasoning_effort="none", chat_template_kwargs={"reasoning_effort": "low"}), "low")

    def test_template_kwargs(self):
        tk = qwen4moe_chat.template_kwargs
        self.assertEqual(tk({"reasoning_effort": "max", "effort_name": "max", "thinking_mode": "x"}),
                         {"reasoning_effort": "xhigh"})
        self.assertEqual(tk({"reasoning_effort": "auto"}), {})
        self.assertEqual(tk({"enable_thinking": False, "preserve_thinking": False, "clear_thinking": True}),
                         {"enable_thinking": False, "preserve_thinking": False})
        self.assertEqual(tk({"reasoning_effort": "medium"}), {"reasoning_effort": "medium"})   # (the template's 400)

    def test_run_config_level(self):
        svc, tok = service()
        svc.default_effort = "low"
        for req, effort in (({}, "low"), ({"reasoning_effort": "max"}, "xhigh"),
                            ({"chat_template_kwargs": {"enable_thinking": True}}, "high"),
                            ({"chat_template_kwargs": {"enable_thinking": False}}, "off")):
            with self.subTest(req):
                messages, tools, kwargs = openai_to_messages({"messages": [{"role": "user", "content": "Hi"}], **req},
                                                             qwen4=True)
                prompt = tok.decode(svc.prepare(messages, tools, kwargs, 100)[0])
                self.assertIn(f"Reasoning effort is set to {effort}.", prompt)

    def test_a_required_call_turns_thinking_off_whatever_the_level(self):
        for req in ({"reasoning_effort": "high"}, {"chat_template_kwargs": {"reasoning_effort": "xhigh"}}, {}):
            with self.subTest(req):
                prompt, thinking = self.prompt(tools=[TOOLS["get_time"]], tool_choice="required", **req)
                self.assertTrue(prompt.endswith(OFF + "<tool_call>\n"))
                self.assertFalse(thinking)
                prompt, _ = self.prompt(tools=[TOOLS["get_time"]], **req,
                                        tool_choice={"type": "function", "function": {"name": "get_time"}})
                self.assertTrue(prompt.endswith(OFF + "<tool_call>\n<function=get_time>\n"))


class GGUFTemplateEfforts(unittest.TestCase):
    """#1541, verified on the file: every effort the API takes, rendered into a Qwen4 chat template read from the model
    GGUF itself (MAYA_TEST_Q4_GGUF: the first part of any Qwen4 model - the unsloth ones carry this template byte for
    byte, and the model disk's copy is the check that matters), and into tools/qwen4/chat_template.jinja: no request
    raises, and each level reaches the template as a word it takes.

    The report - "effort high is handed to the template as medium" - was the qwen3.8 map (serve/frontend.py
    QWEN_EFFORT: high -> medium, max -> xhigh), written for a template that has medium; Qwen4's takes xhigh, high, low
    and off, and ChatTemplate.render returns for it before that map.  The words the template receives are the ones
    below, and "medium" is the API's word for high here, never a word sent to it."""

    # (the API's word -> the word the template is told; the template writes its own default, high, when none is given)
    WANT = {None: "high", "auto": "high", "default": "high", "none": "off", "off": "off", "minimal": "off",
            "disabled": "off", "no_think": "off", "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh",
            "max": "xhigh", "maximum": "xhigh", "LOW": "low", " High ": "high"}

    def templates(self):
        """(its name, its ChatTemplate): the repository's, and the GGUF's own when MAYA_TEST_Q4_GGUF names one."""
        yield "tools/qwen4/chat_template.jinja", ChatTemplate(ROOT / "tools" / "qwen4" / "chat_template.jinja")
        gguf = os.environ.get("MAYA_TEST_Q4_GGUF")
        if gguf and Path(gguf).is_file():
            from serve.qwen4_tokenizer import Qwen4Tokenizer
            source = Qwen4Tokenizer.from_gguf(gguf).chat_template
            self.assertTrue(source.strip(), "%s carries no chat template" % gguf)
            with tempfile.TemporaryDirectory() as td:
                path = Path(td) / "chat_template.jinja"
                path.write_text(source, encoding="utf-8")
                yield "%s's own" % Path(gguf).name, ChatTemplate(path)

    @staticmethod
    def prompt(tpl, **req):
        messages, tools, kwargs = openai_to_messages({"messages": [{"role": "user", "content": "Hi"}], **req},
                                                     qwen4=True)
        return tpl.render(messages, tools, **kwargs)

    @staticmethod
    def effort(prompt):
        m = re.search(r"Reasoning effort is set to (\w+)\.", prompt)
        return m.group(1) if m else None

    def test_the_words_the_template_receives(self):
        for label, tpl in self.templates():
            self.assertTrue(tpl.qwen4, "%s is not read as Qwen4's template" % label)
            for word, want in self.WANT.items():
                with self.subTest(template=label, effort=word):
                    prompt = self.prompt(tpl, **({} if word is None else {"reasoning_effort": word}))
                    got = self.effort(prompt)
                    self.assertEqual(got, want)
                    self.assertIn(got, qwen4moe_chat.EFFORTS)          # (a word the template itself takes)
                    # (thinking off is the template's own, no reasoning turn opened)
                    self.assertEqual(prompt.endswith(OFF), got == "off")
                    # the template accepts the word on its own, rendered directly with it
                    self.assertIn("Reasoning effort is set to %s." % got,
                                  tpl.template.render(messages=[{"role": "user", "content": "Hi"}],
                                                      reasoning_effort=got))

    def test_the_words_an_openai_client_writes(self):
        # (the same levels by their OpenAI names, in reasoning.effort: the field the report used)
        for label, tpl in self.templates():
            for req, want in (({"reasoning": {"effort": "high"}}, "high"), ({"reasoning": {"effort": "medium"}}, "high"),
                              ({"reasoning": {"effort": "low"}}, "low"), ({"reasoning": {"effort": "max"}}, "xhigh"),
                              ({"reasoning": {"effort": "none"}}, "off")):
                with self.subTest(template=label, req=req):
                    self.assertEqual(self.effort(self.prompt(tpl, **req)), want)

    def test_a_word_the_template_does_not_take_is_its_own_400(self):
        # (a word of neither the server's nor the template's goes as given, and the template's refusal is the
        # request's 400 - the same for the template in the file)
        for label, tpl in self.templates():
            with self.subTest(template=label):
                with self.assertRaises(TemplateError) as e:
                    self.prompt(tpl, chat_template_kwargs={"reasoning_effort": "bogus"})
                self.assertIn("Supported efforts are xhigh, high, low and off", str(e.exception))


class EffortWordsByFamily(unittest.TestCase):
    """#1541, the report's own call: ChatTemplate.render given a level and enable_thinking=True directly (a run config's
    default reaches it so, server.py's default effort).  Qwen4's template is told its own words - high stays high, the
    server's max is its xhigh - and Qwen3.8's (serve/chat_template.jinja) keeps the Qwen3.x map as before (QWEN_EFFORT:
    high is its medium, max its xhigh).  auto tells neither template a level."""

    LEVELS = ("low", "high", "max", "auto")

    @staticmethod
    def told(tpl, level):
        """(the reasoning_effort the template itself received, and the prompt)"""
        seen, real = {}, tpl.template

        class Spy:
            def render(self, **kw):
                seen.update(kw)
                return real.render(**kw)

        tpl.template = Spy()
        try:
            prompt = tpl.render([{"role": "user", "content": "hi"}], None, add_generation_prompt=True,
                                reasoning_effort=level, enable_thinking=True)
        finally:
            tpl.template = real
        return seen.get("reasoning_effort"), prompt

    def test_qwen4_gets_its_own_words(self):
        tpl = ChatTemplate(ROOT / "tools" / "qwen4" / "chat_template.jinja")
        self.assertTrue(tpl.qwen4)
        got = {lv: self.told(tpl, lv) for lv in self.LEVELS}
        self.assertEqual({lv: g[0] for lv, g in got.items()}, {"low": "low", "high": "high", "max": "xhigh", "auto": None})
        self.assertEqual({lv: re.search(r"Reasoning effort is set to (\w+)\.", g[1]).group(1) for lv, g in got.items()},
                         {"low": "low", "high": "high", "max": "xhigh", "auto": "high"})

    def test_qwen38_keeps_the_qwen3x_words(self):
        tpl = ChatTemplate(ROOT / "serve" / "chat_template.jinja")
        self.assertFalse(tpl.qwen4)
        self.assertEqual({lv: self.told(tpl, lv)[0] for lv in self.LEVELS},
                         {"low": "low", "high": "medium", "max": "xhigh", "auto": None})


class OffLikeNone(unittest.TestCase):
    """reasoning_effort "off" is read as "none" (thinking off) for every model, by every route that takes a level."""

    def test_the_words(self):
        self.assertEqual(effort_kwargs("off"), effort_kwargs("none"))
        self.assertEqual(effort_kwargs("OFF"), {"enable_thinking": False})
        self.assertEqual(deepseek_effort_kwargs("off"), deepseek_effort_kwargs("none"))
        self.assertEqual((effort_level("off"), effort_level("none")), ("none", "none"))

    def test_every_template(self):
        """Each model's prompt (the server's render path, its template's flags as the handlers pass them) for "off" is
        its prompt for "none" - and not its prompt for "low"."""
        for rel in OTHER_TEMPLATES + ("tools/qwen4/chat_template.jinja",):
            svc, tok = service(template=ChatTemplate(ROOT / rel))
            t = svc.template
            flags = {"deepseek": getattr(t, "deepseek", False), "glm_dsa": getattr(t, "glm_dsa", False),
                     "inkling": getattr(t, "inkling", False), "qwen4": getattr(t, "qwen4", False)}
            for route in ("reasoning_effort", "chat_template_kwargs", "anthropic"):
                with self.subTest(template=rel, route=route):
                    prompts = []
                    for word in ("off", "none", "low"):
                        if route == "anthropic":
                            req = {"messages": [{"role": "user", "content": "Hi"}], "output_config": {"effort": word}}
                            messages, tools, kwargs = anthropic_to_messages(req, **flags)
                        else:
                            req = {"messages": [{"role": "user", "content": "Hi"}]}
                            req.update({"reasoning_effort": word} if route == "reasoning_effort" else
                                       {"chat_template_kwargs": {"reasoning_effort": word}})
                            messages, tools, kwargs = openai_to_messages(req, **flags)
                        prompts.append(tok.decode(svc.render_ids(messages, tools, kwargs)))
                    self.assertEqual(prompts[0], prompts[1])
                    self.assertNotEqual(prompts[0], prompts[2])


# ------------------------------------------------------------------------------------------------ parse
def parse_request(case: dict) -> dict:
    o = case["options"]
    req = {"messages": copy.deepcopy(o.get("messages") or [{"role": "user", "content": "Hey there!"}]),
           "chat_template_kwargs": {"enable_thinking": o.get("enable_thinking", True)}, "max_tokens": 4096}
    if o.get("tools"):
        req["tools"] = [copy.deepcopy(TOOLS[n]) for n in o["tools"]]
        req["tool_choice"] = o.get("tool_choice", "auto")
        req["parallel_tool_calls"] = bool(o.get("parallel_tool_calls"))
    if o.get("json_schema") is not None:
        req["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer",
                                                                         "schema": copy.deepcopy(o["json_schema"])}}
    return req


def required(case: dict) -> bool:
    return case["options"].get("tool_choice") == "required" and bool(case["options"].get("tools"))


def scripted(tok, script: str) -> MockEngine:
    """The model writes `script`, then ends its turn; asked to go on (the server resumes a thinking the model ended
    with its end-of-turn token: Service.run's think_resume), it writes nothing more."""
    return MockEngine(tok, [script, ""])


def answered(svc, tok, req: dict, script: str):
    """A request through the server's answer path, as the Chat Completions handler runs it: (its prompt, the client's
    message, how many times the engine was called)."""
    svc.engine = scripted(tok, script)
    frontend._TOOL_ORDERS.clear()
    messages, tools, kw = openai_to_messages(req, qwen4=True)
    ids, thinking, max_new = svc.prepare(messages, tools, kw, req.get("max_tokens"), guard=svc._loop_guard_on(req))
    if kw.get("_prefill"):
        req = {**req, "_prefill": kw["_prefill"], "_starts": kw.get("_starts")}
    req = {**req, **{k: kw.get(k) for k in ("_blocked", "_think_resume", "_think_max", "_think_after")}}
    chunks = list(openai_chunks(svc, req, ids, thinking, tools, max_new, threading.Event()))
    return tok.decode(ids), openai_collect(chunks)["choices"][0]["message"], svc.engine.turns


def as_golden(msg: dict) -> dict:
    """A client's message in the goldens' shape."""
    calls = [{"name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"])}
             for c in msg.get("tool_calls") or []]
    return {"reasoning_content": msg.get("reasoning_content") or "", "content": msg.get("content") or "",
            "tool_calls": calls}


def state_of(events) -> dict:
    """Parser events -> the message they make so far: a call's arguments as JSON once its text parses, else the text."""
    calls, text = [], {}
    for e in events:
        if e.kind == "tool_start":
            calls.append(e.call)
            text[e.call.id] = ""
        elif e.kind == "tool_args":
            text[e.call.id] += e.text
        elif e.kind == "tool_call" and e.call.id not in text:
            calls.append(e.call)
            text[e.call.id] = json.dumps(e.call.arguments)
    out = []
    for call in calls:
        try:
            out.append({"name": call.name, "arguments": json.loads(text[call.id])})
        except ValueError:
            out.append({"name": call.name, "arguments_text": text[call.id]})
    return {"reasoning_content": "".join(e.text for e in events if e.kind == "reasoning"),
            "content": "".join(e.text for e in events if e.kind == "content"), "tool_calls": out}


def _call(name, **arguments):
    return {"name": name, "arguments": arguments}


SF = "special_function"
# The server's own choices where llama.cpp's parser differs (README: "worth a decision"; and what the server does for
# every model): the message the client gets instead of `expect`.  None of them drops what the model wrote.
PARSE_DEVIATIONS = {
    # no reasoning_format option: the reasoning always goes to reasoning_content
    "qwen4-thinking-reasoning-format-none": {"reasoning_content": "I'm\nthinking",
                                             "content": "Hello, world!\nWhat's up?", "tool_calls": []},
    "edge-reasoning-format-none-tool-call": {"reasoning_content": "I'm\nthinking", "content": "",
                                             "tool_calls": [_call(SF, arg1=1)]},
    "edge-json-schema-reasoning-format-none": {"reasoning_content": "I need to output the invoice details in JSON",
                                              "content": '{"amount": 123.45, "date": "2025-12-03"}', "tool_calls": []},
    # parallel_tool_calls false is not enforced in Chat Completions (the Responses API's single_tool is)
    "edge-two-calls-parallel-off": {"reasoning_content": "", "content": "",
                                    "tool_calls": [_call(SF, arg1=1), _call("special_function_with_opt", arg1=2)]},
    # text after a call is the answer's text, not dropped
    "edge-text-after-tool-call": {"reasoning_content": "", "content": "Done.", "tool_calls": [_call(SF, arg1=1)]},
    # a call the schema would refuse still goes out as the model wrote it (the client's tool judges it)
    "edge-unknown-tool": {"reasoning_content": "", "content": "", "tool_calls": [_call("not_a_tool", x=1)]},
    "edge-unknown-parameter": {"reasoning_content": "", "content": "", "tool_calls": [_call(SF, arg1=1, arg9=2)]},
    "edge-missing-required-parameter": {"reasoning_content": "", "content": "", "tool_calls": [_call(SF)]},
    "edge-integer-parameter-not-json": {"reasoning_content": "", "content": "", "tool_calls": [_call(SF, arg1="one")]},
    "edge-integer-with-spaces": {"reasoning_content": "", "content": "", "tool_calls": [_call(SF, arg1=42)]},
    # response_format: the JSON is taken out of a code fence (server.json_from_text)
    "edge-json-schema-code-fence": {"reasoning_content": "Plan.", "content": '{"amount": 1, "date": "x"}',
                                    "tool_calls": []},
    # a turn that only thought ends with the server's note, never empty.  (An end-of-turn token inside the thinking
    # is first taken for a quote: the server asks the model to go on, twice - Service.run's think_resume - and here
    # it writes nothing more.)
    "edge-unclosed-think": {"reasoning_content": "I'm still thinking about", "content": THINK_STOP_NOTE,
                            "tool_calls": []},
    "edge-empty-output-thinking-on": {"reasoning_content": "", "content": THINK_STOP_NOTE, "tool_calls": []},
    "edge-think-only": {"reasoning_content": "Let me think.", "content": THINK_STOP_NOTE, "tool_calls": []},
    # a value that is not a string goes out once it ends (it may still grow: 1 -> 12), as for Qwen3.x
    "partial-inside-first-value": {"reasoning_content": "I'm\nthinking", "content": "Let me check.",
                                   "tool_calls": [{"name": "special_function_with_opt",
                                                   "arguments_text": '{"arg1":'}]},
}
# tool_choice required: the server opens the call in the prompt, thinking off - the model writes the call's rest only,
# so the words some cases put before the call cannot be written (checked on the parser alone: ParserFeeds)
REQUIRED_SERVED = {
    "coder-content-newline-tool-call-required": {"reasoning_content": "", "content": "",
                                                 "tool_calls": [_call("run_in_terminal", command="pwd")]},
    "coder-history-reasoning-content-tool-call-required": {"reasoning_content": "", "content": "",
                                                           "tool_calls": [_call("run_in_terminal", command="pwd")]},
}
# parsed by the parser alone: a continuation (the server has no continue_final_message) and a required call the
# model leaves out (the server's prompt opens it)
PARSER_ONLY = ("qwen4-session-continue-content", "qwen4-continue-content-finished", "qwen4-continue-reasoning",
               "edge-tool-choice-required-without-call")


def served_expectation(case: dict) -> dict:
    return REQUIRED_SERVED.get(case["id"]) or PARSE_DEVIATIONS.get(case["id"]) or case["expect"]


def script_of(case: dict) -> str:
    """What the model writes for a case: its output - less what the server's prompt already holds for a required
    call (the prompt ends with "<tool_call>\n")."""
    out = case["output"]
    return out[out.index("<tool_call>\n") + len("<tool_call>\n"):] if required(case) else out


def served_cases(partial: bool = False) -> list[dict]:
    return [c for c in PARSE["cases"] if bool(c.get("partial")) == partial and c["id"] not in PARSER_ONLY]


def sse_message(raw: bytes) -> dict:
    """A streamed Chat Completion (its SSE lines) merged as a client merges it, in the goldens' shape."""
    reasoning, content, calls = [], [], {}
    for line in raw.decode("utf-8").splitlines():
        if not line.startswith("data: ") or line[6:].strip() == "[DONE]":
            continue
        for choice in json.loads(line[6:]).get("choices") or []:
            delta = choice.get("delta") or {}
            reasoning.append(delta.get("reasoning_content") or "")
            content.append(delta.get("content") or "")
            for piece in delta.get("tool_calls") or []:
                call = calls.setdefault(piece["index"], {"name": "", "arguments": ""})
                call["name"] += (piece.get("function") or {}).get("name") or ""
                call["arguments"] += (piece.get("function") or {}).get("arguments") or ""
    return {"reasoning_content": "".join(reasoning), "content": "".join(content),
            "tool_calls": [{"name": calls[i]["name"], "arguments": json.loads(calls[i]["arguments"])}
                           for i in sorted(calls)]}


def anthropic_request(case: dict) -> dict:
    """A parse case as an Anthropic Messages request (the cases without a history or a response format)."""
    o = case["options"]
    req = {"model": "qwen4", "max_tokens": 4096, "messages": [{"role": "user", "content": "Hey there!"}]}
    if not o.get("enable_thinking", True):
        req["thinking"] = {"type": "disabled"}
    if o.get("tools"):
        fns = [TOOLS[n]["function"] for n in o["tools"]]
        req["tools"] = [{"name": fn["name"], "description": fn.get("description", ""),
                         "input_schema": fn.get("parameters", {})} for fn in fns]
        req["tool_choice"] = {"type": {"auto": "auto", "required": "any", "none": "none"}[o.get("tool_choice", "auto")]}
    return req


def anthropic_message(out: dict) -> dict:
    """An Anthropic answer's blocks in the goldens' shape."""
    blocks = out["content"]
    return {"reasoning_content": "".join(b.get("thinking", "") for b in blocks if b["type"] == "thinking"),
            "content": "".join(b.get("text", "") for b in blocks if b["type"] == "text"),
            "tool_calls": [{"name": b["name"], "arguments": b["input"]} for b in blocks if b["type"] == "tool_use"]}


def anthropic_sse_message(raw: bytes) -> dict:
    """A streamed Anthropic answer (its events) merged as a client merges it, in the goldens' shape."""
    blocks = {}
    for line in raw.decode("utf-8").splitlines():
        if not line.startswith("data: "):
            continue
        ev = json.loads(line[6:])
        if ev.get("type") == "content_block_start":
            blocks[ev["index"]] = {**ev["content_block"], "_json": ""}
        elif ev.get("type") == "content_block_delta":
            block, delta = blocks[ev["index"]], ev["delta"]
            if delta["type"] == "thinking_delta":
                block["thinking"] = block.get("thinking", "") + delta["thinking"]
            elif delta["type"] == "text_delta":
                block["text"] = block.get("text", "") + delta["text"]
            elif delta["type"] == "input_json_delta":
                block["_json"] += delta["partial_json"]
    for block in blocks.values():
        if block["type"] == "tool_use" and block["_json"]:
            block["input"] = json.loads(block["_json"])
    return anthropic_message({"content": [blocks[i] for i in sorted(blocks)]})


class Recording(OutputParser):
    """The server's parser, keeping what feed() returned (a partial state: the answer so far, before finish())."""
    made: list = []

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.fed = []
        Recording.made.append(self)

    def feed(self, delta):
        events = super().feed(delta)
        self.fed += events
        return events


class ParseCases(unittest.TestCase):
    def check_prompt(self, case, prompt):
        if required(case):
            self.assertTrue(prompt.endswith(OFF + "<tool_call>\n"), prompt[-80:])
        else:
            self.assertTrue(prompt.endswith(case["generation_prompt"]), prompt[-80:])
        o = case["options"]
        tools = o.get("tools") if o.get("tool_choice") != "none" else None
        self.assertEqual("<tools>" in prompt, bool(tools))

    def test_every_case_through_the_server(self):
        svc, tok = service()
        served, resumed = 0, set()
        for case in served_cases():
            with self.subTest(case["id"]):
                prompt, msg, calls = answered(svc, tok, parse_request(case), script_of(case))
                self.check_prompt(case, prompt)
                self.assertEqual(as_golden(msg), served_expectation(case))
                served += 1
                if calls > 1:
                    resumed.add(case["id"])
        self.assertEqual(served, 88)
        # only an output that ends inside the thinking has the model asked to go on (a call ends the thinking too)
        self.assertEqual(resumed, {"edge-unclosed-think", "edge-empty-output-thinking-on"})

    def test_partial_states_through_the_server(self):
        svc, tok = service()
        n = 0
        for case in served_cases(partial=True):
            with self.subTest(case["id"]):
                Recording.made = []
                with mock.patch.object(server, "OutputParser", Recording):
                    prompt, _, _ = answered(svc, tok, parse_request(case), script_of(case))
                self.check_prompt(case, prompt)
                # (the first parser: the model's output; one cut inside the thinking is resumed with new ones)
                self.assertEqual(state_of(Recording.made[0].fed), served_expectation(case))
                n += 1
        self.assertEqual(n, 12)

    def test_streamed_call_arguments_are_the_final_ones(self):
        """The client's arguments are the streamed pieces (openai_chunks skips the final event of a streamed call):
        they parse, and they are the final event's arguments."""
        for case in PARSE["cases"]:
            if case.get("partial") or not case["options"].get("tools"):
                continue
            with self.subTest(case["id"]):
                p = OutputParser(thinking=case["options"].get("enable_thinking", True),
                                 tools=[TOOLS[n]["function"] for n in case["options"]["tools"]], stream_tools=True,
                                 qwen4=True)
                events = []
                for ch in case["output"]:
                    events += p.feed(ch)
                events += p.finish()
                finals = [e.call.arguments for e in events if e.kind == "tool_call"]
                self.assertEqual([c["arguments"] for c in state_of([e for e in events
                                                                    if e.kind != "tool_call"])["tool_calls"]], finals)


class ParserFeeds(unittest.TestCase):
    """The parser alone, as llama.cpp's test feeds it: whole, a character at a time (special tokens whole or not:
    with text, a tag split anywhere), and three characters at a time."""

    def parse(self, case: dict, step: int, final: bool) -> dict:
        o = case["options"]
        tools = [TOOLS[n]["function"] for n in o.get("tools") or []] if o.get("tool_choice") != "none" else None
        thinking = o.get("enable_thinking", True)
        text = case["output"]
        if case["generation_prompt"].startswith(OPEN) and thinking:
            text = case["generation_prompt"][len(OPEN):] + text   # (a continuation: what the prompt already holds)
        p = OutputParser(thinking=thinking, tools=tools, stream_tools=True, qwen4=True)
        events = []
        step = step or max(1, len(text))
        for i in range(0, len(text), step):
            events += p.feed(text[i:i + step])
        if final:
            events += p.finish()
        return state_of(events)

    def test_every_case(self):
        n = 0
        for case in PARSE["cases"]:
            if "expect" not in case:
                continue
            want = PARSE_DEVIATIONS.get(case["id"], case["expect"])
            if want.get("content") == THINK_STOP_NOTE:
                want = case["expect"]                  # (the server's note is the server's, not the parser's)
            if case["id"] == "edge-json-schema-text-after-json":
                want = {**want, "content": want["content"] + " done"}   # (server.json_from_text takes the JSON out)
            for step in (0, 1, 3):
                with self.subTest(case["id"], step=step):
                    self.assertEqual(self.parse(case, step, final=not case.get("partial")), want)
            n += 1
        self.assertEqual(n, 103)

    def test_the_code_fence_case(self):
        case = next(c for c in PARSE["cases"] if c["id"] == "edge-json-schema-code-fence")
        self.assertEqual(self.parse(case, 1, True), {"reasoning_content": "Plan.", "tool_calls": [],
                                                    "content": '```json\n{"amount": 1, "date": "x"}\n```'})

    def test_think_budget_close(self):
        """The thinking budget's forced end is a bare </think>: the answer follows it as any other."""
        p = OutputParser(thinking=True, tools=[TOOLS["get_time"]["function"]], qwen4=True)
        events = p.feed("Still thinking about it") + p.feed("</think>") + p.feed("\n\nIt is noon.") + p.finish()
        self.assertEqual(state_of(events), {"reasoning_content": "Still thinking about it", "content": "It is noon.",
                                            "tool_calls": []})

    def test_call_arguments_stream_at_the_tags(self):
        """A streamed call's arguments where the output stops right after a tag: the server writes a parameter's
        key ('{"arg1":', ',"arg2":') as soon as it reads <parameter=...>, before the value starts, and the closing
        "}" at </function>."""
        # A known, accepted difference from llama.cpp's parser (the goldens hold no cut at these points): llama.cpp
        # waits for the newline after each tag.  Its partial message at the same cuts (libllama-common at c1ba741d,
        # common_chat_session fed each cut, as the parse goldens were confirmed): "{" at <parameter=arg1>,
        # '{"arg1":1' at <parameter=arg2>, '{"arg1":1,"arg2":2' at </function>, the brace at the newline after it.
        # A client gets the same arguments either way, a tag's newline sooner; the finished call is the same.
        case = next(c for c in PARSE["cases"] if c["id"] == "partial-complete-call-unfinished-stream")
        name = "special_function_with_opt"
        at = {"<parameter=arg1>": {"name": name, "arguments_text": '{"arg1":'},
              "<parameter=arg2>": {"name": name, "arguments_text": '{"arg1":1,"arg2":'},
              "</function>": {"name": name, "arguments": {"arg1": 1, "arg2": 2}}}
        out = case["output"]
        for tag, want in at.items():
            cut = {**case, "output": out[:out.index(tag) + len(tag)]}
            for step in (0, 1, 3):
                with self.subTest(tag, step=step):
                    self.assertEqual(self.parse(cut, step, final=False)["tool_calls"], [want])

    def test_value_types(self):
        rules = qwen4moe_chat.ParseRules([{"name": "f", "parameters": {
            "type": "object", "$defs": {"n": {"type": "integer"}}, "properties": {
                "s": {"type": "string"}, "n": {"$ref": "#/$defs/n"}, "u": {"type": ["string", "number"]},
                "e": {"enum": ["a", "b"]}, "c": {"const": 3}, "a": {"allOf": [{"type": ["integer", "string"]},
                                                                               {"type": "integer"}]},
                "free": {"description": "anything"}}}}])
        kinds = rules.params("f")
        self.assertEqual(kinds["s"], "string")
        self.assertEqual(kinds["e"], "string")
        self.assertEqual(kinds["n"], frozenset({"integer"}))
        self.assertEqual(kinds["c"], frozenset({"integer"}))
        self.assertEqual(kinds["a"], frozenset({"integer"}))
        value = qwen4moe_chat.ParseRules.value
        self.assertEqual(value("1.5", kinds["u"]), 1.5)
        self.assertEqual(value("NaN", kinds["u"]), "NaN")
        self.assertEqual(value(" 2", kinds["u"]), " 2")
        self.assertEqual(value("true", kinds["u"]), "true")
        self.assertEqual(value('"q"', kinds["u"]), '"q"')
        self.assertEqual(value("[1]", kinds["free"]), [1])
        self.assertEqual(value("text", kinds["free"]), "text")
        self.assertEqual(value(" 7 ", kinds["n"]), 7)


class ValueText(unittest.TestCase):
    """A Qwen4 parameter value as text: one that cannot be encoded as UTF-8 is refused (serve/qwen4moe_chat.py's
    UnencodableValue), and a call written with Windows line ends reads as the one with plain ones."""

    TOOLS = [{"name": "f", "parameters": {"type": "object", "properties": {
        "s": {"type": "string"}, "n": {"type": "integer"}, "o": {"type": "object"}}}}]

    def parse(self, text: str, step: int = 0) -> list:
        p = OutputParser(thinking=False, tools=self.TOOLS, stream_tools=True, qwen4=True)
        events = []
        for i in range(0, len(text), step or len(text)):
            events += p.feed(text[i:i + step or None])
        return events + p.finish()

    def test_a_lone_surrogate_is_not_a_value(self):
        """A value the answer wrote that cannot be UTF-8 - a lone surrogate in a string, or behind a JSON \\uD800 escape
        inside an object - is refused, never handed to a client whose messages are written as UTF-8."""
        value = qwen4moe_chat.ParseRules.value
        for text, kind in (("\ud800", "string"), ("a\udc80b", "string"), ('{"a": "\\ud800"}', frozenset({"object"})),
                           ('{"\\udfff": 0}', frozenset({"object"})), ("[\"\\ud83d\"]", frozenset({"array"}))):
            with self.subTest(text=text), self.assertRaises(qwen4moe_chat.UnencodableValue):
                value(text, kind)
        # a text and a JSON escape that are valid UTF-8 (a surrogate pair, and the six characters \\ud800) stay values
        self.assertEqual(value("\U0001F431", "string"), "\U0001F431")
        self.assertEqual(value('{"\\ud83d\\udc31": "cat"}', frozenset({"object"})), {"\U0001F431": "cat"})
        self.assertEqual(value('"\\ud800"', frozenset({"string", "object"})), '"\\ud800"')

    def test_a_call_holding_one_is_refused(self):
        """Through the parser: the call holding a value that cannot be UTF-8 raises.  A tag split anywhere does not
        change it, and the pieces that went out before it are valid JSON text (the string path escapes them)."""
        for body in ('<tool_call>\n<function=f>\n<parameter=s>\nA\ud800B\n</parameter>\n</function>\n</tool_call>',
                     '<tool_call>\n<function=f>\n<parameter=o>\n{"k": "\\ud800"}\n</parameter>\n</function>\n</tool_call>'):
            for step in (0, 1, 3):
                with self.subTest(body=body[:40], step=step), self.assertRaises(qwen4moe_chat.UnencodableValue):
                    self.parse(body, step)

    def test_a_valid_surrogate_pair_is_a_value(self):
        body = '<tool_call>\n<function=f>\n<parameter=s>\n\U0001F431\n</parameter>\n</function>\n</tool_call>'
        for step in (0, 1, 3):
            with self.subTest(step=step):
                calls = [e.call.arguments for e in self.parse(body, step) if e.kind == "tool_call"]
                self.assertEqual(calls, [{"s": "\U0001F431"}])

    def test_windows_line_ends(self):
        """A call whose line ends are all \\r\\n reads as the plain one: the value's end, the value's opening and the
        tags around it.  A string value keeps every character that is not the format's (a value "NaN" stays "NaN")."""
        call = ('<tool_call>\n<function=f>\n<parameter=s>\nNaN\n</parameter>\n<parameter=n>\n3\n</parameter>\n'
                '<parameter=o>\n{"k": 1}\n</parameter>\n</function>\n</tool_call>')
        want = [{"s": "NaN", "n": 3, "o": {"k": 1}}]
        for body in (call, call.replace("\n", "\r\n"), call.replace("\n</parameter>\n", "\n</parameter>\r\n")):
            for step in (0, 1, 2, 3):
                with self.subTest(crlf=body.count("\r"), step=step):
                    events = self.parse(body, step)
                    self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"], want)
                    streamed = "".join(e.text for e in events if e.kind == "tool_args")
                    self.assertEqual(json.loads(streamed), want[0])
                    self.assertNotIn("\\r", streamed)          # (a line end is never the value's text)

    def test_a_surrogate_call_fails_the_request(self):
        """Through the server: the answer's request fails (the server's chunk reader turns the error into its
        server_error event) instead of a call whose arguments cannot be written going out."""
        svc, tok = service()
        req = {"messages": [{"role": "user", "content": "Hey there!"}], "max_tokens": 256,
               "tools": [{"type": "function", "function": {"name": "f", "parameters": {
                   "type": "object", "properties": {"o": {"type": "object"}}}}}]}
        body = '<tool_call>\n<function=f>\n<parameter=o>\n{"k": "\\ud800"}\n</parameter>\n</function>\n</tool_call>'
        with self.assertRaises(qwen4moe_chat.UnencodableValue):
            answered(svc, tok, req, body)


class ServerOnline(unittest.TestCase):
    """A server on a port, its engine scripted per request."""

    @classmethod
    def setUpClass(cls):
        cls.svc, cls.tok = service("Hmm.</think>Hello.")
        cls.httpd = server.serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, path, body=None, script=None):
        if script is not None:
            self.svc.engine = scripted(self.tok, script)
            frontend._TOOL_ORDERS.clear()
        req = urllib.request.Request(self.base + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()


class GoldensOverHttp(ServerOnline):
    """The goldens as a client sees them: every render case's prompt (/tokenize), every served parse case through
    Chat Completions and Anthropic Messages, whole and streamed (the stream's deltas merged as a client merges them)."""

    def test_every_render_golden_over_http(self):
        """Every render case through the server's /tokenize (a chat request's whole prompt, as /api/tokens counts it):
        the golden's prompt, or its error as the 400's message - the server's own readings as REQUEST_RENDER has
        them."""
        t, n = self.svc.template, 0
        for case in RENDER["cases"]:
            with self.subTest(case["id"]):
                want_case = REQUEST_RENDER[case["id"]]() if case["id"] in REQUEST_RENDER else case
                frontend._TOOL_ORDERS.clear()
                code, raw = self.post("/tokenize", request_of(case))
                out = json.loads(raw.decode("utf-8"))
                want = want_case if isinstance(want_case, str) else template_render(t, want_case)
                if isinstance(want, str) and isinstance(want_case, dict):
                    if not want_case.get("add_generation_prompt") or want_case.get("continue_final_message") is False:
                        want = template_render(t, {**want_case, "add_generation_prompt": True,
                                                   "continue_final_message": False})
                    self.assertEqual(code, 200, out)
                    self.assertEqual(self.tok.decode(out["tokens"]), want)
                else:
                    message = want if isinstance(want, str) else f"malformed request ({want['error']})"
                    self.assertEqual((code, out["error"]["message"]), (400, message))
                n += 1
        self.assertEqual(n, 110)

    def test_chat_completions(self):
        n = 0
        for case in served_cases():
            with self.subTest(case["id"]):
                want, script, body = served_expectation(case), script_of(case), parse_request(case)
                code, raw = self.post("/v1/chat/completions", body, script)
                self.assertEqual(code, 200, raw[:300])
                self.assertEqual(as_golden(json.loads(raw)["choices"][0]["message"]), want)
                code, raw = self.post("/v1/chat/completions", {**body, "stream": True}, script)
                self.assertEqual(code, 200, raw[:300])
                self.assertEqual(sse_message(raw), want)
                n += 1
        self.assertEqual(n, 88)

    def test_anthropic_messages(self):
        n = 0
        for case in served_cases():
            if case["options"].get("messages") or case["options"].get("json_schema") is not None:
                continue
            with self.subTest(case["id"]):
                want, script, body = served_expectation(case), script_of(case), anthropic_request(case)
                code, raw = self.post("/v1/messages", body, script)
                self.assertEqual(code, 200, raw[:300])
                self.assertEqual(anthropic_message(json.loads(raw)), want)
                code, raw = self.post("/v1/messages", {**body, "stream": True}, script)
                self.assertEqual(code, 200, raw[:300])
                self.assertEqual(anthropic_sse_message(raw), want)
                n += 1
        self.assertEqual(n, 78)


class Http(ServerOnline):
    """What a client sees: every template-error golden as a 400 with the template's message, /health's levels, the run
    config's level in the prompt, and the Responses API."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.svc.default_effort = "xhigh"            # (the run config's level)

    def call(self, path, body=None, script=None):
        code, raw = self.post(path, body, script)
        return code, json.loads(raw.decode("utf-8"))

    def test_health(self):
        code, h = self.call("/health")
        self.assertEqual(code, 200)
        self.assertEqual(h["thinking_levels"], ["none", "low", "high", "max"])
        self.assertEqual(h["defaults"]["reasoning_effort"], "max")
        self.assertTrue(h["history_thinking"])

    def test_every_template_error_golden(self):
        """The 13 cases the template refuses: a 400 with its message, word for word - but where the server reads a
        request its own way (REQUEST_RENDER: its effort words, JSON text arguments) the request is answered, and
        audio has the server's own 400."""
        answered_ids, refused = [], 0
        for case in RENDER["cases"]:
            if "expect_error" not in case:
                continue
            with self.subTest(case["id"]):
                code, out = self.call("/v1/chat/completions", request_of(case), "Hmm.</think>Hello.")
                own = REQUEST_RENDER[case["id"]]() if case["id"] in REQUEST_RENDER else None
                if isinstance(own, dict):
                    self.assertEqual(code, 200, out)
                    answered_ids.append(case["id"])
                    continue
                self.assertEqual(code, 400, out)
                self.assertEqual(out["error"]["type"], "invalid_request_error")
                self.assertEqual(out["error"]["message"], own or f"malformed request ({GOLDENS[case['id']]['error']})")
                refused += 1
        self.assertEqual(sorted(answered_ids), ["effort-invalid-medium", "effort-invalid-none",
                                                "effort-invalid-uppercase", "tool-call-string-arguments"])
        self.assertEqual(refused, 9)

    def test_conflicts_and_audio(self):
        hi = [{"role": "user", "content": "Hi"}]
        for body, message in (
                ({"messages": hi, "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "off"}},
                 "malformed request (Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.)"),
                ({"messages": hi, "reasoning_effort": "low", "chat_template_kwargs": {"enable_thinking": False,
                                                                                       "reasoning_effort": "high"}},
                 "malformed request (Conflicting thinking settings: enable_thinking=false with "
                 "reasoning_effort=high.)"),
                ({"messages": [{"role": "user", "content": [{"type": "audio_url", "audio_url": {"url": "a.wav"}}]}]},
                 qwen4moe_chat.AUDIO_REFUSED)):
            with self.subTest(body):
                code, out = self.call("/v1/chat/completions", body)
                self.assertEqual((code, out["error"]["message"]), (400, message))

    def test_chat(self):
        code, out = self.call("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}]},
                              "Hmm.</think>Hello.")
        self.assertEqual(code, 200, out)
        msg = out["choices"][0]["message"]
        self.assertEqual((msg.get("reasoning_content"), msg["content"]), ("Hmm.", "Hello."))
        self.assertIn("Reasoning effort is set to xhigh.", self.tok.decode(self.svc.engine.last_prompt))

    def test_responses_api(self):
        """The Responses API: a call, then its results (sent in another order) in tool turns, ordered by the calls."""
        tool = {"type": "function", "name": "get_time", "description": TOOLS["get_time"]["function"]["description"],
                "parameters": TOOLS["get_time"]["function"]["parameters"]}
        code, out = self.call("/v1/responses", {"model": "qwen4", "input": "Time in Paris?", "tools": [tool],
                                                "reasoning": {"effort": "low"}},
                              "Need the time.</think><tool_call>\n<function=get_time>\n<parameter=city>\nParis\n"
                              "</parameter>\n</function>\n</tool_call>")
        self.assertEqual(code, 200, out)
        self.assertEqual([c["text"] for o in out["output"] if o["type"] == "reasoning" for c in o["content"]],
                         ["Need the time."])
        made = [(o["name"], json.loads(o["arguments"])) for o in out["output"] if o["type"] == "function_call"]
        self.assertEqual(made, [("get_time", {"city": "Paris"})])
        prompt = self.tok.decode(self.svc.engine.last_prompt)
        self.assertTrue(prompt.startswith("<|im_start|>system\nReasoning effort is set to low.\n\n# Tools\n"))
        self.assertTrue(prompt.endswith("<|im_start|>user\nTime in Paris?<|im_end|>\n" + OPEN))
        call = '{"city": "%s"}'
        code, out = self.call("/v1/responses", {"model": "qwen4", "tools": [tool], "input": [
            {"role": "user", "content": "Time in Paris and Tokyo?"},
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Two cities."}]},
            {"type": "function_call", "call_id": "c1", "name": "get_time", "arguments": call % "Paris"},
            {"type": "function_call", "call_id": "c2", "name": "get_time", "arguments": call % "Tokyo"},
            {"type": "function_call_output", "call_id": "c2", "output": "Tokyo: 9:00"},
            {"type": "function_call_output", "call_id": "c1", "output": "Paris: 2:00"}]}, "Done.</think>Both noted.")
        self.assertEqual(code, 200, out)
        prompt = self.tok.decode(self.svc.engine.last_prompt)
        calls = "".join(f"<tool_call>\n<function=get_time>\n<parameter=city>\n{c}\n</parameter>\n</function>\n"
                        "</tool_call>" for c in ("Paris", "Tokyo"))
        self.assertTrue(prompt.endswith(
            "<|im_start|>user\nTime in Paris and Tokyo?<|im_end|>\n<|im_start|>assistant\n<think>Two cities.</think>"
            + calls + "<|im_end|>\n<|im_start|>tool\nParis: 2:00\n<|im_end|>\n<|im_start|>tool\nTokyo: 9:00\n"
            "<|im_end|>\n" + OPEN), prompt[-400:])


# ------------------------------------------------------------------------------------------------ beyond the goldens
SF_CALL = "<tool_call>\n<function=special_function>\n<parameter=arg1>\n1\n</parameter>\n</function>\n</tool_call>"
SFO_CALL = ("<tool_call>\n<function=special_function_with_opt>\n<parameter=arg1>\n2\n</parameter>\n</function>\n"
            "</tool_call>")
JSON_BODY = '<tool_call>\n{"name": "special_function", "arguments": {"arg1": 1}}\n</tool_call>'
# Outputs no golden covers (thinking off), each read by llama.cpp's own parser at c1ba741d too: (id, tools, output, the
# server's message, whether the server reads it the same way for Qwen3.8 - a choice it makes for every model, kept for
# Qwen4).  Each one keeps what the model wrote, where llama.cpp drops it.
SERVER_CHOICES = (
    # a <tool_call> inside a code fence or inline code is a quoted example, never a call.  llama.cpp: the fenced one
    # is a call (content "Example:\n```", the text after it dropped); the inline one ends the content ("Use `")
    ("fenced-call", ("special_function",), "Example:\n```\n" + SF_CALL + "\n```\nDone.",
     {"content": "Example:\n```\n" + SF_CALL + "\n```\nDone.", "tool_calls": []}, True),
    ("inline-code-call", ("special_function",), "Use `<tool_call>` tags.",
     {"content": "Use `<tool_call>` tags.", "tool_calls": []}, True),
    # text between two calls (parallel calls on) is the answer's text.  llama.cpp: the first call, the rest dropped
    ("text-between-calls", ("special_function", "special_function_with_opt"), SF_CALL + "Some text" + SFO_CALL,
     {"content": "Some text", "tool_calls": [_call(SF, arg1=1), _call("special_function_with_opt", arg1=2)]}, True),
    # a call whose </function> is missing ends at its </tool_call>.  llama.cpp drops the call
    ("call-without-function-end", ("special_function",),
     "<tool_call>\n<function=special_function>\n<parameter=arg1>\n1\n</parameter>\n</tool_call>",
     {"content": "", "tool_calls": [_call(SF, arg1=1)]}, True),
    # a call in another model's form (JSON) is the answer's text, as written (Qwen4's own rule: only Qwen's form is a
    # call; Qwen3.8's parser takes the JSON for a tool's name).  llama.cpp drops it
    ("json-call-body", ("special_function",), JSON_BODY, {"content": JSON_BODY, "tool_calls": []}, False),
)


class ServerChoices(unittest.TestCase):
    """SERVER_CHOICES: the parser fed whole, a character and three characters at a time; the server's answer path; and
    Qwen3.8's parser, which reads the shared ones alike."""

    @staticmethod
    def parse(text: str, tools, step: int, qwen4: bool = True) -> dict:
        p = OutputParser(thinking=False, tools=[TOOLS[n]["function"] for n in tools], stream_tools=True, qwen4=qwen4)
        step = step or len(text)
        events = []
        for i in range(0, len(text), step):
            events += p.feed(text[i:i + step])
        return state_of(events + p.finish())

    def test_the_parser(self):
        for cid, tools, text, want, _ in SERVER_CHOICES:
            for step in (0, 1, 3):
                with self.subTest(cid, step=step):
                    self.assertEqual(self.parse(text, tools, step), {"reasoning_content": "", **want})

    def test_through_the_server(self):
        svc, tok = service()
        for cid, tools, text, want, _ in SERVER_CHOICES:
            with self.subTest(cid):
                req = {"messages": [{"role": "user", "content": "Hey there!"}], "tools": [TOOLS[n] for n in tools],
                       "chat_template_kwargs": {"enable_thinking": False}, "parallel_tool_calls": True}
                prompt, msg, _ = answered(svc, tok, req, text)
                self.assertTrue(prompt.endswith(OFF))
                self.assertEqual(as_golden(msg), {"reasoning_content": "", **want})

    def test_qwen38_reads_the_shared_ones_alike(self):
        for cid, tools, text, want, shared in SERVER_CHOICES:
            with self.subTest(cid):
                same = self.parse(text, tools, 1, qwen4=False) == {"reasoning_content": "", **want}
                self.assertEqual(same, shared)


class LoopGuard(unittest.TestCase):
    """The loop guard's own turns (Service.prepare with the guard on) in Qwen4's form: a blocked call's result is a tool
    turn and the answer opens Qwen4's thinking after it; so do the turn that keeps a repeating conversation going and
    the one that resumes a thinking after a quoted end-of-turn token - which opens <think></think> with thinking off."""

    ROUNDS = (("nmcli -s connection show net | grep pmf", "pmf: 0 (default)"),
              ("grep -n RETRY src/uplink.cpp", "13:#define RETRY 2000"))

    def request(self, rounds: int) -> dict:
        msgs = [{"role": "user", "content": "find out why the module is offline"}]
        for i in range(rounds):
            cmd, out = self.ROUNDS[i % 2]
            call = {"id": f"c{i}", "type": "function",
                    "function": {"name": "bash", "arguments": json.dumps({"command": cmd})}}
            msgs += [{"role": "assistant", "content": "", "tool_calls": [call]},
                     {"role": "tool", "tool_call_id": f"c{i}", "content": out}]
        return {"messages": msgs, "tools": [{"type": "function", "function": {
            "name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}]}

    def test_its_turns(self):
        svc, tok = service()
        # the first command made TOOL_BLOCK times with the same result: blocked in this answer
        messages, tools, kw = openai_to_messages(self.request(2 * loop_guard.TOOL_BLOCK - 1), qwen4=True)
        ids, thinking, _ = svc.prepare(messages, tools, kw, 100, guard=True)
        self.assertTrue(thinking)
        self.assertTrue(tok.decode(ids).endswith(OPEN))
        blocked = {k: v for k, v in (kw.get("_blocked") or {}).items() if k != "_keep"}
        self.assertEqual([name for name, _ in blocked], ["bash"])
        for rep, suffix, thinks in blocked.values():
            text = tok.decode(suffix)
            self.assertTrue(text.startswith("<|im_end|>\n<|im_start|>tool\n[Not run."), text[:80])
            self.assertTrue(text.endswith(OPEN) and thinks, text[-80:])
        keep, thinks = kw["_blocked"]["_keep"][:2]
        self.assertTrue(tok.decode(keep).endswith("<|im_end|>\n" + OPEN) and thinks)
        resume, thinks = kw["_think_resume"]
        self.assertTrue(tok.decode(resume).startswith("<|im_end|>\n<|im_start|>user\n") and thinks)
        self.assertTrue(tok.decode(resume).endswith(OPEN))
        resume, thinks = svc._keep_suffix(tools, {"enable_thinking": False}, server.THINK_NOTE)
        self.assertTrue(tok.decode(resume).endswith(OFF))
        self.assertFalse(thinks)


class PackTemplate(unittest.TestCase):
    """The model's own template: a pack's chat_template.jinja is the one the server renders with (chat_template_path),
    and the template every tiny Qwen4 GGUF carries (tokenizer.chat_template; bench/qwen4moe/, made by
    tools/qwen4/make_tiny_gguf.py - not in the repository, so skipped where there is none) is tools/qwen4's copy."""

    def test_a_packs_own_template(self):
        with tempfile.TemporaryDirectory() as tmp:
            tok_dir = Path(tmp) / "tokenizer"
            tok_dir.mkdir()
            (tok_dir / "chat_template.jinja").write_bytes(qwen4moe_chat.TEMPLATE_FILE.read_bytes())
            path = server.chat_template_path(tok_dir)
            self.assertEqual(path, tok_dir / "chat_template.jinja")
            t = ChatTemplate(path)
            self.assertEqual((t.qwen4, t.qwen), (True, False))
            for case in RENDER["cases"]:
                with self.subTest(case["id"]):
                    self.assertEqual(template_render(t, case), GOLDENS[case["id"]])

    def test_the_ggufs_template(self):
        files = sorted((ROOT / "bench" / "qwen4moe").glob("q4tiny-*.gguf"))
        if not files:
            self.skipTest("no tiny Qwen4 GGUF in bench/qwen4moe/ (tools/qwen4/make_tiny_gguf.py writes them)")
        spec = importlib.util.spec_from_file_location("q4gguf_frontend_test", ROOT / "tools" / "qwen4" / "q4gguf.py")
        q4gguf = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = q4gguf
        spec.loader.exec_module(q4gguf)
        want = qwen4moe_chat.TEMPLATE_FILE.read_text(encoding="utf-8")
        for path in files:
            with self.subTest(path.name), q4gguf.GGUFReader(path) as gguf:
                self.assertEqual(gguf.get("tokenizer.chat_template"), want)


if __name__ == "__main__":
    unittest.main()
