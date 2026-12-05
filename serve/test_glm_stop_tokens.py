"""Unit tests for GLM <|assistant|> / <|system|> token-ID stop handling (opt-in MAYA_GLM_ROLE_STOP)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import strata_tokenizer as ST  # noqa: E402
from serve import server as SV  # noqa: E402


def make_synthetic_glm_tokenizer(tmp_dir: Path) -> ST.Tokenizer:
    """Build a minimal byte-level BPE tokenizer with GLM special role and tool tokens."""
    tok_dir = tmp_dir / "tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)
    bs = [*range(ord("!"), ord("~") + 1), *range(ord("\xa1"), ord("\xac") + 1), *range(ord("\xae"), ord("\xff") + 1)]
    cs = bs[:] + [256 + n for n in range(256 - len(bs))]
    bs += [b for b in range(256) if b not in bs]
    vocab = {chr(c): b for b, c in zip(bs, cs)}
    specials = {
        "<|endoftext|>": 256,
        "[gMASK]": 257,
        "<sop>": 258,
        "<|system|>": 259,
        "<|user|>": 260,
        "<|assistant|>": 261,
        "<|observation|>": 262,
        "<think>": 263,
        "</think>": 264,
        "<tool_call>": 265,
        "</tool_call>": 266,
        "<arg_key>": 267,
        "</arg_key>": 268,
        "<arg_value>": 269,
        "</arg_value>": 270,
    }
    vocab.update(specials)
    (tok_dir / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (tok_dir / "merges.txt").write_text("a b", encoding="utf-8")
    # GGUF token type 3 = CONTROL (special); 1 = NORMAL
    types = [1] * len(vocab)
    for tid in specials.values():
        types[tid] = 3
    (tok_dir / "token_type.json").write_text(json.dumps(types), encoding="utf-8")
    (tok_dir / "tokenizer.json").write_text(json.dumps({"pre": "glm4"}), encoding="utf-8")
    return ST.Tokenizer.from_dir(tok_dir)


class FakeEngine:
    def __init__(self, seq: list[int], stop_on: set[int] | None = None, max_context: int = 32768):
        self.seq = list(seq)
        self.stop_on = set(stop_on or ())
        self.max_context = max_context
        self.info = {"logit_bias": 1}
        self.last = None

    def generate(self, prompt_ids, max_new, sampling=None, cancel=None, embeddings=None):
        produced = 0
        finish = "length"
        try:
            for tok in self.seq:
                if cancel is not None and cancel.is_set():
                    finish = "cancel"
                    break
                produced += 1
                yield tok
                if tok in self.stop_on:
                    finish = "stop"
                    break
                if produced >= max_new:
                    finish = "length"
                    break
            else:
                finish = "stop"
        finally:
            self.last = {
                "tokens": produced, "prompt_tokens": len(prompt_ids),
                "prompt_ms": 1.0, "decode_ms": 1.0, "finish": finish,
                "draft_acc": 0, "draft_off": 0, "reuse": 0, "hits": 0, "total": 0,
            }


def collect(svc: SV.Service, req: dict, stream: bool = False) -> dict:
    raw_tools = req.get("tools") or []
    tools = [
        {"name": t["function"]["name"], "description": t["function"].get("description", ""),
         "parameters": t["function"].get("parameters", {})}
        for t in raw_tools
    ]
    kw = {}
    ids, thinking, max_new = svc.prepare(req["messages"], tools, kw, req.get("max_tokens", 256))
    req2 = dict(req)
    if kw.get("_think_resume"):
        req2["_think_resume"] = kw["_think_resume"]
    chunks = SV.openai_chunks(svc, req2, ids, thinking, tools, max_new, threading.Event())
    if not stream:
        obj = SV.openai_collect(chunks)
        ch = obj["choices"][0]
        msg = ch["message"]
        return {
            "content": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or "",
            "tool_calls": msg.get("tool_calls") or [],
            "finish_reason": ch.get("finish_reason"),
        }
    content, reasoning, tcs = [], [], {}
    finish = None
    for obj in chunks:
        if obj is None:
            continue
        for ch in obj.get("choices") or []:
            d = ch.get("delta") or {}
            if d.get("content"):
                content.append(d["content"])
            if d.get("reasoning_content"):
                reasoning.append(d["reasoning_content"])
            for tc in d.get("tool_calls") or []:
                idx = tc.get("index", 0)
                slot = tcs.setdefault(idx, {"name": "", "arguments": ""})
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["arguments"] += fn["arguments"]
            if ch.get("finish_reason") is not None:
                finish = ch["finish_reason"]
    return {
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "tool_calls": [tcs[i] for i in sorted(tcs)],
        "finish_reason": finish,
    }


class GlmRoleStopTokenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        cls.tok = make_synthetic_glm_tokenizer(Path(cls._td.name))
        cls.tpl = SV.ChatTemplate(ROOT / "serve" / "glm5_chat_template.jinja", glm_dsa=True)
        cls.ID_SYS = cls.tok.encode("<|system|>", parse_special=True)[0]
        cls.ID_USER = cls.tok.encode("<|user|>", parse_special=True)[0]
        cls.ID_ASST = cls.tok.encode("<|assistant|>", parse_special=True)[0]
        cls.ID_OBS = cls.tok.encode("<|observation|>", parse_special=True)[0]
        cls.ID_EOS = cls.tok.encode("<|endoftext|>", parse_special=True)[0]
        cls.ID_TH_OPEN = cls.tok.encode("<think>", parse_special=True)[0]
        cls.ID_TH_END = cls.tok.encode("</think>", parse_special=True)[0]
        cls.ID_TC_OPEN = cls.tok.encode("<tool_call>", parse_special=True)[0]
        cls.ID_TC_END = cls.tok.encode("</tool_call>", parse_special=True)[0]
        cls.ID_AK_OPEN = cls.tok.encode("<arg_key>", parse_special=True)[0]
        cls.ID_AK_END = cls.tok.encode("</arg_key>", parse_special=True)[0]
        cls.ID_AV_OPEN = cls.tok.encode("<arg_value>", parse_special=True)[0]
        cls.ID_AV_END = cls.tok.encode("</arg_value>", parse_special=True)[0]

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def _service(self, seq: list[int], stop_on: set[int] | None = None, role_stop: bool = True):
        old = os.environ.get("MAYA_GLM_ROLE_STOP")
        try:
            if role_stop:
                os.environ["MAYA_GLM_ROLE_STOP"] = "1"
            else:
                os.environ.pop("MAYA_GLM_ROLE_STOP", None)
            eng = FakeEngine(seq, stop_on=stop_on)
            return SV.Service(eng, self.tok, self.tpl, "glm-5.3-test"), eng
        finally:
            if old is None:
                os.environ.pop("MAYA_GLM_ROLE_STOP", None)
            else:
                os.environ["MAYA_GLM_ROLE_STOP"] = old

    def test_stop_ids_and_opt_in_switch(self):
        svc, _ = self._service([])
        self.assertTrue({self.ID_EOS, self.ID_SYS, self.ID_USER, self.ID_ASST, self.ID_OBS}.issubset(svc.stop_ids))
        self.assertTrue({self.ID_EOS, self.ID_SYS, self.ID_USER, self.ID_ASST, self.ID_OBS}.issubset(svc.eos_ids))
        # Never matched via plain-text substring scanning
        self.assertNotIn("<|assistant|>", svc.stop_texts)
        self.assertNotIn("<|system|>", svc.stop_texts)

        # the default (switch off): the stop set as before
        svc_def, _ = self._service([], role_stop=False)
        self.assertNotIn(self.ID_ASST, svc_def.stop_ids)
        self.assertNotIn(self.ID_SYS, svc_def.stop_ids)
        self.assertTrue({self.ID_EOS, self.ID_USER, self.ID_OBS}.issubset(svc_def.stop_ids))

    def test_special_assistant_and_system_stop_cleanly(self):
        req = {"messages": [{"role": "user", "content": "Return JSON."}], "max_tokens": 256}
        for stop_tok in (self.ID_ASST, self.ID_SYS):
            seq = (
                self.tok.encode("Plan.", parse_special=False)
                + [self.ID_TH_END]
                + self.tok.encode('{"ok":true}', parse_special=False)
                + [stop_tok, self.ID_TH_OPEN]
                + self.tok.encode("Spurious second cycle", parse_special=False)
                + [self.ID_TH_END]
                + self.tok.encode("Duplicate", parse_special=False)
                + [self.ID_USER]
            )
            for stream in (False, True):
                svc, _ = self._service(seq, stop_on={self.ID_EOS, self.ID_USER, self.ID_OBS})
                out = collect(svc, req, stream=stream)
                self.assertEqual(out["finish_reason"], "stop")
                self.assertEqual(out["content"], '{"ok":true}')
                self.assertNotIn("<|assistant|>", out["content"])
                self.assertNotIn("<|system|>", out["content"])

    def test_literal_role_strings_in_code_json_and_prose_stay_intact(self):
        req = {"messages": [{"role": "user", "content": "Explain."}], "max_tokens": 256}
        for body in (
            '```python\nTAG = "<|assistant|>"\nSYS = "<|system|>"\n```',
            '{"marker": "<|assistant|>", "sys": "<|system|>"}',
            "GLM uses <|assistant|> and <|system|> as special markers.",
        ):
            seq = (
                self.tok.encode("Think.", parse_special=False)
                + [self.ID_TH_END]
                + self.tok.encode(body, parse_special=False)
                + [self.ID_ASST]
            )
            for stream in (False, True):
                svc, _ = self._service(seq, stop_on={self.ID_EOS, self.ID_SYS, self.ID_USER, self.ID_ASST, self.ID_OBS})
                out = collect(svc, req, stream=stream)
                self.assertEqual(out["finish_reason"], "stop")
                self.assertEqual(out["content"], body)

    def test_tool_call_followed_by_assistant_token_parses_cleanly(self):
        tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
        req = {"messages": [{"role": "user", "content": "Weather?"}], "tools": tools, "max_tokens": 256}
        seq = (
            self.tok.encode("Call tool.", parse_special=False)
            + [self.ID_TH_END, self.ID_TC_OPEN]
            + self.tok.encode("get_weather", parse_special=False)
            + [self.ID_AK_OPEN] + self.tok.encode("city", parse_special=False) + [self.ID_AK_END]
            + [self.ID_AV_OPEN] + self.tok.encode("Berlin", parse_special=False) + [self.ID_AV_END]
            + [self.ID_TC_END, self.ID_ASST]
            + self.tok.encode("Should not emit", parse_special=False)
        )
        for stream in (False, True):
            svc, _ = self._service(seq, stop_on={self.ID_EOS, self.ID_SYS, self.ID_USER, self.ID_ASST, self.ID_OBS})
            out = collect(svc, req, stream=stream)
            self.assertEqual(out["finish_reason"], "tool_calls")
            self.assertEqual(len(out["tool_calls"]), 1)
            self.assertEqual(out["content"], "")

    def test_held_prefix_flushed_before_assistant_stop(self):
        req = {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 256}
        seq = (
            self.tok.encode("Think.", parse_special=False)
            + [self.ID_TH_END]
            + self.tok.encode("a <", parse_special=False)
            + [self.ID_ASST]
        )
        for stream in (False, True):
            svc, _ = self._service(seq, stop_on={self.ID_EOS, self.ID_SYS, self.ID_USER, self.ID_ASST, self.ID_OBS})
            out = collect(svc, req, stream=stream)
            self.assertEqual(out["finish_reason"], "stop")
            self.assertEqual(out["content"], "a <")

    def test_role_stop_env_in_config_propagated(self):
        old = os.environ.get("MAYA_GLM_ROLE_STOP")
        try:
            os.environ.pop("MAYA_GLM_ROLE_STOP", None)
            SV.apply_server_env({"env": {"MAYA_GLM_ROLE_STOP": "1"}})
            self.assertEqual(os.environ.get("MAYA_GLM_ROLE_STOP"), "1")
        finally:
            if old is None:
                os.environ.pop("MAYA_GLM_ROLE_STOP", None)
            else:
                os.environ["MAYA_GLM_ROLE_STOP"] = old


if __name__ == "__main__":
    unittest.main(verbosity=2)
