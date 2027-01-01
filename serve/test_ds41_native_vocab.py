"""Optional offline1214 vocabulary regression; no model or server is started.

MAYA_DS41_HF_TOKENIZER=/local/1214/tokenizer.json \
MAYA_DS41_PACK_TOKENIZER=/local/pack/tokenizer \
    python -m unittest serve.test_ds41_native_vocab -v

Expected ID hashes come from the pinned official encoder/vocabulary, not from
this renderer. Revision, byte hashes and digest method are in the fixture.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / "fixtures/deepseek_v41_1214_native_vocab.json"


class ActualVocabulary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        hf_path = os.environ.get("MAYA_DS41_HF_TOKENIZER")
        pack_path = os.environ.get("MAYA_DS41_PACK_TOKENIZER")
        if not hf_path or not pack_path:
            raise unittest.SkipTest("set MAYA_DS41_HF_TOKENIZER and MAYA_DS41_PACK_TOKENIZER to local1214 assets")
        hf_path, pack_path = Path(hf_path), Path(pack_path)
        needed = [hf_path, pack_path / "vocab.json", pack_path / "merges.txt", pack_path / "tokenizer.json"]
        if any(not p.is_file() for p in needed):
            raise unittest.SkipTest("local1214 tokenizer files are missing; this test never downloads them")
        try:
            import regex  # noqa: F401; the packed tokenizer's optional dependency
            from tokenizers import Tokenizer as HFTokenizer
        except ModuleNotFoundError as e:
            if e.name not in ("regex", "tokenizers"):
                raise
            raise unittest.SkipTest(f"optional package {e.name} is not installed") from e
        from serve.server import ChatTemplate, MockEngine, Service
        from strata_tokenizer import Tokenizer

        cls.fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        expected = cls.fixture["reference"]["hf_tokenizer_sha256"]
        actual = hashlib.sha256(hf_path.read_bytes()).hexdigest()
        if actual != expected:
            raise AssertionError("local HF tokenizer does not match the pinned1214 vocabulary in the fixture")
        cls.hf = SimpleNamespace(backend_tokenizer=HFTokenizer.from_file(str(hf_path)))
        tok = Tokenizer.from_dir(pack_path)
        cls.service = Service(MockEngine(tok, "unused"), tok,
                              ChatTemplate(ROOT / "tools/ds4/chat_template.jinja"),
                              model_name="deepseek-v4.1-flash-1214-maya-mxfp4")

    def test_synthetic_histories_match_frozen_native_ids(self):
        from serve import ds41_encoding as reference
        from serve.frontend import (_TOOL_ORDERS, _TOOL_ORDERS_LOCK,
                                    deepseek_effort_kwargs, openai_to_messages)

        with _TOOL_ORDERS_LOCK:
            saved_orders = copy.deepcopy(_TOOL_ORDERS)
            _TOOL_ORDERS.clear()
        try:
            with patch.dict(os.environ, {"MAYA_DS4_KEEP_THINKING": "0"}):
                for case in self.fixture["cases"]:
                    with self.subTest(case=case["case"]):
                        with _TOOL_ORDERS_LOCK:
                            _TOOL_ORDERS.clear()
                        request = copy.deepcopy(case["request"])
                        original = copy.deepcopy(request)
                        messages, tools, kwargs = openai_to_messages(request, deepseek=True)
                        history = copy.deepcopy(messages)
                        schemas = [t if "function" in t else {"type": "function", "function": t}
                                   for t in tools or []]
                        if schemas:
                            if not history or history[0].get("role") != "system":
                                history.insert(0, {"role": "system", "content": ""})
                            history[0]["tools"] = schemas
                        prompt = reference.encode_messages(history,
                            thinking_mode="thinking" if request["chat_template_kwargs"]["enable_thinking"] else "chat",
                            reasoning_effort=deepseek_effort_kwargs(kwargs.get("reasoning_effort")).get("reasoning_effort"),
                            drop_thinking=True)
                        expected_ids = reference.tokenize_prompt(prompt, self.hf)
                        actual_ids = self.service.render_ids(messages, tools, kwargs)
                        self.assertEqual(len(expected_ids), case["native_tokens"])
                        self.assertEqual(hashlib.sha256(json.dumps(expected_ids).encode()).hexdigest(),
                                         case["official_ids_sha256"], "reference diverged from frozen official IDs")
                        self.assertEqual(actual_ids, expected_ids)
                        self.assertEqual(request, original)
        finally:
            with _TOOL_ORDERS_LOCK:
                _TOOL_ORDERS.clear()
                _TOOL_ORDERS.update(saved_orders)


if __name__ == "__main__":
    unittest.main()
