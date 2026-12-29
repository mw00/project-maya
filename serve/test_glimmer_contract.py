# SPDX-License-Identifier: MIT
"""serve/test_glimmer_contract.py - maya-glimmer family registration and stdio server contract."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools import maya_quants as Q  # noqa: E402
from serve import gpu_map  # noqa: E402
from serve import models as M  # noqa: E402
from serve import server as S  # noqa: E402


class GlimmerRegistrationTests(unittest.TestCase):
    def test_family_registered_in_maya_quants(self):
        self.assertIn("glimmer", Q.FAMILIES)
        self.assertIn("glimmer", Q.MODEL)
        self.assertEqual(Q.family_of({"exe": "/build/maya-glimmer", "args": []}), "glimmer")
        self.assertEqual(Q.family_of({"exe": "/build/maya-glimmer.exe", "installer": {"family": "glimmer"}}), "glimmer")
        self.assertEqual(Q.config_stem("glimmer", ""), "maya-glimmer")

    def test_models_settings_round_trip_and_apply(self):
        cfg = {
            "exe": "/b/maya-glimmer",
            "gpu": [0],
            "args": [
                "--serve", "--model", "/models/Muse-Glimmer/Muse.gguf",
                "--draft", "/models/Muse-Glimmer/dflash.gguf",
                "--max-context", "32768", "--kv", "q4", "--parallel", "4",
                "--reserve-gb", "2", "--draft-widths",
            ],
            "installer": {"family": "glimmer"},
        }
        self.assertEqual(M.pack_of(cfg), Path("/models/Muse-Glimmer/maya-glimmer"))
        self.assertIn("glimmer", M.CONTEXT_TESTED)
        self.assertEqual(M.drafter_of(cfg), Path("/models/Muse-Glimmer/dflash.gguf"))
        runs = M.runs_from(cfg)
        self.assertIn(Path("/models/Muse-Glimmer/Muse.gguf").resolve(), runs)
        self.assertIn(Path("/models/Muse-Glimmer/dflash.gguf").resolve(), runs)

        # Full settings_of -> apply round-trip must succeed (including images=False and float reserve_gb=2.0).
        s = M.settings_of(cfg)
        self.assertEqual(s["images"], False)
        self.assertEqual(s["reserve_gb"], 2.0)
        out = M.apply(cfg, s)
        self.assertIn("--reserve-gb", out["args"])
        self.assertEqual(M.flag(out["args"], "--reserve-gb"), "2")

        # Enabling images on text-only Glimmer raises a clear error.
        with self.assertRaises(ValueError):
            M.apply(cfg, {"images": True})

        # Disabling drafting must strip dangling --draft-widths and sync installer.drafting.
        out_off = M.apply(cfg, {"draft": "none"})
        self.assertEqual(M.flag(out_off["args"], "--drafting"), "off")
        self.assertNotIn("--draft-widths", out_off["args"])
        self.assertEqual(out_off["installer"]["drafting"], "off")

        # Re-enabling drafting drops --drafting and restores installer.drafting = dflash2.
        out_on = M.apply(out_off, {"draft": "dflash2"})
        self.assertIsNone(M.flag(out_on["args"], "--drafting"))
        self.assertEqual(out_on["installer"]["drafting"], "dflash2")

        # Requesting dflash2 without --draft must be rejected, and saving unrelated settings must not add --drafting off.
        cfg_nodraft = {
            "exe": "/b/maya-glimmer",
            "gpu": [0],
            "args": ["--serve", "--model", "/models/Muse-Glimmer/Muse.gguf", "-c", "65536"],
            "installer": {"family": "glimmer"},
        }
        self.assertEqual(M.settings_of(cfg_nodraft)["context"], 65536)
        out_nd = M.apply(cfg_nodraft, {"parallel": 2})
        self.assertEqual(M.flag(out_nd["args"], "--max-context"), "65536")
        self.assertNotIn("-c", out_nd["args"])
        self.assertIsNone(M.flag(out_nd["args"], "--drafting"))
        with self.assertRaises(ValueError):
            M.apply(cfg_nodraft, {"draft": "dflash2"})

        # Single-GPU enforcement and dropping stale --gpus/--gpu/--device on GPU change.
        with self.assertRaises(ValueError):
            M.apply(cfg, {"gpus": [0, 1]})
        cfg_gpu_flag = {**cfg, "args": cfg["args"] + ["--gpus", "0"]}
        out_g1 = M.apply(cfg_gpu_flag, {"gpus": [1]})
        self.assertEqual(out_g1["gpu"], [1])
        self.assertIsNone(M.flag(out_g1["args"], "--gpus"))

        # --reserve-gb is Host RAM kept free (accepts up to 128 GB; rejects multi-GPU comma lists).
        out_ram = M.apply(cfg, {"reserve_gb": 96})
        self.assertEqual(M.flag(out_ram["args"], "--reserve-gb"), "96")
        self.assertEqual(M.settings_of(out_ram)["reserve_gb"], 96.0)
        with self.assertRaises(ValueError):
            M.apply(cfg, {"reserve_gb": "2,4"})

    def test_vram_stat_and_multi_gpu_engine_args_contract(self):
        # gpu_map.parse must accept maya-glimmer's integer-byte VRAM line.
        vram = ("VRAM dev=0 pci=0000:01:00.0 total=34359738368 free=15032385536 "
                "weights=16106127360 kv=2147483648 drafter=1073741824")
        parsed = gpu_map.parse(vram)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["total"], 34359738368)
        self.assertEqual(parsed["weights"], 16106127360)
        self.assertEqual(parsed["kv"], 2147483648)

        # StrataEngine._parse_stat must parse maya-glimmer's key=value STAT line.
        eng = S.StrataEngine.__new__(S.StrataEngine)
        eng._parse_stat("STAT tok_s=123.4 ms_tok=8.10 active=2")
        self.assertAlmostEqual(eng.stat["tok_s"], 123.4, places=1)
        self.assertEqual(eng.stat["active"], 2.0)

        # engine_args must NOT append --layer-split for single-GPU maya-glimmer even when cfg lists >1 GPU.
        cfg = {
            "exe": "/b/maya-glimmer",
            "gpu": [0, 1],
            "args": ["--serve", "--model", "/m/Muse.gguf", "--max-context", "32768"],
            "installer": {"family": "glimmer"},
        }
        ea = S.engine_args(cfg)
        self.assertNotIn("--layer-split", ea)

    def test_tool_choice_required_sets_and_forwards_starts_with_empty_prefill(self):
        import tempfile
        from serve.frontend import ChatTemplate, anthropic_to_messages, openai_to_messages
        from serve.test_glimmer_frontend import SAMPLE_TEMPLATE

        class FakeTok:
            special_tokens = {"<|message|>": 200006}

            def encode(self, s):
                return [100 + (ord(c) % 50) for c in s]

        class FakeEng:
            info = {"starts": 1, "engine_kind": "glimmer"}
            max_context = 32768

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "chat_template.jinja"
            p.write_text(SAMPLE_TEMPLATE, encoding="utf-8")
            tpl = ChatTemplate(p)
            svc = S.Service.__new__(S.Service)
            svc.template = tpl
            svc.tok = FakeTok()
            svc.engine = FakeEng()
            svc.loop_guard = False
            svc.default_effort = None
            svc.vision = None
            svc.embeddings = type("E", (), {"path": None})()
            svc.think_close_ids = []
            svc.think_text_id = None
            svc.ik2_hidden_think = False
            svc.fit_max_tokens = False
            svc._as_written = lambda ids: ids
            svc.render_ids = lambda m, t, k, prefill="": [200000, 1, 2]

            tools_def = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
            msgs, tools, kw = openai_to_messages(
                {"messages": [{"role": "user", "content": "hi"}], "tools": tools_def, "tool_choice": "required"},
                glimmer=True,
            )
            svc.prepare(msgs, tools, kw, max_new=64)
            self.assertEqual(kw["_prefill"], "")
            self.assertIsNotNone(kw["_starts"])
            self.assertEqual(len(kw["_starts"]), 1)
            self.assertEqual(kw["_starts"][0][-1], 200006)

            # Verify sampling_keys emits starts= when _starts is forwarded (with empty _prefill).
            wire = S.StrataEngine.sampling_keys({"temperature": 0, "_prefill": kw["_prefill"], "_starts": kw["_starts"]})
            self.assertIn(" starts=", wire)

            # Anthropic tool_choice={"type":"any"} also sets _force_tool="" -> _starts.
            amsgs, atools, akw = anthropic_to_messages(
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}],
                    "tool_choice": {"type": "any"},
                },
                glimmer=True,
            )
            svc.prepare(amsgs, atools, akw, max_new=64)
            self.assertEqual(akw["_prefill"], "")
            self.assertEqual(akw["_starts"], kw["_starts"])

            # Over GL_MAX_START_SEQS (256) or GL_MAX_START_LEN (32) must fall back to None instead of sending invalid starts=.
            many = [{"name": f"t{i}"} for i in range(257)]
            self.assertIsNone(svc._call_openings(many))
            long_name = [{"name": "x" * 40}]
            self.assertIsNone(svc._call_openings(long_name))

            # Verify all 4 HTTP handler forwarding guards accept _starts even when _prefill == "".
            src = (ROOT / "serve" / "server.py").read_text(encoding="utf-8")
            self.assertEqual(src.count('if kw.get("_prefill") or kw.get("_starts"):'), 4)


if __name__ == "__main__":
    unittest.main()
