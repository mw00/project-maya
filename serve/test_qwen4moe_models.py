# Project Maya - qwen4moe
"""serve/test_qwen4moe_models.py - Qwen4-35B-A3B (maya-qwen4moe) on the Models page and in /api/pull: a config as the
setup writes it read back (the GGUF read in place, the trained context from its header, the settings shown, the
drafting its file allows), the settings written back as the engine's own flags only, what the engine does not have yet
said in plain words, the files it runs from and what deleting it deletes, and its catalog rows (the manifest read by
the setup's own reader).  Tiny header-only GGUFs stand in for the model; no GPU, no network, no engine.

    python -m unittest serve.test_qwen4moe_models -v
"""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import model_pull
from serve import models as M

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import maya_quants as Q  # noqa: E402

try:
    import qwen4moe_setup as S  # noqa: E402  (the setup's own module: its config's arguments, its manifest reader)
except ImportError:  # pragma: no cover - the setup not in this tree
    S = None
try:
    import qwen4moe_detect as QD  # noqa: E402
except ImportError:  # pragma: no cover
    QD = None

PART1 = "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
PART2 = "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
# the flags maya-qwen4moe takes (src/qwen4moe/q4_main.cpp; it stops at any other) and the setup's option flags
ENGINE_FLAGS = {"--serve", "--model", "--gguf", "-m", "--max-context", "--ctx", "--kv", "--drafting", "--cpu-threads",
                "--prefill-chunk", "--parallel", "--eos", "--backend", "--cal-file", "--gpus", "--reserve-gb",
                "--layer-split", "--profile"}
GLM_FLAGS = ("--vram-reserve-mib", "--expert-cache", "--kv-streaming", "--kv-resident", "--dflash", "--prefill",
             "--ablate", "--ablate-default", "--tp", "--glm-pack", "--pack")


def gguf(path: Path, kv: dict, tensors: list) -> Path:
    """A GGUF v3 header (no tensor data): kv {key: str | int (u32) | ("u16" | "i32", int)}, tensors [name]."""
    def gstr(x: str) -> bytes:
        b = x.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    out = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kv)))
    for k, v in kv.items():
        out += gstr(k)
        if isinstance(v, str):
            out += struct.pack("<I", 8) + gstr(v)
        elif isinstance(v, tuple):
            out += struct.pack("<I", {"u16": 2, "i32": 5}[v[0]]) + struct.pack({"u16": "<H", "i32": "<i"}[v[0]], v[1])
        else:
            out += struct.pack("<II", 4, v)
    for i, name in enumerate(tensors):
        out += gstr(name) + struct.pack("<IQIQ", 1, 4, 0, i * 32)     # (one dimension of 4, F32)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))
    return path


def model_kv(mtp: bool = True, **more) -> dict:
    """Qwen4-35B-A3B's header, as unsloth's files say it (block_count 41 with the MTP layer, 40 without)."""
    return {"general.architecture": "qwen4exp", "general.name": "Qwen4-35B-A3B", "qwen4exp.context_length": 1048576,
            "qwen4exp.block_count": 41 if mtp else 40, "qwen4exp.nextn_predict_layers": 1 if mtp else 0,
            "qwen4exp.expert_count": 256, "tokenizer.ggml.pre": "qwen4", **more}


def quant_files(model: Path, name: str = "UD-Q4_K_XL", mtp: bool = True, part2: bool = True) -> Path:
    """A quant's two parts in its folder of the model's (as `hf download` lays the repo out); the first part."""
    trunk = ["blk.0.hc_attn_norm.weight", "blk.0.ffn_gate_inp.weight"]
    trunk += ["blk.40.nextn.eh_proj.weight"] if mtp else []
    stem = f"Qwen4-35B-A3B-{name}"
    first = gguf(model / name / f"{stem}-00001-of-00002.gguf",
                 model_kv(mtp, **{"split.no": ("u16", 0), "split.count": ("u16", 2),
                                  "split.tensors.count": ("i32", len(trunk) + 1)}), trunk)
    if part2:                                          # (the last part: the engram table alone)
        gguf(model / name / f"{stem}-00002-of-00002.gguf",
             {"general.architecture": "qwen4exp", "split.no": ("u16", 1), "split.count": ("u16", 2),
              "split.tensors.count": ("i32", len(trunk) + 1)}, ["per_layer_token_embd.weight"])
    return first


def setup_config(root: Path, models_dir: Path, name: str = "UD-Q4_K_XL", backend: str = "cuda", gpus=(0,),
                 drafting: str = "auto", **files) -> tuple:
    """A config as maya.py's write_config_qwen4moe writes it (the arguments: tools/qwen4moe_setup.py engine_args),
    written to <root>/maya-qwen4-<key>.json; (its path, the config)."""
    model = models_dir / "Qwen4-35B-A3B"
    key = name.lower()
    first = model / name / f"Qwen4-35B-A3B-{name}-00001-of-00002.gguf"
    cal = model / "maya-qwen4moe" / f"qwen4moe-calibration-{key}.txt"
    args = ["--serve", "--model", str(first), "--max-context", "32768", "--kv", "f16"]
    args += ["--backend", {"hip": "hip", "intel": "sycl"}[backend]] if backend in ("hip", "intel") else []
    args += ["--gpus", ",".join(str(i) for i in range(len(gpus)))] if len(gpus) > 1 else []
    args += ["--drafting", drafting, "--cal-file", str(cal)]
    tok = model / "maya-qwen4moe" / "tokenizer"
    tok.mkdir(parents=True, exist_ok=True)
    (model / "maya-qwen4moe" / "sources.json").write_text(json.dumps({"name": first.name, "size": 1}), encoding="utf-8")
    cfg = {"exe": str(root / "build" / "maya-qwen4moe"), "backend": backend, "gpu": list(gpus), "args": args,
           "cwd": str(root), "tokenizer": str(tok), "chat_template": str(tok / "chat_template.jinja"),
           "model_name": "qwen4-35b-a3b", "port": 8080,
           "sampling": dict(Q.MODEL_DEFAULTS[Q.QWEN4][0]), "reasoning_effort": "high",
           "installer": {"family": "qwen4moe", "quant": name, "qwen4moe_quant": key, "drafting": drafting,
                         "models_dir": str(models_dir), "model_dir": str(model), "cal_file": str(cal)}, **files}
    path = root / f"{Q.config_stem(Q.QWEN4, key)}.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path, cfg


class Base(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.d = Path(self._td.name)
        self.root, self.models = self.d / "maya", self.d / "models"
        self.root.mkdir()
        self.models.mkdir()
        self.model = self.models / "Qwen4-35B-A3B"

    def flags(self, args):
        return {str(a) for a in args if str(a).startswith("-") and not str(a).lstrip("-").isdigit()}


class Reading(Base):
    def test_family_pack_and_trained_context(self):
        first = quant_files(self.model)
        _, cfg = setup_config(self.root, self.models)
        self.assertEqual(M.family(cfg), "qwen4moe")
        self.assertEqual(M.pack_of(cfg), self.model / "maya-qwen4moe")     # (the setup's folder stands for a pack)
        self.assertEqual(M.trained_context_of(cfg), 1048576)                # (qwen4exp.context_length, part 1)
        for f in ("--gguf", "-m"):                                         # (maya-qwen4moe's other names for it)
            other = dict(cfg, args=[f, str(first), "--ctx", "65536"])
            self.assertEqual(M.pack_of(other), self.model / "maya-qwen4moe", f)
            self.assertEqual(M.settings_of(other)["context"], 65536, f)
        self.assertEqual(M.qwen4moe_gguf(cfg), first)

    def test_the_settings_shown(self):
        quant_files(self.model)
        _, cfg = setup_config(self.root, self.models)
        s = M.settings_of(cfg)
        self.assertEqual((s["context"], s["gpus"], s["images"], s["parallel"], s["kv"], s["draft"]),
                         (32768, [0], False, 1, "f16", "auto"))
        self.assertEqual((s["reserve_gb"], s["prefill_chunk"], s["cpu_threads"], s["ablate"]),
                         (None, None, None, False))
        for how, shown in (("auto", "auto"), ("mtp", "mtp"), ("off", "none")):
            self.assertEqual(M.qwen4moe_draft_of(["--drafting", how]), shown)
        self.assertEqual(M.qwen4moe_draft_of([]), "auto")                    # (the engine's default)
        self.assertEqual(M.quant_label(cfg, self.root / "maya-qwen4-ud-q4_k_xl.json"), "UD-Q4_K_XL")

    @unittest.skipIf(QD is None, "tools/qwen4moe_detect.py is not in this tree")
    def test_drafting_offered_where_the_gguf_has_its_mtp_layer(self):
        quant_files(self.model)
        _, cfg = setup_config(self.root, self.models)
        self.assertIs(M.qwen4moe_has_mtp(cfg), True)
        c = M.choices(cfg)
        self.assertEqual((c["draft"], c["images"], c["kv"]),
                         (["auto", "on", "mtp", "lookup", "mtp+lookup", "none"], False, ["q8", "f16"]))
        self.assertEqual(c["ablate"], {"available": False,                    # (no direction file recorded)
                                       "why": "no refusal direction file for this model (its repo ships none yet)"})
        quant_files(self.model, "UD-IQ1_S", mtp=False)                    # (a GGUF without the MTP layer)
        _, plain = setup_config(self.root, self.models, "UD-IQ1_S")
        self.assertIs(M.qwen4moe_has_mtp(plain), False)
        self.assertEqual(M.choices(plain)["draft"], ["auto", "on", "lookup", "none"])
        with self.assertRaisesRegex(ValueError, "no MTP layer"):
            M.apply(plain, {"draft": "mtp"})
        quant_files(self.model, "UD-IQ2_M", part2=False)                  # (a part missing: not known - offered)
        _, half = setup_config(self.root, self.models, "UD-IQ2_M")
        self.assertIsNone(M.qwen4moe_has_mtp(half))
        self.assertEqual(M.choices(half)["draft"], ["auto", "on", "mtp", "lookup", "mtp+lookup", "none"])
        _, gone = setup_config(self.root, self.models, "UD-Q8_K_XL")      # (no file at all)
        self.assertIsNone(M.qwen4moe_has_mtp(gone))

    def test_intel(self):
        """On an Arc card: plain decoding and text only for now."""
        quant_files(self.model)
        _, cfg = setup_config(self.root, self.models, backend="intel", drafting="off")
        self.assertEqual(M.choices(cfg)["draft"], ["none"])
        self.assertEqual(M.settings_of(cfg)["draft"], "none")
        with self.assertRaisesRegex(ValueError, "not on Intel GPUs"):
            M.apply(cfg, {"draft": "auto"})
        out = M.apply(cfg, {"kv": "q8"})
        self.assertEqual(M.flag(out["args"], "--backend"), "sycl")          # (the setup's backend kept)
        self.assertEqual(M.flag(out["args"], "--drafting"), "off")
        _, auto = setup_config(self.root, self.models, backend="intel")     # (the setup writes --drafting auto)
        self.assertEqual((M.settings_of(auto)["draft"], M.choices(auto)["draft"]), ("none", ["none"]))   # (plan D3)
        self.assertEqual(M.apply(auto, M.shown_settings(auto))["args"], auto["args"])   # (what it shows: no change)

    def test_pictures_where_the_setup_wrote_the_vision_file(self):
        """--mmproj (written only where the built engine takes it): pictures on, but never on Intel yet (plan D3)."""
        quant_files(self.model)
        _, cfg = setup_config(self.root, self.models)
        cfg["args"] += ["--mmproj", str(self.model / "mmproj-F16.gguf")]
        self.assertEqual((M.choices(cfg)["images"], M.settings_of(cfg)["images"]), (True, True))
        M.apply(cfg, {"images": True})                                     # (what it is: fine)
        _, arc = setup_config(self.root, self.models, backend="intel")
        arc["args"] += ["--mmproj", str(self.model / "mmproj-F16.gguf")]
        self.assertEqual((M.choices(arc)["images"], M.settings_of(arc)["images"]), (False, False))
        with self.assertRaisesRegex(ValueError, "vision projector"):
            M.apply(arc, {"images": True})

    def test_the_contexts_offered(self):
        quant_files(self.model)
        path, _ = setup_config(self.root, self.models)
        d = M.describe(path, None)
        self.assertEqual(d["context_range"]["max"], 1048576)
        self.assertEqual(d["context_range"]["trained"], 1048576)
        self.assertEqual(d["context_range"]["tested"], 32768)               # (CONTEXT_TESTED["qwen4moe"])
        self.assertEqual(d["contexts"], M.QWEN4MOE_CONTEXTS)
        if S is not None:
            self.assertEqual(M.QWEN4MOE_CONTEXTS, list(S.CONTEXTS))           # (the setup's choices)
            self.assertIn(S.DEFAULT_CONTEXT, M.QWEN4MOE_CONTEXTS)
        self.assertEqual(M.CONTEXT_TESTED["qwen4moe"], 32768)


class Writing(Base):
    def test_precise_scalar_reserve_noop_does_not_round_or_replace_flags(self):
        quant_files(self.model)
        path, cfg = setup_config(self.root, self.models)
        cfg["args"] += ["--reserve-gb", "2", "--reserve-gb", "1.23456789"]
        path.write_text(json.dumps(cfg), encoding="utf-8")
        shown = M.shown_settings(cfg)
        self.assertEqual(shown["reserve_gb"], 1.23456789)
        for settings in ({}, shown, {**shown, "context": 65536}):
            with self.subTest(settings=settings):
                out = M.apply(cfg, settings)
                self.assertEqual([out["args"][i + 1] for i, a in enumerate(out["args"][:-1])
                                  if a == "--reserve-gb"], ["2", "1.23456789"])
                self.assertEqual(M.shown_settings(out)["reserve_gb"], 1.23456789)
        saved = M.save(path, shown)
        self.assertFalse(saved["changed"])
        self.assertEqual(M.read(path)["args"], cfg["args"])
        edited = M.apply(cfg, {"reserve_gb": 1.234567891})
        self.assertEqual(M.shown_settings(edited)["reserve_gb"], 1.234567891)
        self.assertEqual(edited["args"].count("--reserve-gb"), 1)

    def test_reserve_list_full_form_noop_preserves_tokens_with_aliases(self):
        quant_files(self.model)
        _, cfg = setup_config(self.root, self.models, gpus=(2, 0))
        cfg["args"] = M.drop_flag(cfg["args"], "--max-context") + [
            "--ctx", "32768", "--max-context", "65536", "--ctx", "98304",
            "--prefill-chunk", "32", "--prefill", "auto",
            "--reserve-gb", "8.00, 0.000"]
        shown = M.shown_settings(cfg)
        self.assertEqual((shown["reserve_gb"], shown["context"], shown["prefill_chunk"]), ("8,0", 98304, None))
        before = json.loads(json.dumps(cfg))
        for settings in ({}, shown, {**shown, "reserve_gb": "8.0,0.0"}):
            with self.subTest(settings=settings):
                self.assertEqual(M.apply(cfg, settings)["args"], cfg["args"])
        self.assertEqual(cfg, before)

    def test_reserve_list_last_value_survives_unrelated_full_form_edits(self):
        quant_files(self.model)
        _, cfg = setup_config(self.root, self.models, gpus=(0, 1))
        cfg["args"] += ["--reserve-gb", "1,2", "--prefill", "auto", "--reserve-gb", "8.00, 0.000"]
        before = json.loads(json.dumps(cfg))
        shown = M.shown_settings(cfg)
        self.assertEqual(shown["reserve_gb"], "8,0")
        for edit in ({"context": 65536}, {"prefill_chunk": 1}, {"draft": "lookup"}, {"env": {"EDITOR_TEST": "1"}}):
            with self.subTest(edit=edit):
                out = M.apply(cfg, {**shown, **edit})
                self.assertEqual(M.shown_settings(out)["reserve_gb"], "8,0")
                self.assertEqual([out["args"][i + 1] for i, a in enumerate(out["args"][:-1]) if a == "--reserve-gb"],
                                 ["1,2", "8.00, 0.000"])
                for key, value in edit.items():
                    self.assertEqual(M.settings_of(out)[key], value)
        self.assertEqual(cfg, before)

    def test_explicit_reserve_list_edit_replaces_all_occurrences(self):
        quant_files(self.model)
        _, cfg = setup_config(self.root, self.models, gpus=(0, 1))
        cfg["args"] += ["--reserve-gb", "1,2", "--reserve-gb", "8.0,0"]
        before = json.loads(json.dumps(cfg))
        shown = M.shown_settings(cfg)
        for value, expected in (("0,8.5", "0,8.5"), (2.5, 2.5), (None, None), ("", None)):
            with self.subTest(value=value):
                out = M.apply(cfg, {**shown, "reserve_gb": value})
                self.assertEqual(M.shown_settings(out)["reserve_gb"], expected)
                self.assertEqual(out["args"].count("--reserve-gb"), int(expected is not None))
                self.assertEqual(M.apply(out, M.shown_settings(out))["args"], out["args"])
        for invalid in ("1,2,3", "1,", "-1,0", "NaN,0", "inf,0", True, "65,0"):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "VRAM kept free"):
                M.apply(cfg, {**shown, "reserve_gb": invalid})
        with self.assertRaisesRegex(ValueError, "2 values for 1 GPU"):
            M.apply(cfg, {**shown, "gpus": [0]})
        self.assertEqual(M.shown_settings(M.apply(cfg, {**shown, "gpus": [0], "reserve_gb": 3}))["reserve_gb"], 3)
        self.assertEqual(cfg, before)

    def test_all_supported_drafting_modes_round_trip(self):
        quant_files(self.model)
        _, cfg = setup_config(self.root, self.models)
        modes = ["auto", "on", "mtp", "lookup", "mtp+lookup", "none"]
        self.assertEqual(M.choices(cfg)["draft"], modes)
        for mode in modes:
            with self.subTest(mode=mode):
                out = M.apply(cfg, {"draft": mode})
                self.assertEqual(M.settings_of(out)["draft"], mode)
                self.assertEqual(M.flag(out["args"], "--drafting"), "off" if mode == "none" else mode)
                self.assertEqual(M.apply(out, M.shown_settings(out))["args"], out["args"])
        quant_files(self.model, "UD-IQ1_S", mtp=False)
        _, plain = setup_config(self.root, self.models, "UD-IQ1_S")
        self.assertEqual(M.choices(plain)["draft"], ["auto", "on", "lookup", "none"])
        for mode in ("on", "lookup"):
            self.assertEqual(M.settings_of(M.apply(plain, {"draft": mode}))["draft"], mode)
        for mode in ("mtp", "mtp+lookup"):
            with self.assertRaisesRegex(ValueError, "no MTP layer"):
                M.apply(plain, {"draft": mode})
        for mode in ("bogus", "off"):
            with self.assertRaisesRegex(ValueError, "Drafting"):
                M.apply(cfg, {"draft": mode})
        external = self.model / "external-mtp.gguf"
        external.write_bytes(b"fixture: the editor checks availability; the engine validates the drafter")
        plain["args"] += ["--mtp", str(external)]
        self.assertEqual(M.choices(plain)["draft"], modes)
        self.assertEqual(M.settings_of(M.apply(plain, {"draft": "mtp+lookup"}))["draft"], "mtp+lookup")

    def test_unchanged_settings_change_nothing(self):
        quant_files(self.model)
        _, cfg = setup_config(self.root, self.models)
        self.assertEqual(M.apply(cfg, {})["args"], cfg["args"])
        self.assertEqual(M.apply(cfg, M.shown_settings(cfg))["args"], cfg["args"])

    def test_drafting_uses_last_flag_without_rewriting_noop(self):
        quant_files(self.model)
        _, cfg = setup_config(self.root, self.models, drafting="off")
        cfg["args"] += ["--drafting", "lookup"]
        self.assertEqual(M.settings_of(cfg)["draft"], "lookup")
        self.assertEqual(M.apply(cfg, M.shown_settings(cfg))["args"], cfg["args"])
        out = M.apply(cfg, {"draft": "mtp+lookup"})
        self.assertEqual(out["args"].count("--drafting"), 1)
        self.assertEqual(M.flag(out["args"], "--drafting"), "mtp+lookup")

    def test_intel_rejects_all_explicit_drafting_sources(self):
        quant_files(self.model)
        _, cfg = setup_config(self.root, self.models, backend="intel", drafting="off")
        for mode in ("auto", "on", "mtp", "lookup", "mtp+lookup"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "not on Intel GPUs"):
                M.apply(cfg, {"draft": mode})

    def test_context_aliases_use_last_value_and_preserve_full_form_noops(self):
        quant_files(self.model)
        _, cfg = setup_config(self.root, self.models)
        base = M.drop_flag(cfg["args"], "--max-context")
        for flags, context in ((["--ctx", "65536"], 65536),
                               (["--max-context", "32768", "--ctx", "65536"], 65536),
                               (["--ctx", "65536", "--max-context", "98304"], 98304),
                               (["--max-context", "32768", "--max-context", "65536"], 65536),
                               (["--ctx", "32768", "--ctx", "512"], 512), ([], 32768)):
            with self.subTest(flags=flags):
                cfg["args"] = base + flags
                self.assertEqual(M.shown_settings(cfg)["context"], context)
                for settings in ({}, M.shown_settings(cfg), {**M.shown_settings(cfg), "draft": "lookup"}):
                    out = M.apply(cfg, settings)
                    self.assertEqual([x for x in out["args"] if x in ("--ctx", "--max-context")],
                                     [x for x in cfg["args"] if x in ("--ctx", "--max-context")])
                    self.assertEqual(M.shown_settings(out)["context"], context)
                self.assertEqual(M.apply(cfg, M.shown_settings(cfg))["args"], cfg["args"])
                edited = M.apply(cfg, {**M.shown_settings(cfg), "context": 131072})
                self.assertNotIn("--ctx", edited["args"])
                self.assertEqual(edited["args"].count("--max-context"), 1)
                self.assertEqual(M.shown_settings(edited)["context"], 131072)
                self.assertEqual(cfg["args"], base + flags)

    def test_prefill_aliases_bounds_auto_and_full_form_noops(self):
        quant_files(self.model)
        _, cfg = setup_config(self.root, self.models)
        base = list(cfg["args"])
        for flags, chunk in ((["--prefill", "1024"], 1024),
                             (["--prefill-chunk", "16", "--prefill", "1"], 1),
                             (["--prefill", "1", "--prefill-chunk", "2147483647"], 2147483647),
                             (["--prefill-chunk", "16", "--prefill-chunk", "65537"], 65537),
                             (["--prefill", "1024", "--prefill", "auto"], None),
                             (["--prefill", "auto", "--prefill-chunk", "2"], 2),
                             (["--prefill", "auto"], None), ([], None)):
            with self.subTest(flags=flags):
                cfg["args"] = base + flags
                self.assertEqual(M.shown_settings(cfg)["prefill_chunk"], chunk)
                self.assertEqual(M.apply(cfg, {})["args"], cfg["args"])
                self.assertEqual(M.apply(cfg, M.shown_settings(cfg))["args"], cfg["args"])
                for value in (1, 2147483647):
                    out = M.apply(cfg, {**M.shown_settings(cfg), "prefill_chunk": value})
                    self.assertEqual(M.settings_of(out)["prefill_chunk"], value)
                    if value != chunk:
                        self.assertNotIn("--prefill", out["args"])
                        self.assertEqual(out["args"].count("--prefill-chunk"), 1)
                if chunk is not None:
                    for empty in (None, ""):
                        out = M.apply(cfg, {"prefill_chunk": empty})
                        self.assertNotIn("--prefill", out["args"])
                        self.assertNotIn("--prefill-chunk", out["args"])
                for invalid in (0, -1, 2147483648, True, 1.5, "bad"):
                    with self.assertRaisesRegex(ValueError, "Prompt chunk"):
                        M.apply(cfg, {"prefill_chunk": invalid})
                self.assertEqual(cfg["args"], base + flags)

    def test_custom_cache_survives_unrelated_settings(self):
        quant_files(self.model)
        _, cfg = setup_config(self.root, self.models)
        a = cfg["args"]
        with self.assertRaises(ValueError):
            M.apply(cfg, {"kv": "custom"})
        for fmt in ("f32", "q4_0", "q4", "k8v4", *(f"kvarn{i}" for i in range(2, 9))):
            a[a.index("--kv") + 1] = fmt
            self.assertEqual(M.shown_settings(cfg)["kv"], "custom")
            self.assertEqual(M.apply(cfg, {})["args"], a)
        legacy = dict(cfg, args=list(a) + ["--kv-streaming", "off", "--kv-resident", "4096"])
        legacy["args"][legacy["args"].index("--kv") + 1] = "q8"
        self.assertEqual(M.shown_settings(legacy)["kv"], "q8")
        self.assertNotIn("custom", M.choices(legacy)["kv"])
        a[a.index("--kv") + 1] = "kvarn6"
        a += ["-v", "kvarn4", "--kv-tail", "128"]
        shown = M.shown_settings(cfg)
        self.assertEqual(shown["kv"], "custom")
        self.assertIn("custom", M.choices(cfg)["kv"])
        self.assertEqual(M.apply(cfg, shown)["args"], a)
        self.assertEqual(M.apply(cfg, {"context": 65536})["args"], M.set_flag(a, "--max-context", 65536))
        reset = M.apply(cfg, {"kv": "q8"})["args"]
        self.assertEqual(reset.count("--kv"), 1)
        self.assertEqual(M.flag(reset, "--kv"), "q8")
        self.assertNotIn("-v", reset)
        self.assertNotIn("--kv-tail", reset)

    def test_only_the_engines_own_flags(self):
        quant_files(self.model)
        _, cfg = setup_config(self.root, self.models, gpus=(0, 1))
        out = M.apply(cfg, {"context": 131072, "gpus": [1, 0, 2], "kv": "q8", "draft": "none", "reserve_gb": 2.5,
                            "prefill_chunk": 1024, "cpu_threads": 16})
        a = out["args"]
        self.assertEqual([M.flag(a, f) for f in ("--max-context", "--gpus", "--kv", "--drafting", "--reserve-gb",
                                                   "--prefill-chunk", "--cpu-threads")],
                         ["131072", "0,1,2", "q8", "off", "2.5", "1024", "16"])
        self.assertEqual(out["gpu"], [0, 1, 2])                             # (the cards, as every config keeps them)
        self.assertLessEqual(self.flags(a), ENGINE_FLAGS)
        for f in GLM_FLAGS:
            self.assertNotIn(f, a, f)
        back = M.apply(out, {"gpus": [0], "kv": "f16", "draft": "auto", "reserve_gb": None, "prefill_chunk": None,
                             "cpu_threads": None})
        b = back["args"]
        self.assertNotIn("--gpus", b)                                       # (one card: none)
        self.assertEqual((M.flag(b, "--kv"), M.flag(b, "--drafting")), ("f16", "auto"))
        for f in ("--reserve-gb", "--prefill-chunk", "--cpu-threads"):     # (empty: the engine's own)
            self.assertNotIn(f, b, f)
        self.assertEqual(M.flag(b, "--model"), M.flag(cfg["args"], "--model"))
        self.assertEqual(M.flag(b, "--cal-file"), M.flag(cfg["args"], "--cal-file"))

    def test_a_ctx_config_keeps_one_context_flag(self):
        first = quant_files(self.model)
        _, cfg = setup_config(self.root, self.models)
        cfg["args"] = ["--serve", "--model", str(first), "--ctx", "65536"]
        a = M.apply(cfg, {"context": 98304})["args"]
        self.assertEqual((M.flag(a, "--max-context"), "--ctx" in a), ("98304", False))

    def test_what_it_does_not_have_yet(self):
        quant_files(self.model)
        _, cfg = setup_config(self.root, self.models)
        with self.assertRaisesRegex(ValueError, "vision projector"):
            M.apply(cfg, {"images": True})                                 # (set up without --mmproj: the setup adds it)
        M.apply(cfg, {"parallel": 1, "images": False})                     # (what it is: fine)
        par = M.apply(cfg, {"parallel": 2})                                # (--parallel: the engine's own - offered now)
        self.assertEqual((M.flag(par["args"], "--parallel"), M.settings_of(par)["parallel"]), ("2", 2))
        self.assertEqual(M.flag(M.apply(par, {"parallel": 1})["args"], "--parallel"), "1")
        self.assertEqual(M.apply(cfg, {"parallel": 1}), cfg)               # (one answer: nothing written)
        with self.assertRaisesRegex(ValueError, "Answers at once"):
            M.apply(cfg, {"parallel": 9})
        with self.assertRaisesRegex(ValueError, "KV cache: Q8 \\(int8, the default\\) or F16"):
            M.apply(cfg, {"kv": "fp8"})
        for key, bad in (("reserve_gb", 65), ("prefill_chunk", 0), ("cpu_threads", 0)):
            with self.assertRaises(ValueError, msg=key):
                M.apply(cfg, {key: bad})
        with self.assertRaisesRegex(ValueError, "Refusal ablation"):
            M.apply(cfg, {"ablate": True})

    def test_ablation_flags_with_a_direction_file(self):
        """maya-qwen4moe takes --ablate: a direction file the setup recorded is loaded, off by default, on every backend
        that projects it (the CPU, CUDA, HIP and SYCL - an Intel config's "intel"); another backend gets neither the
        switch nor the flags."""
        quant_files(self.model)
        direction = self.model / "Qwen4-35B-A3B-refusal-direction.gguf"
        direction.write_bytes(b"GGUF")
        self.assertIn("qwen4moe", M.ABLATE_FAMILIES)
        self.assertEqual(M.QWEN4MOE_ABLATE_BACKENDS, ("cpu", "cuda", "hip", "intel", "sycl"))
        for backend in ("cpu", None, "hip", "intel"):                     # (None: the setup's default, cuda)
            kw = {"backend": backend} if backend else {}
            _, cfg = setup_config(self.root, self.models, ablate={"file": str(direction)}, **kw)
            self.assertTrue(M.choices(cfg)["ablate"]["available"], backend)
            a = M.apply(cfg, {"kv": "q8", "ablate": True})["args"]
            self.assertEqual(M.flag(a, "--ablate"), str(direction), backend)
            self.assertEqual(M.flag(a, "--ablate-default"), "off")   # (each request says when it projects it)
            self.assertNotIn("--ablate-scale", a)                    # (the file's maya.ablate.scale otherwise)
            self.assertNotIn("--ablate-layer", a)                    # (the file's only direction)
            self.assertEqual(M.ablate_args(cfg, ["--serve"]), ["--serve", "--ablate", str(direction),
                                                                "--ablate-default", "off"])
        _, cfg = setup_config(self.root, self.models, ablate={"file": str(direction), "scale": 2.0})
        self.assertEqual(M.flag(M.ablate_args(cfg, []), "--ablate-scale"), "2.0")   # (the Models page's scale)

        _, other = setup_config(self.root, self.models, ablate={"file": str(direction)})
        other["backend"] = "metal"                                          # (a backend that does not project)
        self.assertFalse(M.choices(other)["ablate"]["available"])
        self.assertIn("backend", M.choices(other)["ablate"]["why"])
        self.assertFalse({"--ablate", "--ablate-default"} & set(M.ablate_args(other, list(other["args"]))))
        with self.assertRaisesRegex(ValueError, "Refusal ablation"):   # (the switch is not offered: no silent no-op)
            M.apply(other, {"ablate": True})

        _, none = setup_config(self.root, self.models)                     # (no direction file: no switch, no flags)
        self.assertFalse(M.choices(none)["ablate"]["available"])
        self.assertFalse({"--ablate", "--ablate-default"} & set(M.ablate_args(none, list(none["args"]))))


class Files(Base):
    def test_runs_from(self):
        first = quant_files(self.model)
        _, cfg = setup_config(self.root, self.models)
        found = set(M.runs_from(cfg))
        for p in (first, self.model / "UD-Q4_K_XL" / PART2, self.model / "maya-qwen4moe",
                  self.model / "maya-qwen4moe" / "tokenizer", self.model):
            self.assertIn(p.resolve(), found, p)

    def test_deleting_one_of_two_quants_deletes_its_own_files(self):
        quant_files(self.model)
        quant_files(self.model, "UD-IQ2_M")
        path, cfg = setup_config(self.root, self.models)
        setup_config(self.root, self.models, "UD-IQ2_M")
        cal = Path(cfg["installer"]["cal_file"])
        cal.parent.mkdir(parents=True, exist_ok=True)
        cal.write_text("measured\n", encoding="utf-8")
        plan = M.delete_plan(self.root, path)
        self.assertTrue(plan["ok"], plan["why"])
        # (its quant's folder - no other config has a file in it - and what its engine measured for it)
        self.assertEqual({(Path(it["path"]), it["what"]) for it in plan["items"]},
                         {((self.model / "UD-Q4_K_XL").resolve(), "folder"), (cal.resolve(), "calibration")})
        self.assertEqual((plan["gguf"], plan["pack"]), (2, False))          # (the pack is the other quant's too)
        self.assertIn(str(self.model.resolve()), {s["path"] for s in plan["shared"]})   # (the other quant's folder)
        (self.model / "UD-Q4_K_XL" / "other.gguf").write_bytes(b"GGUF")
        other = dict(cfg, args=["--serve", "--model", str(self.model / "UD-Q4_K_XL" / "other.gguf")])
        (self.root / "maya-qwen4.json").write_text(json.dumps(other), encoding="utf-8")   # (a file in its folder used)
        gone = {Path(it["path"]) for it in M.delete_plan(self.root, path)["items"]}
        self.assertEqual(gone, {(self.model / "UD-Q4_K_XL" / n).resolve() for n in (PART1, PART2)} | {cal.resolve()})

    def test_the_files_its_engine_opens(self):
        """The setup's own list (tools/qwen4moe_setup.py model_files): the part --ple stands in for is not one."""
        first = quant_files(self.model)
        _, cfg = setup_config(self.root, self.models)
        table = self.model / "engram" / "Qwen4-35B-A3B-engram-Q8_0.gguf_file"
        mmproj = self.model / "mmproj-F16.gguf"
        self.assertEqual(M.qwen4moe_files(cfg), [first, first.with_name(PART2)])
        cfg["args"] += ["--ple", str(table), "--mmproj", str(mmproj)]
        self.assertEqual(M.qwen4moe_files(cfg), [first, table])            # (its vision file: vision_files)
        if S is not None:
            self.assertEqual(M.qwen4moe_files(cfg), [p for p in S.model_files(cfg) if p != mmproj])
        self.assertEqual(M.qwen4moe_files(dict(cfg, args=["-m", str(first)])), [first, first.with_name(PART2)])

    def test_deleting_the_only_quant_deletes_its_folder(self):
        quant_files(self.model)
        path, _ = setup_config(self.root, self.models)
        plan = M.delete_plan(self.root, path)
        self.assertTrue(plan["ok"], plan["why"])
        self.assertEqual([(Path(it["path"]), it["what"]) for it in plan["items"]], [(self.model.resolve(), "folder")])
        self.assertEqual((plan["gguf"], plan["pack"]), (2, True))            # (its parts, in the quant's folder)


class Catalog(unittest.TestCase):
    ROWS = {"ud-iq1_s": {"name": "UD-IQ1_S", "download_gb": 21.27}, "ud-q4_k_xl": {"name": "UD-Q4_K_XL",
                                                                                  "download_gb": 36.24}}

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = Path(self._td.name)

    def cat(self, backend="cuda", ccs=(70,), platform="linux", rows=None, pictures=False):
        with mock.patch.object(model_pull.sys, "platform", platform), \
                mock.patch.object(model_pull, "_qwen4_pictures", return_value=pictures and backend != "intel"), \
                mock.patch.object(model_pull, "_qwen4_downloads", return_value=self.ROWS if rows is None else rows):
            return {m["id"]: m for m in model_pull.catalog(self.root, {}, {"backend": backend}, list(ccs),
                                                           other_sizes={}) if m["family"] == Q.QWEN4}

    def test_rows_where_the_setup_runs_it(self):
        c = self.cat()
        self.assertEqual(set(c), {"qwen4-ud-iq1_s", "qwen4-ud-q4_k_xl"})       # (only what the manifest lists)
        r = c["qwen4-ud-q4_k_xl"]
        self.assertEqual((r["name"], r["group"], r["by"], r["size_gb"], r["installed"]),
                         ("Qwen4-35B-A3B · UD-Q4_K_XL", "other", "unsloth", 36.2, False))
        self.assertIn("5.31 bits a weight in its experts; text only; one answer at a time", r["note"])
        self.assertIn("5.31 bits a weight in its experts; one answer at a time",   # (an engine that reads pictures)
                      self.cat(pictures=True)["qwen4-ud-q4_k_xl"]["note"])
        self.assertIn("text only", self.cat("intel", (), pictures=True)["qwen4-ud-q4_k_xl"]["note"])   # (plan D3)
        self.assertIn("1.84 bits", c["qwen4-ud-iq1_s"]["note"])
        self.assertEqual(c["qwen4-ud-iq1_s"]["name"], "Qwen4-35B-A3B · UD-IQ1_S")
        self.assertEqual(set(self.cat(ccs=())), set(c))                     # (no GPU read: the setup's check says)
        self.assertEqual(set(self.cat("hip", ())), set(c))
        self.assertEqual(set(self.cat("intel", ())), set(c))
        self.assertEqual(set(self.cat(platform="win32")), set(c))
        self.assertEqual(set(self.cat(ccs=(61,))), set(c))                  # (#1685: Pascal-only supported)
        self.assertEqual(self.cat(ccs=(52,)), {})                           # (Maxwell: before Pascal)
        self.assertEqual(self.cat("metal", ()), {})
        self.assertEqual(self.cat(platform="darwin"), {})
        self.assertEqual(self.cat(rows={}), {})                             # (no manifest yet: no row)

    @unittest.skipIf(S is None, "tools/qwen4moe_setup.py is not in this tree")
    def test_notes_say_where_it_computes(self):
        with mock.patch.object(S, "ENGINE_BACKENDS", ("cpu",)):
            self.assertIn("computed on the CPU for now", self.cat()["qwen4-ud-q4_k_xl"]["note"])
        with mock.patch.object(S, "ENGINE_BACKENDS", ("cpu", "cuda", "hip", "sycl")):
            self.assertNotIn("CPU", self.cat()["qwen4-ud-q4_k_xl"]["note"])
            self.assertIn("an experiment on Intel GPUs", self.cat("intel", ())["qwen4-ud-q4_k_xl"]["note"])

    def test_installed(self):
        cfg = {"exe": "/b/maya-qwen4moe", "args": [], "installer": {"family": "qwen4moe", "quant": "UD-Q4_K_XL",
                                                                    "qwen4moe_quant": "ud-q4_k_xl"}}
        (self.root / "maya-qwen4-ud-q4_k_xl.json").write_text(json.dumps(cfg), encoding="utf-8")
        c = self.cat()
        self.assertEqual((c["qwen4-ud-q4_k_xl"]["installed"], c["qwen4-ud-iq1_s"]["installed"]), (True, False))

    def test_the_setup_command(self):
        cmd = model_pull.setup_command("qwen4-ud-q4_k_xl", {"installer": {"models_dir": "/m"}, "backend": "intel"})
        self.assertEqual(cmd[cmd.index("--model"):cmd.index("--download-model")], ["--model", "qwen4-ud-q4_k_xl"])
        self.assertEqual(cmd[-2:], ["--backend", "intel"])
        self.assertIn("--models-dir", cmd)

    @unittest.skipIf(S is None, "tools/qwen4moe_setup.py is not in this tree")
    def test_the_manifest_through_the_setups_reader(self):
        sha = "0" * 64
        man = {"repo": "unsloth/Qwen4-35B-A3B-GGUF", "revision": "85a51187d937d87d799be9a10fa30732ee31432c",
               "quants": {"UD-Q4_K_XL": {"files": {PART1: [24_700_000_000, sha], PART2: [11_540_000_000, sha]}},
                          "UD-IQ2_M": {"files": {"Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf": [1, sha]}}}}
        f = self.root / "download.json"
        f.write_text(json.dumps(man), encoding="utf-8")
        with mock.patch.object(S, "MANIFEST", f):
            got = model_pull._qwen4_downloads()
            self.assertEqual(set(got), {"ud-q4_k_xl"})                      # (UD-IQ2_M: a part not pinned)
            self.assertEqual(got["ud-q4_k_xl"]["name"], "UD-Q4_K_XL")
            self.assertAlmostEqual(got["ud-q4_k_xl"]["download_gb"], 36.24)
            f.write_text(json.dumps(dict(man, revision="main")), encoding="utf-8")   # (not pinned to a commit)
            self.assertEqual(model_pull._qwen4_downloads(), {})
        with mock.patch.object(S, "MANIFEST", self.root / "none.json"):
            self.assertEqual(model_pull._qwen4_downloads(), {})

    @unittest.skipIf(S is None, "tools/qwen4moe_setup.py is not in this tree")
    def test_the_27_offered_quants_of_the_manifest_in_the_tree(self):
        got = model_pull._qwen4_downloads()             # (tools/qwen4/download.json: 1 FITQ + 22 unsloth + 4 ISTA-DASLab)
        self.assertEqual(list(got), [n.lower() for n in S.OFFERED])
        with mock.patch.object(model_pull, "_qwen4_fitq_runs", return_value=(True, "")):
            c = self.cat(rows=got)
        self.assertEqual(len(c), 27)
        self.assertEqual(next(iter(c)), "qwen4-fitq-4.0bpw")
        self.assertTrue(c["qwen4-fitq-4.0bpw"]["top"])
        self.assertTrue(c["qwen4-fitq-4.0bpw"]["recommended"])
        self.assertEqual(c["qwen4-fitq-4.0bpw"]["by"], "peasantsmith")
        self.assertEqual(c["qwen4-fitq-4.0bpw"]["size_gb"], 30.2)
        self.assertEqual(c["qwen4-ud-q4_k_xl"]["size_gb"], 36.2)
        self.assertEqual(c["qwen4-ud-q8_k_xl"]["name"], "Qwen4-35B-A3B · UD-Q8_K_XL")   # (the largest offered)
        self.assertEqual(c["qwen4-gsq-rco-iq2_s"]["by"], "ISTA-DASLab")
        self.assertEqual(c["qwen4-gsq-rco-iq2_s"]["size_gb"], 35.1)
        self.assertEqual(c["qwen4-gsq-rco-iq3_s"]["by"], "ISTA-DASLab")
        self.assertEqual(c["qwen4-gsq-rco-iq3_s"]["size_gb"], 38.4)
        self.assertEqual([r["by"] for r in c.values()], ["peasantsmith"] + ["unsloth"] * 22 + ["ISTA-DASLab"] * 4)

    @unittest.skipIf(S is None, "tools/qwen4moe_setup.py is not in this tree")
    def test_bf16_is_not_offered_but_its_files_still_load(self):
        """The owner's decision of 4 Dec 2026: BF16 has no row on the Models page (not offered, not downloaded by the
        setup's list) - yet a BF16 GGUF of the user's own is still read as Qwen4-35B-A3B: known by its names, shown
        with its name, its config found, and the model listed once it is installed."""
        c = self.cat(rows=model_pull._qwen4_downloads())   # (the rows the real manifest lists, not the fixture's)
        self.assertNotIn("qwen4-bf16", c)
        self.assertEqual(len(c), len(S.OFFERED))           # (so BF16's absence is the offer's, and nothing is missing)
        self.assertNotIn("bf16", model_pull._qwen4_downloads())
        self.assertNotIn("BF16", S.listed(S.load_manifest()))
        self.assertEqual(Q.resolve("qwen4-bf16"), (Q.QWEN4, "bf16"))
        self.assertEqual(Q.shown(Q.QWEN4, "bf16"), "Qwen4-35B-A3B · BF16")
        self.assertEqual(M.family({"installer": {"family": "qwen4moe", "qwen4moe_quant": "bf16"}}), Q.QWEN4)
        self.assertEqual(Q.config_stem(Q.QWEN4, "bf16"), "maya-qwen4-bf16")


if __name__ == "__main__":
    unittest.main()
