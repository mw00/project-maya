# Project Maya - qwen4moe
"""serve/test_qwen4moe_models.py - Qwen4-35B-A3B (maya-qwen4moe) on the Models page and in /api/pull: a config as the
setup writes it read back (the GGUF read in place, the trained context from its header, the settings shown, the
drafting its file allows), the settings written back as the engine's own flags only, what the engine does not have yet
said in plain words, the files it runs from and what deleting it deletes, and its catalog rows (the manifest read by
the setup's own reader) - and the same for its EXL3 quant, read from its folder.  Tiny header-only GGUFs (and a stand-in
EXL3 folder) stand in for the model; no GPU, no network, no engine.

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
        self.assertEqual((c["draft"], c["images"], c["kv"]), (["auto", "mtp", "none"], False, ["q8", "f16"]))
        self.assertEqual(c["ablate"], {"available": False,                    # (no direction file recorded)
                                       "why": "no refusal direction file for this model (its repo ships none yet)"})
        quant_files(self.model, "UD-IQ1_S", mtp=False)                    # (a GGUF without the MTP layer)
        _, plain = setup_config(self.root, self.models, "UD-IQ1_S")
        self.assertIs(M.qwen4moe_has_mtp(plain), False)
        self.assertEqual(M.choices(plain)["draft"], ["none"])
        with self.assertRaisesRegex(ValueError, "no MTP layer"):
            M.apply(plain, {"draft": "mtp"})
        quant_files(self.model, "UD-IQ2_M", part2=False)                  # (a part missing: not known - offered)
        _, half = setup_config(self.root, self.models, "UD-IQ2_M")
        self.assertIsNone(M.qwen4moe_has_mtp(half))
        self.assertEqual(M.choices(half)["draft"], ["auto", "mtp", "none"])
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
        with self.assertRaisesRegex(ValueError, "text only"):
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
    def test_unchanged_settings_change_nothing(self):
        quant_files(self.model)
        _, cfg = setup_config(self.root, self.models)
        self.assertEqual(M.apply(cfg, {})["args"], cfg["args"])
        self.assertEqual(M.apply(cfg, M.shown_settings(cfg))["args"], cfg["args"])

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
        # --parallel supports 1..8 concurrent batched requests; out-of-range values are refused
        out = M.apply(cfg, {"parallel": 4})
        self.assertEqual(M.flag(out["args"], "--parallel"), "4")
        self.assertEqual(M.settings_of(out)["parallel"], 4)
        out8 = M.apply(cfg, {"parallel": 8})
        self.assertEqual(M.flag(out8["args"], "--parallel"), "8")
        with self.assertRaises(ValueError):
            M.apply(cfg, {"parallel": 9})
        with self.assertRaises(ValueError):
            M.apply(cfg, {"parallel": 0})
        with self.assertRaisesRegex(ValueError, "text only"):
            M.apply(cfg, {"images": True})
        M.apply(cfg, {"parallel": 1, "images": False})                     # (what it is: fine)
        with self.assertRaisesRegex(ValueError, "KV cache: Q8 \\(int8, the default\\) or F16"):
            M.apply(cfg, {"kv": "fp8"})
        for key, bad in (("reserve_gb", 65), ("prefill_chunk", 8), ("cpu_threads", 0)):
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


def exl3_setup(root: Path, models_dir: Path, gguf_too: bool = False) -> tuple:
    """needmorevramog's EXL3 quant as the setup lays it out (<model folder>/EXL3-4.0bpw, read in place with --model
    <its folder>) and its config, maya-qwen4-exl3-4.0bpw.json; gguf_too: UD-Q4_K_XL beside it, with its own config.
    (its config's path, the config, the EXL3 folder)."""
    model = models_dir / "Qwen4-35B-A3B"
    home = model / "EXL3-4.0bpw"
    home.mkdir(parents=True)
    (home / "config.json").write_text(json.dumps(
        {"model_type": "qwen4_moe", "text_config": {"num_hidden_layers": 40, "num_experts": 256,
                                                    "max_position_embeddings": 1048576},
         "quantization_config": {"quant_method": "exl3", "bits": 4.0}}), encoding="utf-8")
    for name in ("tokenizer.json", "tokenizer_config.json", "model-00001-of-00002.safetensors",
                 "model-00002-of-00002.safetensors", "ngram_embedding.safetensors"):
        (home / name).write_bytes(b"x" * 100)
    if gguf_too:
        quant_files(model)
    gguf, cfg = setup_config(root, models_dir)         # (UD-Q4_K_XL's config; the EXL3's from it, below)
    if not gguf_too:
        gguf.unlink()
    key = "exl3-4.0bpw"
    cal = model / "maya-qwen4moe" / f"qwen4moe-calibration-{key}.txt"
    cfg["args"][cfg["args"].index("--model") + 1] = str(home)
    cfg["args"][cfg["args"].index("--cal-file") + 1] = str(cal)
    cfg["installer"].update(quant="EXL3-4.0bpw", qwen4moe_quant=key, cal_file=str(cal))
    path = root / f"{Q.config_stem(Q.QWEN4, key)}.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path, cfg, home


@unittest.skipIf(S is None, "tools/qwen4moe_setup.py is not in this tree")
class Exl3(Base):
    """needmorevramog's EXL3 quant on the Models page: its folder read in place (--model <folder>), the trained context
    from its config.json, the files it runs from, what deleting it deletes, its fit."""

    def test_reading_it(self):
        path, cfg, home = exl3_setup(self.root, self.models)
        self.assertEqual(path.name, "maya-qwen4-exl3-4.0bpw.json")
        self.assertEqual(M.family(cfg), "qwen4moe")
        self.assertEqual(M.pack_of(cfg), self.model / "maya-qwen4moe")
        self.assertEqual(M.trained_context_of(cfg), 1048576)                # (its config.json, not the mmproj's header)
        self.assertEqual(M.qwen4moe_gguf(cfg), home)
        self.assertEqual(M.qwen4moe_files(cfg), S.model_files(cfg))
        self.assertIn(home / "ngram_embedding.safetensors", M.qwen4moe_files(cfg))
        found = set(M.runs_from(cfg))
        for p in (home, home / "model-00002-of-00002.safetensors", self.model / "maya-qwen4moe"):
            self.assertIn(p.resolve(), found, p)
        self.assertEqual(Q.config_label(cfg), "Qwen4-35B-A3B · EXL3 4.0 bpw")
        with mock.patch.object(M, "machine_gpus", return_value=[{"index": 0, "name": "V100", "vram_gb": 32.0}]), \
                mock.patch.object(M, "hy4_ram_gb", return_value=64.0):
            m = M.describe(path, None)
        self.assertTrue(m["ok"], m)
        fit = m["qwen4moe_fit"]["q8"]["131072"]                            # (the manifest's figures: 20.3 GB fits)
        self.assertEqual((fit["mode"], fit["mode_name"]), ("gpu", "resident"))

    def test_deleting_it_beside_a_gguf_quant(self):
        path, cfg, home = exl3_setup(self.root, self.models, gguf_too=True)
        cal = Path(cfg["installer"]["cal_file"])
        cal.parent.mkdir(parents=True, exist_ok=True)
        cal.write_text("measured\n", encoding="utf-8")
        plan = M.delete_plan(self.root, path)
        self.assertTrue(plan["ok"], plan["why"])
        # (its own folder of the model's - the GGUF quant's config keeps the model folder - and its calibration)
        self.assertEqual({(Path(it["path"]), it["what"]) for it in plan["items"]},
                         {(home.resolve(), "folder"), (cal.resolve(), "calibration")})
        self.assertTrue((self.model / "UD-Q4_K_XL" / PART1).is_file())

    def test_deleting_the_only_quant_deletes_its_folder(self):
        path, _cfg, _home = exl3_setup(self.root, self.models)
        plan = M.delete_plan(self.root, path)
        self.assertTrue(plan["ok"], plan["why"])
        self.assertEqual([(Path(it["path"]), it["what"]) for it in plan["items"]], [(self.model.resolve(), "folder")])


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
        self.assertEqual(self.cat(ccs=(61,)), {})                           # (Pascal: before V100)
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
    def test_the_22_offered_quants_of_the_manifest_in_the_tree(self):
        got = model_pull._qwen4_downloads()             # (tools/qwen4/download.json, unsloth's repo at its commit,
        self.assertEqual(list(got), [n.lower() for n in S.OFFERED] + ["exl3-4.0bpw", "fitq-4.0bpw"])   # and the
        c = self.cat(rows=got)                         # EXL3 and FITQ quants')
        self.assertEqual(len(c), 24)
        self.assertEqual(c["qwen4-ud-q4_k_xl"]["size_gb"], 36.2)
        self.assertEqual(c["qwen4-ud-q8_k_xl"]["name"], "Qwen4-35B-A3B · UD-Q8_K_XL")   # (the largest offered)
        self.assertEqual([r["by"] for r in c.values()], ["unsloth"] * 22 + ["needmorevramog", "peasantsmith"])

    @unittest.skipIf(S is None, "tools/qwen4moe_setup.py is not in this tree")
    def test_the_exl3_quant(self):
        """needmorevramog's EXL3 quant: its own row beside unsloth's, by its maker, its size the files the setup
        downloads, its bits; where the setup runs Qwen4 at all (the same engine, the same backends)."""
        r = self.cat(rows=model_pull._qwen4_downloads())["qwen4-exl3-4.0bpw"]
        self.assertEqual((r["name"], r["group"], r["by"], r["size_gb"], r["installed"]),
                         ("Qwen4-35B-A3B · EXL3 4.0 bpw", "other", "needmorevramog", 30.9, False))
        self.assertIn("EXL3, 4.00 bits a weight; text only; one answer at a time", r["note"])
        rows = dict(self.ROWS, **{"exl3-4.0bpw": {"name": "EXL3-4.0bpw", "download_gb": 30.95, "by": "needmorevramog"}})
        self.assertIn("qwen4-exl3-4.0bpw", self.cat("hip", (), rows=rows))
        self.assertEqual(self.cat(ccs=(61,), rows=rows), {})                # (Pascal: before V100, as the GGUFs)
        self.assertEqual(self.cat("metal", (), rows=rows), {})
        self.assertEqual(model_pull.setup_command("qwen4-exl3-4.0bpw", {"installer": {"models_dir": "/m"}})[
            model_pull.setup_command("qwen4-exl3-4.0bpw", {"installer": {}}).index("--model") + 1], "qwen4-exl3-4.0bpw")

    @unittest.skipIf(S is None, "tools/qwen4moe_setup.py is not in this tree")
    def test_the_fitq_quant(self):
        """peasantsmith's FITQ quant: its own row as the EXL3 quant's, by its repo owner, its size the files the setup
        downloads, its bits; the setup command names it."""
        r = self.cat(rows=model_pull._qwen4_downloads())["qwen4-fitq-4.0bpw"]
        self.assertEqual((r["name"], r["group"], r["by"], r["size_gb"], r["installed"]),
                         ("Qwen4-35B-A3B · FITQ 4.0 bpw", "other", "peasantsmith", 30.2, False))
        self.assertIn("FITQ, 4.00 bits a weight", r["note"])
        cmd = model_pull.setup_command("qwen4-fitq-4.0bpw", {"installer": {}})
        self.assertEqual(cmd[cmd.index("--model") + 1], "qwen4-fitq-4.0bpw")

    @unittest.skipIf(S is None, "tools/qwen4moe_setup.py is not in this tree")
    def test_bf16_is_not_offered_but_its_files_still_load(self):
        """The owner's decision of 4 Dec 2026: BF16 has no row on the Models page (not offered, not downloaded by the
        setup's list) - yet a BF16 GGUF of the user's own is still read as Qwen4-35B-A3B: known by its names, shown
        with its name, its config found, and the model listed once it is installed."""
        c = self.cat(rows=model_pull._qwen4_downloads())   # (the rows the real manifest lists, not the fixture's)
        self.assertNotIn("qwen4-bf16", c)
        self.assertEqual(len(c), len(S.OFFERED) + 2)       # (so BF16's absence is the offer's, and nothing is missing:
        self.assertIn("qwen4-exl3-4.0bpw", c)              #  unsloth's 22, the EXL3 and the FITQ quant)
        self.assertIn("qwen4-fitq-4.0bpw", c)
        self.assertNotIn("bf16", model_pull._qwen4_downloads())
        self.assertNotIn("BF16", S.listed(S.load_manifest()))
        self.assertEqual(Q.resolve("qwen4-bf16"), (Q.QWEN4, "bf16"))
        self.assertEqual(Q.shown(Q.QWEN4, "bf16"), "Qwen4-35B-A3B · BF16")
        self.assertEqual(M.family({"installer": {"family": "qwen4moe", "qwen4moe_quant": "bf16"}}), Q.QWEN4)
        self.assertEqual(Q.config_stem(Q.QWEN4, "bf16"), "maya-qwen4-bf16")


if __name__ == "__main__":
    unittest.main()
