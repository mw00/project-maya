"""tools/test_setup_qwen4.py - Qwen4-35B-A3B's setup on maya-qwen4, as the engine's own setup sets the model up:
its names and ids, the pinned files, the cards it runs on, the memory plan, the trunk view and the pack, the MTP
drafter, the pictures, and the config.

    python -m unittest tools.test_setup_qwen4
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import maya  # noqa: E402
import maya_quants as Q  # noqa: E402

REV = "85a51187d937d87d799be9a10fa30732ee31432c"
SHARD1 = {"ud-q4_k_xl": ("UD-Q4_K_XL", "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", 24719106144,
                         "c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8"),
          "ud-iq4_xs": ("UD-IQ4_XS", "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", 20516282464,
                        "513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c"),
          "ud-iq3_xxs": ("UD-IQ3_XXS", "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", 17214963808,
                         "5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb")}
SHARD2 = ("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", 11520258240,
          "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")
MTP_REPO = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/849378c8db0d4537b7c6731738147378729d8920/"
MMPROJ = ("mmproj-BF16.gguf", 902822144, "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e")


class Failed(Exception):
    pass


class Stop(Exception):
    pass


def fail(msg, hint=None):
    raise Failed(f"{msg} | {hint or ''}")


def A(**kw):
    base = dict(model=None, mm3_quant=None, qwen_quant=None, qwen4_mtp_quant=None, hy4_quant=None, model_dir=None,
                models_dir=None, gguf_dir=None, draft=None, yes=True, port=None, env=[], host=None, api_key=None,
                repack=False, vram_reserve_mib=None, gpus=None, gpu=None, backend="cuda", context=None,
                no_vision=False, download_model=False, rebuild=False)
    return type("A", (), {**base, **kw})()


class Quiet(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.said = []
        self.patches = [patch.object(maya, n, lambda *x, **k: self.said.append(" ".join(map(str, x))))
                        for n in ("say", "ok", "warn", "step")]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.d, ignore_errors=True)


class Names(unittest.TestCase):
    def test_shown_and_ids(self):
        self.assertEqual(maya.QWEN4_QUANTS, ("ud-q4_k_xl", "ud-iq4_xs", "ud-iq3_xxs"))
        self.assertEqual(Q.shown("qwen4", "ud-q4_k_xl", 36.24), "Qwen4-35B-A3B (MTP) · unsloth UD-Q4_K_XL (36 GB)")
        for name in ("qwen4-mtp", "Qwen4-MTP"):
            self.assertEqual(Q.resolve(name), ("qwen4", None), name)
        for name in ("qwen4", "Qwen4-35B-A3B", "qwen4-35b-a3b"):   # (maya-qwen4moe's names stay its own)
            self.assertEqual(Q.resolve(name), (Q.QWEN4, None), name)
        for key in maya.QWEN4_QUANTS:
            self.assertEqual(Q.resolve(f"qwen4-mtp-{key}"), ("qwen4", key))
            self.assertEqual(Q.resolve(f"QWEN4-MTP-{key.upper()}"), ("qwen4", key))
            self.assertEqual(Q.resolve(f"qwen4-{key}"), (Q.QWEN4, key))
            self.assertEqual(Q.config_stem("qwen4", key), f"maya-qwen4-35b-a3b-{key}")
        self.assertEqual(Q.resolve("cyber-frost"), ("qwen", "q5_k_m"))
        self.assertEqual(maya.FAMILY_TITLE["qwen4"], "Qwen4-35B-A3B")

    def test_family(self):
        """A Qwen4 config has --ple-gguf as Qwen3.8's has: its engine or its installer record names it."""
        self.assertEqual(Q.family_of({"exe": "/m/build-qwen4/maya-qwen4", "args": ["--pack", "p", "--ple-gguf", "s"]}),
                         "qwen4")
        cfg = {"installer": {"family": "qwen4", "qwen4_quant": "ud-iq4_xs"}, "args": ["--ple-gguf", "s"]}
        self.assertEqual((Q.family_of(cfg), Q.config_key(cfg)), ("qwen4", "ud-iq4_xs"))
        self.assertEqual(Q.config_label(cfg), "Qwen4-35B-A3B (MTP) · unsloth UD-IQ4_XS")
        self.assertEqual(Q.family_of({"exe": "/m/build-qwen/maya-qwen", "args": ["--ple-gguf", "s"]}), "qwen")
        self.assertEqual(Q.family_of({"exe": "/m/build/maya-qwen4moe", "args": []}), Q.QWEN4)
        self.assertEqual(Q.model_defaults(cfg), ({"temperature": 1.0, "top_p": 0.95, "top_k": 20}, "high"))

    def test_model_option(self):
        a = A(model="qwen4-mtp-ud-iq3_xxs")
        self.assertIsNone(maya.model_option(a))
        self.assertEqual((a.model, a.qwen4_mtp_quant), (maya.QWEN4_MTP, "ud-iq3_xxs"))
        a = A(model="qwen4-mtp")
        self.assertIsNone(maya.model_option(a))
        self.assertEqual((a.model, a.qwen4_mtp_quant), (maya.QWEN4_MTP, None))
        self.assertIn("--qwen4-mtp-quant",
                      maya.model_option(A(model="qwen4-mtp-ud-iq3_xxs", qwen4_mtp_quant="ud-iq4_xs")))

    def test_the_setups_picker(self):
        """Its row follows maya-qwen4moe's, after Qwen-3.8-Flash-Next's; --model and --qwen4-mtp-quant name it."""
        rows = []

        def pick(title, intro, opts, default, yes, *x):
            rows.extend(opts)
            return 6
        with patch.object(maya, "choose", pick), patch.object(maya.S, "gpus", return_value=[]):
            self.assertEqual(maya.choose_family(A(), {}), "qwen4")
        self.assertEqual([r[0] for r in rows[4:6]], ["Qwen-3.8-Flash-Next", "Qwen4-35B-A3B"])
        label, note, about = rows[6]
        self.assertEqual((label, note), ("Qwen4-35B-A3B (MTP)", None))
        for word in ("UD-Q4_K_XL", "UD-IQ4_XS", "UD-IQ3_XXS", "Pascal", "AMD", "1M"):
            self.assertIn(word, about)
        self.assertEqual(maya.choose_family(A(model=maya.QWEN4_MTP), {}), "qwen4")
        self.assertEqual(maya.choose_family(A(qwen4_mtp_quant="ud-iq4_xs"), {}), "qwen4")
        self.assertEqual(maya.choose_family(A(model=maya.QWEN4), {}), "qwen4moe")

    def test_set_up_runs_its_steps(self):
        with patch.object(maya, "set_up_qwen4", return_value=Path("cfg")) as up, \
                patch.object(maya.S, "model_named"), patch.object(maya, "configs", return_value=[]):
            self.assertEqual(maya._set_up(A(model=maya.QWEN4_MTP), {}), Path("cfg"))
        up.assert_called_once()

    def test_choose_quant(self):
        with patch.object(maya, "choose", lambda t, i, rows, default, yes: default):
            self.assertEqual(maya.choose_qwen4_quant(A(), {}), "ud-q4_k_xl")
            self.assertEqual(maya.choose_qwen4_quant(A(), {"installer": {"qwen4_quant": "ud-iq3_xxs"}}), "ud-iq3_xxs")
        self.assertEqual(maya.choose_qwen4_quant(A(qwen4_mtp_quant="ud-iq4_xs"), {}), "ud-iq4_xs")


class Files(Quiet):
    def test_manifest_pinned(self):
        u = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/" + REV
        for key, (folder, name, size, sha) in SHARD1.items():
            m = maya.qwen4_entry(key)
            self.assertEqual((m["repo"], m["revision"], m["folder"]), ("unsloth/Qwen4-35B-A3B-GGUF", REV, folder))
            self.assertEqual(m["files"], {name: size, SHARD2[0]: SHARD2[1]})
            self.assertEqual(m["sha256"], {name: sha, SHARD2[0]: SHARD2[2]})
            self.assertAlmostEqual(m["download_gb"], (size + SHARD2[1]) / 1e9)
            self.assertEqual(maya.file_url(m, name), f"{u}/{folder}/{name}")
            self.assertEqual(maya.file_url(m, SHARD2[0]), f"{u}/UD-Q4_K_XL/{SHARD2[0]}")   # (every quant's PLE)
            self.assertIn("Apache 2.0", m["about"])
        self.assertEqual(maya.qwen4_entry("ud-iq4_xs")["also_gb"], 23.0)   # (the trunk view and the pack)

    def test_model_step_downloads_into_its_folder(self):
        seen = {}

        def offer(a, quant, d, shards, m):
            seen.update(quant=quant, d=d, shards=[s.name for s in shards])
            return False
        d = maya.qwen4_dir(A(), self.d, {})
        self.assertEqual(d, self.d / "Qwen4-35B-A3B")
        with patch.object(maya, "offer_download", offer):
            self.assertIsNone(maya.qwen4_model_step(A(), d, "ud-iq4_xs"))
        self.assertEqual((seen["d"], seen["shards"]), (d, [SHARD1["ud-iq4_xs"][1], SHARD2[0]]))
        self.assertEqual(seen["quant"], "Qwen4-35B-A3B (MTP) · unsloth UD-IQ4_XS (32 GB)")

    def test_folder_of_the_setup_before(self):
        x = self.d / "elsewhere"
        x.mkdir()
        prev = {"args": ["--native", str(x / "trunk40.gguf")], "installer": {"family": "qwen4"}}
        self.assertEqual(maya.qwen4_dir(A(), self.d, prev), x)
        self.assertEqual(maya.qwen4_dir(A(model_dir=str(self.d / "m")), self.d, prev), self.d / "m")


class Cards(Quiet):
    def test_engine_pick_table(self):
        """The engine's ENGINE_PICK: NVIDIA from Pascal (plain kernels below Turing), AMD RDNA 2 to 4 and Strix Halo."""
        for cc in (50, 52, 53):
            self.assertIsNone(maya.qwen4_card("cuda", cc), cc)
        for cc in (60, 61, 62, 70, 72):
            self.assertEqual(maya.qwen4_card("cuda", cc), "experimental", cc)
        for cc in (75, 80, 86, 87, 89, 90, 100, 103, 120, 121):
            self.assertEqual(maya.qwen4_card("cuda", cc), "ok", cc)
        for gfx in ("gfx1030", "gfx1031", "gfx1032", "gfx1034", "gfx1100", "gfx1101", "gfx1102", "gfx1151",
                    "gfx1200", "gfx1201"):
            self.assertEqual(maya.qwen4_card("hip", gfx), "ok", gfx)
        for gfx in ("gfx1103", "gfx1150", "gfx1152", "gfx906", "gfx942"):
            self.assertIsNone(maya.qwen4_card("hip", gfx), gfx)

    def test_pascal_offered(self):
        seen = {}

        def gpus(a, found, min_cc, family="", before=None):
            seen.update(min_cc=min_cc, family=family)
            raise Stop
        cards = [{"index": 0, "name": "Tesla P40", "arch": 61, "vram_gb": 24.0, "driver": "560.1"},
                 {"index": 1, "name": "Tesla V100", "arch": 70, "vram_gb": 32.0, "driver": "560.1"},
                 {"index": 2, "name": "RTX 2080 Ti", "arch": 75, "vram_gb": 11.0, "driver": "560.1"}]
        with patch.object(maya.S, "is_wsl", return_value=False), patch.object(maya.S, "gpus", return_value=cards), \
                patch.object(maya, "choose_gpus", gpus), self.assertRaises(Stop):
            maya.check_pc(A(), "qwen4")
        self.assertEqual(seen, {"min_cc": 60, "family": "qwen4"})
        lines = {c["name"]: next(s for s in self.said if c["name"] in s) for c in cards}
        self.assertIn("experimental: plain kernels", lines["Tesla P40"])
        self.assertIn("experimental: plain kernels", lines["Tesla V100"])   # (Volta too: Turing's tensor kernels)
        self.assertTrue(lines["RTX 2080 Ti"].endswith("- can be used"), lines["RTX 2080 Ti"])

    def test_small_radeon_igpus_refused(self):
        igpu = {"index": 0, "name": "Radeon 780M", "arch": "gfx1103", "vram_gb": 16.0, "vendor": "amd"}
        with patch.object(maya, "fail", fail), patch.object(maya, "WIN", False), \
                patch.object(maya.S, "is_wsl", return_value=False), \
                patch.object(maya.S, "amd_gpus", return_value=[igpu]), \
                self.assertRaises(Failed) as e:
            maya.check_pc(A(backend="hip"), "qwen4")
        self.assertIn("gfx1103", str(e.exception))


class Plan(unittest.TestCase):
    def test_fit_numbers(self):
        """qwen4_fit.gguf_plan's (VRAM GiB, RAM GiB, mode), INT8 K/V and no drafter: the engine setup's figures."""
        for quant, vram, ram, ctx, need, ram_need, mode in (
                ("ud-q4_k_xl", 48, 125, 131072, 26.0254, 16.7291, "resident"),
                ("ud-q4_k_xl", 24, 64, 131072, 26.0254, 18.7544, "hybrid"),
                ("ud-q4_k_xl", 12, 32, 32768, 24.9414, 29.6705, "hybrid"),
                ("ud-q4_k_xl", 8, 16, 1048576, 36.1426, 44.8716, "drive"),
                ("ud-q4_k_xl", 48, 14, 131072, 26.0254, 16.7291, "drive"),   # (the system keeps 6 GiB of the RAM)
                ("ud-q4_k_xl", 48, 18, 131072, 26.0254, 16.7291, "resident"),
                ("ud-iq4_xs", 24, 64, 131072, 22.1112, 16.7291, "resident"),
                ("ud-iq3_xxs", 12, 32, 32768, 17.9526, 22.6817, "hybrid")):
            got = maya.qwen4_plan(quant, vram, ram, ctx)
            self.assertAlmostEqual(got[0], need, places=3)
            self.assertAlmostEqual(got[1], ram_need, places=3)
            self.assertEqual(got[2], mode)
        got = maya.qwen4_plan("ud-q4_k_xl", 96, 128, 131072, unified=True)
        self.assertEqual((round(got[0], 4), round(got[1], 4), got[2]), (26.0254, 44.7544, "unified"))

    def test_with_the_drafter(self):
        """gguf_plan with mtp (its default): the drafter's 923 MiB on the card too, the engine setup's figures."""
        for quant, vram, ram, ctx, need, ram_need, mode in (
                ("ud-q4_k_xl", 48, 125, 131072, 26.9267, 16.7291, "resident"),
                ("ud-q4_k_xl", 24, 64, 131072, 26.9267, 19.6558, "hybrid"),
                ("ud-q4_k_xl", 24.5, 26, 131072, 26.9267, 19.1558, "hybrid"),
                ("ud-iq3_xxs", 12, 32, 32768, 18.854, 23.5831, "hybrid")):
            got = maya.qwen4_plan(quant, vram, ram, ctx, mtp=True)
            self.assertEqual((round(got[0], 4), round(got[1], 4), got[2]), (need, ram_need, mode))
        got = maya.qwen4_plan("ud-q4_k_xl", 96, 128, 131072, unified=True, mtp=True)
        self.assertEqual((round(got[0], 4), round(got[1], 4), got[2]), (26.9267, 45.6558, "unified"))

    def test_kv_resident(self):
        """The engine's elastic K/V (gpu_fit.unsloth_kv_resident_default from 64K up): the older K/V pages in RAM."""
        for vram, ram, ctx, n in ((48, 125, 131072, 32768), (48, 125, 65536, None), (25, 64, 65536, None),
                                  (24.5, 64, 65536, 32768), (20, 64, 65536, 32768), (16, 32, 32768, None),
                                  (16, 32, 65536, 32768), (12, 32, 65536, 16384), (6, 16, 65536, 8192),
                                  (4, 16, 65536, 4096), (48, 8, 131072, None), (48, 125, 32768, None)):
            want = ["--kv-resident", str(n)] if n else []
            self.assertEqual(maya.qwen4_kv_resident(vram, ram, ctx), want, (vram, ram, ctx))
        self.assertEqual(maya.qwen4_kv_resident(96, 128, 131072, unified=True), [])

    def test_contexts(self):
        self.assertEqual(maya.QWEN4_CONTEXTS, [8192, 32768, 65536, 131072, 262144, 524288, 1048576])
        self.assertEqual(maya.QWEN4_CONTEXT, 131072)

    def test_profile(self):
        """The uniform 40 x 256 expert profile, the bytes of the engine's own write_uniform_profile."""
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "expert-profile-40x256.bin"
            maya.write_qwen4_profile(p)
            b = p.read_bytes()
        self.assertEqual(len(b), 81944)
        self.assertEqual(hashlib.sha256(b).hexdigest(),
                         "2d2b771dcf90d3a9d56b0ebb4180717eade94adbf4392308dfe90782040a292c")


class Prepare(Quiet):
    def setUp(self):
        super().setUp()
        self.m = self.d / "Qwen4-35B-A3B"
        self.m.mkdir()
        self.files = [self.m / SHARD1["ud-q4_k_xl"][1], self.m / SHARD2[0]]
        for f in self.files:
            f.write_bytes(b"gguf")
        self.cmds = []

    def run_(self, cmd, env=None, **k):
        self.cmds.append([Path(c).name if i < 2 else c for i, c in enumerate(cmd)])
        self.assertTrue(env["MAYA_GGUF_PY"].endswith("gguf-py"))
        out = Path(cmd[cmd.index("--out") + 1])
        if cmd[1].endswith("qwen4_split_gguf.py"):
            out.write_bytes(b"trunk")
        else:
            for f in maya.PACK_FILES:
                (out / f).parent.mkdir(parents=True, exist_ok=True)
                (out / f).write_text("x")
            src = Path(cmd[cmd.index("--gguf") + 1]).name   # (iq_pack's header: the file its offsets are in)
            (out / "native_experts.txt").write_text(f"# native experts v3: (n_expert 256, total 0; absolute "
                                                    f"offsets in {src}, or in the named shard(s) beside it)\n")

    def prepare(self, quant="ud-q4_k_xl", **kw):
        with patch.object(maya, "run", self.run_):
            return maya.qwen4_prepare_step(A(**kw), self.m, self.files, self.d / "llama", quant)

    def test_split_then_pack(self):
        trunk, pack, profile = self.prepare()
        self.assertEqual((trunk, pack, profile),
                         (self.m / "trunk40.gguf", self.m / "pack-UD-Q4_K_XL", self.m / "expert-profile-40x256.bin"))
        part = str(self.m / "trunk40.gguf.part")
        self.assertEqual(self.cmds, [
            [Path(sys.executable).name, "qwen4_split_gguf.py", "--gguf", str(self.files[0]), "--out", part],
            [Path(sys.executable).name, "iq_pack.py", "--gguf", str(trunk), "--out", str(pack), "--compat-bf16"]])
        self.assertEqual(trunk.read_bytes(), b"trunk")
        self.assertFalse(Path(part).exists())
        self.assertEqual(profile.stat().st_size, 81944)

    def test_prepared_once(self):
        self.prepare()
        self.cmds.clear()
        self.prepare()
        self.assertEqual(self.cmds, [])
        self.prepare(repack=True)
        self.assertEqual(len(self.cmds), 2)

    def test_again_when_a_shard_changes(self):
        self.prepare()
        self.cmds.clear()
        self.files[0].write_bytes(b"gguf, published again")
        self.prepare()
        self.assertEqual(len(self.cmds), 2)

    def test_again_when_the_trunk_view_changes(self):
        self.prepare()
        self.cmds.clear()
        (self.m / "trunk40.gguf").write_bytes(b"trunk, made again")
        self.prepare()
        self.assertEqual(len(self.cmds), 2)

    def test_fresh_at_a_start(self):
        """server_command's check: the file the pack's offsets are in, its trunk view, is the one it was built from."""
        trunk, pack, _ = self.prepare()
        self.assertEqual(maya.pack_source(pack), trunk.name)
        self.assertIsNone(maya.pack_stale(pack, maya.shard_set(trunk)))

    def test_a_quant_beside_another(self):
        """Two quants in one folder: a trunk view and a pack each, shard 2 and the profile shared."""
        self.prepare()
        self.files[0] = self.m / SHARD1["ud-iq3_xxs"][1]
        self.files[0].write_bytes(b"gguf")
        trunk, pack, profile = self.prepare("ud-iq3_xxs")
        self.assertEqual((trunk.name, pack.name), ("trunk40-UD-IQ3_XXS.gguf", "pack-UD-IQ3_XXS"))
        self.assertTrue((self.m / "trunk40.gguf").exists())


class Drafter(Quiet):
    def setUp(self):
        super().setUp()
        self.m = self.d / "Qwen4-35B-A3B"
        self.m.mkdir()
        self.cmds, self.fail_at = [], None

    def run_(self, cmd, env=None, check=True, **k):
        self.assertFalse(check)
        self.assertTrue(env["MAYA_GGUF_PY"].endswith("gguf-py"))
        name = Path(cmd[1]).name
        self.cmds.append([name] + [str(c) for c in cmd[2:]])
        out = Path(cmd[cmd.index("--out") + 1])
        if name == self.fail_at:
            return SimpleNamespace(returncode=1)
        if name == "mtp_rt.py":
            out.mkdir(parents=True)
            for f in ("experts.bin", "experts.txt", "dense.bin", "dense.txt"):
                (out / f).write_text("x")
        elif name == "mtp_fetch.py":
            (out / "tensors").mkdir(parents=True, exist_ok=True)
        return SimpleNamespace(returncode=0)

    def make(self):
        with patch.object(maya, "run", self.run_):
            return maya.qwen4_mtp_step(self.m, self.d / "llama")

    def test_bf16_chain(self):
        """The engine's own BF16 route: the `mtp.*` tensors of Qwen's repo at its pinned revision, the experts as
        Q8_0, the runtime files; the fetched tensors go once the runtime is made."""
        work, part = self.m / "mtp-bf16", self.m / "mtp-rt.part"
        self.assertEqual(self.make(), self.m / "mtp-rt")
        self.assertEqual(self.cmds, [
            ["mtp_fetch.py", "fetch", "--out", str(work), "--repo", MTP_REPO],
            ["mtp_pack.py", "--src", str(work), "--experts", "q8_0", "--out", str(work / "mtp-q8_0.gguf")],
            ["mtp_rt.py", "--gguf", str(work / "mtp-q8_0.gguf"), "--out", str(part)]])
        self.assertTrue((self.m / "mtp-rt" / "dense.txt").is_file())
        self.assertFalse(work.exists() or part.exists())

    def test_made_once(self):
        self.make()
        self.cmds.clear()
        self.assertEqual(self.make(), self.m / "mtp-rt")
        self.assertEqual(self.cmds, [])

    def test_a_failing_step_means_no_drafting(self):
        """One warning and no drafter: the model runs without it; what was fetched stays for the next setup."""
        for tool in ("mtp_fetch.py", "mtp_pack.py", "mtp_rt.py"):
            with self.subTest(tool=tool):
                self.fail_at, self.cmds, self.said[:] = tool, [], []
                self.assertIsNone(self.make())
                self.assertEqual(self.cmds[-1][0], tool)
                self.assertFalse((self.m / "mtp-rt").exists())
                self.assertTrue(any("without drafting" in s for s in self.said), self.said)
        self.assertTrue((self.m / "mtp-bf16" / "tensors").is_dir())


class Pictures(Quiet):
    """maya-vision with unsloth's mmproj (the engine's own picture reader file: the tower of Qwen-3.8's, 2048 wide),
    in <model folder>/vision, Qwen-3.8's way."""

    def setUp(self):
        super().setUp()
        self.m = self.d / "Qwen4-35B-A3B"
        self.trunk = self.m / "trunk40.gguf"
        self.mmproj = self.m / "vision" / MMPROJ[0]
        self.offered, self.ready, self.sha_ok = [], True, True

    def offer(self, a, what, vd, files, m):
        self.offered.append((what, vd, files, m))
        if self.ready is None:
            return False
        vd.mkdir(parents=True, exist_ok=True)
        with open(files[0], "wb") as f:
            f.truncate(MMPROJ[1])
        return True

    def make(self, a=None):
        with patch.object(maya, "offer_download", self.offer), \
                patch.object(maya, "sha256_checked", lambda f, want: self.sha_ok and want == MMPROJ[2]), \
                patch.object(maya, "vision_encoder_ready", lambda a, pc, meta, llama: bool(self.ready)):
            return maya.qwen4_vision_step(a or A(), {}, {}, self.d / "llama", self.m, self.trunk)

    def test_pinned(self):
        m = maya.qwen4_vision_model()
        self.assertEqual((m["repo"], m["revision"], m["files"], m["sha256"]),
                         ("unsloth/Qwen4-35B-A3B-GGUF", REV, {MMPROJ[0]: MMPROJ[1]}, {MMPROJ[0]: MMPROJ[2]}))
        self.assertEqual(maya.file_url(m, MMPROJ[0]),
                         f"https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/{REV}/{MMPROJ[0]}")

    def test_entry(self):
        """Fetched once, then the encoder with the trunk view's vocabulary; the server places it (serve/server.py)."""
        self.assertEqual(self.make(), {"exe": str(maya.VEXE), "mmproj": str(self.mmproj), "model": str(self.trunk),
                                       "gpu": True})
        self.assertEqual([o[:3] for o in self.offered], [("the vision tower", self.mmproj.parent, [self.mmproj])])
        self.offered.clear()
        self.assertEqual(self.make()["mmproj"], str(self.mmproj))
        self.assertEqual(self.offered, [])

    def test_text_only(self):
        """--no-vision, a declined download, or an encoder that did not compile: no entry, said why."""
        self.assertIsNone(self.make(A(no_vision=True)))
        self.assertEqual(self.offered, [])
        self.ready = None
        self.assertIsNone(self.make())
        self.assertTrue(any("not downloaded" in s for s in self.said), self.said)
        self.ready = False
        self.assertIsNone(self.make())

    def test_a_damaged_file_goes(self):
        self.sha_ok = False
        with patch.object(maya, "fail", side_effect=SystemExit), self.assertRaises(SystemExit):
            self.make()
        self.assertFalse(self.mmproj.exists())


class Config(Quiet):
    def setUp(self):
        super().setUp()
        self.m = self.d / "Qwen4-35B-A3B"
        self.pack = self.m / "pack-UD-Q4_K_XL"
        (self.pack / "tokenizer").mkdir(parents=True)
        self.trunk, self.shard2, self.profile = (self.m / "trunk40.gguf", self.m / SHARD2[0],
                                                 self.m / "expert-profile-40x256.bin")

    def write(self, a=None, pc=None, ctx=131072, vram=48.0, ram=125.0, unified=False, quant="ud-q4_k_xl", mtp=None,
              vision=None):
        with patch.object(maya, "ROOT", self.d), patch.object(maya, "write_run_script", lambda *x: self.d / "run"):
            p = maya.write_config_qwen4(a or A(), pc or {"gpus": [{"index": 1}]}, {"lib_dirs": ["/l"]}, self.pack,
                                        self.trunk, self.shard2, self.profile, ctx, self.d, self.m, quant, vram, ram,
                                        unified, mtp, vision)
        return p, json.loads(p.read_text())

    def test_gguf_engine_args(self):
        """The engine's gguf_engine_args, no drafter: --spec 2 (a native pack needs it), INT8 K/V, the elastic K/V."""
        p, c = self.write()
        self.assertEqual(p.name, "maya-qwen4-35b-a3b-ud-q4_k_xl.json")
        self.assertEqual(c["exe"], str(maya.Q4EXE))
        t, s2 = str(self.trunk), str(self.shard2)
        self.assertEqual(c["args"], ["--pack", str(self.pack), "--native", t, "--native-dense-gguf", t,
                                     "--ple-gguf", s2, "--expert-profile", str(self.profile), "--expert-cache", "auto",
                                     "--prefill", "4096", "--vram-reserve-mib", "512", "--kv", "int8", "--spec", "2",
                                     "--max-context", "131072", "--kv-resident", "32768"])
        self.assertEqual((c["model_name"], c["tokenizer"], c["gpu"], c["lib_dirs"]),
                         ("qwen4-35b-a3b-ud-q4_k_xl", str(self.pack / "tokenizer"), [1], ["/l"]))
        self.assertEqual((c["sampling"], c["reasoning_effort"]),
                         ({"temperature": 1.0, "top_p": 0.95, "top_k": 20}, "high"))
        inst = c["installer"]
        self.assertEqual((inst["family"], inst["qwen4_quant"], inst["model_dir"]), ("qwen4", "ud-q4_k_xl", str(self.m)))
        self.assertEqual((Q.family_of(c), Q.config_key(c)), ("qwen4", "ud-q4_k_xl"))
        self.assertNotIn("backend", c)

    def test_short_context_and_amd(self):
        p, c = self.write(pc={"gpus": [{"index": 0}], "backend": "hip"}, ctx=32768, quant="ud-iq3_xxs")
        self.assertEqual(p.name, "maya-qwen4-35b-a3b-ud-iq3_xxs-hip.json")
        self.assertNotIn("--kv-resident", c["args"])
        self.assertEqual((c["backend"], c["model_name"]), ("hip", "qwen4-35b-a3b-ud-iq3_xxs"))

    def test_again_keeps_the_engine_settings(self):
        (self.d / "maya-qwen4-35b-a3b-ud-q4_k_xl.json").write_text(json.dumps({"exe": "x", "port": 8090, "args": [
            "--kv", "q4_0", "--vram-reserve-mib", "1024", "--kv-resident", "8192", "--ram-experts-gb", "40"]}))
        _, c = self.write()
        val = lambda k: c["args"][c["args"].index(k) + 1]   # noqa: E731
        # (--kv-resident: this card's and this context's)
        self.assertEqual((val("--kv"), val("--vram-reserve-mib"), val("--kv-resident"), val("--ram-experts-gb"),
                          c["port"]), ("q4_0", "1024", "32768", "40", 8090))
        _, c = self.write(a=A(vram_reserve_mib=2048))
        self.assertEqual(c["args"][c["args"].index("--vram-reserve-mib") + 1], "2048")

    def test_with_the_drafter(self):
        """The engine's mtp_engine_args for the GGUF build: --mtp <runtime>, its one --spec 3 and --spec-min-p 0.5."""
        rt = self.m / "mtp-rt"
        _, c = self.write(mtp=rt)
        i = c["args"].index("--mtp")
        self.assertEqual(c["args"][i:i + 6], ["--mtp", str(rt), "--spec", "3", "--spec-min-p", "0.5"])
        self.assertEqual((c["args"].count("--spec"), c["args"][i - 2:i]), (1, ["--kv", "int8"]))

    def test_again_keeps_drafting_off(self):
        """The Models page's Drafting: none (--mtp-max-t 1) stays through a setup again that has the drafter."""
        (self.d / "maya-qwen4-35b-a3b-ud-q4_k_xl.json").write_text(json.dumps({"exe": "x", "args": [
            "--mtp", "old", "--mtp-max-t", "1"]}))
        _, c = self.write(mtp=self.m / "mtp-rt")
        self.assertEqual(c["args"][c["args"].index("--mtp-max-t") + 1], "1")
        _, c = self.write()
        self.assertNotIn("--mtp-max-t", c["args"])

    def test_with_pictures(self):
        """gguf_engine_args with vision: the bare --vision after the K/V format; the encoder's entry beside."""
        vis = {"exe": "/v", "mmproj": "/m", "model": str(self.trunk), "gpu": True}
        _, c = self.write(mtp=self.m / "mtp-rt", vision=vis)
        i = c["args"].index("--vision")
        self.assertEqual((c["args"][i - 2:i], c["args"][i + 1], c["vision"]), (["--kv", "int8"], "--mtp", vis))
        _, c = self.write()
        self.assertEqual(("--vision" in c["args"], "vision" in c), (False, False))

    def test_again_keeps_the_encoders_settings(self):
        """Pictures switched off on the page (vision_off) come back on; the encoder's threads, cap and card stay."""
        (self.d / "maya-qwen4-35b-a3b-ud-q4_k_xl.json").write_text(json.dumps({"exe": "x", "args": [], "vision_off": {
            "exe": "/old", "mmproj": "/old.gguf", "gpu": 0, "threads": 8, "max_tokens": 1024}}))
        _, c = self.write(vision={"exe": "/v", "mmproj": "/m", "model": "/t", "gpu": True})
        self.assertEqual(c["vision"], {"exe": "/v", "mmproj": "/m", "model": "/t", "gpu": 0, "threads": 8,
                                       "max_tokens": 1024})
        self.assertNotIn("vision_off", c)


class Flow(Quiet):
    def steps(self, files, before=()):
        calls = []
        pc = {"gpus": [{"index": 1, "vram_gb": 44.4, "arch": 86}], "backend": "cuda"}
        patches = [patch.object(maya, "check_pc", lambda a, fam: calls.append(("pc", fam)) or pc),
                   patch.object(maya, "configs", return_value=list(before)),
                   patch.object(maya, "mem_gb", lambda: (125.0, 100.0)),
                   patch.object(maya, "choose_context",
                                lambda a, prev, ctxs, rec: calls.append(("ctx", prev, rec)) or rec),
                   patch.object(maya, "tools_step", lambda a: self.d / "llama"),
                   patch.object(maya, "qwen_build_step",
                                lambda a, pc, geometry: calls.append(("build", geometry)) or {}),
                   patch.object(maya, "qwen4_model_step", lambda a, d, q, models=None: files),
                   patch.object(maya, "qwen4_prepare_step", lambda a, d, f, llama, q: (d / "t", d / "p", d / "e")),
                   patch.object(maya, "qwen4_mtp_step", lambda d, llama: calls.append(("mtp", d)) or d / "mtp-rt"),
                   patch.object(maya, "qwen4_vision_step", lambda a, pc, meta, llama, d, trunk:
                                calls.append(("vision", d, trunk)) or {"exe": "v"}),
                   patch.object(maya, "write_config_qwen4", lambda *x: calls.append(("config",) + x[7:]) or
                                self.d / "cfg.json")]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        return calls

    def test_steps(self):
        calls = self.steps([self.d / "s1", self.d / "s2"])
        self.assertEqual(maya.set_up_qwen4(A(models_dir=str(self.d), qwen4_mtp_quant="ud-q4_k_xl"), {}),
                         self.d / "cfg.json")
        m = self.d / "Qwen4-35B-A3B"
        self.assertEqual(calls[:5], [("pc", "qwen4"), ("ctx", None, 131072), ("build", "q4_lite"), ("mtp", m),
                                     ("vision", m, m / "t")])
        self.assertEqual(calls[5], ("config", 131072, self.d, m, "ud-q4_k_xl", 44.4, 125.0, False, m / "mtp-rt",
                                    {"exe": "v"}))
        self.assertTrue(any("video memory" in s and "26.9" in s for s in self.said), self.said)   # (with the drafter)

    def test_its_config_before(self):
        """The quant's own config on this PC gives the model folder and the context offered first."""
        old = self.d / "maya-qwen4-35b-a3b-ud-q4_k_xl.json"
        old.write_text(json.dumps({"exe": "maya-qwen4", "installer": {"family": "qwen4", "qwen4_quant": "ud-q4_k_xl"},
                                   "args": ["--native", str(self.d / "elsewhere" / "trunk40.gguf"),
                                            "--max-context", "65536"]}), encoding="utf-8")
        calls = self.steps([self.d / "s1", self.d / "s2"], before=[old])
        maya.set_up_qwen4(A(models_dir=str(self.d), qwen4_mtp_quant="ud-q4_k_xl"), {})
        self.assertIn(("ctx", 65536, 131072), calls)
        self.assertEqual(next(c for c in calls if c[0] == "config")[3], self.d / "Qwen4-35B-A3B")   # (folder gone)
        (self.d / "elsewhere").mkdir()
        calls.clear()
        maya.set_up_qwen4(A(models_dir=str(self.d), qwen4_mtp_quant="ud-q4_k_xl"), {})
        self.assertEqual(next(c for c in calls if c[0] == "config")[3], self.d / "elsewhere")

    def test_declined_download(self):
        calls = self.steps(None)
        self.assertIsNone(maya.set_up_qwen4(A(models_dir=str(self.d), qwen4_mtp_quant="ud-q4_k_xl"), {}))
        self.assertEqual([c[0] for c in calls], ["pc", "ctx", "build"])


class Page(Quiet):
    """The Models page on the setup's config: Qwen's engine settings, the contexts up to the 1M of its GGUF header, the
    MTP drafter when the setup made it, pictures when it set up the encoder."""
    write = Config.write

    def setUp(self):
        super().setUp()
        self.m = self.d / "Qwen4-35B-A3B"
        self.pack = self.m / "pack-UD-Q4_K_XL"
        (self.pack / "tokenizer").mkdir(parents=True)
        self.trunk, self.shard2, self.profile = (self.m / "trunk40.gguf", self.m / SHARD2[0],
                                                 self.m / "expert-profile-40x256.bin")
        from gguf_writer import GGUFWriter
        w = GGUFWriter()
        w.add("general.architecture", "qwen4exp")
        w.add("qwen4exp.context_length", 1048576, "u32")
        w.write(self.trunk)

    def test_read(self):
        from serve import models as M
        p, cfg = self.write()
        self.assertEqual(M.family(cfg), "qwen4")
        self.assertEqual(M.choices(cfg), {"draft": ["none"], "images": False, "adapters": [], "loops": [1],
                                          "ablate": {"available": False, "why": "not available for this model"}})
        s = M.settings_of(cfg)
        self.assertEqual((s["context"], s["draft"], s["images"], s["kv"], s["expert_cache"], s["prefill"],
                          s["reserve_mib"]), (131072, "none", False, "int8", None, 4096, 512))

    def test_written_back(self):
        from serve import models as M
        p, cfg = self.write()
        out = M.apply(cfg, {"kv": "q4_0", "context": 1048576, "expert_cache": 9000, "ram_gb": 40})
        for f, v in (("--kv", "q4_0"), ("--max-context", "1048576"), ("--expert-cache", "9000"),
                     ("--kv-resident", "32768"), ("--spec", "2"), ("--ram-experts-gb", "40")):
            self.assertEqual(M.flag(out["args"], f), v, f)
        self.assertNotIn("env", out)
        for f in ("--mtp", "--mtp-max-t", "--vision", "--rope-scaling"):
            self.assertNotIn(f, out["args"])
        for bad in ({"draft": "mtp"}, {"images": True}, {"kv": "bf16"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                M.apply(cfg, bad)

    def test_listed(self):
        from serve import models as M
        p, cfg = self.write()
        d = M.describe(p, None)
        self.assertEqual((d["family"], d["quant"], d["contexts"]), ("qwen4", "unsloth UD-Q4_K_XL", maya.QWEN4_CONTEXTS))
        self.assertEqual((d["context_range"]["max"], d["context_range"]["tested"]), (1048576, 262144))
        self.assertEqual(M.trained_context_of(cfg), 1048576)

    def test_drafting(self):
        """With the drafter: MTP or none, none keeping it loaded with its windows at one token (--mtp-max-t 1)."""
        from serve import models as M
        rt = self.m / "mtp-rt"
        rt.mkdir()
        (rt / "dense.txt").write_text("x")
        p, cfg = self.write(mtp=rt)
        self.assertEqual((M.choices(cfg)["draft"], M.settings_of(cfg)["draft"]), (["mtp", "none"], "mtp"))
        off = M.apply(cfg, {"draft": "none"})
        self.assertEqual((M.flag(off["args"], "--mtp"), M.flag(off["args"], "--mtp-max-t")), (str(rt), "1"))
        self.assertEqual(M.settings_of(off)["draft"], "none")
        on = M.apply(off, {"draft": "mtp"})
        self.assertEqual((M.flag(on["args"], "--mtp"), "--mtp-max-t" in on["args"]), (str(rt), False))

    def test_pictures(self):
        """Images on and off: the encoder's entry kept as vision_off, the engine's --vision with it."""
        from serve import models as M
        vis = {"exe": "/v", "mmproj": "/m", "model": str(self.trunk), "gpu": True}
        p, cfg = self.write(vision=vis)
        self.assertEqual((M.choices(cfg)["images"], M.settings_of(cfg)["images"]), (True, True))
        off = M.apply(cfg, {"images": False})
        self.assertEqual((off.get("vision"), off["vision_off"], "--vision" in off["args"]), (None, vis, False))
        self.assertEqual((M.choices(off)["images"], M.settings_of(off)["images"]), (True, False))
        on = M.apply(off, {"images": True})
        self.assertEqual((on["vision"], "vision_off" in on, on["args"].count("--vision")), (vis, False, 1))


if __name__ == "__main__":
    unittest.main()
