import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch

import maya
import make_profile
from serve import model_pull, models


KEY = "ud-q6_k_xl"
MODEL = "qwen4-35b-a3b"
DIR = "Qwen4-35B-A3B-UD-Q6_K_XL"
REV = "85a51187d937d87d799be9a10fa30732ee31432c"
SHARDS = [f"{DIR}-{i:05d}-of-00002.gguf" for i in (1, 2)]
PROJECTOR = "mmproj-F16.gguf"
PROJECTOR_SHA = "3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6"
VARIANTS = {
    "UD-Q4_K_XL": (
        (24719106144, "c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8"),
        (11520258240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
    ),
    "UD-Q8_K_XL": (
        (40530169952, "fd55f4db710a8b485d1cbc9fdf251e3e66291c23b97c7215cd97f327687fa9c7"),
        (21760487616, "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"),
    ),
}


def fake_pack_tool(argv, *, env):
    out = Path(argv[argv.index("--out") + 1])
    out.mkdir(parents=True, exist_ok=True)
    if Path(argv[1]).name == "iq_pack.py":
        pack_files = maya.PACK_FILES
    else:
        assert Path(argv[1]).name == "mtp_from_gguf.py"
        pack_files = ("dense.txt", "dense.bin", "experts.bin", "geometry.gguf")
    for f in pack_files:
        p = out / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("fixture")


class Qwen4Setup(unittest.TestCase):
    def test_pick_qwen4_next_to_qwen38(self):
        a = SimpleNamespace(model=None, gguf_dir=None, draft=None, model_dir=None, yes=False)
        def pick(title, intro, rows, default, yes):
            labels = [r[0] for r in rows]
            if title == "Which Qwen4-35B-A3B?":
                self.assertIn("UD-Q6_K_XL", labels[default])
                self.assertTrue(any("UD-Q8_K_XL" in label for label in labels))
                return next(i for i, label in enumerate(labels) if "UD-Q4_K_XL" in label)
            i = labels.index("Qwen-3.8-Flash-Next") + 1
            self.assertEqual(labels[i:i + 2], [maya.QWEN4_SHOWN, f"{maya.Q.QWEN4_NATIVE} (native pack)"])
            return i + 1
        with patch.object(maya, "choose", pick), patch.object(maya.S, "gpus", return_value=[]):
            self.assertEqual(maya.choose_family(a, {}), "qwen")
            self.assertEqual(maya.choose_qwen_quant(a, {}), "ud-q4_k_xl")

    def test_cli_and_catalog(self):
        a = SimpleNamespace(model=MODEL)
        self.assertIsNone(maya.model_option(a))
        self.assertEqual((maya.choose_family(a, {}), a.qwen_quant), ("qwen", KEY))
        self.assertEqual(maya.Q.resolve(f"{MODEL}-{KEY}"), ("qwen", KEY))
        catalog = model_pull.catalog(Path("."), {}, {}, [86])
        row = next(row for row in catalog if row["id"] == MODEL)
        self.assertEqual(row["name"], "Qwen4-35B-A3B · unsloth UD-Q6_K_XL")
        self.assertIn(MODEL, model_pull.setup_command(MODEL, {}))

    def test_upstream_short_id_keeps_its_engine(self):
        a = SimpleNamespace(model="qwen4")
        self.assertIsNone(maya.model_option(a))
        self.assertEqual(maya.choose_family(a, {}), "qwen4moe")
        self.assertIsNone(getattr(a, "qwen_quant", None))

    def test_pinned_artifacts(self):
        model = maya.qwen_entry(KEY)
        self.assertEqual((model["repo"], model["revision"], list(model["files"])),
                         ("unsloth/Qwen4-35B-A3B-GGUF", REV, SHARDS))
        self.assertEqual(model["ngram"], SHARDS[1])
        self.assertIn("Apache", model["about"])
        self.assertTrue(maya.file_url(model, SHARDS[0]).endswith(f"{REV}/UD-Q6_K_XL/{SHARDS[0]}"))
        proj = maya.qwen_vision_model(KEY)
        self.assertTrue(maya.file_url(proj, PROJECTOR).endswith(f"{REV}/{PROJECTOR}"))
        self.assertEqual(proj["files"][PROJECTOR], 899283200)

    def test_variants_pin_both_shards_and_the_common_root_projector(self):
        for folder, pins in VARIANTS.items():
            with self.subTest(folder=folder):
                quant = folder.lower()
                manifest = maya.qwen_entry(quant)
                files = [f"Qwen4-35B-A3B-{folder}-{i:05d}-of-00002.gguf" for i in (1, 2)]
                self.assertEqual((manifest["repo"], manifest["revision"], manifest["folder"]),
                                 ("unsloth/Qwen4-35B-A3B-GGUF", REV, folder))
                self.assertEqual(list(manifest["files"]), files)
                self.assertEqual((manifest["mtp"], manifest["ngram"]), tuple(files))
                for name, (size, sha) in zip(files, pins):
                    self.assertEqual((manifest["files"][name], manifest["sha256"][name]), (size, sha))
                    self.assertTrue(maya.file_url(manifest, name).endswith(f"{REV}/{folder}/{name}"))
                projector = maya.qwen_vision_model(quant)
                self.assertTrue(maya.file_url(projector, PROJECTOR).endswith(f"{REV}/{PROJECTOR}"))
                self.assertEqual((projector["files"][PROJECTOR], projector["sha256"][PROJECTOR]), (899283200, PROJECTOR_SHA))

    def test_variants_have_stable_cli_and_catalog_ids(self):
        catalog = model_pull.catalog(Path("."), {}, {}, [86])
        for folder in VARIANTS:
            with self.subTest(folder=folder):
                key = folder.lower()
                model_id = f"{MODEL}-{key}"
                for a in (SimpleNamespace(model=model_id), SimpleNamespace(model=model_id, qwen_quant=key),
                          SimpleNamespace(model=None, qwen_quant=key)):
                    self.assertIsNone(maya.model_option(a))
                    self.assertEqual(maya.choose_family(a, {}), "qwen")
                    self.assertEqual(maya.choose_qwen_quant(a, {}), key)
                row = next(row for row in catalog if row["id"] == model_id)
                self.assertEqual(row["name"], f"Qwen4-35B-A3B · unsloth {folder}")
                self.assertIn(model_id, model_pull.setup_command(model_id, {}))
                self.assertIsNone(maya.Q.resolve(f"qwen3.8-flash-next-{key}"))

    def test_import_routes_the_shared_projector_and_q6_q8_shard_to_the_found_variant(self):
        catalog = maya.import_catalog(Path("models"))
        for folder in ("UD-Q4_K_XL", "UD-Q6_K_XL", "UD-Q8_K_XL"):
            with self.subTest(folder=folder):
                directory = f"Qwen4-35B-A3B-{folder}"
                paths = [f"{directory}/{directory}-{i:05d}-of-00002.gguf" for i in (1, 2)]
                paths.append(f"{directory}/vision/{PROJECTOR}")
                found = []
                for rel in paths:
                    source = next(e for e in catalog if e["rel"] == rel)
                    hits = [e for e in catalog if source["sha"][0] in e["sha"]]
                    path = Path(rel)
                    found.append((path, path, source["size"], hits))
                placed, shared = maya.MI.choose(found)
                self.assertFalse(shared)
                self.assertEqual([e["rel"] for _, _, _, hits in placed for e in hits], paths)

    def test_conflicting_model_and_quant_are_rejected_by_cli(self):
        for model, explicit in ((f"{MODEL}-ud-q4_k_xl", "ud-q8_k_xl"),
                                (f"{MODEL}-ud-q8_k_xl", "q5_k_m"),
                                (MODEL, "ud-q4_k_xl"),
                                ("cyber-frost", "ud-q4_k_xl")):
            argv = ["maya.py", "--setup", "--model", model, "--qwen-quant", explicit]
            with self.subTest(model=model, explicit=explicit), patch.object(sys, "argv", argv), \
                    patch.object(maya, "stop_signals"), patch("sys.stderr", new_callable=io.StringIO) as stderr:
                with self.assertRaises(SystemExit) as exc:
                    maya.main()
                self.assertEqual(exc.exception.code, 2)
                self.assertIn(f"but --qwen-quant says {explicit}", stderr.getvalue())

    def test_variants_generate_isolated_runtime_configs(self):
        for folder in VARIANTS:
            with self.subTest(folder=folder), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                quant = folder.lower()
                model_id = f"{MODEL}-{quant}"
                expected_label = f"Qwen4-35B-A3B · unsloth {folder}"
                models_dir = root / "models"
                a = SimpleNamespace(model=model_id, model_dir=None, models_dir=str(models_dir), context=None,
                                    yes=True, no_vision=False, repack=False, port=None, env=[], host=None,
                                    api_key=None, no_speed_calibration=True)
                self.assertIsNone(maya.model_option(a))
                model_dir = models_dir / f"Qwen4-35B-A3B-{folder}"
                self.assertEqual(maya.qwen_dir(a, models_dir, {}, a.qwen_quant), model_dir)
                shared_root = root / "shared"
                shared_root.mkdir()
                a.model_dir = str(shared_root)
                snapshot = shared_root / folder
                snapshot.mkdir()
                shard1, shard2 = [snapshot / f"Qwen4-35B-A3B-{folder}-{i:05d}-of-00002.gguf" for i in (1, 2)]
                projector = shared_root / PROJECTOR
                for f in (shard1, shard2, projector):
                    f.touch()
                q6_cfg = root / f"maya-{MODEL}.json"
                q6_cfg.write_text(json.dumps({"installer": {"family": "qwen", "qwen_quant": KEY},
                                              "args": ["--max-context", "1048576"], "port": 9999}))
                run_suffix = ".bat" if maya.WIN else ".sh"
                q6_run = root / f"run-maya-{MODEL}{run_suffix}"
                q6_run.write_text("Q6 run script")
                q6_index = shared_root / "pack" / "index.txt"
                q6_index.parent.mkdir()
                q6_index.write_text("Q6 index")
                q6_before = {f: f.read_bytes() for f in (q6_cfg, q6_run, q6_index)}

                def pack_tool(argv, *, env):
                    self.assertEqual(Path(argv[argv.index("--gguf") + 1]), shard1)
                    if Path(argv[1]).name == "iq_pack.py":
                        self.assertIn("--compat-bf16", argv)
                    fake_pack_tool(argv, env=env)

                geometry = {"qwen4exp.block_count": 41, "qwen4exp.nextn_predict_layers": 1, "qwen4exp.expert_count": 256}
                pc = {"gpus": [{"index": 2, "vram_gb": 24}], "backend": "cuda"}
                before = json.loads(q6_cfg.read_text())
                with patch.object(maya, "ROOT", root), patch.object(maya, "check_pc", return_value=pc), \
                        patch.object(maya, "mem_gb", return_value=(32, 32)), \
                        patch.object(maya, "choose", side_effect=lambda title, intro, rows, default, yes: default), \
                        patch.object(maya, "tools_step", return_value=root), patch.object(maya, "build_step", return_value={}), \
                        patch.object(maya, "file_incomplete", side_effect=lambda m, p: not p.is_file()), \
                        patch.object(maya, "sha256_checked", return_value=True) as verify, \
                        patch.object(maya, "offer_download", side_effect=AssertionError("unexpected download")), \
                        patch.object(maya, "vision_encoder_ready", return_value=True), \
                        patch.object(maya, "run", side_effect=pack_tool), \
                        patch("gguf_reader.GGUFFile", return_value=SimpleNamespace(metadata=geometry)):
                    p = maya.set_up_qwen(a, before)

                self.assertEqual(verify.call_args_list,
                                 [call(shard, sha) for shard, (_, sha) in zip((shard1, shard2), VARIANTS[folder])]
                                 + [call(projector, PROJECTOR_SHA)])
                cfg = json.loads(p.read_text())
                self.assertEqual(p.name, f"maya-{model_id}.json")
                self.assertTrue(p.with_name(f"run-{p.stem}{run_suffix}").is_file())
                self.assertEqual({f: f.read_bytes() for f in q6_before}, q6_before)
                self.assertEqual((cfg["model_name"], cfg["reasoning_effort"], cfg["gpu"]), (model_id, "high", [2]))
                self.assertEqual(cfg["installer"]["quant"], model_dir.name)
                self.assertEqual(maya.Q.config_key(cfg), quant)
                self.assertEqual(maya.Q.model_key(cfg), "Qwen4-35B-A3B")
                self.assertEqual(maya.Q.config_label(cfg), expected_label)
                args = cfg["args"]
                pack = Path(maya.flag_value(args, "--pack"))
                self.assertNotEqual(pack, q6_index.parent)
                self.assertEqual(maya.flag_value(args, "--native"), str(shard1))
                self.assertEqual(maya.flag_value(args, "--ple-gguf"), str(shard2))
                self.assertEqual(maya.flag_value(args, "--ple-io"), "mmap")
                self.assertEqual(maya.flag_value(args, "--mtp"), str(pack / "mtp"))
                self.assertEqual(maya.flag_value(args, "--expert-profile"), str(pack / "expert-profile.bin"))
                self.assertEqual(maya.flag_value(args, "--max-context"), str(maya.qwen_recommended_context(24, quant=KEY)))
                self.assertEqual(maya.flag_value(args, "--prefill"), "auto")
                self.assertEqual(maya.flag_value(args, "--expert-cache"), "auto")
                self.assertNotIn("env", cfg)
                self.assertIn("--vision", args)
                self.assertEqual(cfg["vision"], {"exe": str(maya.VEXE), "mmproj": str(projector), "gpu": True})
                description = models.describe(p, None)
                self.assertEqual((description["shown"], description["quant"]), ("Qwen4-35B-A3B", f"unsloth {folder}"))
                self.assertEqual(description["contexts"], maya.Q.QWEN4_CONTEXTS)

    def test_q6_repack_does_not_replace_q8_pack_in_shared_model_dir(self):
        q8 = "ud-q8_k_xl"
        for record in ("compat-bf16.json", maya.PACK_SOURCES):
            with self.subTest(record=record), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                directory = root / "Qwen4-35B-A3B-UD-Q8_K_XL"
                q8_pack = directory / "pack"
                q8_pack.mkdir(parents=True)
                q6_files = [directory / name for name in SHARDS]
                q8_files = [directory / name for name in maya.qwen_entry(q8)["files"]]
                for f in q6_files + q8_files:
                    f.touch()
                q8_index = q8_pack / "index.txt"
                q8_index.write_text("Q8 index")
                if record == maya.PACK_SOURCES:
                    maya.stamp_pack(q8_pack, q8_files)
                else:
                    (q8_pack / record).write_text(json.dumps({"source": str(q8_files[0])}))
                original = {f: f.read_bytes() for f in q8_pack.iterdir()}

                with patch.object(maya, "run", side_effect=fake_pack_tool):
                    pack = maya.qwen_pack_step(SimpleNamespace(repack=True), directory, q6_files, root, quant=KEY)
                self.assertEqual(pack, directory / f"pack-{KEY}")
                self.assertEqual({f: f.read_bytes() for f in q8_pack.iterdir()}, original)

    def test_qwen4_can_resume_its_own_canonical_partial_pack(self):
        quant = "ud-q8_k_xl"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            directory = root / "Qwen4-35B-A3B-UD-Q8_K_XL"
            pack = directory / "pack"
            pack.mkdir(parents=True)
            files = [directory / name for name in maya.qwen_entry(quant)["files"]]
            for f in files:
                f.touch()
            (pack / "compat-bf16.json").write_text(json.dumps({"source": str(files[0])}))
            with patch.object(maya, "run", side_effect=fake_pack_tool):
                result = maya.qwen_pack_step(SimpleNamespace(repack=False), directory, files, root, quant=quant)
            self.assertEqual(result, pack)

    def test_q6_keeps_legacy_pack_path_in_custom_model_dir(self):
        for already_built in (False, True):
            with self.subTest(already_built=already_built), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                files = [root / name for name in SHARDS]
                for f in files:
                    f.touch()
                pack = root / "pack"
                if already_built:
                    pack.mkdir()
                    maya.stamp_pack(pack, files)
                with patch.object(maya, "run", side_effect=fake_pack_tool):
                    result = maya.qwen_pack_step(SimpleNamespace(repack=True), root, files, root, quant=KEY)
                self.assertEqual(result, pack)

    def test_qwen4_repack_refuses_fallback_owned_by_another_quant(self):
        quant = "ud-q8_k_xl"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fallback = root / f"pack-{quant}"
            fallback.mkdir()
            source = fallback / "compat-bf16.json"
            old = json.dumps({"source": str(root / SHARDS[0])})
            source.write_text(old)
            q8_files = [root / name for name in maya.qwen_entry(quant)["files"]]
            for f in q8_files:
                f.touch()
            with patch.object(maya, "run", side_effect=fake_pack_tool) as run, self.assertRaises(SystemExit):
                maya.qwen_pack_step(SimpleNamespace(repack=True), root, q8_files, root, quant=quant)
            run.assert_not_called()
            self.assertEqual(source.read_text(), old)

    def test_qwen4_repack_refuses_populated_fallback_without_usable_provenance(self):
        quant = "ud-q8_k_xl"
        shards = list(maya.qwen_entry(quant)["files"])
        for record in (None, "{", json.dumps({"files": [{"name": shards[0]}, {}]})):
            with self.subTest(record=record), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                fallback = root / f"pack-{quant}"
                fallback.mkdir()
                (fallback / "index.txt").write_text("existing index")
                if record is not None:
                    (fallback / maya.PACK_SOURCES).write_text(record)
                before = {p: p.read_bytes() for p in fallback.iterdir()}
                files = [root / name for name in shards]
                for f in files:
                    f.touch()
                with patch.object(maya, "run", side_effect=fake_pack_tool) as run, \
                        patch.object(maya, "fail", wraps=maya.fail) as fail:
                    with self.assertRaises(SystemExit):
                        maya.qwen_pack_step(SimpleNamespace(repack=True), root, files, root, quant=quant)
                self.assertIn(f"{fallback}: the existing pack has no usable source record", fail.call_args.args[0])
                run.assert_not_called()
                self.assertEqual({p: p.read_bytes() for p in fallback.iterdir()}, before)

    def test_qwen4_repack_refuses_disagreeing_pack_source_records(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pack = root / "pack"
            pack.mkdir()
            q6_files = [root / name for name in SHARDS]
            for f in q6_files:
                f.touch()
            maya.stamp_pack(pack, q6_files)
            q8_shard1 = next(iter(maya.qwen_entry("ud-q8_k_xl")["files"]))
            (pack / "compat-bf16.json").write_text(json.dumps({"source": str(root / q8_shard1)}))
            with patch.object(maya, "run", side_effect=fake_pack_tool) as run, self.assertRaises(SystemExit):
                maya.qwen_pack_step(SimpleNamespace(repack=True), root, q6_files, root, quant=KEY)
            run.assert_not_called()

    def test_config_uses_its_own_defaults(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pack = root / DIR / "pack"
            (pack / "mtp").mkdir(parents=True)
            (pack / "mtp/dense.txt").touch()
            a = SimpleNamespace(port=None, env=[], host=None, api_key=None)
            metadata = {"qwen4exp.block_count": 41, "qwen4exp.nextn_predict_layers": 1, "qwen4exp.expert_count": 256}
            with patch.object(maya, "ROOT", root), patch.object(maya, "write_run_script"), \
                    patch("gguf_reader.GGUFFile", return_value=SimpleNamespace(metadata=metadata)):
                p = maya.write_config_qwen(a, {"gpus": [{"index": 0}]}, {}, pack, root / SHARDS[0],
                                           32768, root, pack.parent, None, KEY, root / SHARDS[1])
            cfg = json.loads(p.read_text())
            self.assertEqual(p.stem, f"maya-{MODEL}")
            self.assertEqual((cfg["model_name"], cfg["reasoning_effort"]), (MODEL, "high"))
            self.assertEqual(cfg["args"][cfg["args"].index("--ple-gguf")+1], str(root / SHARDS[1]))
            profile = Path(cfg["args"][cfg["args"].index("--expert-profile") + 1])
            self.assertEqual(profile.parent, pack)
            self.assertEqual(make_profile.read_profile(profile, 256, 40),
                             [(layer, expert) for expert in range(256) for layer in range(40)])
            self.assertEqual(maya.Q.model_defaults(cfg)[1], "high")

    def test_setup_preserves_a_calibrated_profile(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            metadata = {"qwen4exp.block_count": 6, "qwen4exp.nextn_predict_layers": 1, "qwen4exp.expert_count": 3}
            profile = root / "expert-profile.bin"
            order = [(l, e) for l in reversed(range(5)) for e in reversed(range(3))]
            make_profile.write_profile(profile, order, 3, 5)
            with patch("gguf_reader.GGUFFile", return_value=SimpleNamespace(metadata=metadata)):
                self.assertEqual(maya.qwen4_profile(root, root / SHARDS[0]), profile)
            self.assertEqual(make_profile.read_profile(profile, 3, 5), order)

    def test_existing_hub_snapshot_uses_both_shards_and_root_projector(self):
        a = SimpleNamespace(no_vision=False)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shards = root / "UD-Q6_K_XL"
            shards.mkdir()
            for name in SHARDS:
                (shards / name).touch()
            (root / PROJECTOR).touch()
            with patch.object(maya, "file_incomplete", side_effect=lambda m, p: not p.is_file()), \
                    patch.object(maya, "sha256_checked", return_value=True), \
                    patch.object(maya, "vision_encoder_ready", return_value=True), \
                    patch.object(maya, "offer_download", side_effect=AssertionError("unexpected download")):
                files = maya.qwen_model_step(a, root, KEY)
                self.assertEqual(files, [shards / name for name in SHARDS])
                vision = maya.qwen_vision_step(a, {}, {}, root, root, files[0], quant=KEY)
                self.assertEqual(vision["mmproj"], str(root / PROJECTOR))
                self.assertNotIn("model", vision)

    def test_explicit_quant_folder_uses_projector_from_direct_or_snapshot_layout(self):
        quant = "ud-q8_k_xl"
        for local, in_vision in ((True, True), (True, False), (False, True), (False, False)):
            with self.subTest(local=local, in_vision=in_vision), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                shards = root / "UD-Q8_K_XL"
                shards.mkdir()
                base = shards if local else root
                projector = (base / "vision" if in_vision else base) / PROJECTOR
                projector.parent.mkdir(exist_ok=True)
                projector.touch()
                if local:
                    (root / PROJECTOR).touch()
                shard1 = shards / next(iter(maya.qwen_entry(quant)["files"]))
                a = SimpleNamespace(no_vision=False)
                with patch.object(maya, "file_incomplete", side_effect=lambda m, p: not p.is_file()), \
                        patch.object(maya, "sha256_checked", return_value=True) as verify, \
                        patch.object(maya, "vision_encoder_ready", return_value=True), \
                        patch.object(maya, "offer_download", side_effect=AssertionError("unexpected download")):
                    vision = maya.qwen_vision_step(a, {}, {}, root, shards, shard1, quant=quant)
                self.assertEqual(vision["mmproj"], str(projector))
                verify.assert_called_once_with(projector, PROJECTOR_SHA)

    def test_explicit_quant_folder_uses_valid_parent_projector_over_invalid_local(self):
        quant = "ud-q8_k_xl"
        valid = b"good projector"
        for invalid in (valid[:4], b"bad! projector"):
            with self.subTest(invalid=invalid), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                shards = root / "UD-Q8_K_XL"
                (shards / "vision").mkdir(parents=True)
                local = shards / "vision" / PROJECTOR
                local.write_bytes(invalid)
                parent = root / PROJECTOR
                parent.write_bytes(valid)
                shard1 = shards / next(iter(maya.qwen_entry(quant)["files"]))
                manifest = {**maya.qwen_vision_model(quant), "files": {PROJECTOR: len(valid)}}
                a = SimpleNamespace(no_vision=False)
                with patch.object(maya, "qwen_vision_model", return_value=manifest), \
                        patch.object(maya, "sha256_checked", side_effect=lambda path, sha: path == parent) as verify, \
                        patch.object(maya, "vision_encoder_ready", return_value=True), \
                        patch.object(maya, "offer_download", side_effect=AssertionError("unexpected download")):
                    vision = maya.qwen_vision_step(a, {}, {}, root, shards, shard1, quant=quant)
                self.assertEqual(vision["mmproj"], str(parent))
                checks = [call(parent, PROJECTOR_SHA)]
                if len(invalid) == len(valid):
                    checks.insert(0, call(local, PROJECTOR_SHA))
                self.assertEqual(verify.call_args_list, checks)
                self.assertEqual(local.read_bytes(), invalid)

    def test_wrong_projector_without_a_valid_alternative_is_left_in_place(self):
        quant = "ud-q8_k_xl"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            projector = root / PROJECTOR
            projector.write_bytes(b"bad projector")
            shard1 = root / next(iter(maya.qwen_entry(quant)["files"]))
            manifest = {**maya.qwen_vision_model(quant), "files": {PROJECTOR: projector.stat().st_size}}
            a = SimpleNamespace(no_vision=False)
            with patch.object(maya, "qwen_vision_model", return_value=manifest), \
                    patch.object(maya, "sha256_checked", return_value=False) as verify, \
                    patch.object(maya, "vision_encoder_ready", side_effect=AssertionError("unexpected build")), \
                    patch.object(maya, "offer_download", side_effect=AssertionError("unexpected download")), \
                    patch.object(maya, "fail", wraps=maya.fail) as fail:
                with self.assertRaises(SystemExit):
                    maya.qwen_vision_step(a, {}, {}, root, root, shard1, quant=quant)
            self.assertIn(f"{projector}: the sha256 does not match", fail.call_args.args[0])
            verify.assert_called_once_with(projector, PROJECTOR_SHA)
            self.assertEqual(projector.read_bytes(), b"bad projector")
