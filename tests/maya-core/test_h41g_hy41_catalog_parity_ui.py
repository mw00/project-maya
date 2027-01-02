# Spec: docs/maya-core/spec/test-runner.md
# SPDX-License-Identifier: Apache-2.0
"""H41g tests: Hy4.1 catalog, Hub .gguf_file, #2245 cancel lock & child reaping,
5 maya_app parity gaps, GLM-5.3-Flash multi-Arc (#1847), Models control API +
round-trip settings, and locked live.requests Monitor snapshot.
"""

from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app import cli, config_store, install, runtime_parity, serve  # noqa: E402
from maya_app.install.crypto import generate_ed25519_keypair, sign_index  # noqa: E402
from maya_app.install.downloader import DownloadCancelController  # noqa: E402
from maya_app.serve.models_control import LiveRequestTracker  # noqa: E402


_MOCK_ENGINE_SCRIPT = r"""
import sys, time
print("INFO model=hy4 eos=2", flush=True)
print("READY 4096 stop multi=2", flush=True)
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    if line == "QUIT":
        break
    if line.startswith("STOP"):
        continue
    if line.startswith("GEN "):
        parts = line.split()
        rid = None
        for p in parts:
            if p.startswith("rid="):
                rid = p.split("=", 1)[1]
        prefix = f"{rid} " if rid else ""
        print(f"PP {prefix}done=4 total=8", flush=True)
        time.sleep(0.05)
        print(f"TOK {prefix}10", flush=True)
        time.sleep(0.05)
        print(f"TOK {prefix}11", flush=True)
        print(f"TOK {prefix}2", flush=True)
        print(f"DONE {prefix}3 8 10.0 20.0 stop 0 0 0 0 0", flush=True)
"""


def _http_json(
    host: str,
    port: int,
    method: str,
    path: str,
    body: Dict[str, Any] | None = None,
    headers: Dict[str, str] | None = None,
) -> Tuple[int, Dict[str, Any]]:
    conn = http.client.HTTPConnection(host, port, timeout=10.0)
    try:
        req_headers = dict(headers or {})
        raw = b""
        if body is not None:
            raw = json.dumps(body).encode("utf-8")
            req_headers["Content-Type"] = "application/json"
            req_headers["Content-Length"] = str(len(raw))
        conn.request(method, path, body=raw, headers=req_headers)
        resp = conn.getresponse()
        data = resp.read().decode("utf-8")
        return resp.status, json.loads(data) if data else {}
    finally:
        conn.close()


_V1_SLUG = "mw00/project-" + "maya"


class TestHy41CatalogAndHubGgufFile(unittest.TestCase):
    def test_download_41_catalog_schema_and_guidance(self) -> None:
        cat_path = REPO_ROOT / "tools" / "hy4" / "download_41.json"
        self.assertTrue(cat_path.is_file())
        cat = install.load_hy4_catalog(cat_path)
        self.assertEqual(cat["name"], "Hy4.1-Flash")
        self.assertEqual(cat["model_id"], "hy4")

        # 256K guidance
        cg = cat["context_guidance"]
        self.assertEqual(cg["max_context"], 262144)
        self.assertEqual(cg["recommended_256k"]["kv"], "q8")

        # Shared Q6_K DFly2.1 drafter
        drafter = cat["drafter"]
        self.assertTrue(drafter["shared"])
        self.assertEqual(drafter["quant_type"], "Q6_K")
        self.assertEqual(drafter["family"], "dfly2.1")

        # Maya-XS-8GB Hub .gguf_file layout
        resolved_8gb = install.resolve_hy4_quant(cat, "Hy4.1-Flash-Maya-XS", layout="8gb")
        self.assertEqual(len(resolved_8gb["files"]), 1)
        f0 = resolved_8gb["files"][0]
        self.assertTrue(f0["is_hub_gguf_file"])
        self.assertTrue(f0["hub_path"].endswith(".gguf_file"))
        self.assertEqual(f0["local_name"], "Hy4.1-Flash-Maya-XS-8GB-00001-of-00002.gguf")
        self.assertIn("262144", resolved_8gb["plan"]["need_gib_q8"])
        self.assertIsNotNone(resolved_8gb["drafter"])
        self.assertTrue(resolved_8gb["drafter"]["shared"])
        self.assertEqual(resolved_8gb["drafter"]["quant_type"], "Q6_K")

    def test_import_model_dir_supports_hub_gguf_file_and_pointer(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = root / "data"
            model_dir = root / "Hy4.1-Flash-Maya-XS-8GB"
            model_dir.mkdir(parents=True)

            import struct as _struct

            def _gguf(arch: str) -> bytes:
                k = b"general.architecture"
                v = arch.encode("utf-8")
                return b"GGUF" + _struct.pack("<IQQ", 3, 0, 1) + _struct.pack("<Q", len(k)) + k + _struct.pack("<IQ", 8, len(v)) + v

            hub_file = model_dir / "Hy4.1-Flash-Maya-XS-8GB-00001-of-00002.gguf_file"
            hub_file.write_bytes(_gguf("hy4"))
            engram = model_dir / "Hy4.1-Flash-engram-00002-of-00002.gguf"
            engram.write_bytes(_gguf("hy4"))
            drafter = model_dir / "Hy4.1-Flash-DFly2.1-Q6_K.dfly2"
            drafter.write_bytes(b"GGUF\x03\x00\x00\x00draft")
            (model_dir / ".gguf_file").write_text(hub_file.name + "\n", encoding="utf-8")

            entry = install.import_model_dir(data_dir, model_dir, model_id="hy41-xs-8gb")
            self.assertEqual(entry["format"], "gguf")
            self.assertEqual(entry["gguf_file_pointer"], hub_file.name)
            gguf_by_path = {g["path"]: g for g in entry["gguf_files"]}
            self.assertIn(hub_file.name, gguf_by_path)
            self.assertTrue(gguf_by_path[hub_file.name]["hub_gguf_file"])
            self.assertEqual(
                gguf_by_path[hub_file.name]["local_name"],
                "Hy4.1-Flash-Maya-XS-8GB-00001-of-00002.gguf",
            )
            self.assertEqual(gguf_by_path[hub_file.name]["shard_index"], 1)
            self.assertEqual(gguf_by_path[hub_file.name]["shard_total"], 2)
            drafters = [c for c in entry["companion_files"] if c.get("kind") == "drafter"]
            self.assertEqual(len(drafters), 1)


class TestDownloadCancelLockAndChildReaping(unittest.TestCase):
    def test_cancel_holds_download_lock_and_reaps_child_process(self) -> None:
        ctrl = DownloadCancelController()
        started = threading.Event()
        exited = threading.Event()
        child_box: list[subprocess.Popen[str]] = []

        def _worker() -> None:
            with ctrl.hold_download_lock():
                proc = subprocess.Popen(
                    [sys.executable, "-c", "import time; time.sleep(30)"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=(os.name != "nt"),
                )
                child_box.append(proc)
                ctrl.register_process(proc)
                started.set()
                try:
                    proc.wait(timeout=10.0)
                finally:
                    ctrl.unregister_process(proc)
                    for st in (proc.stdout, proc.stderr):
                        if st is not None:
                            st.close()
                exited.set()

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        self.assertTrue(started.wait(timeout=5.0))
        self.assertTrue(ctrl.is_downloading)
        self.assertTrue(ctrl.downloading.locked())

        closed = ctrl.cancel(wait=True, timeout=5.0)
        self.assertGreaterEqual(closed, 1)
        self.assertTrue(exited.is_set())
        self.assertFalse(ctrl.is_downloading)
        self.assertFalse(ctrl.downloading.locked())
        self.assertEqual(ctrl.active_process_count(), 0)
        self.assertIsNotNone(child_box[0].poll())
        t.join(timeout=2.0)


class TestFiveMayaAppParityGaps(unittest.TestCase):
    def test_non_ascii_utf8_safety(self) -> None:
        runtime_parity.ensure_utf8_stdio()
        env = runtime_parity.utf8_subprocess_env({})
        self.assertEqual(env["PYTHONUTF8"], "1")
        self.assertEqual(env["PYTHONIOENCODING"], "utf-8")

        with tempfile.TemporaryDirectory() as td:
            import struct as _struct

            k = b"general.architecture"
            v = b"hy4"
            hy4_gguf = b"GGUF" + _struct.pack("<IQQ", 3, 0, 1) + _struct.pack("<Q", len(k)) + k + _struct.pack("<IQ", 8, len(v)) + v
            uni_dir = Path(td) / "modèle_日本語_テスト"
            uni_dir.mkdir(parents=True)
            g = uni_dir / "hy4-テスト.gguf"
            g.write_bytes(hy4_gguf)
            entry = install.import_model_dir(Path(td) / "data_αβ", uni_dir)
            self.assertEqual(entry["gguf_files"][0]["path"], "hy4-テスト.gguf")

    def test_signed_index_and_github_repo_id_verification(self) -> None:
        priv, pub = generate_ed25519_keypair(force_pure_python=True)
        good_index = sign_index(
            {
                "schema": 1,
                "repo": _V1_SLUG,
                "core": {
                    "1.0.0": {
                        "url": f"https://github.com/{_V1_SLUG}/releases/download/v1.0.0/core.zip",
                        "sha256": "a" * 64,
                    }
                },
            },
            priv,
            force_pure_python=True,
        )
        verified = runtime_parity.verify_github_release_index(
            good_index,
            public_key=pub,
            expected_repo=_V1_SLUG,
            force_pure_python=True,
        )
        self.assertEqual(verified["verified_repo"], _V1_SLUG)

        # Reject spoofed repo ID
        bad_repo = sign_index(
            {"schema": 1, "repo": "attacker/evil-maya", "core": {}},
            priv,
            force_pure_python=True,
        )
        with self.assertRaises(runtime_parity.RepoVerificationError):
            runtime_parity.verify_github_release_index(
                bad_repo,
                public_key=pub,
                expected_repo=_V1_SLUG,
                force_pure_python=True,
            )

        # Reject cross-repo GitHub download URL even when repo field contains the former public slug
        spoofed_url = sign_index(
            {
                "schema": 1,
                "repo": _V1_SLUG,
                "core": {
                    "1.0.0": {
                        "url": "https://github.com/evil/fork/releases/download/v1.0.0/core.zip",
                        "sha256": "b" * 64,
                    }
                },
            },
            priv,
            force_pure_python=True,
        )
        with self.assertRaises(runtime_parity.RepoVerificationError):
            runtime_parity.verify_github_release_index(
                spoofed_url,
                public_key=pub,
                expected_repo=_V1_SLUG,
                force_pure_python=True,
            )

    def test_crash_ntstatus_diagnostics_without_leaking_prompts(self) -> None:
        d1 = runtime_parity.classify_exit_code(0xC0000005)
        self.assertEqual(d1["name"], "STATUS_ACCESS_VIOLATION")
        self.assertEqual(d1["hex"], "0xC0000005")

        d2 = runtime_parity.classify_exit_code(-1073741819)
        self.assertEqual(d2["name"], "STATUS_ACCESS_VIOLATION")

        d3 = runtime_parity.classify_exit_code(0xC0000135)
        self.assertEqual(d3["name"], "STATUS_DLL_NOT_FOUND")

        d4 = runtime_parity.classify_exit_code(-11)
        self.assertEqual(d4["name"], "SIGSEGV")

        win_user_path = "C:" + "\\Users" + "\\Alice\\models\\test.gguf"
        leaked_stderr = (
            "GEN 128 rid=1 101,102,103,104\n"
            '{"prompt": "my private medical record", "content": "secret text"}\n'
            "Authorization: Bearer sk-supersecret123456\n"
            f"Crash inside {win_user_path}\n"
        )
        rep = serve.EngineCrashReport(
            timestamp=1.0,
            exit_code=-1073741819,
            reason="crash on prompt: secret user question",
            stderr_tail=leaked_stderr,
        )
        payload = rep.to_dict()
        self.assertEqual(payload["exit_diagnosis"]["name"], "STATUS_ACCESS_VIOLATION")
        self.assertNotIn("101,102,103", payload["stderr_tail"])
        self.assertNotIn("my private medical record", payload["stderr_tail"])
        self.assertNotIn("sk-supersecret123456", payload["stderr_tail"])
        self.assertNotIn("Alice", payload["stderr_tail"])

    def test_sanitized_bench_export_cli_and_remote_rejection(self) -> None:
        self.assertTrue(runtime_parity.is_remote_export_path(r"\\fileserver\share\out.json"))
        self.assertTrue(runtime_parity.is_remote_export_path("https://example.com/bench.json"))
        self.assertFalse(runtime_parity.is_remote_export_path("/tmp/bench.json"))

        with tempfile.TemporaryDirectory() as td:
            out_file = Path(td) / "export_résumé.json"
            rc = cli.main(["--bench-export", str(out_file), "--model", "glm53", "--backend", "sycl", "--gpus", "0,1"])
            self.assertEqual(rc, 0)
            self.assertTrue(out_file.is_file())
            doc = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertTrue(doc["sanitized"])
            raw = out_file.read_text(encoding="utf-8")
            self.assertNotIn("/home/", raw)

            # Remote path rejected with non-zero code
            rc_bad = cli.main(["--bench-export", "https://evil.example/upload.json"])
            self.assertEqual(rc_bad, 2)

    def test_multi_arc_selection_glm53_and_wsl2_l0_preserved(self) -> None:
        arcs = [
            {"index": 0, "name": "Intel Arc B580", "vram_gb": 12.0, "discrete": True},
            {"index": 1, "name": "Intel Arc B580", "vram_gb": 12.0, "discrete": True},
            {"index": 2, "name": "Intel UHD iGPU", "vram_gb": 4.0, "discrete": False},
        ]
        # GLM-5.3-Flash (#1847) selects all usable discrete Arc GPUs by default
        picked_glm = runtime_parity.select_arc_devices(arcs, model_id="glm53")
        self.assertEqual([g["index"] for g in picked_glm], [0, 1])

        # Explicit --gpus 0,1 for GLM-5.3-Flash works
        picked_glm_exp = runtime_parity.select_arc_devices(arcs, requested="0,1", model_id="glm53")
        self.assertEqual([g["index"] for g in picked_glm_exp], [0, 1])

        # ik2 stays single-Arc and rejects multi-Arc request
        self.assertEqual([g["index"] for g in runtime_parity.select_arc_devices(arcs, model_id="ik2")], [0])
        with self.assertRaises(ValueError):
            runtime_parity.select_arc_devices(arcs, requested="0,1", model_id="ik2")

        # WSL2: build_sycl_env does NOT force UR_L0_USE_IMMEDIATE_COMMANDLISTS=1 (q4s_ctx.cpp sets 0)
        env_wsl = runtime_parity.build_sycl_env([0, 1], base_env={}, is_wsl2=True)
        self.assertEqual(env_wsl["ONEAPI_DEVICE_SELECTOR"], "level_zero:0,1")
        self.assertNotIn("UR_L0_USE_IMMEDIATE_COMMANDLISTS", env_wsl)

        # Explicit user override on WSL2 is preserved verbatim
        env_wsl_override = runtime_parity.build_sycl_env(
            [0, 1],
            base_env={"UR_L0_USE_IMMEDIATE_COMMANDLISTS": "1"},
            is_wsl2=True,
        )
        self.assertEqual(env_wsl_override["UR_L0_USE_IMMEDIATE_COMMANDLISTS"], "1")

        # Single zero-based Arc GPU selects level_zero:0; non-zero-based / non-contiguous
        # GPU lists use level_zero:gpu so --gpus indices are not double-indexed by SYCL.
        env_single0 = runtime_parity.build_sycl_env([0], base_env={}, is_wsl2=False)
        self.assertEqual(env_single0["ONEAPI_DEVICE_SELECTOR"], "level_zero:0")
        self.assertEqual(env_single0["SYCL_CACHE_PERSISTENT"], "1")
        self.assertEqual(env_single0["ZES_ENABLE_SYSMAN"], "1")

        env_nonzero = runtime_parity.build_sycl_env([1], base_env={}, is_wsl2=False)
        self.assertEqual(env_nonzero["ONEAPI_DEVICE_SELECTOR"], "level_zero:gpu")

        env_noncontig = runtime_parity.build_sycl_env([0, 2], base_env={}, is_wsl2=False)
        self.assertEqual(env_noncontig["ONEAPI_DEVICE_SELECTOR"], "level_zero:gpu")

        # Empty/blank ONEAPI_DEVICE_SELECTOR in base_env falls back to default, while
        # an explicit non-empty override is preserved verbatim.
        env_blank = runtime_parity.build_sycl_env([0], base_env={"ONEAPI_DEVICE_SELECTOR": "   "}, is_wsl2=False)
        self.assertEqual(env_blank["ONEAPI_DEVICE_SELECTOR"], "level_zero:0")

        env_explicit = runtime_parity.build_sycl_env([1], base_env={"ONEAPI_DEVICE_SELECTOR": "level_zero:1"}, is_wsl2=False)
        self.assertEqual(env_explicit["ONEAPI_DEVICE_SELECTOR"], "level_zero:1")


class TestModelsControlApiAndLockedLiveMonitor(unittest.TestCase):
    def test_models_control_settings_roundtrip_and_live_monitor(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg_dir = root / "configs"
            cfg_dir.mkdir()
            settings_file = root / "shared_settings.json"

            # Create canonical configs for hy4 and glm53
            config_store.save_config(
                cfg_dir / "maya-hy4.json",
                {
                    "model_id": "hy4",
                    "backend": "cuda",
                    "model_path": str(root / "hy4.gguf"),
                    "gpus": [0],
                    "settings": {"ctx_max": 32768, "kv": "q8", "parallel": 2},
                    "env": {"MAYA_CUSTOM": "keep_me"},
                },
            )
            config_store.save_config(
                cfg_dir / "maya-glm53.json",
                {
                    "model_id": "glm53",
                    "backend": "sycl",
                    "model_path": str(root / "glm53.gguf"),
                    "gpus": [0, 1],
                    "settings": {"ctx_max": 32768, "kv": "q8"},
                },
            )

            engine = serve.EngineProcess(
                [sys.executable, "-c", _MOCK_ENGINE_SCRIPT],
                parallel=2,
                auto_serve_flag=False,
                ready_timeout=10.0,
            )
            engine.start()
            srv = serve.create_server(
                engine,
                host="127.0.0.1",
                port=0,
                model_id="hy4",
                enable_web_ui=False,
                configs_dir=cfg_dir,
                settings_file=settings_file,
                require_control_session=False,
            )
            host, port = srv.start_background()
            try:
                # 1. GET /api/models lists both configs
                st, models_doc = _http_json(host, port, "GET", "/api/models")
                self.assertEqual(st, 200)
                files = [m["file"] for m in models_doc["models"]]
                self.assertEqual(files, ["maya-glm53.json", "maya-hy4.json"])
                self.assertTrue(models_doc["loaded"])

                # 2. POST /api/models/settings dry_run does not mutate disk
                st, dry = _http_json(
                    host,
                    port,
                    "POST",
                    "/api/models/settings",
                    {"file": "maya-hy4.json", "settings": {"context": 262144, "kv": "q8"}, "dry_run": True},
                )
                self.assertEqual(st, 200)
                self.assertTrue(dry["dry_run"])
                self.assertIn("--max-context", dry["command"]["args"])
                self.assertIn("262144", dry["command"]["args"])
                reloaded_before = config_store.read_config(cfg_dir / "maya-hy4.json").config
                self.assertEqual(reloaded_before["settings"]["ctx_max"], 32768)

                # 3. POST /api/models/settings real save round-trips cleanly (with expected_revision, P1-02)
                st, saved = _http_json(
                    host,
                    port,
                    "POST",
                    "/api/models/settings",
                    {
                        "file": "maya-hy4.json",
                        "expected_revision": dry["revision"],
                        "settings": {"context": 262144, "reserve_gb": "0.5,0.75", "env": {"MAYA_CUSTOM": "updated"}},
                    },
                )
                self.assertEqual(st, 200)
                self.assertFalse(saved["dry_run"])
                self.assertTrue(saved["changed"])
                self.assertEqual(saved["settings"]["ctx_max"], 262144)
                reloaded_after = config_store.read_config(cfg_dir / "maya-hy4.json").config
                self.assertEqual(reloaded_after["settings"]["ctx_max"], 262144)
                self.assertEqual(reloaded_after["settings"]["reserve_gb"], "0.5,0.75")
                self.assertEqual(reloaded_after["env"]["MAYA_CUSTOM"], "updated")

                # 4. Path traversal rejected
                st, _ = _http_json(
                    host,
                    port,
                    "POST",
                    "/api/models/settings",
                    {"file": "../evil.json", "settings": {"context": 4096}},
                )
                self.assertEqual(st, 400)

                # 5. GET/POST /settings shared defaults round-trip
                st, s0 = _http_json(host, port, "GET", "/settings")
                self.assertEqual(st, 200)
                self.assertFalse(s0["shared"])

                st, s1 = _http_json(
                    host,
                    port,
                    "POST",
                    "/settings",
                    {"defaults": {"temperature": 0.6, "top_p": 0.9, "max_tokens": 512}},
                )
                self.assertEqual(st, 200)
                self.assertTrue(s1["shared"])
                self.assertEqual(s1["defaults"]["temperature"], 0.6)
                self.assertTrue(settings_file.is_file())

                st, s2 = _http_json(host, port, "GET", "/settings")
                self.assertEqual(st, 200)
                self.assertTrue(s2["shared"])
                self.assertEqual(s2["defaults"]["max_tokens"], 512)

                st, s3 = _http_json(host, port, "POST", "/settings", {"defaults": None})
                self.assertEqual(st, 200)
                self.assertFalse(s3["shared"])

                # 6. POST /api/models/switch switches active config
                st, sw = _http_json(host, port, "POST", "/api/models/switch", {"file": "maya-glm53.json"})
                self.assertEqual(st, 200)
                self.assertEqual(sw["model"], "glm53")

                # 7. Locked live.requests Monitor snapshot during concurrent generation
                seen_active: list[int] = []
                chat_done = threading.Event()

                def _run_chat() -> None:
                    _http_json(
                        host,
                        port,
                        "POST",
                        "/v1/chat/completions",
                        {"model": "glm53", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8},
                    )
                    chat_done.set()

                t = threading.Thread(target=_run_chat, daemon=True)
                t.start()
                deadline = time.monotonic() + 5.0
                while not chat_done.is_set() and time.monotonic() < deadline:
                    st_m, metrics = _http_json(host, port, "GET", "/metrics")
                    self.assertEqual(st_m, 200)
                    live = metrics["live"]
                    self.assertIsInstance(live["requests"], list)
                    if live["active"] > 0:
                        seen_active.append(live["active"])
                        row = live["requests"][0]
                        self.assertIn(row["state"], ("reading", "generating"))
                    time.sleep(0.01)
                t.join(timeout=5.0)
                self.assertTrue(chat_done.is_set())
                self.assertGreater(len(seen_active), 0)

                st_m, metrics_after = _http_json(host, port, "GET", "/metrics")
                self.assertEqual(st_m, 200)
                self.assertEqual(metrics_after["live"]["state"], "idle")
                self.assertEqual(metrics_after["live"]["requests"], [])
                self.assertEqual(metrics_after["totals"]["requests"], 1)
                self.assertEqual(len(metrics_after["requests"]), 1)

                # 8. POST /models/unload and POST /models/load (strict zero-byte bodyless POST, P0-S1)
                st_u, unl = _http_json(host, port, "POST", "/models/unload", None)
                self.assertEqual(st_u, 200)
                self.assertFalse(unl["loaded"])
                st_l, ld = _http_json(host, port, "POST", "/models/load", None)
                self.assertEqual(st_l, 200)
                self.assertTrue(ld["loaded"])
            finally:
                srv.stop()
                engine.close()

    def test_live_tracker_concurrent_snapshot_stress(self) -> None:
        tracker = LiveRequestTracker(max_history=10)
        stop = threading.Event()
        errors: list[BaseException] = []

        def _mutator(idx: int) -> None:
            try:
                for n in range(40):
                    rid = tracker.begin_request(prompt_tokens=16, max_tokens=32, rid=idx * 100 + n, slot_id=idx)
                    tracker.update_prefill(rid, prompt_read=8, prompt_total=16)
                    tracker.update_token(rid, generated=n + 1, in_thinking=(n % 2 == 0))
                    tracker.finish_request(rid, output_tokens=n + 1)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        def _reader() -> None:
            try:
                while not stop.is_set():
                    snap = tracker.snapshot()
                    live = snap["live"]
                    # Deep-copy isolation: mutating returned list must not affect tracker
                    live["requests"].append({"corrupted": True})
                    self.assertEqual(live["active"], len(live["requests"]) - 1)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        readers = [threading.Thread(target=_reader, daemon=True) for _ in range(3)]
        writers = [threading.Thread(target=_mutator, args=(i,), daemon=True) for i in range(4)]
        for t in readers + writers:
            t.start()
        for t in writers:
            t.join(timeout=10.0)
        stop.set()
        for t in readers:
            t.join(timeout=5.0)
        self.assertEqual(errors, [])
        final = tracker.snapshot()
        self.assertEqual(final["live"]["active"], 0)
        self.assertEqual(final["totals"]["requests"], 160)


if __name__ == "__main__":
    unittest.main()
