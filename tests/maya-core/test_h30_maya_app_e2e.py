#!/usr/bin/env python3
# Spec: docs/maya-core/spec/test-runner.md
# SPDX-License-Identifier: Apache-2.0
"""End-to-end integration tests for Task H30: unified maya_app/ driving maya-core."""

from __future__ import annotations

import contextlib
import gc
import http.client
import io
import json
import os
import shutil
import shlex
import stat
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
import warnings
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import maya_app  # noqa: E402
from maya_app import chat, cli, cli_aliases, config_store, install, registry, serve, tok  # noqa: E402

def _default_maya_core_bin() -> Path:
    env_bin = os.environ.get("MAYA_CORE_BIN", "").strip()
    if env_bin:
        return Path(env_bin)
    for rel in (
        "build-cuda-pack/maya-core",
        "build/maya-core",
        "build-cuda-pack/maya-core.exe",
        "build/maya-core.exe",
    ):
        cand = REPO_ROOT / rel
        if cand.is_file():
            return cand
    return REPO_ROOT / "build" / "maya-core"


REAL_MAYA_CORE_BIN = _default_maya_core_bin()
REAL_TINY_GGUF = Path(
    os.environ.get(
        "MAYA_TEST_TINY_GGUF",
        str(REPO_ROOT / "bench" / "qwen4moe" / "q4tiny-full.gguf"),
    )
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_sse_events(raw: bytes) -> List[Tuple[Optional[str], str]]:
    """Parse an SSE stream into a list of ``(event_name, data_str)`` tuples."""
    events: List[Tuple[Optional[str], str]] = []
    cur_event: Optional[str] = None
    cur_data: List[str] = []
    for line in raw.decode("utf-8").splitlines():
        if not line:
            if cur_data:
                events.append((cur_event, "\n".join(cur_data)))
                cur_event = None
                cur_data = []
            continue
        if line.startswith("event:"):
            cur_event = line[len("event:"):].strip()
        elif line.startswith("data:"):
            cur_data.append(line[len("data:"):].strip())
    if cur_data:
        events.append((cur_event, "\n".join(cur_data)))
    return events


def _make_zip_bytes(files: Dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    return buf.getvalue()


MOCK_SERVE_ENGINE = textwrap.dedent(
    r"""
    import sys

    sys.stdout.write("INFO engine=mock-h30 engine_kind=qwen4moe arch=qwen4exp context=4096 eos=2\n")
    sys.stdout.write("READY 4096 stop pause\n")
    sys.stdout.flush()

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        verb = parts[0]
        if verb == "QUIT":
            break
        if verb == "STOP":
            continue
        if verb == "GEN":
            max_new = int(parts[1])
            prompt_ids = [int(x) for x in parts[-1].split(",") if x]
            # Emit 3 deterministic tokens (10, 11, 12) and EOS (2)
            out_toks = [10, 11, 12, 2][:max_new]
            for tid in out_toks:
                sys.stdout.write(f"TOK {tid}\n")
                sys.stdout.flush()
            finish = "stop" if 2 in out_toks else "length"
            sys.stdout.write(f"DONE {len(out_toks)} {len(prompt_ids)} 1.0 2.0 {finish} 0 0 0 0 0\n")
            sys.stdout.flush()
    """
)


MOCK_LEGACY_LING_ENGINE = textwrap.dedent(
    r"""
    import sys

    has_ctx = "--ctx" in sys.argv
    has_max_context = "--max-context" in sys.argv
    sys.stdout.write(f"INFO engine_kind=ling has_ctx={int(has_ctx)} has_max_context={int(has_max_context)}\n")
    sys.stdout.write("READY 2048\n")
    sys.stdout.flush()

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        if line == "QUIT":
            break
        if line.startswith("GEN "):
            parts = line.split()
            prompt_ids = [int(x) for x in parts[-1].split(",") if x]
            sys.stdout.write("TOK 10\n")
            sys.stdout.write(f"DONE 1 {len(prompt_ids)} 1.0 1.0 stop\n")
            sys.stdout.flush()
    """
)


# ---------------------------------------------------------------------------
# 1. Unified Package Import & Strict 6-Model Scope
# ---------------------------------------------------------------------------


class TestUnifiedPackageH30(unittest.TestCase):
    def test_unified_imports_no_collision_and_strict_six_model_scope(self) -> None:
        expected_submodules = (
            "registry",
            "cli_aliases",
            "config_store",
            "tok",
            "chat",
            "serve",
            "install",
            "cli",
        )
        for name in expected_submodules:
            self.assertTrue(hasattr(maya_app, name), f"maya_app missing submodule {name}")
            self.assertIn(name, maya_app.__all__)

        self.assertIs(maya_app.registry, registry)
        self.assertIs(maya_app.cli_aliases, cli_aliases)
        self.assertIs(maya_app.config_store, config_store)
        self.assertIs(maya_app.tok, tok)
        self.assertIs(maya_app.chat, chat)
        self.assertIs(maya_app.serve, serve)
        self.assertIs(maya_app.install, install)
        self.assertIs(maya_app.cli, cli)

        expected_six = ("qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4")
        self.assertEqual(maya_app.IN_SCOPE_MODEL_IDS, expected_six)
        self.assertEqual(set(chat.list_dialects()), set(expected_six))

        reg = maya_app.load_registry(REPO_ROOT / "models")
        self.assertEqual(set(reg.ids()), set(expected_six))
        for oos in ("mm3", "ling", "qwen38", "glm53-744b", "ik2-small"):
            with self.assertRaises(maya_app.OutOfScopeModelError):
                reg.get(oos)


# ---------------------------------------------------------------------------
# 2. Unified CLI (--probe, --plan, --engine core|legacy, bundle & setup --from)
# ---------------------------------------------------------------------------


class TestUnifiedCliH30(unittest.TestCase):
    def test_probe_and_plan_cli_json(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(["--probe"], repo_root=REPO_ROOT)
        self.assertEqual(rc, 0)
        probe = json.loads(buf.getvalue())
        self.assertEqual(probe["engine"], "maya-core")
        self.assertEqual(probe["in_scope_models"], list(registry.IN_SCOPE_MODEL_IDS))
        self.assertTrue(probe["web_ui_available"])
        self.assertEqual(set(probe["manifests_loaded"]), set(registry.IN_SCOPE_MODEL_IDS))

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(
                [
                    "--plan",
                    "--qwen4moe-quant",
                    "maya-s",
                    "--context",
                    "32768",
                    "--backend",
                    "intel",
                    "--port",
                    "8091",
                ],
                repo_root=REPO_ROOT,
            )
        self.assertEqual(rc, 0)
        plan = json.loads(buf.getvalue())
        self.assertEqual(plan["target"], "maya_app")
        self.assertEqual(plan["options"]["model"], "qwen4moe")
        self.assertEqual(plan["options"]["quant"], "maya-s")
        self.assertEqual(plan["options"]["ctx_max"], "32768")
        self.assertEqual(plan["options"]["backend"], "sycl")
        self.assertEqual(plan["server"]["port"], 8091)
        self.assertEqual(plan["model_manifest"]["id"], "qwen4moe")

    def test_legacy_delegation_and_strict_scope(self) -> None:
        recorded: List[List[str]] = []

        def fake_runner(cmd: Sequence[str]) -> int:
            recorded.append(list(cmd))
            return 0

        # --engine legacy delegates cleanly to maya.py (stripping --engine legacy)
        rc = cli.main(
            ["--engine", "legacy", "--model", "qwen4moe", "--port", "8085"],
            repo_root=REPO_ROOT,
            legacy_runner=fake_runner,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(len(recorded), 1)
        self.assertTrue(recorded[0][1].endswith("maya.py"))
        self.assertNotIn("legacy", recorded[0])
        self.assertIn("--port", recorded[0])

        # Out-of-scope legacy model rejects explicitly without --engine legacy (P0-01 no silent legacy routing)
        recorded.clear()
        rc = cli.main(
            ["--model", "mm3", "--port", "8086"],
            repo_root=REPO_ROOT,
            legacy_runner=fake_runner,
        )
        self.assertEqual(rc, 2)
        self.assertEqual(recorded, [])

        # Explicit --engine legacy routes out-of-scope model to legacy runner cleanly
        rc = cli.main(
            ["--engine", "legacy", "--model", "mm3", "--port", "8086"],
            repo_root=REPO_ROOT,
            legacy_runner=fake_runner,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(len(recorded), 1)
        self.assertIn("mm3", recorded[0])

        # With --strict-scope, out-of-scope model fails loudly instead of delegating
        recorded.clear()
        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            rc = cli.main(
                ["--strict-scope", "--model", "mm3"],
                repo_root=REPO_ROOT,
                legacy_runner=fake_runner,
            )
        self.assertEqual(rc, 2)
        self.assertEqual(recorded, [])
        self.assertIn("OUT OF SCOPE", err_buf.getvalue())

    def test_cli_bundle_and_setup_from_zip_roundtrip(self) -> None:
        priv_bytes, pub_bytes = install.generate_ed25519_keypair()
        pub_hex = pub_bytes.hex()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            artifacts_dir = tmp_path / "artifacts"
            artifacts_dir.mkdir()

            core_zip_bytes = _make_zip_bytes(
                {
                    "core_manifest.json": json.dumps(
                        {
                            "schema": 1,
                            "version": "1.0.0",
                            "abi": {"major": 1, "minor": 0},
                            "entrypoint": "bin/maya-core",
                        }
                    ).encode("utf-8"),
                    "bin/maya-core": b"#!/bin/sh\necho maya-core 1.0.0\n",
                }
            )
            core_zip_path = artifacts_dir / "maya-core-1.0.0.zip"
            core_zip_path.write_bytes(core_zip_bytes)
            core_sha = install.sha256_bytes(core_zip_bytes)

            mod_zip_bytes = _make_zip_bytes(
                {
                    "manifest.json": json.dumps(
                        {
                            "schema": 1,
                            "id": "qwen4moe",
                            "display_name": "Qwen4 MoE",
                            "version": "1.0.0",
                            "module_abi": {"major": 1, "minor": 0},
                            "formats": ["gguf"],
                            "gguf_architecture": ["qwen4exp"],
                            "library": "maya-model-qwen4moe.so",
                        }
                    ).encode("utf-8"),
                    "maya-model-qwen4moe.so": b"ELF-stub-qwen4moe",
                }
            )
            mod_zip_path = artifacts_dir / "maya-model-qwen4moe-1.0.0.zip"
            mod_zip_path.write_bytes(mod_zip_bytes)
            mod_sha = install.sha256_bytes(mod_zip_bytes)

            index_obj = {
                "schema": 1,
                "repo": "mw00/MayaEngine",
                "repo_id": 1407997858,
                "core": {
                    "latest": "1.0.0",
                    "1.0.0": {
                        "url": "https://github.com/mw00/MayaEngine/releases/download/v1.0.0/maya-core-1.0.0.zip",
                        "filename": "maya-core-1.0.0.zip",
                        "sha256": core_sha,
                        "entrypoint": "bin/maya-core",
                    },
                },
                "modules": {
                    "qwen4moe": {
                        "latest": "1.0.0",
                        "1.0.0": {
                            "url": "https://github.com/mw00/MayaEngine/releases/download/v1.0.0/maya-model-qwen4moe-1.0.0.zip",
                            "filename": "maya-model-qwen4moe-1.0.0.zip",
                            "sha256": mod_sha,
                        },
                    }
                },
            }
            signed_index = install.sign_index(index_obj, priv_bytes)
            index_file = tmp_path / "index.json"
            index_file.write_text(json.dumps(signed_index), encoding="utf-8")

            bundle_zip = tmp_path / "offline-bundle.zip"
            out_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf):
                rc = cli.main(
                    [
                        "bundle",
                        "--data-dir",
                        str(tmp_path / "data"),
                        "--out",
                        str(bundle_zip),
                        "--index",
                        str(index_file),
                        "--artifacts-dir",
                        str(artifacts_dir),
                        "--public-key",
                        pub_hex,
                        "--allow-dry-run-index",
                    ],
                    repo_root=REPO_ROOT,
                )
            self.assertEqual(rc, 0)
            self.assertTrue(bundle_zip.is_file())

            data_dir = tmp_path / "data"
            out_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf):
                rc = cli.main(
                    [
                        "setup",
                        "--from",
                        str(bundle_zip),
                        "--allow-dry-run-index",
                        "--no-probe",
                        "--data-dir",
                        str(data_dir),
                        "--public-key",
                        pub_hex,
                    ],
                    repo_root=REPO_ROOT,
                )
            self.assertEqual(rc, 0)
            setup_res = json.loads(out_buf.getvalue())
            self.assertEqual(setup_res["core"]["version"], "1.0.0")
            self.assertEqual(setup_res["modules"][0]["id"], "qwen4moe")
            self.assertTrue((data_dir / "active_release.json").is_file())
            active_ptr = json.loads((data_dir / "active_release.json").read_text(encoding="utf-8"))
            self.assertEqual(active_ptr["version"], "1.0.0")
            self.assertIn("qwen4moe", active_ptr.get("modules", []))


# ---------------------------------------------------------------------------
# 3. Live HTTP/1.1 Keep-Alive + SSE Streaming + Web UI Static Asset Serving
# ---------------------------------------------------------------------------


class TestHttpServerWebUiAndSseH30(unittest.TestCase):
    def test_keep_alive_web_ui_and_all_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "mock_engine.py"
            script.write_text(MOCK_SERVE_ENGINE, encoding="utf-8")

            tok_adapter = serve.SimpleTokenizer(
                vocab={10: "Hello", 11: " Maya", 12: "!"},
                eos_ids=(2,),
            )

            with serve.EngineProcess([sys.executable, "-u", str(script)]) as engine:
                with serve.create_server(
                    engine,
                    host="127.0.0.1",
                    port=0,
                    model_id="qwen4moe",
                    tokenizer=tok_adapter,
                    web_dir=REPO_ROOT / "maya_app" / "web",
                    enable_web_ui=True,
                ) as server:
                    host, port = server.start_background()
                    conn = http.client.HTTPConnection(host, port, timeout=10)
                    try:
                        # 1) Web UI index.html at /
                        conn.request("GET", "/", headers={"Connection": "keep-alive"})
                        r1 = conn.getresponse()
                        body1 = r1.read()
                        self.assertEqual(r1.status, 200)
                        self.assertIn("text/html", r1.getheader("Content-Type", ""))
                        self.assertIn(b"<title>MayaEngine</title>", body1)
                        sock_fd = conn.sock.fileno() if conn.sock is not None else -1

                        # 2) Web UI static JS & CSS on SAME keep-alive socket
                        conn.request("GET", "/web/app.js", headers={"Connection": "keep-alive"})
                        r2 = conn.getresponse()
                        body2 = r2.read()
                        self.assertEqual(r2.status, 200)
                        self.assertIn("text/javascript", r2.getheader("Content-Type", ""))
                        self.assertGreater(len(body2), 100)
                        self.assertEqual(conn.sock.fileno(), sock_fd)

                        conn.request("GET", "/web/tokens.css", headers={"Connection": "keep-alive"})
                        r_css = conn.getresponse()
                        body_css = r_css.read()
                        self.assertEqual(r_css.status, 200)
                        self.assertIn("text/css", r_css.getheader("Content-Type", ""))
                        self.assertGreater(len(body_css), 100)

                        # 3) Path traversal rejected (404)
                        conn.request("GET", "/web/../server.py", headers={"Connection": "keep-alive"})
                        r_trav = conn.getresponse()
                        r_trav.read()
                        self.assertEqual(r_trav.status, 404)

                        # 4) /health, /v1/models, /settings, /metrics
                        conn.request("GET", "/health")
                        r_health = conn.getresponse()
                        health_data = json.loads(r_health.read().decode("utf-8"))
                        self.assertEqual(r_health.status, 200)
                        self.assertTrue(health_data["running"])
                        self.assertNotIn("model", health_data)

                        conn.request("GET", "/v1/models")
                        r_models = conn.getresponse()
                        models_data = json.loads(r_models.read().decode("utf-8"))
                        self.assertEqual(r_models.status, 200)
                        self.assertEqual(models_data["data"][0]["id"], "qwen4moe")

                        # Mint local session for protected control reads (/settings)
                        conn.request(
                            "POST",
                            "/api/session",
                            body=b"{}",
                            headers={"Content-Type": "application/json", "X-Maya-Requested-With": "MayaUI"},
                        )
                        r_sess = conn.getresponse()
                        sess_doc = json.loads(r_sess.read().decode("utf-8"))
                        sess_tok = sess_doc["session_token"]
                        csrf_tok = sess_doc["csrf_token"]
                        self.assertEqual(r_sess.status, 200)

                        conn.request(
                            "GET",
                            "/settings",
                            headers={"X-Maya-Session": sess_tok, "X-Maya-CSRF": csrf_tok, "X-Maya-Requested-With": "MayaUI"},
                        )
                        r_set = conn.getresponse()
                        set_data = json.loads(r_set.read().decode("utf-8"))
                        self.assertEqual(r_set.status, 200)
                        self.assertTrue(set_data["web_ui"])

                        # 5) POST /apply-template
                        tpl_req = json.dumps({"messages": [{"role": "user", "content": "hi"}]})
                        conn.request(
                            "POST",
                            "/apply-template",
                            body=tpl_req,
                            headers={"Content-Type": "application/json"},
                        )
                        r_tpl = conn.getresponse()
                        tpl_data = json.loads(r_tpl.read().decode("utf-8"))
                        self.assertEqual(r_tpl.status, 200)
                        self.assertIn("<|im_start|>user\nhi<|im_end|>", tpl_data["prompt"])

                        # 6) POST /v1/chat/completions (non-streaming)
                        oai_req = json.dumps(
                            {
                                "model": "qwen4moe",
                                "messages": [{"role": "user", "content": "hi"}],
                                "max_tokens": 16,
                                "stream": False,
                            }
                        )
                        conn.request(
                            "POST",
                            "/v1/chat/completions",
                            body=oai_req,
                            headers={"Content-Type": "application/json"},
                        )
                        r_oai = conn.getresponse()
                        oai_data = json.loads(r_oai.read().decode("utf-8"))
                        self.assertEqual(r_oai.status, 200)
                        self.assertEqual(oai_data["choices"][0]["message"]["content"], "Hello Maya!")
                        self.assertEqual(oai_data["choices"][0]["finish_reason"], "stop")

                        # 7) POST /v1/chat/completions (chunked SSE streaming)
                        oai_sse_req = json.dumps(
                            {
                                "model": "qwen4moe",
                                "messages": [{"role": "user", "content": "hi"}],
                                "max_tokens": 16,
                                "stream": True,
                            }
                        )
                        conn.request(
                            "POST",
                            "/v1/chat/completions",
                            body=oai_sse_req,
                            headers={"Content-Type": "application/json"},
                        )
                        r_oai_sse = conn.getresponse()
                        raw_oai_sse = r_oai_sse.read()
                        self.assertEqual(r_oai_sse.status, 200)
                        self.assertEqual(r_oai_sse.getheader("Transfer-Encoding"), "chunked")
                        sse_events = _parse_sse_events(raw_oai_sse)
                        self.assertEqual(sse_events[-1][1], "[DONE]")
                        joined = "".join(
                            json.loads(data)["choices"][0]["delta"].get("content", "")
                            for _, data in sse_events[:-1]
                            if json.loads(data).get("choices")
                        )
                        self.assertEqual(joined, "Hello Maya!")

                        # 8) POST /v1/messages (Anthropic SSE streaming on SAME keep-alive connection)
                        anth_req = json.dumps(
                            {
                                "model": "qwen4moe",
                                "max_tokens": 16,
                                "stream": True,
                                "messages": [{"role": "user", "content": "hi"}],
                            }
                        )
                        conn.request(
                            "POST",
                            "/v1/messages",
                            body=anth_req,
                            headers={"Content-Type": "application/json"},
                        )
                        r_anth = conn.getresponse()
                        raw_anth = r_anth.read()
                        self.assertEqual(r_anth.status, 200)
                        self.assertEqual(r_anth.getheader("Transfer-Encoding"), "chunked")
                        anth_events = _parse_sse_events(raw_anth)
                        ev_names = [name for name, _ in anth_events]
                        self.assertIn("message_start", ev_names)
                        self.assertIn("content_block_delta", ev_names)
                        self.assertIn("message_stop", ev_names)
                        anth_text = "".join(
                            json.loads(data)["delta"].get("text", "")
                            for name, data in anth_events
                            if name == "content_block_delta"
                        )
                        self.assertEqual(anth_text, "Hello Maya!")
                        # Verify keep-alive socket stayed open across the entire sequence!
                        self.assertEqual(conn.sock.fileno(), sock_fd)
                    finally:
                        conn.close()

    def test_api_key_auth_protects_api_but_allows_web_and_health(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "mock_engine.py"
            script.write_text(MOCK_SERVE_ENGINE, encoding="utf-8")

            with serve.EngineProcess([sys.executable, "-u", str(script)]) as engine:
                with serve.create_server(
                    engine,
                    host="127.0.0.1",
                    port=0,
                    model_id="qwen4moe",
                    web_dir=REPO_ROOT / "maya_app" / "web",
                    api_key="secret-token-h30",
                ) as server:
                    host, port = server.start_background()
                    conn = http.client.HTTPConnection(host, port, timeout=10)
                    try:
                        conn.request("GET", "/health")
                        r = conn.getresponse()
                        r.read()
                        self.assertEqual(r.status, 200)

                        conn.request("GET", "/")
                        r = conn.getresponse()
                        r.read()
                        self.assertEqual(r.status, 200)

                        conn.request("GET", "/v1/models")
                        r = conn.getresponse()
                        r.read()
                        self.assertEqual(r.status, 401)

                        conn.request("GET", "/v1/models", headers={"Authorization": "Bearer secret-token-h30"})
                        r = conn.getresponse()
                        r.read()
                        self.assertEqual(r.status, 200)
                    finally:
                        conn.close()


# ---------------------------------------------------------------------------
# 4. Real maya-core Subprocess + LegacyEngineAdapter Integration
# ---------------------------------------------------------------------------


class TestRealMayaCoreAndLegacyAdapterH30(unittest.TestCase):
    @unittest.skipUnless(
        REAL_MAYA_CORE_BIN.is_file() and os.access(REAL_MAYA_CORE_BIN, os.X_OK),
        f"real maya-core binary not found at {REAL_MAYA_CORE_BIN}",
    )
    def test_real_maya_core_help_and_live_http_roundtrip(self) -> None:
        # 1) Verify --help exits cleanly
        proc = subprocess.run(
            [str(REAL_MAYA_CORE_BIN), "--help"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("maya-core", proc.stdout + proc.stderr)

        if not REAL_TINY_GGUF.is_file():
            self.skipTest(f"tiny test GGUF not found at {REAL_TINY_GGUF}")

        # 2) Drive real maya-core --serve --backend cpu on bench/qwen4moe/q4tiny-full.gguf
        #    using real maya_app.tok.from_gguf() + TokAdapter!
        cmd = [
            str(REAL_MAYA_CORE_BIN),
            "--serve",
            *shlex.split(os.environ.get("MAYA_TEST_ARGS") or "--backend cpu"),
            "--model",
            str(REAL_TINY_GGUF),
        ]
        real_gguf_tok = tok.from_gguf(REAL_TINY_GGUF)
        tok_adapter = serve.TokAdapter(real_gguf_tok, eos_ids=(556, 558), think_end_id=None)
        with serve.EngineProcess(cmd, auto_serve_flag=False, ready_timeout=30.0) as engine:
            self.assertIsNotNone(engine.handshake)
            assert engine.handshake is not None
            self.assertGreater(engine.handshake.max_context, 0)
            self.assertTrue(engine.handshake.can_stop)
            self.assertEqual(engine.info.get("engine_kind"), "qwen4moe")
            self.assertEqual(engine.info.get("arch"), "qwen4exp")

            with serve.create_server(
                engine,
                host="127.0.0.1",
                port=0,
                model_id="qwen4moe",
                tokenizer=tok_adapter,
                enable_loop_guard=False,
                web_dir=REPO_ROOT / "maya_app" / "web",
            ) as server:
                host, port = server.start_background()
                conn = http.client.HTTPConnection(host, port, timeout=30)
                try:
                    # /health against live maya-core
                    conn.request("GET", "/health")
                    r = conn.getresponse()
                    health = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(r.status, 200)
                    self.assertTrue(health["running"])
                    self.assertNotIn("info", health)  # Public health never exposes model metadata.

                    # OpenAI non-streaming generation driven by real maya-core
                    req_body = json.dumps(
                        {
                            "model": "qwen4moe",
                            "messages": [{"role": "user", "content": "hello"}],
                            "max_tokens": 4,
                            "temperature": 0.0,
                            "stream": False,
                        }
                    )
                    conn.request(
                        "POST",
                        "/v1/chat/completions",
                        body=req_body,
                        headers={"Content-Type": "application/json"},
                    )
                    r = conn.getresponse()
                    raw_body = r.read().decode("utf-8")
                    self.assertEqual(r.status, 200, raw_body)
                    data = json.loads(raw_body)
                    self.assertGreaterEqual(data["usage"]["completion_tokens"], 1)
                    self.assertTrue(len(data["choices"][0]["message"]["content"]) > 0)

                    # OpenAI SSE streaming driven by real maya-core
                    sse_req = json.dumps(
                        {
                            "model": "qwen4moe",
                            "messages": [{"role": "user", "content": "hello"}],
                            "max_tokens": 3,
                            "temperature": 0.0,
                            "stream": True,
                        }
                    )
                    conn.request(
                        "POST",
                        "/v1/chat/completions",
                        body=sse_req,
                        headers={"Content-Type": "application/json"},
                    )
                    r = conn.getresponse()
                    raw = r.read()
                    self.assertEqual(r.status, 200)
                    events = _parse_sse_events(raw)
                    self.assertEqual(events[-1][1], "[DONE]")
                    self.assertGreaterEqual(len(events), 3)

                    # Anthropic SSE streaming driven by real maya-core
                    anth_req = json.dumps(
                        {
                            "model": "qwen4moe",
                            "max_tokens": 3,
                            "temperature": 0.0,
                            "stream": True,
                            "messages": [{"role": "user", "content": "hello"}],
                        }
                    )
                    conn.request(
                        "POST",
                        "/v1/messages",
                        body=anth_req,
                        headers={"Content-Type": "application/json"},
                    )
                    r = conn.getresponse()
                    raw_anth = r.read()
                    self.assertEqual(r.status, 200)
                    anth_events = _parse_sse_events(raw_anth)
                    anth_names = [n for n, _ in anth_events]
                    self.assertIn("message_start", anth_names)
                    self.assertIn("message_stop", anth_names)
                finally:
                    conn.close()

    def test_legacy_engine_adapter_flag_translation_and_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "maya-ling-fake.py"
            script.write_text(MOCK_LEGACY_LING_ENGINE, encoding="utf-8")

            with serve.LegacyEngineAdapter(
                [sys.executable, "-u", str(script), "--max-context", "2048"],
                legacy_kind="ling",
            ) as engine:
                self.assertEqual(engine.info.get("engine_kind"), "ling")
                self.assertEqual(engine.info.get("has_ctx"), 1)
                self.assertEqual(engine.info.get("has_max_context"), 0)
                self.assertFalse(engine.can_stop)

                handle = engine.generate(serve.GenerationRequest(prompt_ids=[1, 2], max_new=4))
                toks = [ev.token_id for ev in handle.iter_events(timeout=5.0) if ev.kind == "tok"]
                self.assertEqual(toks, [10])


# ---------------------------------------------------------------------------
# 5. Shell Launcher Syntax & Routing (maya.sh, setup.sh, START-MAYA.bat)
# ---------------------------------------------------------------------------


class TestShellLaunchersH30(unittest.TestCase):
    def test_bash_and_sh_syntax_checks(self) -> None:
        for shell in ("bash", "sh"):
            if shutil.which(shell) is None:
                continue
            proc = subprocess.run(
                [shell, "-n", str(REPO_ROOT / "maya.sh"), str(REPO_ROOT / "setup.sh")],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"{shell} -n failed: {proc.stderr}")

    def test_live_maya_sh_and_setup_sh_routing(self) -> None:
        # 1) MAYA_APP=1 ./maya.sh --probe invokes python -m maya_app
        env = os.environ.copy()
        env["MAYA_APP"] = "1"
        proc = subprocess.run(
            ["sh", str(REPO_ROOT / "maya.sh"), "--probe"],
            capture_output=True,
            text=True,
            env=env,
            timeout=20,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        probe = json.loads(proc.stdout)
        self.assertEqual(probe["engine"], "maya-core")
        self.assertEqual(probe["in_scope_models"], list(registry.IN_SCOPE_MODEL_IDS))

        # 2) ./maya.sh --engine core --plan invokes maya_app even with MAYA_APP=0
        env["MAYA_APP"] = "0"
        proc = subprocess.run(
            ["sh", str(REPO_ROOT / "maya.sh"), "--engine", "core", "--plan", "--model", "ds4"],
            capture_output=True,
            text=True,
            env=env,
            timeout=20,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        plan = json.loads(proc.stdout)
        self.assertEqual(plan["target"], "maya_app")
        self.assertEqual(plan["options"]["model"], "ds4")
        proc = subprocess.run(
            ["sh", str(REPO_ROOT / "maya.sh"), "--engine=core", "--version"],
            capture_output=True, text=True, env=env, timeout=20, check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        version = (REPO_ROOT / "VERSION").read_text(encoding="utf-8").strip()
        self.assertIn(f"MayaEngine {version}", proc.stdout)

    def test_isolated_launcher_routing_matrix(self) -> None:
        """Exercise real shell routing without loading or installing a model."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("maya.sh", "setup.sh", "maya.py"):
                shutil.copy2(REPO_ROOT / name, root / name)
            # A source directory named maya-core must never be mistaken for an executable.
            (root / "maya-core").mkdir()
            app = root / "maya_app"
            app.mkdir()
            (app / "__init__.py").touch()
            (app / "cli.py").write_text(
                "import json\nSUBCOMMANDS = {'setup', 'launch'}\n"
                "def main(argv, **kwargs):\n    print(json.dumps(argv))\n    return 0\n",
                encoding="utf-8",
            )
            (app / "legacy_upgrade.py").write_text(
                "def should_handoff_from_maya_py(argv, env): return True\n"
                "def run_maya_py_handoff(*a, **kw): raise AssertionError('unexpected upgrade')\n",
                encoding="utf-8",
            )

            def run(script, args, setting="", expected=0):
                p = subprocess.run(
                    ["sh", str(root / script), *args], capture_output=True, text=True,
                    env={**os.environ, "MAYA_APP": setting}, timeout=15,
                )
                self.assertEqual(p.returncode, expected, p.stderr)
                if expected:
                    self.assertIn("v1.2.48", p.stderr)
                    self.assertIn("docs/LEGACY_MODELS.md", p.stderr)
                    return
                return json.loads(p.stdout)

            self.assertEqual(run("maya.sh", []), [])
            self.assertEqual(run("maya.sh", ["--help"], "1"), ["--help"])
            self.assertEqual(run("maya.sh", ["--engine=core"], "0"), [])
            self.assertEqual(run("maya.sh", ["--engine", "core", "--version"], "0"), ["--version"])
            self.assertEqual(run("maya.sh", ["launch", "--", "--engine=legacy"]), ["launch", "--", "--engine=legacy"])
            for args in (["--engine", "legacy"], ["--engine=legacy"]):
                run("maya.sh", args, "1", 2)
            run("maya.sh", [], "0", 2)
            for args in (["--from", "my bundle.zip"], ["--from=my bundle.zip"]):
                self.assertEqual(run("setup.sh", args), ["setup", *args])
            self.assertEqual(run("setup.sh", ["setup", "--yes"]), ["setup", "--yes"])

    def test_start_maya_bat_crlf_and_routing_markers(self) -> None:
        raw = (REPO_ROOT / "START-MAYA.bat").read_bytes()
        self.assertIn(b"\r\n", raw)
        self.assertIn(b"-X utf8 maya.py %*", raw)
        self.assertIn(b"exit /b %RC%", raw)
        self.assertNotIn(b"maya-core.exe", raw)


# ---------------------------------------------------------------------------
# 6. #2245 Ctrl-C Download Cancel & Worker Thread / .part Stream Reap
# ---------------------------------------------------------------------------


class TestDownloaderCtrlCReap2245(unittest.TestCase):
    def _start_slow_server(
        self,
        payload: bytes,
        *,
        stall_event: threading.Event,
        first_chunk_bytes: int = 1024,
    ) -> Tuple[ThreadingHTTPServer, threading.Thread, str, threading.Event]:
        first_sent = threading.Event()

        class _SlowHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:
                range_hdr = self.headers.get("Range")
                start = 0
                if range_hdr and range_hdr.startswith("bytes="):
                    start = int(range_hdr[6:].split("-")[0])
                body = payload[start:]
                status = 206 if start > 0 else 200
                self.send_response(status)
                self.send_header("Content-Type", "application/octet-stream")
                if status == 206:
                    self.send_header("Content-Range", f"bytes {start}-{len(payload) - 1}/{len(payload)}")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    head = body[:first_chunk_bytes]
                    if head:
                        self.wfile.write(head)
                        self.wfile.flush()
                    first_sent.set()
                    if not stall_event.is_set():
                        # Wait until test unblocks or client closes socket on Ctrl-C
                        stall_event.wait(timeout=10.0)
                    tail = body[first_chunk_bytes:]
                    if tail:
                        self.wfile.write(tail)
                        self.wfile.flush()
                except OSError:
                    pass
                self.close_connection = True

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _SlowHandler)
        srv.daemon_threads = True
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t.start()
        host, port = srv.server_address
        return srv, t, f"http://{host}:{port}", first_sent

    def test_2245_cancel_event_reaps_workers_closes_streams_and_resumes(self) -> None:
        payload = bytes(((i * 37 + 13) & 0xFF) for i in range(16384))
        expected_sha = install.sha256_bytes(payload)
        stall_event = threading.Event()
        srv, srv_thread, base_url, first_sent = self._start_slow_server(
            payload,
            stall_event=stall_event,
            first_chunk_bytes=2048,
        )
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                ctrl = install.DownloadCancelController()
                tasks = [
                    install.DownloadTask(
                        urls=f"{base_url}/shard-{i}.bin",
                        dest_path=tmp_path / f"shard-{i}.bin",
                        expected_sha256=expected_sha,
                    )
                    for i in range(3)
                ]
                cfg = install.DownloadConfig(chunk_size=1024, timeout=10.0, max_retries=2)

                def _trigger_cancel() -> None:
                    first_sent.wait(timeout=5.0)
                    time.sleep(0.05)
                    ctrl.cancel()

                canceller = threading.Thread(target=_trigger_cancel, daemon=True)
                canceller.start()

                t0 = time.monotonic()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", ResourceWarning)
                    with self.assertRaises(install.DownloadCancelledError):
                        install.download_many(tasks, max_workers=3, config=cfg, controller=ctrl)
                    gc.collect()
                elapsed = time.monotonic() - t0
                canceller.join(timeout=2.0)

                # Must abort promptly (well under the 10s server stall timeout)
                self.assertLess(elapsed, 4.0)
                self.assertEqual(ctrl.active_count(), 0)
                # All worker threads must be deterministically reaped
                leaked_workers = [
                    th for th in threading.enumerate() if th.name.startswith("maya-download-worker-") and th.is_alive()
                ]
                self.assertEqual(leaked_workers, [])
                # Zero ResourceWarnings (no leaked sockets or .part file handles)
                res_warns = [w for w in caught if issubclass(w.category, ResourceWarning)]
                self.assertEqual(res_warns, [])

                # Unblock server and verify resumable .part completes cleanly with Range resume
                stall_event.set()
                resumed = install.download_file(
                    f"{base_url}/shard-0.bin",
                    tmp_path / "shard-0.bin",
                    expected_sha,
                    config=cfg,
                )
                self.assertEqual(resumed.sha256, expected_sha)
                self.assertEqual(resumed.dest_path.read_bytes(), payload)
        finally:
            stall_event.set()
            srv.shutdown()
            srv.server_close()
            srv_thread.join(timeout=2.0)

    def test_2245_keyboard_interrupt_reaps_part_and_optional_cleanup(self) -> None:
        payload = bytes(((i * 29 + 5) & 0xFF) for i in range(8192))
        expected_sha = install.sha256_bytes(payload)
        stall_event = threading.Event()
        stall_event.set()
        srv, srv_thread, base_url, _ = self._start_slow_server(
            payload,
            stall_event=stall_event,
            first_chunk_bytes=1024,
        )
        try:
            with tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp) / "model.gguf"
                part = Path(tmp) / "model.gguf.part"
                cfg = install.DownloadConfig(
                    chunk_size=1024,
                    timeout=5.0,
                    max_retries=2,
                    cleanup_part_on_cancel=True,
                )
                ctrl = install.DownloadCancelController()

                def _ctrl_c_progress(_done: int, _total: Optional[int]) -> None:
                    raise KeyboardInterrupt("simulated Ctrl-C")

                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", ResourceWarning)
                    with self.assertRaises(KeyboardInterrupt):
                        install.download_file(
                            f"{base_url}/model.gguf",
                            dest,
                            expected_sha,
                            config=cfg,
                            progress_callback=_ctrl_c_progress,
                            controller=ctrl,
                        )
                    gc.collect()

                self.assertTrue(ctrl.is_cancelled)
                self.assertEqual(ctrl.active_count(), 0)
                self.assertFalse(dest.exists())
                self.assertFalse(part.exists())
                res_warns = [w for w in caught if issubclass(w.category, ResourceWarning)]
                self.assertEqual(res_warns, [])
        finally:
            srv.shutdown()
            srv.server_close()
            srv_thread.join(timeout=2.0)

    def test_2245_backoff_sleep_wakes_immediately_on_cancel(self) -> None:
        cancel_ev = threading.Event()

        def _cancel_soon() -> None:
            time.sleep(0.05)
            cancel_ev.set()

        t = threading.Thread(target=_cancel_soon, daemon=True)
        t.start()
        t0 = time.monotonic()
        with self.assertRaises(install.DownloadCancelledError):
            install.downloader._interruptible_sleep(30.0, sleep_fn=time.sleep, cancel_event=cancel_ev)
        elapsed = time.monotonic() - t0
        t.join(timeout=2.0)
        self.assertLess(elapsed, 2.0)


if __name__ == "__main__":
    unittest.main()
