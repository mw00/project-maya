#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit and integration tests for v2.0.0 Phase 2 (2b launch, installers, P0/P1/P2 fixes)."""

from __future__ import annotations

import io
import json
import os
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT, REPO_ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from maya_app import launch, paths, runtime_parity  # noqa: E402
from maya_app.install import (  # noqa: E402
    BundleError,
    DownloadConfig,
    DownloadError,
    HashMismatchError,
    InstallIndexError,
    InstallManager,
    ModuleCheckError,
    RollbackError,
    SignatureError,
    bootstrap,
    catalog,
    crypto,
    gui,
    release_index as ri,
    repo_identity as rid,
    verify_sha256_any,
)
from tools import maya_core_release_pack as rp  # noqa: E402

VERSION = (REPO_ROOT / "VERSION").read_text(encoding="utf-8").strip()


def _make_probe_executable(path: Path, *, packs: Sequence[str] = ("cpu",)) -> Path:
    """Create a cross-platform mock native binary that responds to ``--packs``."""
    lines = "\n".join(packs) + "\n"
    if os.name == "nt":
        py_script = path.with_suffix(".py")
        py_script.write_text(
            "import sys\n"
            "if '--packs' in sys.argv or '--backends' in sys.argv:\n"
            f"    sys.stdout.write({lines!r})\n"
            "    sys.exit(0)\n"
            "sys.exit(2)\n",
            encoding="utf-8",
        )
        cmd_path = path.with_suffix(".cmd")
        cmd_path.write_text(
            f'@echo off\r\nchcp 65001 >nul 2>nul\r\n"{sys.executable}" "%~dp0{py_script.name}" %*\r\n',
            encoding="utf-8",
        )
        return cmd_path
    path.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "if '--packs' in sys.argv or '--backends' in sys.argv:\n"
        f"    sys.stdout.write({lines!r})\n"
        "    sys.exit(0)\n"
        "sys.exit(2)\n",
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


def _make_fake_native_header(platform_id: str) -> bytes:
    if platform_id.startswith("windows-"):
        return b"MZ" + b"\x90" * 126
    if platform_id.startswith("macos-"):
        return b"\xcf\xfa\xed\xfe" + b"\x00" * 124
    return b"\x7fELF" + b"\x02\x01\x01\x00" + b"\x00" * 120


_V1_REPO_NAME = "project-" + "maya"
_V1_SLUG = "mw00/" + _V1_REPO_NAME
_PRIVATE_SLUG = "mw00/Private-Dev"


class TestRepoIdentityAndRedirectPolicyP007(unittest.TestCase):
    def test_repo_id_1407997858_binds_both_official_aliases_and_rejects_dev(self) -> None:
        self.assertEqual(rid.PUBLIC_REPO_ID, 1407997858)
        self.assertEqual(rid.OFFICIAL_REPO_SLUGS, ("mw00/MayaEngine", _V1_SLUG))
        self.assertEqual(rid.canonical_official_slug("MW00/" + _V1_REPO_NAME), _V1_SLUG)
        self.assertEqual(rid.canonical_official_slug("mw00/mayaengine"), "mw00/MayaEngine")
        self.assertTrue(rid.are_equivalent_official_slugs(_V1_SLUG, "mw00/MayaEngine"))

        for bad in (
            _PRIVATE_SLUG,
            "example-org/private-dev",
            _PRIVATE_SLUG.lower(),
            "attacker/MayaEngine",
            "evil/" + _V1_REPO_NAME,
        ):
            with self.subTest(bad=bad):
                self.assertFalse(rid.is_official_slug(bad))
                with self.assertRaises(rid.RepoIdentityError):
                    rid.require_official_slug(bad)

    def test_verify_official_repo_payload(self) -> None:
        ok = rid.verify_official_repo_payload(
            {"id": 1407997858, "full_name": "mw00/MayaEngine", "owner": {"login": "mw00"}, "private": False}
        )
        self.assertEqual(ok["repo_id"], 1407997858)
        self.assertEqual(ok["canonical_repo"], "mw00/MayaEngine")

        # Wrong ID, private repo, or wrong owner must fail closed.
        for bad_payload in (
            {"id": 999999, "full_name": "mw00/MayaEngine", "owner": {"login": "mw00"}},
            {"id": 1407997858, "full_name": "mw00/MayaEngine", "owner": {"login": "mw00"}, "private": True},
            {"id": 1407997858, "full_name": _PRIVATE_SLUG, "owner": {"login": "mw00"}},
            {"id": 1407997858, "full_name": "mw00/MayaEngine", "owner": {"login": "attacker"}},
        ):
            with self.assertRaises(rid.RepoIdentityError):
                rid.verify_official_repo_payload(bad_payload)

    def test_signed_index_canonicalises_old_and_new_aliases_and_rejects_dev(self) -> None:
        seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
        new_idx = crypto.sign_index(
            {
                "schema": 2,
                "repo": "mw00/MayaEngine",
                "repo_id": 1407997858,
                "core": {
                    "2.0.0": {
                        "url": "https://github.com/mw00/MayaEngine/releases/download/v2.0.0/core.zip",
                        "sha256": "a" * 64,
                    }
                },
            },
            seed,
            force_pure_python=True,
        )
        # Old installation expecting the old public slug MUST accept validly signed mw00/MayaEngine (same repo ID 1407997858)!
        verified = runtime_parity.verify_github_release_index(
            new_idx,
            public_key=pub,
            expected_repo=_V1_SLUG,
            require_numeric_repo_id=True,
            force_pure_python=True,
        )
        self.assertEqual(verified["verified_repo"], "mw00/MayaEngine")
        self.assertEqual(verified["canonical_repo"], "mw00/MayaEngine")
        self.assertEqual(verified["verified_repo_id"], 1407997858)

        # Private dev repo MUST be rejected even when passed as expected_repo!
        dev_idx = crypto.sign_index(
            {
                "schema": 2,
                "repo": _PRIVATE_SLUG,
                "repo_id": 1407997858,
                "core": {},
            },
            seed,
            force_pure_python=True,
        )
        with self.assertRaises(runtime_parity.RepoVerificationError):
            runtime_parity.verify_github_release_index(
                dev_idx,
                public_key=pub,
                expected_repo=_PRIVATE_SLUG,
                force_pure_python=True,
            )

    def test_official_url_and_cdn_redirect_validation(self) -> None:
        self.assertTrue(
            rid.validate_official_url("https://github.com/mw00/MayaEngine/releases/download/v2.0.0/index.json")
        )
        # A21: CDN hosts are rejected by default and require explicit allow_cdn=True (redirect target only).
        with self.assertRaises(rid.RepoIdentityError):
            rid.validate_official_url("https://objects.githubusercontent.com/github-production-release-asset/foo.zip")
        self.assertTrue(
            rid.validate_official_url(
                "https://objects.githubusercontent.com/github-production-release-asset/foo.zip",
                allow_cdn=True,
            )
        )
        self.assertTrue(rid.validate_official_url("https://api.github.com/repositories/1407997858/releases/latest"))

        for bad_url in (
            "http://github.com/mw00/MayaEngine/releases/download/v2.0.0/index.json",
            f"https://github.com/{_PRIVATE_SLUG}/releases/download/v2.0.0/index.json",
            "https://github.com/example-org/private-dev/releases/download/v2.0.0/index.json",
            "https://github.com/attacker/MayaEngine/releases/download/v2.0.0/index.json",
            "https://user:pass@github.com/mw00/MayaEngine/releases/download/v2.0.0/index.json",
            "https://evil.example.com/maya.zip",
            "https://api.github.com/repositories/999999/releases/latest",
        ):
            with self.subTest(url=bad_url):
                with self.assertRaises(rid.RepoIdentityError):
                    rid.validate_official_url(bad_url)


class TestUnifiedReleaseSchemaAndUnicodeSigningP004(unittest.TestCase):
    def test_unicode_non_ascii_canonical_utf8_signing_matches_across_packager_and_installer(self) -> None:
        from unittest import mock

        seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
        plat = ri.current_platform_id()
        with tempfile.TemporaryDirectory(prefix="maya-p004-utf8-") as td:
            root = Path(td)
            native_hdr = _make_fake_native_header(plat)
            exe_name = "maya-core.exe" if plat.startswith("windows-") else "maya-core"
            lib_ext = ".dll" if plat.startswith("windows-") else ".so"
            engine_bin = root / exe_name
            engine_bin.write_bytes(native_hdr + b"ENGINE_PAYLOAD")
            pack_lib = root / f"maya-backend-sycl{lib_ext}"
            pack_lib.write_bytes(native_hdr + b"SYCL_PACK")
            all_mods = {}
            for mid in rp.IN_SCOPE_MODELS:
                mdir = root / "mods" / mid
                mdir.mkdir(parents=True, exist_ok=True)
                mdoc = json.loads((REPO_ROOT / "models" / mid / "manifest.json").read_text(encoding="utf-8"))
                cspec = next(e for e in ri.PRODUCTION_CATALOGUE_DOC["models"] if e["id"] == mid)
                mdoc.update({
                    "module_version": cspec["module_version"],
                    "formats": list(cspec["formats"]),
                    "gguf_architecture": list(cspec["gguf_architecture"]),
                    "hf_model_types": list(cspec["hf_model_types"]),
                    "build_id": f"{VERSION}-{mid}",
                })
                (mdir / "manifest.json").write_text(json.dumps(mdoc), encoding="utf-8")
                mlib = mdir / f"maya-model-{mid}{lib_ext}"
                mlib.write_bytes(native_hdr + mid.encode("ascii"))
                all_mods[mid] = mdir

            # L1 P0-04: Unpinned fixture mode MUST NOT emit channel="production", dry_run=False, ephemeral_key=False!
            fixture = rp.stage_production_release(
                out_dir=root / "fixture",
                engine_bin=engine_bin,
                version=VERSION,
                platform_id=plat,
                base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{VERSION}",
                signing_seed=seed,
                packs={"sycl": pack_lib},
                modules={"qwen4moe": all_mods["qwen4moe"]},
                repo_root=REPO_ROOT,
                metadata={"release_note": "Fixture"},
                ed25519_backend="pure",
                enforce_pinned_key=False,
                allow_partial_modules=True,
                enforce_version_consistency=False,
            )
            self.assertEqual(fixture.index["channel"], ri.DRY_RUN_CHANNEL)
            self.assertTrue(fixture.index["dry_run"])
            self.assertTrue(fixture.index["ephemeral_key"])
            v_fix_prod = rp.verify_staging_dir(root / "fixture", fixture.public_key_hex, ed25519_backend="pure", production=True)
            self.assertFalse(v_fix_prod.ok, "unpinned fixture MUST fail production verification")

            # Real pinned 6-model production Unicode round-trip with FULL version consistency!
            import subprocess as _sp

            fake_ver_proc = _sp.CompletedProcess([str(engine_bin), "--version"], 0, f"maya-core {VERSION}\n", "")
            with (
                mock.patch.dict(rid.PINNED_RELEASE_PUBLIC_KEYS, {"maya-v2-release-2026": pub.hex()}, clear=False),
                mock.patch("tools.check_version_consistency.subprocess.run", return_value=fake_ver_proc),
            ):
                staged = rp.stage_production_release(
                    out_dir=root / "prod",
                    engine_bin=engine_bin,
                    version=VERSION,
                    platform_id=plat,
                    base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{VERSION}",
                    signing_seed=seed,
                    packs={"sycl": pack_lib},
                    modules=all_mods,
                    repo_root=REPO_ROOT,
                    metadata={"release_note": f"MayaEngine v{VERSION} 日本語 & Português résumé 🚀"},
                    ed25519_backend="pure",
                    enforce_pinned_key=True,
                    enforce_version_consistency=True,
                )
                # Packager verifier AND InstallManager verifier MUST BOTH verify the exact same UTF-8 signature!
                vres = rp.verify_staging_dir(
                    root / "prod",
                    staged.public_key_hex,
                    ed25519_backend="pure",
                    production=True,
                    enforce_pinned_key=True,
                    core_bin=engine_bin,
                    enforce_version_consistency=True,
                )
                self.assertTrue(vres.ok, vres.errors)

                idx_doc = json.loads((root / "prod" / "index.json").read_text(encoding="utf-8"))
                self.assertEqual(idx_doc["metadata"]["release_note"], f"MayaEngine v{VERSION} 日本語 & Português résumé 🚀")
                verified = ri.verify_release_index(
                    idx_doc,
                    public_key=pub,
                    production=True,
                    expected_platform=plat,
                    force_pure_python=True,
                )
                self.assertEqual(verified.verified_repo, "mw00/MayaEngine")
                self.assertEqual(verified.verified_repo_id, 1407997858)

    def test_production_rejects_dry_run_ephemeral_and_placeholder_payloads(self) -> None:
        seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
        plat = ri.current_platform_id()
        with tempfile.TemporaryDirectory(prefix="maya-p004-rej-") as td:
            root = Path(td)
            placeholder = root / "maya-core"
            placeholder.write_bytes(b"MAYA_MODULE_DRYRUN_V1:qwen4moe:1.0.0:1.0\n")
            with self.assertRaises(rp.ReleasePackError):
                rp.stage_production_release(
                    out_dir=root / "out",
                    engine_bin=placeholder,
                    version="2.0.0",
                    platform_id=plat,
                    base_url="https://github.com/mw00/MayaEngine/releases/download/v2.0.0",
                    signing_seed=seed,
                    repo_root=REPO_ROOT,
                )

            # Dry-run signed index MUST be rejected when verified with production=True!
            dry_idx = crypto.sign_index(
                {
                    "schema": 2,
                    "version": "2.0.0",
                    "platform": plat,
                    "module_abi": {"major": 1, "minor": 0},
                    "repo": "mw00/MayaEngine",
                    "repo_id": 1407997858,
                    "channel": "dry-run",
                    "dry_run": True,
                    "core": {"2.0.0": {"url": "https://github.com/mw00/MayaEngine/releases/download/v2.0.0/c.zip", "sha256": "a" * 64}},
                },
                seed,
                key_id="test-key-1",
                force_pure_python=True,
            )
            with self.assertRaises(ri.ReleaseIndexError):
                ri.verify_release_index(dry_idx, public_key=pub, production=True, expected_platform=plat)


class TestSanitizedExportP106AndUtf8P107(unittest.TestCase):
    def test_p106_allowlist_redacts_unprefixed_secret_after_flag_and_env(self) -> None:
        secret_a = "unprefixed_secret_value_alpha_9911"
        secret_b = "unprefixed_secret_value_beta_8822"
        secret_env = "nested_env_secret_gamma_7733"
        payload = {
            "probe": {"platform": "linux-x86_64", "binary": "/opt/maya/maya-core"},
            "plan": {
                "model_id": "qwen4moe",
                "command": ["maya-core", "--api-key", secret_a, f"--token={secret_b}"],
                "canonical_args": ["--api-key", secret_a, "--port", "8080"],
                "env": {
                    "ONEAPI_DEVICE_SELECTOR": "level_zero:0",
                    "MY_PRIVATE_API_KEY": secret_env,
                    "RANDOM_SECRET_VAR": secret_env,
                },
                "custom_args": ["--api-key", secret_a, f"--password={secret_b}"],
            },
        }
        with tempfile.TemporaryDirectory(prefix="maya-p106-") as td:
            out = runtime_parity.export_sanitized_benchmark(payload, Path(td) / "bench.json")
            raw = out.read_text(encoding="utf-8")
            self.assertNotIn(secret_a, raw)
            self.assertNotIn(secret_b, raw)
            self.assertNotIn(secret_env, raw)
            doc = json.loads(raw)
            self.assertEqual(doc["data"]["plan"]["env"], {"ONEAPI_DEVICE_SELECTOR": "level_zero:0"})

    def test_p107_utf8_subprocess_env_overrides_inherited_cp1252_and_handles_none_stdio(self) -> None:
        env = runtime_parity.utf8_subprocess_env(
            base_env={"PYTHONUTF8": "0", "PYTHONIOENCODING": "cp1252"}
        )
        self.assertEqual(env["PYTHONUTF8"], "1")
        self.assertEqual(env["PYTHONIOENCODING"], "utf-8")

        # Safe no-console logging when stdout/stderr are None.
        orig_out, orig_err = sys.stdout, sys.stderr
        with tempfile.TemporaryDirectory(prefix="maya-noconsole-") as td:
            log_file = Path(td) / "espaço 日本語" / "launch.log"
            try:
                sys.stdout = None  # type: ignore[assignment]
                sys.stderr = None  # type: ignore[assignment]
                paths.ensure_safe_utf8_runtime(log_file=log_file)
                print("UTF-8 no-console test: café 日本語")
                paths.append_utf8_log(log_file, "logged line café 日本語")
            finally:
                for stream in (sys.stdout, sys.stderr):
                    if stream is not None and stream not in (orig_out, orig_err):
                        try:
                            stream.close()
                        except Exception:
                            pass
                sys.stdout, sys.stderr = orig_out, orig_err
            self.assertIn("café 日本語", log_file.read_text(encoding="utf-8"))


class TestCatalogBootstrapLaunchAndSingleInstanceP008(unittest.TestCase):
    def test_strict_six_model_catalog_and_retired_v1245_guidance(self) -> None:
        entries = catalog.list_catalog_models()
        self.assertEqual(tuple(e.model_id for e in entries), ("qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4"))
        self.assertEqual(catalog.resolve_catalog_model("qwen4").model_id, "qwen4moe")
        self.assertEqual(catalog.resolve_catalog_model("inkling-2-mini").model_id, "ik2")
        self.assertEqual(catalog.resolve_catalog_model("glm-5.3-flash").model_id, "glm53")

        # Retired models & variants MUST raise RetiredModelError pointing to v1.2.48.
        for bad_call in (
            dict(model_key="mm3"),
            dict(model_key="ling"),
            dict(model_key="qwen38"),
            dict(model_key="glm53-744b"),
            dict(model_key="glm53", architecture="glm-dsa"),
            dict(model_key="ik2-small"),
            dict(model_key="ik2", layers=48, n_embd=4608, num_loops=1),
        ):
            with self.subTest(bad_call=bad_call):
                with self.assertRaises(catalog.RetiredModelError) as ctx:
                    catalog.resolve_catalog_model(**bad_call)
                self.assertIn("v1.2.48", str(ctx.exception))

    def test_p108_multi_revision_shard_digest_verification(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-p108-") as td:
            f = Path(td) / "shard-00001-of-00002.gguf"
            f.write_bytes(b"GGUF-revision-2-bytes")
            sha_rev2 = crypto.sha256_file(f)
            sha_rev1 = "1" * 64
            self.assertEqual(verify_sha256_any(f, [sha_rev1, sha_rev2]), sha_rev2)
            with self.assertRaises(HashMismatchError):
                verify_sha256_any(f, [sha_rev1, "2" * 64])

    def test_launch_busy_port_recovery_and_verified_instance_reuse(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-launch-") as td:
            root = Path(td)
            data_dir = root / "user data café"
            p = paths.resolve_paths(data_dir=data_dir)
            p.ensure_dirs()

            # Stage a cryptographically verified P0-06 active release via InstallManager.
            art_dir = Path(td) / "arts"
            art_dir.mkdir(parents=True, exist_ok=True)
            core_zip = art_dir / "maya-core-2.0.0.zip"
            with zipfile.ZipFile(core_zip, "w") as zf:
                zi = zipfile.ZipInfo("maya-core")
                zi.external_attr = 0o100755 << 16
                zf.writestr(zi, "#!/bin/sh\necho 'packs: cpu'\nexit 0\n".encode("utf-8"))
                zf.writestr("core_manifest.json", json.dumps({"schema": 1, "version": "2.0.0", "entrypoint": "maya-core"}))
            _, pub_k = crypto.generate_ed25519_keypair(force_pure_python=True)
            from maya_app.install import manager
            mgr_stage = manager.InstallManager(p.data_dir, public_key=pub_k)
            mgr_stage._stage_and_activate_release_set(
                rel_ver="2.0.0",
                core_archive=core_zip,
                core_sha=crypto.sha256_file(core_zip),
                core_entrypoint="maya-core",
                pack_archives={},
                mod_archives={},
                source="test",
                probe_binary=True,
            )

            # Bind an unrelated listener on a loopback port to verify busy-port recovery!
            blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            blocker.bind(("127.0.0.1", 0))
            blocker.listen(1)
            busy_port = blocker.getsockname()[1]
            try:
                outcome = launch.run_launch(
                    data_dir=data_dir,
                    host="127.0.0.1",
                    port=busy_port,
                    open_browser=False,
                    headless=True,
                    dry_run=True,
                    probe_binary=True,
                    production=False,
                )
                self.assertTrue(outcome.ok, outcome.error)
                self.assertNotEqual(outcome.port, busy_port)
                self.assertEqual(outcome.version, "2.0.0")
                self.assertEqual(outcome.action, "ready")

                # Strict port mode fails cleanly without disturbing the unrelated listener.
                strict_out = launch.run_launch(
                    data_dir=data_dir,
                    host="127.0.0.1",
                    port=busy_port,
                    strict_port=True,
                    open_browser=False,
                    headless=True,
                    dry_run=True,
                    production=False,
                )
                self.assertFalse(strict_out.ok)
                self.assertIn("already in use", strict_out.error)
            finally:
                blocker.close()

            # Now test single-instance reuse against a live verified Maya /health server!
            token = "tok-verified-1234"

            class _HealthHandler(BaseHTTPRequestHandler):
                def log_message(self, fmt: str, *args: Any) -> None:
                    return

                def do_GET(self) -> None:
                    if self.path.split("?", 1)[0] == "/health":
                        chal = (self.headers.get("X-Maya-Instance-Challenge") or "").strip()
                        active_rel = mgr_stage.get_active_release() or {}
                        rkey = str(active_rel.get("release_key") or "")
                        proof = launch.compute_instance_challenge_proof(
                            token,
                            challenge=chal,
                            pid=os.getpid(),
                            release_key=rkey,
                        )
                        body = json.dumps(
                            {
                                "status": "ok",
                                "service": "maya",
                                "engine": "maya-core",
                                "ui_ready": True,
                                "model_loaded": True,
                                "loaded": True,
                                "release_key": rkey,
                                "instance_pid": os.getpid(),
                                "instance_token": token,
                                "instance_proof": proof,
                            }
                        ).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                    self.send_response(404)
                    self.end_headers()

            srv = ThreadingHTTPServer(("127.0.0.1", 0), _HealthHandler)
            live_port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            opened_urls: List[str] = []
            try:
                active_rel = mgr_stage.get_active_release() or {}
                (p.instance_state_file).write_text(
                    json.dumps(
                        {
                            "schema": 1,
                            "pid": os.getpid(),
                            "host": "127.0.0.1",
                            "port": live_port,
                            "url": f"http://127.0.0.1:{live_port}",
                            "version": "2.0.0",
                            "release_key": str(active_rel.get("release_key") or ""),
                            "instance_token": token,
                        }
                    ),
                    encoding="utf-8",
                )
                reused = launch.run_launch(
                    data_dir=data_dir,
                    host="127.0.0.1",
                    port=live_port,
                    open_browser=True,
                    headless=True,
                    dry_run=False,
                    production=False,
                    browser_opener=lambda u: opened_urls.append(u),
                )
                self.assertTrue(reused.ok)
                self.assertTrue(reused.reused_existing)
                self.assertEqual(reused.action, "reused")
                self.assertEqual(opened_urls, [f"http://127.0.0.1:{live_port}"])
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=5.0)

    def test_gui_theme_has_dark_violet_and_zero_green(self) -> None:
        self.assertEqual(gui.THEME["bg"], "#0D0B14")
        self.assertEqual(gui.THEME["accent"], "#7C3AED")
        for key, color in gui.THEME.items():
            # Verify no green hex palette entries exist (R, G, B where G dominates both R and B).
            r = int(color[1:3], 16)
            g = int(color[3:5], 16)
            b = int(color[5:7], 16)
            self.assertFalse(g > r + 20 and g > b + 20, f"green-dominant theme color {key}={color}")


class TestWrapperP001AndP107(unittest.TestCase):
    def test_maya_sh_rejects_maya_core_directory_as_executable(self) -> None:
        text = (REPO_ROOT / "maya.sh").read_text(encoding="utf-8")
        self.assertNotIn("has_maya_core_bin", text)
        self.assertIn('exec "$python" -X utf8 maya.py "$@"', text)
        self.assertIn("export PYTHONUTF8=1", text)
        self.assertIn("export PYTHONIOENCODING=utf-8", text)

    def test_start_maya_bat_groups_goto_eof_sets_utf8_and_handles_both_from_forms(self) -> None:
        text = (REPO_ROOT / "START-MAYA.bat").read_text(encoding="utf-8")
        self.assertIn("chcp 65001", text)
        self.assertIn('set "PYTHONUTF8=1"', text)
        self.assertIn('set "PYTHONIOENCODING=utf-8"', text)
        self.assertIn("-X utf8 maya.py %*", text)
        self.assertNotIn('set "PY=py -3" & goto :eof', text)
        self.assertNotIn('set "PY=python" & goto :eof', text)


if __name__ == "__main__":
    unittest.main()
