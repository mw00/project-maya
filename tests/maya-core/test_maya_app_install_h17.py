#!/usr/bin/env python3
# Spec: docs/maya-core/spec/test-runner.md
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for Goal-3 Fast Installer Core (maya_app/install/, Task H17)."""

from __future__ import annotations

import io
import json
import os
import re
import socket
import stat
import sys
import tempfile
import threading
import unittest
import urllib.request
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app.install import (  # noqa: E402
    BundleError,
    DownloadConfig,
    DownloadError,
    DownloadIntegrityError,
    HAS_CRYPTOGRAPHY,
    HashMismatchError,
    InstallError,
    InstallManager,
    ModelImportError,
    ModuleCheckError,
    RollbackError,
    SignatureError,
    canonical_json_bytes,
    create_bundle,
    download_file,
    ed25519_public_key_from_private,
    generate_ed25519_keypair,
    import_model_dir,
    install_from_bundle,
    rollback,
    sha256_bytes,
    sha256_file,
    sign_ed25519,
    sign_index,
    verify_ed25519,
    verify_index_signature,
    verify_sha256_file,
)

_RANGE_REQ_RE = re.compile(r"^bytes=(\d+)-(\d*)$")


def _make_zip_bytes(files: Dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    return buf.getvalue()


def _make_module_zip(
    module_id: str,
    version: str,
    *,
    abi_major: int = 1,
    abi_minor: int = 0,
    extra_files: Optional[Dict[str, bytes]] = None,
    payload_padding: int = 32768,
) -> bytes:
    manifest = {
        "schema": 1,
        "id": module_id,
        "display_name": f"Module {module_id}",
        "version": version,
        "module_abi": {"major": abi_major, "minor": abi_minor},
        "formats": ["gguf", "fitq"],
        "gguf_architecture": [module_id],
        "hf_model_types": [module_id],
        "library": f"maya-model-{module_id}.so",
    }
    files: Dict[str, bytes] = {
        "manifest.json": json.dumps(manifest, indent=2).encode("utf-8"),
        # Incompressible deterministic payload so zip size is large enough for chunked Range drops.
        f"maya-model-{module_id}.so": bytes(((i * 31 + 17) & 0xFF) for i in range(payload_padding)),
    }
    if extra_files:
        files.update(extra_files)
    buf = io.BytesIO()
    # Use ZIP_STORED for deterministic sizing and clean mid-transfer byte cuts.
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    return buf.getvalue()


def _make_core_zip(version: str, *, payload_padding: int = 16384) -> bytes:
    manifest = {
        "schema": 1,
        "version": version,
        "abi": {"major": 1, "minor": 0},
        "entrypoint": "bin/maya-core",
    }
    files: Dict[str, bytes] = {
        "core_manifest.json": json.dumps(manifest, indent=2).encode("utf-8"),
        "bin/maya-core": b"#!/bin/sh\necho maya-core " + version.encode("ascii") + b"\n",
        "lib/runtime.bin": bytes(((i * 19 + 7) & 0xFF) for i in range(payload_padding)),
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    return buf.getvalue()


class _MockArtifactServer:
    """Thread-safe local HTTP server supporting Range resume, mid-transfer drops, and 503 failover."""

    def __init__(self) -> None:
        self.routes: Dict[str, Dict[str, Any]] = {}
        self.requests: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def add_route(
        self,
        path: str,
        payload: bytes,
        *,
        status: int = 200,
        content_type: str = "application/octet-stream",
        support_range: bool = True,
        drop_after_bytes_once: Optional[int] = None,
        fail_503_count: int = 0,
    ) -> None:
        with self._lock:
            self.routes[path] = {
                "payload": payload,
                "status": status,
                "content_type": content_type,
                "support_range": support_range,
                "drop_after_bytes_remaining": (
                    [drop_after_bytes_once] if drop_after_bytes_once is not None else []
                ),
                "fail_503_remaining": fail_503_count,
            }

    def start(self) -> str:
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:
                range_hdr = self.headers.get("Range")
                with parent._lock:
                    route = parent.routes.get(self.path)
                    if route is None:
                        parent.requests.append({"path": self.path, "range": range_hdr, "status": 404})
                        self.send_response(404)
                        self.send_header("Content-Length", "9")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(b"not found")
                        return

                    if route["fail_503_remaining"] > 0:
                        route["fail_503_remaining"] -= 1
                        parent.requests.append({"path": self.path, "range": range_hdr, "status": 503})
                        self.send_response(503)
                        self.send_header("Content-Length", "11")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(b"unavailable")
                        return

                    fixed_status = route["status"]
                    payload = route["payload"]
                    content_type = route["content_type"]
                    support_range = route["support_range"]
                    drop_after: Optional[int] = None
                    if route["drop_after_bytes_remaining"]:
                        drop_after = route["drop_after_bytes_remaining"].pop(0)

                if fixed_status != 200:
                    with parent._lock:
                        parent.requests.append({"path": self.path, "range": range_hdr, "status": fixed_status})
                    self.send_response(fixed_status)
                    self.send_header("Content-Length", str(len(payload)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(payload)
                    return

                total = len(payload)
                start = 0
                end = total - 1
                send_status = 200

                if range_hdr and support_range:
                    m = _RANGE_REQ_RE.match(range_hdr.strip())
                    if m:
                        start = int(m.group(1))
                        end = int(m.group(2)) if m.group(2) else (total - 1)
                        if start >= total or end < start:
                            with parent._lock:
                                parent.requests.append({"path": self.path, "range": range_hdr, "status": 416})
                            self.send_response(416)
                            self.send_header("Content-Range", f"bytes */{total}")
                            self.send_header("Content-Length", "0")
                            self.send_header("Connection", "close")
                            self.end_headers()
                            return
                        end = min(end, total - 1)
                        send_status = 206

                body = payload[start : end + 1] if send_status == 206 else payload
                with parent._lock:
                    parent.requests.append({"path": self.path, "range": range_hdr, "status": send_status})

                self.send_response(send_status)
                self.send_header("Content-Type", content_type)
                self.send_header("Accept-Ranges", "bytes" if support_range else "none")
                if send_status == 206:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()

                if drop_after is not None and drop_after < len(body):
                    self.wfile.write(body[:drop_after])
                    self.wfile.flush()
                    # Abruptly close socket mid-transfer after sending declared Content-Length.
                    self.close_connection = True
                    return

                self.wfile.write(body)
                self.wfile.flush()
                self.close_connection = True

        class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        self._server = _ReusableThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = self._server.server_address[1]
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        self._thread.start()
        return f"http://127.0.0.1:{port}"

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None


class TestCryptoEd25519AndSha256(unittest.TestCase):
    """RFC 8032 Ed25519 verification (cryptography + pure-Python fallback) and streaming SHA-256."""

    def test_rfc8032_vectors_both_backends(self) -> None:
        # Official RFC 8032 Section 7.1 test vectors 1, 2, 3.
        vectors = [
            (
                bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60"),
                bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"),
                b"",
                bytes.fromhex(
                    "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
                    "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
                ),
            ),
            (
                bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb"),
                bytes.fromhex("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c"),
                b"\x72",
                bytes.fromhex(
                    "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
                    "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"
                ),
            ),
            (
                bytes.fromhex("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7"),
                bytes.fromhex("fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025"),
                b"\xaf\x82",
                bytes.fromhex(
                    "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac"
                    "18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a"
                ),
            ),
        ]

        for seed, expected_pub, msg, expected_sig in vectors:
            for pure in (True, False):
                self.assertEqual(ed25519_public_key_from_private(seed, force_pure_python=pure), expected_pub)
                sig = sign_ed25519(seed, msg, force_pure_python=pure)
                self.assertEqual(sig, expected_sig)
                verify_ed25519(expected_pub, msg, expected_sig, force_pure_python=pure)

                # Flip 1 bit in signature -> must reject.
                bad_sig = bytearray(expected_sig)
                bad_sig[0] ^= 0x01
                with self.assertRaises(SignatureError):
                    verify_ed25519(expected_pub, msg, bytes(bad_sig), force_pure_python=pure)

                # Tamper message -> must reject.
                with self.assertRaises(SignatureError):
                    verify_ed25519(expected_pub, msg + b"x", expected_sig, force_pure_python=pure)

    def test_cross_backend_keypair_and_index_signing(self) -> None:
        priv, pub = generate_ed25519_keypair(force_pure_python=True)
        index = {
            "schema": 1,
            "core": {"1.0.0": {"sha256": "a" * 64, "urls": ["https://example.test/core.zip"]}},
        }
        signed = sign_index(index, priv, key_id="release-2026", encoding="base64", force_pure_python=True)
        # Verify with default backend (cryptography if installed) and pure-Python backend.
        canonical_default = verify_index_signature(signed, {"release-2026": pub.hex()}, force_pure_python=False)
        canonical_pure = verify_index_signature(signed, {"release-2026": pub}, force_pure_python=True)
        self.assertEqual(canonical_default, canonical_pure)

        # Reject unknown key_id.
        with self.assertRaises(SignatureError):
            verify_index_signature(signed, {"other-key": pub})

        # Verify PEM SPKI/PKCS#8 key normalization across both backends.
        import base64
        spki_der = bytes.fromhex("302a300506032b6570032100") + pub
        pkcs8_der = bytes.fromhex("302e020100300506032b657004220420") + priv
        pub_pem = "-----BEGIN PUBLIC KEY-----\n" + base64.b64encode(spki_der).decode("ascii") + "\n-----END PUBLIC KEY-----\n"
        priv_pem = "-----BEGIN PRIVATE KEY-----\n" + base64.b64encode(pkcs8_der).decode("ascii") + "\n-----END PRIVATE KEY-----\n"
        pem_sig = sign_ed25519(priv_pem, b"pem-test", force_pure_python=True)
        verify_ed25519(pub_pem, b"pem-test", pem_sig, force_pure_python=False)
        verify_ed25519(pub_pem, b"pem-test", pem_sig, force_pure_python=True)

        # Reject non-canonical S >= L in pure Python.
        sig_bytes = sign_ed25519(priv, canonical_json_bytes({"k": "v"}), force_pure_python=True)
        malleable_sig = sig_bytes[:32] + (2**253).to_bytes(32, "little")
        with self.assertRaises(SignatureError):
            verify_ed25519(pub, canonical_json_bytes({"k": "v"}), malleable_sig, force_pure_python=True)

    def test_streaming_sha256_file_verifier(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "blob.bin"
            data = b"maya-core-payload-" * 5000
            p.write_bytes(data)
            expected = sha256_bytes(data)
            self.assertEqual(sha256_file(p, chunk_size=1024), expected)
            self.assertEqual(verify_sha256_file(p, f"sha256:{expected.upper()}", chunk_size=1024), expected)
            with self.assertRaises(HashMismatchError):
                verify_sha256_file(p, "0" * 64, chunk_size=1024)


class TestFastInstallerEndToEnd(unittest.TestCase):
    """End-to-end installer tests backed by a real local ThreadingHTTPServer."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self._tmpdir.name)
        self.data_dir = self.root / "data"
        self.priv_key, self.pub_key = generate_ed25519_keypair()
        self.server = _MockArtifactServer()
        self.base_url = self.server.start()
        self.sleeps: List[float] = []

    def tearDown(self) -> None:
        self.server.stop()
        self._tmpdir.cleanup()

    def _fast_config(self, **overrides: Any) -> DownloadConfig:
        params: Dict[str, Any] = {
            "chunk_size": 4096,
            "timeout": 5.0,
            "max_retries": 3,
            "backoff_base": 0.01,
            "backoff_factor": 2.0,
            "backoff_max": 0.1,
        }
        params.update(overrides)
        return DownloadConfig(**params)

    def _record_sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)

    def _build_signed_index(
        self,
        *,
        core_entries: Optional[Dict[str, Any]] = None,
        module_entries: Optional[Dict[str, Dict[str, Any]]] = None,
        priv_key: Optional[bytes] = None,
        key_id: str = "maya-test-key",
    ) -> Dict[str, Any]:
        index: Dict[str, Any] = {"schema": 1}
        if core_entries is not None:
            index["core"] = core_entries
        if module_entries is not None:
            index["modules"] = module_entries
        return sign_index(index, priv_key or self.priv_key, key_id=key_id)

    def test_valid_signed_index_and_sha256_install(self) -> None:
        core_zip = _make_core_zip("1.0.0")
        mod_zip = _make_module_zip("qwen4moe", "1.0.0")
        core_sha = sha256_bytes(core_zip)
        mod_sha = sha256_bytes(mod_zip)

        self.server.add_route("/core-1.0.0.zip", core_zip)
        self.server.add_route("/qwen4moe-1.0.0.zip", mod_zip)

        signed_index = self._build_signed_index(
            core_entries={
                "latest": "1.0.0",
                "1.0.0": {
                    "urls": [f"{self.base_url}/core-1.0.0.zip"],
                    "sha256": core_sha,
                    "entrypoint": "bin/maya-core",
                },
            },
            module_entries={
                "qwen4moe": {
                    "latest": "1.0.0",
                    "1.0.0": {
                        "urls": [f"{self.base_url}/qwen4moe-1.0.0.zip"],
                        "sha256": mod_sha,
                    },
                }
            },
        )
        self.server.add_route("/index.json", canonical_json_bytes(signed_index), content_type="application/json")

        # Exercise pure-Python Ed25519 verifier path as well to verify zero-dep end-to-end flow.
        mgr = InstallManager(
            self.data_dir,
            public_key={"maya-test-key": self.pub_key},
            download_config=self._fast_config(),
            sleep_fn=self._record_sleep,
            force_pure_python_crypto=True,
            allow_loopback_urls=True,
            require_repo_discovery=False,
        )

        core_res = mgr.install_core(f"{self.base_url}/index.json")
        self.assertEqual(core_res.version, "1.0.0")
        self.assertEqual(core_res.install_dir, self.data_dir / "core" / "1.0.0")
        self.assertTrue((core_res.install_dir / "bin" / "maya-core").is_file())
        self.assertEqual(mgr.get_active("core")["version"], "1.0.0")

        mod_res = mgr.install_module(f"{self.base_url}/index.json", "qwen4moe")
        self.assertEqual(mod_res.version, "1.0.0")
        self.assertEqual(mod_res.install_dir, self.data_dir / "modules" / "qwen4moe" / "1.0.0")
        self.assertTrue((mod_res.install_dir / "manifest.json").is_file())
        active_mod = mgr.get_active("module", "qwen4moe")
        self.assertIsNotNone(active_mod)
        assert active_mod is not None
        self.assertEqual(active_mod["version"], "1.0.0")
        self.assertTrue(active_mod["verified"])

    def test_bad_or_tampered_ed25519_signature_fails_closed(self) -> None:
        mod_v1 = _make_module_zip("qwen4moe", "1.0.0")
        mod_v2 = _make_module_zip("qwen4moe", "1.1.0")
        self.server.add_route("/qwen4moe-1.0.0.zip", mod_v1)
        self.server.add_route("/qwen4moe-1.1.0.zip", mod_v2)

        idx_v1 = self._build_signed_index(
            module_entries={
                "qwen4moe": {
                    "1.0.0": {"urls": [f"{self.base_url}/qwen4moe-1.0.0.zip"], "sha256": sha256_bytes(mod_v1)}
                }
            }
        )
        self.server.add_route("/index-v1.json", canonical_json_bytes(idx_v1), content_type="application/json")

        mgr = InstallManager(
            self.data_dir,
            public_key=self.pub_key,
            download_config=self._fast_config(),
            sleep_fn=self._record_sleep,
            allow_loopback_urls=True,
            require_repo_discovery=False,
        )
        mgr.install_module(f"{self.base_url}/index-v1.json", "qwen4moe", "1.0.0")
        before_pointer = (self.data_dir / "modules" / "qwen4moe" / "current.json").read_text(encoding="utf-8")

        # Tamper with the signed index payload after signing (change URL/version without re-signing).
        tampered = json.loads(json.dumps(idx_v1))
        tampered["modules"]["qwen4moe"]["1.1.0"] = {
            "urls": [f"{self.base_url}/qwen4moe-1.1.0.zip"],
            "sha256": sha256_bytes(mod_v2),
        }
        self.server.add_route("/index-tampered.json", canonical_json_bytes(tampered), content_type="application/json")

        reqs_before = len(self.server.requests)
        with self.assertRaises(SignatureError):
            mgr.install_module(f"{self.base_url}/index-tampered.json", "qwen4moe", "1.1.0")

        # Signed by an untrusted key must also fail closed.
        rogue_priv, _ = generate_ed25519_keypair()
        rogue_idx = self._build_signed_index(
            module_entries={
                "qwen4moe": {
                    "1.1.0": {"urls": [f"{self.base_url}/qwen4moe-1.1.0.zip"], "sha256": sha256_bytes(mod_v2)}
                }
            },
            priv_key=rogue_priv,
        )
        with self.assertRaises(SignatureError):
            mgr.install_module(rogue_idx, "qwen4moe", "1.1.0")

        # Existing installation untouched and v2 artifact was never fetched.
        self.assertEqual(
            (self.data_dir / "modules" / "qwen4moe" / "current.json").read_text(encoding="utf-8"),
            before_pointer,
        )
        self.assertFalse((self.data_dir / "modules" / "qwen4moe" / "1.1.0").exists())
        fetched_paths = [r["path"] for r in self.server.requests[reqs_before:]]
        self.assertNotIn("/qwen4moe-1.1.0.zip", fetched_paths)

    def test_corrupt_sha256_cleans_part_and_preserves_current_pointer(self) -> None:
        mod_v1 = _make_module_zip("qwen4moe", "1.0.0")
        mod_v2_good = _make_module_zip("qwen4moe", "1.1.0")
        mod_v2_corrupt = bytearray(mod_v2_good)
        mod_v2_corrupt[-1] ^= 0xFF

        self.server.add_route("/qwen4moe-1.0.0.zip", mod_v1)
        self.server.add_route("/qwen4moe-1.1.0-corrupt.zip", bytes(mod_v2_corrupt))

        idx = self._build_signed_index(
            module_entries={
                "qwen4moe": {
                    "1.0.0": {"urls": [f"{self.base_url}/qwen4moe-1.0.0.zip"], "sha256": sha256_bytes(mod_v1)},
                    # Index signs the expected good SHA-256, while server delivers corrupted bytes.
                    "1.1.0": {
                        "urls": [f"{self.base_url}/qwen4moe-1.1.0-corrupt.zip"],
                        "sha256": sha256_bytes(mod_v2_good),
                    },
                }
            }
        )

        mgr = InstallManager(
            self.data_dir,
            public_key=self.pub_key,
            download_config=self._fast_config(),
            sleep_fn=self._record_sleep,
            allow_loopback_urls=True,
            require_repo_discovery=False,
        )
        mgr.install_module(idx, "qwen4moe", "1.0.0")

        with self.assertRaises(DownloadIntegrityError) as ctx:
            mgr.install_module(idx, "qwen4moe", "1.1.0")
        self.assertIsInstance(ctx.exception, HashMismatchError)

        # .part file must be cleaned up, 1.1.0 must not exist, current.json still points to 1.0.0.
        part_files = list(self.data_dir.rglob("*.part"))
        self.assertEqual(part_files, [])
        self.assertFalse((self.data_dir / "modules" / "qwen4moe" / "1.1.0").exists())
        self.assertEqual(mgr.get_active("module", "qwen4moe")["version"], "1.0.0")

    def test_interrupted_download_resumes_with_range_and_mirror_fallback_on_503(self) -> None:
        artifact = _make_module_zip("ik2", "1.0.0", payload_padding=40960)
        expected_sha = sha256_bytes(artifact)

        # Primary mirror always returns 503 (fail_503_count exceeds retries).
        self.server.add_route("/primary/ik2-1.0.0.zip", artifact, fail_503_count=10)
        # Secondary mirror drops mid-transfer after 12288 bytes on first attempt, then resumes with 206!
        self.server.add_route("/mirror/ik2-1.0.0.zip", artifact, drop_after_bytes_once=12288)

        idx = self._build_signed_index(
            module_entries={
                "ik2": {
                    "1.0.0": {
                        "urls": [
                            f"{self.base_url}/primary/ik2-1.0.0.zip",
                            f"{self.base_url}/mirror/ik2-1.0.0.zip",
                        ],
                        "sha256": expected_sha,
                    }
                }
            }
        )

        mgr = InstallManager(
            self.data_dir,
            public_key=self.pub_key,
            download_config=self._fast_config(max_retries=2, backoff_base=0.02, backoff_factor=2.0),
            sleep_fn=self._record_sleep,
            allow_loopback_urls=True,
            require_repo_discovery=False,
        )
        res = mgr.install_module(idx, "ik2", "1.0.0")
        self.assertIsNotNone(res.download_result)
        assert res.download_result is not None
        self.assertEqual(res.download_result.url, f"{self.base_url}/mirror/ik2-1.0.0.zip")
        self.assertEqual(res.download_result.resumed_from, 12288)
        self.assertEqual(len(res.download_result.mirrors_tried), 2)
        self.assertEqual(res.sha256, expected_sha)
        self.assertEqual(list(self.data_dir.rglob("*.part")), [])

        # Confirm primary saw 503s, exponential backoff ran, and secondary received Range: bytes=12288- -> 206.
        primary_reqs = [r for r in self.server.requests if r["path"] == "/primary/ik2-1.0.0.zip"]
        mirror_reqs = [r for r in self.server.requests if r["path"] == "/mirror/ik2-1.0.0.zip"]
        self.assertTrue(all(r["status"] == 503 for r in primary_reqs))
        self.assertEqual(len(primary_reqs), 3)  # 1 initial + 2 retries
        self.assertEqual([r["status"] for r in mirror_reqs], [200, 206])
        self.assertEqual(mirror_reqs[1]["range"], "bytes=12288-")
        # Exponential backoff delays recorded (0.02, 0.04 for primary retries + 0.02 for mirror resume).
        self.assertEqual(self.sleeps, [0.02, 0.04, 0.02])

    def test_range_ignored_200_ok_full_restart(self) -> None:
        payload = bytes(((i * 7 + 3) & 0xFF) for i in range(20000))
        expected_sha = sha256_bytes(payload)
        self.server.add_route("/no-range.bin", payload, support_range=False)

        dest = self.root / "out" / "no-range.bin"
        part = dest.with_name(dest.name + ".part")
        part.parent.mkdir(parents=True, exist_ok=True)
        # Seed stale partial bytes; server ignores Range and responds 200 OK -> downloader truncates & rewrites.
        part.write_bytes(b"stale-prefix-bytes")

        res = download_file(
            f"{self.base_url}/no-range.bin",
            dest,
            expected_sha,
            config=self._fast_config(),
            sleep_fn=self._record_sleep,
        )
        self.assertEqual(res.resumed_from, 0)
        self.assertEqual(dest.read_bytes(), payload)
        self.assertFalse(part.exists())
        self.assertEqual(self.server.requests[-1]["range"], f"bytes={len(b'stale-prefix-bytes')}-")
        self.assertEqual(self.server.requests[-1]["status"], 200)

    def test_upgrade_module_check_failure_and_explicit_rollback(self) -> None:
        mod_100 = _make_module_zip("qwen4moe", "1.0.0")
        mod_110_bad_abi = _make_module_zip("qwen4moe", "1.1.0", abi_major=2, abi_minor=0)
        mod_110_good = _make_module_zip("qwen4moe", "1.1.0", abi_major=1, abi_minor=0)
        core_100 = _make_core_zip("1.0.0")
        core_110 = _make_core_zip("1.1.0")

        self.server.add_route("/qwen4moe-1.0.0.zip", mod_100)
        self.server.add_route("/qwen4moe-1.1.0-bad.zip", mod_110_bad_abi)
        self.server.add_route("/qwen4moe-1.1.0-good.zip", mod_110_good)
        self.server.add_route("/core-1.0.0.zip", core_100)
        self.server.add_route("/core-1.1.0.zip", core_110)

        # Create a real executable probe script acting as `maya-core --module-check <dir> --expected-module <id> --json`.
        probe_script = self.root / "mock-maya-core.py"
        probe_script.write_text(
            f"#!{sys.executable}\n"
            "import json, pathlib, sys\n"
            "args = sys.argv[1:]\n"
            "assert len(args) >= 2 and args[0] == '--module-check', sys.argv\n"
            "mod_dir = pathlib.Path(args[1])\n"
            "expected = None\n"
            "want_json = False\n"
            "i = 2\n"
            "while i < len(args):\n"
            "    if args[i] == '--expected-module' and i + 1 < len(args):\n"
            "        expected = args[i + 1]\n"
            "        i += 2\n"
            "    elif args[i] == '--json':\n"
            "        want_json = True\n"
            "        i += 1\n"
            "    else:\n"
            "        sys.stderr.write(f'unknown argument: {args[i]}\\n')\n"
            "        sys.exit(2)\n"
            "m = json.loads((mod_dir / 'manifest.json').read_text(encoding='utf-8'))\n"
            "if m.get('version') == '1.1.0-probe-fail':\n"
            "    sys.stderr.write('simulated probe failure\\n')\n"
            "    sys.exit(2)\n"
            "mid = mod_dir.name\n"
            "if m.get('id') != mid:\n"
            "    sys.stderr.write(f'manifest id {m.get(\"id\")} != dir {mid}\\n')\n"
            "    sys.exit(1)\n"
            "if expected is not None and mid != expected:\n"
            "    sys.stderr.write(f'expected {expected}, got {mid}\\n')\n"
            "    sys.exit(2)\n"
            "if want_json:\n"
            "    sys.stdout.write(json.dumps({'ok': True, 'mode': 'installed_dir', 'expected_dir': args[1], 'verified_dir': str(mod_dir.resolve()), 'modules': [{'id': mid, 'ok': True}]}) + '\\n')\n"
            "sys.exit(0)\n",
            encoding="utf-8",
        )
        os.chmod(probe_script, stat.S_IRWXU)
        probe_bin = probe_script
        if os.name == "nt":
            probe_cmd = self.root / "mock-maya-core.cmd"
            probe_cmd.write_text(
                f'@echo off\r\n"{sys.executable}" "{probe_script}" %*\r\n',
                encoding="ascii",
            )
            probe_bin = probe_cmd

        mod_probe_fail = _make_module_zip("qwen4moe", "1.1.0-probe-fail", abi_major=1, abi_minor=0)
        self.server.add_route("/qwen4moe-1.1.0-probe-fail.zip", mod_probe_fail)

        idx = self._build_signed_index(
            core_entries={
                "1.0.0": {"urls": [f"{self.base_url}/core-1.0.0.zip"], "sha256": sha256_bytes(core_100)},
                "1.1.0": {"urls": [f"{self.base_url}/core-1.1.0.zip"], "sha256": sha256_bytes(core_110)},
            },
            module_entries={
                "qwen4moe": {
                    "1.0.0": {"urls": [f"{self.base_url}/qwen4moe-1.0.0.zip"], "sha256": sha256_bytes(mod_100)},
                    "1.1.0-badabi": {
                        "urls": [f"{self.base_url}/qwen4moe-1.1.0-bad.zip"],
                        "sha256": sha256_bytes(mod_110_bad_abi),
                    },
                    "1.1.0-probe-fail": {
                        "urls": [f"{self.base_url}/qwen4moe-1.1.0-probe-fail.zip"],
                        "sha256": sha256_bytes(mod_probe_fail),
                    },
                    "1.1.0": {"urls": [f"{self.base_url}/qwen4moe-1.1.0-good.zip"], "sha256": sha256_bytes(mod_110_good)},
                }
            },
        )

        mgr = InstallManager(
            self.data_dir,
            public_key=self.pub_key,
            engine_abi=(1, 0),
            core_binary=probe_bin,
            download_config=self._fast_config(),
            sleep_fn=self._record_sleep,
            allow_loopback_urls=True,
            require_repo_discovery=False,
        )

        # 1. Install 1.0.0 cleanly.
        mgr.install_module(idx, "qwen4moe", "1.0.0")
        self.assertEqual(mgr.get_active("module", "qwen4moe")["version"], "1.0.0")

        # 2. Incompatible ABI fails --module-check before flipping current.json.
        with self.assertRaises(ModuleCheckError):
            mgr.install_module(idx, "qwen4moe", "1.1.0-badabi")
        self.assertEqual(mgr.get_active("module", "qwen4moe")["version"], "1.0.0")
        self.assertFalse((self.data_dir / "modules" / "qwen4moe" / "1.1.0-badabi").exists())

        # 3. Failing binary --module-check probe fails cleanly and preserves 1.0.0.
        with self.assertRaises(ModuleCheckError):
            mgr.install_module(idx, "qwen4moe", "1.1.0-probe-fail")
        self.assertEqual(mgr.get_active("module", "qwen4moe")["version"], "1.0.0")
        self.assertFalse((self.data_dir / "modules" / "qwen4moe" / "1.1.0-probe-fail").exists())

        # 4. Failing custom module_check_hook preserves 1.0.0.
        with self.assertRaises(ModuleCheckError):
            mgr.install_module(idx, "qwen4moe", "1.1.0", module_check_hook=lambda *_: False)
        self.assertEqual(mgr.get_active("module", "qwen4moe")["version"], "1.0.0")

        # 5. Valid upgrade 1.0.0 -> 1.1.0 succeeds.
        up_res = mgr.install_module(idx, "qwen4moe", "1.1.0")
        self.assertEqual(up_res.version, "1.1.0")
        self.assertEqual(up_res.previous_version, "1.0.0")
        self.assertEqual(mgr.get_active("module", "qwen4moe")["version"], "1.1.0")

        # 6. Explicit rollback() flips cleanly back to 1.0.0.
        rb = mgr.rollback("module", "qwen4moe")
        self.assertEqual(rb.rolled_back_from, "1.1.0")
        self.assertEqual(rb.active_version, "1.0.0")
        active = mgr.get_active("module", "qwen4moe")
        self.assertEqual(active["version"], "1.0.0")
        self.assertEqual(active["rolled_back_from"], "1.1.0")

        # Rolling back again with no earlier version raises RollbackError.
        with self.assertRaises(RollbackError):
            mgr.rollback("module", "qwen4moe")

        # Core upgrade + module-level convenience rollback() function.
        mgr.install_core(idx, "1.0.0")
        mgr.install_core(idx, "1.1.0")
        self.assertEqual(mgr.get_active("core")["version"], "1.1.0")
        core_rb = rollback(self.data_dir, "core")
        self.assertEqual(core_rb.active_version, "1.0.0")
        self.assertEqual(mgr.get_active("core")["version"], "1.0.0")

    def test_import_model_dir_updates_library_json(self) -> None:
        import struct as _struct

        def _gguf(arch: str) -> bytes:
            k = b"general.architecture"
            v = arch.encode("utf-8")
            return b"GGUF" + _struct.pack("<IQQ", 3, 0, 1) + _struct.pack("<Q", len(k)) + k + _struct.pack("<IQ", 8, len(v)) + v

        def _fitq_v1(arch: str | None = None, payload: bytes = b"\x11" * 64) -> bytes:
            import hashlib as _hashlib

            tsha = {"w": _hashlib.sha256(payload).hexdigest()}
            tensors = {
                "w": {
                    "dtype": "F16",
                    "kind": "exact",
                    "layer": -1,
                    "parts": {"data": [0, len(payload)]},
                    "role": "exact_misc",
                    "shape": [len(payload) // 2],
                }
            }
            w_in = json.dumps({"tensor_sha256": tsha, "tensors": tensors}, separators=(",", ":"), sort_keys=True)
            meta: dict[str, object] = {
                "names": {
                    "embedding": "model.embed_tokens.weight",
                    "experts": "model.layers.%d.mlp.experts",
                    "head": "lm_head.weight",
                    "layers": "model.layers.%d",
                },
                "partial": None,
                "signature": "0" * 64,
                "tensor_sha256": tsha,
                "weights_sha256": _hashlib.sha256(w_in.encode("utf-8")).hexdigest(),
            }
            if arch:
                meta["model"] = {"architecture": arch}
            doc = {"format": "FITQ", "meta": meta, "tensors": tensors, "version": 1}
            raw_zero = json.dumps(doc, separators=(",", ":"), sort_keys=True)
            sig = _hashlib.sha256(raw_zero.encode("utf-8")).hexdigest()
            raw_signed = raw_zero.replace('"signature":"' + ("0" * 64) + '"', f'"signature":"{sig}"', 1).encode("utf-8")
            pad = (64 - ((16 + len(raw_signed)) % 64)) % 64
            hdr = raw_signed + (b" " * pad)
            return b"FITQ" + _struct.pack("<IQ", 1, len(hdr)) + hdr + payload

        model_dir = self.root / "models" / "Qwen4-MoE-Q4"
        model_dir.mkdir(parents=True)
        (model_dir / "qwen4-00001-of-00002.gguf").write_bytes(_gguf("qwen4exp"))
        (model_dir / "qwen4-00002-of-00002.gguf").write_bytes(_gguf("qwen4exp"))
        (model_dir / "mmproj-qwen4-f16.gguf").write_bytes(b"GGUF\x03\x00\x00\x00vision")
        (model_dir / "weights.fitq").write_bytes(_fitq_v1(None, b"\x11" * 64))
        (model_dir / "weights.fitq.json").write_text('{"format":"fitq","architecture":"qwen4exp","file":"weights.fitq"}\n', encoding="utf-8")
        (model_dir / "tokenizer.json").write_text('{"version":"1.0"}\n', encoding="utf-8")
        (model_dir / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
        (model_dir / "config.json").write_text('{"model_type":"qwen4_moe"}\n', encoding="utf-8")

        entry = import_model_dir(self.data_dir, model_dir, compute_sha256=True)
        self.assertEqual(entry["id"], "qwen4-moe-q4")
        self.assertEqual(entry["format"], "mixed")
        self.assertEqual(len(entry["gguf_files"]), 2)
        self.assertTrue(all(f["gguf_magic"] for f in entry["gguf_files"]))
        # A13: metadata files (*.fitq.json) remain companion files, never runnable weight candidates.
        self.assertEqual(len(entry["fitq_files"]), 1)
        self.assertEqual(len(entry["companion_files"]), 5)
        self.assertEqual(len(entry["shard_groups"]), 1)
        self.assertEqual(sorted(entry["shard_groups"][0]["found"]), [1, 2])
        self.assertIn("sha256", entry["gguf_files"][0])

        library_file = self.data_dir / "library.json"
        self.assertTrue(library_file.is_file())
        library = json.loads(library_file.read_text(encoding="utf-8"))
        self.assertEqual(library["schema"], 1)
        self.assertIn("qwen4-moe-q4", library["models"])

        # Importing a second model preserves the first entry.
        second_dir = self.root / "models" / "DS4-FITQ"
        second_dir.mkdir(parents=True)
        (second_dir / "ds4.fitq").write_bytes(_fitq_v1(None, b"\x22" * 64))
        (second_dir / "ds4.fitq.json").write_text('{"format":"fitq","architecture":"ds4","file":"ds4.fitq"}\n', encoding="utf-8")
        import_model_dir(self.data_dir, second_dir)
        library2 = json.loads(library_file.read_text(encoding="utf-8"))
        self.assertEqual(set(library2["models"].keys()), {"qwen4-moe-q4", "ds4-fitq"})

        # Empty directory fails cleanly.
        empty_dir = self.root / "models" / "empty"
        empty_dir.mkdir(parents=True)
        with self.assertRaises(ModelImportError):
            import_model_dir(self.data_dir, empty_dir)

    def test_offline_bundle_roundtrip_with_zero_network_calls(self) -> None:
        core_zip = _make_core_zip("1.2.0")
        mod_zip = _make_module_zip("ds4", "2.0.0")
        art_dir = self.root / "artifacts"
        art_dir.mkdir()
        core_art = art_dir / "core-1.2.0.zip"
        mod_art = art_dir / "ds4-2.0.0.zip"
        core_art.write_bytes(core_zip)
        mod_art.write_bytes(mod_zip)

        idx = self._build_signed_index(
            core_entries={
                "1.2.0": {
                    "urls": ["https://offline.invalid/core-1.2.0.zip"],
                    "sha256": sha256_bytes(core_zip),
                    "entrypoint": "bin/maya-core",
                }
            },
            module_entries={
                "ds4": {
                    "2.0.0": {
                        "urls": ["https://offline.invalid/ds4-2.0.0.zip"],
                        "sha256": sha256_bytes(mod_zip),
                    }
                }
            },
        )

        bundle_zip = self.root / "maya-offline-bundle.zip"
        created = create_bundle(
            bundle_zip,
            idx,
            {
                ("core", "1.2.0"): core_art,
                ("module", "ds4", "2.0.0"): mod_art,
            },
            public_key=self.pub_key,
        )
        self.assertEqual(created, bundle_zip)
        self.assertTrue(bundle_zip.is_file())

        offline_data = self.root / "offline-data"

        def _forbid_network(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("network call is forbidden during offline bundle install")

        # Patch both urllib.request.urlopen and socket.create_connection to guarantee zero network calls.
        with (
            mock.patch.object(urllib.request, "urlopen", side_effect=_forbid_network),
            mock.patch.object(socket, "create_connection", side_effect=_forbid_network),
        ):
            res = install_from_bundle(
                offline_data,
                bundle_zip,
                public_key=self.pub_key,
                probe_binary=False,
            )

        self.assertIsNotNone(res.core)
        assert res.core is not None
        self.assertEqual(res.core.version, "1.2.0")
        self.assertEqual(len(res.modules), 1)
        self.assertEqual(res.modules[0].item_id, "ds4")
        self.assertEqual(res.modules[0].version, "2.0.0")

        mgr = InstallManager(offline_data, public_key=self.pub_key)
        self.assertEqual(mgr.get_active("core")["version"], "1.2.0")
        self.assertEqual(mgr.get_active("module", "ds4")["version"], "2.0.0")
        self.assertTrue((res.core.install_dir / "bin" / "maya-core").is_file())
        self.assertTrue((Path(mgr.get_active("module", "ds4")["install_dir"]) / "manifest.json").is_file())

        # Offline bundle with tampered artifact must fail SHA-256 verification and leave target untouched.
        tampered_bundle = self.root / "tampered-bundle.zip"
        with zipfile.ZipFile(bundle_zip, "r") as zin, zipfile.ZipFile(tampered_bundle, "w") as zout:
            for item in zin.infolist():
                raw = zin.read(item.filename)
                if item.filename.endswith("ds4-2.0.0.zip"):
                    mutated = bytearray(raw)
                    mutated[0] ^= 0xFF
                    raw = bytes(mutated)
                zout.writestr(item, raw)

        clean_data = self.root / "offline-data-tampered"
        with self.assertRaises(HashMismatchError):
            install_from_bundle(clean_data, tampered_bundle, public_key=self.pub_key)
        self.assertFalse((clean_data / "modules" / "ds4" / "current.json").exists())

        # Offline bundle verified with wrong public key must fail closed on signature.
        _, other_pub = generate_ed25519_keypair()
        with self.assertRaises(SignatureError):
            install_from_bundle(clean_data, bundle_zip, public_key=other_pub)

        # Offline bundle with tampered index.json must fail closed on signature.
        tampered_idx_bundle = self.root / "tampered-index-bundle.zip"
        with zipfile.ZipFile(bundle_zip, "r") as zin, zipfile.ZipFile(tampered_idx_bundle, "w") as zout:
            for item in zin.infolist():
                raw = zin.read(item.filename)
                if item.filename == "index.json":
                    parsed = json.loads(raw.decode("utf-8"))
                    parsed["tampered"] = True
                    raw = canonical_json_bytes(parsed)
                zout.writestr(item, raw)
        with self.assertRaises(SignatureError):
            install_from_bundle(clean_data, tampered_idx_bundle, public_key=self.pub_key)

    def test_zip_slip_archive_rejected(self) -> None:
        evil_zip = _make_zip_bytes({
            "../escaped.txt": b"pwned",
            "manifest.json": b"{}",
        })
        self.server.add_route("/evil-1.0.0.zip", evil_zip)
        idx = self._build_signed_index(
            module_entries={
                "evilmod": {
                    "1.0.0": {
                        "urls": [f"{self.base_url}/evil-1.0.0.zip"],
                        "sha256": sha256_bytes(evil_zip),
                    }
                }
            }
        )
        mgr = InstallManager(
            self.data_dir,
            public_key=self.pub_key,
            download_config=self._fast_config(),
            sleep_fn=self._record_sleep,
            allow_loopback_urls=True,
            require_repo_discovery=False,
        )
        with self.assertRaises(InstallError):
            mgr.install_module(idx, "evilmod", "1.0.0")
        self.assertFalse((self.data_dir / "modules" / "evilmod" / "current.json").exists())
        self.assertFalse((self.data_dir / "modules" / "evilmod" / "escaped.txt").exists())

    def test_p005_bare_module_id_bundle_and_p006_atomic_failure_and_tampered_rollback(self) -> None:
        core_100 = _make_core_zip("1.0.0")
        mod_a = _make_module_zip("qwen4moe", "1.0.0")
        mod_b_good = _make_module_zip("ik2", "1.0.0")
        mod_b_bad_abi = _make_module_zip("ik2", "1.0.0", abi_major=9, abi_minor=0)
        mod_a_v2 = _make_module_zip("qwen4moe", "1.1.0")

        art_dir = self.root / "p005_arts"
        art_dir.mkdir(parents=True, exist_ok=True)
        (art_dir / "core-1.0.0.zip").write_bytes(core_100)
        (art_dir / "qwen4moe-1.0.0.zip").write_bytes(mod_a)
        (art_dir / "ik2-1.0.0.zip").write_bytes(mod_b_good)

        idx = self._build_signed_index(
            core_entries={"1.0.0": {"url": f"{self.base_url}/core-1.0.0.zip", "sha256": sha256_bytes(core_100)}},
            module_entries={
                "qwen4moe": {
                    "1.0.0": {"url": f"{self.base_url}/qwen4moe-1.0.0.zip", "sha256": sha256_bytes(mod_a)},
                    "1.1.0": {"url": f"{self.base_url}/qwen4moe-1.1.0.zip", "sha256": sha256_bytes(mod_a_v2)},
                },
                "ik2": {
                    "1.0.0": {"url": f"{self.base_url}/ik2-1.0.0.zip", "sha256": sha256_bytes(mod_b_good)},
                },
            },
        )
        # Bare module ID (empty list as produced by CLI `--module qwen4moe`) MUST resolve compatible version!
        bundle_zip = self.root / "bare-mod-bundle.zip"
        create_bundle(
            bundle_zip,
            idx,
            art_dir,
            public_key=self.pub_key,
            core_versions=["1.0.0"],
            module_versions={"qwen4moe": [], "ik2": []},
        )
        with zipfile.ZipFile(bundle_zip, "r") as zf:
            bm = json.loads(zf.read("bundle_manifest.json").decode("utf-8"))
        mod_ids_in_bundle = sorted(a["id"] for a in bm["artifacts"] if a["kind"] == "module")
        self.assertEqual(mod_ids_in_bundle, ["ik2", "qwen4moe"])

        # P0-06: Failing final module in offline bundle MUST leave core NOT promoted!
        bad_dir = self.root / "p006_bad_arts"
        bad_dir.mkdir(parents=True, exist_ok=True)
        (bad_dir / "core-1.0.0.zip").write_bytes(core_100)
        (bad_dir / "qwen4moe-1.0.0.zip").write_bytes(mod_a)
        (bad_dir / "ik2-1.0.0.zip").write_bytes(mod_b_bad_abi)
        idx_bad_mod = self._build_signed_index(
            core_entries={"1.0.0": {"url": f"{self.base_url}/core-1.0.0.zip", "sha256": sha256_bytes(core_100)}},
            module_entries={
                "qwen4moe": {"1.0.0": {"url": f"{self.base_url}/qwen4moe-1.0.0.zip", "sha256": sha256_bytes(mod_a)}},
                "ik2": {"1.0.0": {"url": f"{self.base_url}/ik2-1.0.0.zip", "sha256": sha256_bytes(mod_b_bad_abi)}},
            },
        )
        bad_bundle = self.root / "bad-final-mod.zip"
        create_bundle(bad_bundle, idx_bad_mod, bad_dir, public_key=self.pub_key, core_versions=["1.0.0"])
        clean_data = self.root / "p006_clean_data"
        with self.assertRaises(ModuleCheckError):
            install_from_bundle(clean_data, bad_bundle, public_key=self.pub_key)
        self.assertFalse((clean_data / "core" / "current.json").exists())
        self.assertFalse((clean_data / "modules" / "qwen4moe" / "current.json").exists())

        # P0-06: Tampering with previous version A before rollback MUST fail closed!
        self.server.add_route("/qwen4moe-1.0.0.zip", mod_a)
        self.server.add_route("/qwen4moe-1.1.0.zip", mod_a_v2)
        rb_data = self.root / "p006_tamper_rb"
        mgr = InstallManager(
            rb_data,
            public_key=self.pub_key,
            download_config=self._fast_config(),
            sleep_fn=self._record_sleep,
            allow_loopback_urls=True,
            require_repo_discovery=False,
        )
        mgr.install_module(idx, "qwen4moe", "1.0.0")
        mgr.install_module(idx, "qwen4moe", "1.1.0")
        # Tamper a byte in retained 1.0.0 copy!
        tamper_target = rb_data / "modules" / "qwen4moe" / "1.0.0" / "maya-model-qwen4moe.so"
        tamper_target.write_bytes(b"TAMPERED_ROLLBACK_BYTES")
        with self.assertRaises(RollbackError):
            mgr.rollback("module", "qwen4moe")
        # Active version must remain untouched at 1.1.0!
        self.assertEqual(mgr.get_active("module", "qwen4moe")["version"], "1.1.0")


if __name__ == "__main__":
    unittest.main()
