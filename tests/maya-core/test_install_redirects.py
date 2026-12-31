#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Loopback HTTP redirect tests for maya_app/install/ (mw00/project-maya -> mw00/MayaEngine)."""

from __future__ import annotations

import io
import json
import re
import sys
import tempfile
import threading
import unittest
import urllib.request
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app.install import (  # noqa: E402
    DownloadConfig,
    DownloadError,
    InstallManager,
    download_file,
    fetch_json,
    generate_ed25519_keypair,
    open_url_with_redirects,
    sha256_bytes,
    sign_index,
)

_RANGE_RE = re.compile(r"^bytes=(\d+)-(\d*)$")


def _make_core_zip(version: str, payload_size: int = 32768) -> bytes:
    manifest = {
        "schema": 1,
        "version": version,
        "abi": {"major": 1, "minor": 0},
        "entrypoint": "bin/maya-core",
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("core_manifest.json", json.dumps(manifest, indent=2).encode("utf-8"))
        zf.writestr("bin/maya-core", f"#!/bin/sh\necho maya-core {version}\n".encode("ascii"))
        zf.writestr("lib/core.bin", bytes(((i * 29 + 11) & 0xFF) for i in range(payload_size)))
    return buf.getvalue()


def _make_module_zip(module_id: str, version: str, payload_size: int = 24576) -> bytes:
    manifest = {
        "schema": 1,
        "id": module_id,
        "display_name": f"Module {module_id}",
        "version": version,
        "module_abi": {"major": 1, "minor": 0},
        "formats": ["gguf", "fitq"],
        "gguf_architecture": [module_id],
        "hf_model_types": [module_id],
        "library": f"maya-model-{module_id}.so",
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, indent=2).encode("utf-8"))
        zf.writestr(
            f"maya-model-{module_id}.so",
            bytes(((i * 37 + 5) & 0xFF) for i in range(payload_size)),
        )
    return buf.getvalue()


class _RedirectingReleaseServer:
    """Loopback HTTP server supporting 301/302/307/308 redirects and Range 206 resume."""

    def __init__(self) -> None:
        self.redirects: Dict[str, Tuple[int, Optional[str]]] = {}
        self.files: Dict[str, Tuple[bytes, str]] = {}
        self.requests: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.base_url: str = ""

    def add_redirect(self, path: str, status: int, location: Optional[str]) -> None:
        self.redirects[path] = (status, location)

    def add_file(self, path: str, payload: bytes, content_type: str = "application/octet-stream") -> None:
        self.files[path] = (payload, content_type)

    def start(self) -> str:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                hdr_map = {k.lower(): v for k, v in self.headers.items()}
                with parent._lock:
                    parent.requests.append({"path": path, "headers": hdr_map})
                    redir = parent.redirects.get(path)
                    fentry = parent.files.get(path)

                if redir is not None:
                    status, location = redir
                    self.send_response(status)
                    if location is not None:
                        self.send_header("Location", location)
                    self.send_header("Content-Length", "0")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    return

                if fentry is None:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    return

                payload, ctype = fentry
                total = len(payload)
                range_hdr = self.headers.get("Range")
                if range_hdr:
                    m = _RANGE_RE.match(range_hdr.strip())
                    if m:
                        start = int(m.group(1))
                        end = int(m.group(2)) if m.group(2) else total - 1
                        if start >= total or end < start:
                            self.send_response(416)
                            self.send_header("Content-Range", f"bytes */{total}")
                            self.send_header("Content-Length", "0")
                            self.send_header("Connection", "close")
                            self.end_headers()
                            return
                        end = min(end, total - 1)
                        body = payload[start : end + 1]
                        self.send_response(206)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Accept-Ranges", "bytes")
                        self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                        self.send_header("Content-Length", str(len(body)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(body)
                        return

                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(total))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(payload)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        host, port = self._server.server_address[:2]
        self.base_url = f"http://{host}:{port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.base_url

    def stop(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
            finally:
                self._server.server_close()
                self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def __enter__(self) -> "_RedirectingReleaseServer":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


class TestInstallRedirects(unittest.TestCase):
    def test_repo_rename_seamless_install_and_upgrade_across_301_302_307_308(self) -> None:
        """Old mw00/project-maya URLs redirect seamlessly to mw00/MayaEngine + CDN across 301/302/307/308."""
        priv, pub = generate_ed25519_keypair(force_pure_python=True)
        core_v1 = _make_core_zip("1.0.0")
        core_v2 = _make_core_zip("2.0.0")
        mod_v1 = _make_module_zip("qwen4moe", "1.0.0")
        mod_v2 = _make_module_zip("qwen4moe", "2.0.0")

        with _RedirectingReleaseServer() as github_srv, _RedirectingReleaseServer() as cdn_srv:
            gh = github_srv.base_url
            cdn = cdn_srv.base_url

            # Canonical assets served from renamed repo + separate CDN origin (302)
            cdn_srv.add_file("/assets/maya-core-1.0.0.zip", core_v1)
            cdn_srv.add_file("/assets/maya-core-2.0.0.zip", core_v2)
            cdn_srv.add_file("/assets/maya-module-qwen4moe-1.0.0.zip", mod_v1)
            cdn_srv.add_file("/assets/maya-module-qwen4moe-2.0.0.zip", mod_v2)

            # Signed v1.0.0 index uses legacy mw00/project-maya asset URLs
            idx_v1 = sign_index(
                {
                    "schema": 1,
                    "version": "1.0.0",
                    "core": {
                        "latest": "1.0.0",
                        "1.0.0": {
                            "url": f"{gh}/mw00/project-maya/releases/download/v1.0.0/maya-core-1.0.0.zip",
                            "sha256": sha256_bytes(core_v1),
                            "filename": "maya-core-1.0.0.zip",
                            "entrypoint": "bin/maya-core",
                        },
                    },
                    "modules": {
                        "qwen4moe": {
                            "latest": "1.0.0",
                            "1.0.0": {
                                "url": f"{gh}/mw00/project-maya/releases/download/v1.0.0/maya-module-qwen4moe-1.0.0.zip",
                                "sha256": sha256_bytes(mod_v1),
                                "filename": "maya-module-qwen4moe-1.0.0.zip",
                            },
                        }
                    },
                },
                priv,
                force_pure_python=True,
            )

            # Signed v2.0.0 index hosted under renamed mw00/MayaEngine
            idx_v2 = sign_index(
                {
                    "schema": 1,
                    "version": "2.0.0",
                    "core": {
                        "latest": "2.0.0",
                        "2.0.0": {
                            "url": f"{gh}/mw00/MayaEngine/releases/download/v2.0.0/maya-core-2.0.0.zip",
                            "sha256": sha256_bytes(core_v2),
                            "filename": "maya-core-2.0.0.zip",
                            "entrypoint": "bin/maya-core",
                        },
                    },
                    "modules": {
                        "qwen4moe": {
                            "latest": "2.0.0",
                            "2.0.0": {
                                "url": f"{gh}/mw00/MayaEngine/releases/download/v2.0.0/maya-module-qwen4moe-2.0.0.zip",
                                "sha256": sha256_bytes(mod_v2),
                                "filename": "maya-module-qwen4moe-2.0.0.zip",
                            },
                        }
                    },
                },
                priv,
                force_pure_python=True,
            )

            # Serve renamed indexes
            github_srv.add_file(
                "/mw00/MayaEngine/releases/download/v1.0.0/index.json",
                json.dumps(idx_v1).encode("utf-8"),
                content_type="application/json",
            )
            github_srv.add_file(
                "/mw00/MayaEngine/releases/download/v2.0.0/index.json",
                json.dumps(idx_v2).encode("utf-8"),
                content_type="application/json",
            )

            # Redirect chains covering 301, 302, 307, 308:
            # v1 index: 301 (project-maya -> MayaEngine)
            github_srv.add_redirect(
                "/mw00/project-maya/releases/download/v1.0.0/index.json",
                301,
                "/mw00/MayaEngine/releases/download/v1.0.0/index.json",
            )
            # v2 latest index: 308 (project-maya -> MayaEngine) -> 302 (latest -> v2.0.0)
            github_srv.add_redirect(
                "/mw00/project-maya/releases/latest/download/index.json",
                308,
                "/mw00/MayaEngine/releases/latest/download/index.json",
            )
            github_srv.add_redirect(
                "/mw00/MayaEngine/releases/latest/download/index.json",
                302,
                "/mw00/MayaEngine/releases/download/v2.0.0/index.json",
            )
            # v1 core: 301 (project-maya -> MayaEngine) -> 302 (CDN)
            github_srv.add_redirect(
                "/mw00/project-maya/releases/download/v1.0.0/maya-core-1.0.0.zip",
                301,
                "/mw00/MayaEngine/releases/download/v1.0.0/maya-core-1.0.0.zip",
            )
            github_srv.add_redirect(
                "/mw00/MayaEngine/releases/download/v1.0.0/maya-core-1.0.0.zip",
                302,
                f"{cdn}/assets/maya-core-1.0.0.zip",
            )
            # v1 module: 307 (project-maya -> MayaEngine) -> 302 (CDN)
            github_srv.add_redirect(
                "/mw00/project-maya/releases/download/v1.0.0/maya-module-qwen4moe-1.0.0.zip",
                307,
                "/mw00/MayaEngine/releases/download/v1.0.0/maya-module-qwen4moe-1.0.0.zip",
            )
            github_srv.add_redirect(
                "/mw00/MayaEngine/releases/download/v1.0.0/maya-module-qwen4moe-1.0.0.zip",
                302,
                f"{cdn}/assets/maya-module-qwen4moe-1.0.0.zip",
            )
            # v2 core & module: 308 -> CDN
            github_srv.add_redirect(
                "/mw00/MayaEngine/releases/download/v2.0.0/maya-core-2.0.0.zip",
                308,
                f"{cdn}/assets/maya-core-2.0.0.zip",
            )
            github_srv.add_redirect(
                "/mw00/MayaEngine/releases/download/v2.0.0/maya-module-qwen4moe-2.0.0.zip",
                302,
                f"{cdn}/assets/maya-module-qwen4moe-2.0.0.zip",
            )

            with tempfile.TemporaryDirectory(prefix="maya-redir-upgrade-") as td:
                mgr = InstallManager(
                    td,
                    public_key=pub,
                    download_config=DownloadConfig(max_retries=1, backoff_base=0.0),
                    force_pure_python_crypto=True,
                    allow_loopback_urls=True,
                    require_repo_discovery=False,
                )

                # Step 1: Initial v1.0.0 install hitting old mw00/project-maya URLs
                old_v1_idx_url = f"{gh}/mw00/project-maya/releases/download/v1.0.0/index.json"
                c1 = mgr.install_core(old_v1_idx_url)
                m1 = mgr.install_module(old_v1_idx_url, "qwen4moe")
                self.assertEqual(c1.version, "1.0.0")
                self.assertEqual(m1.version, "1.0.0")
                self.assertEqual(c1.source, f"{cdn}/assets/maya-core-1.0.0.zip")
                self.assertEqual(m1.source, f"{cdn}/assets/maya-module-qwen4moe-1.0.0.zip")

                # Step 2: Existing install checks legacy mw00/project-maya/releases/latest/download/index.json
                old_latest_url = f"{gh}/mw00/project-maya/releases/latest/download/index.json"
                parsed_idx, resolved_idx_url = fetch_json(
                    old_latest_url,
                    config=DownloadConfig(max_retries=1, backoff_base=0.0),
                )
                self.assertEqual(parsed_idx["version"], "2.0.0")
                self.assertEqual(
                    resolved_idx_url,
                    f"{gh}/mw00/MayaEngine/releases/download/v2.0.0/index.json",
                )

                c2 = mgr.install_core(old_latest_url)
                m2 = mgr.install_module(old_latest_url, "qwen4moe")
                self.assertEqual(c2.version, "2.0.0")
                self.assertEqual(c2.previous_version, "1.0.0")
                self.assertEqual(m2.version, "2.0.0")
                self.assertEqual(m2.previous_version, "1.0.0")

    def test_range_resume_preserved_across_all_redirect_statuses(self) -> None:
        """HTTP Range: bytes=<offset>- survives 301, 302, 307, and 308 redirects into 206 resume."""
        payload = bytes(((i * 13 + 3) & 0xFF) for i in range(4096))
        expected_sha = sha256_bytes(payload)

        with _RedirectingReleaseServer() as origin_srv, _RedirectingReleaseServer() as cdn_srv:
            cdn_srv.add_file("/final/artifact.bin", payload)
            for code in (301, 302, 307, 308):
                origin_srv.add_redirect(
                    f"/old-{code}/artifact.bin",
                    code,
                    f"{cdn_srv.base_url}/final/artifact.bin",
                )

            with tempfile.TemporaryDirectory(prefix="maya-redir-range-") as td:
                for code in (301, 302, 307, 308):
                    with self.subTest(status=code):
                        dest = Path(td) / f"artifact-{code}.bin"
                        part = dest.with_name(dest.name + ".part")
                        part.write_bytes(payload[:1500])
                        cdn_srv.requests.clear()

                        res = download_file(
                            f"{origin_srv.base_url}/old-{code}/artifact.bin",
                            dest,
                            expected_sha,
                            config=DownloadConfig(max_retries=1, backoff_base=0.0),
                        )
                        self.assertEqual(res.resumed_from, 1500)
                        self.assertEqual(res.size_bytes, len(payload))
                        self.assertEqual(dest.read_bytes(), payload)
                        self.assertEqual(res.url, f"{cdn_srv.base_url}/final/artifact.bin")
                        self.assertEqual(len(cdn_srv.requests), 1)
                        self.assertEqual(cdn_srv.requests[0]["headers"].get("range"), "bytes=1500-")

    def test_cross_origin_strips_sensitive_headers_same_origin_keeps_them(self) -> None:
        """Cross-origin redirects strip Authorization/Cookie; same-origin preserves them."""
        body = b'{"ok": true}'
        with _RedirectingReleaseServer() as srv_a, _RedirectingReleaseServer() as srv_b:
            srv_a.add_file("/same-target", body, "application/json")
            srv_a.add_redirect("/same-hop", 307, "/same-target")
            srv_a.add_redirect("/cross-hop", 302, f"{srv_b.base_url}/cross-target")
            srv_b.add_file("/cross-target", body, "application/json")

            cfg = DownloadConfig(max_retries=0)
            hdrs = {
                "User-Agent": "maya-test/1.0",
                "Authorization": "Bearer secret-token",
                "Cookie": "sid=abc",
                "Proxy-Authorization": "Basic xyz",
                "Range": "bytes=0-",
            }

            resp_same, url_same = open_url_with_redirects(
                f"{srv_a.base_url}/same-hop", headers=hdrs, config=cfg
            )
            with resp_same:
                self.assertEqual(resp_same.read(), body)
            self.assertEqual(url_same, f"{srv_a.base_url}/same-target")
            same_req = [r for r in srv_a.requests if r["path"] == "/same-target"][-1]
            self.assertEqual(same_req["headers"].get("authorization"), "Bearer secret-token")
            self.assertEqual(same_req["headers"].get("cookie"), "sid=abc")
            self.assertEqual(same_req["headers"].get("range"), "bytes=0-")

            resp_cross, url_cross = open_url_with_redirects(
                f"{srv_a.base_url}/cross-hop", headers=hdrs, config=cfg
            )
            with resp_cross:
                self.assertEqual(resp_cross.read(), body)
            self.assertEqual(url_cross, f"{srv_b.base_url}/cross-target")
            cross_req = srv_b.requests[-1]
            self.assertNotIn("authorization", cross_req["headers"])
            self.assertNotIn("proxy-authorization", cross_req["headers"])
            self.assertNotIn("cookie", cross_req["headers"])
            self.assertEqual(cross_req["headers"].get("user-agent"), "maya-test/1.0")
            self.assertEqual(cross_req["headers"].get("range"), "bytes=0-")

    def test_redirect_security_blocks_loops_hop_limits_bad_schemes_and_downgrade(self) -> None:
        """Loops, hop limits, disallowed schemes, missing Location, and HTTPS->HTTP downgrade fail closed."""
        with _RedirectingReleaseServer() as srv:
            base = srv.base_url
            srv.add_redirect("/loop-a", 301, "/loop-b")
            srv.add_redirect("/loop-b", 308, "/loop-a")
            srv.add_redirect("/chain-0", 302, "/chain-1")
            srv.add_redirect("/chain-1", 302, "/chain-2")
            srv.add_redirect("/chain-2", 302, "/chain-3")
            srv.add_redirect("/chain-3", 302, "/chain-4")
            srv.add_file("/chain-4", b'{"ok":true}', "application/json")
            srv.add_redirect("/to-file", 301, "file:///etc/passwd")
            srv.add_redirect("/to-ftp", 302, "ftp://example.invalid/file.zip")
            srv.add_redirect("/missing-loc", 308, None)

            cfg = DownloadConfig(max_retries=0, backoff_base=0.0, max_redirects=3)

            with self.assertRaisesRegex(DownloadError, "redirect loop"):
                fetch_json(f"{base}/loop-a", config=cfg)

            with self.assertRaisesRegex(DownloadError, "too many redirects"):
                fetch_json(f"{base}/chain-0", config=cfg)

            # With max_redirects=4, the 4-hop chain succeeds cleanly.
            parsed, final_url = fetch_json(
                f"{base}/chain-0",
                config=DownloadConfig(max_retries=0, backoff_base=0.0, max_redirects=4),
            )
            self.assertEqual(parsed, {"ok": True})
            self.assertEqual(final_url, f"{base}/chain-4")

            with self.assertRaisesRegex(DownloadError, "disallowed redirect URL scheme"):
                fetch_json(f"{base}/to-file", config=cfg)

            with self.assertRaisesRegex(DownloadError, "disallowed redirect URL scheme"):
                fetch_json(f"{base}/to-ftp", config=cfg)

            with self.assertRaisesRegex(DownloadError, "missing Location"):
                fetch_json(f"{base}/missing-loc", config=cfg)

            # HTTPS -> HTTP downgrade must be blocked by default using a mock opener.
            class _DowngradeOpener(urllib.request.OpenerDirector):
                def open(self, fullurl: Any, data: Any = None, timeout: Any = None) -> Any:
                    import email.message
                    hdrs = email.message.Message()
                    hdrs["Location"] = "http://downgraded.example/index.json"
                    raise urllib.error.HTTPError(
                        "https://github.com/mw00/project-maya/releases/latest/download/index.json",
                        301,
                        "Moved Permanently",
                        hdrs,
                        io.BytesIO(b""),
                    )

            with self.assertRaisesRegex(DownloadError, "HTTPS-to-HTTP redirect downgrade"):
                fetch_json(
                    "https://github.com/mw00/project-maya/releases/latest/download/index.json",
                    config=cfg,
                    opener=_DowngradeOpener(),
                )

            # Per-hop official repo_identity validator blocks redirects to private dev repos or rogue hosts.
            from maya_app.install.repo_identity import make_official_redirect_validator

            class _DevRedirectOpener(urllib.request.OpenerDirector):
                def open(self, fullurl: Any, data: Any = None, timeout: Any = None) -> Any:
                    import email.message
                    hdrs = email.message.Message()
                    hdrs["Location"] = "https://github.com/example-org/private-dev/releases/latest/download/index.json"
                    raise urllib.error.HTTPError(
                        "https://github.com/mw00/project-maya/releases/latest/download/index.json",
                        308,
                        "Permanent Redirect",
                        hdrs,
                        io.BytesIO(b""),
                    )

            strict_cfg = DownloadConfig(
                allowed_schemes=("https",),
                max_retries=0,
                redirect_validator=make_official_redirect_validator(),
            )
            with self.assertRaisesRegex(DownloadError, "blocked HTTP 308 redirect"):
                fetch_json(
                    "https://github.com/mw00/project-maya/releases/latest/download/index.json",
                    config=strict_cfg,
                    opener=_DevRedirectOpener(),
                )


if __name__ == "__main__":
    unittest.main()
