#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Dedicated unit tests for v2.0.0 prep cutover, dual retirement modes, URL audit, and dryrun helpers."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT, REPO_ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from tools import check_legacy_retirement as gate  # noqa: E402
from tools import maya_core_cutover as cutover  # noqa: E402
from tools import maya_core_release_dryrun as dryrun  # noqa: E402


class TestDualRetirementAndUrlAudit(unittest.TestCase):
    def test_retain_out_of_scope_catches_glm_files_and_qwen4moe_token(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-ret-retain-") as td:
            root = Path(td)
            (root / "src" / "core").mkdir(parents=True)
            (root / "src" / "core" / "glm_model.cu").write_text("// legacy glm\n", encoding="utf-8")
            (root / "src" / "mm3").mkdir(parents=True)
            (root / "src" / "mm3" / "main.cpp").write_text("int main(){return 0;}\n", encoding="utf-8")
            (root / "maya.py").write_text('RETIRED = "maya-qwen4moe"\nRETAINED = "maya-mm3"\n', encoding="utf-8")

            findings = gate.check_retired(root, ["all"], mode="retain-out-of-scope")
            kinds = {(f["model"], f["kind"], f["match"]) for f in findings}
            self.assertIn(("glm53", "legacy_file_exists", "src/core/glm_model.cu"), kinds)
            self.assertIn(("qwen4moe", "legacy_reference", "maya-qwen4moe"), kinds)
            # Retained out-of-scope mm3 must NOT be flagged in retain-out-of-scope mode.
            self.assertFalse(any("mm3" in str(f) for f in findings))

    def test_full_1a_mode_catches_all_legacy_dirs_bins_and_codename(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-ret-1a-") as td:
            root = Path(td)
            (root / "src" / "mm3").mkdir(parents=True)
            (root / "src" / "mm3" / "main.cpp").write_text("int main(){return 0;}\n", encoding="utf-8")
            (root / "src" / "ling").mkdir(parents=True)
            (root / "CMakeLists.txt").write_text(
                "add_executable(maya-mm3 src/mm3/main.cpp)\n"
                f"# legacy {gate.LEGACY_CODENAME} option\n",
                encoding="utf-8",
            )
            findings = gate.check_retired(root, ["all"], mode="full-1a")
            kinds = {(f["kind"], f["match"]) for f in findings}
            self.assertIn(("legacy_dir_exists", "src/mm3"), kinds)
            self.assertIn(("legacy_dir_exists", "src/ling"), kinds)
            self.assertIn(("legacy_reference", "maya-mm3"), kinds)
            self.assertIn(("legacy_codename", "str" + "ata"), kinds)

    def test_full_1a_mode_passes_on_clean_tree(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-ret-1a-clean-") as td:
            root = Path(td)
            (root / "maya-core").mkdir()
            (root / "maya-core" / "q4_main.cpp").write_text("int main() { return 0; }\n", encoding="utf-8")
            (root / "CMakeLists.txt").write_text("add_executable(maya-core maya-core/q4_main.cpp)\n", encoding="utf-8")
            (root / "CHANGELOG.md").write_text("Historical release notes archived.\n", encoding="utf-8")
            findings = gate.check_retired(root, ["all"], mode="full-1a")
            self.assertEqual(findings, [])

    def test_full_1a_scans_all_names_and_bytes_including_the_gate(self) -> None:
        word = "StR" + "aTa"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            forbidden = {"CHANGELOG.md", "tools/check_legacy_retirement.py", "docs/history.md",
                         "third_party/fixture.bin", "maya_app/registry.py", "data/unusual.extension"}
            for rel in forbidden:
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"\0" + word.encode())
            (root / (word + ".asset")).touch()
            (root / "MAYA-DD.exe").touch()
            (root / "MAYA-MM3.exe").touch()
            hits = gate.check_retired(root, ["all"], mode="full-1a")
            self.assertEqual({h["file"] for h in hits if h["kind"] == "legacy_codename"}, forbidden)
            self.assertEqual({h["file"] for h in hits if h["kind"] == "legacy_codename_path"}, {word + ".asset"})
            self.assertEqual({h["file"] for h in hits if h["kind"] == "legacy_binary"}, {"MAYA-MM3.exe"})

    def test_project_maya_url_audit_core_and_all_scopes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-url-audit-") as td:
            root = Path(td)
            (root / "maya_app").mkdir()
            (root / "maya_app" / "cfg.py").write_text(
                'REPO = "https://github.com/mw00/project-maya"\n', encoding="utf-8"
            )
            (root / "README.md").write_text(
                "Clone https://github.com/mw00/project-maya.git\n", encoding="utf-8"
            )
            core_hits = gate.check_project_maya_urls(root, url_scope="core")
            all_hits = gate.check_project_maya_urls(root, url_scope="all")
            self.assertEqual({f["file"] for f in core_hits}, {"maya_app/cfg.py"})
            self.assertEqual({f["file"] for f in all_hits}, {"maya_app/cfg.py", "README.md"})

            # After rename to MayaEngine, both scopes report 0 hits.
            (root / "maya_app" / "cfg.py").write_text(
                'REPO = "https://github.com/mw00/MayaEngine"\n', encoding="utf-8"
            )
            (root / "README.md").write_text(
                "Clone https://github.com/mw00/MayaEngine.git\n", encoding="utf-8"
            )
            self.assertEqual(gate.check_project_maya_urls(root, url_scope="core"), [])
            self.assertEqual(gate.check_project_maya_urls(root, url_scope="all"), [])

    def test_hygiene_optional_docs_and_cpp_scans(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-hyg-opt-") as td:
            root = Path(td)
            (root / "docs" / "maya-core").mkdir(parents=True)
            (root / "tests" / "maya-core").mkdir(parents=True)
            (root / "docs" / "maya-core" / "REPORT.md").write_text(
                "Binary at /home/ubuntu/project-maya-core/build/maya-core\n", encoding="utf-8"
            )
            (root / "tests" / "maya-core" / "sample_test.cpp").write_text(
                'const char* p = "/home/dev/models/test.gguf";\n', encoding="utf-8"
            )
            # L1 P1-04: when 0 default-scope files exist, check_hygiene fails closed with empty_scan_scope.
            empty_hits = gate.check_hygiene(root)
            self.assertEqual([h["kind"] for h in empty_hits], ["empty_scan_scope"])

            # Once at least one clean default-scope file exists, default scan is clean while optional scopes catch hits.
            (root / "maya_app").mkdir(parents=True)
            (root / "maya_app" / "__init__.py").write_text('__version__ = "2.0.0"\n', encoding="utf-8")
            self.assertEqual(gate.check_hygiene(root), [])
            doc_hits = gate.check_hygiene(root, include_docs=True)
            self.assertEqual(len(doc_hits), 1)
            cpp_hits = gate.check_hygiene(root, include_cpp_tests=True)
            self.assertEqual(len(cpp_hits), 1)

            # P2-01: single-backslash Windows path and maya-core/ C++ files are caught by default.
            (root / "maya-core").mkdir(parents=True)
            win_single = "C:" + "\\Users" + "\\alice\\models\\m.gguf"
            (root / "maya-core" / "sample.cpp").write_text(f'const char* p = "{win_single}";\n', encoding="utf-8")
            core_cpp_hits = gate.check_hygiene(root)
            self.assertEqual(len(core_cpp_hits), 1)
            self.assertEqual(core_cpp_hits[0]["file"], "maya-core/sample.cpp")


class TestCutoverRetirementPlansAndDocGuards(unittest.TestCase):
    def test_cutover_retirement_plans_both_modes(self) -> None:
        retain = cutover.get_retirement_plan("retain-out-of-scope")
        full = cutover.get_retirement_plan("full-1a")
        self.assertFalse(retain["retires_all_legacy_engines"])
        self.assertEqual(len(retain["preserved_out_of_scope_models"]), 5)
        self.assertTrue(full["retires_all_legacy_engines"])
        self.assertTrue(full["zero_" + gate.LEGACY_CODENAME + "_codename_gate"])
        self.assertEqual(len(full["target_src_dirs"]), 16)
        self.assertEqual(full["preserved_out_of_scope_models"], [])

        rep = cutover.build_status_report(retirement_mode="full-1a")
        self.assertEqual(rep["retirement_plan"]["mode"], "full-1a")
        self.assertEqual(rep["ready_count"], 0)
        self.assertEqual(cutover.validate_cutover_json(rep), [])

    def test_validate_parity_records_rejects_em_and_en_dashes(self) -> None:
        parity_path = REPO_ROOT / "docs" / "maya-core" / "CUTOVER_PARITY_RECORDS.md"
        clean_text = parity_path.read_text(encoding="utf-8")
        self.assertEqual(cutover.validate_parity_records_markdown(clean_text), [])
        errs_em = cutover.validate_parity_records_markdown(clean_text + "\nBad \u2014 dash\n")
        self.assertTrue(any("em/en dashes" in e for e in errs_em))
        errs_en = cutover.validate_parity_records_markdown(clean_text + "\nBad \u2013 dash\n")
        self.assertTrue(any("em/en dashes" in e for e in errs_en))

    def test_cli_retirement_mode_json(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools" / "maya_core_cutover.py"), "--json", "--retirement-mode", "full-1a"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["retirement_plan"]["mode"], "full-1a")
        self.assertEqual(payload["ready_count"], 0)


class TestDryRunCrossPlatformAndRedirectHelpers(unittest.TestCase):
    def test_platform_naming_and_pack_inference(self) -> None:
        self.assertEqual(dryrun._exe_name_for_platform("windows-x86_64"), "maya-core.exe")
        self.assertEqual(dryrun._exe_name_for_platform("linux-x86_64"), "maya-core")
        self.assertEqual(dryrun._pack_lib_name("sycl", "windows-x86_64"), "maya-backend-sycl.dll")
        self.assertEqual(dryrun._pack_lib_name("sycl", "linux-x86_64"), "maya-backend-sycl.so")
        self.assertEqual(dryrun._pack_lib_name("metal", "macos-arm64"), "maya-backend-metal.dylib")
        self.assertEqual(dryrun.infer_pack_id(Path("packs/sycl/maya-backend-sycl.dll")), "sycl")
        self.assertEqual(dryrun.infer_pack_id(Path("packs/cuda12/maya-backend-cuda12.dll")), "cuda12")
        self.assertEqual(dryrun.infer_pack_id(Path("packs/cuda13/maya-backend-cuda13.so")), "cuda13")

    def test_dryrun_fetch_and_download_follow_308_and_preserve_range(self) -> None:
        payload = bytes(((i * 17 + 9) & 0xFF) for i in range(2048))
        expected_sha = dryrun.sha256_bytes(payload)
        index_bytes = json.dumps({"schema": 1, "version": "2.0.0"}).encode("utf-8")
        seen_ranges: list[Optional[str]] = []

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/mw00/project-maya/index.json":
                    self.send_response(308)
                    self.send_header("Location", "/mw00/MayaEngine/index.json")
                    self.send_header("Content-Length", "0")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    return
                if self.path == "/mw00/MayaEngine/index.json":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(index_bytes)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(index_bytes)
                    return
                if self.path == "/mw00/project-maya/asset.zip":
                    self.send_response(301)
                    self.send_header("Location", "/mw00/MayaEngine/asset.zip")
                    self.send_header("Content-Length", "0")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    return
                if self.path == "/mw00/MayaEngine/asset.zip":
                    rh = self.headers.get("Range")
                    seen_ranges.append(rh)
                    if rh and rh.startswith("bytes="):
                        start = int(rh.split("=", 1)[1].split("-", 1)[0])
                        body = payload[start:]
                        self.send_response(206)
                        self.send_header("Content-Range", f"bytes {start}-{len(payload) - 1}/{len(payload)}")
                        self.send_header("Content-Length", str(len(body)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(body)
                        return
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                if self.path == "/loop":
                    self.send_response(302)
                    self.send_header("Location", "/loop")
                    self.send_header("Content-Length", "0")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        host, port = srv.server_address[:2]
        base = f"http://{host}:{port}"
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            doc = dryrun.fetch_json_loopback(f"{base}/mw00/project-maya/index.json")
            self.assertEqual(doc["version"], "2.0.0")

            with tempfile.TemporaryDirectory(prefix="maya-dryrun-redir-") as td:
                dest = Path(td) / "asset.zip"
                part = dest.with_name(dest.name + ".part")
                part.write_bytes(payload[:700])
                res = dryrun.download_with_resume(
                    f"{base}/mw00/project-maya/asset.zip",
                    dest,
                    expected_sha,
                )
                self.assertTrue(res["resumed"])
                self.assertEqual(res["resumed_from"], 700)
                self.assertEqual(res["url"], f"{base}/mw00/MayaEngine/asset.zip")
                self.assertEqual(dest.read_bytes(), payload)
                self.assertEqual(seen_ranges, ["bytes=700-"])

            with self.assertRaises(dryrun.DownloadError):
                dryrun.fetch_json_loopback(f"{base}/loop")
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=5.0)


if __name__ == "__main__":
    unittest.main()
