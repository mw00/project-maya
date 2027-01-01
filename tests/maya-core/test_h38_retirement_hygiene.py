#!/usr/bin/env python3
# Spec: docs/maya-core/spec/contract-gates.md
# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/contract-gates.md
"""Unit & planted-fault tests for Task H38: Cutover Retirement & Clean-Tree Hygiene Gate."""

from __future__ import annotations

import codecs
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import check_legacy_retirement as gate  # noqa: E402

VERSION = (REPO_ROOT / "VERSION").read_text(encoding="utf-8").strip()
_TEST_RETIRED_CODENAME = codecs.decode("fgengn", "rot_13")
_TEST_LEGACY_SLUG = "project-" + "maya"


class TestH38RetirementHygiene(unittest.TestCase):
    def test_live_repo_hygiene_clean(self) -> None:
        """Active maya_app/, tools/maya_core_*.py, and tests/maya-core/test_h*.py have 0 hardcoded home paths."""
        findings = gate.check_hygiene(REPO_ROOT)
        self.assertEqual(findings, [], f"unexpected hardcoded home paths: {findings}")

    def test_h30_test_has_no_hardcoded_home_paths(self) -> None:
        h30_path = REPO_ROOT / "tests" / "maya-core" / "test_h30_maya_app_e2e.py"
        self.assertTrue(h30_path.is_file(), "expected test_h30_maya_app_e2e.py in tree")
        text = h30_path.read_text(encoding="utf-8")
        self.assertNotIn("/home/ubuntu/", text)
        self.assertIn("MAYA_CORE_BIN", text)
        self.assertIn("MAYA_TEST_TINY_GGUF", text)

    def test_hygiene_catches_planted_home_paths(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "maya_app").mkdir()
            (root / "tests" / "maya-core").mkdir(parents=True)
            (root / "maya_app" / "bad_unix.py").write_text(
                'BIN = "/home/devuser/project-maya-core/build/maya-core"\n', encoding="utf-8"
            )
            (root / "tests" / "maya-core" / "test_h99_bad.py").write_text(
                'BIN = "C:/Users/alice/maya-core.exe"\n', encoding="utf-8"
            )
            findings = gate.check_hygiene(root)
            self.assertEqual(len(findings), 2)
            files = {f["file"] for f in findings}
            self.assertEqual(files, {"maya_app/bad_unix.py", "tests/maya-core/test_h99_bad.py"})

    def test_retirement_gate_catches_planted_legacy_leftovers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "src" / "hy4").mkdir(parents=True)
            (root / "src" / "hy4" / "main.cpp").write_text("int main() { return 0; }\n", encoding="utf-8")
            (root / "CMakeLists.txt").write_text(
                "add_executable(maya-ds4 src/ds4/main.cpp)\n"
                "add_executable(maya-mm3 src/mm3/main.cpp)\n",
                encoding="utf-8",
            )
            (root / "maya.py").write_text(
                'LEGACY = ["maya-ik2", "maya-ling"]\n', encoding="utf-8"
            )
            findings = gate.check_retired(root, ["hy4", "ds4", "ik2"])
            models_found = {f["model"] for f in findings}
            kinds_found = {f["kind"] for f in findings}
            self.assertEqual(models_found, {"hy4", "ds4", "ik2"})
            self.assertIn("legacy_dir_exists", kinds_found)
            self.assertIn("legacy_reference", kinds_found)

    def test_retirement_gate_clean_after_deletion_keeps_out_of_scope(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Retained out-of-scope legacy trees MUST remain allowed!
            for retained in ("mm3", "ling", "qwen38"):
                (root / "src" / retained).mkdir(parents=True)
                (root / "src" / retained / "main.cpp").write_text("int main() { return 0; }\n", encoding="utf-8")
            (root / "CMakeLists.txt").write_text(
                "add_executable(maya-core maya-core/q4_main.cpp)\n"
                "add_executable(maya-mm3 src/mm3/main.cpp)\n"
                "add_executable(maya-ling src/ling/main.cpp)\n"
                "add_executable(maya-qwen38 src/qwen38/main.cpp)\n",
                encoding="utf-8",
            )
            (root / "docs" / "maya-core").mkdir(parents=True)
            # Historical docs mentioning retired binary names are allowed.
            (root / "docs" / "maya-core" / "CHANGELOG.md").write_text(
                "Retired maya-hy4, maya-ds4, maya-ik2, maya-nemochonk, maya-glm53, maya-qwen4.\n",
                encoding="utf-8",
            )
            findings = gate.check_retired(root, ["all"])
            self.assertEqual(findings, [], f"expected 0 hits on clean post-retirement tree: {findings}")

    def test_cli_json_exit_codes(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools" / "check_legacy_retirement.py"), "--check-hygiene", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        data = json.loads(proc.stdout)
        self.assertTrue(data["passed"])
        self.assertEqual(data["hygiene_findings"], [])

    def test_retain_out_of_scope_catches_glm_files_and_qwen4moe_preserving_mm3(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "src" / "core").mkdir(parents=True)
            (root / "src" / "core" / "glm_model.cu").write_text("// legacy glm\n", encoding="utf-8")
            (root / "src" / "mm3").mkdir(parents=True)
            (root / "src" / "mm3" / "main.cpp").write_text("int main(){return 0;}\n", encoding="utf-8")
            (root / "maya.py").write_text('RETIRED = "maya-qwen4moe.exe"\nRETAINED = "maya-mm3"\n', encoding="utf-8")

            findings = gate.check_retired(root, ["all"], mode="retain-out-of-scope")
            kinds = {(f["model"], f["kind"], f["match"].lower()) for f in findings}
            self.assertIn(("glm53", "legacy_file_exists", "src/core/glm_model.cu"), kinds)
            self.assertIn(("qwen4moe", "legacy_reference", "maya-qwen4moe.exe"), kinds)
            self.assertFalse(any("mm3" in str(f) for f in findings))

    def test_full_1a_catches_dirs_extra_roots_windows_exe_mixed_case_and_codename(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "src" / "mm3").mkdir(parents=True)
            (root / "include" / "maya").mkdir(parents=True)
            (root / "serve").mkdir(parents=True)
            (root / "maya_app" / "web").mkdir(parents=True)
            (root / "maya_app" / "web" / "app.js").write_text(
                f'// legacy {_TEST_RETIRED_CODENAME.upper()} helper\nconst bin = "MAYA-METAL.exe";\n',
                encoding="utf-8",
            )
            (root / "packaging" / "windows").mkdir(parents=True)
            (root / "packaging" / "windows" / "MayaEngine.iss").write_text(
                'Source: "maya-glm.exe"; DestDir: "{app}"\n', encoding="utf-8"
            )
            (root / ".gitignore").write_text("maya-qwen.exe\n", encoding="utf-8")

            findings = gate.check_retired(root, ["all"], mode="full-1a")
            files = {f["file"] for f in findings}
            kinds = {f["kind"] for f in findings}
            self.assertIn("src/mm3", files)
            self.assertIn("include/maya", files)
            self.assertIn("serve", files)
            self.assertIn("maya_app/web/app.js", files)
            self.assertIn("packaging/windows/MayaEngine.iss", files)
            self.assertIn(".gitignore", files)
            self.assertIn("legacy_codename", kinds)
            self.assertIn("legacy_reference", kinds)

    def test_full_1a_distinguishes_ds4_profile_directory_from_executables(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "policy.cpp").write_text(
                'std::filesystem::create_directories(dir / "maya-ds4");\n'
                'auto profile = dir / "maya-ds4" / "expert-profile.bin";\n'
                'run("maya-ds4"); // maya-ds4/expert-profile.bin\n'
                'run("maya-ds4.exe");\n',
                encoding="utf-8",
            )
            findings = gate.check_retired(root, ["all"], mode="full-1a")
            self.assertEqual([(f["line"], f["match"]) for f in findings], [(3, "maya-ds4"), (4, "maya-ds4.exe")])

    def test_legacy_slug_url_audit_and_neutral_cli_alias(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "maya_app" / "web").mkdir(parents=True)
            (root / "maya_app" / "web" / "index.html").write_text(
                f'<a href="https://github.com/mw00/{_TEST_LEGACY_SLUG}">Old</a>\n', encoding="utf-8"
            )
            (root / "README.md").write_text(
                f"git clone https://github.com/mw00/{_TEST_LEGACY_SLUG}.git\n", encoding="utf-8"
            )
            core_hits = gate.check_project_maya_urls(root, url_scope="core")
            all_hits = gate.check_project_maya_urls(root, url_scope="all")
            self.assertEqual({f["file"] for f in core_hits}, {"maya_app/web/index.html"})
            self.assertEqual({f["file"] for f in all_hits}, {"maya_app/web/index.html", "README.md"})

            # Neutral CLI flag alias works identically.
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "tools" / "check_legacy_retirement.py"),
                    "--root",
                    str(root),
                    "--check-legacy-slug-urls",
                    "--url-scope",
                    "all",
                    "--no-hygiene",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 1)
            rep = json.loads(proc.stdout)
            self.assertTrue(rep["project_maya_urls_checked"])
            self.assertEqual(len(rep["project_maya_url_findings"]), 2)

    def test_vacuous_retirement_mode_without_check_retired_rejected(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "tools" / "check_legacy_retirement.py"),
                "--retirement-mode",
                "full-1a",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("--retirement-mode requires --check-retired", proc.stderr)

    def test_release_mode_fails_on_partially_missing_mandatory_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for rel_d in gate.RELEASE_MANDATORY_DIRS:
                (root / rel_d).mkdir(parents=True, exist_ok=True)
            for rel_f in gate.RELEASE_MANDATORY_FILES:
                (root / rel_f).write_text("ok\n", encoding="utf-8")
            (root / "maya_app" / "__init__.py").write_text("# clean\n", encoding="utf-8")

            # Removing a single mandatory directory (docs/maya-core) must report missing_mandatory_input!
            (root / "docs" / "maya-core").rmdir()
            partial = gate.check_hygiene(root, release_mode=True)
            missing_docs = [f for f in partial if f["kind"] == "missing_mandatory_input" and "docs/maya-core" in f["file"]]
            self.assertTrue(missing_docs, partial)

    def test_package_dir_scan_catches_remnants_and_passes_clean_payload(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pkg = Path(td) / "pkg"
            (pkg / "app" / "web").mkdir(parents=True)
            (pkg / "app" / "__init__.py").write_text('REPO = "mw00/MayaEngine"\n', encoding="utf-8")
            (pkg / "app" / "web" / "index.html").write_text("<h1>MayaEngine</h1>\n", encoding="utf-8")
            self.assertEqual(gate.check_package_dir(pkg), [])

            # Plant a retired serve/ file, codename, URL, and home path inside unpacked payload.
            (pkg / "serve").mkdir()
            (pkg / "serve" / "old.py").write_text(
                f'X = "/home/dev/x"\nY = "{_TEST_RETIRED_CODENAME}"\nZ = "mw00/{_TEST_LEGACY_SLUG}"\n',
                encoding="utf-8",
            )
            bad = gate.check_package_dir(pkg)
            kinds = {f["kind"] for f in bad}
            self.assertIn("package_legacy_dir", kinds)
            self.assertIn("package_hardcoded_home_path", kinds)
            self.assertIn("package_legacy_codename", kinds)
            self.assertIn("package_stale_legacy_repo_url", kinds)

    def test_full_1a_combined_cli_json_schema_on_clean_tree(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "maya-core").mkdir()
            (root / "maya-core" / "q4_main.cpp").write_text("int main() { return 0; }\n", encoding="utf-8")
            (root / "maya_app").mkdir()
            (root / "maya_app" / "__init__.py").write_text('REPO = "mw00/MayaEngine"\n', encoding="utf-8")
            (root / "CMakeLists.txt").write_text("add_executable(maya-core maya-core/q4_main.cpp)\n", encoding="utf-8")

            cmd = [
                sys.executable,
                str(REPO_ROOT / "tools" / "check_legacy_retirement.py"),
                f"--root={root}",
                "--check-retired=all",
                "--retirement-mode=full-1a",
                "--check-hygiene",
                "--check-legacy-slug-urls",
                "--url-scope=all",
                "--json",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            rep = json.loads(proc.stdout)
            self.assertTrue(rep["passed"])
            self.assertEqual(set(rep["retired_models_checked"]), set(gate.RETIREMENT_SPECS.keys()))
            self.assertEqual(rep["retirement_mode"], "full-1a")
            self.assertTrue(rep["hygiene_checked"])
            self.assertTrue(rep["project_maya_urls_checked"])
            self.assertEqual(rep["url_scope"], "all")
            self.assertEqual(rep["hygiene_findings"], [])
            self.assertEqual(rep["retired_findings"], [])
            self.assertEqual(rep["project_maya_url_findings"], [])
            self.assertGreater(rep["scanned_files"], 0)

    def test_p201_r4_independent_mandatory_prerequisite_removals(self) -> None:
        """P2-01: Remove EACH mandatory release prerequisite independently and verify exact failure kind."""
        import shutil
        import zipfile
        from maya_app.resources import REQUIRED_MODEL_MANIFESTS, REQUIRED_WEB_RESOURCES

        def _make_complete_tree(root: Path) -> Path:
            for d in ("maya_app", "packaging", "docs/maya-core", "maya-core", "tests/maya-core"):
                (root / d).mkdir(parents=True, exist_ok=True)
            for fn in (
                "START-MAYA.bat",
                "maya.sh",
                "setup.sh",
                "pyproject.toml",
                "VERSION",
                "docs/maya-core/CUTOVER_PARITY_RECORDS.md",
                "docs/maya-core/LEGACY_RETIREMENT_CHECKLIST.md",
            ):
                src = REPO_ROOT / fn
                if src.is_file():
                    dst = root / fn
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
            shutil.copytree(REPO_ROOT / "maya_app", root / "maya_app", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copytree(REPO_ROOT / "packaging", root / "packaging", dirs_exist_ok=True)
            (root / "maya-core" / "stub.cpp").write_text("int main() { return 0; }\n", encoding="utf-8")
            (root / "tests" / "maya-core" / "test_stub.cpp").write_text("int main() { return 0; }\n", encoding="utf-8")
            (root / "tests" / "maya-core" / "test_stub.py").write_text("assert True\n", encoding="utf-8")

            import base64
            import hashlib
            from unittest import mock

            whl = root / f"maya_engine-{VERSION}-py3-none-any.whl"
            di = f"maya_engine-{VERSION}.dist-info"
            rec_rows: list[str] = []
            with zipfile.ZipFile(whl, "w") as zf:
                for pyf in sorted((root / "maya_app").rglob("*")):
                    if pyf.is_file() and "__pycache__" not in pyf.parts:
                        arc = pyf.relative_to(root).as_posix()
                        data = pyf.read_bytes()
                        zf.writestr(arc, data)
                        h_b64 = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
                        rec_rows.append(f"{arc},sha256={h_b64},{len(data)}")
                meta_b = f"Metadata-Version: 2.1\nName: maya-engine\nVersion: {VERSION}\n".encode("utf-8")
                whl_b = b"Wheel-Version: 1.0\nGenerator: bdist_wheel\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
                ep_b = b"[console_scripts]\nmaya = maya_app.launch:main\nmaya-cli = maya_app.cli:main\n\n[gui_scripts]\nmaya-gui = maya_app.launch:gui_main\n"
                for m_arc, m_b in ((f"{di}/METADATA", meta_b), (f"{di}/WHEEL", whl_b), (f"{di}/entry_points.txt", ep_b)):
                    zf.writestr(m_arc, m_b)
                    h_b64 = base64.urlsafe_b64encode(hashlib.sha256(m_b).digest()).rstrip(b"=").decode("ascii")
                    rec_rows.append(f"{m_arc},sha256={h_b64},{len(m_b)}")
                rec_rows.append(f"{di}/RECORD,,")
                zf.writestr(f"{di}/RECORD", ("\n".join(rec_rows) + "\n").encode("utf-8"))
            return whl

        with tempfile.TemporaryDirectory() as td:
            from unittest import mock
            from maya_app.install import crypto, release_index as ri

            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            plat = ri.current_platform_id()
            url_base = f"https://github.com/mw00/MayaEngine/releases/download/v{VERSION}"

            base = Path(td) / "clean"
            whl = _make_complete_tree(base)

            # Build real matching staged_release_dir + native-magic core_bin + installed_tree tied to one release (A16 / L1 P1-05).
            staged_dir = Path(td) / "staged"
            staged_dir.mkdir()
            core_stub = Path(td) / "maya-core"
            core_stub.write_bytes(b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56)
            core_stub.chmod(0o755)
            core_zip = staged_dir / f"maya-core-{VERSION}-{plat}.zip"
            with zipfile.ZipFile(core_zip, "w") as zf:
                zf.writestr("maya-core", core_stub.read_bytes())
                zf.writestr("core_manifest.json", json.dumps({"schema": 1, "version": VERSION, "entrypoint": "maya-core"}))
            app_zip = staged_dir / f"maya-app-{VERSION}-{plat}.zip"
            with zipfile.ZipFile(app_zip, "w") as zf:
                zf.writestr(f"app/{whl.name}", whl.read_bytes())

            raw_idx = {
                "schema": 2,
                "channel": "production",
                "dry_run": False,
                "version": VERSION,
                "platform": plat,
                "module_abi": {"major": 1, "minor": 0},
                "backend_abi_major": 1,
                "abi_semver": "1.0.0",
                "repo": "mw00/MayaEngine",
                "repo_id": 1407997858,
                "core": {"latest": VERSION, VERSION: {"version": VERSION, "filename": core_zip.name, "entrypoint": "maya-core", "url": f"{url_base}/{core_zip.name}", "sha256": crypto.sha256_file(core_zip), "size": core_zip.stat().st_size}},
                "app": {"latest": VERSION, VERSION: {"version": VERSION, "filename": app_zip.name, "url": f"{url_base}/{app_zip.name}", "sha256": crypto.sha256_file(app_zip), "size": app_zip.stat().st_size}},
                "packs": {"cuda12": {"latest": VERSION, VERSION: {"version": VERSION, "backend_abi_major": 1, "url": f"{url_base}/p.zip", "sha256": "c" * 64, "size": 10}}},
                "modules": {
                    mid: {"latest": VERSION, VERSION: {"version": VERSION, "url": f"{url_base}/m-{mid}.zip", "sha256": "d" * 64, "size": 10}}
                    for mid in ("qwen4moe", "ik2", "hy4", "nemochonk", "glm53", "ds4")
                },
                "releases": {
                    VERSION: {
                        "core": VERSION,
                        "app": VERSION,
                        "packs": ["cuda12"],
                        "modules": {mid: VERSION for mid in ("qwen4moe", "ik2", "hy4", "nemochonk", "glm53", "ds4")},
                        "platform": plat,
                    }
                },
            }
            idx_path = staged_dir / "index.json"
            idx_path.write_text(json.dumps(crypto.sign_index(raw_idx, seed, key_id="maya-v2-test", force_pure_python=True)), encoding="utf-8")

            inst_tree = Path(td) / "installed_tree"
            with zipfile.ZipFile(whl, "r") as zf:
                for info in zf.infolist():
                    if info.filename.startswith("maya_app/"):
                        dst = inst_tree / "app" / info.filename
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.write_bytes(zf.read(info.filename))

            # Synthetic unpacked-wheel fixture (no install_manifest.json or managed data root): opt out of stage-release binding here.
            rel_kw = {
                "staged_release_dir": staged_dir,
                "installed_tree": inst_tree,
                "public_key": pub,
                "core_bin": core_stub,
                "require_stage_release_binding": False,
            }
            fake_ver_proc = subprocess.CompletedProcess([str(core_stub), "--version"], 0, f"maya-core {VERSION}\n", "")

            with mock.patch("tools.check_version_consistency.subprocess.run", return_value=fake_ver_proc):
                # Clean baseline passes (A16 + L1 P1-05: release_mode enforces full version gate + installed_tree digest match)
                self.assertEqual(gate.check_hygiene(base, release_mode=True, built_package=whl, **rel_kw), [])

                # 1. Missing built_package fails specifically with missing_built_package
                f_nopkg = gate.check_hygiene(base, release_mode=True, built_package=None, **rel_kw)
                self.assertEqual({f["kind"] for f in f_nopkg}, {"missing_built_package"})

                # 1b. Missing installed_tree fails specifically with missing_installed_tree (L1 P1-05)
                f_noinst = gate.check_hygiene(base, release_mode=True, built_package=whl, staged_release_dir=staged_dir, public_key=pub, core_bin=core_stub)
                self.assertEqual({f["kind"] for f in f_noinst}, {"missing_installed_tree"})

                # 2. Independent removal of docs/maya-core
                t_docs = Path(td) / "no_docs"
                w_docs = _make_complete_tree(t_docs)
                shutil.rmtree(t_docs / "docs" / "maya-core")
                f_docs = gate.check_hygiene(t_docs, release_mode=True, built_package=w_docs, **rel_kw)
                self.assertIn("missing_mandatory_input", {f["kind"] for f in f_docs})
                self.assertTrue(any("docs/maya-core" in f["file"] for f in f_docs))

                # 3. Independent removal of maya-core C++ tree
                t_cpp = Path(td) / "no_cpp"
                w_cpp = _make_complete_tree(t_cpp)
                shutil.rmtree(t_cpp / "maya-core")
                f_cpp = gate.check_hygiene(t_cpp, release_mode=True, built_package=w_cpp, **rel_kw)
                self.assertIn("missing_mandatory_input", {f["kind"] for f in f_cpp})
                self.assertTrue(any("maya-core" in f["file"] for f in f_cpp))

                # 4. Independent removal of packaging directory
                t_pack = Path(td) / "no_pack"
                w_pack = _make_complete_tree(t_pack)
                shutil.rmtree(t_pack / "packaging")
                f_pack = gate.check_hygiene(t_pack, release_mode=True, built_package=w_pack, **rel_kw)
                self.assertIn("missing_mandatory_input", {f["kind"] for f in f_pack})

                # 5. Independent removal of one packaged web asset
                t_web = Path(td) / "no_web"
                w_web = _make_complete_tree(t_web)
                (t_web / "maya_app" / "web" / REQUIRED_WEB_RESOURCES[0]).unlink()
                f_web = gate.check_hygiene(t_web, release_mode=True, built_package=w_web, **rel_kw)
                self.assertIn("missing_mandatory_input", {f["kind"] for f in f_web})
                self.assertTrue(any(REQUIRED_WEB_RESOURCES[0] in f["file"] for f in f_web))

                # 6. Independent removal of one model manifest
                t_mod = Path(td) / "no_mod"
                w_mod = _make_complete_tree(t_mod)
                (t_mod / "maya_app" / "resources" / "models" / REQUIRED_MODEL_MANIFESTS[0] / "manifest.json").unlink()
                f_mod = gate.check_hygiene(t_mod, release_mode=True, built_package=w_mod, **rel_kw)
                self.assertIn("missing_mandatory_input", {f["kind"] for f in f_mod})
                self.assertTrue(any(REQUIRED_MODEL_MANIFESTS[0] in f["file"] for f in f_mod))

                # 7. Built wheel missing a web asset fails incomplete_built_package even when tree is complete
                bad_whl = Path(td) / "bad.whl"
                with zipfile.ZipFile(bad_whl, "w") as zf:
                    for pyf in (base / "maya_app").rglob("*"):
                        if pyf.is_file() and "__pycache__" not in pyf.parts:
                            rel = pyf.relative_to(base).as_posix()
                            if rel == f"maya_app/web/{REQUIRED_WEB_RESOURCES[0]}":
                                continue
                            zf.write(pyf, rel)
                    zf.writestr(f"maya_engine-{VERSION}.dist-info/METADATA", f"Metadata-Version: 2.1\nName: maya-engine\nVersion: {VERSION}\n")
                    zf.writestr(f"maya_engine-{VERSION}.dist-info/entry_points.txt", "[console_scripts]\nmaya = maya_app.launch:main\nmaya-cli = maya_app.cli:main\n[gui_scripts]\nmaya-gui = maya_app.launch:gui_main\n")
                f_bwhl = gate.check_hygiene(base, release_mode=True, built_package=bad_whl, **rel_kw)
                self.assertIn("incomplete_built_package", {f["kind"] for f in f_bwhl})

                # 8. Built wheel with wrong METADATA Version fails version_mismatch
                bad_ver_whl = Path(td) / "badver.whl"
                with zipfile.ZipFile(bad_ver_whl, "w") as zf:
                    for pyf in (base / "maya_app").rglob("*"):
                        if pyf.is_file() and "__pycache__" not in pyf.parts:
                            zf.write(pyf, pyf.relative_to(base).as_posix())
                    zf.writestr("maya_engine-1.9.9.dist-info/METADATA", "Metadata-Version: 2.1\nName: maya-engine\nVersion: 1.9.9\n")
                    zf.writestr("maya_engine-1.9.9.dist-info/entry_points.txt", "[console_scripts]\nmaya = maya_app.launch:main\nmaya-cli = maya_app.cli:main\n[gui_scripts]\nmaya-gui = maya_app.launch:gui_main\n")
                f_bver = gate.check_hygiene(base, release_mode=True, built_package=bad_ver_whl)
                self.assertIn("version_mismatch", {f["kind"] for f in f_bver})


if __name__ == "__main__":
    unittest.main()
