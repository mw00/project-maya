"""Download badges (.github/scripts/hf_badges.py): multi-repo sums, failure preservation and README parity."""
import importlib.util
import io
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SCRIPT = ROOT / ".github" / "scripts" / "hf_badges.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("hf_badges", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


B = _load_module()


class HfBadgesTest(unittest.TestCase):
    def test_sums_multi_repo_badges_and_writes_all_svgs(self):
        counts = {}
        i = 1
        for _, _, repos in B.BADGES:
            for repo in ((repos,) if isinstance(repos, str) else repos):
                counts[repo] = i * 1000 + i
                i += 1

        with tempfile.TemporaryDirectory() as td, patch.object(B, "downloads", side_effect=counts.__getitem__):
            out = Path(td)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = B.main(out)
            self.assertEqual(rc, 0)
            self.assertEqual(
                sorted(p.name for p in out.iterdir()),
                sorted(f"{name}.svg" for name, _, _ in B.BADGES),
            )
            glm_expected = (
                counts["peasantsmith/GLM-5.3-Flash-Maya-GGUF"]
                + counts["peasantsmith/GLM-5.3-Flash-Maya-M-Derisked-IQ2_S-GGUF"]
            )
            qwen4_expected = (
                counts["peasantsmith/Qwen4-35B-A3B-FITQ"]
                + counts["peasantsmith/Qwen4-35B-A3B-Maya-GGUF"]
                + counts["peasantsmith/Qwen4-35B-A3B-Maya-Experimental-Kernel-FT"]
                + counts["peasantsmith/Qwen4-35B-A3B-exl3-4.0bpw"]
            )
            inkling_expected = (
                counts["peasantsmith/Inkling-2-Mini-Maya-GGUF"]
                + counts["peasantsmith/Inkling-2-Mini-exl3-4.0bpw"]
            )
            hy41_expected = counts["peasantsmith/Hy4.1-Flash-Maya-GGUF"]
            glm_svg = (out / "glm.svg").read_text(encoding="utf-8")
            qwen4_svg = (out / "qwen4.svg").read_text(encoding="utf-8")
            inkling_svg = (out / "inkling.svg").read_text(encoding="utf-8")
            hy41_svg = (out / "hy41.svg").read_text(encoding="utf-8")
            self.assertIn(f'aria-label="GLM-5.3-Flash Maya downloads: {glm_expected:,}"', glm_svg)
            self.assertIn(f">{glm_expected:,}</text>", glm_svg)
            self.assertIn(f'aria-label="Qwen4-35B-A3B Maya downloads: {qwen4_expected:,}"', qwen4_svg)
            self.assertIn(f">{qwen4_expected:,}</text>", qwen4_svg)
            self.assertIn(f'aria-label="Inkling 2 Mini Maya downloads: {inkling_expected:,}"', inkling_svg)
            self.assertIn(f">{inkling_expected:,}</text>", inkling_svg)
            self.assertIn(f'aria-label="Hy4.1-Flash Maya downloads: {hy41_expected:,}"', hy41_svg)
            self.assertIn(f">{hy41_expected:,}</text>", hy41_svg)
            self.assertFalse((out / "glm-m-derisked.svg").exists())

    def test_partial_sum_failure_keeps_previous_svg(self):
        # First repo of glm fails; second repo of qwen4 fails; all others succeed.
        def fake_downloads(repo: str) -> int:
            if repo in (
                "peasantsmith/GLM-5.3-Flash-Maya-GGUF",
                "peasantsmith/Qwen4-35B-A3B-Maya-GGUF",
            ):
                raise OSError("network blip")
            return 4200

        with tempfile.TemporaryDirectory() as td, patch.object(B, "downloads", side_effect=fake_downloads):
            out = Path(td)
            old_glm = "<svg>old glm</svg>\n"
            old_qwen4 = "<svg>old qwen4</svg>\n"
            (out / "glm.svg").write_text(old_glm, encoding="utf-8")
            (out / "qwen4.svg").write_text(old_qwen4, encoding="utf-8")

            stdout_buf, stderr_buf = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
                rc = B.main(out)

            self.assertEqual(rc, 1)
            self.assertEqual((out / "glm.svg").read_text(encoding="utf-8"), old_glm)
            self.assertEqual((out / "qwen4.svg").read_text(encoding="utf-8"), old_qwen4)
            self.assertIn(">4,200</text>", (out / "hy41.svg").read_text(encoding="utf-8"))
            self.assertIn("peasantsmith/GLM-5.3-Flash-Maya-GGUF", stderr_buf.getvalue())
            self.assertIn("peasantsmith/Qwen4-35B-A3B-Maya-GGUF", stderr_buf.getvalue())

    def test_all_failed_returns_nonzero_and_keeps_existing(self):
        with tempfile.TemporaryDirectory() as td, patch.object(B, "downloads", side_effect=OSError("offline")):
            out = Path(td)
            (out / "glm.svg").write_text("<svg>keep</svg>\n", encoding="utf-8")
            stderr_buf = io.StringIO()
            with redirect_stderr(stderr_buf):
                rc = B.main(out)
            self.assertEqual(rc, 1)
            self.assertEqual((out / "glm.svg").read_text(encoding="utf-8"), "<svg>keep</svg>\n")

    def test_badges_and_readmes_match(self):
        names = [name for name, _, _ in B.BADGES]
        self.assertEqual(len(names), len(set(names)))
        self.assertNotIn("glm-m-derisked", names)
        for excluded in ("glm53", "inkling-small", "minimax", "qwen38", "ling"):
            self.assertNotIn(excluded, names)

        expected = []
        for name, label, repos in B.BADGES:
            repo_list = (repos,) if isinstance(repos, str) else tuple(repos)
            self.assertTrue(repo_list)
            expected.append((repo_list[0], name, label))

        pat = re.compile(
            r'<a href="https://huggingface\.co/([^"]+)">'
            r'<img src="https://raw\.githubusercontent\.com/mw00/MayaEngine/badges/([^"]+)\.svg" alt="([^"]+)"></a>'
        )
        expected_pairs = [(repo, name) for repo, name, _ in expected]
        for readme in ("README.md", "README.de.md", "README.es.md", "README.ja.md", "README.pt-BR.md", "README.zh-CN.md"):
            text = (ROOT / readme).read_text(encoding="utf-8")
            self.assertNotIn("glm-m-derisked", text, readme)
            self.assertNotIn("mw00/project-maya/badges/", text, readme)
            found = [item for item in pat.findall(text) if item[1] not in B.EXCLUDED_BADGE_NAMES]
            if readme in ("README.de.md", "README.es.md"):
                self.assertEqual([(r, n) for r, n, _ in found], expected_pairs, readme)
                self.assertTrue(all(alt.strip() for _, _, alt in found), readme)
            else:
                self.assertEqual(found, expected, readme)

    def test_p202_version_consistency_gate_passes(self):
        from tools import check_version_consistency as VC
        res = VC.check_version_consistency(ROOT)
        self.assertTrue(res["passed"], f"version consistency failed: {res['findings']}")

    def test_p202_r315_independent_surface_mismatches_and_release_gate(self):
        """P2-02 / R3-15: Every release surface fails independently on mismatch; two-version history-only index fails; release_gate requires binary+index+UI."""
        import json
        import shutil
        from maya_app.install import crypto
        from tools import check_version_consistency as VC

        version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
        major, minor, _ = version.split(".", 2)
        next_version = f"{major}.{int(minor) + 1}.0"
        surfaces = [
            "pyproject.toml",
            "maya_app/__init__.py",
            "maya_app/cli.py",
            "maya_app/launch.py",
            "maya_app/install/gui.py",
            "maya_app/serve/http_server.py",
            "maya_app/web/settings.js",
            "packaging/windows/MayaEngine.iss",
            "packaging/windows/build-installer.ps1",
            "packaging/windows/install-per-user.ps1",
            "packaging/linux/build-installer.sh",
            "packaging/linux/install.py",
        ]

        def _clone_surfaces(dst: Path) -> None:
            shutil.copy2(ROOT / "VERSION", dst / "VERSION")
            for rel in surfaces:
                sp = ROOT / rel
                dp = dst / rel
                dp.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(sp, dp)

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            clean = base / "clean"
            clean.mkdir()
            _clone_surfaces(clean)
            ok_res = VC.check_version_consistency(clean)
            self.assertTrue(ok_res["passed"], ok_res["findings"])

            # Mutate EACH surface independently and confirm check_version_consistency flags that exact surface!
            for rel in surfaces:
                tdir = base / ("mut_" + rel.replace("/", "_").replace(".", "_"))
                tdir.mkdir()
                _clone_surfaces(tdir)
                p = tdir / rel
                txt = p.read_text(encoding="utf-8")
                self.assertIn(version, txt, f"expected {version} in {rel}")
                p.write_text(txt.replace(version, next_version), encoding="utf-8")
                res = VC.check_version_consistency(tdir)
                self.assertFalse(res["passed"], f"mutating {rel} should fail version consistency")
                self.assertTrue(
                    any(f["surface"] == rel for f in res["findings"]),
                    f"expected finding for {rel}, got {res['findings']}",
                )

            # release_gate=True MUST fail when core_bin or staged_release_dir is omitted (A16 + L1 P2-01)
            rg_miss = VC.check_version_consistency(clean, release_gate=True)
            self.assertFalse(rg_miss["passed"])
            self.assertFalse(rg_miss["release_approved"])
            miss_surfaces = {f["surface"] for f in rg_miss["findings"]}
            self.assertIn("core_bin", miss_surfaces)
            self.assertIn("staged_release_dir", miss_surfaces)

            # A matching historical entry cannot approve a different selected release.
            seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
            url_base = f"https://github.com/mw00/MayaEngine/releases/download/v{next_version}"
            two_ver_raw = {
                "schema": 2,
                "channel": "production",
                "dry_run": False,
                "version": next_version,
                "platform": "linux-x86_64",
                "module_abi": {"major": 1, "minor": 0},
                "backend_abi_major": 1,
                "abi_semver": "1.0.0",
                "repo": "mw00/MayaEngine",
                "repo_id": 1407997858,
                "core": {
                    "latest": next_version,
                    version: {"version": version, "entrypoint": "maya-core", "url": f"{url_base}/c20.zip", "sha256": "a" * 64, "size": 10},
                    next_version: {"version": next_version, "entrypoint": "maya-core", "url": f"{url_base}/c21.zip", "sha256": "b" * 64, "size": 10},
                },
                "app": {
                    "latest": next_version,
                    version: {"version": version, "url": f"{url_base}/a20.zip", "sha256": "c" * 64, "size": 10},
                    next_version: {"version": next_version, "url": f"{url_base}/a21.zip", "sha256": "d" * 64, "size": 10},
                },
                "packs": {
                    "cuda12": {
                        "latest": next_version,
                        version: {"version": version, "backend_abi_major": 1, "url": f"{url_base}/p20.zip", "sha256": "e" * 64, "size": 10},
                        next_version: {"version": next_version, "backend_abi_major": 1, "url": f"{url_base}/p21.zip", "sha256": "e" * 64, "size": 10},
                    }
                },
                "modules": {
                    mid: {
                        "latest": next_version,
                        version: {"version": version, "url": f"{url_base}/m20-{mid}.zip", "sha256": "f" * 64, "size": 10},
                        next_version: {"version": next_version, "url": f"{url_base}/m21-{mid}.zip", "sha256": "f" * 64, "size": 10},
                    }
                    for mid in ("qwen4moe", "ik2", "hy4", "nemochonk", "glm53", "ds4")
                },
                "releases": {
                    version: {"core": version, "app": version, "packs": ["cuda12"], "modules": {mid: version for mid in ("qwen4moe", "ik2", "hy4", "nemochonk", "glm53", "ds4")}, "platform": "linux-x86_64"},
                    next_version: {"core": next_version, "app": next_version, "packs": ["cuda12"], "modules": {mid: next_version for mid in ("qwen4moe", "ik2", "hy4", "nemochonk", "glm53", "ds4")}, "platform": "linux-x86_64"},
                },
            }
            bad_idx = crypto.sign_index(two_ver_raw, seed, key_id="maya-v2-test", force_pure_python=True)
            bad_idx_path = base / "two_ver_index.json"
            bad_idx_path.write_text(json.dumps(bad_idx), encoding="utf-8")
            rg_hist = VC.check_version_consistency(
                clean,
                signed_index_path=bad_idx_path,
                binary_version=version,
                public_key=pub,
                release_gate=True,
                production_index=True,
            )
            self.assertFalse(rg_hist["passed"], "a historical version must not satisfy the selected release")
            self.assertTrue(any(f["surface"] == "signed_index:version" for f in rg_hist["findings"]), rg_hist["findings"])

            # Caller-only binary_version without real core_bin + staged_release_dir MUST fail release_gate=True (A16 + L1 P2-01)!
            good_raw = dict(two_ver_raw)
            good_raw["version"] = version
            good_raw["core"] = {"latest": version, version: two_ver_raw["core"][version]}
            good_raw["app"] = {"latest": version, version: two_ver_raw["app"][version]}
            good_raw["packs"] = {"cuda12": {"latest": version, version: {"version": version, "backend_abi_major": 1, "url": f"{url_base}/p20.zip", "sha256": "e" * 64, "size": 10}}}
            good_raw["modules"] = {
                mid: {"latest": version, version: {"version": version, "url": f"{url_base}/m20-{mid}.zip", "sha256": "f" * 64, "size": 10}}
                for mid in ("qwen4moe", "ik2", "hy4", "nemochonk", "glm53", "ds4")
            }
            good_raw["releases"] = {version: {"core": version, "app": version, "packs": ["cuda12"], "modules": {mid: version for mid in ("qwen4moe", "ik2", "hy4", "nemochonk", "glm53", "ds4")}, "platform": "linux-x86_64"}}
            good_idx = crypto.sign_index(good_raw, seed, key_id="maya-v2-test", force_pure_python=True)
            good_idx_path = base / "good_index.json"
            good_idx_path.write_text(json.dumps(good_idx), encoding="utf-8")
            rg_no_stage = VC.check_version_consistency(
                clean,
                signed_index_path=good_idx_path,
                binary_version=version,
                public_key=pub,
                release_gate=True,
                production_index=True,
            )
            self.assertFalse(rg_no_stage["passed"], "release_gate without core_bin + staged_release_dir must fail")
            self.assertFalse(rg_no_stage["release_approved"])

            # A16 + L1 P2-01: Fixture with shell script + 3-file app MUST NOT gain release_approved=True!
            import os as _os
            import stat as _stat
            import zipfile as _zipfile
            import hashlib as _hashlib
            import subprocess as _subprocess
            from unittest import mock as _mock

            stage_dir = base / "staged_fixture"
            stage_dir.mkdir()
            core_exe = base / "maya-core"
            core_bytes = f"#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'maya-core {version}'; exit 0; fi\necho 'packs: cpu cuda12'\n".encode("utf-8")
            core_exe.write_bytes(core_bytes)
            _os.chmod(core_exe, _stat.S_IRWXU)
            core_zip = stage_dir / f"maya-core-{version}-linux-x86_64.zip"
            with _zipfile.ZipFile(core_zip, "w") as zf:
                zf.writestr("maya-core", core_bytes)
                zf.writestr("core_manifest.json", json.dumps({"schema": 1, "version": version, "entrypoint": "maya-core"}))
            app_zip = stage_dir / f"maya-app-{version}.zip"
            ui_bytes = (ROOT / "maya_app" / "web" / "index.html").read_bytes()
            settings_bytes = (ROOT / "maya_app" / "web" / "settings.js").read_bytes()
            init_bytes = (ROOT / "maya_app" / "__init__.py").read_bytes()
            with _zipfile.ZipFile(app_zip, "w") as zf:
                zf.writestr("app/maya_app/__init__.py", init_bytes)
                zf.writestr("app/maya_app/web/index.html", ui_bytes)
                zf.writestr("app/maya_app/web/settings.js", settings_bytes)
            staged_raw = dict(good_raw)
            staged_raw["core"] = {
                "latest": version,
                version: {
                    "version": version,
                    "entrypoint": "maya-core",
                    "filename": core_zip.name,
                    "url": f"{url_base}/{core_zip.name}",
                    "sha256": _hashlib.sha256(core_zip.read_bytes()).hexdigest(),
                    "size": core_zip.stat().st_size,
                },
            }
            staged_raw["app"] = {
                "latest": version,
                version: {
                    "version": version,
                    "filename": app_zip.name,
                    "url": f"{url_base}/{app_zip.name}",
                    "sha256": _hashlib.sha256(app_zip.read_bytes()).hexdigest(),
                    "size": app_zip.stat().st_size,
                },
            }
            staged_idx = crypto.sign_index(staged_raw, seed, key_id="maya-v2-test", force_pure_python=True)
            (stage_dir / "index.json").write_text(json.dumps(staged_idx), encoding="utf-8")
            rg_fixture = VC.check_version_consistency(
                clean,
                staged_release_dir=stage_dir,
                core_bin=core_exe,
                public_key=pub,
                release_gate=True,
                production_index=True,
            )
            self.assertFalse(rg_fixture["passed"], "3-file app fixture + shell script must NOT pass release_gate")
            self.assertFalse(rg_fixture["release_approved"], "fixture must NEVER gain release_approved=True")

            # Real production approval requires native-magic binary + full runnable app + matching staged index
            # (and matching embedded Linux installer payload when --linux-installer is verified).
            stage_prod = base / "staged_prod"
            stage_prod.mkdir()
            native_exe = base / "maya-core-elf"
            native_bytes = b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56
            native_exe.write_bytes(native_bytes)
            _os.chmod(native_exe, _stat.S_IRWXU)
            core_zip_p = stage_prod / f"maya-core-{version}-linux-x86_64.zip"
            with _zipfile.ZipFile(core_zip_p, "w") as zf:
                zf.writestr("maya-core-elf", native_bytes)
                zf.writestr("core_manifest.json", json.dumps({"schema": 1, "version": version, "entrypoint": "maya-core-elf"}))
            app_zip_p = stage_prod / f"maya-app-{version}-linux-x86_64.zip"
            src_app = ROOT / "maya_app"
            with _zipfile.ZipFile(app_zip_p, "w") as zf:
                for p in sorted(src_app.rglob("*")):
                    if not p.is_file() or p.is_symlink():
                        continue
                    rel = p.relative_to(src_app).as_posix()
                    if "__pycache__/" in rel or rel.endswith((".pyc", ".pyo", ".spec")):
                        continue
                    zf.writestr(f"app/maya_app/{rel}", p.read_bytes())
            # Real pack & 6-model archives so InstallManager verifies the embedded offline bundle genuinely (A16 / L1 P2-01)
            pack_zip_p = stage_prod / f"maya-pack-cuda12-{version}-linux-x86_64.zip"
            with _zipfile.ZipFile(pack_zip_p, "w") as zf:
                zf.writestr("packs/cuda12/maya-backend-cuda12.so", native_bytes)
                zf.writestr(
                    "packs/cuda12/pack_manifest.json",
                    json.dumps({"schema": 1, "id": "cuda12", "version": version, "backend_abi_major": 1, "library": "maya-backend-cuda12.so"}),
                )
            prod_raw = dict(good_raw)
            prod_raw["core"] = {
                "latest": version,
                version: {
                    "version": version,
                    "entrypoint": "maya-core-elf",
                    "filename": core_zip_p.name,
                    "url": f"{url_base}/{core_zip_p.name}",
                    "sha256": _hashlib.sha256(core_zip_p.read_bytes()).hexdigest(),
                    "size": core_zip_p.stat().st_size,
                },
            }
            prod_raw["app"] = {
                "latest": version,
                version: {
                    "version": version,
                    "filename": app_zip_p.name,
                    "url": f"{url_base}/{app_zip_p.name}",
                    "sha256": _hashlib.sha256(app_zip_p.read_bytes()).hexdigest(),
                    "size": app_zip_p.stat().st_size,
                },
            }
            prod_raw["packs"] = {
                "cuda12": {
                    "latest": version,
                    version: {
                        "version": version,
                        "backend_abi_major": 1,
                        "filename": pack_zip_p.name,
                        "url": f"{url_base}/{pack_zip_p.name}",
                        "sha256": _hashlib.sha256(pack_zip_p.read_bytes()).hexdigest(),
                        "size": pack_zip_p.stat().st_size,
                    },
                }
            }
            prod_mods: dict = {}
            for _mid in ("qwen4moe", "ik2", "hy4", "nemochonk", "glm53", "ds4"):
                _mzip = stage_prod / f"maya-mod-{_mid}-{version}-linux-x86_64.zip"
                _mraw = (ROOT / "maya_app" / "resources" / "models" / _mid / "manifest.json").read_bytes()
                with _zipfile.ZipFile(_mzip, "w") as zf:
                    zf.writestr("manifest.json", _mraw)
                    zf.writestr(f"maya-model-{_mid}.so", native_bytes)
                prod_mods[_mid] = {
                    "latest": version,
                    version: {
                        "version": version,
                        "filename": _mzip.name,
                        "url": f"{url_base}/{_mzip.name}",
                        "sha256": _hashlib.sha256(_mzip.read_bytes()).hexdigest(),
                        "size": _mzip.stat().st_size,
                    },
                }
            prod_raw["modules"] = prod_mods
            prod_idx = crypto.sign_index(prod_raw, seed, key_id="maya-v2-release-2026", force_pure_python=True)
            prod_idx_bytes = json.dumps(prod_idx).encode("utf-8")
            (stage_prod / "index.json").write_bytes(prod_idx_bytes)

            # Build a genuine signed offline bundle + signed self-extracting Linux installer (A16 + L1 P2-01)
            import tarfile as _tarfile
            import io as _io
            from maya_app.install import manager as _inst_mgr

            real_bundle_p = base / "real-release-bundle.zip"
            _inst_mgr.InstallManager(base / "_bmgr", public_key=pub, production=True, expected_platform="linux-x86_64").create_bundle(
                real_bundle_p,
                prod_idx,
                stage_prod,
                public_key=pub,
                core_versions=[version],
                pack_versions={"cuda12": [version]},
                module_versions={_mid: [version] for _mid in prod_mods},
                include_app=True,
            )
            # Build a REAL production Linux installer via build-installer.sh (A16 + L1 P2-01)!
            from maya_app.install import repo_identity as _ri_mod
            build_repo = base / "build_repo_hf"
            build_repo.mkdir()
            shutil.copy2(ROOT / "VERSION", build_repo / "VERSION")
            shutil.copy2(ROOT / "LICENSE", build_repo / "LICENSE")
            shutil.copy2(ROOT / "LICENSES.md", build_repo / "LICENSES.md")
            shutil.copy2(ROOT / "NOTICE", build_repo / "NOTICE")
            shutil.copy2(ROOT / "TRADEMARKS.md", build_repo / "TRADEMARKS.md")
            (build_repo / "maya-core").mkdir(exist_ok=True)
            shutil.copy2(ROOT / "maya-core" / "LICENSE", build_repo / "maya-core" / "LICENSE")
            shutil.copytree(
                ROOT / "maya_app",
                build_repo / "maya_app",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
            )
            shutil.copytree(ROOT / "packaging" / "linux", build_repo / "packaging" / "linux")
            ri_f = build_repo / "maya_app" / "install" / "repo_identity.py"
            old_pin = next(iter(_ri_mod.PINNED_RELEASE_PUBLIC_KEYS.values()))
            ri_f.write_text(ri_f.read_text(encoding="utf-8").replace(old_pin, pub.hex()), encoding="utf-8")

            inst_sh = base / f"MayaEngine-{version}-linux-x86_64.sh"
            key_file = base / "installer.seed"
            key_file.write_bytes(seed)
            key_file.chmod(0o600)
            bproc = _subprocess.run(
                [
                    "sh",
                    str(build_repo / "packaging" / "linux" / "build-installer.sh"),
                    "--out",
                    str(inst_sh),
                    "--signed-bundle",
                    str(real_bundle_p),
                    "--signing-key-file",
                    str(key_file),
                ],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            self.assertEqual(bproc.returncode, 0, f"build-installer.sh failed: {bproc.stderr}\n{bproc.stdout}")
            self.assertTrue(Path(str(inst_sh) + ".sig").is_file())

            fake_proc = _subprocess.CompletedProcess([str(native_exe), "--version"], 0, f"maya-core {version}\n", "")
            with _mock.patch("subprocess.run", return_value=fake_proc):
                rg_ok = VC.check_version_consistency(
                    clean,
                    staged_release_dir=stage_prod,
                    core_bin=native_exe,
                    linux_installer_path=inst_sh,
                    public_key=pub,
                    expected_platform="linux-x86_64",
                    release_gate=True,
                    production_index=True,
                )
            self.assertTrue(rg_ok["passed"], f"full production release gate should pass: {rg_ok['findings']}")
            self.assertTrue(rg_ok["release_approved"])

            # Mutating the embedded Linux installer payload index MUST revoke release_approved!
            bad_bundle_buf = _io.BytesIO()
            with _zipfile.ZipFile(bad_bundle_buf, "w") as bzf:
                bzf.writestr("index.json", json.dumps({"version": version, "tampered": True}).encode("utf-8"))
            bad_tar_buf = _io.BytesIO()
            with _tarfile.open(fileobj=bad_tar_buf, mode="w:gz") as tf:
                ti = _tarfile.TarInfo("release-bundle.zip")
                bdata = bad_bundle_buf.getvalue()
                ti.size = len(bdata)
                tf.addfile(ti, _io.BytesIO(bdata))
            bad_payload = bad_tar_buf.getvalue()
            bad_inst = base / f"MayaEngine-{version}-bad.sh"
            bad_hdr = (
                "#!/bin/sh\n"
                f'INSTALLER_VERSION="{version}"\n'
                f'EXPECTED_PAYLOAD_SHA256="{_hashlib.sha256(bad_payload).hexdigest()}"\n'
                'BUILD_ALLOW_DEV="0"\n'
                "exit 0\n"
                "__MAYA_PAYLOAD_BELOW__\n"
            ).encode("utf-8")
            bad_inst.write_bytes(bad_hdr + bad_payload)
            with _mock.patch("subprocess.run", return_value=fake_proc):
                rg_bad_inst = VC.check_version_consistency(
                    clean,
                    staged_release_dir=stage_prod,
                    core_bin=native_exe,
                    linux_installer_path=bad_inst,
                    public_key=pub,
                    expected_platform="linux-x86_64",
                    release_gate=True,
                    production_index=True,
                )
            self.assertFalse(rg_bad_inst["passed"])
            self.assertFalse(rg_bad_inst["release_approved"])


if __name__ == "__main__":
    unittest.main()
