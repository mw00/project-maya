# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/packs.md, docs/maya-core/spec/modules.md
"""Unit tests for v2.0.3 release packager streamlining features.

Covers:
  1. compute_q4_pack_build_id exact recipe (changes on maya-core/ or cmake/maya-core.cmake,
     invariant to maya_app/ changes).
  2. --reuse-native-from <dir>: packed & raw native reuse on matching build_id, plus
     fail-closed rejection on host binary, module manifest, or pack_manifest build_id mismatch.
  3. --expected-core-version <ver>: cross-OS Linux signing/verification of Windows PE
     maya-core.exe (validating PE header magic + build_id + version), fail-closed rejection
     on invalid PE / wrong build_id / wrong version, and mandatory native execution on same OS.
  4. SYCL pack_manifest.json auto-generation/backfill for multi-DLL Windows packs and
     fail-closed rejection on conflicting build_id.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app.install import crypto, release_index as ri, repo_identity  # noqa: E402
from tools import check_version_consistency as gate, maya_core_release_pack as packer  # noqa: E402

VERSION = (REPO_ROOT / "VERSION").read_text(encoding="utf-8").strip()
BASE_URL = f"{repo_identity.CANONICAL_REPO_URL}/releases/download/v{VERSION}"
LINUX = "linux-x86_64"
WINDOWS = "windows-x86_64"


def _make_pe_bytes(build_id: str, extra: bytes = b"") -> bytes:
    """Build a minimal valid Windows PE binary header (MZ + e_lfanew + PE\\0\\0) carrying build_id."""
    dos = bytearray(0x40)
    dos[0:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, 0x40)
    pe = b"PE\x00\x00" + b"\x64\x86" + bytes(32)
    return bytes(dos) + pe + build_id.encode("ascii") + b"\x00" + extra


def _make_elf_bytes(build_id: str, extra: bytes = b"") -> bytes:
    """Build a minimal ELF-magic payload carrying build_id."""
    return b"\x7fELF" + bytes(60) + build_id.encode("ascii") + b"\x00" + extra


def _build_native_tree(
    root: Path,
    *,
    platform_id: str,
    build_id: str,
    include_sycl_manifest: bool = True,
    sycl_manifest_build_id: str | None = None,
    module_build_id_overrides: dict[str, str] | None = None,
    pack_build_id_overrides: dict[str, str] | None = None,
) -> tuple[Path, dict[str, Path], dict[str, Path]]:
    """Create a complete synthetic native engine + 6 modules + backend packs directory."""
    is_win = platform_id.startswith("windows-")
    ext = ".dll" if is_win else ".so"
    raw_dir = root / f"raw-{platform_id}"
    raw_dir.mkdir(parents=True, exist_ok=True)

    engine_bin = raw_dir / ("maya-core.exe" if is_win else "maya-core")
    engine_bin.write_bytes(_make_pe_bytes(build_id) if is_win else _make_elf_bytes(build_id))
    engine_bin.chmod(0o755)

    # 6 in-scope model modules with generated manifest.json carrying build_id.
    mod_overrides = dict(module_build_id_overrides or {})
    modules: dict[str, Path] = {}
    for mod_id in packer.IN_SCOPE_MODELS:
        mdir = raw_dir / "modules" / mod_id
        mdir.mkdir(parents=True, exist_ok=True)
        src_manifest = json.loads((REPO_ROOT / "models" / mod_id / "manifest.json").read_text(encoding="utf-8"))
        src_manifest["build_id"] = mod_overrides.get(mod_id, build_id)
        (mdir / "manifest.json").write_text(
            json.dumps(src_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        lib_name = f"maya-model-{mod_id}{ext}"
        lib_bytes = _make_pe_bytes(build_id, mod_id.encode()) if is_win else _make_elf_bytes(build_id, mod_id.encode())
        (mdir / lib_name).write_bytes(lib_bytes)
        modules[mod_id] = mdir

    # Backend packs: cuda13 + sycl (on Windows, SYCL includes multiple oneAPI runtime DLLs).
    pack_overrides = dict(pack_build_id_overrides or {})
    packs: dict[str, Path] = {}
    for bid in ("cuda13", "sycl"):
        pdir = raw_dir / "packs" / bid
        pdir.mkdir(parents=True, exist_ok=True)
        lib_name = f"maya-backend-{bid}{ext}"
        lib_bytes = _make_pe_bytes(build_id, bid.encode()) if is_win else _make_elf_bytes(build_id, bid.encode())
        (pdir / lib_name).write_bytes(lib_bytes)
        if is_win and bid == "sycl":
            for rt_dll in ("sycl8.dll", "ur_loader.dll", "ur_adapter_level_zero.dll", "libmmd.dll", "svml_dispmd.dll"):
                (pdir / rt_dll).write_bytes(_make_pe_bytes("runtime-dll", rt_dll.encode()))
        if bid != "sycl" or include_sycl_manifest:
            pm_bid = (
                sycl_manifest_build_id
                if (bid == "sycl" and sycl_manifest_build_id is not None)
                else pack_overrides.get(bid, build_id)
            )
            pm = {
                "schema": 1,
                "id": bid,
                "version": VERSION,
                "platform": platform_id,
                "vendor": ri.backend_vendor_for(bid),
                "backend_abi_major": packer.BACKEND_ABI_MAJOR,
                "library": lib_name,
                "build_id": pm_bid,
            }
            (pdir / "pack_manifest.json").write_text(
                json.dumps(pm, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        packs[bid] = pdir

    return engine_bin, packs, modules


class TestReleasePackStreamlining(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(prefix="maya-pack-streamline-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.seed, self.pub = crypto.generate_ed25519_keypair()
        self.pub_hex = self.pub.hex()
        self.trust = {"maya-v2-release-2026": self.pub_hex}
        self.build_id = packer.compute_q4_pack_build_id(REPO_ROOT)

    def test_q4_pack_build_id_recipe_and_app_invariance(self) -> None:
        self.assertRegex(self.build_id, r"^[0-9a-f]{64}$")
        # Build a miniature repo copy to verify sensitivity to maya-core/ and cmake/maya-core.cmake
        # and complete invariance to maya_app/ edits.
        mini = self.root / "mini-repo"
        (mini / "cmake").mkdir(parents=True)
        (mini / "maya-core" / "cpu").mkdir(parents=True)
        (mini / "maya_app").mkdir(parents=True)
        (mini / "cmake" / "maya-core.cmake").write_text("# cmake v1\n", encoding="utf-8")
        (mini / "maya-core" / "CMakeLists.txt").write_text("# top\n", encoding="utf-8")
        (mini / "maya-core" / "cpu" / "kernel.cpp").write_text("int k() { return 1; }\n", encoding="utf-8")
        (mini / "maya_app" / "ui.py").write_text("x = 1\n", encoding="utf-8")

        bid1 = packer.compute_q4_pack_build_id(mini)
        # App-only change MUST leave Q4_PACK_BUILD_ID unchanged.
        (mini / "maya_app" / "ui.py").write_text("x = 2\n", encoding="utf-8")
        self.assertEqual(packer.compute_q4_pack_build_id(mini), bid1)

        # C++ source edit MUST change Q4_PACK_BUILD_ID.
        (mini / "maya-core" / "cpu" / "kernel.cpp").write_text("int k() { return 2; }\n", encoding="utf-8")
        bid2 = packer.compute_q4_pack_build_id(mini)
        self.assertNotEqual(bid2, bid1)

        # cmake/maya-core.cmake edit MUST change Q4_PACK_BUILD_ID.
        (mini / "cmake" / "maya-core.cmake").write_text("# cmake v2\n", encoding="utf-8")
        bid3 = packer.compute_q4_pack_build_id(mini)
        self.assertNotEqual(bid3, bid2)

    def test_sycl_pack_manifest_autogenerate_and_fail_closed_mismatch(self) -> None:
        engine_bin, packs, modules = _build_native_tree(
            self.root, platform_id=WINDOWS, build_id=self.build_id, include_sycl_manifest=False
        )
        sycl_dir = packs["sycl"]
        self.assertFalse((sycl_dir / "pack_manifest.json").exists())

        # Direct helper generates pack_manifest.json matching cuda12/cuda13 schema.
        doc, _raw = packer.ensure_pack_manifest(
            sycl_dir,
            backend_id="sycl",
            version=VERSION,
            platform_id=WINDOWS,
            build_id=self.build_id,
            write_to_dir=True,
        )
        self.assertTrue((sycl_dir / "pack_manifest.json").is_file())
        self.assertEqual(doc["id"], "sycl")
        self.assertEqual(doc["version"], VERSION)
        self.assertEqual(doc["platform"], WINDOWS)
        self.assertEqual(doc["vendor"], "sycl")
        self.assertEqual(doc["library"], "maya-backend-sycl.dll")
        self.assertEqual(doc["build_id"], self.build_id)

        # Conflicting build_id in existing pack_manifest.json MUST fail closed.
        bad_doc = dict(doc, build_id="0" * 64)
        (sycl_dir / "pack_manifest.json").write_text(json.dumps(bad_doc), encoding="utf-8")
        with self.assertRaises(packer.ReleasePackError) as ctx:
            packer.ensure_pack_manifest(
                sycl_dir,
                backend_id="sycl",
                version=VERSION,
                platform_id=WINDOWS,
                build_id=self.build_id,
                write_to_dir=True,
            )
        self.assertIn("build_id", str(ctx.exception))

        # Staging with conflicting SYCL pack_manifest.json MUST fail closed.
        with (
            mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, self.trust, clear=True),
            self.assertRaises(packer.ReleasePackError),
        ):
            packer.stage_production_release(
                out_dir=self.root / "out-bad-sycl",
                engine_bin=engine_bin,
                version=VERSION,
                platform_id=WINDOWS,
                base_url=BASE_URL,
                signing_seed=self.seed,
                packs=packs,
                modules=modules,
                expected_core_version=VERSION,
            )

        # Removing SYCL pack_manifest.json lets stage_production_release auto-generate it
        # even with multiple oneAPI runtime DLLs in packs/sycl/.
        (sycl_dir / "pack_manifest.json").unlink()
        with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, self.trust, clear=True):
            staged = packer.stage_production_release(
                out_dir=self.root / "out-auto-sycl",
                engine_bin=engine_bin,
                version=VERSION,
                platform_id=WINDOWS,
                base_url=BASE_URL,
                signing_seed=self.seed,
                packs=packs,
                modules=modules,
                expected_core_version=VERSION,
            )
        sycl_zip = staged.out_dir / f"maya-pack-sycl-{VERSION}-{WINDOWS}.zip"
        with zipfile.ZipFile(sycl_zip, "r") as zf:
            pm = json.loads(zf.read("packs/sycl/pack_manifest.json").decode("utf-8"))
        self.assertEqual(pm["id"], "sycl")
        self.assertEqual(pm["library"], "maya-backend-sycl.dll")
        self.assertEqual(pm["build_id"], self.build_id)
        self.assertEqual(pm["platform"], WINDOWS)

    def test_expected_core_version_cross_os_pe_validation_and_native_enforcement(self) -> None:
        engine_bin, packs, modules = _build_native_tree(
            self.root, platform_id=WINDOWS, build_id=self.build_id, include_sycl_manifest=False
        )
        # 1. Cross-OS Linux signing & verification of Windows PE succeeds without running maya-core.exe.
        with mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, self.trust, clear=True):
            staged = packer.stage_production_release(
                out_dir=self.root / "win-stage",
                engine_bin=engine_bin,
                version=VERSION,
                platform_id=WINDOWS,
                base_url=BASE_URL,
                signing_seed=self.seed,
                packs=packs,
                modules=modules,
                emit_platform_index=True,
                expected_core_version=VERSION,
            )
            vres = packer.verify_staging_dir(
                staged.out_dir,
                self.pub_hex,
                production=True,
                expected_platform=WINDOWS,
                repo_root=REPO_ROOT,
                core_bin=engine_bin,
                expected_core_version=VERSION,
            )
        self.assertTrue(vres.ok, vres.errors)

        # 2. Version mismatch MUST fail closed.
        with (
            mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, self.trust, clear=True),
            self.assertRaises(packer.ReleasePackError),
        ):
            packer.stage_production_release(
                out_dir=self.root / "win-bad-ver",
                engine_bin=engine_bin,
                version=VERSION,
                platform_id=WINDOWS,
                base_url=BASE_URL,
                signing_seed=self.seed,
                packs=packs,
                modules=modules,
                expected_core_version="9.9.9",
            )

        # 3. Non-PE MZ stub (missing PE\0\0 header) MUST fail closed.
        bad_pe = self.root / "bad-pe.exe"
        bad_pe.write_bytes(b"MZ" + bytes(128) + self.build_id.encode("ascii"))
        with (
            mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, self.trust, clear=True),
            self.assertRaises(packer.ReleasePackError) as pe_ctx,
        ):
            packer.stage_production_release(
                out_dir=self.root / "win-bad-pe",
                engine_bin=bad_pe,
                version=VERSION,
                platform_id=WINDOWS,
                base_url=BASE_URL,
                signing_seed=self.seed,
                packs=packs,
                modules=modules,
                expected_core_version=VERSION,
            )
        self.assertIn("PE header", str(pe_ctx.exception))

        # 4. PE binary with mismatched build_id MUST fail closed.
        wrong_bid_pe = self.root / "wrong-bid.exe"
        wrong_bid_pe.write_bytes(_make_pe_bytes("f" * 64))
        with (
            mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, self.trust, clear=True),
            self.assertRaises(packer.ReleasePackError) as bid_ctx,
        ):
            packer.stage_production_release(
                out_dir=self.root / "win-wrong-bid",
                engine_bin=wrong_bid_pe,
                version=VERSION,
                platform_id=WINDOWS,
                base_url=BASE_URL,
                signing_seed=self.seed,
                packs=packs,
                modules=modules,
                expected_core_version=VERSION,
            )
        self.assertIn("Q4_PACK_BUILD_ID", str(bid_ctx.exception))

        # 5. Native OS guard: when host OS matches target OS (e.g. Windows verifying Windows),
        # real native execution MUST NOT be bypassed even if expected_core_version is supplied.
        with (
            mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, self.trust, clear=True),
            mock.patch.object(ri, "current_platform_id", return_value=WINDOWS),
            mock.patch.object(gate.subprocess, "run", side_effect=OSError("native exec invoked")) as native_run,
        ):
            vres_native = packer.verify_staging_dir(
                staged.out_dir,
                self.pub_hex,
                production=True,
                expected_platform=WINDOWS,
                repo_root=REPO_ROOT,
                core_bin=engine_bin,
                expected_core_version=VERSION,
            )
        self.assertFalse(vres_native.ok)
        self.assertGreaterEqual(native_run.call_count, 1)

    def test_reuse_native_from_packed_and_raw_match_and_fail_closed_mismatches(self) -> None:
        # First stage a full production Linux release (host + 6 modules + 2 packs).
        engine_bin, packs, modules = _build_native_tree(
            self.root, platform_id=LINUX, build_id=self.build_id
        )
        ver_proc = subprocess.CompletedProcess([str(engine_bin), "--version"], 0, f"maya-core {VERSION}\n", "")
        with (
            mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, self.trust, clear=True),
            mock.patch.object(gate.subprocess, "run", return_value=ver_proc),
        ):
            initial = packer.stage_production_release(
                out_dir=self.root / "stage-initial",
                engine_bin=engine_bin,
                version=VERSION,
                platform_id=LINUX,
                base_url=BASE_URL,
                signing_seed=self.seed,
                packs=packs,
                modules=modules,
                emit_platform_index=True,
            )

        # Prepare a modified maya_app copy (simulating an app/UI-only patch without touching maya-core/).
        app_copy = self.root / "app_v2" / "maya_app"
        shutil.copytree(REPO_ROOT / "maya_app", app_copy)
        (app_copy / "web" / "app.js").write_text(
            (app_copy / "web" / "app.js").read_text(encoding="utf-8") + "\n/* v203-app-only-touch */\n",
            encoding="utf-8",
        )

        # Reuse verified native artifacts from packed stage-initial and repack only maya-app + indexes.
        with (
            mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, self.trust, clear=True),
            mock.patch.object(
                gate.subprocess,
                "run",
                return_value=subprocess.CompletedProcess(["maya-core", "--version"], 0, f"maya-core {VERSION}\n", ""),
            ),
        ):
            reused = packer.stage_production_release(
                out_dir=self.root / "stage-reused",
                version=VERSION,
                platform_id=LINUX,
                base_url=BASE_URL,
                signing_seed=self.seed,
                app_dir=app_copy,
                reuse_native_from=initial.out_dir,
                emit_platform_index=True,
            )
            vres = packer.verify_staging_dir(
                reused.out_dir,
                self.pub_hex,
                production=True,
                expected_platform=LINUX,
                repo_root=REPO_ROOT,
                core_bin=engine_bin,
            )
        self.assertTrue(vres.ok, vres.errors)

        # Native packs and all 6 modules are reused byte-for-byte unchanged, while maya-app hash changed.
        for bid in ("cuda13", "sycl"):
            self.assertEqual(
                reused.index["packs"][bid][VERSION]["sha256"],
                initial.index["packs"][bid][VERSION]["sha256"],
            )
        for mod_id in packer.IN_SCOPE_MODELS:
            self.assertEqual(
                reused.index["modules"][mod_id][VERSION]["sha256"],
                initial.index["modules"][mod_id][VERSION]["sha256"],
            )
        self.assertNotEqual(
            reused.index["app"][VERSION]["sha256"],
            initial.index["app"][VERSION]["sha256"],
        )

        # Reuse directly from a raw native staging directory also works cleanly.
        with (
            mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, self.trust, clear=True),
            mock.patch.object(gate.subprocess, "run", return_value=ver_proc),
        ):
            reused_raw = packer.stage_production_release(
                out_dir=self.root / "stage-reused-raw",
                version=VERSION,
                platform_id=LINUX,
                base_url=BASE_URL,
                signing_seed=self.seed,
                app_dir=app_copy,
                reuse_native_from=engine_bin.parent,
            )
        self.assertEqual(reused_raw.index["app"][VERSION]["sha256"], reused.index["app"][VERSION]["sha256"])

        # Fail-closed mismatch 1: current Q4_PACK_BUILD_ID changed (e.g. C++ edit) -> reuse rejected.
        with (
            mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, self.trust, clear=True),
            self.assertRaises(packer.ReleasePackError),
        ):
            packer.stage_production_release(
                out_dir=self.root / "stage-fail-host",
                version=VERSION,
                platform_id=LINUX,
                base_url=BASE_URL,
                signing_seed=self.seed,
                reuse_native_from=initial.out_dir,
                expected_build_id="a" * 64,
            )

        # Fail-closed mismatch 2: raw tree where ONE module manifest has wrong build_id -> rejected.
        bad_mod_root = self.root / "bad-mod"
        bad_eng, _, _ = _build_native_tree(
            bad_mod_root,
            platform_id=LINUX,
            build_id=self.build_id,
            module_build_id_overrides={"ds4": "b" * 64},
        )
        with (
            mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, self.trust, clear=True),
            self.assertRaises(packer.ReleasePackError) as mod_ctx,
        ):
            packer.stage_production_release(
                out_dir=self.root / "stage-fail-mod",
                version=VERSION,
                platform_id=LINUX,
                base_url=BASE_URL,
                signing_seed=self.seed,
                reuse_native_from=bad_eng.parent,
            )
        self.assertIn("ds4", str(mod_ctx.exception))

        # Fail-closed mismatch 3: raw tree where ONE pack_manifest has wrong build_id -> rejected.
        bad_pack_root = self.root / "bad-pack"
        bad_eng2, _, _ = _build_native_tree(
            bad_pack_root,
            platform_id=LINUX,
            build_id=self.build_id,
            pack_build_id_overrides={"cuda13": "c" * 64},
        )
        with (
            mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, self.trust, clear=True),
            self.assertRaises(packer.ReleasePackError) as pack_ctx,
        ):
            packer.stage_production_release(
                out_dir=self.root / "stage-fail-pack",
                version=VERSION,
                platform_id=LINUX,
                base_url=BASE_URL,
                signing_seed=self.seed,
                reuse_native_from=bad_eng2.parent,
            )
        self.assertIn("cuda13", str(pack_ctx.exception))


if __name__ == "__main__":
    unittest.main()
