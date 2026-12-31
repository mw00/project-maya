#!/usr/bin/env python3
# Spec: docs/maya-core/spec/contract-gates.md
# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/contract-gates.md
"""Task H33 verification suite: Real End-to-End Goal-3 Pack/Module Release Dry-Run & Windows MSVC Gate."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
import urllib.request
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import maya_core_release_dryrun as h33  # noqa: E402


class TestH33ScopeAndCrypto(unittest.TestCase):
    """Strict 6-model scope enforcement, dual Ed25519 cross-checks, and zip determinism."""

    def test_in_scope_models_accepted(self) -> None:
        self.assertEqual(
            h33.IN_SCOPE_MODELS,
            ("qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4"),
        )
        for mid in h33.IN_SCOPE_MODELS:
            self.assertEqual(h33.validate_in_scope_model_id(mid), mid)

    def test_out_of_scope_models_strictly_rejected(self) -> None:
        for bad in ("mm3", "ling", "qwen38", "glm53-744b", "ik2-small", "llama3", ""):
            with self.subTest(module_id=bad):
                with self.assertRaises(h33.OutOfScopeModuleError):
                    h33.validate_in_scope_model_id(bad)

    def test_ed25519_cross_backend_roundtrip_and_fail_closed(self) -> None:
        seed, pub = h33.generate_ed25519_keypair(force_pure_python=True)
        payload = {"schema": 1, "version": "1.0.0", "dry_run": True}

        # Sign with pure-Python, verify with default (cryptography if available) and pure-Python.
        signed_pure = h33.sign_index_doc(payload, seed, force_pure_python=True)
        h33.verify_index_doc(signed_pure, pub, force_pure_python=False)
        h33.verify_index_doc(signed_pure, pub, force_pure_python=True)

        # Sign with default backend, verify with pure-Python.
        signed_default = h33.sign_index_doc(payload, seed, force_pure_python=False)
        self.assertEqual(signed_pure["signature"], signed_default["signature"])
        h33.verify_index_doc(signed_default, pub, force_pure_python=True)

        # Tampered payload must fail closed on both backends.
        tampered = dict(signed_pure)
        tampered["version"] = "1.0.1"
        with self.assertRaises(h33.SignatureError):
            h33.verify_index_doc(tampered, pub, force_pure_python=False)
        with self.assertRaises(h33.SignatureError):
            h33.verify_index_doc(tampered, pub, force_pure_python=True)

        # Wrong public key must fail closed.
        _, other_pub = h33.generate_ed25519_keypair(force_pure_python=True)
        with self.assertRaises(h33.SignatureError):
            h33.verify_index_doc(signed_pure, other_pub, force_pure_python=True)

    def test_unicode_metadata_utf8_canonical_signing_matches_maya_app_crypto(self) -> None:
        seed, pub = h33.generate_ed25519_keypair(force_pure_python=True)
        unicode_payload = {
            "schema": 2,
            "version": "2.0.0",
            "note": "MayaEngine 日本語 Português résumé café",
            "dry_run": True,
        }
        signed = h33.sign_index_doc(unicode_payload, seed, force_pure_python=True)
        h33.verify_index_doc(signed, pub, force_pure_python=True)
        from maya_app.install.crypto import verify_index_signature

        verify_index_signature(signed, pub, force_pure_python=True)

    def test_deterministic_zip_reproducibility(self) -> None:
        entries = [
            h33.ZipEntry("b.txt", b"beta-content\n", executable=False),
            h33.ZipEntry("a.bin", b"\x7fELF-mock", executable=True),
        ]
        with tempfile.TemporaryDirectory(prefix="maya-h33-repro-") as td:
            p1 = Path(td) / "first.zip"
            p2 = Path(td) / "second.zip"
            a1 = h33.build_deterministic_zip(p1, entries)
            a2 = h33.build_deterministic_zip(p2, list(reversed(entries)))
            self.assertEqual(a1.sha256, a2.sha256)
            self.assertEqual(a1.size, a2.size)
            self.assertEqual(a1.entries, ("a.bin", "b.txt"))


@unittest.skipUnless(
    h33.DEFAULT_ENGINE_BIN.is_file()
    and h33.DEFAULT_CUDA13_PACK.is_file()
    and h33.DEFAULT_GGUF_MODEL.is_file(),
    "Real built maya-core binary, cuda13 pack, and q4tiny-full.gguf are required",
)
class TestH33RealEndToEndReleaseDryRun(unittest.TestCase):
    """Real end-to-end Goal-3 release dry-run using the real built CUDA engine & pack."""

    report: dict = {}

    @classmethod
    def setUpClass(cls) -> None:
        cls.report = h33.run_full_dryrun(
            engine_bin=h33.DEFAULT_ENGINE_BIN,
            cuda13_pack=h33.DEFAULT_CUDA13_PACK,
            gguf_model=h33.DEFAULT_GGUF_MODEL,
            repo_root=REPO_ROOT,
            include_win_gate=False,
            compresslevel=1,
        )

    def test_scope_rejections_recorded(self) -> None:
        self.assertTrue(self.report["passed"])
        self.assertTrue(self.report["dry_run_local_only"])
        for bad in h33.OUT_OF_SCOPE_MODELS:
            self.assertIn(bad, self.report["out_of_scope_models_rejected"])

    def test_staging_archives_and_ed25519(self) -> None:
        st = self.report["staging"]
        self.assertEqual(st["versions"], ["1.0.0", "1.1.0"])
        self.assertTrue(st["reproducibility_verified"])
        self.assertTrue(st["dual_ed25519_verified"])
        plat = st["platform"]
        archives = st["archives"]
        for ver in ("1.0.0", "1.1.0"):
            self.assertIn(f"maya-core-{ver}-{plat}.zip", archives)
            self.assertIn(f"maya-pack-cuda13-{ver}-{plat}.zip", archives)
            self.assertIn(f"maya-pack-cuda12-{ver}-{plat}.zip", archives)
            for mid in h33.IN_SCOPE_MODELS:
                self.assertIn(f"maya-module-{mid}-{ver}-{plat}.zip", archives)
        # Ensure v1.0.0 and v1.1.0 core zips have distinct hashes.
        self.assertNotEqual(
            archives[f"maya-core-1.0.0-{plat}.zip"]["sha256"],
            archives[f"maya-core-1.1.0-{plat}.zip"]["sha256"],
        )

    def test_clean_install_and_range_resume(self) -> None:
        inst = self.report["install_v1_0_0"]
        self.assertEqual(inst["version"], "1.0.0")
        self.assertEqual(inst["packs_installed"], ["cuda13"])
        self.assertEqual(sorted(inst["modules_installed"]), sorted(h33.IN_SCOPE_MODELS))
        self.assertTrue(inst["range_resume_verified"])
        self.assertGreater(inst["range_resume_bytes"], 0)
        self.assertGreaterEqual(inst["http_206_count"], 1)

    def test_live_packs_devices_and_inspect(self) -> None:
        disc = self.report["engine_discovery"]
        pd = disc["packs_devices"]
        self.assertTrue(pd["has_cpu"])
        self.assertTrue(pd["has_cuda13"])
        self.assertGreaterEqual(pd["cuda_device_count"], 1)
        insp = disc["inspect"]
        self.assertEqual(insp["architecture"], "qwen4exp")
        self.assertEqual(insp["module_id"], "qwen4moe")
        self.assertTrue(insp["tensor_map_ok"])
        self.assertIn("cuda", insp["backends_available"])

    def test_post_install_module_check(self) -> None:
        mc = self.report["module_check_v1_0_0"]
        self.assertTrue(mc["ok"])
        self.assertEqual(mc["core_version"], "1.0.0")
        self.assertEqual(mc["engine_abi"], {"major": 1, "minor": 0})
        self.assertEqual(mc["modules_checked"], 6)
        self.assertEqual(sorted(mc["modules"].keys()), sorted(h33.IN_SCOPE_MODELS))

    def test_live_cuda_vs_cpu_bit_exact(self) -> None:
        inf = self.report["inference_v1_0_0"]
        self.assertTrue(inf["bit_exact_match"])
        self.assertEqual(len(inf["cpu"]["token_ids"]), 16)
        self.assertEqual(inf["cpu"]["token_ids"], inf["cuda_gpu0"]["token_ids"])

    def test_atomic_update_and_rollback(self) -> None:
        ur = self.report["update_and_rollback"]
        self.assertEqual(ur["updated_to"], "1.1.0")
        self.assertTrue(ur["v1_1_0_cuda_bit_exact"])
        self.assertEqual(ur["rolled_back_from"], "1.1.0")
        self.assertEqual(ur["active_after_rollback"], "1.0.0")
        self.assertTrue(ur["post_rollback_cuda_bit_exact"])
        for mid in h33.IN_SCOPE_MODELS:
            self.assertEqual(ur["modules_after_rollback"][mid], "1.0.0")

    def test_offline_bundle_zero_network_setup(self) -> None:
        off = self.report["offline_bundle_setup"]
        self.assertTrue(off["zero_network_server_stopped"])
        self.assertEqual(off["installed_version"], "1.0.0")
        self.assertEqual(sorted(off["modules_installed"]), sorted(h33.IN_SCOPE_MODELS))
        self.assertTrue(off["module_check_passed"])
        self.assertGreaterEqual(off["cuda_device_count"], 1)
        self.assertTrue(off["cuda_inference_bit_exact"])
        self.assertEqual(
            off["cuda_inference_token_ids_csv"],
            self.report["inference_v1_0_0"]["cpu"]["token_ids_csv"],
        )

    def test_negative_security_checks_fail_closed(self) -> None:
        neg = self.report["negative_security_checks"]
        for check_name in (
            "forged_ed25519_signature",
            "tampered_index_payload",
            "tampered_archive_sha256",
            "tampered_offline_bundle",
        ):
            with self.subTest(check=check_name):
                self.assertTrue(neg[check_name]["passed"])
                self.assertEqual(neg[check_name]["leftover_artifacts"], [])


class TestH33OfflineZeroNetworkIsolation(unittest.TestCase):
    """Prove structurally that offline setup --from performs zero urllib network calls."""

    def test_setup_from_bundle_makes_zero_network_calls(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-h33-zero-net-") as td:
            root = Path(td)
            fake_engine = root / "maya-core"
            fake_engine.write_bytes(b"#!/bin/sh\necho cpu\n")
            fake_engine.chmod(0o755)
            fake_pack = root / "maya-backend-cuda13.so"
            fake_pack.write_bytes(b"\x7fELF-mock-cuda13-pack")

            staged = h33.stage_multi_version_release(
                root / "staging",
                engine_bin=fake_engine,
                cuda13_pack=fake_pack,
                repo_root=REPO_ROOT,
                versions=("1.0.0",),
                compresslevel=1,
            )
            mgr_b = h33.DryRunInstallManager(root / "data_src", public_key=staged.public_key_hex)
            bundle_zip = root / "offline.zip"
            mgr_b.create_offline_bundle(
                bundle_zip,
                staged.index_v1,
                root / "staging",
                version="1.0.0",
                packs=("cuda13",),
                modules=h33.IN_SCOPE_MODELS,
            )

            def _forbid_network(*args: object, **kwargs: object) -> None:
                raise AssertionError("network call attempted during offline setup --from")

            mgr_off = h33.DryRunInstallManager(root / "data_offline", public_key=staged.public_key_hex)
            with mock.patch.object(urllib.request, "urlopen", side_effect=_forbid_network), mock.patch.object(
                urllib.request.OpenerDirector, "open", side_effect=_forbid_network
            ):
                res = mgr_off.setup_from_bundle(bundle_zip)

            self.assertEqual(res["version"], "1.0.0")
            self.assertEqual(sorted(res["modules"].keys()), sorted(h33.IN_SCOPE_MODELS))
            mc = mgr_off.module_check_all(h33.IN_SCOPE_MODELS)
            self.assertTrue(mc["ok"])
            self.assertEqual(mc["modules_checked"], 6)


class TestH33WindowsMsvcPortabilityGate(unittest.TestCase):
    """Verify the Windows MSVC /W4 /WX portability fix and static gate."""

    def test_phase_c2_uses_std_atomic_ref(self) -> None:
        cpp_path = REPO_ROOT / "tests" / "maya-core" / "test_phase_c2_ds4_nc_v1241.cpp"
        text = cpp_path.read_text(encoding="utf-8")
        self.assertNotIn("__atomic_store_n", text)
        self.assertIn("std::atomic_ref<uint32_t>", text)

    def test_windows_portability_audit_clean(self) -> None:
        gate = h33.run_windows_msvc_full_tree_gate(REPO_ROOT)
        self.assertTrue(
            gate["passed"],
            msg="Windows MSVC full-tree gate failures: " + json.dumps(gate["checks"], indent=2),
        )
        self.assertEqual(gate["passed_checks"], gate["total_checks"])
        self.assertEqual(gate["total_checks"], 7)


class TestH33CrossPlatformAndFull1aHardening(unittest.TestCase):
    """Cross-platform pack helpers, UTF-8 canonical bytes, fail-closed partial skip, and full-1a gates."""

    def test_pack_id_inference_and_platform_filenames(self) -> None:
        self.assertEqual(h33.infer_pack_id(Path("/tmp/packs/sycl/maya-backend-sycl.dll")), "sycl")
        self.assertEqual(h33.infer_pack_id(Path("/tmp/packs/hip/maya-backend-hip.so")), "hip")
        self.assertEqual(h33.infer_pack_id(Path("/tmp/foo/libx.so"), "cuda12"), "cuda12")
        self.assertEqual(h33._exe_name_for_platform("win-x64"), "maya-core.exe")
        self.assertEqual(h33._exe_name_for_platform("linux-x86_64"), "maya-core")
        self.assertEqual(h33._pack_lib_name("sycl", "win-x64"), "maya-backend-sycl.dll")
        self.assertEqual(h33._pack_lib_name("metal", "macos-arm64"), "maya-backend-metal.dylib")
        self.assertEqual(h33._pack_vendor("cuda12"), "cuda")
        self.assertEqual(h33._pack_vendor("sycl"), "sycl")

    def test_canonical_unsigned_bytes_utf8_and_nonfinite_rejection(self) -> None:
        raw = h33.canonical_unsigned_bytes({"note": "caf\u00e9", "signature": "ignored"})
        self.assertIn("caf\u00e9".encode("utf-8"), raw)
        self.assertNotIn(b"signature", raw)
        with self.assertRaises(ValueError):
            h33.canonical_unsigned_bytes({"bad": float("nan")})

    def test_stage_embeds_maya_core_license_and_supports_sycl_pack(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-h33-sycl-") as td:
            root = Path(td)
            fake_engine = root / "maya-core.exe"
            fake_engine.write_bytes(b"MZ-fake-win-core")
            fake_pack = root / "maya-backend-sycl.dll"
            fake_pack.write_bytes(b"MZ-fake-win-sycl")
            staged = h33.stage_multi_version_release(
                root / "staging",
                engine_bin=fake_engine,
                cuda13_pack=fake_pack,
                pack_id="sycl",
                platform_id="win-x64",
                repo_root=REPO_ROOT,
                versions=("2.0.0",),
                compresslevel=1,
            )
            self.assertIn("sycl", staged.index_v1["packs"])
            self.assertNotIn("cuda12", staged.index_v1["packs"])
            core_zip = root / "staging" / "maya-core-2.0.0-win-x64.zip"
            with zipfile.ZipFile(core_zip, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("maya-core.exe", names)
                self.assertIn("LICENSE", names)
                self.assertIn("LICENSES.md", names)
                self.assertIn("LICENSE.maya-core", names)

    def test_skip_win_gate_fails_closed_without_allow_partial(self) -> None:
        fake_res = {
            "passed": True,
            "release_gate_complete": False,
            "skipped_required_checks": ["windows_msvc_full_tree_gate"],
            "total_timing_ms": 1.0,
            "pack_id": "cuda13",
            "effective_backend": "cpu",
            "engine_discovery": {"packs_devices": {"gpu_device_count": 0, "cuda_device_count": 0}},
            "inference_v1_0_0": {"bit_exact_match": True, "cuda_gpu0": {"token_ids_csv": "1,2"}},
        }
        with mock.patch.object(h33, "run_full_dryrun", return_value=dict(fake_res)):
            out_fail = io.StringIO()
            with redirect_stdout(out_fail):
                rc_fail = h33.main(["--skip-win-gate", "--json"])
            self.assertEqual(rc_fail, 1)
            payload = json.loads(out_fail.getvalue())
            self.assertFalse(payload["passed"])
            self.assertIn("windows_msvc_full_tree_gate", payload["error"])

        with mock.patch.object(h33, "run_full_dryrun", return_value=dict(fake_res)):
            out_ok = io.StringIO()
            with redirect_stdout(out_ok):
                rc_ok = h33.main(["--skip-win-gate", "--allow-partial", "--json"])
            self.assertEqual(rc_ok, 0)
            self.assertTrue(json.loads(out_ok.getvalue())["passed"])

    def test_full_1a_gate_commands_fail_loudly_on_missing_script(self) -> None:
        self.assertEqual(len(h33.FULL_1A_GATE_COMMANDS), 7)
        with tempfile.TemporaryDirectory(prefix="maya-h33-missing-gate-") as td:
            res = h33.run_windows_msvc_full_tree_gate(Path(td), retirement_mode="full-1a")
            self.assertFalse(res["passed"])
            self.assertEqual(res["retirement_mode"], "full-1a")
            self.assertEqual(res["passed_checks"], 0)
            self.assertTrue(all("missing_script:" in c["summary"] for c in res["checks"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
