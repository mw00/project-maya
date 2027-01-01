#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/packs.md, docs/maya-core/spec/modules.md
"""Comprehensive unit tests for tools/maya_core_release_pack.py (Task H19)."""

from __future__ import annotations

import ast
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import maya_core_release_pack as rp  # noqa: E402

VERSION = (REPO_ROOT / "VERSION").read_text(encoding="utf-8").strip()


# Official RFC 8032 Section 7.1 Ed25519 test vectors (Tests 1, 2, and 3).
RFC8032_VECTORS = (
    # TEST 1 (empty message)
    (
        bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60"),
        bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"),
        b"",
        bytes.fromhex(
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
            "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
        ),
    ),
    # TEST 2 (1-byte message 0x72)
    (
        bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb"),
        bytes.fromhex("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c"),
        bytes.fromhex("72"),
        bytes.fromhex(
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
            "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"
        ),
    ),
    # TEST 3 (2-byte message 0xaf82)
    (
        bytes.fromhex("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7"),
        bytes.fromhex("fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025"),
        bytes.fromhex("af82"),
        bytes.fromhex(
            "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac"
            "18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a"
        ),
    ),
)

FIXED_TEST_SEED = bytes.fromhex(
    "0102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f20"
)


def _create_fake_build_inputs(root: Path) -> tuple[Path, dict[str, Path], dict[str, Path]]:
    """Create synthetic local engine binary, 4 backend packs, and 6 in-scope module libs."""
    bin_dir = root / "build"
    bin_dir.mkdir(parents=True, exist_ok=True)
    engine_bin = bin_dir / "maya-core"
    engine_bin.write_bytes(b"\x7fELF-maya-core-dry-run-engine-v1\n")

    packs: dict[str, Path] = {}
    # Single-file packs for cuda13, hip, metal; multi-file directory pack for sycl.
    for backend in ("cuda13", "hip", "metal"):
        ext = ".dylib" if backend == "metal" else ".so"
        pfile = bin_dir / f"maya-backend-{backend}{ext}"
        pfile.write_bytes(f"maya-pack-{backend}-binary-payload\n".encode("utf-8"))
        packs[backend] = pfile

    sycl_dir = bin_dir / "sycl_pack"
    sycl_dir.mkdir(parents=True, exist_ok=True)
    (sycl_dir / "maya-backend-sycl.so").write_bytes(b"maya-pack-sycl-binary-payload\n")
    (sycl_dir / "libumf.so").write_bytes(b"maya-pack-sycl-umf-runtime\n")
    packs["sycl"] = sycl_dir

    modules: dict[str, Path] = {}
    for mod_id in rp.IN_SCOPE_MODELS:
        mfile = bin_dir / f"maya-model-{mod_id}.so"
        mfile.write_bytes(f"maya-module-{mod_id}-binary-payload\n".encode("utf-8"))
        modules[mod_id] = mfile

    return engine_bin, packs, modules


class TestEd25519Implementation(unittest.TestCase):
    def test_rfc8032_vectors_pure_python(self) -> None:
        for idx, (seed, expected_pub, msg, expected_sig) in enumerate(RFC8032_VECTORS, 1):
            with self.subTest(vector=idx):
                pub = rp.ed25519_public_key_from_seed(seed, backend="pure")
                self.assertEqual(pub, expected_pub)
                sig = rp.ed25519_sign(seed, msg, backend="pure")
                self.assertEqual(sig, expected_sig)
                self.assertTrue(rp.ed25519_verify(pub, msg, sig, backend="pure"))
                # Tampered message must fail.
                self.assertFalse(rp.ed25519_verify(pub, msg + b"\x00", sig, backend="pure"))
                # Tampered signature byte must fail.
                bad_sig = bytearray(sig)
                bad_sig[-1] ^= 0x01
                self.assertFalse(rp.ed25519_verify(pub, msg, bytes(bad_sig), backend="pure"))
                # Malleable S >= L must fail.
                high_s = sig[:32] + rp._ED_L.to_bytes(32, "little")
                self.assertFalse(rp.ed25519_verify(pub, msg, high_s, backend="pure"))

    def test_cross_backend_parity_with_cryptography(self) -> None:
        if not rp.HAS_CRYPTOGRAPHY:
            self.skipTest("cryptography package not installed")
        msg = b"maya-core-h19-ed25519-cross-backend-check"
        pub_pure = rp.ed25519_public_key_from_seed(FIXED_TEST_SEED, backend="pure")
        pub_crypto = rp.ed25519_public_key_from_seed(FIXED_TEST_SEED, backend="cryptography")
        self.assertEqual(pub_pure, pub_crypto)

        sig_pure = rp.ed25519_sign(FIXED_TEST_SEED, msg, backend="pure")
        sig_crypto = rp.ed25519_sign(FIXED_TEST_SEED, msg, backend="cryptography")
        self.assertEqual(sig_pure, sig_crypto)

        self.assertTrue(rp.ed25519_verify(pub_crypto, msg, sig_pure, backend="cryptography"))
        self.assertTrue(rp.ed25519_verify(pub_pure, msg, sig_crypto, backend="pure"))


class TestReleasePackH19(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="maya_h19_")
        self.tmp_path = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_no_network_imports_in_packager(self) -> None:
        """Strictly local dry-run packager must never import network modules."""
        src = (TOOLS_DIR / "maya_core_release_pack.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden = {"urllib", "http", "socket", "requests", "ftplib", "smtplib", "ssl", "httpx", "aiohttp"}
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".", 1)[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".", 1)[0])
        self.assertEqual(imported & forbidden, set())

    def test_full_dry_run_assembly_and_verify(self) -> None:
        """Full dry-run assembly of engine + 4 backend packs + all 6 in-scope modules + SDK headers."""
        engine_bin, packs, modules = _create_fake_build_inputs(self.tmp_path / "inputs")
        out_dir = self.tmp_path / "staging"

        staged = rp.stage_release(
            out_dir=out_dir,
            engine_bin=engine_bin,
            version="1.2.35",
            platform_id="linux-x86_64",
            packs=packs,
            modules=modules,
            repo_root=REPO_ROOT,
        )

        self.assertTrue(staged.ephemeral_key)
        self.assertEqual(staged.version, "1.2.35")
        self.assertEqual(staged.platform, "linux-x86_64")
        self.assertEqual(staged.abi_semver, "1.0.0")
        self.assertTrue(staged.index["dry_run"])

        # Check engine archive contents (engine binary + LICENSE + LICENSES.md + all include/maya/*.h).
        engine_zip = out_dir / "maya-core-1.2.35-linux-x86_64.zip"
        self.assertTrue(engine_zip.is_file())
        expected_sdk_headers = sorted(
            f"include/maya/{p.name}"
            for p in (REPO_ROOT / "maya-core" / "include" / "maya").iterdir()
            if p.suffix in (".h", ".hpp")
        )
        self.assertGreaterEqual(len(expected_sdk_headers), 10)
        with zipfile.ZipFile(engine_zip, "r") as zf:
            names = zf.namelist()
            self.assertEqual(names, sorted(names))
            self.assertIn("bin/maya-core", names)
            self.assertIn("LICENSE", names)
            self.assertIn("LICENSES.md", names)
            for hdr in expected_sdk_headers:
                self.assertIn(hdr, names)
            for info in zf.infolist():
                self.assertEqual(info.date_time, rp.FIXED_ZIP_DATE_TIME)

        # Check all 4 backend pack zips.
        for backend in rp.ALLOWED_BACKENDS:
            pzip = out_dir / f"maya-pack-{backend}-1.2.35-linux-x86_64.zip"
            self.assertTrue(pzip.is_file(), f"missing pack zip for {backend}")
            self.assertIn(backend, staged.index["packs"])

        # Check all 6 in-scope model module zips.
        for mod_id in rp.IN_SCOPE_MODELS:
            mzip = out_dir / f"maya-module-{mod_id}-1.2.35-linux-x86_64.zip"
            self.assertTrue(mzip.is_file(), f"missing module zip for {mod_id}")
            self.assertIn(mod_id, staged.index["modules"])
            with zipfile.ZipFile(mzip, "r") as zf:
                names = zf.namelist()
                self.assertIn(f"modules/{mod_id}/manifest.json", names)
                self.assertIn(f"modules/{mod_id}/maya-model-{mod_id}.so", names)

        # Check index.json and index.json.sig consistency.
        self.assertEqual(
            (out_dir / "index.json.sig").read_text(encoding="ascii").strip(),
            staged.index["signature"],
        )

        # Verify cleanly with both pure-Python and auto/cryptography backends.
        for backend in ("pure", "auto"):
            vres = rp.verify_staging_dir(out_dir, staged.public_key_hex, ed25519_backend=backend)
            self.assertTrue(vres.ok, f"verify failed under {backend}: {vres.errors}")
            self.assertEqual(vres.checked_archives, 1 + 4 + 6)
            self.assertEqual(sorted(vres.checked_packs), sorted(rp.ALLOWED_BACKENDS))
            self.assertEqual(sorted(vres.checked_modules), sorted(rp.IN_SCOPE_MODELS))

        # Verify CLI --verify returns 0 and emits valid JSON.
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = rp.main(["--verify", str(out_dir), "--pubkey", staged.public_key_hex, "--json"])
        self.assertEqual(rc, 0)
        cli_report = json.loads(buf.getvalue())
        self.assertTrue(cli_report["ok"])
        self.assertEqual(cli_report["checked_archives"], 11)

    def test_reject_out_of_scope_modules(self) -> None:
        """Strictly refuse mm3, ling, qwen38, glm53-744b, ik2-small, and any unknown ID."""
        engine_bin, _, _ = _create_fake_build_inputs(self.tmp_path / "inputs")
        fake_mod = self.tmp_path / "inputs" / "fake_out_of_scope.so"
        fake_mod.write_bytes(b"fake-out-of-scope-binary\n")

        rejected_ids = ("mm3", "ling", "qwen38", "glm53-744b", "ik2-small", "unknown-model")
        for bad_id in rejected_ids:
            with self.subTest(module_id=bad_id):
                out_dir = self.tmp_path / f"reject_{bad_id}"
                with self.assertRaises(rp.OutOfScopeModuleError):
                    rp.stage_release(
                        out_dir=out_dir,
                        engine_bin=engine_bin,
                        version="1.2.35",
                        platform_id="linux-x86_64",
                        modules={bad_id: fake_mod},
                        repo_root=REPO_ROOT,
                    )
                # Staging directory must not have been populated on rejection.
                self.assertFalse(out_dir.exists())

        # Also verify CLI returns non-zero exit code for mm3, ling, qwen38.
        for bad_id in ("mm3", "ling", "qwen38"):
            out_dir = self.tmp_path / f"cli_reject_{bad_id}"
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                rc = rp.main([
                    "--out-dir", str(out_dir),
                    "--engine-bin", str(engine_bin),
                    "--version", "1.2.35",
                    "--platform", "linux-x86_64",
                    "--module", f"{bad_id}={fake_mod}",
                ])
            self.assertNotEqual(rc, 0)
            self.assertIn(bad_id, err_buf.getvalue())
            self.assertFalse(out_dir.exists())

    def test_reject_unsupported_backend_pack(self) -> None:
        engine_bin, _, _ = _create_fake_build_inputs(self.tmp_path / "inputs")
        bad_pack = self.tmp_path / "inputs" / "maya-backend-vulkan.so"
        bad_pack.write_bytes(b"fake-vulkan\n")
        with self.assertRaises(rp.ReleasePackError):
            rp.stage_release(
                out_dir=self.tmp_path / "bad_pack_out",
                engine_bin=engine_bin,
                version="1.2.35",
                platform_id="linux-x86_64",
                packs={"vulkan": bad_pack},
                repo_root=REPO_ROOT,
            )

    def test_deterministic_reproducible_sha256_across_two_builds(self) -> None:
        """Repeated builds with different file mtimes and input dict order produce identical SHA256s."""
        engine_bin_a, packs_a, modules_a = _create_fake_build_inputs(self.tmp_path / "inputs_a")
        engine_bin_b, packs_b, modules_b = _create_fake_build_inputs(self.tmp_path / "inputs_b")

        # Shift mtimes on inputs_b by +10000 seconds to prove mtime independence.
        for p in (self.tmp_path / "inputs_b").rglob("*"):
            if p.is_file():
                os.utime(p, (1700000000, 1700010000))

        # Reverse pack and module dict insertion orders for build B.
        packs_b_rev = dict(reversed(list(packs_b.items())))
        modules_b_rev = dict(reversed(list(modules_b.items())))

        out_a = self.tmp_path / "repro_a"
        out_b = self.tmp_path / "repro_b"

        res_a = rp.stage_release(
            out_dir=out_a,
            engine_bin=engine_bin_a,
            version="1.2.35",
            platform_id="linux-x86_64",
            packs=packs_a,
            modules=modules_a,
            repo_root=REPO_ROOT,
            signing_seed=FIXED_TEST_SEED,
        )
        res_b = rp.stage_release(
            out_dir=out_b,
            engine_bin=engine_bin_b,
            version="1.2.35",
            platform_id="linux-x86_64",
            packs=packs_b_rev,
            modules=modules_b_rev,
            repo_root=REPO_ROOT,
            signing_seed=FIXED_TEST_SEED,
        )

        files_a = sorted(p.relative_to(out_a).as_posix() for p in out_a.rglob("*") if p.is_file())
        files_b = sorted(p.relative_to(out_b).as_posix() for p in out_b.rglob("*") if p.is_file())
        self.assertEqual(files_a, files_b)

        for fname in files_a:
            sha_a, size_a = rp.sha256_file(out_a / fname)
            sha_b, size_b = rp.sha256_file(out_b / fname)
            self.assertEqual(size_a, size_b, f"size mismatch for {fname}")
            self.assertEqual(sha_a, sha_b, f"SHA256 mismatch for {fname}")

        self.assertEqual(res_a.signature_hex, res_b.signature_hex)
        self.assertEqual(res_a.index, res_b.index)

    def _stage_clean_copy(self, name: str) -> tuple[Path, rp.StageResult]:
        engine_bin, packs, modules = _create_fake_build_inputs(self.tmp_path / f"in_{name}")
        out_dir = self.tmp_path / f"stage_{name}"
        staged = rp.stage_release(
            out_dir=out_dir,
            engine_bin=engine_bin,
            version="1.2.35",
            platform_id="linux-x86_64",
            packs=packs,
            modules=modules,
            repo_root=REPO_ROOT,
            signing_seed=FIXED_TEST_SEED,
        )
        return out_dir, staged

    def test_tamper_zip_bytes_fails_closed(self) -> None:
        """Flipping a single byte in engine, pack, or module zip fails verification."""
        base_dir, staged = self._stage_clean_copy("zip_tamper_base")
        targets = (
            staged.index["engine"]["filename"],
            staged.index["packs"]["cuda13"]["filename"],
            staged.index["modules"]["qwen4moe"]["filename"],
        )
        for target_name in targets:
            with self.subTest(target=target_name):
                work = self.tmp_path / f"tamper_{target_name}"
                shutil.copytree(base_dir, work)
                zpath = rp.resolve_stage_generation_dir(work) / target_name
                data = bytearray(zpath.read_bytes())
                data[len(data) // 2] ^= 0x01
                zpath.write_bytes(bytes(data))

                vres = rp.verify_staging_dir(work, staged.public_key_hex)
                self.assertFalse(vres.ok)
                self.assertTrue(any("sha256 mismatch" in e for e in vres.errors), vres.errors)

    def test_tamper_index_json_semantic_and_whitespace_fails_closed(self) -> None:
        """Tampering any byte in index.json (semantic field or whitespace) fails closed."""
        base_dir, staged = self._stage_clean_copy("index_tamper_base")

        # Case 1: semantic modification (version string mutated)
        work_sem = self.tmp_path / "tamper_index_semantic"
        shutil.copytree(base_dir, work_sem)
        idx_path = rp.resolve_stage_generation_dir(work_sem) / "index.json"
        raw = idx_path.read_text(encoding="utf-8")
        idx_path.write_text(raw.replace('"1.2.35"', '"1.2.36"', 1), encoding="utf-8")
        vres_sem = rp.verify_staging_dir(work_sem, staged.public_key_hex)
        self.assertFalse(vres_sem.ok)
        self.assertTrue(any("Ed25519 signature verification FAILED" in e for e in vres_sem.errors), vres_sem.errors)

        # Case 2: single trailing space appended to index.json (raw byte tamper)
        work_ws = self.tmp_path / "tamper_index_ws"
        shutil.copytree(base_dir, work_ws)
        idx_ws = rp.resolve_stage_generation_dir(work_ws) / "index.json"
        idx_ws.write_bytes(idx_ws.read_bytes() + b" ")
        vres_ws = rp.verify_staging_dir(work_ws, staged.public_key_hex)
        self.assertFalse(vres_ws.ok)
        self.assertTrue(any("canonical rendered format" in e for e in vres_ws.errors), vres_ws.errors)

        # Case 3: single byte flipped in index.json.sig
        work_sig = self.tmp_path / "tamper_sig_file"
        shutil.copytree(base_dir, work_sig)
        sig_path = rp.resolve_stage_generation_dir(work_sig) / "index.json.sig"
        sig_txt = sig_path.read_text(encoding="ascii").strip()
        flipped = ("0" if sig_txt[0] != "0" else "1") + sig_txt[1:]
        sig_path.write_text(flipped + "\n", encoding="ascii")
        vres_sig = rp.verify_staging_dir(work_sig, staged.public_key_hex)
        self.assertFalse(vres_sig.ok)
        self.assertTrue(any("does not match index.json.sig" in e for e in vres_sig.errors), vres_sig.errors)

        # Case 4: wrong verification public key
        other_pub = rp.ed25519_public_key_from_seed(b"\xff" * 32).hex()
        vres_key = rp.verify_staging_dir(base_dir, other_pub)
        self.assertFalse(vres_key.ok)
        self.assertTrue(any("Ed25519 signature verification FAILED" in e for e in vres_key.errors), vres_key.errors)

        # Case 5: unindexed extra zip dropped into staging dir
        work_extra = self.tmp_path / "tamper_extra_zip"
        shutil.copytree(base_dir, work_extra)
        (rp.resolve_stage_generation_dir(work_extra) / "maya-module-mm3-1.2.35-linux-x86_64.zip").write_bytes(b"PK\x05\x06" + b"\x00" * 18)
        vres_extra = rp.verify_staging_dir(work_extra, staged.public_key_hex)
        self.assertFalse(vres_extra.ok)
        self.assertTrue(any("unindexed extra zip files" in e for e in vres_extra.errors), vres_extra.errors)

    def test_verify_rejects_resigned_out_of_scope_module_in_index(self) -> None:
        """Even if signed by the trusted key, an out-of-scope module in index.json must fail verification."""
        work, staged = self._stage_clean_copy("resigned_oos")
        gen_work = rp.resolve_stage_generation_dir(work)
        idx_path = gen_work / "index.json"
        sig_path = gen_work / "index.json.sig"
        doc = json.loads(idx_path.read_text(encoding="utf-8"))
        doc["modules"]["mm3"] = {
            "display_name": "MiniMax M3",
            "entries": ["modules/mm3/manifest.json", "modules/mm3/maya-model-mm3.so"],
            "filename": "maya-module-mm3-1.2.35-linux-x86_64.zip",
            "formats": ["gguf"],
            "gguf_architecture": ["minimax_m3"],
            "hf_model_types": ["minimax_m3"],
            "id": "mm3",
            "manifest_sha256": "0" * 64,
            "module_abi": {"major": 1, "minor": 0},
            "sha256": "0" * 64,
            "size": 100,
        }
        sig_hex = rp.ed25519_sign(FIXED_TEST_SEED, rp.canonical_unsigned_bytes(doc)).hex()
        doc["signature"] = sig_hex
        idx_path.write_bytes(rp.render_index_json(doc))
        sig_path.write_text(sig_hex + "\n", encoding="ascii")

        vres = rp.verify_staging_dir(work, staged.public_key_hex)
        self.assertFalse(vres.ok)
        self.assertTrue(any("mm3" in e and "out-of-scope" in e for e in vres.errors), vres.errors)

    def test_module_directory_with_catalog_and_key_file(self) -> None:
        """Module directory with manifest.json + catalog.json + binary stages and verifies cleanly."""
        engine_bin, _, _ = _create_fake_build_inputs(self.tmp_path / "dir_in")
        mod_dir = self.tmp_path / "dir_in" / "qwen4moe_pkg"
        mod_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / "models" / "qwen4moe" / "manifest.json", mod_dir / "manifest.json")
        (mod_dir / "catalog.json").write_text(
            json.dumps({"quants": {"Q4_K_M": {"defaults": {"ctx_max": 32768}}}}, indent=2) + "\n",
            encoding="utf-8",
        )
        (mod_dir / "maya-model-qwen4moe.so").write_bytes(b"qwen4moe-dir-binary\n")

        key_file = self.tmp_path / "dir_in" / "test_key.hex"
        key_file.write_text(FIXED_TEST_SEED.hex() + "\n", encoding="ascii")

        out_dir = self.tmp_path / "dir_out"
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = rp.main([
                "--out-dir", str(out_dir),
                "--engine-bin", str(engine_bin),
                "--version", "1.2.35",
                "--platform", "linux-x86_64",
                "--module", f"qwen4moe={mod_dir}",
                "--signing-key-file", str(key_file),
                "--json",
            ])
        self.assertEqual(rc, 0)
        summary = json.loads(buf.getvalue())
        self.assertFalse(summary["ephemeral_key"])

        vres = rp.verify_staging_dir(out_dir, summary["public_key"])
        self.assertTrue(vres.ok, vres.errors)
        mzip = out_dir / "maya-module-qwen4moe-1.2.35-linux-x86_64.zip"
        with zipfile.ZipFile(mzip, "r") as zf:
            self.assertIn("modules/qwen4moe/catalog.json", zf.namelist())

    def test_verify_rejects_corrupt_manifest_schema_inside_resigned_module_zip(self) -> None:
        """Even if re-zipped and re-signed, an invalid manifest schema inside a module zip fails closed."""
        work, staged = self._stage_clean_copy("bad_manifest_inner")
        gen_work = rp.resolve_stage_generation_dir(work)
        mzip = gen_work / staged.index["modules"]["ik2"]["filename"]
        bad_manifest = json.dumps({"schema": 99, "id": "ik2", "display_name": "Bad"}).encode("utf-8")
        art = rp.build_deterministic_zip(
            mzip,
            [
                rp.ZipEntry("modules/ik2/manifest.json", bad_manifest, executable=False),
                rp.ZipEntry("modules/ik2/maya-model-ik2.so", b"ik2-bin\n", executable=True),
            ],
        )
        idx_path = gen_work / "index.json"
        sig_path = gen_work / "index.json.sig"
        doc = json.loads(idx_path.read_text(encoding="utf-8"))
        doc["modules"]["ik2"]["sha256"] = art.sha256
        doc["modules"]["ik2"]["size"] = art.size
        doc["modules"]["ik2"]["manifest_sha256"] = rp.sha256_bytes(bad_manifest)
        sig_hex = rp.ed25519_sign(FIXED_TEST_SEED, rp.canonical_unsigned_bytes(doc)).hex()
        doc["signature"] = sig_hex
        idx_path.write_bytes(rp.render_index_json(doc))
        sig_path.write_text(sig_hex + "\n", encoding="ascii")

        vres = rp.verify_staging_dir(work, staged.public_key_hex)
        self.assertFalse(vres.ok)
        self.assertTrue(any("unsupported manifest schema" in e for e in vres.errors), vres.errors)

    def test_cli_end_to_end_subprocess(self) -> None:
        """End-to-end CLI subprocess invocation for both assembly and --verify."""
        engine_bin, packs, modules = _create_fake_build_inputs(self.tmp_path / "cli_in")
        out_dir = self.tmp_path / "cli_out"
        script = str(TOOLS_DIR / "maya_core_release_pack.py")

        cmd = [
            sys.executable,
            "-W",
            "error::ResourceWarning",
            script,
            "--out-dir",
            str(out_dir),
            "--engine-bin",
            str(engine_bin),
            "--version",
            "1.2.35",
            "--platform",
            "linux-x86_64",
            "--signing-key-hex",
            FIXED_TEST_SEED.hex(),
            "--ed25519-backend",
            "pure",
            "--json",
        ]
        for b, p in packs.items():
            cmd.extend(["--pack", f"{b}={p}"])
        for m, p in modules.items():
            cmd.extend(["--module", f"{m}={p}"])

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        staged_json = json.loads(proc.stdout)
        self.assertTrue(staged_json["ok"])
        self.assertEqual(staged_json["ed25519_backend"], "pure")

        vproc = subprocess.run(
            [
                sys.executable,
                "-W",
                "error::ResourceWarning",
                script,
                "--verify",
                str(out_dir),
                "--pubkey",
                staged_json["public_key"],
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(vproc.returncode, 0, vproc.stderr)
        verified_json = json.loads(vproc.stdout)
        self.assertTrue(verified_json["ok"])
        self.assertEqual(verified_json["checked_archives"], 11)


class TestProductionPackagingAndNotices(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="maya_h19_prod_")
        self.tmp_path = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_native_elf(self, path: Path, tag: str) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = b"\x7fELF\x02\x01\x01\x00" + (tag.encode("ascii") * 16) + (b"\x00" * 64)
        path.write_bytes(payload)
        return path

    def _make_clean_app_dir(self, root: Path) -> Path:
        import shutil
        app_dir = root / "maya_app"
        shutil.copytree(REPO_ROOT / "maya_app", app_dir, ignore=shutil.ignore_patterns("__pycache__", "*.spec"))
        return app_dir

    def test_engine_archive_embeds_maya_core_license(self) -> None:
        engine_bin, packs, modules = _create_fake_build_inputs(self.tmp_path / "lic_in")
        out_dir = self.tmp_path / "lic_out"
        staged = rp.stage_release(
            out_dir=out_dir,
            engine_bin=engine_bin,
            version="2.0.0",
            platform_id="linux-x86_64",
            packs={"cuda13": packs["cuda13"]},
            modules={"qwen4moe": modules["qwen4moe"]},
            repo_root=REPO_ROOT,
            signing_seed=FIXED_TEST_SEED,
        )
        gen_out = rp.resolve_stage_generation_dir(out_dir)
        ezip = gen_out / staged.index["engine"]["filename"]
        with zipfile.ZipFile(ezip, "r") as zf:
            names = set(zf.namelist())
            self.assertIn("LICENSE", names)
            self.assertIn("LICENSES.md", names)
            self.assertIn("LICENSE.maya-core", names)

    def test_production_staging_pinned_keys_repo_native_magic_and_app_notices(self) -> None:
        from unittest import mock as _mock
        from maya_app.install import repo_identity as _ri
        eng = self._make_native_elf(self.tmp_path / "bin" / "maya-core", "core-elf")
        p_cuda13 = self._make_native_elf(self.tmp_path / "bin" / "maya-backend-cuda13.so", "cuda13-elf")
        mods = {
            mid: self._make_native_elf(self.tmp_path / "bin" / f"maya-model-{mid}.so", f"{mid}-elf")
            for mid in rp.IN_SCOPE_MODELS
        }
        app_dir = self._make_clean_app_dir(self.tmp_path / "src_app")
        pub_hex = rp.ed25519_public_key_from_seed(FIXED_TEST_SEED, backend="pure").hex()

        # 1. Default enforce_pinned_key=True rejects unpinned key.
        with self.assertRaises(rp.ReleasePackError):
            rp.stage_production_release(
                out_dir=self.tmp_path / "unpinned_out",
                engine_bin=eng,
                version=VERSION,
                platform_id="linux-x86_64",
                base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{VERSION}",
                signing_seed=FIXED_TEST_SEED,
                packs={"cuda13": p_cuda13},
                modules=mods,
                app_dir=app_dir,
                repo_root=REPO_ROOT,
                ed25519_backend="pure",
            )

        with _mock.patch.dict(_ri.PINNED_RELEASE_PUBLIC_KEYS, {rp.DEFAULT_PRODUCTION_KEY_ID: pub_hex}, clear=True):
            # 2. Private dev repo slug is rejected.
            with self.assertRaises(rp.ReleasePackError):
                rp.stage_production_release(
                    out_dir=self.tmp_path / "bad_repo_out",
                    engine_bin=eng,
                    version=VERSION,
                    platform_id="linux-x86_64",
                    base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{VERSION}",
                    signing_seed=FIXED_TEST_SEED,
                    packs={"cuda13": p_cuda13},
                    modules=mods,
                    app_dir=app_dir,
                    repo="mw00/" + "Project-" + "Maya-Dev",
                    repo_root=REPO_ROOT,
                    ed25519_backend="pure",
                )

            # 3. Placeholder or wrong-platform magic is rejected.
            bad_eng = self.tmp_path / "bin" / "bad-engine"
            bad_eng.write_bytes(b"placeholder-not-an-elf" * 5)
            with self.assertRaises(rp.ReleasePackError):
                rp.stage_production_release(
                    out_dir=self.tmp_path / "bad_magic_out",
                    engine_bin=bad_eng,
                    version=VERSION,
                    platform_id="linux-x86_64",
                    base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{VERSION}",
                    signing_seed=FIXED_TEST_SEED,
                    packs={"cuda13": p_cuda13},
                    modules=mods,
                    app_dir=app_dir,
                    repo_root=REPO_ROOT,
                    ed25519_backend="pure",
                )

            # 4. Complete valid production release stages and verifies cleanly.
            prod_out = self.tmp_path / "prod_ok"
            staged = rp.stage_production_release(
                out_dir=prod_out,
                engine_bin=eng,
                version=VERSION,
                platform_id="linux-x86_64",
                base_url=f"https://github.com/mw00/MayaEngine/releases/download/v{VERSION}",
                signing_seed=FIXED_TEST_SEED,
                packs={"cuda13": p_cuda13},
                modules=mods,
                app_dir=app_dir,
                repo_root=REPO_ROOT,
                enforce_version_consistency=False,
                ed25519_backend="pure",
            )
            self.assertEqual(staged.index["schema"], 2)
            self.assertEqual(staged.index["repo"], "mw00/MayaEngine")
            self.assertEqual(staged.index["repo_id"], 1407997858)
            gen_prod = rp.resolve_stage_generation_dir(prod_out)
            app_zip = gen_prod / staged.index["app"][VERSION]["filename"]
            with zipfile.ZipFile(app_zip, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("app/maya_app/web/LICENSE.lucide.txt", names)
                self.assertIn("app/maya_app/web/fonts/OFL.txt", names)
                self.assertIn("app/maya_app/web/fonts/outfit-latin-wght.woff2", names)
                self.assertIn("app/maya_app/web/manifest.webmanifest", names)
                self.assertFalse(any(n.endswith(".spec") for n in names))

            vres = rp.verify_staging_dir(
                prod_out,
                pub_hex,
                ed25519_backend="pure",
                production=False,
                enforce_pinned_key=False,
                enforce_version_consistency=False,
            )
            self.assertTrue(vres.ok, vres.errors)
            self.assertEqual(vres.checked_archives, 9)

    def test_app_bundle_rejects_missing_notices_and_legacy_serve_web(self) -> None:
        # Missing LICENSE.lucide.txt alongside sprite.svg fails closed.
        app_no_lucide = self._make_clean_app_dir(self.tmp_path / "no_lucide")
        (app_no_lucide / "web" / "LICENSE.lucide.txt").unlink()
        with self.assertRaises(rp.ReleasePackError) as ctx1:
            rp._collect_app_entries(app_no_lucide)
        self.assertIn("LICENSE.lucide.txt", str(ctx1.exception))

        # Missing OFL.txt alongside .woff2 font fails closed.
        app_no_ofl = self._make_clean_app_dir(self.tmp_path / "no_ofl")
        (app_no_ofl / "web" / "fonts" / "OFL.txt").unlink()
        with self.assertRaises(rp.ReleasePackError) as ctx2:
            rp._collect_app_entries(app_no_ofl)
        self.assertIn("OFL.txt", str(ctx2.exception))

        # Bundled legacy serve/web/ fallback fails closed.
        app_legacy = self._make_clean_app_dir(self.tmp_path / "has_serve_web")
        (app_legacy / "serve" / "web").mkdir(parents=True)
        (app_legacy / "serve" / "web" / "old.js").write_text("// old\n", encoding="utf-8")
        with self.assertRaises(rp.ReleasePackError) as ctx3:
            rp._collect_app_entries(app_legacy)
        self.assertTrue("serve" in str(ctx3.exception).lower() or "unexpected" in str(ctx3.exception).lower(), str(ctx3.exception))

    def test_version_alignment_checker(self) -> None:
        fake_repo = self.tmp_path / "ver_repo"
        (fake_repo / "maya_app").mkdir(parents=True)
        (fake_repo / "packaging" / "windows").mkdir(parents=True)
        (fake_repo / "packaging" / "linux").mkdir(parents=True)
        (fake_repo / "VERSION").write_text("2.0.0\n", encoding="utf-8")
        (fake_repo / "pyproject.toml").write_text('[project]\nname = "maya"\nversion = "2.0.0"\n', encoding="utf-8")
        (fake_repo / "maya_app" / "__init__.py").write_text('__version__ = "2.0.0"\n', encoding="utf-8")
        (fake_repo / "packaging" / "windows" / "MayaEngine.iss").write_text('#define MyAppVersion "2.0.0"\n', encoding="utf-8")
        (fake_repo / "packaging" / "linux" / "build-installer.sh").write_text('VERSION="${VERSION:-2.0.0}"\n', encoding="utf-8")

        self.assertEqual(rp.check_version_alignment(fake_repo, "2.0.0"), [])
        (fake_repo / "VERSION").write_text("1.2.35\n", encoding="utf-8")
        errs = rp.check_version_alignment(fake_repo, "2.0.0")
        self.assertTrue(any("1.2.35" in e for e in errs), errs)

    def test_packaging_installers_bundle_licence_notice_trademarks_and_engine_licence(self) -> None:
        required_files = ("LICENSE", "LICENSES.md", "NOTICE", "TRADEMARKS.md", "LICENSE.maya-core")
        win_build = (REPO_ROOT / "packaging" / "windows" / "build-installer.ps1").read_text(encoding="utf-8")
        win_inst = (REPO_ROOT / "packaging" / "windows" / "install-per-user.ps1").read_text(encoding="utf-8")
        win_iss = (REPO_ROOT / "packaging" / "windows" / "MayaEngine.iss").read_text(encoding="utf-8")
        lin_build = (REPO_ROOT / "packaging" / "linux" / "build-installer.sh").read_text(encoding="utf-8")
        lin_inst = (REPO_ROOT / "packaging" / "linux" / "install.py").read_text(encoding="utf-8")

        for name in required_files:
            self.assertIn(name, win_build, f"build-installer.ps1 missing {name}")
            self.assertIn(name, win_inst, f"install-per-user.ps1 missing {name}")
            self.assertIn(f'stage\\{name}', win_iss, f"MayaEngine.iss missing stage\\{name}")
            self.assertIn(name, lin_build, f"build-installer.sh missing {name}")
            self.assertIn(name, lin_inst, f"install.py missing {name}")
        self.assertIn("maya-core\\LICENSE", win_build)
        self.assertIn("maya-core/LICENSE", lin_build)

        if os.name != "nt":
            import subprocess
            import tarfile
            out_sh = self.tmp_path / "maya-test-lic.sh"
            proc = subprocess.run(
                [
                    "sh",
                    str(REPO_ROOT / "packaging" / "linux" / "build-installer.sh"),
                    "--out",
                    str(out_sh),
                    "--allow-dev-unsigned",
                ],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            raw = out_sh.read_bytes()
            marker = b"__MAYA_PAYLOAD_BELOW__\n"
            idx = raw.index(marker) + len(marker)
            tar_gz = self.tmp_path / "payload.tar.gz"
            tar_gz.write_bytes(raw[idx:])
            with tarfile.open(tar_gz, "r:gz") as tf:
                members = {m.name.lstrip("./") for m in tf.getmembers()}
                for name in required_files:
                    self.assertIn(name, members, f"Linux installer payload missing {name}")
                self.assertEqual(
                    tf.extractfile("./LICENSE.maya-core").read(),
                    (REPO_ROOT / "maya-core" / "LICENSE").read_bytes(),
                )
                self.assertEqual(
                    tf.extractfile("./NOTICE").read(),
                    (REPO_ROOT / "NOTICE").read_bytes(),
                )
                self.assertEqual(
                    tf.extractfile("./TRADEMARKS.md").read(),
                    (REPO_ROOT / "TRADEMARKS.md").read_bytes(),
                )
                self.assertEqual(
                    tf.extractfile("./LICENSE").read(),
                    (REPO_ROOT / "LICENSE").read_bytes(),
                )
                self.assertEqual(
                    tf.extractfile("./LICENSES.md").read(),
                    (REPO_ROOT / "LICENSES.md").read_bytes(),
                )


if __name__ == "__main__":
    unittest.main()
