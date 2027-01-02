# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/packs.md
"""Release discovery, vendor selection, standalone authentication and chat speed."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from maya_app.install import bootstrap, crypto, downloader, manager, release_index as ri, repo_identity
from maya_app.paths import resolve_paths
if __package__:
    from . import test_v2_phase5_app_hardening_r10 as _r10
else:
    import test_v2_phase5_app_hardening_r10 as _r10
gate = _r10.check_version_consistency
packer = _r10.maya_core_release_pack
_build_real_signed_linux_installer = _r10._build_real_signed_linux_installer

LINUX = "linux-x86_64"
WINDOWS = "windows-x86_64"
VERSION = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
BASE_URL = f"{repo_identity.CANONICAL_REPO_URL}/releases/download/v{VERSION}"
REPO = {
    "id": repo_identity.PUBLIC_REPO_ID, "full_name": repo_identity.CANONICAL_REPO_SLUG,
    "owner": {"login": repo_identity.REPO_OWNER}, "private": False,
}


def asset(name):
    return {"name": name, "browser_download_url": f"{BASE_URL}/{name}"}


class TestReleaseDiscovery(unittest.TestCase):
    def test_bootstrap_selects_host_in_either_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = bootstrap.BootstrapRunner(paths=resolve_paths(data_dir=tmp))
            linux, windows = asset(f"index-{LINUX}.json"), asset(f"signed_index-{WINDOWS}.json")
            for pair in ((linux, windows), (windows, linux)):
                release = {"assets": [asset("index.json"), *pair, asset(linux["name"] + ".sig")]}
                for target, expected in ((LINUX, linux), (WINDOWS, windows), ("win-x64", windows)):
                    with self.subTest(order=pair[0]["name"], target=target), mock.patch.object(
                        bootstrap, "fetch_json", side_effect=[(REPO, None), (release, None)]
                    ):
                        url = runner.discover_official_index_url(bootstrap.BootstrapOptions(), platform_id=target)
                        self.assertEqual(url, expected["browser_download_url"])
                with mock.patch.object(ri, "current_platform_id", return_value=WINDOWS):
                    info = repo_identity.verify_official_release_payload(release)
                    self.assertEqual(info["index_asset_name"], windows["name"])
                with (
                    mock.patch.object(bootstrap, "current_platform_id", return_value=LINUX),
                    mock.patch.object(bootstrap, "fetch_json", side_effect=[(REPO, None), (release, None)]),
                ):
                    self.assertEqual(runner.discover_official_index_url(bootstrap.BootstrapOptions()), linux["browser_download_url"])

    def test_fallback_only_without_platform_assets(self):
        linux, windows = asset(f"index-{LINUX}.json"), asset(f"index-{WINDOWS}.json")
        for name in ("index.json", "signed_index.json"):
            info = repo_identity.verify_official_release_payload({"assets": [asset(name)]}, platform_id=LINUX)
            self.assertEqual(info["index_asset_name"], name)
        for invalid in (
            [windows], [asset("index.json"), windows], [linux, linux],
            [linux, asset(f"signed_index-{LINUX}.json")], [asset("index.json"), asset("signed_index.json")],
            [dict(windows, name=linux["name"])], [dict(linux, browser_download_url="")],
            [dict(linux, browser_download_url="https://example.org/" + linux["name"])],
        ):
            with self.subTest(assets=invalid), self.assertRaises(repo_identity.RepoIdentityError):
                repo_identity.verify_official_release_payload({"assets": invalid}, platform_id=LINUX)


class TestSignedDelivery(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.seed, self.pub = crypto.generate_ed25519_keypair()
        self.trust = {"maya-v2-release-2026": self.pub.hex()}

    def stage(self, platform=LINUX, packs=("cuda12", "cuda13", "sycl"), *, replace=False):
        # Production policy with a temporary pin and native-header fixtures. No live signer is used.
        windows = platform == WINDOWS
        source = self.root / ("src-" + platform)
        source.mkdir(exist_ok=True)
        binary = source / ("maya-core.exe" if windows else "maya-core")
        magic = (b"MZ" if windows else b"\x7fELF") + bytes(64)
        binary.write_bytes(magic)
        binary.chmod(0o755)
        libs = {}
        for pack in packs:
            libs[pack] = source / (f"maya-backend-{pack}" + (".dll" if windows else ".so"))
            libs[pack].write_bytes(magic + pack.encode())
        version_result = subprocess.CompletedProcess([str(binary), "--version"], 0, f"maya-core {VERSION}\n", "")
        with (
            mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, self.trust, clear=True),
            mock.patch.object(gate.subprocess, "run", return_value=version_result),
        ):
            return packer.stage_production_release(
                out_dir=self.root / platform, engine_bin=binary, version=VERSION,
                platform_id=platform, base_url=BASE_URL, signing_seed=self.seed, packs=libs,
                core_build_mode=ri.CORE_BUILD_MODE_BUILTIN, emit_platform_index=True, allow_replace=replace,
            )

    def test_named_pairs_are_signed_owned_and_platform_bound(self):
        for platform, wrong in ((LINUX, WINDOWS), (WINDOWS, LINUX)):
            stage = self.stage(platform)
            self.assertEqual(stage.index_path.name, f"index-{platform}.json")
            self.assertEqual(stage.sig_path.name, stage.index_path.name + ".sig")
            gen = packer.resolve_stage_generation_dir(stage.out_dir)
            for directory in (gen, stage.out_dir):
                for path, generic in ((stage.index_path, "index.json"), (stage.sig_path, "index.json.sig")):
                    self.assertEqual((directory / path.name).read_bytes(), (directory / generic).read_bytes())
            doc = json.loads(stage.index_path.read_bytes())
            self.assertEqual(doc["channel"], "production")
            self.assertEqual(stage.sig_path.read_text().strip(), doc["signature"])
            ri.verify_release_index(doc, public_key=self.trust, production=True, expected_platform=platform)
            with self.assertRaises(ri.ReleaseIndexError):
                ri.verify_release_index(doc, public_key=self.trust, production=True, expected_platform=wrong)
            replacement = self.stage(platform, packs=("cuda13",), replace=True)
            gen = packer.resolve_stage_generation_dir(replacement.out_dir)
            self.assertTrue(packer._is_verified_unchanged_generation_dir(gen))
            (gen / replacement.sig_path.name).write_text("00" * 64)
            self.assertFalse(packer._is_verified_unchanged_generation_dir(gen))
            with self.assertRaises(packer.ReleasePackError):
                packer.verify_platform_index_files(gen, replacement.index)

    def test_one_per_vendor_and_explicit_conflicts(self):
        doc = self.stage(packs=("cuda12", "cuda13", "hip-rocm7", "hip", "sycl")).index
        for reverse in (False, True):
            if reverse:
                doc["releases"][VERSION]["packs"].reverse()
            self.assertEqual(set(ri.resolve_release_set(doc)["packs"]), {"cuda13", "hip-rocm7", "sycl"})
            self.assertEqual(set(ri.resolve_release_set(doc, packs=["cuda12"])["packs"]), {"cuda12"})
            self.assertEqual(ri.resolve_release_set(doc, packs=[])["packs"], {})
        for conflicting in (["cuda12", "cuda13"], ["hip", "hip-rocm7"], ["cuda12", "cuda12"]):
            with self.assertRaises(ri.ReleaseIndexError):
                ri.resolve_release_set(doc, packs=conflicting)
        self.assertEqual(ri.resolve_release_set({"core": {VERSION: {}}})["packs"], {})

    def test_clean_install_downloads_only_the_selected_backends(self):
        stage = self.stage()
        downloads = []

        def local_download(entry, *, dest_path, label):
            downloads.append(label)
            shutil.copyfile(stage.out_dir / entry["filename"], dest_path)
            self.assertEqual(crypto.sha256_file(dest_path), entry["sha256"])
            return downloader.DownloadResult(dest_path, entry["url"], entry["sha256"], entry["size"], 0, 1, (entry["url"],))

        for tag, detected, vendors, preferred, expected in (
            ("old", "cuda12", None, None, "cuda12"),
            ("new", "cuda13", None, None, "cuda13"),
            ("requested", "cuda13", None, "cuda12", "cuda12"),
            ("sycl-only", None, {"sycl"}, None, "sycl"),
        ):
            downloads.clear()
            mgr = manager.InstallManager(self.root / tag, production=True, public_key=self.trust, expected_platform=LINUX)
            with (
                self.subTest(tag=tag),
                mock.patch.object(mgr, "_download_signed_artifact", side_effect=local_download),
                mock.patch.object(mgr, "_detect_cuda_pack", return_value=detected) as detect,
                mock.patch.object(mgr, "_detect_gpu_vendors", return_value=vendors),
            ):
                result = mgr.install_release_set(stage.index, preferred_pack=preferred, probe_binary=False)
                # Shipped #2499 hardware-matched pack selection installs only the matching vendor pack (no sycl alongside CUDA).
                self.assertEqual(set(result.packs), {expected})
                self.assertEqual({row for row in downloads if row.startswith("pack ")},
                                 {f"pack {expected}@{VERSION}"})
                self.assertEqual(set(mgr.verify_active_release(probe_binary=False)["packs"]), {expected})
                self.assertEqual(detect.call_count, 0 if preferred else 1)
                downloads.clear()
                with self.assertRaises(manager.InstallIndexError):
                    mgr.install_release_set(stage.index, packs=["cuda12", "cuda13"], probe_binary=False)
                self.assertFalse(downloads)

        # Unknown host GPU with auto selection MUST fail closed instead of guessing cuda13/sycl (#2499).
        downloads.clear()
        mgr_unknown = manager.InstallManager(
            self.root / "unknown", production=True, public_key=self.trust, expected_platform=LINUX
        )
        with (
            mock.patch.object(mgr_unknown, "_download_signed_artifact", side_effect=local_download),
            mock.patch.object(mgr_unknown, "_detect_cuda_pack", return_value=None),
            mock.patch.object(mgr_unknown, "_detect_gpu_vendors", return_value=None),
        ):
            with self.assertRaises(manager.InstallIndexError):
                mgr_unknown.install_release_set(stage.index, preferred_pack=None, probe_binary=False)
            self.assertFalse(downloads)
            cpu_res = mgr_unknown.install_release_set(stage.index, preferred_pack="cpu", probe_binary=False)
            self.assertEqual(set(cpu_res.packs), set())
            self.assertEqual([row for row in downloads if row.startswith("pack ")], [])

    def test_detect_cuda_respects_mixed_cards_and_driver(self):
        for rows, expected in (("8.6, 580.42", "cuda13"), ("8.0, 575.88", "cuda12"),
                               ("8.0, 610.20\n7.0, 610.20", "cuda12"), ("", None), ("N/A", None)):
            with (
                mock.patch.object(shutil, "which", return_value="/mock/nvidia-smi"),
                mock.patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, rows, "")),
            ):
                self.assertEqual(manager.InstallManager._detect_cuda_pack(), expected)
        with mock.patch.object(shutil, "which", return_value=None):
            self.assertIsNone(manager.InstallManager._detect_cuda_pack())

    def test_installer_verification_limits(self):
        self.assertEqual(gate._MAX_OUTER_INSTALLER_VERIFY_BYTES, 2 * 1024 ** 3)
        self.assertEqual(gate._MAX_OUTER_INSTALLER_VERIFY_BYTES, gate._MAX_STREAMED_BUNDLE_BYTES)
        script = (ROOT / "packaging/windows/MayaEngine.iss").read_text(encoding="utf-8")
        entries = [line for line in script.splitlines() if line.startswith('Source: "stage\\release-bundle.zip"')]
        self.assertTrue(entries)
        for entry in entries:
            self.assertIn("nocompression", entry.split("Flags:")[1].split())

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux shell installer")
    def test_standalone_and_dual_signature_installs(self):
        # Stage CUDA packs only so #2499 hardware-matched selection picks a single vendor cleanly
        # across heterogeneous hosts (AMD ROCm, Intel Arc, NVIDIA, or headless CI) via mock nvidia-smi.
        stage = self.stage(packs=("cuda12", "cuda13"))
        mgr = manager.InstallManager(self.root / "bundle-data", public_key=self.trust, production=True)
        bundle = mgr.create_bundle(self.root / "bundle.zip", stage.index, stage.out_dir, include_app=True)
        built = _build_real_signed_linux_installer(
            self.root, bundle_zip=bundle, seed=self.seed, pub=self.pub, out_sh=self.root / "linux.sh",
        )
        fresh = self.root / "fresh"
        fresh.mkdir()
        mock_bin = self.root / "mock-bin"
        mock_bin.mkdir(exist_ok=True)
        fake_smi = mock_bin / "nvidia-smi"
        fake_smi.write_text("#!/bin/sh\necho '8.6, 580.42'\n", encoding="utf-8")
        fake_smi.chmod(0o755)
        script = Path(shutil.copy2(built, fresh / "single download.sh"))
        self.assertEqual(list(fresh.iterdir()), [script])
        sidecar = Path(str(script) + ".sig")
        original = script.read_bytes()
        trailer_size = gate._LINUX_TRAILER_SIZE
        self.assertEqual(original[-trailer_size:-64], gate._LINUX_SIGNATURE_MAGIC)
        crypto.verify_ed25519(self.pub, original[:-trailer_size], original[-64:])
        detached = Path(str(built) + ".sig").read_bytes()
        crypto.verify_ed25519(self.pub, original, bytes.fromhex(detached.decode().strip()))

        def install(tag, pure=False):
            prefix = self.root / tag
            env = {key: value for key, value in os.environ.items() if not key.startswith("MAYA_INSTALLER_")}
            env["PATH"] = f"{mock_bin}:{env.get('PATH', '')}"
            env["MAYA_ED25519_FORCE_PURE"] = str(int(pure))
            if tag not in ("standalone", "paired"):
                # Neither a matching digest nor an environment opt-out authenticates a damaged file.
                env["MAYA_INSTALLER_REQUIRE_AUTH"] = "0"
                env["MAYA_INSTALLER_SHA256"] = hashlib.sha256(script.read_bytes()).hexdigest()
            result = subprocess.run(
                ["sh", str(script), "--headless", "--prefix", str(prefix), "--bin-dir", str(prefix / "bin"),
                 "--desktop-dir", str(prefix / "desktop"), "--data-dir", str(prefix / "data"), "--no-probe"],
                cwd=fresh, env=env, capture_output=True, text=True, timeout=60,
            )
            if result.returncode:
                self.assertFalse(prefix.exists())
            else:
                self.assertTrue((prefix / "install_manifest.json").is_file())
                self.assertTrue((prefix / "data" / "active_release.json").is_file())
            return result

        for tag, with_sidecar in (("standalone", False), ("paired", True)):
            if with_sidecar:
                sidecar.write_bytes(detached)
            proc = install(tag, pure=with_sidecar)
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            self.assertIn("Verified embedded Ed25519 signature", proc.stdout)
            self.assertEqual("Verified detached Ed25519 signature" in proc.stdout, with_sidecar)
            checked, findings = gate._inspect_linux_installer_bounded(script, VERSION, public_key=self.trust)
            self.assertFalse(findings, findings)
            self.assertEqual(checked["linux_installer:signature_verified"], "exact")
            self.assertEqual(checked["linux_installer:embedded_signature_verified"], "exact")
            if not with_sidecar:
                binary = self.root / ("src-" + LINUX) / "maya-core"
                version = subprocess.CompletedProcess([str(binary), "--version"], 0, f"maya-core {VERSION}\n", "")
                with (
                    mock.patch.dict(repo_identity.PINNED_RELEASE_PUBLIC_KEYS, self.trust, clear=True),
                    mock.patch.object(gate.subprocess, "run", return_value=version),
                ):
                    approval = gate.check_version_consistency(
                        ROOT, staged_release_dir=stage.out_dir, signed_index_path=stage.index_path,
                        linux_installer_path=script, core_bin=binary, release_gate=True,
                        require_distribution_approval=True,
                    )
                self.assertTrue(approval["distribution_approved"], approval["findings"])

        sidecar.write_bytes(bytes(64))
        self.assertNotEqual(install("bad-sidecar").returncode, 0)
        with mock.patch("tarfile.open", side_effect=AssertionError("unverified TAR opened")):
            _, findings = gate._inspect_linux_installer_bounded(script, VERSION, public_key=self.trust)
        self.assertTrue(any(f["surface"] == "linux_installer:signature" for f in findings))
        sidecar.unlink()
        sidecar.symlink_to(Path(str(built) + ".sig"))
        self.assertNotEqual(install("symlink").returncode, 0)
        sidecar.unlink()
        for tag, pos in (("wrapper", original.index(b"single-file")), ("payload", -trailer_size - 2),
                         ("marker", -trailer_size), ("signature", -1)):
            damaged = bytearray(original)
            damaged[pos] ^= 1
            script.write_bytes(damaged)
            result = install(tag)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Ed25519", result.stderr)
            with mock.patch("tarfile.open", side_effect=AssertionError("unverified TAR opened")):
                _, findings = gate._inspect_linux_installer_bounded(script, VERSION, public_key=self.trust)
            self.assertTrue(any(f["surface"] == "linux_installer:signature" for f in findings))
        # A valid detached signature must not conceal a damaged embedded signature.
        sidecar.write_bytes(crypto.sign_ed25519(self.seed, script.read_bytes()))
        self.assertNotEqual(install("bad-embedded").returncode, 0)
        sidecar.unlink()
        script.write_bytes(original[:-trailer_size])
        self.assertNotEqual(install("unsigned").returncode, 0)
        # An older signed, trailer-free container still verifies against its complete-file signature.
        sidecar.write_bytes(crypto.sign_ed25519(self.seed, script.read_bytes()))
        legacy = install("legacy")
        self.assertEqual(legacy.returncode, 0, legacy.stderr)
        self.assertIn("Verified detached Ed25519 signature", legacy.stdout)

        build_cmd = ["sh", str(self.root / "build_repo_linux" / "packaging/linux/build-installer.sh"),
                     "--signed-bundle", str(bundle), "--out", str(self.root / "refused.sh")]
        wrong_key = self.root / "wrong.seed"
        wrong_key.write_bytes(crypto.generate_ed25519_keypair()[0])
        inside_app = self.root / "build_repo_linux/maya_app/unsafe.seed"
        for args in ([], ["--signing-key-file", str(wrong_key)], ["--signing-key-file", str(inside_app)]):
            if str(inside_app) in args:
                inside_app.write_bytes(self.seed)
            failed = subprocess.run(build_cmd + args, text=True, capture_output=True, timeout=60)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("signing", failed.stderr)
            self.assertFalse((self.root / "refused.sh").exists())


class TestChatDecodeRate(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "Node is needed to exercise the web modules")
    def test_live_and_final_message_badges(self):
        # Run the actual SSE reader, chat state, checkpoint storage, and Preact message template.
        harness = r"""
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createChat, sendMessage, trackDecode, refreshDecodeRate } from "./chats.js";
import { MessageCard } from "./chat-view.js";
import { setLocale } from "./i18n.js";
import { setSessionToken } from "./lib.js";
import { store } from "./state.js";

const saved = new Map();
globalThis.window = {setTimeout, localStorage: {
  setItem: (key, value) => saved.set(key, value),
  removeItem: (key) => saved.delete(key),
  getItem: (key) => saved.get(key) ?? null
}};
globalThis.fetch = async url => ({ok: true, json: async () => JSON.parse(readFileSync(new URL(url), "utf8"))});
assert.equal((await setLocale("en", {persist: false})).ok, true);
setSessionToken("fixture");
let now = 0;
Object.defineProperty(globalThis, "performance", {value: {now: () => now}});
const chat = createChat();
const encoder = new TextEncoder();
const current = () => chat.messages.at(-1);
function badge(msg) {
  const card = MessageCard({msg, isLast: true});
  const footer = card.props.children.at(-1);
  assert.equal(footer.props.class, msg.role === "user" ? "you__actions" :
    msg.streaming ? "answer__live" : "answer__actions");
  const rates = [footer.props.children].flat().filter(child => child?.props?.class === "answer__rate");
  assert.ok(rates.length <= 1);
  if (!rates.length) return null;
  assert.equal(rates[0].type, "strong");
  return [footer.props.class, [rates[0].props.children].flat().join("")];
}
const snapshots = [];
let pos = 0;
const delta = (text) => ({maya_request_id: "ours", choices: [{delta: text}]});
const frames = [
  [0, delta({role: "assistant"})],
  [5000, delta({reasoning_content: "Think"})],
  [5050, {maya_mcp: {phase: "call", name: "tool"}}],
  [5250, delta({content: "First"})],
  [5500, delta({content: " answer"})],
  [5600, {choices: [{finish_reason: "stop", delta: {}}]}],
  [5700, {maya_request_id: "ours", choices: [], usage: {prompt_tokens: 12, completion_tokens: 6}}],
  [5720, "[DONE]"],
];
store.metrics = {live: {tok_s: 900, requests: []}, requests: []};
const history = [
  {id: "unrelated", decode_tok_s: 709, prompt_tokens: 12, output_tokens: 6},
  {id: "ours", decode_tok_s: 10.65, prompt_tokens: 12, output_tokens: 6},
];
const reader = {async read() {
  const msg = current();
  snapshots.push(badge(msg));
  const [time, frame] = frames[pos++];
  now = time;
  if (pos === 4) store.metrics = {live: {requests: [{id:"external", state:"generating", generated:5, tok_s:900}]}};
  if (pos === 5) store.metrics = {live: {tok_s: 900, requests: [
    {id: "ours", state: "generating", generated: 5, tok_s: 8.72},
  ]}};
  if (pos === 6) {
    const checkpoint = JSON.parse(saved.get("maya.stream-ckpt." + chat.id));
    assert.equal(checkpoint.decodeTokS, 8.72);
  }
  const data = typeof frame === "string" ? frame : JSON.stringify(frame);
  return {value: encoder.encode("data: " + data + "\n\n"), done: false};
}};
globalThis.fetch = async (url, init) => {
  if (url === "v1/chat/completions") {
    assert.equal(JSON.parse(init.body).stream_options.include_usage, true);
    return {ok: true, status: 200, headers: {get: () => "job"}, body: {getReader: () => reader}};
  }
  return {ok: true, text: async () => JSON.stringify(url === "metrics" ? {requests: history} : {})};
};
await sendMessage(chat, "Test");
await new Promise(resolve => setImmediate(resolve));
assert.equal(current().streamState, "completed", current().error || current().notice);
assert.equal(snapshots[0], null);
assert.equal(snapshots[3], null);
assert.deepEqual(snapshots[4], ["answer__live", "≈4.0 tok/s"]);
assert.deepEqual(snapshots[5], ["answer__live", "8.7 tok/s"]);
assert.deepEqual(snapshots[7], ["answer__live", "≈12.0 tok/s"]);
assert.deepEqual(badge(current()), ["answer__actions", "10.7 tok/s"]);
assert.equal(JSON.parse(saved.get("maya.chats-fallback"))[0].messages.at(-1).decodeTokS, 10.65);
assert.equal(badge({...current(), role: "user"}), null);
assert.equal(badge({...current(), streamState: "cancelled"}), null);
assert.equal(badge({...current(), decodeTokS: Infinity}), null);
// An unrelated API request during replay, even with the exact same token
// counts, cannot supply either measurement for this reply.
const replay = {replay: true};
const reply = current();
reply.decodeTokS = null;
store.metrics = {live: {requests: [{id:"external", state:"generating", generated:7, tok_s:777}]}};
trackDecode(reply, replay, delta({content: "buffered"}));
assert.equal(reply.decodeTokS, null);
history.splice(1);
await refreshDecodeRate(chat, reply, replay);
assert.equal(reply.decodeTokS, null);
await refreshDecodeRate(chat, reply, {replay: false, initial: {requests: []}});
assert.equal(reply.decodeTokS, null);
history.push({id: "ours", decode_tok_s: 17, prompt_tokens: 12, output_tokens: 6});
await refreshDecodeRate(chat, reply, replay);
assert.equal(reply.decodeTokS, 17);
"""
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            (work / "package.json").write_text('{"type":"module"}', encoding="utf-8")
            (work / "locales").mkdir()
            shutil.copyfile(ROOT / "maya_app/locales/en.json", work / "locales/en.json")
            for source in (ROOT / "maya_app/web").glob("*.js"):
                shutil.copyfile(source, work / source.name)
            with (work / "chat-view.js").open("a", encoding="utf-8") as js:
                js.write("\nexport { MessageCard };\n")
            with (work / "chats.js").open("a", encoding="utf-8") as js:
                js.write("\nexport { trackDecode, refreshDecodeRate };\n")
            result = subprocess.run(
                ["node", "--input-type=module"], cwd=work, input=harness, text=True,
                capture_output=True, timeout=20,
            )
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)


if __name__ == "__main__":
    unittest.main()
