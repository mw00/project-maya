# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/packs.md
"""Round 8 coverage for launch, migration, device selection and release delivery."""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import socket
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if __package__:  # python -m unittest tests/maya-core/test_v2_phase6_r8_remed.py
    from . import test_v2_phase6_delivery_chat as delivery, test_v2_phase6_r7_remed as r7
else:  # Direct execution or discovery from tests/maya-core
    import test_v2_phase6_delivery_chat as delivery
    import test_v2_phase6_r7_remed as r7
from maya_app import cli, launch, legacy_upgrade as legacy
from maya_app.install import bootstrap, crypto, downloader, manager
from maya_app.paths import resolve_paths


class AppCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.paths = resolve_paths(data_dir=self.root / "data")
        self.paths.ensure_dirs()

    def weight(self, name):
        return r7._write_gguf(self.root / name / "Hy4.gguf", {"general.architecture": "hy_v4_flash"})

    def start(self, **kwargs):
        kwargs.setdefault("public_key", getattr(self, "pub", None))
        return launch.run_launch(
            paths=self.paths, port=kwargs.pop("port", r7._free_tcp_port()), open_browser=False,
            headless=True, production=False, probe_binary=False,
            on_server_ready=lambda *_: None, **kwargs,
        )


class LaunchCommit(AppCase):
    def setUp(self):
        super().setUp()
        self.bundle, self.pub = r7._build_signed_offline_bundle(self.root)
        self.a, self.b = self.weight("A"), self.weight("B")
        result = bootstrap.BootstrapRunner(self.paths).run(bootstrap.BootstrapOptions(
            paths=self.paths, from_bundle=self.bundle, model_dir=self.a.parent, public_key=self.pub,
            production=False, probe_binary=False, packs=("cuda13",),
        ))
        self.assertTrue(result.ok, result.error)
        self.selection = self.paths.config_dir / "selected_model.json"
        self.config = self.paths.managed_configs_dir / "hy4.json"
        self.block = legacy.blocked_selection_path(self.paths)
        self.plan = legacy.upgrade_import_marker_path(self.paths)
        legacy._write_blocked_selection(self.paths, reason="active_config_failed", message="Refused A")
        legacy._write_private_json(self.plan, {"status": "failed", "source_root": str(self.root / "missing")})

    def snapshot(self):
        return {p.name: p.read_bytes() if p.exists() else None for p in (
            self.selection, self.config, self.paths.library_file, self.block, self.plan,
        )}

    def assert_next_launch(self, weight):
        with mock.patch.object(cli, "create_unified_runtime_server", side_effect=r7._make_ok_server_factory(self.paths)) as start:
            result = self.start()
            self.assertTrue(result.ok, result.error)
            self.assertEqual(Path(start.call_args.kwargs["opts"]["model_path"]), weight)

    def test_strict_port_after_local_and_offline_bootstrap_keeps_same_family_a(self):
        for source in ({}, {"from_bundle": self.bundle, "public_key": self.pub}):
            before = self.snapshot()
            with self.subTest(source=bool(source)), socket.socket() as other:
                other.bind(("127.0.0.1", 0))
                other.listen()
                result = self.start(model_dir=self.b.parent, strict_port=True, port=other.getsockname()[1], **source)
                self.assertFalse(result.ok)
                self.assertIn("already in use", result.error)
                self.assertEqual(self.snapshot(), before)
                self.assertFalse(self.start().ok)
                self.assertIsNotNone(legacy.read_blocked_selection(self.paths))
                self.assertIsNotNone(legacy.read_in_progress_migration_plan(self.paths))

        # Even without a refusal, replacing hy4.json early would implicitly select B.
        self.block.unlink()
        self.plan.unlink()
        before = self.snapshot()
        with mock.patch.object(cli, "create_unified_runtime_server", side_effect=RuntimeError("load failed")):
            result = self.start(model_dir=self.b.parent)
        self.assertIn("load failed", result.error)
        self.assertEqual(self.snapshot(), before)
        self.assert_next_launch(self.a)

    def test_only_matching_loaded_controller_publishes_all_staged_files(self):
        before = self.snapshot()
        factory = r7._make_ok_server_factory(self.paths)

        def check_staged(**kwargs):
            self.assertEqual(self.snapshot(), before)
            self.assertEqual(Path(kwargs["opts"]["model_path"]), self.b)
            return factory(**kwargs)

        with mock.patch.object(cli, "create_unified_runtime_server", side_effect=check_staged):
            with mock.patch.object(launch, "probe_maya_http_health", return_value={
                "model_loaded": True, "model_id": "hy4", "active_config_file": "hy4.json", "model_path": str(self.a),
            }):
                result = self.start(model_dir=self.b.parent)
                self.assertFalse(result.ok)
                self.assertEqual(self.snapshot(), before)
            result = self.start(model_dir=self.b.parent)
            self.assertTrue(result.ok, result.error)
        self.assertEqual(Path(json.loads(self.config.read_bytes())["model_path"]), self.b)
        self.assertFalse(self.block.exists())
        self.assertEqual(json.loads(self.plan.read_bytes())["status"], "superseded")
        self.assert_next_launch(self.b)

    def test_reuse_needs_exact_authenticated_config_path_and_loaded_intent(self):
        b_cfg = self.paths.managed_configs_dir / "second.json"
        b_doc = dict(json.loads(self.config.read_bytes()), model_path=str(self.b), import_root=str(self.b.parent))
        b_doc.pop("library_id", None)
        legacy._write_private_json(b_cfg, b_doc)
        health = {"model_id": "hy4", "model_path": str(self.b), "active_config_file": b_cfg.name,
                  "model_loaded": True, "backend": "cuda", "ui_ready": True}
        instance = {"port": 8080, "ui_ready": True, "model_loaded": True, "health": health}
        before = self.snapshot()
        with mock.patch.object(launch.InstanceLock, "check_running_verified_instance", return_value=instance):
            self.assertTrue(self.start(model_dir=self.b.parent, dry_run=True).ok)
            self.assertTrue(self.start(model_dir=self.b.parent, force_lazy_standby=True).ok)
            self.start(model_id="hy4")  # The default family preset still points to A.
            with mock.patch.dict(health, {"model_loaded": False}):
                self.assertFalse(self.start(model_dir=self.b.parent).ok)
            with mock.patch.dict(health, {"active_config_file": "hy4.json"}):
                self.start(model_dir=self.b.parent)
            self.assertEqual(self.snapshot(), before)
            self.assertFalse(self.start().ok)
            result = self.start(model_dir=self.b.parent)
            self.assertTrue(result.ok and result.reused_existing, result.error)
        self.assertEqual(json.loads(self.selection.read_bytes())["config_file"], b_cfg.name)
        self.assertFalse(self.block.exists())
        self.assertEqual(json.loads(self.plan.read_bytes())["status"], "superseded")
        self.assert_next_launch(self.b)


class UpgradeDurability(AppCase):
    def test_unflagged_approval_survives_same_owner_rescan(self):
        mgr = manager.InstallManager(self.paths.data_dir)
        weight = self.weight("A")
        digest = crypto.sha256_file(weight)
        mgr.import_model_dir(weight.parent, model_id="hy4", approved_revisions={weight.name: [digest]})
        mgr.import_model_dir(weight.parent, model_id="hy4")
        baseline = self.paths.library_file.read_bytes()
        self.assertEqual(json.loads(baseline)["models"]["hy4"]["verified_revisions"], {weight.name: digest})
        weight.write_bytes(weight.read_bytes() + b"changed")
        with self.assertRaises(manager.ModelImportError):
            mgr.import_model_dir(weight.parent, model_id="hy4")
        entry = mgr.import_model_dir(weight.parent, model_id="hy4", commit=False)
        with self.assertRaises(manager.ModelImportError):
            mgr.commit_staged_bootstrap_state({"library_entry": entry})
        self.assertEqual(self.paths.library_file.read_bytes(), baseline)

    def test_post_replace_sync_errors_restore_both_or_leave_recoverable_journal(self):
        retry, notice = legacy.upgrade_operational_retry_path(self.paths), legacy.upgrade_notice_path(self.paths)
        retry.write_bytes(b'{"active": true, "warnings": []}\n')
        notice.write_bytes(b'{"dismissed": false}\n')
        originals = [p.read_bytes() for p in (retry, notice)]
        mgr = manager.InstallManager(self.paths.data_dir)
        server, thread, port, headers = r7.TestFinding6AtomicTwoFileDismissal()._start_dismiss_server(self.paths, "r8-test")
        self.addCleanup(thread.join, 3)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        real_sync = manager._fsync_dir
        for target, undo_fault in ((retry, False), (notice, False), (notice, True)):
            failed = False

            def fail_sync(path, **kwargs):
                nonlocal failed
                if not failed and path == target.parent and json.loads(target.read_bytes()).get("dismissed"):
                    failed = True
                    raise OSError("injected after replacement")
                return real_sync(path, **kwargs)

            real_write = manager.atomic_write_bytes

            def fail_undo(path, data, **kwargs):
                if undo_fault and failed and path == retry and data == originals[0]:
                    raise OSError("retry restore failed")
                return real_write(path, data, **kwargs)

            with self.subTest(target=target.name, undo_fault=undo_fault), \
                    mock.patch.object(manager, "_fsync_dir", side_effect=fail_sync), \
                    mock.patch.object(manager, "atomic_write_bytes", side_effect=fail_undo):
                status, _, body = r7._http_req(port, "POST", "/api/upgrade-notice/dismiss", headers=headers)
                self.assertTrue(failed)
                self.assertEqual(status, 503, body)
            if undo_fault:
                self.assertIn(b"rollback pending", body)
                self.assertEqual(json.loads(mgr.pending_commit_path.read_bytes())["phase"], "rollback")
                self.assertTrue(mgr.reconcile_pending_commit())
            self.assertFalse(mgr.pending_commit_path.exists())
            self.assertEqual([p.read_bytes() for p in (retry, notice)], originals)


class DeviceAndPackSelection(AppCase):
    def setUp(self):
        super().setUp()
        fixture = delivery.TestSignedDelivery()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.platform = delivery.ri.current_platform_id()
        # Exercise all vendors with synthetic archives. The resolver excludes
        # the other OS's HIP pack even when its archive is present.
        self.hip_pack = "hip-win" if self.platform == delivery.WINDOWS else "hip-rocm7"
        self.stage = fixture.stage(platform=self.platform, packs=("cuda12", "cuda13", self.hip_pack, "sycl"))
        self.trust = fixture.trust
        self.weight_b = self.weight("B")
        self.mgr = self.make_manager(self.paths)
        self.bundle = self.mgr.create_bundle(
            self.root / "universal.zip", self.stage.index, self.stage.out_dir, include_app=True,
        )

    def make_manager(self, paths):
        return manager.InstallManager(paths.data_dir, production=True, public_key=self.trust,
                                      expected_platform=self.platform)

    def download(self, entry, *, dest_path, label):
        shutil.copyfile(self.stage.out_dir / entry["filename"], dest_path)
        self.assertEqual(crypto.sha256_file(dest_path), entry["sha256"])
        return downloader.DownloadResult(dest_path, entry["url"], entry["sha256"], entry["size"], 0, 1, (entry["url"],))

    @contextlib.contextmanager
    def host(self, output, *, vendors=None, cuda=None, fail=None):
        # Keep the manifest, module inventory and final pack checks real. Only
        # emulate the executable at the subprocess boundary of this signed fixture.
        self.probes = []

        def run(binary, args, *, label, **kwargs):
            staged = sorted(p.name for p in (binary.parent / "packs").glob("*") if p.is_dir())
            self.probes.append((args[0], staged))
            if fail == args[0] or fail == label:
                return 1, "", "fixture loader failure"
            if args[0] == "--packs":
                return 0, output, ""
            self.assertEqual(args, ["--module-check", "--json"])
            return 0, json.dumps({
                "mode": "builtin_inventory", "ok": True, "verified_dir": "builtin", "expected_dir": "builtin",
                "modules": [{"id": mid, "ok": True} for mid in delivery.ri.IN_SCOPE_MODELS],
            }), ""

        with (
            mock.patch.object(manager.InstallManager, "_detect_gpu_vendors", return_value=vendors),
            mock.patch.object(manager.InstallManager, "_detect_cuda_pack", return_value=cuda),
            mock.patch.object(manager, "probe_native_binary", wraps=manager.probe_native_binary) as probe,
            mock.patch.object(manager, "_run_probe_process", side_effect=run),
            mock.patch.object(manager.InstallManager, "_download_signed_artifact", side_effect=self.download),
            mock.patch.object(manager.InstallManager, "fetch_and_verify_index", return_value=(self.stage.index, "fixture")),
            mock.patch.dict(delivery.repo_identity.PINNED_RELEASE_PUBLIC_KEYS, self.trust, clear=True),
        ):
            yield probe

    def bootstrap(self, paths, *, online=False, local=False, **kwargs):
        return bootstrap.BootstrapRunner(paths).run(bootstrap.BootstrapOptions(
            paths=paths, model_dir=self.weight_b.parent, production=True, public_key=self.trust,
            index_url=delivery.BASE_URL + "/index.json" if online else None,
            from_bundle=None if online or local else self.bundle, allow_loopback_urls=True, **kwargs,
        ))

    def assert_launch_device(self, paths, backend, gpu):
        cfg = json.loads((paths.managed_configs_dir / "hy4.json").read_bytes())
        self.assertEqual((cfg["backend"], cfg["gpus"]), (backend, [gpu]))
        with mock.patch.object(cli, "create_unified_runtime_server", side_effect=r7._make_ok_server_factory(paths)) as create:
            outcome = launch.run_launch(paths=paths, port=r7._free_tcp_port(), open_browser=False, headless=True,
                                        on_server_ready=lambda *_: None)
            self.assertTrue(outcome.ok and outcome.model_loaded, outcome.error)
            kw = create.call_args.kwargs
            argv = cli.build_engine_command(kw["core_path"], kw["opts"], extra_engine_args=kw["extra_engine_args"])
            self.assertEqual(argv[argv.index("--backend") + 1], backend)
            self.assertEqual(argv[argv.index("--gpus") + 1], str(gpu))

    def test_real_signed_multi_vendor_config_and_launch_use_native_device_rows(self):
        for backend, device, output in (
            ("hip", 2, f"cpu\ncuda13 (no devices)\n{self.hip_pack}\n  hip:2 Radeon gfx1100\nsycl (no devices)"),
            ("sycl", 0, f"cpu\ncuda13 (no devices)\n{self.hip_pack} (no devices)\nsycl\n  sycl:0 Arc B580"),
        ):
            for online in (True, False):
                paths = resolve_paths(data_dir=self.root / f"{backend}-{online}")
                with self.subTest(backend=backend, online=online), self.host(output) as probe:
                    result = self.bootstrap(paths, online=online, packs=("cuda13", self.hip_pack, "sycl"))
                    self.assertTrue(result.ok, result.error)
                    self.assertEqual(set(probe.call_args.kwargs["expected_packs"]), {"cuda13", self.hip_pack, "sycl"})
                    self.assert_launch_device(paths, backend, device)
                    saved = result.managed_config_path.read_bytes()
                    override = self.bootstrap(paths, local=True, backend="cuda")
                    self.assertFalse(override.ok)
                    self.assertIn("no matching usable device", override.error)
                    for options in ({"backend": "cuda"}, {"gpus": [9]}):
                        with mock.patch.object(cli, "create_unified_runtime_server") as create:
                            outcome = launch.run_launch(
                                paths=paths, headless=True, open_browser=False, port=r7._free_tcp_port(), **options,
                            )
                            self.assertFalse(outcome.ok)
                            self.assertIn("no matching usable device", outcome.error)
                            create.assert_not_called()
                    self.assertEqual(result.managed_config_path.read_bytes(), saved)

    def test_inconclusive_and_ambiguous_probe_do_not_publish_or_choose_cpu(self):
        for output in (f"cpu\ncuda13 (no devices)\n{self.hip_pack} (no devices)\nsycl (no devices)",
                       f"cpu\ncuda13\n  cuda:0 RTX\n{self.hip_pack}\n  hip:0 Radeon\nsycl (no devices)"):
            with self.subTest(output=output), self.host(output):
                result = self.bootstrap(self.paths, packs=("cuda13", self.hip_pack, "sycl"))
                self.assertFalse(result.ok)
                self.assertIn("--backend", result.error)
                self.assertFalse(self.mgr.active_release_path.exists())
                self.assertFalse((self.paths.config_dir / "selected_model.json").exists())
        with self.host(output):
            result = self.bootstrap(self.paths, backend="hip")
            self.assertTrue(result.ok, result.error)
            self.assert_launch_device(self.paths, "hip", 0)

    def test_2499_only_target_packs_reach_both_signed_install_paths(self):
        for online in (True, False):
            for label, opts, vendors, cuda, expected, rows in (
                ("cpu", {"allow_cpu": True}, {"hip", "cuda"}, "cuda13", [], "cpu"),
                ("cuda", {"backend": "cuda"}, {"hip", "cuda"}, "cuda12", ["cuda12"], "cpu\ncuda12\n  cuda:0 A"),
                ("lxc", {}, None if sys.platform.startswith("linux") else {"cuda"}, "cuda13",
                 ["cuda13"], "cpu\ncuda13\n  cuda:0 A\n  cuda:1 B\n  cuda:2 C\n  cuda:3 D"),
                ("hip", {}, {"hip"}, None, [self.hip_pack], f"cpu\n{self.hip_pack}\n  hip:0 A"),
            ):
                paths = resolve_paths(data_dir=self.root / f"{label}-{online}")
                with self.subTest(label=label, online=online), self.host(rows, vendors=vendors, cuda=cuda):
                    result = self.bootstrap(paths, online=online, **opts)
                    self.assertTrue(result.ok, result.error)
                    self.assertEqual(list(result.packs), expected)
                    self.assertEqual(self.probes[:3], [(flag, expected) for flag in ("--packs", "--module-check", "--packs")])
                    active = self.make_manager(paths).verify_active_release(probe_binary=False)
                    self.assertEqual(list(active["packs"]), expected)
                    self.assertIn(self.hip_pack, active["meta"]["signed_index"]["packs"])
                    if label == "lxc":
                        self.assertEqual(json.loads(result.managed_config_path.read_bytes())["gpus"], [0, 1, 2, 3])

    def test_2499_failed_probe_never_replaces_working_release(self):
        with self.host("cpu\ncuda13\n  cuda:0 A", cuda="cuda13"):
            first = self.bootstrap(self.paths, backend="cuda")
            self.assertTrue(first.ok, first.error)
        files = (self.mgr.active_release_path, first.managed_config_path, self.paths.config_dir / "selected_model.json")
        before = [p.read_bytes() for p in files]
        for flag in ("--packs", "--module-check", "native"):
            with self.subTest(flag=flag), self.host("cpu", fail=flag):
                failed = self.bootstrap(self.paths, backend="cpu", allow_cpu=True)
                self.assertFalse(failed.ok)
                self.assertIn("code 1", failed.error)
                self.assertEqual([p.read_bytes() for p in files], before)
        with self.host("cpu"):
            changed = self.bootstrap(self.paths, online=True, allow_cpu=True, packs=())
            self.assertTrue(changed.ok, changed.error)
            self.assertEqual(changed.packs, ())

    def test_2499_subset_cpu_does_not_inherit_packs_or_orphan_siblings(self):
        with self.host("cpu"):
            self.mgr.install_release_set(self.stage.index, packs=[self.hip_pack], probe_binary=False)
            sibling = self.paths.managed_configs_dir / "ds4.json"
            sibling.write_text(json.dumps({"model_id": "ds4", "backend": "hip"}))
            before = self.mgr.active_release_path.read_bytes()
            with self.assertRaisesRegex(manager.InstallError, "ds4.json"):
                self.mgr.install_release_set(self.stage.index, packs=[], modules=[])
            self.assertEqual(self.mgr.active_release_path.read_bytes(), before)
            sibling.unlink()
            result = self.mgr.install_release_set(self.stage.index, packs=[], modules=[])
            self.assertEqual(result.packs, ())

    def test_2499_cpu_still_rejects_extra_members_and_damaged_unselected_hip(self):
        for extra, error in ((True, "extra member"), (False, "SHA-256 mismatch")):
            altered = self.root / "bad.zip"
            with zipfile.ZipFile(self.bundle) as source, zipfile.ZipFile(altered, "w") as dest:
                for name in source.namelist():
                    data = source.read(name)
                    if not extra and self.hip_pack in name:
                        data = bytes([data[0] ^ 1]) + data[1:]
                    dest.writestr(name, data)
                if extra:
                    dest.writestr("packs/unlisted.so", b"extra")
            with self.host("cpu"), self.assertRaisesRegex(manager.BundleError, error):
                self.mgr.install_from_bundle(altered, preferred_pack="cpu")
            self.assertFalse(self.mgr.active_release_path.exists())

    def test_offline_alternatives_and_vendor_filter_are_bound_to_recipient(self):
        with zipfile.ZipFile(self.bundle) as zf:
            names = zf.namelist()
            for pack in ("cuda12", "cuda13"):
                self.assertTrue(any(pack in n for n in names))
        for label, rows, expected in (
            ("volta", "7.0, 580.30", "cuda12"), ("modern", "8.6, 580.30", "cuda13"),
            ("mixed", "8.6, 590.60\n7.0, 590.60", "cuda12"),
        ):
            with self.subTest(host=label), mock.patch.object(shutil, "which", return_value="nvidia-smi"), \
                    mock.patch.object(manager.subprocess, "run", return_value=mock.Mock(stdout=rows)):
                detected = manager.InstallManager._detect_cuda_pack()
            paths = resolve_paths(data_dir=self.root / label)
            with self.host(f"cpu\n{expected}\n  cuda:0 GPU", cuda=detected, vendors={"cuda"}) as probe:
                result = self.bootstrap(paths)
                self.assertTrue(result.ok, result.error)
                self.assertEqual(result.packs, (expected,))
                self.assertEqual(probe.call_args.kwargs["expected_packs"], [expected])
                self.assert_launch_device(paths, "cuda", 0)
        for backend, pack in (("hip", self.hip_pack), ("sycl", "sycl")):
            with self.host(f"cpu\n{pack}\n  {backend}:0 GPU", vendors={backend}):
                plan = self.mgr.inspect_bundle_release_plan(self.bundle)
                self.assertEqual(plan["packs"], [pack])
        with self.host("", vendors={"cuda"}, cuda="cuda13"):
            plan = self.mgr.inspect_bundle_release_plan(self.bundle, preferred_pack="cuda12")
            self.assertEqual(plan["packs"], ["cuda12"])
            with self.assertRaisesRegex(manager.BundleError, "conflicting backend"):
                self.mgr.install_from_bundle(self.bundle, packs=["cuda12", "cuda13"])
            with self.assertRaisesRegex(manager.BundleError, "packs changed"):
                self.mgr.install_from_bundle(self.bundle, expected_packs=plan["packs"])

    def test_unselected_cuda_archive_is_verified_before_activation(self):
        altered = self.root / "altered.zip"
        with zipfile.ZipFile(self.bundle) as source, zipfile.ZipFile(altered, "w") as dest:
            for name in source.namelist():
                data = source.read(name)
                if "cuda13" in name:
                    data = bytes([data[0] ^ 1]) + data[1:]
                dest.writestr(name, data)
        with self.host("cpu\ncuda12\n  cuda:0 GPU", cuda="cuda12", vendors={"cuda"}):
            with self.assertRaisesRegex(manager.BundleError, "SHA-256 mismatch"):
                self.mgr.install_from_bundle(altered)
            with self.assertRaisesRegex(manager.BundleError, "needs CUDA 12"):
                self.mgr.inspect_bundle_release_plan(self.bundle, preferred_pack="cuda13")
            with self.assertRaisesRegex(manager.BundleError, "needs CUDA 12"):
                self.mgr.install_from_bundle(self.bundle, packs=["cuda13"])
            self.assertFalse(self.mgr.active_release_path.exists())

    def test_no_flag_cli_update_preserves_compatible_pack_and_reprobes_when_needed(self):
        for installed, detected, expected in (
            ("cuda12", None, "cuda12"), ("cuda12", "cuda13", "cuda12"),
            ("cuda13", "cuda12", "cuda12"), ("cuda13", "cuda13", "cuda13"),
        ):
            with self.subTest(installed=installed, detected=detected), self.host(
                f"cpu\n{expected}\n  cuda:0 GPU", vendors={"cuda"} if detected else None, cuda=detected,
            ):
                # Seed the previous generation before simulating the changed driver.
                with mock.patch.object(self.mgr, "_detect_cuda_pack", return_value="cuda13"):
                    self.mgr.install_release_set(self.stage.index, packs=[installed], probe_binary=False)
                stdout = io.StringIO()
                with (
                    mock.patch.object(bootstrap.BootstrapRunner, "discover_official_index_url",
                                      return_value=delivery.BASE_URL + "/index.json") as discover,
                    contextlib.redirect_stdout(stdout),
                ):
                    rc = cli.main(["update"], repo_root=ROOT, env={"MAYA_DATA_DIR": str(self.paths.data_dir)})
                self.assertEqual(rc, 0, stdout.getvalue())
                discover.assert_called_once()
                self.assertEqual(json.loads(stdout.getvalue())["installed"]["packs"], [expected])
                self.assertEqual(list(self.mgr.verify_active_release(probe_binary=False)["packs"]), [expected])


if __name__ == "__main__":
    unittest.main()
