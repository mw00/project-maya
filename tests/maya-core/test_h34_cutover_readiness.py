#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/contract-gates.md
"""Task H34 unit tests: model-by-model `--engine core` cutover readiness & parity records."""

from __future__ import annotations

import datetime as _dt
import io
import json
import sys
import tempfile
import unittest
from unittest import mock
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import maya  # noqa: E402
from tools import maya_core_cutover as CO  # noqa: E402


def _make_passing_gates(**overrides) -> CO.GateResults:
    data = {
        "exact_invariants": {inv: True for inv in CO.EXACT_SUITE_INVARIANTS},
        "contract_gates": {g: True for g in CO.CONTRACT_GATES},
        "sanitizer_errors": 0,
        "kld_delta": 0.0008,
        "hw_ceiling_pct": 85.0,
        "core_tok_s": 130.0,
        "v1243_tok_s": 127.2,
        "cross_platform_checks": {c: True for c in CO.CROSS_PLATFORM_CHECKS},
        "real_weight_verified": True,
        "notes": "all gates passing",
    }
    if "baseline_tok_s" in overrides and "v1243_tok_s" not in overrides:
        data.pop("v1243_tok_s", None)
    data.update(overrides)
    return CO.GateResults.from_dict(data)


class CutoverScopeAndOrderTests(unittest.TestCase):
    def test_exact_six_model_cutover_order(self) -> None:
        self.assertEqual(
            CO.CUTOVER_ORDER,
            ("qwen4moe", "ik2", "hy4", "nemochonk", "glm53", "ds4"),
        )
        policy = CO.CutoverPolicy()
        for expected_stage, mid in enumerate(CO.CUTOVER_ORDER, 1):
            self.assertTrue(policy.is_in_scope(mid))
            self.assertEqual(policy.stage_of(mid), expected_stage)

    def test_alias_normalization_and_variant_discrimination(self) -> None:
        self.assertEqual(CO.normalize_model_id("qwen4exp"), "qwen4moe")
        self.assertEqual(CO.normalize_model_id("inkling2_loop"), "ik2")
        self.assertEqual(CO.normalize_model_id("hy_v4_flash"), "hy4")
        self.assertEqual(CO.normalize_model_id("mistral-5-nano"), "nemochonk")
        self.assertEqual(CO.normalize_model_id("glm5-next"), "glm53")
        self.assertEqual(CO.normalize_model_id("deepseek41"), "ds4")

        # Out-of-scope variants of GLM and Inkling MUST NOT alias into in-scope Flash / Mini.
        self.assertEqual(CO.normalize_model_id("glm53", architecture="glm-dsa"), "glm53-744b")
        self.assertEqual(CO.normalize_model_id("glm53", variant="GLM-5.3-744B"), "glm53-744b")
        self.assertEqual(CO.normalize_model_id("glm-dsa"), "glm53-744b")
        self.assertEqual(CO.normalize_model_id("ik2", variant="Inkling-2-Small"), "ik2-small")
        self.assertEqual(CO.normalize_model_id("ik2", variant="594B"), "ik2-small")
        self.assertEqual(CO.normalize_model_id("inkling-2-small"), "ik2-small")

    def test_out_of_scope_models_always_fail_closed_to_legacy(self) -> None:
        passing = _make_passing_gates()
        out_of_scope_cases = [
            ("mm3", None, None),
            ("minimax_m3", None, None),
            ("ling", None, None),
            ("ling3_2", None, None),
            ("qwen38", None, None),
            ("qwen3.8", None, None),
            ("glm53-744b", None, None),
            ("glm53", "glm-dsa", None),
            ("glm53", None, "744b"),
            ("ik2-small", None, None),
            ("ik2", None, "small"),
            ("totally-unknown-model", None, None),
            ("", None, None),
        ]
        for mid, arch, var in out_of_scope_cases:
            ev = CO.evaluate_model_cutover(mid, passing, architecture=arch, variant=var)
            self.assertFalse(ev.in_scope, f"{mid}/{arch}/{var} must be out-of-scope")
            self.assertFalse(ev.ready)
            self.assertIsNone(ev.cutover_stage)
            self.assertTrue(ev.blockers)

            for flag in ("auto", "core", "legacy"):
                sel = CO.select_default_engine(
                    mid,
                    engine_flag=flag,
                    core_binary_available=True,
                    gate_results=passing,
                    pack_available=True,
                    architecture=arch,
                    variant=var,
                )
                self.assertEqual(sel.engine, "legacy", f"{mid} under --engine {flag} must stay legacy")
                if flag != "legacy":
                    self.assertTrue(sel.fallback)


class EngineFlagPrecedenceTests(unittest.TestCase):
    def test_precedence_legacy_core_auto(self) -> None:
        passing = _make_passing_gates()
        blocked = _make_passing_gates(kld_delta=0.01)

        # 1. Explicit --engine legacy always returns legacy even when all gates pass.
        sel = CO.select_default_engine("qwen4moe", "legacy", True, passing)
        self.assertEqual(sel.engine, "legacy")
        self.assertFalse(sel.fallback)

        # 2. Explicit --engine core overrides blocked gates for in-scope model when binary+pack exist.
        sel = CO.select_default_engine("hy4", "core", True, blocked, pack_available=True)
        self.assertEqual(sel.engine, "core")
        self.assertFalse(sel.fallback)
        self.assertIsNotNone(sel.evaluation)
        self.assertFalse(sel.evaluation.ready)

        # 3. Explicit --engine core still safely falls back to legacy if binary or pack is missing.
        sel_no_bin = CO.select_default_engine("hy4", "core", False, passing, pack_available=True)
        self.assertEqual(sel_no_bin.engine, "legacy")
        self.assertTrue(sel_no_bin.fallback)
        self.assertIn("binary unavailable", sel_no_bin.reason)

        sel_no_pack = CO.select_default_engine("hy4", "core", True, passing, pack_available=False)
        self.assertEqual(sel_no_pack.engine, "legacy")
        self.assertTrue(sel_no_pack.fallback)
        self.assertIn("pack unavailable", sel_no_pack.reason)

        # 4. --engine auto selects core ONLY when all gates pass AND binary+pack available.
        pol_single = CO.CutoverPolicy(enforce_stage_order=False)
        sel_auto_ok = CO.select_default_engine("ik2", "auto", True, passing, pack_available=True, policy=pol_single)
        self.assertEqual(sel_auto_ok.engine, "core")
        self.assertFalse(sel_auto_ok.fallback)

        sel_auto_blocked = CO.select_default_engine("ik2", "auto", True, blocked, pack_available=True, policy=pol_single)
        self.assertEqual(sel_auto_blocked.engine, "legacy")
        self.assertTrue(sel_auto_blocked.fallback)

        sel_auto_none = CO.select_default_engine("ik2", "auto", True, None, pack_available=True, policy=pol_single)
        self.assertEqual(sel_auto_none.engine, "legacy")
        self.assertTrue(sel_auto_none.fallback)

        # 5. Default policy enforces stage order consistently across CutoverPolicy() and DEFAULT_POLICY.
        self.assertTrue(CO.CutoverPolicy().enforce_stage_order)
        self.assertTrue(CO.DEFAULT_POLICY.enforce_stage_order)
        sel_stage_blocked = CO.select_default_engine("ik2", "auto", True, passing, pack_available=True)
        self.assertEqual(sel_stage_blocked.engine, "legacy")
        self.assertTrue(sel_stage_blocked.fallback)

        # 6. Unknown engine flag fails loudly with ValueError.
        with self.assertRaises(ValueError):
            CO.select_default_engine("qwen4moe", "bogus", True, passing)


class FailClosedGateEnforcementTests(unittest.TestCase):
    def test_all_six_in_scope_models_pass_when_all_gates_green(self) -> None:
        all_green = {mid: _make_passing_gates() for mid in CO.CUTOVER_ORDER}
        policy = CO.CutoverPolicy(enforce_stage_order=True)
        evals = policy.evaluate_all(all_green)
        self.assertEqual([e.canonical_id for e in evals], list(CO.CUTOVER_ORDER))
        for idx, ev in enumerate(evals, 1):
            self.assertEqual(ev.cutover_stage, idx)
            self.assertTrue(ev.ready, f"{ev.canonical_id} should be ready: {ev.blockers}")
            self.assertEqual(ev.blockers, ())

    def test_exact_suite_missing_or_failed_invariant_fails_closed(self) -> None:
        # Missing one invariant
        partial_inv = {inv: True for inv in CO.EXACT_SUITE_INVARIANTS[:-1]}
        ev = CO.evaluate_model_cutover("qwen4moe", _make_passing_gates(exact_invariants=partial_inv))
        self.assertFalse(ev.ready)
        self.assertFalse(ev.gate_statuses["exact_suite"])

        # One invariant explicitly False
        bad_inv = {inv: True for inv in CO.EXACT_SUITE_INVARIANTS}
        bad_inv["eager_eq_graph"] = False
        ev2 = CO.evaluate_model_cutover("qwen4moe", _make_passing_gates(exact_invariants=bad_inv))
        self.assertFalse(ev2.ready)
        self.assertFalse(ev2.gate_statuses["exact_suite"])

    def test_contract_gates_missing_or_failed_fails_closed(self) -> None:
        partial_g = {g: True for g in CO.CONTRACT_GATES[:-1]}
        ev = CO.evaluate_model_cutover("ik2", _make_passing_gates(contract_gates=partial_g))
        self.assertFalse(ev.ready)
        self.assertFalse(ev.gate_statuses["contract_gates"])

        bad_g = {g: True for g in CO.CONTRACT_GATES}
        bad_g["G4"] = False
        ev2 = CO.evaluate_model_cutover("ik2", _make_passing_gates(contract_gates=bad_g))
        self.assertFalse(ev2.ready)
        self.assertFalse(ev2.gate_statuses["contract_gates"])

    def test_sanitizer_errors_must_be_explicit_zero(self) -> None:
        for bad in (None, 1, -1, True, "0"):
            ev = CO.evaluate_model_cutover("hy4", _make_passing_gates(sanitizer_errors=bad))
            self.assertFalse(ev.ready, f"sanitizer_errors={bad!r} must fail closed")
            self.assertFalse(ev.gate_statuses["sanitizer"])

    def test_kld_threshold_enforced_and_nonfinite_rejected(self) -> None:
        pol_single = CO.CutoverPolicy(enforce_stage_order=False)
        # Boundary +0.002 passes
        ev_edge = CO.evaluate_model_cutover("nemochonk", _make_passing_gates(kld_delta=0.002), policy=pol_single)
        self.assertTrue(ev_edge.ready)
        self.assertTrue(ev_edge.gate_statuses["kld"])

        # > +0.002, None, NaN, Inf all fail closed
        for bad in (0.002001, 0.01, None, float("nan"), float("inf"), float("-inf")):
            ev = CO.evaluate_model_cutover("nemochonk", _make_passing_gates(kld_delta=bad), policy=pol_single)
            self.assertFalse(ev.ready, f"kld_delta={bad!r} must fail closed")
            self.assertFalse(ev.gate_statuses["kld"])

    def test_throughput_either_80pct_ceiling_or_v1243_parity(self) -> None:
        pol_single = CO.CutoverPolicy(enforce_stage_order=False)
        # Pass via >= 80% hardware ceiling alone
        ev_ceil = CO.evaluate_model_cutover(
            "glm53",
            _make_passing_gates(hw_ceiling_pct=80.0, core_tok_s=None, v1243_tok_s=None),
            policy=pol_single,
        )
        self.assertTrue(ev_ceil.ready)
        self.assertTrue(ev_ceil.gate_statuses["throughput"])

        # Pass via >= v1.2.43 tok/s alone
        ev_v1243 = CO.evaluate_model_cutover(
            "glm53",
            _make_passing_gates(hw_ceiling_pct=65.0, core_tok_s=75.0, v1243_tok_s=74.18),
            policy=pol_single,
        )
        self.assertTrue(ev_v1243.ready)
        self.assertTrue(ev_v1243.gate_statuses["throughput"])

        # Fail when BOTH are below bar or missing/non-finite
        for kwargs in (
            dict(hw_ceiling_pct=79.9, core_tok_s=70.0, v1243_tok_s=74.18),
            dict(hw_ceiling_pct=None, core_tok_s=None, v1243_tok_s=None),
            dict(hw_ceiling_pct=float("nan"), core_tok_s=100.0, v1243_tok_s=0.0),
        ):
            ev = CO.evaluate_model_cutover("glm53", _make_passing_gates(**kwargs), policy=pol_single)
            self.assertFalse(ev.ready)
            self.assertFalse(ev.gate_statuses["throughput"])

    def test_p002_strict_json_booleans_real_weight_and_fabricated_json_rejected(self) -> None:
        pol_single = CO.CutoverPolicy(enforce_stage_order=False)
        # String "false", "0", integer 1, None MUST NOT pass as True in exact/contract/cross-platform maps.
        for bad_val in ("false", "0", "true", 1, 0, None):
            bad_exact = {inv: True for inv in CO.EXACT_SUITE_INVARIANTS}
            bad_exact["whole_eq_parts"] = bad_val
            ev = CO.evaluate_model_cutover("qwen4moe", _make_passing_gates(exact_invariants=bad_exact), policy=pol_single)
            self.assertFalse(ev.ready, f"exact_invariants={bad_val!r} must fail closed")
            self.assertFalse(ev.gate_statuses["exact_suite"])

            bad_contract = {g: True for g in CO.CONTRACT_GATES}
            bad_contract["G1"] = bad_val
            ev2 = CO.evaluate_model_cutover("qwen4moe", _make_passing_gates(contract_gates=bad_contract), policy=pol_single)
            self.assertFalse(ev2.ready, f"contract_gates={bad_val!r} must fail closed")
            self.assertFalse(ev2.gate_statuses["contract_gates"])

            bad_xplat = {c: True for c in CO.CROSS_PLATFORM_CHECKS}
            bad_xplat["check_hip_compat"] = bad_val
            ev3 = CO.evaluate_model_cutover("qwen4moe", _make_passing_gates(cross_platform_checks=bad_xplat), policy=pol_single)
            self.assertFalse(ev3.ready, f"cross_platform_checks={bad_val!r} must fail closed")
            self.assertFalse(ev3.gate_statuses["cross_platform"])

        # real_weight_verified MUST be explicitly True (reject None, False, 0, 1, "true").
        for bad_rw in (None, False, 0, 1, "true", "false"):
            ev_rw = CO.evaluate_model_cutover("qwen4moe", _make_passing_gates(real_weight_verified=bad_rw), policy=pol_single)
            self.assertFalse(ev_rw.ready, f"real_weight_verified={bad_rw!r} must fail closed")
            self.assertFalse(ev_rw.gate_statuses["real_weight"])

        # Fabricated ready=True JSON payload MUST be caught by validate_cutover_json().
        report = CO.build_status_report()
        fabricated = json.loads(json.dumps(report))
        fabricated["models"][0]["ready"] = True
        fabricated["models"][0]["blockers"] = []
        fabricated["ready_count"] = 1
        errs = CO.validate_cutover_json(fabricated)
        self.assertTrue(errs, "fabricated ready=True report must fail validation")

        # --release-check returns non-zero on blocked snapshot and 0 on a complete dated all-green evidence file.
        self.assertNotEqual(CO.main(["--release-check", "--json"]), 0)
        import datetime as _dt
        now_iso = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        mod_hashes = {mid: f"{(i + 10):064x}" for i, mid in enumerate(CO.CUTOVER_ORDER, 1)}
        rel_inv = {
            "app": "d" * 64,
            "packs": {"cuda13": "e" * 64},
            "modules": mod_hashes,
        }
        inv_sha = CO.canonical_inventory_sha256(rel_inv)
        all_green = {}
        for mid in CO.CUTOVER_ORDER:
            rec = _make_passing_gates().to_dict()
            rec.update({
                "measured_at": now_iso,
                "commit": "abcdef1234567890abcdef1234567890abcdef12",
                "stage_id": "2.0.0:linux-x86_64-cuda",
                "inventory_sha256": inv_sha,
                "binary_sha256": "a" * 64,
                "weight_sha256": "b" * 64,
                "module_sha256": mod_hashes[mid],
                "app_sha256": "d" * 64,
                "pack_id": "cuda13",
                "pack_sha256": "e" * 64,
                "variant": f"{mid}-default",
                "platform": "linux-x86_64-cuda",
                "workload": "p512_tg128",
                "comparison_build": "v1.2.43",
                "comparison_binary_sha256": "c" * 64,
                "comparison_weight_sha256": "b" * 64,
                "comparison_variant": f"{mid}-default",
                "comparison_platform": "linux-x86_64-cuda",
                "comparison_workload": "p512_tg128",
            })
            all_green[mid] = rec
        green_report = CO.build_status_report(
            all_green,
            retirement_gate_results={
                **{k: True for k in CO.RETIREMENT_GATE_CHECKS},
                "files_scanned": {"hygiene": 40, "retired": 20, "urls": 25, "installed_tree": 80},
                "retirement_mode": "retain-out-of-scope",
                "retired_models_checked": list(CO.CUTOVER_ORDER),
                "url_scope": "core",
                "release_evidence_mode": True,
                "distribution_approved": True,
                "release_version": "2.0.0",
                "stage_id": "2.0.0:linux-x86_64-cuda",
                "staged_index_sha256": "e" * 64,
            },
        )
        rel_record = {
            "commit": "abcdef1234567890abcdef1234567890abcdef12",
            "version": "2.0.0",
            "stage_id": "2.0.0:linux-x86_64-cuda",
            "inventory_sha256": inv_sha,
            "binary_sha256": "a" * 64,
            "platform": "linux-x86_64-cuda",
            "weight_sha256_by_model": {mid: "b" * 64 for mid in CO.CUTOVER_ORDER},
            "allowed_variants_by_model": {mid: [f"{mid}-default"] for mid in CO.CUTOVER_ORDER},
            "workload": "p512_tg128",
            "release_inventory": rel_inv,
            "trusted_comparison_baselines": {
                "v1.2.43": {"binary_sha256": "c" * 64},
            },
        }
        stage_truth = {
            "stage_id": "2.0.0:linux-x86_64-cuda",
            "version": "2.0.0",
            "platform": "linux-x86_64-cuda",
            "staged_index_sha256": "e" * 64,
            "core_archive_sha256": "9" * 64,
            "binary_sha256": "a" * 64,
            "release_inventory": rel_inv,
            "inventory_sha256": inv_sha,
            "shipped_packs": ["cuda13"],
        }
        from unittest import mock as _mock
        with _mock.patch.object(CO, "derive_stage_release_inventory", return_value=stage_truth):
            self.assertEqual(
                CO.validate_cutover_json(
                    green_report,
                    require_all_ready=True,
                    proposed_release=rel_record,
                    staged_release_dir=Path("/tmp/maya-h34-stage"),
                ),
                [],
            )

    def test_cross_platform_seven_of_seven_enforced(self) -> None:
        six_of_seven = {c: True for c in CO.CROSS_PLATFORM_CHECKS[:-1]}
        ev = CO.evaluate_model_cutover("ds4", _make_passing_gates(cross_platform_checks=six_of_seven))
        self.assertFalse(ev.ready)
        self.assertFalse(ev.gate_statuses["cross_platform"])

        one_fail = {c: True for c in CO.CROSS_PLATFORM_CHECKS}
        one_fail["pr_hygiene_check"] = False
        ev2 = CO.evaluate_model_cutover("ds4", _make_passing_gates(cross_platform_checks=one_fail))
        self.assertFalse(ev2.ready)
        self.assertFalse(ev2.gate_statuses["cross_platform"])

    def test_stage_order_blocks_later_model_if_earlier_stage_blocked(self) -> None:
        policy = CO.CutoverPolicy(enforce_stage_order=True)
        # Stage 1 (`qwen4moe`) ready, Stage 2 (`ik2`) blocked, Stage 3..6 green -> Stage 3..6 blocked by stage order!
        results = {mid: _make_passing_gates() for mid in CO.CUTOVER_ORDER}
        results["ik2"] = _make_passing_gates(kld_delta=0.05)
        evals = {ev.canonical_id: ev for ev in policy.evaluate_all(results)}

        self.assertTrue(evals["qwen4moe"].ready)
        self.assertFalse(evals["ik2"].ready)
        for downstream in ("hy4", "nemochonk", "glm53", "ds4"):
            self.assertFalse(evals[downstream].ready)
            self.assertFalse(evals[downstream].gate_statuses["stage_order"])
            self.assertTrue(any("ik2" in b for b in evals[downstream].blockers))


class MayaPyIntegrationAndParityRecordTests(unittest.TestCase):
    def test_retired_engine_points_to_rollback_without_launching(self) -> None:
        for args, env in ((["--engine", "legacy"], {}), (["--engine=legacy"], {}), ([], {"MAYA_APP": "0"})):
            with self.subTest(args=args, env=env), mock.patch.dict(maya.os.environ, env, clear=True), \
                    mock.patch.object(sys, "argv", ["maya.py", *args]), \
                    mock.patch.object(maya.cli, "main") as run, redirect_stderr(io.StringIO()) as err:
                self.assertEqual(maya.main(), 2)
                run.assert_not_called()
                self.assertIn("v1.2.48", err.getvalue())
                self.assertIn("docs/LEGACY_MODELS.md", err.getvalue())

    def test_launcher_routes_commands_and_preserves_restart_status(self) -> None:
        with mock.patch.dict(maya.os.environ, {}, clear=True), \
                mock.patch.object(maya.cli, "main", return_value=7) as run, \
                mock.patch.object(maya.legacy_upgrade, "run_maya_py_handoff", return_value=75) as restart:
            with mock.patch.object(sys, "argv", ["maya.py", "--version"]):
                self.assertEqual(maya.main(), 7)
                run.assert_called_once_with(["--version"], repo_root=ROOT)
                restart.assert_not_called()
            args = ["--yes", "--config", "maya-hy4.json"]
            with mock.patch.object(sys, "argv", ["maya.py", *args]):
                self.assertEqual(maya.main(), 75)
                restart.assert_called_once_with(args, repo_root=ROOT, warn_fn=maya.warn)
                self.assertEqual(run.call_count, 1)

    def test_current_parity_snapshot_is_honest_and_valid_json(self) -> None:
        report = CO.build_status_report()
        # Round-trip JSON cleanly and validate structure.
        encoded = json.dumps(report, indent=2)
        decoded = json.loads(encoded)
        self.assertEqual(CO.validate_cutover_json(decoded), [])
        self.assertEqual(decoded["total_in_scope"], 6)
        # Honest status: no model prematurely claims default-flip readiness while blockers remain.
        self.assertEqual(decoded["ready_count"], 0)
        for m in decoded["models"]:
            self.assertFalse(m["ready"])
            self.assertTrue(m["blockers"], f"{m['canonical_id']} must state explicit blockers")

    def test_parity_records_and_retirement_checklist_markdown_validation(self) -> None:
        parity_path = ROOT / "docs" / "maya-core" / "CUTOVER_PARITY_RECORDS.md"
        retire_path = ROOT / "docs" / "maya-core" / "LEGACY_RETIREMENT_CHECKLIST.md"
        self.assertTrue(parity_path.is_file(), f"missing {parity_path}")
        self.assertTrue(retire_path.is_file(), f"missing {retire_path}")

        parity_errs = CO.validate_parity_records_markdown(parity_path.read_text(encoding="utf-8"))
        self.assertEqual(parity_errs, [], f"CUTOVER_PARITY_RECORDS.md errors: {parity_errs}")

        retire_errs = CO.validate_retirement_checklist_markdown(retire_path.read_text(encoding="utf-8"))
        self.assertEqual(retire_errs, [], f"LEGACY_RETIREMENT_CHECKLIST.md errors: {retire_errs}")

        # CLI --validate-docs exit code 0
        self.assertEqual(CO.main(["--validate-docs", "--root", str(ROOT)]), 0)

    def test_p002_r3_mandatory_schema_version_release_record_and_comparison_weights(self) -> None:
        import datetime as _dt
        now_iso = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        wmap = {mid: f"{i:064x}" for i, mid in enumerate(CO.CUTOVER_ORDER, 1)}
        mmap = {mid: f"{(i + 20):064x}" for i, mid in enumerate(CO.CUTOVER_ORDER, 1)}
        rel_inv = {
            "app": "d" * 64,
            "packs": {"cuda13": "e" * 64},
            "modules": mmap,
        }
        inv_sha = CO.canonical_inventory_sha256(rel_inv)
        all_green = {}
        for mid in CO.CUTOVER_ORDER:
            rec = _make_passing_gates().to_dict()
            rec.update({
                "measured_at": now_iso,
                "commit": "00e3181a4175bec3e1808007d4d2e1d607032d59",
                "stage_id": "2.0.0:linux-x86_64",
                "inventory_sha256": inv_sha,
                "binary_sha256": "a" * 64,
                "weight_sha256": wmap[mid],
                "module_sha256": mmap[mid],
                "app_sha256": "d" * 64,
                "pack_id": "cuda13",
                "pack_sha256": "e" * 64,
                "variant": f"{mid}-default",
                "platform": "linux-x86_64",
                "workload": "p512_tg128",
                "comparison_build": "v1.2.43",
                "comparison_binary_sha256": "c" * 64,
                "comparison_weight_sha256": wmap[mid],
                "comparison_variant": f"{mid}-default",
                "comparison_platform": "linux-x86_64",
                "comparison_workload": "p512_tg128",
            })
            all_green[mid] = rec
        report = CO.build_status_report(
            all_green,
            retirement_gate_results={
                **{k: True for k in CO.RETIREMENT_GATE_CHECKS},
                "files_scanned": {"hygiene": 40, "retired": 20, "urls": 25, "installed_tree": 80},
                "retirement_mode": "retain-out-of-scope",
                "retired_models_checked": list(CO.CUTOVER_ORDER),
                "url_scope": "core",
                "release_evidence_mode": True,
                "distribution_approved": True,
                "release_version": "2.0.0",
                "stage_id": "2.0.0:linux-x86_64",
                "staged_index_sha256": "e" * 64,
            },
        )
        rel_rec = {
            "commit": "00e3181a4175bec3e1808007d4d2e1d607032d59",
            "version": "2.0.0",
            "stage_id": "2.0.0:linux-x86_64",
            "inventory_sha256": inv_sha,
            "binary_sha256": "a" * 64,
            "platform": "linux-x86_64",
            "weight_sha256_by_model": wmap,
            "allowed_variants_by_model": {mid: [f"{mid}-default"] for mid in CO.CUTOVER_ORDER},
            "workload": "p512_tg128",
            "release_inventory": rel_inv,
            "trusted_comparison_baselines": {
                "v1.2.43": {"binary_sha256": "c" * 64},
            },
        }
        stage_truth2 = {
            "stage_id": "2.0.0:linux-x86_64",
            "version": "2.0.0",
            "platform": "linux-x86_64",
            "staged_index_sha256": "e" * 64,
            "core_archive_sha256": "9" * 64,
            "binary_sha256": "a" * 64,
            "release_inventory": rel_inv,
            "inventory_sha256": inv_sha,
            "shipped_packs": ["cuda13"],
        }
        from unittest import mock as _mock
        with _mock.patch.object(CO, "derive_stage_release_inventory", return_value=stage_truth2):
            self.assertEqual(
                CO.validate_cutover_json(
                    report,
                    require_all_ready=True,
                    proposed_release=rel_rec,
                    staged_release_dir=Path("/tmp/maya-h34-stage2"),
                ),
                [],
            )
        no_sv = dict(report)
        no_sv.pop("schema_version")
        self.assertTrue(any("schema_version" in e for e in CO.validate_cutover_json(no_sv, require_all_ready=True, proposed_release=rel_rec)))
        self.assertTrue(any("--release-record" in e for e in CO.validate_cutover_json(report, require_all_ready=True, proposed_release={})))
        bad_cmp = json.loads(json.dumps(report))
        del bad_cmp["evidence"]["qwen4moe"]["comparison_weight_sha256"]
        self.assertTrue(any("comparison_weight_sha256" in e for e in CO.validate_cutover_json(bad_cmp, require_all_ready=True, proposed_release=rel_rec)))


class CutoverDocValidatorAndReleaseCheckTests(unittest.TestCase):
    def test_anchored_engine_spdx_header_enforced_on_both_docs(self) -> None:
        parity_text = (ROOT / "docs" / "maya-core" / "CUTOVER_PARITY_RECORDS.md").read_text(encoding="utf-8")
        retire_text = (ROOT / "docs" / "maya-core" / "LEGACY_RETIREMENT_CHECKLIST.md").read_text(encoding="utf-8")

        # 1. MIT-only substitution must FAIL on both validators with Apache-2.0 error.
        mit_parity = parity_text.replace("Apache-2.0", "MIT")
        mit_retire = retire_text.replace("Apache-2.0", "MIT")
        p_errs = CO.validate_parity_records_markdown(mit_parity)
        r_errs = CO.validate_retirement_checklist_markdown(mit_retire)
        self.assertTrue(any("Apache-2.0" in e for e in p_errs), p_errs)
        self.assertTrue(any("Apache-2.0" in e for e in r_errs), r_errs)

        # 2. Body-only marker (outside leading header comments) must FAIL on both validators.
        body_only_parity = "\n".join(
            ln for ln in parity_text.splitlines() if "SPDX-License-Identifier:" not in ln
        ) + "\n\nNote: SPDX-License-Identifier: Apache-2.0\n"
        body_only_retire = "\n".join(
            ln for ln in retire_text.splitlines() if "SPDX-License-Identifier:" not in ln
        ) + "\n\nNote: SPDX-License-Identifier: Apache-2.0\n"
        bp_errs = CO.validate_parity_records_markdown(body_only_parity)
        br_errs = CO.validate_retirement_checklist_markdown(body_only_retire)
        self.assertTrue(any("body-only" in e for e in bp_errs), bp_errs)
        self.assertTrue(any("body-only" in e for e in br_errs), br_errs)

        # 3. Missing SPDX marker entirely must FAIL with missing Apache-2.0 error.
        missing_parity = "\n".join(ln for ln in parity_text.splitlines() if "SPDX-License-Identifier:" not in ln)
        missing_retire = "\n".join(ln for ln in retire_text.splitlines() if "SPDX-License-Identifier:" not in ln)
        mp_errs = CO.validate_parity_records_markdown(missing_parity)
        mr_errs = CO.validate_retirement_checklist_markdown(missing_retire)
        self.assertTrue(any("missing SPDX-License-Identifier: Apache-2.0 header" in e for e in mp_errs), mp_errs)
        self.assertTrue(any("missing SPDX-License-Identifier: Apache-2.0 header" in e for e in mr_errs), mr_errs)

        # 4. Missing Spec header or em/en dash in CUTOVER_PARITY_RECORDS.md must FAIL.
        no_spec = "\n".join(ln for ln in parity_text.splitlines() if "Spec: docs/maya-core/spec/" not in ln)
        self.assertTrue(any("Spec:" in e for e in CO.validate_parity_records_markdown(no_spec)))
        with_em = parity_text + "\nBad dash \u2014 here.\n"
        self.assertTrue(any("em/en dashes" in e for e in CO.validate_parity_records_markdown(with_em)))

    def test_strict_bool_enforcement_rejects_truthy_strings_and_ints(self) -> None:
        bad_inv = {inv: True for inv in CO.EXACT_SUITE_INVARIANTS}
        bad_inv["whole_eq_parts"] = "false"
        ev = CO.evaluate_model_cutover("qwen4moe", _make_passing_gates(exact_invariants=bad_inv))
        self.assertFalse(ev.ready)
        self.assertFalse(ev.gate_statuses["exact_suite"])

        bad_g = {g: True for g in CO.CONTRACT_GATES}
        bad_g["G1"] = 1
        ev2 = CO.evaluate_model_cutover("qwen4moe", _make_passing_gates(contract_gates=bad_g))
        self.assertFalse(ev2.ready)
        self.assertFalse(ev2.gate_statuses["contract_gates"])

        bad_x = {c: True for c in CO.CROSS_PLATFORM_CHECKS}
        bad_x["version_consistency"] = "true"
        ev3 = CO.evaluate_model_cutover("qwen4moe", _make_passing_gates(cross_platform_checks=bad_x))
        self.assertFalse(ev3.ready)
        self.assertFalse(ev3.gate_statuses["cross_platform"])

    def _make_release_bound_evidence(
        self,
        *,
        commit: str = "6f038a7f5c2016c90f5318be0546bd90148f177e",
        binary_sha: str = "a" * 64,
        platform: str = "linux-x86_64",
        measured_at: str | None = None,
        use_comparison_only: bool = False,
    ) -> tuple[dict, dict, dict]:
        ts = measured_at or _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        wmap = {mid: f"{idx:064x}" for idx, mid in enumerate(CO.CUTOVER_ORDER, 1)}
        mmap = {mid: f"{(idx + 20):064x}" for idx, mid in enumerate(CO.CUTOVER_ORDER, 1)}
        rel_inv = {
            "app": "d" * 64,
            "packs": {"cuda13": "e" * 64},
            "modules": mmap,
        }
        inv_sha = CO.canonical_inventory_sha256(rel_inv)
        stage_id = f"2.0.0:{platform}"
        results = {}
        for mid in CO.CUTOVER_ORDER:
            rec = _make_passing_gates(
                hw_ceiling_pct=70.0 if use_comparison_only else 85.0,
                core_tok_s=130.0 if use_comparison_only else 120.0,
                baseline_tok_s=120.0 if use_comparison_only else 100.0,
                baseline_version="v1.2.45" if use_comparison_only else "v1.2.43",
            ).to_dict()
            rec.update({
                "measured_at": ts,
                "commit": commit,
                "stage_id": stage_id,
                "inventory_sha256": inv_sha,
                "binary_sha256": binary_sha,
                "weight_sha256": wmap[mid],
                "module_sha256": mmap[mid],
                "app_sha256": "d" * 64,
                "pack_id": "cuda13",
                "pack_sha256": "e" * 64,
                "variant": f"{mid}-default",
                "platform": platform,
                "workload": "p512+tg128",
                "comparison_build": "v1.2.45" if use_comparison_only else "v1.2.43",
                "comparison_binary_sha256": "b" * 64,
                "comparison_weight_sha256": wmap[mid],
                "comparison_variant": f"{mid}-default",
                "comparison_platform": platform,
                "comparison_workload": "p512+tg128",
            })
            results[mid] = rec
        report = CO.build_status_report(
            results,
            retirement_mode="full-1a",
            include_evidence=True,
            retirement_gate_results={
                **{k: True for k in CO.RETIREMENT_GATE_CHECKS},
                "files_scanned": {"hygiene": 40, "retired": 20, "urls": 25, "installed_tree": 80},
                "retirement_mode": "full-1a",
                "retired_models_checked": list(CO.CUTOVER_ORDER),
                "url_scope": "all",
                "release_evidence_mode": True,
                "distribution_approved": True,
                "release_version": "2.0.0",
                "stage_id": stage_id,
                "staged_index_sha256": "e" * 64,
            },
        )
        release_rec = {
            "commit": commit,
            "version": "2.0.0",
            "stage_id": stage_id,
            "inventory_sha256": inv_sha,
            "binary_sha256": binary_sha,
            "platform": platform,
            "weight_sha256_by_model": wmap,
            "allowed_variants_by_model": {mid: [f"{mid}-default"] for mid in CO.CUTOVER_ORDER},
            "workload": "p512+tg128",
            "release_inventory": rel_inv,
            "trusted_comparison_baselines": {
                "v1.2.43": {"binary_sha256": "b" * 64},
                "v1.2.45": {"binary_sha256": "b" * 64},
            },
        }
        stage_truth = {
            "stage_id": stage_id,
            "version": "2.0.0",
            "platform": platform,
            "staged_index_sha256": "e" * 64,
            "core_archive_sha256": "9" * 64,
            "binary_sha256": binary_sha,
            "release_inventory": rel_inv,
            "inventory_sha256": inv_sha,
            "shipped_packs": ["cuda13"],
        }
        return report, release_rec, stage_truth

    def test_release_check_binds_candidate_freshness_and_comparison_provenance(self) -> None:
        from unittest import mock as _mock
        report, rel, st = self._make_release_bound_evidence()
        with _mock.patch.object(CO, "derive_stage_release_inventory", return_value=st):
            self.assertEqual(
                CO.validate_cutover_json(
                    report,
                    require_all_ready=True,
                    require_evidence=True,
                    require_release_record=True,
                    proposed_release=rel,
                    staged_release_dir=Path("/tmp/maya-h34-t11"),
                    expected_retirement_mode="full-1a",
                ),
                [],
            )

        # Missing schema_version fails closed.
        no_schema = dict(report)
        no_schema.pop("schema_version")
        self.assertTrue(CO.validate_cutover_json(no_schema))

        # Summary-only payload without evidence fails closed.
        summary_only = dict(report)
        summary_only.pop("evidence")
        self.assertTrue(
            CO.validate_cutover_json(
                summary_only, require_all_ready=True, require_evidence=True, require_release_record=True, proposed_release=rel
            )
        )

        # Missing or empty proposed_release fails closed on release check.
        self.assertTrue(
            CO.validate_cutover_json(report, require_all_ready=True, require_evidence=True, require_release_record=True, proposed_release=None)
        )
        self.assertTrue(
            CO.validate_cutover_json(report, require_all_ready=True, require_evidence=True, require_release_record=True, proposed_release={})
        )

        # Mismatched candidate commit or binary digest fails closed.
        bad_rel = dict(rel, commit="deadbeef1234567890abcdef1234567890abcdef")
        errs_commit = CO.validate_cutover_json(
            report, require_all_ready=True, require_evidence=True, require_release_record=True, proposed_release=bad_rel
        )
        self.assertTrue(any("commit" in e for e in errs_commit), errs_commit)

        # Stale (>30 days) and future (>5 minutes) timestamps fail closed.
        old_ts = (_dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(days=31)).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        stale_rep, stale_rel, _ = self._make_release_bound_evidence(measured_at=old_ts)
        errs_stale = CO.validate_cutover_json(
            stale_rep, require_all_ready=True, require_evidence=True, require_release_record=True, proposed_release=stale_rel
        )
        self.assertTrue(any("older than 30 days" in e or "stale" in e.lower() for e in errs_stale), errs_stale)

        fut_ts = (_dt.datetime.now(_dt.timezone.utc) + _dt.timedelta(minutes=15)).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        fut_rep, fut_rel, _ = self._make_release_bound_evidence(measured_at=fut_ts)
        errs_fut = CO.validate_cutover_json(
            fut_rep, require_all_ready=True, require_evidence=True, require_release_record=True, proposed_release=fut_rel
        )
        self.assertTrue(any("future" in e.lower() for e in errs_fut), errs_fut)

        # Comparison-based throughput passes with matched weights and fails when comparison_weight_sha256 mismatches.
        comp_rep, comp_rel, comp_st = self._make_release_bound_evidence(use_comparison_only=True)
        with _mock.patch.object(CO, "derive_stage_release_inventory", return_value=comp_st):
            self.assertEqual(
                CO.validate_cutover_json(
                    comp_rep,
                    require_all_ready=True,
                    require_evidence=True,
                    require_release_record=True,
                    proposed_release=comp_rel,
                    staged_release_dir=Path("/tmp/maya-h34-t11-cmp"),
                    expected_retirement_mode="full-1a",
                ),
                [],
            )
        comp_rep["evidence"]["hy4"]["comparison_weight_sha256"] = "f" * 64
        errs_cw = CO.validate_cutover_json(
            comp_rep, require_all_ready=True, require_evidence=True, require_release_record=True, proposed_release=comp_rel
        )
        self.assertTrue(any("comparison_weight_sha256" in e for e in errs_cw), errs_cw)

    def test_cli_combined_validate_docs_and_release_check_fails_if_docs_fail(self) -> None:
        from unittest import mock as _mock
        report, rel, st = self._make_release_bound_evidence()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ev_path = root / "evidence.json"
            rel_path = root / "release.json"
            stage_path = root / "stage"
            stage_path.mkdir()
            ev_path.write_text(json.dumps(report), encoding="utf-8")
            rel_path.write_text(json.dumps(rel), encoding="utf-8")

            with _mock.patch.object(CO, "derive_stage_release_inventory", return_value=st):
                # Passing docs (real ROOT) + passing evidence -> exit 0, passed=true.
                out_ok = io.StringIO()
                with redirect_stdout(out_ok):
                    rc_ok = CO.main([
                        "--validate-docs", "--release-check", "--json",
                        "--root", str(ROOT),
                        "--retirement-mode", "full-1a",
                        "--evidence-json", str(ev_path),
                        "--release-record", str(rel_path),
                        "--staged-release-dir", str(stage_path),
                    ])
                self.assertEqual(rc_ok, 0, out_ok.getvalue())
                self.assertTrue(json.loads(out_ok.getvalue())["passed"])

                # Failing docs (empty temp root missing docs/) + passing evidence -> exit 1, passed=false!
                out_fail = io.StringIO()
                with redirect_stdout(out_fail):
                    rc_fail = CO.main([
                        "--validate-docs", "--release-check", "--json",
                        "--root", str(root),
                        "--retirement-mode", "full-1a",
                        "--evidence-json", str(ev_path),
                        "--release-record", str(rel_path),
                        "--staged-release-dir", str(stage_path),
                    ])
                self.assertEqual(rc_fail, 1)
                payload = json.loads(out_fail.getvalue())
                self.assertFalse(payload["passed"])
                self.assertTrue(payload["doc_errors"])

            # Duplicate JSON key in evidence file must be rejected.
            dup_path = root / "dup.json"
            dup_path.write_text('{"schema": 1, "schema": 1}', encoding="utf-8")
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                rc_dup = CO.main(["--release-check", "--evidence-json", str(dup_path), "--release-record", str(rel_path)])
            self.assertEqual(rc_dup, 1)
            self.assertIn("duplicate JSON key", err_buf.getvalue())

    def test_full_1a_retirement_mode_has_no_live_legacy_fallback(self) -> None:
        plan = CO.get_retirement_plan("full-1a")
        self.assertEqual(len(plan["target_src_dirs"]), 16)
        self.assertIn("include/maya", plan["target_extra_dirs"])
        self.assertIn("serve", plan["target_extra_dirs"])
        self.assertFalse(plan["requires_live_legacy_binary"])
        self.assertTrue(plan["uses_archived_comparison_record"])

        pol = CO.CutoverPolicy(enforce_stage_order=False, retirement_mode="full-1a")
        passing = _make_passing_gates(hw_ceiling_pct=70.0, core_tok_s=140.0, baseline_tok_s=130.0, baseline_version="v1.2.45")

        sel_ok = pol.select_engine("hy4", "auto", core_binary_available=True, gate_results=passing)
        self.assertEqual(sel_ok.engine, "core")

        sel_leg = pol.select_engine("hy4", "legacy", core_binary_available=True, gate_results=passing)
        self.assertEqual(sel_leg.engine, "unsupported")
        self.assertIn("v1.2.45", sel_leg.reason)

        sel_oos = pol.select_engine("mm3", "auto", core_binary_available=True, gate_results=passing)
        self.assertEqual(sel_oos.engine, "unsupported")
        self.assertIn("v1.2.45", sel_oos.reason)

        sel_nobin = pol.select_engine("hy4", "auto", core_binary_available=False, gate_results=passing)
        self.assertEqual(sel_nobin.engine, "blocked")
        self.assertFalse(sel_nobin.fallback)


if __name__ == "__main__":
    unittest.main()
