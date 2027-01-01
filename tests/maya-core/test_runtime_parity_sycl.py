# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""Unit tests for Intel Arc SYCL runtime environment construction in maya_app.runtime_parity."""

from __future__ import annotations

import unittest

from maya_app import runtime_parity


class TestBuildSyclEnv(unittest.TestCase):
    def test_single_arc_zero_sets_level_zero_0_and_cache_sysman(self) -> None:
        env = runtime_parity.build_sycl_env([0], base_env={}, is_wsl2=False)
        self.assertEqual(env["ONEAPI_DEVICE_SELECTOR"], "level_zero:0")
        self.assertEqual(env["SYCL_CACHE_PERSISTENT"], "1")
        self.assertEqual(env["ZES_ENABLE_SYSMAN"], "1")

    def test_multi_arc_contiguous_zero_based_preserves_csv(self) -> None:
        env = runtime_parity.build_sycl_env([0, 1], base_env={}, is_wsl2=False)
        self.assertEqual(env["ONEAPI_DEVICE_SELECTOR"], "level_zero:0,1")

    def test_duplicate_indices_are_deduplicated(self) -> None:
        env = runtime_parity.build_sycl_env([0, 0, 1, 1], base_env={}, is_wsl2=False)
        self.assertEqual(env["ONEAPI_DEVICE_SELECTOR"], "level_zero:0,1")

    def test_empty_or_nonzero_based_indices_use_level_zero_gpu(self) -> None:
        self.assertEqual(
            runtime_parity.build_sycl_env([], base_env={}, is_wsl2=False)["ONEAPI_DEVICE_SELECTOR"],
            "level_zero:gpu",
        )
        self.assertEqual(
            runtime_parity.build_sycl_env([1], base_env={}, is_wsl2=False)["ONEAPI_DEVICE_SELECTOR"],
            "level_zero:gpu",
        )
        self.assertEqual(
            runtime_parity.build_sycl_env([0, 2], base_env={}, is_wsl2=False)["ONEAPI_DEVICE_SELECTOR"],
            "level_zero:gpu",
        )

    def test_blank_selector_in_base_env_uses_default_explicit_preserved(self) -> None:
        env_blank = runtime_parity.build_sycl_env(
            [0], base_env={"ONEAPI_DEVICE_SELECTOR": "   "}, is_wsl2=False
        )
        self.assertEqual(env_blank["ONEAPI_DEVICE_SELECTOR"], "level_zero:0")

        env_explicit = runtime_parity.build_sycl_env(
            [1], base_env={"ONEAPI_DEVICE_SELECTOR": "level_zero:1"}, is_wsl2=False
        )
        self.assertEqual(env_explicit["ONEAPI_DEVICE_SELECTOR"], "level_zero:1")

    def test_wsl2_preserves_q4s_ctx_immediate_commandlists_contract(self) -> None:
        env_wsl = runtime_parity.build_sycl_env([0, 1], base_env={}, is_wsl2=True)
        self.assertEqual(env_wsl["ONEAPI_DEVICE_SELECTOR"], "level_zero:0,1")
        self.assertNotIn("UR_L0_USE_IMMEDIATE_COMMANDLISTS", env_wsl)

        env_wsl_override = runtime_parity.build_sycl_env(
            [0, 1],
            base_env={"UR_L0_USE_IMMEDIATE_COMMANDLISTS": "1"},
            is_wsl2=True,
        )
        self.assertEqual(env_wsl_override["UR_L0_USE_IMMEDIATE_COMMANDLISTS"], "1")

    def test_filters_non_sycl_secrets_and_rejects_invalid_indices(self) -> None:
        env = runtime_parity.build_sycl_env(
            [0],
            base_env={
                "OPENAI_API_KEY": "sk-secret-value",
                "HF_TOKEN": "hf_secret",
                "MAYA_TEST_FLAG": "1",
            },
            is_wsl2=False,
        )
        self.assertNotIn("OPENAI_API_KEY", env)
        self.assertNotIn("HF_TOKEN", env)
        self.assertEqual(env["MAYA_TEST_FLAG"], "1")

        with self.assertRaises(ValueError):
            runtime_parity.build_sycl_env([-1], base_env={}, is_wsl2=False)
        with self.assertRaises(ValueError):
            runtime_parity.build_sycl_env([True], base_env={}, is_wsl2=False)


if __name__ == "__main__":
    unittest.main()
