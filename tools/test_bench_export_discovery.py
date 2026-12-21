"""tools/test_bench_export_discovery.py - CI discovery shim for tests/test_bench_export.py."""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

_TESTS_FILE = Path(__file__).resolve().parents[1] / "tests" / "test_bench_export.py"
_MOD_NAME = "_maya_tests_bench_export_suite"

_mod = sys.modules.get(_MOD_NAME)
if _mod is None:
    _spec = importlib.util.spec_from_file_location(_MOD_NAME, _TESTS_FILE)
    if _spec is None or _spec.loader is None:
        raise ImportError(f"unable to load benchmark export test suite from {_TESTS_FILE}")
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules[_MOD_NAME] = _mod
    _spec.loader.exec_module(_mod)

for _attr_name in dir(_mod):
    _attr = getattr(_mod, _attr_name)
    if isinstance(_attr, type) and issubclass(_attr, unittest.TestCase) and _attr is not unittest.TestCase:
        globals()[_attr_name] = _attr

if __name__ == "__main__":
    unittest.main()
