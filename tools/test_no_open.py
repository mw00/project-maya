"""MAYA_NO_OPEN suppresses --open in maya.py server_command() while keeping the web UI served."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import maya


class NoOpenTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "model.json"
        for name, effect in (
            ("ok", None), ("select_build_backend", None), ("refresh_engine", None),
            ("ds4_seed_profile", None), ("add_profile", None), ("rename_programs", None),
            ("speed_calibration", False), ("prefill_calibration", False),
            ("say", None),
        ):
            m = patch.object(maya, name, return_value=effect)
            m.start()
            self.addCleanup(m.stop)
        m = patch.object(maya.CDS, "has_drafter", return_value=True)
        m.start()
        self.addCleanup(m.stop)
        env = patch.dict(os.environ, {"DISPLAY": ":0"})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("MAYA_NO_OPEN", None)
        os.environ.pop("MAYA_WEB_UI", None)
        self.args = SimpleNamespace(parallel=None, port=None, host=None, api_key=None, gpus=None, gpu=None, yes=True)

    def write_cfg(self, extra=None):
        exe = self.root / "maya-ds4"
        exe.touch()
        pack = self.root / "pack"
        pack.mkdir(exist_ok=True)
        tok = self.root / "tokenizer"
        tok.mkdir(exist_ok=True)
        (tok / "vocab.json").write_text("{}", encoding="utf-8")
        cfg = {
            "exe": str(exe),
            "tokenizer": str(tok),
            "gpu": [0],
            "installer": {"family": "deepseek"},
            "args": ["--pack", str(pack)],
        }
        if extra:
            cfg.update(extra)
        self.path.write_text(json.dumps(cfg), encoding="utf-8")

    def test_default_keeps_open(self):
        self.write_cfg()
        cmd, _env, _info = maya.server_command(self.path, self.args)
        self.assertIn("--open", cmd)

    def test_env_suppresses_open(self):
        self.write_cfg()
        for val in ("1", "true", "TRUE", "yes", "on"):
            with self.subTest(val=val), patch.dict(os.environ, {"MAYA_NO_OPEN": val}):
                cmd, _env, _info = maya.server_command(self.path, self.args)
                self.assertNotIn("--open", cmd)

    def test_env_falsy_keeps_open(self):
        self.write_cfg()
        for val in ("0", "false", "no", "off", ""):
            with self.subTest(val=val), patch.dict(os.environ, {"MAYA_NO_OPEN": val}):
                cmd, _env, _info = maya.server_command(self.path, self.args)
                self.assertIn("--open", cmd)

    def test_config_env_and_top_level_key(self):
        self.write_cfg({"env": {"MAYA_NO_OPEN": "1"}})
        cmd, _env, _info = maya.server_command(self.path, self.args)
        self.assertNotIn("--open", cmd)

        self.write_cfg({"MAYA_NO_OPEN": True})
        cmd, _env, _info = maya.server_command(self.path, self.args)
        self.assertNotIn("--open", cmd)

    def test_env_zero_overrides_config(self):
        self.write_cfg({"env": {"MAYA_NO_OPEN": "1"}})
        with patch.dict(os.environ, {"MAYA_NO_OPEN": "0"}):
            cmd, _env, _info = maya.server_command(self.path, self.args)
            self.assertIn("--open", cmd)


if __name__ == "__main__":
    unittest.main()
