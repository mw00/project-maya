# Spec: docs/maya-core/spec/test-runner.md
# SPDX-License-Identifier: Apache-2.0
# Project Maya - Maya-Core
#
# Unit tests for H41b maya_app/serve/engine_process.py additions:
#   - GENI wire line formatting (single-slot and --parallel SLOT/rid)
#   - Bounded MMI1 writer (<=1024 pics, <=16384/side, <=64M pixels)
#   - MAYA_VISION_GPU environment forwarding in EngineProcess

from __future__ import annotations

import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from maya_app.serve.engine_process import (
    EngineProcess,
    GenerationRequest,
    MMI1_MAX_PICTURES,
    MMI1_MAX_SIDE,
    format_gen_line,
    write_mmi1_file,
)


class TestH41bEngineProcessVision(unittest.TestCase):
    def test_format_geni_line(self) -> None:
        req = GenerationRequest(
            prompt_ids=[1, 2, 3, 4],
            max_new=32,
            temperature=0.0,
            pictures_path="/tmp/pic_01.mmi1",
        )
        line = format_gen_line(req)
        self.assertTrue(line.startswith("GENI 32 "))
        self.assertTrue(line.endswith(" /tmp/pic_01.mmi1 1,2,3,4"))

        par_line = format_gen_line(req, rid=7, slot_id=2, emit_slot_prefix=True)
        self.assertTrue(par_line.startswith("SLOT 2 GENI 32 rid=7 "))
        self.assertTrue(par_line.endswith(" /tmp/pic_01.mmi1 1,2,3,4"))

        bad_req = GenerationRequest(
            prompt_ids=[1, 2],
            max_new=8,
            pictures_path="/tmp/bad path.mmi1",
        )
        with self.assertRaises(ValueError):
            format_gen_line(bad_req)

    def test_write_mmi1_file_and_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.mmi1"
            rgb = bytes(range(12))
            write_mmi1_file([(5, 2, 2, rgb)], p)
            raw = p.read_bytes()
            self.assertEqual(raw[:4], b"MMI1")
            self.assertEqual(struct.unpack("<i", raw[4:8])[0], 1)
            start, w, h = struct.unpack("<qii", raw[8:24])
            self.assertEqual((start, w, h), (5, 2, 2))
            self.assertEqual(raw[24:], rgb)

            with self.assertRaises(ValueError):
                write_mmi1_file([(0, MMI1_MAX_SIDE + 1, 1, b"")], p)
            with self.assertRaises(ValueError):
                write_mmi1_file([(0, 9000, 9000, b"")], p)
            with self.assertRaises(ValueError):
                write_mmi1_file([(0, 1, 1, b"\x00\x00\x00")] * (MMI1_MAX_PICTURES + 1), p)

    def test_maya_vision_gpu_propagation(self) -> None:
        script = (
            "import os, sys\n"
            "vg = os.environ.get('MAYA_VISION_GPU', 'UNSET')\n"
            "print(f'INFO engine=test vision_gpu={vg}', flush=True)\n"
            "print('READY 1024 stop pause', flush=True)\n"
            "for line in sys.stdin:\n"
            "    if line.strip() == 'QUIT':\n"
            "        break\n"
        )
        with EngineProcess(
            [sys.executable, "-c", script],
            auto_serve_flag=False,
            vision_gpu="cpu",
        ) as ep:
            self.assertEqual(ep.info.get("vision_gpu"), "cpu")

        prev = os.environ.get("MAYA_VISION_GPU")
        try:
            os.environ["MAYA_VISION_GPU"] = "1"
            with EngineProcess(
                [sys.executable, "-c", script],
                auto_serve_flag=False,
            ) as ep:
                self.assertEqual(ep.info.get("vision_gpu"), 1)
        finally:
            if prev is None:
                os.environ.pop("MAYA_VISION_GPU", None)
            else:
                os.environ["MAYA_VISION_GPU"] = prev


if __name__ == "__main__":
    unittest.main()
