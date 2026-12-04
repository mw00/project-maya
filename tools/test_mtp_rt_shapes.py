"""tools/test_mtp_rt_shapes.py - tools/mtp_rt.py takes the draft layer's sizes from its tensors (Strata v0.2.26).

A tiny fake checkpoint (hidden 128, expert width 64, 4 experts) goes through tools/mtp_pack.py (Q8_0 and Q2_0
experts) and tools/mtp_rt.py; the runtime files describe and hold that shape.  Qwen4-35B-A3B's head is 2048 / 512 /
256, Flash-Next's 2560 / 640 / 512.  No GPU, no download.

    python -m unittest tools.test_mtp_rt_shapes
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import add_gguf_py  # noqa: E402
try:                            # (the tools load llama.cpp's gguf-py: no tree, nothing here can run)
    add_gguf_py()
except SystemExit as e:
    raise unittest.SkipTest(str(e))
import mtp_pack  # noqa: E402
import mtp_rt  # noqa: E402

H, FF, NE = 128, 64, 4


def fake_fetch(d: Path) -> None:
    """What tools/mtp_fetch.py fetch writes: one raw BF16 file per tensor and mtp-manifest.json."""
    rng = np.random.default_rng(7)
    tensors = {
        "mtp.layers.0.mlp.experts.gate_up_proj": [NE, 2 * FF, H],
        "mtp.layers.0.mlp.experts.down_proj": [NE, H, FF],
        "mtp.layers.0.self_attn.q_proj.weight": [2 * H, H],
        "mtp.layers.0.mlp.gate.weight": [NE, H],
        "mtp.pre_fc_norm_embedding.weight": [H],
    }
    (d / "tensors").mkdir()
    manifest = []
    for name, shape in tensors.items():
        f32 = (rng.standard_normal(int(np.prod(shape))) * 0.05).astype(np.float32)
        bf16 = (f32.view(np.uint32) >> 16).astype("<u2").tobytes()
        rel = f"tensors/{name}.bin"
        (d / rel).write_bytes(bf16)
        manifest.append({"name": name, "dtype": "BF16", "shape": shape, "file": rel, "bytes": len(bf16),
                         "sha256": hashlib.sha256(bf16).hexdigest()})
    (d / "mtp-manifest.json").write_text(json.dumps(manifest))


def run(tool, *args: str) -> None:
    # (mtp_rt sets its sizes for the file it reads: Flash-Next's stay for the next user of blob_of)
    with patch.object(sys, "argv", [tool.__file__, *args]), contextlib.redirect_stdout(io.StringIO()), \
            patch.multiple(mtp_rt, H=mtp_rt.H, FF=mtp_rt.FF, NE=mtp_rt.NE, BLOB=mtp_rt.BLOB):
        assert tool.main() == 0


class MtpRtShapes(unittest.TestCase):
    def pack_and_rt(self, experts: str, d: Path) -> Path:
        gguf = d / f"mtp-{experts}.gguf"
        rt = d / f"rt-{experts}"
        run(mtp_pack, "--src", str(d), "--experts", experts, "--out", str(gguf))
        run(mtp_rt, "--gguf", str(gguf), "--out", str(rt))
        return rt

    def test_native_q8_0_experts_take_the_files_shape(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            fake_fetch(d)
            rt = self.pack_and_rt("q8_0", d)
            meta = dict(line.split(" ", 1) for line in (rt / "experts.txt").read_text().splitlines())
            self.assertEqual((meta["format"], meta["gu_type"], meta["d_type"]), ("native", "8", "8"))
            self.assertEqual((meta["n_expert"], meta["n_embd"], meta["n_ff"]), (str(NE), str(H), str(FF)))
            blob = 2 * FF * (H // 32 * 34) + H * (FF // 32 * 34)      # [gate | up | down] rows, Q8_0 blocks
            self.assertEqual(int(meta["blob_bytes"]), blob)
            self.assertEqual((rt / "experts.bin").stat().st_size, NE * blob)
            self.assertIn("q_proj.weight", (rt / "dense.txt").read_text())

    def test_q2_0_experts_take_the_files_shape(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            fake_fetch(d)
            (d / "rt-q2_0").mkdir()
            (d / "rt-q2_0" / "experts.txt").write_text("format native\n")   # (a native runtime made there before)
            rt = self.pack_and_rt("q2_0", d)
            self.assertFalse((rt / "experts.txt").exists())          # (the S2 layout carries no experts.txt)
            self.assertEqual((rt / "experts.bin").stat().st_size, NE * 3 * (H * FF * 18 // 64))


if __name__ == "__main__":
    unittest.main()
