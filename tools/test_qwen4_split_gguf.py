"""tools/test_qwen4_split_gguf.py - the 40-block trunk view of a qwen4exp file (tools/qwen4_split_gguf.py).

    python -m unittest tools.test_qwen4_split_gguf

A tiny synthetic file carries the three merged tensors, an ordinary one, an in-file MTP block (blk.2 with
block_count 3 / nextn_predict_layers 1) and a PLE table.  The test checks the output's metadata (trunk
block_count, no nextn, the per-layer arrays cut to the trunk, no split.*) and that each merged tensor became the
canonical pair with the source rows, byte for byte - the parts are slices, never a re-quantization.
"""
from __future__ import annotations

import contextlib
import gc
import io
import sys
import tempfile
import unittest
from pathlib import Path
import importlib
import re

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def gguf_module():
    """The legacy GGUF module, found by what it defines: import_gguf."""
    found = [p.stem for p in sorted(HERE.glob("*.py")) if not p.name.startswith("test_")
             and re.search(r"^def import_gguf\(", p.read_text(encoding="utf-8"), re.M)]
    if len(found) != 1:
        raise RuntimeError(f"tools/: {len(found)} modules define import_gguf, not one")
    return importlib.import_module(found[0])


gguf = gguf_module().import_gguf()
import qwen4_split_gguf as SPLIT  # noqa: E402

# The synthetic geometry: state 2 x group 2 -> 4 qk values, value 8 -> qkv 16, gate 8; hc 2, low rank 4.
N, STATE, GROUP, INNER, HC, LR = 16, 2, 2, 8, 2, 4
QKV, GATE, BETA = 2 * STATE * GROUP + INNER, INNER, INNER // STATE
META = {
    "qwen4exp.block_count": 3,              # 2 trunk + the MTP block
    "qwen4exp.nextn_predict_layers": 1,
    "qwen4exp.embedding_length": N,
    "qwen4exp.ssm.state_size": STATE,
    "qwen4exp.ssm.group_count": GROUP,
    "qwen4exp.ssm.inner_size": INNER,
    "qwen4exp.hyper_connection.count": HC,
    "qwen4exp.hyper_connection.low_rank": LR,
}


def write_fixture(path: Path) -> dict[str, np.ndarray]:
    w = gguf.GGUFWriter(str(path), arch="qwen4exp")
    for key, val in META.items():
        w.add_key_value(key, val, gguf.GGUFValueType.UINT32)
    # one entry per BLOCK (trunk + tail), as the published file lists them
    w.add_key_value("qwen4exp.attention.compress_ratios", [0, 4, 4], gguf.GGUFValueType.ARRAY,
                    gguf.GGUFValueType.UINT32)
    w.add_key_value("qwen4exp.attention.recurrent_layers", [1, 0, 1], gguf.GGUFValueType.ARRAY,
                    gguf.GGUFValueType.UINT32)
    w.add_key_value("split.count", 2, gguf.GGUFValueType.UINT32)
    w.add_key_value("split.no", 0, gguf.GGUFValueType.UINT32)
    w.add_key_value("split.tensors.count", 5, gguf.GGUFValueType.UINT32)
    # numpy rows are the GGUF ne1 (output) rows; dim 0 (ne0) is the contiguous row width
    vals = {
        "blk.0.attn_qkv_gate.weight": np.arange(N * (QKV + GATE), dtype=np.float32).reshape(QKV + GATE, N),
        "blk.0.ssm_beta_alpha.weight": np.arange(N * 2 * BETA, dtype=np.float32).reshape(2 * BETA, N),
        "blk.0.hc_attn_down_inject.weight": np.arange(N * (LR + HC), dtype=np.float32).reshape(LR + HC, N),
        "blk.0.plain.weight": np.arange(N * 3, dtype=np.float32).reshape(3, N),
        "blk.2.mtp.weight": np.arange(N * 2, dtype=np.float32).reshape(2, N),
        "per_layer_token_embd.weight": np.arange(4 * 2, dtype=np.float32).reshape(2, 4),
    }
    for name, arr in vals.items():
        w.add_tensor(name, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return vals


class TrunkView(unittest.TestCase):
    def test_trunk_metadata_and_splits(self):
        # ignore_cleanup_errors: Windows keeps a memory-mapped file open (WinError 32); the maps are dropped below
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            src, out = Path(td) / "model-00001-of-00002.gguf", Path(td) / "trunk.gguf"
            vals = write_fixture(src)
            argv = sys.argv
            sys.argv = ["qwen4_split_gguf.py", "--gguf", str(src), "--out", str(out)]
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(SPLIT.main(), 0)
            finally:
                sys.argv = argv

            r = gguf.GGUFReader(str(out))
            meta = {k: f.contents() for k, f in r.fields.items()}
            self.assertEqual(meta["qwen4exp.block_count"], 2)          # 3 - nextn 1
            self.assertNotIn("qwen4exp.nextn_predict_layers", meta)
            self.assertEqual(list(meta["qwen4exp.attention.compress_ratios"]), [0, 4])
            self.assertEqual(list(meta["qwen4exp.attention.recurrent_layers"]), [1, 0])
            for key in ("split.count", "split.no", "split.tensors.count"):
                self.assertNotIn(key, meta)

            t = {x.name: x for x in r.tensors}
            self.assertNotIn("blk.0.attn_qkv_gate.weight", t)
            self.assertNotIn("blk.2.mtp.weight", t)
            self.assertNotIn("per_layer_token_embd.weight", t)
            self.assertEqual(list(t["blk.0.attn_qkv.weight"].shape), [N, QKV])
            self.assertEqual(list(t["blk.0.attn_gate.weight"].shape), [N, GATE])
            self.assertEqual(list(t["blk.0.ssm_beta.weight"].shape), [N, BETA])
            self.assertEqual(list(t["blk.0.ssm_alpha.weight"].shape), [N, BETA])
            self.assertEqual(list(t["blk.0.hc_attn_down.weight"].shape), [N, LR])
            self.assertEqual(list(t["blk.0.hc_attn_inject.weight"].shape), [N, HC])
            self.assertEqual(list(t["blk.0.plain.weight"].shape), [N, 3])

            # the rows are the source rows, in order (qkv rows then gate rows, beta then alpha, down then inject)
            qkv = vals["blk.0.attn_qkv_gate.weight"]
            np.testing.assert_array_equal(np.asarray(t["blk.0.attn_qkv.weight"].data), qkv[:QKV])
            np.testing.assert_array_equal(np.asarray(t["blk.0.attn_gate.weight"].data), qkv[QKV:])
            ba = vals["blk.0.ssm_beta_alpha.weight"]
            np.testing.assert_array_equal(np.asarray(t["blk.0.ssm_beta.weight"].data), ba[:BETA])
            np.testing.assert_array_equal(np.asarray(t["blk.0.ssm_alpha.weight"].data), ba[BETA:])
            hc = vals["blk.0.hc_attn_down_inject.weight"]
            np.testing.assert_array_equal(np.asarray(t["blk.0.hc_attn_down.weight"].data), hc[:LR])
            np.testing.assert_array_equal(np.asarray(t["blk.0.hc_attn_inject.weight"].data), hc[LR:])
            # every reader and view of the files dropped before the temp folder is removed (Windows)
            del t, r
            gc.collect()


if __name__ == "__main__":
    unittest.main()
