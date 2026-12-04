import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from test_iq_pack import Q, quants, write_gguf
from gguf_reader import GGUFFile
import mtp_from_gguf


class DraftPackTests(unittest.TestCase):
    def test_builds_mtp_from_its_own_geometry_and_fused_tensors(self):
        self.check_mtp_pack()

    def test_builds_mtp_with_a_singleton_shared_gate_row(self):
        self.check_mtp_pack(shared_gate_shape=(1, 64))

    def test_rejects_malformed_shared_gate_shapes(self):
        for shape in ((64, 1), (2, 64), (1, 1, 64), (1, 63)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, r"blk\.40\.ffn_gate_inp_shexp\.weight: shape"):
                self.check_mtp_pack(shared_gate_shape=shape)

    def test_still_rejects_a_singleton_row_for_other_vectors(self):
        with self.assertRaisesRegex(ValueError, r"blk\.40\.attn_q_norm\.weight: shape"):
            self.check_mtp_pack(q_norm_shape=(1, 32))

    def check_mtp_pack(self, shared_gate_shape=(64,), q_norm_shape=(32,)):
        rng = np.random.default_rng(42)
        h, ff, ne, hc, lr = 64, 32, 4, 2, 32
        meta = {"block_count": 41, "nextn_predict_layers": 1, "embedding_length": h,
                "expert_feed_forward_length": ff, "expert_shared_feed_forward_length": ff,
                "expert_count": ne, "expert_used_count": 2, "hyper_connection.count": hc,
                "hyper_connection.low_rank": lr, "attention.head_count": 2, "attention.head_count_kv": 1,
                "attention.key_length": 32}
        tensors = {}
        def add(name, kind, *shape):
            tensors[name] = (rng.standard_normal(shape, dtype=np.float32), kind)
        for role in ("gate", "up", "down"):
            shape = (h, ff) if role == "down" else (ff, h)
            add(f"ffn_{role}_exps", Q.Q8_0, ne, *shape)
            add(f"ffn_{role}_shexp", Q.Q8_0, *shape)
        add("ffn_gate_inp", Q.F32, ne, h)
        add("ffn_gate_inp_shexp", Q.F32, *shared_gate_shape)
        for suffix, rows, cols in [("attn_q", 128, h), ("attn_k", 32, h), ("attn_v", 32, h),
                                   ("attn_output", h, 64), ("nextn.eh_proj", h, 2*h)]:
            add(suffix, Q.Q8_0, rows, cols)
        add("attn_q_norm", Q.F32, *q_norm_shape)
        add("attn_k_norm", Q.F32, 32)
        for stem in ("hc_attn", "hc_ffn"):
            add(stem + "_down_inject", Q.Q8_0, lr + hc, hc*h)
            add(stem + "_up", Q.BF16, hc*h, lr)
            add(stem + "_norm", Q.F32, hc*h)
        add("nextn.hc_head_norm", Q.F32, hc*h)
        add("nextn.hc_head_down", Q.Q8_0, lr, hc*h)
        add("nextn.hc_head_up", Q.Q8_0, hc*h, lr)
        add("nextn.enorm", Q.F32, h)
        add("nextn.hnorm", Q.F32, hc*h)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            src, out = Path(tmp) / "model.gguf", Path(tmp) / "mtp"
            write_gguf(src, [(f"blk.40.{name}.weight", x, q) for name, (x, q) in tensors.items()], meta)
            with patch.object(sys, "argv", ["mtp_from_gguf.py", "--gguf", str(src), "--out", str(out)]):
                self.assertEqual(mtp_from_gguf.main(), 0)
            geometry = GGUFFile(out / "geometry.gguf").metadata
            for key, value in meta.items():
                self.assertEqual(geometry["qwen4exp." + key], value)
            self.assertEqual(geometry["maya.mtp.expert_layout"], "q8_0")
            experts = [quants.quantize(*tensors[f"ffn_{role}_exps"]) for role in ("gate", "up", "down")]
            self.assertEqual((out / "experts.bin").read_bytes(),
                             b"".join(w[e].tobytes() for e in range(ne) for w in experts))
            blob = (out / "dense.bin").read_bytes()
            dense = {}
            for line in (out / "dense.txt").read_text().splitlines():
                name, kind, rows, cols, off, size = line.split()
                off, size = int(off), int(size)
                self.assertEqual(off % 256, 0)
                self.assertEqual(len(blob[off:off+size]), size)
                self.assertEqual(size, int(rows) * int(cols) * {"bf16": 2, "q8_0": 34/32, "f32": 4}[kind])
                dense[name] = blob[off:off+size]
                if name == "mlp.shared_expert_gate.weight":
                    self.assertEqual((kind, int(rows), int(cols)), ("bf16", 1, h))
            self.assertEqual(dense["mlp.shared_expert_gate.weight"],
                             quants.quantize(tensors["ffn_gate_inp_shexp"][0], Q.BF16).tobytes())
            merged = quants.dequantize(quants.quantize(*tensors["hc_attn_down_inject"]), Q.Q8_0)
            self.assertEqual(dense["attn_hyper_connection.block_inject_weight.weight"],
                             quants.quantize(merged[lr:], Q.BF16).tobytes())
            self.assertEqual(dense["attn_hyper_connection.input_mix_weight_up.weight"],
                             quants.quantize(*tensors["hc_attn_up"]).tobytes())
            self.assertEqual(dense["pre_fc_norm_hidden.weight"], tensors["nextn.hnorm"][0].tobytes())
            self.assertEqual(dense["fc_hidden.weight"],
                             quants.quantize(*tensors["nextn.eh_proj"])[:, h // 32 * 34:].tobytes())


if __name__ == "__main__":
    unittest.main()
