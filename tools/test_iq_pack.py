"""Focused pack compatibility tests; run .venv/bin/python -m unittest discover -s tools -p test_iq_pack.py."""
import contextlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))   # runnable from the repo root too

from _paths import add_gguf_py
try:                            # (iq_pack itself loads llama.cpp's gguf-py: no tree, nothing here can run)
    add_gguf_py()
except SystemExit as e:
    raise unittest.SkipTest(str(e))
from gguf import GGUFWriter, GGMLQuantizationType as Q, quants
import iq_pack


def write_gguf(path, tensors, metadata=None, split=None):
    writer = GGUFWriter(path, "qwen4exp")
    if split is not None:
        number, count, tensor_count = split
        writer.add_uint16("split.no", number)
        writer.add_uint16("split.count", count)
        writer.add_uint32("split.tensors.count", tensor_count)
        if number:
            del writer.kv_data[0]["general.architecture"]
    for key, value in (metadata or {}).items():
        if not key.startswith("tokenizer."):
            key = "qwen4exp." + key
        if isinstance(value, list):
            writer.add_array(key, value)
        elif isinstance(value, float):
            writer.add_float32(key, value)
        else:
            writer.add_uint32(key, value)
    for name, values, kind in tensors:
        writer.add_tensor(name, quants.quantize(values, kind), raw_dtype=kind)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


NATIVE_GEOMETRY = {
    "embedding_length": 256, "block_count": 5, "nextn_predict_layers": 1,
    "hyper_connection.count": 2, "hyper_connection.low_rank": 32,
    "ssm.time_step_rank": 4, "ssm.state_size": 16, "ssm.group_count": 2, "ssm.inner_size": 64,
    "ssm.conv_kernel": 4, "full_attention_interval": 4, "attention.head_count": 4,
    "attention.head_count_kv": 2, "attention.key_length": 64, "attention.value_length": 64,
    "rope.dimension_count": 64, "attention.indexer.head_count": 2,
    "attention.indexer.key_length": 32, "attention.indexer.top_k": 16, "expert_count": 8,
    "expert_used_count": 2, "expert_feed_forward_length": 128, "expert_shared_feed_forward_length": 128,
    "rope.freq_base": 10000.0, "attention.layer_norm_rms_epsilon": 1e-5,
    "attention.compress_ratios": [0, 0, 0, 4, 4], "ple.layers": [1], "tokenizer.ggml.tokens": ["token"],
}


def bf16_split_fixture(root, *, merged_rows=192, mixed=False):
    first = root / "model-00001-of-00002.gguf"
    second = root / "model-00002-of-00002.gguf"
    values = np.arange(512 * 256, dtype=np.float32).reshape(-1, 256) / 400
    merged_type = Q.Q8_0 if mixed else Q.BF16
    attention = [
        ("blk.0.attn_qkv_gate.weight", values[:merged_rows], merged_type),
        ("blk.0.ssm_out.weight", values[:256, :64], Q.BF16),
        ("blk.3.attn_q.weight", -values, merged_type),
        ("blk.3.attn_k.weight", values[:128], Q.BF16),
        ("blk.3.attn_v.weight", -values[:128], Q.BF16),
        ("blk.3.attn_output.weight", values[:256], Q.BF16),
    ]
    for layer in (1, 2):
        prefix = f"blk.{layer}"
        attention.extend([(f"{prefix}.attn_qkv_gate.weight", values[:192], Q.BF16),
                          (f"{prefix}.ssm_out.weight", values[:256, :64], Q.BF16)])
    shared = [(f"blk.{layer}.ffn_{role}_shexp.weight", data, Q.BF16)
              for layer in range(4)
              for role, data in (("gate", values[:128]), ("up", -values[:128]), ("down", values[:256, :128]))]
    control = [("blk.0.ssm_norm.weight", values[0, :16], Q.F32),
               ("blk.1.ple_key.weight", values, Q.BF16)]
    count = len(attention) + len(shared) + len(control)
    write_gguf(first, control + shared, NATIVE_GEOMETRY, split=(0, 2, count))
    write_gguf(second, attention, split=(1, 2, count))
    expected = {"blk.0.attn_qkv.weight": values[:128], "blk.0.attn_gate.weight": values[128:192],
                "blk.3.attn_q.weight": -values}
    return first, second, expected


class CompatibilityTests(unittest.TestCase):
    def test_native_overlay_may_be_empty_for_packed_bf16(self):
        executable = os.environ.get("MAYA_NATIVE_DENSE_HOST_TEST")
        if not executable:
            self.skipTest("set MAYA_NATIVE_DENSE_HOST_TEST to the native_dense_views_test executable")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            first, second, expected = bf16_split_fixture(root)
            self.assertEqual(iq_pack.index_standalone(first, root, iq_pack.Model(first), True, block_count=4), 0)
            _, rows = iq_pack.read_index(root / "index.txt")
            packed = (root / "dense.bin").read_bytes()
            for name, view in expected.items():
                self.assertEqual(rows[name][2], "4")
                off, size = map(int, rows[name][3:5])
                self.assertEqual(packed[off:off + size], quants.quantize(view, Q.BF16).tobytes())
            result = subprocess.run([executable, "--empty", first, second], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_empty_overlay_rejects_malformed_bf16_shards(self):
        executable = os.environ.get("MAYA_NATIVE_DENSE_HOST_TEST")
        if not executable:
            self.skipTest("set MAYA_NATIVE_DENSE_HOST_TEST to the native_dense_views_test executable")
        for malformed in ("shape", "span"):
            with self.subTest(malformed=malformed), tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                root = Path(tmp)
                first, second, _ = bf16_split_fixture(root, merged_rows=191 if malformed == "shape" else 192)
                if malformed == "span":
                    second.write_bytes(second.read_bytes()[:-256])
                result = subprocess.run([executable, "--empty", first, second], capture_output=True, text=True)
                self.assertEqual(result.returncode, 1)
                self.assertIn("incompatible merged matrix blk.0.attn_qkv_gate.weight" if malformed == "shape"
                              else "truncated payload blk.2.ssm_out.weight", result.stderr)

    def test_partial_overlay_retains_legacy_canonical_projections(self):
        executable = os.environ.get("MAYA_NATIVE_DENSE_LEGACY_TEST")
        if not executable:
            self.skipTest("set MAYA_NATIVE_DENSE_LEGACY_TEST to the host-only native_dense_legacy_test executable")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            first, second, expected = bf16_split_fixture(root, mixed=True)
            self.assertEqual(iq_pack.index_standalone(first, root, iq_pack.Model(first), True, block_count=4), 0)
            _, rows = iq_pack.read_index(root / "index.txt")
            def write_canonical(name, bits=8, group=32, has_offset=False):
                cols, output_rows = map(int, rows[name][7:9])
                elements = cols * output_rows
                codes = bytes([0x99 if bits == 4 else 129]) * (elements * bits // 8)
                pairs = elements // group // 2
                scales = struct.pack("<ff", 0.125, 0.25) * pairs
                offsets = struct.pack("<ff", -0.5, 0.25) * pairs if has_offset else b""
                size = len(codes) + len(scales) + len(offsets)
                with (root / "dense.bin").open("ab") as packed:
                    rows[name] = [name, "0", "0", str(packed.tell()), str(size), "0", str(size),
                                  str(cols), str(output_rows), str(bits), str(-(1 << (bits - 1))), str(group),
                                  "0", str(int(has_offset)), str(len(codes)), str(len(scales)), str(len(offsets)),
                                  "0", "0"]
                    packed.write(codes + scales + offsets)

            shared_down = "blk.0.ffn_down_shexp.weight"
            write_canonical("blk.3.attn_output.weight")
            write_canonical(shared_down)
            iq_pack.write_index(root, rows.values(), first, len(expected), 0)
            for case, error in (
                ("scalar", None),
                ("strict", "blk.0.ffn_down_shexp.weight: expected native projection or resident packed BF16, "),
                ("shape-only", "blk.0.ffn_down_shexp.weight: expected native projection or resident packed BF16 or valid scalar"),
                ("bad-plane", "blk.0.ffn_down_shexp.weight: expected native projection or resident packed BF16 or valid scalar"),
                ("partial-override", "blk.0.ffn_down_shexp.weight: invalid native projection override"),
                ("qsa-s2", "blk.3.attn_output.weight: expected native projection or resident packed BF16 or valid scalar"),
            ):
                with self.subTest(case=case):
                    result = subprocess.run([executable, root, first, second, case], capture_output=True, text=True)
                    self.assertEqual(result.returncode, int(error is not None), result.stderr)
                    if error:
                        self.assertIn(error, result.stderr)
            for bits in (4, 8):
                for group in (16, 8):
                    with self.subTest(bits=bits, group=group):
                        write_canonical(shared_down, bits, group, has_offset=True)
                        iq_pack.write_index(root, rows.values(), first, len(expected), 0)
                        result = subprocess.run([executable, root, first, second, "scalar"], capture_output=True, text=True)
                        self.assertEqual(result.returncode, int(group == 8), result.stderr)
                        if group == 8:
                            self.assertIn(f"{shared_down}: expected native projection or resident packed BF16 or valid scalar",
                                          result.stderr)

    def test_native_mixed_and_bf16_residency_and_projection_parity(self):
        executable = os.environ.get("MAYA_NATIVE_DENSE_TEST")
        if not executable:
            self.skipTest("set MAYA_NATIVE_DENSE_TEST to the native_dense_views_test executable")
        for mixed in (False, True):
            with self.subTest(mixed=mixed), tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                root = Path(tmp)
                first, second, expected = bf16_split_fixture(root, mixed=mixed)
                self.assertEqual(iq_pack.index_standalone(first, root, iq_pack.Model(first), True, block_count=4), 0)
                for name, values in expected.items():
                    (root / (name + ".bin")).write_bytes(quants.quantize(values, Q.Q8_0 if mixed else Q.BF16).tobytes())
                result = subprocess.run([executable, "--coverage", root, first, second, *(expected if mixed else ())],
                                        capture_output=True, text=True)
                if result.returncode == 77:
                    self.skipTest("no GPU for the residency and projection checks")
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_native_upload_reads_merged_views_on_a_later_shard(self):
        default = Path(__file__).resolve().parents[1] / "build" / "native_dense_views_test"
        executable = Path(os.environ.get("MAYA_NATIVE_DENSE_TEST", default.with_suffix(".exe") if os.name == "nt" else default))
        if not executable.is_file():
            self.skipTest("build native_dense_views_test to check the native GGUF uploads")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            first = root / "model-00001-of-00002.gguf"
            second = root / "model-00002-of-00002.gguf"
            values = np.arange(512 * 256, dtype=np.float32).reshape(-1, 256) / 400
            write_gguf(first, [("blk.0.ssm_norm.weight", values[0, :16], Q.F32)], NATIVE_GEOMETRY, split=(0, 2, 5))
            write_gguf(second, [("blk.0.attn_qkv_gate.weight", values[:192], Q.Q8_0),
                                ("blk.3.attn_q.weight", -values, Q.Q8_0),
                                ("blk.4.attn_q.weight", values, Q.Q8_0),
                                ("blk.1.ple_key.weight", values, Q.BF16)], split=(1, 2, 5))

            model = iq_pack.Model(first)
            self.assertEqual(iq_pack.index_standalone(first, root, model, True, block_count=4), 0)
            expected = {"blk.0.attn_qkv.weight": values[:128], "blk.0.attn_gate.weight": values[128:192],
                        "blk.3.attn_q.weight": -values}
            for name, data in expected.items():
                (root / (name + ".bin")).write_bytes(quants.quantize(data, Q.Q8_0).tobytes())
            result = subprocess.run([executable, root, first, second, *expected])
            if result.returncode == 77:
                self.skipTest("native served_names passed; no GPU for the upload check")
            self.assertEqual(result.returncode, 0)

    def test_qwen_merged_projections_split_at_metadata_row_boundaries(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            source = root / "merged.gguf"
            dims = {"embedding_length": 64, "hyper_connection.count": 2, "hyper_connection.low_rank": 32,
                    "ssm.time_step_rank": 4, "ssm.state_size": 16, "ssm.group_count": 2, "ssm.inner_size": 64}
            sources = [("hc_attn_down_inject", 128, ("hc_attn_down", 32), ("hc_attn_inject", 2)),
                       ("hc_ffn_down_inject", 128, ("hc_ffn_down", 32), ("hc_ffn_inject", 2)),
                       ("ssm_beta_alpha", 64, ("ssm_beta", 4), ("ssm_alpha", 4)),
                       ("attn_qkv_gate", 64, ("attn_qkv", 128), ("attn_gate", 64))]
            tensors, expected = [], {}
            for name, cols, (first, rows1), (second, rows2) in sources:
                values = np.arange((rows1 + rows2) * cols, dtype=np.float32).reshape(-1, cols) / 300
                tensors.append((f"blk.0.{name}.weight", values, Q.Q8_0))
                raw = quants.quantize(values, Q.Q8_0)
                expected[first], expected[second] = raw[:rows1], raw[rows1:]
            write_gguf(source, tensors, dims)
            model = iq_pack.Model(source)
            iq_pack.index_standalone(source, root, model, True)
            _, rows = iq_pack.read_index(root / "index.txt")
            dense = (root / "dense.bin").read_bytes()
            self.assertEqual(len(rows), len(expected))
            for name, raw in expected.items():
                full_name = f"blk.0.{name}.weight"
                row = rows[full_name]
                self.assertEqual(tuple(map(int, row[7:9])), (raw.shape[1] // 34 * 32, len(raw)))
                if name.startswith("attn_"):
                    self.assertEqual(row[4], "0")
                    self.assertEqual(model.bytes(full_name).tobytes(), raw.tobytes())
                else:
                    off, size = map(int, row[3:5])
                    self.assertEqual(dense[off:off+size], iq_pack.bf16_bytes(raw, "Q8_0"))

    def test_merged_quantized_rows_must_end_on_block_boundaries(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            path = Path(tmp) / "misaligned.gguf"
            name = "blk.0.ssm_beta_alpha.weight"
            write_gguf(path, [(name, np.ones((4, 32), np.float32), Q.Q8_0)],
                       {"embedding_length": 16, "ssm.time_step_rank": 4})
            data = path.read_bytes()
            shape = data.index(name.encode()) + len(name) + 4
            path.write_bytes(data[:shape] + struct.pack("<QQ", 16, 8) + data[shape + 16:])
            with self.assertRaisesRegex(ValueError, "block boundary"):
                iq_pack.Model(path)

    def test_omitted_mtp_weights_do_not_require_trunk_compat_conversion(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            path = root / "draft.gguf"
            write_gguf(path, [("blk.0.hc_attn_up.weight", np.ones((2, 32), np.float32), Q.BF16),
                              ("blk.1.hc_ffn_down_inject.weight", np.ones((34, 64), np.float32), Q.Q8_0)],
                       {"embedding_length": 32, "hyper_connection.count": 2, "hyper_connection.low_rank": 32})
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(iq_pack.index_standalone(path, root, iq_pack.Model(path), block_count=1), 0)
            _, rows = iq_pack.read_index(root / "index.txt")
            self.assertEqual(set(rows), {"blk.0.hc_attn_up.weight"})

    def test_base_dense_bytes_match_the_two_merged_views_on_a_later_shard(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            base, out = root / "base", root / "out"
            base.mkdir()
            out.mkdir()
            base_src = root / "separate.gguf"
            values = np.arange(34 * 64, dtype=np.float32).reshape(34, 64)
            write_gguf(base_src, [("blk.0.hc_ffn_down.weight", values[:32], Q.BF16),
                                  ("blk.0.hc_ffn_inject.weight", values[32:], Q.BF16)])
            first = root / "model-00001-of-00002.gguf"
            write_gguf(first, [], {"embedding_length": 32, "hyper_connection.count": 2, "hyper_connection.low_rank": 32})
            write_gguf(root / "model-00002-of-00002.gguf", [("blk.0.hc_ffn_down_inject.weight", values, Q.BF16)])
            (base / "manifest.json").write_text(json.dumps({"source": {"shard1": str(base_src)}}))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(iq_pack.index_standalone(base_src, base, iq_pack.Model(base_src)), 0)
                self.assertEqual(iq_pack.index_from_base(first, base, out, iq_pack.Model(first), "qwen4exp"), 0)
            self.assertEqual((base / "dense.bin").read_bytes(), (out / "dense.bin").read_bytes())
            self.assertEqual(iq_pack.read_index(base / "index.txt")[1], iq_pack.read_index(out / "index.txt")[1])

    def test_bf16_halfway_rounds_to_even(self):
        values = np.array([0x3F808000, 0x3F818000, 0xBF808000, 0xBF818000], dtype=np.uint32)
        got = np.frombuffer(iq_pack.bf16_bytes(values.view(np.uint8), "F32"), dtype=np.uint16)
        np.testing.assert_array_equal(got, [0x3F80, 0x3F82, 0xBF80, 0xBF82])

    def test_nonfinite_conversion_refused(self):
        with self.assertRaisesRegex(ValueError, "non-finite"):
            iq_pack.bf16_bytes(np.array([np.nan], dtype=np.float32).view(np.uint8), "F32")

    def test_projection_conversion_and_native_bytes(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            source = root / "model.gguf"
            values = np.linspace(-1, 1, 256, dtype=np.float32).reshape(2, 128)
            router = np.full((2, 128), 0.10001, dtype=np.float32)
            names = ["blk.0.hc_attn_down.weight", "output_hc_up.weight", "blk.1.ple_key.weight",
                     "blk.0.ssm_alpha.weight", "blk.3.indexer.q_proj.weight", "blk.1.ple_value.weight"]
            write_gguf(source, [(n, values, Q.Q8_0) for n in names] + [
                ("blk.0.ffn_gate_inp.weight", router, Q.F32),
                ("blk.0.attn_qkv.weight", values, Q.Q8_0),
                ("per_layer_token_embd.weight", values, Q.Q8_0),
            ])
            before = source.read_bytes()
            model = iq_pack.Model(source)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(iq_pack.index_standalone(source, root, model, True), 0)
            _, rows = iq_pack.read_index(root / "index.txt")
            dense = (root / "dense.bin").read_bytes()
            # A scalar oracle independent of the BF16 encoder: choose the nearest BF16 value,
            # using the even representation at exact ties.
            decoded = quants.dequantize(quants.quantize(values, Q.Q8_0), Q.Q8_0).ravel()
            def rounded(x):
                bits = int(np.float32(x).view(np.uint32))
                return (bits >> 16) + ((bits & 65535) > 32768 or
                                      ((bits & 65535) == 32768 and (bits >> 16) & 1))
            expected = np.array([rounded(x) for x in decoded], dtype=np.uint16)
            for name in names:
                row = rows[name]
                self.assertEqual(row[2], "4")
                offset, size = int(row[3]), int(row[4])
                np.testing.assert_array_equal(np.frombuffer(dense[offset:offset + size], dtype=np.uint16), expected)
            native = rows["blk.0.attn_qkv.weight"]
            self.assertEqual(native[4], "0")
            self.assertEqual(native[9], "8")
            self.assertNotIn("per_layer_token_embd.weight", rows)
            self.assertEqual(source.read_bytes(), before)
            self.assertEqual(len(json.loads((root / "compat-bf16.json").read_text())["tensors"]), 7)

    def test_default_still_refuses_inexact_f32_router(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            source = root / "model.gguf"
            write_gguf(source, [("blk.0.ffn_gate_inp.weight", np.full((2, 32), 0.10001, np.float32), Q.F32)])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(iq_pack.index_standalone(source, root, iq_pack.Model(source)), 1)

    def test_existing_bf16_pack_remains_byte_identical(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            source = root / "model.gguf"
            values = np.linspace(-2, 2, 256, dtype=np.float32).reshape(2, 128)
            write_gguf(source, [("blk.0.hc_attn_down.weight", values, Q.BF16)])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(iq_pack.index_standalone(source, root, iq_pack.Model(source)), 0)
            self.assertEqual((root / "dense.bin").read_bytes(), quants.quantize(values, Q.BF16).tobytes())

    def test_quantized_control_weights_need_explicit_conversion(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            source = root / "model.gguf"
            write_gguf(source, [("blk.0.hc_attn_down.weight", np.ones((2, 32), np.float32), Q.Q8_0)])
            (root / "dense.bin").write_bytes(b"previous pack")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(iq_pack.index_standalone(source, root, iq_pack.Model(source)), 1)
            self.assertEqual((root / "dense.bin").read_bytes(), b"previous pack")

    def test_q2_ple_and_large_tensors_stay_native(self):
        self.assertFalse(iq_pack.needs_bf16("blk.1.ple_key.weight", "Q2_0"))
        for name in ["blk.0.ffn_gate_exps.weight", "token_embd.weight", "output.weight",
                     "per_layer_token_embd.weight", "blk.0.attn_qkv.weight"]:
            self.assertFalse(iq_pack.needs_bf16(name, "IQ3_XXS"))

    def test_snapshot_symlinks_keep_split_discovery(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            snap = root / "snapshot"
            snap.mkdir()
            first = snap / "model-00001-of-00002.gguf"
            second = snap / "model-00002-of-00002.gguf"
            write_gguf(root / "blob1", [
                ("blk.0.hc_attn_down.weight", np.ones((2, 32), np.float32), Q.Q8_0),
                ("blk.0.ffn_gate_inp.weight", np.ones((512, 32), np.float32), Q.BF16),
            ])
            write_gguf(root / "blob2", [(f"blk.0.ffn_{r}_exps.weight", np.ones((512, 2, 32), np.float32), Q.Q8_0)
                                       for r in ("gate", "up", "down")])
            try:
                first.symlink_to(root / "blob1")
            except OSError:                              # Windows without Developer Mode or admin rights
                self.skipTest("symlinks are not available here")
            with self.assertRaisesRegex(FileNotFoundError, "missing model shards"):
                iq_pack.Model(first)
            second.symlink_to(root / "blob2")
            out = root / "pack"
            (out / "tokenizer").mkdir(parents=True)
            for name in ["vocab.json", "chat_template.jinja"]:
                (out / "tokenizer" / name).touch()
            with patch.object(sys, "argv", ["iq_pack.py", "--gguf", str(first), "--out", str(out), "--compat-bf16"]):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(iq_pack.main(), 0)
            expert_index = (out / "native_experts.txt").read_text()
            self.assertIn(second.name, expert_index)
            self.assertIn("n_expert 512,", expert_index)
            (root / "blob2").write_bytes((root / "blob2").read_bytes()[:-64])
            with self.assertRaisesRegex(ValueError, "truncated tensor"):
                iq_pack.Model(first)


    def test_v4_straddle_offsets_use_each_roles_own_shard(self):
        # UD-IQ1_S bug: down_off was computed with the GATE role's data_start, so a layer
        # whose down lives in another shard loaded 7616 bytes low and dequanted into NaN.
        # The regression needs the two shards' headers to differ - equal data_starts hide it.
        from gguf_reader import GGUFFile
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            exp = np.ones((512, 2, 32), np.float32)

            def write_shard(path, pad, tensors):
                writer = GGUFWriter(path, "qwen4exp")
                if pad:
                    writer.add_string("general.name", "p" * pad)
                for name, values, kind in tensors:
                    writer.add_tensor(name, quants.quantize(values, kind), raw_dtype=kind)
                writer.write_header_to_file()
                writer.write_kv_data_to_file()
                writer.write_tensors_to_file()
                writer.close()

            first = root / "model-00001-of-00003.gguf"
            second = root / "model-00002-of-00003.gguf"
            third = root / "model-00003-of-00003.gguf"
            write_shard(first, 0, [
                ("blk.0.hc_attn_down.weight", np.ones((2, 32), np.float32), Q.Q8_0),
                ("blk.0.ffn_gate_inp.weight", np.ones((512, 32), np.float32), Q.BF16),
            ])
            write_shard(second, 0, [
                ("blk.0.ffn_gate_exps.weight", exp, Q.Q8_0),
                ("blk.0.ffn_up_exps.weight", exp, Q.Q8_0),
            ])
            write_shard(third, 4096, [("blk.0.ffn_down_exps.weight", exp, Q.Q8_0)])
            out = root / "pack"
            (out / "tokenizer").mkdir(parents=True)
            for name in ["vocab.json", "chat_template.jinja"]:
                (out / "tokenizer" / name).touch()
            with patch.object(sys, "argv", ["iq_pack.py", "--gguf", str(first), "--out", str(out), "--compat-bf16"]):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(iq_pack.main(), 0)
            lines = [l for l in (out / "native_experts.txt").read_text().splitlines()
                     if l and not l.startswith("#")]
            self.assertEqual(len(lines), 1)
            row = lines[0].split()
            self.assertEqual(row[8:], [second.name, second.name, third.name])   # v4 straddle row
            f2, f3 = GGUFFile(second), GGUFFile(third)
            self.assertNotEqual(f2.data_start, f3.data_start)
            off2 = {t.name: t.offset for t in f2.tensors}
            off3 = {t.name: t.offset for t in f3.tensors}
            self.assertEqual(int(row[5]), f2.data_start + off2["blk.0.ffn_gate_exps.weight"])
            self.assertEqual(int(row[6]), f2.data_start + off2["blk.0.ffn_up_exps.weight"])
            self.assertEqual(int(row[7]), f3.data_start + off3["blk.0.ffn_down_exps.weight"])


    def test_mixed_gate_up_types_get_a_gate_up_column(self):
        # unsloth's Qwen3.8 UD-IQ1_S: blk.18 keeps gate IQ2_S, up IQ2_XXS.  That row's type column is
        # "gate:up" and its blob/offsets use each role's own size; a same-type row stays as before.
        from gguf_reader import GGUFFile
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            exp = np.ones((512, 2, 32), np.float32)
            src = root / "model.gguf"
            tensors = [("blk.0.ffn_gate_inp.weight", np.ones((512, 32), np.float32), Q.BF16),
                       ("blk.1.ffn_gate_inp.weight", np.ones((512, 32), np.float32), Q.BF16),
                       ("blk.0.hc_attn_down.weight", np.ones((2, 32), np.float32), Q.Q8_0)]
            for role in ("gate", "up", "down"):
                tensors.append((f"blk.0.ffn_{role}_exps.weight", exp, Q.Q8_0))
            tensors += [("blk.1.ffn_gate_exps.weight", exp, Q.Q8_0),
                        ("blk.1.ffn_up_exps.weight", exp, Q.Q4_0),
                        ("blk.1.ffn_down_exps.weight", exp, Q.Q8_0)]
            write_gguf(src, tensors)
            out = root / "pack"
            (out / "tokenizer").mkdir(parents=True)
            for name in ["vocab.json", "chat_template.jinja"]:
                (out / "tokenizer" / name).touch()
            log = io.StringIO()
            with patch.object(sys, "argv", ["iq_pack.py", "--gguf", str(src), "--out", str(out), "--compat-bf16"]):
                with contextlib.redirect_stdout(log):
                    self.assertEqual(iq_pack.main(), 0)
            self.assertIn("layer 1: gate Q8_0, up Q4_0 (mixed types)", log.getvalue())
            rows = [l.split() for l in (out / "native_experts.txt").read_text().splitlines()
                    if l and not l.startswith("#")]
            self.assertEqual(len(rows), 2)
            q8, q4 = int(Q.Q8_0), int(Q.Q4_0)
            self.assertEqual(rows[0][1:3], [str(q8), str(q8)])            # the same-type row: one type, as before
            self.assertEqual(rows[1][1:3], ["%d:%d" % (q8, q4), str(q8)])
            per_q8, per_q4 = 2 * 34, 2 * 18                                # bytes of one expert's rows
            self.assertEqual(int(rows[0][4]), 3 * per_q8)
            self.assertEqual(int(rows[1][4]), per_q8 + per_q4 + per_q8)
            self.assertEqual(int(rows[1][3]), 512 * 3 * per_q8)            # contiguous after layer 0
            g = GGUFFile(src)
            off = {t.name: g.data_start + t.offset for t in g.tensors}
            self.assertEqual([int(v) for v in rows[1][5:8]],
                             [off["blk.1.ffn_%s_exps.weight" % r] for r in ("gate", "up", "down")])


if __name__ == "__main__":
    unittest.main()
