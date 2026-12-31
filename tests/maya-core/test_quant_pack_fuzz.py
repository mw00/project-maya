#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""tests/maya-core/test_quant_pack_fuzz.py - Quantization & packing parity/fuzz suite (Task #19).

Audits positive round-trip integrity and adversarial refusal across FITQ, MXFP4,
IQ*, and EXL3 pack metadata/headers for all 6 in-scope models (qwen4moe, ik2,
nemochonk, glm53, ds4, hy4):
  - GGUF header + tensor round-trip (gguf_writer -> gguf_reader + core_registry)
  - Live maya-core --inspect --json verification when binary is present
  - Truncated / bad-magic / bad-version / bogus-count GGUF refusal
  - EXL3 safetensors index & header round-trip and corrupt-shard refusal
  - tensors.txt & expert-pruned trunk validation and clean fail-closed errors
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "tools", ROOT / "maya-core" / "python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import core_registry as CR  # noqa: E402
from maya_app import registry  # noqa: E402
from tools.qwen4 import q4gguf as gguf  # noqa: E402

IN_SCOPE_MODELS: Tuple[str, ...] = (
    "qwen4moe",
    "ik2",
    "nemochonk",
    "glm53",
    "ds4",
    "hy4",
)

# Representative quant/pack formats across the 6 in-scope models.
MODEL_QUANT_EXPECTATIONS: Dict[str, Tuple[str, ...]] = {
    "qwen4moe": ("gguf", "fitq"),
    "ik2": ("gguf", "exl3"),
    "nemochonk": ("gguf", "mxfp4"),
    "glm53": ("gguf", "exl3"),
    "ds4": ("gguf", "exl3", "mxfp4"),
    "hy4": ("gguf", "iq"),
}


def validate_tensors_txt(pack_dir: Path) -> List[str]:
    """Fail-closed validator for a pack's tensors.txt index and shard presence."""
    errors: List[str] = []
    idx_path = pack_dir / "tensors.txt"
    if not idx_path.is_file():
        return ["missing tensors.txt"]
    files: Dict[int, Path] = {}
    tensor_count = 0
    valid_dtypes = {
        "F32", "F16", "BF16", "Q4_0", "Q4_K", "Q5_K", "Q6_K", "Q8_0",
        "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S",
        "IQ4_NL", "IQ4_XS", "MXFP4", "NVFP4", "FITQ", "EXL3",
    }
    for lineno, raw in enumerate(idx_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if parts[0] == "file":
            if len(parts) != 3 or not parts[1].isdigit():
                errors.append(f"line {lineno}: malformed file entry: {line!r}")
                continue
            fid = int(parts[1])
            if fid in files:
                errors.append(f"line {lineno}: duplicate file id {fid}")
            fpath = (pack_dir / parts[2]).resolve()
            if not fpath.is_file():
                errors.append(f"line {lineno}: missing shard file {parts[2]!r}")
            files[fid] = fpath
        elif parts[0] == "t":
            # t <name> <dtype> <file_id> <offset> <nbytes> <dim0> [dim1 ...]
            if len(parts) < 7:
                errors.append(f"line {lineno}: truncated tensor entry: {line!r}")
                continue
            _, name, dtype, fid_s, off_s, nb_s = parts[:6]
            dims_s = parts[6:]
            if dtype not in valid_dtypes:
                errors.append(f"line {lineno}: unknown dtype {dtype!r} for {name}")
            if not (fid_s.isdigit() and off_s.isdigit() and nb_s.isdigit()):
                errors.append(f"line {lineno}: non-integer file/offset/nbytes for {name}")
                continue
            fid, off, nb = int(fid_s), int(off_s), int(nb_s)
            if fid not in files:
                errors.append(f"line {lineno}: tensor {name} references unknown file id {fid}")
            elif files[fid].is_file():
                fsize = files[fid].stat().st_size
                if off + nb > fsize:
                    errors.append(
                        f"line {lineno}: tensor {name} span [{off}, {off + nb}) exceeds shard size {fsize}"
                    )
            if any((not d.isdigit() or int(d) <= 0) for d in dims_s):
                errors.append(f"line {lineno}: invalid shape {dims_s!r} for {name}")
            tensor_count += 1
        else:
            errors.append(f"line {lineno}: unknown record kind {parts[0]!r}")
    if tensor_count == 0:
        errors.append("tensors.txt defines zero tensors")
    return errors


def check_expert_pruned_trunk(expected_experts: int, actual_expert_slices: int, allow_pruned: bool) -> Tuple[bool, str]:
    """Detect silent expert-pruned trunk mismatches unless explicitly flagged."""
    if actual_expert_slices <= 0:
        return False, "expert tensor has 0 slices"
    if actual_expert_slices > expected_experts:
        return False, f"expert slices ({actual_expert_slices}) exceed header expert_count ({expected_experts})"
    if actual_expert_slices < expected_experts and not allow_pruned:
        return (
            False,
            f"pruned expert trunk ({actual_expert_slices}/{expected_experts} experts) without prune table",
        )
    return True, "ok"


def _write_minimal_gguf(path: Path, arch: str, extra_kv: Dict[str, object] | None = None,
                        n_experts: int = 8) -> None:
    w = gguf.GGUFWriter()
    w.add_string("general.architecture", arch)
    w.add_string("general.name", f"fuzz-{arch}")
    w.add_uint32(f"{arch}.block_count", 2)
    w.add_uint32(f"{arch}.embedding_length", 256)
    w.add_uint32(f"{arch}.expert_count", n_experts)
    w.add_uint32(f"{arch}.expert_used_count", 2)
    w.add_uint32(f"{arch}.context_length", 4096)
    for k, v in (extra_kv or {}).items():
        (w.add_string if isinstance(v, str) else w.add_uint32)(k, v)
    emb = np.arange(16 * 256, dtype=np.float32).reshape(16, 256)
    w.add_tensor("token_embd.weight", emb)
    shape = (256, 16, n_experts)
    gate = bytes(gguf.tensor_nbytes(shape, gguf.ggml_type_id("Q2_0")))
    w.add_tensor("blk.0.ffn_gate_exps.weight", gate, "Q2_0", shape)
    w.write(path)


def _find_maya_core_bin() -> Path | None:
    for cand in (
        ROOT / "build-cuda-pack" / "maya-core",
        ROOT / "build" / "maya-core",
    ):
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    return None


class QuantPackFuzzTest(unittest.TestCase):
    def test_six_in_scope_gguf_roundtrip_and_registry(self) -> None:
        reg = CR.Registry().scan(models_dir=ROOT / "models")
        core_bin = _find_maya_core_bin()

        with tempfile.TemporaryDirectory(prefix="maya_quant_fuzz_") as tmp:
            tmp_dir = Path(tmp)
            for mid in IN_SCOPE_MODELS:
                manifest = reg.manifests.get(mid)
                self.assertIsNotNone(manifest, f"missing manifest for {mid}")
                arch = manifest.gguf_architectures[0]
                gguf_path = tmp_dir / f"{mid}.gguf"
                extra = {}
                if mid == "qwen4moe":
                    extra["maya.fitq.version"] = 1
                elif mid in ("nemochonk", "ds4"):
                    extra["maya.quant.family"] = "mxfp4"
                elif mid == "hy4":
                    extra["maya.quant.family"] = "iq2_xxs"
                _write_minimal_gguf(gguf_path, arch, extra_kv=extra, n_experts=8)

                with gguf.GGUFReader(gguf_path) as rd:
                    self.assertEqual(rd.get("general.architecture"), arch)
                    self.assertEqual(rd.get(f"{arch}.expert_count"), 8)
                    tnames = {t.name for t in rd.tensors}
                self.assertIn("token_embd.weight", tnames)
                self.assertIn("blk.0.ffn_gate_exps.weight", tnames)

                # Registry resolves arch back to exact manifest id
                resolved = reg.select("gguf", arch)
                self.assertIsNotNone(resolved)
                self.assertEqual(resolved.id, mid)

                # Live maya-core --inspect --json check if built binary is available
                if core_bin is not None:
                    proc = subprocess.run(
                        [str(core_bin), "--inspect", str(gguf_path), "--json"],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    info = json.loads(proc.stdout)
                    self.assertEqual(info.get("architecture"), arch)
                    mod = info.get("module")
                    mod_id = mod.get("id") if isinstance(mod, dict) else mod
                    self.assertEqual(mod_id, mid)

    def test_adversarial_corrupt_and_truncated_gguf_refused(self) -> None:
        core_bin = _find_maya_core_bin()
        with tempfile.TemporaryDirectory(prefix="maya_gguf_corrupt_") as tmp:
            tmp_dir = Path(tmp)
            good = tmp_dir / "good.gguf"
            _write_minimal_gguf(good, "qwen4exp")
            raw = good.read_bytes()

            bad_cases: List[Tuple[str, bytes]] = [
                ("empty", b""),
                ("cut_3b", raw[:3]),
                ("cut_12b", raw[:12]),
                ("cut_mid_header", raw[:64]),
                ("bad_magic", b"NOPE" + raw[4:]),
                ("bad_version", raw[:4] + struct.pack("<I", 999) + raw[8:]),
                ("huge_tensor_count", raw[:8] + struct.pack("<Q", 0x0FFFFFFF) + raw[16:]),
                ("huge_kv_count", raw[:16] + struct.pack("<Q", 0x0FFFFFFF) + raw[24:]),
            ]
            for name, blob in bad_cases:
                p = tmp_dir / f"{name}.gguf"
                p.write_bytes(blob)
                with self.subTest(case=name, target="gguf_reader"):
                    with self.assertRaises((ValueError, OSError, struct.error, RuntimeError, EOFError, UnicodeDecodeError, KeyError)):
                        gguf.GGUFReader(p)
                if core_bin is not None:
                    with self.subTest(case=name, target="maya-core --inspect"):
                        proc = subprocess.run(
                            [str(core_bin), "--inspect", str(p), "--json"],
                            capture_output=True,
                            text=True,
                            check=False,
                        )
                        self.assertNotEqual(proc.returncode, 0, f"maya-core accepted corrupt GGUF: {name}")

    def test_exl3_safetensors_roundtrip_and_corrupt_refusal(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya_exl3_fuzz_") as tmp:
            d = Path(tmp)
            arr = np.arange(16, dtype=np.float32).reshape(4, 4)
            raw_bytes = arr.tobytes()
            header = json.dumps({
                "__metadata__": {"format": "exl3", "bits": "3.5", "architecture": "deepseek4"},
                "model.layers.0.self_attn.q_proj.trellis": {
                    "dtype": "F32",
                    "shape": [4, 4],
                    "data_offsets": [0, len(raw_bytes)],
                },
            }).encode("utf-8")
            shard = d / "model-00001-of-00001.safetensors"
            shard.write_bytes(struct.pack("<Q", len(header)) + header + raw_bytes)
            (d / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"model.layers.0.self_attn.q_proj.trellis": shard.name}}),
                encoding="utf-8",
            )

            identity = registry.inspect_safetensors_identity(d)
            self.assertIsNotNone(identity)
            self.assertEqual(identity["architecture"], "deepseek4")
            self.assertEqual(identity["format"], "exl3")
            np.testing.assert_array_equal(np.fromfile(shard, dtype=np.float32, offset=8 + len(header)).reshape(4, 4), arr)

            # Corrupt safetensors header JSON -> fail closed
            shard.write_bytes(struct.pack("<Q", 12) + b"{not-json!!!" + raw_bytes)
            self.assertIsNone(registry.inspect_safetensors_identity(d))

            # Truncated shard -> fail closed
            shard.write_bytes(b"\x01\x02")
            self.assertIsNone(registry.inspect_safetensors_identity(d))

    def test_tensors_txt_validation_and_adversarial_errors(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya_tensors_txt_") as tmp:
            d = Path(tmp)
            shard0 = d / "shard-00001-of-00001.gguf"
            shard0.write_bytes(b"\x00" * 4096)

            # Positive fixture across FITQ, MXFP4, IQ2_XXS, EXL3
            (d / "tensors.txt").write_text(
                "\n".join([
                    f"file 0 {shard0.name}",
                    "t blk.0.attn_q.weight FITQ 0 0 1024 64 16",
                    "t blk.0.ffn_gate_exps.weight MXFP4 0 1024 1024 64 16",
                    "t blk.0.ffn_down_exps.weight IQ2_XXS 0 2048 512 64 8",
                    "t blk.1.attn_k.weight EXL3 0 2560 512 64 8",
                ]) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(validate_tensors_txt(d), [])

            # Adversarial tensors.txt fixtures
            bad_cases = {
                "missing_shard": "file 0 nonexistent.gguf\nt x F32 0 0 16 4\n",
                "duplicate_file_id": f"file 0 {shard0.name}\nfile 0 {shard0.name}\nt x F32 0 0 16 4\n",
                "unknown_dtype": f"file 0 {shard0.name}\nt x BOGUS_Q99 0 0 16 4\n",
                "out_of_bounds_span": f"file 0 {shard0.name}\nt x MXFP4 0 4000 512 64 8\n",
                "truncated_row": f"file 0 {shard0.name}\nt x MXFP4 0 0\n",
                "zero_dim": f"file 0 {shard0.name}\nt x IQ4_XS 0 0 64 0 8\n",
                "empty_index": f"file 0 {shard0.name}\n",
            }
            for label, body in bad_cases.items():
                with self.subTest(bad=label):
                    (d / "tensors.txt").write_text(body, encoding="utf-8")
                    errs = validate_tensors_txt(d)
                    self.assertTrue(len(errs) > 0, f"expected refusal for {label}")

    def test_expert_pruned_trunk_detection(self) -> None:
        ok, _ = check_expert_pruned_trunk(256, 256, allow_pruned=False)
        self.assertTrue(ok)
        ok, msg = check_expert_pruned_trunk(256, 192, allow_pruned=False)
        self.assertFalse(ok)
        self.assertIn("pruned expert trunk", msg)
        ok, _ = check_expert_pruned_trunk(256, 192, allow_pruned=True)
        self.assertTrue(ok)
        ok, _ = check_expert_pruned_trunk(256, 300, allow_pruned=True)
        self.assertFalse(ok)
        ok, _ = check_expert_pruned_trunk(256, 0, allow_pruned=True)
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
