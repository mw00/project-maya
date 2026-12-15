import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parent / "exl3_repack_store.py"


def _make_synthetic_pack(root: Path, n_layers: int = 2, n_experts: int = 4):
    """Build two raw shard files and a valid exl3.txt with 1 mat + n_layers * n_experts experts."""
    state = 0x12345678
    def next_bytes(n: int) -> bytes:
        nonlocal state
        out = bytearray(n)
        for i in range(n):
            state = (1103515245 * state + 12345) & 0x7FFFFFFF
            out[i] = (state >> 16) & 0xFF
        return bytes(out)

    k_dims = [256, 256, 128]
    n_dims = [128, 128, 256]
    k2_dims = [6, 6, 6]

    def piece_len(r: int, j: int) -> int:
        if j == 0:
            return k_dims[r] * n_dims[r] * k2_dims[r] // 16
        return 2 * (k_dims[r] if j == 1 else n_dims[r])

    shard0_data = bytearray(next_bytes(4096))
    shard1_data = bytearray(next_bytes(512))
    mat_line = "mat blk.0.attn_q.weight 0 64 512 2 6 256 128"

    expected_blobs = {}
    exl3_lines = [
        "# synthetic exl3 pack for unit tests",
        "file 0 shard0.safetensors",
        "file 1 shard1.safetensors",
        mat_line,
    ]
    gu_b = sum(piece_len(0, j) for j in range(3))
    dn_b = sum(piece_len(2, j) for j in range(3))
    for il in range(n_layers):
        exl3_lines.append(
            f"layer {il} 2 {k2_dims[0] // 2} {k2_dims[1] // 2} {k2_dims[2] // 2} "
            f"{k_dims[0]} {n_dims[0]} {k_dims[2]} {n_dims[2]} {gu_b} {dn_b}"
        )
    for il in range(n_layers):
        for e in range(n_experts):
            blob = bytearray()
            entries = []
            for r in range(3):
                for j in range(3):
                    pl = piece_len(r, j)
                    chunk = next_bytes(pl)
                    blob.extend(chunk)
                    fi = (il + e + r + j) & 1
                    buf = shard0_data if fi == 0 else shard1_data
                    buf.extend(b"\xEE" * 13)
                    off = len(buf)
                    buf.extend(chunk)
                    entries.append(f"{fi} {off}")
            expected_blobs[(il, e)] = bytes(blob)
            exl3_lines.append(f"e {il} {e} " + " ".join(entries))

    (root.parent / "shard0.safetensors").write_bytes(shard0_data)
    (root.parent / "shard1.safetensors").write_bytes(shard1_data)
    exl3_text = "\n".join(exl3_lines) + "\n"
    (root / "exl3.txt").write_text(exl3_text, encoding="utf-8")
    return expected_blobs, exl3_text


class Exl3RepackStoreTests(unittest.TestCase):
    def test_flat_mode_roundtrip_and_force_guard(self):
        with tempfile.TemporaryDirectory() as td:
            pack = Path(td) / "pack"
            pack.mkdir()
            expected, orig_exl3 = _make_synthetic_pack(pack)
            out0 = Path(td) / "flat_0.bin"
            out1 = Path(td) / "flat_1.bin"

            res = subprocess.run(
                [sys.executable, str(TOOL), "--pack-dir", str(pack), "--out", str(out0), str(out1), "--mode", "flat"],
                capture_output=True, text=True,
            )
            self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
            self.assertTrue((pack / "exl3.txt.orig").exists())
            self.assertEqual((pack / "exl3.txt.orig").read_text(encoding="utf-8"), orig_exl3)

            files = {}
            mat_lines = []
            expert_recs = []
            for line in (pack / "exl3.txt").read_text(encoding="utf-8").splitlines():
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if parts[0] == "file":
                    files[int(parts[1])] = line.split(None, 2)[2]
                elif parts[0] == "mat":
                    mat_lines.append(parts)
                elif parts[0] == "e":
                    expert_recs.append(parts)

            self.assertEqual(len(files), 3)
            self.assertEqual(len(mat_lines), 1)
            self.assertEqual(int(mat_lines[0][2]), 0)
            self.assertEqual(len(expert_recs), len(expected))

            store_bytes = {
                fi: Path(fn).read_bytes() if Path(fn).is_absolute() else (pack.parent / fn).read_bytes()
                for fi, fn in files.items()
            }
            for parts in expert_recs:
                il, e = int(parts[1]), int(parts[2])
                fi0 = int(parts[3])
                off0 = int(parts[4])
                self.assertEqual(off0 & 4095, 0, "flat expert base must be 4K aligned")
                for j in range(9):
                    self.assertEqual(int(parts[3 + 2 * j]), fi0)
                blob = expected[(il, e)]
                got = store_bytes[fi0][off0:off0 + len(blob)]
                self.assertEqual(got, blob)

            res2 = subprocess.run(
                [sys.executable, str(TOOL), "--pack-dir", str(pack), "--out", str(out0), str(out1), "--mode", "flat"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(res2.returncode, 0)

    def test_stripe_mode_roundtrip_and_validation(self):
        with tempfile.TemporaryDirectory() as td:
            pack = Path(td) / "pack"
            pack.mkdir()
            expected, _ = _make_synthetic_pack(pack)
            out0 = Path(td) / "stripe_0.bin"
            out1 = Path(td) / "stripe_1.bin"

            bad = subprocess.run(
                [sys.executable, str(TOOL), "--pack-dir", str(pack), "--out", str(out0), "--mode", "stripe"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(bad.returncode, 0)

            res = subprocess.run(
                [
                    sys.executable, str(TOOL),
                    "--pack-dir", str(pack),
                    "--out", str(out0), str(out1),
                    "--mode", "stripe",
                    "--split-ratio", "0.50",
                ],
                capture_output=True, text=True,
            )
            self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)

            files = {}
            es_recs = []
            for line in (pack / "exl3.txt").read_text(encoding="utf-8").splitlines():
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if parts[0] == "file":
                    files[int(parts[1])] = line.split(None, 2)[2]
                elif parts[0] == "es":
                    es_recs.append([int(x) for x in parts[1:]])
                elif parts[0] == "e":
                    self.fail("stripe mode must emit es records, not e records")

            self.assertEqual(len(es_recs), len(expected))
            store_bytes = {
                fi: Path(fn).read_bytes() if Path(fn).is_absolute() else (pack.parent / fn).read_bytes()
                for fi, fn in files.items()
            }
            for il, e, f0, off0, f1, off1, split in es_recs:
                blob = expected[(il, e)]
                self.assertEqual(off0 & 4095, 0)
                self.assertEqual(off1 & 4095, 0)
                self.assertEqual(split & 4095, 0)
                self.assertGreater(split, 0)
                self.assertLess(split, len(blob))
                self.assertNotEqual(f0, f1)
                head = store_bytes[f0][off0:off0 + split]
                tail = store_bytes[f1][off1:off1 + (len(blob) - split)]
                self.assertEqual(head + tail, blob)


if __name__ == "__main__":
    unittest.main()
