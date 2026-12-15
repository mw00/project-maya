import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None

TOOL = Path(__file__).resolve().parent / "calibrate_ahead_pred.py"


def _write_synthetic_myad(path: Path, n_tokens: int = 160, n_embd: int = 64, n_expert: int = 16):
    """Build a synthetic MYAD v1 dump with 3 MoE layers (l0=1..l1=4) where layer l+1's logits
    follow a rotated linear map of layer l's input x so calibrated regression improves over W_raw."""
    rng = np.random.default_rng(20261215)
    l0, l1 = 1, 4

    w_raw = {}
    bias = {}
    w_true_next = {}
    for il in range(l0, l1):
        w_raw[il] = (rng.standard_normal((n_expert, n_embd)) * 0.25).astype(np.float32)
        bias[il] = (rng.standard_normal(n_expert) * 0.05).astype(np.float32)
        w_true_next[il] = (rng.standard_normal((n_expert, n_embd)) * 0.35).astype(np.float32)

    with path.open("wb") as f:
        f.write(struct.pack("<4sIIIII", b"MYAD", 1, l0, l1, n_embd, n_expert))
        for il in range(l0, l1):
            wb = w_raw[il].tobytes()
            bb = bias[il].tobytes()
            f.write(struct.pack("<BBBBIII", 1, 0, 0, 0, 0, len(wb), len(bb)))
            f.write(wb)
            f.write(bb)

        for tok in range(n_tokens):
            x_cur = rng.standard_normal(n_embd).astype(np.float32)
            xs = {l0: x_cur}
            ys = {l0: (x_cur @ w_raw[l0].T).astype(np.float32)}
            for il in range(l0 + 1, l1):
                y_il = (xs[il - 1] @ w_true_next[il - 1].T + 0.05 * rng.standard_normal(n_expert)).astype(np.float32)
                xs[il] = (0.7 * xs[il - 1] + 0.3 * rng.standard_normal(n_embd)).astype(np.float32)
                ys[il] = y_il
            for il in range(l0, l1):
                f.write(struct.pack("<IHH", tok, il, 0))
                f.write(xs[il].astype(np.float16).tobytes())
                f.write(ys[il].astype(np.float16).tobytes())


@unittest.skipIf(np is None, "numpy is required for calibrate_ahead_pred tests")
class CalibrateAheadPredTests(unittest.TestCase):
    def _run_and_verify_myap(self, wtype: str, exp_ggml_type: int, exp_row_bytes: int):
        n_embd, n_expert, depths = 64, 16, 2
        with tempfile.TemporaryDirectory() as td:
            dump = Path(td) / "cal.myad"
            out = Path(td) / f"pred_{wtype}.myap"
            _write_synthetic_myad(dump, n_tokens=160, n_embd=n_embd, n_expert=n_expert)

            res = subprocess.run(
                [
                    sys.executable, str(TOOL),
                    "--dump", str(dump),
                    "--out", str(out),
                    "--depths", str(depths),
                    "--type", wtype,
                    "--val-frac", "0.2",
                ],
                capture_output=True, text=True,
            )
            self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
            self.assertTrue(out.exists())

            raw = out.read_bytes()
            magic, ver, n_layers, n_depths, e_dim, n_exp, gtype, flags = struct.unpack_from("<4sIIIIIII", raw, 0)
            self.assertEqual(magic, b"MYAP")
            self.assertEqual(ver, 1)
            self.assertEqual(n_layers, 4)
            self.assertEqual(n_depths, depths)
            self.assertEqual(e_dim, n_embd)
            self.assertEqual(n_exp, n_expert)
            self.assertEqual(gtype, exp_ggml_type)
            self.assertEqual(flags, 0)

            off = 32
            n_desc = n_layers * n_depths
            present_count = 0
            payload = 0
            exp_w_bytes = exp_row_bytes * n_expert
            exp_b_bytes = n_expert * 4
            for _ in range(n_desc):
                pres, _, _, _, wb, bb = struct.unpack_from("<BBBBII", raw, off)
                off += 12
                if pres:
                    present_count += 1
                    self.assertEqual(wb, exp_w_bytes)
                    self.assertIn(bb, (0, exp_b_bytes))
                    payload += wb + bb
                else:
                    self.assertEqual(wb, 0)
                    self.assertEqual(bb, 0)

            self.assertEqual(present_count, 3)
            self.assertEqual(len(raw), off + payload)

    def test_q8_0_calibration_and_myap_format(self):
        self._run_and_verify_myap("q8_0", 8, (64 // 32) * 34)

    def test_bf16_calibration_and_myap_format(self):
        self._run_and_verify_myap("bf16", 30, 64 * 2)


if __name__ == "__main__":
    unittest.main()
