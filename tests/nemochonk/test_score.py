"""Exercise the teacher-forced scorer on a tiny CPU model and deliberately altered references."""
import argparse
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True)
    parser.add_argument("--maker", required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        model, ids, ref = (work / name for name in ("tiny.gguf", "ids", "ref"))
        subprocess.run([sys.executable, args.maker, model], check=True)
        line = "1 2 3 4 5 6 7\n"
        ids.write_text(line * 2, encoding="ascii")

        def score(kv="q8", block=3, failure=None):
            cmd = [args.engine, "--backend", "cpu", "--model", model, "--ids", ids,
                   "--reference", ref, "--max-context", "7", "--prefill-chunk", str(block), "--kv", kv]
            p = subprocess.run(cmd, capture_output=True, text=True)
            if failure:
                assert p.returncode and failure in p.stderr, (p.returncode, p.stderr)
                return
            assert p.returncode == 0, p.stderr
            return [json.loads(s) for s in p.stdout.splitlines()]

        assert score("f16")[-1]["mean"] == 0
        score("f16", failure="new path")
        a, b, total = score()
        assert a["count"] == b["count"] == 6 and total["count"] == 12
        assert a["chunk"] == 0 and b["chunk"] == 1
        assert 0 < a["mean"] <= a["p99"] == a["max"]
        assert math.isclose(a["mean"], b["mean"]) and math.isclose(a["mean"], total["mean"])
        score(block=4, failure="mismatch")
        ids.write_text(line + line.replace("7", "8"), encoding="ascii")
        score(failure="mismatch")
        ids.write_text(line * 2, encoding="ascii")

        data = ref.read_bytes()
        start = data.index(b"\n") + 1 + len(line)
        ref.write_bytes(data[:start + 1])
        score(failure="short reference")
        ref.write_bytes(data[:-1])
        score(failure="mismatch")
        ref.write_bytes(data + b"x")
        score(failure="trailing")
        # Even the unscored last position must contain finite logits.
        ref.write_bytes(data[:-8] + struct.pack("=f", math.nan) + data[-4:])
        score(failure="non-finite")

        # For any test distribution Q, averaging KL(delta_i || Q) over i
        # yields KL(uniform || Q) + log(vocab). Alter one row of chunk 0.
        vocab = int(data.split(b"\n", 1)[0].split()[-3])

        def altered(row):
            ref.write_bytes(data[:start] + struct.pack(f"={vocab}f", *row) + data[start + vocab * 4:])
            first, second, aggregate = score()
            assert second == b
            assert math.isclose(aggregate["mean"], (first["mean"] + second["mean"]) / 2)
            return first["mean"]

        uniform = altered([0] * vocab)
        point = [altered([10000 if i == j else 0 for j in range(vocab)]) for i in range(vocab)]
        delta = (sum(point) / vocab - uniform) * a["count"]
        assert math.isclose(delta, math.log(vocab), abs_tol=1e-10), delta
        print(f"count={total['count']} mean={total['mean']} KL identity={delta} expected={math.log(vocab)}")


if __name__ == "__main__":
    main()
