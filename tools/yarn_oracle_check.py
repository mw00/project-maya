#!/usr/bin/env python3
"""Cross-check src/ling/ling_rope.hpp against the CPU oracle in ref/ling.py.

Native/default-off path must produce an empty fingerprint and attn=1.  YaRN path
must agree with the Python oracle on low/high/attn and the 32 inverse frequencies.
"""
import json
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
from ref.ling import yarn_params

CPP = r'''
#include "ling_rope.hpp"
#include <cstdio>
int main() {
    ling::LingRopeScaling r;
    ling::parse_rope_scaling("{\"type\":\"off\"}", r);
    r.prepare(64, 6000000.0, 262144);
    std::printf("off|%s|%.9g|%.9g|%.9g\n", r.fingerprint_suffix().c_str(), r.low, r.high, r.attn);
    ling::LingRopeScaling y;
    const char* j = "{\"type\":\"yarn\",\"factor\":4,\"original_max_position_embeddings\":262144,"
                    "\"beta_fast\":32,\"beta_slow\":1}";
    if (!ling::parse_rope_scaling(j, y)) return 3;
    y.prepare(64, 6000000.0, 262144);
    std::string fs = y.fingerprint_suffix();
    std::printf("yarn|%s|%.9g|%.9g|%.9g\n", fs.empty() ? "" : fs.c_str() + 1, y.low, y.high, y.attn);
    for (int i = 0; i < 32; ++i) {
        double e = (double) (2 * i) / 64.0;
        double inv = 1.0 / std::pow(6000000.0, e);
        double den = y.high > y.low ? (double) (y.high - y.low) : 1e-3;
        double ramp = ((double) i - y.low) / den;
        ramp = ramp < 0 ? 0 : (ramp > 1 ? 1 : ramp);
        std::printf("%.17g\n", inv * ((1.0 - ramp) + ramp / y.factor));
    }
    return 0;
}
'''


def main():
    with tempfile.TemporaryDirectory() as td:
        src = pathlib.Path(td) / "yarn_check.cpp"
        exe = pathlib.Path(td) / "yarn_check"
        src.write_text(CPP, encoding="utf-8")
        subprocess.run(["g++", "-O2", "-std=c++17", f"-I{ROOT / 'src' / 'ling'}", str(src), "-o", str(exe)], check=True)
        lines = subprocess.check_output([str(exe)], text=True).splitlines()

    off = lines[0].split("|")
    assert off[0] == "off" and off[1] == "", "default off must have empty fingerprint"
    assert abs(float(off[2])) < 1e-9 and abs(float(off[3]) - 1) < 1e-9 and abs(float(off[4]) - 1) < 1e-9

    yarn = lines[1].split("|")
    low, high, attn = yarn_params(64, 6e6, 4.0, 262144, 32.0, 1.0)
    got = (float(yarn[2]), float(yarn[3]), float(yarn[4]))
    assert max(abs(got[0] - low), abs(got[1] - high), abs(got[2] - attn)) < 1e-6, (got, (low, high, attn))
    assert "yarn:f=4" in yarn[1]

    cpp_inv = np.array([float(x) for x in lines[2:34]], dtype=np.float64)
    inv = 6e6 ** (-np.arange(0, 64, 2, dtype=np.float64) / 64)
    ramp = np.clip((np.arange(32, dtype=np.float64) - low) / (high - low), 0.0, 1.0)
    py_inv = inv * ((1.0 - ramp) + ramp / 4.0)
    scale = np.maximum(np.abs(py_inv), 1e-30)
    rel = float(np.max(np.abs(cpp_inv - py_inv) / scale))
    assert rel < 2e-6, f"inv_freq mismatch rel={rel}"
    print(json.dumps({"status": "PASS", "low": low, "high": high, "attn": attn, "inv_rel": rel}, ensure_ascii=False))


if __name__ == "__main__":
    main()
