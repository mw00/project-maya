# SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
"""Opt-in real-weight CPU component checks; see README.md for precision scope."""
import argparse
import json
import math
import os
from pathlib import Path
import struct
import subprocess

NOTICE = "Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya"


def main():
    parser = argparse.ArgumentParser(description=NOTICE)
    parser.add_argument("--driver", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    args = parser.parse_args()
    print(NOTICE, flush=True)
    directory = os.environ.get("MAYA_TEST_DFLASH2_DIR")
    if not directory:
        print("SKIP: set MAYA_TEST_DFLASH2_DIR to an existing DFlash2 checkpoint; no download is performed")
        return 77
    # NumPy is needed only for the explicitly requested real-checkpoint arm.
    import numpy as np

    draft = Path(directory)
    cfg = json.loads((draft / "config.json").read_text())
    args.work.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(args.driver), str(draft), str(args.work)], check=True)
    hidden, head_dim = cfg["hidden_size"], cfg["head_dim"]
    kv_heads = cfg["num_key_value_heads"]
    dc = cfg["dflash_config"]
    taps, group_size = dc["conv_kernel_size"], dc["conv_group_size"]
    groups, block = hidden // group_size, cfg["block_size"]
    required, rotations, diagnostics = [], [], []

    def array(name, shape):
        return np.fromfile(args.work / (name + ".f32"), dtype="<f4").reshape(shape).astype(np.float64)

    def comparison(name, got, expected):
        error = np.abs(got - expected)
        return {"name": name, "elements": int(got.size), "max_abs": float(error.max()),
                "pass": bool(np.isfinite(got).all() and np.isfinite(expected).all()
                             and (error <= 1e-4 + 1e-4 * np.abs(expected)).all())}

    def check(name, got, expected):
        required.append(comparison(name, got, expected))

    def rms(x, weight):
        return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + cfg["rms_norm_eps"]) * weight

    def conv(x, delta, base):
        # A token uses only predecessors in its own draft block. Compute the
        # mathematical sum directly, independently of the native kernel loop.
        x = x.reshape(-1, groups, group_size)
        result = np.zeros_like(x)
        for token in range(len(x)):
            count = min(taps, token % block + 1)
            history = x[token - count + 1:token + 1][::-1]
            weights = base[:count] + delta[token, :count, :, None]
            result[token] = np.sum(weights * history, axis=0)
        return result.reshape(-1, hidden)

    with (draft / "model.safetensors").open("rb") as handle:
        header_bytes = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_bytes))

        def weight(name):
            entry = header[name]
            if entry["dtype"] != "BF16":
                raise ValueError(f"This fixture requires BF16 reference tensors: {name}")
            start, end = entry["data_offsets"]
            handle.seek(8 + header_bytes + start)
            raw = np.frombuffer(handle.read(end - start), dtype="<u2")
            return (raw.astype("<u4") << 16).view("<f4").reshape(entry["shape"]).astype(np.float64)

        features = len(dc["target_layer_ids"]) * hidden
        projected = array("projected", (3, hidden))
        expected = rms(array("taps", (3, features)) @ weight("fc.weight").T, weight("hidden_norm.weight"))
        check("FC_and_hidden_RMSNorm", projected, expected)
        for layer in [0, cfg["num_hidden_layers"] - 1]:
            prefix = f"layers.{layer}.self_attn."
            k = rms((projected[0] @ weight(prefix + "k_proj.weight").T).reshape(kv_heads, head_dim),
                    weight(prefix + "k_norm.weight"))
            v = (projected[0] @ weight(prefix + "v_proj.weight").T).reshape(kv_heads, head_dim)
            k0 = array(f"k_{layer}_0", (kv_heads, head_dim))
            check(f"K_layer{layer}_unrotated", k0, k)
            half = head_dim // 2
            for position in [0, 31, 2047, 2048, 65535]:
                got = array(f"k_{layer}_{position}", (kv_heads, head_dim))
                check(f"V_layer{layer}_pos{position}", array(f"v_{layer}_{position}", v.shape), v)
                angle64 = position * cfg["rope_theta"] ** (-np.arange(half, dtype=np.float64) * 2 / head_dim)
                f64 = np.concatenate((k[:, :half] * np.cos(angle64) - k[:, half:] * np.sin(angle64),
                                      k[:, half:] * np.cos(angle64) + k[:, :half] * np.sin(angle64)), axis=-1)
                diagnostics.append(comparison(f"K_layer{layer}_pos{position}_strict_F64", got, f64))
                # The native CPU contract rounds exponent, frequency, angle and
                # sin/cos to F32. Use the independently checked position-zero K
                # to isolate rotation from projection/norm accumulation.
                angle32 = []
                for p in range(half):
                    exponent = np.float32(p) * np.float32(-2.0 / head_dim)
                    frequency = np.float32(math.pow(float(cfg["rope_theta"]), float(exponent)))
                    angle32.append(np.float32(np.float32(position) * frequency))
                cs = np.array([math.cos(float(a)) for a in angle32], dtype=np.float32)
                sn = np.array([math.sin(float(a)) for a in angle32], dtype=np.float32)
                row = k0.astype(np.float32)
                f32 = np.concatenate((row[:, :half] * cs - row[:, half:] * sn,
                                      row[:, half:] * cs + row[:, :half] * sn), axis=-1)
                exact = f32.tobytes() == got.astype(np.float32).tobytes()
                rotations.append({"layer": layer, "position": position, "F32_bit_equal": exact})
            for kind in ["attn", "mlp"]:
                suffix = f"{layer}_{kind}"
                prefix = f"layers.{layer}." + ("attention_conv" if kind == "attn" else "mlp_conv") + "."
                x, z = array("x_" + suffix, (2 * block, hidden)), array("z_" + suffix, (2 * block, hidden))
                coeff = (x @ weight(prefix + "kernel_projection.weight").T).reshape(2 * block, 2, taps, groups)
                base = weight(prefix + "base_kernel").reshape(2, taps, groups, group_size)
                check("coeff_" + suffix, array("coeff_" + suffix, coeff.shape), coeff)
                check("prepare_" + suffix, array("prepare_" + suffix, x.shape), conv(x, coeff[:, 0], base[0]))
                native_coeff = array("coeff_" + suffix, coeff.shape)
                check("finish_" + suffix, array("finish_" + suffix, z.shape), conv(z, native_coeff[:, 1], base[1]))
    passed = all(x["pass"] for x in required) and all(x["F32_bit_equal"] for x in rotations)
    result = {"required_F64_checks": required, "required_F32_rotation_guards": rotations,
              "strict_F64_rotation_diagnostics": diagnostics,
              "required_checks_pass": passed, "atol": 1e-4, "rtol": 1e-4,
              "scope": "CPU components using existing BF16 weights; no target-model generation or GPU backend",
              "precision_note": "Strict F64 rotation failures remain failures in diagnostics; required CPU rotation uses its documented F32 contract."}
    (args.work / "RESULTS.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"required_checks_pass": passed, "required_F64_checks": len(required),
                      "required_F32_rotation_guards": len(rotations),
                      "strict_F64_rotation_diagnostic_failures": sum(not x["pass"] for x in diagnostics)}))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
