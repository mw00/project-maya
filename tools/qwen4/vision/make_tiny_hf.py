#!/usr/bin/env python3
# Project Maya - qwen4moe
# Specification: llama.cpp PR #33626 (commit c1ba741d), MIT
#
# make_tiny_hf.py: tiny random Hugging Face checkpoints holding the Qwen3-VL vision tower of a Qwen4 MoE model
# (HF class Qwen4MoeForConditionalGeneration), as the PR's converter reads them, and their conversion into tiny
# mmproj GGUFs with that converter (convert_hf_to_gguf.py --mmproj; conversion/qwen4exp.py exports the tower
# through Qwen4ExpVisionModel(Qwen3VLVisionModel), conversion/qwen3vl.py, and MmprojModel in conversion/base.py).
#
#   q4vis-tiny       no deepstack layers; the merger is 64 wide, the n_embd of the tiny text model q4tiny-full
#                    (tools/qwen4/make_tiny_gguf.py), so llama.cpp runs the pair end to end
#   q4vis-deepstack  the same tower plus two deepstack mergers (deepstack_visual_indexes [1, 2]); its mmproj is
#                    64 * (1 + 2) = 192 wide, and llama.cpp c1ba741d refuses it with any qwen4exp model (plan 2.2c)
#
# Both share every tower tensor (same seeds), so the deepstack file is the tiny one plus the deepstack mergers.
# A checkpoint holds config.json (vision_config and the text_config fields the converter reads), preprocessor_config
# .json (image_mean/image_std) and model.safetensors with the model.visual.* tensors in BF16, as the real checkpoints
# store them. The text tensors are not included: --mmproj skips them, and the tiny text model comes from
# make_tiny_gguf.py.
#
# Determinism: every tensor comes from make_tiny_gguf.py's generator (splitmix64 seeded with FNV-1a-64 of
# "q4vis/<HF tensor name>", Irwin-Hall values scaled in float64, rounded to float32), then rounded to BF16 (nearest
# even). The safetensors files are written here byte for byte (sorted names, no metadata beyond "format": "pt").
"""Tiny Qwen3-VL vision checkpoints for Qwen4 and their mmproj GGUFs.

    make_tiny_hf.py [--out DIR] [--variant NAME|all]
                    [--convert LLAMA_CPP_DIR [--python PY] [--gguf-out DIR]]
                    [--manifest FILE] [--check FILE]

--out       where the checkpoints go (DIR/<variant>/), default bench/qwen4moe/hf (gitignored).
--convert   runs LLAMA_CPP_DIR/convert_hf_to_gguf.py <checkpoint> --mmproj --outtype f32 --outfile
            <gguf-out>/mmproj-<variant>-f32.gguf with --python (a Python with the converter's requirements, torch
            included; default: this interpreter). --gguf-out defaults to tests/maya-core/vision.
--manifest  writes the checkpoint and GGUF sha256s, the tower geometry and the test bars (BARS) as JSON
            (tests/maya-core/vision/manifest.json).
--check     compares the files just written with such a manifest (exit 4 on any difference).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from tools.qwen4 import make_tiny_gguf as T  # noqa: E402  (the seeded generator: fnv1a64, bell)

GENERATOR = "tools/qwen4/vision/make_tiny_hf.py"
GENERATOR_VERSION = 1
SEED_PREFIX = "q4vis"
DEFAULT_OUT = "bench/qwen4moe/hf"
DEFAULT_GGUF_OUT = "tests/maya-core/vision"

# The text model the tower feeds (tests/maya-core/tiny_manifest.json, variant q4tiny-full) and the tiny vocabulary's
# special ids (tools/qwen4/tiny_bpe.py: the Qwen3.5 special tokens from id 556).
TEXT_PARTNER = "q4tiny-full"
TEXT_N_EMBD = 64
TEXT_RMS_EPS = 1e-6
TEXT_VOCAB = 640
VISION_START_ID = 565
VISION_END_ID = 566
IMAGE_TOKEN_ID = 568
VIDEO_TOKEN_ID = 569

# The tower. Real Qwen3-VL: depth 27, hidden 1152, 16 heads (head 72), intermediate 4304, patch 16, 2304 position
# embeddings (48 x 48), deepstack [8, 16, 24]. Here: 2 heads of 24 (vision M-RoPE sections of 6), patch 4, so that a
# picture at mtmd's 4096-token maximum is 544 x 472 pixels and its resized bytes can be committed (the token
# counts, the position-embedding grid and the attention sizes do not depend on the patch size).
TOWER = {
    "depth": 3,
    "hidden_size": 48,
    "num_heads": 2,
    "intermediate_size": 112,
    "patch_size": 4,
    "temporal_patch_size": 2,
    "spatial_merge_size": 2,
    "in_channels": 3,
    "num_position_embeddings": 256,  # a 16 x 16 grid
    "out_hidden_size": TEXT_N_EMBD,
    "hidden_act": "gelu_pytorch_tanh",
    "initializer_range": 0.02,
}

# Per-channel normalisation that is not 0.5 (Qwen2-VL's CLIP values; Qwen3-VL ships 0.5), so a tower that ignores
# clip.vision.image_mean / image_std fails its test.
IMAGE_MEAN = [0.48145466, 0.4578275, 0.40821073]
IMAGE_STD = [0.26862954, 0.26130258, 0.27577711]

VARIANTS = {
    "q4vis-tiny": {"deepstack_visual_indexes": []},
    "q4vis-deepstack": {"deepstack_visual_indexes": [1, 2]},
}

# The bars of tests/maya-core/test_vision.cpp against the libmtmd goldens (plan section 5: the test manifest holds every
# number, each justified once by a measured run). A relative error is max |ours - libmtmd's| / max |libmtmd's| over
# one record (or the rows compared). "measured" is the worst value of the run that set the bar (q4tiny-full and
# q4vis-tiny, goldens of c1ba741d); test_vision prints the current values. Exact, without a bar: the sizes nx x ny,
# the token grids, the resized RGB bytes, the positions, and the GELU table (all 37376 F16 inputs in (-10, 10) equal
# to libggml-cpu's, checked once; the test checks every probed GELU pair and the one FMA-dependent entry).
BARS = {
    "act_early": {
        "bar": 1e-5, "measured": 4.5e-7,
        "what": "probed activations before the first GELU (patch_bias to ffn_up_b-0), every case: nothing is rounded "
                "to F16 there but the pixels, which are the same bytes, so only the float order differs",
    },
    "act": {
        "bar": 1e-3, "measured": 3.9e-4,
        "what": "probed activations from the first GELU on, every case: llama.cpp's GELU is an F16 table, and an "
                "input within float noise of an F16 rounding boundary rounds the other way there and steps the "
                "output by one F16 ulp (worst: large, the merger's ffn_gelu)",
    },
    "embd": {
        "bar": 1e-3, "measured": 1.8e-4,
        "what": "output embeddings, every case, carrying those GELU steps (worst: nonsquare)",
    },
    "gelu_input": {
        "bar": 1e-5, "measured": 2.2e-7,
        "what": "forced mode, case nonsquare: every GELU input against libmtmd's (chunk0.gelu_in.*), forced or not",
    },
    "forced": {
        "bar": 1e-5, "measured": 2.9e-7,
        "what": "forced mode, case nonsquare: the tower takes libmtmd's GELU input where the two give different F16 "
                "table entries (plan section 5's forced selection at near-ties); probed activations and embeddings",
    },
    "logits": {
        "bar": 1e-4, "measured": 2.8e-6,
        "what": "e2e logits on q4tiny-full through q4_ref (F32 weights, F32 cache: plan section 5's 1e-4), before "
                "and after the picture, with libmtmd's picture rows and with the tower's forced rows",
    },
    "logits_tower": {
        "bar": 1e-3, "measured": 3.8e-4,
        "what": "e2e logits after the picture with the tower's own (unforced) rows: their GELU steps, carried by the "
                "text model",
    },
    "top1_margin": {
        "bar": 1e-3, "measured": 8.3e-3,
        "what": "top-1 must agree on every e2e row where libmtmd's top-1 / top-2 margin is above the bar (plan "
                "section 5); measured: the smallest margin of the 23 rows",
    },
}


def vision_config(variant: str) -> dict:
    cfg = dict(TOWER)
    cfg["deepstack_visual_indexes"] = list(VARIANTS[variant]["deepstack_visual_indexes"])
    cfg["model_type"] = "qwen4_moe_vision"
    return cfg


def config_json(variant: str) -> dict:
    # model_type is unknown to transformers 4.57.6, so the converter reads config.json as it is (base.py
    # load_hparams), as it does for a real Qwen4 download with that version
    return {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "image_token_id": IMAGE_TOKEN_ID,
        "video_token_id": VIDEO_TOKEN_ID,
        "vision_start_token_id": VISION_START_ID,
        "vision_end_token_id": VISION_END_ID,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": TEXT_N_EMBD,
            "rms_norm_eps": TEXT_RMS_EPS,
            "vocab_size": TEXT_VOCAB,
        },
        "vision_config": vision_config(variant),
    }


def preprocessor_config_json() -> dict:
    f = TOWER["patch_size"] * TOWER["spatial_merge_size"]
    return {
        "image_processor_type": "Qwen2VLImageProcessorFast",
        "image_mean": IMAGE_MEAN,
        "image_std": IMAGE_STD,
        "patch_size": TOWER["patch_size"],
        "temporal_patch_size": TOWER["temporal_patch_size"],
        "merge_size": TOWER["spatial_merge_size"],
        # the HF processor's 64..16384 tokens at this factor; mtmd does not read them (it uses 8..4096 tokens)
        "size": {"shortest_edge": 64 * f * f, "longest_edge": 16384 * f * f},
    }


def tensor_specs(variant: str) -> list[tuple[str, tuple[int, ...], str, float]]:
    """(HF name, torch shape, kind, scale); kind: linear (std scale/sqrt(fan-in)), bias, norm_w, norm_b, embd."""
    H = TOWER["hidden_size"]
    F = TOWER["intermediate_size"]
    P = TOWER["patch_size"]
    TP = TOWER["temporal_patch_size"]
    C = TOWER["in_channels"]
    M = TOWER["spatial_merge_size"]
    O = TOWER["out_hidden_size"]
    HM = H * M * M
    v = "model.visual."
    out: list[tuple[str, tuple[int, ...], str, float]] = []
    out.append((v + "patch_embed.proj.weight", (H, C, TP, P, P), "linear", 1.0))
    out.append((v + "patch_embed.proj.bias", (H,), "bias", 0.1))
    out.append((v + "pos_embed.weight", (TOWER["num_position_embeddings"], H), "embd", 0.5))
    for i in range(TOWER["depth"]):
        b = f"{v}blocks.{i}."
        out += [
            (b + "norm1.weight", (H,), "norm_w", 0.1),
            (b + "norm1.bias", (H,), "norm_b", 0.1),
            (b + "attn.qkv.weight", (3 * H, H), "linear", 1.0),
            (b + "attn.qkv.bias", (3 * H,), "bias", 0.05),
            (b + "attn.proj.weight", (H, H), "linear", 1.0),
            (b + "attn.proj.bias", (H,), "bias", 0.05),
            (b + "norm2.weight", (H,), "norm_w", 0.1),
            (b + "norm2.bias", (H,), "norm_b", 0.1),
            (b + "mlp.linear_fc1.weight", (F, H), "linear", 1.0),
            (b + "mlp.linear_fc1.bias", (F,), "bias", 0.05),
            (b + "mlp.linear_fc2.weight", (H, F), "linear", 1.0),
            (b + "mlp.linear_fc2.bias", (H,), "bias", 0.05),
        ]
    # the main merger normalises each patch (hidden wide) before the 2x2 merge
    out += [
        (v + "merger.norm.weight", (H,), "norm_w", 0.1),
        (v + "merger.norm.bias", (H,), "norm_b", 0.1),
        (v + "merger.linear_fc1.weight", (HM, HM), "linear", 1.0),
        (v + "merger.linear_fc1.bias", (HM,), "bias", 0.05),
        (v + "merger.linear_fc2.weight", (O, HM), "linear", 1.0),
        (v + "merger.linear_fc2.bias", (O,), "bias", 0.05),
    ]
    # deepstack mergers normalise after the merge (use_postshuffle_norm)
    for j, _ in enumerate(VARIANTS[variant]["deepstack_visual_indexes"]):
        d = f"{v}deepstack_merger_list.{j}."
        out += [
            (d + "norm.weight", (HM,), "norm_w", 0.1),
            (d + "norm.bias", (HM,), "norm_b", 0.1),
            (d + "linear_fc1.weight", (HM, HM), "linear", 1.0),
            (d + "linear_fc1.bias", (HM,), "bias", 0.05),
            (d + "linear_fc2.weight", (O, HM), "linear", 1.0),
            (d + "linear_fc2.bias", (O,), "bias", 0.05),
        ]
    return out


def tensor_values(name: str, shape: tuple[int, ...], kind: str, scale: float) -> np.ndarray:
    seed = T.fnv1a64(f"{SEED_PREFIX}/{name}")
    if kind == "linear":
        fan_in = int(np.prod(shape[1:], dtype=np.int64))
        return T.bell(seed, shape, scale / math.sqrt(fan_in))
    if kind in ("bias", "norm_b", "embd"):
        return T.bell(seed, shape, scale)
    if kind == "norm_w":
        return T.bell(seed, shape, scale, 1.0)
    raise ValueError(kind)


def to_bf16_bits(a: np.ndarray) -> np.ndarray:
    """float32 -> BF16 bit patterns, rounding to nearest even (no NaN or Inf here)."""
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32).astype(np.uint64)
    r = (u + np.uint64(0x7FFF) + ((u >> np.uint64(16)) & np.uint64(1))) >> np.uint64(16)
    return r.astype(np.uint16)


def write_safetensors(path: str, tensors: dict[str, np.ndarray]) -> None:
    """tensors: name -> BF16 bits (uint16), written in sorted name order."""
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    blobs = []
    off = 0
    for name in sorted(tensors):
        bits = tensors[name]
        data = bits.astype("<u2").tobytes()
        header[name] = {"dtype": "BF16", "shape": list(bits.shape), "data_offsets": [off, off + len(data)]}
        blobs.append(data)
        off += len(data)
    hjson = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hjson += b" " * ((8 - len(hjson) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hjson)))
        f.write(hjson)
        for b in blobs:
            f.write(b)


def write_json(path: str, obj: dict) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_checkpoint(out_root: str, variant: str) -> dict:
    d = os.path.join(out_root, variant)
    os.makedirs(d, exist_ok=True)
    specs = tensor_specs(variant)
    tensors = {name: to_bf16_bits(tensor_values(name, shape, kind, scale)) for name, shape, kind, scale in specs}
    st = os.path.join(d, "model.safetensors")
    write_safetensors(st, tensors)
    write_json(os.path.join(d, "config.json"), config_json(variant))
    write_json(os.path.join(d, "preprocessor_config.json"), preprocessor_config_json())
    n_params = int(sum(int(np.prod(s, dtype=np.int64)) for _, s, _, _ in specs))
    print(f"{variant}: {len(specs)} tensors, {n_params} params, model.safetensors sha256 {sha256_file(st)}")
    return {"dir": d, "safetensors": st, "n_tensors": len(specs), "n_params": n_params}


def gguf_name(variant: str) -> str:
    return f"mmproj-{variant}-f32.gguf"


def convert(info: dict, variant: str, llama_dir: str, python: str, gguf_out: str) -> str:
    os.makedirs(gguf_out, exist_ok=True)
    out = os.path.join(gguf_out, gguf_name(variant))
    cmd = [python, os.path.join(llama_dir, "convert_hf_to_gguf.py"), info["dir"],
           "--mmproj", "--outtype", "f32", "--outfile", out]
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode != 0:
        sys.stdout.write(r.stdout)
        raise SystemExit(f"convert_hf_to_gguf.py failed for {variant} (exit {r.returncode})")
    print(f"{variant}: {out}, {os.path.getsize(out)} bytes, sha256 {sha256_file(out)}")
    return out


def manifest_entry(variant: str, info: dict, gguf: str | None) -> dict:
    e = {
        "checkpoint": {
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "safetensors_sha256": sha256_file(info["safetensors"]),
            "safetensors_size": os.path.getsize(info["safetensors"]),
            "n_tensors": info["n_tensors"],
            "n_params": info["n_params"],
            "dtype": "BF16",
        },
        "vision_config": vision_config(variant),
        "image_mean": IMAGE_MEAN,
        "image_std": IMAGE_STD,
        "n_deepstack": len(VARIANTS[variant]["deepstack_visual_indexes"]),
        "mmproj_width": TEXT_N_EMBD * (1 + len(VARIANTS[variant]["deepstack_visual_indexes"])),
        "llama_cpp_expect": "load with q4tiny-full" if not VARIANTS[variant]["deepstack_visual_indexes"]
                            else "refused with q4tiny-full (mmproj width 192 != n_embd 64)",
    }
    if gguf:
        e["mmproj"] = {"file": os.path.basename(gguf), "type": "F32", "sha256": sha256_file(gguf),
                       "size": os.path.getsize(gguf)}
    return e


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--variant", default="all", choices=["all", *VARIANTS])
    ap.add_argument("--convert", metavar="LLAMA_CPP_DIR")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--gguf-out", default=DEFAULT_GGUF_OUT)
    ap.add_argument("--manifest", metavar="FILE")
    ap.add_argument("--check", metavar="FILE")
    args = ap.parse_args(argv)

    variants = list(VARIANTS) if args.variant == "all" else [args.variant]
    entries: dict[str, dict] = {}
    for v in variants:
        info = write_checkpoint(args.out, v)
        gguf = convert(info, v, args.convert, args.python, args.gguf_out) if args.convert else None
        entries[v] = manifest_entry(v, info, gguf)

    status = 0
    if args.check:
        with open(args.check, encoding="utf-8") as f:
            ref = json.load(f)["variants"]
        for v, e in entries.items():
            r = ref.get(v)
            same = r is not None and r["checkpoint"]["safetensors_sha256"] == e["checkpoint"]["safetensors_sha256"]
            if same and "mmproj" in e:
                same = r.get("mmproj", {}).get("sha256") == e["mmproj"]["sha256"]
            print(f"  check {v:24s} {'same' if same else 'DIFFERENT'}")
            if not same:
                status = 4

    if args.manifest:
        doc = {
            "generator": GENERATOR,
            "generator_version": GENERATOR_VERSION,
            "specification": "llama.cpp PR #33626 (commit c1ba741d)",
            "converter": "convert_hf_to_gguf.py --mmproj --outtype f32 (conversion/qwen4exp.py Qwen4ExpVisionModel)",
            "determinism": "splitmix64 per tensor, seed = FNV-1a-64('q4vis/<HF tensor name>'); Irwin-Hall values "
                           "scaled in float64, rounded to float32, then to BF16 (nearest even)",
            "text_partner": {"variant": TEXT_PARTNER, "n_embd": TEXT_N_EMBD,
                             "image_token_id": IMAGE_TOKEN_ID, "vision_start_id": VISION_START_ID,
                             "vision_end_id": VISION_END_ID},
            "variants": entries,
            "bars": BARS,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.manifest)), exist_ok=True)
        write_json(args.manifest, doc)
        print(f"manifest: {args.manifest}")
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
