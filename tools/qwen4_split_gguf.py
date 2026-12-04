"""tools/qwen4_split_gguf.py - a trunk-view GGUF for Qwen4-35B-A3B, from the published Unsloth file.

The published file is llama.cpp's layout: `block_count` 41 (40 trunk layers + the in-file MTP block `blk.40`) and
merged tensors (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`).  maya-qwen4's qwen4exp layout wants the
trunk alone, with those tensors apart.  This tool writes one GGUF that is exactly that:

  * `qwen4exp.block_count` = trunk (block_count - nextn_predict_layers), and `nextn_predict_layers` is dropped;
    `attention.compress_ratios` and `attention.recurrent_layers` are cut to the trunk, so the engine's geometry
    guard reads 40 and every layer keeps its GDN/QSA kind.
  * the merged tensors are split along the output dimension (GGUF ne1) in llama.cpp's order
    (src/models/qwen4exp.cpp `create_merged`): qkv then gate, beta then alpha, down then inject.  A quantized row
    is self-contained - Q8_0/Q5_K/Q4_K/IQ4_XS all block along ne0 - so the parts are byte-exact slices of the
    source rows, not a re-quantization.
  * `blk.<trunk>.*` (the MTP block) and `per_layer_token_embd.weight` (the 20B n-gram table) are left out: the
    former is a separate drafter, the latter is read from the original file with `--ple-gguf`.

    python tools/qwen4_split_gguf.py --gguf model-00001-of-00002.gguf --out model-trunk40.gguf

The output is a normal single-shard GGUF.  Use it as `--native` (and `--native-dense-gguf` where that is wanted);
`--ple-gguf` keeps pointing at the original shard 1 so the PLE table is still found in shard 2.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from strata_gguf import import_gguf  # noqa: E402
gguf = import_gguf()


def merged_splits(meta: dict) -> dict:
    """source name -> [(target name, first row, end row)], the output-dimension ranges llama.cpp fuses."""
    p = "qwen4exp."
    block_count = int(meta[p + "block_count"])
    n_mtp = int(meta.get(p + "nextn_predict_layers", 0) or 0)
    trunk = block_count - n_mtp
    n_embd = int(meta[p + "embedding_length"])
    state = int(meta[p + "ssm.state_size"])
    group = int(meta[p + "ssm.group_count"])
    inner = int(meta[p + "ssm.inner_size"])
    hc = int(meta[p + "hyper_connection.count"])
    lr = int(meta[p + "hyper_connection.low_rank"])
    qkv_w = 2 * state * group + inner
    gate_w = inner
    beta_w = inner // state
    out = {}
    for l in range(trunk):
        b = "blk.%d." % l
        out[b + "attn_qkv_gate.weight"] = [
            (b + "attn_qkv.weight", 0, qkv_w),
            (b + "attn_gate.weight", qkv_w, qkv_w + gate_w),
        ]
        out[b + "ssm_beta_alpha.weight"] = [
            (b + "ssm_beta.weight", 0, beta_w),
            (b + "ssm_alpha.weight", beta_w, 2 * beta_w),
        ]
        out[b + "hc_attn_down_inject.weight"] = [
            (b + "hc_attn_down.weight", 0, lr),
            (b + "hc_attn_inject.weight", lr, lr + hc),
        ]
        out[b + "hc_ffn_down_inject.weight"] = [
            (b + "hc_ffn_down.weight", 0, lr),
            (b + "hc_ffn_inject.weight", lr, lr + hc),
        ]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="the model's shard 1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src = Path(a.gguf)
    r = gguf.GGUFReader(str(src))
    meta = {k: f.contents() for k, f in r.fields.items() if not k.startswith("GGUF.")}
    arch = meta.get("general.architecture")
    if arch != "qwen4exp":
        print("this is %r, not a qwen4exp file" % (arch,))
        return 1
    p = "qwen4exp."
    block_count = int(meta[p + "block_count"])
    n_mtp = int(meta.get(p + "nextn_predict_layers", 0) or 0)
    trunk = block_count - n_mtp
    if n_mtp <= 0:
        print("the file has no in-file MTP block (block_count %d); nothing to cut" % block_count)
    splits = merged_splits(meta)
    drop_prefix = "blk.%d." % trunk

    w = gguf.GGUFWriter(a.out, arch="qwen4exp")
    w.data_alignment = r.alignment
    written = 0
    for key, f in r.fields.items():
        # The output is one shard: split.count / split.no / split.tensors.count of the source would make the
        # engine and the packer look for shards beside it.
        if key.startswith("GGUF.") or key == "general.architecture" or key.startswith("split."):
            continue
        vtype = gguf.GGUFValueType(f.types[0])
        subtype = gguf.GGUFValueType(f.types[1]) if len(f.types) > 1 else None
        val = f.contents()
        if key == p + "block_count":
            val = trunk
        elif key == p + "nextn_predict_layers":
            continue
        elif key in (p + "attention.compress_ratios", p + "attention.recurrent_layers"):
            val = list(val)[:trunk]
        w.add_key_value(key, val, vtype, subtype)

    for t in r.tensors:
        if t.name.startswith(drop_prefix) or t.name == "per_layer_token_embd.weight":
            continue
        data = t.data
        if t.name in splits:
            rows = int(t.shape[1]) if len(t.shape) > 1 else 1
            if rows <= 0:
                print("%s: no output rows" % t.name)
                return 1
            # row_bytes counts BYTES: a quantized tensor's view is already uint8, an F32/BF16 one is not.
            row_bytes = data.nbytes // rows
            flat = data.reshape(-1).view(np.uint8)
            for name, r0, r1 in splits[t.name]:
                part = np.ascontiguousarray(flat[r0 * row_bytes:r1 * row_bytes]).reshape(r1 - r0, row_bytes)
                w.add_tensor(name, part, raw_dtype=t.tensor_type)
                written += 1
        else:
            w.add_tensor(t.name, data, raw_dtype=t.tensor_type)
            written += 1
        if written % 64 == 0:
            print("%d tensors" % written, flush=True)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print("wrote %s: %d tensors, trunk %d (+%d MTP left out), %d splits"
          % (a.out, written, trunk, n_mtp, sum(len(v) for v in splits.values())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
