"""tools/mtp_from_gguf.py - the MTP draft layer's runtime files (what tools/mtp_rt.py writes) straight from a qwen4exp
GGUF that ships its NextN block (e.g. Qwen4-35B-A3B's blk.40).

    python tools/mtp_from_gguf.py --gguf <model>.gguf --out <pack>/mtp

The block's tensors are dequantized (gguf-py) and written as the drafter reads them (src/core/mtp.cpp):
  experts.bin   resident routed experts: Qwen3.8's planar Q2_0 blobs, or Q8_0 [gate | up | down] per expert
  dense.bin     the projections as Q8_0, the hyper-connection and router weights as BF16, the norms as F32
  dense.txt     one line per tensor: name kind rows cols offset bytes
  geometry.gguf metadata from the draft GGUF and its runtime expert layout

The GGUF holds the trunk's norms with the Gemma "+1" already applied (llama.cpp's converter); the NextN block's two
input norms (enorm, hnorm) are taken as stored too (--input-norms-plus-one adds it, for a file that kept the raw
gammas).  eh_proj is [embedding | hidden] along its input (--eh-order hidden-first for the other order).
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import add_gguf_py  # noqa: E402
add_gguf_py()
import gguf  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

from iq_pack import qwen_row_slices  # noqa: E402
from mtp_rt import H as PLANAR_H, FF as PLANAR_FF, blob_of, q8_0  # noqa: E402


def q2_0(w: np.ndarray) -> np.ndarray:
    """tools/mtp_pack.py's Q2_0 (64-value blocks, grid {-1,0,1,2} x d, the scale chosen per block for the least squared
    error) - kept here so this tool needs no BF16 checkpoint."""
    x = w.reshape(-1, 64).astype(np.float32)
    amax = np.abs(x).max(axis=1, keepdims=True)
    best_err = np.full((x.shape[0], 1), np.inf, dtype=np.float32)
    best_d = np.zeros_like(amax)
    for f in np.linspace(0.5, 1.0, 17, dtype=np.float32):
        d = amax * f
        inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
        q = np.clip(np.rint(x * inv), -1, 2)
        err = ((q * d - x) ** 2).sum(axis=1, keepdims=True)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_d = np.where(better, d, best_d)
    d16 = best_d.astype(np.float16)
    d = d16.astype(np.float32)
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
    codes = (np.clip(np.rint(x * inv), -1, 2) + 1).astype(np.uint8)
    c = codes.reshape(-1, 16, 4)
    packed = (c[:, :, 0] | (c[:, :, 1] << 2) | (c[:, :, 2] << 4) | (c[:, :, 3] << 6)).astype(np.uint8)
    out = np.empty((x.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.reshape(-1)


def bf16(x: np.ndarray) -> bytes:
    """float32 -> BF16, round to nearest even."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16).tobytes()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="the model's GGUF (the shard holding the NextN block)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--eh-order", choices=("emb-first", "hidden-first"), default="emb-first")
    ap.add_argument("--input-norms-plus-one", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    r = gguf.GGUFReader(a.gguf)
    arch = r.fields["general.architecture"].contents()
    metadata = {k: f.contents() for k, f in r.fields.items() if k.startswith(arch + ".")}
    nextn = metadata.get(arch + ".nextn_predict_layers")
    blocks = metadata.get(arch + ".block_count", 0)
    if arch != "qwen4exp" or nextn != 1 or blocks <= 1:
        print(f"{a.gguf}: expected one qwen4exp NextN block (architecture {arch}, nextn_predict_layers {nextn})")
        return 2
    b = blocks - nextn
    def dim(key):
        return int(metadata[f"{arch}.{key}"])

    h, ff, ne = dim("embedding_length"), dim("expert_feed_forward_length"), dim("expert_count")
    hc, lr = dim("hyper_connection.count"), dim("hyper_connection.low_rank")
    nh, nkv, hd = dim("attention.head_count"), dim("attention.head_count_kv"), dim("attention.key_length")
    if h % 32 or ff % 32 or ff != dim("expert_shared_feed_forward_length") or not 1 <= dim("expert_used_count") <= ne:
        raise ValueError(f"{a.gguf}: incompatible draft expert dimensions")
    planar = (h, ff) == (PLANAR_H, PLANAR_FF)
    prefix = f"blk.{b}."
    metadata["general.architecture"] = arch
    tensors = {}
    for t in r.tensors:
        if not t.name.startswith(prefix):
            continue
        data = np.asarray(t.data)
        shape = tuple(map(int, reversed(t.shape)))
        slices = qwen_row_slices(t.name, t.shape, metadata)
        views = [(name, data[start:end], (end - start, shape[1])) for name, start, end in slices]
        for name, view, dims in views or [(t.name, data, shape)]:
            short = name[len(prefix):]
            if short in tensors:
                raise ValueError(f"duplicate MTP tensor {name}")
            tensors[short] = (view, t.tensor_type, dims)

    def tensor(name, shape):
        data, kind, actual = tensors[name + ".weight"]
        if name == "ffn_gate_inp_shexp" and actual == (1, h):
            return data[0], kind
        if actual != shape:
            raise ValueError(f"{prefix}{name}.weight: shape {actual}, expected {shape} (row-major)")
        return data, kind

    def encoded(data, source, kind, plus=0.0):
        if source.name.lower() == kind and not plus and not (planar and kind == "q8_0"):
            return data.tobytes()
        values = dequantize(data, source)
        if kind == "q8_0":
            return q8_0(values)
        if kind == "bf16":
            return bf16(values)
        return (values + plus).astype(np.float32).tobytes()

    gu_shape, down_shape = (ne, ff, h), (ne, h, ff)
    experts = [tensor("ffn_" + role + "_exps", shape)
               for role, shape in (("gate", gu_shape), ("up", gu_shape), ("down", down_shape))]
    hc_dim = hc*h
    dense = [
        ("pre_fc_norm_embedding", "f32", "nextn.enorm", (h,)),
        ("pre_fc_norm_hidden", "f32", "nextn.hnorm", (hc_dim,)),
        ("self_attn.q_proj", "q8_0", "attn_q", (2*nh*hd, h)),
        ("self_attn.k_proj", "q8_0", "attn_k", (nkv*hd, h)),
        ("self_attn.v_proj", "q8_0", "attn_v", (nkv*hd, h)),
        ("self_attn.o_proj", "q8_0", "attn_output", (h, nh*hd)),
        ("self_attn.q_norm", "f32", "attn_q_norm", (hd,)),
        ("self_attn.k_norm", "f32", "attn_k_norm", (hd,)),
    ]
    for target, source in [("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn"),
                           ("hyper_connection_mixer", "nextn.hc_head")]:
        dense.extend([(target + ".hc_norm", "f32", source + "_norm", (hc_dim,)),
                      (target + ".input_mix_weight_down", "bf16", source + "_down", (lr, hc_dim)),
                      (target + ".input_mix_weight_up", "bf16", source + "_up", (hc_dim, lr))])
        if target != "hyper_connection_mixer":
            dense.append((target + ".block_inject_weight", "bf16", source + "_inject", (hc, hc_dim)))
    dense.extend([("mlp.gate", "bf16", "ffn_gate_inp", (ne, h)),
                  ("mlp.shared_expert.gate_proj", "q8_0", "ffn_gate_shexp", (ff, h)),
                  ("mlp.shared_expert.up_proj", "q8_0", "ffn_up_shexp", (ff, h)),
                  ("mlp.shared_expert.down_proj", "q8_0", "ffn_down_shexp", (h, ff)),
                  ("mlp.shared_expert_gate", "bf16", "ffn_gate_inp_shexp", (h,))])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        staging = Path(tmp)
        lines = []
        with (staging / "dense.bin").open("wb") as f:
            def put(name, kind, shape, raw):
                rows, cols = (1, *shape) if len(shape) == 1 else shape
                f.write(b"\0" * (-f.tell() % 256))
                lines.append(f"{name}.weight {kind} {rows} {cols} {f.tell()} {len(raw)}")
                f.write(raw)

            eh, source = tensor("nextn.eh_proj", (h, 2*h))
            if source.name != "Q8_0":
                eh, source = dequantize(eh, source), gguf.GGMLQuantizationType.F32
            left, right = np.split(eh, 2, axis=1)
            if a.eh_order == "hidden-first":
                left, right = right, left
            for name, view in (("fc_embedding", left), ("fc_hidden", right)):
                put(name, "q8_0", (h, h), encoded(view, source, "q8_0"))
            for name, kind, src, shape in dense:
                data, source = tensor(src, shape)
                plus = float(a.input_norms_plus_one and src in ("nextn.hnorm", "nextn.enorm"))
                put(name, kind, shape, encoded(data, source, kind, plus))
            off = f.tell()
        (staging / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        with (staging / "experts.bin").open("wb") as f:
            for e in range(ne):
                if planar:
                    gate, up, down = [dequantize(data[e], source) for data, source in experts]
                    gu = q2_0(np.concatenate([gate, up])).reshape(2*ff, -1)
                    f.write(blob_of(gu, q2_0(down).reshape(h, -1)))
                else:
                    for data, source in experts:
                        f.write(encoded(data[e], source, "q8_0"))
                if (e + 1) % 128 == 0:
                    print(f"  experts {e + 1}/{ne} ({time.time() - t0:.0f} s)", flush=True)
        writer = gguf.GGUFWriter(staging / "geometry.gguf", arch)
        for name, value in metadata.items():
            if name.startswith(arch + "."):
                field = r.fields[name]
                writer.add_key_value(name, value, field.types[0], sub_type=field.types[-1])
        writer.add_string("maya.mtp.expert_layout", "q2_0-planar" if planar else "q8_0")
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.close()
        for name in ("experts.bin", "dense.bin", "geometry.gguf", "dense.txt"):
            (staging / name).replace(out / name)
    print(f"MTP draft layer from blk.{b} of {Path(a.gguf).name}: experts.bin {(out / 'experts.bin').stat().st_size} B, "
          f"dense.bin {off} B, {len(lines)} tensors -> {out} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
