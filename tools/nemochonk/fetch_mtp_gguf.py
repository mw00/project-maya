#!/usr/bin/env python3
"""Download only the mtp_* weights (~1.88 GB) from mistralai/NemoChonk-Nano-95B-A7B-Preview via HTTP Range
requests and write a matching sidecar mtp-*.gguf beside a NemoChonk trunk GGUF.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import struct
import sys
import urllib.request

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "qwen4"))
from q4gguf import GGUFReader, GGUFWriter, INT32, STRING  # noqa: E402

REPO_BASE = "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/resolve/main"
SHARDS = (
    "consolidated-00001-of-00004.safetensors",
    "consolidated-00003-of-00004.safetensors",
    "consolidated-00004-of-00004.safetensors",
)


def http_range(url: str, start: int, end_inclusive: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end_inclusive}"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    want = end_inclusive - start + 1
    if len(data) != want:
        raise RuntimeError(f"Short read from {url} [{start}..{end_inclusive}]: got {len(data)}, want {want}")
    return data


def read_safetensors_header(shard: str) -> tuple[int, dict]:
    url = f"{REPO_BASE}/{shard}"
    hlen = struct.unpack("<Q", http_range(url, 0, 7))[0]
    hdr = json.loads(http_range(url, 8, 8 + hlen - 1))
    return 8 + hlen, hdr


def coalesce_ranges(items: list[tuple[str, int, int]], max_gap: int = 1024 * 1024) -> list[tuple[int, int, list[tuple[str, int, int]]]]:
    if not items:
        return []
    items_sorted = sorted(items, key=lambda x: x[1])
    groups: list[tuple[int, int, list[tuple[str, int, int]]]] = []
    cur_s, cur_e, cur_list = items_sorted[0][1], items_sorted[0][2], [items_sorted[0]]
    for name, s, e in items_sorted[1:]:
        if s - cur_e <= max_gap:
            cur_e = max(cur_e, e)
            cur_list.append((name, s, e))
        else:
            groups.append((cur_s, cur_e, cur_list))
            cur_s, cur_e, cur_list = s, e, [(name, s, e)]
    groups.append((cur_s, cur_e, cur_list))
    return groups


def fetch_mtp_tensors() -> dict[str, tuple[str, list[int], bytes]]:
    out: dict[str, tuple[str, list[int], bytes]] = {}
    for shard in SHARDS:
        data_base, hdr = read_safetensors_header(shard)
        url = f"{REPO_BASE}/{shard}"
        wanted = []
        meta = {}
        for k, v in hdr.items():
            if k == "__metadata__" or not k.startswith("mtp_") or k.endswith(".qscale_weight"):
                continue
            s, e = v["data_offsets"]
            wanted.append((k, data_base + s, data_base + e))
            meta[k] = (v["dtype"], v["shape"])
        groups = coalesce_ranges(wanted)
        total_mb = sum(e - s for s, e, _ in groups) / 1e6
        print(f"Fetching {len(wanted)} MTP tensors from {shard} in {len(groups)} request(s) ({total_mb:.1f} MB)...",
              flush=True)
        for gs, ge, glist in groups:
            chunk = http_range(url, gs, ge - 1)
            for name, s, e in glist:
                dt, sh = meta[name]
                out[name] = (dt, sh, chunk[s - gs : e - gs])
    return out


def to_f32(item: tuple[str, list[int], bytes]) -> np.ndarray:
    dtype, shape, raw = item
    if dtype == "BF16":
        u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        return u.view("<f4").reshape(shape).copy()
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape).copy()
    raise ValueError(f"Unsupported dtype {dtype}")


def quantize_q8_0(arr: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    rows, cols = arr.shape
    assert cols % 32 == 0, f"Q8_0 cols must be multiple of 32, got {cols}"
    nb = cols // 32
    x = arr.reshape(rows, nb, 32)
    amax = np.max(np.abs(x), axis=2)
    d = (amax / 127.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    inv_d = np.where(d_f32 > 0.0, 1.0 / d_f32, 0.0)
    q = np.clip(np.rint(x * inv_d[:, :, None]), -127, 127).astype(np.int8)
    out = np.empty((rows, nb, 34), dtype=np.uint8)
    out[:, :, :2] = d.view("<u1").reshape(rows, nb, 2)
    out[:, :, 2:] = q.view(np.uint8)
    return out.reshape(-1), (cols, rows)


def mxfp4_gguf_bytes(raw_item: tuple[str, list[int], bytes],
                     scale_item: tuple[str, list[int], bytes]) -> np.ndarray:
    dt_r, sh_r, raw_b = raw_item
    dt_s, sh_s, scale_b = scale_item
    assert dt_r == "U8" and dt_s == "U8"
    raw = np.frombuffer(raw_b, dtype=np.uint8).reshape(sh_r)
    scale = np.frombuffer(scale_b, dtype=np.uint8).reshape(sh_s)
    rows, half_k = raw.shape
    k = half_k * 2
    nb = k // 32
    assert scale.shape == (rows, nb)
    codes = np.empty((rows, k), dtype=np.uint8)
    codes[:, 0::2] = raw & 0x0F
    codes[:, 1::2] = (raw >> 4) & 0x0F
    blocks = codes.reshape(rows, nb, 32)
    out = np.empty((rows, nb, 17), dtype=np.uint8)
    out[:, :, 0] = scale
    out[:, :, 1:] = (blocks[:, :, :16] & 0x0F) | ((blocks[:, :, 16:] & 0x0F) << 4)
    return out.reshape(-1)


def build_mtp_gguf(trunk_gguf: pathlib.Path, out_path: pathlib.Path) -> None:
    r = GGUFReader(str(trunk_gguf))
    n_trunk = int(r.get("nemochonk.block_count"))
    n_expert = int(r.get("nemochonk.expert_count"))
    moe_latent = int(r.get("nemochonk.moe_latent_size"))
    exp_ff = int(next(v for v in r.get("nemochonk.expert_feed_forward_length") if v > 0))
    n_kv_heads = int(next(v for v in r.get("nemochonk.attention.head_count_kv") if v > 0))

    tensors = fetch_mtp_tensors()

    w = GGUFWriter()
    # Copy core nemochonk.* metadata and extend layer arrays for blk.<n_trunk>
    for k in r.keys():
        if k.startswith("general.") or k.startswith("nemochonk.") or k == "tokenizer.ggml.tokens":
            if k in ("general.file_type", "general.quantization_version", "split.no", "split.count",
                     "split.tensors.count"):
                continue
            val = r.get(k)
            if k == "nemochonk.block_count":
                w.add_uint32(k, n_trunk + 1)
            elif k == "nemochonk.feed_forward_length":
                w.add_array(k, list(val) + [0], INT32)
            elif k == "nemochonk.attention.head_count_kv":
                w.add_array(k, list(val) + [n_kv_heads], INT32)
            elif k == "nemochonk.expert_feed_forward_length":
                w.add_array(k, list(val) + [exp_ff], INT32)
            elif k == "tokenizer.ggml.tokens":
                w.add_array(k, list(val), STRING)
            elif isinstance(val, bool):
                w.add_bool(k, val)
            elif isinstance(val, int):
                w.add_uint32(k, val)
            elif isinstance(val, float):
                w.add_float32(k, val)
            elif isinstance(val, str):
                w.add_string(k, val)
            elif isinstance(val, list) and val and isinstance(val[0], str):
                w.add_array(k, val, STRING)
    w.add_uint32("nemochonk.nextn_predict_layers", 1)
    w.add_uint32("general.file_type", 38)
    w.add_uint32("general.quantization_version", 2)

    p = f"blk.{n_trunk}."
    mp = "mtp_layers.0."

    def add_f32(dst: str, src: str):
        w.add_tensor(dst, np.ascontiguousarray(to_f32(tensors[src]), dtype=np.float32))

    def add_q8(dst: str, src: str):
        qbytes, ne = quantize_q8_0(to_f32(tensors[src]))
        w.add_tensor(dst, qbytes, ggml_type="Q8_0", ne=ne)

    add_f32(p + "nextn.enorm.weight", "mtp_norm_e.weight")
    add_f32(p + "nextn.hnorm.weight", "mtp_norm_h.weight")
    add_q8(p + "nextn.eh_proj.weight", "mtp_linear.weight")
    add_f32(p + "nextn.shared_head_norm.weight", "mtp_norm.weight")

    add_f32(p + "attn_norm.weight", mp + "attention_norm.weight")
    add_q8(p + "attn_q.weight", mp + "attention.wq.weight")
    add_q8(p + "attn_k.weight", mp + "attention.wk.weight")
    add_q8(p + "attn_v.weight", mp + "attention.wv.weight")
    add_q8(p + "attn_output.weight", mp + "attention.wo.weight")

    add_f32(p + "indexer.q_norm.weight", mp + "attention.indexer.q_input_norm.weight")
    add_f32(p + "indexer.q_norm.bias", mp + "attention.indexer.q_input_norm.bias")
    add_f32(p + "indexer.k_norm.weight", mp + "attention.indexer.k_norm.weight")
    add_f32(p + "indexer.k_norm.bias", mp + "attention.indexer.k_norm.bias")
    add_q8(p + "indexer.attn_q_b.weight", mp + "attention.indexer.wq_b.weight")
    add_q8(p + "indexer.attn_k.weight", mp + "attention.indexer.wk.weight")
    add_q8(p + "indexer.proj.weight", mp + "attention.indexer.weights_proj.weight")

    add_f32(p + "ffn_norm.weight", mp + "ffn_norm.weight")
    add_f32(p + "ffn_pre_exp_norm.weight", mp + "shortcut_moe_pre_norm.weight")
    add_f32(p + "ffn_gate_inp.weight", mp + "gate.weight")
    add_f32(p + "exp_probs_b.bias", mp + "router_biases")
    add_q8(p + "ffn_latent_down.weight", mp + "routed_expert_down_proj.weight")
    add_q8(p + "ffn_latent_up.weight", mp + "routed_expert_up_proj.weight")
    add_f32(p + "ffn_routed_norm.weight", mp + "routed_expert_norm.weight")
    add_q8(p + "ffn_up_shexp.weight", mp + "shared_experts.w1.weight")
    add_q8(p + "ffn_down_shexp.weight", mp + "shared_experts.w2.weight")

    up_chunks, dn_chunks = [], []
    for e in range(n_expert):
        up_chunks.append(mxfp4_gguf_bytes(tensors[mp + f"experts.{e}.w1.weight"],
                                          tensors[mp + f"experts.{e}.w1.weight_scale"]))
        dn_chunks.append(mxfp4_gguf_bytes(tensors[mp + f"experts.{e}.w2.weight"],
                                          tensors[mp + f"experts.{e}.w2.weight_scale"]))
    w.add_tensor(p + "ffn_up_exps.weight", np.concatenate(up_chunks, axis=0),
                 ggml_type="MXFP4", ne=(moe_latent, exp_ff, n_expert))
    w.add_tensor(p + "ffn_down_exps.weight", np.concatenate(dn_chunks, axis=0),
                 ggml_type="MXFP4", ne=(exp_ff, moe_latent, n_expert))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing {out_path}...", flush=True)
    w.write(out_path)
    print(f"Done: {out_path} ({out_path.stat().st_size / 1e9:.2f} GB)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trunk_gguf", help="path to NemoChonk trunk GGUF (part 1)")
    ap.add_argument("--out", default=None, help="output mtp-*.gguf path (default: mtp-<stem>.gguf beside trunk)")
    a = ap.parse_args()
    trunk = pathlib.Path(a.trunk_gguf).expanduser()
    if a.out:
        out = pathlib.Path(a.out).expanduser()
    else:
        stem = trunk.stem.split("-00001-of-")[0]
        out = trunk.parent / f"mtp-{stem}.gguf"
    build_mtp_gguf(trunk, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
