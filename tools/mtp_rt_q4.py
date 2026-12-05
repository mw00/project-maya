"""tools/mtp_rt_q4.py - the Qwen4-35B-A3B MTP draft layer's runtime files, from the model GGUF's blk.40 (nextn).

Ported from Strata's tools/mtp_rt_q4.py (cdhcrs, commit 402d8265e "[Engine] support Qwen4-35B-A3B: new shape,
fused tensors, in-file MTP, qwen4 tokenizer", branch pr-7790), with the imports adapted to this tree's tools
(_paths.add_gguf_py + gguf_reader.GGUFFile instead of Strata's gguf_lib).

    python tools/mtp_rt_q4.py --gguf <mtp|model>.gguf --out <pack>/mtp

The engine's MtpDrafter (src/core/mtp.cpp) is geometry-driven (kCompiledGeometry): built with the 35B header it
expects n_embd 2048, n_ff 512, 256 experts, hc_dim 8192. Its compute is mathematically the Flash-Next drafter's,
so this packer maps Qwen4's nextn block onto the same runtime contract as tools/mtp_from_gguf.py (dense.txt
rows=ne0 cols=ne1, Q8_0 projections quantized over the ne0-contiguous flat buffer, BF16 hc/router, F32 norms,
Q2_0 expert blobs):

  nextn.eh_proj [2N,N]  -> fc_embedding (input cols 0..N) + fc_hidden (input cols N..2N), Q8_0
                           (eh_proj @ concat(enorm(e), hnorm(h)) == fc_embedding·enorm(e) + fc_hidden·hnorm(h))
  nextn.enorm / hnorm   -> pre_fc_norm_embedding / pre_fc_norm_hidden, F32 RAW (Qwen4 RMS, not Gemma's 1+w)
  blk.40.attn_q/k/v/output -> self_attn.q/k/v/o_proj, Q8_0   (attn_q keeps the q+gate width NH*2*HD)
  blk.40.hc_attn_down_inject -> attn_hyper_connection.input_mix_weight_down (out rows 0..hc_lr) + block_inject (rest)
  nextn.hc_head_down/up/norm -> hyper_connection_mixer.*
  blk.40.ffn_gate_inp / ffn_gate_inp_shexp -> mlp.gate / mlp.shared_expert_gate, BF16
  blk.40.ffn_*_shexp -> mlp.shared_expert.*_proj, Q8_0
  blk.40.ffn_*_exps -> experts.bin: dequantize -> Q2_0 -> engine blob (gate/up interleaved, then down), 256 experts
  The indexer is NOT packed (the drafter runs dense attention). output/token_embd are the trunk's.

A draft's quality only moves the acceptance rate: every drafted token is checked by the model itself, so the
answer is the same with or without the drafter.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import add_gguf_py  # noqa: E402

add_gguf_py()
import gguf  # noqa: E402
from mtp_pack import q2_0, q8_0  # noqa: E402  (the tested ggml-reference quantizers)
import gguf_reader as G  # noqa: E402


def f32_of(t) -> np.ndarray:
    """A tensor's values as float32, flat in ggml element order (ne0 contiguous)."""
    data = np.asarray(t.data)
    ty = gguf.GGMLQuantizationType(t.tensor_type)
    Q = gguf.GGMLQuantizationType
    if ty == Q.F32:
        return data.astype(np.float32).reshape(-1)
    if ty == Q.BF16:
        u = data.view(np.uint16) if data.dtype != np.uint16 else data
        return (u.astype(np.uint32) << 16).view(np.float32).reshape(-1)
    if ty == Q.F16:
        return data.view(np.float16).astype(np.float32).reshape(-1)
    return gguf.quants.dequantize(data, ty).astype(np.float32).reshape(-1)


def bf16_bytes(x: np.ndarray) -> bytes:
    return gguf.quants.quantize(np.asarray(x, dtype=np.float32).reshape(-1),
                                gguf.GGMLQuantizationType.BF16).tobytes()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layer", type=int, default=None)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    md = G.GGUFFile(Path(a.gguf)).metadata
    p = "qwen4exp."
    N = int(md[p + "embedding_length"]); FF = int(md[p + "expert_feed_forward_length"])
    NE = int(md[p + "expert_count"]); HC = int(md[p + "hyper_connection.count"])
    HCLR = int(md[p + "hyper_connection.low_rank"]); HD = N * HC
    L = a.layer if a.layer is not None else int(md[p + "block_count"]) - int(md.get(p + "nextn_predict_layers", 0))
    BLOB = 3 * (N * FF * 18 // 64)
    r = gguf.GGUFReader(a.gguf)
    tens = {t.name: t for t in r.tensors}
    pre = f"blk.{L}."
    def T(s):
        return tens[pre + s]
    def dims(t):
        sh = [int(x) for x in t.shape]
        return sh[0], int(np.prod(sh[1:])) if len(sh) > 1 else 1

    rows_out = []
    def emit(name, kind, ne0, ne1, raw):
        rows_out.append((name, kind, ne0, ne1, raw))
    def q8t(name, t):
        ne0, ne1 = dims(t)
        emit(name, "q8_0", ne0, ne1, np.asarray(q8_0(f32_of(t)), dtype=np.uint8).tobytes())
    def bf16t(name, t):
        ne0, ne1 = dims(t)
        emit(name, "bf16", ne0, ne1, bf16_bytes(f32_of(t)))
    def f32t(name, t):
        v = f32_of(t).astype(np.float32)
        emit(name, "f32", 1, v.size, v.tobytes())

    # ---- experts: dequantize -> Q2_0 -> engine blob (gate/up rows interleaved, then down; codes + scales planes)
    gate = f32_of(T("ffn_gate_exps.weight")).reshape(NE, FF, N)
    up = f32_of(T("ffn_up_exps.weight")).reshape(NE, FF, N)
    down = f32_of(T("ffn_down_exps.weight")).reshape(NE, N, FF)
    with open(out / "experts.bin", "wb") as f:
        for e in range(NE):
            g = np.asarray(q2_0(gate[e]), dtype=np.uint8).reshape(FF, N // 64, 18)
            u = np.asarray(q2_0(up[e]), dtype=np.uint8).reshape(FF, N // 64, 18)
            d = np.asarray(q2_0(down[e]), dtype=np.uint8).reshape(N, FF // 64, 18)
            gub = np.concatenate([g, u], axis=0)
            inter = np.empty_like(gub)
            inter[0::2] = gub[:FF]; inter[1::2] = gub[FF:]
            blob = b"".join([inter[:, :, 2:].tobytes(), d[:, :, 2:].tobytes(),
                             inter[:, :, :2].tobytes(), d[:, :, :2].tobytes()])
            assert len(blob) == BLOB, (len(blob), BLOB)
            f.write(blob)

    # ---- eh_proj [ne0=2N, ne1=N]: float [N out, 2N in]; split input cols -> two [N,N] Q8_0
    eh = f32_of(T("nextn.eh_proj.weight")).reshape(N, 2 * N)
    emit("fc_embedding.weight", "q8_0", N, N, np.asarray(q8_0(eh[:, :N]), dtype=np.uint8).tobytes())
    emit("fc_hidden.weight", "q8_0", N, N, np.asarray(q8_0(eh[:, N:]), dtype=np.uint8).tobytes())
    f32t("pre_fc_norm_embedding.weight", T("nextn.enorm.weight"))
    f32t("pre_fc_norm_hidden.weight", T("nextn.hnorm.weight"))
    # ---- attention
    q8t("self_attn.q_proj.weight", T("attn_q.weight"))
    q8t("self_attn.k_proj.weight", T("attn_k.weight"))
    q8t("self_attn.v_proj.weight", T("attn_v.weight"))
    q8t("self_attn.o_proj.weight", T("attn_output.weight"))
    f32t("self_attn.q_norm.weight", T("attn_q_norm.weight"))
    f32t("self_attn.k_norm.weight", T("attn_k_norm.weight"))
    # ---- hyper-connections: down_inject [ne0=HD, ne1=hc_lr+hc] split along output rows
    for src, dst in (("hc_attn", "attn_hyper_connection"), ("hc_ffn", "mlp_hyper_connection")):
        di = f32_of(T(src + "_down_inject.weight")).reshape(HCLR + HC, HD)   # [out rows, HD in]
        emit(dst + ".input_mix_weight_down.weight", "bf16", HD, HCLR, bf16_bytes(di[:HCLR]))
        emit(dst + ".block_inject_weight.weight", "bf16", HD, HC, bf16_bytes(di[HCLR:]))
        bf16t(dst + ".input_mix_weight_up.weight", T(src + "_up.weight"))
        f32t(dst + ".hc_norm.weight", T(src + "_norm.weight"))
    # ---- draft head mixer
    bf16t("hyper_connection_mixer.input_mix_weight_down.weight", T("nextn.hc_head_down.weight"))
    bf16t("hyper_connection_mixer.input_mix_weight_up.weight", T("nextn.hc_head_up.weight"))
    f32t("hyper_connection_mixer.hc_norm.weight", T("nextn.hc_head_norm.weight"))
    # ---- router / shared gate / shared expert
    bf16t("mlp.gate.weight", T("ffn_gate_inp.weight"))
    bf16t("mlp.shared_expert_gate.weight", T("ffn_gate_inp_shexp.weight"))
    q8t("mlp.shared_expert.gate_proj.weight", T("ffn_gate_shexp.weight"))
    q8t("mlp.shared_expert.up_proj.weight", T("ffn_up_shexp.weight"))
    q8t("mlp.shared_expert.down_proj.weight", T("ffn_down_shexp.weight"))

    lines, off = [], 0
    with open(out / "dense.bin", "wb") as f:
        for name, kind, ne0, ne1, raw in rows_out:
            pad = (-off) % 256
            f.write(b"\0" * pad); off += pad
            f.write(raw)
            lines.append(f"{name} {kind} {ne0} {ne1} {off} {len(raw)}")
            off += len(raw)
    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"nextn blk.{L}: experts.bin {NE * BLOB} B ({NE} experts), dense.bin {off} B, {len(lines)} tensors -> {out}")
    for l in lines:
        print("  " + l)
    return 0


if __name__ == "__main__":
    sys.exit(main())
