#!/usr/bin/env python3
"""tools/ik2/pack_exl3.py - an EXL3 (exllamav3) quant of Inkling-2-Mini as the inkling2 GGUF maya-ik2 reads.

    python tools/ik2/pack_exl3.py --quant <EXL3 folder> --src <the release folder> \
        --vocab-from <unsloth Inkling-2-Mini-*.gguf> --out <out.gguf> [--device cuda:0]

The EXL3 folder: config.json with quantization_config.quant_method "exl3", the quantized tensors as exllamav3 writes
them (<key>.trellis int16 [k/16][n/16][16 K], <key>.suh fp16 [k], <key>.svh fp16 [n], <key>.mul1 / .mcg: the
codebook) under the release's names - the routed experts one linear each (model.llm.layers.N.mlp.experts.E.
{gate,up,down}_proj), the attention linears (model.llm.layers.N.attn.{wq_du,wk_dv,wv_dv,gate_attn,wo_ud}) and the
head (model.llm.unembed) - and every other tensor the release's own (here read from --src).

What the GGUF holds (everything else exactly as tools/ik2/checkpoint_gguf.py writes it):
  - the routed experts as raw bytes: blk.N.ffn_gate_up_exps.weight I8 [E][2 B_gu] (an expert's gate block, then its
    up block) and blk.N.ffn_down_exps.weight I8 [E][B_dn]; a block = the matrix's suh (fp16 [k]) | svh (fp16 [n]) |
    trellis, each part from a 256-byte boundary (ik2_exl3.hpp's ExpertLayout); the bitrates (twice the bits a weight,
    ik2::exl3::Mat::k2) in inkling2.exl3.k2_gate_up / inkling2.exl3.k2_down [layers], the codebook in
    inkling2.exl3.codebook (0 3inst, 1 mcg, 2 mul1). Every expert of a layer shares gate's = up's bitrate, down's
    bitrate and the codebook (the MoE kernels take one layout a layer).
  - the attention linears and the head as F16: the EXL3 matrices decoded once here by exllamav3 (LinearEXL3's own
    reconstruction, the values its kernels multiply by); a linear the quant left unquantized: its BF16 as F16. The
    head keeps the release's padded rows (vocab_size), the decoded EXL3 rows first.
  - attn_rel (wr_du, never quantized) as F16 from its BF16 (exact for every value in F16's normal range) and the token
    embedding as BF16 (the release's bits) instead of checkpoint_gguf's Q8_0 requantization.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import checkpoint_gguf as C  # noqa: E402

import gguf  # noqa: E402

F16 = gguf.GGMLQuantizationType.F16
I8 = gguf.GGMLQuantizationType.I8
ALIGN = 256
ATTN_EXL3 = {"wq_du.weight": "wq_du", "wk_dv.weight": "wk_dv", "wv_dv.weight": "wv_dv", "gate_attn.weight": "gate_attn",
             "wo_ud.weight": "wo_ud"}


def up(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN


class Quant:
    """the EXL3 folder's quantized tensors (trellis / suh / svh / codebook flag) by key"""

    def __init__(self, path):
        self.path = path
        idx = os.path.join(path, "model.safetensors.index.json")
        self.where = json.load(open(idx))["weight_map"] if os.path.exists(idx) else {}
        if not self.where:
            for fn in sorted(os.listdir(path)):
                if fn.endswith(".safetensors"):
                    with safe_open(os.path.join(path, fn), "pt") as f:
                        for k in f.keys():
                            self.where[k] = fn
        self.files = {}
        self.keys = {k[: -len(".trellis")] for k in self.where if k.endswith(".trellis")}
        cfg = json.load(open(os.path.join(path, "config.json")))
        q = cfg.get("quantization_config", {})
        if q.get("quant_method") != "exl3":
            raise ValueError(f"{path}: config.json's quantization_config is not exl3 ({q.get('quant_method')})")
        self.qcfg = q

    def get(self, k):
        f = self.where[k]
        if f not in self.files:
            self.files[f] = safe_open(os.path.join(self.path, f), "pt")
        return self.files[f].get_tensor(k)

    def has(self, key):
        return key in self.keys

    def parts(self, key):
        """(suh fp16 [k], svh fp16 [n], trellis int16 [k/16][n/16][8 k2], k2, codebook)"""
        if f"{key}.su" in self.where or f"{key}.sv" in self.where:
            raise ValueError(f"{key}: packed su / sv - this tool reads exllamav3's unpacked suh / svh")
        suh, svh, tr = self.get(key + ".suh"), self.get(key + ".svh"), self.get(key + ".trellis")
        if suh.dtype != torch.float16 or svh.dtype != torch.float16 or tr.dtype != torch.int16 or tr.dim() != 3:
            raise ValueError(f"{key}: suh {suh.dtype} svh {svh.dtype} trellis {tr.dtype} {tuple(tr.shape)}")
        k, n = tr.shape[0] * 16, tr.shape[1] * 16
        if suh.numel() != k or svh.numel() != n:
            raise ValueError(f"{key}: suh {suh.numel()} / svh {svh.numel()} do not match the trellis' {k} x {n}")
        if tr.shape[2] % 8:
            raise ValueError(f"{key}: trellis tile of {tr.shape[2]} int16 - not 8 k2")
        k2 = tr.shape[2] // 8
        cb = 2 if f"{key}.mul1" in self.where else 1 if f"{key}.mcg" in self.where else 0
        return suh, svh, tr, k2, cb

    def decode(self, key, device):
        """the decoded weight [n][k] (torch orientation: output rows) as fp16, exllamav3's reconstruction"""
        from exllamav3.modules.quant.exl3 import LinearEXL3
        t = {s: self.get(f"{key}.{s}").to(device) for s in ("suh", "svh", "trellis", "mcg", "mul1")
             if f"{key}.{s}" in self.where}
        tr = t["trellis"]
        lin = LinearEXL3(None, tr.shape[0] * 16, tr.shape[1] * 16, None, None, None, t["suh"], t["svh"], tr,
                         t.get("mcg"), t.get("mul1"), None, None, key=key)
        return lin.get_weight_tensor().T.contiguous().cpu()


def expert_blocks(q, L, E):
    """layer L's experts: (gate_up bytes [E][2 B_gu] int8, down bytes [E][B_dn] int8, k2_gu, k2_dn, codebook)"""
    k2s, cbs = {"gu": set(), "dn": set()}, set()
    rows_gu, rows_dn = [], []

    def block(key, role):
        suh, svh, tr, k2, cb = q.parts(key)
        k2s[role].add(k2)
        cbs.add(cb)
        a = suh.contiguous().view(torch.uint8).numpy().tobytes()
        b = svh.contiguous().view(torch.uint8).numpy().tobytes()
        c = tr.contiguous().view(torch.uint8).numpy().tobytes()
        return a + bytes(up(len(a)) - len(a)) + b + bytes(up(len(b)) - len(b)) + c + bytes(up(len(c)) - len(c))

    for e in range(E):
        p = f"model.llm.layers.{L}.mlp.experts.{e}."
        g, u, d = block(p + "gate_proj", "gu"), block(p + "up_proj", "gu"), block(p + "down_proj", "dn")
        if len(g) != len(u):
            raise ValueError(f"layer {L} expert {e}: gate and up blocks differ in size")
        rows_gu.append(np.frombuffer(g + u, dtype=np.int8))
        rows_dn.append(np.frombuffer(d, dtype=np.int8))
    if len(k2s["gu"]) != 1 or len(k2s["dn"]) != 1 or len(cbs) != 1:
        raise ValueError(f"layer {L}: experts at several bitrates / codebooks (gate_up {sorted(k2s['gu'])}, down "
                         f"{sorted(k2s['dn'])}, codebooks {sorted(cbs)}) - maya-ik2 takes one layout a layer")
    gu, dn = np.stack(rows_gu), np.stack(rows_dn)
    return gu, dn, k2s["gu"].pop(), k2s["dn"].pop(), cbs.pop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant", required=True, help="the EXL3 folder")
    ap.add_argument("--src", required=True, help="the release folder (the unquantized tensors, config.json)")
    ap.add_argument("--vocab-from", required=True, help="an inkling2 GGUF to copy the tokenizer from")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0", help="where exllamav3 decodes the attention linears and the head")
    ap.add_argument("--name", default="")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    q = Quant(a.quant)
    src = C.Src(a.src)
    tc = src.cfg["text_config"]
    C.check_config(tc)
    n_layers, E = tc["num_hidden_layers"], tc["n_routed_experts"]

    # the plan: (source key or None, GGUF name, torch shape, kind)
    P = []
    for k in src.where:
        if C.SKIP.search(k):
            continue
        name, kind = C.plan_of(k)
        _, sh = src.meta(k)
        sh = list(sh)
        if kind == "conv":
            sh = [sh[0], sh[2]]
        elif kind == "conv_static":
            sh = [sh[1], sh[0]]
        elif kind == "f32_t":
            sh = [sh[1], sh[0]]
        n = k.replace("model.llm.", "")
        leaf = n.split(".attn.", 1)[1] if ".attn." in n else ""
        if n == "embed.weight":
            kind = "bf16"
        elif n == "unembed.weight":
            kind = "head_f16"
        elif leaf in ATTN_EXL3:
            kind = "attn_f16"
        elif leaf == "wr_du.weight":
            kind = "f16"
        P.append((k, name, sh, kind))
    for L in range(n_layers):
        if not q.has(f"model.llm.layers.{L}.mlp.experts.0.gate_proj"):
            raise ValueError(f"layer {L}: experts not in the EXL3 folder (an unquantized expert layer: not packed here)")
        P.append((L, f"blk.{L}.ffn_gate_up_exps.weight", None, "exl3_gu"))
        P.append((L, f"blk.{L}.ffn_down_exps.weight", None, "exl3_dn"))

    # the experts' bytes first (their sizes and bitrates go in the header)
    exp, k2_gu, k2_dn, cbs = {}, [], [], set()
    for L in range(n_layers):
        gu, dn, kg, kd, cb = expert_blocks(q, L, E)
        exp[L] = (gu, dn)
        k2_gu.append(kg), k2_dn.append(kd), cbs.add(cb)
        print(f"layer {L}: experts gate/up {kg / 2:g} bits, down {kd / 2:g} bits, codebook {cb}, "
              f"{(gu.nbytes + dn.nbytes) / 1e9:.3f} GB", file=sys.stderr, flush=True)
    if len(cbs) != 1:
        raise ValueError(f"several codebooks over the layers: {sorted(cbs)}")
    P2 = []
    for k, name, sh, kind in P:
        if kind == "exl3_gu":
            sh = list(exp[k][0].shape)
        elif kind == "exl3_dn":
            sh = list(exp[k][1].shape)
        P2.append((k, name, sh, kind))
    P = P2

    KIND_GGUF = {"f32": C.F32, "f32_t": C.F32, "conv": C.F32, "conv_static": C.F32, "bf16": C.BF16, "f16": F16,
                 "attn_f16": F16, "head_f16": F16, "exl3_gu": I8, "exl3_dn": I8}
    SIZES = {C.F32: 4, C.BF16: 2, F16: 2, I8: 1}
    w = gguf.GGUFWriter(a.out, C.ARCH)
    name = a.name or os.path.basename(os.path.normpath(a.quant))
    w.add_name(name)
    w.add_string("general.quantized_by", f"tools/ik2/pack_exl3.py: {name} (EXL3, exllamav3 "
                 f"{q.qcfg.get('version', '?')}, {q.qcfg.get('bits', '?')} bpw)")
    C.meta(w, tc)
    C.vocab(w, a.vocab_from)
    w.add_bool(f"{C.ARCH}.exl3", True)
    w.add_uint32(f"{C.ARCH}.exl3.codebook", cbs.pop())
    w.add_array(f"{C.ARCH}.exl3.k2_gate_up", [int(x) for x in k2_gu])
    w.add_array(f"{C.ARCH}.exl3.k2_down", [int(x) for x in k2_dn])
    w.add_uint32(f"{C.ARCH}.exl3.align", ALIGN)
    for k, name, sh, kind in P:
        gtype = KIND_GGUF[kind]
        nbytes = int(np.prod(sh)) * SIZES[gtype]
        dt = {C.F32: np.float32, C.BF16: np.int16, F16: np.float16, I8: np.int8}[gtype]
        w.add_tensor_info(name, sh, np.dtype(dt), nbytes, raw_dtype=gtype)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for k, name, sh, kind in P:
        if kind in ("exl3_gu", "exl3_dn"):
            data = exp[k][0 if kind == "exl3_gu" else 1]
        else:
            t = src.get(k)
            if kind == "f32":
                data = C.to_f32(t).numpy()
            elif kind == "f32_t":
                data = C.to_f32(t.transpose(0, 1)).numpy()
            elif kind == "conv":
                data = C.to_f32(t.squeeze(1)).numpy()
            elif kind == "conv_static":
                data = C.to_f32(t.flip(0).T.contiguous()).numpy()
            elif kind == "bf16":
                data = C.bf16_bytes(t)
            elif kind == "f16":
                data = t.to(torch.float16).numpy()
            elif kind == "attn_f16":
                key = k[: -len(".weight")]
                data = (q.decode(key, a.device) if q.has(key) else t.to(torch.float16)).numpy()
            elif kind == "head_f16":
                hk = "model.llm.unembed"
                out = t.to(torch.float16).clone()
                if q.has(hk):
                    dq = q.decode(hk, a.device)
                    nv = tc.get("unpadded_vocab_size") or tc["vocab_size"]
                    out[:nv] = dq[:nv]
                data = out.numpy()
            else:
                raise ValueError(kind)
            if tuple(data.shape) != tuple(sh):
                raise ValueError(f"{name}: data {tuple(data.shape)} vs planned {tuple(sh)}")
        w.write_tensor_data(data)
        print(f"wrote {name} {sh} {kind}", file=sys.stderr, flush=True)
    w.close()
    print(f"done: {a.out}")


if __name__ == "__main__":
    main()
