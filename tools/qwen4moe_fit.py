#!/usr/bin/env python3
# Project Maya - qwen4moe
# Specification: llama.cpp PR #33626 (commit c1ba741d), MIT. Decisions D7-D9: docs/QWEN4MOE_PLAN.md, section 6.
"""Fit planner for maya-qwen4moe (Qwen4-35B-A3B): where each part of a quant goes, the largest context that fits,
and the quant the setup suggests (decision D7).

    qwen4moe_fit.py --gpu 32 [--gpu 32 ...] --ram 128 [--vendor nvidia|amd|intel] [--unified] [--os linux|windows]
                    [--quant UD-Q4_K_XL | --gguf FILE] [--context N] [--parallel N] [--kv f16|q8_0|q4_0|k8v4|...]
                    [--mtp main|file|off] [--no-vision] [--reserve-mib N] [--json]

A GPU is --gpu GiB or --gpu GiB:vendor (--vendor sets the default, nvidia); --ram is the system RAM in GiB. Without
--quant or --gguf the planner suggests a quant and shows its placement; with one, it shows that quant's placement.
Exit status: 0 it fits (or a quant was suggested), 1 it does not, 2 a usage error (an unknown quant, for one).

Python API, for the setup (tools/qwen4moe_setup.py):

    hw = make_hw([32, 32], ram_gib=128)                  # GiB numbers, (GiB, vendor) pairs or dicts; or hw_from_pc()
    plan = fit(hw, "UD-Q4_K_XL")                         # a quant of tools/qwen4/quant_table.json or a GGUF path;
    plan = fit(hw, "UD-Q4_K_XL", context=131072)         #   context (tokens per sequence) None: the planner picks it
    pick = suggest(hw)                                   # pick["quant"], ["context"], ["mode"], ["rule"], ["why"],
                                                         #   ["floor"] and ["floor_why"] (D7's room for the context)
    engine_cache_bytes(geometry, n_ctx, n_seq=1, kv="f16")                 # maya-qwen4moe's cache bytes, by part
    cache_bytes(geometry, n_ctx, n_seq=1, kv="f16", n_rs_seq=0, mtp=True)   # llama.cpp's, the cross-reference
    describe(plan)                                       # the plan as text lines

fit() returns {"fits", "quant", "mode" ("gpu", "gpu+ram", "unified", "cpu" or None), "context", "max_context",
"max_context_gpu", "cache", "gpus" (per GPU: layers, trunk, experts and experts_per_layer, head, mtp, vision, cache,
kept free, free), "ram", "ssd_bytes", "notes", "why"}; all sizes in bytes.

What goes where (a layer split, as llama.cpp places layers):
  * each GPU: the trunk layers of its range, with their non-expert weights (attention or Gated DeltaNet, QSA indexer,
    HC, shared expert, router, norms, the PLE module), their routed experts and their cache; the last GPU also the
    head (output.weight, output_hc_*) and the MTP block with its cache; the first GPU the vision tower (D9:
    mmproj-F16);
  * RAM: the PLE n-gram table always (D7: only 16 of its rows are read per token), the token embedding (llama.cpp
    keeps the input layer on the CPU, llama-model.cpp:1942-1944), routed experts the GPUs cannot hold, the engine's
    own host memory, and what is kept free for the OS: max(8 GiB, 10% of the RAM), as maya.py's apu_margin_gb;
  * kept free on each GPU: the reserve Maya's setup writes (maya.py hip_reserve_mib: 3072 MiB on AMD, 1024 MiB on an
    AMD APU under Linux; none on NVIDIA and Intel, where only --reserve-gb set by hand keeps some), plus the driver
    context and the engine's work buffers (RUNTIME_MIB, WORK_MIB: estimates until Step 9 measures them).
  * A unified-memory PC (--unified) has one pool for everything: on Linux the larger of the GPU and RAM figures, on
    Windows their sum (maya.py apu_memory), less the same OS margin.

The plans use the engine's cache layout (engine_cache_bytes, docs/qwen4moe/GPU_DESIGN.md 2.5, 3.6, 3.7): per token
and QSA layer K, V and the pooled-key share only (23,232 B in F16 with the MTP layer), per sequence its fixed state and
RESTORE_POINTS restore points of it. llama.cpp's bytes for the same settings (c1ba741d), exactly, are kept beside it
as a cross-reference (cache_bytes, checked against llama_get_memory_breakdown on the tiny GGUFs; "llama_cpp_total" in
a plan's cache): it keeps the raw and the pooled indexer key in every cell (28,160 B per token) and n_rs_seq 3
rollback states with MTP on. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen4"))
import make_quant_table as qt  # noqa: E402  (the type sizes, the GGUF header reader, tensor roles, geometry)

GIB, MIB = 1 << 30, 1 << 20

MAX_CONTEXT = 1048576      # qwen4exp.context_length, the trained context: the planner's cap
CONTEXTS = (32768, 65536, 131072, 262144, 524288, 1048576)   # the contexts the planner offers (Maya's steps)
# D7's "room for the context": a quant fits the GPUs only with room for a 256K context beside it (maya.py
# QWEN_CONTEXTS tops out at 256K; 22.7 KiB per token because 10 of the 40 layers keep a KV cache, the other 30 a fixed
# state). suggest() returns the reason with its pick.
CONTEXT_FLOOR = 262144
CONTEXT_FLOOR_WHY = ("256K is the top of Maya's Qwen contexts and a quarter of the 1M the model is trained for; "
                     "agentic sessions pass 128K quickly, and a token of context costs only 22.7 KiB here, so a quant "
                     "that leaves room for 256K is preferred over a larger one that would cut the context")
# With experts partly in RAM, every 32K of context takes 0.71 GiB of VRAM from the experts: 32K is the context
# planned then (the smallest of Maya's Qwen contexts); a larger one can be asked for (--context).
PARTIAL_CONTEXT = 32768
MIN_CONTEXT = 4096         # below this no placement is offered
QUALITY_FLOOR = "UD-Q4_K_XL"   # D7's quant for one V100 and for a small GPU with experts in RAM
NOT_SUGGESTED = {"BF16": "the unquantised reference: Volta has no BF16 (D9), and it reads twice the bytes of Q8_0 "
                         "per token for no measurable gain; it stays available with --quant BF16"}
MTP_DRAFTS = 3             # llama.cpp's default draft length (common/common.h:346), so n_rs_seq = 3 with MTP on
                           # (common/common.cpp:1750, common/common.h:418-429)
RUNTIME_MIB = 512          # per GPU: driver context, kernel images, library workspaces (estimate; Step 9 measures)
WORK_MIB = 1024            # per GPU: the engine's work buffers for a prefill chunk (estimate)
VISION_WORK_MIB = 256      # the vision tower's activations for one picture (estimate)
HOST_MIB = 1024            # the engine's own host memory: tokenizer, staging buffers, the server (estimate)
RESTORE_POINTS = 2         # restore points planned per sequence (GPU_DESIGN 2.5: one or two; one for a draft's
                           # rollback, one for the prompt reused by the next request)
CPU_ALIGN = 32             # llama.cpp's CPU buffer alignment; every cache tensor is padded to it

_KV_NAMES = {"f32": ("F32", "F32"), "f16": ("F16", "F16"), "bf16": ("BF16", "BF16"), "q8": ("Q8_0", "Q8_0"),
             "q8_0": ("Q8_0", "Q8_0"), "q4": ("Q4_0", "Q4_0"), "q4_0": ("Q4_0", "Q4_0"), "q4_1": ("Q4_1", "Q4_1"),
             "q5_0": ("Q5_0", "Q5_0"), "q5_1": ("Q5_1", "Q5_1"), "iq4_nl": ("IQ4_NL", "IQ4_NL"),
             "fp8": ("F8_E4M3", "F8_E4M3"), "k8v4": ("Q8_0", "Q4_0")}


def kv_types(kv) -> tuple:
    """(K type, V type) for a cache setting: "f16", "q8_0", "k8v4", "q8_0/q4_0" or a (K, V) pair."""
    if isinstance(kv, (tuple, list)):
        return qt.type_name(kv[0]), qt.type_name(kv[1])
    s = str(kv).lower()
    if s in _KV_NAMES:
        return _KV_NAMES[s]
    if "/" in s or "," in s:
        k, v = re.split(r"[/,]", s, maxsplit=1)
        return kv_types(k)[0], kv_types(v)[0]
    t = qt.type_name(s)
    return t, t


def _quantized(t: str) -> bool:
    return qt.TYPE_SIZE[t][0] > 1


def _n_rot_k(head: int, type_k: str) -> int:
    """Size of the Hadamard matrix llama.cpp keeps per layer for a quantised K cache (llama-kv-cache.cpp:311-336)."""
    if not _quantized(type_k) or head <= 0 or head % 64:
        return 0
    n = 64
    while head % (2 * n) == 0:
        n *= 2
    return n


def cache_bytes(geom: dict, n_ctx: int, n_seq: int = 1, kv="f16", n_rs_seq: int = 0, mtp: bool = True,
                unified_kv: bool = False, align: int = CPU_ALIGN) -> dict:
    """The bytes llama.cpp c1ba741d allocates for a qwen4exp context of n_ctx tokens and n_seq sequences (the
    "context" column of llama_get_memory_breakdown), plus the MTP draft context's own cache when mtp is on.

    Returns {"n_ctx", "n_ctx_seq", "n_stream", "cells", "kv", "indexer", "rotation", "recurrent", "target", "mtp",
    "total", "layers" (bytes per trunk layer: KV, indexer and rotation of a full-attention layer, the recurrent state
    of a linear one), "mtp_layers", "per_token", "per_sequence"}.
    """
    tk, tv = kv_types(kv)
    # llama.cpp refuses a quantised cache type whose block does not divide the head (llama_init_from_model in
    # llama-context.cpp: "K cache type ... does not divide n_embd_head_k")
    for what, typ, head in (("K", tk, geom["head_k"]), ("V", tv, geom["head_v"])):
        blck = qt.TYPE_SIZE[typ][0]
        if blck > 1 and head % blck:
            raise ValueError(f"{what} cache type {typ} with block size {blck} does not divide the head size {head}")
    n_layer, n_mtp = geom["n_layer"], geom["n_mtp"]
    kinds = geom["kinds"]
    hkv = geom["n_head_kv"]
    hkv = hkv if isinstance(hkv, list) else [hkv] * (n_layer + n_mtp)
    n_seq = max(1, int(n_seq))
    n_ctx = qt.pad(max(1, int(n_ctx)), 256)                          # llama-context.cpp:395
    if unified_kv:
        n_ctx_seq, n_stream = n_ctx, 1                               # llama-context.cpp:397-398
    else:
        n_ctx_seq, n_stream = qt.pad(n_ctx // n_seq, 256), n_seq      # llama-context.cpp:400-401, kv-cache.cpp:85
    cells = n_ctx_seq * n_stream

    def t(nbytes):  # one tensor in a backend buffer
        return qt.pad(nbytes, align)

    dk, dv = geom["head_k"], geom["head_v"]
    ix = geom["indexer"]
    idx_head = ix["dim"] * ix["row"] if ix and ix.get("dim") else 0   # hybrid-idx.cpp:52-62, qwen4exp.cpp:81
    rot_k_attn, rot_k_idx = _n_rot_k(dk, tk), _n_rot_k(idx_head, tk)
    rot_v_attn = 64 if _quantized(tv) and dv % 64 == 0 else 0        # llama-kv-cache.cpp:322-342

    def full_layer(il):
        """K and V [D*H_kv, n_ctx_seq, n_stream] (llama-kv-cache.cpp:209-210, 233-234); the indexer cache: K only,
        one head of indexer dim * 2 (raw key | pooled key) per cell; Hadamard matrices for quantised types."""
        kvb = t(qt.row_bytes(tk, dk * hkv[il]) * cells) + t(qt.row_bytes(tv, dv * hkv[il]) * cells)
        idx = t(qt.row_bytes(tk, idx_head) * cells) if idx_head else 0
        rot = (t(4 * rot_k_attn ** 2) if rot_k_attn else 0) + (t(4 * rot_v_attn ** 2) if rot_v_attn else 0)
        rot += t(4 * rot_k_idx ** 2) if rot_k_idx and idx_head else 0
        return kvb, idx, rot

    # recurrent state (llama-memory-recurrent.cpp:107-148): F32 rows (llama-model.cpp:3501-3502), one per sequence
    # (llama-model.cpp:3503); with rollback (n_rs_seq > 0, rs_replay for qwen4exp: llama-context.cpp:192-198) the
    # conv row is widened by the pending tokens and the gdn inputs of n_rs_seq + 1 tokens are kept beside it
    s = geom["ssm"]
    rows = n_seq
    replay = n_rs_seq > 0
    n_pend = n_rs_seq + 1
    n_rows = rows * (1 if replay else 1 + n_rs_seq)
    n_ch = s["inner"] + 2 * s["groups"] * s["state"]                  # llama-hparams.cpp:239
    r_row = n_ch * (s["conv"] - 1 + n_pend) if replay else n_ch * (s["conv"] - 1)
    s_row = s["state"] * s["inner"]                                    # llama-hparams.cpp:272
    ple = geom.get("ple")
    p_row = 0
    if ple:
        p_row = (ple["conv"] - 1) * ple["ngram"] * geom["hc"] * geom["n_embd"]   # llama-hparams.cpp:289
        if replay:
            win = (ple["conv"] - 1) * ple["ngram"]                     # llama-memory-recurrent.cpp:142-143
            p_row = p_row // win * (win + n_pend)

    def linear_layer(il):
        b = t(4 * r_row * n_rows) + t(4 * s_row * n_rows)
        if replay:
            b += t(4 * s["state"] * s["groups"] * n_pend * rows) + t(4 * s["inner"] * n_pend * rows)
            b += t(4 * s["dt_rank"] * 2 * n_pend * rows)
        if ple and ple["layer"] == il:                                  # the PLE layer is linear: qwen4exp.cpp:161-167
            b += t(4 * p_row * n_rows)
        return b

    out = {"n_ctx": n_ctx, "n_ctx_seq": n_ctx_seq, "n_stream": n_stream, "cells": cells, "kv": 0, "indexer": 0,
           "rotation": 0, "recurrent": 0, "mtp": 0, "layers": [], "mtp_layers": []}
    for il in range(n_layer):
        if kinds[il] == "F":           # attention and QSA filters: llama-model.cpp:3445-3457
            kvb, idx, rot = full_layer(il)
            out["kv"] += kvb
            out["indexer"] += idx
            out["rotation"] += rot
            out["layers"].append(kvb + idx + rot)
        else:
            b = linear_layer(il)
            out["recurrent"] += b
            out["layers"].append(b)
    if mtp and n_mtp:
        # the MTP draft context: n_ctx of the target (common/speculative.cpp:3251), no rollback (3255), only the MTP
        # block's attention and indexer caches, no recurrent layer (llama-model.cpp:3460-3467)
        for il in range(n_layer, n_layer + n_mtp):
            b = sum(full_layer(il))
            out["mtp"] += b
            out["mtp_layers"].append(b)
    out["target"] = out["kv"] + out["indexer"] + out["rotation"] + out["recurrent"]
    out["total"] = out["target"] + out["mtp"]
    per_cell = sum(qt.row_bytes(tk, dk * hkv[il]) + qt.row_bytes(tv, dv * hkv[il]) +
                   (qt.row_bytes(tk, idx_head) if idx_head else 0)
                   for il in range(n_layer + (n_mtp if mtp else 0)) if kinds[il] == "F")
    out["per_token"] = per_cell       # bytes per cell: a token of context (MTP cache included when on)
    out["per_sequence"] = out["recurrent"] // rows
    return out


def engine_cache_bytes(geom: dict, n_ctx: int, n_seq: int = 1, kv="f16", restore_points: int = RESTORE_POINTS,
                       mtp: bool = True) -> dict:
    """The bytes maya-qwen4moe keeps for n_ctx inputs per sequence and n_seq sequences (docs/qwen4moe/GPU_DESIGN.md
    2.5, 3.6, 3.7): what fit() and suggest() plan with. Same keys as cache_bytes(), plus "restore_points".

    Per input and QSA layer (the MTP layer included when mtp is on): K and V, 2 * n_head_kv * head values, and the
    pooled-key share, indexer dim / kpool values, all in the KV type, in pages of lcm(256, kpool) cells (3.6); llama.cpp
    instead keeps the raw and the pooled key in every cell (cache_bytes). Per sequence, FP32 unless said (3.7): per
    linear layer the conv window and the state; the PLE history; per QSA layer the unfinished pool's kpool raw keys in
    the KV type; last_h (hc * n_embd floats); and restore_points copies of that block (2.5)."""
    tk, tv = kv_types(kv)
    for what, typ, head in (("K", tk, geom["head_k"]), ("V", tv, geom["head_v"])):
        blck = qt.TYPE_SIZE[typ][0]
        if blck > 1 and head % blck:
            raise ValueError(f"{what} cache type {typ} with block size {blck} does not divide the head size {head}")
    n_layer, n_mtp = geom["n_layer"], geom["n_mtp"]
    kinds = geom["kinds"]
    hkv = geom["n_head_kv"]
    hkv = hkv if isinstance(hkv, list) else [hkv] * (n_layer + n_mtp)
    n_seq = max(1, int(n_seq))
    ix = geom["indexer"] or {}
    idim, kp = int(ix.get("dim") or 0), int(ix.get("kpool") or 0)
    page = 256 * kp // math.gcd(256, kp) if kp else 256
    n_ctx_seq = qt.pad(max(1, int(n_ctx)), page)
    cells = n_ctx_seq * n_seq
    dk, dv = geom["head_k"], geom["head_v"]
    idx_page = (qt.row_bytes(tk, idim) * (page // kp if kp else page)) if idim else 0   # pooled keys of a page
    pool = qt.row_bytes(tk, idim) * kp if idim and kp else 0          # the unfinished pool's raw keys
    s, ple = geom["ssm"], geom.get("ple")
    lin = 4 * (s["conv"] - 1) * (s["inner"] + 2 * s["groups"] * s["state"]) + 4 * s["state"] * s["inner"]
    ple_hist = 4 * (ple["conv"] - 1) * ple["ngram"] * geom["hc"] * geom["n_embd"] if ple else 0
    last_h = 4 * geom["hc"] * geom["n_embd"]
    copies = n_seq * (1 + max(0, int(restore_points)))               # the live state and its restore points

    out = {"n_ctx": n_ctx_seq * n_seq, "n_ctx_seq": n_ctx_seq, "n_stream": n_seq, "cells": cells, "kv": 0,
           "indexer": 0, "rotation": 0, "recurrent": 0, "mtp": 0, "layers": [], "mtp_layers": [], "restore_points": 0}
    state = 0

    def qsa(il):
        kvb = (qt.row_bytes(tk, dk * hkv[il]) + qt.row_bytes(tv, dv * hkv[il])) * cells
        return kvb, idx_page * (cells // page), pool

    for il in range(n_layer):
        if kinds[il] == "F":
            kvb, idx, st = qsa(il)
            out["kv"] += kvb
            out["indexer"] += idx
        else:
            kvb = idx = 0
            st = lin + (ple_hist if ple and ple["layer"] == il else 0)
        st += last_h if il == n_layer - 1 else 0
        state += st
        out["recurrent"] += st * copies
        out["layers"].append(kvb + idx + st * copies)
    per_cell = sum(qt.row_bytes(tk, dk * hkv[il]) + qt.row_bytes(tv, dv * hkv[il])
                   for il in range(n_layer) if kinds[il] == "F")
    if mtp and n_mtp:
        for il in range(n_layer, n_layer + n_mtp):          # the MTP layer: its K/V, pooled keys, pool and h
            kvb, idx, st = qsa(il)
            st += last_h
            state += st
            b = kvb + idx + st * copies
            out["mtp"] += b
            out["mtp_layers"].append(b)
            per_cell += qt.row_bytes(tk, dk * hkv[il]) + qt.row_bytes(tv, dv * hkv[il])
    n_qsa = sum(1 for il in range(n_layer) if kinds[il] == "F") + (n_mtp if mtp else 0)
    out["restore_points"] = state * n_seq * max(0, int(restore_points))
    out["target"] = out["kv"] + out["indexer"] + out["recurrent"]
    out["total"] = out["target"] + out["mtp"]
    out["per_token"] = per_cell + n_qsa * idx_page // page  # bytes per input (MTP included when on)
    out["per_sequence"] = state                             # the uncuttable block of one sequence (one restore point)
    return out


# ---------------------------------------------------------------------------------------------------------------
# hardware

def setup_reserve_mib(vendor: str, unified: bool = False, os_name: str = "linux") -> int:
    """The VRAM Maya's setup keeps free on each GPU (maya.py hip_reserve_mib): the desktop and other programs on an
    AMD GPU allocate beside the engine - 3072 MiB, 1024 on an AMD unified-memory APU under Linux. NVIDIA and Intel:
    none (the plan's --reserve-gb, set by hand)."""
    if vendor == "amd":
        return 1024 if unified and os_name == "linux" else 3072
    return 0


def make_hw(gpus=(), ram_gib: float = 0.0, unified: bool = False, os_name: str = "linux", reserve_mib=None,
            vendor: str = "nvidia") -> dict:
    """The hardware description fit() and suggest() take. gpus: VRAM GiB numbers, (GiB, vendor) pairs or dicts
    {"vram_gib" (or Maya's "vram_gb"), "vendor", "reserve_mib", "name"}; reserve_mib (all GPUs) or a GPU's own
    reserve_mib overrides Maya's setup reserve; os_name "linux" or "windows" (counts a unified pool)."""
    out = []
    for g in gpus:
        if isinstance(g, (int, float)):
            g = {"vram_gib": g}
        elif isinstance(g, (tuple, list)):
            g = {"vram_gib": g[0], "vendor": g[1] if len(g) > 1 else vendor}
        vram = float(g.get("vram_gib", g.get("vram_gb", 0)) or 0)
        ven = str(g.get("vendor") or vendor).lower()
        res = g.get("reserve_mib", reserve_mib)
        res = setup_reserve_mib(ven, unified, os_name) if res is None else int(res)
        out.append({"vram_gib": vram, "vendor": ven, "reserve_mib": res, "name": g.get("name", "")})
    return {"gpus": out, "ram_gib": float(ram_gib), "unified": bool(unified), "os": os_name}


def hw_from_pc(pc: dict, ram_gib: float, os_name=None, unified=None) -> dict:
    """make_hw from Maya's PC description ({"backend", "gpus": [{"vram_gb", "name", "arch", "integrated"}]}) and the
    RAM (maya.py mem_gb()[0]). unified None: an integrated GPU, gfx1151, a Ryzen AI Max / Radeon 8040S-8060S name or
    an Apple GPU counts as unified memory, as maya.py hip_unified_memory decides it."""
    vendor = {"cuda": "nvidia", "hip": "amd", "rocm": "amd", "intel": "intel", "sycl": "intel",
              "metal": "apple"}.get(str(pc.get("backend", "")).lower(), "nvidia")
    gpus = [{"vram_gib": g.get("vram_gb", 0), "vendor": g.get("vendor") or vendor, "name": g.get("name", "")}
            for g in pc.get("gpus") or []]
    if unified is None:
        apu = re.compile(r"Ryzen AI Max|Radeon(?:\s*\(TM\))?\s+80[4-6]\dS", re.I)
        unified = vendor == "apple" or any(g.get("integrated") or g.get("arch") == "gfx1151" or
                                           apu.search(str(g.get("name", ""))) for g in pc.get("gpus") or [])
    os_name = os_name or ("windows" if os.name == "nt" else "linux")
    return make_hw(gpus, ram_gib, unified=unified, os_name=os_name)


def ram_margin(ram_gib: float) -> int:
    """RAM kept free for the OS and other programs: max(8 GiB, 10% of the RAM) (maya.py apu_margin_gb)."""
    return int(max(8.0, 0.1 * ram_gib) * GIB)


def unified_pool(hw: dict) -> int:
    """A unified-memory PC's one pool (maya.py apu_memory): Linux draws the GPU's memory from the RAM (the larger
    figure); Windows counts the GPU's carve-out beside the RAM (the sum)."""
    vram = max((g["vram_gib"] for g in hw["gpus"]), default=0.0)
    ram = hw["ram_gib"]
    return int((max(vram, ram) if hw["os"] == "linux" else vram + ram) * GIB)


def gpu_budget(g: dict) -> int:
    """VRAM the model and its cache may use on one GPU: its VRAM less the reserve, the runtime and the work buffers."""
    return int(g["vram_gib"] * GIB) - (g["reserve_mib"] + RUNTIME_MIB + WORK_MIB) * MIB


# ---------------------------------------------------------------------------------------------------------------
# the model

_TABLE = {}


def load_table(path: str = qt.TABLE) -> dict:
    if path not in _TABLE:
        _TABLE[path] = qt.load_table(path)
    return _TABLE[path]


def quants(table=None) -> list:
    """The quants of the table, smallest main file first."""
    table = table or load_table()
    return sorted(table["quants"], key=lambda q: table["quants"][q]["main_bytes"])


def load_model(quant: str, table=None) -> dict:
    """{"name", "geometry", "facts" (a quant entry of the table), "vision", "mtp_file"} for a quant of the table or
    a GGUF file (any shard of a split one)."""
    table = table or load_table()
    if quant in table["quants"]:
        return {"name": quant, "geometry": table["geometry"], "facts": table["quants"][quant],
                "vision": table["mmproj"].get("mmproj-F16.gguf", [0, 0])[1], "mtp_file": table.get("mtp_file")}
    if str(quant).endswith(".gguf") or os.path.isfile(str(quant)):
        heads = [qt.read_gguf_header(p) for p in qt.shard_paths(str(quant))]
        vocab = next((d[1] for h in heads for n, d, *_ in h["tensors"] if n == "token_embd.weight"), 0)
        geom = qt.geometry(heads[0]["kv"], vocab)
        files = [{"path": h["path"], "size": h["size"], "tensors": h["tensors"]} for h in heads]
        vision = os.path.join(os.path.dirname(str(quant)), "mmproj-F16.gguf")
        vision = sum(qt.tensor_bytes(d, t) for _, d, t, _ in qt.read_gguf_header(vision)["tensors"]) \
            if os.path.isfile(vision) else table["mmproj"].get("mmproj-F16.gguf", [0, 0])[1]
        return {"name": os.path.basename(str(quant)), "geometry": geom, "facts": qt.quant_facts(files, geom),
                "vision": vision, "mtp_file": None}
    raise ValueError(f"unknown quant {quant!r}; the quants are {', '.join(quants(table))} (or give a GGUF path)")


def _parts(model: dict, opts: dict) -> dict:
    """The byte counts a placement moves around, for these options."""
    f, geom = model["facts"], model["geometry"]
    n_expert = max(1, geom["n_expert"])
    mtp = opts["mtp"] if geom["n_mtp"] else "off"
    if mtp == "file" and not model.get("mtp_file"):
        raise ValueError("no separate MTP file is known for this model (use --mtp main or off)")
    if mtp == "main":
        mtp_exp, mtp_other, mtp_embd = f["mtp"][0], f["mtp"][1], 0
    elif mtp == "file":
        mf = model["mtp_file"]
        mtp_exp, mtp_other, mtp_embd = mf["mtp"][0], mf["mtp"][1] + mf["output"], mf["token_embd"][0]
    else:
        mtp_exp = mtp_other = mtp_embd = 0
    head = f["output"] + (f["token_embd"][0] if f["tied"] else 0)
    return {"experts": [e for e, _ in f["layers"]], "other": [o for _, o in f["layers"]], "n_expert": n_expert,
            "head": head, "mtp_experts": mtp_exp, "mtp_other": mtp_other, "mtp": mtp,
            "vision": model["vision"] + VISION_WORK_MIB * MIB if opts["vision"] else 0,
            "token_embd": f["token_embd"][0] + mtp_embd, "engram": f["engram_bytes"],
            # every weight, for a placement in RAM or in one unified pool
            "weights": f["main_bytes"] - sum(f["mtp"]) + mtp_exp + mtp_other + mtp_embd,
            "n_rs_seq": MTP_DRAFTS if mtp != "off" else 0}


def _cache(model, parts, opts, n_ctx):
    """The engine's cache for n_ctx tokens per sequence (engine_cache_bytes), with llama.cpp's total for the same
    settings beside it as a cross-reference ("llama_cpp_total"): llama.cpp's n_ctx is the total over the sequences,
    each getting n_ctx / n_seq (llama-context.cpp:400-401), so the total asked of it is n_ctx times the sequences."""
    c = engine_cache_bytes(model["geometry"], n_ctx, opts["parallel"], opts["kv"], RESTORE_POINTS,
                           parts["mtp"] != "off")
    c["llama_cpp_total"] = cache_bytes(model["geometry"], n_ctx * opts["parallel"], opts["parallel"], opts["kv"],
                                       parts["n_rs_seq"], parts["mtp"] != "off", opts["unified_kv"])["total"]
    return c


def _split(sizes: list, caps: list, first: int, last: int):
    """Contiguous layer ranges, one per GPU, such that each GPU holds its layers' sizes (the first GPU also `first`,
    the last also `last`) within its cap: in proportion to the caps where that fits, else filling each GPU in turn.
    None when no split fits."""
    n_gpu = len(caps)

    def ok(bounds):
        return all(sum(sizes[a:b]) + (first if g == 0 else 0) + (last if g == n_gpu - 1 else 0) <= caps[g]
                   for g, (a, b) in enumerate(bounds))

    total, cap_sum = sum(sizes) + first + last, sum(max(0, c) for c in caps)
    bounds, start, used, target = [], 0, first, 0.0
    for g in range(n_gpu - 1):
        target += total * max(0, caps[g]) / cap_sum if cap_sum > 0 else 0
        end = start
        while end < len(sizes) and used + sizes[end] <= target:
            used += sizes[end]
            end += 1
        bounds.append((start, end))
        start = end
    bounds.append((start, len(sizes)))
    if ok(bounds):
        return bounds
    bounds, start = [], 0
    for g in range(n_gpu - 1):
        used, end = first if g == 0 else 0, start
        while end < len(sizes) and used + sizes[end] <= caps[g]:
            used += sizes[end]
            end += 1
        bounds.append((start, end))
        start = end
    bounds.append((start, len(sizes)))
    return bounds if ok(bounds) else None


def _place(model: dict, hw: dict, n_ctx: int, mode: str, opts: dict):
    """The placement of the model at n_ctx in a mode ("gpu": every weight on the GPUs; "gpu+ram": routed experts
    the GPUs cannot hold in RAM; "unified"; "cpu"), or None when it does not fit. The result's "ssd_bytes" is what
    RAM is short of in gpu+ram mode (those experts would be read from the SSD)."""
    parts = _parts(model, opts)
    cache = _cache(model, parts, opts, n_ctx)
    ram_total = int(hw["ram_gib"] * GIB)
    margin = ram_margin(hw["ram_gib"])
    host = HOST_MIB * MIB
    res = {"mode": mode, "context": qt.pad(n_ctx, 256), "cache": cache, "gpus": [], "ssd_bytes": 0}
    if mode in ("cpu", "unified"):
        need = parts["weights"] + parts["engram"] + cache["total"] + parts["vision"] + host
        if mode == "cpu":
            avail = ram_total - margin
            ram = {"weights": parts["weights"], "engram": parts["engram"], "cache": cache["total"],
                   "vision": parts["vision"]}
        else:
            g = hw["gpus"][0]
            kept = (g["reserve_mib"] + RUNTIME_MIB + WORK_MIB) * MIB
            need += kept
            avail = unified_pool(hw) - margin
            ram = {"weights": parts["weights"], "engram": parts["engram"], "cache": cache["total"],
                   "vision": parts["vision"], "gpu_kept_free": kept, "pool": unified_pool(hw)}
        if need > avail:
            return None
        ram.update({"host": host, "kept_free": margin, "used": need + margin, "free": avail - need,
                    "total": ram_total})
        res["ram"] = ram
        return res
    # a GPU with no room beside its reserve, runtime and work buffers takes no part
    gpus = [(i, g) for i, g in enumerate(hw["gpus"]) if gpu_budget(g) > 0]
    if not gpus:
        return None
    caps = [gpu_budget(g) for _, g in gpus]
    layer_cache = cache["layers"]
    last = parts["head"] + parts["mtp_other"] + cache["mtp"]
    n_expert = parts["n_expert"]
    if mode == "gpu":
        sizes = [o + e + c for o, e, c in zip(parts["other"], parts["experts"], layer_cache)]
        bounds = _split(sizes, caps, parts["vision"], last + parts["mtp_experts"])
    else:
        sizes = [o + c for o, c in zip(parts["other"], layer_cache)]
        bounds = _split(sizes, caps, parts["vision"], last)
    if bounds is None:
        return None
    spilled = 0
    for gi, ((a, b), (index, g), cap) in enumerate(zip(bounds, gpus, caps)):
        is_last = gi == len(gpus) - 1
        trunk = sum(parts["other"][a:b])
        exp_trunk = sum(parts["experts"][a:b])
        exp_mtp = parts["mtp_experts"] if is_last else 0
        # one expert of every layer on this GPU (the MTP block counts as a layer): the unit of the expert cache
        per_expert = (exp_trunk + exp_mtp) // n_expert
        cache_g = sum(layer_cache[a:b]) + (cache["mtp"] if is_last else 0)
        fixed = trunk + cache_g + (parts["vision"] if gi == 0 else 0) + \
            (parts["head"] + parts["mtp_other"] if is_last else 0)
        if mode == "gpu" or per_expert == 0:
            k = n_expert
        else:
            k = max(0, min(n_expert, (cap - fixed) // per_expert))
        on_trunk, on_mtp = exp_trunk * k // n_expert, exp_mtp * k // n_expert
        spilled += exp_trunk - on_trunk + exp_mtp - on_mtp
        kept = (g["reserve_mib"] + RUNTIME_MIB + WORK_MIB) * MIB
        used = fixed + on_trunk + on_mtp + kept
        res["gpus"].append({
            "index": index, "vendor": g["vendor"], "vram_gib": g["vram_gib"], "layers": [a, b - 1] if b > a else None,
            "trunk": trunk, "experts": on_trunk, "experts_per_layer": k, "head": parts["head"] if is_last else 0,
            "mtp": parts["mtp_other"] + on_mtp if is_last else 0, "vision": parts["vision"] if gi == 0 else 0,
            "cache": cache_g, "kept_free": kept, "reserve_mib": g["reserve_mib"], "used": used,
            "free": int(g["vram_gib"] * GIB) - used, "unused": False})
    for index, g in enumerate(hw["gpus"]):
        if gpu_budget(g) <= 0:
            res["gpus"].append({"index": index, "vendor": g["vendor"], "vram_gib": g["vram_gib"], "layers": None,
                                "trunk": 0, "experts": 0, "experts_per_layer": 0, "head": 0, "mtp": 0, "vision": 0,
                                "cache": 0, "kept_free": 0, "reserve_mib": g["reserve_mib"], "used": 0,
                                "free": int(g["vram_gib"] * GIB), "unused": True})
    res["gpus"].sort(key=lambda e: e["index"])
    need = parts["engram"] + parts["token_embd"] + spilled + host
    ssd = max(0, need + margin - ram_total)      # spilled experts the RAM cannot hold: read from the SSD
    if ssd and (mode == "gpu" or ssd > spilled):
        return None                  # not even the n-gram table and the token embedding fit beside the OS margin
    res["ssd_bytes"] = ssd
    held = need - ssd                            # what the RAM holds
    res["ram"] = {"engram": parts["engram"], "token_embd": parts["token_embd"], "experts": spilled - ssd,
                  "host": host, "kept_free": margin, "used": held + margin, "free": ram_total - margin - held,
                  "total": ram_total}
    return res


def _max_context(model, hw, mode, opts, cap=MAX_CONTEXT) -> int:
    """The largest context (a multiple of 256, at most cap) whose placement in this mode fits without the SSD."""
    def fits(n):
        p = _place(model, hw, n, mode, opts)
        return p is not None and not p["ssd_bytes"]

    lo, hi = 0, cap // 256
    if not fits(256):
        return 0
    lo = 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(mid * 256):
            lo = mid
        else:
            hi = mid - 1
    return lo * 256


def _step(n: int) -> int:
    """The largest of CONTEXTS at most n, else the largest power of two at most n (at least MIN_CONTEXT), else 0."""
    steps = [c for c in CONTEXTS if c <= n]
    if steps:
        return steps[-1]
    p = 1 << (max(1, n).bit_length() - 1)
    return p if p >= MIN_CONTEXT else 0


def _modes(hw) -> list:
    if not hw["gpus"]:
        return ["cpu"]
    if hw["unified"]:
        return ["unified"]
    return ["gpu", "gpu+ram", "cpu"]


def _opts(parallel=1, kv="f16", mtp="main", vision=True, unified_kv=False) -> dict:
    if mtp not in ("main", "file", "off"):
        raise ValueError(f"mtp must be main, file or off, not {mtp!r}")
    kv_types(kv)
    return {"parallel": max(1, int(parallel)), "kv": kv, "mtp": mtp, "vision": bool(vision),
            "unified_kv": bool(unified_kv)}


def fit(hw: dict, quant: str, context=None, *, parallel: int = 1, kv="f16", mtp: str = "main", vision: bool = True,
        unified_kv: bool = False, table=None) -> dict:
    """Where the quant (a name of the table, or a GGUF path) goes on this hardware, at `context` tokens or, with
    None, at the context the planner picks: the largest of CONTEXTS that fits with every weight on the GPUs (at least
    32K); else 32K with the routed experts the GPUs cannot hold in RAM; else on the CPU. See the module doc."""
    opts = _opts(parallel, kv, mtp, vision, unified_kv)
    if context and not 0 < int(context) <= MAX_CONTEXT:
        raise ValueError(f"context must be 1..{MAX_CONTEXT} tokens, not {context}")
    model = load_model(quant, table)
    modes = _modes(hw)
    plan = None
    gpu_mode = "unified" if hw["unified"] else "gpu"
    max_gpu = _max_context(model, hw, gpu_mode, opts) if hw["gpus"] else 0
    if context:
        n = qt.pad(int(context), 256)
        for mode in modes:
            if _place_ok(model, hw, n, mode, opts):
                plan = _place(model, hw, n, mode, opts)
                break
        if plan is None and "gpu+ram" in modes:
            plan = _place(model, hw, n, "gpu+ram", opts)     # it may fit with the SSD as a third tier
    else:
        for mode in modes:
            if mode in ("gpu", "unified"):
                n = _step(max_gpu) if max_gpu >= PARTIAL_CONTEXT else 0
            elif mode == "gpu+ram":
                n = PARTIAL_CONTEXT if _place_ok(model, hw, PARTIAL_CONTEXT, mode, opts) else 0
            else:
                n = _step(_max_context(model, hw, mode, opts))
                n = n if n >= PARTIAL_CONTEXT else 0
            if n:
                plan = _place(model, hw, n, mode, opts)
                break
        if plan is None:   # nothing reaches 32K: the first mode that fits a smaller context
            for mode in modes:
                n = _step(_max_context(model, hw, mode, opts))
                if n:
                    plan = _place(model, hw, n, mode, opts)
                    break
    f = model["facts"]
    out = {"fits": plan is not None and not plan["ssd_bytes"], "quant": model["name"],
           "mode": plan["mode"] if plan else None, "context": plan["context"] if plan else 0,
           "max_context": _max_context(model, hw, plan["mode"], opts) if plan else 0, "max_context_gpu": max_gpu,
           "parallel": opts["parallel"], "kv": "/".join(kv_types(kv)), "mtp": _parts(model, opts)["mtp"],
           "vision": opts["vision"], "main_file_bytes": sum(s for _, s in f["main"]), "main_bytes": f["main_bytes"],
           "engram_bytes": f["engram_bytes"], "cache": None, "gpus": [], "ram": None, "ssd_bytes": 0,
           "notes": [], "why": ""}
    if plan:
        c = plan["cache"]
        out.update({"cache": {k: c[k] for k in ("n_ctx", "cells", "kv", "indexer", "rotation", "recurrent", "mtp",
                                                 "total", "per_token", "per_sequence", "restore_points",
                                                 "llama_cpp_total")},
                    "gpus": plan["gpus"], "ram": plan["ram"], "ssd_bytes": plan["ssd_bytes"]})
    _explain(out, model, hw, opts, plan, context)
    return out


def _place_ok(model, hw, n, mode, opts) -> bool:
    p = _place(model, hw, n, mode, opts)
    return p is not None and not p["ssd_bytes"]


def _gib(b) -> str:
    return f"{b / GIB:.2f} GiB"


def _explain(out, model, hw, opts, plan, context):
    """The notes and, when it does not fit, the reason."""
    notes = out["notes"]
    parts = _parts(model, opts)
    if any(g["vendor"] == "amd" for g in hw["gpus"]):
        notes.append("AMD: " + ", ".join(f"{g['reserve_mib']} MiB" for g in hw["gpus"]) +
                     " kept free on each GPU, as Maya's setup writes it for the desktop beside the engine")
    for i, g in enumerate(hw["gpus"]):
        if gpu_budget(g) <= 0 and not hw["unified"]:
            notes.append(f"GPU {i} ({g['vram_gib']:g} GiB) has no room beside its reserve, runtime and work buffers "
                         f"({(g['reserve_mib'] + RUNTIME_MIB + WORK_MIB) / 1024:.2f} GiB): it is not used")
    trunk = sum(parts["other"]) + parts["head"] + parts["mtp_other"] + parts["vision"]
    room = sum(max(0, gpu_budget(g)) for g in hw["gpus"])
    if plan is None or out["ssd_bytes"]:
        n = qt.pad(int(context), 256) if context else MIN_CONTEXT
        at = f" at {n}" if context else f" even at {MIN_CONTEXT}"
        cache = _cache(model, parts, opts, n)["total"]
        host, margin, ram = HOST_MIB * MIB, ram_margin(hw["ram_gib"]), int(hw["ram_gib"] * GIB)
        ram_fixed = parts["engram"] + parts["token_embd"] + host      # what the RAM holds in every mode
        whole = parts["weights"] + parts["engram"] + parts["vision"] + cache + host
        if out["ssd_bytes"]:
            out["why"] = (f"the RAM is {_gib(out['ssd_bytes'])} short of the experts the GPUs cannot hold{at}: "
                          "those would be read from the SSD")
        elif hw["unified"]:
            g = hw["gpus"][0]
            whole += (g["reserve_mib"] + RUNTIME_MIB + WORK_MIB) * MIB
            out["why"] = (f"{out['quant']} does not fit{at}: the weights, the n-gram table, the cache and the GPU's "
                          f"work buffers need {_gib(whole)}, the unified memory has {_gib(unified_pool(hw) - margin)} "
                          f"beside the {_gib(margin)} kept free for the OS")
        elif ram_fixed + margin > ram:
            out["why"] = (f"the RAM is too small: the n-gram table ({_gib(parts['engram'])}), the token embedding "
                          f"and the engine need {_gib(ram_fixed)} beside the {_gib(margin)} kept free for the OS, the "
                          f"PC has {hw['ram_gib']:g} GiB")
        else:
            many = len(hw["gpus"]) > 1
            part = _place(model, hw, n, "gpu+ram", opts) if hw["gpus"] else None
            if part is not None:     # the trunk fits the GPUs; the RAM is short of the experts they cannot hold
                spilled = part["ram"]["experts"] + part["ssd_bytes"]
                on_gpu = (f"the GPU{'s hold' if many else ' holds'} the trunk and the cache, the RAM is "
                          f"{_gib(part['ssd_bytes'])} short of the {_gib(spilled)} of experts left over; ")
            elif hw["gpus"]:
                on_gpu = (f"the GPU{'s hold' if many else ' holds'} {_gib(room)} beside the reserve and work "
                          f"buffers, the trunk, head and vision tower need {_gib(trunk)} and the cache "
                          f"{_gib(cache)}; ")
            else:
                on_gpu = ""
            out["why"] = (f"{out['quant']} does not fit{at}: {on_gpu}on the CPU the weights, the n-gram table and the "
                          f"cache need {_gib(whole)}, the RAM has {_gib(ram - margin)} beside the {_gib(margin)} kept "
                          "free for the OS")
        if plan is None:
            return
    mode = plan["mode"]
    if mode == "gpu+ram":
        ks = [g["experts_per_layer"] for g in plan["gpus"] if not g["unused"]]
        rest = f"the other {_gib(plan['ram']['experts'])} are read from RAM"
        if plan["ssd_bytes"]:
            rest = (f"the other {_gib(plan['ram']['experts'] + plan['ssd_bytes'])} are read from RAM "
                    f"({_gib(plan['ram']['experts'])}) and the SSD ({_gib(plan['ssd_bytes'])})")
        notes.append(f"{'/'.join(map(str, ks))} of {parts['n_expert']} experts per layer stay on the GPU"
                     f"{'s' if len(ks) > 1 else ''}; {rest}")
    if mode == "cpu" and hw["gpus"]:
        many = len(hw["gpus"]) > 1
        what = "the trunk" if trunk > room else f"the trunk with the cache of {plan['context']} tokens"
        notes.append(f"the GPU{'s' if many else ''} cannot hold {what}: its non-expert weights, the head and the "
                     f"vision tower take {_gib(trunk)} before any cache, the GPU{'s have' if many else ' has'} "
                     f"{_gib(room)} beside the reserve and work buffers; the model runs on the CPU")
    if mode != "cpu":
        notes.append(f"the n-gram table ({_gib(parts['engram'])}) stays in RAM: 16 of its rows are read per token")
    if out["max_context"] >= MAX_CONTEXT:
        notes.append("the full trained context (1M) fits")


def suggest(hw: dict, *, parallel: int = 1, kv="f16", mtp: str = "main", vision: bool = True, table=None,
            floor: int = CONTEXT_FLOOR) -> dict:
    """The quant the setup suggests (D7), with its placement:
      1. the largest quant from UD-Q4_K_XL up (BF16 left out: NOT_SUGGESTED) whose main file fits the GPUs with room
         for a `floor` context (CONTEXT_FLOOR, 256K);
      2. else UD-Q4_K_XL whole on the GPUs, at the largest context from 32K that fits;
      3. else UD-Q4_K_XL with part of the experts in RAM, at 32K (a small GPU with enough RAM);
      4. else the largest smaller quant whole on the GPUs at 32K or more, else with experts in RAM at 32K;
      5. else (no GPU, or none that holds the trunk) the CPU: UD-Q4_K_XL if the RAM holds it at 32K or more, else
         the largest smaller quant that does.
    Returns {"quant", "context", "mode", "rule", "why", "floor", "floor_why", "plan"}; quant None when nothing
    fits."""
    table = table or load_table()
    opts = _opts(parallel, kv, mtp, vision)
    q_all = [q for q in reversed(quants(table)) if q not in NOT_SUGGESTED]
    floor_bytes = table["quants"][QUALITY_FLOOR]["main_bytes"]
    upper = [q for q in q_all if table["quants"][q]["main_bytes"] >= floor_bytes]
    lower = [q for q in q_all if table["quants"][q]["main_bytes"] < floor_bytes]
    gpu_mode = "unified" if hw["unified"] else "gpu"
    pick = None
    models = {}

    def model(q):
        if q not in models:
            models[q] = load_model(q, table)
        return models[q]

    def gpu_ctx(q):
        return _max_context(model(q), hw, gpu_mode, opts) if hw["gpus"] else 0

    if hw["gpus"]:
        for q in upper:
            m = gpu_ctx(q)
            if m >= floor:
                pick = (q, max(floor, _step(m)), 1, f"the largest quant whose main file fits the GPU"
                        f"{'s' if len(hw['gpus']) > 1 else ''} with room for a {floor // 1024}K context")
                break
        if pick is None:
            m = gpu_ctx(QUALITY_FLOOR)
            if m >= PARTIAL_CONTEXT:
                pick = (QUALITY_FLOOR, _step(m), 2, f"no quant from {QUALITY_FLOOR} up leaves room for a "
                        f"{floor // 1024}K context; {QUALITY_FLOOR} fits whole at {_step(m) // 1024}K")
        if pick is None and not hw["unified"] and _place_ok(model(QUALITY_FLOOR), hw, PARTIAL_CONTEXT, "gpu+ram", opts):
            pick = (QUALITY_FLOOR, PARTIAL_CONTEXT, 3, f"{QUALITY_FLOOR} with part of the experts in RAM: the GPU "
                    "holds the trunk, the cache and as many experts as fit")
        if pick is None:
            for q in lower:
                m = gpu_ctx(q)
                if m >= PARTIAL_CONTEXT:
                    pick = (q, _step(m), 4, f"below {QUALITY_FLOOR}: the largest quant that fits whole at "
                            f"{_step(m) // 1024}K or more")
                    break
        if pick is None and not hw["unified"]:
            for q in lower:
                if _place_ok(model(q), hw, PARTIAL_CONTEXT, "gpu+ram", opts):
                    pick = (q, PARTIAL_CONTEXT, 4, f"below {QUALITY_FLOOR}, with part of the experts in RAM")
                    break
    if pick is None and not hw["unified"]:
        for q in [QUALITY_FLOOR] + lower:
            m = _max_context(model(q), hw, "cpu", opts)
            if m >= PARTIAL_CONTEXT:
                why = "no GPU" if not hw["gpus"] else "the GPU cannot hold the trunk"
                pick = (q, _step(m), 5, f"{why}: the model runs on the CPU from RAM"
                        + ("" if q == QUALITY_FLOOR else f" ({QUALITY_FLOOR} does not fit)"))
                break
    if pick is None:
        plan = fit(hw, QUALITY_FLOOR, parallel=parallel, kv=kv, mtp=mtp, vision=vision, table=table)
        return {"quant": None, "context": 0, "mode": None, "rule": 0, "floor": floor, "floor_why": CONTEXT_FLOOR_WHY,
                "plan": plan, "why": "no quant fits this PC: " + (plan["why"] or "not even the smallest at 32K")}
    q, ctx, rule, why = pick
    plan = fit(hw, q, ctx, parallel=parallel, kv=kv, mtp=mtp, vision=vision, table=table)
    return {"quant": q, "context": ctx, "mode": plan["mode"], "rule": rule, "why": why, "floor": floor,
            "floor_why": CONTEXT_FLOOR_WHY, "plan": plan}


# ---------------------------------------------------------------------------------------------------------------
# command line

def _hw_from_args(a) -> dict:
    gpus = []
    for spec in a.gpu or []:
        size, _, ven = str(spec).partition(":")
        gpus.append({"vram_gib": float(size), "vendor": (ven or a.vendor).lower()})
    return make_hw(gpus, a.ram, unified=a.unified, os_name=a.os, reserve_mib=a.reserve_mib, vendor=a.vendor)


_RAM_LABELS = {"engram": "n-gram table", "token_embd": "token embedding", "experts": "experts", "host": "engine",
               "kept_free": "kept free for the OS", "gpu_kept_free": "kept free for the GPU", "weights": "weights"}


def describe(plan: dict) -> list:
    """Human-readable lines for a fit() result."""
    lines = []
    c = plan["cache"]
    head = f"{plan['quant']}: main file {plan['main_file_bytes'] / 1e9:.2f} GB, n-gram table " \
           f"{plan['engram_bytes'] / 1e9:.2f} GB"
    if not plan["mode"]:
        return [head, f"  does not fit: {plan['why']}"]
    where = {"gpu": "every weight on the GPUs", "gpu+ram": "experts partly in RAM", "unified": "one unified pool",
             "cpu": "on the CPU"}[plan["mode"]]
    largest = f"largest that fits: {plan['max_context']}" if plan["max_context"] else "none fits without the SSD"
    lines.append(f"{head}; {where}, context {plan['context']} ({largest})")
    if c:
        lines.append(f"  cache: {c['per_token'] / 1024:.2f} KiB per token, {c['per_sequence'] / MIB:.2f} MiB per "
                     f"sequence; {_gib(c['total'])} at {c['n_ctx']} (KV {_gib(c['kv'])}, indexer "
                     f"{_gib(c['indexer'])}, state {_gib(c['recurrent'])} with {RESTORE_POINTS} restore points per "
                     f"sequence, MTP {_gib(c['mtp'])}; llama.cpp would keep {_gib(c['llama_cpp_total'])})")
    for g in plan["gpus"]:
        if g.get("unused"):
            lines.append(f"  GPU {g['index']} ({g['vendor']}, {g['vram_gib']:g} GiB): not used, no room beside its "
                         "reserve and work buffers")
            continue
        layers = f"layers {g['layers'][0]}-{g['layers'][1]}" if g["layers"] else "no layers"
        lines.append(f"  GPU {g['index']} ({g['vendor']}, {g['vram_gib']:g} GiB): {layers}, trunk {_gib(g['trunk'])}, "
                     f"experts {_gib(g['experts'])} ({g['experts_per_layer']} per layer), head {_gib(g['head'])}, "
                     f"MTP {_gib(g['mtp'])}, vision {_gib(g['vision'])}, cache {_gib(g['cache'])}, kept free "
                     f"{_gib(g['kept_free'])}; free {_gib(g['free'])}")
    r = plan["ram"]
    if r:
        items = ", ".join(f"{_RAM_LABELS.get(k, k.replace('_', ' '))} {_gib(v)}" for k, v in r.items()
                          if k not in ("used", "free", "total", "pool") and v)
        lines.append(f"  RAM ({r['total'] / GIB:g} GiB): {items}; free {_gib(r['free'])}")
    if plan["ssd_bytes"]:
        lines.append(f"  SSD: {_gib(plan['ssd_bytes'])} of experts would be read from the SSD")
    lines += [f"  note: {n}" for n in plan["notes"]]
    if plan["why"] and plan["mode"]:
        lines.append(f"  {plan['why']}")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gpu", action="append", help="a GPU's VRAM in GiB, optionally :vendor (repeat per GPU)")
    ap.add_argument("--vendor", default="nvidia", choices=("nvidia", "amd", "intel", "apple"))
    ap.add_argument("--ram", type=float, default=0.0, help="system RAM in GiB")
    ap.add_argument("--unified", action="store_true", help="unified memory (an APU): GPU and RAM are one pool")
    ap.add_argument("--os", default="windows" if os.name == "nt" else "linux", choices=("linux", "windows"))
    ap.add_argument("--reserve-mib", type=int, help="VRAM kept free on each GPU (default: Maya's setup reserve)")
    ap.add_argument("--quant", help="a quant of tools/qwen4/quant_table.json")
    ap.add_argument("--gguf", help="a GGUF file (any shard of a split one), read with the header reader")
    ap.add_argument("--context", type=int, help="the context to plan (default: the planner picks it)")
    ap.add_argument("--parallel", type=int, default=1, help="sequences served at once")
    ap.add_argument("--kv", default="f16", help="cache types: f16, q8_0, q4_0, k8v4, K/V ... (default f16)")
    ap.add_argument("--mtp", default="main", choices=("main", "file", "off"),
                    help="MTP drafting from the main file's block (D8), the separate Q8_0 file, or off")
    ap.add_argument("--no-vision", action="store_true", help="leave the vision tower (mmproj-F16) out")
    ap.add_argument("--table", default=qt.TABLE, help="the quant table (default: %(default)s)")
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    a = ap.parse_args(argv)
    if a.context is not None and not 0 < a.context <= MAX_CONTEXT:
        ap.error(f"--context must be 1..{MAX_CONTEXT}")
    try:
        hw = _hw_from_args(a)
        table = load_table(a.table)
        kw = {"parallel": a.parallel, "kv": a.kv, "mtp": a.mtp, "vision": not a.no_vision, "table": table}
        if a.quant or a.gguf:
            result = fit(hw, a.gguf or a.quant, a.context, **kw)
            ok = result["fits"]
            text = describe(result)
        else:
            result = suggest(hw, **kw)
            ok = result["quant"] is not None
            text = ([f"suggested: {result['quant']} at {result['context']} (rule {result['rule']}: {result['why']})"]
                    if ok else [f"nothing to suggest: {result['why']}"]) + describe(result["plan"])
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    try:
        print(json.dumps(result, indent=1) if a.json else "\n".join(text))
    except BrokenPipeError:
        sys.stderr.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
