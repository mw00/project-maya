#!/usr/bin/env python3
# Project Maya - qwen4moe
#
# trace.py: layer-by-layer comparison of named activations at a few positions of a real-file prompt, between
# llama.cpp runs (q4_oracle --prompt-ids NAME=FILE[@U] --dump-pos LIST, or make_real_oracle.py tiled_off --dump-pos)
# and the CPU reference engine (q4_real_forced --dump-pos LIST --dump FILE). README.md, "Tracing a position".
# Specification: llama.cpp PR #33626 (commit c1ba741d), MIT
#
# usage: trace.py REF.dump.q4o [--spread NAME=FILE ...] [--engine NAME=FILE ...] [--positions LIST]
#                 [--factor F] [--floor X] [--layers] [--json OUT]
#   REF       the reference dump (llama.cpp with GGML_CPU_TILED_MM=0, all tokens in one call)
#   --spread  other llama.cpp dumps of the same tokens (tiled on; token by token): llama.cpp's own spread is, per
#             position and tensor, the largest distance of these from REF
#   --engine  engine dumps (FP32; --act-round), each set against REF and the spread
#
# Distance of a tensor x from the reference r at one position: |x - r|_2 / |r|_2 over its values. For each engine
# dump and position the script prints the first tensor, in the reference's evaluation order, where the engine is
# further from REF than --factor (default 10) times llama.cpp's spread and than --floor (default 1e-4), and then,
# layer by layer, the distances of the block output (l_last) and the routing: the experts of ffn_moe_topk that are
# not in the reference's top-8, with the router logits of the expert that left and of the one that came in, the
# reference's and the engine's (a swap where the two are within a hair of each other is a near-tie that any rounding
# can flip; the engine's gap against the reference's is its error there).

import argparse
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tools", "qwen4"))

import q4oracle  # noqa: E402

META = ("dump_positions", "tokens", "process_sizes")
LAYER = re.compile(r"^(.*)-(\d+)(#\d+)?$")


def load(path):
    recs = q4oracle.read(path)
    pos = [int(x) for x in recs["dump_positions"].tolist()]
    names = [k for k in recs if k not in META]
    return {"path": path, "pos": pos, "tokens": recs["tokens"].tolist(), "names": names, "recs": recs}


def row(d, name, p, np):
    r = d["recs"].get(name)
    if r is None or p not in d["pos"]:
        return None
    a = r.array().astype(np.float64)
    return a[d["pos"].index(p)].reshape(-1)


def dist(x, r, np):
    if x is None or r is None or x.size != r.size:
        return None
    # equal values (masked -inf entries included) count as no difference; the norm is over the finite values
    d = np.where(x == r, 0.0, x - r)
    n = float(np.sqrt(np.sum(np.where(np.isfinite(r), r, 0.0) ** 2)))
    e = float(np.sqrt(np.sum(d * d)))
    return e / n if n > 0 else (0.0 if e == 0 else math.inf)


def layer_of(name):
    m = LAYER.match(name)
    return (m.group(1), int(m.group(2))) if m else (name, -1)


def routing(ref, other, p, il, np):
    """experts of `other`'s top-8 at layer il that are not in the reference's, with the reference router logits"""
    rt = row(ref, "ffn_moe_topk-%d" % il, p, np)
    ot = row(other, "ffn_moe_topk-%d" % il, p, np)
    lg = row(ref, "ffn_moe_logits-%d" % il, p, np)
    if rt is None or ot is None:
        return None
    rs, os_ = set(int(x) for x in rt), set(int(x) for x in ot)
    out = {"left": sorted(rs - os_), "came": sorted(os_ - rs)}
    if lg is not None and (out["left"] or out["came"]):
        srt = np.sort(lg)[::-1]
        out["ref_logit_8th"] = float(srt[7])
        out["ref_logit_9th"] = float(srt[8])
        out["ref_logits_left"] = [float(lg[e]) for e in out["left"]]
        out["ref_logits_came"] = [float(lg[e]) for e in out["came"]]
        ol = row(other, "ffn_moe_logits-%d" % il, p, np)
        if ol is not None:
            out["other_logits_left"] = [float(ol[e]) for e in out["left"]]
            out["other_logits_came"] = [float(ol[e]) for e in out["came"]]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="layer-by-layer trace of real-file positions (README.md)")
    ap.add_argument("ref")
    ap.add_argument("--spread", action="append", default=[], metavar="NAME=FILE")
    ap.add_argument("--engine", action="append", default=[], metavar="NAME=FILE")
    ap.add_argument("--positions")
    ap.add_argument("--factor", type=float, default=10.0)
    ap.add_argument("--floor", type=float, default=1e-4)
    ap.add_argument("--layers", action="store_true", help="print every layer, not only those that differ")
    ap.add_argument("--detail", help="comma list of layers (-1: the tensors without a layer, the head): print every "
                                     "tensor of these, in evaluation order, with each engine's distance and the spread")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    import numpy as np

    ref = load(a.ref)
    spread = [(s.split("=", 1)[0], load(s.split("=", 1)[1])) for s in a.spread]
    engines = [(s.split("=", 1)[0], load(s.split("=", 1)[1])) for s in a.engine]
    for n, d in spread + engines:
        if d["tokens"] != ref["tokens"]:
            sys.exit("trace.py: %s has other tokens than %s" % (d["path"], ref["path"]))
    pos = [int(x) for x in a.positions.split(",")] if a.positions else ref["pos"]
    n_layer = 1 + max([layer_of(n)[1] for n in ref["names"]] + [-1])
    report = {"ref": a.ref, "spread": {n: d["path"] for n, d in spread},
              "engine": {n: d["path"] for n, d in engines}, "positions": {}}

    for p in pos:
        print("== position %d (token %d)" % (p, ref["tokens"][p]))
        rp = report["positions"][p] = {"spread_names": {}, "engines": {}}
        # llama.cpp's own spread per tensor
        spr = {}
        for name in ref["names"]:
            r = row(ref, name, p, np)
            ds = [dist(row(d, name, p, np), r, np) for _, d in spread]
            ds = [x for x in ds if x is not None]
            spr[name] = max(ds) if ds else 0.0
        for en, ed in engines:
            first = None
            per = {}
            for name in ref["names"]:
                dv = dist(row(ed, name, p, np), row(ref, name, p, np), np)
                if dv is None:
                    continue
                per[name] = dv
                if first is None and dv > a.floor and dv > a.factor * spr[name]:
                    first = name
            er = rp["engines"][en] = {"first_departure": first,
                                      "first_departure_distance": per.get(first) if first else None,
                                      "first_departure_spread": spr.get(first) if first else None,
                                      "layers": []}
            print("  %s: first tensor beyond %g x llama.cpp's spread (and %g): %s%s" % (
                en, a.factor, a.floor, first or "none",
                " (distance %.3g, spread %.3g)" % (per[first], spr[first]) if first else ""))
            for il in range(n_layer):
                key = "l_last-%d" % il
                lr = {"layer": il, "l_last": per.get(key), "l_last_spread": spr.get(key)}
                for nm in ("ffn_moe_logits", "ffn_moe_out", "attn_output", "linear_attn_out", "ple_gate"):
                    k = "%s-%d" % (nm, il)
                    if k in per:
                        lr[nm] = per[k]
                        lr[nm + "_spread"] = spr[k]
                rt = routing(ref, ed, p, il, np)
                if rt is not None:
                    lr["routing"] = rt
                sp_rt = [routing(ref, d, p, il, np) for _, d in spread]
                lr["routing_spread_swaps"] = [len(x["left"]) for x in sp_rt if x is not None]
                er["layers"].append(lr)
                swaps = len(rt["left"]) if rt else 0
                if a.layers or swaps or any(lr["routing_spread_swaps"]):
                    msg = "    layer %2d: l_last %.3g (llama %.3g)" % (il, lr["l_last"] or 0, lr["l_last_spread"] or 0)
                    if "ffn_moe_logits" in lr:
                        msg += "  router logits %.3g (llama %.3g)" % (lr["ffn_moe_logits"], lr["ffn_moe_logits_spread"])
                    if swaps:
                        msg += "  top-8: %s out, %s in; ref logits out %s in %s (8th %.4g, 9th %.4g); " \
                               "%s's out %s in %s" % (
                                   rt["left"], rt["came"], ["%.4g" % x for x in rt.get("ref_logits_left", [])],
                                   ["%.4g" % x for x in rt.get("ref_logits_came", [])], rt.get("ref_logit_8th", 0),
                                   rt.get("ref_logit_9th", 0), en,
                                   ["%.4g" % x for x in rt.get("other_logits_left", [])],
                                   ["%.4g" % x for x in rt.get("other_logits_came", [])])
                    if any(lr["routing_spread_swaps"]):
                        msg += "  llama.cpp's own top-8 swaps %s" % lr["routing_spread_swaps"]
                    print(msg)
        for il in ([int(x) for x in a.detail.split(",")] if a.detail else []):
            print("  layer %d, every tensor: distance from the reference per engine (%s), llama.cpp's spread" % (
                il, ", ".join(n for n, _ in engines)))
            for name in ref["names"]:
                if layer_of(name)[1] != il:
                    continue
                ds = [dist(row(ed, name, p, np), row(ref, name, p, np), np) for _, ed in engines]
                print("    %-32s %s  spread %.3g" % (name, "  ".join("-" if d is None else "%.3g" % d for d in ds),
                                                     spr[name]))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(report, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
