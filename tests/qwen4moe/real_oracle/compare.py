#!/usr/bin/env python3
# Project Maya - qwen4moe
#
# compare.py: the CPU reference engine (src/qwen4moe/q4_ref) against the llama.cpp goldens of the real Qwen4 MoE
# file in this directory (README.md). Teacher-forced: the engine is fed the golden's tokens (prompt + llama.cpp's
# greedy continuation) in one micro-batch and its logits are compared position by position.
# Specification: llama.cpp PR #33626 (commit c1ba741d), MIT
#
# usage: compare.py [--model PART1.gguf] [--build BUILD | --driver BIN] [--work DIR] [--full DIR] [--threads N]
#   --model    part 1 of the split file; default $MAYA_TEST_Q4_REAL. Without either it prints "skipped" and exits 0,
#              so it can run as a test that needs the real file only when it is there.
#   --build    a qwen4moe build (cmake -S tests/qwen4moe -B BUILD; cmake --build BUILD --target q4_core): the driver
#              q4_real_forced.cpp is compiled against BUILD/libq4_core.a into --work. Default: BUILD=build-q4.
#   --driver   an already built q4_real_forced binary instead
#   --work     scratch directory for the driver and the engine's rows (default: $TMPDIR/q4real-compare); about
#              1 MB per position
#   --no-run   compare the rows already in --work (a second look without running the engine again)
#   --full     the oracle's full rows (make_real_oracle.py --full): adds the full-vector metrics, and the same metrics
#              for llama.cpp's own greedy rows (token by token) against its one-ubatch rows at the continuation
#              positions ("llama_greedy_rows"): how far llama.cpp moves when only the batching changes
#   --prompts  comma list (default: every NAME.q4o here)
#   --json     write every number (and the positions where the top-1 differs) to this file
#
# Metrics, per prompt, over every position (and over the continuation positions P-1 .. T-2 separately):
#   top-1      the engine's argmax equals llama.cpp's; counted where llama.cpp's top-1/top-2 margin is above 1e-3
#              (plan, section 5), with the raw count next to it
#   rel        max over positions of max |l_engine - l_llama| / max |l_llama| over the golden's top-64 ids (and,
#              with --full, over the whole vector, plus the rms rel sqrt(sum d^2 / sum l^2) as test_ref.cpp prints)
#   kl64       KL(llama || engine) of the two distributions coarsened to the golden's 64 ids plus one bucket for
#              the rest (a lower bound of the full KL; the engine's log-probabilities use its own full logsumexp)
#   dlse       |logsumexp difference|
# Bars: the weights are IQ1_S/IQ2/Q4_K/Q5_K/Q8_0 and llama.cpp rounds the activations of those products to Q8_K or
# Q8_0, the FP32 reference does not, so the bar is the type's own (plan, section 5). On this file llama.cpp is not
# even close to itself across batchings: the same position computed in a ubatch of another size moves by an rms rel
# of up to 0.15 and a KL of up to 0.31, and its top-1 flips at margins up to 0.57 (README.md, "llama.cpp against
# itself"). So the script fails only on what that cannot explain: a top-1 disagreement where llama.cpp's margin is
# above --hard-margin (default 1.0), a non-finite value, or an engine that cannot load or run the file. Everything
# else is reported, next to llama.cpp's own spread ("llama_greedy_rows", with --full).

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tools", "qwen4"))

import q4oracle  # noqa: E402

MARGIN = 1e-3


def say(msg):
    sys.stdout.write("compare.py: %s\n" % msg)
    sys.stdout.flush()


def build_driver(a):
    lib = os.path.join(a.build, "libq4_core.a")
    if not os.path.isfile(lib):
        sys.exit("compare.py: no %s; build it first: cmake -S tests/qwen4moe -B %s -G Ninja "
                 "-DCMAKE_BUILD_TYPE=Release && cmake --build %s --target q4_core" % (lib, a.build, a.build))
    exe = os.path.join(a.work, "q4_real_forced")
    src = os.path.join(HERE, "q4_real_forced.cpp")
    if not os.path.isfile(exe) or os.path.getmtime(exe) < max(os.path.getmtime(src), os.path.getmtime(lib)):
        cxx = os.environ.get("CXX", "c++")
        cmd = [cxx, "-std=c++20", "-O2", "-I", os.path.join(REPO, "src", "qwen4moe"), "-I",
               os.path.join(REPO, "tests", "qwen4moe"), src, lib, "-o", exe, "-pthread"]
        say("$ " + " ".join(cmd))
        subprocess.run(cmd, check=True)
    return exe


def kl64(p_ids, p_logits, p_lse, q_full_or_vals, q_lse):
    """KL(P || Q) over the golden's ids plus one bucket for the rest."""
    kl, sp, sq = 0.0, 0.0, 0.0
    for k in range(len(p_ids)):
        lp = float(p_logits[k]) - p_lse
        lq = float(q_full_or_vals[k]) - q_lse
        p = math.exp(lp)
        sp += p
        sq += math.exp(lq)
        kl += p * (lp - lq)
    tp, tq = max(1.0 - sp, 0.0), max(1.0 - sq, 0.0)
    if tp > 0.0:
        kl += tp * (math.log(tp) - math.log(tq)) if tq > 0.0 else float("inf")
    return kl


def compare_prompt(a, np, name, rows_dir):
    g = q4oracle.read(os.path.join(HERE, name + ".q4o"))
    tokens = g["tokens"].array()
    P = int(g["prompt_tokens"].dims[0])
    T = len(tokens)
    nv = int(g["n_vocab"].array())
    ids = g["topk_ids"].array()
    logits = g["topk_logits"].array().astype(np.float64)
    lse = g["logsumexp"].array().astype(np.float64)
    lmax = g["logit_max"].array().astype(np.float64)
    lmin = g["logit_min"].array().astype(np.float64)
    cont_pos = set(range(P - 1, T - 1))

    def new_stats():
        return {"n": 0, "top1_conf": 0, "n_conf": 0, "top1_raw": 0, "rel64": 0.0, "rel_full": 0.0,
                "rms_rel_full": 0.0, "rms_rel_full_sum": 0.0, "kl64_max": 0.0, "kl64_sum": 0.0, "dlse": 0.0,
                "flips": [], "hard": []}

    # the engine at every position and at the continuation positions; with --full also llama.cpp's own greedy rows
    # (one token per call) at the continuation positions, against the same one-ubatch rows: llama.cpp's own spread
    stats = {"all": new_stats(), "continuation": new_stats()}
    if a.full:
        stats["llama_greedy_rows"] = new_stats()

    def add(keys, i, e, who):
        if e.size != nv:
            sys.exit("compare.py: %s row %d has %d values, n_vocab is %d" % (name, i, e.size, nv))
        if not np.isfinite(e).all():
            sys.exit("compare.py: %s row %d: the %s logits are not finite" % (name, i, who))
        e64 = e.astype(np.float64)
        m = float(e64.max())
        e_lse = m + float(np.log(np.sum(np.exp(e64 - m))))
        scale = max(abs(lmax[i]), abs(lmin[i]))
        margin = float(logits[i, 0] - logits[i, 1])
        top1 = int(np.argmax(e))
        same = top1 == int(ids[i, 0])
        rel64 = float(np.abs(e64[ids[i]] - logits[i]).max()) / scale
        kl = kl64(ids[i], logits[i], float(lse[i]), e64[ids[i]], e_lse)
        rel_full = rms_full = None
        if a.full:
            ref = np.fromfile(os.path.join(a.full, name, "forced_%04d.f32" % i), dtype="<f4").astype(np.float64)
            d = e64 - ref
            rel_full = float(np.abs(d).max()) / float(np.abs(ref).max())
            rms_full = math.sqrt(float(np.sum(d * d)) / float(np.sum(ref * ref)))
        for key in keys:
            s = stats[key]
            s["n"] += 1
            s["top1_raw"] += same
            if margin > MARGIN:
                s["n_conf"] += 1
                s["top1_conf"] += same
            if not same:
                s["flips"].append({"pos": i, "llama_top1": int(ids[i, 0]), "top1": top1, "llama_margin": margin})
                if margin > a.hard_margin:
                    s["hard"].append(s["flips"][-1])
            s["rel64"] = max(s["rel64"], rel64)
            s["kl64_max"] = max(s["kl64_max"], kl)
            s["kl64_sum"] += kl
            s["dlse"] = max(s["dlse"], abs(e_lse - float(lse[i])))
            if rel_full is not None:
                s["rel_full"] = max(s["rel_full"], rel_full)
                s["rms_rel_full"] = max(s["rms_rel_full"], rms_full)
                s["rms_rel_full_sum"] += rms_full

    for i in range(T):
        e = np.fromfile(os.path.join(rows_dir, "forced_%04d.f32" % i), dtype="<f4")
        add(["all", "continuation"] if i in cont_pos else ["all"], i, e, "engine's")
        if a.full and i in cont_pos:
            add(["llama_greedy_rows"], i,
                np.fromfile(os.path.join(a.full, name, "greedy_%04d.f32" % i), dtype="<f4"), "llama.cpp greedy")
    for s in stats.values():
        s["kl64_mean"] = s["kl64_sum"] / max(s["n"], 1)
        s["rms_rel_full_mean"] = s["rms_rel_full_sum"] / max(s["n"], 1)
        del s["kl64_sum"], s["rms_rel_full_sum"]
        if not a.full:
            del s["rel_full"], s["rms_rel_full"], s["rms_rel_full_mean"]
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description="q4_ref against the real-file llama.cpp goldens")
    ap.add_argument("--model", default=os.environ.get("MAYA_TEST_Q4_REAL"))
    ap.add_argument("--build", default=os.path.join(REPO, "build-q4"))
    ap.add_argument("--driver")
    ap.add_argument("--work", default=os.path.join(tempfile.gettempdir(), "q4real-compare"))
    ap.add_argument("--full")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--prompts")
    ap.add_argument("--hard-margin", type=float, default=1.0)
    ap.add_argument("--json", help="write the metrics here")
    ap.add_argument("--no-run", action="store_true", help="compare the engine rows already in --work")
    a = ap.parse_args(argv)
    if not a.model:
        say("skipped (set MAYA_TEST_Q4_REAL=<part 1 of the real file> or pass --model)")
        return 0
    import numpy as np

    os.makedirs(a.work, exist_ok=True)
    exe = None if a.no_run else (a.driver or build_driver(a))
    names = a.prompts.split(",") if a.prompts else sorted(
        f[:-4] for f in os.listdir(HERE) if f.endswith(".q4o"))
    report, bad = {}, 0
    for name in names:
        rows = os.path.join(a.work, name)
        if exe:
            cmd = [exe, a.model, os.path.join(HERE, name + ".q4o"), rows, str(a.threads)]
            say("$ " + " ".join(cmd))
            p = subprocess.run(cmd)
            if p.returncode == 2:
                say("%s: the engine cannot load or run the file (see above): FAIL" % name)
                report[name] = {"error": "engine exit status 2"}
                bad += 1
                continue
            if p.returncode != 0:
                sys.exit("compare.py: %s failed with status %d" % (" ".join(cmd), p.returncode))
        st = compare_prompt(a, np, name, rows)
        report[name] = st
        for key in st:
            s = st[key]
            say("%-12s %-17s top-1 %d/%d (margin > 1e-3; raw %d/%d)  rel64 %.3g%s  kl64 max %.3g mean %.3g  "
                "dlse %.3g" % (name, key, s["top1_conf"], s["n_conf"], s["top1_raw"], s["n"], s["rel64"],
                               ("  rel %.3g rms rel max %.3g mean %.3g" % (s["rel_full"], s["rms_rel_full"],
                                                                          s["rms_rel_full_mean"])) if a.full else "",
                               s["kl64_max"], s["kl64_mean"], s["dlse"]))
            if s["flips"]:
                say("  %s top-1 differs at %s" % (key, ", ".join("%d (llama.cpp margin %.3g)" % (
                    f["pos"], f["llama_margin"]) for f in s["flips"])))
        for h in st["all"]["hard"]:
            say("  HARD: position %d: llama.cpp %d, engine %d, llama.cpp margin %.3g" %
                (h["pos"], h["llama_top1"], h["top1"], h["llama_margin"]))
        bad += len(st["all"]["hard"]) > 0
    if a.json:
        with open(a.json, "w") as f:
            json.dump(report, f, indent=1)
    say("FAIL" if bad else "pass (no top-1 disagreement above the hard margin; see the numbers for the bar)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
