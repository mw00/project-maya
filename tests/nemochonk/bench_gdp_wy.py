#!/usr/bin/env python3
"""Exactness, KL, and 2K/8K prefill A/B benchmark for Chunk-Parallel WY GDP (off vs fp32 vs tc).

Runs against real 95B Maya-L (or any NemoChonk GGUF) using --serve (with cold=1 / distinct token
prefixes so 0% prefix-cache hit) and --dump-logits for exact KL divergence.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np

# 5 fixed Mistral-Tekken prompts, ALL >= 16 tokens so Chunk-Parallel WY (T >= 16) runs on every prompt!
PROMPTS = {
    "p1_math":    [1, 3, 14603, 1460, 1032, 2098, 1549, 1032, 2362, 1063, 12896, 1327, 24966, 28054, 1413, 3502, 3824, 1046, 4],
    "p2_code":    [1, 3, 19089, 1263, 9210, 19553, 2663, 2348, 17973, 4444, 4441, 37904, 1327, 217497, 131187, 3824, 1046, 4],
    "p3_logic":   [1, 3, 8279, 2167, 158887, 1907, 47261, 1413, 3790, 47261, 54689, 23385, 1044, 2093, 1793, 41539, 3790, 158887, 54689, 23385, 1063, 7639, 25620, 1717, 1770, 1413, 26787, 1320, 2906, 32276, 1046, 4],
    "p4_capital": [1, 3, 1032, 14603, 1460, 1327, 9056, 1398, 10188, 1063, 7639, 1320, 2906, 2828, 1046, 4],
    "p5_long64":  [1, 3, 1779, 15526, 34070, 1044, 1263, 77257, 50256, 8746, 98649, 1376, 10270, 3929, 14469, 2584,
                   63417, 29423, 1046, 8629, 1263, 89047, 50388, 1398, 29650, 12036, 3871, 65049, 4691, 6734, 14469, 14948,
                   1044, 1327, 50873, 59422, 18994, 16588, 34045, 1044, 77731, 1044, 157137, 1044, 1413, 1327, 220558, 14280,
                   1100, 29650, 58192, 1320, 13388, 4561, 125811, 9639, 46284, 3607, 4770, 67046, 27879, 1258, 1046, 4],
}

BASE_BODY = [
    1779, 15526, 34070, 1044, 1263, 77257, 50256, 8746, 98649, 1376, 10270, 3929, 14469, 2584, 63417, 29423,
    1046, 8629, 1263, 89047, 50388, 1398, 29650, 12036, 3871, 65049, 4691, 6734, 14469, 14948, 1044, 1327,
    50873, 59422, 18994, 16588, 34045, 1044, 77731, 1044, 157137, 1044, 1413, 1327, 220558, 14280, 1100, 29650,
    58192, 1320, 13388, 4561, 125811, 9639, 46284, 3607, 4770, 67046, 27879, 1258, 29650, 1320, 218232, 10270,
]


def make_prompt(n_tok: int, salt: int) -> list[int]:
    # Distinct prefix token at position 2 prevents prefix-cache hits across runs
    body = [1, 3, 2000 + salt * 7]
    while len(body) + 1 < n_tok:
        body.extend(BASE_BODY)
    return body[: n_tok - 1] + [4]


def kl_div(p_logits: np.ndarray, q_logits: np.ndarray) -> float:
    p = p_logits.astype(np.float64)
    q = q_logits.astype(np.float64)
    p = p - np.max(p)
    q = q - np.max(q)
    lp = p - np.log(np.sum(np.exp(p)))
    lq = q - np.log(np.sum(np.exp(q)))
    return float(np.sum(np.exp(lp) * (lp - lq)))


def dump_logits(engine: str, model: str, backend: str, gpus: str | None, kv: str,
                ids: list[int], wy_mode: str, max_ctx: int, extra_env: dict[str, str]) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        out = pathlib.Path(tf.name)
    try:
        cmd = [engine, "--model", model, "--ids", ",".join(map(str, ids)),
               "-n", "0", "--kv", kv, "--dump-logits", str(out),
               "--max-context", str(max_ctx), "--backend", backend]
        if gpus is not None and backend != "cpu":
            cmd += ["--gpus", gpus]
        env = os.environ.copy()
        env.update(extra_env)
        env["MAYA_NC_GDP_WY"] = wy_mode
        subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        b = out.read_bytes()
        nv, _ = struct.unpack("<II", b[:8])
        return np.frombuffer(b[8:], dtype="<f4").reshape(nv, -1)[:, -1].copy()
    finally:
        if out.exists():
            out.unlink()


class ServeSession:
    def __init__(self, engine: str, model: str, backend: str, gpus: str | None, kv: str,
                 max_ctx: int, drafting: str, wy_mode: str, extra_env: dict[str, str]):
        cmd = [engine, "--serve", "--model", model, "--backend", backend, "--kv", kv,
               "--max-context", str(max_ctx), "--drafting", drafting]
        if gpus is not None and backend != "cpu":
            cmd += ["--gpus", gpus]
        env = os.environ.copy()
        env.update(extra_env)
        env["MAYA_NC_GDP_WY"] = wy_mode
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True, env=env)
        assert self.p.stdin is not None and self.p.stdout is not None
        while True:
            line = self.p.stdout.readline()
            if not line:
                err = self.p.stderr.read() if self.p.stderr else ""
                raise RuntimeError(f"engine exited before READY: {err}")
            if line.startswith("READY "):
                break

    def gen(self, ids: list[int], n_gen: int, spec: int = 1, spec_mtp: int = 0) -> tuple[list[int], float, float]:
        assert self.p.stdin is not None and self.p.stdout is not None
        extra = f"spec={spec} spec_mtp={spec_mtp} " if spec > 1 else ""
        cmd = f"GEN {n_gen} temperature=0 cold=1 {extra}" + ",".join(map(str, ids)) + "\n"
        self.p.stdin.write(cmd)
        self.p.stdin.flush()
        toks = []
        pp_ms = 0.0
        gen_ms = 0.0
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("EOF during GEN")
            if line.startswith("T "):
                toks.append(int(line.split()[1]))
            elif line.startswith("DONE "):
                # Parse prefill_ms / gen_ms if present
                m_pp = re.search(r"prompt_ms=([0-9.]+)|prefill_ms=([0-9.]+)|pp_ms=([0-9.]+)", line)
                if m_pp:
                    pp_ms = float(next(g for g in m_pp.groups() if g is not None))
                m_gn = re.search(r"gen_ms=([0-9.]+)|decode_ms=([0-9.]+)", line)
                if m_gn:
                    gen_ms = float(next(g for g in m_gn.groups() if g is not None))
                break
        return toks, pp_ms, gen_ms

    def close(self):
        if self.p.stdin:
            try:
                self.p.stdin.write("QUIT\n")
                self.p.stdin.flush()
            except Exception:
                pass
        try:
            self.p.wait(timeout=30)
        except Exception:
            self.p.kill()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", required=True)
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--kv", default="f16")
    ap.add_argument("--max-context", type=int, default=16384)
    ap.add_argument("--modes", default="off,fp32,tc")
    ap.add_argument("--gen-toks", type=int, default=16)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--skip-8k", action="store_true")
    ap.add_argument("--skip-kl", action="store_true")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    extra_env = {}
    results: dict = {"backend": a.backend, "gpus": a.gpus, "modes": modes, "prompts": {}, "kl": {}, "bench": {}}

    # 1. Exactness on 5 prompts + 2K / 8K prefill speed per mode
    for mode in modes:
        print(f"\n=== Mode: {mode} ===", flush=True)
        sess = ServeSession(a.engine, a.model, a.backend, a.gpus, a.kv, a.max_context, "off", mode, extra_env)
        try:
            results["prompts"][mode] = {}
            for pname, pids in PROMPTS.items():
                toks, pp_ms, _ = sess.gen(pids, a.gen_toks)
                results["prompts"][mode][pname] = toks
                print(f"  {pname:10s} (T={len(pids):2d}): {toks[:8]} ...", flush=True)

            # Warmup 2K
            _, w_pp, _ = sess.gen(make_prompt(2048, 0), 1)
            print(f"  warmup 2K: {w_pp:.1f} ms ({2048.0 / (w_pp / 1000.0) if w_pp > 0 else 0:.1f} tok/s)", flush=True)

            pp2k = []
            for r in range(a.repeats):
                t0 = time.perf_counter()
                _, pp_ms, _ = sess.gen(make_prompt(2048, r + 1), 1)
                wall_ms = (time.perf_counter() - t0) * 1000.0
                ms = pp_ms if pp_ms > 0 else wall_ms
                tps = 2048.0 / (ms / 1000.0)
                pp2k.append(tps)
                print(f"  2K run {r+1}: {ms:.1f} ms -> {tps:.1f} tok/s", flush=True)
            results["bench"].setdefault(mode, {})["2k_runs"] = pp2k
            results["bench"][mode]["2k_med"] = statistics.median(pp2k)

            if not a.skip_8k:
                pp8k = []
                n8 = min(a.repeats, 2)
                for r in range(n8):
                    t0 = time.perf_counter()
                    _, pp_ms, _ = sess.gen(make_prompt(8192, r + 10), 1)
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    ms = pp_ms if pp_ms > 0 else wall_ms
                    tps = 8192.0 / (ms / 1000.0)
                    pp8k.append(tps)
                    print(f"  8K run {r+1}: {ms:.1f} ms -> {tps:.1f} tok/s", flush=True)
                results["bench"][mode]["8k_runs"] = pp8k
                results["bench"][mode]["8k_med"] = statistics.median(pp8k)
        finally:
            sess.close()

    # Compare 5 prompts vs off
    if "off" in results["prompts"]:
        print("\n=== 5-Prompt Greedy Exactness vs recurrent (off) ===", flush=True)
        for mode in modes:
            if mode == "off":
                continue
            matches = 0
            for pname in PROMPTS:
                ref_t = results["prompts"]["off"][pname]
                cur_t = results["prompts"][mode][pname]
                same = (ref_t == cur_t)
                if same:
                    matches += 1
                first_diff = next((i for i, (x, y) in enumerate(zip(ref_t, cur_t)) if x != y), -1)
                print(f"  {mode:4s} {pname:10s}: {'EXACT' if same else f'DIFF@{first_diff}'} ({len(cur_t)} tok)", flush=True)
            print(f"  => {mode}: {matches}/{len(PROMPTS)} exact", flush=True)

    # 2. Logit KL on p5_long64 (T=64) vs off
    if not a.skip_kl and "off" in modes:
        print("\n=== First-Step Logit KL on p5_long64 (T=64) vs recurrent (off) ===", flush=True)
        ref_l = dump_logits(a.engine, a.model, a.backend, a.gpus, a.kv, PROMPTS["p5_long64"], "off", 256, extra_env)
        for mode in modes:
            if mode == "off":
                continue
            cur_l = dump_logits(a.engine, a.model, a.backend, a.gpus, a.kv, PROMPTS["p5_long64"], mode, 256, extra_env)
            kl = kl_div(ref_l, cur_l)
            md = float(np.max(np.abs(ref_l - cur_l)))
            top5_eq = list(np.argsort(ref_l)[-5:][::-1]) == list(np.argsort(cur_l)[-5:][::-1])
            results["kl"][mode] = {"kl": kl, "max_abs": md, "argmax_eq": int(ref_l.argmax()) == int(cur_l.argmax()), "top5_eq": top5_eq}
            print(f"  {mode:4s}: KL={kl:.3e} max_abs={md:.3e} argmax_eq={int(ref_l.argmax())==int(cur_l.argmax())} top5_eq={top5_eq}", flush=True)

    print("\n=== Summary ===", flush=True)
    for mode in modes:
        b = results["bench"].get(mode, {})
        print(f"  {mode:4s}: 2K med={b.get('2k_med', 0):.1f} tok/s | 8K med={b.get('8k_med', 0):.1f} tok/s", flush=True)

    if a.json_out:
        pathlib.Path(a.json_out).write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
