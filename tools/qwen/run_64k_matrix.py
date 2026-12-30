#!/usr/bin/env python3
# Copyright (c) 2026 Project Maya contributors (MIT License).
"""Resumable 64K-context KV KLD qualification matrix runner for Qwen 3.8 Flash-Next.

Runs standard controls (fp16, int8, k8v4, q4_0), all 7 symmetric KVarN pairs (2..8),
and either Tier 1A (12 core k > v pairs, 59 total rows) or Tier 1B (all 21 k > v pairs,
77 total rows) against a pre-saved compact "_logits_" affine-uint16 reference file.

Results are appended row-by-row as JSON Lines so interrupted sweeps resume cleanly.
Monitors GPU temperatures via nvidia-smi and pauses 15 s if either GPU exceeds 82 C.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import time
from dataclasses import dataclass

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_BUILD = REPO_ROOT / "build-win-qwen38"
DEFAULT_EXE = DEFAULT_BUILD / "Release" / "maya.exe"
DEFAULT_PACK = DEFAULT_BUILD / "pack"
DEFAULT_NATIVE = pathlib.Path(
    r"C:\models\Qwen3.8-Flash-Next-GGUF\UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf"
)
DEFAULT_PLE = pathlib.Path(
    r"C:\models\Qwen3.8-Flash-Next-GGUF\UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00004-of-00004.gguf"
)
DEFAULT_PROFILE = REPO_ROOT / "data" / "expert-profile-qwen.bin"
DEFAULT_TOKENS = DEFAULT_BUILD / "wikitext_64k_1c.tok"
DEFAULT_REF = DEFAULT_BUILD / "ref_64k_1c.kld"
DEFAULT_OUT = DEFAULT_BUILD / "kld_64k_results.jsonl"

N_CTX = 65536
N_QSA_LAYERS = 12
T_VERIFY_MAX = 8
INDEXER_MIB_64K = (1536 * N_CTX) / (1024 * 1024)  # 96.0 MiB

CORE_ASYM_PAIRS = [
    (3, 2), (4, 3), (4, 2), (5, 4), (5, 3),
    (6, 5), (6, 4), (7, 6), (7, 5), (8, 7), (8, 6), (8, 5),
]
ALL_K_GT_V_PAIRS = [(k, v) for k in range(3, 9) for v in range(k - 1, 1, -1)]
HEADLINE_ASYM_PAIRS = [(6, 5), (6, 4), (7, 5), (8, 6)]

RE_INFO = re.compile(
    r"INFO\s+context=(?P<ctx>\d+)\s+kv=(?P<kv>\S+)"
    r"(?:\s+kv_tail=(?P<kv_tail>\d+))?"
    r"(?:\s+kv_kvarn_iters=(?P<iters>\d+))?"
    r"\s+kv_mib=(?P<kv_mib>[0-9.]+)"
)
RE_KLD = re.compile(
    r"KLD\s+n_pred=(?P<n_pred>\d+)\s+mean=(?P<mean>[-+0-9.eE]+)\s+"
    r"median=(?P<median>[-+0-9.eE]+)\s+p95=(?P<p95>[-+0-9.eE]+)\s+"
    r"p99=(?P<p99>[-+0-9.eE]+)\s+max=(?P<max>[-+0-9.eE]+)\s+"
    r"top1=(?P<top1>[0-9.]+)%\s+ppl_ref=(?P<ppl_ref>[-+0-9.eE]+)\s+"
    r"ppl_cand=(?P<ppl_cand>[-+0-9.eE]+)\s+prefill_tok_s=(?P<pp>[0-9.]+)\s+"
    r"wall_s=(?P<wall_s>[0-9.]+)"
)


@dataclass(frozen=True)
class MatrixRow:
    row_id: str
    block: str           # "control", "sym", "asym"
    kv_label: str        # e.g. "fp16", "int8", "kvarn4", "kvarn6_v4"
    is_kvarn: bool
    k_bits: int | None
    v_bits: int | None
    pt_tail: int
    pt_label: str        # "PT0", "PT0*", "PT128", "PT1024"
    cli_args: tuple[str, ...]
    body_mib: float
    ring_rows: int
    ring_mib: float
    indexer_mib: float
    total_kv_mib: float


def ceil_to_128(x: int) -> int:
    return ((x + 127) // 128) * 128


def ring_rows_for(is_kvarn: bool, pt_tail: int) -> int:
    if not is_kvarn and pt_tail == 0:
        return 0
    return ceil_to_128(pt_tail + T_VERIFY_MAX + (127 if is_kvarn else 0))


def body_mib_for(name: str, k_bits: int | None, v_bits: int | None, n_ctx: int = N_CTX) -> float:
    if name == "fp16":
        b_tok = 24576
    elif name == "int8":
        b_tok = 12672
    elif name == "k8v4":
        b_tok = 9792
    elif name == "q4_0":
        b_tok = 6912
    else:
        assert k_bits is not None and v_bits is not None
        b_tok = 576 + 768 * (k_bits + v_bits)
    return (b_tok * n_ctx) / (1024 * 1024)


def make_std_row(fmt: str, pt: int) -> MatrixRow:
    body = body_mib_for(fmt, None, None)
    rrows = ring_rows_for(False, pt)
    rmib = (rrows * 24576) / (1024 * 1024)
    idx = (1536 * N_CTX) / (1024 * 1024)
    args = ("--kv", fmt, "--kv-tail", str(pt)) if pt > 0 else ("--kv", fmt)
    return MatrixRow(
        row_id=f"{fmt}_PT{pt}",
        block="control",
        kv_label=fmt,
        is_kvarn=False,
        k_bits=None,
        v_bits=None,
        pt_tail=pt,
        pt_label=f"PT{pt}",
        cli_args=args,
        body_mib=body,
        ring_rows=rrows,
        ring_mib=rmib,
        indexer_mib=idx,
        total_kv_mib=body + rmib + idx,
    )


def make_kvarn_row(k: int, v: int, pt: int, block: str) -> MatrixRow:
    body = body_mib_for("kvarn", k, v)
    rrows = ring_rows_for(True, pt)
    rmib = (rrows * 24576) / (1024 * 1024)
    idx = (1536 * N_CTX) / (1024 * 1024)
    if k == v:
        label = f"kvarn{k}"
        args = ("--kv", f"kvarn{k}", "--kv-tail", str(pt))
    else:
        label = f"kvarn{k}_v{v}"
        args = ("-k", f"kvarn{k}", "-v", f"kvarn{v}", "--kv-tail", str(pt))
    pt_lbl = "PT0*" if pt == 0 else f"PT{pt}"
    return MatrixRow(
        row_id=f"{label}_PT{pt}",
        block=block,
        kv_label=label,
        is_kvarn=True,
        k_bits=k,
        v_bits=v,
        pt_tail=pt,
        pt_label=pt_lbl,
        cli_args=args,
        body_mib=body,
        ring_rows=rrows,
        ring_mib=rmib,
        indexer_mib=idx,
        total_kv_mib=body + rmib + idx,
    )


def build_matrix(tier: str) -> list[MatrixRow]:
    rows: list[MatrixRow] = []
    # Block A: Standard controls (10 rows)
    rows.append(make_std_row("fp16", 0))
    for fmt in ("int8", "k8v4", "q4_0"):
        for pt in (0, 128, 1024):
            rows.append(make_std_row(fmt, pt))
    # Block B: All 7 symmetric KVarN pairs (21 rows)
    for b in range(2, 9):
        for pt in (0, 128, 1024):
            rows.append(make_kvarn_row(b, b, pt, "sym"))
    # Block C: Asymmetric k > v KVarN pairs
    pairs = ALL_K_GT_V_PAIRS if tier == "1b" else CORE_ASYM_PAIRS
    for k, v in pairs:
        rows.append(make_kvarn_row(k, v, 0, "asym"))
        if (k, v) in HEADLINE_ASYM_PAIRS:
            rows.append(make_kvarn_row(k, v, 128, "asym"))
        rows.append(make_kvarn_row(k, v, 1024, "asym"))
    return rows


def query_gpus() -> list[dict[str, float]]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,temperature.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
    except Exception:
        return []
    gpus: list[dict[str, float]] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 4:
            try:
                gpus.append(
                    {
                        "index": int(parts[0]),
                        "temp_c": float(parts[1]),
                        "mem_used_mib": float(parts[2]),
                        "mem_total_mib": float(parts[3]),
                    }
                )
            except ValueError:
                continue
    return gpus


def wait_for_cool_gpus(max_temp_c: float = 82.0, pause_s: float = 15.0) -> list[dict[str, float]]:
    while True:
        gpus = query_gpus()
        if not gpus:
            return gpus
        max_t = max(g["temp_c"] for g in gpus)
        if max_t <= max_temp_c:
            return gpus
        print(
            f"[thermal] max GPU temp {max_t:.0f} C > {max_temp_c:.0f} C; pausing {pause_s:.0f}s",
            flush=True,
        )
        time.sleep(pause_s)


def load_completed(out_path: pathlib.Path) -> set[str]:
    done: set[str] = set()
    if not out_path.exists():
        return done
    with out_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("status") == "ok" and "row_id" in rec:
                    done.add(rec["row_id"])
            except json.JSONDecodeError:
                continue
    return done


def base_cmd(args: argparse.Namespace) -> list[str]:
    return [
        str(args.exe),
        "--pack", str(args.pack),
        "--native", str(args.native),
        "--ple-gguf", str(args.ple_gguf),
        "--expert-profile", str(args.expert_profile),
        "--expert-cache", str(args.expert_cache),
        "--expert-cache-device1", str(args.expert_cache_device1),
        "--experts-from-gguf", "on",
        "--ple-io", "direct",
        "--pool-workers", str(args.pool_workers),
        "--max-context", str(N_CTX),
        "--prefill", str(args.prefill),
        "--spec", str(args.spec),
    ]


def run_row(row: MatrixRow, args: argparse.Namespace, env: dict[str, str]) -> dict:
    pre_gpus = wait_for_cool_gpus(max_temp_c=args.max_gpu_temp, pause_s=15.0)
    cmd = base_cmd(args) + list(row.cli_args) + [
        "--kld-tokens", str(args.tokens),
        "--kld", str(args.ref),
    ]
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    elapsed_s = time.monotonic() - t0
    post_gpus = query_gpus()

    output = proc.stdout
    info_m = RE_INFO.search(output)
    kld_m = RE_KLD.search(output)
    if proc.returncode != 0 or kld_m is None:
        tail = "\n".join(output.strip().splitlines()[-30:])
        raise RuntimeError(
            f"Row {row.row_id} failed (rc={proc.returncode}, elapsed={elapsed_s:.1f}s):\n{tail}"
        )

    rec = {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "status": "ok",
        "row_id": row.row_id,
        "block": row.block,
        "kv_label": row.kv_label,
        "is_kvarn": row.is_kvarn,
        "k_bits": row.k_bits,
        "v_bits": row.v_bits,
        "pt_tail": row.pt_tail,
        "pt_label": row.pt_label,
        "kvarn_iters": 16 if row.is_kvarn else None,
        "n_pred": int(kld_m.group("n_pred")),
        "mean": float(kld_m.group("mean")),
        "median": float(kld_m.group("median")),
        "p95": float(kld_m.group("p95")),
        "p99": float(kld_m.group("p99")),
        "max": float(kld_m.group("max")),
        "top1_pct": float(kld_m.group("top1")),
        "ppl_ref": float(kld_m.group("ppl_ref")),
        "ppl_cand": float(kld_m.group("ppl_cand")),
        "prefill_tok_s": float(kld_m.group("pp")),
        "wall_s": float(kld_m.group("wall_s")),
        "proc_elapsed_s": round(elapsed_s, 2),
        "body_mib": round(row.body_mib, 2),
        "ring_rows": row.ring_rows,
        "ring_mib": round(row.ring_mib, 2),
        "indexer_mib": round(row.indexer_mib, 2),
        "total_kv_mib": round(row.total_kv_mib, 2),
        "reported_kv": info_m.group("kv") if info_m else None,
        "reported_kv_tail": int(info_m.group("kv_tail")) if (info_m and info_m.group("kv_tail")) else None,
        "reported_kv_mib": float(info_m.group("kv_mib")) if info_m else None,
        "pre_gpus": pre_gpus,
        "post_gpus": post_gpus,
        "cli_args": list(row.cli_args),
    }
    if rec["reported_kv_mib"] is not None:
        if math.fabs(rec["reported_kv_mib"] - rec["total_kv_mib"]) > 1.0:
            rec["kv_mib_mismatch"] = True
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description="Run resumable 64K KLD qualification matrix.")
    ap.add_argument("--tier", choices=("1a", "1b"), required=True,
                    help="1a: 12 core k>v pairs (59 rows); 1b: all 21 k>v pairs (77 rows)")
    ap.add_argument("--exe", type=pathlib.Path, default=DEFAULT_EXE)
    ap.add_argument("--pack", type=pathlib.Path, default=DEFAULT_PACK)
    ap.add_argument("--native", type=pathlib.Path, default=DEFAULT_NATIVE)
    ap.add_argument("--ple-gguf", type=pathlib.Path, default=DEFAULT_PLE)
    ap.add_argument("--expert-profile", type=pathlib.Path, default=DEFAULT_PROFILE)
    ap.add_argument("--tokens", type=pathlib.Path, default=DEFAULT_TOKENS)
    ap.add_argument("--ref", type=pathlib.Path, default=DEFAULT_REF)
    ap.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    ap.add_argument("--expert-cache", type=int, default=3072)
    ap.add_argument("--expert-cache-device1", type=int, default=3072)
    ap.add_argument("--pool-workers", type=int, default=32)
    ap.add_argument("--prefill", type=int, default=512)
    ap.add_argument("--spec", type=int, default=4)
    ap.add_argument("--expert-ram-gb", type=str, default="48")
    ap.add_argument("--max-gpu-temp", type=float, default=82.0)
    ap.add_argument("--only", nargs="*", help="Optional subset of row_ids to execute")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rows = build_matrix(args.tier)
    if args.only:
        want = set(args.only)
        rows = [r for r in rows if r.row_id in want]
        missing = want - {r.row_id for r in rows}
        if missing:
            print(f"Unknown row_ids: {sorted(missing)}", file=sys.stderr)
            return 2

    done = load_completed(args.out)
    pending = [r for r in rows if r.row_id not in done]

    print(
        f"64K matrix tier={args.tier}: total={len(rows)} completed={len(done & {r.row_id for r in rows})} "
        f"pending={len(pending)} out={args.out}",
        flush=True,
    )
    if args.dry_run:
        for i, r in enumerate(rows, 1):
            mark = "DONE" if r.row_id in done else "TODO"
            print(
                f"{i:2d}/{len(rows)} [{mark}] {r.row_id:18s} {r.pt_label:6s} "
                f"body={r.body_mib:6.1f} ring={r.ring_mib:4.1f} tot={r.total_kv_mib:6.1f} "
                f"args={' '.join(r.cli_args)}"
            )
        return 0

    for p in (args.exe, args.pack, args.native, args.ple_gguf, args.expert_profile, args.tokens, args.ref):
        if not p.exists():
            print(f"Missing required path: {p}", file=sys.stderr)
            return 2

    env = os.environ.copy()
    env["MAYA_EXPERT_RAM_GB"] = args.expert_ram_gb

    args.out.parent.mkdir(parents=True, exist_ok=True)
    t_suite = time.monotonic()
    for idx, row in enumerate(pending, 1):
        print(
            f"[{idx}/{len(pending)}] RUN {row.row_id} ({row.pt_label}, "
            f"kv={row.total_kv_mib:.1f} MiB) ...",
            flush=True,
        )
        try:
            rec = run_row(row, args, env)
        except RuntimeError as exc:
            print(f"  WARN transient failure, retrying once after 10s: {exc}", flush=True)
            time.sleep(10.0)
            rec = run_row(row, args, env)
            rec["retried"] = True
        with args.out.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
            f.flush()
        avg_s = (time.monotonic() - t_suite) / idx
        eta_m = (avg_s * (len(pending) - idx)) / 60.0
        print(
            f"  OK mean={rec['mean']:.6f} p95={rec['p95']:.6f} top1={rec['top1_pct']:.2f}% "
            f"ppl={rec['ppl_cand']:.4f} pp={rec['prefill_tok_s']:.1f} tok/s "
            f"wall={rec['wall_s']:.1f}s proc={rec['proc_elapsed_s']:.1f}s "
            f"kv_rep={rec['reported_kv_mib']}MiB ETA={eta_m:.1f}m",
            flush=True,
        )

    print(f"DONE: {len(pending)} new rows finished in {(time.monotonic() - t_suite) / 60.0:.2f} min.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
