#!/usr/bin/env python3
"""tools/longctx_kv_harness.py - Long-context (32K to 1M) KV streaming, spill & KLD quality harness (Task #21).

Repeatable quality + throughput scaling harness comparing maya-core against v1.2.38
at 32K, 64K, 128K, 256K, and 1M context lengths:
  - Numerically stable KL divergence D_KL(P_fp16 || P_cand) from logit rows
  - Held-out / WikiText-2 perplexity (PPL) from target log-probabilities
  - KV VRAM footprint (MiB), prefill tok/s, decode tok/s, and scaling ratios
  - Automatic flagging of KLD jumps, PPL collapses, or throughput cliffs
  - Clean JSON + Markdown tables with non-zero exit on regression
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

DEFAULT_CONTEXTS: Tuple[int, ...] = (32768, 65536, 131072, 262144, 1048576)


@dataclass
class ContextPoint:
    ctx_len: int
    engine: str
    kv_format: str
    kv_vram_mib: float
    prefill_tps: float
    decode_tps: float
    ppl: Optional[float] = None
    kld_vs_fp16: Optional[float] = None
    spilled_mib: float = 0.0


@dataclass
class ContextComparison:
    ctx_len: int
    core: ContextPoint
    legacy: Optional[ContextPoint]
    kld_vs_fp16: Optional[float]
    ppl_delta_pct: Optional[float]
    decode_ratio_vs_legacy: Optional[float]
    prefill_ratio_vs_legacy: Optional[float]
    decode_step_drop_pct: Optional[float]
    passed: bool
    flags: List[str] = field(default_factory=list)


def log_softmax(logits: Sequence[float]) -> List[float]:
    if not logits:
        raise ValueError("empty logit row")
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    lse = m + math.log(sum(exps))
    return [x - lse for x in logits]


def kl_divergence_rows(ref_rows: Sequence[Sequence[float]], cand_rows: Sequence[Sequence[float]]) -> float:
    """Mean token-level KL divergence D_KL(P_ref || P_cand) over logit rows."""
    if len(ref_rows) != len(cand_rows) or not ref_rows:
        raise ValueError("ref_rows and cand_rows must be non-empty and equal length")
    total_kl = 0.0
    for r_row, c_row in zip(ref_rows, cand_rows):
        if len(r_row) != len(c_row):
            raise ValueError("logit vocab width mismatch")
        lr = log_softmax(r_row)
        lc = log_softmax(c_row)
        kl = sum(math.exp(lp) * (lp - lq) for lp, lq in zip(lr, lc))
        total_kl += max(0.0, kl)
    return total_kl / len(ref_rows)


def perplexity_from_logits(logit_rows: Sequence[Sequence[float]], target_ids: Sequence[int]) -> float:
    """Compute held-out / WikiText-2 perplexity from per-token logits and next-token IDs."""
    if len(logit_rows) != len(target_ids) or not logit_rows:
        raise ValueError("logit_rows and target_ids must be non-empty and equal length")
    nll = 0.0
    for row, tid in zip(logit_rows, target_ids):
        if tid < 0 or tid >= len(row):
            raise ValueError(f"target_id {tid} out of vocab bounds [0, {len(row)})")
        lsm = log_softmax(row)
        nll -= lsm[tid]
    return math.exp(nll / len(logit_rows))


def _ctx_label(n: int) -> str:
    if n >= 1048576 and n % 1048576 == 0:
        return f"{n // 1048576}M"
    if n >= 1024 and n % 1024 == 0:
        return f"{n // 1024}K"
    return str(n)


def evaluate_curve(
    core_points: Sequence[ContextPoint],
    legacy_points: Optional[Sequence[ContextPoint]] = None,
    *,
    max_kld: float = 0.05,
    max_ppl_delta_pct: float = 2.0,
    max_legacy_regression_pct: float = 15.0,
    max_step_cliff_pct: float = 45.0,
) -> Tuple[List[ContextComparison], bool]:
    """Evaluate a sorted long-context scaling curve and flag quality or throughput cliffs."""
    ordered_core = sorted(core_points, key=lambda p: p.ctx_len)
    leg_by_ctx: Dict[int, ContextPoint] = {p.ctx_len: p for p in (legacy_points or ())}
    out: List[ContextComparison] = []
    prev_decode: Optional[float] = None

    for pt in ordered_core:
        flags: List[str] = []
        leg = leg_by_ctx.get(pt.ctx_len)

        if pt.kld_vs_fp16 is not None and pt.kld_vs_fp16 > max_kld:
            flags.append(f"KLD jump {pt.kld_vs_fp16:.5f} > {max_kld:.5f}")

        ppl_delta_pct: Optional[float] = None
        if pt.ppl is not None and leg is not None and leg.ppl is not None and leg.ppl > 0:
            ppl_delta_pct = ((pt.ppl - leg.ppl) / leg.ppl) * 100.0
            if ppl_delta_pct > max_ppl_delta_pct:
                flags.append(f"PPL degradation +{ppl_delta_pct:.2f}% > +{max_ppl_delta_pct:.2f}%")

        dec_ratio: Optional[float] = None
        pf_ratio: Optional[float] = None
        if leg is not None:
            if leg.decode_tps > 0:
                dec_ratio = pt.decode_tps / leg.decode_tps
                if dec_ratio < 1.0 - max_legacy_regression_pct / 100.0:
                    flags.append(f"decode regression vs legacy ({dec_ratio:.3f}x)")
            if leg.prefill_tps > 0:
                pf_ratio = pt.prefill_tps / leg.prefill_tps
                if pf_ratio < 1.0 - max_legacy_regression_pct / 100.0:
                    flags.append(f"prefill regression vs legacy ({pf_ratio:.3f}x)")

        step_drop_pct: Optional[float] = None
        if prev_decode is not None and prev_decode > 0:
            step_drop_pct = ((prev_decode - pt.decode_tps) / prev_decode) * 100.0
            if step_drop_pct > max_step_cliff_pct:
                flags.append(f"decode throughput cliff -{step_drop_pct:.1f}% > -{max_step_cliff_pct:.1f}%")
        prev_decode = pt.decode_tps

        out.append(
            ContextComparison(
                ctx_len=pt.ctx_len,
                core=pt,
                legacy=leg,
                kld_vs_fp16=pt.kld_vs_fp16,
                ppl_delta_pct=ppl_delta_pct,
                decode_ratio_vs_legacy=dec_ratio,
                prefill_ratio_vs_legacy=pf_ratio,
                decode_step_drop_pct=step_drop_pct,
                passed=len(flags) == 0,
                flags=flags,
            )
        )

    return out, (bool(out) and all(c.passed for c in out))


def format_markdown(model_name: str, rows: Sequence[ContextComparison]) -> str:
    lines = [
        f"### Long-Context KV Scaling & Quality Report (`{model_name}`)",
        "",
        "| Context | KV Format | KV VRAM (MiB) | Spill (MiB) | Prefill Core (tok/s) | Decode Core (tok/s) | Decode vs v1.2.38 | PPL | KLD vs FP16 | Status |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in rows:
        leg_s = f"{r.decode_ratio_vs_legacy:.3f}x" if r.decode_ratio_vs_legacy is not None else "n/a"
        ppl_s = f"{r.core.ppl:.3f}" if r.core.ppl is not None else "n/a"
        kld_s = f"{r.kld_vs_fp16:.5f}" if r.kld_vs_fp16 is not None else "n/a"
        st = "PASS" if r.passed else ("FAIL: " + "; ".join(r.flags))
        lines.append(
            f"| `{_ctx_label(r.ctx_len)}` | `{r.core.kv_format}` | {r.core.kv_vram_mib:.1f} | {r.core.spilled_mib:.1f} "
            f"| {r.core.prefill_tps:.1f} | {r.core.decode_tps:.2f} | {leg_s} | {ppl_s} | {kld_s} | {st} |"
        )
    return "\n".join(lines) + "\n"


def _point_from_dict(d: Mapping[str, Any], engine_default: str) -> ContextPoint:
    kld = d.get("kld_vs_fp16")
    if kld is None and "fp16_logits" in d and "cand_logits" in d:
        kld = kl_divergence_rows(d["fp16_logits"], d["cand_logits"])
    ppl = d.get("ppl")
    if ppl is None and "cand_logits" in d and "target_ids" in d:
        ppl = perplexity_from_logits(d["cand_logits"], d["target_ids"])
    return ContextPoint(
        ctx_len=int(d["ctx_len"]),
        engine=str(d.get("engine", engine_default)),
        kv_format=str(d.get("kv_format", "f16")),
        kv_vram_mib=float(d.get("kv_vram_mib", 0.0)),
        prefill_tps=float(d.get("prefill_tps", 0.0)),
        decode_tps=float(d.get("decode_tps", 0.0)),
        ppl=float(ppl) if ppl is not None else None,
        kld_vs_fp16=float(kld) if kld is not None else None,
        spilled_mib=float(d.get("spilled_mib", 0.0)),
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Long-context (32K..1M) KV streaming, spill & KLD quality harness")
    ap.add_argument("--input", required=True, help="JSON sweep file containing core/legacy points and optional logits")
    ap.add_argument("--max-kld", type=float, default=0.05)
    ap.add_argument("--max-ppl-delta-pct", type=float, default=2.0)
    ap.add_argument("--max-legacy-regression-pct", type=float, default=15.0)
    ap.add_argument("--max-step-cliff-pct", type=float, default=45.0)
    ap.add_argument("--json-out")
    ap.add_argument("--md-out")
    args = ap.parse_args(argv)

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    model_name = str(data.get("model", "maya-core"))
    core_pts = [_point_from_dict(x, "core") for x in data.get("core", [])]
    leg_pts = [_point_from_dict(x, "v1.2.38") for x in data.get("legacy", [])]
    rows, ok = evaluate_curve(
        core_pts,
        leg_pts or None,
        max_kld=args.max_kld,
        max_ppl_delta_pct=args.max_ppl_delta_pct,
        max_legacy_regression_pct=args.max_legacy_regression_pct,
        max_step_cliff_pct=args.max_step_cliff_pct,
    )
    md = format_markdown(model_name, rows)
    payload = {"model": model_name, "passed": ok, "rows": [asdict(r) for r in rows]}
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.md_out:
        Path(args.md_out).write_text(md, encoding="utf-8")
    sys.stdout.write(md)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
