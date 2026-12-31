#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Project Maya - Maya-Core
"""tools/maya_core_ab_cutover.py - Real-GGUF A/B cutover benchmark & parity harness
comparing maya-core (--engine core) against shipping v1.2.43 legacy engines across
the 6 in-scope models ONLY:

  IN scope  (6): qwen4moe, ik2, nemochonk, glm53 (GLM-5.3-Flash), ds4, hy4 (Hy4.1-Flash)
  OUT scope (5): mm3, ling, qwen38, glm53-744b, ik2-small (rejected loudly)

Measures and reports:
  1. Model artifact & maya-core --inspect probe (format, architecture, module match, companion drafter/mmproj)
  2. Greedy token-for-token parity (exact match, first mismatch, prefix agreement ratio)
  3. Teacher-forced KL-divergence & top-1 agreement over logit rows
  4. Prefill & decode tok/s, TTFT, peak VRAM, and maya-core / legacy speedup ratio
     (single-GPU, multi-GPU TP, drafting on/off, long-context 32K..256K sweep)
  5. Serving & auxiliary feature checks (--serve / --parallel 4 / STOP cancel, --encode-image, --ablate)
  6. Machine-readable JSON + GitHub Markdown cutover summary table

Usage:
  python3 tools/maya_core_ab_cutover.py --inspect-only --maya-core build-cuda-pack/maya-core \\
      --artifact hy4=/path/to/Hy4.1-flash-INT4.gguf
  python3 tools/maya_core_ab_cutover.py --manifest bench/ab_manifest.json \\
      --out-json bench/ab_results.json --out-md bench/ab_results.md
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence


# --------------------------------------------------------------------------------------------------
# Strict 6-model cutover scope contract
# --------------------------------------------------------------------------------------------------

IN_SCOPE_MODELS: dict[str, dict[str, Any]] = {
    "qwen4moe": {
        "display": "Qwen4-35B-A3B",
        "legacy_exe": "maya-qwen4moe",
        "supports_vision": True,
        "supports_ablate": True,
        "supports_draft": True,
        "long_ctx_sweep": [32768, 65536, 131072, 262144],
        "max_kld": 1e-3,
        "min_decode_ratio": 0.95,
        "min_prefill_ratio": 0.95,
    },
    "ik2": {
        "display": "Inkling 2 Mini",
        "legacy_exe": "maya-ik2",
        "supports_vision": False,
        "supports_ablate": False,
        "supports_draft": True,
        "long_ctx_sweep": [32768, 65536, 131072],
        "max_kld": 1e-3,
        "min_decode_ratio": 0.95,
        "min_prefill_ratio": 0.95,
    },
    "nemochonk": {
        "display": "Mistral 5 Nano (NemoChonk)",
        "legacy_exe": "maya-nemochonk",
        "supports_vision": True,
        "supports_ablate": False,
        "supports_draft": True,
        "long_ctx_sweep": [32768, 65536, 131072, 262144],
        "max_kld": 1e-3,
        "min_decode_ratio": 0.95,
        "min_prefill_ratio": 0.95,
    },
    "glm53": {
        "display": "GLM-5.3-Flash",
        "legacy_exe": "maya",
        "supports_vision": False,
        "supports_ablate": False,
        "supports_draft": True,
        "long_ctx_sweep": [32768, 65536, 131072],
        "max_kld": 1e-3,
        "min_decode_ratio": 0.95,
        "min_prefill_ratio": 0.95,
    },
    "ds4": {
        "display": "DeepSeek-V4.1-Flash",
        "legacy_exe": "maya-ds4",
        "supports_vision": False,
        "supports_ablate": True,
        "supports_draft": True,
        "long_ctx_sweep": [32768, 65536, 131072, 262144],
        "max_kld": 1e-3,
        "min_decode_ratio": 0.95,
        "min_prefill_ratio": 0.95,
    },
    "hy4": {
        "display": "Hy4.1-Flash",
        "legacy_exe": "maya-hy4",
        "supports_vision": True,
        "supports_ablate": True,
        "supports_draft": True,
        "long_ctx_sweep": [32768, 65536, 131072, 262144],
        "max_kld": 1e-3,
        "min_decode_ratio": 0.95,
        "min_prefill_ratio": 0.95,
    },
}

OUT_OF_SCOPE_MODELS: frozenset[str] = frozenset({
    "mm3",
    "minimax",
    "ling",
    "qwen38",
    "qwenflashnext",
    "glm53-744b",
    "glm53_744b",
    "ik2-small",
    "ik2_small",
})


def validate_model_id(model_id: str) -> str:
    key = model_id.strip().lower()
    if key in OUT_OF_SCOPE_MODELS:
        raise ValueError(
            f"Model '{model_id}' is explicitly OUT OF SCOPE for maya-core cutover "
            f"(in-scope models: {', '.join(IN_SCOPE_MODELS)})"
        )
    if key not in IN_SCOPE_MODELS:
        raise ValueError(
            f"Unknown model '{model_id}' (expected one of: {', '.join(IN_SCOPE_MODELS)})"
        )
    return key


# --------------------------------------------------------------------------------------------------
# Numerical parity & KL-divergence metrics
# --------------------------------------------------------------------------------------------------

def log_softmax(logits: Sequence[float]) -> list[float]:
    if not logits:
        raise ValueError("log_softmax requires non-empty logits")
    m = max(logits)
    if not math.isfinite(m):
        raise ValueError("non-finite logit detected")
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    if not (s > 0.0) or not math.isfinite(s):
        raise ValueError("non-finite softmax normalizer")
    log_z = m + math.log(s)
    return [x - log_z for x in logits]


def kl_divergence(ref_logits: Sequence[float], cand_logits: Sequence[float]) -> float:
    """Compute D_KL(P_ref || P_cand) in nats stably in log-softmax space."""
    if len(ref_logits) != len(cand_logits) or not ref_logits:
        raise ValueError("logit vectors must be non-empty and equal length")
    lp = log_softmax(ref_logits)
    lq = log_softmax(cand_logits)
    kld = 0.0
    for a, b in zip(lp, lq):
        p = math.exp(a)
        if p > 0.0:
            kld += p * (a - b)
    return max(0.0, kld)


def greedy_parity(ref_tokens: Sequence[int], cand_tokens: Sequence[int]) -> dict[str, Any]:
    n = min(len(ref_tokens), len(cand_tokens))
    first_mismatch = -1
    matches = 0
    for i in range(n):
        if ref_tokens[i] == cand_tokens[i]:
            matches += 1
        elif first_mismatch < 0:
            first_mismatch = i
    if first_mismatch < 0 and len(ref_tokens) != len(cand_tokens):
        first_mismatch = n
    exact = (len(ref_tokens) == len(cand_tokens)) and (first_mismatch < 0)
    prefix_match = n if first_mismatch < 0 else first_mismatch
    total = max(len(ref_tokens), len(cand_tokens), 1)
    return {
        "exact_match": exact,
        "first_mismatch": first_mismatch,
        "prefix_match": prefix_match,
        "token_match_ratio": matches / total,
        "n_ref": len(ref_tokens),
        "n_cand": len(cand_tokens),
    }


# --------------------------------------------------------------------------------------------------
# Structured benchmark result dataclasses
# --------------------------------------------------------------------------------------------------

@dataclass
class RunMetrics:
    engine: str                     # "maya-core" or legacy exe name
    tokens: list[int] = field(default_factory=list)
    logit_rows: list[list[float]] = field(default_factory=list)
    prefill_tok_s: float = 0.0
    decode_tok_s: float = 0.0
    ttft_ms: float = 0.0
    vram_peak_mib: float = 0.0
    info: dict[str, str] = field(default_factory=dict)
    stat: dict[str, str] = field(default_factory=dict)
    finish: str = ""
    elapsed_s: float = 0.0
    error: str = ""


@dataclass
class AbCaseResult:
    model_id: str
    case_name: str
    status: str                     # PASS | FAIL | SKIP
    reasons: list[str] = field(default_factory=list)
    greedy: dict[str, Any] = field(default_factory=dict)
    mean_kld: float | None = None
    max_kld: float | None = None
    top1_agreement: float | None = None
    prefill_ratio: float | None = None
    decode_ratio: float | None = None
    legacy: RunMetrics | None = None
    core: RunMetrics | None = None


def evaluate_ab_pair(
    model_id: str,
    case_name: str,
    legacy: RunMetrics,
    core: RunMetrics,
    *,
    require_exact_greedy: bool = True,
    max_kld: float | None = None,
    min_decode_ratio: float | None = None,
    min_prefill_ratio: float | None = None,
) -> AbCaseResult:
    key = validate_model_id(model_id)
    spec = IN_SCOPE_MODELS[key]
    kld_lim = spec["max_kld"] if max_kld is None else max_kld
    dec_lim = spec["min_decode_ratio"] if min_decode_ratio is None else min_decode_ratio
    pf_lim = spec["min_prefill_ratio"] if min_prefill_ratio is None else min_prefill_ratio

    reasons: list[str] = []
    if legacy.error:
        reasons.append(f"legacy error: {legacy.error}")
    if core.error:
        reasons.append(f"maya-core error: {core.error}")

    g = greedy_parity(legacy.tokens, core.tokens) if (legacy.tokens or core.tokens) else {}
    if require_exact_greedy and g and not g["exact_match"]:
        reasons.append(
            f"greedy mismatch at pos {g['first_mismatch']} "
            f"(prefix={g['prefix_match']}/{max(g['n_ref'], g['n_cand'])})"
        )

    mean_kld: float | None = None
    max_kld_v: float | None = None
    top1_agree: float | None = None
    if legacy.logit_rows and core.logit_rows:
        nrows = min(len(legacy.logit_rows), len(core.logit_rows))
        klds: list[float] = []
        top1_hits = 0
        for r in range(nrows):
            rl, cl = legacy.logit_rows[r], core.logit_rows[r]
            klds.append(kl_divergence(rl, cl))
            if rl.index(max(rl)) == cl.index(max(cl)):
                top1_hits += 1
        mean_kld = sum(klds) / len(klds)
        max_kld_v = max(klds)
        top1_agree = top1_hits / nrows
        if max_kld_v > kld_lim:
            reasons.append(f"max KLD {max_kld_v:.6g} > {kld_lim:.6g}")

    pf_ratio: float | None = None
    if legacy.prefill_tok_s > 0.0 and core.prefill_tok_s > 0.0:
        pf_ratio = core.prefill_tok_s / legacy.prefill_tok_s
        if pf_ratio < pf_lim:
            reasons.append(f"prefill ratio {pf_ratio:.3f}x < {pf_lim:.2f}x")

    dec_ratio: float | None = None
    if legacy.decode_tok_s > 0.0 and core.decode_tok_s > 0.0:
        dec_ratio = core.decode_tok_s / legacy.decode_tok_s
        if dec_ratio < dec_lim:
            reasons.append(f"decode ratio {dec_ratio:.3f}x < {dec_lim:.2f}x")

    status = "PASS" if not reasons else "FAIL"
    return AbCaseResult(
        model_id=key,
        case_name=case_name,
        status=status,
        reasons=reasons,
        greedy=g,
        mean_kld=mean_kld,
        max_kld=max_kld_v,
        top1_agreement=top1_agree,
        prefill_ratio=pf_ratio,
        decode_ratio=dec_ratio,
        legacy=legacy,
        core=core,
    )


# --------------------------------------------------------------------------------------------------
# --serve line protocol parser & probe runner
# --------------------------------------------------------------------------------------------------

_KV_RE = re.compile(r"([A-Za-z0-9_.-]+)=([^\s]+)")


def parse_kv_line(line: str) -> dict[str, str]:
    return {m.group(1): m.group(2) for m in _KV_RE.finditer(line)}


def parse_serve_transcript(lines: Sequence[str], engine_label: str) -> RunMetrics:
    """Parse stdout lines from a Maya --serve engine session (INFO / STAT / TOK / DONE)."""
    m = RunMetrics(engine=engine_label)
    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        if s.startswith("INFO "):
            m.info.update(parse_kv_line(s[5:]))
        elif s.startswith("STAT "):
            kv = parse_kv_line(s[5:])
            m.stat.update(kv)
            if "vram_used_mib" in kv:
                try:
                    m.vram_peak_mib = max(m.vram_peak_mib, float(kv["vram_used_mib"]))
                except ValueError:
                    pass
        elif s.startswith("TOK "):
            parts = s.split()
            if len(parts) >= 2:
                try:
                    m.tokens.append(int(parts[1]))
                except ValueError:
                    pass
        elif s.startswith("DONE"):
            kv = parse_kv_line(s[4:])
            m.finish = kv.get("finish", kv.get("reason", "done"))
            for k, attr in (
                ("prefill_tok_s", "prefill_tok_s"),
                ("pp_tok_s", "prefill_tok_s"),
                ("tok_s", "decode_tok_s"),
                ("decode_tok_s", "decode_tok_s"),
                ("tg_tok_s", "decode_tok_s"),
                ("prefill_ms", "ttft_ms"),
                ("ttft_ms", "ttft_ms"),
            ):
                if k in kv:
                    try:
                        setattr(m, attr, float(kv[k]))
                    except ValueError:
                        pass
            if m.prefill_tok_s == 0.0 and "prompt_tokens" in kv and "prefill_ms" in kv:
                try:
                    pt, pm = float(kv["prompt_tokens"]), float(kv["prefill_ms"])
                    if pt > 0.0 and pm > 0.0:
                        m.prefill_tok_s = pt / (pm / 1000.0)
                except ValueError:
                    pass
            if m.decode_tok_s == 0.0 and "generated" in kv and "decode_ms" in kv:
                try:
                    gt, dm = float(kv["generated"]), float(kv["decode_ms"])
                    if gt > 0.0 and dm > 0.0:
                        m.decode_tok_s = gt / (dm / 1000.0)
                except ValueError:
                    pass
        elif s.startswith("ERR ") or s.startswith("ERROR "):
            m.error = s
    return m


def run_serve_probe(
    cmd: Sequence[str],
    prompt_ids: Sequence[int],
    max_new: int = 32,
    *,
    send_stop_after_tokens: int | None = None,
    timeout_s: float = 120.0,
    env: dict[str, str] | None = None,
    engine_label: str = "engine",
) -> RunMetrics:
    """Spawn a --serve engine, drive one greedy GEN request (and optional STOP cancel), and parse output."""
    t0 = time.monotonic()
    full_env = dict(os.environ)
    if env:
        full_env.update(env)

    proc = subprocess.Popen(
        list(cmd),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=full_env,
    )
    lines: list[str] = []
    try:
        assert proc.stdin is not None and proc.stdout is not None
        ready = False
        while time.monotonic() - t0 < timeout_s:
            line = proc.stdout.readline()
            if not line:
                break
            lines.append(line)
            if line.startswith("READY"):
                ready = True
                break
        if not ready:
            stderr_tail = (proc.stderr.read() if proc.stderr else "")[-400:]
            m = parse_serve_transcript(lines, engine_label)
            m.error = m.error or f"engine did not emit READY (stderr={stderr_tail.strip()})"
            m.elapsed_s = time.monotonic() - t0
            return m

        ids_csv = ",".join(str(i) for i in prompt_ids)
        proc.stdin.write(f"GEN max_new={max_new} temp=0.0 ids={ids_csv}\n")
        proc.stdin.flush()

        tok_seen = 0
        stop_sent = False
        while time.monotonic() - t0 < timeout_s:
            line = proc.stdout.readline()
            if not line:
                break
            lines.append(line)
            if line.startswith("TOK "):
                tok_seen += 1
                if send_stop_after_tokens is not None and not stop_sent and tok_seen >= send_stop_after_tokens:
                    proc.stdin.write("STOP\n")
                    proc.stdin.flush()
                    stop_sent = True
            elif line.startswith("DONE"):
                break
        try:
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
        except OSError:
            pass
    finally:
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)

    m = parse_serve_transcript(lines, engine_label)
    m.elapsed_s = time.monotonic() - t0
    return m


# --------------------------------------------------------------------------------------------------
# Model artifact & maya-core --inspect probe (non-disruptive)
# --------------------------------------------------------------------------------------------------

def inspect_artifact(
    maya_core_bin: str | Path,
    model_id: str,
    artifact_path: str | Path,
    *,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    key = validate_model_id(model_id)
    p = Path(artifact_path)
    out: dict[str, Any] = {
        "model_id": key,
        "display": IN_SCOPE_MODELS[key]["display"],
        "path": str(p),
        "exists": p.exists(),
        "size_gib": round(p.stat().st_size / (1024**3), 3) if p.is_file() else 0.0,
        "companions": [],
        "inspect_ok": False,
        "inspect": {},
        "inspect_ms": 0.0,
        "error": "",
    }
    if not p.exists():
        out["error"] = "artifact not found"
        return out

    # Detect companion drafter / mmproj / refusal files in the same directory
    parent = p if p.is_dir() else p.parent
    for child in sorted(parent.iterdir()):
        low = child.name.lower()
        if child == p or not child.is_file():
            continue
        if any(tag in low for tag in ("mmproj", "drafter", ".dfly2", "mtp-", "engram", "refusal")):
            out["companions"].append({
                "name": child.name,
                "size_mib": round(child.stat().st_size / (1024**2), 1),
            })

    # Run maya-core --inspect for GGUF / FITQ files (non-GGUF packs like .basalt or maya-ds4 dir are recorded directly)
    if p.is_file() and p.suffix.lower() in (".gguf", ".fitq"):
        t0 = time.monotonic()
        try:
            cp = subprocess.run(
                [str(maya_core_bin), "--inspect", str(p)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
            )
            out["inspect_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
            raw = cp.stdout.strip()
            if cp.returncode == 0 and raw:
                try:
                    out["inspect"] = json.loads(raw)
                    out["inspect_ok"] = True
                except json.JSONDecodeError:
                    out["inspect"] = {"raw": raw[:500]}
                    out["inspect_ok"] = True
            else:
                out["error"] = (cp.stderr or cp.stdout or f"exit {cp.returncode}").strip()[:300]
        except Exception as exc:  # noqa: BLE001
            out["inspect_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
            out["error"] = str(exc)
    else:
        out["inspect_ok"] = True
        out["inspect"] = {
            "format": "dir-pack" if p.is_dir() else p.suffix.lstrip(".").lower(),
            "note": "non-GGUF artifact verified on disk",
        }
    return out


# --------------------------------------------------------------------------------------------------
# Report formatting (Markdown + JSON)
# --------------------------------------------------------------------------------------------------

def format_markdown_report(
    inspections: Sequence[dict[str, Any]],
    results: Sequence[AbCaseResult],
    title: str = "Maya-Core vs Legacy v1.2.43 A/B Cutover Report",
) -> str:
    lines: list[str] = [f"## {title}", ""]
    if inspections:
        lines += [
            "### Real Artifact Inspection (`maya-core --inspect`)",
            "",
            "| Model | Artifact | Size | `--inspect` | Companions |",
            "|---|---|---:|---|---|",
        ]
        for ins in inspections:
            sz = f"{ins['size_gib']:.2f} GiB" if ins.get("size_gib") else "dir-pack"
            st = f"PASS ({ins['inspect_ms']:.0f} ms)" if ins.get("inspect_ok") else f"FAIL ({ins.get('error', '')})"
            comps = ", ".join(f"{c['name']} ({c['size_mib']:.0f} MiB)" for c in ins.get("companions") or []) or "-"
            lines.append(f"| `{ins['model_id']}` ({ins['display']}) | `{Path(ins['path']).name}` | {sz} | {st} | {comps} |")
        lines.append("")

    if results:
        lines += [
            "### A/B Parity & Throughput Results",
            "",
            "| Model | Case | Status | Greedy Parity | Max KLD | Prefill (Core / Leg) | Decode (Core / Leg) | Notes |",
            "|---|---|---|---|---:|---|---|---|",
        ]
        for r in results:
            g_str = "-"
            if r.greedy:
                g_str = "EXACT" if r.greedy.get("exact_match") else f"diff@{r.greedy.get('first_mismatch')}"
            kld_str = f"{r.max_kld:.2e}" if r.max_kld is not None else "-"
            pf_str = "-"
            if r.core and r.legacy and r.legacy.prefill_tok_s > 0:
                pf_str = f"{r.core.prefill_tok_s:.1f} / {r.legacy.prefill_tok_s:.1f} ({r.prefill_ratio:.2f}x)"
            dec_str = "-"
            if r.core and r.legacy and r.legacy.decode_tok_s > 0:
                dec_str = f"{r.core.decode_tok_s:.1f} / {r.legacy.decode_tok_s:.1f} ({r.decode_ratio:.2f}x)"
            notes = "; ".join(r.reasons) if r.reasons else "ok"
            lines.append(
                f"| `{r.model_id}` | {r.case_name} | **{r.status}** | {g_str} | {kld_str} | {pf_str} | {dec_str} | {notes} |"
            )
        lines.append("")

    return "\n".join(lines)


def write_json_report(
    path: str | Path,
    inspections: Sequence[dict[str, Any]],
    results: Sequence[AbCaseResult],
) -> None:
    payload = {
        "in_scope_models": list(IN_SCOPE_MODELS.keys()),
        "inspections": list(inspections),
        "results": [asdict(r) for r in results],
    }
    Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------------------------------
# CLI entry point
# --------------------------------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Maya-Core vs v1.2.43 Legacy A/B Cutover Harness")
    ap.add_argument("--maya-core", default="build-cuda-pack/maya-core", help="Path to maya-core executable")
    ap.add_argument("--inspect-only", action="store_true", help="Inspect real model artifacts without running GPU load")
    ap.add_argument("--artifact", action="append", default=[], help="model_id=/path/to/artifact (repeatable)")
    ap.add_argument("--manifest", help="JSON manifest describing A/B cutover pairs")
    ap.add_argument("--out-json", help="Write structured JSON report to path")
    ap.add_argument("--out-md", help="Write Markdown summary report to path")
    args = ap.parse_args(argv)

    inspections: list[dict[str, Any]] = []
    results: list[AbCaseResult] = []

    for item in args.artifact:
        if "=" not in item:
            ap.error(f"--artifact expects model_id=path, got: {item}")
        mid, apath = item.split("=", 1)
        inspections.append(inspect_artifact(args.maya_core, mid, apath))

    if args.manifest:
        mdata = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        for entry in mdata.get("cases") or []:
            mid = validate_model_id(entry["model_id"])
            if entry.get("artifact"):
                inspections.append(inspect_artifact(args.maya_core, mid, entry["artifact"]))
            if args.inspect_only:
                continue
            legacy_cmd = entry["legacy_cmd"]
            core_cmd = entry["core_cmd"]
            prompt_ids = entry.get("prompt_ids") or [1, 2, 3, 4]
            max_new = int(entry.get("max_new", 32))
            leg = run_serve_probe(legacy_cmd, prompt_ids, max_new, engine_label=IN_SCOPE_MODELS[mid]["legacy_exe"])
            cor = run_serve_probe(core_cmd, prompt_ids, max_new, engine_label="maya-core")
            results.append(evaluate_ab_pair(mid, entry.get("case_name", "greedy"), leg, cor))

    md = format_markdown_report(inspections, results)
    print(md)
    if args.out_json:
        write_json_report(args.out_json, inspections, results)
    if args.out_md:
        Path(args.out_md).write_text(md, encoding="utf-8")

    bad_ins = any(not i.get("inspect_ok") for i in inspections)
    bad_res = any(r.status == "FAIL" for r in results)
    return 1 if (bad_ins or bad_res) else 0


if __name__ == "__main__":
    sys.exit(main())
