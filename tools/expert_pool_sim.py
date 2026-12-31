#!/usr/bin/env python3
"""tools/expert_pool_sim.py - Offline ExpertPool eviction & profile-warmth simulator (Task #25).

Replays recorded (or synthetic Zipf + bursty + cross-layer correlated) MoE
expert-routing traces offline to compare eviction/prefetch policies across
8 / 12 / 16 / 24 / 32 GB VRAM budgets for nemochonk, hy4, glm53, and ds4:
  - lru          : Least Recently Used
  - lfu          : Exact frequency count (tie-broken by recency)
  - freq_decay   : Exponentially decayed frequency (adapts to topic shifts)
  - lookahead    : Cross-layer lookahead prefetch + freq_decay eviction
  - warm_profile : Same policies initialized from a warm --profile prior vs cold start

Outputs hit rate (%) and simulated PCIe H2D traffic (GB and MB/token) in JSON
and Markdown tables so Wave 3.2+ adopts only proven winners.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import random
import struct
import sys
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class ModelSpec:
    name: str
    n_layers: int
    n_experts: int
    top_k: int
    expert_mib: float       # quantized weight size of 1 (layer, expert) slot in MiB
    dense_overhead_gb: float  # dense + KV + runtime reserve before expert pool


MODEL_SPECS: Dict[str, ModelSpec] = {
    "nemochonk": ModelSpec("nemochonk", n_layers=40, n_experts=128, top_k=4, expert_mib=4.5, dense_overhead_gb=4.2),
    "hy4":       ModelSpec("hy4",       n_layers=42, n_experts=256, top_k=8, expert_mib=2.8, dense_overhead_gb=3.8),
    "glm53":     ModelSpec("glm53",     n_layers=61, n_experts=288, top_k=8, expert_mib=3.2, dense_overhead_gb=5.0),
    "ds4":       ModelSpec("ds4",       n_layers=61, n_experts=256, top_k=8, expert_mib=3.5, dense_overhead_gb=5.5),
}

DEFAULT_BUDGETS_GB: Tuple[int, ...] = (8, 12, 16, 24, 32)
POLICIES: Tuple[str, ...] = ("lru", "lfu", "freq_decay", "lookahead")


@dataclass
class SimResult:
    model: str
    vram_gb: float
    pool_slots: int
    policy: str
    warm_profile: bool
    total_lookups: int
    hits: int
    misses: int
    prefetches: int
    hit_rate_pct: float
    h2d_total_gb: float
    h2d_mb_per_token: float


def compute_pool_slots(spec: ModelSpec, vram_gb: float) -> int:
    avail_mib = max(0.0, (vram_gb - spec.dense_overhead_gb) * 1024.0)
    slots = int(avail_mib // spec.expert_mib)
    total_unique = spec.n_layers * spec.n_experts
    return min(total_unique, max(spec.top_k, slots))


def generate_synthetic_trace(
    spec: ModelSpec,
    n_tokens: int = 200,
    *,
    seed: int = 42,
    zipf_alpha: float = 1.15,
    topic_shift_every: int = 60,
) -> Tuple[List[List[Tuple[int, int]]], Dict[Tuple[int, int], float]]:
    """Generate a realistic multi-token MoE routing trace with Zipf hot experts,
    periodic topic shifts, and cross-layer expert correlation.

    Returns (trace_per_token, warm_profile_scores) where each token is a list of
    (layer, expert_id) accesses in execution order.
    """
    rng = random.Random(seed)
    ranks = [1.0 / ((r + 1) ** zipf_alpha) for r in range(spec.n_experts)]
    cdf: List[float] = []
    acc = 0.0
    for w in ranks:
        acc += w
        cdf.append(acc)
    cdf = [c / acc for c in cdf]

    # Per-layer permutation of hot experts for two alternating domains (coding vs prose).
    domain_perms: List[List[List[int]]] = []
    for _dom in range(2):
        perms_for_dom = []
        for _l in range(spec.n_layers):
            p = list(range(spec.n_experts))
            rng.shuffle(p)
            perms_for_dom.append(p)
        domain_perms.append(perms_for_dom)

    def sample_rank() -> int:
        u = rng.random()
        lo, hi = 0, len(cdf) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cdf[mid] < u:
                lo = mid + 1
            else:
                hi = mid
        return lo

    trace: List[List[Tuple[int, int]]] = []
    profile_counts: Dict[Tuple[int, int], float] = {}

    for tok in range(n_tokens):
        dom = (tok // max(1, topic_shift_every)) % 2
        tok_accesses: List[Tuple[int, int]] = []
        prev_layer_chosen: List[int] = []
        for layer in range(spec.n_layers):
            perm = domain_perms[dom][layer]
            chosen: set[int] = set()
            # 25% cross-layer correlation (simulates routed topic continuity)
            if prev_layer_chosen and rng.random() < 0.25:
                corr = perm[prev_layer_chosen[0] % spec.n_experts]
                chosen.add(corr)
            while len(chosen) < spec.top_k:
                chosen.add(perm[sample_rank()])
            ordered = sorted(chosen)
            prev_layer_chosen = ordered
            for eid in ordered:
                key = (layer, eid)
                tok_accesses.append(key)
                # Build warm profile from domain-0 calibration distribution
                if dom == 0:
                    profile_counts[key] = profile_counts.get(key, 0.0) + 1.0
        trace.append(tok_accesses)

    return trace, profile_counts


def load_trace_jsonl(path: Path) -> List[List[Tuple[int, int]]]:
    """Load recorded routing trace: each line is JSON {"experts": [[layer, eid], ...]}."""
    trace: List[List[Tuple[int, int]]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        obj = json.loads(s)
        trace.append([(int(l), int(e)) for l, e in obj["experts"]])
    return trace


def load_profile_priors(path: Path, spec: ModelSpec) -> Dict[Tuple[int, int], float]:
    """Load warm profile counts from JSON or raw binary uint32/float32 expert-profile.bin."""
    raw = path.read_bytes()
    if path.suffix.lower() == ".json":
        obj = json.loads(raw.decode("utf-8"))
        return {(int(k.split(":")[0]), int(k.split(":")[1])): float(v) for k, v in obj.items()}
    # Binary fallback: interpret 4-byte little-endian uint32 counts (skipping small header if present).
    n_total = spec.n_layers * spec.n_experts
    need = n_total * 4
    offset = max(0, len(raw) - need)
    counts = struct.unpack(f"<{min(n_total, (len(raw) - offset) // 4)}I", raw[offset:offset + min(n_total, (len(raw) - offset) // 4) * 4])
    priors: Dict[Tuple[int, int], float] = {}
    for idx, c in enumerate(counts):
        if c > 0:
            priors[(idx // spec.n_experts, idx % spec.n_experts)] = float(c)
    return priors


def simulate_policy(
    spec: ModelSpec,
    trace: Sequence[Sequence[Tuple[int, int]]],
    vram_gb: float,
    policy: str,
    *,
    warm_profile: bool = False,
    profile_priors: Optional[Mapping[Tuple[int, int], float]] = None,
    decay: float = 0.992,
) -> SimResult:
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; expected one of {POLICIES}")
    cap = compute_pool_slots(spec, vram_gb)
    resident: OrderedDict[Tuple[int, int], None] = OrderedDict()
    # Store exponentially scaled weights (score * inv_decay^tok_idx) so decay is O(1)
    # per token with lazy min-heap O(log cap) eviction instead of O(cap) scans.
    freq: Dict[Tuple[int, int], float] = {}
    last_seen: Dict[Tuple[int, int], int] = {}
    heap: List[Tuple[float, int, Tuple[int, int]]] = []
    use_decay = policy in ("freq_decay", "lookahead")
    inv_decay = (1.0 / decay) if (use_decay and decay > 0.0) else 1.0
    scale = 1.0

    def push_heap(k: Tuple[int, int]) -> None:
        if policy != "lru":
            heapq.heappush(heap, (freq.get(k, 0.0), last_seen.get(k, 0), k))

    if warm_profile and profile_priors:
        ranked = sorted(profile_priors.items(), key=lambda kv: kv[1], reverse=True)[:cap]
        for key, score in ranked:
            resident[key] = None
            freq[key] = score
            last_seen[key] = 0
            push_heap(key)

    hits = 0
    misses = 0
    prefetches = 0
    step = 0

    def evict_one(protected: set[Tuple[int, int]]) -> None:
        if len(resident) < cap:
            return
        if policy == "lru":
            for cand in resident:
                if cand not in protected:
                    resident.pop(cand)
                    return
            resident.popitem(last=False)
            return
        reinsert: List[Tuple[float, int, Tuple[int, int]]] = []
        evicted = False
        while heap:
            sc, ls, cand = heapq.heappop(heap)
            if cand not in resident:
                continue
            cur_sc = freq.get(cand, 0.0)
            cur_ls = last_seen.get(cand, 0)
            if sc != cur_sc or ls != cur_ls:
                continue
            if cand in protected:
                reinsert.append((sc, ls, cand))
                continue
            resident.pop(cand)
            evicted = True
            break
        for item in reinsert:
            heapq.heappush(heap, item)
        if not evicted:
            resident.popitem(last=False)

    # Pre-build top-K per-layer lookahead table from warm priors or online observation.
    layer_hot: Dict[int, List[Tuple[int, int]]] = {}
    if profile_priors:
        by_layer: Dict[int, List[Tuple[Tuple[int, int], float]]] = {}
        for k, sc in profile_priors.items():
            by_layer.setdefault(k[0], []).append((k, sc))
        for l, items in by_layer.items():
            items.sort(key=lambda x: x[1], reverse=True)
            layer_hot[l] = [k for k, _ in items[: max(2, spec.top_k // 2)]]

    for tok_idx, tok_accesses in enumerate(trace):
        if use_decay and tok_idx > 0:
            scale *= inv_decay
            # Periodically renormalize to avoid float overflow on very long traces.
            if scale > 1e12:
                inv_s = 1.0 / scale
                for k in freq:
                    freq[k] *= inv_s
                heap = [(freq[k], last_seen.get(k, 0), k) for k in resident]
                heapq.heapify(heap)
                scale = 1.0

        by_layer_tok: Dict[int, List[Tuple[int, int]]] = {}
        for key in tok_accesses:
            by_layer_tok.setdefault(key[0], []).append(key)

        for layer in sorted(by_layer_tok.keys()):
            active = by_layer_tok[layer]
            protected = set(active)
            for key in active:
                step += 1
                last_seen[key] = step
                freq[key] = freq.get(key, 0.0) + scale
                if key in resident:
                    hits += 1
                    resident.move_to_end(key)
                    push_heap(key)
                else:
                    misses += 1
                    evict_one(protected)
                    resident[key] = None
                    push_heap(key)

            # Cross-layer lookahead: prefetch top predicted missing experts of layer+1.
            if policy == "lookahead" and (layer + 1) < spec.n_layers:
                cands = layer_hot.get(layer + 1, [])
                for pf in cands[:2]:
                    if pf not in resident and len(resident) <= cap:
                        evict_one(protected)
                        resident[pf] = None
                        push_heap(pf)
                        prefetches += 1

    total = hits + misses
    hit_rate = (100.0 * hits / total) if total > 0 else 100.0
    h2d_mib = (misses + prefetches) * spec.expert_mib
    n_toks = max(1, len(trace))
    return SimResult(
        model=spec.name,
        vram_gb=vram_gb,
        pool_slots=cap,
        policy=policy,
        warm_profile=warm_profile,
        total_lookups=total,
        hits=hits,
        misses=misses,
        prefetches=prefetches,
        hit_rate_pct=round(hit_rate, 2),
        h2d_total_gb=round(h2d_mib / 1024.0, 3),
        h2d_mb_per_token=round(h2d_mib / n_toks, 2),
    )


def run_sweep(
    models: Sequence[str] = ("nemochonk", "hy4", "glm53", "ds4"),
    budgets_gb: Sequence[float] = DEFAULT_BUDGETS_GB,
    policies: Sequence[str] = POLICIES,
    n_tokens: int = 120,
    seed: int = 42,
) -> List[SimResult]:
    results: List[SimResult] = []
    for m in models:
        spec = MODEL_SPECS[m]
        trace, priors = generate_synthetic_trace(spec, n_tokens=n_tokens, seed=seed)
        for budget in budgets_gb:
            for warm in (False, True):
                for pol in policies:
                    results.append(
                        simulate_policy(
                            spec,
                            trace,
                            budget,
                            pol,
                            warm_profile=warm,
                            profile_priors=priors if (warm or pol == "lookahead") else None,
                        )
                    )
    return results


def format_markdown(results: Sequence[SimResult]) -> str:
    lines = [
        "| Model | VRAM (GB) | Pool Slots | Policy | Profile | Hit Rate (%) | Misses | Prefetches | H2D Total (GB) | H2D (MB/tok) |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        prof = "warm" if r.warm_profile else "cold"
        lines.append(
            f"| `{r.model}` | {r.vram_gb:g} | {r.pool_slots} | `{r.policy}` | {prof} | "
            f"{r.hit_rate_pct:.2f}% | {r.misses} | {r.prefetches} | {r.h2d_total_gb:.3f} | {r.h2d_mb_per_token:.2f} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Offline ExpertPool eviction & profile-warmth simulator")
    ap.add_argument("--models", default="nemochonk,hy4,glm53,ds4", help="Comma-separated model list")
    ap.add_argument("--budgets", default="8,12,16,24,32", help="Comma-separated VRAM budgets in GB")
    ap.add_argument("--tokens", type=int, default=120, help="Synthetic trace length in tokens")
    ap.add_argument("--trace", help="Optional JSONL trace file (single model)")
    ap.add_argument("--profile", help="Optional profile prior JSON or expert-profile.bin")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--json-out", help="Write full JSON results to path")
    ap.add_argument("--md-out", help="Write Markdown table to path")
    args = ap.parse_args(argv)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    budgets = [float(b.strip()) for b in args.budgets.split(",") if b.strip()]
    for m in models:
        if m not in MODEL_SPECS:
            sys.stderr.write(f"unknown model {m!r}; choices: {sorted(MODEL_SPECS)}\n")
            return 2

    if args.trace:
        if len(models) != 1:
            sys.stderr.write("--trace requires exactly one model in --models\n")
            return 2
        spec = MODEL_SPECS[models[0]]
        trace = load_trace_jsonl(Path(args.trace))
        priors = load_profile_priors(Path(args.profile), spec) if args.profile else None
        results = [
            simulate_policy(spec, trace, b, p, warm_profile=w, profile_priors=priors)
            for b in budgets
            for w in ((False, True) if priors else (False,))
            for p in POLICIES
        ]
    else:
        results = run_sweep(models=models, budgets_gb=budgets, n_tokens=args.tokens, seed=args.seed)

    md = format_markdown(results)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps([asdict(r) for r in results], indent=2) + "\n", encoding="utf-8")
    if args.md_out:
        Path(args.md_out).write_text(md, encoding="utf-8")
    sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
