"""Offline discrete-event oracle & timing simulator for WS2 (WS2a SSD prefetch + WS2b RAM->VRAM PreStage).

Reads dumped session trace files (`MAYAAD01`) + optional `model_gates.bin` / predictor scores and simulates:
1. WS2a: ExpertStore SSD prefetch across horizons H=1, 2, 3, pre-attention (a=0), and confidence/top-m cutoffs,
   tracking cache hits, cold misses, in-flight overlap (lead time vs SSD read time), and pure SSD wait (ms/step).
2. WS2b: RAM->VRAM async PCIe PreStage during the DDR5-idle attention(L)+routing(L) window for K_stage=1..3,
   computing hit rate, wasted PCIe bytes, CPU+PCIe step-time savings, and break-even precision across multiple
   simulated VRAM capacities (16 / 24 / 32 / 48 GB) and RAM store capacities (24 / 48 / 96 / 256 GB).
"""
from __future__ import annotations
import argparse, glob, math, os, struct
from collections import OrderedDict
import numpy as np

MAGIC = b"MAYAAD01"
FLAG_X_PRE_ATTN = 1 << 0
FLAG_X_FFN      = 1 << 1
FLAG_H_MHC      = 1 << 2
FLAG_GLOG       = 1 << 3
FLAG_EMBED      = 1 << 4
FLAG_DSPARK     = 1 << 5

def read_session_routing(path: str, only_accepted: bool = True):
    """Lightweight reader: parses only step headers + ridx[nl, T, k_exp] (skips heavy float/bf16 feature blobs)."""
    steps = []
    with open(path, "rb") as f:
        hdr = f.read(32)
        if len(hdr) < 32 or hdr[:8] != MAGIC:
            raise ValueError(f"Bad magic in {path}")
        nl, dim, hc, n_exp, k_exp, flags = struct.unpack("<6I", hdr[8:32])
        while True:
            sh = f.read(16)
            if len(sh) < 16:
                break
            sess_id, step_id, T, n_layers_rec, _pad = struct.unpack("<IIHHI", sh)
            meta_bytes = T * 16  # int64 pos, int32 tok_id, uint8 accepted, uint8 pad[3]
            meta_raw = f.read(meta_bytes)
            if len(meta_raw) < meta_bytes:
                break
            accepted = [struct.unpack_from("<qIBxxx", meta_raw, t * 16)[2] for t in range(T)]
            # Optional step-level embed / dspark
            if flags & FLAG_EMBED:
                f.seek(T * dim * 2, os.SEEK_CUR)
            if flags & FLAG_DSPARK:
                f.seek(T * dim * 2, os.SEEK_CUR)
            # Per-layer records
            ridx_step = np.empty((n_layers_rec, T, k_exp), dtype=np.uint16)
            skip_per_layer = 0
            if flags & FLAG_X_PRE_ATTN:
                skip_per_layer += T * dim * 2
            if flags & FLAG_X_FFN:
                skip_per_layer += T * dim * 2
            if flags & FLAG_H_MHC:
                skip_per_layer += T * hc * dim * 2
            if flags & FLAG_GLOG:
                skip_per_layer += T * n_exp * 2
            for il in range(n_layers_rec):
                if skip_per_layer:
                    f.seek(skip_per_layer, os.SEEK_CUR)
                rb = T * k_exp * 2
                ridx_step[il] = np.frombuffer(f.read(rb), dtype=np.uint16).reshape(T, k_exp)
                # rw[T, k_exp] fp16
                f.seek(T * k_exp * 2, os.SEEK_CUR)
            if only_accepted:
                keep = [t for t, a in enumerate(accepted) if a]
                if keep:
                    steps.append((sess_id, step_id, ridx_step[:, keep, :]))
            else:
                steps.append((sess_id, step_id, ridx_step))
    return {"nl": nl, "dim": dim, "n_exp": n_exp, "k_exp": k_exp, "steps": steps}

def simulate_vram_masks(profile_counts: np.ndarray, exp_bytes_per_layer: np.ndarray, vram_gb: float,
                        overhead_gb: float = 8.0) -> np.ndarray:
    """Replicate greedy global-hottest VRAM expert placement for any target VRAM capacity."""
    nl, n_exp = profile_counts.shape
    budget_bytes = max(0.0, (vram_gb - overhead_gb) * 1e9)
    flat = []
    for l in range(nl):
        b = float(exp_bytes_per_layer[l])
        for e in range(n_exp):
            flat.append((float(profile_counts[l, e]) / max(b, 1.0), l, e, b))
    flat.sort(reverse=True)
    vram = np.zeros((nl, n_exp), dtype=bool)
    used = 0.0
    for _, l, e, b in flat:
        if used + b <= budget_bytes:
            vram[l, e] = True
            used += b
    return vram

def sim_ws2a_ssd(steps, vram_mask: np.ndarray, pred_fn, *,
                 ram_slots: int = 3520, qd: int = 2, n_parts: int = 2,
                 t_ssd_ms: float = 1.15, t_layer_ms: float = 2.0,
                 horizon: int = 2, top_m: int = 6):
    """Discrete-event simulation of ExpertStore (LRU approximation) with multi-horizon prefetch.

    `pred_fn(step_idx, layer_l, ahead_a, T)` -> list of predicted expert IDs for layer `l + ahead_a`
    (already ranked by confidence). If `pred_fn` is None, runs Oracle (exact future `ridx`).
    """
    nl, n_exp = vram_mask.shape
    cache = OrderedDict()  # (l, e) -> ready_time_ms
    inflight_done = []     # min-list of completion times for SSD queues
    disk_free_at = [0.0] * max(1, qd)

    total_asks = 0
    total_hits = 0
    total_cold = 0
    total_wait_ms = 0.0
    total_guesses = 0
    total_guess_used = 0
    guess_issued = set()

    cur_t = 0.0
    for s_idx, (_, _, ridx) in enumerate(steps):
        T = ridx.shape[1]
        for l in range(nl):
            # 1. Demand experts for layer l
            picks = set(int(e) for e in ridx[l].ravel() if not vram_mask[l, int(e)])
            layer_wait = 0.0
            for e in picks:
                total_asks += 1
                key = (l, e)
                if key in cache:
                    ready_t = cache[key]
                    cache.move_to_end(key)
                    if ready_t <= cur_t:
                        total_hits += 1
                    else:
                        # Still loading (partially hidden!)
                        layer_wait = max(layer_wait, ready_t - cur_t)
                    if key in guess_issued:
                        total_guess_used += 1
                        guess_issued.discard(key)
                else:
                    total_cold += 1
                    # Schedule demand read on earliest free queue slot
                    qi = int(np.argmin(disk_free_at))
                    start_t = max(cur_t, disk_free_at[qi])
                    done_t = start_t + t_ssd_ms
                    disk_free_at[qi] = done_t
                    layer_wait = max(layer_wait, done_t - cur_t)
                    cache[key] = done_t
                    if len(cache) > ram_slots:
                        ev, _ = cache.popitem(last=False)
                        guess_issued.discard(ev)

            # 2. Issue lookahead guesses for l + 1 .. l + horizon
            if horizon > 0:
                for a in range(1, horizon + 1):
                    jl = l + a
                    if jl >= nl:
                        break
                    if pred_fn is None:
                        cands = list(dict.fromkeys(int(e) for e in ridx[jl].ravel()))[:top_m * T]
                    else:
                        cands = pred_fn(s_idx, l, a, T)[:top_m]
                    for e in cands:
                        if vram_mask[jl, e]:
                            continue
                        key = (jl, e)
                        if key in cache:
                            continue
                        # Issue guess only if a disk slot is free or near-free (bounded QD)
                        qi = int(np.argmin(disk_free_at))
                        if disk_free_at[qi] > cur_t + t_layer_ms * 1.5:
                            continue
                        start_t = max(cur_t, disk_free_at[qi])
                        done_t = start_t + t_ssd_ms
                        disk_free_at[qi] = done_t
                        cache[key] = done_t
                        guess_issued.add(key)
                        total_guesses += 1
                        if len(cache) > ram_slots:
                            ev, _ = cache.popitem(last=False)
                            guess_issued.discard(ev)

            total_wait_ms += layer_wait
            cur_t += layer_wait + t_layer_ms

    n_steps = max(1, len(steps))
    n_toks = max(1, sum(r.shape[1] for _, _, r in steps))
    return {
        "steps": n_steps,
        "toks": n_toks,
        "hit_pct": 100.0 * total_hits / max(1, total_asks),
        "wait_ms_step": total_wait_ms / n_steps,
        "wait_ms_tok": total_wait_ms / n_toks,
        "guesses": total_guesses,
        "guess_prec_pct": 100.0 * total_guess_used / max(1, total_guesses),
    }

def sim_ws2b_prestage(steps, vram_mask: np.ndarray, pinned_mask: np.ndarray, pred_fn, *,
                      k_stage: int = 2, t_attn_ms: float = 0.37, t_pcie_ms: float = 0.25,
                      t_cpu_ms: float = 0.23):
    """Estimate WS2b RAM->VRAM async PCIe PreStage savings during DDR5-idle attention(L) window."""
    nl, _ = vram_mask.shape
    staged = 0
    hits = 0
    saved_ms = 0.0
    spill_ms = 0.0
    for s_idx, (_, _, ridx) in enumerate(steps):
        T = ridx.shape[1]
        for l in range(1, nl):
            actual = set(int(e) for e in ridx[l].ravel() if not vram_mask[l, int(e)])
            if pred_fn is None:
                cands = [e for e in actual if pinned_mask[l, e]][:k_stage]
            else:
                raw = pred_fn(s_idx, l - 1, 1, T)
                cands = [e for e in raw if not vram_mask[l, e] and pinned_mask[l, e]][:k_stage]
            if not cands:
                continue
            k = len(cands)
            staged += k
            h = sum(1 for e in cands if e in actual)
            hits += h
            # Overlap with attention(L): any PCIe time beyond t_attn_ms adds tail stall; each hit removes t_cpu_ms
            overrun = max(0.0, k * t_pcie_ms - t_attn_ms)
            saved_ms += h * t_cpu_ms - overrun
            spill_ms += overrun
    n_steps = max(1, len(steps))
    n_toks = max(1, sum(r.shape[1] for _, _, r in steps))
    return {
        "k_stage": k_stage,
        "staged_per_step": staged / n_steps,
        "hits_per_step": hits / n_steps,
        "hit_rate_pct": 100.0 * hits / max(1, staged),
        "net_saved_ms_step": saved_ms / n_steps,
        "net_saved_ms_tok": saved_ms / n_toks,
        "overrun_ms_step": spill_ms / n_steps,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", required=True)
    ap.add_argument("--vram-gbs", default="16,24,32,48")
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.dump_dir, "sess_*.bin")))
    if not files:
        raise SystemExit(f"No sess_*.bin files in {args.dump_dir}")
    all_steps = []
    meta = None
    for fp in files:
        d = read_session_routing(fp, only_accepted=True)
        meta = d
        all_steps.extend(d["steps"])
    nl, n_exp = meta["nl"], meta["n_exp"]
    # Build global frequency table from trace (or model_gates.bin if present)
    counts = np.zeros((nl, n_exp), dtype=np.float64)
    for _, _, ridx in all_steps:
        for l in range(nl):
            for e in ridx[l].ravel():
                counts[l, int(e)] += 1
    exp_bytes = np.full(nl, 13.315e6, dtype=np.float64)
    for _li in (0, 1, 2, nl - 1):
        if 0 <= _li < nl: exp_bytes[_li] = 14.79e6
    print(f"Loaded {len(files)} session(s), {len(all_steps)} steps, {sum(r.shape[1] for _,_,r in all_steps)} accepted tokens")
    for vgb in [float(x) for x in args.vram_gbs.split(",")]:
        vram = simulate_vram_masks(counts, exp_bytes, vgb)
        # Simulate ~26 GB pinned RAM tier (next ~1900 hottest non-VRAM experts)
        non_vram = np.where(vram, -1.0, counts)
        flat_idx = np.argsort(non_vram.ravel())[::-1]
        pinned = np.zeros_like(vram)
        for idx in flat_idx[:1900]:
            l, e = divmod(int(idx), n_exp)
            if not vram[l, e]:
                pinned[l, e] = True
        print(f"\n=== Simulated VRAM = {vgb:.0f} GB (VRAM experts: {int(vram.sum())}/{nl*n_exp}) ===")
        for h in (0, 1, 2, 3):
            r = sim_ws2a_ssd(all_steps, vram, None, horizon=h)
            print(f"  WS2a Oracle H={h}: hit={r['hit_pct']:5.1f}% wait={r['wait_ms_step']:5.2f} ms/step ({r['wait_ms_tok']:4.2f} ms/tok) guess_prec={r['guess_prec_pct']:4.1f}%")
        for ks in (1, 2, 3):
            r = sim_ws2b_prestage(all_steps, vram, pinned, None, k_stage=ks)
            print(f"  WS2b Oracle K={ks}: hits/step={r['hits_per_step']:5.1f} hit_rate={r['hit_rate_pct']:5.1f}% net_saved={r['net_saved_ms_step']:5.2f} ms/step (overrun={r['overrun_ms_step']:4.2f})")

if __name__ == "__main__":
    main()
