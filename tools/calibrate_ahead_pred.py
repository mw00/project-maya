#!/usr/bin/env python3
"""
Offline Residual-Ridge Calibrator for GLM Lookahead Predictor (MYAD v1 -> MYAP v1).

Reads a MYAD v1 dump produced by MAYA_GLM_AHEAD_DUMP=<path>, aligns (tok_idx, il)
with (tok_idx, il + 1 + d) for d in 0..depths-1, splits train/validation by token
(--val-frac), and fits Residual Ridge Regression anchored at W_raw:

    W_cal = W_raw + dW,   y_hat = X @ W_cal^T + b_cal
    min || X @ dW^T + b_cal - (Y - X @ W_raw^T) ||_F^2 + lam * || dW ||_F^2

Evaluates quantized W_cal against W_raw on held-out tokens using
score = sigmoid(logit) + router_bias, keeps only pairs that beat W_raw by >0.02
top-8 overlap, and writes a MYAP v1 binary (GGML_TYPE_Q8_0 or GGML_TYPE_BF16).
"""

import argparse
import os
import struct
import sys
import time
import numpy as np

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30


def dequant_router_w(raw: bytes, rtype: int, n_embd: int, n_expert: int) -> np.ndarray:
    """Decode router_w from dump header into float32 [n_expert, n_embd]."""
    if rtype == GGML_TYPE_F32:
        return np.frombuffer(raw, dtype=np.float32).reshape(n_expert, n_embd).copy()
    if rtype == GGML_TYPE_F16:
        return np.frombuffer(raw, dtype=np.float16).reshape(n_expert, n_embd).astype(np.float32)
    if rtype == GGML_TYPE_BF16:
        u16 = np.frombuffer(raw, dtype=np.uint16).reshape(n_expert, n_embd)
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32).copy()
    if rtype == GGML_TYPE_Q8_0:
        nb = n_embd // 32
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_expert, nb, 34)
        d = arr[:, :, :2].copy().view(np.float16).reshape(n_expert, nb, 1).astype(np.float32)
        qs = arr[:, :, 2:].view(np.int8).astype(np.float32)
        return (d * qs).reshape(n_expert, n_embd)
    raise ValueError(f"Unsupported router_type={rtype} in MYAD header")


def quant_q8_0(w: np.ndarray) -> bytes:
    """Quantize float32 [n_out, n_in] (n_in % 32 == 0) to exact ggml Q8_0 (34B/32 elems)."""
    n_out, n_in = w.shape
    assert n_in % 32 == 0
    nb = n_in // 32
    blk = w.reshape(n_out, nb, 32).astype(np.float32)
    amax = np.max(np.abs(blk), axis=2, keepdims=True)
    d = np.where(amax > 0.0, amax / 127.0, 0.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_d = np.where(d_f32 > 0.0, 1.0 / d_f32, 0.0)
    qs = np.clip(np.rint(blk * inv_d), -127, 127).astype(np.int8)
    out = np.empty((n_out, nb, 34), dtype=np.uint8)
    out[:, :, :2] = d.view(np.uint8).reshape(n_out, nb, 2)
    out[:, :, 2:] = qs.view(np.uint8)
    return out.tobytes()


def quant_bf16(w: np.ndarray) -> bytes:
    """Round float32 [n_out, n_in] to IEEE BF16 (round-to-nearest-even)."""
    u32 = np.ascontiguousarray(w, dtype=np.float32).view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)
    return bf16.tobytes()


def read_myad(path: str):
    with open(path, "rb") as f:
        hdr = f.read(24)
        magic, ver, l0, l1, n_embd, n_expert = struct.unpack("<4sIIIII", hdr)
        assert magic == b"MYAD" and ver == 1, f"Bad MYAD header: {magic} v{ver}"
        n_layers_part = l1 - l0
        is_moe = {}
        router_w = {}
        router_bias = {}
        for il in range(l0, l1):
            desc = f.read(16)
            mflag, _, _, _, rtype, w_bytes, b_bytes = struct.unpack("<BBBBIII", desc)
            is_moe[il] = bool(mflag)
            wb = f.read(w_bytes) if w_bytes > 0 else b""
            bb = f.read(b_bytes) if b_bytes > 0 else b""
            if mflag and w_bytes > 0:
                router_w[il] = dequant_router_w(wb, rtype, n_embd, n_expert)
            if mflag and b_bytes > 0:
                router_bias[il] = np.frombuffer(bb, dtype=np.float32).copy()
            elif mflag:
                router_bias[il] = np.zeros(n_expert, dtype=np.float32)

        rec_bytes = 8 + (n_embd + n_expert) * 2
        rest = f.read()
        n_rec = len(rest) // rec_bytes
        if len(rest) % rec_bytes != 0:
            print(f"[WARN] Truncated trailing {len(rest) % rec_bytes} bytes ignored", flush=True)

    x_by_il = {il: {} for il in range(l0, l1) if is_moe.get(il)}
    y_by_il = {il: {} for il in range(l0, l1) if is_moe.get(il)}
    mv = memoryview(rest)
    for r in range(n_rec):
        off = r * rec_bytes
        tok_idx, il, flags = struct.unpack_from("<IHH", mv, off)
        if il not in x_by_il:
            continue
        xf = np.frombuffer(mv[off + 8 : off + 8 + n_embd * 2], dtype=np.float16)
        yf = np.frombuffer(mv[off + 8 + n_embd * 2 : off + rec_bytes], dtype=np.float16)
        x_by_il[il][tok_idx] = xf
        y_by_il[il][tok_idx] = yf

    return {
        "l0": l0, "l1": l1, "n_embd": n_embd, "n_expert": n_expert,
        "is_moe": is_moe, "router_w": router_w, "router_bias": router_bias,
        "x_by_il": x_by_il, "y_by_il": y_by_il, "n_rec": n_rec,
    }


def eval_scores(pred_logits: np.ndarray, true_logits: np.ndarray, bias: np.ndarray, k: int = 8):
    """Exact model selection rule: score = sigmoid(logit) + bias. Returns recall@8, rank-precision, margin-precision."""
    def sig_sc(lg):
        lg_c = np.clip(lg, -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-lg_c)) + bias[None, :]

    ps = sig_sc(pred_logits)
    ts = sig_sc(true_logits)
    ne = ts.shape[1]
    ke = min(k, ne)
    t_top = np.argpartition(-ts, ke, axis=1)[:, :ke] if ke < ne else np.argsort(-ts, axis=1)[:, :ke]
    p_ord = np.argsort(-ps, axis=1)
    p_top = p_ord[:, :ke]
    p_top_sc = np.take_along_axis(ps, p_top, axis=1)
    if ke < ne:
        p_next = np.take_along_axis(ps, p_ord[:, ke : ke + 1], axis=1)
        margins = np.clip(p_top_sc - p_next, 0.0, 0.255)
    else:
        margins = np.zeros_like(p_top_sc)

    n = pred_logits.shape[0]
    hits_by_rank = np.zeros(k, dtype=np.int64)
    total_hits = 0
    margin_bins = [0.005, 0.010, 0.015, 0.020, 0.030, 0.050]
    m_hits = np.zeros(len(margin_bins), dtype=np.int64)
    m_cnt = np.zeros(len(margin_bins), dtype=np.int64)
    for i in range(n):
        tset = set(t_top[i].tolist())
        for r in range(ke):
            hit = 1 if int(p_top[i, r]) in tset else 0
            hits_by_rank[r] += hit
            total_hits += hit
            mg = float(margins[i, r])
            for bi, thr in enumerate(margin_bins):
                if mg >= thr:
                    m_cnt[bi] += 1
                    m_hits[bi] += hit
    return {
        "ov8": total_hits / max(1, n),
        "rank_prec": hits_by_rank / max(1, n),
        "m_bins": margin_bins,
        "m_hits": m_hits,
        "m_cnt": m_cnt,
        "m_prec": m_hits / np.maximum(1, m_cnt),
        "m_cov": m_hits / max(1, n * k),
    }


def solve_residual_ridge(X_tr, R_tr, X_va, Y_va, W_raw, bias, lambdas, use_torch=False):
    """
    Solve Residual Ridge on R_tr = Y_tr - X_tr @ W_raw^T with unregularized bias b_cal.
    Center X and R so b_cal = mean(R_tr) - mean(X_tr) @ dW^T is exact & unregularized.
    """
    x_mean = X_tr.mean(axis=0, keepdims=True)
    r_mean = R_tr.mean(axis=0, keepdims=True)
    Xc = X_tr - x_mean
    Rc = R_tr - r_mean

    best_ov = -1.0
    best_lam = 0.0
    best_W = None
    best_b = None

    if use_torch:
        import torch
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        Xt = torch.from_numpy(Xc).to(dev, dtype=torch.float32)
        Rt = torch.from_numpy(Rc).to(dev, dtype=torch.float32)
        # Dual / Primal choice: if N < D, use Woodbury / dual (N x N) else primal (D x D)
        N, D = Xt.shape
        if N < D:
            K = Xt @ Xt.T  # [N, N]
            eye = torch.eye(N, device=dev, dtype=torch.float32)
            for lam in lambdas:
                alpha = torch.linalg.solve(K + lam * eye, Rt)
                dW = (Xt.T @ alpha).T  # [E, D]
                dW_np = dW.cpu().numpy()
                W_cal = W_raw + dW_np
                b_cal = (r_mean - x_mean @ dW_np.T).reshape(-1).astype(np.float32)
                pred_va = X_va @ W_cal.T + b_cal[None, :]
                ev = eval_scores(pred_va, Y_va, bias)
                if ev["ov8"] > best_ov:
                    best_ov, best_lam, best_W, best_b = ev["ov8"], lam, W_cal, b_cal
        else:
            G = Xt.T @ Xt  # [D, D]
            RHS = Xt.T @ Rt  # [D, E]
            eye = torch.eye(D, device=dev, dtype=torch.float32)
            for lam in lambdas:
                dW = torch.linalg.solve(G + lam * eye, RHS).T  # [E, D]
                dW_np = dW.cpu().numpy()
                W_cal = W_raw + dW_np
                b_cal = (r_mean - x_mean @ dW_np.T).reshape(-1).astype(np.float32)
                pred_va = X_va @ W_cal.T + b_cal[None, :]
                ev = eval_scores(pred_va, Y_va, bias)
                if ev["ov8"] > best_ov:
                    best_ov, best_lam, best_W, best_b = ev["ov8"], lam, W_cal, b_cal
    else:
        N, D = Xc.shape
        if N < D:
            K = Xc @ Xc.T
            eye = np.eye(N, dtype=np.float32)
            for lam in lambdas:
                alpha = np.linalg.solve(K + lam * eye, Rc)
                dW_np = (Xc.T @ alpha).T
                W_cal = W_raw + dW_np
                b_cal = (r_mean - x_mean @ dW_np.T).reshape(-1).astype(np.float32)
                pred_va = X_va @ W_cal.T + b_cal[None, :]
                ev = eval_scores(pred_va, Y_va, bias)
                if ev["ov8"] > best_ov:
                    best_ov, best_lam, best_W, best_b = ev["ov8"], lam, W_cal, b_cal
        else:
            G = Xc.T @ Xc
            RHS = Xc.T @ Rc
            eye = np.eye(D, dtype=np.float32)
            for lam in lambdas:
                dW_np = np.linalg.solve(G + lam * eye, RHS).T
                W_cal = W_raw + dW_np
                b_cal = (r_mean - x_mean @ dW_np.T).reshape(-1).astype(np.float32)
                pred_va = X_va @ W_cal.T + b_cal[None, :]
                ev = eval_scores(pred_va, Y_va, bias)
                if ev["ov8"] > best_ov:
                    best_ov, best_lam, best_W, best_b = ev["ov8"], lam, W_cal, b_cal

    return best_W, best_b, best_lam, best_ov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True, help="Input MYAD v1 dump path")
    ap.add_argument("--out", required=True, help="Output MYAP v1 binary path")
    ap.add_argument("--depths", type=int, default=2, choices=[1, 2, 3, 4], help="Number of lookahead depths (default 2)")
    ap.add_argument("--type", choices=["q8_0", "bf16"], default="q8_0", help="Weight storage type in MYAP")
    ap.add_argument("--val-frac", type=float, default=0.2, help="Held-out token fraction (tail split)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    data = read_myad(args.dump)
    l0, l1, E, NE = data["l0"], data["l1"], data["n_embd"], data["n_expert"]
    print(f"Loaded MYAD: layers [{l0}, {l1}), n_embd={E}, n_expert={NE}, records={data['n_rec']}", flush=True)

    use_torch = False
    try:
        import torch
        use_torch = torch.cuda.is_available()
    except ImportError:
        pass
    print(f"Solver backend: {'PyTorch CUDA' if use_torch else 'NumPy CPU'}", flush=True)

    lambdas = [1.0, 10.0, 50.0, 200.0, 1000.0, 5000.0]
    gtype = GGML_TYPE_Q8_0 if args.type == "q8_0" else GGML_TYPE_BF16

    entries = {}
    for d in range(args.depths):
        raw_ovs, cal_ovs = [], []
        raw_rprec = np.zeros(8)
        cal_rprec = np.zeros(8)
        cal_mhits = np.zeros(6, dtype=np.int64)
        cal_mcnt = np.zeros(6, dtype=np.int64)
        n_lay = 0
        for il in range(l0, l1):
            la = il + 1 + d
            if not data["is_moe"].get(il) or not data["is_moe"].get(la):
                continue
            if la not in data["router_w"]:
                continue
            common_toks = sorted(set(data["x_by_il"][il].keys()) & set(data["y_by_il"][la].keys()))
            if len(common_toks) < 64:
                continue
            n_val = max(16, int(len(common_toks) * args.val_frac))
            tr_toks = common_toks[:-n_val]
            va_toks = common_toks[-n_val:]
            X_tr = np.stack([data["x_by_il"][il][t] for t in tr_toks]).astype(np.float32)
            Y_tr = np.stack([data["y_by_il"][la][t] for t in tr_toks]).astype(np.float32)
            X_va = np.stack([data["x_by_il"][il][t] for t in va_toks]).astype(np.float32)
            Y_va = np.stack([data["y_by_il"][la][t] for t in va_toks]).astype(np.float32)
            W_raw = data["router_w"][la]
            bias = data["router_bias"][la]

            raw_va = X_va @ W_raw.T
            ev_raw = eval_scores(raw_va, Y_va, bias)

            R_tr = Y_tr - X_tr @ W_raw.T
            W_cal, b_cal, best_lam, _ = solve_residual_ridge(X_tr, R_tr, X_va, Y_va, W_raw, bias, lambdas, use_torch)

            # Score quantized W_cal to match runtime numerics.
            wb = quant_q8_0(W_cal) if gtype == GGML_TYPE_Q8_0 else quant_bf16(W_cal)
            W_q = dequant_router_w(wb, gtype, E, NE)
            cal_va = X_va @ W_q.T + b_cal[None, :]
            ev_cal = eval_scores(cal_va, Y_va, bias)

            if ev_cal["ov8"] > ev_raw["ov8"] + 0.02:
                entries[(il, d)] = (wb, b_cal.astype(np.float32).tobytes())
                cal_ovs.append(ev_cal["ov8"])
                cal_rprec += ev_cal["rank_prec"]
                cal_mhits += ev_cal["m_hits"]
                cal_mcnt += ev_cal["m_cnt"]
            else:
                cal_ovs.append(ev_raw["ov8"])
                cal_rprec += ev_raw["rank_prec"]
                cal_mhits += ev_raw["m_hits"]
                cal_mcnt += ev_raw["m_cnt"]

            raw_ovs.append(ev_raw["ov8"])
            raw_rprec += ev_raw["rank_prec"]
            n_lay += 1

        if n_lay > 0:
            kept = sum(1 for (il, dd) in entries if dd == d)
            print(f"\n=== Depth d={d+1} (L+{d+1}): {n_lay} layers ({kept} calibrated kept) ===", flush=True)
            print(f"  Held-out top-8 overlap: RAW={np.mean(raw_ovs):.3f}/8 -> CAL={np.mean(cal_ovs):.3f}/8 "
                  f"(+{np.mean(cal_ovs) - np.mean(raw_ovs):.3f})", flush=True)
            print("  Per-rank precision RAW:", " ".join(f"r{i}:{raw_rprec[i]/n_lay*100:.1f}%" for i in range(8)), flush=True)
            print("  Per-rank precision CAL:", " ".join(f"r{i}:{cal_rprec[i]/n_lay*100:.1f}%" for i in range(8)), flush=True)
            bins = [0.005, 0.010, 0.015, 0.020, 0.030, 0.050]
            print("  Margin prec CAL:       ", " ".join(
                f">={bins[i]:.3f}:{(cal_mhits[i]/cal_mcnt[i]*100.0):.1f}%({cal_mcnt[i]})" if cal_mcnt[i] > 0 else f">={bins[i]:.3f}:n/a"
                for i in range(len(bins))), flush=True)

    n_total_layers = l1
    with open(args.out, "wb") as f:
        f.write(struct.pack("<4sIIIIIII", b"MYAP", 1, n_total_layers, args.depths, E, NE, gtype, 0))
        payloads = []
        for il in range(n_total_layers):
            for d in range(args.depths):
                if (il, d) in entries:
                    wb, bb = entries[(il, d)]
                    f.write(struct.pack("<BBBBII", 1, 0, 0, 0, len(wb), len(bb)))
                    payloads.append((wb, bb))
                else:
                    f.write(struct.pack("<BBBBII", 0, 0, 0, 0, 0, 0))
        for wb, bb in payloads:
            f.write(wb)
            f.write(bb)

    sz_mb = os.path.getsize(args.out) / (1024 * 1024)
    print(f"\nWrote {args.out} ({sz_mb:.2f} MB, {len(entries)} calibrated matrices) in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
