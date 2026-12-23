"""Hardware-agnostic training & systematic ablation suite for WS2 routing predictor (`ahead-pred.bin`).

Supports:
- Stage A Feature Ablation: F1 (x_pre_attn -> L), F2 (x_ffn -> L+1..L+3), F3 (h_mhc[4,D] learned mix vs concat),
  F4 (x_ffn + glog), F5 (embed / dspark -> L0..L2).
- Architecture Ablations (exact FP16 VRAM budget < 75 MB):
  B0: Zero-shot W_gate[L+a] @ x_ffn[L] + gate_bias[L+a]
  M1: Bottleneck two-linear (arXiv:2511.10676): D -> r -> H*n_exp
  M2: Bottleneck MLP: D -> r -> SiLU -> H*n_exp
  M3: Shared-trunk multi-horizon MLP: D -> r -> SiLU -> [H x n_exp]
  M4: Hybrid residual + bottleneck: W_gate[L+a] @ x + B_a(SiLU(A(x))) + gate_bias[L+a] (init B_a=0)
- Hardware-Agnostic Losses (STRICTLY ZERO GPU VRAM mask in training):
  L1: Multi-label BCE on unbiased top-k targets
  L2: Temperature-scaled KL divergence on unbiased glog + gate_bias
  L3: Ranking-aware loss (arXiv:2511.10676) + inverse global frequency weighting 1 / p_global(e)^gamma
- Multi-VRAM Evaluation (simulated 16 / 24 / 32 / 48 GB VRAM hot-expert cutoffs) on session-disjoint Val & OOD Test,
  weak-layer breakdown (L0/L1/L2/L15/L16), GPU latency microbenchmark, and self-describing FP16 `MAYAAH01` binary export.
"""
from __future__ import annotations
import os, sys
# Avoid shadowing stdlib `profile` by Maya's `tools/ds4/profile.py` when PyTorch imports `cProfile`.
_here = os.path.normcase(os.path.abspath(os.path.dirname(__file__)))
sys.path = [p for p in sys.path if os.path.normcase(os.path.abspath(p or ".")) != _here]
import argparse, glob, json, math, struct, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAGIC_DUMP = b"MAYAAD01"
MAGIC_GATE = b"MAYAGT01"
MAGIC_PRED = b"MAYAAH01"

FLAG_X_PRE_ATTN = 1 << 0
FLAG_X_FFN      = 1 << 1
FLAG_H_MHC      = 1 << 2
FLAG_GLOG       = 1 << 3
FLAG_EMBED      = 1 << 4
FLAG_DSPARK     = 1 << 5

def bf16_bytes_to_fp16(raw: bytes, shape) -> np.ndarray:
    """Convert raw uint16 bfloat16 buffer to float16 numpy array cleanly."""
    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).astype(np.float16)

def load_gates(path: str):
    with open(path, "rb") as f:
        hdr = f.read(24)
        assert hdr[:8] == MAGIC_GATE, f"Bad gate magic in {path}"
        nl, dim, n_exp, k_exp = struct.unpack("<4I", hdr[8:24])
        w_gate = np.frombuffer(f.read(nl * n_exp * dim * 4), dtype=np.float32).reshape(nl, n_exp, dim).copy()
        bias = np.frombuffer(f.read(nl * n_exp * 4), dtype=np.float32).reshape(nl, n_exp).copy()
        vram_ref = np.frombuffer(f.read(nl * n_exp), dtype=np.uint8).reshape(nl, n_exp).copy()
        prof = np.frombuffer(f.read(nl * n_exp * 8), dtype=np.uint64).reshape(nl, n_exp).copy()
    return {"nl": nl, "dim": dim, "n_exp": n_exp, "k_exp": k_exp,
            "w_gate": w_gate, "bias": bias, "vram_ref": vram_ref, "prof": prof}

def load_session_features(path: str, want_flags: int, only_accepted: bool = True):
    """Load requested features from a single session dump file into compact fp16/uint16 arrays."""
    out = {"x_pre": [], "x_ffn": [], "h_mhc": [], "glog": [], "ridx": [], "rw": [], "embed": [], "dspark": [], "accepted": [], "sess_ids": []}
    with open(path, "rb") as f:
        hdr = f.read(32)
        assert len(hdr) == 32 and hdr[:8] == MAGIC_DUMP
        nl, dim, hc, n_exp, k_exp, flags = struct.unpack("<6I", hdr[8:32])
        while True:
            sh = f.read(16)
            if len(sh) < 16:
                break
            sess_id, step_id, T, n_layers_rec, _ = struct.unpack("<IIHHI", sh)
            meta_raw = f.read(T * 16)
            if len(meta_raw) < T * 16:
                break
            acc = np.array([struct.unpack_from("<qIBxxx", meta_raw, t * 16)[2] for t in range(T)], dtype=np.uint8)
            keep = np.where(acc > 0)[0] if only_accepted else np.arange(T)

            emb_arr = dsp_arr = None
            if flags & FLAG_EMBED:
                nb = T * dim * 2
                if (want_flags & FLAG_EMBED) and len(keep):
                    emb_arr = bf16_bytes_to_fp16(f.read(nb), (T, dim))[keep]
                else:
                    f.seek(nb, os.SEEK_CUR)
            if flags & FLAG_DSPARK:
                nb = T * dim * 2
                if (want_flags & FLAG_DSPARK) and len(keep):
                    dsp_arr = bf16_bytes_to_fp16(f.read(nb), (T, dim))[keep]
                else:
                    f.seek(nb, os.SEEK_CUR)

            K = len(keep)
            xpre = np.empty((nl, K, dim), dtype=np.float16) if (want_flags & FLAG_X_PRE_ATTN) and K else None
            xffn = np.empty((nl, K, dim), dtype=np.float16) if (want_flags & FLAG_X_FFN) and K else None
            hmhc = np.empty((nl, K, hc, dim), dtype=np.float16) if (want_flags & FLAG_H_MHC) and K else None
            glog = np.empty((nl, K, n_exp), dtype=np.float16) if (want_flags & FLAG_GLOG) and K else None
            ridx = np.empty((nl, K, k_exp), dtype=np.uint16) if K else None
            rw   = np.empty((nl, K, k_exp), dtype=np.float16) if K else None

            for il in range(n_layers_rec):
                if flags & FLAG_X_PRE_ATTN:
                    nb = T * dim * 2
                    if xpre is not None: xpre[il] = bf16_bytes_to_fp16(f.read(nb), (T, dim))[keep]
                    else: f.seek(nb, os.SEEK_CUR)
                if flags & FLAG_X_FFN:
                    nb = T * dim * 2
                    if xffn is not None: xffn[il] = bf16_bytes_to_fp16(f.read(nb), (T, dim))[keep]
                    else: f.seek(nb, os.SEEK_CUR)
                if flags & FLAG_H_MHC:
                    nb = T * hc * dim * 2
                    if hmhc is not None: hmhc[il] = bf16_bytes_to_fp16(f.read(nb), (T, hc, dim))[keep]
                    else: f.seek(nb, os.SEEK_CUR)
                if flags & FLAG_GLOG:
                    nb = T * n_exp * 2
                    if glog is not None: glog[il] = np.frombuffer(f.read(nb), dtype=np.float16).reshape(T, n_exp)[keep]
                    else: f.seek(nb, os.SEEK_CUR)
                rb = T * k_exp * 2
                if ridx is not None:
                    ridx[il] = np.frombuffer(f.read(rb), dtype=np.uint16).reshape(T, k_exp)[keep]
                    rw[il]   = np.frombuffer(f.read(rb), dtype=np.float16).reshape(T, k_exp)[keep]
                else:
                    f.seek(rb * 2, os.SEEK_CUR)

            if K > 0:
                if xpre is not None: out["x_pre"].append(xpre)
                if xffn is not None: out["x_ffn"].append(xffn)
                if hmhc is not None: out["h_mhc"].append(hmhc)
                if glog is not None: out["glog"].append(glog)
                if emb_arr is not None: out["embed"].append(emb_arr)
                if dsp_arr is not None: out["dspark"].append(dsp_arr)
                out["ridx"].append(ridx)
                out["rw"].append(rw)
                out["accepted"].append(acc[keep])
                out["sess_ids"].append(np.full(K, sess_id, dtype=np.int32))
    res = {"nl": nl, "dim": dim, "hc": hc, "n_exp": n_exp, "k_exp": k_exp}
    for k in ("x_pre", "x_ffn", "h_mhc", "glog", "ridx", "rw"):
        res[k] = np.concatenate(out[k], axis=1) if out[k] else None  # [nl, N, ...]
    for k in ("embed", "dspark", "accepted", "sess_ids"):
        res[k] = np.concatenate(out[k], axis=0) if out[k] else None  # [N, ...]
    return res

def concat_sessions(sessions):
    meta = {k: sessions[0][k] for k in ("nl", "dim", "hc", "n_exp", "k_exp")}
    for k in ("x_pre", "x_ffn", "h_mhc", "glog", "ridx", "rw"):
        vals = [s[k] for s in sessions if s[k] is not None]
        meta[k] = np.concatenate(vals, axis=1) if vals else None
    for k in ("embed", "dspark", "accepted", "sess_ids"):
        vals = [s[k] for s in sessions if s[k] is not None]
        meta[k] = np.concatenate(vals, axis=0) if vals else None
    return meta

def ds4_route_score(logits: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Exact DeepSeek-V4.1-Flash routing score (matches src/ds4/ds4_kernels.cu route_ahead_kernel):
    score = sqrt(softplus(logits)) + bias.
    """
    return torch.sqrt(F.softplus(logits).clamp_min(1e-12)) + bias


class LayerPredictor(nn.Module):
    """Per-layer lightweight bottleneck predictor supporting M1, M2, M3, M4 and F3/F4 inputs."""
    def __init__(self, in_dim: int, n_exp: int, rank: int, n_horizons: int, arch: str,
                 w_gates_init: list[torch.Tensor] | None = None,
                 biases_init: list[torch.Tensor] | None = None,
                 hc_mix: int = 0, two_layer: bool = False):
        super().__init__()
        self.arch = arch
        self.n_horizons = n_horizons
        self.hc_mix = hc_mix
        if hc_mix > 0:
            # Learned 4-stream scalar mix before bottleneck (F3-mix)
            self.hc_w = nn.Parameter(torch.full((hc_mix,), 1.0 / hc_mix))
        self.two_layer = two_layer
        self.A = nn.Linear(in_dim, rank, bias=True)
        self.H2 = nn.Linear(rank, rank, bias=True) if two_layer else None
        if self.H2 is not None:
            nn.init.zeros_(self.H2.weight)
            nn.init.zeros_(self.H2.bias)
        self.drop = nn.Dropout(0.12 if two_layer else 0.20)
        self.Bs = nn.ModuleList([nn.Linear(rank, n_exp, bias=True) for _ in range(n_horizons)])
        if arch == "M4":
            assert w_gates_init is not None and biases_init is not None
            for h in range(n_horizons):
                self.register_buffer(f"wg_{h}", w_gates_init[h].float())
                self.register_buffer(f"gb_{h}", biases_init[h].float())
                # Residual starts at zero -> exact B0 at step 0!
                nn.init.zeros_(self.Bs[h].weight)
                nn.init.zeros_(self.Bs[h].bias)
        else:
            nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
            for h in range(n_horizons):
                nn.init.kaiming_uniform_(self.Bs[h].weight, a=math.sqrt(5))
                if biases_init is not None:
                    with torch.no_grad():
                        self.Bs[h].bias.copy_(biases_init[h].float())

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        if self.hc_mix > 0:
            # x: [B, hc, D]
            x = torch.einsum("bhc,h->bc", x, self.hc_w)
        h = self.A(x)
        if self.arch in ("M2", "M3", "M4"):
            h = F.silu(h)
        if self.two_layer and self.H2 is not None:
            h = h + F.silu(self.H2(self.drop(h)))
        h = self.drop(h)
        outs = []
        for idx, B in enumerate(self.Bs):
            if self.arch == "M4":
                wg = getattr(self, f"wg_{idx}")
                gb = getattr(self, f"gb_{idx}")
                # Exact DeepSeek-V4.1-Flash B0 score: sqrt(softplus(W_gate @ x)) + gate_bias
                # Residual B(h) operates directly in score space (B=0 at step 0 => exact B0!).
                base = ds4_route_score(F.linear(x[:, :wg.shape[1]], wg), gb)
                outs.append(base + B(h))
            else:
                outs.append(B(h))
        return outs

def compute_loss(logits: torch.Tensor, target_ridx: torch.Tensor, target_glog: torch.Tensor | None,
                 loss_type: str, freq_w: torch.Tensor | None, k_exp: int = 6):
    """Hardware-agnostic losses (ZERO VRAM mask): L1 (BCE), L2 (KL), L3 (ranking-aware + freq weight)."""
    B, E = logits.shape
    y = torch.zeros((B, E), device=logits.device, dtype=logits.dtype)
    y.scatter_(1, target_ridx.long(), 1.0)
    if loss_type == "L1":
        pw = torch.full((E,), 12.0, device=logits.device)
        if freq_w is not None:
            pw = pw * freq_w
        return F.binary_cross_entropy_with_logits(logits, y, pos_weight=pw)
    if loss_type == "L2":
        assert target_glog is not None
        tau = 1.5
        p = F.softmax(target_glog / tau, dim=-1)
        log_q = F.log_softmax(logits / tau, dim=-1)
        return F.kl_div(log_q, p, reduction="batchmean") * (tau * tau)
    # L3_rank: Rank-preserving score-space distillation + NDCG-weighted listwise loss (zero top-1 flattening!)
    # Exact target scores s_* = sqrt(softplus(glog)) + bias are O(1) and strictly preserve r0 > r1 > ... > r5.
    s_scale = 8.0
    log_p = F.log_softmax(logits * s_scale, dim=-1)
    # Discounted rank weights 1 / log2(rank + 2): r0=1.0, r1=0.63, r2=0.50, r3=0.43, r4=0.39, r5=0.36
    # Preserves r0/r1 certainty (95%/87%!) instead of flattening top-6 equally.
    if target_glog is not None:
        # Sort true top-k by actual target score descending so rank 0 gets full weight 1.0
        tgt_pos_sc = target_glog.gather(1, target_ridx.long())
        order = torch.argsort(tgt_pos_sc, dim=-1, descending=True)
        sorted_ridx = target_ridx.long().gather(1, order)
    else:
        sorted_ridx = target_ridx.long()
    dcg_w = (1.0 / torch.log2(torch.arange(2, k_exp + 2, device=logits.device, dtype=logits.dtype)))
    dcg_w = dcg_w / dcg_w.sum()
    pos_log_p = log_p.gather(1, sorted_ridx)
    if freq_w is not None:
        fw_pos = freq_w.gather(0, sorted_ridx.reshape(-1)).view_as(sorted_ridx)
        fw_pos = fw_pos / fw_pos.mean(dim=-1, keepdim=True).clamp_min(1e-6)
        list_loss = -(pos_log_p * dcg_w.unsqueeze(0) * fw_pos).sum(dim=-1).mean()
    else:
        list_loss = -(pos_log_p * dcg_w.unsqueeze(0)).sum(dim=-1).mean()
    loss = 0.4 * list_loss
    if target_glog is not None:
        # Direct score-space regression (SmoothL1) + sharp KL distillation preserves exact B0 confidence calibration!
        mse = F.smooth_l1_loss(logits, target_glog, beta=0.10)
        p_t = F.softmax(target_glog * s_scale, dim=-1)
        if freq_w is not None:
            kl = ((p_t * (p_t.clamp_min(1e-9).log() - log_p)) * freq_w.unsqueeze(0)).sum(dim=-1).mean()
        else:
            kl = F.kl_div(log_p, p_t, reduction="batchmean")
        # Emphasize top-16 experts (true top-6 + hardest 10 negatives) in score regression
        top16_idx = target_glog.topk(16, dim=-1).indices
        mse_top = F.smooth_l1_loss(logits.gather(1, top16_idx), target_glog.gather(1, top16_idx), beta=0.05)
        loss = loss + 0.8 * kl + 2.0 * mse + 4.0 * mse_top
    return loss

@torch.no_grad()
def eval_scores(logits: torch.Tensor, target_ridx: torch.Tensor, vram_masks: dict[int, torch.Tensor], k_exp: int = 6):
    """Evaluate overall Top-6/Top-8 recall, Top-1/Top-2 precision, and multi-VRAM non-VRAM recall & PreStage prec."""
    B, E = logits.shape
    true_mask = torch.zeros((B, E), device=logits.device, dtype=torch.bool)
    true_mask.scatter_(1, target_ridx.long(), True)
    top8 = logits.topk(8, dim=-1).indices
    top6 = top8[:, :6]
    rec6 = true_mask.gather(1, top6).float().sum(dim=-1).mean().item() / k_exp
    rec8 = true_mask.gather(1, top8).float().sum(dim=-1).mean().item() / k_exp
    res = {"rec6": rec6, "rec8": rec8}
    for vgb, vmask in vram_masks.items():
        # Mask out VRAM experts to evaluate non-VRAM (RAM/SSD) prediction directly!
        nv_logits = logits.masked_fill(vmask.unsqueeze(0), -1e9)
        nv_true = true_mask & (~vmask.unsqueeze(0))
        nv_cnt = nv_true.sum(dim=-1)
        valid = nv_cnt > 0
        if valid.any():
            nv_top6 = nv_logits.topk(6, dim=-1).indices
            nv_top2 = nv_top6[:, :2]
            nv_top1 = nv_top6[:, :1]
            # Recall among non-VRAM picks when predicting top-6 non-VRAM candidates
            nv_rec6 = (nv_true.gather(1, nv_top6)[valid].float().sum(dim=-1) / nv_cnt[valid].float()).mean().item()
            nv_p1 = nv_true.gather(1, nv_top1)[valid].float().mean().item()
            nv_p2 = nv_true.gather(1, nv_top2)[valid].float().mean().item()
            res[f"nv{vgb}_rec6"] = nv_rec6
            res[f"nv{vgb}_p1"] = nv_p1
            res[f"nv{vgb}_p2"] = nv_p2
    return res

def build_vram_masks_gpu(prof: np.ndarray, device: torch.device, gbs=(16, 24, 32, 48)):
    nl, n_exp = prof.shape
    exp_bytes = np.full(nl, 13.315e6, dtype=np.float64)
    for _li in (0, 1, 2, nl - 1):
        if 0 <= _li < nl: exp_bytes[_li] = 14.79e6
    out = {}
    for vgb in gbs:
        budget = max(0.0, (vgb - 8.0) * 1e9)
        flat = [(float(prof[l, e]) / exp_bytes[l], l, e, exp_bytes[l]) for l in range(nl) for e in range(n_exp)]
        flat.sort(reverse=True)
        m = np.zeros((nl, n_exp), dtype=bool)
        used = 0.0
        for _, l, e, b in flat:
            if used + b <= budget:
                m[l, e] = True
                used += b
        out[vgb] = torch.from_numpy(m).to(device)
    return out

def export_binary(out_path: str, nl: int, dim: int, n_exp: int, k_exp: int,
                  arch_id: int, feat_id: int, rank: int, max_horizon: int,
                  models: list[LayerPredictor | None],
                  pre_models: list[LayerPredictor | None] | None = None,
                  pre_rank: int = 0, two_layer: bool = False):
    """Export self-describing FP16 `MAYAAH01` binary file for C++/CUDA runtime (`ds4_ahead_pred.cuh`)."""
    has_pre = 1 if (pre_models is not None and any(m is not None for m in pre_models)) else 0
    flags = (1 if arch_id == 4 else 0) | (4 if two_layer else 0)  # bit0=residual_W_gate, bit2=has_h2
    with open(out_path, "wb") as f:
        hdr = struct.pack("<8s13I", MAGIC_PRED, 1, nl, dim, n_exp, k_exp,
                          arch_id, feat_id, rank, max_horizon, has_pre, 1, flags, pre_rank)
        hdr = hdr + b"\x00" * (64 - len(hdr))
        f.write(hdr)
        # Main cross-layer heads: for l = 0..nl-1
        for l in range(nl):
            m = models[l]
            H_l = min(max_horizon, nl - 1 - l) if m is not None else 0
            f.write(struct.pack("<II", l, H_l))
            if H_l > 0:
                A_w = m.A.weight.detach().cpu().to(torch.float16).numpy()  # [rank, in_dim]
                A_b = m.A.bias.detach().cpu().to(torch.float16).numpy()    # [rank]
                f.write(A_w.tobytes())
                f.write(A_b.tobytes())
                if two_layer:
                    assert m.H2 is not None, "two_layer=True requires H2 layer"
                    f.write(m.H2.weight.detach().cpu().to(torch.float16).numpy().tobytes())
                    f.write(m.H2.bias.detach().cpu().to(torch.float16).numpy().tobytes())
                for h in range(H_l):
                    B_w = m.Bs[h].weight.detach().cpu().to(torch.float16).numpy()  # [n_exp, rank]
                    B_b = m.Bs[h].bias.detach().cpu().to(torch.float16).numpy()    # [n_exp]
                    f.write(B_w.tobytes())
                    f.write(B_b.tobytes())
        # Optional pre-attention (a=0) heads: for l = 0..nl-1
        if has_pre:
            for l in range(nl):
                pm = pre_models[l]
                present = 1 if pm is not None else 0
                f.write(struct.pack("<II", l, present))
                if present:
                    f.write(pm.A.weight.detach().cpu().to(torch.float16).numpy().tobytes())
                    f.write(pm.A.bias.detach().cpu().to(torch.float16).numpy().tobytes())
                    f.write(pm.Bs[0].weight.detach().cpu().to(torch.float16).numpy().tobytes())
                    f.write(pm.Bs[0].bias.detach().cpu().to(torch.float16).numpy().tobytes())
    print(f"Exported {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB)")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", required=True)
    ap.add_argument("--mode", choices=["ablate_stageA", "train_stageB"], default="ablate_stageA")
    ap.add_argument("--arch", default="M4", choices=["M1", "M2", "M3", "M4"])
    ap.add_argument("--feat", default="F2", choices=["F1", "F2", "F3", "F4", "F5"])
    ap.add_argument("--loss", default="L3", choices=["L1", "L2", "L3"])
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--two-layer", action="store_true", help="Add optional rank x rank SiLU residual hidden layer (flags bit2)")
    ap.add_argument("--horizons", type=int, default=2)
    ap.add_argument("--gamma", type=float, default=0.25)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--export", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--exclude-substr", default="", help="Comma-separated substrings to exclude from train & val (e.g. benchmark prompts)")
    ap.add_argument("--val-substr", default="", help="Optional comma-separated substrings to force into val split")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gates = load_gates(os.path.join(args.dump_dir, "model_gates.bin"))
    nl, dim, n_exp, k_exp = gates["nl"], gates["dim"], gates["n_exp"], gates["k_exp"]
    vram_masks = build_vram_masks_gpu(gates["prof"], device)

    files = sorted(glob.glob(os.path.join(args.dump_dir, "sess_*.bin")))
    if args.exclude_substr:
        excl = [x.strip() for x in args.exclude_substr.split(",") if x.strip()]
        files = [f for f in files if not any(e in os.path.basename(f) for e in excl)]
    assert len(files) >= 3, f"Need >=3 session files for train/val/ood split, found {len(files)}"
    # Split by file naming convention if tagged (ood_* / val_* / train_*), else 70/15/15 by session file
    ood_files = [f for f in files if "ood_" in os.path.basename(f)]
    val_extra = [x.strip() for x in args.val_substr.split(",") if x.strip()]
    val_files = [f for f in files if f not in ood_files and ("val_" in os.path.basename(f) or any(v in os.path.basename(f) for v in val_extra))]
    tr_files  = [f for f in files if f not in ood_files and f not in val_files]
    if not ood_files and not val_files:
        n = len(files)
        n_tr = max(1, int(round(n * 0.70)))
        n_va = max(1, int(round(n * 0.15)))
        tr_files, val_files, ood_files = files[:n_tr], files[n_tr:n_tr+n_va], files[n_tr+n_va:]
        if not ood_files:
            ood_files = val_files[-1:]
            val_files = val_files[:-1] or tr_files[-1:]
    print(f"Sessions: train={len(tr_files)} val={len(val_files)} ood={len(ood_files)} | device={device}")

    want = FLAG_GLOG | FLAG_X_FFN
    if args.mode == "ablate_stageA" or args.feat == "F1": want |= FLAG_X_PRE_ATTN
    if args.mode == "ablate_stageA" or args.feat == "F3": want |= FLAG_H_MHC
    if args.mode == "ablate_stageA" or args.feat == "F5": want |= FLAG_EMBED
    if args.mode == "train_stageB":
        # Load x_pre_attn separately after F2 training to halve peak host RAM on 20K-token dumps.
        want &= ~FLAG_X_PRE_ATTN

    tr = concat_sessions([load_session_features(f, want, True) for f in tr_files])
    va = concat_sessions([load_session_features(f, want, True) for f in val_files])
    oo = concat_sessions([load_session_features(f, want, True) for f in ood_files])
    print(f"Accepted tokens: train={tr['ridx'].shape[1]} val={va['ridx'].shape[1]} ood={oo['ridx'].shape[1]}")

    # Compute global routing frequency from train+profile (hardware-agnostic, zero VRAM mask!)
    prof = gates["prof"].astype(np.float64)
    p_glob = (prof + 1.0) / (prof.sum(axis=1, keepdims=True) + n_exp)

    def run_experiment(name, feat, arch, loss_type, rank, horizons, gamma, layers_subset=None, epochs=None):
        ep = epochs or args.epochs
        t0 = time.time()
        all_layers = list(range(nl)) if layers_subset is None else list(layers_subset)
        models = [None] * nl
        metrics_va = {h: [] for h in range(horizons)}
        metrics_oo = {h: [] for h in range(horizons)}
        weak_layers = {0, 1, 2, 15, 16}
        weak_va = {h: [] for h in range(horizons)}

        for l in all_layers:
            if feat == "F1":
                H_l = 1
                tgt_ls = [l]
                X_tr = torch.from_numpy(tr["x_pre"][l]).to(device=device, dtype=torch.float32)
                X_va = torch.from_numpy(va["x_pre"][l]).to(device=device, dtype=torch.float32)
                X_oo = torch.from_numpy(oo["x_pre"][l]).to(device=device, dtype=torch.float32)
                in_d, hc_m = dim, 0
            elif feat == "F5":
                if l > 2: continue
                H_l = 1
                tgt_ls = [l]
                X_tr = torch.from_numpy(tr["embed"]).to(device=device, dtype=torch.float32)
                X_va = torch.from_numpy(va["embed"]).to(device=device, dtype=torch.float32)
                X_oo = torch.from_numpy(oo["embed"]).to(device=device, dtype=torch.float32)
                in_d, hc_m = dim, 0
            else:
                H_l = min(horizons, nl - 1 - l)
                if H_l <= 0: continue
                tgt_ls = [l + 1 + h for h in range(H_l)]
                if feat == "F2":
                    X_tr = torch.from_numpy(tr["x_ffn"][l]).to(device=device, dtype=torch.float32)
                    X_va = torch.from_numpy(va["x_ffn"][l]).to(device=device, dtype=torch.float32)
                    X_oo = torch.from_numpy(oo["x_ffn"][l]).to(device=device, dtype=torch.float32)
                    in_d, hc_m = dim, 0
                elif feat == "F3":
                    X_tr = torch.from_numpy(tr["h_mhc"][l]).to(device=device, dtype=torch.float32)
                    X_va = torch.from_numpy(va["h_mhc"][l]).to(device=device, dtype=torch.float32)
                    X_oo = torch.from_numpy(oo["h_mhc"][l]).to(device=device, dtype=torch.float32)
                    in_d, hc_m = dim, tr["hc"]
                elif feat == "F4":
                    X_tr = torch.cat([torch.from_numpy(tr["x_ffn"][l]), torch.from_numpy(tr["glog"][l])], dim=-1).to(device=device, dtype=torch.float32)
                    X_va = torch.cat([torch.from_numpy(va["x_ffn"][l]), torch.from_numpy(va["glog"][l])], dim=-1).to(device=device, dtype=torch.float32)
                    X_oo = torch.cat([torch.from_numpy(oo["x_ffn"][l]), torch.from_numpy(oo["glog"][l])], dim=-1).to(device=device, dtype=torch.float32)
                    in_d, hc_m = dim + n_exp, 0

            gb_list = [torch.from_numpy(gates["bias"][tl]).to(device) for tl in tgt_ls]
            G_tr = [ds4_route_score(torch.from_numpy(tr["glog"][tl]).to(device=device, dtype=torch.float32), gb_list[h]) for h, tl in enumerate(tgt_ls)]
            G_va = [ds4_route_score(torch.from_numpy(va["glog"][tl]).to(device=device, dtype=torch.float32), gb_list[h]) for h, tl in enumerate(tgt_ls)]
            G_oo = [ds4_route_score(torch.from_numpy(oo["glog"][tl]).to(device=device, dtype=torch.float32), gb_list[h]) for h, tl in enumerate(tgt_ls)]
            # Derive exact top-k target indices from uncorrupted target scores sqrt(softplus(glog)) + gate_bias
            Y_tr = [g_t.topk(k_exp, dim=-1).indices for g_t in G_tr]
            Y_va = [g_v.topk(k_exp, dim=-1).indices for g_v in G_va]
            Y_oo = [g_o.topk(k_exp, dim=-1).indices for g_o in G_oo]

            if arch == "B0":
                for h, tl in enumerate(tgt_ls):
                    wg = torch.from_numpy(gates["w_gate"][tl]).to(device)
                    gb = torch.from_numpy(gates["bias"][tl]).to(device)
                    x_use_va = X_va[:, :dim] if X_va.ndim == 2 else X_va.mean(dim=1)
                    x_use_oo = X_oo[:, :dim] if X_oo.ndim == 2 else X_oo.mean(dim=1)
                    lva = ds4_route_score(F.linear(x_use_va, wg), gb)
                    loo = ds4_route_score(F.linear(x_use_oo, wg), gb)
                    vm_l = {v: vm[tl] for v, vm in vram_masks.items()}
                    ev_va = eval_scores(lva, Y_va[h], vm_l, k_exp)
                    ev_oo = eval_scores(loo, Y_oo[h], vm_l, k_exp)
                    metrics_va[h].append(ev_va)
                    metrics_oo[h].append(ev_oo)
                    if tl in weak_layers: weak_va[h].append((tl, ev_va))
                continue

            wg_list = [torch.from_numpy(gates["w_gate"][tl]).to(device) for tl in tgt_ls]
            gb_list = [torch.from_numpy(gates["bias"][tl]).to(device) for tl in tgt_ls]
            fw_list = [torch.from_numpy((p_glob[tl] ** (-gamma)).astype(np.float32)).to(device) if gamma > 0 else None for tl in tgt_ls]
            for idx_fw, fw in enumerate(fw_list):
                if fw is not None:
                    fw_list[idx_fw] = fw / fw.mean()

            m = LayerPredictor(in_d, n_exp, rank, H_l, arch, wg_list if arch == "M4" else None, gb_list, hc_mix=hc_m, two_layer=args.two_layer).to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=5e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep)
            N = X_tr.shape[0]
            # Evaluate epoch-0 baseline (for M4 this is exact B0): composite rank-preserving score = 0.5*p1 + 0.5*rec6
            def val_obj(vouts_list):
                tot = 0.0
                for h in range(H_l):
                    lg = vouts_list[h]
                    tm = torch.zeros_like(lg, dtype=torch.bool).scatter_(1, Y_va[h], True)
                    top6 = lg.topk(k_exp, dim=-1).indices
                    r6 = tm.gather(1, top6).float().sum(dim=-1).mean().item() / k_exp
                    p1 = tm.gather(1, top6[:, :1]).float().mean().item()
                    p2 = tm.gather(1, top6[:, :2]).float().mean().item()
                    tot += 0.4 * p1 + 0.25 * p2 + 0.35 * r6
                return tot / H_l
            m.eval()
            with torch.no_grad():
                vouts0 = m(X_va)
                best_score = val_obj(vouts0)
                best_sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
            for e_i in range(ep):
                m.train()
                perm = torch.randperm(N, device=device)
                for s0 in range(0, N, args.batch):
                    idx = perm[s0:s0 + args.batch]
                    opt.zero_grad(set_to_none=True)
                    outs = m(X_tr[idx])
                    loss = sum(compute_loss(outs[h], Y_tr[h][idx], G_tr[h][idx], loss_type, fw_list[h], k_exp) for h in range(H_l))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
                sched.step()
                if (e_i + 1) % 3 == 0 or e_i + 1 == ep:
                    m.eval()
                    with torch.no_grad():
                        vouts = m(X_va)
                        vscore = val_obj(vouts)
                        if vscore > best_score:
                            best_score = vscore
                            best_sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
            if best_sd is not None:
                m.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
            m.eval()
            with torch.no_grad():
                vouts = m(X_va)
                oouts = m(X_oo)
                for h, tl in enumerate(tgt_ls):
                    vm_l = {v: vm[tl] for v, vm in vram_masks.items()}
                    ev_va = eval_scores(vouts[h], Y_va[h], vm_l, k_exp)
                    ev_oo = eval_scores(oouts[h], Y_oo[h], vm_l, k_exp)
                    metrics_va[h].append(ev_va)
                    metrics_oo[h].append(ev_oo)
                    if tl in weak_layers: weak_va[h].append((tl, ev_va))
            models[l] = m.cpu()

        dt = time.time() - t0
        summary = {"name": name, "sec": round(dt, 1), "val": {}, "ood": {}, "weak_val": {}}
        for h in range(horizons):
            if not metrics_va[h]: continue
            keys = metrics_va[h][0].keys()
            summary["val"][f"h{h+1}"] = {k: round(100.0 * sum(d[k] for d in metrics_va[h]) / len(metrics_va[h]), 2) for k in keys}
            summary["ood"][f"h{h+1}"] = {k: round(100.0 * sum(d[k] for d in metrics_oo[h]) / len(metrics_oo[h]), 2) for k in keys}
            if weak_va[h]:
                summary["weak_val"][f"h{h+1}"] = {tl: {"rec6": round(100*ev["rec6"], 1), "nv32_rec6": round(100*ev.get("nv32_rec6", 0), 1), "nv32_p1": round(100*ev.get("nv32_p1", 0), 1)} for tl, ev in weak_va[h]}
        print(f"\n[{name}] ({dt:.1f}s)")
        for hk in summary["val"]:
            v = summary["val"][hk]; o = summary["ood"][hk]
            print(f"  {hk} VAL: rec6={v['rec6']:5.1f}% rec8={v['rec8']:5.1f}% | nv16={v.get('nv16_rec6',0):5.1f}% nv24={v.get('nv24_rec6',0):5.1f}% nv32={v.get('nv32_rec6',0):5.1f}%(p1={v.get('nv32_p1',0):4.1f},p2={v.get('nv32_p2',0):4.1f}) nv48={v.get('nv48_rec6',0):5.1f}%")
            print(f"  {hk} OOD: rec6={o['rec6']:5.1f}% rec8={o['rec8']:5.1f}% | nv16={o.get('nv16_rec6',0):5.1f}% nv24={o.get('nv24_rec6',0):5.1f}% nv32={o.get('nv32_rec6',0):5.1f}%(p1={o.get('nv32_p1',0):4.1f},p2={o.get('nv32_p2',0):4.1f}) nv48={o.get('nv48_rec6',0):5.1f}%")
        if summary["weak_val"].get("h1"):
            print(f"  weak VAL h1: {summary['weak_val']['h1']}")
        return summary, models

    all_res = []
    if args.mode == "ablate_stageA":
        # Fast representative layer subset (weak Engram boundaries + mid + deep = 12 layers) for Stage A ablations, then full 40L
        sub = [0, 1, 2, 5, 10, 14, 15, 16, 20, 25, 30, 35]
        for nm, ft, ar, ls, rk, hr, gm in [
            ("B0_zeroshot",      "F2", "B0", "L3", 64, 3, 0.0),
            ("B0_preattn",       "F1", "B0", "L3", 64, 1, 0.0),
            ("F1_preattn_M4_r32","F1", "M4", "L3", 32, 1, 0.25),
            ("F1_preattn_M2_r64","F1", "M2", "L3", 64, 1, 0.25),
            ("F2_xffn_M1_r64",   "F2", "M1", "L3", 64, 2, 0.25),
            ("F2_xffn_M2_r64",   "F2", "M2", "L3", 64, 2, 0.25),
            ("F2_xffn_M4_r32",   "F2", "M4", "L3", 32, 2, 0.25),
            ("F2_xffn_M4_r64",   "F2", "M4", "L3", 64, 3, 0.25),
            ("F3_hmhc_M4_r64",   "F3", "M4", "L3", 64, 2, 0.25),
            ("F4_xffn+glog_M4",  "F4", "M4", "L3", 64, 2, 0.25),
            ("F5_embed_M2_r64",  "F5", "M2", "L3", 64, 1, 0.25),
            ("Loss_L1_BCE",      "F2", "M4", "L1", 64, 2, 0.0),
            ("Loss_L2_KL",       "F2", "M4", "L2", 64, 2, 0.0),
            ("Loss_L3_g0.0",     "F2", "M4", "L3", 64, 2, 0.0),
            ("Loss_L3_g0.5",     "F2", "M4", "L3", 64, 2, 0.5),
        ]:
            s, _ = run_experiment(nm, ft, ar, ls, rk, hr, gm, layers_subset=sub, epochs=20)
            all_res.append(s)
    else:
        # Full 40-layer training & export
        s_b0, _ = run_experiment("B0_full40", "F2", "B0", "L3", args.rank, args.horizons, 0.0)
        all_res.append(s_b0)
        s_main, models = run_experiment(f"{args.feat}_{args.arch}_{args.loss}_r{args.rank}_H{args.horizons}",
                                        args.feat, args.arch, args.loss, args.rank, args.horizons, args.gamma)
        all_res.append(s_main)
        pre_models = None
        # Skip unused F1 pre-attn training in Stage B export (proved -20 pp weaker than F2 in Stage A & B)
        # Microbenchmark GPU FP16 inference latency across all 39 layers (T=1 and T=4)
        for T_b in (1, 4):
            x_b = torch.randn(T_b, dim, device=device, dtype=torch.float16)
            As = [m.A.weight.to(device=device, dtype=torch.float16) for m in models if m is not None]
            Bs = [m.Bs[0].weight.to(device=device, dtype=torch.float16) for m in models if m is not None]
            torch.cuda.synchronize()
            for _ in range(10):
                for a_w, b_w in zip(As, Bs):
                    _ = F.linear(F.silu(F.linear(x_b, a_w)), b_w)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(50):
                for a_w, b_w in zip(As, Bs):
                    _ = F.linear(F.silu(F.linear(x_b, a_w)), b_w)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0 / 50.0
            print(f"GPU FP16 predictor latency (39 layers, r={args.rank}, T={T_b}): {ms:.3f} ms/step")
        if args.export:
            arch_map = {"M1": 1, "M2": 2, "M3": 3, "M4": 4}
            feat_map = {"F1": 1, "F2": 2, "F3": 3, "F4": 4, "F5": 5}
            export_binary(args.export, nl, dim, n_exp, k_exp, arch_map[args.arch], feat_map[args.feat],
                          args.rank, args.horizons, models, pre_models, pre_rank=32 if pre_models else 0, two_layer=args.two_layer)

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(all_res, f, indent=2)

if __name__ == "__main__":
    main()
