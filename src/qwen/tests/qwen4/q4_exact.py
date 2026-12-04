#!/usr/bin/env python3
"""q4_exact.py - exactness check of the Strata Qwen4-35B-A3B engine against reference logits (the Qwen4 counterpart of the Ling golden gate,
engine/tests/ling32/golden_compare.py, but format-flexible because the reference data of the Qwen4 quant is not fixed yet).

    python -I q4_exact.py inspect  PATH [PATH ...]                    what a reference / engine file holds: keys, shapes, dtypes, ids found
    python -I q4_exact.py make-jobs --ref PATH [--prompts P.json] OUT.jsonl [--gen 128] [--tf 64]
                                                                       the engine's jobs file (Ling format: id, prompt_ids, cont_ids, gen, tf)
    python -I q4_exact.py compare  --ref PATH --engine DIR [--also bf16=PATH ...] [--json OUT.json] [options]
                                                                       top-1 %, mean / max KL, greedy identical x of y, NaN count, GATE lines
    python -I q4_exact.py selftest                                     synthetic round trip through every format (no model needed)

REFERENCE (--ref) and ENGINE (--engine) can each be a directory (one set of files per prompt id) or one file that holds all ids.  Formats:
  .npz / .npy / .safetensors (F32, F16, BF16, ints; own reader, no safetensors package needed) / .json / .jsonl / .pt (if torch is installed) /
  raw float32 (.f32, .bin with --vocab) / the Ling engine files <id>.tf.bin + <id>.gen.json.
Per prompt the reader looks for (synonyms are accepted, see ALIASES; --map KEY=NAME adds one):
  prompt_ids  int [L]            the rendered, tokenised prompt
  cont_ids    int [C]            the reference's greedy continuation (the teacher-forced tokens come from it)
  logits      float [P,V]        FULL next-token logits per position, or
  top_ids [P,K] + top_logits [P,K] (+ lse [P])      the Ling golden layout (logprobs instead of logits: give lse = 0 or leave it out)
  positions   int [P]            absolute positions of the rows, if the file does not start at position 0
  gen_ids / nan / decode_tok_s   (engine side, <id>.gen.json)
Position p of a row set = the logits that predict the token after tokens[0..p] of  prompt_ids + cont_ids  (Ling convention: the last prompt
position predicts cont_ids[0]).  If the engine holds fewer rows than the reference and carries no positions, the alignment is printed:
1 row = the first-token logits (reference row L-1), otherwise the TAIL of the reference.

Gates (Ling P1 numbers for the short set; the long set (prompt > --long-len tokens, default 2048 = the Qwen4 indexer budget, so the sparse top-k
attention is active) has its own numbers that are PROVISIONAL until the owner's reference noise is known):
  GATE-TOP1     teacher-forced top-1 >= 99.8 % over all positions of the short prompts       (--top1)
  GATE-KL       mean KL(ref || engine) < 5e-4                                                  (--kl)
  GATE-GREEDY   the greedy continuation equals the reference's for the first >= 32 tokens on most prompts (--greedy-prefix)
  GATE-NAN      no NaN / Inf in the engine's logits or gen.json
  GATE-LONG-TOP1 / GATE-LONG-KL   the same for long prompts: >= 99.0 % and < 2e-3 until measured otherwise  (--long-top1, --long-kl)
  GATE-COVERAGE every reference prompt has engine output
  GATE-QUANTFLOOR  (with --also LABEL=PATH, e.g. the BF16 evals) engine KL vs that reference <= 1.5 x (primary reference vs the same reference) + 1e-4
KL = sum_i p_ref(i) (log p_ref(i) - log p_eng(i)).  Full-vocabulary when both sides hold full logits; otherwise over the reference top-K support (Ling's
rule: an id missing from the engine's top-K takes the engine's K-th logit, so the estimate can only be too small by the tail).
Top-1 is tie aware: an engine argmax whose reference logit equals the reference maximum counts as agreement (bf16 dumps tie often); the strict figure
is printed as well.  Exit code 0 = every gate passes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

DEFAULT_VOCAB = 248320  # Qwen4 padded vocab (config.json vocab_size)

ALIASES = {
    "prompt_ids": ["prompt_ids", "input_ids", "prompt_tokens", "prompt", "ids_prompt", "prompt_token_ids"],
    "cont_ids": ["cont_ids", "continuation_ids", "cont", "completion_ids", "output_ids", "generated_ids", "greedy_ids", "gen_ids", "tf_ids"],
    "gen_ids": ["gen_ids", "generated_ids", "output_ids", "greedy_ids", "completion_ids", "cont_ids"],
    "logits": ["logits", "tf_logits", "full_logits", "all_logits", "logits_all", "lm_logits", "pos_logits", "first_logits", "next_logits"],
    "logprobs": ["logprobs", "log_probs", "tf_logprobs", "full_logprobs"],
    "top_ids": ["tf_top_ids", "top_ids", "topk_ids", "topk_indices", "top_indices", "top_k_ids", "top_tokens"],
    "top_logits": ["tf_top_logits", "top_logits", "topk_logits", "topk_values", "top_values", "top_k_logits"],
    "top_logprobs": ["tf_top_logprobs", "top_logprobs", "topk_logprobs", "top_k_logprobs"],
    "lse": ["tf_lse", "lse", "logsumexp", "log_sum_exp"],
    "positions": ["positions", "pos", "position_ids", "token_positions"],
    "nan": ["nan", "has_nan"],
    "decode_tok_s": ["decode_tok_s"],
    "r39": ["r39", "R39", "last_R39", "last_r39", "resid_last", "last_resid"],
}
IGNORE_SUFFIX = (".routes.npz", ".meta.json", ".lookahead.json", ".layers.f32")
EXTS = (".npz", ".npy", ".safetensors", ".json", ".jsonl", ".pt", ".pth", ".f32", ".f16", ".bin")


# --------------------------------------------------------------------------------------------------------------------------------- matrices
class Mat:
    """A [P,V] logits matrix read lazily in row blocks as float32."""

    shape: tuple

    def block(self, a: int, b: int) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


class ArrMat(Mat):
    def __init__(self, arr: np.ndarray):
        self.arr = arr
        self.shape = tuple(arr.shape)

    def block(self, a, b):
        return np.asarray(self.arr[a:b], dtype=np.float32)


class Bf16Mat(Mat):
    def __init__(self, raw: np.ndarray, shape):
        self.raw = raw
        self.shape = tuple(shape)

    def block(self, a, b):
        u = np.asarray(self.raw[a:b]).astype(np.uint32) << 16
        return u.view(np.float32)


_ST_DT = {"F64": np.float64, "F32": np.float32, "F16": np.float16, "I64": np.int64, "I32": np.int32, "I16": np.int16, "I8": np.int8, "U8": np.uint8,
          "U16": np.uint16, "U32": np.uint32, "U64": np.uint64, "BOOL": np.bool_}


def _to_array(x):
    """Mat -> ndarray (small things only: ids, lse), ndarray -> ndarray."""
    if isinstance(x, Mat):
        return x.block(0, x.shape[0])
    return np.asarray(x)


def read_safetensors(path: Path) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n).decode("utf-8"))
    base = 8 + n
    out = {}
    size = path.stat().st_size
    mm = np.memmap(path, mode="r", dtype=np.uint8, offset=base, shape=(size - base,)) if size > base else np.zeros(0, np.uint8)
    for name, meta in hdr.items():
        if name == "__metadata__":
            continue
        s, e = meta["data_offsets"]
        shape = tuple(meta["shape"])
        dt = meta["dtype"]
        raw = mm[s:e]
        if dt == "BF16":
            u16 = raw.view(np.uint16).reshape(shape)
            out[name] = Bf16Mat(u16, shape) if len(shape) == 2 else u16.astype(np.uint32).__lshift__(16).view(np.float32).reshape(shape)
        else:
            if dt not in _ST_DT:
                continue
            a = raw.view(_ST_DT[dt]).reshape(shape)
            out[name] = ArrMat(a) if (a.ndim == 2 and a.dtype.kind == "f") else np.array(a)
    return out


def read_raw_f32(path: Path, vocab: int) -> dict:
    """raw little-endian float32 (.f32, .bin) or float16 (.f16) rows of --vocab values; <id>.R39.f32 is the flat residual dump instead"""
    a = np.fromfile(path, dtype="<f2" if path.suffix.lower() == ".f16" else "<f4")
    parts = path.name.split(".")
    if len(parts) >= 3 and parts[1].lower() == "r39":
        return {"r39": a.astype(np.float32)}
    if a.size % vocab:
        raise SystemExit(f"{path}: {a.size} values is not a multiple of --vocab {vocab}")
    return {"logits": ArrMat(a.reshape(-1, vocab))}


def read_tf_bin(path: Path) -> dict:
    b = path.read_bytes()
    P, K = struct.unpack_from("<ii", b, 0)
    off = 8
    ids = np.frombuffer(b, np.int32, P * K, off).reshape(P, K)
    off += P * K * 4
    vals = np.frombuffer(b, np.float32, P * K, off).reshape(P, K)
    off += P * K * 4
    lse = np.frombuffer(b, np.float32, P, off)
    return {"top_ids": ids, "top_logits": vals, "lse": lse}


def _topk_from_py(rows):
    """per position a list of {id|token_id|token: ..., logprob|logit: ...} or a dict {id: value}; -> (ids [P,K], vals [P,K], is_logprob)"""
    ids, vals, lp = [], [], False
    for r in rows:
        if isinstance(r, dict) and not any(k in r for k in ("id", "token_id", "token", "logprob", "logit")):
            items = sorted(((int(str(k).replace("token_id:", "")), float(v)) for k, v in r.items()), key=lambda t: -t[1])
        else:
            items = []
            for e in r:
                tid = e.get("id", e.get("token_id", e.get("token")))
                if isinstance(tid, str):
                    tid = int(tid.replace("token_id:", ""))
                if "logprob" in e:
                    lp = True
                items.append((int(tid), float(e.get("logprob", e.get("logit")))))
            items.sort(key=lambda t: -t[1])
        ids.append([t[0] for t in items])
        vals.append([t[1] for t in items])
    k = min(len(x) for x in ids)
    return np.array([x[:k] for x in ids], np.int32), np.array([x[:k] for x in vals], np.float64), lp


def _py_to_arrays(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, (list, tuple)):
            if v and isinstance(v[0], (list, tuple, dict)) and k in ALIASES["top_ids"] + ALIASES["top_logprobs"] + ["top", "top_k"]:
                try:
                    ids, vals, lp = _topk_from_py(v)
                    out["top_ids"] = ids
                    out["top_logprobs" if lp else "top_logits"] = vals
                    continue
                except Exception:
                    pass
            try:
                out[k] = np.array(v)
            except Exception:
                out[k] = v
        elif isinstance(v, (int, float, bool)):
            out[k] = np.array(v)
        else:
            out[k] = v
    return out


def read_json(path: Path) -> dict:
    txt = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        recs = [json.loads(ln) for ln in txt.splitlines() if ln.strip()]
        return {"__records__": recs}
    d = json.loads(txt)
    if isinstance(d, list):
        return {"__records__": d}
    if isinstance(d, dict) and "summary" in d and "prompts" in d:
        return {}
    return _py_to_arrays(d)


def read_pt(path: Path) -> dict:
    try:
        import torch  # noqa: PLC0415
    except ImportError:
        raise SystemExit(f"{path}: reading .pt needs torch (not installed); save the tensors as .npz or .safetensors")
    d = torch.load(path, map_location="cpu", weights_only=True)
    out = {}
    for k, v in (d.items() if isinstance(d, dict) else [("logits", d)]):
        if hasattr(v, "dtype") and str(v.dtype) == "torch.bfloat16":
            v = v.float()
        out[k] = ArrMat(v.numpy()) if (hasattr(v, "ndim") and v.ndim == 2 and v.is_floating_point()) else (v.numpy() if hasattr(v, "numpy") else v)
    return out


def read_file(path: Path, vocab: int) -> dict:
    n = path.name
    if n.endswith(".tf.bin"):
        return read_tf_bin(path)
    suf = path.suffix.lower()
    if suf == ".npz":
        z = np.load(path, allow_pickle=False)
        out = {}
        for k in z.files:
            a = z[k]
            out[k] = ArrMat(a) if (a.ndim == 2 and a.dtype.kind == "f") else a
        return out
    if suf == ".npy":
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        return {"logits": ArrMat(a.reshape(-1, a.shape[-1]))} if a.dtype.kind == "f" else {"prompt_ids": np.asarray(a)}
    if suf == ".safetensors":
        return read_safetensors(path)
    if suf in (".json", ".jsonl"):
        return read_json(path)
    if suf in (".pt", ".pth"):
        return read_pt(path)
    if suf in (".f32", ".f16", ".bin"):
        return read_raw_f32(path, vocab)
    raise SystemExit(f"{path}: unknown format")


# ------------------------------------------------------------------------------------------------------------------------ normalisation
class Seq:
    """One prompt's normalised data: full logits (Mat) or top-K (ids, logits, lse)."""

    def __init__(self, sid: str):
        self.id = sid
        self.prompt_ids = None
        self.cont_ids = None
        self.gen_ids = None
        self.full: Mat | None = None
        self.top_ids = None
        self.top_logits = None
        self.lse = None
        self.positions = None
        self.nan_flag = False
        self.decode_tok_s = None
        self.r39 = None
        self.source = ""

    @property
    def P(self) -> int:
        if self.full is not None:
            return self.full.shape[0]
        return 0 if self.top_ids is None else self.top_ids.shape[0]

    @property
    def K(self) -> int:
        return 0 if self.top_ids is None else self.top_ids.shape[1]

    def nonfinite(self) -> int:
        n = 0
        if self.full is not None:
            for a in range(0, self.P, 64):
                n += int((~np.isfinite(self.full.block(a, min(a + 64, self.P)))).sum())
        if self.top_logits is not None:
            n += int((~np.isfinite(self.top_logits)).sum())
        if self.lse is not None:
            n += int((~np.isfinite(self.lse)).sum())
        return n

    def topk_block(self, a: int, b: int, k: int):
        """(ids [n,k], logits [n,k] float64, lse [n] float64), descending."""
        if self.full is not None:
            x = self.full.block(a, b)
            kk = min(k, x.shape[1])
            idx = np.argpartition(-x, kk - 1, axis=1)[:, :kk]
            v = np.take_along_axis(x, idx, 1)
            order = np.argsort(-v, axis=1, kind="stable")
            idx = np.take_along_axis(idx, order, 1)
            v = np.take_along_axis(v, order, 1).astype(np.float64)
            m = x.max(axis=1).astype(np.float64)
            lse = m + np.log(np.exp(x.astype(np.float64) - m[:, None]).sum(axis=1))
            return idx.astype(np.int64), v, lse
        kk = min(k, self.K)
        return (self.top_ids[a:b, :kk].astype(np.int64), self.top_logits[a:b, :kk].astype(np.float64), self.lse[a:b].astype(np.float64))


def _find(flat: dict, canon: str):
    for name in ALIASES[canon]:
        if name in flat:
            return flat[name]
    return None


def _normalise(sid: str, flat: dict, vocab: int, extra_map: dict, role: str) -> Seq:
    flat = dict(flat)
    for k, v in extra_map.items():
        if v in flat:
            flat[k] = flat[v]
    s = Seq(sid)
    pi = _find(flat, "prompt_ids")
    if pi is not None:
        s.prompt_ids = _to_array(pi).astype(np.int64).reshape(-1)
    if role == "ref":
        ci = _find(flat, "cont_ids")
    else:
        ci = flat.get("cont_ids")
    if ci is not None:
        s.cont_ids = _to_array(ci).astype(np.int64).reshape(-1)
    gi = None
    for name in (["gen_ids", "generated_ids", "output_ids", "greedy_ids", "completion_ids"] if role == "eng" else []):
        if name in flat:
            gi = flat[name]
            break
    if gi is not None:
        s.gen_ids = _to_array(gi).astype(np.int64).reshape(-1)
    lg = _find(flat, "logits")
    lp = _find(flat, "logprobs")
    ti, tl, tp, ls = _find(flat, "top_ids"), _find(flat, "top_logits"), _find(flat, "top_logprobs"), _find(flat, "lse")
    if lg is not None or lp is not None:
        m = lg if lg is not None else lp
        if isinstance(m, Mat):
            shape = m.shape
        else:
            m = ArrMat(np.asarray(m)) if np.asarray(m).ndim >= 1 else None
            shape = m.shape
        if len(shape) == 1:
            m = ArrMat(np.asarray(m.arr).reshape(1, -1))
        elif len(shape) == 3:
            m = ArrMat(np.asarray(m.arr).reshape(-1, shape[-1]))
        s.full = m
    elif ti is not None and (tl is not None or tp is not None):
        ids = _to_array(ti).astype(np.int64)
        vals = _to_array(tl if tl is not None else tp).astype(np.float64)
        if ids.ndim == 3:
            ids, vals = ids.reshape(-1, ids.shape[-1]), vals.reshape(-1, vals.shape[-1])
        elif ids.ndim == 1:
            ids, vals = ids[None], vals[None]
        s.top_ids = ids
        s.top_logits = vals
        s.lse = _to_array(ls).astype(np.float64).reshape(-1) if ls is not None else np.zeros(ids.shape[0])
        if ls is None and tl is not None:
            # logits without a lse: the top-K logprob mass is unknown, so the KL cannot be normalised; treat as logprobs and say so
            s.source += " (top logits without lse: taken as logprobs)"
    pos = _find(flat, "positions")
    if pos is not None:
        s.positions = _to_array(pos).astype(np.int64).reshape(-1)
    nn = _find(flat, "nan")
    if nn is not None:
        s.nan_flag = bool(np.asarray(nn).any())
    dt = _find(flat, "decode_tok_s")
    if dt is not None:
        s.decode_tok_s = float(np.asarray(dt).reshape(-1)[0])
    r39 = _find(flat, "r39")
    if r39 is not None:
        s.r39 = _to_array(r39).astype(np.float64).reshape(-1)
    return s


def _group_flat(flat: dict) -> dict:
    """one big flat dict with names like 'chat_1.logits', 'chat_1/top_ids', 'logits.chat_1' -> {id: {key: value}}"""
    known = set(sum(ALIASES.values(), [])) | {"cont_ids", "gen_ids"}
    grouped: dict = {}
    for name, v in flat.items():
        for sep in (".", "/", "::", "__", "-"):
            if sep in name:
                head, _, tail = name.rpartition(sep)
                if tail in known:
                    grouped.setdefault(head, {})[tail] = v
                    break
                head, _, tail = name.partition(sep)
                if head in known:
                    grouped.setdefault(tail, {})[head] = v
                    break
        else:
            return {}
    return grouped


def _stem_id(name: str) -> str:
    return name.split(".")[0]


def load_set(path: str, vocab: int, extra_map: dict, role: str) -> dict[str, Seq]:
    """-> {id: Seq}.  PATH is a directory (<id>.* files) or one file (one prompt: id = stem; or many: grouped keys / records)."""
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"{path}: not found")
    flats: dict[str, dict] = {}
    srcs: dict[str, list] = {}
    if p.is_dir():
        for f in sorted(p.iterdir()):
            if not f.is_file() or f.name.endswith(IGNORE_SUFFIX) or not (f.name.endswith(".tf.bin") or f.suffix.lower() in EXTS):
                continue
            if f.name in ("jobs.jsonl", "lookahead.json", "summary.json", "index.json"):
                continue
            try:
                d = read_file(f, vocab)
            except SystemExit:
                raise
            except Exception as e:  # noqa: BLE001
                print(f"WARN {f.name}: unreadable ({e})", file=sys.stderr)
                continue
            if "__records__" in d:
                for i, r in enumerate(d["__records__"]):
                    rid = str(r.get("id", f"{_stem_id(f.name)}_{i}")) if isinstance(r, dict) else f"{_stem_id(f.name)}_{i}"
                    flats.setdefault(rid, {}).update(_py_to_arrays(r))
                    srcs.setdefault(rid, []).append(f.name)
                continue
            sid = _stem_id(f.name)
            grouped = _group_flat(d)
            if grouped and not any(k in d for k in sum(ALIASES.values(), [])):
                for gid, gd in grouped.items():
                    flats.setdefault(gid, {}).update(gd)
                    srcs.setdefault(gid, []).append(f.name)
                continue
            # <id>.logits.npy : a bare array named by its second part
            parts = f.name.split(".")
            if f.suffix.lower() == ".npy" and len(parts) >= 3:
                key = parts[1]
                arr = d.get("logits") or d.get("prompt_ids")
                d = {key: arr}
            flats.setdefault(sid, {}).update(d)
            srcs.setdefault(sid, []).append(f.name)
    else:
        d = read_file(p, vocab)
        if "__records__" in d:
            for i, r in enumerate(d["__records__"]):
                rid = str(r.get("id", f"{p.stem}_{i}")) if isinstance(r, dict) else f"{p.stem}_{i}"
                flats[rid] = _py_to_arrays(r)
                srcs[rid] = [p.name]
        else:
            grouped = _group_flat(d) if not any(k in d for k in sum(ALIASES.values(), [])) else {}
            if grouped:
                flats = grouped
                srcs = {k: [p.name] for k in grouped}
            else:
                flats = {_stem_id(p.name): d}
                srcs = {_stem_id(p.name): [p.name]}
    out = {}
    for sid, fl in flats.items():
        s = _normalise(sid, fl, vocab, extra_map, role)
        s.source = ",".join(srcs[sid]) + s.source
        out[sid] = s
    return out


# ------------------------------------------------------------------------------------------------------------------------------ metrics
def _logsumexp_rows(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=1, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis=1, keepdims=True)))[:, 0]


def _kl_support(r_ids, r_lg, r_lse, e_ids, e_lg, e_lse):
    """KL over the reference support; engine logit of an id missing from its top-K = its K-th logit."""
    eq = r_ids[:, :, None] == e_ids[:, None, :]
    hit = eq.any(2)
    j = eq.argmax(2)
    v = np.take_along_axis(e_lg, j, 1)
    v = np.where(hit, v, e_lg[:, -1:])
    lr = r_lg - r_lse[:, None]
    le = v - e_lse[:, None]
    return (np.exp(lr) * (lr - le)).sum(axis=1), np.exp(lr).sum(axis=1)


def align_rows(ref: Seq, eng: Seq):
    """-> (ref_row_start, eng_row_start, n, note)"""
    pr, pe = ref.P, eng.P
    r0 = int(ref.positions[0]) if ref.positions is not None else 0     # absolute position of reference row 0
    if eng.positions is not None:
        e0 = int(eng.positions[0])
        s = max(r0, e0)
        return s - r0, s - e0, min(r0 + pr, e0 + pe) - s, (f"engine rows start at position {e0}" if e0 else "")
    if pe == pr:
        return 0, 0, pr, ""
    if pe == 1 and ref.prompt_ids is not None and 0 <= len(ref.prompt_ids) - 1 - r0 < pr:
        return len(ref.prompt_ids) - 1 - r0, 0, 1, f"first-token logits (engine 1 row) vs reference row {len(ref.prompt_ids) - 1 - r0}"
    if pe >= r0 + pr:       # the engine holds every position from 0 (prefill rows + decode rows)
        return 0, r0, pr, f"engine rows are absolute positions 0..{pe - 1}; reference rows start at {r0}"
    if pe < pr:
        return pr - pe, 0, pe, f"engine has {pe} rows, reference {pr}: comparing the TAIL of the reference"
    return 0, pe - pr, pr, f"engine has {pe} rows, reference {pr}: comparing the TAIL of the engine rows"


def compare_pair(ref: Seq, eng: Seq, k: int, tie_eps: float, block: int = 64):
    """per-prompt numbers of eng against ref (rows aligned by align_rows)"""
    ra, ea, n, note = align_rows(ref, eng)
    if n <= 0:
        return {"positions": 0, "note": note or "no common positions"}
    kls = np.zeros(n)
    top1_strict = top1 = 0
    mism = []
    dlp_med, dlp_max = [], 0.0
    mass = []
    mode = "full" if (ref.full is not None and eng.full is not None) else "top%d" % k
    nonfin = 0
    for a in range(0, n, block):
        b = min(a + block, n)
        rs, re_, es, ee = ra + a, ra + b, ea + a, ea + b
        r_ids, r_lg, r_lse = ref.topk_block(rs, re_, k)
        if eng.full is not None:
            x = eng.full.block(es, ee)
            nonfin += int((~np.isfinite(x)).sum())
            x = np.nan_to_num(x, nan=-1e30, posinf=1e30, neginf=-1e30)
            e_arg = x.argmax(axis=1)
            if ref.full is not None:
                y = ref.full.block(rs, re_).astype(np.float64)
                xd = x.astype(np.float64)
                lr = y - _logsumexp_rows(y)[:, None]
                le = xd - _logsumexp_rows(xd)[:, None]
                kl = (np.exp(lr) * (lr - le)).sum(axis=1)
                msum = np.ones(b - a)
            else:
                e_lse = _logsumexp_rows(x.astype(np.float64))
                e_lg = np.take_along_axis(x, r_ids, 1).astype(np.float64)
                lr = r_lg - r_lse[:, None]
                le = e_lg - e_lse[:, None]
                kl = (np.exp(lr) * (lr - le)).sum(axis=1)
                msum = np.exp(lr).sum(axis=1)
            e_top1_lg_at_ref = np.take_along_axis(x, e_arg[:, None], 1)[:, 0]
            e_lp_at_ref = (np.take_along_axis(x, r_ids, 1).astype(np.float64) - _logsumexp_rows(x.astype(np.float64))[:, None])
        else:
            kk = min(k, eng.K)
            e_ids, e_lg, e_lse = eng.topk_block(es, ee, kk)
            nonfin += int((~np.isfinite(e_lg)).sum()) + int((~np.isfinite(e_lse)).sum())
            e_lg = np.nan_to_num(e_lg, nan=-1e30, posinf=1e30, neginf=-1e30)
            kl, msum = _kl_support(r_ids, r_lg, r_lse, e_ids, e_lg, e_lse)
            e_arg = e_ids[:, 0]
            e_top1_lg_at_ref = None
            eq = r_ids[:, :, None] == e_ids[:, None, :]
            hit = eq.any(2)
            jj = eq.argmax(2)
            e_lp_at_ref = np.where(hit, np.take_along_axis(e_lg, jj, 1), e_lg[:, -1:]) - e_lse[:, None]
        kls[a:b] = kl
        mass.extend(msum.tolist())
        # top-1, strict and tie aware (engine argmax has the reference's maximum logit)
        r1 = r_ids[:, 0]
        strict = e_arg == r1
        top1_strict += int(strict.sum())
        ok = strict.copy()
        for i in np.where(~strict)[0]:
            # reference logit of the engine's argmax
            hit_i = np.where(r_ids[i] == e_arg[i])[0]
            if len(hit_i) and r_lg[i, hit_i[0]] >= r_lg[i, 0] - tie_eps:
                ok[i] = True
        top1 += int(ok.sum())
        for i in np.where(~ok)[0]:
            gap = float(r_lg[i, 0] - r_lg[i, 1]) if r_lg.shape[1] > 1 else float("nan")
            mism.append({"pos": int(rs + i), "ref": int(r1[i]), "eng": int(e_arg[i]), "ref_gap": gap})
        lp_ref = r_lg - r_lse[:, None]
        d = np.abs(lp_ref - e_lp_at_ref)
        dlp_med.append(float(np.median(d)))
        dlp_max = max(dlp_max, float(d.max()))
    return {"positions": n, "top1": top1, "top1_strict": top1_strict, "top1_pct": 100.0 * top1 / n, "kl_mean": float(kls.mean()), "kl_max": float(kls.max()),
            "kl_sum": float(kls.sum()), "kl_mode": mode, "support_mass_min": float(min(mass)) if mass else 1.0, "dlogprob_median": float(np.median(dlp_med)),
            "dlogprob_max": dlp_max, "mismatches": mism[:12], "n_mismatch": len(mism), "nonfinite": nonfin, "note": note}


def greedy_cmp(ref_cont, eng_gen):
    if ref_cont is None or eng_gen is None:
        return None
    a, b = eng_gen.tolist(), ref_cont.tolist()
    same = 0
    for x, y in zip(a, b):
        if x != y:
            break
        same += 1
    return {"same_prefix": same, "len_engine": len(a), "len_ref": len(b), "identical": same == min(len(a), len(b)) and len(a) == len(b)}


# ---------------------------------------------------------------------------------------------------------------------------------- compare
def run_compare(args) -> int:
    emap = dict(x.split("=", 1) for x in (args.map or []))
    ref = load_set(args.ref, args.vocab, emap, "ref")
    eng = load_set(args.engine, args.vocab, emap, "eng")
    ids = sorted(ref)
    if args.ids:
        want = set(args.ids.split(","))
        ids = [i for i in ids if i in want]
    if args.skip_ids:
        ids = [i for i in ids if i not in set(args.skip_ids.split(","))]
    if not ids:
        print(f"no reference prompts found in {args.ref} (ids seen: {sorted(ref)[:10]})")
        print("GATE-COVERAGE FAIL no reference prompts")
        return 1
    also = {}
    for item in args.also or []:
        lab, _, pth = item.partition("=")
        also[lab] = load_set(pth, args.vocab, emap, "ref")
    rows, missing = [], []
    for pid in ids:
        r = ref[pid]
        e = eng.get(pid)
        if e is None or (e.full is None and e.top_ids is None and e.gen_ids is None):
            missing.append(pid)
            continue
        plen = len(r.prompt_ids) if r.prompt_ids is not None else (len(e.prompt_ids) if e.prompt_ids is not None else 0)
        row = {"id": pid, "prompt_len": plen, "long": plen > args.long_len or pid.startswith("long")}
        if (r.full is not None or r.top_ids is not None) and (e.full is not None or e.top_ids is not None):
            row.update(compare_pair(r, e, args.k, args.tie_eps))
        else:
            row["positions"] = 0
            row["note"] = "no logits on one side"
        g = greedy_cmp(r.cont_ids, e.gen_ids if e.gen_ids is not None else None)
        row["greedy"] = g
        row["nan_flag"] = e.nan_flag
        row["engine_nonfinite"] = row.get("nonfinite", 0) + (e.nonfinite() if e.full is None else 0)
        row["decode_tok_s"] = e.decode_tok_s
        row["source"] = e.source
        for lab, aset in also.items():
            a = aset.get(pid)
            if a is None:
                continue
            ex = compare_pair(a, e, args.k, args.tie_eps) if (a.full is not None or a.top_ids is not None) else None
            fl = compare_pair(a, r, args.k, args.tie_eps) if (a.full is not None or a.top_ids is not None) else None
            row.setdefault("also", {})[lab] = {"engine": ex, "ref": fl}
        rows.append(row)

    def grp(sel):
        rs = [r for r in rows if r["positions"] and sel(r)]
        pos = sum(r["positions"] for r in rs)
        return {"prompts": len(rs), "positions": pos, "top1_pct": 100.0 * sum(r["top1"] for r in rs) / max(1, pos),
                "top1_strict_pct": 100.0 * sum(r["top1_strict"] for r in rs) / max(1, pos), "kl_mean": sum(r["kl_sum"] for r in rs) / max(1, pos),
                "kl_max": max([r["kl_max"] for r in rs], default=0.0)}

    short, long_ = grp(lambda r: not r["long"]), grp(lambda r: r["long"])
    allg = [r for r in rows if r.get("greedy")]
    ge = sum(1 for r in allg if r["greedy"]["same_prefix"] >= min(args.greedy_prefix, r["greedy"]["len_ref"]))
    ident = sum(1 for r in allg if r["greedy"]["identical"])
    nan_total = sum(r["engine_nonfinite"] for r in rows) + sum(1 for r in rows if r["nan_flag"])

    print(f"HARNESS q4_exact.py sha256={hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]}  ref={args.ref}  engine={args.engine}")
    print(f"{'id':<14}{'len':>6}{'pos':>6}{'top1 %':>9}{'strict %':>9}{'KL mean':>11}{'KL max':>10}{'dlogp med/max':>16}  greedy same prefix / ref / engine")
    for r in rows:
        if not r["positions"]:
            g = r.get("greedy")
            print(f"{r['id']:<14}{r['prompt_len']:>6}  (no logits compared: {r.get('note','')})" + (f"  greedy {g['same_prefix']} / {g['len_ref']} / {g['len_engine']}" if g else ""))
            continue
        g = r.get("greedy")
        gs = f"{g['same_prefix']:>5} / {g['len_ref']} / {g['len_engine']}{'  identical' if g['identical'] else ''}" if g else "  (no greedy ids)"
        print(f"{r['id']:<14}{r['prompt_len']:>6}{r['positions']:>6}{100.0 * r['top1'] / r['positions']:>9.2f}{100.0 * r['top1_strict'] / r['positions']:>9.2f}"
              f"{r['kl_mean']:>11.2e}{r['kl_max']:>10.2e}{r['dlogprob_median']:>9.1e}/{r['dlogprob_max']:<8.1e} {gs}{'  LONG' if r['long'] else ''}"
              f"{'  NaN' if (r['nan_flag'] or r['engine_nonfinite']) else ''}{('  [' + r['note'] + ']') if r.get('note') else ''}")
        if args.verbose and r["mismatches"]:
            for m in r["mismatches"]:
                print(f"      top-1 mismatch at position {m['pos']}: ref {m['ref']} engine {m['eng']} (ref gap to 2nd {m['ref_gap']:.3f})")
    for pid in missing:
        print(f"{pid:<14}  MISSING in engine output")
    modes = sorted({r["kl_mode"] for r in rows if r.get("kl_mode")})
    print(f"KL mode: {', '.join(modes) or 'n/a'}; support mass of the reference top-{args.k} (min over positions): "
          f"{min([r['support_mass_min'] for r in rows if r.get('support_mass_min') is not None], default=1.0):.4f}")
    gates = []

    def gate(name, ok, text):
        gates.append(ok)
        print(f"GATE-{name} {'PASS' if ok else 'FAIL'} {text}")

    gate("COVERAGE", not missing, f"{len(rows)}/{len(ids)} reference prompts have engine output" + (f"; missing {','.join(missing)}" if missing else ""))
    if short["positions"]:
        gate("TOP1", short["top1_pct"] >= args.top1, f"short prompts: top-1 {short['top1_pct']:.3f} % (strict {short['top1_strict_pct']:.3f} %) over {short['positions']} positions of {short['prompts']} prompts, need >= {args.top1}")
        gate("KL", short["kl_mean"] < args.kl, f"short prompts: mean KL {short['kl_mean']:.2e} (max per-position {short['kl_max']:.2e}), need < {args.kl:g}")
    else:
        print("GATE-TOP1 SKIP no short prompt with logits")
    if long_["positions"]:
        gate("LONG-TOP1", long_["top1_pct"] >= args.long_top1, f"long prompts: top-1 {long_['top1_pct']:.3f} % (strict {long_['top1_strict_pct']:.3f} %) over {long_['positions']} positions of {long_['prompts']} prompts, need >= {args.long_top1} (provisional)")
        gate("LONG-KL", long_["kl_mean"] < args.long_kl, f"long prompts: mean KL {long_['kl_mean']:.2e} (max per-position {long_['kl_max']:.2e}), need < {args.long_kl:g} (provisional)")
    else:
        print("GATE-LONG SKIP no long prompt with logits (a prompt above --long-len tokens, id long*)")
    if allg:
        gate("GREEDY", ge > len(allg) / 2, f"greedy identical {ident} of {len(allg)} prompts; >= {args.greedy_prefix} identical tokens on {ge} of {len(allg)} (need most)")
    else:
        print("GATE-GREEDY SKIP no greedy ids on both sides")
    gate("NAN", nan_total == 0, f"NaN/Inf count in the engine output: {nan_total}")
    for lab in also:
        pe = [(r["also"][lab]["engine"], r["also"][lab]["ref"]) for r in rows if lab in r.get("also", {}) and r["also"][lab]["engine"] and r["also"][lab]["engine"].get("positions")]
        if pe:
            n = sum(x["positions"] for x, _ in pe)
            ke = sum(x["kl_sum"] for x, _ in pe) / n
            kf = sum(y["kl_sum"] for _, y in pe if y and y.get("positions")) / max(1, sum(y["positions"] for _, y in pe if y and y.get("positions")))
            te = 100.0 * sum(x["top1"] for x, _ in pe) / n
            tf = 100.0 * sum(y["top1"] for _, y in pe if y and y.get("positions")) / max(1, sum(y["positions"] for _, y in pe if y and y.get("positions")))
            print(f"INFO vs {lab}: engine top-1 {te:.3f} % KL {ke:.2e}; primary reference vs {lab}: top-1 {tf:.3f} % KL {kf:.2e} ({n} positions)")
            gate("QUANTFLOOR", ke <= 1.5 * kf + 1e-4, f"engine-vs-{lab} KL {ke:.2e} <= 1.5 x quant floor {kf:.2e} + 1e-4")
    ok = all(gates) and bool(rows)
    print(f"GATE-Q4-EXACT {'PASS' if ok else 'FAIL'} ({sum(gates)}/{len(gates)} gates)")
    if args.json:
        Path(args.json).write_text(json.dumps({"short": short, "long": long_, "greedy_identical": ident, "greedy_ge_prefix": ge, "greedy_total": len(allg),
                                               "nan": nan_total, "missing": missing, "prompts": rows}, indent=1, default=float))
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------------------------------------------ jobs, inspect
def run_make_jobs(args) -> int:
    emap = dict(x.split("=", 1) for x in (args.map or []))
    ref = load_set(args.ref, args.vocab, emap, "ref") if args.ref else {}
    prompts = {}
    if args.prompts:
        for p in json.loads(Path(args.prompts).read_text(encoding="utf-8")):
            if p.get("prompt_ids"):
                prompts[p["id"]] = p
    ids = sorted(set(ref) | set(prompts))
    n = 0
    with open(args.out, "w") as f:
        for pid in ids:
            r = ref.get(pid)
            pi = prompts[pid]["prompt_ids"] if pid in prompts else (r.prompt_ids.tolist() if r is not None and r.prompt_ids is not None else None)
            if pi is None:
                print(f"skip {pid}: no prompt_ids (give --prompts a tokenised prompt file)")
                continue
            ci = r.cont_ids.tolist() if r is not None and r.cont_ids is not None else []
            if r is not None and r.prompt_ids is not None and pid in prompts and list(r.prompt_ids) != list(pi):
                print(f"WARN {pid}: tokenised prompt differs from the reference's prompt_ids ({len(pi)} vs {len(r.prompt_ids)} tokens); the reference rows will not line up")
            f.write(json.dumps({"id": pid, "prompt_ids": pi, "cont_ids": ci, "gen": (args.gen if args.gen > 0 else len(ci)), "tf": args.tf}) + "\n")
            n += 1
    print(f"{n} jobs -> {args.out}")
    return 0


def describe(v) -> str:
    if isinstance(v, Mat):
        return f"matrix {list(v.shape)} ({type(v).__name__})"
    if isinstance(v, np.ndarray):
        s = f"array {list(v.shape)} {v.dtype}"
        if v.size and v.dtype.kind in "iu":
            s += f" range [{v.min()}, {v.max()}]"
        elif v.size and v.dtype.kind == "f":
            fin = np.isfinite(v)
            s += f" finite {int(fin.sum())}/{v.size}" + (f" range [{float(v[fin].min()):.4g}, {float(v[fin].max()):.4g}]" if fin.any() else "")
        return s
    return type(v).__name__ + (f" len {len(v)}" if hasattr(v, "__len__") else "")


def run_inspect(args) -> int:
    for path in args.paths:
        p = Path(path)
        files = sorted(x for x in p.iterdir() if x.is_file()) if p.is_dir() else [p]
        print(f"== {path}: {len(files)} file(s)")
        shown = 0
        for f in files:
            if f.name.endswith(IGNORE_SUFFIX) or not (f.name.endswith(".tf.bin") or f.suffix.lower() in EXTS):
                if shown < 40:
                    print(f"  {f.name}  ({f.stat().st_size} bytes, skipped by the loader)")
                    shown += 1
                continue
            if shown >= args.max_files:
                print("  ...")
                break
            shown += 1
            print(f"  {f.name}  ({f.stat().st_size} bytes)")
            try:
                d = read_file(f, args.vocab)
            except SystemExit as e:
                print(f"    {e}")
                continue
            except Exception as e:  # noqa: BLE001
                print(f"    unreadable: {e}")
                continue
            if "__records__" in d:
                recs = d["__records__"]
                print(f"    {len(recs)} records; first: {json.dumps(recs[0])[:300] if recs else ''}")
                continue
            for k, v in list(d.items())[: args.max_keys]:
                tag = [c for c, names in ALIASES.items() if k in names]
                print(f"    {k:<40} {describe(v)}" + (f"   -> {'/'.join(tag)}" if tag else "   (not a known key)"))
            if len(d) > args.max_keys:
                print(f"    ... {len(d)} keys in all")
        try:
            sets = load_set(path, args.vocab, {}, "ref")
            print(f"  loader: {len(sets)} prompt id(s): {', '.join(sorted(sets)[:12])}{' ...' if len(sets) > 12 else ''}")
            for sid in sorted(sets)[:3]:
                s = sets[sid]
                kind = f"full logits {list(s.full.shape)}" if s.full is not None else (f"top-{s.K} x {s.P} positions" if s.top_ids is not None else "no logits")
                print(f"    {sid}: prompt {None if s.prompt_ids is None else len(s.prompt_ids)} tok, cont {None if s.cont_ids is None else len(s.cont_ids)} tok, {kind}")
        except SystemExit as e:
            print(f"  loader: {e}")
    return 0


# ------------------------------------------------------------------------------------------------------------------------------- selftest
def _write_safetensors(path: Path, tensors: dict):
    hdr, blobs, off = {}, [], 0
    for k, a in tensors.items():
        if a.dtype == np.float32 and k.endswith("__bf16"):
            u = (np.ascontiguousarray(a).view(np.uint32) >> 16).astype(np.uint16)
            raw, dt, name = u.tobytes(), "BF16", k[: -len("__bf16")]
        else:
            name = k
            dt = {np.dtype(np.float32): "F32", np.dtype(np.int64): "I64", np.dtype(np.int32): "I32"}[a.dtype]
            raw = np.ascontiguousarray(a).tobytes()
        hdr[name] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    h = json.dumps(hdr).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def run_selftest(_args) -> int:
    rng = np.random.default_rng(7)
    V, K = 4000, 64
    tmp = Path(tempfile.mkdtemp(prefix="q4_exact_selftest_"))
    ref_dir, eng_dir = tmp / "ref", tmp / "eng"
    ref_dir.mkdir()
    eng_dir.mkdir()
    fails = []
    seqs = {}
    for sid, L, C in (("chat_1", 20, 8), ("code_1", 33, 8), ("long_4k", 40, 6)):
        P = L + C
        lg = (rng.standard_normal((P, V)) * 2.0).astype(np.float32)
        seqs[sid] = (rng.integers(0, V, L), rng.integers(0, V, C), lg)
    # reference in three formats: full npz, safetensors (bf16 rounded), top-64 npz (Ling layout)
    def topk(lg):
        idx = np.argsort(-lg, axis=1)[:, :K]
        v = np.take_along_axis(lg, idx, 1)
        m = lg.max(1, keepdims=True).astype(np.float64)
        lse = (m + np.log(np.exp(lg - m).sum(1, keepdims=True)))[:, 0]
        return idx.astype(np.int32), v, lse.astype(np.float32)
    pi, ci, lg = seqs["chat_1"]
    np.savez(ref_dir / "chat_1.npz", prompt_ids=pi, cont_ids=ci, logits=lg)
    pi2, ci2, lg2 = seqs["code_1"]
    ti, tv, tl = topk(lg2)
    np.savez(ref_dir / "code_1.npz", prompt_ids=pi2, cont_ids=ci2, tf_top_ids=ti, tf_top_logits=tv, tf_lse=tl)
    pi3, ci3, lg3 = seqs["long_4k"]
    _write_safetensors(ref_dir / "long_4k.safetensors", {"prompt_ids": pi3.astype(np.int64), "cont_ids": ci3.astype(np.int64), "logits__bf16": lg3})
    lg3_bf16 = (np.ascontiguousarray(lg3).view(np.uint32) >> 16 << 16).view(np.float32)

    def noisy(a, s):
        return a + (rng.standard_normal(a.shape) * s).astype(np.float32)

    # engine: chat_1 as full .npy with tiny noise, code_1 as Ling tf.bin, long_4k as full f32 raw (+ gen.json)
    e1 = noisy(lg, 1e-4)
    np.save(eng_dir / "chat_1.logits.npy", e1)
    (eng_dir / "chat_1.gen.json").write_text(json.dumps({"gen_ids": ci.tolist(), "nan": False}))
    e2 = noisy(lg2, 1e-4)
    ei, ev, el = topk(e2)
    with open(eng_dir / "code_1.tf.bin", "wb") as f:
        P = ei.shape[0]
        f.write(struct.pack("<ii", P, K) + ei.tobytes() + ev.astype(np.float32).tobytes() + el.tobytes())
    (eng_dir / "code_1.gen.json").write_text(json.dumps({"gen_ids": ci2.tolist()[:5] + [1, 2], "nan": False}))
    noisy(lg3_bf16, 1e-4).astype("<f4").tofile(eng_dir / "long_4k.f32")
    (eng_dir / "long_4k.gen.json").write_text(json.dumps({"gen_ids": ci3.tolist(), "nan": False}))
    ns = argparse.Namespace(ref=str(ref_dir), engine=str(eng_dir), also=None, map=None, vocab=V, ids=None, skip_ids=None, json=str(tmp / "out.json"), k=K, tie_eps=0.0,
                            long_len=2048, top1=99.8, kl=5e-4, long_top1=99.0, long_kl=2e-3, greedy_prefix=32, verbose=True)
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = run_compare(ns)
    out = buf.getvalue()
    if rc != 1 and "GATE-GREEDY" not in out:
        fails.append("expected the greedy mismatch of code_1 to show")
    print(out)
    for needle in ("GATE-TOP1 PASS", "GATE-KL PASS", "GATE-NAN PASS", "GATE-COVERAGE PASS"):
        if needle not in out:
            fails.append(f"missing {needle}")
    # greedy: chat_1 identical, code_1 diverges at 5, long_4k identical; 2 of 3 have >= min(32, len) = 8/6 prefix?  code_1 has 5 < 8 -> 2 of 3 pass -> GATE-GREEDY PASS
    if "greedy identical 2 of 3" not in out:
        fails.append("greedy identical count wrong")
    # NaN must fail
    bad = lg.copy()
    bad[3, 5] = np.nan
    np.save(eng_dir / "chat_1.logits.npy", bad)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = run_compare(ns)
    if "GATE-NAN FAIL" not in buf.getvalue() or rc == 0:
        fails.append("NaN was not caught")
    # a real error must fail KL / top-1
    np.save(eng_dir / "chat_1.logits.npy", noisy(lg, 0.5))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = run_compare(ns)
    if "GATE-KL FAIL" not in buf.getvalue() and "GATE-TOP1 FAIL" not in buf.getvalue():
        fails.append("a noisy engine passed")
    # first-token alignment: one row of chat_1 against the reference's row L-1
    one = tmp / "one"
    one.mkdir()
    np.save(one / "chat_1.npy", lg[len(pi) - 1])
    ns2 = argparse.Namespace(**{**vars(ns), "engine": str(one), "ids": "chat_1"})
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        run_compare(ns2)
    if "first-token logits" not in buf.getvalue() or "KL mean" not in buf.getvalue():
        fails.append("first-token alignment")
    print("selftest:", "FAIL " + "; ".join(fails) if fails else "PASS (npz, npy, safetensors bf16, tf.bin, raw f32, gen.json, NaN, noise, first-token)")
    return 1 if fails else 0


# --------------------------------------------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("compare")
    c.add_argument("--ref", required=True)
    c.add_argument("--engine", required=True)
    c.add_argument("--also", action="append", help="LABEL=PATH: a second reference (e.g. bf16=...) for the quant-floor gate")
    c.add_argument("--map", action="append", help="KEY=NAME: treat NAME in the files as the canonical KEY (prompt_ids, cont_ids, logits, top_ids, top_logits, lse)")
    c.add_argument("--vocab", type=int, default=DEFAULT_VOCAB, help="row width of raw float32 files")
    c.add_argument("--ids")
    c.add_argument("--skip-ids")
    c.add_argument("--json")
    c.add_argument("--k", type=int, default=64, help="top-K support of the KL when a side has no full logits")
    c.add_argument("--tie-eps", type=float, default=0.0, help="reference logit slack that still counts a different argmax as agreement")
    c.add_argument("--long-len", type=int, default=2048)
    c.add_argument("--top1", type=float, default=99.8)
    c.add_argument("--kl", type=float, default=5e-4)
    c.add_argument("--long-top1", type=float, default=99.0)
    c.add_argument("--long-kl", type=float, default=2e-3)
    c.add_argument("--greedy-prefix", type=int, default=32)
    c.add_argument("--verbose", "-v", action="store_true")
    j = sp.add_parser("make-jobs")
    j.add_argument("--ref")
    j.add_argument("--prompts", help="tokenised prompt file from q4_prompts.py (prompt_ids per id)")
    j.add_argument("--map", action="append")
    j.add_argument("--vocab", type=int, default=DEFAULT_VOCAB)
    j.add_argument("out")
    j.add_argument("--gen", type=int, default=0)
    j.add_argument("--tf", type=int, default=64)
    i = sp.add_parser("inspect")
    i.add_argument("paths", nargs="+")
    i.add_argument("--vocab", type=int, default=DEFAULT_VOCAB)
    i.add_argument("--max-files", type=int, default=12)
    i.add_argument("--max-keys", type=int, default=24)
    sp.add_parser("selftest")
    args = ap.parse_args()
    return {"compare": run_compare, "make-jobs": run_make_jobs, "inspect": run_inspect, "selftest": run_selftest}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
