#!/usr/bin/env python3
# Project Maya - qwen4moe
#
# q4oracle.py: reader and writer of the Q4O1 dump format, plus the checks and the regeneration of the llama.cpp
# oracle dumps of the qwen4moe tests (tests/maya-core/oracle/, written by tools/qwen4/oracle/q4_oracle.cpp).
#
# Specification: llama.cpp PR #33626 (commit c1ba741d), MIT
#
# Q4O1 (the same bytes as tests/maya-core/q4o.h), every integer little endian, no padding:
#   char[4] "Q4O1", u32 record count, then per record:
#   u32 name length, name (UTF-8, unique in the file), u32 dtype (0 f32, 1 i32, 2 i64), u32 ndim (0..8),
#   u64 dims[ndim] (C order, the last one contiguous; ndim 0 is a scalar), then prod(dims) elements.
#
# Library use (numpy is optional for read/write, needed for the checks):
#   import q4oracle
#   f = q4oracle.read("tests/maya-core/oracle/q4tiny-full/batch.q4o")   # dict name -> Record, file order
#   logits = f["logits"].array()                                        # numpy array shaped like dims
#   q4oracle.write("x.q4o", {"x": numpy_array, "n": q4oracle.Record("n", "i32", [], [7])})
#
# Command line:
#   q4oracle.py info FILE.q4o [--values N]          list the records (and the first values)
#   q4oracle.py compare A.q4o B.q4o [--tol X]       per-record max abs diff of records with the same name
#   q4oracle.py same DIR_A DIR_B                    every .q4o under both trees has identical bytes
#   q4oracle.py check [DIR]                         the consistency checks of the README over the dumps
#   q4oracle.py generate --oracle BIN [...]         regenerate the dumps (see the README)

import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile

MAGIC = b"Q4O1"
DTYPES = {0: ("f32", "<f4", 4, "f"), 1: ("i32", "<i4", 4, "i"), 2: ("i64", "<i8", 8, "q")}
DTYPE_IDS = {v[0]: k for k, v in DTYPES.items()}
MAX_NDIM = 8
MAX_NAME = 4096

try:
    import numpy as _np
except ImportError:  # the reader and writer work without numpy
    _np = None


class Q4OError(ValueError):
    pass


class Record:
    """One named array: dtype is 'f32', 'i32' or 'i64'; dims is a list of ints; raw holds the little-endian bytes."""

    def __init__(self, name, dtype, dims, values=None, raw=None):
        if dtype not in DTYPE_IDS:
            raise Q4OError("unknown dtype %r" % (dtype,))
        self.name = name
        self.dtype = dtype
        self.dims = [int(d) for d in dims]
        n = self.numel()
        size = DTYPES[DTYPE_IDS[dtype]][2]
        if raw is None:
            vals = list(values) if values is not None else []
            if len(vals) != n:
                raise Q4OError("record %r: %d values for dims %s" % (name, len(vals), self.dims))
            raw = struct.pack("<%d%s" % (n, DTYPES[DTYPE_IDS[dtype]][3]), *vals)
        if len(raw) != n * size:
            raise Q4OError("record %r: %d bytes for dims %s" % (name, len(raw), self.dims))
        self.raw = bytes(raw)

    def numel(self):
        n = 1
        for d in self.dims:
            n *= d
        return n

    def array(self):
        """numpy array of shape dims (needs numpy)."""
        if _np is None:
            raise RuntimeError("numpy is not available")
        a = _np.frombuffer(self.raw, dtype=DTYPES[DTYPE_IDS[self.dtype]][1])
        return a.reshape(self.dims) if self.dims else a.reshape(())

    def tolist(self):
        """flat list of Python numbers (no numpy needed)."""
        code = DTYPES[DTYPE_IDS[self.dtype]][3]
        return list(struct.unpack("<%d%s" % (self.numel(), code), self.raw))

    def __repr__(self):
        return "Record(%r, %s, %s)" % (self.name, self.dtype, self.dims)


def _as_record(name, value):
    if isinstance(value, Record):
        if value.name != name:
            value = Record(name, value.dtype, value.dims, raw=value.raw)
        return value
    if _np is not None and isinstance(value, _np.ndarray):
        # floats are stored as f32, integers as i32 unless they are 8 bytes wide
        if value.dtype.kind == "f":
            kind = "f32"
        elif value.dtype.kind in "iu":
            kind = "i64" if value.dtype.itemsize == 8 else "i32"
        else:
            raise Q4OError("record %r: unsupported numpy dtype %s" % (name, value.dtype))
        a = _np.ascontiguousarray(value, dtype=DTYPES[DTYPE_IDS[kind]][1])
        return Record(name, kind, list(a.shape), raw=a.tobytes())
    raise Q4OError("record %r: pass a Record or a numpy array" % (name,))


def dumps(records):
    """bytes of a Q4O1 file; records is a dict (name -> Record or numpy array) or a list of Records."""
    items = list(records.items()) if isinstance(records, dict) else [(r.name, r) for r in records]
    seen = set()
    out = [MAGIC, struct.pack("<I", len(items))]
    for name, value in items:
        r = _as_record(name, value)
        nb = r.name.encode("utf-8")
        if not nb or len(nb) > MAX_NAME:
            raise Q4OError("bad record name %r" % (r.name,))
        if r.name in seen:
            raise Q4OError("duplicate record name %r" % (r.name,))
        if len(r.dims) > MAX_NDIM:
            raise Q4OError("record %r has %d dims (max %d)" % (r.name, len(r.dims), MAX_NDIM))
        seen.add(r.name)
        out.append(struct.pack("<I", len(nb)))
        out.append(nb)
        out.append(struct.pack("<II", DTYPE_IDS[r.dtype], len(r.dims)))
        out.append(struct.pack("<%dQ" % len(r.dims), *r.dims))
        out.append(r.raw)
    return b"".join(out)


def loads(buf):
    """dict name -> Record, in file order; raises Q4OError on a malformed buffer."""
    buf = memoryview(bytes(buf))
    pos = 0

    def need(k, what):
        if len(buf) - pos < k:
            raise Q4OError("truncated file while reading %s" % what)

    need(8, "the header")
    if bytes(buf[0:4]) != MAGIC:
        raise Q4OError("bad magic (not a Q4O1 file)")
    (count,) = struct.unpack_from("<I", buf, 4)
    pos = 8
    if count * 12 > len(buf) - pos:
        raise Q4OError("record count %d does not fit the file" % count)
    out = {}
    for i in range(count):
        need(4, "a name length")
        (nlen,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        if nlen == 0 or nlen > MAX_NAME:
            raise Q4OError("record %d: bad name length %d" % (i, nlen))
        need(nlen, "a name")
        name = bytes(buf[pos:pos + nlen]).decode("utf-8")
        pos += nlen
        need(8, "dtype and ndim")
        dt, ndim = struct.unpack_from("<II", buf, pos)
        pos += 8
        if dt not in DTYPES:
            raise Q4OError("record %r: bad dtype %d" % (name, dt))
        if ndim > MAX_NDIM:
            raise Q4OError("record %r: bad ndim %d" % (name, ndim))
        need(8 * ndim, "dims")
        dims = list(struct.unpack_from("<%dQ" % ndim, buf, pos))
        pos += 8 * ndim
        n = 1
        for d in dims:
            n *= d
        size = n * DTYPES[dt][2]
        need(size, "the data of %r" % name)
        if name in out:
            raise Q4OError("duplicate record name %r" % name)
        out[name] = Record(name, DTYPES[dt][0], dims, raw=buf[pos:pos + size])
        pos += size
    if pos != len(buf):
        raise Q4OError("%d trailing bytes" % (len(buf) - pos))
    return out


def read(path):
    with open(path, "rb") as fp:
        data = fp.read()
    try:
        return loads(data)
    except Q4OError as e:
        raise Q4OError("%s (%s)" % (e, path))


def write(path, records):
    data = dumps(records)
    with open(path, "wb") as fp:
        fp.write(data)


# ---------------------------------------------------------------------------------------------------------------------
# command line

def _np_required():
    if _np is None:
        sys.exit("q4oracle: this command needs numpy")


def cmd_info(args):
    f = read(args.file)
    total = os.path.getsize(args.file)
    print("%s: %d records, %d bytes" % (args.file, len(f), total))
    for r in f.values():
        line = "  %-40s %-4s %-18s" % (r.name, r.dtype, "[" + ", ".join(str(d) for d in r.dims) + "]")
        if args.values:
            vals = r.tolist()[: args.values]
            line += " " + " ".join(("%.6g" % v) if r.dtype == "f32" else str(v) for v in vals)
        print(line)


def max_abs_diff(a, b):
    a = _np.atleast_1d(a).astype(_np.float64)
    b = _np.atleast_1d(b).astype(_np.float64)
    both_inf = _np.isinf(a) & _np.isinf(b) & (_np.sign(a) == _np.sign(b))
    d = _np.abs(a - b)
    d[both_inf] = 0.0
    return float(d.max()) if d.size else 0.0


def cmd_compare(args):
    _np_required()
    fa, fb = read(args.a), read(args.b)
    worst = 0.0
    for name, ra in fa.items():
        if name not in fb:
            print("  %-40s only in %s" % (name, args.a))
            continue
        rb = fb[name]
        if ra.dims != rb.dims or ra.dtype != rb.dtype:
            print("  %-40s shape/type differ: %s %s vs %s %s" % (name, ra.dtype, ra.dims, rb.dtype, rb.dims))
            worst = math.inf
            continue
        d = max_abs_diff(ra.array(), rb.array())
        worst = max(worst, d)
        print("  %-40s max |diff| %.3g" % (name, d))
    for name in fb:
        if name not in fa:
            print("  %-40s only in %s" % (name, args.b))
    print("worst %.3g" % worst)
    return 0 if worst <= args.tol else 1


def _q4o_files(root):
    out = []
    for d, _, files in os.walk(root):
        for fn in files:
            if fn.endswith(".q4o"):
                out.append(os.path.relpath(os.path.join(d, fn), root))
    return sorted(out)


def _diff_files(path_a, path_b):
    """None if the two files have identical bytes, else the max abs diff over their records (inf if they do not
    hold the same records)."""
    with open(path_a, "rb") as x, open(path_b, "rb") as y:
        if x.read() == y.read():
            return None
    if _np is None or not path_a.endswith(".q4o"):
        return math.inf
    fa, fb = read(path_a), read(path_b)
    if list(fa) != list(fb):
        return math.inf
    worst = 0.0
    for name, ra in fa.items():
        rb = fb[name]
        if ra.dims != rb.dims or ra.dtype != rb.dtype:
            return math.inf
        worst = max(worst, max_abs_diff(ra.array(), rb.array()))
    return worst


def cmd_same(args):
    fa, fb = _q4o_files(args.a), _q4o_files(args.b)
    if fa != fb:
        print("different file lists, only in one of them: %s" % sorted(set(fa) ^ set(fb)))
        return 1
    bad = 0
    for rel in fa:
        d = _diff_files(os.path.join(args.a, rel), os.path.join(args.b, rel))
        if d is not None:
            print("  differs: %s (max |diff| %.3g)" % (rel, d))
            bad += 1
    print("%d files, %d differ" % (len(fa), bad))
    return 1 if bad else 0


# records that hold a mask: -inf marks a cell or pool that is not selected
MASK_PREFIXES = ("indexer_sel", "indexer_score")

# batch, decode and chunked logits agree to 1e-4 of the largest logit. With BF16 weights ggml rounds every matmul input
# to BF16, so the last-bit differences of the one-token path (decode.q4o from position 16; 1.3e-6 with the same file
# in F32) flip roundings: q4tiny-conv decode differs from batch by 7.4e-3 at max |logit| 4.03
BATCH_DECODE_TOL = {"q4tiny-conv": 1e-2, "q4tiny-fp8": 1e-2}


def _check_selection(batch, sel_rec):
    """QSA selection of one layer of a one-sequence batch run (cell c holds position c): (ok, detail).

    A token of rank r sees (r+1) div ratio complete pools and a tail of (r+1) mod ratio cells; it keeps the top
    min(complete, n_top) pools by indexer_score plus the tail, and nothing after itself (plan, section 1)."""
    layer = sel_rec.name[len("indexer_sel"):]
    a = sel_rec.array()                                   # [T, n_kv]: 0 = selected, -inf = not
    score = batch["indexer_score" + layer].array()        # [T, n_pool], -inf for pools not visible
    n_top = batch["indexer_top_k" + layer].dims[1]        # [T, n_top]
    T, n_kv = a.shape
    n_pool = score.shape[1]
    if n_kv % n_pool:
        return False, "n_kv %d is not a multiple of n_pool %d" % (n_kv, n_pool)
    ratio = n_kv // n_pool
    bad = []
    n_sel = (a == 0).sum(axis=1)
    fewer = []
    for p in range(T):
        complete, tail = (p + 1) // ratio, (p + 1) % ratio
        want = min(complete, n_top) * ratio + tail
        cells = _np.nonzero(a[p] == 0)[0]
        tail_cells = set(range(p + 1 - tail, p + 1))
        pools = sorted({c // ratio for c in cells if c not in tail_cells})
        vis = _np.isfinite(score[p])
        problems = []
        if n_sel[p] != want:
            problems.append("%d cells selected, %d expected" % (n_sel[p], want))
        if (cells > p).any():
            problems.append("a cell after the token is selected")
        if not tail_cells <= set(cells.tolist()):
            problems.append("the tail is not selected")
        if any(int(((cells >= q * ratio) & (cells < (q + 1) * ratio)).sum()) != ratio for q in pools):
            problems.append("a pool is selected in part")
        if int(vis.sum()) != complete or (complete and not vis[:complete].all()):
            problems.append("visible pools %d, expected %d" % (int(vis.sum()), complete))
        unpicked = [q for q in range(complete) if q not in pools]
        if pools and unpicked and min(score[p, pools]) < max(score[p, unpicked]):
            problems.append("a pool with a lower score is kept over a higher one")
        if problems:
            bad.append("position %d: %s" % (p, "; ".join(problems)))
        if n_sel[p] < p + 1:
            fewer.append(p)
    shown = [q for q in (11, 17, T - 1) if q < T]
    detail = "ratio %d, top %d pools; selected/visible at positions %s: %s" % (
        ratio, n_top, shown, ", ".join("%d/%d" % (n_sel[q], q + 1) for q in shown))
    if fewer:
        detail += "; fewer than visible at %d positions, from position %d on" % (len(fewer), fewer[0])
    else:
        detail += "; every visible cell selected at every position"
    if bad:
        detail += "; " + " | ".join(bad[:3])
    return not bad, detail


def _compare_selection(ref, other, sel_name):
    """QSA selection of one layer in another setting (flash attention, K/V type) against the F32 batch run: the pool
    scores move by rounding, so the kept cells may differ only where the batch run's cut is a near tie, a gap between
    the last kept and the first dropped pool of at most twice the largest score difference: (ok, detail)"""
    layer = sel_name[len("indexer_sel"):]
    sr = ref["indexer_score" + layer].array().astype(_np.float64)
    so = other["indexer_score" + layer].array().astype(_np.float64)
    keep_r, keep_o = ref[sel_name].array() == 0, other[sel_name].array() == 0
    n_top = ref["indexer_top_k" + layer].dims[1]
    vis = _np.isfinite(sr)
    if sr.shape != so.shape or keep_r.shape != keep_o.shape or (vis != _np.isfinite(so)).any():
        return False, "the visible pools differ from the batch run"
    if not vis.any():
        return True, "no visible pool"
    scale = float(_np.abs(sr[vis]).max())
    d = float(_np.abs(sr[vis] - so[vis]).max())
    gap = {}
    for p in range(sr.shape[0]):
        s = _np.sort(sr[p][vis[p]])[::-1]
        if len(s) > n_top:
            gap[p] = float(s[n_top - 1] - s[n_top])
    differ = [p for p in range(keep_r.shape[0]) if (keep_r[p] != keep_o[p]).any()]
    unexplained = [p for p in differ if gap.get(p, math.inf) > 2.0 * d]
    detail = "max |score diff| %.3g (rel. %.3g); kept cells differ at %d/%d positions%s; smallest cut gap %s" % (
        d, d / scale, len(differ), keep_r.shape[0], (" %s" % differ[:6]) if differ else "",
        ("%.3g (rel. %.3g)" % (min(gap.values()), min(gap.values()) / scale)) if gap else "none (no pool dropped)")
    if unexplained:
        detail += "; not a near tie at positions %s" % unexplained[:6]
    return not unexplained, detail


def check_dir(root, quiet=False):
    """the consistency checks of the README; returns (results, failures) with results a list of (name, ok, detail)."""
    _np_required()
    results = []

    def res(name, ok, detail):
        results.append((name, bool(ok), detail))
        if not quiet:
            print("%s %-44s %s" % ("ok  " if ok else "FAIL", name, detail))

    files = _q4o_files(root)
    total = 0
    loaded = {}
    for rel in files:
        total += os.path.getsize(os.path.join(root, rel))
        loaded[rel] = read(os.path.join(root, rel))
    res("files", len(files) > 0, "%d dumps, %d bytes in total" % (len(files), total))

    # NaN anywhere, or an infinity outside the mask records
    nan = []
    inf = []
    n_mask_inf = 0
    for rel, f in loaded.items():
        for r in f.values():
            if r.dtype != "f32":
                continue
            a = r.array()
            if _np.isnan(a).any():
                nan.append("%s:%s" % (rel, r.name))
            n_inf = int(_np.isinf(a).sum())
            if n_inf:
                if r.name.startswith(MASK_PREFIXES) and not _np.isposinf(a).any():
                    n_mask_inf += n_inf
                else:
                    inf.append("%s:%s" % (rel, r.name))
    res("no NaN", not nan, "none" if not nan else ", ".join(nan[:5]))
    res("no Inf outside QSA masks", not inf,
        ("none; %d -inf entries, all in indexer_sel/indexer_score (= not selected)" % n_mask_inf) if not inf
        else ", ".join(inf[:5]))

    variants = sorted({rel.split(os.sep)[0] for rel in files if os.sep in rel})
    for v in variants:
        def get(run):
            return loaded.get(os.path.join(v, run + ".q4o"))

        b, dec, ch = get("batch"), get("decode"), get("chunked")
        if b is not None and dec is not None and ch is not None:
            lb, ld, lc = b["logits"].array(), dec["logits"].array(), ch["logits"].array()
            same_rows = lb.shape == ld.shape == lc.shape
            if same_rows:
                d1, d2, d3 = max_abs_diff(lb, ld), max_abs_diff(lb, lc), max_abs_diff(ld, lc)
                scale = float(_np.abs(lb).max())
                tol = BATCH_DECODE_TOL.get(v, 1e-4)
                ok = max(d1, d2, d3) <= tol * max(1.0, scale)
                res("%s batch/decode/chunked" % v, ok,
                    "max |diff| batch-decode %.3g, batch-chunked %.3g, decode-chunked %.3g (max |logit| %.3g)%s"
                    % (d1, d2, d3, scale, "; BF16 weights: tolerance %g x max |logit|" % tol if v in BATCH_DECODE_TOL
                       else ""))
        for name in dict.fromkeys(n for _, n, _ in OTHER_SETTINGS):
            x = get(name)
            if b is None or x is None:
                continue
            bpos = b["logit_positions"].tolist()
            xpos = x["logit_positions"].tolist()
            ok = all(p in bpos for p in xpos) and x["tokens"].tolist() == b["tokens"].tolist()
            detail = "positions %s not in the batch run" % xpos
            if ok:
                lx = x["logits"].array().astype(_np.float64)
                lb = b["logits"].array()[[bpos.index(p) for p in xpos]].astype(_np.float64)
                d = max_abs_diff(lx, lb)
                detail = "flash_attn %d, type_k %d: max |diff| vs batch %.3g (rel. %.3g), top-1 equal at %d/%d rows " \
                         "(information)" % (x["cfg.flash_attn"].tolist()[0], x["cfg.type_k"].tolist()[0], d,
                                            d / float(_np.abs(lb).max()), int((lx.argmax(1) == lb.argmax(1)).sum()),
                                            len(xpos))
            res("%s %s" % (v, name), ok, detail)
            # the settings run with --intermediates compact also hold the QSA records of every position
            for r in [r for r in x.values() if r.name.startswith("indexer_sel")] if ok else []:
                res("%s %s %s" % (v, name, r.name), *_check_selection(x, r))
                if r.name in b:
                    res("%s %s %s vs batch" % (v, name, r.name), *_compare_selection(b, x, r.name))
        s2 = get("seq2")
        if b is not None and s2 is not None and b["logits"].dims[0] == len(b["tokens"].tolist()):
            lb = b["logits"].array()
            seqs, poss, l2 = s2["seq_ids"].array(), s2["positions"].array(), s2["logits"].array()
            rows = _np.nonzero(seqs == 0)[0]
            d = max_abs_diff(l2[rows], lb[poss[rows]])
            ok_tok = (s2["tokens"].array()[rows] == b["tokens"].array()[poss[rows]]).all()
            res("%s seq2 seq 0 = batch" % v, ok_tok and d <= 1e-4, "%d rows, max |diff| %.3g" % (len(rows), d))
        st = get("state")
        if st is not None:
            d = max_abs_diff(st["logits"].array(), st["logits_continue"].array())
            res("%s state restore = continue" % v, d == 0.0, "max |diff| %.3g over %d steps" % (d, st["logits"].dims[0]))
        # long: the prompt and a second turn in one call; causal, so its first rows follow the batch run
        tol = BATCH_DECODE_TOL.get(v, 1e-4)
        lg = get("long")
        if lg is not None:
            lt, ll = lg["tokens"].tolist(), lg["logits"].array()
            ok = lg["process_sizes"].tolist() == [len(lt)] and lg["positions"].tolist() == list(range(len(lt))) \
                and ll.shape[0] == len(lt)
            detail = "%d tokens in one call" % len(lt)
            if b is not None and b["logits"].dims[0] == len(b["tokens"].tolist()):
                bt, lb = b["tokens"].tolist(), b["logits"].array()
                d = max_abs_diff(ll[:len(bt)], lb)
                ok = ok and lt[:len(bt)] == bt and d <= tol * max(1.0, float(_np.abs(lb).max()))
                detail += "; rows 0..%d (the batch prompt) vs batch: max |diff| %.3g" % (len(bt) - 1, d)
            res("%s long = batch on the prompt" % v, ok, detail)
            for r in [r for r in lg.values() if r.name.startswith("indexer_sel")]:
                res("%s long %s" % (v, r.name), *_check_selection(lg, r))
        # cut: the rows before the cut are the long prompt's, the tail after it equals the run without the cut
        ct = get("cut")
        if ct is not None:
            pos, sizes = ct["positions"].tolist(), ct["process_sizes"].tolist()
            n_before, cut = ct["cut_calls"].tolist()[0], ct["cut_pos"].tolist()[0]
            n_pre = sum(sizes[:n_before])
            lc, ls = ct["logits"].array(), ct["logits_straight"].array()
            ok = 0 < cut < n_pre < len(pos) and pos[:n_pre] == list(range(n_pre)) and \
                pos[n_pre:] == list(range(cut, cut + len(pos) - n_pre)) and lc.shape[0] == len(pos) and \
                ls.shape[0] == len(pos) - n_pre
            d = max_abs_diff(lc[n_pre:], ls) if ok else math.inf
            detail = "cut at %d after %d calls %s (n_rs_seq %d): %d rows after it vs the run without the cut: " \
                     "max |diff| %.3g" % (cut, n_before, sizes[:n_before], ct["cfg.n_rs_seq"].tolist()[0],
                                          len(pos) - n_pre, d)
            ok = ok and d == 0.0
            if ok and lg is not None:
                ll = lg["logits"].array()
                same = ct["tokens"].tolist()[:n_pre] == lg["tokens"].tolist()[:n_pre]
                d = max_abs_diff(lc[:n_pre], ll[:n_pre])
                ok = same and d <= tol * max(1.0, float(_np.abs(ll[:n_pre]).max()))
                detail += "; rows 0..%d vs long: max |diff| %.3g" % (n_pre - 1, d)
            res("%s cut tail = straight" % v, ok, detail)
            # the QSA records of the tail's first call: one indexer_score and one indexer_top_k per QSA layer
            qsa = [r for r in ct.values() if r.name.startswith(("indexer_score-", "indexer_top_k-"))]
            n_first = sizes[n_before] if n_before < len(sizes) else -1
            n_sc = sum(1 for r in qsa if r.name.startswith("indexer_score-"))
            ok = n_sc > 0 and 2 * n_sc == len(qsa) and all(r.array().shape[0] == n_first for r in qsa)
            res("%s cut tail QSA records" % v, ok, "%d layers, %d rows (the tail's first call)" % (n_sc, n_first))
        mt = get("mtp")
        if mt is not None:
            h = mt["mtp_h_in"].array()
            dh = mt["draft_h_in"].array()
            ok = not h[0].any() and h.shape[1] == dh.shape[1]
            detail = "h_in [%d, %d], row 0 zero: %s; %d draft steps, argmax %s" % (
                h.shape[0], h.shape[1], not h[0].any(), dh.shape[0], mt["draft_argmax"].tolist())
            # the rows fed to the MTP head are the trunk's h_nextn of the token before (catch-up) and of the last
            # prompt token (first draft step): compare them with the batch run's h_nextn at the probe positions
            pr = get("batch_probe")
            if pr is not None and "h_nextn" in pr:
                hn = pr["h_nextn"].array()
                n_cmp, d = 0, 0.0
                for i, p in enumerate(pr["probe_positions"].tolist()):
                    fed = h[p + 1] if p + 1 < h.shape[0] else dh[0]
                    d = max(d, max_abs_diff(fed, hn[i]))
                    n_cmp += 1
                ok = ok and d == 0.0
                detail += "; fed rows vs batch h_nextn at %d probe positions: max |diff| %.3g" % (n_cmp, d)
            res("%s mtp inputs" % v, ok, detail)
        pr = get("batch_probe")
        if pr is not None:
            n_probe = len(pr["probe_positions"].tolist())
            bad = [r.name for r in pr.values() if r.name not in ("tokens", "probe_positions") and r.dims[:1] != [n_probe]]
            res("%s batch_probe rows" % v, not bad, "%d records at positions %s%s" % (
                len(pr) - 2, pr["probe_positions"].tolist(), ("; wrong rows: " + ", ".join(bad[:5])) if bad else ""))
        if b is not None and "logit_positions" in b:
            ok = b["logits"].dims[0] == len(b["logit_positions"].tolist())
            src = next((s for s in QUANT_SOURCES if v.startswith(s + "-")), None)
            ref = loaded.get(os.path.join(src, "batch.q4o")) if src else None
            if ok and ref is not None:
                # the quantised copies store the probe rows; the batch run of their source may store every row
                rpos, qpos = ref["logit_positions"].tolist(), b["logit_positions"].tolist()
                ok = all(p in rpos for p in qpos)
                lq = b["logits"].array().astype(_np.float64)
                lr = ref["logits"].array()[[rpos.index(p) for p in qpos if p in rpos]].astype(_np.float64)
                nmse = float(((lq - lr) ** 2).sum() / (lr ** 2).sum()) if ok else math.inf
                top1 = int((lq.argmax(1) == lr.argmax(1)).sum()) if ok else 0
                res("%s vs %s" % (v, src), ok, "NMSE %.3g, top-1 equal at %d/%d rows (information)" % (nmse, top1, lq.shape[0]))
        if b is not None:
            for r in [r for r in b.values() if r.name.startswith("indexer_sel")]:
                res("%s %s" % (v, r.name), *_check_selection(b, r))
    failures = [r for r in results if not r[1]]
    return results, failures


def cmd_check(args):
    results, failures = check_dir(args.dir)
    print("%d checks, %d failed" % (len(results), len(failures)))
    return 1 if failures else 0


# ---------------------------------------------------------------------------------------------------------------------
# regeneration

FULL_RUNS = "batch,decode,chunked,seq2,mtp,state"
# the files whose QSA drops pools also get the 64-token prompt (long) and a cut inside a QSA pool (cut)
QSA_RUNS = FULL_RUNS + ",long,cut"
# variant -> (runs, intermediates); the wide file and its quantised copies store the batch logits at the probes only
VARIANTS = [
    ("q4tiny-full", FULL_RUNS, "compact"),
    ("q4tiny-split", FULL_RUNS, "none"),
    ("q4tiny-sparse", QSA_RUNS, "compact"),
    ("q4tiny-conv", QSA_RUNS, "compact"),    # BF16 with the converter's F32 rules, QSA top_k 8
    ("q4tiny-fp8", FULL_RUNS, "compact"),    # F8_E4M3 PLE table and its scale
]
WIDE_QUANTS = ["Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q2_K", "Q3_K_M", "Q4_K_M", "Q5_K_M", "Q6_K",
               "IQ4_NL", "IQ4_XS", "MXFP4_MOE", "F16", "BF16"]
# llama-quantize copies of the BF16 file q4tiny-conv (tools/qwen4/make_tiny_gguf.py CONV_QUANT_TYPES)
CONV_QUANTS = ["Q8_0", "Q4_K_M", "Q6_K", "IQ4_XS", "Q4_K_M-mix"]
QUANT_SOURCES = {"q4tiny-wide": WIDE_QUANTS, "q4tiny-conv": CONV_QUANTS}
# the other settings of the oracle (plan, section 5): the batch run with flash attention on, and with other K/V cache
# types (a quantised V cache needs flash attention in llama.cpp, so the Q8_0 runs have it on); the logits at the probe
# positions only, saved as <variant>/<name>.q4o. For the two files whose QSA drops pools, also the QSA records of every
# position (--intermediates compact: indexer_score, indexer_top_k, indexer_sel, ...), for the near-tie tolerance per
# setting. The F16 runs keep flash attention off (the plan pins it), so a non-flash-attention F16 cache is the
# reference of the GPU's F16 KV tests; the Q8_0 runs are the closest llama.cpp can give (see the README).
OTHER_SETTINGS = ([
    ("q4tiny-full", "batch_fa", ["--fa"]),
    # probe rows only: these runs keep every visible pool, so their per-op QSA records would be the batch run's
    ("q4tiny-full", "batch_kvf16", ["--kv-type", "f16"]),
    ("q4tiny-full", "batch_kvq8_0", ["--kv-type", "q8_0", "--fa"]),
    ("q4tiny-split", "batch_kvf16", ["--kv-type", "f16"]),  # split has 16-wide heads: llama.cpp refuses a Q8_0 cache
] + [(v, name, extra + ["--intermediates", "compact"])
     for v in ("q4tiny-sparse", "q4tiny-conv")
     for name, extra in (("batch_fa", ["--fa"]), ("batch_kvf16", ["--kv-type", "f16"]),
                         ("batch_kvbf16", ["--kv-type", "bf16"]), ("batch_kvq8_0", ["--kv-type", "q8_0", "--fa"]))] + [
    # q4tiny-fp8 drops pools too (top_k 8), so its KV runs keep the per-position QSA records
    (v, name, extra + ["--intermediates", "compact"])
    for v in ("q4tiny-fp8",)
    for name, extra in (("batch_kvf16", ["--kv-type", "f16"]), ("batch_kvq8_0", ["--kv-type", "q8_0", "--fa"]))
])


def _run(cmd):
    # llama.cpp rotates q, k and v of a quantised cache with a Hadamard matrix by default (llama-kv-cache.cpp, when
    # the head width is a multiple of 64); the engine does not, so pin the rotation off in every run's environment
    # (the oracle itself sets it only for a non-quantised cache, docs/maya-core/GPU_DESIGN.md 4.0)
    env = dict(os.environ, LLAMA_ATTN_ROT_DISABLE="1")
    p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    if p.returncode != 0:
        sys.stdout.write(p.stdout)
        sys.exit("q4oracle: failed: %s" % " ".join(cmd))
    return p.stdout


def _models_used():
    names = [v for v, _, _ in VARIANTS] + ["q4tiny-wide"] + ["q4tiny-wide-" + q for q in WIDE_QUANTS] + ["q4tiny-dense"]
    names += ["q4tiny-conv-" + q for q in CONV_QUANTS]
    return [n + ".gguf" for n in names]


def _check_models(bench, manifest):
    """the GGUFs the dumps are made from must be the ones tests/maya-core/tiny_manifest.json pins: [problems]"""
    import hashlib
    with open(manifest) as fp:
        m = json.load(fp)
    want = {e["file"]: e["sha256"] for e in m["variants"].values()}
    want.update({e["file"]: e["sha256"] for e in m["quantized"]})
    problems = []
    for fn in _models_used():
        path = os.path.join(bench, fn)
        if not os.path.exists(path):
            problems.append("%s is missing (python3 tools/qwen4/make_tiny_gguf.py --out %s --variant all --quantize)"
                            % (path, bench))
            continue
        h = hashlib.sha256()
        with open(path, "rb") as fp:
            for chunk in iter(lambda: fp.read(1 << 20), b""):
                h.update(chunk)
        if fn not in want:
            problems.append("%s is not in %s" % (fn, manifest))
        elif h.hexdigest() != want[fn]:
            problems.append("%s has sha256 %s, the manifest pins %s" % (fn, h.hexdigest(), want[fn]))
    return problems


def _generate_into(args, out, full_out):
    log = []
    base = [args.oracle, "--threads", str(args.threads)]
    for v, runs, inter in VARIANTS:
        model = os.path.join(args.bench, v + ".gguf")
        log.append(_run(base + ["--model", model, "--out", os.path.join(out, v), "--runs", runs,
                                "--intermediates", inter]))
        if full_out and inter != "none":
            log.append(_run(base + ["--model", model, "--out", os.path.join(full_out, v), "--runs", "batch",
                                    "--intermediates", "all"]))
    for v, name, extra in OTHER_SETTINGS:
        with tempfile.TemporaryDirectory() as tmp:
            log.append(_run(base + ["--model", os.path.join(args.bench, v + ".gguf"), "--out", tmp, "--runs", "batch",
                                    "--logit-rows", "probe"] + extra))
            shutil.move(os.path.join(tmp, "batch.q4o"), os.path.join(out, v, name + ".q4o"))
    for q in [None] + WIDE_QUANTS:
        name = "q4tiny-wide" + ("" if q is None else "-" + q)
        log.append(_run(base + ["--model", os.path.join(args.bench, name + ".gguf"), "--out", os.path.join(out, name),
                                "--runs", "batch", "--logit-rows", "probe"]))
    for q in CONV_QUANTS:  # q4tiny-conv itself is in VARIANTS
        name = "q4tiny-conv-" + q
        log.append(_run(base + ["--model", os.path.join(args.bench, name + ".gguf"), "--out", os.path.join(out, name),
                                "--runs", "batch", "--logit-rows", "probe"]))
    log.append(_run(base + ["--model", os.path.join(args.bench, "q4tiny-full.gguf"),
                            "--tokenize", os.path.join(out, "tokenize.json")]))
    log.append(_run(base + ["--model", os.path.join(args.bench, "q4tiny-dense.gguf"), "--smoke"]))
    return "".join(log)


def cmd_generate(args):
    if args.manifest:
        problems = _check_models(args.bench, args.manifest)
        if problems:
            for p in problems:
                print("q4oracle: %s" % p)
            return 1
        print("models: %d GGUFs match the sha256 values of %s" % (len(_models_used()), args.manifest))
    log = _generate_into(args, args.out, args.full_out)
    if args.log:
        with open(args.log, "w") as fp:
            fp.write(log)
    # the oracle's own comparisons (decode/chunked/seq2/state/mtp against the batch run) and the dense smoke run
    for line in log.splitlines():
        if "max |logit diff|" in line or line.startswith(("model:", "smoke:")) or "skipped" in line:
            print(line)
    if args.twice:
        with tempfile.TemporaryDirectory() as tmp:
            _generate_into(args, tmp, None)
            rels = _q4o_files(args.out) + ["tokenize.json"]
            bad = []
            for rel in rels:
                d = _diff_files(os.path.join(args.out, rel), os.path.join(tmp, rel))
                if d is not None:
                    bad.append("%s (max |diff| %.3g)" % (rel, d))
            print("second run: %d files compared byte for byte, %d differ%s" % (
                len(rels), len(bad), (": " + ", ".join(bad)) if bad else ""))
            if bad:
                return 1
    results, failures = check_dir(args.out)
    print("%d checks, %d failed" % (len(results), len(failures)))
    return 1 if failures else 0


def main(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.normpath(os.path.join(here, "..", ".."))
    ap = argparse.ArgumentParser(description="Q4O1 dumps of the qwen4moe llama.cpp oracle")
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("info")
    p.add_argument("file")
    p.add_argument("--values", type=int, default=0)
    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--tol", type=float, default=0.0)
    p = sub.add_parser("same")
    p.add_argument("a")
    p.add_argument("b")
    p = sub.add_parser("check")
    p.add_argument("dir", nargs="?", default=os.path.join(repo, "tests", "maya-core", "oracle"))
    p = sub.add_parser("generate")
    p.add_argument("--oracle", required=True, help="the q4_oracle binary (tools/qwen4/oracle/build.sh)")
    p.add_argument("--bench", default=os.path.join(repo, "bench", "qwen4moe"), help="directory of the tiny GGUFs")
    p.add_argument("--out", default=os.path.join(repo, "tests", "maya-core", "oracle"), help="committed dumps")
    p.add_argument("--full-out", default=os.path.join(repo, "bench", "qwen4moe", "oracle"),
                   help="full dumps (every eval-callback tensor), outside git; '' to skip")
    p.add_argument("--manifest", default=os.path.join(repo, "tests", "maya-core", "tiny_manifest.json"),
                   help="refuse GGUFs whose sha256 differs from this manifest; '' to skip the check")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--twice", action="store_true", help="run everything a second time and require identical bytes")
    p.add_argument("--log", help="write the oracle output here")
    args = ap.parse_args(argv)
    if args.cmd == "info":
        cmd_info(args)
        return 0
    if args.cmd == "compare":
        return cmd_compare(args)
    if args.cmd == "same":
        return cmd_same(args)
    if args.cmd == "check":
        return cmd_check(args)
    if args.cmd == "generate":
        return cmd_generate(args)
    ap.print_help()
    return 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BrokenPipeError:
        # the reader stopped early (q4oracle.py info FILE | head): no traceback, and no second error at exit
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(1)
