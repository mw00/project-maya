#!/usr/bin/env python3
# Project Maya - qwen4moe
#
# tools/qwen4/golden.py - the quality gate of every Qwen4 quant: one reference of the model's own next-token
# probabilities, made once with llama.cpp on a reference GGUF, and the target and KL scores of any run against it.
#
# Specification of the model and of the token stream: llama.cpp PR #33626 (commit c1ba741d), MIT.
#
# WHAT THE REFERENCE IS
#   tools/qwen4/golden_prompts.json holds the fixed corpus: 36 prompts (chat, code, maths, multilingual, tool calls,
#   long documents) of the same length, 322 token ids each. For every prompt the reference keeps, at each scored
#   position (n_ctx // 2 .. n_ctx - 2, 160 of them, each one scored against the token that follows it):
#     * the 128 most likely token ids, from the highest log probability down (and by the lower id at a tie), and
#     * their log probabilities as float32, and
#     * the tail: the probability mass outside those 128 ids (1 - the sum of the 128).
#   The log probabilities are computed in double from the float32 logits of the reference GGUF (Q8_0 or
#   UD-Q8_K_XL), so the reference itself adds no quantisation to the rows. The reference also holds the 36 x 322
#   frozen token ids themselves, so score can refuse a run that fed a different stream. 36 x 160 x 128 entries are
#   about 5.9 MB: one file that travels with the release notes.
#
# WHAT A SCORE IS
#   A run (maya-qwen4moe on a quantised GGUF, on any backend) feeds the same token ids in, teacher-forced: its
#   --kld / --kld-save modes read the corpus in the reference file's chunk layout (the "_logits_" layout that
#   --kl-divergence-base writes) and save one row of log probabilities per scored position. score compares the run's
#   chunk tokens with the reference's frozen ids (and make-ref the oracle's prompt_tokens with the corpus) and
#   refuses a run of another stream rather than publishing rows aligned by position alone. Alternatively the raw
#   float32 rows of an oracle run (tools/qwen4/oracle, --prompt-ids) score the same way. Against the reference's
#   128 ids the tool computes per position:
#     top1  the run's most likely token (its whole row's argmax) is the reference's most likely token, and
#     kl    KL(reference || run) over the 128 ids plus one bucket for what is left of both rows:
#           sum p_ref(log p_ref - log p_run) over the 128 + p_tail(log p_tail - log p_run_tail).
#   The report (JSON) carries both per prompt, per kind and over the whole corpus, with the median, p99 and max
#   KL. The KL is the number that does not saturate (top-1 agreement says nothing below the tie rate); both are
#   what the model picker and the quant's release notes quote.
#
# COMMANDS (tools/qwen4/golden.md runs them on the machine that holds the file)
#   prepare    tokenize the corpus' texts into the fixed ids, once, with the reference model's tokenizer
#   make-ref   the raw rows of the reference GGUF -> the reference golden file (.golden)
#   make-kld   the same rows -> the "_logits_" file that maya-qwen4moe's --kld reads
#   run        maya-qwen4moe --kld <ref.kld> --kld-save <cand.kld>: one quant, teacher-forced
#   score      the reference golden against the run's rows -> the JSON report
#   info       what a golden file holds
#
# Not imported by the engine, not linked into it: this is the measurement tool of the gate, outside the clean-room
# set of the engine's own code (docs/QWEN4MOE_PLAN.md section 4).
#
# Determinism: the same inputs give the same bytes (the container has no timestamps, the JSON is sorted).

import argparse
import hashlib
import json
import math
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q4oracle  # noqa: E402  the Q4O1 dump reader (the oracle's output), a clean-set module of the same folder

GOLDEN_MAGIC = b"Q4GL"
GOLDEN_VERSION = 2
KLD_MAGIC = b"_logits_"
TOP = 128
EPS = 1e-30


class GoldenError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------------------------------
# the corpus

def scored_positions(n_ctx):
    """The positions of a chunk that a "_logits_" file scores: n_ctx // 2 .. n_ctx - 2 (n_ctx - 1 - n_ctx // 2 of them)."""
    return list(range(n_ctx // 2, n_ctx - 1))


def load_corpus(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(d, dict):
        raise GoldenError("%s: not a corpus (a JSON object)" % path)
    n_ctx = d.get("n_ctx")
    if not isinstance(n_ctx, int) or n_ctx < 4:
        raise GoldenError("%s: n_ctx must be an integer of 4 or more" % path)
    prompts = d.get("prompts")
    if not isinstance(prompts, list) or not prompts:
        raise GoldenError("%s: no prompts" % path)
    seen = set()
    for i, p in enumerate(prompts):
        if not isinstance(p, dict) or not isinstance(p.get("name"), str) or not p["name"]:
            raise GoldenError("%s: prompt %d has no name" % (path, i))
        if p["name"] in seen:
            raise GoldenError("%s: the prompt name %s is used twice" % (path, p["name"]))
        seen.add(p["name"])
        for c in p["name"]:
            if not (c.isalnum() or c in "_-"):
                raise GoldenError("%s: prompt name %s: letters, digits, '_' and '-' only" % (path, p["name"]))
        if "ids" in p:
            ids = p["ids"]
            if not isinstance(ids, list) or len(ids) != n_ctx:
                raise GoldenError("%s: prompt %s holds %s ids, the corpus' n_ctx is %d"
                                  % (path, p["name"], len(ids) if isinstance(ids, list) else "no", n_ctx))
            for t in ids:
                if not isinstance(t, int) or t < 0:
                    raise GoldenError("%s: prompt %s holds the id %r" % (path, p["name"], t))
        elif not isinstance(p.get("text"), str):
            raise GoldenError("%s: prompt %s has neither ids nor text" % (path, p["name"]))
    return d


def parse_ids(text):
    """The token ids in a tokenizer's output: integers separated by commas, brackets and / or white space."""
    out = []
    for tok in text.replace("[", " ").replace("]", " ").replace(",", " ").split():
        try:
            out.append(int(tok))
        except ValueError:
            raise GoldenError("a tokenizer printed %r, which is not a token id" % tok)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# the arithmetic: a row of logits -> (its top ids, their log probabilities, the tail's mass)

def log_softmax(rows):
    x = np.asarray(rows, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
    if not np.all(np.isfinite(x)):
        raise GoldenError("a row of logits is not finite (NaN or infinity)")
    m = x.max(axis=1, keepdims=True)
    z = np.log(np.exp(x - m).sum(axis=1, keepdims=True)) + m
    return x - z


def reduce_logp(lp, top=TOP):
    """[n, vocab] log probabilities -> (ids int32 [n, top], logp float32 [n, top], tail float32 [n]).

    The ids go from the highest log probability down and, at a tie, by the lower id. The k-th value itself is
    a tie group the partition cuts arbitrarily, so every id strictly above it is taken first and the rest of the
    slots are filled from the tied ids in ascending order: the same row gives the same ids on any numpy and any
    platform."""
    lp = np.asarray(lp, dtype=np.float64)
    if lp.ndim == 1:
        lp = lp[None, :]
    n, v = lp.shape
    k = min(top, v)
    ids = np.empty((n, k), dtype=np.int32)
    val = np.empty((n, k), dtype=np.float64)
    for i in range(n):
        row = lp[i]
        kth = np.partition(row, v - k)[v - k]  # the k-th highest log probability
        sel = np.flatnonzero(row > kth)        # at most k - 1 ids, all above the cut
        if sel.size < k:
            sel = np.concatenate((sel, np.flatnonzero(row == kth)[:k - sel.size]))
        ids[i] = sel[np.lexsort((sel, -row[sel]))]
        val[i] = row[ids[i]]
    tail = 1.0 - np.exp(val).sum(axis=1)
    tail = np.maximum(tail, 0.0)
    return ids, val.astype(np.float32), tail.astype(np.float32)


def reduce_rows(rows, top=TOP):
    """[n, vocab] logits -> the same, through their log probabilities."""
    return reduce_logp(log_softmax(rows), top)


def position_kl(ref_ids, ref_logp, ref_tail, cand_logp):
    """KL(reference || candidate) over the reference's top ids plus one tail bucket, in double."""
    p = np.exp(ref_logp)
    lc = cand_logp[ref_ids].astype(np.float64)
    keep = p > 0.0
    kl = float(np.sum(p[keep] * (ref_logp[keep] - lc[keep])))
    if ref_tail > 0.0:
        tail_cand = 1.0 - float(np.exp(lc).sum())
        tail_cand = max(tail_cand, EPS)
        kl += float(ref_tail) * (math.log(float(ref_tail)) - math.log(tail_cand))
    return kl


# ---------------------------------------------------------------------------------------------------------------------
# the golden container: b"Q4GL", u32 version, u32 header length, the header (JSON, sorted), then the arrays

def write_golden(path, meta, arrays):
    order = sorted(arrays)
    head = {"meta": meta,
            "arrays": [{"name": k, "dtype": np.dtype(arrays[k].dtype).newbyteorder("<").str,
                        "shape": [int(d) for d in np.shape(arrays[k])]} for k in order]}
    hb = json.dumps(head, sort_keys=True, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(GOLDEN_MAGIC)
        f.write(struct.pack("<II", GOLDEN_VERSION, len(hb)))
        f.write(hb)
        for k in order:
            f.write(np.ascontiguousarray(arrays[k]).astype(np.dtype(arrays[k].dtype).newbyteorder("<")).tobytes())


def read_golden(path):
    with open(path, "rb") as f:
        if f.read(4) != GOLDEN_MAGIC:
            raise GoldenError("%s: not a golden file (no Q4GL header)" % path)
        ver, n = struct.unpack("<II", f.read(8))
        if ver != GOLDEN_VERSION:
            raise GoldenError("%s: golden version %d, this tool reads %d" % (path, ver, GOLDEN_VERSION))
        head = json.loads(f.read(n).decode("utf-8"))
        arrays = {}
        for d in head["arrays"]:
            dt = np.dtype(d["dtype"])
            count = int(np.prod(d["shape"])) if d["shape"] else 1
            buf = f.read(count * dt.itemsize)
            if len(buf) != count * dt.itemsize:
                raise GoldenError("%s: cut short in %s" % (path, d["name"]))
            arrays[d["name"]] = np.frombuffer(buf, dtype=dt).reshape(d["shape"])
    return head["meta"], arrays


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_digest(path):
    """sha256 of a file, or of the files of a directory in name order (their names and their sha256s)."""
    p = Path(path)
    if p.is_file():
        return sha256_file(p)
    h = hashlib.sha256()
    for f in sorted(x for x in p.rglob("*") if x.is_file()):
        h.update(f.relative_to(p).as_posix().encode("utf-8") + b"\0" + sha256_file(f).encode("ascii") + b"\n")
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------------------
# the "_logits_" reference file: char[8] "_logits_", i32 n_ctx, i32 n_vocab, i32 n_chunk, the chunks' tokens,
# then n_ctx - 1 - n_ctx // 2 rows a chunk of (f32 scale, f32 min, one u16 a vocabulary entry: log p = min + scale q)

def kld_nv(n_vocab):
    return 2 * ((n_vocab + 1) // 2) + 4  # the row's u16 count, the scale and the min's halves included


def kld_header(path):
    with open(path, "rb") as f:
        if f.read(8) != KLD_MAGIC:
            raise GoldenError("%s: not a reference logits file (no \"_logits_\" header)" % path)
        n_ctx, n_vocab, n_chunk = struct.unpack("<iii", f.read(12))
        if n_ctx < 4 or n_vocab < 1 or n_chunk < 1:
            raise GoldenError("%s: its header says %d positions, %d logits, %d chunks"
                              % (path, n_ctx, n_vocab, n_chunk))
        tokens = np.frombuffer(f.read(n_chunk * n_ctx * 4), dtype="<i4").reshape(n_chunk, n_ctx)
        if tokens.size != n_chunk * n_ctx:
            raise GoldenError("%s: cut short in its tokens" % path)
    return n_ctx, n_vocab, n_chunk, tokens


def iter_kld(path, chunks=0):
    """Yields (chunk, row, log-probabilities float32 [n_vocab]) for every row the file holds."""
    n_ctx, n_vocab, n_chunk, _ = kld_header(path)
    nrow = n_ctx - 1 - n_ctx // 2
    nv = kld_nv(n_vocab)
    want = n_chunk if chunks <= 0 else min(chunks, n_chunk)
    with open(path, "rb") as f:
        f.seek(8 + 12 + n_chunk * n_ctx * 4)
        for c in range(want):
            for r in range(nrow):
                row = f.read(nv * 2)
                if len(row) != nv * 2:
                    raise GoldenError("%s: cut short in a chunk's rows" % path)
                hd = np.frombuffer(row[:8], dtype="<f4")
                q = np.frombuffer(row[8:], dtype="<u2")[:n_vocab]
                yield c, r, (hd[1] + hd[0] * q.astype(np.float32)).astype(np.float32)


def write_kld(path, ids_chunks, logp_of):
    """ids_chunks: one list of n_ctx ids a chunk; logp_of(chunk, row) -> the row's log probabilities (n_vocab)."""
    n_chunk = len(ids_chunks)
    n_ctx = len(ids_chunks[0])
    for ids in ids_chunks:
        if len(ids) != n_ctx:
            raise GoldenError("the chunks must hold the same number of ids (%d and %d)" % (n_ctx, len(ids)))
    nrow = n_ctx - 1 - n_ctx // 2
    if nrow < 1:
        raise GoldenError("n_ctx %d scores no row (4 or more)" % n_ctx)
    first = np.asarray(logp_of(0, 0), dtype=np.float64)  # the header needs the vocabulary, which a row gives
    n_vocab = int(first.size)
    pad = kld_nv(n_vocab) - 4 - n_vocab  # an odd vocabulary pads its row with one u16
    with open(path, "wb") as f:
        f.write(KLD_MAGIC + struct.pack("<iii", n_ctx, n_vocab, n_chunk))
        f.write(np.asarray(ids_chunks, dtype="<i4").tobytes())
        for c in range(n_chunk):
            for r in range(nrow):
                lp = first if (c == 0 and r == 0) else np.asarray(logp_of(c, r), dtype=np.float64)
                if lp.size != n_vocab:
                    raise GoldenError("chunk %d row %d holds %d logits, the first row %d" % (c, r, lp.size, n_vocab))
                mn, scale, q = quantize_row(lp)
                f.write(struct.pack("<ff", float(scale), float(mn)))
                f.write(q.astype("<u2").tobytes())
                f.write(b"\0\0" * pad)


def quantize_row(lp):
    """A row of log probabilities in the file's layout: min, scale = (max - min) / 65535, round half away from zero."""
    lo = float(lp.min())
    hi = float(lp.max())
    mn = np.float32(lo)
    scale = np.float32((hi - lo) / 65535.0) if hi > lo else np.float32(0.0)
    if scale > 0.0:
        t = (lp.astype(np.float64) - float(mn)) / float(scale)
        q = np.floor(np.clip(t, 0.0, 65535.0) + 0.5).astype(np.uint16)
    else:
        q = np.zeros(lp.size, dtype=np.uint16)
    return mn, scale, q


# ---------------------------------------------------------------------------------------------------------------------
# the rows of a run: an oracle directory (NAME/forced_PPPP.f32, or NAME.q4o with a logits record) or a _logits_ file

def ids_mismatch(got, want):
    """None when the two id sequences agree, else the first difference in words (never the whole stream)."""
    if len(got) != len(want):
        return "%d tokens against %d frozen ids" % (len(got), len(want))
    for k, (g, w) in enumerate(zip(got, want)):
        if int(g) != int(w):
            return "token %d at position %d against %d" % (int(g), k, int(w))
    return None


def check_oracle_ids(q, f, name, expect):
    """Refuse an oracle dump whose prompt tokens are not the frozen ids: the teacher forcing must be the same stream."""
    if "prompt_tokens" in f:
        got = f["prompt_tokens"].array().astype(np.int64).tolist()
    elif "tokens" in f:  # a fixed-prompt dump holds its prompt in tokens (a greedy run's continuation follows)
        got = f["tokens"].array().astype(np.int64).tolist()[:len(expect)]
    else:
        raise GoldenError("%s: no prompt_tokens record: cannot check that it fed the frozen ids" % q)
    bad = ids_mismatch(got, expect)
    if bad:
        raise GoldenError("%s: the oracle fed the prompt %s %s; the corpus has different frozen ids (a prompt set "
                          "re-tokenized since the rows were made?)" % (q, name, bad))


def check_chunk_ids(path, tokens, names, frozen):
    """Refuse a _logits_ file whose chunk tokens are not the frozen ids."""
    for c, name in enumerate(names[:len(tokens)]):
        want = frozen.get(name)
        if want is None:
            continue
        bad = ids_mismatch(tokens[c].astype(np.int64).tolist(), want)
        if bad:
            raise GoldenError("%s: chunk %d (%s) fed %s; the frozen ids differ (a prompt set re-tokenized since the "
                              "reference was made?)" % (path, c, name, bad))


def oracle_prompt_rows(root, name, positions, expect_ids=None):
    """{position: float32 logits} for the positions the run holds, from DIR/NAME/ or DIR/NAME.q4o.

    With expect_ids, the dump's own prompt tokens are compared with them (the dump is opened when the rows come from
    the forced directory, so the stream is checked even then)."""
    root = Path(root)
    d = root / name
    rows = {}
    if d.is_dir():
        for p in d.glob("forced_*.f32"):
            try:
                pos = int(p.stem.split("_", 1)[1])
            except (IndexError, ValueError):
                continue
            if pos in positions:
                rows[pos] = np.fromfile(p, dtype="<f4")
    if rows:
        if expect_ids is not None:
            q = root / (name + ".q4o")
            if not q.is_file():
                raise GoldenError("%s: no %s.q4o: cannot check that its forced rows fed the frozen ids"
                                  % (root, name))
            check_oracle_ids(q, q4oracle.read(str(q)), name, expect_ids)
        return rows
    q = root / (name + ".q4o")
    if not q.is_file():
        raise GoldenError("%s: neither %s/ with forced rows nor %s" % (root, name, q.name))
    f = q4oracle.read(str(q))
    if expect_ids is not None:
        check_oracle_ids(q, f, name, expect_ids)
    if "logits" not in f:
        raise GoldenError("%s: no logits record (a forced run without --logit-rows writes none)" % q)
    logits = f["logits"].array()
    pos = f["logit_positions"].array().tolist() if "logit_positions" in f else list(range(logits.shape[0]))
    for i, p in enumerate(pos):
        if p in positions:
            rows[int(p)] = np.ascontiguousarray(logits[i], dtype="<f4")
    return rows


def collect_rows(source, prompts, positions, frozen=None):
    """(n_vocab, {prompt name: {position: the row's log probabilities float32}}) from an oracle directory or a
    _logits_ file. An oracle's rows are logits and are turned into log probabilities; a _logits_ file's already are.
    With frozen (name -> the corpus' ids), the source's own tokens are compared with them."""
    names = [p["name"] for p in prompts]
    want = set(positions)
    out = {}
    n_vocab = None
    if source["kind"] == "kld":
        n_ctx, n_vocab, n_chunk, tokens = kld_header(source["path"])
        if n_chunk != len(names):
            raise GoldenError("%s holds %d chunks, the corpus %d prompts" % (source["path"], n_chunk, len(names)))
        if frozen is not None:
            check_chunk_ids(source["path"], tokens, names, frozen)
        for c, r, lp in iter_kld(source["path"]):
            pos = n_ctx // 2 + r
            if pos in want:
                out.setdefault(names[c], {})[pos] = lp
    else:
        for p in prompts:
            rows = oracle_prompt_rows(source["path"], p["name"], want,
                                      None if frozen is None else frozen.get(p["name"]))
            if rows:
                out[p["name"]] = {q: log_softmax(row)[0] for q, row in rows.items()}
    if not out:
        raise GoldenError("%s: no rows for the corpus' prompts" % source["path"])
    for name in names:
        if name not in out:
            raise GoldenError("%s: no rows for the prompt %s" % (source["path"], name))
        for pos in positions:
            if pos not in out[name]:
                raise GoldenError("%s: the prompt %s has no row for the position %d" % (source["path"], name, pos))
        for pos, row in out[name].items():
            if n_vocab is None:
                n_vocab = row.size
            if row.size != n_vocab:
                raise GoldenError("%s: the prompt %s holds %d logits a row, others %d"
                                  % (source["path"], name, row.size, n_vocab))
            if not np.all(np.isfinite(row)):
                raise GoldenError("%s: the prompt %s has a non-finite row at position %d" % (source["path"], name, pos))
    return int(n_vocab), out


# ---------------------------------------------------------------------------------------------------------------------
# statistics

def stats(kls, same, n):
    if n == 0:
        return {"positions": 0, "top1": 0.0, "kl": 0.0, "kl_median": 0.0, "kl_p99": 0.0, "kl_max": 0.0}
    a = np.sort(np.asarray(kls, dtype=np.float64))
    p99 = float(a[min(int(a.size * 0.99), a.size - 1)])  # the engine's --kld takes the same index
    return {"positions": int(n), "top1": same / float(n), "kl": float(a.mean()),
            "kl_median": float(a[a.size // 2]), "kl_p99": p99, "kl_max": float(a[-1])}


# ---------------------------------------------------------------------------------------------------------------------
# the commands

def cmd_prepare(a):
    corpus = load_corpus(a.corpus)
    n_ctx = corpus["n_ctx"]
    prompts = []
    short = []
    for p in corpus["prompts"]:
        r = subprocess.run(a.tokenize, shell=True, input=p["text"].encode("utf-8"),
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if r.returncode != 0:
            raise GoldenError("the tokenizer failed on %s: %s" % (p["name"], r.stderr.decode("utf-8", "replace").strip()))
        ids = parse_ids(r.stdout.decode("utf-8", "replace"))
        if len(ids) < n_ctx:
            short.append((p["name"], len(ids)))
        q = dict(p)
        q["ids"] = ids[-n_ctx:]  # the last n_ctx ids: the corpus' prompts end on the turn the model is to answer
        q["tokens"] = len(ids)
        prompts.append(q)
    if short:
        raise GoldenError("these prompts are shorter than n_ctx %d tokens: %s"
                          % (n_ctx, ", ".join("%s %d" % s for s in short)))
    corpus["prompts"] = prompts
    corpus["tokenized"] = a.tokenize
    Path(a.out).write_text(json.dumps(corpus, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print("wrote %s: %d prompts of %d ids (the shortest was %d tokens)"
          % (a.out, len(prompts), n_ctx, min(p["tokens"] for p in prompts)))


def cmd_make_ref(a):
    corpus = load_corpus(a.corpus)
    n_ctx = corpus["n_ctx"]
    positions = scored_positions(n_ctx)
    frozen = {}
    for p in corpus["prompts"]:
        if "ids" not in p:
            raise GoldenError("%s: the prompt %s has no ids yet: run prepare first" % (a.corpus, p["name"]))
        frozen[p["name"]] = [int(t) for t in p["ids"]]
    source = {"kind": "kld", "path": a.kld} if a.kld else {"kind": "dir", "path": a.rows}
    n_vocab, rows = collect_rows(source, corpus["prompts"], positions, frozen)
    top = min(int(a.top), n_vocab)
    ids, logp, tail = [], [], []
    prompt_of, pos_of = [], []
    for i, p in enumerate(corpus["prompts"]):
        block = np.stack([rows[p["name"]][q] for q in positions])
        bi, bl, bt = reduce_logp(block, top)
        ids.append(bi)
        logp.append(bl)
        tail.append(bt)
        prompt_of += [i] * len(positions)
        pos_of += positions
    corpus_ids = np.asarray([frozen[p["name"]] for p in corpus["prompts"]], dtype="<i4")
    ids_sha = hashlib.sha256(corpus_ids.tobytes()).hexdigest()
    meta = {"format": "qwen4-golden", "version": 2, "top": top, "n_ctx": n_ctx, "n_vocab": n_vocab,
            "corpus": corpus.get("name", ""), "positions": len(positions), "first_position": positions[0],
            "source": ("kld" if a.kld else "rows"), "ids_sha256": ids_sha,
            "prompts": [{"name": p["name"], "kind": p.get("kind", "")} for p in corpus["prompts"]]}
    arrays = {"ids": np.concatenate(ids), "logp": np.concatenate(logp), "tail": np.concatenate(tail),
              "prompt": np.asarray(prompt_of, dtype=np.int32), "pos": np.asarray(pos_of, dtype=np.int32),
              "corpus_ids": corpus_ids}
    write_golden(a.out, meta, arrays)
    t = float(np.mean(arrays["tail"]))
    print("wrote %s: %d prompts, %d positions x %d ids, vocabulary %d, mean tail mass %.3g (%.1f MB)"
          % (a.out, len(corpus["prompts"]), len(positions), top, n_vocab, t, Path(a.out).stat().st_size / 1e6))
    if t > 0.01:
        print("note: with %d ids kept the reference leaves %.3g of the mass outside them; the KL then leaves out "
              "that part of the distribution and understates it (a 151k vocabulary gives about 1e-5)" % (top, t))


def cmd_make_kld(a):
    corpus = load_corpus(a.corpus)
    n_ctx = corpus["n_ctx"]
    positions = scored_positions(n_ctx)
    if not all("ids" in p for p in corpus["prompts"]):
        raise GoldenError("%s has no ids yet: run prepare first" % a.corpus)
    source = {"kind": "kld", "path": a.kld} if a.kld else {"kind": "dir", "path": a.rows}
    names = [p["name"] for p in corpus["prompts"]]
    frozen = {p["name"]: [int(t) for t in p["ids"]] for p in corpus["prompts"]}
    n_vocab, rows = collect_rows(source, corpus["prompts"], positions, frozen)
    ids_chunks = [p["ids"] for p in corpus["prompts"]]
    write_kld(a.out, ids_chunks, lambda c, r: rows[names[c]][positions[r]])
    print("wrote %s: %d chunks of %d ids, %d rows a chunk, vocabulary %d (%.1f MB)"
          % (a.out, len(names), n_ctx, len(positions), n_vocab, Path(a.out).stat().st_size / 1e6))


def cmd_run(a):
    cmd = [a.engine, "--model", a.model, "--kld", a.ref, "--kld-save", a.out] + list(a.engine_arg or [])
    print("$ " + " ".join(cmd))
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    sys.stdout.write(r.stderr.decode("utf-8", "replace"))
    sys.stdout.write(r.stdout.decode("utf-8", "replace"))
    if r.returncode != 0:
        raise GoldenError("%s exited with %d" % (a.engine, r.returncode))
    if not Path(a.out).is_file():
        raise GoldenError("%s wrote no %s" % (a.engine, a.out))
    print("wrote %s (%.1f MB)" % (a.out, Path(a.out).stat().st_size / 1e6))


def cmd_score(a):
    meta, arr = read_golden(a.golden)
    names = [p["name"] for p in meta["prompts"]]
    kinds = [p.get("kind", "") for p in meta["prompts"]]
    n_ctx, n_vocab, top = int(meta["n_ctx"]), int(meta["n_vocab"]), int(meta["top"])
    npos = int(arr["pos"].size)
    if "corpus_ids" not in arr:
        raise GoldenError("%s: no frozen corpus ids (a golden of the older format); remake it with make-ref" % a.golden)
    corpus_ids = np.ascontiguousarray(arr["corpus_ids"])
    if corpus_ids.shape != (len(names), n_ctx):
        raise GoldenError("%s: holds corpus ids of shape %s, %d prompts of n_ctx %d"
                          % (a.golden, list(corpus_ids.shape), len(names), n_ctx))
    if meta.get("ids_sha256") and hashlib.sha256(corpus_ids.astype("<i4").tobytes()).hexdigest() != meta["ids_sha256"]:
        raise GoldenError("%s: its frozen ids do not hash to the ids_sha256 it records (a damaged file)" % a.golden)
    frozen = {names[i]: corpus_ids[i].astype(np.int64).tolist() for i in range(len(names))}
    where = {}
    for i in range(npos):
        where[(int(arr["prompt"][i]), int(arr["pos"][i]))] = i
    kls = [[] for _ in names]
    same = [0] * len(names)
    seen = [0] * len(names)
    extra = 0
    tail_mass = 0.0
    if a.cand_kld:
        c_ctx, c_vocab, c_chunk, c_tokens = kld_header(a.cand_kld)
        if c_ctx != n_ctx:
            raise GoldenError("%s scores %d positions, the reference %d" % (a.cand_kld, c_ctx, n_ctx))
        if c_vocab != n_vocab:
            raise GoldenError("%s holds %d logits a row, the reference %d" % (a.cand_kld, c_vocab, n_vocab))
        if c_chunk > len(names):
            raise GoldenError("%s holds %d chunks, the reference %d prompts" % (a.cand_kld, c_chunk, len(names)))
        check_chunk_ids(a.cand_kld, c_tokens, names, frozen)
        rows = ((c, n_ctx // 2 + r, lp) for c, r, lp in iter_kld(a.cand_kld))
        label_default = Path(a.cand_kld).stem
    else:
        per = {}
        for i, name in enumerate(names):
            per[name] = oracle_prompt_rows(a.rows, name, set(int(q) for q in arr["pos"][arr["prompt"] == i]),
                                           frozen[name])
        rows = ((i, pos, log_softmax(row)[0]) for i, name in enumerate(names)
                for pos, row in sorted(per[name].items()))
        label_default = Path(a.rows).name
    for p, pos, lp in rows:
        i = where.get((p, pos))
        if i is None:
            extra += 1
            continue
        if lp.size != n_vocab:
            raise GoldenError("a row holds %d logits, the reference %d" % (lp.size, n_vocab))
        kls[p].append(position_kl(arr["ids"][i], arr["logp"][i].astype(np.float64), float(arr["tail"][i]), lp))
        same[p] += 1 if int(np.argmax(lp)) == int(arr["ids"][i, 0]) else 0
        seen[p] += 1
        tail_mass += float(arr["tail"][i])
    total = sum(seen)
    unscored = npos - total
    if unscored and not a.allow_subset:
        raise GoldenError("%d reference positions have no row in the run (a different corpus or length? "
                          "--allow-subset scores the positions both hold)" % unscored)
    if total == 0:
        raise GoldenError("no position of the reference has a row in the run")
    per_prompt = []
    for i, name in enumerate(names):
        s = stats(kls[i], same[i], seen[i])
        s["name"] = name
        s["kind"] = kinds[i]
        per_prompt.append(s)
    overall = stats([k for block in kls for k in block], sum(same), total)
    overall["tail_mass"] = tail_mass / float(total)
    per_kind = {}
    for kind in sorted(set(kinds)):
        ids = [i for i, k in enumerate(kinds) if k == kind]
        s = stats([k for i in ids for k in kls[i]], sum(same[i] for i in ids), sum(seen[i] for i in ids))
        s["prompts"] = len(ids)
        per_kind[kind] = s
    notes = []
    if overall["tail_mass"] > 0.01:
        notes.append("the reference's mean tail mass is %.3g: with %d ids kept, the KL leaves that mass out and "
                     "understates the tail" % (overall["tail_mass"], top))
    report = {"tool": "tools/qwen4/golden.py", "version": 1,
              "reference": {"file": Path(a.golden).name, "sha256": source_digest(a.golden),
                            "corpus": meta.get("corpus", ""), "prompts": len(names),
                            "positions_per_prompt": int(meta["positions"]), "top": top, "n_ctx": n_ctx,
                            "n_vocab": n_vocab, "ids_sha256": meta.get("ids_sha256", "")},
              "candidate": {"label": a.label or label_default,
                            "file": Path(a.cand_kld or a.rows).name,
                            "sha256": source_digest(a.cand_kld or a.rows),
                            "source": "kld" if a.cand_kld else "rows",
                            "positions": total, "unscored": unscored, "extra_rows": extra},
              "overall": overall, "kinds": per_kind, "prompts": per_prompt, "notes": notes}
    text = json.dumps(report, indent=1, sort_keys=True) + "\n"
    if a.report:
        Path(a.report).write_text(text, encoding="utf-8")
    print("%-24s %6s %8s %10s %10s %10s %10s"
          % ("prompt", "pos", "top1", "kl", "median", "p99", "max"))
    for s in per_prompt:
        print("%-24s %6d %7.3f%% %10.5f %10.5f %10.5f %10.5f"
              % (s["name"], s["positions"], 100.0 * s["top1"], s["kl"], s["kl_median"], s["kl_p99"], s["kl_max"]))
    print("%-24s %6d %7.3f%% %10.5f %10.5f %10.5f %10.5f"
          % ("ALL", overall["positions"], 100.0 * overall["top1"], overall["kl"], overall["kl_median"],
             overall["kl_p99"], overall["kl_max"]))
    print("top1 %.3f%%, KL mean %.5f median %.5f p99 %.5f max %.5f over %d positions (mean tail mass %.3g)"
          % (100.0 * overall["top1"], overall["kl"], overall["kl_median"], overall["kl_p99"], overall["kl_max"],
             overall["positions"], overall["tail_mass"]))
    if a.report:
        print("wrote %s" % a.report)


def cmd_info(a):
    meta, arr = read_golden(a.golden)
    print("golden: %d prompts, %d positions (%d a prompt), top %d, n_ctx %d, vocabulary %d, corpus %s"
          % (len(meta["prompts"]), arr["pos"].size, meta["positions"], meta["top"], meta["n_ctx"],
             meta["n_vocab"], meta.get("corpus", "")))
    print("positions %d..%d, mean tail mass %.4g, sha256 %s"
          % (int(arr["pos"].min()), int(arr["pos"].max()), float(arr["tail"].mean()), source_digest(a.golden)))
    for p in meta["prompts"]:
        print("  %-14s %s" % (p["name"], p.get("kind", "")))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="golden.py", description="the quality gate of every Qwen4 quant")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="tokenize the corpus' texts into the fixed ids")
    p.add_argument("--corpus", default=str(Path(__file__).resolve().parent / "golden_prompts.json"))
    p.add_argument("--tokenize", required=True, help="a command that prints the ids of the text on stdin")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_prepare)

    p = sub.add_parser("make-ref", help="the reference's rows -> the golden file")
    p.add_argument("--corpus", default=str(Path(__file__).resolve().parent / "golden_prompts.json"))
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--rows", help="an oracle output directory (NAME/forced_PPPP.f32, or NAME.q4o)")
    g.add_argument("--kld", help="a _logits_ file")
    p.add_argument("--out", required=True)
    p.add_argument("--top", type=int, default=TOP)
    p.set_defaults(fn=cmd_make_ref)

    p = sub.add_parser("make-kld", help="the reference's rows -> the _logits_ file maya-qwen4moe --kld reads")
    p.add_argument("--corpus", default=str(Path(__file__).resolve().parent / "golden_prompts.json"))
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--rows", help="an oracle output directory")
    g.add_argument("--kld", help="a _logits_ file")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_make_kld)

    p = sub.add_parser("run", help="one quant through maya-qwen4moe, teacher-forced")
    p.add_argument("--engine", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--ref", required=True, help="the reference _logits_ file (make-kld)")
    p.add_argument("--out", required=True, help="the run's own _logits_ file (--kld-save)")
    p.add_argument("--engine-arg", action="append", help="one more engine argument (repeat it)")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("score", help="a run's rows against the reference golden -> the JSON report")
    p.add_argument("--golden", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--cand-kld", help="the run's _logits_ file (run's --out)")
    g.add_argument("--rows", help="an oracle output directory of the run")
    p.add_argument("--label", help="the quant's name for the report (default: the file's)")
    p.add_argument("--report", help="where the JSON report goes (default: only the table)")
    p.add_argument("--allow-subset", action="store_true", help="score the positions both hold")
    p.set_defaults(fn=cmd_score)

    p = sub.add_parser("info", help="what a golden file holds")
    p.add_argument("--golden", required=True)
    p.set_defaults(fn=cmd_info)

    a = ap.parse_args(argv)
    try:
        a.fn(a)
    except GoldenError as e:
        print("golden.py: %s" % e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
