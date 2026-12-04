#!/usr/bin/env python3
# Project Maya - qwen4moe
#
# make_real_oracle.py: llama.cpp goldens of the real Qwen4 MoE file (plan step 8.2a), written to this directory.
# Specification: llama.cpp PR #33626 (commit c1ba741d), MIT
#
# The numbers come from the oracle of the tiny goldens, tools/qwen4/oracle/q4_oracle.cpp (its --prompt-ids and
# --tokenize --free modes), linked against libllama of c1ba741d; the token ids from that commit's llama-tokenize.
# This script only renders and tokenizes the prompts, runs those two programs and condenses their output:
#
#   prompts   render the chat prompt with the file's own tokenizer.chat_template (jinja2) and write the 3 prompt
#             texts to FULL/prompts/
#   tokenize  llama-tokenize each prompt (parse_special on for the chat prompt only) -> FULL/prompts/NAME.ids
#   run       q4_oracle --prompt-ids for the 3 prompts: 32 greedy tokens each, then prompt + continuation in one
#             ubatch; every logits row as raw f32 under FULL/NAME/, the llama.cpp log in FULL/oracle.log
#   batching  llama.cpp against itself: the chat prompt again, alone and with its continuation, one greedy token
#             each, so that the same positions exist at 4 ubatch sizes (FULL/batching/; summarized by pack)
#   eog       q4_oracle --tokenize --free: the end set (llama_vocab_is_eog over every id) and the tokenizer cases
#   pack      NAME.q4o here (ids, top-64 ids and logits, logsumexp, max and min of every row), manifest.json here
#             (files, commands, settings, per-row sha256, the batching summary), FULL/manifest.json (position -> file)
#   all       prompts, tokenize, run, batching, eog, pack
#   verify    FULL against manifest.json: every row file present with the recorded sha256 (no llama.cpp needed)
#
# usage: make_real_oracle.py STEP --model PART1.gguf --llama-dir DIR --oracle BIN --full DIR
#   (--model defaults to $MAYA_TEST_Q4_REAL, --llama-dir to $LLAMA_DIR)
# README.md (this directory) has the full recipe. The full vectors (FULL) are about 1 MB per row and never go into
# the repository; manifest.json records the commands with $MODEL, $LLAMA_DIR, $ORACLE and $FULL for the local paths.

import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tools", "qwen4"))

import q4oracle  # noqa: E402  (Q4O1 reader and writer of the tiny goldens)

SPEC_COMMIT = "c1ba741d4b2f9f4a05b3689f21ccfd74c59e3b06"
GREEDY = 32
TOPK = 64
THREADS = 2
N_CTX = 256

# The file this directory was made from (unsloth/Qwen4-35B-A3B-GGUF, pinned revision, Apache-2.0). The sha256
# values are those of the Hugging Face LFS metadata at that revision; `run` checks them again.
MODEL = {
    "repo": "unsloth/Qwen4-35B-A3B-GGUF",
    "revision": "85a51187d937d87d799be9a10fa30732ee31432c",
    "license": "apache-2.0",
    "quant": "UD-IQ1_S",
    "parts": [
        {"path": "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf", "size": 9752076384,
         "sha256": "83f6df72874c45d9340bb44a4de493a20484422035cb1c9b25cbf36d807a9a96"},
        {"path": "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf", "size": 11520258240,
         "sha256": "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"},
    ],
}

CHAT_MESSAGES = [{"role": "user", "content": "Why is the sky blue? Answer in two sentences."}]
CHAT_KWARGS = {"enable_thinking": True, "add_generation_prompt": True}

CODE_TEXT = (
    "import heapq\n"
    "\n"
    "\n"
    "def dijkstra(graph, source):\n"
    "    \"\"\"Return the shortest distance from source to every reachable node.\n"
    "\n"
    "    graph maps a node to a list of (neighbour, weight) pairs with weight >= 0.\n"
    "    \"\"\"\n"
    "    dist = {source: 0}\n"
    "    queue = [(0, source)]\n"
    "    while queue:\n"
)

MULTILINGUAL_TEXT = (
    "Translate the sentence into each language.\n"
    "English: The café opens at 8 o'clock, and the crème brûlée is delicious! \U0001F389☕\n"
    "Español: La cafetería abre a las 8, ¡y la crème brûlée está deliciosa! "
    "\U0001F389☕\n"
    "中文：咖啡馆八点开门，焦糖布丁非常好"
    "吃！\U0001F389☕\n"
    "日本語："
)

PROMPTS = [
    {"name": "chat", "what": "chat prompt rendered with the file's own chat template (thinking on)",
     "parse_special": True},
    {"name": "code", "what": "Python code completion, plain text", "parse_special": False, "text": CODE_TEXT},
    {"name": "multilingual", "what": "accents, Chinese, Japanese and emoji, plain text", "parse_special": False,
     "text": MULTILINGUAL_TEXT},
]


def die(msg):
    sys.stderr.write("make_real_oracle.py: error: %s\n" % msg)
    sys.exit(1)


def say(msg):
    sys.stdout.write("make_real_oracle.py: %s\n" % msg)
    sys.stdout.flush()


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def run_cmd(cmd, log=None, env=None):
    say("$ " + " ".join(cmd))
    with open(log, "wb") if log else open(os.devnull, "wb") as lf:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=lf if log else subprocess.PIPE, env=env)
    if p.returncode != 0:
        tail = "" if log else p.stderr.decode("utf-8", "replace")[-2000:]
        die("command failed (%d): %s\n%s" % (p.returncode, " ".join(cmd), tail))
    return p.stdout


# ---------------------------------------------------------------------------------------------------------------------
# prompts


def read_template(model_path):
    import q4gguf
    r = q4gguf.GGUFReader(model_path)
    t = r.get("tokenizer.chat_template")
    if not isinstance(t, str) or not t:
        die("%s has no tokenizer.chat_template" % model_path)
    return t


def render_chat(template, messages, **kwargs):
    """The template rendered as transformers renders it: a sandboxed jinja2 environment with trim_blocks and
    lstrip_blocks, loop controls, a pass-through {% generation %} block, raise_exception and a tojson that keeps
    non-ASCII text."""
    import jinja2
    from jinja2 import nodes
    from jinja2.ext import Extension
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    class Generation(Extension):
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
            return nodes.CallBlock(self.call_method("_body"), [], [], body).set_lineno(lineno)

        def _body(self, caller):
            return caller()

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=[Generation, "jinja2.ext.loopcontrols"])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env.from_string(template).render(messages=messages, **kwargs)


def prompt_texts(model_path):
    template = read_template(model_path)
    texts = {}
    for p in PROMPTS:
        if p["name"] == "chat":
            texts["chat"] = render_chat(template, CHAT_MESSAGES, **CHAT_KWARGS)
        else:
            texts[p["name"]] = p["text"]
    return template, texts


def step_prompts(a):
    template, texts = prompt_texts(a.model)
    d = os.path.join(a.full, "prompts")
    os.makedirs(d, exist_ok=True)
    for name, text in texts.items():
        with open(os.path.join(d, name + ".txt"), "wb") as f:
            f.write(text.encode("utf-8"))
        say("prompt %s: %d bytes" % (name, len(text.encode("utf-8"))))
    with open(os.path.join(d, "chat_template.jinja"), "wb") as f:
        f.write(template.encode("utf-8"))


# ---------------------------------------------------------------------------------------------------------------------
# tokenize


def tokenize_cmd(a, name, parse_special):
    exe = os.path.join(a.llama_dir, "build-cpu", "bin", "llama-tokenize")
    cmd = [exe, "-m", a.model, "-f", os.path.join(a.full, "prompts", name + ".txt"), "--ids", "--no-bos",
           "--no-escape", "--log-disable"]
    if not parse_special:
        cmd.append("--no-parse-special")  # llama-tokenize parses special tokens by default and has no switch to say so
    return cmd


def parse_ids(text):
    m = re.fullmatch(r"\s*\[([0-9,\s]*)\]\s*", text)
    if not m:
        die("unexpected llama-tokenize output: %r" % text[:200])
    return [int(x) for x in m.group(1).replace(",", " ").split()]


def step_tokenize(a):
    for p in PROMPTS:
        out = run_cmd(tokenize_cmd(a, p["name"], p["parse_special"])).decode("utf-8")
        ids = parse_ids(out)
        with open(os.path.join(a.full, "prompts", p["name"] + ".ids"), "w") as f:
            f.write(json.dumps(ids) + "\n")
        say("prompt %s: %d tokens" % (p["name"], len(ids)))


# ---------------------------------------------------------------------------------------------------------------------
# run (the oracle)


def oracle_cmd(a):
    cmd = [a.oracle, "--model", a.model, "--out", a.full, "--greedy", str(GREEDY), "--threads", str(THREADS),
           "--n-ctx", str(N_CTX), "--verbose"]
    for p in PROMPTS:
        cmd += ["--prompt-ids", "%s=%s" % (p["name"], os.path.join(a.full, "prompts", p["name"] + ".ids"))]
    return cmd


def check_model_files(a):
    d = os.path.dirname(os.path.abspath(a.model))
    for part in MODEL["parts"]:
        path = os.path.join(d, os.path.basename(part["path"]))
        if not os.path.isfile(path):
            die("missing %s" % path)
        if os.path.getsize(path) != part["size"]:
            die("%s: %d bytes, the pinned file has %d" % (path, os.path.getsize(path), part["size"]))
        if not a.skip_sha:
            say("sha256 %s ..." % os.path.basename(path))
            h = sha256_file(path)
            if h != part["sha256"]:
                die("%s: sha256 %s, the pinned file has %s" % (path, h, part["sha256"]))


def step_run(a):
    check_model_files(a)
    env = dict(os.environ)
    out = run_cmd(oracle_cmd(a), log=os.path.join(a.full, "oracle.log"), env=env)
    with open(os.path.join(a.full, "oracle.out"), "wb") as f:
        f.write(out)
    sys.stdout.write(out.decode("utf-8", "replace"))


def eog_cmd(a):
    return [a.oracle, "--model", a.model, "--tokenize", os.path.join(a.full, "tokenize.json"), "--free"]


def step_eog(a):
    out = run_cmd(eog_cmd(a), log=os.path.join(a.full, "tokenize.log"))
    sys.stdout.write(out.decode("utf-8", "replace"))


# llama.cpp against itself: the chat prompt alone (P tokens) and the chat prompt with its continuation (T = P + 32
# tokens), one greedy token each, so that `pack` can set rows computed at other ubatch sizes against those of `run`
BATCHING = "batching"


def batching_names(P, T):
    return "c%d" % P, "c%d" % T


def batching_cmd(a, names):
    d = os.path.join(a.full, BATCHING)
    cmd = [a.oracle, "--model", a.model, "--out", d, "--greedy", "1", "--threads", str(THREADS), "--n-ctx",
           str(N_CTX), "--verbose"]
    for n in names:
        cmd += ["--prompt-ids", "%s=%s" % (n, os.path.join(d, "ids", n + ".ids"))]
    return cmd


def step_batching(a):
    q = q4oracle.read(os.path.join(a.full, "chat.q4o"))
    ids = [int(x) for x in q["prompt_tokens"].array()]
    toks = [int(x) for x in q["tokens"].array()]
    names = batching_names(len(ids), len(toks))
    d = os.path.join(a.full, BATCHING, "ids")
    os.makedirs(d, exist_ok=True)
    for n, v in zip(names, (ids, toks)):
        with open(os.path.join(d, n + ".ids"), "w") as f:
            f.write(json.dumps(v) + "\n")
    out = run_cmd(batching_cmd(a, names), log=os.path.join(a.full, BATCHING, "oracle.log"))
    with open(os.path.join(a.full, BATCHING, "oracle.out"), "wb") as f:
        f.write(out)
    sys.stdout.write(out.decode("utf-8", "replace"))


# ---------------------------------------------------------------------------------------------------------------------
# pack


def gpt2_byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + \
        list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class Vocab:
    """Token texts of the file (for the readable parts of the manifest only; the ids are the goldens)."""

    def __init__(self, model_path):
        import q4gguf
        r = q4gguf.GGUFReader(model_path)
        self.tokens = r.get("tokenizer.ggml.tokens")
        self.types = r.get("tokenizer.ggml.token_type")
        self.dec = gpt2_byte_decoder()

    def piece_bytes(self, i):
        t = self.tokens[i]
        if self.types[i] != 1:
            return t.encode("utf-8")
        return bytes(self.dec[c] for c in t)

    def text(self, ids):
        return b"".join(self.piece_bytes(i) for i in ids).decode("utf-8", "replace")


def row_stats(path, n_vocab, np):
    raw = open(path, "rb").read()
    v = np.frombuffer(raw, dtype="<f4")
    if v.size != n_vocab:
        die("%s: %d floats, n_vocab is %d" % (path, v.size, n_vocab))
    if not np.isfinite(v).all():
        die("%s: non-finite values" % path)
    order = np.lexsort((np.arange(n_vocab), -v))[:TOPK]  # falling logit, then rising id
    v64 = v.astype(np.float64)
    m = float(v64.max())
    lse = m + float(np.log(np.sum(np.exp(v64 - m))))
    return {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "max": float(v.max()),
        "min": float(v.min()),
        "logsumexp": lse,
        "topk_ids": order.astype(np.int32),
        "topk_logits": v[order].astype(np.float32),
    }


def portable(text, a):
    """text (a command argument or a log line) with this machine's paths replaced by $MODEL, $FULL, $ORACLE and
    $LLAMA_DIR, as README.md ("Re-running") names them: the manifest records no local path."""
    subs = [(os.path.abspath(a.model), "$MODEL"), (a.full, "$FULL"), (os.path.abspath(a.oracle), "$ORACLE"),
            (os.path.abspath(a.llama_dir), "$LLAMA_DIR")]
    for path, var in sorted(subs, key=lambda x: -len(x[0])):
        text = text.replace(path, var)
    return text


def portable_cmd(cmd, a):
    return [portable(x, a) for x in cmd]


def summarize_log(path, a):
    """The lines of llama.cpp's load log that say what was loaded."""
    keep = []
    pats = [r"general\.architecture", r"- type +\w+: +\d+ tensors", r"file format", r"file type", r"file size",
            r"print_info: (arch|n_vocab|n_layer|n_embd|n_head|n_expert|model type|model params|vocab type|n_merges|"
            r"BOS|EOS|EOT|PAD|LF|FIM|EOG|max token length|general\.name|n_ctx_train|ple|hc)",
            r"split", r"prefetch", r"lazy", r"per_layer_token_embd", r"CPU_Mapped model buffer size",
            r"CPU_REPACK", r"loading model tensors", r"n_layer_nextn|nextn", r"llama_model_load"]
    rx = re.compile("|".join(pats))
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if rx.search(line) and not line.startswith("llama_model_loader: - kv") and len(line) < 400:
                keep.append(portable(line, a))
    return keep


def row_diff(a, b, np):
    """b against a (float32 rows of one position): bit equality, max |d|, max |d| / max |a|, the rms rel
    sqrt(sum d^2 / sum a^2), KL(a || b) of the softmaxes, and whether the argmax is the same."""
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    d = b64 - a64
    la = a64 - (a64.max() + np.log(np.sum(np.exp(a64 - a64.max()))))
    lb = b64 - (b64.max() + np.log(np.sum(np.exp(b64 - b64.max()))))
    return {"identical": bool(np.array_equal(a.view(np.uint32), b.view(np.uint32))),
            "max_abs": float(np.abs(d).max()), "max_rel": float(np.abs(d).max() / np.abs(a64).max()),
            "rms_rel": float(np.sqrt(np.sum(d * d) / np.sum(a64 * a64))),
            "kl": float(np.sum(np.exp(la) * (la - lb))), "same_top1": int(np.argmax(a)) == int(np.argmax(b))}


def batching_check(a, np):
    """llama.cpp against itself on the chat prompt (rows of `run` and `batching`); None without the batching rows."""
    q = q4oracle.read(os.path.join(a.full, "chat.q4o"))
    ids = [int(x) for x in q["prompt_tokens"].array()]
    toks = [int(x) for x in q["tokens"].array()]
    P, T = len(ids), len(toks)
    n1, n2 = batching_names(P, T)
    d = os.path.join(a.full, BATCHING)
    if not all(os.path.isfile(os.path.join(d, n + ".q4o")) for n in (n1, n2)):
        return None
    b1, b2 = q4oracle.read(os.path.join(d, n1 + ".q4o")), q4oracle.read(os.path.join(d, n2 + ".q4o"))
    t1, t2 = [int(x) for x in b1["tokens"].array()], [int(x) for x in b2["tokens"].array()]
    if t1[:P] != ids or t1[P] != toks[P] or t2[:T] != toks:
        die("batching: the tokens of %s/%s are not those of chat" % (n1, n2))

    def row(*p):
        return np.fromfile(os.path.join(a.full, *p), dtype="<f4")

    def forced(rel, i):
        return row(rel, "forced_%04d.f32" % i)

    margins = [float(x) for x in (q["topk_logits"].array()[:, 0] - q["topk_logits"].array()[:, 1])] \
        if "topk_logits" in q else None
    if margins is None:  # the raw oracle dump: margins from the rows themselves
        margins = []
        for i in range(T):
            v = np.sort(forced("chat", i))
            margins.append(float(v[-1] - v[-2]))

    def per_row(rows_a, rows_b, n):
        rs = [row_diff(rows_a(i), rows_b(i), np) for i in range(n)]
        return {"rows": n, "identical": sum(r["identical"] for r in rs),
                "max_abs": max(r["max_abs"] for r in rs), "max_rel": max(r["max_rel"] for r in rs),
                "rms_rel_max": max(r["rms_rel"] for r in rs),
                "rms_rel_median": float(np.median([r["rms_rel"] for r in rs])),
                "rms_rel_row0": rs[0]["rms_rel"],
                "kl_max": max(r["kl"] for r in rs), "kl_mean": float(np.mean([r["kl"] for r in rs])),
                "same_top1": sum(r["same_top1"] for r in rs),
                "top1_flips": [{"pos": i, "llama_margin_at_ubatch_%d" % T: margins[i]}
                               for i, r in enumerate(rs) if not r["same_top1"]]}

    last = P - 1
    srcs = {"ubatch %d" % P: lambda: row("chat", "greedy_%04d.f32" % last),
            "ubatch %d" % (P + 1): lambda: forced(os.path.join(BATCHING, n1), last),
            "ubatch %d" % T: lambda: forced("chat", last),
            "ubatch %d" % (T + 1): lambda: forced(os.path.join(BATCHING, n2), last)}
    keys = list(srcs)
    return {
        "about": "llama.cpp against itself on the chat prompt: the same positions computed in ubatches of other "
                 "sizes (README.md, 'llama.cpp against itself')",
        "command": portable_cmd(batching_cmd(a, (n1, n2)), a),
        "same_ubatch_two_processes": dict(
            row_diff(row("chat", "greedy_%04d.f32" % last), row(BATCHING, n1, "greedy_%04d.f32" % last), np),
            what="row %d, prompt of %d tokens in one ubatch with logits at its last token, in two processes"
                 % (last, P)),
        "logits_at_last_only": dict(
            row_diff(forced("chat", T - 1), row(BATCHING, n2, "greedy_%04d.f32" % (T - 1)), np),
            what="row %d of a %d-token ubatch with logits at every position against logits at the last one only"
                 % (T - 1, T)),
        "row_%d" % last: [dict(row_diff(srcs[x](), srcs[y](), np), pair="%s against %s" % (y, x))
                          for i, x in enumerate(keys) for y in keys[i + 1:]],
        "rows_ubatch_%d_vs_%d" % (T, T + 1): per_row(lambda i: forced("chat", i),
                                                      lambda i: forced(os.path.join(BATCHING, n2), i), T),
        "rows_ubatch_%d_vs_%d" % (P + 1, T): per_row(lambda i: forced(os.path.join(BATCHING, n1), i),
                                                      lambda i: forced("chat", i), P + 1),
    }


def llama_commit(llama_dir):
    try:
        return subprocess.run(["git", "-C", llama_dir, "rev-parse", "HEAD"], stdout=subprocess.PIPE,
                              check=True).stdout.decode().strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def step_pack(a):
    import numpy as np

    template, texts = prompt_texts(a.model)
    vocab = Vocab(a.model)
    out_lines = open(os.path.join(a.full, "oracle.out"), encoding="utf-8", errors="replace").read().splitlines()
    system_line = next((l[len("system: "):] for l in out_lines if l.startswith("system: ")), None)
    model_line = next((l for l in out_lines if l.startswith("model: ")), None)
    timings = [l.strip() for l in out_lines if re.match(r"\s+(greedy|forced):", l) or l.startswith("model loaded")]

    manifest = {
        "about": "Project Maya - qwen4moe: llama.cpp goldens of the real Qwen4 MoE file (plan step 8.2a); "
                 "README.md in this directory explains every field",
        "format": "q4real-1",
        "specification": "llama.cpp PR #33626 (commit c1ba741d), MIT",
        "llama_cpp_commit": llama_commit(a.llama_dir),
        "model": MODEL,
        "system": system_line,
        "host": {"machine": platform.machine(), "cpus": os.cpu_count(), "python": platform.python_version()},
        "made": datetime.date.today().isoformat(),
        "oracle_model_line": model_line,
        "settings": {
            "threads": THREADS, "n_ctx": N_CTX, "type_k": "f32", "type_v": "f32", "flash_attn": False,
            "repack": False, "check_tensors": True, "n_gpu_layers": 0, "load_mtp": False,
            "LLAMA_ATTN_ROT_DISABLE": "1", "greedy_tokens": GREEDY, "end_tokens": "ignored (greedy runs 32 tokens)",
            "top_k_stored": TOPK,
            "n_batch_n_ubatch": "P + 32 for both runs: the prompt of the greedy run and all P + 32 tokens of the "
                                "forced run are one ubatch each",
        },
        "commands": {
            "variables": "$MODEL: part 1 of the file; $LLAMA_DIR: the llama.cpp checkout at c1ba741d; $ORACLE: "
                         "q4_oracle built by tools/qwen4/oracle/build.sh; $FULL: the full rows (README.md)",
            "tokenize": {p["name"]: portable_cmd(tokenize_cmd(a, p["name"], p["parse_special"]), a) for p in PROMPTS},
            "oracle": portable_cmd(oracle_cmd(a), a),
            "eog": portable_cmd(eog_cmd(a), a),
        },
        "chat_template": {
            "source": "tokenizer.chat_template of part 1",
            "sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(),
            "bytes": len(template.encode("utf-8")),
            "messages": CHAT_MESSAGES,
            "kwargs": CHAT_KWARGS,
            "renderer": "jinja2 %s, ImmutableSandboxedEnvironment(trim_blocks, lstrip_blocks), loopcontrols, "
                        "pass-through generation block" % __import__("jinja2").__version__,
        },
        "load_log": summarize_log(os.path.join(a.full, "oracle.log"), a),
        "timings": timings,
        "prompts": [],
        "llama_cpp_batching": batching_check(a, np),
    }
    full_manifest = {"about": "position -> file of the full f32 logits rows (raw little-endian float32, n_vocab "
                              "values each); written by make_real_oracle.py pack", "rows": {}}

    for p in PROMPTS:
        name = p["name"]
        meta = q4oracle.read(os.path.join(a.full, name + ".q4o"))
        ids = [int(x) for x in meta["prompt_tokens"].array()]
        cont = [int(x) for x in meta["continuation"].array()]
        toks = [int(x) for x in meta["tokens"].array()]
        g_pos = [int(x) for x in meta["greedy_logit_positions"].array()]
        nv = int(meta["n_vocab"].array())
        P, N, T = len(ids), len(cont), len(toks)
        tok_file = json.load(open(os.path.join(a.full, "prompts", name + ".ids")))
        if tok_file != ids or toks != ids + cont or N != GREEDY:
            die("%s: the oracle's ids differ from the tokenizer's" % name)

        rows, grows = [], []
        for i in range(T):
            rows.append(row_stats(os.path.join(a.full, name, "forced_%04d.f32" % i), nv, np))
        for pos in g_pos:
            grows.append(row_stats(os.path.join(a.full, name, "greedy_%04d.f32" % pos), nv, np))

        # llama.cpp against itself: the one-ubatch rows against the greedy run's rows at the same positions
        agree, max_abs, max_rel = 0, 0.0, 0.0
        for k, pos in enumerate(g_pos):
            f = np.fromfile(os.path.join(a.full, name, "forced_%04d.f32" % pos), dtype="<f4").astype(np.float64)
            g = np.fromfile(os.path.join(a.full, name, "greedy_%04d.f32" % pos), dtype="<f4").astype(np.float64)
            d = float(np.abs(f - g).max())
            max_abs = max(max_abs, d)
            max_rel = max(max_rel, d / float(np.abs(f).max()))
            agree += int(rows[pos]["topk_ids"][0]) == cont[k]

        rec = {k: v for k, v in meta.items() if not k.startswith("cfg.")}
        for prefix, rs in (("", rows), ("greedy_", grows)):
            rec[prefix + "topk_ids"] = np.stack([r["topk_ids"] for r in rs]).astype(np.int32)
            rec[prefix + "topk_logits"] = np.stack([r["topk_logits"] for r in rs]).astype(np.float32)
            rec[prefix + "logsumexp"] = np.array([r["logsumexp"] for r in rs], dtype=np.float32)
            rec[prefix + "logit_max"] = np.array([r["max"] for r in rs], dtype=np.float32)
            rec[prefix + "logit_min"] = np.array([r["min"] for r in rs], dtype=np.float32)
        rec.update({k: v for k, v in meta.items() if k.startswith("cfg.")})  # the settings last, as in the tiny dumps
        q4oracle.write(os.path.join(HERE, name + ".q4o"), rec)

        margins = [float(r["topk_logits"][0] - r["topk_logits"][1]) for r in rows]
        cont_margins = [margins[pos] for pos in g_pos]
        entry = {
            "name": name,
            "what": p["what"],
            "parse_special": p["parse_special"],
            "text": texts[name],
            "n_prompt": P,
            "prompt_ids": ids,
            "continuation": cont,
            "continuation_text": vocab.text(cont),
            "continuation_eog": [t for t in cont if vocab.types[t] == 3],
            "forced_argmax_equals_greedy": "%d of %d" % (agree, N),
            "forced_vs_greedy_rows": {"max_abs": max_abs, "max_rel": max_rel},
            "min_top1_top2_margin_at_continuation": min(cont_margins),
            "continuation_positions_with_margin_below_1e-3": [pos for pos in g_pos if margins[pos] <= 1e-3],
            "rows": [{"pos": i, "file": "%s/forced_%04d.f32" % (name, i), "sha256": r["sha256"],
                      "logsumexp": r["logsumexp"], "max": r["max"], "min": r["min"],
                      "top1": int(r["topk_ids"][0]), "margin": margins[i]} for i, r in enumerate(rows)],
            "greedy_rows": [{"pos": pos, "file": "%s/greedy_%04d.f32" % (name, pos), "sha256": r["sha256"],
                             "logsumexp": r["logsumexp"], "max": r["max"], "min": r["min"],
                             "top1": int(r["topk_ids"][0])} for pos, r in zip(g_pos, grows)],
        }
        manifest["prompts"].append(entry)
        for r in entry["rows"] + entry["greedy_rows"]:
            full_manifest["rows"][r["file"]] = {"prompt": name, "pos": r["pos"], "sha256": r["sha256"]}
        say("%s: %d + %d rows; forced argmax = greedy %d/%d; forced vs greedy rows max abs %.4g (rel %.3g); "
            "min margin %.4g" % (name, P, N, agree, N, max_abs, max_rel, min(cont_margins)))

    # the end set and the tokenizer cases of the real vocabulary
    tok_path = os.path.join(a.full, "tokenize.json")
    if os.path.isfile(tok_path):
        tj = json.load(open(tok_path, encoding="utf-8"))
        tj["model"] = os.path.basename(MODEL["parts"][0]["path"])
        with open(os.path.join(HERE, "tokenize.json"), "w", encoding="utf-8") as f:
            json.dump(tj, f, ensure_ascii=False, indent=1)
            f.write("\n")
        by_id = {s["id"]: s for s in tj["special_tokens"]}
        eog = {
            "about": "Project Maya - qwen4moe: llama_vocab_is_eog over every id of the real vocabulary (llama.cpp "
                     "c1ba741d, q4_oracle --tokenize --free on part 1, loaded with vocab_only); README.md",
            "llama_cpp": "c1ba741d (ggml-org/llama.cpp PR #33626, add qwen4)",
            "file": MODEL["parts"][0]["path"],
            "n_vocab": tj["n_vocab"],
            "llama_ids": {k: tj[k] for k in ("bos", "eos", "eot", "nl", "pad")},
            "eog": tj["eog_ids"],
            "eog_tokens": [{"id": i, "text": by_id[i]["text"] if i in by_id else vocab.tokens[i]}
                           for i in tj["eog_ids"]],
            "special_tokens": tj["special_tokens"],
        }
        with open(os.path.join(HERE, "eog.json"), "w", encoding="utf-8") as f:
            json.dump(eog, f, ensure_ascii=False, indent=1)
            f.write("\n")
        manifest["eog"] = {"ids": tj["eog_ids"], "texts": [e["text"] for e in eog["eog_tokens"]]}
        say("eog: %s" % ", ".join("%d %s" % (e["id"], e["text"]) for e in eog["eog_tokens"]))

    with open(os.path.join(HERE, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
        f.write("\n")
    with open(os.path.join(a.full, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(full_manifest, f, indent=1)
        f.write("\n")
    total = sum(os.path.getsize(os.path.join(HERE, n)) for n in os.listdir(HERE)
                if os.path.isfile(os.path.join(HERE, n)))
    say("wrote %s (%d bytes in the directory)" % (HERE, total))


def step_verify(a):
    man = json.load(open(os.path.join(HERE, "manifest.json"), encoding="utf-8"))
    bad = n = 0
    for p in man["prompts"]:
        for r in p["rows"] + p["greedy_rows"]:
            path = os.path.join(a.full, r["file"])
            n += 1
            if not os.path.isfile(path) or sha256_file(path) != r["sha256"]:
                bad += 1
                say("mismatch: %s" % r["file"])
    say("%d of %d row files match manifest.json" % (n - bad, n))
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="llama.cpp goldens of the real Qwen4 MoE file (README.md)")
    ap.add_argument("step", choices=["prompts", "tokenize", "run", "batching", "eog", "pack", "all", "verify"])
    ap.add_argument("--model", default=os.environ.get("MAYA_TEST_Q4_REAL"),
                    help="part 1 of the split file (default: $MAYA_TEST_Q4_REAL)")
    ap.add_argument("--llama-dir", default=os.environ.get("LLAMA_DIR"),
                    help="llama.cpp checkout at c1ba741d with its CPU build in build-cpu (default: $LLAMA_DIR)")
    ap.add_argument("--oracle", default=os.path.join(REPO, "build", "qwen4-oracle", "q4_oracle"))
    ap.add_argument("--full", required=True, help="directory for the full logits rows (outside the repository)")
    ap.add_argument("--skip-sha", action="store_true", help="run: do not re-hash the model parts")
    a = ap.parse_args(argv)
    if not a.model and a.step != "verify":
        die("--model (or MAYA_TEST_Q4_REAL) is needed")
    if not a.llama_dir and a.step in ("tokenize", "pack", "all"):
        die("--llama-dir (or LLAMA_DIR) is needed")
    a.full = os.path.abspath(a.full)
    if os.path.commonpath([a.full, REPO]) == REPO:
        die("--full must be outside the repository")
    os.makedirs(a.full, exist_ok=True)
    steps = {"prompts": [step_prompts], "tokenize": [step_tokenize], "run": [step_run], "batching": [step_batching],
             "eog": [step_eog], "pack": [step_pack],
             "all": [step_prompts, step_tokenize, step_run, step_batching, step_eog, step_pack],
             "verify": [step_verify]}[a.step]
    rc = 0
    for s in steps:
        rc = s(a) or rc
    return rc


if __name__ == "__main__":
    sys.exit(main())
