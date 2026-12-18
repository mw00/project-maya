#!/usr/bin/env python3
# Project Maya - qwen4moe
#
# Writes tools/qwen4/spec_manifest.json, the GGUF format of the Qwen4 MoE models as llama.cpp commit c1ba741d (PR
# #33626, "add qwen4") reads and writes it. `maya-qwen4moe --check-file` (src/qwen4moe/q4_check.cpp) checks files
# against it (plan step 8.0).
#
# The manifest is made from the sources, not by hand:
#   - the keys: every ml.get_key / get_key_or_arr / get_arr / get_arr_n call, gguf_find_key lookup and mtmd getter
#     on the paths a qwen4exp model and its qwen3vl_merger mmproj take, found by scanning the functions; the GGUF
#     type each read accepts follows from the C++ type it reads into (llama-model-loader.cpp's GKV rules), the
#     condition it is read under from the enclosing if-blocks (evaluated for qwen4exp where it is static);
#   - the tensors: every create_tensor call of qwen4exp's load_arch_tensors (and the helpers it calls), with the
#     shape expression as written, the flags and the enclosing layer conditions;
#   - the names: LLM_KV_NAMES, LLM_TENSOR_NAMES, LLM_TENSOR_INFOS (llama-arch.cpp), the mtmd KEY_/TN_ macros;
#   - the registry of known keys: LLM_KV_NAMES, gguf-py's Keys, llama-quantize's own keys.
# What the scan cannot see is stated once below (VARS, RULES, CONDITIONS, LAYOUT_RULES), each entry pinned to the
# source line it restates: the generator fails if a pinned line is missing or ambiguous, so the manifest cannot
# drift from the sources silently. Every entry of the manifest carries its source as "file:line" (upstream paths at
# c1ba741d; the files vendored under ref/llama.cpp-qwen4 are byte-identical copies, checked here).
#
# usage: python3 -I tools/qwen4/make_spec_manifest.py [--llama-cpp DIR] [--out FILE] [--check]
#   DIR    a llama.cpp checkout at c1ba741d (default: $Q4_LLAMA_CPP, else ../ggml-org/llama.cpp next to the repo's
#          parent); --check compares with the committed manifest instead of writing it (exit 1 if it differs)

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys

SPEC_REF = "c1ba741d"
SPEC_COMMIT = "c1ba741d4b2f9f4a05b3689f21ccfd74c59e3b06"
ARCH = "qwen4exp"
ARCH_ENUM = "LLM_ARCH_QWEN4EXP"
PROJECTOR = "qwen3vl_merger"
PROJECTOR_ENUM = "PROJECTOR_TYPE_QWEN3VL"

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
VENDORED = "ref/llama.cpp-qwen4"
VENDORED_FILES = {
    "src/models/qwen4exp.cpp": "src/models/qwen4exp.cpp",
    "conversion/qwen4exp.py": "conversion/qwen4exp.py",
    "models/templates/Qwen4-35B-A3B.jinja": "models/templates/Qwen4-35B-A3B.jinja",
}
TEMPLATE = "models/templates/Qwen4-35B-A3B.jinja"
TEMPLATE_COPY = "tools/qwen4/chat_template.jinja"   # the engine's copy, built into maya-qwen4moe (must stay identical)
STUBS = "tests/qwen4moe/real_stubs/real_headers.json"


class GenError(Exception):
    pass


# --- reading the sources -----------------------------------------------------------------------------------------

class Src:
    def __init__(self, tree, rel):
        self.rel = rel
        path = os.path.join(tree, rel)
        with open(path, "rb") as f:
            self.raw = f.read()
        self.lines = self.raw.decode("utf-8").split("\n")
        self.sha256 = hashlib.sha256(self.raw).hexdigest()

    def at(self, n):
        return f"{self.rel}:{n}"

    def find(self, pattern, lo=1, hi=None):
        rx = re.compile(pattern)
        hi = hi or len(self.lines)
        return [i for i in range(lo, hi + 1) if rx.search(self.lines[i - 1])]

    def one(self, pattern, lo=1, hi=None):
        hits = self.find(pattern, lo, hi)
        if len(hits) != 1:
            raise GenError(f"{self.rel}: /{pattern}/ matches {len(hits)} lines in {lo}-{hi or len(self.lines)}: {hits[:6]}")
        return hits[0]

    def body(self, start):
        """(first, last) line of the brace block opened at or after line `start`."""
        depth, opened = 0, False
        for i in range(start, len(self.lines) + 1):
            for ch in code_only(self.lines[i - 1]):
                if ch == "{":
                    depth += 1
                    opened = True
                elif ch == "}":
                    depth -= 1
                    if opened and depth == 0:
                        return start, i
        raise GenError(f"{self.rel}:{start}: unbalanced block")

    def func(self, pattern):
        return self.body(self.one(pattern))


def code_only(line):
    """The line without // comments and without the contents of string and char literals."""
    out, i, n = [], 0, len(line)
    while i < n:
        c = line[i]
        if c == "/" and i + 1 < n and line[i + 1] == "/":
            break
        if c in "\"'":
            q = c
            out.append(q)
            i += 1
            while i < n and line[i] != q:
                i += 2 if line[i] == "\\" else 1
            out.append(q)
            i += 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


def split_args(s):
    """Top-level comma split of an argument list text."""
    out, depth, cur, i = [], 0, [], 0
    while i < len(s):
        c = s[i]
        if c in "\"'":
            q = c
            j = i + 1
            while j < len(s) and s[j] != q:
                j += 2 if s[j] == "\\" else 1
            cur.append(s[i:j + 1])
            i = j + 1
            continue
        if c in "([{<" and not (c == "<" and not re.match(r"[\w:]", s[i - 1:i] or " ")):
            depth += 1
        elif c in ")]}>" and not (c == ">" and depth == 0):
            if c == ">" and not cur:
                pass
            depth -= 1
        if c == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(c)
        i += 1
    if "".join(cur).strip():
        out.append("".join(cur).strip())
    return out


def call_args(text, name):
    """Every call `name(...)` in text -> list of (args, start offset)."""
    out = []
    for m in re.finditer(r"(?<![\w.>])" + re.escape(name) + r"\s*\(", text):
        i, depth = m.end(), 1
        j = i
        while j < len(text) and depth:
            if text[j] == "(":
                depth += 1
            elif text[j] == ")":
                depth -= 1
            j += 1
        if depth:
            continue
        out.append((split_args(text[i:j - 1]), m.start()))
    return out


# --- statements with the blocks they run in ----------------------------------------------------------------------

def strip_comment(line):
    """The line without its // comment (string and char literals kept)."""
    i, n, q = 0, len(line), None
    while i < n:
        ch = line[i]
        if q:
            if ch == "\\":
                i += 2
                continue
            if ch == q:
                q = None
        elif ch in "\"'":
            q = ch
        elif ch == "/" and i + 1 < n and line[i + 1] == "/":
            return line[:i]
        i += 1
    return line


def statements(src, lo, hi):
    """Yield (line, text, stack) for each statement of lines lo..hi (joined over continuation lines, literals kept).
    The stack lists the enclosing blocks, without the block the statement itself opens:
      ["if", cond] / ["else", [conds of the earlier branches], cond or None] / ["loop", head] / ["lambda", name] /
      ["switch", subject, labels of the current case, all labels, fresh] / ["block", head]"""
    stack = []
    buf, start = "", lo
    last_closed = None
    for n in range(lo, hi + 1):
        t = strip_comment(src.lines[n - 1]).strip()
        if not t or t.startswith("#"):
            continue
        if not buf:
            start = n
        buf = (buf + " " + t) if buf else t
        cb = code_only(buf)
        if cb.count("(") > cb.count(")"):
            continue
        if not re.search(r"[;{}:,]$", cb.rstrip()):
            continue
        stmt, buf = buf, ""
        s, closed = stmt, None
        while s.startswith("}"):
            closed = stack.pop() if stack else None
            s = s[1:].lstrip()
            for tail in ("break;", ";", ","):
                if s.startswith(tail):
                    s = s[len(tail):].lstrip()
        if closed is not None:
            last_closed = closed
        if not s:
            continue
        closed, last_closed = last_closed, None
        sc = code_only(s)
        sw = next((e for e in reversed(stack) if e[0] == "switch"), None)
        if re.match(r"^((?:case\s+[\w:]+|default)\s*:\s*)+(\{)?$", sc):
            labels = [x.replace("case", "").strip() for x in re.findall(r"(case\s+[\w:]+|default)\s*:", sc)]
            if sw is None:
                raise GenError(f"{src.at(start)}: case outside a switch")
            if sw[4]:
                sw[2].extend(labels)
            else:
                sw[2][:] = labels
            sw[4] = True
            if sc.endswith("{"):
                stack.append(["block", "case"])
            continue
        if sw is not None:
            sw[4] = False
        before = [list(e) if e[0] != "switch" else ["switch", e[1], list(e[2]), e[3], e[4]] for e in stack]
        new = None
        m = re.match(r"^else\s+if\s*\((.*)\)\s*\{$", s)
        if m or re.match(r"^else\s*\{$", s):
            if closed and closed[0] == "if":
                negs = [closed[1]]
            elif closed and closed[0] == "else" and closed[2] is not None:
                negs = list(closed[1]) + [closed[2]]
            else:
                raise GenError(f"{src.at(start)}: else without an if")
            new = ["else", negs, m.group(1) if m else None]
        elif re.match(r"^if\s*\((.*)\)\s*\{$", s):
            new = ["if", re.match(r"^if\s*\((.*)\)\s*\{$", s).group(1)]
        elif re.match(r"^(for|while)\s*\(.*\)\s*\{$", s):
            new = ["loop", s[:-1].strip()]
        elif re.match(r"^switch\s*\((.*)\)\s*\{$", s):
            lo2, hi2 = src.body(start)
            alll = []
            for k in range(lo2 + 1, hi2):
                alll += [x.replace("case", "").strip() for x in
                         re.findall(r"(case\s+[\w:]+|default)\s*:", code_only(src.lines[k - 1]))]
            new = ["switch", re.match(r"^switch\s*\((.*)\)\s*\{$", s).group(1).strip(), [], alll, False]
        elif re.search(r"=\s*\[[&=\w, ]*\]\s*\(.*\)\s*(->\s*[\w:*&<> ]+)?\s*(mutable\s*)?\{$", sc):
            mm = re.match(r"^(?:const\s+)?auto\s+(\w+)", s)
            new = ["lambda", mm.group(1) if mm else "?"]
        elif sc.endswith("{"):
            new = ["block", s[:-1].strip()]
        yield start, stmt, before
        if new:
            stack.append(new)
        inner = sc[:-1] if new else sc
        for _ in range(inner.count("}") - inner.count("{")):
            if stack:
                stack.pop()


def conds_of(stack):
    """[(C++ condition, polarity)] of the enclosing blocks; a switch case as (("case", subject, labels, all labels), True)."""
    out = []
    for e in stack:
        if e[0] == "if":
            out.append((e[1], True))
        elif e[0] == "else":
            out += [(c, False) for c in e[1]]
            if e[2]:
                out.append((e[2], True))
        elif e[0] == "switch" and e[2]:
            out.append((("case", e[1], tuple(e[2]), tuple(e[3])), True))
    return out


# --- three-valued evaluation of C++ conditions ------------------------------------------------------------------

class _Unknown:
    pass


Unknown = _Unknown()
TOKEN_RX = re.compile(r'\s*(?:(\d+)|("(?:[^"\\]|\\.)*")|(\|\||&&|==|!=|<=|>=|[!()<>])|'
                      r'([A-Za-z_][\w]*(?:(?:\.|->|::)[A-Za-z_]\w*)*(?:\(\))?))')


def static_eval(text, env):
    """True / False / None (known only at run time) for a C++ condition, given the static facts in env."""
    toks, pos = [], 0
    text = text.strip()
    while pos < len(text):
        m = TOKEN_RX.match(text, pos)
        if not m or m.end() == pos:
            return None
        pos = m.end()
        if m.group(1):
            toks.append(("num", int(m.group(1))))
        elif m.group(2):
            toks.append(("str", m.group(2)[1:-1]))
        elif m.group(3):
            toks.append(("op", m.group(3)))
        else:
            toks.append(("id", m.group(4)))
    toks.append(("end", None))
    i = 0

    def take():
        nonlocal i
        i += 1
        return toks[i - 1]

    def atom():
        t = take()
        if t == ("op", "("):
            v = orx()
            if take() != ("op", ")"):
                raise ValueError
            return v
        if t == ("op", "!"):
            v = atom()
            return None if v is None or v is Unknown else (not v)
        if t[0] in ("num", "str"):
            return t[1]
        if t[0] == "id":
            if t[1] in env:
                return env[t[1]]
            if re.match(r"^[A-Z][A-Z0-9_]+$", t[1]):
                return t[1]           # an enum constant stands for itself
            return Unknown
        raise ValueError

    def cmp():
        a = atom()
        if toks[i][0] == "op" and toks[i][1] in ("==", "!=", "<", ">", "<=", ">="):
            op = take()[1]
            b = atom()
            if a is Unknown or b is Unknown or a is None or b is None:
                return None
            return {"==": a == b, "!=": a != b, "<": a < b, ">": a > b, "<=": a <= b, ">=": a >= b}[op]
        if a is Unknown:
            return None
        return a if a is None or isinstance(a, bool) else bool(a)

    def andx():
        v = cmp()
        while toks[i] == ("op", "&&"):
            take()
            w = cmp()
            v = False if (v is False or w is False) else (None if (v is None or w is None) else True)
        return v

    def orx():
        v = andx()
        while toks[i] == ("op", "||"):
            take()
            w = andx()
            v = True if (v is True or w is True) else (None if (v is None or w is None) else False)
        return v

    try:
        v = orx()
        return v if toks[i][0] == "end" else None
    except (ValueError, IndexError, TypeError):
        return None


def norm(c):
    return re.sub(r"\s+", " ", c).strip()


# --- C++ expressions -> manifest expressions ------------------------------------------------------------------

TRANSLATE = [
    (r"hparams\.n_ff_exp\(\)", "hp_n_ff_exp0"),
    (r"hparams\.n_ff\(il\)", "hp_n_ff_il"),
    (r"hparams\.n_layer\(\)", "n_layer"),
    (r"hparams\.n_head\(\)", "hp_n_head0"),
    (r"hparams\.n_head_kv\(\)", "hp_n_head_kv0"),
    (r"hparams\.n_embd_k_gqa\(\)", "hp_n_embd_k_gqa0"),
    (r"hparams\.n_embd_v_gqa\(\)", "hp_n_embd_v_gqa0"),
    (r"hparams\.n_embd_head_k\(\)", "hp_n_embd_head_k0"),
    (r"hparams\.n_embd_head_v\(\)", "hp_n_embd_head_v0"),
    (r"hparams\.n_ff\(\)", "hp_n_ff0"),
    (r"hparams\.n_rot\(\)", "hp_n_rot0"),
    (r"hparams\.n_expert_used\(\)", "hp_n_expert_used0"),
    (r"vocab\.n_tokens\(\)", "n_vocab_tokens"),
    (r"vocab\.n_token_types\(\)", "n_token_types"),
    (r"hparams\.(\w+)", r"hp_\1"),
    (r"std::max<int64_t>", "max"),
    (r"std::max", "max"),
    (r"std::min", "min"),
    (r"\(int64_t\)\s*", ""),
]


def translate(cxx, where):
    s = cxx.strip()
    for a, b in TRANSLATE:
        s = re.sub(a, b, s)
    if re.search(r"[^\w\s+\-*/%()?:<>=!&|,']", s):
        raise GenError(f"{where}: cannot translate {cxx!r} ({s!r})")
    return re.sub(r"\s+", " ", s).strip()


# --- what cannot be scanned, pinned to the lines it restates ------------------------------------------------------

def P(rel, pattern, within=None):
    return (rel, pattern, within)


LM = "src/llama-model.cpp"
LH = "src/llama-hparams.h"
LHC = "src/llama-hparams.cpp"
LMH = "src/llama-model.h"
LL = "src/llama-model-loader.cpp"
LV = "src/llama-vocab.cpp"
QX = "src/models/qwen4exp.cpp"
GG = "ggml/src/gguf.cpp"
MT = "tools/mtmd/mtmd-model.cpp"
MTC = "tools/mtmd/mtmd.cpp"
LQ = "src/llama-quant.cpp"
CB = "conversion/base.py"
QP = "conversion/qwen4exp.py"
LC = "src/llama.cpp"

# Run-time conditions of the scanned reads, as manifest expressions (True / False: a fact for every qwen4exp file).
CONDITIONS = {
    # llama-model.cpp load_hparams
    "hparams.n_head() > 0": "hp_n_head0 > 0",
    "!ml.get_key(LLM_KV_ROPE_SCALING_FACTOR, ropescale, false)": "!has('qwen4exp.rope.scaling.factor')",
    "ml.get_key(LLM_KV_CLASSIFIER_ACTIVATION, act_cls, false)": "has('qwen4exp.classifier.activation')",
    # load_hparams_hadamard
    "ml.get_key(LLM_KV_PRISM_HADAMARD_VERSION, hadamard_version, false)": "has('prism.hadamard.version')",
    'sign_mode == "explicit"': "key_or('prism.hadamard.sign_mode', '') == 'explicit'",
    # llama_prec_policy::load
    "!ml.get_arr(LLM_KV_GENERAL_TENSOR_EXTRA_NAME, tensor_names, false)": "!is_arr('general.tensor_extra.name')",
    # qwen4exp load_arch_hparams
    "n_ple > 0": "arr_len_or('qwen4exp.ple.layers', 0) > 0",
    "!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)":
        "!has('qwen4exp.attention.recurrent_layers')",
    # llama-model-loader.cpp constructor (has_extras, split_skipped: facts of the file set, given by the checker)
    "n_split > 1": "key_or('split.count', 0) > 1",
    "n_skipped > 0": "split_skipped > 0",
    "n_split > 1 || has_extras": "key_or('split.count', 0) > 1 || has_extras",
    "n_split > 1 && !has_extras": "key_or('split.count', 0) > 1 && !has_extras",
    "paths.empty() || llama_split_prefix(prefix.data(), prefix.size(), fname.c_str(), idx, n_split)": True,
    # llama-vocab.cpp load: the special-token loop and the add_* flags read whatever the model
    "ml.get_key(LLM_KV_TOKENIZER_ADD_BOS, temp, false)": "has('tokenizer.ggml.add_bos_token')",
    "ml.get_key(LLM_KV_TOKENIZER_ADD_EOS, temp, false)": "has('tokenizer.ggml.add_eos_token')",
    "ml.get_key(LLM_KV_TOKENIZER_ADD_SEP, temp, false)": "has('tokenizer.ggml.add_sep_token')",
    "ml.get_key(LLM_KV_TOKENIZER_DNA_AUTO_TAGS, temp, false)": "has('tokenizer.ggml.dna_auto_tags')",
    "ml.get_key(LLM_KV_TOKENIZER_METASPACE_PREPEND_SCHEME, scheme, false)": "has('tokenizer.ggml.metaspace.prepend_scheme')",
    # mtmd: options given on the command line, unset by default
    "hparams.custom_image_min_tokens <= 0": True,
    "hparams.custom_image_max_tokens <= 0": True,
}

# Facts that hold for every file of this model (the static part of the conditions).
ENV_MODEL = {
    "arch": ARCH_ENUM, "ml.get_arch()": ARCH_ENUM, "hparams.vocab_only": False, "!fname.empty()": True,
    "fname.empty()": False, "file": "nullptr", "nullptr": "nullptr",
}
ENV_VOCAB = {"tokenizer_model": "gpt2", "tokenizer_pre": "qwen4", "type": "LLAMA_VOCAB_TYPE_BPE",
             "is_kimi_k2": False, "pre_type": "LLAMA_VOCAB_PRE_TYPE_QWEN35"}
ENV_MTMD = {"modality": "MTMD_MODALITY_VISION", "model.modality": "MTMD_MODALITY_VISION", "is_vision": True,
            "is_audio": False, "is_gen_audio": False, "model.proj_type": PROJECTOR_ENUM, "__case__": PROJECTOR_ENUM,
            "has_vision": True, "has_audio": False, "has_gen_audio": False, "prefix": "vision",
            "has_patch_embd": True, "has_standard_layers": True, "o_w_required": True}

# Values the evaluator needs that are not plain key reads: each restates the line(s) it is pinned to.
VARS = [
    ("n_layer", "n_layer_all - n_layer_nextn", [P(LHC, r"return n_layer_all - n_layer_nextn;")]),
    ("n_layer_all", "hp_n_layer_all", [P(LMH, r"const int\s+n_layer_all\s+= hparams\.n_layer_all;")]),
    ("n_layer_nextn", "hp_n_layer_nextn", [P(LMH, r"const int\s+n_layer_nextn\s+= hparams\.n_layer_nextn;")]),
    ("hp_n_head0", "arr_at('qwen4exp.attention.head_count', 0, 0)",
     [P(LHC, r"return n_head_arr\[il\];"), P(LM, r"std::fill\(hparams\.n_head_arr\.begin\(\)")]),
    ("hp_n_head_kv0", "arr_at('qwen4exp.attention.head_count_kv', 0, hp_n_head0)",
     [P(LHC, r"return n_head_kv_arr\[il\];"), P(LM, r"hparams\.n_head_kv_arr = hparams\.n_head_arr;")]),
    ("hp_n_embd_head_k_full", "hp_n_head0 > 0 ? key_or('qwen4exp.attention.key_length', hp_n_embd / hp_n_head0) : 0",
     [P(LM, r"hparams\.n_embd_head_k_full = hparams\.n_embd / hparams\.n_head\(\);"),
      P(LM, r"hparams\.n_embd_head_k_full = 0;")]),
    ("hp_n_embd_head_v_full", "hp_n_head0 > 0 ? key_or('qwen4exp.attention.value_length', hp_n_embd / hp_n_head0) : 0",
     [P(LM, r"hparams\.n_embd_head_v_full = hparams\.n_embd / hparams\.n_head\(\);"),
      P(LM, r"hparams\.n_embd_head_v_full = 0;")]),
    ("hp_n_embd_head_k0", "hp_n_embd_head_k_full",
     [P(LHC, r"return is_swa\(il\) \? n_embd_head_k_swa : n_embd_head_k_full;")]),
    ("hp_n_embd_head_v0", "hp_n_embd_head_v_full",
     [P(LHC, r"return is_swa\(il\) \? n_embd_head_v_swa : n_embd_head_v_full;")]),
    ("hp_n_embd_k_gqa0", "hp_n_embd_head_k0 * hp_n_head_kv0", [P(LHC, r"return n_embd_head_k\(il\) \* n_head_kv;")]),
    ("hp_n_embd_v_gqa0", "hp_n_embd_head_v0 * hp_n_head_kv0", [P(LHC, r"return n_embd_head_v\(il\) \* n_head_kv;")]),
    ("hp_n_ff0", "arr_at('qwen4exp.feed_forward_length', 0, 0)", [P(LHC, r"return n_ff_arr\[il\];")]),
    ("hp_n_ff_il", "arr_at('qwen4exp.feed_forward_length', il, 0)", [P(LHC, r"return n_ff_arr\[il\];")]),
    ("hp_n_ff_exp0", "arr_at('qwen4exp.expert_feed_forward_length', 0, 0)", [P(LHC, r"return n_ff_exp_arr\[il\];")]),
    ("hp_n_expert_used0", "arr_at('qwen4exp.expert_used_count', 0, 0)", [P(LHC, r"return n_expert_used_arr\[il\];")]),
    ("hp_n_rot0", "hp_n_head0 > 0 ? key_or('qwen4exp.rope.dimension_count', hp_n_embd_head_k_full) : 0",
     [P(LM, r"hparams\.n_rot_full = hparams\.n_embd_head_k_full;")]),
    ("n_vocab_tokens", "arr_len('tokenizer.ggml.tokens')",
     [P(LV, r"const uint32_t n_tokens = gguf_get_arr_n\(ctx, token_idx\);"), P(LV, r"^    id_to_token\.resize\(n_tokens\);$")]),
    ("n_token_types", "key_or('tokenizer.ggml.token_type_count', 0)",
     [P(LV, r"ml\.get_key\(LLM_KV_TOKENIZER_TOKEN_TYPE_COUNT, n_token_types, false\);")]),
    ("hp_ple_n_heads", "arr_len_or('qwen4exp.ple.layers', 0) > 0 ? (hp_ple_ngram_size - 1) * hp_ple_heads_per_ngram : 0",
     [P(QX, r"hparams\.ple_n_heads = 0;"),
      P(QX, r"hparams\.ple_n_heads\s+= \(hparams\.ple_ngram_size - 1\) \* hparams\.ple_heads_per_ngram;")]),
    ("hp_ple_head_dim", "hp_n_embd_per_layer", [P(QX, r"hparams\.ple_head_dim = hparams\.n_embd_per_layer;")]),
    ("ple_rows_min", "arr_max_sum('qwen4exp.ple.head_offsets', 'qwen4exp.ple.head_vocab_sizes', hp_ple_n_heads)",
     [P(QX, r"ple_rows = std::max\(ple_rows, \(int64_t\) hparams\.ple_head_offsets\[h\] \+ hparams\.ple_head_vocab_sizes\[h\]\);")]),
    ("ple_rows", "max(ple_rows_min, tensor_ne('per_layer_token_embd.weight', 1, 0))",
     [P(QX, r"ple_rows = ple_w->tensor->ne\[1\];")]),
    ("trunk_req", "n_layer_nextn == 0 || has_tensor('blk.%d.hc_attn_norm.weight', 0)",
     [P(LM, r"if \(ml\.get_weight\(tn\(trunk_probe, \"weight\", 0\)\.str\(\)\.c_str\(\)\) == nullptr\) \{"),
      P(QX, r"const auto nf = nextn_flags\(ml, LLM_TENSOR_HC_ATTN_NORM\);")]),
    ("mtp_req", "n_layer_nextn == 0 || has_tensor('blk.%d.nextn.eh_proj.weight', n_layer)",
     [P(LM, r"if \(ml\.get_weight\(tn\(LLM_TENSOR_NEXTN_EH_PROJ, \"weight\", hparams\.n_layer\(\)\)\.str\(\)\.c_str\(\)\) == nullptr\) \{")]),
    ("block_req", "il < n_layer ? trunk_req : mtp_req",
     [P(QX, r"load_block\(il, trunk_flags\);"), P(QX, r"load_block\(il, mtp_flags\);")]),
    ("qsa_kpool", "arr_nz_common('qwen4exp.attention.compress_ratios', n_layer_all)",
     [P(QX, r"hparams\.indexer_kpool = r;")]),
]

# Per-layer predicates.
LAYER_FUNCS = [
    ("is_recr", "has('qwen4exp.attention.recurrent_layers') ? arr_at('qwen4exp.attention.recurrent_layers', il, 0) != 0 : "
                "(il < n_layer && (il + 1) % key_or('qwen4exp.full_attention_interval', 4) != 0)",
     [P(LHC, r"return is_recr_impl\[il\];"),
      P(QX, r"hparams\.is_recr_impl\[i\] = \(i < hparams\.n_layer\(\)\) && \(\(i \+ 1\) % full_attn_interval != 0\);")]),
    ("is_ple", "arr_has('qwen4exp.ple.layers', il)", [P(LHC, r"return is_ple_impl\[il\];"),
                                                      P(QX, r"hparams\.is_ple_impl\.set\(il\);")]),
]

# Value rules (a load fails when one is false), beyond the scanned require_nonzero / require_arr_len calls.
RULES = [
    ("hparams.layers", "n_layer_all > 0 && n_layer_all <= 512", "1",
     [P(LM, r"GGML_ASSERT\(hparams\.n_layer_all > 0 && hparams\.n_layer_all <= LLAMA_MAX_LAYERS\);")]),
    ("hparams.nextn", "n_layer_nextn <= n_layer_all", "1", [P(LM, r"GGML_ASSERT\(hparams\.n_layer_nextn <= hparams\.n_layer_all\);")]),
    ("hparams.experts", "hp_n_expert <= 1024", "1", [P(LM, r"GGML_ASSERT\(hparams\.n_expert <= LLAMA_MAX_EXPERTS\);")]),
    ("hparams.experts_used", "arr_max('qwen4exp.expert_used_count', n_layer_all, 0) <= hp_n_expert", "1",
     [P(LM, r"GGML_ASSERT\(n_expert_used_max <= hparams\.n_expert\);")]),
    ("hparams.experts_used_nonzero", "arr_max('qwen4exp.expert_used_count', n_layer_all, 0) > 0", "hp_n_expert > 0",
     [P(LM, r"GGML_ASSERT\(n_expert_used_max > 0\);")]),
    ("hparams.expert_groups", "key_or('qwen4exp.expert_group_count', 0) < hp_n_expert", "hp_n_expert > 0",
     [P(LM, r"GGML_ASSERT\(hparams\.n_expert_groups < hparams\.n_expert\);")]),
    ("qwen4exp.hc_count", "hp_dsv4_hc_mult > 1", "1", [P(QX, r"if \(hparams\.dsv4_hc_mult <= 1\) \{")]),
    ("qwen4exp.qsa_one_ratio", "qsa_kpool >= 0", "1", [P(QX, r"QSA layers must share one compress ratio")]),
    ("qwen4exp.qsa_ratio", "qsa_kpool != 1 && (qsa_kpool == 0 || hp_indexer_top_k % qsa_kpool == 0)", "1",
     [P(QX, r"if \(hparams\.indexer_kpool == 1 \|\| \(hparams\.indexer_kpool > 0 && hparams\.indexer_top_k % hparams\.indexer_kpool != 0\)\) \{")]),
    ("qwen4exp.ple_one_layer", "arr_len('qwen4exp.ple.layers') == 1", "arr_len_or('qwen4exp.ple.layers', 0) > 0",
     [P(QX, r"if \(n_ple != 1\) \{")]),
    ("qwen4exp.ple_layer_range", "arr_at('qwen4exp.ple.layers', 0, 0) < n_layer_all", "arr_len_or('qwen4exp.ple.layers', 0) > 0",
     [P(QX, r"if \(il >= hparams\.n_layer_all\) \{")]),
    ("qwen4exp.ple_ngram", "hp_ple_ngram_size >= 2 && hp_ple_ngram_size <= 8", "arr_len_or('qwen4exp.ple.layers', 0) > 0",
     [P(QX, r"if \(hparams\.ple_ngram_size < 2 \|\| hparams\.ple_ngram_size > LLAMA_MAX_PLE_NGRAM\) \{")]),
    ("qwen4exp.ple_heads", "hp_ple_n_heads > 0 && hp_ple_n_heads <= 64", "arr_len_or('qwen4exp.ple.layers', 0) > 0",
     [P(QX, r"if \(hparams\.ple_n_heads == 0 \|\| hparams\.ple_n_heads > LLAMA_MAX_PLE_HEADS\) \{")]),
    ("qwen4exp.ple_head_ranges", "arr_ranges_ok('qwen4exp.ple.head_offsets', 'qwen4exp.ple.head_vocab_sizes', hp_ple_n_heads)",
     "arr_len_or('qwen4exp.ple.layers', 0) > 0", [P(QX, r"PLE head %u range does not fit the int32 row index")]),
    ("qwen4exp.ple_layer_recurrent", "is_recr(arr_at('qwen4exp.ple.layers', 0, 0))", "arr_len_or('qwen4exp.ple.layers', 0) > 0",
     [P(QX, r"if \(hparams\.is_ple\(i\) && !hparams\.is_recr\(i\)\) \{")]),
    ("qwen4exp.ple_rows", "tensor_ne('per_layer_token_embd.weight', 1, ple_rows_min) >= ple_rows_min", "hp_ple_n_heads > 0",
     [P(QX, r"if \(ple_w->tensor->ne\[1\] < ple_rows\) \{")]),
]

# The rules the checker applies to the file layout (it implements each id; the manifest says where it comes from).
LAYOUT_RULES = [
    ("gguf.magic", "the file starts with \"GGUF\"", [P(GG, r"invalid magic characters")]),
    ("gguf.version", "GGUF version 2 or 3 (version 1 is refused)", [P(GG, r"GGUFv1 is no longer supported"),
                                                                    P(GG, r"but this software only supports up to version")]),
    ("gguf.key", "keys are non-empty, unique, of a known value type; arrays are not nested",
     [P(GG, r"duplicate key '%s' for KV pair"), P(GG, r"has invalid GGUF type %d")]),
    ("gguf.alignment", "general.alignment, if present, is a u32 power of 2; the default is 32",
     [P(GG, r"alignment %zu is not a power of 2"), P(GG, r"ctx->alignment = alignment_idx == -1 \? GGUF_DEFAULT_ALIGNMENT")]),
    ("gguf.tensor_name", "tensor names are unique and shorter than 64 bytes",
     [P(GG, r"duplicate tensor name '%s' for tensor"), P(GG, r"is too long: %zu >= %d")]),
    ("gguf.tensor_dims", "at most 4 dimensions, none negative", [P(GG, r"has invalid number of dimensions")]),
    ("gguf.tensor_type", "a ggml type id that exists", [P(GG, r"has invalid ggml type %d")]),
    ("gguf.tensor_block", "each row is a whole number of the type's blocks", [P(GG, r"if \(blck_size == 0 \|\| info\.t\.ne\[0\] % blck_size != 0\) \{")]),
    ("gguf.tensor_offset", "tensor data follows in order, each tensor padded to the alignment", [P(GG, r"has offset %\" PRIu64 \", expected %zu")]),
    ("gguf.data_bounds", "the file holds all tensor data (a shorter file is an incomplete download)",
     [P("src/llama-model-loader.h", r"data is not within the file bounds, model is corrupted or incomplete")]),
    ("split.name", "the parts of a split model are <prefix>-%05d-of-%05d.gguf, numbered from 1", [P(LC, r"SPLIT_PATH_FORMAT = \"%s-%05d-of-%05d\.gguf\"")]),
    ("split.first", "a split model is opened at its first part (split.no 0)", [P(LL, r"illegal split file idx: %d \(file: %s\), model must be loaded with the first split")]),
    ("split.part_no", "each later part has split.no (u16) equal to its place", [P(LL, r"invalid type for %s in GGUF split %s"),
                                                                                P(LL, r"invalid split file idx: %d \(file: %s\), expected %zu")]),
    ("split.part_missing", "every part is there, except a part that only holds per_layer_token_embd when a table is given separately (--ple)",
     [P(LL, r"GGUF split %s not found, assuming it only holds the per-layer embedding table")]),
    ("split.ple_only", "a PLE-only file holds exactly one tensor, per_layer_token_embd.weight", [P(LL, r"return gguf_get_n_tensors\(ctx\) == 1 && std::strcmp\(gguf_get_tensor_name\(ctx, 0\), \"per_layer_token_embd\.weight\"\) == 0;")]),
    ("split.skipped", "with a separate table, at most one part is skipped and the parts hold split.tensors.count - 1 tensors",
     [P(LL, r"incomplete model: %zu split\(s\) skipped, %d of %d tensors found in the split files")]),
    ("split.tensor_count", "split.tensors.count equals the tensors of all parts", [P(LL, r"corrupted model: %d tensors expected but %zu found")]),
    ("split.extra", "an extra file (--ple) keeps its own split numbering, which is ignored; a PLE-only extra replaces the model's table",
     [P(LL, r"declared split numbering ignored"), P(LL, r"allow_override_tensor = is_ple_only\(ctx_gguf\.get\(\)\);")]),
    ("split.duplicate", "a tensor name appears in one file only (except the table a PLE-only extra replaces)", [P(LL, r"^                        throw std::runtime_error\(format\(\"invalid model: tensor '%s' is duplicated\"")]),
    ("model.tensor_count", "every tensor of the files is used: an unexpected tensor fails the load", [P(LL, r"wrong number of tensors; expected %d, got %d")]),
    ("model.tensor_shape", "each tensor has the shape the loader asks for (ALLOW_RESHAPE: the same element count)",
     [P(LL, r"tensor '%s' has wrong shape; expected %s, got %s"), P(LL, r"// check total number of elements only")]),
    ("model.tensor_missing", "a tensor the loader needs is missing", [P(LL, r"^const struct ggml_tensor \* llama_model_loader::check_tensor_dims\($"),
                                                                   P(LL, r"const struct ggml_tensor \* cur = check_tensor_dims\(tn\.str\(\), ne, !\(flags & TENSOR_NOT_REQUIRED\), flags & TENSOR_ALLOW_RESHAPE\);")]),
    ("model.needs_scale", "NVFP4 and F8_E4M3 weights need their <name>.scale tensor", [P("ggml/src/ggml.c", r"^bool ggml_needs_scale\(enum ggml_type type\) \{$"),
                                                                                         P(LL, r"requires a weight scale, but '%s' is missing or not used by this architecture")]),
    ("model.scale", "a <weight>.scale or .input_scale of a matmul weight is F32; a .scale is a scalar, or one value per output "
                    "channel (MUL_MAT), or per expert, or per output channel and expert (MUL_MAT_ID); an .input_scale is a scalar "
                    "or one value per expert (MUL_MAT_ID)",
     [P(LM, r"scale tensor %s must be F32"),
      P(LL, r"weight scale tensor '%s' must be scalar or have one value per output channel"),
      P(LL, r"weight scale tensor '%s' must be scalar, per expert or per output channel and expert"),
      P(LM, r"input scale tensor %s must be scalar or have one value per expert")]),
    ("vocab.tokens", "tokenizer.ggml.tokens is an array of strings", [P(LV, r"cannot find tokenizer vocab in model file")]),
    ("vocab.unique", "token strings are unique", [P(LV, r"GGML_ASSERT\(id_to_token\.size\(\) == token_to_id\.size\(\)\);")]),
    ("vocab.special_ids", "special token ids are inside the vocabulary (else llama.cpp warns and keeps its default)",
     [P(LV, r"bad special token: '%s' = %u, using default id %d")]),
    ("mmproj.projector", "clip.projector_type names a known projector", [P(MT, r"unknown projector type: %s")]),
    ("mmproj.merge", "spatial_merge_size is 2", [P(MT, r"spatial_merge_size \(%d\) must be 2")]),
    ("mmproj.mean_std", "image_mean and image_std have at least 3 values", [P(MT, r"image_mean/image_std arrays must have at least 3 elements")]),
    ("mmproj.gelu_silu", "use_gelu and use_silu are not both true", [P(MT, r"both use_gelu and use_silu are set to true")]),
    ("mmproj.width", "the projector's output width (mm.2.bias rows x (1 + deepstack layers)) equals the text model's n_embd",
     [P(MT, r"return mm_1_b->ne\[0\] \* \(1 \+ n_deepstack_layers\);"), P(MTC, r"mismatch between text model \(n_embd = %d\) and mmproj \(n_embd = %d\)")]),
    ("mmproj.duplicate", "a tensor is asked for once", [P(MT, r"tensor already loaded: %s")]),
]

# Allowed tensor types: what c1ba741d's converter and llama-quantize write for a tensor (the loader takes any type
# whose rows fit; these say what a c1ba741d file holds). Checked in order, the first match wins.
TYPE_RULES = [
    ("ndims<=1", "f32", [P(CB, r"if n_dims <= 1 or new_name\.endswith\(\"_norm\.weight\"\):"), P(LQ, r"if \(ggml_n_dims\(tensor\) < 2\) \{ return false; \}")]),
    ("suffix:_norm.weight", "f32", [P(CB, r"if n_dims <= 1 or new_name\.endswith\(\"_norm\.weight\"\):"),
                                    P(LQ, r"quantize &= name\.find\(\"_norm\.weight\"\) == std::string::npos;")]),
    ("tensor:LLM_TENSOR_FFN_GATE_INP|LLM_TENSOR_FFN_GATE_INP_SHEXP|LLM_TENSOR_SSM_CONV1D|LLM_TENSOR_POS_EMBD|LLM_TENSOR_TOKEN_TYPES",
     "f32", [P(CB, r"def _tensor_requires_f32\(self, new_name: str, bid: int \| None, n_dims: int\) -> bool:"),
             P(LQ, r"quantize &= name\.find\(\"ffn_gate_inp\.weight\"\) == std::string::npos;"),
             P(LQ, r"quantize &= name\.find\(\"ssm_conv1d\"\) == std::string::npos;")]),
    ("contains:indexer.k_proj.weight|indexer.q_proj.weight", "float",
     [P(LQ, r"quantize &= name\.find\(\"indexer\.k_proj\.weight\"\) == std::string::npos;"),
      P(LQ, r"quantize &= name\.find\(\"indexer\.q_proj\.weight\"\) == std::string::npos;")]),
    ("*", "any", [P(LQ, r"bool quantize = name\.rfind\(\"weight\"\) == name\.size\(\) - 6;")]),
]
TYPE_CLASSES = {
    "f32": (["F32"], [P(CB, r"if self\.ftype == gguf\.LlamaFileType\.ALL_F32:")]),
    "float": (["F32", "F16", "BF16", "Q8_0", "TQ1_0", "TQ2_0", "F8_E4M3"],
              [P(CB, r"elif self\.ftype == gguf\.LlamaFileType\.MOSTLY_Q8_0:"), P(CB, r"elif self\.ftype == gguf\.LlamaFileType\.MOSTLY_TQ2_0:")]),
    "any": (["*"], [P(GG, r"has invalid ggml type %d")]),
}

# The vocabulary arrays read with gguf_find_key (the scan finds the lookups; these give what each accepts).
VOCAB_ARRAYS = {
    "LLM_KV_TOKENIZER_LIST": ({"kind": "array", "elem": ["str"]}, True,
                              [P(LV, r"if \(gguf_get_kv_type\(ctx, token_idx\) != GGUF_TYPE_ARRAY \|\|")]),
    "LLM_KV_TOKENIZER_SCORES": ({"kind": "array", "elem": ["f32", "i32"], "len": ">= n_vocab_tokens"}, False,
                                [P(LV, r"Index out of array bounds for scores")]),
    "LLM_KV_TOKENIZER_TOKEN_TYPE": ({"kind": "array", "elem": ["i32"], "len": ">= n_vocab_tokens"}, False,
                                    [P(LV, r"Index out of array bounds for toktypes")]),
    "LLM_KV_TOKENIZER_MERGES": ({"kind": "array", "elem": ["str"]}, True,
                                [P(LV, r"gguf_get_arr_type\(ctx, merges_keyidx\) != GGUF_TYPE_STRING\) \{"),
                                 P(LV, r"^                    throw std::runtime_error\(\"cannot find tokenizer merges in model file\\n\"\);")]),
}

# gguf_find_key lookups (the scan finds them; this says what each accepts), keyed by the LLM_KV id.
FIND_KEY_READS = dict(VOCAB_ARRAYS)
FIND_KEY_READS["LLM_KV_GENERAL_TENSOR_EXTRA_PREC_A4"] = (
    {"kind": "array", "elem": ["bool"], "len": "== arr_len('general.tensor_extra.name')"}, True,
    [P(LM, r"throw std::runtime_error\(format\(\"%s must be a bool array\", key\.c_str\(\)\)\);"),
     P(LM, r"\"%s tensor/value length mismatch \(%zu vs %zu\)\",")])
FIND_KEY_READS["LLM_KV_TOKENIZER_PRECOMPILED_CHARSMAP"] = (
    {"kind": "array", "elem": ["u8", "i8"]}, False, [P(LV, r"if \(pc_type != GGUF_TYPE_INT8 && pc_type != GGUF_TYPE_UINT8\) \{")])
FIND_KEY_READS["LLM_KV_TOKENIZER_SUPPRESS_TOKENS"] = (
    {"kind": "array", "elem": ["i32"]}, False, [P(LV, r"gguf_get_arr_type\(ctx, suppress_idx\) != GGUF_TYPE_INT32\) \{")])

# String values the loader maps through a table: anything else fails the load.
VALUE_SETS = [
    ("LLM_KV_ROPE_SCALING_TYPE", "LLAMA_ROPE_SCALING_TYPES", LM,
     [P(LM, r"GGML_ASSERT\(hparams\.rope_scaling_type_train != LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED\);")]),
    ("LLM_KV_ROPE_SECTION_ORDER", "LLAMA_ROPE_SECTION_ORDERS", LM,
     [P(LM, r"throw std::runtime_error\(\"unknown rope section order: \" \+ rope_section_order\);")]),
    ("LLM_KV_CLASSIFIER_ACTIVATION", "LLM_CLS_ACT_TYPES_FROM_STRING", LM,
     [P(LM, r"GGML_ASSERT\(it != LLM_CLS_ACT_TYPES_FROM_STRING\.end\(\) && \"unsupported classifier activation\"\);")]),
]
EXTRA_RULES = [
    ("model.arch", "key_or('general.architecture', '') == 'qwen4exp'", "1",
     [P(LM, r"throw std::runtime_error\(\"unknown model architecture: '\" \+ ml\.get_arch_name\(\) \+ \"'\"\);")]),
    # the reads above were taken on the gpt2 / qwen4 branch of the vocab loader (ENV_VOCAB): a file on another branch
    # reads other keys, so it is not in the format this manifest describes
    ("vocab.model", "key('tokenizer.ggml.model') == 'gpt2'", "has('tokenizer.ggml.model')",
     [P(LV, r'\} else if \(tokenizer_model == "gpt2" \|\| tokenizer_model == "hybriddna" \|\| tokenizer_model == "whitespace"\) \{')]),
    ("vocab.metaspace_scheme", "key('tokenizer.ggml.metaspace.prepend_scheme') == 'never' || "
     "key('tokenizer.ggml.metaspace.prepend_scheme') == 'first' || key('tokenizer.ggml.metaspace.prepend_scheme') == 'always'",
     "has('tokenizer.ggml.metaspace.prepend_scheme')", [P(LV, r"unknown metaspace prepend_scheme: '%s'")]),
    ("hparams.expert_groups_div", "hp_n_expert % key('qwen4exp.expert_group_count') == 0 && key_or('qwen4exp.expert_group_used_count', 0) > 0 && "
     "key_or('qwen4exp.expert_group_used_count', 0) < key('qwen4exp.expert_group_count')",
     "hp_n_expert > 0 && key_or('qwen4exp.expert_group_count', 0) > 1",
     [P(LM, r"GGML_ASSERT\(hparams\.n_expert % hparams\.n_expert_groups == 0\);"),
      P(LM, r"GGML_ASSERT\(hparams\.n_group_used < hparams\.n_expert_groups\);")]),
    ("hparams.dense_no_experts", "arr_max('qwen4exp.expert_used_count', n_layer_all, 0) == 0 && key_or('qwen4exp.expert_group_count', 0) == 0",
     "hp_n_expert == 0", [P(LM, r"GGML_ASSERT\(n_expert_used_max == 0\);")]),
    ("hparams.n_layer_limit", "n_layer_all <= 512", "1", [P(LH, r"#define LLAMA_MAX_LAYERS\s+512")]),
    ("hparams.hadamard_version", "key('prism.hadamard.version') == 1 || key('prism.hadamard.version') == 2",
     "has('prism.hadamard.version')", [P(LM, r"unsupported prism\.hadamard\.version: %u")]),
]

# The pre-tokenizer: the BPE (gpt2) branch accepts every name of its if-chain, from `tokenizer_pre.empty()` (an absent
# key reads as "default") to the throw; the names are read from that chain (pre_tokenizers below), so the rule is the
# loader's, neither the engine's Qwen4 check (`tokenizer.ggml.pre == "qwen4"`, a note of --check-file) nor narrower.
PRE_RULE = ("vocab.pre", "key_or('tokenizer.ggml.model', '') == 'gpt2'",
            [P(LV, r'^                    tokenizer_pre == "qwen4"\) \{'), P(LV, r"unknown pre-tokenizer type: '%s'")])

MMPROJ_VARS = [
    ("mm_n_layer", "key_or('clip.vision.block_count', 0)",
     [P(MT, r"const int n_layers_to_load = has_standard_layers \? hparams\.n_layer : 0;")]),
    ("mm_n_embd", "key_or('clip.vision.embedding_length', 0)", [P(MT, r"get_u32\(mtmd_format\(KEY_N_EMBD,\s+prefix\), hparams\.n_embd\);")]),
    ("mm_n_deepstack", "count_layers('v.deepstack.%d.fc1.weight', mm_n_layer)",
     [P("tools/mtmd/mtmd-model.h", r"return deepstack_fc1_w != nullptr;"), P(MT, r"model\.n_deepstack_layers\+\+;")]),
    ("mm_out_embd", "tensor_ne('mm.2.bias', 0, 0) * (1 + mm_n_deepstack)",
     [P(MT, r"return mm_1_b->ne\[0\] \* \(1 \+ n_deepstack_layers\);")]),
]
MMPROJ_CONDITIONS = {
    "!is_moe": "!has_tensor('v.blk.%d.ffn_gate_exps.weight', il)",
    "hparams.custom_image_min_tokens <= 0": True,
    "hparams.custom_image_max_tokens <= 0": True,
}
MMPROJ_RULES = [
    ("mmproj.merge_size", "key_or('clip.vision.spatial_merge_size', 2) == 2", "1",
     [P(MT, r"spatial_merge_size \(%d\) must be 2")]),
    ("mmproj.mean_std_len", "arr_len_or('clip.vision.image_mean', 0) >= 3 && arr_len_or('clip.vision.image_std', 0) >= 3", "1",
     [P(MT, r"image_mean/image_std arrays must have at least 3 elements")]),
    ("mmproj.gelu_silu_both", "!(key_or('clip.use_gelu', 0) && key_or('clip.use_silu', 0))", "1",
     [P(MT, r"both use_gelu and use_silu are set to true")]),
    ("mmproj.has_vision", "key_or('clip.has_vision_encoder', 0)", "1", [P(MT, r"GGML_ASSERT\(has_vision\);")]),
    ("mmproj.projector", "key_or('clip.projector_type', key_or('clip.vision.projector_type', '')) == 'qwen3vl_merger'", "1",
     [P(MT, r"model\.proj_type = projector_type_from_string\(proj_type\);")]),
    ("mmproj.pinpoints_even", "arr_len_or('clip.vision.image_grid_pinpoints', 0) % 2 == 0", "1",
     [P(MT, r"image_grid_pinpoints must have an even number of elements")]),
    ("mmproj.feature_layers", "arr_max('clip.vision.feature_layer', 1000000, 0) <= mm_n_layer", "has('clip.vision.feature_layer')",
     [P(MT, r"feature layer index %d is out of range \(n_layer: %d\)")]),
]

# --- the sources --------------------------------------------------------------------------------------------------

class Tree:
    def __init__(self, root):
        self.root = root
        self.files = {}

    def __call__(self, rel):
        if rel not in self.files:
            self.files[rel] = Src(self.root, rel)
        return self.files[rel]

    def pin(self, p):
        rel, pattern, _ = p
        s = self(rel)
        return s.at(s.one(pattern))

    def pins(self, ps):
        return [self.pin(p) for p in ps]


def name_table(src, start, rx):
    lo, hi = src.func(start)
    out = {}
    for n in range(lo, hi + 1):
        for m in re.finditer(rx, src.lines[n - 1]):
            if m.group(1) in out:
                # a std::map initializer keeps the first of two equal keys
                if out[m.group(1)][:-1] != tuple(m.groups()[1:]):
                    raise GenError(f"{src.at(n)}: {m.group(1)} listed twice with different values")
                continue
            out[m.group(1)] = tuple(m.groups()[1:]) + (n,)
    return out


class Names:
    def __init__(self, tree):
        a = self.a = tree("src/llama-arch.cpp")
        self.arch = name_table(a, r"LLM_ARCH_NAMES = \{", r'\{\s*(LLM_ARCH_\w+)\s*,\s*"([^"]*)"\s*\}')
        self.kv = name_table(a, r"LLM_KV_NAMES = \{", r'\{\s*(LLM_KV_\w+)\s*,\s*"([^"]*)"\s*\}')
        self.tensor = name_table(a, r"LLM_TENSOR_NAMES = \{", r'\{\s*(LLM_TENSOR_\w+)\s*,\s*"([^"]*)"\s*\}')
        self.info = name_table(a, r"LLM_TENSOR_INFOS = \{",
                               r'\{\s*(LLM_TENSOR_\w+)\s*,\s*\{\s*(LLM_TENSOR_LAYER_\w+)\s*,\s*(GGML_OP_\w+)\s*\}\s*\}')
        if self.arch.get(ARCH_ENUM, ("",))[0] != ARCH:
            raise GenError(f"{ARCH_ENUM} is not \"{ARCH}\" in llama-arch.cpp")
        self.fmt_line = a.at(a.one(r"std::string name = ::format\(LLM_KV_NAMES\.at\(kv\), LLM_ARCH_NAMES\.at\(arch\)\);"))
        self.tn_line = a.at(a.one(r"std::string name = ::format\(LLM_TENSOR_NAMES\.at\(tensor\), bid, xid\);"))
        mi = self.mi = tree("tools/mtmd/mtmd-impl.h")
        self.mt = {}
        for n, line in enumerate(mi.lines, 1):
            m = re.match(r'\s*#define\s+((?:KEY|TN)_\w+)\s+"([^"]*)"', line)
            if m:
                self.mt[m.group(1)] = (m.group(2), n)

    def key(self, kid, where):
        if kid not in self.kv:
            raise GenError(f"{where}: {kid} is not in LLM_KV_NAMES")
        fmt, n = self.kv[kid]
        return fmt.replace("%s", ARCH), self.a.at(n)

    def tensor_name(self, tid, suffix, bid, where):
        if tid not in self.tensor:
            raise GenError(f"{where}: {tid} is not in LLM_TENSOR_NAMES")
        fmt, n = self.tensor[tid]
        if "%d" in fmt and bid is None:
            raise GenError(f"{where}: {tid} needs a block number")
        if bid is not None and bid != "il":
            fmt = fmt.replace("%d", str(int(bid)))
        return fmt + ("." + suffix if suffix else ""), self.a.at(n)

    def op(self, tid):
        if tid not in self.info:
            raise GenError(f"{tid} is not in LLM_TENSOR_INFOS")
        return self.info[tid][1], self.a.at(self.info[tid][2])


# --- C++ declarations and types -----------------------------------------------------------------------------------

DECL_KW = {"return", "else", "case", "delete", "new", "throw", "using", "typedef", "goto", "auto", "const"}


def decl_rx(name):
    return re.compile(r"(?:^|[;{(,]|\s)(?:static\s+|const\s+|constexpr\s+|mutable\s+)*((?:enum\s+)?[A-Za-z_][\w:]*"
                      r"(?:\s*<[^;=(){}]*>)?)\s*&?\s+" + re.escape(name) + r"\s*(=[^;]*;|;|\(|\{|\[)")


def find_decl(src, name, lo, hi, backward=True):
    rx = decl_rx(name)
    rng = range(hi, lo - 1, -1) if backward else range(lo, hi + 1)
    for n in rng:
        line = src.lines[n - 1].split("//")[0]
        for m in rx.finditer(line):
            t = re.sub(r"\s+", " ", m.group(1)).strip()
            if t in DECL_KW:
                continue
            init = m.group(2)[1:-1].strip() if m.group(2).startswith("=") else None
            return t, n, init
    return None


SCALAR_GT = {"bool": "bool", "uint8_t": "u8", "uint16_t": "u16", "uint32_t": "u32", "uint64_t": "u64", "int8_t": "i8",
             "int16_t": "i16", "int32_t": "i32", "int": "i32", "int64_t": "i64", "float": "f32", "double": "f64",
             "std::string": "str", "enum llama_pooling_type": "u32"}


def parse_ctype(t, consts, where):
    t = re.sub(r"\s+", " ", t).strip()
    m = re.match(r"^std::array\s*<\s*([\w: ]+?)\s*,\s*(\w+)\s*>$", t)
    if m:
        n = m.group(2)
        n = int(n) if n.isdigit() else consts.get(n)
        if n is None:
            raise GenError(f"{where}: array size {m.group(2)} unknown")
        return ("array", m.group(1), n)
    m = re.match(r"^std::vector\s*<\s*([\w: ]+?)\s*>$", t)
    if m:
        return ("vector", m.group(1))
    if t in SCALAR_GT:
        return ("scalar", t)
    raise GenError(f"{where}: no GGUF type for C++ type {t!r}")


def elem_types(ct, allow_bool, where):
    if ct in ("int32_t", "uint32_t", "int"):
        return (["bool"] if allow_bool else []) + ["u32", "i32"]
    if ct == "uint64_t":
        return ["u64"]
    if ct == "float":
        return ["f32"]
    if ct == "std::string":
        return ["str"]
    raise GenError(f"{where}: no array element rule for {ct}")


def find_calls(text, name, receivers=("ml.",)):
    """Calls name(...) in text, optionally on one of the receivers -> [(args, offset)]."""
    out = []
    recv = "|".join(re.escape(r) for r in receivers)
    rx = re.compile(r"(?<![\w>.])(?:(?:" + recv + r"))?" + re.escape(name) + r"\s*\(") if receivers else \
        re.compile(r"(?<![\w>.])" + re.escape(name) + r"\s*\(")
    for m in rx.finditer(text):
        i, depth, q = m.end(), 1, None
        j = i
        while j < len(text) and depth:
            ch = text[j]
            if q:
                if ch == "\\":
                    j += 2
                    continue
                if ch == q:
                    q = None
            elif ch in "\"'":
                q = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            j += 1
        if not depth:
            out.append((split_args(text[i:j - 1]), m.start()))
    return out


def subst_ids(text, subst):
    """Replace whole identifiers (not members, not inside literals) by their bound text."""
    if not subst:
        return text
    out, i, n = [], 0, len(text)
    while i < n:
        ch = text[i]
        if ch in "\"'":
            j = i + 1
            while j < n and text[j] != ch:
                j += 2 if text[j] == "\\" else 1
            out.append(text[i:j + 1])
            i = j + 1
            continue
        m = re.match(r"[A-Za-z_]\w*", text[i:])
        if m:
            w = m.group(0)
            prev = text[:i].rstrip()
            member = prev.endswith(".") or prev.endswith("->") or prev.endswith("::")
            out.append(subst[w] if (w in subst and not member) else w)
            i += len(w)
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def literal(a):
    a = a.strip()
    m = re.match(r'^"((?:[^"\\]|\\.)*)"$', a)
    return m.group(1) if m else None


IDENT_FUNCS = {"has", "key", "key_or", "arr_len", "arr_len_or", "arr_at", "arr_has", "arr_max_sum", "arr_max",
               "arr_nz_common", "arr_ranges_ok", "has_tensor", "tensor_ne", "tensor_type", "count_layers", "is_arr",
               "max", "min", "is_recr", "is_ple"}
BUILTIN_VARS = {"il", "has_extras", "split_skipped"}


def expr_idents(e):
    e = re.sub(r"'(?:[^'\\]|\\.)*'", "''", e)
    return set(re.findall(r"\b[A-Za-z_]\w*\b", e)) - IDENT_FUNCS - BUILTIN_VARS


class Gen:
    def __init__(self, tree):
        self.t = tree
        self.n = Names(tree)
        hp = tree(LH)
        self.consts = {}
        for line in hp.lines:
            m = re.match(r"\s*#define\s+(LLAMA_MAX_\w+)\s+(\d+)", line)
            if m:
                self.consts[m.group(1)] = int(m.group(2))
        lo, hi = hp.func(r"^struct llama_hparams \{")
        self.hp_lo, self.hp_hi = lo, hi
        self.reads, self.rules, self.tensors, self.dups = [], [], [], []
        self.mm_reads, self.mm_tensors = [], []
        self.targets = {}      # hparams field -> [(key, when, default, src)]

    # ---- conditions ----
    def cond1(self, c, pol, env, where, cmap, subst=None, tvars=None):
        if isinstance(c, tuple):
            _, subject, labels, alll = c
            v = env.get(subst_ids(subject, subst or {}).strip())
            if v is None:
                raise GenError(f"{where}: switch ({subject}) has no static value")
            hit = v in labels or ("default" in labels and v not in alll)
            return hit == pol
        c = subst_ids(c, subst or {})
        v = static_eval(c, env)
        if v is not None:
            return bool(v) == pol
        k = norm(c)
        if k in cmap:
            r = cmap[k]
        else:
            r = None
            if tvars:
                m = re.match(r"^(!?)\s*([\w.\[\]>-]+?)\s*(?:(==|!=)\s*(nullptr|NULL))?$", k)
                if m and m.group(2) in tvars:
                    name, tid = tvars[m.group(2)]
                    neg = (m.group(1) == "!") != (m.group(3) == "==")
                    r = ("!" if neg else "") + f"has_tensor('{name}', {'il' if '%d' in name else 0})"
            if r is None:
                r = translate(k, where)
        if r is True or r is False:
            return r == pol
        return r if pol else f"!({r})"

    def cond(self, stack, env, where, cmap, subst=None, tvars=None, extra=()):
        parts = list(extra)
        for c, pol in conds_of(stack):
            r = self.cond1(c, pol, env, where, cmap, subst, tvars)
            if r is False:
                return False
            if r is True:
                continue
            parts.append(r)
        parts = [p for p in parts if p != "1"]
        if "0" in parts:
            return False
        return " && ".join(f"({p})" if len(parts) > 1 else p for p in parts) if parts else "1"

    def flag(self, text, env, where, cmap, subst=None):
        t = subst_ids(text.strip(), subst or {})
        if t in ("true", "false"):
            return "1" if t == "true" else "0"
        r = self.cond1(t, True, env, where, cmap, subst)
        return "1" if r is True else ("0" if r is False else r)

    # ---- types of C++ targets ----
    def hp_field(self, f, where):
        d = find_decl(self.t(LH), f, self.hp_lo, self.hp_hi, backward=False)
        if not d:
            raise GenError(f"{where}: hparams.{f} not found in struct llama_hparams")
        return d

    def ctype_of(self, src, n, lo, target, members, where):
        t = target.strip()
        if t.startswith("hparams."):
            ty, line, init = self.hp_field(t[len("hparams."):], where)
            return parse_ctype(ty, self.consts, where), init, self.t(LH).at(line)
        if t.startswith("model.hparams.") or t.startswith("hparams->"):
            raise GenError(f"{where}: unexpected target {t}")
        last = t.split(".")[-1]
        if "." not in t:
            d = find_decl(src, last, lo, n)
            if d:
                return parse_ctype(d[0], self.consts, where), d[2], src.at(d[1])
        for rel in members:
            ms = self.t(rel)
            d = find_decl(ms, last, 1, len(ms.lines), backward=False)
            if d:
                return parse_ctype(d[0], self.consts, where), d[2], ms.at(d[1])
        raise GenError(f"{where}: no declaration of {t}")

    # ---- key reads of the text model ----
    def kid_of(self, src, n, lo, arg, where):
        a = arg.strip()
        m = re.match(r"^(?:ml\.)?(?:llm_kv|kv)\((LLM_KV_\w+)\)(?:\.c_str\(\))?$", a) or re.match(r"^(LLM_KV_\w+)$", a)
        if m:
            return m.group(1)
        m = re.match(r"^(\w+)(?:\.c_str\(\))?$", a)
        if m:
            rx = re.compile(r"\b" + m.group(1) + r"\s*=\s*(?:ml\.)?(?:llm_kv|kv)\((LLM_KV_\w+)\)")
            for k in range(n, lo - 1, -1):
                mm = rx.search(src.lines[k - 1])
                if mm:
                    return mm.group(1)
        raise GenError(f"{where}: cannot resolve the key of {arg!r}")

    def add_read(self, key, kid, via, forms, extra, req, when, where, also=()):
        r = {"key": key, "id": kid, "via": via, "forms": forms, "required": req, "when": when,
             "src": [where] + list(also)}
        r.update(extra)
        self.reads.append(r)

    def scan_model_reads(self, rel, fpat, env, members):
        src = self.t(rel)
        lo, hi = src.func(fpat)
        guards = []
        for n, stmt, stack in statements(src, lo, hi):
            where = src.at(n)
            sc = code_only(stmt)
            if any(e[0] == "lambda" for e in stack):
                if re.search(r"get_key|get_arr|gguf_find_key", sc):
                    raise GenError(f"{where}: a read inside a lambda")
                continue
            reads_here = re.search(r"(?<![\w>.])(?:ml\.)?(get_key_or_arr|get_key|get_arr_n|get_arr)\s*\(|gguf_find_key\s*\(\s*(?:ctx|metadata)\b|"
                                   r"qwen4exp_require_(?:nonzero|arr_len)\s*\(|load_bpe_ranks\s*\(", sc)
            st = stmt.strip().lstrip("}").strip()
            if reads_here and re.match(r"^(if|else if|while|for)\b", st) and not code_only(st).rstrip().endswith("{"):
                raise GenError(f"{where}: a read in a one-statement if/loop")
            if re.match(r"^return\b", code_only(st)):
                w = self.cond(stack, env, where, CONDITIONS, extra=guards)
                if w is not False:
                    guards.append("0" if w == "1" else f"!({w})")
                continue
            if not reads_here:
                continue
            when = self.cond(stack, env, where, CONDITIONS, extra=guards)
            if when is False:
                continue
            self.reads_of_stmt(src, n, lo, stmt, when, env, members, where)

    def reads_of_stmt(self, src, n, lo, stmt, when, env, members, where):
        for via in ("get_key_or_arr", "get_key", "get_arr_n", "get_arr"):
            for args, _ in find_calls(stmt, via):
                if args and args[0].strip() == "std::get<0>(it)":
                    self.special_table(src, n, lo, args, when, where)
                    continue
                kid = self.kid_of(src, n, lo, args[0], where)
                key, ksrc = self.n.key(kid, where)
                if via == "get_arr_n":
                    req = self.flag(args[2], env, where, CONDITIONS) if len(args) > 2 else "1"
                    self.add_read(key, kid, via, [{"type": "arr", "elem": ["*"]}], {}, req, when, where, [ksrc])
                    continue
                ct, init, tsrc = self.ctype_of(src, n, lo, args[1], members, where)
                extra = {}
                if via == "get_key":
                    if ct[0] != "scalar":
                        raise GenError(f"{where}: get_key into {ct}")
                    forms = [{"type": SCALAR_GT[ct[1]]}]
                    ri = 2
                elif via == "get_key_or_arr":
                    if ct[0] == "array":
                        forms = [{"type": "arr", "elem": elem_types(ct[1], True, where), "len_op": "==",
                                  "len": translate(args[2], where)}, {"type": SCALAR_GT[ct[1]]}]
                        ri = 3
                    elif ct == ("scalar", "uint32_t"):
                        forms, extra, ri = [{"type": "u32"}], {"array_absent": True}, 2
                    else:
                        raise GenError(f"{where}: get_key_or_arr into {ct}")
                else:
                    if ct[0] == "vector":
                        forms = [{"type": "arr", "elem": elem_types(ct[1], False, where)}]
                    elif ct[0] == "array":
                        forms = [{"type": "arr", "elem": elem_types(ct[1], True, where), "len_op": "<=", "len": str(ct[2])}]
                    else:
                        raise GenError(f"{where}: get_arr into {ct}")
                    extra, ri = {"scalar_absent": True}, 2
                req = self.flag(args[ri], env, where, CONDITIONS) if len(args) > ri else "1"
                self.add_read(key, kid, via, forms, extra, req, when, where, [ksrc, tsrc])
                t = args[1].strip()
                if t.startswith("hparams.") and ct[0] == "scalar":
                    self.targets.setdefault(t[len("hparams."):], []).append((key, when, init, where))
        for args, _ in find_calls(stmt, "qwen4exp_require_nonzero", ()):
            kid = args[1].strip()
            key, ksrc = self.n.key(kid, where)
            t = args[2].strip()
            if t.startswith("hparams."):
                ty, line, init = self.hp_field(t[len("hparams."):], where)
            else:
                d = find_decl(src, t, lo, n)
                init = d[2] if d else None
            dflt = init if (init and re.match(r"^\d+$", init)) else "0"
            fdef = self.t(QX).one(r"^static void qwen4exp_require_nonzero\(")
            self.rules.append({"id": f"qwen4exp.nonzero:{key}", "expr": f"key_or('{key}', {dflt}) > 0", "when": when,
                               "src": [where, self.t(QX).at(fdef)]})
        for args, _ in find_calls(stmt, "qwen4exp_require_arr_len", ()):
            kid = args[1].strip()
            key, ksrc = self.n.key(kid, where)
            fdef = self.t(QX).one(r"^static void qwen4exp_require_arr_len\(")
            inner = self.t(QX).one(r"ml\.get_arr_n\(kid, n_arr, true\);")
            self.add_read(key, kid, "get_arr_n", [{"type": "arr", "elem": ["*"]}], {}, "1", when, where,
                          [ksrc, self.t(QX).at(inner)])
            self.rules.append({"id": f"qwen4exp.arr_len:{key}", "expr": f"arr_len('{key}') >= {translate(args[2], where)}",
                               "when": when, "src": [where, self.t(QX).at(fdef)]})
        for m in re.finditer(r"gguf_find_key\s*\(\s*(?:ctx|metadata)\s*,\s*([^;]*?)\)\s*;", stmt):
            arg = m.group(1).strip()
            kid = self.kid_of(src, n, lo, arg, where)
            self.find_key_read(kid, when, where)
        if find_calls(stmt, "load_bpe_ranks", ()):
            ls = self.t(LV)
            fl = ls.one(r"const int merges_keyidx = gguf_find_key\(ctx, kv\(LLM_KV_TOKENIZER_MERGES\)\.c_str\(\)\);")
            self.find_key_read("LLM_KV_TOKENIZER_MERGES", when, where, [ls.at(fl)])

    def find_key_read(self, kid, when, where, also=()):
        if kid not in FIND_KEY_READS:
            raise GenError(f"{where}: gguf_find_key({kid}) has no entry in FIND_KEY_READS")
        spec, required, pins = FIND_KEY_READS[kid]
        key, ksrc = self.n.key(kid, where)
        form = {"type": "arr", "elem": spec["elem"]}
        if "len" in spec:
            op, ln = spec["len"].split(" ", 1)
            form["len_op"], form["len"] = op, ln
        self.add_read(key, kid, "gguf_find_key", [form], {"scalar_absent": False}, "1" if required else "0", when,
                      where, [ksrc] + list(also) + self.t.pins(pins))

    def special_table(self, src, n, lo, args, when, where):
        k = n
        while k > lo and "special_token_types = {" not in src.lines[k - 1]:
            k -= 1
        if k == lo:
            raise GenError(f"{where}: no special_token_types table above")
        a, b = src.body(k)
        ct, _, tsrc = self.ctype_of(src, n, lo, args[1], [], where)
        for j in range(a, b + 1):
            m = re.search(r"\{\s*(LLM_KV_\w+)\s*,\s*special_\w+\s*\}", src.lines[j - 1])
            if m:
                key, ksrc = self.n.key(m.group(1), where)
                self.add_read(key, m.group(1), "get_key", [{"type": SCALAR_GT[ct[1]]}], {}, "0", when, src.at(j),
                              [where, ksrc, tsrc])

    # ---- tensors of the text model ----
    def walk(self, src, lo, hi, ctx):
        guards = []
        lambdas = ctx["lambdas"]
        for n, stmt, stack in statements(src, lo, hi):
            where = src.at(n)
            if any(e[0] == "lambda" for e in stack):
                continue
            s = subst_ids(stmt.strip(), ctx["subst"])
            sc = code_only(s)
            m = re.match(r"^(?:const\s+)?auto\s+(\w+)\s*=\s*\[[^\]]*\]\s*\((.*)\)\s*(?:->[^{]*)?\{$", s)
            if m:
                params = [re.split(r"[\s&*]+", p.split("=")[0].strip())[-1] for p in split_args(m.group(2))]
                lambdas[m.group(1)] = (src, n, src.body(n), params)
                continue
            st = sc.lstrip("}").strip()
            ml_ = re.match(r"^const\s+(?:" + "|".join(INT_CTYPES) + r")\s+(\w+)\s*=\s*(.+);$", stmt.strip())
            if ml_ and ctx.get("inline_locals"):
                # a helper's locals depend on its parameters: they go into the shapes as expressions
                ctx["subst"][ml_.group(1)] = "(" + subst_ids(ml_.group(2), ctx["subst"]) + ")"
                continue
            if re.match(r"^return\b", st):
                w = self.cond(stack, ctx["env"], where, ctx["cmap"], ctx["subst"], ctx["tvars"], extra=guards)
                if w is not False:
                    guards.append("0" if w == "1" else f"!({w})")
                continue
            calls_ct = find_calls(s, "create_tensor", ())
            calls_l = [(name, a) for name in list(lambdas) for a, _ in find_calls(s, name, ())]
            calls_h = [(name, a) for name in ("create_tensor_qkv", "create_tensor_gate_up_exps") for a, _ in find_calls(s, name, ())]
            if not (calls_ct or calls_l or calls_h):
                continue
            if re.match(r"^(if|else if|while|for)\b", st) and not st.endswith("{"):
                raise GenError(f"{where}: a tensor in a one-statement if/loop")
            when = self.cond(stack, ctx["env"], where, ctx["cmap"], ctx["subst"], ctx["tvars"], extra=ctx["conds"] + guards)
            if when is False:
                continue
            layer = ctx["layer"]
            for e in stack:
                if e[0] == "loop":
                    lm = re.match(r"^for\s*\(\s*(?:int|uint32_t|int64_t|size_t)\s+il\s*=\s*(.+?);\s*il\s*<\s*(.+?);\s*\+\+il\s*\)$",
                                  subst_ids(e[1], ctx["subst"]))
                    if not lm:
                        raise GenError(f"{where}: a tensor in a loop that is not a layer loop: {e[1]}")
                    layer = [translate(lm.group(1), where), translate(subst_ids(lm.group(2), ctx.get("loop_subst", {})), where)]
            for args, off in calls_ct:
                self.tensor_of(s, args, off, when, layer, where, ctx)
            for name, args in calls_l:
                lsrc, ln, (blo, bhi), params = lambdas[name]
                if len(params) != len(args):
                    raise GenError(f"{where}: {name} takes {len(params)} arguments")
                sub = dict(ctx["subst"])
                sub.update({p: (a.strip() if re.match(r"^[\w.\[\]>-]+$", a.strip()) else f"({a.strip()})")
                            for p, a in zip(params, args)})
                sub2 = dict(ctx)
                sub2.update({"subst": sub, "conds": [] if when == "1" else [when], "layer": layer,
                             "call": ctx.get("call", []) + [where]})
                self.walk(lsrc, blo + 1, bhi - 1, sub2)
            for name, args in calls_h:
                hs = self.t(LM)
                hl = hs.one(r"^void llama_model_base::" + name + r"\(")
                sig = " ".join(hs.lines[k - 1] for k in range(hl, hl + 4))
                sig = sig[sig.index("(") + 1:sig.index(")")]
                params = [re.split(r"[\s&*]+", p.strip())[-1] for p in split_args(sig)]
                if len(params) != len(args):
                    raise GenError(f"{where}: {name} takes {len(params)} arguments")
                sub = {p: (a.strip() if re.match(r"^[\w.\[\]>-]+$", a.strip()) else f"({a.strip()})") for p, a in zip(params, args)}
                blo, bhi = hs.body(hl)
                sub2 = dict(ctx)
                sub2.update({"subst": sub, "conds": [] if when == "1" else [when], "layer": layer, "lambdas": {},
                             "call": ctx.get("call", []) + [where], "inline_locals": True})
                self.walk(hs, blo + 1, bhi - 1, sub2)

    def tensor_of(self, s, args, off, when, layer, where, ctx):
        tn = find_calls(args[0], "tn", ())
        if len(tn) != 1:
            raise GenError(f"{where}: cannot read the name of {args[0]!r}")
        ta = [a.strip() for a in tn[0][0]]
        tid, suffix, bid = ta[0], None, None
        rest = ta[1:]
        if rest and literal(rest[0]) is not None:
            suffix = literal(rest[0])
            rest = rest[1:]
        if rest:
            bid = rest[0]
        if bid is not None and bid != "il" and not bid.isdigit():
            raise GenError(f"{where}: block number {bid!r}")
        name, nsrc = self.n.tensor_name(tid, suffix, bid, where)
        shape = args[1].strip()
        if not (shape.startswith("{") and shape.endswith("}")):
            raise GenError(f"{where}: shape {shape!r}")
        ne = [translate(x, where) for x in split_args(shape[1:-1])]
        flags = [f.strip() for f in args[2].split("|")]
        consts = {f for f in flags if f.startswith("TENSOR_")}
        bases = [f for f in flags if not f.startswith("TENSOR_") and f != "0"]
        unknown = consts - {"TENSOR_NOT_REQUIRED", "TENSOR_DUPLICATED", "TENSOR_ALLOW_RESHAPE", "TENSOR_SKIP_IF_VIRTUAL",
                            "TENSOR_READ_LAZY", "TENSOR_NO_SCALE"}
        if unknown or len(bases) > 1:
            raise GenError(f"{where}: flags {args[2]!r}")
        if "TENSOR_DUPLICATED" in consts:
            self.dups.append({"name": name, "src": where})
            return
        req = "0" if "TENSOR_NOT_REQUIRED" in consts else (ctx["flags_map"][bases[0]] if bases else "1")
        op, osrc = self.n.op(tid)
        target = re.match(r"^(?:[\w:<>*&\s]+\s)?([\w.\[\]>-]+)\s*=\s*$", s[:off].split(";")[-1].lstrip("}").strip() + " ")
        if target:
            ctx["tvars"][target.group(1)] = (name, tid)
        if "%d" in name and layer is None:
            raise GenError(f"{where}: {name} outside a layer loop")
        e = {"name": name, "ne": ne, "reshape": "TENSOR_ALLOW_RESHAPE" in consts, "required": req, "when": when,
             "layers": layer if "%d" in name else None, "op": op,
             "mm": op in ("GGML_OP_MUL_MAT", "GGML_OP_MUL_MAT_ID") and suffix == "weight" and "TENSOR_NO_SCALE" not in consts,
             "unused": op == "GGML_OP_NONE", "lazy": "TENSOR_READ_LAZY" in consts,
             "src": [where] + ctx.get("call", []) + [nsrc, osrc]}
        self.tensors.append(e)

    # ---- the mmproj ----
    MM_GETTERS = {"get_bool": [{"type": "bool"}], "get_i32": [{"type": "i32"}], "get_u32": [{"type": "u32"}],
                  "get_f32": [{"type": "f32"}], "get_string": [{"type": "str"}],
                  "get_arr_int": [{"type": "arr", "elem": ["i32"]}], "get_arr_f32": [{"type": "arr", "elem": ["f32"]}]}

    def mt_name(self, arg, where, prefix):
        a = arg.strip()
        m = re.match(r"^((?:KEY|TN)_\w+)$", a)
        if m:
            if m.group(1) not in self.n.mt:
                raise GenError(f"{where}: {m.group(1)} is not defined in mtmd-impl.h")
            fmt, ln = self.n.mt[m.group(1)]
            if "%" in fmt:
                raise GenError(f"{where}: {m.group(1)} needs arguments")
            return fmt, self.n.mi.at(ln)
        fa = find_calls(a, "mtmd_format", ())
        if len(fa) == 1 and a.startswith("mtmd_format"):
            args = [x.strip() for x in fa[0][0]]
            if args[0] not in self.n.mt:
                raise GenError(f"{where}: {args[0]} is not defined in mtmd-impl.h")
            fmt, ln = self.n.mt[args[0]]
            vals = []
            for x in args[1:]:
                if x == "prefix":
                    vals.append(prefix)
                elif x == "il":
                    vals.append("%d")
                elif x.isdigit():
                    vals.append(x)
                elif literal(x) is not None:
                    vals.append(literal(x))
                else:
                    raise GenError(f"{where}: name argument {x!r}")
            parts = re.split(r"(%[sd])", fmt)
            out, k = [], 0
            for ptxt in parts:
                if ptxt in ("%s", "%d"):
                    if k >= len(vals):
                        raise GenError(f"{where}: {args[0]} takes more arguments")
                    out.append(vals[k])
                    k += 1
                else:
                    out.append(ptxt)
            if k != len(vals):
                raise GenError(f"{where}: {args[0]} takes fewer arguments")
            return "".join(out), self.n.mi.at(ln)
        raise GenError(f"{where}: cannot read the name {arg!r}")

    def scan_mm(self, fpat, kind, lo_hi=None):
        src = self.t(MT)
        lo, hi = lo_hi or src.func(fpat)
        guards = []
        lambdas = set()
        prefix = "vision" if kind == "keys" else "v"
        env = dict(ENV_MTMD)
        for n, stmt, stack in statements(src, lo, hi):
            where = src.at(n)
            sc = code_only(stmt)
            st = sc.lstrip("}").strip()
            m = re.match(r"^(?:const\s+)?auto\s+(\w+)\s*=\s*\[", st)
            if m:
                lambdas.add(m.group(1))
                continue
            if any(e[0] == "lambda" for e in stack):
                continue
            if re.match(r"^return\b", st):
                w = self.cond(stack, env, where, MMPROJ_CONDITIONS, extra=guards)
                if w is not False:
                    guards.append("0" if w == "1" else f"!({w})")
                continue
            hits = []
            if kind == "keys":
                for g in self.MM_GETTERS:
                    hits += [(g, a) for a, _ in find_calls(stmt, g, ())]
            else:
                hits = [("get_tensor", a) for a, _ in find_calls(stmt, "get_tensor", ())]
            others = [l for l in lambdas if l != "get_tensor" and find_calls(stmt, l, ())]
            if not hits and not others:
                continue
            when = self.cond(stack, env, where, MMPROJ_CONDITIONS, extra=guards)
            if when is False:
                continue
            if others:
                raise GenError(f"{where}: {others} called on the {PROJECTOR} path")
            layer = None
            for e in stack:
                if e[0] == "loop":
                    lm = re.match(r"^for\s*\(\s*int\s+il\s*=\s*0;\s*il\s*<\s*n_layers_to_load;\s*\+\+il\s*\)$", e[1])
                    if not lm:
                        raise GenError(f"{where}: a read in a loop: {e[1]}")
                    layer = ["0", "mm_n_layer"]
            for g, args in hits:
                name, nsrc = self.mt_name(args[0], where, prefix)
                req = self.flag(args[1], env, where, MMPROJ_CONDITIONS) if len(args) > 1 else "1"
                if kind == "keys":
                    if len(args) > 2:
                        req = self.flag(args[2], env, where, MMPROJ_CONDITIONS)
                    else:
                        req = "1"
                    if "%d" in name or "%s" in name:
                        raise GenError(f"{where}: key {name}")
                    r = {"key": name, "id": args[0].strip(), "via": g, "forms": self.MM_GETTERS[g], "required": req,
                         "when": when, "src": [where, nsrc]}
                    self.mm_reads.append(r)
                    if g == "get_u32":
                        self.mm_rules_u32.append((name, when, where))
                else:
                    if "%d" in name and layer is None:
                        raise GenError(f"{where}: {name} outside the layer loop")
                    self.mm_tensors.append({"name": name, "required": req, "when": when,
                                            "layers": layer if "%d" in name else None, "src": [where, nsrc]})


# Run-time conditions of the tensor loader (beyond what translates by itself).
CONDITIONS_T = {
    # the check takes the load with the MTP block (load_mtp, the stricter one: TENSOR_SKIP only drops requirements)
    "trunk_flags & TENSOR_SKIP": False,
    "mtp_flags & TENSOR_SKIP": False,
    "!hparams.is_recr(il)": "!is_recr(il)",
    "hparams.is_ple(il)": "is_ple(il)",
}
CONDITIONS_T_PINS = [P(LM, r"^    if \(!ml\.load_mtp\) \{$"), P(LM, r"^        mtp \|= TENSOR_SKIP;$")]
MMPROJ_CONDITIONS["proj_type.empty()"] = "!has('clip.projector_type')"

INT_CTYPES = ("int", "int64_t", "uint32_t", "int32_t", "size_t")


def unrle(runs):
    out = []
    for v, k in runs:
        out += [v] * k
    return out


def fnv1a64(data):
    h = 0xcbf29ce484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001b3) & 0xffffffffffffffff
    return h


def types_signature(names, types):
    return "%016x" % fnv1a64("".join(f"{n}={t}\n" for n, t in sorted(zip(names, types))).encode())


def collect_locals(g, src, lo, hi, out, where_fn):
    """const integer locals of a function body (lambdas included): name -> (expr, src)."""
    rx = re.compile(r"^const\s+(" + "|".join(INT_CTYPES) + r")\s+(\w+)\s*=\s*(.+);$")
    for n, stmt, stack in statements(src, lo, hi):
        m = rx.match(code_only(stmt).strip() and stmt.strip())
        if not m:
            continue
        try:
            e = translate(m.group(3), src.at(n))
        except GenError:
            continue
        if m.group(2) in out and out[m.group(2)][0] != e:
            raise GenError(f"{src.at(n)}: local {m.group(2)} defined twice differently")
        out[m.group(2)] = (e, src.at(n))


def value_set(src, table):
    lo, hi = src.func(r"\b" + table + r" = \{")
    vals = []
    for n in range(lo + 1, hi):
        for m in re.finditer(r'"([^"]*)"', src.lines[n - 1]):
            vals.append(m.group(1))
    return vals, src.at(lo)


def pre_tokenizers(src):
    """The pre-tokenizer names the vocab loader accepts: the literals of its if-chain, from the empty() test to the throw."""
    end = src.one(r"unknown pre-tokenizer type: '%s'")
    lo = max(src.find(r"if \(tokenizer_pre\.empty\(\)\) \{", 1, end) or [0])
    if lo == 0:
        raise GenError(f"{src.rel}: no `if (tokenizer_pre.empty())` before line {end}")
    names = []
    for n in range(lo, end):
        for m in re.finditer(r'\btokenizer_pre == "([^"]*)"', strip_comment(src.lines[n - 1])):
            if m.group(1) not in names:
                names.append(m.group(1))
    if "default" not in names:
        raise GenError(f"{src.rel}:{lo}-{end}: the pre-tokenizer chain has no \"default\"")
    return [""] + names


def registry(tree, names):
    exact, patterns = {}, {}

    def add(k, at):
        if "*" in k:
            patterns.setdefault(k, at)
        else:
            exact.setdefault(k, at)

    for kid, (fmt, n) in sorted(names.kv.items()):
        add(re.sub(r"%[sd]", "*", fmt.replace("%s", ARCH, 1) if fmt.startswith("%s") else fmt), names.a.at(n))
    cp = tree("gguf-py/gguf/constants.py")
    lo = cp.one(r"^class Keys:")
    for n in range(lo + 1, len(cp.lines) + 1):
        line = cp.lines[n - 1]
        if line and not line[0].isspace() and not line.startswith("#"):
            break
        m = re.match(r'\s+[A-Z_0-9]+\s*(?::\s*\w+\s*)?=\s*"([^"]+)"\s*(?:#.*)?$', line)
        if m:
            add(re.sub(r"\{[^}]*\}", "*", m.group(1).replace("{arch}", ARCH)), cp.at(n))
    qs = tree("tools/quantize/quantize.cpp")
    for n in qs.find(r'static const char \* const LLM_KV_QUANTIZE_\w+\s*=\s*"'):
        add(re.search(r'"([^"]+)"', qs.lines[n - 1]).group(1), qs.at(n))
    for k, (fmt, n) in sorted(names.mt.items()):
        if not k.startswith("KEY_"):
            continue
        if "%s" in fmt:
            for p in ("vision", "audio", "gen.audio"):
                add(fmt.replace("%s", p, 1).replace("%d", "*"), names.mi.at(n))
        else:
            add(fmt.replace("%d", "*"), names.mi.at(n))
    return {"exact": dict(sorted(exact.items())), "patterns": dict(sorted(patterns.items()))}


def build(llama_dir, root):
    tree = Tree(llama_dir)
    if os.path.isdir(os.path.join(llama_dir, ".git")):
        head = subprocess.run(["git", "-C", llama_dir, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        if head != SPEC_COMMIT:
            raise GenError(f"{llama_dir} is at {head}, not {SPEC_COMMIT}")
    for up, ven in VENDORED_FILES.items():
        with open(os.path.join(root, VENDORED, ven), "rb") as f:
            if f.read() != tree(up).raw:
                raise GenError(f"{VENDORED}/{ven} differs from {up} at {SPEC_REF}")
    g = Gen(tree)
    g.mm_rules_u32 = []
    envm = dict(ENV_MODEL)
    g.scan_model_reads(LL, r"^llama_model_loader::llama_model_loader\($", envm, ["src/llama-model-loader.h"])
    g.scan_model_reads(LM, r"^void llama_model_base::load_hparams\(llama_model_loader & ml\) \{$", envm, [LMH])
    g.scan_model_reads(LM, r"^void llama_model_base::load_hparams_hadamard\(", envm, [LMH])
    g.scan_model_reads(QX, r"^void llama_model_qwen4exp::load_arch_hparams\(", envm, [LMH])
    g.scan_model_reads(LV, r"^void llama_vocab::impl::load\(llama_model_loader & ml, const LLM_KV & kv\) \{$",
                       dict(envm, **ENV_VOCAB), [LV, "src/llama-vocab.h"])
    g.scan_model_reads(LM, r"^void llama_prec_policy::load\(", envm, [LMH])

    # the tensors
    qx = tree(QX)
    lo, hi = qx.func(r"^void llama_model_qwen4exp::load_arch_tensors\(")
    cmap = dict(CONDITIONS_T)
    ctx = {"subst": {}, "conds": [], "layer": None, "lambdas": {}, "tvars": {}, "env": envm, "cmap": cmap,
           "flags_map": {"trunk_flags": "trunk_req", "mtp_flags": "mtp_req"}}
    g.walk(qx, lo + 1, hi - 1, ctx)

    # the values the shapes use
    local = {}
    lm = tree(LMH)
    ml0 = lm.one(r"^#define LLAMA_LOAD_LOCALS \\$")
    for n in range(ml0 + 1, ml0 + 40):
        m = re.search(r"const\s+(?:int|int64_t)\s+(\w+)\s*=\s*(.+?);\s*GGML_UNUSED", lm.lines[n - 1])
        if m:
            e = translate(m.group(2), lm.at(n))
            if e != m.group(1):
                local[m.group(1)] = (e, lm.at(n))
        if not lm.lines[n - 1].rstrip().endswith("\\"):
            break
    collect_locals(g, qx, lo, hi, local, None)
    vars_ = {}
    for name, e, pins in VARS:
        vars_[name] = {"expr": e, "src": tree.pins(pins)}
    layer_funcs = {name: {"expr": e, "src": tree.pins(pins)} for name, e, pins in LAYER_FUNCS}

    rules = [{"id": i, "expr": e, "when": w, "src": tree.pins(p)} for i, e, w, p in RULES + EXTRA_RULES] + g.rules
    for kid, table, rel, pins in VALUE_SETS:
        key, _ = g.n.key(kid, "VALUE_SETS")
        vals, at = value_set(tree(rel), table)
        rules.append({"id": f"value:{key}", "expr": " || ".join(f"key('{key}') == '{v}'" for v in vals),
                      "when": f"has('{key}')", "src": [at] + tree.pins(pins)})
    pre_id, pre_when, pre_pins = PRE_RULE
    rules.append({"id": pre_id, "expr": " || ".join(f"key_or('tokenizer.ggml.pre', '') == '{v}'" for v in pre_tokenizers(tree(LV))),
                  "when": pre_when, "src": tree.pins(pre_pins)})
    rules.append({"id": "qwen4exp.ple_scale_f32", "expr": "tensor_type('per_layer_token_embd.scale') == 0",
                  "when": "has_tensor('per_layer_token_embd.scale', 0)",
                  "src": [qx.at(qx.one(r"throw std::runtime_error\(format\(\"%s must be F32\", per_layer_tok_embd_s->name\)\);"))]})

    # every name an expression uses is defined: hparams fields from their reads
    def exprs():
        for v in vars_.values():
            yield v["expr"]
        for v in layer_funcs.values():
            yield v["expr"]
        for r in g.reads:
            yield r["when"]
            yield r["required"]
            for f in r["forms"]:
                if "len" in f:
                    yield f["len"]
        for r in rules:
            yield r["expr"]
            yield r["when"]
        for t in g.tensors:
            yield t["when"]
            yield t["required"]
            yield from t["ne"]
            if t["layers"]:
                yield from t["layers"]

    for _ in range(20):
        missing = set()
        for e in list(exprs()):
            missing |= {i for i in expr_idents(e) if i not in vars_}
        if not missing:
            break
        for i in sorted(missing):
            if i in local:
                vars_[i] = {"expr": local[i][0], "src": [local[i][1]]}
            elif i.startswith("hp_") and i[3:] in g.targets:
                keys = {k for k, _, _, _ in g.targets[i[3:]]}
                if len(keys) != 1:
                    raise GenError(f"hparams.{i[3:]} is read from {sorted(keys)}")
                key, when, init, where = g.targets[i[3:]][0]
                d = init if (init and re.match(r"^-?\d+$", init)) else "0"
                ty, line, _ = g.hp_field(i[3:], where)
                e = f"key_or('{key}', {d})" if when == "1" else f"({when}) ? key_or('{key}', {d}) : {d}"
                vars_[i] = {"expr": e, "src": [where, tree(LH).at(line)]}
            elif i.startswith("hp_"):
                f = i[3:]
                ty, line, init = g.hp_field(f, "vars")
                raise GenError(f"hparams.{f} is used but not read from the file (declared {tree(LH).at(line)})")
            else:
                raise GenError(f"{i} is used but not defined")
    else:
        raise GenError("vars do not settle")

    # the mmproj
    mt = tree(MT)
    g.scan_mm(r"^    mtmd_model_loader\(const char \* fname,$", "keys")
    g.scan_mm(r"^    void load_hparams\(mtmd_model & model, mtmd_modality modality\) \{$", "keys")
    g.scan_mm(r"^    void load_tensors\(mtmd_model & model, ggml_backend_buffer_type_t buft, bool no_alloc\) \{$", "tensors")
    mm_rules = [{"id": i, "expr": e, "when": w, "src": tree.pins(p)} for i, e, w, p in MMPROJ_RULES]
    u32 = mt.at(mt.one(r"value %u for key '%s' exceeds INT32_MAX"))
    for key, when, where in g.mm_rules_u32:
        mm_rules.append({"id": f"mmproj.int32:{key}", "expr": f"key_or('{key}', 0) <= 2147483647", "when": when,
                         "src": [where, u32]})
    mm_vars = {name: {"expr": e, "src": tree.pins(p)} for name, e, p in MMPROJ_VARS}

    tmpl = tree(TEMPLATE)
    with open(os.path.join(root, TEMPLATE_COPY), "rb") as f:
        if f.read() != tmpl.raw:
            raise GenError(f"{TEMPLATE_COPY} differs from {TEMPLATE} at {SPEC_REF}")
    stubs = json.load(open(os.path.join(root, STUBS)))
    known = []
    for f in stubs["files"]:
        names = [t[0] for t in stubs["layouts"][f["layout"]]]
        types = unrle(f["types"])
        known.append({"path": f["path"], "size": f["size"], "sha256": f["sha256"], "tensors": len(names),
                      "types_fnv1a64": types_signature(names, types)})

    reg = registry(tree, g.n)

    def is_known(k):
        return k in reg["exact"] or any(re.fullmatch(re.escape(pt).replace(r"\*", r"[^.]+"), k) for pt in reg["patterns"])

    def check_keys(e, where):
        for fn, k in re.findall(r"\b(has|key|key_or|arr_len|arr_len_or|arr_at|arr_has|arr_max|arr_max_sum|arr_nz_common|"
                                r"arr_ranges_ok|is_arr)\(\s*'([^']*)'", e):
            if not is_known(k):
                raise GenError(f"{where}: {k!r} is not a known key")
        for k in re.findall(r"arr_(?:max_sum|ranges_ok)\(\s*'[^']*'\s*,\s*'([^']*)'", e):
            if not is_known(k):
                raise GenError(f"{where}: {k!r} is not a known key")

    for e in list(exprs()):
        check_keys(e, "model")
    for r in g.reads + g.mm_reads:
        if not is_known(r["key"]):
            raise GenError(f"{r['src'][0]}: {r['key']} is not a known key")
    for col in (mm_rules, list(mm_vars.values())):
        for r in col:
            for f in ("expr", "when"):
                if f in r:
                    check_keys(r[f], "mmproj")
    type_rules = []
    for m_, c, p_ in TYPE_RULES:
        e = {"class": c, "src": tree.pins(p_)}
        if m_.startswith("tensor:"):
            e["names"] = [g.n.tensor_name(t, "weight", "il" if "%d" in g.n.tensor[t][0] else None, "TYPE_RULES")[0]
                          for t in m_[len("tensor:"):].split("|")]
        elif m_.startswith("contains:"):
            e["contains"] = m_[len("contains:"):].split("|")
        elif m_.startswith("suffix:"):
            e["suffix"] = m_[len("suffix:"):]
        elif m_ == "ndims<=1":
            e["max_ndims"] = 1
        elif m_ == "*":
            e["any"] = True
        else:
            raise GenError(f"type rule {m_}")
        type_rules.append(e)

    man = {
        "format": "maya-qwen4moe spec manifest", "version": 1,
        "spec_ref": SPEC_REF, "spec_commit": SPEC_COMMIT, "arch": ARCH, "projector": PROJECTOR,
        "made_by": "tools/qwen4/make_spec_manifest.py (from the sources; do not edit by hand)",
        "notes": [
            "src is file:line in llama.cpp at spec_commit; ref/llama.cpp-qwen4 holds byte-identical copies of the qwen4exp files",
            "expressions: integers, 'strings', vars, il; has key key_or arr_len arr_len_or arr_at arr_has arr_max arr_max_sum "
            "arr_nz_common arr_ranges_ok is_arr has_tensor tensor_ne tensor_type count_layers max min is_recr is_ple; "
            "?: || && == != < <= > >= + - * / % ! (C semantics, 64-bit)",
            "a key form {type: arr, elem, len_op, len} is an array of one of elem with len_op len; {type: T} a value of type T",
            "scalar_absent: a value that is not an array counts as absent; array_absent: an array counts as absent",
            "tensors: name (%d = the layer), ne (the loader's shape; reshape: the element count only), required, when, layers [lo, hi)",
            "mm: a matmul weight that may carry <name>.scale and <name>.input_scale (F32)",
            "the check loads with the MTP block (load_mtp): TENSOR_SKIP, which only drops requirements, is never taken",
        ],
        "sources": {rel: s.sha256 for rel, s in sorted(tree.files.items())},
        "known_keys": reg,
        "model": {
            "vars": dict(sorted(vars_.items())),
            "layer_funcs": layer_funcs,
            "keys": g.reads,
            "rules": rules,
            "tensors": g.tensors,
            "duplicated": g.dups,
            "conditions_pinned": tree.pins(CONDITIONS_T_PINS),
        },
        "mmproj": {"vars": mm_vars, "keys": g.mm_reads, "rules": mm_rules, "tensors": g.mm_tensors},
        "layout_rules": [{"id": i, "text": t, "src": tree.pins(p)} for i, t, p in LAYOUT_RULES],
        "type_rules": type_rules,
        "type_classes": {k: {"types": v[0], "src": tree.pins(v[1])} for k, v in TYPE_CLASSES.items()},
        "template": {"path": TEMPLATE, "vendored": f"{VENDORED}/{VENDORED_FILES[TEMPLATE]}", "engine_copy": TEMPLATE_COPY,
                     "sha256": tmpl.sha256, "bytes": len(tmpl.raw)},
        "known_files": {"repo": stubs["repo"], "revision": stubs["revision"], "files": known},
    }
    return man


def main():
    ap = argparse.ArgumentParser(description="write tools/qwen4/spec_manifest.json from llama.cpp at " + SPEC_REF)
    ap.add_argument("--llama-cpp", default=os.environ.get("Q4_LLAMA_CPP") or
                    os.path.normpath(os.path.join(ROOT, "..", "..", "ggml-org", "llama.cpp")))
    ap.add_argument("--out", default=os.path.join(ROOT, "tools", "qwen4", "spec_manifest.json"))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    try:
        man = build(a.llama_cpp, ROOT)
    except GenError as e:
        print(f"make_spec_manifest: {e}", file=sys.stderr)
        return 1
    text = json.dumps(man, indent=1, sort_keys=False) + "\n"
    if a.check:
        with open(a.out) as f:
            if f.read() != text:
                print(f"make_spec_manifest: {a.out} is not what the sources give; rerun without --check", file=sys.stderr)
                return 1
        print(f"make_spec_manifest: {a.out} matches the sources")
        return 0
    with open(a.out, "w") as f:
        f.write(text)
    m = man["model"]
    print(f"make_spec_manifest: wrote {a.out}: {len(m['keys'])} key reads, {len(m['tensors'])} tensor entries, "
          f"{len(m['rules'])} rules, {len(man['mmproj']['keys'])} mmproj key reads, {len(man['mmproj']['tensors'])} "
          f"mmproj tensors, {len(man['known_keys']['exact'])} known keys, {len(man['known_files']['files'])} known files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
