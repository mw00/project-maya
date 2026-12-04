# Project Maya - qwen4moe
# Specification: llama.cpp PR #33626 (commit c1ba741d), MIT
"""Tokenizer goldens for serve/qwen4_tokenizer.py, from llama.cpp (c1ba741d): its `llama-tokenize` for the ids, and a
small probe of its vocabulary API (libllama, compiled here) for everything else.

Vocabularies (each stored whole in the goldens, so the test needs neither llama.cpp nor a GGUF):
  qwen4   the tiny Qwen4 GGUF's vocabulary as it is (bench/qwen4moe/q4tiny-full.gguf: pre "qwen4", 640 tokens,
          300 merges, the Qwen special tokens)
  qwen35  the same relabelled pre "qwen35" (no ignore_merges)
  edge    qwen4 with unused slots and a few tokens changed to reach the corners of the specification: plain words
          only reachable whole (ignore_merges), unknown / undefined / unused tokens, a control token named
          "unused", a control token that is an ordinary word ("fox"), overlapping user-defined tokens (longest first, by
          bytes), a fim token typed user-defined (llama.cpp makes it control), <|channel|> (made user-defined),
          <|end|> typed normal (made control), an empty token, a byte token and a merge result removed (their
          bytes fall back or are dropped), tokens a split would reach whole if it took a character Unicode 16
          added for a letter / mark / digit (llama.cpp's tables are Unicode 15.1), add_bos / add_eos on
  edge35  edge relabelled "qwen35"
Variants (a vocabulary above with GGUF keys added; no Qwen vocabulary sets them, llama.cpp honours them):
  qwen4-clean  qwen4 + tokenizer.ggml.clean_spaces = true (detokenize's clean-up passes)
  edge-space   edge + tokenizer.ggml.add_space_prefix = true (detokenize drops the first piece's leading space)
  edge-first   edge + tokenizer.ggml.metaspace.prepend_scheme = "first" (U+2581 before the first raw fragment)

cases: each text through `llama-tokenize -m VOCAB.gguf -f TEXT --no-escape --ids` with special tokens parsed (its
default) and with --no-parse-special, per vocabulary; for edge-first, llama_tokenize itself through the probe (the
probe's ids are checked equal to llama-tokenize's on the four vocabularies first).
llama_vocab, per vocabulary and variant, from the probe: llama_vocab_get_attr of every id, the ids
llama_vocab_is_eog takes, the special ids (llama_vocab_bos ... fim_sep; -1 none), add_bos / add_eos,
llama_token_to_piece of every id (special=true; "hidden": the ids special=false renders empty), and a digest of
llama_detokenize with (remove_special, unparse_special) = 00, 01, 10, 11 on every sequence: the special-parsed ids
of each text and the random id sequences of detok_sequences (vocabulary qwen4 / edge, as the variant's).  A
vocabulary or variant other than the file itself is written as a vocabulary-only GGUF in a temporary directory.

  python tools/qwen4/make_tokenize_goldens.py [--llama-cpp DIR] [--gguf PATH] [--out PATH] [--compare]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import q4gguf as G  # noqa: E402

DEFAULT_LLAMA = Path(os.environ.get("LLAMA_CPP_DIR", "/home/user/ggml-org/llama.cpp"))
DEFAULT_GGUF = ROOT / "bench" / "qwen4moe" / "q4tiny-full.gguf"
DEFAULT_OUT = ROOT / "tests" / "qwen4moe" / "tokenizer" / "goldens.json"
SEED = 20261204

# GPT-2 byte-level map (to name tokens by the bytes they stand for)
_KEEP = set(range(0x21, 0x7F)) | set(range(0xA1, 0xAD)) | set(range(0xAE, 0x100))
B2U = {}
for _b in range(256):
    B2U[_b] = chr(_b) if _b in _KEEP else chr(0x100 + sum(1 for _x in range(_b) if _x not in _KEEP))


def byte_level(text: str) -> str:
    return "".join(B2U[b] for b in text.encode("utf-8"))


# ---------------------------------------------------------------------------------------------------------------
# vocabularies

TOKENIZER_KEYS = ("tokenizer.ggml.model", "tokenizer.ggml.pre", "tokenizer.ggml.tokens", "tokenizer.ggml.token_type",
                  "tokenizer.ggml.merges")


def read_vocab(path: Path) -> dict:
    r = G.GGUFReader(path)
    meta = {k: r.get(k) for k in r.keys() if k.startswith("tokenizer.") and k not in TOKENIZER_KEYS
            and k != "tokenizer.chat_template"}
    return {"pre": r.get("tokenizer.ggml.pre"), "tokens": list(r.get("tokenizer.ggml.tokens")),
            "token_type": [int(t) for t in r.get("tokenizer.ggml.token_type")],
            "merges": list(r.get("tokenizer.ggml.merges")), "meta": meta}


def edge_vocab(base: dict) -> tuple[dict, dict]:
    """The "edge" vocabulary: unused [PAD] slots renamed and retyped, a few existing tokens changed."""
    v = json.loads(json.dumps(base))
    tokens, types = v["tokens"], v["token_type"]
    ids = {t: i for i, t in enumerate(tokens)}
    in_merges = set()
    for m in v["merges"]:
        left, right = m.split(" ", 1)
        in_merges.update(left)
        in_merges.update(right)
    hole_ascii = next(c for c in "Z~`|^" if c in ids and c not in in_merges)
    hole_byte = next(b for b in range(1, 32) if B2U[b] in ids and B2U[b] not in in_merges)
    pads = [i for i, t in enumerate(tokens) if t.startswith("[PAD")]
    plan = [   # (text, type, why)
        ("<|unused_0|>", 3, "control token named unused: control and unused"),
        ("fox", 3, "a control token that is an ordinary word"),
        ("<ov", 4, "user-defined, overlaps the next one"),
        ("vlap>", 4, "user-defined, longer: wins over <ov"),
        ("a b", 1, "a normal token with a character outside the byte map"),
        ("<unk>", 2, "unknown token"),
        ("zzz", 0, "undefined token reachable whole with ignore_merges (empty piece)"),
        ("<|channel|>", 3, "made user-defined by llama.cpp"),
        ("<|end|>", 1, "made control (end of generation) by llama.cpp"),
        ("", 1, "empty: llama.cpp names it [EMPTY_<id>]"),
        ("<xyz", 4, "user-defined, 4 characters / 4 bytes"),
        ("z\u00e9\u00e9", 4, "user-defined, 3 characters / 5 bytes: longer in bytes, so first"),
        ("hello", 1, "a word only reachable whole (ignore_merges)"),
        (byte_level(" world"), 1, "' world' only reachable whole"),
        (byte_level("\u4e2d\u6587"), 1, "'\u4e2d\u6587' only reachable whole"),
        (byte_level("\n\n\n"), 1, "three newlines only reachable whole"),
        ("qqq", 5, "unused token reachable whole with ignore_merges (empty piece)"),
        # letter / mark / number since Unicode 16, undefined in llama.cpp's 15.1 tables: a split that took them
        # for one would reach these whole
        (byte_level("a\u1c89"), 1, "a + U+1C89 (a letter since Unicode 16)"),
        (byte_level("\u0627\u0897"), 1, "alef + U+0897 (a mark since Unicode 16)"),
        (byte_level(" \U0001e5f1"), 1, "space + U+1E5F1 (a digit since Unicode 16)"),
    ]
    notes = {}
    for (text, ty, why), i in zip(plan, pads):
        if text and text in ids:
            raise SystemExit(f"edge vocabulary: {text!r} is already a token")
        tokens[i], types[i] = text, ty
        notes[i] = why
    tokens[ids["<|fim_prefix|>"]], types[ids["<|fim_prefix|>"]] = "<|fim_prefix|>", 4
    notes[ids["<|fim_prefix|>"]] = "fim token typed user-defined: llama.cpp makes it control"
    for text, why in ((hole_ascii, "byte token removed (ASCII): the byte is dropped"),
                      (B2U[hole_byte], "byte token removed (a control byte): the byte is dropped"),
                      (byte_level(" the"), "merge result removed: falls back to its single bytes")):
        i = ids[text]
        tokens[i] = f"<hole_{i}>"
        notes[i] = why
    v["meta"]["tokenizer.ggml.add_bos_token"] = True
    v["meta"]["tokenizer.ggml.add_eos_token"] = True
    return v, notes


def write_vocab_gguf(src: Path, vocab: dict, pre: str, out: Path) -> None:
    """A vocabulary-only GGUF: the source's other keys (its architecture's), this vocabulary, no tensors."""
    r = G.GGUFReader(src)
    w = G.GGUFWriter()
    for k in r.keys():
        if k.startswith("tokenizer.") or k == G.KEY_ALIGNMENT:
            continue
        vt, st = r.get_type(k)
        w.add(k, r.get(k), vt, st)
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_string("tokenizer.ggml.pre", pre)
    w.add_array("tokenizer.ggml.tokens", vocab["tokens"], G.STRING)
    w.add_array("tokenizer.ggml.token_type", vocab["token_type"], G.INT32)
    w.add_array("tokenizer.ggml.merges", vocab["merges"], G.STRING)
    for k, v in vocab["meta"].items():
        if isinstance(v, bool):
            w.add_bool(k, v)
        elif isinstance(v, int):
            w.add_uint32(k, v)
        elif isinstance(v, str):
            w.add_string(k, v)
    w.write(out)


# ---------------------------------------------------------------------------------------------------------------
# texts

def texts(specials: list[str], extra_words: list[str], fix_chars: list[str]) -> list[str]:
    s: list[str] = [
        "", " ", "  ", "a", "Hello", "Hello world", " Hello world", "Hello world!", "Hello, world.",
        "The quick brown fox jumps over the lazy dog.", "THE QUICK BROWN FOX", "tHe QuIcK bRoWn",
        "I'm here", "you're", "we've", "she'll", "he'd", "it's", "don't", "I'M", "YOU'RE", "WE'VE", "SHE'LL",
        "HE'D", "IT'S", "DON'T", "'s", "'t", "'re", "'ve", "'m", "'ll", "'d", "'S", "'T", "'Re", "'rE", "'vE",
        "'Ll", "'lL", "'x", "''", "'''s", "'s'", "' s", "x's", "1's", "'1", "'\u00e9", "\u2019s", "rock'n'roll",
        "'s's't", "'ll've", "'\n", "' ", "'", "'abc", "'S'", "('s)", "\"quoted\"",
        "0", "7", "42", "123", "1234567890", "3.14159", "-273.15", "1,000,000", "1e10", "0x1F", "12abc34", "abc123def",
        "\u0660\u0661\u0662", "\u096c\u096d", "\u2167\u2168", "\u00bd\u00bc", "\u2460\u2461", "\uff11\uff12\uff13",
        "a  b", "a   b", "a    b", "  leading", "trailing  ", "   ", "\t", "\t\t", "a\tb", "a\t\tb", "\ttabbed",
        "\n", "\n\n", "\n\n\n", "\r\n", "\r\n\r\n", "line1\nline2", "line1\r\nline2", "line1\n\nline2", " \n ",
        " \n\n x", "x \n\n y", "\r", "\r\r\n", "a\rb", "a \r\n b", "\n \n", "\t\n", "x\n", "x\n\n", "  \n  ",
        "\u3000\u5168\u89d2", "a\u00a0b", "\u00a0", "a\u2003b", "\u2028", "\u2029", "a\u0085b", "a\u202fb", "\u205f",
        "\u1680x", "a\x0bb", "a\x0cb", "\u200b", "a\u200bb", "\u200c\u200d", "\ufeffBOM", "\u2060",
        "caf\u00e9", "cafe\u0301", "na\u00efve", "\u00fcber", "Stra\u00dfe", "se\u00f1or", "\u0141\u00f3d\u017a",
        "\u03b1\u03b2\u03b3 \u0394\u03b5\u03bb\u03c4\u03b1", "\u041f\u0440\u0438\u0432\u0435\u0442 \u043c\u0438\u0440",
        "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645", "\u05e9\u05dc\u05d5\u05dd",
        "\u0928\u092e\u0938\u094d\u0924\u0947", "\u0939\u093f\u0928\u094d\u0926\u0940 \u092d\u093e\u0937\u093e",
        "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35", "\uc548\ub155\ud558\uc138\uc694", "\u3053\u3093\u306b\u3061\u306f",
        "\u30ab\u30bf\u30ab\u30ca", "\u4f60\u597d\uff0c\u4e16\u754c\uff01", "\u4e2d\u6587", "\u4e2d\u6587\u5b57",
        "\u6570\u5b57123", "\u6f22\u5b57\u3068\u304b\u306a", "\u1100\u1161\u11a8", "\u0f00\u0f01",
        "\U00020000\U0002a6d6", "\U0002ebf0\U0002ee5d", "\u0531\u0532", "\u10d0\u10d1",
        "e\u0301", "\u0301", "\u0301abc", "abc\u0301", "1\u0301", " \u0301", "\n\u0301", "a\u0308\u0304",
        "\u0915\u094d\u0937", "x\u20dd", "\u0301\u0302\u0303", ".\u0301", "'\u0301", "\u0e01\u0e34\u0e4d",
        "\U0001f600", "\U0001f600\U0001f601", "a\U0001f600b", " \U0001f600", "\U0001f44d\U0001f3fd",
        "\U0001f468\u200d\U0001f469\u200d\U0001f467", "\U0001f1fa\U0001f1f8", "\u2764\ufe0f", "#\ufe0f\u20e3",
        "\U0001f9d1\u200d\U0001f4bb code", "\u263a", "\u2603\u2602", "\u2190\u2192", "\u2211\u222b\u221a",
        "\u20ac100", "$5", "\u00a3\u00a5", "\u2500\u2502\u250c", "\u00a9\u00ae\u2122", "\u2026", "\u2014\u2013",
        "\x01", "\x7f", "a\x1fb", "\x1b[0m", "\ue000", "\uf8ff", "\uffff", "\U0010ffff", "\U000e0001", "\ufffd",
        "\ud800", "a\udfffb",
        "def main():\n    print(\"hi\")\n", "if (x == 1) { return y; }", "for i in range(10):\n\tpass",
        "#include <stdio.h>\nint main(void) { return 0; }", "const x = () => { return [1, 2, 3]; };",
        "{\"key\": \"value\", \"n\": [1, 2.5, null]}", "<div class=\"a\">text</div>", "SELECT * FROM t WHERE a=1;",
        "ls -la | grep foo > out.txt 2>&1", "x+=1;y-=2;z*=3", "a->b", "a::b", "a...b", "a!!b??", "!!!", "...",
        "=====", "----", "____", "#####", "***bold***", "`code`", "```python\nx = 1\n```", "- item\n- item",
        "https://example.com/path?q=1&r=2#frag", "user@example.com", "C:\\Users\\x\\file.txt", "~/dir/file",
        "    indented", "\t\tdouble tab", "mixed \t whitespace", "end.\n", "a.\n\nb", "x;\r\n", "(a)\n",
        "  # comment\n  x = 1  \n", "key:\n  - a\n  - b\n", "\"\"\"doc\"\"\"", "a\\nb", "a\\\\b", "0.5.\n",
    ]
    s += ["a" * 300, " " * 100, "\n" * 50, "\t" * 20, "1" * 200, "=" * 300, "ab" * 150, "\u4e2d" * 100,
          "\U0001f600" * 50, " a" * 100, "x \n" * 40, ("The quick brown fox. " * 20).strip()]
    s += [w for w in extra_words]
    s += [" " + w for w in extra_words] + [w + "s" for w in extra_words]
    for t in specials:
        s += [t, t + t, "x" + t + "y", " " + t + "\n", t[:-1], t[1:]]
    s += [
        "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n",
        "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nWhat's 2+2?<|im_end|>",
        "<think>\nreasoning here\n</think>\n\nanswer", "<tool_call>\n{\"name\": \"f\"}\n</tool_call>",
        "<|im_end|><|im_end|>", "<|im_end|> <|im_end|>", "<|im_end|>\n\n<|im_start|>", "a<|endoftext|>b",
        "<|im_end", "<|im_end|", "im_end|>", "<|im_ end|>", "<<|im_end|>>", "<|<|im_end|>|>",
        "<|vision_start|><|image_pad|><|image_pad|><|vision_end|>", "<|fim_prefix|>a<|fim_suffix|>b<|fim_middle|>",
        "<ovlap>", "<ov", "vlap>", "<ovvlap>", "<ov<ovlap>", "<xyz\u00e9\u00e9", "<xyz", "z\u00e9\u00e9",
        "<xyzz\u00e9\u00e9", "fox foxes a fox, firefox", "unused <|unused_0|>", "<unk> <unk>", "zzz zzz", "qqq", "a b",
        "hello world", "hello  world", "Hello world hello", "\u4e2d\u6587\u4e2d\u6587", "x\n\n\ny", "\n\n\n\n",
        "the thing the", " the", "ZZ~~``||^^", "\x01\x02\x03", "<|channel|>analysis<|message|>", "<|end|>",
        "[PAD600]", "[EMPTY_598]", "a\u1c89", " a\u1c89", "xa\u1c89 a\u1c89b", "\u1c89a", "\u0627\u0897",
        "\u0627\u0897\u0627", " \u0897", " \U0001e5f1", "a \U0001e5f1\U0001e5f2", "\U0001e5f1\u1c89\u0897",
    ]
    s += list(fix_chars)
    s += [" " + c + "x" for c in fix_chars[:6]] + ["a" + "".join(fix_chars[:6]) + "1"]
    rng = random.Random(SEED)
    palette = (list("abcXYZ019 '\"\t\n\r.,;!?-_()[]{}<>|/\\#@$%^&*=+~`") +
               ["\u00e9", "\u0301", "\u4e2d", "\u3042", "\u0430", "\u03b1", "\u0627", "\u0915", "\u094d", "\u00a0",
                "\u3000", "\u2003", "\u0660", "\u00bd", "\U0001f600", "\u200d", "\ufe0f", "\U0001f44d", "\u2028",
                "'s", "'LL", "  ", "\r\n", "\n\n", "<|", "|>", "fox", "<ov", "lap>", "z\u00e9"] + specials + fix_chars)
    for _ in range(120):
        s.append("".join(rng.choice(palette) for _ in range(rng.randint(1, 24))))
    out, seen = [], set()
    for t in s:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


# ---------------------------------------------------------------------------------------------------------------
# llama-tokenize

class Runner:
    def __init__(self, exe: Path, workdir: Path):
        self.exe, self.file, self.calls = exe, workdir / "text.txt", 0

    def run(self, model: Path, text: str, parse_special: bool, ids: bool) -> bytes:
        self.file.write_bytes(text.encode("utf-8", "surrogatepass"))
        args = [str(self.exe), "-m", str(model), "-f", str(self.file), "--no-escape", "--log-disable"]
        if ids:
            args.append("--ids")
        if not parse_special:
            args.append("--no-parse-special")
        p = subprocess.run(args, capture_output=True, timeout=120)
        self.calls += 1
        if p.returncode != 0:
            raise SystemExit(f"llama-tokenize failed ({p.returncode}) on {text!r}: {p.stderr.decode()[-400:]}")
        return p.stdout

    def ids(self, model, text, parse_special) -> list[int]:
        out = self.run(model, text, parse_special, True).decode().strip()
        return json.loads(out)

    def pieces(self, model, text, parse_special, ids) -> list[bytes]:
        """The non --ids output ("%6d -> '<piece>'" per token), split by the ids already known."""
        out = self.run(model, text, parse_special, False)
        pos, got = 0, []
        for k, tid in enumerate(ids):
            head = b"%6d -> '" % tid
            if not out.startswith(head, pos):
                raise SystemExit(f"unexpected llama-tokenize output for {text!r} at token {k}")
            start = pos + len(head)
            if k + 1 < len(ids):
                end = out.index(b"'\n" + b"%6d -> '" % ids[k + 1], start)
            else:
                if not out.endswith(b"'\n"):
                    raise SystemExit(f"unexpected end of llama-tokenize output for {text!r}")
                end = len(out) - 2
            got.append(out[start:end])
            pos = end + 2
        return got


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--llama-tokenize", type=Path, default=DEFAULT_LLAMA / "build-cpu" / "bin" / "llama-tokenize")
    ap.add_argument("--gguf", type=Path, default=DEFAULT_GGUF)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--compare", action="store_true", help="also report how serve/qwen4_tokenizer.py agrees")
    a = ap.parse_args()
    if not a.llama_tokenize.is_file():
        raise SystemExit(f"{a.llama_tokenize}: llama-tokenize not found (build llama.cpp c1ba741d, build-cpu)")
    commit = ""
    try:
        commit = subprocess.run(["git", "-C", str(a.llama_tokenize.parents[2]), "rev-parse", "HEAD"],
                                capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    base = read_vocab(a.gguf)
    if base["pre"] != "qwen4":
        raise SystemExit(f"{a.gguf}: pre {base['pre']!r}, expected qwen4")
    edge, edge_notes = edge_vocab(base)
    specials = [t for t, ty in zip(base["tokens"], base["token_type"]) if ty in (3, 4)]
    extra = ["hello", "world", "Hello", "Worlds", "\u4e2d\u6587", "the", "zzz", "qqq"]
    fix_chars = []
    try:
        sys.path.insert(0, str(ROOT / "serve"))
        import qwen4_tokenizer as QT
        chars, _ = QT.class_fix()
        fix_chars = sorted(chars)[:: max(1, len(chars) // 24)][:24]
    except ImportError:
        pass
    strings = texts(specials, extra, fix_chars)
    sha = hashlib.sha256(a.gguf.read_bytes()).hexdigest()
    golden = {
        "about": "Project Maya - qwen4moe: tokenizer goldens for serve/qwen4_tokenizer.py, made by "
                 "tools/qwen4/make_tokenize_goldens.py with llama.cpp's llama-tokenize. Per vocabulary and text: the "
                 "ids with special tokens parsed and not; per vocabulary: the piece (special=true) of every id seen.",
        "llama_cpp_commit": commit,
        "command": "llama-tokenize -m VOCAB.gguf -f TEXT --no-escape --ids [--no-parse-special]",
        "source_gguf": {"file": os.path.relpath(a.gguf, ROOT), "sha256": sha},
        "vocabularies": {},
        "texts": strings,
        "cases": {},
        "pieces": {},
    }
    runner_dir = Path(tempfile.mkdtemp(prefix="q4tok-"))
    run = Runner(a.llama_tokenize, runner_dir)
    variants = {
        "qwen4": (base, "qwen4", a.gguf, {}),
        "qwen35": (base, "qwen35", None, {}),
        "edge": (edge, "qwen4", None, edge_notes),
        "edge35": (edge, "qwen35", None, edge_notes),
    }
    try:
        for name, (vocab, pre, path, notes) in variants.items():
            if path is None:
                path = runner_dir / f"{name}.gguf"
                write_vocab_gguf(a.gguf, vocab, pre, path)
            add_special = bool(vocab["meta"].get("tokenizer.ggml.add_bos_token", False))
            golden["vocabularies"][name] = {
                "pre": pre, "add_special": add_special, "tokens": vocab["tokens"], "token_type": vocab["token_type"],
                "merges": vocab["merges"], "meta": vocab["meta"], "notes": {str(k): v for k, v in notes.items()}}
            cases = {"special": [], "plain": []}
            pieces: dict[int, bytes] = {}
            for text in strings:
                for mode, ps in (("special", True), ("plain", False)):
                    ids = run.ids(path, text, ps)
                    cases[mode].append(ids)
                    if "\x00" in text or not ids or all(t in pieces for t in ids):
                        continue
                    for tid, piece in zip(ids, run.pieces(path, text, ps, ids)):
                        if pieces.setdefault(tid, piece) != piece:
                            raise SystemExit(f"{name}: token {tid} printed as {pieces[tid]!r} and {piece!r}")
            golden["cases"][name] = cases
            golden["pieces"][name] = {str(k): pieces[k].hex() for k in sorted(pieces)}
            print(f"{name}: {len(strings)} texts x 2, {len(pieces)} pieces ({run.calls} llama-tokenize runs so far)",
                  flush=True)
    finally:
        for f in runner_dir.iterdir():
            f.unlink()
        runner_dir.rmdir()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(golden, ensure_ascii=True, indent=None, separators=(",", ":")) + "\n",
                     encoding="utf-8")
    print(f"wrote {a.out} ({a.out.stat().st_size} bytes): {len(strings)} texts, {len(variants)} vocabularies")
    if a.compare:
        compare(golden)
    return 0


def compare(golden: dict) -> None:
    sys.path.insert(0, str(ROOT / "serve"))
    import qwen4_tokenizer as QT
    for name, v in golden["vocabularies"].items():
        tok = QT.Qwen4Tokenizer(v["tokens"], v["token_type"], v["merges"], v["pre"], v["meta"])
        bad = 0
        for mode, ps in (("special", True), ("plain", False)):
            for text, want in zip(golden["texts"], golden["cases"][name][mode]):
                got = tok.encode(text, parse_special=ps, add_special=v["add_special"])
                if got != want:
                    bad += 1
                    if bad <= 5:
                        print(f"  {name}/{mode}: {text!r}\n    llama {want}\n    here  {got}")
        pbad = sum(tok.token_bytes(int(k)) != bytes.fromhex(h) for k, h in golden["pieces"][name].items())
        print(f"{name}: {bad} id mismatches, {pbad} piece mismatches")


if __name__ == "__main__":
    raise SystemExit(main())
