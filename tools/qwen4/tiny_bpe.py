#!/usr/bin/env python3
# Project Maya - qwen4moe
# Specification: llama.cpp PR #33626 (commit c1ba741d), MIT
#
# Tiny deterministic byte-level BPE vocabulary for the random-weight Qwen4 test models.
#
# What it mirrors from the specification:
#   * tokenizer.ggml.model "gpt2" with tokenizer.ggml.pre "qwen4": the Qwen3.5 split
#     (src/unicode.cpp unicode_regex_split_custom_qwen35) and ignore_merges (a word that is
#     already a token is emitted whole), clean_spaces off;
#   * the GPT-2 byte <-> unicode map, all 256 byte tokens first, merges as "left right";
#   * the special tokens of the Qwen3.5 / Qwen4 vocabulary after the BPE tokens, marked
#     CONTROL (special or "<|...|>") or USER_DEFINED (<think>, <tool_call>, ...) as the converter
#     does, then "[PAD<id>]" UNUSED entries up to the padded vocabulary size;
#   * the tokenizer key/values in the order the converter writes them (conversion/base.py
#     _set_vocab_gpt2 + gguf-py SpecialVocab): model, pre, tokens, token_type, merges,
#     eos/padding/bos ids, add_bos/add_eos (false), chat_template, normalizer.nfc, clean_spaces.
# The chat template is read from the recorded GGUF headers.
"""Tiny byte-level BPE for the Qwen4 test models.

    v = build_vocab()
    v.encode("Hello <|im_end|>")         # same ids as llama.cpp's tokenizer for this vocabulary
    v.gguf_kvs()                         # [(key, value, value type, array element type), ...]

Command line::

    tiny_bpe.py --summary
    tiny_bpe.py --encode TEXT [--no-parse-special]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import unicodedata
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q4gguf as G  # noqa: E402
from fixture_template import CHAT_TEMPLATE_SHA256, model_template  # noqa: E402

N_MERGES = 300
VOCAB_PAD_MULTIPLE = 64

# token types (llama.cpp / gguf-py TokenType)
TOKEN_NORMAL, TOKEN_UNKNOWN, TOKEN_CONTROL, TOKEN_USER_DEFINED, TOKEN_UNUSED, TOKEN_BYTE = 1, 2, 3, 4, 5, 6

# Special tokens in Qwen3.5-family order. The <think>/<tool_call>/<tool_response> pairs are
# not "special" in the HF tokenizer and do not look special, so the converter marks them
# USER_DEFINED; every other one is CONTROL.
SPECIAL_TOKENS: tuple[tuple[str, int], ...] = (
    ("<|endoftext|>", TOKEN_CONTROL),
    ("<|im_start|>", TOKEN_CONTROL),
    ("<|im_end|>", TOKEN_CONTROL),
    ("<|object_ref_start|>", TOKEN_CONTROL),
    ("<|object_ref_end|>", TOKEN_CONTROL),
    ("<|box_start|>", TOKEN_CONTROL),
    ("<|box_end|>", TOKEN_CONTROL),
    ("<|quad_start|>", TOKEN_CONTROL),
    ("<|quad_end|>", TOKEN_CONTROL),
    ("<|vision_start|>", TOKEN_CONTROL),
    ("<|vision_end|>", TOKEN_CONTROL),
    ("<|vision_pad|>", TOKEN_CONTROL),
    ("<|image_pad|>", TOKEN_CONTROL),
    ("<|video_pad|>", TOKEN_CONTROL),
    ("<tool_call>", TOKEN_USER_DEFINED),
    ("</tool_call>", TOKEN_USER_DEFINED),
    ("<|fim_prefix|>", TOKEN_CONTROL),
    ("<|fim_middle|>", TOKEN_CONTROL),
    ("<|fim_suffix|>", TOKEN_CONTROL),
    ("<|fim_pad|>", TOKEN_CONTROL),
    ("<|repo_name|>", TOKEN_CONTROL),
    ("<|file_sep|>", TOKEN_CONTROL),
    ("<tool_response>", TOKEN_USER_DEFINED),
    ("</tool_response>", TOKEN_USER_DEFINED),
    ("<think>", TOKEN_USER_DEFINED),
    ("</think>", TOKEN_USER_DEFINED),
    ("<|audio_start|>", TOKEN_CONTROL),
    ("<|audio_end|>", TOKEN_CONTROL),
    ("<tts_pad>", TOKEN_CONTROL),
    ("<tts_text_bos>", TOKEN_CONTROL),
    ("<tts_text_eod>", TOKEN_CONTROL),
    ("<tts_text_bos_single>", TOKEN_CONTROL),
    ("<|audio_pad|>", TOKEN_CONTROL),
)

# tokenizer_config.json: eos "<|im_end|>", pad "<|endoftext|>"; config.json: bos_token_id
EOS_TOKEN = "<|im_end|>"
PAD_TOKEN = "<|endoftext|>"
BOS_TOKEN = "<|endoftext|>"
IMAGE_TOKEN = "<|image_pad|>"

# Training text: English, Portuguese, Chinese, Japanese, a little Russian and Hindi, code,
# numbers, emoji and whitespace runs; precomposed text plus a few decomposed combining marks.
CORPUS = "\n".join((
    "The quick brown fox jumps over the lazy dog. The five boxing wizards jump quickly.",
    "In the beginning there was a small model, and the model learned to read and to write.",
    "She sells sea shells by the sea shore; the shells she sells are surely sea shells.",
    "It's a test, isn't it? We'll see. They're ready, I've done it, you'd know, I'm here.",
    "IT'S LOUD, WE'LL SHOUT, THEY'RE HERE, I'VE SEEN, YOU'D KNOW, I'M OK, DON'T STOP.",
    "Reasoning effort is set to high. The user asked a question and the assistant answered it.",
    "When the system message is empty, the assistant thinks first and then answers the user.",
    "You may call one or more functions to assist with the user query. Use the tools wisely.",
    "Hello, world! How are you today? I am fine, thank you, and the weather is lovely.",
    "The model reads the prompt, the model writes the answer, and the user reads the answer.",
    "O rápido cachorro marrom pulou sobre a cerca. A informação está disponível em português.",
    "Não há nada mais bonito do que o pôr do sol na praia, com as ondas e o céu alaranjado.",
    "Ação, coração, atenção, educação e solução são palavras comuns em português.",
    "Você já foi a São Paulo? Eu moro em Lisboa, mas nasci no Brasil, e gosto de café.",
    "Olá! Bom dia, tudo bem? Obrigado pela ajuda; até amanhã, e uma ótima semana para você.",
    "你好，世界！今天天气很好，我们一起去公园散步吧。",
    "人工智能是计算机科学的一个分支，它研究如何让机器像人一样思考和学习。",
    "我喜欢读书，也喜欢写代码。中文的分词需要特别处理，模型的参数很少，但是它可以生成文本。",
    "こんにちは、世界！今日はいい天気ですね。",
    "東京は日本の首都です。私は毎朝コーヒーを飲みます。",
    "カタカナとひらがなと漢字を使います。テストは成功しました。ありがとうございます。",
    "Привет, мир! Это маленькая модель. नमस्ते दुनिया, यह एक परीक्षण है।",
    "Combining marks: café, naïve, ñ, å and the precomposed café, naïve.",
    "def fibonacci(n):",
    "    if n < 2:",
    "        return n",
    "    return fibonacci(n - 1) + fibonacci(n - 2)",
    "",
    "for i in range(10):",
    "    print(f\"fib({i}) = {fibonacci(i)}\")",
    "",
    "int main(void) {",
    "\tint total = 0;",
    "\tfor (int i = 0; i < 100; ++i) {",
    "\t\ttotal += i * i;",
    "\t}",
    "\tprintf(\"%d\\n\", total);",
    "\treturn 0;",
    "}",
    "const items = [1, 2, 3].map((x) => x * 2);",
    "if (items.length > 0 && items[0] !== undefined) { console.log(items); }",
    "{\"name\": \"tiny\", \"values\": [0.5, -1.25, 3e-4], \"ok\": true, \"next\": null}",
    "<div class=\"box\"><p>Text &amp; more</p></div>",
    "SELECT id, name FROM users WHERE age >= 18 ORDER BY name;",
    "0 1 2 3 4 5 6 7 8 9 10 42 100 1000 2026 3.14159 2.71828 -17 1,234,567.89 1e-6 0x1F 50% $9.99",
    "Phone: +55 11 91234-5678. Date: 2026-12-03 14:30:00. Version v2.5.1, item #7.",
    "I love it ❤️ \U0001F600\U0001F603\U0001F604 \U0001F44D\U0001F3FD \U0001F680✨ "
    "\U0001F1E7\U0001F1F7\U0001F1EF\U0001F1F5 \U0001F468‍\U0001F469‍\U0001F467 "
    "\U0001F389\U0001F389\U0001F389",
    "a  b   c    d\t\te",
    "",
    "",
    "f \n g\r\nh   ",
    "    indented line",
    "        more indented",
    "\t\ttabbed line   ",
    "trailing spaces   ",
    "mixed \t \t tabs and　ideographic space",
))

CHAT_TEMPLATE = model_template()


# ---------------------------------------------------------------------------------------------
# byte-level map (GPT-2)
# ---------------------------------------------------------------------------------------------
def bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) \
        + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


BYTE_TO_UNICODE = bytes_to_unicode()
UNICODE_TO_BYTE = {c: b for b, c in BYTE_TO_UNICODE.items()}


def byte_encode(text: str) -> str:
    return "".join(BYTE_TO_UNICODE[b] for b in text.encode("utf-8"))


# ---------------------------------------------------------------------------------------------
# pre-tokenizer: unicode_regex_split_custom_qwen35 of src/unicode.cpp
#   (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}
#   | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
# ---------------------------------------------------------------------------------------------
_WHITESPACE = frozenset([*range(0x09, 0x0E), 0x20, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B),
                         0x2028, 0x2029, 0x202F, 0x205F, 0x3000])
_F_LETTER, _F_MARK, _F_NUMBER, _F_SPACE, _F_ANY = 1, 2, 4, 8, 16


def _char_flags(ch: str) -> int:
    cat = unicodedata.category(ch)[0]
    f = _F_ANY
    if cat == "L":
        f |= _F_LETTER
    elif cat == "M":
        f |= _F_MARK
    elif cat == "N":
        f |= _F_NUMBER
    if ord(ch) in _WHITESPACE:
        f |= _F_SPACE
    return f


def pre_tokenize(text: str) -> list[str]:
    n = len(text)
    flags = [_char_flags(c) for c in text]

    def fl(i: int) -> int:
        return flags[i] if 0 <= i < n else 0

    words: list[str] = []
    prev = 0

    def add(end: int) -> None:
        nonlocal prev
        if end > prev:
            words.append(text[prev:end])
        prev = end

    pos = 0
    while pos < n:
        c = text[pos]
        f = flags[pos]

        # (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if c == "'" and pos + 1 < n:
            c1 = text[pos + 1].lower()
            if c1 in ("s", "t", "m", "d"):
                pos += 2
                add(pos)
                continue
            if pos + 2 < n:
                c2 = text[pos + 2].lower()
                if (c1, c2) in (("r", "e"), ("v", "e"), ("l", "l")):
                    pos += 3
                    add(pos)
                    continue

        # [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if not (c in "\r\n" or f & _F_NUMBER):
            if f & (_F_LETTER | _F_MARK) or fl(pos + 1) & (_F_LETTER | _F_MARK):
                pos += 1
                while fl(pos) & (_F_LETTER | _F_MARK):
                    pos += 1
                add(pos)
                continue

        # \p{N}
        if f & _F_NUMBER:
            pos += 1
            add(pos)
            continue

        # <space>?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        f2 = fl(pos + 1) if c == " " else f
        if not f2 & (_F_SPACE | _F_LETTER | _F_MARK | _F_NUMBER) and f:
            pos += c == " "
            while not f2 & (_F_SPACE | _F_LETTER | _F_MARK | _F_NUMBER) and f2:
                pos += 1
                f2 = fl(pos)
            while pos < n and text[pos] in "\r\n":
                pos += 1
            add(pos)
            continue

        n_ws = 0
        last_nl = 0
        while fl(pos + n_ws) & _F_SPACE:
            if text[pos + n_ws] in "\r\n":
                last_nl = pos + n_ws + 1
            n_ws += 1

        # \s*[\r\n]+
        if last_nl > 0:
            pos = last_nl
            add(pos)
            continue
        # \s+(?!\S)
        if n_ws > 1 and pos + n_ws < n:
            pos += n_ws - 1
            add(pos)
            continue
        # \s+
        if n_ws > 0:
            pos += n_ws
            add(pos)
            continue

        pos += 1
        add(pos)
    return words


# ---------------------------------------------------------------------------------------------
# BPE training (deterministic: most frequent pair, ties to the smallest pair of strings)
# ---------------------------------------------------------------------------------------------
def train_merges(corpus: str, n_merges: int) -> list[tuple[str, str]]:
    counts = Counter(byte_encode(w) for w in pre_tokenize(corpus))
    seqs = [[list(w), c] for w, c in sorted(counts.items())]
    merges: list[tuple[str, str]] = []
    for _ in range(n_merges):
        pairs: Counter = Counter()
        for syms, c in seqs:
            for a, b in zip(syms, syms[1:]):
                pairs[(a, b)] += c
        if not pairs:
            break
        best, count = min(pairs.items(), key=lambda kv: (-kv[1], kv[0]))
        if count < 2:
            break
        merges.append(best)
        a, b = best
        for item in seqs:
            syms = item[0]
            if len(syms) < 2:
                continue
            out = []
            i = 0
            while i < len(syms):
                if i + 1 < len(syms) and syms[i] == a and syms[i + 1] == b:
                    out.append(a + b)
                    i += 2
                else:
                    out.append(syms[i])
                    i += 1
            item[0] = out
    return merges


# ---------------------------------------------------------------------------------------------
# vocabulary
# ---------------------------------------------------------------------------------------------
class TinyVocab:
    def __init__(self, n_merges: int = N_MERGES, pad_multiple: int = VOCAB_PAD_MULTIPLE):
        tokens = [BYTE_TO_UNICODE[b] for b in BYTE_TO_UNICODE]  # GPT-2 order: printable bytes first
        types = [TOKEN_NORMAL] * 256
        seen = set(tokens)
        self.merge_pairs = train_merges(CORPUS, n_merges)
        for a, b in self.merge_pairs:
            if a + b not in seen:
                seen.add(a + b)
                tokens.append(a + b)
                types.append(TOKEN_NORMAL)
        self.n_bpe_tokens = len(tokens)
        for text, ttype in SPECIAL_TOKENS:
            tokens.append(text)
            types.append(ttype)
        n_used = len(tokens)
        n_vocab = -(-n_used // pad_multiple) * pad_multiple
        for i in range(n_used, n_vocab):
            tokens.append(f"[PAD{i}]")
            types.append(TOKEN_UNUSED)
        self.tokens = tokens
        self.token_types = types
        self.merges = [f"{a} {b}" for a, b in self.merge_pairs]
        self.token_to_id = {t: i for i, t in enumerate(tokens)}
        self.ranks = {p: i for i, p in enumerate(self.merge_pairs)}
        self.eos_id = self.token_to_id[EOS_TOKEN]
        self.pad_id = self.token_to_id[PAD_TOKEN]
        self.bos_id = self.token_to_id[BOS_TOKEN]
        self.image_id = self.token_to_id[IMAGE_TOKEN]
        self.chat_template = CHAT_TEMPLATE
        # llama.cpp partitions on CONTROL, USER_DEFINED (and UNKNOWN) tokens, longest first
        self._specials = sorted((i for i, t in enumerate(types) if t in (TOKEN_CONTROL, TOKEN_USER_DEFINED, TOKEN_UNKNOWN)),
                                key=lambda i: -len(tokens[i].encode("utf-8")))

    @property
    def n_vocab(self) -> int:
        return len(self.tokens)

    def token_id(self, text: str) -> int:
        return self.token_to_id[text]

    # -- tokenizer (llama.cpp semantics for this vocabulary) ----------------------------------
    def _bpe(self, word: str) -> list[int]:
        if word in self.token_to_id:  # ignore_merges
            return [self.token_to_id[word]]
        syms = list(word)
        while len(syms) > 1:
            best = None
            for i in range(len(syms) - 1):
                r = self.ranks.get((syms[i], syms[i + 1]))
                if r is not None and (best is None or r < best[0]):
                    best = (r, i)
            if best is None:
                break
            i = best[1]
            syms[i:i + 2] = [syms[i] + syms[i + 1]]
        ids = []
        for s in syms:
            tid = self.token_to_id.get(s)
            if tid is None:
                ids.extend(self.token_to_id[c] for c in s)  # byte fallback
            else:
                ids.append(tid)
        return ids

    def encode(self, text: str, parse_special: bool = True) -> list[int]:
        frags: list[str | int] = [text]
        for sid in self._specials:
            if not parse_special and self.token_types[sid] != TOKEN_USER_DEFINED:
                continue
            stext = self.tokens[sid]
            out: list[str | int] = []
            for frag in frags:
                if isinstance(frag, int):
                    out.append(frag)
                    continue
                parts = frag.split(stext)
                for k, part in enumerate(parts):
                    if k:
                        out.append(sid)
                    if part:
                        out.append(part)
            frags = out
        ids: list[int] = []
        for frag in frags:
            if isinstance(frag, int):
                ids.append(frag)
            else:
                for w in pre_tokenize(frag):
                    ids.extend(self._bpe(byte_encode(w)))
        return ids

    def decode(self, ids: list[int], special: bool = True) -> str:
        data = bytearray()
        for i in ids:
            t, ttype = self.tokens[i], self.token_types[i]
            if ttype == TOKEN_NORMAL:
                data.extend(UNICODE_TO_BYTE[c] for c in t)
            elif ttype == TOKEN_USER_DEFINED or (special and ttype == TOKEN_CONTROL):
                data.extend(t.encode("utf-8"))
        return data.decode("utf-8", errors="replace")

    # -- GGUF -----------------------------------------------------------------------------------
    def gguf_kvs(self, bos: bool = True, nfc: bool = True) -> list[tuple[str, object, int, int | None]]:
        """Tokenizer key/values in converter order: (key, value, value type, element type).

        bos=False, nfc=False give the key set of the real Qwen4-35B-A3B files: no bos_token_id (config.json has
        none; llama.cpp then takes id 11, unused as add_bos_token is false) and no normalizer.nfc (tokenizer.json
        without an NFC normalizer)."""
        kvs = [
            ("tokenizer.ggml.model", "gpt2", G.STRING, None),
            ("tokenizer.ggml.pre", "qwen4", G.STRING, None),
            ("tokenizer.ggml.tokens", list(self.tokens), G.ARRAY, G.STRING),
            ("tokenizer.ggml.token_type", list(self.token_types), G.ARRAY, G.INT32),
            ("tokenizer.ggml.merges", list(self.merges), G.ARRAY, G.STRING),
            ("tokenizer.ggml.eos_token_id", self.eos_id, G.UINT32, None),
            ("tokenizer.ggml.padding_token_id", self.pad_id, G.UINT32, None),
            ("tokenizer.ggml.bos_token_id", self.bos_id, G.UINT32, None),
            ("tokenizer.ggml.add_bos_token", False, G.BOOL, None),
            ("tokenizer.ggml.add_eos_token", False, G.BOOL, None),
            ("tokenizer.chat_template", self.chat_template, G.STRING, None),
            ("tokenizer.ggml.normalizer.nfc", True, G.BOOL, None),
            ("tokenizer.ggml.clean_spaces", False, G.BOOL, None),
        ]
        drop = set() if bos else {"tokenizer.ggml.bos_token_id"}
        if not nfc:
            drop.add("tokenizer.ggml.normalizer.nfc")
        return [kv for kv in kvs if kv[0] not in drop]

    def add_to_writer(self, w: "G.GGUFWriter") -> None:
        for key, value, vtype, subtype in self.gguf_kvs():
            w.add(key, value, vtype, subtype)


_VOCAB_CACHE: dict[tuple[int, int], TinyVocab] = {}


def build_vocab(n_merges: int = N_MERGES, pad_multiple: int = VOCAB_PAD_MULTIPLE) -> TinyVocab:
    key = (n_merges, pad_multiple)
    if key not in _VOCAB_CACHE:
        if hashlib.sha256(CHAT_TEMPLATE.encode("utf-8")).hexdigest() != CHAT_TEMPLATE_SHA256:
            raise RuntimeError("embedded chat template does not match its pinned sha256")
        _VOCAB_CACHE[key] = TinyVocab(n_merges, pad_multiple)
    return _VOCAB_CACHE[key]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="tiny byte-level BPE of the Qwen4 test models")
    ap.add_argument("--summary", action="store_true", help="print vocabulary statistics")
    ap.add_argument("--encode", metavar="TEXT", help="print the token ids of TEXT, one per line")
    ap.add_argument("--no-parse-special", action="store_true", help="do not match CONTROL tokens in TEXT")
    args = ap.parse_args(argv[1:])
    v = build_vocab()
    if args.encode is not None:
        for i in v.encode(args.encode, parse_special=not args.no_parse_special):
            print(i)
    if args.summary or args.encode is None:
        print(f"n_vocab {v.n_vocab}: {v.n_bpe_tokens - 256} merged tokens, {len(v.merges)} merges, "
              f"{len(SPECIAL_TOKENS)} special tokens from id {v.n_bpe_tokens}, "
              f"{v.n_vocab - v.n_bpe_tokens - len(SPECIAL_TOKENS)} padding tokens")
        print(f"bos {v.bos_id} eos {v.eos_id} pad {v.pad_id} image {v.image_id}")
        print("first merges:", v.merges[:12])
        print("last merges:", v.merges[-8:])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
