# Project Maya - qwen4moe
# Specification: llama.cpp PR #33626 (commit c1ba741d), MIT
"""serve/qwen4_tokenizer.py on the real Qwen4-35B-A3B vocabulary, against llama.cpp c1ba741d.

The goldens (tests/qwen4moe/tokenizer/real_goldens.json, made by tools/qwen4/make_real_vocab.py from the inputs in
real_cases.json) hold llama-tokenize's ids for every text with special tokens parsed and not, llama_detokenize's
bytes for every id run, the piece of every id and the facts llama.cpp's vocabulary load resolves.  The vocabulary
(11 MB) is in the repository compressed: tests/qwen4moe/tokenizer/real-vocab.gguf.xz (2.3 MB, Apache-2.0: see
LICENSE.qwen4), decompressed into a temporary directory; bench/qwen4moe/real-vocab.gguf (python tools/qwen4/
make_real_vocab.py vocab makes it from the real model's header) is used first where it exists.  Without either, the
whole module is skipped.  serve/test_qwen4_tokenizer.py imports RealVocabTests, so CI runs it offline.

  QWEN4_TOKENIZER=PATH   test another copy of the module (a qwen4_tokenizer.py, imported by its path)
  QWEN4_REAL_VOCAB=PATH  use this vocabulary file (it must be the one the goldens were made from)

  python -m unittest serve.test_qwen4_tokenizer_real -v
  python serve/test_qwen4_tokenizer_real.py --bench     load time and throughput on ~1 MiB of the cases' texts
"""
from __future__ import annotations

import codecs
import hashlib
import importlib.util
import json
import os
import struct
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOKDIR = ROOT / "tests" / "qwen4moe" / "tokenizer"
CASES = TOKDIR / "real_cases.json"
GOLDENS = TOKDIR / "real_goldens.json"
VOCAB = ROOT / "bench" / "qwen4moe" / "real-vocab.gguf"
VOCAB_XZ = TOKDIR / "real-vocab.gguf.xz"
TEMPLATE = ROOT / "ref" / "llama.cpp-qwen4" / "models" / "templates" / "Qwen4-35B-A3B.jinja"
N_TOKENS, N_MERGES = 248320, 247587
# llama_token_attr bits -> tokenizer.ggml.token_type values
_TYPE_OF_ATTR = ((8, 3), (16, 4), (1, 2), (2, 5), (4, 1), (32, 6))

S: dict = {}                            # loaded once per run: module, tokenizer, goldens, cases


def load_module():
    path = os.environ.get("QWEN4_TOKENIZER")
    if not path:
        sys.path.insert(0, str(ROOT))
        from serve import qwen4_tokenizer
        return qwen4_tokenizer
    spec = importlib.util.spec_from_file_location("qwen4_tokenizer_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def find_vocab() -> Path | None:
    env = os.environ.get("QWEN4_REAL_VOCAB")
    if env:
        return Path(env) if Path(env).is_file() else None
    if VOCAB.is_file():
        return VOCAB
    if VOCAB_XZ.is_file():
        try:
            import lzma
        except ImportError:
            return None
        out = Path(tempfile.mkdtemp(prefix="q4vocab-")) / "real-vocab.gguf"
        with lzma.open(VOCAB_XZ) as src, open(out, "wb") as dst:
            while block := src.read(1 << 20):
                dst.write(block)
        S["tmp"] = out
        return out
    return None


def sha256_file(path: Path) -> str:
    d = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            d.update(block)
    return d.hexdigest()


def sha256_text_file(path: Path) -> str:
    """sha256 of a text file with LF line ends (a CRLF checkout, core.autocrlf, hashes the same)"""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def text_bytes(text: str) -> bytes:
    return text.encode("utf-8", "surrogatepass")


def bench_text(texts: list[str]) -> str:
    """About 1 MiB of the cases' texts in a seeded order: the text the goldens time llama.cpp on, made by the
    function that made it there (tools/qwen4/make_real_vocab.py)."""
    spec = importlib.util.spec_from_file_location("make_real_vocab", ROOT / "tools" / "qwen4" / "make_real_vocab.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool.bench_text(texts)


def load_state() -> dict:
    if "tok" in S:
        return S
    vocab = find_vocab()
    if vocab is None or not GOLDENS.is_file() or not CASES.is_file():
        raise unittest.SkipTest(f"no real vocabulary ({VOCAB.relative_to(ROOT)}: python tools/qwen4/"
                                f"make_real_vocab.py vocab) or no goldens")
    Q = load_module()
    t0 = time.perf_counter()
    tok = Q.Qwen4Tokenizer.from_gguf(vocab)
    S.update(Q=Q, tok=tok, vocab=vocab, load_seconds=time.perf_counter() - t0,
             goldens=json.loads(GOLDENS.read_text(encoding="utf-8")),
             cases=json.loads(CASES.read_text(encoding="utf-8")))
    return S


def setUpModule():
    load_state()


def tearDownModule():
    tmp = S.pop("tmp", None)
    if tmp is not None:
        tmp.unlink(missing_ok=True)
        tmp.parent.rmdir()
        S.clear()                       # the class also runs from serve/test_qwen4_tokenizer.py: the next run unpacks again


def show(pieces: dict, ids: list[int], start: int, n: int = 6) -> str:
    return "[" + ", ".join(f"{t}:{bytes.fromhex(pieces[str(t)]) if str(t) in pieces else '?'!r}"
                           for t in ids[start:start + n]) + "]"


def first_diff(a: list, b: list) -> int:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


class RealVocabTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        st = load_state()
        cls.Q, cls.tok, cls.g, cls.c = st["Q"], st["tok"], st["goldens"], st["cases"]
        cls.pieces = cls.g["pieces"]

    @classmethod
    def tearDownClass(cls):
        tearDownModule()                # (serve/test_qwen4_tokenizer.py runs this class without the module's hooks)

    # -- the inputs ------------------------------------------------------------------------------------------------
    def test_files_belong_together(self):
        """The vocabulary file is the one the goldens were made from, and the goldens are the cases' (a stale file
        fails here instead of producing hundreds of mismatches)."""
        sha = sha256_file(S["vocab"])
        self.assertEqual(self.g["vocab"]["sha256"], sha, f"{S['vocab']} is not the goldens' vocabulary: rebuild it "
                                                         f"with python tools/qwen4/make_real_vocab.py vocab")
        self.assertEqual(self.c["vocab"]["sha256"], sha)
        self.assertEqual(self.g["cases_sha256"], sha256_text_file(CASES),
                         "real_cases.json changed after the goldens")
        self.assertTrue(self.g["llama_cpp"]["commit"].startswith("c1ba741d"))
        self.assertEqual(set(self.g["encode"]), {c["id"] for c in self.c["encode"]})
        self.assertEqual(set(self.g["decode"]), {c["id"] for c in self.c["decode"]})

    def test_goldens_cover_the_cases_asked_for(self):
        cats = {}
        for c in self.c["encode"]:
            cats[c["category"]] = cats.get(c["category"], 0) + 1
        self.assertGreaterEqual(len(self.c["encode"]), 500)
        for cat in ("tiny", "numbers", "cjk", "arabic", "hebrew", "thai", "indic", "emoji", "code", "whitespace",
                    "specials", "touching", "render"):
            self.assertGreater(cats.get(cat, 0), 0, cat)
        texts = {c["text"] for c in self.c["encode"]}
        controls = self.g["facts"]["control"]
        self.assertEqual(33, len(controls))
        self.assertEqual([], [self.tok.tokens[i] for i in controls if self.tok.tokens[i] not in texts],
                         "every control token's text alone")
        render = json.loads((ROOT / "tests" / "qwen4moe" / "chat" / "render_goldens.json").read_text("utf-8"))
        prompts = [v for v in render.values() if isinstance(v, str)]
        self.assertEqual([], [p[:40] for p in prompts if p not in texts], "every rendered prompt is a case")
        self.assertGreaterEqual(len(self.c["decode"]), 100)
        runs = {}
        for c in self.c["decode"]:
            runs[c["category"]] = runs.get(c["category"], 0) + 1
        for cat in ("bytes", "partial", "specials", "unused", "every", "random"):   # "partial": split characters
            self.assertGreater(runs.get(cat, 0), 0, cat)

    # -- the vocabulary --------------------------------------------------------------------------------------------
    def test_vocabulary_is_the_real_one(self):
        tok = self.tok
        self.assertEqual(N_TOKENS, tok.n_vocab)
        self.assertEqual(N_MERGES, len(tok.merges))
        self.assertEqual("qwen4", tok.pre)
        self.assertTrue(tok.ignore_merges)
        for i, text in ((0, "!"), (279, "Ġthe"), (9419, "Hello"), (248044, "<|endoftext|>"),
                        (248045, "<|im_start|>"), (248046, "<|im_end|>"), (248068, "<think>"), (248069, "</think>"),
                        (248076, "<|audio_pad|>"), (248077, "[PAD248077]"), (248319, "[PAD248319]")):
            self.assertEqual(text, tok.tokens[i], i)
        self.assertEqual(tok.merges[:3], ["Ġ Ġ", "ĠĠ ĠĠ", "i n"])
        if TEMPLATE.is_file():
            self.assertEqual(TEMPLATE.read_text(encoding="utf-8"), tok.chat_template)

    def test_load_tokenizer(self):
        tok = self.Q.load_tokenizer(S["vocab"])
        self.assertIsNotNone(tok)
        self.assertEqual(N_TOKENS, tok.n_vocab)
        self.assertEqual(self.tok.encode("Hello world<|im_end|>", parse_special=True),
                         tok.encode("Hello world<|im_end|>", parse_special=True))

    def test_facts(self):
        """What llama.cpp's load resolves: special ids, the end-of-generation set, token attributes."""
        f, tok = self.g["facts"], self.tok
        ids = f["ids"]
        problems = []
        for name, attr in (("bos", "bos_id"), ("eos", "eos_id"), ("eot", "eot_id"), ("pad", "pad_id")):
            got = getattr(tok, attr, "missing")
            want = ids[name] if ids[name] >= 0 else None
            if got != want:
                problems.append(f"{attr}: llama.cpp {want}, here {got}")
        if sorted(tok.eog_ids) != f["eog"]:
            problems.append(f"end-of-generation set: llama.cpp {f['eog']}, here {sorted(tok.eog_ids)}")
        kinds = getattr(tok, "ids", None) or getattr(tok, "_ids", None)
        if isinstance(kinds, dict):
            for name in ("fim_pre", "fim_suf", "fim_mid", "fim_pad", "fim_rep", "fim_sep", "sep", "mask"):
                want = ids[name] if ids[name] >= 0 else None
                if kinds.get(name) != want:
                    problems.append(f"{name}: llama.cpp {want}, here {kinds.get(name)}")
        self.assertEqual(f["add_bos"], tok.add_bos)
        self.assertEqual(f["add_eos"], tok.add_eos)
        types = []
        for _, count, attr in f["attr_runs"]:
            ty = next((t for bit, t in _TYPE_OF_ATTR if attr & bit), 0)
            types += [ty] * count
        bad = [i for i, (a, b) in enumerate(zip(types, tok.token_types)) if a != b]
        if bad or len(types) != len(tok.token_types):
            examples = [(i, types[i], tok.token_types[i]) for i in bad[:5]]
            problems.append(f"token types differ at {len(bad)} ids (id, llama.cpp, here): {examples}")
        self.assertEqual([], problems)

    # -- encoding --------------------------------------------------------------------------------------------------
    def _encode_mismatches(self, mode: str, parse_special: bool):
        bad = []
        for c in self.c["encode"]:
            want = self.g["encode"][c["id"]][mode]
            got = self.tok.encode(c["text"], parse_special=parse_special)
            if got != want:
                bad.append((c, want, got))
        return bad

    def _report(self, bad, mode):
        lines = [f"{len(bad)} of {len(self.c['encode'])} texts differ from llama-tokenize ({mode}):"]
        for c, want, got in bad[:8]:
            k = first_diff(want, got)
            lines.append(f"  {c['id']} {c['text'][:50]!r}: at id {k} llama {show(self.pieces, want, k)} "
                         f"here {show(self.pieces, got, k)}")
        return "\n".join(lines)

    def test_encode_special(self):
        bad = self._encode_mismatches("special", True)
        self.assertEqual([], [c["id"] for c, _, _ in bad], self._report(bad, "special tokens parsed"))

    def test_encode_plain(self):
        bad = self._encode_mismatches("plain", False)
        self.assertEqual([], [c["id"] for c, _, _ in bad], self._report(bad, "special tokens as text"))

    def test_add_special_adds_nothing(self):
        """add_bos_token and add_eos_token are false: llama-tokenize's add_special run equals the plain one."""
        for c in self.c["encode"][:100]:
            self.assertEqual(self.g["encode"][c["id"]]["special"],
                             self.tok.encode(c["text"], parse_special=True, add_special=True), c["id"])

    def test_prompt_memo_loop(self):
        """serve/server.py's PromptMemo: special tokens by `_special_re` left to right, the text between by
        `_encode_segment`: the same ids as llama.cpp on every real prompt."""
        tok = self.tok
        if tok._special_re is None:
            self.skipTest("no single-regex scan for this vocabulary")
        bad = []
        for c in self.c["encode"]:
            out, pos = [], 0
            for m in tok._special_re.finditer(c["text"]):
                out += tok._encode_segment(c["text"][pos:m.start()])
                out.append(tok.special_tokens[m.group(0)])
                pos = m.end()
            out += tok._encode_segment(c["text"][pos:])
            if out != self.g["encode"][c["id"]]["special"]:
                bad.append(c["id"])
        self.assertEqual([], bad[:10], f"{len(bad)} texts")

    # -- decoding --------------------------------------------------------------------------------------------------
    def test_pieces_of_the_ids_used(self):
        bad = [(k, h, self.tok.token_bytes(int(k)).hex()) for k, h in self.pieces.items()
               if self.tok.token_bytes(int(k)).hex() != h]
        self.assertEqual([], bad[:8], f"{len(bad)} of {len(self.pieces)} pieces differ from llama_token_to_piece")

    def test_pieces_of_every_id(self):
        """llama_token_to_piece of all 248,320 ids, special tokens rendered and not, by block digests."""
        pb = self.g["piece_blocks"]
        size = pb["block"]
        for mode, special in (("special", True), ("plain", False)):
            bad = []
            for b, want in enumerate(pb[mode]):
                d = hashlib.sha256()
                for i in range(b * size, min(N_TOKENS, (b + 1) * size)):
                    p = self.tok.piece(i, special)
                    d.update(struct.pack("<I", len(p)) + p)
                if d.hexdigest()[:16] != want:
                    bad.append(f"ids {b * size}..{min(N_TOKENS, (b + 1) * size) - 1}")
            self.assertEqual([], bad, f"special={special}: blocks whose pieces differ from llama.cpp's")

    def test_decode_runs(self):
        """llama_detokenize(remove_special=false) on id runs that split characters, mix in control and unused
        tokens, or pick random ids, with special tokens rendered and not."""
        bad = []
        for c in self.c["decode"]:
            want = self.g["decode"][c["id"]]
            for mode, special in (("special", True), ("plain", False)):
                got = self.tok.detokenize(c["ids"], False, special).hex()
                if got != want[mode]:
                    bad.append(f"{c['id']} ({c['note']}) {mode}: llama {want[mode][:48]} here {got[:48]}")
        self.assertEqual([], bad[:8], f"{len(bad)} decodes differ")

    def test_decode_of_the_encode_goldens(self):
        """Every golden id sequence decodes to llama.cpp's pieces joined (llama_detokenize, clean-up off), which is
        the text itself."""
        bad = []
        for c in self.c["encode"]:
            for mode in ("special", "plain"):
                ids = self.g["encode"][c["id"]][mode]
                want = b"".join(bytes.fromhex(self.pieces[str(t)]) for t in ids)
                got = self.tok.detokenize(ids)
                if got != want or want != text_bytes(c["text"]):
                    bad.append((c["id"], mode))
        self.assertEqual([], bad[:8], f"{len(bad)} decodes differ")

    def test_incremental_decoder(self):
        """The streamed text equals the whole decode, also where a run splits or breaks a character."""
        bad = []
        for c in self.c["decode"]:
            for mode, special in (("special", True), ("plain", False)):
                want = bytes.fromhex(self.g["decode"][c["id"]][mode]).decode("utf-8", "replace")
                dec = self.tok.incremental_decoder(special=special)
                got = "".join(dec.push(t) for t in c["ids"]) + dec.flush()
                if got != want:
                    bad.append(f"{c['id']} {mode}")
                ref = codecs.getincrementaldecoder("utf-8")("replace")
                if ref.decode(bytes.fromhex(self.g["decode"][c["id"]][mode])) + ref.decode(b"", True) != want:
                    bad.append(f"{c['id']} {mode}: Python's own decoder")
        self.assertEqual([], bad[:8], f"{len(bad)} streams differ")

    def test_round_trip(self):
        bad = []
        for c in self.c["encode"]:
            t = c["text"]
            if any("\ud800" <= ch <= "\udfff" for ch in t):
                continue
            for ps in (True, False):
                if self.tok.decode(self.tok.encode(t, parse_special=ps)) != t:
                    bad.append((c["id"], ps))
        self.assertEqual([], bad[:8], f"{len(bad)} texts do not round-trip")


def bench() -> None:
    """Load time and throughput of the module under test on ~1 MiB of the cases' texts."""
    Q = load_module()
    vocab = find_vocab()
    if vocab is None:
        raise SystemExit("no real vocabulary (python tools/qwen4/make_real_vocab.py vocab)")
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    g = json.loads(GOLDENS.read_text(encoding="utf-8")) if GOLDENS.is_file() else {}
    text = bench_text([c["text"] for c in cases["encode"]])
    nbytes = len(text_bytes(text))
    print(f"module {Q.__file__}\nvocabulary {vocab} ({vocab.stat().st_size} bytes)")
    loads = []
    for _ in range(3):
        t0 = time.perf_counter()
        tok = Q.Qwen4Tokenizer.from_gguf(vocab)
        loads.append(time.perf_counter() - t0)
    print(f"load (from_gguf): {', '.join(f'{x:.2f}' for x in loads)} s")
    ref = (g.get("llama_cpp") or {}).get("llama_tokenize_on_bench_text") or {}
    if ref.get("bytes") != nbytes:
        ref = {}
    for mode, ps in (("special", True), ("plain", False)):
        tok = Q.Qwen4Tokenizer.from_gguf(vocab)     # a fresh tokenizer: the first run fills its caches
        runs = []
        for _ in range(3):
            t0 = time.perf_counter()
            ids = tok.encode(text, parse_special=ps)
            runs.append(time.perf_counter() - t0)
        warm = min(runs[1:])
        print(f"encode {nbytes} bytes, parse_special={ps}: {len(ids)} ids; first run {runs[0]:.2f} s "
              f"({len(ids) / runs[0]:,.0f} ids/s, {nbytes / runs[0] / 1e6:.2f} MB/s), warm {warm:.2f} s "
              f"({len(ids) / warm:,.0f} ids/s, {nbytes / warm / 1e6:.2f} MB/s)")
        if mode in ref:
            r = ref[mode]
            print(f"  llama.cpp c1ba741d llama_tokenize on the same text: {r['ids']} ids in {r['best_of_3_ms']} ms "
                  f"(best of 3, {r['ids'] / r['best_of_3_ms'] * 1000:,.0f} ids/s); "
                  f"{'the same count' if len(ids) == r['ids'] else 'A DIFFERENT COUNT'}")
    t0 = time.perf_counter()
    out = tok.detokenize(ids)
    dt = time.perf_counter() - t0
    print(f"detokenize {len(ids)} ids: {dt:.3f} s ({len(ids) / dt:,.0f} ids/s), round trip "
          f"{'ok' if out == text_bytes(text) else 'DIFFERENT'}")


if __name__ == "__main__":
    if "--bench" in sys.argv:
        bench()
    else:
        unittest.main(verbosity=2)
