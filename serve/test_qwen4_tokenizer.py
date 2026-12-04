# Project Maya - qwen4moe
"""Tests for serve/qwen4_tokenizer.py.

The ids and pieces come from llama.cpp's own llama-tokenize (commit c1ba741d) on the tiny Qwen4 vocabulary and
three variants of it (tests/qwen4moe/tokenizer/goldens.json, made by tools/qwen4/make_tokenize_goldens.py): the
goldens hold each vocabulary whole, so neither llama.cpp nor a GGUF is needed here.  Also: round trips, the
incremental decoder, plain spans, the regex scan against the exact partition, the BPE against a plain reference,
the loaders (GGUF, Hugging Face directory with tokenizer-compat/, pack directory) and load_tokenizer's routing."""
from __future__ import annotations

import json
import random
import re
import struct
import sys
import tempfile
import time
import unicodedata
import unittest
from pathlib import Path

import regex

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve import qwen4_tokenizer as Q  # noqa: E402

GOLDENS = ROOT / "tests" / "qwen4moe" / "tokenizer" / "goldens.json"


def load_goldens() -> dict:
    with open(GOLDENS, encoding="utf-8") as f:
        return json.load(f)


def build(v: dict) -> Q.Qwen4Tokenizer:
    return Q.Qwen4Tokenizer(v["tokens"], v["token_type"], v["merges"], v["pre"], v["meta"])


def reference_bpe(tok: Q.Qwen4Tokenizer, word: str) -> list[int]:
    """The plain BPE: merge the adjacent pair of lowest (rank, position) until none has a rank."""
    syms = list(word)
    while len(syms) > 1:
        best = None
        for i in range(len(syms) - 1):
            r = tok._ranks.get(syms[i] + " " + syms[i + 1])
            if r is not None and (best is None or r < best[0]):
                best = (r, i)
        if best is None:
            break
        i = best[1]
        syms[i:i + 2] = [syms[i] + syms[i + 1]]
    out = []
    for s in syms:
        if s in tok.vocab:
            out.append(tok.vocab[s])
        else:
            out += [tok.vocab[k] for k in (chr(b) if b < 0x80 else chr(0xDC00 + b) for b in s.encode()) if k in tok.vocab]
    return out


# a minimal GGUF writer (key/values only) for the loader tests
def _gguf_value(vtype: int, v) -> bytes:
    if vtype == 8:
        b = v.encode("utf-8", "surrogateescape") if isinstance(v, str) else bytes(v)
        return struct.pack("<Q", len(b)) + b
    return struct.pack("<" + {4: "I", 5: "i", 7: "?", 6: "f", 10: "Q"}[vtype], v)


def write_gguf(path: Path, kv: list) -> None:
    out = [b"GGUF", struct.pack("<IQQ", 3, 0, len(kv))]
    for key, vtype, value, sub in kv:
        out.append(_gguf_value(8, key) + struct.pack("<I", vtype))
        if vtype == 9:
            out.append(struct.pack("<IQ", sub, len(value)))
            out += [_gguf_value(sub, x) for x in value]
        else:
            out.append(_gguf_value(vtype, value))
    path.write_bytes(b"".join(out))


def gguf_kv(v: dict, pre: str | None = None, template: str | None = None) -> list:
    kv = [("general.architecture", 8, "qwen4exp", None), ("tokenizer.ggml.model", 8, "gpt2", None),
          ("tokenizer.ggml.pre", 8, pre or v["pre"], None), ("tokenizer.ggml.tokens", 9, v["tokens"], 8),
          ("tokenizer.ggml.token_type", 9, v["token_type"], 5), ("tokenizer.ggml.merges", 9, v["merges"], 8),
          ("general.some_floats", 9, [1.0, 2.0], 6), ("general.nested", 9, [], 9)]
    for k, val in v["meta"].items():
        kv.append((k, 7, val, None) if isinstance(val, bool) else (k, 4, val, None))
    if template is not None:
        kv.append(("tokenizer.chat_template", 8, template, None))
    return kv


class GoldenTests(unittest.TestCase):
    """Ids and pieces against llama-tokenize."""

    @classmethod
    def setUpClass(cls):
        cls.g = load_goldens()
        cls.toks = {name: build(v) for name, v in cls.g["vocabularies"].items()}

    def test_goldens_cover_the_corners(self):
        g = self.g
        self.assertGreaterEqual(len(g["texts"]), 300)
        self.assertEqual(set(g["vocabularies"]), {"qwen4", "qwen35", "edge", "edge35"})
        texts = set(g["texts"])
        specials = [t for t, ty in zip(g["vocabularies"]["qwen4"]["tokens"], g["vocabularies"]["qwen4"]["token_type"])
                    if ty in (3, 4)]
        self.assertEqual([], [s for s in specials if s not in texts], "every special token alone")
        for want in ("\r\n", "\t\t", "1234567890", "I'm here", "\U0001f600", "你好，世界！",
                     "é", "aᲉ", "<|im_end|><|im_end|>"):
            self.assertIn(want, texts)

    def test_encode_matches_llama(self):
        for name, tok in self.toks.items():
            add = self.g["vocabularies"][name]["add_special"]
            for mode, ps in (("special", True), ("plain", False)):
                bad = [(t, want, got) for t, want in zip(self.g["texts"], self.g["cases"][name][mode])
                       for got in [tok.encode(t, parse_special=ps, add_special=add)] if got != want]
                self.assertEqual([], bad[:3], f"{name}/{mode}: {len(bad)} texts differ from llama-tokenize")

    def test_ignore_merges_matters(self):
        """The edge vocabulary holds words only reachable whole: qwen4 and qwen35 differ there, as llama's do."""
        c = self.g["cases"]
        differ = sum(a != b for a, b in zip(c["edge"]["special"], c["edge35"]["special"]))
        self.assertGreater(differ, 5)
        tok4, tok35 = self.toks["edge"], self.toks["edge35"]
        self.assertEqual(tok4.encode("hello"), [tok4.vocab["hello"]])
        self.assertNotEqual(tok35.encode("hello"), [tok35.vocab["hello"]])

    def test_pieces_match_llama(self):
        for name, tok in self.toks.items():
            pieces = self.g["pieces"][name]
            self.assertGreater(len(pieces), 300)
            bad = [(k, h, tok.token_bytes(int(k)).hex()) for k, h in pieces.items() if tok.token_bytes(int(k)).hex() != h]
            self.assertEqual([], bad[:5], name)

    def test_decode_matches_llama(self):
        """Every golden id sequence decodes to the pieces llama-tokenize printed, joined."""
        n = 0
        for name, tok in self.toks.items():
            pieces = {int(k): bytes.fromhex(h) for k, h in self.g["pieces"][name].items()}
            for mode in ("special", "plain"):
                for ids in self.g["cases"][name][mode]:
                    if all(t in pieces for t in ids):
                        self.assertEqual(b"".join(pieces[t] for t in ids), tok.detokenize(ids))
                        n += 1
        self.assertGreater(n, 5000)

    def test_round_trip(self):
        for name in ("qwen4", "qwen35"):
            tok = self.toks[name]
            for ps in (True, False):
                for text in self.g["texts"]:
                    ids = tok.encode(text, parse_special=ps)
                    self.assertEqual(text, tok.detokenize(ids).decode("utf-8", "surrogatepass"), (name, ps, text))
                    if not any("\ud800" <= c <= "\udfff" for c in text):
                        self.assertEqual(text, tok.decode(ids))

    def test_scan_equals_partition(self):
        """The regex scan (what PromptMemo repeats) gives llama.cpp's partition where it is offered."""
        for name in ("qwen4", "qwen35"):
            tok = self.toks[name]
            self.assertIsNotNone(tok._special_re)
            self.assertIsNotNone(tok._always_re)
            for text in self.g["texts"]:
                for ps in (True, False):
                    self.assertEqual(tok._encode_text(text, ps, (), exact=True),
                                     tok._encode_text(text, ps, (), exact=False), text)
        for name in ("edge", "edge35"):     # <ov / vlap> overlap: no scan, the partition runs
            self.assertIsNone(self.toks[name]._special_re)
            self.assertIsNone(self.toks[name]._always_re)

    def test_prompt_memo_loop(self):
        """serve/server.py PromptMemo: special tokens by `_special_re` left to right, the text between by
        `_encode_segment` - the same ids as encode(text, parse_special=True)."""
        tok = self.toks["qwen4"]
        for text in self.g["texts"]:
            out, pos = [], 0
            for m in tok._special_re.finditer(text):
                out += tok._encode_segment(text[pos:m.start()])
                out.append(tok.special_tokens[m.group(0)])
                pos = m.end()
            out += tok._encode_segment(text[pos:])
            self.assertEqual(tok.encode(text, parse_special=True), out, text)

    def test_random_special_mixes(self):
        tok = self.toks["qwen4"]
        rng = random.Random(7)
        parts = list(tok.special_tokens) + ["<|", "|>", "<", ">", "im_", "end", " ", "\n", "a", "é", "1"]
        for _ in range(400):
            text = "".join(rng.choice(parts) for _ in range(rng.randint(1, 12)))
            for ps in (True, False):
                self.assertEqual(tok._encode_text(text, ps, (), exact=True), tok.encode(text, ps), text)
                self.assertEqual(text, tok.decode(tok.encode(text, ps)))


class SpecialTokenTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        g = load_goldens()
        cls.tok = build(g["vocabularies"]["qwen4"])
        cls.edge = build(g["vocabularies"]["edge"])

    def test_server_facts(self):
        tok = self.tok
        self.assertEqual(tok.special_tokens["<|im_end|>"], 558)
        self.assertEqual(tok.special_ids, {"tokenizer.ggml.bos_token_id": 556, "tokenizer.ggml.eos_token_id": 558,
                                           "tokenizer.ggml.padding_token_id": 556})
        self.assertEqual(tok.eog_ids, [556, 558, 575, 576, 577])   # endoftext, im_end, fim_pad, repo_name, file_sep
        self.assertEqual((tok.bos_id, tok.eos_id, tok.add_bos, tok.add_eos), (556, 558, False, False))
        self.assertEqual(tok.token_types[570], Q.TYPE_USER_DEFINED)
        self.assertEqual(len(tok.token_types), len(tok))
        self.assertEqual(tok.aliases, {})
        self.assertEqual([558], tok.encode("<|im_end|>", parse_special=True))
        self.assertEqual(b"<|im_end|>", tok.token_bytes(558))

    def test_load_time_overrides(self):
        e = self.edge
        fim = e.vocab["<|fim_prefix|>"]
        self.assertEqual(4, e.file_token_types[fim])
        self.assertEqual(Q.TYPE_CONTROL, e.token_types[fim])               # fim detection makes it control
        self.assertEqual(Q.TYPE_USER_DEFINED, e.token_types[e.vocab["<|channel|>"]])
        self.assertEqual(Q.TYPE_CONTROL, e.token_types[e.vocab["<|end|>"]])
        self.assertIn(e.vocab["<|end|>"], e.eog_ids)
        self.assertTrue(e._attrs[e.vocab["<|unused_0|>"]] & Q.ATTR_UNUSED)
        self.assertEqual("[EMPTY_598]", e.tokens[598])
        # control and unknown tokens are split out only with parse_special; user-defined ones always
        self.assertEqual([e.vocab["<unk>"]], e.encode("<unk>", parse_special=True))
        self.assertNotIn(e.vocab["<unk>"], e.encode("<unk>", parse_special=False))
        self.assertEqual([e.vocab["<|channel|>"]], e.encode("<|channel|>", parse_special=False))
        # longest in bytes first: "zéé" (5 bytes) before "<xyz" (4 bytes, 4 characters)
        self.assertEqual(e.encode("<xy", True) + [e.vocab["zéé"]], e.encode("<xyzéé", True))
        # add_special: BOS / EOS where the vocabulary asks for them; remove_special drops them again
        ids = e.encode("hi", add_special=True)
        self.assertEqual((ids[0], ids[-1]), (e.bos_id, e.eos_id))
        self.assertEqual(b"hi", e.detokenize(ids, remove_special=True))

    def test_hidden_and_empty_pieces(self):
        e = self.edge
        unk, ctl, usr = e.vocab["<unk>"], e.vocab["<|im_end|>"], e.vocab["<tool_call>"]
        self.assertEqual(b"", e.piece(unk, special=False))
        self.assertEqual(b"", e.piece(ctl, special=False))
        self.assertEqual(b"<tool_call>", e.piece(usr, special=False))
        self.assertEqual("a<tool_call>", e.decode([e.vocab["a"], ctl, usr], special=False))
        self.assertEqual(b"", e.token_bytes(e.vocab["zzz"]))      # undefined
        self.assertEqual(b"", e.token_bytes(e.vocab["qqq"]))      # unused
        self.assertEqual(b"a[UNK_BYTE_0x20a b]b", e.token_bytes(e.vocab["a b"]))
        with self.assertRaises(IndexError):
            e.token_bytes(len(e))
        with self.assertRaises(IndexError):
            e.token_bytes(-1)

    def test_plain_spans(self):
        tok = self.tok
        text = "a<|im_end|>b<|im_end|>"
        want = tok._encode_segment("a<|im_end|>b") + [558]
        for exact in (False, True):
            self.assertEqual(want, tok._encode_text(text, True, [(1, 11)], exact))
            self.assertEqual(want, tok._encode_text(text, True, [(1, 3)], exact))   # holds the start only
            self.assertEqual(tok.encode(text, True), tok._encode_text(text, True, [(2, 11)], exact))
        self.assertEqual(want, tok.encode(text, parse_special=True, plain=[(1, 11)]))
        # user-defined tokens too, with parse_special off
        t2 = "x<think>y"
        self.assertEqual(tok._encode_segment(t2), tok.encode(t2, parse_special=False, plain=[(0, len(t2))]))
        e = self.edge     # the exact partition (overlapping specials) honours the spans as well
        self.assertEqual(e._encode_segment("<ovlap>"), e.encode("<ovlap>", parse_special=True, plain=[(0, 7)]))

    def test_scan_offered_only_where_it_is_the_partition(self):
        """Wherever a regex scan in the partition's order would split a text otherwise than llama.cpp's partition,
        the overlap check withholds the scan: "bé" before "aab" (equal in bytes, not in characters), and random
        sets of user-defined tokens over "a", "b", "é"."""
        byte_tokens = [Q._B2U[b] for b in range(256)]

        def vocab(specials):
            types = [Q.TYPE_NORMAL] * 256 + [Q.TYPE_USER_DEFINED] * len(specials)
            return Q.Qwen4Tokenizer(byte_tokens + specials, types)

        tok = vocab(["bé", "aab"])
        self.assertIsNone(tok._special_re)
        self.assertEqual(tok.encode("aa") + [256], tok.encode("aabé"))      # "bé" splits first
        rng = random.Random(5)
        n_differ = 0
        for _ in range(300):
            specials = list({"".join(rng.choice("abé") for _ in range(rng.randint(2, 4)))
                             for _ in range(rng.randint(2, 4))})
            rng.shuffle(specials)
            tok = vocab(specials)
            scan = re.compile("|".join(re.escape(t) for t, _ in tok._specials_all))
            differs = False
            for _ in range(40):
                text = "".join(rng.choice(specials + ["a", "b", "é"]) for _ in range(rng.randint(1, 6)))
                exact = tok._encode_text(text, False, (), exact=True)
                differs |= tok._encode_matching(text, scan) != exact
                self.assertEqual(exact, tok.encode(text), text)
            if differs:
                n_differ += 1
                self.assertIsNone(tok._special_re, specials)
        self.assertGreater(n_differ, 0)


class DecoderTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.g = load_goldens()
        cls.tok = build(cls.g["vocabularies"]["qwen4"])

    def test_incremental_equals_decode(self):
        tok, rng = self.tok, random.Random(11)
        for text in self.g["texts"]:
            ids = tok.encode(text, parse_special=True)
            for special in (True, False):
                d = tok.incremental_decoder(special=special)
                chunks = [d.push(t) for t in ids]
                if rng.random() < 0.5:
                    chunks.append(d.flush())
                else:
                    chunks.append(d.extend([]) + d.flush())
                want = tok.decode(ids, special=special)
                self.assertEqual(want, "".join(chunks), text)
                if "�" not in want:
                    self.assertFalse(any("�" in c for c in chunks), text)

    def test_holds_partial_characters(self):
        tok = self.tok
        ids = tok.encode("\U0001f600é中")
        self.assertGreater(len(ids), 3)               # the characters are split over tokens
        d = tok.incremental_decoder()
        out = []
        for t in ids:
            out.append(d.push(t))
            if out[-1] == "":
                self.assertNotEqual(b"", d.pending())
        self.assertEqual(["", "\U0001f600", "é", "", "中"], out)
        self.assertEqual("", d.flush())
        d = tok.incremental_decoder()                 # a stream cut inside a character ends in U+FFFD
        self.assertEqual("", d.push(ids[0]))
        self.assertEqual("�", d.flush())

    def test_special_tokens_in_stream(self):
        tok = self.tok
        ids = tok.encode("<think>\nok</think><|im_end|>", parse_special=True)
        d = tok.incremental_decoder(special=False)
        self.assertEqual("<think>\nok</think>", d.extend(ids) + d.flush())   # user-defined shown, control hidden
        d = tok.incremental_decoder(special=True)
        self.assertEqual("<think>\nok</think><|im_end|>", d.extend(ids) + d.flush())


class BpeTests(unittest.TestCase):

    def test_heap_equals_reference(self):
        tok = build(load_goldens()["vocabularies"]["qwen4"])
        rng = random.Random(3)
        alphabet = sorted({c for m in tok.merges for c in m if c != " "})
        for _ in range(3000):
            word = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 16)))
            self.assertEqual(reference_bpe(tok, word), tok._bpe(word), word)

    def test_synthetic_merges(self):
        """Random merge lists - duplicates, results outside the vocabulary, lines without a space, ranks that
        disagree with the order merges could happen in - against the reference."""
        rng = random.Random(5)
        for trial in range(30):
            letters = "abcde"
            tokens = list(letters)
            merges = []
            for _ in range(rng.randint(5, 25)):
                left = "".join(rng.choice(letters) for _ in range(rng.randint(1, 3)))
                right = "".join(rng.choice(letters) for _ in range(rng.randint(1, 3)))
                merges.append(f"{left} {right}")
                if rng.random() < 0.8 and left + right not in tokens:
                    tokens.append(left + right)
            merges += ["abc", merges[0]]
            for pre in ("qwen4", "qwen35"):
                tok = Q.Qwen4Tokenizer(tokens, None, merges, pre)
                for _ in range(100):
                    word = "".join(rng.choice(letters) for _ in range(rng.randint(1, 14)))
                    want = [tok.vocab[word]] if pre == "qwen4" and word in tok.vocab else reference_bpe(tok, word)
                    self.assertEqual(want, tok.encode(word), (trial, pre, word, merges))

    def test_long_runs(self):
        tok = build(load_goldens()["vocabularies"]["qwen4"])
        for text in ("a" * 20000, " " * 5000 + "x", "=" * 20000, "ab" * 10000):
            t0 = time.perf_counter()
            ids = tok.encode(text)
            self.assertLess(time.perf_counter() - t0, 10.0)
            self.assertEqual(text, tok.decode(ids))


class LoaderTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.g = load_goldens()
        cls.v = cls.g["vocabularies"]["qwen4"]
        cls.sample = cls.g["texts"][::7]

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def same(self, tok, name="qwen4"):
        v = self.g["vocabularies"][name]
        self.assertEqual(v["tokens"], tok.tokens)
        ref = build(v)
        self.assertEqual(ref.token_types, tok.token_types)
        self.assertEqual(ref.eog_ids, tok.eog_ids)
        self.assertEqual((ref.bos_id, ref.eos_id), (tok.bos_id, tok.eos_id))
        for text in self.sample:
            i = self.g["texts"].index(text)
            self.assertEqual(self.g["cases"][name]["special"][i], tok.encode(text, parse_special=True), text)
            self.assertEqual(self.g["cases"][name]["plain"][i], tok.encode(text, parse_special=False), text)

    def test_gguf(self):
        path = self.tmp / "v.gguf"
        write_gguf(path, gguf_kv(self.v, template="{{ messages }}"))
        md = Q.read_gguf_metadata(path, None)
        self.assertEqual([1.0, 2.0], md["general.some_floats"])
        self.assertEqual("qwen4", Q.tokenizer_pre(path))
        tok = Q.Qwen4Tokenizer.from_gguf(path)
        self.same(tok)
        self.assertEqual("{{ messages }}", tok.chat_template)
        self.assertEqual(tok.special_ids, build(self.v).special_ids)
        self.assertIsInstance(Q.load_tokenizer(path), Q.Qwen4Tokenizer)
        write_gguf(path, gguf_kv(self.v, pre="qwen35"))
        self.same(Q.Qwen4Tokenizer.from_gguf(path), "qwen35")

    def test_gguf_errors(self):
        bad = self.tmp / "bad.gguf"
        bad.write_bytes(b"NOPE" + bytes(40))
        with self.assertRaises(ValueError):
            Q.read_gguf_metadata(bad)
        path = self.tmp / "v.gguf"
        write_gguf(path, gguf_kv(self.v))
        cut = self.tmp / "cut.gguf"
        cut.write_bytes(path.read_bytes()[:3000])
        with self.assertRaises(ValueError):
            Q.Qwen4Tokenizer.from_gguf(cut)
        write_gguf(path, gguf_kv(self.v, pre="llama-bpe"))
        with self.assertRaises(ValueError):
            Q.Qwen4Tokenizer.from_gguf(path)
        self.assertIsNone(Q.load_tokenizer(path))           # another family: the caller's own loader
        kv = [e for e in gguf_kv(self.v) if e[0] != "tokenizer.ggml.merges"]
        write_gguf(path, kv)
        with self.assertRaises(ValueError):                 # llama.cpp refuses a BPE vocabulary without merges
            Q.Qwen4Tokenizer.from_gguf(path)
        write_gguf(path, gguf_kv(self.v) + [(Q._PREPEND_KEY, 8, "always", None)])
        with self.assertRaises(ValueError):
            Q.Qwen4Tokenizer.from_gguf(path)
        self.assertIsNone(Q.load_tokenizer(self.tmp / "missing.gguf"))
        self.assertIsNone(Q.load_tokenizer(bad))

    def test_vocabulary_checks(self):
        with self.assertRaises(ValueError):
            Q.Qwen4Tokenizer(["a", "b", "a"], None, [], "qwen4")
        with self.assertRaises(ValueError):                 # a BYTE token aborts llama.cpp's load
            Q.Qwen4Tokenizer(["a", "<0x0A>"], [1, 6], [], "qwen4")
        with self.assertRaises(ValueError):
            Q.Qwen4Tokenizer(["a"], None, [], "llama-bpe")
        tok = Q.Qwen4Tokenizer(["a", "", "b"], None, ["a b"], "qwen35")
        self.assertEqual("[EMPTY_1]", tok.tokens[1])
        self.assertEqual((None, None), (tok.bos_id, tok.eos_id))      # the default 11 is out of range here

    def hf_dir(self, root: Path, ignore_merges=True, pairs=True, compat=False):
        v = self.v
        tdir = root / "tokenizer-compat" if compat else root
        tdir.mkdir(parents=True, exist_ok=True)
        vocab, added = {}, []
        for i, (t, ty) in enumerate(zip(v["tokens"], v["token_type"])):
            if ty == 1:
                vocab[t] = i
            elif ty in (3, 4):
                added.append({"id": i, "content": t, "special": ty == 3 and not t.startswith("<|"),
                              "normalized": False, "lstrip": False, "rstrip": False, "single_word": False})
        merges = [m.split(" ", 1) for m in v["merges"]] if pairs else list(v["merges"])
        tj = {"version": "1.0", "added_tokens": added, "normalizer": {"type": "NFC"},
              "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                  {"type": "Split", "pattern": {"Regex": Q._QWEN35_HF_PATTERN}, "behavior": "Isolated",
                   "invert": False},
                  {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}]},
              "post_processor": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False,
                                 "use_regex": False},
              "model": {"type": "BPE", "ignore_merges": ignore_merges, "vocab": vocab, "merges": merges}}
        (tdir / "tokenizer.json").write_text(json.dumps(tj), encoding="utf-8")
        (tdir / "tokenizer_config.json").write_text(json.dumps(
            {"add_bos_token": False, "bos_token": None, "eos_token": "<|im_end|>", "pad_token": "<|endoftext|>",
             "chat_template": "{{ x }}"}), encoding="utf-8")
        # the model's config.json (vocab_size: the text model's) and, read beside tokenizer.json, its special ids
        model_cfg = {"text_config": {"vocab_size": len(v["tokens"])}, "vocab_size": 7}
        ids_cfg = {"bos_token_id": 556, "eos_token_id": 1}
        if compat:
            (root / "config.json").write_text(json.dumps(model_cfg), encoding="utf-8")
            (tdir / "config.json").write_text(json.dumps(ids_cfg), encoding="utf-8")
        else:
            (root / "config.json").write_text(json.dumps({**model_cfg, **ids_cfg}), encoding="utf-8")
        return root

    def test_hf_dir(self):
        root = self.hf_dir(self.tmp / "hf")
        self.assertEqual("qwen4", Q.tokenizer_pre(root))
        tok = Q.Qwen4Tokenizer.from_hf_dir(root)
        self.same(tok)
        self.assertEqual(build(self.v).special_ids, tok.special_ids)
        self.assertEqual("{{ x }}", tok.chat_template)
        self.assertIsInstance(Q.load_tokenizer(root), Q.Qwen4Tokenizer)
        self.same(Q.Qwen4Tokenizer.from_hf_dir(self.hf_dir(self.tmp / "hf35", ignore_merges=False, pairs=False)),
                  "qwen35")

    def test_hf_compat_dir(self):
        root = self.hf_dir(self.tmp / "model", compat=True)
        self.assertFalse((root / "tokenizer.json").exists())
        self.assertEqual("qwen4", Q.tokenizer_pre(root))
        self.same(Q.load_tokenizer(root))

    def test_hf_other_family(self):
        root = self.hf_dir(self.tmp / "other")
        tj = json.loads((root / "tokenizer.json").read_text(encoding="utf-8"))
        tj["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = r"\p{N}{1,3}| ?\p{L}+"
        (root / "tokenizer.json").write_text(json.dumps(tj), encoding="utf-8")
        self.assertIsNone(Q.tokenizer_pre(root))
        with self.assertRaises(ValueError):
            Q.Qwen4Tokenizer.from_hf_dir(root)
        self.same(Q.Qwen4Tokenizer.from_hf_dir(root, pre="qwen4"))
        self.assertIsNone(Q.load_tokenizer(root))

    def test_pack_dir(self):
        tok = build(self.v)
        tok.chat_template = "{{ y }}"
        out = Q.write_pack_dir(tok, self.tmp / "pack" / "tokenizer")
        meta = json.loads((out / "tokenizer.json").read_text(encoding="utf-8"))
        self.assertEqual(("gpt2", "qwen4"), (meta["model"], meta["pre"]))
        self.assertEqual("qwen4", Q.tokenizer_pre(out))
        back = Q.load_tokenizer(out)
        self.assertIsInstance(back, Q.Qwen4Tokenizer)
        self.same(back)
        self.assertEqual(tok.special_ids, back.special_ids)
        self.assertEqual("{{ y }}", back.chat_template)
        # the plan's contract: anything but a qwen4 source is None, so the caller keeps its existing loader
        for pre in ("glm4", "qwen35"):
            meta["pre"] = pre
            (out / "tokenizer.json").write_text(json.dumps(meta), encoding="utf-8")
            self.assertEqual(pre, Q.tokenizer_pre(out))
            self.assertIsNone(Q.load_tokenizer(out))
        self.assertEqual("qwen35", Q.load_tokenizer(out, pre_types=Q.PRE_TYPES).pre)
        (out / "tokenizer.json").unlink()                # an existing pack: vocab.json, merges.txt, no tokenizer.json
        self.assertEqual("qwen35", Q.tokenizer_pre(out))
        self.assertIsNone(Q.load_tokenizer(out))
        self.assertIsNone(Q.load_tokenizer(self.tmp / "nothing-here"))
        # the switches go through the pack too
        sw = build({**self.v, "meta": {**self.v["meta"], Q._CLEAN_KEY: True, "tokenizer.ggml.add_space_prefix": True,
                                       Q._PREPEND_KEY: "first"}})
        back = Q.Qwen4Tokenizer.from_pack_dir(Q.write_pack_dir(sw, self.tmp / "pack2"))
        self.assertEqual((True, True, "first"), (back.clean_spaces, back.add_space_prefix, back.prepend_scheme))
        self.assertEqual(sw.encode(" x. 's", True), back.encode(" x. 's", True))


class UnicodeTests(unittest.TestCase):

    def test_split_covers_text(self):
        rng = random.Random(9)
        for _ in range(500):
            text = "".join(chr(rng.choice([rng.randrange(0x20, 0x80), rng.randrange(0x80, 0x3000),
                                           rng.randrange(0x3000, 0x30000), 0x0A, 0x0D, 0x09]))
                           for _ in range(rng.randint(1, 30)))
            self.assertEqual(text, "".join(Q._SPLIT_RE.findall(text)))

    @unittest.skipUnless(unicodedata.unidata_version == "15.1.0", "needs Python's Unicode 15.1 tables (3.13)")
    def test_table_is_unicode_15_1(self):
        cls_of = {"L": 1, "M": 2, "N": 3}
        for a, b, cls in Q.lmn_runs():
            for cp in (a, b - 1, (a + b) // 2):
                self.assertEqual(cls, cls_of.get(unicodedata.category(chr(cp))[0], 0), hex(cp))

    def test_class_fix(self):
        chars, fix = Q.class_fix()
        runs = Q.lmn_runs()
        starts = [a for a, _, _ in runs]
        pat = {1: r"\p{L}", 2: r"\p{M}", 3: r"\p{N}"}
        import bisect
        for cp, stand_in in list(fix.items())[:: max(1, len(fix) // 500)]:
            cls = runs[bisect.bisect_right(starts, cp) - 1][2]
            self.assertTrue(cls == 0 or not regex.match(pat[cls], chr(cp)), hex(cp))
            for c, p in pat.items():
                self.assertEqual(c == cls, bool(regex.match(p, stand_in)), (hex(cp), c))
        self.assertEqual(len(chars), len(fix))


if __name__ == "__main__":
    unittest.main()
