# Project Maya - qwen4moe
"""Tests for serve/qwen4_tokenizer.py.

Against llama.cpp (commit c1ba741d) without llama.cpp or a GGUF: tests/qwen4moe/tokenizer/goldens.json (made by
tools/qwen4/make_tokenize_goldens.py) holds the tiny Qwen4 vocabulary and three variants of it, each whole, and
three of them with a GGUF switch set that no Qwen vocabulary sets (clean_spaces, add_space_prefix, prepend scheme
"first").  For each: llama-tokenize's ids of every text, special tokens parsed and not, and what libllama's
vocabulary API says - the attribute of every id, the end-of-generation set, the special ids, add_bos / add_eos, every
piece (special tokens rendered and not) and a digest of llama_detokenize (remove_special x unparse_special) on the
ids of every text and on random id sequences.  Also: round trips, the incremental decoder, plain spans, the regex
scan against the exact partition, the BPE against a plain reference, the piece cache, the clean-up passes, the
loaders (GGUF; Hugging Face directory with tokenizer-compat/, read as gguf-py's SpecialVocab reads it; pack
directory) and load_tokenizer's routing.  Opt-in (MAYA_QWEN4_GGUF: the first part of a Qwen4-35B-A3B GGUF): the
real vocabulary against llama.cpp's answers for it in tests/qwen4moe/real_oracle/tokenize.json."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import random
import re
import struct
import sys
import tempfile
import time
import unicodedata
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve import qwen4_tokenizer as Q  # noqa: E402
# the real Qwen4-35B-A3B vocabulary (tests/qwen4moe/tokenizer/real-vocab.gguf.xz) against llama.cpp's goldens
from serve.test_qwen4_tokenizer_real import RealVocabTests  # noqa: E402,F401

GOLDENS = ROOT / "tests" / "qwen4moe" / "tokenizer" / "goldens.json"


def load_goldens() -> dict:
    with open(GOLDENS, encoding="utf-8") as f:
        return json.load(f)


def build(v: dict, pre: str | None = None, meta: dict | None = None) -> Q.Qwen4Tokenizer:
    """The tokenizer of a goldens vocabulary (`pre`, `meta`: another pre-tokenizer, GGUF keys added)."""
    return Q.Qwen4Tokenizer(v["tokens"], v["token_type"], v["merges"], pre or v["pre"], {**v["meta"], **(meta or {})})


def golden_tok(g: dict, name: str) -> Q.Qwen4Tokenizer:
    """The tokenizer of a vocabulary or a variant (a vocabulary with GGUF keys added) of the goldens."""
    if name in g["vocabularies"]:
        return build(g["vocabularies"][name])
    var = g["variants"][name]
    return build(g["vocabularies"][var["vocabulary"]], var["pre"], var["meta"])


def golden_cases(g: dict, name: str) -> dict:
    """llama_tokenize's ids for `name` (a variant names the cases that hold for it)."""
    return g["cases"][g["variants"][name]["cases"] if name in g["variants"] else name]


def detok_sequences(g: dict, name: str) -> list:
    """The id sequences llama_detokenize was run on for `name`: its vocabulary's ids of every text (special tokens
    parsed), then the random sequences."""
    vname = g["llama_vocab"][name]["vocabulary"]
    return g["cases"][vname]["special"] + g["detok_sequences"][vname]


def detok_digest(outs) -> str:
    """The generator's digest of llama_detokenize's four renderings of one sequence."""
    h = hashlib.sha256()
    for o in outs:
        h.update(len(o).to_bytes(4, "little") + o)
    return h.hexdigest()[:16]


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
            byte_tokens = (chr(b) if b < 0x80 else chr(0xDC00 + b) for b in s.encode())
            out += [tok.vocab[k] for k in byte_tokens if k in tok.vocab]
    return out


# (text, what llama_detokenize made of it with tokenizer.ggml.clean_spaces on), from llama.cpp c1ba741d
CLEAN_CASES = (
    (" ' ' ", "'' "), (" ' ' ' ", "'''"), ("a ' b", "a'b"), (" 's", "'s"), ("  's", " 's"),
    ("x 's 'm 're 've 'll 't 'd", "x's'm're've 'll 't 'd"), (" ? ! . ,", "?!.,"), ("x ' 's", "x''s"),
    (" ' s", "'s"), ("' '", "' '"), (" '", " '"), ("a 'r", "a 'r"), (" 's ' ", "'s'"), (" , . ' ' 's", ",.'''s"),
    ("a  ?b", "a ?b"), (". .", ".."), ("a ' ' b", "a'' b"), (" 'RE", " 'RE"), ("x ?? y", "x?? y"),
    (" ' '' ' ", "''''"))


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
    """Everything against llama.cpp's own answers."""

    @classmethod
    def setUpClass(cls):
        cls.g = load_goldens()
        cls.toks = {name: golden_tok(cls.g, name) for name in cls.g["llama_vocab"]}

    def test_goldens_cover_the_corners(self):
        g = self.g
        self.assertGreaterEqual(len(g["texts"]), 300)
        self.assertEqual(set(g["vocabularies"]), {"qwen4", "qwen35", "edge", "edge35"})
        self.assertEqual(set(g["variants"]), {"qwen4-clean", "edge-space", "edge-first"})
        self.assertEqual(set(g["llama_vocab"]), set(g["vocabularies"]) | set(g["variants"]))
        texts = set(g["texts"])
        specials = [t for t, ty in zip(g["vocabularies"]["qwen4"]["tokens"], g["vocabularies"]["qwen4"]["token_type"])
                    if ty in (3, 4)]
        self.assertEqual([], [s for s in specials if s not in texts], "every special token alone")
        for want in ("\r\n", "\t\t", "1234567890", "I'm here", "\U0001f600", "你好，世界！",
                     "e\u0301", "a\u1c89", "<|im_end|><|im_end|>"):
            self.assertIn(want, texts)
        for name, lv in g["llama_vocab"].items():
            n = len(g["vocabularies"][lv["vocabulary"]]["tokens"])
            self.assertEqual((n, n), (len(lv["attr"]), len(lv["piece"])), name)
            self.assertEqual(16 * len(detok_sequences(g, name)), len(lv["detok"]), name)
        # where llama_detokenize is not the pieces joined: nowhere for the Qwen vocabularies, often for the variants
        joined = {name: [lv["detok_not_joined"][k] for k in ("00", "01", "10", "11")]
                  for name, lv in g["llama_vocab"].items()}
        self.assertEqual([0, 0, 0, 0], joined["qwen4"])
        self.assertTrue(all(joined["qwen4-clean"]), joined)
        self.assertGreater(joined["edge-space"][0], 0)
        self.assertGreater(joined["edge-first"][0], joined["edge-space"][0])

    def test_encode_matches_llama(self):
        """Every text through every vocabulary and variant, special tokens parsed and not, with llama-tokenize's
        add_special (the vocabulary's add_bos)."""
        for name, tok in self.toks.items():
            add = self.g["llama_vocab"][name]["add_bos"]
            cases = golden_cases(self.g, name)
            for mode, ps in (("special", True), ("plain", False)):
                bad = [(t, want, got) for t, want in zip(self.g["texts"], cases[mode])
                       for got in [tok.encode(t, parse_special=ps, add_special=add)] if got != want]
                self.assertEqual([], bad[:3], f"{name}/{mode}: {len(bad)} texts differ from llama.cpp")

    def test_prepend_first_changes_ids(self):
        """Prepend scheme "first" (U+2581 before the first raw run) changes most ids; add_space_prefix changes none
        (llama.cpp's BPE tokenizer does not read it)."""
        g = self.g
        self.assertEqual(("edge-first", "edge"), (g["variants"]["edge-first"]["cases"],
                                                  g["variants"]["edge-space"]["cases"]))
        differ = sum(a != b for a, b in zip(g["cases"]["edge"]["special"], g["cases"]["edge-first"]["special"]))
        self.assertGreater(differ, 300)

    def test_ignore_merges_matters(self):
        """The edge vocabulary holds words only reachable whole: qwen4 and qwen35 differ there, as llama's do."""
        c = self.g["cases"]
        differ = sum(a != b for a, b in zip(c["edge"]["special"], c["edge35"]["special"]))
        self.assertGreater(differ, 5)
        tok4, tok35 = self.toks["edge"], self.toks["edge35"]
        self.assertEqual(tok4.encode("hello"), [tok4.vocab["hello"]])
        self.assertNotEqual(tok35.encode("hello"), [tok35.vocab["hello"]])

    def test_vocab_facts_match_llama(self):
        """llama_vocab_get_attr of every id, llama_vocab_is_eog, the special ids (llama_vocab_bos ... fim_sep),
        llama_vocab_get_add_bos / add_eos."""
        for name, tok in self.toks.items():
            lv = self.g["llama_vocab"][name]
            self.assertEqual(lv["attr"], tok._attrs, name)
            self.assertEqual(lv["eog"], tok.eog_ids, name)
            self.assertEqual((lv["add_bos"], lv["add_eos"]), (tok.add_bos, tok.add_eos), name)
            for kind, want in lv["ids"].items():
                got, want = tok.special_by_kind.get(kind), (None if want < 0 else want)
                if kind == "eot" and got != want:
                    # several end-of-turn texts in one vocabulary (edge: <|im_end|> and <|end|>): llama.cpp takes the
                    # first its hash map yields, this module the first in llama.cpp's list; both end generation
                    eots = [tok.vocab[t] for t in Q._EOT_TEXTS if t in tok.vocab]
                    self.assertTrue(name.startswith("edge") and len(eots) > 1, name)
                    self.assertEqual(eots[0], got, name)
                    self.assertIn(want, eots, name)
                    self.assertTrue({got, want} <= set(tok.eog_ids), name)
                    continue
                self.assertEqual(want, got, (name, kind))

    def test_pieces_match_llama(self):
        """llama_token_to_piece of every id, special tokens rendered and not (hidden: the ids rendered empty)."""
        for name, tok in self.toks.items():
            lv = self.g["llama_vocab"][name]
            hidden = set(lv["hidden"])
            bad = [i for i, h in enumerate(lv["piece"]) if tok.piece(i, True).hex() != h]
            self.assertEqual([], bad[:5], name)
            bad = [i for i, h in enumerate(lv["piece"])
                   if tok.piece(i, False) != (b"" if i in hidden else bytes.fromhex(h))]
            self.assertEqual([], bad[:5], name)
            self.assertEqual(lv["piece"], [tok.token_bytes(i).hex() for i in range(len(tok))], name)

    def test_detokenize_matches_llama(self):
        """llama_detokenize with remove_special and unparse_special off and on, on the ids of every text and on the
        random sequences: the same four outputs per sequence (by their digest), and the same count of outputs that
        are not the pieces joined."""
        n = 0
        for name, tok in self.toks.items():
            lv = self.g["llama_vocab"][name]
            seqs = detok_sequences(self.g, name)
            bad, not_joined = [], [0, 0, 0, 0]
            for j, ids in enumerate(seqs):
                outs = [tok.detokenize(ids, remove_special=bool(k & 2), unparse_special=bool(k & 1))
                        for k in range(4)]
                if detok_digest(outs) != lv["detok"][16 * j:16 * j + 16]:
                    bad.append(ids)
                for k in range(4):
                    not_joined[k] += outs[k] != b"".join(tok.piece(t, bool(k & 1)) for t in ids)
                self.assertEqual(outs[1].decode("utf-8", "replace"), tok.decode(ids))
                self.assertEqual(outs[0].decode("utf-8", "replace"), tok.decode(ids, special=False))
                n += 1
            self.assertEqual([], bad[:3], f"{name}: {len(bad)} of {len(seqs)} sequences detokenize otherwise")
            self.assertEqual([lv["detok_not_joined"][k] for k in ("00", "01", "10", "11")], not_joined, name)
        self.assertGreater(n, 6000)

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
        for name in ("qwen4", "qwen35", "qwen4-clean"):
            tok = self.toks[name]
            self.assertIsNotNone(tok._special_re)
            self.assertIsNotNone(tok._finder[False])
            for text in self.g["texts"]:
                for ps in (True, False):
                    self.assertEqual(tok._encode_text(text, ps, (), exact=True),
                                     tok._encode_text(text, ps, (), exact=False), text)
        for name in ("edge", "edge35", "edge-first"):     # <ov / vlap> overlap: no scan, the partition runs
            self.assertIsNone(self.toks[name]._special_re)
            self.assertIsNone(self.toks[name]._finder[False])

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
        cls.g = load_goldens()
        cls.tok = build(cls.g["vocabularies"]["qwen4"])
        cls.edge = build(cls.g["vocabularies"]["edge"])

    def test_server_facts(self):
        tok = self.tok
        self.assertEqual(tok.special_tokens["<|im_end|>"], 558)
        self.assertEqual(tok.special_ids, {"tokenizer.ggml.bos_token_id": 556, "tokenizer.ggml.eos_token_id": 558,
                                           "tokenizer.ggml.padding_token_id": 556})
        self.assertEqual(tok.eog_ids, [556, 558, 575, 576, 577])   # endoftext, im_end, fim_pad, repo_name, file_sep
        self.assertEqual((tok.bos_id, tok.eos_id, tok.eot_id, tok.pad_id, tok.add_bos, tok.add_eos),
                         (556, 558, 558, 556, False, False))
        self.assertEqual({"bos": 556, "eos": 558, "eot": 558, "pad": 556, "fim_pre": 572, "fim_suf": 574,
                          "fim_mid": 573, "fim_pad": 575, "fim_rep": 576, "fim_sep": 577}, tok.special_by_kind)
        self.assertEqual((False, False, None), (tok.clean_spaces, tok.add_space_prefix, tok.prepend_scheme))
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

    def test_end_of_turn_pick(self):
        """The first end-of-turn candidate in llama.cpp's list wins (llama.cpp with libstdc++ picks the same on the
        Qwen vocabularies; on edge it picks <|end|>), and so for fim; ids the file names are kept."""
        e = self.edge
        self.assertEqual(e.vocab["<|im_end|>"], e.eot_id)
        self.assertIn(e.vocab["<|end|>"], e.eog_ids)
        self.assertEqual(e.vocab["<|fim_prefix|>"], e.special_by_kind["fim_pre"])
        v = self.g["vocabularies"]["edge"]
        named = build(v, meta={"tokenizer.ggml.eot_token_id": v["tokens"].index("<|end|>")})
        self.assertEqual(named.vocab["<|end|>"], named.eot_id)
        self.assertEqual(e.eog_ids, named.eog_ids)
        out_of_range = build(v, meta={"tokenizer.ggml.eot_token_id": 10 ** 6})
        self.assertEqual(e.eot_id, out_of_range.eot_id)          # an id outside the vocabulary: detection runs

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
            scan = re.compile("|".join(re.escape(t) for t, _ in tok._partition[True]))
            differs = False
            for _ in range(40):
                text = "".join(rng.choice(specials + ["a", "b", "é"]) for _ in range(rng.randint(1, 6)))
                exact = tok._encode_text(text, False, (), exact=True)
                differs |= tok._encode_scan(text, scan) != exact
                self.assertEqual(exact, tok.encode(text), text)
            if differs:
                n_differ += 1
                self.assertIsNone(tok._special_re, specials)
        self.assertGreater(n_differ, 0)


class SwitchTests(unittest.TestCase):
    """The GGUF switches no Qwen vocabulary sets but llama.cpp honours (the goldens check them against llama.cpp
    too): clean_spaces, add_space_prefix, metaspace prepend scheme "first"."""

    @classmethod
    def setUpClass(cls):
        cls.g = load_goldens()
        cls.v = cls.g["vocabularies"]["qwen4"]

    def test_clean_spaces(self):
        for text, want in CLEAN_CASES:
            self.assertEqual(want.encode(), Q._clean_spaces(text.encode()), text)
        tok = build(self.v, meta={Q._CLEAN_KEY: True})
        self.assertTrue(tok.clean_spaces)
        for text, want in CLEAN_CASES:
            ids = tok.encode(text)
            self.assertEqual(want, tok.decode(ids), text)
            d = tok.incremental_decoder()            # the stream has the pieces' text (the clean-up needs it whole)
            self.assertEqual(text, d.extend(ids) + d.flush(), text)

    def test_add_space_prefix(self):
        tok = build(self.v, meta={"tokenizer.ggml.add_space_prefix": True})
        seg = tok._encode_segment
        self.assertEqual(seg(" a b"), tok.encode(" a b"))                     # encode does not read it
        self.assertEqual(b"a b", tok.detokenize(seg(" a b")))
        self.assertEqual(b"<|im_end|> a b", tok.detokenize([558] + seg(" a b")))   # the first piece only
        self.assertEqual(b" a b", tok.detokenize([558] + seg(" a b"), unparse_special=False))

    def test_prepend_first(self):
        """U+2581 before the first fragment where that is raw text not starting with it; detokenize drops the
        leading space of the first piece rendered (past hidden special tokens)."""
        tok = build(self.v, meta={Q._PREPEND_KEY: "first"})
        seg = tok._encode_segment
        self.assertIsNone(tok._special_re)           # PromptMemo's loop would not put U+2581 in
        self.assertEqual(seg("\u2581hi"), tok.encode("hi"))
        self.assertEqual(seg("\u2581hi") + [558] + seg("x"), tok.encode("hi<|im_end|>x", parse_special=True))
        self.assertEqual([558] + seg("hi"), tok.encode("<|im_end|>hi", parse_special=True))
        self.assertEqual(seg("\u2581<|im_end|>hi"), tok.encode("<|im_end|>hi", parse_special=False))
        self.assertEqual(seg("\u2581x"), tok.encode("\u2581x"))
        self.assertEqual([], tok.encode(""))
        ids = [558] + seg(" a b")
        self.assertEqual(b"<|im_end|> a b", tok.detokenize(ids))
        self.assertEqual(b"a b", tok.detokenize(ids, unparse_special=False))
        d = tok.incremental_decoder(special=False)
        self.assertEqual("a b", d.extend(ids) + d.flush())
        with self.assertRaises(ValueError):
            build(self.v, meta={Q._PREPEND_KEY: "always"})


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

    def test_incremental_on_every_golden_sequence(self):
        """Every sequence llama_detokenize was run on, through every vocabulary and variant, one id at a time: the
        stream is decode()'s text (where clean_spaces is on, the pieces' text: the clean-up needs the whole)."""
        n = 0
        for name in self.g["llama_vocab"]:
            tok = golden_tok(self.g, name)
            for ids in detok_sequences(self.g, name):
                for special in (True, False):
                    d = tok.incremental_decoder(special=special)
                    got = "".join(d.push(t) for t in ids) + d.flush()
                    if tok.clean_spaces:
                        want = b"".join(tok.piece(t, special) for t in ids).decode("utf-8", "replace")
                    else:
                        want = tok.decode(ids, special=special)
                    self.assertEqual(want, got, (name, ids, special))
                    n += 1
        self.assertGreater(n, 12000)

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
            self.assertEqual(reference_bpe(tok, word), tok._bpe_session(word), word)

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

    def test_piece_cache(self):
        """The piece cache is bounded and changes no ids."""
        g = load_goldens()
        tok, small = build(g["vocabularies"]["qwen4"]), build(g["vocabularies"]["qwen4"])
        small.CACHE_MAX = 40
        for _ in range(2):
            for text in g["texts"]:
                want = tok._encode_text(text, True, (), exact=True)
                self.assertEqual(want, small.encode(text, parse_special=True), text)
                self.assertLessEqual(len(small._cache), 40)
        self.assertGreater(len(tok._cache), 40)
        self.assertEqual(tok._cache, {p: tok._encode_piece(p) for p in tok._cache})


class LoaderTests(unittest.TestCase):

    HF_CFG = {"add_bos_token": False, "bos_token": None, "eos_token": "<|im_end|>", "pad_token": "<|endoftext|>",
              "chat_template": "{{ x }}"}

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

    def hf_dir(self, root: Path, ignore_merges=True, pairs=True, compat=False, cfg=HF_CFG, post=None,
               ids_cfg=None, merges_txt=False, extra_pre=()):
        """A Hugging Face model directory holding the qwen4 vocabulary: tokenizer.json at the root or in
        tokenizer-compat/, tokenizer_config.json there (cfg; None: none), the model's config.json (vocab_size: the
        text model's) and, read beside tokenizer.json, the special ids (ids_cfg)."""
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
        if merges_txt:      # the merges in merges.txt instead: a header, a blank and a malformed line among them
            merges = []
            lines = ["#version: 0.2"] + v["merges"][:5] + ["", "not a merge", "a b c"] + v["merges"][5:]
            (tdir / "merges.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        tj = {"version": "1.0", "added_tokens": added, "normalizer": {"type": "NFC"},
              "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                  {"type": "Split", "pattern": {"Regex": Q._QWEN35_HF_PATTERN}, "behavior": "Isolated",
                   "invert": False},
                  {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
                  *extra_pre]},
              "post_processor": post or {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False,
                                         "use_regex": False},
              "model": {"type": "BPE", "ignore_merges": ignore_merges, "vocab": vocab, "merges": merges}}
        (tdir / "tokenizer.json").write_text(json.dumps(tj), encoding="utf-8")
        if cfg is not None:
            (tdir / "tokenizer_config.json").write_text(json.dumps(cfg), encoding="utf-8")
        model_cfg = {"text_config": {"vocab_size": len(v["tokens"])}, "vocab_size": 7}
        ids_cfg = {"bos_token_id": 556, "eos_token_id": 1} if ids_cfg is None else ids_cfg
        if compat:
            (root / "config.json").write_text(json.dumps(model_cfg), encoding="utf-8")
            (tdir / "config.json").write_text(json.dumps(ids_cfg), encoding="utf-8")
        else:
            (root / "config.json").write_text(json.dumps({**model_cfg, **ids_cfg}), encoding="utf-8")
        return root

    @staticmethod
    def hf_keys(root: Path) -> tuple[dict, str | None]:
        """The GGUF keys gguf-py's SpecialVocab would write for the directory (merges apart) and its template."""
        tdir = Q._hf_tokenizer_dir(root)
        meta, template = Q._hf_special_vocab(tdir, json.loads((tdir / "tokenizer.json").read_text(encoding="utf-8")))
        meta.pop("merges")
        return meta, template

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
        self.same(Q.Qwen4Tokenizer.from_hf_dir(self.hf_dir(self.tmp / "txt", merges_txt=True)))

    def test_hf_compat_dir(self):
        root = self.hf_dir(self.tmp / "model", compat=True)
        self.assertFalse((root / "tokenizer.json").exists())
        self.assertEqual("qwen4", Q.tokenizer_pre(root))
        self.same(Q.load_tokenizer(root))
        # a tokenizer.json at the root is the one the converter reads
        (root / "tokenizer.json").write_text(json.dumps({"model": {"type": "Unigram"}}), encoding="utf-8")
        self.assertIsNone(Q.tokenizer_pre(root))
        self.assertIsNone(Q.load_tokenizer(root))

    def test_hf_special_vocab(self):
        """What gguf-py's SpecialVocab makes of the directory, as the converter writes it into the GGUF."""
        bos, eos, pad, add_bos, add_eos, eot, sep, add_sep = (
            "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id", "tokenizer.ggml.padding_token_id",
            "tokenizer.ggml.add_bos_token", "tokenizer.ggml.add_eos_token", "tokenizer.ggml.eot_token_id",
            "tokenizer.ggml.seperator_token_id", "tokenizer.ggml.add_sep_token")
        # tokenizer_config.json first (its tokens looked up among the added tokens), then config.json; the
        # ByteLevel post-processor leaves add_bos / add_eos off
        meta, template = self.hf_keys(self.hf_dir(self.tmp / "a"))
        self.assertEqual({bos: 556, eos: 558, pad: 556, add_bos: False, add_eos: False}, meta)
        self.assertEqual("{{ x }}", template)
        # no tokenizer_config.json: config.json's ids alone, no template
        meta, template = self.hf_keys(self.hf_dir(self.tmp / "b", cfg=None))
        self.assertEqual(({bos: 556, eos: 1, add_bos: False, add_eos: False}, None), (meta, template))
        # config.json's text_config where the root has no id
        meta, _ = self.hf_keys(self.hf_dir(self.tmp / "c", cfg=None,
                                           ids_cfg={"bos_token_id": 557, "text_config": {
                                               "vocab_size": len(self.v["tokens"]), "bos_token_id": 556,
                                               "eos_token_id": 558, "pad_token_id": 556}}))
        self.assertEqual({bos: 557, eos: 558, pad: 556, add_bos: False, add_eos: False}, meta)
        # TemplateProcessing: a first token becomes bos (and adds it), the last one eos
        single = [{"SpecialToken": {"id": "<|endoftext|>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
                  {"SpecialToken": {"id": "<|im_end|>", "type_id": 0}}]
        post = {"type": "TemplateProcessing", "single": single, "pair": [], "special_tokens": {}}
        root = self.hf_dir(self.tmp / "d", cfg={"eos_token": "<|im_end|>"}, post=post)
        meta, _ = self.hf_keys(root)
        self.assertEqual({bos: 556, eos: 558, add_bos: True, add_eos: True}, meta)
        tok = Q.Qwen4Tokenizer.from_hf_dir(root)
        self.assertEqual([556] + tok.encode("hi") + [558], tok.encode("hi", add_special=True))
        self.assertEqual(b"hi", tok.detokenize(tok.encode("hi", add_special=True), remove_special=True))
        # ... and a last token other than the configured eos takes its place: the old eos becomes eot
        post = {"type": "TemplateProcessing", "single": single[1:], "pair": [], "special_tokens": {}}
        root = self.hf_dir(self.tmp / "e", cfg={"eos_token": "<|endoftext|>", "add_bos_token": False}, post=post)
        meta, _ = self.hf_keys(root)
        self.assertEqual({bos: 556, eos: 558, eot: 556, add_bos: False, add_eos: True}, meta)
        tok = Q.Qwen4Tokenizer.from_hf_dir(root)
        self.assertEqual((558, 556), (tok.eos_id, tok.eot_id))
        # RobertaProcessing adds bos, eos and sep (sep: its own, where the config names none)
        post = {"type": "RobertaProcessing", "sep": ["<|im_end|>", 558], "cls": ["<|endoftext|>", 556],
                "trim_offsets": False, "add_prefix_space": False}
        meta, _ = self.hf_keys(self.hf_dir(self.tmp / "f", cfg={"eos_token": "<|im_end|>"}, post=post))
        self.assertEqual({bos: 556, eos: 558, sep: 558, add_bos: True, add_eos: True, add_sep: True}, meta)
        # clean_up_tokenization_spaces is the vocabulary's clean_spaces
        root = self.hf_dir(self.tmp / "g", cfg={**self.HF_CFG, "clean_up_tokenization_spaces": True})
        self.assertTrue(Q.Qwen4Tokenizer.from_hf_dir(root).clean_spaces)
        self.assertEqual("x's.", Q.Qwen4Tokenizer.from_hf_dir(root).decode(build(self.v).encode("x 's .")))
        root = self.hf_dir(self.tmp / "h", cfg={**self.HF_CFG, "clean_up_tokenization_spaces": False})
        self.assertEqual(False, self.hf_keys(root)[0][Q._CLEAN_KEY])
        # a Metaspace pre-tokenizer's prepend scheme
        meta_first = {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "first", "split": False}
        root = self.hf_dir(self.tmp / "i", extra_pre=[meta_first])
        tok = Q.Qwen4Tokenizer.from_hf_dir(root)
        self.assertEqual(("qwen4", "first"), (tok.pre, tok.prepend_scheme))
        self.assertEqual(tok._encode_segment("\u2581hi"), tok.encode("hi"))
        root = self.hf_dir(self.tmp / "j", extra_pre=[{**meta_first, "prepend_scheme": "always"}])
        with self.assertRaises(ValueError):
            Q.Qwen4Tokenizer.from_hf_dir(root)
        # a negative id is an error, as in gguf-py
        with self.assertRaises(ValueError):
            self.hf_keys(self.hf_dir(self.tmp / "k", ids_cfg={"eos_token_id": -1}))

    def test_hf_chat_template(self):
        """chat_template.jinja, else chat_template.json, else tokenizer_config.json's own (a list of named ones: the
        last "default"); nothing without a tokenizer_config.json."""
        root = self.hf_dir(self.tmp / "t")
        (root / "chat_template.json").write_text(json.dumps({"chat_template": "{{ json }}"}), encoding="utf-8")
        (root / "chat_template.jinja").write_text("{{ jinja }}", encoding="utf-8")
        self.assertEqual("{{ jinja }}", Q.Qwen4Tokenizer.from_hf_dir(root).chat_template)
        (root / "chat_template.jinja").unlink()
        self.assertEqual("{{ json }}", Q.Qwen4Tokenizer.from_hf_dir(root).chat_template)
        (root / "chat_template.json").unlink()
        self.assertEqual("{{ x }}", Q.Qwen4Tokenizer.from_hf_dir(root).chat_template)
        named = [{"name": "tool_use", "template": "{{ t }}"}, {"name": "default", "template": "{{ d }}"},
                 {"name": "default", "template": "{{ d2 }}"}, {"name": "default", "template": None}]
        root = self.hf_dir(self.tmp / "u", cfg={**self.HF_CFG, "chat_template": named})
        self.assertEqual("{{ d2 }}", Q.Qwen4Tokenizer.from_hf_dir(root).chat_template)
        root = self.hf_dir(self.tmp / "v", cfg={**self.HF_CFG, "chat_template": named[:1]})
        self.assertIsNone(Q.Qwen4Tokenizer.from_hf_dir(root).chat_template)
        root = self.hf_dir(self.tmp / "w", cfg=None)
        (root / "chat_template.jinja").write_text("{{ jinja }}", encoding="utf-8")
        self.assertIsNone(Q.Qwen4Tokenizer.from_hf_dir(root).chat_template)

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
        sw = build(self.v, meta={Q._CLEAN_KEY: True, "tokenizer.ggml.add_space_prefix": True, Q._PREPEND_KEY: "first"})
        back = Q.Qwen4Tokenizer.from_pack_dir(Q.write_pack_dir(sw, self.tmp / "pack2"))
        self.assertEqual((True, True, "first"), (back.clean_spaces, back.add_space_prefix, back.prepend_scheme))
        self.assertEqual(sw.encode(" x. 's", True), back.encode(" x. 's", True))


# llama.cpp's whitespace (unicode_set_whitespace, c1ba741d)
LLAMA_WHITESPACE = frozenset([0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x20, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B), 0x2028,
                              0x2029, 0x202F, 0x205F, 0x3000])


def llama_split(text: str) -> list[str]:
    """unicode_regex_split_custom_qwen35 (llama.cpp c1ba741d, src/unicode.cpp) transcribed step by step, the flags
    from the module's table: the pieces of one raw run.  Only ASCII capitals lower to the contraction letters in
    llama.cpp's lowercase map (unicode_tolower)."""
    cps = [ord(c) for c in text]
    n = len(cps)

    def flags(i):       # (letter, mark, number, whitespace); nothing past the end
        if i >= n:
            return False, False, False, False
        cls = Q.class_of(cps[i])
        return cls == 1, cls == 2, cls == 3, cps[i] in LLAMA_WHITESPACE

    def lower(i):
        return chr(cps[i] + 32 if 0x41 <= cps[i] <= 0x5A else cps[i])

    pieces, last, pos = [], 0, 0
    while pos < n:
        c = cps[pos]
        letter, mark, number, _ = flags(pos)
        if c == 0x27 and pos + 1 < n and lower(pos + 1) in "stmd":
            end = pos + 2
        elif c == 0x27 and pos + 2 < n and lower(pos + 1) + lower(pos + 2) in ("re", "ve", "ll"):
            end = pos + 3
        elif c not in (0x0A, 0x0D) and not number and (letter or mark or any(flags(pos + 1)[:2])):
            end = pos + 1
            while any(flags(end)[:2]):
                end += 1
        elif number:
            end = pos + 1
        elif not any(flags(pos + 1) if c == 0x20 else flags(pos)):
            end = pos + (c == 0x20)
            while end < n and not any(flags(end)):
                end += 1
            while end < n and cps[end] in (0x0A, 0x0D):
                end += 1
        else:
            spaces, after_newline = 0, 0
            while flags(pos + spaces)[3]:
                if cps[pos + spaces] in (0x0A, 0x0D):
                    after_newline = pos + spaces + 1
                spaces += 1
            if after_newline:
                end = after_newline
            elif spaces > 1 and pos + spaces < n:
                end = pos + spaces - 1
            else:
                end = pos + max(spaces, 1)
        if end > last:
            pieces.append(text[last:end])
            last = end
        pos = end
    return pieces


class UnicodeTests(unittest.TestCase):

    def test_split_covers_text(self):
        rng = random.Random(9)
        for _ in range(500):
            text = "".join(chr(rng.choice([rng.randrange(0x20, 0x80), rng.randrange(0x80, 0x3000),
                                           rng.randrange(0x3000, 0x30000), 0x0A, 0x0D, 0x09]))
                           for _ in range(rng.randint(1, 30)))
            self.assertEqual(text, "".join(Q._split(text)))

    def test_split_is_llama_cpp_split(self):
        """The re split against llama.cpp's own loop, transcribed: the goldens' texts and random text over the whole
        code space (above U+FFFF, unassigned, surrogates, the whitespace and contraction corners)."""
        texts = list(load_goldens()["texts"])
        rng = random.Random(15)
        corners = [0x09, 0x0A, 0x0D, 0x20, 0x20, 0x27, 0x27, 0x85, 0xA0, 0x3000, 0x2028, 0x200A, 0x1680, 0x73, 0x53,
                   0x74, 0x6C, 0x4C, 0x72, 0x65, 0x76, 0x6D, 0x64, 0x31, 0x0300, 0x0660, 0xD800, 0xFFFD, 0x1F600]
        for _ in range(3000):
            texts.append("".join(chr(rng.choice([rng.randrange(0x20, 0x80), rng.randrange(0x80, 0x800),
                                                 rng.randrange(0x800, 0x10000), rng.randrange(0x10000, 0x110000),
                                                 rng.randrange(0x10000, 0x20000), rng.choice(corners)]))
                                 for _ in range(rng.randint(1, 32))))
        for text in texts:
            self.assertEqual(llama_split(text), Q._split(text), ascii(text))

    def test_classes_are_the_table(self):
        """Each re class holds exactly the table's code points of its classes below U+10000 (every one tried)."""
        runs = Q.lmn_runs()
        every = "".join(map(chr, range(0x10000)))
        for classes in ((1,), (2,), (3,), (1, 2), (1, 3), (1, 2, 3)):
            want = {chr(cp) for a, b, cls in runs if cls in classes for cp in range(a, min(b, 0x10000))}
            self.assertEqual(want, set(re.findall("[" + Q._bmp_ranges(classes) + "]", every)), classes)

    def test_stand_ins_above_the_bmp(self):
        """A character above U+FFFF meets the split as a stand-in of its own class: every run there, both ends."""
        rng = random.Random(4)
        for a, b, cls in Q.lmn_runs():
            if b <= 0x10000:
                continue
            a = max(a, 0x10000)
            for cp in {a, b - 1, rng.randrange(a, b)}:
                stand_in = Q._ABOVE_BMP.sub(Q._stand_ins, chr(cp))
                self.assertEqual((1, cls), (len(stand_in), Q.class_of(ord(stand_in))), hex(cp))
        text = "a\U00010400\U0001d7ce \U0001f600x\U000e0100"   # letter, number, emoji, variation selector (a mark)
        self.assertEqual(["a\U00010400", "\U0001d7ce", " \U0001f600", "x\U000e0100"], Q._split(text))

    def test_standard_library_only(self):
        """The module imports nothing outside the standard library (its classes come from its own table)."""
        tree = ast.parse((ROOT / "serve" / "qwen4_tokenizer.py").read_text(encoding="utf-8"))
        names = {a.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for a in node.names}
        names |= {node.module.split(".")[0] for node in ast.walk(tree)
                  if isinstance(node, ast.ImportFrom) and node.module and not node.level}
        self.assertEqual(set(), names - set(sys.stdlib_module_names))

    @unittest.skipUnless(unicodedata.unidata_version == "15.1.0", "needs Python's Unicode 15.1 tables (3.13)")
    def test_table_is_unicode_15_1(self):
        cls_of = {"L": 1, "M": 2, "N": 3}
        for a, b, cls in Q.lmn_runs():
            for cp in (a, b - 1, (a + b) // 2):
                self.assertEqual(cls, cls_of.get(unicodedata.category(chr(cp))[0], 0), hex(cp))


REAL_GOLDENS = ROOT / "tests" / "qwen4moe" / "real_oracle" / "tokenize.json"
REAL_GGUF = os.environ.get("MAYA_QWEN4_GGUF", "")


@unittest.skipUnless(REAL_GGUF, "set MAYA_QWEN4_GGUF to the first part of a Qwen4-35B-A3B GGUF (its header suffices)")
class RealVocabularyTests(unittest.TestCase):
    """The real 248,320-token vocabulary against llama.cpp's own answers for it (tests/qwen4moe/real_oracle/
    tokenize.json, written by q4_oracle --tokenize at c1ba741d): every case's ids, pieces and both detokenizations,
    the special ids, the end-of-generation set and every non-normal token's attribute."""

    @classmethod
    def setUpClass(cls):
        with open(REAL_GOLDENS, encoding="utf-8") as f:
            cls.g = json.load(f)
        cls.tok = Q.Qwen4Tokenizer.from_gguf(REAL_GGUF)

    def test_vocabulary_facts(self):
        g, tok = self.g, self.tok
        self.assertEqual(g["n_vocab"], tok.n_vocab)
        self.assertEqual((g["bos"], g["eos"], g["eot"], g["pad"]), (tok.bos_id, tok.eos_id, tok.eot_id, tok.pad_id))
        self.assertEqual((g["add_bos"], g["add_eos"]), (tok.add_bos, tok.add_eos))
        self.assertEqual(g["eog_ids"], tok.eog_ids)
        want = {s["id"]: s["attr"] for s in g["special_tokens"]}
        got = {i: a for i, a in enumerate(tok._attrs) if a != Q.ATTR_NORMAL}
        self.assertEqual(want, got)

    def test_cases(self):
        tok, bad = self.tok, []
        for c in self.g["cases"]:
            ids = tok.encode(c["text"], parse_special=c["parse_special"], add_special=c["add_special"])
            got = (ids, [tok.token_bytes(i).hex() for i in ids], tok.detokenize(c["ids"], False, True).hex(),
                   tok.detokenize(c["ids"], False, False).hex())
            if got != (c["ids"], c["pieces_hex"], c["detok_hex"], c["detok_no_special_hex"]):
                bad.append((c["text"][:60], c["add_special"], c["parse_special"]))
        self.assertEqual([], bad)
        self.assertGreaterEqual(len(self.g["cases"]), 100)


if __name__ == "__main__":
    unittest.main()
