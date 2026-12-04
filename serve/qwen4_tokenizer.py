# Project Maya - qwen4moe
# Specification: llama.cpp PR #33626 (commit c1ba741d), MIT: src/llama-vocab.cpp, src/unicode.cpp, src/unicode-data.cpp
r"""The Qwen4 / Qwen3.5 tokenizer: byte-level BPE with the pre-tokenizers "qwen4" and "qwen35".

Text -> ids and ids -> text exactly as llama.cpp's `llama_tokenize` / `llama_token_to_piece` / `llama_detokenize`
do it at commit c1ba741d for a vocabulary whose `tokenizer.ggml.pre` is "qwen4" or "qwen35".  New code, written
from that specification (see docs/QWEN4MOE_PLAN.md section 4); checked against `llama-tokenize` by
serve/test_qwen4_tokenizer.py (goldens: tools/qwen4/make_tokenize_goldens.py).

encode(text):
  1. Special tokens.  The vocabulary's control, user-defined and unknown tokens, longest (in bytes) first, each
     split every remaining run of raw text at all its non-overlapping occurrences.  Control and unknown tokens take
     part only with parse_special; user-defined ones always.  A vocabulary whose special texts cannot overlap is
     scanned with one regex (`_special_re`, the same result); otherwise the exact partition runs.
  2. The pre-tokenizer on each raw run: llama.cpp's qwen35 split (src/unicode.cpp), i.e. the regex
         (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}
         | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
     with llama.cpp's own character classes, written out for the standard library's `re`: \p{L} / \p{M} / \p{N}
     are the ranges of its Unicode 15.1 letter / mark / number tables (embedded here; a character above U+FFFF is
     matched through a stand-in of its class) and \s its 25 whitespace code points.
  3. The GPT-2 byte-level map: each UTF-8 byte of a piece becomes one character.
  4. "qwen4" only (ignore_merges): a piece that is a token of the vocabulary is that token, whole.
  5. BPE: merge the adjacent pair of lowest merge rank, the leftmost of equals, until no pair has a rank.  A result
     that is not a token falls back to the tokens of its single UTF-8 bytes (bytes without one are dropped).
  No normalization (llama.cpp applies NFC to a BPE vocabulary only for the RAON pre-tokenizer, though the
  converter writes tokenizer.ggml.normalizer.nfc).  A vocabulary whose tokenizer.ggml.metaspace.prepend_scheme is
  "first" gets U+2581 before its first raw run, as llama.cpp does ("always" is refused; no Qwen vocabulary has
  either).

decode / token_bytes: llama_token_to_piece - control, unknown and user-defined tokens are their text (control and
unknown ones only when special tokens are rendered), normal tokens map back through the byte-level map, unused and
undefined tokens are empty.  detokenize / decode: llama_detokenize - the pieces joined, the first one's leading
space dropped for add_space_prefix / prepend scheme "first", and, where tokenizer.ggml.clean_spaces is set (the
pre-tokenizers' default is off, and Qwen's converted vocabularies say false), llama.cpp's three in-place clean-up
passes.  IncrementalDecoder streams decode's text (all of it but the clean-up, which needs the whole text) and holds
an incomplete UTF-8 sequence back.

Load-time facts as llama_vocab::impl::load sets them: token attributes from tokenizer.ggml.token_type, then the
overrides by token text (end-of-turn, fim and end-of-generation tokens made control, control tokens named "unused"
made unused, gpt-oss's always-rendered tokens made user-defined, <|end|> and </s> made ordinary where their models
need it), the end-of-generation set, the special ids.  Where a vocabulary holds several end-of-turn (or fim)
candidates, llama.cpp takes the first its hash map yields (an order that depends on the C++ library); here the
first in llama.cpp's list of them, so <|im_end|> before <|endoftext|>: the same as llama.cpp built with libstdc++
on the Qwen vocabularies checked (the tiny Qwen4 one, Qwen4-35B-A3B's, the 151,936-token Qwen2 one).  Both end
generation either way, so only eot_id could differ.  llama.cpp's renames by name for other families (the jina /
mmbert / phi-3 / modern-bert strip flags) never apply to these pre-tokenizers.

Sources of a vocabulary: a GGUF file (from_gguf), a Hugging Face tokenizer directory with tokenizer.json at its
root or in tokenizer-compat/ (from_hf_dir, as the qwen4exp converter and gguf-py's SpecialVocab read it), or a Maya
pack's tokenizer/ directory (from_pack_dir; write_pack_dir writes one).  load_tokenizer(path) returns the tokenizer
of a "qwen4" source and None for any other, so a caller keeps its existing loader for the other families."""
from __future__ import annotations

import base64
import bisect
import codecs
import heapq
import json
import mmap
import os
import re
import struct
import zlib
from pathlib import Path

__all__ = ["Qwen4Tokenizer", "IncrementalDecoder", "load_tokenizer", "read_gguf_metadata", "write_pack_dir",
           "tokenizer_pre", "PRE_TYPES"]

PRE_TYPES = ("qwen4", "qwen35")

# token types (tokenizer.ggml.token_type) and llama.cpp's token attributes (llama_token_attr bits)
TYPE_UNDEFINED, TYPE_NORMAL, TYPE_UNKNOWN, TYPE_CONTROL, TYPE_USER_DEFINED, TYPE_UNUSED, TYPE_BYTE = range(7)
ATTR_UNDEFINED, ATTR_UNKNOWN, ATTR_UNUSED, ATTR_NORMAL = 0, 1, 2, 4
ATTR_CONTROL, ATTR_USER_DEFINED, ATTR_BYTE = 8, 16, 32
_ATTR_OF_TYPE = {TYPE_UNKNOWN: ATTR_UNKNOWN, TYPE_UNUSED: ATTR_UNUSED, TYPE_NORMAL: ATTR_NORMAL,
                 TYPE_CONTROL: ATTR_CONTROL, TYPE_USER_DEFINED: ATTR_USER_DEFINED, TYPE_BYTE: ATTR_BYTE}
_ATTR_SPECIAL = ATTR_UNKNOWN | ATTR_CONTROL                       # hidden unless special tokens are rendered
_ATTR_PARTITION = ATTR_CONTROL | ATTR_USER_DEFINED | ATTR_UNKNOWN  # split out of the text before the BPE

# GGUF keys of the special token ids, in the order llama.cpp reads them (the deprecated fim keys last: they win)
_ID_KEYS = (("bos", "tokenizer.ggml.bos_token_id"), ("eos", "tokenizer.ggml.eos_token_id"),
            ("eot", "tokenizer.ggml.eot_token_id"), ("eom", "tokenizer.ggml.eom_token_id"),
            ("unk", "tokenizer.ggml.unknown_token_id"), ("sep", "tokenizer.ggml.seperator_token_id"),
            ("pad", "tokenizer.ggml.padding_token_id"), ("mask", "tokenizer.ggml.mask_token_id"),
            ("fim_pre", "tokenizer.ggml.fim_pre_token_id"), ("fim_suf", "tokenizer.ggml.fim_suf_token_id"),
            ("fim_mid", "tokenizer.ggml.fim_mid_token_id"), ("fim_pad", "tokenizer.ggml.fim_pad_token_id"),
            ("fim_rep", "tokenizer.ggml.fim_rep_token_id"), ("fim_sep", "tokenizer.ggml.fim_sep_token_id"),
            ("fim_pre", "tokenizer.ggml.prefix_token_id"), ("fim_suf", "tokenizer.ggml.suffix_token_id"),
            ("fim_mid", "tokenizer.ggml.middle_token_id"))
# gguf-py SpecialVocab: the special token types it looks for, and the GGUF keys add_to_gguf writes for them (the
# GGUF writer has no handler for cls, so the converter drops it; eot / eom appear when a TemplateProcessing
# post-processor ends with another token than eos)
_HF_SPECIAL_TYPES = ("bos", "eos", "unk", "sep", "pad", "cls", "mask")
_HF_ID_KEYS = {"bos": "tokenizer.ggml.bos_token_id", "eos": "tokenizer.ggml.eos_token_id",
               "unk": "tokenizer.ggml.unknown_token_id", "sep": "tokenizer.ggml.seperator_token_id",
               "pad": "tokenizer.ggml.padding_token_id", "mask": "tokenizer.ggml.mask_token_id",
               "eot": "tokenizer.ggml.eot_token_id", "eom": "tokenizer.ggml.eom_token_id"}
_HF_ADD_KEYS = {"bos": "tokenizer.ggml.add_bos_token", "eos": "tokenizer.ggml.add_eos_token",
                "sep": "tokenizer.ggml.add_sep_token"}
_PREPEND_KEY = "tokenizer.ggml.metaspace.prepend_scheme"
_CLEAN_KEY = "tokenizer.ggml.clean_spaces"

# llama.cpp's load-time detection of special tokens by their text (llama_vocab::impl::load)
_EOT_TEXTS = ("<|eot_id|>", "<|im_end|>", "<|end|>", "<end_of_turn>", "<|endoftext|>", "<|end_of_text|>", "<EOT>",
              "_<EOT>", "[EOT]", "<｜end▁of▁sentence｜>", "<end_of_utterance>")
_EOM_TEXTS = ("<|eom_id|>",)
_FIM_TEXTS = (
    ("fim_pre", ("<|fim_prefix|>", "<fim-prefix>", "<fim_prefix>", "<｜fim▁begin｜>", "<PRE>",
                 "▁<PRE>", "<|code_prefix|>", "<|prefix|>", "<|plamo:fim_prefix|>")),
    ("fim_suf", ("<|fim_suffix|>", "<fim-suffix>", "<fim_suffix>", "<｜fim▁hole｜>", "<SUF>",
                 "▁<SUF>", "<|code_suffix|>", "<|suffix|>", "<|plamo:fim_suffix|>")),
    ("fim_mid", ("<|fim_middle|>", "<fim-middle>", "<fim_middle>", "<｜fim▁end｜>", "<MID>",
                 "▁<MID>", "<|code_middle|>", "<|middle|>", "<|plamo:fim_middle|>")),
    ("fim_pad", ("<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]")),
    ("fim_rep", ("<|fim_repo|>", "<|repo_name|>", "<fim-repo>", "<REPO>", "<reponame>")),
    ("fim_sep", ("<|file_sep|>", "<|plamo:file_separator|>")),
)
_EOG_TEXTS = frozenset((
    "<|eot_id|>", "<|eot|>", "<|im_end|>", "<|end|>", "<|return|>", "<|call|>", "<|flush|>", "<|calls|>",
    "<end_of_turn>", "<|endoftext|>", "</s>", "<|eom_id|>", "<EOT>", "_<EOT>", "[EOT]", "[EOS]", "<|end_of_text|>",
    "<end_of_utterance>", "<eos>", "<turn|>", "<|tool_response>", "<｜end▁of▁sentence｜>", "[e~[",
    "<|ifm|im_end|>"))   # (<|user|> and <|observation|> only for the FLINT pre-tokenizer)
_ALWAYS_RENDERED = ("<|channel|>", "<|message|>", "<|start|>", "<|constrain|>")   # forced user-defined

# ---------------------------------------------------------------------------------------------------------------
# characters

# GPT-2 byte-level map: printable Latin-1 bytes stand for themselves, the other 68 become U+0100.. in byte order
_KEEP = set(range(0x21, 0x7F)) | set(range(0xA1, 0xAD)) | set(range(0xAE, 0x100))
_B2U = {}
for _b in range(256):
    _B2U[_b] = chr(_b) if _b in _KEEP else chr(0x100 + sum(1 for _x in range(_b) if _x not in _KEEP))
_TO_BYTE_LEVEL = str.maketrans({chr(_b): _u for _b, _u in _B2U.items()})       # latin-1 text -> byte-level text
_FROM_BYTE_LEVEL = str.maketrans({_u: chr(_b) for _b, _u in _B2U.items()})     # byte-level text -> latin-1 text
_U2B = {ord(_u): _b for _b, _u in _B2U.items()}                                 # code point -> byte
_BYTE_LEVEL_CHARS = frozenset(_B2U.values())
del _b

# llama.cpp's whitespace (unicode_set_whitespace): the 25 White_Space code points
_WS = "\t\n\x0b\x0c\r \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000"

# llama.cpp's letter / mark / number classes (src/unicode-data.cpp at c1ba741d, Unicode 15.1): zlib + base85 of
# varints, one per run of code points: (run length << 2) | class, class 0 = none of them, 1 = L, 2 = M, 3 = N
_LMN_TABLE = (
    "c-mD}Z%AC(73bVJ_j=#+&C7kyH{%<f8Q+YfadM3rt!7;@MpF}FsO+w?yS2@<NvRZJ(-K(Q$YSfH$zmXZ*d|nqLKh+=kbwwm)3lY<"
    "W%FU%P20c<3cCw|NJ(jFp<mW-J#WmmUGB_%@4kEP`SZKKbIv;G<b*%*d*I1x<W?2OeOSb4yko2O?pTr|AACO&Lqj^qeU4G&_zFH^"
    "SVl}Qa9jY%{bdM#4Jgp0A%b(td9%$c!)sa@;#vfGTGkmRx`vKQ-p|F<_vH?2<K6l)G#iRbA;(<a%xxY&Ic}?i-dRlKvUlJ+_%>{V"
    "%}?=k-jo^#Y|KbQj$w-2bfh4)rnGq=lz~waFl4>tD5Q-EwI^nTLkf&560}5;B1md8Dq3x9qCoaUVx%dHHrkT+8l)!2>+pY;_Vz25"
    "lJ;{$$m?4K$AlF{$1(^H!!oR>)vn@}jV{3<x?kvwXUIYk2g1{&&rO<0(aX?6(14sQRQB_G`u8M!ayQg(h=LnBxD4jr7Wbl}flR-I"
    "30e+WXUTsqQ<hM5gnHK3((K#-VWhoO7WE>8PQ~yn&3R!oa~Y$zG-~P006%T|qjZRdGBY>_Y6Q(#8~zM(;whA2glj+HIySeBbkyzY"
    ";6l4{0g!uKmH}5ybR=B>&C5X3W%%#<2=0W7YfRd?QEQ-oo5_T=QX`M!gjZ(PzD#n+%?;bFLuR3if-?(`;UZXEaUr#@2W=GE-(ks^"
    "c?AUb7Ff$PcBqaPJtbqUE1)L)LpPupSDSDEe<(>-ck<xJA3%H!PGl@S*j%uu4jXy}dJ1ze5@;)`=Rh_k%OIouHooSFgfMLGmBdB1"
    "EoFj&qA5eJhhti9LWNjSOcA*fs>`Fdk0MoE)_Vj=*GKR+43e`lPeL(&@05cFrQ^jE$3KHnyA}U8{DysVtLCkHjW?@&$2M|RUqJT+"
    "lDt<Gb1D4txCoSZAKOONclXy374{j5U^8VDpD}bOhj5o!H7zArhk+T;7aH*>Jr?2Uj9K~<%&^sW`BnA+<f^m=wDIy9xOf1k%>|~-"
    "8_*<|BC^E13LDN0h^TM`0Vu5cmd8*qKZH{)+CP=Bh`>Uh&&uNA!ldP{K~FaY920pRBL?>5q9Q}2^otg^Kct(n4KrqP!OukH!MKc?"
    "EeV1#Q3;IPebIju$zmu!_bDqB)kC;G%N|tAJCS)v6=EJ2dF;ZFk707IL@q(O`ecd8ZTJ<mt7HAgW>^fD@N1Qt)Vjm0igp>j3hg+7"
    "!*u3|d~p{35h>h<!e3#q`h$p=#YyWS^ok#-64c~gsmfG&3lR6FB#}FVwYOmxLw`Wg?;Qvz_Jeq&lH1RpSJ|gVZmcD9CV_VVn{KcK"
    "6_OR8yymhf8;i1GI@rGsWZkPBt5*~A><Or9<E!#_K#6R6u0wpDl(rK4Pfu3k<h~im;CWNk_HRSWm~0&O8i!6dtg~hI2|R+%N06+a"
    "12@p~#!o_nre)k^_N3;)SX<2-L+)*Owc+Jr&fbK+*0+RV@|?R0ZAsBNp47fQ2R*12H+gUkgycDU19}|gqN$0IYP59-$2)vsh|i&t"
    "mK0$=xdt7c_TB%lYH03NwXj@yF;k|k_+8wDQ;w&Vh+f!$5uy#b$k!k(n@>CDENs9Di?`}|suG8(kZ!>_*{8muQcw8`^xcS**h_^B"
    "mADM4KU+r}aET>mLC>>{Tp}fD@=v_M54;0u?gk>@Z4cm>#ZNA?McITmA&Xhw`y;xxZ(z?Y7CN~AbynC^(p&^omFP<e;<S#3){S8|"
    "M?CDpD?q+?>Mh25U%v~_lJk-GB7<|{-pJ)h??$FyB>HYoFS$>zu^lHljoM#hG)>8P>jtEAPC;V>zUmFH$4czmw<2Yx1pf?@Zr2PW"
    "07R?V{p39ewwrH5)8a3fQvvUq(aYbYYToSxE7tXs<%rj1H6`<wdFkiyTae%SoH{{Wkd^5R?qAUUdt|gQdN1<5Mcib##Hb@t8=!95"
    "PS=yd%arE?Sqjh7T~S_GDST|oaU7=>{N;Z}{t;%>XQ2K7f#?=rk7M6@cG^#TEYf&FrbAr3UAP2dJ+cZ`IwgrEm&_?KxB{-;vd_DE"
    "zBWZhD24E*ko(iOV2-7^(x3SM1Zw&<_t<^FqqD-nb0owm2l6D&!?v&X>Rt5t_b*1c3L$YSa(O&XMKgxSue&c?eO=E7rTgX#JS%~}"
    "E98}Tq5I)8=zUN#JG`rA50!rjUg@W>{<ku`U$y?PL;nFun`sR")


def lmn_runs() -> list[tuple[int, int, int]]:
    """llama.cpp's classes as runs (first code point, end, class): class 0 none, 1 letter, 2 mark, 3 number."""
    raw = zlib.decompress(base64.b85decode(_LMN_TABLE))
    runs, v, shift, pos = [], 0, 0, 0
    for b in raw:
        v |= (b & 0x7F) << shift
        if b & 0x80:
            shift += 7
            continue
        n, cls = v >> 2, v & 3
        runs.append((pos, pos + n, cls))
        pos, v, shift = pos + n, 0, 0
    if pos != 0x110000:
        raise AssertionError("the letter/mark/number table does not cover the code space")
    return runs


# The split's classes, for the standard library's re.  re tests a character against the part of a class below U+10000
# in one step, but against each range above it in turn, for every character the class does not hold; so the classes
# keep the BMP ranges only, and a character above U+FFFF meets the split as a BMP stand-in of its class (_split).
_RUNS = lmn_runs()
_RUN_STARTS = [a for a, _, _ in _RUNS]
_STAND_INS = ("\uffff", "\u4e00", "\u0300", "\u0660")    # by class: none (a noncharacter), letter, mark, number


def class_of(cp: int) -> int:
    """llama.cpp's class of a code point: 0 none, 1 letter, 2 mark, 3 number."""
    return _RUNS[bisect.bisect_right(_RUN_STARTS, cp) - 1][2]


if [class_of(ord(c)) for c in _STAND_INS] != [0, 1, 2, 3]:
    raise AssertionError("a stand-in is not of its class")


def _bmp_ranges(classes) -> str:
    """The body of an re character class: the code points below U+10000 whose class is one of `classes`, as
    \\uXXXX ranges."""
    spans: list[list[int]] = []
    for a, b, cls in _RUNS:
        if a >= 0x10000:
            break
        if cls in classes:
            if spans and spans[-1][1] == a:
                spans[-1][1] = min(b, 0x10000)
            else:
                spans.append([a, min(b, 0x10000)])
    return "".join(f"\\u{a:04x}" if b - a == 1 else f"\\u{a:04x}-\\u{b - 1:04x}" for a, b in spans)


def _split_re():
    """unicode_regex_split_custom_qwen35, alternative by alternative (\\p{L} etc.: llama.cpp's classes, BMP part)."""
    letter_number, letter_mark, number, any_class = (_bmp_ranges(c) for c in ((1, 3), (1, 2), (3,), (1, 2, 3)))
    return re.compile(
        r"'(?:[sStTmMdD]|[rR][eE]|[vV][eE]|[lL][lL])"
        r"|[^\r\n" + letter_number + "]?[" + letter_mark + "]+"
        r"|[" + number + "]"
        r"| ?[^" + _WS + any_class + r"]+[\r\n]*"
        r"|[" + _WS + r"]*[\r\n]+"
        r"|[" + _WS + r"]+(?![^" + _WS + r"])"
        r"|[" + _WS + r"]+")


_SPLIT_RE = _split_re()
_ABOVE_BMP = re.compile("[\U00010000-\U0010ffff]+")


def _stand_ins(m) -> str:
    """A run of characters above U+FFFF, each as the stand-in of its class (looked up each time: no per-code-point
    cache, so the process's memory does not grow with the code points its texts hold)."""
    return "".join([_STAND_INS[class_of(ord(c))] for c in m.group()])


def _split(text: str) -> list[str]:
    """The qwen35 split's pieces of raw text, in order (joined, they are the text)."""
    if text.isascii():
        return _SPLIT_RE.findall(text)
    view = _ABOVE_BMP.sub(_stand_ins, text)       # (the same object back when nothing is above U+FFFF)
    if view is text:
        return _SPLIT_RE.findall(text)
    pieces, at = [], 0
    for p in _SPLIT_RE.findall(view):             # (the view's pieces have the text's lengths and places)
        pieces.append(text[at:at + len(p)])
        at += len(p)
    return pieces


def _llama_cpts(raw: bytes) -> list[int]:
    """unicode_cpts_from_utf8: UTF-8 -> code points; a byte that starts no valid sequence -> U+FFFD (one byte
    consumed).  Surrogates pass, overlong forms do not."""
    out, i, n = [], 0, len(raw)
    while i < n:
        c = raw[i]
        if c < 0x80:
            out.append(c)
            i += 1
            continue
        if c & 0xE0 == 0xC0:
            need, low, cp = 1, 0x80, c & 0x1F
        elif c & 0xF0 == 0xE0:
            need, low, cp = 2, 0x800, c & 0x0F
        elif c & 0xF8 == 0xF0:
            need, low, cp = 3, 0x10000, c & 0x07
        else:
            need, low, cp = 0, 0, 0
        if need and i + need < n and all(raw[i + k] & 0xC0 == 0x80 for k in range(1, need + 1)):
            for k in range(1, need + 1):
                cp = (cp << 6) | (raw[i + k] & 0x3F)
            if low <= cp <= 0x10FFFF:
                out.append(cp)
                i += need + 1
                continue
        out.append(0xFFFD)
        i += 1
    return out


def _byte_level_decode(text: str) -> bytes:
    """llama_decode_text: a normal token's byte-level text -> its bytes; a character outside the map becomes
    "[UNK_BYTE_0x<its UTF-8 in hex><the whole token text>]", as llama.cpp writes it."""
    if _BYTE_LEVEL_CHARS.issuperset(text):
        return text.translate(_FROM_BYTE_LEVEL).encode("latin-1")
    raw = text.encode("utf-8", "surrogateescape")
    out = bytearray()
    for cp in _llama_cpts(raw):
        b = _U2B.get(cp)
        if b is not None:
            out.append(b)
        else:
            out += b"[UNK_BYTE_0x" + chr(cp).encode("utf-8", "surrogatepass").hex().encode() + raw + b"]"
    return bytes(out)


# ---------------------------------------------------------------------------------------------------------------
# GGUF metadata

_GGUF_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def read_gguf_metadata(path, prefixes=("tokenizer.", "general.")) -> dict:
    """A GGUF file's key/value section (v2 or v3, little-endian) -> {key: value} for the keys that start with one
    of `prefixes` (every key with prefixes=None).  Strings decode as UTF-8 with surrogateescape, so a token's
    bytes survive whatever they are."""
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        if size < 24:
            raise ValueError(f"{path}: too small for a GGUF file")
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            try:
                return _parse_gguf_kv(mm, size, prefixes)
            except (struct.error, IndexError) as e:
                raise ValueError(f"{path}: truncated or corrupt GGUF ({e})") from None


def _parse_gguf_kv(buf, size: int, prefixes) -> dict:
    if buf[:4] != b"GGUF":
        raise ValueError("not a GGUF file")
    (version,) = struct.unpack_from("<I", buf, 4)
    if version not in (2, 3):
        raise ValueError(f"GGUF version {version} (byte order?) is not supported")
    _, n_kv = struct.unpack_from("<QQ", buf, 8)
    unpack_from = struct.unpack_from

    def string(pos):
        (n,) = unpack_from("<Q", buf, pos)
        end = pos + 8 + n
        if end > size:
            raise ValueError("a string runs past the end of the file")
        return buf[pos + 8:end].decode("utf-8", "surrogateescape"), end

    def value(pos, vtype, keep):
        if vtype == 8:
            return string(pos)
        if vtype in _GGUF_SCALARS:
            fmt = "<" + _GGUF_SCALARS[vtype]
            return unpack_from(fmt, buf, pos)[0], pos + struct.calcsize(fmt)
        if vtype != 9:
            raise ValueError(f"unknown GGUF value type {vtype}")
        sub, n = unpack_from("<IQ", buf, pos)
        pos += 12
        if sub in _GGUF_SCALARS:
            width = struct.calcsize("<" + _GGUF_SCALARS[sub])
            if pos + n * width > size:
                raise ValueError("an array runs past the end of the file")
            items = list(unpack_from("<%d%s" % (n, _GGUF_SCALARS[sub]), buf, pos)) if keep else None
            return items, pos + n * width
        items = []
        for _ in range(n):
            if sub == 8 and not keep:
                (m,) = unpack_from("<Q", buf, pos)
                pos += 8 + m
                continue
            item, pos = value(pos, sub, keep)
            items.append(item)
        if pos > size:
            raise ValueError("an array runs past the end of the file")
        return (items if keep else None), pos

    out, pos = {}, 24
    for _ in range(n_kv):
        key, pos = string(pos)
        (vtype,) = unpack_from("<I", buf, pos)
        keep = prefixes is None or key.startswith(tuple(prefixes))
        val, pos = value(pos + 4, vtype, keep)
        if keep:
            out[key] = val
    return out


# ---------------------------------------------------------------------------------------------------------------

def _overlapping(texts: list[str]) -> bool:
    """True when a scan that takes the longest special token at the leftmost position could differ from
    llama.cpp's longest-first partition: some special text ends with the start of another at least as long in
    bytes (the partition's order: "bé" goes no later than "aab", and splits "aabé" its way)."""
    size = {t: len(t.encode("utf-8", "surrogateescape")) for t in texts}
    starts: dict[str, list[str]] = {}
    for t in size:
        for k in range(1, len(t) + 1):
            starts.setdefault(t[:k], []).append(t)
    for a in size:
        for k in range(1, len(a)):
            for b in starts.get(a[-k:], ()):
                if b != a and size[b] >= size[a]:
                    return True
    return False


def _scan_finder(specials):
    """The regex of Qwen4Tokenizer._encode_scan for `specials` ((text, id), longest first): their texts, escaped, as
    one alternation tried in that order.  None where that scan would not split as the partition does (a text
    overlapping another one: _overlapping) or there is nothing to find."""
    texts = [t for t, _ in specials]
    return None if not texts or _overlapping(texts) else re.compile("|".join(map(re.escape, texts)))


def _merged_spans(plain) -> list[tuple[int, int]]:
    spans = []
    for a, b in sorted((int(a), int(b)) for a, b in plain):
        if b <= a:
            continue
        if spans and a <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], b))
        else:
            spans.append((a, b))
    return spans


def _in_spans(spans, starts, i: int) -> bool:
    """Whether position i lies inside one of the merged `spans` (`starts`: their first positions)."""
    k = bisect.bisect_right(starts, i) - 1
    return k >= 0 and i < spans[k][1]


class Qwen4Tokenizer:
    """A byte-level BPE vocabulary with the "qwen4" or "qwen35" pre-tokenizer, loaded as llama.cpp loads it.

    tokens: the token texts by id (a GGUF's bytes decoded with surrogateescape); token_types: tokenizer.ggml.
    token_type (None: all normal); merges: "left right" strings in rank order; meta: the GGUF's other tokenizer
    keys (tokenizer.ggml.bos_token_id, ..., tokenizer.ggml.add_bos_token, ...).

    What the server reads: encode(text, parse_special, plain), decode, token_bytes, special_tokens {text: id},
    special_ids {GGUF key: id, as the source names them}, token_types (after llama.cpp's load-time overrides),
    _special_re / _encode_segment (PromptMemo; _special_re is None where that loop would not give encode's ids),
    aliases.  Also: eog_ids (the end-of-generation set), bos_id, eos_id, eot_id, pad_id, special_by_kind (every
    special id llama.cpp resolves: bos, eos, eot, fim_pre, ...), add_bos, add_eos, clean_spaces, chat_template."""

    CACHE_MAX = 1 << 17   # remembered pieces (pre-tokenizer output -> ids)

    def __init__(self, tokens, token_types=None, merges=(), pre: str = "qwen4", meta: dict | None = None,
                 chat_template: str | None = None, source: str = ""):
        if pre not in PRE_TYPES:
            raise ValueError(f"the {pre!r} pre-tokenizer is not this tokenizer's (it reads {', '.join(PRE_TYPES)})")
        meta = dict(meta or {})
        model = meta.get("tokenizer.ggml.model", "gpt2")
        if model != "gpt2":
            raise ValueError(f"expected a byte-level BPE vocabulary (tokenizer.ggml.model 'gpt2'), got {model!r}")
        scheme = meta.get(_PREPEND_KEY)
        if scheme not in (None, "never", "first"):
            raise ValueError(f"{_PREPEND_KEY} {scheme!r} is not supported (a Qwen vocabulary has none)")
        self.prepend_scheme = scheme
        self.pre, self.ignore_merges, self.source = pre, pre == "qwen4", source
        self.chat_template = chat_template if chat_template is not None else meta.get("tokenizer.chat_template")
        self.aliases: dict[int, str] = {}

        # tokens (an empty one is renamed, as llama.cpp does; a duplicate aborts llama.cpp's load)
        self.tokens = [t if t else f"[EMPTY_{i}]" for i, t in enumerate(tokens)]
        n = self.n_vocab = len(self.tokens)
        self.vocab = {t: i for i, t in enumerate(self.tokens)}
        if len(self.vocab) != n:
            seen, dups = set(), []
            for t in self.tokens:
                if t in seen:
                    dups.append(t)
                seen.add(t)
            raise ValueError(f"the vocabulary has duplicate tokens: {dups[:5]!r}")
        types = list(token_types) if token_types is not None else [TYPE_NORMAL] * n
        if len(types) < n:
            raise ValueError(f"{len(types)} token types for {n} tokens")
        self.file_token_types = types[:n]
        attrs = [_ATTR_OF_TYPE.get(int(t), ATTR_UNDEFINED) for t in self.file_token_types]
        if any(a & ATTR_BYTE for a in attrs):
            raise ValueError("a byte-level BPE vocabulary with BYTE tokens (llama.cpp aborts on them)")

        # merges: llama.cpp splits a line at its first space after the first byte; the first of duplicates counts.
        # Keyed by the line itself: the pairs looked up never hold a space (" " is "Ġ" after the byte map)
        self.merges = list(merges)
        ranks: dict[str, int] = {}
        for r, line in enumerate(self.merges):
            if line.find(" ", 1) > 0 and line not in ranks:
                ranks[line] = r
        self._ranks = ranks

        # special ids: defaults of a gpt2 vocabulary, then the file's keys (out of range: the default stays)
        ids = {"bos": 11, "eos": 11}
        for name in ("bos", "eos"):
            if ids[name] >= n:
                ids[name] = None
        self.special_ids = {}
        for name, key in _ID_KEYS:
            v = meta.get(key)
            if isinstance(v, bool) or not isinstance(v, int):
                continue
            self.special_ids[key] = v
            if 0 <= v < n:
                ids[name] = v
        self.add_bos = bool(meta.get("tokenizer.ggml.add_bos_token", False))
        self.add_eos = bool(meta.get("tokenizer.ggml.add_eos_token", False))
        self.add_space_prefix = bool(meta.get("tokenizer.ggml.add_space_prefix", False))
        self.clean_spaces = bool(meta.get(_CLEAN_KEY, False))    # off for qwen4 / qwen35 unless the file says on
        self.remove_first_space = scheme == "first"

        # the special tokens llama.cpp recognizes by their text (where it would take the first candidate its hash
        # map yields: the first in its list - see the module's docstring)
        def force_control(i):
            attrs[i] |= ATTR_CONTROL
        by_text = self.vocab
        for name, texts in (("eot", _EOT_TEXTS), ("eom", _EOM_TEXTS)) + _FIM_TEXTS:
            if ids.get(name) is None:
                found = next((by_text[t] for t in texts if t in by_text), None)
                if found is not None:
                    ids[name] = found
                    force_control(found)
        for i, t in enumerate(self.tokens):          # control tokens named "unused..." are unused too
            if attrs[i] & ATTR_CONTROL and "unused" in t.split("\x00", 1)[0]:
                attrs[i] |= ATTR_UNUSED
        eog = {ids[k] for k in ("fim_pad", "fim_rep", "fim_sep") if ids.get(k) is not None}
        for t in _EOG_TEXTS:
            i = by_text.get(t)
            if i is not None:
                eog.add(i)
                force_control(i)
        for t in _ALWAYS_RENDERED:
            if t in by_text:
                attrs[by_text[t]] = ATTR_USER_DEFINED
        for k in ("eos", "eot", "eom"):
            if ids.get(k) is not None:
                eog.add(ids[k])
        eog_text = {self.tokens[i]: i for i in eog if 0 <= i < n}
        has_call = "<|call|>" in eog_text or "<|calls|>" in eog_text
        if "<|end|>" in eog_text and has_call and ("<|return|>" in eog_text or "<|flush|>" in eog_text):
            eog.discard(eog_text["<|end|>"])
            attrs[eog_text["<|end|>"]] = ATTR_USER_DEFINED
        if "</s>" in eog_text and ('<rfl:parameter name="' in by_text or "<|tool_response>" in eog_text
                                   or "<|plamo:eos|>" in eog_text):
            eog.discard(eog_text["</s>"])
            attrs[eog_text["</s>"]] = ATTR_NORMAL
        self.eog_ids = sorted(eog)
        self.special_by_kind = {k: v for k, v in ids.items() if v is not None}
        self.bos_id, self.eos_id, self.eot_id = ids.get("bos"), ids.get("eos"), ids.get("eot")
        self.pad_id = ids.get("pad")
        self._attrs = attrs
        self.token_types = [TYPE_CONTROL if a & ATTR_CONTROL else TYPE_USER_DEFINED if a & ATTR_USER_DEFINED else
                            TYPE_UNKNOWN if a & ATTR_UNKNOWN else TYPE_UNUSED if a & ATTR_UNUSED else
                            TYPE_NORMAL if a & ATTR_NORMAL else TYPE_UNDEFINED for a in attrs]

        # the special tokens split out of the text (cache_special_tokens), longest in bytes first, by parse_special:
        # True all of them, False only those split out even then (the ones not hidden as special: user-defined)
        part = [i for i in range(n) if attrs[i] & _ATTR_PARTITION]
        part.sort(key=lambda i: (-len(self.tokens[i].encode("utf-8", "surrogateescape")), i))
        self._partition = {True: [(self.tokens[i], i) for i in part],
                           False: [(self.tokens[i], i) for i in part if not attrs[i] & _ATTR_SPECIAL]}
        self.special_tokens = dict(self._partition[True])
        # the one-regex scan that stands in for the partition where it splits the same (_scan_finder); none with the
        # prepend scheme "first": only the partition knows the first fragment (nor would PromptMemo's loop add U+2581)
        self._finder = {k: None if self.remove_first_space else _scan_finder(v) for k, v in self._partition.items()}
        self._special_re = self._finder[True]

        self._cache: dict[str, tuple] = {}
        self._pieces: list[bytes | None] = [None] * n

    def __len__(self) -> int:
        return self.n_vocab

    def __repr__(self) -> str:
        return (f"Qwen4Tokenizer(pre={self.pre!r}, n_vocab={self.n_vocab}, n_merges={len(self.merges)}, "
                f"specials={len(self.special_tokens)}{', ' + self.source if self.source else ''})")

    # -- loading ---------------------------------------------------------------------------------------------------
    @classmethod
    def from_gguf(cls, gguf_file) -> "Qwen4Tokenizer":
        """The vocabulary of a GGUF file (only its key/value section is read)."""
        md = read_gguf_metadata(gguf_file, ("tokenizer.",))
        missing = [k for k in ("tokenizer.ggml.model", "tokenizer.ggml.tokens", "tokenizer.ggml.merges")
                   if k not in md]
        if missing:     # (llama.cpp refuses a BPE vocabulary without merges too)
            raise ValueError(f"{gguf_file}: no tokenizer in this GGUF (missing {', '.join(missing)})")
        return cls(md["tokenizer.ggml.tokens"], md.get("tokenizer.ggml.token_type"),
                   md.get("tokenizer.ggml.merges") or (), md.get("tokenizer.ggml.pre", "default"), md,
                   source=os.fspath(gguf_file))

    @classmethod
    def from_hf_dir(cls, path, pre: str | None = None) -> "Qwen4Tokenizer":
        """A Hugging Face tokenizer directory as the qwen4exp converter turns it into a GGUF: tokenizer.json at the
        root, else in tokenizer-compat/.  The tokens and their types as the converter's get_vocab_base builds them
        (vocab_size from the root's config.json, its text_config first), the rest as gguf-py's SpecialVocab reads
        the tokenizer's directory (_hf_special_vocab); pre "qwen4" when the model has ignore_merges, else "qwen35".
        The family is told by the pre-tokenizer's Split pattern (Qwen3.5's; the converter hashes a test text
        instead): pass `pre` to read a directory whose pattern is spelled otherwise."""
        root = Path(path)
        tdir = _hf_tokenizer_dir(root)
        if tdir is None:
            raise FileNotFoundError(f"{root}: no tokenizer.json (nor tokenizer-compat/tokenizer.json)")
        return cls._from_hf(root, tdir, _read_json(tdir / "tokenizer.json"), pre)

    @classmethod
    def _from_hf(cls, root: Path, tdir: Path, tj, pre: str | None) -> "Qwen4Tokenizer":
        model = tj.get("model") if isinstance(tj, dict) else None
        if not isinstance(model, dict) or model.get("type") != "BPE":
            raise ValueError(f"{tdir / 'tokenizer.json'}: not a BPE tokenizer")
        if pre is None:
            pre = _hf_pre(tj)
            if pre is None:
                raise ValueError(f"{tdir / 'tokenizer.json'}: its pre-tokenizer is not the Qwen3.5 split")
        added = [a for a in (tj.get("added_tokens") or []) if isinstance(a, dict) and "id" in a]
        vocab = dict(model.get("vocab") or {})
        for a in added:
            vocab[a["content"]] = a["id"]
        reverse = {i: t for t, i in vocab.items()}
        hp = _read_json(root / "config.json") if (root / "config.json").is_file() else {}
        if isinstance(hp.get("text_config"), dict):
            hp = {**hp, **hp["text_config"]}
        n = int(hp.get("vocab_size") or (max(reverse) + 1 if reverse else 0))
        if reverse and max(reverse) >= n:
            raise ValueError(f"{root}: token id {max(reverse)} is outside vocab_size {n}")
        added_by_id = {a["id"]: a for a in added}
        added_text = {a["content"] for a in added}
        tokens, types = [], []
        for i in range(n):
            t = reverse.get(i)
            if t is None:
                tokens.append(f"[PAD{i}]")
                types.append(TYPE_UNUSED)
            elif t in added_text and i in added_by_id:
                # (the converter also re-encodes a not-normalized added token through the HF tokenizer and keeps what
                # decodes back: the same text for every added token of a Qwen tokenizer)
                if added_by_id[i].get("special") or _looks_special(t):
                    types.append(TYPE_CONTROL)
                else:
                    t = t.replace("\u2581", " ")
                    types.append(TYPE_USER_DEFINED)
                tokens.append(t)
            else:
                tokens.append(t)
                types.append(TYPE_NORMAL)
        meta, template = _hf_special_vocab(tdir, tj)
        meta["tokenizer.ggml.model"] = "gpt2"
        return cls(tokens, types, meta.pop("merges"), pre, meta, template, source=os.fspath(root))

    @classmethod
    def from_pack_dir(cls, folder) -> "Qwen4Tokenizer":
        """A Maya pack's tokenizer/ directory: vocab.json {text: id}, merges.txt, token_type.json and tokenizer.json
        (the pack's facts: pre, special_ids by GGUF key, add_bos_token, add_eos_token, clean_spaces, ...);
        chat_template.jinja if there.  write_pack_dir writes one."""
        where = Path(folder)

        def optional(name, read, absent):           # a file the pack may leave out
            return read(where / name) if (where / name).is_file() else absent

        def text(p):
            return p.read_text(encoding="utf-8")

        text_to_id = _read_json(where / "vocab.json")
        numbers = list(text_to_id.values())
        if any(type(i) is not int for i in numbers) or sorted(numbers) != list(range(len(numbers))):
            raise ValueError(f"{where / 'vocab.json'}: ids are not 0..{len(numbers) - 1}")
        facts = optional("tokenizer.json", _read_json, {})
        keys = {k: v for k, v in (facts.get("special_ids") or {}).items() if k.startswith("tokenizer.")}
        keys.update({"tokenizer.ggml.add_bos_token": bool(facts.get("add_bos_token", False)),
                     "tokenizer.ggml.add_eos_token": bool(facts.get("add_eos_token", False))})
        keys.update((key, facts[name]) for key, name in _PACK_KEYS if facts.get(name) is not None)
        merges = [m for m in optional("merges.txt", text, "").split("\n") if m]
        return cls(sorted(text_to_id, key=text_to_id.__getitem__), optional("token_type.json", _read_json, None),
                   merges, facts.get("pre", "qwen35"), keys, optional("chat_template.jinja", text, None),
                   source=os.fspath(where))

    # -- encoding --------------------------------------------------------------------------------------------------
    def encode(self, text: str, parse_special: bool = False, plain=(), add_special: bool = False) -> list[int]:
        """llama_tokenize(text, add_special, parse_special).  `plain`: (start, end) character spans of `text` in
        which no special token starts (text a user typed: it stays text even where it spells one).  add_special:
        the vocabulary's BOS / EOS where tokenizer.ggml.add_bos_token / add_eos_token ask for them."""
        out = []
        if add_special and self.add_bos:
            if self.bos_id is None:
                raise ValueError("add_bos_token is set but the vocabulary has no BOS token")
            out.append(self.bos_id)
        if text:
            out += self._encode_text(text, parse_special, plain, exact=False)
        if add_special and self.add_eos:
            if self.eos_id is None:
                raise ValueError("add_eos_token is set but the vocabulary has no EOS token")
            out.append(self.eos_id)
        return out

    def _encode_text(self, text, parse_special, plain, exact):
        specials = self._partition[bool(parse_special)]
        if self.remove_first_space:     # (no Qwen vocabulary: the exact partition, which knows the first fragment)
            return self._encode_partition(text, specials, plain, "\u2581")
        if not specials:
            return self._encode_segment(text)
        finder = self._finder[bool(parse_special)]
        if finder is not None and not exact:
            return self._encode_scan(text, finder, plain)
        return self._encode_partition(text, specials, plain)

    def _encode_scan(self, text: str, finder, plain=()) -> list[int]:
        """The partition by one regex over the special texts (_scan_finder, offered where it splits as the
        partition does): the specials `finder` meets from left to right, except one that starts inside a `plain`
        span, which stays text while the search resumes after it (PromptMemo reads a prompt the same way)."""
        spans = _merged_spans(plain)
        starts = [a for a, _ in spans]
        frags, done = [], 0
        for m in finder.finditer(text):
            if not _in_spans(spans, starts, m.start()):
                frags += ((done, m.start()), self.special_tokens[m.group()])
                done = m.end()
        frags.append((done, len(text)))
        return self._encode_frags(text, frags)

    def _encode_partition(self, text: str, specials, plain=(), lead: str = "") -> list[int]:
        """tokenizer_st_partition: each special token, longest first, splits every raw run at all its
        non-overlapping occurrences (an occurrence starting inside a `plain` span stays text).  `lead` (prepend
        scheme "first"): put before the first fragment when that is raw text that does not start with it."""
        spans = _merged_spans(plain)
        starts = [a for a, _ in spans]
        frags: list = [(0, len(text))]
        for s, tid in specials:
            if s not in text:
                continue
            new = []
            for f in frags:
                if type(f) is int:
                    new.append(f)
                    continue
                a, b = f
                i = text.find(s, a, b)
                while i >= 0:
                    if not _in_spans(spans, starts, i):
                        if i > a:
                            new.append((a, i))
                        new.append(tid)
                        a = i + len(s)
                    i = text.find(s, i + len(s), b)
                if a < b:
                    new.append((a, b))
            frags = new
        return self._encode_frags(text, frags, lead)

    def _encode_frags(self, text: str, frags, lead: str = "") -> list[int]:
        """A partition's fragments -> ids: an int is a special token's id, (a, b) the raw text text[a:b] (empty ones
        add nothing; `lead`: see _encode_partition)."""
        out = []
        for f in frags:
            if type(f) is int:
                out.append(f)
            elif f[0] < f[1]:
                raw = text[f[0]:f[1]]
                if lead and f[0] == 0 and not raw.startswith(lead):
                    raw = lead + raw
                out += self._encode_segment(raw)
        return out

    def _encode_segment(self, fragment: str) -> list[int]:
        """Raw text (no special tokens) -> ids: the qwen35 split, then each piece through the byte map and the BPE
        (remembered: a piece always encodes the same)."""
        if not fragment:
            return []
        cache = self._cache
        get = cache.get
        out = []
        for p in _split(fragment):
            ids = get(p)
            if ids is None:
                ids = self._encode_piece(p)
                if len(cache) >= self.CACHE_MAX:
                    cache.clear()
                cache[p] = ids
            out += ids
        return out

    def _encode_piece(self, piece: str) -> tuple:
        word = piece.encode("utf-8", "surrogatepass").decode("latin-1").translate(_TO_BYTE_LEVEL)
        if self.ignore_merges:
            tid = self.vocab.get(word)
            if tid is not None:
                return (tid,)
        return tuple(self._bpe_session(word))

    def _bpe_session(self, chars: str) -> list[int]:
        """llm_tokenizer_bpe_session: the pair of lowest (rank, left position) merges first; a pair whose
        symbols changed since it was queued is skipped (their sizes no longer add up)."""
        ranks, n = self._ranks, len(chars)
        syms = list(chars)
        if n > 1:
            heap = []
            for i in range(n - 1):
                r = ranks.get(syms[i] + " " + syms[i + 1])
                if r is not None:
                    heap.append((r, i, i + 1, 2))
            if heap:
                heapq.heapify(heap)
                lens = [1] * n
                nxt = list(range(1, n + 1))
                nxt[-1] = -1
                prv = list(range(-1, n - 1))
                pop, push = heapq.heappop, heapq.heappush
                while heap:
                    _, i, j, size = pop(heap)
                    li, lj = lens[i], lens[j]
                    if not li or not lj or li + lj != size:
                        continue
                    syms[i] += syms[j]
                    syms[j] = ""
                    lens[i], lens[j] = li + lj, 0
                    k = nxt[j]
                    nxt[i] = k
                    if k >= 0:
                        prv[k] = i
                    p = prv[i]
                    if p >= 0:
                        r = ranks.get(syms[p] + " " + syms[i])
                        if r is not None:
                            push(heap, (r, p, i, lens[p] + lens[i]))
                    if k >= 0:
                        r = ranks.get(syms[i] + " " + syms[k])
                        if r is not None:
                            push(heap, (r, i, k, lens[i] + lens[k]))
                syms = [s for s in syms if s]
        out, vocab = [], self.vocab
        for s in syms:
            tid = vocab.get(s)
            if tid is not None:
                out.append(tid)
                continue
            for b in s.encode("utf-8"):         # not a token: the tokens of its single bytes, where they exist
                tid = vocab.get(chr(b) if b < 0x80 else chr(0xDC00 + b))
                if tid is not None:
                    out.append(tid)
        return out

    # -- decoding --------------------------------------------------------------------------------------------------
    def piece(self, tid: int, special: bool = True) -> bytes:
        """llama_token_to_piece(tid, lstrip=0, special): the bytes the token stands for."""
        if not 0 <= tid < self.n_vocab:
            raise IndexError(f"token id {tid} is outside the vocabulary ({self.n_vocab})")
        if not special and self._attrs[tid] & _ATTR_SPECIAL:
            return b""
        p = self._pieces[tid]
        if p is None:
            attr, text = self._attrs[tid], self.tokens[tid]
            if attr & (_ATTR_SPECIAL | ATTR_USER_DEFINED):
                p = text.encode("utf-8", "surrogateescape")
            elif attr & ATTR_NORMAL:
                p = _byte_level_decode(text)
            else:                                   # unused, undefined
                p = b""
            self._pieces[tid] = p
        return p

    def token_bytes(self, tid: int) -> bytes:
        """The bytes a token stands for in the output, special tokens as their text."""
        return self.piece(int(tid), True)

    def detokenize(self, ids, remove_special: bool = False, unparse_special: bool = True) -> bytes:
        """llama_detokenize: the pieces joined - remove_special drops a leading BOS / trailing EOS where add_bos /
        add_eos put them; the first piece loses a leading space for add_space_prefix (unless a BOS was dropped) and
        the first rendered piece for prepend scheme "first"; then the clean-up passes where clean_spaces is on."""
        ids = [int(t) for t in ids]
        remove_space = self.add_space_prefix
        if remove_special and self.add_bos and ids and ids[0] == self.bos_id:
            remove_space = False
            ids = ids[1:]
        if remove_special and self.add_eos and ids and ids[-1] == self.eos_id:
            ids = ids[:-1]
        first = self.remove_first_space
        out = []
        for tid in ids:
            p = self.piece(tid, unparse_special)
            if (remove_space or first) and p[:1] == b" ":
                p = p[1:]
            remove_space = False
            if unparse_special or not self._attrs[tid] & _ATTR_SPECIAL:
                first = False
            out.append(p)
        text = b"".join(out)
        return _clean_spaces(text) if self.clean_spaces else text

    def decode(self, ids, errors: str = "replace", special: bool = True) -> str:
        """The text of `ids` (special tokens as their text unless special=False)."""
        return self.detokenize(ids, False, special).decode("utf-8", errors)

    def incremental_decoder(self, special: bool = True, errors: str = "replace") -> "IncrementalDecoder":
        return IncrementalDecoder(self, special, errors)


_CLEAN_BEFORE_PUNCT = re.compile(rb" (?=[?!.,])")
_CLEAN_BEFORE_CONTRACTION = re.compile(rb" (?='(?:[sm]|re|ve))")


def _clean_spaces(text: bytes) -> bytes:
    """llama_detokenize's clean_spaces, its three passes in order (in place there): a space goes before ? ! . and
    ,; " ' " becomes "'" left to right (the pass zeroes the space after each match, so a match never starts on
    it: str.replace's non-overlapping scan); a space goes before 's 'm 're 've (not 't 'd 'll)."""
    text = _CLEAN_BEFORE_PUNCT.sub(b"", text)
    text = text.replace(b" ' ", b"'")
    return _CLEAN_BEFORE_CONTRACTION.sub(b"", text)


class IncrementalDecoder:
    """Text of a token stream as it grows: push(id) returns the text it completes.  An incomplete UTF-8 sequence
    is held back until the token that completes it (an invalid one becomes U+FFFD, as decode() renders it);
    flush() ends the stream.  The pushes' texts joined with flush() equal decode(ids) wherever clean_spaces is off
    (every Qwen vocabulary): that clean-up needs the whole text, so with it on the stream has the pieces' text, as
    llama-server streams token_to_piece."""

    def __init__(self, tok: Qwen4Tokenizer, special: bool = True, errors: str = "replace"):
        self.tok, self.special = tok, special
        self._dec = codecs.getincrementaldecoder("utf-8")(errors)
        self._remove_space, self._first = tok.add_space_prefix, tok.remove_first_space

    def push(self, tid: int) -> str:
        tid = int(tid)
        p = self.tok.piece(tid, self.special)
        if self._remove_space or self._first:          # (detokenize's first-space rules; never for Qwen)
            if p[:1] == b" ":
                p = p[1:]
            self._remove_space = False
            if self.special or not self.tok._attrs[tid] & _ATTR_SPECIAL:
                self._first = False
        return self._dec.decode(p)

    def extend(self, ids) -> str:
        return "".join(self.push(t) for t in ids)

    def pending(self) -> bytes:
        """The bytes held back (the start of a character the next tokens complete)."""
        return self._dec.getstate()[0]

    def flush(self) -> str:
        return self._dec.decode(b"", True)


# ---------------------------------------------------------------------------------------------------------------
# sources

def _read_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# the Split pattern of a Qwen3.5-family tokenizer.json (llama-vocab.cpp quotes it for LLAMA_VOCAB_PRE_TYPE_QWEN35)
_QWEN35_HF_PATTERN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
                      r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")


def _hf_split_patterns(node) -> list[str]:
    out = []
    if isinstance(node, dict):
        pattern = node.get("pattern")
        if node.get("type") == "Split" and isinstance(pattern, dict) and isinstance(pattern.get("Regex"), str):
            out.append(pattern["Regex"])
        for sub in node.get("pretokenizers") or ():
            out += _hf_split_patterns(sub)
    return out


def _hf_pre(tj: dict) -> str | None:
    """"qwen4" / "qwen35" for a Qwen3.5-family tokenizer.json (with / without ignore_merges), else None."""
    model = tj.get("model")
    if not isinstance(model, dict) or model.get("type") != "BPE":
        return None
    if _QWEN35_HF_PATTERN not in _hf_split_patterns(tj.get("pre_tokenizer")):
        return None
    return "qwen4" if model.get("ignore_merges") else "qwen35"


def _looks_special(text: str) -> bool:
    """The converter's does_token_look_special."""
    return (text in ("<pad>", "<mask>", "<2mass>", "[@BOS@]") or (text.startswith("<|") and text.endswith("|>"))
            or (text.startswith("<｜") and text.endswith("｜>"))
            or (text.startswith("<unused") and text.endswith(">")))


def _hf_tokenizer_dir(root: Path) -> Path | None:
    """The directory whose tokenizer.json the qwen4exp converter reads: the root's, else tokenizer-compat/."""
    if (root / "tokenizer.json").is_file():
        return root
    if (root / "tokenizer-compat" / "tokenizer.json").is_file():
        return root / "tokenizer-compat"
    return None


def _hf_prepend_scheme(node) -> str | None:
    """SpecialVocab._parse_pre_tokenizer: a Metaspace pre-tokenizer's prepend_scheme (in a Sequence: the last)."""
    scheme = None
    if isinstance(node, dict):
        if node.get("type") == "Metaspace" and "prepend_scheme" in node:
            scheme = node["prepend_scheme"]
        elif node.get("type") == "Sequence":
            for sub in node.get("pretokenizers", []):
                scheme = _hf_prepend_scheme(sub) or scheme
    return scheme


def _read_merges_txt(path: Path) -> list[str]:
    """SpecialVocab._try_load_merges_txt: a first line starting with "#" is a header, blank lines are skipped and a
    line that does not split into exactly two parts is left out."""
    out = []
    for k, line in enumerate(path.read_text(encoding="utf-8").split("\n")):
        line = line.strip()
        if not line or (k == 0 and line.startswith("#")):
            continue
        parts = line.split(None, 3)
        if len(parts) == 2:
            out.append(f"{parts[0]} {parts[1]}")
    return out


def _hf_merges(tdir: Path, tj: dict) -> list[str]:
    raw = (tj.get("model") or {}).get("merges")
    if isinstance(raw, list) and raw:
        if isinstance(raw[0], str):
            return list(raw)
        if isinstance(raw[0], list) and all(isinstance(pair, list) and len(pair) == 2 and
                                            all(isinstance(x, str) for x in pair) for pair in raw):
            # pairs (transformers 4.45 and later): a space inside a part is written "Ġ", as the byte map does
            return [" ".join("".join("Ġ" if c == " " else c for c in part) for part in pair) for pair in raw]
        raise ValueError(f"{tdir / 'tokenizer.json'}: unknown merges format")
    return _read_merges_txt(tdir / "merges.txt") if (tdir / "merges.txt").is_file() else []


def _hf_special_vocab(tdir: Path, tj: dict) -> tuple[dict, str | None]:
    """gguf-py's SpecialVocab(tdir, load_merges=True), as the converter's _set_vocab_gpt2 runs it, and the GGUF keys
    its add_to_gguf writes (a dict, plus "merges"), with the chat template apart:
      - the merges of tokenizer.json, else merges.txt; a Metaspace pre-tokenizer's prepend scheme;
      - the post-processor: ByteLevel leaves add_bos / add_eos off unless set; RobertaProcessing adds bos, eos and
        sep; TemplateProcessing adds the ones its single template starts / ends with (its last token, where it is
        not the eos token, becomes the eos token and the old one eot, or eom);
      - only where tokenizer_config.json says anything: the chat template (chat_template.jinja, else
        chat_template.json, else its own; a list of named templates gives the "default" one), clean_spaces
        (clean_up_tokenization_spaces), the add_<type>_token flags the post-processor left open, and the ids of
        its <type>_token entries looked up among the added tokens;
      - then config.json's <type>_token_id, or its text_config's.
    A type keeps the first id it gets.  (The converter reads the directory of the tokenizer.json it uses, so for
    tokenizer-compat/ the compat directory's files.)"""
    meta: dict = {"merges": _hf_merges(tdir, tj)}
    scheme = _hf_prepend_scheme(tj.get("pre_tokenizer"))
    if scheme is not None:
        meta[_PREPEND_KEY] = scheme
    types = list(_HF_SPECIAL_TYPES)
    ids: dict[str, int] = {}
    add: dict[str, bool] = {}

    def set_id(typ, tid):
        if not isinstance(tid, int):
            return
        if tid < 0:
            raise ValueError(f"{tdir}: invalid value for special token type {typ}: {tid}")
        ids.setdefault(typ, tid)

    added = tj.get("added_tokens") or []
    cfg_path = tdir / "tokenizer_config.json"
    cfg = _read_json(cfg_path) if cfg_path.is_file() else None
    if tj:
        tc = cfg or {}
        bos, cls_, eos, sep = tc.get("bos_token"), tc.get("cls_token"), tc.get("eos_token"), tc.get("sep_token")
        if not bos and cls_ and cfg:
            cfg["bos_token"] = bos = cls_
        if not eos and sep and cfg:
            cfg["eos_token"] = eos = sep
        post = tj.get("post_processor")
        for proc in (post.get("processors", [post]) if isinstance(post, dict) and post else ()):
            kind = proc.get("type")
            if kind == "ByteLevel":
                add.setdefault("bos", False)
                add.setdefault("eos", False)
            elif kind == "RobertaProcessing":
                add.update(bos=True, eos=True, sep=True)
                if not cls_ and cfg:
                    cfg["cls_token"] = cls_ = proc.get("cls", [bos])[0]
                if not sep and cfg:
                    cfg["sep_token"] = sep = proc.get("sep", [eos])[0]
            elif kind == "TemplateProcessing":
                single, pair = proc.get("single", []), proc.get("pair", [])
                first = last = None
                if len(single) > 1:
                    first = single[0].get("SpecialToken", {}).get("id")
                    if first:
                        if not cfg:
                            bos = first
                        elif first not in (bos, cls_):
                            if not bos:
                                cfg["bos_token"] = bos = first
                            if not cls_:
                                cfg["cls_token"] = cls_ = first
                        add["bos"] = first in (bos, cls_)
                    last = single[-1].get("SpecialToken", {}).get("id")
                    if last:
                        if not cfg:
                            eos = last
                        elif last != eos:
                            if "eot" not in types:
                                types.append("eot")
                                cfg["eot_token"] = eos
                            elif "eom" not in types:
                                types.append("eom")
                                cfg["eom_token"] = eos
                            cfg["eos_token"] = eos = last
                        add["eos"] = last == eos
                if pair:
                    start = 1 if first and pair[0].get("SpecialToken", {}).get("id") == first else 0
                    stop = -1 if last and pair[-1].get("SpecialToken", {}).get("id") == last else None
                    pair = pair[start:stop]
                    if pair:
                        a_ = pair[0].get("Sequence", {}).get("id")
                        b_ = pair[-1].get("Sequence", {}).get("id")
                        mid = pair[1:-1]
                        if a_ == "A" and b_ == "B" and mid:
                            add_sep = False
                            entry = mid[0].get("SpecialToken", {}).get("id")
                            if entry and entry in (sep, eos) and not last:
                                add_sep = True
                            if len(mid) == 2:
                                entry = mid[1].get("SpecialToken", {}).get("id")
                                if entry and entry in (sep, eos):
                                    add_sep = True
                            add["sep"] = add_sep
                            if add_sep and not sep and cfg:
                                cfg["sep_token"] = eos
    template = None
    if cfg:
        template = cfg.get("chat_template")
        if (tdir / "chat_template.jinja").is_file():
            template = (tdir / "chat_template.jinja").read_text(encoding="utf-8")
        elif (tdir / "chat_template.json").is_file():
            template = _read_json(tdir / "chat_template.json").get("chat_template")
        if isinstance(template, list):      # (the GGUF writer keeps the last "default" that has a template)
            named = [t.get("template") for t in template if isinstance(t, dict) and t.get("name") == "default"]
            template = next((t for t in reversed(named) if t is not None), None)
        clean = cfg.get("clean_up_tokenization_spaces")
        if isinstance(clean, bool):
            meta[_CLEAN_KEY] = clean
        for typ in types:
            flag = cfg.get(f"add_{typ}_token")
            if isinstance(flag, bool) and typ not in add:
                add[typ] = flag
            entry = cfg.get(f"{typ}_token")
            if isinstance(entry, dict):
                entry = entry.get("content")
            if isinstance(entry, str):
                set_id(typ, next((a.get("id") for a in added if isinstance(a, dict) and a.get("content") == entry),
                                 None))
    if (tdir / "config.json").is_file():
        c = _read_json(tdir / "config.json")
        for typ in types:
            tid = c.get(f"{typ}_token_id")
            if tid is None and isinstance(c.get("text_config"), dict):
                tid = c["text_config"].get(f"{typ}_token_id")
            set_id(typ, tid)
    for typ, tid in ids.items():
        if typ in _HF_ID_KEYS:          # (cls has no GGUF key)
            meta[_HF_ID_KEYS[typ]] = tid
    for typ, flag in add.items():
        if typ in _HF_ADD_KEYS:
            meta[_HF_ADD_KEYS[typ]] = flag
    return meta, template if isinstance(template, str) else None


# a pack's tokenizer.json names for the vocabulary's switches (GGUF key, name)
_PACK_KEYS = ((_CLEAN_KEY, "clean_spaces"), ("tokenizer.ggml.add_space_prefix", "add_space_prefix"),
              (_PREPEND_KEY, "metaspace_prepend_scheme"))


def write_pack_dir(tok: Qwen4Tokenizer, out_dir) -> Path:
    """A pack's tokenizer/ directory for `tok` (from_pack_dir reads it back the same): vocab.json, merges.txt,
    token_type.json (the source's types), tokenizer.json (pre "qwen4" / "qwen35", the special ids by GGUF key,
    the add / clean-up switches, and for information ignore_merges and the end-of-generation ids),
    chat_template.jinja."""
    facts = {"model": "gpt2", "pre": tok.pre, "vocab_size": tok.n_vocab, "n_merges": len(tok.merges),
             "special_ids": dict(tok.special_ids), "add_bos_token": tok.add_bos, "add_eos_token": tok.add_eos,
             "clean_spaces": tok.clean_spaces, "add_space_prefix": tok.add_space_prefix,
             "ignore_merges": tok.ignore_merges, "eog_ids": tok.eog_ids}
    if tok.prepend_scheme is not None:
        facts["metaspace_prepend_scheme"] = tok.prepend_scheme
    # a token text with a lone surrogate (bytes that are not UTF-8) only survives as JSON's \udcxx escape
    escape = any("\ud800" <= c <= "\udfff" for t in tok.tokens for c in t)
    files = {"vocab.json": json.dumps(dict(zip(tok.tokens, range(tok.n_vocab))), ensure_ascii=escape),
             "merges.txt": "\n".join(tok.merges),
             "token_type.json": json.dumps(tok.file_token_types),
             "tokenizer.json": json.dumps(facts, ensure_ascii=False, indent=1)}
    if tok.chat_template:
        files["chat_template.jinja"] = tok.chat_template
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():        # (newline "\n": the same bytes on every OS)
        (folder / name).write_text(body, encoding="utf-8", newline="\n")
    return folder


def _source(path):
    """(kind, pre, hf) of the tokenizer source at `path`: kind "gguf", "pack" or "hf" (hf: (directory of the
    tokenizer.json, its contents)); None where there is none this module reads."""
    p = Path(path)
    if p.is_file():
        with open(p, "rb") as f:
            if f.read(4) != b"GGUF":
                return None
        return "gguf", read_gguf_metadata(p, ("tokenizer.ggml.pre",)).get("tokenizer.ggml.pre"), None
    if not p.is_dir():
        return None
    if (p / "tokenizer.json").is_file():
        data = _read_json(p / "tokenizer.json")
        if not isinstance(data, dict):
            return None
        if isinstance(data.get("model"), dict):
            return "hf", _hf_pre(data), (p, data)
        return "pack", data.get("pre", "qwen35"), None
    if (p / "vocab.json").is_file():
        return "pack", "qwen35", None   # a pack without tokenizer.json is qwen35 to the server's existing reader
    tdir = _hf_tokenizer_dir(p)
    if tdir is not None:
        data = _read_json(tdir / "tokenizer.json")
        if isinstance(data, dict) and isinstance(data.get("model"), dict):
            return "hf", _hf_pre(data), (tdir, data)
    return None


def tokenizer_pre(path) -> str | None:
    """The pre-tokenizer a tokenizer source names: a GGUF file's tokenizer.ggml.pre; a pack's tokenizer.json "pre"
    (no tokenizer.json: "qwen35"); for a Hugging Face tokenizer.json (root or tokenizer-compat/) of the Qwen3.5
    family "qwen4" with ignore_merges, else "qwen35"; None when the path holds no tokenizer this module knows."""
    src = _source(path)
    return src[1] if src else None


def load_tokenizer(path, pre_types=("qwen4",)):
    """The Qwen4Tokenizer of a GGUF file, a pack's tokenizer/ directory or a Hugging Face tokenizer directory whose
    pre-tokenizer is one of `pre_types` (default: "qwen4" alone); None for any other source, or none, so the caller
    keeps its existing loader for the other families.  A qwen4 source that cannot be read raises."""
    src = _source(path)
    if src is None or src[1] not in pre_types or src[1] not in PRE_TYPES:
        return None
    kind, pre, hf = src
    if kind == "gguf":
        return Qwen4Tokenizer.from_gguf(path)
    if kind == "pack":
        return Qwen4Tokenizer.from_pack_dir(path)
    return Qwen4Tokenizer._from_hf(Path(path), hf[0], hf[1], pre)
