#!/usr/bin/env python3
# Project Maya - qwen4moe
# Specification: llama.cpp PR #33626 (commit c1ba741d), MIT
#
# The download manifest of Qwen4-35B-A3B, tools/qwen4/download.json: every file of the Hugging Face repo
# unsloth/Qwen4-35B-A3B-GGUF at the pinned revision (the 23 quants, the MTP file, the 4 engram tables, the 3 mmproj
# files, the imatrix), with sizes and sha256 from the Hub and the bytes of each part of the model from the files' own
# GGUF headers. No network: the manifest alone, and the committed header summary tests/qwen4moe/real/ when it is in
# the tree. docs/qwen4moe/QUANTS.md explains the numbers.
#
#   a. the manifest parses, pins the repo, the revision and the licence (LICENSE.qwen4);
#   b. every file has a size and a 64-hex sha256, once, and the totals match; "files" (the setup's map) lists them all;
#   c. each quant's file names follow its folder and its part count (BF16 3 parts, the others 2);
#   d. each quant names its table part and the engram/ file with the same table, of the type unsloth's
#      engram/README.md gives (BF16 and Q8_0, which that table leaves out, by their headers);
#   e. the byte counts add up to the file sizes, and memory_gb, vram_gb, dense_gb and expert_bits follow from them;
#   f. the cache figures follow from the model's shapes (file:line citations to llama.cpp at c1ba741d);
#   g. the side files Maya's setup downloads from its own repo ("side") are unchanged copies of this repo's: the same
#      path, size and sha256, both sources' repo and revision recorded;
#   h. the EXL3 quant ("exl3": needmorevramog's repo at its commit) pins every file of its repo, the setup downloads
#      every file the engine reads, and its byte figures add up to its model files (the fit planner's numbers).
"""Checks the Qwen4-35B-A3B download manifest (tools/qwen4/download.json)."""

from __future__ import annotations

import json
import math
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "tools" / "qwen4" / "download.json"
SUMMARY = ROOT / "tests" / "qwen4moe" / "real" / "unsloth-Qwen4-35B-A3B-GGUF.json"
LICENSE = ROOT / "LICENSE.qwen4"
DOC = ROOT / "docs" / "qwen4moe" / "QUANTS.md"

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
REVISION = "85a51187d937d87d799be9a10fa30732ee31432c"
SIDE_REPO = "peasantsmith/Qwen4-35B-A3B-Maya-GGUF"      # Maya's own copy of the side files ("side")
SIDE_REVISION = "19701451adf39f4bdb364b020d4141dd9adc4d33"
STEM = "Qwen4-35B-A3B"
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
# needmorevramog's EXL3 quant ("exl3"): its repo, the commit, and its files there (Hugging Face's listing at it)
EXL3_REPO = "needmorevramog/Qwen4-35B-A3B-exl3-4.0bpw"
EXL3_REVISION = "7ac74e663d5610e82ac2de2d77b87141f8d0ef12"
EXL3_MAIN = {"model-00001-of-00003.safetensors": 8147658481, "model-00002-of-00003.safetensors": 8419702097,
             "model-00003-of-00003.safetensors": 3743624573}
EXL3_FILES = sorted(["LICENSE", "README-tokenizer.md", "README.md", "chat_template.jinja", "config.json",
                     "configuration.json", "generation_config.json", "merges.txt", *EXL3_MAIN,
                     "model.safetensors.index.json", "ngram_embedding.safetensors", "preprocessor_config.json",
                     "processor_config.json", "quantization_config.json", "tokenizer.json", "tokenizer_config.json",
                     "video_preprocessor_config.json", "vocab.json"])

# unsloth's engram/README.md at the revision, "Which file is the table": the type of the table each quant bundles.
# BF16 and Q8_0 are not in that table; their types are those of their own last part's header.
README_TABLES = {
    "IQ4_NL": ("UD-IQ1_S", "UD-IQ1_M", "UD-IQ2_XXS", "UD-IQ2_XS", "UD-IQ2_S", "UD-IQ2_M", "UD-Q2_K_XL", "UD-IQ3_XXS",
               "UD-IQ3_S", "UD-Q3_K_XL", "UD-IQ4_XS", "UD-IQ4_NL", "UD-Q4_K_S", "UD-Q4_K_M", "UD-Q4_K_XL"),
    "Q5_1": ("UD-Q5_K_S", "UD-Q5_K_M", "UD-Q5_K_XL"),
    "Q8_0": ("UD-Q6_K", "UD-Q6_K_XL", "UD-Q8_K_XL"),
}
HEADER_TABLES = {"Q8_0": "Q8_0", "BF16": "BF16"}
QUANTS = sorted({q for qs in README_TABLES.values() for q in qs} | set(HEADER_TABLES))

# ggml's block sizes (values, bytes) of the table types
BLOCK = {"BF16": (1, 2), "Q8_0": (32, 34), "Q5_1": (32, 24), "IQ4_NL": (32, 18)}
# per_layer_token_embd.weight [128, 160003584] (qwen4exp.cpp:217-218: ple_head_dim x the head ranges' rows)
TABLE_VALUES = 128 * 160003584
TABLE_DATA_OFFSET = 192        # a table part: 3 split keys and 1 tensor, a 173-byte header rounded up to 32
# routed experts of the 40 trunk layers: gate and up [2048, 512, 256], down [512, 2048, 256]
EXPERT_VALUES = 40 * 3 * 2048 * 512 * 256

# the model's shapes (qwen4exp.* keys of every part 1), for the cache figures
N_QSA = 10                     # full-attention layers 3, 7, ..., 39 (recurrent_layers false); blk.40 is the MTP block's
N_DELTANET = 30
N_HEAD_KV, HEAD_DIM = 2, 256
INDEXER_DIM, KPOOL_ROW = 128, 2   # qwen4exp.cpp:81 "raw key | pooled key"
D_CONV, D_INNER, N_GROUP, D_STATE, DT_RANK = 4, 4096, 16, 128, 32
PLE_KERNEL, PLE_NGRAM, HC, N_EMBD = 4, 3, 4, 2048
N_RS_SEQ = 3                   # MTP drafting's rollback depth: the draft's n_max default (common.h:346, 418-429)


def ceil1(x: float) -> float:
    """x rounded up to one decimal, as the manifest's *_gb figures"""
    return math.ceil(x * 10 - 1e-9) / 10


def row_bytes(values: int, typ: str) -> int:
    per, size = BLOCK[typ]
    return values // per * size


def load(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class Manifest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load(MANIFEST)
        cls.q = cls.m["quants"]

    def all_files(self):
        """(path in the repo, [size, sha256]) of every file the manifest lists"""
        for name, e in self.q.items():
            for f, v in e["files"].items():
                yield f"{e['folder']}/{f}", v
        for section in ("mtp", "engram", "vision", "others"):
            folder = self.m[section].get("folder", "")
            for f, v in self.m[section]["files"].items():
                yield (f"{folder}/{f}" if folder else f), v

    # a.
    def test_parses_and_pins(self):
        self.assertTrue(self.m["_"].startswith("Project Maya - qwen4moe"))
        self.assertEqual(self.m["repo"], REPO)
        self.assertEqual(self.m["revision"], REVISION)
        self.assertEqual(self.m["vision"]["repo"], REPO)
        self.assertEqual(self.m["vision"]["revision"], REVISION)
        self.assertEqual(self.m["name"], STEM)
        self.assertIn("Apache 2.0", self.m["license"])
        self.assertIn(LICENSE.name, self.m["license"])
        text = LICENSE.read_text(encoding="ascii")
        self.assertTrue(text.startswith("Project Maya - qwen4moe"))
        for line in ("Apache License", "Version 2.0, January 2004", "TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND "
                     "DISTRIBUTION", "END OF TERMS AND CONDITIONS", "Copyright 2026 Alibaba Cloud"):
            self.assertIn(line, text)

    # b.
    def test_every_file_has_size_and_sha256(self):
        seen = {}
        for path, v in self.all_files():
            with self.subTest(path=path):
                self.assertNotIn(path, seen)
                self.assertIsInstance(v, list)
                self.assertEqual(len(v), 2)
                size, sha = v
                self.assertIsInstance(size, int)
                self.assertNotIsInstance(size, bool)
                self.assertGreater(size, 0)
                self.assertRegex(sha, SHA256)
                seen[path] = v
        n, total = re.match(r"(\d+) files, (\d+) bytes", self.m["_total"]).groups()
        self.assertEqual(len(seen), int(n))
        self.assertEqual(sum(v[0] for v in seen.values()), int(total))
        # 23 quants (BF16 in 3 parts, 22 in 2), the MTP file, 4 engram tables, 3 mmproj, the imatrix
        self.assertEqual(len(seen), 3 + 22 * 2 + 1 + 4 + 3 + 1)
        # the setup's map (plan 8.1): {path: [size, sha256]}, the same files as the sections, in the same order
        self.assertEqual(list(self.m["files"].items()), list(seen.items()))

    # c.
    def test_quant_names_follow_folder_and_parts(self):
        self.assertEqual(sorted(self.q), QUANTS)
        for name, e in self.q.items():
            with self.subTest(quant=name):
                self.assertEqual(e["folder"], name)
                self.assertEqual(e["key"], name.lower())
                n = 3 if name == "BF16" else 2
                self.assertEqual(list(e["files"]), [f"{STEM}-{name}-{i:05d}-of-{n:05d}.gguf" for i in range(1, n + 1)])
                self.assertEqual(e["ngram"], list(e["files"])[-1])   # the table is the last part
        self.assertEqual(len({e["key"] for e in self.q.values()}), len(self.q))

    # d.
    def test_tables_follow_the_readme(self):
        eng = self.m["engram"]
        self.assertEqual(eng["folder"], "engram")
        want = {q: t for t, qs in README_TABLES.items() for q in qs} | HEADER_TABLES
        parts = {}
        for name, e in self.q.items():
            with self.subTest(quant=name):
                t = e["ngram_type"]
                self.assertEqual(t, want[name])
                self.assertEqual(e["engram"], f"{STEM}-engram-{t}.gguf_file")
                self.assertIn(e["engram"], eng["files"])
                self.assertEqual(eng["types"][e["engram"]], t)
                self.assertIn(name, eng["same_as"][e["engram"]])
                size, sha = e["files"][e["ngram"]]
                # the same table as the engram file: the same size, a different sha256 (3 header bytes differ)
                self.assertEqual(size, eng["files"][e["engram"]][0])
                self.assertNotEqual(sha, eng["files"][e["engram"]][1])
                self.assertEqual([size, sha], eng["parts"][t])
                self.assertEqual(e["bytes"]["table"], row_bytes(TABLE_VALUES, t))
                self.assertEqual(size - e["bytes"]["table"], TABLE_DATA_OFFSET)
                parts.setdefault(t, set()).add(sha)
        self.assertEqual({t: len(s) for t, s in parts.items()}, {t: 1 for t in BLOCK})   # one table part per type
        self.assertEqual(sorted(eng["types"].values()), sorted(BLOCK))
        self.assertEqual(sorted(q for qs in eng["same_as"].values() for q in qs), QUANTS)
        self.assertEqual(eng["differs_at"], [44, 69, 102])

    # e.
    def test_bytes_add_up(self):
        for name, e in self.q.items():
            with self.subTest(quant=name):
                b = e["bytes"]
                self.assertTrue(all(isinstance(v, int) and v > 0 for v in b.values()), b)
                self.assertEqual(sum(b.values()), sum(v[0] for v in e["files"].values()))
                n = len(e["files"])
                # each part's header (the trunk's: vocabulary and template, about 11 MB) and its padding to 32
                self.assertLess(b["headers"], 12_000_000 * n)
                self.assertGreaterEqual(b["headers"], TABLE_DATA_OFFSET * n)
                # the table part holds the table alone
                self.assertEqual(e["files"][e["ngram"]][0], b["table"] + TABLE_DATA_OFFSET)

    def test_memory_follows_bytes(self):
        last = 0.0
        for name, e in self.q.items():
            with self.subTest(quant=name):
                b = e["bytes"]
                weights = sum(b.values()) - b["headers"] - b["table"]
                vram = weights - b["token_embd"]
                dense = vram - b["routed_experts"] - b["mtp_experts"]
                self.assertEqual(e["memory_gb"], ceil1(weights / 1e9))
                self.assertEqual(e["vram_gb"], ceil1(vram / 1e9))
                self.assertEqual(e["dense_gb"], ceil1(dense / 1e9))
                self.assertEqual(e["expert_bits"], round(b["routed_experts"] * 8 / EXPERT_VALUES, 3))
                self.assertGreaterEqual(e["memory_gb"], last)            # smallest first
                last = e["memory_gb"]
                # the table is not in memory_gb: on the host, read lazily (llama-model-loader.cpp:1185-1211)
                self.assertLess(e["memory_gb"] * 1e9, sum(v[0] for v in e["files"].values()) - b["table"] + 1e8)
        self.assertEqual(self.q["BF16"]["bytes"]["routed_experts"], EXPERT_VALUES * 2)
        self.assertEqual(self.q["Q8_0"]["bytes"]["routed_experts"], EXPERT_VALUES // 32 * 34)
        self.assertEqual(self.q["UD-Q8_K_XL"]["bytes"]["routed_experts"], EXPERT_VALUES // 32 * 34)

    # f.
    def test_cache_follows_the_shapes(self):
        c = self.m["cache"]
        kv_values = 2 * N_HEAD_KV * HEAD_DIM + INDEXER_DIM * KPOOL_ROW      # K, V and the indexer row of one token
        self.assertEqual(c["per_token"]["f16"], N_QSA * kv_values * 2)
        self.assertEqual(c["per_token"]["q8_0"], N_QSA * kv_values // 32 * 34)
        self.assertEqual(c["per_token_mtp"]["f16"], kv_values * 2)
        self.assertEqual(c["per_token_mtp"]["q8_0"], kv_values // 32 * 34)
        # llama-hparams.cpp:208-244 (n_embd_r), 246-273 (n_embd_s), 283-290 (ple_conv_state); F32 rows
        conv = (D_CONV - 1) * (D_INNER + 2 * N_GROUP * D_STATE)
        state = D_STATE * D_INNER
        ple = (PLE_KERNEL - 1) * PLE_NGRAM * HC * N_EMBD
        self.assertEqual(c["fixed"], (N_DELTANET * (conv + state) + ple) * 4)
        # llama-memory-recurrent.cpp:105-145, replay (llama-context.cpp:193-196): the conv rows and the PLE history
        # gain n_pend columns, and each DeltaNet layer keeps the k, v, gate and beta of n_pend pending tokens
        n_pend = N_RS_SEQ + 1
        conv_rb = conv // (D_CONV - 1) * (D_CONV - 1 + n_pend)
        pending = (D_STATE * N_GROUP + D_INNER + DT_RANK * 2) * n_pend
        win = (PLE_KERNEL - 1) * PLE_NGRAM
        ple_rb = ple // win * (win + n_pend)
        self.assertEqual(c["fixed_rollback"], (N_DELTANET * (conv_rb + state + pending) + ple_rb) * 4)
        # llama-kv-cache.cpp:311-345 and 376-410: a quantized cache's Hadamard matrices, F32, per layer
        self.assertEqual(c["rotation_per_layer"], {"f16": 0, "q8_0": (HEAD_DIM ** 2 + 64 ** 2 + (INDEXER_DIM * KPOOL_ROW) ** 2) * 4})
        self.assertEqual(sorted(c["work"], key=int), ["32768", "131072", "262144", "1048576"])
        for ctx, w in c["work"].items():
            for t in ("f16", "q8_0"):
                self.assertEqual(len(w[t]), 2)
                self.assertTrue(all(isinstance(x, int) and 100e6 < x < 4e9 for x in w[t]), (ctx, t, w[t]))

    def test_mtp_vision_others(self):
        mtp = self.m["mtp"]
        self.assertEqual(mtp["folder"], "MTP")
        self.assertEqual(list(mtp["files"]), [f"mtp-{STEM}-Q8_0.gguf"])
        self.assertEqual(sum(mtp["bytes"].values()), mtp["files"][f"mtp-{STEM}-Q8_0.gguf"][0])
        for name, e in self.q.items():
            self.assertGreater(e["bytes"]["mtp_experts"], 0, name)     # every quant has its own MTP block
        v = self.m["vision"]
        self.assertEqual(v["folder"], "")
        self.assertEqual(sorted(v["files"]), ["mmproj-BF16.gguf", "mmproj-F16.gguf", "mmproj-F32.gguf"])
        self.assertEqual(v["default"], "mmproj-BF16.gguf")
        self.assertGreater(v["files"]["mmproj-F32.gguf"][0], 1.9 * v["files"]["mmproj-BF16.gguf"][0])
        self.assertEqual(list(self.m["others"]["files"]), ["imatrix_unsloth.gguf_file"])

    # g.
    def test_side_files_are_mayas_copy_of_the_same_bytes(self):
        """the side files the setup downloads from Maya's own repo: unchanged copies of this repo's (same path, size and
        sha256, so "files" records both sources - its repo and revision here, Maya's in "side")"""
        s = self.m["side"]
        self.assertEqual(s["repo"], SIDE_REPO)
        self.assertRegex(s["revision"], r"[0-9a-f]{40}\Z")
        self.assertNotEqual(s["revision"], REVISION)
        self.assertEqual(s["revision"], SIDE_REVISION)
        listed = dict(self.all_files())
        want = {f"engram/{STEM}-engram-{t}.gguf_file" for t in ("IQ4_NL", "Q5_1", "Q8_0")} | \
               {f"MTP/mtp-{STEM}-Q8_0.gguf", "mmproj-BF16.gguf", "mmproj-F16.gguf"}
        self.assertEqual(set(s["files"]), want)
        for path, v in s["files"].items():
            with self.subTest(path=path):
                self.assertEqual(v, listed[path])       # the same bytes as unsloth's copy, once
                self.assertEqual(len(v), 2)
        # two files of the sections are unsloth's only, and so is every quant's weights: not in Maya's copy
        for path in (f"engram/{STEM}-engram-BF16.gguf_file", "mmproj-F32.gguf"):
            self.assertIn(path, listed)
            self.assertNotIn(path, set(s["files"]))

    # h.
    def test_the_exl3_quant(self):
        """needmorevramog's EXL3 quant: its repo pinned to a commit, every file of it with a size and a sha256, the
        engine's files among those the setup downloads, its byte figures adding up to its model files' sizes and its
        layers' to its trunk's - and none of it in unsloth's sections or the setup's map of them"""
        sec = self.m["exl3"]
        self.assertTrue(sec["_"].strip())
        self.assertEqual(list(sec["quants"]), ["EXL3-4.0bpw"])
        e = sec["quants"]["EXL3-4.0bpw"]
        self.assertEqual((e["repo"], e["revision"], e["key"], e["folder"], e["bits"]),
                         (EXL3_REPO, EXL3_REVISION, "exl3-4.0bpw", "EXL3-4.0bpw", 4.0))
        self.assertIn("Apache 2.0", e["license"])
        self.assertEqual(sorted(e["files"]), EXL3_FILES)
        for path, v in e["files"].items():
            with self.subTest(path=path):
                self.assertIsInstance(v, list)
                self.assertEqual(len(v), 2)
                self.assertTrue(isinstance(v[0], int) and not isinstance(v[0], bool) and v[0] > 0)
                self.assertRegex(v[1], SHA256)
        self.assertEqual(e["main"], sorted(EXL3_MAIN))
        self.assertEqual({n: e["files"][n][0] for n in e["main"]}, EXL3_MAIN)
        self.assertEqual(e["ngram"], "ngram_embedding.safetensors")
        self.assertEqual(e["files"]["ngram_embedding.safetensors"][0], 10560262040)
        self.assertEqual(list(e["not_downloaded"]), ["README.md"])            # (the model card alone)
        downloaded = set(e["files"]) - set(e["not_downloaded"])
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", *EXL3_MAIN,
                     "ngram_embedding.safetensors"):                       # (what maya-qwen4moe reads in the folder)
            self.assertIn(name, downloaded)
        b, layers = e["bytes"], e["layers"]
        self.assertTrue(all(isinstance(v, int) and v > 0 for v in b.values()), b)
        self.assertEqual(sum(b.values()), sum(EXL3_MAIN.values()))           # (the three model files, headers included)
        self.assertEqual(len(layers), 40)
        self.assertEqual(sum(x for x, _ in layers), b["routed_experts"])
        self.assertEqual(sum(o for _, o in layers), b["trunk_other"])
        for il, (x, _o) in enumerate(layers):
            self.assertEqual(x % 256, 0, il)                                 # (256 experts of the same size)
        self.assertEqual(b["mtp_experts"] % 256, 0)
        self.assertEqual(len({x for x, _ in layers}), 1)                     # (every layer's experts at 4.0 bpw)
        self.assertEqual(b["token_embd"], 248320 * 2048 * 2)                 # (embed_tokens, BF16)
        bits = b["routed_experts"] * 8 / EXPERT_VALUES                       # (4.0 bpw and the Hadamard scales)
        self.assertTrue(4.0 <= bits < 4.1, bits)
        listed = dict(self.all_files())                                      # (unsloth's sections and the setup's map)
        self.assertFalse(set(e["files"]) & set(listed))
        self.assertFalse([p for p in self.m["files"] if p.endswith(".safetensors")])

    def test_doc_names_every_quant(self):
        text = DOC.read_text(encoding="utf-8")
        self.assertIn("Project Maya - qwen4moe", text.splitlines()[0])
        for name in self.q:
            self.assertIn(f"| {name} |", text, name)

    def test_header_summary_agrees(self):
        """the layout's committed header summary, when present: the same sizes, sha256 and table types"""
        if not SUMMARY.is_file():
            self.skipTest(f"{SUMMARY.relative_to(ROOT)} is not in the tree")
        s = load(SUMMARY)
        files = s.get("files")
        if s.get("revision") != REVISION or not isinstance(files, list) or \
                not all(isinstance(f, dict) and {"path", "size", "sha256"} <= set(f) for f in files):
            self.skipTest("the header summary has another revision or format")
        by_path = {f["path"]: f for f in files if f["path"].endswith((".gguf", ".gguf_file"))}   # (not the texts)
        listed = dict(self.all_files())
        self.assertEqual(set(by_path) - set(listed), set())
        for path, (size, sha) in listed.items():
            if path in by_path:
                self.assertEqual((by_path[path]["size"], by_path[path]["sha256"]), (size, sha), path)
        for name, e in self.q.items():
            f = by_path.get(f"{e['folder']}/{e['ngram']}")
            role = (((f or {}).get("roles") or {}).get("per_layer_token_embd.weight") or {})
            if "type" in role:
                self.assertEqual(role["type"], e["ngram_type"], name)


if __name__ == "__main__":
    unittest.main()
