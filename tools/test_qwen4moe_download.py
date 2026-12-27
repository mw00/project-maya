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
#      path, size and sha256, both sources' repo and revision recorded.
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
ISTA_REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
ISTA_REVISION = "59927ab1c064e8e822557d052bc92023ec7e26c3"
ISTA_QUANTS = ("GSQ-RCO-IQ2_S", "GSQ-RCO-Q2_K_XL", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_S")
SIDE_REPO = "peasantsmith/Qwen4-35B-A3B-Maya-GGUF"      # Maya's own copy of the side files ("side")
SIDE_REVISION = "19701451adf39f4bdb364b020d4141dd9adc4d33"
STEM = "Qwen4-35B-A3B"
SHA256 = re.compile(r"[0-9a-f]{64}\Z")

# unsloth's engram/README.md at the revision, "Which file is the table": the type of the table each quant bundles.
# BF16 and Q8_0 are not in that table; their types are those of their own last part's header.
README_TABLES = {
    "IQ4_NL": ("UD-IQ1_S", "UD-IQ1_M", "UD-IQ2_XXS", "UD-IQ2_XS", "UD-IQ2_S", "UD-IQ2_M", "UD-Q2_K_XL", "UD-IQ3_XXS",
               "UD-IQ3_S", "UD-Q3_K_XL", "UD-IQ4_XS", "UD-IQ4_NL", "UD-Q4_K_S", "UD-Q4_K_M", "UD-Q4_K_XL"),
    "Q5_1": ("UD-Q5_K_S", "UD-Q5_K_M", "UD-Q5_K_XL"),
    "Q8_0": ("UD-Q6_K", "UD-Q6_K_XL", "UD-Q8_K_XL"),
}
HEADER_TABLES = {"Q8_0": "Q8_0", "BF16": "BF16"}
UNSLOTH_QUANTS = sorted({q for qs in README_TABLES.values() for q in qs} | set(HEADER_TABLES))
QUANTS = sorted(set(UNSLOTH_QUANTS) | set(ISTA_QUANTS))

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
            folder = e.get("folder", "")
            for f, v in e["files"].items():
                yield (f"{folder}/{f}" if folder else f), v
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
                if isinstance(sha, list):
                    self.assertGreater(len(sha), 0)
                    for item in sha:
                        self.assertIsInstance(item, str)
                        self.assertRegex(item, SHA256)
                    self.assertEqual(len(sha), len(set(sha)))
                else:
                    self.assertIsInstance(sha, str)
                    self.assertRegex(sha, SHA256)
                seen[path] = v
        n, total = re.match(r"(\d+) files, (\d+) bytes", self.m["_total"]).groups()
        self.assertEqual(len(seen), int(n))
        self.assertEqual(sum(v[0] for v in seen.values()), int(total))
        # 23 unsloth quants (BF16 in 3 parts, 22 in 2), 4 ISTA GSQ-RCO weight shards, MTP, 4 engram, 3 mmproj, imatrix
        self.assertEqual(len(seen), 3 + 22 * 2 + 4 + 1 + 4 + 3 + 1)
        # the setup's map (plan 8.1): {path: [size, sha256]}, the same files as the sections, in the same order
        self.assertEqual(list(self.m["files"].items()), list(seen.items()))

    # c.
    def test_quant_names_follow_folder_and_parts(self):
        self.assertEqual(sorted(self.q), QUANTS)
        for name, e in self.q.items():
            with self.subTest(quant=name):
                self.assertEqual(e["key"], name.lower())
                if name in ISTA_QUANTS:
                    self.assertEqual(e["by"], "ISTA-DASLab")
                    self.assertEqual(e["repo"], ISTA_REPO)
                    self.assertEqual(e["revision"], ISTA_REVISION)
                    self.assertEqual(e["folder"], "")
                    self.assertEqual(list(e["files"]), [f"{STEM}-{name}-00001-of-00002.gguf"])
                    self.assertIsNone(e["ngram"])
                else:
                    self.assertEqual(e["folder"], name)
                    n = 3 if name == "BF16" else 2
                    self.assertEqual(list(e["files"]), [f"{STEM}-{name}-{i:05d}-of-{n:05d}.gguf" for i in range(1, n + 1)])
                    self.assertEqual(e["ngram"], list(e["files"])[-1])   # the table is the last part
        self.assertEqual(len({e["key"] for e in self.q.values()}), len(self.q))

    # d.
    def test_tables_follow_the_readme(self):
        eng = self.m["engram"]
        self.assertEqual(eng["folder"], "engram")
        want = {q: t for t, qs in README_TABLES.items() for q in qs} | HEADER_TABLES | {q: "Q8_0" for q in ISTA_QUANTS}
        parts = {}
        for name, e in self.q.items():
            with self.subTest(quant=name):
                t = e["ngram_type"]
                self.assertEqual(t, want[name])
                self.assertEqual(e["engram"], f"{STEM}-engram-{t}.gguf_file")
                self.assertIn(e["engram"], eng["files"])
                self.assertEqual(eng["types"][e["engram"]], t)
                if name in ISTA_QUANTS:
                    self.assertEqual(e["bytes"]["table"], 0)
                    continue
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
        self.assertEqual(sorted(q for qs in eng["same_as"].values() for q in qs), UNSLOTH_QUANTS)
        self.assertEqual(eng["differs_at"], [44, 69, 102])

    # e.
    def test_bytes_add_up(self):
        for name, e in self.q.items():
            with self.subTest(quant=name):
                b = e["bytes"]
                if name in ISTA_QUANTS:
                    self.assertEqual(b["table"], 0)
                    self.assertTrue(all(isinstance(v, int) and v > 0 for k, v in b.items() if k != "table"), b)
                else:
                    self.assertTrue(all(isinstance(v, int) and v > 0 for v in b.values()), b)
                self.assertEqual(sum(b.values()), sum(v[0] for v in e["files"].values()))
                n = len(e["files"])
                # each part's header (the trunk's: vocabulary and template, about 11 MB) and its padding to 32
                self.assertLess(b["headers"], 12_000_000 * n)
                self.assertGreaterEqual(b["headers"], TABLE_DATA_OFFSET * n)
                if name not in ISTA_QUANTS:
                    # the table part holds the table alone
                    self.assertEqual(e["files"][e["ngram"]][0], b["table"] + TABLE_DATA_OFFSET)

    def test_memory_follows_bytes(self):
        last_by = {}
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
                maker = e.get("by", "unsloth")
                self.assertGreaterEqual(e["memory_gb"], last_by.get(maker, 0.0))  # smallest first per maker
                last_by[maker] = e["memory_gb"]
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

    def test_updated_mtp_drafter_pin(self):
        """Maya's updated Q8_0 MTP drafter lives beside the old MTP/ file in Maya's repo (old file kept untouched)."""
        d = self.m["mtp_drafter"]
        self.assertEqual(d["repo"], SIDE_REPO)
        self.assertEqual(d["folder"], "MTP")
        self.assertEqual(d["source_repo"], REPO)
        self.assertEqual(d["source_revision"], "400b9113d44de8dfb8541a690aebbeaf8f597d3b")
        self.assertEqual(d["source_path"], f"MTP/mtp-{STEM}-Q8_0.gguf")
        rev = d["revision"]
        self.assertTrue(rev == "PLACEHOLDER" or bool(re.fullmatch(r"[0-9a-f]{40}", rev)), rev)
        self.assertNotIn(rev, (SIDE_REVISION, REVISION))
        self.assertEqual(list(d["files"]), [f"mtp-{STEM}-20261207-Q8_0.gguf"])
        size, sha = d["files"][f"mtp-{STEM}-20261207-Q8_0.gguf"]
        self.assertEqual(size, 2006805984)
        self.assertEqual(sha, "09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6")
        self.assertRegex(sha, SHA256)
        self.assertIn(f"MTP/mtp-{STEM}-Q8_0.gguf", self.m["side"]["files"])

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
                self.assertEqual(by_path[path]["size"], size, path)
                if isinstance(sha, list):
                    self.assertIn(by_path[path]["sha256"], sha, path)
                else:
                    self.assertEqual(by_path[path]["sha256"], sha, path)
        for name, e in self.q.items():
            if not e.get("ngram"):
                continue
            f = by_path.get(f"{e['folder']}/{e['ngram']}")
            role = (((f or {}).get("roles") or {}).get("per_layer_token_embd.weight") or {})
            if "type" in role:
                self.assertEqual(role["type"], e["ngram_type"], name)

    def test_multi_hash_manifest_entry_accepts_either_and_rejects_other(self):
        """A manifest entry with two published sha256 values (UD-Q5_K_XL part 1) accepts either hash and rejects a third."""
        import hashlib, sys, tempfile
        from unittest import mock
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        if str(ROOT / "tools") not in sys.path:
            sys.path.insert(0, str(ROOT / "tools"))
        import maya
        import qwen4moe_setup as Q4S

        pins = Q4S.pinned(self.m)
        p = pins["UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf"]
        self.assertEqual(p.size, 27838636640)
        self.assertEqual(p.sha256, (
            "763bd7a23d043d632ed6b98554fd29d9dfd9d2e89634c6bb805ddf1a3a4c954a",
            "22db74d363c3e30d1c5d6aee2a73cecbf845cb4d072119bafe2b942cd26639a3",
        ))

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            a_bytes, b_bytes, c_bytes = b"published-rev-85a51187", b"published-main-reupload", b"unrelated-corrupt-file"
            ha = hashlib.sha256(a_bytes).hexdigest()
            hb = hashlib.sha256(b_bytes).hexdigest()
            pin = Q4S._pin([len(a_bytes), [ha, hb]], REPO, REVISION)
            self.assertIsNotNone(pin)
            self.assertEqual(pin.sha256, (ha, hb))

            f = d / "part1.gguf"
            f.write_bytes(a_bytes)
            self.assertTrue(maya.sha256_ok(f, pin.sha256))
            self.assertTrue(maya.sha256_checked(f, pin.sha256))

            (d / maya.VERIFIED).unlink()
            f.write_bytes(b_bytes)
            self.assertTrue(maya.sha256_ok(f, pin.sha256))
            self.assertTrue(maya.sha256_checked(f, pin.sha256))

            (d / maya.VERIFIED).unlink()
            f.write_bytes(c_bytes)
            self.assertFalse(maya.sha256_ok(f, pin.sha256))
            self.assertFalse(maya.sha256_checked(f, pin.sha256))

            # Fallback-to-main HEAD check accepts either hash and rejects a third
            m = {"repo": REPO, "revision": REVISION, "folder": "UD-Q5_K_XL",
                 "files": {"part1.gguf": len(a_bytes)}, "sha256": {"part1.gguf": pin.sha256}}
            for ok_hash in (ha, hb):
                with mock.patch.object(maya, "hf_head", side_effect=[(404, {}), (200, {"content-length": str(len(a_bytes)), "x-linked-etag": f'"{ok_hash}"'})]):
                    out = maya.revision_fallback(m, [f], {f: "https://example/old"}, None)
                    self.assertIn("/resolve/main/", out[f])
            with mock.patch.object(maya, "hf_head", side_effect=[(404, {}), (200, {"content-length": str(len(a_bytes)), "x-linked-etag": f'"{hashlib.sha256(c_bytes).hexdigest()}"'})]):
                with self.assertRaises(SystemExit):
                    maya.revision_fallback(m, [f], {f: "https://example/old"}, None)


if __name__ == "__main__":
    unittest.main()
