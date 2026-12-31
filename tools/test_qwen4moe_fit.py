#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Project Maya - qwen4moe
"""Tests for the qwen4moe fit planner, tools/qwen4moe_fit.py, and its quant table, tools/qwen4/quant_table.json.

1. D7's starting points (docs/QWEN4MOE_PLAN.md, section 6): one V100 32 GB -> UD-Q4_K_XL; two or three V100s, or a
   192 GB unified-memory PC -> UD-Q8_K_XL; a 12 GB Arc B580 with 64 GB of RAM -> UD-Q4_K_XL with part of the
   experts in RAM. Checked with round sizes and with the sizes the drivers report.
   The plans use the engine's cache layout (engine_cache_bytes: GPU_DESIGN 2.5, 3.6, 3.7), checked against
   GPU_DESIGN's per-token and per-sequence figures; each GPU's used bytes add up from its parts.
2. The cross-reference cache_bytes() gives llama.cpp's (c1ba741d, build-cpu) bytes on the tiny GGUFs, exactly:
   * GOLDENS: the "context" bytes of llama_get_memory_breakdown(), summed over the buffer types, for a context made
     with llama_init_from_model (n_ctx, n_seq_max, n_rs_seq, type_k, type_v; n_gpu_layers 0) - the target context,
     or the MTP draft context (ctx_type LLAMA_CONTEXT_TYPE_MTP, ctx_other the target), measured by a small probe
     linked against libllama;
   * PRINTED: the buffer sizes llama-simple prints (KV cache, recurrent state, indexer cache, MiB with 2 decimals)
     at -c 1000, 3000 and 8000.
   The tiny geometries are read from tests/maya-core/tiny_manifest.json; when bench/qwen4moe/q4tiny-*.gguf exist
   (tools/qwen4/make_tiny_gguf.py), the planner's GGUF header reader must give the same geometry and file sizes.
3. Edge cases: no GPU, a GPU too small for the trunk, a GPU smaller than its reserve, too little RAM, an unknown
   quant, a context above 1M, a context that does not fit, the setup's reserves, a unified pool, Maya's PC record.
4. The quant table regenerates byte-identically from the source block it keeps; with $QWEN4_HEADS (the folder of
   the 55 header dumps) and $QWEN4_LISTING (the Hugging Face listing of the repository, with blobs) it is also
   rebuilt from those and compared.

Standard library only:   python3 tools/test_qwen4moe_fit.py
or:                      python3 -m pytest -q tools/test_qwen4moe_fit.py
"""

import json
import os
import subprocess
import sys
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import qwen4moe_fit as F  # noqa: E402

qt = F.qt
GIB, MIB = 1 << 30, 1 << 20
FIT = os.path.join(HERE, "qwen4moe_fit.py")
MAKE_TABLE = os.path.join(HERE, "qwen4", "make_quant_table.py")
MANIFEST = os.path.join(ROOT, "tests", "maya-core", "tiny_manifest.json")
BENCH = os.path.join(ROOT, "bench", "qwen4moe")

# (tiny variant, n_ctx, n_seq_max, n_rs_seq, K/V types, the target or the MTP draft context, llama.cpp's bytes)
GOLDENS = (
    ("full", 1024, 1, 0, "f16", "target", 829440),
    ("full", 3072, 1, 0, "f16", "target", 2402304),
    ("full", 8192, 1, 0, "f16", "target", 6334464),
    ("full", 1000, 1, 0, "f16", "target", 829440),          # n_ctx padded to 256
    ("full", 1024, 1, 3, "f16", "target", 855808),          # rollback states for 3 drafts
    ("full", 4096, 2, 0, "f16", "target", 3231744),         # two sequences
    ("full", 3000, 3, 0, "f16", "target", 2488320),         # three sequences, n_ctx_seq padded
    ("full", 2048, 1, 0, "q8_0", "target", 911360),         # quantised K/V: Hadamard matrices beside them
    ("full", 2048, 1, 0, "q4_0", "target", 518144),
    ("full", 2048, 1, 0, "f32", "target", 3188736),
    ("full", 1024, 1, 0, "f16", "mtp", 393216),
    ("split", 1024, 1, 0, "f16", "target", 422912),
    ("split", 3072, 1, 0, "f16", "target", 1209344),
    ("split", 8192, 1, 0, "f16", "target", 3175424),
    ("split", 2048, 1, 2, "f16", "target", 830592),
    ("sparse", 1024, 1, 0, "f16", "target", 864256),
    ("sparse", 3072, 1, 0, "f16", "target", 2437120),
    ("sparse", 8192, 1, 0, "f16", "target", 6369280),
    ("sparse", 2048, 1, 0, "f16", "mtp", 786432),
    ("sparse", 2048, 2, 3, "q4_0", "target", 689152),
    ("wide", 1024, 1, 0, "f16", "target", 1013760),
    ("wide", 3072, 1, 0, "f16", "target", 2586624),
    ("wide", 8192, 1, 0, "f16", "target", 6518784),
    ("wide", 2048, 1, 0, "f16", "mtp", 1572864),
    ("wide", 2048, 2, 3, "f16", "target", 2130688),
    ("wide", 2048, 1, 0, "q8_0", "target", 1161216),
    ("wide", 2048, 1, 0, "q8_0/f16", "target", 1390592),
    ("wide", 2048, 1, 0, "q8_0", "mtp", 933888),
)

# llama-simple -c N (no MTP context, one sequence): "CPU KV buffer size", "CPU RS buffer size" and the indexer's
# "CPU KV buffer size", in MiB as printed
PRINTED = (
    ("full", 1000, "0.50", "0.04", "0.25"), ("full", 3000, "1.50", "0.04", "0.75"),
    ("full", 8000, "4.00", "0.04", "2.00"),
    ("split", 1000, "0.25", "0.03", "0.12"), ("split", 3000, "0.75", "0.03", "0.38"),
    ("split", 8000, "2.00", "0.03", "1.00"),
    ("sparse", 1000, "0.50", "0.07", "0.25"), ("sparse", 3000, "1.50", "0.07", "0.75"),
    ("sparse", 8000, "4.00", "0.07", "2.00"),
)


def manifest() -> dict:
    with open(MANIFEST, encoding="utf-8") as f:
        return json.load(f)


def tiny_geometry(variant: str) -> dict:
    """The planner's geometry of a tiny GGUF, from the manifest's hyperparameters."""
    v = manifest()["variants"]["q4tiny-" + variant]
    full = set(v["full_attention_layers"])
    ple = v.get("ple")
    return {
        "arch": "qwen4exp", "n_layer": v["n_layer"], "n_mtp": v["n_mtp"], "n_ctx_train": v["n_ctx_train"],
        "n_embd": v["n_embd"], "n_vocab": v["n_vocab"], "n_head": v["n_head"], "n_head_kv": v["n_head_kv"],
        "head_k": v["head_dim"], "head_v": v["head_dim"], "n_expert": v["n_expert"],
        "n_expert_used": v["n_expert_used"],
        "kinds": "".join("F" if i in full else "L" for i in range(v["block_count"])),
        "ssm": {"conv": v["ssm_conv_kernel"], "state": v["ssm_state"], "groups": v["ssm_groups"],
                "dt_rank": v["ssm_dt_rank"], "inner": v["ssm_inner"]},
        "hc": v["hc"],
        "indexer": {"heads": v["indexer_heads"], "dim": v["indexer_key_length"], "top_k": v["indexer_top_k"],
                    "kpool": v["compress_ratio"], "row": 2},
        "ple": {"layer": ple["layer"], "ngram": ple["ngram_size"], "heads_per_ngram": ple["heads_per_ngram"],
                "conv": ple["conv_kernel"], "dim": ple["head_dim"]} if ple else None,
    }


def run(script, *args):
    return subprocess.run([sys.executable, script, *args], capture_output=True, text=True, timeout=60)


# ---------------------------------------------------------------------------------------------------------------
# 1. D7

class D7StartingPoints(unittest.TestCase):
    def check_whole(self, s, quant, min_context):
        p = s["plan"]
        self.assertEqual(s["quant"], quant, s["why"])
        self.assertEqual(s["mode"], p["mode"])
        self.assertTrue(p["fits"])
        self.assertGreaterEqual(s["context"], min_context)
        self.assertLessEqual(s["context"], p["max_context"])
        for g in p["gpus"]:
            self.assertEqual(g["experts_per_layer"], 256)
            self.assertGreaterEqual(g["free"], 0)
            self.assertEqual(g["used"] + g["free"], int(g["vram_gib"] * GIB))
        self.assertEqual(p["ram"]["experts"], 0)
        self.assertEqual(p["ram"]["engram"], p["engram_bytes"])     # the n-gram table always in RAM

    def test_one_v100(self):
        s = F.suggest(F.make_hw([32], 64), kv="f16")   # (D7's starting points: measured with the F16 cache)
        self.check_whole(s, "UD-Q4_K_XL", F.CONTEXT_FLOOR)
        self.assertEqual((s["mode"], s["rule"]), ("gpu", 1))      # with the vision tower: 256K beside it
        self.assertEqual(s["plan"]["gpus"][0]["layers"], [0, 39])
        self.assertIn("floor_why", s)
        self.assertEqual(s["floor"], F.CONTEXT_FLOOR)

    def test_the_int8_cache_leaves_room_for_a_bigger_quant(self):
        # (owner, 4 Dec 2026: Q8_0 is the default cache - 11.2 KB a token instead of 21.1 - so the same 256K floor
        #  and the same V100 hold one size more; the F16 cache stays the option)
        q8 = F.suggest(F.make_hw([32], 64))
        f16 = F.suggest(F.make_hw([32], 64), kv="f16")
        self.assertEqual((q8["quant"], f16["quant"]), ("UD-Q5_K_XL", "UD-Q4_K_XL"))
        self.assertEqual(q8["plan"]["kv"], "Q8_0/Q8_0")
        self.assertEqual(f16["plan"]["kv"], "F16/F16")
        for s in (q8, f16):
            self.assertTrue(s["plan"]["fits"])
            self.assertGreaterEqual(s["context"], F.CONTEXT_FLOOR)

    def test_one_v100_without_vision_keeps_the_floor(self):
        s = F.suggest(F.make_hw([32], 64), vision=False, kv="f16")   # D7's rule picks one size up without the tower
        self.check_whole(s, "UD-Q5_K_S", F.CONTEXT_FLOOR)
        self.assertEqual(s["rule"], 1)

    def test_two_and_three_v100s(self):
        for n, ctx in ((2, 524288), (3, 1048576)):
            s = F.suggest(F.make_hw([32] * n, 128), kv="f16")
            self.check_whole(s, "UD-Q8_K_XL", ctx)
            self.assertEqual(s["rule"], 1)
            layers = [g["layers"] for g in s["plan"]["gpus"]]
            self.assertEqual(len(layers), n)
            self.assertEqual(layers[0][0], 0)
            self.assertEqual(layers[-1][1], 39)
            self.assertTrue(all(a[1] + 1 == b[0] for a, b in zip(layers, layers[1:])), layers)
            self.assertGreater(s["plan"]["gpus"][-1]["head"], 0)
            self.assertGreater(s["plan"]["gpus"][0]["vision"], 0)

    def test_192_gb_unified(self):
        s = F.suggest(F.make_hw([(192, "amd")], 192, unified=True), kv="f16")
        self.assertEqual((s["quant"], s["mode"], s["context"]), ("UD-Q8_K_XL", "unified", 1048576))
        self.assertEqual(s["plan"]["ram"]["gpu_kept_free"], (1024 + F.RUNTIME_MIB + F.WORK_MIB) * MIB)
        self.assertEqual(s["plan"]["ram"]["budget"],
                         F.unified_budget(F.make_hw([(192, "amd")], 192, unified=True)))

    def test_b580_with_64_gb(self):
        s = F.suggest(F.make_hw([(12, "intel")], 64), kv="f16")
        p = s["plan"]
        self.assertEqual((s["quant"], s["mode"], s["rule"], s["context"]), ("UD-Q4_K_XL", "gpu+ram", 3, 32768))
        self.assertTrue(p["fits"])
        g = p["gpus"][0]
        self.assertTrue(0 < g["experts_per_layer"] < 256, g["experts_per_layer"])
        self.assertGreater(p["ram"]["experts"], 10 * GIB)
        q = F.load_table()["quants"]["UD-Q4_K_XL"]
        # every routed expert is on the GPU or in RAM; the MTP block's other weights on the GPU
        self.assertEqual(g["experts"] + g["mtp"] + p["ram"]["experts"],
                         sum(e for e, _ in q["layers"]) + sum(q["mtp"]))
        self.assertLessEqual(g["used"], 12 * GIB)
        self.assertGreaterEqual(p["ram"]["free"], 0)

    def test_sizes_the_drivers_report(self):
        cases = (([31.75], 62.5, False, "UD-Q4_K_XL"), ([31.75] * 2, 170, False, "UD-Q8_K_XL"),
                 ([31.75] * 3, 170, False, "UD-Q8_K_XL"), ([(96, "amd")], 178.8, True, "UD-Q8_K_XL"),
                 ([(11.6, "intel")], 62.6, False, "UD-Q4_K_XL"))
        for gpus, ram, unified, quant in cases:
            s = F.suggest(F.make_hw(gpus, ram, unified=unified), kv="f16")   # (D7's F16 starting points)
            self.assertEqual(s["quant"], quant, (gpus, ram, s["why"]))
        self.assertEqual(F.suggest(F.make_hw([(11.6, "intel")], 62.6), kv="f16")["mode"], "gpu+ram")

    def test_main_files_quoted_in_d7(self):
        t = F.load_table()["quants"]
        self.assertEqual(round(sum(s for _, s in t["UD-Q4_K_XL"]["main"]) / 1e9, 1), 24.7)
        self.assertEqual(round(sum(s for _, s in t["UD-Q8_K_XL"]["main"]) / 1e9, 1), 40.5)

    def test_bf16_is_never_suggested(self):
        s = F.suggest(F.make_hw([80] * 4, 512))
        self.assertNotEqual(s["quant"], "BF16")
        self.assertTrue(F.fit(F.make_hw([80] * 4, 512), "BF16")["fits"])


# ---------------------------------------------------------------------------------------------------------------
# 2. cache bytes

class CacheBytes(unittest.TestCase):
    def test_llama_cpp_goldens(self):
        for variant, n_ctx, n_seq, n_rs, kv, which, want in GOLDENS:
            c = F.cache_bytes(tiny_geometry(variant), n_ctx, n_seq, kv, n_rs, mtp=which == "mtp")
            got = c["mtp"] if which == "mtp" else c["target"]
            self.assertEqual(got, want, (variant, n_ctx, n_seq, n_rs, kv, which))

    def test_llama_simple_printed_sizes(self):
        for variant, n_ctx, kv, rs, idx in PRINTED:
            c = F.cache_bytes(tiny_geometry(variant), n_ctx, mtp=False)
            self.assertEqual((f"{c['kv'] / MIB:.2f}", f"{c['recurrent'] / MIB:.2f}", f"{c['indexer'] / MIB:.2f}"),
                             (kv, rs, idx), (variant, n_ctx))
            self.assertEqual(c["n_ctx"], {1000: 1024, 3000: 3072, 8000: 8192}[n_ctx])

    def test_reader_matches_the_manifest(self):
        m = manifest()["variants"]
        found = [v for v in m.values() if os.path.isfile(os.path.join(BENCH, v["file"]))]
        if not found:
            self.skipTest("bench/qwen4moe/q4tiny-*.gguf not generated (tools/qwen4/make_tiny_gguf.py)")
        for v in found:
            path = os.path.join(BENCH, v["file"])
            h = qt.read_gguf_header(path)
            self.assertEqual(h["size"], v["size"])
            self.assertEqual(h["size"], h["data_offset"] + qt.data_end(h["tensors"], h["alignment"]))
            self.assertEqual(len(h["tensors"]), v["n_tensors"])
            if v["n_expert"]:
                self.assertEqual(F.load_model(path)["geometry"], tiny_geometry(v["file"][7:-5]))

    def test_real_model_rates(self):
        g = F.load_table()["geometry"]
        c = F.cache_bytes(g, 262144, 1, "f16", 0, True)
        # 10 full-attention layers: K and V 2 x 256 x 2 heads x 2 B = 2048 B, indexer row 128 x 2 x 2 B = 512 B;
        # the MTP block the same once more: 11 x 2560 = 28160 B per token
        self.assertEqual(c["per_token"], 28160)
        # 30 linear layers: conv rows 3 x 8192 x 4 B + state 128 x 4096 x 4 B; the PLE window 3 x 3 x 4 x 2048 x 4 B
        self.assertEqual(c["per_sequence"], 30 * (3 * 8192 * 4 + 128 * 4096 * 4) + 3 * 3 * 4 * 2048 * 4)
        self.assertEqual(c["per_sequence"], 66158592)
        self.assertEqual(F.cache_bytes(g, 262144, 1, "f16", 3, True)["per_sequence"], 73201664)
        c = F.cache_bytes(g, 1048576, 1, "f16", 3, True)
        self.assertEqual(c["total"], 1048576 * 28160 + 73201664)
        self.assertEqual(F.cache_bytes(g, 131072, 1, "q8_0", 3, True)["rotation"], 5406720)

    def test_engine_layout_rates(self):
        # GPU_DESIGN 2.5: per token and QSA layer K and V 2048 B plus the pooled-key share 128 / 4 x 2 B = 64 B, for 11
        # QSA layers with MTP; per sequence 66.2 MB: the conv windows and states of the 30 linear layers, the PLE
        # history, 11 unfinished pools of 4 raw keys (1 KiB each in F16) and last_h for the trunk and the MTP layer
        g = F.load_table()["geometry"]
        c = F.engine_cache_bytes(g, 262144, 1, "f16", 0, True)
        self.assertEqual(c["per_token"], 11 * 2112)
        self.assertEqual(c["per_token"], 23232)
        self.assertEqual(c["per_sequence"], 66158592 + 11 * 1024 + 2 * 4 * 8192)
        self.assertEqual(c["total"], 262144 * 23232 + c["per_sequence"])
        self.assertEqual(F.engine_cache_bytes(g, 131072, 1, "q8_0", 0, True)["per_token"], 11 * 1122)
        self.assertEqual(F.engine_cache_bytes(g, 131072, 1, "f32", 0, True)["per_token"], 11 * 4224)
        r = F.engine_cache_bytes(g, 262144, 2, "f16", 3, True)
        self.assertEqual(r["restore_points"], 2 * 3 * c["per_sequence"])
        self.assertEqual(r["total"], 2 * 262144 * 23232 + 2 * 4 * c["per_sequence"])
        self.assertEqual(sum(r["layers"]) + r["mtp"], r["total"])
        # the plans use this layout, with llama.cpp's figure beside it
        p = F.fit(F.make_hw([32], 64), "UD-Q4_K_XL", 131072, kv="f16")
        want = F.engine_cache_bytes(g, 131072, 1, "f16", F.RESTORE_POINTS, True)
        self.assertEqual(p["cache"]["total"], want["total"])
        self.assertEqual(p["cache"]["llama_cpp_total"], F.cache_bytes(g, 131072, 1, "f16", F.MTP_DRAFTS, True)["total"])

    def test_per_gpu_accounting(self):
        for hw, ctx in ((F.make_hw([32], 64), 131072), (F.make_hw([32] * 3, 128), 262144),
                        (F.make_hw([(12, "intel")], 64), 32768)):
            p = F.fit(hw, "UD-Q4_K_XL", ctx)
            self.assertTrue(p["fits"], p["why"])
            for g in p["gpus"]:
                self.assertEqual(g["used"], g["trunk"] + g["experts"] + g["head"] + g["mtp"] + g["vision"] +
                                 g["cache"] + g["kept_free"], g)
            self.assertEqual(sum(g["cache"] for g in p["gpus"]), p["cache"]["total"])
            last = p["gpus"][-1]
            self.assertGreater(last["head"], 0)
            self.assertGreaterEqual(last["cache"], p["cache"]["mtp"])
            vis = F.load_table()["mmproj"]["mmproj-F16.gguf"][1] + F.VISION_WORK_MIB * MIB
            self.assertEqual(p["gpus"][0]["vision"], vis)

    def test_context_is_per_sequence(self):
        hw = F.make_hw([32] * 2, 128)
        one = F.fit(hw, "UD-Q4_K_XL", 65536, kv="f16")
        two = F.fit(hw, "UD-Q4_K_XL", 65536, parallel=2, kv="f16")
        self.assertEqual((one["context"], two["context"]), (65536, 65536))
        self.assertEqual((one["cache"]["cells"], two["cache"]["cells"]), (65536, 131072))
        self.assertEqual(two["cache"]["recurrent"], 2 * one["cache"]["recurrent"])
        self.assertLess(two["max_context"], one["max_context"])

    def test_cache_type_whose_block_does_not_divide_the_head(self):
        # llama.cpp refuses this context: "K cache type q4_0 with block size 32 does not divide n_embd_head_k=16"
        g = tiny_geometry("split")
        self.assertEqual(g["head_k"] % 32, 16)
        with self.assertRaisesRegex(ValueError, "block size 32 does not divide the head size 16"):
            F.cache_bytes(g, 2048, 2, "q4_0", 3)
        with self.assertRaisesRegex(ValueError, "V cache type Q4_0"):
            F.cache_bytes(g, 2048, 1, "f16/q4_0")
        self.assertGreater(F.cache_bytes(g, 2048, 1, "f16")["total"], 0)

    def test_cache_types(self):
        self.assertEqual(F.kv_types("k8v4"), ("Q8_0", "Q4_0"))
        self.assertEqual(F.kv_types("q8_0/f16"), ("Q8_0", "F16"))
        self.assertEqual(F.kv_types("int8"), ("Q8_0", "Q8_0"))      # (the setup's name for Q8_0)
        self.assertEqual(F.kv_types(("q4_0", "q4_0")), ("Q4_0", "Q4_0"))
        hw = F.make_hw([32], 64)
        self.assertGreater(F.fit(hw, "UD-Q4_K_XL", kv="q8_0")["max_context"],
                           F.fit(hw, "UD-Q4_K_XL", kv="f16")["max_context"])


# ---------------------------------------------------------------------------------------------------------------
# 3. edge cases

class EdgeCases(unittest.TestCase):
    def test_cpu_only(self):
        hw = F.make_hw([], 64)
        s = F.suggest(hw)
        self.assertEqual((s["quant"], s["mode"], s["rule"]), ("UD-Q4_K_XL", "cpu", 5))
        p = F.fit(hw, "UD-Q4_K_XL", 32768)
        self.assertTrue(p["fits"])
        self.assertEqual((p["mode"], p["gpus"]), ("cpu", []))
        r = p["ram"]
        self.assertEqual(r["used"] + r["free"], r["total"])
        self.assertEqual(r["experts"] + r["token_embd"], p["main_bytes"])   # (every weight in the RAM)
        s = F.suggest(F.make_hw([], 32))
        self.assertEqual(s["rule"], 5)
        self.assertNotEqual(s["quant"], "UD-Q4_K_XL")              # a smaller quant on 32 GiB

    def test_gpu_too_small_for_the_trunk(self):
        p = F.fit(F.make_hw([2], 64), "UD-Q4_K_XL")
        self.assertEqual(p["mode"], "cpu")
        self.assertTrue(any("cannot hold the trunk" in n for n in p["notes"]), p["notes"])
        self.assertEqual(F.suggest(F.make_hw([2], 64))["rule"], 5)
        p = F.fit(F.make_hw([2], 24), "UD-Q4_K_XL")
        self.assertFalse(p["fits"])                     # (not in the memory: the drive, never refused)
        self.assertEqual((p["mode"], p["hosted"]), ("drive", "cpu"))
        self.assertGreater(p["ssd_bytes"], 0)
        self.assertIn("read from the drive", p["why"])
        self.assertEqual(run(FIT, "--gpu", "2", "--ram", "24", "--quant", "UD-Q4_K_XL").returncode, 0)

    def test_gpu_smaller_than_its_reserve(self):
        p = F.fit(F.make_hw([(3, "amd"), (32, "amd")], 64), "UD-Q4_K_XL")
        self.assertEqual(p["mode"], "gpu")
        self.assertTrue(p["gpus"][0]["unused"])
        self.assertEqual(p["gpus"][1]["layers"], [0, 39])
        self.assertTrue(any("not used" in n for n in p["notes"]), p["notes"])
        self.assertTrue(any("not used" in line for line in F.describe(p)))

    def test_too_little_ram(self):
        # (owner, 4 Dec 2026: never refused - the quant runs from the drive, slower; the smallest is the fastest there,
        #  the drive reading it as it goes)
        s = F.suggest(F.make_hw([32], 16))
        self.assertEqual((s["quant"], s["mode"], s["rule"]), ("UD-IQ1_S", "drive", 7))
        self.assertIn("drive", s["why"])
        self.assertFalse(s["plan"]["fits"])
        self.assertTrue(s["plan"]["runs"])

    def test_unknown_quant(self):
        with self.assertRaises(ValueError):
            F.fit(F.make_hw([32], 64), "UD-Q9_K_XXL")
        r = run(FIT, "--gpu", "32", "--ram", "64", "--quant", "UD-Q9_K_XXL")
        self.assertEqual(r.returncode, 2)
        self.assertIn("unknown quant", r.stderr)

    def test_context_bounds(self):
        hw = F.make_hw([32], 64)
        with self.assertRaises(ValueError):
            F.fit(hw, "UD-Q4_K_XL", 2 * F.MAX_CONTEXT)
        self.assertEqual(run(FIT, "--gpu", "32", "--ram", "64", "--context", "2000000").returncode, 2)
        self.assertEqual(F.fit(hw, "UD-Q4_K_XL", 1000)["context"], 1024)

    def test_context_that_does_not_fit(self):
        p = F.fit(F.make_hw([24], 32), "UD-Q4_K_XL", F.MAX_CONTEXT)
        self.assertFalse(p["fits"])
        self.assertEqual(p["mode"], "drive")
        self.assertIn("at 1048576", p["why"])
        self.assertIn("read from the drive", p["why"])
        p = F.fit(F.make_hw([(12, "intel")], 32), "UD-Q8_K_XL", 65536)     # experts beyond the RAM: the drive
        self.assertFalse(p["fits"])
        self.assertEqual((p["mode"], p["hosted"]), ("drive", "gpu+ram"))
        self.assertGreater(p["ssd_bytes"], 0)
        self.assertEqual(p["ram"]["free"], 0)
        r = run(FIT, "--gpu", "24", "--ram", "32", "--quant", "UD-Q4_K_XL", "--context", "1048576")
        self.assertEqual(r.returncode, 0)               # (it runs from the drive: not an error)

    def test_reserves(self):
        self.assertEqual(F.make_hw([(16, "amd")])["gpus"][0]["reserve_mib"], 3072)
        self.assertEqual(F.make_hw([(96, "amd")], 192, unified=True)["gpus"][0]["reserve_mib"], 1024)
        self.assertEqual(F.make_hw([(96, "amd")], 192, unified=True, os_name="windows")["gpus"][0]["reserve_mib"], 3072)
        self.assertEqual(F.make_hw([(12, "intel"), 32])["gpus"][1]["reserve_mib"], 0)
        self.assertEqual(F.make_hw([32], reserve_mib=2048)["gpus"][0]["reserve_mib"], 2048)
        self.assertEqual(F.ram_margin(64), 8 * GIB)
        self.assertEqual(F.ram_margin(192), int(19.2 * GIB))

    def test_unified_pool(self):
        self.assertEqual(F.unified_pool(F.make_hw([(96, "amd")], 192, unified=True)), 192 * GIB)
        self.assertEqual(F.unified_pool(F.make_hw([(96, "amd")], 96, unified=True, os_name="windows")), 192 * GIB)

    def test_unified_budget_is_one_pool_and_one_copy(self):
        # (owner, 4 Dec 2026: an integrated-memory PC's budget is min(the GPU's free memory, the RAM free less
        #  max(8 GiB, 8% of the RAM)) - the experts exist once)
        self.assertEqual(F.apu_margin(64), 8 * GIB)
        self.assertEqual(F.apu_margin(192), int(0.08 * 192 * GIB))
        apu = F.make_hw([(192, "amd")], 192, unified=True)
        self.assertEqual(F.unified_budget(apu),
                         min(int(192 * GIB) - (1024 + F.RUNTIME_MIB + F.WORK_MIB) * MIB,
                             int(192 * GIB) - F.apu_margin(192)))
        self.assertEqual(F.unified_budget(apu), int(192 * GIB) - F.apu_margin(192))   # (the RAM side is smaller)
        win = F.make_hw([(96, "amd")], 96, unified=True, os_name="windows")   # carve-out + RAM: still one copy
        self.assertEqual(F.unified_budget(win), min(int(96 * GIB) - (3072 + F.RUNTIME_MIB + F.WORK_MIB) * MIB,
                                                   int(96 * GIB) - F.apu_margin(96)))
        self.assertEqual(F.unified_budget(win), int(96 * GIB) - 8 * GIB)      # (max(8 GiB, 8% of 96) is 8)
        self.assertLess(F.unified_budget(win), F.unified_pool(win) - F.ram_margin(96))   # (not 96 + 96)
        p = F.fit(apu, "UD-Q8_K_XL", 262144)
        self.assertEqual(p["mode"], "unified")
        r = p["ram"]
        self.assertEqual(r["experts"] + r["token_embd"] + r["engram"] + r["cache"] + r["vision"] + r["host"] +
                         r["gpu_kept_free"] + r["kept_free"], r["used"])      # (every byte reported once)
        self.assertEqual(r["used"] + r["free"], r["total"])                 # (one margin, not two)
        self.assertLessEqual(r["used"], F.unified_budget(apu) + r["kept_free"])

    def test_maya_pc_record(self):
        hw = F.hw_from_pc({"backend": "hip", "gpus": [{"vram_gb": 96, "name": "AMD Radeon(TM) 8060S Graphics",
                                                        "arch": "gfx1151"}]}, 192, os_name="linux")
        self.assertTrue(hw["unified"])
        self.assertEqual((hw["gpus"][0]["vendor"], hw["gpus"][0]["reserve_mib"]), ("amd", 1024))
        hw = F.hw_from_pc({"backend": "cuda", "gpus": [{"vram_gb": 31.75, "arch": "70"}] * 3}, 183, os_name="linux")
        self.assertEqual((hw["unified"], len(hw["gpus"]), hw["gpus"][2]["vendor"]), (False, 3, "nvidia"))
        self.assertEqual(F.suggest(hw)["quant"], "UD-Q8_K_XL")

    def test_gguf_path(self):
        path = os.path.join(BENCH, "q4tiny-full.gguf")
        if not os.path.isfile(path):
            self.skipTest("bench/qwen4moe/q4tiny-full.gguf not generated")
        p = F.fit(F.make_hw([4], 16), path, 4096, vision=False)
        self.assertTrue(p["fits"])
        self.assertEqual(p["quant"], "q4tiny-full.gguf")
        self.assertEqual(p["cache"]["n_ctx"], 4096)


# ---------------------------------------------------------------------------------------------------------------
# 3b. the owner's decisions of 4 Dec 2026 (drive mode, the int8 cache, the context menu, the APU budget)

class OwnerDecisions4Dec(unittest.TestCase):
    def test_no_quant_is_ever_refused_as_too_big(self):
        # (1) a quant that fits neither the VRAM nor the RAM is offered in "drive" mode - slower, never blocked
        tiny = F.make_hw([4], 8)
        for q in F.quants(F.load_table()):
            p = F.fit(tiny, q, 32768)
            self.assertTrue(p["runs"], q)
            self.assertIsNotNone(p["mode"], q)
            text = " ".join(F.describe(p)).lower()
            self.assertNotIn("too big", text, q)
            self.assertNotIn("does not fit", text, q)
            if not p["fits"]:
                self.assertEqual(p["mode"], "drive", q)
                self.assertGreater(p["ssd_bytes"], 0, q)
                self.assertIn("read from the drive", p["why"], q)
                self.assertIn("drive", p["mode_name"], q)

    def test_the_verdict_names_the_mode_and_a_rough_speed(self):
        cases = ((F.make_hw([32], 64), "UD-Q4_K_XL", 131072, "gpu", "resident", "the fastest"),
                 (F.make_hw([(12, "intel")], 64), "UD-Q4_K_XL", 32768, "gpu+ram", "hybrid", "RAM"),
                 (F.make_hw([], 64), "UD-Q4_K_XL", 32768, "cpu", "resident", "CPU"),
                 (F.make_hw([(192, "amd")], 192, unified=True), "UD-Q8_K_XL", 262144, "unified", "unified memory",
                  "one pool"),
                 (F.make_hw([8], 8), "UD-Q8_K_XL", 32768, "drive", "drive", "slower"))
        for hw, q, ctx, mode, name, word in cases:
            p = F.fit(hw, q, ctx)
            self.assertEqual((p["mode"], p["mode_name"]), (mode, name), q)
            self.assertIn(word, p["speed"], (q, p["speed"]))
            self.assertIn(name, " ".join(F.describe(p)))

    def test_the_context_menu_runs_to_1m_with_the_memory_each_needs(self):
        # (2) 8K, 32K, 64K, 128K (default), 256K, 512K, 1M - the model's native 1,048,576
        self.assertEqual(F.CONTEXTS, (8192, 32768, 65536, 131072, 262144, 524288, 1048576))
        self.assertEqual(F.DEFAULT_CONTEXT, 131072)
        hw = F.make_hw([32], 64)
        rows = F.context_rows(hw, "UD-Q4_K_XL")
        self.assertEqual([r["context"] for r in rows], list(F.CONTEXTS))
        self.assertEqual(len(rows), 7)
        sizes = [r["cache_bytes"] for r in rows]
        self.assertEqual(sizes, sorted(sizes))
        self.assertGreater(sizes[-1], 10 * sizes[0])
        # the owner's arithmetic: 10 attention layers x 2 KV heads x 256 x 2 (K and V) x the format, plus the
        # indexer's keys and the fixed DeltaNet state (GPU_DESIGN 2.5; the CPU backend's count)
        g = F.load_table()["geometry"]
        self.assertEqual(F.engine_cache_bytes(g, 8192, 1, "q8", 0, False)["per_token"], 10 * 1122)
        self.assertEqual(F.engine_cache_bytes(g, 8192, 1, "f16", 0, False)["per_token"], 10 * 2112)
        self.assertEqual(F.engine_cache_bytes(g, 8192, 1, "q8", 0, True)["per_token"], 11 * 1122)
        self.assertEqual(rows[0]["cache_bytes"],
                         F.engine_cache_bytes(g, 8192, 1, "q8", F.RESTORE_POINTS, True)["total"])
        self.assertEqual(rows[0]["cache_per_token"], 11 * 1122)   # (the menu shows the Q8_0 default)
        self.assertEqual(rows[3]["mode"], "gpu")                  # (the 128K default: every weight on the GPU)
        self.assertEqual(rows[3]["mode_name"], "resident")
        for r in rows:
            self.assertIn(r["mode"], ("gpu", "gpu+ram", "unified", "cpu", "drive"))
            self.assertTrue(r["speed"])

    def test_the_cache_moves_to_ram_only_from_64k_up(self):
        # (2, last part) the cache may move to RAM from 64K up: the VRAM it frees is the experts' - never below
        hw = F.make_hw([(12, "intel")], 64)
        model, opts = F.load_model("UD-Q4_K_XL"), F._opts()
        forced = F._place(model, hw, 32768, "gpu+ram", opts, cache_ram=True)
        self.assertIsNotNone(forced)
        self.assertEqual(forced["cache_in_ram"], 0)          # (asked for below 64K: refused by the rule)
        small = F.fit(hw, "UD-Q4_K_XL", 65536)
        big = F.fit(hw, "UD-Q4_K_XL", 1048576)
        self.assertEqual(small["cache_in_ram"], 0)
        self.assertGreater(big["cache_in_ram"], 0)
        self.assertEqual(big["cache_in_ram"], big["cache"]["total"])
        self.assertGreater(big["gpus"][0]["experts_per_layer"],
                           F.fit(hw, "UD-Q4_K_XL", 131072)["gpus"][0]["experts_per_layer"])  # (more experts in VRAM)
        self.assertTrue(any("lives in RAM" in n for n in big["notes"]), big["notes"])

    def test_the_apu_budget_and_ling_are_not_touched(self):
        # (3) an integrated-memory PC: min(GPU free, the RAM free less max(8 GiB, 8% of the RAM)), one copy
        hw = F.make_hw([(192, "amd")], 192, unified=True)
        self.assertEqual(F.apu_margin(192), int(0.08 * 192 * GIB))
        self.assertEqual(F.ram_margin(192), int(0.10 * 192 * GIB))     # (the discrete rule is not changed)
        budget = F.unified_budget(hw)
        g = hw["gpus"][0]
        self.assertEqual(budget, min(int(192 * GIB) - (g["reserve_mib"] + F.RUNTIME_MIB + F.WORK_MIB) * MIB,
                                     int(192 * GIB) - F.apu_margin(192)))
        self.assertNotEqual(budget, F.unified_pool(hw) - F.ram_margin(192))   # (not the old two-figure pool)

    def test_the_largest_context_counts_the_cache_in_ram(self):
        # (review, 4 Dec 2026: the reported maximum stopped at the VRAM-only figure, 601856, while a 1M context fit
        #  with the cache in RAM - the forced context and the maximum disagreed)
        hw = F.make_hw([12], 64)
        forced = F.fit(hw, "UD-Q4_K_XL", F.MAX_CONTEXT)
        self.assertEqual(forced["mode"], "gpu+ram")
        self.assertGreater(forced["cache_in_ram"], 0)
        self.assertTrue(forced["fits"])
        auto = F.fit(hw, "UD-Q4_K_XL")
        self.assertEqual(auto["context"], F.PARTIAL_CONTEXT)            # (hybrid plans 32K by design)
        self.assertEqual(auto["max_context"], forced["max_context"])    # (and reports the same ceiling)
        self.assertGreaterEqual(auto["max_context"], F.MAX_CONTEXT)
        self.assertIn(f"largest that fits: {F.MAX_CONTEXT}", " ".join(F.describe(auto)))

    def test_the_ram_block_reports_what_the_ram_holds(self):
        # (6) on the CPU with less RAM than the model: only what the RAM holds is listed, the drive reads the rest
        p = F.fit(F.make_hw([4], 8), "UD-Q4_K_XL", 32768)
        self.assertEqual(p["mode"], "drive")
        r = p["ram"]
        self.assertNotIn("weights", r)
        self.assertEqual(r["used"] + r["free"], r["total"])
        self.assertEqual(sum(r[k] for k in ("host", "engram", "token_embd", "cache", "experts", "vision")),
                         r["used"] - r["kept_free"])
        self.assertGreater(p["ssd_bytes"], 0)
        self.assertIn("is larger than the RAM", " ".join(p["notes"]))
        # (7) a unified PC's used + free is its RAM, not more (one margin, not two)
        q = F.fit(F.make_hw([(192, "amd")], 192, unified=True), "UD-Q8_K_XL", 262144)
        self.assertEqual(q["ram"]["used"] + q["ram"]["free"], q["ram"]["total"])
        self.assertLessEqual(q["ram"]["used"], F.unified_budget(F.make_hw([(192, "amd")], 192, unified=True)) +
                             q["ram"]["kept_free"])

    def test_a_cuda_unified_pc_is_one_pool(self):
        # (2) a DGX Spark or a Jetson: setup.py marks it unified_memory and sets vram_gb to the whole RAM - one pool
        hw = F.hw_from_pc({"backend": "cuda", "gpus": [{"vram_gb": 121, "name": "NVIDIA GB10",
                                                        "unified_memory": True}]}, 121)
        self.assertTrue(hw["unified"])
        self.assertEqual(F.fit(hw, "UD-Q4_K_XL", 131072)["mode"], "unified")
        small = F.hw_from_pc({"backend": "cuda", "gpus": [{"vram_gb": 32, "name": "Jetson AGX",
                                                           "unified_memory": True}]}, 32)
        self.assertTrue(small["unified"])
        self.assertEqual(F.fit(small, "UD-Q4_K_XL", 131072)["mode"], "drive")   # (the one pool cannot hold it)
        self.assertTrue(F.is_unified({"unified_memory": True, "name": "NVIDIA GB10"}))


# ---------------------------------------------------------------------------------------------------------------
# 4. the quant table

class QuantTable(unittest.TestCase):
    def setUp(self):
        with open(qt.TABLE, encoding="utf-8") as f:
            self.text = f.read()
        self.table = json.loads(self.text)

    def test_regenerates_byte_identically(self):
        self.assertEqual(qt.dumps_table(qt.derive(self.table["source"])), self.text)
        r = run(MAKE_TABLE, "--check", qt.TABLE)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_rebuilt_from_the_header_dumps(self):
        heads, listing = os.environ.get("QWEN4_HEADS"), os.environ.get("QWEN4_LISTING")
        if not (heads and listing):
            self.skipTest("set QWEN4_HEADS and QWEN4_LISTING to rebuild the table from the 55 header dumps")
        with open(listing, encoding="utf-8") as f:
            src = qt.source_from_dumps(qt.load_dumps(heads), json.load(f))
        self.assertEqual(qt.dumps_table(qt.derive(src)), self.text)

    def test_contents(self):
        t = self.table
        self.assertLess(len(self.text.encode()), 200 * 1024)
        self.assertEqual(len(t["quants"]), 27)
        self.assertEqual(len(t["source"]["files"]), 59)
        self.assertEqual(sorted(t["mmproj"]), ["mmproj-BF16.gguf", "mmproj-F16.gguf", "mmproj-F32.gguf"])
        self.assertIn("command", t["source"])
        self.assertEqual(F.quants()[0], "UD-IQ1_S")
        self.assertEqual(F.quants()[-1], "BF16")
        g = t["geometry"]
        self.assertEqual((g["n_layer"], g["n_mtp"], g["kinds"].count("F"), g["n_expert"]), (40, 1, 11, 256))
        for name, q in t["quants"].items():
            self.assertLessEqual(q["main_bytes"], sum(s for _, s in q["main"]), name)
            self.assertEqual(len(q["layers"]), 40, name)
            parts = (q["token_embd"][0] + q["output"] + sum(e + o for e, o in q["layers"]) + sum(q["mtp"]))
            self.assertEqual(parts, q["main_bytes"], name)
            self.assertLessEqual(q["engram_bytes"], q["engram"][1], name)

    # The 23 unsloth quants + 4 ISTA-DASLab GSQ-RCO quants, every one selectable.
    ALL_QUANTS = ("BF16", "GSQ-RCO-IQ2_S", "GSQ-RCO-IQ3_S", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-Q2_K_XL", "Q8_0", "UD-IQ1_M",
                  "UD-IQ1_S", "UD-IQ2_M", "UD-IQ2_S", "UD-IQ2_XS", "UD-IQ2_XXS", "UD-IQ3_S", "UD-IQ3_XXS", "UD-IQ4_NL",
                  "UD-IQ4_XS", "UD-Q2_K_XL", "UD-Q3_K_XL", "UD-Q4_K_M", "UD-Q4_K_S", "UD-Q4_K_XL", "UD-Q5_K_M",
                  "UD-Q5_K_S", "UD-Q5_K_XL", "UD-Q6_K", "UD-Q6_K_XL", "UD-Q8_K_XL")

    def test_every_quant_is_selectable(self):
        self.assertEqual(sorted(F.quants()), sorted(self.ALL_QUANTS))
        hw = F.make_hw([32] * 3, 183)
        for q in self.ALL_QUANTS:
            with self.subTest(quant=q):
                p = F.fit(hw, q)
                self.assertTrue(p["fits"], p["why"])
                self.assertEqual(p["quant"], q)
                main = self.table["quants"][q]["main"]
                self.assertEqual(p["main_file_bytes"], sum(n for _, n in main))
                prefix = f"Qwen4-35B-A3B-{q}-" if q.startswith("GSQ-RCO-") else f"{q}/Qwen4-35B-A3B-{q}-"
                self.assertTrue(all(f.startswith(prefix) for f, _ in main), main)
        r = run(FIT, "--gpu", "32", "--gpu", "32", "--gpu", "32", "--ram", "183", "--quant", "UD-IQ1_S", "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)["quant"], "UD-IQ1_S")

    def test_cli(self):
        r = run(FIT, "--gpu", "32", "--gpu", "32", "--ram", "128", "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        d = json.loads(r.stdout)
        self.assertEqual((d["quant"], d["rule"]), ("UD-Q8_K_XL", 1))
        r = run(FIT, "--gpu", "12:intel", "--ram", "64")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("UD-Q4_K_XL", r.stdout.splitlines()[0])
        self.assertIn("per layer stay on the GPU", r.stdout)

    def test_fast(self):
        t = time.monotonic()
        for hw in (F.make_hw([32], 64), F.make_hw([32] * 3, 183), F.make_hw([(12, "intel")], 64), F.make_hw([], 64)):
            F.suggest(hw)
        self.assertLess(time.monotonic() - t, 3.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
