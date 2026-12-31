// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// test_track3b_nc_ik2.cpp - CPU unit tests for Track 3B (v1.2.43 NemoChonk & ik2 helpers/policies).

#include "src/exec/nc_ik2_v1243_helpers.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

static int g_fail = 0;

static void check(bool ok, const char *msg) {
    if (!ok) {
        ++g_fail;
        std::printf("  FAIL  %s\n", msg);
    } else {
        std::printf("  PASS  %s\n", msg);
    }
}

}  // namespace

int main() {
    using namespace maya::v1243;
    std::printf("=== Track 3B: v1.2.43 NemoChonk & ik2 Host Helpers Unit Tests ===\n");

    // 1. MAYA_NC_LOOKUP_JSON (efe03544)
    {
        const std::string context =
            "def greet(name):\n    print(\"Hello, \" + name)\n    return True\n";
        const std::string tail = "def greet(name):\\n    print(\\\"Hello, ";
        const std::string prop = nc_lookup_json_propose(context, tail, 12u, 64u);
        check(prop == "\\\" + name)\\n    return True\\n",
              "NC MAYA_NC_LOOKUP_JSON matches escaped JSON string tail against plain text and re-escapes continuation");

        bool trailing_bs = false;
        const std::string u = nc_json_unescape_fragment("abc\\", &trailing_bs);
        check(trailing_bs && u == "abc",
              "NC MAYA_NC_LOOKUP_JSON detects incomplete trailing backslash without false match");
        check(nc_lookup_json_propose(context, "def greet(name):\\", 12u, 64u).empty(),
              "NC MAYA_NC_LOOKUP_JSON returns empty on trailing backslash");
    }

    // 2. MAYA_NC_THINK_OFF (#1989) & preserve_thinking / clear_thinking (#1993)
    {
        const auto c1 = nc_resolve_thinking_config(false, false, true, true);
        check(c1.think_off && c1.clear_thinking && !c1.preserve_thinking,
              "NC #1989/#1993: MAYA_NC_THINK_OFF=1 + clear_thinking resolved cleanly");

        const auto c2 = nc_resolve_thinking_config(false, true, true, false);
        check(!c2.think_off && c2.preserve_thinking && !c2.clear_thinking,
              "NC #1993: preserve_thinking takes precedence when explicitly requested");

        const std::string hist = "<think>internal chain of thought</think>\nFinal answer.";
        check(nc_strip_thinking_blocks(hist) == "Final answer.",
              "NC #1993: nc_strip_thinking_blocks cleanly removes <think>...</think> spans");
    }

    // 3. #2235 streamed tool-call {} empty arguments sanitizer
    {
        check(nc_sanitize_tool_call_args("") == "{}", "NC #2235: empty tool args -> {}");
        check(nc_sanitize_tool_call_args("   \n\t ") == "{}", "NC #2235: whitespace-only tool args -> {}");
        check(nc_sanitize_tool_call_args(" {\"path\": \"a.txt\"} ") == "{\"path\": \"a.txt\"}",
              "NC #2235: non-empty JSON tool args preserved");
    }

    // 4. MAYA_NC_RESERVE_COVERS_EXTERNAL (f16c900e)
    {
        const uint64_t gb = 1ull << 30;
        check(nc_effective_reserve_bytes(4 * gb, 1 * gb, true) == 3 * gb,
              "NC f16c900e: external VRAM deducted from reserve when covers_external=true");
        check(nc_effective_reserve_bytes(2 * gb, 5 * gb, true) == 0ull,
              "NC f16c900e: external VRAM > reserve clamps cleanly to 0");
        check(nc_effective_reserve_bytes(4 * gb, 1 * gb, false) == 4 * gb,
              "NC f16c900e: reserve untouched when covers_external=false");

        const auto flags = nc_parse_gpu_flag_list("1, 0, true, false", 4);
        check(flags.size() == 4 && flags[0] && !flags[1] && flags[2] && !flags[3],
              "NC f16c900e: nc_parse_gpu_flag_list parses per-GPU CSV flags");
    }

    // 5. MSVC-safe CPU MXFP4 next-band prefetch (f52dc2e4 + 235a8593)
    {
        std::vector<uint8_t> buf(4096, 0x5au);
        nc_prefetch_band(buf.data(), buf.size(), 128u);
        check(buf[0] == 0x5au, "NC f52dc2e4/235a8593: cross-platform nc_prefetch_band runs safely");
    }

    // 6. ik2 IK2_CAPE_POOL & IK2_CASE_SKIP policy guards
    {
        check(ik2_allow_cape_pool(64, 128, 128, 8, false, false, false),
              "ik2 CAPE_POOL: allowed for single-GPU prefill (16<=T<=4096, K<pool<E)");
        check(!ik2_allow_cape_pool(64, 15, 128, 8, false, false, false),
              "ik2 CAPE_POOL: blocked for T < 16");
        check(!ik2_allow_cape_pool(64, 4097, 128, 8, false, false, false),
              "ik2 CAPE_POOL: blocked for T > 4096");
        check(!ik2_allow_cape_pool(8, 128, 128, 8, false, false, false),
              "ik2 CAPE_POOL: blocked for pool_size <= K");
        check(!ik2_allow_cape_pool(64, 128, 128, 8, false, true, false),
              "ik2 CAPE_POOL: blocked on multi-GPU");
        check(ik2_clamp_case_skip(0, 8) == 0 && ik2_clamp_case_skip(2, 8) == 2 && ik2_clamp_case_skip(12, 8) == 7,
              "ik2 CASE_SKIP: clamps to [0, K-1] so at least 1 expert survives");
    }

    // 7. ik2 MAYA_IK2_PROFIMOE policy & env parser guards (arXiv:2612.38535)
    {
        check(ik2_parse_profimoe_drop(nullptr) == 0 && ik2_parse_profimoe_drop("") == 0 &&
                  ik2_parse_profimoe_drop("0") == 0 && ik2_parse_profimoe_drop("-1") == 0 &&
                  ik2_parse_profimoe_drop("5") == 0 && ik2_parse_profimoe_drop("off") == 0,
              "ik2 PROFIMOE: disabled for unset/0/negative/out-of-range/non-numeric");
        check(ik2_parse_profimoe_drop("1") == 2 && ik2_parse_profimoe_drop("2") == 2 &&
                  ik2_parse_profimoe_drop("3") == 3 && ik2_parse_profimoe_drop("4") == 4,
              "ik2 PROFIMOE: maps 1 -> drop 2 (paper default) and 2..4 -> direct drop count");
        check(ik2_resolve_profimoe_drop(2, 8) == 2 && ik2_resolve_profimoe_drop(4, 8) == 4 &&
                  ik2_resolve_profimoe_drop(2, 6) == 0 && ik2_resolve_profimoe_drop(5, 8) == 0,
              "ik2 PROFIMOE: resolves drop count only for K=8 and 1..4");
        check(ik2_allow_profimoe(2, 0, 1, 128, 8, false),
              "ik2 PROFIMOE: allowed for decode (T=1, E<=128, K=8, case_skip=0, non-repeatable)");
        check(!ik2_allow_profimoe(2, 1, 1, 128, 8, false),
              "ik2 PROFIMOE: deferred when IK2_CASE_SKIP is active");
        check(!ik2_allow_profimoe(2, 0, 1, 128, 8, true),
              "ik2 PROFIMOE: blocked under --repeatable");
        check(!ik2_allow_profimoe(2, 0, 4, 128, 8, false),
              "ik2 PROFIMOE: blocked for prefill / multi-token T > 1");
        check(!ik2_allow_profimoe(2, 0, 1, 128, 6, false),
              "ik2 PROFIMOE: blocked when K != 8");
    }

    std::printf("=== Result: %s (failures=%d) ===\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
