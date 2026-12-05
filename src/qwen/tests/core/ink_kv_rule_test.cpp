// Unit test of the ONE `--kv auto` rule (strata/core/ink_kv_rule.hpp): FP8 by default on CUDA, the 0.2.23 rule on HIP (FP16; FP8 from 16 slots on a card of 36 GiB or less), FP16 on Metal,
// FP16 where a backend has no FP8, K8V8 / K8V4 never by the rule, and the start-up line.
#include <cstdio>
#include <string>

#include "maya/qwen/core/ink_kv_rule.hpp"

using namespace maya::qwen::core;

#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); return 1; } } while (0)

static const unsigned long long GiB = 1ull << 30;

// the backends' inputs, as they build them
static InkKvAutoIn cuda(int par, double gib) {
    InkKvAutoIn in; in.parallel = par; in.vram_bytes = (unsigned long long)(gib * (double)GiB);
    return in;                                       // fp8_by_default stays true
}
static InkKvAutoIn hip(int par, double gib) {
    InkKvAutoIn in; in.parallel = par; in.vram_bytes = (unsigned long long)(gib * (double)GiB);   // effective_total_bytes, also for the unified pools (as 0.2.23)
    in.fp8_by_default = false; in.fp8_from_slots = kKvManySlots; in.fp8_slots_card_cap = kKvManySlotsCardBytes;
    in.fp16_why = "AMD default: FP16 (FP8 from 16 slots on a card of 36 GiB or less)";
    return in;
}
static InkKvAutoIn mac(int par, bool m5_fp8) {
    InkKvAutoIn in; in.parallel = par; in.has_fp8 = m5_fp8; in.fp8_by_default = false;
    in.fp16_why = "Mac default"; in.no_fp8_why = "Mac default";
    return in;
}

int main() {
    // CUDA: FP8 on every card and slot count
    for (int p : {1, 2, 4, 8, 15, 16, 32, 64})
        for (double g : {4.0, 8.0, 12.0, 15.99, 16.0, 24.0, 32.0, 48.0, 96.0}) {
            const InkKvAutoOut o = ink_kv_auto_rule(cuda(p, g));
            CHECK(o.kind == InkKvKind::FP8 && o.why == "default");
        }
    // HIP: FP16 by default, with its sentence
    {
        const InkKvAutoOut o = ink_kv_auto_rule(hip(1, 31.84));
        CHECK(o.kind == InkKvKind::FP16 && o.why.find("AMD default") != std::string::npos);
        CHECK(ink_kv_auto_rule(hip(15, 16.0)).kind == InkKvKind::FP16);
        CHECK(ink_kv_auto_rule(hip(4, 12.0)).kind == InkKvKind::FP16);
        CHECK(ink_kv_auto_rule(hip(1, 96.0)).kind == InkKvKind::FP16);
    }
    // HIP: FP8 from 16 slots on a card of 36 GiB or less (the 0.2.23 rule), not on a bigger card
    {
        const InkKvAutoOut o = ink_kv_auto_rule(hip(16, 31.84));
        CHECK(o.kind == InkKvKind::FP8 && o.why == "--parallel 16 >= 16");
        CHECK(ink_kv_auto_rule(hip(64, 16.0)).kind == InkKvKind::FP8);
        CHECK(ink_kv_auto_rule(hip(32, 36.0)).kind == InkKvKind::FP8);
        CHECK(ink_kv_auto_rule(hip(32, 36.5)).kind == InkKvKind::FP16);
        CHECK(ink_kv_auto_rule(hip(32, 96.0)).kind == InkKvKind::FP16);
        CHECK(ink_kv_auto_rule(hip(32, 0.0)).kind == InkKvKind::FP8);          // memory unknown (0): the card clause does not apply
    }
    // Metal: FP16 at every slot count (FP8 is --kv fp8); the M5 Max fast set that picked FP8 by itself keeps it
    {
        for (int p : {1, 8, 16, 64}) {
            const InkKvAutoOut o = ink_kv_auto_rule(mac(p, false));
            CHECK(o.kind == InkKvKind::FP16 && o.why == "Mac default");
        }
        CHECK(ink_kv_auto_rule(mac(1, true)).kind == InkKvKind::FP16);       // the rule alone says FP16: the M5 Max set is the runner's own, said by the backend
    }
    // a backend that cannot store FP8: FP16 with its own sentence; none of the settings changes that
    {
        InkKvAutoIn in; in.has_fp8 = false; in.parallel = 64;
        CHECK(ink_kv_auto_rule(in).kind == InkKvKind::FP16 && ink_kv_auto_rule(in).why == "FP8 K/V is not available on this backend");
        in.no_fp8_why = nullptr;
        CHECK(ink_kv_auto_rule(in).kind == InkKvKind::FP16 && !ink_kv_auto_rule(in).why.empty());
    }
    // K8V8 and K8V4 are never the rule's answer
    for (int p : {1, 4, 16, 64})
        for (int variant = 0; variant < 3; ++variant) {
            const InkKvAutoIn in = variant == 0 ? cuda(p, 12.0) : variant == 1 ? hip(p, 16.0) : mac(p, false);
            const InkKvKind k = ink_kv_auto_rule(in).kind;
            CHECK(k != InkKvKind::K8V8 && k != InkKvKind::K8V4);
        }
    // the names are the --kv words
    CHECK(std::string(ink_kv_kind_name(InkKvKind::FP16)) == "fp16" && std::string(ink_kv_kind_name(InkKvKind::FP8)) == "fp8");
    CHECK(std::string(ink_kv_kind_name(InkKvKind::K8V8)) == "k8v8" && std::string(ink_kv_kind_name(InkKvKind::K8V4)) == "k8v4");
    // the start-up line
    {
        const InkKvAutoOut o = ink_kv_auto_rule(cuda(1, 12.0));
        CHECK(ink_kv_choice_line("cuda", o.kind, false, o.why) == "[kv] cuda: K/V cache fp8 (auto: default)");
        CHECK(ink_kv_choice_line("hip", InkKvKind::K8V4, true, "") == "[kv] hip: K/V cache k8v4 (--kv given)");
        const InkKvAutoOut m = ink_kv_auto_rule(mac(1, false));
        CHECK(ink_kv_choice_line("metal", m.kind, false, m.why) == "[kv] metal: K/V cache fp16 (auto: Mac default)");
        const InkKvAutoOut h = ink_kv_auto_rule(hip(32, 16.0));
        CHECK(ink_kv_choice_line("hip", h.kind, false, h.why) == "[kv] hip: K/V cache fp8 (auto: --parallel 32 >= 16)");
    }
    std::printf("ink_kv_rule_test: OK\n");
    return 0;
}
