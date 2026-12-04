// The ONE K/V-cache type rule of the Inkling 2 Mini engine for `--kv auto` (the default). Every backend calls it with what it can do and what its default is, so the rule and its
// reasons are stated once, are host-only and are unit-tested without a GPU (engine/tests/core/ink_kv_rule_test.cpp).
//
//   * CUDA (NVIDIA): FP8 (E4M3, one scale per position and head, half the bytes of FP16) on every card and slot count.
//   * HIP (AMD): the 0.2.23 rule stays: FP16, and FP8 from 16 slots on a card of 36 GiB or less (FP8 costs the R9700 7% decode at 4K and 17% at 32K; measured, RESULTS.md).
//   * Metal (Mac): FP16 (FP8 is `--kv fp8`, and the opt-in M5 Max fast set keeps the FP8 it picks by itself).
//   * SYCL (Intel): per the A750 measurement (see RESULTS.md); the backend says which in its fields below.
//   * K8V8 (int8 K and V, the bytes of FP8) and K8V4 (4-bit V) are never chosen by the rule: opt-in (`--kv k8v8`, `--kv k8v4`, CUDA and CPU only).
//   * An explicit `--kv fp16|fp8|k8v8|k8v4` always wins (the backends do not call this function then).
// One start-up line states the choice and the reason (ink_kv_choice_line).
#pragma once

#include <string>

namespace maya::qwen::core {

enum class InkKvKind { FP16 = 0, FP8 = 1, K8V8 = 2, K8V4 = 3 };

inline const char* ink_kv_kind_name(InkKvKind k) {
    switch (k) {
        case InkKvKind::FP16: return "fp16";
        case InkKvKind::FP8:  return "fp8";
        case InkKvKind::K8V8: return "k8v8";
        case InkKvKind::K8V4: return "k8v4";
    }
    return "fp16";
}

inline constexpr int kKvManySlots = 16;                                 // --parallel from here: FP8 on the backends that ask for it (fp8_from_slots)
inline constexpr unsigned long long kKvManySlotsCardBytes = 36ull << 30; // HIP: ... on a card of at most this much memory

struct InkKvAutoIn {
    int parallel = 1;                     // --parallel (slots)
    unsigned long long vram_bytes = 0;    // the card's memory; 0 = unknown or shared (unified) memory: the card clause then does not apply
    bool has_fp8 = true;                  // the backend can store the K/V as FP8 on this machine
    bool fp8_by_default = true;           // FP8 is the default of this backend (CUDA)
    int fp8_from_slots = 0;               // when FP8 is not the default: FP8 from this many slots on (HIP: 16); 0 = never
    unsigned long long fp8_slots_card_cap = 0;   // ... only on a card of at most this much memory (HIP: 36 GiB); 0 = any card
    const char* fp16_why = "FP16 is the default of this backend";           // said when the answer is FP16 because the backend's default is FP16
    const char* no_fp8_why = "FP8 K/V is not available on this backend";     // said when it cannot store FP8
};

struct InkKvAutoOut {
    InkKvKind kind = InkKvKind::FP8;
    std::string why;                      // "default", "--parallel 32 >= 16", or the backend's sentence
};

inline InkKvAutoOut ink_kv_auto_rule(const InkKvAutoIn& in) {
    InkKvAutoOut o;
    if (!in.has_fp8) {
        o.kind = InkKvKind::FP16;
        o.why = in.no_fp8_why ? in.no_fp8_why : "FP8 K/V is not available on this backend";
        return o;
    }
    if (in.fp8_by_default) {
        o.kind = InkKvKind::FP8;
        o.why = "default";
        return o;
    }
    if (in.fp8_from_slots > 0 && in.parallel >= in.fp8_from_slots && (in.fp8_slots_card_cap == 0 || in.vram_bytes == 0 || in.vram_bytes <= in.fp8_slots_card_cap)) {
        o.kind = InkKvKind::FP8;
        o.why = "--parallel " + std::to_string(in.parallel) + " >= " + std::to_string(in.fp8_from_slots);
        return o;
    }
    o.kind = InkKvKind::FP16;
    o.why = in.fp16_why ? in.fp16_why : "FP16 is the default of this backend";
    return o;
}

// The one start-up line. `given` = the person passed --kv; `why` = the rule's reason (ignored when given).
inline std::string ink_kv_choice_line(const char* backend, InkKvKind kind, bool given, const std::string& why) {
    std::string s = "[kv] ";
    s += backend;
    s += ": K/V cache ";
    s += ink_kv_kind_name(kind);
    s += given ? " (--kv given)" : " (auto: " + why + ")";
    return s;
}

}  // namespace strata::core
