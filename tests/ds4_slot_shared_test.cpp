// CPU-only unit test for maya::ds4::slot_id_compat (DS4SLOT2 shared-slot handover).
#include "ds4/ds4_slot_shared.hpp"

#include <cstdlib>
#include <iostream>
#include <string>

static int g_checks = 0;
static int g_fails = 0;

static void check(bool cond, const char* name) {
    ++g_checks;
    if (!cond) {
        std::cerr << "FAIL: " << name << "\n";
        ++g_fails;
    }
}

int main() {
    using maya::ds4::slot_id_compat;

    const std::string base_mtp0 = "ds4 v=2 model=foo quant=IQ1_S ctx=524288 mtp=0 vision=1";
    const std::string base_mtp3 = "ds4 v=2 model=foo quant=IQ1_S ctx=524288 mtp=3 vision=1";
    const std::string base_mtp2 = "ds4 v=2 model=foo quant=IQ1_S ctx=524288 mtp=2 vision=1";
    const std::string diff_quant = "ds4 v=2 model=foo quant=Q4_K ctx=524288 mtp=0 vision=1";
    const std::string diff_ctx = "ds4 v=2 model=foo quant=IQ1_S ctx=131072 mtp=0 vision=1";
    const std::string diff_model = "ds4 v=2 model=bar quant=IQ1_S ctx=524288 mtp=0 vision=1";
    const std::string no_mtp = "ds4 v=2 model=foo quant=IQ1_S ctx=524288 vision=1";
    const std::string trailing_mtp = "ds4 v=2 model=foo quant=IQ1_S ctx=524288 mtp=0";
    const std::string bad_mtp = "ds4 v=2 model=foo quant=IQ1_S ctx=524288 mtp=abc vision=1";
    const std::string empty_mtp = "ds4 v=2 model=foo quant=IQ1_S ctx=524288 mtp= vision=1";

    // Exact match always accepted (when non-empty).
    check(slot_id_compat(base_mtp3, base_mtp3, false), "exact match shared=false");
    check(slot_id_compat(base_mtp3, base_mtp3, true), "exact match shared=true");
    check(slot_id_compat(base_mtp0, base_mtp0, false), "exact match mtp=0 shared=false");

    // Empty identities rejected.
    check(!slot_id_compat("", "", true), "empty both rejected");
    check(!slot_id_compat("", base_mtp3, true), "empty peer rejected");
    check(!slot_id_compat(base_mtp0, "", true), "empty mine rejected");

    // Trunk-only handover (mtp=0 -> mtp>0) allowed only when slot_shared=true.
    check(!slot_id_compat(base_mtp0, base_mtp3, false), "mtp=0->3 rejected when shared=false");
    check(slot_id_compat(base_mtp0, base_mtp3, true), "mtp=0->3 accepted when shared=true");
    check(slot_id_compat(base_mtp0, base_mtp2, true), "mtp=0->2 accepted when shared=true");

    // Reverse or non-zero peer mtp rejected even when slot_shared=true.
    check(!slot_id_compat(base_mtp3, base_mtp0, true), "mtp=3->0 rejected when shared=true");
    check(!slot_id_compat(base_mtp2, base_mtp3, true), "mtp=2->3 rejected when shared=true");

    // Different model/quant/context rejected.
    check(!slot_id_compat(diff_quant, base_mtp3, true), "different quant rejected");
    check(!slot_id_compat(diff_ctx, base_mtp3, true), "different ctx rejected");
    check(!slot_id_compat(diff_model, base_mtp3, true), "different model rejected");

    // Malformed identities rejected.
    check(!slot_id_compat(no_mtp, base_mtp3, true), "missing mtp= rejected");
    check(!slot_id_compat(trailing_mtp, base_mtp3, true), "trailing mtp= without space rejected");
    check(!slot_id_compat(bad_mtp, base_mtp3, true), "non-numeric mtp= rejected");
    check(!slot_id_compat(empty_mtp, base_mtp3, true), "empty mtp= value rejected");

    std::cout << "ds4_slot_shared_test: " << (g_checks - g_fails) << "/" << g_checks << " passed\n";
    return g_fails == 0 ? 0 : 1;
}
