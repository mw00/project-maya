// peer_autonomous_policy (include/strata/core/peer_autonomous_policy.hpp): when STRATA_PEER_AUTONOMOUS may run.  Host only: no GPU, no OS call.
#include <cstdio>

#include "maya/qwen/core/peer_autonomous_policy.hpp"

using namespace maya::qwen::core;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    // (adapt_overlap, main_sm120, force, lossy, uncovered)
    // the exact case: sm_120, every expert on a card, no overlap
    CHECK(peer_autonomous_decide(false, true, false, false, 0) == PeerAutoVerdict::On);
    // STRATA_ADAPT_OVERLAP=1 refuses it, and neither FORCE nor LOSSY nor sm_120 changes that
    CHECK(peer_autonomous_decide(true, true, false, false, 0) == PeerAutoVerdict::OffAdaptOverlap);
    CHECK(peer_autonomous_decide(true, true, true, false, 0) == PeerAutoVerdict::OffAdaptOverlap);
    CHECK(peer_autonomous_decide(true, true, true, true, 0) == PeerAutoVerdict::OffAdaptOverlap);
    CHECK(peer_autonomous_decide(true, false, true, true, 7) == PeerAutoVerdict::OffAdaptOverlap);
    CHECK(!peer_autonomous_on(PeerAutoVerdict::OffAdaptOverlap));
    // not sm_120: off, unless forced
    CHECK(peer_autonomous_decide(false, false, false, false, 0) == PeerAutoVerdict::OffNotSm120);
    CHECK(peer_autonomous_decide(false, false, false, true, 0) == PeerAutoVerdict::OffNotSm120);   // LOSSY does not stand in for FORCE
    CHECK(peer_autonomous_decide(false, false, true, false, 0) == PeerAutoVerdict::OnForced);
    CHECK(peer_autonomous_decide(false, false, true, false, 3) == PeerAutoVerdict::OffSpill);       // forced, but experts on neither card
    CHECK(peer_autonomous_decide(false, false, true, true, 3) == PeerAutoVerdict::OnForced);        // forced and lossy
    // experts on neither card: off, unless LOSSY says so
    CHECK(peer_autonomous_decide(false, true, false, false, 12344) == PeerAutoVerdict::OffSpill);
    CHECK(peer_autonomous_decide(false, true, false, false, -1) == PeerAutoVerdict::OffSpill);      // table not known: judged as spill
    CHECK(peer_autonomous_decide(false, true, false, true, 12344) == PeerAutoVerdict::OnLossy);
    CHECK(peer_autonomous_decide(false, true, true, false, 12344) == PeerAutoVerdict::OffSpill);    // FORCE is about the card, not the experts
    // what counts as "on"
    CHECK(peer_autonomous_on(PeerAutoVerdict::On));
    CHECK(peer_autonomous_on(PeerAutoVerdict::OnForced));
    CHECK(peer_autonomous_on(PeerAutoVerdict::OnLossy));
    CHECK(!peer_autonomous_on(PeerAutoVerdict::OffNotSm120));
    CHECK(!peer_autonomous_on(PeerAutoVerdict::OffSpill));
    if (failed) return 1;
    std::printf("peer_autonomous_policy_test OK\n");
    return 0;
}
