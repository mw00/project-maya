// Pure-C++ helper for shared-slot identity compatibility (DS4SLOT2 handover).
#pragma once

#include <cctype>
#include <cstdlib>
#include <string>

namespace maya::ds4 {

// Parse the " mtp=<non-negative integer> " token out of a slot identity string,
// replacing the digits with "*" so the remaining identity fields can be compared.
// Returns false if the marker is absent, malformed, or not followed by a space.
inline bool norm_slot_mtp(const std::string& id, std::string& normalized, int& mtp_val) {
    mtp_val = -1;
    const size_t k = id.find(" mtp=");
    if (k == std::string::npos) return false;
    const size_t v0 = k + 5;
    const size_t v1 = id.find(' ', v0);
    if (v1 == std::string::npos || v1 == v0) return false;
    for (size_t i = v0; i < v1; ++i) {
        if (!std::isdigit(static_cast<unsigned char>(id[i]))) return false;
    }
    mtp_val = std::atoi(id.substr(v0, v1 - v0).c_str());
    normalized = id.substr(0, v0) + "*" + id.substr(v1);
    return true;
}

// Returns true when a peer DS4SLOT2 identity is compatible with `my_id`.
// Exact matches are always accepted. When `slot_shared` is true, a trunk-only
// handover from a peer without DSpark (`mtp=0`) to a receiver with DSpark
// (`mtp>0`) is also accepted if all other identity fields match exactly.
inline bool slot_id_compat(const std::string& peer_id, const std::string& my_id, bool slot_shared) {
    if (peer_id.empty() || my_id.empty()) return false;
    if (peer_id == my_id) return true;
    if (!slot_shared) return false;
    std::string norm_peer, norm_mine;
    int peer_mtp = -1, my_mtp = -1;
    if (!norm_slot_mtp(peer_id, norm_peer, peer_mtp)) return false;
    if (!norm_slot_mtp(my_id, norm_mine, my_mtp)) return false;
    return norm_peer == norm_mine && peer_mtp == 0 && my_mtp > 0;
}

}  // namespace maya::ds4
