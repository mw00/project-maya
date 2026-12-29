#pragma once

#include <cstdint>

namespace hy4 {

// During Model::slot_load(), non-SWA trunk and MTP indexed layers restore their latent KV rows
// plus indexer pooled keys and value|gate rows. A DFly2 TP shadow layer (ext == true) owns only
// a flat latent KV shadow buffer (pooled == nullptr, ivg == nullptr) and must skip indexer copies.
constexpr bool slot_layer_has_indexer_caches(bool swa, bool ext) {
    return !swa && !ext;
}

// Clears all DFly2 snapshot state (device cursor snap_p0/snap_T and pending TP shadow host-to-device
// pick count tp_snap_nr) whenever slot_load() overwrites or invalidates the active conversation caches.
constexpr void reset_dfly_slot_cursor(std::int64_t& snap_p0, int& snap_T, int& tp_snap_nr) {
    snap_p0 = -1;
    snap_T = 0;
    tp_snap_nr = 0;
}

// Non-shadow (and mixed-GPU layer-split local) DFly2 draft layers borrow their target trunk layer's cache metadata
// (including hi after stream_rows() updates trunk Layer::hi = N); rebind after slot_load() so tiered host-aware reads match.
constexpr bool slot_load_needs_ext_rebind(bool df_on, bool tp_shadow, bool has_local_slot = false) {
    return df_on && (!tp_shadow || has_local_slot);
}

}  // namespace hy4
