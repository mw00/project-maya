#pragma once

namespace hy4::kv_slot_host {

// kv_host_rows shares slot 0's rows across TP members. session_alloc gives each
// member its own rows in every other slot. Only suppress duplicate row writes,
// never a member's ring tag or spill bookkeeping.
template <class Host>
constexpr Host hs_store(Host host, int tpm, int seq) {
    if (seq == 0 && tpm > 0) host.rows = nullptr;
    return host;
}

// A decode batch can be reordered and need not include the bound slot.
template <class Host, class BatchSlot>
constexpr Host hs_store_for(Host host, int tpm, const BatchSlot& slot) {
    return hs_store(host, tpm, slot.seq);
}

} // namespace hy4::kv_slot_host
