// Host-only regression for streamed TP KV stores, including builds with NDEBUG.
#include "../src/hy4/hy4_kv_slot_host.hpp"

#include <cstdint>
#include <cstdio>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); \
    return 1; \
} } while (0)

namespace {
constexpr int slots = 4, ranks = 4, resident = 2048;

struct Host {
    int* tag;
    std::uint16_t* rows;
    int* hidx;
    int* htag;
    int hres;
};

struct Cache {
    std::uint16_t rows[slots][ranks][resident + 1]{};
    int tags[slots][ranks]{}; // only ring index 0, reused by positions 0 and 2048

    Host read(int seq, int rank) {
        // Model the allocation, independently of which ranks are allowed to write.
        return {&tags[seq][rank], rows[seq][seq == 0 ? 0 : rank], nullptr, nullptr, 0};
    }
};

template <class Writer>
int check_stores(Cache& cache, int seq, int position, Writer writer) {
    Host stores[ranks]{};
    const auto value = static_cast<std::uint16_t>(1 + 2 * seq + position);
    for (int rank = 0; rank < ranks; ++rank) {
        const Host reader = cache.read(seq, rank);
        const Host store = writer(reader, rank);
        stores[rank] = store;
        CHECK(store.tag == reader.tag);
        CHECK(store.hidx == reader.hidx && store.htag == reader.htag && store.hres == reader.hres);
        CHECK(!store.rows || store.rows == reader.rows);
        if (rank == 0) CHECK(store.rows == reader.rows);
        *store.tag = position;
        if (store.rows) store.rows[position] = value;
    }
    for (int rank = 0; rank < ranks; ++rank) {
        const Host reader = cache.read(seq, rank);
        int writers = 0;
        for (const Host& store : stores) {
            if (store.rows == reader.rows) ++writers;
        }
        CHECK(writers == 1);
        CHECK(*reader.tag == position);
        CHECK(reader.rows[position] == value);
        // After decode overwrites ring index 0, the prompt row is only on the host.
        CHECK(reader.rows[0] == 1 + 2 * seq);
    }
    return 0;
}
} // namespace

int main() {
    Cache cache{};
    for (int cur = 0; cur < slots; ++cur) {
        auto prefill = [cur](Host h, int rank) { return hy4::kv_slot_host::hs_store(h, rank, cur); };
        CHECK(check_stores(cache, cur, 0, prefill) == 0);
    }
    // No batch index matches its sequence. Slot 0 is deliberately not first.
    struct BatchSlot { int seq; };
    constexpr BatchSlot batch[] = {{3}, {0}, {1}, {2}};
    for (const auto& slot : batch) {
        auto decode = [slot](Host h, int rank) { return hy4::kv_slot_host::hs_store_for(h, rank, slot); };
        CHECK(check_stores(cache, slot.seq, resident, decode) == 0);
    }
    for (int seq = 0; seq < slots; ++seq) {
        const Host whole = cache.read(seq, 0);
        CHECK(hy4::kv_slot_host::hs_store(whole, -1, seq).rows == whole.rows);
        CHECK(hy4::kv_slot_host::hs_store(Host{}, 1, seq).rows == nullptr);
    }
    int index{}, spill_tag{};
    Host spill = cache.read(0, 1);
    spill.hidx = &index;
    spill.htag = &spill_tag;
    spill.hres = 8;
    const Host follower = hy4::kv_slot_host::hs_store(spill, 1, 0);
    CHECK(!follower.rows && follower.tag == spill.tag);
    CHECK(follower.hidx == &index && follower.htag == &spill_tag && follower.hres == 8);
    return 0;
}
