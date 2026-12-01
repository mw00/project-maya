// Drive kv_index::Db::evict on an existing paging root: prints what remains.
// Build: g++ -std=c++20 -I src/ling tests/ling_kv_index_evict.cpp -lsqlite3 -o /tmp/kvindex_evict
#include "ling_kv_index.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) { std::printf("usage: %s <paging_root> <cap_bytes>\n", argv[0]); return 2; }
    ling::kv_index::Db db;
    std::string err;
    if (!db.open(argv[1], err)) { std::printf("open: %s\n", err.c_str()); return 1; }
    uint64_t before = 0;
    db.total_bytes(before, err);
    size_t ev = 0;
    if (!db.evict((uint64_t) std::strtoull(argv[2], nullptr, 10), 0, "", &ev, err)) {
        std::printf("evict: %s\n", err.c_str());
        return 1;
    }
    uint64_t after = 0;
    db.total_bytes(after, err);
    std::vector<ling::kv_index::CkptRow> rows;
    db.load_all(rows, err);
    std::printf("before=%llu after=%llu evicted=%zu remaining=%zu\n",
                (unsigned long long) before, (unsigned long long) after, ev, rows.size());
    for (auto& r : rows)
        std::printf("  n=%u parent=%s last=%llu segs=%zu\n", r.n_tokens, r.parent.c_str(),
                    (unsigned long long) r.last_used_ms, r.segs.size());
    return 0;
}
