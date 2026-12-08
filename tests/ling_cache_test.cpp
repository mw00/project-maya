// Header-only unit test for ling::cache::PrefixTreeCache metadata API.
// This is deliberately not the engine admit path; parent/strict-prefix
// semantics belong to kv_index::find_parent and the multi-serve loop.
//
// Build: g++ -std=c++17 -O2 -I src/ling tests/ling_cache_test.cpp -o /tmp/kv-prefix-tests/ling_cache_test
#include "ling_cache.hpp"

#include <cassert>
#include <cstdio>

using namespace ling::cache;

int main() {
    PrefixTreeCache tree;
    assert(tree.empty());

    PrefixNode a;
    a.n_tokens = 8;
    a.prefix_hash = 0xa;
    a.kind = RamSnapKind::kContiguousMla;
    tree.insert(a);

    PrefixNode b;
    b.n_tokens = 16;
    b.prefix_hash = 0xb;
    b.kind = RamSnapKind::kPagedRefs;
    tree.insert(b);

    PrefixNode same_len;
    same_len.n_tokens = 16;
    same_len.prefix_hash = 0xc;
    same_len.kind = RamSnapKind::kKdaOnly;
    tree.insert(same_len);

    assert(tree.size() == 3);
    auto m = tree.lookup(20);
    assert(m.found && m.n_tokens == 16 && m.prefix_hash == 0xb);
    assert(m.kind == RamSnapKind::kPagedRefs);  // first of equal length wins
    m = tree.lookup(12);
    assert(m.found && m.n_tokens == 8 && m.kind == RamSnapKind::kContiguousMla);
    assert(!tree.lookup(7).found);

    PrefixTreeCache empty;
    assert(!empty.lookup(100).found);
    empty.insert(a);
    empty.clear();
    assert(empty.empty());

    std::printf("LING CACHE API TEST OK\n");
    return 0;
}
