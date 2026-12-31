// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/blobs.md
#pragma once
#include "reverse.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace blob_test {
using words = std::vector<uint32_t>;
constexpr uint32_t pad = 0xdeadc0de;
constexpr uint32_t bias = 0x80000003;

inline words reference(const words &input, uint32_t count) {
    words result(input);
    for (size_t start = 0; start < result.size(); start += count)
        std::reverse(result.begin() + start, result.begin() + start + count);
    for (auto &value : result) value += bias;
    return result;
}

enum class shard { rows, replicated };
struct operation {
    const char *name;
    words (*cpu)(const words &, uint32_t);
    shard split;
    uint32_t bytes_per_word;
    bool repeatable, row_invariant;
};
constexpr operation reverse{"reverse_row", reference, shard::rows, 8, true, true};

enum class verdict { pass, metadata, reference, repeat, row, partition };

template<class Run>
verdict check(const operation &op, Run run) {
    if (!op.cpu || !op.bytes_per_word || !op.name || !*op.name ||
        (op.split != shard::rows && op.split != shard::replicated)) return verdict::metadata;
    for (uint32_t width : {16u, 32u, 64u}) {
        for (uint32_t count : {1u, width - 3, width}) {
            words first(count);
            for (uint32_t i = 0; i < count; ++i) first[i] = i * 178992251u;
            const auto solo = run(first, count, width);
            if (solo != op.cpu(first, count)) return verdict::reference;
            for (uint32_t rows : {2u, 4u, 7u, 8u, 9u, 16u, 64u, 513u}) {
                words input(rows * count);
                for (uint32_t i = 0; i < input.size(); ++i) input[i] = i * 3719u + 7;
                std::copy(first.begin(), first.end(), input.end() - count);
                const auto result = run(input, count, width);
                if (result.size() != input.size()) return verdict::reference;
                if (op.row_invariant && !std::equal(solo.begin(), solo.end(), result.end() - count))
                    return verdict::row;
                if (result != op.cpu(input, count)) return verdict::reference;
                if (op.repeatable)
                    for (int repeat = 1; repeat < 5; ++repeat)
                        if (run(input, count, width) != result) return verdict::repeat;
                if (op.split == shard::rows) {
                    auto middle = input.begin() + (rows / 2) * count;
                    auto a = run(words(input.begin(), middle), count, width);
                    auto b = run(words(middle, input.end()), count, width);
                    a.insert(a.end(), b.begin(), b.end());
                    if (a != result) return verdict::partition;
                }
            }
        }
    }
    return verdict::pass;
}

inline words unguard(const words &out) {
    if (out.front() != pad || out.back() != pad) throw std::runtime_error("blob output overrun");
    return words(out.begin() + 1, out.end() - 1);
}

template<class Run> void check_claims(Run run) {
    auto missing = reverse;
    missing.cpu = nullptr;
    if (check(missing, run) != verdict::metadata) throw std::runtime_error("G6 accepted missing oracle");
    auto mixed = [&](const words &in, uint32_t count, uint32_t width) {
        auto out = run(in, count, width);
        if (in.size() > count) out.back() ^= in.front() | 1u;
        return out;
    };
    if (check(reverse, mixed) != verdict::row) throw std::runtime_error("G6 accepted a false row claim");
    int launches = 0;
    auto unstable = [&](const words &in, uint32_t count, uint32_t width) {
        auto out = run(in,count,width);
        if (++launches == 3) out.front() ^= 1;
        return out;
    };
    if (check(reverse, unstable) != verdict::repeat) throw std::runtime_error("G6 accepted a changed replay");
    auto changed = reverse;
    changed.cpu = [](const words &in, uint32_t count) {
        auto result = reference(in,count);
        result.front() ^= 1;
        return result;
    };
    if (check(changed, run) != verdict::reference) throw std::runtime_error("G6 accepted bad oracle");
    // A two-row run has two one-row shards. Damage just the first shard.
    auto shard_error = [&](const words &in, uint32_t count, uint32_t width) {
        auto out = run(in,count,width);
        if (in.size() == count && in.front() == 7) out.front() ^= 1;
        return out;
    };
    if (check(reverse, shard_error) != verdict::partition) throw std::runtime_error("G6 missed split error");
    std::puts("RED G6 false row and repeat claims, bad partition and missing or wrong reference");
}
} // namespace blob_test
