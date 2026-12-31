// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/contract-gates.md
#pragma once
#include "src/backend/client.h"
#include "q4_dev_forward.h"
#include "gpu/q4a_head.h"
#include "gpu/q4a_selftest.h"
#include "gpu/q4a_ple.h"
#include "gpu/q4a_attn.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace contract {
using bytes = std::vector<unsigned char>;
using floats = std::vector<float>;
using ints = std::vector<int>;
enum class failure { reference, row, repeat, guard, nonfinite, precision };
struct mismatch : std::runtime_error {
    failure reason;
    mismatch(failure f, const std::string &detail) : std::runtime_error(detail), reason(f) {}
};

template<class F> void negative(const char *name, failure expected, F test) {
    try {
        test();
    } catch (const mismatch &e) {
        if (e.reason != expected) throw;
        std::printf("RED %s (%s)\n", name, e.what());
        return;
    }
    throw std::runtime_error(std::string("control escaped: ") + name);
}

inline void compare(const void *actual, const void *expected, size_t n, failure reason) {
    if (!n) throw std::runtime_error("empty comparison");
    const auto *a = static_cast<const unsigned char *>(actual);
    const auto *b = static_cast<const unsigned char *>(expected);
    auto diff = std::mismatch(a, a+n, b);
    if (diff.first == a+n) return;
    throw mismatch(reason, "byte " + std::to_string(diff.first-a) + " got " +
                   std::to_string(*diff.first) + " expected " + std::to_string(*diff.second));
}

inline void ieee(float got, float want) {
    if (std::isnan(want) && std::isnan(got)) return;
    compare(&got, &want, sizeof got, failure::nonfinite);
}

struct ledger {
    q4_dev_ops &device;
    std::map<std::string, bytes> isolated;
    std::map<std::string, int> visits;

    void row(const std::string &name, const bytes &result, int rows) {
        if (result.empty() || result.size() % rows) throw std::runtime_error("invalid row layout");
        auto n = result.size()/rows;
        if (rows == 1) isolated[name] = result;
        else {
            const auto &base = isolated.at(name);
            if (base.size() != n) throw std::runtime_error("row size changed");
            compare(result.data()+result.size()-n, base.data(), n, failure::row);
        }
    }
};

// Host mirrors stay alive until the queue has finished with them. Reset every
// allocation before repeating a call, including in-place outputs and cursors.
struct probe {
    ledger &log;
    int t;
    q4_dev_ops &dev;
    static constexpr size_t pad = 64;
    struct buffer {
        unsigned char *ptr;
        bytes initial, actual;
    };
    std::vector<buffer> memory;

    probe(ledger &l, int rows) : log(l), t(rows), dev(l.device) {}
    probe(const probe &) = delete;
    ~probe() {
        try {
            dev.sync({});
            for (auto &b : memory) dev.release(0, b.ptr, q4_mem::device);
        } catch (...) {}
    }

    template<class T> T *put(const std::vector<T> &data) {
        const size_t n = sizeof(T)*data.size();
        if (!n) throw std::runtime_error("empty device allocation");
        bytes host(n+2*pad, 0xa5);
        std::memcpy(host.data()+pad, data.data(), n);
        auto *p = static_cast<unsigned char *>(dev.alloc(0, host.size(), q4_mem::device));
        memory.push_back({p, std::move(host), bytes(n+2*pad)});
        return reinterpret_cast<T *>(p+pad);
    }

    float *f(size_t n, float x = 0) { return put(floats(n,x)); }
    int *i(size_t n, int x = 0) { return put(ints(n,x)); }
    float *output(size_t n) { return f(n, -1234567.f); }
    q4_wdesc weight(const floats &w, int k, int n) {
        q4_wdesc d{};
        d.data = reinterpret_cast<const uint8_t *>(put(w));
        d.n_in = k;
        d.n_out = n;
        d.row_bytes = size_t(k)*4;
        return d;
    }
    q4a_seq sequence(int pools = 0) {
        q4_step step{};
        step.T = t;
        step.n_pools = pools;
        return {put(std::vector<q4_step>{step}), reinterpret_cast<uint8_t *>(i(4*t)), t};
    }

    template<class F> bytes launch(F submit, const void *dest, size_t n) {
        for (auto &b : memory) dev.copy({}, b.ptr, b.initial.data(), b.initial.size());
        submit();
        for (auto &b : memory) dev.copy({}, b.actual.data(), b.ptr, b.actual.size());
        dev.sync({});
        bytes result;
        for (const auto &b : memory) {
            const size_t end = b.actual.size()-pad;
            compare(b.actual.data(), b.initial.data(), pad, failure::guard);
            compare(b.actual.data()+end, b.initial.data()+end, pad, failure::guard);
            if (b.ptr+pad == dest) {
                if (n > end-pad) throw std::runtime_error("reference too large");
                result.assign(b.actual.begin()+pad, b.actual.begin()+pad+n);
            }
        }
        if (result.size() != n || !n) throw std::runtime_error("unobserved output");
        return result;
    }

    template<class F, class T>
    void check(const char *name, F submit, const T *dest, const std::vector<T> &want,
               bool independent = true, failure why = failure::reference) {
        const size_t n = want.size()*sizeof(T);
        try {
            auto first = launch(submit, dest, n);
            compare(first.data(), want.data(), n, why);
            for (int rep = 1; rep < 5; ++rep) {
                auto again = launch(submit, dest, n);
                compare(again.data(), first.data(), n, failure::repeat);
            }
            if (independent) log.row(name, first, t);
        } catch (const mismatch &e) {
            throw mismatch(e.reason, std::string(name)+" T="+std::to_string(t)+" "+e.what());
        }
        ++log.visits[name];
    }
};

#define VERIFY(op, args, dest, ...) \
    p.check(#op, [&] { p.dev.op({}, args); }, dest, __VA_ARGS__)

inline floats rows(int t, int n) {
    floats x(t*n);
    for (int r = 0; r < t; ++r)
        for (int j = 0; j < n; ++j)
            x[r*n+j] = float((j*7+(t-1-r)*11)%23-11)/8.f;
    return x;
}
} // namespace contract
