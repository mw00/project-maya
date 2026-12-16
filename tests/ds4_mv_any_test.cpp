// tests/ds4_mv_any_test.cpp - CPU-only regression for mv_any's mixed EXL3 + dense batch dispatch.
//
// A 1214 v3 EXL3 pack keeps 11 dense matrices in F16 beside its EXL3 matrices: one prefill batch can hold both
// formats.  gg::mv accepts dense jobs only (fmt != 0) and refuses EXL3 (fmt 0); x3::mv takes the EXL3 jobs.  The old
// mv_any sent the whole batch to gg::mv whenever any job was dense, which failed the launch and hung prefill.
#include "../src/ds4/ds4_mv_any.hpp"

#include <cstdio>
#include <vector>

namespace {

struct Mat {
    int fmt;
};
struct Job {
    const Mat* m;
    int id;
};
struct Pre {
    const int* x;
};
struct Call {
    int kind;   // 1 dense, 2 EXL3
    std::vector<int> ids;
    const Pre* pre;
    bool direct;   // true when the original jobs array was forwarded without copying
};

int failures = 0;
void expect(bool ok, const char* what, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, what);
        ++failures;
    }
}
#define EXPECT(expr) expect((expr), #expr, __LINE__)

constexpr int kMax = 4;

// dense_mv mirrors gg::mv: it refuses any fmt 0 job.  exl3_mv mirrors x3::mv: it takes fmt 0 only and no Pre.
int run(const std::vector<int>& fmts, const Pre* pre, bool dense_ok, bool exl3_ok, std::vector<Call>* calls) {
    std::vector<Mat> mats;
    mats.reserve(fmts.size());
    for (int fmt : fmts) mats.push_back({fmt});
    std::vector<Job> jobs;
    for (size_t i = 0; i < mats.size(); ++i) jobs.push_back({&mats[i], (int) i});
    calls->clear();
    return maya::ds4::mv_any_dispatch<kMax>(
        jobs.data(), (int) jobs.size(), pre,
        [&](const Job* js, int n, const Pre* p) {
            Call c{1, {}, p, js == jobs.data()};
            bool ok = dense_ok;
            for (int i = 0; i < n; ++i) {
                c.ids.push_back(js[i].id);
                if (js[i].m->fmt == 0) ok = false;
            }
            calls->push_back(c);
            return ok;
        },
        [&](const Job* js, int n) {
            Call c{2, {}, nullptr, js == jobs.data()};
            bool ok = exl3_ok;
            for (int i = 0; i < n; ++i) {
                c.ids.push_back(js[i].id);
                if (js[i].m->fmt != 0) ok = false;
            }
            calls->push_back(c);
            return ok;
        });
}

}  // namespace

int main() {
    const int xs[1] = {7};
    const Pre pre{&xs[0]};
    std::vector<Call> calls;

    {
        // the reported mix: EXL3 matrices in the same batch as dense (F16 / GGUF) ones
        EXPECT(run({1, 0, 2, 0}, &pre, true, true, &calls) == true);
        EXPECT(calls.size() == 2);
        if (calls.size() == 2) {
            EXPECT(calls[0].kind == 1 && calls[1].kind == 2);
            EXPECT(calls[0].ids == std::vector<int>({0, 2}));
            EXPECT(calls[0].pre == &pre);
            EXPECT(calls[1].ids == std::vector<int>({1, 3}));
            EXPECT(calls[1].pre == nullptr);
        }
    }
    {
        // no Pre: the dense group still runs, with a null pointer
        EXPECT(run({0, 1, 0}, nullptr, true, true, &calls) == true);
        EXPECT(calls.size() == 2);
        if (calls.size() == 2) {
            EXPECT(calls[0].kind == 1 && calls[0].ids == std::vector<int>({1}));
            EXPECT(calls[0].pre == nullptr);
            EXPECT(calls[1].kind == 2 && calls[1].ids == std::vector<int>({0, 2}));
        }
    }
    {
        // EXL3 only: dense kernel never launched; original batch forwarded directly
        EXPECT(run({0, 0}, &pre, true, true, &calls) == true);
        EXPECT(calls.size() == 1);
        if (calls.size() == 1) {
            EXPECT(calls[0].kind == 2 && calls[0].ids == std::vector<int>({0, 1}));
            EXPECT(calls[0].pre == nullptr);
            EXPECT(calls[0].direct == true);
        }
    }
    {
        // dense only: EXL3 kernel never launched; original batch forwarded directly
        EXPECT(run({1, 2}, &pre, true, true, &calls) == true);
        EXPECT(calls.size() == 1);
        if (calls.size() == 1) {
            EXPECT(calls[0].kind == 1 && calls[0].ids == std::vector<int>({0, 1}));
            EXPECT(calls[0].pre == &pre);
            EXPECT(calls[0].direct == true);
        }
    }
    {
        // a dense launch failure stops before the EXL3 launch
        EXPECT(run({1, 0}, &pre, false, true, &calls) == false);
        EXPECT(calls.size() == 1);
        if (calls.size() == 1) EXPECT(calls[0].kind == 1);
    }
    {
        // an EXL3 launch failure fails the batch
        EXPECT(run({1, 0}, &pre, true, false, &calls) == false);
        EXPECT(calls.size() == 2);
    }
    {
        // empty and oversized batches launch nothing
        EXPECT(run({}, &pre, true, true, &calls) == false);
        EXPECT(calls.empty());
        EXPECT(run({1, 0, 1, 0, 1}, &pre, true, true, &calls) == false);
        EXPECT(calls.empty());
    }

    if (failures) {
        std::fprintf(stderr, "ds4_mv_any_test: %d FAILED\n", failures);
        return 1;
    }
    std::puts("ds4_mv_any_test: all checks passed");
    return 0;
}
