#include "../src/hy4/hy4_eg_threads.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (0)

// Model only first creation and the two existing serial rules. A serial call never owns the crew.
struct CrewSim {
    const char* raw;
    const char* serial;
    int allowed, workers = 0, creations = 0;

    int request(bool embedding, bool direct, int misses = 0, bool parallel = true) {
        if (embedding ? serial != nullptr : (!parallel || !direct || misses < 4 || (serial && std::atoi(serial))))
            return 1;
        if (!workers) {
            workers = hy4::eg_threads(raw, 72, allowed, direct, embedding).effective;
            ++creations;
        }
        return workers;
    }
};

// Duplicate source rows still have distinct destinations. Count even workers that do no work.
static bool simulate_rows(int nt, int n, int split) {
    const uint32_t rows[] = {91, 13, 47, 25};
    const uint16_t scales[] = {2, 7, 3, 5};
    std::vector<uint32_t> data(n + 2, 0), reference(n + 2, 0);
    std::vector<uint16_t> scale(n + 2, 0), expected(n + 2, 0);
    std::vector<int> visits(n);
    for (int i = 0; i < n; ++i) {
        const int row = (i / 2) % 4;
        reference[i + 1] = rows[row];
        expected[i + 1] = scales[row];
    }
    int arrivals = 0, idle = 0;
    for (int w = 0; w < nt; ++w) {
        int jobs = 0;
        for (int half = 0; half < 2; ++half) {
            const int start = half ? split : 0, end = half ? n : split;
            for (int i = start + w; i < end; i += nt) {
                const int row = (i / 2) % 4;
                data[i + 1] = rows[row];
                scale[i + 1] = scales[row];
                ++visits[i];
                ++jobs;
            }
            ++arrivals;
        }
        idle += jobs == 0;
    }
    return arrivals == 2 * nt && idle == std::max(0, nt - std::max(split, n - split)) &&
           std::all_of(visits.begin(), visits.end(), [](int x) { return x == 1; }) &&
           data == reference && scale == expected;
}

int main() {
    using hy4::EgThreads;
    using hy4::eg_threads;
    const char* invalid[] = {nullptr, "", "-1", " 9", "0", "+8", "32t", "9999999x"};
    for (const char* v : invalid)
        for (int hw : {0, 1, 4, 6, 8, 32, 160})
            for (bool direct : {false, true}) {
                const int stock = std::max(4, std::min(direct ? 16 : 8, hw > 0 ? hw : 8));
                const EgThreads gather = eg_threads(v, hw, 2, direct);
                const EgThreads embedding = eg_threads(v, hw, 2, direct, true);
                CHECK(gather.effective == stock);
                CHECK(embedding.effective == std::min(24, std::max(8, hw / 3)));
                CHECK(!gather.overridden && !embedding.overridden);
            }
    CHECK(eg_threads("32", 160, 80, false).effective == 32);
    CHECK(eg_threads("32", 160, 40, false, true).effective == 32);
    CHECK(eg_threads("32", 160, 7, true).effective == 7);
    CHECK(eg_threads("0032", 160, 40, false).effective == 32);
    CHECK(eg_threads("1", 160, 40, false).effective == 1);
    CHECK(eg_threads("4", 0, 0, true).effective == 1);
    CHECK(eg_threads("999999999999999999999", 160, 160, true).effective == 64);
    CHECK(eg_threads("8", 160, 40, false).overridden);
    // With 72 hardware threads the two automatic defaults differ: embedding 24, direct gather 16.
    for (bool embedding_first : {false, true}) {
        CrewSim automatic{nullptr, nullptr, 80};
        const int first = embedding_first ? 24 : 16;
        CHECK(automatic.request(embedding_first, true, 4) == first);
        CHECK(automatic.request(!embedding_first, true, 4) == first && automatic.creations == 1);
        for (const char* raw : {"1", "8", "64"}) {
            CrewSim sim{raw, nullptr, 80};
            const int nt = sim.request(embedding_first, true, 4);
            CHECK(nt == std::atoi(raw));
            CHECK(sim.request(!embedding_first, true, 4) == nt && sim.creations == 1);
            CHECK(simulate_rows(nt, 7, 7));  // 64 workers, 7 destination rows, 57 idle.
            CHECK(simulate_rows(nt, 65, 32));
        }
    }
    CrewSim direct{"64", nullptr, 64};
    CHECK(direct.request(false, false, 8) == 1);       // mapped short window
    CHECK(direct.request(false, true, 3) == 1);        // too few O_DIRECT misses
    CHECK(direct.request(false, true, 4, false) == 1); // nested gathering
    CHECK(direct.creations == 0);
    CHECK(direct.request(false, true, 4) == 64 && direct.workers == 64);
    CHECK(direct.request(false, false, 8) == 1 && direct.workers == 64);
    CrewSim zero{"64", "0", 80}, serial{"64", "1", 80};
    CHECK(zero.request(true, true) == 1 && !zero.creations);
    CHECK(zero.request(false, true, 4) == 64 && zero.creations == 1);
    CHECK(zero.request(true, true) == 1 && zero.workers == 64);
    CHECK(serial.request(false, true, 4) == 1 && serial.request(true, true) == 1 && !serial.creations);
    CHECK(eg_threads("64", 160, 40, true).effective == 40);
    for (int n : {1, 7, 31, 32, 33, 255, 256, 1025, 4096})
        for (const char* raw : {"1", "8", "16", "32", "64", "0", "1000"}) {
            const int nt = eg_threads(raw, 160, 80, false).effective;
            CHECK(simulate_rows(nt, n, (n + 1) / 2));
        }
    return 0;
}
