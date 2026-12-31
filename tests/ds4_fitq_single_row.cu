// Synthetic, single-GPU regression for the Volta FITQ expert path.
// nvcc -std=c++17 -O2 -arch=sm_70 -Iinclude tests/ds4_fitq_single_row.cu -o single_row
// MAYA_DS4_FITQ_SINGLE_ROW=1 DS4_FITQ_FUSED_DOWN=0 ./single_row
// MAYA_DS4_FITQ_SINGLE_ROW=1 DS4_FITQ_FUSED_DOWN=1 ./single_row
#define MAYA_DS4_FITQ_STANDALONE
#include "../src/ds4/ds4_fitq.cu"

#include <cmath>
#include <random>
#include <vector>

namespace fq = maya::ds4::fitq;
using Ptr = unsigned long long;

static void require(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

static void check(cudaError_t status) {
    if (status != cudaSuccess) require(false, cudaGetErrorString(status));
}

template <typename T>
struct Buffer {
    T* p = nullptr;
    size_t n;
    explicit Buffer(size_t count) : n(count) { check(cudaMalloc(&p, n * sizeof(T))); }
    explicit Buffer(const std::vector<T>& v) : Buffer(v.size()) {
        check(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(p); }
    void poison() { check(cudaMemset(p, 0xff, n * sizeof(T))); }
    std::vector<T> read() const {
        std::vector<T> v(n);
        check(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

static void compare(const std::vector<float>& ref, const std::vector<float>& got,
                    int row, int width, const char* stage) {
    bool nonzero = false;
    for (int j = 0; j < width; ++j) {
        const int i = row * width + j;
        require(std::isfinite(ref[i]) && ref[i] == got[i], stage);
        nonzero |= ref[i] != 0.0f;
    }
    require(nonzero, "unexpected zero row");
}

static void run(int FF, int8_t gu, int8_t down) {
    constexpr int D = 5120, T = 11;
    const int8_t codes[] = {gu, gu, down};
    const int rot_in[] = {1024, 1024, 64}, rot_out[] = {128, 128, 128};
    const float units[] = {0.02f, 0.02f, 0.02f};
    const int centres[] = {fq::kCodes[gu].centre256, fq::kCodes[gu].centre256, fq::kCodes[down].centre256};
    const bool per_expert[] = {false, false, true};
    auto lay = fq::make_expert_layout(D, FF, codes, rot_in, rot_out, units, centres, per_expert);
    std::mt19937 rng(1729);
    std::vector<uint8_t> blobs(2 * lay.blob_bytes);
    for (auto& b : blobs) b = (uint8_t) rng();
    for (int e = 0; e < 2; ++e) {
        for (int r = 0; r < 3; ++r) {
            auto* scales = reinterpret_cast<uint16_t*>(blobs.data() + e * lay.blob_bytes + lay.off_s_row[r]);
            std::fill_n(scales, r == 2 ? D : FF, (uint16_t) 0x2400);  // 1/64
        }
    }
    Buffer<uint8_t> bank(blobs);
    const std::vector<Ptr> groups = {(Ptr) bank.p, (Ptr) (bank.p + lay.blob_bytes)};
    // Rows 8 and 9 exercise a tail and a singleton at distinct nonzero
    // token and pick indices. Row 10 has no GPU contribution.
    std::vector<Ptr> plan(T * 8);
    std::vector<float> weights(T * 8), x(T * D);
    for (float& v : x) v = ((int) (rng() % 2049) - 1024) / 1024.0f;
    std::vector<int> entries;
    for (int i = 0; i < 10; ++i) {
        const int entry = i * 8 + i % 6;
        plan[entry] = groups[i == 9];
        weights[entry] = (i + 1) / 16.0f;
        entries.push_back(entry);
    }
    Buffer<Ptr> gp(groups), pp(plan);
    Buffer<int> starts(std::vector<int>{0, 9, 10}), ent(entries), count(std::vector<int>{2});
    Buffer<float> w(weights), input(x), h(T * 8 * FF), part(T * 8 * D), out(T * D);
    fq::WinArgs a{};
    a.grp_ptr = gp.p; a.grp_start = starts.p; a.grp_ent = ent.p; a.n_groups = count.p;
    a.plan_ptr = pp.p; a.plan_w = w.p; a.x = input.p;
    a.h = h.p; a.part = part.p; a.out = out.p;
    a.lay = lay; a.n_ff = FF; a.T = T; a.max_groups = 2;

    // Compare identical inputs within one binary. One live pick per token
    // removes atomic ordering as a source of variation, even with fusion.
    auto* sc = fq::get_scratch(nullptr);
    require(sc && sc->single_row, "set MAYA_DS4_FITQ_SINGLE_ROW=1 on an 80-SM Volta GPU");
    auto execute = [&](bool enabled) {
        sc->single_row = enabled;
        h.poison(); part.poison(); out.poison();
        require(fq::win_experts(a, nullptr), "win_experts");
        check(cudaDeviceSynchronize());
        require(fq::launch_errors() == 0, "kernel launch");
    };
    execute(false);
    const auto ref_h = h.read(), ref_part = part.read(), ref_out = out.read();
    execute(true);
    const auto got_h = h.read(), got_part = part.read(), got_out = out.read();
    for (int e : entries) {
        compare(ref_h, got_h, e, FF, "gate/up");
        if (!fq::fitq_fused_down_on()) compare(ref_part, got_part, e, D, "down");
        compare(ref_out, got_out, e / 8, D, "combined");
    }
    for (int i = 10 * D; i < T * D; ++i)
        require(ref_out[i] == 0.0f && got_out[i] == 0.0f, "masked output");
    std::printf("PASS FF=%d gu=%d down=%d fused=%d\n", FF, gu, down, (int) fq::fitq_fused_down_on());
}

int main() {
    require(fq::prepare(nullptr), "prepare");
    require(!fq::single_row_shape(5120, 1152, 6) && !fq::single_row_shape(5120, 512, 4) &&
            !fq::single_row_shape(4096, 640, 6), "shape fallback");
    for (int width : {512, 640}) {
        require(fq::single_row_shape(5120, width, 6), "shape selection");
        run(width, fq::kT2p5, fq::kT3);
        run(width, fq::kT2p5, fq::kT3p5);
        run(width, fq::kT3, fq::kT3p5);
        run(width, fq::kT3p5, fq::kT4);
    }
    fq::shutdown_device();
}
