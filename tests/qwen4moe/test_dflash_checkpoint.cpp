// Project Maya - qwen4moe
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
//
// Optional real-checkpoint component checks. MAYA_TEST_DFLASH2_GGUF points at a
// DFlash2 GGUF with Q4_K/Q6_K matrices and F32 scales; unset skips before opening
// weights. This checks CPU math, not target-feature metadata or serving admission.
#include "q4_dflash_cpu.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace q4;
using namespace q4::dflash_detail;

namespace {

int checks = 0;

const gguf_tensor & matrix(const gguf_model_file & file, const std::string & name,
                           int64_t in, int64_t out) {
    const auto * t = file.tensor(name);
    if (!t || t->n_dims != 2 || t->ne[0] != in || t->ne[1] != out ||
        (t->type != T_Q4_K && t->type != T_Q6_K))
        throw error("checkpoint matrix type/shape mismatch: " + name);
    return *t;
}

const float * scales(const gguf_model_file & file, const std::string & name, int64_t count) {
    const auto * t = file.tensor(name);
    if (!t || t->type != T_F32 || t->nelements() != count)
        throw error("checkpoint F32 scale shape mismatch: " + name);
    return reinterpret_cast<const float *>(t->data);
}

rows signal(size_t count, int seed) {
    rows x(count);
    for (size_t i = 0; i < count; ++i)
        x[i] = float(std::sin(double(i + seed) * .017) + .2 * std::cos(double(i) * .043));
    return x;
}

void exact(const std::string & name, const rows & got, const rows & expected) {
    if (got.size() != expected.size() ||
        std::memcmp(got.data(), expected.data(), got.size() * sizeof(float)))
        throw error("checkpoint bit parity failed: " + name);
    for (float v : got) if (!std::isfinite(v)) throw error("nonfinite checkpoint output: " + name);
    ++checks;
    std::printf("PASS %s elements=%zu bit_exact=1\n", name.c_str(), got.size());
}

void close(const std::string & name, const rows & got, const std::vector<long double> & expected) {
    if (got.size() != expected.size()) throw error("checkpoint reference size mismatch");
    long double max_abs = 0, squared = 0, reference_squared = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const long double diff = std::fabs((long double) got[i] - expected[i]);
        if (!std::isfinite(got[i]) || diff > 1e-4L + 1e-4L * std::fabs(expected[i]))
            throw error("checkpoint scalar reference failed: " + name + " index=" + std::to_string(i));
        max_abs = std::max(max_abs, diff);
        squared += diff * diff;
        reference_squared += expected[i] * expected[i];
    }
    ++checks;
    std::printf("PASS %s elements=%zu max_abs=%.9g relative_l2=%.9g\n", name.c_str(),
                got.size(), double(max_abs), double(std::sqrt(squared / std::max(reference_squared, 1e-30L))));
}

rows project(const gguf_tensor & t, const rows & x, const std::string & name) {
    const int64_t n = M::block;
    const cpu::wmat_view w{t.data, t.type, t.ne[0], t.ne[1], size_t(row_bytes(t.type, t.ne[0]))};
    if (x.size() != size_t(n * w.n_in)) throw error("checkpoint input shape mismatch");
    rows reference;
    for (const auto * lane : cpu::available_lanes()) {
        const auto label = name + "/" + cpu::lane_name(*lane);
        rows y(size_t(n * w.n_out)), chunked(y.size()), single(y.size());
        cpu::matmul(*lane, nullptr, w, x.data(), w.n_in, n, y.data(), w.n_out);
        if (reference.empty()) reference = y;
        else exact(label + "/generic", y, reference);
        cpu::matmul(*lane, nullptr, w, x.data(), w.n_in, 3, chunked.data(), w.n_out);
        cpu::matmul(*lane, nullptr, w, x.data() + 3 * w.n_in, w.n_in, n - 3,
                    chunked.data() + 3 * w.n_out, w.n_out);
        exact(label + "/chunks3+5", chunked, y);
        for (int64_t r = 0; r < n; ++r)
            cpu::matvec(*lane, nullptr, w, x.data() + r * w.n_in, single.data() + r * w.n_out);
        exact(label + "/matvec", single, y);
    }
    return reference;
}

rows norm(const rows & x, const float * scale, int width, const std::string & name) {
    rows actual = x;
    std::vector<long double> expected(x.size());
    for (size_t first = 0; first < x.size(); first += width) {
        long double sum = 0;
        for (int i = 0; i < width; ++i) sum += (long double) x[first + i] * x[first + i];
        const long double gain = 1 / std::sqrt(sum / width + (long double) M::eps);
        for (int i = 0; i < width; ++i) expected[first + i] = x[first + i] * gain * scale[i];
        normalize(actual.data() + first, scale, width);
    }
    close(name, actual, expected);
    return actual;
}

void convolution(const rows & x, const float * base, const rows & coeff, int side,
                   const std::string & name) {
    rows actual = x;
    std::vector<long double> expected(x.size());
    for (int t = 0; t < M::block; ++t) {
        for (int i = 0; i < M::width; ++i) {
            const auto group = i / M::group;
            const auto c = (4 * t + 2 * side) * groups + group;
            expected[t * M::width + i] = ((long double) base[2 * side * M::width + i] + coeff[c]) * x[t * M::width + i];
            if (t) expected[t * M::width + i] +=
                ((long double) base[(2 * side + 1) * M::width + i] + coeff[c + groups]) * x[(t - 1) * M::width + i];
        }
    }
    convolve(actual, base, coeff, side);
    close(name, actual, expected);
}

void rotary(const rows & keys, int head, int pos, const std::string & name) {
    const auto first = keys.begin() + head * M::dim;
    rows actual(first, first + M::dim);
    std::vector<long double> expected(M::dim);
    for (int i = 0; i < M::dim / 2; ++i) {
        const long double phase = pos * std::pow((long double) M::theta, -(long double) i / (M::dim / 2));
        const long double c = std::cos(phase), s = std::sin(phase);
        expected[i] = first[i] * c - first[i + M::dim / 2] * s;
        expected[i + M::dim / 2] = first[i] * s + first[i + M::dim / 2] * c;
    }
    rotate(actual.data(), pos);
    close(name, actual, expected);
}

} // namespace

int main() try {
    const char * path = std::getenv("MAYA_TEST_DFLASH2_GGUF");
    if (!path || !*path) {
        std::puts("SKIP: set MAYA_TEST_DFLASH2_GGUF for real-checkpoint CPU component checks");
        return 77;
    }
    const auto file = gguf_model_file::open_file(path);
    std::string architecture;
    if (!file->get("general.architecture", architecture) || architecture != "dflash")
        throw error("expected a DFlash2 drafter GGUF, not target-model weights");
    std::printf("Checkpoint CPU components; available lanes:");
    for (const auto * lane : cpu::available_lanes()) std::printf(" %s", cpu::lane_name(*lane).c_str());
    std::puts("");
    const auto fc = project(matrix(*file, "fc.weight", M::width * int64_t(M::taps.size()), M::width),
                             signal(M::block * M::width * M::taps.size(), 577), "fc");
    norm(fc, scales(*file, "enc.output_norm.weight", M::width), M::width, "encoder_norm");
    for (const int layer : {0, int(M::taps.size() - 1)}) {
        const auto p = "blk." + std::to_string(layer) + ".";
        const auto input = signal(M::block * M::width, 100 + layer);
        const auto key = project(matrix(*file, p + "attn_k.weight", M::width, stride), input, p + "context_k");
        project(matrix(*file, p + "attn_v.weight", M::width, stride), input, p + "context_v");
        const auto normalized_key = norm(key, scales(*file, p + "attn_k_norm.weight", M::dim), M::dim, p + "key_norm");
        for (const int head : {0, 1}) for (const int pos : {0, 1, 65535, 1048575})
            rotary(normalized_key, head, pos, p + "rope/head" + std::to_string(head) + "/pos" + std::to_string(pos));
        for (const std::string kind : {"attn", "ffn"}) {
            const auto normalized = norm(input, scales(*file, p + kind + "_norm.weight", M::width), M::width, p + kind + "_norm");
            const auto coeff = project(matrix(*file, p + kind + "_conv_proj.weight", M::width, 4 * groups), normalized, p + kind + "_coeff");
            const float * base = scales(*file, p + kind + "_conv_base", 4 * M::width);
            for (const int side : {0, 1}) convolution(normalized, base, coeff, side, p + kind + "_conv/side" + std::to_string(side));
        }
    }
    std::printf("PASS checkpoint_components checks=%d; no target-model generation or serving admission tested\n", checks);
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
