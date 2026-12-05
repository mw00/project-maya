// Project Maya - qwen4moe
//
// test_fitq.cpp - the FITQ weights on the CPU (src/qwen4moe/q4_fitq.h, docs/qwen4moe/FITQ.md):
//   vectors      every test vector of the format (FORMAT.md 6.8, tests/qwen4moe/fitq_vectors.txt): the ring's q bytes,
//                their sum and weighted check, and the rotated weights of the first values (6.7), bit for bit
//   matmul       fitq_matmul of random records - every code type and plain8, with and without the input and output
//                rotations, a row-block map and an input permutation - against the format's arithmetic written here
//                once more in double precision (6.7, 7.2: W x = R_out^-1(W~ . R_in(x)))
//   dequantize   fitq_dequantize's rows times x against fitq_matmul
//
// Run from the repository root (the vectors file is read from tests/qwen4moe/).
#include "q4_fitq.h"
#include "q4_gguf.h"
#include "gpu/q4_test_util.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

float f16_bits_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31;
    const uint32_t e = (h >> 10) & 31u;
    const uint32_t m = h & 1023u;
    if (e == 0) {
        const float v = std::ldexp((float) m, -24);
        return s ? -v : v;
    }
    if (e == 31) {
        uint32_t b = s | 0x7f800000u | (m << 13);
        float    f;
        std::memcpy(&f, &b, 4);
        return f;
    }
    uint32_t b = s | ((e + 112u) << 23) | (m << 13);
    float    f;
    std::memcpy(&f, &b, 4);
    return f;
}

uint16_t f32_to_f16_bits(float x) {  // round to nearest even, finite normal range only (the test's scales)
    uint32_t b;
    std::memcpy(&b, &x, 4);
    const uint32_t s = (b >> 16) & 0x8000u;
    const int      e = (int) ((b >> 23) & 255u) - 127 + 15;
    uint32_t       m = b & 0x7fffffu;
    if (e <= 0 || e >= 31) {
        return (uint16_t) s;
    }
    uint32_t h   = s | ((uint32_t) e << 10) | (m >> 13);
    uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) {
        ++h;
    }
    return (uint16_t) h;
}

float bits_f32(uint32_t b) {
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

uint32_t f32_bits(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    return b;
}

struct vec_item {
    std::string           code;
    int                   ring = 256;
    bool                  has_unit = false, has_srow = false;
    uint32_t              unit = 0;
    uint16_t              srow = 0;
    std::vector<uint32_t> words;
    std::vector<int>      q;
    long long             sum = -1;
    uint32_t              check = 0;
    std::vector<uint32_t> w;
};

std::vector<vec_item> read_vectors(const std::string & path) {
    std::ifstream f(path);
    if (!f) {
        throw q4::error("cannot open " + path + " (run from the repository root)");
    }
    std::vector<vec_item> out;
    std::string           line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::istringstream ss(line);
        std::string        key;
        ss >> key;
        if (key == "code") {
            vec_item v;
            ss >> v.code;
            std::string r;
            if (ss >> r && r == "ring") {
                ss >> v.ring;
            }
            out.push_back(v);
            continue;
        }
        if (out.empty()) {
            throw q4::error("vectors: a line before the first code line: " + line);
        }
        vec_item & v = out.back();
        if (key == "unit") {
            std::string x;
            ss >> x;  // f32:XXXXXXXX
            v.unit     = (uint32_t) std::stoul(x.substr(x.find(':') + 1), nullptr, 16);
            v.has_unit = true;
        } else if (key == "srow") {
            std::string x;
            ss >> x;
            v.srow     = (uint16_t) std::stoul(x, nullptr, 16);
            v.has_srow = true;
        } else if (key == "words") {
            std::string x;
            while (ss >> x) {
                v.words.push_back((uint32_t) std::stoul(x, nullptr, 16));
            }
        } else if (key.rfind("q[", 0) == 0) {
            int x;
            while (ss >> x) {
                v.q.push_back(x);
            }
        } else if (key == "sum") {
            ss >> v.sum;
        } else if (key == "check") {
            std::string x;
            ss >> x;
            v.check = (uint32_t) std::stoul(x, nullptr, 16);
        } else if (key.rfind("w[", 0) == 0) {
            std::string x;
            while (ss >> x) {
                v.w.push_back((uint32_t) std::stoul(x, nullptr, 16));
            }
        } else {
            throw q4::error("vectors: unknown line: " + line);
        }
    }
    return out;
}

// the orthonormal Walsh-Hadamard transform of each block of b values, Sylvester order, in double (written apart
// from q4::fitq_had)
void had_ref(std::vector<double> & x, int64_t b) {
    if (b <= 1) {
        return;
    }
    const double s = 1.0 / std::sqrt((double) b);
    for (size_t o = 0; o < x.size(); o += (size_t) b) {
        for (int64_t h = 1; h < b; h <<= 1) {
            for (int64_t i = 0; i < b; i += 2 * h) {
                for (int64_t j = i; j < i + h; ++j) {
                    const double u = x[o + (size_t) j], w = x[o + (size_t) (j + h)];
                    x[o + (size_t) j]       = u + w;
                    x[o + (size_t) (j + h)] = u - w;
                }
            }
        }
        for (int64_t i = 0; i < b; ++i) {
            x[o + (size_t) i] *= s;
        }
    }
}

bool sign_bit(const std::vector<uint32_t> & s, int64_t i) { return (s[(size_t) (i >> 5)] >> (i & 31)) & 1u; }

// one random record of shape [N][K] (code -1: plain8) with its parts in owned buffers
struct rec {
    std::vector<uint32_t> streams;
    std::vector<uint8_t>  u8;
    std::vector<uint16_t> s_row;
    std::vector<uint32_t> out_signs, in_signs;
    q4::fitq_mat          m;
};

rec make_record(q4t::rng & r, int code, int64_t N, int64_t K, int rot_in, int rot_out) {
    rec x;
    x.m.code    = code;
    x.m.N       = N;
    x.m.K       = K;
    x.m.rot_in  = rot_in;
    x.m.rot_out = rot_out;
    if (code >= 0) {
        const q4::fitq_code & c = q4::fitq_codes()[code];
        x.streams.resize((size_t) ((N / 16) * (K / 16) * c.W));
        for (auto & w : x.streams) {
            w = r.u32();
        }
        x.m.streams = x.streams.data();
        x.m.unit    = bits_f32(f32_bits(0.03f + 0.1f * r.uniform(0.0f, 1.0f)) & 0xffffe000u);  // exact in fp32
    } else {
        x.u8.resize((size_t) (N * K));
        for (auto & b : x.u8) {
            b = (uint8_t) (r.u32() & 255u);
        }
        x.m.u8 = x.u8.data();
    }
    x.s_row.resize((size_t) N);
    for (auto & s : x.s_row) {
        s = f32_to_f16_bits(r.uniform(0.002f, 0.02f));
    }
    x.m.s_row = x.s_row.data();
    if (rot_out > 1) {
        x.out_signs.resize((size_t) ((N + 31) / 32));
        for (auto & w : x.out_signs) {
            w = r.u32();
        }
        x.m.out_signs = x.out_signs.data();
    }
    if (rot_in > 1) {
        x.in_signs.resize((size_t) ((K + 31) / 32));
        for (auto & w : x.in_signs) {
            w = r.u32();
        }
        x.m.in_signs = x.in_signs.data();
    }
    return x;
}

// the stored matrix W~ [N][K] in double: (q - c) * unit * s_row (6.7, in fp32 as the format says), q from the rings
std::vector<double> rotated_weights(const rec & x) {
    const int64_t       N = x.m.N, K = x.m.K;
    std::vector<double> W((size_t) (N * K));
    if (x.m.code < 0) {
        for (int64_t n = 0; n < N; ++n) {
            const float s = f16_bits_to_f32(x.s_row[(size_t) n]);
            for (int64_t k = 0; k < K; ++k) {
                W[(size_t) (n * K + k)] = (double) (((float) x.u8[(size_t) (n * K + k)] - 128.0f) * s);
            }
        }
        return W;
    }
    const q4::fitq_code & c  = q4::fitq_codes()[x.m.code];
    const float           cf = (float) c.centre256 / 256.0f;
    uint8_t               q[256];
    for (int64_t tr = 0; tr < N / 16; ++tr) {
        for (int64_t tc = 0; tc < K / 16; ++tc) {
            q4::fitq_decode_ring(c, x.streams.data() + (size_t) ((tr * (K / 16) + tc) * c.W), 256, q);
            for (int p = 0; p < 256; ++p) {  // tile order: row p / 16, column p % 16
                const int64_t n = tr * 16 + p / 16, k = tc * 16 + p % 16;
                const float   s = f16_bits_to_f32(x.s_row[(size_t) n]);
                W[(size_t) (n * K + k)] = (double) ((((float) q[p] - cf) * x.m.unit) * s);
            }
        }
    }
    return W;
}

// y (view rows) of the GGUF view for one input x (view inputs), from the format's arithmetic in double
std::vector<double> view_product(const rec & x, const std::vector<double> & W, const std::vector<int32_t> & rows_map,
                                 const std::vector<int32_t> & in_perm, const float * xv) {
    const int64_t       N = x.m.N, K = x.m.K;
    std::vector<double> xs((size_t) K);
    for (int64_t i = 0; i < K; ++i) {  // stored input i reads view input in_perm[i]
        xs[(size_t) i] = (double) xv[in_perm.empty() ? i : in_perm[(size_t) i]];
    }
    if (x.m.rot_in > 1) {  // R_in(x) = had(sigma . x)
        for (int64_t i = 0; i < K; ++i) {
            xs[(size_t) i] = sign_bit(x.in_signs, i) ? -xs[(size_t) i] : xs[(size_t) i];
        }
        had_ref(xs, x.m.rot_in);
    }
    std::vector<double> ys((size_t) N, 0.0);
    for (int64_t n = 0; n < N; ++n) {
        double s = 0.0;
        for (int64_t k = 0; k < K; ++k) {
            s += W[(size_t) (n * K + k)] * xs[(size_t) k];
        }
        ys[(size_t) n] = s;
    }
    if (x.m.rot_out > 1) {  // R_out^-1(y) = sigma . had(y)
        had_ref(ys, x.m.rot_out);
        for (int64_t n = 0; n < N; ++n) {
            ys[(size_t) n] = sign_bit(x.out_signs, n) ? -ys[(size_t) n] : ys[(size_t) n];
        }
    }
    std::vector<double> yv((size_t) N);
    for (int64_t r = 0; r < N; ++r) {  // view row block b is stored block rows_map[b]
        const int64_t sr = rows_map.empty() ? r : (int64_t) rows_map[(size_t) (r / 128)] * 128 + r % 128;
        yv[(size_t) r]   = ys[(size_t) sr];
    }
    return yv;
}

q4::gguf_tensor as_tensor(const rec & x, const q4::fitq_side & side) {
    q4::gguf_tensor t;
    t.name   = "test.weight";
    t.n_dims = 2;
    t.ne[0]  = x.m.K;
    t.ne[1]  = x.m.N;
    t.type   = q4::T_FITQ;
    t.data   = x.m.code >= 0 ? reinterpret_cast<const uint8_t *>(x.streams.data()) : x.u8.data();
    t.nbytes = x.m.code >= 0 ? 4 * x.streams.size() : x.u8.size();
    t.fq     = &side;
    return t;
}

}  // namespace

Q4T_CASE(vectors) {
    const std::vector<vec_item> items = read_vectors("tests/qwen4moe/fitq_vectors.txt");
    Q4T_CHECK(items.size() == 19, "19 vectors expected, %zu read", items.size());
    for (const vec_item & v : items) {
        const int ci = q4::fitq_code_index(v.code);
        Q4T_CHECK(ci >= 0, "unknown code %s", v.code.c_str());
        if (ci < 0) {
            continue;
        }
        const q4::fitq_code & c = q4::fitq_codes()[ci];
        std::vector<uint8_t>  q((size_t) v.ring);
        q4::fitq_decode_ring(c, v.words.data(), v.ring, q.data());
        bool same = true;
        for (size_t i = 0; i < v.q.size(); ++i) {
            same = same && (int) q[i] == v.q[i];
        }
        long long sum   = 0;
        uint32_t  check = 0;
        for (int p = 0; p < v.ring; ++p) {
            sum += q[(size_t) p];
            check += (uint32_t) (p + 1) * (uint32_t) q[(size_t) p];
        }
        Q4T_CHECK(same, "%s ring %d: the first %zu q values differ", v.code.c_str(), v.ring, v.q.size());
        Q4T_CHECK(sum == v.sum, "%s ring %d: sum %lld, the vector's %lld", v.code.c_str(), v.ring, sum, v.sum);
        Q4T_CHECK(check == v.check, "%s ring %d: check %08X, the vector's %08X", v.code.c_str(), v.ring,
                  (unsigned) check, (unsigned) v.check);
        if (v.has_unit && v.has_srow && !v.w.empty()) {
            const float unit = bits_f32(v.unit), s = f16_bits_to_f32(v.srow), cf = (float) c.centre256 / 256.0f;
            for (size_t i = 0; i < v.w.size(); ++i) {
                const float w = (((float) q[i] - cf) * unit) * s;
                Q4T_CHECK(f32_bits(w) == v.w[i], "%s: w[%zu] %08X, the vector's %08X", v.code.c_str(), i,
                          (unsigned) f32_bits(w), (unsigned) v.w[i]);
            }
        }
    }
}

Q4T_CASE(matmul) {
    q4t::rng r(0xf17c0001u);
    struct shape {
        int64_t N, K;
        int     rot_in, rot_out;
        bool    remap;
    };
    const shape shapes[] = {
        {128, 256, 1, 1, false},
        {256, 512, 128, 128, false},
        {256, 512, 512, 128, true},
        {384, 256, 256, 1, true},
    };
    double worst = 0.0;
    for (int code = -1; code < q4::fitq_code_count(); ++code) {
        for (const shape & sh : shapes) {
            rec           x = make_record(r, code, sh.N, sh.K, sh.rot_in, sh.rot_out);
            q4::fitq_side side;
            side.mats.push_back(x.m);
            if (sh.remap) {
                for (int64_t b = sh.N / 128 - 1; b >= 0; --b) {
                    side.rows_map.push_back((int32_t) b);
                }
                side.in_perm.resize((size_t) sh.K);
                for (int64_t i = 0; i < sh.K; ++i) {
                    side.in_perm[(size_t) i] = (int32_t) ((i * 7 + 3) % sh.K);  // a permutation: 7 is prime to K
                }
            }
            const q4::gguf_tensor     t  = as_tensor(x, side);
            const std::vector<double> W  = rotated_weights(x);
            const int64_t             T  = 3;
            std::vector<float>        xv = q4t::uniform_vec(r, (size_t) (T * sh.K));
            std::vector<float>        y((size_t) (T * sh.N), 0.0f);
            q4::fitq_matmul(t, 0, xv.data(), sh.K, T, y.data(), sh.N);
            for (int64_t c = 0; c < T; ++c) {
                const std::vector<double> ref = view_product(x, W, side.rows_map, side.in_perm, xv.data() + c * sh.K);
                double                    mx = 0.0, err = 0.0;
                for (int64_t n = 0; n < sh.N; ++n) {
                    mx  = std::max(mx, std::fabs(ref[(size_t) n]));
                    err = std::max(err, std::fabs((double) y[(size_t) (c * sh.N + n)] - ref[(size_t) n]));
                }
                const double rel = mx > 0.0 ? err / mx : err;
                worst            = std::max(worst, rel);
                Q4T_CHECK(rel <= 2e-5, "code %d N %lld K %lld rot %d/%d remap %d: |y - ref| / max|ref| = %.3g", code,
                          (long long) sh.N, (long long) sh.K, sh.rot_in, sh.rot_out, (int) sh.remap, rel);
            }
        }
    }
    q4t::record("fitq_matmul vs the format's arithmetic (double)", "rel", worst, 2e-5, worst <= 2e-5);
}

Q4T_CASE(dequantize) {
    q4t::rng r(0xf17c0002u);
    double   worst = 0.0;
    for (int code : {-1, 2, 4, 6}) {
        rec           x = make_record(r, code, 256, 256, 128, 128);
        q4::fitq_side side;
        side.mats.push_back(x.m);
        side.rows_map = {1, 0};
        const q4::gguf_tensor t  = as_tensor(x, side);
        std::vector<float>    Wd((size_t) (256 * 256));
        q4::fitq_dequantize(t, 0, Wd.data());
        std::vector<float> xv = q4t::uniform_vec(r, 256);
        std::vector<float> y(256);
        q4::fitq_matmul(t, 0, xv.data(), 256, 1, y.data(), 256);
        double mx = 0.0, err = 0.0;
        for (int n = 0; n < 256; ++n) {
            double s = 0.0;
            for (int k = 0; k < 256; ++k) {
                s += (double) Wd[(size_t) (n * 256 + k)] * (double) xv[(size_t) k];
            }
            mx  = std::max(mx, std::fabs(s));
            err = std::max(err, std::fabs(s - (double) y[(size_t) n]));
        }
        const double rel = mx > 0.0 ? err / mx : err;
        worst            = std::max(worst, rel);
        Q4T_CHECK(rel <= 2e-5, "code %d: dequantized rows . x vs fitq_matmul: %.3g", code, rel);
    }
    q4t::record("fitq_dequantize . x vs fitq_matmul", "rel", worst, 2e-5, worst <= 2e-5);
}

int main(int argc, char ** argv) { return q4t::run(argc, argv, "test_fitq"); }
