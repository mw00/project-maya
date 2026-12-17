// CPU-only test for src/hy4/hy4_kv_codec.hpp: the B3a payload layer.
//
//   g++ -std=c++20 -I src tests/hy4_kv_codec_test.cpp -o /tmp/hy4_kv_codec_test
//   /tmp/hy4_kv_codec_test
//
// Covers: pack/unpack round-trip for all six kinds (lat with SWA tails, pool,
// ivg, hring, pics, tokens), the fixed layer order inside a blob, 16B alignment,
// content-id determinism / sensitivity, and rejection of malformed row views.
// No CUDA, no model, no SQLite: LayerViews is a pure host-side view.
#include "../src/hy4/hy4_kv_codec.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace hy4;
using namespace hy4::kv_codec;

static Hy4Expect make_expect() {
    Hy4Expect ex;
    ex.identity = "unit-test-hy4-identity";
    ex.n_layer = 2;
    ex.kv_lora = 12;
    ex.rope = 4;
    ex.ix_dim = 8;                       // pool row = 8 * 2 = 16B, ivg row = 32B
    ex.ix_kpool = 2;
    ex.n_swa = 4;
    ex.max_ctx = 1024;
    ex.kv_fmt = 0;
    ex.kv_rb = 32;                       // (12 + 4) * 2, 16B aligned
    ex.pool_b = 2;
    ex.ring = 2;
    ex.hring_bytes = 32;                 // [1][8] float
    ex.format_version = 1;
    return ex;
}

static std::vector<uint8_t> filled(size_t rows, size_t rb, uint8_t seed) {
    std::vector<uint8_t> b(rows * rb);
    for (size_t i = 0; i < b.size(); ++i) b[i] = (uint8_t) (seed + i);
    return b;
}

static void check_roundtrip(const Hy4Expect& ex, Kind kind, const LayerViews& src,
                            LayerViews& dst, const SegmentCodec& codec) {
    std::vector<uint8_t> blob, again;
    std::string err;
    const bool packed = codec.pack(ex, kind, src, blob, err);
    if (!packed) std::fprintf(stderr, "pack(kind %d): %s\n", (int) kind, err.c_str());
    assert(packed);
    assert(err.empty());
    assert(!blob.empty());
    assert((blob.size() & 15) == 0);                     // uint4 alignment
    assert(codec.unpack(ex, kind, blob, dst, err));
    assert(err.empty());
    assert(codec.pack(ex, kind, dst, again, err));
    assert(again == blob);                               // byte-for-byte stable
    // identity is content-addressed: same bytes -> same id, one byte -> new id
    const std::string id = codec.identity(ex, kind, 4, blob);
    assert(id.size() == 32);
    assert(id == codec.identity(ex, kind, 4, blob));
    std::vector<uint8_t> changed = blob;
    changed[changed.size() / 2] ^= 0x5a;
    assert(id != codec.identity(ex, kind, 4, changed));
}

int main() {
    const Hy4Expect ex = make_expect();
    const SegmentCodec codec;
    const size_t rb = ex.kv_rb, prb = (size_t) ex.ix_dim * ex.pool_b;
    const size_t irb = 2 * (size_t) ex.ix_dim * ex.pool_b;

    // ---- lat: two indexed layers (4 rows each) + one SWA tail (2 rows) ------
    auto a = filled(4, rb, 0x10), b = filled(4, rb, 0x40), s = filled(2, rb, 0x70);
    auto a2 = filled(4, rb, 0x10), b2 = filled(4, rb, 0x40), s2 = filled(2, rb, 0x70);
    LayerViews lv, lv2;
    lv.lat.push_back({a.data(), 4, rb, nullptr, 0});
    lv.lat.push_back({b.data(), 4, rb, nullptr, 0});
    lv.swa.push_back({s.data(), 2, rb, nullptr, 2});
    lv2.lat.push_back({a2.data(), 4, rb, nullptr, 0});
    lv2.lat.push_back({b2.data(), 4, rb, nullptr, 0});
    lv2.swa.push_back({s2.data(), 2, rb, nullptr, 2});
    check_roundtrip(ex, Kind::Lat, lv, lv2, codec);
    assert(a == a2 && b == b2 && s == s2);
    {
        std::vector<uint8_t> blob;
        std::string err;
        assert(codec.pack(ex, Kind::Lat, lv, blob, err));
        assert(blob.size() == 4 * rb + 4 * rb + 2 * rb);
        assert(std::memcmp(blob.data(), a.data(), 4 * rb) == 0);
        assert(std::memcmp(blob.data() + 8 * rb, s.data(), 2 * rb) == 0);
    }

    // ---- pool / ivg: one run per indexed layer ------------------------------
    auto p0 = filled(2, prb, 0x01), p1 = filled(2, prb, 0x02);
    auto q0 = filled(2, prb, 0x01), q1 = filled(2, prb, 0x02);
    LayerViews pv, pv2;
    pv.pool.push_back({p0.data(), 2, prb, nullptr, 0});
    pv.pool.push_back({p1.data(), 2, prb, nullptr, 0});
    pv2.pool.push_back({q0.data(), 2, prb, nullptr, 0});
    pv2.pool.push_back({q1.data(), 2, prb, nullptr, 0});
    check_roundtrip(ex, Kind::Pool, pv, pv2, codec);
    assert(p0 == q0 && p1 == q1);

    auto i0 = filled(2, irb, 0x81), i1 = filled(2, irb, 0x91);
    auto j0 = filled(2, irb, 0x81), j1 = filled(2, irb, 0x91);
    LayerViews iv, iv2;
    iv.ivg.push_back({i0.data(), 2, irb, nullptr, 2});
    iv.ivg.push_back({i1.data(), 2, irb, nullptr, 2});
    iv2.ivg.push_back({j0.data(), 2, irb, nullptr, 2});
    iv2.ivg.push_back({j1.data(), 2, irb, nullptr, 2});
    check_roundtrip(ex, Kind::Ivg, iv, iv2, codec);
    assert(i0 == j0 && i1 == j1);

    // ---- hring: exactly one [1][n_embd] float row ---------------------------
    auto h = filled(1, ex.hring_bytes, 0xa0), h2 = filled(1, ex.hring_bytes, 0xa0);
    LayerViews hv, hv2;
    hv.hring = {h.data(), 1, ex.hring_bytes, nullptr, 3};
    hv2.hring = {h2.data(), 1, ex.hring_bytes, nullptr, 3};
    check_roundtrip(ex, Kind::Hring, hv, hv2, codec);
    assert(h == h2);

    // ---- pics / tokens: checkpoint metadata --------------------------------
    std::vector<std::pair<int64_t, uint64_t>> pics{{0, 0x1234}, {7, 0xabcd}};
    std::vector<std::pair<int64_t, uint64_t>> pics2(2);
    std::vector<int32_t> toks{1, 2, 3, 4, 5};
    std::vector<int32_t> toks2(toks.size());
    LayerViews mv, mv2;
    mv.pics = pics.data(); mv.n_pics = pics.size();
    mv.tokens = toks.data(); mv.n_tokens = toks.size();
    mv2.pics = pics2.data(); mv2.n_pics = pics2.size();
    mv2.tokens = toks2.data(); mv2.n_tokens = toks2.size();
    check_roundtrip(ex, Kind::Pics, mv, mv2, codec);
    check_roundtrip(ex, Kind::Tokens, mv, mv2, codec);
    assert(pics == pics2 && toks == toks2);

    // ---- malformed views are refused ---------------------------------------
    std::string err;
    std::vector<uint8_t> blob;
    LayerViews bad;
    bad.lat.push_back({a.data(), 4, rb - 1, nullptr, 0});       // wrong stride
    assert(!codec.pack(ex, Kind::Lat, bad, blob, err));
    bad.lat[0].rb = rb;
    bad.lat[0].rows = 0;                                        // empty run
    assert(!codec.pack(ex, Kind::Lat, bad, blob, err));
    LayerViews badh;
    badh.hring = {h.data(), 2, ex.hring_bytes, nullptr, 0};     // hring != 1 row
    assert(!codec.pack(ex, Kind::Hring, badh, blob, err));
    assert(!err.empty());
    std::vector<uint8_t> short_blob(blob.size() ? blob.size() : 16);
    assert(!codec.unpack(ex, Kind::Pics, short_blob, mv2, err));

    std::puts("hy4_kv_codec_test: PASS");
    return 0;
}
