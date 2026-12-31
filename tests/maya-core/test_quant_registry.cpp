// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/gguf-quant-blocks.md
#include "include/maya/quant_registry.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace maya::quantreg;

void require(bool ok, const char * what) {
    if (!ok) throw std::runtime_error(std::string("quant registry test failed: ") + what);
}

std::vector<float> source(uint32_t n, float salt) {
    std::vector<float> v(n);
    for (uint32_t i = 0; i < n; ++i) {
        v[i] = static_cast<float>(std::sin(static_cast<double>(i + 1) * 0.41 + salt) * 1.7);
    }
    return v;
}

void registry_checks() {
    const Registry &r = builtin();
    require(r.size() == 13 && r.check().empty(), "builtin registry shape");
    require(r.find(exl3) && std::strcmp(r.find(exl3)->name, "EXL3") == 0, "exl3 entry");
    require(r.find(mxfp8) && std::strcmp(r.find(mxfp8)->name, "MXFP8") == 0, "mxfp8 entry");
    require(r.find(nvfp4) && std::strcmp(r.find(nvfp4)->name, "NVFP4") == 0, "nvfp4 entry");
    require(r.find(mxfp4) && std::strcmp(r.find(mxfp4)->name, "MXFP4") == 0, "mxfp4 entry");
    for (uint32_t f = iq1_s; f <= iq4_xs; ++f) {
        const entry *e = r.find(f);
        require(e && e->block.values_per_block > 0 && e->block.bytes_per_block > 0, "iq entry found");
        require(r.find_name(e->name) == e, "name lookup");
    }
    require(!r.find(999) && !r.find_name("none") && !r.find_name(nullptr), "missing lookups");
    require(geometry_of(mxfp8).values_per_block == 32 && geometry_of(mxfp8).bytes_per_block == 33, "mxfp8 geometry");
    require(geometry_of(nvfp4).values_per_block == 16 && geometry_of(nvfp4).bytes_per_block == 9, "nvfp4 geometry");
    require(geometry_of(mxfp4).values_per_block == 32 && geometry_of(mxfp4).bytes_per_block == 17, "mxfp4 geometry");
    require(geometry_of(exl3).values_per_block == 256 && geometry_of(exl3).bytes_per_block == 130, "exl3 geometry");
    require(geometry_of(iq1_s).values_per_block == 256 && geometry_of(iq1_s).bytes_per_block == 50, "iq1_s geometry");
    require(geometry_of(iq1_m).values_per_block == 256 && geometry_of(iq1_m).bytes_per_block == 56, "iq1_m geometry");
    require(geometry_of(999).values_per_block == 0, "unknown geometry");
    require(row_bytes(mxfp8, 64) == 66 && row_bytes(nvfp4, 32) == 18 && row_bytes(mxfp4, 64) == 34, "row bytes");
    require(row_bytes(mxfp8, 33) == 0 && row_bytes(mxfp4, 33) == 0 && row_bytes(999, 64) == 0 && row_bytes(mxfp8, 0) == 0, "bad row bytes");
}

void codec_checks() {
    // MXFP8, NVFP4 and MXFP4 pack and decode within their block precision.
    for (uint32_t family : {static_cast<uint32_t>(mxfp8), static_cast<uint32_t>(nvfp4), static_cast<uint32_t>(mxfp4)}) {
        const uint32_t n = 64;
        auto src = source(n, 0.2f);
        std::vector<uint8_t> packed(row_bytes(family, n));
        std::vector<float> out(n);
        require(pack_row_ref(family, src.data(), n, packed.data()) == 0, "pack");
        require(decode_row_ref(family, packed.data(), n, out.data()) == 0, "decode");
        double err = 0, mag = 0;
        for (uint32_t i = 0; i < n; ++i) {
            require(std::isfinite(out[i]), "finite");
            err += std::fabs(out[i] - src[i]);
            mag += std::fabs(src[i]);
        }
        require(err / mag < (family == mxfp8 ? 0.08 : 0.35), "decode accuracy");
        std::vector<float> out2(n);
        require(decode_row_ref(family, packed.data(), n, out2.data()) == 0, "decode again");
        require(std::memcmp(out.data(), out2.data(), n * sizeof(float)) == 0, "decode deterministic");
    }

    // EXL3 CPU reference stub: packs and decodes without blowing up.
    auto ex_src = source(256, 1.1f);
    std::vector<uint8_t> ex_packed(row_bytes(exl3, 256));
    std::vector<float> ex_out(256);
    require(pack_row_ref(exl3, ex_src.data(), 256, ex_packed.data()) == 0, "exl3 pack");
    require(decode_row_ref(exl3, ex_packed.data(), 256, ex_out.data()) == 0, "exl3 decode");
    for (uint32_t i = 0; i < 256; ++i) {
        require(std::isfinite(ex_out[i]), "exl3 finite");
        require(std::fabs(ex_out[i] - ex_src[i]) < 0.75f, "exl3 stub accuracy");
    }
    auto ex_src2 = source(256, 2.3f);
    std::vector<uint8_t> ex_packed2(ex_packed.size());
    std::vector<float> ex_out2(256);
    require(pack_row_ref(exl3, ex_src2.data(), 256, ex_packed2.data()) == 0, "exl3 pack 2");
    require(decode_row_ref(exl3, ex_packed2.data(), 256, ex_out2.data()) == 0, "exl3 decode 2");
    require(std::memcmp(ex_out.data(), ex_out2.data(), 256 * sizeof(float)) != 0, "exl3 input changes");

    // IQ families: geometry, deterministic finite stubs, changing bytes changes output.
    for (uint32_t f = iq1_s; f <= iq4_xs; ++f) {
        const geometry g = geometry_of(f);
        const uint32_t n = g.values_per_block * 2;
        auto src = source(n, static_cast<float>(f));
        std::vector<uint8_t> packed(row_bytes(f, n));
        std::vector<float> out(n), out2(n), out3(n);
        require(pack_row_ref(f, src.data(), n, packed.data()) == 0, "iq pack");
        require(decode_row_ref(f, packed.data(), n, out.data()) == 0, "iq decode");
        require(decode_row_ref(f, packed.data(), n, out2.data()) == 0, "iq decode repeat");
        require(std::memcmp(out.data(), out2.data(), n * sizeof(float)) == 0, "iq deterministic");
        for (float v : out) require(std::isfinite(v), "iq finite");
        auto src2 = source(n, static_cast<float>(f) + 3.0f);
        std::vector<uint8_t> packed2(packed.size());
        require(pack_row_ref(f, src2.data(), n, packed2.data()) == 0, "iq pack 2");
        require(decode_row_ref(f, packed2.data(), n, out3.data()) == 0, "iq decode 2");
        require(std::memcmp(out.data(), out3.data(), n * sizeof(float)) != 0, "iq input changes output");
    }

    // Refusals.
    std::vector<uint8_t> buf(256);
    std::vector<float> out(256);
    require(decode_row_ref(mxfp8, nullptr, 32, out.data()) == -1, "null decode source");
    require(decode_row_ref(mxfp8, buf.data(), 32, nullptr) == -1, "null decode dest");
    require(decode_row_ref(mxfp8, buf.data(), 33, out.data()) == -1, "bad alignment");
    require(decode_row_ref(999, buf.data(), 32, out.data()) == -1, "unknown family decode");
    require(pack_row_ref(mxfp8, out.data(), 33, buf.data()) == -1, "bad alignment pack");
}

void gemv_checks() {
    const uint32_t n_in = 64, n_out = 3;
    auto x = source(n_in, 0.6f);
    for (uint32_t family : {static_cast<uint32_t>(mxfp8), static_cast<uint32_t>(nvfp4),
                            static_cast<uint32_t>(mxfp4), static_cast<uint32_t>(exl3)}) {
        const uint32_t in = family == exl3 ? 256u : 64u;
        auto xr = source(in, 0.6f);
        const size_t rb = row_bytes(family, in);
        std::vector<uint8_t> weights(rb * n_out);
        std::vector<float> rows(in);
        for (uint32_t o = 0; o < n_out; ++o) {
            auto row = source(in, static_cast<float>(o) + 0.1f);
            require(pack_row_ref(family, row.data(), in, weights.data() + static_cast<size_t>(o) * rb) == 0,
                    "gemv pack");
        }
        std::vector<float> y(n_out);
        require(gemv_ref(family, weights.data(), xr.data(), in, n_out, y.data()) == 0, "gemv");
        for (uint32_t o = 0; o < n_out; ++o) {
            require(decode_row_ref(family, weights.data() + static_cast<size_t>(o) * rb, in, rows.data()) == 0,
                    "gemv decode row");
            double want = 0;
            for (uint32_t i = 0; i < in; ++i) want += static_cast<double>(rows[i]) * xr[i];
            require(std::fabs(static_cast<double>(y[o]) - want) < 1e-3 * (1.0 + std::fabs(want)), "gemv result");
        }
        require(gemv_ref(family, weights.data(), xr.data(), in, 0, y.data()) == -1, "gemv zero outputs refused");
    }
    std::vector<float> y(n_out);
    require(gemv_ref(mxfp8, nullptr, x.data(), n_in, n_out, y.data()) == -1, "gemv null refused");
    require(gemv_ref(mxfp8, nullptr, x.data(), n_in, n_out, nullptr) == -1, "gemv null out refused");
}

void registry_add_checks() {
    Registry r;
    entry e{};
    e.family = 1000;
    e.name = "custom";
    e.block = {8, 16};
    require(r.add(e), "add custom entry");
    require(r.find(1000) == r.find_name("custom") && r.size() == 1, "find custom");
    entry dup = e;
    dup.name = "other";
    require(!r.add(dup), "duplicate family refused");
    dup.family = 1001;
    dup.name = "custom";
    require(!r.add(dup), "duplicate name refused");
    entry bad = e;
    bad.family = 1002;
    bad.name = "";
    require(!r.add(bad), "empty name refused");
    bad.name = "zero";
    bad.block.values_per_block = 0;
    require(!r.add(bad), "zero geometry refused");
    entry bad2 = e;
    bad2.family = mxfp8;
    bad2.name = "badmxfp8";
    bad2.block = {8, 16};
    require(r.add(bad2), "known family with wrong geometry added");
    require(!r.check().empty(), "registry check catches geometry mismatch");
}
}  // namespace

int main() {
    try {
        registry_checks();
        codec_checks();
        gemv_checks();
        registry_add_checks();
        std::cout << "Quant registry checks passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
