// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/gguf-quant-blocks.md
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace maya::quantreg {

// Core quant-decoder registry. Each entry names a family, its block geometry
// and its CPU reference codec. GPU kernel selection and speed tuning are not
// part of this layer.
enum family : uint32_t {
    exl3 = 0x01, mxfp8 = 0x02, nvfp4 = 0x03, iq1_s = 0x04,
    iq1_m = 0x05, iq2_xxs = 0x06, iq2_xs = 0x07, iq2_s = 0x08,
    iq3_xxs = 0x09, iq3_s = 0x0a, iq4_nl = 0x0b, iq4_xs = 0x0c,
    mxfp4 = 0x0d
};

struct geometry {
    uint32_t values_per_block = 0;
    uint32_t bytes_per_block  = 0;
};

struct entry {
    uint32_t    family = 0;
    const char *name = nullptr;
    geometry    block{};
    // Optional per-entry decode hook (packed blocks -> floats). Null uses the
    // built-in reference decoder for the family.
    int (*decode)(uint32_t family, const uint8_t * src, uint32_t values, float * dst) = nullptr;
};

// Block geometry, row byte size (0 when n_in is not a multiple of the block),
// and reference codec of one family. Rows hold n_in values as consecutive blocks.
geometry geometry_of(uint32_t family);
size_t   row_bytes(uint32_t family, uint32_t n_in);
int      decode_row_ref(uint32_t family, const uint8_t * src, uint32_t n_in, float * dst);
int      pack_row_ref(uint32_t family, const float * src, uint32_t n_in, uint8_t * dst);
// y[n_out] = W[n_out, n_in] * x[n_in] through the reference decode and a fixed
// accumulation order. Returns 0 on success.
int      gemv_ref(uint32_t family, const uint8_t * weights, const float * x, uint32_t n_in, uint32_t n_out,
                  float * y);

class Registry {
public:
    // Adds a unique entry; returns false for a duplicate family or name, an
    // empty name or an invalid zero geometry.
    bool add(const entry & item);
    const entry *find(uint32_t family) const;
    const entry *find_name(const char * name) const;
    size_t size() const { return items_.size(); }
    std::string check() const;

private:
    std::vector<entry> items_;
};

const Registry &builtin();

}  // namespace maya::quantreg
