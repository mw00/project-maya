// Project Maya - nemochonk
//
// Refusal-direction steering for maya-nemochonk: loads a unit direction from a GGUF control vector file
// (`general.architecture = "controlvector"`, F32 tensor `direction.<layer>` of length n_embd, optional
// `maya.ablate.scale` metadata), builds the per-layer steer_table (nc_backend.h), and provides the exact
// row-wise projection y <- y - scale * (y . dir) * dir applied to every trunk sublayer's residual write
// (mixer_out and ffn_out) right before wide_write into the 3-stream wide residual.
#pragma once

#include "nc_backend.h"

#include <cstdint>
#include <string>
#include <vector>

namespace nc {

struct steer_load_options {
    int    layer = -1;   // 1-based direction.<layer> to load (-1: the file's only direction)
    double scale = 0.0;  // projection strength (0: file's maya.ablate.scale, else 1.0)
};

// Loads one refusal direction from a control vector GGUF and returns a steer_table covering all n_layer trunk blocks.
// Accepts 1-based direction.<l> tensors with 1 <= l <= n_layer (so both single-layer direction.1 files and full
// multi-layer candidate files 1..n_layer work). Throws nc::error on malformed or incompatible files.
steer_table load_refusal_direction(const std::string & file, const steer_load_options & opt, int64_t n_layer,
                                   int64_t n_embd, std::vector<std::string> * notes = nullptr);

// Projects unit direction `dir` out of one row: row <- row - (s * dot(row, dir)) * dir.
inline void steer_row(float * row, int64_t n, const float * dir, float s) {
    float d = 0.0f;
    for (int64_t j = 0; j < n; ++j) {
        d = d + row[j] * dir[j];
    }
    const float k = s * d;
    for (int64_t j = 0; j < n; ++j) {
        row[j] = row[j] - k * dir[j];
    }
}

// Applies ablation projection for `layer` to `n_rows` rows of length `row_len` (a multiple of t.n_embd).
inline void steer_rows(const steer_table & t, int64_t layer, float * rows, int64_t n_rows, int64_t row_len) {
    if (layer < 0 || (size_t) layer >= t.scale.size() || t.scale[(size_t) layer] == 0.0f || t.n_embd <= 0) {
        return;
    }
    if ((size_t) (layer + 1) * (size_t) t.n_embd > t.dir.size() || row_len <= 0 || row_len % t.n_embd != 0) {
        return;
    }
    const float * dir     = t.dir.data() + (size_t) layer * (size_t) t.n_embd;
    const float   s       = t.scale[(size_t) layer];
    const int64_t streams = row_len / t.n_embd;
    for (int64_t r = 0; r < n_rows; ++r) {
        for (int64_t k = 0; k < streams; ++k) {
            steer_row(rows + (r * streams + k) * t.n_embd, t.n_embd, dir, s);
        }
    }
}

// Short log description, e.g. "ablate:0-39".
std::string describe_steer(const steer_table & t);

}  // namespace nc
