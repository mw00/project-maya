// Project Maya - Maya-Core
//
// The engine's side of residual steering: a control vector or a refusal direction read from a GGUF file
// (llama.cpp's `controlvector` format: one F32 tensor `direction.<layer>` of the model's hidden size per layer,
// `controlvector.model_hint` for the model it was fitted for), the table the backend takes (q4_backend.h,
// steer_table), and the arithmetic of one residual row, which the CPU reference calls from its forward and the GPU
// backends implement in their own kernels.
//
// The file format is llama.cpp's, as its `common_control_vector_load` reads it; the flags are Maya's
// (docs/SETTINGS.md, DeepSeek's `--ablate`): `--control-vector-scaled FILE:SCALE`, `--control-vector-layer-range`,
// `--cvec-mode add|project`, `--cvec-dir per-layer|single:L`, and `--ablate FILE --ablate-layer N --ablate-scale F`
// for a refusal direction (maya.ablate.scale in the file's metadata is its own strength).
#pragma once

#include "q4_backend.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace q4 {

// What the engine's flags say about the file(s). Defaults: the control vector's layers 1 .. the last, its stock
// additive mode, per-layer directions; a refusal direction's layer from the file, its scale from the file's
// metadata (1 without one).
struct steer_load_options {
    int    first   = -1;    // control vectors: the first steered layer (-1: 1; past the model's last: an error)
    int    last    = -1;    // the last steered layer (-1 or past the model: the last layer)
    bool   project = false; // control vectors: project the direction out (--cvec-mode project) instead of adding it
    int    single  = -1;    // control vectors: use layer `single`'s direction everywhere (-1: each layer's own; 1 to
                            // the last, another an error)
    int    layer   = -1;    // ablation: the direction.N to project (-1: the file's only direction)
    double scale   = 0.0;   // ablation: the scale (0: the file's maya.ablate.scale, else 1)
};

// Reads a control vector from one or more files, each with its scale (the rows of the files are summed, as
// llama.cpp's loader does), and builds the table over the model's layers. Throws q4::error for a file that is not
// a control vector for this model (another architecture, a tensor that is not `direction.<l>` of n_embd F32, no
// direction in the requested layers), naming the file. `notes` gets a line for what is odd but usable (a
// model_hint for another model).
steer_table load_control_vector(const std::vector<std::pair<std::string, float>> & files,
                                const steer_load_options & opt, int64_t n_layer, int64_t n_embd,
                                std::vector<std::string> * notes = nullptr);

// Reads one refusal direction from a control vector file and builds the table that projects it out of every
// layer's writes. `opt.layer` picks `direction.<layer>`; -1 takes the file's only direction (an error when it
// holds several). `opt.scale` is the strength; 0 takes the file's `maya.ablate.scale`, else 1.
steer_table load_refusal_direction(const std::string & file, const steer_load_options & opt, int64_t n_layer,
                                   int64_t n_embd, std::vector<std::string> * notes = nullptr);

// One row of n floats: h += s * dir (add), or h -= s * (h . dir) * dir (project). Scalar, in this order, no FMA.
inline void steer_row(float * row, int64_t n, const float * dir, float s, bool add) {
    if (add) {
        for (int64_t j = 0; j < n; ++j) {
            row[j] = row[j] + s * dir[j];
        }
        return;
    }
    float d = 0.0f;
    for (int64_t j = 0; j < n; ++j) {
        d = d + row[j] * dir[j];
    }
    const float k = s * d;
    for (int64_t j = 0; j < n; ++j) {
        row[j] = row[j] - k * dir[j];
    }
}

// Layer `layer`'s rows: n_rows rows of row_len floats, n_rows * row_len / n_embd of them the residual streams
// (each stream of n_embd floats is steered with the same direction row). Does nothing when the table has no
// direction there (scale 0). The CPU reference calls it for the write (row_len n_embd) and for the streams.
inline void steer_rows(const steer_table & t, int64_t layer, float * rows, int64_t n_rows, int64_t row_len) {
    if (layer < 0 || (size_t) layer >= t.scale.size() || t.scale[(size_t) layer] == 0.0f || t.n_embd <= 0) {
        return;
    }
    if ((size_t) (layer + 1) * (size_t) t.n_embd > t.dir.size() || row_len <= 0 || row_len % t.n_embd != 0) {
        return;
    }
    const float * dir = t.dir.data() + (size_t) layer * (size_t) t.n_embd;
    const float   s   = t.scale[(size_t) layer];
    const int64_t streams = row_len / t.n_embd;
    for (int64_t r = 0; r < n_rows; ++r) {
        for (int64_t k = 0; k < streams; ++k) {
            steer_row(rows + (r * streams + k) * t.n_embd, t.n_embd, dir, s, t.add);
        }
    }
}

// A line for the log: "project:4-44", "add:1-41:single22", with the layers it covers and its mode.
std::string describe_steer(const steer_table & t);

}  // namespace q4
