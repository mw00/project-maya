// Project Maya - qwen4moe
//
// q4_fitq.h - FITQ weights on the CPU, and a FITQ model folder read as the GGUF it stands for (docs/qwen4moe/FITQ.md).
//
// Specification: the FITQ weight file format, snapshot 1.0 (Morrowmake, https://github.com/Morrowmake/fitq, FORMAT.md:
// the document CC BY 4.0, its reference decoder (6.6) Apache-2.0). The decode functions in q4_fitq.cpp follow the
// reference decoder; the rest is written for this engine.
//
// A FITQ matrix W [N][K] is stored rotated, W~ = V W U^T (FORMAT.md 7.2), so
//     W x = R_out^-1( W~ . R_in(x) ),   R(x) = had_b(sigma . x),   R^-1(y) = sigma . had_b(y)
// with had_b the orthonormal Walsh-Hadamard transform of each block of b values (Sylvester order) and sigma the stored
// signs. W~ is a packed record (16 x 16 tiles of a trellis code: value (q - centre) * unit * s_row) or a plain8 record
// (bytes u: value (u - 128) * s_row). Its gguf_tensor has type T_FITQ, ne[0] = K (inputs), ne[1] = the outputs of the
// GGUF view, ne[2] = slices (routed experts: one record each, each with its own code), data = slice 0's record bytes,
// and fq = its side data. A lookup table (int8row or packedrow rows, the n-gram table) has type T_FITQ_TABLE.
#pragma once

#include "q4_gguf.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace q4 {

// One code type of FORMAT.md 6.1 (t2 .. t6): its stream geometry and value rule.
struct fitq_code {
    const char * name;
    int          bits2;      // bits a weight times 2 (t2p5: 5)
    int          L, kS, W;   // state bits, bits a step, u32 words of a 256-value tile
    int32_t      centre256;  // centre c = centre256 / 256
    int          kS_c;       // split-trellis codes: coarse bits a step (0: a monolithic SyAv code)
    int          f_bits;     // split-trellis: fine bits a weight
    int          q2;         // split-trellis: 1 for the Q2 coarse rule (t3p5), 0 for Q3
    uint32_t     sc, delta;  // split-trellis: r = sc * coarse + delta * fine
};
const fitq_code * fitq_codes();          // the seven code types, in the order of FORMAT.md's table
int               fitq_code_count();
int               fitq_code_index(const std::string & name);  // -1 when unknown

// One stored matrix record (packed or plain8) as the reader resolved it: pointers into the mapped file.
struct fitq_mat {
    int              code      = -1;      // index into fitq_codes(); -1: plain8
    float            unit      = 0.0f;    // packed: the record's unit
    int64_t          N = 0, K  = 0;       // the record's shape [N][K]
    int32_t          rot_in    = 1;       // input Hadamard block (1: no rotation, no signs)
    int32_t          rot_out   = 1;       // output Hadamard block
    const uint32_t * streams   = nullptr; // packed: the tiles, row-major tile order, W words each
    const uint8_t *  u8        = nullptr; // plain8: the bytes [N][K]
    const uint16_t * s_row     = nullptr; // FP16 [N]
    const uint32_t * out_signs = nullptr; // [ceil(N / 32)] when rot_out > 1
    const uint32_t * in_signs  = nullptr; // [ceil(K / 32)] when rot_in > 1 (shared by an input group)
    const uint8_t *  span        = nullptr;     // the record's parts in the file: from its first part's start ..
    uint64_t         span_bytes  = 0;           // .. to its last part's end (what the expert tiers place)
    uint64_t         span_offset = UINT64_MAX;  // absolute byte offset of span in the .fitq file (Direct I/O)
};

// One shard of a lookup table: R rows of d values.
struct fitq_shard {
    int              code   = -1;       // index into fitq_codes(); -1: int8row
    float            unit   = 0.0f;
    int64_t          rows   = 0;
    int64_t          stride = 0;        // packedrow: u32 words a row (FORMAT.md 5.6 S); int8row: d bytes
    const uint16_t * scale  = nullptr;  // FP16 [rows]
    const uint8_t *  data   = nullptr;  // packedrow streams or int8row bytes
};

// The per-tensor side data of a FITQ matrix or table.
struct fitq_side {
    std::vector<fitq_mat> mats;  // [slices]
    // The GGUF view's outputs: view row block b (of out_block rows) is stored row block rows_map[b]; empty: every
    // stored row in order. A row block is whole output rotation blocks (out_block % rot_out == 0).
    int32_t              out_block = 128;
    std::vector<int32_t> rows_map;
    // The GGUF view's inputs: stored input i reads view input in_perm[i]; empty: in order.
    std::vector<int32_t> in_perm;
    // tables (T_FITQ_TABLE): the shards, rows numbered across them in index order
    std::vector<fitq_shard> shards;
    int64_t                 dim = 0;

    int64_t view_rows() const;  // the outputs of the GGUF view (for slice 0)
};

// Decode one ring of nvals values (a multiple of 32; 256 for a 16 x 16 tile) to its q bytes (FORMAT.md 6.6).
void fitq_decode_ring(const fitq_code & c, const uint32_t * w, int nvals, uint8_t * q);

// The orthonormal Walsh-Hadamard transform of every block of b values of x[n], in place (b a power of two).
void fitq_had(float * x, int64_t n, int64_t b);

// y[t * ys + o] = the GGUF view of the matrix applied to x[t * xs + i], for T inputs; slice: the expert of a 3-D
// tensor. par(n, fn) runs fn(a, b) over [0, n) in parts (a thread pool's parallel_for); the transforms run on the
// calling thread.
void fitq_matmul_parts(const gguf_tensor & w, int64_t slice, const float * x, int64_t xs, int64_t T, float * y,
                       int64_t ys,
                       const std::function<void(int64_t, const std::function<void(int64_t, int64_t)> &)> & par);
void fitq_matmul(const gguf_tensor & w, int64_t slice, const float * x, int64_t xs, int64_t T, float * y, int64_t ys);

// The GGUF view of one slice as FP32 [view rows][K] (the original-basis weight; tests and small tensors).
void fitq_dequantize(const gguf_tensor & w, int64_t slice, float * out);

// One row of a lookup table decoded into out[dim].
void fitq_table_row(const gguf_tensor & t, uint64_t row, float * out);

// A FITQ model folder read as a qwen4exp GGUF (gguf_model_file::open_fitq holds the result)
struct fitq_model {
    std::string              dir;
    std::string              path;   // the .fitq file
    std::vector<gguf_kv>     kvs;
    std::vector<gguf_tensor> tensors;
    std::vector<std::string> notes;
    uint64_t                 file_bytes = 0, data_bytes = 0;
    std::shared_ptr<void>    keep;   // the mapping and buffers the tensors point into
};
fitq_model fitq_read_dir(const std::string & path);  // throws q4::error

// The one *.fitq file of a folder (or the folder of a given .fitq file or config.json); empty when there is none.
// Two or more .fitq files are ambiguous (FORMAT.md 2): q4::error. Never throws otherwise.
std::string fitq_file_of(const std::string & path);
bool        is_fitq_model(const std::string & path);  // never throws

}  // namespace q4
