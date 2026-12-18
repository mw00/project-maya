// src/metal/q4_metal_impl.hpp - Q4Metal's private state, shared by the loader (q4_metal_load.cpp) and the graph
// (q4_metal.cpp).  The GGUF file set, the weight arenas and the backends are the GLM engine's (glm_metal_impl.hpp):
// the engines differ in geometry, state and graphs, not in how a GGUF is read.
#pragma once

#include "glm_metal_impl.hpp"   // TensorLoc, Weights (maya::metal)
#include "q4_metal.hpp"

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"

#include <cstdio>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace maya::metal {

struct Q4LayerState {              // what a layer keeps between tokens
    ggml_tensor* conv = nullptr;   // Gated DeltaNet: [d_conv-1, conv_dim, 1] the conv inputs, oldest first
    ggml_tensor* ssm = nullptr;    // Gated DeltaNet: [d*d*H_v] the delta state, head after head
    ggml_tensor* ple = nullptr;    // the PLE layer: [(K_p-1)*N, hc*n_embd, 1] the conv inputs, oldest first
    ggml_tensor* kc = nullptr;     // attention: [D*H_kv, n_ctx + 1] K per cell (+ the zero "null" cell)
    ggml_tensor* vc = nullptr;     // attention: [D*H_kv, n_ctx + 1] V per cell
    ggml_tensor* ik = nullptr;     // attention: [idx_dim, n_ctx] the raw indexer key per cell
    ggml_tensor* pooled = nullptr; // attention: [idx_dim, n_ctx/kpool] the pooled key per completed pool
};

struct Q4Metal::Impl {
    Q4Options o;
    Q4Geometry g;
    Q4Stats st;

    // files
    std::vector<gguf_context*> ggufs;
    std::vector<ggml_context*> metas;
    std::vector<int> fds;
    std::unordered_map<std::string, TensorLoc> loc;

    // backends
    ggml_backend_dev_t gpu_dev = nullptr;
    ggml_backend_t gpu = nullptr;
    ggml_backend_t cpu = nullptr;
    ggml_backend_sched_t sched = nullptr;

    Weights wts;   // every trunk tensor resident, the routed experts included; not the n-gram table

    // the n-gram table, mapped: rows are read (and converted to F32) on the host
    void* ple_map = nullptr;
    size_t ple_map_len = 0;
    const uint8_t* ple_data = nullptr;   // the tensor's first row
    ggml_type ple_type = GGML_TYPE_F32;
    size_t ple_row_bytes = 0;
    int64_t ple_rows = 0;
    float ple_scale = 1.0f;
    bool ple_has_scale = false;

    // state
    ggml_context* sctx = nullptr;
    ggml_backend_buffer_t sbuf = nullptr;
    std::vector<Q4LayerState> ls;
    ggml_tensor* pool_tab = nullptr;   // [kpool, n_ctx/kpool] I32: pool p's member cells
    std::vector<int32_t> toks;         // the tokens at positions 0 .. pos-1 (the PLE n-gram windows read them)
    std::vector<uint8_t> is_row;       // per cell: 1 for an embedding row (the PLE window reads it as ple_image)
    std::vector<int32_t> cell_tyx;     // per cell: its rotary (t, y, x); a pooled key is rotated to its first member's
    int64_t next_t = 0;                // the rotary position the next text token takes
    std::vector<uint8_t> arena;        // the graphs' ggml context (metadata only), kept between forwards
    std::map<std::string, int> cpu_ops;   // the last graph's nodes off the GPU
    std::FILE* qsa_file = nullptr;        // Q4Options::qsa_log, opened at the first slice
    int64_t n_ctx = 0;
    int64_t pos = 0;

    ~Impl();
    bool open_files(const std::string& path, std::string& err);
    bool read_geometry(std::string& err);
    bool init_backends(std::string& err);
    bool load_weights(std::string& err);
    bool map_table(std::string& err);
    bool init_state(std::string& err);
    void zero_recurrent();
    ggml_tensor* w(const std::string& name) const;     // nullptr if absent
    ggml_tensor* wl(int il, const char* suffix) const; // blk.<il>.<suffix>
    // the PLE input of tokens tok[0..n) at positions pos.. : [ple_n_heads * ple_head_dim, n] F32
    // (rows: the n inputs are embedding rows, hashed as ple_image; tok is then ignored)
    bool ple_rows_of(const int32_t* tok, bool rows, int n, std::vector<float>& out, std::string& err) const;
    size_t graph_size(int T) const;
    // one slice at cell pos: T tokens (tok), or T embedding rows (embd, n_embd floats each); pos4: T x (t, y, x, z)
    bool run_slice(const int32_t* tok, const float* embd, const int32_t* pos4, int T, bool all_rows,
                   std::vector<float>& logits, std::string& err);
    // Q4Options::keep_qsa_picks: the slice's pool picks (picks: each QSA layer's top tensors, chunk after chunk),
    // read back into st.last_qsa_* and, with qsa_log, appended to that file
    void read_qsa_picks(const std::vector<ggml_tensor*>& picks, int n_top, const int32_t* tok, bool rows, int T);
};

}  // namespace maya::metal
