// Project Maya - nemochonk
//
// The CPU reference incrementally runs the NemoChonk text model on quantized GGUF weights. It keeps a per-sequence
// state: GDP convolution history and recurrent matrix per GDP block, and K/V + indexer keys per sparse-MQA block.
#pragma once

#include "nc_backend.h"
#include "nc_model.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace nc {

enum class ref_logits { none, last, all };

struct ref_options {
    int      n_threads = 0;      // 0: physical cores
    uint32_t n_ubatch  = 512;
    uint32_t kv_type   = T_F32;  // T_F32, T_F16 or T_Q8_0 (starting type when kv_auto is true)
    bool     kv_auto   = false;  // start f16, convert K/V in place to q8 past kv_switch (idx_k stays f16)
    int64_t  kv_switch = 524288; // live-length threshold for kv_auto (overridable by MAYA_NC_KV_AUTO_THRESHOLD)
    bool     mtp       = false;
    std::shared_ptr<exl3_device> exl3;
};

struct ref_span {
    int32_t         seq    = 0;
    int64_t         n      = 0;
    const int32_t * tokens = nullptr;
    const float *   embd   = nullptr;  // optional n rows of n_embd floats (in place of tokens)
    ref_logits      logits = ref_logits::last;
    bool            ablate = false;
};

struct ref_output {
    // per span, in call order: logits rows (n_out rows of n_vocab), all rows for ref_logits::all, the last row for
    // ref_logits::last, empty for none
    std::vector<std::vector<float>> logits;
};

class ref_engine {
  public:
    explicit ref_engine(const model & m, const ref_options & opt = {});
    ~ref_engine();

    ref_engine(const ref_engine &) = delete;
    ref_engine & operator=(const ref_engine &) = delete;

    const model &   mdl() const;
    const hparams & hp() const;
    uint32_t        n_vocab() const;
    uint32_t        n_embd() const;
    int             n_threads() const;

    int32_t seq_new();
    void    seq_free(int32_t seq);
    void    seq_clear(int32_t seq);
    void    seq_copy(int32_t src, int32_t dst);
    bool    seq_exists(int32_t seq) const;
    int64_t seq_n_tokens(int32_t seq) const;
    int32_t seq_pos_max(int32_t seq) const;

    std::vector<uint8_t> seq_save(int32_t seq) const;
    void                 seq_load(int32_t seq, const void * data, size_t n_bytes);
    std::vector<uint8_t> seq_save_fixed(int32_t seq) const;
    int64_t              fixed_n_tokens(const void * data, size_t n_bytes) const;
    void                 seq_cut_load(int32_t seq, const void * data, size_t n_bytes);

    // Refusal-direction ablation table (empty when off).
    void set_ablate(const steer_table & table);
    void clear_ablate();

    // Runs the spans in order. Throws nc::error on bad input.
    void forward(const std::vector<ref_span> & spans, ref_output * out = nullptr);

    // convenience: one sequence, returns flattened rows (n_vocab floats per requested row)
    std::vector<float> forward_tokens(int32_t seq, const std::vector<int32_t> & tokens,
                                      ref_logits logits = ref_logits::last);

    bool               mtp_enabled() const;
    std::vector<float> last_hidden(int32_t seq) const;
    void               mtp_step(int32_t seq, int32_t token, const float * h_in, float * logits_out, float * h_out);
    void               mtp_rollback(int32_t seq, int64_t n_keep);
    int32_t            mtp_draft(int32_t seq, int32_t last, int32_t n_max, float p_min,
                                 std::vector<int32_t> & tokens_out, std::vector<float> & p_out);
    bool               mtp_draft_row(int32_t seq, int32_t last, bool first, std::vector<float> & row_out,
                                     float & p_top);

    // bytes of the uncuttable part and per input, for backend_memory
    uint64_t state_per_seq_bytes() const;
    uint64_t kv_per_input_bytes() const;

  private:
    struct impl;
    std::unique_ptr<impl> p_;
};

}  // namespace nc
