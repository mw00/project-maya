// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/SPEC.md
// Project Maya - Maya-Core
//
// Clean-room DFlash2 speculative drafter for plug-in modules (e.g., GLM-5.3-Flash)
// wired directly into q4::spec_decoder / q4::serve_session via q4::drafter.
#pragma once

#include "q4_draft.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace q4 {
class gguf_model_file;
}

namespace maya::draft {

struct ModuleDFlash2Info {
    uint32_t n_layer       = 0;
    uint32_t n_embd        = 0;
    uint32_t n_ff          = 0;
    uint32_t n_head        = 0;
    uint32_t n_kv          = 0;
    uint32_t head_dim      = 0;
    uint32_t block_size    = 0;
    uint32_t window        = 0;
    uint32_t vocab_size    = 0;
    int32_t  mask_token_id = 0;
    bool     causal        = false;
    bool     gpu_resident  = false;
    std::vector<int32_t> target_layers;
};

class ModuleDFlash2Drafter final : public q4::drafter {
  public:
    ModuleDFlash2Drafter(const std::string &draft_path, q4::backend &target_backend, int threads = 0);
    ModuleDFlash2Drafter(std::unique_ptr<q4::gguf_model_file> opened_draft, q4::backend &target_backend,
                         int threads = 0);
    ~ModuleDFlash2Drafter() override;

    q4::draft_source source() const override { return q4::draft_source::trained; }
    const char *name() const override { return "dflash2"; }
    bool reads_sequence() const override { return true; }
    void begin(const int32_t *prompt, size_t n_prompt) override;
    void propose(const q4::draft_query &q, q4::draft_proposal &out) override;

    const ModuleDFlash2Info &info() const;
    int max_draft_tokens() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace maya::draft
