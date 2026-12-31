// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/backend-table.md
#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace maya::draft {

// Core drafter family interfaces. The CPU reference implements the contract:
// a family observes declared hidden taps and tokens, proposes a deterministic
// draft chain, and verifies it against the model's argmax rows.
enum family : uint32_t {
    mtp = 1,
    lookup = 2,
    dfly2 = 3,
    dspark = 4,
    dflash2 = 5
};

struct config {
    uint32_t family = dfly2;
    uint32_t max_drafts = 4;
    uint32_t vocab = 32000;
    uint32_t n_embd = 128;
    uint32_t n_layer = 4;
    const uint32_t *tap_layers = nullptr;  // copied by the constructor
    uint32_t n_taps = 0;
    float temperature = 0.0f;  // 0 greedy; >0 deterministic sampled path
    uint32_t seed = 1;
};

struct metrics {
    uint64_t proposer_calls = 0;
    uint64_t proposed = 0;
    uint64_t accepted = 0;
    uint64_t rejected = 0;
    uint64_t bonus_emitted = 0;
    uint64_t resets = 0;
};

const char *family_name(family f);
std::string check_config(const config &cfg);

class Drafter {
public:
    explicit Drafter(config cfg);
    ~Drafter();
    Drafter(const Drafter &) = delete;
    Drafter &operator=(const Drafter &) = delete;

    // Starts a new draft request for base_token at position. Clears evidence.
    void begin(uint32_t base_token, uint32_t position);
    // Records a hidden row for layer. Layers not listed in tap_layers are ignored.
    void observe_layer(uint32_t layer, const float * hidden);
    void observe_token(uint32_t token);
    // Clears the request evidence; keeps cumulative metrics.
    void reset();

    // Proposes up to k drafts (k <= max_drafts). Returns the number proposed, 0
    // when there is no evidence or k is 0. Throws std::invalid_argument on k or
    // a null output buffer when k > 0.
    uint32_t propose(uint32_t k, uint32_t * tokens, float * confidence);

    // Verifies n drafts against n + 1 model argmax rows (one after the base and
    // after each draft). Writes the accepted prefix plus at most one correction
    // or bonus token to emitted (capacity must be at least n + 1). Negative
    // argmax rows are non-finite predictions and are not emitted. Returns the
    // number of emitted tokens.
    uint32_t verify(const uint32_t * drafts, uint32_t n, const int32_t * model_argmax,
                    uint32_t * accepted_count, uint32_t * emitted, uint32_t emitted_capacity);

    metrics stats() const;
    bool has_evidence() const;
    family drafter_family() const;

private:
    struct impl;
    std::unique_ptr<impl> p_;
};

}  // namespace maya::draft
