// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// Built-in exactness suite (--exact-suite <id>) covering all 8 execution
// invariants across all 6 in-scope model architectures (qwen4moe, ik2,
// nemochonk, glm53, ds4, hy4) and Contract Gates G1..G6 with deterministic
// planted failing controls.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace maya::exec {

enum class ContractGateId : uint32_t {
    None = 0,
    G1   = 1,  // NaN/Inf & uninitialized-memory safety gate
    G2   = 2,  // Canonical deterministic reduction & tie-break gate
    G3   = 3,  // Bounds & odd-tile alignment gate (T = 1, 7, 15, 16, 17, 31, 33)
    G4   = 4,  // State checkpoint (Q4RS/Q4RF) bit-exact round-trip gate
    G5   = 5,  // Cross-slot isolation & STOP cancellation gate
    G6   = 6,  // Resource & VRAM leak zero-delta gate
};

const char *contract_gate_name(ContractGateId id);

struct CheckResult {
    std::string id;
    std::string description;
    bool        passed         = false;
    bool        fault_injected = false;
    double      max_abs_diff   = 0.0;
    uint64_t    mismatch_bits  = 0;
    std::string detail;
};

struct ContractGatesReport {
    ContractGateId           injected_fault = ContractGateId::None;
    bool                     all_passed     = false;
    std::vector<CheckResult> gates;  // G1..G6
};

struct PlantedFaultReport {
    bool                     all_caught = false;
    std::vector<CheckResult> controls;  // One fault-injected run per gate G1..G6
};

struct ExactSuiteOptions {
    bool include_contract_gates = true;
    bool verify_planted_faults  = false;
    int  n_threads              = 2;
};

struct ExactSuiteReport {
    std::string              model_id;
    std::string              architecture;
    bool                     in_scope   = false;
    bool                     all_passed = false;
    std::vector<CheckResult> invariants;      // All 8 exactness invariants
    ContractGatesReport      contract_gates;  // Clean G1..G6 gate results
    PlantedFaultReport       planted_faults;  // Populated when verify_planted_faults is true
    std::string              error;
};

// Returns the 8 invariant names in canonical order.
const std::vector<std::string> &exact_suite_invariant_names();

// Validates model_id against the 6 in-scope models (qwen4moe, ik2, nemochonk,
// glm53, ds4, hy4). Throws std::invalid_argument for any out-of-scope or
// unknown model_id (e.g. mm3, ling, qwen38).
void require_in_scope_exact_model(const std::string &model_id);

// Runs Contract Gates G1..G6.
// - inject_fault_gate == ContractGateId::None: clean path (all 6 gates must PASS).
// - inject_fault_gate == G1..G6: injects that gate's deterministic planted broken
//   control so that the targeted gate returns FAIL while clean gates stay PASS.
ContractGatesReport run_contract_gates(ContractGateId inject_fault_gate = ContractGateId::None);

// Runs each gate's planted broken control (G1..G6) and verifies that every single
// gate catches its planted fault (returns FAIL on the broken control).
PlantedFaultReport verify_planted_contract_faults();

// Runs the complete built-in exactness suite (all 8 invariants + G1..G6 contract
// gates, and optionally planted-fault verification) for one in-scope model_id.
// Fails closed (throws std::invalid_argument) on out-of-scope/unknown models.
ExactSuiteReport run_exact_suite(const std::string &model_id, const ExactSuiteOptions &opt = {});

// Renders an ExactSuiteReport as strict JSON or human-readable summary text.
std::string exact_suite_to_json(const ExactSuiteReport &r);
std::string exact_suite_to_text(const ExactSuiteReport &r);

}  // namespace maya::exec
