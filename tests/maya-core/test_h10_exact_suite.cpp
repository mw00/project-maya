// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// Task H10 verification suite:
// 1. All 8 exactness invariants across all 6 in-scope models
//    (qwen4moe, ik2, nemochonk, glm53, ds4, hy4).
// 2. Fail-closed rejection on out-of-scope / unknown models (mm3, ling, qwen38).
// 3. Contract Gates G1..G6 PASS on clean paths.
// 4. Planted failing controls for EVERY gate G1..G6 are caught (FAIL as expected).
// 5. Strict JSON serialization validity.

#include "q4_fitq.h"
#include "src/exec/exact_suite.h"
#include "src/exec/inspect.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool ok, const std::string &msg) {
    if (!ok) {
        throw std::runtime_error("test_h10_exact_suite FAILED: " + msg);
    }
}

void check_out_of_scope_rejected(const std::string &bad_id) {
    bool threw_req = false;
    try {
        maya::exec::require_in_scope_exact_model(bad_id);
    } catch (const std::invalid_argument &) {
        threw_req = true;
    }
    require(threw_req, "require_in_scope_exact_model must reject '" + bad_id + "'");

    bool threw_run = false;
    try {
        (void)maya::exec::run_exact_suite(bad_id);
    } catch (const std::invalid_argument &) {
        threw_run = true;
    }
    require(threw_run, "run_exact_suite must fail closed on '" + bad_id + "'");
}

void check_contract_gates_clean_and_planted() {
    using maya::exec::ContractGateId;

    // 1. Clean path: all 6 gates G1..G6 must PASS.
    const auto clean = maya::exec::run_contract_gates(ContractGateId::None);
    require(clean.injected_fault == ContractGateId::None, "clean injected_fault == None");
    require(clean.gates.size() == 6u, "clean gates count == 6");
    require(clean.all_passed, "clean contract gates must all PASS");
    for (size_t i = 0; i < 6u; ++i) {
        const auto &g = clean.gates[i];
        const std::string want_id = "G" + std::to_string(i + 1u);
        require(g.id == want_id, "gate id ordering: expected " + want_id + ", got " + g.id);
        require(!g.fault_injected, want_id + ": clean run must not set fault_injected");
        require(g.passed, want_id + " failed on clean path: " + g.detail);
    }
    std::cout << "  PASS  contract_gates/clean (G1..G6 all PASS)\n";

    // 2. Planted failing controls: each gate G1..G6 must catch its planted broken control
    //    (targeted gate returns FAIL, all other 5 gates remain PASS).
    const ContractGateId ids[6] = {
        ContractGateId::G1, ContractGateId::G2, ContractGateId::G3,
        ContractGateId::G4, ContractGateId::G5, ContractGateId::G6,
    };
    for (size_t i = 0; i < 6u; ++i) {
        const auto rep = maya::exec::run_contract_gates(ids[i]);
        const std::string gname = maya::exec::contract_gate_name(ids[i]);
        require(rep.injected_fault == ids[i], gname + ": injected_fault tag");
        require(!rep.all_passed, gname + ": all_passed must be false when fault injected");
        require(rep.gates.size() == 6u, gname + ": 6 gates returned");
        for (size_t j = 0; j < 6u; ++j) {
            if (j == i) {
                require(rep.gates[j].fault_injected, gname + ": target fault_injected must be true");
                require(!rep.gates[j].passed, gname + ": planted broken control escaped!");
            } else {
                require(!rep.gates[j].fault_injected, gname + ": sibling fault_injected must be false");
                require(rep.gates[j].passed,
                        gname + ": sibling gate " + rep.gates[j].id + " unexpectedly failed: " + rep.gates[j].detail);
            }
        }
        std::cout << "  PASS  contract_gates/planted_fault/" << gname << " (caught: " << rep.gates[i].detail << ")\n";
    }

    // 3. Aggregate verify_planted_contract_faults() helper.
    const auto pf = maya::exec::verify_planted_contract_faults();
    require(pf.all_caught, "verify_planted_contract_faults must catch all G1..G6 controls");
    require(pf.controls.size() == 6u, "planted fault controls count == 6");
    for (const auto &c : pf.controls) {
        require(c.fault_injected && !c.passed, c.id + ": planted control must report caught");
    }
    std::cout << "  PASS  contract_gates/verify_planted_contract_faults (6/6 caught)\n";
}

void check_all_in_scope_models() {
    const auto &models = maya::exec::in_scope_module_ids();
    require(models.size() == 6u, "expected exactly 6 in-scope models");
    const auto &expected_invs = maya::exec::exact_suite_invariant_names();
    require(expected_invs.size() == 8u, "expected exactly 8 invariants");

    for (size_t m = 0; m < models.size(); ++m) {
        const std::string &id = models[m];
        maya::exec::ExactSuiteOptions opt;
        // Run full contract gates + planted faults on hy4 (and clean gates on first & last),
        // keeping every model's full 8-invariant check fast and thorough.
        opt.include_contract_gates = true;
        opt.verify_planted_faults  = (id == "hy4");
        opt.n_threads              = 2;

        const auto rep = maya::exec::run_exact_suite(id, opt);
        require(rep.model_id == id, id + ": model_id mismatch");
        require(rep.in_scope, id + ": in_scope must be true");
        require(rep.all_passed, id + ": exact_suite all_passed must be true");
        require(rep.invariants.size() == 8u, id + ": must report all 8 invariants");

        for (size_t i = 0; i < 8u; ++i) {
            require(rep.invariants[i].id == expected_invs[i],
                    id + ": invariant order mismatch at " + std::to_string(i));
            require(rep.invariants[i].passed,
                    id + ": invariant " + rep.invariants[i].id + " FAILED: " + rep.invariants[i].detail);
            require(rep.invariants[i].mismatch_bits == 0u,
                    id + ": invariant " + rep.invariants[i].id + " had non-zero mismatch_bits");
        }
        require(rep.contract_gates.all_passed && rep.contract_gates.gates.size() == 6u,
                id + ": contract gates G1..G6 must pass");
        if (opt.verify_planted_faults) {
            require(rep.planted_faults.all_caught && rep.planted_faults.controls.size() == 6u,
                    id + ": planted faults must all be caught");
        }

        // Verify JSON serialization is strict valid JSON with expected top-level keys.
        const std::string json_text = maya::exec::exact_suite_to_json(rep);
        const auto parsed = q4::fitq_parse_json(json_text.data(), json_text.size(), "exact_suite");
        require(parsed.is_obj(), id + ": JSON root must be object");
        require(parsed.get("model_id") && parsed.get("model_id")->s == id, id + ": JSON model_id");
        require(parsed.get("in_scope") && parsed.get("in_scope")->b, id + ": JSON in_scope");
        require(parsed.get("all_passed") && parsed.get("all_passed")->b, id + ": JSON all_passed");
        require(parsed.get("invariants") && parsed.get("invariants")->is_arr() &&
                    parsed.get("invariants")->arr.size() == 8u,
                id + ": JSON invariants array length 8");
        const auto *cg = parsed.get("contract_gates");
        require(cg && cg->is_obj() && cg->get("all_passed") && cg->get("all_passed")->b,
                id + ": JSON contract_gates.all_passed");
        require(cg->get("gates") && cg->get("gates")->is_arr() && cg->get("gates")->arr.size() == 6u,
                id + ": JSON contract_gates.gates length 6");
        if (opt.verify_planted_faults) {
            const auto *pf = parsed.get("planted_faults");
            require(pf && pf->is_obj() && pf->get("all_caught") && pf->get("all_caught")->b,
                    id + ": JSON planted_faults.all_caught");
            require(pf->get("controls") && pf->get("controls")->is_arr() && pf->get("controls")->arr.size() == 6u,
                    id + ": JSON planted_faults.controls length 6");
        }

        const std::string txt = maya::exec::exact_suite_to_text(rep);
        require(txt.find("result=PASS") != std::string::npos, id + ": text output has result=PASS");

        std::cout << "  PASS  exact_suite/" << id << " (8/8 invariants + G1..G6 + JSON)\n";
    }
}

}  // namespace

int main() {
    try {
        // 1. Out-of-scope & unknown model fail-closed checks.
        for (const char *bad : {"mm3", "ling", "qwen38", "minimax_m3", "", "unknown_model"}) {
            check_out_of_scope_rejected(bad);
        }
        std::cout << "  PASS  exact_suite/out_of_scope (mm3, ling, qwen38 rejected fail-closed)\n";

        // 2. Contract Gates G1..G6 clean + all 6 planted failing controls.
        check_contract_gates_clean_and_planted();

        // 3. All 8 invariants across all 6 in-scope models.
        check_all_in_scope_models();

        std::cout << "q4_h10_exact_suite_test: ALL PASS\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
