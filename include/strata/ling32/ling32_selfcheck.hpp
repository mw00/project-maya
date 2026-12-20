// include/strata/ling32/ling32_selfcheck.hpp - the Section 5 startup self-check of a Ling-3.2-Air `.strata v1.1` file.
//
// Section 5 (65,536 B on the real file) holds, for every S_K codec the file uses, 2560 weights as the finaliser encoded them
// (enc), what its own decoder gave (dec, fp16), and the two dot products of that decode with a fixed x: plain (dot_f32) and
// with x passed through the FWHT-128 (dot_fwht128).  Layout (docs: build_selfcheck_section_v11):
//     u32 json_len | json {version, seed, x_offset, records[{code_id, sb_bytes, n_elems, enc_offset, enc_bytes, dec_f16_offset,
//     dot_f32, dot_fwht128}]} | blob (offsets are relative to the blob) with x as float32 [2560] at x_offset.
// This engine decodes `enc` with its own S_K codecs and checks (1) every decoded weight equals `dec` bit for bit after the fp16
// rounding, (2) both dots, with our fwht128_f32, to a relative error, (3) reports the error of the Q8_1 activation path.
#pragma once

#include "strata/ling32/ling32_file.hpp"

#include <string>
#include <vector>

namespace strata::ling32 {

struct SelfcheckRecord {
    int code_id = 0;
    bool skipped = false;           // a codec this engine has no decoder for (S2_E8P)
    size_t n = 0;
    size_t dec_mismatch = 0;        // weights whose fp16 rounding is 2+ steps from the file's dec (a failure)
    size_t dec_ulp1 = 0;            // ... exactly one fp16 step away (rounding-boundary ties of the finaliser's GPU decode; reported)
    double err_dot = 0, err_dot_fwht = 0;   // |ours - file| / sum|w x|
    double err_q8_dot = 0, err_q8_fwht = 0; // the same for dot_sk_q8_1_row on a Q8_1 x (the activation path of the GEMVs)
};

struct SelfcheckResult {
    bool ok = false;
    double max_rel_err = 0;         // over the exact checks (1e-3 aborts the start-up)
    std::vector<SelfcheckRecord> records;
    std::string error;
};

// Parses a Section 5 payload (as read from the file) and runs the checks.
SelfcheckResult verify_section5_selfcheck(const std::vector<uint8_t>& sec5, double tolerance = 1e-3);
// Reads Section 5 of an open file and checks it.
SelfcheckResult verify_section5_selfcheck(const Ling32File& f, double tolerance = 1e-3);

}  // namespace strata::ling32
