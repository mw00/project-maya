// Project Maya - nemochonk
//
// tools/ablate_fit.py's residual read-out. MAYA_ABLATE_CAPTURE names a file opened in append mode; each record is
// int32 T, int32 dim, then the last row's dim float32 values, in the order the model computes them, two per trunk block.
// Under capture, an ablating request reads the plain model out without projecting the probe direction.
//
// MAYA_ABLATE_CAPTURE_MODE picks what the two records of each trunk block are:
//   unset, empty or "writes"  the block's two residual writes before wide_write: mixer_out and ffn_out (for the
//                             attention-only blocks where ffn == none, a zero vector of length dim so every block
//                             emits two records for tools/ablate_fit.py's cumulative sum)
//   "res"                     the unweighted mean over the 3 wide-residual streams: before attention and after
//                             attention's wide_write (before FFN)
//   "read"                    the weighted stream readout entering attention (sum_s hc_attn_read[s] * streams[s])
//                             and entering FFN (sum_s hc_ffn_read[s] * streams[s], or stream mean when ffn == none)
#pragma once

#include <cstdint>

namespace nc {

enum class ablate_capture_mode : uint8_t {
    writes,
    res,
    read,
};

// True when MAYA_ABLATE_CAPTURE is set to a non-empty path. Checked only on ablating calls.
bool ablate_capture_on();

// Parses MAYA_ABLATE_CAPTURE_MODE. Throws nc::error on unknown values.
ablate_capture_mode ablate_capture_get_mode();

// Appends one record (int32 T, int32 dim, float last_row[dim]) and flushes. Thread-safe.
// Switching MAYA_ABLATE_CAPTURE to another path closes the previous file and opens the new one.
void ablate_capture_record(int64_t T, const float * last_row, int64_t dim);

}  // namespace nc
