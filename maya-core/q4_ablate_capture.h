// Project Maya - Maya-Core
//
// tools/ablate_fit.py's residual read-out. MAYA_ABLATE_CAPTURE names a file opened in append mode; each record is
// int32 T, int32 dim, then the last row's dim float32 values, in the order the model computes them, two a trunk layer.
// The capture is deliberately independent of the steering loader: a fitting run reads the plain model and does not
// project its probe direction (an ablating request under capture is answered as the plain model would).
//
// MAYA_ABLATE_CAPTURE_MODE picks what the two records of a layer are:
//   unset, empty or "writes"  the layer's two residual writes, the attention / Gated DeltaNet output and the MoE output,
//                             before they join the streams: what tools/ablate_fit.py's cumulative sum expects
//   "res"                     the mean over the hc streams of the residual the layer's two mixers read: before the
//                             attention mixer (after the PLE layer, where there is one) and before the FFN mixer (after
//                             the attention write joined); for refit experiments on the stream itself
// The CPU reference (q4_ref.cpp) and the GPU backends (q4_dev_forward.cpp) write the same records.
#pragma once

#include <cstdint>

namespace q4 {

// True when MAYA_ABLATE_CAPTURE names a file. Read on every ablating call, so a test may set it after a backend was
// made; the normal, non-ablating path never asks.
bool ablate_capture_on();

// True when MAYA_ABLATE_CAPTURE_MODE is "res" (the stream means), false for the default (the writes). Throws q4::error
// for any other value, so a typo cannot silently collect the other kind of record.
bool ablate_capture_res();

// Append one record for a step of T rows whose last row is `last_row` (dim floats). Opens MAYA_ABLATE_CAPTURE in
// append mode on the first write and flushes every record, so the collector can read while the engine runs. Changing
// the variable to another path closes the old file and appends to the new one. Throws q4::error on a bad shape or an
// open/write/flush failure. Does nothing when MAYA_ABLATE_CAPTURE is unset.
void ablate_capture_record(int64_t T, const float * last_row, int64_t dim);

}  // namespace q4
