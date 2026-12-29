/* SPDX-License-Identifier: MIT */
// an op's output written beside as mm's f16 activations (q4x_ops.h's Q4xX16): x16_put's rounding and layout, so the
// bits mm_x16 would make of it
#pragma once
#include "x16.h"

extern "C" {
#include "q4x_ops.h"
}

// element i of an output of rows side.cols long
__device__ inline void x16_side(const Q4xX16& side, uint64_t i, float v) {
  if (side.x16)
    mm::x16_put((gl_f16*) side.x16, side.row0 + (uint32_t) (i / side.cols), (uint32_t) (i % side.cols), side.cols, v,
                side.overflow);
}

// element (row_off, col) directly without 64-bit div/mod
__device__ inline void x16_side_rc(const Q4xX16& side, uint32_t row_off, uint32_t col, float v) {
  if (side.x16) mm::x16_put((gl_f16*) side.x16, side.row0 + row_off, col, side.cols, v, side.overflow);
}

inline bool side_ok(const Q4xX16* s) {
  return !s || !s->x16 || (s->overflow && s->cols && s->cols % mm::kTile == 0);
}

inline Q4xX16 side_of(const Q4xX16* s) { return s ? *s : Q4xX16{nullptr, nullptr, 1, 0}; }
