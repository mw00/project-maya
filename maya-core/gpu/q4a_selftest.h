// Project Maya - Maya-Core
//
// q4a_selftest.h - the argument struct of the self-test kernels (gpu/q4k_selftest.h; package G0 of
// docs/maya-core/GPU_DESIGN.md): q4_dev_ops::selftest, and the struct forms of the launchers q4g_selftest
// (gpu/q4g_selftest.cu) and q4s_selftest (sycl/q4s_selftest.cpp). A plain struct with no device code: the host
// compiler and every GPU compiler read it.
#pragma once

// n_groups work-groups of nt threads (64, 128, 256 or 512). Device pointers: x holds n_groups * nt floats; tf, ti, gf
// and gi the Q4K_ST_* values per thread or per group of q4k_selftest.h (gi zeroed before the launch); info one int.
struct q4a_selftest {
    int           nt = 256, n_groups = 1;
    const float * x    = nullptr;
    float *       tf   = nullptr;
    int *         ti   = nullptr;
    float *       gf   = nullptr;
    int *         gi   = nullptr;
    int *         info = nullptr;
};
