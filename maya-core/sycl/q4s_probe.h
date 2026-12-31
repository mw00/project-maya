// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
#pragma once

#if defined(_WIN32) && defined(__INTEL_LLVM_COMPILER) && __INTEL_LLVM_COMPILER >= 20260200 && !defined(__SYCL_DEVICE_ONLY__)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

// The Windows DPC++ 2026.2 adapters can fault in legacy Level Zero
// loaders (observed with 1.8.1) during SYCL enumeration, even with an
// OpenCL selector. Check the driver entry point before entering SYCL.
inline bool q4s_loader_supported() {
    HMODULE loader = LoadLibraryExW(L"ze_loader.dll", nullptr,
                                   LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!loader) return true; // Allow other adapters when Level Zero is absent.
    const bool supported = GetProcAddress(loader, "zeInitDrivers") != nullptr;
    FreeLibrary(loader);
    return supported;
}
#else
inline bool q4s_loader_supported() { return true; }
#endif
