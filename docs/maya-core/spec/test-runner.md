<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Spec: docs/maya-core/spec/test-runner.md -->
# Backend test suites

With `MAYA_BUILD_TESTS=ON`, use `maya_test_cpu` for host, module and enabled Unix
emulation cases. The selected device build adds `maya_test_cuda`, `maya_test_hip` or
`maya_test_sycl`. Each suite links once. Run from the repository root after generating
the tiny fixtures described in tests/maya-core/CMakeLists.txt.

Run with no arguments for all automatic cases. Use `--list` to see names,
`--filter TEXT` to select a substring and `--json FILE` to save results separately
from the cases' console output. Use `--case NAME` for one exact case followed by
its own arguments. Manual drivers requiring user inputs are available only by name.
CTest uses the same names and exact selection.

Keep each device runner next to the CPU host and the matching `packs/` directory.
The runner checks the installed table through the engine loader. A missing or
incompatible pack fails the run. With `MAYA_MONOLITH=ON` the provider is linked
in and the same commands work without the directory. The AMD kernel checks and
SYCL subgroup twins additionally use private launchers compiled into the runner.
Keep the corresponding runtime libraries with these developer tools on Windows.
When moving a device runner, copy its test images from the build's
`model-modules/` directory beside the executable. CUDA uses `reverse.fatbin`,
HIP uses `reverse.<architecture>.hsaco` and SYCL uses `reverse.spv`.
With Windows DPC++ 2026.2 or later, an installed Level Zero loader must export
`zeInitDrivers`. Older loaders can crash during enumeration. The engine reports
the missing entry point and the suite skips when no compatible device is available.

Each automatic case gets a fresh process. Exit 0 means success, 77 means all
selected cases skipped, 1 means a failure and 2 means invalid selection or usage.
Exact selection passes through the case's own exit code. A missing device skips
device cases. List mode does not probe for hardware. JSON records the backend,
case name, status, exit code, elapsed milliseconds and pass, fail and skip totals.
