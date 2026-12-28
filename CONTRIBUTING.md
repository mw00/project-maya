# Contributing to Project Maya

Reports and pull requests are welcome. These are what helps most.

## A speed report or a new machine

Open an issue with:

- **`./maya.sh --bench`** (Maya stopped) **then `./maya.sh --report`**, and attach `maya-report.txt`. Windows:
  `START-MAYA.bat --bench` / `--report`. The report includes the bench results.
- **A build from source without the installer** is fine too. Send the same things by hand:
  - the exact engine command and environment (`MAYA_*` settings);
  - GPUs (model, VRAM, PCIe generation and width as `nvidia-smi` shows them), CPU, RAM, disk;
  - model and context length;
  - the engine log's `glm fast:`, `glm split`, `glm stat:` and `glm spec:` lines.

  For numbers comparable with the README's [speed tables](README.md#how-fast-is-it), measure the way `--bench` does: three questions of 256 tokens,
  greedy, thinking off, one short warm-up first; prefill (reading the prompt) at 2048 and 8192 tokens.
- **Several conversations at once** (agents, `--parallel`): `--bench` measures one request at a time. Add runs of
  `tools/agent_bench.py` against your running server ([docs/AGENT_BENCH.md](docs/AGENT_BENCH.md)): a scripted agent
  workload, the same requests every run, with per-request decode, read speeds and latencies.

Name your Maya version (`VERSION`, or the commit). Say what you measured and what you didn't.

## A bug

Run `./maya.sh --report` right after the failure and attach `maya-report.txt`. If the engine stopped, add the end
of its log (the `.log` next to your `maya-*.json`).

## A pull request

- **Base it on `main`** and keep it to one topic.
- **Scope (new models):** adding support for a new model or architecture requires an approved issue and maintainer go-ahead first. Please open an issue and discuss it before starting work on a new-model PR.
- **Clean-room & licensing:** all PRs must be original work written for MayaEngine. Do not port code from another inference engine carrying a third-party licence or copyright obligation — ported licensed PRs cannot be merged and require a clean-room replacement.
- **Default parity & new settings:** keep existing defaults and answers unchanged unless an improvement is measured and agreed. Experimental or answer-changing features belong behind an opt-in `MAYA_*` environment variable (off by default), with a row in [docs/SETTINGS.md](docs/SETTINGS.md) (and [docs/FLAGS.md](docs/FLAGS.md) if CLI flags change).
- **Measure before and after** on your hardware, same harness, and put the numbers in the description (a change for
  several conversations at once: `tools/agent_bench.py`, each setting twice or more). If the output changes (it can: which expert runs on the CPU or the GPU changes the last bits), say so.

### Backend coverage (you do not need every GPU brand)

Contributors are **not** expected to own NVIDIA, AMD, Intel Arc, and Apple Silicon hardware. Just fill in the backend coverage table in the PR template with what you implemented and tested, and check **Needs maintainer coverage (no hardware)** for any backend you cannot test. Before merging, maintainers either add the missing backend coverage on our test hardware or cleanly gate opt-in features with an explicit message on uncovered backends.

A few quick pointers when touching GPU or shared engine code:

- **AMD ROCm / HIP:** the AMD build compiles the shared CUDA-shaped sources with `include/maya/hip_compat/` forced in (`#if defined(MAYA_USE_HIP)`). Keep other backends' paths unchanged, add a mapping in `include/maya/hip_compat/` for any new CUDA runtime or cuBLAS call, and put `alignas(...)` before `__shared__` (ROCm/clang rejects C++11 attributes after `__shared__`).
- **Intel Arc SYCL:** CMake runs `tools/intel_src_pass.py` on the shared sources at configure time (alongside `include/maya/sycl_compat/` and native SYCL sources under `src/qwen4moe/sycl/`). If an edit moves or changes a line referenced by `tools/intel_src_pass.py`, the local check below catches it immediately — no Intel GPU or oneAPI toolkit needed.
- **CPU & Apple Metal:** mark whether your change affects CPU lanes or `src/metal/` so we can route testing accordingly.

### Local checks & CI

Every push and pull request runs `.github/workflows/tests.yml` automatically, with no GPU needed. You can run the fast cross-backend lints locally in a few seconds before pushing:

```sh
python3 tools/check_hip_compat.py
python3 -m unittest tools.test_intel_src_pass
python3 tools/qwen4/parity_inventory.py --check --qwen4-doc-only
```

- `tools/check_hip_compat.py` — checks that every HIP-compiled CUDA/cuBLAS call is mapped in `include/maya/hip_compat/`, checks HIP attribute ordering, and checks that device-only code does not call `std::memcpy` (a host function for ROCm's clang on Windows).
- `tools.test_intel_src_pass` — checks that `tools/intel_src_pass.py` runs cleanly across every Intel Arc SYCL configure invocation in `CMakeLists.txt`.
- `tools/qwen4/parity_inventory.py --check --qwen4-doc-only` — checks for unclaimed engine flags/settings/branches and Qwen4 parity doc drift (use `--check` for a full check, or `--write` to refresh `docs/qwen4moe/PARITY.md` when adding tracked items).

GitHub Actions also runs the CPU unit tests, server tests, installer and tools tests, Qwen4 CPU tests, and the clean-room guard. A pull request is merged only when CI passes.

- **Before merging, maintainers test on real GPUs** across NVIDIA CUDA, AMD ROCm, and Intel Arc (parity checks, decode/prefill A/B, and end-to-end server checks) and cover or gate any backends you didn't have hardware to test.
- **Areas where help is welcome:**
  - decode speed when every expert fits in VRAM (kernel launches and host waits dominate there);
  - Windows with NVIDIA, AMD, or Intel Arc GPUs;
  - AMD ROCm / HIP, Intel Arc SYCL, and Apple Metal backends;
  - consumer GPUs from 12 to 32 GB;
  - docs.

Every merged change ships in a release (`CHANGELOG.md`), with credit.

<a id="qwen4-engine-contributions"></a>
## Qwen4 and Mistral 5 Nano engine contributions

The Qwen4 and Mistral 5 Nano engines use the Project Maya Attribution License 1.0.
See [Qwen4](src/qwen4moe/LICENSE) and [Mistral 5 Nano](src/nemochonk/LICENSE) for the applicable notice.
By opening or updating a pull request that changes a file in the engine paths listed in
[LICENSES.md](LICENSES.md#engines-under-the-project-maya-attribution-license-10), the contributor agrees that:

- (a) the contribution is licensed under the Project Maya Attribution License 1.0;
- (b) they grant Peasant Smith a perpetual, worldwide, non-exclusive, royalty-free, irrevocable licence to use,
  modify, sublicense and relicense the contribution under any terms; and
- (c) they have the right to make the contribution.

This applies automatically, with no extra step. It covers only files in those paths; contributions to the rest of
Project Maya stay under the MIT License.
