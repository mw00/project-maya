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
- **Clean-room & licensing:** all PRs must be original work written for MayaEngine. Do not port code from another inference engine carrying a third-party licence or copyright obligation - ported licensed PRs cannot be merged and require a clean-room replacement.
- **Default parity & new settings:** keep existing defaults and answers unchanged unless an improvement is measured and agreed. Experimental or answer-changing features belong behind an opt-in `MAYA_*` environment variable (off by default), with a row in [docs/SETTINGS.md](docs/SETTINGS.md) (and [docs/FLAGS.md](docs/FLAGS.md) if CLI flags change).
- **Measure before and after** on your hardware, same harness, and put the numbers in the description (a change for
  several conversations at once: `tools/agent_bench.py`, each setting twice or more). If the output changes (it can: which expert runs on the CPU or the GPU changes the last bits), say so.

### Backend coverage (you do not need every GPU brand)

Contributors are **not** expected to own NVIDIA, AMD, Intel Arc, and Apple Silicon hardware. Just fill in the backend coverage table in the PR template with what you implemented and tested, and check **Needs maintainer coverage (no hardware)** for any backend you cannot test. Before merging, maintainers either add the missing backend coverage on our test hardware or cleanly gate opt-in features with an explicit message on uncovered backends.

A few quick pointers when touching GPU or shared engine code:

- **AMD ROCm / HIP** uses the shared GPU sources and the backend definitions in `maya-core/gpu/q4_gpu.h`.
  Guard CUDA-only code with `Q4_GPU_CUDA` and place `alignas(...)` before `__shared__`.
- **Intel Arc SYCL** uses `maya-core/sycl/` and the shared kernels in `maya-core/gpu/`.
- For CPU or Apple changes, identify the affected CPU lanes or files in `maya-core/metal/`.

### Local checks & CI

Run the release checks and the CPU tests before pushing. The Python fixtures use NumPy.
The UI upgrade test needs the `v1.2.48` tag.

```sh
python3 tools/maya_core_pr_hygiene.py
python3 tools/check_legacy_retirement.py --check-retired all --retired-mode full-1a --check-project-maya-urls --url-scope core
python3 -m unittest discover -s tests/maya-core
python3 -m unittest discover -s tests/maya-core/chat
python3 -m unittest discover -s tests/maya-core/contracts
```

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
## MayaEngine (`maya-core`) contributions

The unified **MayaEngine (`maya-core`)** engine and built-in model modules use the **Apache License, Version 2.0**
(`Apache-2.0`) with [NOTICE](NOTICE) and [TRADEMARKS.md](TRADEMARKS.md).

By opening or updating a pull request that changes a file in the engine paths listed in
[LICENSES.md](LICENSES.md#engines-under-the-apache-license-2-0) - including `maya-core/` (including
`maya-core/include/maya/maya_gpu.h`, excluding the other 16 public C ABI SDK headers described below), `models/`,
`tests/maya-core/`, `tools/qwen4/` (except `chat_template.jinja`), `docs/maya-core/`, `tools/qwen4moe_*.py`,
`tools/test_qwen4moe_*.py`, and `cmake/maya-core.cmake` - the contributor agrees that:

- (a) the contribution is licensed under the Apache License, Version 2.0,
- (b) they grant Peasant Smith a perpetual, worldwide, non-exclusive, royalty-free, irrevocable licence to use,
  modify, sublicense and relicense the contribution under any terms; and
- (c) they have the right to make the contribution.

Please confirm this by ticking the CLA checkbox in `.github/PULL_REQUEST_TEMPLATE.md` when opening a PR. It covers
only files in those engine paths; contributions to the rest of Project Maya stay under the MIT License.

The 16 public C ABI SDK headers in `maya-core/include/maya/` (excluding `maya_gpu.h`), the application in `maya_app/`,
including the server and web client, and the packaging scripts in `packaging/` use the MIT
License, subject to the existing third-party and asset notices in [LICENSES.md](LICENSES.md). The engine `Apache-2.0`
licence continues to cover `maya-core/include/maya/maya_gpu.h` unless the owner explicitly changes it.

Before each commit, follow the [source checks](docs/maya-core/spec/clean-checks.md).
