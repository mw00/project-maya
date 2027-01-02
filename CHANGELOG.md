# Changelog

Every release is on GitHub (Releases) with these notes; every published change moves the last number. On `v2.0.0` and
newer, update via the signed CLI updater (`./maya.sh update --index <signed-index-url-or-path>`, rollback with
`./maya.sh update --rollback`, or offline bundles with `./setup.sh --from <bundle.zip>`; Windows: `START-MAYA.bat`).
On legacy `v1.2.x` checkouts (`v1.2.48` and earlier), update via Settings › About and updates or `git pull` then
`./setup.sh` (`START-MAYA.bat`).

## [2.0.3] - 2027-01-01

### Engine Multi-GPU Performance and Drafting (`maya-core`)
- **DeepSeek-V4.1-Flash multi-GPU GGUF expert ownership and resident batching (`#2465`, `#2498`).** Each tensor-parallel
  rank now owns and loads only its modulo expert partition (`expert_id % tp_degree == tp_rank`), eliminating cross-rank
  hot-expert duplication while preserving global starter-profile IDs and accurate per-rank and overall residency
  reporting. Adds batched resident GPU expert execution with chunk-wide local compaction and safe fallback.
- **Non-contiguous GPU device-list reconciliation (`#2498`).** Reconciles logical device lists for lead-helper,
  helper, and ordered split drafting plans when users pass non-contiguous `--gpus` selections.
- **SYCL shared staging arena and pageable RAM accounting (`#2504`).** Allocates shared SYCL staging arenas per card
  and tracks pageable RAM tier usage process-wide.

### Multimodal Serving, Diagnostics, and Slot Safety (`maya_app/serve/`)
- **Authoritative vision protocol tokens and sizing (`#2498`, `#2501`).** Binds `image_token`, `image_start`,
  `image_break`, `image_end`, and float32 `vision_smart_resize` span geometry to each request's captured engine info
  across prompt preparation and token-counting routes, including Pixtral `image_end` and row breaks and deduplicated
  Qwen4 delimiters.
- **Clearer 503 diagnostics and slot isolation (`#2498`).** Emits distinct sanitised 503 reason codes
  (`engine_refusal`, `slot_busy_timeout`, `generation_inactivity_timeout`, `model_transition`, `engine_child_exit`)
  with strict slot and process generation correlation so rejected pictures or cancellations leave subsequent text
  requests healthy.
- **Tool fallback and control-action guards (`#2485`, `#2479`).** Requires complete JSON arguments for direct
  named-tool fallback and revalidates slot ownership and generation under the write lock before `STOP` or `PAUSE`.

### Dual-AMD Telemetry and Fit Accuracy (`maya_app/serve/`, `maya_app/tui/`)
- **KFD-ordered AMD GPU labels and Gorgon Halo unified memory.** Aligns Web UI and Textual TUI AMD GPU ordering with
  ascending KFD topology node order (`hip:0`, `hip:1`, ...) and reports integrated Gorgon Halo APU unified memory
  rather than the raw carve-out size, preventing inverted labels and false Fit warnings on dual-AMD systems.

### Release Packaging and Verification (`tools/`)
- **Streamlined release packaging and smoke gates.** Adds deterministic `Q4_PACK_BUILD_ID` native pack reuse
  (`--reuse-native-from`), cross-OS Windows PE core version validation (`--expected-core-version`), automatic SYCL
  `pack_manifest.json` generation, a unified Sun release gate pinning GCC 13 for host builds, a fast headless
  Chromium Web UI parity smoke test, and cold Linux and Windows installer smoke scripts.

## [2.0.2] - 2027-01-01

### Web UI, Interactive TUI, and Setup (`maya_app/`)
- **Restores the exact `v1.2.48` Web UI, Textual TUI setup wizard, and live terminal dashboard onto `maya-core`.**
  Brings back the full `v1.2.48` browser interface and option parity (per-family thinking levels, refusal ablation
  controls, `dflash2`/`dspark`/`dfly2` drafter selection, multimodal `Images` toggle when a projector is present,
  restored Engine settings, and live AMD, NVIDIA, and Intel GPU telemetry) across all six Tier-1 languages.
- **Offline-ready Textual TUI and safer setup flows.** Bundles Textual dependencies offline for source `.venv`, Linux
  `.sh`, and Windows `.exe` installs, keeps Tkinter opt-in via `--gui`, fixes legacy top-level `"ablate"` config
  migration (`#2494`), restores zero-network TUI reuse (`#2492`), keeps split-GGUF import file-scoped (`#2493`),
  repairs broken `.venv` installs offline, and closes Windows setup logs cleanly.

### Linux and Windows Packaging and Reliability
- **Broader Linux compatibility (`#2091`, `#2499`).** Adds a Linux x86_64 `GLIBC <= 2.38` compatibility shim so
  released Linux binaries run on Ubuntu 24.04 and Debian 13 systems rather than requiring glibc 2.43.
- **Hardware-matched Linux pack selection (`#2499`).** Selects target GPU packs before staging so CPU-only and NVIDIA
  systems (including hosts with integrated AMD Ryzen GPUs and Proxmox containers) do not pull `hip-rocm7`, while
  preserving strict archive, signature, and native probe checks.
- **Setup defaults, architecture checks, and streaming reliability.** Defaults fresh multi-GPU setup to all eligible
  cards (`#2498`), recognizes both `deepseek_v41` aliases and blocks unsafe unbound DeepSeek EXL3 activation before
  switching (`#2497`), supports 46-layer GLM-5.3-Flash Maya-S24 checkpoints (`#2473`), refreshes SSE streaming timeouts
  on progress (`#2486`), and displays the packaged version across all six localized Linux installer help screens.
- **Windows Intel Arc SYCL startup and probe fixes.** Fixes DLL search-path loading with `AddDllDirectory` and retry
  backoff, speeds up cold Arc probes, and fixes Level Zero environment handling during app-launched serving.

### Engine Performance and Drafting (`maya-core`)
- **DeepSeek drafting and starter profile updates (`#2465`, `#2466`, `#2498`).** Adds DeepSeek `DSpark-XS2` GPU
  execution and KV planning, plus raw starter expert profile loading for GGUF checkpoints.
- **Inkling 2 Mini offload guard.** Guards verify-graph capture on 16 GB VRAM-offloaded `dspark` runs.
- **Hy4.1-Flash speedups (`#2469`, `#2487`).** Improves DFly2 drafting, `IQ2_S`, and `IQ4_XS` GPU and CPU AVX-512
  performance on AMD ROCm/HIP and CPU paths.

## [2.0.1] - 2027-01-01

### Engine Performance and Context (`maya-core`)
- **Speed catch-up across NVIDIA CUDA, AMD ROCm/HIP, Intel Arc SYCL, and hybrid CPU/RAM offload.** Delivers major
  prefill and decode speedups across Mistral 5 Nano, GLM-5.3-Flash, DeepSeek-V4.1-Flash, Qwen4-35B-A3B,
  Inkling-2-Mini, and Hy4.1-Flash, with stronger multi-GPU scaling, faster GPU+RAM offload, and improved speculative
  drafting across single and concurrent requests.
- **Full 1M maximum context across all 6 models.** Unlocks up to 1,048,576-token maximum context across all six
  built-in model families (subject to available VRAM and system RAM).
- **Unified speculative drafting.** Consolidates speculative drafting controls under the shared `maya-core` runtime
  with safer defaults across prefill, decode, and parallel sessions.
- **Volta (`sm_70`) stability and Docker monolith build.** Fixes a Volta CUDA misaligned-address crash and tail-warp
  issue on `IQ2_XXS` models, and updates `docs/DOCKER.md` to build a self-contained single-binary engine
  (`-DMAYA_MONOLITH=ON`).

### Application, Web UI, TUI, and Installers (`maya_app/`, `packaging/`)
- **Restored `v1.2.48` Web UI design and interactive terminal setup (`#1111`).** Restores the concise `v1.2.48`
  browser interface across all six languages, brings back the interactive `./maya.sh` terminal UI, fixes desktop setup
  window sizing and scrolling, adds automatic header-based reuse of existing local GGUF folders, and wires real
  resumable Hugging Face weight downloads into the TUI, GUI, and web server.
- **Linux and Windows installer reliability (`#2468`).** Adds a pure-Python Ed25519 verification fallback in the Linux
  standalone installer for systems with older `cryptography` packages (Ubuntu 22.04/24.04, Debian 12), and adds visible
  Windows installer failure dialogs with a persistent `%TEMP%\MayaEngine-install-error.log` plus longer GPU probe
  timeouts with retry.

### Community Bugfixes
- Fixes 0-tensor metadata-only split GGUF loading (`#2456`, `#2461`), clarifies `v2` hardware/plan exports vs legacy
  benchmark reporting in `CONTRIBUTING.md` (`#2457`), extends progress-aware startup ready timeouts for large offloaded
  models (`#2458`), reserves runtime VRAM headroom during expert placement (`#2459`), fixes GCC 11 and MSVC compilation
  in the external drafter (`#2460`), and fixes `vram_hit` offload telemetry reporting (`#2465`).

## v2.0.0 - 2026-12-31

**MayaEngine (`maya-core`)** unifies Project Maya onto a single modular C++ inference engine and unified `maya_app`
application layer supporting six model families: **GLM-5.3-Flash**, **DeepSeek-V4.1-Flash (-1214 and -1017)**,
**Hy4.1-Flash / Hy4-Flash**, **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)**, **Qwen4-35B-A3B**, and
**Inkling 2 Mini**. Five legacy models and variants (**GLM-5.3 744B**, **MiniMax-M3.1-Flash**, **Ling-3.2-Air**,
**Inkling 2 Small 594B**, and **Qwen-3.8-Flash-Next**) plus the legacy macOS Metal build are retired from `v2.0.0` and
remain permanently available on [`v1.2.48`](https://github.com/mw00/MayaEngine/releases/tag/v1.2.48) (see
[docs/LEGACY_MODELS.md](docs/LEGACY_MODELS.md); existing model weights and configs are never deleted).

### Unified Engine (`maya-core`) and Model Modules (`models/`)
- **Single modular runtime.** Replaces per-model legacy C++ binaries with one `maya-core` executable and six built-in
  model modules (`qwen4moe`, `ik2`, `nemochonk`, `glm53`, `ds4`, `hy4`) over a stable C ABI SDK (`maya-core/include/maya/`).
- **Multi-backend GPU and CPU execution.** Supports NVIDIA CUDA (`sm_70+`, including Volta, Ampere, Ada, and Blackwell
  tensor-core attention, grouped decode, and MoE paths), AMD ROCm/HIP (`gfx1100`, `gfx1151`, `gfx942`), Intel Arc SYCL
  (Windows and WSL2), and portable/AVX2/AVX-512 CPU fallback, with unified multi-GPU planning, speculative drafting
  (MTP, DSpark, DFlash2, DFly2.1), and on-demand vision VRAM sharing.

### Application, Web UI, Installers, and Updates (`maya_app/`, `packaging/`)
- **Unified launcher and setup workflow.** `./setup.sh` / `START-MAYA.bat setup` configures signed releases and local
  model folders via canonical `--model <family> --quant <quant> --model-dir <dir>` selectors (or offline `--from <bundle.zip>`);
  `./maya.sh launch` / `START-MAYA.bat launch` starts the engine and browser dashboard.
- **Signed CLI updates and rollback.** Adds Ed25519-verified release index installs, updates (`update --index`), atomic
  rollback (`update --rollback`), and standalone per-user Linux (`maya-engine-2.0.0-linux-x86_64.sh`) and Windows
  (`MayaEngine-Setup-2.0.0-win-x64.exe`) installers. The web UI update button is CLI-only in `v2.0.0`.
- **Six-language Web UI and installer localization.** Ships complete localization catalogs across English (`en`),
  Portuguese (Brazil, `pt-BR`), Simplified Chinese (`zh-CN`), Japanese (`ja`), Spanish (`es`), and German (`de`), plus
  MCP tool support (`--mcp-config`) and legacy `v1.2.x` upgrade guidance.

### Licensing
- **Apache-2.0 / MIT split.** `maya-core/` and `models/` are licensed under the Apache License, Version 2.0
  (`maya-core/LICENSE`, `NOTICE`, `TRADEMARKS.md`); `maya_app/`, the 16 public C ABI SDK headers, web UI, and packaging
  scripts are licensed under the MIT License (`LICENSE`; full inventory in `LICENSES.md`).

## Earlier releases

The [complete v1.x changelog](https://github.com/mw00/MayaEngine/blob/v1.2.48/CHANGELOG.md)
is archived with the final v1.2.48 release.
