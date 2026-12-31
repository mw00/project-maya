# Changelog

Every release is on GitHub (Releases) with these notes; every published change moves the last number. On `v2.0.0` and
newer, update via the signed CLI updater (`./maya.sh update --index <signed-index-url-or-path>`, rollback with
`./maya.sh update --rollback`, or offline bundles with `./setup.sh --from <bundle.zip>`; Windows: `START-MAYA.bat`).
On legacy `v1.2.x` checkouts (`v1.2.48` and earlier), update via Settings › About and updates or `git pull` then
`./setup.sh` (`START-MAYA.bat`).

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
