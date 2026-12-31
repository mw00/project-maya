# Licences of Project Maya

Project Maya uses a clear split-licensing model:

- The unified **MayaEngine (`maya-core`)** engine and built-in model modules use the **Apache License, Version 2.0** (`Apache-2.0`), accompanied by [NOTICE](NOTICE) and [TRADEMARKS.md](TRADEMARKS.md).
- The application (`maya_app/`), the 16 public C ABI SDK headers under `maya-core/include/maya/` (excluding `maya_gpu.h`), packaging scripts (`packaging/`), `pyproject.toml`, `maya.py`, and general repository scripts remain under the root **[MIT License](LICENSE)**.
- Third-party components under `third_party/` and model weights under `LICENSE.*` keep their own upstream notices.

<a id="engines-under-the-apache-license-2-0"></a>
## MayaEngine (`maya-core`) under the Apache License, Version 2.0

The following paths use the SPDX identifier `Apache-2.0` with [NOTICE](NOTICE) and [TRADEMARKS.md](TRADEMARKS.md):

| Path | Licence text |
| --- | --- |
| `maya-core/` (including `maya-core/include/maya/maya_gpu.h`, excluding the other 16 public C ABI SDK headers) | [maya-core/LICENSE](maya-core/LICENSE) |
| `models/` (built-in model modules) | [maya-core/LICENSE](maya-core/LICENSE) |
| `tests/maya-core/` (engine tests and fixtures) | [tests/maya-core/LICENSE](tests/maya-core/LICENSE) |
| `docs/maya-core/` (engine documentation) | [docs/maya-core/LICENSE](docs/maya-core/LICENSE) |
| `tools/qwen4/` (except `chat_template.jinja`) | [tools/qwen4/LICENSE](tools/qwen4/LICENSE) |
| `tools/qwen4moe_*.py` and `tools/test_qwen4moe_*.py` | [maya-core/LICENSE](maya-core/LICENSE) |
| `cmake/maya-core.cmake` | [maya-core/LICENSE](maya-core/LICENSE) |

The four `maya-core` `LICENSE` files (`maya-core/LICENSE`, `tests/maya-core/LICENSE`, `docs/maya-core/LICENSE`, and `tools/qwen4/LICENSE`) hold the exact unmodified Apache License, Version 2.0 text byte for byte.

`maya-core` embeds both [maya-core/LICENSE](maya-core/LICENSE) and [NOTICE](NOTICE):

- `maya-core --version` and `maya-core --help` display the attribution line:

> MayaEngine (maya-core) by Peasant Smith / Project Maya - https://github.com/mw00/MayaEngine (Apache-2.0; see NOTICE)

- `maya-core --licence` (or `--license`) prints the full unmodified Apache License, Version 2.0 text followed by [NOTICE](NOTICE).

See [TRADEMARKS.md](TRADEMARKS.md) for brand and logo usage rules for **MayaEngine** and **Project Maya**, and [CONTRIBUTING.md](CONTRIBUTING.md#qwen4-engine-contributions) for the engine contribution terms.

The 16 public C ABI SDK headers under `maya-core/include/maya/` (all headers there except `maya-core/include/maya/maya_gpu.h`, which remains `Apache-2.0`) are under the root MIT License.

The numbers in `maya-core/src/quant/iq_grids.inc` are the fixed IQ codebooks required to read GGUF weights.

## Everything else: MIT

Unless a path is listed in the Apache-2.0, third-party, or model-weight sections, it is under the MIT License in the root [LICENSE](LICENSE). That includes, in particular:

- `maya_app/` (the unified application, installer, launcher, and clean-room web UI): MIT (subject to bundled asset notices below).
- `maya-core/include/maya/*.h` and `mod.hpp` (all 16 public C ABI SDK headers, excluding `maya_gpu.h`): MIT.
- `packaging/` (`packaging/linux/*` and `packaging/windows/*`) and `pyproject.toml`: MIT.
- `maya.py`, `maya.sh`, `tools/maya_quants.py`, `tools/export_release_catalogue.py`, `tools/ci/check_clean.py`, and general scripts/workflows outside the engine paths listed above: MIT.

### Bundled web UI assets

- `maya_app/web/LICENSE.lucide.txt`: Lucide icons, ISC License.
- `maya_app/web/fonts/OFL.txt`: Outfit font, SIL Open Font License 1.1.
- `maya_app/web/preact.js`: Preact (MIT License) and htm (Apache License 2.0), bundled with their notices.

### third_party/

Each directory under `third_party/` is under the notice it carries, and those notices apply to its files only:

- `third_party/ggml/LICENSE`: ggml / llama.cpp, MIT (Copyright (c) 2023-2026 The ggml authors).
- `third_party/exllamav3/LICENSE`: exllamav3, MIT (Copyright (c) 2025 Turboderp).
- `third_party/beellama.cpp/LICENSE`: beellama.cpp, MIT (Copyright (c) 2023-2026 The ggml authors, Anbeeld).
- `third_party/wheels/`: Python wheels kept for offline installs, each under the licence in its own package metadata.

### The models

The model licence files at the root apply to the model files (the weights, the GGUFs, and Maya's quants of them), not to Maya's code:

- [LICENSE.qwen4](LICENSE.qwen4): Qwen4-35B-A3B, Apache License 2.0.
- [LICENSE.qwen-community-1.0](LICENSE.qwen-community-1.0): Qwen Community License 1.0.
- [LICENSE.deepseek-v41](LICENSE.deepseek-v41): DeepSeek-V4.1-Flash-1017, MIT.
- [LICENSE.hy4-flash](LICENSE.hy4-flash): Hy4-Flash, Tencent Hy License 1.0.
- [Mistral 5 Nano model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview): Mistral 5 Ecosystem Open-Weight License.
- [LICENSE.minimax-m31](LICENSE.minimax-m31): MiniMax-M3.1-Flash, MiniMax Community License.
