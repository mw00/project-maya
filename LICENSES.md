# MayaEngine licences

MayaEngine uses different licences for the engine, the application and third-party files.

- The engine (`maya-core/`) and built-in model modules (`models/`) use the **Apache License, Version 2.0** (`Apache-2.0`), accompanied by [NOTICE](NOTICE) and [TRADEMARKS.md](TRADEMARKS.md).
- The application (`maya_app/`), the 16 public C ABI SDK headers under `maya-core/include/maya/` (excluding `maya_gpu.h`), packaging scripts (`packaging/`), `pyproject.toml`, `maya.py`, and general repository scripts remain under the root **[MIT License](LICENSE)**.
- [Third-party components](#third_party) and [model weights](#the-models) retain their upstream licences.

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

See [TRADEMARKS.md](TRADEMARKS.md) for rules on using the project names and logos and [CONTRIBUTING.md](CONTRIBUTING.md#qwen4-engine-contributions) for the engine contribution terms.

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

Each directory under `third_party/` is covered by its own licence notice.

- [`third_party/ggml/LICENSE`](third_party/ggml/LICENSE): [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp), MIT (Copyright (c) 2023-2026 The ggml authors).
- [`third_party/exllamav3/LICENSE`](third_party/exllamav3/LICENSE): [exllamav3](https://github.com/turboderp-org/exllamav3), MIT (Copyright (c) 2025 Turboderp).
- [`third_party/beellama.cpp/LICENSE`](third_party/beellama.cpp/LICENSE): [beellama.cpp](https://github.com/Anbeeld/beellama.cpp), MIT (Copyright (c) 2023-2026 The ggml authors, Anbeeld).
- `third_party/wheels/`: Python wheels kept for offline installs, each under the licence in its own package metadata.

### The models

Model weights, quantised versions and companion files have their own terms, separate from the MayaEngine software licences.
The links below point to the `LICENSE.*` files at the repository root or to the terms published by the model authors.

#### GLM-5.3-Flash

zai-org released [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) under the
[MIT License](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/LICENSE).
The [Maya quants and image encoder](https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-GGUF)
come from zai-org's released weights and retain that licence.

**Optional GLM-5.3-Flash DFlash2 GGUF.** [Anbeeld's drafter](https://huggingface.co/Anbeeld/GLM-5.3-Flash-DFlash2-GGUF)
is a separate download that requires explicit opt-in. It is licensed under
[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) for **non-commercial use only**.
If you share it, credit Anbeeld and link to the licence. You may not distribute modified versions.

#### DeepSeek-V4.1-Flash

DeepSeek released both checkpoints under the [MIT License](LICENSE.deepseek-v41).
Each set of Maya quants and companion files comes from the corresponding DeepSeek checkpoint and retains its licence.

- **[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**.
  The [Maya release](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF) includes the quants,
  n-gram tables, drafter and vision tower. Other sources include
  [unsloth's GGUFs](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) and LibertAIDAI's EXL3 quants at
  [2.9 bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw) and
  [3.5 bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-3.5bpw).
- **[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)**.
  The [Maya release](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF) includes the quants,
  Engram tables and drafter. The vision tower comes from DeepSeek's checkpoint. Other sources include
  [unsloth's GGUFs](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF),
  [Turboderp's 2.25 bpw EXL3 quant](https://huggingface.co/turboderp/DeepSeek-V4.1-Flash-1017-exl3/tree/2.25bpw)
  and LibertAIDAI's EXL3 quants at [2.9 bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw)
  and [3.5 bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw).

#### Hy4.1-Flash and Hy4-Flash

Tencent's [Hy4.1-Flash](https://huggingface.co/tencent/Hy4.1-flash) and [Hy4-Flash](https://huggingface.co/tencent/Hy4-flash)
both use the [Tencent Hy License 1.0](LICENSE.hy4-flash).

#### Inkling 2 Mini

Thinking Machines released [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) under the Apache License 2.0.
The [Maya quant](https://huggingface.co/peasantsmith/Inkling-2-Mini-Maya-GGUF) comes from those weights and retains that licence.
[unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) also provides a vision file and a drafter GGUF.

#### Qwen4-35B-A3B

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) uses the [Apache License 2.0](LICENSE.qwen4).
The [Qwen Community License 1.0](LICENSE.qwen-community-1.0) is a separate notice and does not apply to this model.

[unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) and
[ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) provide GGUF quants.
Peasant Smith provides the [FITQ quant](https://huggingface.co/peasantsmith/Qwen4-35B-A3B-FITQ)
and the [drafter, n-gram table and vision files](https://huggingface.co/peasantsmith/Qwen4-35B-A3B-Maya-GGUF)
under the model's Apache licence.

#### Mistral 5 Nano

Mistral AI released [Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
under the [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md).
The [Maya quants and vision file](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF)
come from Mistral AI's released weights and retain that licence.

#### Retired models

MiniMax-M3.1-Flash uses the [MiniMax Community License](LICENSE.minimax-m31).
See [Model Weight Licences and Credits](docs/LEGACY_MODELS.md#model-weight-licences-and-credits)
for all retired models, their sources and their licences.
