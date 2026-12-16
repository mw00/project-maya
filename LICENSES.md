# Licences of Project Maya

Project Maya is open source under the MIT License (the root [LICENSE](LICENSE)). One part is not: the Qwen4 engine,
`maya-qwen4moe`, has its own licence, the **Project Maya Attribution License 1.0**. This page says which paths are
under which licence. Where a file or a directory carries a licence of its own, that licence applies to it.

## The Qwen4 engine: Project Maya Attribution License 1.0

The engine and everything that belongs to it alone are under the Project Maya Attribution License 1.0 (SPDX
identifier `LicenseRef-Maya-Attribution-1.0`):

| Path | Its licence text |
| --- | --- |
| `src/qwen4moe/` — the engine | [src/qwen4moe/LICENSE](src/qwen4moe/LICENSE) |
| `tests/qwen4moe/` — its tests and fixtures | [tests/qwen4moe/LICENSE](tests/qwen4moe/LICENSE) |
| `tools/qwen4/` — its tools (the tiny GGUF writer, the goldens, the oracle's build) | [tools/qwen4/LICENSE](tools/qwen4/LICENSE) |
| `docs/qwen4moe/` — its documents | [docs/qwen4moe/LICENSE](docs/qwen4moe/LICENSE) |
| `tools/qwen4moe_*.py` and `tools/test_qwen4moe_*.py` | the text in [src/qwen4moe/LICENSE](src/qwen4moe/LICENSE) |
| `cmake/qwen4moe.cmake` | the text in [src/qwen4moe/LICENSE](src/qwen4moe/LICENSE) |

One file under `tools/qwen4/` is not the engine's own: `tools/qwen4/chat_template.jinja` is a verbatim copy of
llama.cpp's `models/templates/Qwen4-35B-A3B.jinja` at `c1ba741d`, so it stays under llama.cpp's MIT notice
([ref/llama.cpp-qwen4/LICENSE](ref/llama.cpp-qwen4/LICENSE)), as `third_party/ggml/ggml-common.h` does below.

The four `LICENSE` files hold the same text, byte for byte; [src/qwen4moe/LICENSE](src/qwen4moe/LICENSE) is the one
the engine's build embeds and `maya-qwen4moe --licence` prints. Contributing to these paths is described in
[CONTRIBUTING.md](CONTRIBUTING.md#qwen4-engine-contributions).

### The Attribution Notice

The licence (condition 2) asks any program, product or service that includes the engine, or is derived from it, and
is distributed or made available to others to display this notice wherever it describes itself or its engines:

> Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

It may be translated and the link shown as a hyperlink, but it must not be shortened or altered otherwise.
`maya-qwen4moe --version` prints it as its second line, and Maya's engine information page shows it while the Qwen4
engine runs.

## Everything else: MIT

Unless a path is listed above, it is under the MIT License in the root [LICENSE](LICENSE). That includes, in
particular:

- `serve/` — the shared server (the dashboard, the OpenAI-compatible API, the engines' glue, the `qwen4*` modules
  included): MIT.
- `maya.py`, `maya.sh`, `tools/maya_quants.py`, `tools/` generally (except the Qwen4 paths listed above), the
  scripts and the workflows: MIT.
- `include/`, `src/` outside `src/qwen4moe/` — the other engines: MIT.
- `ref/` — the vendored llama.cpp reference (MIT, llama.cpp PR 33626 at `c1ba741d`): its own notices.

### third_party/

Each directory under `third_party/` is under the notice it carries, and those notices apply to its files only:

- `third_party/ggml/LICENSE` — ggml / llama.cpp, MIT (Copyright (c) 2023-2026 The ggml authors), including the
  `ggml-common.h` quant-block layouts the engine includes.
- `third_party/exllamav3/LICENSE` — exllamav3, MIT (Copyright (c) 2025 Turboderp).
- `third_party/beellama.cpp/LICENSE` — beellama.cpp, MIT (Copyright (c) 2023-2026 The ggml authors, Anbeeld).
- `third_party/wheels/` — Python wheels kept for offline installs, each under the licence in its own package
  metadata.

### The models

The model licence files at the root apply to the model files (the weights, the GGUFs and Maya's quants of them),
not to Maya's code:

- [LICENSE.qwen4](LICENSE.qwen4) — Qwen4-35B-A3B, Apache License 2.0.
- [LICENSE.qwen-community-1.0](LICENSE.qwen-community-1.0) — the Qwen Community License 1.0.
- [LICENSE.deepseek-v41](LICENSE.deepseek-v41) — DeepSeek-V4.1-Flash-1017, MIT.
- [LICENSE.hy4-flash](LICENSE.hy4-flash) — Hy4-Flash, the Tencent Hy License 1.0.
- [LICENSE.minimax-m31](LICENSE.minimax-m31) — MiniMax-M3.1-Flash, the MiniMax Community License.
