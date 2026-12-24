# Licences of Project Maya

The root [MIT License](LICENSE) covers Project Maya except for the paths and third-party materials listed below.
The Qwen4 and Mistral 5 Nano engines use the **Project Maya Attribution License 1.0**.
The terms are identical. Each engine has its own Attribution Notice.

## Engines under the Project Maya Attribution License 1.0

The following paths use the SPDX identifier `LicenseRef-Maya-Attribution-1.0`.

| Path | Its licence text |
| --- | --- |
| `src/qwen4moe/` — the engine | [src/qwen4moe/LICENSE](src/qwen4moe/LICENSE) |
| `tests/qwen4moe/` — its tests and fixtures | [tests/qwen4moe/LICENSE](tests/qwen4moe/LICENSE) |
| `tools/qwen4/` — its tools (the tiny GGUF writer, the goldens, the oracle's build) | [tools/qwen4/LICENSE](tools/qwen4/LICENSE) |
| `docs/qwen4moe/` — its documents | [docs/qwen4moe/LICENSE](docs/qwen4moe/LICENSE) |
| `tools/qwen4moe_*.py` and `tools/test_qwen4moe_*.py` | the text in [src/qwen4moe/LICENSE](src/qwen4moe/LICENSE) |
| `cmake/qwen4moe.cmake` | the text in [src/qwen4moe/LICENSE](src/qwen4moe/LICENSE) |
| `src/nemochonk/` — the Mistral 5 Nano engine | [src/nemochonk/LICENSE](src/nemochonk/LICENSE) |
| `tests/nemochonk/` — its tests and fixtures | [tests/nemochonk/LICENSE](tests/nemochonk/LICENSE) |
| `tools/nemochonk/` — its tools, except the upstream chat template | [tools/nemochonk/LICENSE](tools/nemochonk/LICENSE) |
| `tools/nemochonk_*.py` and `tools/test_setup_nemochonk.py` | [src/nemochonk/LICENSE](src/nemochonk/LICENSE) |
| `include/maya/sycl_compat/nemochonk/` — engine-specific Intel support | [src/nemochonk/LICENSE](src/nemochonk/LICENSE) |
| `cmake/nemochonk.cmake` | [src/nemochonk/LICENSE](src/nemochonk/LICENSE) |

One file under `tools/qwen4/` is not the engine's own: `tools/qwen4/chat_template.jinja` is a verbatim copy of
llama.cpp's `models/templates/Qwen4-35B-A3B.jinja` at `c1ba741d`, so it stays under llama.cpp's MIT notice
([ref/llama.cpp-qwen4/LICENSE](ref/llama.cpp-qwen4/LICENSE)), as `third_party/ggml/ggml-common.h` does below.

The Mistral model weights and upstream `tools/nemochonk/chat_template.jinja` retain their upstream terms.
See the [Mistral model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).

Each engine embeds its own source directory’s licence. Run `maya-qwen4moe --licence` or
`maya-nemochonk --licence` to print it. See [CONTRIBUTING.md](CONTRIBUTING.md#qwen4-engine-contributions)
for the contribution terms.

### The Attribution Notice

Condition 2 requires the applicable notice in the first section of the README, on the website’s main page if
present, in the user interface and in release notes or announcements as specified in the licence.

> Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

> Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

Each engine prints its notice on the second line of `--version`. The notice may be translated and the link
shown as a hyperlink. It must otherwise remain intact.

## Everything else: MIT

Unless a path is listed above, it is under the MIT License in the root [LICENSE](LICENSE). That includes, in
particular:

- `serve/` — the shared server (the dashboard, the OpenAI-compatible API, the engines' glue, the `qwen4*` modules
  included): MIT.
- `maya.py`, `maya.sh`, `tools/maya_quants.py`, `tools/` generally (except the engine paths listed above), the
  scripts and the workflows: MIT.
- Shared headers and other engine code outside the paths listed above remain MIT.
- `ref/` — the vendored llama.cpp reference (MIT, llama.cpp PR 33626 at `c1ba741d`): its own notices.

- `serve/web/mermaid-vendor.min.js` — the unmodified Mermaid 13.0.0 browser distribution (MIT; see
  [LICENSE.mermaid.txt](serve/web/LICENSE.mermaid.txt) and the third-party notices embedded at the start of the bundle).
  Source: [mermaid-js/mermaid](https://github.com/mermaid-js/mermaid), npm package `mermaid@13.0.0`,
  `dist/mermaid.min.js`, SHA-256 `bf855332d909c8a5ec994c173e012110dea009ff1fc5d562cd736a76d4971bc5`.
  No npm or internet access is required by an installed Maya instance.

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
