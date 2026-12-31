<!-- SPDX-License-Identifier: Apache-2.0 -->
# Model chat templates

A Qwen4 GGUF supplies the UTF-8 string in `tokenizer.chat_template` in its first part. A FITQ directory supplies the template with its tokenizer. An explicit `chat_template.jinja` beside the weights takes precedence, including one at the root of a split model's directory. Setup places the chosen file in the tokenizer pack. Without a template the installer tells the user where to put one.

The header checker compares the byte count and SHA-256 digest in the manifest, or compares against the exact bytes of a file supplied with `--template`. A mismatch is informational.

The chat fixtures use the recorded GGUF header strings in `tests/maya-core/real_stubs/real_headers.json`. The template digest in `tests/maya-core/chat/render_cases.json` identifies the expected prompt dialect. Each rendered prompt or input error must match the corresponding entry in `render_goldens.json`. Data from this fixture is for tests alone.
