# Muse Glimmer 1.5 30B (maya-glimmer) — work in progress

Muse Glimmer 1.5 30B is Meta Superintelligence Labs' open-weight hybrid-attention model (29.6 B dense parameters plus a
~1.8 B ViT-G/14 perception encoder, 52 blocks: 39 sliding-window-2048 and 13 global, gated attention with GQA 32 Q / 2
KV heads, head dim 128, SwiGLU, vocabulary 202,048, up to 1 M tokens of context, Apache-2.0).  This branch adds a Maya
engine for it, **maya-glimmer**, and the server-side support its chat format needs.

> **Status: draft PR, not finished.**  Text chat, reasoning, tool calls, streaming and prompt-prefix reuse work on
> CUDA (tested on 2× RTX 3090, Q8_0, 512K context, f16 KV, ~23–24 tok/s decode).  Vision, drafting (DFlash-2/MTP),
> more than one conversation at a time and `thinking_budget` are not implemented yet; `maya.py --setup` does not yet
> offer the model (write the config by hand, below).  Hardware testers welcome — open an issue or comment on the PR.

## What it is

- **Engine:** `src/glimmer/glimmer_main.cpp` → `maya-glimmer`.  It speaks Maya's stdio protocol (`INFO / READY / GEN /
  PP / T / DONE / STOP`) and runs the model through **llama.cpp's muse-glimmer graph** — the same weights, quants and
  kernels llama.cpp uses — from the checkout in `third_party/llama.cpp`.  The conversation cache is llama.cpp's KV
  cache; a prompt that continues the previous one reads only its new tail (prefix reuse by token ids).
- **Build:** `cmake/glimmer.cmake` adds the `maya-glimmer` target, linked to a llama.cpp build
  (`MAYA_GLIMMER_LLAMA_DIR`).  `-DMAYA_GLIMMER_ONLY=ON` builds just this target.
- **Chat format:** the model's own template (`tools/glimmer/chat_template.jinja`, copied from the GGUF) is the
  recipient dialect:

  ```
  <|begin_of_text|><|start|>system<|message|>...<|eot|>
  <|start|>user<|message|>...<|eot|>
  <|start|>assistant to=self<|message|>reasoning<|eom|>
  <|start|>assistant to=commentary<|message|>interim update<|eom|>
  <|start|>assistant to=user<|message|>answer<|eot|>
  ```

  A message ends with `<|eom|>` when the assistant's turn goes on and `<|eot|>` when the turn ends.  `to=self` is
  private reasoning; `to=commentary` and `to=user` are answer text; `to=<tool name>` is a tool call whose body is an
  ATEM block:

  ```
  <atem:function_calls>
  <atem:invoke name="get_weather">
  <atem:parameter name="city">Paris</atem:parameter>
  </atem:invoke>
  </atem:function_calls>
  ```

- **Server:** `ChatTemplate` recognises the template (bos token, `strftime_now`, reasoning-strength mapping: Maya's
  `low / medium / high / max` → the template's `low / medium / high / xhigh`; there is no thinking off, the lowest is
  `low`).  `GlimmerRewriter` (in `serve/frontend.py`) rewrites the recipient dialect as it streams into what
  `OutputParser` reads: `THINK_AGAIN … </think>` for `to=self`, text for `commentary`/`user`, and GLM-form
  `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>…` calls (arguments stream and are typed by the
  request's schemas).  `<|eot|>` is a server stop token; `tool_choice: "required"` / a named tool prefills the
  recipient header.

## Build

1. **llama.cpp libraries** (once; needs CMake 3.24+, Ninja, a C++17 compiler; CUDA toolkit for the GPU build):

   ```bash
   py tools/glimmer/build_llama.py                  # GPU's compute capability detected (e.g. sm_86)
   py tools/glimmer/build_llama.py --cpu            # no CUDA
   py tools/glimmer/build_llama.py --cuda-arch 89   # pick the sm_XX yourself
   ```

   This configures `third_party/llama.cpp` and builds the `llama` target into `build-glimmer-llama/` (Windows:
   `src\llama.lib`, `bin\*.dll`; the script runs Visual Studio's `vcvars64.bat` itself).

2. **maya-glimmer**:

   ```bash
   cmake -S . -B build-glimmer -G Ninja -DMAYA_GLIMMER_ONLY=ON
   cmake --build build-glimmer --target maya-glimmer
   ```

   `cmake/glimmer.cmake` looks for `build-glimmer-llama/` by default; for a llama.cpp build elsewhere pass
   `-DMAYA_GLIMMER_LLAMA_DIR=<folder>`.  Then copy `maya-glimmer.exe` and the DLLs beside it (`llama.dll`,
   `ggml*.dll` — the build copies them from the llama.cpp build) into `build/`, where Maya looks for its engines.

3. **Model files.**  A GGUF of Muse Glimmer 1.5 (e.g. `AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF`: Q8_0
   27.6 GiB, Q6_K 21.3 GiB, mmproj F16 3.6 GiB) plus a tokenizer folder extracted from it:

   ```bash
   py tools/strata_tokenizer.py --gguf <model.gguf> --out <model-dir>/maya-glimmer
   ```

   That writes `<model-dir>/maya-glimmer/tokenizer/{vocab.json,merges.txt,token_type.json,tokenizer.json,
   chat_template.jinja}`.

4. **Config** (`maya-glimmer.json`, git-ignored like Maya's other run configs).  Example for two 24 GB cards:

   ```json
   {
     "exe": "D:\\AI\\project-maya\\build\\maya-glimmer.exe",
     "backend": "cuda",
     "gpu": [0, 1],
     "args": ["--serve", "--model", "D:\\AI\\Models\\Muse-Glimmer-1.5-30B-Uncensored\\Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf",
              "--max-context", "524288", "--kv", "f16", "--gpu-layers", "999", "--tensor-split", "0.5,0.5",
              "--prefill-chunk", "2048", "--ubatch", "512", "--cpu-threads", "8", "--flash-attn", "auto"],
     "cwd": "D:\\AI\\project-maya",
     "tokenizer": "D:\\AI\\Models\\Muse-Glimmer-1.5-30B-Uncensored\\maya-glimmer\\tokenizer",
     "chat_template": "D:\\AI\\Models\\Muse-Glimmer-1.5-30B-Uncensored\\maya-glimmer\\tokenizer\\chat_template.jinja",
     "model_name": "muse-glimmer-1.5-30b",
     "port": 18443,
     "host": "0.0.0.0",
     "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
     "reasoning_effort": "high",
     "lib_dirs": ["C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.8\\bin"],
     "log": "D:\\AI\\project-maya\\maya-glimmer.log",
     "installer": {"family": "glimmer", "quant": "Q8_0"}
   }
   ```

   Then `py maya.py --config maya-glimmer.json` (or `maya.sh --config ...`) starts the server on the config's port.

## Engine options (`maya-glimmer --help`)

- `--model F` — the GGUF; `--max-context N` — positions (default: trained context); `--kv f16|q8|q4`
- `--gpus LIST`, `--tensor-split A,B`, `--ngl N`, `--prefill-chunk N`, `--ubatch N`, `--cpu-threads N`,
  `--flash-attn on|off|auto`, `--swa-full on|off`
- `--mmproj F` is accepted but image input is **not enabled** in this engine yet (text only).
- `--drafting`, `--ablate`, `--layer-split`, `--reserve-gb`, `--parallel > 1`: accepted/ignored (single conversation,
  no drafting, no ablation).
- `--info` prints what the loader sees; `--version`, `--licence`.

## Known limits / next steps

- **Vision:** ViT-G/14 perception encoder (mmproj) not wired in; `GENI` image prompts answer `ERR`.
- **Drafting:** no DFlash-2 drafter yet; decode is plain autoregressive.
- **Thinking budget:** the config's `thinking_budget` is not applied (the parser reads the model's own `to=self` /
  `<|eom|>` bounds; `/health` reports no budget support).
- **Setup/download:** `maya.py --setup` does not offer Muse Glimmer yet; the config above is written by hand.  A
  `tools/glimmer/download.json` and setup wiring are the next step for the PR.
- **Reasoning strength:** the template's `high` (256) is verbose; `low` (8) or `medium` (32) can be tried per request.
- **Multi-GPU:** `--tensor-split 0.5,0.5` splits by layer through llama.cpp (tested on 2× RTX 3090, no NVLink).

## Testing the PR

Quick checks after building:

```bash
serve/test_glimmer_frontend.py          # template flags/render, recipient dialect, ATEM tool calls, stop ids (CPU)
```

Through the API (`http://127.0.0.1:18443/v1`): a plain chat should return `content` and `reasoning_content` separately
and `finish_reason: "stop"`; a request with tools should return `tool_calls` (arguments stream when `stream: true`);
a follow-up with the tool result should answer and show `cached_tokens` reuse.  Hardware reports (other GPUs, quants,
context sizes, throughput) are very welcome on the tracking issue / PR.
