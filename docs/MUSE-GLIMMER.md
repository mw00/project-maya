# Muse Glimmer 1.5 30B (maya-glimmer)

Muse Glimmer 1.5 30B is Meta Superintelligence Labs' open-weight hybrid-attention model (29.6 B dense parameters plus a
~1.8 B ViT-G/14 perception encoder, 52 blocks: 39 sliding-window-2048 and 13 global, gated attention with GQA 32 Q / 2
KV heads, head dim 128, SwiGLU, vocabulary 202,048, up to 1 M tokens of context, Apache-2.0).  This branch adds a Maya
engine for it, **maya-glimmer**, and the server-side support its chat format needs.

> **Status: works end to end on CUDA.**  Text chat, reasoning, tool calls, streaming, prompt-prefix reuse and
> **DFlash2 speculative decoding** work (tested on 2× RTX 3090, Q8_0, 512K context, f16 KV: ~23–24 tok/s decode plain,
> 58-106 tok/s decode with the drafter; up to four conversation caches are kept for switching between sessions).
> Pictures work through the pack's vision projector (`--mmproj`): llama.cpp's `mtmd` library runs the ViT-G/14 tower in
> the engine, on the CPU (~20 s a picture at 8 threads; nothing kept on a GPU), and the Monitor's GPU map / Speculation
> figures come from the engine's VRAM and STAT lines.  Known limits: simultaneous conversations (more than one request
> decoded at a time) are not implemented yet;
> the server's `thinking_budget` is deliberately not applied (no thinking cap — the effort level in the prompt decides
> how long it reasons); `maya.py --setup` does not yet offer the model (write the config by hand, below).  Hardware
> testers welcome — open an issue or comment on the PR.

## What it is

- **Engine:** `src/glimmer/glimmer_main.cpp` → `maya-glimmer`.  It speaks Maya's stdio protocol (`INFO / READY / GEN /
  PP / T / DONE / STOP`) and runs the model through **llama.cpp's muse-glimmer graph** — the same weights, quants and
  kernels llama.cpp uses — from the checkout in `third_party/llama.cpp`.  The conversation cache is llama.cpp's KV
  cache; a prompt that continues the previous one reads only its new tail (prefix reuse by token ids).  With
  `--draft <dflash.gguf>` it also runs DFlash2 speculative decoding: the drafter proposes 16-token blocks and the
  target verifies them in one batched decode (sampling every emitted token itself).  Up to four conversation caches
  (`--slots N`, default 4) are kept: the active one lives in the KV context, the others are parked in host RAM
  (`llama_state_seq_get_data` / `set_data`) and matched by prompt prefix - switching between sessions restores a
  session's cache instead of reading its prompt again (LRU beyond `--slots`; a brand-new session reads its prompt once).
  It also reports the Monitor's figures: the GPU map ("What fills the GPU") from `VRAM` lines measured at load
  (llama.cpp's `llama_get_memory_breakdown`: each GPU's model weights, KV cache, compute buffers and the DFlash2
  drafter, with the layers each card holds) and `STAT tok_s=.. ms_tok=.. draft_acc=.. draft_off=..` every
  `--stat-every` (8) tokens for the live decode rate and the Speculation card.  With `--mmproj <mmproj.gguf>` it reads
  pictures: the server resizes a picture to the tower's merged-patch grid and expands the template's one `<|patch|>`
  placeholder into `<|image_start|> <|patch|> × n <|image_end|>`; the engine's mtmd tower encodes the pixels and its
  rows are decoded at those positions instead of token ids.  A cached conversation's image rows are reused only for
  the same pixels at the same place (a different picture re-reads from its span).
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
   `-DMAYA_GLIMMER_LLAMA_DIR=<folder>`.  The llama.cpp build must carry `mtmd` too (the vision projector's library:
   `tools/glimmer/build_llama.py` builds `llama` and `mtmd`).  Then copy `maya-glimmer.exe` and the DLLs beside it
   (`llama.dll`, `ggml*.dll`, `mtmd.dll` — the build copies them from the llama.cpp build) into `build/`, where Maya
   looks for its engines.

3. **Model files.**  A GGUF of Muse Glimmer 1.5 (e.g. `AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF`: Q8_0
   27.6 GiB, Q6_K 21.3 GiB, mmproj F16 3.6 GiB) plus a tokenizer folder extracted from it:

   ```bash
   py tools/strata_tokenizer.py --gguf <model.gguf> --out <model-dir>/maya-glimmer
   ```

   That writes `<model-dir>/maya-glimmer/tokenizer/{vocab.json,merges.txt,token_type.json,tokenizer.json,
   chat_template.jinja}`.

   **Optional drafter (DFlash2, for speculative decoding):** `dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` (2.96 GB) or
   `-Q4_0.gguf` (1.57 GB) from `ggml-org/Muse-Glimmer-1.5-30B-GGUF`; put it anywhere and pass its path to
   `--draft`.  The drafter is the base model's (2.8 B, 5 layers, SWA 2048, 16-position block diffusion); it also
   drafts well for the uncensored weights (see the speeds below).  Without `--draft` the engine decodes plain.

4. **Config** (`maya-glimmer.json`, git-ignored like Maya's other run configs).  Example for two 24 GB cards:

   ```json
   {
     "exe": "D:\\AI\\project-maya\\build\\maya-glimmer.exe",
     "backend": "cuda",
     "gpu": [0, 1],
     "args": ["--serve", "--model", "D:\\AI\\Models\\Muse-Glimmer-1.5-30B-Uncensored\\Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf",
              "--max-context", "524288", "--kv", "f16", "--gpu-layers", "999", "--tensor-split", "0.5,0.5",
              "--prefill-chunk", "2048", "--ubatch", "512", "--cpu-threads", "8", "--flash-attn", "auto",
              "--draft", "D:\\AI\\Models\\Muse-Glimmer-1.5-30B-Uncensored\\dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf",
              "--drafting", "auto"],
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

## Measured speeds

On the machine this branch was developed on — 2× RTX 3090 24 GB (PCIe, no NVLink; llama.cpp layer split 0.5/0.5),
Windows 10, CUDA 12.8 — with **Q8_0** (29.6 GB uncensored GGUF), **f16** KV cache, `--max-context 524288`,
`--flash-attn auto` and 8 CPU threads.  The engine reports at load: weights 13.2 GiB on GPU 0 + 13.6 GiB on GPU 1
(1.36 GiB CPU-mapped), KV 3.0 + 3.5 GiB at 512K, all 53 layers on the GPUs.

Through the OpenAI API (`/v1/chat/completions`, greedy, `reasoning_effort: low`, 64–96 tokens generated, prompt =
repeated log text; prefill and decode figures from the response's `timings`, so the "new" tokens are only the part the
engine actually read — the rest was prefix-cache reuse):

| prompt tokens (total) | new tokens read | prefill tok/s | decode tok/s |
| ---: | ---: | ---: | ---: |
| 2,025 | 1,979 | 2,320 | 22.5 |
| 7,497 | 5,476 | 2,188 | 22.7 |
| 14,805 | 7,312 | 2,020 | 22.5 |
| 29,385 | 14,584 | 1,615 | 21.9 |
| 59,523 | 30,142 | 1,247 | 16.9 |
| 120,361 | 60,842 | 641 | 15.6 |
| 242,037 | 121,680 | 377 | 11.3 |

Short-prompt chat on that 2×3090 Q8_0 setup is about **22–24 tok/s decode** and **~2.3K tok/s prefill**; decode falls
as the context grows (the 13 global layers attend the whole history; the other 39 are sliding-window-2048).

The repository's standard `maya.py --bench` (2K and 8K prompts, 256-token greedy answers, three repeats) ran on
**Q6_K on one RTX 3090** (GPU 1; the desktop was using GPU 0, so the Q8_0 2×3090 config could not pass the
quiet-machine gate), context 16K, f16 KV:

- decode: **30.1 tok/s** median (22.5–30.2) over three 256-token answers
- prompt reading: **724 tok/s** median at 2K (551–843); **546 tok/s** at 8K (439–674)
- load 23 s; result line: `DESKTOP-GD43ITJ | NVIDIA GeForce RTX 3090 | 610.47 | muse-glimmer-1.5-30b-uncensored Q6_K |
  16K KV f16 no drafting | 38df06f1+changes | v1.2.33 | decode 30.1 (22.5-30.2) | prompt 2K 724 / 8K 546 | 2026-12-20`
  (Ryzen 7 5800X3D, 128 GB RAM)

The same standard `--bench` **with drafting** — Q6_K + the Q4_0 DFlash2 drafter, one RTX 3090, 16K ctx, f16 KV:

- decode: **98.2 tok/s** median (48.9–140.8) over three 256-token answers; 23% of drafts accepted
- prompt reading: **1,144 tok/s** median at 2K (1142–1156); **1,113 tok/s** at 8K (1028–1119)
- load 25 s; result line: `DESKTOP-GD43ITJ | NVIDIA GeForce RTX 3090 | 610.47 | muse-glimmer-1.5-30b-uncensored Q6_K |
  16K KV f16 DFlash2 block diffusion (16-position block), 23% of drafts accepted | 016d73b6+changes | v1.2.33 |
  decode 98.2 (48.9-140.8) | prompt 2K 1144 / 8K 1113 | 2026-12-20`

A quiet-machine `--bench` of the Q8_0 two-card config is still to do; hardware reports (other GPUs, quants, context
sizes, throughput) are welcome.

### With DFlash2 speculative decoding

The same 2×3090 Q8_0 config with `--draft dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` (drafter on one card, 2.8 GiB; GPU
memory 21.2 + 23.3 GiB in all at 512K f16 KV).  The drafter proposes a 16-token block per forward pass, seeded with
the target model's layer inputs (layers 2, 14, 26, 38, 50); the target verifies the block in one batched decode and
still samples every token it emits, so the output distribution is the target's own.  Greedy, `reasoning_effort: low`,
short prompts through the API:

| prompt | generated tokens | decode tok/s | drafts accepted | blocks |
| --- | ---: | ---: | ---: | ---: |
| "Name the largest planet …" | 43 | 81.1 | 37 / 75 (49%) | 5 |
| "Write a haiku about winter …" | 200 | 71.7 | 159 / 600 (27%) | 40 |
| "What is 17 * 23?" | 38 | 106.3 | 32 / 75 (43%) | 5 |
| "Explain in two sentences why the sky is blue." | 113 | 57.7 | 84 / 420 (20%) | 28 |

Prompt reading with the drafter (new tokens actually read, same prompts as the plain table above): 2K 1,727 tok/s,
7.5K total 1,699, 14.8K 1,591, 29.4K 1,503 — about 7–26% slower than plain, since every prompt token also passes
through the drafter's KV injection.  Decode on those 96-token generations: 43.5–48.8 tok/s against 21.9–22.7 plain.

So decode is **2.5–4.7× faster** depending on how predictable the text is (acceptance 20–50% on this uncensored
fine-tune with the base model's drafter), and prompt reading is 0–26% slower.  `--drafting off` (or no `--draft`)
decodes plain; `--draft-n` (default 15) trades a larger verify batch for fewer drafting rounds (8 measured slower
here).

## Engine options (`maya-glimmer --help`)

- `--model F` — the GGUF; `--max-context N` — positions (default: trained context); `--kv f16|q8|q4`
- `--gpus LIST`, `--tensor-split A,B`, `--ngl N`, `--prefill-chunk N`, `--ubatch N`, `--cpu-threads N`,
  `--flash-attn on|off|auto`, `--swa-full on|off`
- `--draft F` — DFlash drafter GGUF (e.g. `dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf`): speculative decoding;
  `--draft-n N` draft tokens per block (default block_size-1 = 15; 0 disables); `--drafting auto|off`
- `--slots N` - conversation caches kept for prefix reuse across sessions (default 4, 1..8); parked in host RAM
- `--stat-every N` - a STAT line (live decode rate, DFlash2 drafts kept) every N generated tokens (default 8; 0: none)
- `--mmproj F` - the vision projector GGUF (the pack's `mmproj-*.gguf`): reads pictures through llama.cpp's mtmd tower,
  on the CPU (pictures only; video is not enabled).  Without it the engine is text only.
- `--ablate`, `--layer-split`, `--reserve-gb`, `--parallel > 1`: accepted/ignored (single conversation, no ablation).
- `--info` prints what the loader sees; `--version`, `--licence`.

## Known limits / next steps

- **Vision:** pictures work through the pack's mmproj (ViT-G/14 via llama.cpp's mtmd): the server resizes to the
  merged-patch grid (patch 14 × merge 2 = 28 px cells, at most 4096 image tokens a picture) and the tower runs in the
  engine on the CPU (~20 s for a 299-token picture at 8 threads; nothing kept on a GPU).  Videos are not enabled.
  The uncensored pack's mmproj spells the projector `muse-glimmer-1.5`, which the pinned llama.cpp `mtmd` refuses
  (`unknown projector type`).  `tools/glimmer/fix_mmproj.py` rewrites that one metadata string to `muse-glimmer` in a
  copy (or `--in-place`): use it on the pack's mmproj before `--mmproj` (or teach the spelling to mtmd yourself).
- **Drafter:** the DFlash2 drafter is the base model's (2.8 B); on the uncensored weights acceptance is 20–50%,
  content dependent.  Only `--draft-n` block length is tunable; a drafter fine-tuned on the uncensored weights
  would likely accept more.
- **Thinking budget:** none is applied — Muse Glimmer runs with **no thinking cap** (by preference; the parser reads
  the model's own `to=self` / `<|eom|>` bounds and `/health` reports no budget support).  With a very small
  `max_tokens` (a couple of hundred) at `high`/`max` effort the answer can be cut inside the reasoning (empty content,
  `finish_reason: "length"`): use `reasoning_effort: low` / `medium`, or a larger cap.
- **Concurrency:** one request is decoded at a time; `--slots` keeps several conversations' KV caches for fast
  switching, not simultaneous decoding.  Parked states take host RAM (roughly the conversation's KV size: about
  13 KB per cached token at f16 before SWA compression; a 40K-token conversation parked is ~0.5 GB).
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
