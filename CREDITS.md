# Credits and license

- **People:** Project Maya is created and led by Peasant Smith ([@mw00](https://github.com/mw00),
  [X](https://x.com/PeasantSmith)), who owns the project, its name and the Maya models.
  [@needmorevram](https://github.com/needmorevram) ([X](https://x.com/needmorevram)) is a co-maintainer and
  contributed major features: DFlash2 drafting, EXL3 support, KV streaming,
  conversation checkpoints, the layer-split search, the expert profile and the CPU expert kernels, and for
  `maya-ds4` the 3.5-bit EXL3 option, tensor parallel over 4 / 8 GPUs and the threaded expert-cache swaps (#276). Thanks also to everyone who sent code and speed reports
  ([contributors](https://github.com/mw00/project-maya/graphs/contributors)).
- **Built on [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT License, Copyright (c) 2023-2026 The ggml
  authors): the quantization formats, the CPU dot products and the prompt path's MMQ kernels, built from a pinned
  commit (`third_party/ggml/LICENSE`).
- **Started from [Strata](https://github.com/Niko1221/Strata)** (MIT License, Copyright (c) 2026 Niko1221 and the Strata
  contributors).
- **EXL3 support** follows [exllamav3](https://github.com/turboderp-org/exllamav3)'s format, codebooks, CPU expert
  kernel and tensor-core decoding of a tile (MIT License, Copyright (c) 2025 Turboderp; `third_party/exllamav3/LICENSE`). **The DFlash2 drafter's
  forward** follows [beellama.cpp](https://github.com/Anbeeld/beellama.cpp)'s (MIT License, Copyright (c) 2023-2026
  The ggml authors, Anbeeld; `third_party/beellama.cpp/LICENSE`).
- The models: [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) by zai-org (MIT); Maya's quants and the
  image encoder file are made from zai-org's released weights and keep its license.
  [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) by zai-org (its own license); its GGUF is
  [unsloth's](https://huggingface.co/unsloth/GLM-5.3-GGUF).
  [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) by Thinking Machines (Apache 2.0); Maya's
  quant is made from Thinking Machines' released weights and keeps its license; the vision file and drafter GGUF are
  [unsloth's](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF).
  [Inkling 2 Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) by Thinking Machines (Apache 2.0); its GGUF, drafter and vision files are
  [peasantsmith's](https://huggingface.co/peasantsmith/Inkling-2-Small-GGUF), made from Thinking Machines' released weights, and keep its license.
  [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by Qwen (Apache 2.0); its GGUF quants are
  [unsloth's](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) and
  [ISTA-DASLab's](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF); its FITQ quant is
  [peasantsmith's](https://huggingface.co/peasantsmith/Qwen4-35B-A3B-FITQ); the drafter, n-gram table and vision files are
  [peasantsmith's](https://huggingface.co/peasantsmith/Qwen4-35B-A3B-Maya-GGUF) and keep its license.
  [Ling-3.2-air](https://huggingface.co/inclusionAI/Ling-3.2-air) by inclusionAI (MIT); Maya's quants and the vision
  file are made from inclusionAI's released weights and keep its license.
  [Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
  by Mistral AI (Mistral 5 Ecosystem Open-Weight License); Maya's quants and the vision file are made from Mistral AI's
  released weights and keep its license.
  [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) by DeepSeek (MIT); Maya's
  quant, its n-gram tables, the drafter and the vision tower are made from DeepSeek's released weights and keep its
  license; the other 1214 options are [unsloth's GGUFs](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF)
  and LibertAIDAI's EXL3 quants ([2.9](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw) and
  [3.5 bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-3.5bpw)).
  [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) by DeepSeek (MIT); Maya's
  quant, its Engram tables and the drafter are made from DeepSeek's released weights and keep its license; the vision
  tower comes from DeepSeek's checkpoint, the GGUF option from
  [unsloth's GGUFs](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF), the EXL3 options are
  turboderp's ([2.25 bpw](https://huggingface.co/turboderp/DeepSeek-V4.1-Flash-1017-exl3/tree/2.25bpw)) and
  LibertAIDAI's earlier 1017 quants ([2.9](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw) and
  [3.5 bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw)). The optional DFlash2 drafter
  ([GLM-5.3-Flash-DFlash2-GGUF](https://huggingface.co/Anbeeld/GLM-5.3-Flash-DFlash2-GGUF) by Anbeeld) is CC BY-NC-ND
  4.0, non-commercial use only, and is downloaded only when you choose it.
- The dashboard's font: Outfit (SIL Open Font License 1.1, `serve/web/fonts/OFL.txt`); its icons:
  [Lucide](https://lucide.dev) (ISC License, `serve/web/LICENSE.lucide.txt`); its UI library:
  [Preact](https://preactjs.com) (MIT License) with [htm](https://github.com/developit/htm) (Apache License 2.0),
  bundled in `serve/web/preact.js` with their notices.
- Maya is open source under the [MIT License](LICENSE); the notices in [LICENSE](LICENSE) and `third_party/` stay
  with every copy.

**Qwen4 · Mistral 5 Nano** - [Project Maya Attribution License 1.0](LICENSES.md) (`LicenseRef-Maya-Attribution-1.0`). Programs using these engines must display the applicable attribution notice. See [LICENSES.md](LICENSES.md).
