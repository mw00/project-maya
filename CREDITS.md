# Credits and license

- **People:** Project Maya is created and led by Peasant Smith ([@mw00](https://github.com/mw00),
  [X](https://x.com/PeasantSmith)), who owns the project, its name, and the Maya models.
  [@needmorevram](https://github.com/needmorevram) ([X](https://x.com/needmorevram)) is a co-maintainer and
  contributed major features: DFlash2 drafting, EXL3 support, KV streaming,
  conversation checkpoints, the layer-split search, the expert profile, the CPU expert kernels, and for
  `maya-ds4` the 3.5-bit EXL3 option, tensor parallel over 4 / 8 GPUs, and the threaded expert-cache swaps (#276).
  Thanks also to everyone who sent code and speed reports
  ([contributors](https://github.com/mw00/project-maya/graphs/contributors)).
- **Built on [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT License, Copyright (c) 2023-2026 The ggml
  authors): the quantization formats, CPU dot products, and prompt path MMQ kernels, built from a pinned
  commit ([third_party/ggml/LICENSE](third_party/ggml/LICENSE)).
- **Started from [Strata](https://github.com/Niko1221/Strata)** (MIT License, Copyright (c) 2026 Niko1221 and the Strata
  contributors).
- **EXL3 support** follows [exllamav3](https://github.com/turboderp-org/exllamav3)'s format, codebooks, CPU expert
  kernel, and tensor-core decoding of a tile (MIT License, Copyright (c) 2025 Turboderp;
  [third_party/exllamav3/LICENSE](third_party/exllamav3/LICENSE)).
- **The DFlash2 drafter's forward** follows [beellama.cpp](https://github.com/Anbeeld/beellama.cpp)'s (MIT License,
  Copyright (c) 2023-2026 The ggml authors, Anbeeld;
  [third_party/beellama.cpp/LICENSE](third_party/beellama.cpp/LICENSE)).

## Models and model licenses

Listed largest to smallest. Upstream model licenses apply to model files and weights, not to Maya's code (see [LICENSES.md](LICENSES.md#the-models)).

- **[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** by DeepSeek (MIT). Maya's
  quants, n-gram tables, drafter, and vision tower are made from DeepSeek's released weights and keep its license.
  Additional 1214 options are [unsloth's GGUFs](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) and
  LibertAIDAI's EXL3 quants ([2.9](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw) and
  [3.5 bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-3.5bpw)).
- **[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)** by DeepSeek (MIT). Maya's
  quants, Engram tables, and drafter are made from DeepSeek's released weights and keep its license; the vision tower
  comes from DeepSeek's checkpoint. Also available: turboderp's EXL3 quant
  ([2.25 bpw](https://huggingface.co/turboderp/DeepSeek-V4.1-Flash-1017-exl3/tree/2.25bpw)). Legacy third-party 1017
  options (no longer in the setup picker): [unsloth's GGUFs](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF)
  and LibertAIDAI's earlier EXL3 quants ([2.9](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw) and
  [3.5 bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw)).
- **[GLM-5.3](https://huggingface.co/zai-org/GLM-5.3)** by Z.ai uses its own model license.
  [Maya-XS](https://huggingface.co/peasantsmith/GLM-5.3-Maya-GGUF) and
  [unsloth's UD-IQ2_M](https://huggingface.co/unsloth/GLM-5.3-GGUF) are available.
- **[Inkling 2 Small](https://huggingface.co/thinkingmachines/Inkling-2-Small)** by Thinking Machines (Apache 2.0). Its
  GGUF, drafter, and vision files are [peasantsmith's](https://huggingface.co/peasantsmith/Inkling-2-Small-GGUF),
  made from Thinking Machines' released weights, and keep its license.
- **[MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash)** by MiniMax. Maya provides XS and S.
  Mia-AiLab provides the [EXL3 option](https://huggingface.co/Mia-AiLab/MiniMax-M3.1-Flash-EXL3-EAQ-v1-3.5-bpw) and hosts
  the vision and DSpark files. See the [MiniMax Community License](LICENSE.minimax-m31), including the commercial use
  requirements for "Built with MiniMax M3.1-Flash".
- **[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)** by Z.ai (MIT). Maya's quants and image encoder are
  made from Z.ai's released weights and keep its license. Maya-M-Derisked includes a weight edit by
  [Blackfrost_AI](https://x.com/Blackfrost_AI). Community EXL3 options: turboderp's
  [3.05 bpw](https://huggingface.co/turboderp/GLM-5.3-Flash-exl3/tree/3.05bpw) and
  [4.05 bpw](https://huggingface.co/turboderp/GLM-5.3-Flash-exl3/tree/4.05bpw). The optional DFlash2 drafter
  ([GLM-5.3-Flash-DFlash2-GGUF](https://huggingface.co/Anbeeld/GLM-5.3-Flash-DFlash2-GGUF) by Anbeeld) is
  CC BY-NC-ND 4.0, non-commercial use only, and is downloaded only when you choose it.
- **[Hy4-Flash](https://huggingface.co/tencent/Hy4-flash)** by Tencent. Maya provides XS, S, M, and L. Tencent also
  provides the AngelSlim Q4_K_M option. See the [Tencent Hy License 1.0](LICENSE.hy4-flash).
- **Qwen-3.8-Flash-Next** by Qwen. Peasant Smith provides the GGUF of Blackfrost-AI's CYBER-FROST fine-tune. Unsloth
  provides the base model's UD-IQ2_XS and the shared vision file. See the
  [Qwen Community License 1.0](LICENSE.qwen-community-1.0).
- **[Ling-3.2-air](https://huggingface.co/inclusionAI/Ling-3.2-air)** by inclusionAI (MIT). Maya's quants and vision
  file are made from inclusionAI's released weights and keep its license.
- **[Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)**
  by Mistral AI (Mistral 5 Ecosystem Open-Weight License). Maya's quants and vision file are made from Mistral AI's
  released weights and keep its license. (For the Mistral 5 Nano engine license, see [LICENSES.md](LICENSES.md).)
- **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** by Qwen (Apache 2.0, [LICENSE.qwen4](LICENSE.qwen4)).
  Its GGUF quants are [unsloth's](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) and
  [ISTA-DASLab's](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF); its FITQ quant is
  [peasantsmith's](https://huggingface.co/peasantsmith/Qwen4-35B-A3B-FITQ); the drafter, n-gram table, and vision files
  are [peasantsmith's](https://huggingface.co/peasantsmith/Qwen4-35B-A3B-Maya-GGUF) and keep its license. (For the Qwen4
  engine license, see [LICENSES.md](LICENSES.md).)
- **[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** by Thinking Machines (Apache 2.0). Maya's
  quant is made from Thinking Machines' released weights and keeps its license. Unsloth converted the vision and drafter
  GGUFs ([unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)), hosted by Maya.

## Dashboard and repository licenses

- The dashboard's font: Outfit (SIL Open Font License 1.1, [serve/web/fonts/OFL.txt](serve/web/fonts/OFL.txt)); its icons:
  [Lucide](https://lucide.dev) (ISC License, [serve/web/LICENSE.lucide.txt](serve/web/LICENSE.lucide.txt)); its UI
  library: [Preact](https://preactjs.com) (MIT License) with [htm](https://github.com/developit/htm) (Apache License 2.0),
  bundled in `serve/web/preact.js` with their notices.
- The [MIT License](LICENSE) covers Maya except for the paths and third-party materials listed in
  [LICENSES.md](LICENSES.md) (including templates, wheels, and the Project Maya Attribution License 1.0 engines). Keep
  the applicable copyright and permission notices with distributed copies.

**Qwen4 · Mistral 5 Nano** - [Project Maya Attribution License 1.0](LICENSES.md) (`LicenseRef-Maya-Attribution-1.0`).
Programs using these engines must display the applicable attribution notice. See [LICENSES.md](LICENSES.md).
