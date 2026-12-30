<p align="center"><a href="README.md">English</a> | <a href="README.ja.md">日本語</a> | 简体中文 | <a href="README.pt-BR.md">Português</a></p>

<p align="center"><img src="assets/maya-logo.png" width="128" alt="Maya logo"></p>

<h1 align="center">Project Maya</h1>

<p align="center"><b>在你自己的硬件上运行大语言模型。</b><br>
在浏览器中直接对话，或通过 OpenAI 与 Anthropic API 接入你的工具。<br>
<a href="https://mayaengine.dev/">mayaengine.dev</a></p>

<p align="center">
<a href="https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/project-maya/badges/deepseek1214.svg" alt="DeepSeek-V4.1-Flash-1214 Maya downloads"></a>
<a href="https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/project-maya/badges/deepseek.svg" alt="DeepSeek-V4.1-Flash-1017 Maya downloads"></a>
<a href="https://huggingface.co/peasantsmith/GLM-5.3-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/project-maya/badges/glm53.svg" alt="GLM-5.3 Maya downloads"></a>
<a href="https://huggingface.co/peasantsmith/Inkling-2-Small-GGUF"><img src="https://raw.githubusercontent.com/mw00/project-maya/badges/inkling-small.svg" alt="Inkling 2 Small downloads"></a>
<a href="https://huggingface.co/peasantsmith/MiniMax-M3.1-Flash-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/project-maya/badges/minimax.svg" alt="MiniMax-M3.1-Flash Maya downloads"></a>
<a href="https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/project-maya/badges/glm.svg" alt="GLM-5.3-Flash Maya downloads"></a>
<a href="https://huggingface.co/peasantsmith/Hy4.1-Flash-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/project-maya/badges/hy41.svg" alt="Hy4.1-Flash Maya downloads"></a>
<a href="https://huggingface.co/peasantsmith/Hy4-Flash-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/project-maya/badges/hy4.svg" alt="Hy4-Flash Maya downloads"></a>
<a href="https://huggingface.co/peasantsmith/CYBER-FROST-3.8-PS-GUFF"><img src="https://raw.githubusercontent.com/mw00/project-maya/badges/qwen38.svg" alt="Qwen3.8-Flash-Next downloads"></a>
<a href="https://huggingface.co/peasantsmith/Ling-3.2-air-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/project-maya/badges/ling.svg" alt="Ling-3.2-air Maya downloads"></a>
<a href="https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/project-maya/badges/nemochonk.svg" alt="Mistral 5 Nano Maya downloads"></a>
<a href="https://huggingface.co/peasantsmith/Qwen4-35B-A3B-FITQ"><img src="https://raw.githubusercontent.com/mw00/project-maya/badges/qwen4.svg" alt="Qwen4-35B-A3B Maya downloads"></a>
<a href="https://huggingface.co/peasantsmith/Inkling-2-Mini-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/project-maya/badges/inkling.svg" alt="Inkling 2 Mini Maya downloads"></a>
</p>

<p align="center">由 <b>Peasant Smith</b> (<a href="https://github.com/mw00">@mw00</a>) 创建并主导，与 <b><a href="https://github.com/needmorevram">@needmorevram</a></b> 共同维护</p>

<p align="center"><a href="https://github.com/sponsors/mw00"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-ea4aaa?logo=githubsponsors&logoColor=white&style=for-the-badge" alt="Sponsor on GitHub" height="40"></a>
<a href="https://buymeacoffee.com/peasantsmith"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=black&style=for-the-badge" alt="Buy Me A Coffee" height="32"></a><br>
<sub>Project Maya 是免费的。如果它在你的电脑上运行良好，欢迎赞助，用于购买测试硬件和持续开发。</sub></p>

Maya 在本地运行推理。视模型而定，它可以使用显存、系统内存以及高速 NVMe 固态硬盘，支持 NVIDIA (1 到 16 块 GPU)、AMD、Intel Arc (预览)、Windows，以及实验性的 Apple Silicon。远程客户端和可选的外部工具可能会将数据发送到你的电脑之外。

- **速度：** 用户实测 GLM-5.3-Flash 在单块 RTX PRO 6000 上达到 81 tokens/s，在两块 RTX 5090 加一块 48 GB RTX 4090 (配合 DFlash2) 上达到 148.6 tokens/s。[查看各配置实测](#有多快)。
- **接近原版：** Maya 自己的 GLM-5.3-Flash 量化版本保留了 FP8 模型零样本准确率的 97.7-99.2%；DeepSeek V4.1 (1017) · Maya-S 与原版选择相同下一个 token 的概率为 92.6%，MiniMax M3.1 · Maya-S 为 87.6% (各类别平均值)。
- **API 与工具：** 兼容 OpenAI 和 Anthropic 的 API，支持工具调用，可直接用于编程智能体。
- **并发请求：** 受支持的配置最多可同时处理 8 个请求。[查看选项](docs/FLAGS.md)。
- **内置界面：** 浏览器聊天、实时 Monitor、思考级别、Models 页面、Turbo 按钮以及一条命令完成的安装 (具体功能因模型与后端而异)。

Qwen4 和 Mistral 5 Nano 引擎采用 **Project Maya Attribution License 1.0** ([LICENSES.md](LICENSES.md))。

*Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya*

*Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya*

## 快速开始

在 Linux 上运行以下命令。在 Windows 上，克隆仓库后在项目目录中运行 `START-MAYA.bat`。安装程序在下载模型文件前会先征求确认。服务就绪后打开 `http://127.0.0.1:8080`。

```sh
git clone https://github.com/mw00/project-maya.git && cd project-maya
./setup.sh
```

更多内容见[安装](#安装) · 全部文档：[docs/README.md](docs/README.md)

## <a name="the-models"></a><a name="deepseek-v41-flash-1017-new"></a><a name="minimax-m31-flash-new"></a>选择你的模型

有 Maya 自有文件时优先从这些文件开始。安装程序会为你的电脑推荐合适的大小。XS、S、M 和 L 是常见档位；FITQ 以及部分其他文件使用不同的命名。

所列大小包含必需的 n-gram 表。请为视觉文件和草稿模型另留空间。上下文上限取决于硬件。

[检查适合你电脑的模型](https://mayaengine.dev/planner/) (部分模型)，或查看[内存与显存](docs/MEMORY.md)和[模型详情](docs/MODELS.md)。如需指定特定文件，请运行 `./setup.sh --setup --model glm-maya-s24`。

<details><summary><b>DeepSeek-V4.1-Flash-1214</b> · 748 B · 283 GB 起 · 最高 1M · 图片</summary>

[deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · 支持 NVIDIA、AMD 和 Intel Arc (预览，仅 XS/S)。所列大小包含留在 NVMe 上的 Engram (n-gram) 表。

| 量化与安装 ID | 大小 | 说明 |
| --- | ---: | --- |
| **[Maya-XS](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF)** (推荐) · `deepseek-1214-maya-xs` | 283 GB | 约 121 GB 常驻 (建议约 128 GB 内存 + 显存)；Intel Arc 预览 |
| **[Maya-S](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF)** · `deepseek-1214-maya-s` | 316 GB | 约 154 GB 常驻 (建议约 192 GB 内存 + 显存)；Intel Arc 预览 |
| **[Maya-M](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF)** · `deepseek-1214-maya-m` | 338 GB | 约 177 GB 常驻 (建议约 224 GB 内存 + 显存) |
| Unsloth `UD-Q4_K_XL` / `UD-Q8_K_XL` | 459-467 GB | `deepseek-1214-ud-q4_k_xl`、`deepseek-1214-ud-q8_k_xl` (含 Maya 的表、草稿模型和视觉塔) |

安装程序还提供 LibertAIDAI 的 EXL3 量化 (`deepseek-1214-exl3-2.9bpw`、`deepseek-1214-exl3-3.5bpw`)。详见 [docs/MODELS.md](docs/MODELS.md) 和 [docs/INTEL_ARC.md](docs/INTEL_ARC.md)。

</details>

<details><summary><b>DeepSeek-V4.1-Flash-1017</b> · 748 B · 277 GB 起 · 最高 1M · 图片</summary>

[deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) · 支持 NVIDIA 和 AMD。所列大小包含留在 NVMe 上的 Engram (n-gram) 表。

| 量化与安装 ID | 大小 | 说明 |
| --- | ---: | --- |
| **Maya-S** · `deepseek-maya-s` | 340 GB | 建议 224 GB 内存 + 显存；较小系统可从 NVMe 读取专家 |
| **Maya-XS (v2)** · `deepseek-maya-xs` | 277 GB | 建议 128 GB 内存 + 显存 |

安装程序还提供 turboderp 的 EXL3 2.25 bpw (`--model DeepSeek-V4.1-Flash-1017 --ds4-quant exl3-2.25`)。详见 [docs/MODELS.md](docs/MODELS.md)。

</details>

<details><summary><b>GLM-5.3</b> · 744 B · 170.0 GB 起 · 最高 1M · 仅文本</summary>

[zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) · 激活 40 B · 支持 NVIDIA (V100+) 和 AMD ([详情](docs/GLM53.md))。

| 量化与安装 ID | 大小 | 说明 |
| --- | ---: | --- |
| **[Maya-XS](https://huggingface.co/peasantsmith/GLM-5.3-Maya-GGUF)** (推荐) · `glm-5.3-maya-xs` | 170.0 GB | 192 GB 内存池 (显存 + 内存) 可容纳整个模型 |
| Unsloth `UD-IQ2_M` · `GLM-5.3-UD-IQ2_M` | 238.6 GB | 适合最大的内存池；更接近原版 |

</details>

<details><summary><b>Inkling 2 Small</b> · 594 B · 129.7 GB 起 · 最高 1M · 图片</summary>

[thinkingmachines/Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) · 激活约 17 B · Linux 上最多 8 块 NVIDIA GPU (Windows 上 1 块)、AMD Radeon (12 GB+) 或 Linux 上的 Ryzen AI Max 192 GB。请为 MTP 草稿模型另留约 3.4 GB ([docs/INKLING2.md](docs/INKLING2.md))。

| 量化与安装 ID | 大小 | 说明 |
| --- | ---: | --- |
| **[IQ2_XXS-mix](https://huggingface.co/peasantsmith/Inkling-2-Small-GGUF)** (放得下时推荐) · `inkling-2-small-iq2_xxs-mix` | 150 GB | 约 143 GB 常驻 (建议约 160 GB 内存 + 显存) |
| **[IQ1_S-mix](https://huggingface.co/peasantsmith/Inkling-2-Small-GGUF)** · `inkling-2-small-iq1_s-mix` | 129.7 GB | 建议约 140 GB 内存 + 显存；相同的草稿模型和图片支持 |

</details>

<details><summary><b>MiniMax-M3.1-Flash</b> · 428 B · 93 GB 起 · 最高 1M · 图片</summary>

[MiniMaxAI/MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash) · 激活 23 B · 支持 NVIDIA 和 AMD (实验性手动 [Metal](docs/METAL.md) 构建需另行操作)。请为视觉与草稿文件另留约 4 GB。

| 量化与安装 ID | 大小 | 说明 |
| --- | ---: | --- |
| **Maya-XS** (推荐) · `minimax-maya-xs` | 93 GB | 建议 128 GB 内存 + 显存 |
| **Maya-S** (推荐) · `minimax-maya-s` | 122 GB | 建议 160 GB 内存 + 显存；更接近原版 |

安装程序还提供 Mia-AiLab 的 EXL3 (`--model MiniMax-M3.1-Flash --mm3-quant exl3`，197 GB；在极大内存机器上安装程序可能会优先选择 EXL3)。详见 [docs/MODELS.md](docs/MODELS.md)。

</details>

<details><summary><b>GLM-5.3-Flash</b> · 321 B · 73.4 GB 起 · 最高 1M · 图片</summary>

[zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) · 激活 18 B · 支持 NVIDIA (V100 / RTX 20+)、AMD、Windows、Intel Arc (预览，仅 XS，仅文本) 以及 Apple Silicon (实验性)。

| 量化与安装 ID | 大小 | 说明 |
| --- | ---: | --- |
| **Maya-S** (推荐) · `glm-maya-s` | 96.5 GB | 较小的内存池 (内存 + 显存) |
| **Maya-S24** · `glm-maya-s24` | 94.7 GB | 24 GB 及以下显卡：显存多出约 1.5 GB 用于专家 |
| **Maya-XS** · `glm-maya-xs` | 73.4 GB | 64 GB 内存 + 24 GB 显卡，128K 上下文；Intel Arc 预览 (仅文本) |
| **Maya-M** · `glm-maya-m` | 116 GB | 更大的内存池；面向工具调用与前端代码 |
| **Maya-M-Derisked** · `glm-maya-m-derisked` | 116 GB | 经 [Blackfrost_AI](https://x.com/Blackfrost_AI) 修改权重的 Maya-M；实验性 |
| **Maya-L** · `glm-maya-l` | 156.3 GB | 最大的内存池；最接近原版 |

安装程序还提供 turboderp 的 EXL3 量化 (`EXL3-3.05bpw`、`EXL3-4.05bpw`)。详见 [docs/MODELS.md](docs/MODELS.md)。

</details>

<details><summary><b>Hy4-Flash</b> · 220 B · 108.2 GB 起 · 最高 1M · 图片</summary>

[tencent/Hy4-flash](https://huggingface.co/tencent/Hy4-flash) · NVIDIA 和 AMD 支持图片 (Windows 上的 AMD 为实验性)。Intel Arc 预览仅支持文本。所有档位共用一个放在 NVMe 上的 63.4 GB n-gram 表。

| 量化与安装 ID | 大小 | 说明 |
| --- | ---: | --- |
| **Maya-XS** · `hy4-flash-maya-xs` | 108.2 GB (44.8 + 表) | 约 56-64 GB 内存 + 显存 (8 GB 及以上显卡) |
| **Maya-S** · `hy4-flash-maya-s` | 116.4 GB (53.0 + 表) | 约 68-80 GB 内存 + 显存 (12 GB 及以上显卡) |
| **Maya-M** · `hy4-flash-maya-m` | 131.8 GB (68.4 + 表) | 约 80-96 GB 内存 + 显存 (12 GB 及以上显卡) |
| **Maya-L** · `hy4-flash-maya-l` | 152.9 GB (89.5 + 表) | 约 104-128 GB 内存 + 显存 (12 GB 及以上显卡) |

安装程序还提供腾讯自己的 Q4_K_M (AngelSlim GGUF)，可在 Linux 上的 NVIDIA RTX 30 / A100+ 上配合 MTP 草稿运行 (`./maya.sh --setup --model hy4-flash-q4_k_m`，[设置](docs/SETTINGS.md#hy4-flash))。

</details>

<details><summary><b>Qwen-3.8-Flash-Next</b> · 180 B · 80 GB 起 · 最高 256K · 图片</summary>

支持 NVIDIA 和 AMD。[设置](docs/SETTINGS.md#qwen-38-flash-next-cyber-frost)

| 量化与安装 ID | 大小 | 推荐内存 + 显存 |
| --- | ---: | ---: |
| **CYBER-FROST Q5_K_M** (推荐微调版) · `cyber-frost` | 113 GB | 96 GB |
| Unsloth `UD-IQ2_XS` (基础模型) · `qwen-ud-iq2_xs` | 80 GB | 64 GB |

</details>

<details><summary><b>Ling-3.2-air</b> · 128 B · 36.9 GB 起 · 最高 256K · 图片</summary>

[inclusionAI/Ling-3.2-air](https://huggingface.co/inclusionAI/Ling-3.2-air) · 每层 512 个专家 (激活 8 个) · 思考开/关、工具调用、MTP 草稿 · 支持 NVIDIA (V100 / RTX 20+，Linux/Windows)、Linux 上的 AMD RDNA 2/3/3.5/4 或 Ryzen AI Max ([docs/LING.md](docs/LING.md))。

| 量化与安装 ID | 大小 | 说明 |
| --- | ---: | --- |
| **[Maya-S](https://huggingface.co/peasantsmith/Ling-3.2-air-Maya-GGUF)** · `ling-3.2-air-maya-s` | 36.9 GB | 256K 下建议 48 GB 内存 + 显存 (额外专家在 CPU 上运行) |
| **Maya-M** · `ling-3.2-air-maya-m` | 46.0 GB | 256K 下建议 56 GB 内存 + 显存 |
| **Maya-L** · `ling-3.2-air-maya-l` | 59.2 GB | 256K 下建议 68 GB 内存 + 显存；最接近原版 |

</details>

<details><summary><b>Mistral 5 Nano</b> · 95 B · 28.4 GB 起 · 最高 1M · 图片</summary>

[mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · 激活 7 B · 内置 MTP 草稿、按需加载图片、可选拒绝消融 · 支持 NVIDIA、AMD 和 Intel Arc (Windows 和 Linux)。

| 量化与安装 ID | 大小 | 说明 |
| --- | ---: | --- |
| **[Maya-L](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF)** (无损，放得下时推荐) · `nemochonk-maya-l` | 60.0 GB (+ 3.3 GB 视觉) | 原版权重：2-3 块 32 GB GPU、96-192 GB Halo、24 GB Radeon + 内存，或 Intel Arc (12 GB + 内存/SSD) |
| **[Maya-M](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF)** (IQ3_S) · `nemochonk-maya-m` | 45.9 GB (+ 3.3 GB 视觉) | 约 56-64 GB 内存 + 显存、两块 24-32 GB GPU 或 64-96 GB APU (相对 Maya-L 的 KL 0.0197) |
| **[Maya-S](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF)** (IQ2_M) · `nemochonk-maya-s` | 38.6 GB (+ 3.3 GB 视觉) | 约 48-56 GB 内存 + 显存 (相对 Maya-L 的 KL 0.0444) |
| **[Maya-XS](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF)** (IQ2_XXS，8 GB 显卡档) · `nemochonk-maya-xs` | 28.4 GB (+ 3.3 GB 视觉) | 建议约 40 GB 内存 + 显存 (8 GB 显卡 + 32 GB 内存；可用内存 >= 20 GB 时 8 GB + 24 GB 也可运行；相对 Maya-L 的 KL 0.1172) |

</details>

<details><summary><b>Qwen4-35B-A3B</b> · 35 B · 21.3 GB 起 · 最高 1M · 图片</summary>

[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) · 激活 3 B · 支持 NVIDIA、AMD (Linux)、Intel Arc (预览，仅文本) 和 CPU · MTP 与 n-gram 草稿 · 多 GPU 层拆分。

| 量化与安装 ID | 大小 | 说明 |
| --- | ---: | --- |
| **[FITQ 4.0 bpw](https://huggingface.co/peasantsmith/Qwen4-35B-A3B-FITQ)** (推荐) · `qwen4-fitq-4.0bpw` | 30.2 GB (含 10.6 GB 表) | 含草稿模型的单文件；将表放在主机内存时可装入 24 GB GPU ([docs/qwen4moe/FITQ.md](docs/qwen4moe/FITQ.md)) |
| [Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · 例如 `qwen4-ud-q4_k_xl` | 21.3 GB 到 62.3 GB | 从 `UD-IQ1_S` 到 `UD-Q8_K_XL` 共 22 个选项 (`UD-Q4_K_XL` 为 36.2 GB) |
| [ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · 例如 `qwen4-gsq-rco-iq2_s` | 35.2-38.4 GB (含 21.8 GB 表) | `GSQ-RCO-IQ2_S`、`Q2_K_XL`、`IQ3_XXS`、`IQ3_S`，搭配 Maya 的 Q8_0 n-gram 表 |

</details>

<details><summary><b>Inkling 2 Mini</b> · 26 B · 17.6 GB · 最高 1M · 图片</summary>

[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · 支持 NVIDIA (V100 / RTX 20+，8 GB+，最多 8 块 GPU)、Linux 上的 AMD Radeon (12 GB+) 和 Halo，以及 Intel Arc (预览，仅文本) ([docs/INKLING2.md](docs/INKLING2.md))。

| 量化与安装 ID | 大小 | 说明 |
| --- | ---: | --- |
| **[Maya-L](https://huggingface.co/peasantsmith/Inkling-2-Mini-Maya-GGUF)** (推荐) · `inkling-2-mini-maya-l` | 17.6 GB | 8 GB 及以上显卡 (额外专家留在内存)；视上下文而定，24 GB 起可全部放入显存 |
| Unsloth `UD-Q4_K_XL` · `inkling-2-mini-ud-q4_k_xl` | 17.6 GB | v1.1.82 之前的既有安装会继续保留；可按名称选择 |

</details>

## 质量

由各模型公开发布的权重与原版对比测量 (更多内容见各 [Hugging Face](https://huggingface.co/peasantsmith) 模型卡)：

- **DeepSeek V4.1 (1017) · Maya-S：** 与原版选择相同下一个 token 的概率为 92.6%。
- **MiniMax M3.1 · Maya-S：** 相同下一个 token 概率为 87.6% (各类别平均值)。
- **GLM-5.3-Flash · Maya 量化：** 保留了 FP8 零样本准确率的 97.7-99.2%；相同下一个 token 概率为 83-90% (Maya-L：99.2%，90%) - [MAYA-S](bench/results/MAYA-S.md)、[MAYA-S24](bench/results/MAYA-S24.md)、[MAYA-M](bench/results/MAYA-M.md)、[MAYA-L](bench/results/MAYA-L.md)。
- **Hy4-Flash · Maya 量化：** 相同下一个 token 概率为 88.5% (Maya-XS) 到 96.6% (Maya-L)；KL 散度从 0.16 降至 0.012 - [模型卡](https://huggingface.co/peasantsmith/Hy4-Flash-Maya-GGUF)。
- **Ling-3.2-air · Maya 量化：** 相同下一个 token 概率为 88.1% (Maya-S)、91.1% (Maya-M) 和 93.8% (Maya-L)。
- **Mistral 5 Nano · Maya 量化：** Maya-L 保留原版权重；相对 Maya-L 的 KL 散度为 0.0197 (Maya-M)、0.0444 (Maya-S) 和 0.1172 (Maya-XS) - [模型卡](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF)。

## 有多快？

以下是用户和维护者在自己机器上测得的速度。标准基准测试三次 256-token 回答，并分别在 2K 和 8K 下测试提示读取速度。除非另有说明，表格显示 8K 结果。实际速度会随上下文长度、草稿、并发和本地改动而变化。

要分享结果，请先运行 `./maya.sh --bench`，再运行 `./maya.sh --report`。在将报告附到 [GitHub issue](https://github.com/mw00/project-maya/issues) 前请先检查其中内容。

[按 GPU、模型和量化筛选速度结果](https://mayaengine.dev/benchmarks/)。

<details><summary><b>DeepSeek-V4.1-Flash 速度基准</b></summary>

| 机器 | 模型 | 解码 (写出回答) | 预填充 (读取提示) | 版本 | 提交者 |
| --- | --- | ---: | ---: | --- | --- |
| **8x RTX 5090 32 GB**, Xeon Gold 6530, 1 TB RAM | Maya-S, 512K context, `--parallel 4` | **184.2 tokens/s** | 2510 tokens/s | v1.1.34 | @etevrfed34-commits (#585) |
| **10x RTX 3090 24 GB** (tensor parallel 2, PCIe 4.0 x4 each, 200 W), Xeon (24 threads), 64 GB RAM | EXL3 2.9 bpw, 1M context | **97.0 tokens/s** | 2390 tokens/s (128K) | v1.1.28 | @DoktorMincs (#494) |
| **2x RTX 3090 24 GB + 1x RTX PRO 5000 Blackwell 48 GB**, EPYC 7302P, 224 GB DDR4-2666, Arch Linux | Maya-XS, 1M context, DSpark | **91.3 tokens/s** | 1344 tokens/s (716 at 2K) | v1.1.93 | @apriori (#1552) |
| **4x RTX 4090 24 GB** (350 W each), EPYC 7702, 252 GB RAM | Maya-S, 256K context, DSpark | 89.8 tokens/s | 1101 tokens/s (523 at 2K) | v1.1.74 | @morlz (#1096) |
| **RTX 6000D 85 GB** (PCIe 5.0 x16), Threadripper PRO 9965WX, 251 GB RAM | EXL3 2.9 bpw, 512K context | **89.3 tokens/s** | 1687 tokens/s (2836 at 33K) | v1.1.25 | @Ross-Yang-94 (#423) |
| **1x RTX 4090 48 GB** (PCIe 4.0 x16), EPYC 9B14, 283 GB RAM | Maya-S, 256K context | 87.9 tokens/s | 1414 tokens/s (450 at 2K) | v1.1.65 | @wangminle (#1021) |
| **2x A100-SXM4 80 GB**, Xeon Platinum 8360Y, 1 TB RAM | Maya-S, 1M context | **87.4 tokens/s** | 2084 tokens/s | v1.1.34 | @SunYong0821 (#445, #594) |
| **5x RTX 4090 24 GB** (300 W each), EPYC 7763, 504 GB RAM | Maya-S, 256K context, DSpark | 84.1 tokens/s | 1013 tokens/s (446 at 2K) | v1.1.74 | @morlz (#1096) |
| **2x RX 7900 XTX 24 GB** (tensor parallel 2, PCIe 4.0 x4 each) + **Radeon 8060S** helper (Ryzen AI Max+ 395, 128 GB), the model on a USB4 NVMe | Maya-XS (v2), 512K context, `DS4_INDEX_TC=1` | **82.5 tokens/s** | 1587 tokens/s (130K; 663 at 8K) | v1.1.50 + #801 | @pepuscz (#797) |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 253 GB RAM, Windows 11 | Maya-S, 256K context | 72.3 tokens/s | 1757 tokens/s | v1.1.43 | @Andrey0710 (#737) |
| **2x RTX PRO 5000 Blackwell 72 GB**, Ryzen 9 9950X3D, 249 GB DDR5 | Maya-S, 512K context | 68-71 tokens/s (prose), up to 162 (code), tuned | ~3700 tokens/s (42K) | v1.1.28 | @realsquall1980-art (#424) |
| **4x RTX 4090 24 GB** (PCIe 4.0 x16), 2x Xeon Platinum 8380, 251 GB RAM, SATA SSD | Maya-S, 256K context | **67.5 tokens/s** | 1087 tokens/s (400 at 2K) | v1.1.51 | @oscarlius |
| **1x A100-SXM4 80 GB**, Xeon Platinum 8360Y, 1 TB RAM | Maya-S, 1M context | 60.2 tokens/s | 241 tokens/s | v1.1.34 | @SunYong0821 (#594) |
| **3x Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-XS of 1214, 256K context, DSpark | 58.3 tokens/s | 842 tokens/s (475 at 2K) | v1.2.17 | maintainer |
| **2x NVIDIA CMP 170HX 64 GB**, EPYC 7R13, 512 GB RAM | Maya-S, 1M context | 57.4 tokens/s | 360 tokens/s (117 at 2K) | v1.1.58 | @uris-code1 (#961) |
| **4x AMD Instinct MI100 32 GB** (gfx908, PCIe 4.0 x16 each), EPYC 7402, 252 GB RAM | Maya-XS, 32K context | 51.8 tokens/s | 172 tokens/s | v1.1.22 | @nsaxploit (#396) |
| **4x RTX 3090 24 GB** (PCIe 3.0, SM clocks capped at 1500 MHz), Threadripper 1950X, 126 GB RAM | Maya-S, 256K context | 50-53 tokens/s (code), 40-43 (prose) | 947 tokens/s (10K), 1954 (90K) | v1.1.26 | @mgabor3141 (#448) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201, PCIe x16), EPYC 74F3, 512 GB DDR4 ECC, Linux, ROCm 7.2.1 | Maya-S, 512K context, FP4 KV, DSpark, `--parallel 4 --tp 2`, DMA + DSpark VRAM cap | 49.1 tokens/s (57.4 across 4 streams) | 845 tokens/s (6.7K) | v1.2.13 | @eiknarf88 (#1708) |
| **2x NVIDIA A40 48 GB** (PCIe 4.0 x16), 2x Xeon Gold 6330, 256 GB RAM, Windows Server 2022 | Maya-S, 256K context | 48.9 tokens/s (tuned) | ~660 tokens/s (3K) | v1.1.28 | @yjyz1011 (#508) |
| **2x RX 7900 XTX 24 GB** (tensor parallel 2, PCIe 4.0 x4 each) + **Radeon 8060S** helper (Ryzen AI Max+ 395, 128 GB), the model on a USB4 NVMe | turboderp EXL3 2.25 bpw, 1M context, DSpark | 48.6 tokens/s | 650 tokens/s (8K) | v1.1.56 | @pepuscz (#905) |
| **2x RTX PRO 6000 Blackwell 96 GB** (tensor parallel 2, PCIe 5.0), Core Ultra 7 270K Plus, 188 GB DDR5 | UD-Q8_K_XL, 1M context, DSpark | 48.3 tokens/s | 1245 tokens/s (3360 at 48K) | v1.1.51 | @markrussi (#819) |
| **RTX 5090 32 GB** (600 W, PCIe 5.0 x16) + **2x RTX 3090 24 GB** (about 297 W each, flat 787 mV curve), Threadripper PRO 9965WX (overclocked, 5.4 GHz on all cores), 255 GB DDR5-6400, Windows 11 | UD-Q3_K_XL, 384K context, DSpark | 47.2 tokens/s | 566 tokens/s (8K) | v1.1.76 | @kyle-see (#1242) |
| **RTX 4090 24 GB** (PCIe 4.0 x8), Ryzen 9 9950X3D, 192 GB DDR5 | Maya-XS, 64K context | 44.1 tokens/s | 539 tokens/s | v1.1.27 | @naeq (#503) |
| **4x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon E5-2630 v4, 504 GB RAM | Maya-S / UD-Q4_K_XL / UD-Q8_K_XL, 64K context | 44.0 / 28.6 / 29.7 tokens/s | 592 / 236 / 233 tokens/s | v1.1.49 | @HansStrupat (#785) |
| **2x RTX 4090 D 48 GB** (300 W each, PCIe 4.0 x16), EPYC 7452, 512 GB RAM | EXL3 2.9 bpw, 256K context, DSpark | 43.7 tokens/s | 1236 tokens/s (669 at 2K) | v1.1.76 | @handmade0octopus (#1006) |
| **RX 7900 XTX 24 GB** (PCIe 4.0 x4) + **Radeon 8060S** helper (Ryzen AI Max+ 395, 128 GB), the model on a USB4 NVMe | turboderp EXL3 2.25 bpw, 1M context, DSpark | 43.3 tokens/s | 371 tokens/s (8K) | v1.1.56 | @pepuscz (#908) |
| **1x L40S 48 GB** (vGPU), Xeon Platinum 8580 (a VM, 32 vCPUs), 504 GB RAM | UD-Q8_K_XL, 256K context | 43.2 tokens/s | 1862 tokens/s (174K) | v1.1.32 | @talisp (#577) |
| **AMD Radeon 8065S** (Ryzen AI Max+ PRO 495, 192 GB, 160 GB of it for the GPU), Windows 11 | orcarouter abliterated Mix-128G, 256K context, DSpark | 43.2 tokens/s | 453 tokens/s | v1.1.37 | @tobitege (#663) |
| **2x RX 7900 XTX 24 GB** (tensor parallel 2, PCIe 4.0 x4 each) + **Radeon 8060S** helper (Ryzen AI Max+ 395, 128 GB), the model on a USB4 NVMe | Maya-S, 512K context, `DS4_INDEX_TC=1` | 41.7 tokens/s (49.4 after a 130K-token prompt, cached) | 1378 tokens/s (130K; 478 at 8K) | v1.1.48 + #801 | @pepuscz (#797) |
| **4x RTX 3090 24 GB** (PCIe 4.0 x16), Threadripper PRO 3975WX, 502 GB RAM | UD-Q8_K_XL, 256K context | 37.1 tokens/s | 596 tokens/s | v1.1.50 | @bandito1 (#766) |
| **4x RX 7900 XT 20 GB** (gfx1100, `--tp 4`, tuned), 2x Xeon E5-2699C v4 (a Dell T7910), 1 TB DDR4-2400 | UD-Q4_K_XL | 35.0 tokens/s | - | v1.1.32 | @Cass67 (#566) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201, PCIe 3.0 x16 each), Xeon E5-2690 v4, 126 GB RAM | Maya-XS, 256K context | 34.0 tokens/s | 444 tokens/s | v1.1.55 | @imaginitivename (#890) |
| **2x RTX 3090 24 GB** (PCIe 4.0 x8, 270 W), Core Ultra 7 265K, 192 GB DDR5 | Maya-S, 1M context, tuned | 33.3 tokens/s | 467 tokens/s | v1.1.35 | @Jellepepe (#614) |
| **2x Tesla V100 16 GB** (PCIe 3.0 x16), 2x Xeon E5-2696 v4, 128 GB DDR3-1866 | Maya-XS (v2), 256K context, DSpark | 32.0 tokens/s | 420 tokens/s | v1.1.51 | @c200762620-max (#815) |
| **RTX 5070 12 GB** (PCIe 4.0 x16), EPYC 7302 (4-channel DDR4-2666), 126 GB RAM, Ubuntu 24.04 | Maya-XS of 1214, 128K context, DSpark | 32.0 tokens/s | 1094 tokens/s (459 at 2K) | v1.2.21 | @hugou74130 (#1812) |
| **Tesla V100 32 GB** (PCIe 3.0 x16, power-capped at 150 W), Xeon E5-2680 v4, 128 GB DDR4-2400 | Maya-XS (v2) | 24.5 tokens/s | 510 tokens/s after `--calibrate` (355 before) | v1.1.61 | @wairentiun (#978) |
| **Radeon AI PRO R9700 32 GB** (gfx1201, in a Proxmox VM), Ryzen 9 7900 (20 vCPU), 126 GB RAM | Maya-XS (v2), 256K context | 23.9 tokens/s | 686 tokens/s (255 at 2K) | v1.1.65 | @paq85 (#1010) |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon E5-2696 v3, 128 GB DDR3L, Windows 10 | Maya-S, 64K context | 23-26 tokens/s (long answers) | 377 tokens/s | v1.1.26 | @noahark (#450) |
| **2x RTX 2080 Ti 22 GB** (modded, PCIe 3.0 x16, power-capped at 250 W), 2x Xeon E5-2696 v4, 94 GB RAM | Maya-XS, 128K context | 23.1 tokens/s | 317 tokens/s | v1.1.36 | @NorwinYu (#659) |
| **2x RTX 4090 24 GB** (PCIe 3.0 + 4.0 x16), 2x Xeon Silver 4309Y, 188 GB RAM | Maya-XS, 64K context | 21.5 tokens/s | 573 tokens/s | v1.1.22 | @fuad00 (#393) |
| **RTX 4000 Ada 20 GB**, Xeon w7-3455, 255 GB DDR5, Windows 11 | Maya-XS, 256K context | 21.1 tokens/s | 518 tokens/s (20K) | v1.1.29 | @pietroMastro92 (#534) |
| **2x Tesla V100 32 GB** (PCIe 3.0 x8 each), Ryzen 9 5900XT, 128 GB DDR4-3200 | Maya-S, 64K context | 20.8 tokens/s | 344 tokens/s | v1.1.34 | @pirosap (#586) |
| **RX 7900 XTX 24 GB** (gfx1100, PCIe 4.0 x16), Core i7-14700KF, 63 GB RAM, ROCm 10.2 | Maya-XS, 64K context, DSpark | 18.4 tokens/s | 395 tokens/s (146 at 2K) | v1.1.46 | @Cayaf89 ([#757](https://github.com/mw00/project-maya/issues/757)) |
| **2x RTX 5060 Ti 16 GB** (PCIe 4.0 x8 each, 180 W), Threadripper 3970X, 126 GB RAM, Ubuntu Linux | turboderp EXL3 2.25 bpw, 262K context, DSpark | 18.2 tokens/s | 344 tokens/s (122 at 2K) | v1.2.10 | @dWacing (#1676) |

</details>

<details><summary><b>MiniMax-M3.1-Flash 速度基准</b></summary>

| 机器 | 模型 | 解码 (写出回答) | 预填充 (读取提示) | 版本 | 提交者 |
| --- | --- | ---: | ---: | --- | --- |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 253 GB RAM, Windows 11 | Maya-XS, 256K context, DSpark, refusal ablation on | **78.4 tokens/s** | 1186 tokens/s (1332 at 2K) | v1.1.64 | @Andrey0710 (#1005) |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 253 GB RAM, Windows 11 | Maya-S, 256K context, DSpark | **48.6 tokens/s** | 757 tokens/s | v1.1.43 | @Andrey0710 (#738) |
| **RTX 3090 24 GB + 8x RTX 5060 Ti 16 GB** (PCIe 3.0 x8 each), 183 GB RAM | EXL3 3.5 bpw, tensor parallel 4 + DSpark, 8K context | 38.2 tokens/s (code), 32.4 (prose) | - | v1.1.27 + #477 | @needmorevram (#477) |
| **1x L40S 48 GB** (vGPU), Xeon Platinum 8580 (a VM, 32 vCPUs), 504 GB RAM | Maya-S / EXL3 3.55 bpw, 256K context | 23.4 / 16.7 tokens/s | 332 / 273 tokens/s (158K) | v1.1.32 | @talisp (#577) |
| **2x RTX 3090 24 GB** (power-capped at 230 W), EPYC 7543 (a VM, 32 vCPUs), 224 GB RAM | Maya-S, 200K context, DSpark | 22.0 tokens/s (code), 18.4 (prose) | 163 tokens/s (10K) | v1.1.30 | @noonghunna (#549) |
| **AMD Radeon 8065S** (Ryzen AI Max+ PRO 495, 192 GB, 160 GB of it for the GPU), Windows 11 | Maya-S, 128K context, DSpark | 21.0 tokens/s | 139 tokens/s | v1.1.37 | @tobitege (#663) |
| **2x Tesla V100 16 GB** (PCIe 3.0 x16), 2x Xeon E5-2696 v4, 128 GB DDR3-1866 | Maya-XS, 256K context, DSpark | 14.5 tokens/s | 254 tokens/s | v1.1.51 | @c200762620-max (#816) |

</details>

<details><summary><b>GLM-5.3-Flash 速度基准</b></summary>

| 机器 | 模型 | 解码 (写出回答) | 预填充 (读取提示) | 版本 | 提交者 |
| --- | --- | ---: | ---: | --- | --- |
| **2x RTX 5090 32 GB + RTX 4090 48 GB** (PCIe 5.0 x8, 5.0 x8, 4.0 x4), Core i7-13700K, 188 GB RAM | Maya-S / Maya-M-Derisked (DFlash2), 32K context | **148.6 / 123.4 tokens/s** | 2605 / 2341 tokens/s | v1.1.26 | @prismaillya17 (#498) |
| **2x H100 80 GB** (PCIe 5.0), Xeon Platinum 8488C, 504 GB RAM | Maya-L / Maya-M-Derisked, 1M context | **122.4 / 123.7 tokens/s** | 2099 / 1986 tokens/s | v1.1.11 | @Molyleaf (#258, #259) |
| **4x RTX 4090 24 GB** (PCIe 4.0 x16), Xeon w7-3445, 62 GB RAM | Maya-S24 | **118 tokens/s** | 4129 tokens/s | v1.0.31 | @0xPreDa (#89) |
| **8x RTX 3090 24 GB** (PCIe 4.0, six x16 and two x8), EPYC 7402P, 126 GB RAM | EXL3-4.05bpw (DFlash2), 1M context | **117.4 tokens/s** | 1470 tokens/s | v1.1.15 | @MarkMakers (#414) |
| **4x RTX 3090 24 GB** | Maya-S24 / Maya-M (DFlash2), 256K context | **100.8 / 86.5 tokens/s** | 979 / 907 tokens/s | v1.1.19 | @Whamp (#349) |
| **2x A100 80 GB** (PCIe 4.0 x16), EPYC 7742 (a VM, 25 threads), 161 GB RAM | Maya-M, 128K context | **91.9 tokens/s** | - | v1.1.19 | @driona-will-fluff (#326) |
| **RTX PRO 6000 Blackwell 96 GB**, Ryzen 7 9800X3D, 61 GB RAM | Maya-M, 256K context | **81.0 tokens/s** | 3102 tokens/s | v1.1.7 | @yundddd (#172) |
| **4x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon E5-2630 v4, 126-504 GB RAM, SATA SSD | Maya-S / Maya-M / Maya-L, 32K context | **69.7 / 67.2 / 43.3 tokens/s** | 730 / 713 / 627 tokens/s | v1.1.36 | @HansStrupat (#327, #340, #653) |
| **6x Tesla V100-SXM2 16 GB** (IBM AC922: 2x POWER9, 183 GB RAM, PCIe 3.0 x2 each), RHEL 8 | Maya-S24, 1M context | 69.6 tokens/s | 692 tokens/s (464 at 2K) | v1.1.46 + #753 | @jefflaichunyin (#754) |
| **4x Tesla V100-SXM2 32 GB** (NVLink 2.0) | Maya-S, 32K context | 68.4 tokens/s | 549 tokens/s | v1.1.18 | @jeremiahlangner (#333) |
| **4x Tesla V100-SXM2 16 GB**, Xeon E5-2643 v4, 63 GB RAM | Maya-XS, 128K context | 64.0 tokens/s (after `--calibrate`) | 596 tokens/s | v1.1.63 | @atollerus-tm (#997) |
| **1x H100 80 GB** (PCIe 5.0 x16), Xeon Platinum 8488C, 504 GB RAM | Maya-M-Derisked, 1M context | 61.4 tokens/s | 2014 tokens/s | v1.1.15 | @Molyleaf (#260) |
| **2x NVIDIA CMP 170HX 64 GB** (PCIe Gen2 x4 each), 2x Xeon E5-2690 v4, 91 GB RAM | Maya-M, every expert in VRAM | 61.3 tokens/s | 514 tokens/s | v1.0.6 | @ZackO2o (#22) |
| **2x RTX A6000 48 GB** (PCIe 4.0 x8), Core i9-13900K, 128 GB RAM, SATA SSD | Maya-S / Maya-M / Maya-L, 131K-token prompts | 60.7 / 50.9 / 32.1 tokens/s | 1726 / 1629 / 1298 tokens/s (131K) | v1.1.20 | @everson (#371) |
| **4x RTX 4090 24 GB** (PCIe 4.0 x16), Xeon Platinum 8380, 251 GB RAM, SATA SSD | Maya-L, 1M context | **60.6 tokens/s** | 1458 tokens/s (654 at 2K) | v1.1.57 | @oscarlius (#938) |
| **4x AMD Instinct MI100 32 GB** (gfx908, PCIe 4.0 x16 each), EPYC 7402, 252 GB RAM | Maya-S24, 256K context | 58.5 tokens/s | 493 tokens/s (455 at 2K) | v1.1.12 | @nsaxploit (#229) |
| **2x RX 7900 XTX 24 GB** (PCIe 4.0 x4 each) + **Radeon 8060S** helper (Ryzen AI Max+ 395, 128 GB) | Maya-M, up to 512K context | 56.0 tokens/s (50.1 after a 456K-token prompt) | 907 tokens/s (114K) | v1.1.25 + #454-#457 | @pepuscz (#458) |
| **2x RTX 5880 Ada 45 GB** (PCIe 4.0 x16), Xeon Gold 5420+, 393 GB RAM | Maya-L, 256K context | 54.5 tokens/s | 1401 tokens/s | v1.1.4 | @vjsyong (#149) |
| **2x NVIDIA CMP 170HX 40 GB** (PCIe Gen2 x16 each), Xeon w3-2423, 128 GB DDR5 | Maya-S, 128K context | 54.3 tokens/s | 831 tokens/s | v1.1.15 | @nvsofts (#263) |
| **2x RTX 3090 24 GB** (PCIe 4.0 x16, NVLink, power-capped at 252 W), Threadripper PRO 3975WX, 512 GB RAM | Maya-M / Maya-L, 128K context | 54.1 / 40.3 tokens/s | 936 / 850 tokens/s | v1.1.23 | @ksim63-gif (#404) |
| **2x RTX 3090 24 GB** (PCIe 4.0 x16, power-capped at 225 W), Threadripper 3970X, 128 GB RAM | Maya-S24 | 53.0 tokens/s | 885 tokens/s | v1.1.2 | @briepala (#135) |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon E5-2696 v3, 128 GB DDR3L, Windows 10 | Maya-S, 128K context | 52.9 tokens/s | 616 tokens/s | v1.1.20 | @noahark (#346) |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 253 GB RAM, Windows 11 | Maya-L, 512K context | 48.8 tokens/s | 3810 tokens/s | v1.1.43 | @Andrey0710 (#730) |
| **4x Tesla V100 32 GB** (PCIe 3.0 x16), 24 CPU cores, a 100 GiB RAM limit | Maya-L, 32K context | 48.3 tokens/s (after `--calibrate`) | 499 tokens/s | v1.1.3 | @areslp ([#130](https://github.com/mw00/project-maya/issues/130)) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201), Core i5-13500, 96 GB DDR5 | Maya-S, 128K context | 45.2 tokens/s | 848 tokens/s | v1.1.57 | @rim-jaynor (#942) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201, PCIe 4.0 x16 each, 240 W), EPYC 7313, 256 GB RAM | Maya-M-Derisked, 256K context | 44.4 tokens/s | 703 tokens/s | v1.1.28 | @knoodrake (#509) |
| **4x RTX 3090 24 GB** (PCIe 4.0 x8 behind one switch), Xeon Platinum 8260M, 376 GB RAM | Maya-L, 1M context | 44.2 tokens/s (tuned) | 698 tokens/s | v1.1.17 | @foureight84 (#302) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201, PCIe 4.0 x8 each), Ryzen 5 3600, 64 GB RAM | Maya-S24 / Maya-M-Derisked, 256K context | 44.1 / 24.9 tokens/s | 704 / 617 tokens/s | v1.1.20 | @gegnep (#395) |
| **2x RTX 3090 24 GB** (PCIe 4.0 x16, power-capped at 250 W), EPYC 7452, 256 GB RAM | Maya-M / Maya-L, 128K context | 44.0 / 30.2 tokens/s | 860 / 801 tokens/s | v1.1.4 | @orochifj (#165) |
| **8x AMD Instinct MI50 32 GB** (gfx906, PCIe), EPYC 7K62, 112 GB RAM | Maya-L, 128K context | 43.3 tokens/s | 288 tokens/s | v1.1.52 | @abluesheep (#830) |
| **2x RTX 3090 24 GB** (PCIe 4.0 x8 each), Ryzen 7 5800X3D, 126 GB RAM, NVMe | Maya-S24, 256K context | 42.9 tokens/s | 879 tokens/s (411 at 2K) | v1.1.25 | @drrck82 (#169) |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 253 GB RAM, Windows 11 | Maya-L, a coding-agent session grown from 265K to 482K tokens | 42.4 tokens/s (median of 51 answers) | - | v1.1.53 | @Andrey0710 (#873) |
| **2x RTX 4090 24 GB** (PCIe 3.0 + 4.0 x16), 2x Xeon Silver 4309Y, 188 GB RAM | Maya-S24 | 40.5 tokens/s | 1271 tokens/s | v1.1.0 | @fuad00 (#122) |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 4.0 x16), Ryzen 5 5600, 92 GB DDR4 | Maya-L, 1M context | 39.6 tokens/s | 2708 tokens/s (3246 warm) | v1.1.28 | @QueTensors (#532) |
| **4x Tesla T10 15 GB** (PCIe 3.0 x16), Xeon E5-2680 v4, 63 GB RAM | Maya-S24, 100K context | 38.4 tokens/s | 393 tokens/s | v1.1.16 | @zeallag (#291) |
| **RTX 5090 32 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 96 GB DDR5, Windows 11 | Maya-XS, 64K context, tuned | 36.8 tokens/s | 2884 tokens/s (1608 at 2K) | v1.1.74 | @ahostbr (#1177) |
| **2x Tesla V100 32 GB** (PCIe 3.0 x16 each, power-capped at 150 W), EPYC 7V12, 256 GB DDR4-3200 | Maya-L, 128K context | 34.9 tokens/s (after `--calibrate`) | 589 tokens/s | v1.1.52 | @scranst (#939) |
| **2x Tesla V100 32 GB** (PCIe 3.0 x8 each), Ryzen 9 7945HX3D, 96 GB RAM | Maya-M / Maya-L | 33.8 / 13.3 tokens/s | 490 / 372 tokens/s | v1.1.11 | @nkhaooat (#208) |
| **RTX 3090 24 GB + RTX 3060 12 GB** (PCIe 4.0 x16), EPYC 7702P (8-channel DDR4), 141 GB RAM (a VM) | Maya-M, 128K context | 33.7 tokens/s | 682 tokens/s | v1.1.4 | @erikash (#157) |
| **2x RX 9070 16 GB** (gfx1201, PCIe x8 each), Ryzen 9 9950X, 89 GB RAM | Maya-S24, 128K context, tuned | 33.0 tokens/s | 562 tokens/s | v1.1.56 | @bob-u (#934) |
| **AMD Radeon 8065S** (Ryzen AI Max+ PRO 495, 192 GB, 160 GB of it for the GPU), Windows 11 | Maya-S, 32K context | 31.5 tokens/s | 342 tokens/s | v1.1.37 | @tobitege (#663) |
| **RTX 5090 32 GB**, Ryzen 9 7950X, 96 GB DDR5 | Maya-M | 30+ tokens/s | ~2000 tokens/s | before v1.0.30 | @siganos (#43) |
| **2x RTX 3090 24 GB** (PCIe 4.0 x16, NVLink), Threadripper PRO 3955WX, 247 GB RAM | EXL3-3.05bpw, 128K context | 29.2 tokens/s | - | v1.1.9 | @catonooka (#187) |
| **2x Tesla P40 24 GB** (Pascal, PCIe 3.0 x16), EPYC 7302P (a VM), 184 GB RAM | Maya-S24 / Maya-L | 28.0 / 16.9 tokens/s | 202 / 194 tokens/s | v1.1.11 + #214 | @Jw88888 (#212) |
| **RX 7900 XTX 24 GB + Radeon 8060S** helper (Ryzen AI Max+ 395, 128 GB) | Maya-S24, 114K-token prompts | 27.5 tokens/s | 836 tokens/s (114K) | v1.1.17 | @pepuscz (#311) |
| **1x RTX 3090 24 GB** (PCIe 4.0 x16), EPYC 7702P (8-channel DDR4), 141 GB RAM (a VM) | Maya-M, 128K context | 27.0 tokens/s | 1069 tokens/s | v1.1.4 | @erikash (#157) |
| **RTX 4080 SUPER 32 GB** (a 32 GB modded card), Threadripper 3970X, 157 GB RAM, SATA SSD | Maya-S24, 262K context | 26.7 tokens/s | 1552 tokens/s | v1.1.11 | @Micro-ATP (#200) |
| **3x Tesla V100 16 GB** (PCIe 3.0 x16), 2x Xeon E5-2690 v4, 62 GB RAM | Maya-S, 128K context | 26.6 tokens/s | 497 tokens/s | v1.1.11 | @saatvik-viniak (#211) |
| **4x RTX 3080 20 GB**, 64 GB DDR4 | Maya-M, 512K context | 26.3 tokens/s (a day of use) | - | v1.0.33 | @CoolJohn-lab (#104) |
| **1x RTX 3090 24 GB** (power-capped at 225 W), Threadripper 3970X, 128 GB RAM | Maya-S24 | 26.0 tokens/s | 913 tokens/s | v1.1.2 | @briepala (#135) |
| **1x L40S 48 GB** (vGPU), Xeon Platinum 8580 (a VM, 32 vCPUs), 504 GB RAM | UD-Q4_K_XL / UD-Q5_K_XL / Q8_0, 512K context | 26.0 / 22.3 / 17.8 tokens/s | 1987 / 1877 / 1750 tokens/s (185K) | v1.1.32 | @talisp (#577) |
| **RTX 4090 24 GB** (PCIe 4.0 x16), 2x Xeon Silver 4310, 251 GB RAM | Maya-S24, 32K context | 25.7 tokens/s | 1963 tokens/s | v1.1.24 | @oscarlius (#420) |
| **RTX PRO 4000 Blackwell 24 GB**, Core i9-13900K, 128 GB DDR5 | Maya-S24 | 24.7 tokens/s | 1146 tokens/s | v1.1.7 | @morrisfamily (#174) |
| **2x Tesla V100 16 GB** (PCIe 3.0 x16), 2x Xeon E5-2696 v4, 128 GB DDR3-1866 | Maya-M, 256K context | 24.6 tokens/s (normal sampling) | 1092 tokens/s (12K) | v1.1.49 | @c200762620-max (#790) |
| **RTX 5090 32 GB** (PCIe 5.0 x16), Core i9-13900K, 64 GB RAM, Windows 11 | Maya-S, 128K context | 23.0 tokens/s | 2173 tokens/s | v1.1.3 | @gianbing (#139) |
| **4x Tesla T4 16 GB**, Xeon E5-2660 v2, 220 GB RAM | Maya-S | 22.6 tokens/s | 416 tokens/s | v1.0.16 | @ksanislo (#36) |
| **2x RTX 2080 Ti 22 GB** (modded, NVLink, PCIe 3.0 x16, 250 W), Xeon E5-2686 v4, 247 GB RAM, SATA SSD | Maya-M, 1M context | 22.0 tokens/s | 533 tokens/s | v1.1.36 | @blackxwhite88 (#675) |
| **Radeon AI PRO R9700 32 GB** (gfx1201), Core i5-14400F, 128 GB RAM | Maya-S | 21.4 tokens/s | - | v1.1.12 | @potatopote-debug (#213) |
| **1x NVIDIA CMP 170HX 64 GB** (PCIe Gen2 x16), Core i7-9700K, 32 GB RAM | Maya-S24, 32K context | 20.6 tokens/s | 797 tokens/s | v1.1.8 | @Kanorin-chan (#281) |
| **2x Quadro RTX 5000 16 GB** (Turing, PCIe 3.0 x16 each, 200 W), Xeon W-2133, 94 GB RAM | Maya-S, 128K context | 18.8 tokens/s | 494 tokens/s | v1.1.39 | @arpleasa (#707) |
| **AMD Radeon 8060S** (Ryzen AI Max+ 395, 128 GB, 96 GB of it for the GPU), Windows 11 | Maya-S | 18.3 tokens/s | 320 tokens/s | v1.0.30 | @LIN-LAB-AI (#102) |
| **RTX 3090 Ti 24 GB** (PCIe 3.0 x16, a VM), EPYC 7302P, 240 GB RAM | Maya-L, 32K context | 18.2 tokens/s (tuned, #177) | 791 tokens/s | v1.1.7 | @Jw88888 (#177) |
| **3x Tesla P100 16 GB** (Pascal; PCIe 3.0 x8, 3.0 x8, 2.0 x4), Ryzen 5 2600, 64 GB RAM | Maya-S24, 64K context | 17.9 tokens/s | 105 tokens/s | v1.1.28 + #479 | @maxlawrie (#504) |
| **2x RX 6800 16 GB** (gfx1030, PCIe 3.0 x16 each), Core i9-7980XE, 256 GB DDR4-2666 | Maya-L, 1M context | 16.7 tokens/s | 195 tokens/s | v1.1.56 | @digitalhomesteader (#895) |
| **RTX 4090 24 GB**, Ryzen 7 9700X, 64 GB RAM | Maya-S24, 32K context | 16.6 tokens/s | 1320 tokens/s | before v1.1.17 | @MagikEh (#274) |
| **RTX 5070 12 GB** (PCIe 4.0 x16), EPYC 7302 (4-channel DDR4), 126 GB RAM | Maya-S24, 64K context | 16.6 tokens/s | 323 tokens/s | v1.1.45 | @hugou74130 (#755) |
| **NVIDIA DGX Spark** (GB10, 121 GB unified memory) | Maya-S, 128K context | 16.5 tokens/s | ~730 tokens/s (6K prompt) | v1.1.15 | @ericoh88 (#282) |
| **RTX 4090 24 GB**, Ryzen 9 9950X3D, 192 GB DDR5, Windows 11 | Maya-L, 128K context | 16.4 tokens/s | 1371 tokens/s | v1.0.24 | @npc97 (#63) |
| **Radeon AI PRO R9700 32 GB** (gfx1201, in a KVM VM), Ryzen 9 7900 (20 vCPU), 128 GB RAM | Maya-M, 256K context | 15.6 tokens/s | 404 tokens/s (369 at 2K) | v1.1.70 | @paq85 (#1093) |
| **RTX A4000 16 GB** (power-capped at 110 W), Core i7-14700, 64 GB DDR5-5600 | Maya-XS, 256K context, a real coding session | 15.2 tokens/s (15.6 at 32K) | 573 tokens/s (21K-token prompt) | v1.1.64 | @kai-r (#999) |
| **RTX 5090 Laptop 24 GB**, Core Ultra 9 275HX, 64 GB RAM, Windows 11 (a laptop) | Maya-S24 | 14.5 tokens/s | 994 tokens/s | v1.0.30 | @klvnblst (#67) |
| **2x RTX 4060 Ti 16 GB** (PCIe 3.0 x8 each), Core i7-10700K, 128 GB DDR4, SATA SSD | UD-IQ3_XXS, 128K context | 13.0 tokens/s | 385 tokens/s | v1.1.42 | @oisee (#723) |

</details>

<details><summary><b>Hy4-Flash 速度基准</b></summary>

| 机器 | 模型 | 解码 (写出回答) | 预填充 (读取提示) | 版本 | 提交者 |
| --- | --- | ---: | ---: | --- | --- |
| **3x Tesla V100 32 GB** (各 PCIe 3.0 x16)、2x Xeon Gold 6138、183 GB 内存 | Maya-XS / Maya-S，32K 上下文，MTP 草稿 | **88.7 / 84.2 tokens/s** | 1607 / 1566 tokens/s | v1.1.68 | 维护者 |
| **3x RX 7900 XTX 24 GB** (PCIe 3.0 x8/x16/x8)、i9-10980XE、188 GB 内存、Linux | Maya-S，32K 上下文，3 卡张量并行 | 43.9-48.2 tokens/s | 1053 tokens/s | v1.1.68 | @Antero128 (#1055) |
| **RTX 5090 32 GB** (PCIe 5.0 x16) + **RTX 4090 24 GB** (PCIe 4.0 x4 riser), Core i7-13700K, 153 GB RAM, Linux | Maya-L, 1M context, MTP drafting | 24.2 tokens/s | 376 tokens/s (212 at 2K) | v1.1.71 | @CDC6600 (#1110) |
| **RTX 4090 24 GB** (PCIe 4.0 x16), Ryzen 5 5600X, 128 GB RAM, Linux | Maya-L, 32K context | 23 tokens/s | 420 tokens/s | v1.1.71 | @lodos2005 (#1101) |
| **Tesla V100 32 GB** (PCIe 3.0 x16), Ryzen 9 7950X, 62 GB DDR5, Linux | Maya-S, 32K context, DFly2 drafting | 57.7 tokens/s | 582 tokens/s (402 at 2K) | v1.1.85 | @merbanan (#1297) |

</details>

<details><summary><b>Qwen-3.8-Flash-Next (CYBER-FROST) 速度基准</b></summary>

| 机器 | 模型 | 解码 (写出回答) | 预填充 (读取提示) | 版本 | 提交者 |
| --- | --- | ---: | ---: | --- | --- |
| **Radeon AI PRO R9700 32 GB** (gfx1201, in a KVM VM), Ryzen 9 7900 (20 vCPU), 128 GB RAM | Q5_K_M, 256K context | 31.7 tokens/s | 734 tokens/s (526 at 2K) | v1.1.70 | @paq85 (#1093) |

</details>

<details><summary><b>Ling-3.2-air 速度基准</b></summary>

| 机器 | 模型 | 解码 (写出回答) | 预填充 (读取提示) | 版本 | 提交者 |
| --- | --- | ---: | ---: | --- | --- |
| **Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-S, MTP drafting, FP16 cache | 107.8 tokens/s | 1823 tokens/s (1875 at 2K) | v1.1.82 | maintainer |
| **3x Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-S, MTP drafting, FP16 cache | 124.7 tokens/s | 3561 tokens/s (1908 at 2K) | v1.1.82 | maintainer |
| **2x Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-M, MTP drafting, FP16 cache | 125.5 tokens/s | 2834 tokens/s (1888 at 2K) | v1.1.82 | maintainer |
| **3x Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-M, MTP drafting, FP16 cache | 124.1 tokens/s | 3498 tokens/s (1893 at 2K) | v1.1.82 | maintainer |
| **3x Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-L, MTP drafting, FP16 cache | 127.8 tokens/s | 3383 tokens/s (1810 at 2K) | v1.1.82 | maintainer |

单卡时，Maya-S 的部分专家从内存运行。

</details>

<details><summary><b>Mistral 5 Nano 速度基准</b></summary>

| 机器 | 模型 | 解码 (写出回答) | 预填充 (读取提示) | 版本 | 提交者 |
| --- | --- | ---: | ---: | --- | --- |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16, TP=3), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-M, MTP | **149.3 tokens/s** (106.7 plain) | 1,390 tokens/s (1,521 at 2K) | v1.2.28 | maintainer |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16, TP=3), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-S, MTP | **148.0 tokens/s** (109.4 plain) | 1,397 tokens/s (1,505 at 2K) | v1.2.28 | maintainer |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16, TP=3), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-L, MTP | **140.3 tokens/s** (108.2 plain) | 1,347 tokens/s (1,329 at 2K) | v1.2.24 | maintainer |
| **AMD Gorgon Halo + RX 7900 XTX 24 GB** (192 GB unified + USB4 eGPU), Linux | Maya-M, MTP | **114.9 tokens/s** (79.3 plain) | 3,025 tokens/s (3,592 at 2K) | v1.2.28 | maintainer |
| **AMD Gorgon Halo + RX 7900 XTX 24 GB** (192 GB unified + USB4 eGPU), Linux | Maya-S, MTP | **106.9 tokens/s** (78.3 plain) | 2,976 tokens/s (3,511 at 2K) | v1.2.28 | maintainer |
| **2x Quadro GV100 32 GB** (PCIe 3.0 x16, TP=2), 2x Xeon Gold 6130, 376 GB RAM, Linux | Maya-L, MTP, 64K context | **105.2 tokens/s** | 661 tokens/s (608 at 2K) | v1.2.24 | @josejavierlizano-wq (#1844) |
| **AMD Gorgon Halo + RX 7900 XTX 24 GB** (192 GB unified + USB4 eGPU), Linux | Maya-L, MTP | **101.2 tokens/s** (79.5 plain) | **3,233 tokens/s** (3,672 at 2K) | v1.2.24 | maintainer |
| **RX 7900 XTX 24 GB** (gfx1100, USB4 eGPU), Ryzen AI Max+ PRO 495, 192 GB RAM, Linux | Maya-M, MTP | **96.7 tokens/s** (57.5 plain) | 2,133 tokens/s (2,266 at 2K) | v1.2.28 | maintainer |
| **2x Tesla V100 32 GB** (PCIe 3.0 x16, PP=2), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-S, MTP | **93.8 tokens/s** (71.2 plain) | 1,308 tokens/s (1,484 at 2K) | v1.2.28 | maintainer |
| **2x Tesla V100 32 GB** (PCIe 3.0 x16, PP=2), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-L, MTP | **91.2 tokens/s** (64.7 plain) | 1,398 tokens/s (1,521 at 2K) | v1.2.24 | maintainer |
| **2x Tesla V100 32 GB** (PCIe 3.0 x16, PP=2), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-M, MTP | **91.1 tokens/s** (69.6 plain) | 1,318 tokens/s (1,497 at 2K) | v1.2.28 | maintainer |
| **RX 7900 XTX 24 GB** (gfx1100, USB4 eGPU), Ryzen AI Max+ PRO 495, 192 GB RAM, Linux | Maya-S, MTP | **89.4 tokens/s** (57.5 plain) | 2,186 tokens/s (2,389 at 2K) | v1.2.28 | maintainer |
| **RX 7900 XTX 24 GB** (gfx1100, USB4 eGPU), Ryzen AI Max+ PRO 495, 192 GB RAM, Linux | Maya-L, MTP | **84.1 tokens/s** (57.2 plain) | 1,816 tokens/s (1,899 at 2K) | v1.2.24 | maintainer |
| **2x Quadro GV100 32 GB** (PCIe 3.0 x16, layer split), 2x Xeon Gold 6130, 376 GB RAM, Linux | Maya-L, MTP, 256K context | 71.1 tokens/s | 1,220 tokens/s (1,529 at 2K) | v1.2.24 | @josejavierlizano-wq (#1844) |
| **1x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-S, MTP | 66.8 tokens/s (52.0 plain) | 1,037 tokens/s (1,180 at 2K) | v1.2.28 | maintainer |
| **1x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-M, MTP | 57.4 tokens/s (46.3 plain) | 784 tokens/s (825 at 2K) | v1.2.28 | maintainer |
| **AMD Gorgon Halo** (Ryzen AI Max+ PRO 495, 192 GB unified), Linux | Maya-M, MTP | 46.2 tokens/s (30.7 plain) | 1,288 tokens/s (1,383 at 2K) | v1.2.28 | maintainer |
| **AMD Gorgon Halo** (Ryzen AI Max+ PRO 495, 192 GB unified), Linux | Maya-S, MTP | 45.7 tokens/s (30.6 plain) | 1,259 tokens/s (1,344 at 2K) | v1.2.28 | maintainer |
| **1x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-L | 41.4 tokens/s (plain) | 898 tokens/s (978 at 2K) | v1.2.24 | maintainer |
| **Intel Arc B580 12 GB**, Core i5-12600T, 64 GB RAM, Windows 11 | Maya-L, MTP | 31.6 tokens/s (28.6 plain) | 309 tokens/s (310 at 2K) | v1.2.24 | maintainer |
| **Intel Arc B580 12 GB**, Core i5-12600T, 64 GB RAM, WSL2 (56 GB memory, ext4) | Maya-L, MTP | 31.3 tokens/s (28.1 plain) | 392 tokens/s (2K) | v1.2.27 | maintainer |
| **AMD Gorgon Halo** (Ryzen AI Max+ PRO 495, 192 GB unified), Linux | Maya-L, MTP | 30.9 tokens/s (22.4 plain) | 1,400 tokens/s (1,449 at 2K) | v1.2.24 | maintainer |
| **Intel Arc B580 12 GB**, Core i5-12600T, 64 GB RAM, WSL2 (56 GB memory) | Maya-M, MTP | 27.3 tokens/s (22.9 plain) | 311 tokens/s (365 at 2K) | v1.2.28 | maintainer |

内置 MTP 草稿默认开启；plain 为关闭草稿时的数值。在单 GPU 配置（RX 7900 XTX、1x V100、Intel Arc）上，超出显存的专家从内存运行。

</details>

<details><summary><b>Qwen4-35B-A3B 速度基准</b></summary>

| 机器 | 模型 | 解码 (写出回答) | 预填充 (读取提示) | 版本 | 提交者 |
| --- | --- | ---: | ---: | --- | --- |
| **1x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, 32K 上下文, 8-bit KV, 关闭草稿 | **94.6 tokens/s** (较 v1.2.5 +4.8%) | 1,655 tokens/s (+11.3%；2K 时 1,926, +13.6%) | v1.2.6 | maintainer |
| **1x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, 32K 上下文, 8-bit KV, MTP 草稿 (`--mtp`) | **124.1 tokens/s** (较 v1.2.5 +22.0%) | 1,586 tokens/s (+12.4%；2K 时 1,860, +14.7%) | v1.2.6 | maintainer |
| **2x Tesla V100 32 GB** (PCIe 3.0 x16, layer split `auto`), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, 32K 上下文, 8-bit KV, 关闭草稿 | **94.0 tokens/s** (较 v1.2.5 单卡 +4.1%) | 2,138 tokens/s (+43.7%；2K 时 2,073, +22.2%) | v1.2.6 | maintainer |
| **2x Tesla V100 32 GB** (PCIe 3.0 x16, layer split `auto`), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, 32K 上下文, 8-bit KV, MTP 草稿 (`--mtp`) | **124.1 tokens/s** (较 v1.2.5 单卡 +22.0%) | 2,054 tokens/s (+45.6%；2K 时 1,979, +22.0%) | v1.2.6 | maintainer |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16, layer split `auto`), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, 32K 上下文, 8-bit KV, 关闭草稿 | **92.7 tokens/s** (较 v1.2.5 单卡 +2.7%) | **2,633 tokens/s** (+76.9%；2K 时 2,324, +37.0%) | v1.2.6 | maintainer |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16, layer split `auto`), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, 32K 上下文, 8-bit KV, MTP 草稿 (`--mtp`) | **123.7 tokens/s** (较 v1.2.5 单卡 +21.6%) | 2,569 tokens/s (+82.1%；2K 时 2,256, +39.1%) | v1.2.6 | maintainer |
| **AMD Radeon 8065S** (Ryzen AI Max+ PRO 495, 192 GB 统一内存, 160 GB 供 GPU, Gorgon Halo), Linux | unsloth UD-IQ1_S, 32K 上下文, 8-bit KV, 关闭草稿 | 70.7 tokens/s (较 v1.2.5 +25.0%) | **1,777 tokens/s** (+92.7%；2K 时 1,907, +79.3%) | v1.2.6 | maintainer |
| **AMD Radeon 8065S** (Ryzen AI Max+ PRO 495, 192 GB 统一内存, 160 GB 供 GPU, Gorgon Halo), Linux | unsloth UD-IQ1_S, 32K 上下文, 8-bit KV, MTP 草稿 (`--mtp`) | **106.0 tokens/s** (较 v1.2.5 +38.8%) | 1,677 tokens/s (+89.8%；2K 时 1,809, +76.7%) | v1.2.6 | maintainer |
| **Intel Arc B580 12 GB**, Core i5-12600T, 64 GB RAM, Windows 11 | unsloth UD-IQ1_S, 32K 上下文, 8-bit KV, 关闭草稿 (默认) | **74.2 tokens/s** (较 v1.2.5 +38.2%) | **1,123 tokens/s** (+118.2%；2K 时 1,243, +78.0%) | v1.2.6 | maintainer |
| **1x RX 7900 XTX 24 GB** (gfx1100, ROCm 10.1), Ryzen 7 5700X, 31 GB RAM, CachyOS Linux | FITQ 4.0 bpw, 262K 上下文, 8-bit KV, MTP + lookup | **139.0 tokens/s** | **5,519 tokens/s** (2K 时 3,365) | v1.2.14 | @brocasm (#1697) |
| **2x Quadro RTX 5000 16 GB** (Turing, 各 PCIe 3.0 x16), Xeon W-2133, 94 GB RAM, Linux | FITQ 4.0 bpw, 128K 上下文, 8-bit KV, MTP + lookup | **101.3 tokens/s** | 2,158 tokens/s (2K 时 1,952) | v1.2.11 + 本地补丁 | @arpleasa (#1670) |
| **2x Intel Arc PRO B70 32 GB** (64 GB 显存), EPYC 7443P, 448 GB DDR, Ubuntu 26.04.1 LTS | FITQ 4.0 bpw, 512K 上下文 | **100.9 tokens/s** | 2,258 tokens/s (2K 时 2,304) | v1.2.12 | @vikcious (#1680) |
| **1x A100 80 GB**, Intel Xeon (Sapphire Rapids), 256 GiB RAM, RHEL 10 | FITQ 4.0 bpw, 512K 上下文 | **302.0 tokens/s** | 7,694 tokens/s (2K 时 8,562) | v1.2.15 | @rorait (#1714) |
| **3x Tesla P100 16 GB**, 2x Xeon Gold 6240, 256 GB RAM, Ubuntu 24 | FITQ 4.0 bpw, MTP, 128K 上下文, 8-bit KV | 56.3 tokens/s | 219 tokens/s (2K 时 118) | v1.2.22 | @uris-code1 (#1826) |
| **Quadro P5200 16 GB** (Pascal, 笔记本: HP ZBook 17 G5, PCIe 3.0 x16), Core i7-8850H, 64 GB DDR4-2667, Windows 11 | FITQ 4.0 bpw, 64K 上下文, 8-bit KV, 贪心解码, 关闭思考 | 31.2 tokens/s | 511 tokens/s (2K 时 585) | v1.2.12 + #1685 | @Haukr777 (#1686) |
| **1x Quadro P4000 8 GB** (Pascal, PCIe 3.0 x8), Xeon W-2133, 94 GB RAM, Linux | FITQ 4.0 bpw, 128K 上下文, 8-bit KV, MTP + lookup | 29.6 tokens/s | 340 tokens/s (2K 时 387) | v1.2.11 + 本地补丁 | @arpleasa (#1670) |

MTP 草稿行对比了 v1.2.6 更新后的 Q8_0 `--mtp` 草稿模型 (草稿窗口 4) 与 v1.2.5 内置的 MTP 草稿模型 (窗口 8)。在 12 GB Intel Arc 显卡上，草稿默认关闭。

</details>

<details><summary><b>Inkling 2 Mini 速度基准</b></summary>

| 机器 | 模型 | 解码 (写出回答) | 预填充 (读取提示) | 版本 | 提交者 |
| --- | --- | ---: | ---: | --- | --- |
| **RX 7900 XTX 24 GB** (gfx1100), Ryzen 7 7800X3D, 32 GB RAM | unsloth UD-Q4_K_XL, 128K context | 109.1 tokens/s | 2267 tokens/s | v1.1.74 | @lazm0 (#1116) |

</details>

## 使用方式

- **浏览器界面：** 聊天、实时 **Monitor**、**Settings** (上下文、端口、思考级别/预算、节省价格)，以及用于下载、加载、配置或删除模型的 **Models** 页面。
- **Turbo 与循环防护：** 一键 **Turbo** 以部分质量换取最快设置 (关闭后恢复)；循环防护在受支持的模型上默认开启。
- **已节省：** 侧边栏会在 `token-savings.json` 中记录估算的 API 费用节省 (可在 **Settings › Savings** 中编辑)。
- **API 与智能体：** OpenAI (`/v1`)、Anthropic (`/v1/messages`，例如 `ANTHROPIC_BASE_URL=http://127.0.0.1:8080`)、Responses (`/v1/responses`，[docs/RESPONSES.md](docs/RESPONSES.md)) 和 Model API (`/api/tags`、`/api/chat`、`/api/pull` 等)。支持流式工具调用、`"return_progress": true` 和 `"cors_origins"` ([docs/SETUP.md](docs/SETUP.md#web-pages-on-another-address))。
- **图片、文件与 MCP：** 在聊天或 API 中附加图片、视频 (在受支持的模型上)、PDF 以及办公/文本文档；可选安装 `poppler-utils` 可改善 PDF 解析。GLM-5.3 仅支持文本；Intel Arc 预览在 DeepSeek 1214 上支持图片 (Arc 上的 GLM、Hy4、Qwen4 和 Inkling 2 Mini 仅支持文本)。通过 `"mcp_servers"` 配置 MCP 服务器 ([serve/mcp.py](serve/mcp.py))。
- **远程与 Docker：** 监听范围超出 localhost 时务必设置 API 密钥 ([docs/SETUP.md](docs/SETUP.md))。暂无官方 Docker 镜像；构建方法见 [docs/DOCKER.md](docs/DOCKER.md)。
- **调优与选项：** `./maya.sh --calibrate` 会针对你的电脑进行调优 (耗时视模型与存储而定)。<a name="deepseek-engram-prompt-read-ahead"></a><a name="deepseek-conversations-kept"></a><a name="deepseek-loading-the-experts"></a>各模型选项 (包括 DeepSeek Engram 预读、会话保留与专家加载)：[docs/MODELS.md](docs/MODELS.md) · 全部设置：[docs/SETTINGS.md](docs/SETTINGS.md)。

## 命令行参数与设置参考

<details><summary><b>常用 <code>./maya.sh</code> 参数</b> (Windows：<code>START-MAYA.bat</code>)</summary>

| 参数 | 作用 |
| --- | --- |
| `--setup --model <id>` | 安装或切换到指定模型/量化 (例如 `glm-maya-s`、`deepseek-1214-maya-xs`、`nemochonk-maya-l`、`qwen4-fitq-4.0bpw`)。 |
| `--context <N>` | 上下文长度 (token 数；与 `--setup` 搭配可修改已安装模型)。 |
| `--gpu <id>` / `--gpus <0,1,...>` | 绑定到单块 GPU，或在多块 GPU 上拆分模型层 (受引擎限制)。 |
| `--parallel <1-8>` | 在 GLM-5.3-Flash、DeepSeek V4.1 Flash、MiniMax M3.1 Flash、Hy4-Flash、Qwen4、Mistral 5 Nano 以及受支持的单卡 Inkling 2 Mini 上处理并发请求。 |
| `--kv` | Mistral 5 Nano 接受 `auto`、`f16` 或 `q8`。Qwen4 使用 `--qwen4moe-kv`，接受 `f16` 或 `q8`。 |
| `--vram-reserve-mib <N>` | 为每块 GPU 的驱动和桌面预留的显存 (例如在 Windows 上若显存溢出到内存，可设 `2048`)。 |
| `--drafting` | 使用 `measure` 实测草稿效果，或直接指定 `on` / `off`。Hy4 还接受 `mtp` 和 `dfly2`。 |
| `--host 0.0.0.0 --port <N> --api-key <secret>` | 在局域网/网络中提供服务并启用 API 密钥认证。 |
| `--env KEY=VALUE` | 将引擎环境变量保存到模型配置中 (可重复指定)。 |
| `--calibrate` / `--bench` / `--report` | 调优 CPU/PCIe 通道、运行标准速度基准，或生成 `maya-report.txt`。 |

</details>

[生成启动命令](https://mayaengine.dev/cli/) · [完整参数参考](docs/FLAGS.md) · [环境变量与调优](docs/SETTINGS.md)

## 你需要什么

| 要求 | 需要准备的内容 |
| --- | --- |
| **GPU** | **NVIDIA：** 计算能力 7.0+ (V100、RTX 20+)，1 到 16 块 GPU (Pascal 为实验性)。**AMD：** RX 7900 XT/XTX、R9700 / RX 9070、Strix/Gorgon Halo；RX 9060 XT、6700 XT、6800/6900、V620/W6800 尚未验证 - [docs/AMD_MAYA.md](docs/AMD_MAYA.md)。**Intel Arc：** A/B 系列独立显卡，8 GB+ (预览) - [docs/INTEL_ARC.md](docs/INTEL_ARC.md)。**CPU 回退：** Qwen4-35B-A3B。 |
| **内存** | 至少准备 32 GB 系统内存，并对照你的模型查看[推荐内存与显存](docs/MEMORY.md)。共享内存只计算一次。 |
| **存储** | 使用高速 NVMe 固态硬盘 (不要使用机械硬盘)。请为模型、它的表、可选的视觉与草稿文件以及构建产物留出空间。 |
| **系统** | Linux x86-64 (AVX2 最佳)、Python 3.10+、g++。NVIDIA 需要 CUDA 12.x (RTX 20+ 可用 CUDA 13)。AMD 需要 ROCm 7。Windows 10/11：[docs/WINDOWS.md](docs/WINDOWS.md)。除 Intel Arc 外不支持 WSL2。 |

安装程序会检查前置条件并给出修复建议，不会在系统范围内安装任何内容。

## 安装

运行[快速开始](#快速开始)中的命令并按提示操作 (按 Enter 接受默认项；下载模型需要输入 `y` 或传 `--download-model`)。首次构建时间取决于硬件和模型；构建完成后，运行 `./setup.sh` 即可启动服务。

- **平台指南：** [Windows](docs/WINDOWS.md) · [AMD](docs/AMD_MAYA.md) · [Intel Arc (预览)](docs/INTEL_ARC.md) · [Mac Apple Silicon (实验性，带引导的 GLM-5.3-Flash)](docs/METAL.md)
- **Intel Arc 预览：** 在 Windows 或 WSL2 上支持 Inkling 2 Mini、Qwen4-35B-A3B、Mistral 5 Nano，以及实验性的 GLM-5.3-Flash Maya-XS、Hy4-Flash Maya-XS 和 DeepSeek V4.1 1214 Maya-XS / Maya-S (需要 oneAPI + 可选 oneMKL；不支持核显)。
- **更新：** 在 **Settings › About and updates** 中更新，或运行 `git pull && ./setup.sh` (已下载的模型会保留)。
- **导入已有文件：** `./maya.sh --import-model FOLDER` (若原文件在另一块盘上且希望保留，请加 `--copy`)。
- **全部安装选项：** [docs/SETUP.md](docs/SETUP.md)。

> **启动：** 部分模型会占用大量空闲内存。启动时间取决于模型和存储速度。

## 出问题了？

在回答变慢或出错后立即运行 **`./maya.sh --report`** (Windows：`START-MAYA.bat --report`)。将 `maya-report.txt` 附到 [GitHub issue](https://github.com/mw00/project-maya/issues) 前请先检查其中内容。引擎日志保存在 `maya-<model>.log`。

<details><summary><b>常见问题与解决方法</b></summary>

- **构建中止** ("nvcc ... cannot build for these GPUs"、"unsupported GNU version"，或缺少 `cuda_profiler_api.h` / `nvtx3/nvToolsExt.h`)：[docs/SETUP.md](docs/SETUP.md#if-the-build-fails)。
- **速度慢且 SSD 一直忙：** 空闲内存不足以容纳专家。关闭其他程序或增加内存。
- **Windows：回答突然慢了很多：** 显存溢出到了内存。运行 `START-MAYA.bat --setup --vram-reserve-mib 2048` ([详情](docs/SETTINGS.md#the-expert-pools-size))。
- **Windows Strix / Gorgon Halo 页面文件警告：** 将页面文件设为安装程序打印的大小 ([docs/AMD_MAYA.md](docs/AMD_MAYA.md))。
- **下载中断：** 使用最初的同一条安装命令和 `--model` 即可续传。
- **端口 8080 被占用：** 使用 `--port 8081`，或在 **Settings › Port** 中永久修改。

</details>

## 你的支持 ❤️

Maya 免费且开源，并且会一直如此。它存在的意义，是让每个人都能在家用已有的硬件运行最大的开源模型。赞助者让这一切成为可能：

- **支持更多硬件并运行良好。** 每个版本发布前都会在我们自己的 NVIDIA 和 AMD 机器上测试。Mac 目前仅在 GitHub 的虚拟 Mac 上测试。当前目标是 50 位月度赞助者，足以购置一台真正的 Mac 和更新的 GPU。
- **更快支持新模型。** 每个新模型与量化版本都需要数小时的 GPU 时间来构建和校验。
- **更快修复问题**，当你的配置出现故障时能更迅速处理。

如果你喜欢在自己的机器上运行大模型，小小的月度赞助是让 Maya 持续成长的最好方式。谢谢！

<p align="center"><a href="https://github.com/sponsors/mw00"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-ea4aaa?logo=githubsponsors&logoColor=white&style=for-the-badge" alt="Sponsor on GitHub" height="40"></a>
<a href="https://buymeacoffee.com/peasantsmith"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=black&style=for-the-badge" alt="Buy Me A Coffee" height="32"></a></p>
<p align="center">
<img src="https://cdn.simpleicons.org/dash/008DE4" alt="Dash" title="Dash" height="20" align="top"> <code>Xqp3JtJhCoRvGt8TXpyvS9qvukFGp5EPqd</code><br>
<img src="https://cdn.simpleicons.org/bitcoin/F7931A" alt="Bitcoin" title="Bitcoin" height="20" align="top"> <code>3BCPYKcCSm4VdjUiRPbxGatqCP9h3bo61f</code><br>
<img src="https://cdn.simpleicons.org/ethereum/627EEA" alt="Ethereum" title="Ethereum" height="20" align="top"> <code>0xE083E8e8eAb2E899F84c4488A0B6a8e522841Cc2</code>
</p>

欢迎提交速度报告、错误报告和 pull request：[CONTRIBUTING.md](CONTRIBUTING.md) 说明了哪些信息最有帮助。

<a name="credits-and-license"></a>
## 许可证与致谢

请查看[引擎条款](LICENSES.md)以及[致谢、第三方声明与模型许可证](CREDITS.md)。

---

*本译文仅供参考。英文版 [README.md](README.md) 为准，且可能比本译文更新。*
