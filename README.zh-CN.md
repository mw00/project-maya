<p align="center"><a href="README.md">English</a> | <a href="README.pt-BR.md">Português (Brasil)</a> | <a href="README.zh-CN.md">简体中文</a> | <a href="README.ja.md">日本語</a> | <a href="README.es.md">Español</a> | <a href="README.de.md">Deutsch</a></p>

<p align="center"><img src="assets/maya-logo.png" width="128" alt="Maya logo"></p>

<h1 align="center">Project Maya</h1>

<p align="center"><b>在你自己的 GPU 上运行 GLM-5.3-Flash (321 B)、DeepSeek-V4.1-Flash-1214 和 -1017 (748 B)、Hy4.1-Flash / Hy4-Flash (220 B)、Mistral 5 Nano (95 B)、Qwen4-35B-A3B (35 B) 和 Inkling 2 Mini (26 B)</b><br>
私密且快速 · 1 块到最多 16 块 NVIDIA GPU · 支持 AMD、Intel Arc 和 Windows · 聊天、图片、兼容 OpenAI 和 Anthropic 的 API · 同时处理多个请求</p>

<p align="center">
<a href="https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/deepseek1214.svg" alt="DeepSeek-V4.1-Flash-1214 Maya downloads"></a>
<a href="https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/deepseek.svg" alt="DeepSeek-V4.1-Flash-1017 Maya downloads"></a>
<a href="https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/glm.svg" alt="GLM-5.3-Flash Maya downloads"></a>
<a href="https://huggingface.co/peasantsmith/Hy4.1-Flash-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/hy41.svg" alt="Hy4.1-Flash Maya downloads"></a>
<a href="https://huggingface.co/peasantsmith/Hy4-Flash-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/hy4.svg" alt="Hy4-Flash Maya downloads"></a>
<a href="https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/nemochonk.svg" alt="Mistral 5 Nano Maya downloads"></a>
<a href="https://huggingface.co/peasantsmith/Qwen4-35B-A3B-FITQ"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/qwen4.svg" alt="Qwen4-35B-A3B Maya downloads"></a>
<a href="https://huggingface.co/peasantsmith/Inkling-2-Mini-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/inkling.svg" alt="Inkling 2 Mini Maya downloads"></a>
</p>

<p align="center">由 <b>Peasant Smith</b> (<a href="https://github.com/mw00">@mw00</a>) 创建并主导，与 <b><a href="https://github.com/needmorevram">@needmorevram</a></b> 共同维护</p>

<p align="center"><a href="https://github.com/sponsors/mw00"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-ea4aaa?logo=githubsponsors&logoColor=white&style=for-the-badge" alt="Sponsor on GitHub" height="40"></a>
<a href="https://buymeacoffee.com/peasantsmith"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=black&style=for-the-badge" alt="Buy Me A Coffee" height="32"></a><br>
<sub>Project Maya 是免费的。如果它在你的电脑上运行良好，欢迎赞助，用于购买测试硬件和支持开发。</sub></p>

这么大的模型通常需要数据中心。Maya 让你用手头现有的硬件运行这六个模型：
**GLM-5.3-Flash**、**DeepSeek-V4.1-Flash-1214** 和 **-1017**、**Hy4.1-Flash / Hy4-Flash**、**Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)**、**Qwen4-35B-A3B** 和 **Inkling 2 Mini**。依托统一的 `maya-core` 引擎，它会把对话最常用的专家 (experts) 放在 GPU 上，接下来会用到的放在内存里，其余的放在 NVMe 固态硬盘上，并随着聊天不断调整。它会测量你的 GPU、CPU、内存和固态硬盘并自动调优。数据不会离开你的机器。

- **快：** 两块 RTX 5090 加一块 RTX 4090 最高 149 tokens/s，两块 H100 为 124，四块 RTX 4090 为 118，一块 RTX PRO 6000 为 81，单块 RTX 5090 也能达到 30 以上。[真实用户的实测数据](#how-fast-is-it)。
- **接近原版：** Maya 自己的 GLM-5.3-Flash 量化版本保留了 FP8 模型零样本准确率的 97.7-99.2%；DeepSeek V4.1 (1017) · Maya-S 与原版选择相同下一个 token 的概率为 92.6%，Hy4-Flash 量化版本为 88.5-96.6%。
- **接入你的工具：** 兼容 OpenAI 和 Anthropic 的 API，支持工具调用，可直接用于编程智能体。
- **同时处理多个请求：** GLM-5.3-Flash、DeepSeek-V4.1-Flash (1214 和 1017)、Qwen4-35B-A3B、Mistral 5 Nano 和 Inkling 2 Mini 最多可同时回答 8 个请求，适合运行多个会话的智能体，或多人共用一台电脑。
- **开箱即用：** 浏览器里的聊天和实时监控、能读图的模型都支持图片、思考级别、可下载 / 加载 / 删除模型的 Models 页面，以及一条命令完成的安装。

统一引擎 **MayaEngine (`maya-core/`)** 及内置模型模块 (`models/`) 采用 **Apache License, Version 2.0** ([maya-core/LICENSE](maya-core/LICENSE)、[NOTICE](NOTICE)、[TRADEMARKS.md](TRADEMARKS.md))。应用程序 (`maya_app/`)、公开 C ABI SDK 头文件、Web 界面和打包脚本采用 **MIT License** ([LICENSE](LICENSE)，完整说明见 [LICENSES.md](LICENSES.md))。

*MayaEngine (maya-core) by Peasant Smith / Project Maya - https://github.com/mw00/MayaEngine (Apache-2.0; see NOTICE)*

*Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya*

## <a name="retired-engines"></a>寻找已退役的模型或旧版引擎？

从统一引擎 `maya-core` (`v2.0.0`) 开始，Project Maya 原生支持上述六个模型。如需运行已退役的模型或旧版引擎（包括旧版 macOS Metal 构建），**`v1.2.48`** 是 `v2.0.0` 之前支持旧版模型和引擎的最新版本，完整列表、下载链接和回退命令请参阅 **[docs/LEGACY_MODELS.md](docs/LEGACY_MODELS.md)**。

## <a name="quick-start"></a>快速开始

**独立单用户安装器 (`v2.0.0`，推荐)：** 从 [GitHub Releases](https://github.com/mw00/MayaEngine/releases) 下载 `maya-engine-2.0.0-linux-x86_64.sh` (Linux) 或 `MayaEngine-Setup-2.0.0-win-x64.exe` (Windows)，运行并完成向导后启动 MayaEngine。

**从源码检出运行 (`v2.0.0`)：**

```sh
git clone https://github.com/mw00/MayaEngine.git && cd MayaEngine
# 1a. 全新环境使用已下载的带签名索引的发行包 + 本地模型目录配置：
./setup.sh --from "$BUNDLE" --model glm53 --quant Maya-S --model-dir "$MODEL_DIR"
# 1b. 或在线全新配置：运行交互式向导 (`./setup.sh`)，或传入已验证的官方签名索引 URL：
#     ./setup.sh --index <signed-release-index-url> --model glm53 --quant Maya-S --model-dir "$MODEL_DIR"
# 2. 启动引擎和网页控制台（单独一步）：
./maya.sh launch
```

然后打开 `http://127.0.0.1:8080`。在空数据目录上进行源码配置时，需要传入 `--from "$BUNDLE"`、`--index <signed-release-index-url>`，或运行交互式向导 `./setup.sh`（已安装签名运行时后，可直接运行 `./setup.sh --model glm53 --quant Maya-S --model-dir "$MODEL_DIR"` 关联其他本地模型目录）。Windows 请先运行 `START-MAYA.bat setup ...`，再运行 `START-MAYA.bat launch`。详见[安装](#install)。

全部文档：[docs/README.md](docs/README.md)

## <a name="the-models"></a><a name="deepseek-v41-flash-1017-new"></a><a name="minimax-m31-flash-new"></a>选择你的模型

每个 Maya 量化版本都以模型名加档位命名 (XS、S、M 或 L，按专家保留的位数划分)。在 `v2.0.0` 中，请将**模型家族** (`--model`) 与**量化档位** (`--quant`) 分开传入，并指定从 Hugging Face 下载的本地 `--model-dir`：

- `glm53` (`Maya-S`、`Maya-M`)、`ds4` (`Maya-XS`、`Maya-S`)、`hy4` (`Maya-XS-8GB`、`Maya-S`、`Maya-M`)、`ik2` (`Maya-L`、`UD-Q4_K_XL`)、`qwen4moe` (`FITQ`、`UD-IQ4_XS`、`Q8_0`)、`nemochonk` (`Maya-XS`、`Maya-S`、`Maya-M`、`Maya-L`)。
- 示例（全新安装）：`./setup.sh --from "$BUNDLE" --model glm53 --quant Maya-S --model-dir "$MODEL_DIR"`（在线配置请改传 `--index <signed-release-index-url>`，完成后运行 `./maya.sh launch`）。
- 下表中的组合 ID (如 `glm-maya-s24` 或 `nemochonk-maya-xs`) 仅适用于旧版 `v1.2.48` (`--engine legacy`)。

| 模型 | Maya 量化 · v1.2.48 ID | 大小 | 适用场景 |
| --- | --- | ---: | --- |
| **[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)**<br><sub>zai-org · MIT · 321 B，激活 18 B · 最高 1M 上下文</sub> | **Maya-S** (默认) · `glm-maya-s` | 96.5 GB | 内存池 (内存与显存之和) 较小的电脑 |
| | Maya-S24 · `glm-maya-s24` | 94.7 GB | 24 GB 及以下的显卡：显卡多出约 1.5 GB 用于专家，解码 +14% |
| | Maya-XS · `glm-maya-xs` | 73.4 GB | 64 GB 内存加 24 GB 显卡的电脑，128K 上下文 |
| | Maya-M · `glm-maya-m` | 116 GB | 更大的内存池；面向工具调用和前端代码 |
| | Maya-M-Derisked · `glm-maya-m-derisked` | 116 GB | 经 [Blackfrost_AI](https://x.com/Blackfrost_AI) 修改权重、减少一刀切拒绝的 Maya-M；实验性 |
| | Maya-L · `glm-maya-l` | 156.3 GB | 最大的内存池；最接近原版 |
| **[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**<br><sub>DeepSeek · MIT · 748 B · 最高 1M 上下文 · 可读图片</sub> | **[Maya-XS](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF)** (推荐) · `deepseek-1214-maya-xs` | 283 GB | 模型、草稿模型和视觉塔约占 121 GB 内存 (n-gram 表留在固态硬盘上)；也可在 Intel Arc 上运行 (实验性) |
| | **[Maya-S](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF)** · `deepseek-1214-maya-s` | 316 GB | 更接近原版：约 149 GB 权重加上草稿模型和视觉塔 (约 154 GB 内存；n-gram 表留在固态硬盘上)；也可在 Intel Arc 上运行 (实验性) |
| | **[Maya-M](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF)** · `deepseek-1214-maya-m` | 338 GB | 三档中最接近全精度：约 172 GB 权重加上草稿模型和视觉塔 (约 177 GB 内存；n-gram 表留在固态硬盘上) |
| | unsloth 的 2 个 GGUF，UD-Q4_K_XL 和 UD-Q8_K_XL · `deepseek-1214-ud-q4_k_xl` ... | 含表 459-467 GB | 每个都附带 Maya 的 n-gram 表、草稿模型和视觉塔 |
| **[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)**<br><sub>DeepSeek · MIT · 748 B</sub> | **Maya-S** (默认) · `deepseek-maya-s` | 340 GB | 任意内存大小：显存和内存放不下的部分从固态硬盘读取 |
| | Maya-XS (v2) · `deepseek-maya-xs` | 277 GB | 整个模型装进 128 GB 电脑的内存 (Engram 表留在固态硬盘上)；v2 比 v1 更接近原版约 12%，写作速度快约 20% - 再次运行安装程序会提示更新 |
| **[Hy4.1-Flash](https://huggingface.co/peasantsmith/Hy4.1-Flash-Maya-GGUF) / [Hy4-Flash](https://huggingface.co/tencent/Hy4-flash)**<br><sub>腾讯 · [Tencent Hy License](LICENSE.hy4-flash) · 220 B · 最长 1M 上下文 · 支持图片 · NVIDIA、AMD (Linux)</sub> | Maya-XS · `hy4-flash-maya-xs`<br>Maya-S · `hy4-flash-maya-s`<br>Maya-M · `hy4-flash-maya-m`<br>Maya-L · `hy4-flash-maya-l` | 44.8 GB<br>53.0 GB<br>68.4 GB<br>89.5 GB<br>各加一个共用的 63.4 GB n-gram 表 | 内存与显存合计约 56-64 GB (Maya-XS，8 GB 及以上的显卡)、68-80 GB (Maya-S)、80-96 GB (Maya-M) 或 104-128 GB (Maya-L) 的电脑；Maya-S、Maya-M 和 Maya-L 需要 12 GB 及以上的显卡；n-gram 表留在固态硬盘上 |
| **[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)**<br><sub>Thinking Machines · Apache 2.0 · 26 B · 最高 1M 上下文 · 可读图片 · NVIDIA、Linux 上的 AMD</sub> | [Maya-L](https://huggingface.co/peasantsmith/Inkling-2-Mini-Maya-GGUF) GGUF · `inkling-2-mini` | 17.6 GB | 8 GB 及以上的显卡：放不下的专家留在内存中；24 GB 及以上时整个模型都在显存中 |
| **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)**<br><sub>Qwen · [Apache 2.0](LICENSE.qwen4) · 35 B，激活 3 B · CPU 与 GPU 均支持图片 · NVIDIA、Linux 上的 AMD、Intel Arc、CPU</sub> | **推荐：** [FITQ 4.0 bpw](https://huggingface.co/peasantsmith/Qwen4-35B-A3B-FITQ) · `qwen4-fitq-4.0bpw` (安装列表首位) - [docs/maya-core/FITQ.md](docs/maya-core/FITQ.md) | 30.2 GB，含 10.6 GB n-gram 表 | 单文件包含 MTP 草稿模型与 n-gram 表；单张 24 GB GPU 可装下全部权重，较小显卡将多余专家放在内存 |
| | [unsloth 的全部 23 个 GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `qwen4` 或如 `qwen4-ud-q4_k_xl` | 21.3 GB (UD-IQ1_S)<br>36.2 GB (UD-Q4_K_XL)<br>60.0 GB (Q8_0) | 为 256K 上下文留出空间的最大量化；多卡自动分层；多余专家留在内存或 SSD；无受支持 GPU 时可在 CPU 运行；支持 MTP 与 n-gram 草稿 |
| | [ISTA-DASLab 的 GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)：`GSQ-RCO-IQ2_S`、`GSQ-RCO-Q2_K_XL`、`GSQ-RCO-IQ3_XXS`、`GSQ-RCO-IQ3_S` · 如 `qwen4-gsq-rco-iq2_s` | 35.2 GB (`IQ2_S`) 至 38.4 GB (`IQ3_S`)，含 21.8 GB n-gram 表 | 搭配 Maya 的 Q8_0 n-gram 表；支持 MTP 草稿与 GPU 读图 |
| **[Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)**<br><sub>Mistral AI · Mistral 5 Ecosystem Open-Weight License · 95 B，激活 7 B · 最高 1M 上下文 · 支持图像 · NVIDIA、AMD、Intel Arc（Windows 提供预编译包，Linux 需从源码构建）</sub> | [Maya-L](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF) · `nemochonk-maya-l` (无损) | 60.0 GB (+ 3.3 GB 视觉) | 原版权重；两或三张 32 GB GPU (TP=2/3)、96-192 GB Strix/Gorgon Halo、Halo + 独立 Radeon、24 GB Radeon + 内存，或 Intel Arc (12 GB + 内存/SSD)；内置 MTP 草稿、按需图像与可选拒绝消融 |
| | [Maya-M](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF) · `nemochonk-maya-m` (IQ3_S) | 45.9 GB (+ 3.3 GB 视觉) | 适合约 56-64 GB 内存 + 显存的电脑、两张 24-32 GB GPU，或 64-96 GB APU（放得下时默认仍为 Maya-L；相对 Maya-L 的 KL 0.0197）；相同的内置 MTP 草稿、图像与可选拒绝消融 |
| | [Maya-S](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF) · `nemochonk-maya-s` (IQ2_M) | 38.6 GB (+ 3.3 GB 视觉) | 适合约 48-56 GB 内存 + 显存电脑的单文件量化版（放得下时默认仍为 Maya-L；相对 Maya-L 的 KL 0.0444）；相同的内置 MTP 草稿、图像与可选拒绝消融 |
| | [Maya-XS](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF) · `nemochonk-maya-xs` (IQ2_XXS) | 28.44 GB (+ 3.3 GB 视觉) | 适合 8 GB GPU + 24-32 GB 内存电脑的单文件量化版（相对 Maya-L 的 KL 0.1172）；相同的内置 MTP 草稿、图像与可选拒绝消融 |

**哪个模型适合你的电脑？** 请看 [docs/MEMORY.md](docs/MEMORY.md)，里面有每个模型的推荐内存（VRAM 与 RAM 合计）。

这六个模型都支持 Linux 和 Windows 上的 NVIDIA 显卡（V100 / RTX 20 及更新型号），也支持 Linux 上的 AMD 显卡（见[你需要什么](#what-you-need)）。Hy4.1-Flash / Hy4-Flash 支持 NVIDIA (Linux 和 Windows) 以及 Linux 上的 AMD (Strix Halo / Gorgon Halo、Radeon 显卡)，在能运行它的每块显卡上都能读取图片 (包括 8 GB 显卡)。DeepSeek 的大小包含其 Engram 表。安装程序还提供 unsloth 的 2 个 DeepSeek-V4.1-Flash-1214 GGUF (UD-Q4_K_XL 和 UD-Q8_K_XL，每个都附带 Maya 的 n-gram 表、草稿模型和视觉塔)、DeepSeek-V4.1-Flash 的 turboderp 和 LibertAIDAI EXL3 量化，以及 turboderp 的 GLM-5.3-Flash EXL3 量化。已退役的旧版模型可在 `v1.2.48` 上继续使用 ([docs/LEGACY_MODELS.md](docs/LEGACY_MODELS.md))。**每个模型的文件、草稿模型、图片和选项：[docs/MODELS.md](docs/MODELS.md)。**

## <a name="quality"></a>质量

Maya 的量化版本由各模型公开发布的权重制作，并与原版对比测量：

- **GLM-5.3-Flash · Maya 量化**保留了 FP8 模型零样本准确率的 97.7-99.2%，下一个 token 与原版一致的比例为 83-90% (Maya-L：99.2%，90%)。制作与测量方法：[MAYA-S](https://github.com/mw00/MayaEngine/blob/v1.2.48/bench/results/MAYA-S.md)、[MAYA-S24](https://github.com/mw00/MayaEngine/blob/v1.2.48/bench/results/MAYA-S24.md)、[MAYA-M](https://github.com/mw00/MayaEngine/blob/v1.2.48/bench/results/MAYA-M.md)、[MAYA-L](https://github.com/mw00/MayaEngine/blob/v1.2.48/bench/results/MAYA-L.md)。
- **DeepSeek V4.1 (1017) · Maya-S** 与原版选择相同下一个 token 的概率为 92.6%。
- **Hy4-Flash · Maya 量化** 为 88.5% (Maya-XS) 到 96.6% (Maya-L)，KL 散度从 0.16 降到 0.012；与腾讯自己的 GGUF 的对比图见[模型卡](https://huggingface.co/peasantsmith/Hy4-Flash-Maya-GGUF)。
- **Mistral 5 Nano · Maya 量化：** Maya-L 保留原版发布的权重；在留出文本上与 Maya-L 的接近程度（KL 散度，越低越接近）为 Maya-M 0.0197、Maya-S 0.0444、Maya-XS 0.1172，详情见[模型卡](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF)。
- **历史 `v1.2.48` 模型 (`v2.0.0` 已退役，见 [docs/LEGACY_MODELS.md](docs/LEGACY_MODELS.md))：** **MiniMax M3.1 · Maya-S** 为 87.6% (各类别平均值)；**Ling-3.2-air · Maya 量化** 为 88.1% (Maya-S)、91.1% (Maya-M) 和 93.8% (Maya-L)。

更多内容见各模型在 [Hugging Face](https://huggingface.co/peasantsmith) 上的模型卡。

## <a name="how-fast-is-it"></a>有多快？

以下是 `v1.x` 时期用户在真实机器上的历史测量结果，大多使用旧版 `v1.2.x` 的 `./maya.sh --bench` (解码：三次贪心解码的 256 token 回答；预填充：8K token 提示，除非该行另有说明)。每一行均注明了实测版本；`MiniMax-M3.1-Flash`、`Qwen-3.8-Flash-Next (CYBER-FROST)` 和 `Ling-3.2-air` 的表格保留为 `v1.2.48` 退役引擎的历史参考。在 `v2.0.0` 中，可运行 `./maya.sh --bench-export report.json` (旧版 `v1.2.48`：`--bench` 后运行 `--report`) 并分享到 [GitHub issue](https://github.com/mw00/MayaEngine/issues)。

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
| **4x Tesla V100 32 GB** (PCIe 3.0 x16), 24 CPU cores, a 100 GiB RAM limit | Maya-L, 32K context | 48.3 tokens/s (after `--calibrate`) | 499 tokens/s | v1.1.3 | @areslp ([#130](https://github.com/mw00/MayaEngine/issues/130)) |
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
| **RX 7900 XTX 24 GB** (gfx1100, PCIe 4.0 x16), Core i7-14700KF, 63 GB RAM, ROCm 10.2 | Maya-XS, 64K context, DSpark | 18.4 tokens/s | 395 tokens/s (146 at 2K) | v1.1.46 | @Cayaf89 ([#757](https://github.com/mw00/MayaEngine/issues/757)) |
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

<details><summary><b>Inkling 2 Mini 速度基准</b></summary>

| 机器 | 模型 | 解码 (写出回答) | 预填充 (读取提示) | 版本 | 提交者 |
| --- | --- | ---: | ---: | --- | --- |
| **RX 7900 XTX 24 GB** (gfx1100), Ryzen 7 7800X3D, 32 GB RAM | unsloth UD-Q4_K_XL, 128K context | 109.1 tokens/s | 2267 tokens/s | v1.1.74 | @lazm0 (#1116) |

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

一个 token 约等于 ¾ 个英文单词。随着对话变长，速度保持不变；启动后的最初几次回答最慢，因为缓存还在根据你的使用内容逐步填充。

## <a name="using-it"></a>使用方式

- **在浏览器里：** 聊天 (保存在你的浏览器中，支持搜索、置顶和文件夹，每个聊天可单独设置指令和思考级别，可编辑和重新生成，支持 HTML 预览)，模型与硬件的实时**监控** (细到每块 GPU 的显存都被什么占用)，可在设置中更改的上下文大小和端口，以及 **Models**：这台机器上已安装的所有模型、切换到另一个模型 (Maya 会用它重新启动)，以及每个模型的引擎设置 (上下文、GPU、草稿、图片、内存)，保存在它的 `maya-<model>.json` 中。
- **Models 页面：** 目录列出每个 Maya 模型及其大小。可以带进度条下载、加载、卸载正在运行的模型或删除模型，无需命令行。
- **已节省：** 侧边栏的 Saved 一行会累计相同 token 若用模型自家 API (DeepSeek、Z.ai、Mistral AI、Alibaba Cloud、Thinking Machines 或 Tencent；`v1.2.48` 含 MiniMax) 会收取的费用 - Maya 从缓存复用的提示按该 API 的缓存价格计算，DeepSeek 的高峰时段按高峰价格计算 - 按模型保存在 `token-savings.json` 中；价格可在 **Settings › Savings** 中修改。
- **你的应用和编程智能体：** OpenAI 兼容 API 位于 `http://127.0.0.1:8080/v1`，Anthropic 的位于 `http://127.0.0.1:8080/v1/messages` (Claude Code：`ANTHROPIC_BASE_URL=http://127.0.0.1:8080`)。工具调用会随模型书写实时流式返回，请求时指定 (`"return_progress": true`) 还可流式返回长提示的读取进度。允许来自其他地址的网页的地址后，该网页也可以调用它 (`"cors_origins"`，[docs/SETUP.md](docs/SETUP.md#web-pages-on-another-address))。
- **Responses API：** `/v1/responses` 支持文本 / 图片对话、流式输出、函数工具调用、经模式校验的输出、可取消和重放的后台任务，以及可选的共享内存历史 (`store:true`、`previous_response_id`)。默认不保存响应。选项与限制：[docs/RESPONSES.md](docs/RESPONSES.md)。
- **模型 API：** `/api/tags`、`/api/ps`、`/api/show`、`/api/chat`、`/api/generate`、`/api/pull` 和 `/api/delete` 可让任何应用或脚本列出、加载、下载和删除模型。请求一个尚未加载的模型会切换到它，`keep_alive` 会在空闲时卸载它。`/models/load`、`/models/unload` 和 `/models/sse` 也默认开启 (`"model_management": false` 可关闭)。
- **思考：** Off、Low、High (默认) 或 Max，可在设置中或按请求指定；还有一个**思考预算**字段，设置模型在回答前最多可以思考多少个 token。
- **循环防护：** 默认开启 - 当智能体用同样的结果反复发出同一个工具调用时，会被引导走出循环。
- **图片：** 在聊天中附加，或通过任一 API 发送图片内容。除 GLM-5.3 仅文本外，每个模型都能读取图片 (各模型的安装细节：[docs/MODELS.md](docs/MODELS.md))。
- **MCP 工具：** 在本地配置中列出 MCP 服务器 (`"mcp_servers"` 或 Claude Desktop 的 `mcpServers` 块)，或通过 `maya serve` / `maya launch` 传入 `--mcp-config <path>`，网页聊天中的模型就能调用它们的工具。可在**设置**中开关。具体行为见 [maya_app/serve/mcp.py](maya_app/serve/mcp.py)。
- **Docker：** 没有官方镜像。[docs/DOCKER.md](docs/DOCKER.md) 是基于某个发布版本构建镜像的方法。
- **从其他设备访问：** `./maya.sh serve --host 0.0.0.0 --port 8080 --api-key <secret>` (旧版 `v1.2.48` / `--engine legacy`：`./maya.sh --setup --host 0.0.0.0 --api-key <secret>`)。务必设置密钥。
- **调优：** 全部引擎设置与环境变量见 [docs/SETTINGS.md](docs/SETTINGS.md) (硬件校准 `./maya.sh --calibrate` 仅适用于旧版 `v1.2.48` / `--engine legacy`)。
- <a name="deepseek-engram-prompt-read-ahead"></a><a name="deepseek-conversations-kept"></a><a name="deepseek-loading-the-experts"></a>**各模型自己的选项** - GLM-5.3-Flash 的同时多请求 (`--parallel`)、长上下文和 DFlash2 草稿模型；DeepSeek 的会话保留、专家加载和 Engram 预读 (及 `v1.2.48` 中的 MiniMax 思考级别)：[docs/MODELS.md](docs/MODELS.md)。

## <a name="what-you-need"></a>你需要什么

| | |
| --- | --- |
| **GPU** | NVIDIA，计算能力 7.0 或更高 (V100、RTX 20 及更新)：1 块，或最多 16 块共同承载模型。显存越大越快。Pascal (Tesla P40 / P100、GTX 10) 为实验性，尚未验证。**AMD：** RX 7900 XT / XTX、Radeon AI PRO R9700 / RX 9070、Strix Halo 和 Gorgon Halo (Radeon 8060S / 8065S)；RX 6800 / 6900 和 Radeon PRO V620 / W6800 尚未验证；GLM-5.3-Flash、DeepSeek-V4.1-Flash-1017 和 Hy4-Flash 在 AMD 上也能读取图片 - [docs/AMD_MAYA.md](docs/AMD_MAYA.md) |
| **内存** | 32 GB 即可运行。内存越多，能让更多专家就近存放，速度也越快 |
| **磁盘** | **一块高速 NVMe 固态硬盘**，空间足够放下模型 (GLM-5.3-Flash · Maya-XS 约 75 GB、Maya-S 约 100 GB、Maya-L 约 160 GB、DeepSeek V4.1 1214 · Maya-XS 约 283 GB、DeepSeek V4.1 1017 · Maya-S 约 350 GB、1214 的 unsloth Q8 GGUF 约 470 GB、Hy4-Flash · Maya-XS 约 110 GB、Mistral 5 Nano 约 28-60 GB、Inkling 2 Mini / Qwen4-35B-A3B 约 18-36 GB) 以及可选的视觉和草稿文件。不能用机械硬盘 |
| **系统** | Linux (x86-64；最好带 AVX2 的 CPU) 或 Windows 10/11 ([docs/WINDOWS.md](docs/WINDOWS.md))、64 位 Python 3.10+ 以及 GPU 驱动 (NVIDIA CUDA 12.x/13.x、AMD ROCm 7 或 Intel Arc)。从源码构建或运行旧版 `v1.2.48` (`--engine legacy`) 还需要 g++ 与 CUDA 12.x (CUDA 13 仅限 RTX 20+，不支持 V100/Pascal) 或 ROCm 7 / oneAPI。WSL2 仅支持从源码构建的 Intel Arc 后端 |

安装程序会检查环境，不会在系统范围内安装任何东西。

## <a name="install"></a>安装

在 `v2.0.0` 中，配置和启动分为两步。安装程序会验证发行版索引的签名，并按索引中记录的哈希值校验各个压缩包。

**适用于 x86-64 的预编译 GPU 包**

- **Linux** 版包含 NVIDIA 的 `cuda12` 和 `cuda13` 以及 AMD 的 `hip-rocm7`。在 Linux 或 WSL2 上使用 Intel Arc 时，需要从源码构建 SYCL。
- **Windows** 版包含 NVIDIA 的 `cuda12` 和 `cuda13` 以及 Intel Arc 的 `sycl`。Windows 上的 AMD HIP 仍处于实验阶段，需从源码构建。由于没有配备 AMD 显卡的 Windows 电脑，我们未能进行实机测试。

仍可在检出的源码目录中安装预编译包，无需本地编译器。Linux 下运行 `./maya.sh setup`，Windows 下运行 `START-MAYA.bat setup`。

1. **独立单用户安装器：** 从 [GitHub Releases](https://github.com/mw00/MayaEngine/releases) 下载 `maya-engine-2.0.0-linux-x86_64.sh` (Linux) 或 `MayaEngine-Setup-2.0.0-win-x64.exe` (Windows) 并运行。独立安装器自带暂存包，会直接启动单用户安装向导。
2. **从源码检出安装：** 先从 Hugging Face 将模型权重下载到本地目录 (`$MODEL_DIR`)，再运行以下任一全新安装命令：
   - 带签名索引的离线包：`./setup.sh --from "$BUNDLE" --model <family> --quant <quant> --model-dir "$MODEL_DIR"`。
   - 在线签名配置：`./setup.sh`（交互向导）或 `./setup.sh --index <signed-release-index-url> --model <family> --quant <quant> --model-dir "$MODEL_DIR"`。
   配置退出后，运行 `./maya.sh launch` 启动服务与控制台，然后打开 `http://127.0.0.1:8080`。Ctrl+C 停止，再次运行 `./maya.sh launch` 启动。（已安装签名运行时后，可直接用 `./setup.sh --model <family> --quant <quant> --model-dir "$MODEL_DIR"` 关联更多本地模型目录。）

- **Windows：** 使用 `START-MAYA.bat setup ...` 后再运行 `START-MAYA.bat launch` (或直接安装 `MayaEngine-Setup-2.0.0-win-x64.exe`) - 见 [docs/WINDOWS.md](docs/WINDOWS.md)。
- **AMD：** [docs/AMD_MAYA.md](docs/AMD_MAYA.md)。
- **Apple Silicon 的 Mac (仅限旧版 `v1.2.48`，`v2.0.0` 已退役)：** `v2.0.0` 不包含 macOS Metal。如需使用旧版实验性 GLM-5.3-Flash Metal 构建，请检出 `v1.2.48` (`git checkout v1.2.48`) 并运行 `./maya.sh --backend metal` - 见 [docs/LEGACY_MODELS.md](docs/LEGACY_MODELS.md) 与 [docs/METAL.md](docs/METAL.md)。
- **Intel Arc（预览）：** 一块独立 Arc 显卡（A 系列或 B 系列，8 GB 或更多显存）可在 Windows 或 WSL2 上运行 Inkling 2 Mini、Qwen4-35B-A3B、Mistral 5 Nano，以及实验性的 GLM-5.3-Flash · Maya-XS、Hy4-Flash · Maya-XS 和 DeepSeek V4.1 1214 · Maya-XS / Maya-S。预编译的 `sycl` 包仅适用于 Windows（`--backend sycl` 或自动检测）。在 Linux 或 WSL2 上需从源码构建。源码构建或运行旧版 `v1.2.48` (`--engine legacy --backend intel`) 需要 Intel oneAPI DPC++/C++ 编译器和可选 oneMKL。不支持 Intel 核显 - 见 [docs/INTEL_ARC.md](docs/INTEL_ARC.md)。
- **更新 (`v2.0.0` 已签名 CLI 更新器)：** `v2.0.0` 仅通过命令行更新 (浏览器中的 **Settings › Server Updates** 在 `v2.0.0` 为禁用 / 仅限 CLI)：
  - 在线签名更新：`./maya.sh update --index <signed-index-url-or-path>` (Windows：`START-MAYA.bat update --index <url-or-path>`)。
  - 若保留了上一个 v2 版本，可回滚到该版本：`./maya.sh update --rollback` (Windows：`START-MAYA.bat update --rollback`)。
  - 带签名索引的离线包：`./setup.sh --from <bundle.zip>` (Windows：`START-MAYA.bat setup --from <bundle.zip>`)。
  - 本地模型只要受支持且文件齐全，就可以直接复用。(仅限旧版 `v1.2.48` / `--engine legacy`：**Settings › About and updates** 或 `git pull` 后运行 `./setup.sh`。)
- **已有的本地模型文件：** 在 `v2.0.0` 中，向 `./setup.sh` 或 `./maya.sh install` 传入 `--model-dir /path/to/folder` 即可直接校验并关联权重，无需复制或重复下载。(仅限旧版 `v1.2.48` / `--engine legacy`：`./maya.sh --import-model FOLDER`，跨盘用 `--copy`。)
- **所有选项** (GPU、上下文、已有模型文件夹、远程访问等)：[docs/SETUP.md](docs/SETUP.md)。

> **启动需要几分钟：** 引擎会为专家层锁定大部分空闲内存 (除了约 6 GB 以外的全部)，所以 Maya 运行期间其他程序可用的内存很少。

## <a name="something-went-wrong"></a>出问题了？

在 `v2.0.0` 中，请运行 **`./maya.sh --probe`** 或 **`./maya.sh --bench-export maya-report.json`** (Windows：`START-MAYA.bat --probe` / `--bench-export maya-report.json`) 导出已脱敏的硬件与配置快照。在旧版 `v1.2.48` (`--engine legacy`) 中，运行 `./maya.sh --report` (`START-MAYA.bat --report`) 生成 `maya-report.txt`。把输出附到 [GitHub issue](https://github.com/mw00/MayaEngine/issues) 上；不会自动发送到任何地方。引擎自己的日志是 Maya 文件夹中的 `maya-<model>.log`。

- **构建中止** (源码构建或旧版 `v1.2.48`；"nvcc ... cannot build for these GPUs"、"unsupported GNU version"，或缺少 `cuda_profiler_api.h` / `nvtx3/nvToolsExt.h`)：解决办法见 [docs/SETUP.md](docs/SETUP.md#if-the-build-fails)。
- **很慢，而且固态硬盘一直忙：** 空闲内存不够放专家。关闭一些程序或增加内存。
- **Windows：回答突然慢了好几倍：** 显卡太满，Windows 把显存挪到了内存。请在 **Models** 设置中增大显存预留 (旧版 `v1.2.48` / `--engine legacy`：`START-MAYA.bat --setup --vram-reserve-mib 2048`，[专家池的大小](docs/SETTINGS.md#the-expert-pools-size))。
- **Windows 上的 Strix Halo / Gorgon Halo：其他程序内存不足，或安装程序提示页面文件问题：** 按安装程序打印的大小设置页面文件 ([docs/AMD_MAYA.md](docs/AMD_MAYA.md))。
- **端口 8080 被占用：** Maya 已经在运行，或传入 `--port 8081` (`./maya.sh launch --port 8081` / `./maya.sh serve --port 8081`) 再启动一个。Settings > Port 可以永久修改端口。

## <a name="support"></a>支持

Project Maya 免费且开源。每个版本在发布前都会在我们自己的 NVIDIA 和 AMD 机器上测试 (Mac 支持目前只在 GitHub 的虚拟 Mac 上测试)，赞助用于购买这些测试硬件 (当前目标：50 位月度赞助者，用于购置一台真正的 Mac 和新的 GPU，让 Maya 在更多硬件上运行良好)、制作新的量化版本和模型，以及更快地修复问题。如果 Maya 帮你省下了云服务账单，请考虑拿出其中的一小部分来赞助 - 谢谢！

<p align="center"><a href="https://github.com/sponsors/mw00"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-ea4aaa?logo=githubsponsors&logoColor=white&style=for-the-badge" alt="Sponsor on GitHub" height="40"></a>
<a href="https://buymeacoffee.com/peasantsmith"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=black&style=for-the-badge" alt="Buy Me A Coffee" height="32"></a><br>
<b>Maya 对所有人免费开放。成为赞助者能帮助它一直走下去，也用于购买每个版本测试所用的硬件。谢谢！</b></p>
<p align="center">
<img src="https://cdn.simpleicons.org/dash/008DE4" alt="Dash" title="Dash" height="20" align="top"> <code>Xqp3JtJhCoRvGt8TXpyvS9qvukFGp5EPqd</code><br>
<img src="https://cdn.simpleicons.org/bitcoin/F7931A" alt="Bitcoin" title="Bitcoin" height="20" align="top"> <code>3BCPYKcCSm4VdjUiRPbxGatqCP9h3bo61f</code><br>
<img src="https://cdn.simpleicons.org/ethereum/627EEA" alt="Ethereum" title="Ethereum" height="20" align="top"> <code>0xE083E8e8eAb2E899F84c4488A0B6a8e522841Cc2</code>
</p>

如需按需量化或定制 MayaEngine 构建等可选付费服务，请访问 [mayaengine.dev/services](https://mayaengine.dev/services)。

欢迎提交速度报告、错误报告和 pull request：[CONTRIBUTING.md](CONTRIBUTING.md) 说明了最有帮助的方式。

## <a name="credits-and-license"></a>致谢与许可证

- **人员：** Project Maya 由 Peasant Smith ([@mw00](https://github.com/mw00)、[X](https://x.com/PeasantSmith)) 创建并主导，他拥有该项目、其名称和 Maya 模型。[@needmorevram](https://github.com/needmorevram) ([X](https://x.com/needmorevram)) 是共同维护者，贡献了主要功能：DFlash2 草稿、EXL3 支持、KV 流式传输、会话检查点、层拆分搜索、专家画像和 CPU 专家内核，以及为 DeepSeek 贡献的 3.5 位 EXL3 选项、4 / 8 块 GPU 上的张量并行和多线程的专家缓存交换 (#276)。同时感谢所有贡献代码和速度报告的人 ([贡献者](https://github.com/mw00/MayaEngine/graphs/contributors))。
- **基于 [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT License，Copyright (c) 2023-2026 The ggml authors)：量化格式、CPU 点积以及提示处理路径的 MMQ 内核，均由固定的提交构建 (`third_party/ggml/LICENSE`)。
- **EXL3 支持**遵循 [exllamav3](https://github.com/turboderp-org/exllamav3) 的格式、码本、CPU 专家内核和分块的张量核心解码 (MIT License，Copyright (c) 2025 Turboderp；`third_party/exllamav3/LICENSE`)。**DFlash2 草稿模型的前向计算**遵循 [beellama.cpp](https://github.com/Anbeeld/beellama.cpp) 的实现 (MIT License，Copyright (c) 2023-2026 The ggml authors、Anbeeld；`third_party/beellama.cpp/LICENSE`)。
- 模型：[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) 来自 zai-org (MIT)；Maya 的量化版本和图片编码器文件由 zai-org 公开发布的权重制作，沿用其许可证。[Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) 来自 Mistral AI (Mistral 5 Ecosystem Open-Weight License)；Maya 的量化版本和视觉文件由 Mistral AI 公开发布的权重制作，沿用其许可证。[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) 来自 DeepSeek (MIT)；Maya 的量化版本、其 n-gram 表、草稿模型和视觉塔由 DeepSeek 公开发布的权重制作，沿用其许可证；其他 1214 GGUF 选项来自 [unsloth](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF)。[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) 来自 DeepSeek (MIT)；Maya 的量化版本、其 Engram 表和草稿模型由 DeepSeek 公开发布的权重制作，沿用其许可证；视觉塔来自 DeepSeek 的检查点，GGUF 选项来自 [unsloth 的 GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF)，EXL3 选项来自 turboderp ([2.25 bpw](https://huggingface.co/turboderp/DeepSeek-V4.1-Flash-1017-exl3/tree/2.25bpw)) 和 LibertAIDAI ([2.9](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw) 和 [3.5 bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw))。可选的 DFlash2 草稿模型 ([GLM-5.3-Flash-DFlash2-GGUF](https://huggingface.co/Anbeeld/GLM-5.3-Flash-DFlash2-GGUF)，作者 Anbeeld) 采用 CC BY-NC-ND 4.0，仅限非商业使用，只有在你选择时才会下载。
- 仪表盘的字体：Outfit (SIL Open Font License 1.1，`maya_app/web/fonts/OFL.txt`)；图标：[Lucide](https://lucide.dev) (ISC License，`maya_app/web/LICENSE.lucide.txt`)；UI 库：[Preact](https://preactjs.com) (MIT License) 和 [htm](https://github.com/developit/htm) (Apache License 2.0)，连同它们的声明一起打包在 `maya_app/web/preact.js` 中。
- **许可证划分：** **MayaEngine (`maya-core/`, `models/`)** 采用 **[Apache License, Version 2.0](maya-core/LICENSE)** (`Apache-2.0`)，附带 [NOTICE](NOTICE) 和 [TRADEMARKS.md](TRADEMARKS.md)。应用程序 (`maya_app/`)、公开 C ABI SDK 头文件 (不含 `maya_gpu.h`)、Web 界面、打包脚本和通用工具采用 **[MIT License](LICENSE)**。完整路径与第三方声明见 [LICENSES.md](LICENSES.md)。

---

*本译文仅供参考。英文版 [README.md](README.md) 为准，且可能比本译文更新。*
