<p align="center"><a href="README.md">English</a> | <a href="README.ja.md">日本語</a> | <a href="README.zh-CN.md">简体中文</a> | Português</p>

<p align="center"><img src="assets/maya-logo.png" width="128" alt="Logo do Maya"></p>

<h1 align="center">Project Maya</h1>

<p align="center"><b>Rode grandes modelos de linguagem no seu próprio hardware.</b><br>
Converse no navegador ou conecte suas ferramentas pelas APIs da OpenAI e da Anthropic.<br>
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

<p align="center">Criado e liderado por <b>Peasant Smith</b> (<a href="https://github.com/mw00">@mw00</a>), com a manutenção compartilhada de <b><a href="https://github.com/needmorevram">@needmorevram</a></b></p>

<p align="center"><a href="https://github.com/sponsors/mw00"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-ea4aaa?logo=githubsponsors&logoColor=white&style=for-the-badge" alt="Sponsor on GitHub" height="40"></a>
<a href="https://buymeacoffee.com/peasantsmith"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=black&style=for-the-badge" alt="Buy Me A Coffee" height="32"></a><br>
<sub>O Project Maya é gratuito. Se ele roda bem no seu PC, patrocinar ajuda a pagar o hardware de testes e o trabalho no projeto.</sub></p>

O Maya executa inferência localmente. Dependendo do modelo, pode usar memória da GPU, RAM do sistema e um SSD NVMe rápido, com suporte a NVIDIA (de 1 a 16 GPUs), AMD, Intel Arc (prévia), Windows e suporte experimental para Apple Silicon. Clientes remotos e ferramentas externas opcionais podem enviar dados para fora do seu PC.

- **Velocidade:** usuários mediram o GLM-5.3-Flash a 81 tokens/s em uma RTX PRO 6000 e 148,6 tokens/s em duas RTX 5090 mais uma RTX 4090 de 48 GB com DFlash2. [Veja as configurações](#qual-é-a-velocidade).
- **Perto do original:** as quantizações próprias do Maya do GLM-5.3-Flash mantêm 97,7-99,2% da precisão zero-shot do modelo FP8; o DeepSeek V4.1 (1017) · Maya-S escolhe o mesmo próximo token que o original 92,6% das vezes, e o MiniMax M3.1 · Maya-S 87,6% (a média das suas categorias).
- **APIs e ferramentas:** APIs compatíveis com OpenAI e Anthropic com chamadas de ferramentas, prontas para agentes de programação.
- **Requisições simultâneas:** configurações compatíveis atendem até 8 requisições ao mesmo tempo. [Consulte as opções](docs/FLAGS.md).
- **Interface integrada:** chat no navegador, Monitor ao vivo, níveis de raciocínio, página Models, botão Turbo e instalação com um só comando (os recursos variam por modelo e backend).

Os motores Qwen4 e Mistral 5 Nano usam a **Project Maya Attribution License 1.0** ([LICENSES.md](LICENSES.md)).

*Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya*

*Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya*

## Início rápido

No Linux, execute os comandos abaixo. No Windows, clone o repositório e execute `START-MAYA.bat` na pasta do projeto. A instalação pergunta antes de baixar os arquivos do modelo. Quando o servidor estiver pronto, abra `http://127.0.0.1:8080`.

```sh
git clone https://github.com/mw00/project-maya.git && cd project-maya
./setup.sh
```

Mais em [Instalação](#instalação) · Toda a documentação: [docs/README.md](docs/README.md)

## <a name="the-models"></a><a name="deepseek-v41-flash-1017-new"></a><a name="minimax-m31-flash-new"></a>Escolha seu modelo

Comece pelos arquivos próprios do Maya quando disponíveis. A instalação recomenda um tamanho para o seu PC. XS, S, M e L são os níveis comuns; o FITQ e alguns outros arquivos usam nomes diferentes.

Os tamanhos incluem as tabelas n-gram obrigatórias. Reserve espaço extra para os arquivos de visão e drafters. Os limites de contexto dependem do hardware.

[Veja o que cabe no seu PC](https://mayaengine.dev/planner/) (modelos selecionados) ou consulte [RAM e VRAM](docs/MEMORY.md) e [detalhes dos modelos](docs/MODELS.md). Para escolher um arquivo específico, execute `./setup.sh --setup --model glm-maya-s24`.

<details><summary><b>DeepSeek-V4.1-Flash-1214</b> · 748 B · a partir de 283 GB · até 1M · imagens</summary>

[deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · NVIDIA, AMD e Intel Arc (prévia, apenas XS/S). Os tamanhos incluem as tabelas Engram (n-gram), que ficam no NVMe.

| Quantização e ID da instalação | Tamanho | Notas |
| --- | ---: | --- |
| **[Maya-XS](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF)** (recomendado) · `deepseek-1214-maya-xs` | 283 GB | ~121 GB residentes (~128 GB de RAM + VRAM recomendados); prévia Intel Arc |
| **[Maya-S](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF)** · `deepseek-1214-maya-s` | 316 GB | ~154 GB residentes (~192 GB de RAM + VRAM recomendados); prévia Intel Arc |
| **[Maya-M](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF)** · `deepseek-1214-maya-m` | 338 GB | ~177 GB residentes (~224 GB de RAM + VRAM recomendados) |
| Unsloth `UD-Q4_K_XL` / `UD-Q8_K_XL` | 459-467 GB | `deepseek-1214-ud-q4_k_xl`, `deepseek-1214-ud-q8_k_xl` (com tabelas do Maya, drafter e visão) |

Também na instalação: quantizações LibertAIDAI EXL3 (`deepseek-1214-exl3-2.9bpw`, `deepseek-1214-exl3-3.5bpw`). Mais em [docs/MODELS.md](docs/MODELS.md) e [docs/INTEL_ARC.md](docs/INTEL_ARC.md).

</details>

<details><summary><b>DeepSeek-V4.1-Flash-1017</b> · 748 B · a partir de 277 GB · até 1M · imagens</summary>

[deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) · NVIDIA e AMD. Os tamanhos incluem as tabelas Engram (n-gram), que ficam no NVMe.

| Quantização e ID da instalação | Tamanho | Notas |
| --- | ---: | --- |
| **Maya-S** · `deepseek-maya-s` | 340 GB | 224 GB de RAM + VRAM recomendados; sistemas menores podem ler especialistas do NVMe |
| **Maya-XS (v2)** · `deepseek-maya-xs` | 277 GB | 128 GB de RAM + VRAM recomendados |

Também na instalação: turboderp EXL3 2.25 bpw (`--model DeepSeek-V4.1-Flash-1017 --ds4-quant exl3-2.25`). Mais em [docs/MODELS.md](docs/MODELS.md).

</details>

<details><summary><b>GLM-5.3</b> · 744 B · a partir de 170,0 GB · até 1M · só texto</summary>

[zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) · 40 B ativos · NVIDIA (V100+) e AMD ([detalhes](docs/GLM53.md)).

| Quantização e ID da instalação | Tamanho | Notas |
| --- | ---: | --- |
| **[Maya-XS](https://huggingface.co/peasantsmith/GLM-5.3-Maya-GGUF)** (recomendado) · `glm-5.3-maya-xs` | 170,0 GB | Modelo inteiro em um pool de memória de 192 GB (VRAM + RAM) |
| Unsloth `UD-IQ2_M` · `GLM-5.3-UD-IQ2_M` | 238,6 GB | Maiores pools de memória; mais próximo do original |

</details>

<details><summary><b>Inkling 2 Small</b> · 594 B · a partir de 129,7 GB · até 1M · imagens</summary>

[thinkingmachines/Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) · ~17 B ativos · até 8 GPUs NVIDIA no Linux (1 no Windows), AMD Radeon (12 GB+) ou Ryzen AI Max de 192 GB no Linux. Reserve ~3,4 GB extras para o drafter MTP ([docs/INKLING2.md](docs/INKLING2.md)).

| Quantização e ID da instalação | Tamanho | Notas |
| --- | ---: | --- |
| **[IQ2_XXS-mix](https://huggingface.co/peasantsmith/Inkling-2-Small-GGUF)** (recomendado onde cabe) · `inkling-2-small-iq2_xxs-mix` | 150 GB | ~143 GB residentes (~160 GB de RAM + VRAM recomendados) |
| **[IQ1_S-mix](https://huggingface.co/peasantsmith/Inkling-2-Small-GGUF)** · `inkling-2-small-iq1_s-mix` | 129,7 GB | ~140 GB de RAM + VRAM recomendados; mesmo drafter e imagens |

</details>

<details><summary><b>MiniMax-M3.1-Flash</b> · 428 B · a partir de 93 GB · até 1M · imagens</summary>

[MiniMaxAI/MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash) · 23 B ativos · NVIDIA e AMD (compilação manual experimental [Metal](docs/METAL.md) em separado). Reserve ~4 GB para os arquivos de visão e drafter.

| Quantização e ID da instalação | Tamanho | Notas |
| --- | ---: | --- |
| **Maya-XS** (recomendado) · `minimax-maya-xs` | 93 GB | 128 GB de RAM + VRAM recomendados |
| **Maya-S** (recomendado) · `minimax-maya-s` | 122 GB | 160 GB de RAM + VRAM recomendados; mais próximo do original |

Também na instalação: Mia-AiLab EXL3 (`--model MiniMax-M3.1-Flash --mm3-quant exl3`, 197 GB; a instalação pode preferir EXL3 em máquinas muito grandes). Mais em [docs/MODELS.md](docs/MODELS.md).

</details>

<details><summary><b>GLM-5.3-Flash</b> · 321 B · a partir de 73,4 GB · até 1M · imagens</summary>

[zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) · 18 B ativos · NVIDIA (V100 / RTX 20+), AMD, Windows, Intel Arc (prévia, apenas XS, só texto) e Apple Silicon (experimental).

| Quantização e ID da instalação | Tamanho | Notas |
| --- | ---: | --- |
| **Maya-S** (recomendado) · `glm-maya-s` | 96,5 GB | Pools de memória menores (RAM + VRAM) |
| **Maya-S24** · `glm-maya-s24` | 94,7 GB | Placas de 24 GB ou menos: ~1,5 GB a mais de VRAM para especialistas |
| **Maya-XS** · `glm-maya-xs` | 73,4 GB | 64 GB de RAM + placa de 24 GB, contexto de 128K; prévia Intel Arc (só texto) |
| **Maya-M** · `glm-maya-m` | 116 GB | Pools de memória maiores; voltado a chamadas de ferramentas e código front-end |
| **Maya-M-Derisked** · `glm-maya-m-derisked` | 116 GB | Maya-M com edição de pesos de [Blackfrost_AI](https://x.com/Blackfrost_AI); experimental |
| **Maya-L** · `glm-maya-l` | 156,3 GB | Maiores pools de memória; mais próximo do original |

Também na instalação: quantizações turboderp EXL3 (`EXL3-3.05bpw`, `EXL3-4.05bpw`). Mais em [docs/MODELS.md](docs/MODELS.md).

</details>

<details><summary><b>Hy4-Flash</b> · 220 B · a partir de 108,2 GB · até 1M · imagens</summary>

[tencent/Hy4-flash](https://huggingface.co/tencent/Hy4-flash) · NVIDIA e AMD têm suporte a imagens (AMD no Windows é experimental). A prévia Intel Arc é só texto. Todos os tamanhos compartilham uma tabela n-gram de 63,4 GB no NVMe.

| Quantização e ID da instalação | Tamanho | Notas |
| --- | ---: | --- |
| **Maya-XS** · `hy4-flash-maya-xs` | 108,2 GB (44,8 + tabela) | ~56-64 GB de RAM + VRAM (placas a partir de 8 GB) |
| **Maya-S** · `hy4-flash-maya-s` | 116,4 GB (53,0 + tabela) | ~68-80 GB de RAM + VRAM (placas a partir de 12 GB) |
| **Maya-M** · `hy4-flash-maya-m` | 131,8 GB (68,4 + tabela) | ~80-96 GB de RAM + VRAM (placas a partir de 12 GB) |
| **Maya-L** · `hy4-flash-maya-l` | 152,9 GB (89,5 + tabela) | ~104-128 GB de RAM + VRAM (placas a partir de 12 GB) |

Também na instalação: o próprio Q4_K_M da Tencent (AngelSlim GGUF) com drafting MTP em NVIDIA RTX 30 / A100+ no Linux (`./maya.sh --setup --model hy4-flash-q4_k_m`, [configurações](docs/SETTINGS.md#hy4-flash)).

</details>

<details><summary><b>Qwen-3.8-Flash-Next</b> · 180 B · a partir de 80 GB · até 256K · imagens</summary>

NVIDIA e AMD. [Configurações](docs/SETTINGS.md#qwen-38-flash-next-cyber-frost)

| Quantização e ID da instalação | Tamanho | RAM + VRAM recomendadas |
| --- | ---: | ---: |
| **CYBER-FROST Q5_K_M** (fine-tune recomendado) · `cyber-frost` | 113 GB | 96 GB |
| Unsloth `UD-IQ2_XS` (modelo base) · `qwen-ud-iq2_xs` | 80 GB | 64 GB |

</details>

<details><summary><b>Ling-3.2-air</b> · 128 B · a partir de 36,9 GB · até 256K · imagens</summary>

[inclusionAI/Ling-3.2-air](https://huggingface.co/inclusionAI/Ling-3.2-air) · 512 especialistas/camada (8 ativos) · raciocínio ligado/desligado, chamadas de ferramentas, drafting MTP · NVIDIA (V100 / RTX 20+, Linux/Windows), AMD RDNA 2/3/3.5/4 ou Ryzen AI Max no Linux ([docs/LING.md](docs/LING.md)).

| Quantização e ID da instalação | Tamanho | Notas |
| --- | ---: | --- |
| **[Maya-S](https://huggingface.co/peasantsmith/Ling-3.2-air-Maya-GGUF)** · `ling-3.2-air-maya-s` | 36,9 GB | 48 GB de RAM + VRAM recomendados em 256K (especialistas extras rodam na CPU) |
| **Maya-M** · `ling-3.2-air-maya-m` | 46,0 GB | 56 GB de RAM + VRAM recomendados em 256K |
| **Maya-L** · `ling-3.2-air-maya-l` | 59,2 GB | 68 GB de RAM + VRAM recomendados em 256K; mais próximo do original |

</details>

<details><summary><b>Mistral 5 Nano</b> · 95 B · a partir de 28,4 GB · até 1M · imagens</summary>

[mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · 7 B ativos · drafter MTP integrado, imagens sob demanda, ablação de recusa opcional · NVIDIA, AMD e Intel Arc (Windows e Linux).

| Quantização e ID da instalação | Tamanho | Notas |
| --- | ---: | --- |
| **[Maya-L](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF)** (sem perdas, recomendado onde cabe) · `nemochonk-maya-l` | 60,0 GB (+ 3,3 GB visão) | Pesos originais: 2-3x GPUs de 32 GB, Halo de 96-192 GB, Radeon de 24 GB + RAM ou Intel Arc (12 GB + RAM/SSD) |
| **[Maya-M](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF)** (IQ3_S) · `nemochonk-maya-m` | 45,9 GB (+ 3,3 GB visão) | ~56-64 GB de RAM + VRAM, duas GPUs de 24-32 GB ou APU de 64-96 GB (KL 0,0197 vs Maya-L) |
| **[Maya-S](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF)** (IQ2_M) · `nemochonk-maya-s` | 38,6 GB (+ 3,3 GB visão) | ~48-56 GB de RAM + VRAM (KL 0,0444 vs Maya-L) |
| **[Maya-XS](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF)** (IQ2_XXS, GPUs de 8 GB) · `nemochonk-maya-xs` | 28,4 GB (+ 3,3 GB visão) | ~40 GB de RAM + VRAM recomendados (GPU de 8 GB + 32 GB de RAM; também roda em 8 GB + 24 GB com >= 20 GB livres; KL 0,1172 vs Maya-L) |

</details>

<details><summary><b>Qwen4-35B-A3B</b> · 35 B · a partir de 21,3 GB · até 1M · imagens</summary>

[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) · 3 B ativos · NVIDIA, AMD (Linux), Intel Arc (prévia, só texto) e CPU · drafting MTP e n-gram · divisão de camadas entre múltiplas GPUs.

| Quantização e ID da instalação | Tamanho | Notas |
| --- | ---: | --- |
| **[FITQ 4.0 bpw](https://huggingface.co/peasantsmith/Qwen4-35B-A3B-FITQ)** (recomendado) · `qwen4-fitq-4.0bpw` | 30,2 GB (incl. tabela de 10,6 GB) | Arquivo único com drafter; cabe em uma GPU de 24 GB com a tabela no host ([docs/qwen4moe/FITQ.md](docs/qwen4moe/FITQ.md)) |
| [GGUFs da Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · ex. `qwen4-ud-q4_k_xl` | 21,3 GB a 62,3 GB | 22 opções de `UD-IQ1_S` a `UD-Q8_K_XL` (`UD-Q4_K_XL` tem 36,2 GB) |
| [GGUFs ISTA-DASLab GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · ex. `qwen4-gsq-rco-iq2_s` | 35,2-38,4 GB (incl. tabela de 21,8 GB) | `GSQ-RCO-IQ2_S`, `Q2_K_XL`, `IQ3_XXS`, `IQ3_S` junto com a tabela n-gram Q8_0 do Maya |

</details>

<details><summary><b>Inkling 2 Mini</b> · 26 B · 17,6 GB · até 1M · imagens</summary>

[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · NVIDIA (V100 / RTX 20+, 8 GB+, até 8 GPUs), AMD Radeon (12 GB+) e Halo no Linux, Intel Arc (prévia, só texto) ([docs/INKLING2.md](docs/INKLING2.md)).

| Quantização e ID da instalação | Tamanho | Notas |
| --- | ---: | --- |
| **[Maya-L](https://huggingface.co/peasantsmith/Inkling-2-Mini-Maya-GGUF)** (recomendado) · `inkling-2-mini-maya-l` | 17,6 GB | Placas a partir de 8 GB (especialistas extras na RAM); modelo inteiro na VRAM a partir de 24 GB, conforme o contexto |
| Unsloth `UD-Q4_K_XL` · `inkling-2-mini-ud-q4_k_xl` | 17,6 GB | Instalações anteriores à v1.1.82 o mantêm; selecionável pelo nome |

</details>

## Qualidade

Medida a partir dos pesos divulgados de cada modelo em comparação com o original (mais no cartão de cada modelo no [Hugging Face](https://huggingface.co/peasantsmith)):

- **DeepSeek V4.1 (1017) · Maya-S:** 92,6% mesmo próximo token que o original.
- **MiniMax M3.1 · Maya-S:** 87,6% mesmo próximo token (média entre categorias).
- **GLM-5.3-Flash · quantizações Maya:** 97,7-99,2% da precisão zero-shot do FP8; 83-90% mesmo próximo token (Maya-L: 99,2%, 90%) - [MAYA-S](bench/results/MAYA-S.md), [MAYA-S24](bench/results/MAYA-S24.md), [MAYA-M](bench/results/MAYA-M.md), [MAYA-L](bench/results/MAYA-L.md).
- **Hy4-Flash · quantizações Maya:** 88,5% (Maya-XS) a 96,6% (Maya-L) mesmo próximo token; divergência KL de 0,16 até 0,012 - [cartão do modelo](https://huggingface.co/peasantsmith/Hy4-Flash-Maya-GGUF).
- **Ling-3.2-air · quantizações Maya:** 88,1% (Maya-S), 91,1% (Maya-M) e 93,8% (Maya-L) mesmo próximo token.
- **Mistral 5 Nano · quantizações Maya:** o Maya-L mantém os pesos originais; a divergência KL vs Maya-L é de 0,0197 (Maya-M), 0,0444 (Maya-S) e 0,1172 (Maya-XS) - [cartão do modelo](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF).

## Qual é a velocidade?

Usuários e mantenedores mediram essas velocidades nas próprias máquinas. O benchmark padrão mede três respostas de 256 tokens e leituras de prompt em 2K e 8K. As tabelas mostram 8K, salvo indicação em contrário. Os resultados variam conforme o contexto, o drafting, a concorrência e alterações locais.

Para compartilhar um resultado, execute `./maya.sh --bench` e depois `./maya.sh --report`. Revise o relatório antes de anexá-lo a uma [issue no GitHub](https://github.com/mw00/project-maya/issues).

[Filtre os resultados de velocidade por GPU, modelo e quantização](https://mayaengine.dev/benchmarks/).

<details><summary><b>Benchmarks de velocidade do DeepSeek-V4.1-Flash</b></summary>

| Máquina | Modelo | Decodificação (escrevendo a resposta) | Prefill (lendo o seu prompt) | Versão | Por |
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

<details><summary><b>Benchmarks de velocidade do MiniMax-M3.1-Flash</b></summary>

| Máquina | Modelo | Decodificação (escrevendo a resposta) | Prefill (lendo o seu prompt) | Versão | Por |
| --- | --- | ---: | ---: | --- | --- |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 253 GB RAM, Windows 11 | Maya-XS, 256K context, DSpark, refusal ablation on | **78.4 tokens/s** | 1186 tokens/s (1332 at 2K) | v1.1.64 | @Andrey0710 (#1005) |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 253 GB RAM, Windows 11 | Maya-S, 256K context, DSpark | **48.6 tokens/s** | 757 tokens/s | v1.1.43 | @Andrey0710 (#738) |
| **RTX 3090 24 GB + 8x RTX 5060 Ti 16 GB** (PCIe 3.0 x8 each), 183 GB RAM | EXL3 3.5 bpw, tensor parallel 4 + DSpark, 8K context | 38.2 tokens/s (code), 32.4 (prose) | - | v1.1.27 + #477 | @needmorevram (#477) |
| **1x L40S 48 GB** (vGPU), Xeon Platinum 8580 (a VM, 32 vCPUs), 504 GB RAM | Maya-S / EXL3 3.55 bpw, 256K context | 23.4 / 16.7 tokens/s | 332 / 273 tokens/s (158K) | v1.1.32 | @talisp (#577) |
| **2x RTX 3090 24 GB** (power-capped at 230 W), EPYC 7543 (a VM, 32 vCPUs), 224 GB RAM | Maya-S, 200K context, DSpark | 22.0 tokens/s (code), 18.4 (prose) | 163 tokens/s (10K) | v1.1.30 | @noonghunna (#549) |
| **AMD Radeon 8065S** (Ryzen AI Max+ PRO 495, 192 GB, 160 GB of it for the GPU), Windows 11 | Maya-S, 128K context, DSpark | 21.0 tokens/s | 139 tokens/s | v1.1.37 | @tobitege (#663) |
| **2x Tesla V100 16 GB** (PCIe 3.0 x16), 2x Xeon E5-2696 v4, 128 GB DDR3-1866 | Maya-XS, 256K context, DSpark | 14.5 tokens/s | 254 tokens/s | v1.1.51 | @c200762620-max (#816) |

</details>

<details><summary><b>Benchmarks de velocidade do GLM-5.3-Flash</b></summary>

| Máquina | Modelo | Decodificação (escrevendo a resposta) | Prefill (lendo o seu prompt) | Versão | Por |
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

<details><summary><b>Benchmarks de velocidade do Hy4-Flash</b></summary>

| Máquina | Modelo | Decodificação (escrevendo a resposta) | Prefill (lendo o seu prompt) | Versão | Por |
| --- | --- | ---: | ---: | --- | --- |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16 cada), 2x Xeon Gold 6138, 183 GB de RAM | Maya-XS / Maya-S, contexto de 32K, drafting MTP | **88,7 / 84,2 tokens/s** | 1607 / 1566 tokens/s | v1.1.68 | mantenedor |
| **3x RX 7900 XTX 24 GB** (PCIe 3.0 x8/x16/x8), i9-10980XE, 188 GB de RAM, Linux | Maya-S, contexto de 32K, tensor parallel em 3 GPUs | 43,9-48,2 tokens/s | 1053 tokens/s | v1.1.68 | @Antero128 (#1055) |
| **RTX 5090 32 GB** (PCIe 5.0 x16) + **RTX 4090 24 GB** (PCIe 4.0 x4 riser), Core i7-13700K, 153 GB RAM, Linux | Maya-L, 1M context, MTP drafting | 24.2 tokens/s | 376 tokens/s (212 at 2K) | v1.1.71 | @CDC6600 (#1110) |
| **RTX 4090 24 GB** (PCIe 4.0 x16), Ryzen 5 5600X, 128 GB RAM, Linux | Maya-L, 32K context | 23 tokens/s | 420 tokens/s | v1.1.71 | @lodos2005 (#1101) |
| **Tesla V100 32 GB** (PCIe 3.0 x16), Ryzen 9 7950X, 62 GB DDR5, Linux | Maya-S, 32K context, DFly2 drafting | 57.7 tokens/s | 582 tokens/s (402 at 2K) | v1.1.85 | @merbanan (#1297) |

</details>

<details><summary><b>Benchmarks de velocidade do Qwen-3.8-Flash-Next (CYBER-FROST)</b></summary>

| Máquina | Modelo | Decodificação (escrevendo a resposta) | Prefill (lendo o seu prompt) | Versão | Por |
| --- | --- | ---: | ---: | --- | --- |
| **Radeon AI PRO R9700 32 GB** (gfx1201, in a KVM VM), Ryzen 9 7900 (20 vCPU), 128 GB RAM | Q5_K_M, 256K context | 31.7 tokens/s | 734 tokens/s (526 at 2K) | v1.1.70 | @paq85 (#1093) |

</details>

<details><summary><b>Benchmarks de velocidade do Ling-3.2-air</b></summary>

| Máquina | Modelo | Decodificação (escrevendo a resposta) | Prefill (lendo o seu prompt) | Versão | Por |
| --- | --- | ---: | ---: | --- | --- |
| **Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-S, MTP drafting, FP16 cache | 107.8 tokens/s | 1823 tokens/s (1875 at 2K) | v1.1.82 | maintainer |
| **3x Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-S, MTP drafting, FP16 cache | 124.7 tokens/s | 3561 tokens/s (1908 at 2K) | v1.1.82 | maintainer |
| **2x Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-M, MTP drafting, FP16 cache | 125.5 tokens/s | 2834 tokens/s (1888 at 2K) | v1.1.82 | maintainer |
| **3x Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-M, MTP drafting, FP16 cache | 124.1 tokens/s | 3498 tokens/s (1893 at 2K) | v1.1.82 | maintainer |
| **3x Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-L, MTP drafting, FP16 cache | 127.8 tokens/s | 3383 tokens/s (1810 at 2K) | v1.1.82 | maintainer |

Em uma placa, parte dos especialistas do Maya-S roda a partir da RAM.

</details>

<details><summary><b>Benchmarks de velocidade do Mistral 5 Nano</b></summary>

| Máquina | Modelo | Decodificação (escrevendo a resposta) | Prefill (lendo o seu prompt) | Versão | Por |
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

O drafting MTP integrado vem ligado por padrão; os números em plain são com o drafting desligado. Em configurações de GPU única (RX 7900 XTX, 1x V100, Intel Arc), os especialistas além da VRAM rodam a partir da RAM.

</details>

<details><summary><b>Benchmarks de velocidade do Qwen4-35B-A3B</b></summary>

| Máquina | Modelo | Decodificação (escrevendo a resposta) | Prefill (lendo o seu prompt) | Versão | Por |
| --- | --- | ---: | ---: | --- | --- |
| **1x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, contexto de 32K, KV de 8 bits, drafting desligado | **94.6 tokens/s** (+4.8% vs v1.2.5) | 1,655 tokens/s (+11.3%; 1,926 em 2K, +13.6%) | v1.2.6 | mantenedor |
| **1x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, contexto de 32K, KV de 8 bits, drafting MTP (`--mtp`) | **124.1 tokens/s** (+22.0% vs v1.2.5) | 1,586 tokens/s (+12.4%; 1,860 em 2K, +14.7%) | v1.2.6 | mantenedor |
| **2x Tesla V100 32 GB** (PCIe 3.0 x16, divisão de camadas `auto`), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, contexto de 32K, KV de 8 bits, drafting desligado | **94.0 tokens/s** (+4.1% vs v1.2.5 1x) | 2,138 tokens/s (+43.7%; 2,073 em 2K, +22.2%) | v1.2.6 | mantenedor |
| **2x Tesla V100 32 GB** (PCIe 3.0 x16, divisão de camadas `auto`), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, contexto de 32K, KV de 8 bits, drafting MTP (`--mtp`) | **124.1 tokens/s** (+22.0% vs v1.2.5 1x) | 2,054 tokens/s (+45.6%; 1,979 em 2K, +22.0%) | v1.2.6 | mantenedor |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16, divisão de camadas `auto`), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, contexto de 32K, KV de 8 bits, drafting desligado | **92.7 tokens/s** (+2.7% vs v1.2.5 1x) | **2,633 tokens/s** (+76.9%; 2,324 em 2K, +37.0%) | v1.2.6 | mantenedor |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16, divisão de camadas `auto`), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, contexto de 32K, KV de 8 bits, drafting MTP (`--mtp`) | **123.7 tokens/s** (+21.6% vs v1.2.5 1x) | 2,569 tokens/s (+82.1%; 2,256 em 2K, +39.1%) | v1.2.6 | mantenedor |
| **AMD Radeon 8065S** (Ryzen AI Max+ PRO 495, 192 GB unificados, 160 GB para a GPU, Gorgon Halo), Linux | unsloth UD-IQ1_S, contexto de 32K, KV de 8 bits, drafting desligado | 70.7 tokens/s (+25.0% vs v1.2.5) | **1,777 tokens/s** (+92.7%; 1,907 em 2K, +79.3%) | v1.2.6 | mantenedor |
| **AMD Radeon 8065S** (Ryzen AI Max+ PRO 495, 192 GB unificados, 160 GB para a GPU, Gorgon Halo), Linux | unsloth UD-IQ1_S, contexto de 32K, KV de 8 bits, drafting MTP (`--mtp`) | **106.0 tokens/s** (+38.8% vs v1.2.5) | 1,677 tokens/s (+89.8%; 1,809 em 2K, +76.7%) | v1.2.6 | mantenedor |
| **Intel Arc B580 12 GB**, Core i5-12600T, 64 GB RAM, Windows 11 | unsloth UD-IQ1_S, contexto de 32K, KV de 8 bits, drafting desligado (padrão) | **74.2 tokens/s** (+38.2% vs v1.2.5) | **1,123 tokens/s** (+118.2%; 1,243 em 2K, +78.0%) | v1.2.6 | mantenedor |
| **1x RX 7900 XTX 24 GB** (gfx1100, ROCm 10.1), Ryzen 7 5700X, 31 GB RAM, CachyOS Linux | FITQ 4.0 bpw, contexto de 262K, KV de 8 bits, MTP + lookup | **139.0 tokens/s** | **5,519 tokens/s** (3,365 em 2K) | v1.2.14 | @brocasm (#1697) |
| **2x Quadro RTX 5000 16 GB** (Turing, PCIe 3.0 x16 cada), Xeon W-2133, 94 GB RAM, Linux | FITQ 4.0 bpw, contexto de 128K, KV de 8 bits, MTP + lookup | **101.3 tokens/s** | 2,158 tokens/s (1,952 em 2K) | v1.2.11 + patches locais | @arpleasa (#1670) |
| **2x Intel Arc PRO B70 32 GB** (64 GB VRAM), EPYC 7443P, 448 GB DDR, Ubuntu 26.04.1 LTS | FITQ 4.0 bpw, contexto de 512K | **100.9 tokens/s** | 2,258 tokens/s (2,304 em 2K) | v1.2.12 | @vikcious (#1680) |
| **1x A100 80 GB**, Intel Xeon (Sapphire Rapids), 256 GiB RAM, RHEL 10 | FITQ 4.0 bpw, contexto de 512K | **302.0 tokens/s** | 7,694 tokens/s (8,562 em 2K) | v1.2.15 | @rorait (#1714) |
| **3x Tesla P100 16 GB**, 2x Xeon Gold 6240, 256 GB RAM, Ubuntu 24 | FITQ 4.0 bpw, MTP, contexto de 128K, KV de 8 bits | 56.3 tokens/s | 219 tokens/s (118 em 2K) | v1.2.22 | @uris-code1 (#1826) |
| **Quadro P5200 16 GB** (Pascal, notebook: HP ZBook 17 G5, PCIe 3.0 x16), Core i7-8850H, 64 GB DDR4-2667, Windows 11 | FITQ 4.0 bpw, contexto de 64K, KV de 8 bits, greedy, raciocínio desligado | 31.2 tokens/s | 511 tokens/s (585 em 2K) | v1.2.12 + #1685 | @Haukr777 (#1686) |
| **1x Quadro P4000 8 GB** (Pascal, PCIe 3.0 x8), Xeon W-2133, 94 GB RAM, Linux | FITQ 4.0 bpw, contexto de 128K, KV de 8 bits, MTP + lookup | 29.6 tokens/s | 340 tokens/s (387 em 2K) | v1.2.11 + patches locais | @arpleasa (#1670) |

As linhas de drafting MTP comparam a v1.2.6 com o drafter `--mtp` Q8_0 atualizado (janela de rascunho 4) em relação ao drafter MTP integrado da v1.2.5 (janela 8). Em placas Intel Arc de 12 GB, o drafting fica desligado por padrão.

</details>

<details><summary><b>Benchmarks de velocidade do Inkling 2 Mini</b></summary>

| Máquina | Modelo | Decodificação (escrevendo a resposta) | Prefill (lendo o seu prompt) | Versão | Por |
| --- | --- | ---: | ---: | --- | --- |
| **RX 7900 XTX 24 GB** (gfx1100), Ryzen 7 7800X3D, 32 GB RAM | unsloth UD-Q4_K_XL, 128K context | 109.1 tokens/s | 2267 tokens/s | v1.1.74 | @lazm0 (#1116) |

</details>

## Como usar

- **Interface no navegador:** chat, **Monitor** ao vivo, **Settings** (contexto, porta, nível/orçamento de raciocínio, preços de economia) e uma página **Models** para baixar, carregar, configurar ou apagar modelos.
- **Turbo e Guarda contra loops:** o botão **Turbo** aplica em um clique as configurações mais rápidas, trocando um pouco de qualidade por velocidade (tudo volta ao normal ao desligar); a guarda contra loops vem ligada por padrão onde há suporte.
- **Economizado:** a barra lateral acompanha a economia estimada de API em `token-savings.json` (editável em **Settings › Savings**).
- **APIs e agentes:** OpenAI (`/v1`), Anthropic (`/v1/messages`, ex. `ANTHROPIC_BASE_URL=http://127.0.0.1:8080`), Responses (`/v1/responses`, [docs/RESPONSES.md](docs/RESPONSES.md)) e API de modelos (`/api/tags`, `/api/chat`, `/api/pull`, etc.). Suporta chamadas de ferramentas em streaming, `"return_progress": true` e `"cors_origins"` ([docs/SETUP.md](docs/SETUP.md#web-pages-on-another-address)).
- **Imagens, arquivos e MCP:** anexe imagens, vídeos (nos modelos compatíveis), PDFs e documentos de escritório/texto no chat ou na API; `poppler-utils` (opcional) melhora a leitura de PDFs. O GLM-5.3 é só texto; a prévia Intel Arc suporta imagens no DeepSeek 1214 (GLM, Hy4, Qwen4 e Inkling 2 Mini no Arc são só texto). Configure servidores MCP por meio de `"mcp_servers"` ([serve/mcp.py](serve/mcp.py)).
- **Acesso remoto e Docker:** sempre defina uma chave de API ao expor fora de localhost ([docs/SETUP.md](docs/SETUP.md)). Não há imagem oficial do Docker; receita de compilação em [docs/DOCKER.md](docs/DOCKER.md).
- **Ajuste e opções:** `./maya.sh --calibrate` ajusta o motor ao seu PC (o tempo varia por modelo e armazenamento). <a name="deepseek-engram-prompt-read-ahead"></a><a name="deepseek-conversations-kept"></a><a name="deepseek-loading-the-experts"></a>Opções por modelo (incluindo leitura antecipada do Engram, conversas mantidas e carregamento de especialistas no DeepSeek): [docs/MODELS.md](docs/MODELS.md) · todas as configurações: [docs/SETTINGS.md](docs/SETTINGS.md).

## Referência de flags de CLI e configurações

<details><summary><b>Flags comuns do <code>./maya.sh</code></b> (Windows: <code>START-MAYA.bat</code>)</summary>

| Flag | O que faz |
| --- | --- |
| `--setup --model <id>` | Configura ou troca para um modelo/quantização (ex. `glm-maya-s`, `deepseek-1214-maya-xs`, `nemochonk-maya-l`, `qwen4-fitq-4.0bpw`). |
| `--context <N>` | Tamanho do contexto em tokens (use com `--setup` para alterar um modelo instalado). |
| `--gpu <id>` / `--gpus <0,1,...>` | Fixa em uma GPU ou divide camadas entre várias GPUs (sujeito aos limites do motor). |
| `--parallel <1-8>` | Atende requisições simultâneas no GLM-5.3-Flash, DeepSeek V4.1 Flash, MiniMax M3.1 Flash, Hy4-Flash, Qwen4, Mistral 5 Nano e configurações compatíveis de GPU única do Inkling 2 Mini. |
| `--kv` | O Mistral 5 Nano aceita `auto`, `f16` ou `q8`. O Qwen4 usa `--qwen4moe-kv` com `f16` ou `q8`. |
| `--vram-reserve-mib <N>` | VRAM deixada livre por GPU para o driver e a área de trabalho (ex. `2048` no Windows se a VRAM transbordar para a RAM). |
| `--drafting` | Use `measure` para medir o drafting ou `on` / `off` para escolher diretamente. O Hy4 também aceita `mtp` e `dfly2`. |
| `--host 0.0.0.0 --port <N> --api-key <secret>` | Serve na sua rede com autenticação por chave de API. |
| `--env KEY=VALUE` | Salva uma variável de ambiente do motor na configuração do modelo (repetível). |
| `--calibrate` / `--bench` / `--report` | Ajusta faixas de CPU/PCIe, executa o benchmark padrão de velocidade ou gera `maya-report.txt`. |

</details>

[Monte um comando de inicialização](https://mayaengine.dev/cli/) · [Referência completa de flags](docs/FLAGS.md) · [Variáveis de ambiente e ajuste fino](docs/SETTINGS.md)

## O que você precisa

| Requisito | O que planejar |
| --- | --- |
| **GPU** | **NVIDIA:** compute 7.0+ (V100, RTX 20+), de 1 a 16 GPUs (Pascal experimental). **AMD:** RX 7900 XT/XTX, R9700 / RX 9070, Strix/Gorgon Halo; RX 9060 XT, 6700 XT, 6800/6900, V620/W6800 não validadas - [docs/AMD_MAYA.md](docs/AMD_MAYA.md). **Intel Arc:** séries A/B dedicadas, 8 GB+ (prévia) - [docs/INTEL_ARC.md](docs/INTEL_ARC.md). **Fallback em CPU:** Qwen4-35B-A3B. |
| **Memória** | Comece com 32 GB de RAM do sistema e consulte a [RAM e VRAM recomendadas](docs/MEMORY.md) para o seu modelo. Conte memória compartilhada apenas uma vez. |
| **Armazenamento** | Use um SSD NVMe rápido (não um HD). Reserve espaço para o modelo, suas tabelas, arquivos opcionais de visão e drafting, e a compilação. |
| **Sistema** | Linux x86-64 (AVX2 é o ideal), Python 3.10+, g++. NVIDIA precisa de CUDA 12.x (CUDA 13 para RTX 20+). AMD precisa de ROCm 7. Windows 10/11: [docs/WINDOWS.md](docs/WINDOWS.md). Não WSL2, exceto para Intel Arc. |

A instalação verifica os pré-requisitos e sugere correções sem instalar nada no sistema inteiro.

## Instalação

Execute o [Início rápido](#início-rápido) e siga as instruções (Enter aceita os padrões; downloads de modelo exigem `y` ou `--download-model`). O tempo da primeira compilação varia conforme o hardware e o modelo; depois de compilado, `./setup.sh` inicia o servidor.

- **Guias de plataforma:** [Windows](docs/WINDOWS.md) · [AMD](docs/AMD_MAYA.md) · [Intel Arc (prévia)](docs/INTEL_ARC.md) · [Mac Apple Silicon (experimental, GLM-5.3-Flash guiado)](docs/METAL.md)
- **Prévia Intel Arc:** Inkling 2 Mini, Qwen4-35B-A3B, Mistral 5 Nano, além de suporte experimental a GLM-5.3-Flash Maya-XS, Hy4-Flash Maya-XS e DeepSeek V4.1 1214 Maya-XS / Maya-S no Windows ou WSL2 (oneAPI + oneMKL opcional; sem gráficos integrados).
- **Atualização:** **Settings › About and updates**, ou `git pull && ./setup.sh` (os modelos são mantidos).
- **Importar arquivos existentes:** `./maya.sh --import-model FOLDER` (`--copy` para manter os originais em outro disco).
- **Todas as opções de instalação:** [docs/SETUP.md](docs/SETUP.md).

> **Inicialização:** alguns modelos reservam boa parte da RAM livre. O tempo de inicialização depende do modelo e do armazenamento.

## Algo deu errado?

Execute **`./maya.sh --report`** (Windows: `START-MAYA.bat --report`) logo após uma resposta lenta ou um erro. Revise `maya-report.txt` antes de anexá-lo a uma [issue no GitHub](https://github.com/mw00/project-maya/issues). Os logs do motor ficam em `maya-<model>.log`.

<details><summary><b>Problemas comuns e soluções</b></summary>

- **A compilação para** ("nvcc ... cannot build for these GPUs", "unsupported GNU version" ou faltam `cuda_profiler_api.h` / `nvtx3/nvToolsExt.h`): [docs/SETUP.md](docs/SETUP.md#if-the-build-fails).
- **Lento, com o SSD ocupado o tempo todo:** não há RAM livre suficiente para os especialistas. Feche outros programas ou adicione RAM.
- **Windows: respostas de repente muito mais lentas:** a memória da GPU transbordou para a RAM. Execute `START-MAYA.bat --setup --vram-reserve-mib 2048` ([detalhes](docs/SETTINGS.md#the-expert-pools-size)).
- **Aviso de arquivo de paginação no Windows Strix / Gorgon Halo:** ajuste o arquivo de paginação para o tamanho exibido pela instalação ([docs/AMD_MAYA.md](docs/AMD_MAYA.md)).
- **Download interrompido:** retome com o mesmo comando de instalação e `--model` que você usou ao começar.
- **Porta 8080 em uso:** use `--port 8081` ou mude permanentemente em **Settings › Port**.

</details>

## Seu apoio ❤️

O Maya é gratuito e de código aberto, e sempre será. Ele existe para que qualquer pessoa possa rodar os maiores modelos abertos em casa,
no hardware que já possui. Os patrocinadores tornam isso possível:

- **Mais hardware rodando bem.** Cada versão é testada em nossas próprias máquinas NVIDIA e AMD antes de sair. Os Macs, até
  agora, são testados apenas nos Macs virtuais do GitHub. A meta atual é 50 patrocinadores mensais, suficiente para um Mac real e GPUs
  mais novas.
- **Novos modelos mais cedo.** Cada novo modelo e quantização consome muitas horas de GPU para compilar e validar.
- **Correções mais rápidas** quando algo quebra na sua configuração.

Se você gosta de rodar modelos grandes na sua própria máquina, um pequeno patrocínio mensal é a melhor forma de manter o Maya crescendo.
Obrigado!

<p align="center"><a href="https://github.com/sponsors/mw00"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-ea4aaa?logo=githubsponsors&logoColor=white&style=for-the-badge" alt="Sponsor on GitHub" height="40"></a>
<a href="https://buymeacoffee.com/peasantsmith"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=black&style=for-the-badge" alt="Buy Me A Coffee" height="32"></a></p>
<p align="center">
<img src="https://cdn.simpleicons.org/dash/008DE4" alt="Dash" title="Dash" height="20" align="top"> <code>Xqp3JtJhCoRvGt8TXpyvS9qvukFGp5EPqd</code><br>
<img src="https://cdn.simpleicons.org/bitcoin/F7931A" alt="Bitcoin" title="Bitcoin" height="20" align="top"> <code>3BCPYKcCSm4VdjUiRPbxGatqCP9h3bo61f</code><br>
<img src="https://cdn.simpleicons.org/ethereum/627EEA" alt="Ethereum" title="Ethereum" height="20" align="top"> <code>0xE083E8e8eAb2E899F84c4488A0B6a8e522841Cc2</code>
</p>

Relatos de velocidade, relatos de bugs e pull requests são bem-vindos: [CONTRIBUTING.md](CONTRIBUTING.md) explica o que mais ajuda.

<a name="credits-and-license"></a>
## Licença e créditos

Consulte os [termos do motor](LICENSES.md) e os [créditos, avisos de terceiros e licenças de modelos](CREDITS.md).

---

*Esta tradução é uma referência. O [README.md](README.md) em inglês é a versão de referência e pode estar mais recente.*
