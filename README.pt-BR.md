<p align="center"><a href="README.md">English</a> | <a href="README.pt-BR.md">Português (Brasil)</a> | <a href="README.zh-CN.md">简体中文</a> | <a href="README.ja.md">日本語</a> | <a href="README.es.md">Español</a> | <a href="README.de.md">Deutsch</a></p>

<p align="center"><img src="assets/maya-logo.png" width="128" alt="Maya logo"></p>

<h1 align="center">Project Maya</h1>

<p align="center"><b>GLM-5.3-Flash (321 B), DeepSeek-V4.1-Flash-1214 e -1017 (748 B), Hy4.1-Flash / Hy4-Flash (220 B), Mistral 5 Nano (95 B), Qwen4-35B-A3B (35 B) e Inkling 2 Mini (26 B) na sua própria GPU</b><br>
privado e rápido · de uma a 16 GPUs NVIDIA · AMD, Intel Arc e Windows · chat, imagens, API compatível com OpenAI e Anthropic · várias requisições ao mesmo tempo</p>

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

<p align="center">Criado e liderado por <b>Peasant Smith</b> (<a href="https://github.com/mw00">@mw00</a>), com a manutenção compartilhada de <b><a href="https://github.com/needmorevram">@needmorevram</a></b></p>

<p align="center"><a href="https://github.com/sponsors/mw00"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-ea4aaa?logo=githubsponsors&logoColor=white&style=for-the-badge" alt="Sponsor on GitHub" height="40"></a>
<a href="https://buymeacoffee.com/peasantsmith"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=black&style=for-the-badge" alt="Buy Me A Coffee" height="32"></a><br>
<sub>O Project Maya é gratuito. Se ele roda bem no seu PC, patrocinar ajuda a pagar o hardware de testes e o trabalho no projeto.</sub></p>

Modelos desse tamanho costumam precisar de um datacenter. O Maya roda seis deles no hardware que você já tem:
**GLM-5.3-Flash**, **DeepSeek-V4.1-Flash-1214** e **-1017**, **Hy4.1-Flash / Hy4-Flash**, **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)**, **Qwen4-35B-A3B** e **Inkling 2 Mini**. Com o motor unificado `maya-core`, ele mantém na GPU os especialistas (experts) que a sua conversa mais usa, os próximos na RAM e o resto no seu SSD NVMe, e os move conforme você conversa. Ele mede suas GPUs, CPU, RAM e SSD e se ajusta a eles. Nada sai da sua máquina.

- **Rápido:** até 149 tokens/s com duas RTX 5090 e uma RTX 4090, 124 com duas H100, 118 com quatro RTX 4090, 81 com uma RTX PRO 6000, mais de 30 com uma única RTX 5090. [Números reais de usuários reais](#how-fast-is-it).
- **Perto do original:** as quantizações próprias do Maya do GLM-5.3-Flash mantêm 97,7-99,2% da precisão zero-shot do modelo FP8; o DeepSeek V4.1 (1017) · Maya-S escolhe o mesmo próximo token que o original em 92,6% das vezes, e as quantizações do Hy4-Flash em 88,5-96,6%.
- **Se conecta às suas ferramentas:** API compatível com OpenAI e Anthropic, com chamadas de ferramentas, pronta para agentes de programação.
- **Várias requisições ao mesmo tempo:** até 8 respondidas juntas com GLM-5.3-Flash, DeepSeek-V4.1-Flash (1214 e 1017), Qwen4-35B-A3B, Mistral 5 Nano e Inkling 2 Mini - para agentes que rodam várias sessões, ou várias pessoas em um só PC.
- **Tudo incluído:** um chat e um monitor ao vivo no navegador, imagens nos modelos que as leem, níveis de raciocínio, uma página Models que baixa, carrega e apaga modelos, e uma instalação com um só comando.

O motor unificado **MayaEngine (`maya-core/`)** e os módulos de modelos embutidos (`models/`) usam a **Apache License, Version 2.0** ([maya-core/LICENSE](maya-core/LICENSE), [NOTICE](NOTICE), [TRADEMARKS.md](TRADEMARKS.md)). O aplicativo (`maya_app/`), os cabeçalhos públicos da SDK C ABI, a interface web e os scripts de empacotamento usam a **MIT License** ([LICENSE](LICENSE); detalhes em [LICENSES.md](LICENSES.md)).

*MayaEngine (maya-core) by Peasant Smith / Project Maya - https://github.com/mw00/MayaEngine (Apache-2.0; see NOTICE)*

*Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya*

## <a name="retired-engines"></a>Procurando um modelo descontinuado ou engine legado?

A partir da linha unificada `maya-core` (`v2.0.0`), o Project Maya suporta nativamente os seis modelos acima. Para modelos descontinuados e engines legados (incluindo o build legado de Metal para macOS), **`v1.2.48`** é o lançamento mais recente anterior à `v2.0.0` - veja **[docs/LEGACY_MODELS.md](docs/LEGACY_MODELS.md)** para a lista completa, links de download e comandos de retorno.

## <a name="quick-start"></a>Início rápido

**Instalador independente por usuário (`v2.0.0`, recomendado):** baixe `maya-engine-2.0.0-linux-x86_64.sh` (Linux) ou
`MayaEngine-Setup-2.0.0-win-x64.exe` (Windows) em [GitHub Releases](https://github.com/mw00/MayaEngine/releases),
execute-o e depois inicie o MayaEngine.

**A partir de um clone do repositório (`v2.0.0`):**

```sh
git clone https://github.com/mw00/MayaEngine.git && cd MayaEngine
# 1a. Instalação limpa com um pacote baixado com índice assinado + pasta local do modelo:
./setup.sh --from "$BUNDLE" --model glm53 --quant Maya-S --model-dir "$MODEL_DIR"
# 1b. Ou instalação limpa online com o assistente interativo (`./setup.sh`) ou uma URL de índice assinado verificada:
#     ./setup.sh --index <url-do-indice-assinado> --model glm53 --quant Maya-S --model-dir "$MODEL_DIR"
# 2. Inicie o motor e o painel web (etapa separada):
./maya.sh launch
```

Depois abra `http://127.0.0.1:8080`. Em um diretório de dados vazio, a configuração via código-fonte exige
`--from "$BUNDLE"`, `--index <url-do-indice-assinado>` ou o assistente interativo `./setup.sh` (depois que o runtime
assinado estiver instalado, `./setup.sh --model glm53 --quant Maya-S --model-dir "$MODEL_DIR"` vincula outras pastas locais).
No Windows, use `START-MAYA.bat setup ...` e depois `START-MAYA.bat launch`. Mais em [Instalação](#install).

Toda a documentação: [docs/README.md](docs/README.md)

## <a name="the-models"></a><a name="deepseek-v41-flash-1017-new"></a><a name="minimax-m31-flash-new"></a>Escolha seu modelo

Toda quantização do Maya tem o nome do modelo seguido do nível (XS, S, M ou L, conforme quantos bits seus especialistas
mantêm). Na `v2.0.0`, passe a **família** (`--model`) e a **quantização** (`--quant`) separadamente junto com a pasta
local `--model-dir` baixada do Hugging Face:

- `glm53` (`Maya-S`, `Maya-M`), `ds4` (`Maya-XS`, `Maya-S`), `hy4` (`Maya-XS-8GB`, `Maya-S`, `Maya-M`),
  `ik2` (`Maya-L`, `UD-Q4_K_XL`), `qwen4moe` (`FITQ`, `UD-IQ4_XS`, `Q8_0`) e
  `nemochonk` (`Maya-XS`, `Maya-S`, `Maya-M`, `Maya-L`).
- Exemplo (instalação limpa): `./setup.sh --from "$BUNDLE" --model glm53 --quant Maya-S --model-dir "$MODEL_DIR"` (ou passe `--index <url-do-indice-assinado>` para instalação online, depois `./maya.sh launch`).
- Os IDs combinados na tabela abaixo (como `glm-maya-s24` ou `nemochonk-maya-xs`) valem apenas para a versão legada
  `v1.2.48` (`--engine legacy`).

| Modelo | Quantização Maya · id v1.2.48 | Tamanho | Feito para |
| --- | --- | ---: | --- |
| **[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)**<br><sub>zai-org · MIT · 321 B, 18 B ativos · até 1M de contexto</sub> | **Maya-S** (padrão) · `glm-maya-s` | 96,5 GB | PCs com um pool de memória (RAM e VRAM juntas) menor |
| | Maya-S24 · `glm-maya-s24` | 94,7 GB | placas de 24 GB ou menos: ~1,5 GB a mais da placa para especialistas, decodificação +14% |
| | Maya-XS · `glm-maya-xs` | 73,4 GB | PCs com 64 GB de RAM e uma placa de 24 GB, com contexto de 128K |
| | Maya-M · `glm-maya-m` | 116 GB | um pool de memória maior; voltado a chamadas de ferramentas e código de front-end |
| | Maya-M-Derisked · `glm-maya-m-derisked` | 116 GB | Maya-M com uma edição de pesos de [Blackfrost_AI](https://x.com/Blackfrost_AI) que reduz as recusas generalizadas; experimental |
| | Maya-L · `glm-maya-l` | 156,3 GB | os maiores pools de memória; o mais próximo do original |
| **[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**<br><sub>DeepSeek · MIT · 748 B · até 1M de contexto · lê imagens</sub> | **[Maya-XS](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF)** (recomendado) · `deepseek-1214-maya-xs` | 283 GB | o modelo, o drafter e a torre de visão em cerca de 121 GB de memória (as tabelas n-gram ficam no SSD); também na Intel Arc (experimental) |
| | **[Maya-S](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF)** · `deepseek-1214-maya-s` | 316 GB | mais próximo do original: cerca de 149 GB de pesos mais o drafter e a torre de visão (~154 GB de memória; as tabelas n-gram ficam no SSD); também na Intel Arc (experimental) |
| | **[Maya-M](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF)** · `deepseek-1214-maya-m` | 338 GB | o mais próximo da precisão total entre os três: cerca de 172 GB de pesos mais o drafter e a torre de visão (~177 GB de memória; as tabelas n-gram ficam no SSD) |
| | os dois GGUFs da unsloth, UD-Q4_K_XL e UD-Q8_K_XL · `deepseek-1214-ud-q4_k_xl` ... | 459-467 GB com as tabelas | as tabelas n-gram, o drafter e a torre de visão do Maya em cada um |
| **[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)**<br><sub>DeepSeek · MIT · 748 B</sub> | **Maya-S** (padrão) · `deepseek-maya-s` | 340 GB | qualquer quantidade de memória: o que a VRAM e a RAM não comportam é lido do SSD |
| | Maya-XS (v2) · `deepseek-maya-xs` | 277 GB | o modelo inteiro na memória de um PC de 128 GB (as tabelas Engram ficam no SSD); a v2 é cerca de 12% mais próxima do original e cerca de 20% mais rápida para escrever que a v1 - rodar a instalação de novo oferece a atualização |
| **[Hy4.1-Flash](https://huggingface.co/peasantsmith/Hy4.1-Flash-Maya-GGUF) / [Hy4-Flash](https://huggingface.co/tencent/Hy4-flash)**<br><sub>Tencent · [Tencent Hy License](LICENSE.hy4-flash) · 220 B · até 1M de contexto · lê imagens · NVIDIA, AMD no Linux</sub> | Maya-XS · `hy4-flash-maya-xs`<br>Maya-S · `hy4-flash-maya-s`<br>Maya-M · `hy4-flash-maya-m`<br>Maya-L · `hy4-flash-maya-l` | 44,8 GB<br>53,0 GB<br>68,4 GB<br>89,5 GB<br>cada um + uma tabela n-gram de 63,4 GB em comum | PCs com cerca de 56-64 GB (Maya-XS; placas a partir de 8 GB), 68-80 GB (Maya-S), 80-96 GB (Maya-M) ou 104-128 GB (Maya-L) de RAM + VRAM; Maya-S, Maya-M e Maya-L em placas a partir de 12 GB; a tabela n-gram fica no SSD |
| **[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)**<br><sub>Thinking Machines · Apache 2.0 · 26 B · até 1M de contexto · lê imagens · NVIDIA, AMD no Linux</sub> | GGUF [Maya-L](https://huggingface.co/peasantsmith/Inkling-2-Mini-Maya-GGUF) · `inkling-2-mini` | 17.6 GB | placas a partir de 8 GB: os especialistas que não cabem ficam na RAM; o modelo inteiro na VRAM a partir de 24 GB |
| **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)**<br><sub>Qwen · [Apache 2.0](LICENSE.qwen4) · 35 B, 3 B ativos · lê imagens na CPU e GPU · NVIDIA, AMD no Linux, Intel Arc, CPU</sub> | **Recomendado:** [FITQ 4.0 bpw](https://huggingface.co/peasantsmith/Qwen4-35B-A3B-FITQ) · `qwen4-fitq-4.0bpw` (listado primeiro na instalação) - [docs/maya-core/FITQ.md](docs/maya-core/FITQ.md) | 30,2 GB, incl. tabela n-gram de 10,6 GB | um arquivo com seu drafter MTP e tabela n-gram; todos os pesos em uma GPU de 24 GB, especialistas extras na RAM em placas menores |
| | [quantizações GGUF da unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), todas as 23 · `qwen4` ou ex. `qwen4-ud-q4_k_xl` | 21,3 GB (UD-IQ1_S)<br>36,2 GB (UD-Q4_K_XL)<br>60,0 GB (Q8_0) | a maior quantização que cabe nas GPUs com folga para 256K de contexto; divisão automática entre várias GPUs; especialistas extras ficam na RAM ou SSD; roda na CPU sem GPU compatível; drafting MTP e n-gram |
| | [GGUFs GSQ-RCO da ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF): `GSQ-RCO-IQ2_S`, `GSQ-RCO-Q2_K_XL`, `GSQ-RCO-IQ3_XXS`, `GSQ-RCO-IQ3_S` · ex. `qwen4-gsq-rco-iq2_s` | 35,2 GB (`IQ2_S`) a 38,4 GB (`IQ3_S`), incl. tabela n-gram de 21,8 GB | pareado com a tabela n-gram Q8_0 do Maya; drafting MTP e imagens na GPU |
| **[Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)**<br><sub>Mistral AI · Mistral 5 Ecosystem Open-Weight License · 95 B, 7 B ativos · até 1M de contexto · lê imagens · NVIDIA, AMD, Intel Arc (pacote para Windows, compilação local no Linux)</sub> | [Maya-L](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF) · `nemochonk-maya-l` (sem perdas) | 60.0 GB (+ 3.3 GB visão) | pesos originais; duas ou três GPUs de 32 GB (TP=2/3), Strix/Gorgon Halo de 96-192 GB, Halo + Radeon dedicada, Radeon de 24 GB + RAM, ou Intel Arc (12 GB + RAM/SSD); drafter MTP integrado, imagens sob demanda e ablação de recusa opcional |
| | [Maya-M](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF) · `nemochonk-maya-m` (IQ3_S) | 45.9 GB (+ 3.3 GB visão) | PCs com ~56-64 GB de RAM + VRAM, duas GPUs de 24-32 GB ou APU de 64-96 GB (o Maya-L continua padrão onde cabe; KL 0,0197 em relação ao Maya-L); mesmo drafter MTP, imagens e ablação de recusa opcional |
| | [Maya-S](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF) · `nemochonk-maya-s` (IQ2_M) | 38.6 GB (+ 3.3 GB visão) | quantização em arquivo único para PCs com ~48-56 GB de RAM + VRAM (o Maya-L continua padrão onde cabe; KL 0,0444 em relação ao Maya-L); mesmo drafter MTP, imagens e ablação de recusa opcional |
| | [Maya-XS](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF) · `nemochonk-maya-xs` (IQ2_XXS) | 28.44 GB (+ 3.3 GB visão) | quantização em arquivo único para PCs com GPU de 8 GB + 24-32 GB de RAM (KL 0,1172 em relação ao Maya-L); mesmo drafter MTP, imagens e ablação de recusa opcional |

**Qual modelo cabe no seu PC?** Veja em [docs/MEMORY.md](docs/MEMORY.md) a memória recomendada de cada modelo (VRAM + RAM somadas).

Os seis modelos rodam em GPUs NVIDIA a partir da V100 / RTX 20 no Linux e no Windows e em GPUs AMD no Linux (veja [O que você precisa](#what-you-need)). O Hy4.1-Flash / Hy4-Flash roda em NVIDIA (Linux e Windows) e em AMD no Linux (Strix Halo / Gorgon Halo, placas Radeon) e lê imagens em toda placa que o roda (placas de 8 GB incluídas). Os tamanhos do DeepSeek incluem as tabelas Engram. A instalação também oferece os dois GGUFs da unsloth do DeepSeek-V4.1-Flash-1214 (UD-Q4_K_XL e UD-Q8_K_XL, cada um com as tabelas n-gram, o drafter e a torre de visão do Maya), as quantizações EXL3 da turboderp e da LibertAIDAI do DeepSeek-V4.1-Flash e as quantizações EXL3 do GLM-5.3-Flash da turboderp. Modelos legados descontinuados continuam disponíveis na `v1.2.48` ([docs/LEGACY_MODELS.md](docs/LEGACY_MODELS.md)). **Arquivos, drafters, imagens e opções de cada modelo: [docs/MODELS.md](docs/MODELS.md).**

## <a name="quality"></a>Qualidade

As quantizações do Maya são feitas a partir dos pesos divulgados de cada modelo e medidas contra o original:

- **GLM-5.3-Flash · quantizações Maya** mantêm 97,7-99,2% da precisão zero-shot do modelo FP8 e acertam o próximo token dele em 83-90% das vezes (Maya-L: 99,2%, 90%). Como são feitas e medidas: [MAYA-S](https://github.com/mw00/MayaEngine/blob/v1.2.48/bench/results/MAYA-S.md), [MAYA-S24](https://github.com/mw00/MayaEngine/blob/v1.2.48/bench/results/MAYA-S24.md), [MAYA-M](https://github.com/mw00/MayaEngine/blob/v1.2.48/bench/results/MAYA-M.md), [MAYA-L](https://github.com/mw00/MayaEngine/blob/v1.2.48/bench/results/MAYA-L.md).
- **DeepSeek V4.1 (1017) · Maya-S** escolhe o mesmo próximo token que o original em 92,6% das vezes.
- **Hy4-Flash · quantizações Maya** em 88,5% (Maya-XS) a 96,6% (Maya-L) das vezes, com divergência KL de 0,16 até
  0,012 - gráficos contra os GGUFs da própria Tencent no [cartão do modelo](https://huggingface.co/peasantsmith/Hy4-Flash-Maya-GGUF).
- **Mistral 5 Nano · quantizações Maya:** o Maya-L mantém os pesos originais divulgados; a proximidade com o Maya-L em texto reservado (divergência KL, quanto menor mais próximo) é de 0,0197 para o Maya-M, 0,0444 para o Maya-S e 0,1172 para o Maya-XS - detalhes no [cartão do modelo](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF).
- **Modelos históricos da `v1.2.48` (descontinuados na `v2.0.0`, veja [docs/LEGACY_MODELS.md](docs/LEGACY_MODELS.md)):** **MiniMax M3.1 · Maya-S** acerta em 87,6% das vezes (média das categorias); **Ling-3.2-air · quantizações Maya** acertam em 88,1% (Maya-S), 91,1% (Maya-M) e 93,8% (Maya-L).

Mais na página de cada modelo no [Hugging Face](https://huggingface.co/peasantsmith).

## <a name="how-fast-is-it"></a>Qual é a velocidade?

Medições históricas da comunidade na linha `v1.x` em máquinas reais, a maioria com o antigo `./maya.sh --bench` (`v1.2.x`; decodificação: três respostas gulosas de 256 tokens; prefill: prompt de 8K tokens, salvo indicação na linha). Cada linha indica a versão medida; as tabelas de `MiniMax-M3.1-Flash`, `Qwen-3.8-Flash-Next (CYBER-FROST)` e `Ling-3.2-air` preservam registros de engines descontinuados na `v2.0.0` (disponíveis na `v1.2.48`). Na `v2.0.0`, exporte um relatório saneado com `./maya.sh --bench-export report.json` (na `v1.2.48`: `--bench` e `--report`) para compartilhar em uma [issue no GitHub](https://github.com/mw00/MayaEngine/issues).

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
| **RX 7900 XTX 24 GB** (gfx1100, PCIe 4.0 x16), Core i7-14700KF, 63 GB RAM, ROCm 10.2 | Maya-XS, 64K context, DSpark | 18.4 tokens/s | 395 tokens/s (146 at 2K) | v1.1.46 | @Cayaf89 ([#757](https://github.com/mw00/MayaEngine/issues/757)) |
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

<details><summary><b>Benchmarks de velocidade do Inkling 2 Mini</b></summary>

| Máquina | Modelo | Decodificação (escrevendo a resposta) | Prefill (lendo o seu prompt) | Versão | Por |
| --- | --- | ---: | ---: | --- | --- |
| **RX 7900 XTX 24 GB** (gfx1100), Ryzen 7 7800X3D, 32 GB RAM | unsloth UD-Q4_K_XL, 128K context | 109.1 tokens/s | 2267 tokens/s | v1.1.74 | @lazm0 (#1116) |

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

Um token equivale a cerca de ¾ de uma palavra. A velocidade se mantém conforme a conversa cresce, e as primeiras respostas depois de iniciar são as mais lentas, enquanto os caches se enchem com o que você usa.

## <a name="using-it"></a>Como usar

- **No navegador:** chat (guardado no seu navegador, com busca, fixar e pastas, instruções e nível de raciocínio por chat, editar e regenerar, prévias de HTML), um **Monitor** ao vivo do modelo e do seu hardware (até o que ocupa a memória de cada GPU), um tamanho de contexto e uma porta que você pode mudar em Settings, e **Models**: todos os modelos instalados nesta máquina, a troca para outro (o Maya reinicia com ele) e as configurações do motor de cada um (contexto, GPUs, drafting, imagens, memória), salvas no `maya-<model>.json` dele.
- **Página Models:** o catálogo lista todos os modelos Maya com o tamanho. Baixe um com barra de progresso, carregue, descarregue o que está rodando ou apague um - sem linha de comando.
- **Economizado:** a linha Saved da barra lateral soma o que a API do próprio modelo (DeepSeek, Z.ai, Mistral AI, Alibaba Cloud, Thinking Machines ou Tencent; MiniMax na `v1.2.48`) teria cobrado pelos mesmos tokens - o prompt que o Maya reaproveita do cache pelo preço de cache da API, e o horário de pico do DeepSeek pelo preço de pico - guardado por modelo em `token-savings.json`; os preços podem ser mudados em **Settings › Savings**.
- **Seus apps e agentes de programação:** uma API compatível com OpenAI em `http://127.0.0.1:8080/v1` e a da Anthropic em `http://127.0.0.1:8080/v1/messages` (Claude Code: `ANTHROPIC_BASE_URL=http://127.0.0.1:8080`). As chamadas de ferramentas são enviadas em streaming conforme o modelo as escreve, e o progresso da leitura de um prompt longo também, quando a requisição pede (`"return_progress": true`). Uma página web servida de outro endereço também pode chamá-la, depois que você permitir esse endereço (`"cors_origins"`, [docs/SETUP.md](docs/SETUP.md#web-pages-on-another-address)).
- **Responses API:** `/v1/responses` oferece conversas com texto e imagem, streaming, chamadas de ferramentas de função, saída validada por esquema, tarefas em segundo plano com cancelamento e replay, e histórico opcional compartilhado em memória (`store:true`, `previous_response_id`). As respostas não são guardadas por padrão. Opções e limites: [docs/RESPONSES.md](docs/RESPONSES.md).
- **API de modelos:** `/api/tags`, `/api/ps`, `/api/show`, `/api/chat`, `/api/generate`, `/api/pull` e `/api/delete` listam, carregam, baixam e apagam modelos a partir de qualquer app ou script. Uma requisição a um modelo que não está carregado troca para ele, e `keep_alive` o descarrega quando fica ocioso. `/models/load`, `/models/unload` e `/models/sse` também vêm ligados por padrão (`"model_management": false` os desliga).
- **Raciocínio:** Off, Low, High (o padrão) ou Max, em Settings ou por requisição, e um campo de **orçamento de raciocínio** que define quantos tokens o modelo pode usar pensando antes de responder.
- **Guarda contra loops:** ligada por padrão - um agente que repete a mesma chamada de ferramenta com o mesmo resultado é conduzido para fora disso.
- **Imagens:** anexe uma no chat, ou envie partes de imagem por qualquer uma das APIs. Todos os modelos leem imagens, menos o GLM-5.3, que é só texto (detalhes da instalação por modelo: [docs/MODELS.md](docs/MODELS.md)).
- **Ferramentas MCP:** liste servidores MCP na configuração local (`"mcp_servers"` ou o bloco `mcpServers` do Claude Desktop) ou passe `--mcp-config <path>` para `maya serve` / `maya launch` e o modelo do chat na web pode chamar as ferramentas deles. Um interruptor em **Configurações** liga e desliga. O que ele faz: [maya_app/serve/mcp.py](maya_app/serve/mcp.py).
- **Docker:** não há imagem oficial. [docs/DOCKER.md](docs/DOCKER.md) é uma receita para montar uma a partir de uma versão.
- **De outro dispositivo:** `./maya.sh serve --host 0.0.0.0 --port 8080 --api-key <secret>` (legado `v1.2.48` / `--engine legacy`: `./maya.sh --setup --host 0.0.0.0 --api-key <secret>`). Sempre defina uma chave.
- **Ajuste fino:** todas as configurações e variáveis de ambiente estão em [docs/SETTINGS.md](docs/SETTINGS.md) (a calibração `./maya.sh --calibrate` é exclusiva do modo legado `v1.2.48` / `--engine legacy`).
- <a name="deepseek-engram-prompt-read-ahead"></a><a name="deepseek-conversations-kept"></a><a name="deepseek-loading-the-experts"></a>**As opções próprias de cada modelo** - várias requisições ao mesmo tempo no GLM-5.3-Flash (`--parallel`), contextos longos e o drafter DFlash2; as conversas mantidas, o carregamento de especialistas e a leitura antecipada do Engram no DeepSeek (e os níveis de raciocínio do MiniMax na `v1.2.48`): [docs/MODELS.md](docs/MODELS.md).

## <a name="what-you-need"></a>O que você precisa

| | |
| --- | --- |
| **GPU** | NVIDIA, compute capability 7.0 ou superior (V100, RTX 20 e mais novas): uma, ou até 16 que dividem o modelo. Mais VRAM é mais rápido. Pascal (Tesla P40 / P100, GTX 10) é experimental, ainda não validada. **AMD:** RX 7900 XT / XTX, Radeon AI PRO R9700 / RX 9070, Strix Halo e Gorgon Halo (Radeon 8060S / 8065S); RX 6800 / 6900 e Radeon PRO V620 / W6800 ainda não validadas; GLM-5.3-Flash, DeepSeek-V4.1-Flash-1017 e Hy4-Flash leem imagens lá também - [docs/AMD_MAYA.md](docs/AMD_MAYA.md) |
| **RAM** | 32 GB já roda. Mais RAM mantém mais especialistas por perto e é mais rápido |
| **Disco** | **Um SSD NVMe rápido** com espaço para o modelo (~75 GB para GLM-5.3-Flash · Maya-XS, ~100 GB para Maya-S, ~160 GB para Maya-L, ~283 GB para DeepSeek V4.1 1214 · Maya-XS, ~350 GB para DeepSeek V4.1 1017 · Maya-S, ~470 GB para o GGUF Q8 da unsloth do 1214, ~110 GB para Hy4-Flash · Maya-XS, ~28-60 GB para Mistral 5 Nano, ~18-36 GB para Inkling 2 Mini / Qwen4-35B-A3B) e arquivos opcionais de visão e drafter. Não um HD |
| **Sistema** | Linux (x86-64; uma CPU com AVX2 é o ideal) ou Windows 10/11 ([docs/WINDOWS.md](docs/WINDOWS.md)), Python 3.10+ de 64 bits e o driver da GPU (NVIDIA CUDA 12.x/13.x, AMD ROCm 7 ou Intel Arc). Compilar do código-fonte ou usar o legado `v1.2.48` (`--engine legacy`) requer ainda g++ e CUDA 12.x (CUDA 13 para RTX 20+, não V100/Pascal) ou ROCm 7 / oneAPI. WSL2 apenas para Intel Arc com compilação local |

A instalação verifica o ambiente e não instala nada no sistema inteiro.

## <a name="install"></a>Instalação

Na `v2.0.0`, a configuração e a inicialização são etapas separadas. O instalador verifica o índice assinado da versão e confere o hash de cada arquivo com o valor registrado no índice.

**Pacotes de GPU pré-compilados para x86-64**

- **Linux** inclui `cuda12` e `cuda13` da NVIDIA e `hip-rocm7` da AMD. No Linux e no WSL2, compile o SYCL para Intel Arc a partir do código-fonte.
- **Windows** inclui `cuda12` e `cuda13` da NVIDIA e `sycl` para Intel Arc. O suporte a AMD HIP é experimental e exige compilação a partir do código-fonte. Não tínhamos um PC Windows com GPU AMD para testá-lo.

Ainda é possível instalar os pacotes pré-compilados sem compilador local a partir de um clone do repositório. Execute `./maya.sh setup` no Linux ou `START-MAYA.bat setup` no Windows.

1. **Instalador independente por usuário:** baixe `maya-engine-2.0.0-linux-x86_64.sh` (Linux) ou `MayaEngine-Setup-2.0.0-win-x64.exe` (Windows) em [GitHub Releases](https://github.com/mw00/MayaEngine/releases) e execute-o. O instalador independente prepara seu próprio pacote por usuário e abre o assistente de configuração diretamente.
2. **A partir de um clone do repositório:** baixe os pesos do modelo do Hugging Face para uma pasta local (`$MODEL_DIR`) e execute um dos comandos de instalação limpa:
   - Pacote offline com índice assinado: `./setup.sh --from "$BUNDLE" --model <family> --quant <quant> --model-dir "$MODEL_DIR"`.
   - Configuração assinada online: `./setup.sh` (assistente interativo) ou `./setup.sh --index <url-do-indice-assinado> --model <family> --quant <quant> --model-dir "$MODEL_DIR"`.
   Quando a configuração concluir, inicie o servidor e o painel com `./maya.sh launch` e abra `http://127.0.0.1:8080`. Ctrl+C para o serviço e `./maya.sh launch` o inicia novamente. (Depois que um runtime assinado estiver instalado, `./setup.sh --model <family> --quant <quant> --model-dir "$MODEL_DIR"` vincula pastas locais adicionais.)

- **Windows:** use `START-MAYA.bat setup ...` e depois `START-MAYA.bat launch` (ou `MayaEngine-Setup-2.0.0-win-x64.exe`) - veja [docs/WINDOWS.md](docs/WINDOWS.md).
- **AMD:** [docs/AMD_MAYA.md](docs/AMD_MAYA.md).
- **Mac com Apple Silicon (somente `v1.2.48`, descontinuado na `v2.0.0`):** macOS Metal não faz parte da `v2.0.0`. Para usar o build experimental legado do GLM-5.3-Flash com Metal, volte para `v1.2.48` (`git checkout v1.2.48`) e execute `./maya.sh --backend metal` - veja [docs/LEGACY_MODELS.md](docs/LEGACY_MODELS.md) e [docs/METAL.md](docs/METAL.md).
- **Intel Arc (prévia):** Inkling 2 Mini, Qwen4-35B-A3B e Mistral 5 Nano, e de forma experimental GLM-5.3-Flash · Maya-XS, Hy4-Flash · Maya-XS e DeepSeek V4.1 1214 · Maya-XS / Maya-S, em uma placa Arc dedicada (série A ou série B, 8 GB de VRAM ou mais) no Windows ou no Linux pelo WSL2. O pacote `sycl` pré-compilado está disponível apenas no Windows (`--backend sycl` ou detecção automática). No Linux e no WSL2, compile a partir do código-fonte. Compilar do código-fonte ou rodar `v1.2.48` (`--engine legacy --backend intel`) requer o compilador Intel oneAPI DPC++/C++ e opcionalmente oneMKL. Gráficos Intel integrados não são suportados - veja [docs/INTEL_ARC.md](docs/INTEL_ARC.md).
- **Atualização (atualizador CLI assinado da `v2.0.0`):** na `v2.0.0`, as atualizações são feitas via linha de comando (o botão **Settings › Server Updates** no navegador fica desativado / somente CLI na `v2.0.0`):
  - Atualização online assinada: `./maya.sh update --index <url-ou-caminho-do-indice-assinado>` (Windows: `START-MAYA.bat update --index <url-ou-caminho>`).
  - Restaurar a versão v2 anterior, se ainda estiver instalada: `./maya.sh update --rollback` (Windows: `START-MAYA.bat update --rollback`).
  - Pacote offline com índice assinado: `./setup.sh --from <bundle.zip>` (Windows: `START-MAYA.bat setup --from <bundle.zip>`).
  - A configuração pode reutilizar modelos locais completos e compatíveis. (Apenas em checkouts `v1.2.48` / `--engine legacy`: **Settings › About and updates**, ou `git pull` e depois `./setup.sh`.)
- **Arquivos locais existentes:** passe `--model-dir /caminho/da/pasta` para `./setup.sh` ou `./maya.sh install` na `v2.0.0` para vincular pesos verificados sem copiar nem baixar novamente. (Apenas na `v1.2.48` / `--engine legacy`: `./maya.sh --import-model FOLDER`, com `--copy` entre discos.)
- **Todas as opções** (GPUs, contexto, pastas locais de modelos, acesso remoto, ...): [docs/SETUP.md](docs/SETUP.md).

> **A inicialização leva alguns minutos:** o motor reserva a maior parte da RAM livre (tudo menos cerca de 6 GB) para a camada de especialistas, então os outros programas ficam com pouca RAM enquanto o Maya roda.

## <a name="something-went-wrong"></a>Algo deu errado?

Na `v2.0.0`, execute **`./maya.sh --probe`** ou **`./maya.sh --bench-export maya-report.json`** (Windows: `START-MAYA.bat --probe` / `--bench-export maya-report.json`) para gerar um relatório saneado de hardware e configuração. Na `v1.2.48` (`--engine legacy`), `./maya.sh --report` (`START-MAYA.bat --report`) escreve `maya-report.txt`. Anexe a saída a uma [issue no GitHub](https://github.com/mw00/MayaEngine/issues); nada é enviado por conta própria. O log do próprio motor é `maya-<model>.log` na pasta do Maya.

- **A compilação para** (ao compilar do código-fonte ou na `v1.2.48`; "nvcc ... cannot build for these GPUs", "unsupported GNU version", ou faltam `cuda_profiler_api.h` / `nvtx3/nvToolsExt.h`): [docs/SETUP.md](docs/SETUP.md#if-the-build-fails) tem a solução para cada caso.
- **Lento, com o SSD ocupado o tempo todo:** não há RAM livre suficiente para os especialistas. Feche programas ou adicione RAM.
- **Windows: respostas de repente várias vezes mais lentas:** a placa está cheia demais e o Windows move memória da GPU para a RAM. Deixe mais VRAM livre nas configurações de **Models** (legado `v1.2.48` / `--engine legacy`: `START-MAYA.bat --setup --vram-reserve-mib 2048`, [o tamanho do pool de especialistas](docs/SETTINGS.md#the-expert-pools-size)).
- **Windows em um Strix Halo / Gorgon Halo: outros programas ficam sem memória, ou a instalação avisa sobre o arquivo de paginação:** ajuste o arquivo de paginação para o tamanho que a instalação mostra ([docs/AMD_MAYA.md](docs/AMD_MAYA.md)).
- **A porta 8080 está em uso:** o Maya já está rodando, ou passe `--port 8081` (`./maya.sh launch --port 8081` / `./maya.sh serve --port 8081`). Settings > Port muda o Maya para outra porta de vez.

## <a name="support"></a>Apoio

O Project Maya é gratuito e de código aberto. Cada versão é testada em nossas próprias máquinas NVIDIA e AMD antes de sair (o suporte a Mac, até agora, só nos Macs virtuais do GitHub), e o patrocínio paga esse hardware de testes (a meta atual: 50 patrocinadores mensais para um Mac de verdade e novas GPUs, para o Maya rodar bem em mais hardware), a criação de novas quantizações e modelos e correções mais rápidas. Se o Maya poupa você de uma conta de nuvem, considere devolver uma pequena parte dela como patrocínio - obrigado!

<p align="center"><a href="https://github.com/sponsors/mw00"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-ea4aaa?logo=githubsponsors&logoColor=white&style=for-the-badge" alt="Sponsor on GitHub" height="40"></a>
<a href="https://buymeacoffee.com/peasantsmith"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=black&style=for-the-badge" alt="Buy Me A Coffee" height="32"></a><br>
<b>O Maya é gratuito e aberto para todos. Tornar-se patrocinador ajuda a mantê-lo assim e paga o hardware em que cada versão é testada. Obrigado!</b></p>
<p align="center">
<img src="https://cdn.simpleicons.org/dash/008DE4" alt="Dash" title="Dash" height="20" align="top"> <code>Xqp3JtJhCoRvGt8TXpyvS9qvukFGp5EPqd</code><br>
<img src="https://cdn.simpleicons.org/bitcoin/F7931A" alt="Bitcoin" title="Bitcoin" height="20" align="top"> <code>3BCPYKcCSm4VdjUiRPbxGatqCP9h3bo61f</code><br>
<img src="https://cdn.simpleicons.org/ethereum/627EEA" alt="Ethereum" title="Ethereum" height="20" align="top"> <code>0xE083E8e8eAb2E899F84c4488A0B6a8e522841Cc2</code>
</p>

Serviços pagos opcionais (incluindo Quantização Sob Demanda e Custom MayaEngine Builds) estão disponíveis em [mayaengine.dev/services](https://mayaengine.dev/services).

Relatos de velocidade, relatos de bugs e pull requests são bem-vindos: o [CONTRIBUTING.md](CONTRIBUTING.md) diz o que mais ajuda.

## <a name="credits-and-license"></a>Créditos e licença

- **Pessoas:** o Project Maya é criado e liderado por Peasant Smith ([@mw00](https://github.com/mw00), [X](https://x.com/PeasantSmith)), dono do projeto, do nome e dos modelos Maya. [@needmorevram](https://github.com/needmorevram) ([X](https://x.com/needmorevram)) é co-mantenedor e contribuiu com grandes funcionalidades: o drafting DFlash2, o suporte a EXL3, o streaming de KV, os checkpoints de conversa, a busca de divisão de camadas, o perfil de especialistas e os kernels de especialistas na CPU, e, para o DeepSeek, a opção EXL3 de 3,5 bits, o tensor parallel em 4 / 8 GPUs e as trocas do cache de especialistas em threads (#276). Obrigado também a todos que enviaram código e relatos de velocidade ([contribuidores](https://github.com/mw00/MayaEngine/graphs/contributors)).
- **Construído sobre o [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT License, Copyright (c) 2023-2026 The ggml authors): os formatos de quantização, os produtos escalares na CPU e os kernels MMQ do caminho de prompts, compilados a partir de um commit fixo (`third_party/ggml/LICENSE`).
- **O suporte a EXL3** segue o formato, os codebooks, o kernel de especialistas na CPU e a decodificação de um bloco em tensor cores do [exllamav3](https://github.com/turboderp-org/exllamav3) (MIT License, Copyright (c) 2025 Turboderp; `third_party/exllamav3/LICENSE`). **O forward do drafter DFlash2** segue o do [beellama.cpp](https://github.com/Anbeeld/beellama.cpp) (MIT License, Copyright (c) 2023-2026 The ggml authors, Anbeeld; `third_party/beellama.cpp/LICENSE`).
- Os modelos: [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) da zai-org (MIT); as quantizações do Maya e o arquivo do codificador de imagens são feitos a partir dos pesos divulgados pela zai-org e mantêm a licença dela. [Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) da Mistral AI (Mistral 5 Ecosystem Open-Weight License); as quantizações do Maya e o arquivo de visão são feitos a partir dos pesos divulgados pela Mistral AI e mantêm a licença dela. [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) da DeepSeek (MIT); a quantização do Maya, suas tabelas n-gram, o drafter e a torre de visão são feitos a partir dos pesos divulgados pela DeepSeek e mantêm a licença dela; as outras opções GGUF do 1214 são as [da unsloth](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF). [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) da DeepSeek (MIT); a quantização do Maya, suas tabelas Engram e o drafter são feitos a partir dos pesos divulgados pela DeepSeek e mantêm a licença dela; a torre de visão vem do checkpoint da DeepSeek, a opção GGUF vem dos [GGUFs da unsloth](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) e as opções EXL3 são da turboderp ([2.25 bpw](https://huggingface.co/turboderp/DeepSeek-V4.1-Flash-1017-exl3/tree/2.25bpw)) e da LibertAIDAI ([2.9](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw) e [3.5 bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw)). O drafter DFlash2 opcional ([GLM-5.3-Flash-DFlash2-GGUF](https://huggingface.co/Anbeeld/GLM-5.3-Flash-DFlash2-GGUF), de Anbeeld) é CC BY-NC-ND 4.0, só para uso não comercial, e só é baixado quando você o escolhe.
- A fonte do painel: Outfit (SIL Open Font License 1.1, `maya_app/web/fonts/OFL.txt`); seus ícones: [Lucide](https://lucide.dev) (ISC License, `maya_app/web/LICENSE.lucide.txt`); sua biblioteca de UI: [Preact](https://preactjs.com) (MIT License) com [htm](https://github.com/developit/htm) (Apache License 2.0), embutidos em `maya_app/web/preact.js` com seus avisos.
- **Divisão de licenças:** **MayaEngine (`maya-core/`, `models/`)** é licenciado sob a **[Apache License, Version 2.0](maya-core/LICENSE)** (`Apache-2.0`) com [NOTICE](NOTICE) e [TRADEMARKS.md](TRADEMARKS.md). O aplicativo (`maya_app/`), os cabeçalhos públicos da SDK C ABI (exceto `maya_gpu.h`), o servidor e interface web (`maya_app/serve/`, `maya_app/web/`) e o empacotamento (`packaging/`) usam a **[MIT License](LICENSE)**. Veja todos os caminhos e avisos de terceiros em [LICENSES.md](LICENSES.md).

---

*Esta tradução é uma referência. O [README.md](README.md) em inglês é a versão de referência e pode estar mais recente.*
