<p align="center"><a href="README.md">English</a> | <a href="README.pt-BR.md">Português (Brasil)</a> | <a href="README.zh-CN.md">简体中文</a> | <a href="README.ja.md">日本語</a> | <a href="README.es.md">Español</a> | <a href="README.de.md">Deutsch</a></p>

<p align="center"><img src="assets/maya-logo.png" width="128" alt="Logotipo de Maya"></p>

<h1 align="center">Project Maya</h1>

<p align="center"><b>GLM-5.3-Flash (321 B), DeepSeek-V4.1-Flash-1214 y -1017 (748 B), Hy4.1-Flash / Hy4-Flash (220 B), Mistral 5 Nano (95 B), Qwen4-35B-A3B (35 B) e Inkling 2 Mini (26 B) en tu propia GPU</b><br>
privado y rápido · desde una GPU NVIDIA hasta 16 · AMD, Intel Arc y Windows · chat, imágenes, API compatible con OpenAI y Anthropic · varias solicitudes a la vez</p>

<p align="center">
<a href="https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/deepseek1214.svg" alt="DeepSeek-V4.1-Flash-1214 Maya (descargas)"></a>
<a href="https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/deepseek.svg" alt="DeepSeek-V4.1-Flash-1017 Maya (descargas)"></a>
<a href="https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/glm.svg" alt="GLM-5.3-Flash Maya (descargas)"></a>
<a href="https://huggingface.co/peasantsmith/Hy4.1-Flash-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/hy41.svg" alt="Hy4.1-Flash Maya (descargas)"></a>
<a href="https://huggingface.co/peasantsmith/Hy4-Flash-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/hy4.svg" alt="Hy4-Flash Maya (descargas)"></a>
<a href="https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/nemochonk.svg" alt="Mistral 5 Nano Maya (descargas)"></a>
<a href="https://huggingface.co/peasantsmith/Qwen4-35B-A3B-FITQ"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/qwen4.svg" alt="Qwen4-35B-A3B Maya (descargas)"></a>
<a href="https://huggingface.co/peasantsmith/Inkling-2-Mini-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/inkling.svg" alt="Inkling 2 Mini Maya (descargas)"></a>
</p>

<p align="center">Creado y dirigido por <b>Peasant Smith</b> (<a href="https://github.com/mw00">@mw00</a>), mantenido conjuntamente
con <b><a href="https://github.com/needmorevram">@needmorevram</a></b></p>

<p align="center"><a href="https://github.com/sponsors/mw00"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-ea4aaa?logo=githubsponsors&logoColor=white&style=for-the-badge" alt="Patrocinar en GitHub" height="40"></a>
<a href="https://buymeacoffee.com/peasantsmith"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=black&style=for-the-badge" alt="Invítame a un café" height="32"></a><br>
<sub>Puedes usar Project Maya sin coste. Si funciona bien en tu PC, tu aportación financia el hardware de pruebas y el trabajo del proyecto.</sub></p>

Los modelos de este tamaño suelen necesitar un centro de datos. Maya ejecuta seis de ellos en el equipo que ya tienes:
**GLM-5.3-Flash**, **DeepSeek-V4.1-Flash-1214** y **-1017**, **Hy4.1-Flash / Hy4-Flash**, **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)**, **Qwen4-35B-A3B** e **Inkling 2 Mini**. Con el motor unificado `maya-core`, mientras conversas mantiene los expertos más utilizados en la GPU, los siguientes en la RAM y el resto en el SSD NVMe, y los mueve según lo que necesitas. Mide el rendimiento de las GPU, la CPU, la RAM y el SSD y se ajusta al equipo. Todo se queda en tu máquina.

- **Velocidad.** Hasta 149 tokens/s con dos RTX 5090 y una RTX 4090, 124 con dos H100, 118 con cuatro RTX 4090, 81 con una RTX PRO 6000 y más de 30 con una sola RTX 5090. [Mediciones de usuarios](#how-fast-is-it).
- **Fidelidad al original.** Las cuantizaciones de Maya para GLM-5.3-Flash conservan el 97,7-99,2 % de la precisión sin ejemplos del modelo FP8. DeepSeek V4.1 (1017) · Maya-S elige el mismo token siguiente que el original el 92,6 % de las veces y las cuantizaciones de Hy4-Flash coinciden en el 88,5-96,6 %.
- **Integración.** API compatible con OpenAI y Anthropic, con llamadas a herramientas y preparada para agentes de programación.
- **Varias solicitudes a la vez.** GLM-5.3-Flash, DeepSeek-V4.1-Flash (1214 y 1017), Qwen4-35B-A3B, Mistral 5 Nano e Inkling 2 Mini responden a un máximo de 8 a la vez, para agentes con varias sesiones o para varias personas en un mismo PC.
- **Todo incluido.** Chat y monitor en directo en el navegador, imágenes en los modelos compatibles, niveles de razonamiento, una página de modelos para descargarlos, cargarlos y eliminarlos, e instalación con un solo comando.

El motor unificado **MayaEngine (`maya-core/`)** y los módulos de modelos integrados (`models/`) se publican bajo la **Apache License, Version 2.0** ([maya-core/LICENSE](maya-core/LICENSE), [NOTICE](NOTICE), [TRADEMARKS.md](TRADEMARKS.md)). La aplicación (`maya_app/`), las cabeceras públicas del SDK C ABI, la interfaz web y el empaquetado permanecen bajo la **MIT License** ([LICENSE](LICENSE); detalle en [LICENSES.md](LICENSES.md)).

*MayaEngine (maya-core) by Peasant Smith / Project Maya - https://github.com/mw00/MayaEngine (Apache-2.0; see NOTICE)*

*Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya*

## <a name="retired-engines"></a>¿Buscas un modelo retirado o un motor anterior?

Desde `maya-core` (`v2.0.0`), Project Maya da soporte nativo a los seis modelos anteriores. Para modelos retirados y motores anteriores (incluida la compilación anterior de Metal para macOS), **`v1.2.48`** es la última versión anterior a `v2.0.0` - consulta **[docs/LEGACY_MODELS.md](docs/LEGACY_MODELS.md)** para ver la lista completa, los enlaces de descarga y los comandos para volver atrás.

## <a name="quick-start"></a>Inicio rápido

**Instalador independiente por usuario (`v2.0.0`, recomendado):** descarga `maya-engine-2.0.0-linux-x86_64.sh` (Linux) o
`MayaEngine-Setup-2.0.0-win-x64.exe` (Windows) desde [GitHub Releases](https://github.com/mw00/MayaEngine/releases),
ejecútalo y luego inicia MayaEngine.

**Desde una copia del repositorio (`v2.0.0`):**

```sh
git clone https://github.com/mw00/MayaEngine.git && cd MayaEngine
# 1a. Inicio limpio desde un paquete descargado con índice firmado + carpeta local del modelo:
./setup.sh --from "$BUNDLE" --model glm53 --quant Maya-S --model-dir "$MODEL_DIR"
# 1b. O inicio limpio en línea con el asistente interactivo (`./setup.sh`) o una URL de índice firmado verificada:
#     ./setup.sh --index <url-del-indice-firmado> --model glm53 --quant Maya-S --model-dir "$MODEL_DIR"
# 2. Inicia el motor y el panel web (paso separado):
./maya.sh launch
```

Después abre `http://127.0.0.1:8080`. En un directorio de datos vacío, la configuración desde código fuente requiere
`--from "$BUNDLE"`, `--index <url-del-indice-firmado>` o el asistente interactivo `./setup.sh` (una vez instalado el
runtime firmado, `./setup.sh --model glm53 --quant Maya-S --model-dir "$MODEL_DIR"` vincula carpetas locales adicionales).
En Windows usa `START-MAYA.bat setup ...` y luego `START-MAYA.bat launch`. Consulta [Instalación](#install).

Toda la documentación en [docs/README.md](docs/README.md).

## <a name="the-models"></a><a name="deepseek-v41-flash-1017-new"></a><a name="minimax-m31-flash-new"></a>Elige tu modelo

El nombre de cada cuantización de Maya empieza por el modelo y sigue con el nivel (XS, S, M o L, según los bits que
conservan los expertos). En `v2.0.0`, indica por separado la **familia** (`--model`) y la **cuantización** (`--quant`)
junto con una carpeta local `--model-dir` descargada de Hugging Face:

- `glm53` (`Maya-S`, `Maya-M`), `ds4` (`Maya-XS`, `Maya-S`), `hy4` (`Maya-XS-8GB`, `Maya-S`, `Maya-M`),
  `ik2` (`Maya-L`, `UD-Q4_K_XL`), `qwen4moe` (`FITQ`, `UD-IQ4_XS`, `Q8_0`) y
  `nemochonk` (`Maya-XS`, `Maya-S`, `Maya-M`, `Maya-L`).
- Ejemplo (inicio limpio): `./setup.sh --from "$BUNDLE" --model glm53 --quant Maya-S --model-dir "$MODEL_DIR"` (o pasa `--index <url-del-indice-firmado>` para instalación en línea, y luego `./maya.sh launch`).
- Los identificadores combinados de la tabla (como `glm-maya-s24` o `nemochonk-maya-xs`) se aplican solo a la versión
  anterior `v1.2.48` (`--engine legacy`).

| Modelo | Cuantización de Maya · ID v1.2.48 | Tamaño | Uso previsto |
| --- | --- | ---: | --- |
| **[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)**<br><sub>zai-org · MIT · 321 B, 18 B activos · hasta 1M de contexto</sub> | **Maya-S** (predeterminada) · `glm-maya-s` | 96.5 GB | Equipos con poca memoria total (RAM y VRAM juntas) |
| | Maya-S24 · `glm-maya-s24` | 94.7 GB | Tarjetas de hasta 24 GB. Quedan unos 1,5 GB más para expertos y la decodificación mejora un 14 % |
| | Maya-XS · `glm-maya-xs` | 73.4 GB | PC con 64 GB de RAM y una tarjeta de 24 GB, con contexto de 128K |
| | Maya-M · `glm-maya-m` | 116 GB | Más memoria disponible. Pensada para llamadas a herramientas y código de interfaz |
| | Maya-M-Derisked · `glm-maya-m-derisked` | 116 GB | Maya-M con una modificación experimental de los pesos de [Blackfrost_AI](https://x.com/Blackfrost_AI) que reduce los rechazos indiscriminados |
| | Maya-L · `glm-maya-l` | 156.3 GB | Para equipos con mucha memoria. Es la más cercana al original |
| **[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**<br><sub>DeepSeek · MIT · 748 B · hasta 1M de contexto · procesa imágenes</sub> | **[Maya-XS](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF)** (recomendada) · `deepseek-1214-maya-xs` | 283 GB | Modelo, borrador y codificador visual en unos 121 GB de memoria. Las tablas de n-gramas se quedan en el SSD. También Intel Arc (experimental) |
| | **[Maya-S](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF)** · `deepseek-1214-maya-s` | 316 GB | Más cercana al original. Unos 149 GB de pesos más el borrador y el codificador visual (unos 154 GB de memoria, con las tablas de n-gramas en el SSD). También Intel Arc (experimental) |
| | **[Maya-M](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF)** · `deepseek-1214-maya-m` | 338 GB | La más cercana a la precisión completa de las tres. Unos 172 GB de pesos más el borrador y el codificador visual (unos 177 GB de memoria, con las tablas de n-gramas en el SSD) |
| | dos GGUF de unsloth, UD-Q4_K_XL y UD-Q8_K_XL · `deepseek-1214-ud-q4_k_xl` ... | 459-467 GB con las tablas | Ambas incluyen las tablas de n-gramas, el borrador y el codificador visual de Maya |
| **[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)**<br><sub>DeepSeek · MIT · 748 B</sub> | **Maya-S** (predeterminada) · `deepseek-maya-s` | 340 GB | Cualquier capacidad de memoria. Lo que no cabe en VRAM y RAM se lee del SSD |
| | Maya-XS (v2) · `deepseek-maya-xs` | 277 GB | Todo el modelo en un PC de 128 GB. Las tablas Engram se quedan en el SSD. La v2 es un 12 % más cercana al original y escribe un 20 % más rápido que la v1, aproximadamente. Vuelve a ejecutar el asistente para actualizar |
| **[Hy4.1-Flash](https://huggingface.co/peasantsmith/Hy4.1-Flash-Maya-GGUF) / [Hy4-Flash](https://huggingface.co/tencent/Hy4-flash)**<br><sub>Tencent · [Tencent Hy License](LICENSE.hy4-flash) · 220 B · hasta 1M de contexto · procesa imágenes · NVIDIA, AMD en Linux</sub> | Maya-XS · `hy4-flash-maya-xs`<br>Maya-S · `hy4-flash-maya-s`<br>Maya-M · `hy4-flash-maya-m`<br>Maya-L · `hy4-flash-maya-l` | 44.8 GB<br>53.0 GB<br>68.4 GB<br>89.5 GB<br>cada una más una tabla de n-gramas de 63.4 GB | Unos 56-64 GB (Maya-XS, tarjetas desde 8 GB), 68-80 GB (Maya-S), 80-96 GB (Maya-M) o 104-128 GB (Maya-L) de RAM + VRAM. Maya-S, M y L requieren tarjetas de al menos 12 GB. La tabla de n-gramas se queda en el SSD |
| **[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)**<br><sub>Thinking Machines · Apache 2.0 · 26 B · hasta 1M de contexto · procesa imágenes · NVIDIA, AMD en Linux</sub> | [Maya-L](https://huggingface.co/peasantsmith/Inkling-2-Mini-Maya-GGUF) GGUF · `inkling-2-mini` | 17.6 GB | Tarjetas desde 8 GB. Los expertos que no caben se quedan en RAM. A partir de 24 GB todo el modelo cabe en VRAM |
| **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)**<br><sub>Qwen · [Apache 2.0](LICENSE.qwen4) · 35 B, 3 B activos · procesa imágenes en CPU y GPU · NVIDIA, AMD en Linux, Intel Arc, CPU</sub> | **Recomendada** [FITQ 4.0 bpw](https://huggingface.co/peasantsmith/Qwen4-35B-A3B-FITQ) · `qwen4-fitq-4.0bpw` (aparece primero en el asistente) - [docs/maya-core/FITQ.md](docs/maya-core/FITQ.md) | 30.2 GB, incluida una tabla de n-gramas de 10.6 GB | Un archivo con su borrador MTP y su tabla de n-gramas. Todos los pesos caben en una GPU de 24 GB. En tarjetas menores, los expertos restantes van a la RAM. Se preselecciona si cabe entre VRAM y RAM |
| | [cuantizaciones GGUF de unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), las 23 · `qwen4` (el asistente sugiere una) o, por ejemplo, `qwen4-ud-q4_k_xl` | 21.3 GB (UD-IQ1_S)<br>36.2 GB (UD-Q4_K_XL)<br>60.0 GB (Q8_0) | La mayor cuantización que cabe en las GPU dejando espacio para un contexto de 256K. Reparto automático de capas entre varias GPU. Los expertos restantes se quedan en RAM o SSD. Si no hay GPU compatible, se usa la CPU. Generación especulativa con MTP y n-gramas |
| | [GGUF GSQ-RCO de ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF): `GSQ-RCO-IQ2_S`, `GSQ-RCO-Q2_K_XL`, `GSQ-RCO-IQ3_XXS`, `GSQ-RCO-IQ3_S` · p. ej. `qwen4-gsq-rco-iq2_s` | 35.2 GB (`IQ2_S`) a 38.4 GB (`IQ3_S`), incluida una tabla de n-gramas de 21.8 GB | Con la tabla de n-gramas Q8_0 de Maya, generación especulativa MTP e imágenes en GPU |
| **[Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)**<br><sub>Mistral AI · Mistral 5 Ecosystem Open-Weight License · 95 B, 7 B activos · hasta 1M de contexto · procesa imágenes · NVIDIA, AMD, Intel Arc (paquete para Windows, compilación local en Linux)</sub> | [Maya-L](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF) · `nemochonk-maya-l` (sin pérdidas) | 60.0 GB (+ 3.3 GB de visión) | Pesos originales. Dos o tres GPU de 32 GB (TP=2/3), una APU Halo de 96-192 GB, Halo más Radeon dedicada, Radeon de 24 GB con RAM o Intel Arc (12 GB + RAM/SSD). Borrador MTP integrado, imágenes bajo demanda y ablación opcional de rechazos |
| | [Maya-M](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF) · `nemochonk-maya-m` (IQ3_S) | 45.9 GB (+ 3.3 GB de visión) | Unos 56-64 GB de RAM + VRAM, dos GPU de 24-32 GB o una APU de 64-96 GB. Maya-L sigue siendo la opción predeterminada si cabe. KL de 0.0197 frente a Maya-L. Mismo borrador MTP integrado, imágenes y ablación opcional de rechazos |
| | [Maya-S](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF) · `nemochonk-maya-s` (IQ2_M) | 38.6 GB (+ 3.3 GB de visión) | Un único archivo para equipos con unos 48-56 GB de RAM + VRAM. Maya-L sigue siendo la opción predeterminada si cabe. KL de 0.0444 frente a Maya-L. Mismo borrador MTP integrado, imágenes y ablación opcional de rechazos |
| | [Maya-XS](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF) · `nemochonk-maya-xs` (IQ2_XXS) | 28.44 GB (+ 3.3 GB de visión) | Un único archivo para equipos con GPU de 8 GB y 24-32 GB de RAM. KL de 0.1172 frente a Maya-L. Mismo borrador MTP integrado, imágenes y ablación opcional de rechazos |

**¿Qué modelo cabe en tu PC?** En [docs/MEMORY.md](docs/MEMORY.md) se indica la memoria recomendada para cada modelo (VRAM + RAM).

Los seis modelos funcionan con NVIDIA desde la V100 o la serie RTX 20 en Linux y Windows, y con AMD en Linux (consulta [Requisitos](#what-you-need)). Hy4.1-Flash / Hy4-Flash funciona en NVIDIA con Linux y Windows, y en AMD con Linux (APU Halo, incluida Gorgon Halo, y tarjetas Radeon). Lee imágenes en todas las tarjetas compatibles, incluidas las de 8 GB. Los tamaños de DeepSeek incluyen las tablas Engram de n-gramas. Otras cuantizaciones comunitarias (los GGUF de unsloth para DeepSeek-V4.1-Flash-1214 y Qwen4-35B-A3B, los EXL3 de LibertAIDAI y turboderp, el Q4_K_M de Hy4-flash de Tencent y UD-Q4_K_XL de unsloth para Inkling 2 Mini) se descargan localmente y se vinculan con `--model-dir` en `v2.0.0` (en `v1.2.48` con `--engine legacy`: `--setup --model hy4-flash-q4_k_m`, `--setup --model inkling-2-mini`; consulta [ajustes](docs/SETTINGS.md#hy4-flash) y [docs/INKLING2.md](docs/INKLING2.md)). Los modelos retirados siguen disponibles en `v1.2.48` ([docs/LEGACY_MODELS.md](docs/LEGACY_MODELS.md)). **Consulta los archivos, borradores, imágenes y opciones de cada modelo en [docs/MODELS.md](docs/MODELS.md).**

## <a name="quality"></a>Calidad

Las cuantizaciones de Maya se crean a partir de los pesos publicados de cada modelo y se comparan con el original.

- **GLM-5.3-Flash · Cuantizaciones de Maya.** Conservan el 97,7-99,2 % de la precisión sin ejemplos del modelo FP8 y eligen el mismo token siguiente en el 83-90 % de los casos (Maya-L, 99,2 % y 90 %). Métodos y mediciones en [MAYA-S](https://github.com/mw00/MayaEngine/blob/v1.2.48/bench/results/MAYA-S.md), [MAYA-S24](https://github.com/mw00/MayaEngine/blob/v1.2.48/bench/results/MAYA-S24.md), [MAYA-M](https://github.com/mw00/MayaEngine/blob/v1.2.48/bench/results/MAYA-M.md) y [MAYA-L](https://github.com/mw00/MayaEngine/blob/v1.2.48/bench/results/MAYA-L.md).
- **DeepSeek V4.1 (1017) · Maya-S** elige el mismo token siguiente que el original el 92,6 % de las veces.
- **Hy4-Flash · Cuantizaciones de Maya.** Coinciden entre el 88,5 % (Maya-XS) y el 96,6 % (Maya-L), con una divergencia KL que baja de 0,16 a 0,012. La [ficha del modelo](https://huggingface.co/peasantsmith/Hy4-Flash-Maya-GGUF) las compara con los GGUF de Tencent.
- **Mistral 5 Nano · Cuantizaciones de Maya.** Maya-L conserva los pesos originales publicados. En texto reservado para evaluación, la divergencia KL frente a Maya-L es de 0.0197 para Maya-M, 0.0444 para Maya-S y 0.1172 para Maya-XS. Cuanto menor sea, mayor es la similitud. Más información en la [ficha del modelo](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF).
- **Modelos históricos de `v1.2.48` (retirados en `v2.0.0`, ver [docs/LEGACY_MODELS.md](docs/LEGACY_MODELS.md)).** **MiniMax M3.1 · Maya-S** coincide en el 87,6 % de los casos de media entre categorías; **Ling-3.2-air · Cuantizaciones de Maya** coinciden en el 88,1 % (Maya-S), el 91,1 % (Maya-M) y el 93,8 % (Maya-L).

Más información en la ficha de cada modelo en [Hugging Face](https://huggingface.co/peasantsmith).

## <a name="how-fast-is-it"></a>¿Qué velocidad alcanza?

Mediciones históricas de la comunidad en `v1.x` en equipos reales, casi siempre con el anterior `./maya.sh --bench` (`v1.2.x`, tres respuestas de 256 tokens con selección voraz y prompt de 8K tokens salvo indicación). Cada fila indica la versión medida; las tablas de `MiniMax-M3.1-Flash`, `Qwen-3.8-Flash-Next (CYBER-FROST)` y `Ling-3.2-air` documentan motores retirados en `v2.0.0` (disponibles en `v1.2.48`). En `v2.0.0`, exporta un informe saneado con `./maya.sh --bench-export report.json` (en `v1.2.48`: `--bench` y `--report`) y abre una [incidencia en GitHub](https://github.com/mw00/MayaEngine/issues).

<details><summary><b>Pruebas de velocidad de GLM-5.3-Flash</b></summary>

| Equipo | Modelo | Decodificación (escritura de la respuesta) | Precarga (lectura del prompt) | Versión | Medición de |
| --- | --- | ---: | ---: | --- | --- |
| **2x RTX 5090 32 GB + RTX 4090 48 GB** (PCIe 5.0 x8, 5.0 x8, 4.0 x4), Core i7-13700K, 188 GB RAM | Maya-S / Maya-M-Derisked (DFlash2), contexto de 32K | **148.6 / 123.4 tokens/s** | 2605 / 2341 tokens/s | v1.1.26 | @prismaillya17 (#498) |
| **2x H100 80 GB** (PCIe 5.0), Xeon Platinum 8488C, 504 GB RAM | Maya-L / Maya-M-Derisked, contexto de 1M | **122.4 / 123.7 tokens/s** | 2099 / 1986 tokens/s | v1.1.11 | @Molyleaf (#258, #259) |
| **4x RTX 4090 24 GB** (PCIe 4.0 x16), Xeon w7-3445, 62 GB RAM | Maya-S24 | **118 tokens/s** | 4129 tokens/s | v1.0.31 | @0xPreDa (#89) |
| **8x RTX 3090 24 GB** (PCIe 4.0, seis x16 y dos x8), EPYC 7402P, 126 GB RAM | EXL3-4.05bpw (DFlash2), contexto de 1M | **117.4 tokens/s** | 1470 tokens/s | v1.1.15 | @MarkMakers (#414) |
| **4x RTX 3090 24 GB** | Maya-S24 / Maya-M (DFlash2), contexto de 256K | **100.8 / 86.5 tokens/s** | 979 / 907 tokens/s | v1.1.19 | @Whamp (#349) |
| **2x A100 80 GB** (PCIe 4.0 x16), EPYC 7742 (una máquina virtual, 25 hilos), 161 GB RAM | Maya-M, contexto de 128K | **91.9 tokens/s** | - | v1.1.19 | @driona-will-fluff (#326) |
| **RTX PRO 6000 Blackwell 96 GB**, Ryzen 7 9800X3D, 61 GB RAM | Maya-M, contexto de 256K | **81.0 tokens/s** | 3102 tokens/s | v1.1.7 | @yundddd (#172) |
| **4x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon E5-2630 v4, 126-504 GB RAM, SATA SSD | Maya-S / Maya-M / Maya-L, contexto de 32K | **69.7 / 67.2 / 43.3 tokens/s** | 730 / 713 / 627 tokens/s | v1.1.36 | @HansStrupat (#327, #340, #653) |
| **6x Tesla V100-SXM2 16 GB** (IBM AC922: 2x POWER9, 183 GB RAM, PCIe 3.0 x2 por tarjeta), RHEL 8 | Maya-S24, contexto de 1M | 69.6 tokens/s | 692 tokens/s (464 con 2K) | v1.1.46 + #753 | @jefflaichunyin (#754) |
| **4x Tesla V100-SXM2 32 GB** (NVLink 2.0) | Maya-S, contexto de 32K | 68.4 tokens/s | 549 tokens/s | v1.1.18 | @jeremiahlangner (#333) |
| **4x Tesla V100-SXM2 16 GB**, Xeon E5-2643 v4, 63 GB RAM | Maya-XS, contexto de 128K | 64.0 tokens/s (tras `--calibrate`) | 596 tokens/s | v1.1.63 | @atollerus-tm (#997) |
| **1x H100 80 GB** (PCIe 5.0 x16), Xeon Platinum 8488C, 504 GB RAM | Maya-M-Derisked, contexto de 1M | 61.4 tokens/s | 2014 tokens/s | v1.1.15 | @Molyleaf (#260) |
| **2x NVIDIA CMP 170HX 64 GB** (PCIe Gen2 x4 por tarjeta), 2x Xeon E5-2690 v4, 91 GB RAM | Maya-M, todos los expertos en VRAM | 61.3 tokens/s | 514 tokens/s | v1.0.6 | @ZackO2o (#22) |
| **2x RTX A6000 48 GB** (PCIe 4.0 x8), Core i9-13900K, 128 GB RAM, SATA SSD | Maya-S / Maya-M / Maya-L, 131K tokens por prompt | 60.7 / 50.9 / 32.1 tokens/s | 1726 / 1629 / 1298 tokens/s (131K) | v1.1.20 | @everson (#371) |
| **4x RTX 4090 24 GB** (PCIe 4.0 x16), Xeon Platinum 8380, 251 GB RAM, SATA SSD | Maya-L, contexto de 1M | **60.6 tokens/s** | 1458 tokens/s (654 con 2K) | v1.1.57 | @oscarlius (#938) |
| **4x AMD Instinct MI100 32 GB** (gfx908, PCIe 4.0 x16 por tarjeta), EPYC 7402, 252 GB RAM | Maya-S24, contexto de 256K | 58.5 tokens/s | 493 tokens/s (455 con 2K) | v1.1.12 | @nsaxploit (#229) |
| **2x RX 7900 XTX 24 GB** (PCIe 4.0 x4 por tarjeta) + **Radeon 8060S** auxiliar (Ryzen AI Max+ 395, 128 GB) | Maya-M, hasta contexto de 512K | 56.0 tokens/s (50.1 tras un prompt de 456K tokens) | 907 tokens/s (114K) | v1.1.25 + #454-#457 | @pepuscz (#458) |
| **2x RTX 5880 Ada 45 GB** (PCIe 4.0 x16), Xeon Gold 5420+, 393 GB RAM | Maya-L, contexto de 256K | 54.5 tokens/s | 1401 tokens/s | v1.1.4 | @vjsyong (#149) |
| **2x NVIDIA CMP 170HX 40 GB** (PCIe Gen2 x16 por tarjeta), Xeon w3-2423, 128 GB DDR5 | Maya-S, contexto de 128K | 54.3 tokens/s | 831 tokens/s | v1.1.15 | @nvsofts (#263) |
| **2x RTX 3090 24 GB** (PCIe 4.0 x16, NVLink, potencia limitada a 252 W), Threadripper PRO 3975WX, 512 GB RAM | Maya-M / Maya-L, contexto de 128K | 54.1 / 40.3 tokens/s | 936 / 850 tokens/s | v1.1.23 | @ksim63-gif (#404) |
| **2x RTX 3090 24 GB** (PCIe 4.0 x16, potencia limitada a 225 W), Threadripper 3970X, 128 GB RAM | Maya-S24 | 53.0 tokens/s | 885 tokens/s | v1.1.2 | @briepala (#135) |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon E5-2696 v3, 128 GB DDR3L, Windows 10 | Maya-S, contexto de 128K | 52.9 tokens/s | 616 tokens/s | v1.1.20 | @noahark (#346) |
| **RTX 3090 24 GB + RTX 3060 12 GB** (PCIe 4.0 x16, reparto por capas), Threadripper PRO 3975WX, 247 GB RAM, Ubuntu 26.04.1 | Maya-S24, contexto de 1M, MTP, con ajustes | 51.7 tokens/s | 843 tokens/s (553 con 2K) | v1.2.22 | @zeljkokalezic (#1820) |
| **2x NVIDIA A30 24 GB** (PCIe 4.0 x16 por tarjeta, 165 W), Xeon Gold 6338 (128 hilos), 377 GB RAM, Ubuntu 24.04 | Maya-S24, contexto de 32K, MTP | 50.8 tokens/s | 843 tokens/s (585 con 2K) | v1.1.93 | @privat (#1517) |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 253 GB RAM, Windows 11 | Maya-L, contexto de 512K | 48.8 tokens/s | 3810 tokens/s | v1.1.43 | @Andrey0710 (#730) |
| **4x Tesla V100 32 GB** (PCIe 3.0 x16), 24 CPU núcleos, límite de 100 GiB de RAM | Maya-L, contexto de 32K | 48.3 tokens/s (tras `--calibrate`) | 499 tokens/s | v1.1.3 | @areslp ([#130](https://github.com/mw00/MayaEngine/issues/130)) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201), Core i5-13500, 96 GB DDR5 | Maya-S, contexto de 128K | 45.2 tokens/s | 848 tokens/s | v1.1.57 | @rim-jaynor (#942) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201, PCIe 4.0 x16 por tarjeta, 240 W), EPYC 7313, 256 GB RAM | Maya-M-Derisked, contexto de 256K | 44.4 tokens/s | 703 tokens/s | v1.1.28 | @knoodrake (#509) |
| **4x RTX 3090 24 GB** (PCIe 4.0 x8 tras un único conmutador), Xeon Platinum 8260M, 376 GB RAM | Maya-L, contexto de 1M | 44.2 tokens/s (con ajustes) | 698 tokens/s | v1.1.17 | @foureight84 (#302) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201, PCIe 4.0 x8 por tarjeta), Ryzen 5 3600, 64 GB RAM | Maya-S24 / Maya-M-Derisked, contexto de 256K | 44.1 / 24.9 tokens/s | 704 / 617 tokens/s | v1.1.20 | @gegnep (#395) |
| **2x RTX 3090 24 GB** (PCIe 4.0 x16, potencia limitada a 250 W), EPYC 7452, 256 GB RAM | Maya-M / Maya-L, contexto de 128K | 44.0 / 30.2 tokens/s | 860 / 801 tokens/s | v1.1.4 | @orochifj (#165) |
| **8x AMD Instinct MI50 32 GB** (gfx906, PCIe), EPYC 7K62, 112 GB RAM | Maya-L, contexto de 128K | 43.3 tokens/s | 288 tokens/s | v1.1.52 | @abluesheep (#830) |
| **2x RTX 3090 24 GB** (PCIe 4.0 x8 por tarjeta), Ryzen 7 5800X3D, 126 GB RAM, NVMe | Maya-S24, contexto de 256K | 42.9 tokens/s | 879 tokens/s (411 con 2K) | v1.1.25 | @drrck82 (#169) |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 253 GB RAM, Windows 11 | Maya-L, sesión de agente de programación de 265K a 482K tokens | 42.4 tokens/s (mediana de 51 respuestas) | - | v1.1.53 | @Andrey0710 (#873) |
| **2x RTX 4090 24 GB** (PCIe 3.0 + 4.0 x16), 2x Xeon Silver 4309Y, 188 GB RAM | Maya-S24 | 40.5 tokens/s | 1271 tokens/s | v1.1.0 | @fuad00 (#122) |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 4.0 x16), Ryzen 5 5600, 92 GB DDR4 | Maya-L, contexto de 1M | 39.6 tokens/s | 2708 tokens/s (3246 en caliente) | v1.1.28 | @QueTensors (#532) |
| **4x Tesla T10 15 GB** (PCIe 3.0 x16), Xeon E5-2680 v4, 63 GB RAM | Maya-S24, contexto de 100K | 38.4 tokens/s | 393 tokens/s | v1.1.16 | @zeallag (#291) |
| **RTX 5090 32 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 96 GB DDR5, Windows 11 | Maya-XS, contexto de 64K, con ajustes | 36.8 tokens/s | 2884 tokens/s (1608 con 2K) | v1.1.74 | @ahostbr (#1177) |
| **4x Tesla V100-SXM2 16 GB + RTX 3060 12 GB** (V100 en malla completa NVLink 2.0, PCIe 3.0 x4 por tarjeta al host, 3060 solo por PCIe), Ryzen 9 9950X, 123 GB RAM | Maya-M, contexto de 256K, MTP | 35.9 tokens/s | 497 tokens/s (292 con 2K) | v1.1.90 | @pavelrzn (#1484) |
| **2x Tesla V100 32 GB** (PCIe 3.0 x16 por tarjeta, potencia limitada a 150 W), EPYC 7V12, 256 GB DDR4-3200 | Maya-L, contexto de 128K | 34.9 tokens/s (tras `--calibrate`) | 589 tokens/s | v1.1.52 | @scranst (#939) |
| **2x Tesla V100 32 GB** (PCIe 3.0 x8 por tarjeta), Ryzen 9 7945HX3D, 96 GB RAM | Maya-M / Maya-L | 33.8 / 13.3 tokens/s | 490 / 372 tokens/s | v1.1.11 | @nkhaooat (#208) |
| **RTX 3090 24 GB + RTX 3060 12 GB** (PCIe 4.0 x16), EPYC 7702P (8 canales DDR4), 141 GB RAM (una máquina virtual) | Maya-M, contexto de 128K | 33.7 tokens/s | 682 tokens/s | v1.1.4 | @erikash (#157) |
| **2x RX 9070 16 GB** (gfx1201, PCIe x8 por tarjeta), Ryzen 9 9950X, 89 GB RAM | Maya-S24, contexto de 128K, con ajustes | 33.0 tokens/s | 562 tokens/s | v1.1.56 | @bob-u (#934) |
| **AMD Gorgon Halo** (Ryzen AI Max+ PRO 495, 192 GB de memoria unificada, 160 GB para la GPU), Windows 11 | Maya-S, contexto de 32K | 31.5 tokens/s | 342 tokens/s | v1.1.37 | @tobitege (#663) |
| **RTX 5090 32 GB**, Ryzen 9 7950X, 96 GB DDR5 | Maya-M | 30+ tokens/s | ~2000 tokens/s | antes de v1.0.30 | @siganos (#43) |
| **2x RTX 3090 24 GB** (PCIe 4.0 x16, NVLink), Threadripper PRO 3955WX, 247 GB RAM | EXL3-3.05bpw, contexto de 128K | 29.2 tokens/s | - | v1.1.9 | @catonooka (#187) |
| **2x Tesla P40 24 GB** (Pascal, PCIe 3.0 x16), EPYC 7302P (una máquina virtual), 184 GB RAM | Maya-S24 / Maya-L | 28.0 / 16.9 tokens/s | 202 / 194 tokens/s | v1.1.11 + #214 | @Jw88888 (#212) |
| **RX 7900 XTX 24 GB + Radeon 8060S** auxiliar (Ryzen AI Max+ 395, 128 GB) | Maya-S24, 114K tokens por prompt | 27.5 tokens/s | 836 tokens/s (114K) | v1.1.17 | @pepuscz (#311) |
| **1x RTX 3090 24 GB** (PCIe 4.0 x16), EPYC 7702P (8 canales DDR4), 141 GB RAM (una máquina virtual) | Maya-M, contexto de 128K | 27.0 tokens/s | 1069 tokens/s | v1.1.4 | @erikash (#157) |
| **RTX 4080 SUPER 32 GB** (tarjeta modificada a 32 GB), Threadripper 3970X, 157 GB RAM, SATA SSD | Maya-S24, contexto de 262K | 26.7 tokens/s | 1552 tokens/s | v1.1.11 | @Micro-ATP (#200) |
| **3x Tesla V100 16 GB** (PCIe 3.0 x16), 2x Xeon E5-2690 v4, 62 GB RAM | Maya-S, contexto de 128K | 26.6 tokens/s | 497 tokens/s | v1.1.11 | @saatvik-viniak (#211) |
| **4x RTX 3080 20 GB**, 64 GB DDR4 | Maya-M, contexto de 512K | 26.3 tokens/s (un día de uso) | - | v1.0.33 | @CoolJohn-lab (#104) |
| **1x RTX 3090 24 GB** (potencia limitada a 225 W), Threadripper 3970X, 128 GB RAM | Maya-S24 | 26.0 tokens/s | 913 tokens/s | v1.1.2 | @briepala (#135) |
| **1x L40S 48 GB** (vGPU), Xeon Platinum 8580 (una máquina virtual, 32 vCPUs), 504 GB RAM | UD-Q4_K_XL / UD-Q5_K_XL / Q8_0, contexto de 512K | 26.0 / 22.3 / 17.8 tokens/s | 1987 / 1877 / 1750 tokens/s (185K) | v1.1.32 | @talisp (#577) |
| **RTX 4090 24 GB** (PCIe 4.0 x16), 2x Xeon Silver 4310, 251 GB RAM | Maya-S24, contexto de 32K | 25.7 tokens/s | 1963 tokens/s | v1.1.24 | @oscarlius (#420) |
| **RTX PRO 4000 Blackwell 24 GB**, Core i9-13900K, 128 GB DDR5 | Maya-S24 | 24.7 tokens/s | 1146 tokens/s | v1.1.7 | @morrisfamily (#174) |
| **2x Tesla V100 16 GB** (PCIe 3.0 x16), 2x Xeon E5-2696 v4, 128 GB DDR3-1866 | Maya-M, contexto de 256K | 24.6 tokens/s (muestreo normal) | 1092 tokens/s (12K) | v1.1.49 | @c200762620-max (#790) |
| **RTX 5090 32 GB** (PCIe 5.0 x16), Core i9-13900K, 64 GB RAM, Windows 11 | Maya-S, contexto de 128K | 23.0 tokens/s | 2173 tokens/s | v1.1.3 | @gianbing (#139) |
| **4x Tesla T4 16 GB**, Xeon E5-2660 v2, 220 GB RAM | Maya-S | 22.6 tokens/s | 416 tokens/s | v1.0.16 | @ksanislo (#36) |
| **2x RTX 2080 Ti 22 GB** (modificada, NVLink, PCIe 3.0 x16, 250 W), Xeon E5-2686 v4, 247 GB RAM, SATA SSD | Maya-M, contexto de 1M | 22.0 tokens/s | 533 tokens/s | v1.1.36 | @blackxwhite88 (#675) |
| **Radeon AI PRO R9700 32 GB** (gfx1201), Core i5-14400F, 128 GB RAM | Maya-S | 21.4 tokens/s | - | v1.1.12 | @potatopote-debug (#213) |
| **1x NVIDIA CMP 170HX 64 GB** (PCIe Gen2 x16), Core i7-9700K, 32 GB RAM | Maya-S24, contexto de 32K | 20.6 tokens/s | 797 tokens/s | v1.1.8 | @Kanorin-chan (#281) |
| **2x Quadro RTX 5000 16 GB** (Turing, PCIe 3.0 x16 por tarjeta, 200 W), Xeon W-2133, 94 GB RAM | Maya-S, contexto de 128K | 18.8 tokens/s | 494 tokens/s | v1.1.39 | @arpleasa (#707) |
| **AMD Radeon 8060S** (Ryzen AI Max+ 395, 128 GB, 96 GB para la GPU), Windows 11 | Maya-S | 18.3 tokens/s | 320 tokens/s | v1.0.30 | @LIN-LAB-AI (#102) |
| **2x Tesla V100-SXM2 16 GB** (PCIe 3.0 x16, potencia limitada a 225 W), EPYC 7302, 123 GB DDR4, Ubuntu 22.04 | Maya-M, contexto de 32K, generación especulativa MTP | 18.3 tokens/s (tras `--calibrate`) | 630 tokens/s (244 con 2K) | v1.1.84 | @PurPotato (#1383) |
| **RTX 3090 Ti 24 GB** (PCIe 3.0 x16, una máquina virtual), EPYC 7302P, 240 GB RAM | Maya-L, contexto de 32K | 18.2 tokens/s (con ajustes, #177) | 791 tokens/s | v1.1.7 | @Jw88888 (#177) |
| **3x Tesla P100 16 GB** (Pascal, PCIe 3.0 x8, 3.0 x8, 2.0 x4), Ryzen 5 2600, 64 GB RAM | Maya-S24, contexto de 64K | 17.9 tokens/s | 105 tokens/s | v1.1.28 + #479 | @maxlawrie (#504) |
| **2x RX 6800 16 GB** (gfx1030, PCIe 3.0 x16 por tarjeta), Core i9-7980XE, 256 GB DDR4-2666 | Maya-L, contexto de 1M | 16.7 tokens/s | 195 tokens/s | v1.1.56 | @digitalhomesteader (#895) |
| **RTX 4090 24 GB**, Ryzen 7 9700X, 64 GB RAM | Maya-S24, contexto de 32K | 16.6 tokens/s | 1320 tokens/s | antes de v1.1.17 | @MagikEh (#274) |
| **RTX 5070 12 GB** (PCIe 4.0 x16), EPYC 7302 (DDR4 de 4 canales), 126 GB RAM | Maya-S24, contexto de 64K | 16.6 tokens/s | 323 tokens/s | v1.1.45 | @hugou74130 (#755) |
| **NVIDIA DGX Spark** (GB10, 121 GB de memoria unificada) | Maya-S, contexto de 128K | 16.5 tokens/s | ~730 tokens/s (prompt de 6K) | v1.1.15 | @ericoh88 (#282) |
| **RTX 4090 24 GB**, Ryzen 9 9950X3D, 192 GB DDR5, Windows 11 | Maya-L, contexto de 128K | 16.4 tokens/s | 1371 tokens/s | v1.0.24 | @npc97 (#63) |
| **Radeon AI PRO R9700 32 GB** (gfx1201, en una máquina virtual KVM), Ryzen 9 7900 (20 vCPU), 128 GB RAM | Maya-M, contexto de 256K | 15.6 tokens/s | 404 tokens/s (369 con 2K) | v1.1.70 | @paq85 (#1093) |
| **RTX A4000 16 GB** (potencia limitada a 110 W), Core i7-14700, 64 GB DDR5-5600 | Maya-XS, contexto de 256K, sesión real de programación | 15.2 tokens/s (15.6 con 32K) | 573 tokens/s (21K tokens) | v1.1.64 | @kai-r (#999) |
| **RTX 5090 Laptop 24 GB**, Core Ultra 9 275HX, 64 GB RAM, Windows 11 (portátil) | Maya-S24 | 14.5 tokens/s | 994 tokens/s | v1.0.30 | @klvnblst (#67) |
| **RTX 3090 24 GB** (PCIe 4.0 x16, límite de potencia 262.5 W), Ryzen 5 5600X, 64 GB DDR4, Windows 11 | Maya-XS, contexto de 128K, generación especulativa desactivada | 13.3 tokens/s (tras `--calibrate`) | 1049 tokens/s (574 con 2K) | v1.1.86 | @ByteJuggler (#1429) |
| **2x RTX 4060 Ti 16 GB** (PCIe 3.0 x8 por tarjeta), Core i7-10700K, 128 GB DDR4, SATA SSD | UD-IQ3_XXS, contexto de 128K | 13.0 tokens/s | 385 tokens/s | v1.1.42 | @oisee (#723) |
| **RTX 4090 24 GB**, Core i9-13900K, 64 GB DDR5-6000, Windows 11, dos NVMe | Maya-S24, contexto de 256K, 4 GB de RAM reservados, generación especulativa desactivada | 12.15 tokens/s | 1,118.5 tokens/s (298 con 2K) | v1.2.22 | @Vyviel (#1825) |
| **Quadro P5200 16 GB** (Pascal, portátil: HP ZBook 17 G5, PCIe 3.0 x16), Core i7-8850H, 64 GB DDR4-2667, Windows 11 | Maya-XS, contexto de 32K, generación especulativa desactivada | 5.5 tokens/s | 95 tokens/s (92 con 2K) | v1.1.88 + #1431 | @Haukr777 (#1440) |

</details>

<details><summary><b>Pruebas de velocidad de DeepSeek-V4.1-Flash</b></summary>

| Equipo | Modelo | Decodificación (escritura de la respuesta) | Precarga (lectura del prompt) | Versión | Medición de |
| --- | --- | ---: | ---: | --- | --- |
| **8x RTX 5090 32 GB**, Xeon Gold 6530, 1 TB RAM | Maya-S, contexto de 512K, `--parallel 4` | **184.2 tokens/s** | 2510 tokens/s | v1.1.34 | @etevrfed34-commits (#585) |
| **4x RTX 4090 24 GB** (PCIe 4.0 x16, BAR1 P2P, 300 W por tarjeta, `--tp 2`), 2x Xeon Platinum 8380, 251 GB RAM, SSD | Maya-S de 1214 (IQ4_NL Engram en RAM), contexto de 1M, `--parallel 4`, DSpark (prueba de API) | **130-211 tokens/s** (código, 108-132 texto, 170-187 con 362K, 172 con 728K) | **6,168-6,845 tokens/s** (128K-362K en frío, 5,890 con 728K) | v1.2.35 + #1845, #2007, #2012, #2044, #2045, #2096 + parches locales | @oscarlius |
| **2x H100 80 GB** (PCIe 5.0 x8 y x16), Xeon Platinum 8488C, 504 GB RAM, Debian 13 | Maya-M, contexto de 1M, FP4 KV, DSpark, `--tp 2 --parallel 4` | **179.2 tokens/s** | 3852 tokens/s (1965 con 2K) | v1.2.35 | @Molyleaf (#2047) |
| **1x RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Core i9-14900K, 192 GB RAM, Windows 11 | Maya-S de 1214, contexto de 256K, DSpark (prueba de API) | **102.5 tokens/s** (breve, 101.4 con 80K, 107.7 en caliente) | **5,915 tokens/s** (80K en frío, 6,126 en caliente) | v1.2.39 | @DikiyLifter (#2182) |
| **10x RTX 3090 24 GB** (paralelismo tensorial 2, PCIe 4.0 x4 por tarjeta, 200 W), Xeon (24 hilos), 64 GB RAM | EXL3 2.9 bpw, contexto de 1M | **97.0 tokens/s** | 2390 tokens/s (128K) | v1.1.28 | @DoktorMincs (#494) |
| **2x RTX 3090 24 GB + 1x RTX PRO 5000 Blackwell 48 GB**, EPYC 7302P, 224 GB DDR4-2666, Arch Linux | Maya-XS, contexto de 1M, DSpark | **91.3 tokens/s** | 1344 tokens/s (716 con 2K) | v1.1.93 | @apriori (#1552) |
| **4x RTX 4090 24 GB** (350 W por tarjeta), EPYC 7702, 252 GB RAM | Maya-S, contexto de 256K, DSpark | 89.8 tokens/s | 1101 tokens/s (523 con 2K) | v1.1.74 | @morlz (#1096) |
| **RTX 6000D 85 GB** (PCIe 5.0 x16), Threadripper PRO 9965WX, 251 GB RAM | EXL3 2.9 bpw, contexto de 512K | **89.3 tokens/s** | 1687 tokens/s (2836 con 33K) | v1.1.25 | @Ross-Yang-94 (#423) |
| **1x RTX 4090 48 GB** (PCIe 4.0 x16), EPYC 9B14, 283 GB RAM | Maya-S, contexto de 256K | 87.9 tokens/s | 1414 tokens/s (450 con 2K) | v1.1.65 | @wangminle (#1021) |
| **2x A100-SXM4 80 GB**, Xeon Platinum 8360Y, 1 TB RAM | Maya-S, contexto de 1M | **87.4 tokens/s** | 2084 tokens/s | v1.1.34 | @SunYong0821 (#445, #594) |
| **5x RTX 4090 24 GB** (300 W por tarjeta), EPYC 7763, 504 GB RAM | Maya-S, contexto de 256K, DSpark | 84.1 tokens/s | 1013 tokens/s (446 con 2K) | v1.1.74 | @morlz (#1096) |
| **2x RX 7900 XTX 24 GB** (paralelismo tensorial 2, PCIe 4.0 x4 por tarjeta) + **Radeon 8060S** auxiliar (Ryzen AI Max+ 395, 128 GB), modelo en un NVMe USB4 | Maya-XS (v2), contexto de 512K, `DS4_INDEX_TC=1` | **82.5 tokens/s** | 1587 tokens/s (130K, 663 con 8K) | v1.1.50 + #801 | @pepuscz (#797) |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 253 GB RAM, Windows 11 | Maya-S, contexto de 256K | 72.3 tokens/s | 1757 tokens/s | v1.1.43 | @Andrey0710 (#737) |
| **2x RX 7900 XTX 24 GB** (paralelismo tensorial 2, PCIe 4.0 x4 por tarjeta) + **Radeon 8060S** auxiliar (Ryzen AI Max+ 395, 128 GB), modelo en un NVMe USB4 | EXL3 2.25 bpw, contexto de 1M, DSpark | 69.4 tokens/s | 1801 tokens/s (120K, 932 con 8K) | v1.1.56 + #867, #904, #945, #967, #968 | @pepuscz (#969) |
| **2x RTX PRO 5000 Blackwell 72 GB**, Ryzen 9 9950X3D, 249 GB DDR5 | Maya-S, contexto de 512K | 68-71 tokens/s (texto), hasta 162 (código), con ajustes | ~3700 tokens/s (42K) | v1.1.28 | @realsquall1980-art (#424) |
| **4x RTX 4090 24 GB** (PCIe 4.0 x16), 2x Xeon Platinum 8380, 251 GB RAM, SATA SSD | Maya-S, contexto de 256K | **67.5 tokens/s** | 1087 tokens/s (400 con 2K) | v1.1.51 | @oscarlius |
| **2x RX 7900 XT 20 GB** (paralelismo tensorial 2, PCIe 4.0 x4 por tarjeta) + **Radeon 8060S** auxiliar (Ryzen AI Max+ 395, 128 GB), NVMe interno | Mia-AiLab EXL3 2.5 bpw (1214), contexto de 512K, DSpark, sin pérdidas | 63.9 tokens/s (estable, 44.1 en frío, 43.4 `--bench`) | 1,653 tokens/s (120K, 1,605 con 160K, 739 con 8K `--bench`) | v1.2.21 + #1901, #1936, #2078, #2081 | @zyYuc (#2083) |
| **1x A100-SXM4 80 GB**, Xeon Platinum 8360Y, 1 TB RAM | Maya-S, contexto de 1M | 60.2 tokens/s | 241 tokens/s | v1.1.34 | @SunYong0821 (#594) |
| **3x Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-XS de 1214, contexto de 256K, DSpark | 58.3 tokens/s | 842 tokens/s (475 con 2K) | v1.2.17 | responsable del proyecto |
| **2x NVIDIA CMP 170HX 80 GB** (desbloqueada, 225 W por tarjeta, TP=2, PCIe 3.0 x16), 2x Xeon E5-2673 v4, 188 GB RAM | Maya-S (expertos IQ2_XXS, denso Q8_0), contexto de 65K, DSpark + búsqueda por sufijos (prueba de API, prompt de 32K, 512 tokens) | 58-169 tokens/s (60 texto, 133 Python, 169 repetitivo) | 2,147-3,559 tokens/s (32K, 2,182 texto, 2,875 Python, 3,559 repetitivo) | v1.2.22 | @weicj (#1824) |
| **2x NVIDIA CMP 170HX 64 GB**, EPYC 7R13, 512 GB RAM | Maya-S, contexto de 1M | 57.4 tokens/s | 360 tokens/s (117 con 2K) | v1.1.58 | @uris-code1 (#961) |
| **1x RTX 4080 SUPER 32 GB** (tarjeta modificada a 32 GB, PCIe 4.0 x16), EPYC 7713P, 256 GB DDR4-2666, Ubuntu 24.04 | Maya-M de 1214, contexto de 1M, DSpark | 54.3 tokens/s | 1,031 tokens/s (359 con 2K) | v1.2.25 | @Vrownie (#2295) |
| **RTX 3090 24 GB + RTX 3060 12 GB** auxiliar (PCIe 4.0 x16), Threadripper PRO 3975WX, 247 GB RAM, Ubuntu 26.04.1 | Maya-S de 1214, contexto de 1M, DSpark | 53.7 tokens/s | 1,136 tokens/s (401 con 2K) | v1.2.19 | @zeljkokalezic (#1809) |
| **4x AMD Instinct MI100 32 GB** (gfx908, PCIe 4.0 x16 por tarjeta), EPYC 7402, 252 GB RAM | Maya-XS, contexto de 32K | 51.8 tokens/s | 172 tokens/s | v1.1.22 | @nsaxploit (#396) |
| **4x RTX 3090 24 GB** (PCIe 3.0, frecuencia de SM limitada a 1500 MHz), Threadripper 1950X, 126 GB RAM | Maya-S, contexto de 256K | 50-53 tokens/s (código), 40-43 (texto) | 947 tokens/s (10K), 1954 (90K) | v1.1.26 | @mgabor3141 (#448) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201, PCIe x16), EPYC 74F3, 512 GB DDR4 ECC, Linux, ROCm 7.2.1 | Maya-S, contexto de 512K, FP4 KV, DSpark, `--parallel 4 --tp 2`, DMA + DSpark VRAM cap | 49.1 tokens/s (57.4 entre 4 flujos) | 845 tokens/s (6.7K) | v1.2.13 | @eiknarf88 (#1708) |
| **2x NVIDIA A40 48 GB** (PCIe 4.0 x16), 2x Xeon Gold 6330, 256 GB RAM, Windows Server 2022 | Maya-S, contexto de 256K | 48.9 tokens/s (con ajustes) | ~660 tokens/s (3K) | v1.1.28 | @yjyz1011 (#508) |
| **2x RX 7900 XTX 24 GB** (paralelismo tensorial 2, PCIe 4.0 x4 por tarjeta) + **Radeon 8060S** auxiliar (Ryzen AI Max+ 395, 128 GB), modelo en un NVMe USB4 | EXL3 2.25 bpw, contexto de 1M, DSpark | 48.6 tokens/s | 650 tokens/s (8K) | v1.1.56 | @pepuscz (#905) |
| **2x RTX PRO 6000 Blackwell 96 GB** (paralelismo tensorial 2, PCIe 5.0), Core Ultra 7 270K Plus, 188 GB DDR5 | UD-Q8_K_XL, contexto de 1M, DSpark | 48.3 tokens/s | 1245 tokens/s (3360 con 48K) | v1.1.51 | @markrussi (#819) |
| **2x RTX 3090 24 GB**, EPYC 7413, 256 GB RAM, Debian testing | Maya-M de 1214, contexto de 256K | 48.1 tokens/s | 953 tokens/s (8K `--bench`) | v1.2.43 | @FidoWue (#2280) |
| **RTX 5090 32 GB** (600 W, PCIe 5.0 x16) + **2x RTX 3090 24 GB** (unos 297 W por tarjeta, curva plana de 787 mV), Threadripper PRO 9965WX (con overclocking, 5.4 GHz en todos los núcleos), 255 GB DDR5-6400, Windows 11 | UD-Q3_K_XL, contexto de 384K, DSpark | 47.2 tokens/s | 566 tokens/s (8K) | v1.1.76 | @kyle-see (#1242) |
| **RTX 5090 32 GB** (PCIe 5.0 x16) + **2x Quadro RTX 8000 48 GB** (OCuLink / USB4, Gen3 x2), Ryzen 9 9950X3D, 64 GB DDR5-6000, Linux | UD-IQ1_M de 1214 (paquete manual), contexto de 64K | 45.7 tokens/s | 712 tokens/s (433 con 2K) | v1.2.19 | @KCrawford100 (#1776) |
| **RTX 4090 24 GB** (PCIe 4.0 x8), Ryzen 9 9950X3D, 192 GB DDR5 | Maya-XS, contexto de 64K | 44.1 tokens/s | 539 tokens/s | v1.1.27 | @naeq (#503) |
| **4x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon E5-2630 v4, 504 GB RAM | Maya-S / UD-Q4_K_XL / UD-Q8_K_XL, contexto de 64K | 44.0 / 28.6 / 29.7 tokens/s | 592 / 236 / 233 tokens/s | v1.1.49 | @HansStrupat (#785) |
| **2x RTX 4090 D 48 GB** (300 W por tarjeta, PCIe 4.0 x16), EPYC 7452, 512 GB RAM | EXL3 2.9 bpw, contexto de 256K, DSpark | 43.7 tokens/s | 1236 tokens/s (669 con 2K) | v1.1.76 | @handmade0octopus (#1006) |
| **RX 7900 XTX 24 GB** (PCIe 4.0 x4) + **Radeon 8060S** auxiliar (Ryzen AI Max+ 395, 128 GB), modelo en un NVMe USB4 | EXL3 2.25 bpw, contexto de 1M, DSpark | 43.3 tokens/s | 371 tokens/s (8K) | v1.1.56 | @pepuscz (#908) |
| **1x L40S 48 GB** (vGPU), Xeon Platinum 8580 (una máquina virtual, 32 vCPUs), 504 GB RAM | UD-Q8_K_XL, contexto de 256K | 43.2 tokens/s | 1862 tokens/s (174K) | v1.1.32 | @talisp (#577) |
| **AMD Gorgon Halo** (Ryzen AI Max+ PRO 495, 192 GB de memoria unificada, 160 GB para la GPU), Windows 11 | orcarouter abliterated Mix-128G, contexto de 256K, DSpark | 43.2 tokens/s | 453 tokens/s | v1.1.37 | @tobitege (#663) |
| **2x RX 7900 XTX 24 GB** (paralelismo tensorial 2, PCIe 4.0 x4 por tarjeta) + **Radeon 8060S** auxiliar (Ryzen AI Max+ 395, 128 GB), modelo en un NVMe USB4 | Maya-S, contexto de 512K, `DS4_INDEX_TC=1` | 41.7 tokens/s (49.4 tras un prompt de 130K tokens, en caché) | 1378 tokens/s (130K, 478 con 8K) | v1.1.48 + #801 | @pepuscz (#797) |
| **RTX 3090 24 GB + RTX 3060 12 GB** auxiliar (PCIe 4.0 x16), Threadripper PRO 3975WX, 247 GB RAM, Ubuntu 26.04.1 | Maya-XS de 1017, contexto de 1M, DSpark (512 tokens por respuesta) | 40.5 tokens/s | 1,115 tokens/s (1,630 con 32K, 1,782 con 64K) | v1.2.19 | @zeljkokalezic (#1791) |
| **1x L40S 48 GB** (vGPU), 32 vCPUs, 503 GB RAM, Ubuntu 22.04 | UD-Q8_K_XL de 1214 (paquete manual), contexto de 1M, DSpark, `--parallel 2` | 40.0 tokens/s | 1,303 tokens/s (2,148 con 32K, 2,353 con 128K) | v1.2.18 | @talisp (#1753) |
| **4x RTX 3090 24 GB** (PCIe 4.0 x16), Threadripper PRO 3975WX, 502 GB RAM | UD-Q8_K_XL, contexto de 256K | 37.1 tokens/s | 596 tokens/s | v1.1.50 | @bandito1 (#766) |
| **2x AMD Radeon 8060S** (128 GB de memoria unificada cada uno, dos nodos por USB4), Ryzen AI Max+ 395 | Maya-XS, contexto de 1M, DSpark, vector local de ablación | 36.5 tokens/s | 672 tokens/s (495 con 2K) | v1.2.27 + parche local USB4 | @rjnevins (#2102) |
| **4x RX 7900 XT 20 GB** (gfx1100, `--tp 4`, con ajustes), 2x Xeon E5-2699C v4 (Dell T7910), 1 TB DDR4-2400 | UD-Q4_K_XL | 35.0 tokens/s | - | v1.1.32 | @Cass67 (#566) |
| **1x GTX 1080 Ti 11 GB + 1x RTX 2060 6 GB**, EPYC 9654, 256 GB RAM, Ubuntu | Maya-S de 1214, contexto de 128K, DSpark + búsqueda por sufijos, `--parallel 2`, con ajustes (`DS4_SPLIT=36,4`) | 34.4 tokens/s | 108 tokens/s (8K) | v1.2.39 | @tannerln7 (#2254) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201, PCIe 3.0 x16 por tarjeta), Xeon E5-2690 v4, 126 GB RAM | Maya-XS, contexto de 256K | 34.0 tokens/s | 444 tokens/s | v1.1.55 | @imaginitivename (#890) |
| **2x RTX 3090 24 GB** (PCIe 4.0 x8, 270 W), Core Ultra 7 265K, 192 GB DDR5 | Maya-S, contexto de 1M, con ajustes | 33.3 tokens/s | 467 tokens/s | v1.1.35 | @Jellepepe (#614) |
| **2x RX 7900 XTX 24 GB** (paralelismo tensorial 2, PCIe 4.0 x4 por tarjeta) + **Radeon 8060S** auxiliar (Ryzen AI Max+ 395, 128 GB), modelo en el NVMe interno | LibertAIDAI EXL3 2.9 bpw, contexto de 1M, DSpark | 32.6 tokens/s | 1455 tokens/s (160K, 376 con 8K) | v1.1.56 + #867, #904, #945, #967, #968 | @pepuscz (#987) |
| **2x Tesla V100 16 GB** (PCIe 3.0 x16), 2x Xeon E5-2696 v4, 128 GB DDR3-1866 | Maya-XS (v2), contexto de 256K, DSpark | 32.0 tokens/s | 420 tokens/s | v1.1.51 | @c200762620-max (#815) |
| **RTX 5070 12 GB** (PCIe 4.0 x16), EPYC 7302 (DDR4 de 4 canales-2666), 126 GB RAM, Ubuntu 24.04 | Maya-XS de 1214, contexto de 128K, DSpark | 32.0 tokens/s | 1094 tokens/s (459 con 2K) | v1.2.21 | @hugou74130 (#1812) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201, paralelismo tensorial 2), 2x Xeon E5-2696 v3, 252 GB DDR4, Ubuntu 26.04.1, ROCm 7.14.1 | Maya-M de 1214, contexto de 256K, DSpark, `MAYA_DS4_TP_GGUF_UNEVEN=1` (con ajustes) | 30.7 tokens/s (27-55 en caliente) | 690 tokens/s (210 con 2K) | v1.2.44 | @acmebiella-spec (#2309) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201, paralelismo tensorial 2), 2x Xeon E5-2696 v3, 252 GB RAM, Ubuntu 26.04.1 | LibertAIDAI EXL3 2.9 bpw (1214), contexto de 262K, DSpark | 25.7 tokens/s (en frío `--bench`, ~40 en caliente) | 725 tokens/s (8K, 232 con 2K) | v1.2.35 + parche local del servidor | @acmebiella-spec (#2036) |
| **Tesla V100 32 GB** (PCIe 3.0 x16, potencia limitada a 150 W), Xeon E5-2680 v4, 128 GB DDR4-2400 | Maya-XS (v2) | 24.5 tokens/s | 510 tokens/s tras `--calibrate` (355 antes) | v1.1.61 | @wairentiun (#978) |
| **Radeon AI PRO R9700 32 GB** (gfx1201, en una máquina virtual Proxmox), Ryzen 9 7900 (20 vCPU), 126 GB RAM | Maya-XS (v2), contexto de 256K | 23.9 tokens/s | 686 tokens/s (255 con 2K) | v1.1.65 | @paq85 (#1010) |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon E5-2696 v3, 128 GB DDR3L, Windows 10 | Maya-S, contexto de 64K | 23-26 tokens/s (respuestas largas) | 377 tokens/s | v1.1.26 | @noahark (#450) |
| **2x RTX 2080 Ti 22 GB** (modificada, PCIe 3.0 x16, potencia limitada a 250 W), 2x Xeon E5-2696 v4, 94 GB RAM | Maya-XS, contexto de 128K | 23.1 tokens/s | 317 tokens/s | v1.1.36 | @NorwinYu (#659) |
| **2x RTX 4090 24 GB** (PCIe 3.0 + 4.0 x16), 2x Xeon Silver 4309Y, 188 GB RAM | Maya-XS, contexto de 64K | 21.5 tokens/s | 573 tokens/s | v1.1.22 | @fuad00 (#393) |
| **RTX 4000 Ada 20 GB**, Xeon w7-3455, 255 GB DDR5, Windows 11 | Maya-XS, contexto de 256K | 21.1 tokens/s | 518 tokens/s (20K) | v1.1.29 | @pietroMastro92 (#534) |
| **2x Tesla V100 32 GB** (PCIe 3.0 x8 por tarjeta), Ryzen 9 5900XT, 128 GB DDR4-3200 | Maya-S, contexto de 64K | 20.8 tokens/s | 344 tokens/s | v1.1.34 | @pirosap (#586) |
| **2x Tesla P40 24 GB** (Pascal, TP=2), 2x Xeon E5-2680 v2, 256 GB DDR3, Linux | Maya-XS de 1214, contexto de 128K, DSpark, con ajustes | 19.6-33.2 tokens/s | 263-308 tokens/s (24K-98K) | v1.2.19 | @ghbench (#1892) |
| **RX 7900 XTX 24 GB** (gfx1100, PCIe 4.0 x16), Core i7-14700KF, 63 GB RAM, ROCm 10.2 | Maya-XS, contexto de 64K, DSpark | 18.4 tokens/s | 395 tokens/s (146 con 2K) | v1.1.46 | @Cayaf89 ([#757](https://github.com/mw00/MayaEngine/issues/757)) |
| **2x RTX 5060 Ti 16 GB** (PCIe 4.0 x8 por tarjeta, 180 W), Threadripper 3970X, 126 GB RAM, Ubuntu Linux | EXL3 2.25 bpw, contexto de 262K, DSpark | 18.2 tokens/s | 344 tokens/s (122 con 2K) | v1.2.10 | @dWacing (#1676) |
| **4x Tesla P100 16 GB** (Pascal), Xeon E5-2660 v4, 160 GB RAM, Ubuntu | Maya-XS de 1214, contexto de 256K, DSpark | 18.0 tokens/s | 108 tokens/s (92 con 2K) | v1.2.19 + #1818 | @itsskin (#1850) |
| **RTX 4060 Ti 16 GB**, Core i7-14700K, 128 GB RAM, Windows 11 | Maya-XS de 1214, contexto de 256K, generación especulativa desactivada | 14.4 tokens/s | 88 tokens/s (2.7K) | v1.2.19 | @Artur400tr (#1783) |
| **2x Quadro RTX 5000 16 GB** (PCIe 3.0 x16) + **Quadro P4000 8 GB** auxiliar (PCIe 3.0 x8), Xeon W-2133, 94 GB DDR4, Ubuntu 24.04 | Maya-XS de 1214, contexto de 128K, DSpark | 13.8 tokens/s | 384 tokens/s (203 con 2K) | v1.2.18 + parches locales | @arpleasa (#1781) |
| **RTX 3090 24 GB** (PCIe 4.0 x16), Ryzen 9 3900X, 64 GB DDR4-3000, Windows 11 | Maya-XS de 1214, contexto de 64K, `--ssd-cache auto` | 11.7 tokens/s | 427 tokens/s (128 con 2K) | v1.2.22 | @capylab (#1867) |

</details>

<details><summary><b>Pruebas de velocidad de MiniMax-M3.1-Flash</b></summary>

| Equipo | Modelo | Decodificación (escritura de la respuesta) | Precarga (lectura del prompt) | Versión | Medición de |
| --- | --- | ---: | ---: | --- | --- |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 253 GB RAM, Windows 11 | Maya-XS, contexto de 256K, DSpark, ablación de rechazos activa | **78.4 tokens/s** | 1186 tokens/s (1332 con 2K) | v1.1.64 | @Andrey0710 (#1005) |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 253 GB RAM, Windows 11 | Maya-S, contexto de 256K, DSpark | **48.6 tokens/s** | 757 tokens/s | v1.1.43 | @Andrey0710 (#738) |
| **RTX 3090 24 GB + 8x RTX 5060 Ti 16 GB** (PCIe 3.0 x8 por tarjeta), 183 GB RAM | EXL3 3.5 bpw, paralelismo tensorial 4 + DSpark, contexto de 8K | 38.2 tokens/s (código), 32.4 (texto) | - | v1.1.27 + #477 | @needmorevram (#477) |
| **1x L40S 48 GB** (vGPU), Xeon Platinum 8580 (una máquina virtual, 32 vCPUs), 504 GB RAM | Maya-S / EXL3 3.55 bpw, contexto de 256K | 23.4 / 16.7 tokens/s | 332 / 273 tokens/s (158K) | v1.1.32 | @talisp (#577) |
| **2x RTX 3090 24 GB** (potencia limitada a 230 W), EPYC 7543 (una máquina virtual, 32 vCPUs), 224 GB RAM | Maya-S, contexto de 200K, DSpark | 22.0 tokens/s (código), 18.4 (texto) | 163 tokens/s (10K) | v1.1.30 | @noonghunna (#549) |
| **AMD Gorgon Halo** (Ryzen AI Max+ PRO 495, 192 GB de memoria unificada, 160 GB para la GPU), Windows 11 | Maya-S, contexto de 128K, DSpark | 21.0 tokens/s | 139 tokens/s | v1.1.37 | @tobitege (#663) |
| **2x Tesla V100 16 GB** (PCIe 3.0 x16), 2x Xeon E5-2696 v4, 128 GB DDR3-1866 | Maya-XS, contexto de 256K, DSpark | 14.5 tokens/s | 254 tokens/s | v1.1.51 | @c200762620-max (#816) |

</details>

<details><summary><b>Pruebas de velocidad de Hy4.1-Flash</b></summary>

| Equipo | Modelo | Decodificación (escritura de la respuesta) | Precarga (lectura del prompt) | Versión | Medición de |
| --- | --- | ---: | ---: | --- | --- |
| **4x RTX 4090 24 GB** (PCIe 4.0 x16, BAR1 P2P, 255 W por tarjeta, `--tp 4`), 2x Xeon Platinum 8380, 251 GB RAM, Linux | Maya-L, contexto de 64K, KV Q8 en streaming, Q6_K oficial DFly2.1 (prueba CLI/API) | **296.1-300.7 tokens/s** (DFly2.1, pico 453.9, 145.1-157.6 sin especulación, 365.6 con 4 en paralelo) | **5,214 tokens/s** (8K, 4,128 con 32K, 2,118 con 227K) | v1.2.43 + #2250-#2252, #2267, #2288, #2296, #2306 + parches locales | @oscarlius (#2318) |

</details>

<details><summary><b>Pruebas de velocidad de Hy4-Flash</b></summary>

| Equipo | Modelo | Decodificación (escritura de la respuesta) | Precarga (lectura del prompt) | Versión | Medición de |
| --- | --- | ---: | ---: | --- | --- |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16 por tarjeta), 2x Xeon Gold 6138, 183 GB RAM | Maya-XS / Maya-S, contexto de 32K, generación especulativa MTP | **88.7 / 84.2 tokens/s** | 1607 / 1566 tokens/s | v1.1.68 | responsable del proyecto |
| **RTX 3090 24 GB** (PCIe 4.0 x16) + **RTX 3080 20 GB** (PCIe 4.0 x4), Ryzen 9 9900X, 128 GB DDR5, Linux | Maya-S, contexto de 32K, generación especulativa MTP | 73.6 tokens/s | 590 tokens/s (473 con 2K) | v1.1.84 | @gappoi001-droid (#1356) |
| **4x RTX 4090 24 GB** (PCIe 4.0 x16, 275 W por tarjeta, `--tp 4`), 2x Xeon Platinum 8380, 251 GB RAM, Linux | Maya-L, contexto de 64K, generación especulativa desactivada (prueba de API) | **72.9 tokens/s** (98.2 en caliente multiturno) | **4,119 tokens/s** (8K, 3,406 con 32K) | v1.1.84 + #1348-#1373, #1727 | @oscarlius |
| **3x RX 7900 XTX 24 GB** (PCIe 3.0 x8/x16/x8), i9-10980XE, 188 GB DDR4, Linux | Maya-S, contexto de 32K, paralelismo tensorial en 3 GPU | 43.9-48.2 tokens/s | 1053 tokens/s | v1.1.68 | @Antero128 (#1055) |
| **RTX 5090 32 GB** (PCIe 5.0 x16) + **RTX 4090 24 GB** (PCIe 4.0 x4 riser), Core i7-13700K, 153 GB RAM, Linux | Maya-L, contexto de 1M, generación especulativa MTP | 24.2 tokens/s | 376 tokens/s (212 con 2K) | v1.1.71 | @CDC6600 (#1110) |
| **RTX 4090 24 GB** (PCIe 4.0 x16), Ryzen 5 5600X, 128 GB RAM, Linux | Maya-L, contexto de 32K | 23 tokens/s | 420 tokens/s | v1.1.71 | @lodos2005 (#1101) |
| **Tesla V100 32 GB** (PCIe 3.0 x16), Ryzen 9 7950X, 62 GB DDR5, Linux | Maya-S, contexto de 32K, DFly2 generación especulativa | 57.7 tokens/s | 582 tokens/s (402 con 2K) | v1.1.85 | @merbanan (#1297) |

</details>

<details><summary><b>Pruebas de velocidad de Qwen-3.8-Flash-Next (CYBER-FROST)</b></summary>

| Equipo | Modelo | Decodificación (escritura de la respuesta) | Precarga (lectura del prompt) | Versión | Medición de |
| --- | --- | ---: | ---: | --- | --- |
| **Radeon AI PRO R9700 32 GB** (gfx1201, en una máquina virtual KVM), Ryzen 9 7900 (20 vCPU), 128 GB RAM | Q5_K_M, contexto de 256K | 31.7 tokens/s | 734 tokens/s (526 con 2K) | v1.1.70 | @paq85 (#1093) |

</details>

<details><summary><b>Pruebas de velocidad de Inkling 2 Mini</b></summary>

| Equipo | Modelo | Decodificación (escritura de la respuesta) | Precarga (lectura del prompt) | Versión | Medición de |
| --- | --- | ---: | ---: | --- | --- |
| **RTX 4090 24 GB**, Ryzen 9 7950X, 30 GB RAM | unsloth UD-Q4_K_XL, contexto de 256K, FP8 KV | 251.8 tokens/s | 4695 tokens/s | v1.1.87 | @atakann (#1430) |
| **RX 7900 XTX 24 GB** (gfx1100), Ryzen 7 7800X3D, 32 GB RAM | unsloth UD-Q4_K_XL, contexto de 128K | 109.1 tokens/s | 2267 tokens/s | v1.1.74 | @lazm0 (#1116) |
| **RTX 5060 Ti 16 GB** (PCIe 5.0 x8), Core i7-12700, 128 GB RAM, Windows 11 | Maya-L, contexto de 32K, FP8 KV, sin generación especulativa | 40.1 tokens/s | 1680 tokens/s (1649 con 2K) | v1.1.85 | @Thymos2027 (#1170) |
| **Intel Arc B580 12 GB**, Core i5-12600T, 64 GB RAM, Windows 11 | Maya-L, contexto de 32K, FP8 KV, oneMKL instalado | 34.2 tokens/s | 1043 tokens/s (1119 con 2K) | v1.1.90 | responsable del proyecto |
| **Intel Arc A770 16 GB**, Ryzen 7 5800X3D, 32 GB RAM, Arch Linux | Maya-L, contexto de 64K, FP8 KV, sin generación especulativa, dos ajustes del controlador configurados a mano | 17.8 tokens/s | 389 tokens/s (441 con 2K) | v1.1.90 | @danexpo (#1481) |

</details>

<details><summary><b>Pruebas de velocidad de Ling-3.2-air</b></summary>

| Equipo | Modelo | Decodificación (escritura de la respuesta) | Precarga (lectura del prompt) | Versión | Medición de |
| --- | --- | ---: | ---: | --- | --- |
| **Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-S, generación especulativa MTP, caché FP16 | 107.8 tokens/s | 1823 tokens/s (1875 con 2K) | v1.1.82 | responsable del proyecto |
| **3x Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-S, generación especulativa MTP, caché FP16 | 124.7 tokens/s | 3561 tokens/s (1908 con 2K) | v1.1.82 | responsable del proyecto |
| **2x Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-M, generación especulativa MTP, caché FP16 | 125.5 tokens/s | 2834 tokens/s (1888 con 2K) | v1.1.82 | responsable del proyecto |
| **3x Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-M, generación especulativa MTP, caché FP16 | 124.1 tokens/s | 3498 tokens/s (1893 con 2K) | v1.1.82 | responsable del proyecto |
| **3x Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-L, generación especulativa MTP, caché FP16 | 127.8 tokens/s | 3383 tokens/s (1810 con 2K) | v1.1.82 | responsable del proyecto |

Con una sola tarjeta, algunos expertos de Maya-S se ejecutan desde la RAM.

</details>

<details><summary><b>Pruebas de velocidad de Qwen4-35B-A3B</b></summary>

| Equipo | Modelo | Decodificación (escritura de la respuesta) | Precarga (lectura del prompt) | Versión | Medición de |
| --- | --- | ---: | ---: | --- | --- |
| **1x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, contexto de 32K, KV de 8 bits, generación especulativa desactivada | **94.6 tokens/s** (+4.8% frente a v1.2.5) | 1,655 tokens/s (+11.3%, 1,926 con 2K, +13.6%) | v1.2.6 | responsable del proyecto |
| **1x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, contexto de 32K, KV de 8 bits, generación especulativa MTP (`--mtp`) | **124.1 tokens/s** (+22.0% frente a v1.2.5) | 1,586 tokens/s (+12.4%, 1,860 con 2K, +14.7%) | v1.2.6 | responsable del proyecto |
| **2x Tesla V100 32 GB** (PCIe 3.0 x16, reparto por capas `auto`), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, contexto de 32K, KV de 8 bits, generación especulativa desactivada | **94.0 tokens/s** (+4.1% frente a v1.2.5 1x) | 2,138 tokens/s (+43.7%, 2,073 con 2K, +22.2%) | v1.2.6 | responsable del proyecto |
| **2x Tesla V100 32 GB** (PCIe 3.0 x16, reparto por capas `auto`), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, contexto de 32K, KV de 8 bits, generación especulativa MTP (`--mtp`) | **124.1 tokens/s** (+22.0% frente a v1.2.5 1x) | 2,054 tokens/s (+45.6%, 1,979 con 2K, +22.0%) | v1.2.6 | responsable del proyecto |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16, reparto por capas `auto`), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, contexto de 32K, KV de 8 bits, generación especulativa desactivada | **92.7 tokens/s** (+2.7% frente a v1.2.5 1x) | **2,633 tokens/s** (+76.9%, 2,324 con 2K, +37.0%) | v1.2.6 | responsable del proyecto |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16, reparto por capas `auto`), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, contexto de 32K, KV de 8 bits, generación especulativa MTP (`--mtp`) | **123.7 tokens/s** (+21.6% frente a v1.2.5 1x) | 2,569 tokens/s (+82.1%, 2,256 con 2K, +39.1%) | v1.2.6 | responsable del proyecto |
| **AMD Gorgon Halo** (Ryzen AI Max+ PRO 495, 192 GB de memoria unificada, 160 GB para la GPU), Linux | unsloth UD-IQ1_S, contexto de 32K, KV de 8 bits, generación especulativa desactivada | 70.7 tokens/s (+25.0% frente a v1.2.5) | **1,777 tokens/s** (+92.7%, 1,907 con 2K, +79.3%) | v1.2.6 | responsable del proyecto |
| **AMD Gorgon Halo** (Ryzen AI Max+ PRO 495, 192 GB de memoria unificada, 160 GB para la GPU), Linux | unsloth UD-IQ1_S, contexto de 32K, KV de 8 bits, generación especulativa MTP (`--mtp`) | **106.0 tokens/s** (+38.8% frente a v1.2.5) | 1,677 tokens/s (+89.8%, 1,809 con 2K, +76.7%) | v1.2.6 | responsable del proyecto |
| **Intel Arc B580 12 GB**, Core i5-12600T, 64 GB RAM, Windows 11 | unsloth UD-IQ1_S, contexto de 32K, KV de 8 bits, generación especulativa desactivada (por defecto) | **74.2 tokens/s** (+38.2% frente a v1.2.5) | **1,123 tokens/s** (+118.2%, 1,243 con 2K, +78.0%) | v1.2.6 | responsable del proyecto |
| **1x RX 7900 XTX 24 GB** (gfx1100, ROCm 10.1), Ryzen 7 5700X, 31 GB RAM, CachyOS Linux | FITQ 4.0 bpw, contexto de 262K, KV de 8 bits, MTP + búsqueda | **139.0 tokens/s** | **5,519 tokens/s** (3,365 con 2K) | v1.2.14 | @brocasm (#1697) |
| **2x Quadro RTX 5000 16 GB** (Turing, PCIe 3.0 x16 por tarjeta), Xeon W-2133, 94 GB RAM, Linux | FITQ 4.0 bpw, contexto de 128K, KV de 8 bits, MTP + búsqueda | **101.3 tokens/s** | 2,158 tokens/s (1,952 con 2K) | v1.2.11 + parches locales | @arpleasa (#1670) |
| **2x Intel Arc PRO B70 32 GB** (64 GB VRAM), EPYC 7443P, 448 GB DDR, Ubuntu 26.04.1 LTS | FITQ 4.0 bpw, contexto de 512K | **100.9 tokens/s** | 2,258 tokens/s (2,304 con 2K) | v1.2.12 | @vikcious (#1680) |
| **1x A100 80 GB**, Intel Xeon (Sapphire Rapids), 256 GiB RAM, RHEL 10 | FITQ 4.0 bpw, contexto de 512K | **302.0 tokens/s** | 7,694 tokens/s (8,562 con 2K) | v1.2.15 | @rorait (#1714) |
| **3x Tesla P100 16 GB**, 2x Xeon Gold 6240, 256 GB RAM, Ubuntu 24 | FITQ 4.0 bpw, MTP, contexto de 128K, KV de 8 bits | 56.3 tokens/s | 219 tokens/s (118 con 2K) | v1.2.22 | @uris-code1 (#1826) |
| **Quadro P5200 16 GB** (Pascal, portátil: HP ZBook 17 G5, PCIe 3.0 x16), Core i7-8850H, 64 GB DDR4-2667, Windows 11 | FITQ 4.0 bpw, contexto de 64K, KV de 8 bits, selección voraz, razonamiento desactivado | 31.2 tokens/s | 511 tokens/s (585 con 2K) | v1.2.12 + #1685 | @Haukr777 (#1686) |
| **1x Quadro P4000 8 GB** (Pascal, PCIe 3.0 x8), Xeon W-2133, 94 GB RAM, Linux | FITQ 4.0 bpw, contexto de 128K, KV de 8 bits, MTP + búsqueda | 29.6 tokens/s | 340 tokens/s (387 con 2K) | v1.2.11 + parches locales | @arpleasa (#1670) |

Las filas con MTP comparan la v1.2.6 y su borrador `--mtp` Q8_0 actualizado (ventana de 4) con el borrador MTP integrado de la v1.2.5 (ventana de 8). En Intel Arc de 12 GB, la generación especulativa está desactivada por defecto.

</details>

<details><summary><b>Pruebas de velocidad de Mistral 5 Nano</b></summary>

| Equipo | Modelo | Decodificación (escritura de la respuesta) | Precarga (lectura del prompt) | Versión | Medición de |
| --- | --- | ---: | ---: | --- | --- |
| **6x Tesla V100-SXM2 16 GB** (IBM AC922: 2x POWER9, TP=6, ppc64le), 213 GiB RAM, AlmaLinux 8.10 | unsloth UD-Q4_K_XL + MTP Q8_0, contexto de 262K (HTTP chat / ID sin procesar) | **151.5-176.1 tokens/s** (HTTP chat, 120.8-126.9 ID sin procesar) | ~1,800 tokens/s (7.9K) | v1.2.32 | @penink-WH (#1929) |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16, TP=3), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-M, MTP | **149.3 tokens/s** (106.7 sin especulación) | 1,390 tokens/s (1,521 con 2K) | v1.2.28 | responsable del proyecto |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16, TP=3), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-S, MTP | **148.0 tokens/s** (109.4 sin especulación) | 1,397 tokens/s (1,505 con 2K) | v1.2.28 | responsable del proyecto |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16, TP=3), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-L, MTP | **140.3 tokens/s** (108.2 sin especulación) | 1,347 tokens/s (1,329 con 2K) | v1.2.24 | responsable del proyecto |
| **3x Quadro RTX 6000 24 GB** (TP=3), Core i7-9700K, 128 GB DDR4, Ubuntu 26 | Maya-M, contexto de 1M, KV de 8 bits, plantilla de chat modificada | **121.8 tokens/s** | 3,008 tokens/s (3,049 con 2K) | v1.2.30 | @harment (#1890) |
| **AMD Gorgon Halo + RX 7900 XTX 24 GB** (192 GB de memoria unificada + USB4 eGPU), Linux | Maya-M, MTP | **114.9 tokens/s** (79.3 sin especulación) | 3,025 tokens/s (3,592 con 2K) | v1.2.28 | responsable del proyecto |
| **AMD Gorgon Halo + RX 7900 XTX 24 GB** (192 GB de memoria unificada + USB4 eGPU), Linux | Maya-S, MTP | **106.9 tokens/s** (78.3 sin especulación) | 2,976 tokens/s (3,511 con 2K) | v1.2.28 | responsable del proyecto |
| **2x Quadro GV100 32 GB** (PCIe 3.0 x16, TP=2), 2x Xeon Gold 6130, 376 GB RAM, Linux | Maya-L, MTP, contexto de 64K | **105.2 tokens/s** | 661 tokens/s (608 con 2K) | v1.2.24 | @josejavierlizano-wq (#1844) |
| **AMD Gorgon Halo + RX 7900 XTX 24 GB** (192 GB de memoria unificada + USB4 eGPU), Linux | Maya-L, MTP | **101.2 tokens/s** (79.5 sin especulación) | **3,233 tokens/s** (3,672 con 2K) | v1.2.24 | responsable del proyecto |
| **3x Quadro RTX 6000 24 GB** (TP=3), Core i7-9700K, 128 GB DDR4, Ubuntu 26 | Maya-L, contexto de 256K, f16 KV, plantilla de chat modificada | **100.5 tokens/s** | 2,773 tokens/s (2,797 con 2K) | v1.2.30 | @harment (#1890) |
| **RX 7900 XTX 24 GB** (gfx1100, USB4 eGPU), Ryzen AI Max+ PRO 495, 192 GB RAM, Linux | Maya-M, MTP | **96.7 tokens/s** (57.5 sin especulación) | 2,133 tokens/s (2,266 con 2K) | v1.2.28 | responsable del proyecto |
| **2x Tesla V100 32 GB** (PCIe 3.0 x16, PP=2), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-S, MTP | **93.8 tokens/s** (71.2 sin especulación) | 1,308 tokens/s (1,484 con 2K) | v1.2.28 | responsable del proyecto |
| **2x Tesla V100 32 GB** (PCIe 3.0 x16, PP=2), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-L, MTP | **91.2 tokens/s** (64.7 sin especulación) | 1,398 tokens/s (1,521 con 2K) | v1.2.24 | responsable del proyecto |
| **2x Tesla V100 32 GB** (PCIe 3.0 x16, PP=2), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-M, MTP | **91.1 tokens/s** (69.6 sin especulación) | 1,318 tokens/s (1,497 con 2K) | v1.2.28 | responsable del proyecto |
| **RX 7900 XTX 24 GB** (gfx1100, USB4 eGPU), Ryzen AI Max+ PRO 495, 192 GB RAM, Linux | Maya-S, MTP | **89.4 tokens/s** (57.5 sin especulación) | 2,186 tokens/s (2,389 con 2K) | v1.2.28 | responsable del proyecto |
| **RX 7900 XTX 24 GB** (gfx1100, USB4 eGPU), Ryzen AI Max+ PRO 495, 192 GB RAM, Linux | Maya-L, MTP | **84.1 tokens/s** (57.2 sin especulación) | 1,816 tokens/s (1,899 con 2K) | v1.2.24 | responsable del proyecto |
| **3x Tesla P100 16 GB** (Pascal), 2x Xeon Gold 6240, 256 GB RAM, Ubuntu 24 | Maya-S, contexto de 32K, KV auto, generación especulativa auto | 80.4 tokens/s | 297 tokens/s (352 con 2K) | v1.2.35 | @uris-code1 (#2107) |
| **1x RX 7900 XTX 24 GB** (gfx1100, PCIe 4.0 x16), Ryzen 9 5950X, 64 GB RAM, Ubuntu 26.04.1 | Maya-M, contexto de 256K, KV auto, generación especulativa auto, perfil de expertos guardado | 75.0 tokens/s (71 sin especulación) | 1,528 tokens/s (1,459 con 2K) | v1.2.35 | @nicohofdtz (#2123) |
| **2x Tesla V100-SXM2 32 GB** (PCIe 3.0 x16, reparto por capas, `MAYA_NC_PIPE_P2P=0`), Core i9-7940X, 125 GB RAM, Ubuntu 24.04 | Maya-L, MTP, contexto de 256K, KV de 8 bits | 74.5 tokens/s | 1,010 tokens/s (1,513 con 2K) | v1.2.27 | @dailygeek (#1852) |
| **2x Quadro GV100 32 GB** (PCIe 3.0 x16, reparto por capas), 2x Xeon Gold 6130, 376 GB RAM, Linux | Maya-L, MTP, contexto de 256K | 71.1 tokens/s | 1,220 tokens/s (1,529 con 2K) | v1.2.24 | @josejavierlizano-wq (#1844) |
| **3x Quadro RTX 6000 24 GB** (reparto por capas), Core i7-9700K, 128 GB DDR4, Ubuntu 26 | Maya-M, contexto de 1M, KV auto, plantilla de chat modificada | 70.5 tokens/s | 1,841 tokens/s (1,692 con 2K) | v1.2.30 | @harment (#1890) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201, reparto por capas), Ryzen 5 3600, 64 GB RAM, NixOS (Ubuntu 24.04 container) | Maya-L, MTP, contexto de 256K | 70.5 tokens/s | 2,267 tokens/s (2,723 con 2K) | v1.2.32 | @gegnep (#1838) |
| **1x RX 9070 16 GB** (gfx1201, PCIe 5.0 x16, ROCm 10.2), Ryzen 7 9800X3D, 58 GB DDR5-6000, CachyOS Linux | Maya-M, MTP, contexto de 180K, KV de 8 bits | 67.7 tokens/s | 642 tokens/s (865 con 2K) | v1.2.32 | @KB-hmm (#1918) |
| **1x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-S, MTP | 66.8 tokens/s (52.0 sin especulación) | 1,037 tokens/s (1,180 con 2K) | v1.2.28 | responsable del proyecto |
| **2x RTX 3090 24 GB** (PCIe 4.0 x8 por tarjeta, reparto por capas), Ryzen 7 5800X3D, 128 GB DDR4-3200, Ubuntu 26.04.1 | Maya-L, MTP, contexto de 256K, f16 KV | 64.6 tokens/s | 1,456 tokens/s (1,781 con 2K) | v1.2.29 | @drrck82 (#1861) |
| **1x RX 7900 XTX 24 GB** (gfx1100, PCIe 4.0 x16, ROCm 10.2), Xeon E5-2686 v4, 128 GB DDR3-1866, CachyOS Linux | Maya-L, MTP, contexto de 256K | 61.6 tokens/s | 496 tokens/s (649 con 2K) | v1.2.32 | @phuai007 (#1937) |
| **1x RTX 3090 24 GB** (PCIe 3.0 x16), EPYC 7302P (12 vCPUs en una máquina virtual), 64 GB RAM, máquina virtual Proxmox | Maya-L, MTP + búsqueda, contexto de 128K, F16 KV | 61.4 tokens/s | 1,746 tokens/s (992 con 2K) | v1.2.35 | @Tradov (#2111) |
| **1x RX 7900 XTX 24 GB** (gfx1100, ROCm 7.2), Ryzen 7 5800X3D, 64 GB DDR4-3000, Windows 11 | Maya-S / Maya-M (MTP) / Maya-L (sin especulación), contexto de 64K | 59.0 / 41.4 / 25.1 tokens/s | 829 / 896 / 984 tokens/s (797 / 878 / 896 con 2K) | v1.2.29 + #1864, #1865 | @ppkrol (#1866) |
| **3x Quadro RTX 6000 24 GB** (reparto por capas), Core i7-9700K, 128 GB DDR4, Ubuntu 26 | Maya-L, contexto de 1M, KV de 8 bits, plantilla de chat modificada | 58.7 tokens/s | 1,699 tokens/s (1,712 con 2K) | v1.2.30 | @harment (#1890) |
| **1x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-M, MTP | 57.4 tokens/s (46.3 sin especulación) | 784 tokens/s (825 con 2K) | v1.2.28 | responsable del proyecto |
| **AMD Gorgon Halo** (Ryzen AI Max+ PRO 495, 192 GB de memoria unificada), Linux | Maya-M, MTP | 46.2 tokens/s (30.7 sin especulación) | 1,288 tokens/s (1,383 con 2K) | v1.2.28 | responsable del proyecto |
| **AMD Gorgon Halo** (Ryzen AI Max+ PRO 495, 192 GB de memoria unificada), Linux | Maya-S, MTP | 45.7 tokens/s (30.6 sin especulación) | 1,259 tokens/s (1,344 con 2K) | v1.2.28 | responsable del proyecto |
| **1x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-L | 41.4 tokens/s (sin especulación) | 898 tokens/s (978 con 2K) | v1.2.24 | responsable del proyecto |
| **RTX 3090 24 GB + RTX 4070 12 GB** (PCIe 4.0 x8 por tarjeta), Ryzen 9 5900X, 128 GB RAM, Windows 11 | Maya-L, MTP, contexto de 64K | 32.5 tokens/s | 643 tokens/s (625 con 2K) | v1.2.29 | @gafferino-maker (#1882) |
| **Intel Arc B580 12 GB**, Core i5-12600T, 64 GB RAM, Windows 11 | Maya-L, MTP | 31.6 tokens/s (28.6 sin especulación) | 309 tokens/s (310 con 2K) | v1.2.24 | responsable del proyecto |
| **Intel Arc B580 12 GB**, Core i5-12600T, 64 GB RAM, WSL2 (56 GB de memoria, ext4) | Maya-L, MTP | 31.3 tokens/s (28.1 sin especulación) | 392 tokens/s (2K) | v1.2.27 | responsable del proyecto |
| **AMD Gorgon Halo** (Ryzen AI Max+ PRO 495, 192 GB de memoria unificada), Linux | Maya-L, MTP | 30.9 tokens/s (22.4 sin especulación) | 1,400 tokens/s (1,449 con 2K) | v1.2.24 | responsable del proyecto |
| **Intel Arc B580 12 GB**, Core i5-12600T, 64 GB RAM, WSL2 (56 GB de memoria) | Maya-M, MTP | 27.3 tokens/s (22.9 sin especulación) | 311 tokens/s (365 con 2K) | v1.2.28 | responsable del proyecto |

El MTP integrado está activado por defecto. Las cifras sin indicación adicional se midieron sin generación especulativa. Con una GPU (RX 7900 XTX, 1x V100 o Intel Arc), los expertos que no caben en VRAM se ejecutan desde la RAM.

</details>

Un token equivale aproximadamente a ¾ de palabra. La velocidad se mantiene al crecer la conversación. Las primeras respuestas tras el arranque son las más lentas mientras se llenan las cachés con lo que usas.

## <a name="using-it"></a>Uso

- **En el navegador.** Los chats se guardan en el navegador. Puedes buscar, fijar, organizar en carpetas, definir instrucciones y razonamiento por chat, editar, regenerar y previsualizar HTML. El **Monitor** muestra el modelo y el hardware en directo, incluido el uso de memoria de cada GPU. En **Ajustes** puedes cambiar el contexto y el puerto. **Modelos** muestra los modelos configurados, permite cambiar de modelo (Maya vuelve a iniciarse con él) y guarda el contexto, las GPU, la generación especulativa, las imágenes y la memoria de cada motor en `maya-<model>.json`.
- **Página de modelos.** El catálogo indica el tamaño de cada modelo de Maya. Puedes descargar uno con una barra de progreso, cargarlo, liberar el modelo activo o eliminarlo sin usar la terminal.
- **Ahorro.** La barra lateral suma lo que habría cobrado la API del modelo (DeepSeek, Z.ai, Mistral AI, Alibaba Cloud, Thinking Machines o Tencent; MiniMax en `v1.2.48`) por los mismos tokens. Aplica el precio de caché a las partes del prompt que Maya reutiliza y la tarifa punta de DeepSeek en el horario correspondiente. Se guarda por modelo en `token-savings.json`. Cambia los precios en **Ajustes › Ahorro**.
- **Aplicaciones y agentes de programación.** La API compatible con OpenAI está en `http://127.0.0.1:8080/v1` y la de Anthropic en `http://127.0.0.1:8080/v1/messages` (para Claude Code, `ANTHROPIC_BASE_URL=http://127.0.0.1:8080`). Las llamadas a herramientas se transmiten mientras el modelo las escribe. Puedes pedir también el progreso de lectura de un prompt largo con `"return_progress": true`. Una página de otra dirección puede llamar a la API si autorizas su origen (`"cors_origins"`, [docs/SETUP.md](docs/SETUP.md#web-pages-on-another-address)).
- **Responses API.** `/v1/responses` admite conversaciones con texto e imágenes, transmisión en directo, llamadas a funciones, salida validada por esquema, tareas en segundo plano con cancelación y reproducción, e historial compartido opcional en memoria (`store:true`, `previous_response_id`). Por defecto no se guardan las respuestas. Consulta las opciones y límites en [docs/RESPONSES.md](docs/RESPONSES.md).
- **API de modelos.** Con `/api/tags`, `/api/ps`, `/api/show`, `/api/chat`, `/api/generate`, `/api/pull` y `/api/delete` puedes listar, cargar, descargar y eliminar modelos desde aplicaciones o scripts. Si solicitas un modelo sin cargar, Maya cambia a él. `keep_alive` lo libera tras un periodo de inactividad. `/models/load`, `/models/unload` y `/models/sse` también están activos por defecto. Para desactivarlos, usa `"model_management": false`.
- **Razonamiento.** Elige Off, Low, High (predeterminado) o Max en Ajustes o por solicitud. El **límite de razonamiento** indica cuántos tokens puede dedicar el modelo a pensar antes de responder.
- **Protección contra bucles.** Está activa por defecto y reconduce al agente si repite la misma llamada a una herramienta con el mismo resultado.
- **Imágenes.** Adjunta una en el chat o envíala por cualquiera de las dos API. Todos los modelos las leen salvo GLM-5.3, solo de texto, y Hy4-Flash en tarjetas de 8 GB (configuración por modelo en [docs/MODELS.md](docs/MODELS.md)). También puedes enviar vídeos a los modelos compatibles.
- **Archivos.** Puedes adjuntar cualquier archivo. El texto y el código se envían tal cual. De los **PDF** se extrae el texto o, si están escaneados, se envían como imágenes las primeras páginas. De Word, Excel, PowerPoint, OpenDocument, EPUB y RTF se extrae el texto. Maya explica por qué no puede leer un archivo. También funciona con partes `file` / `input_file` de OpenAI y bloques `document` de Anthropic enviados en línea. La instalación opcional de poppler (`sudo apt install poppler-utils`) mejora la lectura de PDF.
- **Herramientas MCP.** Indica los servidores MCP en la configuración local (`"mcp_servers"` o el bloque `mcpServers` de Claude Desktop). El modelo del chat web puede llamar a sus herramientas. Con servidores configurados, activa o desactiva su uso en **Ajustes › Herramientas MCP**. Consulta [el cliente MCP](maya_app/serve/mcp.py).
- **Docker.** No hay imagen oficial. [docs/DOCKER.md](docs/DOCKER.md) explica cómo crear una a partir de una versión publicada.
- **Desde otro dispositivo.** Usa `./maya.sh serve --host 0.0.0.0 --port 8080 --api-key <secret>` (en `v1.2.48` / `--engine legacy`: `./maya.sh --setup --host 0.0.0.0 --api-key <secret>`). Configura siempre una clave.
- **Optimización.** Todas las opciones de configuración y entorno figuran en [docs/SETTINGS.md](docs/SETTINGS.md) (la calibración anterior `./maya.sh --calibrate` corresponde a `v1.2.48` / `--engine legacy`).
- <a name="deepseek-engram-prompt-read-ahead"></a><a name="deepseek-conversations-kept"></a><a name="deepseek-loading-the-experts"></a>**Opciones por modelo.** [docs/MODELS.md](docs/MODELS.md) explica las solicitudes simultáneas (`--parallel`), los contextos largos y el borrador DFlash2 de GLM-5.3-Flash, las conversaciones conservadas, la carga de expertos y la lectura anticipada de Engram de DeepSeek (y los niveles de razonamiento de MiniMax en `v1.2.48`).

## <a name="cli-flags--settings-reference"></a>Opciones de la CLI y ajustes

Comandos principales de `v2.0.0` con `./maya.sh` (en Windows, `START-MAYA.bat`; `./setup.sh` equivale a `./maya.sh setup`):

| Comando / Opción (`v2.0.0`) | Función |
| --- | --- |
| `./setup.sh --from "$BUNDLE" --model <family> --quant <quant> --model-dir <dir>` | Inicio limpio sin conexión desde un paquete firmado `.zip` de `v2.0.0` y vinculación de una carpeta local de modelo (`glm53`, `ds4`, `hy4`, `ik2`, `qwen4moe`, `nemochonk`). |
| `./setup.sh --index <url> --model <family> --quant <quant> --model-dir <dir>` | Inicio limpio en línea desde una URL de índice firmado verificada (o ejecuta `./setup.sh` sin argumentos para el asistente; una vez instalado, omite `--index` para vincular otra carpeta local). |
| `./maya.sh launch` | Inicia el motor `v2.0.0` configurado y abre la interfaz web en `http://127.0.0.1:8080`. |
| `./maya.sh serve --model <family> --model-path <path> --host 0.0.0.0 --port <N> --api-key <secret>` | Inicia directamente la API HTTP/1.1 y la interfaz web (opcionalmente con `--mcp-config <path>`). |
| `./maya.sh update --index <url\|file>` / `--rollback` | Aplica una actualización CLI firmada de `v2.0.0` o revierte atómicamente a la versión anterior. |
| `./maya.sh --probe` / `--plan` | Inspecciona el hardware, binario y catálogo de 6 modelos (`--probe`) o muestra el plan de lanzamiento (`--plan`). |

Opciones exclusivas de `v1.2.48` (`--engine legacy` o `MAYA_APP=0`):

| Opción (`v1.2.48` / `--engine legacy`) | Función |
| --- | --- |
| `--setup --model <legacy-id>` | Selector combinado de `v1.2.48` (p. ej. `glm-maya-s24`, `deepseek-1214-maya-xs`, `nemochonk-maya-l`). |
| `--context <N>` / `--gpu <id>` / `--gpus <0,1,...>` | Longitud de contexto y selección o reparto por capas entre hasta 16 GPU. |
| `--parallel <1-8>` | Responde hasta N solicitudes simultáneas (GLM-5.3-Flash, DeepSeek, Inkling 2 Mini, Qwen4, Mistral 5 Nano). |
| `--kv <auto\|f16\|q8>` / `--vram-reserve-mib <N>` | Precisión de la caché KV y VRAM libre por GPU (p. ej. `2048` en Windows). |
| `--drafting <measure\|on\|off\|mtp\|dfly2>` / `--env KEY=VALUE` | Control de generación especulativa y variables de entorno guardadas del motor. |
| `--calibrate` / `--bench` / `--report` / `--import-model FOLDER` | Calibración, prueba estándar de velocidad, informe `maya-report.txt` e importación de carpetas de `v1.2.48`. |

- **Opciones de la CLI y compatibilidad entre motores.** [docs/FLAGS.md](docs/FLAGS.md) incluye todas las opciones del lanzador, servidor y motores y las variables de entorno principales.
- **Todas las variables de entorno y ajustes de configuración** en [docs/SETTINGS.md](docs/SETTINGS.md).

## <a name="what-you-need"></a>Requisitos

| | |
| --- | --- |
| **GPU** | NVIDIA con capacidad de cómputo 7.0 o posterior (V100, RTX 20 o posteriores). De una a 16 GPU compartiendo el modelo. Más VRAM mejora la velocidad. Pascal (Tesla P40 / P100, GTX 10) es experimental y aún no se ha validado. **AMD** admite RX 7900 XT / XTX, Radeon AI PRO R9700 / RX 9070 y las APU Halo, incluida Gorgon Halo (192 GB de memoria unificada). RX 9060 XT, RX 6700 XT, RX 6800 / 6900 y Radeon PRO V620 / W6800 siguen pendientes de validación. GLM-5.3-Flash, DeepSeek-V4.1-Flash-1017 y Qwen4-35B-A3B también leen imágenes en AMD. Consulta [docs/AMD_MAYA.md](docs/AMD_MAYA.md). |
| **RAM** | Funciona con 32 GB. Con más RAM se conservan más expertos cerca y mejora la velocidad. |
| **Disco** | **SSD NVMe rápido** con espacio para el modelo (aprox. 75 GB para GLM-5.3-Flash · Maya-XS, 100 GB para Maya-S y 160 GB para Maya-L, 283 GB para DeepSeek V4.1 1214 · Maya-XS, 350 GB para DeepSeek V4.1 1017 · Maya-S, 470 GB para el GGUF Q8 de unsloth de 1214, 110 GB para Hy4-Flash · Maya-XS, 28-60 GB para Mistral 5 Nano, 18-36 GB para Inkling 2 Mini / Qwen4-35B-A3B) y archivos opcionales de visión y borrador. Evita los discos duros mecánicos. |
| **Sistema** | Linux (x86-64, preferiblemente con AVX2) o Windows 10/11 ([docs/WINDOWS.md](docs/WINDOWS.md)), Python 3.10+ de 64 bits y controlador de GPU (NVIDIA CUDA 12.x/13.x, AMD ROCm 7 o Intel Arc). Compilar desde el código fuente o usar `v1.2.48` (`--engine legacy`) requiere además g++ y CUDA 12.x (CUDA 13 en RTX 20+, no en V100/Pascal) o ROCm 7 / oneAPI. WSL2 solo para Intel Arc con compilación local. |

El asistente comprueba el entorno y no instala nada para todo el sistema.

## <a name="install"></a>Instalación

En `v2.0.0`, la configuración y el arranque son pasos separados. El instalador verifica el índice firmado de la versión y compara el hash de cada archivo con el registrado en el índice.

**Paquetes de GPU precompilados para x86-64**

- **Linux** incluye `cuda12` y `cuda13` de NVIDIA y `hip-rocm7` de AMD. En Linux y WSL2, compila SYCL para Intel Arc desde el código fuente.
- **Windows** incluye `cuda12` y `cuda13` de NVIDIA y `sycl` para Intel Arc. AMD HIP es experimental y requiere compilar desde el código fuente. No dispusimos de un equipo Windows con GPU AMD para probarlo.

También puedes instalar los paquetes precompilados desde una copia del repositorio sin un compilador local. Ejecuta `./maya.sh setup` en Linux o `START-MAYA.bat setup` en Windows.

1. **Instalador independiente por usuario:** descarga `maya-engine-2.0.0-linux-x86_64.sh` (Linux) o `MayaEngine-Setup-2.0.0-win-x64.exe` (Windows) desde [GitHub Releases](https://github.com/mw00/MayaEngine/releases) y ejecútalo. El instalador independiente prepara su propio paquete por usuario e inicia directamente el asistente de configuración.
2. **Desde una copia del repositorio:** descarga los pesos del modelo desde Hugging Face en una carpeta local (`$MODEL_DIR`) y ejecuta uno de los comandos de inicio limpio:
   - Paquete sin conexión con índice firmado: `./setup.sh --from "$BUNDLE" --model <family> --quant <quant> --model-dir "$MODEL_DIR"`.
   - Configuración firmada en línea: `./setup.sh` (asistente interactivo) o `./setup.sh --index <url-del-indice-firmado> --model <family> --quant <quant> --model-dir "$MODEL_DIR"`.
   Cuando termine la configuración, inicia el servidor y el panel con `./maya.sh launch` y abre `http://127.0.0.1:8080`. Ctrl+C lo detiene y `./maya.sh launch` lo inicia de nuevo. (Una vez instalado un runtime firmado, `./setup.sh --model <family> --quant <quant> --model-dir "$MODEL_DIR"` vincula carpetas locales adicionales.)

- **Windows.** Usa `START-MAYA.bat setup ...` y luego `START-MAYA.bat launch` (o el instalador `MayaEngine-Setup-2.0.0-win-x64.exe`). Consulta [docs/WINDOWS.md](docs/WINDOWS.md).
- **AMD.** Consulta [docs/AMD_MAYA.md](docs/AMD_MAYA.md).
- **Mac con Apple Silicon (solo `v1.2.48`, retirado en `v2.0.0`).** macOS Metal no se incluye en `v2.0.0`. Para usar la compilación experimental anterior de GLM-5.3-Flash con Metal, cambia a `v1.2.48` (`git checkout v1.2.48`) y ejecuta `./maya.sh --backend metal` - consulta [docs/LEGACY_MODELS.md](docs/LEGACY_MODELS.md) y [docs/METAL.md](docs/METAL.md).
- **Intel Arc (versión preliminar).** Inkling 2 Mini, Qwen4-35B-A3B y Mistral 5 Nano, y en fase experimental GLM-5.3-Flash · Maya-XS, Hy4-Flash · Maya-XS y DeepSeek V4.1 1214 · Maya-XS / Maya-S en una tarjeta Arc dedicada (serie A o B, 8 GB de VRAM o más) en Windows o Linux mediante WSL2. El paquete `sycl` precompilado solo está disponible en Windows (`--backend sycl` o detección automática). En Linux y WSL2, compílalo desde el código fuente. Compilar desde el código fuente o usar `v1.2.48` (`--engine legacy --backend intel`) requiere el compilador oneAPI DPC++/C++ de Intel y opcionalmente oneMKL. Los gráficos integrados de Intel no son compatibles. Probado en una Arc B580 - consulta [docs/INTEL_ARC.md](docs/INTEL_ARC.md).
- **Actualizaciones (actualizador CLI firmado de `v2.0.0`).** En `v2.0.0` las actualizaciones se realizan desde la CLI (el botón **Ajustes › Actualizaciones del servidor** en el navegador está desactivado / solo CLI en `v2.0.0`):
  - Actualización firmada en línea: `./maya.sh update --index <url-o-ruta-del-indice-firmado>` (Windows: `START-MAYA.bat update --index <url-o-ruta>`).
  - Restaurar la versión anterior de v2 si sigue instalada: `./maya.sh update --rollback` (Windows: `START-MAYA.bat update --rollback`).
  - Paquete sin conexión con índice firmado: `./setup.sh --from <bundle.zip>` (Windows: `START-MAYA.bat setup --from <bundle.zip>`).
  - El asistente puede reutilizar modelos locales completos y compatibles. (Solo en copias de `v1.2.48` / `--engine legacy`: **Ajustes › Acerca de y actualizaciones** o `git pull` y `./setup.sh`.)
- **Archivos locales existentes.** En `v2.0.0`, pasa `--model-dir /ruta/carpeta` a `./setup.sh` o `./maya.sh install` para vincular pesos verificados sin copiarlos ni descargarlos de nuevo. (Solo en `v1.2.48` / `--engine legacy`: `./maya.sh --import-model FOLDER`, opcionalmente con `--copy`.)
- **Todas las opciones**, incluidas las GPU, el contexto, las carpetas de modelos existentes y el acceso remoto, se describen en [docs/SETUP.md](docs/SETUP.md).

> **El arranque tarda unos minutos.** El motor fija casi toda la RAM libre para los expertos y deja unos 6 GB para otros programas mientras funciona Maya.

## <a name="something-went-wrong"></a>¿Algo ha fallado?

En `v2.0.0`, ejecuta **`./maya.sh --probe`** o **`./maya.sh --bench-export maya-report.json`** (Windows: `START-MAYA.bat --probe` / `--bench-export maya-report.json`) para generar un informe saneado de hardware y configuración. En `v1.2.48` (`--engine legacy`), `./maya.sh --report` (`START-MAYA.bat --report`) escribe `maya-report.txt`. Adjunta la salida a una [incidencia en GitHub](https://github.com/mw00/MayaEngine/issues); nada se envía automáticamente. El registro del motor es `maya-<model>.log` en la carpeta de Maya.

- **La compilación se detiene** (al compilar desde el código fuente o en `v1.2.48`; «nvcc ... cannot build for these GPUs», «unsupported GNU version» o si faltan `cuda_profiler_api.h` o `nvtx3/nvToolsExt.h`): consulta las soluciones en [docs/SETUP.md](docs/SETUP.md#if-the-build-fails).
- **Lentitud con el SSD siempre ocupado.** Falta RAM libre para los expertos. Cierra programas o añade RAM.
- **En Windows las respuestas tardan de repente varias veces más.** La tarjeta está demasiado llena y Windows mueve memoria de la GPU a la RAM. Aumenta la reserva de VRAM en los ajustes de **Modelos** (en `v1.2.48` / `--engine legacy`: `START-MAYA.bat --setup --vram-reserve-mib 2048`; [tamaño de la reserva para expertos](docs/SETTINGS.md#the-expert-pools-size)).
- **En Windows con una APU Halo o Gorgon Halo, otras aplicaciones se quedan sin memoria o el asistente avisa sobre la paginación.** Ajusta el archivo de paginación al tamaño que muestra el asistente ([docs/AMD_MAYA.md](docs/AMD_MAYA.md)).
- **Puerto 8080 ocupado.** Puede que Maya ya esté en ejecución. Usa `--port 8081` (`./maya.sh launch --port 8081` o `./maya.sh serve --port 8081`). **Ajustes > Puerto** cambia el puerto de forma permanente.

## <a name="your-support"></a>Tu apoyo ❤️

Maya permite que cualquiera ejecute en casa grandes modelos abiertos con el equipo que ya tiene. El apoyo de los patrocinadores lo hace posible.

- **Más equipos compatibles.** Antes de publicar cada versión la probamos en nuestros equipos NVIDIA y AMD. Hasta ahora, los Mac solo se han probado en máquinas virtuales de GitHub. El objetivo actual es llegar a 50 patrocinadores mensuales para adquirir un Mac físico y GPU más nuevas.
- **Nuevos modelos antes.** Preparar y verificar cada modelo y cuantización requiere muchas horas de GPU.
- **Soluciones más rápidas** si algo falla en tu equipo.

Si te gusta ejecutar grandes modelos en tu equipo, una pequeña aportación mensual es la mejor forma de apoyar el crecimiento de Maya. ¡Gracias!

<p align="center"><a href="https://github.com/sponsors/mw00"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-ea4aaa?logo=githubsponsors&logoColor=white&style=for-the-badge" alt="Patrocinar en GitHub" height="40"></a>
<a href="https://buymeacoffee.com/peasantsmith"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=black&style=for-the-badge" alt="Invítame a un café" height="32"></a></p>
<p align="center">
<img src="https://cdn.simpleicons.org/dash/008DE4" alt="Dash" title="Dash" height="20" align="top"> <code>Xqp3JtJhCoRvGt8TXpyvS9qvukFGp5EPqd</code><br>
<img src="https://cdn.simpleicons.org/bitcoin/F7931A" alt="Bitcoin" title="Bitcoin" height="20" align="top"> <code>3BCPYKcCSm4VdjUiRPbxGatqCP9h3bo61f</code><br>
<img src="https://cdn.simpleicons.org/ethereum/627EEA" alt="Ethereum" title="Ethereum" height="20" align="top"> <code>0xE083E8e8eAb2E899F84c4488A0B6a8e522841Cc2</code>
</p>

También agradecemos los informes de rendimiento y errores y las contribuciones de código. [CONTRIBUTING.md](CONTRIBUTING.md) explica qué resulta más útil.

## <a name="credits-and-license"></a>Créditos y licencia

- **Equipo.** Peasant Smith ([@mw00](https://github.com/mw00), [X](https://x.com/PeasantSmith)) creó y dirige Project Maya y es el propietario del proyecto, su nombre y los modelos de Maya. [@needmorevram](https://github.com/needmorevram) ([X](https://x.com/needmorevram)) comparte el mantenimiento y ha contribuido con la generación especulativa DFlash2, el soporte de EXL3, la transmisión de KV, los puntos de control de conversaciones, la búsqueda del reparto por capas, el perfil de expertos y los núcleos de CPU para expertos. Para DeepSeek aportó la opción EXL3 de 3.5 bits, el paralelismo tensorial en 4 / 8 GPU y el intercambio multihilo de la caché de expertos (#276). Gracias también a [quienes han contribuido](https://github.com/mw00/MayaEngine/graphs/contributors) con código y mediciones de rendimiento.
- **Basado en [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT License, Copyright (c) 2023-2026 The ggml authors). Los formatos de cuantización, los productos escalares en CPU y los núcleos MMQ de lectura del prompt se compilan desde una revisión fijada (`third_party/ggml/LICENSE`).
- **La compatibilidad con EXL3** sigue el formato, los libros de códigos, el núcleo de expertos en CPU y la decodificación por bloques en Tensor Cores de [exllamav3](https://github.com/turboderp-org/exllamav3) (MIT License, Copyright (c) 2025 Turboderp; `third_party/exllamav3/LICENSE`). **La pasada hacia delante del borrador DFlash2** sigue la de [beellama.cpp](https://github.com/Anbeeld/beellama.cpp) (MIT License, Copyright (c) 2023-2026 The ggml authors, Anbeeld, `third_party/beellama.cpp/LICENSE`).
- **Modelos.** [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash), de zai-org (MIT). Las cuantizaciones de Maya y el codificador de imágenes proceden de los pesos publicados por zai-org y conservan su licencia.
- [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3), de zai-org (licencia propia). El GGUF es de [unsloth](https://huggingface.co/unsloth/GLM-5.3-GGUF).
- [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), de Thinking Machines (Apache 2.0). La cuantización de Maya procede de los pesos publicados por Thinking Machines y conserva su licencia. El archivo de visión y el GGUF del borrador son de [unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF).
- [Inkling 2 Small](https://huggingface.co/thinkingmachines/Inkling-2-Small), de Thinking Machines (Apache 2.0). El GGUF, el borrador y los archivos de visión son de [peasantsmith](https://huggingface.co/peasantsmith/Inkling-2-Small-GGUF), se basan en los pesos publicados por Thinking Machines y conservan su licencia.
- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), de Qwen (Apache 2.0). Las cuantizaciones GGUF son de [unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) e [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) y la FITQ es de [peasantsmith](https://huggingface.co/peasantsmith/Qwen4-35B-A3B-FITQ). El borrador, la tabla de n-gramas y los archivos de visión son de [peasantsmith](https://huggingface.co/peasantsmith/Qwen4-35B-A3B-Maya-GGUF) y conservan la licencia original.
- [Ling-3.2-air](https://huggingface.co/inclusionAI/Ling-3.2-air), de inclusionAI (MIT). Las cuantizaciones de Maya y el archivo de visión proceden de los pesos publicados por inclusionAI y conservan su licencia.
- [Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), de Mistral AI (Mistral 5 Ecosystem Open-Weight License). Las cuantizaciones de Maya y el archivo de visión proceden de los pesos publicados por Mistral AI y conservan su licencia.
- [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), de DeepSeek (MIT). La cuantización de Maya, las tablas de n-gramas, el borrador y el codificador visual proceden de los pesos publicados por DeepSeek y conservan su licencia. Otras opciones de 1214 son los [GGUF de unsloth](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) y los EXL3 de LibertAIDAI ([2.9](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw) y [3.5 bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-3.5bpw)).
- [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), de DeepSeek (MIT). La cuantización de Maya, sus tablas Engram y el borrador proceden de los pesos publicados por DeepSeek y conservan su licencia. El codificador visual procede del punto de control de DeepSeek. La opción GGUF procede de los [GGUF de unsloth](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF). En EXL3 están la opción de turboderp ([2.25 bpw](https://huggingface.co/turboderp/DeepSeek-V4.1-Flash-1017-exl3/tree/2.25bpw)) y las anteriores de LibertAIDAI para 1017 ([2.9](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw) y [3.5 bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw)). El borrador opcional DFlash2 ([GLM-5.3-Flash-DFlash2-GGUF](https://huggingface.co/Anbeeld/GLM-5.3-Flash-DFlash2-GGUF), de Anbeeld) tiene licencia CC BY-NC-ND 4.0, solo para uso no comercial, y solo se descarga si lo eliges.
- **Panel.** La fuente es Outfit (SIL Open Font License 1.1, `maya_app/web/fonts/OFL.txt`) y los iconos son de [Lucide](https://lucide.dev) (ISC License, `maya_app/web/LICENSE.lucide.txt`). [Preact](https://preactjs.com) (MIT License) y [htm](https://github.com/developit/htm) (Apache License 2.0) se distribuyen con sus avisos en `maya_app/web/preact.js`.
Los servicios opcionales de pago (como cuantización bajo demanda y compilaciones personalizadas de MayaEngine) están disponibles en [mayaengine.dev/services](https://mayaengine.dev/services).

- Consulta [LICENSE](LICENSE), [maya-core/LICENSE](maya-core/LICENSE), [NOTICE](NOTICE), [TRADEMARKS.md](TRADEMARKS.md) y los avisos de terceros incluidos en `third_party/`.

**Distribución de licencias:** **MayaEngine (`maya-core/`, `models/`)** utiliza la **[Apache License, Version 2.0](maya-core/LICENSE)** (`Apache-2.0`) junto con [NOTICE](NOTICE) y [TRADEMARKS.md](TRADEMARKS.md); la aplicación (`maya_app/`), las cabeceras públicas del SDK C ABI (salvo `maya_gpu.h`), la interfaz web y el empaquetado utilizan la **[MIT License](LICENSE)**. Consulta todos los detalles en [LICENSES.md](LICENSES.md).
