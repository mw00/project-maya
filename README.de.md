<p align="center"><a href="README.md">English</a> | <a href="README.pt-BR.md">Português (Brasil)</a> | <a href="README.zh-CN.md">简体中文</a> | <a href="README.ja.md">日本語</a> | <a href="README.es.md">Español</a> | <a href="README.de.md">Deutsch</a></p>

<p align="center"><img src="assets/maya-logo.png" width="128" alt="Maya-Logo"></p>

<h1 align="center">Project Maya</h1>

<p align="center"><b>GLM-5.3-Flash (321 B), DeepSeek-V4.1-Flash-1214 und -1017 (748 B), Hy4.1-Flash / Hy4-Flash (220 B), Mistral 5 Nano (95 B), Qwen4-35B-A3B (35 B) und Inkling 2 Mini (26 B) auf deiner eigenen GPU</b><br>
privat und schnell · eine bis 16 NVIDIA-GPUs · AMD, Intel Arc und Windows · Chat, Bilder, mit OpenAI und Anthropic kompatible API · mehrere Anfragen gleichzeitig</p>

<p align="center">
<a href="https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/deepseek1214.svg" alt="DeepSeek-V4.1-Flash-1214 Maya (Downloads)"></a>
<a href="https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/deepseek.svg" alt="DeepSeek-V4.1-Flash-1017 Maya (Downloads)"></a>
<a href="https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/glm.svg" alt="GLM-5.3-Flash Maya (Downloads)"></a>
<a href="https://huggingface.co/peasantsmith/Hy4.1-Flash-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/hy41.svg" alt="Hy4.1-Flash Maya (Downloads)"></a>
<a href="https://huggingface.co/peasantsmith/Hy4-Flash-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/hy4.svg" alt="Hy4-Flash Maya (Downloads)"></a>
<a href="https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/nemochonk.svg" alt="Mistral 5 Nano Maya (Downloads)"></a>
<a href="https://huggingface.co/peasantsmith/Qwen4-35B-A3B-FITQ"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/qwen4.svg" alt="Qwen4-35B-A3B Maya (Downloads)"></a>
<a href="https://huggingface.co/peasantsmith/Inkling-2-Mini-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/inkling.svg" alt="Inkling 2 Mini Maya (Downloads)"></a>
</p>

<p align="center">Gegründet und geleitet von <b>Peasant Smith</b> (<a href="https://github.com/mw00">@mw00</a>), gemeinsam betreut
mit <b><a href="https://github.com/needmorevram">@needmorevram</a></b></p>

<p align="center"><a href="https://github.com/sponsors/mw00"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-ea4aaa?logo=githubsponsors&logoColor=white&style=for-the-badge" alt="Auf GitHub unterstützen" height="40"></a>
<a href="https://buymeacoffee.com/peasantsmith"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=black&style=for-the-badge" alt="Spendiere mir einen Kaffee" height="32"></a><br>
<sub>Du kannst Project Maya kostenlos nutzen. Läuft es auf deinem PC gut, hilfst du mit einer Spende bei der Finanzierung von Testhardware und Entwicklungsarbeit.</sub></p>

Modelle dieser Größe brauchen meist ein Rechenzentrum. Sechs davon laufen mit Maya auf der Hardware, die du schon hast:
**GLM-5.3-Flash**, **DeepSeek-V4.1-Flash-1214** und **-1017**, **Hy4.1-Flash / Hy4-Flash**, **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)**, **Qwen4-35B-A3B** und **Inkling 2 Mini**. Die einheitliche `maya-core`-Engine hält die im Gespräch am häufigsten genutzten Experten auf der GPU, die nächsten im RAM und die übrigen auf der NVMe-SSD. Im Laufe des Chats verschiebt sie die Experten nach Bedarf. Sie misst die Leistung deiner GPUs, CPU, des RAM und der SSD und passt sich daran an. Alles bleibt auf deinem Rechner.

- **Geschwindigkeit.** Bis zu 149 Token/s auf zwei RTX 5090 und einer RTX 4090, 124 auf zwei H100, 118 auf vier RTX 4090, 81 auf einer RTX PRO 6000 und über 30 auf einer einzelnen RTX 5090. [Messwerte aus der Praxis](#how-fast-is-it).
- **Nähe zum Original.** Mayas Quantisierungen von GLM-5.3-Flash erhalten 97,7-99,2 % der Zero-Shot-Genauigkeit des FP8-Modells. DeepSeek V4.1 (1017) · Maya-S wählt in 92,6 % der Fälle dasselbe nächste Token wie das Original, und die Quantisierungen von Hy4-Flash erreichen 88,5-96,6 %.
- **Anbindung.** Eine mit OpenAI und Anthropic kompatible API mit Werkzeugaufrufen für Programmieragenten.
- **Gleichzeitige Anfragen.** GLM-5.3-Flash, DeepSeek-V4.1-Flash (1214 und 1017), Qwen4-35B-A3B, Mistral 5 Nano und Inkling 2 Mini beantworten bis zu 8 Anfragen auf einmal. Das hilft Agenten mit mehreren Sitzungen und mehreren Personen an einem PC.
- **Alles dabei.** Chat und Live-Monitor im Browser, Bilder bei passenden Modellen, Denkstufen, eine Modellseite zum Herunterladen, Laden und Löschen sowie die Einrichtung mit einem Befehl.

Die einheitliche **MayaEngine (`maya-core/`)** und die eingebauten Modellmodule (`models/`) stehen unter der **Apache License, Version 2.0** ([maya-core/LICENSE](maya-core/LICENSE), [NOTICE](NOTICE), [TRADEMARKS.md](TRADEMARKS.md)). Die Anwendung (`maya_app/`), die öffentlichen C-ABI-SDK-Header, das Web-UI und die Paketierung bleiben unter der **MIT License** ([LICENSE](LICENSE); Übersicht in [LICENSES.md](LICENSES.md)).

*MayaEngine (maya-core) by Peasant Smith / Project Maya - https://github.com/mw00/MayaEngine (Apache-2.0; see NOTICE)*

*Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya*

## <a name="retired-engines"></a>Suchst du ein älteres Modell oder eine frühere Engine?

Mit `maya-core` (`v2.0.0`) unterstützt Project Maya die sechs oben genannten Modelle nativ. Für nicht mehr unterstützte Modelle und frühere Engines (einschließlich der früheren macOS-Metal-Version) ist **`v1.2.48`** die letzte Version vor `v2.0.0` - die vollständige Übersicht, Download-Links und Befehle zum Zurückwechseln stehen in **[docs/LEGACY_MODELS.md](docs/LEGACY_MODELS.md)**.

## <a name="quick-start"></a>Schnellstart

**Eigenständiger Benutzer-Installer (`v2.0.0`, empfohlen):** Lade `maya-engine-2.0.0-linux-x86_64.sh` (Linux) oder
`MayaEngine-Setup-2.0.0-win-x64.exe` (Windows) von den [GitHub-Releases](https://github.com/mw00/MayaEngine/releases)
herunter, führe das Programm aus und starte MayaEngine anschließend.

**Aus einem Quell-Checkout (`v2.0.0`):**

```sh
git clone https://github.com/mw00/MayaEngine.git && cd MayaEngine
# 1a. Neuinstallation aus einem Release-Paket mit signiertem Index + lokalem Modellordner:
./setup.sh --from "$BUNDLE" --model glm53 --quant Maya-S --model-dir "$MODEL_DIR"
# 1b. Oder Online-Neuinstallation über den Assistenten (`./setup.sh`) oder eine geprüfte signierte Index-URL:
#     ./setup.sh --index <signierte-release-index-url> --model glm53 --quant Maya-S --model-dir "$MODEL_DIR"
# 2. Engine und Web-Oberfläche starten (eigener Schritt):
./maya.sh launch
```

Öffne dann `http://127.0.0.1:8080`. In einem leeren Datenverzeichnis benötigt `./setup.sh` entweder `--from "$BUNDLE"`,
`--index <signierte-release-index-url>` oder den interaktiven Assistenten `./setup.sh` (sobald eine signierte Laufzeit
installiert ist, verknüpft `./setup.sh --model glm53 --quant Maya-S --model-dir "$MODEL_DIR"` weitere lokale Ordner direkt).
Unter Windows verwende `START-MAYA.bat setup ...` und anschließend `START-MAYA.bat launch`. Mehr unter [Installation](#install).

Die gesamte Dokumentation findest du in [docs/README.md](docs/README.md).

## <a name="the-models"></a><a name="deepseek-v41-flash-1017-new"></a><a name="minimax-m31-flash-new"></a>Modell auswählen

Jede Maya-Quantisierung trägt den Modellnamen und eine Stufe (XS, S, M oder L, je nachdem wie viele Bits die Experten
behalten). In `v2.0.0` übergibst du **Modellfamilie** (`--model`) und **Quantisierung** (`--quant`) getrennt zusammen
mit einem lokalen `--model-dir` (von Hugging Face geladen):

- `glm53` (`Maya-S`, `Maya-M`), `ds4` (`Maya-XS`, `Maya-S`), `hy4` (`Maya-XS-8GB`, `Maya-S`, `Maya-M`),
  `ik2` (`Maya-L`, `UD-Q4_K_XL`), `qwen4moe` (`FITQ`, `UD-IQ4_XS`, `Q8_0`) und
  `nemochonk` (`Maya-XS`, `Maya-S`, `Maya-M`, `Maya-L`).
- Beispiel (Neuinstallation): `./setup.sh --from "$BUNDLE" --model glm53 --quant Maya-S --model-dir "$MODEL_DIR"` (oder `--index <signierte-release-index-url>` für Online-Setup, danach `./maya.sh launch`).
- Die kombinierten Einrichtungs-IDs in der Tabelle (wie `glm-maya-s24` oder `nemochonk-maya-xs`) gelten nur für
  `v1.2.48` (`--engine legacy`).

| Modell | Maya-Quantisierung · v1.2.48-ID | Größe | Geeignet für |
| --- | --- | ---: | --- |
| **[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)**<br><sub>zai-org · MIT · 321 B, 18 B aktiv · bis 1M Kontext</sub> | **Maya-S** (Standard) · `glm-maya-s` | 96.5 GB | PCs mit kleinerem Gesamtspeicher (RAM und VRAM zusammen) |
| | Maya-S24 · `glm-maya-s24` | 94.7 GB | Karten bis 24 GB. Rund 1,5 GB mehr Platz für Experten, 14 % schnellere Dekodierung |
| | Maya-XS · `glm-maya-xs` | 73.4 GB | PCs mit 64 GB RAM und einer 24-GB-Karte bei 128K Kontext |
| | Maya-M · `glm-maya-m` | 116 GB | Mehr Speicher, vor allem für Werkzeugaufrufe und Frontend-Code |
| | Maya-M-Derisked · `glm-maya-m-derisked` | 116 GB | Maya-M mit einer experimentellen Gewichtsänderung von [Blackfrost_AI](https://x.com/Blackfrost_AI) gegen pauschale Ablehnungen |
| | Maya-L · `glm-maya-l` | 156.3 GB | Für besonders viel Speicher. Kommt dem Original am nächsten |
| **[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**<br><sub>DeepSeek · MIT · 748 B · bis 1M Kontext · Bildverarbeitung</sub> | **[Maya-XS](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF)** (empfohlen) · `deepseek-1214-maya-xs` | 283 GB | Modell, Entwurfsmodell und Bildencoder in rund 121 GB Speicher. N-Gramm-Tabellen bleiben auf der SSD. Auch Intel Arc (experimentell) |
| | **[Maya-S](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF)** · `deepseek-1214-maya-s` | 316 GB | Näher am Original. Rund 149 GB Gewichte plus Entwurfsmodell und Bildencoder (etwa 154 GB Speicher, N-Gramm-Tabellen auf SSD). Auch Intel Arc (experimentell) |
| | **[Maya-M](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF)** · `deepseek-1214-maya-m` | 338 GB | Von den dreien der vollen Präzision am nächsten. Rund 172 GB Gewichte plus Entwurfsmodell und Bildencoder (etwa 177 GB Speicher, N-Gramm-Tabellen auf SSD) |
| | beide GGUFs von unsloth, UD-Q4_K_XL und UD-Q8_K_XL · `deepseek-1214-ud-q4_k_xl` ... | 459-467 GB mit Tabellen | Jeweils mit Mayas N-Gramm-Tabellen, Entwurfsmodell und Bildencoder |
| **[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)**<br><sub>DeepSeek · MIT · 748 B</sub> | **Maya-S** (Standard) · `deepseek-maya-s` | 340 GB | Für jede Speichergröße. Was nicht in VRAM und RAM passt, wird von der SSD gelesen |
| | Maya-XS (v2) · `deepseek-maya-xs` | 277 GB | Das ganze Modell im Speicher eines 128-GB-PCs. Die Engram-Tabellen bleiben auf der SSD. v2 ist rund 12 % näher am Original und schreibt etwa 20 % schneller als v1. Ein erneuter Start der Einrichtung bietet das Update an |
| **[Hy4.1-Flash](https://huggingface.co/peasantsmith/Hy4.1-Flash-Maya-GGUF) / [Hy4-Flash](https://huggingface.co/tencent/Hy4-flash)**<br><sub>Tencent · [Tencent Hy License](LICENSE.hy4-flash) · 220 B · bis 1M Kontext · Bildverarbeitung · NVIDIA, AMD unter Linux</sub> | Maya-XS · `hy4-flash-maya-xs`<br>Maya-S · `hy4-flash-maya-s`<br>Maya-M · `hy4-flash-maya-m`<br>Maya-L · `hy4-flash-maya-l` | 44.8 GB<br>53.0 GB<br>68.4 GB<br>89.5 GB<br>jeweils plus eine N-Gramm-Tabelle mit 63.4 GB | Etwa 56-64 GB (Maya-XS, Karten ab 8 GB), 68-80 GB (Maya-S), 80-96 GB (Maya-M) oder 104-128 GB (Maya-L) RAM + VRAM. Maya-S, M und L laufen auf Karten ab 12 GB. Die N-Gramm-Tabelle bleibt auf der SSD |
| **[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)**<br><sub>Thinking Machines · Apache 2.0 · 26 B · bis 1M Kontext · Bildverarbeitung · NVIDIA, AMD unter Linux</sub> | [Maya-L](https://huggingface.co/peasantsmith/Inkling-2-Mini-Maya-GGUF) GGUF · `inkling-2-mini` | 17.6 GB | Karten ab 8 GB. Überzählige Experten bleiben im RAM. Ab 24 GB passt das gesamte Modell in den VRAM |
| **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)**<br><sub>Qwen · [Apache 2.0](LICENSE.qwen4) · 35 B, 3 B aktiv · Bildverarbeitung auf CPU und GPU · NVIDIA, AMD unter Linux, Intel Arc, CPU</sub> | **Empfohlen** [FITQ 4.0 bpw](https://huggingface.co/peasantsmith/Qwen4-35B-A3B-FITQ) · `qwen4-fitq-4.0bpw` (in der Einrichtung an erster Stelle) - [docs/maya-core/FITQ.md](docs/maya-core/FITQ.md) | 30.2 GB, inkl. 10.6 GB N-Gramm-Tabelle | Eine Datei mit MTP-Entwurfsmodell und N-Gramm-Tabelle. Alle Gewichte passen auf eine 24-GB-GPU. Bei kleineren Karten bleiben übrige Experten im RAM. Vorausgewählt, wenn VRAM und RAM ausreichen |
| | [GGUF-Quantisierungen von unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), alle 23 · `qwen4` (die Einrichtung schlägt eine vor) oder z. B. `qwen4-ud-q4_k_xl` | 21.3 GB (UD-IQ1_S)<br>36.2 GB (UD-Q4_K_XL)<br>60.0 GB (Q8_0) | Größte Quantisierung, die mit Platz für 256K Kontext auf die GPUs passt. Automatische Schichtverteilung bei mehreren GPUs. Übrige Experten bleiben im RAM oder auf der SSD. Ohne passende GPU läuft die CPU. Spekulative Dekodierung mit MTP und N-Grammen |
| | [GSQ-RCO-GGUFs von ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF): `GSQ-RCO-IQ2_S`, `GSQ-RCO-Q2_K_XL`, `GSQ-RCO-IQ3_XXS`, `GSQ-RCO-IQ3_S` · z. B. `qwen4-gsq-rco-iq2_s` | 35.2 GB (`IQ2_S`) bis 38.4 GB (`IQ3_S`), inkl. 21.8 GB N-Gramm-Tabelle | Mit Mayas Q8_0-N-Gramm-Tabelle, spekulativer MTP-Dekodierung und Bildverarbeitung auf der GPU |
| **[Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)**<br><sub>Mistral AI · Mistral 5 Ecosystem Open-Weight License · 95 B, 7 B aktiv · bis 1M Kontext · Bildverarbeitung · NVIDIA, AMD, Intel Arc (Paket für Windows, Eigenbau unter Linux)</sub> | [Maya-L](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF) · `nemochonk-maya-l` (verlustfrei) | 60.0 GB (+ 3.3 GB für Bilder) | Originalgewichte. Zwei oder drei 32-GB-GPUs (TP=2/3), eine Halo-APU mit 96-192 GB, Halo mit separater Radeon, Radeon mit 24 GB plus RAM oder Intel Arc (12 GB + RAM/SSD). Integriertes MTP-Entwurfsmodell, Bilder bei Bedarf und optionale Ablation von Ablehnungen |
| | [Maya-M](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF) · `nemochonk-maya-m` (IQ3_S) | 45.9 GB (+ 3.3 GB für Bilder) | Etwa 56-64 GB RAM + VRAM, zwei GPUs mit 24-32 GB oder eine APU mit 64-96 GB. Maya-L bleibt Standard, wenn es passt. KL zu Maya-L 0.0197. Gleiches integriertes MTP-Entwurfsmodell, Bilder und optionale Ablation von Ablehnungen |
| | [Maya-S](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF) · `nemochonk-maya-s` (IQ2_M) | 38.6 GB (+ 3.3 GB für Bilder) | Eine Datei für PCs mit etwa 48-56 GB RAM + VRAM. Maya-L bleibt Standard, wenn es passt. KL zu Maya-L 0.0444. Gleiches integriertes MTP-Entwurfsmodell, Bilder und optionale Ablation von Ablehnungen |
| | [Maya-XS](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF) · `nemochonk-maya-xs` (IQ2_XXS) | 28.44 GB (+ 3.3 GB für Bilder) | Eine Datei für PCs mit 8 GB GPU und 24-32 GB RAM. KL zu Maya-L 0.1172. Gleiches integriertes MTP-Entwurfsmodell, Bilder und optionale Ablation von Ablehnungen |

**Welches Modell passt auf deinen PC?** [docs/MEMORY.md](docs/MEMORY.md) nennt den empfohlenen Speicher je Modell (VRAM + RAM zusammen).

Alle sechs Modelle laufen auf NVIDIA ab V100 oder RTX 20 unter Linux und Windows sowie auf AMD unter Linux (siehe [Voraussetzungen](#what-you-need)). Hy4.1-Flash / Hy4-Flash läuft auf NVIDIA unter Linux und Windows sowie auf AMD unter Linux (Halo-APUs einschließlich Gorgon Halo und Radeon-Karten). Alle unterstützten Karten verarbeiten Bilder, auch mit 8 GB. Die DeepSeek-Größen enthalten die Engram-Tabellen für N-Gramme. Weitere Community-Quantisierungen (die GGUFs von unsloth für DeepSeek-V4.1-Flash-1214 und Qwen4-35B-A3B, EXL3-Varianten von LibertAIDAI und turboderp, Tencents Q4_K_M von Hy4-flash sowie unsloths UD-Q4_K_XL für Inkling 2 Mini) lädst du in `v2.0.0` lokal herunter und verknüpfst sie über `--model-dir` (für das frühere `v1.2.48` mit `--engine legacy`: `--setup --model hy4-flash-q4_k_m`, `--setup --model inkling-2-mini`; siehe [Einstellungen](docs/SETTINGS.md#hy4-flash) und [docs/INKLING2.md](docs/INKLING2.md)). Nicht mehr unterstützte Modelle bleiben in `v1.2.48` verfügbar ([docs/LEGACY_MODELS.md](docs/LEGACY_MODELS.md)). **Dateien, Entwurfsmodelle, Bildfunktionen und Optionen je Modell findest du in [docs/MODELS.md](docs/MODELS.md).**

## <a name="quality"></a>Qualität

Mayas Quantisierungen entstehen aus den veröffentlichten Gewichten jedes Modells und werden am Original gemessen.

- **GLM-5.3-Flash · Maya-Quantisierungen.** Sie erhalten 97,7-99,2 % der Zero-Shot-Genauigkeit des FP8-Modells und wählen in 83-90 % der Fälle dasselbe nächste Token (Maya-L 99,2 % und 90 %). Verfahren und Messungen stehen in [MAYA-S](https://github.com/mw00/MayaEngine/blob/v1.2.48/bench/results/MAYA-S.md), [MAYA-S24](https://github.com/mw00/MayaEngine/blob/v1.2.48/bench/results/MAYA-S24.md), [MAYA-M](https://github.com/mw00/MayaEngine/blob/v1.2.48/bench/results/MAYA-M.md) und [MAYA-L](https://github.com/mw00/MayaEngine/blob/v1.2.48/bench/results/MAYA-L.md).
- **DeepSeek V4.1 (1017) · Maya-S** wählt in 92,6 % der Fälle dasselbe nächste Token wie das Original.
- **Hy4-Flash · Maya-Quantisierungen.** Die Übereinstimmung reicht von 88,5 % (Maya-XS) bis 96,6 % (Maya-L), die KL-Divergenz sinkt von 0,16 auf 0,012. Die [Modellkarte](https://huggingface.co/peasantsmith/Hy4-Flash-Maya-GGUF) zeigt den Vergleich mit Tencents eigenen GGUFs.
- **Mistral 5 Nano · Maya-Quantisierungen.** Maya-L behält die veröffentlichten Originalgewichte. Auf separatem Testtext beträgt die KL-Divergenz zu Maya-L für Maya-M 0.0197, für Maya-S 0.0444 und für Maya-XS 0.1172. Kleinere Werte bedeuten größere Nähe. Mehr dazu auf der [Modellkarte](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF).
- **Historische `v1.2.48`-Modelle (in `v2.0.0` eingestellt, siehe [docs/LEGACY_MODELS.md](docs/LEGACY_MODELS.md)).** **MiniMax M3.1 · Maya-S** erreicht im Mittel über die Kategorien 87,6 % Übereinstimmung; **Ling-3.2-air · Maya-Quantisierungen** erreichen 88,1 % (Maya-S), 91,1 % (Maya-M) und 93,8 % (Maya-L).

Weitere Informationen stehen auf den Modellkarten bei [Hugging Face](https://huggingface.co/peasantsmith).

## <a name="how-fast-is-it"></a>Wie schnell ist Maya?

Historische Community-Messungen aus `v1.x` auf echten Rechnern, meist mit dem früheren `./maya.sh --bench` (`v1.2.x`, drei Antworten mit je 256 Token und Greedy-Sampling; Prefill mit 8K Token, sofern die Zeile nichts anderes angibt). Jede Zeile nennt die gemessene Version; die Tabellen für `MiniMax-M3.1-Flash`, `Qwen-3.8-Flash-Next (CYBER-FROST)` und `Ling-3.2-air` dokumentieren eingestellte `v1.2.48`-Engines als Referenz. Unter `v2.0.0` exportierst du einen bereinigten Hardware-Bericht mit `./maya.sh --bench-export report.json` (in `v1.2.48`: `--bench` und `--report`) für ein [GitHub-Issue](https://github.com/mw00/MayaEngine/issues).

<details><summary><b>Geschwindigkeitstests für GLM-5.3-Flash</b></summary>

| Rechner | Modell | Dekodierung (Antwort schreiben) | Prefill (Eingabe lesen) | Version | Gemessen von |
| --- | --- | ---: | ---: | --- | --- |
| **2x RTX 5090 32 GB + RTX 4090 48 GB** (PCIe 5.0 x8, 5.0 x8, 4.0 x4), Core i7-13700K, 188 GB RAM | Maya-S / Maya-M-Derisked (DFlash2), 32K Kontext | **148.6 / 123.4 Token/s** | 2605 / 2341 Token/s | v1.1.26 | @prismaillya17 (#498) |
| **2x H100 80 GB** (PCIe 5.0), Xeon Platinum 8488C, 504 GB RAM | Maya-L / Maya-M-Derisked, 1M Kontext | **122.4 / 123.7 Token/s** | 2099 / 1986 Token/s | v1.1.11 | @Molyleaf (#258, #259) |
| **4x RTX 4090 24 GB** (PCIe 4.0 x16), Xeon w7-3445, 62 GB RAM | Maya-S24 | **118 Token/s** | 4129 Token/s | v1.0.31 | @0xPreDa (#89) |
| **8x RTX 3090 24 GB** (PCIe 4.0, sechsmal x16 und zweimal x8), EPYC 7402P, 126 GB RAM | EXL3-4.05bpw (DFlash2), 1M Kontext | **117.4 Token/s** | 1470 Token/s | v1.1.15 | @MarkMakers (#414) |
| **4x RTX 3090 24 GB** | Maya-S24 / Maya-M (DFlash2), 256K Kontext | **100.8 / 86.5 Token/s** | 979 / 907 Token/s | v1.1.19 | @Whamp (#349) |
| **2x A100 80 GB** (PCIe 4.0 x16), EPYC 7742 (eine VM, 25 Threads), 161 GB RAM | Maya-M, 128K Kontext | **91.9 Token/s** | - | v1.1.19 | @driona-will-fluff (#326) |
| **RTX PRO 6000 Blackwell 96 GB**, Ryzen 7 9800X3D, 61 GB RAM | Maya-M, 256K Kontext | **81.0 Token/s** | 3102 Token/s | v1.1.7 | @yundddd (#172) |
| **4x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon E5-2630 v4, 126-504 GB RAM, SATA SSD | Maya-S / Maya-M / Maya-L, 32K Kontext | **69.7 / 67.2 / 43.3 Token/s** | 730 / 713 / 627 Token/s | v1.1.36 | @HansStrupat (#327, #340, #653) |
| **6x Tesla V100-SXM2 16 GB** (IBM AC922: 2x POWER9, 183 GB RAM, PCIe 3.0 x2 je Karte), RHEL 8 | Maya-S24, 1M Kontext | 69.6 Token/s | 692 Token/s (464 bei 2K) | v1.1.46 + #753 | @jefflaichunyin (#754) |
| **4x Tesla V100-SXM2 32 GB** (NVLink 2.0) | Maya-S, 32K Kontext | 68.4 Token/s | 549 Token/s | v1.1.18 | @jeremiahlangner (#333) |
| **4x Tesla V100-SXM2 16 GB**, Xeon E5-2643 v4, 63 GB RAM | Maya-XS, 128K Kontext | 64.0 Token/s (nach `--calibrate`) | 596 Token/s | v1.1.63 | @atollerus-tm (#997) |
| **1x H100 80 GB** (PCIe 5.0 x16), Xeon Platinum 8488C, 504 GB RAM | Maya-M-Derisked, 1M Kontext | 61.4 Token/s | 2014 Token/s | v1.1.15 | @Molyleaf (#260) |
| **2x NVIDIA CMP 170HX 64 GB** (PCIe Gen2 x4 je Karte), 2x Xeon E5-2690 v4, 91 GB RAM | Maya-M, alle Experten im VRAM | 61.3 Token/s | 514 Token/s | v1.0.6 | @ZackO2o (#22) |
| **2x RTX A6000 48 GB** (PCIe 4.0 x8), Core i9-13900K, 128 GB RAM, SATA SSD | Maya-S / Maya-M / Maya-L, 131K Token pro Prompt | 60.7 / 50.9 / 32.1 Token/s | 1726 / 1629 / 1298 Token/s (131K) | v1.1.20 | @everson (#371) |
| **4x RTX 4090 24 GB** (PCIe 4.0 x16), Xeon Platinum 8380, 251 GB RAM, SATA SSD | Maya-L, 1M Kontext | **60.6 Token/s** | 1458 Token/s (654 bei 2K) | v1.1.57 | @oscarlius (#938) |
| **4x AMD Instinct MI100 32 GB** (gfx908, PCIe 4.0 x16 je Karte), EPYC 7402, 252 GB RAM | Maya-S24, 256K Kontext | 58.5 Token/s | 493 Token/s (455 bei 2K) | v1.1.12 | @nsaxploit (#229) |
| **2x RX 7900 XTX 24 GB** (PCIe 4.0 x4 je Karte) + **Radeon 8060S** als Hilfskarte (Ryzen AI Max+ 395, 128 GB) | Maya-M, bis 512K Kontext | 56.0 Token/s (50.1 nach einem Prompt mit 456K Token) | 907 Token/s (114K) | v1.1.25 + #454-#457 | @pepuscz (#458) |
| **2x RTX 5880 Ada 45 GB** (PCIe 4.0 x16), Xeon Gold 5420+, 393 GB RAM | Maya-L, 256K Kontext | 54.5 Token/s | 1401 Token/s | v1.1.4 | @vjsyong (#149) |
| **2x NVIDIA CMP 170HX 40 GB** (PCIe Gen2 x16 je Karte), Xeon w3-2423, 128 GB DDR5 | Maya-S, 128K Kontext | 54.3 Token/s | 831 Token/s | v1.1.15 | @nvsofts (#263) |
| **2x RTX 3090 24 GB** (PCIe 4.0 x16, NVLink, Leistungsgrenze 252 W), Threadripper PRO 3975WX, 512 GB RAM | Maya-M / Maya-L, 128K Kontext | 54.1 / 40.3 Token/s | 936 / 850 Token/s | v1.1.23 | @ksim63-gif (#404) |
| **2x RTX 3090 24 GB** (PCIe 4.0 x16, Leistungsgrenze 225 W), Threadripper 3970X, 128 GB RAM | Maya-S24 | 53.0 Token/s | 885 Token/s | v1.1.2 | @briepala (#135) |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon E5-2696 v3, 128 GB DDR3L, Windows 10 | Maya-S, 128K Kontext | 52.9 Token/s | 616 Token/s | v1.1.20 | @noahark (#346) |
| **RTX 3090 24 GB + RTX 3060 12 GB** (PCIe 4.0 x16, Schichtaufteilung), Threadripper PRO 3975WX, 247 GB RAM, Ubuntu 26.04.1 | Maya-S24, 1M Kontext, MTP, optimiert | 51.7 Token/s | 843 Token/s (553 bei 2K) | v1.2.22 | @zeljkokalezic (#1820) |
| **2x NVIDIA A30 24 GB** (PCIe 4.0 x16 je Karte, 165 W), Xeon Gold 6338 (128 Threads), 377 GB RAM, Ubuntu 24.04 | Maya-S24, 32K Kontext, MTP | 50.8 Token/s | 843 Token/s (585 bei 2K) | v1.1.93 | @privat (#1517) |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 253 GB RAM, Windows 11 | Maya-L, 512K Kontext | 48.8 Token/s | 3810 Token/s | v1.1.43 | @Andrey0710 (#730) |
| **4x Tesla V100 32 GB** (PCIe 3.0 x16), 24 CPU Kerne, RAM-Limit von 100 GiB | Maya-L, 32K Kontext | 48.3 Token/s (nach `--calibrate`) | 499 Token/s | v1.1.3 | @areslp ([#130](https://github.com/mw00/MayaEngine/issues/130)) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201), Core i5-13500, 96 GB DDR5 | Maya-S, 128K Kontext | 45.2 Token/s | 848 Token/s | v1.1.57 | @rim-jaynor (#942) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201, PCIe 4.0 x16 je Karte, 240 W), EPYC 7313, 256 GB RAM | Maya-M-Derisked, 256K Kontext | 44.4 Token/s | 703 Token/s | v1.1.28 | @knoodrake (#509) |
| **4x RTX 3090 24 GB** (PCIe 4.0 x8 hinter einem Switch), Xeon Platinum 8260M, 376 GB RAM | Maya-L, 1M Kontext | 44.2 Token/s (optimiert) | 698 Token/s | v1.1.17 | @foureight84 (#302) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201, PCIe 4.0 x8 je Karte), Ryzen 5 3600, 64 GB RAM | Maya-S24 / Maya-M-Derisked, 256K Kontext | 44.1 / 24.9 Token/s | 704 / 617 Token/s | v1.1.20 | @gegnep (#395) |
| **2x RTX 3090 24 GB** (PCIe 4.0 x16, Leistungsgrenze 250 W), EPYC 7452, 256 GB RAM | Maya-M / Maya-L, 128K Kontext | 44.0 / 30.2 Token/s | 860 / 801 Token/s | v1.1.4 | @orochifj (#165) |
| **8x AMD Instinct MI50 32 GB** (gfx906, PCIe), EPYC 7K62, 112 GB RAM | Maya-L, 128K Kontext | 43.3 Token/s | 288 Token/s | v1.1.52 | @abluesheep (#830) |
| **2x RTX 3090 24 GB** (PCIe 4.0 x8 je Karte), Ryzen 7 5800X3D, 126 GB RAM, NVMe | Maya-S24, 256K Kontext | 42.9 Token/s | 879 Token/s (411 bei 2K) | v1.1.25 | @drrck82 (#169) |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 253 GB RAM, Windows 11 | Maya-L, Sitzung eines Programmieragenten von 265K auf 482K Token gewachsen | 42.4 Token/s (Median aus 51 Antworten) | - | v1.1.53 | @Andrey0710 (#873) |
| **2x RTX 4090 24 GB** (PCIe 3.0 + 4.0 x16), 2x Xeon Silver 4309Y, 188 GB RAM | Maya-S24 | 40.5 Token/s | 1271 Token/s | v1.1.0 | @fuad00 (#122) |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 4.0 x16), Ryzen 5 5600, 92 GB DDR4 | Maya-L, 1M Kontext | 39.6 Token/s | 2708 Token/s (3246 warm) | v1.1.28 | @QueTensors (#532) |
| **4x Tesla T10 15 GB** (PCIe 3.0 x16), Xeon E5-2680 v4, 63 GB RAM | Maya-S24, 100K Kontext | 38.4 Token/s | 393 Token/s | v1.1.16 | @zeallag (#291) |
| **RTX 5090 32 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 96 GB DDR5, Windows 11 | Maya-XS, 64K Kontext, optimiert | 36.8 Token/s | 2884 Token/s (1608 bei 2K) | v1.1.74 | @ahostbr (#1177) |
| **4x Tesla V100-SXM2 16 GB + RTX 3060 12 GB** (V100 über NVLink 2.0 vollvermascht, je PCIe 3.0 x4 zum Host, 3060 nur über PCIe), Ryzen 9 9950X, 123 GB RAM | Maya-M, 256K Kontext, MTP | 35.9 Token/s | 497 Token/s (292 bei 2K) | v1.1.90 | @pavelrzn (#1484) |
| **2x Tesla V100 32 GB** (PCIe 3.0 x16 je Karte, Leistungsgrenze 150 W), EPYC 7V12, 256 GB DDR4-3200 | Maya-L, 128K Kontext | 34.9 Token/s (nach `--calibrate`) | 589 Token/s | v1.1.52 | @scranst (#939) |
| **2x Tesla V100 32 GB** (PCIe 3.0 x8 je Karte), Ryzen 9 7945HX3D, 96 GB RAM | Maya-M / Maya-L | 33.8 / 13.3 Token/s | 490 / 372 Token/s | v1.1.11 | @nkhaooat (#208) |
| **RTX 3090 24 GB + RTX 3060 12 GB** (PCIe 4.0 x16), EPYC 7702P (8-Kanal-DDR4), 141 GB RAM (eine VM) | Maya-M, 128K Kontext | 33.7 Token/s | 682 Token/s | v1.1.4 | @erikash (#157) |
| **2x RX 9070 16 GB** (gfx1201, PCIe x8 je Karte), Ryzen 9 9950X, 89 GB RAM | Maya-S24, 128K Kontext, optimiert | 33.0 Token/s | 562 Token/s | v1.1.56 | @bob-u (#934) |
| **AMD Gorgon Halo** (Ryzen AI Max+ PRO 495, 192 GB gemeinsamer Speicher, davon 160 GB für die GPU), Windows 11 | Maya-S, 32K Kontext | 31.5 Token/s | 342 Token/s | v1.1.37 | @tobitege (#663) |
| **RTX 5090 32 GB**, Ryzen 9 7950X, 96 GB DDR5 | Maya-M | 30+ Token/s | ~2000 Token/s | vor v1.0.30 | @siganos (#43) |
| **2x RTX 3090 24 GB** (PCIe 4.0 x16, NVLink), Threadripper PRO 3955WX, 247 GB RAM | EXL3-3.05bpw, 128K Kontext | 29.2 Token/s | - | v1.1.9 | @catonooka (#187) |
| **2x Tesla P40 24 GB** (Pascal, PCIe 3.0 x16), EPYC 7302P (eine VM), 184 GB RAM | Maya-S24 / Maya-L | 28.0 / 16.9 Token/s | 202 / 194 Token/s | v1.1.11 + #214 | @Jw88888 (#212) |
| **RX 7900 XTX 24 GB + Radeon 8060S** als Hilfskarte (Ryzen AI Max+ 395, 128 GB) | Maya-S24, 114K Token pro Prompt | 27.5 Token/s | 836 Token/s (114K) | v1.1.17 | @pepuscz (#311) |
| **1x RTX 3090 24 GB** (PCIe 4.0 x16), EPYC 7702P (8-Kanal-DDR4), 141 GB RAM (eine VM) | Maya-M, 128K Kontext | 27.0 Token/s | 1069 Token/s | v1.1.4 | @erikash (#157) |
| **RTX 4080 SUPER 32 GB** (auf 32 GB umgebaute Karte), Threadripper 3970X, 157 GB RAM, SATA SSD | Maya-S24, 262K Kontext | 26.7 Token/s | 1552 Token/s | v1.1.11 | @Micro-ATP (#200) |
| **3x Tesla V100 16 GB** (PCIe 3.0 x16), 2x Xeon E5-2690 v4, 62 GB RAM | Maya-S, 128K Kontext | 26.6 Token/s | 497 Token/s | v1.1.11 | @saatvik-viniak (#211) |
| **4x RTX 3080 20 GB**, 64 GB DDR4 | Maya-M, 512K Kontext | 26.3 Token/s (ein Tag Nutzung) | - | v1.0.33 | @CoolJohn-lab (#104) |
| **1x RTX 3090 24 GB** (Leistungsgrenze 225 W), Threadripper 3970X, 128 GB RAM | Maya-S24 | 26.0 Token/s | 913 Token/s | v1.1.2 | @briepala (#135) |
| **1x L40S 48 GB** (vGPU), Xeon Platinum 8580 (eine VM, 32 vCPUs), 504 GB RAM | UD-Q4_K_XL / UD-Q5_K_XL / Q8_0, 512K Kontext | 26.0 / 22.3 / 17.8 Token/s | 1987 / 1877 / 1750 Token/s (185K) | v1.1.32 | @talisp (#577) |
| **RTX 4090 24 GB** (PCIe 4.0 x16), 2x Xeon Silver 4310, 251 GB RAM | Maya-S24, 32K Kontext | 25.7 Token/s | 1963 Token/s | v1.1.24 | @oscarlius (#420) |
| **RTX PRO 4000 Blackwell 24 GB**, Core i9-13900K, 128 GB DDR5 | Maya-S24 | 24.7 Token/s | 1146 Token/s | v1.1.7 | @morrisfamily (#174) |
| **2x Tesla V100 16 GB** (PCIe 3.0 x16), 2x Xeon E5-2696 v4, 128 GB DDR3-1866 | Maya-M, 256K Kontext | 24.6 Token/s (normales Sampling) | 1092 Token/s (12K) | v1.1.49 | @c200762620-max (#790) |
| **RTX 5090 32 GB** (PCIe 5.0 x16), Core i9-13900K, 64 GB RAM, Windows 11 | Maya-S, 128K Kontext | 23.0 Token/s | 2173 Token/s | v1.1.3 | @gianbing (#139) |
| **4x Tesla T4 16 GB**, Xeon E5-2660 v2, 220 GB RAM | Maya-S | 22.6 Token/s | 416 Token/s | v1.0.16 | @ksanislo (#36) |
| **2x RTX 2080 Ti 22 GB** (umgebaut, NVLink, PCIe 3.0 x16, 250 W), Xeon E5-2686 v4, 247 GB RAM, SATA SSD | Maya-M, 1M Kontext | 22.0 Token/s | 533 Token/s | v1.1.36 | @blackxwhite88 (#675) |
| **Radeon AI PRO R9700 32 GB** (gfx1201), Core i5-14400F, 128 GB RAM | Maya-S | 21.4 Token/s | - | v1.1.12 | @potatopote-debug (#213) |
| **1x NVIDIA CMP 170HX 64 GB** (PCIe Gen2 x16), Core i7-9700K, 32 GB RAM | Maya-S24, 32K Kontext | 20.6 Token/s | 797 Token/s | v1.1.8 | @Kanorin-chan (#281) |
| **2x Quadro RTX 5000 16 GB** (Turing, PCIe 3.0 x16 je Karte, 200 W), Xeon W-2133, 94 GB RAM | Maya-S, 128K Kontext | 18.8 Token/s | 494 Token/s | v1.1.39 | @arpleasa (#707) |
| **AMD Radeon 8060S** (Ryzen AI Max+ 395, 128 GB, 96 GB davon für die GPU), Windows 11 | Maya-S | 18.3 Token/s | 320 Token/s | v1.0.30 | @LIN-LAB-AI (#102) |
| **2x Tesla V100-SXM2 16 GB** (PCIe 3.0 x16, Leistungsgrenze 225 W), EPYC 7302, 123 GB DDR4, Ubuntu 22.04 | Maya-M, 32K Kontext, spekulative MTP-Dekodierung | 18.3 Token/s (nach `--calibrate`) | 630 Token/s (244 bei 2K) | v1.1.84 | @PurPotato (#1383) |
| **RTX 3090 Ti 24 GB** (PCIe 3.0 x16, eine VM), EPYC 7302P, 240 GB RAM | Maya-L, 32K Kontext | 18.2 Token/s (optimiert, #177) | 791 Token/s | v1.1.7 | @Jw88888 (#177) |
| **3x Tesla P100 16 GB** (Pascal, PCIe 3.0 x8, 3.0 x8, 2.0 x4), Ryzen 5 2600, 64 GB RAM | Maya-S24, 64K Kontext | 17.9 Token/s | 105 Token/s | v1.1.28 + #479 | @maxlawrie (#504) |
| **2x RX 6800 16 GB** (gfx1030, PCIe 3.0 x16 je Karte), Core i9-7980XE, 256 GB DDR4-2666 | Maya-L, 1M Kontext | 16.7 Token/s | 195 Token/s | v1.1.56 | @digitalhomesteader (#895) |
| **RTX 4090 24 GB**, Ryzen 7 9700X, 64 GB RAM | Maya-S24, 32K Kontext | 16.6 Token/s | 1320 Token/s | vor v1.1.17 | @MagikEh (#274) |
| **RTX 5070 12 GB** (PCIe 4.0 x16), EPYC 7302 (4-Kanal-DDR4), 126 GB RAM | Maya-S24, 64K Kontext | 16.6 Token/s | 323 Token/s | v1.1.45 | @hugou74130 (#755) |
| **NVIDIA DGX Spark** (GB10, 121 GB gemeinsamer Speicher) | Maya-S, 128K Kontext | 16.5 Token/s | ~730 Token/s (6K-Prompt) | v1.1.15 | @ericoh88 (#282) |
| **RTX 4090 24 GB**, Ryzen 9 9950X3D, 192 GB DDR5, Windows 11 | Maya-L, 128K Kontext | 16.4 Token/s | 1371 Token/s | v1.0.24 | @npc97 (#63) |
| **Radeon AI PRO R9700 32 GB** (gfx1201, in einer KVM-VM), Ryzen 9 7900 (20 vCPU), 128 GB RAM | Maya-M, 256K Kontext | 15.6 Token/s | 404 Token/s (369 bei 2K) | v1.1.70 | @paq85 (#1093) |
| **RTX A4000 16 GB** (Leistungsgrenze 110 W), Core i7-14700, 64 GB DDR5-5600 | Maya-XS, 256K Kontext, reale Programmiersitzung | 15.2 Token/s (15.6 bei 32K) | 573 Token/s (21K Token) | v1.1.64 | @kai-r (#999) |
| **RTX 5090 Laptop 24 GB**, Core Ultra 9 275HX, 64 GB RAM, Windows 11 (Laptop) | Maya-S24 | 14.5 Token/s | 994 Token/s | v1.0.30 | @klvnblst (#67) |
| **RTX 3090 24 GB** (PCIe 4.0 x16, Leistungsgrenze 262.5 W), Ryzen 5 5600X, 64 GB DDR4, Windows 11 | Maya-XS, 128K Kontext, spekulative Dekodierung aus | 13.3 Token/s (nach `--calibrate`) | 1049 Token/s (574 bei 2K) | v1.1.86 | @ByteJuggler (#1429) |
| **2x RTX 4060 Ti 16 GB** (PCIe 3.0 x8 je Karte), Core i7-10700K, 128 GB DDR4, SATA SSD | UD-IQ3_XXS, 128K Kontext | 13.0 Token/s | 385 Token/s | v1.1.42 | @oisee (#723) |
| **RTX 4090 24 GB**, Core i9-13900K, 64 GB DDR5-6000, Windows 11, zwei NVMe-Laufwerke | Maya-S24, 256K Kontext, 4 GB RAM-Reserve, spekulative Dekodierung aus | 12.15 Token/s | 1,118.5 Token/s (298 bei 2K) | v1.2.22 | @Vyviel (#1825) |
| **Quadro P5200 16 GB** (Pascal, Laptop: HP ZBook 17 G5, PCIe 3.0 x16), Core i7-8850H, 64 GB DDR4-2667, Windows 11 | Maya-XS, 32K Kontext, spekulative Dekodierung aus | 5.5 Token/s | 95 Token/s (92 bei 2K) | v1.1.88 + #1431 | @Haukr777 (#1440) |

</details>

<details><summary><b>Geschwindigkeitstests für DeepSeek-V4.1-Flash</b></summary>

| Rechner | Modell | Dekodierung (Antwort schreiben) | Prefill (Eingabe lesen) | Version | Gemessen von |
| --- | --- | ---: | ---: | --- | --- |
| **8x RTX 5090 32 GB**, Xeon Gold 6530, 1 TB RAM | Maya-S, 512K Kontext, `--parallel 4` | **184.2 Token/s** | 2510 Token/s | v1.1.34 | @etevrfed34-commits (#585) |
| **4x RTX 4090 24 GB** (PCIe 4.0 x16, BAR1 P2P, 300 W je Karte, `--tp 2`), 2x Xeon Platinum 8380, 251 GB RAM, SSD | Maya-S von 1214 (IQ4_NL Engram im RAM), 1M Kontext, `--parallel 4`, DSpark (API-Benchmark) | **130-211 Token/s** (Code, 108-132 Fließtext, 170-187 bei 362K, 172 bei 728K) | **6,168-6,845 Token/s** (128K-362K kalt, 5,890 bei 728K) | v1.2.35 + #1845, #2007, #2012, #2044, #2045, #2096 + lokale Patches | @oscarlius |
| **2x H100 80 GB** (PCIe 5.0 x8 und x16), Xeon Platinum 8488C, 504 GB RAM, Debian 13 | Maya-M, 1M Kontext, FP4 KV, DSpark, `--tp 2 --parallel 4` | **179.2 Token/s** | 3852 Token/s (1965 bei 2K) | v1.2.35 | @Molyleaf (#2047) |
| **1x RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Core i9-14900K, 192 GB RAM, Windows 11 | Maya-S von 1214, 256K Kontext, DSpark (API-Benchmark) | **102.5 Token/s** (kurz, 101.4 bei 80K, 107.7 warm) | **5,915 Token/s** (80K kalt, 6,126 warm) | v1.2.39 | @DikiyLifter (#2182) |
| **10x RTX 3090 24 GB** (Tensorparallelität 2, PCIe 4.0 x4 je Karte, 200 W), Xeon (24 Threads), 64 GB RAM | EXL3 2.9 bpw, 1M Kontext | **97.0 Token/s** | 2390 Token/s (128K) | v1.1.28 | @DoktorMincs (#494) |
| **2x RTX 3090 24 GB + 1x RTX PRO 5000 Blackwell 48 GB**, EPYC 7302P, 224 GB DDR4-2666, Arch Linux | Maya-XS, 1M Kontext, DSpark | **91.3 Token/s** | 1344 Token/s (716 bei 2K) | v1.1.93 | @apriori (#1552) |
| **4x RTX 4090 24 GB** (350 W je Karte), EPYC 7702, 252 GB RAM | Maya-S, 256K Kontext, DSpark | 89.8 Token/s | 1101 Token/s (523 bei 2K) | v1.1.74 | @morlz (#1096) |
| **RTX 6000D 85 GB** (PCIe 5.0 x16), Threadripper PRO 9965WX, 251 GB RAM | EXL3 2.9 bpw, 512K Kontext | **89.3 Token/s** | 1687 Token/s (2836 bei 33K) | v1.1.25 | @Ross-Yang-94 (#423) |
| **1x RTX 4090 48 GB** (PCIe 4.0 x16), EPYC 9B14, 283 GB RAM | Maya-S, 256K Kontext | 87.9 Token/s | 1414 Token/s (450 bei 2K) | v1.1.65 | @wangminle (#1021) |
| **2x A100-SXM4 80 GB**, Xeon Platinum 8360Y, 1 TB RAM | Maya-S, 1M Kontext | **87.4 Token/s** | 2084 Token/s | v1.1.34 | @SunYong0821 (#445, #594) |
| **5x RTX 4090 24 GB** (300 W je Karte), EPYC 7763, 504 GB RAM | Maya-S, 256K Kontext, DSpark | 84.1 Token/s | 1013 Token/s (446 bei 2K) | v1.1.74 | @morlz (#1096) |
| **2x RX 7900 XTX 24 GB** (Tensorparallelität 2, PCIe 4.0 x4 je Karte) + **Radeon 8060S** als Hilfskarte (Ryzen AI Max+ 395, 128 GB), Modell auf USB4-NVMe | Maya-XS (v2), 512K Kontext, `DS4_INDEX_TC=1` | **82.5 Token/s** | 1587 Token/s (130K, 663 bei 8K) | v1.1.50 + #801 | @pepuscz (#797) |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 253 GB RAM, Windows 11 | Maya-S, 256K Kontext | 72.3 Token/s | 1757 Token/s | v1.1.43 | @Andrey0710 (#737) |
| **2x RX 7900 XTX 24 GB** (Tensorparallelität 2, PCIe 4.0 x4 je Karte) + **Radeon 8060S** als Hilfskarte (Ryzen AI Max+ 395, 128 GB), Modell auf USB4-NVMe | EXL3 2.25 bpw, 1M Kontext, DSpark | 69.4 Token/s | 1801 Token/s (120K, 932 bei 8K) | v1.1.56 + #867, #904, #945, #967, #968 | @pepuscz (#969) |
| **2x RTX PRO 5000 Blackwell 72 GB**, Ryzen 9 9950X3D, 249 GB DDR5 | Maya-S, 512K Kontext | 68-71 Token/s (Fließtext), bis 162 (Code), optimiert | ~3700 Token/s (42K) | v1.1.28 | @realsquall1980-art (#424) |
| **4x RTX 4090 24 GB** (PCIe 4.0 x16), 2x Xeon Platinum 8380, 251 GB RAM, SATA SSD | Maya-S, 256K Kontext | **67.5 Token/s** | 1087 Token/s (400 bei 2K) | v1.1.51 | @oscarlius |
| **2x RX 7900 XT 20 GB** (Tensorparallelität 2, PCIe 4.0 x4 je Karte) + **Radeon 8060S** als Hilfskarte (Ryzen AI Max+ 395, 128 GB), interne NVMe | Mia-AiLab EXL3 2.5 bpw (1214), 512K Kontext, DSpark, verlustfrei | 63.9 Token/s (eingelaufen, 44.1 kalt, 43.4 `--bench`) | 1,653 Token/s (120K, 1,605 bei 160K, 739 bei 8K `--bench`) | v1.2.21 + #1901, #1936, #2078, #2081 | @zyYuc (#2083) |
| **1x A100-SXM4 80 GB**, Xeon Platinum 8360Y, 1 TB RAM | Maya-S, 1M Kontext | 60.2 Token/s | 241 Token/s | v1.1.34 | @SunYong0821 (#594) |
| **3x Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-XS von 1214, 256K Kontext, DSpark | 58.3 Token/s | 842 Token/s (475 bei 2K) | v1.2.17 | Projektleitung |
| **2x NVIDIA CMP 170HX 80 GB** (entsperrt, 225 W je Karte, TP=2, PCIe 3.0 x16), 2x Xeon E5-2673 v4, 188 GB RAM | Maya-S (IQ2_XXS Experten, Q8_0 dicht), 65K Kontext, DSpark + Suffixsuche (API-Benchmark, 32K Prompt, 512 Token) | 58-169 Token/s (60 Fließtext, 133 Python, 169 wiederholend) | 2,147-3,559 Token/s (32K, 2,182 Fließtext, 2,875 Python, 3,559 wiederholend) | v1.2.22 | @weicj (#1824) |
| **2x NVIDIA CMP 170HX 64 GB**, EPYC 7R13, 512 GB RAM | Maya-S, 1M Kontext | 57.4 Token/s | 360 Token/s (117 bei 2K) | v1.1.58 | @uris-code1 (#961) |
| **1x RTX 4080 SUPER 32 GB** (auf 32 GB umgebaute Karte, PCIe 4.0 x16), EPYC 7713P, 256 GB DDR4-2666, Ubuntu 24.04 | Maya-M von 1214, 1M Kontext, DSpark | 54.3 Token/s | 1,031 Token/s (359 bei 2K) | v1.2.25 | @Vrownie (#2295) |
| **RTX 3090 24 GB + RTX 3060 12 GB** als Hilfskarte (PCIe 4.0 x16), Threadripper PRO 3975WX, 247 GB RAM, Ubuntu 26.04.1 | Maya-S von 1214, 1M Kontext, DSpark | 53.7 Token/s | 1,136 Token/s (401 bei 2K) | v1.2.19 | @zeljkokalezic (#1809) |
| **4x AMD Instinct MI100 32 GB** (gfx908, PCIe 4.0 x16 je Karte), EPYC 7402, 252 GB RAM | Maya-XS, 32K Kontext | 51.8 Token/s | 172 Token/s | v1.1.22 | @nsaxploit (#396) |
| **4x RTX 3090 24 GB** (PCIe 3.0, SM-Takt begrenzt auf 1500 MHz), Threadripper 1950X, 126 GB RAM | Maya-S, 256K Kontext | 50-53 Token/s (Code), 40-43 (Fließtext) | 947 Token/s (10K), 1954 (90K) | v1.1.26 | @mgabor3141 (#448) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201, PCIe x16), EPYC 74F3, 512 GB DDR4 ECC, Linux, ROCm 7.2.1 | Maya-S, 512K Kontext, FP4 KV, DSpark, `--parallel 4 --tp 2`, DMA + DSpark VRAM cap | 49.1 Token/s (57.4 über 4 Streams) | 845 Token/s (6.7K) | v1.2.13 | @eiknarf88 (#1708) |
| **2x NVIDIA A40 48 GB** (PCIe 4.0 x16), 2x Xeon Gold 6330, 256 GB RAM, Windows Server 2022 | Maya-S, 256K Kontext | 48.9 Token/s (optimiert) | ~660 Token/s (3K) | v1.1.28 | @yjyz1011 (#508) |
| **2x RX 7900 XTX 24 GB** (Tensorparallelität 2, PCIe 4.0 x4 je Karte) + **Radeon 8060S** als Hilfskarte (Ryzen AI Max+ 395, 128 GB), Modell auf USB4-NVMe | EXL3 2.25 bpw, 1M Kontext, DSpark | 48.6 Token/s | 650 Token/s (8K) | v1.1.56 | @pepuscz (#905) |
| **2x RTX PRO 6000 Blackwell 96 GB** (Tensorparallelität 2, PCIe 5.0), Core Ultra 7 270K Plus, 188 GB DDR5 | UD-Q8_K_XL, 1M Kontext, DSpark | 48.3 Token/s | 1245 Token/s (3360 bei 48K) | v1.1.51 | @markrussi (#819) |
| **2x RTX 3090 24 GB**, EPYC 7413, 256 GB RAM, Debian testing | Maya-M von 1214, 256K Kontext | 48.1 Token/s | 953 Token/s (8K `--bench`) | v1.2.43 | @FidoWue (#2280) |
| **RTX 5090 32 GB** (600 W, PCIe 5.0 x16) + **2x RTX 3090 24 GB** (je etwa 297 W, flache 787-mV-Kurve), Threadripper PRO 9965WX (übertaktet, 5.4 GHz auf allen Kernen), 255 GB DDR5-6400, Windows 11 | UD-Q3_K_XL, 384K Kontext, DSpark | 47.2 Token/s | 566 Token/s (8K) | v1.1.76 | @kyle-see (#1242) |
| **RTX 5090 32 GB** (PCIe 5.0 x16) + **2x Quadro RTX 8000 48 GB** (OCuLink / USB4, Gen3 x2), Ryzen 9 9950X3D, 64 GB DDR5-6000, Linux | UD-IQ1_M von 1214 (manuell erstelltes Paket), 64K Kontext | 45.7 Token/s | 712 Token/s (433 bei 2K) | v1.2.19 | @KCrawford100 (#1776) |
| **RTX 4090 24 GB** (PCIe 4.0 x8), Ryzen 9 9950X3D, 192 GB DDR5 | Maya-XS, 64K Kontext | 44.1 Token/s | 539 Token/s | v1.1.27 | @naeq (#503) |
| **4x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon E5-2630 v4, 504 GB RAM | Maya-S / UD-Q4_K_XL / UD-Q8_K_XL, 64K Kontext | 44.0 / 28.6 / 29.7 Token/s | 592 / 236 / 233 Token/s | v1.1.49 | @HansStrupat (#785) |
| **2x RTX 4090 D 48 GB** (300 W je Karte, PCIe 4.0 x16), EPYC 7452, 512 GB RAM | EXL3 2.9 bpw, 256K Kontext, DSpark | 43.7 Token/s | 1236 Token/s (669 bei 2K) | v1.1.76 | @handmade0octopus (#1006) |
| **RX 7900 XTX 24 GB** (PCIe 4.0 x4) + **Radeon 8060S** als Hilfskarte (Ryzen AI Max+ 395, 128 GB), Modell auf USB4-NVMe | EXL3 2.25 bpw, 1M Kontext, DSpark | 43.3 Token/s | 371 Token/s (8K) | v1.1.56 | @pepuscz (#908) |
| **1x L40S 48 GB** (vGPU), Xeon Platinum 8580 (eine VM, 32 vCPUs), 504 GB RAM | UD-Q8_K_XL, 256K Kontext | 43.2 Token/s | 1862 Token/s (174K) | v1.1.32 | @talisp (#577) |
| **AMD Gorgon Halo** (Ryzen AI Max+ PRO 495, 192 GB gemeinsamer Speicher, davon 160 GB für die GPU), Windows 11 | orcarouter abliterated Mix-128G, 256K Kontext, DSpark | 43.2 Token/s | 453 Token/s | v1.1.37 | @tobitege (#663) |
| **2x RX 7900 XTX 24 GB** (Tensorparallelität 2, PCIe 4.0 x4 je Karte) + **Radeon 8060S** als Hilfskarte (Ryzen AI Max+ 395, 128 GB), Modell auf USB4-NVMe | Maya-S, 512K Kontext, `DS4_INDEX_TC=1` | 41.7 Token/s (49.4 nach einem Prompt mit 130K Token, im Cache) | 1378 Token/s (130K, 478 bei 8K) | v1.1.48 + #801 | @pepuscz (#797) |
| **RTX 3090 24 GB + RTX 3060 12 GB** als Hilfskarte (PCIe 4.0 x16), Threadripper PRO 3975WX, 247 GB RAM, Ubuntu 26.04.1 | Maya-XS von 1017, 1M Kontext, DSpark (512 Token je Antwort) | 40.5 Token/s | 1,115 Token/s (1,630 bei 32K, 1,782 bei 64K) | v1.2.19 | @zeljkokalezic (#1791) |
| **1x L40S 48 GB** (vGPU), 32 vCPUs, 503 GB RAM, Ubuntu 22.04 | UD-Q8_K_XL von 1214 (manuell erstelltes Paket), 1M Kontext, DSpark, `--parallel 2` | 40.0 Token/s | 1,303 Token/s (2,148 bei 32K, 2,353 bei 128K) | v1.2.18 | @talisp (#1753) |
| **4x RTX 3090 24 GB** (PCIe 4.0 x16), Threadripper PRO 3975WX, 502 GB RAM | UD-Q8_K_XL, 256K Kontext | 37.1 Token/s | 596 Token/s | v1.1.50 | @bandito1 (#766) |
| **2x AMD Radeon 8060S** (je 128 GB gemeinsamer Speicher, zwei Knoten über USB4), Ryzen AI Max+ 395 | Maya-XS, 1M Kontext, DSpark, lokaler Ablationsvektor | 36.5 Token/s | 672 Token/s (495 bei 2K) | v1.2.27 + lokaler USB4-Patch | @rjnevins (#2102) |
| **4x RX 7900 XT 20 GB** (gfx1100, `--tp 4`, optimiert), 2x Xeon E5-2699C v4 (Dell T7910), 1 TB DDR4-2400 | UD-Q4_K_XL | 35.0 Token/s | - | v1.1.32 | @Cass67 (#566) |
| **1x GTX 1080 Ti 11 GB + 1x RTX 2060 6 GB**, EPYC 9654, 256 GB RAM, Ubuntu | Maya-S von 1214, 128K Kontext, DSpark + Suffixsuche, `--parallel 2`, optimiert (`DS4_SPLIT=36,4`) | 34.4 Token/s | 108 Token/s (8K) | v1.2.39 | @tannerln7 (#2254) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201, PCIe 3.0 x16 je Karte), Xeon E5-2690 v4, 126 GB RAM | Maya-XS, 256K Kontext | 34.0 Token/s | 444 Token/s | v1.1.55 | @imaginitivename (#890) |
| **2x RTX 3090 24 GB** (PCIe 4.0 x8, 270 W), Core Ultra 7 265K, 192 GB DDR5 | Maya-S, 1M Kontext, optimiert | 33.3 Token/s | 467 Token/s | v1.1.35 | @Jellepepe (#614) |
| **2x RX 7900 XTX 24 GB** (Tensorparallelität 2, PCIe 4.0 x4 je Karte) + **Radeon 8060S** als Hilfskarte (Ryzen AI Max+ 395, 128 GB), Modell auf interner NVMe | LibertAIDAI EXL3 2.9 bpw, 1M Kontext, DSpark | 32.6 Token/s | 1455 Token/s (160K, 376 bei 8K) | v1.1.56 + #867, #904, #945, #967, #968 | @pepuscz (#987) |
| **2x Tesla V100 16 GB** (PCIe 3.0 x16), 2x Xeon E5-2696 v4, 128 GB DDR3-1866 | Maya-XS (v2), 256K Kontext, DSpark | 32.0 Token/s | 420 Token/s | v1.1.51 | @c200762620-max (#815) |
| **RTX 5070 12 GB** (PCIe 4.0 x16), EPYC 7302 (4-Kanal-DDR4-2666), 126 GB RAM, Ubuntu 24.04 | Maya-XS von 1214, 128K Kontext, DSpark | 32.0 Token/s | 1094 Token/s (459 bei 2K) | v1.2.21 | @hugou74130 (#1812) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201, Tensorparallelität 2), 2x Xeon E5-2696 v3, 252 GB DDR4, Ubuntu 26.04.1, ROCm 7.14.1 | Maya-M von 1214, 256K Kontext, DSpark, `MAYA_DS4_TP_GGUF_UNEVEN=1` (optimiert) | 30.7 Token/s (27-55 warm) | 690 Token/s (210 bei 2K) | v1.2.44 | @acmebiella-spec (#2309) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201, Tensorparallelität 2), 2x Xeon E5-2696 v3, 252 GB RAM, Ubuntu 26.04.1 | LibertAIDAI EXL3 2.9 bpw (1214), 262K Kontext, DSpark | 25.7 Token/s (kalt `--bench`, ~40 warm) | 725 Token/s (8K, 232 bei 2K) | v1.2.35 + lokaler Server-Patch | @acmebiella-spec (#2036) |
| **Tesla V100 32 GB** (PCIe 3.0 x16, Leistungsgrenze 150 W), Xeon E5-2680 v4, 128 GB DDR4-2400 | Maya-XS (v2) | 24.5 Token/s | 510 Token/s nach `--calibrate` (355 vorher) | v1.1.61 | @wairentiun (#978) |
| **Radeon AI PRO R9700 32 GB** (gfx1201, in einer Proxmox-VM), Ryzen 9 7900 (20 vCPU), 126 GB RAM | Maya-XS (v2), 256K Kontext | 23.9 Token/s | 686 Token/s (255 bei 2K) | v1.1.65 | @paq85 (#1010) |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon E5-2696 v3, 128 GB DDR3L, Windows 10 | Maya-S, 64K Kontext | 23-26 Token/s (lange Antworten) | 377 Token/s | v1.1.26 | @noahark (#450) |
| **2x RTX 2080 Ti 22 GB** (umgebaut, PCIe 3.0 x16, Leistungsgrenze 250 W), 2x Xeon E5-2696 v4, 94 GB RAM | Maya-XS, 128K Kontext | 23.1 Token/s | 317 Token/s | v1.1.36 | @NorwinYu (#659) |
| **2x RTX 4090 24 GB** (PCIe 3.0 + 4.0 x16), 2x Xeon Silver 4309Y, 188 GB RAM | Maya-XS, 64K Kontext | 21.5 Token/s | 573 Token/s | v1.1.22 | @fuad00 (#393) |
| **RTX 4000 Ada 20 GB**, Xeon w7-3455, 255 GB DDR5, Windows 11 | Maya-XS, 256K Kontext | 21.1 Token/s | 518 Token/s (20K) | v1.1.29 | @pietroMastro92 (#534) |
| **2x Tesla V100 32 GB** (PCIe 3.0 x8 je Karte), Ryzen 9 5900XT, 128 GB DDR4-3200 | Maya-S, 64K Kontext | 20.8 Token/s | 344 Token/s | v1.1.34 | @pirosap (#586) |
| **2x Tesla P40 24 GB** (Pascal, TP=2), 2x Xeon E5-2680 v2, 256 GB DDR3, Linux | Maya-XS von 1214, 128K Kontext, DSpark, optimiert | 19.6-33.2 Token/s | 263-308 Token/s (24K-98K) | v1.2.19 | @ghbench (#1892) |
| **RX 7900 XTX 24 GB** (gfx1100, PCIe 4.0 x16), Core i7-14700KF, 63 GB RAM, ROCm 10.2 | Maya-XS, 64K Kontext, DSpark | 18.4 Token/s | 395 Token/s (146 bei 2K) | v1.1.46 | @Cayaf89 ([#757](https://github.com/mw00/MayaEngine/issues/757)) |
| **2x RTX 5060 Ti 16 GB** (PCIe 4.0 x8 je Karte, 180 W), Threadripper 3970X, 126 GB RAM, Ubuntu Linux | EXL3 2.25 bpw, 262K Kontext, DSpark | 18.2 Token/s | 344 Token/s (122 bei 2K) | v1.2.10 | @dWacing (#1676) |
| **4x Tesla P100 16 GB** (Pascal), Xeon E5-2660 v4, 160 GB RAM, Ubuntu | Maya-XS von 1214, 256K Kontext, DSpark | 18.0 Token/s | 108 Token/s (92 bei 2K) | v1.2.19 + #1818 | @itsskin (#1850) |
| **RTX 4060 Ti 16 GB**, Core i7-14700K, 128 GB RAM, Windows 11 | Maya-XS von 1214, 256K Kontext, spekulative Dekodierung aus | 14.4 Token/s | 88 Token/s (2.7K) | v1.2.19 | @Artur400tr (#1783) |
| **2x Quadro RTX 5000 16 GB** (PCIe 3.0 x16) + **Quadro P4000 8 GB** als Hilfskarte (PCIe 3.0 x8), Xeon W-2133, 94 GB DDR4, Ubuntu 24.04 | Maya-XS von 1214, 128K Kontext, DSpark | 13.8 Token/s | 384 Token/s (203 bei 2K) | v1.2.18 + lokale Patches | @arpleasa (#1781) |
| **RTX 3090 24 GB** (PCIe 4.0 x16), Ryzen 9 3900X, 64 GB DDR4-3000, Windows 11 | Maya-XS von 1214, 64K Kontext, `--ssd-cache auto` | 11.7 Token/s | 427 Token/s (128 bei 2K) | v1.2.22 | @capylab (#1867) |

</details>

<details><summary><b>Geschwindigkeitstests für MiniMax-M3.1-Flash</b></summary>

| Rechner | Modell | Dekodierung (Antwort schreiben) | Prefill (Eingabe lesen) | Version | Gemessen von |
| --- | --- | ---: | ---: | --- | --- |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 253 GB RAM, Windows 11 | Maya-XS, 256K Kontext, DSpark, Ablation von Ablehnungen aktiv | **78.4 Token/s** | 1186 Token/s (1332 bei 2K) | v1.1.64 | @Andrey0710 (#1005) |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 253 GB RAM, Windows 11 | Maya-S, 256K Kontext, DSpark | **48.6 Token/s** | 757 Token/s | v1.1.43 | @Andrey0710 (#738) |
| **RTX 3090 24 GB + 8x RTX 5060 Ti 16 GB** (PCIe 3.0 x8 je Karte), 183 GB RAM | EXL3 3.5 bpw, Tensorparallelität 4 + DSpark, 8K Kontext | 38.2 Token/s (Code), 32.4 (Fließtext) | - | v1.1.27 + #477 | @needmorevram (#477) |
| **1x L40S 48 GB** (vGPU), Xeon Platinum 8580 (eine VM, 32 vCPUs), 504 GB RAM | Maya-S / EXL3 3.55 bpw, 256K Kontext | 23.4 / 16.7 Token/s | 332 / 273 Token/s (158K) | v1.1.32 | @talisp (#577) |
| **2x RTX 3090 24 GB** (Leistungsgrenze 230 W), EPYC 7543 (eine VM, 32 vCPUs), 224 GB RAM | Maya-S, 200K Kontext, DSpark | 22.0 Token/s (Code), 18.4 (Fließtext) | 163 Token/s (10K) | v1.1.30 | @noonghunna (#549) |
| **AMD Gorgon Halo** (Ryzen AI Max+ PRO 495, 192 GB gemeinsamer Speicher, davon 160 GB für die GPU), Windows 11 | Maya-S, 128K Kontext, DSpark | 21.0 Token/s | 139 Token/s | v1.1.37 | @tobitege (#663) |
| **2x Tesla V100 16 GB** (PCIe 3.0 x16), 2x Xeon E5-2696 v4, 128 GB DDR3-1866 | Maya-XS, 256K Kontext, DSpark | 14.5 Token/s | 254 Token/s | v1.1.51 | @c200762620-max (#816) |

</details>

<details><summary><b>Geschwindigkeitstests für Hy4.1-Flash</b></summary>

| Rechner | Modell | Dekodierung (Antwort schreiben) | Prefill (Eingabe lesen) | Version | Gemessen von |
| --- | --- | ---: | ---: | --- | --- |
| **4x RTX 4090 24 GB** (PCIe 4.0 x16, BAR1 P2P, 255 W je Karte, `--tp 4`), 2x Xeon Platinum 8380, 251 GB RAM, Linux | Maya-L, 64K Kontext, Q8-Streaming-KV, offizielles Q6_K DFly2.1 (CLI/API-Benchmark) | **296.1-300.7 Token/s** (DFly2.1, Spitze 453.9, 145.1-157.6 ohne Spekulation, 365.6 bei 4 parallel) | **5,214 Token/s** (8K, 4,128 bei 32K, 2,118 bei 227K) | v1.2.43 + #2250-#2252, #2267, #2288, #2296, #2306 + lokale Patches | @oscarlius (#2318) |

</details>

<details><summary><b>Geschwindigkeitstests für Hy4-Flash</b></summary>

| Rechner | Modell | Dekodierung (Antwort schreiben) | Prefill (Eingabe lesen) | Version | Gemessen von |
| --- | --- | ---: | ---: | --- | --- |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16 je Karte), 2x Xeon Gold 6138, 183 GB RAM | Maya-XS / Maya-S, 32K Kontext, spekulative MTP-Dekodierung | **88.7 / 84.2 Token/s** | 1607 / 1566 Token/s | v1.1.68 | Projektleitung |
| **RTX 3090 24 GB** (PCIe 4.0 x16) + **RTX 3080 20 GB** (PCIe 4.0 x4), Ryzen 9 9900X, 128 GB DDR5, Linux | Maya-S, 32K Kontext, spekulative MTP-Dekodierung | 73.6 Token/s | 590 Token/s (473 bei 2K) | v1.1.84 | @gappoi001-droid (#1356) |
| **4x RTX 4090 24 GB** (PCIe 4.0 x16, 275 W je Karte, `--tp 4`), 2x Xeon Platinum 8380, 251 GB RAM, Linux | Maya-L, 64K Kontext, spekulative Dekodierung aus (API-Benchmark) | **72.9 Token/s** (98.2 warm, mehrere Runden) | **4,119 Token/s** (8K, 3,406 bei 32K) | v1.1.84 + #1348-#1373, #1727 | @oscarlius |
| **3x RX 7900 XTX 24 GB** (PCIe 3.0 x8/x16/x8), i9-10980XE, 188 GB DDR4, Linux | Maya-S, 32K Kontext, Tensorparallelität über 3 GPUs | 43.9-48.2 Token/s | 1053 Token/s | v1.1.68 | @Antero128 (#1055) |
| **RTX 5090 32 GB** (PCIe 5.0 x16) + **RTX 4090 24 GB** (PCIe 4.0 x4 riser), Core i7-13700K, 153 GB RAM, Linux | Maya-L, 1M Kontext, spekulative MTP-Dekodierung | 24.2 Token/s | 376 Token/s (212 bei 2K) | v1.1.71 | @CDC6600 (#1110) |
| **RTX 4090 24 GB** (PCIe 4.0 x16), Ryzen 5 5600X, 128 GB RAM, Linux | Maya-L, 32K Kontext | 23 Token/s | 420 Token/s | v1.1.71 | @lodos2005 (#1101) |
| **Tesla V100 32 GB** (PCIe 3.0 x16), Ryzen 9 7950X, 62 GB DDR5, Linux | Maya-S, 32K Kontext, DFly2 spekulative Dekodierung | 57.7 Token/s | 582 Token/s (402 bei 2K) | v1.1.85 | @merbanan (#1297) |

</details>

<details><summary><b>Geschwindigkeitstests für Qwen-3.8-Flash-Next (CYBER-FROST)</b></summary>

| Rechner | Modell | Dekodierung (Antwort schreiben) | Prefill (Eingabe lesen) | Version | Gemessen von |
| --- | --- | ---: | ---: | --- | --- |
| **Radeon AI PRO R9700 32 GB** (gfx1201, in einer KVM-VM), Ryzen 9 7900 (20 vCPU), 128 GB RAM | Q5_K_M, 256K Kontext | 31.7 Token/s | 734 Token/s (526 bei 2K) | v1.1.70 | @paq85 (#1093) |

</details>

<details><summary><b>Geschwindigkeitstests für Inkling 2 Mini</b></summary>

| Rechner | Modell | Dekodierung (Antwort schreiben) | Prefill (Eingabe lesen) | Version | Gemessen von |
| --- | --- | ---: | ---: | --- | --- |
| **RTX 4090 24 GB**, Ryzen 9 7950X, 30 GB RAM | unsloth UD-Q4_K_XL, 256K Kontext, FP8 KV | 251.8 Token/s | 4695 Token/s | v1.1.87 | @atakann (#1430) |
| **RX 7900 XTX 24 GB** (gfx1100), Ryzen 7 7800X3D, 32 GB RAM | unsloth UD-Q4_K_XL, 128K Kontext | 109.1 Token/s | 2267 Token/s | v1.1.74 | @lazm0 (#1116) |
| **RTX 5060 Ti 16 GB** (PCIe 5.0 x8), Core i7-12700, 128 GB RAM, Windows 11 | Maya-L, 32K Kontext, FP8 KV, ohne spekulative Dekodierung | 40.1 Token/s | 1680 Token/s (1649 bei 2K) | v1.1.85 | @Thymos2027 (#1170) |
| **Intel Arc B580 12 GB**, Core i5-12600T, 64 GB RAM, Windows 11 | Maya-L, 32K Kontext, FP8 KV, oneMKL installiert | 34.2 Token/s | 1043 Token/s (1119 bei 2K) | v1.1.90 | Projektleitung |
| **Intel Arc A770 16 GB**, Ryzen 7 5800X3D, 32 GB RAM, Arch Linux | Maya-L, 64K Kontext, FP8 KV, ohne spekulative Dekodierung, zwei manuelle Treibereinstellungen | 17.8 Token/s | 389 Token/s (441 bei 2K) | v1.1.90 | @danexpo (#1481) |

</details>

<details><summary><b>Geschwindigkeitstests für Ling-3.2-air</b></summary>

| Rechner | Modell | Dekodierung (Antwort schreiben) | Prefill (Eingabe lesen) | Version | Gemessen von |
| --- | --- | ---: | ---: | --- | --- |
| **Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-S, spekulative MTP-Dekodierung, FP16-Cache | 107.8 Token/s | 1823 Token/s (1875 bei 2K) | v1.1.82 | Projektleitung |
| **3x Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-S, spekulative MTP-Dekodierung, FP16-Cache | 124.7 Token/s | 3561 Token/s (1908 bei 2K) | v1.1.82 | Projektleitung |
| **2x Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-M, spekulative MTP-Dekodierung, FP16-Cache | 125.5 Token/s | 2834 Token/s (1888 bei 2K) | v1.1.82 | Projektleitung |
| **3x Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-M, spekulative MTP-Dekodierung, FP16-Cache | 124.1 Token/s | 3498 Token/s (1893 bei 2K) | v1.1.82 | Projektleitung |
| **3x Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-L, spekulative MTP-Dekodierung, FP16-Cache | 127.8 Token/s | 3383 Token/s (1810 bei 2K) | v1.1.82 | Projektleitung |

Auf einer einzelnen Karte laufen einige Experten von Maya-S aus dem RAM.

</details>

<details><summary><b>Geschwindigkeitstests für Qwen4-35B-A3B</b></summary>

| Rechner | Modell | Dekodierung (Antwort schreiben) | Prefill (Eingabe lesen) | Version | Gemessen von |
| --- | --- | ---: | ---: | --- | --- |
| **1x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, 32K Kontext, 8-Bit-KV, spekulative Dekodierung aus | **94.6 Token/s** (+4.8% ggü. v1.2.5) | 1,655 Token/s (+11.3%, 1,926 bei 2K, +13.6%) | v1.2.6 | Projektleitung |
| **1x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, 32K Kontext, 8-Bit-KV, spekulative MTP-Dekodierung (`--mtp`) | **124.1 Token/s** (+22.0% ggü. v1.2.5) | 1,586 Token/s (+12.4%, 1,860 bei 2K, +14.7%) | v1.2.6 | Projektleitung |
| **2x Tesla V100 32 GB** (PCIe 3.0 x16, Schichtaufteilung `auto`), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, 32K Kontext, 8-Bit-KV, spekulative Dekodierung aus | **94.0 Token/s** (+4.1% ggü. v1.2.5 1x) | 2,138 Token/s (+43.7%, 2,073 bei 2K, +22.2%) | v1.2.6 | Projektleitung |
| **2x Tesla V100 32 GB** (PCIe 3.0 x16, Schichtaufteilung `auto`), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, 32K Kontext, 8-Bit-KV, spekulative MTP-Dekodierung (`--mtp`) | **124.1 Token/s** (+22.0% ggü. v1.2.5 1x) | 2,054 Token/s (+45.6%, 1,979 bei 2K, +22.0%) | v1.2.6 | Projektleitung |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16, Schichtaufteilung `auto`), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, 32K Kontext, 8-Bit-KV, spekulative Dekodierung aus | **92.7 Token/s** (+2.7% ggü. v1.2.5 1x) | **2,633 Token/s** (+76.9%, 2,324 bei 2K, +37.0%) | v1.2.6 | Projektleitung |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16, Schichtaufteilung `auto`), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, 32K Kontext, 8-Bit-KV, spekulative MTP-Dekodierung (`--mtp`) | **123.7 Token/s** (+21.6% ggü. v1.2.5 1x) | 2,569 Token/s (+82.1%, 2,256 bei 2K, +39.1%) | v1.2.6 | Projektleitung |
| **AMD Gorgon Halo** (Ryzen AI Max+ PRO 495, 192 GB gemeinsamer Speicher, 160 GB für die GPU), Linux | unsloth UD-IQ1_S, 32K Kontext, 8-Bit-KV, spekulative Dekodierung aus | 70.7 Token/s (+25.0% ggü. v1.2.5) | **1,777 Token/s** (+92.7%, 1,907 bei 2K, +79.3%) | v1.2.6 | Projektleitung |
| **AMD Gorgon Halo** (Ryzen AI Max+ PRO 495, 192 GB gemeinsamer Speicher, 160 GB für die GPU), Linux | unsloth UD-IQ1_S, 32K Kontext, 8-Bit-KV, spekulative MTP-Dekodierung (`--mtp`) | **106.0 Token/s** (+38.8% ggü. v1.2.5) | 1,677 Token/s (+89.8%, 1,809 bei 2K, +76.7%) | v1.2.6 | Projektleitung |
| **Intel Arc B580 12 GB**, Core i5-12600T, 64 GB RAM, Windows 11 | unsloth UD-IQ1_S, 32K Kontext, 8-Bit-KV, spekulative Dekodierung aus (Standard) | **74.2 Token/s** (+38.2% ggü. v1.2.5) | **1,123 Token/s** (+118.2%, 1,243 bei 2K, +78.0%) | v1.2.6 | Projektleitung |
| **1x RX 7900 XTX 24 GB** (gfx1100, ROCm 10.1), Ryzen 7 5700X, 31 GB RAM, CachyOS Linux | FITQ 4.0 bpw, 262K Kontext, 8-Bit-KV, MTP + Nachschlagen | **139.0 Token/s** | **5,519 Token/s** (3,365 bei 2K) | v1.2.14 | @brocasm (#1697) |
| **2x Quadro RTX 5000 16 GB** (Turing, PCIe 3.0 x16 je Karte), Xeon W-2133, 94 GB RAM, Linux | FITQ 4.0 bpw, 128K Kontext, 8-Bit-KV, MTP + Nachschlagen | **101.3 Token/s** | 2,158 Token/s (1,952 bei 2K) | v1.2.11 + lokale Patches | @arpleasa (#1670) |
| **2x Intel Arc PRO B70 32 GB** (64 GB VRAM), EPYC 7443P, 448 GB DDR, Ubuntu 26.04.1 LTS | FITQ 4.0 bpw, 512K Kontext | **100.9 Token/s** | 2,258 Token/s (2,304 bei 2K) | v1.2.12 | @vikcious (#1680) |
| **1x A100 80 GB**, Intel Xeon (Sapphire Rapids), 256 GiB RAM, RHEL 10 | FITQ 4.0 bpw, 512K Kontext | **302.0 Token/s** | 7,694 Token/s (8,562 bei 2K) | v1.2.15 | @rorait (#1714) |
| **3x Tesla P100 16 GB**, 2x Xeon Gold 6240, 256 GB RAM, Ubuntu 24 | FITQ 4.0 bpw, MTP, 128K Kontext, 8-Bit-KV | 56.3 Token/s | 219 Token/s (118 bei 2K) | v1.2.22 | @uris-code1 (#1826) |
| **Quadro P5200 16 GB** (Pascal, Laptop: HP ZBook 17 G5, PCIe 3.0 x16), Core i7-8850H, 64 GB DDR4-2667, Windows 11 | FITQ 4.0 bpw, 64K Kontext, 8-Bit-KV, Greedy-Sampling, Denken aus | 31.2 Token/s | 511 Token/s (585 bei 2K) | v1.2.12 + #1685 | @Haukr777 (#1686) |
| **1x Quadro P4000 8 GB** (Pascal, PCIe 3.0 x8), Xeon W-2133, 94 GB RAM, Linux | FITQ 4.0 bpw, 128K Kontext, 8-Bit-KV, MTP + Nachschlagen | 29.6 Token/s | 340 Token/s (387 bei 2K) | v1.2.11 + lokale Patches | @arpleasa (#1670) |

Die MTP-Zeilen vergleichen v1.2.6 mit dem aktualisierten Q8_0-Entwurfsmodell für `--mtp` (Fenster 4) mit dem integrierten MTP-Entwurfsmodell von v1.2.5 (Fenster 8). Auf Intel Arc mit 12 GB ist spekulative Dekodierung standardmäßig aus.

</details>

<details><summary><b>Geschwindigkeitstests für Mistral 5 Nano</b></summary>

| Rechner | Modell | Dekodierung (Antwort schreiben) | Prefill (Eingabe lesen) | Version | Gemessen von |
| --- | --- | ---: | ---: | --- | --- |
| **6x Tesla V100-SXM2 16 GB** (IBM AC922: 2x POWER9, TP=6, ppc64le), 213 GiB RAM, AlmaLinux 8.10 | unsloth UD-Q4_K_XL + MTP Q8_0, 262K Kontext (HTTP chat / Roh-IDs) | **151.5-176.1 Token/s** (HTTP chat, 120.8-126.9 Roh-IDs) | ~1,800 Token/s (7.9K) | v1.2.32 | @penink-WH (#1929) |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16, TP=3), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-M, MTP | **149.3 Token/s** (106.7 ohne Spekulation) | 1,390 Token/s (1,521 bei 2K) | v1.2.28 | Projektleitung |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16, TP=3), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-S, MTP | **148.0 Token/s** (109.4 ohne Spekulation) | 1,397 Token/s (1,505 bei 2K) | v1.2.28 | Projektleitung |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16, TP=3), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-L, MTP | **140.3 Token/s** (108.2 ohne Spekulation) | 1,347 Token/s (1,329 bei 2K) | v1.2.24 | Projektleitung |
| **3x Quadro RTX 6000 24 GB** (TP=3), Core i7-9700K, 128 GB DDR4, Ubuntu 26 | Maya-M, 1M Kontext, 8-Bit-KV, angepasste Chatvorlage | **121.8 Token/s** | 3,008 Token/s (3,049 bei 2K) | v1.2.30 | @harment (#1890) |
| **AMD Gorgon Halo + RX 7900 XTX 24 GB** (192 GB gemeinsamer Speicher + USB4 eGPU), Linux | Maya-M, MTP | **114.9 Token/s** (79.3 ohne Spekulation) | 3,025 Token/s (3,592 bei 2K) | v1.2.28 | Projektleitung |
| **AMD Gorgon Halo + RX 7900 XTX 24 GB** (192 GB gemeinsamer Speicher + USB4 eGPU), Linux | Maya-S, MTP | **106.9 Token/s** (78.3 ohne Spekulation) | 2,976 Token/s (3,511 bei 2K) | v1.2.28 | Projektleitung |
| **2x Quadro GV100 32 GB** (PCIe 3.0 x16, TP=2), 2x Xeon Gold 6130, 376 GB RAM, Linux | Maya-L, MTP, 64K Kontext | **105.2 Token/s** | 661 Token/s (608 bei 2K) | v1.2.24 | @josejavierlizano-wq (#1844) |
| **AMD Gorgon Halo + RX 7900 XTX 24 GB** (192 GB gemeinsamer Speicher + USB4 eGPU), Linux | Maya-L, MTP | **101.2 Token/s** (79.5 ohne Spekulation) | **3,233 Token/s** (3,672 bei 2K) | v1.2.24 | Projektleitung |
| **3x Quadro RTX 6000 24 GB** (TP=3), Core i7-9700K, 128 GB DDR4, Ubuntu 26 | Maya-L, 256K Kontext, f16 KV, angepasste Chatvorlage | **100.5 Token/s** | 2,773 Token/s (2,797 bei 2K) | v1.2.30 | @harment (#1890) |
| **RX 7900 XTX 24 GB** (gfx1100, USB4 eGPU), Ryzen AI Max+ PRO 495, 192 GB RAM, Linux | Maya-M, MTP | **96.7 Token/s** (57.5 ohne Spekulation) | 2,133 Token/s (2,266 bei 2K) | v1.2.28 | Projektleitung |
| **2x Tesla V100 32 GB** (PCIe 3.0 x16, PP=2), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-S, MTP | **93.8 Token/s** (71.2 ohne Spekulation) | 1,308 Token/s (1,484 bei 2K) | v1.2.28 | Projektleitung |
| **2x Tesla V100 32 GB** (PCIe 3.0 x16, PP=2), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-L, MTP | **91.2 Token/s** (64.7 ohne Spekulation) | 1,398 Token/s (1,521 bei 2K) | v1.2.24 | Projektleitung |
| **2x Tesla V100 32 GB** (PCIe 3.0 x16, PP=2), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-M, MTP | **91.1 Token/s** (69.6 ohne Spekulation) | 1,318 Token/s (1,497 bei 2K) | v1.2.28 | Projektleitung |
| **RX 7900 XTX 24 GB** (gfx1100, USB4 eGPU), Ryzen AI Max+ PRO 495, 192 GB RAM, Linux | Maya-S, MTP | **89.4 Token/s** (57.5 ohne Spekulation) | 2,186 Token/s (2,389 bei 2K) | v1.2.28 | Projektleitung |
| **RX 7900 XTX 24 GB** (gfx1100, USB4 eGPU), Ryzen AI Max+ PRO 495, 192 GB RAM, Linux | Maya-L, MTP | **84.1 Token/s** (57.2 ohne Spekulation) | 1,816 Token/s (1,899 bei 2K) | v1.2.24 | Projektleitung |
| **3x Tesla P100 16 GB** (Pascal), 2x Xeon Gold 6240, 256 GB RAM, Ubuntu 24 | Maya-S, 32K Kontext, KV auto, spekulative Dekodierung auto | 80.4 Token/s | 297 Token/s (352 bei 2K) | v1.2.35 | @uris-code1 (#2107) |
| **1x RX 7900 XTX 24 GB** (gfx1100, PCIe 4.0 x16), Ryzen 9 5950X, 64 GB RAM, Ubuntu 26.04.1 | Maya-M, 256K Kontext, KV auto, spekulative Dekodierung auto, gespeichertes Expertenprofil | 75.0 Token/s (71 ohne Spekulation) | 1,528 Token/s (1,459 bei 2K) | v1.2.35 | @nicohofdtz (#2123) |
| **2x Tesla V100-SXM2 32 GB** (PCIe 3.0 x16, Schichtaufteilung, `MAYA_NC_PIPE_P2P=0`), Core i9-7940X, 125 GB RAM, Ubuntu 24.04 | Maya-L, MTP, 256K Kontext, 8-Bit-KV | 74.5 Token/s | 1,010 Token/s (1,513 bei 2K) | v1.2.27 | @dailygeek (#1852) |
| **2x Quadro GV100 32 GB** (PCIe 3.0 x16, Schichtaufteilung), 2x Xeon Gold 6130, 376 GB RAM, Linux | Maya-L, MTP, 256K Kontext | 71.1 Token/s | 1,220 Token/s (1,529 bei 2K) | v1.2.24 | @josejavierlizano-wq (#1844) |
| **3x Quadro RTX 6000 24 GB** (Schichtaufteilung), Core i7-9700K, 128 GB DDR4, Ubuntu 26 | Maya-M, 1M Kontext, KV auto, angepasste Chatvorlage | 70.5 Token/s | 1,841 Token/s (1,692 bei 2K) | v1.2.30 | @harment (#1890) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201, Schichtaufteilung), Ryzen 5 3600, 64 GB RAM, NixOS (Ubuntu 24.04 container) | Maya-L, MTP, 256K Kontext | 70.5 Token/s | 2,267 Token/s (2,723 bei 2K) | v1.2.32 | @gegnep (#1838) |
| **1x RX 9070 16 GB** (gfx1201, PCIe 5.0 x16, ROCm 10.2), Ryzen 7 9800X3D, 58 GB DDR5-6000, CachyOS Linux | Maya-M, MTP, 180K Kontext, 8-Bit-KV | 67.7 Token/s | 642 Token/s (865 bei 2K) | v1.2.32 | @KB-hmm (#1918) |
| **1x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-S, MTP | 66.8 Token/s (52.0 ohne Spekulation) | 1,037 Token/s (1,180 bei 2K) | v1.2.28 | Projektleitung |
| **2x RTX 3090 24 GB** (PCIe 4.0 x8 je Karte, Schichtaufteilung), Ryzen 7 5800X3D, 128 GB DDR4-3200, Ubuntu 26.04.1 | Maya-L, MTP, 256K Kontext, f16 KV | 64.6 Token/s | 1,456 Token/s (1,781 bei 2K) | v1.2.29 | @drrck82 (#1861) |
| **1x RX 7900 XTX 24 GB** (gfx1100, PCIe 4.0 x16, ROCm 10.2), Xeon E5-2686 v4, 128 GB DDR3-1866, CachyOS Linux | Maya-L, MTP, 256K Kontext | 61.6 Token/s | 496 Token/s (649 bei 2K) | v1.2.32 | @phuai007 (#1937) |
| **1x RTX 3090 24 GB** (PCIe 3.0 x16), EPYC 7302P (12 vCPUs in einer VM), 64 GB RAM, Proxmox-VM | Maya-L, MTP + Nachschlagen, 128K Kontext, F16 KV | 61.4 Token/s | 1,746 Token/s (992 bei 2K) | v1.2.35 | @Tradov (#2111) |
| **1x RX 7900 XTX 24 GB** (gfx1100, ROCm 7.2), Ryzen 7 5800X3D, 64 GB DDR4-3000, Windows 11 | Maya-S / Maya-M (MTP) / Maya-L (ohne Spekulation), 64K Kontext | 59.0 / 41.4 / 25.1 Token/s | 829 / 896 / 984 Token/s (797 / 878 / 896 bei 2K) | v1.2.29 + #1864, #1865 | @ppkrol (#1866) |
| **3x Quadro RTX 6000 24 GB** (Schichtaufteilung), Core i7-9700K, 128 GB DDR4, Ubuntu 26 | Maya-L, 1M Kontext, 8-Bit-KV, angepasste Chatvorlage | 58.7 Token/s | 1,699 Token/s (1,712 bei 2K) | v1.2.30 | @harment (#1890) |
| **1x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-M, MTP | 57.4 Token/s (46.3 ohne Spekulation) | 784 Token/s (825 bei 2K) | v1.2.28 | Projektleitung |
| **AMD Gorgon Halo** (Ryzen AI Max+ PRO 495, 192 GB gemeinsamer Speicher), Linux | Maya-M, MTP | 46.2 Token/s (30.7 ohne Spekulation) | 1,288 Token/s (1,383 bei 2K) | v1.2.28 | Projektleitung |
| **AMD Gorgon Halo** (Ryzen AI Max+ PRO 495, 192 GB gemeinsamer Speicher), Linux | Maya-S, MTP | 45.7 Token/s (30.6 ohne Spekulation) | 1,259 Token/s (1,344 bei 2K) | v1.2.28 | Projektleitung |
| **1x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon Gold 6138, 183 GB RAM, Linux | Maya-L | 41.4 Token/s (ohne Spekulation) | 898 Token/s (978 bei 2K) | v1.2.24 | Projektleitung |
| **RTX 3090 24 GB + RTX 4070 12 GB** (PCIe 4.0 x8 je Karte), Ryzen 9 5900X, 128 GB RAM, Windows 11 | Maya-L, MTP, 64K Kontext | 32.5 Token/s | 643 Token/s (625 bei 2K) | v1.2.29 | @gafferino-maker (#1882) |
| **Intel Arc B580 12 GB**, Core i5-12600T, 64 GB RAM, Windows 11 | Maya-L, MTP | 31.6 Token/s (28.6 ohne Spekulation) | 309 Token/s (310 bei 2K) | v1.2.24 | Projektleitung |
| **Intel Arc B580 12 GB**, Core i5-12600T, 64 GB RAM, WSL2 (56 GB Speicher, ext4) | Maya-L, MTP | 31.3 Token/s (28.1 ohne Spekulation) | 392 Token/s (2K) | v1.2.27 | Projektleitung |
| **AMD Gorgon Halo** (Ryzen AI Max+ PRO 495, 192 GB gemeinsamer Speicher), Linux | Maya-L, MTP | 30.9 Token/s (22.4 ohne Spekulation) | 1,400 Token/s (1,449 bei 2K) | v1.2.24 | Projektleitung |
| **Intel Arc B580 12 GB**, Core i5-12600T, 64 GB RAM, WSL2 (56 GB Speicher) | Maya-M, MTP | 27.3 Token/s (22.9 ohne Spekulation) | 311 Token/s (365 bei 2K) | v1.2.28 | Projektleitung |

Das integrierte MTP ist standardmäßig aktiv. Einfache Werte gelten ohne spekulative Dekodierung. Bei einer einzelnen GPU (RX 7900 XTX, 1x V100 oder Intel Arc) laufen Experten außerhalb des VRAM aus dem RAM.

</details>

Ein Token entspricht ungefähr ¾ eines Wortes. Das Tempo bleibt auch bei längeren Gesprächen stabil. Direkt nach dem Start dauern die ersten Antworten am längsten, während sich die Caches mit den genutzten Daten füllen.

## <a name="using-it"></a>Bedienung

- **Im Browser.** Chats bleiben im Browser. Du kannst suchen, anheften, Ordner nutzen, Anweisungen und Denkstufe pro Chat wählen, bearbeiten, neu generieren und HTML in der Vorschau ansehen. Der **Monitor** zeigt Modell und Hardware live, einschließlich der Speicherbelegung jeder GPU. Unter **Einstellungen** änderst du Kontext und Port. **Modelle** zeigt eingerichtete Modelle, wechselt sie durch einen Neustart von Maya und speichert pro Engine Kontext, GPUs, spekulative Dekodierung, Bilder und Speicher in `maya-<model>.json`.
- **Modellseite.** Der Katalog zeigt alle Maya-Modelle mit Größe. Du kannst Modelle mit Fortschrittsanzeige herunterladen, laden, das aktive Modell entladen oder ein Modell löschen. Dafür brauchst du keine Befehlszeile.
- **Ersparnis.** Die Seitenleiste summiert, was die API des Modells (DeepSeek, Z.ai, Mistral AI, Alibaba Cloud, Thinking Machines oder Tencent; MiniMax in `v1.2.48`) für dieselben Token berechnet hätte. Wiederverwendete Promptteile zählen zum Cachepreis, bei DeepSeek gelten zu Spitzenzeiten die höheren Tarife. Maya speichert die Werte je Modell in `token-savings.json`. Preise änderst du unter **Einstellungen › Ersparnis**.
- **Apps und Programmieragenten.** Die OpenAI-kompatible API ist unter `http://127.0.0.1:8080/v1` erreichbar, die von Anthropic unter `http://127.0.0.1:8080/v1/messages` (für Claude Code `ANTHROPIC_BASE_URL=http://127.0.0.1:8080`). Werkzeugaufrufe werden während der Erzeugung gestreamt. Auf Wunsch zeigt `"return_progress": true` auch den Lesefortschritt bei langen Prompts. Webseiten anderer Adressen dürfen nach Freigabe ihres Ursprungs zugreifen (`"cors_origins"`, [docs/SETUP.md](docs/SETUP.md#web-pages-on-another-address)).
- **Responses API.** `/v1/responses` unterstützt Text- und Bildgespräche, Streaming, Funktionsaufrufe, am Schema geprüfte Ausgaben, Hintergrundaufgaben mit Abbruch und Wiedergabe sowie optional einen gemeinsamen Verlauf im Speicher (`store:true`, `previous_response_id`). Standardmäßig werden Antworten nicht gespeichert. Optionen und Grenzen stehen in [docs/RESPONSES.md](docs/RESPONSES.md).
- **Modell-API.** Über `/api/tags`, `/api/ps`, `/api/show`, `/api/chat`, `/api/generate`, `/api/pull` und `/api/delete` kannst du aus Apps und Skripten Modelle auflisten, laden, herunterladen und löschen. Bei einer Anfrage für ein ungeladenes Modell wechselt Maya zu diesem. `keep_alive` entlädt es bei Inaktivität. Auch `/models/load`, `/models/unload` und `/models/sse` sind standardmäßig aktiv. `"model_management": false` schaltet sie aus.
- **Denken.** Wähle Off, Low, High (Standard) oder Max in den Einstellungen oder je Anfrage. Das **Denkbudget** begrenzt die Anzahl der Token, die das Modell vor der Antwort zum Denken verwenden darf.
- **Schleifenschutz.** Standardmäßig aktiv. Wiederholt ein Agent denselben Werkzeugaufruf mit demselben Ergebnis, wird er auf einen anderen Weg gelenkt.
- **Bilder.** Hänge ein Bild im Chat an oder sende Bildteile über eine der beiden APIs. Alle Modelle lesen Bilder außer dem reinen Textmodell GLM-5.3 und Hy4-Flash auf 8-GB-Karten (Einrichtung je Modell in [docs/MODELS.md](docs/MODELS.md)). Bei passenden Modellen geht auch Video.
- **Dateien.** Du kannst beliebige Dateien anhängen. Text und Code bleiben unverändert. Bei **PDFs** wird der Text übernommen, bei Scans werden die ersten Seiten als Bilder gesendet. Aus Word, Excel, PowerPoint, OpenDocument, EPUB und RTF wird Text gelesen. Kann Maya eine Datei nicht lesen, nennt es den Grund. Das funktioniert auch mit direkt eingebetteten `file`- oder `input_file`-Teilen von OpenAI und `document`-Blöcken von Anthropic. Optional verbessert poppler (`sudo apt install poppler-utils`) die PDF-Verarbeitung.
- **MCP-Tools.** Trage die MCP-Server in der lokalen Konfiguration ein (`"mcp_servers"` oder der `mcpServers`-Block aus Claude Desktop). Das Modell im Webchat kann deren Tools aufrufen. Bei eingerichteten Servern schaltest du die Nutzung unter **Einstellungen › MCP-Tools** ein oder aus. Siehe [MCP-Client](maya_app/serve/mcp.py).
- **Docker.** Es gibt kein offizielles Image. [docs/DOCKER.md](docs/DOCKER.md) erklärt, wie du aus einem Release eines baust.
- **Von einem anderen Gerät.** Verwende `./maya.sh serve --host 0.0.0.0 --port 8080 --api-key <secret>` (in `v1.2.48` / `--engine legacy`: `./maya.sh --setup --host 0.0.0.0 --api-key <secret>`). Setze immer einen Schlüssel.
- **Abstimmung.** Alle Engine-Einstellungen stehen in [docs/SETTINGS.md](docs/SETTINGS.md) (die frühere Hardware-Kalibrierung `./maya.sh --calibrate` gilt für `v1.2.48` / `--engine legacy`).
- <a name="deepseek-engram-prompt-read-ahead"></a><a name="deepseek-conversations-kept"></a><a name="deepseek-loading-the-experts"></a>**Modelloptionen.** [docs/MODELS.md](docs/MODELS.md) erklärt gleichzeitige Anfragen (`--parallel`), lange Kontexte und DFlash2 bei GLM-5.3-Flash, gespeicherte Gespräche, Expertenladen und Engram-Vorauslesen bei DeepSeek (sowie die Denkstufen von MiniMax in `v1.2.48`).

## <a name="cli-flags--settings-reference"></a>CLI-Optionen und Einstellungen

Wichtige `v2.0.0`-Befehle für `./maya.sh` (unter Windows `START-MAYA.bat`; `./setup.sh` entspricht `./maya.sh setup`):

| Befehl / Option (`v2.0.0`) | Funktion |
| --- | --- |
| `./setup.sh --from "$BUNDLE" --model <family> --quant <quant> --model-dir <dir>` | Offline-Neuinstallation aus einem signierten `v2.0.0`-Release-Paket (`.zip`) und Verknüpfung eines lokalen Modellordners (`glm53`, `ds4`, `hy4`, `ik2`, `qwen4moe`, `nemochonk`). |
| `./setup.sh --index <url> --model <family> --quant <quant> --model-dir <dir>` | Online-Neuinstallation über eine geprüfte signierte Index-URL (oder `./setup.sh` ohne Argumente für den Assistenten; nach erfolgter Installation verknüpft `--model-dir` weitere Ordner ohne `--index`). |
| `./maya.sh launch` | Konfigurierte `v2.0.0`-Engine starten und Web-UI unter `http://127.0.0.1:8080` öffnen. |
| `./maya.sh serve --model <family> --model-path <path> --host 0.0.0.0 --port <N> --api-key <secret>` | HTTP/1.1-API und Web-UI direkt starten (optional mit `--mcp-config <path>`). |
| `./maya.sh update --index <url\|file>` / `--rollback` | Signiertes `v2.0.0`-CLI-Update einspielen oder atomar zur vorherigen Version zurückkehren. |
| `./maya.sh --probe` / `--plan` | Hardware, Binärdatei und 6-Modell-Katalog prüfen (`--probe`) oder Startplan anzeigen (`--plan`). |

Nur für `v1.2.48` (`--engine legacy` oder `MAYA_APP=0`):

| Option (`v1.2.48` / `--engine legacy`) | Funktion |
| --- | --- |
| `--setup --model <legacy-id>` | Kombinierte `v1.2.48`-Einrichtungs-ID (z. B. `glm-maya-s24`, `deepseek-1214-maya-xs`, `nemochonk-maya-l`). |
| `--context <N>` / `--gpu <id>` / `--gpus <0,1,...>` | Kontextlänge sowie GPU-Auswahl oder Schichtaufteilung auf bis zu 16 GPUs. |
| `--parallel <1-8>` | Bis zu N Anfragen gleichzeitig beantworten (GLM-5.3-Flash, DeepSeek, Inkling 2 Mini, Qwen4, Mistral 5 Nano). |
| `--kv <auto\|f16\|q8>` / `--vram-reserve-mib <N>` | Präzision des KV-Caches und freier VRAM pro GPU (etwa `2048` unter Windows). |
| `--drafting <measure\|on\|off\|mtp\|dfly2>` / `--env KEY=VALUE` | Spekulative Dekodierung steuern und Engine-Umgebungsvariablen speichern. |
| `--calibrate` / `--bench` / `--report` / `--import-model FOLDER` | Frühere `v1.2.48`-Kalibrierung, Standardbenchmark, Fehlerbericht und Ordnerimport. |

- **CLI-Optionen und Unterstützung je Engine.** [docs/FLAGS.md](docs/FLAGS.md) enthält sämtliche Optionen für Starter, Server und Engines sowie wichtige Umgebungsvariablen.
- **Alle Umgebungsvariablen und Konfigurationsdetails** stehen in [docs/SETTINGS.md](docs/SETTINGS.md).

## <a name="what-you-need"></a>Voraussetzungen

| | |
| --- | --- |
| **GPU** | NVIDIA mit Compute Capability ab 7.0 (V100, RTX 20 und neuer). Eine bis 16 GPUs teilen sich das Modell. Mehr VRAM erhöht das Tempo. Pascal (Tesla P40 / P100, GTX 10) ist experimentell und noch ungeprüft. **AMD** unterstützt RX 7900 XT / XTX, Radeon AI PRO R9700 / RX 9070 und Halo-APUs einschließlich Gorgon Halo (192 GB gemeinsamer Speicher). RX 9060 XT, RX 6700 XT, RX 6800 / 6900 und Radeon PRO V620 / W6800 sind noch ungeprüft. Auch GLM-5.3-Flash, DeepSeek-V4.1-Flash-1017 und Qwen4-35B-A3B lesen dort Bilder. Siehe [docs/AMD_MAYA.md](docs/AMD_MAYA.md). |
| **RAM** | 32 GB reichen zum Betrieb. Mehr RAM hält mehr Experten schnell verfügbar und erhöht das Tempo. |
| **Datenträger** | **Schnelle NVMe-SSD** mit Platz für das Modell (ca. 75 GB für GLM-5.3-Flash · Maya-XS, 100 GB für Maya-S, 160 GB für Maya-L, 283 GB für DeepSeek V4.1 1214 · Maya-XS, 350 GB für DeepSeek V4.1 1017 · Maya-S, 470 GB für das Q8-GGUF von unsloth für 1214, 110 GB für Hy4-Flash · Maya-XS, 28-60 GB für Mistral 5 Nano, 18-36 GB für Inkling 2 Mini / Qwen4-35B-A3B) sowie optionale Bild- und Entwurfsdateien. Verwende keine mechanische Festplatte. |
| **System** | Linux (x86-64, CPU möglichst mit AVX2) oder Windows 10/11 ([docs/WINDOWS.md](docs/WINDOWS.md)), 64-Bit-Python ab 3.10 und GPU-Treiber (NVIDIA CUDA 12.x/13.x, AMD ROCm 7 oder Intel Arc). Zum Selbstkompilieren oder für `v1.2.48` (`--engine legacy`) werden zusätzlich g++ und CUDA 12.x (CUDA 13 ab RTX 20, ohne V100/Pascal) bzw. ROCm 7 / oneAPI benötigt. WSL2 nur für selbst kompilierte Intel-Arc-Versionen. |

Die Einrichtung prüft die Umgebung und installiert nichts systemweit.

## <a name="install"></a>Installation

In `v2.0.0` sind Einrichtung und Start getrennte Schritte. Der Installer prüft den signierten Versionsindex und gleicht die Hashwerte aller Archive mit dem Index ab.

**Vorkompilierte GPU-Pakete für x86-64**

- **Linux** enthält `cuda12` und `cuda13` für NVIDIA sowie `hip-rocm7` für AMD. Unter Linux und WSL2 musst du SYCL für Intel Arc selbst kompilieren.
- **Windows** enthält `cuda12` und `cuda13` für NVIDIA sowie `sycl` für Intel Arc. AMD HIP ist experimentell und muss aus dem Quellcode kompiliert werden. Uns stand kein Windows-PC mit AMD-GPU zum Testen zur Verfügung.

Du kannst die fertigen Pakete weiterhin ohne lokalen Compiler aus einem Quell-Checkout installieren. Verwende `./maya.sh setup` unter Linux oder `START-MAYA.bat setup` unter Windows.

1. **Eigenständiger Benutzer-Installer:** Lade `maya-engine-2.0.0-linux-x86_64.sh` (Linux) oder `MayaEngine-Setup-2.0.0-win-x64.exe` (Windows) von den [GitHub-Releases](https://github.com/mw00/MayaEngine/releases) herunter und führe ihn aus. Der eigenständige Installer bringt sein eigenes Benutzerpaket mit und startet den Einrichtungsassistenten direkt.
2. **Aus einem Quell-Checkout:** Lade die gewünschten Modellgewichte von Hugging Face in einen lokalen Ordner (`$MODEL_DIR`) und starte einen der Neuinstallationsbefehle:
   - Offline-Paket mit signiertem Index: `./setup.sh --from "$BUNDLE" --model <family> --quant <quant> --model-dir "$MODEL_DIR"`.
   - Signiertes Online-Setup: `./setup.sh` (interaktiver Assistent) oder `./setup.sh --index <signierte-release-index-url> --model <family> --quant <quant> --model-dir "$MODEL_DIR"`.
   Nach Abschluss der Einrichtung startest du Server und Oberfläche mit `./maya.sh launch` und öffnest `http://127.0.0.1:8080`. Strg+C beendet Maya, `./maya.sh launch` startet es wieder. (Sobald eine signierte Laufzeit installiert ist, verknüpft `./setup.sh --model <family> --quant <quant> --model-dir "$MODEL_DIR"` weitere lokale Modellordner direkt.)

- **Windows.** Verwende `START-MAYA.bat setup ...` und anschließend `START-MAYA.bat launch` (oder `MayaEngine-Setup-2.0.0-win-x64.exe`). Siehe [docs/WINDOWS.md](docs/WINDOWS.md).
- **AMD.** Siehe [docs/AMD_MAYA.md](docs/AMD_MAYA.md).
- **Mac mit Apple Silicon (nur `v1.2.48`, in `v2.0.0` eingestellt).** macOS Metal ist nicht Teil von `v2.0.0`. Für die frühere experimentelle GLM-5.3-Flash-Metal-Version wechsle auf `v1.2.48` (`git checkout v1.2.48`) und nutze `./maya.sh --backend metal` - siehe [docs/LEGACY_MODELS.md](docs/LEGACY_MODELS.md) und [docs/METAL.md](docs/METAL.md).
- **Intel Arc (Vorschau).** Unterstützt werden Inkling 2 Mini, Qwen4-35B-A3B und Mistral 5 Nano sowie experimentell GLM-5.3-Flash · Maya-XS, Hy4-Flash · Maya-XS und DeepSeek V4.1 1214 · Maya-XS / Maya-S auf einer separaten Arc-Karte (A- oder B-Serie, mindestens 8 GB VRAM) unter Windows oder Linux über WSL2. Das vorkompilierte Paket `sycl` gibt es nur für Windows (`--backend sycl` oder automatische Erkennung). Unter Linux und WSL2 musst du SYCL selbst kompilieren. Für Quellbuilds oder `v1.2.48` (`--engine legacy --backend intel`) sind Intels oneAPI-DPC++/C++-Compiler und optional oneMKL nötig. Integrierte Intel-Grafik wird nicht unterstützt. Getestet auf einer Arc B580 - siehe [docs/INTEL_ARC.md](docs/INTEL_ARC.md).
- **Updates (`v2.0.0` signierter CLI-Updater).** In `v2.0.0` laufen Updates über die Befehlszeile (die Schaltfläche **Einstellungen › Server-Updates** im Browser ist in `v2.0.0` deaktiviert / nur per CLI verfügbar):
  - Signiertes Online-Update: `./maya.sh update --index <signierte-index-url-oder-datei>` (Windows: `START-MAYA.bat update --index <url-oder-datei>`).
  - Vorherige v2-Version wiederherstellen, falls noch installiert: `./maya.sh update --rollback` (Windows: `START-MAYA.bat update --rollback`).
  - Offline-Paket mit signiertem Index: `./setup.sh --from <bundle.zip>` (Windows: `START-MAYA.bat setup --from <bundle.zip>`).
  - Die Einrichtung kann vollständige, unterstützte lokale Modelle wiederverwenden. (Nur für `v1.2.48` / `--engine legacy`: **Einstellungen › Über und Updates** oder `git pull` und `./setup.sh`.)
- **Vorhandene Modelldateien.** Übergebe in `v2.0.0` `--model-dir /pfad/zum/ordner` an `./setup.sh` oder `./maya.sh install`, um geprüfte Gewichte direkt zu verknüpfen. (Nur für `v1.2.48` / `--engine legacy`: `./maya.sh --import-model FOLDER`, optional mit `--copy`.)
- **Alle Optionen** für GPUs, Kontext, vorhandene Modellordner, Fernzugriff und mehr findest du in [docs/SETUP.md](docs/SETUP.md).

> **Der Start dauert einige Minuten.** Die Engine bindet fast den gesamten freien RAM für die Experten. Während Maya läuft, bleiben für andere Programme etwa 6 GB frei.

## <a name="something-went-wrong"></a>Was tun bei Problemen?

Führe unter `v2.0.0` **`./maya.sh --probe`** oder **`./maya.sh --bench-export maya-report.json`** aus (Windows: `START-MAYA.bat --probe` / `--bench-export maya-report.json`), um einen bereinigten Hardware- und Konfigurationsbericht zu erzeugen. Unter `v1.2.48` (`--engine legacy`) erzeugt `./maya.sh --report` (`START-MAYA.bat --report`) die Datei `maya-report.txt`. Hänge die Ausgabe an ein [GitHub-Issue](https://github.com/mw00/MayaEngine/issues) an; nichts wird automatisch verschickt. Das Engine-Protokoll steht in `maya-<model>.log` im Maya-Ordner.

- **Der Build bricht ab** (beim Selbstkompilieren oder unter `v1.2.48`; „nvcc ... cannot build for these GPUs“, „unsupported GNU version“ oder fehlendes `cuda_profiler_api.h` / `nvtx3/nvToolsExt.h`): Lösungen stehen in [docs/SETUP.md](docs/SETUP.md#if-the-build-fails).
- **Langsam bei dauernd ausgelasteter SSD.** Für die Experten fehlt freier RAM. Schließe Programme oder erweitere den RAM.
- **Antworten unter Windows dauern plötzlich ein Vielfaches.** Die Karte ist zu voll und Windows lagert GPU-Speicher in den RAM aus. Erhöhe die VRAM-Reserve in den **Modelle**-Einstellungen (in `v1.2.48` / `--engine legacy`: `START-MAYA.bat --setup --vram-reserve-mib 2048`, [Größe des Expertenpools](docs/SETTINGS.md#the-expert-pools-size)).
- **Unter Windows auf einer Halo-APU wie Gorgon Halo geht anderen Programmen der Speicher aus oder die Einrichtung warnt vor der Auslagerungsdatei.** Stelle die angezeigte Größe für die Auslagerungsdatei ein ([docs/AMD_MAYA.md](docs/AMD_MAYA.md)).
- **Port 8080 belegt.** Maya läuft möglicherweise schon. Mit `--port 8081` startest du eine weitere Instanz (`./maya.sh launch --port 8081` oder `./maya.sh serve --port 8081`). **Einstellungen > Port** ändert den Port dauerhaft.

## <a name="your-support"></a>Deine Unterstützung ❤️

Mit Maya sollen alle zu Hause große offene Modelle auf vorhandener Hardware ausführen können. Unterstützung durch Sponsoren macht das möglich.

- **Mehr unterstützte Hardware.** Vor jeder Veröffentlichung testen wir auf unseren eigenen NVIDIA- und AMD-Rechnern. Mac-Tests laufen bisher nur auf virtuellen Macs bei GitHub. Mit 50 monatlichen Sponsoren könnten wir einen echten Mac und neuere GPUs anschaffen.
- **Neue Modelle früher.** Jedes Modell und jede Quantisierung braucht für Erstellung und Prüfung viele GPU-Stunden.
- **Schnellere Korrekturen**, wenn auf deinem System etwas schiefgeht.

Wenn du gern große Modelle auf deinem Rechner nutzt, hilft ein kleiner monatlicher Beitrag Maya am meisten. Vielen Dank!

<p align="center"><a href="https://github.com/sponsors/mw00"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-ea4aaa?logo=githubsponsors&logoColor=white&style=for-the-badge" alt="Auf GitHub unterstützen" height="40"></a>
<a href="https://buymeacoffee.com/peasantsmith"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=black&style=for-the-badge" alt="Spendiere mir einen Kaffee" height="32"></a></p>
<p align="center">
<img src="https://cdn.simpleicons.org/dash/008DE4" alt="Dash" title="Dash" height="20" align="top"> <code>Xqp3JtJhCoRvGt8TXpyvS9qvukFGp5EPqd</code><br>
<img src="https://cdn.simpleicons.org/bitcoin/F7931A" alt="Bitcoin" title="Bitcoin" height="20" align="top"> <code>3BCPYKcCSm4VdjUiRPbxGatqCP9h3bo61f</code><br>
<img src="https://cdn.simpleicons.org/ethereum/627EEA" alt="Ethereum" title="Ethereum" height="20" align="top"> <code>0xE083E8e8eAb2E899F84c4488A0B6a8e522841Cc2</code>
</p>

Auch Messwerte, Fehlerberichte und Pull Requests sind willkommen. In [CONTRIBUTING.md](CONTRIBUTING.md) steht, was am meisten hilft.

## <a name="credits-and-license"></a>Mitwirkende und Lizenz

- **Mitwirkende.** Peasant Smith ([@mw00](https://github.com/mw00), [X](https://x.com/PeasantSmith)) hat Project Maya gegründet und leitet es. Ihm gehören das Projekt, sein Name und die Maya-Modelle. [@needmorevram](https://github.com/needmorevram) ([X](https://x.com/needmorevram)) betreut es mit und steuerte DFlash2, EXL3-Unterstützung, KV-Streaming, Gesprächsprüfpunkte, die Suche nach der Schichtaufteilung, das Expertenprofil und die CPU-Kernel für Experten bei. Für DeepSeek kamen die 3.5-Bit-EXL3-Option, Tensorparallelität auf 4 / 8 GPUs und der nebenläufige Austausch im Expertencache (#276) hinzu. Danke auch an [alle Mitwirkenden](https://github.com/mw00/MayaEngine/graphs/contributors), die Code und Messwerte eingesandt haben.
- **Auf [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp) aufgebaut** (MIT License, Copyright (c) 2023-2026 The ggml authors). Quantisierungsformate, CPU-Skalarprodukte und MMQ-Kernel für die Eingabeverarbeitung stammen aus einem festgelegten Commit (`third_party/ggml/LICENSE`).
- **Die EXL3-Unterstützung** folgt dem Format, den Codebüchern, dem CPU-Expertenkernel und der blockweisen Dekodierung auf Tensor-Cores von [exllamav3](https://github.com/turboderp-org/exllamav3) (MIT License, Copyright (c) 2025 Turboderp; `third_party/exllamav3/LICENSE`). **Der Vorwärtsdurchlauf des DFlash2-Entwurfsmodells** folgt [beellama.cpp](https://github.com/Anbeeld/beellama.cpp) (MIT License, Copyright (c) 2023-2026 The ggml authors, Anbeeld, `third_party/beellama.cpp/LICENSE`).
- **Modelle.** [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) von zai-org (MIT). Mayas Quantisierungen und der Bildencoder entstehen aus den veröffentlichten Gewichten von zai-org und behalten deren Lizenz.
- [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) von zai-org (eigene Lizenz). Das GGUF stammt von [unsloth](https://huggingface.co/unsloth/GLM-5.3-GGUF).
- [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) von Thinking Machines (Apache 2.0). Mayas Quantisierung beruht auf den veröffentlichten Gewichten von Thinking Machines und behält deren Lizenz. Bilddatei und Entwurfsmodell im GGUF-Format stammen von [unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF).
- [Inkling 2 Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) von Thinking Machines (Apache 2.0). GGUF, Entwurfsmodell und Bilddateien von [peasantsmith](https://huggingface.co/peasantsmith/Inkling-2-Small-GGUF) beruhen auf den veröffentlichten Gewichten von Thinking Machines und behalten deren Lizenz.
- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) von Qwen (Apache 2.0). Die GGUF-Quantisierungen stammen von [unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) und [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), FITQ von [peasantsmith](https://huggingface.co/peasantsmith/Qwen4-35B-A3B-FITQ). Entwurfsmodell, N-Gramm-Tabelle und Bilddateien stammen von [peasantsmith](https://huggingface.co/peasantsmith/Qwen4-35B-A3B-Maya-GGUF) und behalten die ursprüngliche Lizenz.
- [Ling-3.2-air](https://huggingface.co/inclusionAI/Ling-3.2-air) von inclusionAI (MIT). Mayas Quantisierungen und die Bilddatei beruhen auf den veröffentlichten Gewichten von inclusionAI und behalten deren Lizenz.
- [Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) von Mistral AI (Mistral 5 Ecosystem Open-Weight License). Mayas Quantisierungen und die Bilddatei beruhen auf den veröffentlichten Gewichten von Mistral AI und behalten deren Lizenz.
- [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) von DeepSeek (MIT). Mayas Quantisierung, N-Gramm-Tabellen, Entwurfsmodell und Bildencoder beruhen auf den veröffentlichten Gewichten von DeepSeek und behalten deren Lizenz. Weitere 1214-Optionen sind [GGUFs von unsloth](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) und die EXL3-Quantisierungen von LibertAIDAI ([2.9](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw) und [3.5 bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-3.5bpw)).
- [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) von DeepSeek (MIT). Mayas Quantisierung, Engram-Tabellen und Entwurfsmodell beruhen auf den veröffentlichten Gewichten von DeepSeek und behalten deren Lizenz. Der Bildencoder stammt aus dem DeepSeek-Checkpoint, die GGUF-Option aus den [GGUFs von unsloth](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF). Als EXL3 gibt es turboderps Variante mit [2.25 bpw](https://huggingface.co/turboderp/DeepSeek-V4.1-Flash-1017-exl3/tree/2.25bpw) und frühere 1017-Quantisierungen von LibertAIDAI ([2.9](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw) und [3.5 bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw)). Das optionale DFlash2-Entwurfsmodell ([GLM-5.3-Flash-DFlash2-GGUF](https://huggingface.co/Anbeeld/GLM-5.3-Flash-DFlash2-GGUF) von Anbeeld) steht unter CC BY-NC-ND 4.0, ist nur für nichtkommerzielle Nutzung bestimmt und wird nur auf Wunsch heruntergeladen.
- **Dashboard.** Die Schrift ist Outfit (SIL Open Font License 1.1, `maya_app/web/fonts/OFL.txt`), die Symbole stammen von [Lucide](https://lucide.dev) (ISC License, `maya_app/web/LICENSE.lucide.txt`). [Preact](https://preactjs.com) (MIT License) und [htm](https://github.com/developit/htm) (Apache License 2.0) sind samt Hinweisen in `maya_app/web/preact.js` gebündelt.
Optionale kostenpflichtige Dienste (wie On-Demand-Quantisierung und individuelle MayaEngine-Builds) findest du unter [mayaengine.dev/services](https://mayaengine.dev/services).

- Beachte die Hinweise in [LICENSE](LICENSE), [maya-core/LICENSE](maya-core/LICENSE), [NOTICE](NOTICE), [TRADEMARKS.md](TRADEMARKS.md) und den Lizenztexten unter `third_party/`.

**Lizenzaufteilung:** **MayaEngine (`maya-core/`, `models/`)** nutzt die **[Apache License, Version 2.0](maya-core/LICENSE)** (`Apache-2.0`) mit [NOTICE](NOTICE) und [TRADEMARKS.md](TRADEMARKS.md); Anwendung (`maya_app/`), öffentliche C-ABI-SDK-Header (außer `maya_gpu.h`), Web-UI und Paketierung nutzen die **[MIT License](LICENSE)**. Vollständige Übersicht in [LICENSES.md](LICENSES.md).
