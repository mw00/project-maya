<p align="center"><a href="README.md">English</a> | <a href="README.pt-BR.md">Português (Brasil)</a> | <a href="README.zh-CN.md">简体中文</a> | <a href="README.ja.md">日本語</a> | <a href="README.es.md">Español</a> | <a href="README.de.md">Deutsch</a></p>

<p align="center"><img src="assets/maya-logo.png" width="128" alt="Maya logo"></p>

<h1 align="center">Project Maya</h1>

<p align="center"><b>GLM-5.3-Flash (321 B)、DeepSeek-V4.1-Flash-1214 と -1017 (748 B)、Hy4.1-Flash / Hy4-Flash (220 B)、Mistral 5 Nano (95 B)、Qwen4-35B-A3B (35 B)、Inkling 2 Mini (26 B) を自分の GPU で</b><br>
プライベートで高速 · NVIDIA GPU 1 枚から最大 16 枚まで · AMD、Intel Arc、Windows · チャット、画像、OpenAI / Anthropic 互換 API · 複数リクエストの同時処理</p>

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

<p align="center">作成・主導: <b>Peasant Smith</b> (<a href="https://github.com/mw00">@mw00</a>)、共同メンテナー: <b><a href="https://github.com/needmorevram">@needmorevram</a></b></p>

<p align="center"><a href="https://github.com/sponsors/mw00"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-ea4aaa?logo=githubsponsors&logoColor=white&style=for-the-badge" alt="Sponsor on GitHub" height="40"></a>
<a href="https://buymeacoffee.com/peasantsmith"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=black&style=for-the-badge" alt="Buy Me A Coffee" height="32"></a><br>
<sub>Project Maya は無料です。お使いの PC で快適に動くなら、スポンサーになっていただくと、テスト用ハードウェアと開発の費用になります。</sub></p>

この規模のモデルは、普通ならデータセンターが必要です。Maya は、すでにお持ちのハードウェアで次の 6 モデルを動かします。
**GLM-5.3-Flash**、**DeepSeek-V4.1-Flash-1214** と **-1017**、**Hy4.1-Flash / Hy4-Flash**、**Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)**、**Qwen4-35B-A3B**、そして **Inkling 2 Mini** です。統合エンジン `maya-core` が、会話でよく使われるエキスパートを
GPU に、次に使われるものを RAM に、残りを NVMe SSD に置き、チャットの進行に合わせて入れ替えます。GPU、CPU、RAM、SSD を測定して自動でチューニングします。
データがお使いのマシンの外に出ることはありません。

- **高速:** RTX 5090 2 枚 + RTX 4090 で最大 149 トークン/秒、H100 2 枚で 124、RTX 4090 4 枚で 118、RTX PRO 6000 1 枚で 81、RTX 5090 1 枚でも 30 以上。[実際のユーザーによる実測値](#how-fast-is-it)。
- **元のモデルに近い品質:** Maya 独自の GLM-5.3-Flash 量子化は FP8 モデルのゼロショット精度の 97.7-99.2% を保ちます。DeepSeek V4.1 (1017) · Maya-S は元のモデルと同じ次トークンを 92.6% の確率で選び、Hy4-Flash の量子化は 88.5-96.6% です。
- **お使いのツールにそのままつながる:** ツール呼び出しに対応した OpenAI / Anthropic 互換 API で、コーディングエージェントにすぐ使えます。
- **複数リクエストの同時処理:** GLM-5.3-Flash、DeepSeek-V4.1-Flash (1214 と 1017)、Qwen4-35B-A3B、Mistral 5 Nano、Inkling 2 Mini で最大 8 件をまとめて処理します。複数セッションを動かすエージェントや、1 台の PC を複数人で使う場合に向いています。
- **すべて同梱:** ブラウザ上のチャットとライブモニター、画像を読めるモデルでの画像、思考レベル、モデルのダウンロード・読み込み・削除ができる Models ページ、ワンコマンドのセットアップ。

統合エンジン **MayaEngine (`maya-core/`)** と組み込みモデルモジュール (`models/`) は **Apache License, Version 2.0** ([maya-core/LICENSE](maya-core/LICENSE)、[NOTICE](NOTICE)、[TRADEMARKS.md](TRADEMARKS.md)) のオープンソースです。アプリ (`maya_app/`)、公開 C ABI SDK ヘッダ、Web UI、パッケージングは **MIT License** ([LICENSE](LICENSE)、詳細は [LICENSES.md](LICENSES.md)) です。

*MayaEngine (maya-core) by Peasant Smith / Project Maya - https://github.com/mw00/MayaEngine (Apache-2.0; see NOTICE)*

*Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya*

## <a name="retired-engines"></a>終了したモデルやレガシーエンジンをお探しですか？

統合エンジン `maya-core` (`v2.0.0`) では上記の 6 モデルをネイティブサポートしています。終了したモデルやレガシーエンジン (旧 macOS Metal ビルドを含む) をご利用の場合は、`v2.0.0` 前の最新リリース **`v1.2.48`** をお使いください。一覧、ダウンロードリンク、ロールバック手順は **[docs/LEGACY_MODELS.md](docs/LEGACY_MODELS.md)** をご覧ください。

## <a name="quick-start"></a>クイックスタート

**単体ユーザー向けインストーラー (`v2.0.0`、推奨):** [GitHub Releases](https://github.com/mw00/MayaEngine/releases) から `maya-engine-2.0.0-linux-x86_64.sh` (Linux) または `MayaEngine-Setup-2.0.0-win-x64.exe` (Windows) をダウンロードして実行し、セットアップウィザード完了後に MayaEngine を起動します。

**ソースチェックアウトから (`v2.0.0`):**

```sh
git clone https://github.com/mw00/MayaEngine.git && cd MayaEngine
# 1a. ダウンロードした署名付きインデックス入りのバンドルとローカルモデルフォルダで新規セットアップ:
./setup.sh --from "$BUNDLE" --model glm53 --quant Maya-S --model-dir "$MODEL_DIR"
# 1b. またはオンライン新規セットアップ: 対話型ウィザード (`./setup.sh`) か検証済み署名インデックス URL を指定:
#     ./setup.sh --index <signed-release-index-url> --model glm53 --quant Maya-S --model-dir "$MODEL_DIR"
# 2. エンジンと Web ダッシュボードを起動 (別ステップ):
./maya.sh launch
```

その後 `http://127.0.0.1:8080` を開いてください。空のデータディレクトリでの新規セットアップには `--from "$BUNDLE"`、`--index <signed-release-index-url>`、または対話型ウィザード `./setup.sh` が必要です (署名済みランタイムの導入後は `./setup.sh --model glm53 --quant Maya-S --model-dir "$MODEL_DIR"` で追加のローカルフォルダを直接リンクできます)。Windows では `START-MAYA.bat setup ...` のあと `START-MAYA.bat launch` を使います。詳しくは[インストール](#install)を参照してください。

すべてのドキュメント: [docs/README.md](docs/README.md)

## <a name="the-models"></a><a name="deepseek-v41-flash-1017-new"></a><a name="minimax-m31-flash-new"></a>モデルを選ぶ

Maya の量子化はすべて、モデル名のあとに階層 (XS、S、M、L。エキスパートが何ビットを保つかで分かれます) が付いた名前です。`v2.0.0` では、Hugging Face からダウンロードしたローカルフォルダ (`--model-dir`) とともに、**ファミリー** (`--model`) と **量子化** (`--quant`) を個別に指定します。

- `glm53` (`Maya-S`、`Maya-M`)、`ds4` (`Maya-XS`、`Maya-S`)、`hy4` (`Maya-XS-8GB`、`Maya-S`、`Maya-M`)、`ik2` (`Maya-L`、`UD-Q4_K_XL`)、`qwen4moe` (`FITQ`、`UD-IQ4_XS`、`Q8_0`)、`nemochonk` (`Maya-XS`、`Maya-S`、`Maya-M`、`Maya-L`)。
- 例 (新規セットアップ): `./setup.sh --from "$BUNDLE" --model glm53 --quant Maya-S --model-dir "$MODEL_DIR"` (オンラインの場合は `--index <signed-release-index-url>` を指定、完了後に `./maya.sh launch`)。
- 下表の結合 ID (`glm-maya-s24` や `nemochonk-maya-xs` など) はレガシー `v1.2.48` (`--engine legacy`) 専用です。

| モデル | Maya の量子化 · v1.2.48 ID | サイズ | 想定する用途 |
| --- | --- | ---: | --- |
| **[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)**<br><sub>zai-org · MIT · 321 B、アクティブ 18 B · 最大 1M コンテキスト</sub> | **Maya-S** (デフォルト) · `glm-maya-s` | 96.5 GB | メモリ (RAM と VRAM の合計) が小さめの PC |
| | Maya-S24 · `glm-maya-s24` | 94.7 GB | 24 GB 以下のカード: カードの約 1.5 GB 分をエキスパートに多く回せ、デコード +14% |
| | Maya-XS · `glm-maya-xs` | 73.4 GB | RAM 64 GB と 24 GB のカードの PC、128K コンテキスト |
| | Maya-M · `glm-maya-m` | 116 GB | より大きなメモリ; ツール呼び出しとフロントエンドのコード向け |
| | Maya-M-Derisked · `glm-maya-m-derisked` | 116 GB | [Blackfrost_AI](https://x.com/Blackfrost_AI) による重み編集で、一律の拒否を減らした Maya-M; 実験的 |
| | Maya-L · `glm-maya-l` | 156.3 GB | 最大クラスのメモリ; 元のモデルに最も近い |
| **[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**<br><sub>DeepSeek · MIT · 748 B · 最大 1M コンテキスト · 画像対応</sub> | **[Maya-XS](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF)** (推奨) · `deepseek-1214-maya-xs` | 283 GB | モデル、ドラフター、ビジョンタワーを約 121 GB のメモリに載せる (n-gram テーブルは SSD に置く); Intel Arc でも動作 (実験的) |
| | **[Maya-S](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF)** · `deepseek-1214-maya-s` | 316 GB | 元のモデルにより近い: 重み約 149 GB にドラフターとビジョンタワー (メモリ約 154 GB; n-gram テーブルは SSD に置く); Intel Arc でも動作 (実験的) |
| | **[Maya-M](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF)** · `deepseek-1214-maya-m` | 338 GB | 3 つの中でフル精度に最も近い: 重み約 172 GB にドラフターとビジョンタワー (メモリ約 177 GB; n-gram テーブルは SSD に置く) |
| | unsloth の 2 つの GGUF、UD-Q4_K_XL と UD-Q8_K_XL · `deepseek-1214-ud-q4_k_xl` ... | テーブル込みで 459-467 GB | それぞれに Maya の n-gram テーブル、ドラフター、ビジョンタワー |
| **[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)**<br><sub>DeepSeek · MIT · 748 B</sub> | **Maya-S** (デフォルト) · `deepseek-maya-s` | 340 GB | メモリ量を問わず: VRAM と RAM に収まらない分は SSD から読み込む |
| | Maya-XS (v2) · `deepseek-maya-xs` | 277 GB | 128 GB の PC のメモリにモデル全体を載せる (Engram テーブルは SSD に置く); v2 は v1 より元のモデルに約 12% 近く、書き出しが約 20% 速い - セットアップを再実行すると更新を案内します |
| **[Hy4.1-Flash](https://huggingface.co/peasantsmith/Hy4.1-Flash-Maya-GGUF) / [Hy4-Flash](https://huggingface.co/tencent/Hy4-flash)**<br><sub>Tencent · [Tencent Hy License](LICENSE.hy4-flash) · 220 B · 最大 1M コンテキスト · 画像対応 · NVIDIA、AMD (Linux)</sub> | Maya-XS · `hy4-flash-maya-xs`<br>Maya-S · `hy4-flash-maya-s`<br>Maya-M · `hy4-flash-maya-m`<br>Maya-L · `hy4-flash-maya-l` | 44.8 GB<br>53.0 GB<br>68.4 GB<br>89.5 GB<br>それぞれ + 共通の n-gram テーブル 63.4 GB | RAM と VRAM の合計が約 56-64 GB (Maya-XS、8 GB 以上のカード)、68-80 GB (Maya-S)、80-96 GB (Maya-M)、104-128 GB (Maya-L) の PC。Maya-S、Maya-M、Maya-L は 12 GB 以上のカード。n-gram テーブルは SSD に置いたまま |
| **[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)**<br><sub>Thinking Machines · Apache 2.0 · 26 B · 最大 1M コンテキスト · 画像対応 · NVIDIA、Linux 上の AMD</sub> | [Maya-L](https://huggingface.co/peasantsmith/Inkling-2-Mini-Maya-GGUF) GGUF · `inkling-2-mini` | 17.6 GB | 8 GB 以上のカード: 収まらないエキスパートは RAM に置かれます。24 GB 以上ではモデル全体が VRAM に収まります |
| **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)**<br><sub>Qwen · [Apache 2.0](LICENSE.qwen4) · 35 B、アクティブ 3 B · CPU と GPU で画像対応 · NVIDIA、Linux 上の AMD、Intel Arc、CPU</sub> | **推奨:** [FITQ 4.0 bpw](https://huggingface.co/peasantsmith/Qwen4-35B-A3B-FITQ) · `qwen4-fitq-4.0bpw` (セットアップの先頭に表示) - [docs/maya-core/FITQ.md](docs/maya-core/FITQ.md) | 30.2 GB (10.6 GB の n-gram テーブル込み) | MTP ドラフターと n-gram テーブルを含む単一ファイル。24 GB GPU 1 枚に全重みが収まり、小さいカードでは余剰エキスパートを RAM に配置 |
| | [unsloth の全 23 種の GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · `qwen4` または `qwen4-ud-q4_k_xl` など | 21.3 GB (UD-IQ1_S)<br>36.2 GB (UD-Q4_K_XL)<br>60.0 GB (Q8_0) | 256K コンテキストの余裕を残して GPU に収まる最大量子化。複数 GPU へ自動レイヤー分割。余剰エキスパートは RAM / SSD。対応 GPU なしでも CPU 実行可。MTP と n-gram ドラフト対応 |
| | [ISTA-DASLab の GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF): `GSQ-RCO-IQ2_S`、`GSQ-RCO-Q2_K_XL`、`GSQ-RCO-IQ3_XXS`、`GSQ-RCO-IQ3_S` · 例 `qwen4-gsq-rco-iq2_s` | 35.2 GB (`IQ2_S`) 〜 38.4 GB (`IQ3_S`) (21.8 GB の n-gram テーブル込み) | Maya の Q8_0 n-gram テーブルと組み合わせ。MTP ドラフトと GPU 画像処理に対応 |
| **[Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)**<br><sub>Mistral AI · Mistral 5 Ecosystem Open-Weight License · 95 B、アクティブ 7 B · 最大 1M コンテキスト · 画像対応 · NVIDIA、AMD、Intel Arc (Windows はビルド済み、Linux はソースビルド)</sub> | [Maya-L](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF) · `nemochonk-maya-l` (ロスレス) | 60.0 GB (+ 3.3 GB 画像) | 元の重みそのまま; 32 GB GPU 2〜3 枚 (TP=2/3)、96〜192 GB の Strix/Gorgon Halo、Halo + 単体 Radeon、24 GB Radeon + RAM、または Intel Arc (12 GB + RAM/SSD); 内蔵 MTP ドラフター、オンデマンド画像、オプトイン拒否アブレーション対応 |
| | [Maya-M](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF) · `nemochonk-maya-m` (IQ3_S) | 45.9 GB (+ 3.3 GB 画像) | RAM + VRAM 約 56〜64 GB、24〜32 GB GPU 2 枚、または 64〜96 GB APU の PC 向け (収まる場合は Maya-L がデフォルト; Maya-L 比 KL 0.0197); 同じ内蔵 MTP ドラフター、画像、オプトイン拒否アブレーション対応 |
| | [Maya-S](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF) · `nemochonk-maya-s` (IQ2_M) | 38.6 GB (+ 3.3 GB 画像) | RAM + VRAM 約 48〜56 GB の PC 向けの単一ファイル版 (収まる場合は Maya-L がデフォルト; Maya-L 比 KL 0.0444); 同じ内蔵 MTP ドラフター、画像、オプトイン拒否アブレーション対応 |
| | [Maya-XS](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF) · `nemochonk-maya-xs` (IQ2_XXS) | 28.44 GB (+ 3.3 GB 画像) | 8 GB GPU + 24-32 GB RAM の PC 向けの単一ファイル版 (Maya-L 比 KL 0.1172); 同じ内蔵 MTP ドラフター、画像、オプトイン拒否アブレーション対応 |

**どのモデルがあなたの PC に合う?** 各モデルの推奨メモリ (VRAM と RAM の合計) は [docs/MEMORY.md](docs/MEMORY.md) を見てください。

6 モデルはいずれも Linux と Windows では NVIDIA の V100 / RTX 20 以降、Linux では AMD でも動作します ([必要なもの](#what-you-need)を参照)。Hy4.1-Flash / Hy4-Flash は NVIDIA (Linux と Windows) と Linux 上の AMD (Strix Halo / Gorgon Halo、Radeon カード) で動き、動くすべてのカードで画像も読めます (8 GB のカードを含む)。DeepSeek のサイズには Engram テーブルが含まれます。セットアップでは、DeepSeek-V4.1-Flash-1214 用の unsloth の 2 つの GGUF (UD-Q4_K_XL と UD-Q8_K_XL、それぞれ Maya の n-gram テーブル、ドラフター、ビジョンタワー付き)、DeepSeek-V4.1-Flash 用の turboderp および LibertAIDAI の EXL3 量子化、turboderp の GLM-5.3-Flash 用 EXL3 量子化も選べます。終了したレガシーモデルは `v1.2.48` で引き続き利用できます ([docs/LEGACY_MODELS.md](docs/LEGACY_MODELS.md))。**各モデルのファイル、ドラフター、画像、オプション: [docs/MODELS.md](docs/MODELS.md)。**

## <a name="quality"></a>品質

Maya の量子化は、各モデルの公開された重みから作られ、元のモデルと比較して測定されています。

- **GLM-5.3-Flash · Maya の量子化**は FP8 モデルのゼロショット精度の 97.7-99.2% を保ち、次トークンを 83-90% の確率で一致させます (Maya-L: 99.2%、90%)。作り方と測定方法: [MAYA-S](https://github.com/mw00/MayaEngine/blob/v1.2.48/bench/results/MAYA-S.md)、[MAYA-S24](https://github.com/mw00/MayaEngine/blob/v1.2.48/bench/results/MAYA-S24.md)、[MAYA-M](https://github.com/mw00/MayaEngine/blob/v1.2.48/bench/results/MAYA-M.md)、[MAYA-L](https://github.com/mw00/MayaEngine/blob/v1.2.48/bench/results/MAYA-L.md)。
- **DeepSeek V4.1 (1017) · Maya-S** は元のモデルと同じ次トークンを 92.6% の確率で選びます。
- **Hy4-Flash · Maya 量子化** は 88.5% (Maya-XS) から 96.6% (Maya-L)、KL ダイバージェンスは 0.16 から 0.012 です。Tencent 自身の GGUF との比較グラフは[モデルカード](https://huggingface.co/peasantsmith/Hy4-Flash-Maya-GGUF)にあります。
- **Mistral 5 Nano · Maya 量子化:** Maya-L は公開された元の重みをそのまま保持します。ホールドアウトテキストでの Maya-L との近さ (KL ダイバージェンス、低いほど近い) は Maya-M が 0.0197、Maya-S が 0.0444、Maya-XS が 0.1172 です。詳細は[モデルカード](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF)にあります。
- **過去の `v1.2.48` モデル (`v2.0.0` で終了、[docs/LEGACY_MODELS.md](docs/LEGACY_MODELS.md) を参照):** **MiniMax M3.1 · Maya-S** は 87.6% (カテゴリ平均)、**Ling-3.2-air · Maya 量子化** は 88.1% (Maya-S)、91.1% (Maya-M)、93.8% (Maya-L) です。

各モデルの詳細は [Hugging Face](https://huggingface.co/peasantsmith) のモデルカードにあります。

## <a name="how-fast-is-it"></a>どれくらい速い?

`v1.x` 時代にユーザーが実機で測定した履歴データです。多くはレガシー `v1.2.x` の `./maya.sh --bench` によるものです (デコード: 貪欲法で 256 トークンの回答を 3 回; プリフィル: 行に記載がなければ 8K トークンのプロンプト)。各行に測定時のリリースを記載しています。`MiniMax-M3.1-Flash`、`Qwen-3.8-Flash-Next (CYBER-FROST)`、`Ling-3.2-air` の表は `v2.0.0` で終了した `v1.2.48` エンジンの参考記録です。`v2.0.0` では `./maya.sh --bench-export report.json` (レガシー `v1.2.48`: `--bench` と `--report`) で環境情報を出力し、[GitHub の issue](https://github.com/mw00/MayaEngine/issues) で共有できます。

<details><summary><b>GLM-5.3-Flash の速度ベンチマーク</b></summary>

| マシン | モデル | デコード (回答の書き出し) | プリフィル (プロンプトの読み込み) | リリース | 報告者 |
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

<details><summary><b>DeepSeek-V4.1-Flash の速度ベンチマーク</b></summary>

| マシン | モデル | デコード (回答の書き出し) | プリフィル (プロンプトの読み込み) | リリース | 報告者 |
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

<details><summary><b>MiniMax-M3.1-Flash の速度ベンチマーク</b></summary>

| マシン | モデル | デコード (回答の書き出し) | プリフィル (プロンプトの読み込み) | リリース | 報告者 |
| --- | --- | ---: | ---: | --- | --- |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 253 GB RAM, Windows 11 | Maya-XS, 256K context, DSpark, refusal ablation on | **78.4 tokens/s** | 1186 tokens/s (1332 at 2K) | v1.1.64 | @Andrey0710 (#1005) |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 253 GB RAM, Windows 11 | Maya-S, 256K context, DSpark | **48.6 tokens/s** | 757 tokens/s | v1.1.43 | @Andrey0710 (#738) |
| **RTX 3090 24 GB + 8x RTX 5060 Ti 16 GB** (PCIe 3.0 x8 each), 183 GB RAM | EXL3 3.5 bpw, tensor parallel 4 + DSpark, 8K context | 38.2 tokens/s (code), 32.4 (prose) | - | v1.1.27 + #477 | @needmorevram (#477) |
| **1x L40S 48 GB** (vGPU), Xeon Platinum 8580 (a VM, 32 vCPUs), 504 GB RAM | Maya-S / EXL3 3.55 bpw, 256K context | 23.4 / 16.7 tokens/s | 332 / 273 tokens/s (158K) | v1.1.32 | @talisp (#577) |
| **2x RTX 3090 24 GB** (power-capped at 230 W), EPYC 7543 (a VM, 32 vCPUs), 224 GB RAM | Maya-S, 200K context, DSpark | 22.0 tokens/s (code), 18.4 (prose) | 163 tokens/s (10K) | v1.1.30 | @noonghunna (#549) |
| **AMD Radeon 8065S** (Ryzen AI Max+ PRO 495, 192 GB, 160 GB of it for the GPU), Windows 11 | Maya-S, 128K context, DSpark | 21.0 tokens/s | 139 tokens/s | v1.1.37 | @tobitege (#663) |
| **2x Tesla V100 16 GB** (PCIe 3.0 x16), 2x Xeon E5-2696 v4, 128 GB DDR3-1866 | Maya-XS, 256K context, DSpark | 14.5 tokens/s | 254 tokens/s | v1.1.51 | @c200762620-max (#816) |

</details>

<details><summary><b>Hy4-Flash の速度ベンチマーク</b></summary>

| マシン | モデル | デコード (回答の書き出し) | プリフィル (プロンプトの読み込み) | リリース | 報告者 |
| --- | --- | ---: | ---: | --- | --- |
| **3x Tesla V100 32 GB** (各 PCIe 3.0 x16)、2x Xeon Gold 6138、RAM 183 GB | Maya-XS / Maya-S、32K コンテキスト、MTP ドラフト | **88.7 / 84.2 トークン/秒** | 1607 / 1566 トークン/秒 | v1.1.68 | メンテナー |
| **3x RX 7900 XTX 24 GB** (PCIe 3.0 x8/x16/x8)、i9-10980XE、RAM 188 GB、Linux | Maya-S、32K コンテキスト、3 GPU テンソル並列 | 43.9-48.2 トークン/秒 | 1053 トークン/秒 | v1.1.68 | @Antero128 (#1055) |
| **RTX 5090 32 GB** (PCIe 5.0 x16) + **RTX 4090 24 GB** (PCIe 4.0 x4 riser), Core i7-13700K, 153 GB RAM, Linux | Maya-L, 1M context, MTP drafting | 24.2 tokens/s | 376 tokens/s (212 at 2K) | v1.1.71 | @CDC6600 (#1110) |
| **RTX 4090 24 GB** (PCIe 4.0 x16), Ryzen 5 5600X, 128 GB RAM, Linux | Maya-L, 32K context | 23 tokens/s | 420 tokens/s | v1.1.71 | @lodos2005 (#1101) |
| **Tesla V100 32 GB** (PCIe 3.0 x16), Ryzen 9 7950X, 62 GB DDR5, Linux | Maya-S, 32K context, DFly2 drafting | 57.7 tokens/s | 582 tokens/s (402 at 2K) | v1.1.85 | @merbanan (#1297) |

</details>

<details><summary><b>Qwen-3.8-Flash-Next (CYBER-FROST) の速度ベンチマーク</b></summary>

| マシン | モデル | デコード (回答の書き出し) | プリフィル (プロンプトの読み込み) | リリース | 報告者 |
| --- | --- | ---: | ---: | --- | --- |
| **Radeon AI PRO R9700 32 GB** (gfx1201, in a KVM VM), Ryzen 9 7900 (20 vCPU), 128 GB RAM | Q5_K_M, 256K context | 31.7 tokens/s | 734 tokens/s (526 at 2K) | v1.1.70 | @paq85 (#1093) |

</details>

<details><summary><b>Inkling 2 Mini の速度ベンチマーク</b></summary>

| マシン | モデル | デコード (回答の書き出し) | プリフィル (プロンプトの読み込み) | リリース | 報告者 |
| --- | --- | ---: | ---: | --- | --- |
| **RX 7900 XTX 24 GB** (gfx1100), Ryzen 7 7800X3D, 32 GB RAM | unsloth UD-Q4_K_XL, 128K context | 109.1 tokens/s | 2267 tokens/s | v1.1.74 | @lazm0 (#1116) |

</details>

<details><summary><b>Ling-3.2-air の速度ベンチマーク</b></summary>

| マシン | モデル | デコード (回答の書き出し) | プリフィル (プロンプトの読み込み) | リリース | 報告者 |
| --- | --- | ---: | ---: | --- | --- |
| **Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-S, MTP drafting, FP16 cache | 107.8 tokens/s | 1823 tokens/s (1875 at 2K) | v1.1.82 | maintainer |
| **3x Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-S, MTP drafting, FP16 cache | 124.7 tokens/s | 3561 tokens/s (1908 at 2K) | v1.1.82 | maintainer |
| **2x Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-M, MTP drafting, FP16 cache | 125.5 tokens/s | 2834 tokens/s (1888 at 2K) | v1.1.82 | maintainer |
| **3x Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-M, MTP drafting, FP16 cache | 124.1 tokens/s | 3498 tokens/s (1893 at 2K) | v1.1.82 | maintainer |
| **3x Tesla V100 32 GB** (PCIe 3.0), 2x Xeon Gold 6138 | Maya-L, MTP drafting, FP16 cache | 127.8 tokens/s | 3383 tokens/s (1810 at 2K) | v1.1.82 | maintainer |

1 枚のカードでは、Maya-S のエキスパートの一部が RAM から実行されます。

</details>

<details><summary><b>Qwen4-35B-A3B の速度ベンチマーク</b></summary>

| マシン | モデル | デコード (回答の書き出し) | プリフィル (プロンプトの読み込み) | リリース | 報告者 |
| --- | --- | ---: | ---: | --- | --- |
| **1x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, 32K コンテキスト, 8 ビット KV, ドラフトなし | **94.6 トークン/秒** (v1.2.5 比 +4.8%) | 1,655 トークン/秒 (+11.3%; 2K で 1,926, +13.6%) | v1.2.6 | メンテナー |
| **1x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, 32K コンテキスト, 8 ビット KV, MTP ドラフト (`--mtp`) | **124.1 トークン/秒** (v1.2.5 比 +22.0%) | 1,586 トークン/秒 (+12.4%; 2K で 1,860, +14.7%) | v1.2.6 | メンテナー |
| **2x Tesla V100 32 GB** (PCIe 3.0 x16, レイヤー分割 `auto`), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, 32K コンテキスト, 8 ビット KV, ドラフトなし | **94.0 トークン/秒** (v1.2.5 1x 比 +4.1%) | 2,138 トークン/秒 (+43.7%; 2K で 2,073, +22.2%) | v1.2.6 | メンテナー |
| **2x Tesla V100 32 GB** (PCIe 3.0 x16, レイヤー分割 `auto`), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, 32K コンテキスト, 8 ビット KV, MTP ドラフト (`--mtp`) | **124.1 トークン/秒** (v1.2.5 1x 比 +22.0%) | 2,054 トークン/秒 (+45.6%; 2K で 1,979, +22.0%) | v1.2.6 | メンテナー |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16, レイヤー分割 `auto`), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, 32K コンテキスト, 8 ビット KV, ドラフトなし | **92.7 トークン/秒** (v1.2.5 1x 比 +2.7%) | **2,633 トークン/秒** (+76.9%; 2K で 2,324, +37.0%) | v1.2.6 | メンテナー |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16, レイヤー分割 `auto`), 2x Xeon Gold 6138, Linux | unsloth UD-IQ1_S, 32K コンテキスト, 8 ビット KV, MTP ドラフト (`--mtp`) | **123.7 トークン/秒** (v1.2.5 1x 比 +21.6%) | 2,569 トークン/秒 (+82.1%; 2K で 2,256, +39.1%) | v1.2.6 | メンテナー |
| **AMD Radeon 8065S** (Ryzen AI Max+ PRO 495, 192 GB ユニファイド, GPU 160 GB, Gorgon Halo), Linux | unsloth UD-IQ1_S, 32K コンテキスト, 8 ビット KV, ドラフトなし | 70.7 トークン/秒 (v1.2.5 比 +25.0%) | **1,777 トークン/秒** (+92.7%; 2K で 1,907, +79.3%) | v1.2.6 | メンテナー |
| **AMD Radeon 8065S** (Ryzen AI Max+ PRO 495, 192 GB ユニファイド, GPU 160 GB, Gorgon Halo), Linux | unsloth UD-IQ1_S, 32K コンテキスト, 8 ビット KV, MTP ドラフト (`--mtp`) | **106.0 トークン/秒** (v1.2.5 比 +38.8%) | 1,677 トークン/秒 (+89.8%; 2K で 1,809, +76.7%) | v1.2.6 | メンテナー |
| **Intel Arc B580 12 GB**, Core i5-12600T, 64 GB RAM, Windows 11 | unsloth UD-IQ1_S, 32K コンテキスト, 8 ビット KV, ドラフトなし (デフォルト) | **74.2 トークン/秒** (v1.2.5 比 +38.2%) | **1,123 トークン/秒** (+118.2%; 2K で 1,243, +78.0%) | v1.2.6 | メンテナー |
| **1x RX 7900 XTX 24 GB** (gfx1100, ROCm 10.1), Ryzen 7 5700X, 31 GB RAM, CachyOS Linux | FITQ 4.0 bpw, 262K コンテキスト, 8 ビット KV, MTP + lookup | **139.0 トークン/秒** | **5,519 トークン/秒** (2K で 3,365) | v1.2.14 | @brocasm (#1697) |
| **2x Quadro RTX 5000 16 GB** (Turing, 各 PCIe 3.0 x16), Xeon W-2133, 94 GB RAM, Linux | FITQ 4.0 bpw, 128K コンテキスト, 8 ビット KV, MTP + lookup | **101.3 トークン/秒** | 2,158 トークン/秒 (2K で 1,952) | v1.2.11 + ローカルパッチ | @arpleasa (#1670) |
| **2x Intel Arc PRO B70 32 GB** (64 GB VRAM), EPYC 7443P, 448 GB DDR, Ubuntu 26.04.1 LTS | FITQ 4.0 bpw, 512K コンテキスト | **100.9 トークン/秒** | 2,258 トークン/秒 (2K で 2,304) | v1.2.12 | @vikcious (#1680) |
| **1x A100 80 GB**, Intel Xeon (Sapphire Rapids), 256 GiB RAM, RHEL 10 | FITQ 4.0 bpw, 512K コンテキスト | **302.0 トークン/秒** | 7,694 トークン/秒 (2K で 8,562) | v1.2.15 | @rorait (#1714) |
| **3x Tesla P100 16 GB**, 2x Xeon Gold 6240, 256 GB RAM, Ubuntu 24 | FITQ 4.0 bpw, MTP, 128K コンテキスト, 8 ビット KV | 56.3 トークン/秒 | 219 トークン/秒 (2K で 118) | v1.2.22 | @uris-code1 (#1826) |
| **Quadro P5200 16 GB** (Pascal, ノート PC: HP ZBook 17 G5, PCIe 3.0 x16), Core i7-8850H, 64 GB DDR4-2667, Windows 11 | FITQ 4.0 bpw, 64K コンテキスト, 8 ビット KV, 貪欲法, 思考オフ | 31.2 トークン/秒 | 511 トークン/秒 (2K で 585) | v1.2.12 + #1685 | @Haukr777 (#1686) |
| **1x Quadro P4000 8 GB** (Pascal, PCIe 3.0 x8), Xeon W-2133, 94 GB RAM, Linux | FITQ 4.0 bpw, 128K コンテキスト, 8 ビット KV, MTP + lookup | 29.6 トークン/秒 | 340 トークン/秒 (2K で 387) | v1.2.11 + ローカルパッチ | @arpleasa (#1670) |

MTP ドラフト行は、v1.2.6 の更新版 Q8_0 `--mtp` ドラフター (ドラフトウィンドウ 4) と v1.2.5 の内蔵 MTP ドラフター (ウィンドウ 8) の比較です。12 GB の Intel Arc カードではドラフトはデフォルトでオフです。

</details>

<details><summary><b>Mistral 5 Nano の速度ベンチマーク</b></summary>

| マシン | モデル | デコード (回答の書き出し) | プリフィル (プロンプトの読み込み) | リリース | 報告者 |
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

内蔵 MTP ドラフトはデフォルトで有効です (plain はドラフト無効時の数値)。単一 GPU 構成 (RX 7900 XTX、1x V100、Intel Arc) では、VRAM に収まらないエキスパートは RAM から実行されます。

</details>

1 トークンはおよそ単語の ¾ です。会話が長くなっても速度は保たれます。起動直後の最初の回答は、使うものでキャッシュが埋まるまで最も遅くなります。

## <a name="using-it"></a>使い方

- **ブラウザで:** チャット (ブラウザに保存され、検索、ピン留め、フォルダ、チャットごとの指示と思考レベル、編集と再生成、HTML プレビューに対応)、モデルとハードウェアのライブ**モニター** (各 GPU のメモリの内訳まで)、設定で変えられるコンテキストサイズとポート、そして **Models**: このマシンにセットアップ済みのすべてのモデル、別のモデルへの切り替え (Maya がそのモデルで再起動します)、各モデルのエンジン設定 (コンテキスト、GPU、ドラフト、画像、メモリ)。設定は `maya-<model>.json` に保存されます。
- **Models ページ:** カタログに Maya のすべてのモデルがサイズ付きで並びます。進捗バー付きでダウンロードし、読み込み、実行中のモデルをアンロードし、削除できます。コマンドラインは不要です。
- **保存:** サイドバーの Saved の行には、同じトークン数をモデル自身の API (DeepSeek、Z.ai、Mistral AI、Alibaba Cloud、Thinking Machines、Tencent; `v1.2.48` では MiniMax も対象) で処理した場合の料金が合計されます。Maya がキャッシュから再利用したプロンプトは API のキャッシュ価格で、DeepSeek のピーク時間帯はピーク価格で計算されます。モデルごとに `token-savings.json` に保存され、価格は **Settings › Savings** で変更できます。
- **アプリとコーディングエージェント:** `http://127.0.0.1:8080/v1` に OpenAI 互換 API、`http://127.0.0.1:8080/v1/messages` に Anthropic の API があります (Claude Code: `ANTHROPIC_BASE_URL=http://127.0.0.1:8080`)。ツール呼び出しはモデルが書くそばからストリーミングされ、長いプロンプトの読み込みの進捗もリクエストで指定すれば届きます (`"return_progress": true`)。別のアドレスで配信されている Web ページも、そのアドレスを許可すれば呼び出せます (`"cors_origins"`、[docs/SETUP.md](docs/SETUP.md#web-pages-on-another-address))。
- **Responses API:** `/v1/responses` は、テキストと画像の会話、ストリーミング、関数ツール呼び出し、スキーマ検証付き出力、キャンセルと再生に対応したバックグラウンドタスク、任意の共有インメモリ履歴 (`store:true`、`previous_response_id`) に対応しています。レスポンスはデフォルトでは保存されません。オプションと制限: [docs/RESPONSES.md](docs/RESPONSES.md)。
- **モデル API:** `/api/tags`、`/api/ps`、`/api/show`、`/api/chat`、`/api/generate`、`/api/pull`、`/api/delete` で、あらゆるアプリやスクリプトからモデルの一覧、読み込み、ダウンロード、削除ができます。読み込まれていないモデルへのリクエストはそのモデルに切り替わり、`keep_alive` を指定すると、アイドル時にアンロードされます。`/models/load`、`/models/unload`、`/models/sse` もデフォルトで有効です (`"model_management": false` で無効にできます)。
- **思考:** Off、Low、High (デフォルト)、Max を、設定またはリクエストごとに指定できます。さらに**思考予算**の欄で、モデルが回答の前に思考に使えるトークン数を設定できます。
- **ループガード:** デフォルトで有効です。同じツール呼び出しを同じ結果で繰り返すエージェントを、その繰り返しから外へ誘導します。
- **画像:** チャットに添付するか、どちらの API でも画像パートを送ります。テキストのみの GLM-5.3 を除き、すべてのモデルが画像を読めます (モデルごとのセットアップの詳細: [docs/MODELS.md](docs/MODELS.md))。
- **MCP ツール:** ローカル設定に MCP サーバーを書くか (`"mcp_servers"` または Claude Desktop の `mcpServers` ブロック)、`maya serve` / `maya launch` に `--mcp-config <path>` を渡すと、Web チャットのモデルがそのツールを呼び出せます。**設定**のスイッチでオン・オフできます。動作の詳細: [maya_app/serve/mcp.py](maya_app/serve/mcp.py)。
- **Docker:** 公式イメージはありません。[docs/DOCKER.md](docs/DOCKER.md) は、リリースからイメージをビルドするための手順です。
- **ほかのデバイスから:** `./maya.sh serve --host 0.0.0.0 --port 8080 --api-key <secret>` (レガシー `v1.2.48` / `--engine legacy`: `./maya.sh --setup --host 0.0.0.0 --api-key <secret>`)。キーは必ず設定してください。
- **チューニング:** すべてのエンジン設定は [docs/SETTINGS.md](docs/SETTINGS.md) に記載しています (ハードウェア調整の `./maya.sh --calibrate` はレガシー `v1.2.48` / `--engine legacy` 専用です)。
- <a name="deepseek-engram-prompt-read-ahead"></a><a name="deepseek-conversations-kept"></a><a name="deepseek-loading-the-experts"></a>**各モデル固有のオプション** - GLM-5.3-Flash の複数リクエスト同時処理 (`--parallel`)、長いコンテキスト、DFlash2 ドラフター; DeepSeek の会話の保持、エキスパートの読み込み、Engram の先読み (`v1.2.48` の MiniMax 思考レベルを含む): [docs/MODELS.md](docs/MODELS.md)。

## <a name="what-you-need"></a>必要なもの

| | |
| --- | --- |
| **GPU** | NVIDIA、compute capability 7.0 以上 (V100、RTX 20 以降): 1 枚、またはモデルを分け合う最大 16 枚。VRAM が多いほど速くなります。Pascal (Tesla P40 / P100、GTX 10) は実験的で、まだ検証されていません。**AMD:** RX 7900 XT / XTX、Radeon AI PRO R9700 / RX 9070、Strix Halo と Gorgon Halo (Radeon 8060S / 8065S); RX 6800 / 6900 と Radeon PRO V620 / W6800 はまだ検証されていません; GLM-5.3-Flash、DeepSeek-V4.1-Flash-1017、Hy4-Flash は AMD でも画像を読めます - [docs/AMD_MAYA.md](docs/AMD_MAYA.md) |
| **RAM** | 32 GB で動きます。RAM が多いほど多くのエキスパートを近くに置け、速くなります |
| **ディスク** | モデルが入る空きのある**高速な NVMe SSD** (GLM-5.3-Flash · Maya-XS で約 75 GB、Maya-S で約 100 GB、Maya-L で約 160 GB、DeepSeek V4.1 1214 · Maya-XS で約 283 GB、DeepSeek V4.1 1017 · Maya-S で約 350 GB、1214 の unsloth Q8 GGUF で約 470 GB、Hy4-Flash · Maya-XS で約 110 GB、Mistral 5 Nano で約 28-60 GB、Inkling 2 Mini / Qwen4-35B-A3B で約 18-36 GB) と任意の画像・ドラフターファイル。ハードディスクは不可 |
| **システム** | Linux (x86-64; AVX2 対応 CPU が最適) または Windows 10/11 ([docs/WINDOWS.md](docs/WINDOWS.md))、64 ビット Python 3.10+、GPU ドライバー (NVIDIA CUDA 12.x/13.x、AMD ROCm 7、Intel Arc)。ソースビルドまたはレガシー `v1.2.48` (`--engine legacy`) では g++ および CUDA 12.x (CUDA 13 は RTX 20 以降、V100 / Pascal 不可) または ROCm 7 / oneAPI も必要です。WSL2 は Intel Arc のソースビルドのみ対応 |

セットアップは環境を確認し、システム全体には何もインストールしません。

## <a name="install"></a>インストール

`v2.0.0` ではセットアップと起動が別の手順になっています。インストーラーは署名付きリリースインデックスを検証し、各アーカイブのハッシュ値をインデックスと照合します。

**x86-64 向けのビルド済み GPU パック**

- **Linux** 版には NVIDIA 用の `cuda12` と `cuda13`、AMD 用の `hip-rocm7` が含まれます。Linux と WSL2 で Intel Arc を使うには、SYCL をソースからビルドしてください。
- **Windows** 版には NVIDIA 用の `cuda12` と `cuda13`、Intel Arc 用の `sycl` が含まれます。Windows 版の AMD HIP は実験段階で、ソースからのビルドが必要です。AMD GPU 搭載の Windows PC がなく、実機では未検証です。

従来どおり、ソースをチェックアウトしたディレクトリで Linux では `./maya.sh setup`、Windows では `START-MAYA.bat setup` を実行できます。ビルド済みパックを導入する場合、ローカルのコンパイラは不要です。

1. **単体ユーザー向けインストーラー:** [GitHub Releases](https://github.com/mw00/MayaEngine/releases) から `maya-engine-2.0.0-linux-x86_64.sh` (Linux) または `MayaEngine-Setup-2.0.0-win-x64.exe` (Windows) をダウンロードして実行します。単体インストーラーは同梱バンドルを展開し、そのままセットアップウィザードを開始します。
2. **ソースチェックアウトから:** Hugging Face からモデルの重みをローカルフォルダ (`$MODEL_DIR`) にダウンロードし、次のいずれかの新規セットアップコマンドを実行します。
   - 署名付きインデックス入りのオフラインバンドル: `./setup.sh --from "$BUNDLE" --model <family> --quant <quant> --model-dir "$MODEL_DIR"`。
   - オンラインの署名済みセットアップ: `./setup.sh` (対話型ウィザード) または `./setup.sh --index <signed-release-index-url> --model <family> --quant <quant> --model-dir "$MODEL_DIR"`。
   セットアップ完了後、別コマンドで `./maya.sh launch` を実行して `http://127.0.0.1:8080` を開きます。Ctrl+C で停止し、`./maya.sh launch` で再起動できます (署名済みランタイム導入後は `./setup.sh --model <family> --quant <quant> --model-dir "$MODEL_DIR"` で追加モデルをリンクできます)。

- **Windows:** `START-MAYA.bat setup ...` のあと `START-MAYA.bat launch` (または `MayaEngine-Setup-2.0.0-win-x64.exe`) - [docs/WINDOWS.md](docs/WINDOWS.md) を参照。
- **AMD:** [docs/AMD_MAYA.md](docs/AMD_MAYA.md)。
- **Apple Silicon の Mac (レガシー `v1.2.48` 専用、`v2.0.0` で終了):** macOS Metal は `v2.0.0` に含まれません。従来の実験的な GLM-5.3-Flash Metal ビルドを使うには `v1.2.48` をチェックアウト (`git checkout v1.2.48`) し、`./maya.sh --backend metal` を実行してください - [docs/LEGACY_MODELS.md](docs/LEGACY_MODELS.md) と [docs/METAL.md](docs/METAL.md) を参照。
- **Intel Arc (プレビュー):** 単体の Arc カード (A シリーズまたは B シリーズ、VRAM 8 GB 以上) で Inkling 2 Mini、Qwen4-35B-A3B、Mistral 5 Nano、および実験的に GLM-5.3-Flash · Maya-XS、Hy4-Flash · Maya-XS、DeepSeek V4.1 1214 · Maya-XS / Maya-S が Windows または WSL2 上の Linux で動きます。ビルド済みの `sycl` パックは Windows 専用です (`--backend sycl` または自動検出)。Linux と WSL2 ではソースからビルドします。ソースビルドやレガシー `v1.2.48` (`--engine legacy --backend intel`) には Intel oneAPI DPC++/C++ コンパイラと任意の oneMKL が必要です。内蔵 Intel グラフィックスは非対応です - [docs/INTEL_ARC.md](docs/INTEL_ARC.md) を参照。
- **更新 (`v2.0.0` 署名済み CLI アップデーター):** `v2.0.0` の更新は CLI から行います (ブラウザの **Settings › Server Updates** ボタンは `v2.0.0` では無効 / CLI 専用です):
  - 署名済みオンライン更新: `./maya.sh update --index <signed-index-url-or-path>` (Windows: `START-MAYA.bat update --index <url-or-path>`)。
  - 前の v2 リリースが残っている場合のロールバック: `./maya.sh update --rollback` (Windows: `START-MAYA.bat update --rollback`)。
  - 署名付きインデックス入りのオフラインバンドル: `./setup.sh --from <bundle.zip>` (Windows: `START-MAYA.bat setup --from <bundle.zip>`)。
  - サポート対象のローカルモデルは、必要なファイルがすべて揃っていれば再利用できます。(レガシー `v1.2.48` / `--engine legacy` のみ: **Settings › About and updates** または `git pull` のあと `./setup.sh`。)
- **既存のローカルモデルファイル:** `v2.0.0` では `./setup.sh` または `./maya.sh install` に `--model-dir /path/to/folder` を渡すことで、コピーや再ダウンロードなしに重みをリンクできます。(レガシー `v1.2.48` / `--engine legacy` 専用: `./maya.sh --import-model FOLDER`、別ドライブは `--copy`。)
- **すべてのオプション** (GPU、コンテキスト、すでにお持ちのモデルフォルダ、リモートアクセスなど): [docs/SETUP.md](docs/SETUP.md)。

> **起動には数分かかります:** エンジンはエキスパート階層のために空き RAM のほとんど (約 6 GB を残して全部) を固定するため、Maya の実行中はほかのプログラムが使える RAM が少なくなります。

## <a name="something-went-wrong"></a>うまく動かないときは

`v2.0.0` では **`./maya.sh --probe`** または **`./maya.sh --bench-export maya-report.json`** (Windows: `START-MAYA.bat --probe` / `--bench-export maya-report.json`) でサニタイズ済みの環境情報を出力できます。レガシー `v1.2.48` (`--engine legacy`) では `./maya.sh --report` (`START-MAYA.bat --report`) で `maya-report.txt` を作成します。出力を [GitHub の issue](https://github.com/mw00/MayaEngine/issues) に添付してください。自動で送信されることはありません。エンジン自身のログは Maya フォルダの `maya-<model>.log` です。

- **ビルドが止まる** (ソースビルド時またはレガシー `v1.2.48`; "nvcc ... cannot build for these GPUs"、"unsupported GNU version"、`cuda_profiler_api.h` / `nvtx3/nvToolsExt.h` が見つからない): それぞれの対処法は [docs/SETUP.md](docs/SETUP.md#if-the-build-fails) にあります。
- **遅く、SSD がずっとビジー:** エキスパート用の空き RAM が足りません。プログラムを閉じるか、RAM を増やしてください。
- **Windows: 回答が突然数倍遅くなる:** カードがいっぱいで、Windows が GPU メモリを RAM に移しています。**Models** 設定で VRAM 予約量を増やしてください (レガシー `v1.2.48` / `--engine legacy`: `START-MAYA.bat --setup --vram-reserve-mib 2048`、[エキスパートプールのサイズ](docs/SETTINGS.md#the-expert-pools-size))。
- **Windows の Strix Halo / Gorgon Halo: ほかのプログラムのメモリが足りなくなる、またはセットアップがページファイルについて警告する:** セットアップが表示するサイズにページファイルを設定してください ([docs/AMD_MAYA.md](docs/AMD_MAYA.md))。
- **ポート 8080 が使用中:** Maya がすでに動いているか、`--port 8081` (`./maya.sh launch --port 8081` / `./maya.sh serve --port 8081`) でもう 1 つ起動できます。Settings > Port でポートを恒久的に変更できます。

## <a name="support"></a>サポート

Project Maya は無料のオープンソースです。すべてのリリースは、公開前に私たち自身の NVIDIA / AMD マシンでテストしています (Mac 対応はこれまでのところ GitHub の仮想 Mac のみ)。スポンサーシップは、そのテスト用ハードウェア (現在の目標: 実機の Mac と新しい GPU のために月額スポンサー 50 人。Maya をより多くのハードウェアで快適に動かすため)、新しい量子化とモデルの制作、そして修正の迅速化に使われます。Maya がクラウドの請求を減らしてくれているなら、その一部をスポンサーとして還元することを検討してください。ありがとうございます!

<p align="center"><a href="https://github.com/sponsors/mw00"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-ea4aaa?logo=githubsponsors&logoColor=white&style=for-the-badge" alt="Sponsor on GitHub" height="40"></a>
<a href="https://buymeacoffee.com/peasantsmith"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=black&style=for-the-badge" alt="Buy Me A Coffee" height="32"></a><br>
<b>Maya は誰でも無料で使えるオープンなプロジェクトです。スポンサーになっていただくと、それを続ける力になり、各リリースをテストするハードウェアの費用になります。ありがとうございます!</b></p>
<p align="center">
<img src="https://cdn.simpleicons.org/dash/008DE4" alt="Dash" title="Dash" height="20" align="top"> <code>Xqp3JtJhCoRvGt8TXpyvS9qvukFGp5EPqd</code><br>
<img src="https://cdn.simpleicons.org/bitcoin/F7931A" alt="Bitcoin" title="Bitcoin" height="20" align="top"> <code>3BCPYKcCSm4VdjUiRPbxGatqCP9h3bo61f</code><br>
<img src="https://cdn.simpleicons.org/ethereum/627EEA" alt="Ethereum" title="Ethereum" height="20" align="top"> <code>0xE083E8e8eAb2E899F84c4488A0B6a8e522841Cc2</code>
</p>

オンデマンド量子化やカスタム MayaEngine ビルドなどのオプション有償サービスについては [mayaengine.dev/services](https://mayaengine.dev/services) をご覧ください。

速度レポート、バグ報告、プルリクエストを歓迎します。何が最も助けになるかは [CONTRIBUTING.md](CONTRIBUTING.md) をご覧ください。

## <a name="credits-and-license"></a>クレジットとライセンス

- **人々:** Project Maya は Peasant Smith ([@mw00](https://github.com/mw00)、[X](https://x.com/PeasantSmith)) が作成・主導しており、プロジェクト、その名前、Maya のモデルを所有しています。[@needmorevram](https://github.com/needmorevram) ([X](https://x.com/needmorevram)) は共同メンテナーで、DFlash2 ドラフト、EXL3 サポート、KV ストリーミング、会話チェックポイント、レイヤー分割探索、エキスパートプロファイル、CPU エキスパートカーネル、そして DeepSeek の 3.5 ビット EXL3 オプション、4 / 8 GPU のテンソル並列、スレッド化されたエキスパートキャッシュのスワップ (#276) といった主要機能に貢献しました。コードや速度レポートを送ってくださったすべての方にも感謝します ([コントリビューター](https://github.com/mw00/MayaEngine/graphs/contributors))。
- **[ggml / llama.cpp](https://github.com/ggml-org/llama.cpp) をベースにしています** (MIT License、Copyright (c) 2023-2026 The ggml authors): 量子化フォーマット、CPU のドット積、プロンプト処理の MMQ カーネルは、固定したコミットからビルドされています (`third_party/ggml/LICENSE`)。
- **EXL3 サポート**は [exllamav3](https://github.com/turboderp-org/exllamav3) のフォーマット、コードブック、CPU エキスパートカーネル、タイルのテンソルコアデコードに準拠しています (MIT License、Copyright (c) 2025 Turboderp; `third_party/exllamav3/LICENSE`)。**DFlash2 ドラフターのフォワード**は [beellama.cpp](https://github.com/Anbeeld/beellama.cpp) のものに準拠しています (MIT License、Copyright (c) 2023-2026 The ggml authors、Anbeeld; `third_party/beellama.cpp/LICENSE`)。
- モデル: [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) は zai-org 製 (MIT); Maya の量子化と画像エンコーダーのファイルは zai-org の公開された重みから作られ、そのライセンスを引き継ぎます。[Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) は Mistral AI 製 (Mistral 5 Ecosystem Open-Weight License); Maya の量子化と画像ファイルは Mistral AI の公開された重みから作られ、そのライセンスを引き継ぎます。[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) は DeepSeek 製 (MIT); Maya の量子化、その n-gram テーブル、ドラフター、ビジョンタワーは DeepSeek の公開された重みから作られ、そのライセンスを引き継ぎます; その他の 1214 の GGUF オプションは [unsloth のもの](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) です。[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) は DeepSeek 製 (MIT); Maya の量子化、Engram テーブル、ドラフターは DeepSeek の公開された重みから作られ、そのライセンスを引き継ぎます; ビジョンタワーは DeepSeek のチェックポイント由来で、GGUF オプションは [unsloth の GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF)、EXL3 オプションは turboderp のもの ([2.25 bpw](https://huggingface.co/turboderp/DeepSeek-V4.1-Flash-1017-exl3/tree/2.25bpw)) と LibertAIDAI のもの ([2.9](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw)、[3.5 bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw)) です。オプションの DFlash2 ドラフター ([GLM-5.3-Flash-DFlash2-GGUF](https://huggingface.co/Anbeeld/GLM-5.3-Flash-DFlash2-GGUF)、Anbeeld 製) は CC BY-NC-ND 4.0 で、非商用利用のみ、選んだときにだけダウンロードされます。
- ダッシュボードのフォント: Outfit (SIL Open Font License 1.1、`maya_app/web/fonts/OFL.txt`); アイコン: [Lucide](https://lucide.dev) (ISC License、`maya_app/web/LICENSE.lucide.txt`); UI ライブラリ: [Preact](https://preactjs.com) (MIT License) と [htm](https://github.com/developit/htm) (Apache License 2.0)。いずれも告知付きで `maya_app/web/preact.js` に同梱されています。
- **ライセンス構成:** **MayaEngine (`maya-core/`, `models/`)** は **[Apache License, Version 2.0](maya-core/LICENSE)** (`Apache-2.0`) と [NOTICE](NOTICE)、[TRADEMARKS.md](TRADEMARKS.md) で提供されます。アプリ (`maya_app/`)、公開 C ABI SDK ヘッダ (`maya_gpu.h` を除く)、Web UI、パッケージングおよび一般ツールは **[MIT License](LICENSE)** です。詳細は [LICENSES.md](LICENSES.md) を参照してください。

---

*この翻訳は参考用です。英語版の [README.md](README.md) が正本で、こちらより新しい場合があります。*
