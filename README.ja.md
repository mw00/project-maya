<p align="center"><a href="README.md">English</a> | 日本語 | <a href="README.zh-CN.md">简体中文</a> | <a href="README.pt-BR.md">Português</a></p>

<p align="center"><img src="assets/maya-logo.png" width="128" alt="Maya logo"></p>

<h1 align="center">Project Maya</h1>

<p align="center"><b>大規模言語モデルを自分のハードウェアで動かす。</b><br>
ブラウザでチャットしたり、OpenAI および Anthropic 互換 API 経由でツールに接続できます。<br>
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

<p align="center">作成・主導: <b>Peasant Smith</b> (<a href="https://github.com/mw00">@mw00</a>)、共同メンテナー: <b><a href="https://github.com/needmorevram">@needmorevram</a></b></p>

<p align="center"><a href="https://github.com/sponsors/mw00"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-ea4aaa?logo=githubsponsors&logoColor=white&style=for-the-badge" alt="Sponsor on GitHub" height="40"></a>
<a href="https://buymeacoffee.com/peasantsmith"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=black&style=for-the-badge" alt="Buy Me A Coffee" height="32"></a><br>
<sub>Project Maya は無料です。お使いの PC で快適に動くなら、スポンサーになっていただくと、テスト用ハードウェアと開発の費用になります。</sub></p>

Maya はローカルで推論を実行します。モデルに応じて GPU メモリ、システム RAM、高速な NVMe SSD を使用でき、NVIDIA (GPU 1〜16 枚)、AMD、Intel Arc (プレビュー)、Windows、実験的な Apple Silicon に対応しています。リモートクライアントや任意の外部ツールを使うと、データが PC の外に送信される場合があります。

- **高速:** ユーザー実測で GLM-5.3-Flash が RTX PRO 6000 1 枚で 81 トークン/秒、RTX 5090 2 枚 + 48 GB RTX 4090 (DFlash2 使用) で 148.6 トークン/秒を記録しています。[構成一覧を見る](#どれくらい速い)。
- **元のモデルに近い品質:** Maya 独自の GLM-5.3-Flash 量子化は FP8 モデルのゼロショット精度の 97.7-99.2% を保ちます。DeepSeek V4.1 (1017) · Maya-S は元のモデルと同じ次トークンを 92.6% の確率で選び、MiniMax M3.1 · Maya-S は 87.6% (カテゴリ平均) です。
- **API とツール:** ツール呼び出しに対応した OpenAI / Anthropic 互換 API で、コーディングエージェントにすぐ使えます。
- **複数リクエストの同時処理:** 対応構成では最大 8 件を同時に処理できます。[オプションを確認する](docs/FLAGS.md)。
- **すべて同梱の UI:** ブラウザ上のチャット、ライブモニター、思考レベル、Models ページ、Turbo ボタン、ワンコマンドのセットアップ (機能はモデルとバックエンドによって異なります)。

Qwen4 と Mistral 5 Nano のエンジンには **Project Maya Attribution License 1.0** ([LICENSES.md](LICENSES.md)) が適用されます。

*Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya*

*Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya*

## クイックスタート

Linux では下のコマンドを実行してください。Windows ではリポジトリをクローンし、プロジェクトフォルダから `START-MAYA.bat` を実行します。セットアップはモデルファイルのダウンロード前に確認を求めます。サーバーの準備ができたら `http://127.0.0.1:8080` を開いてください。

```sh
git clone https://github.com/mw00/project-maya.git && cd project-maya
./setup.sh
```

詳しくは[インストール](#インストール) · すべてのドキュメント: [docs/README.md](docs/README.md)

## <a name="the-models"></a><a name="deepseek-v41-flash-1017-new"></a><a name="minimax-m31-flash-new"></a>モデルを選ぶ

用意されている場合は Maya 独自のファイルから始めるのがおすすめです。セットアップが PC に合ったサイズを推奨します。XS、S、M、L が一般的な階層で、FITQ などのファイルは異なる名前を使います。

サイズには必須の n-gram テーブルが含まれます。ビジョンファイルやドラフター用に余分な空き容量を確保してください。コンテキスト長の上限はハードウェアに依存します。

[PC に収まるモデルを確認する](https://mayaengine.dev/planner/) (一部モデル対象)、または [RAM と VRAM](docs/MEMORY.md) と[モデル詳細](docs/MODELS.md)を参照してください。特定のファイルを選ぶには `./setup.sh --setup --model glm-maya-s24` のように実行します。

<details><summary><b>DeepSeek-V4.1-Flash-1214</b> · 748 B · 283 GB から · 最大 1M · 画像対応</summary>

[deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · NVIDIA、AMD、Intel Arc (プレビュー、XS/S のみ)。サイズには NVMe に置かれる Engram (n-gram) テーブルを含みます。

| 量子化とセットアップ ID | サイズ | 備考 |
| --- | ---: | --- |
| **[Maya-XS](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF)** (推奨) · `deepseek-1214-maya-xs` | 283 GB | 約 121 GB 常駐 (RAM + VRAM 約 128 GB 推奨); Intel Arc プレビュー対応 |
| **[Maya-S](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF)** · `deepseek-1214-maya-s` | 316 GB | 約 154 GB 常駐 (RAM + VRAM 約 192 GB 推奨); Intel Arc プレビュー対応 |
| **[Maya-M](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF)** · `deepseek-1214-maya-m` | 338 GB | 約 177 GB 常駐 (RAM + VRAM 約 224 GB 推奨) |
| Unsloth `UD-Q4_K_XL` / `UD-Q8_K_XL` | 459-467 GB | `deepseek-1214-ud-q4_k_xl`, `deepseek-1214-ud-q8_k_xl` (Maya のテーブル、ドラフター、ビジョン付き) |

セットアップには LibertAIDAI の EXL3 量子化 (`deepseek-1214-exl3-2.9bpw`, `deepseek-1214-exl3-3.5bpw`) もあります。詳細: [docs/MODELS.md](docs/MODELS.md)、[docs/INTEL_ARC.md](docs/INTEL_ARC.md)。

</details>

<details><summary><b>DeepSeek-V4.1-Flash-1017</b> · 748 B · 277 GB から · 最大 1M · 画像対応</summary>

[deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) · NVIDIA と AMD。サイズには NVMe に置かれる Engram (n-gram) テーブルを含みます。

| 量子化とセットアップ ID | サイズ | 備考 |
| --- | ---: | --- |
| **Maya-S** · `deepseek-maya-s` | 340 GB | RAM + VRAM 224 GB 推奨; 小さな環境では NVMe からエキスパートを読めます |
| **Maya-XS (v2)** · `deepseek-maya-xs` | 277 GB | RAM + VRAM 128 GB 推奨 |

セットアップには turboderp の EXL3 2.25 bpw (`--model DeepSeek-V4.1-Flash-1017 --ds4-quant exl3-2.25`) もあります。詳細: [docs/MODELS.md](docs/MODELS.md)。

</details>

<details><summary><b>GLM-5.3</b> · 744 B · 170.0 GB から · 最大 1M · テキストのみ</summary>

[zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) · アクティブ 40 B · NVIDIA (V100 以降) と AMD ([詳細](docs/GLM53.md))。

| 量子化とセットアップ ID | サイズ | 備考 |
| --- | ---: | --- |
| **[Maya-XS](https://huggingface.co/peasantsmith/GLM-5.3-Maya-GGUF)** (推奨) · `glm-5.3-maya-xs` | 170.0 GB | 192 GB のメモリプール (VRAM + RAM) にモデル全体が収まる |
| Unsloth `UD-IQ2_M` · `GLM-5.3-UD-IQ2_M` | 238.6 GB | 最大クラスのメモリプール向け; オリジナルにより近い |

</details>

<details><summary><b>Inkling 2 Small</b> · 594 B · 129.7 GB から · 最大 1M · 画像対応</summary>

[thinkingmachines/Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) · アクティブ ~17 B · Linux 上の NVIDIA GPU 最大 8 枚 (Windows は 1 枚)、AMD Radeon (12 GB 以上)、または Linux 上の Ryzen AI Max 192 GB。MTP ドラフター用に約 3.4 GB の空きを確保してください ([docs/INKLING2.md](docs/INKLING2.md))。

| 量子化とセットアップ ID | サイズ | 備考 |
| --- | ---: | --- |
| **[IQ2_XXS-mix](https://huggingface.co/peasantsmith/Inkling-2-Small-GGUF)** (収まる場合に推奨) · `inkling-2-small-iq2_xxs-mix` | 150 GB | 約 143 GB 常駐 (RAM + VRAM 約 160 GB 推奨) |
| **[IQ1_S-mix](https://huggingface.co/peasantsmith/Inkling-2-Small-GGUF)** · `inkling-2-small-iq1_s-mix` | 129.7 GB | RAM + VRAM 約 140 GB 推奨; 同じドラフターと画像対応 |

</details>

<details><summary><b>MiniMax-M3.1-Flash</b> · 428 B · 93 GB から · 最大 1M · 画像対応</summary>

[MiniMaxAI/MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash) · アクティブ 23 B · NVIDIA と AMD (実験的な手動 [Metal](docs/METAL.md) ビルドは別)。ビジョンとドラフター用に約 4 GB を確保してください。

| 量子化とセットアップ ID | サイズ | 備考 |
| --- | ---: | --- |
| **Maya-XS** (推奨) · `minimax-maya-xs` | 93 GB | RAM + VRAM 128 GB 推奨 |
| **Maya-S** (推奨) · `minimax-maya-s` | 122 GB | RAM + VRAM 160 GB 推奨; 元のモデルにより近い |

セットアップには Mia-AiLab の EXL3 (`--model MiniMax-M3.1-Flash --mm3-quant exl3`, 197 GB) もあります。非常に大きなマシンでは EXL3 が優先される場合があります。詳細: [docs/MODELS.md](docs/MODELS.md)。

</details>

<details><summary><b>GLM-5.3-Flash</b> · 321 B · 73.4 GB から · 最大 1M · 画像対応</summary>

[zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) · アクティブ 18 B · NVIDIA (V100 / RTX 20 以降)、AMD、Windows、Intel Arc (プレビュー、XS のみ、テキストのみ)、Apple Silicon (実験的)。

| 量子化とセットアップ ID | サイズ | 備考 |
| --- | ---: | --- |
| **Maya-S** (推奨) · `glm-maya-s` | 96.5 GB | 小さめのメモリプール (RAM + VRAM) |
| **Maya-S24** · `glm-maya-s24` | 94.7 GB | 24 GB 以下のカード: 約 1.5 GB 多くエキスパートを VRAM に配置 |
| **Maya-XS** · `glm-maya-xs` | 73.4 GB | RAM 64 GB + 24 GB カード、128K コンテキスト; Intel Arc プレビュー (テキストのみ) |
| **Maya-M** · `glm-maya-m` | 116 GB | より大きなメモリプール; ツール呼び出しとフロントエンドのコード向け |
| **Maya-M-Derisked** · `glm-maya-m-derisked` | 116 GB | [Blackfrost_AI](https://x.com/Blackfrost_AI) による重み編集入りの Maya-M; 実験的 |
| **Maya-L** · `glm-maya-l` | 156.3 GB | 最大クラスのメモリプール; 元のモデルに最も近い |

セットアップには turboderp の EXL3 量子化 (`EXL3-3.05bpw`, `EXL3-4.05bpw`) もあります。詳細: [docs/MODELS.md](docs/MODELS.md)。

</details>

<details><summary><b>Hy4-Flash</b> · 220 B · 108.2 GB から · 最大 1M · 画像対応</summary>

[tencent/Hy4-flash](https://huggingface.co/tencent/Hy4-flash) · NVIDIA と AMD で画像対応 (Windows 上の AMD は実験的)。Intel Arc プレビューはテキストのみ。すべてのサイズで NVMe 上の共通の 63.4 GB n-gram テーブルを使用します。

| 量子化とセットアップ ID | サイズ | 備考 |
| --- | ---: | --- |
| **Maya-XS** · `hy4-flash-maya-xs` | 108.2 GB (44.8 + テーブル) | RAM + VRAM 約 56-64 GB (8 GB 以上のカード) |
| **Maya-S** · `hy4-flash-maya-s` | 116.4 GB (53.0 + テーブル) | RAM + VRAM 約 68-80 GB (12 GB 以上のカード) |
| **Maya-M** · `hy4-flash-maya-m` | 131.8 GB (68.4 + テーブル) | RAM + VRAM 約 80-96 GB (12 GB 以上のカード) |
| **Maya-L** · `hy4-flash-maya-l` | 152.9 GB (89.5 + テーブル) | RAM + VRAM 約 104-128 GB (12 GB 以上のカード) |

セットアップには NVIDIA RTX 30 / A100 以降の Linux 向け MTP ドラフト対応 Tencent 公式 Q4_K_M (AngelSlim GGUF) もあります (`./maya.sh --setup --model hy4-flash-q4_k_m`、[設定](docs/SETTINGS.md#hy4-flash))。

</details>

<details><summary><b>Qwen-3.8-Flash-Next</b> · 180 B · 80 GB から · 最大 256K · 画像対応</summary>

NVIDIA と AMD。[設定](docs/SETTINGS.md#qwen-38-flash-next-cyber-frost)

| 量子化とセットアップ ID | サイズ | 推奨 RAM + VRAM |
| --- | ---: | ---: |
| **CYBER-FROST Q5_K_M** (推奨ファインチューン) · `cyber-frost` | 113 GB | 96 GB |
| Unsloth `UD-IQ2_XS` (ベースモデル) · `qwen-ud-iq2_xs` | 80 GB | 64 GB |

</details>

<details><summary><b>Ling-3.2-air</b> · 128 B · 36.9 GB から · 最大 256K · 画像対応</summary>

[inclusionAI/Ling-3.2-air](https://huggingface.co/inclusionAI/Ling-3.2-air) · 1 層 512 エキスパート (アクティブ 8) · 思考オン/オフ、ツール呼び出し、MTP ドラフト · NVIDIA (V100 / RTX 20 以降、Linux/Windows)、Linux 上の AMD RDNA 2/3/3.5/4 または Ryzen AI Max ([docs/LING.md](docs/LING.md))。

| 量子化とセットアップ ID | サイズ | 備考 |
| --- | ---: | --- |
| **[Maya-S](https://huggingface.co/peasantsmith/Ling-3.2-air-Maya-GGUF)** · `ling-3.2-air-maya-s` | 36.9 GB | 256K で RAM + VRAM 48 GB 推奨 (収まらないエキスパートは CPU で実行) |
| **Maya-M** · `ling-3.2-air-maya-m` | 46.0 GB | 256K で RAM + VRAM 56 GB 推奨 |
| **Maya-L** · `ling-3.2-air-maya-l` | 59.2 GB | 256K で RAM + VRAM 68 GB 推奨; 元のモデルに最も近い |

</details>

<details><summary><b>Mistral 5 Nano</b> · 95 B · 28.4 GB から · 最大 1M · 画像対応</summary>

[mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · アクティブ 7 B · 内蔵 MTP ドラフター、オンデマンド画像、オプトイン拒否アブレーション · NVIDIA、AMD、Intel Arc (Windows と Linux)。

| 量子化とセットアップ ID | サイズ | 備考 |
| --- | ---: | --- |
| **[Maya-L](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF)** (ロスレス、収まる場合に推奨) · `nemochonk-maya-l` | 60.0 GB (+ 3.3 GB 画像) | 元の重み: 32 GB GPU 2-3 枚、96-192 GB Halo、24 GB Radeon + RAM、または Intel Arc (12 GB + RAM/SSD) |
| **[Maya-M](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF)** (IQ3_S) · `nemochonk-maya-m` | 45.9 GB (+ 3.3 GB 画像) | RAM + VRAM 約 56-64 GB、24-32 GB GPU 2 枚、または 64-96 GB APU (Maya-L 比 KL 0.0197) |
| **[Maya-S](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF)** (IQ2_M) · `nemochonk-maya-s` | 38.6 GB (+ 3.3 GB 画像) | RAM + VRAM 約 48-56 GB (Maya-L 比 KL 0.0444) |
| **[Maya-XS](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF)** (IQ2_XXS、8 GB GPU 向け) · `nemochonk-maya-xs` | 28.4 GB (+ 3.3 GB 画像) | RAM + VRAM 約 40 GB 推奨 (8 GB GPU + 32 GB RAM; 空き RAM 20 GB 以上で 8 GB + 24 GB でも動作; Maya-L 比 KL 0.1172) |

</details>

<details><summary><b>Qwen4-35B-A3B</b> · 35 B · 21.3 GB から · 最大 1M · 画像対応</summary>

[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) · アクティブ 3 B · NVIDIA、AMD (Linux)、Intel Arc (プレビュー、テキストのみ)、CPU · MTP および n-gram ドラフト · マルチ GPU レイヤー分割。

| 量子化とセットアップ ID | サイズ | 備考 |
| --- | ---: | --- |
| **[FITQ 4.0 bpw](https://huggingface.co/peasantsmith/Qwen4-35B-A3B-FITQ)** (推奨) · `qwen4-fitq-4.0bpw` | 30.2 GB (10.6 GB テーブル込み) | ドラフター付きの単一ファイル; テーブルをホスト側に置けば 24 GB GPU に収まる ([docs/qwen4moe/FITQ.md](docs/qwen4moe/FITQ.md)) |
| [Unsloth GGUFs](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · 例: `qwen4-ud-q4_k_xl` | 21.3 GB から 62.3 GB | `UD-IQ1_S` から `UD-Q8_K_XL` まで 22 種類 (`UD-Q4_K_XL` は 36.2 GB) |
| [ISTA-DASLab GSQ-RCO GGUFs](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · 例: `qwen4-gsq-rco-iq2_s` | 35.2-38.4 GB (21.8 GB テーブル込み) | `GSQ-RCO-IQ2_S`, `Q2_K_XL`, `IQ3_XXS`, `IQ3_S` と Maya の Q8_0 n-gram テーブルの組み合わせ |

</details>

<details><summary><b>Inkling 2 Mini</b> · 26 B · 17.6 GB · 最大 1M · 画像対応</summary>

[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · NVIDIA (V100 / RTX 20 以降、8 GB 以上、最大 8 枚)、Linux 上の AMD Radeon (12 GB 以上) と Halo、Intel Arc (プレビュー、テキストのみ) ([docs/INKLING2.md](docs/INKLING2.md))。

| 量子化とセットアップ ID | サイズ | 備考 |
| --- | ---: | --- |
| **[Maya-L](https://huggingface.co/peasantsmith/Inkling-2-Mini-Maya-GGUF)** (推奨) · `inkling-2-mini-maya-l` | 17.6 GB | 8 GB 以上のカード (収まらないエキスパートは RAM); コンテキスト次第で 24 GB 以上なら全体を VRAM に配置 |
| Unsloth `UD-Q4_K_XL` · `inkling-2-mini-ud-q4_k_xl` | 17.6 GB | v1.1.82 より前の既存インストールはそのまま維持; 名前で選択可能 |

</details>

## 品質

各モデルの公開された重みから元のモデルと比較して測定しています (詳細は各 [Hugging Face](https://huggingface.co/peasantsmith) モデルカード):

- **DeepSeek V4.1 (1017) · Maya-S:** 元のモデルと同じ次トークンを 92.6% の確率で選択。
- **MiniMax M3.1 · Maya-S:** 87.6% の次トークン一致 (カテゴリ平均)。
- **GLM-5.3-Flash · Maya 量子化:** FP8 モデルのゼロショット精度の 97.7-99.2%; 83-90% の次トークン一致 (Maya-L: 99.2%、90%) - [MAYA-S](bench/results/MAYA-S.md), [MAYA-S24](bench/results/MAYA-S24.md), [MAYA-M](bench/results/MAYA-M.md), [MAYA-L](bench/results/MAYA-L.md)。
- **Hy4-Flash · Maya 量子化:** 88.5% (Maya-XS) から 96.6% (Maya-L) の次トークン一致; KL ダイバージェンス 0.16 から 0.012 - [モデルカード](https://huggingface.co/peasantsmith/Hy4-Flash-Maya-GGUF)。
- **Ling-3.2-air · Maya 量子化:** 88.1% (Maya-S)、91.1% (Maya-M)、93.8% (Maya-L) の次トークン一致。
- **Mistral 5 Nano · Maya 量子化:** Maya-L は元の重みをそのまま保持; Maya-L 比の KL ダイバージェンスは 0.0197 (Maya-M)、0.0444 (Maya-S)、0.1172 (Maya-XS) - [モデルカード](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF)。

## どれくらい速い?

ユーザーとメンテナーが実機で測定した結果です。標準ベンチマークは 256 トークンの回答を 3 回、および 2K / 8K のプロンプト読み込みを計測します。表は特記がない限り 8K の値です。結果はコンテキスト、ドラフト、同時実行数、ローカル変更によって変わります。

結果を共有するには `./maya.sh --bench` を実行したあと `./maya.sh --report` を実行し、レポートを確認してから [GitHub の issue](https://github.com/mw00/project-maya/issues) に添付してください。

[GPU・モデル・量子化で速度結果を絞り込む](https://mayaengine.dev/benchmarks/)。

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
| **RX 7900 XTX 24 GB** (gfx1100, PCIe 4.0 x16), Core i7-14700KF, 63 GB RAM, ROCm 10.2 | Maya-XS, 64K context, DSpark | 18.4 tokens/s | 395 tokens/s (146 at 2K) | v1.1.46 | @Cayaf89 ([#757](https://github.com/mw00/project-maya/issues/757)) |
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

<details><summary><b>Inkling 2 Mini の速度ベンチマーク</b></summary>

| マシン | モデル | デコード (回答の書き出し) | プリフィル (プロンプトの読み込み) | リリース | 報告者 |
| --- | --- | ---: | ---: | --- | --- |
| **RX 7900 XTX 24 GB** (gfx1100), Ryzen 7 7800X3D, 32 GB RAM | unsloth UD-Q4_K_XL, 128K context | 109.1 tokens/s | 2267 tokens/s | v1.1.74 | @lazm0 (#1116) |

</details>

## 使い方

- **ブラウザ UI:** チャット、ライブ **Monitor**、**Settings** (コンテキスト、ポート、思考レベル/予算、節約額の単価)、モデルのダウンロード・読み込み・設定・削除ができる **Models** ページ。
- **Turbo とループガード:** ワンクリックの **Turbo** は品質を少し犠牲にして最速設定に切り替えます (オフにすると元の設定に戻ります)。ループガードは対応環境でデフォルト有効です。
- **Saved:** サイドバーで推定 API 節約額を `token-savings.json` に記録します (**Settings › Savings** で編集可能)。
- **API とエージェント:** OpenAI (`/v1`)、Anthropic (`/v1/messages`、例: `ANTHROPIC_BASE_URL=http://127.0.0.1:8080`)、Responses (`/v1/responses`、[docs/RESPONSES.md](docs/RESPONSES.md))、Model API (`/api/tags`、`/api/chat`、`/api/pull` など)。ストリーミングのツール呼び出し、`"return_progress": true`、`"cors_origins"` ([docs/SETUP.md](docs/SETUP.md#web-pages-on-another-address)) に対応。
- **画像、ファイル、MCP:** チャットや API に画像、動画 (対応モデル)、PDF、Office/テキスト文書を添付できます。任意の `poppler-utils` を入れると PDF 解析が向上します。GLM-5.3 はテキストのみ。Intel Arc プレビューは DeepSeek 1214 で画像に対応 (Arc 上の GLM、Hy4、Qwen4、Inkling 2 Mini はテキストのみ)。MCP サーバーは `"mcp_servers"` で設定します ([serve/mcp.py](serve/mcp.py))。
- **リモートと Docker:** localhost 以外で公開する場合は必ず API キーを設定してください ([docs/SETUP.md](docs/SETUP.md))。公式 Docker イメージはありません; ビルド手順は [docs/DOCKER.md](docs/DOCKER.md) にあります。
- **チューニングとオプション:** `./maya.sh --calibrate` で PC に合わせて調整します (所要時間はモデルとストレージ次第)。<a name="deepseek-engram-prompt-read-ahead"></a><a name="deepseek-conversations-kept"></a><a name="deepseek-loading-the-experts"></a>モデルごとのオプション (DeepSeek Engram の先読み、会話の保持、エキスパートの読み込みを含む): [docs/MODELS.md](docs/MODELS.md) · すべての設定: [docs/SETTINGS.md](docs/SETTINGS.md)。

## CLI フラグと設定リファレンス

<details><summary><b>よく使う <code>./maya.sh</code> フラグ</b> (Windows: <code>START-MAYA.bat</code>)</summary>

| フラグ | 説明 |
| --- | --- |
| `--setup --model <id>` | モデル/量子化をセットアップまたは切り替え (例: `glm-maya-s`, `deepseek-1214-maya-xs`, `nemochonk-maya-l`, `qwen4-fitq-4.0bpw`)。 |
| `--context <N>` | コンテキスト長 (トークン数)。インストール済みモデルの変更には `--setup` と併用。 |
| `--gpu <id>` / `--gpus <0,1,...>` | 1 枚の GPU に固定、または複数 GPU にレイヤー分割 (エンジンの上限に従う)。 |
| `--parallel <1-8>` | GLM-5.3-Flash、DeepSeek V4.1 Flash、MiniMax M3.1 Flash、Hy4-Flash、Qwen4、Mistral 5 Nano、および対応する単一 GPU の Inkling 2 Mini 構成で同時リクエストを処理。 |
| `--kv` | Mistral 5 Nano は `auto`、`f16`、`q8` を指定可能。Qwen4 は `--qwen4moe-kv` で `f16` または `q8` を指定。 |
| `--vram-reserve-mib <N>` | ドライバーとデスクトップ用に各 GPU で空けておく VRAM (Windows で VRAM が RAM に溢れる場合は例: `2048`)。 |
| `--drafting` | `measure` でドラフト速度を測定、または `on` / `off` で直接指定。Hy4 では `mtp` と `dfly2` も指定可能。 |
| `--host 0.0.0.0 --port <N> --api-key <secret>` | API キー認証付きでネットワーク上に公開。 |
| `--env KEY=VALUE` | モデル設定にエンジン環境変数を保存 (複数指定可)。 |
| `--calibrate` / `--bench` / `--report` | CPU/PCIe レーンの調整、標準速度ベンチマークの実行、`maya-report.txt` の書き出し。 |

</details>

[起動コマンドを作る](https://mayaengine.dev/cli/) · [全フラグリファレンス](docs/FLAGS.md) · [環境変数とチューニング](docs/SETTINGS.md)

## 必要なもの

| 要件 | 目安 |
| --- | --- |
| **GPU** | **NVIDIA:** compute capability 7.0 以上 (V100、RTX 20 以降)、1〜16 枚 (Pascal は実験的)。**AMD:** RX 7900 XT/XTX、R9700 / RX 9070、Strix/Gorgon Halo; RX 9060 XT、6700 XT、6800/6900、V620/W6800 は未検証 - [docs/AMD_MAYA.md](docs/AMD_MAYA.md)。**Intel Arc:** 単体 A/B シリーズ、8 GB 以上 (プレビュー) - [docs/INTEL_ARC.md](docs/INTEL_ARC.md)。**CPU フォールバック:** Qwen4-35B-A3B。 |
| **メモリ** | システム RAM 32 GB から始め、お使いのモデルの[推奨 RAM と VRAM](docs/MEMORY.md) を確認してください。共有メモリは 1 回だけ数えます。 |
| **ストレージ** | 高速な NVMe SSD を使ってください (ハードディスクは不可)。モデル、テーブル、任意のビジョン・ドラフト用ファイル、およびビルド分の空き容量が必要です。 |
| **システム** | Linux x86-64 (AVX2 推奨)、Python 3.10+、g++。NVIDIA は CUDA 12.x (RTX 20 以降は CUDA 13)。AMD は ROCm 7。Windows 10/11: [docs/WINDOWS.md](docs/WINDOWS.md)。Intel Arc 以外では WSL2 非対応。 |

セットアップが前提条件を確認し、システム全体には何もインストールせずに修正方法を案内します。

## インストール

[クイックスタート](#クイックスタート)を実行して案内に従ってください (Enter でデフォルトを採用; モデルのダウンロードには `y` または `--download-model` が必要)。初回ビルドの時間はハードウェアとモデルによって異なります。ビルド後は `./setup.sh` でサーバーが起動します。

- **プラットフォーム別ガイド:** [Windows](docs/WINDOWS.md) · [AMD](docs/AMD_MAYA.md) · [Intel Arc (プレビュー)](docs/INTEL_ARC.md) · [Mac Apple Silicon (実験的、GLM-5.3-Flash ガイド)](docs/METAL.md)
- **Intel Arc プレビュー:** Windows または WSL2 上で Inkling 2 Mini、Qwen4-35B-A3B、Mistral 5 Nano、および実験的に GLM-5.3-Flash Maya-XS、Hy4-Flash Maya-XS、DeepSeek V4.1 1214 Maya-XS / Maya-S が動作します (oneAPI + 任意の oneMKL; 内蔵グラフィックスは非対応)。
- **更新:** **Settings › About and updates**、または `git pull && ./setup.sh` (モデルは保持されます)。
- **既存ファイルの取り込み:** `./maya.sh --import-model FOLDER` (別ドライブの元ファイルを残す場合は `--copy`)。
- **すべてのセットアップオプション:** [docs/SETUP.md](docs/SETUP.md)。

> **起動:** 一部のモデルは空き RAM の多くを確保します。起動時間はモデルとストレージに依存します。

## うまく動かないときは

遅い回答やエラーの直後に **`./maya.sh --report`** (Windows: `START-MAYA.bat --report`) を実行してください。`maya-report.txt` を確認してから [GitHub の issue](https://github.com/mw00/project-maya/issues) に添付してください。エンジンのログは `maya-<model>.log` に保存されます。

<details><summary><b>よくある問題と対処法</b></summary>

- **ビルドが止まる** ("nvcc ... cannot build for these GPUs"、"unsupported GNU version"、または `cuda_profiler_api.h` / `nvtx3/nvToolsExt.h` が見つからない): [docs/SETUP.md](docs/SETUP.md#if-the-build-fails)。
- **遅く、SSD がずっとビジー:** エキスパート用の空き RAM が足りません。他のプログラムを閉じるか RAM を増やしてください。
- **Windows: 回答が突然ずっと遅くなる:** GPU メモリが RAM に溢れています。`START-MAYA.bat --setup --vram-reserve-mib 2048` を実行してください ([詳細](docs/SETTINGS.md#the-expert-pools-size))。
- **Windows の Strix / Gorgon Halo でページファイルの警告:** セットアップが表示するサイズにページファイルを設定してください ([docs/AMD_MAYA.md](docs/AMD_MAYA.md))。
- **ダウンロードが止まった:** 開始時と同じセットアップコマンドと `--model` で再開できます。
- **ポート 8080 が使用中:** `--port 8081` を使うか、**Settings › Port** で恒久的に変更してください。

</details>

## サポート ❤️

Maya は無料のオープンソースで、これからもずっとそうです。すでにお持ちのハードウェアで、誰でも最大のオープンモデルを自宅で動かせるようにするために存在しています。スポンサーの皆様のおかげで実現できています:

- **より多くのハードウェアで快適に動作。** すべてのリリースは公開前に私たち自身の NVIDIA および AMD マシンでテストしています。Mac は今のところ GitHub の仮想 Mac でのみテストしています。現在の目標は、実機の Mac と新しい GPU を確保するための月額スポンサー 50 人です。
- **新しいモデルをより早く。** 新しいモデルや量子化のたびに、ビルドと検証に何時間もの GPU 時間が必要です。
- **より迅速な修正。** お使いの構成で問題が起きたときにすぐ対処できます。

自分のマシンで大きなモデルを動かすのを楽しんでいただけたら、少額の月額スポンサーシップが Maya を育て続ける一番の方法です。ありがとうございます!

<p align="center"><a href="https://github.com/sponsors/mw00"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-ea4aaa?logo=githubsponsors&logoColor=white&style=for-the-badge" alt="Sponsor on GitHub" height="40"></a>
<a href="https://buymeacoffee.com/peasantsmith"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=black&style=for-the-badge" alt="Buy Me A Coffee" height="32"></a></p>
<p align="center">
<img src="https://cdn.simpleicons.org/dash/008DE4" alt="Dash" title="Dash" height="20" align="top"> <code>Xqp3JtJhCoRvGt8TXpyvS9qvukFGp5EPqd</code><br>
<img src="https://cdn.simpleicons.org/bitcoin/F7931A" alt="Bitcoin" title="Bitcoin" height="20" align="top"> <code>3BCPYKcCSm4VdjUiRPbxGatqCP9h3bo61f</code><br>
<img src="https://cdn.simpleicons.org/ethereum/627EEA" alt="Ethereum" title="Ethereum" height="20" align="top"> <code>0xE083E8e8eAb2E899F84c4488A0B6a8e522841Cc2</code>
</p>

速度レポート、バグ報告、プルリクエストを歓迎します。何が最も助けになるかは [CONTRIBUTING.md](CONTRIBUTING.md) をご覧ください。

<a name="credits-and-license"></a>
## ライセンスとクレジット

[エンジン規約](LICENSES.md)と[クレジット、サードパーティ告知、モデルライセンス](CREDITS.md)を参照してください。
