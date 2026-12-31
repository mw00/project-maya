# Legacy Models and Retired Engines

Starting with the unified **`maya-core` (`v2.0.0`)** track, Project Maya natively supports six models: **GLM-5.3-Flash**, **DeepSeek-V4.1-Flash-1214 and -1017**, **Hy4.1-Flash / Hy4-Flash**, **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)**, **Qwen4-35B-A3B**, and **Inkling 2 Mini**.

**`v1.2.48`** is the latest release before `v2.0.0` supporting the five retired legacy models and the legacy macOS Metal build. It remains archived permanently on GitHub:

- MayaEngine release: [`v1.2.48`](https://github.com/mw00/MayaEngine/releases/tag/v1.2.48)
- Legacy Project Maya redirect: [`v1.2.48`](https://github.com/mw00/project-maya/releases/tag/v1.2.48)

> **Your files are safe:** Upgrading from `v1.2.x` to `v2.0.0` **never deletes existing model weights or configs**. If you already have weights or `maya-*.json` configs for any retired model on disk, they are left untouched.

## Clone or Roll Back to `v1.2.48`

To make a fresh checkout of `v1.2.48`:

```sh
git clone --branch v1.2.48 https://github.com/mw00/MayaEngine.git
```

To roll back an existing local repository checkout to `v1.2.48`:

```sh
git fetch --tags
git checkout v1.2.48
```

## Packaged-Install Recovery and Rollback

Packaged per-user installations (`maya-engine-2.0.0-linux-x86_64.sh` on Linux and `MayaEngine-Setup-2.0.0-win-x64.exe`
on Windows) keep all `v2.0.0` managed state inside your per-user MayaEngine data root (`<data_dir>`), where the
installed launcher shims set `MAYA_DATA_DIR` so config files live under `<data_dir>/config` (Linux default:
`~/.local/share/maya-engine/config`; Windows default: `%LOCALAPPDATA%\MayaEngine\config`). Ordinary unoverridden
source-checkout runs use the platform config directory (`~/.config/maya-engine` on Linux, `%APPDATA%\MayaEngine` on
Windows). Neither path ever modifies or deletes legacy `v1.2.48` folders, packs, or weights.

1. **Roll back a `v2.0.x` packaged update:**
   ```sh
   maya update --rollback
   ```
   This atomically restores the previously active signed `maya-core` release and backend packs without re-downloading
   model weights.
2. **Recover an interrupted `v1.2.x` -> `v2.0.0` migration:**
   - Before writing managed configs or updating `library.json`, MayaEngine writes a schema-2 migration plan with
     `status: "in_progress"` to `<config_dir>/v2_upgrade_import.json` recording the source root, recorded active
     config, any requested backend filter, and planned target filenames, library IDs, and file identities.
   - If power loss, interruption, or a temporary missing-weight/source failure occurs mid-migration, re-run
     `maya launch` (or `maya.py` from the legacy checkout): the importer resumes both `in_progress` and `failed`
     plans, keeps an unresolved plan pending if its recorded source root is temporarily unavailable or unmounted
     rather than overwriting the marker from another legacy root, matches obligation rows by exact platform
     `config_file` name (case-sensitive on POSIX) and full `(config_file, managed_config, library_id,
     file_identity)` tuple so case-distinct sources never collapse, carries forward every prior planned obligation
     until it reconciles, fails explicitly, or is deliberately superseded, preserves the recorded `active_config`
     even if missing on disk rather than switching to another preset, leaves unowned manual configs and unrelated
     occupied library records untouched, preserves existing library metadata (such as `verified_revisions`,
     `approved_revisions_checked`, custom display names, and `.gguf_file` pointers) during rightful-owner companion
     refreshes while requiring explicit reconciliation if existing revision evidence no longer fits the files, and
     writes `status: "complete"` only after a non-empty reconciled plan and a resolved requested selection succeed
     on disk. If any planned target fails validation, goes missing, or conflicts, or if no supported model could be
     linked, the marker records an explicit non-complete failure status with details rather than marking an empty or
     partial plan complete.
   - When an active legacy preset is retired, fails to link, is explicitly missing, or does not match a requested
     backend, MayaEngine persists a blocked-selection record (`blocked_selection.json`) carrying the refused backend
     and active config path so subsequent unqualified `maya launch` calls do not silently undo the refusal or fall
     through to another preset. Clear the block through a durable outcome: run `maya setup` to select a model
     explicitly, complete a non-dry-run launch with an explicit verified target (`--config <path>` on the `maya.py`
     legacy handoff, or `--model <family>` / `--model-dir <DIR>` / `--quant <id>` on `maya launch`) that loads and
     commits the selection, or repair the refused legacy target on disk (including matching its requested backend).
     Dry-run previews and standby UI inspection leave the persisted refusal active.
   - To re-link a specific local model folder explicitly, run `maya setup --model <family> --model-dir <DIR>` (or pass
     `--from <bundle.zip>` / `--index <signed-index-url>` if the runtime itself was not yet installed).
3. **Return to `v1.2.48` on a packaged machine (for retired models or legacy Metal):**
   - Download the archived `v1.2.48` release package from
     [GitHub Releases (`v1.2.48`)](https://github.com/mw00/MayaEngine/releases/tag/v1.2.48) into a separate folder and
     point it at your untouched local model weights and `maya-*.json` configurations.
   - You can keep `v2.0.0` installed alongside `v1.2.48` because `v2.0.0` stores its managed files in the per-user
     MayaEngine directory rather than modifying the `v1.2.48` folder.

## Retired Models and Legacy Builds

| Retired Model / Build | Legacy Engine Binary / Target | Last Supported Release | Quant Repo & Docs |
| :--- | :--- | :--- | :--- |
| **GLM-5.3 (744B)** | `maya-glm53` / `glm-dsa` | [`v1.2.48`](https://github.com/mw00/MayaEngine/releases/tag/v1.2.48) | [GLM-5.3-Maya-GGUF](https://huggingface.co/peasantsmith/GLM-5.3-Maya-GGUF), [unsloth GGUF](https://huggingface.co/unsloth/GLM-5.3-GGUF), [docs/GLM53.md](https://github.com/mw00/MayaEngine/blob/v1.2.48/docs/GLM53.md) |
| **MiniMax-M3.1-Flash** | `maya-mm3` | [`v1.2.48`](https://github.com/mw00/MayaEngine/releases/tag/v1.2.48) | [MiniMax-M3.1-Flash-Maya-GGUF](https://huggingface.co/peasantsmith/MiniMax-M3.1-Flash-Maya-GGUF), [upstream](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash) |
| **Ling-3.2-Air** | `maya-ling` | [`v1.2.48`](https://github.com/mw00/MayaEngine/releases/tag/v1.2.48) | [Ling-3.2-air-Maya-GGUF](https://huggingface.co/peasantsmith/Ling-3.2-air-Maya-GGUF), [upstream](https://huggingface.co/inclusionAI/Ling-3.2-air), [docs/LING.md](https://github.com/mw00/MayaEngine/blob/v1.2.48/docs/LING.md) |
| **Inkling 2 Small (594B)** | `maya-ik2` (legacy) | [`v1.2.48`](https://github.com/mw00/MayaEngine/releases/tag/v1.2.48) | [Inkling-2-Small-GGUF](https://huggingface.co/peasantsmith/Inkling-2-Small-GGUF), [upstream](https://huggingface.co/thinkingmachines/Inkling-2-Small), [docs/INKLING2.md](https://github.com/mw00/MayaEngine/blob/v1.2.48/docs/INKLING2.md) |
| **Qwen-3.8-Flash-Next (CYBER-FROST)** | legacy `src/qwen38` / `maya` | [`v1.2.48`](https://github.com/mw00/MayaEngine/releases/tag/v1.2.48) | [CYBER-FROST-3.8-PS-GUFF](https://huggingface.co/peasantsmith/CYBER-FROST-3.8-PS-GUFF), [settings](https://github.com/mw00/MayaEngine/blob/v1.2.48/docs/SETTINGS.md#qwen-38-flash-next-cyber-frost) |
| **Legacy macOS Metal build** | legacy Metal targets (until `maya-core` Metal lands) | [`v1.2.48`](https://github.com/mw00/MayaEngine/releases/tag/v1.2.48) | [docs/METAL.md](https://github.com/mw00/MayaEngine/blob/v1.2.48/docs/METAL.md), [docs/PORT-MINIMAX-METAL.md](https://github.com/mw00/MayaEngine/blob/v1.2.48/docs/PORT-MINIMAX-METAL.md) |

## Download Badges for Retired Models

<p align="center">
<a href="https://huggingface.co/peasantsmith/GLM-5.3-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/glm53.svg" alt="GLM-5.3 Maya downloads"></a>
<a href="https://huggingface.co/peasantsmith/Inkling-2-Small-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/inkling-small.svg" alt="Inkling 2 Small downloads"></a>
<a href="https://huggingface.co/peasantsmith/MiniMax-M3.1-Flash-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/minimax.svg" alt="MiniMax-M3.1-Flash Maya downloads"></a>
<a href="https://huggingface.co/peasantsmith/CYBER-FROST-3.8-PS-GUFF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/qwen38.svg" alt="Qwen3.8-Flash-Next downloads"></a>
<a href="https://huggingface.co/peasantsmith/Ling-3.2-air-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/MayaEngine/badges/ling.svg" alt="Ling-3.2-air Maya downloads"></a>
</p>

## Legacy Quant Reference (`v1.2.48`)

These setup IDs and quant repositories apply when running on **`v1.2.48`**:

| Model | Maya quant · `v1.2.48` setup id | Size | Notes |
| --- | --- | ---: | --- |
| **[GLM-5.3 (744B)](https://huggingface.co/zai-org/GLM-5.3)**<br><sub>zai-org · [its own license](https://huggingface.co/zai-org/GLM-5.3) · 744 B, 40 B active · up to 1M context · text only</sub> | **[Maya-XS](https://huggingface.co/peasantsmith/GLM-5.3-Maya-GGUF)** · `glm-5.3-maya-xs` | 170.0 GB | Whole model in a 192 GB memory pool (VRAM + RAM); NVIDIA V100+ and AMD ([GLM53.md](https://github.com/mw00/MayaEngine/blob/v1.2.48/docs/GLM53.md)) |
| | [UD-IQ2_M (unsloth)](https://huggingface.co/unsloth/GLM-5.3-GGUF) · `GLM-5.3-UD-IQ2_M` | 238.6 GB | Larger memory pools; closer to original |
| **[MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash)**<br><sub>MiniMax · [MiniMax Community License](../LICENSE.minimax-m31) · 428 B, 23 B active · up to 1M context</sub> | **[Maya-XS](https://huggingface.co/peasantsmith/MiniMax-M3.1-Flash-Maya-GGUF)** · `minimax-maya-xs` | 93 GB | Whole model in a 128 GB PC's memory |
| | **[Maya-S](https://huggingface.co/peasantsmith/MiniMax-M3.1-Flash-Maya-GGUF)** · `minimax-maya-s` | 122 GB | Closer to original; Mia-AiLab EXL3 quant also supported in `v1.2.48` |
| **[Ling-3.2-Air](https://huggingface.co/inclusionAI/Ling-3.2-air)**<br><sub>inclusionAI · MIT · 128 B · 512 experts per layer, 8 active · up to 262,144 context · vision</sub> | **[Maya-S](https://huggingface.co/peasantsmith/Ling-3.2-air-Maya-GGUF)** · `ling-3.2-air-maya-s`<br>Maya-M · `ling-3.2-air-maya-m`<br>Maya-L · `ling-3.2-air-maya-l` | 36.9 GB<br>46.0 GB<br>59.2 GB | NVIDIA (Linux and Windows) and AMD on Linux; thinking, tools, and MTP drafting ([LING.md](https://github.com/mw00/MayaEngine/blob/v1.2.48/docs/LING.md)) |
| **[Inkling 2 Small (594B)](https://huggingface.co/thinkingmachines/Inkling-2-Small)**<br><sub>Thinking Machines · Apache 2.0 · 594 B, ~17 B active · up to 1M context · vision</sub> | **[IQ2_XXS-mix](https://huggingface.co/peasantsmith/Inkling-2-Small-GGUF)** · `inkling-2-small` | 150 GB | About 150 GB RAM + VRAM; NVIDIA (12 GB+) or AMD Radeon / Ryzen AI Max on Linux; built-in MTP drafter ([INKLING2.md](https://github.com/mw00/MayaEngine/blob/v1.2.48/docs/INKLING2.md)) |
| | **[IQ1_S-mix](https://huggingface.co/peasantsmith/Inkling-2-Small-GGUF)** · `inkling-2-small-iq1_s-mix` | 129.7 GB | About 130 GB RAM + VRAM; same drafter and vision support |
| **[Qwen-3.8-Flash-Next (CYBER-FROST)](https://huggingface.co/peasantsmith/CYBER-FROST-3.8-PS-GUFF)**<br><sub>legacy `src/qwen38` / `maya` · vision</sub> | **[CYBER-FROST Q5_K_M](https://huggingface.co/peasantsmith/CYBER-FROST-3.8-PS-GUFF)** and unsloth UD-IQ2_XS GGUF | - | Supported in `v1.2.48` with vision ([settings](https://github.com/mw00/MayaEngine/blob/v1.2.48/docs/SETTINGS.md#qwen-38-flash-next-cyber-frost)) |

## Model Weight Licences and Credits

- **[GLM-5.3](https://huggingface.co/zai-org/GLM-5.3)** by zai-org (its own license); Maya quants at [peasantsmith/GLM-5.3-Maya-GGUF](https://huggingface.co/peasantsmith/GLM-5.3-Maya-GGUF) and GGUF by [unsloth](https://huggingface.co/unsloth/GLM-5.3-GGUF).
- **[MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash)** by MiniMax ([MiniMax Community License](../LICENSE.minimax-m31)); Maya quants at [peasantsmith/MiniMax-M3.1-Flash-Maya-GGUF](https://huggingface.co/peasantsmith/MiniMax-M3.1-Flash-Maya-GGUF) keep its license.
- **[Ling-3.2-Air](https://huggingface.co/inclusionAI/Ling-3.2-air)** by inclusionAI (MIT); Maya quants and vision file at [peasantsmith/Ling-3.2-air-Maya-GGUF](https://huggingface.co/peasantsmith/Ling-3.2-air-Maya-GGUF) keep its license.
- **[Inkling 2 Small](https://huggingface.co/thinkingmachines/Inkling-2-Small)** by Thinking Machines (Apache 2.0); GGUF, drafter, and vision files at [peasantsmith/Inkling-2-Small-GGUF](https://huggingface.co/peasantsmith/Inkling-2-Small-GGUF) keep its license.
- **[Qwen-3.8-Flash-Next (CYBER-FROST)](https://huggingface.co/peasantsmith/CYBER-FROST-3.8-PS-GUFF)**: legacy `src/qwen38` / `maya` quant repository.

Back to the main [README](../README.md) or [documentation index](README.md).
