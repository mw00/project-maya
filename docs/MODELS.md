# Supported model families

Use the family ID with `--model` and a separate tier with `--quant`. These are examples
from the [production catalogue](../models/production-catalogue.json). See the
[model table](../README.md) for download links, sizes and benchmark results.

| Family | Model | Example tiers |
| --- | --- | --- |
| `glm53` | GLM-5.3-Flash | Maya-S, Maya-M |
| `ds4` | DeepSeek-V4.1-Flash 1214 and 1017 | Maya-XS, Maya-S |
| `hy4` | [Hy4.1-Flash and Hy4-Flash](SETTINGS.md#hy4-flash) | Maya-XS-8GB, Maya-S, Maya-M |
| `ik2` | [Inkling 2 Mini](INKLING2.md) | Maya-L, UD-Q4_K_XL |
| `qwen4moe` | [Qwen4-35B-A3B](QWEN4.md) | FITQ, UD-IQ4_XS, Q8_0 |
| `nemochonk` | Mistral 5 Nano | Maya-XS, Maya-S, Maya-M, Maya-L |

Keep all shards, tokenizer files and companion files from the same release together.
A vision projector, drafter or n-gram table must match its primary model. Use
[setup](SETUP.md) to link the local directory, then run `./maya.sh launch`.
The [weight licences](../LICENSES.md) apply independently of the engine licence.

See [memory requirements](MEMORY.md) and [retired models](LEGACY_MODELS.md) before upgrading.
