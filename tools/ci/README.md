# Local engine checks

`check.sh` builds `maya-core` with Ninja in the selected tree's `build` directory.
It locks the requested GPU lanes while `t1.py` runs three greedy requests through
the same engine process. The checks are useful for comparing builds on one machine.
Keep the weights, device selection and input token hash fixed.

```sh
tools/ci/check.sh --tree "$PWD" --config "$CONFIG" --gpus 0
```

The JSON config supplies `family` (for example `qwen4moe`), `tokenizer` (a GGUF or
Hugging Face tokenizer path), `args` (the engine argument list including `--model`)
and optional `cwd` and `env`. Paths under `cwd` are retargeted to the chosen tree.
Use `--arg`, `--drop` and `--env` for temporary overrides. The default output
directory is `~/maya-ci`. The results table records prompt and decode rates, draft
counts and input and output token hashes. Logs contain the config and token IDs.

Run `python3 tools/ci/check_clean.py --self-test` to check the synthetic guard cases.
Production comparison needs the pinned fingerprint corpus outside the checkout.
See [release checks](../../docs/RELEASE-CHECKS.md).
