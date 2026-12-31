# Inkling 2 Mini

Use `ik2` for the Mini model. Keep the selected GGUF and optional matching companion
files in the model directory. With a signed runtime already installed, run

```sh
./setup.sh --model ik2 --quant Maya-L --model-dir "$MODEL_DIR"
./maya.sh launch
```

For an existing UD-Q4_K_XL model, select `--quant UD-Q4_K_XL`. Check
[memory requirements](MEMORY.md) before increasing the context. Inkling 2 Small
requires the [archived release](LEGACY_MODELS.md).
