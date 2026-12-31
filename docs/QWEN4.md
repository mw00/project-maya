# Qwen4-35B-A3B

Use `qwen4moe` with the signed runtime. For example, after [initial setup](SETUP.md)
link a local Q8_0 directory and launch it with

```sh
./setup.sh --model qwen4moe --quant Q8_0 --model-dir "$MODEL_DIR"
./maya.sh launch
```

Keep the tokenizer and template with the model. For split GGUFs, place all
shards in the same directory. The [FITQ guide](maya-core/FITQ.md) covers the
alternative format. The [interface inventory](maya-core/PARITY.md) lists cache,
drafting and vision options implemented by the engine.
