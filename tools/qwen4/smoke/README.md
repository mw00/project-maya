# Qwen4 smoke check

Build a backend with `build.sh BACKEND [BUILD_DIR]` or `build.ps1`. Point
`run.sh MODEL_DIR BACKEND` or `run.ps1` at the local Qwen4 GGUF directory.
Use `--engine PATH` to select a specific maya-core executable.

The check reads the GGUF tokenizer, starts a loopback `maya_app` server and tests
a short answer, code and a tool call. When available it checks the vision projector.
A successful run also records the [T1 timings](../../ci/README.md) unless you pass
`--no-bench`. Use `--keep` to retain logs and token IDs. These are local smoke
measurements and depend on the selected hardware, weights and context.
