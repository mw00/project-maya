# MayaEngine commands

Run commands from the checkout root. On Windows, use `START-MAYA.bat` in place of `./maya.sh`.

| Task | Command |
| --- | --- |
| Check the application version | `./maya.sh --version` |
| Show CLI help | `./maya.sh --help` |
| Check the binary, hardware and registry | `./maya.sh --probe` |
| Show data and configuration locations | `./maya.sh paths` |
| Set up a local model | `./setup.sh --model glm53 --quant Maya-S --model-dir "$MODEL_DIR"` |
| Launch the saved configuration | `./maya.sh launch` |
| Use a different local port | `./maya.sh launch --port 8081` |
| Update from a signed index | `./maya.sh update --index "$INDEX"` |
| Restore the previous signed runtime | `./maya.sh update --rollback` |

The first setup needs a signed runtime. See the [bundle and index examples](SETUP.md).
Use `./maya.sh serve --help` for HTTP service options and `./build/maya-core --help`
for direct engine arguments. The [source inventory](maya-core/PARITY.md) groups flags,
status keys and generation fields by feature. The [protocol](maya-core/PROTOCOL.md)
explains which fields belong on the process connection.

The old engine selector does not start a second binary. See [rollback](LEGACY_MODELS.md).

`maya-core --grammar-check` reads a bounded UTF-8 GBNF source from stdin and
validates it without loading weights or acquiring a GPU. It returns zero on valid
syntax, nonzero on invalid/unsupported grammar. This checks syntax and initial
parser bounds; model vocabulary feasibility is checked during native sampling.
