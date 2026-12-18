"""tools/q4_metal_config.py - a server config for Qwen4-35B-A3B on the Metal engine (maya-metal-q4), written by hand
until ./maya.sh --backend metal --setup offers the model.

It writes two things into --out-dir:
  tokenizer/            the model's vocabulary and chat template, read from the GGUF (serve/qwen4_tokenizer.py)
  maya-qwen4-metal.json the config serve/server.py starts the engine from: `exe --serve <args>`

    python tools/q4_metal_config.py --exe BUILD/maya-metal-q4 --gguf PART1.gguf --out-dir DIR [--context 32768]
    python -m serve.server --engine maya --config DIR/maya-qwen4-metal.json --port 8097

The config's installer record says family "qwen4moe", so the server reads the model's own sampling defaults, chat
template rules and end ids as for the CUDA engine; its backend is "metal".  Text only, no drafting.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve.qwen4_tokenizer import Qwen4Tokenizer, write_pack_dir  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", required=True, help="the built maya-metal-q4")
    ap.add_argument("--gguf", required=True, help="the model's GGUF (part 1 of a split set)")
    ap.add_argument("--out-dir", required=True, help="the folder for tokenizer/ and the config")
    ap.add_argument("--context", type=int, default=32768, help="tokens one conversation holds (default 32768)")
    ap.add_argument("--port", type=int, default=8097, help="the port in the config (default 8097)")
    ap.add_argument("--quant", default="UD-Q6_K_XL", help="the quant's name, for the dashboard's label")
    a = ap.parse_args()
    exe, gguf, out = Path(a.exe).resolve(), Path(a.gguf).resolve(), Path(a.out_dir).resolve()
    for p in (exe, gguf):
        if not p.is_file():
            ap.error(f"{p} is not a file")
    tok = Qwen4Tokenizer.from_gguf(gguf)
    if not tok.chat_template:
        ap.error(f"{gguf} carries no chat template")
    tdir = write_pack_dir(tok, out / "tokenizer")
    cfg = {
        "exe": str(exe),
        "args": ["--gguf", str(gguf), "--max-context", str(a.context)],
        "cwd": str(ROOT),
        "tokenizer": str(tdir),
        "model_name": "qwen4-35b-a3b",
        "gpu": [0],
        "backend": "metal",
        "port": a.port,
        "lib_dirs": [],
        "log": str(out / "maya-qwen4-metal.log"),
        "installer": {"family": "qwen4moe", "quant": a.quant, "drafting": "off", "engram": None, "mtp": "off",
                      "vision": "off", "written": time.strftime("%Y-%m-%d %H:%M"), "by": "tools/q4_metal_config.py"},
    }
    path = out / "maya-qwen4-metal.json"
    path.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
    print(f"tokenizer: {tdir} ({tok.n_vocab} tokens, end ids {sorted(tok.eog_ids)})")
    print(f"config:    {path}")
    print(f"start:     python -m serve.server --engine maya --config {path} --port {a.port}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
