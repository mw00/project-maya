# SPDX-License-Identifier: MIT
"""tools/glimmer_setup.py - Muse Glimmer 1.5 (maya-glimmer) GGUF discovery, tokenizer extraction, and config helpers."""
from __future__ import annotations

import re
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import gguf_reader as GR  # noqa: E402

GLIMMER_ARCHS = ("muse-glimmer", "muse_glimmer")
DFLASH_ARCH = "dflash"
GLIMMER_CONTEXTS = (8192, 32768, 65536, 131072, 262144, 524288, 1048576)
GLIMMER_DEFAULT_CONTEXT = 32768
GLIMMER_KV_MODES = ("q4", "q8", "f16")
GLIMMER_MIN_CC = 80  # sm_80+ (Ampere/Ada/Hopper/Blackwell; sm_120a TMA auto-enabled on Blackwell)
GLIMMER_MODEL_NAME = "muse-glimmer-1.5"
GLIMMER_DIR = "maya-glimmer"

# Per-token global KV byte rates for Muse Glimmer 1.5 (13 global layers, 2 KV heads x 128 dim, K+V):
# SWA-2048 layers keep a fixed-size F16 ring (~39 MiB/lane) independent of context length.
_GLOBAL_BYTES_PER_TOK = {
    "q4": 4096,    # Q4_1 paged global KV (~130 MiB at 32K)
    "q8": 7680,    # Q8_0 paged global KV (~240 MiB at 32K)
    "f16": 14336,  # F16 paged global KV (~448 MiB at 32K)
}
_SWA_RING_BYTES_PER_LANE = 40 * (1 << 20)

_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_TOKENIZER_FILES = ("vocab.json", "merges.txt", "token_type.json", "chat_template.jinja")


def read_arch_and_embd(path: str | Path) -> tuple[str, int]:
    """Return (general.architecture, embedding_length) for a GGUF file, or ('', 0) if unreadable."""
    p = Path(path)
    if not p.is_file() or p.suffix.lower() != ".gguf":
        return "", 0
    try:
        md = GR.GGUFFile(p).metadata
    except Exception:  # noqa: BLE001 - unreadable/corrupt GGUF is skipped cleanly
        return "", 0
    arch = str(md.get("general.architecture") or "").strip().lower()
    embd = md.get(f"{arch}.embedding_length") or md.get("dflash.embedding_length") or 0
    try:
        embd_i = int(embd)
    except (TypeError, ValueError):
        embd_i = 0
    return arch, embd_i


def is_glimmer_gguf(path: str | Path) -> bool:
    """True when `path` is a Muse Glimmer 1.5 main model GGUF."""
    arch, _ = read_arch_and_embd(path)
    return arch in GLIMMER_ARCHS


def is_dflash_gguf(path: str | Path, model_embd: int = 0) -> bool:
    """True when `path` is a DFlash-2 drafter GGUF (optionally matching `model_embd`)."""
    arch, embd = read_arch_and_embd(path)
    if arch != DFLASH_ARCH:
        return False
    if model_embd > 0 and embd > 0 and embd != model_embd:
        return False
    return True


def _is_later_shard(p: Path) -> bool:
    m = _SHARD_RE.search(p.name)
    return bool(m and int(m.group(1)) != 1)


def _iter_ggufs(folder: Path) -> list[Path]:
    if folder.is_file():
        return [folder] if folder.suffix.lower() == ".gguf" else []
    if not folder.is_dir():
        return []
    found: list[Path] = []
    for p in sorted(folder.glob("*.gguf")):
        if p.is_file():
            found.append(p)
    for sub in sorted(folder.iterdir()):
        if sub.is_dir() and sub.name not in ("tokenizer", "slots", ".git"):
            for p in sorted(sub.glob("*.gguf")):
                if p.is_file():
                    found.append(p)
    return found


def find_glimmer_files(path: str | Path | None) -> tuple[Path | None, Path | None]:
    """Locate (model_gguf, dflash_gguf) in a GGUF file or directory (up to 1 subdirectory deep)."""
    if not path:
        return None, None
    root = Path(path).expanduser().resolve()
    if root.is_file():
        if is_glimmer_gguf(root):
            _, embd = read_arch_and_embd(root)
            draft = next(
                (p for p in _iter_ggufs(root.parent) if p != root and not _is_later_shard(p) and is_dflash_gguf(p, embd)),
                None,
            )
            return root, draft
        return None, None
    candidates = [p for p in _iter_ggufs(root) if not _is_later_shard(p)]
    model: Path | None = None
    model_embd = 0
    for p in candidates:
        arch, embd = read_arch_and_embd(p)
        if arch in GLIMMER_ARCHS:
            model, model_embd = p, embd
            break
    if model is None:
        return None, None
    draft: Path | None = None
    for p in candidates:
        if p == model:
            continue
        if is_dflash_gguf(p, model_embd):
            draft = p
            break
    return model, draft


def normalize_kv(kv: str | None) -> str:
    """Normalize a user KV option into ('q4', 'q8', 'f16')."""
    s = (kv or "q4").strip().lower()
    if s in ("q4", "q4_1", "int4", "auto"):
        return "q4"
    if s in ("q8", "q8_0", "int8"):
        return "q8"
    if s in ("f16", "fp16"):
        return "f16"
    raise ValueError(f"KV cache must be q4, q8, or f16 (got {kv!r})")


def kv_bytes(ctx: int, kv: str = "q4", parallel: int = 1) -> int:
    """Estimated total KV cache bytes: `ctx` tokens for each of `parallel` SWA-2048 lanes (the engine's default pool)."""
    mode = normalize_kv(kv)
    n = max(512, int(ctx))
    lanes = max(1, int(parallel))
    return lanes * (n * _GLOBAL_BYTES_PER_TOK[mode] + _SWA_RING_BYTES_PER_LANE)


def extract_tokenizer(gguf_path: str | Path, out_dir: str | Path, force: bool = False) -> Path:
    """Extract Muse Glimmer's O200K/llama4 tokenizer and ATEM chat_template.jinja from GGUF into `out_dir`."""
    import strata_tokenizer as ST  # (needs regex, which setup installs: maya.py imports this file before it has)
    tok_dir = Path(out_dir)
    if not force and all((tok_dir / name).is_file() for name in _TOKENIZER_FILES):
        return tok_dir
    tok_dir.parent.mkdir(parents=True, exist_ok=True)
    # strata_tokenizer.extract(gguf, parent) writes into <parent>/tokenizer/
    if tok_dir.name == "tokenizer":
        ST.extract(str(gguf_path), str(tok_dir.parent))
    else:
        tmp_parent = tok_dir
        ST.extract(str(gguf_path), str(tmp_parent))
        src = tmp_parent / "tokenizer"
        if src.is_dir():
            for f in src.iterdir():
                f.replace(tok_dir / f.name)
            try:
                src.rmdir()
            except OSError:
                pass
    missing = [name for name in _TOKENIZER_FILES if not (tok_dir / name).is_file()]
    if missing:
        raise RuntimeError(f"extracted Muse Glimmer tokenizer is missing: {', '.join(missing)}")
    return tok_dir


def build_args(
    gguf: str | Path,
    ctx: int,
    kv: str = "q4",
    draft: str | Path | None = None,
    drafting: str = "dflash2",
    parallel: int = 1,
    int4: bool = False,
    draft_widths: bool = False,
) -> list[str]:
    """Construct validated `maya-glimmer --serve` CLI arguments."""
    mode = normalize_kv(kv)
    par = max(1, min(64, int(parallel)))
    args = [
        "--serve",
        "--model", str(Path(gguf)),
        "--max-context", str(int(ctx)),
        "--kv", mode,
        "--parallel", str(par),
    ]
    if draft is not None:
        args += ["--draft", str(Path(draft))]
        if str(drafting).strip().lower() in ("off", "none"):
            args += ["--drafting", "off"]
    if int4:
        args.append("--int4")
    if draft_widths and draft is not None and not int4:
        args.append("--draft-widths")
    return args


def about() -> str:
    return (
        "Meta's Muse Glimmer 1.5 (30B dense, 1M context, SWA-2048 + Global Q4_1 KV) on its own native "
        "FQ4 W4A8 / --int4 W4A4 engine with DFlash-2 B=16 speculative drafting, CUDA Graphs, and ATEM "
        "tool calls; NVIDIA Ampere+ (sm_80+, Blackwell sm_120a TMA) or AMD HIP; local GGUF (--model-dir)."
    )
