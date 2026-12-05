#!/usr/bin/env python3
"""tools/ci/make_long_prompt.py - write a prompt file of a chosen size, measured with the pack's tokenizer.

The #1448 freeze came after a 65,618-token prompt; a short smoke prompt does not reproduce it.  This script builds a
synthetic long prompt from numbered "design notes" plus the final BattleTanks request, and repeats the block until
the pack's own tokenizer says the text has the requested number of tokens.  The file is plain text: stall_probe.py
wraps it in the model's chat format before sending it.

    python tools/ci/make_long_prompt.py --tokenizer /media/alex/ADATA_LLM_1TB/maya/Maya-data/models/Maya-L/pack/tokenizer \
        --tokens 140000 --out tools/ci/prompts/long-140k.txt

Run it with the install's .venv python: the tokenizer needs the `regex` module.  Without --tokenizer the script falls
back to a rough characters-per-token estimate (4.0) and says so; the real count is printed at the end either way.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BLOCK = """### Turn {i}: BattleTanks design notes
The player controls a tank on a 16x16 tile field. Each tank has armor, fuel, ammunition and a reload timer.
Terrain tiles are empty, brick, water, steel or forest. Bricks stop shells, water stops tanks, steel stops both.
The enemy AI chooses a target, rotates its turret, estimates the travel time of a shell and leads the target by its velocity.
A shell carries a position, a direction, a speed and an owner id. On impact it reduces armor and may destroy a tile.
Scoring gives points for a kill, a tile destroyed and a surviving flag. The HUD draws health, ammo, score and time.
Sound effects are short square-wave blips generated at run time. Sprites are 16x16 pixel images stored in memory.
"""
FINAL = "\nFinally, write the full C# source for a NES-style BattleTanks game with the mechanics described above.\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", help="the pack's tokenizer/ folder; measures the exact token count")
    ap.add_argument("--tokens", type=int, default=140000)
    ap.add_argument("--out", default=str(HERE / "prompts" / "long-140k.txt"))
    ap.add_argument("--block", help="a text file to repeat instead of the built-in design notes ({i} is the turn number)")
    ap.add_argument("--final", help="the last instruction instead of the built-in BattleTanks request")
    ap.add_argument("--chars-per-token", type=float, default=4.0, help="the fallback estimate (no --tokenizer)")
    a = ap.parse_args()

    block = Path(a.block).read_text(encoding="utf-8") if a.block else BLOCK
    final = Path(a.final).read_text(encoding="utf-8") if a.final else FINAL
    count = None
    if a.tokenizer:
        sys.path.insert(0, str(HERE.parent))     # tools/
        import strata_tokenizer as ST            # noqa: PLC0415
        tok = ST.Tokenizer.from_dir(Path(a.tokenizer))

        def count(n: int) -> int:
            return len(tok.encode("".join(block.format(i=i) for i in range(n)) + final, parse_special=True))
    else:
        def count(n: int) -> int:                # noqa: F811 - a fallback, printed as an estimate
            return int(len("".join(block.format(i=i) for i in range(n)) + final) / a.chars_per_token)

    est = max(1, int(a.tokens * a.chars_per_token / len(block)))
    lo, hi = 1, max(2, est * 2)
    cached: dict[int, int] = {}
    def measured(n: int) -> int:
        if n not in cached:
            cached[n] = count(n)
        return cached[n]
    while measured(hi) < a.tokens:
        hi *= 2
    for _ in range(32):                          # the smallest repeat count that reaches the target
        if lo >= hi:
            break
        mid = (lo + hi) // 2
        if measured(mid) < a.tokens:
            lo = mid + 1
        else:
            hi = mid
    reps = hi
    text = "".join(block.format(i=i) for i in range(reps)) + final
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    kind = "tokens" if a.tokenizer else "estimated tokens"
    print(f"{out}: {reps} blocks, {len(text)} bytes, {measured(reps)} {kind} (target {a.tokens})")
    if not a.tokenizer:
        print("rough estimate only: pass --tokenizer <pack/tokenizer> under the install's .venv python for the exact count")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
