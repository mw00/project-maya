"""Saved NemoChonk cache options shared by setup and Models (nc_kv_config.h)."""
from __future__ import annotations

import re
from dataclasses import dataclass


FLAGS = ("--kv", "--k", "--v", "--kv-tail", "--kv-kvarn-iters")


def normalize(value: str) -> str:
    mode = str(value).lower()
    mode = {"q8_0": "q8", "int8": "q8", "fp16": "f16"}.get(mode, mode)
    if mode not in ("auto", "q8", "f16", "f32", "seal4"):
        raise ValueError("KV cache needs auto, F16, Q8, F32 or seal4")
    return mode


def custom(args: list) -> bool:
    for i, flag in enumerate(args):
        if flag in FLAGS[1:]:
            return True
        if flag == "--kv" and (i + 1 == len(args) or str(args[i + 1]).lower() not in
                               ("auto", "f16", "fp16", "q8", "q8_0", "int8")):
            return True
    return args.count("--kv") > 1


def without_profile(args: list[str]) -> list[str]:
    """Reset even incomplete profiles without consuming the next unrelated flag."""
    return [arg for i, arg in enumerate(args) if arg not in FLAGS and
            (not i or args[i - 1] not in FLAGS or arg.startswith("--"))]


@dataclass(frozen=True)
class Profile:
    args: tuple[str, ...]
    base: str
    k: int = 0
    v: int = 0
    tail: int = 0
    fit_iters: int = 16

    def bytes(self, rows: int, trunk_layers: int, *, mtp: bool = True) -> int:
        """Full resident cache for one slot and one copy, including an optional Q8 MTP layer."""
        if self.k:
            tiles = 2 * ((rows + 127) // 128)
            trunk = tiles * (2 * 768 + 2048 * (self.k + self.v)) + rows * 136
        else:
            trunk = rows * 680
        n = 8 + self.tail + (127 if self.k else 0)
        ring = min(rows, (n + 127) // 128 * 128)
        return trunk_layers * (trunk + ring * 1024) + (rows * 680 if mtp else 0)


def profile(args: list, context: int, backend: str) -> Profile | None:
    """Retain the exact custom flags, including explicit defaults, across setup runs."""
    options = {}
    for i, flag in enumerate(args):
        if flag in FLAGS:
            if i + 1 == len(args) or str(args[i + 1]).startswith("--") or flag in options:
                raise ValueError(f"Expected a single value for {flag}")
            options[flag] = str(args[i + 1])
    base = normalize(options.get("--kv", "f16"))
    if not custom(args):
        return None
    k = v = 0
    if "--k" in options or "--v" in options:
        if "--kv" in options or not all(re.fullmatch("kvarn[2-8]", options.get(side, "")) for side in ("--k", "--v")):
            raise ValueError("KVarN requires --k and --v at 2 to 8 bits without --kv")
        base = "kvarn"
        k, v = int(options["--k"][-1]), int(options["--v"][-1])
    elif "--kv-kvarn-iters" in options:
        raise ValueError("--kv-kvarn-iters requires KVarN")
    elif options.get("--kv", "f16") not in ("auto", "f16", "fp16", "q8", "f32", "seal4"):
        raise ValueError("Invalid --kv for custom cache")
    for flag in ("--kv-tail", "--kv-kvarn-iters"):
        if flag in options and not re.fullmatch("[0-9]+", options[flag]):
            raise ValueError(f"{flag} needs a nonnegative integer")
    tail = int(options.get("--kv-tail", 0))
    fits = int(options.get("--kv-kvarn-iters", 16))
    if fits not in (8, 16):
        raise ValueError("--kv-kvarn-iters needs 8 or 16")
    if tail % 128 or tail > context:
        raise ValueError("--kv-tail needs a multiple of 128 within context")
    if tail and base not in ("q8", "kvarn"):
        raise ValueError("--kv-tail requires Q8 or KVarN")
    if (k or tail) and backend != "cuda":
        raise ValueError("KVarN and Q8 precision tails require CUDA")
    return Profile(tuple(x for item in options.items() for x in item), base, k, v, tail, fits)
