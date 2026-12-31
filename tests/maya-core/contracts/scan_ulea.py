# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/contract-gates.md
"""Find narrow uniform offsets consumed by wide address adds in cuobjdump SASS."""
from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

ARCH = re.compile(r"\b(?:arch\s*=\s*|code for )sm_(\d+)")
FUNCTION = re.compile(r"Function\s*:\s*(\S+)")
INSTRUCTION = re.compile(r"/\*([0-9A-Fa-f]+)\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)\s*([^;]*);")
REGISTER = re.compile(r"\bUR(\d+)\b")


def scan(lines):
    """Track definitions within a function. Carry-producing LEAs are wide pairs."""
    arch = function = None
    live, carries = {}, {}
    seen, hits = set(), []
    for line in lines:
        if "/*" in line and "UR" not in line and (arch, function) in seen:
            continue
        if match := ARCH.search(line):
            arch = match[1]
            function = None
            continue
        if match := FUNCTION.search(line):
            function = match[1]
            live.clear()
            carries.clear()
            continue
        if not function or arch not in ("100", "120"):
            continue
        if not (match := INSTRUCTION.search(line)):
            continue
        seen.add((arch, function))
        pc, opcode, operands = match.groups()
        if not opcode.startswith(("U", "IADD", "LDCU")):
            continue
        dest, _, rest = operands.partition(",")
        sources = REGISTER.findall(rest)
        # sm_100 also lowers a wide add to a low word with carry out
        # and a second add consuming that same predicate.
        if opcode in ("UIADD3.X", "IADD3.X"):
            for pred in re.findall(r"(?<![!\w])U?P\d+\b", rest.split(",", 2)[-1]):
                hits.extend(carries.pop(pred, []))
        if opcode in ("UIADD3", "IADD3"):
            pred = rest.partition(",")[0].strip()
            if re.fullmatch(r"U?P\d+",pred):
                carries[pred] = [(arch,function,live[src],pc,"UR"+src)
                                 for src in sources if src in live]
        if opcode.startswith(("UIADD3.64", "UIADD.64", "IADD3.64", "IADD.64")):
            for src in sources:
                if src in live:
                    hits.append((arch, function, live[src], pc, "UR"+src))
        if not (write := REGISTER.search(dest)):
            continue
        reg = write[1]
        original = live.get(sources[0]) if sources else None
        live.pop(reg, None)
        for i in range(1, 4 if ".128" in opcode else 2 if ".64" in opcode else 1):
            live.pop(str(int(reg)+i), None)
        if opcode == "ULEA" and not re.match(r"\s*UP\d+\s*,", rest):
            live[reg] = pc
        elif opcode.startswith("ULEA.HI"):
            live.pop(str(int(reg)-1), None)
        elif opcode == "UMOV" and original:
            live[reg] = original
    if not seen:
        raise ValueError("no Blackwell functions with decoded instructions")
    return seen, hits


def inspect(path: Path, tool: str):
    # Stream the text. A multi-architecture pack can be much larger than RAM
    # after disassembly. Always wait for the tool and check its exit status.
    with subprocess.Popen([tool, "--dump-sass", str(path)], stdout=subprocess.PIPE,
                          text=True, errors="replace") as proc:
        result = scan(proc.stdout)
        if proc.wait():
            raise ValueError(f"disassembly failed for {path}")
        return result


def control(path, tool):
    seen, hits = inspect(path, tool)
    # sm_100 uses a pair of adds for narrow_index. The second fixture
    # specifically targets the uniform 64-bit instruction on sm_120.
    required = ["narrow_index"]
    if ("120", "narrow_uniform") in seen:
        required.append("narrow_uniform")
    for name in required:
        match = next((hit for hit in hits if hit[1] == name), None)
        if not match:
            raise ValueError("G5 missed the narrowed address in "+name)
        print("RED G5", name, match)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--cuobjdump", default="cuobjdump")
    args = parser.parse_args()
    control(args.control, args.cuobjdump)
    seen, hits = inspect(args.image, args.cuobjdump)
    print(len(seen), "Blackwell functions inspected")
    for hit in hits:
        print(*hit)
    return int(bool(hits))


if __name__ == "__main__":
    raise SystemExit(main())
