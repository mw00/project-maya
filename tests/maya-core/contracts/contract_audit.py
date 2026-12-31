# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/contract-gates.md
"""G5. Require both a compiled backend pack and its module images."""
from __future__ import annotations

import argparse
import json
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import scan_ulea

ROOT = Path(__file__).resolve().parents[3]
# Template arguments and namespace decoration vary by compiler. Match the
# launcher stem, including specialisations built for a single token.
HOT = re.compile(r"q4[kgs]_(?:dec_|gemv|quantf|quant_q8|moev|moef|moe_(?:up|down|iq4xs|combine)"
                 r"|router|attn_(?:entry|merge|dec|fast)|gdn_scan|argmax|hc_up_mix|\w*_(?:dec|t1)_"
                 r"|fitq_(?:dp4a|rot_a8|mm_canon|quant_row|moe_|imma_r?mv|cu_slab|cu_moe"
                 r"|amd_(?:dec|rot|slab)|(?:cu|amd)_bp4))")
BLOCKING = re.compile(
    r"\b(?:cuda|hip)Memcpy(?:2D|3D|Peer|ToSymbol|FromSymbol)?\s*\("
    r"|\bQ4G\s*\(\s*Memcpy(?:2D|3D|Peer)?\s*\)\s*\("
    r"|(?:[.]|->)memcpy\s*\([^;]*?\)\s*\.\s*wait(?:_and_throw)?\s*\(")
COMMENTS = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"', re.S)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def step_code(path):
    code = COMMENTS.sub(" ", path.read_text(encoding="utf8"))
    if path.stem == "q4s_ctx":
        # The peer bounce path and reads into pageable host memory promise
        # completion before returning. Pinned step copies bypass both paths.
        # Device enumeration waits for the subgroup probe before opening a queue.
        code = re.sub(r"q4s_probe\([^;]+;\s*d\.q\[q4_queue_compute\]->memcpy\(h, out, sizeof h\)\.wait_and_throw\(\);", "", code)
        code = re.sub(r"(?ms)^    void staged[(].*?^    [}]", "", code)
        code = re.sub(r"(?ms)^void q4s_ops_base::copy[(].*?^[}]", "", code)
    return code


def lint():
    subprocess.run([sys.executable, str(ROOT/"tools/check_hip_compat.py"), str(ROOT)], check=True)
    src = ROOT/"maya-core"
    for pattern in ("q4_dev*.cpp", "q4_dev*.h", "src/exec/**/*.cpp", "gpu/q4g*.cu", "sycl/q4s_*.cpp"):
        files = list(src.glob(pattern))
        require(files, "empty step source set "+pattern)
        for path in files:
            code = step_code(path)
            require(not BLOCKING.search(code), f"blocking step copy in {path}")
    for bad in ("cudaMemcpy(x,y,n,k)", "Q4G(Memcpy)(x,y,n,k)", "q.memcpy(x,y,n).wait_and_throw()"):
        require(BLOCKING.search(bad), "blocking copy control escaped")


def cuda_resources(image, tool):
    output = subprocess.check_output([tool, "--dump-resource-usage", str(image)], text=True)
    arch = symbol = None
    table = {}
    for line in output.splitlines():
        if match := scan_ulea.ARCH.search(line):
            arch = match[1]
        elif match := re.search(r"Function\s+([^\s:]+)\s*:", line):
            symbol = match[1]
        elif symbol and "REG:" in line:
            fields = dict(re.findall(r"([A-Z]+):\s*(\d+)", line))
            table[arch, symbol] = (int(fields["REG"]), int(fields["SHARED"]), int(fields["STACK"]))
            symbol = None
    require(table, f"empty CUDA resource table in {image}")
    return table


def spill_records(path):
    table = {}
    key = None
    with path.open(errors="replace") as log:
        for line in log:
            if match := re.search(r"Compiling entry function '([^']+)' for 'sm_(\d+)'", line):
                key = match[2], match[1]
            elif key and (match := re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", line)):
                table[key] = int(match[1])+int(match[2])
                key = None
    require(table, "no ptxas spill records, use a clean -Xptxas=-v build")
    return table


def cuda(args, image, blob):
    resources = cuda_resources(image, args.cuobjdump)
    spills = spill_records(args.ptxas_log)
    seen, hits = scan_ulea.inspect(image, args.cuobjdump)
    for arch in args.arch:
        require(any(a == arch for a, _ in seen), "missing SASS for sm_"+arch)
    offsets = {}
    for arch, name, origin, use, reg in hits:
        offsets.setdefault((arch,name), []).append([origin, use, reg])
    for key, (regs, shared, stack) in resources.items():
        arch, name = key
        if arch in ("100", "120"):
            require(key in seen, "missing disassembly for "+name)
        if not blob and HOT.search(name):
            require(key in spills, "no compiler spill count for "+name)
        yield dict(arch=arch, name=name, registers=regs, shared=shared, stack=stack,
                   spill_bytes=spills.get(key), narrow_offsets=offsets.pop(key, []))
    require(not offsets, "address findings without resource records")


def amd_objects(image):
    # An ELF64 device image can be a standalone module or a member of a
    # compiler bundle. The section table gives the end of each code object.
    data = image.read_bytes()
    for start in re.finditer(b"\x7fELF\x02\x01", data):
        pos = start.start()
        if struct.unpack_from("<H", data, pos+18)[0] != 224:  # EM_AMDGPU
            continue
        shoff, = struct.unpack_from("<Q", data, pos+40)
        stride, count = struct.unpack_from("<HH", data, pos+58)
        end = pos+shoff+stride*count
        require(stride == 64 and count and end <= len(data), "invalid AMD code object")
        yield data[pos:end]


def hip(args, image, blob):
    with tempfile.TemporaryDirectory() as folder:
        elf = Path(folder)/"device.hsaco"
        for data in amd_objects(image):
            elf.write_bytes(data)
            notes = subprocess.check_output([args.readelf, "--notes", str(elf)], text=True)
            arch = re.search(r"amdhsa.target:.*?(gfx\w+)", notes)
            require(arch, "missing AMD target")
            for part in re.split(r"(?m)^\s*-\s+\.args:", notes)[1:]:
                fields = dict(re.findall(r"(?m)^\s*\.(\w+):\s+(\S+)", part))
                yield dict(arch=arch[1], name=fields["name"], registers=int(fields["vgpr_count"]),
                           scalar=int(fields["sgpr_count"]), shared=int(fields["group_segment_fixed_size"]),
                           scratch=int(fields["private_segment_fixed_size"]),
                           spilled_registers=int(fields["sgpr_spill_count"])+int(fields["vgpr_spill_count"]))


def spirv(args, image, blob):
    data = image.read_bytes()
    for header in re.finditer(b"\x03\x02\x23\x07", data):
        start = header.start()
        if start+20 > len(data):
            continue
        version, _, bound, reserved = struct.unpack_from("<4I", data, start+4)
        if not (0x10000 <= version <= 0x10600 and bound and not reserved):
            continue
        pos = start+20
        names = {}
        functions = set()
        while pos+4 <= len(data):
            op, words = struct.unpack_from("<HH", data, pos)
            if not words or pos+4*words > len(data):
                break
            if op == 15 and words >= 4:  # OpEntryPoint
                model, identifier = struct.unpack_from("<II", data, pos+4)
                require(model == 6, "non-kernel entry in device image")
                names[identifier] = data[pos+12:pos+4*words].split(b"\0")[0].decode()
            elif op == 54 and words >= 5:  # OpFunction
                functions.add(struct.unpack_from("<I", data, pos+8)[0])
            pos += 4*words
        require(names.keys() <= functions, "SPIR-V entry has no function")
        for name in names.values():
            yield dict(arch="spir64", name=name)


def violations(row):
    reasons = []
    if row.get("narrow_offsets"):
        reasons.append("narrow address")
    if row["registers"] <= 0:
        reasons.append("missing registers")
    if row["shared"] > 48*1024:
        reasons.append("shared memory over 48 KiB")
    if HOT.search(row["name"]) and (row.get("spill_bytes") or row.get("spilled_registers")):
        reasons.append("decode spills")
    return reasons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["cuda","hip","sycl"])
    parser.add_argument("--pack", required=True, type=Path)
    parser.add_argument("--blob", required=True, type=Path, action="append")
    parser.add_argument("--arch", required=True, action="append")
    parser.add_argument("--control", required=True, type=Path)
    parser.add_argument("--ptxas-log", type=Path)
    parser.add_argument("--cuobjdump", default="cuobjdump")
    parser.add_argument("--readelf", default="llvm-readelf")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.backend == "cuda" and not args.ptxas_log:
        parser.error("provide the matching verbose build log with --ptxas-log")
    audit = {"cuda": cuda, "hip": hip, "sycl": spirv}[args.backend]
    lint()
    scan_ulea.control(args.control, args.cuobjdump)
    rows = []
    for kind, images in (("pack", [args.pack]), ("blob", args.blob)):
        group = []
        for image in images:
            entries = list(audit(args, image, kind=="blob"))
            require(entries, f"no device code in {image}")
            for entry in entries:
                entry.update(kind=kind, file=str(image), hot=bool(HOT.search(entry["name"])))
                if args.backend != "sycl":
                    entry["violations"] = violations(entry)
            group.extend(entries)
        for arch in args.arch:
            names = [r["name"] for r in group if r["arch"] == arch]
            require(names, f"no {kind} for {arch}")
            if kind == "pack":
                require(any("gemv" in n for n in names), "missing matrix kernels")
                require(any(HOT.search(n) for n in names), "no decode kernels classified")
            else:
                require("reverse_row" in names, "missing module operation")
            print(arch,kind,len(names),"kernels")
        rows.extend(group)
    args.report.write_text(json.dumps(rows, indent=2)+"\n")
    if args.backend == "sycl":
        print("SPIR-V only. Register, spill and shared memory counts need native compiler output.")
    else:
        bad = [r for r in rows if r["violations"]]
        print("Peak registers", max(r["registers"] for r in rows),
              "peak static shared bytes", max(r["shared"] for r in rows))
        for r in bad:
            print("RED G5",r["arch"],r["name"],"shared",r["shared"],
                  "spill bytes",r.get("spill_bytes"),"spilled registers",r.get("spilled_registers"),
                  "address chains",len(r.get("narrow_offsets",[])))
        if bad:
            print(f"{len(bad)} failing kernels (see {args.report})", file=sys.stderr)
            return 1
    print("GREEN G5",args.backend)


if __name__ == "__main__":
    raise SystemExit(main())
