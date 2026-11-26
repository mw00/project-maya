#!/usr/bin/env python3
"""Coverage of the SYCL port: is every translation unit of maya's maya_kernels compiled by the sycl project?

    sycl/tools/coverage.py [--root <maya checkout>] [--build <sycl build directory>] [--log <file>]
    sycl/tools/coverage.py --migrate-list

The sources are read from the root CMakeLists.txt (its add_library(maya_kernels ...) call), the way sycl/CMakeLists.txt
reads them at configure time. A .cu is covered when its twin exists (sycl/src/<path>.dp.cpp) and the sycl build compiles
that twin into maya_sycl_kernels; a .cpp when the build compiles either its migrated copy (sycl/src/<path>) or the
original. What the build compiles is its compile_commands.json, so configure it with -DCMAKE_EXPORT_COMPILE_COMMANDS=ON.
A twin whose leading comment carries a line "sycl-port-stub: <reason>" is listed as stubbed, with the reason.

The parity programs follow (src/kernels/*_parity.cpp): whether each is built, from its migrated copy or as it is.

--migrate-list names the files the whole port is made from, one per line, with no build directory needed: every
src/ source of the root build's maya_core and maya_kernels, and the parity programs sycl/CMakeLists.txt builds. It is
what tools/migrate.sh takes to regenerate every twin.

The exit status is 0 when every source is covered, 1 otherwise.
"""
import argparse
import json
import os
import pathlib
import re
import shlex
import sys

STUB = re.compile(r"^\s*//\s*sycl-port-stub:\s*(.+?)\s*$", re.M)


def call_arguments(text, opening):
    start = text.find(opening)
    if start < 0:
        sys.exit(f"coverage.py: '{opening}' is not in the file this reads")
    call = re.sub(r"#[^\n]*", "", text[start:text.find(")", start)])
    return shlex.split(call[len(opening):])               # a quoted entry with arguments in it stays one


def kernel_sources(root):
    text = (root / "CMakeLists.txt").read_text(encoding="utf-8", errors="replace")
    return [token for token in call_arguments(text, "add_library(maya_kernels STATIC") if token.startswith("src/")]


def migration_list(root):
    root_cmake = (root / "CMakeLists.txt").read_text(encoding="utf-8", errors="replace")
    files = [token for library in ("maya_core", "maya_kernels")
             for token in call_arguments(root_cmake, f"add_library({library} STATIC") if token.startswith("src/")]
    sycl_cmake = (root / "sycl" / "CMakeLists.txt").read_text(encoding="utf-8", errors="replace")
    programs = [entry.split()[0] for entry in call_arguments(sycl_cmake, "set(_parity")]
    programs += re.findall(r"add_executable\((\w+_parity)\s", sycl_cmake)
    return list(dict.fromkeys(files + [f"src/kernels/{name}.cpp" for name in programs]))


def units_compiled_by(build, target):
    db = build / "compile_commands.json"
    if not db.exists():
        sys.exit(f"coverage.py: no {db} (configure the sycl build with -DCMAKE_EXPORT_COMPILE_COMMANDS=ON)")
    return {os.path.realpath(entry["file"]) for entry in json.loads(db.read_text())
            if f"/CMakeFiles/{target}.dir/" in entry.get("output", "")}


def where_the_build_takes_it_from(root, src):
    twin = root / "sycl" / (src[:-3] + ".dp.cpp" if src.endswith(".cu") else src)
    if twin.exists():
        return "sycl/" + twin.relative_to(root / "sycl").as_posix(), twin
    if src.endswith(".cpp") and (root / src).exists():
        return "(original)", root / src
    return "MISSING: no " + twin.relative_to(root).as_posix(), None


def stub_reason(path):
    found = STUB.search(path.read_text(encoding="utf-8", errors="replace")[:4000]) if path else None
    return found.group(1) if found else ""


def print_table(rows, outputs):
    widths = [max(len(str(row[i])) for row in rows) for i in range(len(rows[0]))]
    for n, row in enumerate(rows):
        line = "  ".join(str(cell).ljust(widths[i]) for i, cell in enumerate(row))
        for out in outputs:
            print(line, file=out)
        if n == 0:
            for out in outputs:
                print("  ".join("-" * w for w in widths), file=out)


def say(line, outputs):
    for out in outputs:
        print(line, file=out)


def parity_program_rows(root, build):
    rows = [("parity program", "compiled as", "built")]
    sycl = (root / "sycl").resolve()
    for path in sorted((root / "src" / "kernels").glob("*_parity.cpp")):
        units = [pathlib.Path(u) for u in units_compiled_by(build, path.stem) if pathlib.Path(u).name == path.name]
        if not units:
            rows.append((path.stem, "not built", "NO"))
        elif units[0].is_relative_to(sycl):
            rows.append((path.stem, units[0].relative_to(sycl).as_posix(), "yes"))
        else:
            rows.append((path.stem, "(original)", "yes"))
    return rows


def main():
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parents[2]),
                        help="the maya checkout (default: the one this file is in)")
    parser.add_argument("--build", default=None, help="the sycl build directory (default: <root>/build-sycl)")
    parser.add_argument("--log", default=None, help="also write the report to this file")
    parser.add_argument("--migrate-list", action="store_true",
                        help="print the files to give tools/migrate.sh for the whole port, one per line, and exit")
    args = parser.parse_args()
    root = pathlib.Path(args.root).resolve()
    if args.migrate_list:
        print("\n".join(migration_list(root)))
        return 0
    build = pathlib.Path(args.build or root / "build-sycl").resolve()
    with open(args.log, "w", encoding="utf-8") if args.log else open(os.devnull, "w") as log:
        outputs = [sys.stdout] + ([log] if args.log else [])

        sources = kernel_sources(root)
        compiled = units_compiled_by(build, "maya_sycl_kernels")
        rows = [("source", "compiled as", "compiled", "stubbed")]
        for src in sources:
            origin, path = where_the_build_takes_it_from(root, src)
            is_compiled = path is not None and os.path.realpath(path) in compiled
            rows.append((src.replace("src/kernels/cuda/", "cuda/"), origin, "yes" if is_compiled else "NO",
                         stub_reason(path)))

        covered = sum(1 for row in rows[1:] if row[2] == "yes")
        stubs = [row for row in rows[1:] if row[3]]
        say(f"maya_kernels: {len(sources)} sources (root CMakeLists.txt), {covered} compiled by maya_sycl_kernels in {build}",
            outputs)
        print_table(rows, outputs)
        parity = parity_program_rows(root, build)
        say(f"\nparity programs: {len(parity) - 1} in src/kernels, "
            f"{sum(1 for row in parity[1:] if row[2] == 'yes')} built by {build.name}", outputs)
        print_table(parity, outputs)
        say(f"\n{len(stubs)} stubbed of {len(sources)}; RESULT: {'PASS' if covered == len(sources) else 'FAIL'}, "
            f"{covered} of {len(sources)} sources compiled", outputs)
        return 0 if covered == len(sources) else 1


if __name__ == "__main__":
    sys.exit(main())
