# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/clean-checks.md
"""Build and query the offline source index. No source text is stored in the index."""
import ast
import hashlib
import shutil
from collections import Counter
import json
import re
import struct
import tarfile

# A file name and a record count precede each run of (digest, line number) pairs.
RECORD = struct.Struct("<12sI")
NUMBER = re.compile(r"(?<!\w)[+-]?(?:0[xX][0-9a-fA-F]+|\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)[uUlLfF]*\b")
TABLE = re.compile(r"(?:[+-]?(?:0[xX][0-9a-fA-F]+|\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)[uUlLfF]*[\s,{}]+){23,}"
                   r"[+-]?(?:0[xX][0-9a-fA-F]+|\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)[uUlLfF]*")


def digest(kind, value):
    return hashlib.blake2b(value.encode(), digest_size=12, person=kind).digest()


def import_key(node, alias=None):
    # Pin each name separately so dropping a clean sibling never changes another import.
    if alias is None:
        return digest(b"import", ast.dump(node))
    base = "." * node.level + (node.module or "") if isinstance(node, ast.ImportFrom) else ""
    return digest(b"import", json.dumps([base, alias.name, alias.asname]))


def spec_keys(text):
    rows = [(i, "".join(s.split())) for i, s in enumerate(text.splitlines(), 1) if s.strip()]
    for i in range(len(rows) - 3):
        yield digest(b"block", "\n".join(row for _, row in rows[i:i + 4])), rows[i][0], "spec block"


def keys(guard, text, style, source=False):
    """Keep line boundaries for the eight-line checks. Also look across line wraps."""
    if source:
        yield from spec_keys(text)
    if style == "diff":
        documents = guard.diff_documents(text)
        style = "c"
    else:
        documents = [guard.normalised_lines(text, style)]
    for lines in documents:
        norms = [s for _, s, _ in lines]
        for i in range(len(lines) - 7):
            yield digest(b"exact", "\n".join(norms[i:i+8])), lines[i][0], "verbatim"
        if style in guard._TOKEN_STYLES:
            tokens = guard._token_lines(lines, style)
            shape = guard._Shapes(style)
            shapes = [shape.of(s) for _, _, s in tokens]
            for i in range(len(tokens) - 7):
                run = shapes[i:i+8]
                if len({s for s, _ in run}) >= 4:
                    yield digest(b"rename", repr(guard._canon(run))), tokens[i][0], "renamed"
    code = guard.strip_comments(text, style)
    # Anchor at punctuation, independent of indentation, splices of lines and braces on their own lines.
    sequence, numbers = [], []
    for n, line in enumerate(code.splitlines(), 1):
        parts = guard._TOKEN_RE.findall(line)
        sequence.extend(parts)
        numbers.extend([n] * len(parts))
    for i in range(len(sequence) - 47):
        if sequence[i] in ("=", ";", "(", "{", ":"):
            yield digest(b"flow", "\0".join(sequence[i:i+48])), numbers[i], "reformatted"
    for match in TABLE.finditer(code):
        values = NUMBER.findall(match.group())
        start = code.count("\n", 0, match.start()) + 1
        for i in range(len(values) - 23):
            yield digest(b"table", ",".join(values[i:i+24])), start, "constant table"


def write_document(stream, guard, name, text, style):
    records = bytearray()
    for key, line, _ in keys(guard, text, style, source=True):
        records.extend(RECORD.pack(key, line))
    if records:
        stream.write(json.dumps([name, len(records)]).encode() + b"\n")
        stream.write(records)


def freeze(guard, directory, output):
    """Read the archive inventory in the private build directory. Never extract archive paths."""
    config = json.loads((directory / "sources.json").read_text(encoding="utf-8"))
    with tarfile.open(directory / config["baseline"]) as base:
        paths = sorted(m.name for m in base if m.isfile() and guard.is_clean_path(m.name))
    seen = set()
    with output.open("xb") as stream:
        stream.write(json.dumps(paths).encode() + b"\n")
        for archive, tag, pattern, strip in config["sources"]:
            count = 0
            with tarfile.open(directory / archive, "r|*") as source:
                for item in source:
                    if not item.isfile():
                        continue
                    name = item.name.split("/", strip)[-1]
                    if not re.match(pattern, name):
                        continue
                    style = guard.code_style(name)
                    if name.endswith((".zig", ".rs", ".swift", ".cuh", ".glsl", ".hlsl", ".wgsl", ".in")):
                        style = "c"
                    elif name.endswith((".diff", ".patch")):
                        style = "diff"
                    elif name.endswith((".jinja", ".j2")):
                        style = "html"
                    if not style:
                        continue
                    data = source.extractfile(item).read()
                    key = (style, hashlib.sha256(data).digest())
                    if b"\0" in data or key in seen:
                        continue
                    seen.add(key)
                    write_document(stream, guard, tag + "/" + name, data.decode("utf-8", "replace"), style)
                    count += 1
            print(tag, count, "unique documents", stream.tell(), "bytes", flush=True)
            if not count:
                raise ValueError("no inputs for " + tag)
    with output.open("rb") as stream:
        print(hashlib.file_digest(stream, "sha256").hexdigest())


def lookup(stream, wanted):
    """Stream records once. Store only the much smaller set of keys of the tree under review."""
    while header := stream.readline():
        name, size = json.loads(header)
        data = stream.read(size)
        if len(data) != size:
            raise ValueError("truncated fingerprint file")
        for key, line in RECORD.iter_unpack(data):
            for rel, start, kind in wanted.pop(key, ()):
                yield rel, start, kind, name, line, key


def target_keys(guard, rel, text, style):
    if rel.startswith(guard.SPEC_DIR):
        yield from spec_keys(text)
    if not style and rel.endswith((".jinja", ".j2", ".md", ".txt", ".json", ".spec")):
        style = "html"
    if style:
        yield from keys(guard, text, style)


def add_baseline(guard, directory, raw, output):
    """Pin counts of existing hits, per path, from the original archive only."""
    config = json.loads((directory / "sources.json").read_text(encoding="utf-8"))
    wanted, counts = {}, {}
    with raw.open("rb") as index:
        paths = set(json.loads(index.readline()))
        with tarfile.open(directory / config["baseline"]) as base:
            for item in base:
                rel = item.name
                if rel not in paths:
                    continue
                old = counts[rel] = Counter()
                data = base.extractfile(item).read()
                if b"\0" in data:
                    continue
                text = data.decode("utf-8", "replace")
                if rel.startswith("serve/web/") or rel.startswith("serve/test_") or rel == "tools/ci/t1.py":
                    for row in text.splitlines():
                        if guard._MASK_RE.search(row):
                            old[digest(b"word", row).hex()] += len(guard._MASK_RE.findall(row))
                if rel.endswith(".py") and (rel == "tools/ci/t1.py" or rel.startswith(("serve/test_", "tools/test_"))):
                    for node in ast.walk(ast.parse(text)):
                        if isinstance(node, (ast.Import, ast.ImportFrom)):
                            for alias in node.names:
                                old[import_key(node, alias).hex()] += 1
                        elif isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", None)) in (
                                "spec_from_file_location", "__import__", "import_module"):
                            old[digest(b"import", ast.dump(node)).hex()] += 1
                for key, line, kind in target_keys(guard, rel, text, guard.clean_style(rel, text)):
                    wanted.setdefault(key, []).append((rel, line, kind))
        for rel, _, _, _, _, key in lookup(index, wanted):
            counts[rel][key.hex()] += 1
        index.seek(0)
        index.readline()
        with output.open("xb") as stream:
            stream.write(json.dumps(counts, sort_keys=True).encode() + b"\n")
            shutil.copyfileobj(index, stream)
    with output.open("rb") as stream:
        print(hashlib.file_digest(stream, "sha256").hexdigest())


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    import check_clean

    parser = argparse.ArgumentParser(description="Build a private fingerprint file from pinned source archives")
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.directory / "records.bin"
    if not raw.exists():
        freeze(check_clean, args.directory, raw)
    add_baseline(check_clean, args.directory, raw, args.output)
