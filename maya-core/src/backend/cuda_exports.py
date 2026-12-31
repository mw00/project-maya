# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/packs.md
"""Limit the freshly linked Windows CUDA DLL to the pack entry before signing."""

from mmap import mmap
from pathlib import Path
from struct import pack_into, unpack_from
import sys


def restrict_exports(image):
    def read(fmt, pos):
        return unpack_from("<" + fmt, image, pos)

    pe, = read("I", 60)
    signature, machine, sections = read("4sHH", pe)
    optional = pe + 24
    size, = read("H", pe + 20)
    if (signature != b"PE\0\0" or machine != 0x8664 or read("H", optional) != (0x20B,)
            or size < 152 or read("I", optional + 108)[0] < 5):
        raise ValueError("expected an x64 PE32+ pack")
    if read("II", optional + 144) != (0, 0) or read("I", optional + 64) != (0,):
        raise ValueError("pack export check must run before signing or checksumming")

    def offset(rva, length):
        for i in range(sections):
            start, count, filepos = read("III", optional + size + 40 * i + 12)
            delta = rva - start
            if 0 <= delta and delta + length <= count and filepos + count <= len(image):
                return filepos + delta
        raise ValueError("pack export outside section")

    directory = offset(read("I", optional + 112)[0], 40)
    count, named, addresses, names, ordinals = read("5I", directory + 20)
    if count != named or count not in (1, 2):
        raise ValueError("unexpected CUDA pack export count")
    functions = offset(addresses, count * 4)
    pointers = offset(names, count * 4)
    indices = offset(ordinals, count * 2)
    entry = b"maya_backend_entry_v2\0"
    hint = b"NvOptimusEnablementCuda\0"
    # The PE name table is sorted. Accept only the one known extra export
    # contributed by static CUDA. Never silently drop another public symbol.
    expected = (hint, entry) if count == 2 else (entry,)
    for i, name in enumerate(expected):
        pointer, = read("I", pointers + 4 * i)
        pos = offset(pointer, len(name))
        if image[pos:pos + len(name)] != name:
            raise ValueError("unexpected CUDA pack export")
    slots = read(f"{count}H", indices)
    if sorted(slots) != list(range(count)):
        raise ValueError("invalid CUDA pack ordinals")
    if count == 1:
        return
    # Publish one named slot with the original entry address. The runtime
    # data and code stay in place. The module has no import-library clients.
    address, = read("I", functions + 4 * slots[1])
    pack_into("<II", image, functions, address, 0)
    pack_into("<II", image, pointers, pointer, 0)
    pack_into("<HH", image, indices, 0, 0)
    pack_into("<II", image, directory + 20, 1, 1)


if __name__ == "__main__":
    root, pack = sys.argv[1:]
    path = Path(root) / "packs" / pack / f"maya-backend-{pack}.dll"
    with path.open("r+b") as file, mmap(file.fileno(), 0) as dll:
        restrict_exports(dll)
