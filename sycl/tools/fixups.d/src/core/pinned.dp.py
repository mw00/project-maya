import re

BODY = re.compile(
    r"(PinnedArena::PinnedArena\(uint64_t bytes, const std::vector<uint64_t> &bounds,\n"
    r"                         uint64_t max_pinned_bytes\) try\n"
    r"    : capacity\(bytes\) \{\n)"
    r".*?"                                   # maya's: a reservation, then its registration for the device
    r"(\n\}\ncatch \(sycl::exception const &exc\) \{)", re.S)
RESERVATION = re.compile(r"namespace \{\n\n// A 2 MB-aligned reservation\..*?\n\}  // namespace\n\n", re.S)
PORTED = (
    "    if (bytes == 0) return;\n"
    "    base = maya::gpuport::host_arena(bytes, note);\n"
    "    if (base == nullptr) return;\n"
    "    backing = PageBacking::PinnedByCuda;\n"
    "    registered_bytes = bytes;              // every copy goes straight from it, and no slice is needed\n"
    "    (void) bounds;\n"
    "    (void) max_pinned_bytes;")


def the_runtimes_memory(s):
    if "maya::gpuport::host_arena(bytes, note)" in s:
        return s
    s, n = BODY.subn(lambda m: m.group(1) + PORTED + m.group(2), s, count=1)
    if n != 1:
        raise SystemExit("fixups: PinnedArena's constructor no longer opens as it did (tools/fixups.d/src/core/pinned.dp.py)")
    return RESERVATION.sub("", s, count=1)


def apply(edit, sub, replaced, calls):
    # The expert arena. maya maps it (large pages, its NUMA nodes) and registers it for the device, which Level Zero
    # cannot: the tool wrote 0 for the registration, and the engine, told the arena is registered, maps it for the
    # device and copies every expert from that mapping - and a kernel may read it. The arena is the runtime's host
    # memory instead (maya::gpuport::host_arena): page-locked for the device, the whole of it, so no slices.
    edit(the_runtimes_memory)
    edit(replaced("        release(base, capacity);\n",
                  "        maya::gpuport::host_arena_release(base, capacity);\n"))
