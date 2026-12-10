#!/usr/bin/env python3
"""isa_check.py - static ISA checker for gfx906 (MI50 / Vega20) kernels.

Why this file exists
--------------------
Up to A083/A087/A044 we counted ISA by hand (grep on a --save-temps dump, per kernel,
per posten).  That is mechanical work done by a human and it does not scale: a kernel
that is not counted is not ranked, and a posten that re-counts burns turns.  This tool
does the whole count for every kernel in a translation unit and turns the four regime
categories of the system prompt into warnings with an exit code, so a chain can gate on
it.

It never touches the GPU.  It only compiles (CPU) and reads text.

Input modes
-----------
  --s FILE.s [...]            parse existing AMDGCN assembly (from --save-temps)
  --src FILE.cu --flags F     compile one TU with hipcc --save-temps (F = a CMake
                              flags.make of a HIP target), then parse
  --scan BUILD_DIR            walk every HIP target of a CMake build (DependInfo.cmake
                              lists the sources, flags.make gives defines/includes),
                              compile TU by TU into a cache dir, parse, print one table
      --only REGEX            restrict --scan to sources matching REGEX
      --jobs N                parallel compiles (default 1; the box shares CPU with the
                              production serve, keep it at 1 unless the box is free)

Output
------
  one row per kernel:
    Kernel | Instr | VGPR | SGPR | LDS-B | Spill | Waves/SIMD | waitcnt | vmcnt |
    lgkmcnt | ds_rd/wr | v_dot4 | barriers | B/mem-instr | Regime
  then the warnings, then (with --json) the same rows as JSON.

Reference gate (A116, binding)
------------------------------
  --verify refs.json         refs.json = [{"s": "...", "kernel": "regex",
                                           "expect": {"instr":1653, "vgpr":77, ...}}]
  Exit 0 only if every expectation is met.  The three numbers the chain demands:
    A083  mul_mat_q<IQ2_S,64>  lds_waits 98  (s_waitcnt total 106, vmcnt!=0 -> 8)
    A087  moe_down_win<22,4,0> scratch 233 B, 64 VGPR, LDS 9728 B
    A044/A082 mv_kernel_t<14>  vgpr 23, instr 205, spill 0

Definitions (so two people count the same thing)
-----------------------------------------------
  instr        instruction lines of the kernel body (label .. .end_amdhsa_kernel),
               directives excluded, s_endpgm included  -> reproduces A083's 1653
  vgpr/sgpr    .amdhsa_next_free_vgpr / _sgpr (== register count, verified: J=64 -> 77
               which is A083's number; mv_kernel_t<14> -> 23 which is A082's)
  lds_bytes    .amdhsa_group_segment_fixed_size
  scratch      .amdhsa_private_segment_fixed_size, or the "Scratch size [bytes/lane]"
               of -Rpass-analysis=kernel-resource-usage when present (dynamic spills do
               not show up in the fixed size)
  spill        instructions using scratch_load*/scratch_store* (dynamic spills)
  waves/SIMD   16384/(vgpr*64), capped at 10 (gfx906: 16384 VGPR per SIMD, 64 lanes)
  waitcnt      every s_waitcnt
  vmcnt        s_waitcnt lines carrying vmcnt(N), and vmcnt!=0 separately
  lgkmcnt      s_waitcnt lines carrying lgkmcnt(N)
  lds_waits    == waitcnt - (vmcnt!=0)  -> "waits that are not global-memory waits".
               A083 said "106 waits, only 8 with vmcnt!=0, so ~98 are LDS round trips";
               106-8 = 98 is exactly this field.  It is a *lower bound* on LDS waits
               (a wait can carry both counters), which is what A083 claimed.
  ds_rd/wr     ds_read* / ds_write*
  B/mem-instr  sum of the operand size of every memory instruction / number of memory
               instructions.  < 1 B means the kernel is issuing loads that move less than
               a byte each: a scalar-address storm, not a bandwidth kernel.
  Regime       with --us/--class-gbs: measured bytes/us against 85 % of the class rate.
               Without: static proxy (BARRIER if >=4 barriers, ISSUE if waits/instr
               < 0.05, else LATENCY) and the row says "proxy".  A proxy regime is a
               hint for the next posten, not a measurement - say so when quoting it.

Warnings (exit code 1)
----------------------
  W1 waves/SIMD < 4 while the regime is LATENCY
  W2 lds_waits >= 50 % of all waits
  W3 B/mem-instr < 1
  W4 spill > 0 with VGPR <= 64
  W5 VGPR sits just at a wave boundary (the next wave needs only a few registers fewer)

Exit codes: 0 = all clean, 1 = warnings, 2 = tool/parse error.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import tempfile

HIPCC = "/usr/bin/hipcc"
WAVE_SIZE = 64
VGPR_PER_SIMD = 16384
MAX_WAVES_PER_SIMD = 10
CEILING_GBS = 775.0  # measured pure read, d207 - the number to compare against

# ---------------------------------------------------------------- assembly parsing

LABEL_RE = re.compile(r"^([A-Za-z_$][A-Za-z0-9_$.@]*):")            # top level only
INST_RE = re.compile(r"^\t([a-z][a-z0-9_.]*)(\s|;|$)")
META_RE = re.compile(r"^\t\.amdhsa_kernel\s+(\S+)")

MEM_PREFIX = ("buffer_", "global_", "flat_", "ds_", "scratch_", "s_load", "s_store",
              "s_buffer", "s_atomic", "image_", "s_dcache")

# operand size of a memory instruction, most specific first
SIZE_RULES = [
    ("x16", 64), ("x8", 32), ("x4", 16), ("x2", 8),
    ("b128", 16), ("b256", 32), ("b96", 12), ("b64", 8),
    ("dword", 4), ("b32", 4), ("ushort", 2), ("ubyte", 1), ("sbyte", 1), ("f16", 2),
]
# ds_read2_*/ds_write2_* move two dwords; the "2" is not an x2 suffix
TWO_DWORD = ("ds_read2", "ds_write2", "ds_read2st64", "ds_write2st64")


def mem_bytes(op: str) -> int:
    for pref in TWO_DWORD:
        if op.startswith(pref):
            return 8
    for key, size in SIZE_RULES:
        if key in op:
            return size
    return 4


class Kern:
    def __init__(self, name: str, sfile: str, line: int):
        self.name, self.sfile, self.line = name, sfile, line
        self.body: list[str] = []
        self.meta: dict[str, str] = {}
        self.res: dict[str, float] = {}     # from -Rpass-analysis=kernel-resource-usage
        self.stats: dict[str, float] = {}

    # ---- raw counts
    def compute(self) -> None:
        ins = self.body
        ops = [l.strip().split()[0] for l in ins]
        mem = [o for o in ops if o.startswith(MEM_PREFIX)]
        waits = [l for l in ins if "s_waitcnt" in l]
        vm_nz = [l for l in waits if re.search(r"vmcnt\([1-9]", l)]
        vm_any = [l for l in waits if "vmcnt(" in l]
        lg_any = [l for l in waits if "lgkmcnt(" in l]

        s = self.stats
        s["instr"] = len(ins)
        s["mem_instr"] = len(mem)
        s["mem_bytes"] = sum(mem_bytes(o) for o in mem)
        s["bytes_per_mem"] = (s["mem_bytes"] / len(mem)) if mem else 0.0
        s["waitcnt"] = len(waits)
        s["vmcnt_any"] = len(vm_any)
        s["vmcnt_nz"] = len(vm_nz)
        s["lgkmcnt_any"] = len(lg_any)
        s["lds_waits"] = len(waits) - len(vm_nz)
        s["ds_read"] = sum(o.startswith("ds_read") for o in ops)
        s["ds_write"] = sum(o.startswith("ds_write") for o in ops)
        s["v_dot4"] = sum("v_dot4" in o for o in ops)
        s["v_dot2"] = sum("v_dot2" in o for o in ops)
        s["barriers"] = sum(o.startswith("s_barrier") for o in ops)
        s["spill"] = sum(o.startswith("scratch_") for o in ops)
        s["valu"] = sum(o.startswith("v_") for o in ops)
        # registers: resource-usage remark wins, else the amdhsa metadata
        v = self.res.get("vgpr")
        if v is None:
            nf = int(self.meta.get(".amdhsa_next_free_vgpr", "0") or 0)
            v = nf
        s["vgpr"] = int(v)
        sg = self.res.get("sgpr")
        if sg is None:
            sg = int(self.meta.get(".amdhsa_next_free_sgpr", "0") or 0)
        s["sgpr"] = int(sg)
        lds = self.res.get("lds")
        if lds is None:
            lds = int(self.meta.get(".amdhsa_group_segment_fixed_size", "0") or 0)
        s["lds_bytes"] = int(lds)
        scr = self.res.get("scratch")
        if scr is None:
            scr = int(self.meta.get(".amdhsa_private_segment_fixed_size", "0") or 0)
        s["scratch_bytes"] = int(scr)
        s["spill_bytes"] = int(self.res.get("spill_bytes", 0) or 0)
        s["occ_waves_remark"] = int(self.res.get("occ_waves", 0) or 0)

        s["waves_per_simd"] = min(MAX_WAVES_PER_SIMD,
                                  VGPR_PER_SIMD // (s["vgpr"] * WAVE_SIZE)) if s["vgpr"] else 0

    def regime(self, us: float | None, class_gbs: float) -> tuple[str, str]:
        s = self.stats
        if us:
            bu = s["mem_bytes"] / us          # static bytes per call / measured us
            if bu >= 0.85 * class_gbs * 1000.0:
                return "BYTES", "measured"
        if s["barriers"] >= 4:
            return "BARRIER", "proxy"
        if s["instr"] and s["waitcnt"] / s["instr"] < 0.05:
            return "ISSUE", "proxy"
        return "LATENCY", "proxy"

    def warnings(self, us: float | None, class_gbs: float) -> list[str]:
        s = self.stats
        reg, src = self.regime(us, class_gbs)
        w = []
        if s["occ_waves_remark"] and s["occ_waves_remark"] != s["waves_per_simd"]:
            w.append(f"W0 checker disagrees with the compiler: occupancy remark "
                     f"{s['occ_waves_remark']} vs VGPR-derived {s['waves_per_simd']}")
        if s["waves_per_simd"] < 4 and reg == "LATENCY":
            w.append(f"W1 waves/SIMD {s['waves_per_simd']} < 4 in a LATENCY kernel "
                     f"(VGPR {s['vgpr']}) - dependent depth has no other wave to hide it")
        if s["waitcnt"] and s["lds_waits"] >= 0.5 * s["waitcnt"]:
            w.append(f"W2 {s['lds_waits']}/{s['waitcnt']} waits are non-vmcnt "
                     f"(LDS round trips) - batching the ds_reads is the lever")
        if s["mem_instr"] and s["bytes_per_mem"] < 1:
            w.append(f"W3 {s['bytes_per_mem']:.2f} B per memory instruction < 1 B")
        if s["spill_bytes"] and s["vgpr"] <= 64:
            w.append(f"W4 {s['spill_bytes']} B spill per lane at {s['vgpr']} VGPR - the "
                     f"launch bound, not the algorithm, is squeezing this kernel")
        elif s["spill"] and s["vgpr"] <= 64:
            w.append(f"W4 {s['spill']} scratch ops at {s['vgpr']} VGPR - the launch bound, "
                     f"not the algorithm, is squeezing this kernel")
        if s["vgpr"]:
            per = s["vgpr"] * WAVE_SIZE
            rem = VGPR_PER_SIMD % per
            if rem > 0.85 * per:
                need = VGPR_PER_SIMD // (s["waves_per_simd"] + 1) // WAVE_SIZE
                w.append(f"W5 VGPR {s['vgpr']} sits at a wave boundary - "
                         f"{s['vgpr'] - need} registers fewer would buy wave "
                         f"{s['waves_per_simd'] + 1}")
        return w


def parse_s(path: str) -> list[Kern]:
    kerns: list[Kern] = []
    cur_label = None
    body: list[str] = []
    pending: Kern | None = None
    with open(path, "r", errors="replace") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.rstrip("\n")
            m = LABEL_RE.match(line)
            if m and not line.startswith(".L"):
                cur_label = m.group(1)
                body = []
                continue
            mk = META_RE.match(line)
            if mk:
                pending = Kern(mk.group(1), path, lineno)
                continue
            if line.startswith("\t.end_amdhsa_kernel"):
                if pending is not None:
                    pending.body = body
                    kerns.append(pending)
                pending = None
                body = []          # everything after the descriptor is padding
                continue
            if pending is not None and line.startswith("\t\t.amdhsa_"):
                p = line.split()
                pending.meta[p[0]] = p[1] if len(p) > 1 else ""
                continue
            mi = INST_RE.match(line)
            if mi and cur_label is not None:
                body.append(line)
    return kerns


# ---------------------------------------------------------------- resource remarks

RES_RE = re.compile(
    r"remark:\s*\S+:\s+Function Name:\s*(\S+)\s*\[-Rpass-analysis")
KV_RE = re.compile(r"remark:\s*\S+:\s+([A-Za-z][A-Za-z0-9 /\[\]]*?):\s*(-?\d+)\s*\[-Rpass-analysis")
# remark keys seen on ROCm 7.2.4 (clang 22): "VGPRs", "TotalSGPRs", "VGPRs Spill",
# "SGPRs Spill", "ScratchSize [bytes/lane]", "LDS Size [bytes/block]",
# "Occupancy [waves/SIMD]", "Dynamic Stack".  A083 quoted "233 B Scratch je Lane" -
# that is in fact "VGPRs Spill: 233" (spill bytes), not ScratchSize (272 for the same
# kernel): the checker reports both so the wording can be fixed.
RES_MAP = {"VGPRs": "vgpr", "TotalSGPRs": "sgpr", "VGPRs Spill": "spill_bytes",
           "SGPRs Spill": "sgpr_spill_bytes",
           "ScratchSize [bytes/lane]": "scratch", "LDS Size [bytes/block]": "lds",
           "Occupancy [waves/SIMD]": "occ_waves"}


def attach_resources(kerns: list[Kern], text: str) -> int:
    """-Rpass-analysis=kernel-resource-usage text -> per kernel resources (by name)."""
    byname = {k.name: k for k in kerns}
    seen = 0
    cur: Kern | None = None
    for line in text.splitlines():
        m = RES_RE.search(line)
        if m:
            cur = byname.get(m.group(1))
            if cur is not None:
                cur.res = {}
                seen += 1
            continue
        if cur is None:
            continue
        kv = KV_RE.search(line)
        if not kv:
            continue
        key = kv.group(1).strip()
        if key in RES_MAP:
            try:
                cur.res[RES_MAP[key]] = int(kv.group(2))
            except ValueError:
                pass
    return seen


# ---------------------------------------------------------------- compiling

def flags_from_make(path: str) -> tuple[list[str], list[str], list[str]]:
    d, i, f = [], [], []
    txt = open(path).read()
    for key, dst in (("HIP_DEFINES", d), ("HIP_INCLUDES", i), ("HIP_FLAGS", f)):
        m = re.search(rf"^{key} = (.*)$", txt, re.M)
        if m:
            dst.extend([t.replace('\\"', '"') for t in m.group(1).split()])
    return d, i, f


def compile_tu(src: str, flagsmake: str, outdir: str, jobs_note: str = "") -> tuple[str, str]:
    """Compile one TU with --save-temps; returns (path to amdgcn .s, stderr text)."""
    os.makedirs(outdir, exist_ok=True)
    d, i, f = flags_from_make(flagsmake)
    base = os.path.basename(src)
    stem = os.path.splitext(base)[0]
    out = os.path.join(outdir, stem + ".o")
    sfile = os.path.join(outdir, stem + "-hip-amdgcn-amd-amdhsa-gfx906.s")
    cmd = ([HIPCC] + d + i + f + ["-Rpass-analysis=kernel-resource-usage",
                                  "--save-temps", "-c", src, "-o", out])
    errfile = os.path.join(outdir, stem + ".err")
    if os.path.exists(sfile) and os.path.getsize(sfile) > 0:
        # cached: the resource remarks were saved next to the assembly
        return sfile, (open(errfile, errors="replace").read()
                       if os.path.exists(errfile) else "")
    p = subprocess.run(cmd, cwd=outdir, capture_output=True, text=True)
    with open(errfile, "w") as fh:
        fh.write(p.stderr)
    if p.returncode != 0:
        raise RuntimeError(f"hipcc failed for {src}\n{p.stderr[-3000:]}")
    return sfile, p.stderr


def scan_sources(build_dir: str, only: str | None) -> list[tuple[str, str]]:
    """[(source .cu, flags.make)] for every HIP target in a CMake build."""
    out = []
    pat = re.compile(only) if only else None
    for depend in glob.glob(os.path.join(build_dir, "**", "CMakeFiles", "*.dir",
                                         "DependInfo.cmake"), recursive=True):
        flags = os.path.join(os.path.dirname(depend), "flags.make")
        if not os.path.exists(flags):
            continue
        d, _, f = flags_from_make(flags)
        if not f:      # not a HIP target
            continue
        txt = open(depend).read()
        for src in re.findall(r'"([^"]+\.(?:cu|hip|cpp))"', txt):
            if not src.endswith((".cu", ".hip")):
                continue
            if pat and not pat.search(src):
                continue
            out.append((src, flags))
    return sorted(set(out))


# ---------------------------------------------------------------- reporting

COLS = ["Kernel", "Instr", "VGPR", "SGPR", "LDS-B", "Spill", "SpillB", "W/SIMD",
        "waitcnt", "vmcnt", "lgkm", "ds_rd/wr", "v_dot4", "bar", "B/mem", "Regime"]


def row_of(k: Kern, us: float | None, class_gbs: float) -> list[str]:
    s = k.stats
    reg, src = k.regime(us, class_gbs)
    short = k.name if len(k.name) <= 52 else k.name[:49] + "..."
    return [short, str(s["instr"]), str(s["vgpr"]), str(s["sgpr"]), str(s["lds_bytes"]),
            str(s["spill"]), str(s["spill_bytes"]), str(s["waves_per_simd"]),
            str(s["waitcnt"]), f"{s['vmcnt_any']}", f"{s['lgkmcnt_any']}",
            f"{s['ds_read']}/{s['ds_write']}", str(s["v_dot4"]), str(s["barriers"]),
            f"{s['bytes_per_mem']:.1f}", reg + ("" if src == "measured" else "*")]


def print_table(rows: list[list[str]], out=sys.stdout) -> None:
    widths = [max(len(c) for c in col) for col in zip(COLS, *rows)] if rows else []
    fmt = "  ".join("{:<%d}" % w for w in widths)
    print(fmt.format(*COLS), file=out)
    print(fmt.format(*["-" * w for w in widths]), file=out)
    for r in rows:
        print(fmt.format(*r), file=out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s", nargs="*", default=[], help="parse existing .s files")
    ap.add_argument("--src", nargs="*", default=[], help=".cu sources to compile")
    ap.add_argument("--flags", help="flags.make of the target that owns --src")
    ap.add_argument("--scan", help="CMake build dir: all HIP targets")
    ap.add_argument("--only", help="regex on source paths for --scan")
    ap.add_argument("--cache", default="/root/a116w1/isa-cache", help="build cache dir")
    ap.add_argument("--kernel", help="regex filter on kernel names")
    ap.add_argument("--min-instr", type=int, default=0, help="hide kernels below N instr")
    ap.add_argument("--us", type=float, help="measured us per call -> measured regime")
    ap.add_argument("--class-gbs", type=float, default=CEILING_GBS)
    ap.add_argument("--json", help="write rows as JSON here")
    ap.add_argument("--verify", help="refs.json with expected values (exit 0 = match)")
    ap.add_argument("--no-warn", action="store_true")
    a = ap.parse_args(argv)

    kerns: list[Kern] = []
    try:
        for s in a.s:
            ks = parse_s(s)
            # a --save-temps dump usually has the resource remarks next to it
            for ext in (".err", ".log"):
                side = os.path.splitext(s)[0]
                side = side[: -len("-hip-amdgcn-amd-amdhsa-gfx906")] + ext \
                    if side.endswith("-hip-amdgcn-amd-amdhsa-gfx906") else side + ext
                if os.path.exists(side):
                    attach_resources(ks, open(side, errors="replace").read())
                    break
            kerns += ks
        if a.src:
            if not a.flags:
                ap.error("--src needs --flags <flags.make>")
            for src in a.src:
                sfile, err = compile_tu(src, a.flags, a.cache)
                ks = parse_s(sfile)
                attach_resources(ks, err)
                kerns += ks
        if a.scan:
            todo = scan_sources(a.scan, a.only)
            print(f"# scan: {len(todo)} HIP sources", file=sys.stderr)
            for src, flags in todo:
                sfile, err = compile_tu(src, flags, a.cache)
                ks = parse_s(sfile)
                attach_resources(ks, err)
                kerns += ks
    except RuntimeError as e:
        print(f"isa_check: {e}", file=sys.stderr)
        return 2

    if a.kernel:
        rx = re.compile(a.kernel)
        kerns = [k for k in kerns if rx.search(k.name)]
    for k in kerns:
        k.compute()
    if a.min_instr:
        kerns = [k for k in kerns if k.stats["instr"] >= a.min_instr]

    rows = [row_of(k, a.us, a.class_gbs) for k in kerns]
    print_table(rows)

    nwarn = 0
    if not a.no_warn:
        for k in kerns:
            ws = k.warnings(a.us, a.class_gbs)
            if ws:
                nwarn += len(ws)
                print(f"\n{k.name}\n  " + "\n  ".join(ws))

    if a.json:
        out = []
        for k in kerns:
            d = dict(k.stats)
            d["kernel"] = k.name
            d["source"] = k.sfile
            d["regime"], d["regime_source"] = k.regime(a.us, a.class_gbs)
            d["warnings"] = k.warnings(a.us, a.class_gbs)
            out.append(d)
        with open(a.json, "w") as fh:
            json.dump(out, fh, indent=1)
        print(f"\n# json -> {a.json}", file=sys.stderr)

    if a.verify:
        refs = json.load(open(a.verify))
        ok = True
        print("\n# reference gate")
        for r in refs:
            if r.get("note"):
                print(f"  note     {r['note']}")
            ks = [k for k in kerns if re.search(r["kernel"], k.name)
                  and k.sfile.endswith(os.path.basename(r.get("s", "")) or ".s")]
            if not ks:
                ks = [k for k in kerns if re.search(r["kernel"], k.name)]
            if not ks:
                print(f"  MISSING  {r['kernel']}")
                ok = False
                continue
            k = ks[0]
            for field, want in r["expect"].items():
                got = k.stats[field]
                good = abs(got - want) <= max(1e-9, abs(want) * 1e-6)
                ok &= good
                print(f"  {'OK  ' if good else 'FAIL'}  {r['kernel']:<34} "
                      f"{field:<12} Soll {want:<8} Ist {got}")
        return 0 if ok else 1

    return 0 if (a.no_warn or nwarn == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
