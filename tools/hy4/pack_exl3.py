"""tools/hy4/pack_exl3.py - a maya-hy4 pack whose routed experts are an EXL3 (exllamav3) model's.

    python tools/hy4/pack_exl3.py --pack <a maya-hy4 pack of the same model> --experts <EXL3 folder> --out <new folder>

Everything beside the trunk's routed experts stays the GGUF pack's.  Nothing is copied: the new tensors.txt points into
the GGUF files and into the .safetensors files, which are only read.  Both have to stay where they are.
sources.json keeps the size and time of each of them: the engine and maya.sh refuse the pack when one was exchanged since.

The lines for the experts (beside pack_gguf.py's `file` and `t`):
    x <layer> <2 K> <codebook> <inputs> <outputs> <bytes of one expert> <suh svh trellis of gate> <of up> <of down>
    e <layer> <expert> <file> <offset of its first byte>
The nine numbers count from the expert's first byte and hold for all experts of the layer.

Checked before anything is written: every routed expert of the EXL3 model (exl3_read.py), by the tensors' names.  Its other
matrices are not used, whatever their bitrate; how many were passed over is printed.  Then, of the lines that
are to be written: each part of each expert at the place the file's header gives for its name.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import exl3_read as R  # noqa: E402

MUL1 = 2                         # the codebook's number in the engine
COPIED = ("engram.bin", "hy4.txt")
SOURCES = "sources.json"         # (maya.py's PACK_SOURCES: the files in tensors.txt's order)


def plain(e: R.PackError, experts: pathlib.Path) -> R.PackError:
    """The reader's list of tensors with one sentence before it that says what is wrong with the model as a whole."""
    ks = sorted({m[1] for p in e.problems for m in [re.search(r"\.experts\..*\(K ([\d.]+)\), the kernels take", p)] if m}, key=float)
    gone = sum(p.endswith(": missing") for p in e.problems)
    if ks:
        first = "%s: its routed experts are made at K %s. Maya runs K 1.5, 2, 2.5 and 3" % (experts, ", ".join(ks))
    elif gone > R.SHOWN:
        first = ("%s: not a whole EXL3 model of Hy4-Flash, %d of the routed experts' tensors are missing. Another model, or "
                 "a download that is not complete" % (experts, gone))
    else:
        return e
    return R.PackError([first] + e.problems[:3] + (["... and %d more" % (len(e.problems) - 3)] if len(e.problems) > 3 else []))


def expert_lines(m: R.Model, g: dict, first_file: int) -> tuple:
    """(the EXL3 files used, in their lines' order; the x and e lines)"""
    files, lines, bad = {}, [], []
    for il, layer in sorted(m.layers.items()):
        x0 = layer.experts[0]
        if len(set(layer.k2)) != 1:
            bad.append("layer %d: K %s, the engine takes one for all three" % (il, " / ".join(map(R.k_text, layer.k2))))
        bad += ["layer %d, expert %d: its parts lie otherwise than expert 0's" % (il, e)
                for e, x in enumerate(layer.experts) if (x.at, x.bytes) != (x0.at, x0.bytes)]
        at = [v for trellis, suh, svh in x0.at for v in (suh, svh, trellis)]
        lines.append("x %d %d %d %d %d %d %s" % (il, layer.k2[0], MUL1, g["n_expert_latent"], g["n_ff_exp"], x0.bytes,
                                                " ".join(map(str, at))))
        for e, x in enumerate(layer.experts):
            lines.append("e %d %d %d %d" % (il, e, files.setdefault(x.file, first_file + len(files)), x.offset))
    if bad:
        raise R.PackError(bad)
    return list(files), lines


def stamp(f: pathlib.Path) -> dict:
    s = f.stat()
    return {"name": f.name, "size": s.st_size, "mtime_ns": s.st_mtime_ns}


def gguf_stamps(pack: pathlib.Path, lines: list) -> list:
    """The GGUF files' stamps.  One that changed after the GGUF pack was made is refused: its lines would be wrong here too."""
    base = next((x[len("model_dir "):] for x in (pack / "hy4.txt").read_text(encoding="utf-8").splitlines()
                 if x.startswith("model_dir ")), "")
    files = [pathlib.Path(base) / x.split(" ", 2)[2] for x in lines if x.startswith("file ")]
    bad = ["%s: missing" % f for f in files if not f.is_file()]
    if bad:
        raise R.PackError(bad)
    now = [stamp(f) for f in files]
    then = json.loads((pack / SOURCES).read_text(encoding="utf-8"))["files"] if (pack / SOURCES).exists() else []
    made = (pack / "tensors.txt").stat().st_mtime_ns + 60 * 10**9   # (a file the pack has no record of: by its date, as maya.py's pack_stale)
    for f, r in zip(files, now):
        old = [x for x in then if x.get("name") == r["name"]]
        if not any(all(x.get(k) == r[k] for k in r) for x in old) if old else r["mtime_ns"] > made:
            bad.append("%s: changed after the pack %s was made. Run Maya's setup again with --repack first" % (f, pack))
    if bad:
        raise R.PackError(bad)
    return now


def check_lines(text: str, folder: pathlib.Path, g: dict) -> None:
    """The lines read back and held against the headers once more, by name."""
    here = {f.name: R.read_file(f) for f in sorted(folder.glob("*.safetensors"))}
    files, layers, seen, bad = [], {}, set(), []
    for line in text.splitlines():
        tag, *v = line.split()
        if tag == "file":
            files.append(pathlib.Path(line.split(None, 2)[2]))   # (a path may have spaces)
        elif tag == "x":
            layers[int(v[0])] = [int(x) for x in v[5:]]
        elif tag == "e":
            il, e, f, off = map(int, v)
            size, *at = layers[il]
            seen.add((il, e))
            end = 0
            for i, part in enumerate(("suh", "svh", "trellis", "mul1") * 3):
                r, j = divmod(i, 4)
                name = "model.layers.%d.mlp.experts.%d.%s_proj.%s" % (il, e, R.ROLES[r], part)
                t = here[files[f].name].get(name) if files[f].parent == folder else None
                if t is None or j < 3 and t.offset != off + at[3 * r + j]:   # (no place for mul1 in the lines: it counts for the end)
                    bad.append("%s: not where the lines say" % name)
                else:
                    end = max(end, t.offset - off + t.bytes)
            if end != size:
                bad.append("layer %d, expert %d: %d bytes, the lines say %d" % (il, e, end, size))
    want = {(il, e) for il in range(g["n_dense_lead"], g["n_layer"]) for e in range(g["n_expert"])}
    bad += ["layer %d, expert %d: no line" % x for x in sorted(want - seen)]
    if bad:
        raise R.PackError(bad)


def unused_tables(folder: pathlib.Path, used: list) -> list:
    """The files of the folder that hold nothing but the model's n-gram tables: the GGUF files' tables are used."""
    rest = [f for f in sorted(folder.glob("*.safetensors")) if f not in used]
    return [f for f in rest if all(".engram_layer.multi_head_embedding." in n for n in R.read_file(f))]


def write_pack(pack: pathlib.Path, experts: pathlib.Path, out: pathlib.Path) -> dict:
    experts, full = experts.resolve(), out.resolve()
    if full == experts or experts in full.parents:
        raise R.PackError(["%s: inside the EXL3 model's folder, where nothing is written" % out])
    if out.exists():
        raise R.PackError(["%s: there already" % out])
    if not (pack / "hy4.txt").is_file() or not (pack / "tensors.txt").is_file():
        raise R.PackError(["%s: no Maya pack of Hy4-Flash there. Set the model up with Maya first (Maya-S): its pack is the "
                           "folder maya-hy4 beside its GGUF files" % pack])
    if not experts.is_dir():
        raise R.PackError(["%s: no such folder" % experts])
    g = R.read_geometry(pack / "hy4.txt")
    old = (pack / "tensors.txt").read_text(encoding="utf-8").splitlines()
    stamps = gguf_stamps(pack, old)
    before = {f.name: stamp(f) for f in experts.glob("*.safetensors")}       # (before they are read: a later change shows)
    try:
        m = R.read_experts(pack / "hy4.txt", experts)
    except R.PackError as e:
        raise plain(e, experts) from None
    if any(x.split()[:1] in (["x"], ["e"]) for x in old):
        raise R.PackError(["%s: has EXL3 experts itself, a GGUF pack is expected" % pack])
    dropped, kept = [], []
    for line in old:
        n = re.match(r"t blk\.(\d+)\.ffn_(gate|up|down)_exps\.", line)
        (dropped if n and int(n[1]) < g["n_layer"] else kept).append(line)
    if len(dropped) != 3 * (g["n_layer"] - g["n_dense_lead"]):
        raise R.PackError(["%s: %d tensors of routed experts, not 3 a layer" % (pack, len(dropped))])
    n_files = sum(x.startswith("file ") for x in kept)
    files, lines = expert_lines(m, g, n_files)
    if any(str(f) != " ".join(str(f).splitlines()) or str(f) != str(f).strip() for f in files):
        raise R.PackError(["%s: a line break in the path, which tensors.txt cannot hold" % experts])
    kept[n_files:n_files] = ["file %d %s" % (n_files + i, f) for i, f in enumerate(files)]
    text = "\n".join(kept + lines) + "\n"
    if [x.split()[1] for x in kept[:n_files + len(files)]] != [str(i) for i in range(n_files + len(files))]:
        raise R.PackError(["%s/tensors.txt: its files are not its first lines, in order" % pack])
    check_lines(text, experts, g)
    out.mkdir(parents=True)
    for name in COPIED:
        if (pack / name).exists():
            shutil.copyfile(pack / name, out / name)
    if (pack / "tokenizer").is_dir():
        shutil.copytree(pack / "tokenizer", out / "tokenizer")
    (out / SOURCES).write_text(json.dumps({"exl3": str(experts), "files": stamps + [before[f.name] for f in files]}, indent=1),
                               encoding="utf-8")
    (out / "tensors.txt").write_text(text, encoding="utf-8")     # (last: the file the engine looks for)
    every = [x for layer in m.layers.values() for x in layer.experts]
    return dict(k2=sorted({x.k2[0] for x in m.layers.values()}), experts=len(every), bytes=sum(x.bytes for x in every),
                files=len(files), skipped=R.skipped_text(m), tables=unused_tables(experts, files), size=sum(f.stat().st_size for f in out.rglob("*") if f.is_file()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--pack", type=pathlib.Path, required=True, help="a GGUF pack of the same model (pack_gguf.py)")
    ap.add_argument("--experts", type=pathlib.Path, required=True, help="the EXL3 model's folder (read only)")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="the new pack's folder, not there yet")
    a = ap.parse_args()
    try:
        r = write_pack(a.pack, a.experts, a.out)
    except (R.PackError, OSError) as e:
        print("pack_exl3: %s" % e, file=sys.stderr)
        return 1
    print("%s: %d experts at K %s, %.2f GB in %d files, not copied. The pack itself: %.1f MB" %
          (a.out, r["experts"], ", ".join(map(R.k_text, r["k2"])), r["bytes"] / 1e9, r["files"], r["size"] / 1e6))
    print(r["skipped"])
    for f in r["tables"]:
        print("%s (%.1f GB) is not needed: the n-gram tables come from the GGUF files set up before" %
              (f.name, f.stat().st_size / 1e9))
    return 0


if __name__ == "__main__":
    sys.exit(main())
