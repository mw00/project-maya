# mkbase.py : the Intel Hy4 gate's forced token sequences and their --kld carrier files.
#
#   mkbase.py ids <repo> <tokenizer dir> <n_ctx> NAME=FILE...   -> seqs/NAME.ids (n_ctx ids: FILE's text from its
#                                                                  start as one user turn, the pack's chat template)
#   mkbase.py base <n_ctx> OUT NAME...                          -> OUT: a --kld base (the _logits_ layout maya-hy4's
#                                                                  --kld reads), the chunks = seqs/NAME.ids, logits zero
#
# The base only carries the tokens: `maya-hy4 --kld BASE --kld-save REF` writes a real reference (its KL line against
# the zero rows means nothing); then `--kld REF` scores another build / setting against it, or cmpkld.py compares two
# saved files offline.  The `base` step needs no tokenizer (plain Python), so it runs on any machine.
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NV = 120832   # Hy4-Flash's vocabulary (the pack's; maya-hy4 checks it against the file)


def ids_mode(root, tdir, nctx, pairs):
    sys.path[:0] = [str(root), str(root / "tools")]
    import strata_tokenizer as ST
    from serve.frontend import ChatTemplate

    tok = ST.Tokenizer.from_dir(tdir)
    tpl = ChatTemplate(Path(tdir) / "chat_template.jinja")
    (HERE / "seqs").mkdir(exist_ok=True)
    for pr in pairs:
        name, fn = pr.split("=", 1)
        text = Path(fn).read_text(encoding="utf-8", errors="replace")[: nctx * 8]
        ids = tok.encode(tpl.render([{"role": "user", "content": text}], reasoning_effort="no_think"),
                         parse_special=True)
        if len(ids) < nctx:
            sys.exit(f"{name}: only {len(ids)} tokens")
        (HERE / "seqs" / f"{name}.ids").write_text(",".join(map(str, ids[:nctx])), encoding="ascii")
        print(f"{name}: {nctx} of {len(ids)} tokens")


def base_mode(nctx, out, names):
    chunks = []
    for nm in names:
        ids = [int(x) for x in (HERE / "seqs" / f"{nm}.ids").read_text().split(",")]
        if len(ids) < nctx:
            sys.exit(f"{nm}: only {len(ids)} tokens")
        chunks.append(ids[:nctx])
    nv = 2 * ((NV + 1) // 2) + 4
    nrow = nctx - 1 - nctx // 2
    with open(out, "wb") as f:
        f.write(b"_logits_" + struct.pack("<iii", nctx, NV, len(chunks)))
        for c in chunks:
            f.write(struct.pack(f"<{nctx}i", *c))
        zero = bytes(nrow * nv * 2)
        for _ in chunks:
            f.write(zero)
    print(f"{out}: {len(chunks)} chunks of {nctx}, {len(chunks) * nrow} scored positions")


if __name__ == "__main__":
    if sys.argv[1] == "ids":
        ids_mode(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5:])
    else:
        base_mode(int(sys.argv[2]), sys.argv[3], sys.argv[4:])
