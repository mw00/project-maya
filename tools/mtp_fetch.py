"""tools/mtp_fetch.py - plan v0.3, P0.3/P6: the MTP block from the BF16 checkpoint, without the checkpoint.

Strata's Qwen GGUF ships no MTP head. The BF16 checkpoint (Qwen/Qwen3.8-Flash-Next, 360 GB in 131 shards) does:
31 `mtp.*` tensors scattered over 28 shards. Safetensors puts a JSON header (name -> dtype, shape, byte range)
at the start of each shard, so HTTP range requests can read the headers and then only the MTP tensors.

    python tools/mtp_fetch.py inventory --out DIR          # headers only (a few KB per shard)
    python tools/mtp_fetch.py fetch --out DIR [--only SUBSTR]  # the MTP tensors themselves, resumable
    ... [--repo URL]                                       # another checkpoint's (Qwen4-35B-A3B's, pinned)

`fetch` writes one raw file per tensor plus `mtp-manifest.json` (dtype, shape, source shard, byte range,
sha256). It never downloads anything but the ranges named in the headers, CONNECTIONS of them at once. Nothing here
runs a model.

#327: a mirror or proxy that ignores the Range header answers 200 with the whole shard - its JSON header and
unrelated tensors - and a proxy may cut that to the requested length, so neither the size nor a hash of what was
downloaded catches it (the drafter then accepts nothing, silently).  A range read therefore needs a 206 whose
Content-Range is the range asked for.
"""
import argparse
import collections
import concurrent.futures
import hashlib
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.request

REPO = "https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/main/"
DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1, "I64": 8, "I32": 4}
CONNECTIONS = 16                                   # ranges read at once (Strata's default for its downloads)


def get(url, start=None, end=None, retries=6):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "strata-mtp-fetch"})
            if start is not None:
                req.add_header("Range", "bytes=%d-%d" % (start, end))
            with urllib.request.urlopen(req, timeout=120) as r:
                if start is not None:
                    check_range(r.status, r.headers.get("Content-Range"), start, end)
                data = r.read()
            if start is not None and len(data) != end - start + 1:
                raise IOError("short range read: %d of %d" % (len(data), end - start + 1))
            return data
        except Exception as e:  # network errors are retried, then surfaced
            if attempt == retries - 1:
                raise
            time.sleep(min(2 ** attempt, 16))
            print("retry %s: %s" % (url, e), file=sys.stderr)


def ranged(url, start, last, chunk, workers):
    """The bytes start..last of `url` in order, read in `chunk`-sized ranges with `workers` of them in flight.  Each range is
    checked by get() (a 206 with the range asked for), so a server that ignores Range still fails here."""
    spans = []
    pos = start
    while pos <= last:
        spans.append((pos, min(pos + chunk - 1, last)))
        pos = spans[-1][1] + 1
    if workers <= 1 or len(spans) <= 1:
        for a, b in spans:
            yield get(url, a, b)
        return
    todo = iter(spans)
    window = collections.deque()
    # the ranges are handed on in order, so one slow range holds the oldest slot; the connections that are done go on with
    # the next ranges meanwhile (up to `depth` ahead, at most ~512 MiB in memory) instead of waiting for it
    depth = max(workers, min(3 * workers, (512 << 20) // max(chunk, 1)))
    with concurrent.futures.ThreadPoolExecutor(min(workers, len(spans))) as ex:
        for a, b in todo:
            window.append(ex.submit(get, url, a, b))
            if len(window) >= depth:
                break
        while window:
            data = window.popleft().result()
            for a, b in todo:
                window.append(ex.submit(get, url, a, b))
                break
            yield data


def check_range(status, content_range, start, end):
    """#327: a range read is only what was asked for when the server says so: 206 and `bytes START-END/...`."""
    if status != 206:
        raise IOError("range request not honoured: HTTP %s instead of 206 (a mirror or proxy that ignores the Range "
                      "header sends the whole file)" % status)
    want = "bytes %d-%d/" % (start, end)
    if not (content_range or "").strip().startswith(want):
        raise IOError("range request answered with Content-Range %r, not %s..." % (content_range, want))


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def shard_header(shard):
    url = REPO + shard
    n = struct.unpack("<Q", get(url, 0, 7))[0]
    header = json.loads(get(url, 8, 8 + n - 1))
    return 8 + n, header


def inventory(out):
    index = json.loads(get(REPO + "model.safetensors.index.json"))["weight_map"]
    mtp = {k: v for k, v in index.items() if k.startswith("mtp.")}
    rows, total = [], 0
    for shard in sorted(set(mtp.values())):
        base, header = shard_header(shard)
        for name, meta in header.items():
            if name in mtp and mtp[name] == shard:
                a, b = meta["data_offsets"]
                rows.append(dict(name=name, shard=shard, dtype=meta["dtype"], shape=meta["shape"],
                                 start=base + a, end=base + b - 1, bytes=b - a))
                total += b - a
    missing = sorted(set(mtp) - set(r["name"] for r in rows))
    if missing:
        sys.exit("tensors named in the index but absent from their shard headers: %s" % missing)
    rows.sort(key=lambda r: r["name"])
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "mtp-inventory.json"), "w", encoding="utf-8") as f:
        json.dump(dict(repo=REPO, total_bytes=total, tensors=rows), f, indent=1)
    lines = ["# MTP block in the BF16 checkpoint", "", "%d tensors, %.3f GB, in %d shards." % (len(rows), total / 1e9, len(set(r["shard"] for r in rows))), "",
             "| tensor | dtype | shape | MB |", "|---|---|---|---:|"]
    for r in rows:
        lines.append("| `%s` | %s | %s | %.1f |" % (r["name"], r["dtype"], "x".join(map(str, r["shape"])), r["bytes"] / 1e6))
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out, "mtp-inventory.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    return rows


def fetch(out, only):
    inv_path = os.path.join(out, "mtp-inventory.json")
    tdir = os.path.join(out, "tensors")
    inv = None
    if os.path.exists(inv_path):
        try:
            with open(inv_path, encoding="utf-8") as f:
                inv = json.load(f)
        except ValueError:
            inv = None
    # The byte ranges belong to one repository and revision: an inventory read from another is read again, and the
    # tensors fetched from there again too
    same = isinstance(inv, dict) and inv.get("repo") == REPO
    rows = inv["tensors"] if same else inventory(out)
    os.makedirs(tdir, exist_ok=True)
    manifest = []
    workers = CONNECTIONS
    chunk = (16 if workers > 1 else 64) << 20
    for r in rows:
        if only and only not in r["name"]:
            continue
        path = os.path.join(tdir, r["name"] + ".bin")
        if os.path.exists(path) and not same:
            os.remove(path)
        net_fails = 0
        while True:
            have = os.path.getsize(path) if os.path.exists(path) else 0
            if have > r["bytes"]:
                os.remove(path)
                have = 0
            try:
                with open(path, "ab") as f:
                    pos = r["start"] + have
                    for data in ranged(REPO + r["shard"], pos, r["end"], chunk, workers):
                        f.write(data)
                        pos += len(data)
                        print("%s %.0f%%" % (r["name"], 100 * (pos - r["start"]) / r["bytes"]), file=sys.stderr)
            except (OSError, urllib.error.URLError) as e:
                # #3214: a timeout or a dropped connection mid-tensor ends only this try: what was written stays, the next try
                # continues after it with fewer connections (a link that drops 16 at once often holds 4)
                net_fails += 1
                if net_fails > 3:
                    sys.exit("%s: the download keeps failing (%s). Check the connection and try again - what is "
                             "downloaded is kept" % (r["name"], e))
                workers = max(4, workers // 2)
                print("%s: %s - continuing with %d connections (try %d)" % (r["name"], e, workers, net_fails + 1),
                      file=sys.stderr, flush=True)
                time.sleep(min(5 * net_fails, 20))
                continue
            break
        if os.path.getsize(path) != r["bytes"]:
            sys.exit("%s: size %d != %d" % (path, os.path.getsize(path), r["bytes"]))
        manifest.append(dict(r, file=os.path.relpath(path, out), sha256=sha256_of(path)))
    with open(os.path.join(out, "mtp-manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)


def main():
    global REPO
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["inventory", "fetch"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--only")
    ap.add_argument("--repo", help="the BF16 checkpoint's resolve base URL to read the MTP tensors from (default: "
                                   "Qwen/Qwen3.8-Flash-Next's main), e.g. "
                                   "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/<revision>/")
    a = ap.parse_args()
    if a.repo:
        REPO = a.repo if a.repo.endswith("/") else a.repo + "/"
    inventory(a.out) if a.cmd == "inventory" else fetch(a.out, a.only)


if __name__ == "__main__":
    main()
