"""serve/access_log.py - the local access log of API requests and answers.

Chloe's rule: wake up tomorrow with ALL of it - every unique prompt (code blocks and all) and every answer. So
nothing is ever deleted: no log rotation, no store trimming, no size limit. The only saving is that a body that
was already kept is not written again (same SHA-256 -> `body_new: false` / `resp_new: false`): a repeat costs a
hash, not a second copy.

Each unique request body and each response is kept as a READABLE file named `<yyyymmdd-hhmmss>_<sha256>.<ext>`
(.json when it is JSON, .txt for text/SSE, .bin otherwise) in `api-access-bodies/` and `api-access-responses/`
beside the log. The line log (`api-access.jsonl`) has one JSON line per request: time, peer/forwarded IP, path,
HTTP status, a generation's figures, and the hashes/lengths of the kept body and answer.

Nothing here is visible to the endpoint's users: no response header, no field in any API answer, no dashboard
route. The only trace outside the files is one startup line in Maya's own server log.

The context travels on a thread-local (the request's handler thread runs Service.run's generator): nothing is
added to the request dict the engine or an SDK sees. `begin()` sets it and tees the response stream;
Service.run parks its history row on the context; `finish()` keeps the answer, writes the one line, clears it.

On: MAYA_ACCESS_LOG (a path, or 0 for off), or the config's "access_log" (true: api-access.jsonl beside the
config; a path: there). Off when neither is set. The optional caps (log_bytes, store_bytes, body_max) exist but
are 0 = off: with them on, old files would be rotated away or trimmed.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path

_local = threading.local()          # this thread's request context (None outside an API request)


def current():
    """The access context of this thread's request, or None."""
    return getattr(_local, "ctx", None)


class ResponseTee:
    """The handler's wfile: everything goes out as before, and this one response is also kept in memory so it
    can be saved to disk in finish(). (The HTTP headers ride in the same stream; the body is split off later.)"""

    def __init__(self, raw):
        self._raw = raw
        self.data = bytearray()

    def write(self, b):
        self.data += b
        return self._raw.write(b)

    def flush(self):
        return self._raw.flush()

    def __getattr__(self, name):
        return getattr(self._raw, name)


def _ext(data: bytes) -> str:
    if data.lstrip()[:1] in (b"{", b"["):
        return ".json"
    try:
        data.decode("utf-8")
        return ".txt"
    except UnicodeDecodeError:
        return ".bin"


class AccessLog:
    def __init__(self, path, log_bytes=0, backups=3, store_bytes=0, body_max=0):
        self.path = Path(path)
        self.bodies = self.path.with_name(self.path.stem + "-bodies")          # the unique requests
        self.responses = self.path.with_name(self.path.stem + "-responses")    # the unique answers
        self.log_bytes, self.backups = log_bytes, backups      # 0: never rotate (nothing is deleted)
        self.store_bytes, self.body_max = store_bytes, body_max  # 0: no trimming, no hash-only bodies
        self._lock = threading.Lock()
        self._known = set()                                    # hashes already kept (also after a restart)
        for folder in (self.bodies, self.responses):
            if folder.is_dir():
                for p in folder.rglob("*"):
                    m = re.search(r"_([0-9a-f]{64})\.", p.name)
                    if m:
                        self._known.add(m.group(1))

    # -- the request's context -------------------------------------------------------

    def begin(self, handler) -> dict:
        """Start this request's context from the handler (headers, peer) and tee its response."""
        headers = handler.headers
        forwarded = (headers.get("X-Forwarded-For") or "").split(",")[0].strip()
        ctx = {
            "t": time.time(),
            "peer": handler.client_address[0] if handler.client_address else "",
            "ip": (headers.get("X-Real-IP") or "").strip() or forwarded,
            "method": handler.command,
            "path": handler.path.split("?")[0],
            "ua": (headers.get("User-Agent") or "")[:160],
            "status": None,
        }
        tee = ResponseTee(handler.wfile)
        handler.wfile = tee
        ctx["_tee"] = tee
        _local.ctx = ctx
        return ctx

    def clear(self):
        _local.ctx = None

    def store_body(self, ctx, body: bytes) -> None:
        """Keep this request body once, as a readable file; a repeat is only a hash in the line."""
        if ctx.get("body_done"):
            return
        ctx["body_done"] = True
        if not body:
            ctx["body_len"] = 0
            return
        self._store(ctx, "body", body, ctx["t"])

    def capture_response(self, ctx) -> None:
        """The answer this request got (headers split off): keep it once, like the request body."""
        tee = ctx.get("_tee")
        if tee is None:
            return
        data = bytes(tee.data)
        body = data.split(b"\r\n\r\n", 1)[1] if b"\r\n\r\n" in data else data
        if body:
            self._store(ctx, "resp", body, time.time())

    def _store(self, ctx, kind: str, data: bytes, stamp: float) -> None:
        folder = self.bodies if kind == "body" else self.responses
        digest = hashlib.sha256(data).hexdigest()
        ctx[kind + "_sha"] = digest
        ctx[kind + "_len"] = len(data)
        if self.body_max and kind == "body" and len(data) > self.body_max:
            return                                  # (only when body_max is set: hash + size, not kept)
        with self._lock:
            if digest in self._known:
                ctx[kind + "_new"] = False          # already kept: no second copy, ever
                return
            folder.mkdir(parents=True, exist_ok=True)
            name = time.strftime("%Y%m%d-%H%M%S", time.localtime(stamp)) + f"_{digest}{_ext(data)}"
            target = folder / name
            fd, tmp = tempfile.mkstemp(dir=str(folder), suffix=".tmp")
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(data)
                os.replace(tmp, target)
            except Exception:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
            self._known.add(digest)
            ctx[kind + "_new"] = True               # a new unique body/answer: one readable copy, kept
            if self.store_bytes:
                self._trim_store()                  # only when store_bytes is set (default: nothing is deleted)

    # -- the line ---------------------------------------------------------------------

    def note(self, ctx) -> None:
        """Write this request's line. ctx['row'] is Service.run's history row when a generation ran (its
        figures); without it the request never reached a generation (a rejection, a poll)."""
        with self._lock:
            if ctx.get("noted"):
                return
            ctx["noted"] = True
            rec = {
                "t": round(ctx["t"], 3),
                "iso": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ctx["t"])),
                "peer": ctx.get("peer", ""),
                "ip": ctx.get("ip", ""),
                "method": ctx.get("method", ""),
                "path": ctx.get("path", ""),
                "ua": ctx.get("ua", ""),
            }
            if ctx.get("status") is not None:
                rec["status"] = ctx["status"]
            row = ctx.get("row")
            if row:
                for k in ("api", "model", "finish", "prompt_tokens", "reused", "output_tokens", "duration_s",
                          "prompt_ms", "decode_ms", "decode_tok_s", "prefill_tok_s", "queued_s"):
                    if k in row:
                        rec[k] = row[k]
            for kind in ("body", "resp"):
                if ctx.get(kind + "_len"):
                    rec[kind + "_len"] = ctx[kind + "_len"]
                if ctx.get(kind + "_sha"):
                    rec[kind + "_sha"] = ctx[kind + "_sha"]
                    if ctx.get(kind + "_new") is not None:
                        rec[kind + "_new"] = ctx[kind + "_new"]   # false: this exact data was already kept
            self._append(rec)

    def _append(self, rec: dict) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.log_bytes and self.path.exists() and self.path.stat().st_size > self.log_bytes:
                self._rotate()                      # only when log_bytes is set (default: never, nothing deleted)
            line = json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n"
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line)
        except Exception:
            pass                                    # the log must never break a request

    def _rotate(self) -> None:
        p = self.path
        for i in range(self.backups - 1, 0, -1):
            src, dst = Path(f"{p}.{i}"), Path(f"{p}.{i + 1}")
            if src.exists():
                try:
                    src.replace(dst)
                except OSError:
                    pass
        if p.exists():
            try:
                p.replace(f"{p}.1")
            except OSError:
                pass

    # -- optional caps (off by default: Chloe wants everything kept) --------------------

    def _scan_store(self):
        files, total = [], 0
        for folder in (self.bodies, self.responses):
            if folder.is_dir():
                for root, _dirs, names in os.walk(folder):
                    for name in names:
                        if not name.endswith(".tmp"):
                            p = Path(root) / name
                            try:
                                st = p.stat()
                            except OSError:
                                continue
                            files.append((st.st_mtime, p))
                            total += st.st_size
        return files, total

    def _trim_store(self) -> None:
        """Only with store_bytes set: oldest first, until back under the cap."""
        files, total = self._scan_store()
        files.sort(key=lambda item: item[0])
        for _mtime, p in files:
            if total <= self.store_bytes * 0.9:
                break
            try:
                size = p.stat().st_size
                p.unlink()
            except OSError:
                continue
            total -= size
            m = re.search(r"_([0-9a-f]{64})\.", p.name)
            if m:
                self._known.discard(m.group(1))     # it is gone: a later repeat may keep a fresh copy


def from_config(cfg: dict, config_path=None, environ=None):
    """The access log from MAYA_ACCESS_LOG / the config's "access_log"; None when it is off."""
    env = (environ if environ is not None else os.environ).get("MAYA_ACCESS_LOG", "")
    if env == "0":
        return None
    setting = env if env else cfg.get("access_log")
    if not setting:
        return None
    if setting is True:
        setting = (str(Path(config_path).parent / "api-access.jsonl") if config_path
                   else "api-access.jsonl")
    return AccessLog(str(setting))
