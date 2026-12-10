#!/usr/bin/env python3
"""tools/nb43_serve.py - OpenAI-compatible HTTP server wrapping `maya-nb43 --serve`.

Zero external Python dependencies (uses stdlib http.server + struct GGUF vocab reader).
Supports:
  - GET  /health
  - GET  /v1/models
  - POST /v1/completions        (stream: true / false)
  - POST /v1/chat/completions   (stream: true / false; Nanbeige4.3 chat template + <think> splitting)

Example:
  python tools/nb43_serve.py --engine ./build/maya-nb43 --model Nanbeige4.3-3B-Q4_K_M.gguf \
      --draft Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf --port 18091 --ctx 8192 --kv f16
"""
from __future__ import annotations

import argparse
import http.server
import json
import os
import queue
import signal
import struct
import subprocess
import sys
import threading
import time
import uuid
from typing import Dict, List, Optional, Tuple


# ---- Minimal GGUF tokenizer table reader (zero external dependencies) ----
_GGUF_SCALAR_SIZES = {
    0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8,
}


def _read_u32(f) -> int:
    return struct.unpack("<I", f.read(4))[0]


def _read_u64(f) -> int:
    return struct.unpack("<Q", f.read(8))[0]


def _read_str(f) -> str:
    n = _read_u64(f)
    return f.read(n).decode("utf-8", errors="replace")


def _skip_val(f, vtype: int) -> None:
    if vtype == 8:
        n = _read_u64(f)
        f.seek(n, os.SEEK_CUR)
    elif vtype == 9:
        et = _read_u32(f)
        cnt = _read_u64(f)
        if et in _GGUF_SCALAR_SIZES:
            f.seek(cnt * _GGUF_SCALAR_SIZES[et], os.SEEK_CUR)
        else:
            for _ in range(cnt):
                _skip_val(f, et)
    else:
        f.seek(_GGUF_SCALAR_SIZES[vtype], os.SEEK_CUR)


class GgufVocab:
    def __init__(self, gguf_path: str) -> None:
        self.pieces: List[str] = []
        self.bos_id: int = 166100
        self.eos_id: int = 166101
        self.piece_to_id: Dict[str, int] = {}
        self._load(gguf_path)

    def _load(self, path: str) -> None:
        with open(path, "rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                raise ValueError(f"Not a GGUF file: {path}")
            _ver = _read_u32(f)
            _ntens = _read_u64(f)
            nkv = _read_u64(f)
            for _ in range(nkv):
                key = _read_str(f)
                vtype = _read_u32(f)
                if key == "tokenizer.ggml.tokens" and vtype == 9:
                    et = _read_u32(f)
                    cnt = _read_u64(f)
                    assert et == 8
                    self.pieces = [_read_str(f) for _ in range(cnt)]
                elif key == "tokenizer.ggml.bos_token_id" and vtype in (4, 5):
                    self.bos_id = _read_u32(f)
                elif key == "tokenizer.ggml.eos_token_id" and vtype in (4, 5):
                    self.eos_id = _read_u32(f)
                else:
                    _skip_val(f, vtype)
        for idx, p in enumerate(self.pieces):
            if p not in self.piece_to_id:
                self.piece_to_id[p] = idx

    def decode_piece(self, tid: int) -> str:
        if tid < 0 or tid >= len(self.pieces):
            return ""
        p = self.pieces[tid]
        if len(p) == 6 and p.startswith("<0x") and p.endswith(">"):
            try:
                return bytes([int(p[3:5], 16)]).decode("utf-8", errors="replace")
            except ValueError:
                return ""
        return p.replace("\u2581", " ")

    def encode(self, text: str, add_bos: bool = True) -> List[int]:
        ids: List[int] = [self.bos_id] if add_bos else []
        if not text:
            return ids
        # Handle special tokens verbatim, SentencePiece longest-match on normal spans
        specials = [
            "<|im_start|>", "<|im_end|>", "<think>", "</think>",
            "<|system|>", "<|user|>", "<|assistant|>",
        ]
        specials = [s for s in specials if s in self.piece_to_id]
        pos = 0
        n = len(text)
        while pos < n:
            matched_sp = None
            for sp in specials:
                if text.startswith(sp, pos):
                    matched_sp = sp
                    break
            if matched_sp is not None:
                ids.append(self.piece_to_id[matched_sp])
                pos += len(matched_sp)
                continue
            # Find next special token boundary
            nxt = n
            for sp in specials:
                idx = text.find(sp, pos)
                if idx != -1 and idx < nxt:
                    nxt = idx
            chunk = text[pos:nxt]
            pos = nxt
            sp_chunk = chunk.replace(" ", "\u2581")
            if not ids or ids[-1] == self.bos_id:
                if not sp_chunk.startswith("\u2581") and not sp_chunk.startswith("\n"):
                    sp_chunk = "\u2581" + sp_chunk
            i = 0
            m = len(sp_chunk)
            while i < m:
                best_id = None
                best_len = 0
                for L in range(min(32, m - i), 0, -1):
                    sub = sp_chunk[i : i + L]
                    tid = self.piece_to_id.get(sub)
                    if tid is not None:
                        best_id = tid
                        best_len = L
                        break
                if best_id is not None:
                    ids.append(best_id)
                    i += best_len
                else:
                    for b in sp_chunk[i].encode("utf-8"):
                        bt = self.piece_to_id.get(f"<0x{b:02X}>")
                        if bt is not None:
                            ids.append(bt)
                    i += 1
        return ids


def format_nanbeige_chat(messages: List[dict], enable_thinking: bool = True) -> str:
    parts: List[str] = []
    if not messages or messages[0].get("role") != "system":
        parts.append("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n")
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "") or ""
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    if enable_thinking:
        parts.append("<think>\n")
    else:
        parts.append("<think>\n\n</think>\n\n")
    return "".join(parts)


class MayaNb43Client:
    def __init__(self, args: argparse.Namespace) -> None:
        cmd = [
            args.engine,
            "--model", args.model,
            "--ctx", str(args.ctx),
            "--kv", args.kv,
            "--serve",
        ]
        if args.draft:
            cmd += ["--draft", args.draft]
        if args.no_graph:
            cmd.append("--no-graph")
        if args.no_mma:
            cmd.append("--no-mma")
        if args.dflash_pmin is not None:
            cmd += ["--dflash-pmin", str(args.dflash_pmin)]
        if args.dflash_nmax is not None:
            cmd += ["--dflash-nmax", str(args.dflash_nmax)]

        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self.lock = threading.Lock()
        self.info: Dict[str, str] = {}
        self.ready = False

        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            s = line.strip()
            if s.startswith("INFO "):
                for tok in s.split()[1:]:
                    if "=" in tok:
                        k, v = tok.split("=", 1)
                        self.info[k] = v
            elif s.startswith("READY"):
                self.ready = True
                break
        if not self.ready:
            raise RuntimeError("maya-nb43 exited before READY")

    def generate(
        self,
        prompt_ids: List[int],
        max_tokens: int,
        temp: float,
        top_p: float,
        top_k: int,
        use_spec: bool,
    ):
        """Yields ('T', tok_id) and finally ('DONE', stats_dict)."""
        with self.lock:
            assert self.proc.stdin is not None and self.proc.stdout is not None
            csv = ",".join(str(x) for x in prompt_ids)
            cmd = f"GEN {max_tokens} temp={temp:.4f} top_p={top_p:.4f} top_k={top_k} spec={1 if use_spec else 0} {csv}\n"
            self.proc.stdin.write(cmd)
            self.proc.stdin.flush()
            for line in self.proc.stdout:
                s = line.strip()
                if s.startswith("T "):
                    yield ("T", int(s.split()[1]))
                elif s.startswith("DONE"):
                    st: Dict[str, str] = {}
                    for tok in s.split()[1:]:
                        if "=" in tok:
                            k, v = tok.split("=", 1)
                            st[k] = v
                    yield ("DONE", st)
                    return
                elif s.startswith("ERR"):
                    raise RuntimeError(s)

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def make_handler(engine: MayaNb43Client, vocab: GgufVocab, model_name: str):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            sys.stderr.write(f"[nb43-serve] {self.address_string()} - {fmt % args}\n")

        def _json(self, status: int, obj: dict) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._json(200, {"status": "ok", "engine": engine.info})
            elif self.path == "/v1/models":
                self._json(200, {
                    "object": "list",
                    "data": [{
                        "id": model_name,
                        "object": "model",
                        "owned_by": "project-maya-nb43",
                    }],
                })
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._json(400, {"error": str(exc)})
                return

            is_chat = self.path.startswith("/v1/chat/completions")
            is_comp = self.path.startswith("/v1/completions")
            if not (is_chat or is_comp):
                self._json(404, {"error": "not found"})
                return

            max_tokens = int(req.get("max_tokens") or 512)
            temp = float(req.get("temperature", 0.0))
            top_p = float(req.get("top_p", 0.95))
            top_k = int(req.get("top_k", 40))
            stream = bool(req.get("stream", False))
            use_spec = bool(req.get("speculative", True))

            if is_chat:
                enable_thinking = bool(req.get("enable_thinking", True))
                prompt_text = format_nanbeige_chat(req.get("messages", []), enable_thinking)
                prompt_ids = vocab.encode(prompt_text, add_bos=False)
            else:
                prompt_text = str(req.get("prompt", ""))
                prompt_ids = vocab.encode(prompt_text, add_bos=not prompt_text.startswith("<|im_start|>"))

            rid = f"cmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())
            im_end_id = vocab.piece_to_id.get("<|im_end|>", vocab.eos_id)
            think_end_id = vocab.piece_to_id.get("</think>", -1)

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                in_think = is_chat and bool(req.get("enable_thinking", True))
                for kind, val in engine.generate(prompt_ids, max_tokens, temp, top_p, top_k, use_spec):
                    if kind == "T":
                        if val in (vocab.eos_id, im_end_id):
                            continue
                        if is_chat and val == think_end_id:
                            in_think = False
                            continue
                        piece = vocab.decode_piece(val)
                        if is_chat:
                            delta = {"reasoning_content": piece} if in_think else {"content": piece}
                            chunk = {
                                "id": rid, "object": "chat.completion.chunk",
                                "created": created, "model": model_name,
                                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                            }
                        else:
                            chunk = {
                                "id": rid, "object": "text_completion",
                                "created": created, "model": model_name,
                                "choices": [{"index": 0, "text": piece, "finish_reason": None}],
                            }
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    elif kind == "DONE":
                        fin = {
                            "id": rid,
                            "object": "chat.completion.chunk" if is_chat else "text_completion",
                            "created": created, "model": model_name,
                            "choices": [{"index": 0, "delta" if is_chat else "text": {} if is_chat else "", "finish_reason": "stop"}],
                            "timings": val,
                        }
                        self.wfile.write(f"data: {json.dumps(fin)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                        self.wfile.flush()
                return

            # Non-streaming response
            think_parts: List[str] = []
            text_parts: List[str] = []
            in_think = is_chat and bool(req.get("enable_thinking", True))
            stats: Dict[str, str] = {}
            gen_count = 0
            for kind, val in engine.generate(prompt_ids, max_tokens, temp, top_p, top_k, use_spec):
                if kind == "T":
                    gen_count += 1
                    if val in (vocab.eos_id, im_end_id):
                        continue
                    if is_chat and val == think_end_id:
                        in_think = False
                        continue
                    piece = vocab.decode_piece(val)
                    if in_think:
                        think_parts.append(piece)
                    else:
                        text_parts.append(piece)
                elif kind == "DONE":
                    stats = val

            usage = {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": gen_count,
                "total_tokens": len(prompt_ids) + gen_count,
            }
            if is_chat:
                msg_out: Dict[str, str] = {"role": "assistant", "content": "".join(text_parts)}
                if think_parts:
                    msg_out["reasoning_content"] = "".join(think_parts)
                self._json(200, {
                    "id": rid, "object": "chat.completion", "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "message": msg_out, "finish_reason": "stop"}],
                    "usage": usage,
                    "timings": stats,
                })
            else:
                self._json(200, {
                    "id": rid, "object": "text_completion", "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "text": "".join(text_parts), "finish_reason": "stop"}],
                    "usage": usage,
                    "timings": stats,
                })

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenAI-compatible server for maya-nb43")
    ap.add_argument("--engine", required=True, help="Path to maya-nb43 binary")
    ap.add_argument("--model", required=True, help="Path to Nanbeige4.3-3B GGUF")
    ap.add_argument("--draft", default="", help="Optional DFlash2 draft GGUF")
    ap.add_argument("--model-name", default="nanbeige4.3-3b")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18091)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--kv", default="f16", choices=["f16", "q8_0"])
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--no-mma", action="store_true")
    ap.add_argument("--dflash-pmin", type=float, default=None)
    ap.add_argument("--dflash-nmax", type=int, default=None)
    args = ap.parse_args()

    vocab = GgufVocab(args.model)
    engine = MayaNb43Client(args)
    server = http.server.ThreadingHTTPServer((args.host, args.port), make_handler(engine, vocab, args.model_name))
    sys.stderr.write(
        f"[nb43-serve] serving {args.model_name} on http://{args.host}:{args.port}/v1 "
        f"(ctx={args.ctx}, kv={args.kv}, dflash={1 if args.draft else 0})\n"
    )

    def _sig(_s, _f):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _sig)
    try:
        server.serve_forever()
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
