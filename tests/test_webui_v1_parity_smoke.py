# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/web-ui.md
"""Deterministic <90s 6-family Web UI parity smoke test for MayaEngine.

Serves the real maya_app static UI via MayaHTTPServer with a lightweight
scripted in-process backend and drives headless Chromium (Playwright when
installed, or direct Chrome DevTools Protocol over ~/.cache/ms-playwright/
chromium-* when the playwright Python wheel is absent). Skips cleanly if no
Chromium binary is available.

Verifies in a single browser session (<90s wall clock):
  - All 6 in-scope model families (qwen4moe, ik2, nemochonk, glm53, ds4, hy4)
    and their family-specific thinking levels.
  - Refusal ablation switch in Chat defaults and Engine settings.
  - External drafters (dflash2 for glm53, dspark for ds4/ik2, dfly2 for hy4).
  - Images switch enabled with projector present, persisted toggle off, and
    disabled after removing the projector file (reload after unlink).
  - Restored Engine settings on ds4 (tp, mmap, prompt_lookup, fast_prefill,
    dspark_conf, ram_gb) saved through the UI and persisted to disk.
  - All 6 locales (en, pt-BR, zh-CN, ja, es, de) via #set-language.
  - 0 console errors, 0 page errors, 0 HTTP 4xx/5xx responses, wall time < 90s.
"""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import os
import secrets
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app import cli as maya_cli  # noqa: E402
from maya_app.serve import DoneStats, EngineEvent, ModelRuntimeSpec, SimpleTokenizer, create_server  # noqa: E402

FAMILIES: Tuple[str, ...] = ("qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4")
LOCALES: Tuple[str, ...] = ("en", "pt-BR", "zh-CN", "ja", "es", "de")
EXPECTED_THINKING_LEVELS: Dict[str, List[str]] = {
    "qwen4moe": ["Off", "Low", "High", "Max"],
    "ik2": ["Off", "Low", "Medium", "High", "Max"],
    "nemochonk": ["Low", "High", "Max"],
    "glm53": ["Off", "Low", "High", "Max"],
    "ds4": ["Off", "Low", "High", "Max"],
    "hy4": ["Off", "High"],
}
EXPECTED_EXTERNAL_DRAFTERS: Dict[str, str] = {
    "glm53": "DFlash2",
    "ds4": "DSpark",
    "ik2": "DSpark",
    "hy4": "DFly2",
}
WALL_CLOCK_BUDGET_SECONDS = 90.0


def find_chromium_binary() -> Optional[Path]:
    """Locate Sun's cached Playwright Chromium or a system Chromium binary."""
    env_bin = os.environ.get("MAYA_CHROMIUM_BIN", "").strip()
    if env_bin:
        p = Path(env_bin)
        if p.is_file() and os.access(p, os.X_OK):
            return p

    cache_root = Path.home() / ".cache" / "ms-playwright"
    preferred = [
        cache_root / "chromium_headless_shell-1259" / "chrome-headless-shell-linux64" / "chrome-headless-shell",
        cache_root / "chromium_headless_shell-1259" / "chrome-linux" / "headless_shell",
        cache_root / "chromium-1259" / "chrome-linux64" / "chrome",
        cache_root / "chromium-1259" / "chrome-linux" / "chrome",
    ]
    if cache_root.is_dir():
        for d in sorted(cache_root.glob("chromium_headless_shell-*"), reverse=True):
            preferred.append(d / "chrome-headless-shell-linux64" / "chrome-headless-shell")
            preferred.append(d / "chrome-linux" / "headless_shell")
        for d in sorted(cache_root.glob("chromium-*"), reverse=True):
            preferred.append(d / "chrome-linux64" / "chrome")
            preferred.append(d / "chrome-linux" / "chrome")
    for cand in preferred:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand

    for name in ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable"):
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


class _ScriptedParityEngine:
    """Lightweight scripted backend supporting instant 6-family switches."""

    def __init__(self, model_id: str = "qwen4moe") -> None:
        self.model_id = model_id
        self.arch = model_id
        self.max_context = 131072
        self.parallel = 1
        self.is_running = True
        self.last_crash = None
        self.info: Dict[str, Any] = {
            "vision": "clip",
            "ablate": "1",
            "ablate_default": "0",
            "engine_kind": model_id,
        }
        self.last_request: Any = None

    def health(self) -> Dict[str, Any]:
        return {
            "model": self.model_id,
            "running": True,
            "max_context": self.max_context,
            "parallel": self.parallel,
            "info": dict(self.info),
            "stats": {"vram_hit": 0.9, "vram_used": 12.0, "ram_used": 4.0},
        }

    def generate(self, req: Any, **_kwargs: Any) -> Any:
        self.last_request = req
        done = DoneStats(generated=2, prompt_tokens=6, prompt_ms=5.0, decode_ms=10.0, finish="stop")
        return SimpleNamespace(
            rid=1,
            slot_id=0,
            finished=threading.Event(),
            stop=lambda: None,
            close=lambda: None,
            iter_events=lambda **_kw: iter([
                EngineEvent(kind="token", text="ok"),
                EngineEvent(kind="done", done=done),
            ]),
        )

    def close(self) -> None:
        self.is_running = False


def _write_minimal_gguf(path: Path, kv: Mapping[str, Any]) -> Path:
    """Encode a tiny valid GGUF v3 header (metadata only, 0 tensors)."""
    chunks = [b"GGUF", struct.pack("<IQQ", 3, 0, len(kv))]
    for k, v in kv.items():
        kb = k.encode("utf-8")
        chunks.append(struct.pack("<Q", len(kb)) + kb)
        if isinstance(v, str):
            vb = v.encode("utf-8")
            chunks.append(struct.pack("<IQ", 8, len(vb)) + vb)
        else:
            chunks.append(struct.pack("<II", 4, int(v)))
    path.write_bytes(b"".join(chunks))
    return path


_FAMILY_GGUF_META: Dict[str, Dict[str, Any]] = {
    "qwen4moe": {"general.architecture": "qwen4moe", "general.name": "Qwen4-35B-A3B"},
    "ik2": {
        "general.architecture": "inkling2",
        "general.name": "Inkling-2-Mini",
        "inkling2.block_count": 24,
        "inkling2.embedding_length": 2304,
        "inkling2.loop_count": 3,
    },
    "nemochonk": {"general.architecture": "nemochonk", "general.name": "Mistral 5 Nano"},
    "glm53": {
        "general.architecture": "glm53",
        "general.name": "GLM-5.3-Flash",
        "glm53.block_count": 45,
        "glm53.embedding_length": 4096,
        "glm53.expert_count": 288,
    },
    "ds4": {"general.architecture": "deepseek4", "general.name": "DeepSeek-V4.1-Flash"},
    "hy4": {"general.architecture": "hy4", "general.name": "Hy4.1-Flash"},
}


def _family_config_name(model: str) -> str:
    return f"maya-{model}.json"


def _stage_six_family_configs(root: Path) -> Dict[str, Path]:
    """Create managed configs + synthetic GGUF/mmproj/ablate/drafter assets for all 6 families."""
    configs_dir = root / "configs"
    configs_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    for model in FAMILIES:
        mdir = root / "weights" / model
        mdir.mkdir(parents=True, exist_ok=True)
        model_file = _write_minimal_gguf(mdir / f"{model}.gguf", _FAMILY_GGUF_META[model])
        ablate_file = _write_minimal_gguf(mdir / f"{model}-ablate.gguf", {"general.architecture": _FAMILY_GGUF_META[model]["general.architecture"]})
        mmproj_file = _write_minimal_gguf(mdir / f"{model}-mmproj.gguf", {"general.architecture": "clip"})

        cfg: Dict[str, Any] = {
            "model_id": model,
            "model_path": str(model_file),
            "backend": "cuda",
            "gpus": [0, 1],
            "settings": {
                "ctx_max": 32768,
                "prefill_chunk": 256,
                "ablate": str(ablate_file),
                "ablate_default": "off",
                "mmproj": str(mmproj_file),
            },
        }
        if model in EXPECTED_EXTERNAL_DRAFTERS:
            drafter_file = _write_minimal_gguf(
                mdir / f"{model}-drafter.gguf",
                {"general.architecture": _FAMILY_GGUF_META[model]["general.architecture"]},
            )
            cfg["draft_model_path"] = str(drafter_file)

        cfg_path = configs_dir / _family_config_name(model)
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        paths[model] = cfg_path
    return paths


class _CDPWebSocket:
    """Minimal pure-Python RFC 6455 client for local Chrome DevTools Protocol."""

    def __init__(self, ws_url: str, timeout: float = 15.0) -> None:
        parsed = urlparse(ws_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query

        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._sock.settimeout(timeout)
        self._buf = bytearray()
        key = base64.b64encode(secrets.token_bytes(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self._sock.sendall(req.encode("ascii"))
        while b"\r\n\r\n" not in self._buf:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise RuntimeError("CDP WebSocket handshake closed unexpectedly")
            self._buf.extend(chunk)
        head, rest = self._buf.split(b"\r\n\r\n", 1)
        self._buf = bytearray(rest)
        if b" 101 " not in head.split(b"\r\n", 1)[0]:
            raise RuntimeError(f"CDP WebSocket upgrade failed: {head!r}")
        expected = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
        ).decode("ascii")
        if expected.encode("ascii") not in head:
            raise RuntimeError("CDP WebSocket Sec-WebSocket-Accept mismatch")

    def send_text(self, text: str) -> None:
        payload = text.encode("utf-8")
        mask = secrets.token_bytes(4)
        header = bytearray([0x81])
        n = len(payload)
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", n))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", n))
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self._sock.sendall(bytes(header) + masked)

    def _read_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self._sock.recv(max(4096, n - len(self._buf)))
            if not chunk:
                raise EOFError("CDP WebSocket closed")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def recv_text(self, timeout: float = 15.0) -> str:
        self._sock.settimeout(timeout)
        fragments: List[bytes] = []
        while True:
            b1, b2 = self._read_exact(2)
            fin = bool(b1 & 0x80)
            opcode = b1 & 0x0F
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._read_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._read_exact(8))[0]
            mask = self._read_exact(4) if masked else b""
            data = self._read_exact(length)
            if masked:
                data = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
            if opcode == 0x8:
                raise EOFError("CDP WebSocket close frame received")
            if opcode == 0x9:
                # Respond to ping with pong.
                pong = bytearray([0x8A, 0x80 | len(data)])
                pm = secrets.token_bytes(4)
                pong.extend(pm)
                pong.extend(bytes(b ^ pm[i & 3] for i, b in enumerate(data)))
                self._sock.sendall(bytes(pong))
                continue
            if opcode == 0xA:
                continue
            fragments.append(data)
            if fin:
                return b"".join(fragments).decode("utf-8")

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass


class _CDPSession:
    """Thin page automation wrapper over headless Chromium DevTools Protocol."""

    def __init__(self, chromium_bin: Path, user_data_dir: Path) -> None:
        self.console_errors: List[str] = []
        self.page_errors: List[str] = []
        self.http_errors: List[str] = []
        self._next_id = 1
        is_headless_shell = "headless-shell" in chromium_bin.name or "headless_shell" in chromium_bin.name
        cmd = [str(chromium_bin)]
        if not is_headless_shell:
            cmd.append("--headless=new")
        cmd.extend([
            "--no-sandbox",
            "--disable-gpu",
            "--disable-dev-shm-usage",
            "--disable-extensions",
            "--no-proxy-server",
            "--no-first-run",
            "--no-default-browser-check",
            "--remote-debugging-port=0",
            "--window-size=1440,960",
            f"--user-data-dir={user_data_dir}",
            "about:blank",
        ])
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        ws_browser_url = self._wait_for_devtools_url(timeout=15.0)
        parsed = urlparse(ws_browser_url)
        page_ws = self._pick_page_ws(parsed.hostname or "127.0.0.1", parsed.port or 9222)
        self._ws = _CDPWebSocket(page_ws, timeout=15.0)
        self.send("Page.enable")
        self.send("Runtime.enable")
        self.send("Network.enable")

    def _wait_for_devtools_url(self, timeout: float) -> str:
        deadline = time.monotonic() + timeout
        stderr_lines: List[str] = []
        assert self._proc.stderr is not None
        while time.monotonic() < deadline:
            line = self._proc.stderr.readline()
            if not line:
                if self._proc.poll() is not None:
                    raise RuntimeError(f"Chromium exited early ({self._proc.returncode}): {''.join(stderr_lines)}")
                time.sleep(0.05)
                continue
            stderr_lines.append(line)
            if "DevTools listening on " in line:
                return line.split("DevTools listening on ", 1)[1].strip()
        raise TimeoutError(f"Timed out waiting for Chromium DevTools URL: {''.join(stderr_lines[-10:])}")

    @staticmethod
    def _pick_page_ws(host: str, port: int) -> str:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            try:
                conn = http.client.HTTPConnection(host, port, timeout=3.0)
                conn.request("GET", "/json")
                resp = conn.getresponse()
                data = json.loads(resp.read().decode("utf-8"))
                conn.close()
                for target in data:
                    if target.get("type") == "page" and target.get("webSocketDebuggerUrl"):
                        return str(target["webSocketDebuggerUrl"])
            except OSError:
                pass
            time.sleep(0.05)
        raise TimeoutError("Timed out waiting for Chromium page target")

    def _handle_event(self, msg: Mapping[str, Any]) -> None:
        method = msg.get("method")
        params = msg.get("params") or {}
        if method == "Runtime.consoleAPICalled":
            if params.get("type") == "error":
                args = [str(a.get("value", a.get("description", ""))) for a in params.get("args", [])]
                self.console_errors.append(" ".join(args))
        elif method == "Runtime.exceptionThrown":
            details = params.get("exceptionDetails") or {}
            text = details.get("text") or ""
            exc = (details.get("exception") or {}).get("description") or ""
            self.page_errors.append(f"{text} {exc}".strip())
        elif method == "Network.responseReceived":
            resp = params.get("response") or {}
            status = int(resp.get("status") or 0)
            url = str(resp.get("url") or "")
            if status >= 400 and url.startswith("http"):
                self.http_errors.append(f"{status} {url}")

    def send(self, method: str, params: Optional[Mapping[str, Any]] = None, timeout: float = 15.0) -> Dict[str, Any]:
        cid = self._next_id
        self._next_id += 1
        self._ws.send_text(json.dumps({"id": cid, "method": method, "params": dict(params or {})}))
        deadline = time.monotonic() + timeout
        while True:
            rem = max(0.2, deadline - time.monotonic())
            raw = self._ws.recv_text(timeout=rem)
            msg = json.loads(raw)
            if "id" not in msg:
                self._handle_event(msg)
                continue
            if msg["id"] == cid:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method} failed: {msg['error']}")
                return msg.get("result") or {}

    def eval_js(self, expr: str, *, await_promise: bool = True, timeout: float = 15.0) -> Any:
        res = self.send(
            "Runtime.evaluate",
            {
                "expression": expr,
                "returnByValue": True,
                "awaitPromise": await_promise,
            },
            timeout=timeout,
        )
        if "exceptionDetails" in res:
            details = res["exceptionDetails"]
            desc = (details.get("exception") or {}).get("description") or details.get("text") or str(details)
            raise AssertionError(f"JS evaluation error: {desc}")
        return (res.get("result") or {}).get("value")

    def goto(self, url: str) -> None:
        self.send("Page.navigate", {"url": url})
        self.wait_for("document.readyState === 'complete' && !!document.querySelector('#app > *')")

    def wait_for(self, condition_js: str, *, timeout: float = 10.0, desc: str = "") -> Any:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            val = self.eval_js(f"Boolean({condition_js})", await_promise=False)
            if val:
                return val
            time.sleep(0.05)
        raise AssertionError(f"Timed out waiting for {desc or condition_js}")

    def close(self) -> None:
        try:
            self._ws.close()
        finally:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5)
            if self._proc.stdout:
                self._proc.stdout.close()
            if self._proc.stderr:
                self._proc.stderr.close()


class _PlaywrightAdapter:
    """Thin adapter exposing the same minimal API over playwright.sync_api when installed."""

    def __init__(self, chromium_bin: Optional[Path]) -> None:
        from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]

        self.console_errors: List[str] = []
        self.page_errors: List[str] = []
        self.http_errors: List[str] = []
        self._pw = sync_playwright().start()
        launch_kw: Dict[str, Any] = {
            "headless": True,
            "args": ["--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage"],
        }
        if chromium_bin is not None:
            launch_kw["executable_path"] = str(chromium_bin)
        self._browser = self._pw.chromium.launch(**launch_kw)
        self._context = self._browser.new_context(viewport={"width": 1440, "height": 960})
        self._page = self._context.new_page()
        self._page.on("console", lambda m: self.console_errors.append(m.text) if m.type == "error" else None)
        self._page.on("pageerror", lambda e: self.page_errors.append(str(e)))
        self._page.on(
            "response",
            lambda r: self.http_errors.append(f"{r.status} {r.url}") if r.status >= 400 and r.url.startswith("http") else None,
        )

    def goto(self, url: str) -> None:
        self._page.goto(url, wait_until="networkidle")
        self.wait_for("!!document.querySelector('#app > *')")

    def eval_js(self, expr: str, *, await_promise: bool = True, timeout: float = 15.0) -> Any:
        wrapped = f"async () => ({expr})" if await_promise else f"() => ({expr})"
        return self._page.evaluate(wrapped)

    def wait_for(self, condition_js: str, *, timeout: float = 10.0, desc: str = "") -> Any:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._page.evaluate(f"() => Boolean({condition_js})"):
                return True
            time.sleep(0.05)
        raise AssertionError(f"Timed out waiting for {desc or condition_js}")

    def close(self) -> None:
        try:
            self._context.close()
        finally:
            try:
                self._browser.close()
            finally:
                self._pw.stop()


def _open_browser(chromium_bin: Optional[Path], user_data_dir: Path) -> Tuple[Any, str]:
    """Prefer playwright.sync_api if installed, else drive headless Chromium via CDP directly."""
    try:
        import playwright.sync_api  # noqa: F401
        return _PlaywrightAdapter(chromium_bin), "playwright"
    except ImportError:
        if chromium_bin is None:
            raise RuntimeError("No Chromium binary available")
        return _CDPSession(chromium_bin, user_data_dir), "chromium-cdp"


class TestWebUIV1ParitySmoke(unittest.TestCase):
    def test_six_family_webui_parity_smoke_under_90s(self) -> None:
        chromium_bin = find_chromium_binary()
        try:
            import playwright.sync_api  # noqa: F401
            has_pw = True
        except ImportError:
            has_pw = False
        if chromium_bin is None and not has_pw:
            self.skipTest("Headless Chromium / Playwright not installed on this host")

        t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="maya-webui-smoke-") as td:
            root = Path(td)
            cfg_paths = _stage_six_family_configs(root)
            engine = _ScriptedParityEngine("qwen4moe")

            server = create_server(
                engine,
                tokenizer=SimpleTokenizer(),
                host="127.0.0.1",
                port=0,
                model_id="qwen4moe",
                data_dir=root,
                configs_dir=root / "configs",
                models_dir=root / "models",
                settings_file=root / "settings.json",
                active_config_file=cfg_paths["qwen4moe"].name,
                max_body_mib=64,
            )

            # Track server-side HTTP 4xx/5xx responses across the entire run.
            server_http_errors: List[str] = []
            orig_handler_cls = server.RequestHandlerClass

            class _ObservingHandler(orig_handler_cls):  # type: ignore[valid-type,misc]
                def send_response(self, code: int, message: Optional[str] = None) -> None:
                    if int(code) >= 400:
                        server_http_errors.append(f"{code} {self.command} {self.path}")
                    super().send_response(code, message)

            server.RequestHandlerClass = _ObservingHandler
            _orig_handle_error = server.handle_error

            def _quiet_handle_error(request: Any, client_address: Any) -> None:
                if isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
                    return
                _orig_handle_error(request, client_address)

            server.handle_error = _quiet_handle_error  # type: ignore[method-assign]

            def _on_switch(path: Path, cfg: Mapping[str, Any]) -> Dict[str, Any]:
                mid = str(cfg.get("model_id") or "qwen4moe")
                engine.model_id = mid
                engine.arch = mid
                engine.info["engine_kind"] = "glm-fast" if mid == "glm53" else mid
                server.config.model_id = mid
                server.config.active_config_file = path.name
                sup = getattr(server, "supervisor", None)
                if sup is not None:
                    with sup._lock:
                        sup._spec = type(sup._spec)(
                            model_id=mid,
                            config_file=path.name,
                            model_path=str(cfg.get("model_path") or ""),
                        )
                        sup._status.model_id = mid
                return {"ok": True, "restarts": False}

            server.models_controller._on_switch = _on_switch
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
            thread.start()

            browser = None
            try:
                base_url = f"http://127.0.0.1:{server.server_port}/"
                browser, driver_name = _open_browser(chromium_bin, root / "chrome-profile")
                browser.goto(base_url)

                # Wait for initial health + chat greeting to render.
                browser.wait_for("!!document.querySelector('.think-chip')", desc="chat think-chip")

                # ------------------------------------------------------------------
                # 1. Verify all 6 model families + their thinking levels
                # ------------------------------------------------------------------
                for family in FAMILIES:
                    if family != "qwen4moe":
                        # Open Models page, click "Switch to this" on the family's card, and confirm.
                        browser.eval_js("location.hash = '#models'; window.dispatchEvent(new HashChangeEvent('hashchange'));", await_promise=False)
                        browser.wait_for(
                            f"[...document.querySelectorAll('.mdl-card')].some(c => c.textContent.includes({json.dumps(cfg_paths[family].name)}))",
                            desc=f"model card {cfg_paths[family].name}",
                        )
                        clicked = browser.eval_js(
                            f"""(() => {{
                                const card = [...document.querySelectorAll('.mdl-card')]
                                    .find(c => c.textContent.includes({json.dumps(cfg_paths[family].name)}));
                                const btn = card && [...card.querySelectorAll('button')]
                                    .find(b => b.textContent.includes('Switch to this'));
                                if (!btn) return false;
                                btn.click();
                                return true;
                            }})()""",
                            await_promise=False,
                        )
                        self.assertTrue(clicked, f"Switch button missing for {family}")
                        browser.wait_for("!!document.querySelector('.dialog .btn--primary')", desc=f"confirm switch {family}")
                        browser.eval_js("document.querySelector('.dialog .btn--primary').click()", await_promise=False)
                        browser.wait_for(
                            f"window.maya && window.maya.S && window.maya.S.health && window.maya.S.health.model === {json.dumps(family)} && [...document.querySelectorAll('.mdl-card.is-running')].some(c => c.textContent.includes({json.dumps(cfg_paths[family].name)}))",
                            desc=f"{family} active health & running card",
                        )
                        # Return to Chat view to check thinking levels for this family.
                        browser.eval_js(
                            "location.hash = ''; window.dispatchEvent(new HashChangeEvent('hashchange'));",
                            await_promise=False,
                        )
                        browser.wait_for("!!document.querySelector('.think-chip')", desc=f"think-chip for {family}")

                    # Open thinking popover and assert exact family thinking levels.
                    browser.eval_js("document.querySelector('.think-chip').click()", await_promise=False)
                    browser.wait_for("document.querySelectorAll('.think-bar__seg').length > 0", desc=f"think-bar for {family}")
                    levels = browser.eval_js(
                        "[...document.querySelectorAll('.think-bar__seg')].map(el => el.textContent.trim())",
                        await_promise=False,
                    )
                    self.assertEqual(levels, EXPECTED_THINKING_LEVELS[family], f"thinking levels mismatch for {family}")
                    # Close popover by clicking think-chip again.
                    browser.eval_js("document.querySelector('.think-chip').click()", await_promise=False)
                    browser.wait_for("document.querySelectorAll('.think-bar__seg').length === 0", desc="think-bar closed")

                # ------------------------------------------------------------------
                # 2. Verify refusal ablation switch in Chat defaults
                # ------------------------------------------------------------------
                browser.eval_js("location.hash = '#settings'; window.dispatchEvent(new HashChangeEvent('hashchange'));", await_promise=False)
                browser.wait_for("!!document.querySelector('#set-language')", desc="settings dialog")
                browser.eval_js(
                    """(() => {
                        const item = [...document.querySelectorAll('button')]
                            .find(b => b.textContent.includes('Chat defaults'));
                        if (item) item.click();
                    })()""",
                    await_promise=False,
                )
                browser.wait_for("!!document.querySelector('#set-ctx')", desc="Chat defaults page")
                chat_ablate_before = browser.eval_js(
                    """(() => {
                        const sw = [...document.querySelectorAll('button[role="switch"]')]
                            .find(b => (b.getAttribute('aria-label') || '').toLowerCase().includes('ablat')
                                    || (b.closest('.set-row')?.textContent || '').toLowerCase().includes('ablat'));
                        if (!sw) return null;
                        const before = sw.getAttribute('aria-checked');
                        sw.click();
                        return before;
                    })()""",
                    await_promise=False,
                )
                self.assertEqual(chat_ablate_before, "false", "Refusal ablation switch missing in Chat defaults")
                chat_ablate_after = browser.eval_js(
                    """(() => {
                        const sw = [...document.querySelectorAll('button[role="switch"]')]
                            .find(b => (b.getAttribute('aria-label') || '').toLowerCase().includes('ablat')
                                    || (b.closest('.set-row')?.textContent || '').toLowerCase().includes('ablat'));
                        return sw ? sw.getAttribute('aria-checked') : null;
                    })()""",
                    await_promise=False,
                )
                self.assertEqual(chat_ablate_after, "true")

                # Close Settings dialog.
                browser.eval_js("document.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true}))", await_promise=False)
                browser.wait_for("!document.querySelector('#set-ctx')", desc="settings closed")

                # ------------------------------------------------------------------
                # 3. Verify drafters (dflash2, dspark, dfly2) across families in Models -> Engine
                # ------------------------------------------------------------------
                browser.eval_js("location.hash = '#models'; window.dispatchEvent(new HashChangeEvent('hashchange'));", await_promise=False)
                browser.wait_for("document.querySelectorAll('.mdl-card').length === 6", desc="all 6 model cards")

                def open_engine_sheet(family_id: str) -> None:
                    ok = browser.eval_js(
                        f"""(() => {{
                            const card = [...document.querySelectorAll('.mdl-card')]
                                .find(c => c.textContent.includes({json.dumps(cfg_paths[family_id].name)}));
                            const btn = card && [...card.querySelectorAll('button')]
                                .find(b => b.textContent.includes('Engine settings'));
                            if (!btn) return false;
                            btn.click();
                            return true;
                        }})()""",
                        await_promise=False,
                    )
                    self.assertTrue(ok, f"Engine settings button missing for {family_id}")
                    browser.wait_for("!!document.querySelector('.mdl-edit')", desc=f"engine editor for {family_id}")

                def close_engine_sheet() -> None:
                    browser.eval_js("document.querySelector('.mdl-sheet .dialog__close').click()", await_promise=False)
                    browser.wait_for("!document.querySelector('.mdl-sheet')", desc="engine sheet closed")

                for family_id, drafter_label in EXPECTED_EXTERNAL_DRAFTERS.items():
                    open_engine_sheet(family_id)
                    draft_labels = browser.eval_js(
                        """[...document.querySelectorAll('[role="radiogroup"][aria-label="Drafting"] [role="radio"]')]
                            .map(el => el.textContent.trim())""",
                        await_promise=False,
                    )
                    self.assertIn(drafter_label, draft_labels, f"{drafter_label} missing for {family_id}: {draft_labels}")
                    close_engine_sheet()

                # ------------------------------------------------------------------
                # 4. Verify ds4 Engine settings: dspark + dspark_conf, ablate_default,
                #    Images enabled->off, tp, mmap, ram_gb, prompt_lookup, fast_prefill
                # ------------------------------------------------------------------
                open_engine_sheet("ds4")
                # Verify Images switch is enabled when projector exists, and toggle it OFF.
                img_state = browser.eval_js(
                    """(() => {
                        const sw = document.querySelector('button[role="switch"][aria-label="Images"]');
                        if (!sw) return null;
                        return {disabled: sw.disabled, checked: sw.getAttribute('aria-checked')};
                    })()""",
                    await_promise=False,
                )
                self.assertEqual(img_state, {"disabled": False, "checked": "true"})
                browser.eval_js("document.querySelector('button[role=\"switch\"][aria-label=\"Images\"]').click()", await_promise=False)

                # Toggle Refusal ablation default ON.
                browser.eval_js("document.querySelector('button[role=\"switch\"][aria-label=\"Refusal ablation\"]').click()", await_promise=False)

                # Select DSpark drafter -> sets Draft confidence (dspark_conf = 0.7).
                browser.eval_js(
                    """(() => {
                        const btn = [...document.querySelectorAll('[role="radiogroup"][aria-label="Drafting"] [role="radio"]')]
                            .find(el => el.textContent.trim() === 'DSpark');
                        if (btn) btn.click();
                    })()""",
                    await_promise=False,
                )
                browser.wait_for("!!document.querySelector('input[aria-label=\"Draft confidence\"]')", desc="dspark_conf input")
                browser.eval_js(
                    """(() => {
                        const inp = document.querySelector('input[aria-label="Draft confidence"]');
                        inp.value = '0.7';
                        inp.dispatchEvent(new Event('input', {bubbles: true}));
                    })()""",
                    await_promise=False,
                )

                # Switch to GPUs and memory tab: set tp=on, mmap=off (In RAM), ram_gb=4.5.
                browser.eval_js(
                    """(() => {
                        const tab = [...document.querySelectorAll('.mdl-edit [role="tab"]')]
                            .find(t => t.textContent.includes('GPUs and memory'));
                        if (tab) tab.click();
                    })()""",
                    await_promise=False,
                )
                browser.wait_for("!!document.querySelector('[role=\"radiogroup\"][aria-label=\"Tensor parallel\"]')", desc="tp control")
                browser.eval_js(
                    """(() => {
                        const tpOn = [...document.querySelectorAll('[role="radiogroup"][aria-label="Tensor parallel"] [role="radio"]')]
                            .find(el => el.textContent.trim() === 'On');
                        if (tpOn) tpOn.click();
                        const inRam = [...document.querySelectorAll('[role="radiogroup"][aria-label="Experts VRAM does not hold"] [role="radio"]')]
                            .find(el => el.textContent.trim() === 'In RAM');
                        if (inRam) inRam.click();
                        const ramInp = document.querySelector('input[aria-label="Experts in RAM"]');
                        ramInp.value = '4.5';
                        ramInp.dispatchEvent(new Event('input', {bubbles: true}));
                    })()""",
                    await_promise=False,
                )

                # Switch to Speed tab: enable Prompt lookup, disable Fast prompt reading.
                browser.eval_js(
                    """(() => {
                        const tab = [...document.querySelectorAll('.mdl-edit [role="tab"]')]
                            .find(t => t.textContent.includes('Speed'));
                        if (tab) tab.click();
                    })()""",
                    await_promise=False,
                )
                browser.wait_for("!!document.querySelector('button[role=\"switch\"][aria-label=\"Prompt lookup\"]')", desc="prompt_lookup switch")
                browser.eval_js(
                    """(() => {
                        const pl = document.querySelector('button[role="switch"][aria-label="Prompt lookup"]');
                        if (pl && pl.getAttribute('aria-checked') !== 'true') pl.click();
                        const fp = document.querySelector('button[role="switch"][aria-label="Fast prompt reading"]');
                        if (fp && fp.getAttribute('aria-checked') !== 'false') fp.click();
                    })()""",
                    await_promise=False,
                )

                # Wait for debounced dry-run validation to finish, then click Save.
                time.sleep(0.45)
                browser.wait_for(
                    "!!document.querySelector('.mdl-edit__foot .btn--primary:not([disabled])')",
                    desc="Save button enabled",
                )
                browser.eval_js("document.querySelector('.mdl-edit__foot .btn--primary').click()", await_promise=False)
                browser.wait_for("!document.querySelector('.mdl-sheet')", desc="sheet closed after save")

                # Verify persisted ds4 config on disk!
                saved_ds4 = json.loads(cfg_paths["ds4"].read_text(encoding="utf-8"))
                self.assertEqual(saved_ds4["env"].get("MAYA_MULTI_GPU_MODE"), "tp")
                self.assertEqual(saved_ds4["env"].get("MAYA_Q4_CPU_RAM_LANE"), "1")
                self.assertEqual(saved_ds4["env"].get("MAYA_Q4_RAM_PIN_CAP_MIB"), "4608")
                self.assertEqual(saved_ds4["env"].get("MAYA_DSPARK_MIN_P"), "0.7")
                self.assertEqual(saved_ds4["settings"].get("prefill_chunk"), 1)
                self.assertEqual(saved_ds4["settings"].get("ablate_default"), "on")
                self.assertNotIn("mmproj", saved_ds4["settings"])

                # ------------------------------------------------------------------
                # 5. Unlink ds4 projector BEFORE reloading Models -> verify Images switch disabled
                # ------------------------------------------------------------------
                (root / "weights" / "ds4" / "ds4-mmproj.gguf").unlink()
                browser.goto(base_url + "?after-unlink=1#models")
                browser.wait_for("document.querySelectorAll('.mdl-card').length === 6", desc="models reloaded after unlink")
                open_engine_sheet("ds4")
                img_after_unlink = browser.eval_js(
                    """(() => {
                        const sw = document.querySelector('button[role="switch"][aria-label="Images"]');
                        return sw ? {disabled: sw.disabled, checked: sw.getAttribute('aria-checked')} : null;
                    })()""",
                    await_promise=False,
                )
                self.assertEqual(img_after_unlink, {"disabled": True, "checked": "false"})
                close_engine_sheet()

                # ------------------------------------------------------------------
                # 6. Verify all 6 locales (en, pt-BR, zh-CN, ja, es, de)
                # ------------------------------------------------------------------
                browser.eval_js("location.hash = '#settings'; window.dispatchEvent(new HashChangeEvent('hashchange'));", await_promise=False)
                browser.wait_for("!!document.querySelector('#set-language')", desc="language select")
                locale_catalog = {
                    tag: json.loads((REPO_ROOT / "maya_app" / "locales" / f"{tag}.json").read_text(encoding="utf-8"))
                    for tag in LOCALES
                }
                for tag in LOCALES:
                    browser.eval_js(
                        f"""(() => {{
                            const sel = document.querySelector('#set-language');
                            sel.value = {json.dumps(tag)};
                            sel.dispatchEvent(new Event('change', {{bubbles: true}}));
                        }})()""",
                        await_promise=False,
                    )
                    browser.wait_for(
                        f"document.documentElement.lang === {json.dumps(tag)}",
                        desc=f"html lang={tag}",
                    )
                    expected_lang_label = locale_catalog[tag]["nav.language"]
                    browser.wait_for(
                        f"document.body.textContent.includes({json.dumps(expected_lang_label)})",
                        desc=f"localized label {expected_lang_label!r} for {tag}",
                    )

                elapsed = time.monotonic() - t0
                self.assertEqual(browser.console_errors, [], f"Console errors: {browser.console_errors}")
                self.assertEqual(browser.page_errors, [], f"Page errors: {browser.page_errors}")
                self.assertEqual(browser.http_errors, [], f"Browser HTTP 4xx/5xx: {browser.http_errors}")
                self.assertEqual(server_http_errors, [], f"Server HTTP 4xx/5xx: {server_http_errors}")
                self.assertLess(
                    elapsed,
                    WALL_CLOCK_BUDGET_SECONDS,
                    f"Parity smoke took {elapsed:.2f}s (budget < {WALL_CLOCK_BUDGET_SECONDS}s, driver={driver_name})",
                )
                print(
                    f"[webui-parity-smoke] PASS driver={driver_name} families=6 locales=6 "
                    f"console_errors=0 page_errors=0 http_errors=0 elapsed={elapsed:.2f}s"
                )
            finally:
                if browser is not None:
                    browser.close()
                server.shutdown()
                server.server_close()
                thread.join(timeout=3.0)

    def test_context_reload_sync_all_four_surfaces_and_model_switch(self) -> None:
        chromium_bin = find_chromium_binary()
        try:
            import playwright.sync_api  # noqa: F401
            has_pw = True
        except ImportError:
            has_pw = False
        if chromium_bin is None and not has_pw:
            self.skipTest("Headless Chromium / Playwright not installed on this host")

        class _CtxReloadEngine(_ScriptedParityEngine):
            def __init__(self, model_id: str = "qwen4moe", max_context: int = 32768) -> None:
                super().__init__(model_id=model_id)
                self.max_context = int(max_context)
                self.info = {
                    "model": model_id,
                    "vision": "clip",
                    "ablate": "1",
                    "ablate_default": "0",
                    "engine_kind": model_id,
                }
                self.handshake = SimpleNamespace(
                    max_context=self.max_context,
                    can_stop=True,
                    can_pause=False,
                    parallel=1,
                    raw="READY",
                    info=dict(self.info),
                )

            def start(self) -> Any:
                self.is_running = True
                return self.handshake

            def health(self) -> Dict[str, Any]:
                out = super().health()
                out["running"] = self.is_running
                return out

        def _start_ctx_server(root: Path, *, explicit_cli_ctx: int = 32768) -> Tuple[Any, threading.Thread, List[str], List[Tuple[str, int]]]:
            cfg_paths = _stage_six_family_configs(root)
            # Set second model ds4 to 65536 on disk so we can assert it is not clobbered.
            ds4_doc = json.loads(cfg_paths["ds4"].read_text(encoding="utf-8"))
            ds4_doc["settings"]["ctx_max"] = 65536
            cfg_paths["ds4"].write_text(json.dumps(ds4_doc, indent=2) + "\n", encoding="utf-8")

            q4_doc = json.loads(cfg_paths["qwen4moe"].read_text(encoding="utf-8"))
            init_eng = _CtxReloadEngine("qwen4moe", max_context=explicit_cli_ctx)
            init_spec = ModelRuntimeSpec(
                model_id="qwen4moe",
                model_path=str(q4_doc["model_path"]),
                config_file=cfg_paths["qwen4moe"].name,
                max_context=explicit_cli_ctx,
                config=q4_doc,
            )
            srv = create_server(
                init_eng,
                tokenizer=SimpleTokenizer(),
                host="127.0.0.1",
                port=0,
                model_id="qwen4moe",
                data_dir=root,
                configs_dir=root / "configs",
                models_dir=root / "models",
                settings_file=root / "settings.json",
                active_config_file=cfg_paths["qwen4moe"].name,
                initial_spec=init_spec,
                explicit_cli_context=explicit_cli_ctx,
                max_body_mib=64,
            )
            self.assertTrue(srv.ui_ready, "ui_ready must be True with updated web assets")

            server_http_errors: List[str] = []
            orig_handler_cls = srv.RequestHandlerClass

            class _ObservingHandler(orig_handler_cls):  # type: ignore[valid-type,misc]
                def send_response(self, code: int, message: Optional[str] = None) -> None:
                    if int(code) >= 400:
                        server_http_errors.append(f"{code} {self.command} {self.path}")
                    super().send_response(code, message)

            srv.RequestHandlerClass = _ObservingHandler
            _orig_handle_error = srv.handle_error

            def _quiet_handle_error(request: Any, client_address: Any) -> None:
                if isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
                    return
                _orig_handle_error(request, client_address)

            srv.handle_error = _quiet_handle_error  # type: ignore[method-assign]

            spawned: List[Tuple[str, int]] = []

            def _factory(spec: ModelRuntimeSpec) -> _CtxReloadEngine:
                scfg = dict(spec.config) if isinstance(spec.config, Mapping) else {}
                sset = dict(scfg.get("settings") or {}) if isinstance(scfg.get("settings"), Mapping) else {}
                target_cfg_ctx = (
                    int(sset["ctx_max"])
                    if isinstance(sset.get("ctx_max"), int)
                    else (int(spec.max_context) if int(spec.max_context or 0) >= 16 else None)
                )
                eff_ctx = maya_cli._resolve_effective_context(
                    srv._explicit_cli_context,
                    srv._context_override,
                    target_cfg_ctx,
                )
                resolved = int(eff_ctx or 32768)
                spawned.append((spec.model_id, resolved))
                return _CtxReloadEngine(spec.model_id, max_context=resolved)

            srv.supervisor.set_engine_factory(_factory)
            th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
            th.start()
            return srv, th, server_http_errors, spawned

        def _set_ctx_slider_to(browser: Any, target_label: str) -> None:
            ok = browser.eval_js(
                f"""(async () => {{
                    const inp = document.querySelector('.mdl-edit input[type="range"][aria-label="Context size"]');
                    if (!inp) return false;
                    const max = Number(inp.max || 0);
                    for (let i = 0; i <= max; i++) {{
                        inp.value = String(i);
                        inp.dispatchEvent(new Event('input', {{bubbles: true}}));
                        await new Promise(r => setTimeout(r, 25));
                        const cur = document.querySelector('.mdl-edit input[type="range"][aria-label="Context size"]');
                        if (cur && (cur.getAttribute('aria-valuetext') || '').includes({json.dumps(target_label)})) {{
                            return true;
                        }}
                    }}
                    return false;
                }})()""",
                await_promise=True,
            )
            self.assertTrue(ok, f"Failed to move Context size slider to {target_label}")

        def _assert_all_four_surfaces(browser: Any, *, family_file: str, short_ctx: str, full_tokens: str) -> None:
            # 1) Models card shows Context <short_ctx>
            browser.eval_js("location.hash = '#models'; window.dispatchEvent(new HashChangeEvent('hashchange'));", await_promise=False)
            browser.wait_for(
                f"""[...document.querySelectorAll('.mdl-card')].some(c =>
                    c.textContent.includes({json.dumps(family_file)}) &&
                    [...c.querySelectorAll('.mdl-chip')].some(ch => ch.textContent.includes('Context') && ch.textContent.includes({json.dumps(short_ctx)}))
                )""",
                timeout=12.0,
                desc=f"Models card Context {short_ctx}",
            )
            # 2) Left expandable sidebar shows <short_ctx> context (without manual reload)
            browser.wait_for(
                f"(document.querySelector('.side__foot')?.textContent || '').includes({json.dumps(short_ctx + ' context')})",
                timeout=12.0,
                desc=f"Left sidebar {short_ctx} context",
            )
            # 3) Engine settings shows <short_ctx>
            opened = browser.eval_js(
                f"""(() => {{
                    const card = [...document.querySelectorAll('.mdl-card')].find(c => c.textContent.includes({json.dumps(family_file)}));
                    const btn = card && [...card.querySelectorAll('button')].find(b => b.textContent.includes('Engine settings'));
                    if (!btn) return false;
                    btn.click();
                    return true;
                }})()""",
                await_promise=False,
            )
            self.assertTrue(opened, f"Engine settings button missing for {family_file}")
            browser.wait_for(
                f"(document.querySelector('.mdl-edit .ctx-slider label')?.textContent || '').includes({json.dumps(short_ctx)})",
                timeout=10.0,
                desc=f"Engine settings {short_ctx}",
            )
            browser.eval_js("document.querySelector('.mdl-sheet .dialog__close').click()", await_promise=False)
            browser.wait_for("!document.querySelector('.mdl-sheet')", desc="Engine settings sheet closed")
            # 4) Monitor shows / <full_tokens> tokens
            browser.eval_js("location.hash = '#monitor'; window.dispatchEvent(new HashChangeEvent('hashchange'));", await_promise=False)
            browser.wait_for(
                f"document.body.textContent.includes('/ ' + {json.dumps(full_tokens)} + ' tokens')",
                timeout=12.0,
                desc=f"Monitor / {full_tokens} tokens",
            )

        # Phase 1: Loaded server with explicit_cli_context=32768 -> Engine settings 128K reload
        with tempfile.TemporaryDirectory(prefix="maya-ctx-reload-loaded-") as td1:
            root1 = Path(td1)
            srv1, th1, http_errs1, spawned1 = _start_ctx_server(root1, explicit_cli_ctx=32768)
            browser1 = None
            try:
                browser1, driver1 = _open_browser(chromium_bin, root1 / "chrome-profile")
                browser1.goto(f"http://127.0.0.1:{srv1.server_port}/#models")
                browser1.wait_for(
                    "window.maya && window.maya.S && window.maya.S.health && window.maya.S.health.max_context === 32768",
                    desc="initial 32768 health",
                )
                browser1.wait_for(
                    "(document.querySelector('.side__foot')?.textContent || '').includes('32K context')",
                    desc="initial sidebar 32K context",
                )
                q4_cfg_name = _family_config_name("qwen4moe")
                browser1.wait_for(
                    f"[...document.querySelectorAll('.mdl-card')].some(c => c.textContent.includes({json.dumps(q4_cfg_name)}) && c.textContent.includes('Engine settings'))",
                    desc="phase1 qwen4moe card rendered",
                )
                browser1.eval_js(
                    f"""(() => {{
                        const card = [...document.querySelectorAll('.mdl-card')].find(c => c.textContent.includes({json.dumps(q4_cfg_name)}));
                        const btn = card && [...card.querySelectorAll('button')].find(b => b.textContent.includes('Engine settings'));
                        if (btn) btn.click();
                    }})()""",
                    await_promise=False,
                )
                browser1.wait_for("!!document.querySelector('.mdl-edit')", desc="qwen4moe engine settings open")
                _set_ctx_slider_to(browser1, "128K")
                time.sleep(0.4)
                browser1.wait_for(
                    "!!document.querySelector('.mdl-edit__foot .btn--primary:not([disabled])')",
                    desc="Reload with 128K button enabled",
                )
                browser1.eval_js("document.querySelector('.mdl-edit__foot .btn--primary').click()", await_promise=False)
                browser1.wait_for("!!document.querySelector('.dialog:not(.mdl-sheet) .btn--primary')", desc="confirm 128K reload dialog")
                browser1.eval_js("document.querySelector('.dialog:not(.mdl-sheet) .btn--primary').click()", await_promise=False)
                browser1.wait_for(
                    "window.maya && window.maya.S && window.maya.S.health && window.maya.S.health.max_context === 131072",
                    timeout=15.0,
                    desc="loaded reload updated S.health.max_context to 131072",
                )
                self.assertEqual(srv1.engine.max_context, 131072)
                self.assertIsNone(srv1._explicit_cli_context)
                self.assertIn(("qwen4moe", 131072), spawned1)
                _assert_all_four_surfaces(browser1, family_file=q4_cfg_name, short_ctx="128K", full_tokens="131,072")
                self.assertEqual(browser1.console_errors, [])
                self.assertEqual(browser1.page_errors, [])
                self.assertEqual(browser1.http_errors, [])
                self.assertEqual(http_errs1, [])
            finally:
                if browser1 is not None:
                    browser1.close()
                srv1.shutdown()
                srv1.server_close()
                th1.join(timeout=3.0)

        # Phase 2: Fresh server with explicit_cli_context=32768 -> Unload -> Edit 128K -> Save -> Load
        #          Verify all 4 surfaces update without reload, then switch to ds4 (65536) without clobbering.
        with tempfile.TemporaryDirectory(prefix="maya-ctx-reload-unload-") as td2:
            root2 = Path(td2)
            srv2, th2, http_errs2, spawned2 = _start_ctx_server(root2, explicit_cli_ctx=32768)
            browser2 = None
            try:
                browser2, driver2 = _open_browser(chromium_bin, root2 / "chrome-profile")
                browser2.goto(f"http://127.0.0.1:{srv2.server_port}/#models")
                browser2.wait_for(
                    "window.maya && window.maya.S && window.maya.S.health && window.maya.S.health.max_context === 32768",
                    desc="phase2 initial 32768 health",
                )
                browser2.wait_for(
                    f"[...document.querySelectorAll('.mdl-card')].some(c => c.textContent.includes({json.dumps(q4_cfg_name)}) && c.textContent.includes('Unload'))",
                    desc="phase2 qwen4moe card and Unload button rendered",
                )
                # Click Unload on qwen4moe card.
                unloaded_clicked = browser2.eval_js(
                    f"""(() => {{
                        const card = [...document.querySelectorAll('.mdl-card')].find(c => c.textContent.includes({json.dumps(q4_cfg_name)}));
                        const btn = card && [...card.querySelectorAll('button')].find(b => b.textContent.trim() === 'Unload');
                        if (!btn) return false;
                        btn.click();
                        return true;
                    }})()""",
                    await_promise=False,
                )
                self.assertTrue(unloaded_clicked, "Unload button missing")
                browser2.wait_for(
                    f"""[...document.querySelectorAll('.mdl-card')].some(c =>
                        c.textContent.includes({json.dumps(q4_cfg_name)}) && c.textContent.includes('Unloaded')
                    )""",
                    desc="qwen4moe Unloaded pill",
                )
                # Open Engine settings while unloaded, set Context size to 128K, click Save.
                browser2.eval_js(
                    f"""(() => {{
                        const card = [...document.querySelectorAll('.mdl-card')].find(c => c.textContent.includes({json.dumps(q4_cfg_name)}));
                        const btn = card && [...card.querySelectorAll('button')].find(b => b.textContent.includes('Engine settings'));
                        if (btn) btn.click();
                    }})()""",
                    await_promise=False,
                )
                browser2.wait_for("!!document.querySelector('.mdl-edit')", desc="unloaded engine settings open")
                _set_ctx_slider_to(browser2, "128K")
                time.sleep(0.4)
                browser2.wait_for(
                    "(document.querySelector('.mdl-edit__foot .btn--primary:not([disabled])')?.textContent || '').trim() === 'Save'",
                    desc="Save button enabled while unloaded",
                )
                browser2.eval_js("document.querySelector('.mdl-edit__foot .btn--primary').click()", await_promise=False)
                browser2.wait_for("!document.querySelector('.mdl-sheet')", desc="sheet closed after unloaded save")
                self.assertFalse(srv2.engine.is_running, "model must stay unloaded until Load is clicked")

                # Click Load on qwen4moe card -> _load_active_from_disk re-reads 131072 from disk.
                load_clicked = browser2.eval_js(
                    f"""(() => {{
                        const card = [...document.querySelectorAll('.mdl-card')].find(c => c.textContent.includes({json.dumps(q4_cfg_name)}));
                        const btn = card && [...card.querySelectorAll('button')].find(b => b.textContent.trim() === 'Load');
                        if (!btn) return false;
                        btn.click();
                        return true;
                    }})()""",
                    await_promise=False,
                )
                self.assertTrue(load_clicked, "Load button missing")
                browser2.wait_for(
                    "window.maya && window.maya.S && window.maya.S.health && window.maya.S.health.loaded === true && window.maya.S.health.max_context === 131072",
                    timeout=15.0,
                    desc="poll() refreshed S.health.max_context to 131072 after Load",
                )
                self.assertEqual(srv2.engine.max_context, 131072)
                self.assertIsNone(srv2._explicit_cli_context)
                self.assertIsNone(srv2._context_override)
                self.assertEqual(spawned2[-1], ("qwen4moe", 131072))
                _assert_all_four_surfaces(browser2, family_file=q4_cfg_name, short_ctx="128K", full_tokens="131,072")

                # Switch to ds4 (settings.ctx_max = 65536) and verify 65536 is used, NOT clobbered to 131072 or 32768.
                ds4_cfg_name = _family_config_name("ds4")
                browser2.eval_js("location.hash = '#models'; window.dispatchEvent(new HashChangeEvent('hashchange'));", await_promise=False)
                browser2.wait_for(
                    f"[...document.querySelectorAll('.mdl-card')].some(c => c.textContent.includes({json.dumps(ds4_cfg_name)}))",
                    desc="ds4 card visible",
                )
                sw_clicked = browser2.eval_js(
                    f"""(() => {{
                        const card = [...document.querySelectorAll('.mdl-card')].find(c => c.textContent.includes({json.dumps(ds4_cfg_name)}));
                        const btn = card && [...card.querySelectorAll('button')].find(b => b.textContent.includes('Switch to this'));
                        if (!btn) return false;
                        btn.click();
                        return true;
                    }})()""",
                    await_promise=False,
                )
                self.assertTrue(sw_clicked, "Switch to this button missing for ds4")
                browser2.wait_for("!!document.querySelector('.dialog .btn--primary')", desc="confirm switch to ds4")
                browser2.eval_js("document.querySelector('.dialog .btn--primary').click()", await_promise=False)
                browser2.wait_for(
                    "window.maya && window.maya.S && window.maya.S.health && window.maya.S.health.model === 'ds4' && window.maya.S.health.max_context === 65536",
                    timeout=15.0,
                    desc="ds4 switched at 65536 without clobbering",
                )
                self.assertEqual(srv2.engine.max_context, 65536)
                self.assertEqual(spawned2[-1], ("ds4", 65536))
                _assert_all_four_surfaces(browser2, family_file=ds4_cfg_name, short_ctx="64K", full_tokens="65,536")

                self.assertEqual(browser2.console_errors, [])
                self.assertEqual(browser2.page_errors, [])
                self.assertEqual(browser2.http_errors, [])
                self.assertEqual(http_errs2, [])
                print(f"[webui-ctx-reload-sync] PASS driver={driver2} loaded_reload=128K unload_edit_load=128K switch_ds4=64K")
            finally:
                if browser2 is not None:
                    browser2.close()
                srv2.shutdown()
                srv2.server_close()
                th2.join(timeout=3.0)


if __name__ == "__main__":
    unittest.main()
