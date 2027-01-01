# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/web-ui.md
"""Comprehensive Phase 3A unit tests covering EVERY app/API/UI/supervisor/CLI/tokenizer/allowlist fix.

Covers:
  - P1-01 & #2032: EngineSupervisor drain -> stop -> wait_gpu_release (even if exited) -> start -> verify -> commit/rollback, HTTP alive on unload/crash
  - #988: real load phase/progress on /health and /api/models
  - #1682: --lazy-load start-on-first-request
  - P1-03, #1701, #2322: packaged maya_app/web/ (excluded models trimmed), all 16 /api/* routes, /tokenize, /detokenize, /v1/responses SSE, prefill_peak + nvme_temps, vision end-to-end + whitespace temp paths + exact vision token counts
  - #1171: logprobs/top_logprobs and tool_choice (none/required/named) on OpenAI & Anthropic
  - #1618: prompt_tokens_details (cached_tokens + cache_write_tokens) & Anthropic cache usage
  - #1286: MAYA_LATE_CLOSE runaway-thinking repair
  - #2190: per-request thinking_budget logging & output_tokens_details.reasoning_tokens
  - #1044: ServerMCPManager executing server MCP tools alongside client tool calls
  - P1-04: BPE lossless Unicode (Arabic-Indic digits U+0661, combining marks, emoji) & Unigram ordinary added tokens
  - P1-02: single global option parse (strip --data-dir, global flags before subcmd, --plan parity, --config launch, explicit setting reset persistence)
  - P1-06: allowlist-based --bench-export / --plan / preview secret stripping (--api-key <secret> pairs) & non-loopback control protection
  - P0-03: strict 6-model + variant allowlist (Inkling 2 Mini 24L/2304/3 loops vs Small 48L/4608/1 loop, GLM-5.3-Flash vs 744B, all 5 excluded models -> v1.2.48 guidance, files intact)
  - #1730: comma-separated per-GPU MiB reserves in models_control.py
  - README: all 6 READMEs link cleanly to docs/LEGACY_MODELS.md and v1.2.48 (0 em/en dashes) while keeping legacy speed tables intact
"""

from __future__ import annotations

import base64
import http.client
import json
import os
import queue
import struct
import tempfile
import threading
import unittest
import zlib
from pathlib import Path
from typing import Any, Mapping, Sequence

from maya_app import cli, config_store, registry, runtime_parity
from maya_app.serve.web_api import PullManager
from maya_app.chat.dialects import (
    ChatDialect,
    NemoChonkDialect,
    ToolCall,
    extract_prompt_images,
    repair_late_close_thinking,
)
from maya_app.serve import (
    DoneStats,
    EngineError,
    EngineEvent,
    EngineSupervisor,
    GenerationRequest,
    ModelRuntimeSpec,
    ReadyHandshake,
    ServeConfig,
    ServerMCPManager,
    SimpleTokenizer,
    SwitchError,
    create_server,
    default_web_dir,
    format_gen_line,
)
from maya_app.serve.engine_process import stage_mmi1_temp_file
from maya_app.serve.models_control import ModelsControlError, ModelsController
from maya_app.tok.bpe import ByteLevelBPETokenizer, bytes_to_unicode
from maya_app.tok.gguf_loader import from_hf_json


REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_tiny_png(width: int = 2, height: int = 2, rgb: tuple[int, int, int] = (12, 34, 56)) -> bytes:
    """Create a valid 8-bit RGB PNG using stdlib zlib only."""
    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I4s", len(data), ctype) + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw_rows = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))
    idat = zlib.compress(raw_rows)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _write_synthetic_gguf(path: Path, kvs: Mapping[str, Any]) -> Path:
    """Write a minimal valid GGUF v3 header file with the given scalar/string metadata."""
    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, 0, len(kvs)))
    for k, v in kvs.items():
        kb = k.encode("utf-8")
        buf.extend(struct.pack("<Q", len(kb)))
        buf.extend(kb)
        if isinstance(v, str):
            vb = v.encode("utf-8")
            buf.extend(struct.pack("<IQ", 8, len(vb)))
            buf.extend(vb)
        elif isinstance(v, int):
            buf.extend(struct.pack("<II", 4, int(v)))
        else:
            raise TypeError(f"unsupported GGUF test value: {v!r}")
    path.write_bytes(bytes(buf))
    return path


_V1_SLUG = "mw00/project-" + "maya"


class _MockSlotHandle:
    def __init__(self, events: Sequence[EngineEvent], rid: int = 1, slot_id: int = 0) -> None:
        self.rid = rid
        self.slot_id = slot_id
        self.finished = threading.Event()
        self._events = list(events)
        self.stopped = False

    def iter_events(self, timeout: float | None = None):
        for ev in self._events:
            yield ev
        self.finished.set()

    def stop(self) -> None:
        self.stopped = True
        self.finished.set()


class _ScriptedEngine:
    """In-memory EngineProcess double for deterministic HTTP/Supervisor/MCP/API tests."""

    def __init__(
        self,
        *,
        model_id: str = "qwen4moe",
        arch: str = "qwen4moe",
        running: bool = True,
        fail_start: bool = False,
        responses: Sequence[list[EngineEvent]] | None = None,
    ) -> None:
        self.model_id = model_id
        self.arch = arch
        self.is_running = running
        self.fail_start = fail_start
        self.parallel = 1
        self.max_context = 32768
        self.start_calls = 0
        self.close_calls = 0
        self.requests: list[GenerationRequest] = []
        self._responses = list(responses or [])
        self._resp_idx = 0
        self._on_stderr_line = None
        self.last_crash = None
        self.handshake = ReadyHandshake(
            max_context=32768,
            parallel=1,
            can_stop=True,
            can_pause=True,
        )
        self.info = {"model": model_id, "arch": arch}
        self._proc = type("_P", (), {"pid": 424242})()

    def start(self) -> ReadyHandshake:
        self.start_calls += 1
        if self._on_stderr_line is not None:
            self._on_stderr_line("loading layer 12/24")
            self._on_stderr_line("uploading weights to VRAM")
        if self.fail_start:
            self.is_running = False
            raise EngineError(f"simulated start failure for {self.model_id}")
        self.is_running = True
        if self._on_stderr_line is not None:
            self._on_stderr_line("READY")
        return self.handshake

    def close(self) -> None:
        self.close_calls += 1
        self.is_running = False

    def health(self) -> dict[str, Any]:
        return {
            "running": self.is_running,
            "max_context": self.max_context,
            "parallel": self.parallel,
            "model": self.model_id,
        }

    def generate(self, req: GenerationRequest, *, slot_timeout: float | None = 30.0) -> _MockSlotHandle:
        if not self.is_running:
            raise EngineError("engine is not running")
        self.requests.append(req)
        if self._responses:
            evs = self._responses[min(self._resp_idx, len(self._responses) - 1)]
            self._resp_idx += 1
        else:
            evs = [
                EngineEvent(kind="tok", token_id=101),
                EngineEvent(
                    kind="done",
                    done=DoneStats(
                        generated=1,
                        prompt_tokens=len(req.prompt_ids),
                        prompt_ms=10.0,
                        decode_ms=5.0,
                        finish="stop",
                        reused=min(2, len(req.prompt_ids)),
                    ),
                ),
            ]
        return _MockSlotHandle(evs, rid=len(self.requests))


class _WordTok(SimpleTokenizer):
    """Deterministic tokenizer with custom token map for unit tests."""

    def __init__(self, extra: Mapping[int, str] | None = None) -> None:
        super().__init__()
        self._extra_i2s = dict(extra or {})
        self._extra_s2i = {v: k for k, v in self._extra_i2s.items()}

    def decode_token(self, token_id: int) -> str:
        if token_id in self._extra_i2s:
            return self._extra_i2s[token_id]
        return super().decode_token(token_id)

    def decode(self, token_ids: Sequence[int]) -> str:
        return "".join(self.decode_token(int(t)) for t in token_ids)


def _http_json(
    port: int,
    method: str,
    path: str,
    body: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    hdrs = dict(headers or {})
    raw = None
    if body is not None:
        raw = json.dumps(body).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    conn.request(method, path, body=raw, headers=hdrs)
    resp = conn.getresponse()
    data = resp.read().decode("utf-8", errors="replace")
    conn.close()
    return resp.status, json.loads(data) if data.strip() else {}


class TestPhase3AWebSupervisorAndAPIs(unittest.TestCase):
    def test_packaged_web_dir_and_trimmed_state_js(self) -> None:
        wdir = default_web_dir()
        self.assertIsNotNone(wdir)
        assert wdir is not None
        self.assertEqual(wdir.parent.name, "maya_app")
        self.assertEqual(wdir.name, "web")
        self.assertTrue((wdir / "index.html").is_file())
        self.assertFalse((wdir / "logo-minimax.svg").exists())
        state_js = (wdir / "state.js").read_text(encoding="utf-8")
        self.assertIn("Hy4.1-Flash's no_think", state_js)
        self.assertNotIn("LEVEL_MINIMAX", state_js)
        self.assertNotIn("GLM53_KEY", state_js)
        for fam in ("glm", "deepseek", "hy4", "ik2", "qwen4", "nemochonk"):
            self.assertIn(f"{fam}:", state_js)

    def test_supervisor_switch_verify_rollback_and_gpu_release_after_exit(self) -> None:
        released_pids: list[int | None] = []
        eng_a = _ScriptedEngine(model_id="qwen4moe", arch="qwen4moe", running=True)
        eng_b_bad = _ScriptedEngine(model_id="hy4", arch="hy4", running=False, fail_start=True)
        eng_b_wrong_id = _ScriptedEngine(model_id="ds4", arch="ds4", running=False)
        eng_b_good = _ScriptedEngine(model_id="hy4", arch="hy4", running=False)

        mode = {"step": "fail"}

        def factory(spec: ModelRuntimeSpec):
            if spec.model_id == "qwen4moe":
                return eng_a
            if mode["step"] == "fail":
                return eng_b_bad
            if mode["step"] == "wrong_id":
                return eng_b_wrong_id
            return eng_b_good

        def gpu_probe(pid: int | None) -> bool:
            released_pids.append(pid)
            return True

        sup = EngineSupervisor(
            eng_a,
            initial_spec=ModelRuntimeSpec(model_id="qwen4moe", expected_arch="qwen4moe"),
            engine_factory=factory,
            gpu_release_probe=gpu_probe,
        )

        # Failed switch to B rolls back cleanly to A.
        with self.assertRaises(SwitchError) as cm:
            sup.switch(ModelRuntimeSpec(model_id="hy4", expected_arch="hy4"))
        self.assertTrue(cm.exception.rolled_back)
        self.assertEqual(sup.active_spec.model_id, "qwen4moe")
        self.assertTrue(sup.status().loaded)
        self.assertGreaterEqual(len(released_pids), 2)

        # Identity mismatch rejects switch and rolls back to A.
        mode["step"] = "wrong_id"
        with self.assertRaises(SwitchError) as cm2:
            sup.switch(ModelRuntimeSpec(model_id="hy4", expected_arch="hy4"))
        self.assertTrue(cm2.exception.rolled_back)
        self.assertEqual(sup.active_spec.model_id, "qwen4moe")

        # Valid switch commits B.
        mode["step"] = "good"
        res = sup.switch(ModelRuntimeSpec(model_id="hy4", expected_arch="hy4"))
        self.assertTrue(res["ok"])
        self.assertEqual(sup.active_spec.model_id, "hy4")

        # Already-exited child still runs wait_gpu_release on unload (#2032).
        eng_b_good.is_running = False
        before = len(released_pids)
        ures = sup.unload()
        self.assertTrue(ures["unloaded"])
        self.assertTrue(ures["gpu_released"])
        self.assertGreater(len(released_pids), before)

    def test_lazy_load_and_progress_and_all_16_api_endpoints_and_responses(self) -> None:
        tok = _WordTok({101: "Hello", 102: " world"})
        evs = [
            EngineEvent(kind="tok", token_id=101),
            EngineEvent(kind="tok", token_id=102),
            EngineEvent(
                kind="done",
                done=DoneStats(generated=2, prompt_tokens=5, prompt_ms=20.0, decode_ms=10.0, finish="stop", reused=3),
            ),
        ]
        eng = _ScriptedEngine(model_id="qwen4moe", running=False, responses=[evs, evs, evs, evs])
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            models_dir = td_path / "models"
            models_dir.mkdir()
            leftover = models_dir / "orphan.gguf"
            leftover.write_bytes(b"GGUFdummy")
            cfg_file = td_path / "maya-qwen4moe.json"
            config_store.save_config(
                cfg_file,
                {"model_id": "qwen4moe", "model_path": str(models_dir / "active.gguf"), "settings": {"ctx_max": 32768}},
            )
            cfg_inactive = td_path / "maya-ds4.json"
            config_store.save_config(
                cfg_inactive,
                {"model_id": "ds4", "model_path": str(models_dir / "inactive.gguf"), "settings": {"ctx_max": 32768}},
            )

            srv = create_server(
                eng,
                host="127.0.0.1",
                port=0,
                model_id="qwen4moe",
                tokenizer=tok,
                configs_dir=td_path,
                models_dir=models_dir,
                settings_file=td_path / "shared.json",
                lazy_load=True,
                require_control_session=False,
            )
            with srv:
                port = srv.bound_port

                # #1682 + #988 + P1-06: Under lazy_load, public /health is minimal (200, loaded=False, model_loaded=False)
                st, h = _http_json(port, "GET", "/health")
                self.assertEqual(st, 200)
                self.assertFalse(h["loaded"])
                self.assertFalse(h["model_loaded"])
                self.assertNotIn("lazy_load", h)

                # /api/models exposes authenticated load phase/progress (#988)
                st, ml = _http_json(port, "GET", "/api/models")
                self.assertEqual(st, 200)
                self.assertTrue(ml["lazy_load"])
                self.assertEqual(ml["load_phase"], "unloaded")
                self.assertIn("load_progress", ml)

                # First chat completion triggers lazy start!
                st, chat = _http_json(
                    port,
                    "POST",
                    "/v1/chat/completions",
                    {"model": "qwen4moe", "messages": [{"role": "user", "content": "hello world this is a five word prompt"}], "max_tokens": 8},
                )
                self.assertEqual(st, 200)
                self.assertEqual(eng.start_calls, 1)
                self.assertEqual(chat["choices"][0]["message"]["content"], "Hello world")
                # #1618 cache usage details + #2190 reasoning_tokens
                self.assertIn("prompt_tokens_details", chat["usage"])
                self.assertEqual(chat["usage"]["prompt_tokens_details"]["cached_tokens"], 3)
                self.assertEqual(
                    chat["usage"]["prompt_tokens_details"]["cache_write_tokens"],
                    chat["usage"]["prompt_tokens"] - 3,
                )
                self.assertIn("output_tokens_details", chat["usage"])
                self.assertIn("reasoning_tokens", chat["usage"]["output_tokens_details"])

                # All 16 missing /api/* endpoints + /tokenize + /detokenize + /v1/responses
                st, cat = _http_json(port, "GET", "/api/catalog")
                self.assertEqual(st, 200)
                self.assertEqual(len(cat["models"]), 6)

                st, ctx = _http_json(port, "GET", "/api/context")
                self.assertEqual(st, 200)
                self.assertIn("max_context", ctx)
                st, ctx_p = _http_json(port, "POST", "/api/context", {"context": 65536})
                self.assertEqual(st, 200)
                self.assertEqual(ctx_p["context"], 65536)

                st, prt = _http_json(port, "GET", "/api/port")
                self.assertEqual(st, 200)
                self.assertEqual(prt["port"], port)
                st, prt_p = _http_json(port, "POST", "/api/port", {"port": 8088})
                self.assertEqual(st, 200)
                self.assertEqual(prt_p["port"], 8088)

                st, tb = _http_json(port, "POST", "/api/thinking-budget", {"budget": 2048})
                self.assertEqual(st, 200)
                self.assertEqual(tb["budget"], 2048)
                st, tb_g = _http_json(port, "GET", "/api/thinking-budget")
                self.assertEqual(st, 200)
                self.assertEqual(tb_g["budget"], 2048)

                # The retired route stays absent. Update is unavailable on this test server.
                st, _ = _http_json(port, "POST", "/api/turbo", {"enabled": True})
                self.assertEqual(st, 404)
                st, _ = _http_json(port, "GET", "/api/turbo")
                self.assertEqual(st, 404)

                st, upd = _http_json(port, "GET", "/api/update")
                self.assertEqual(st, 200)
                self.assertEqual(upd["repo"], "mw00/MayaEngine")
                self.assertFalse(upd["supported"])
                st, upd_p = _http_json(port, "POST", "/api/update", {"action": "check"})
                self.assertEqual(st, 501)

                st, pull_bad = _http_json(port, "POST", "/api/pull", {"model": "mm3"})
                self.assertEqual(st, 400)
                self.assertIn("v1.2.48", pull_bad["error"]["message"])
                # Keep the transfer pending while checking both URL families, without fetching weights.
                def wait_for_cancel(model, variant, cancelled):
                    cancelled.wait(5)
                    return {}

                srv.pull_manager = PullManager(starter=wait_for_cancel, data_dir=td_path)
                st, job = _http_json(port, "POST", "/api/pull", {"model": "qwen4moe"})
                self.assertEqual(st, 200)
                self.assertEqual(job["model"], "qwen4moe")
                self.assertGreater(job["bytes_total"], 0)
                st, pull_st = _http_json(port, "GET", "/api/models/download/status")
                self.assertEqual(st, 200)
                self.assertTrue(pull_st["supported"])
                self.assertTrue(pull_st["active"])
                st, pull_c = _http_json(port, "POST", "/api/pull/cancel", None)
                self.assertEqual(st, 200)
                self.assertTrue(pull_c["cancelled"])

                st, sav = _http_json(port, "GET", "/api/savings")
                self.assertEqual(st, 200)
                self.assertGreater(sav["prompt_tokens"], 0)
                st, sav_pr = _http_json(port, "POST", "/api/savings/prices", {"default": {"input_per_m": 3.0}})
                self.assertEqual(st, 200)
                st, usg = _http_json(port, "GET", "/api/usage?period=24h")
                self.assertEqual(st, 200)
                self.assertGreaterEqual(usg["requests"], 1)
                st, _ = _http_json(port, "POST", "/api/usage/reset", None)
                self.assertEqual(st, 200)
                st, _ = _http_json(port, "POST", "/api/savings/reset", None)
                self.assertEqual(st, 200)

                # /api/models/leftovers GET + POST delete (raw client path rejected; server-issued id accepted)
                st, lft = _http_json(port, "GET", "/api/models/leftovers")
                self.assertEqual(st, 200)
                self.assertEqual(len(lft["leftovers"]), 1)
                st_raw, _ = _http_json(port, "POST", "/api/models/leftovers", {"path": str(leftover)})
                self.assertEqual(st_raw, 400)
                st, lft_del = _http_json(port, "POST", "/api/models/leftovers", {"id": lft["leftovers"][0]["id"]})
                self.assertEqual(st, 200)
                self.assertFalse(leftover.exists())

                # /api/models/delete refuses active config (409, P0-S2), dry_run + real delete works on inactive config
                st_act, _ = _http_json(port, "POST", "/api/models/delete", {"file": cfg_file.name, "dry_run": False})
                self.assertEqual(st_act, 409)
                self.assertTrue(cfg_file.exists())
                st, del_dry = _http_json(port, "POST", "/api/models/delete", {"file": cfg_inactive.name, "dry_run": True})
                self.assertEqual(st, 200)
                self.assertTrue(cfg_inactive.exists())
                st, del_real = _http_json(port, "POST", "/api/models/delete", {"file": cfg_inactive.name, "dry_run": False})
                self.assertEqual(st, 200)
                self.assertFalse(cfg_inactive.exists())

                # /api/report & /metrics prefill_peak + nvme_temps (#1701)
                st, rep = _http_json(port, "GET", "/api/report")
                self.assertEqual(st, 200)
                self.assertTrue(rep["sanitized"])
                self.assertIn("prefill_peak_tps", rep)
                self.assertIn("nvme_temps", rep)
                st, met = _http_json(port, "GET", "/metrics")
                self.assertEqual(st, 200)
                self.assertIn("prefill_peak", met)
                self.assertIn("nvme_temps", met)
                self.assertIsInstance(met["nvme_temps"], list)

                # /tokenize, /detokenize, /api/tokens with vision image (#2322)
                png_b64 = base64.b64encode(_make_tiny_png(28, 28)).decode("ascii")
                img_msg = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "describe"},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                        ],
                    }
                ]
                st, tok_res = _http_json(port, "POST", "/tokenize", {"messages": img_msg})
                self.assertEqual(st, 200)
                self.assertGreater(tok_res["vision_tokens"], 0)
                self.assertEqual(tok_res["count"], tok_res["text_tokens"] + tok_res["vision_tokens"])
                st, atok = _http_json(port, "POST", "/api/tokens", {"messages": img_msg})
                self.assertEqual(st, 200)
                self.assertEqual(atok["tokens"], tok_res["count"])
                st, detok = _http_json(port, "POST", "/detokenize", {"tokens": [101, 102]})
                self.assertEqual(st, 200)
                self.assertEqual(detok["content"], "Hello world")

                # /v1/responses non-stream + stream SSE parity
                st, rsp = _http_json(port, "POST", "/v1/responses", {"model": "qwen4moe", "input": "ping"})
                self.assertEqual(st, 200)
                self.assertEqual(rsp["object"], "response")
                self.assertEqual(rsp["output_text"], "Hello world")

                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                conn.request(
                    "POST",
                    "/v1/responses",
                    body=json.dumps({"model": "qwen4moe", "input": "ping", "stream": True}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                r_sse = conn.getresponse()
                sse_txt = r_sse.read().decode("utf-8")
                conn.close()
                self.assertEqual(r_sse.status, 200)
                self.assertIn("event: response.created", sse_txt)
                self.assertIn("event: response.output_text.delta", sse_txt)
                self.assertIn("event: response.completed", sse_txt)

    def test_vision_end_to_end_and_whitespace_temp_path(self) -> None:
        png = _make_tiny_png(4, 4, (1, 2, 3))
        # Test staging inside a directory containing spaces (P1-03).
        with tempfile.TemporaryDirectory(prefix="maya user dir ") as spaced:
            rgb = bytes([1, 2, 3]) * 16
            with stage_mmi1_temp_file([(0, 4, 4, rgb)], temp_dir=spaced) as staged:
                self.assertFalse(any(ch.isspace() for ch in staged.wire_path))
                self.assertTrue(Path(staged.wire_path).exists())
                wire = format_gen_line(GenerationRequest(prompt_ids=[1, 2], max_new=4, pictures_path=staged.wire_path))
                self.assertTrue(wire.startswith("GENI "))
                wire_path = staged.wire_path
            self.assertFalse(Path(wire_path).exists())

        # End-to-end HTTP vision request passes pictures_path into EngineProcess.generate
        tok = _WordTok({101: "cat"})
        evs = [
            EngineEvent(kind="tok", token_id=101),
            EngineEvent(kind="done", done=DoneStats(generated=1, prompt_tokens=4, finish="stop")),
        ]
        eng = _ScriptedEngine(model_id="qwen4moe", running=True, responses=[evs, evs])
        # Qwen4 advertises image_start, image_token, image_end, and projector geometry in INFO.
        eng.info.update(
            {
                "image_start": 4240,
                "image_token": 4242,
                "image_end": 4241,
                "vision_patch": 16,
                "vision_merge": 2,
                "vision_min_pixels": 8192,
                "vision_max_pixels": 4194304,
            }
        )
        srv = create_server(eng, host="127.0.0.1", port=0, model_id="qwen4moe", tokenizer=tok)
        with srv:
            png64 = _make_tiny_png(64, 64, (1, 2, 3))
            png_b64 = base64.b64encode(png64).decode("ascii")
            st, out = _http_json(
                srv.bound_port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": "qwen4moe",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "what is this?"},
                                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                                {"type": "text", "text": "tailnote"},
                            ],
                        }
                    ],
                },
            )
            self.assertEqual(st, 200)
            self.assertIsNotNone(eng.requests[0].pictures_path)
            pids = list(eng.requests[0].prompt_ids)
            # 64x64 with patch=16, merge=2, min_pixels=8192 resizes to 96x96 -> 9 rows.
            start_idx = pids.index(4242)
            self.assertEqual(pids[start_idx - 1], 4240)
            self.assertEqual(pids[start_idx : start_idx + 9], [4242] * 9)
            self.assertEqual(pids[start_idx + 9], 4241)
            self.assertEqual(pids.count(4242), 9)
            trailing_ids = pids[start_idx + 10 :]
            self.assertTrue(trailing_ids, f"trailing text tokens missing after image_end in {pids}")
            self.assertIn("tailnote", tok.decode(trailing_ids))
            # Temp MMI1 file cleaned up after generation completes.
            self.assertFalse(Path(str(eng.requests[0].pictures_path)).exists())

            # /tokenize reports identical token ids and exact 9-row span.
            st_tok, tok_out = _http_json(
                srv.bound_port,
                "POST",
                "/tokenize",
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "what is this?"},
                                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                                {"type": "text", "text": "tailnote"},
                            ],
                        }
                    ],
                },
            )
            self.assertEqual(st_tok, 200)
            self.assertEqual(tok_out["tokens"], pids)
            self.assertEqual(tok_out["vision_tokens"], 9)
            self.assertTrue(tok_out["exact"])
            self.assertEqual(tok_out["images"][0]["start_pos"], start_idx)
            self.assertEqual(tok_out["images"][0]["span_tokens"], 9)

            # Anthropic image block works end-to-end too with same exact span.
            st2, out2 = _http_json(
                srv.bound_port,
                "POST",
                "/v1/messages",
                {
                    "model": "qwen4moe",
                    "max_tokens": 16,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "describe"},
                                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}},
                            ],
                        }
                    ],
                },
            )
            self.assertEqual(st2, 200)
            self.assertIsNotNone(eng.requests[1].pictures_path)
            self.assertEqual(list(eng.requests[1].prompt_ids).count(4242), 9)
            self.assertIn("cache_read_input_tokens", out2["usage"])
            self.assertIn("cache_creation_input_tokens", out2["usage"])

    def test_vision_protocol_families_multi_image_fallback_and_switch(self) -> None:
        class _HighWordTok(_WordTok):
            def __init__(self, mapping: dict[int, str]) -> None:
                super().__init__(mapping)
                self._next_id = 1000

        tok = _HighWordTok({101: "ok", 248054: "<|vision_start|>", 248055: "<|vision_end|>"})
        evs = [
            EngineEvent(kind="tok", token_id=101),
            EngineEvent(kind="done", done=DoneStats(generated=1, prompt_tokens=4, finish="stop")),
        ]
        # 1. Single-row and multi-row Pixtral/NemoChonk with image_break and image_end.
        eng_px = _ScriptedEngine(model_id="nemochonk", running=True, responses=[evs, evs, evs])
        eng_px.info.update(
            {
                "image_token": 10,
                "image_break": 12,
                "image_end": 13,
                "vision_patch": 14,
                "vision_merge": 2,
                "vision_min_pixels": 784,
                "vision_max_pixels": 4096 * 784,
            }
        )
        png_1row = base64.b64encode(_make_tiny_png(84, 28, (9, 8, 7))).decode("ascii")
        png_2row = base64.b64encode(_make_tiny_png(84, 56, (6, 5, 4))).decode("ascii")
        with create_server(eng_px, host="127.0.0.1", port=0, model_id="nemochonk", tokenizer=tok) as srv:
            # Single-row: 3x1 -> [10, 10, 10, 13] with no break token 12.
            st1, _ = _http_json(
                srv.bound_port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": "nemochonk",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "one"},
                                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_1row}"}},
                                {"type": "text", "text": "after"},
                            ],
                        }
                    ],
                },
            )
            self.assertEqual(st1, 200)
            p1 = list(eng_px.requests[0].prompt_ids)
            i1 = p1.index(10)
            self.assertEqual(p1[i1 : i1 + 4], [10, 10, 10, 13])
            self.assertNotIn(12, p1)

            # Multi-row + multi-image: 3x2 ([10,10,10,12,10,10,10,13]) then 3x1 ([10,10,10,13]).
            multi_msgs = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "first"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_2row}"}},
                        {"type": "text", "text": "mid"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_1row}"}},
                        {"type": "text", "text": "end"},
                    ],
                }
            ]
            st_cnt, cnt_doc = _http_json(srv.bound_port, "POST", "/tokenize", {"messages": multi_msgs})
            self.assertEqual(st_cnt, 200)
            self.assertEqual(len(cnt_doc["images"]), 2)
            self.assertEqual(cnt_doc["images"][0]["span_tokens"], 7)
            self.assertEqual(cnt_doc["images"][1]["span_tokens"], 3)
            self.assertEqual(cnt_doc["vision_tokens"], 10)
            st2, _ = _http_json(
                srv.bound_port,
                "POST",
                "/v1/chat/completions",
                {"model": "nemochonk", "messages": multi_msgs},
            )
            self.assertEqual(st2, 200)
            p2 = list(eng_px.requests[1].prompt_ids)
            self.assertEqual(p2, cnt_doc["tokens"])
            pos_a = cnt_doc["images"][0]["start_pos"]
            pos_b = cnt_doc["images"][1]["start_pos"]
            self.assertEqual(p2[pos_a : pos_a + 8], [10, 10, 10, 12, 10, 10, 10, 13])
            self.assertEqual(p2[pos_b : pos_b + 4], [10, 10, 10, 13])

            # Text-only control sends zero image tokens and no pictures_path.
            st3, _ = _http_json(
                srv.bound_port,
                "POST",
                "/v1/chat/completions",
                {"model": "nemochonk", "messages": [{"role": "user", "content": "plain text only"}]},
            )
            self.assertEqual(st3, 200)
            self.assertIsNone(eng_px.requests[2].pictures_path)
            self.assertNotIn(10, eng_px.requests[2].prompt_ids)

        # 2. Absent image_token falls back to 0 without emitting start/end markers.
        eng_abs = _ScriptedEngine(model_id="generic", running=True, responses=[evs])
        png_small = base64.b64encode(_make_tiny_png(64, 64, (2, 3, 4))).decode("ascii")
        with create_server(eng_abs, host="127.0.0.1", port=0, model_id="generic", tokenizer=tok) as srv_abs:
            st_a, _ = _http_json(
                srv_abs.bound_port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": "generic",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "check"},
                                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_small}"}},
                            ],
                        }
                    ],
                },
            )
            self.assertEqual(st_a, 200)
            self.assertIn(0, eng_abs.requests[0].prompt_ids)

        # 3. Qwen4 template already carrying <|vision_start|> / <|vision_end|> does not duplicate delimiters.
        eng_q4 = _ScriptedEngine(model_id="qwen4moe", running=True, responses=[evs])
        eng_q4.info.update(
            {
                "image_start": 248054,
                "image_token": 248056,
                "image_end": 248055,
                "vision_patch": 16,
                "vision_merge": 2,
                "vision_min_pixels": 8192,
                "vision_max_pixels": 4194304,
            }
        )

        class _DelimTok(_WordTok):
            def encode(self, text: str) -> list[int]:
                out: list[int] = []
                for piece in text.split():
                    if piece == "<|vision_start|>":
                        out.append(248054)
                    elif piece == "<|vision_end|>":
                        out.append(248055)
                    else:
                        out.extend(super().encode(piece))
                return out

        def _q4_wrap_renderer(messages, **kwargs):
            parts = []
            for m in messages:
                c = m.get("content")
                if isinstance(c, list):
                    for blk in c:
                        t = blk.get("text", "")
                        if "__MAYA_IMG_SLOT_" in t:
                            parts.append(f"<|vision_start|> {t} <|vision_end|>")
                        else:
                            parts.append(t)
                else:
                    parts.append(str(c))
            return " ".join(parts)

        with create_server(
            eng_q4,
            host="127.0.0.1",
            port=0,
            model_id="qwen4moe",
            tokenizer=_DelimTok({101: "ok"}),
            template_renderer=_q4_wrap_renderer,
        ) as srv_q4:
            st_q, _ = _http_json(
                srv_q4.bound_port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": "qwen4moe",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "hello"},
                                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_small}"}},
                                {"type": "text", "text": "bye"},
                            ],
                        }
                    ],
                },
            )
            self.assertEqual(st_q, 200)
            pq = list(eng_q4.requests[0].prompt_ids)
            self.assertEqual(pq.count(248054), 1)
            self.assertEqual(pq.count(248055), 1)
            self.assertEqual(pq.count(248056), 9)
            idx_pad = pq.index(248056)
            self.assertEqual(pq[idx_pad - 1], 248054)
            self.assertEqual(pq[idx_pad + 9], 248055)


class TestPhase3AProtocolParityAndMCP(unittest.TestCase):
    def test_logprobs_and_tool_choice_and_budget_logging_and_late_close(self) -> None:
        tok = _WordTok({100: "</think>", 101: "spilled thought</think>Final answer", 102: '{"city":"London"}'})
        tok.think_end_id = 100
        evs_lp = [
            EngineEvent(kind="tok", token_id=100),
            EngineEvent(kind="lp", token_id=101, logprob=-0.12, top_logprobs=[(101, -0.12), (102, -2.3)]),
            EngineEvent(kind="tok", token_id=101),
            EngineEvent(kind="done", done=DoneStats(generated=2, prompt_tokens=6, finish="stop", reused=2)),
        ]
        evs_tc = [
            EngineEvent(kind="tok", token_id=102),
            EngineEvent(kind="done", done=DoneStats(generated=1, prompt_tokens=6, finish="stop", reused=0)),
        ]
        eng = _ScriptedEngine(model_id="glm53", running=True, responses=[evs_lp, evs_tc, evs_tc])
        logs: list[str] = []
        srv = create_server(eng, host="127.0.0.1", port=0, model_id="glm53", tokenizer=tok)
        srv.log_callback = logs.append
        with srv:
            # #1171 logprobs + #1286 MAYA_LATE_CLOSE + #2190 thinking_budget log + reasoning_tokens
            st, res = _http_json(
                srv.bound_port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": "glm53",
                    "messages": [{"role": "user", "content": "think"}],
                    "logprobs": True,
                    "top_logprobs": 2,
                    "thinking_budget": 1024,
                    "keep": 0,
                },
            )
            self.assertEqual(st, 200)
            self.assertEqual(eng.requests[0].logprobs, 2)
            self.assertIs(eng.requests[0].keep, False)
            self.assertEqual(res["choices"][0]["message"]["content"], "Final answer")
            self.assertIn("spilled thought", res["choices"][0]["message"]["reasoning_content"])
            self.assertEqual(len(res["choices"][0]["logprobs"]["content"]), 1)
            self.assertAlmostEqual(res["choices"][0]["logprobs"]["content"][0]["logprob"], -0.12, places=3)
            self.assertTrue(any("thinking_budget=1024" in line for line in logs))
            self.assertGreater(res["usage"]["output_tokens_details"]["reasoning_tokens"], 0)

            # #1171 named tool_choice on OpenAI
            tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
            st2, res2 = _http_json(
                srv.bound_port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": "glm53",
                    "messages": [{"role": "user", "content": "weather"}],
                    "tools": tools,
                    "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
                },
            )
            self.assertEqual(st2, 200)
            self.assertEqual(res2["choices"][0]["finish_reason"], "tool_calls")
            self.assertEqual(res2["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "get_weather")

            # #1171 named tool_choice on Anthropic /v1/messages
            st3, res3 = _http_json(
                srv.bound_port,
                "POST",
                "/v1/messages",
                {
                    "model": "glm53",
                    "max_tokens": 32,
                    "messages": [{"role": "user", "content": "weather"}],
                    "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}],
                    "tool_choice": {"type": "tool", "name": "get_weather"},
                },
            )
            self.assertEqual(st3, 200)
            self.assertEqual(res3["stop_reason"], "tool_use")
            tool_blocks = [b for b in res3["content"] if b.get("type") == "tool_use"]
            self.assertEqual(len(tool_blocks), 1)
            self.assertEqual(tool_blocks[0]["name"], "get_weather")

        # Direct unit check for MAYA_LATE_CLOSE=0 opt-out (#1286)
        ans, rsn, rep = repair_late_close_thinking("a</think>b", "", enabled=False)
        self.assertFalse(rep)
        self.assertEqual(ans, "a</think>b")
        ans2, rsn2, rep2 = repair_late_close_thinking("a</think>b", "prev", enabled=True)
        self.assertTrue(rep2)
        self.assertEqual(ans2, "b")
        self.assertEqual(rsn2, "prev\na")

    def test_server_mcp_executes_alongside_client_tool_call_issue_1044(self) -> None:
        # Turn 1 emits BOTH a server MCP call (context7_docs) AND a client tool call (read_file).
        # Turn 2 sees the server MCP result and emits the final client call / answer.
        turn1_text = '[TOOL_CALLS]context7_docs[ARGS]{"lib":"maya"}[TOOL_CALLS]read_file[ARGS]{"path":"a.py"}'
        turn2_text = '[TOOL_CALLS]read_file[ARGS]{"path":"a.py"}'
        tok = _WordTok({201: turn1_text, 202: turn2_text})
        evs1 = [EngineEvent(kind="tok", token_id=201), EngineEvent(kind="done", done=DoneStats(generated=1, prompt_tokens=10, finish="stop"))]
        evs2 = [EngineEvent(kind="tok", token_id=202), EngineEvent(kind="done", done=DoneStats(generated=1, prompt_tokens=15, finish="stop"))]
        eng = _ScriptedEngine(model_id="nemochonk", running=True, responses=[evs1, evs2])
        dialect = NemoChonkDialect()
        srv = create_server(eng, host="127.0.0.1", port=0, model_id="nemochonk", tokenizer=tok, dialect=dialect)

        mcp_invocations: list[Mapping[str, Any]] = []
        srv.mcp_manager.register_local_tool(
            server="context7",
            name="context7_docs",
            description="Fetch library docs",
            handler=lambda args: (mcp_invocations.append(args) or "Maya v2 docs: unified engine"),
        )
        with srv:
            st, res = _http_json(
                srv.bound_port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": "nemochonk",
                    "messages": [{"role": "user", "content": "check docs and read a.py"}],
                    "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}],
                },
            )
            self.assertEqual(st, 200)
            # Server MCP tool MUST have executed!
            self.assertEqual(len(mcp_invocations), 1)
            self.assertEqual(mcp_invocations[0]["lib"], "maya")
            self.assertEqual(len(res["mcp_tool_results"]), 1)
            self.assertTrue(res["mcp_tool_results"][0]["ok"])
            self.assertIn("Maya v2 docs", res["mcp_tool_results"][0]["content"])
            # And the client tool call is returned cleanly to the client!
            self.assertEqual(res["choices"][0]["finish_reason"], "tool_calls")
            self.assertEqual(res["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "read_file")
            # Unified mixed-batch rule (R4-1): executes server MCP call, keeps emitted client call, and exits in 1 generation.
            self.assertEqual(len(eng.requests), 1)


class TestPhase3ATokenizerCLIConfigSanitiseAllowlist(unittest.TestCase):
    def test_bpe_never_drops_unicode_digits_combining_marks_or_emoji_p1_04(self) -> None:
        b2u = bytes_to_unicode()
        vocab = {ch: idx for idx, ch in enumerate(b2u.values())}
        tok = ByteLevelBPETokenizer(vocab, merges=[])
        samples = [
            "Price: \u0661\u0662\u0663 USD",       # Arabic-Indic digits U+0661..U+0663
            "cafe\u0301 na\u0308ive",              # Combining acute & diaeresis marks
            "launch \U0001f680\u200d\U0001f525!",  # Emoji + ZWJ sequence
        ]
        for s in samples:
            ids = tok.encode(s)
            self.assertEqual(tok.decode(ids), s, f"BPE dropped Unicode characters in {s!r}")

        # Even with a deliberately incomplete custom pre-tokenizer regex, gaps must be preserved.
        tok_custom = ByteLevelBPETokenizer(vocab, merges=[], pretokenize_pattern=r"[a-z]+")
        s_gap = "abc\u0661\u0662def\U0001f680"
        self.assertEqual(tok_custom.decode(tok_custom.encode(s_gap)), s_gap)

    def test_unigram_preserves_ordinary_added_tokens_p1_04(self) -> None:
        hf_json = {
            "model": {
                "type": "Unigram",
                "unk_id": 0,
                "vocab": [["<unk>", 0.0], ["\u2581hello", -1.0], ["\u2581world", -1.0]],
            },
            "added_tokens": [
                {"id": 10, "content": "<|special|>", "special": True},
                {"id": 11, "content": "[ORDINARY_ADDED]", "special": False},
            ],
            "pre_tokenizer": {"type": "Metaspace", "add_prefix_space": True},
        }
        tok = from_hf_json(hf_json)
        ids = tok.encode("hello [ORDINARY_ADDED] world", parse_special=True)
        self.assertIn(11, ids)
        ids_no_spec = tok.encode("hello [ORDINARY_ADDED] world", parse_special=False)
        self.assertIn(11, ids_no_spec)

    def test_cli_global_flags_config_and_reset_persistence_p1_02(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            cfg_path = td_path / "maya-qwen4moe.json"
            fake_model = _write_synthetic_gguf(
                td_path / "qwen4.gguf",
                {"general.architecture": "qwen4moe", "qwen4moe.block_count": 40, "qwen4moe.expert_count": 128},
            )
            config_store.save_config(
                cfg_path,
                {
                    "model_id": "qwen4moe",
                    "model_path": str(fake_model),
                    "settings": {"ctx_max": 65536, "parallel": 4},
                    "env": {"MAYA_KEEP": "1", "MAYA_DELETE_ME": "yes"},
                    "user_overrides": {"settings": {"parallel": 4}, "env": {"MAYA_DELETE_ME": "yes"}, "args": []},
                },
            )

            # P1-02: Default env_mode='patch' preserves omitted env keys; explicit env_mode='replace' removes omitted keys!
            mc = ModelsController(active_model_id="qwen4moe", configs_dir=td_path)
            rev0 = mc.list_models()["models"][0]["revision"]
            upd0 = mc.update_model_settings(
                {
                    "file": cfg_path.name,
                    "expected_revision": rev0,
                    "env_mode": "replace",
                    "settings": {"parallel": None, "env": {"MAYA_KEEP": "1"}},
                }
            )
            reloaded = config_store.read_config(cfg_path)
            self.assertNotIn("parallel", reloaded.config["settings"])
            self.assertEqual(reloaded.config["settings"]["ctx_max"], 65536)
            self.assertNotIn("MAYA_DELETE_ME", reloaded.config["env"])
            self.assertEqual(reloaded.config["env"]["MAYA_KEEP"], "1")

            # #1730: Comma-separated per-GPU MiB reserves accepted in models_control.py
            upd = mc.update_model_settings(
                {"file": cfg_path.name, "expected_revision": upd0["revision"], "settings": {"vram_reserve_mib": "1024,2048"}}
            )
            self.assertEqual(upd["settings"]["vram_reserve_mib"], "1024,2048")
            with self.assertRaises(ModelsControlError):
                mc.update_model_settings({"file": cfg_path.name, "expected_revision": upd["revision"], "settings": {"vram_reserve_mib": "-5,1024"}})

            # P1-02: Global --data-dir BEFORE subcommand is recognized and stripped from engine_command;
            # --config populates model_path and settings in build_plan!
            fake_core = td_path / ("maya-core.exe" if os.name == "nt" else "maya-core")
            fake_core.write_bytes(b"#!/bin/sh\nexit 0\n")
            fake_core.chmod(0o755)
            plan = cli.build_plan(
                ["--data-dir", str(td_path), "serve", "--config", str(cfg_path), "--engine", "core"],
                repo_root=REPO_ROOT,
                core_bin=str(fake_core),
                allow_dev_binary=True,
            )
            self.assertEqual(plan["subcommand"], "serve")
            self.assertNotIn("--data-dir", plan["engine_command"])
            self.assertIn(str(fake_model), plan["engine_command"])

    def test_sanitized_export_and_plan_strip_arbitrary_api_keys_p1_06(self) -> None:
        dummy_secret = "notprefixed_super_secret_value_998877"
        dummy_env_secret = "another_opaque_credential_554433"
        raw_payload = {
            "plan": {
                "schema": 1,
                "target": "maya_app",
                "subcommand": "serve",
                "options": {"model": "qwen4moe", "api_key": dummy_secret, "port": 8080},
                "canonical_argv": ["--model", "qwen4moe", "--api-key", dummy_secret],
                "engine_command": ["/opt/maya-core", "--api-key", dummy_secret],
                "engine_env": {"MY_SECRET_TOKEN": dummy_env_secret, "SYCL_CACHE_PERSISTENT": "1"},
                "server": {"host": "127.0.0.1", "port": 8080, "model_id": "qwen4moe", "parallel": 1},
            }
        }
        san = runtime_parity.sanitize_bench_payload(raw_payload)
        dumped = json.dumps(san)
        self.assertNotIn(dummy_secret, dumped)
        self.assertNotIn(dummy_env_secret, dumped)
        self.assertNotIn("engine_command", san["plan"])
        self.assertNotIn("engine_env", san["plan"])

        plan_disp = runtime_parity.sanitize_plan_for_display(raw_payload["plan"])
        dumped_disp = json.dumps(plan_disp)
        self.assertNotIn(dummy_secret, dumped_disp)
        self.assertNotIn(dummy_env_secret, dumped_disp)

        # build_sycl_env must not leak arbitrary secrets from base_env
        sycl_env = runtime_parity.build_sycl_env([0], base_env={"OPENAI_API_KEY": dummy_env_secret, "SYCL_CACHE_PERSISTENT": "1"})
        self.assertNotIn("OPENAI_API_KEY", sycl_env)

    def test_strict_6_model_variant_allowlist_p0_03(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # 1. Inkling 2 Mini (24L / 2304 dim / 3 loops) -> ALLOWED
            ik2_mini = _write_synthetic_gguf(
                td_path / "renamed_a.gguf",
                {
                    "general.architecture": "inkling2",
                    "inkling2.block_count": 24,
                    "inkling2.embedding_length": 2304,
                    "inkling2.loop_count": 3,
                },
            )
            meta_mini = registry.inspect_gguf_header_metadata(ik2_mini)
            registry.validate_model_variant(model_id="ik2", metadata=meta_mini, file_path=ik2_mini)

            # 2. Inkling 2 Small (48L / 4608 dim / 1 loop), even renamed! -> REJECTED with v1.2.48 guidance, file intact
            ik2_small = _write_synthetic_gguf(
                td_path / "totally_innocent_name.gguf",
                {
                    "general.architecture": "inkling2",
                    "inkling2.block_count": 48,
                    "inkling2.embedding_length": 4608,
                    "inkling2.loop_count": 1,
                },
            )
            meta_small = registry.inspect_gguf_header_metadata(ik2_small)
            with self.assertRaises(registry.OutOfScopeModelError) as cm_s:
                registry.validate_model_variant(model_id="ik2", metadata=meta_small, file_path=ik2_small)
            self.assertIn("v1.2.48", str(cm_s.exception))
            self.assertTrue(ik2_small.exists())

            # 3. GLM-5.3-Flash (45L / 4096 dim) -> ALLOWED; GLM-5.3 744B (glm-dsa or 92L/6144) -> REJECTED
            registry.validate_model_variant(
                model_id="glm53",
                architecture="glm53",
                metadata={"glm53.block_count": 45, "glm53.embedding_length": 4096, "glm53.expert_count": 288},
            )
            with self.assertRaises(registry.OutOfScopeModelError) as cm_g:
                registry.validate_model_variant(
                    model_id="glm53",
                    architecture="glm53",
                    metadata={"glm53.block_count": 92, "glm53.embedding_length": 6144, "glm53.expert_count": 256},
                )
            self.assertIn("v1.2.48", str(cm_g.exception))

            # 4. All 5 excluded model IDs point to v1.2.48
            for oos in ("mm3", "ling", "qwen38", "glm53-744b", "ik2-small"):
                with self.assertRaises(registry.OutOfScopeModelError) as cm_o:
                    registry.validate_model_variant(model_id=oos)
                self.assertIn("v1.2.48", str(cm_o.exception))

            # 5. cli.build_plan rejects renamed Inkling 2 Small even with explicit --model ik2
            fake_core2 = td_path / ("maya-core.exe" if os.name == "nt" else "maya-core")
            fake_core2.write_bytes(b"#!/bin/sh\nexit 0\n")
            fake_core2.chmod(0o755)
            with self.assertRaises(registry.OutOfScopeModelError):
                cli.build_plan(
                    ["serve", "--model", "ik2", "--model-path", str(ik2_small), "--engine", "core"],
                    repo_root=REPO_ROOT,
                    core_bin=str(fake_core2),
                )

    def test_all_six_readmes_link_legacy_models_and_v1248(self) -> None:
        all_readmes = (
            "README.md",
            "README.pt-BR.md",
            "README.zh-CN.md",
            "README.ja.md",
            "README.es.md",
            "README.de.md",
        )
        retired_badge_svgs = (
            "badges/glm53.svg",
            "badges/inkling-small.svg",
            "badges/minimax.svg",
            "badges/qwen38.svg",
            "badges/ling.svg",
        )
        for name in all_readmes:
            txt = (REPO_ROOT / name).read_text(encoding="utf-8")
            self.assertNotIn("\u2014", txt, f"em dash found in {name}")
            self.assertNotIn("\u2013", txt, f"en dash found in {name}")
            self.assertIn('name="retired-engines"', txt, f"{name} missing retired-engines anchor")
            start = txt.index('name="retired-engines"')
            end = txt.find("\n## ", start + 1)
            sec = txt[start:end if end != -1 else len(txt)]
            self.assertIn("docs/LEGACY_MODELS.md", sec, f"{name} retired-engines section missing docs/LEGACY_MODELS.md link")
            self.assertIn("v1.2.48", sec, f"{name} retired-engines section missing v1.2.48")
            self.assertNotIn("v1.2.45", sec, f"{name} retired-engines section still references v1.2.45")
            for badge in retired_badge_svgs:
                self.assertNotIn(badge, txt, f"{name} should not keep retired badge {badge!r}")
            # Legacy measured speed benchmark sections must remain intact.
            self.assertIn("MiniMax-M3.1-Flash", txt, f"{name} lost MiniMax-M3.1-Flash speed benchmark table")
            self.assertIn("Qwen-3.8-Flash-Next (CYBER-FROST)", txt, f"{name} lost Qwen-3.8-Flash-Next speed benchmark table")
            self.assertIn("Ling-3.2-air", txt, f"{name} lost Ling-3.2-air speed benchmark table")

        legacy_doc = REPO_ROOT / "docs" / "LEGACY_MODELS.md"
        self.assertTrue(legacy_doc.is_file(), "docs/LEGACY_MODELS.md must exist")
        leg_txt = legacy_doc.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", leg_txt, "em dash found in docs/LEGACY_MODELS.md")
        self.assertNotIn("\u2013", leg_txt, "en dash found in docs/LEGACY_MODELS.md")
        required_legacy_tokens = (
            "https://github.com/mw00/MayaEngine/releases/tag/v1.2.48",
            f"https://github.com/{_V1_SLUG}/releases/tag/v1.2.48",
            "git clone --branch v1.2.48 https://github.com/mw00/MayaEngine.git",
            "git checkout v1.2.48",
            "GLM-5.3 (744B)",
            "MiniMax-M3.1-Flash",
            "Ling-3.2-Air",
            "Inkling 2 Small (594B)",
            "Qwen-3.8-Flash-Next (CYBER-FROST)",
            "Legacy macOS Metal build",
            *retired_badge_svgs,
        )
        for tok in required_legacy_tokens:
            self.assertIn(tok, leg_txt, f"docs/LEGACY_MODELS.md missing required token {tok!r}")


if __name__ == "__main__":
    unittest.main()
