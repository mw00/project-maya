# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/web-ui.md
"""Unit tests for v2.0.5 open-ended default max_tokens and negotiated PCIe telemetry.

Covers:
  1. Omitted max_tokens / max_completion_tokens / max_output_tokens on
     /v1/chat/completions, /v1/responses, and /v1/messages resolves to
     max_context - 8 - len(prompt_ids), runs past 256 tokens (600 tokens)
     to natural EOS, and reports live.requests[0]["max_tokens"] == 0.
     Explicit max_tokens=40 stops at 40 with finish_reason="length" / "max_tokens".
  2. Shared settings defaults.max_tokens applies when max_tokens is omitted
     and shared=True.
  3. Explicit create_server(..., default_max_tokens=128) honors 128.
  4. Idle NVIDIA nvidia-smi (gen.current=1, gen.max=3, width.current=16,
     width.max=16) reports pcie_gen=1, pcie_gen_max=3, pcie_width=16,
     gpu_pcie_gen_max=3 in /metrics (plus 10-column fallback).
  5. Idle Linux sysfs PCIe Gen 4 GPU behind a Gen 3 root port reports
     pcie_gen=1, pcie_gen_max=3, pcie_width=16, gpu_pcie_gen_max=3 in
     monitor_readings and /metrics (and skips 2.5 GT/s USB4/TB tunnel pairs).
"""

from __future__ import annotations

import http.client
import json
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app import paths as maya_paths, serve  # noqa: E402
from maya_app.serve import web_api  # noqa: E402


def _http_req(
    port: int,
    method: str,
    path: str,
    *,
    headers: Optional[Dict[str, str]] = None,
    body: Optional[bytes] = None,
) -> Tuple[int, Dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15.0)
    try:
        hdrs = dict(headers or {})
        hdrs.setdefault("Host", f"127.0.0.1:{port}")
        if body is not None and "Content-Type" not in hdrs:
            hdrs["Content-Type"] = "application/json"
        conn.request(method, path, body=body, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, raw
    finally:
        conn.close()


class _RecordingSlotHandle:
    def __init__(
        self,
        *,
        max_new: int,
        natural_tokens: int = 600,
        on_first_token: Optional[Any] = None,
    ) -> None:
        self.rid = 1
        self.slot_id = 0
        self.finished = threading.Event()
        self._stopped = False
        self._max_new = int(max_new)
        self._natural_tokens = int(natural_tokens)
        self._on_first_token = on_first_token

    def stop(self) -> None:
        self._stopped = True

    def iter_events(self, timeout: float = 30.0) -> Any:
        _ = timeout
        emit_n = min(self._max_new, self._natural_tokens)
        hit_eos = self._natural_tokens <= self._max_new
        for i in range(emit_n):
            if self._stopped:
                break
            # Cycle printable ASCII characters so LoopGuard never triggers on a single repeated char.
            tok_id = 65 + (i % 26)
            yield types.SimpleNamespace(kind="tok", token_id=tok_id)
            if i == 0 and self._on_first_token is not None:
                self._on_first_token()
        self.finished.set()
        yield types.SimpleNamespace(
            kind="done",
            done=serve.DoneStats(
                finish="stop" if hit_eos else "length",
                generated=emit_n,
                prompt_ms=1.0,
                decode_ms=5.0,
            ),
        )


class _RecordingEngine:
    def __init__(
        self,
        *,
        max_context: int = 4096,
        natural_tokens: int = 600,
        model_id: str = "qwen4moe",
    ) -> None:
        self._running = True
        self.closed = False
        self.info: Dict[str, Any] = {"arch": model_id}
        self.max_context = int(max_context)
        self.parallel = 1
        self.command = ["maya-core", "--serve"]
        self.env: Dict[str, str] = {}
        self.natural_tokens = int(natural_tokens)
        self.seen_requests: List[Any] = []
        self.on_first_token: Optional[Any] = None

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self) -> Any:
        self._running = True
        return serve.ReadyHandshake(
            max_context=self.max_context,
            can_stop=True,
            can_pause=False,
            parallel=1,
            raw="READY",
            info=self.info,
        )

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok" if self._running else "unloaded",
            "running": self._running,
            "max_context": self.max_context,
            "parallel": self.parallel,
            "active_slots": 0,
        }

    def generate(self, req: Any, *, slot_timeout: float = 30.0) -> _RecordingSlotHandle:
        _ = slot_timeout
        self.seen_requests.append({"max_new": int(req.max_new), "prompt_len": len(req.prompt_ids)})
        return _RecordingSlotHandle(
            max_new=int(req.max_new),
            natural_tokens=self.natural_tokens,
            on_first_token=self.on_first_token,
        )

    def close(self) -> None:
        self._running = False
        self.closed = True


def _make_server(
    td: str,
    eng: _RecordingEngine,
    *,
    default_max_tokens: Optional[int] = None,
) -> serve.MayaHTTPServer:
    paths = maya_paths.resolve_paths(data_dir=Path(td) / "v2-data")
    paths.ensure_dirs()
    return serve.create_server(
        eng,
        host="127.0.0.1",
        port=0,
        model_id="qwen4moe",
        default_max_tokens=default_max_tokens,
        enable_loop_guard=False,
        enable_web_ui=True,
        api_key=None,
        configs_dir=paths.managed_configs_dir,
        settings_file=paths.settings_file,
        models_dir=paths.models_dir,
        library_file=paths.library_file,
        data_dir=paths.data_dir,
        lazy_load=False,
        maya_version="2.0.3",
        require_control_session=False,
        production=False,
    )


class TestDefaultMaxTokens(unittest.TestCase):
    def test_omitted_max_tokens_fills_context_room_and_explicit_caps(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-v205-maxtok-") as td:
            eng = _RecordingEngine(max_context=4096, natural_tokens=600)
            srv = _make_server(td, eng)
            observed_live: List[Dict[str, Any]] = []

            def _capture_live() -> None:
                snap = srv.live_tracker.snapshot()
                observed_live.append(snap["live"])

            eng.on_first_token = _capture_live
            srv.start_background()
            try:
                bp = int(srv.bound_port)

                # 1) /v1/chat/completions with omitted max_tokens -> 600 tokens to natural EOS.
                st, _, raw = _http_req(
                    bp,
                    "POST",
                    "/v1/chat/completions",
                    body=json.dumps({
                        "model": "qwen4moe",
                        "messages": [{"role": "user", "content": "write a long reply"}],
                        "stream": False,
                    }).encode("utf-8"),
                )
                self.assertEqual(st, 200, raw)
                doc = json.loads(raw.decode("utf-8"))
                self.assertEqual(doc["choices"][0]["finish_reason"], "stop")
                self.assertEqual(doc["usage"]["completion_tokens"], 600)
                req0 = eng.seen_requests[-1]
                self.assertEqual(req0["max_new"], 4096 - 8 - req0["prompt_len"])
                self.assertTrue(observed_live)
                self.assertEqual(observed_live[-1]["requests"][0]["max_tokens"], 0)

                # 2) /v1/chat/completions with explicit max_tokens=40 -> stops at 40 ("length").
                st, _, raw = _http_req(
                    bp,
                    "POST",
                    "/v1/chat/completions",
                    body=json.dumps({
                        "model": "qwen4moe",
                        "messages": [{"role": "user", "content": "short"}],
                        "max_tokens": 40,
                        "stream": False,
                    }).encode("utf-8"),
                )
                self.assertEqual(st, 200, raw)
                doc = json.loads(raw.decode("utf-8"))
                self.assertEqual(doc["choices"][0]["finish_reason"], "length")
                self.assertEqual(doc["usage"]["completion_tokens"], 40)
                self.assertEqual(eng.seen_requests[-1]["max_new"], 40)
                self.assertEqual(observed_live[-1]["requests"][0]["max_tokens"], 40)

                # 3) /v1/responses with omitted max_output_tokens -> 600 tokens, tracker max_tokens=0.
                st, _, raw = _http_req(
                    bp,
                    "POST",
                    "/v1/responses",
                    body=json.dumps({
                        "model": "qwen4moe",
                        "input": "hello responses",
                        "stream": False,
                    }).encode("utf-8"),
                )
                self.assertEqual(st, 200, raw)
                rdoc = json.loads(raw.decode("utf-8"))
                self.assertEqual(rdoc["usage"]["output_tokens"], 600)
                req_r = eng.seen_requests[-1]
                self.assertEqual(req_r["max_new"], 4096 - 8 - req_r["prompt_len"])
                self.assertEqual(observed_live[-1]["requests"][0]["max_tokens"], 0)

                # 4) /v1/responses with explicit max_output_tokens=40 -> stops at 40.
                st, _, raw = _http_req(
                    bp,
                    "POST",
                    "/v1/responses",
                    body=json.dumps({
                        "model": "qwen4moe",
                        "input": "hello responses",
                        "max_output_tokens": 40,
                        "stream": False,
                    }).encode("utf-8"),
                )
                self.assertEqual(st, 200, raw)
                rdoc = json.loads(raw.decode("utf-8"))
                self.assertEqual(rdoc["usage"]["output_tokens"], 40)
                self.assertEqual(eng.seen_requests[-1]["max_new"], 40)
                self.assertEqual(observed_live[-1]["requests"][0]["max_tokens"], 40)

                # 5) /v1/messages with omitted max_tokens -> 600 tokens, stop_reason="end_turn", tracker max_tokens=0.
                st, _, raw = _http_req(
                    bp,
                    "POST",
                    "/v1/messages",
                    body=json.dumps({
                        "model": "qwen4moe",
                        "messages": [{"role": "user", "content": "hello anthropic"}],
                        "stream": False,
                    }).encode("utf-8"),
                )
                self.assertEqual(st, 200, raw)
                adoc = json.loads(raw.decode("utf-8"))
                self.assertEqual(adoc["stop_reason"], "end_turn")
                self.assertEqual(adoc["usage"]["output_tokens"], 600)
                req_a = eng.seen_requests[-1]
                self.assertEqual(req_a["max_new"], 4096 - 8 - req_a["prompt_len"])
                self.assertEqual(observed_live[-1]["requests"][0]["max_tokens"], 0)

                # 6) /v1/messages with explicit max_tokens=40 -> stops at 40, stop_reason="max_tokens".
                st, _, raw = _http_req(
                    bp,
                    "POST",
                    "/v1/messages",
                    body=json.dumps({
                        "model": "qwen4moe",
                        "messages": [{"role": "user", "content": "hello anthropic"}],
                        "max_tokens": 40,
                        "stream": False,
                    }).encode("utf-8"),
                )
                self.assertEqual(st, 200, raw)
                adoc = json.loads(raw.decode("utf-8"))
                self.assertEqual(adoc["stop_reason"], "max_tokens")
                self.assertEqual(adoc["usage"]["output_tokens"], 40)
                self.assertEqual(eng.seen_requests[-1]["max_new"], 40)
                self.assertEqual(observed_live[-1]["requests"][0]["max_tokens"], 40)
            finally:
                srv.stop()

    def test_shared_settings_max_tokens_applies_when_omitted(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-v205-shared-") as td:
            eng = _RecordingEngine(max_context=4096, natural_tokens=600)
            srv = _make_server(td, eng)
            srv.models_controller.set_shared_settings({"defaults": {"max_tokens": 310}})
            srv.start_background()
            try:
                bp = int(srv.bound_port)
                st, _, raw = _http_req(
                    bp,
                    "POST",
                    "/v1/chat/completions",
                    body=json.dumps({
                        "model": "qwen4moe",
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": False,
                    }).encode("utf-8"),
                )
                self.assertEqual(st, 200, raw)
                doc = json.loads(raw.decode("utf-8"))
                self.assertEqual(doc["choices"][0]["finish_reason"], "length")
                self.assertEqual(doc["usage"]["completion_tokens"], 310)
                self.assertEqual(eng.seen_requests[-1]["max_new"], 310)
            finally:
                srv.stop()

    def test_explicit_create_server_default_max_tokens_still_honored(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-v205-cfgdef-") as td:
            eng = _RecordingEngine(max_context=4096, natural_tokens=600)
            srv = _make_server(td, eng, default_max_tokens=128)
            srv.start_background()
            try:
                bp = int(srv.bound_port)
                st, _, raw = _http_req(
                    bp,
                    "POST",
                    "/v1/chat/completions",
                    body=json.dumps({
                        "model": "qwen4moe",
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": False,
                    }).encode("utf-8"),
                )
                self.assertEqual(st, 200, raw)
                doc = json.loads(raw.decode("utf-8"))
                self.assertEqual(doc["choices"][0]["finish_reason"], "length")
                self.assertEqual(doc["usage"]["completion_tokens"], 128)
                self.assertEqual(eng.seen_requests[-1]["max_new"], 128)
            finally:
                srv.stop()


class TestNegotiatedPCIeTelemetry(unittest.TestCase):
    def setUp(self) -> None:
        web_api._last_cards = (0.0, [])

    def tearDown(self) -> None:
        web_api._last_cards = (0.0, [])

    def test_idle_nvidia_smi_reports_negotiated_pcie_gen_max_and_width(self) -> None:
        fake_stdout = "0, NVIDIA GeForce RTX 3090, 1024, 24576, 0, 38, 25.0, 350.0, 1, 3, 16, 16\n"
        fake_proc = subprocess.CompletedProcess(args=["nvidia-smi"], returncode=0, stdout=fake_stdout, stderr="")
        with (
            mock.patch.object(web_api.shutil, "which", return_value="/usr/bin/nvidia-smi"),
            mock.patch.object(web_api.subprocess, "run", return_value=fake_proc) as run_mock,
            mock.patch.object(web_api, "_drm_cards", return_value=[]),
        ):
            with tempfile.TemporaryDirectory(prefix="maya-v205-nvpcie-") as td:
                eng = _RecordingEngine(max_context=4096)
                srv = _make_server(td, eng)
                srv.start_background()
                try:
                    bp = int(srv.bound_port)
                    st, _, raw = _http_req(bp, "GET", "/metrics")
                    self.assertEqual(st, 200, raw)
                    mdoc = json.loads(raw.decode("utf-8"))
                    hw = mdoc["hardware"]
                    self.assertEqual(hw["gpu_pcie_gen"], 1.0)
                    self.assertEqual(hw["gpu_pcie_gen_max"], 3.0)
                    self.assertEqual(hw["gpu_pcie_width"], 16.0)
                    self.assertEqual(hw["gpus"][0]["pcie_gen"], 1.0)
                    self.assertEqual(hw["gpus"][0]["pcie_gen_max"], 3.0)
                    self.assertEqual(hw["gpus"][0]["pcie_width"], 16.0)
                    called_cmd = run_mock.call_args[0][0]
                    self.assertIn("pcie.link.gen.max", called_cmd[1])
                    self.assertIn("pcie.link.width.max", called_cmd[1])
                finally:
                    srv.stop()

    def test_nvidia_smi_10_column_fallback(self) -> None:
        fake_stdout_10 = "0, NVIDIA Tesla P40, 512, 24576, 5, 42, 50.0, 250.0, 3, 16\n"
        fake_proc_10 = subprocess.CompletedProcess(args=["nvidia-smi"], returncode=0, stdout=fake_stdout_10, stderr="")
        calls = {"n": 0}

        def _side_effect(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
            _ = (args, kwargs)
            calls["n"] += 1
            if calls["n"] == 1:
                raise subprocess.CalledProcessError(returncode=2, cmd=["nvidia-smi"])
            return fake_proc_10

        with (
            mock.patch.object(web_api.shutil, "which", return_value="/usr/bin/nvidia-smi"),
            mock.patch.object(web_api.subprocess, "run", side_effect=_side_effect),
            mock.patch.object(web_api, "_drm_cards", return_value=[]),
        ):
            cards = web_api._gpu_readings()
            self.assertEqual(len(cards), 1)
            self.assertEqual(cards[0]["pcie_gen"], 3.0)
            self.assertEqual(cards[0]["pcie_width"], 16.0)
            self.assertNotIn("pcie_gen_max", cards[0])

    def test_idle_linux_sysfs_gen4_gpu_behind_gen3_root_port(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-v205-sysfs-") as td:
            root = Path(td)
            pci_bus = root / "sys" / "devices" / "pci0000:00"
            root_port = pci_bus / "0000:00:01.1"
            gpu_dev = root_port / "0000:01:00.0"
            gpu_dev.mkdir(parents=True)

            # Root port: PCI-to-PCI bridge, max Gen 3 x16.
            (root_port / "class").write_text("0x060400\n")
            (root_port / "max_link_speed").write_text("8.0 GT/s PCIe\n")
            (root_port / "max_link_width").write_text("16\n")

            # GPU endpoint: idle at Gen 1 (2.5 GT/s), max Gen 4 (16.0 GT/s) x16.
            (gpu_dev / "vendor").write_text("0x1002\n")
            (gpu_dev / "product_name").write_text("AMD Radeon RX 7900 XTX\n")
            (gpu_dev / "current_link_speed").write_text("2.5 GT/s PCIe\n")
            (gpu_dev / "current_link_width").write_text("16\n")
            (gpu_dev / "max_link_speed").write_text("16.0 GT/s PCIe\n")
            (gpu_dev / "max_link_width").write_text("16\n")

            drm_root = root / "sys" / "class" / "drm"
            card0 = drm_root / "card0"
            card0.mkdir(parents=True)
            (card0 / "device").symlink_to(gpu_dev)

            with (
                mock.patch.object(web_api, "_rocm_cards", return_value={}),
                mock.patch.object(web_api, "_kfd_gpu_nodes", return_value=[]),
            ):
                cards = web_api._drm_cards(drm_root)

            self.assertEqual(len(cards), 1)
            self.assertEqual(cards[0]["pcie_gen"], 1)
            self.assertEqual(cards[0]["pcie_gen_max"], 3)
            self.assertEqual(cards[0]["pcie_width"], 16)

            # Verify monitor_readings and /metrics propagate gpu_pcie_gen_max and pcie_gen_max.
            mon = web_api.monitor_readings({"gpus": cards}, "qwen4moe")
            hw = mon["hardware"]
            self.assertEqual(hw["gpu_pcie_gen"], 1)
            self.assertEqual(hw["gpu_pcie_gen_max"], 3)
            self.assertEqual(hw["gpu_pcie_width"], 16)
            self.assertEqual(hw["gpus"][0]["pcie_gen"], 1)
            self.assertEqual(hw["gpus"][0]["pcie_gen_max"], 3)
            self.assertEqual(hw["gpus"][0]["pcie_width"], 16)

            web_api._last_cards = (0.0, [])
            with (
                mock.patch.object(web_api.shutil, "which", return_value=None),
                mock.patch.object(web_api, "_drm_cards", return_value=cards),
            ):
                eng = _RecordingEngine(max_context=4096)
                srv = _make_server(td, eng)
                srv.start_background()
                try:
                    bp = int(srv.bound_port)
                    st, _, raw = _http_req(bp, "GET", "/metrics")
                    self.assertEqual(st, 200, raw)
                    mdoc = json.loads(raw.decode("utf-8"))
                    mhw = mdoc["hardware"]
                    self.assertEqual(mhw["gpu_pcie_gen"], 1)
                    self.assertEqual(mhw["gpu_pcie_gen_max"], 3)
                    self.assertEqual(mhw["gpu_pcie_width"], 16)
                    self.assertEqual(mhw["gpus"][0]["pcie_gen_max"], 3)
                finally:
                    srv.stop()

    def test_sysfs_skips_usb4_thunderbolt_2p5_tunnel_pair(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-v205-tb-") as td:
            root = Path(td)
            pci_bus = root / "sys" / "devices" / "pci0000:00"
            root_port = pci_bus / "0000:00:01.1"
            tb_up = root_port / "0000:01:00.0"
            tb_down = tb_up / "0000:02:00.0"
            gpu_dev = tb_down / "0000:03:00.0"
            gpu_dev.mkdir(parents=True)

            (root_port / "class").write_text("0x060400\n")
            (root_port / "max_link_speed").write_text("8.0 GT/s PCIe\n")
            (root_port / "max_link_width").write_text("4\n")

            for tb_node in (tb_up, tb_down):
                (tb_node / "class").write_text("0x060400\n")
                (tb_node / "max_link_speed").write_text("2.5 GT/s PCIe\n")
                (tb_node / "max_link_width").write_text("1\n")

            (gpu_dev / "vendor").write_text("0x1002\n")
            (gpu_dev / "current_link_speed").write_text("2.5 GT/s PCIe\n")
            (gpu_dev / "current_link_width").write_text("4\n")
            (gpu_dev / "max_link_speed").write_text("16.0 GT/s PCIe\n")
            (gpu_dev / "max_link_width").write_text("16\n")

            drm_root = root / "sys" / "class" / "drm"
            card0 = drm_root / "card0"
            card0.mkdir(parents=True)
            (card0 / "device").symlink_to(gpu_dev)

            with (
                mock.patch.object(web_api, "_rocm_cards", return_value={}),
                mock.patch.object(web_api, "_kfd_gpu_nodes", return_value=[]),
            ):
                cards = web_api._drm_cards(drm_root)

            self.assertEqual(len(cards), 1)
            self.assertEqual(cards[0]["pcie_gen"], 1)
            self.assertEqual(cards[0]["pcie_gen_max"], 3)
            self.assertEqual(cards[0]["pcie_width"], 4)


if __name__ == "__main__":
    unittest.main()
