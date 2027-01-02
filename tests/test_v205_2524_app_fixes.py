# SPDX-License-Identifier: MIT
"""Regression tests for GitHub issue #2524 Items 2, 3a, and 3b (maya_app Python layer).

Covers:
  - Item 2: Split-GGUF tokenizer loading with --tokenizer <dir|file>, explicit error
    diagnostics, sibling shard fallback, and --tokenizer threading across setup/launch/serve.
  - Item 3a: maya launch --model / --model-dir reusing saved config/models/ds4.json for
    imported custom-quant split GGUFs (e.g. UD-Q2_K_XL) without forcing the setup wizard.
  - Item 3b: --host 0.0.0.0 reverse-proxy Host headers (no :port and external :8443)
    succeeding across GET/POST/OPTIONS while preserving loopback DNS-rebinding protection,
    malformed Host rejection, and cross-origin Origin CSRF enforcement.
"""
from __future__ import annotations

import json
import socket
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from unittest import mock

from maya_app import cli, config_store, launch, paths as maya_paths, serve, tok, tui_setup


def _write_gguf(path: Path, kv: Mapping[str, Any]) -> Path:
    """Write a minimal valid GGUF v3 file with the given KV metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(tok.write_gguf_metadata(dict(kv)))
    return path


def _write_minimal_hf_tokenizer(directory: Path) -> Path:
    """Write a minimal valid HuggingFace ByteLevel BPE tokenizer.json into ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    vocab: Dict[str, int] = {"<|begin|>": 0, "<|end|>": 1}
    for idx, ch in enumerate("abcdefghijklmnopqrstuvwxyz ", start=2):
        vocab[ch] = idx
    doc = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": 0, "content": "<|begin|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 1, "content": "<|end|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "vocab": vocab,
            "merges": [],
        },
    }
    tok_file = directory / "tokenizer.json"
    tok_file.write_text(json.dumps(doc), encoding="utf-8")
    return tok_file


def _raw_http_request(
    port: int,
    method: str,
    path: str,
    *,
    headers: Optional[Mapping[str, str]] = None,
    raw_extra_headers: Sequence[Tuple[str, str]] = (),
    body: Optional[bytes] = None,
    host_header: Optional[str] = None,
) -> Tuple[int, Dict[str, str], bytes]:
    """Send a raw HTTP/1.1 request so arbitrary Host headers (including malformed/duplicate) are sent verbatim."""
    hdrs: List[Tuple[str, str]] = []
    if host_header is not None:
        hdrs.append(("Host", host_header))
    else:
        hdrs.append(("Host", f"127.0.0.1:{port}"))
    if headers:
        for k, v in headers.items():
            hdrs.append((k, v))
    for k, v in raw_extra_headers:
        hdrs.append((k, v))
    payload = body if body is not None else b""
    if body is not None:
        if not any(k.lower() == "content-type" for k, _ in hdrs):
            hdrs.append(("Content-Type", "application/json"))
        hdrs.append(("Content-Length", str(len(payload))))
    hdrs.append(("Connection", "close"))

    lines = [f"{method} {path} HTTP/1.1"] + [f"{k}: {v}" for k, v in hdrs]
    raw_req = ("\r\n".join(lines) + "\r\n\r\n").encode("utf-8") + payload

    with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
        sock.sendall(raw_req)
        chunks: List[bytes] = []
        while True:
            part = sock.recv(65536)
            if not part:
                break
            chunks.append(part)
    resp = b"".join(chunks)
    head_b, _, body_b = resp.partition(b"\r\n\r\n")
    head_lines = head_b.decode("latin-1").split("\r\n")
    status = int(head_lines[0].split(" ", 2)[1])
    resp_hdrs: Dict[str, str] = {}
    for line in head_lines[1:]:
        if ":" in line:
            hk, hv = line.split(":", 1)
            resp_hdrs[hk.strip().lower()] = hv.strip()
    return status, resp_hdrs, body_b


class _FakeSlot:
    """In-memory single-token slot handle for reverse-proxy HTTP regression tests."""

    def __init__(self) -> None:
        self.rid, self.slot_id, self._stopped = 1, 0, False
        self.finished = threading.Event()

    def stop(self) -> None:
        self._stopped = True

    def iter_events(self, timeout: float = 30.0) -> Any:
        yield SimpleNamespace(kind="tok", token_id=65)
        self.finished.set()
        done_stats = serve.DoneStats(finish="stop", generated=1, prompt_ms=1.0, decode_ms=1.0)
        yield SimpleNamespace(kind="done", done=done_stats)


class _FakeEngine:
    """Compact in-memory engine double for HTTP server tests (CPU-only, no subprocess)."""

    def __init__(self, model_id: str = "ds4") -> None:
        self._running, self.closed = True, False
        self.info, self.env = {"arch": model_id}, {}
        self.max_context, self.parallel = 4096, 1
        self.command = ["maya-core", "--serve"]

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self) -> Any:
        self._running = True
        return serve.ReadyHandshake(max_context=4096, can_stop=True, can_pause=False, parallel=1, raw="READY", info={})

    def health(self) -> Dict[str, Any]:
        st = "ok" if self._running else "unloaded"
        return {"status": st, "running": self._running, "max_context": 4096, "parallel": 1, "active_slots": 0}

    def generate(self, req: Any, *, slot_timeout: float = 30.0) -> _FakeSlot:
        return _FakeSlot()

    def close(self) -> None:
        self._running, self.closed = False, True


def _make_test_server(
    paths: maya_paths.MayaPaths,
    *,
    bind_host: str,
    instance_token: Optional[str] = None,
) -> Any:
    return serve.create_server(
        _FakeEngine("ds4"),
        host=bind_host, port=0, model_id="ds4",
        enable_web_ui=True, api_key=None, lazy_load=False, production=False,
        require_control_session=True, instance_token=instance_token,
        release_key="rel-203", maya_version="2.0.3",
        configs_dir=paths.managed_configs_dir, settings_file=paths.settings_file,
        models_dir=paths.models_dir, library_file=paths.library_file, data_dir=paths.data_dir,
    )


# ---------------------------------------------------------------------------
# Item 2: Split-GGUF --tokenizer directory/file & sibling shard fallback
# ---------------------------------------------------------------------------

class TestItem2SplitGgufTokenizer(unittest.TestCase):
    """Issue #2524 Item 2: split-GGUF tokenizer loading and --tokenizer CLI threading."""

    def test_load_tokenizer_accepts_directory_file_and_sibling_shard_fallback(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-2524-tok-") as td:
            root = Path(td)
            gguf_dir = root / "ds4-split"
            ext_tok_dir = root / "external-tokenizer"
            tok_json = _write_minimal_hf_tokenizer(ext_tok_dir)

            # Split GGUF shards where NEITHER shard embeds tokenizer.ggml.tokens (Unsloth split case).
            shard1_no_tok = _write_gguf(
                gguf_dir / "DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-00001-of-00002.gguf",
                {"general.architecture": "deepseek2", "general.name": "DeepSeek-V4.1-Flash-1214"},
            )
            shard2_no_tok = _write_gguf(
                gguf_dir / "DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-00002-of-00002.gguf",
                {"general.architecture": "deepseek2", "general.name": "DeepSeek-V4.1-Flash-1214"},
            )

            # 1) External --tokenizer <dir> succeeds without copying tokenizer.json into gguf_dir.
            ad_dir = cli._load_tokenizer_for_model(shard1_no_tok, tokenizer_path=ext_tok_dir)
            self.assertGreater(ad_dir._tok.vocab_size, 0)
            self.assertTrue(len(ad_dir.encode("hello")) > 0)
            self.assertFalse((gguf_dir / "tokenizer.json").exists())

            # 2) External --tokenizer <dir/tokenizer.json> succeeds.
            ad_file = cli._load_tokenizer_for_model(shard2_no_tok, tokenizer_path=tok_json)
            self.assertGreater(ad_file._tok.vocab_size, 0)

            # 3) Missing explicit --tokenizer gives a clear diagnostic when model has no embedded tokens.
            missing_tok = root / "does-not-exist-tok"
            with self.assertRaises(RuntimeError) as ctx:
                cli._load_tokenizer_for_model(shard1_no_tok, tokenizer_path=missing_tok)
            self.assertIn("--tokenizer", str(ctx.exception))
            self.assertIn("does-not-exist-tok", str(ctx.exception))

            # 4) Sibling shard fallback: shard 2 lacks tokens, shard 1 in same folder HAS tokens.
            sib_dir = root / "ds4-sib"
            _write_gguf(
                sib_dir / "DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-00001-of-00002.gguf",
                {
                    "general.architecture": "deepseek2",
                    "tokenizer.ggml.model": "gpt2",
                    "tokenizer.ggml.tokens": ["<|begin|>", "<|end|>", "hello", "world"],
                },
            )
            sib_shard2 = _write_gguf(
                sib_dir / "DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-00002-of-00002.gguf",
                {"general.architecture": "deepseek2"},
            )
            ad_sib = cli._load_tokenizer_for_model(sib_shard2)
            self.assertEqual(ad_sib._tok.vocab_size, 4)

    def test_tokenizer_flag_accepted_on_setup_and_launch_and_saved_in_config(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-2524-cli-") as td:
            root = Path(td)
            paths = maya_paths.resolve_paths(data_dir=root / "data")
            paths.ensure_dirs()
            ext_tok_dir = root / "ext-tok"
            _write_minimal_hf_tokenizer(ext_tok_dir)

            # 1) setup --dry-run accepts --tokenizer <dir>
            import io
            from contextlib import redirect_stdout

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["setup", "--dry-run", "--tokenizer", str(ext_tok_dir)], paths=paths)
            self.assertEqual(rc, 0)
            dry = json.loads(buf.getvalue())
            self.assertEqual(dry["tokenizer"], str(ext_tok_dir.resolve()))

            # 2) launch accepts --tokenizer <dir> and forwards tokenizer_path to run_launch
            with mock.patch.object(
                launch, "run_launch", return_value=launch.LaunchOutcome(ok=True, action="ready", url="http://127.0.0.1:8080")
            ) as run_mock:
                rc_l = launch.main(
                    ["launch", "--headless", "--dry-run", "--tokenizer", str(ext_tok_dir)],
                    paths=paths,
                )
            self.assertEqual(rc_l, 0)
            self.assertEqual(run_mock.call_args.kwargs["tokenizer_path"], str(ext_tok_dir.resolve()))

            # 3) Managed config with settings.tokenizer passes strict_scope=True and merges into opts
            gguf_path = _write_gguf(
                root / "ds4-split" / "DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-00001-of-00002.gguf",
                {"general.architecture": "deepseek2", "general.name": "DeepSeek-V4.1-Flash-1214"},
            )
            cfg_path = paths.managed_configs_dir / "ds4.json"
            cfg_path.write_text(
                json.dumps({
                    "schema": 1,
                    "model_id": "ds4",
                    "model_path": str(gguf_path),
                    "quant": "UD-Q2_K_XL",
                    "backend": "cpu",
                    "settings": {"ctx_max": 32768, "tokenizer": str(ext_tok_dir.resolve())},
                }),
                encoding="utf-8",
            )
            loaded_cfg = config_store.read_config(cfg_path, strict_scope=True).config
            self.assertEqual(loaded_cfg["settings"]["tokenizer"], str(ext_tok_dir.resolve()))
            opts: Dict[str, Any] = {}
            cli._merge_saved_config_into_opts(opts, loaded_cfg)
            self.assertEqual(opts["tokenizer"], str(ext_tok_dir.resolve()))
            # Engine command MUST NOT pass --tokenizer to native maya-core
            cmd = cli.build_engine_command(Path("maya-core"), opts)
            self.assertNotIn("--tokenizer", cmd)


# ---------------------------------------------------------------------------
# Item 3a: launch --model / --model-dir reuses saved ds4.json without wizard
# ---------------------------------------------------------------------------

class TestItem3aLaunchSavedProfileReuse(unittest.TestCase):
    """Issue #2524 Item 3a: custom-quant split-GGUF saved profile reuse without setup wizard."""

    def _setup_ds4_and_qwen_profiles(self, root: Path) -> Tuple[maya_paths.MayaPaths, Path, Path, Path]:
        paths = maya_paths.resolve_paths(data_dir=root / "v2-data")
        paths.ensure_dirs()
        paths.active_release_file.write_text(json.dumps({"version": "2.0.3"}), encoding="utf-8")

        # Create imported Unsloth split-GGUF ds4 with custom quant UD-Q2_K_XL and file_type=22 (IQ1_S)
        # to verify detect_quant returning catalog "Maya-XS" never falsely rejects custom "UD-Q2_K_XL".
        ds4_dir = root / "models" / "DeepSeek-V4.1-Flash-UD-Q2_K_XL"
        shard1 = _write_gguf(
            ds4_dir / "DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-00001-of-00002.gguf",
            {
                "general.architecture": "deepseek2",
                "general.name": "DeepSeek-V4.1-Flash-1214",
                "general.file_type": 22,
            },
        )
        shard2 = _write_gguf(
            ds4_dir / "DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-00002-of-00002.gguf",
            {
                "general.architecture": "deepseek2",
                "general.name": "DeepSeek-V4.1-Flash-1214",
                "general.file_type": 22,
            },
        )
        ds4_cfg = paths.managed_configs_dir / "ds4.json"
        ds4_cfg.write_text(
            json.dumps({
                "schema": 1,
                "model_id": "ds4",
                "model_path": str(shard1),
                "import_root": str(ds4_dir),
                "shards": [str(shard1), str(shard2)],
                "quant": "UD-Q2_K_XL",
                "backend": "cuda",
                "gpus": [0],
                "settings": {"ctx_max": 32768},
            }),
            encoding="utf-8",
        )
        ds4_cfg.chmod(0o600)

        # Also create another saved model (qwen4moe) and point selected_model.json to qwen4moe
        # to verify --model-dir <ds4_dir> still locates and reuses ds4.json!
        qwen_dir = root / "models" / "Qwen4-35B-A3B-Q8_0"
        qwen_gguf = _write_gguf(
            qwen_dir / "Qwen4-35B-A3B-Q8_0.gguf",
            {"general.architecture": "qwen3moe", "general.name": "Qwen4-35B-A3B"},
        )
        qwen_cfg = paths.managed_configs_dir / "qwen4moe.json"
        qwen_cfg.write_text(
            json.dumps({
                "schema": 1,
                "model_id": "qwen4moe",
                "model_path": str(qwen_gguf),
                "import_root": str(qwen_dir),
                "quant": "Q8_0",
                "backend": "cuda",
                "gpus": [0],
                "settings": {"ctx_max": 32768},
            }),
            encoding="utf-8",
        )
        qwen_cfg.chmod(0o600)
        (paths.config_dir / "selected_model.json").write_text(
            json.dumps({
                "schema": 1,
                "model_id": "qwen4moe",
                "config_file": "qwen4moe.json",
                "quant_id": "Q8_0",
            }),
            encoding="utf-8",
        )
        return paths, ds4_dir, shard1, shard2

    def test_load_saved_model_selection_reuses_custom_quant_ds4_by_id_or_dir(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-2524-3a-") as td:
            paths, ds4_dir, shard1, shard2 = self._setup_ds4_and_qwen_profiles(Path(td))

            # 1) --model ds4 reuses ds4.json with status "ok"
            cfg_m, doc_m, st_m = launch._load_saved_model_selection(paths, requested_model_id="ds4")
            self.assertEqual(st_m, "ok")
            self.assertEqual(cfg_m, "ds4.json")
            self.assertEqual(Path(doc_m["model_path"]).resolve(), shard1.resolve())

            # 2) --model-dir <ds4_dir> (even when selected_model.json points to qwen4moe!) reuses ds4.json!
            cfg_d, doc_d, st_d = launch._load_saved_model_selection(paths, requested_model_dir=ds4_dir)
            self.assertEqual(st_d, "ok")
            self.assertEqual(cfg_d, "ds4.json")
            self.assertEqual(doc_d["model_id"], "ds4")

            # 3) --model-dir <shard2_file> also resolves the saved ds4.json split-GGUF profile!
            cfg_s2, doc_s2, st_s2 = launch._load_saved_model_selection(paths, requested_model_dir=shard2)
            self.assertEqual(st_s2, "ok")
            self.assertEqual(cfg_s2, "ds4.json")

            # 4) When selected_model.json itself points to ds4.json with custom quant UD-Q2_K_XL,
            #    bare launch (no flags) also returns status "ok"!
            (paths.config_dir / "selected_model.json").write_text(
                json.dumps({
                    "schema": 1,
                    "model_id": "ds4",
                    "config_file": "ds4.json",
                    "quant_id": "UD-Q2_K_XL",
                }),
                encoding="utf-8",
            )
            cfg_bare, doc_bare, st_bare = launch._load_saved_model_selection(paths)
            self.assertEqual(st_bare, "ok")
            self.assertEqual(cfg_bare, "ds4.json")

    def test_interactive_launch_skips_setup_wizard_for_saved_model_and_model_dir(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-2524-tui-") as td:
            paths, ds4_dir, shard1, _shard2 = self._setup_ds4_and_qwen_profiles(Path(td))

            with (
                mock.patch.object(tui_setup, "interactive", return_value=True),
                mock.patch.object(tui_setup, "run_setup", return_value=0) as tui_mock,
            ):
                # 1) maya launch --model ds4 -> configured=True (skips wizard)
                self.assertEqual(launch.main(["launch", "--model", "ds4"], paths=paths), 0)
                self.assertTrue(tui_mock.call_args.kwargs["configured"])

                # 2) maya launch --model-dir <ds4_dir> -> configured=True and forwards model_dir
                tui_mock.reset_mock()
                self.assertEqual(launch.main(["launch", "--model-dir", str(ds4_dir)], paths=paths), 0)
                self.assertTrue(tui_mock.call_args.kwargs["configured"])
                self.assertEqual(
                    Path(tui_mock.call_args.kwargs["launch_options"]["model_dir"]).resolve(),
                    ds4_dir.resolve(),
                )

                # 3) maya launch --model <path-to-ds4-gguf> -> resolves as model_dir and skips wizard
                tui_mock.reset_mock()
                self.assertEqual(launch.main(["launch", "--model", str(shard1)], paths=paths), 0)
                self.assertTrue(tui_mock.call_args.kwargs["configured"])

                # 4) Unimported new folder STILL opens setup wizard (configured=False)
                new_dir = Path(td) / "brand-new-model"
                new_dir.mkdir()
                tui_mock.reset_mock()
                self.assertEqual(launch.main(["launch", "--model-dir", str(new_dir)], paths=paths), 0)
                self.assertFalse(tui_mock.call_args.kwargs["configured"])

    def test_run_launch_reuses_saved_ds4_without_invoking_wizard(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-2524-run-") as td:
            root = Path(td)
            paths, ds4_dir, _shard1, _shard2 = self._setup_ds4_and_qwen_profiles(root)
            fake_bin = root / "maya-core"
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            verified = launch.VerifiedInstallation(
                version="2.0.3",
                release_dir=root,
                core_binary=fake_bin,
                packs=("cuda",),
                modules=("ds4", "qwen4moe"),
                active_modules_dir=None,
                release_key="rel-203",
            )
            started: Dict[str, Any] = {}

            def _fake_starter(ver: Any, p: Any, h: str, port: int, tok_val: str, **kw: Any) -> Tuple[int, str]:
                started["port"] = port
                return 12345, f"http://127.0.0.1:{port}"

            with (
                mock.patch.object(launch, "verify_active_installation", return_value=verified),
                mock.patch.object(launch, "_inspect_active_release_error", return_value=None),
                mock.patch.object(launch, "run_wizard", side_effect=AssertionError("wizard must NOT be called")),
            ):
                outcome = launch.run_launch(
                    paths=paths,
                    model_dir=ds4_dir,
                    open_browser=False,
                    headless=True,
                    production=False,
                    probe_binary=False,
                    server_starter=_fake_starter,
                )
            self.assertTrue(outcome.ok, outcome.error)
            self.assertEqual(outcome.action, "launched")
            self.assertIn("port", started)


# ---------------------------------------------------------------------------
# Item 3b: --host 0.0.0.0 reverse-proxy Host header validation
# ---------------------------------------------------------------------------

class TestItem3bReverseProxyHostValidation(unittest.TestCase):
    """Issue #2524 Item 3b: reverse-proxy Host support on 0.0.0.0 without weakening loopback security."""

    def test_wildcard_0000_accepts_reverse_proxy_host_without_port_and_with_external_port(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-2524-proxy-") as td:
            paths = maya_paths.resolve_paths(data_dir=Path(td) / "v2-data")
            paths.ensure_dirs()
            srv = _make_test_server(paths, bind_host="0.0.0.0", instance_token="priv-inst-tok")
            srv.start_background()
            try:
                bp = int(srv.bound_port)
                chat_body = json.dumps({
                    "model": "ds4",
                    "messages": [{"role": "user", "content": "ping"}],
                    "stream": False,
                }).encode("utf-8")

                for proxy_host in ("maya.lan", "maya.lan:8443", "maya.proxy.local", "[fd00::1]", "[fd00::1]:8443"):
                    proxy_origin = f"https://{proxy_host}"

                    st_idx, _, raw_idx = _raw_http_request(bp, "GET", "/", host_header=proxy_host)
                    self.assertEqual(st_idx, 200, f"GET / failed for {proxy_host}: {raw_idx!r}")
                    self.assertIn(b"maya-session-token", raw_idx)

                    # /health succeeds AND must NOT leak local instance challenge proof over reverse-proxy Host!
                    st_h, _, raw_h = _raw_http_request(
                        bp,
                        "GET",
                        "/health",
                        headers={"X-Maya-Instance-Challenge": "probe123"},
                        host_header=proxy_host,
                    )
                    self.assertEqual(st_h, 200, f"GET /health failed for {proxy_host}: {raw_h!r}")
                    hdoc = json.loads(raw_h.decode("utf-8"))
                    self.assertEqual(hdoc["status"], "ok")
                    self.assertNotIn("instance_proof", hdoc)
                    self.assertNotIn("instance_pid", hdoc)

                    st_models, _, raw_models = _raw_http_request(bp, "GET", "/v1/models", host_header=proxy_host)
                    self.assertEqual(st_models, 200, f"GET /v1/models failed for {proxy_host}: {raw_models!r}")

                    st_chat, _, raw_chat = _raw_http_request(
                        bp,
                        "POST",
                        "/v1/chat/completions",
                        body=chat_body,
                        host_header=proxy_host,
                    )
                    self.assertEqual(st_chat, 200, f"POST /v1/chat/completions failed for {proxy_host}: {raw_chat!r}")

                    st_sess, _, raw_sess = _raw_http_request(
                        bp,
                        "POST",
                        "/api/session",
                        headers={"Origin": proxy_origin, "Sec-Fetch-Site": "same-origin"},
                        body=b"{}",
                        host_header=proxy_host,
                    )
                    self.assertEqual(st_sess, 200, f"POST /api/session failed for {proxy_host}: {raw_sess!r}")

                    st_opt, _, _ = _raw_http_request(
                        bp,
                        "OPTIONS",
                        "/v1/chat/completions",
                        headers={"Origin": proxy_origin},
                        host_header=proxy_host,
                    )
                    self.assertEqual(st_opt, 204, f"OPTIONS failed for {proxy_host}")

                # Cross-origin Origin CSRF protection stays enforced on reverse-proxy Host!
                st_xo_sess, _, _ = _raw_http_request(
                    bp,
                    "POST",
                    "/api/session",
                    headers={"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"},
                    body=b"{}",
                    host_header="maya.lan",
                )
                self.assertEqual(st_xo_sess, 403)

                st_xo_chat, _, _ = _raw_http_request(
                    bp,
                    "POST",
                    "/v1/chat/completions",
                    headers={"Origin": "https://evil.example"},
                    body=chat_body,
                    host_header="maya.lan",
                )
                self.assertEqual(st_xo_chat, 403)

                st_xo_opt, _, _ = _raw_http_request(
                    bp,
                    "OPTIONS",
                    "/v1/chat/completions",
                    headers={"Origin": "https://evil.example"},
                    host_header="maya.lan",
                )
                self.assertEqual(st_xo_opt, 403)

                # Malformed Host headers and duplicate Host headers stay strictly rejected with 403!
                for bad_host in (
                    "0.0.0.0",
                    f"0.0.0.0:{bp}",
                    "[::]",
                    f"[::]:{bp}",
                    "maya.lan/evil",
                    "bad host",
                    "user@maya.lan",
                    "maya.lan:99999",
                    "maya.lan:0",
                    "999.999.999.999",
                ):
                    st_bad, _, _ = _raw_http_request(bp, "GET", "/v1/models", host_header=bad_host)
                    self.assertEqual(st_bad, 403, f"expected 403 for malformed Host {bad_host!r}")

                st_dup, _, _ = _raw_http_request(
                    bp,
                    "GET",
                    "/v1/models",
                    host_header="maya.lan",
                    raw_extra_headers=[("Host", "other.lan")],
                )
                self.assertEqual(st_dup, 403, "expected 403 for duplicate Host headers")
            finally:
                srv.stop()

    def test_loopback_127001_still_rejects_foreign_reverse_proxy_host(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-2524-lb-") as td:
            paths = maya_paths.resolve_paths(data_dir=Path(td) / "v2-data")
            paths.ensure_dirs()
            srv = _make_test_server(paths, bind_host="127.0.0.1")
            srv.start_background()
            try:
                lbp = int(srv.bound_port)
                # Loopback rejects foreign Host (with or without port) to preserve DNS-rebinding defense!
                for bad_host in ("maya.lan", f"maya.lan:{lbp}", "maya.lan:8443"):
                    for method, ep in (("GET", "/"), ("GET", "/health"), ("GET", "/v1/models"), ("OPTIONS", "/v1/chat/completions")):
                        st, _, raw = _raw_http_request(lbp, method, ep, host_header=bad_host)
                        self.assertEqual(st, 403, f"loopback {method} {ep} must reject Host {bad_host!r}: {raw!r}")
                        self.assertIn(b"invalid Host header", raw)

                # Local loopback Host still works cleanly.
                st_ok, _, _ = _raw_http_request(lbp, "GET", "/health", host_header=f"127.0.0.1:{lbp}")
                self.assertEqual(st_ok, 200)
            finally:
                srv.stop()


if __name__ == "__main__":
    unittest.main()
