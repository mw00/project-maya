# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/mongrelkv.md
"""Unit, security, conformance, and HTTP server integration tests for MongrelKV in maya_app."""

from __future__ import annotations

import base64
import hashlib
import hmac
import http.client
import json
import os
import shutil
import stat
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest import mock
import zlib

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app import cli as maya_cli  # noqa: E402
from maya_app.serve import (  # noqa: E402
    DoneStats,
    EngineEvent,
    GenerationRequest,
    LegacyEngineAdapter,
    MongrelKVPageStore,
    MongrelKVPolicy,
    MongrelKVRequestError,
    SimpleTokenizer,
    create_server,
    format_gen_line,
)
from maya_app.serve import mongrelkv as mk_srv  # noqa: E402


def _conformance_dir() -> Path | None:
    env = os.environ.get("MONGRELKV_CONFORMANCE_DIR")
    if env:
        if env in ("none", "offline"):
            return None
        p = Path(env)
        if (p / "vectors.json").is_file():
            return p
        return None
    for cand in (
        REPO_ROOT.parent / "mongrelkv" / "conformance",
        REPO_ROOT / "build-q4" / "_deps" / "mongrelkv-src" / "conformance",
        REPO_ROOT / "build" / "_deps" / "mongrelkv-src" / "conformance",
    ):
        if (cand / "vectors.json").is_file():
            return cand
    return None


def _build_synthetic_mkkv_v2(
    *,
    scope_id: int = 8,
    n_tokens: int = 2,
    n_kv_heads: int = 2,
    layers: tuple[tuple[int, int, int, int], ...] = ((4, 32, 1, 1), (9, 32, 1, 2)),
) -> bytes:
    """Build a valid MKKV v2 binary blob (layers = tuple of (layer_id, head_dim, is_global, quant_v2))."""
    is_mla = scope_id == 9
    layer_parts: list[bytes] = []
    for lid, hdim, is_glob, qv2 in layers:
        n_el = n_tokens * n_kv_heads * hdim
        if qv2 == 1:  # bf16
            k_data = b"\x00\x3f" * n_el
            k_scales = b""
        elif qv2 == 2:  # int8_g32
            n_grp = (n_el + 31) // 32
            k_data = b"\x01" * n_el
            k_scales = struct.pack("<H", 0x3C00) * n_grp
        elif qv2 == 3:  # int4_g32
            n_grp = (n_el + 31) // 32
            k_data = b"\x00" * ((n_el + 1) // 2)
            k_scales = struct.pack("<H", 0x3C00) * n_grp
        else:
            raise ValueError(f"bad quant {qv2}")
        v_data = b"" if is_mla else k_data
        v_scales = b"" if is_mla else k_scales
        lgs = 0 if qv2 == 1 else 32
        _ = is_glob
        layer_parts.append(
            struct.pack(
                "<HHBBBBIIII",
                lid,
                hdim,
                qv2,
                lgs,
                0,
                0,
                len(k_data),
                len(v_data),
                len(k_scales),
                len(v_scales),
            )
            + k_data
            + v_data
            + k_scales
            + v_scales
        )
    hdr = struct.pack(
        "<4sHBBHHIHH",
        b"MKKV",
        2,
        scope_id,
        0xFF,
        0,
        n_kv_heads,
        n_tokens,
        len(layers),
        0,
    )
    return hdr + b"".join(layer_parts)


def _build_synthetic_mhsp_v2(*, n_pos: int = 2, tmax: int = 16) -> bytes:
    """Build a minimal valid MHSP v2 (INT8_G32 recurrent state, FP16 KV) binary blob."""
    hidden = 8
    n_layers = 2
    n_qsa = 1
    n_gdn = 1
    n_kv_heads = 2
    head_dim = 8
    idx_hd = 4
    idx_kpool = 2
    ple_index = 0
    hc = 1
    gdn_nk = 1
    gdn_nv = 1
    gdn_dk = 4
    gdn_dv = 4
    gdn_dconv = 2
    ple_conv_k = 2
    ple_ngram = 1
    vocab = 1024
    kv_type = 0  # FP16
    has_mtp = 0

    tok_bytes = struct.pack(f"<{n_pos}i", *range(1, n_pos + 1))
    psha = hashlib.sha256(tok_bytes).digest()
    mfp = b"\x11" * 32
    tfp = b"\x22" * 32
    afp = b"\x33" * 32

    fam = struct.pack(
        "<18IBBBB",
        hidden,
        n_layers,
        n_qsa,
        n_gdn,
        n_kv_heads,
        head_dim,
        idx_hd,
        idx_kpool,
        ple_index,
        hc,
        gdn_nk,
        gdn_nv,
        gdn_dk,
        gdn_dv,
        gdn_dconv,
        ple_conv_k,
        ple_ngram,
        vocab,
        kv_type,
        has_mtp,
        0,
        0,
    )
    # Layer 0: GDN (presence = GDN|CONV = 0x0C), Layer 1: QSA (presence = KV = 0x01)
    # Row layout: <HBBIII = (layer_id, layer_type, presence, pool_stride, n_pool, reserved)
    rows = (
        struct.pack("<HBBIII", 0, 1, 0x0C, idx_kpool, n_pos // idx_kpool, 0)
        + struct.pack("<HBBIII", 1, 2, 0x01, idx_kpool, n_pos // idx_kpool, 0)
    )
    kv_bytes = n_pos * n_kv_heads * head_dim * 2
    kv_k = struct.pack("<H", 0x3C00) * (n_pos * n_kv_heads * head_dim)
    kv_v = struct.pack("<H", 0x3800) * (n_pos * n_kv_heads * head_dim)
    assert len(kv_k) == kv_bytes and len(kv_v) == kv_bytes

    gdn_c = 2 * gdn_nk * gdn_dk + gdn_nv * gdn_dv
    conv_el = (gdn_dconv - 1) * gdn_c
    conv_bytes = struct.pack(f"<{conv_el}f", *([0.25] * conv_el))

    state_el = gdn_nv * gdn_dk * gdn_dv  # 16 elements (< 32 -> 1 tail group: 2B scale + 16B i8)
    state_bytes = struct.pack("<H", 0x3C00) + (b"\x02" * state_el)

    ple_el = (ple_conv_k - 1) * ple_ngram * hc * hidden
    ple_bytes = struct.pack(f"<{ple_el}f", *([0.125] * ple_el))

    nextn_el = hc * hidden
    nextn_bytes = struct.pack(f"<{nextn_el}f", *([0.5] * nextn_el))

    payload = rows + kv_k + kv_v + conv_bytes + state_bytes + ple_bytes + tok_bytes + nextn_bytes
    header_bytes = 152 + len(fam)
    env = struct.pack(
        "<4sHHIIII32s32s32s32s",
        b"MHSP",
        2,
        0x0002,  # INT8_G32 recurrent quant
        header_bytes,
        len(payload),
        n_pos,
        tmax,
        mfp,
        tfp,
        afp,
        psha,
    )
    return env + fam + payload


class _FakeSlotHandle:
    def __init__(self, prompt_len: int, reply_ids: list[int]) -> None:
        self.rid = 1
        self.slot_id = 0
        self.finished = threading.Event()
        self._prompt_len = prompt_len
        self._reply_ids = list(reply_ids)

    def stop(self) -> None:
        self.finished.set()
        return None

    def iter_events(self, timeout: float = 10.0):
        _ = timeout
        for tid in self._reply_ids:
            yield EngineEvent(kind="tok", slot_id=0, rid=1, token_id=tid)
        self.finished.set()
        yield EngineEvent(
            kind="done",
            slot_id=0,
            rid=1,
            done=DoneStats(
                generated=len(self._reply_ids),
                prompt_tokens=self._prompt_len,
                finish="stop",
            ),
        )


class _RecordingFakeEngine:
    def __init__(self, tok: SimpleTokenizer, *, engine_kind: str = "qwen4moe") -> None:
        self._tok = tok
        self.info: dict[str, Any] = {
            "engine": "2.0.0",
            "engine_kind": engine_kind,
            "arch": "qwen4exp" if engine_kind == "qwen4moe" else engine_kind,
            "mongrel_kv": 1,
            "mongrel_kv_formats": "mhsp_v1,mhsp_v2",
        }
        self.is_running = True
        self.parallel = 1
        self.last_request: GenerationRequest | None = None
        self.last_gen_line: str = ""
        self.requests: list[GenerationRequest] = []

    def health(self) -> dict[str, Any]:
        return {"running": True, "status": "ok"}

    def generate(self, req: GenerationRequest, *, slot_timeout: float = 60.0) -> _FakeSlotHandle:
        _ = slot_timeout
        self.last_request = req
        self.last_gen_line = format_gen_line(req)
        self.requests.append(req)
        reply = self._tok.encode("ok")[: max(1, min(req.max_new, 4))]
        return _FakeSlotHandle(len(req.prompt_ids), reply)

    def close(self) -> None:
        self.is_running = False


def _http_req(
    port: int,
    method: str,
    path: str,
    body: bytes | dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, Any]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    hdrs = dict(headers or {})
    raw: bytes | None
    if isinstance(body, dict):
        raw = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    elif isinstance(body, (bytes, bytearray)):
        raw = bytes(body)
    else:
        raw = None
    conn.request(method, path, body=raw, headers=hdrs)
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    parsed = json.loads(data.decode("utf-8")) if data else None
    return resp.status, parsed


class TestMongrelKVServerV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.conf = _conformance_dir()

    def _make_server(
        self,
        *,
        policy: MongrelKVPolicy | None = None,
        engine_kind: str = "qwen4moe",
    ):
        tok = SimpleTokenizer()
        eng = _RecordingFakeEngine(tok, engine_kind=engine_kind)
        srv = create_server(
            eng,  # type: ignore[arg-type]
            host="127.0.0.1",
            port=0,
            model_id="qwen4-test",
            tokenizer=tok,
            enable_web_ui=False,
            production=False,
            mongrelkv_policy=policy,
        )
        return srv, eng

    def test_disabled_by_default_zero_overhead_and_fail_closed(self) -> None:
        srv, eng = self._make_server()
        with srv:
            port = srv.bound_port
            st, health = _http_req(port, "GET", "/health")
            self.assertEqual(st, 200)
            self.assertNotIn("supports_mongrel_kv_v2", health)
            self.assertNotIn("supports_mongrel_kv_page_cache", health)

            st, models = _http_req(port, "GET", "/v1/models")
            self.assertEqual(st, 200)
            self.assertNotIn("supports_mongrel_kv_v2", models["data"][0])

            # Normal chat request succeeds with zero extra MongrelKV params.
            st, resp = _http_req(
                port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": "qwen4-test",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 4,
                },
            )
            self.assertEqual(st, 200, resp)
            assert eng.last_request is not None
            self.assertEqual(eng.last_request.extra_params, {})

            # Standard caller forging `mongrelkv:` cache_salt gets escaped across all endpoints.
            for ep, payload in (
                (
                    "/v1/chat/completions",
                    {
                        "model": "qwen4-test",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 4,
                        "cache_salt": "mongrelkv:forged",
                    },
                ),
                (
                    "/v1/messages",
                    {
                        "model": "qwen4-test",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 4,
                        "cache_salt": "mongrelkv:forged",
                    },
                ),
                (
                    "/v1/responses",
                    {
                        "model": "qwen4-test",
                        "input": "hi",
                        "max_output_tokens": 4,
                        "cache_salt": "mongrelkv:forged",
                    },
                ),
            ):
                st, _ = _http_req(port, "POST", ep, payload)
                self.assertEqual(st, 200, f"{ep} failed")
                assert eng.last_request is not None
                self.assertEqual(eng.last_request.extra_params.get("cache_salt"), "standard:mongrelkv:forged")
                self.assertIn("cache_salt=standard:mongrelkv:forged", eng.last_gen_line)

            # Disabled server rejects MongrelKV fields fail-closed on chat, messages, responses, and page store endpoints.
            for ep, payload in (
                (
                    "/v1/chat/completions",
                    {"model": "qwen4-test", "messages": [{"role": "user", "content": "hi"}], "mongrel_kv_page_path": "p.mhsp"},
                ),
                (
                    "/v1/messages",
                    {"model": "qwen4-test", "messages": [{"role": "user", "content": "hi"}], "mongrel_kv_page_path": "p.mhsp"},
                ),
                (
                    "/v1/responses",
                    {"model": "qwen4-test", "input": "hi", "mongrel_kv_page_path": "p.mhsp"},
                ),
            ):
                st, err = _http_req(port, "POST", ep, payload)
                self.assertEqual(st, 400, f"{ep}: {err}")

            st, err = _http_req(port, "GET", "/v1/mongrelkv/pages")
            self.assertEqual(st, 400)
            self.assertEqual(err["error"]["code"], "security_violation")

            st, err = _http_req(port, "PUT", "/v1/mongrelkv/pages?handle=p1", b"MKKV")
            self.assertEqual(st, 400)
            self.assertEqual(err["error"]["code"], "security_violation")

            st, err = _http_req(port, "DELETE", "/v1/mongrelkv/pages/p1")
            self.assertEqual(st, 400)
            self.assertEqual(err["error"]["code"], "security_violation")

    def test_self_contained_wire_http_security_cache_and_cli(self) -> None:
        """Runs 100% offline in CI without external conformance fixtures."""
        mk_srv.invalidate_disk_page_cache()
        mk_srv.reset_disk_page_cache_stats()

        mkkv8 = _build_synthetic_mkkv_v2(scope_id=8)
        mkkv9 = _build_synthetic_mkkv_v2(scope_id=9, layers=((4, 32, 1, 1),))
        mhsp = _build_synthetic_mhsp_v2()

        # Verify self-contained MKKV v2 scope_id=8 and scope_id=9 parse cleanly without external package.
        meta8 = mk_srv._validate_page_wire(mkkv8)
        self.assertEqual(meta8.page_format, "mkkv")
        self.assertEqual(meta8.n_tokens, 2)
        self.assertEqual(meta8.n_layers, 2)
        self.assertFalse(meta8.has_local_swa)

        meta9 = mk_srv._validate_page_wire(mkkv9)
        self.assertEqual(meta9.page_format, "mkkv")
        self.assertEqual(meta9.n_layers, 1)

        meta_mhsp = mk_srv._validate_page_wire(mhsp)
        self.assertEqual(meta_mhsp.page_format, "mhsp")
        self.assertEqual(meta_mhsp.n_tokens, 2)
        self.assertEqual(meta_mhsp.n_layers, 2)

        # Reject non-finite BF16 (0x7FC0) and corrupt tok_hist SHA-256.
        bad_bf16 = bytearray(mkkv8)
        bad_bf16[-2] = 0xC0
        bad_bf16[-1] = 0x7F
        with self.assertRaises(MongrelKVRequestError):
            mk_srv._validate_page_wire(bytes(bad_bf16))

        bad_mhsp = bytearray(mhsp)
        bad_mhsp[120] ^= 0xFF  # flip prefix_token_sha256 byte
        with self.assertRaises(MongrelKVRequestError):
            mk_srv._validate_page_wire(bytes(bad_mhsp))

        with tempfile.TemporaryDirectory(prefix="maya_v2_mk_") as td:
            root = Path(td)
            allow = root / "allowed"
            outside = root / "outside"
            (allow / "sub").mkdir(parents=True)
            outside.mkdir(parents=True)

            (allow / "q4.mhsp").write_bytes(mhsp)
            (allow / "sub" / "nested.mhsp").write_bytes(mhsp)
            (allow / "g8.mkkv").write_bytes(mkkv8)
            (outside / "secret.mhsp").write_bytes(mhsp)

            if os.name != "nt":
                os.symlink(outside / "secret.mhsp", allow / "leaf_link.mhsp")
                os.symlink(allow / "sub" / "nested.mhsp", allow / "intra_link.mhsp")
                os.symlink(outside, allow / "dir_link")
                os.mkfifo(allow / "fifo.mhsp")

            # Disk-only policy: supports_mongrel_kv_page_cache MUST be False.
            pol = MongrelKVPolicy(allowed_dirs=(str(allow),), allow_inline_pages=False)
            srv, eng = self._make_server(policy=pol, engine_kind="qwen4moe")
            with srv:
                port = srv.bound_port
                st, health = _http_req(port, "GET", "/health")
                self.assertEqual(st, 200)
                self.assertTrue(health.get("supports_mongrel_kv_v2"))
                self.assertFalse(health.get("supports_mongrel_kv_page_cache"))

                # Valid MHSP v2 on /v1/chat/completions, /v1/messages, /v1/responses.
                st, _ = _http_req(
                    port,
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": "qwen4-test",
                        "messages": [{"role": "user", "content": "continue"}],
                        "max_tokens": 4,
                        "mongrel_kv_page_path": "q4.mhsp",
                        "mongrel_kv_tenant": "tenant-a",
                    },
                )
                self.assertEqual(st, 200)
                assert eng.last_request is not None
                self.assertEqual(eng.last_request.extra_params.get("cold"), 1)
                self.assertEqual(eng.last_request.extra_params.get("mongrel_kv_path"), "q4.mhsp")
                self.assertEqual(eng.last_request.extra_params.get("mongrel_kv_tenant"), "tenant-a")
                self.assertIn("cold=1", eng.last_gen_line)
                self.assertIn("mongrel_kv_path=q4.mhsp", eng.last_gen_line)

                st, _ = _http_req(
                    port,
                    "POST",
                    "/v1/messages",
                    {
                        "model": "qwen4-test",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 4,
                        "mongrel_kv_page_path": "q4.mhsp",
                    },
                )
                self.assertEqual(st, 200)

                st, _ = _http_req(
                    port,
                    "POST",
                    "/v1/responses",
                    {
                        "model": "qwen4-test",
                        "input": "hi",
                        "max_output_tokens": 4,
                        "mongrel_kv_page_path": "q4.mhsp",
                    },
                )
                self.assertEqual(st, 200)

                # MKKV on qwen4moe fails closed unsupported_architecture!
                st, err = _http_req(
                    port,
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": "qwen4-test",
                        "messages": [{"role": "user", "content": "hi"}],
                        "mongrel_kv_page_path": "g8.mkkv",
                    },
                )
                self.assertEqual(st, 400)
                self.assertEqual(err["error"]["code"], "unsupported_architecture")

                # Traversal, symlink, FIFO, whitespace, thinking, and multimodal all fail closed HTTP 400!
                bad_paths = [
                    "../outside/secret.mhsp",
                    str(outside / "secret.mhsp"),
                    "q4.mhsp\nGEN",
                    "q4.mhsp extra",
                ]
                if os.name != "nt":
                    bad_paths.extend(["leaf_link.mhsp", "intra_link.mhsp", "dir_link/secret.mhsp", "fifo.mhsp"])
                for bp in bad_paths:
                    st, err = _http_req(
                        port,
                        "POST",
                        "/v1/chat/completions",
                        {
                            "model": "qwen4-test",
                            "messages": [{"role": "user", "content": "hi"}],
                            "mongrel_kv_page_path": bp,
                        },
                    )
                    self.assertEqual(st, 400, f"expected 400 for path {bp!r}, got {st}: {err}")

                for bad_think in (
                    {"enable_thinking": True},
                    {"thinking": {"type": "enabled"}},
                    {"reasoning": {}},
                    {"reasoning_effort": "low"},
                    {"thinking_budget": 32},
                    {"chat_template_kwargs": {"enable_thinking": True}},
                    {"output_config": {"effort": "high"}},
                ):
                    st, err = _http_req(
                        port,
                        "POST",
                        "/v1/chat/completions",
                        {
                            "model": "qwen4-test",
                            "messages": [{"role": "user", "content": "hi"}],
                            "mongrel_kv_page_path": "q4.mhsp",
                            **bad_think,
                        },
                    )
                    self.assertEqual(st, 400, f"expected 400 for {bad_think}")
                    self.assertEqual(err["error"]["code"], "security_violation")

                st, _ = _http_req(
                    port,
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": "qwen4-test",
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": "look"},
                                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                                ],
                            }
                        ],
                        "mongrel_kv_page_path": "q4.mhsp",
                    },
                )
                self.assertEqual(st, 400)

            # Inline page store HTTP CRUD + tenant isolation + F5 byte accounting.
            pol_inline = MongrelKVPolicy(allowed_dirs=(str(allow),), allow_inline_pages=True)
            srv2, eng2 = self._make_server(policy=pol_inline, engine_kind="qwen4moe")
            with srv2:
                port2 = srv2.bound_port
                st, health2 = _http_req(port2, "GET", "/health")
                self.assertEqual(st, 200)
                self.assertTrue(health2.get("supports_mongrel_kv_page_cache"))

                mhsp_b64 = base64.b64encode(mhsp).decode("ascii")
                st, put_res = _http_req(
                    port2,
                    "PUT",
                    "/v1/mongrelkv/pages",
                    {"tenant_id": "alice", "handle": "doc1", "blob_b64": mhsp_b64},
                )
                self.assertEqual(st, 200, put_res)
                self.assertEqual(put_res["format"], "mhsp")
                self.assertEqual(put_res["handle"], "doc1")

                st, lst = _http_req(port2, "GET", "/v1/mongrelkv/pages?tenant_id=alice")
                self.assertEqual(st, 200)
                self.assertEqual(len(lst["pages"]), 1)

                # Tenant bob cannot read or use alice's handle!
                st, lst_bob = _http_req(port2, "GET", "/v1/mongrelkv/pages?tenant_id=bob")
                self.assertEqual(st, 200)
                self.assertEqual(lst_bob["pages"], [])

                st, _ = _http_req(
                    port2,
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": "qwen4-test",
                        "messages": [{"role": "user", "content": "hi"}],
                        "mongrel_kv_page_handle": "doc1",
                        "mongrel_kv_tenant": "bob",
                    },
                )
                self.assertEqual(st, 400)

                # Tenant alice succeeds using handle -> engine gets mongrel_kv_b64.
                st, _ = _http_req(
                    port2,
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": "qwen4-test",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 4,
                        "mongrel_kv_page_handle": "doc1",
                        "mongrel_kv_tenant": "alice",
                    },
                )
                self.assertEqual(st, 200)
                assert eng2.last_request is not None
                self.assertEqual(eng2.last_request.extra_params.get("mongrel_kv_b64"), mhsp_b64)

                st, del_res = _http_req(port2, "DELETE", "/v1/mongrelkv/pages/doc1?tenant_id=alice")
                self.assertEqual(st, 200)
                self.assertTrue(del_res["deleted"])

            # Signed manifest + HMAC-SHA256 + system_prompt_sha256 binding across OpenAI & Anthropic.
            sys_txt = "You are a strict v2 MongrelKV verifier."
            sys_sha = hashlib.sha256(sys_txt.encode("utf-8")).hexdigest()
            raw_bytes = b"synthetic raw prefix bytes"
            raw_sha = hashlib.sha256(raw_bytes).hexdigest()
            comb_sha = hashlib.sha256(raw_bytes + b"\x01" + mhsp).hexdigest()
            hmac_key = b"v2-offline-hmac-test-key"
            manifest_obj: dict[str, Any] = {
                "memory_id": 1,
                "revision_id": 1,
                "parent_id": None,
                "lineage_id": 1,
                "principal_scope": [1, 1],
                "policy_generation": 1,
                "transaction_generation": 1,
                "valid_from_ts": 0,
                "valid_to_ts": 0,
                "content_hash": raw_sha,
                "source_byte_ranges": [],
                "tokenizer_fingerprint": meta_mhsp.tokenizer_fingerprint,
                "token_ids": [],
                "byte_token_map": [],
                "embedder_fingerprint": "",
                "representation_kind": "qwen4_hybrid_state",
                "model_fingerprint": meta_mhsp.model_fingerprint,
                "adapter_fingerprint": meta_mhsp.adapter_fingerprint,
                "layer_set": [],
                "shape": [],
                "dtype": "fp32",
                "quantization": "int8_g32",
                "position_contract": "prefix_only",
                "payload_reference": "signed.mhsp",
                "checksum": comb_sha,
                "manifest_schema": 1,
                "prefix_token_sha256": meta_mhsp.prefix_token_sha256,
                "n_pos": meta_mhsp.n_pos,
                "tmax": meta_mhsp.tmax,
                "enable_thinking": False,
                "family": "qwen4",
                "system_prompt_sha256": sys_sha,
            }
            sig = hmac.new(hmac_key, mk_srv.canonical_manifest_signing_bytes(manifest_obj), hashlib.sha256).hexdigest()
            manifest_obj["manifest_hmac_hex"] = sig
            (allow / "signed.mhsp").write_bytes(mhsp)
            (allow / "signed.raw").write_bytes(raw_bytes)
            (allow / "signed.manifest.json").write_text(json.dumps(manifest_obj), encoding="utf-8")

            pol_hmac = MongrelKVPolicy(
                allowed_dirs=(str(allow),),
                allow_inline_pages=True,
                hmac_key=hmac_key,
                require_hmac=True,
                expected_system_prompt_sha256=sys_sha,
                require_system_prompt_sha256=True,
            )
            srv3, _ = self._make_server(policy=pol_hmac, engine_kind="qwen4moe")
            with srv3:
                port3 = srv3.bound_port
                # Manifest-required policy MUST advertise supports_mongrel_kv_page_cache=False.
                st, h3 = _http_req(port3, "GET", "/health")
                self.assertEqual(st, 200)
                self.assertFalse(h3["supports_mongrel_kv_page_cache"])

                # Matching system prompt succeeds on both OpenAI and Anthropic endpoints.
                st, _ = _http_req(
                    port3,
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": "qwen4-test",
                        "messages": [{"role": "system", "content": sys_txt}, {"role": "user", "content": "hi"}],
                        "max_tokens": 4,
                        "mongrel_kv_page_path": "signed.mhsp",
                    },
                )
                self.assertEqual(st, 200)

                st, _ = _http_req(
                    port3,
                    "POST",
                    "/v1/messages",
                    {
                        "model": "qwen4-test",
                        "system": sys_txt,
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 4,
                        "mongrel_kv_page_path": "signed.mhsp",
                    },
                )
                self.assertEqual(st, 200)

                # Mismatched system prompt fails closed HTTP 400 security_violation.
                st, err = _http_req(
                    port3,
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": "qwen4-test",
                        "messages": [{"role": "system", "content": "wrong"}, {"role": "user", "content": "hi"}],
                        "mongrel_kv_page_path": "signed.mhsp",
                    },
                )
                self.assertEqual(st, 400)
                self.assertEqual(err["error"]["code"], "security_violation")

            # Opt-in immutable_page_cache skips disk reads while STILL checking per-request CRC32 pins.
            pol_imm = MongrelKVPolicy(allowed_dirs=(str(allow),), immutable_page_cache=True)
            mk_srv.invalidate_disk_page_cache()
            mk_srv.reset_disk_page_cache_stats()
            r1 = mk_srv.validate_and_prepare_request(
                {"mongrel_kv_page_path": "q4.mhsp"},
                policy=pol_imm,
                store=None,
                engine_info={"engine_kind": "qwen4moe", "mongrel_kv": 1},
            )
            assert r1 is not None
            with mock.patch.object(mk_srv, "_read_confined_single_dir", side_effect=AssertionError("must hit immutable cache")):
                r2 = mk_srv.validate_and_prepare_request(
                    {"mongrel_kv_page_path": "q4.mhsp", "mongrel_kv_crc32": r1["crc32"], "mongrel_kv_sha256": r1["sha256"]},
                    policy=pol_imm,
                    store=None,
                    engine_info={"engine_kind": "qwen4moe", "mongrel_kv": 1},
                )
                self.assertEqual(r2, r1)
                with self.assertRaises(MongrelKVRequestError) as ctx:
                    mk_srv.validate_and_prepare_request(
                        {"mongrel_kv_page_path": "q4.mhsp", "mongrel_kv_crc32": "00000000"},
                        policy=pol_imm,
                        store=None,
                        engine_info={"engine_kind": "qwen4moe", "mongrel_kv": 1},
                    )
                self.assertEqual(ctx.exception.code, "security_violation")
            self.assertEqual(mk_srv.get_disk_page_cache_stats()["immutable_hits"], 2)

            # HMAC key file permissions check (0644 rejected, 0600 accepted).
            if os.name != "nt":
                kf = root / "hmac.key"
                kf.write_bytes(b"supersecret\n")
                os.chmod(kf, 0o644)
                with self.assertRaises(MongrelKVRequestError):
                    mk_srv.load_hmac_key_file(kf)
                os.chmod(kf, 0o600)
                self.assertEqual(mk_srv.load_hmac_key_file(kf), b"supersecret")

        # F5 accounting: _b64_cache bytes accounted in MongrelKVPageStore.cur_bytes.
        b64_len = ((len(mhsp) + 2) // 3) * 4
        store = MongrelKVPageStore(max_bytes=len(mhsp) + b64_len + 16, max_entries=8)
        _, sp = store.put(tenant_id="alice", handle="h1", blob=mhsp)
        self.assertEqual(store.cur_bytes, len(mhsp))
        encoded = store.get_b64(sp)
        self.assertEqual(len(encoded), b64_len)
        self.assertEqual(store.cur_bytes, len(mhsp) + b64_len)
        with self.assertRaises(MongrelKVRequestError) as ctx:
            store.put(tenant_id="alice", handle="h2", blob=mhsp)
        self.assertEqual(ctx.exception.code, "capacity_exceeded")
        self.assertEqual(ctx.exception.status, 507)
        self.assertTrue(store.erase("alice", "h1"))
        self.assertEqual(store.cur_bytes, 0)

        # CLI flag registration & engine-arg forwarding checks.
        serve_flags = set(maya_cli.get_serve_cli_flags())
        for flag in (
            "--enable-mongrel-kv-dir",
            "--mongrel-kv-allow-inline",
            "--mongrel-kv-max-inline-bytes",
            "--mongrel-kv-hmac-key-file",
            "--mongrel-kv-system-prompt-sha256",
            "--mongrel-kv-base-fingerprint",
            "--mongrel-kv-require-system-prompt-sha256",
            "--mongrel-kv-require-base-fingerprint",
            "--mongrel-kv-expected-oscar-rv-folded",
            "--mongrel-kv-immutable-page-cache",
        ):
            self.assertIn(flag, serve_flags)
        self.assertNotIn("--mongrel-kv-immutable-page-cache", maya_cli.NATIVE_SERVE_COMPATIBLE_OPTIONS)
        eng_args = MongrelKVPolicy(
            allowed_dirs=("/pages",),
            allow_inline_pages=True,
            max_inline_bytes=1024,
            expected_is_oscar_rv_folded=True,
        ).to_engine_args()
        self.assertEqual(
            eng_args,
            [
                "--enable-mongrel-kv-dir",
                "/pages",
                "--mongrel-kv-allow-inline",
                "--mongrel-kv-max-inline-bytes",
                "1024",
                "--mongrel-kv-expected-oscar-rv-folded",
                "true",
            ],
        )

        # Strict exact INFO mongrel_kv=1 predicate rejects booleans, non-1 integers, and non-canonical strings.
        self.assertTrue(mk_srv.engine_supports_mongrelkv({"mongrel_kv": 1}))
        self.assertTrue(mk_srv.engine_supports_mongrelkv({"mongrel_kv": "1"}))
        for bad_val in (True, False, 0, 2, -1, "true", "yes", "on", "0", "2", "", None):
            self.assertFalse(mk_srv.engine_supports_mongrelkv({"mongrel_kv": bad_val}), repr(bad_val))
        self.assertFalse(mk_srv.engine_supports_mongrelkv({}))
        self.assertFalse(mk_srv.engine_supports_mongrelkv(None))

        # LegacyEngineAdapter forwards MongrelKV GEN keys only when INFO advertises exact mongrel_kv=1,
        # and fails closed instead of silently dropping MongrelKV keys after a live INFO change.
        from maya_app.serve.engine_process import EngineRefusalError

        adapter = LegacyEngineAdapter(["fake-engine"], legacy_kind="qwen4moe")
        adapter.info = {"mongrel_kv": 1}
        gen_line = adapter._format_request_line(
            GenerationRequest(
                prompt_ids=[1, 2, 3],
                max_new=4,
                extra_params={"cold": 1, "mongrel_kv_path": "q4.mhsp", "cache_salt": "s1"},
            ),
            rid=None,
            slot_id=0,
        )
        self.assertIn("cold=1", gen_line)
        self.assertIn("mongrel_kv_path=q4.mhsp", gen_line)
        self.assertIn("cache_salt=s1", gen_line)

        for bad_info in ({}, {"mongrel_kv": 0}, {"mongrel_kv": 2}, {"mongrel_kv": True}, {"mongrel_kv": "true"}):
            adapter.info = dict(bad_info)
            with self.assertRaises(EngineRefusalError, msg=f"must refuse dropping MongrelKV keys for {bad_info}"):
                adapter._format_request_line(
                    GenerationRequest(
                        prompt_ids=[1, 2, 3],
                        max_new=4,
                        extra_params={"cold": 1, "mongrel_kv_path": "q4.mhsp", "mongrel_kv_sha256": "a" * 64},
                    ),
                    rid=None,
                    slot_id=0,
                )
            with self.assertRaises(EngineRefusalError, msg=f"must refuse dropping mongrelkv: salt for {bad_info}"):
                adapter._format_request_line(
                    GenerationRequest(
                        prompt_ids=[1, 2, 3],
                        max_new=4,
                        extra_params={"cache_salt": "mongrelkv:tenant1"},
                    ),
                    rid=None,
                    slot_id=0,
                )

        # Fail closed across all generation endpoints and capability routes when engine lacks INFO mongrel_kv=1.
        with tempfile.TemporaryDirectory(prefix="maya_mk_nocap_") as td:
            allow_nc = Path(td)
            (allow_nc / "q4.mhsp").write_bytes(_build_synthetic_mhsp_v2())
            pol_nc = MongrelKVPolicy(allowed_dirs=(str(allow_nc),), allow_inline_pages=True)
            srv_nc, eng_nc = self._make_server(policy=pol_nc, engine_kind="qwen4moe")
            eng_nc.info.pop("mongrel_kv", None)
            with srv_nc:
                port_nc = srv_nc.bound_port
                st, health_nc = _http_req(port_nc, "GET", "/health")
                self.assertEqual(st, 200)
                self.assertNotIn("supports_mongrel_kv_v2", health_nc)
                self.assertNotIn("supports_mongrel_kv_page_cache", health_nc)

                st, models_nc = _http_req(port_nc, "GET", "/v1/models")
                self.assertEqual(st, 200)
                self.assertNotIn("supports_mongrel_kv_v2", models_nc["data"][0])

                for ep, payload in (
                    (
                        "/v1/chat/completions",
                        {
                            "model": "qwen4-test",
                            "messages": [{"role": "user", "content": "hi"}],
                            "mongrel_kv_page_path": "q4.mhsp",
                        },
                    ),
                    (
                        "/v1/messages",
                        {
                            "model": "qwen4-test",
                            "max_tokens": 4,
                            "messages": [{"role": "user", "content": "hi"}],
                            "mongrel_kv_page_path": "q4.mhsp",
                        },
                    ),
                    (
                        "/v1/responses",
                        {
                            "model": "qwen4-test",
                            "input": "hi",
                            "max_output_tokens": 4,
                            "mongrel_kv_page_path": "q4.mhsp",
                        },
                    ),
                ):
                    st, err_nc = _http_req(port_nc, "POST", ep, payload)
                    self.assertEqual(st, 400, (ep, err_nc))
                    self.assertEqual(err_nc["error"]["code"], "unsupported_architecture", (ep, err_nc))
                self.assertEqual(len(eng_nc.requests), 0)

                # Snapshot atomicity: mutating eng.info after snapshot acquisition must not change validation
                # metadata, and a post-snapshot live INFO drop still fails closed at LegacyEngineAdapter formatting.
                eng_nc.info["mongrel_kv"] = 1
                snap_with_cap = srv_nc.acquire_runtime_snapshot("qwen4-test")
                eng_nc.info["mongrel_kv"] = 0
                eng_nc.info["engine_kind"] = "unknown"
                handler = srv_nc.RequestHandlerClass.__new__(srv_nc.RequestHandlerClass)
                handler.server = srv_nc
                extra_snap, _, has_mk_snap = handler._prepare_mongrelkv_extra_params(
                    {"mongrel_kv_page_path": "q4.mhsp"},
                    endpoint="chat",
                    snapshot=snap_with_cap,
                )
                self.assertTrue(has_mk_snap)
                self.assertEqual(extra_snap["mongrel_kv_path"], "q4.mhsp")

                adapter_mut = LegacyEngineAdapter(["fake-engine"], legacy_kind="qwen4moe")
                adapter_mut.info = {"mongrel_kv": 0}
                with self.assertRaises(EngineRefusalError):
                    adapter_mut._format_request_line(
                        GenerationRequest(prompt_ids=[1, 2], max_new=4, extra_params=extra_snap),
                        rid=None,
                        slot_id=0,
                    )

                # /v1/models derives model id and MongrelKV capability from a single atomic runtime snapshot.
                snap_calls = 0
                orig_snap = srv_nc.snapshot_current_runtime

                def _counting_snap():
                    nonlocal snap_calls
                    snap_calls += 1
                    return orig_snap()

                eng_nc.info["mongrel_kv"] = 1
                with mock.patch.object(srv_nc, "snapshot_current_runtime", side_effect=_counting_snap):
                    st, models_atomic = _http_req(port_nc, "GET", "/v1/models")
                self.assertEqual(st, 200)
                self.assertEqual(snap_calls, 1)
                self.assertEqual(models_atomic["data"][0]["id"], "qwen4-test")
                self.assertTrue(models_atomic["data"][0]["supports_mongrel_kv_v2"])

                # /health challenge response also derives model_id, model_path, active_config_file, backend,
                # and MongrelKV capability from a single atomic runtime snapshot without mixing generations.
                from maya_app.serve.supervisor import ModelRuntimeSpec

                spec_a = ModelRuntimeSpec(
                    model_id="qwen4-test",
                    model_path="/models/model-a.gguf",
                    config_file="model-a.json",
                    command=("maya-core", "--model", "/models/model-a.gguf", "--backend", "cuda"),
                    config={"backend": "cuda", "quant": "Q4"},
                    effective_backend="cuda",
                )
                spec_b = ModelRuntimeSpec(
                    model_id="model-b",
                    model_path="/models/model-b.gguf",
                    config_file="model-b.json",
                    command=("maya-core", "--model", "/models/model-b.gguf", "--backend", "hip"),
                    config={"backend": "hip", "quant": "Q8"},
                    effective_backend="hip",
                )
                srv_nc.config.instance_token = "tok-health-atomic"
                srv_nc._runtime_spec = spec_a
                srv_nc._runtime_config_file = "model-a.json"
                srv_nc.models_controller.active_file = "model-b.json"
                health_snap_calls = 0

                def _counting_health_snap():
                    nonlocal health_snap_calls
                    health_snap_calls += 1
                    return orig_snap()

                with (
                    mock.patch.object(srv_nc, "snapshot_current_runtime", side_effect=_counting_health_snap),
                    mock.patch.object(type(srv_nc.supervisor), "active_spec", new_callable=mock.PropertyMock, return_value=spec_b),
                ):
                    st, health_atomic = _http_req(
                        port_nc,
                        "GET",
                        "/health",
                        headers={"X-Maya-Instance-Challenge": "chal-atomic-1"},
                    )
                self.assertEqual(st, 200)
                self.assertEqual(health_snap_calls, 1)
                self.assertEqual(health_atomic["model_id"], "qwen4-test")
                self.assertEqual(health_atomic["model_path"], "/models/model-a.gguf")
                self.assertEqual(health_atomic["active_config_file"], "model-a.json")
                self.assertEqual(health_atomic["backend"], "cuda")
                self.assertTrue(health_atomic["supports_mongrel_kv_v2"])

                # Non-factory switch updates _runtime_spec, _runtime_config_file, and generation atomically.
                gen_before = srv_nc.snapshot_current_runtime().generation
                srv_nc.config.require_control_session = False
                sw_res = srv_nc.models_controller._on_switch(
                    Path("model-b.json"),
                    {"model_id": "model-b", "model_path": "/models/model-b.gguf", "backend": "hip", "quant": "Q8"},
                )
                self.assertIsInstance(sw_res, dict)
                self.assertEqual(srv_nc.snapshot_current_runtime().generation, gen_before + 1)
                st, health_sw = _http_req(
                    port_nc,
                    "GET",
                    "/health",
                    headers={"X-Maya-Instance-Challenge": "chal-atomic-2"},
                )
                self.assertEqual(st, 200)
                self.assertEqual(health_sw["model_id"], "model-b")
                self.assertEqual(health_sw["model_path"], "/models/model-b.gguf")
                self.assertEqual(health_sw["active_config_file"], "model-b.json")
                self.assertEqual(health_sw["backend"], "hip")

                # Supervisor commit with empty config_file clears _runtime_config_file (never retains prior filename).
                spec_configless = ModelRuntimeSpec(
                    model_id="model-c",
                    model_path="/models/model-c.gguf",
                    config_file="",
                    config={"backend": "sycl", "quant": "Q4"},
                    effective_backend="sycl",
                )
                srv_nc.supervisor._on_commit(spec_configless, eng_nc, None, None, None)
                st, health_cl = _http_req(
                    port_nc,
                    "GET",
                    "/health",
                    headers={"X-Maya-Instance-Challenge": "chal-atomic-3"},
                )
                self.assertEqual(st, 200)
                self.assertEqual(health_cl["model_id"], "model-c")
                self.assertEqual(health_cl["model_path"], "/models/model-c.gguf")
                self.assertEqual(health_cl["active_config_file"], "")
                self.assertEqual(health_cl["backend"], "sycl")

    def test_external_conformance_vectors_when_present(self) -> None:
        if self.conf is None:
            self.skipTest("external MongrelKV conformance directory not present")
        conf = self.conf
        vec_doc = json.loads((conf / "vectors.json").read_text(encoding="utf-8"))
        supported_mkkv_quants = frozenset({"bf16", "int8_g32", "int4_g32"})
        for item in vec_doc.get("positive", []):
            blob = (conf / item["path"]).read_bytes()
            lqs = item.get("layer_quants")
            if item.get("format") == "MKKV" and isinstance(lqs, list) and any(q not in supported_mkkv_quants for q in lqs):
                with self.assertRaises(MongrelKVRequestError, msg=f"unsupported quant vector {item['path']} should fail closed"):
                    mk_srv._validate_page_wire(blob)
                continue
            meta = mk_srv._validate_page_wire(blob)
            self.assertIn(meta.page_format, ("mkkv", "mhsp", "chsp"))
        for item in vec_doc.get("negative", []):
            blob = (conf / item["path"]).read_bytes()
            with self.assertRaises(MongrelKVRequestError, msg=f"negative vector {item['path']} should fail"):
                mk_srv._validate_page_wire(blob)

        with tempfile.TemporaryDirectory(prefix="maya_v2_conf_") as td:
            root = Path(td)
            for name in ("bound_page.mkkv", "bound_page.raw", "bound_page.manifest.json"):
                shutil.copy2(conf / "security" / name, root / name)
            shutil.copy2(conf / "positive" / "mhsp_v2_int8_g32.mhsp", root / "q4.mhsp")
            shutil.copy2(conf / "positive" / "chsp_v2_int8_g32.chsp", root / "cascade.chsp")

            pol_bound = MongrelKVPolicy(
                allowed_dirs=(str(root),),
                hmac_key=b"mongrelkv-conformance-bundle-key",
                require_hmac=True,
            )
            mk_srv.invalidate_disk_page_cache()
            mk_srv.reset_disk_page_cache_stats()
            b1 = mk_srv.validate_and_prepare_request(
                {"mongrel_kv_page_path": "bound_page.mkkv"},
                policy=pol_bound,
                store=None,
                engine_info={"engine_kind": "mock", "mongrel_kv": 1},
            )
            self.assertIsNotNone(b1)
            b2 = mk_srv.validate_and_prepare_request(
                {"mongrel_kv_page_path": "bound_page.mkkv"},
                policy=pol_bound,
                store=None,
                engine_info={"engine_kind": "mock", "mongrel_kv": 1},
            )
            self.assertEqual(b2, b1)
            self.assertGreaterEqual(mk_srv.get_disk_page_cache_stats()["bundle_hits"], 1)

            # CHSP fails closed with unsupported_architecture even on qwen4moe.
            pol_plain = MongrelKVPolicy(allowed_dirs=(str(root),))
            with self.assertRaises(MongrelKVRequestError) as ctx:
                mk_srv.validate_and_prepare_request(
                    {"mongrel_kv_page_path": "cascade.chsp"},
                    policy=pol_plain,
                    store=None,
                    engine_info={"engine_kind": "qwen4moe", "mongrel_kv": 1},
                )
            self.assertEqual(ctx.exception.code, "unsupported_architecture")

            # Tampering .raw sidecar invalidates TOCTOU-safe digest cache and fails closed!
            (root / "bound_page.raw").write_bytes(b"tampered")
            with self.assertRaises(MongrelKVRequestError) as ctx:
                mk_srv.validate_and_prepare_request(
                    {"mongrel_kv_page_path": "bound_page.mkkv"},
                    policy=pol_bound,
                    store=None,
                    engine_info={"engine_kind": "mock", "mongrel_kv": 1},
                )
            self.assertEqual(ctx.exception.code, "security_violation")

            # Unbound HMAC manifest rejected fail closed when present.
            unbound = conf / "security" / "unbound_hmac_manifest.json"
            if unbound.is_file():
                shutil.copy2(conf / "security" / "bound_page.mkkv", root / "ub.mkkv")
                shutil.copy2(conf / "security" / "bound_page.raw", root / "ub.raw")
                shutil.copy2(unbound, root / "ub.manifest.json")
                with self.assertRaises(MongrelKVRequestError) as ctx:
                    mk_srv.validate_and_prepare_request(
                        {"mongrel_kv_page_path": "ub.mkkv"},
                        policy=pol_bound,
                        store=None,
                        engine_info={"engine_kind": "mock", "mongrel_kv": 1},
                    )
                self.assertEqual(ctx.exception.code, "security_violation")


if __name__ == "__main__":
    unittest.main()
