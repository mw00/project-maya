"""serve/test_count_tokens_vision.py - POST /tokenize (messages) returns the exact expanded token count,
media included, matching Service.prepare(): no double-encode on a resident encoder, no encoder start on an
on-demand encoder (whether gated by lend or room), and no mutation of the caller's request body.

    python3 -m pytest serve/test_count_tokens_vision.py -v
"""
from __future__ import annotations

import base64
import contextlib
import copy
import hashlib
import io
import shutil
import struct
import sys
import tempfile
import types
import unittest
import zlib
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import server as SV  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, Vision  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FLASH_TEMPLATE = ROOT / "serve/glm5_chat_template.jinja"


def png_bytes(w: int, h: int) -> bytes:
    """Minimal valid RGB PNG using stdlib only (works without Pillow in CI)."""
    def chunk(tag: bytes, payload: bytes) -> bytes:
        return (struct.pack(">I", len(payload)) + tag + payload
                + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + b"\xb4\x5a\x28" * w for _ in range(h))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(raw, level=1)) + chunk(b"IEND", b""))


PNG_620x877 = png_bytes(620, 877)          # 22x31 = 682 vision tokens
PNG_URL = "data:image/png;base64," + base64.b64encode(PNG_620x877).decode()


class ResidentVision:
    """A resident maya-vision (no lend/room): encode() returns deterministic token counts and caches by hash."""

    def __init__(self, counts: dict, tmpdir: Path):
        self.lend = None
        self.room = None
        self.cache = {}
        self.counts = counts
        self.video_counts = [10, 12]
        self.encodes = []
        self.max_tokens = None
        self.proc = None
        self.dir = tmpdir

    def encode(self, source: str) -> tuple[Path, int]:
        data = Vision.normalize(Vision.load(source))
        key = hashlib.sha256(data).hexdigest()[:32]
        if key in self.cache and self.cache[key][0].is_file():
            return self.cache[key]
        self.encodes.append(key)
        out = self.dir / f"maya-test-{key}.sve"
        out.write_bytes(b"")
        self.cache[key] = (out, self.counts[min(len(self.encodes) - 1, len(self.counts) - 1)])
        return self.cache[key]

    def encode_video(self, source: str) -> tuple[Path, list[int]]:
        self.video_encodes = getattr(self, "video_encodes", 0) + 1
        out = self.dir / "maya-test-video.sve"
        out.write_bytes(b"")
        return out, self.video_counts

    def active(self):
        return contextlib.nullcontext(self)


class OnDemandLendVision(ResidentVision):
    """An on-demand maya-vision with lend/reclaim set: /tokenize must never start the encoder."""

    def __init__(self, counts: dict, tmpdir: Path):
        super().__init__(counts, tmpdir)
        self.lend = lambda: None
        self.reclaim = lambda: None

    def encode(self, source: str):
        raise AssertionError("tokenize started the on-demand (lend) encoder")


class OnDemandRoomVision(ResidentVision):
    """An on-demand maya-vision with room set (no lend): /tokenize must never start the encoder."""

    def __init__(self, counts: dict, tmpdir: Path):
        super().__init__(counts, tmpdir)
        self.room = lambda: True

    def encode(self, source: str):
        raise AssertionError("tokenize started the on-demand (room) encoder")


class FakeEngineVision:
    """Stand-in for an ENGINE_VISION tower whose picture() computes token count purely from geometry."""

    def __init__(self, tokens: int):
        self._tokens = tokens
        self.calls = []

    def picture(self, src: str):
        self.calls.append(src)
        return types.SimpleNamespace(tokens=self._tokens)


class GLMByteTokenizer(ByteTokenizer):
    """ByteTokenizer with GLM's image / video markers as single tokens."""
    SPECIALS = ByteTokenizer.SPECIALS + ["<|begin_of_image|>", "<|image|>", "<|end_of_image|>",
                                         "<|begin_of_video|>", "<|video|>", "<|end_of_video|>"]
    special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}


def service(vision) -> Service:
    tok = GLMByteTokenizer()
    return Service(MockEngine(tok, "</think>ok", max_context=524288), tok, ChatTemplate(FLASH_TEMPLATE),
                   model_name="glm-5.3-flash", vision=vision)


OPENAI_IMAGE_BODY = {"model": "glm-5.3-flash", "max_tokens": 10, "messages": [{"role": "user", "content": [
    {"type": "text", "text": "what is in this picture?"},
    {"type": "image_url", "image_url": {"url": PNG_URL}}]}]}


class TokenizeVisionCount(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="maya-test-vision-"))
        self.addCleanup(shutil.rmtree, self.tmpdir, True)
        self.vision = ResidentVision({0: 682}, self.tmpdir)
        self.svc = service(self.vision)

    def test_tokenize_resident_image_matches_prepare_exactly(self):
        body = copy.deepcopy(OPENAI_IMAGE_BODY)
        res = self.svc.tokenize(body)
        self.assertEqual(body, OPENAI_IMAGE_BODY, "tokenize mutated the caller's body")
        messages, tools, kw = self.svc.chat_prompt(OPENAI_IMAGE_BODY)
        base = len(self.svc.render_ids(messages, tools, kw))
        self.assertEqual(len(res["tokens"]), base, "tokens must keep the single marker per image")
        self.assertEqual(res["count"], base + 681,
                         "count must add the 682-token span minus its 1 marker (+681)")
        ids, _, _ = self.svc.prepare(messages, tools, kw, 10)
        self.assertEqual(res["count"], len(ids), "tokenize count != prepare() to the token")

    def test_tokenize_reuses_encoder_cache(self):
        self.svc.tokenize(copy.deepcopy(OPENAI_IMAGE_BODY))
        self.svc.tokenize(copy.deepcopy(OPENAI_IMAGE_BODY))
        self.assertEqual(len(self.vision.encodes), 1, "the second tokenize re-encoded instead of hitting cache")

    def test_prepare_after_tokenize_hits_the_cache(self):
        first = self.svc.tokenize(copy.deepcopy(OPENAI_IMAGE_BODY))
        before = len(self.vision.encodes)
        messages, tools, kw = self.svc.chat_prompt(OPENAI_IMAGE_BODY)
        ids, _, _ = self.svc.prepare(messages, tools, kw, 10)
        self.assertEqual(len(self.vision.encodes), before, "prepare re-encoded: zero double-encode broken")
        self.assertEqual(len(ids), first["count"], "tokenize count != prepare() to the token")

    def test_tokenize_literal_marker_text_is_not_an_image(self):
        body = {"messages": [{"role": "user", "content": "the marker looks like this: <|image|>"}]}
        plain = self.svc.tokenize({"messages": [{"role": "user", "content": "the marker looks like this: X"}]})
        res = self.svc.tokenize(body)
        self.assertEqual(res["count"], plain["count"] + len("<|image|>") - len("X"))
        self.assertEqual(self.vision.encodes, [], "literal marker text reached the encoder")

    def test_tokenize_on_demand_lend_never_starts_encoder(self):
        v = OnDemandLendVision({0: 682}, self.tmpdir)
        svc = service(v)
        messages, tools, kw = svc.chat_prompt(OPENAI_IMAGE_BODY)
        base = len(svc.render_ids(messages, tools, kw))
        hit_file = self.tmpdir / "maya-test-hit-lend.sve"
        hit_file.write_bytes(b"")
        v.cache[hashlib.sha256(SV.Vision.normalize(PNG_620x877)).hexdigest()[:32]] = (hit_file, 682)
        n = svc.tokenize(copy.deepcopy(OPENAI_IMAGE_BODY))["count"]
        self.assertEqual(n, base + 681, "cached on-demand count must be exact")
        v.cache.clear()
        n2 = svc.tokenize(copy.deepcopy(OPENAI_IMAGE_BODY))["count"]
        self.assertGreaterEqual(n2, n, "conservative patch-grid estimate must not under-count")
        self.assertEqual(v.encodes, [])

    def test_tokenize_on_demand_room_never_starts_encoder(self):
        v = OnDemandRoomVision({0: 682}, self.tmpdir)
        svc = service(v)
        messages, tools, kw = svc.chat_prompt(OPENAI_IMAGE_BODY)
        base = len(svc.render_ids(messages, tools, kw))
        hit_file = self.tmpdir / "maya-test-hit-room.sve"
        hit_file.write_bytes(b"")
        v.cache[hashlib.sha256(SV.Vision.normalize(PNG_620x877)).hexdigest()[:32]] = (hit_file, 682)
        n = svc.tokenize(copy.deepcopy(OPENAI_IMAGE_BODY))["count"]
        self.assertEqual(n, base + 681, "cached room-gated on-demand count must be exact")
        v.cache.clear()
        n2 = svc.tokenize(copy.deepcopy(OPENAI_IMAGE_BODY))["count"]
        self.assertGreaterEqual(n2, n, "conservative patch-grid estimate must not under-count")
        self.assertEqual(v.encodes, [])

    def test_tokenize_resident_video_frame_delta_matches_prepare(self):
        """A resident video's count is prepare()'s exact expansion: every frame is begin + pads + end (2 + n),
        replacing the single <|video|> marker - frames [10, 12] add (2+10)+(2+12)-1 = 25 tokens."""
        body = {"messages": [{"role": "user", "content": [
            {"type": "text", "text": "watch this"},
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}]}]}
        messages, tools, kw = self.svc.chat_prompt(body)
        base = len(self.svc.render_ids(messages, tools, kw))
        ids, _, _ = self.svc.prepare(messages, tools, kw, 10)
        self.assertEqual(len(ids), base + (2 + 10) + (2 + 12) - 1,
                         "prepare() must expand each frame as 2 + n over the single marker")
        n = self.svc.tokenize(copy.deepcopy(body))["count"]
        self.assertEqual(n, len(ids), "/tokenize (messages) must match prepare() to the token")

    def test_tokenize_engine_vision_uses_geometry(self):
        ev = FakeEngineVision(tokens=256)
        svc = service(ev)
        messages, tools, kw = svc.chat_prompt(OPENAI_IMAGE_BODY)
        base = len(svc.render_ids(messages, tools, kw))
        with mock.patch.object(SV, "ENGINE_VISION", SV.ENGINE_VISION + (FakeEngineVision,)):
            res = svc.tokenize(copy.deepcopy(OPENAI_IMAGE_BODY))
        self.assertEqual(res["count"], base + 255)
        self.assertEqual(len(ev.calls), 1)

    def test_tokenize_expands_openai_file_attachment_without_mutating(self):
        txt_b64 = base64.b64encode(b"attachment body line 1\nattachment body line 2\n").decode()
        body = {"messages": [{"role": "user", "content": [
            {"type": "text", "text": "read this"},
            {"type": "file", "file": {"filename": "note.txt", "file_data": f"data:text/plain;base64,{txt_b64}"}}]}]}
        snapshot = copy.deepcopy(body)
        res = self.svc.tokenize(body)
        self.assertEqual(body, snapshot, "tokenize mutated caller's body during attachment expansion")
        plain = self.svc.tokenize({"messages": [{"role": "user", "content": "read this"}]})
        self.assertGreater(res["count"], plain["count"], "file attachment text was not expanded before counting")

    def test_api_tokens_preserves_approximate_no_encoder_contract(self):
        """POST /api/tokens (Service.count_tokens) is intentionally untouched: no maya-vision encode, approximate=True."""
        messages, tools, kw = self.svc.chat_prompt(OPENAI_IMAGE_BODY)
        base = len(self.svc.render_ids(messages, tools, kw))
        res = self.svc.count_tokens(copy.deepcopy(OPENAI_IMAGE_BODY))
        self.assertEqual(res["tokens"], base)
        self.assertEqual(res["images"], 1)
        self.assertTrue(res["approximate"])
        self.assertEqual(self.vision.encodes, [], "/api/tokens must not invoke maya-vision encode()")

    def test_mutation_negative_control(self):
        """Disabling _media_token_delta must drop /tokenize count by 681, proving the test fails RED."""
        real = self.svc.tokenize(copy.deepcopy(OPENAI_IMAGE_BODY))["count"]
        with mock.patch.object(Service, "_media_token_delta", return_value=0, create=True):
            mutated = self.svc.tokenize(copy.deepcopy(OPENAI_IMAGE_BODY))["count"]
            self.assertEqual(real - mutated, 681, "mutation was not visible: test cannot fail RED")


if __name__ == "__main__":
    unittest.main()
