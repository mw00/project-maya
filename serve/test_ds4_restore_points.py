"""MAYA_DS4_RESTORE_POINTS: where the server asks the DeepSeek engine to keep restore points (its GEN line's marks= and
shared=), computed from the chat as the template renders it - no GPU, no engine (the mock engine).

    python -m unittest serve.test_ds4_restore_points -v
"""
from __future__ import annotations

import os
import random
import shutil
import sys
import tempfile
import threading
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import ds41_encoding as reference  # noqa: E402
from serve.frontend import ChatTemplate, openai_to_messages  # noqa: E402
from serve.server import (ByteTokenizer, MockEngine, Service, StrataEngine, RESTORE_MARK_GAP,  # noqa: E402
                          deepseek_restore_points, deepseek_restore_points_fast, openai_chunks, openai_collect,
                          restore_point_settings, _spread_restore_points)
import maya_names  # noqa: E402  (tools/, on the path server.py set)

ROOT = Path(__file__).resolve().parents[1]
ON = maya_names.read_as("MAYA_DS4_RESTORE_POINTS")
TAIL = maya_names.read_as("MAYA_DS4_RESTORE_TAIL")
# one id a byte (the stand-in tokenizer): a system prompt and its tools of ~2,900 tokens
SYSTEM = "You are a careful assistant; answer from the documents you are given. " * 40
TOOL = {"type": "function", "function": {"name": "lookup", "description": "Looks a thing up. " * 20, "parameters": {
    "type": "object", "properties": {"q": {"type": "string"}}}}}
DOC = "".join(f"Line {i}: the quarterly figures for region {i % 7} rose by {i % 13} percent.\n" for i in range(400))


class Tok(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + [
        reference.bos_token, reference.eos_token, "<｜User｜>", "<｜Assistant｜>", "<｜System｜>",
        "<｜latest_reminder｜>", "<think>", "</think>", "｜DSML｜", reference.IMAGE_PLACEHOLDER]
    special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}


def lcp(a, b) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


class Recording(MockEngine):
    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.last_sampling = dict(sampling or {})
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class RestorePoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = Tok()
        cls.engine = Recording(cls.tok, "Fine.", max_context=1 << 20)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "tools/ds4/chat_template.jinja"))

    def ids(self, messages, tools=None, **options):
        request = {"messages": messages, **options}
        if tools:
            request["tools"] = tools
        msgs, schemas, kw = openai_to_messages(request, deepseek=True)
        return self.svc.prepare(msgs, schemas, kw, 100)[0]

    def points(self, ids, tail=512, cap=4):
        return deepseek_restore_points(ids, self.svc.ds_user_id, self.svc.ds_system_id, tail, cap=cap)

    def chat(self, last="And how did region 3 do in the last quarter?", system=SYSTEM):
        return [{"role": "system", "content": system},
                {"role": "user", "content": "Here are the figures.\n" + DOC},
                {"role": "assistant", "content": "I have read them."},
                {"role": "user", "content": last}]

    def test_last_user_turn_and_the_shared_start(self):
        ids = self.ids(self.chat())
        pts = self.points(ids, cap=2)   # (cap 2: the shared start and the turn's own boundary, no spread beside them)
        user = self.svc.ds_user_id
        shared, (boundary,) = pts["shared"], pts["marks"]
        self.assertEqual(ids[shared], user)
        self.assertEqual(ids.index(user), shared)                     # (the first user turn: the system part's end)
        self.assertEqual(boundary, len(ids) - 1 - ids[::-1].index(user))   # (the last one)
        self.assertGreater(shared, 2000)
        # the last message edited: the prompt agrees with this one up to the boundary, and leaves it before the end -
        # past the anchor and both checkpoints of the prompt's end, so without the point it was read from token 0
        edited = self.ids(self.chat("And region 5, over the whole year?"))
        self.assertGreaterEqual(lcp(ids, edited), boundary)
        self.assertLess(lcp(ids, edited), len(ids) - 1)
        # another conversation behind the same system prompt: it agrees up to the shared start
        other = self.ids([{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Something else. " * 80}])
        self.assertGreaterEqual(lcp(ids, other), shared)
        self.assertEqual(self.points(other).get("shared"), shared)

    def test_tools_render_in_the_shared_start(self):
        with_tools = self.ids(self.chat(), tools=[TOOL])
        pts = self.points(with_tools)
        self.assertEqual(with_tools[pts["shared"]], self.svc.ds_user_id)
        self.assertGreater(pts["shared"], self.points(self.ids(self.chat()))["shared"])   # (the tools are in it)

    def test_tail_point_for_a_long_last_message(self):
        q1 = self.ids([{"role": "user", "content": DOC + "\nWhich region rose most?"}])
        q2 = self.ids([{"role": "user", "content": DOC + "\nSum the figures of region 2."}])
        pts = self.points(q1)
        self.assertNotIn("shared", pts)                             # (no system prompt: the first turn is at the start)
        # (the tail's own key - the engine leaves it out where its read stop costs more than reading those tokens -
        #  and, beside it, the spread marks that fill the cap)
        self.assertEqual(pts["tail"], len(q1) - 512)
        self.assertEqual(len(pts["marks"]), 3)                      # (cap 4: the tail's one, three spread before it)
        self.assertTrue(all(p < pts["tail"] for p in pts["marks"]))
        self.assertGreaterEqual(lcp(q1, q2), len(q1) - 512)          # (a new question goes back to it)
        # tail off: the spread alone fills the cap
        pts0 = self.points(q1, tail=0)
        self.assertNotIn("tail", pts0)
        self.assertEqual(len(pts0["marks"]), 4)
        self.assertEqual(self.points(q1, tail=300)["tail"], len(q1) - 300)
        # a short last message: no tail point before it (a read cut for nothing); its boundary is among the marks
        short = self.ids(self.chat())
        pts = self.points(short)
        boundary = len(short) - 1 - short[::-1].index(self.svc.ds_user_id)
        self.assertIn(boundary, pts["marks"])
        self.assertNotIn("tail", pts)

    def test_short_prompts_and_literal_markers(self):
        self.assertEqual(self.points(self.ids([{"role": "user", "content": "Hi"}])), {})
        self.assertEqual(self.points(self.ids(self.chat(system="Be brief."))).get("shared"), None)
        self.assertEqual(deepseek_restore_points(list(range(5000)), None), {})   # (no user token: no DeepSeek prompt)
        # a role marker typed inside a message is text, not a turn: the points sit on the template's own tokens
        literal = self.ids(self.chat("Quote this: <｜User｜> and <｜System｜> are DeepSeek's markers. " * 20))
        pts = self.points(literal, tail=0, cap=2)   # (cap 2: the shared start and the turn's boundary - no spread)
        for p in pts["marks"] + [pts["shared"]]:
            self.assertEqual(literal[p], self.svc.ds_user_id)
        self.assertEqual(sum(1 for t in literal if t == self.svc.ds_user_id), 2)
        self.assertEqual(literal.count(self.svc.ds_system_id), 1)   # (the system prompt's own, at the start)
        self.assertEqual(self.points(literal)["tail"], len(literal) - 512)   # (the tail: inside the long message)

    def test_tool_results_and_a_later_system_message(self):
        call = {"id": "a", "type": "function", "function": {"name": "lookup", "arguments": '{"q": "x"}'}}
        msgs = self.chat()[:2] + [{"role": "assistant", "content": "", "tool_calls": [call]},
                                  {"role": "tool", "tool_call_id": "a", "content": "The result."}]
        ids = self.ids(msgs, tools=[TOOL])
        (boundary,) = self.points(ids, cap=2)["marks"]
        self.assertEqual(ids[boundary], self.svc.ds_user_id)          # (a tool result's turn opens with <｜User｜>)
        self.assertEqual(boundary, len(ids) - 1 - ids[::-1].index(self.svc.ds_user_id))
        late = self.chat() + [{"role": "assistant", "content": "Region 3 rose."},
                              {"role": "system", "content": "From now on answer in French."}]
        ids = self.ids(late)
        (boundary,) = self.points(ids, cap=2)["marks"]
        self.assertEqual(ids[boundary], self.svc.ds_system_id)
        self.assertGreater(boundary, len(ids) - 60)

    def test_settings(self):
        self.assertEqual(restore_point_settings({}), (True, 512, 4))   # (on by default: 4 marks)
        self.assertEqual(restore_point_settings({ON: "0"}), (False, 512, 0))
        self.assertEqual(restore_point_settings({ON: "4"}), (True, 512, 4))
        self.assertEqual(restore_point_settings({ON: "yes", TAIL: "x"}), (True, 512, 4))   # (not a number: the default)
        self.assertEqual(restore_point_settings({ON: "8", TAIL: "0"}), (True, 0, 8))
        self.assertEqual(restore_point_settings({ON: "8", TAIL: "2000"}), (True, 2000, 8))
        # past the engine's cap (kMarksMax 16): clamped, as the engine clamps it
        self.assertEqual(restore_point_settings({ON: "17"}), (True, 512, 16))
        self.assertEqual(restore_point_settings({ON: "-3"}), (False, 512, 0))   # (0 or less: off)

    def test_spread_invariants_and_fast_parity(self):
        """For random prompts and settings: _fast == the original; positions are distinct and count towards the cap;
        marks are in range and short of the last token (the engine drops a point there); cap 0 asks for nothing."""
        rng = random.Random(5)
        tokens = (10, 11, 12, 13, 14, 15, 16, 17, 18, 19)
        for _ in range(4000):
            n = rng.randint(0, 3000)
            ids = [rng.choice(tokens) for _ in range(n)]
            for _ in range(rng.randint(0, 3)):
                if n:
                    ids[rng.randrange(n)] = rng.choice((1, 2))
            user, system = rng.choice(((1, 2), (1, None), (None, 2), (1, 1)))
            tail = rng.choice((0, 1, 2, 64, 512, 1000, 5000))
            least = rng.choice((0, 1, 2, 16, 256, 1024))
            cap = rng.choice((0, 1, 2, 3, 4, 5, 8, 16, 32))
            pts = deepseek_restore_points(ids, user, system, tail, least, cap)
            self.assertEqual(deepseek_restore_points_fast(ids, user, system, tail, least, cap), pts,
                             (n, user, system, tail, least, cap))
            allp = [pts[k] for k in ("shared", "tail") if k in pts] + pts.get("marks", [])
            self.assertEqual(len(allp), len(set(allp)), (n, tail, least, cap, pts))
            self.assertLessEqual(len(allp), max(0, min(cap, 16)), (n, tail, least, cap, pts))
            if cap <= 0:
                self.assertEqual(pts, {})
            for p in pts.get("marks", []):
                self.assertGreaterEqual(p, least)
                self.assertLess(p, n)
                self.assertLess(p, n - 1)   # (a prompt always reads its last token)
                # (the engine keeps one point of two closer than RESTORE_MARK_GAP: a spread point must not be merged
                #  away - the cap's slot would be lost)
                self.assertTrue(all(abs(p - q) >= RESTORE_MARK_GAP for q in allp if q != p), (n, tail, least, cap, pts))
            self.assertEqual(pts.get("marks", []), sorted(pts.get("marks", [])))
            if "tail" in pts:
                self.assertLess(pts["tail"], n - 1)

    def test_spread_fills_the_cap_on_a_long_prompt(self):
        ids = self.ids([{"role": "user", "content": DOC}])
        for cap in (2, 3, 4, 8, 16):
            pts = self.points(ids, cap=cap)
            allp = [pts[k] for k in ("shared", "tail") if k in pts] + pts.get("marks", [])
            self.assertEqual(len(allp), cap, (cap, pts))
            self.assertGreaterEqual(len(pts["marks"]), cap - 1)

    def run_request(self, messages, env, svc=None, **extra):
        svc = svc or self.svc
        request = {"messages": messages, **extra}
        msgs, schemas, kw = openai_to_messages(request, deepseek=True)
        ids, thinking, max_new = svc.prepare(msgs, schemas, kw, 50)
        with unittest.mock.patch.dict(os.environ, env):
            for k in (ON, TAIL):
                if k not in env:
                    os.environ.pop(k, None)
            openai_collect(openai_chunks(svc, request, ids, thinking, schemas, max_new, threading.Event()))
        return ids, svc.engine.last_sampling

    def test_the_engine_line(self):
        ids, sampling = self.run_request(self.chat(), {ON: "4"})
        pts = self.points(ids)
        self.assertEqual(sampling["_restore"], pts)
        keys = StrataEngine.sampling_keys(sampling).split()
        self.assertIn("marks=" + ",".join(str(p) for p in pts["marks"]), keys)
        self.assertIn(f"shared={pts['shared']}", keys)
        self.assertIn("temperature=0.7", StrataEngine.sampling_keys({**sampling, "temperature": 0.7}).split())
        self.assertIn(f"shared={pts['shared']}", StrataEngine.sampling_keys({**sampling, "temperature": 0.7}).split())
        # MAYA_DS4_RESTORE_TAIL moves the tail point
        _, sampling = self.run_request([{"role": "user", "content": DOC}], {ON: "4", TAIL: "100"})
        self.assertEqual(sampling["_restore"]["tail"], len(self.engine.last_prompt) - 100)
        self.assertIn("marks", sampling["_restore"])   # (the spread beside the tail)
        self.assertIn(f"tail={len(self.engine.last_prompt) - 100}", StrataEngine.sampling_keys(sampling).split())

    def test_a_prompt_with_pictures_gets_them_too(self):
        # #1007: a client that sends only its newest picture leaves the history at the one before's place, near the
        # end; with no point before it, every picture's prompt was read again from token 0.  The engine moves a point
        # inside a picture's span to the span's start and gives up the points past a picture that changed
        request = {"messages": self.chat()}
        msgs, schemas, kw = openai_to_messages(request, deepseek=True)
        ids, thinking, max_new = self.svc.prepare(msgs, schemas, kw, 50)
        folder = Path(tempfile.mkdtemp())
        self.svc.embeddings.path = str(folder / "req.dsi")        # (as prepare sets it for a prompt's pictures)
        try:
            with unittest.mock.patch.dict(os.environ, {ON: "4"}):
                openai_collect(openai_chunks(self.svc, request, ids, thinking, schemas, max_new, threading.Event()))
        finally:
            self.svc.embeddings.path = None
            shutil.rmtree(folder, ignore_errors=True)
        sampling = self.engine.last_sampling
        self.assertEqual(sampling["_restore"], self.points(ids))
        self.assertIn("marks=" + ",".join(str(p) for p in self.points(ids)["marks"]),
                      StrataEngine.sampling_keys(sampling).split())

    def test_off_with_0_and_never_the_clients_own(self):
        _, on = self.run_request(self.chat(), {})   # (on by default)
        self.assertIn("_restore", on)
        _, off = self.run_request(self.chat(), {ON: "0"})
        self.assertNotIn("_restore", off)
        self.assertNotIn("marks=", StrataEngine.sampling_keys(off))
        self.assertNotIn("shared=", StrataEngine.sampling_keys(off))
        self.assertNotIn("tail=", StrataEngine.sampling_keys(off))
        # the line with the setting off is the line without this feature (the keys of the request's own sampling)
        self.assertEqual(StrataEngine.sampling_keys(off), StrataEngine.sampling_keys({}))
        # a client's own `_restore` never reaches the engine
        _, forged = self.run_request(self.chat(), {ON: "0"}, _restore={"marks": [5], "shared": 7})
        self.assertNotIn("_restore", forged)
        _, forged = self.run_request(self.chat(), {ON: "4"}, _restore={"marks": [5], "shared": 7})
        self.assertNotEqual(forged["_restore"].get("marks"), [5])
        # another model's template: no points
        glm = Service(Recording(self.tok, "Fine.", max_context=1 << 20), self.tok,
                      ChatTemplate(ROOT / "serve/chat_template.jinja"))
        _, other = self.run_request(self.chat(), {ON: "4"}, svc=glm)
        self.assertNotIn("_restore", other)



class SpreadRelocation(unittest.TestCase):
    """A spread grid point that lands exactly on a kept point relocates to the nearest clear spot - a spot exactly
    RESTORE_MARK_GAP away is clear (the engine merges only closer than GAP), and when it is the only one the old
    search (1..GAP-1) dropped the point and the cap's slot was lost."""

    def test_a_point_exactly_on_a_kept_one_moves_gap_away(self):
        # q = lo + (end - lo) // 2 == 1000 (the kept point), spread 1, no tail: the only clear spots are
        # 1000 +- RESTORE_MARK_GAP, and the grid point must move there, not be dropped
        lo, n_ids = 16, 1985                      # end = n_ids - 1 = 1984, q = 16 + 1984//2 - 8 = 1000
        marks = [1000]
        _spread_restore_points(marks, {}, n_ids, least=lo, cap=2)
        self.assertEqual(sorted(marks), [1000, 1000 + RESTORE_MARK_GAP])

    def test_a_point_exactly_gap_away_stays_where_it_is(self):
        # distance exactly GAP is clear by the merge rule itself: no relocation needed
        lo, n_ids = 16, 3000
        out = {"tail": 2016}
        marks = [1000]                             # the single grid point lands on 1016 == 1000 + GAP
        _spread_restore_points(marks, out, n_ids, least=lo, cap=3)
        self.assertIn(1016, marks)

if __name__ == "__main__":
    unittest.main()
