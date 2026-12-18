"""Settings > Token usage (serve/savings.py's "usage" part of token-savings.json): every finished request's tokens by
local date, web chats per model and API clients per client name, on every API surface; kept across starts, bounded,
and its own "start over"."""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve import model_api, savings as SV  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402
from serve.test_models import Served  # noqa: E402


def noon(day: str) -> float:
    return time.mktime(time.strptime(day + " 12", "%Y-%m-%d %H"))


class Ledger(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / SV.FILE

    def tearDown(self):
        self.tmp.cleanup()

    def ledger(self, model="glm-5.3-flash"):
        return SV.Ledger(self.path, "maya-m.json", model, "Maya-M")

    def test_client_names(self):
        for ua, name in (("OpenAI/Python 1.54.0", "OpenAI"), ("claude-cli/2.0.1 (external, cli)", "claude-cli"),
                         ("python-requests/2.32", "python-requests"), ("Mozilla/5.0 (Windows NT 10.0)", "browser"),
                         ("", "other"), (None, "other"), ("<script>/1", "script")):
            self.assertEqual(SV.client_name(ua), name, ua)
        self.assertEqual(SV.clean_who("web"), ("web", ""))
        self.assertEqual(SV.clean_who(None), ("api", "other"))
        self.assertEqual(SV.clean_who("a\tb" + "x" * 99), ("api", ("a b" + "x" * 99)[:60]))

    def test_sources_cached_and_rows(self):
        a = self.ledger()
        now = noon("2026-12-03")
        a.add(1000, 600, 50, now=now, who="web")
        a.add(400, 0, 20, now=now, who="web")
        a.add(2000, 1500, 100, now=now, who="claude-cli")
        a.add(300, 900, 10, now=now, who=None)                 # (reused above the prompt: the prompt's own count)
        r = a.usage("today", now=now)
        self.assertEqual(r["totals"], {"read": 3700, "cached": 2400, "written": 180, "requests": 4})
        self.assertEqual((r["web"]["read"], r["api"]["read"]), (1400, 2300))
        self.assertEqual([(x["source"], x["name"], x["requests"]) for x in r["rows"]],
                         [("web", "glm-5.3-flash", 2), ("api", "claude-cli", 1), ("api", "other", 1)])
        self.assertEqual(r["chart"]["bars"][-1], {"key": "2026-12-03", "web": 1470, "api": 2410})
        self.assertEqual((r["chart"]["unit"], len(r["chart"]["bars"])), ("day", 7))

    def test_day_rollover_and_periods(self):
        a = self.ledger()
        a.add(100, 0, 10, now=noon("2026-12-03") - 12 * 3600 + 60, who="web")   # 00:01 on the 3rd
        a.add(200, 0, 20, now=noon("2026-12-03") - 12 * 3600 - 60, who="web")   # 23:59 on the 2nd
        a.add(400, 0, 40, now=noon("2026-11-20"), who="x")
        now = noon("2026-12-03")
        self.assertEqual(a.usage("today", now)["totals"]["read"], 100)
        self.assertEqual(a.usage("7", now)["totals"]["read"], 300)
        self.assertEqual(a.usage("30", now)["totals"]["read"], 700)
        self.assertEqual(a.usage("all", now)["totals"]["read"], 700)
        self.assertEqual(a.usage("nonsense", now)["period"], "today")
        bars = a.usage("7", now)["chart"]["bars"]
        self.assertEqual([b["key"] for b in bars[-2:]], ["2026-12-02", "2026-12-03"])
        self.assertEqual((bars[-2]["web"], bars[-1]["web"]), (220, 110))
        al = a.usage("all", now)["chart"]                  # 14 days: by day, from the first one
        self.assertEqual((al["unit"], al["bars"][0]["key"], len(al["bars"])), ("day", "2026-11-20", 14))
        self.assertEqual(len(a.usage("30", now)["chart"]["bars"]), 30)

    def test_long_spans_by_month_and_old_days_dropped(self):
        a = self.ledger()
        a.add(5, 0, 5, now=noon("2025-10-01"), who="old")
        a.add(1, 0, 1, now=noon("2026-01-15"), who="x")
        a.add(2, 0, 2, now=noon("2026-12-03"), who="x")
        days = a.doc["usage"]["days"]
        self.assertNotIn("2025-10-01", days)                 # (more than USAGE_DAYS before the newest day)
        self.assertEqual(sorted(days), ["2026-01-15", "2026-12-03"])
        ch = a.usage("all", noon("2026-12-03"))["chart"]
        self.assertEqual((ch["unit"], ch["bars"][0], ch["bars"][-1]["key"]),
                         ("month", {"key": "2026-01", "web": 0, "api": 2}, "2026-12"))

    def test_kept_across_starts_and_resets(self):
        a = self.ledger()
        now = noon("2026-12-03")
        a.add(100, 10, 5, now=now, who="web")
        b = self.ledger("deepseek-v4.1-flash")                # (another start, another model: the same file)
        b.add(50, 0, 5, now=now, who="web")
        rows = b.usage("today", now)["rows"]
        self.assertEqual({(x["name"], x["read"]) for x in rows}, {("glm-5.3-flash", 100), ("deepseek-v4.1-flash", 50)})
        b.reset()                                             # Usage and savings' own start over: the usage stays
        self.assertEqual(self.ledger().usage("today", now)["totals"]["read"], 150)
        c = self.ledger()
        c.add(1_000_000, 0, 0, now=now, who="web")
        c.usage_reset()                                       # Token usage's: the savings stay
        self.assertEqual(c.usage("all", now)["totals"]["requests"], 0)
        self.assertIsNone(c.usage("all", now)["first_day"])
        self.assertGreater(c.report()["usd"], 0)
        self.assertEqual(self.ledger().usage("all", now)["totals"]["requests"], 0)

    def test_a_damaged_file_and_the_row_cap(self):
        self.path.write_text(json.dumps({"models": {}, "usage": {"since": 1, "days": {
            "2026-12-03": {"web\tm\t": [1, 0, 1, 1], "bad": [1, "x", 0, 0], "neg": [-1, 0, 0, 1]}, "nope": {}}}}))
        a = self.ledger()
        self.assertEqual(a.doc["usage"]["days"], {"2026-12-03": {"web\tm\t": [1, 0, 1, 1]}})
        now = noon("2026-12-03")
        for i in range(SV.USAGE_KEYS_PER_DAY + 10):
            a.add(1, 0, 0, now=now, who=f"client{i}")
        self.assertEqual(len(a.doc["usage"]["days"]["2026-12-03"]), SV.USAGE_KEYS_PER_DAY + 1)   # (+ "other")
        self.assertEqual(a.usage("today", now)["totals"]["requests"], SV.USAGE_KEYS_PER_DAY + 11)

    def test_concurrent_burst(self):
        a = self.ledger()
        now = noon("2026-12-03")
        ts = [threading.Thread(target=lambda i=i: [a.add(10, 3, 2, now=now, who="web" if i % 2 else "c")
                                                   for _ in range(25)]) for i in range(8)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual(self.ledger().usage("today", now)["totals"],
                         {"read": 2000, "cached": 600, "written": 400, "requests": 200})


class CachingEngine(MockEngine):
    """The mock engine with a DONE line: 3 of the prompt's tokens read from the conversation cache."""

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.last = {"prompt_tokens": len(ids), "reused": 3, "prompt_ms": 1.0}   # (a new one: this request's DONE)
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class Page(unittest.TestCase):
    """Every API surface's requests are counted, by who sent them; GET /api/usage, POST /api/usage/reset."""

    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(CachingEngine(tok, "</think>\n\nhello", max_context=32768), tok,
                           ChatTemplate(ROOT / "serve/chat_template.jinja"), model_name="glm-5.3-flash")
        self.tmp = tempfile.TemporaryDirectory()
        self.svc.savings = SV.Ledger(Path(self.tmp.name) / SV.FILE, "maya-maya-m.json", "glm-5.3-flash", "Maya-M")
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.tmp.cleanup()

    def req(self, method, path, body=None, headers=None):
        h = {"Content-Type": "application/json"} if body is not None else {}
        h.update(headers or {})
        r = urllib.request.Request(self.base + path, method=method, headers=h,
                                   data=json.dumps(body).encode() if body is not None else None)
        try:
            with urllib.request.urlopen(r, timeout=30) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    MSG = [{"role": "user", "content": "hi"}]

    def test_every_surface_is_counted(self):
        s, o = self.req("POST", "/v1/chat/completions", {"model": "m", "messages": self.MSG},
                        {"User-Agent": "OpenAI/Python 1.54.0"})
        self.assertEqual(s, 200)
        s, w = self.req("POST", "/v1/chat/completions", {"model": "m", "messages": self.MSG, "strata_resume": True},
                        {"User-Agent": "Mozilla/5.0 (Windows NT 10.0)"})
        self.assertEqual(s, 200)
        s, a = self.req("POST", "/v1/messages", {"model": "m", "max_tokens": 50, "messages": self.MSG},
                        {"User-Agent": "claude-cli/2.0.1 (external, cli)"})
        self.assertEqual(s, 200)
        s, rs = self.req("POST", "/v1/responses", {"model": "m", "input": "hi"}, {"User-Agent": "codex_cli_rs/0.5"})
        self.assertEqual(s, 200)
        s, r = self.req("GET", "/api/usage?period=today")
        self.assertEqual(s, 200)
        rows = {(x["source"], x["name"]): x for x in r["rows"]}
        self.assertEqual(set(rows), {("web", "glm-5.3-flash"), ("api", "OpenAI"), ("api", "claude-cli"),
                                     ("api", "codex_cli_rs")})
        self.assertEqual((rows[("api", "OpenAI")]["read"], rows[("api", "OpenAI")]["written"]),
                         (o["usage"]["prompt_tokens"], o["usage"]["completion_tokens"]))
        self.assertEqual(rows[("web", "glm-5.3-flash")]["read"], w["usage"]["prompt_tokens"])
        self.assertEqual(rows[("api", "claude-cli")]["written"], a["usage"]["output_tokens"])
        self.assertEqual(r["totals"]["requests"], 4)
        self.assertEqual(r["totals"]["cached"], 4 * 3)                 # (each DONE line's reused tokens)
        self.assertEqual(r["totals"]["read"], sum(x["read"] for x in r["rows"]))
        self.assertTrue(json.loads((Path(self.tmp.name) / SV.FILE).read_text())["usage"]["days"])

    def test_the_key_number_never_the_key(self):
        self.svc.api_key = "first-key,second-key"
        s, _ = self.req("POST", "/v1/chat/completions", {"model": "m", "messages": self.MSG},
                        {"User-Agent": "curl/8.4", "Authorization": "Bearer second-key"})
        self.assertEqual(s, 200)
        s, r = self.req("GET", "/api/usage", headers={"Authorization": "Bearer first-key"})
        self.assertEqual([x["name"] for x in r["rows"]], ["curl (key 2)"])
        self.assertNotIn("second-key", (Path(self.tmp.name) / SV.FILE).read_text())
        self.assertEqual(self.req("GET", "/api/usage")[0], 401)

    def test_a_burst_of_requests(self):
        out = []

        def one(i):
            out.append(self.req("POST", "/v1/chat/completions", {"model": "m", "messages": self.MSG},
                                {"User-Agent": f"burst{i % 3}/1"})[0])
        ts = [threading.Thread(target=one, args=(i,)) for i in range(12)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual(out, [200] * 12)
        s, r = self.req("GET", "/api/usage?period=7")
        self.assertEqual((r["totals"]["requests"], sorted(x["requests"] for x in r["rows"])), (12, [4, 4, 4]))

    def test_reset_only_from_the_page(self):
        self.req("POST", "/v1/chat/completions", {"model": "m", "messages": self.MSG})
        s, _ = self.req("POST", "/api/usage/reset", {}, {"Origin": "http://elsewhere.example"})
        self.assertEqual(s, 403)
        s, r = self.req("POST", "/api/usage/reset?period=all", {})
        self.assertEqual((s, r["period"], r["totals"]["requests"], r["rows"]), (200, "all", 0, []))
        self.assertEqual(self.req("GET", "/api/savings")[1]["models"][0]["tokens"]["requests"], 1)   # (kept)

    def test_no_model_config(self):
        self.svc.savings = None
        s, r = self.req("GET", "/api/usage")
        self.assertEqual((s, r["totals"]), (200, None))
        self.assertEqual(self.req("POST", "/api/usage/reset", {})[0], 400)


class ModelApi(Served):
    """Maya's own model API (/api/chat, /api/generate): an API client too."""

    def test_counted_by_client(self):
        self.svc.model_management = True
        self.svc.savings = SV.Ledger(self.d / SV.FILE, self.cfg.name, self.svc.model, None)
        name = model_api.public_name(self.cfg)
        s, _ = self.req("POST", "/api/chat", {"model": name, "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                        {"User-Agent": "my-notes-app/0.4"})
        self.assertEqual(s, 200)
        s, _ = self.req("POST", "/api/generate", {"model": name, "stream": False, "prompt": "hi"})
        self.assertEqual(s, 200)
        s, r = self.req("GET", "/api/usage")
        self.assertEqual((r["totals"]["requests"], {x["name"] for x in r["rows"]}), (2, {"my-notes-app", "Python-urllib"}))


if __name__ == "__main__":
    unittest.main()
