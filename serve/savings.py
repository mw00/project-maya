"""serve/savings.py - what the tokens Maya served would have cost on the model's own API: the web app's "Saved" line.

Every finished request adds its tokens to the running model's count: the prompt it read new, the prompt it reused from
its own cache (an API bills that as cached input, far cheaper) and what it wrote.  The count is kept per model (per run
config) in token-savings.json beside the configs, so it adds up across starts; "this start" is the server's own.

The prices are the model's own API's (the developer's, not a reseller's), per 1M tokens, as published in October 2026
(Hy4-flash's: at its launch, November 2026).
DeepSeek charges twice its off-peak price at its peak hours (Monday to Friday, 01:00-04:00 and 06:00-10:00 UTC; its
Chinese public holidays are off-peak too, which this does not know - those days count as peak), so a request finished
then is counted at that price.  A model without a known API price is counted in tokens only.  Electricity is not
counted.

The page's Settings > Savings can change a model's prices (or give one to a model without them): they are kept in the
same file ("prices", by model name) and every total is counted again with them - the file keeps tokens, not dollars.

Settings > Token usage reads the same requests by day: the "usage" part of the file keeps, per local date, each
source's tokens (the web page's chats per model, API clients per client name: the User-Agent's product token, with the
API key's number when the config has more than one; never a prompt, a key or an address).  USAGE_DAYS days are kept;
its own "start over" clears only it."""
from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path

FILE = "token-savings.json"
USAGE_DAYS = 400                                       # Token usage: the daily buckets kept (older ones are dropped)
USAGE_KEYS_PER_DAY = 64                                # a day's distinct (source, model, client) rows; more: "other"
PERIODS = {"today": 1, "7": 7, "30": 30, "all": None}


def ledger_path(config: Path, env=None) -> Path | None:
    """Where the count is kept: beside the run config, or MAYA_SAVINGS_PATH (a file; its folder must be writable, the
    temporary file is written next to it).  "off" (or "none", "0") keeps no file: the count lives only until the stop."""
    v = ((os.environ if env is None else env).get("MAYA_SAVINGS_PATH") or "").strip()
    if v.lower() in ("off", "none", "0"):
        return None
    return Path(v).expanduser() if v else Path(config).parent / FILE
PRICES_AS_OF = "2026-10"
# per 1M tokens, in US dollars; "peak": the factor at DeepSeek's peak hours
REFERENCES = [
    {"match": r"deepseek[-_.]?v?4\.1[-_.]?flash|deepseek[-_.]flash", "api": "DeepSeek",
     "input": 0.15, "cached": 0.003, "output": 0.60, "peak": 2.0},
    {"match": r"glm[-_.]?5\.3[-_.]?flash", "api": "Z.ai", "input": 0.15, "cached": 0.03, "output": 0.50},
    # GLM-5.3 (744B, glm-dsa): Z.ai's own, https://docs.z.ai/guides/overview/pricing (read 2026-11-07; its cached
    # input storage "limited-time free").  Its API name only ("glm-5.3", "zai-org/GLM-5.3"): never a Flash or FlashX
    {"match": r"^(?:[\w.-]+/)?glm[-_.]?5\.3$", "api": "Z.ai", "input": 1.40, "cached": 0.26, "output": 4.40},
    # MiniMax's own, flat (no context tiers or peak hours for the Flash model):
    # https://platform.minimax.io/docs/pricing/overview (read 2026-10-27)
    {"match": r"minimax[-_.]?m3\.1[-_.]?flash", "api": "MiniMax", "input": 0.15, "cached": 0.015, "output": 0.60},
    # Hy4-flash: Tencent's own (Tencent Cloud TokenHub, USD), https://www.tencentcloud.com/document/product/1300/78937
    # (read 2026-11-22; its launch discount - 50% off until 2026-11-30 - not counted).  Flat: no peak hours
    {"match": r"(?:^|[/_.-])hy[-_.]?4[-_.]?flash", "api": "Tencent", "input": 0.07, "cached": 0.003, "output": 0.281},
]
BANDS = ("base", "peak")


def reference(model: str | None) -> dict | None:
    for r in REFERENCES:
        if re.search(r["match"], str(model or ""), re.I):
            return {k: v for k, v in r.items() if k != "match"}
    return None


PRICE_KEYS = ("input", "cached", "output")


def check_price(model: str, p: dict) -> dict:
    """A price the page set for `model`: three numbers of dollars per 1M tokens (and DeepSeek's peak factor), checked."""
    if not isinstance(p, dict):
        raise ValueError("a price is input, cached and output, in dollars per 1M tokens")
    out = {}
    for k in PRICE_KEYS:
        v = p.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1000:
            raise ValueError(f"{k}: a number of dollars per 1M tokens, from 0 to 1000")
        out[k] = float(v)
    base = reference(model)
    if base and base.get("peak"):                      # (DeepSeek's peak hours: only where they are its own)
        f = p.get("peak", base["peak"])
        if isinstance(f, bool) or not isinstance(f, (int, float)) or not 1 <= f <= 10:
            raise ValueError("peak hours: a factor from 1 to 10")
        out["peak"] = float(f)
    if p.get("api") is not None:
        out["api"] = str(p["api"]).strip()[:40]
    return out


def deepseek_peak(t: float) -> bool:
    """DeepSeek's peak hours: Monday to Friday, 01:00-04:00 and 06:00-10:00 UTC."""
    g = time.gmtime(t)
    return g.tm_wday < 5 and (1 <= g.tm_hour < 4 or 6 <= g.tm_hour < 10)


def zero() -> dict:
    return {b: {"input": 0, "cached": 0, "output": 0, "requests": 0} for b in BANDS}


def cost(bands: dict, ref: dict | None) -> float | None:
    """The API's charge for these tokens, in dollars (None: no known price)."""
    if ref is None:
        return None
    usd = 0.0
    for b in BANDS:
        c = bands.get(b) or {}
        f = ref.get("peak", 1.0) if b == "peak" else 1.0
        usd += f * (c.get("input", 0) * ref["input"] + c.get("cached", 0) * ref["cached"]
                    + c.get("output", 0) * ref["output"]) / 1e6
    return usd


def client_name(user_agent: str | None) -> str:
    """An API client's name for Token usage: its User-Agent's first product token ("OpenAI/Python 1.54" -> "OpenAI",
    "claude-cli/2.0 (external)" -> "claude-cli"); a browser's "Mozilla/5.0 ..." is "browser"; none: "other"."""
    first = (str(user_agent or "").strip().split() or [""])[0].split("/")[0]
    name = re.sub(r"[^\w.\-]", "", first)[:40]
    if name.lower() == "mozilla":
        return "browser"
    return name or "other"


def clean_who(who) -> tuple[str, str]:
    """(source, client): "web" for the web page's chats, else ("api", a client name of 60 characters at most)."""
    if who == "web":
        return "web", ""
    name = re.sub(r"[\t\r\n]", " ", str(who or "")).strip()[:60]
    return "api", name or "other"


def local_day(t: float) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(t))


def day_before(day: str, n: int) -> str:
    """The local date n days before `day` (noon, so a daylight-saving change never skips or repeats a date)."""
    t = time.mktime(time.strptime(day + " 12", "%Y-%m-%d %H")) - n * 86400
    return local_day(t)


def zero_usage() -> dict:
    return {"read": 0, "cached": 0, "written": 0, "requests": 0}


def add_usage(into: dict, row) -> None:
    into["read"] += int(row[0])
    into["cached"] += int(row[1])
    into["written"] += int(row[2])
    into["requests"] += int(row[3])


def tokens(bands: dict) -> dict:
    out = {"input": 0, "cached": 0, "output": 0, "requests": 0}
    for b in BANDS:
        for k in out:
            out[k] += int((bands.get(b) or {}).get(k, 0))
    return out


class Ledger:
    """The running model's count (`key`: its config's file name) and the others' from the file; one lock for both."""

    def __init__(self, path: Path | None, key: str, model: str, quant: str | None = None):
        self.path = Path(path) if path else None
        self.key, self.model, self.quant = key, model, quant
        self.lock = threading.Lock()
        self.save_failed = False                      # (one log line for a file that cannot be written, not one per request)
        self.started = time.time()
        self.start = zero()
        self.doc = {"since": time.time(), "models": {}}
        if self.path is not None:
            try:
                d = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(d, dict) and isinstance(d.get("models"), dict):
                    self.doc = d
            except (OSError, ValueError):
                pass
        self._clean()
        me = self.doc["models"].setdefault(key, {"since": time.time(), "bands": zero()})
        me.update(model=model, quant=quant)
        for b in BANDS:
            me["bands"].setdefault(b, zero()[b])

    def _clean(self):
        """A hand-edited or truncated file: keep every well-formed field and replace the rest (a malformed model entry,
        price or usage row must not raise at startup or on a request)."""
        now = time.time()
        models = {}
        for k, m in self.doc.get("models", {}).items():
            if not isinstance(k, str) or not isinstance(m, dict):
                continue
            bands = m.get("bands") if isinstance(m.get("bands"), dict) else {}
            clean = {}
            for b in BANDS:
                row = bands.get(b) if isinstance(bands.get(b), dict) else {}
                clean[b] = {f: row[f] if type(row.get(f)) is int and row[f] >= 0 else 0
                            for f in ("input", "cached", "output", "requests")}
            entry = {"since": m["since"] if type(m.get("since")) in (int, float) else now, "bands": clean}
            for f in ("model", "quant"):
                if isinstance(m.get(f), str):
                    entry[f] = m[f]
            models[k] = entry
        self.doc["models"] = models
        self.doc["since"] = self.doc["since"] if type(self.doc.get("since")) in (int, float) else now
        prices = self.doc.get("prices")
        if not isinstance(prices, dict):
            prices = {}
        clean_prices = {}
        for k, p in prices.items():
            if isinstance(k, str):
                try:
                    clean_prices[k] = check_price(k, p)
                except ValueError:
                    continue
        self.doc["prices"] = clean_prices
        u = self.doc.get("usage")
        if not isinstance(u, dict) or not isinstance(u.get("days"), dict):
            self.doc["usage"] = {"since": now, "days": {}}
        else:
            u["since"] = u["since"] if type(u.get("since")) in (int, float) else now
            u["days"] = {d: {k: [int(x) for x in r] for k, r in b.items()
                             if isinstance(r, list) and len(r) == 4 and all(type(x) is int and x >= 0 for x in r)}
                         for d, b in u["days"].items() if isinstance(b, dict) and re.fullmatch(r"\d{4}-\d\d-\d\d", d)}
            self.doc["usage"] = u

    def price(self, model: str | None) -> dict | None:
        """The model's prices: the page's (Settings > Savings), else the built-in ones; None: none known."""
        base = reference(model)
        own = self.doc.get("prices", {}).get(model or "")
        if not own:
            return base
        return {"api": (base or {}).get("api") or "your prices", **{k: v for k, v in (base or {}).items()
                                                                    if k == "peak"}, **own, "custom": True}

    @property
    def ref(self) -> dict | None:
        return self.price(self.model)

    def set_price(self, model: str, p: dict | None):
        """Settings > Savings: the model's own prices (None: back to the built-in ones); every total follows."""
        model = str(model or "").strip()
        if not model or len(model) > 200:
            raise ValueError("which model's prices?")
        with self.lock:
            if p is None:
                self.doc["prices"].pop(model, None)
            else:
                self.doc["prices"][model] = check_price(model, p)
            self._save()

    def price_list(self) -> list:
        """Every model counted here (and the running one) with its prices and the built-in ones (Settings)."""
        seen = []
        for m in [self.model] + [x.get("model") for x in self.doc["models"].values()] + list(self.doc["prices"]):
            if m and m not in seen:
                seen.append(m)
        out = []
        for m in seen:
            p, base = self.price(m), reference(m)
            out.append({"model": m, "api": (p or base or {}).get("api"), "custom": bool(p and p.get("custom")),
                        "running": m == self.model, "default": base,
                        **({k: p.get(k) for k in (*PRICE_KEYS, "peak")} if p else {k: None for k in (*PRICE_KEYS, "peak")})})
        return out

    def add(self, prompt_tokens: int, reused: int, output: int, now: float | None = None, who: str | None = None):
        """One finished request: `prompt_tokens` in all, `reused` of them from the conversation cache, `output` written;
        `who`: "web" (the web page's chats) or the API client's name (Token usage; None: "other")."""
        now = time.time() if now is None else now
        reused = max(0, min(int(reused or 0), int(prompt_tokens or 0)))
        fresh = max(0, int(prompt_tokens or 0) - reused)
        band = "peak" if self.ref and self.ref.get("peak") and deepseek_peak(now) else "base"
        with self.lock:
            for c in (self.doc["models"][self.key]["bands"][band], self.start[band]):
                c["input"] += fresh
                c["cached"] += reused
                c["output"] += int(output or 0)
                c["requests"] += 1
            self._count_usage(now, fresh + reused, reused, int(output or 0), who)
            self._save()

    # ------------------------------------------------------------------ Token usage (Settings > Token usage)
    def _count_usage(self, now: float, read: int, cached: int, written: int, who):
        """Under the lock: the request into its local date's bucket, keyed "source<TAB>model<TAB>client"."""
        days = self.doc["usage"]["days"]
        day = local_day(now)
        if day not in days:
            days[day] = {}
            oldest = day_before(day, USAGE_DAYS - 1)
            for d in [d for d in days if d < oldest]:
                del days[d]
        source, client = clean_who(who)
        bucket = days[day]
        key = f"{source}\t{self.model}\t{client}"
        if key not in bucket and len(bucket) >= USAGE_KEYS_PER_DAY:
            key = f"{source}\t{self.model}\tother" if source == "api" else key
        row = bucket.setdefault(key, [0, 0, 0, 0])
        row[0] += read
        row[1] += cached
        row[2] += written
        row[3] += 1

    def usage(self, period: str = "today", now: float | None = None) -> dict:
        """GET /api/usage: the period's totals (read: every prompt token, cached: those reused from the cache,
        written: the answers'), the chart's bars (web chats vs API clients, read + written) and the rows by who."""
        period = period if period in PERIODS else "today"
        now = time.time() if now is None else now
        today = local_day(now)
        with self.lock:
            u = self.doc["usage"]
            days = {d: dict(b) for d, b in u["days"].items()}
            since = u.get("since")
        if days:                                       # (a day counted before "since": a clock moved back)
            since = min(since or now, time.mktime(time.strptime(min(days), "%Y-%m-%d")))
        n = PERIODS[period]
        first = day_before(today, n - 1) if n else min(days, default=today)
        picked = {d: b for d, b in days.items() if first <= d <= today}
        totals, split, who = zero_usage(), {"web": zero_usage(), "api": zero_usage()}, {}
        for b in picked.values():
            for key, row in b.items():
                source, model, client = (key.split("\t") + ["", "", ""])[:3]
                add_usage(totals, row)
                add_usage(split.setdefault(source, zero_usage()), row)
                name = model if source == "web" else client
                r = who.setdefault((source, name), {"source": source, "name": name, **zero_usage()})
                add_usage(r, row)
        # the bars: the last 7 days for "today" and "7", 30 for "30"; "all" by day up to 31 days, else by month
        span = 7 if period in ("today", "7") else 30 if period == "30" else None
        if span is None:
            start = min(min(days, default=today), today)
            count = 1
            while count <= 31 and day_before(today, count) >= start:
                count += 1
            span = max(count, 7) if count <= 31 else None
        bars = []
        if span is not None:
            for i in range(span - 1, -1, -1):
                d = day_before(today, i)
                bars.append({"key": d, **self._bar(days.get(d, {}))})
            unit = "day"
        else:
            months = sorted({d[:7] for d in days} | {today[:7]})
            for m in months:
                merged = {}
                for d, b in days.items():
                    if d.startswith(m):
                        for key, row in b.items():
                            acc = merged.setdefault(key, [0, 0, 0, 0])
                            for i in range(4):
                                acc[i] += row[i]
                bars.append({"key": m, **self._bar(merged)})
            unit = "month"
        rows = sorted(who.values(), key=lambda r: (r["source"] != "web", -(r["read"] + r["written"]), r["name"]))
        return {"period": period, "today": today, "since": since, "first_day": min(days, default=None),
                "totals": totals, "web": split["web"], "api": split["api"],
                "chart": {"unit": unit, "bars": bars}, "rows": rows, "running": self.model}

    @staticmethod
    def _bar(bucket: dict) -> dict:
        out = {"web": 0, "api": 0}
        for key, row in bucket.items():
            source = key.split("\t", 1)[0]
            out["web" if source == "web" else "api"] += int(row[0]) + int(row[2])
        return out

    def usage_reset(self):
        """Settings > Token usage's "Start over from 0": only the usage buckets (the savings and prices stay)."""
        with self.lock:
            self.doc["usage"] = {"since": time.time(), "days": {}}
            self._save()

    def _save(self):
        if self.path is None:
            return
        try:
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(json.dumps(self.doc, indent=1), encoding="utf-8")
            os.replace(tmp, self.path)
            self.save_failed = False
        except OSError as e:
            if not self.save_failed:
                print(f"[maya] could not save the token count ({self.path.name}): {e}; the count is kept in memory "
                      "(MAYA_SAVINGS_PATH names another file, 'off' keeps none)", flush=True)
            self.save_failed = True

    def summary(self) -> dict:
        """The sidebar's line (GET /metrics, every second): the total saved and this start's."""
        with self.lock:
            total = sum(cost(m.get("bands") or {}, self.price(m.get("model"))) or 0.0
                        for m in self.doc["models"].values())
            priced = any(self.price(m.get("model")) for m in self.doc["models"].values())
            return {"usd": round(total, 6), "start_usd": round(cost(self.start, self.ref) or 0.0, 6), "priced": priced}

    def report(self) -> dict:
        """The breakdown (GET /api/savings): every model's tokens and dollars, this start's, and the prices."""
        with self.lock:
            models, total, refs = [], 0.0, {}
            for key, m in self.doc["models"].items():
                ref = self.price(m.get("model"))
                usd = cost(m.get("bands") or {}, ref)
                total += usd or 0.0
                if ref is not None:
                    refs[m.get("model")] = ref
                models.append({"key": key, "model": m.get("model"), "quant": m.get("quant"), "since": m.get("since"),
                               "running": key == self.key, "tokens": tokens(m.get("bands") or {}),
                               "usd": None if usd is None else round(usd, 6)})
            models.sort(key=lambda x: (not x["running"], -(x["usd"] or 0)))
            me = self.ref
            start = cost(self.start, me)
            return {"usd": round(total, 6), "since": self.doc.get("since"), "prices_as_of": PRICES_AS_OF,
                    "start": {"model": self.model, "quant": self.quant, "started": self.started,
                              "tokens": tokens(self.start), "usd": None if start is None else round(start, 6)},
                    "models": models,
                    "prices": [{"model": k, **v} for k, v in refs.items()] or
                              ([{"model": self.model, **me}] if me else []),
                    "price_list": self.price_list()}

    def reset(self):
        """Start over from $0: every model's count (this start's too)."""
        with self.lock:
            self.doc = {"since": time.time(), "prices": self.doc.get("prices", {}),   # (the page's prices stay)
                        "usage": self.doc["usage"],                                    # (and Token usage: its own reset)
                        "models": {self.key: {"since": time.time(), "bands": zero(),
                                              "model": self.model, "quant": self.quant}}}
            self.start = zero()
            self.started = time.time()
            self._save()
