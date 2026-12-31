# SPDX-License-Identifier: MIT
"""Six-language internationalisation runtime for MayaEngine v2.0.0 (Product Decision 3A).

Standard-library only (Python 3.10+). Supports the six Tier-1 languages:
  - ``en``    (English)
  - ``pt-BR`` (Português (Brasil))
  - ``zh-CN`` (简体中文)
  - ``ja``    (日本語)
  - ``es``    (Español)
  - ``de``    (Deutsch)

Uses single-pass identifier-only ``{name}`` substitution (never ``str.format``)
and never mutates process-wide C/Python locale state from worker threads.
"""

from __future__ import annotations

import importlib.resources
import json
import locale
import os
import re
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

SUPPORTED_LOCALES: Tuple[str, ...] = (
    "en",
    "pt-BR",
    "zh-CN",
    "ja",
    "es",
    "de",
)

LOCALE_AUTONYMS: Mapping[str, str] = MappingProxyType(
    {
        "en": "English",
        "pt-BR": "Português (Brasil)",
        "zh-CN": "简体中文",
        "ja": "日本語",
        "es": "Español",
        "de": "Deutsch",
    }
)

_CANONICAL_LOWER: Mapping[str, str] = MappingProxyType(
    {tag.lower(): tag for tag in SUPPORTED_LOCALES}
)

_INTERP_RE = re.compile(r"\{([A-Za-z_][A-Za-z_0-9]*)\}")
_SAFE_TAG_CHARS_RE = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*$")

_CATALOG_CACHE: Dict[Tuple[str, Optional[str]], Mapping[str, str]] = {}

_TRADITIONAL_ZH_SUBTAGS = frozenset({"hant", "tw", "hk", "mo"})
_SIMPLIFIED_ZH_SUBTAGS = frozenset({"hans", "cn", "sg"})

_NUMBER_CONVENTIONS: Mapping[str, Tuple[str, str]] = MappingProxyType(
    {
        # (thousands_sep, decimal_sep)
        "en": (",", "."),
        "pt-BR": (".", ","),
        "zh-CN": (",", "."),
        "ja": (",", "."),
        "es": (".", ","),
        "de": (".", ","),
    }
)


def _no_duplicate_pairs(pairs: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate locale key: {k!r}")
        out[k] = v
    return out


def _clean_raw_tag(raw: Optional[str]) -> str:
    if not isinstance(raw, str):
        return ""
    text = raw.strip()
    if not text:
        return ""
    # Strip POSIX encoding (.UTF-8) and modifier (@euro) suffixes.
    for sep in (".", "@"):
        if sep in text:
            text = text.split(sep, 1)[0]
    return text.strip().replace("_", "-")


def normalize_exact_locale(raw: Optional[str]) -> Optional[str]:
    """Validate an explicit locale tag against the 6 supported canonical tags (case-insensitive)."""
    cleaned = _clean_raw_tag(raw)
    if not cleaned:
        return None
    return _CANONICAL_LOWER.get(cleaned.lower())


def match_locale_preference(raw: Optional[str]) -> Optional[str]:
    """Match a single BCP-47 / POSIX locale preference to one of the 6 supported tags.

    Policy (mirrors ``maya_app/web/i18n.js``):
    - ``C`` / ``POSIX`` -> ``en``.
    - Exact tag match first.
    - Explicit Traditional Chinese (``zh-Hant``, ``zh-TW``, ``zh-HK``, ``zh-MO``)
      returns ``None`` so subsequent user preferences are tried first.
    - Bare ``zh``, ``zh-Hans``, ``zh-CN``, ``zh-SG`` -> ``zh-CN``.
    - ``pt`` / ``pt-*`` -> ``pt-BR``.
    - ``en``, ``es``, ``de``, ``ja`` (and regional variants) -> canonical tag.
    - Malformed or unsupported tags -> ``None``.
    """
    cleaned = _clean_raw_tag(raw)
    if not cleaned:
        return None
    low = cleaned.lower()
    if low in ("c", "posix"):
        return "en"
    exact = _CANONICAL_LOWER.get(low)
    if exact is not None:
        return exact
    if not _SAFE_TAG_CHARS_RE.match(cleaned):
        return None
    parts = [p.lower() for p in cleaned.split("-") if p]
    if not parts:
        return None
    primary = parts[0]
    rest = parts[1:]
    if primary == "zh":
        if any(sub in _TRADITIONAL_ZH_SUBTAGS for sub in rest):
            return None
        if not rest or any(sub in _SIMPLIFIED_ZH_SUBTAGS for sub in rest):
            return "zh-CN"
        return None
    if primary == "pt":
        return "pt-BR"
    if primary in ("en", "ja", "es", "de"):
        return primary
    return None


def detect_os_locales() -> List[str]:
    """Return ordered OS UI language preferences without mutating process-wide locale state."""
    prefs: List[str] = []
    if os.name == "nt":
        # Windows: prefer GetUserPreferredUILanguages / GetUserDefaultUILanguage.
        try:
            import ctypes

            k32 = ctypes.windll.kernel32
            MUI_LANGUAGE_NAME = 0x8
            num_langs = ctypes.c_ulong(0)
            buf_len = ctypes.c_ulong(0)
            if k32.GetUserPreferredUILanguages(MUI_LANGUAGE_NAME, ctypes.byref(num_langs), None, ctypes.byref(buf_len)) and buf_len.value > 0:
                buf = ctypes.create_unicode_buffer(buf_len.value)
                if k32.GetUserPreferredUILanguages(MUI_LANGUAGE_NAME, ctypes.byref(num_langs), buf, ctypes.byref(buf_len)):
                    raw_multi = buf[: buf_len.value]
                    for item in "".join(raw_multi).split("\x00"):
                        if item.strip():
                            prefs.append(item.strip())
        except Exception:
            pass
        if not prefs:
            try:
                import ctypes

                lcid = int(ctypes.windll.kernel32.GetUserDefaultUILanguage())
                name = locale.windows_locale.get(lcid)
                if name:
                    prefs.append(name)
            except Exception:
                pass
    else:
        # POSIX: LC_ALL overrides LC_MESSAGES and LANG; LANGUAGE provides colon-separated fallbacks
        # when LC_ALL/LANG is not explicitly C/POSIX.
        lc_all = (os.environ.get("LC_ALL") or "").strip()
        if lc_all:
            prefs.append(lc_all)
        else:
            language = (os.environ.get("LANGUAGE") or "").strip()
            lc_msg = (os.environ.get("LC_MESSAGES") or "").strip()
            lang = (os.environ.get("LANG") or "").strip()
            eff_primary = lc_msg or lang
            if eff_primary.lower() not in ("c", "posix") and language:
                for item in language.split(":"):
                    if item.strip():
                        prefs.append(item.strip())
            if lc_msg:
                prefs.append(lc_msg)
            if lang:
                prefs.append(lang)
    if not prefs:
        try:
            loc, _enc = locale.getlocale()
            if loc:
                prefs.append(loc)
        except Exception:
            pass
    return prefs


def resolve_locale(
    cli: Optional[str] = None,
    saved: Optional[str] = None,
    preferences: Optional[Sequence[str]] = None,
) -> str:
    """Resolve effective canonical locale: CLI > saved > OS/explicit preferences > ``en``."""
    for direct in (cli, saved):
        matched = match_locale_preference(direct)
        if matched is not None:
            return matched
    cand_list = list(preferences) if preferences is not None else detect_os_locales()
    for pref in cand_list:
        matched = match_locale_preference(pref)
        if matched is not None:
            return matched
    return "en"


def parse_accept_language(
    header: Optional[str],
    *,
    max_len: int = 512,
    max_items: int = 32,
) -> str:
    """Parse a bounded quality-weighted HTTP ``Accept-Language`` header into one supported tag."""
    if not isinstance(header, str) or not header.strip():
        return "en"
    bounded = header[:max_len]
    scored: List[Tuple[float, int, str]] = []
    for idx, raw_part in enumerate(bounded.split(",")[:max_items]):
        part = raw_part.strip()
        if not part:
            continue
        segs = [s.strip() for s in part.split(";")]
        lang_tok = segs[0]
        if not lang_tok or lang_tok == "*":
            continue
        q = 1.0
        bad_q = False
        for param in segs[1:]:
            if "=" not in param:
                continue
            pk, pv = param.split("=", 1)
            if pk.strip().lower() == "q":
                try:
                    q = float(pv.strip())
                except ValueError:
                    bad_q = True
                    break
                if q < 0.0 or q > 1.0:
                    bad_q = True
                    break
        if bad_q or q <= 0.0:
            continue
        scored.append((q, idx, lang_tok))
    scored.sort(key=lambda item: (-item[0], item[1]))
    for _q, _idx, lang_tok in scored:
        matched = match_locale_preference(lang_tok)
        if matched is not None:
            return matched
    return "en"


def load_catalog(
    tag: str,
    *,
    locales_dir: Optional[Path] = None,
) -> Mapping[str, str]:
    """Load and cache one immutable UTF-8 locale catalog for a validated tag."""
    canon = normalize_exact_locale(tag)
    if canon is None:
        raise ValueError(f"unsupported locale tag: {tag!r}")
    cache_key = (canon, str(locales_dir.resolve()) if locales_dir is not None else None)
    cached = _CATALOG_CACHE.get(cache_key)
    if cached is not None:
        return cached

    if locales_dir is not None:
        if locales_dir.is_symlink() or not locales_dir.is_dir():
            raise FileNotFoundError(f"locales directory missing or symlinked: {locales_dir}")
        target = locales_dir / f"{canon}.json"
        if target.is_symlink() or not target.is_file():
            raise FileNotFoundError(f"locale catalog missing or symlinked: {target}")
        raw_bytes = target.read_bytes()
    else:
        res = importlib.resources.files("maya_app").joinpath("locales", f"{canon}.json")
        raw_bytes = res.read_bytes()

    text = raw_bytes.decode("utf-8", errors="strict")
    parsed = json.loads(text, object_pairs_hook=_no_duplicate_pairs)
    if not isinstance(parsed, dict):
        raise ValueError(f"locale catalog {canon}.json must be a JSON object")
    clean: Dict[str, str] = {}
    for k, v in parsed.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise ValueError(f"locale catalog {canon}.json contains non-string entry at {k!r}")
        clean[k] = v
    frozen = MappingProxyType(clean)
    _CATALOG_CACHE[cache_key] = frozen
    return frozen


def plural_category(tag: str, count: int) -> str:
    """Return ``'one'`` or ``'other'`` for bounded integer counters across the 6 supported languages."""
    canon = normalize_exact_locale(tag) or "en"
    n = abs(int(count))
    if canon in ("ja", "zh-CN"):
        return "other"
    if canon == "pt-BR":
        return "one" if n in (0, 1) else "other"
    return "one" if n == 1 else "other"


def interpolate(template: str, values: Mapping[str, Any]) -> str:
    """Single-pass identifier-only ``{name}`` substitution (never evaluates attributes/indexes)."""
    if not values or "{" not in template:
        return template

    def _replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name in values and values[name] is not None:
            return str(values[name])
        return match.group(0)

    return _INTERP_RE.sub(_replace, template)


def format_number(tag: str, value: float | int, *, decimals: Optional[int] = None) -> str:
    """Format a number for human display using explicit locale separators without global locale mutation."""
    canon = normalize_exact_locale(tag) or "en"
    thousands_sep, decimal_sep = _NUMBER_CONVENTIONS.get(canon, (",", "."))
    if decimals is None and isinstance(value, int) and not isinstance(value, bool):
        raw = f"{value:,}"
        return raw.replace(",", thousands_sep)
    fval = float(value)
    if decimals is None:
        raw = f"{fval:,}"
    else:
        raw = f"{fval:,.{max(0, int(decimals))}f}"
    # Swap ',' and '.' in one safe pass via placeholder.
    return raw.replace(",", "\x00").replace(".", decimal_sep).replace("\x00", thousands_sep)


class Translator:
    """Per-run immutable translator with English fallback and safe single-pass substitution."""

    def __init__(
        self,
        tag: Optional[str] = None,
        *,
        locales_dir: Optional[Path] = None,
        fallback_catalog: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.tag: str = normalize_exact_locale(tag) or "en"
        self._locales_dir = locales_dir
        try:
            self._en: Mapping[str, str] = load_catalog("en", locales_dir=locales_dir)
        except Exception:
            self._en = MappingProxyType(dict(fallback_catalog or {}))
        if self.tag == "en":
            self._cat = self._en
        else:
            try:
                self._cat = load_catalog(self.tag, locales_dir=locales_dir)
            except Exception:
                self._cat = self._en

    def t(self, key: str, **values: Any) -> str:
        tmpl = self._cat.get(key)
        if tmpl is None:
            tmpl = self._en.get(key, key)
        return interpolate(tmpl, values)

    def plural(self, base: str, count: int, **values: Any) -> str:
        cat = plural_category(self.tag, count)
        merged = dict(values)
        merged.setdefault("count", format_number(self.tag, int(count)))
        key = f"{base}.{cat}"
        if key in self._cat or key in self._en:
            return self.t(key, **merged)
        return self.t(f"{base}.other", **merged)

    def format_number(self, value: float | int, *, decimals: Optional[int] = None) -> str:
        return format_number(self.tag, value, decimals=decimals)


def _ui_prefs_path(data_dir: Optional[Path] = None) -> Path:
    from .paths import resolve_paths

    paths = resolve_paths(data_dir=data_dir)
    return paths.config_dir / "ui_prefs.json"


def load_saved_locale_preference(data_dir: Optional[Path] = None) -> Optional[str]:
    """Load an explicitly saved interactive UI locale choice (or None if unset/unreadable)."""
    try:
        p = _ui_prefs_path(data_dir=data_dir)
        if p.is_symlink() or not p.is_file():
            return None
        doc = json.loads(p.read_bytes().decode("utf-8", errors="strict"))
        if isinstance(doc, dict):
            return normalize_exact_locale(doc.get("locale"))
    except Exception:
        return None
    return None


def save_locale_preference(tag: Optional[str], data_dir: Optional[Path] = None) -> None:
    """Persist an explicit interactive UI locale choice under per-user app settings."""
    p = _ui_prefs_path(data_dir=data_dir)
    if p.is_symlink():
        raise OSError(f"refusing symlink ui_prefs file: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    doc: Dict[str, Any] = {}
    if p.is_file():
        try:
            loaded = json.loads(p.read_bytes().decode("utf-8", errors="strict"))
            if isinstance(loaded, dict):
                doc = dict(loaded)
        except Exception:
            doc = {}
    if tag is None:
        doc.pop("locale", None)
    else:
        canon = normalize_exact_locale(tag)
        if canon is None:
            raise ValueError(f"unsupported locale tag: {tag!r}")
        doc["locale"] = canon
    tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def preparse_lang_arg(argv: Sequence[str]) -> Tuple[Optional[str], Optional[str]]:
    """Pre-parse optional ``--lang TAG`` / ``--lang=TAG`` before constructing localised argparse help.

    Returns ``(canonical_tag_or_None, invalid_raw_value_or_None)``.
    """
    args = list(argv)
    found: Optional[str] = None
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "--":
            break
        if tok == "--lang":
            if i + 1 >= len(args):
                return None, ""
            found = args[i + 1]
            i += 2
            continue
        if tok.startswith("--lang="):
            found = tok.split("=", 1)[1]
            i += 1
            continue
        i += 1
    if found is None:
        return None, None
    canon = normalize_exact_locale(found)
    if canon is None:
        return None, found
    return canon, None


def get_translator(
    *,
    cli: Optional[str] = None,
    data_dir: Optional[Path] = None,
    preferences: Optional[Sequence[str]] = None,
    locales_dir: Optional[Path] = None,
) -> Translator:
    """Resolve effective locale (CLI > saved > OS > en) and return a ``Translator``."""
    saved = None if cli else load_saved_locale_preference(data_dir=data_dir)
    tag = resolve_locale(cli=cli, saved=saved, preferences=preferences)
    return Translator(tag, locales_dir=locales_dir)


__all__ = [
    "LOCALE_AUTONYMS",
    "SUPPORTED_LOCALES",
    "Translator",
    "detect_os_locales",
    "format_number",
    "get_translator",
    "interpolate",
    "load_catalog",
    "load_saved_locale_preference",
    "match_locale_preference",
    "normalize_exact_locale",
    "parse_accept_language",
    "plural_category",
    "preparse_lang_arg",
    "resolve_locale",
    "save_locale_preference",
]
