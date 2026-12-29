"""The dashboard's About > Updates: is a newer Project Maya release out, and updating this folder to it.

The check asks GitHub for the latest release of the repository this folder was cloned from (official clones resolve
the canonical repository by numeric GitHub ID; recognised GitHub forks check their own releases; archives and
custom remotes check official releases for display only) - only when the dashboard asks, at most every six hours
(MAYA_UPDATE_CHECK=0 turns it off).  Updating fetches the exact confirmed tag from the selected source, checks
ancestry, fast-forwards the git checkout, and exits with UPDATE_EXIT so maya.sh / START-MAYA.bat (maya.py) start
Maya again.  A folder that can't do that gets the reason and manual steps."""
from __future__ import annotations

import datetime
import email.utils
import http.client
import json
import os
import re
import secrets
import ssl
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import NamedTuple

from serve.repo_identity import (
    GitHubRemote,
    REPO_ID_API_URL,
    REPO_SLUG,
    REPO_URL,
    RepoIdentityError,
    canonical_git_url,
    check_github_api_url,
    parse_github_remote,
    release_html_url,
    verify_official_repo_payload,
)

ROOT = Path(__file__).resolve().parents[1]
REPO = REPO_SLUG
UPDATE_EXIT = 75                    # the server's exit code that tells maya.py: updated, start again (EX_TEMPFAIL)
RESTART_EXIT = 76                   # ... the dashboard saved a new port: start again with the saved config
SUPERVISED = "MAYA_RESTART_ON_UPDATE"   # set by maya.py for the server it starts: it starts it again after an update
CHECK_EVERY = 6 * 3600
RETRY_AFTER = 10 * 60               # GitHub not reached: ask again after this
REQUEST_TIMEOUT = 8.0               # per-request socket timeout (seconds)
CHECK_DEADLINE = 15.0               # overall deadline across both API calls and redirects (seconds)
MAX_RESPONSE_BYTES = 512 * 1024     # cap API response bodies (real payloads are a few KiB)
MAX_ERROR_SNIPPET = 8192            # cap error body read when inspecting 403 rate-limit details
MAX_REDIRECTS = 5
TAG = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$", re.ASCII)

_UNSET = object()


class _PayloadError(ValueError):
    """Raised when GitHub returns malformed, oversized, or wrong-typed JSON."""


class UpdateOffer(NamedTuple):
    token: str                 # unique binding token for this verified check result
    version: str               # release version without leading "v"
    tag: str                   # validated release tag (e.g. "v1.2.35")
    repo: str                  # GitHub "owner/name" whose release was checked
    source_kind: str           # "official", "fork", "custom", "missing_origin", or "archive"
    verified_repo: str | None  # canonical official slug verified via REPO_ID_API_URL, else None
    origin_url: str | None     # effective origin URL observed when the offer was created
    transport: str | None      # "https", "ssh", "ssh_url", or None
    fetch_target: str | None   # "origin", canonical_git_url(...), or None when manual-only
    checked: float             # epoch timestamp of successful check
    expires: float             # epoch timestamp after which this offer must be refreshed


def vtuple(v):
    m = TAG.match(str(v or "").strip())
    return tuple(int(x) for x in m.groups()) if m else None


def git(root, *args, timeout=60):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=timeout,
                          stdin=subprocess.DEVNULL)


def last_line(text: str) -> str:
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    return lines[-1] if lines else "no output"


def origin_url(root=ROOT) -> str | None:
    """Effective URL of git's `origin` remote, or None when missing/unreadable."""
    try:
        r = git(root, "remote", "get-url", "origin", timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    url = r.stdout.strip()
    return url if r.returncode == 0 and url else None


def origin_remote(root=ROOT) -> GitHubRemote | None:
    """Parsed exact GitHub HTTPS/SSH remote for `origin`, or None for custom/local/missing remotes."""
    return parse_github_remote(origin_url(root))


def origin_repo(root=ROOT) -> str:
    """owner/name of the GitHub repository this folder was cloned from (a fork checks its own releases)."""
    remote = origin_remote(root)
    return remote.slug if remote else REPO


def summary(notes: str) -> str:
    """A release's first sentence (the notes open with one bold summary sentence)."""
    if not isinstance(notes, str):
        return ""
    for ln in notes.splitlines():
        ln = ln.strip()
        if ln and not ln.startswith("#"):
            return re.sub(r"[*_`]", "", ln)[:300]
    return ""


def _parse_retry_after(headers, now: float, *, use_reset: bool = False) -> float | None:
    """Parse Retry-After (seconds or HTTP-date) or X-RateLimit-Reset into a clamped delay in seconds."""
    if not headers:
        return None
    raw = headers.get("Retry-After")
    delay = None
    if raw is not None:
        text = str(raw).strip()
        if re.fullmatch(r"\d+", text):
            delay = float(int(text))
        else:
            try:
                dt = email.utils.parsedate_to_datetime(text)
            except (TypeError, ValueError):
                dt = None
            if dt is not None:
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=datetime.timezone.utc)
                delay = dt.timestamp() - now
    if delay is None and use_reset:
        reset_raw = headers.get("X-RateLimit-Reset")
        if reset_raw is not None:
            text = str(reset_raw).strip()
            if re.fullmatch(r"\d+", text):
                delay = float(int(text)) - now
    if delay is None or delay <= 0:
        return None
    return min(max(delay, 1.0), float(CHECK_EVERY))


def _read_bounded(resp, max_bytes: int, deadline: float) -> bytes:
    """Read a response body up to `max_bytes` before `deadline`."""
    chunks = []
    total = 0
    while True:
        if time.monotonic() > deadline:
            raise TimeoutError("GitHub response timed out")
        want = min(16384, max_bytes - total + 1)
        chunk = resp.read(want)
        if not chunk:
            break
        if not isinstance(chunk, (bytes, bytearray)):
            raise _PayloadError("GitHub response body was not bytes")
        total += len(chunk)
        if total > max_bytes:
            raise _PayloadError(f"GitHub response exceeded {max_bytes} bytes")
        chunks.append(bytes(chunk))
    return b"".join(chunks)


def _error_snippet(err: urllib.error.HTTPError) -> str:
    try:
        raw = err.read(MAX_ERROR_SNIPPET)
        if isinstance(raw, (bytes, bytearray)):
            return raw.decode("utf-8", errors="replace")
    except (OSError, http.client.HTTPException, ValueError):
        pass
    return ""


class _GitHubAPIRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validate every redirect hop BEFORE connecting, with relative resolution, loop check, and hop cap."""

    def __init__(self, validate_url, deadline: float, initial_url: str, headers: dict[str, str],
                 max_redirects: int = MAX_REDIRECTS):
        self.validate_url = validate_url
        self.deadline = deadline
        self.max_redirects = max_redirects
        self.safe_headers = dict(headers)
        self.seen = {self._seen_key(initial_url)}
        self.hops = 0

    @staticmethod
    def _seen_key(url: str) -> tuple[str, str, str]:
        p = urllib.parse.urlsplit(url)
        return (p.scheme.lower(), (p.hostname or "").lower(), p.path)

    def http_error_302(self, req, fp, code, msg, headers):
        try:
            location = headers.get("location") or headers.get("uri")
            if not location or not isinstance(location, str):
                raise RepoIdentityError("API redirect missing Location header")
            if any(ord(c) < 0x20 or ord(c) == 0x7F for c in location):
                raise RepoIdentityError("API redirect contains control characters")
            target = urllib.parse.urljoin(req.full_url, location.strip())
            key = self._seen_key(target)
            if key in self.seen:
                raise RepoIdentityError("API redirect loop detected")
            self.hops += 1
            if self.hops > self.max_redirects:
                raise RepoIdentityError("too many API redirects")
            # Validate BEFORE issuing any request to the redirect destination.
            self.validate_url(target)
            self.seen.add(key)
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("GitHub request timed out")
            new_req = urllib.request.Request(target, headers=dict(self.safe_headers), method="GET")
        finally:
            if fp is not None:
                try:
                    fp.close()
                except OSError:
                    pass
        return self.parent.open(new_req, timeout=min(REQUEST_TIMEOUT, remaining))

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


class Updater:
    def __init__(self, current: str | None, root: Path = ROOT):
        self.current = current
        self.root = Path(root)
        self.lock = threading.Lock()       # one check or one update at a time
        self.latest = None                 # {"version", "tag", "url", "summary", "published", "repo"}
        self.checked = 0.0
        self.next_check = 0.0
        self.rate_limited_until = 0.0
        self.error = None
        self.state = None                  # {"state": "updating" | "failed", "to", "started", "error"}
        self.thread = None
        self.held = {}                     # tag -> this checkout already holds that release (asked of git once)
        self.verified_repo = None          # trusted official owner/name verified via REPO_ID_API_URL
        self.identity_error = False
        self._offer: UpdateOffer | None = None
        self._cached_origin_url = _UNSET

    # ---------------------------------------------------------------- origin caching
    def _get_origin_url(self, refresh: bool = False) -> str | None:
        if not (self.root / ".git").exists():
            self._cached_origin_url = None
            return None
        if refresh or self._cached_origin_url is _UNSET:
            self._cached_origin_url = origin_url(self.root)
        return self._cached_origin_url

    def _get_origin_remote(self, refresh: bool = False) -> GitHubRemote | None:
        return parse_github_remote(self._get_origin_url(refresh=refresh))

    # ---------------------------------------------------------------- is there a newer release
    def enabled(self) -> bool:
        return os.environ.get("MAYA_UPDATE_CHECK", "1") != "0"

    def _is_fresh(self, now: float | None = None) -> bool:
        if self._offer is None or self.error is not None or self.checked <= 0:
            return False
        t = time.time() if now is None else now
        return t < self._offer.expires

    def check(self, force: bool = False) -> dict:
        if self.enabled():
            now = time.time()
            if now >= self.rate_limited_until and (force or now >= self.next_check):
                with self.lock:
                    now = time.time()
                    if now >= self.rate_limited_until and (force or now >= self.next_check):
                        self._fetch_latest()
        return self.info()

    def _transport_handlers(self):
        """HTTPS-only transport handlers retaining default certificate and hostname verification."""
        return (
            urllib.request.ProxyHandler(),
            urllib.request.HTTPSHandler(context=ssl.create_default_context()),
        )

    def _build_opener(self, redirect_handler: _GitHubAPIRedirectHandler) -> urllib.request.OpenerDirector:
        opener = urllib.request.OpenerDirector()
        for handler in self._transport_handlers():
            opener.add_handler(handler)
        opener.add_handler(redirect_handler)
        opener.add_handler(urllib.request.HTTPErrorProcessor())
        opener.add_handler(urllib.request.HTTPDefaultErrorHandler())
        return opener

    def _get_json(self, url: str, *, kind: str, deadline: float, expected_repo: str | None = None):
        def validate(candidate: str):
            return check_github_api_url(candidate, kind=kind, expected_repo=expected_repo)

        validate(url)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("GitHub request timed out")
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": f"project-maya/{self.current or '?'}",
        }
        req = urllib.request.Request(url, headers=headers, method="GET")
        redirect_handler = _GitHubAPIRedirectHandler(validate, deadline, url, headers, max_redirects=MAX_REDIRECTS)
        opener = self._build_opener(redirect_handler)
        with opener.open(req, timeout=min(REQUEST_TIMEOUT, remaining)) as r:
            geturl = getattr(r, "geturl", None)
            final_url = geturl() if callable(geturl) else url
            final_slug = validate(final_url)
            raw = _read_bounded(r, MAX_RESPONSE_BYTES, deadline)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as e:
            raise _PayloadError("response was not valid UTF-8") from e
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise _PayloadError("response was not valid JSON") from e
        return data, final_slug

    def _resolve_official_repo(self, deadline: float) -> str:
        payload, final_slug = self._get_json(REPO_ID_API_URL, kind="repo_id", deadline=deadline)
        trusted = verify_official_repo_payload(payload)
        if final_slug is not None and final_slug.lower() != trusted.lower():
            raise RepoIdentityError("repository API redirect slug did not match verified repository")
        return trusted

    def _invalidate_offer(self):
        self.latest = None
        self.verified_repo = None
        self._offer = None

    def _fetch_latest(self):
        # Always invalidate update eligibility before starting a refresh.
        self._invalidate_offer()
        has_git = (self.root / ".git").exists()
        eff_origin = self._get_origin_url(refresh=True) if has_git else None
        remote = parse_github_remote(eff_origin) if eff_origin else None
        deadline = time.monotonic() + CHECK_DEADLINE

        if not has_git:
            source_kind = "archive"
        elif eff_origin is None:
            source_kind = "missing_origin"
        elif remote is None:
            source_kind = "custom"
        elif not remote.official:
            source_kind = "fork"
        else:
            source_kind = "official"

        try:
            if source_kind == "fork":
                repo = remote.slug
                verified_official = None
                rel, _ = self._get_json(
                    f"https://api.github.com/repos/{repo}/releases/latest",
                    kind="fork_release",
                    expected_repo=repo,
                    deadline=deadline,
                )
            else:
                repo = self._resolve_official_repo(deadline)
                verified_official = repo
                rel, final_slug = self._get_json(
                    f"https://api.github.com/repos/{repo}/releases/latest",
                    kind="official_release",
                    expected_repo=repo,
                    deadline=deadline,
                )
                if final_slug is not None and final_slug.lower() != repo.lower():
                    # Re-resolve and compare repository identity if the release route changed slug.
                    reverified = self._resolve_official_repo(deadline)
                    if reverified.lower() != final_slug.lower():
                        raise RepoIdentityError("release redirect slug did not match re-verified repository")
                    repo = reverified
                    verified_official = reverified

            if not isinstance(rel, dict):
                raise _PayloadError("the latest release response is not a JSON object")
            tag = rel.get("tag_name")
            if not isinstance(tag, str) or not vtuple(tag):
                raise _PayloadError("the latest release tag is missing or not a version")
            body = rel.get("body")
            if body is not None and not isinstance(body, str):
                raise _PayloadError("the latest release body is not text")
            published = rel.get("published_at")
            if published is not None and not isinstance(published, str):
                raise _PayloadError("the latest release published_at is not text")
            try:
                safe_url = release_html_url(repo, tag, rel.get("html_url"))
            except ValueError as e:
                raise _PayloadError(str(e)) from e

            if source_kind == "official":
                transport = remote.transport
                if remote.slug.lower() != verified_official.lower():
                    fetch_target = canonical_git_url(verified_official, transport)
                else:
                    fetch_target = "origin"
            elif source_kind == "fork":
                transport = remote.transport
                fetch_target = "origin"
            else:
                transport = None
                fetch_target = None

            now = time.time()
            version = tag.lstrip("v")
            self.verified_repo = verified_official
            self.identity_error = False
            self.rate_limited_until = 0.0
            self.latest = {
                "version": version,
                "tag": tag,
                "url": safe_url,
                "summary": summary(body or ""),
                "published": published,
                "repo": repo,
            }
            self._offer = UpdateOffer(
                token=secrets.token_hex(16),
                version=version,
                tag=tag,
                repo=repo,
                source_kind=source_kind,
                verified_repo=verified_official,
                origin_url=eff_origin,
                transport=transport,
                fetch_target=fetch_target,
                checked=now,
                expires=now + CHECK_EVERY,
            )
            self.error = None
            self.checked = now
            self.next_check = now + CHECK_EVERY
        except RepoIdentityError as e:
            self._invalidate_offer()
            self.identity_error = True
            self.error = (
                f"Repository identity check failed ({e}); automatic updates are paused — "
                f"verify the official GitHub repository ({REPO_URL}) and update manually"
            )
            self.next_check = time.time() + RETRY_AFTER
        except urllib.error.HTTPError as e:
            self._invalidate_offer()
            self.identity_error = False
            now = time.time()
            hdrs = getattr(e, "headers", None)
            remaining = hdrs.get("X-RateLimit-Remaining") if hdrs else None
            has_retry_after = bool(hdrs and hdrs.get("Retry-After"))
            snippet = _error_snippet(e) if e.code == 403 else ""
            is_rate_limit = (
                e.code == 429
                or (
                    e.code == 403
                    and (str(remaining) == "0" or has_retry_after or "rate limit" in snippet.lower())
                )
            )
            if is_rate_limit:
                delay = _parse_retry_after(hdrs, now, use_reset=True) or float(RETRY_AFTER)
                self.error = f"GitHub rate limit reached (HTTP {e.code}); try again later"
                self.rate_limited_until = now + delay
                self.next_check = now + delay
            else:
                delay = _parse_retry_after(hdrs, now, use_reset=False) or float(RETRY_AFTER)
                self.error = f"GitHub could not be reached (HTTP {e.code}: {e.reason})"
                self.next_check = now + delay
            try:
                e.close()
            except OSError:
                pass
        except _PayloadError as e:
            self._invalidate_offer()
            self.identity_error = False
            self.error = f"GitHub returned an unexpected response ({e})"
            self.next_check = time.time() + RETRY_AFTER
        except (OSError, http.client.HTTPException) as e:
            self._invalidate_offer()
            self.identity_error = False
            reason = getattr(e, "reason", None) or str(e) or e.__class__.__name__
            self.error = f"GitHub could not be reached ({reason})"
            self.next_check = time.time() + RETRY_AFTER

    def holds(self, tag: str) -> bool:
        """This checkout is already at the release `tag` or past it (the tag's commit is in HEAD's history).  A release
        whose VERSION file was left at the one before (v1.1.86's) would else be offered again after every update, each
        one a model reload.  No git, no such tag here yet, a shallow clone without it: False, and VERSION decides."""
        if tag not in self.held:
            try:
                ok = ((self.root / ".git").exists() and bool(vtuple(tag))
                      and git(self.root, "merge-base", "--is-ancestor", f"refs/tags/{tag}", "HEAD",
                              timeout=20).returncode == 0)
            except (OSError, subprocess.SubprocessError):
                ok = False
            self.held[tag] = ok
        return self.held[tag]

    def newer(self) -> bool:
        if not self.enabled() or self.error is not None or not self.latest:
            return False
        cur, new = vtuple(self.current), vtuple(self.latest.get("version"))
        return bool(cur and new and new > cur) and not self.holds(self.latest.get("tag") or "")

    # ---------------------------------------------------------------- can this folder update itself
    def blocker(self, *, refresh_origin: bool = False) -> str | None:
        """Why this install can't update itself from the page (None: it can)."""
        if not self.enabled():
            return "update checks are turned off (MAYA_UPDATE_CHECK=0)"
        if not os.environ.get(SUPERVISED):
            return "this server was not started by ./setup.sh or START-MAYA.bat, which start it again after an update"
        if not (self.root / ".git").exists():
            return "this folder is not a git checkout (it was downloaded as an archive)"
        try:
            r = git(self.root, "status", "--porcelain", "--untracked-files=no", timeout=20)
        except (OSError, subprocess.SubprocessError):
            return "git is not installed"
        if r.returncode != 0:
            return f"git can't read this folder ({last_line(r.stderr)})"
        if r.stdout.strip():
            return "files in this folder were changed by hand (git status lists them)"
        eff_origin = self._get_origin_url(refresh=refresh_origin)
        if eff_origin is None:
            return "this git folder has no 'origin' remote configured"
        if parse_github_remote(eff_origin) is None:
            return ("this folder's 'origin' remote is a custom or non-standard URL, "
                    "so Maya can't verify it matches the checked release")
        return None

    def _offer_dict(self) -> dict | None:
        offer = self._offer
        if offer is None or not self._is_fresh():
            return None
        return {
            "version": offer.version,
            "tag": offer.tag,
            "repo": offer.repo,
            "source_kind": offer.source_kind,
            "transport": offer.transport,
            "verified": offer.verified_repo is not None,
            "verified_repo": offer.verified_repo,
            "checked": offer.checked,
            "token": offer.token,
        }

    def info(self) -> dict:
        enabled = self.enabled()
        fresh = enabled and self._is_fresh()
        newer = fresh and self.newer()
        why = self.blocker(refresh_origin=False) if newer else None
        state = dict(self.state) if self.state else None
        eff_origin = self._get_origin_url(refresh=False) if (self.root / ".git").exists() else None
        if self.identity_error:
            by_hand = f"verify the official GitHub repository ({REPO_URL}) before updating manually"
        elif (self.root / ".git").exists():
            if eff_origin is None:
                by_hand = "configure the 'origin' git remote or download the new release from GitHub into a new folder"
            elif parse_github_remote(eff_origin) is None:
                by_hand = "update this custom remote by hand (git pull), then start Maya again (./setup.sh or START-MAYA.bat)"
            else:
                by_hand = "git pull, then start Maya again (./setup.sh or START-MAYA.bat)"
        else:
            by_hand = "download the new release from GitHub into a new folder"
        can_update = bool(newer and fresh and why is None and self._offer and self._offer.fetch_target)
        return {
            "current": self.current,
            "enabled": enabled,
            "latest": self.latest if fresh else None,
            "newer": newer,
            "checked": self.checked or None,
            "error": self.error,
            "identity_error": self.identity_error,
            "can_update": can_update,
            "blocker": why,
            "state": state,
            "by_hand": by_hand,
            "offer": self._offer_dict() if can_update else None,
        }

    def busy(self) -> bool:
        return bool(self.state) and self.state.get("state") == "updating"

    def _fetch_target(self) -> str | None:
        """Selected git fetch target bound to the active verified offer, or None if manual-only."""
        return self._offer.fetch_target if self._offer is not None else None

    def _validate_confirmation(self, offer: UpdateOffer, expected: object):
        if not isinstance(expected, dict):
            raise ValueError("update confirmation is missing; refresh and try again")
        if expected.get("version") != offer.version:
            raise ValueError("the update version changed since confirmation; check for updates again")
        if "tag" in expected and expected.get("tag") != offer.tag:
            raise ValueError("the update tag changed since confirmation; check for updates again")
        if expected.get("repo") != offer.repo:
            raise ValueError("the update source repository changed since confirmation; check for updates again")
        if expected.get("transport") != offer.transport:
            raise ValueError("the update transport changed since confirmation; check for updates again")
        want_verified = offer.verified_repo is not None
        if expected.get("verified") is not want_verified:
            raise ValueError("the update verification state changed since confirmation; check for updates again")
        if expected.get("verified_repo") != offer.verified_repo:
            raise ValueError("the verified repository changed since confirmation; check for updates again")
        if expected.get("token") != offer.token:
            raise ValueError("the update offer changed since confirmation; check for updates again")

    # ---------------------------------------------------------------- the update itself
    def start(self, svc, expected: dict | None = None) -> dict:
        """Update to the confirmed release offer on a thread (after the request in flight; new requests get 503)."""
        with self.lock:                                 # two clicks: one update
            if not self.enabled():
                raise ValueError("update checks are turned off (MAYA_UPDATE_CHECK=0)")
            if self.error is not None:
                raise ValueError(f"cannot update after a failed check: {self.error}")
            offer = self._offer
            if offer is None or not self._is_fresh():
                raise ValueError("the update offer has expired; check for updates again")
            if not self.newer():
                raise ValueError("this is the latest version")
            if self.busy():
                raise ValueError("an update is already running")
            self._validate_confirmation(offer, expected)
            live_origin = self._get_origin_url(refresh=True)
            if live_origin != offer.origin_url:
                self._invalidate_offer()
                raise ValueError("the git 'origin' remote changed since the last update check; check for updates again")
            why = self.blocker(refresh_origin=True)
            if why:
                raise ValueError(f"Maya can't update itself here: {why}")
            if not offer.fetch_target:
                raise ValueError("Maya can't update itself from this remote; update by hand")
            self.state = {"state": "updating", "to": offer.version, "started": time.time(), "error": None}
            self.thread = threading.Thread(target=self._update, args=(svc, offer), daemon=True)
            self.thread.start()
            return dict(self.state)

    def _update(self, svc, offer: UpdateOffer):
        tag = offer.tag
        target = offer.fetch_target
        with svc.fifo:                                  # the request in flight finishes first
            print(f"[maya] updating Project Maya to {tag} ...", flush=True)
            before = None
            try:
                if not self.enabled():
                    raise RuntimeError("update checks were turned off while waiting; update cancelled")
                if time.time() >= offer.expires:
                    raise RuntimeError("the update offer expired while waiting; check for updates again")
                with self.lock:
                    if self._offer is None or self._offer.token != offer.token:
                        raise RuntimeError("the update offer changed while waiting; check for updates again")
                live_origin = self._get_origin_url(refresh=True)
                if live_origin != offer.origin_url:
                    raise RuntimeError("the git 'origin' remote changed while waiting; update cancelled")
                why = self.blocker(refresh_origin=True)
                if why:
                    raise RuntimeError(f"Maya can't update itself here: {why}")
                if not target:
                    raise RuntimeError("no verified fetch source for this update")

                head_r = git(self.root, "rev-parse", "--verify", "HEAD", timeout=20)
                if head_r.returncode != 0 or not head_r.stdout.strip():
                    raise RuntimeError(f"git can't read HEAD ({last_line(head_r.stderr)})")
                before = head_r.stdout.strip()

                local_tag_r = git(self.root, "rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}", timeout=20)
                local_tag_commit = local_tag_r.stdout.strip() if local_tag_r.returncode == 0 else None

                # Fetch ONLY the exact requested tag from the selected source (never unrelated tags).
                r = git(self.root, "fetch", "--no-tags", target, f"refs/tags/{tag}", timeout=600)
                if r.returncode != 0:
                    raise RuntimeError(f"git fetch failed for {tag}: {last_line(r.stderr)}")

                fetched_r = git(self.root, "rev-parse", "--verify", "FETCH_HEAD^{commit}", timeout=20)
                if fetched_r.returncode != 0 or not fetched_r.stdout.strip():
                    raise RuntimeError(f"fetched {tag} did not resolve to a commit")
                target_commit = fetched_r.stdout.strip()

                if local_tag_commit is not None and local_tag_commit != target_commit:
                    raise RuntimeError(
                        f"local tag {tag} points to a different commit than the update source; "
                        "resolve the conflicting tag by hand"
                    )

                already = git(self.root, "merge-base", "--is-ancestor", target_commit, before, timeout=20)
                if already.returncode == 0:
                    raise RuntimeError(f"this folder already holds {tag}")

                anc = git(self.root, "merge-base", "--is-ancestor", before, target_commit, timeout=20)
                if anc.returncode != 0:
                    raise RuntimeError(
                        f"this folder can't move straight to {tag} (history diverged); "
                        "update it by hand: git pull"
                    )

                r = git(self.root, "merge", "--ff-only", target_commit, timeout=120)
                if r.returncode != 0:
                    raise RuntimeError(
                        f"this folder can't move straight to {tag} ({last_line(r.stderr)}); "
                        "update it by hand: git pull"
                    )

                # Record refs/tags/<tag> when absent so holds(tag) recognises this release after restart.
                if local_tag_commit is None:
                    git(self.root, "update-ref", f"refs/tags/{tag}", target_commit, "", timeout=20)
            except (OSError, subprocess.SubprocessError, RuntimeError) as e:
                err = str(e)
                print(f"[maya] the update did not happen: {err}", flush=True)
                with self.lock:
                    self.state.update(state="failed", error=err, ended=time.time())
                return
            print(f"[maya] updated the files {before[:9] if before else ''} -> {tag}; Maya starts again (maya.py "
                  "compiles what changed in the engine, then loads the model) ...", flush=True)
            svc.close_for_restart()
            os._exit(UPDATE_EXIT)
