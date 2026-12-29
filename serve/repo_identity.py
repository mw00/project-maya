"""Central repository identity and GitHub URL helpers for the updater and links.

Keeping the public GitHub numeric repository ID, canonical slug, and accepted
official aliases in one module lets updates follow an in-place repository rename
safely without trusting unrelated namespaces or modifying the user's git remote.
"""
from __future__ import annotations

import re
from typing import NamedTuple
from urllib.parse import urlsplit

REPO_ID = 1407997858
REPO_OWNER = "mw00"
REPO_SLUG = "mw00/project-maya"
OFFICIAL_SLUGS = ("mw00/project-maya", "mw00/MayaEngine")
INSTALL_DIR = "project-maya"

GITHUB_API_HOST = "api.github.com"
GITHUB_WEB_HOST = "github.com"

REPO_URL = f"https://github.com/{REPO_SLUG}"
ISSUES_URL = f"{REPO_URL}/issues"
REPO_ID_API_URL = f"https://api.github.com/repositories/{REPO_ID}"

_OFFICIAL_BY_LOWER = {slug.lower(): slug for slug in OFFICIAL_SLUGS}

_SLUG_RE = re.compile(r"^([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)$", re.ASCII)
_TAG_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$", re.ASCII)

_HTTPS_RE = re.compile(
    r"^https://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?/?$",
    re.ASCII | re.IGNORECASE,
)
_SSH_SCP_RE = re.compile(
    r"^git@github\.com:([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?/?$",
    re.ASCII | re.IGNORECASE,
)
_SSH_URL_RE = re.compile(
    r"^ssh://git@github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?/?$",
    re.ASCII | re.IGNORECASE,
)

_REPO_PATH_RE = re.compile(
    r"^/repos/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)$",
    re.ASCII,
)
_RELEASE_PATH_RE = re.compile(
    r"^/repos/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/releases/latest$",
    re.ASCII,
)
_PERCENT_BAD_RE = re.compile(r"%(?:2f|5c|2e)", re.ASCII | re.IGNORECASE)


class RepoIdentityError(ValueError):
    """Raised when a GitHub API URL or response fails repository verification."""


class GitHubRemote(NamedTuple):
    url: str
    transport: str          # "https", "ssh", or "ssh_url"
    slug: str               # "owner/name" as configured
    official: bool          # True only when slug matches OFFICIAL_SLUGS (case-insensitive ASCII)


def _valid_slug_parts(slug: str) -> bool:
    if not isinstance(slug, str) or not slug.isascii():
        return False
    m = _SLUG_RE.match(slug)
    if not m:
        return False
    owner, name = m.group(1), m.group(2)
    return owner not in (".", "..") and name not in (".", "..")


def canonical_official_slug(slug: str | None) -> str | None:
    """Return the canonical cased official slug if `slug` is in OFFICIAL_SLUGS, else None."""
    if not isinstance(slug, str) or not slug.isascii():
        return None
    return _OFFICIAL_BY_LOWER.get(slug.strip().lower())


def is_official_slug(slug: str | None) -> bool:
    """True when `slug` matches one of the accepted official repository slugs."""
    return canonical_official_slug(slug) is not None


def parse_github_remote(url: str | None) -> GitHubRemote | None:
    """Parse an exact GitHub HTTPS or SSH remote URL.

    Returns None for local paths, non-GitHub hosts, proxy/mirror URLs,
    plain HTTP, explicit ports, SSH host aliases, URLs with extra path
    segments, non-ASCII lookalikes, or embedded credentials.
    """
    raw = str(url or "").strip()
    if not raw or not raw.isascii():
        return None
    for transport, pattern in (
        ("https", _HTTPS_RE),
        ("ssh", _SSH_SCP_RE),
        ("ssh_url", _SSH_URL_RE),
    ):
        m = pattern.match(raw)
        if m:
            slug = m.group(1)
            if not _valid_slug_parts(slug):
                return None
            return GitHubRemote(raw, transport, slug, is_official_slug(slug))
    return None


def canonical_git_url(slug: str, transport: str) -> str:
    """Build a canonical GitHub clone/fetch URL preserving the user's transport."""
    canonical = canonical_official_slug(slug)
    if not canonical:
        raise RepoIdentityError(f"refusing non-official repository slug {slug!r}")
    if transport == "https":
        return f"https://github.com/{canonical}.git"
    if transport == "ssh":
        return f"git@github.com:{canonical}.git"
    if transport == "ssh_url":
        return f"ssh://git@github.com/{canonical}.git"
    raise ValueError(f"unsupported transport {transport!r}")


def check_github_api_url(
    url: str | None,
    *,
    kind: str | None = None,
    expected_repo: str | None = None,
) -> str | None:
    """Validate that a GitHub API URL is HTTPS on exact ASCII api.github.com with an expected path.

    Rejects missing URLs, non-ASCII characters, control characters, userinfo,
    non-default ports, queries, fragments, path traversal, and routes outside
    the expected repository resource.

    When `kind` is:
      - "repo_id": allows `/repositories/{REPO_ID}` or `/repos/{official_slug}`.
      - "official_release": allows `/repositories/{REPO_ID}/releases/latest` or
        `/repos/{official_slug}/releases/latest`.
      - "fork_release": allows only `/repos/{expected_repo}/releases/latest`.

    Returns the matched repository slug when the path is a `/repos/<slug>...`
    route, or None for numeric `/repositories/{REPO_ID}...` routes or generic checks.
    """
    if not isinstance(url, str) or not url:
        raise RepoIdentityError("missing API URL")
    if not url.isascii() or any(ord(c) <= 0x20 or ord(c) == 0x7F or c == "\\" for c in url):
        raise RepoIdentityError("disallowed characters in API URL")

    parts = urlsplit(url)
    if parts.scheme.lower() != "https":
        raise RepoIdentityError("disallowed API URL scheme")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise RepoIdentityError("disallowed credentials in API URL")
    if parts.netloc.endswith(":"):
        raise RepoIdentityError("disallowed port in API URL")
    try:
        port = parts.port
    except ValueError as e:
        raise RepoIdentityError("disallowed port in API URL") from e
    if port is not None and port != 443:
        raise RepoIdentityError("disallowed port in API URL")
    host = parts.hostname or ""
    if host.lower() != GITHUB_API_HOST:
        raise RepoIdentityError("disallowed API host")
    if parts.query or parts.fragment:
        raise RepoIdentityError("disallowed query or fragment in API URL")

    path = parts.path or ""
    if (
        not path.startswith("/")
        or "//" in path
        or _PERCENT_BAD_RE.search(path)
        or any(seg in (".", "..") for seg in path.split("/"))
    ):
        raise RepoIdentityError("disallowed API path")

    if kind is None:
        return None

    if kind == "repo_id":
        if path == f"/repositories/{REPO_ID}":
            return None
        m = _REPO_PATH_RE.match(path)
        if m:
            slug = canonical_official_slug(m.group(1))
            if slug:
                return slug
        raise RepoIdentityError("unexpected repository identity API path")

    if kind == "official_release":
        if path == f"/repositories/{REPO_ID}/releases/latest":
            return None
        m = _RELEASE_PATH_RE.match(path)
        if m:
            slug = canonical_official_slug(m.group(1))
            if slug:
                return slug
        raise RepoIdentityError("unexpected official release API path")

    if kind == "fork_release":
        if not expected_repo or not _valid_slug_parts(expected_repo):
            raise RepoIdentityError("invalid fork repository slug")
        m = _RELEASE_PATH_RE.match(path)
        if m and m.group(1).lower() == expected_repo.lower():
            return expected_repo
        raise RepoIdentityError("unexpected fork release API path")

    raise ValueError(f"unknown API URL validation kind {kind!r}")


def release_html_url(repo: str, tag: str, candidate: object = None) -> str:
    """Return a validated GitHub web release URL for `(repo, tag)`.

    Always produces `https://github.com/<repo>/releases/tag/<tag>` so an
    unexpected or hostile `html_url` in a release payload can never reach the
    dashboard.
    """
    if not _valid_slug_parts(repo):
        raise RepoIdentityError("invalid repository slug for release link")
    if not isinstance(tag, str) or not _TAG_RE.match(tag):
        raise ValueError("invalid release tag for release link")
    if candidate is not None and not isinstance(candidate, str):
        raise ValueError("release html_url is not a string")
    return f"https://{GITHUB_WEB_HOST}/{repo}/releases/tag/{tag}"


def verify_official_repo_payload(payload: object) -> str:
    """Validate a `/repositories/{REPO_ID}` payload and return its trusted `owner/name`."""
    if not isinstance(payload, dict):
        raise RepoIdentityError("repository response is not a JSON object")
    got_id = payload.get("id")
    if type(got_id) is not int or got_id != REPO_ID:
        raise RepoIdentityError(f"repository id mismatch (expected {REPO_ID})")
    full_name = payload.get("full_name")
    if not isinstance(full_name, str) or not _valid_slug_parts(full_name):
        raise RepoIdentityError("missing or invalid full_name")
    owner_part, _, _ = full_name.partition("/")
    if owner_part.lower() != REPO_OWNER.lower():
        raise RepoIdentityError("repository owner mismatch")
    owner_obj = payload.get("owner")
    if not isinstance(owner_obj, dict):
        raise RepoIdentityError("missing or invalid repository owner object")
    login = owner_obj.get("login")
    if not isinstance(login, str) or not login.isascii() or login.lower() != REPO_OWNER.lower():
        raise RepoIdentityError("repository owner login mismatch")
    if login.lower() != owner_part.lower():
        raise RepoIdentityError("repository owner does not match full_name")
    trusted = canonical_official_slug(full_name)
    if not trusted:
        raise RepoIdentityError("repository is not in the official allowlist")
    return trusted
