# SPDX-License-Identifier: MIT
"""Central public repository identity, alias canonicalisation, and per-hop URL policy.

Binds the public GitHub repository numeric ID ``1407997858`` strictly to the two
official public slugs ``("mw00/MayaEngine", "mw00/project-maya")``. Any non-official
or development repository slug is strictly rejected for public release delivery.
"""

from __future__ import annotations

import re
import urllib.parse
from typing import Any, Callable, Dict, Iterable, Mapping, NamedTuple, Optional, Sequence, Tuple

PUBLIC_REPO_ID: int = 1407997858
REPO_OWNER: str = "mw00"
CANONICAL_REPO_SLUG: str = "mw00/MayaEngine"
LEGACY_REPO_SLUG: str = "mw00/project-maya"
OFFICIAL_REPO_SLUGS: Tuple[str, ...] = (CANONICAL_REPO_SLUG, LEGACY_REPO_SLUG)

# Positive public allowlist only: private repository names are never embedded here.
PRIVATE_DEV_SLUGS: Tuple[str, ...] = ()

GITHUB_API_HOST: str = "api.github.com"
GITHUB_WEB_HOST: str = "github.com"
GITHUB_RAW_HOST: str = "raw.githubusercontent.com"
ALLOWED_RELEASE_CDN_HOSTS: Tuple[str, ...] = (
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
    "github-releases.githubusercontent.com",
    "codeload.github.com",
    "raw.githubusercontent.com",
)
ALLOWED_OFFICIAL_HOSTS: Tuple[str, ...] = (
    GITHUB_API_HOST,
    GITHUB_WEB_HOST,
    *ALLOWED_RELEASE_CDN_HOSTS,
)

REPO_ID_API_URL: str = f"https://{GITHUB_API_HOST}/repositories/{PUBLIC_REPO_ID}"
OFFICIAL_RELEASES_API_URL: str = f"{REPO_ID_API_URL}/releases/latest"
CANONICAL_REPO_URL: str = f"https://{GITHUB_WEB_HOST}/{CANONICAL_REPO_SLUG}"
LEGACY_V1248_RELEASE_URL: str = f"https://{GITHUB_WEB_HOST}/{CANONICAL_REPO_SLUG}/releases/tag/v1.2.48"
LEGACY_V1245_RELEASE_URL: str = LEGACY_V1248_RELEASE_URL

# Pinned production release signing trust root map (key_id -> 64-hex Ed25519 pubkey).
# Release engineering rotates/adds pinned keys here before publishing v2.0.0 assets.
# Tests and local staging may supply explicit override public keys via API arguments.
PINNED_RELEASE_PUBLIC_KEYS: Mapping[str, str] = {
    "maya-v2-release-2026": "72f6e5bd817d9c80f2659b7775f09500a6bdd51f2d97209d4689dc3c844d9cae",
}

_OFFICIAL_BY_LOWER: Dict[str, str] = {slug.lower(): slug for slug in OFFICIAL_REPO_SLUGS}
_PRIVATE_DEV_LOWER = frozenset(slug.lower() for slug in PRIVATE_DEV_SLUGS)
_ALLOWED_CDN_SET = frozenset(h.lower() for h in ALLOWED_RELEASE_CDN_HOSTS)
_ALLOWED_OFFICIAL_HOST_SET = frozenset(h.lower() for h in ALLOWED_OFFICIAL_HOSTS)
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

_SLUG_RE = re.compile(r"^([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)$", re.ASCII)
_HTTPS_REMOTE_RE = re.compile(
    r"^https://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?/?$",
    re.ASCII | re.IGNORECASE,
)
_SSH_SCP_REMOTE_RE = re.compile(
    r"^git@github\.com:([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?/?$",
    re.ASCII | re.IGNORECASE,
)
_SSH_URL_REMOTE_RE = re.compile(
    r"^ssh://git@github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?/?$",
    re.ASCII | re.IGNORECASE,
)
_PERCENT_BAD_RE = re.compile(r"%(?:2f|5c|2e)", re.ASCII | re.IGNORECASE)
_REPO_API_PATH_RE = re.compile(r"^/repos/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)(?:/.*)?$", re.ASCII)
_REPO_WEB_PATH_RE = re.compile(r"^/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)(?:/.*)?$", re.ASCII)


class RepoIdentityError(ValueError):
    """Raised when a repository slug, numeric ID, API payload, or redirect URL fails validation."""


class GitHubRemote(NamedTuple):
    url: str
    transport: str
    slug: str
    canonical_slug: Optional[str]
    official: bool


def _valid_slug_syntax(slug: Any) -> bool:
    if not isinstance(slug, str) or not slug.isascii():
        return False
    m = _SLUG_RE.match(slug)
    if not m:
        return False
    owner, name = m.group(1), m.group(2)
    return owner not in (".", "..") and name not in (".", "..")


def validate_repo_slug_syntax(slug: Any) -> str:
    """Validate basic ASCII ``owner/repo`` syntax without accepting non-official repos."""
    if not isinstance(slug, str):
        raise RepoIdentityError(f"invalid GitHub repo slug: {slug!r}")
    cleaned = slug.strip()
    if not _valid_slug_syntax(cleaned) or ".." in cleaned:
        raise RepoIdentityError(f"malformed GitHub repo slug: {slug!r}")
    return cleaned


def is_private_dev_slug(slug: Optional[str]) -> bool:
    """Return True if ``slug`` refers to a private development repository."""
    if not isinstance(slug, str) or not slug.isascii():
        return False
    low = slug.strip().lower()
    if low in _PRIVATE_DEV_LOWER:
        return True
    owner, sep, name = low.partition("/")
    if sep and (name.endswith("-dev") or "-dev-" in name or name.endswith("_dev")):
        return True
    return False


def canonical_official_slug(slug: Optional[str]) -> Optional[str]:
    """Return the exact cased official alias if ``slug`` is in ``OFFICIAL_REPO_SLUGS``, else None."""
    if not isinstance(slug, str) or not slug.isascii():
        return None
    cleaned = slug.strip()
    if is_private_dev_slug(cleaned):
        return None
    return _OFFICIAL_BY_LOWER.get(cleaned.lower())


def is_official_slug(slug: Optional[str]) -> bool:
    """Return True only when ``slug`` matches an approved official public alias."""
    return canonical_official_slug(slug) is not None


def require_official_slug(slug: Any) -> str:
    """Validate that ``slug`` is one of the approved official public aliases."""
    cleaned = validate_repo_slug_syntax(slug)
    if is_private_dev_slug(cleaned):
        raise RepoIdentityError(
            f"private development repository {cleaned!r} is strictly forbidden as a public release source"
        )
    matched = canonical_official_slug(cleaned)
    if matched is None:
        raise RepoIdentityError(
            f"repository {cleaned!r} is not an official public Maya repository "
            f"(allowed: {', '.join(OFFICIAL_REPO_SLUGS)})"
        )
    return matched


def are_equivalent_official_slugs(a: Any, b: Any) -> bool:
    """Return True when both ``a`` and ``b`` are official aliases bound to ``PUBLIC_REPO_ID``."""
    return is_official_slug(a) and is_official_slug(b)


def parse_github_remote(url: Optional[str]) -> Optional[GitHubRemote]:
    """Parse an exact GitHub HTTPS or SSH remote URL."""
    raw = str(url or "").strip()
    if not raw or not raw.isascii():
        return None
    for transport, pattern in (
        ("https", _HTTPS_REMOTE_RE),
        ("ssh", _SSH_SCP_REMOTE_RE),
        ("ssh_url", _SSH_URL_REMOTE_RE),
    ):
        m = pattern.match(raw)
        if m:
            slug = m.group(1)
            if not _valid_slug_syntax(slug):
                return None
            matched = canonical_official_slug(slug)
            return GitHubRemote(
                url=raw,
                transport=transport,
                slug=slug,
                canonical_slug=CANONICAL_REPO_SLUG if matched is not None else None,
                official=matched is not None,
            )
    return None


def verify_official_repo_payload(payload: Any) -> Dict[str, Any]:
    """Verify a GitHub ``/repositories/1407997858`` API payload and return canonical identity info."""
    if not isinstance(payload, Mapping):
        raise RepoIdentityError("repository API payload must be a JSON object")
    got_id = payload.get("id")
    if type(got_id) is not int or got_id != PUBLIC_REPO_ID:
        raise RepoIdentityError(
            f"repository id mismatch: expected {PUBLIC_REPO_ID}, got {got_id!r}"
        )
    if payload.get("private") is not False:
        raise RepoIdentityError(
            f"repository payload must declare explicit private=false for public release channel (got {payload.get('private')!r})"
        )

    full_name = payload.get("full_name")
    matched = require_official_slug(full_name)
    owner_part, _, _ = matched.partition("/")
    if owner_part.lower() != REPO_OWNER.lower():
        raise RepoIdentityError(f"repository owner mismatch: expected {REPO_OWNER!r}, got {owner_part!r}")

    owner_obj = payload.get("owner")
    if not isinstance(owner_obj, Mapping):
        raise RepoIdentityError("missing or invalid repository owner object")
    login = owner_obj.get("login")
    if not isinstance(login, str) or not login.isascii() or login.lower() != REPO_OWNER.lower():
        raise RepoIdentityError(f"repository owner login mismatch: {login!r}")

    return {
        "repo_id": PUBLIC_REPO_ID,
        "repo": matched,
        "canonical_repo": CANONICAL_REPO_SLUG,
        "owner": REPO_OWNER,
    }


def _check_url_basics(url: str, *, allow_http_loopback: bool = False) -> urllib.parse.SplitResult:
    if not isinstance(url, str) or not url.strip():
        raise RepoIdentityError("missing URL")
    cleaned = url.strip()
    if not cleaned.isascii() or any(ord(c) <= 0x20 or ord(c) == 0x7F or c == "\\" for c in cleaned):
        raise RepoIdentityError(f"disallowed characters in URL: {url!r}")
    parts = urllib.parse.urlsplit(cleaned)
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    if not host:
        raise RepoIdentityError(f"URL missing host: {url!r}")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise RepoIdentityError(f"embedded credentials are disallowed in URL: {url!r}")
    if parts.netloc.endswith(":"):
        raise RepoIdentityError(f"malformed port in URL: {url!r}")
    try:
        port = parts.port
    except ValueError as exc:
        raise RepoIdentityError(f"invalid port in URL: {url!r}") from exc

    is_loopback = host in _LOOPBACK_HOSTS
    if scheme == "https":
        if not is_loopback and port is not None and port != 443:
            raise RepoIdentityError(f"disallowed HTTPS port {port} in URL: {url!r}")
    elif scheme == "http" and allow_http_loopback and is_loopback:
        pass
    else:
        raise RepoIdentityError(f"disallowed URL scheme {scheme!r} (HTTPS required): {url!r}")

    path = parts.path or ""
    if (
        not path.startswith("/")
        or "//" in path
        or _PERCENT_BAD_RE.search(path)
        or any(seg in (".", "..") for seg in path.split("/"))
    ):
        raise RepoIdentityError(f"disallowed path in URL: {url!r}")

    return parts


def validate_official_url(
    url: str,
    *,
    allow_cdn: bool = False,
    allow_api: bool = True,
    allow_web: bool = True,
    allow_loopback: bool = False,
    allowed_slugs: Sequence[str] = OFFICIAL_REPO_SLUGS,
    require_numeric_api_path: bool = False,
) -> str:
    """Validate an official MayaEngine GitHub/CDN release or API URL.

    Enforces:
    - HTTPS only (except explicit local loopback test servers when ``allow_loopback=True``)
    - Zero embedded credentials, traversal segments, or non-default public ports
    - Allowed hosts only: ``github.com`` (when ``allow_web``), ``api.github.com`` (when ``allow_api``),
      and GitHub release CDN hosts (when ``allow_cdn``)
    - On ``github.com``, ``raw.githubusercontent.com``, and ``api.github.com``,
      path MUST target ``PUBLIC_REPO_ID`` or one of ``allowed_slugs`` (strictly
      blocking private dev repos and unrelated owners/forks).
    """
    parts = _check_url_basics(url, allow_http_loopback=allow_loopback)
    host = (parts.hostname or "").lower()
    path = parts.path or ""

    if allow_loopback and host in _LOOPBACK_HOSTS:
        # Even on loopback test servers, enforce path check if it looks like /<owner>/<repo>/...
        m_web = _REPO_WEB_PATH_RE.match(path)
        if m_web:
            cand = m_web.group(1)
            if is_private_dev_slug(cand):
                raise RepoIdentityError(f"private dev repo path disallowed: {url!r}")
        return url.strip()

    allowed_lower = {require_official_slug(s).lower() for s in allowed_slugs}

    if host == GITHUB_API_HOST:
        if not allow_api:
            raise RepoIdentityError(f"GitHub API host not allowed for artifact download: {url!r}")
        if parts.query or parts.fragment:
            raise RepoIdentityError(f"query/fragment disallowed on GitHub API URL: {url!r}")
        if path == f"/repositories/{PUBLIC_REPO_ID}" or path.startswith(f"/repositories/{PUBLIC_REPO_ID}/"):
            return url.strip()
        if require_numeric_api_path:
            raise RepoIdentityError(
                f"official API discovery requires numeric repository path /repositories/{PUBLIC_REPO_ID}: {url!r}"
            )
        m_api = _REPO_API_PATH_RE.match(path)
        if not m_api:
            raise RepoIdentityError(f"unexpected GitHub API path: {url!r}")
        slug = m_api.group(1)
        if is_private_dev_slug(slug) or slug.lower() not in allowed_lower:
            raise RepoIdentityError(f"GitHub API URL targets non-official repo {slug!r}: {url!r}")
        return url.strip()

    if host in (GITHUB_WEB_HOST, GITHUB_RAW_HOST):
        if host == GITHUB_WEB_HOST and not allow_web:
            raise RepoIdentityError(f"GitHub web host {host!r} not allowed for this request purpose: {url!r}")
        if host == GITHUB_RAW_HOST and not allow_cdn:
            raise RepoIdentityError(f"CDN host {host!r} not allowed here: {url!r}")
        m_web = _REPO_WEB_PATH_RE.match(path)
        if not m_web:
            raise RepoIdentityError(f"unexpected GitHub URL path: {url!r}")
        slug = m_web.group(1)
        if is_private_dev_slug(slug) or slug.lower() not in allowed_lower:
            raise RepoIdentityError(f"GitHub URL targets non-official repo {slug!r}: {url!r}")
        return url.strip()

    if allow_cdn and host in _ALLOWED_CDN_SET:
        if host == "codeload.github.com":
            m_web = _REPO_WEB_PATH_RE.match(path)
            if not m_web or m_web.group(1).lower() not in allowed_lower:
                raise RepoIdentityError(f"codeload URL targets non-official repo: {url!r}")
        else:
            # Restrict GitHub release CDN destinations strictly to release asset paths (never root/arbitrary uploads, P0-07).
            segs = [s for s in path.split("/") if s]
            if len(segs) < 2:
                raise RepoIdentityError(f"GitHub release CDN URL lacks valid release asset path: {url!r}")
            first_seg = segs[0].lower()
            if not (
                first_seg.startswith("github-production-release-asset")
                or first_seg == "release"
                or first_seg == "releases"
                or first_seg == str(PUBLIC_REPO_ID)
            ):
                raise RepoIdentityError(
                    f"GitHub CDN URL path {path!r} is outside allowed release asset namespace"
                )
        return url.strip()

    raise RepoIdentityError(f"disallowed host {host!r} for official Maya release URL: {url!r}")


def make_official_redirect_validator(
    *,
    allow_cdn: bool = False,
    allow_api: bool = True,
    allow_web: bool = True,
    allow_loopback: bool = False,
    allowed_slugs: Sequence[str] = OFFICIAL_REPO_SLUGS,
    require_numeric_api_path: bool = False,
) -> Callable[[str, str, int], None]:
    """Return a per-hop redirect validator callback for ``open_url_with_redirects``."""
    allowed_tuple = tuple(allowed_slugs)

    def _validate_hop(current_url: str, next_url: str, status_code: int) -> None:
        if status_code not in (301, 302, 303, 307, 308):
            raise RepoIdentityError(f"unsupported redirect status {status_code} for {current_url} -> {next_url}")
        cur_parts = _check_url_basics(current_url, allow_http_loopback=allow_loopback)
        nxt_parts = _check_url_basics(next_url, allow_http_loopback=allow_loopback)
        cur_host = (cur_parts.hostname or "").lower()
        nxt_host = (nxt_parts.hostname or "").lower()
        # Prevent HTTPS downgrade on any hop.
        if cur_parts.scheme.lower() == "https" and nxt_parts.scheme.lower() != "https":
            raise RepoIdentityError(f"HTTPS downgrade disallowed across redirect: {current_url} -> {next_url}")
        # Prevent cross-purpose redirects (CDN must never redirect back to API/web control plane).
        if cur_host in _ALLOWED_CDN_SET and nxt_host in (GITHUB_API_HOST, GITHUB_WEB_HOST):
            raise RepoIdentityError(
                f"cross-purpose CDN-to-control-plane redirect disallowed: {current_url} -> {next_url}"
            )
        # API endpoints must only transition to verified API endpoints (or CDN if asset downloads permitted).
        if cur_host == GITHUB_API_HOST and nxt_host == GITHUB_WEB_HOST and not allow_cdn:
            raise RepoIdentityError(
                f"cross-purpose API-to-web redirect disallowed: {current_url} -> {next_url}"
            )
        if cur_host == GITHUB_API_HOST and nxt_host in _ALLOWED_CDN_SET and not allow_cdn:
            raise RepoIdentityError(
                f"cross-purpose API-to-CDN redirect disallowed: {current_url} -> {next_url}"
            )
        validate_official_url(
            next_url,
            allow_cdn=allow_cdn,
            allow_api=allow_api,
            allow_web=allow_web,
            allow_loopback=allow_loopback,
            allowed_slugs=allowed_tuple,
            require_numeric_api_path=require_numeric_api_path,
        )

    return _validate_hop


def verify_official_release_payload(
    release_payload: Any,
    *,
    repo_payload: Optional[Any] = None,
    allow_loopback_urls: bool = False,
    platform_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Select the unique host index, allowing generic names only on legacy releases."""
    # release_index also imports the repository policy.
    from .release_index import ReleaseIndexError, current_platform_id, normalize_platform_id

    repo_info: Optional[Dict[str, Any]] = None
    if repo_payload is not None:
        repo_info = verify_official_repo_payload(repo_payload)
    if not isinstance(release_payload, Mapping):
        raise RepoIdentityError("release metadata payload must be a JSON object")
    if release_payload.get("draft") is True:
        raise RepoIdentityError("draft releases are disallowed for production discovery")
    html_url = release_payload.get("html_url")
    if isinstance(html_url, str) and html_url.strip():
        validate_official_url(html_url, allow_cdn=False, allow_api=False, allow_web=True, allow_loopback=allow_loopback_urls)
    rel_url = release_payload.get("url")
    if isinstance(rel_url, str) and rel_url.strip():
        validate_official_url(rel_url, allow_cdn=False, allow_api=True, allow_web=False, allow_loopback=allow_loopback_urls)
    assets = release_payload.get("assets")
    if not isinstance(assets, list) or not assets:
        raise RepoIdentityError("release metadata payload contains no assets")
    try:
        target = normalize_platform_id(current_platform_id() if platform_id is None else platform_id)
    except ReleaseIndexError as exc:
        raise RepoIdentityError(str(exc)) from exc
    generic = []
    matching = []
    has_platform_indexes = False
    for asset in assets:
        if not isinstance(asset, Mapping):
            continue
        aname = str(asset.get("name") or "").strip()
        match = re.fullmatch(r"(?:signed_)?index-(.+)\.json", aname)
        if match:
            has_platform_indexes = True
            if match.group(1) == target:
                matching.append((aname, asset))
        elif aname in ("index.json", "signed_index.json"):
            generic.append((aname, asset))
    candidates = matching if has_platform_indexes else generic
    if not candidates:
        raise RepoIdentityError(f"release metadata payload contains no signed index for {target!r}")
    if len(candidates) != 1:
        raise RepoIdentityError(f"ambiguous signed index assets for {target!r}")
    index_asset_name, selected = candidates[0]
    index_asset_url = str(selected.get("browser_download_url") or "").strip()
    if not index_asset_url:
        raise RepoIdentityError(f"release asset {index_asset_name!r} missing browser_download_url")
    validate_official_url(
        index_asset_url,
        allow_cdn=False,
        allow_api=False,
        allow_web=True,
        allow_loopback=allow_loopback_urls,
    )
    if urllib.parse.urlsplit(index_asset_url).path.rsplit("/", 1)[-1] != index_asset_name:
        raise RepoIdentityError(f"release asset URL does not match {index_asset_name!r}")
    return {
        "repo_id": PUBLIC_REPO_ID,
        "repo": repo_info["repo"] if repo_info else CANONICAL_REPO_SLUG,
        "canonical_repo": CANONICAL_REPO_SLUG,
        "tag_name": str(release_payload.get("tag_name") or ""),
        "index_asset_name": index_asset_name,
        "index_asset_url": index_asset_url,
    }


def iter_index_urls(obj: Any) -> Iterable[str]:
    """Yield every ``url`` / ``urls`` string nested inside a release index mapping."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if k == "url" and isinstance(v, str):
                yield v
            elif k == "urls" and isinstance(v, list):
                for item in v:
                    if isinstance(item, str):
                        yield item
            else:
                yield from iter_index_urls(v)
    elif isinstance(obj, list):
        for item in obj:
            yield from iter_index_urls(item)


def verify_index_repo_identity(
    index_obj: Mapping[str, Any],
    *,
    expected_repo: Optional[str] = None,
    allowed_repos: Sequence[str] = OFFICIAL_REPO_SLUGS,
    require_numeric_repo_id: bool = False,
    allow_loopback_urls: bool = False,
) -> Dict[str, Any]:
    """Verify repository slug, numeric ID ``1407997858``, and all artifact URLs in an index.

    During transition, both ``mw00/project-maya`` and ``mw00/MayaEngine`` are
    canonicalised as aliases of public repository ID ``1407997858``.
    Private repositories and mismatched owners or IDs are always rejected.
    """
    if not isinstance(index_obj, Mapping):
        raise RepoIdentityError("index payload must be a JSON object")

    raw_repo = (
        index_obj.get("verified_repo")
        or index_obj.get("repo")
    )
    if raw_repo is None and isinstance(index_obj.get("repo_id"), str):
        raw_repo = index_obj.get("repo_id")
    if raw_repo is None:
        raise RepoIdentityError("signed release index is missing required 'repo' / 'verified_repo' field")

    repo = validate_repo_slug_syntax(raw_repo)
    if is_private_dev_slug(repo):
        raise RepoIdentityError(
            f"private development repository {repo!r} is strictly rejected in release index"
        )

    # Check consistency across multiple slug keys if present.
    for alt_key in ("repo", "verified_repo"):
        alt_val = index_obj.get(alt_key)
        if alt_val is not None:
            alt_norm = validate_repo_slug_syntax(alt_val)
            if alt_norm.lower() != repo.lower() and not are_equivalent_official_slugs(alt_norm, repo):
                raise RepoIdentityError(
                    f"conflicting repo identifiers in index: {repo!r} vs {alt_key}={alt_norm!r}"
                )

    # Numeric GitHub repo ID binding (1407997858): validate ALL present numeric ID fields.
    gh_num_id = index_obj.get("github_repo_id")
    repo_id_field = index_obj.get("repo_id")
    present_num_ids: list[tuple[str, Any]] = []
    if gh_num_id is not None:
        present_num_ids.append(("github_repo_id", gh_num_id))
    if repo_id_field is not None and not isinstance(repo_id_field, str):
        present_num_ids.append(("repo_id", repo_id_field))
    raw_num_id: Any = None
    for field_name, val in present_num_ids:
        if type(val) is not int or val != PUBLIC_REPO_ID:
            raise RepoIdentityError(
                f"index {field_name} mismatch: expected {PUBLIC_REPO_ID}, got {val!r}"
            )
        if raw_num_id is not None and raw_num_id != val:
            raise RepoIdentityError(
                f"conflicting numeric repo IDs in index: {raw_num_id!r} vs {field_name}={val!r}"
            )
        raw_num_id = val
    if raw_num_id is None and require_numeric_repo_id:
        raise RepoIdentityError(
            f"signed release index is missing required numeric repo_id ({PUBLIC_REPO_ID})"
        )

    # Validate allowed_repos without letting expected_repo blindly weaken the allowlist.
    allowed_norm = [validate_repo_slug_syntax(r) for r in allowed_repos]
    for ar in allowed_norm:
        if is_private_dev_slug(ar):
            raise RepoIdentityError(f"private dev repo {ar!r} cannot be placed in allowed_repos")
    allowed_lower = {r.lower() for r in allowed_norm}
    if allowed_lower and repo.lower() not in allowed_lower:
        raise RepoIdentityError(
            f"index repo {repo!r} is not in allowed repos ({', '.join(sorted(allowed_lower))})"
        )

    if expected_repo is not None:
        exp_norm = validate_repo_slug_syntax(expected_repo)
        if is_private_dev_slug(exp_norm):
            raise RepoIdentityError(f"private dev repo {exp_norm!r} cannot be expected_repo")
        # Both official aliases map to PUBLIC_REPO_ID (1407997858); otherwise exact match required.
        if repo.lower() != exp_norm.lower() and not are_equivalent_official_slugs(repo, exp_norm):
            raise RepoIdentityError(
                f"index repo {repo!r} does not match expected repo {exp_norm!r}"
            )

    # Determine valid URL slug prefixes for this verified index.
    url_slugs = OFFICIAL_REPO_SLUGS if is_official_slug(repo) else (repo,)
    for url in iter_index_urls(index_obj):
        parsed = urllib.parse.urlsplit(url.strip())
        host = (parsed.hostname or "").lower()
        if allow_loopback_urls and host in _LOOPBACK_HOSTS:
            validate_official_url(
                url,
                allow_cdn=True,
                allow_api=True,
                allow_loopback=True,
                allowed_slugs=url_slugs,
            )
        elif is_official_slug(repo):
            # Signed official release index URLs must point to official github.com/<slug>/... (CDN allowed only on redirect hops, P0-07).
            validate_official_url(
                url,
                allow_cdn=False,
                allow_api=True,
                allow_web=True,
                allow_loopback=allow_loopback_urls,
                allowed_slugs=OFFICIAL_REPO_SLUGS,
            )
        else:
            # Custom non-official repo explicitly listed in allowed_repos by caller.
            expected_prefix = f"/{repo.lower()}/"
            if host in (GITHUB_WEB_HOST, GITHUB_RAW_HOST):
                if not (parsed.path or "").lower().startswith(expected_prefix):
                    raise RepoIdentityError(
                        f"artifact URL {url!r} does not belong to verified GitHub repo {repo!r}"
                    )
            elif host == GITHUB_API_HOST:
                if not (parsed.path or "").lower().startswith(f"/repos{expected_prefix}"):
                    raise RepoIdentityError(
                        f"GitHub API URL {url!r} does not belong to verified repo {repo!r}"
                    )

    matched_official = canonical_official_slug(repo)
    return {
        "verified_repo": matched_official if matched_official is not None else repo,
        "canonical_repo": CANONICAL_REPO_SLUG if matched_official is not None else repo,
        "repo_id": PUBLIC_REPO_ID if matched_official is not None else raw_num_id,
    }


def make_signed_asset_url_validator(
    allowed_signed_urls: Sequence[str],
    *,
    allow_loopback: bool = False,
    allowed_slugs: Sequence[str] = OFFICIAL_REPO_SLUGS,
) -> Callable[[str], str]:
    """Bind artifact download initiation strictly to the exact URLs authorised by the verified signed index (P0-07)."""
    normalized_allowed = frozenset(u.strip() for u in allowed_signed_urls if isinstance(u, str) and u.strip())
    if not normalized_allowed:
        raise RepoIdentityError("signed asset entry has no authorised download URLs")

    def _validate_initial(url: str) -> str:
        cleaned = str(url or "").strip()
        if cleaned not in normalized_allowed:
            raise RepoIdentityError(f"download URL is not bound to verified signed index asset: {url!r}")
        return validate_official_url(
            cleaned,
            allow_cdn=False,
            allow_api=False,
            allow_web=True,
            allow_loopback=allow_loopback,
            allowed_slugs=allowed_slugs,
        )

    return _validate_initial


def guard_isolated_dev_root(
    *,
    data_dir: Optional[Any] = None,
    has_dev_overrides: bool = False,
    env: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """Require an explicit isolated non-production developer root compared against BOTH platform-default AND live custom roots (P0-07)."""
    if not has_dev_overrides:
        return None
    from pathlib import Path
    import os
    from ..paths import resolve_paths

    eff_env = os.environ if env is None else env
    # Compute BOTH the platform-default root AND any live custom root configured via MAYA_DATA_DIR (P0-07).
    live_default_env = {k: v for k, v in eff_env.items() if k != "MAYA_DATA_DIR"}
    live_roots = [resolve_paths(data_dir=None, env=live_default_env).data_dir.resolve()]
    env_custom_root = str(eff_env.get("MAYA_DATA_DIR") or "").strip()
    if env_custom_root:
        live_roots.append(resolve_paths(data_dir=None, env=eff_env).data_dir.resolve())

    # Require an explicit --data-dir argument; NEVER accept ambient MAYA_DATA_DIR as an isolated dev root!
    if data_dir is None or not str(data_dir).strip():
        return (
            "custom trust/probe/loopback/dev flags are forbidden on the live data root; "
            "pass an explicit isolated --data-dir <path> outside the live user data root"
        )
    target_root = Path(str(data_dir)).expanduser().resolve()
    for live_root in live_roots:
        if (
            target_root == live_root
            or live_root in target_root.parents
            or target_root in live_root.parents
        ):
            return (
                f"custom trust/probe/loopback/dev flags are forbidden on or inside the live root ({live_root}); "
                "pass an isolated --data-dir <path> outside the live user data root"
            )
    return None


def get_trusted_public_keys(
    override: Optional[Any] = None,
) -> Any:
    """Return explicit caller key override or the pinned production Ed25519 trust root."""
    if override is not None:
        return override
    return dict(PINNED_RELEASE_PUBLIC_KEYS)


__all__ = [
    "ALLOWED_OFFICIAL_HOSTS",
    "ALLOWED_RELEASE_CDN_HOSTS",
    "CANONICAL_REPO_SLUG",
    "CANONICAL_REPO_URL",
    "GITHUB_API_HOST",
    "GITHUB_RAW_HOST",
    "GITHUB_WEB_HOST",
    "GitHubRemote",
    "LEGACY_REPO_SLUG",
    "LEGACY_V1245_RELEASE_URL",
    "LEGACY_V1248_RELEASE_URL",
    "OFFICIAL_RELEASES_API_URL",
    "OFFICIAL_REPO_SLUGS",
    "PINNED_RELEASE_PUBLIC_KEYS",
    "PRIVATE_DEV_SLUGS",
    "PUBLIC_REPO_ID",
    "REPO_ID_API_URL",
    "REPO_OWNER",
    "RepoIdentityError",
    "are_equivalent_official_slugs",
    "canonical_official_slug",
    "get_trusted_public_keys",
    "guard_isolated_dev_root",
    "is_official_slug",
    "make_signed_asset_url_validator",
    "is_private_dev_slug",
    "iter_index_urls",
    "make_official_redirect_validator",
    "parse_github_remote",
    "require_official_slug",
    "validate_official_url",
    "validate_repo_slug_syntax",
    "verify_index_repo_identity",
    "verify_official_release_payload",
    "verify_official_repo_payload",
]
