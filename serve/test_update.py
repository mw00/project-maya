"""serve/test_update.py - About > Updates: repository identity verification, pre-connect redirect
validation, stale-offer invalidation, rate-limit backoff, offer-to-source confirmation binding,
and git fast-forward updates against throwaway local repos, nothing from the public network.

    python -m unittest serve.test_update -v
"""
from __future__ import annotations

import contextlib
import datetime
import email.utils
import http.client
import io
import json
import os
import re
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import urllib.response
from email.message import Message
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import repo_identity as RI  # noqa: E402
from serve import update as U  # noqa: E402

HAVE_GIT = shutil.which("git") is not None
ROOT = Path(__file__).resolve().parents[1]


def sh(cwd, *args):
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "init.defaultBranch=main", *args],
        cwd=cwd, check=True, capture_output=True, text=True,
    )


def make_headers(items: dict[str, str] | None = None) -> Message:
    hdrs = Message()
    for k, v in (items or {}).items():
        hdrs[k] = v
    return hdrs


def make_http_response(url: str, payload, *, code: int = 200, msg: str = "OK", headers: dict[str, str] | None = None):
    if hasattr(payload, "read"):
        fp = payload
    elif isinstance(payload, (bytes, bytearray)):
        fp = io.BytesIO(bytes(payload))
    elif isinstance(payload, str):
        fp = io.BytesIO(payload.encode("utf-8"))
    else:
        fp = io.BytesIO(json.dumps(payload).encode("utf-8"))
    resp = urllib.response.addinfourl(fp, make_headers(headers), url, code=code)
    resp.msg = msg
    return resp


def make_http_error(url: str, code: int, msg: str, headers: dict[str, str] | None = None, body: bytes = b""):
    return urllib.error.HTTPError(url, code, msg, make_headers(headers), io.BytesIO(body))


class RecordingTransportHandler(urllib.request.BaseHandler):
    """Local urllib transport handler recording every URL that reaches the connection layer.

    Handles both `https` and `http` so tests can prove that disallowed redirect targets
    (cross-host, cleartext downgrade, wrong port, wrong repository) never receive a request.
    """

    def __init__(self, responder):
        self.responder = responder
        self.seen_urls: list[str] = []

    def https_open(self, req):
        self.seen_urls.append(req.full_url)
        return self.responder(req)

    def http_open(self, req):
        self.seen_urls.append(req.full_url)
        return self.responder(req)


class IncompleteReadBody:
    """File-like response body that raises http.client.IncompleteRead on read()."""

    def __init__(self, partial: bytes = b'{"tag_name":'):
        self._partial = partial
        self.closed = False

    def read(self, amt=-1):
        raise http.client.IncompleteRead(self._partial, expected=256)

    def close(self):
        self.closed = True


def official_repo_payload(full_name: str = "mw00/project-maya") -> dict:
    return {"id": RI.REPO_ID, "full_name": full_name, "owner": {"login": RI.REPO_OWNER}}


def release_payload(full_name: str = "mw00/project-maya", tag: str = "v1.0.1",
                    body: str = "**New release.**", html_url: str | None = None) -> dict:
    return {
        "tag_name": tag,
        "html_url": html_url if html_url is not None else f"https://github.com/{full_name}/releases/tag/{tag}",
        "body": body,
        "published_at": "2026-12-21T00:00:00Z",
    }


def make_official_responder(full_name: str = "mw00/project-maya", tag: str = "v1.0.1",
                            rel_url_override: str | None = None):
    def responder(req):
        if req.full_url == RI.REPO_ID_API_URL:
            return make_http_response(req.full_url, official_repo_payload(full_name))
        if req.full_url == f"https://api.github.com/repos/{full_name}/releases/latest":
            return make_http_response(req.full_url, release_payload(full_name, tag, html_url=rel_url_override))
        raise AssertionError(f"unexpected URL {req.full_url}")

    return responder


def confirmation_from(info: dict) -> dict:
    offer = info["offer"]
    return {
        "version": offer["version"],
        "tag": offer["tag"],
        "repo": offer["repo"],
        "transport": offer["transport"],
        "verified": offer["verified"],
        "verified_repo": offer["verified_repo"],
        "token": offer["token"],
    }


class RepoIdentityTests(unittest.TestCase):
    def test_constants_and_allowlist(self):
        self.assertEqual(RI.REPO_ID, 1407997858)
        self.assertEqual(RI.REPO_OWNER, "mw00")
        self.assertEqual(RI.REPO_SLUG, "mw00/project-maya")
        self.assertEqual(RI.INSTALL_DIR, "project-maya")
        self.assertIn(RI.REPO_SLUG, RI.OFFICIAL_SLUGS)
        self.assertEqual(RI.OFFICIAL_SLUGS, ("mw00/project-maya", "mw00/MayaEngine"))

    def test_parse_github_remote_official_variants(self):
        cases = [
            ("https://github.com/mw00/project-maya.git", "https", "mw00/project-maya", True),
            ("https://github.com/mw00/project-maya", "https", "mw00/project-maya", True),
            ("https://github.com/mw00/project-maya/", "https", "mw00/project-maya", True),
            ("HTTPS://GITHUB.COM/MW00/PROJECT-MAYA.git", "https", "MW00/PROJECT-MAYA", True),
            ("https://github.com/mw00/MayaEngine.git", "https", "mw00/MayaEngine", True),
            ("https://github.com/mw00/mayaengine", "https", "mw00/mayaengine", True),
            ("git@github.com:mw00/project-maya.git", "ssh", "mw00/project-maya", True),
            ("git@github.com:MW00/Project-Maya", "ssh", "MW00/Project-Maya", True),
            ("git@github.com:mw00/MayaEngine.git", "ssh", "mw00/MayaEngine", True),
            ("ssh://git@github.com/mw00/project-maya.git", "ssh_url", "mw00/project-maya", True),
            ("ssh://git@github.com/mw00/MayaEngine", "ssh_url", "mw00/MayaEngine", True),
        ]
        for url, transport, slug, official in cases:
            with self.subTest(url=url):
                parsed = RI.parse_github_remote(url)
                self.assertIsNotNone(parsed)
                self.assertEqual((parsed.transport, parsed.slug, parsed.official), (transport, slug, official))

    def test_parse_github_remote_forks_and_rejected_custom_urls(self):
        fork_https = RI.parse_github_remote("https://github.com/alice/project-maya.git")
        self.assertIsNotNone(fork_https)
        self.assertEqual((fork_https.transport, fork_https.slug, fork_https.official),
                         ("https", "alice/project-maya", False))

        fork_ssh = RI.parse_github_remote("git@github.com:bob/MayaEngine.git")
        self.assertIsNotNone(fork_ssh)
        self.assertEqual((fork_ssh.transport, fork_ssh.slug, fork_ssh.official),
                         ("ssh", "bob/MayaEngine", False))

        for non_gh in (
            "",
            "/tmp/local/repo",
            "file:///tmp/local/repo",
            "http://github.com/mw00/project-maya.git",
            "https://user:pass@github.com/mw00/project-maya.git",
            "https://alice@github.com/alice/project-maya.git",
            "https://github.com:443/mw00/project-maya.git",
            "ssh://git@github.com:443/mw00/project-maya.git",
            "ssh://git@ssh.github.com:443/mw00/project-maya.git",
            "git@github-alias:mw00/project-maya.git",
            "https://evilgithub.com/mw00/project-maya.git",
            "https://mirror.example/github.com/mw00/project-maya.git",
            "https://github.com/mw00/project-maya/extra",
            "https://github.com/mw00/project-maya?x=1",
            "https://gitlab.com/mw00/project-maya.git",
            "git@github.example.com:mw00/project-maya.git",
            "https://gith\u0130b.com/mw00/project-maya.git",
            "https://github.com/../project-maya.git",
        ):
            with self.subTest(url=non_gh):
                self.assertIsNone(RI.parse_github_remote(non_gh))

    def test_canonical_git_url_preserves_transport_and_enforces_allowlist(self):
        self.assertEqual(RI.canonical_git_url("mw00/MayaEngine", "https"), "https://github.com/mw00/MayaEngine.git")
        self.assertEqual(RI.canonical_git_url("mw00/mayaengine", "ssh"), "git@github.com:mw00/MayaEngine.git")
        self.assertEqual(RI.canonical_git_url("MW00/PROJECT-MAYA", "ssh_url"),
                         "ssh://git@github.com/mw00/project-maya.git")
        with self.assertRaises(RI.RepoIdentityError):
            RI.canonical_git_url("evil/MayaEngine", "https")

    def test_verify_official_repo_payload_strict_types_and_owner(self):
        self.assertEqual(
            RI.verify_official_repo_payload({"id": 1407997858, "full_name": "mw00/project-maya", "owner": {"login": "mw00"}}),
            "mw00/project-maya",
        )
        self.assertEqual(
            RI.verify_official_repo_payload({"id": 1407997858, "full_name": "MW00/MAYAENGINE", "owner": {"login": "MW00"}}),
            "mw00/MayaEngine",
        )
        for bad in (
            "not-a-dict",
            {"id": 999, "full_name": "mw00/MayaEngine", "owner": {"login": "mw00"}},
            {"id": True, "full_name": "mw00/MayaEngine", "owner": {"login": "mw00"}},
            {"id": 1407997858.0, "full_name": "mw00/MayaEngine", "owner": {"login": "mw00"}},
            {"id": "1407997858", "full_name": "mw00/MayaEngine", "owner": {"login": "mw00"}},
            {"id": 1407997858, "full_name": "mw00/MayaEngine"},
            {"id": 1407997858, "full_name": "mw00/MayaEngine", "owner": None},
            {"id": 1407997858, "full_name": "mw00/MayaEngine", "owner": "mw00"},
            {"id": 1407997858, "full_name": "mw00/MayaEngine", "owner": {}},
            {"id": 1407997858, "full_name": "evil/MayaEngine", "owner": {"login": "mw00"}},
            {"id": 1407997858, "full_name": "mw00/MayaEngine", "owner": {"login": "evil"}},
            {"id": 1407997858, "full_name": "mw00/something-else", "owner": {"login": "mw00"}},
            {"id": 1407997858, "full_name": "", "owner": {"login": "mw00"}},
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(RI.RepoIdentityError):
                    RI.verify_official_repo_payload(bad)

    def test_check_github_api_url_rules(self):
        self.assertIsNone(RI.check_github_api_url(RI.REPO_ID_API_URL, kind="repo_id"))
        self.assertEqual(
            RI.check_github_api_url("https://api.github.com/repos/mw00/MayaEngine", kind="repo_id"),
            "mw00/MayaEngine",
        )
        self.assertIsNone(
            RI.check_github_api_url("https://api.github.com:443/repositories/1407997858/releases/latest",
                                    kind="official_release"),
        )
        self.assertEqual(
            RI.check_github_api_url("https://api.github.com/repos/mw00/project-maya/releases/latest",
                                    kind="official_release"),
            "mw00/project-maya",
        )
        self.assertEqual(
            RI.check_github_api_url("https://api.github.com/repos/alice/project-maya/releases/latest",
                                    kind="fork_release", expected_repo="alice/project-maya"),
            "alice/project-maya",
        )
        bad_cases = [
            (None, "repo_id", None),
            ("", "repo_id", None),
            ("http://api.github.com/repositories/1407997858", "repo_id", None),
            ("https://api.github.com:8443/repositories/1407997858", "repo_id", None),
            ("https://api.github.com:/repositories/1407997858", "repo_id", None),
            ("https://user:pass@api.github.com/repositories/1407997858", "repo_id", None),
            ("https://api.github.com./repositories/1407997858", "repo_id", None),
            ("https://ap\u0130.github.com/repositories/1407997858", "repo_id", None),
            ("https://evil.example/repositories/1407997858", "repo_id", None),
            ("https://api.github.com/repositories/1407997858?foo=1", "repo_id", None),
            ("https://api.github.com/repositories/1407997858#frag", "repo_id", None),
            ("https://api.github.com/repositories/999", "repo_id", None),
            ("https://api.github.com/repos/evil/other", "repo_id", None),
            ("https://api.github.com/repos/evil/other/releases/latest", "official_release", None),
            ("https://api.github.com/repos/mw00/project-maya/../evil/releases/latest", "official_release", None),
            ("https://api.github.com/repos/mw00/project-maya%2freleases/latest", "official_release", None),
            ("https://api.github.com/repos/bob/project-maya/releases/latest", "fork_release", "alice/project-maya"),
            ("https://api.github.com/repositories/1407997858/releases/latest", "fork_release", "alice/project-maya"),
        ]
        for url, kind, expected_repo in bad_cases:
            with self.subTest(url=url, kind=kind):
                with self.assertRaises(RI.RepoIdentityError):
                    RI.check_github_api_url(url, kind=kind, expected_repo=expected_repo)

    def test_release_html_url_constructs_safe_link(self):
        self.assertEqual(
            RI.release_html_url("mw00/project-maya", "v1.2.35", "https://github.com/mw00/project-maya/releases/tag/v1.2.35"),
            "https://github.com/mw00/project-maya/releases/tag/v1.2.35",
        )
        self.assertEqual(
            RI.release_html_url("mw00/project-maya", "v1.2.35", "javascript:alert(1)"),
            "https://github.com/mw00/project-maya/releases/tag/v1.2.35",
        )
        self.assertEqual(
            RI.release_html_url("mw00/project-maya", "v1.2.35", "https://evil.example/phish"),
            "https://github.com/mw00/project-maya/releases/tag/v1.2.35",
        )
        with self.assertRaises(ValueError):
            RI.release_html_url("mw00/project-maya", "v1.2.35", 12345)


class RedirectSecurityTests(unittest.TestCase):
    """Pre-connect redirect enforcement using local urllib handler fixtures."""

    def setUp(self):
        self.no_git = Path(tempfile.gettempdir()) / "maya-redirect-no-git"

    def _run_check(self, responder, *, current="1.2.34"):
        u = U.Updater(current, root=self.no_git)
        handler = RecordingTransportHandler(responder)
        with mock.patch.object(u, "_transport_handlers", return_value=(handler,)):
            info = u.check(force=True)
        return u, info, handler.seen_urls

    def test_allowed_relative_redirect_on_repo_id_and_numeric_release_route(self):
        def responder(req):
            if req.full_url == RI.REPO_ID_API_URL:
                return make_http_response(req.full_url, b"", code=301,
                                          headers={"Location": "/repos/mw00/MayaEngine"})
            if req.full_url == "https://api.github.com/repos/mw00/MayaEngine":
                return make_http_response(req.full_url, official_repo_payload("mw00/MayaEngine"))
            if req.full_url == "https://api.github.com/repos/mw00/MayaEngine/releases/latest":
                return make_http_response(req.full_url, b"", code=302,
                                          headers={"Location": f"/repositories/{RI.REPO_ID}/releases/latest"})
            if req.full_url == f"https://api.github.com/repositories/{RI.REPO_ID}/releases/latest":
                return make_http_response(req.full_url, release_payload("mw00/MayaEngine", "v1.2.35"))
            raise AssertionError(f"unexpected URL {req.full_url}")

        u, info, seen = self._run_check(responder)
        self.assertIsNone(info["error"])
        self.assertTrue(info["newer"])
        self.assertEqual(u.verified_repo, "mw00/MayaEngine")
        self.assertEqual(info["latest"]["url"], "https://github.com/mw00/MayaEngine/releases/tag/v1.2.35")
        self.assertEqual(seen, [
            RI.REPO_ID_API_URL,
            "https://api.github.com/repos/mw00/MayaEngine",
            "https://api.github.com/repos/mw00/MayaEngine/releases/latest",
            f"https://api.github.com/repositories/{RI.REPO_ID}/releases/latest",
        ])

    def test_slug_change_redirect_on_release_reresolves_identity(self):
        repo_calls = {"n": 0}

        def responder_confirmed(req):
            if req.full_url == RI.REPO_ID_API_URL:
                repo_calls["n"] += 1
                slug = "mw00/project-maya" if repo_calls["n"] == 1 else "mw00/MayaEngine"
                return make_http_response(req.full_url, official_repo_payload(slug))
            if req.full_url == "https://api.github.com/repos/mw00/project-maya/releases/latest":
                return make_http_response(req.full_url, b"", code=301,
                                          headers={"Location": "https://api.github.com/repos/mw00/MayaEngine/releases/latest"})
            if req.full_url == "https://api.github.com/repos/mw00/MayaEngine/releases/latest":
                return make_http_response(req.full_url, release_payload("mw00/MayaEngine", "v1.2.35"))
            raise AssertionError(f"unexpected URL {req.full_url}")

        u, info, seen = self._run_check(responder_confirmed)
        self.assertIsNone(info["error"])
        self.assertEqual(repo_calls["n"], 2)
        self.assertEqual(u.verified_repo, "mw00/MayaEngine")
        self.assertEqual(info["latest"]["repo"], "mw00/MayaEngine")
        self.assertEqual(seen.count(RI.REPO_ID_API_URL), 2)

        # If re-resolution disagrees with the redirected slug, fail closed.
        def responder_mismatch(req):
            if req.full_url == RI.REPO_ID_API_URL:
                return make_http_response(req.full_url, official_repo_payload("mw00/project-maya"))
            if req.full_url == "https://api.github.com/repos/mw00/project-maya/releases/latest":
                return make_http_response(req.full_url, b"", code=301,
                                          headers={"Location": "https://api.github.com/repos/mw00/MayaEngine/releases/latest"})
            if req.full_url == "https://api.github.com/repos/mw00/MayaEngine/releases/latest":
                return make_http_response(req.full_url, release_payload("mw00/MayaEngine", "v1.2.35"))
            raise AssertionError(f"unexpected URL {req.full_url}")

        u2, info2, _ = self._run_check(responder_mismatch)
        self.assertTrue(info2["identity_error"])
        self.assertIsNone(info2["latest"])
        self.assertIsNone(u2.verified_repo)

    def test_rejected_intermediate_cross_host_hop_receives_zero_requests(self):
        disallowed_targets = [
            "https://evil.example/bounce",
            "http://api.github.com/repos/mw00/project-maya",
            "https://api.github.com:8443/repos/mw00/project-maya",
            "https://secretuser:secretpass@api.github.com/repos/mw00/project-maya",
            "https://api.github.com/repos/evil/other",
            "//evil.example/repos/mw00/project-maya",
        ]
        for location in disallowed_targets:
            with self.subTest(location=location):
                def responder(req, loc=location):
                    if req.full_url == RI.REPO_ID_API_URL:
                        return make_http_response(req.full_url, b"", code=302, headers={"Location": loc})
                    raise AssertionError(f"rejected target was contacted: {req.full_url}")

                u, info, seen = self._run_check(responder)
                self.assertEqual(seen, [RI.REPO_ID_API_URL])
                self.assertTrue(info["identity_error"])
                self.assertIsNone(info["latest"])
                self.assertFalse(info["can_update"])
                self.assertIsNone(u.verified_repo)
                self.assertNotIn("secretpass", info["error"])
                self.assertNotIn("secretuser", info["error"])

    def test_rejected_redirect_on_second_request_receives_zero_requests(self):
        bad_release_targets = [
            "https://evil.example/releases/latest",
            "http://api.github.com/repos/mw00/project-maya/releases/latest",
            "https://api.github.com/repos/evil/other/releases/latest",
            "https://api.github.com:9443/repos/mw00/project-maya/releases/latest",
        ]
        for location in bad_release_targets:
            with self.subTest(location=location):
                def responder(req, loc=location):
                    if req.full_url == RI.REPO_ID_API_URL:
                        return make_http_response(req.full_url, official_repo_payload("mw00/project-maya"))
                    if req.full_url == "https://api.github.com/repos/mw00/project-maya/releases/latest":
                        return make_http_response(req.full_url, b"", code=307, headers={"Location": loc})
                    raise AssertionError(f"rejected second-request target was contacted: {req.full_url}")

                u, info, seen = self._run_check(responder)
                self.assertEqual(seen, [
                    RI.REPO_ID_API_URL,
                    "https://api.github.com/repos/mw00/project-maya/releases/latest",
                ])
                self.assertTrue(info["identity_error"])
                self.assertIsNone(info["latest"])
                self.assertIsNone(u.verified_repo)

    def test_redirect_loop_is_rejected_without_repeating_requests(self):
        def responder(req):
            if req.full_url == RI.REPO_ID_API_URL:
                return make_http_response(req.full_url, b"", code=302,
                                          headers={"Location": "https://api.github.com/repos/mw00/MayaEngine"})
            if req.full_url == "https://api.github.com/repos/mw00/MayaEngine":
                return make_http_response(req.full_url, b"", code=302,
                                          headers={"Location": RI.REPO_ID_API_URL.replace("api.github.com", "API.GITHUB.COM")})
            raise AssertionError(f"loop was followed: {req.full_url}")

        _, info, seen = self._run_check(responder)
        self.assertEqual(seen, [RI.REPO_ID_API_URL, "https://api.github.com/repos/mw00/MayaEngine"])
        self.assertTrue(info["identity_error"])
        self.assertIn("loop", info["error"].lower())

    def test_redirect_hop_cap_is_enforced(self):
        hops = [
            "https://api.github.com/repos/mw00/project-maya",
            "https://api.github.com/repos/mw00/MayaEngine",
        ]

        def responder(req):
            if req.full_url == RI.REPO_ID_API_URL:
                return make_http_response(req.full_url, b"", code=302, headers={"Location": hops[0]})
            if req.full_url == hops[0]:
                return make_http_response(req.full_url, b"", code=302, headers={"Location": hops[1]})
            raise AssertionError(f"exceeded cap contacted {req.full_url}")

        u = U.Updater("1.2.34", root=self.no_git)
        handler = RecordingTransportHandler(responder)
        with mock.patch.object(U, "MAX_REDIRECTS", 1), \
                mock.patch.object(u, "_transport_handlers", return_value=(handler,)):
            info = u.check(force=True)
        self.assertEqual(handler.seen_urls, [RI.REPO_ID_API_URL, hops[0]])
        self.assertTrue(info["identity_error"])
        self.assertIn("too many", info["error"].lower())

    def test_real_loopback_socket_receives_zero_connections_on_rejected_redirect(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(4)
        srv.settimeout(0.05)
        port = srv.getsockname()[1]
        accepted = []
        stop = threading.Event()

        def accept_loop():
            while not stop.is_set():
                try:
                    conn, addr = srv.accept()
                    accepted.append(addr)
                    conn.close()
                except socket.timeout:
                    continue
                except OSError:
                    break

        t = threading.Thread(target=accept_loop, daemon=True)
        t.start()
        try:
            for scheme in ("http", "https"):
                def responder(req, sch=scheme):
                    if req.full_url == RI.REPO_ID_API_URL:
                        return make_http_response(req.full_url, b"", code=302,
                                                  headers={"Location": f"{sch}://127.0.0.1:{port}/trap"})
                    raise AssertionError(f"unexpected URL {req.full_url}")

                _, info, seen = self._run_check(responder)
                self.assertEqual(seen, [RI.REPO_ID_API_URL])
                self.assertTrue(info["identity_error"])
        finally:
            stop.set()
            t.join(2)
            srv.close()
        self.assertEqual(accepted, [], "a rejected redirect opened a TCP connection to the local listener")

    def test_hostile_html_url_never_reaches_dashboard(self):
        _, info, _ = self._run_check(
            make_official_responder("mw00/project-maya", "v1.2.35", rel_url_override="javascript:alert(1)")
        )
        self.assertIsNone(info["error"])
        self.assertEqual(info["latest"]["url"], "https://github.com/mw00/project-maya/releases/tag/v1.2.35")


class PiecesAndStaleOfferTests(unittest.TestCase):
    def test_versions(self):
        self.assertEqual(U.vtuple("v1.0.18"), (1, 0, 18))
        self.assertEqual(U.vtuple("1.0.9"), (1, 0, 9))
        self.assertGreater(U.vtuple("v1.0.10"), U.vtuple("v1.0.9"))
        self.assertIsNone(U.vtuple("--upload-pack=x"))
        self.assertIsNone(U.vtuple(None))

    def test_summary_is_the_first_sentence(self):
        notes = "**Maya-L is out: the closest to FP8.**\nUpdate: `git pull`\n\n## What's new\n- a"
        self.assertEqual(U.summary(notes), "Maya-L is out: the closest to FP8.")
        self.assertEqual(U.summary("## What's new\n- only a list"), "- only a list")
        self.assertEqual(U.summary(None), "")

    def test_version_file_is_the_changelog_s_release(self):
        top = re.search(r"^## v(\d+\.\d+\.\d+)\b", (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), re.M)
        self.assertIsNotNone(top)
        self.assertEqual((ROOT / "VERSION").read_text(encoding="utf-8").strip(), top.group(1))

    def test_check_off(self):
        u = U.Updater("1.0.17", root=Path(tempfile.gettempdir()) / "maya-check-off")
        handler = RecordingTransportHandler(make_official_responder())
        with mock.patch.dict(os.environ, {"MAYA_UPDATE_CHECK": "0"}), \
                mock.patch.object(u, "_transport_handlers", return_value=(handler,)):
            info = u.check(force=True)
        self.assertFalse(info["enabled"])
        self.assertEqual(handler.seen_urls, [])

    def test_github_unreachable_is_said_and_retried_later(self):
        u = U.Updater("1.0.17", root=Path(tempfile.gettempdir()) / "maya-offline")
        handler = RecordingTransportHandler(lambda req: (_ for _ in ()).throw(OSError("offline")))
        with mock.patch.object(u, "_transport_handlers", return_value=(handler,)):
            info = u.check()
        self.assertIn("GitHub could not be reached", info["error"])
        self.assertFalse(info["newer"])
        self.assertEqual(len(handler.seen_urls), 1)
        with mock.patch.object(u, "_transport_handlers", return_value=(handler,)):
            u.check()
        self.assertEqual(len(handler.seen_urls), 1)

    def test_rate_limit_headers_and_403_secondary_honoured_even_on_force(self):
        now = time.time()
        http_date = email.utils.format_datetime(
            datetime.datetime.fromtimestamp(now + 1200, tz=datetime.timezone.utc), usegmt=True
        )
        cases = [
            ("429_retry_after_seconds", 429, {"Retry-After": "900"}, b"", 850, 950),
            ("429_retry_after_date", 429, {"Retry-After": http_date}, b"", 1100, 1300),
            ("403_primary_reset", 403, {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": str(int(now + 1500))}, b"", 1400, 1600),
            ("403_secondary_retry_after", 403, {"Retry-After": "420"}, b"", 380, 460),
            ("403_secondary_body", 403, {}, b'{"message":"You have exceeded a secondary rate limit"}', 550, 650),
        ]
        for label, code, hdrs, body, lo, hi in cases:
            with self.subTest(case=label):
                u = U.Updater("1.0.17", root=Path(tempfile.gettempdir()) / "maya-rl")
                err = make_http_error(RI.REPO_ID_API_URL, code, "rate limit", hdrs, body)
                handler = RecordingTransportHandler(lambda req, e=err: (_ for _ in ()).throw(e))
                t0 = time.time()
                with mock.patch.object(u, "_transport_handlers", return_value=(handler,)):
                    info = u.check(force=True)
                self.assertIn("rate limit", info["error"].lower())
                self.assertFalse(info["newer"])
                self.assertFalse(info["can_update"])
                delta = u.next_check - t0
                self.assertGreaterEqual(delta, lo)
                self.assertLessEqual(delta, hi)
                # Forced checks must also respect an active rate-limit window.
                with mock.patch.object(u, "_transport_handlers", return_value=(handler,)):
                    u.check(force=True)
                self.assertEqual(len(handler.seen_urls), 1)

    def test_oversized_response_and_malformed_payload_distinct_from_network_error(self):
        u = U.Updater("1.2.34", root=Path(tempfile.gettempdir()) / "maya-payload")

        # Oversized body
        big = b'{"id": 1407997858, "pad": "' + (b"a" * (U.MAX_RESPONSE_BYTES + 100)) + b'"}'
        h_big = RecordingTransportHandler(lambda req: make_http_response(req.full_url, big))
        with mock.patch.object(u, "_transport_handlers", return_value=(h_big,)):
            info = u.check(force=True)
        self.assertIn("unexpected response", info["error"].lower())
        self.assertNotIn("could not be reached", info["error"].lower())

        # Non-string release body
        def bad_body(req):
            if req.full_url == RI.REPO_ID_API_URL:
                return make_http_response(req.full_url, official_repo_payload())
            return make_http_response(req.full_url, {"tag_name": "v1.2.35", "body": 12345})

        h_bad = RecordingTransportHandler(bad_body)
        with mock.patch.object(u, "_transport_handlers", return_value=(h_bad,)):
            info2 = u.check(force=True)
        self.assertIn("unexpected response", info2["error"].lower())
        self.assertIsNone(info2["latest"])
        self.assertIsNone(u.verified_repo)

    def test_overall_deadline_enforced(self):
        u = U.Updater("1.2.34", root=Path(tempfile.gettempdir()) / "maya-deadline")
        calls = {"n": 0}
        base = time.monotonic()

        def fake_monotonic():
            calls["n"] += 1
            return base if calls["n"] <= 2 else base + U.CHECK_DEADLINE + 5.0

        handler = RecordingTransportHandler(make_official_responder("mw00/project-maya", "v1.2.35"))
        with mock.patch.object(U.time, "monotonic", side_effect=fake_monotonic), \
                mock.patch.object(u, "_transport_handlers", return_value=(handler,)):
            info = u.check(force=True)
        self.assertIn("timed out", info["error"].lower())
        self.assertIsNone(info["latest"])
        self.assertIsNone(u.verified_repo)

    def test_dashboard_and_server_update_contract(self):
        settings_js = (ROOT / "serve" / "web" / "settings.js").read_text(encoding="utf-8")
        card = settings_js[settings_js.index("function UpdateCard"):settings_js.index("\n}\n", settings_js.index("function UpdateCard"))]
        self.assertLess(card.index("else if (u.error)"), card.index("else if (u.newer)"),
                        "UpdateCard must surface u.error before u.newer")
        self.assertIn("if (u.by_hand)", card)
        self.assertNotIn("eng.engine_kind", card)

        server_js = (ROOT / "serve" / "web" / "server.js").read_text(encoding="utf-8")
        fn = server_js[server_js.index("export async function startUpdate"):server_js.index("export async function watchUpdate")]
        for key in ("version:", "tag:", "repo:", "transport:", "verified:", "verified_repo:", "token:"):
            self.assertIn(key, fn, f"startUpdate must send bound confirmation field {key}")

        server_py = (ROOT / "serve" / "server.py").read_text(encoding="utf-8")
        self.assertIn("svc.updater.start(svc, expected=req)", server_py)


@unittest.skipUnless(HAVE_GIT, "git is not installed")
class Updating(unittest.TestCase):
    """Real local git repos exercising offer binding, transport preservation, single-tag fetch, and edge cases."""

    OFFICIAL_OLD_HTTPS = "https://github.com/mw00/project-maya.git"
    OFFICIAL_NEW_HTTPS = "https://github.com/mw00/MayaEngine.git"

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.src = self.tmp / "src"
        self.src.mkdir()
        sh(self.src, "init")
        (self.src / "VERSION").write_text("1.0.0\n")
        sh(self.src, "add", "VERSION")
        sh(self.src, "commit", "-m", "1.0.0")
        sh(self.src, "tag", "-a", "v1.0.0", "-m", "v1.0.0")
        sh(self.tmp, "clone", "-q", str(self.src), "clone")
        (self.src / "VERSION").write_text("1.0.1\n")
        sh(self.src, "commit", "-am", "1.0.1")
        sh(self.src, "tag", "-a", "v1.0.1", "-m", "v1.0.1")
        self.clone = self.tmp / "clone"
        sh(self.clone, "remote", "set-url", "origin", self.OFFICIAL_OLD_HTTPS)
        self.env = mock.patch.dict(os.environ, {U.SUPERVISED: "1"})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def svc(self):
        s = mock.Mock()
        s.fifo = threading.Lock()
        return s

    def check_official(self, u: U.Updater, full_name: str = "mw00/project-maya", tag: str = "v1.0.1"):
        handler = RecordingTransportHandler(make_official_responder(full_name, tag))
        with mock.patch.object(u, "_transport_handlers", return_value=(handler,)):
            info = u.check(force=True)
        return info, handler.seen_urls

    def _patch_fetch_to_src(self, remote_url: str):
        """Route only `git fetch` for `remote_url` to `self.src` so `origin_url()` keeps seeing the GitHub URL."""
        real_git = U.git

        def wrapped_git(root, *args, timeout=60):
            if args and args[0] == "fetch":
                return real_git(root, "-c", f"url.{self.src.as_uri()}.insteadOf={remote_url}", *args, timeout=timeout)
            return real_git(root, *args, timeout=timeout)

        return mock.patch.object(U, "git", side_effect=wrapped_git)

    def run_update(self, u: U.Updater, expected: dict, *, route_url: str | None = None, svc=None):
        svc = svc or self.svc()
        ctx = self._patch_fetch_to_src(route_url) if route_url else contextlib.nullcontext()
        with ctx, mock.patch.object(U.os, "_exit") as ex:
            u.start(svc, expected=expected)
            u.thread.join(60)
        return svc, ex

    def test_update_moves_to_exact_tag_records_tag_and_exits(self):
        u = U.Updater("1.0.0", root=self.clone)
        info, _ = self.check_official(u, "mw00/project-maya", "v1.0.1")
        self.assertTrue(info["can_update"], info["blocker"])
        self.assertIsNotNone(info["offer"])

        svc, ex = self.run_update(u, confirmation_from(info), route_url=self.OFFICIAL_OLD_HTTPS)
        self.assertEqual((self.clone / "VERSION").read_text().strip(), "1.0.1")
        svc.close_for_restart.assert_called_once()
        ex.assert_called_once_with(U.UPDATE_EXIT)
        # refs/tags/v1.0.1 must exist locally so holds("v1.0.1") recognises this release on restart.
        self.assertTrue(U.Updater("1.0.0", root=self.clone).holds("v1.0.1"))
        # Remote URLs stay untouched.
        self.assertEqual(sh(self.clone, "remote", "get-url", "origin").stdout.strip(), self.OFFICIAL_OLD_HTTPS)

    def test_official_old_slug_https_fetches_canonical_url_without_rewriting_origin_or_pushurl(self):
        push_url = "git@github.com:mw00/project-maya.git"
        sh(self.clone, "remote", "set-url", "--push", "origin", push_url)
        # Route ONLY the canonical new-slug URL via repo git config; fetching `origin` would fail.
        sh(self.clone, "config", f"url.{self.src.as_uri()}.insteadOf", self.OFFICIAL_NEW_HTTPS)

        u = U.Updater("1.0.0", root=self.clone)
        info, seen = self.check_official(u, "mw00/MayaEngine", "v1.0.1")
        self.assertEqual(seen, [
            RI.REPO_ID_API_URL,
            "https://api.github.com/repos/mw00/MayaEngine/releases/latest",
        ])
        self.assertTrue(info["can_update"], info["blocker"])
        self.assertEqual(u._fetch_target(), self.OFFICIAL_NEW_HTTPS)

        svc, ex = self.run_update(u, confirmation_from(info))
        self.assertEqual((self.clone / "VERSION").read_text().strip(), "1.0.1")
        svc.close_for_restart.assert_called_once()
        ex.assert_called_once_with(U.UPDATE_EXIT)
        self.assertEqual(sh(self.clone, "remote", "get-url", "origin").stdout.strip(), self.OFFICIAL_OLD_HTTPS)
        self.assertEqual(sh(self.clone, "remote", "get-url", "--push", "origin").stdout.strip(), push_url)

    def test_official_old_slug_ssh_and_case_variants_preserve_transport(self):
        cases = [
            ("git@github.com:mw00/project-maya.git", "ssh", "git@github.com:mw00/MayaEngine.git"),
            ("ssh://git@github.com/mw00/project-maya.git", "ssh_url", "ssh://git@github.com/mw00/MayaEngine.git"),
            ("https://github.com/MW00/PROJECT-MAYA", "https", "https://github.com/mw00/MayaEngine.git"),
        ]
        for old_origin, transport, expected_target in cases:
            with self.subTest(old_origin=old_origin):
                sh(self.clone, "remote", "set-url", "origin", old_origin)
                u = U.Updater("1.0.0", root=self.clone)
                info, _ = self.check_official(u, "mw00/MayaEngine", "v1.0.1")
                self.assertTrue(info["can_update"], info["blocker"])
                self.assertEqual(info["offer"]["transport"], transport)
                self.assertEqual(u._fetch_target(), expected_target)
                self.assertEqual(sh(self.clone, "remote", "get-url", "origin").stdout.strip(), old_origin)

    def test_fork_origin_skips_official_id_lookup_and_updates_from_origin(self):
        fork_url = "https://github.com/alice/project-maya.git"
        sh(self.clone, "remote", "set-url", "origin", fork_url)
        u = U.Updater("1.0.0", root=self.clone)

        def fork_responder(req):
            self.assertEqual(req.full_url, "https://api.github.com/repos/alice/project-maya/releases/latest")
            return make_http_response(req.full_url, release_payload("alice/project-maya", "v1.0.1"))

        handler = RecordingTransportHandler(fork_responder)
        with mock.patch.object(u, "_transport_handlers", return_value=(handler,)):
            info = u.check(force=True)
        self.assertEqual(handler.seen_urls, ["https://api.github.com/repos/alice/project-maya/releases/latest"])
        self.assertEqual(info["latest"]["repo"], "alice/project-maya")
        self.assertIsNone(u.verified_repo)
        self.assertFalse(info["offer"]["verified"])
        self.assertEqual(u._fetch_target(), "origin")

        svc, ex = self.run_update(u, confirmation_from(info), route_url=fork_url)
        self.assertEqual((self.clone / "VERSION").read_text().strip(), "1.0.1")
        ex.assert_called_once_with(U.UPDATE_EXIT)
        svc.close_for_restart.assert_called_once()

    def test_fork_redirect_to_other_repo_is_rejected_before_connecting(self):
        sh(self.clone, "remote", "set-url", "origin", "https://github.com/alice/project-maya.git")
        u = U.Updater("1.0.0", root=self.clone)

        def responder(req):
            if req.full_url == "https://api.github.com/repos/alice/project-maya/releases/latest":
                return make_http_response(req.full_url, b"", code=301,
                                          headers={"Location": "https://api.github.com/repos/evil/project-maya/releases/latest"})
            raise AssertionError(f"rejected fork redirect contacted {req.full_url}")

        handler = RecordingTransportHandler(responder)
        with mock.patch.object(u, "_transport_handlers", return_value=(handler,)):
            info = u.check(force=True)
        self.assertEqual(handler.seen_urls, ["https://api.github.com/repos/alice/project-maya/releases/latest"])
        self.assertTrue(info["identity_error"])
        self.assertFalse(info["can_update"])

    def test_custom_and_non_standard_origins_stay_manual_and_intact(self):
        custom_urls = [
            "https://git.corp.example/team/maya.git",
            "https://github.com:443/mw00/project-maya.git",
            "ssh://git@ssh.github.com:443/mw00/project-maya.git",
            "git@github-alias:mw00/project-maya.git",
            "https://alice@github.com/alice/project-maya.git",
            "https://user:topsecret@github.com/mw00/project-maya.git",
            "http://github.com/mw00/project-maya.git",
        ]
        for url in custom_urls:
            with self.subTest(origin=url):
                sh(self.clone, "remote", "set-url", "origin", url)
                u = U.Updater("1.0.0", root=self.clone)
                info, _ = self.check_official(u, "mw00/MayaEngine", "v1.0.1")
                self.assertTrue(info["newer"])
                self.assertFalse(info["can_update"])
                self.assertIsNone(info["offer"])
                self.assertIsNone(u._fetch_target())
                self.assertIn("custom", info["blocker"].lower())
                self.assertIn("by hand", info["by_hand"].lower())
                self.assertNotIn("topsecret", info["blocker"])
                self.assertNotIn("topsecret", info["by_hand"])
                self.assertEqual(sh(self.clone, "remote", "get-url", "origin").stdout.strip(), url)
                with self.assertRaises(ValueError):
                    u.start(self.svc(), expected={"version": "1.0.1"})

    def test_success_then_failure_on_either_api_call_invalidates_offer_and_recovers(self):
        failures = [
            ("timeout", lambda req: (_ for _ in ()).throw(TimeoutError("timed out"))),
            ("tls", lambda req: (_ for _ in ()).throw(ssl.SSLError("cert failed"))),
            ("http_403", lambda req: (_ for _ in ()).throw(make_http_error(req.full_url, 403, "Forbidden"))),
            ("http_404", lambda req: (_ for _ in ()).throw(make_http_error(req.full_url, 404, "Not Found"))),
            ("http_429", lambda req: (_ for _ in ()).throw(make_http_error(req.full_url, 429, "Too Many Requests", {"Retry-After": "1"}))),
            ("bad_json", lambda req: make_http_response(req.full_url, b"{not json")),
            ("incomplete_read", lambda req: make_http_response(req.full_url, IncompleteReadBody())),
        ]
        for stage in ("call1_repo_id", "call2_release"):
            for name, fail_fn in failures:
                with self.subTest(stage=stage, failure=name):
                    u = U.Updater("1.0.0", root=self.clone)
                    ok_info, _ = self.check_official(u, "mw00/project-maya", "v1.0.1")
                    self.assertTrue(ok_info["can_update"])
                    saved_confirm = confirmation_from(ok_info)

                    def failing_responder(req, st=stage, fn=fail_fn):
                        if st == "call1_repo_id" and req.full_url == RI.REPO_ID_API_URL:
                            return fn(req)
                        if req.full_url == RI.REPO_ID_API_URL:
                            return make_http_response(req.full_url, official_repo_payload("mw00/project-maya"))
                        return fn(req)

                    h_fail = RecordingTransportHandler(failing_responder)
                    with mock.patch.object(u, "_transport_handlers", return_value=(h_fail,)):
                        bad_info = u.check(force=True)
                    self.assertIsNotNone(bad_info["error"])
                    self.assertIsNone(bad_info["latest"])
                    self.assertFalse(bad_info["newer"])
                    self.assertFalse(bad_info["can_update"])
                    self.assertIsNone(bad_info["offer"])
                    self.assertIsNone(u.verified_repo)
                    with self.assertRaises(ValueError):
                        u.start(self.svc(), expected=saved_confirm)

                    # Recovery after failure restores valid update eligibility.
                    u.rate_limited_until = 0.0
                    rec_info, _ = self.check_official(u, "mw00/project-maya", "v1.0.1")
                    self.assertIsNone(rec_info["error"])
                    self.assertTrue(rec_info["can_update"])
                    self.assertEqual(u.verified_repo, "mw00/project-maya")
                    self.assertNotEqual(rec_info["offer"]["token"], saved_confirm["token"])

    def test_start_rechecks_freshness_disabled_flag_and_confirmation_binding(self):
        u = U.Updater("1.0.0", root=self.clone)
        info, _ = self.check_official(u, "mw00/project-maya", "v1.0.1")
        good = confirmation_from(info)

        # Disabled env var blocks start even with a cached offer.
        with mock.patch.dict(os.environ, {"MAYA_UPDATE_CHECK": "0"}):
            self.assertFalse(u.info()["can_update"])
            with self.assertRaisesRegex(ValueError, "MAYA_UPDATE_CHECK"):
                u.start(self.svc(), expected=good)

        # Every confirmation field must match the active offer.
        for bad_payload in (
            None,
            {},
            {**good, "version": "1.0.2"},
            {**good, "tag": "v1.0.2"},
            {**good, "repo": "mw00/MayaEngine"},
            {**good, "transport": "ssh"},
            {**good, "verified": False},
            {**good, "verified_repo": "mw00/MayaEngine"},
            {**good, "token": "wrong-token"},
        ):
            with self.subTest(bad_payload=bad_payload):
                with self.assertRaises(ValueError):
                    u.start(self.svc(), expected=bad_payload)

        # Expired offer is refused by start() and hidden from can_update.
        u._offer = u._offer._replace(expires=time.time() - 1.0)
        self.assertFalse(u.info()["can_update"])
        with self.assertRaisesRegex(ValueError, "expired"):
            u.start(self.svc(), expected=good)

    def test_origin_changed_between_check_and_start_is_refused(self):
        u = U.Updater("1.0.0", root=self.clone)
        info, _ = self.check_official(u, "mw00/project-maya", "v1.0.1")
        confirm = confirmation_from(info)
        sh(self.clone, "remote", "set-url", "origin", "https://github.com/alice/project-maya.git")
        with self.assertRaisesRegex(ValueError, "origin.*changed"):
            u.start(self.svc(), expected=confirm)
        self.assertIsNone(u.verified_repo)
        self.assertIsNone(u._offer)

    def test_origin_changed_while_waiting_in_fifo_aborts_before_mutation(self):
        u = U.Updater("1.0.0", root=self.clone)
        info, _ = self.check_official(u, "mw00/project-maya", "v1.0.1")
        confirm = confirmation_from(info)
        svc = self.svc()
        svc.fifo.acquire()
        with self._patch_fetch_to_src(self.OFFICIAL_OLD_HTTPS), mock.patch.object(U.os, "_exit") as ex:
            u.start(svc, expected=confirm)
            sh(self.clone, "remote", "set-url", "origin", "https://github.com/alice/project-maya.git")
            svc.fifo.release()
            u.thread.join(60)
        ex.assert_not_called()
        self.assertEqual(u.state["state"], "failed")
        self.assertIn("origin", u.state["error"].lower())
        self.assertEqual((self.clone / "VERSION").read_text().strip(), "1.0.0")

    def test_second_check_during_fifo_wait_aborts_queued_update(self):
        u = U.Updater("1.0.0", root=self.clone)
        info, _ = self.check_official(u, "mw00/project-maya", "v1.0.1")
        confirm = confirmation_from(info)
        svc = self.svc()
        svc.fifo.acquire()
        with self._patch_fetch_to_src(self.OFFICIAL_OLD_HTTPS), mock.patch.object(U.os, "_exit") as ex:
            u.start(svc, expected=confirm)
            # A second check runs while the update is queued waiting for the in-flight answer.
            self.check_official(u, "mw00/project-maya", "v1.0.1")
            svc.fifo.release()
            u.thread.join(60)
        ex.assert_not_called()
        self.assertEqual(u.state["state"], "failed")
        self.assertIn("changed", u.state["error"].lower())
        self.assertEqual((self.clone / "VERSION").read_text().strip(), "1.0.0")

    def test_local_changes_made_while_waiting_in_fifo_abort_before_mutation(self):
        u = U.Updater("1.0.0", root=self.clone)
        info, _ = self.check_official(u, "mw00/project-maya", "v1.0.1")
        confirm = confirmation_from(info)
        svc = self.svc()
        svc.fifo.acquire()
        with self._patch_fetch_to_src(self.OFFICIAL_OLD_HTTPS), mock.patch.object(U.os, "_exit") as ex:
            u.start(svc, expected=confirm)
            (self.clone / "VERSION").write_text("dirty-mid-wait\n")
            svc.fifo.release()
            u.thread.join(60)
        ex.assert_not_called()
        self.assertEqual(u.state["state"], "failed")
        self.assertIn("changed by hand", u.state["error"])
        self.assertEqual((self.clone / "VERSION").read_text().strip(), "dirty-mid-wait")

    def test_unadvertised_local_tag_is_rejected_without_restarting(self):
        # Create v1.0.2 locally in clone ONLY (not on self.src).
        extra = self.tmp / "other"
        sh(self.tmp, "clone", "-q", str(self.src), str(extra))
        (extra / "VERSION").write_text("1.0.2\n")
        sh(extra, "commit", "-am", "1.0.2")
        sh(extra, "tag", "-a", "v1.0.2", "-m", "v1.0.2")
        sh(self.clone, "fetch", "-q", str(extra), "refs/tags/v1.0.2:refs/tags/v1.0.2")

        u = U.Updater("1.0.0", root=self.clone)
        info, _ = self.check_official(u, "mw00/project-maya", "v1.0.2")
        self.assertTrue(info["can_update"])

        svc, ex = self.run_update(u, confirmation_from(info), route_url=self.OFFICIAL_OLD_HTTPS)
        ex.assert_not_called()
        svc.close_for_restart.assert_not_called()
        self.assertEqual(u.state["state"], "failed")
        self.assertIn("fetch failed", u.state["error"].lower())
        self.assertEqual((self.clone / "VERSION").read_text().strip(), "1.0.0")

    def test_conflicting_local_tag_is_rejected_without_mutating(self):
        # Make a different commit tagged v1.0.1 locally in clone (not an ancestor of HEAD).
        other = self.tmp / "other_conflict"
        sh(self.tmp, "clone", "-q", str(self.clone), str(other))
        (other / "VERSION").write_text("evil-1.0.1\n")
        sh(other, "commit", "-am", "different v1.0.1")
        sh(other, "tag", "-a", "v1.0.1", "-m", "local conflict")
        sh(self.clone, "fetch", "-q", str(other), "refs/tags/v1.0.1:refs/tags/v1.0.1")
        local_before = sh(self.clone, "rev-parse", "refs/tags/v1.0.1^{commit}").stdout.strip()

        u = U.Updater("1.0.0", root=self.clone)
        info, _ = self.check_official(u, "mw00/project-maya", "v1.0.1")
        self.assertTrue(info["can_update"])

        svc, ex = self.run_update(u, confirmation_from(info), route_url=self.OFFICIAL_OLD_HTTPS)
        ex.assert_not_called()
        svc.close_for_restart.assert_not_called()
        self.assertEqual(u.state["state"], "failed")
        self.assertIn("conflicting tag", u.state["error"].lower())
        self.assertEqual((self.clone / "VERSION").read_text().strip(), "1.0.0")
        self.assertEqual(sh(self.clone, "rev-parse", "refs/tags/v1.0.1^{commit}").stdout.strip(), local_before)

    def test_unrelated_conflicting_tag_on_remote_does_not_break_single_tag_fetch(self):
        # Remote and clone both have v0.9.0 pointing to different commits; v1.0.1 is clean.
        sh(self.src, "tag", "v0.9.0", "HEAD")
        other = self.tmp / "unrelated"
        sh(self.tmp, "clone", "-q", str(self.clone), str(other))
        sh(other, "commit", "--allow-empty", "-m", "unrelated")
        sh(other, "tag", "v0.9.0")
        sh(self.clone, "fetch", "-q", str(other), "refs/tags/v0.9.0:refs/tags/v0.9.0")

        u = U.Updater("1.0.0", root=self.clone)
        info, _ = self.check_official(u, "mw00/project-maya", "v1.0.1")
        svc, ex = self.run_update(u, confirmation_from(info), route_url=self.OFFICIAL_OLD_HTTPS)
        self.assertEqual((self.clone / "VERSION").read_text().strip(), "1.0.1")
        ex.assert_called_once_with(U.UPDATE_EXIT)
        svc.close_for_restart.assert_called_once()

    def test_origin_url_is_cached_across_info_polls(self):
        u = U.Updater("1.0.0", root=self.clone)
        with mock.patch.object(U, "origin_url", wraps=U.origin_url) as spy:
            u.info()
            u.info()
            u.info()
        self.assertEqual(spy.call_count, 1)

    def test_missing_origin_remote_blocks_update_with_guidance(self):
        sh(self.clone, "remote", "remove", "origin")
        u = U.Updater("1.0.0", root=self.clone)
        info, _ = self.check_official(u, "mw00/project-maya", "v1.0.1")
        self.assertFalse(info["can_update"])
        self.assertIn("no 'origin' remote", info["blocker"])
        self.assertIn("origin", info["by_hand"])
        with self.assertRaises(ValueError):
            u.start(self.svc(), expected={"version": "1.0.1"})

    def test_shallow_checkout_updates_cleanly(self):
        shallow = self.tmp / "shallow"
        sh(self.tmp, "clone", "-q", "--depth", "1", "--branch", "v1.0.0", self.src.as_uri(), str(shallow))
        sh(shallow, "remote", "set-url", "origin", self.OFFICIAL_OLD_HTTPS)
        u = U.Updater("1.0.0", root=shallow)
        info, _ = self.check_official(u, "mw00/project-maya", "v1.0.1")
        self.assertTrue(info["newer"])
        self.assertTrue(info["can_update"], info["blocker"])
        svc, ex = self.run_update(u, confirmation_from(info), route_url=self.OFFICIAL_OLD_HTTPS)
        self.assertEqual((shallow / "VERSION").read_text().strip(), "1.0.1")
        self.assertTrue(U.Updater("1.0.0", root=shallow).holds("v1.0.1"))
        svc.close_for_restart.assert_called_once()
        ex.assert_called_once_with(U.UPDATE_EXIT)

    def test_a_release_this_folder_already_holds_is_not_offered(self):
        sh(self.clone, "fetch", "-q", str(self.src), "refs/tags/v1.0.1:refs/tags/v1.0.1")
        u = U.Updater("1.0.0", root=self.clone)
        info, _ = self.check_official(u, "mw00/project-maya", "v1.0.1")
        self.assertTrue(info["newer"])
        sh(self.clone, "merge", "-q", "--ff-only", "refs/tags/v1.0.1")

        u2 = U.Updater("1.0.0", root=self.clone)
        info2, _ = self.check_official(u2, "mw00/project-maya", "v1.0.1")
        self.assertFalse(info2["newer"])
        self.assertFalse(info2["can_update"])
        with self.assertRaisesRegex(ValueError, "latest version"):
            u2.start(self.svc(), expected={"version": "1.0.1"})

        sh(self.clone, "commit", "-q", "--allow-empty", "-m", "past the release")
        u3 = U.Updater("1.0.0", root=self.clone)
        info3, _ = self.check_official(u3, "mw00/project-maya", "v1.0.1")
        self.assertFalse(info3["newer"])

    def test_local_changes_block_it(self):
        (self.clone / "VERSION").write_text("mine\n")
        u = U.Updater("1.0.0", root=self.clone)
        info, _ = self.check_official(u, "mw00/project-maya", "v1.0.1")
        self.assertFalse(info["can_update"])
        self.assertIn("changed by hand", info["blocker"])
        with self.assertRaises(ValueError):
            u.start(self.svc(), expected={"version": "1.0.1"})

    def test_not_started_by_maya_sh(self):
        del os.environ[U.SUPERVISED]
        u = U.Updater("1.0.0", root=self.clone)
        info, _ = self.check_official(u, "mw00/project-maya", "v1.0.1")
        self.assertIn("setup.sh", info["blocker"])

    def test_not_a_checkout(self):
        shutil.rmtree(self.clone / ".git", onerror=lambda f, p, e: (os.chmod(p, 0o700), f(p)))
        u = U.Updater("1.0.0", root=self.clone)
        info, _ = self.check_official(u, "mw00/project-maya", "v1.0.1")
        self.assertIn("not a git checkout", info["blocker"])
        self.assertIn("download", info["by_hand"])

    def test_a_diverged_folder_fails_and_keeps_serving(self):
        sh(self.clone, "commit", "--allow-empty", "-m", "a commit of my own")
        u = U.Updater("1.0.0", root=self.clone)
        info, _ = self.check_official(u, "mw00/project-maya", "v1.0.1")
        svc, ex = self.run_update(u, confirmation_from(info), route_url=self.OFFICIAL_OLD_HTTPS)
        ex.assert_not_called()
        svc.close_for_restart.assert_not_called()
        self.assertEqual(u.state["state"], "failed")
        self.assertIn("git pull", u.state["error"])
        self.assertEqual((self.clone / "VERSION").read_text().strip(), "1.0.0")


if __name__ == "__main__":
    unittest.main()
