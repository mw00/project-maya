# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""OIDC Authorization Code + PKCE client tests (stdlib-only mock provider)."""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

from maya_app import cli as maya_cli
from maya_app.serve import engine_process, http_server
from maya_app.serve.oidc import OidcClient, OidcError

# Test-only RSA key (generated for this unit test, never used outside it).
_JWK = {
    "n": "wtgpu9Ijh8lt2Rj5HLY7-DTN-jlANTdTh_tuJ5RdPmCq2QEJe9T7PZ2b2eGRSxbu3nXNAmqIMXNg8V6GcaAV5tfxjG5hj5Ws1TuIqH2sm0ICR_Y53mAKtE4Weih1h0tvqAaRndL3UzQ8JX3lyAZh_1etTfJLFZok0zDlID-Dv8iIzwDMYt5NA0v6dYhS6ArbR3MnsgDamjptsTjckmIlglmnxIZZGYfcJaezz9XmHL0ByNYO_1BNrAIuOwMfLxG_1tXeWr6gs0oUfJ9LpKh_5B8oQWvwcIZZhIRdLWLudbLWBVN9g3oVWlxPkr3GgZdrn8V50rj1j0gXJRpydjlGkQ",
    "e": "AQAB",
    "d": "BRxUY-fMJMikx_f-uMES65y-9lxAEeVEnKF8ry8WDwfME2sSi5v3hxM2Pk3LWNPeKhme6fxPXDSxi0M2dY6EZIyvekZ-6pw7b1Bjcj_xohTmKGsN84ZDYZ1Wu5eKFaVl5VtewGwDLryFA1q9BzUbpu3uzseXLpbfdmam6-SemQ4myRRYdIYeDgvEO8dErGxqMA1JGPbhwro7VdWt2dPH8NjC3jakB5pFt47pvdGcgXkGWPQT9eqZdb3LCNTno_7C6ueetS7KW_FxsITwGkWa7OH7K9eR4rcdOlAgefJyrVMeJr0ia5viWdqdao58PEMdvq_B3Fc1vCWRoRw89YvDLQ",
}


def _b64u(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _sign_jwt(payload: dict) -> str:
    header = _b64u(json.dumps({"alg": "RS256", "kid": "k1", "typ": "JWT"}, separators=(",", ":")).encode())
    body = _b64u(json.dumps(payload, separators=(",", ":")).encode())
    signing_input = (header + "." + body).encode("ascii")
    digest = hashlib.sha256(signing_input).digest()
    tail = bytes.fromhex("3031300d060960864801650304020105000420") + digest
    n = int.from_bytes(base64.urlsafe_b64decode(_JWK["n"] + "=="), "big")
    d = int.from_bytes(base64.urlsafe_b64decode(_JWK["d"] + "=="), "big")
    k = (n.bit_length() + 7) // 8
    em = b"\x00\x01" + (b"\xff" * (k - len(tail) - 3)) + b"\x00" + tail
    sig = pow(int.from_bytes(em, "big"), d, n).to_bytes(k, "big")
    return header + "." + body + "." + _b64u(sig)


class _OidcProvider:
    def __init__(self) -> None:
        self.port = 0
        self.issuer = ""
        provider = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # noqa: N802
                pass

            def _json(self, code: int, doc: dict) -> None:
                raw = json.dumps(doc).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):  # noqa: N802
                path = urlsplit(self.path).path
                if path == "/.well-known/openid-configuration":
                    return self._json(200, {
                        "issuer": provider.issuer,
                        "authorization_endpoint": provider.issuer + "/authorize",
                        "token_endpoint": provider.issuer + "/token",
                        "userinfo_endpoint": provider.issuer + "/userinfo",
                        "jwks_uri": provider.issuer + "/jwks",
                        "response_types_supported": ["code"],
                    })
                if path == "/jwks":
                    return self._json(200, {"keys": [{
                        "kty": "RSA", "kid": "k1", "use": "sig", "alg": "RS256",
                        "n": _JWK["n"], "e": _JWK["e"],
                    }]})
                if path == "/userinfo":
                    tok = (self.headers.get("Authorization") or "").removeprefix("Bearer ")
                    role = "owner" if tok.endswith(":owner") else "viewer"
                    sub = "42" if role == "owner" else "43"
                    return self._json(200, {
                        "sub": sub, "preferred_username": f"user{sub}", "groups": [role],
                    })
                return self._json(404, {"error": "not_found"})

            def do_POST(self):  # noqa: N802
                if urlsplit(self.path).path != "/token":
                    return self._json(404, {"error": "not_found"})
                length = int(self.headers.get("Content-Length") or "0")
                form = parse_qs(self.rfile.read(length).decode())
                code = (form.get("code") or [""])[0]
                verifier = (form.get("code_verifier") or [""])[0]
                parts = code.split(":")
                if not verifier or not form.get("client_id") or len(parts) != 3:
                    return self._json(400, {"error": "invalid_request"})
                role, nonce, challenge = parts
                if _b64u(hashlib.sha256(verifier.encode("ascii")).digest()) != challenge:
                    return self._json(400, {"error": "invalid_grant", "error_description": "PKCE verifier mismatch"})
                sub = "42" if role == "owner" else "43"
                now = int(__import__("time").time())
                id_token = _sign_jwt({
                    "iss": provider.issuer, "sub": sub, "aud": "maya-test",
                    "exp": now + 600, "iat": now, "nonce": nonce,
                    "preferred_username": f"user{sub}", "groups": ["owner" if role == "owner" else "viewer"],
                })
                return self._json(200, {
                    "access_token": f"access:{role}", "token_type": "Bearer",
                    "expires_in": 600, "id_token": id_token,
                })

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self._server.server_address[1])
        self.issuer = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2)


class WebAuthOidcTests(unittest.TestCase):
    def test_pkce_flow_and_control_claim_mapping(self) -> None:
        with _OidcProvider() as provider:
            client = OidcClient(
                issuer=provider.issuer,
                client_id="maya-test",
                provider_name="Test IdP",
                control_claim="groups",
                control_values=("owner",),
            )
            redirect_uri = "http://127.0.0.1:8080/auth/oidc/callback"

            def flow(code_role: str) -> tuple[dict, str, str, str]:
                url = client.start_login(return_to="/settings", redirect_uri=redirect_uri)
                q = parse_qs(urlsplit(url).query)
                self.assertEqual(q["code_challenge_method"], ["S256"])
                self.assertEqual(q["client_id"], ["maya-test"])
                state = q["state"][0]
                nonce = q["nonce"][0]
                challenge = q["code_challenge"][0]
                result = client.complete_login(
                    state=state,
                    code=f"{code_role}:{nonce}:{challenge}",
                    iss=provider.issuer,
                )
                return result, state, nonce, challenge

            owner, state, _, owner_challenge = flow("owner")
            self.assertEqual(owner["scope"], "control")
            self.assertEqual(owner["subject"], "42")
            self.assertTrue(owner["owner_id"].startswith("oidc:"))
            self.assertEqual(owner["return_to"], "/settings")

            viewer, _, _, _ = flow("viewer")
            self.assertEqual(viewer["scope"], "inference")

            with self.assertRaises(OidcError):
                client.complete_login(state=state, code="owner:replay:" + owner_challenge, iss=provider.issuer)
            url = client.start_login(return_to="/", redirect_uri=redirect_uri)
            q = parse_qs(urlsplit(url).query)
            with self.assertRaises(OidcError):
                client.complete_login(
                    state=q["state"][0],
                    code=f"owner:wrong-nonce:{q['code_challenge'][0]}",
                    iss=provider.issuer,
                )
            url = client.start_login(return_to="/", redirect_uri=redirect_uri)
            q = parse_qs(urlsplit(url).query)
            with self.assertRaises(OidcError):
                client.complete_login(
                    state=q["state"][0],
                    code=f"owner:{q['nonce'][0]}:{q['code_challenge'][0]}",
                    iss="https://evil.test",
                )


class _FakeEngine:
    model_id = "qwen4moe"
    max_context = 32768
    parallel = 1
    info = {"model": "qwen4moe"}

    def __init__(self) -> None:
        self.is_running = True

    def start(self) -> engine_process.ReadyHandshake:
        return engine_process.ReadyHandshake(max_context=self.max_context, parallel=self.parallel, can_stop=True, can_pause=True)

    def close(self) -> None:
        self.is_running = False

    def health(self) -> dict:
        return {"status": "ok" if self.is_running else "stopped", "running": self.is_running, "max_context": self.max_context, "parallel": self.parallel, "active_slots": 0}

    def generate(self, req, *, slot_timeout: float = 10.0):
        raise NotImplementedError

    def count_image_tokens(self, w: int, h: int, rgb: bytes) -> int:
        return 1


class _FakeTokenizer:
    eos_ids = (2,)
    think_end_id = 4

    def encode(self, text: str) -> list[int]:
        return [100]

    def decode(self, ids) -> str:
        return "hi"

    def decode_piece(self, tid: int) -> str:
        return "hi"

    def decode_token(self, tid: int) -> str:
        return "hi"


class WebAuthServerTests(unittest.TestCase):
    def _request(self, port: int, method: str, path: str, *, body=None, headers=None):
        hdrs = dict(headers or {})
        payload = None
        if body is not None:
            payload = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request(method, path, body=payload, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        status = resp.status
        headers_list = resp.getheaders()
        conn.close()
        return status, headers_list, raw

    @staticmethod
    def _header(headers, name: str) -> str:
        for k, v in headers:
            if k.lower() == name.lower():
                return v
        return ""

    @classmethod
    def _cookies(cls, headers) -> list[str]:
        return [v for k, v in headers if k.lower() == "set-cookie"]

    @staticmethod
    def _cookie_jar(set_cookies) -> str:
        return "; ".join(c.split(";", 1)[0] for c in set_cookies)

    def _start_server(
        self,
        root: Path,
        *,
        provider: _OidcProvider | None = None,
        with_keys: bool = True,
        trusted: tuple[str, ...] = (),
    ):
        srv = http_server.create_server(
            _FakeEngine(),  # type: ignore[arg-type]
            host="127.0.0.1",
            port=0,
            model_id="qwen4moe",
            tokenizer=_FakeTokenizer(),  # type: ignore[arg-type]
            enable_web_ui=False,
            api_key="api-key-123" if with_keys else None,
            control_api_key="ctrl-key-456" if with_keys else None,
            oidc_issuer=provider.issuer if provider is not None else None,
            oidc_client_id="maya-test" if provider is not None else None,
            oidc_provider_name="Test IdP",
            oidc_control_claim="groups",
            oidc_control_values=("owner",),
            trusted_networks=tuple(trusted),
            data_dir=root / "data",
            configs_dir=root / "configs",
            models_dir=root / "models",
            library_file=root / "library.json",
            settings_file=root / "settings.json",
            production=False,
        )
        srv.start_background()
        return srv, srv.bound_port

    def _browser_headers(self, port: int) -> dict[str, str]:
        return {"X-Maya-Requested-With": "MayaUI", "Origin": f"http://127.0.0.1:{port}"}

    def _login(self, port: int, provider: _OidcProvider, role: str = "owner"):
        headers = self._browser_headers(port)
        status, resp_headers, _ = self._request(port, "GET", "/auth/oidc/login?return=%2Fsettings", headers=headers)
        self.assertEqual(status, 302)
        location = self._header(resp_headers, "Location")
        query = parse_qs(urlsplit(location).query)
        login_cookies = self._cookies(resp_headers)
        state_cookie = next(c for c in login_cookies if c.startswith("maya_oidc_state="))
        self.assertIn("HttpOnly", state_cookie)
        self.assertIn("SameSite=Lax", state_cookie)
        self.assertIn("Max-Age=600", state_cookie)
        headers["Cookie"] = state_cookie.split(";", 1)[0]
        code = f"{role}:{query['nonce'][0]}:{query['code_challenge'][0]}"
        callback = "/auth/oidc/callback?" + urlencode({"code": code, "state": query["state"][0], "iss": provider.issuer})
        status, cb_headers, _ = self._request(port, "GET", callback, headers=headers)
        return status, cb_headers, query, location

    def _renew(self, port: int, cookie: str):
        headers = self._browser_headers(port)
        headers["Cookie"] = cookie
        status, resp_headers, raw = self._request(port, "POST", "/api/session", body={}, headers=headers)
        return status, resp_headers, (json.loads(raw) if raw else {})

    def _metrics(self, port: int, session: dict, cookie: str = ""):
        headers = self._browser_headers(port)
        headers["X-Maya-Session"] = str(session.get("session_token") or "")
        headers["X-Maya-CSRF"] = str(session.get("csrf_token") or "")
        if cookie:
            headers["Cookie"] = cookie
        return self._request(port, "GET", "/metrics", headers=headers)

    def test_server_oidc_login_renewal_scope_mapping_and_logout(self) -> None:
        with _OidcProvider() as provider:
            for with_keys in (True, False):
                with self.subTest(with_keys=with_keys), tempfile.TemporaryDirectory() as td:
                    srv, port = self._start_server(Path(td), provider=provider, with_keys=with_keys)
                    try:
                        status, headers, raw = self._request(port, "GET", "/api/auth/config")
                        self.assertEqual(status, 200)
                        cfg = json.loads(raw)
                        self.assertEqual(cfg["static_key"], with_keys)
                        self.assertEqual(cfg["oidc"]["provider"], "Test IdP")
                        self.assertFalse(cfg["trusted_network"])

                        status, cb_headers, query, location = self._login(port, provider, "owner")
                        self.assertTrue(location.startswith(provider.issuer + "/authorize?"))
                        self.assertEqual(query["client_id"], ["maya-test"])
                        self.assertEqual(query["code_challenge_method"], ["S256"])
                        self.assertEqual(query["scope"], ["openid profile email"])
                        self.assertEqual(
                            query["redirect_uri"],
                            [f"http://127.0.0.1:{port}/auth/oidc/callback"],
                        )
                        self.assertEqual(status, 302)
                        self.assertEqual(self._header(cb_headers, "Location"), "/settings")
                        set_cookies = self._cookies(cb_headers)
                        names = [c.split("=", 1)[0] for c in set_cookies]
                        self.assertEqual(names, ["maya_oidc_state", "maya_owner", "maya_session"])
                        self.assertIn("Max-Age=0", set_cookies[0])
                        for cookie in set_cookies[1:]:
                            self.assertIn("HttpOnly", cookie)
                            self.assertIn("SameSite=Strict", cookie)
                        self.assertIn("Max-Age=2592000", set_cookies[2])
                        jar = self._cookie_jar(set_cookies[1:])

                        status, renew_headers, session = self._renew(port, jar)
                        self.assertEqual(status, 200)
                        self.assertEqual(session["scope"], "control")
                        renew_cookies = self._cookies(renew_headers)
                        session_cookie = next(c for c in renew_cookies if c.startswith("maya_session="))
                        body = session_cookie.split("=", 1)[1].split(";", 1)[0].split(".", 1)[0]
                        payload = json.loads(base64.urlsafe_b64decode(body + "=" * ((4 - len(body) % 4) % 4)))
                        self.assertEqual(payload["m"], "oidc")
                        self.assertEqual(payload["s"], "control")
                        self.assertEqual(payload["i"], provider.issuer)
                        self.assertEqual(payload["u"], "42")

                        status, _, _ = self._metrics(port, session, jar)
                        self.assertEqual(status, 200)

                        status, viewer_headers, _, _ = self._login(port, provider, "viewer")
                        self.assertEqual(status, 302)
                        viewer_jar = self._cookie_jar(self._cookies(viewer_headers)[1:])
                        status, _, viewer_session = self._renew(port, viewer_jar)
                        self.assertEqual(status, 200)
                        self.assertEqual(viewer_session["scope"], "inference")
                        status, _, _ = self._metrics(port, viewer_session, viewer_jar)
                        self.assertEqual(status, 403)

                        headers = self._browser_headers(port)
                        headers["Cookie"] = jar
                        status, logout_headers, raw = self._request(port, "POST", "/api/session/logout", headers=headers)
                        self.assertEqual(status, 200)
                        self.assertTrue(json.loads(raw)["ok"])
                        cleared = self._cookies(logout_headers)
                        self.assertEqual(len(cleared), 2)
                        self.assertTrue(all("Max-Age=0" in c for c in cleared))

                        if with_keys:
                            # With no static keys, loopback bootstrap intentionally still works,
                            # so tampered-cookie rejection is asserted on the key-gated path.
                            raw_session = jar.split("maya_session=", 1)[1]
                            tampered = jar.replace(
                                "maya_session=" + raw_session,
                                "maya_session=" + raw_session[:-1] + ("A" if raw_session[-1] != "A" else "B"),
                            )
                            status, _, _ = self._renew(port, tampered)
                            self.assertEqual(status, 401)

                        # Callback without the browser-bound state cookie must fail closed.
                        headers = self._browser_headers(port)
                        status, login_headers, _ = self._request(port, "GET", "/auth/oidc/login?return=%2F", headers=headers)
                        self.assertEqual(status, 302)
                        login_query = parse_qs(urlsplit(self._header(login_headers, "Location")).query)
                        code = f"owner:{login_query['nonce'][0]}:{login_query['code_challenge'][0]}"
                        no_cookie_cb = "/auth/oidc/callback?" + urlencode({
                            "code": code,
                            "state": login_query["state"][0],
                            "iss": provider.issuer,
                        })
                        status, no_cookie_headers, _ = self._request(port, "GET", no_cookie_cb, headers=headers)
                        self.assertEqual(status, 302)
                        self.assertIn("auth_error=", self._header(no_cookie_headers, "Location"))
                        self.assertIn("OIDC%20login%20state%20is%20missing%20or%20expired", self._header(no_cookie_headers, "Location"))
                        no_cookie_cookies = self._cookies(no_cookie_headers)
                        self.assertTrue(any(c.startswith("maya_oidc_state=") and "Max-Age=0" in c for c in no_cookie_cookies))

                        status, bad_headers, _ = self._request(
                            port, "GET", "/auth/oidc/callback?code=x&state=bogus&iss=" + provider.issuer,
                            headers=self._browser_headers(port),
                        )
                        self.assertEqual(status, 302)
                        self.assertIn("auth_error=", self._header(bad_headers, "Location"))
                    finally:
                        srv.stop()

    def test_trusted_network_bootstrap_and_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            srv, port = self._start_server(Path(td), with_keys=True, trusted=("192.0.2.0/24",))
            try:
                status, _, raw = self._request(port, "GET", "/api/auth/config")
                self.assertEqual(status, 200)
                self.assertFalse(json.loads(raw)["trusted_network"])
                headers = self._browser_headers(port)
                headers["X-Forwarded-For"] = "192.0.2.5"
                status, _, _ = self._request(port, "POST", "/api/session", body={}, headers=headers)
                self.assertEqual(status, 401)
                status, _, _ = self._request(port, "GET", "/metrics", headers={"X-Forwarded-For": "192.0.2.5"})
                self.assertEqual(status, 401)
            finally:
                srv.stop()
        with tempfile.TemporaryDirectory() as td:
            srv, port = self._start_server(Path(td), with_keys=True, trusted=("127.0.0.0/8",))
            try:
                status, _, raw = self._request(port, "GET", "/api/auth/config")
                self.assertEqual(status, 200)
                self.assertTrue(json.loads(raw)["trusted_network"])
                status, _, raw = self._request(port, "POST", "/api/session", body={}, headers=self._browser_headers(port))
                self.assertEqual(status, 200)
                session = json.loads(raw)
                self.assertEqual(session["scope"], "control")
                status, _, _ = self._metrics(port, session)
                self.assertEqual(status, 200)
                status, _, _ = self._request(port, "GET", "/metrics")
                self.assertEqual(status, 200)
            finally:
                srv.stop()

    def test_invalid_trusted_network_config_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                self._start_server(Path(td), with_keys=True, trusted=("not-a-cidr",))


class WebAuthConfigTests(unittest.TestCase):
    def test_resolve_web_auth_config_and_env_overrides(self) -> None:
        cfg = {
            "server": {
                "auth": {
                    "trusted_networks": ["192.168.1.0/24"],
                    "oidc": {
                        "issuer": "https://idp.example.com",
                        "client_id": "mayaengine",
                        "client_secret": "secret",
                        "provider_name": "Company SSO",
                        "scopes": ["openid", "profile"],
                        "control_claim": "groups",
                        "control_values": ["maya-admins"],
                        "redirect_uri": "https://maya.example.com/auth/oidc/callback",
                        "token_endpoint_auth_method": "client_secret_post",
                    },
                }
            }
        }
        resolved = maya_cli.resolve_web_auth_config(cfg, {})
        self.assertEqual(resolved["oidc_issuer"], "https://idp.example.com")
        self.assertEqual(resolved["oidc_client_id"], "mayaengine")
        self.assertEqual(resolved["oidc_client_secret"], "secret")
        self.assertEqual(resolved["oidc_provider_name"], "Company SSO")
        self.assertEqual(resolved["oidc_scopes"], ("openid", "profile"))
        self.assertEqual(resolved["oidc_control_claim"], "groups")
        self.assertEqual(resolved["oidc_control_values"], ("maya-admins",))
        self.assertEqual(resolved["oidc_redirect_uri"], "https://maya.example.com/auth/oidc/callback")
        self.assertEqual(resolved["oidc_token_auth_method"], "client_secret_post")
        self.assertEqual(resolved["trusted_networks"], ("192.168.1.0/24",))

        overridden = maya_cli.resolve_web_auth_config(
            cfg,
            {
                "MAYA_OIDC_PROVIDER_NAME": "Env SSO",
                "MAYA_OIDC_CONTROL_VALUES": "admins, operators",
                "MAYA_TRUSTED_NETWORKS": "10.0.0.0/8 10.1.0.0/16",
            },
        )
        self.assertEqual(overridden["oidc_provider_name"], "Env SSO")
        self.assertEqual(overridden["oidc_control_values"], ("admins", "operators"))
        self.assertEqual(overridden["trusted_networks"], ("10.0.0.0/8", "10.1.0.0/16"))

        defaults = maya_cli.resolve_web_auth_config({}, {})
        self.assertIsNone(defaults["oidc_issuer"])
        self.assertIsNone(defaults["oidc_client_id"])
        self.assertEqual(defaults["oidc_provider_name"], "SSO")
        self.assertEqual(defaults["oidc_scopes"], ("openid", "profile", "email"))
        self.assertEqual(defaults["trusted_networks"], ())


if __name__ == "__main__":
    unittest.main()
