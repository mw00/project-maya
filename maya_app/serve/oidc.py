# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/web-ui.md
"""Minimal standards-based OIDC Authorization Code + PKCE client for the Maya web UI.

Uses only the Python standard library: discovery, S256 PKCE, token exchange,
RS256 ID-token verification against JWKS (PKCS#1 v1.5 via modular verification),
optional userinfo, and short-lived server-side login flow state.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Mapping


class OidcError(RuntimeError):
    """A user-safe OIDC protocol or provider failure."""


def _b64u_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64u_decode(text: str) -> bytes:
    pad = "=" * ((4 - len(text) % 4) % 4)
    return base64.urlsafe_b64decode((text + pad).encode("ascii"))


def _is_loopback_host(host: str | None) -> bool:
    h = (host or "").strip().lower().strip("[]")
    return h in ("localhost", "127.0.0.1", "::1")


def _check_endpoint_url(url: str, *, what: str) -> str:
    parsed = urllib.parse.urlsplit(str(url or "").strip())
    scheme = parsed.scheme.lower()
    if scheme not in ("https", "http"):
        raise OidcError(f"OIDC {what} must be http(s)")
    if scheme == "http" and not _is_loopback_host(parsed.hostname):
        raise OidcError(f"OIDC {what} must use https unless loopback")
    if not parsed.hostname:
        raise OidcError(f"OIDC {what} has no host")
    return urllib.parse.urlunsplit(parsed._replace(fragment=""))


def _check_redirect_uri(url: str) -> str:
    text = str(url or "").strip()
    parsed = urllib.parse.urlsplit(text)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        raise OidcError("OIDC redirect_uri must be an http(s) URL with a host")
    if parsed.fragment or any(ch in text for ch in ("\r", "\n", "\x00")):
        raise OidcError("OIDC redirect_uri is invalid")
    return text


def _http_json(url: str, *, method: str = "GET", data: bytes | None = None,
               headers: Mapping[str, str] | None = None, timeout: float = 15.0) -> dict[str, Any]:
    req = urllib.request.Request(url, data=data, method=method, headers=dict(headers or {}))
    req.add_header("Accept", "application/json")
    req.add_header("User-Agent", "MayaEngine-OIDC/1.0")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read(4 * 1024 * 1024)
            doc = json.loads(raw.decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            body = exc.read(4096).decode("utf-8", "replace")
            parsed = json.loads(body)
            if isinstance(parsed, dict):
                detail = str(parsed.get("error_description") or parsed.get("error") or "")
        except Exception:
            pass
        raise OidcError(f"OIDC provider HTTP {exc.code}" + (f": {detail}" if detail else "")) from None
    except Exception as exc:
        raise OidcError(f"OIDC provider request failed: {exc}") from None
    if not isinstance(doc, dict):
        raise OidcError("OIDC provider returned a non-object JSON response")
    return doc


def _rsa_pkcs1_sha256_verify(n_b64: str, e_b64: str, signing_input: bytes, signature: bytes) -> bool:
    try:
        n_bytes = _b64u_decode(n_b64)
        e_bytes = _b64u_decode(e_b64)
    except Exception:
        return False
    n = int.from_bytes(n_bytes, "big")
    e = int.from_bytes(e_bytes, "big")
    if n <= 0 or e <= 1:
        return False
    k = (n.bit_length() + 7) // 8
    if k < 64 or len(signature) != k:
        return False
    s = int.from_bytes(signature, "big")
    if s >= n:
        return False
    em = pow(s, e, n).to_bytes(k, "big")
    digest = hashlib.sha256(signing_input).digest()
    # DER DigestInfo prefix for SHA-256 (RFC 8017 9.2).
    tail = bytes.fromhex("3031300d060960864801650304020105000420") + digest
    pad_len = k - len(tail) - 3
    if pad_len < 8:
        return False
    expected = b"\x00\x01" + (b"\xff" * pad_len) + b"\x00" + tail
    return hmac.compare_digest(em, expected)


class OidcClient:
    """OIDC Authorization Code + S256 PKCE relying party (stdlib only)."""

    def __init__(
        self,
        *,
        issuer: str,
        client_id: str,
        client_secret: str | None = None,
        provider_name: str = "SSO",
        scopes: tuple[str, ...] = ("openid", "profile", "email"),
        control_claim: str | None = None,
        control_values: tuple[str, ...] = (),
        redirect_uri: str | None = None,
        token_endpoint_auth_method: str | None = None,
        timeout: float = 15.0,
        clock_leeway_s: int = 60,
    ) -> None:
        self.issuer = _check_endpoint_url(str(issuer or "").strip().rstrip("/"), what="issuer").rstrip("/")
        self.client_id = str(client_id or "").strip()
        if not self.client_id:
            raise OidcError("OIDC client_id is required")
        self.client_secret = str(client_secret).strip() if client_secret else ""
        self.provider_name = str(provider_name or "SSO").strip() or "SSO"
        self.scopes = tuple(str(s).strip() for s in scopes if str(s).strip()) or ("openid", "profile", "email")
        self.control_claim = str(control_claim).strip() if control_claim else None
        self.control_values = tuple(str(v).strip().lower() for v in control_values if str(v).strip())
        self.redirect_uri = str(redirect_uri).strip() if redirect_uri else None
        method = str(token_endpoint_auth_method or "").strip().lower()
        if not method:
            method = "client_secret_post" if self.client_secret else "none"
        if method not in ("none", "client_secret_post", "client_secret_basic"):
            raise OidcError("OIDC token_endpoint_auth_method must be none, client_secret_post or client_secret_basic")
        if method != "none" and not self.client_secret:
            raise OidcError("OIDC token_endpoint_auth_method needs client_secret")
        self.token_endpoint_auth_method = method
        self.timeout = max(1.0, float(timeout))
        self.clock_leeway_s = max(0, int(clock_leeway_s))
        self._lock = threading.Lock()
        self._discovery: dict[str, Any] | None = None
        self._discovery_at = 0.0
        self._jwks: dict[str, Any] | None = None
        self._jwks_at = 0.0
        self._flows: dict[str, dict[str, Any]] = {}

    # -- discovery/JWKS (lazy, cached; never persisted) ------------------------------------------------
    def discovery(self, *, force: bool = False) -> dict[str, Any]:
        with self._lock:
            if not force and self._discovery is not None and time.monotonic() - self._discovery_at < 300.0:
                return dict(self._discovery)
        doc = _http_json(self.issuer + "/.well-known/openid-configuration", timeout=self.timeout)
        issuer = str(doc.get("issuer") or "").strip().rstrip("/")
        if issuer != self.issuer:
            raise OidcError("OIDC discovery issuer does not match configured issuer")
        for key, what in (
            ("authorization_endpoint", "authorization endpoint"),
            ("token_endpoint", "token endpoint"),
            ("jwks_uri", "JWKS URI"),
        ):
            doc[key] = _check_endpoint_url(str(doc.get(key) or ""), what=what)
        if doc.get("userinfo_endpoint"):
            doc["userinfo_endpoint"] = _check_endpoint_url(str(doc["userinfo_endpoint"]), what="userinfo endpoint")
        if doc.get("end_session_endpoint"):
            doc["end_session_endpoint"] = _check_endpoint_url(str(doc["end_session_endpoint"]), what="end-session endpoint")
        with self._lock:
            self._discovery = dict(doc)
            self._discovery_at = time.monotonic()
        return doc

    def jwks(self, *, force: bool = False) -> dict[str, Any]:
        with self._lock:
            if not force and self._jwks is not None and time.monotonic() - self._jwks_at < 300.0:
                return dict(self._jwks)
        doc = self.discovery()
        jwks = _http_json(str(doc["jwks_uri"]), timeout=self.timeout)
        keys = jwks.get("keys")
        if not isinstance(keys, list) or not keys:
            raise OidcError("OIDC JWKS has no keys")
        with self._lock:
            self._jwks = dict(jwks)
            self._jwks_at = time.monotonic()
        return jwks

    def _pick_jwk(self, kid: str | None, *, refresh: bool = False) -> dict[str, Any] | None:
        jwks = self.jwks(force=refresh)
        keys = [k for k in jwks.get("keys") or [] if isinstance(k, dict) and k.get("kty") == "RSA"]
        if kid:
            for k in keys:
                if str(k.get("kid") or "") == kid:
                    return k
            return None
        return keys[0] if len(keys) == 1 else None

    def verify_id_token(self, id_token: str, *, nonce: str | None) -> dict[str, Any]:
        try:
            parts = str(id_token or "").split(".")
            if len(parts) != 3:
                raise ValueError("not a JWT")
            header = json.loads(_b64u_decode(parts[0]).decode("utf-8"))
            payload = json.loads(_b64u_decode(parts[1]).decode("utf-8"))
            signature = _b64u_decode(parts[2])
        except Exception as exc:
            raise OidcError("OIDC id_token is malformed") from exc
        if not isinstance(header, dict) or not isinstance(payload, dict):
            raise OidcError("OIDC id_token is malformed")
        if header.get("alg") != "RS256":
            raise OidcError("OIDC id_token alg must be RS256")
        kid = str(header.get("kid") or "")
        jwk = self._pick_jwk(kid)
        if jwk is None and kid:
            jwk = self._pick_jwk(kid, refresh=True)
        if jwk is None:
            raise OidcError("OIDC id_token signing key not found in JWKS")
        signing_input = (parts[0] + "." + parts[1]).encode("ascii")
        if not _rsa_pkcs1_sha256_verify(str(jwk.get("n") or ""), str(jwk.get("e") or ""), signing_input, signature):
            raise OidcError("OIDC id_token signature is invalid")
        doc = self.discovery()
        now = int(time.time())
        leeway = self.clock_leeway_s
        if str(payload.get("iss") or "").rstrip("/") != str(doc.get("issuer") or "").rstrip("/"):
            raise OidcError("OIDC id_token issuer mismatch")
        aud = payload.get("aud")
        auds = [aud] if isinstance(aud, str) else list(aud) if isinstance(aud, list) else []
        if self.client_id not in [str(a) for a in auds]:
            raise OidcError("OIDC id_token audience mismatch")
        if len(auds) > 1 and payload.get("azp") not in (None, self.client_id):
            raise OidcError("OIDC id_token azp mismatch")
        exp = payload.get("exp")
        if not isinstance(exp, (int, float)) or (exp + leeway) < now:
            raise OidcError("OIDC id_token is expired")
        iat = payload.get("iat")
        if isinstance(iat, (int, float)) and iat > now + leeway:
            raise OidcError("OIDC id_token is not yet valid")
        nbf = payload.get("nbf")
        if isinstance(nbf, (int, float)) and nbf > now + leeway:
            raise OidcError("OIDC id_token is not yet valid")
        if nonce is not None and not hmac.compare_digest(str(payload.get("nonce") or ""), str(nonce)):
            raise OidcError("OIDC id_token nonce mismatch")
        if not str(payload.get("sub") or "").strip():
            raise OidcError("OIDC id_token has no sub")
        return payload

    # -- login flows -----------------------------------------------------------------------------------
    def start_login(self, *, return_to: str, redirect_uri: str) -> str:
        doc = self.discovery()
        redirect_uri = _check_redirect_uri(redirect_uri)
        state = secrets.token_urlsafe(32)
        nonce = secrets.token_urlsafe(24)
        verifier = secrets.token_urlsafe(48)
        challenge = _b64u_encode(hashlib.sha256(verifier.encode("ascii")).digest())
        now = time.monotonic()
        with self._lock:
            expired = [k for k, v in self._flows.items() if now - float(v.get("created") or 0) > 600.0]
            for k in expired:
                self._flows.pop(k, None)
            self._flows[state] = {
                "nonce": nonce,
                "verifier": verifier,
                "redirect_uri": redirect_uri,
                "return_to": return_to,
                "created": now,
            }
        params = {
            "response_type": "code",
            "client_id": self.client_id,
            "redirect_uri": redirect_uri,
            "scope": " ".join(self.scopes),
            "state": state,
            "nonce": nonce,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
        sep = "&" if "?" in doc["authorization_endpoint"] else "?"
        return doc["authorization_endpoint"] + sep + urllib.parse.urlencode(params)

    def complete_login(self, *, state: str, code: str, iss: str | None = None) -> dict[str, Any]:
        with self._lock:
            flow = self._flows.pop(str(state or ""), None)
        if not flow or (time.monotonic() - float(flow.get("created") or 0)) > 600.0:
            raise OidcError("OIDC login state is missing or expired")
        doc = self.discovery()
        if iss is not None and str(iss).strip().rstrip("/") != str(doc.get("issuer") or "").rstrip("/"):
            raise OidcError("OIDC authorization response issuer mismatch")
        form = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": flow["redirect_uri"],
            "client_id": self.client_id,
            "code_verifier": flow["verifier"],
        }
        headers = {"Content-Type": "application/x-www-form-urlencoded"}
        if self.token_endpoint_auth_method == "client_secret_post":
            form["client_secret"] = self.client_secret
        elif self.token_endpoint_auth_method == "client_secret_basic":
            raw = (self.client_id + ":" + self.client_secret).encode("utf-8")
            headers["Authorization"] = "Basic " + base64.b64encode(raw).decode("ascii")
        token_doc = _http_json(
            str(doc["token_endpoint"]),
            method="POST",
            data=urllib.parse.urlencode(form).encode("ascii"),
            headers=headers,
            timeout=self.timeout,
        )
        id_token = str(token_doc.get("id_token") or "")
        if not id_token:
            raise OidcError("OIDC token response has no id_token")
        claims = self.verify_id_token(id_token, nonce=str(flow["nonce"]))
        userinfo_endpoint = doc.get("userinfo_endpoint")
        access_token = str(token_doc.get("access_token") or "")
        if userinfo_endpoint and access_token:
            try:
                userinfo = _http_json(
                    str(userinfo_endpoint),
                    headers={"Authorization": "Bearer " + access_token},
                    timeout=self.timeout,
                )
                if str(userinfo.get("sub") or "") == str(claims.get("sub") or ""):
                    claims.update(userinfo)
            except Exception:
                # Userinfo is optional in OIDC Core; the verified ID token remains sufficient.
                pass
        subject = str(claims.get("sub") or "").strip()
        scope = "inference"
        if self.control_claim is None or not self.control_values:
            scope = "control"
        else:
            raw_val = claims.get(self.control_claim)
            values = raw_val if isinstance(raw_val, list) else [raw_val] if raw_val is not None else []
            if any(str(v).strip().lower() in self.control_values for v in values):
                scope = "control"
        display = (
            str(claims.get("preferred_username") or "").strip()
            or str(claims.get("email") or "").strip()
            or str(claims.get("name") or "").strip()
            or subject
        )
        return {
            "subject": subject,
            "owner_id": f"oidc:{doc['issuer']}:{subject}",
            "scope": scope,
            "display": display,
            "claims": claims,
            "return_to": str(flow.get("return_to") or "/"),
            "id_token": id_token,
        }
