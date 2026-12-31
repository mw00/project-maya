# SPDX-License-Identifier: MIT
"""Resumable HTTP/HTTPS downloader for the Maya Goal-3 Fast Installer.

Supports:
- ``.part`` staging with HTTP ``Range: bytes=<offset>-`` resume
- ``206 Partial Content`` append resume and ``200 OK`` full restart
- Configurable exponential backoff retries on transient/network/5xx errors
- Ordered mirror list fallback
- Mandatory streaming SHA-256 verification prior to atomic promotion from ``.part``
"""

from __future__ import annotations

import http.client
import json
import os
import re
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple, Union

from .crypto import HashMismatchError, normalize_sha256, strict_json_loads, verify_sha256_file

RETRYABLE_HTTP_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})
REDIRECT_HTTP_STATUSES = frozenset({301, 302, 303, 307, 308})
_SENSITIVE_REDIRECT_HEADERS = frozenset({"authorization", "proxy-authorization", "cookie"})
_HOP_STRIP_HEADERS = frozenset({"host", "content-length", "content-type", "transfer-encoding"})

_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)
_CONTENT_RANGE_416_RE = re.compile(r"^bytes\s+\*/(\d+)$", re.IGNORECASE)


class DownloadError(Exception):
    """Raised when an HTTP/HTTPS download fails across retries and mirrors."""


class DownloadIntegrityError(DownloadError, HashMismatchError):
    """Raised when a downloaded artifact fails mandatory SHA-256 verification."""


class DownloadCancelledError(DownloadError):
    """Raised when a download is cancelled via Ctrl-C or cancel_event (#2245)."""


class DownloadCancelController:
    """Coordinates cancellation, active-download locking, and child reaping (#2245).

    - Tracks open HTTP responses so Ctrl-C / ``cancel()`` aborts underlying
      sockets immediately without hanging blocked ``resp.read()`` calls.
    - Tracks child ``subprocess.Popen`` handles and reaps them cleanly on cancel.
    - Holds an active-download lock across single and parallel downloads so
      ``cancel(wait=True)`` waits deterministically until all worker threads
      and child processes have exited.
    """

    def __init__(self, cancel_event: Optional[threading.Event] = None) -> None:
        self.event: threading.Event = cancel_event if cancel_event is not None else threading.Event()
        self._lock = threading.Lock()
        self.downloading = threading.Lock()
        self._idle_event = threading.Event()
        self._idle_event.set()
        self._active_downloads = 0
        self._active_responses: Set[Any] = set()
        self._active_processes: Set[subprocess.Popen[Any]] = set()

    @property
    def is_cancelled(self) -> bool:
        return self.event.is_set()

    @property
    def is_downloading(self) -> bool:
        return not self._idle_event.is_set()

    @contextmanager
    def hold_download_lock(self) -> Iterator[None]:
        """Hold the active-download lock while a download or batch is running (#2245)."""
        with self._lock:
            if self._active_downloads == 0:
                self._idle_event.clear()
                self.downloading.acquire()
            self._active_downloads += 1
        try:
            yield
        finally:
            with self._lock:
                self._active_downloads = max(0, self._active_downloads - 1)
                if self._active_downloads == 0:
                    self._idle_event.set()
                    if self.downloading.locked():
                        self.downloading.release()

    def wait_until_idle(self, timeout: Optional[float] = 10.0) -> bool:
        """Wait until all active download workers have exited and released the lock."""
        return self._idle_event.wait(timeout=timeout)

    def register(self, resp: Any) -> bool:
        """Track an open response; immediately closes it and returns False if already cancelled."""
        with self._lock:
            if self.event.is_set():
                close_now = True
            else:
                self._active_responses.add(resp)
                close_now = False
        if close_now:
            _close_response_quiet(resp)
            return False
        return True

    def unregister(self, resp: Any) -> None:
        with self._lock:
            self._active_responses.discard(resp)

    def register_process(self, proc: subprocess.Popen[Any]) -> bool:
        """Track a child process; immediately terminates & reaps it if already cancelled."""
        with self._lock:
            if self.event.is_set():
                reap_now = True
            else:
                self._active_processes.add(proc)
                reap_now = False
        if reap_now:
            _reap_process_quiet(proc)
            return False
        return True

    def unregister_process(self, proc: subprocess.Popen[Any]) -> None:
        with self._lock:
            self._active_processes.discard(proc)

    def cancel(self, *, wait: bool = False, timeout: float = 10.0) -> int:
        """Signal cancellation, abort active sockets, and reap tracked child processes.

        When ``wait=True``, waits up to ``timeout`` seconds for the active
        download lock to release so all worker threads have exited cleanly.
        """
        self.event.set()
        with self._lock:
            responses = list(self._active_responses)
            self._active_responses.clear()
            processes = list(self._active_processes)
            self._active_processes.clear()
        closed = 0
        for resp in responses:
            _abort_response_socket_quiet(resp)
            closed += 1
        for proc in processes:
            _reap_process_quiet(proc)
            closed += 1
        if wait:
            self.wait_until_idle(timeout=timeout)
        return closed

    def reset(self) -> None:
        """Clear cancellation flag once idle so the controller can be reused."""
        with self._lock:
            if self._active_downloads == 0:
                self.event.clear()

    def active_count(self) -> int:
        with self._lock:
            return len(self._active_responses)

    def active_process_count(self) -> int:
        with self._lock:
            return len(self._active_processes)


def _reap_process_quiet(proc: subprocess.Popen[Any], *, grace_s: float = 1.0) -> None:
    """Terminate and deterministically wait/reap a child process (#2245)."""
    if proc is None:
        return
    try:
        if proc.poll() is None:
            if os.name == "nt":
                proc.terminate()
            else:
                try:
                    pgid = os.getpgid(proc.pid)
                    if pgid == proc.pid:
                        os.killpg(pgid, signal.SIGTERM)
                    else:
                        proc.terminate()
                except OSError:
                    proc.terminate()
            try:
                proc.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                if os.name == "nt":
                    proc.kill()
                else:
                    try:
                        pgid = os.getpgid(proc.pid)
                        if pgid == proc.pid:
                            os.killpg(pgid, signal.SIGKILL)
                        else:
                            proc.kill()
                    except OSError:
                        proc.kill()
                try:
                    proc.wait(timeout=grace_s)
                except subprocess.TimeoutExpired:
                    pass
    except Exception:
        pass


def _abort_response_socket_quiet(resp: Any) -> None:
    """Shutdown/close only the underlying socket so a blocked reader thread wakes without racing HTTPResponse.fp."""
    if resp is None:
        return
    try:
        fp = getattr(resp, "fp", None)
        raw = getattr(fp, "raw", None) if fp is not None else None
        sock = getattr(raw, "_sock", None) if raw is not None else None
        if sock is not None:
            try:
                sock.shutdown(2)  # SHUT_RDWR
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
    except Exception:
        pass


def _close_response_quiet(resp: Any) -> None:
    """Close an HTTP response and its raw socket without raising (called by owning thread)."""
    if resp is None:
        return
    _abort_response_socket_quiet(resp)
    try:
        resp.close()
    except Exception:
        pass


def _interruptible_sleep(
    delay: float,
    *,
    sleep_fn: SleepFn,
    cancel_event: Optional[threading.Event],
) -> None:
    """Sleep for ``delay`` seconds, waking immediately if ``cancel_event`` is set."""
    if delay <= 0:
        return
    if cancel_event is not None and sleep_fn is time.sleep:
        if cancel_event.wait(delay):
            raise DownloadCancelledError("download cancelled during retry backoff")
        return
    sleep_fn(delay)
    if cancel_event is not None and cancel_event.is_set():
        raise DownloadCancelledError("download cancelled during retry backoff")


class _RetryableTransferError(Exception):
    """Internal marker for transient transfer failures eligible for backoff retry."""


@dataclass(frozen=True)
class DownloadConfig:
    """Tuning parameters for resumable HTTP/HTTPS downloads."""

    chunk_size: int = 256 * 1024
    timeout: float = 30.0
    max_retries: int = 3
    backoff_base: float = 0.5
    backoff_factor: float = 2.0
    backoff_max: float = 30.0
    user_agent: str = "maya-installer/1.0"
    cleanup_part_on_hash_mismatch: bool = True
    cleanup_part_on_cancel: bool = False
    allowed_schemes: Tuple[str, ...] = ("http", "https")
    max_redirects: int = 10
    allow_https_downgrade: bool = False
    redirect_validator: Optional[Callable[[str, str, int], None]] = None
    forbid_auto_redirect_opener: bool = False
    initial_url_validator: Optional[Callable[[str], Any]] = None

    def backoff_delay(self, attempt_index: int) -> float:
        """Return exponential backoff delay (seconds) for zero-based failure attempt."""
        delay = self.backoff_base * (self.backoff_factor ** attempt_index)
        return min(delay, self.backoff_max)


@dataclass(frozen=True)
class DownloadResult:
    """Metadata returned upon successful verified download promotion."""

    dest_path: Path
    url: str
    sha256: str
    size_bytes: int
    resumed_from: int
    attempts: int
    mirrors_tried: Tuple[str, ...]


@dataclass(frozen=True)
class DownloadTask:
    """Descriptor for one file in a concurrent ``download_many`` batch."""

    urls: Union[str, Sequence[str]]
    dest_path: Union[str, os.PathLike[str]]
    expected_sha256: str
    part_path: Optional[Union[str, os.PathLike[str]]] = None
    progress_callback: Optional[ProgressCallback] = None


ProgressCallback = Callable[[int, Optional[int]], None]
SleepFn = Callable[[float], None]


def _normalize_urls(urls: Union[str, Sequence[str]], allowed_schemes: Tuple[str, ...]) -> Tuple[str, ...]:
    raw_list = [urls] if isinstance(urls, str) else list(urls)
    if not raw_list:
        raise ValueError("at least one download URL is required")
    cleaned: List[str] = []
    for url in raw_list:
        if not isinstance(url, str) or not url.strip():
            raise ValueError(f"invalid URL: {url!r}")
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme.lower() not in allowed_schemes:
            raise ValueError(f"disallowed URL scheme {parsed.scheme!r} in {url!r}")
        if not parsed.netloc:
            raise ValueError(f"URL is missing network host: {url!r}")
        cleaned.append(url)
    return tuple(cleaned)


def _parse_content_range(header: Optional[str]) -> Optional[Tuple[int, int, Optional[int]]]:
    if not header:
        return None
    match = _CONTENT_RANGE_RE.match(header.strip())
    if not match:
        return None
    start = int(match.group(1))
    end = int(match.group(2))
    total_str = match.group(3)
    total = None if total_str == "*" else int(total_str)
    if end < start:
        return None
    return (start, end, total)


def _parse_416_total(header: Optional[str]) -> Optional[int]:
    if not header:
        return None
    match = _CONTENT_RANGE_416_RE.match(header.strip())
    if not match:
        return None
    return int(match.group(1))


def _unlink_quiet(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Suppress implicit urllib redirects so open_url_with_redirects enforces scheme/header/loop rules."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> Optional[urllib.request.Request]:
        return None


def _url_origin(parsed: urllib.parse.ParseResult) -> Tuple[str, str, int]:
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port
    if port is None:
        port = 443 if scheme == "https" else 80
    return (scheme, host, port)


def _validate_redirect_target(
    current_url: str,
    location: str,
    *,
    allowed_schemes: Tuple[str, ...],
    allow_https_downgrade: bool,
) -> str:
    target = location.strip()
    if not target:
        raise DownloadError(f"empty redirect Location header from {current_url}")
    next_url = urllib.parse.urljoin(current_url, target)
    cur_parsed = urllib.parse.urlparse(current_url)
    next_parsed = urllib.parse.urlparse(next_url)
    next_scheme = next_parsed.scheme.lower()
    if next_scheme not in allowed_schemes:
        raise DownloadError(
            f"disallowed redirect URL scheme {next_scheme!r} from {current_url} -> {next_url}"
        )
    if not next_parsed.netloc:
        raise DownloadError(f"redirect URL missing network host: {next_url!r}")
    if next_parsed.username is not None or next_parsed.password is not None or "@" in next_parsed.netloc:
        raise DownloadError(f"blocked embedded credentials in redirect URL: {next_url!r}")
    if (
        cur_parsed.scheme.lower() == "https"
        and next_scheme == "http"
        and not allow_https_downgrade
    ):
        raise DownloadError(
            f"blocked HTTPS-to-HTTP redirect downgrade: {current_url} -> {next_url}"
        )
    return next_url


def _build_redirect_headers(
    headers: Mapping[str, str],
    *,
    same_origin: bool,
    status_code: int,
) -> Dict[str, str]:
    next_headers: Dict[str, str] = {}
    for k, v in headers.items():
        kl = k.lower()
        if kl in _HOP_STRIP_HEADERS:
            continue
        if not same_origin and kl in _SENSITIVE_REDIRECT_HEADERS:
            continue
        if status_code == 303 and kl == "range":
            continue
        next_headers[k] = v
    return next_headers


def _assert_opener_disables_redirects(opener: urllib.request.OpenerDirector) -> None:
    """Reject any custom OpenerDirector that retains an auto-following HTTPRedirectHandler BEFORE opening."""
    handlers = getattr(opener, "handlers", None)
    if handlers is None:
        raise DownloadError("custom opener missing inspectable handlers list in official mode")
    for h in handlers:
        if isinstance(h, urllib.request.HTTPRedirectHandler) and not isinstance(h, _NoRedirectHandler):
            raise DownloadError(
                f"auto-following redirect handler {type(h).__name__} is forbidden in official mode"
            )


def _open_url(
    req: urllib.request.Request,
    *,
    timeout: float,
    opener: Optional[urllib.request.OpenerDirector],
    forbid_auto_redirect_opener: bool = False,
) -> Any:
    if opener is not None:
        if forbid_auto_redirect_opener:
            _assert_opener_disables_redirects(opener)
        return opener.open(req, timeout=timeout)
    return urllib.request.build_opener(_NoRedirectHandler()).open(req, timeout=timeout)


def open_url_with_redirects(
    url: str,
    *,
    headers: Mapping[str, str],
    config: DownloadConfig,
    timeout: Optional[float] = None,
    opener: Optional[urllib.request.OpenerDirector] = None,
    cancel_event: Optional[threading.Event] = None,
    method: str = "GET",
) -> Tuple[Any, str]:
    """Open an HTTP/HTTPS URL following 301/302/303/307/308 redirects safely.

    Enforces:
    - ``config.allowed_schemes`` on every hop (blocks ``file://``, ``ftp://``, etc.)
    - HTTPS-to-HTTP downgrade protection unless ``config.allow_https_downgrade`` is True
    - Exact loop detection and ``config.max_redirects`` hop ceiling
    - Preservation of ``Range`` and safe headers across 301/302/307/308 redirects
    - Stripping of ``Authorization``, ``Proxy-Authorization``, and ``Cookie`` on cross-origin hops
    """
    eff_timeout = config.timeout if timeout is None else timeout
    max_hops = max(0, int(config.max_redirects))
    current_url = url
    if config.initial_url_validator is not None:
        try:
            config.initial_url_validator(current_url)
        except Exception as exc:
            raise DownloadError(f"blocked initial URL {current_url!r}: {exc}") from exc
    current_headers = dict(headers)
    visited: Set[str] = {current_url}
    hops = 0

    while True:
        if cancel_event is not None and cancel_event.is_set():
            raise DownloadCancelledError(f"download cancelled before requesting {current_url}")
        req = urllib.request.Request(current_url, headers=current_headers, method=method)
        try:
            resp = _open_url(
                req,
                timeout=eff_timeout,
                opener=opener,
                forbid_auto_redirect_opener=config.forbid_auto_redirect_opener,
            )
        except urllib.error.HTTPError as exc:
            code = exc.code
            if code not in REDIRECT_HTTP_STATUSES:
                raise
            location = exc.headers.get("Location") if exc.headers else None
            exc.close()
            if cancel_event is not None and cancel_event.is_set():
                raise DownloadCancelledError(f"download cancelled during redirect from {current_url}") from exc
            if not location:
                raise DownloadError(
                    f"HTTP {code} redirect missing Location header from {current_url}"
                ) from exc
            next_url = _validate_redirect_target(
                current_url,
                location,
                allowed_schemes=config.allowed_schemes,
                allow_https_downgrade=config.allow_https_downgrade,
            )
            if config.redirect_validator is not None:
                try:
                    config.redirect_validator(current_url, next_url, code)
                except Exception as exc_val:
                    raise DownloadError(
                        f"blocked HTTP {code} redirect {current_url} -> {next_url}: {exc_val}"
                    ) from exc_val
            if next_url in visited:
                raise DownloadError(f"redirect loop detected: {current_url} -> {next_url}") from exc
            hops += 1
            if hops > max_hops:
                raise DownloadError(
                    f"too many redirects (>{max_hops}) starting from {url}"
                ) from exc
            same_origin = _url_origin(urllib.parse.urlparse(current_url)) == _url_origin(
                urllib.parse.urlparse(next_url)
            )
            current_headers = _build_redirect_headers(
                current_headers,
                same_origin=same_origin,
                status_code=code,
            )
            visited.add(next_url)
            current_url = next_url
            continue

        # Validate effective URL in case a caller-supplied opener followed redirects internally.
        effective_url = current_url
        geturl = getattr(resp, "geturl", None)
        if callable(geturl):
            try:
                resolved = str(geturl() or "")
            except Exception:
                resolved = ""
            if resolved and resolved != current_url:
                if config.forbid_auto_redirect_opener:
                    _close_response_quiet(resp)
                    raise DownloadError(
                        f"auto-following redirect opener is forbidden in official mode ({current_url} -> {resolved})"
                    )
                try:
                    effective_url = _validate_redirect_target(
                        current_url,
                        resolved,
                        allowed_schemes=config.allowed_schemes,
                        allow_https_downgrade=config.allow_https_downgrade,
                    )
                    if config.redirect_validator is not None:
                        config.redirect_validator(current_url, effective_url, 302)
                except Exception as exc_eff:
                    _close_response_quiet(resp)
                    if isinstance(exc_eff, DownloadError):
                        raise
                    raise DownloadError(
                        f"blocked effective redirect URL {current_url} -> {resolved}: {exc_eff}"
                    ) from exc_eff
        return (resp, effective_url)


def _fsync_parent_dir(path: Path) -> None:
    if os.name == "nt":
        return
    try:
        fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _transfer_once(
    url: str,
    part_path: Path,
    *,
    config: DownloadConfig,
    progress_callback: Optional[ProgressCallback],
    opener: Optional[urllib.request.OpenerDirector],
    cancel_event: Optional[threading.Event] = None,
    controller: Optional[DownloadCancelController] = None,
    expected_size: Optional[int] = None,
) -> Tuple[int, int, str]:
    """Perform a single HTTP GET (with Range resume if ``.part`` exists).

    Returns ``(resumed_from_offset, final_part_size, final_url)``.
    Raises ``_RetryableTransferError`` on transient errors, ``DownloadCancelledError``
    when cancelled via ``cancel_event``/``controller``, or ``DownloadError``
    on non-retryable HTTP status codes or signed size mismatches.
    """
    if cancel_event is not None and cancel_event.is_set():
        raise DownloadCancelledError(f"download cancelled before requesting {url}")

    if expected_size is not None:
        if not isinstance(expected_size, int) or isinstance(expected_size, bool) or expected_size <= 0:
            raise DownloadError(f"invalid expected download size {expected_size!r} for {url}")

    existing_size = part_path.stat().st_size if part_path.is_file() else 0
    if expected_size is not None and existing_size > expected_size:
        _unlink_quiet(part_path)
        existing_size = 0
    if expected_size is not None and existing_size == expected_size:
        if progress_callback is not None:
            progress_callback(existing_size, expected_size)
        return (existing_size, existing_size, url)
    headers: Dict[str, str] = {"User-Agent": config.user_agent}
    if existing_size > 0:
        headers["Range"] = f"bytes={existing_size}-"

    try:
        resp, final_url = open_url_with_redirects(
            url,
            headers=headers,
            config=config,
            timeout=config.timeout,
            opener=opener,
            cancel_event=cancel_event,
            method="GET",
        )
    except KeyboardInterrupt:
        if controller is not None:
            controller.cancel()
        elif cancel_event is not None:
            cancel_event.set()
        raise
    except urllib.error.HTTPError as exc:
        try:
            code = exc.code
            content_range = exc.headers.get("Content-Range") if exc.headers else None
        finally:
            exc.close()

        if cancel_event is not None and cancel_event.is_set():
            raise DownloadCancelledError(f"download cancelled for {url}") from exc
        if code == 416 and existing_size > 0:
            total = _parse_416_total(content_range)
            if total is not None and total == existing_size:
                if progress_callback is not None:
                    progress_callback(existing_size, total)
                return (existing_size, existing_size, url)
            _unlink_quiet(part_path)
            raise _RetryableTransferError(
                f"HTTP 416 Range Not Satisfiable for {url}; reset .part and retrying"
            )
        if code in RETRYABLE_HTTP_STATUSES:
            raise _RetryableTransferError(f"HTTP {code} from {url}")
        raise DownloadError(f"HTTP {code} from {url}")
    except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
        if cancel_event is not None and cancel_event.is_set():
            raise DownloadCancelledError(f"download cancelled for {url}") from exc
        raise _RetryableTransferError(f"network error from {url}: {exc}") from exc

    if controller is not None and not controller.register(resp):
        raise DownloadCancelledError(f"download cancelled for {url}")

    try:
        with resp:
            if cancel_event is not None and cancel_event.is_set():
                raise DownloadCancelledError(f"download cancelled for {url}")

            status = getattr(resp, "status", None)
            if status is None:
                status = resp.getcode()

            content_length_hdr = resp.headers.get("Content-Length")
            expected_body_len: Optional[int] = None
            if content_length_hdr is not None:
                try:
                    expected_body_len = int(content_length_hdr.strip())
                except ValueError:
                    expected_body_len = None

            if status == 206:
                parsed_range = _parse_content_range(resp.headers.get("Content-Range"))
                if parsed_range is None or parsed_range[0] != existing_size:
                    _unlink_quiet(part_path)
                    raise _RetryableTransferError(
                        f"mismatched Content-Range {resp.headers.get('Content-Range')!r} "
                        f"for requested offset {existing_size} from {url}"
                    )
                start_offset, end_offset, total_bytes = parsed_range
                if expected_body_len is None:
                    expected_body_len = (end_offset - start_offset) + 1
                mode = "ab"
                resumed_from = existing_size
                written_total = existing_size
            elif status == 200:
                mode = "wb"
                resumed_from = 0
                written_total = 0
                total_bytes = expected_body_len
            else:
                if status in RETRYABLE_HTTP_STATUSES:
                    raise _RetryableTransferError(f"unexpected retryable HTTP {status} from {url}")
                raise DownloadError(f"unexpected HTTP {status} from {url}")

            if expected_size is not None and total_bytes is not None and total_bytes != expected_size:
                _unlink_quiet(part_path)
                raise DownloadError(
                    f"signed size mismatch from {url}: header reports {total_bytes} bytes, expected {expected_size}"
                )

            received_this_resp = 0
            part_path.parent.mkdir(parents=True, exist_ok=True)
            cancelled_interrupted = False
            with part_path.open(mode) as fh:
                try:
                    while True:
                        if cancel_event is not None and cancel_event.is_set():
                            cancelled_interrupted = True
                            raise DownloadCancelledError(
                                f"download cancelled for {url} after {received_this_resp} bytes"
                            )
                        chunk = resp.read(config.chunk_size)
                        if not chunk:
                            if cancel_event is not None and cancel_event.is_set():
                                cancelled_interrupted = True
                                raise DownloadCancelledError(
                                    f"download cancelled for {url} after {received_this_resp} bytes"
                                )
                            break
                        if expected_size is not None and (written_total + len(chunk)) > expected_size:
                            fh.flush()
                            _unlink_quiet(part_path)
                            raise DownloadError(
                                f"download from {url} exceeded signed length ({written_total + len(chunk)} > {expected_size})"
                            )
                        fh.write(chunk)
                        received_this_resp += len(chunk)
                        written_total += len(chunk)
                        if progress_callback is not None:
                            progress_callback(written_total, total_bytes)
                except KeyboardInterrupt:
                    cancelled_interrupted = True
                    fh.flush()
                    os.fsync(fh.fileno())
                    if controller is not None:
                        controller.cancel()
                    elif cancel_event is not None:
                        cancel_event.set()
                    raise
                except DownloadCancelledError:
                    cancelled_interrupted = True
                    fh.flush()
                    os.fsync(fh.fileno())
                    raise
                except http.client.IncompleteRead as exc:
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled_interrupted = True
                        fh.flush()
                        os.fsync(fh.fileno())
                        raise DownloadCancelledError(
                            f"download cancelled for {url} after {received_this_resp} bytes"
                        ) from exc
                    if exc.partial:
                        fh.write(exc.partial)
                        received_this_resp += len(exc.partial)
                        written_total += len(exc.partial)
                        if progress_callback is not None:
                            progress_callback(written_total, total_bytes)
                    fh.flush()
                    os.fsync(fh.fileno())
                    raise _RetryableTransferError(
                        f"incomplete read from {url} after {received_this_resp} bytes"
                    ) from exc
                except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError, ValueError, AttributeError) as exc:
                    fh.flush()
                    os.fsync(fh.fileno())
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled_interrupted = True
                        raise DownloadCancelledError(
                            f"download cancelled for {url} after {received_this_resp} bytes"
                        ) from exc
                    if isinstance(exc, AttributeError):
                        raise
                    raise _RetryableTransferError(
                        f"stream error from {url} after {received_this_resp} bytes: {exc}"
                    ) from exc

                fh.flush()
                os.fsync(fh.fileno())

            if cancelled_interrupted and config.cleanup_part_on_cancel:
                _unlink_quiet(part_path)

            if expected_body_len is not None and received_this_resp < expected_body_len:
                if cancel_event is not None and cancel_event.is_set():
                    if config.cleanup_part_on_cancel:
                        _unlink_quiet(part_path)
                    raise DownloadCancelledError(
                        f"download cancelled for {url} after {received_this_resp} bytes"
                    )
                raise _RetryableTransferError(
                    f"truncated transfer from {url}: got {received_this_resp} of {expected_body_len} bytes"
                )

            if expected_size is not None and written_total != expected_size:
                _unlink_quiet(part_path)
                raise DownloadError(
                    f"signed size mismatch from {url}: got {written_total} bytes, expected {expected_size}"
                )

            return (resumed_from, written_total, final_url)
    except (KeyboardInterrupt, DownloadCancelledError):
        if config.cleanup_part_on_cancel:
            _unlink_quiet(part_path)
        raise
    finally:
        if controller is not None:
            controller.unregister(resp)
        _close_response_quiet(resp)


def download_file(
    urls: Union[str, Sequence[str]],
    dest_path: Union[str, os.PathLike[str]],
    expected_sha256: str,
    *,
    expected_size: Optional[int] = None,
    config: Optional[DownloadConfig] = None,
    part_path: Optional[Union[str, os.PathLike[str]]] = None,
    progress_callback: Optional[ProgressCallback] = None,
    sleep_fn: SleepFn = time.sleep,
    opener: Optional[urllib.request.OpenerDirector] = None,
    cancel_event: Optional[threading.Event] = None,
    controller: Optional[DownloadCancelController] = None,
) -> DownloadResult:
    """Download an artifact with ``.part`` resume, retries, mirror failover, signed length, and SHA-256 verification.

    The artifact is never promoted to ``dest_path`` until its streaming byte length
    (when ``expected_size`` is set) and SHA-256 digest match. If verification fails,
    the corrupt ``.part`` file is removed (unless disabled in config) and the next
    mirror is attempted or ``DownloadIntegrityError`` is raised.
    Supports Ctrl-C / ``cancel_event`` clean stream reaping (#2245).
    """
    cfg = config or DownloadConfig()
    expected = normalize_sha256(expected_sha256)
    mirror_urls = _normalize_urls(urls, cfg.allowed_schemes)
    ctrl = controller if controller is not None else DownloadCancelController(cancel_event)
    eff_cancel = ctrl.event

    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(part_path) if part_path is not None else dest.with_name(dest.name + ".part")
    staging.parent.mkdir(parents=True, exist_ok=True)

    with ctrl.hold_download_lock():
        return _download_file_locked(
            mirror_urls,
            dest,
            staging,
            expected,
            expected_size=expected_size,
            cfg=cfg,
            progress_callback=progress_callback,
            sleep_fn=sleep_fn,
            opener=opener,
            ctrl=ctrl,
        )


def _download_file_locked(
    mirror_urls: Tuple[str, ...],
    dest: Path,
    staging: Path,
    expected: str,
    *,
    expected_size: Optional[int] = None,
    cfg: DownloadConfig,
    progress_callback: Optional[ProgressCallback],
    sleep_fn: SleepFn,
    opener: Optional[urllib.request.OpenerDirector],
    ctrl: DownloadCancelController,
) -> DownloadResult:
    eff_cancel = ctrl.event
    total_attempts = 0
    mirrors_tried: List[str] = []
    errors: List[str] = []
    last_integrity_err: Optional[HashMismatchError] = None

    for url in mirror_urls:
        if eff_cancel.is_set():
            raise DownloadCancelledError(f"download cancelled before mirror {url}")
        mirrors_tried.append(url)
        max_attempts_this_mirror = max(1, cfg.max_retries + 1)
        resumed_max = 0

        for attempt_idx in range(max_attempts_this_mirror):
            if eff_cancel.is_set():
                raise DownloadCancelledError(f"download cancelled before attempt {attempt_idx + 1}")
            total_attempts += 1
            try:
                resumed_from, final_size, resolved_url = _transfer_once(
                    url,
                    staging,
                    config=cfg,
                    progress_callback=progress_callback,
                    opener=opener,
                    cancel_event=eff_cancel,
                    controller=ctrl,
                    expected_size=expected_size,
                )
                if resumed_from > resumed_max:
                    resumed_max = resumed_from
            except (KeyboardInterrupt, DownloadCancelledError):
                ctrl.cancel()
                raise
            except _RetryableTransferError as exc:
                errors.append(str(exc))
                if attempt_idx + 1 < max_attempts_this_mirror:
                    delay = cfg.backoff_delay(attempt_idx)
                    _interruptible_sleep(delay, sleep_fn=sleep_fn, cancel_event=eff_cancel)
                    continue
                break
            except DownloadError as exc:
                errors.append(str(exc))
                break

            if eff_cancel.is_set():
                raise DownloadCancelledError("download cancelled before SHA-256 verification")

            # Transfer completed: mandatory streaming SHA-256 verification before atomic promotion.
            try:
                verified_digest = verify_sha256_file(staging, expected)
            except HashMismatchError as exc:
                last_integrity_err = exc
                errors.append(str(exc))
                if cfg.cleanup_part_on_hash_mismatch:
                    _unlink_quiet(staging)
                # Move on to next mirror rather than retrying the same corrupt mirror.
                break

            if expected_size is not None:
                actual_size = staging.stat().st_size
                if actual_size != expected_size:
                    _unlink_quiet(staging)
                    errors.append(f"signed size mismatch for {dest.name}: expected {expected_size}, got {actual_size}")
                    break

            os.replace(staging, dest)
            _fsync_parent_dir(dest)
            return DownloadResult(
                dest_path=dest,
                url=resolved_url,
                sha256=verified_digest,
                size_bytes=final_size,
                resumed_from=resumed_max,
                attempts=total_attempts,
                mirrors_tried=tuple(mirrors_tried),
            )

    if last_integrity_err is not None:
        raise DownloadIntegrityError(
            f"integrity verification failed across {len(mirrors_tried)} mirror(s): {last_integrity_err}",
            expected=last_integrity_err.expected,
            actual=last_integrity_err.actual,
        ) from last_integrity_err

    raise DownloadError(
        f"failed to download {dest.name} from {len(mirrors_tried)} mirror(s): "
        + "; ".join(errors[-4:])
    )


def download_many(
    tasks: Sequence[DownloadTask],
    *,
    max_workers: int = 4,
    config: Optional[DownloadConfig] = None,
    sleep_fn: SleepFn = time.sleep,
    opener: Optional[urllib.request.OpenerDirector] = None,
    cancel_event: Optional[threading.Event] = None,
    controller: Optional[DownloadCancelController] = None,
) -> List[DownloadResult]:
    """Download multiple verified files concurrently with deterministic Ctrl-C reaping (#2245).

    If ``KeyboardInterrupt`` arrives or ``cancel_event`` is set (or any worker
    fails), ``controller.cancel()`` immediately closes all active HTTP response
    streams and every worker thread is deterministically joined before raising,
    leaving zero orphan threads and zero leaked ``.part`` handles.
    """
    if not tasks:
        return []
    worker_count = max(1, min(int(max_workers), len(tasks)))
    ctrl = controller if controller is not None else DownloadCancelController(cancel_event)
    eff_cancel = ctrl.event

    results: List[Optional[DownloadResult]] = [None] * len(tasks)
    errors: List[Tuple[int, BaseException]] = []
    idx_lock = threading.Lock()
    err_lock = threading.Lock()
    next_idx = [0]

    def _worker() -> None:
        while not eff_cancel.is_set():
            with idx_lock:
                i = next_idx[0]
                if i >= len(tasks):
                    return
                next_idx[0] = i + 1
            task = tasks[i]
            try:
                res = download_file(
                    task.urls,
                    task.dest_path,
                    task.expected_sha256,
                    config=config,
                    part_path=task.part_path,
                    progress_callback=task.progress_callback,
                    sleep_fn=sleep_fn,
                    opener=opener,
                    cancel_event=eff_cancel,
                    controller=ctrl,
                )
                results[i] = res
            except BaseException as exc:  # noqa: BLE001
                with err_lock:
                    errors.append((i, exc))
                ctrl.cancel()
                return

    threads: List[threading.Thread] = []
    with ctrl.hold_download_lock():
        try:
            for w in range(worker_count):
                t = threading.Thread(
                    target=_worker,
                    name=f"maya-download-worker-{w}",
                    daemon=True,
                )
                threads.append(t)
                t.start()

            # Poll join with short timeout so KeyboardInterrupt on main thread is prompt.
            while any(t.is_alive() for t in threads):
                if eff_cancel.is_set():
                    ctrl.cancel()
                for t in threads:
                    t.join(timeout=0.05)
        except KeyboardInterrupt:
            ctrl.cancel()
            for t in threads:
                t.join(timeout=5.0)
            raise
        finally:
            if eff_cancel.is_set():
                ctrl.cancel()
            for t in threads:
                if t.is_alive():
                    t.join(timeout=5.0)

    if errors:
        # Prefer KeyboardInterrupt, then non-cancel errors, then DownloadCancelledError.
        for _, exc in errors:
            if isinstance(exc, KeyboardInterrupt):
                raise exc
        for _, exc in errors:
            if not isinstance(exc, DownloadCancelledError):
                raise exc
        raise errors[0][1]

    if eff_cancel.is_set():
        raise DownloadCancelledError("batch download cancelled")

    return [r for r in results if r is not None]


def fetch_json(
    urls: Union[str, Sequence[str]],
    *,
    config: Optional[DownloadConfig] = None,
    max_bytes: int = 16 * 1024 * 1024,
    sleep_fn: SleepFn = time.sleep,
    opener: Optional[urllib.request.OpenerDirector] = None,
    cancel_event: Optional[threading.Event] = None,
    controller: Optional[DownloadCancelController] = None,
) -> Tuple[Dict[str, Any], str]:
    """Fetch a JSON document over HTTP/HTTPS with retries and mirror failover."""
    cfg = config or DownloadConfig()
    mirror_urls = _normalize_urls(urls, cfg.allowed_schemes)
    ctrl = controller if controller is not None else DownloadCancelController(cancel_event)
    eff_cancel = ctrl.event
    errors: List[str] = []

    for url in mirror_urls:
        if eff_cancel.is_set():
            raise DownloadCancelledError(f"JSON fetch cancelled before {url}")
        max_attempts = max(1, cfg.max_retries + 1)
        for attempt_idx in range(max_attempts):
            if eff_cancel.is_set():
                raise DownloadCancelledError(f"JSON fetch cancelled for {url}")
            try:
                resp, final_url = open_url_with_redirects(
                    url,
                    headers={"User-Agent": cfg.user_agent, "Accept": "application/json"},
                    config=cfg,
                    timeout=cfg.timeout,
                    opener=opener,
                    cancel_event=eff_cancel,
                    method="GET",
                )
            except KeyboardInterrupt:
                ctrl.cancel()
                raise
            except urllib.error.HTTPError as exc:
                try:
                    code = exc.code
                finally:
                    exc.close()
                if eff_cancel.is_set():
                    raise DownloadCancelledError(f"JSON fetch cancelled for {url}") from exc
                errors.append(f"HTTP {code} from {url}")
                if code in RETRYABLE_HTTP_STATUSES and attempt_idx + 1 < max_attempts:
                    delay = cfg.backoff_delay(attempt_idx)
                    _interruptible_sleep(delay, sleep_fn=sleep_fn, cancel_event=eff_cancel)
                    continue
                break
            except DownloadError as exc:
                errors.append(str(exc))
                break
            except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
                if eff_cancel.is_set():
                    raise DownloadCancelledError(f"JSON fetch cancelled for {url}") from exc
                errors.append(f"network error from {url}: {exc}")
                if attempt_idx + 1 < max_attempts:
                    delay = cfg.backoff_delay(attempt_idx)
                    _interruptible_sleep(delay, sleep_fn=sleep_fn, cancel_event=eff_cancel)
                    continue
                break

            if not ctrl.register(resp):
                raise DownloadCancelledError(f"JSON fetch cancelled for {url}")
            try:
                with resp:
                    raw = resp.read(max_bytes + 1)
            except KeyboardInterrupt:
                ctrl.cancel()
                raise
            except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError, ValueError, AttributeError) as exc:
                if eff_cancel.is_set():
                    raise DownloadCancelledError(f"JSON fetch cancelled for {url}") from exc
                if isinstance(exc, AttributeError):
                    raise
                errors.append(f"read error from {url}: {exc}")
                if attempt_idx + 1 < max_attempts:
                    delay = cfg.backoff_delay(attempt_idx)
                    _interruptible_sleep(delay, sleep_fn=sleep_fn, cancel_event=eff_cancel)
                    continue
                break
            finally:
                ctrl.unregister(resp)
                _close_response_quiet(resp)

            if len(raw) > max_bytes:
                errors.append(f"JSON payload from {url} exceeds {max_bytes} bytes")
                break
            try:
                parsed = strict_json_loads(raw)
            except (UnicodeDecodeError, ValueError) as exc:
                errors.append(f"invalid JSON from {url}: {exc}")
                break
            if not isinstance(parsed, dict):
                errors.append(f"expected JSON object from {url}")
                break
            return (parsed, final_url)

    raise DownloadError("failed to fetch JSON: " + "; ".join(errors[-4:]))


__all__ = [
    "DownloadCancelController",
    "DownloadCancelledError",
    "DownloadConfig",
    "DownloadError",
    "DownloadIntegrityError",
    "DownloadResult",
    "DownloadTask",
    "REDIRECT_HTTP_STATUSES",
    "RETRYABLE_HTTP_STATUSES",
    "download_file",
    "download_many",
    "fetch_json",
    "open_url_with_redirects",
]
