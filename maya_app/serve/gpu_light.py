# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/web-ui.md
"""maya_app/serve/gpu_light.py - Founders Edition GPU lights as a sign of what Maya is doing.

On an RTX 3090 Founders Edition NVIDIA's driver exposes two lighting zones through NVAPI (on Linux through
libnvidia-api.so.1, driver 525+):

  - `front`, an RGBW zone: the X-shaped strip beside the card's edge.  It can change colour.
  - `top`, a single-colour zone: the white "GEFORCE RTX" lettering.  Software can dim or brighten it, but not its
    hue - the light behind the letters is white only.

(Checked on all three cards here: zone 0 is RGBW at location 0x08, zone 1 is SINGLE_COLOR at location 0x00.)

In MayaEngine v2 the state comes from ``LiveRequestTracker``: ``TrackerLightService`` polls its snapshot at
5 Hz while the indicator pulses the lettering at the fine ``poll_s`` steps.  ``MAYA_GPU_LIGHT`` in the shell
environment wins over the active model config's ``env`` block; ``ServeConfig.gpu_light`` overrides both.

The server runs a small daemon thread while an inference server is serving: the RGB/RGBW zones are dim white when idle,
amber while reading a prompt and blue while generating an answer (thinking, answering, a tool call); the single-colour
zones (the white lettering) are off when idle and pulse in brightness while a request runs.  Cards with only
single-colour lights (RTX 5090, say) show the activity as that pulse.  The card's own saved defaults are restored when
the server stops.

Opt-in, off by default: `MAYA_GPU_LIGHT=1` in the shell or the active config's ``env`` block, or a JSON object string
as the value (e.g. ``MAYA_GPU_LIGHT='{"lettering_pulse_s": 4}'``); ``ServeConfig.gpu_light`` accepts the same value
directly.  An object with the options below is parsed too.  Nothing this module does changes the answers or their speed:
the RGB/RGBW zones are written only when the server's state changes (idle / reading / busy); the lettering's pulse
writes its brightness steps only while a request runs, never per token.

Run `python -m maya_app.serve.gpu_light --check` to see the cards and lighting zones NVAPI finds, without changing them.
"""
from __future__ import annotations

import argparse
import atexit
import collections
import ctypes
import json
import math
import os
import struct
import sys
import threading
import time

# NVAPI illumination structures (NVIDIA/nvapi: nvapi.h; the ids are what NvAPI_QueryInterface resolves).
ZONE_RGB = 1
ZONE_COLOR_FIXED = 2
ZONE_RGBW = 3
ZONE_SINGLE_COLOR = 4

MAX_ZONES = 32
ZONE_INFO_SIZE = 140
ZONE_CONTROL_SIZE = 200
ZONES_INFO_SIZE = 72 + MAX_ZONES * ZONE_INFO_SIZE       # 4552
ZONES_CONTROL_SIZE = 76 + MAX_ZONES * ZONE_CONTROL_SIZE  # 6476
ZONES_INFO_OFFSET = 72
ZONES_CONTROL_OFFSET = 76


def _version(size: int) -> int:
    return size | (1 << 16)


# NVAPI function ids (nvapi_interface.h).
NVAPI_INITIALIZE = 0x0150E828
NVAPI_ENUM_PHYSICAL_GPUS = 0xE5AC921F
NVAPI_GET_FULL_NAME = 0xCEEE8E9F
NVAPI_GPU_CLIENT_ILLUM_ZONES_GET_INFO = 0x4B81241B
NVAPI_GPU_CLIENT_ILLUM_ZONES_GET_CONTROL = 0x3DBF5764
NVAPI_GPU_CLIENT_ILLUM_ZONES_SET_CONTROL = 0x197D065E

ZONE_TYPE_NAMES = {ZONE_RGB: "RGB", ZONE_RGBW: "RGBW", ZONE_COLOR_FIXED: "fixed colour",
                   ZONE_SINGLE_COLOR: "single colour"}
LOCATION_NAMES = {0x00: "top", 0x08: "front", 0x0C: "back", 0x20: "bridge"}

ZoneInfo = collections.namedtuple("ZoneInfo", "type location")

MAYA_GPU_LIGHT_ENV = "MAYA_GPU_LIGHT"

DEFAULTS = {
    "idle_color": (255, 255, 255),
    "idle_brightness": 20,          # RGB/RGBW zones while idle
    "reading_color": (255, 176, 32),
    "busy_color": (47, 155, 255),
    "active_brightness": 100,       # RGB/RGBW zones while a request runs
    "lettering_idle": 0,            # single-colour zones (white lettering) while idle: 0 = off
    "lettering_active": 100,        # peak (or steady) brightness of single-colour zones while active
    "lettering_pulse_min": 10,      # dimmest point of the pulse
    "lettering_pulse_s": 3.0,       # seconds per pulse; 0 = steady at lettering_active
    "poll_s": 0.03,                 # fine steps for a smooth breath (~33 Hz while active)
}
COLOR_KEYS = ("idle_color", "reading_color", "busy_color")
BRIGHTNESS_KEYS = ("idle_brightness", "active_brightness", "lettering_idle", "lettering_active",
                   "lettering_pulse_min")


class NvApiError(RuntimeError):
    """An NVAPI call failed, or the driver has no usable illumination interface."""


class GpuLightUnavailable(NvApiError):
    """No NVIDIA card with controllable lighting was found."""


def hex_color(color) -> str:
    """(r, g, b) -> '#rrggbb' (the form the settings and the start line show)."""
    return "#%02x%02x%02x" % tuple(color)


def parse_color(value) -> tuple[int, int, int]:
    """A colour as (r, g, b) from '#rrggbb', 'rrggbb', '#rgb', an integer 0xRRGGBB, or a list/tuple of three."""
    if isinstance(value, bool):
        raise ValueError("colour must be '#rrggbb', not a true/false value")
    if isinstance(value, int):
        if not 0 <= value <= 0xFFFFFF:
            raise ValueError("colour number must be between 0x000000 and 0xffffff")
        return ((value >> 16) & 255, (value >> 8) & 255, value & 255)
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("#"):
            text = text[1:]
        if len(text) == 3:
            text = "".join(ch * 2 for ch in text)
        if len(text) != 6:
            raise ValueError(f"colour {value!r} must be '#rrggbb' (or '#rgb')")
        try:
            number = int(text, 16)
        except ValueError as e:
            raise ValueError(f"colour {value!r} is not hexadecimal") from e
        return parse_color(number)
    if isinstance(value, (list, tuple)) and len(value) == 3:
        rgb = []
        for part in value:
            if isinstance(part, bool) or not isinstance(part, int) or not 0 <= part <= 255:
                raise ValueError(f"colour parts must be integers 0..255 (got {part!r})")
            rgb.append(part)
        return tuple(rgb)
    raise ValueError(f"colour {value!r} must be '#rrggbb' or three values 0..255")


def parse_brightness(value) -> int:
    """0..100 percent, as an integer."""
    if isinstance(value, bool):
        raise ValueError("brightness must be a number from 0 to 100")
    try:
        number = int(value)
    except (TypeError, ValueError) as e:
        raise ValueError(f"brightness {value!r} must be a number from 0 to 100") from e
    if isinstance(value, float) and value != number:
        raise ValueError(f"brightness {value!r} must be a whole number from 0 to 100")
    if not 0 <= number <= 100:
        raise ValueError(f"brightness {value!r} must be from 0 to 100")
    return number


def parse_settings(value) -> dict | None:
    """`"gpu_light"` / `MAYA_GPU_LIGHT`: True/1 (defaults), False/0 (off), or a dict of options (None for off)."""
    if value is None or value is False or value == 0:
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("", "0", "off", "false", "no", "none"):
            return None
        if text in ("1", "on", "true", "yes"):
            return dict(DEFAULTS)
        raise ValueError(f"gpu_light: {value!r} is not true/false")
    if value is True or value == 1:
        return dict(DEFAULTS)
    if not isinstance(value, dict):
        raise ValueError("gpu_light must be true, false or an object")
    if "enabled" in value:
        enabled = value["enabled"]
        if isinstance(enabled, str):
            enabled = enabled.strip().lower() in ("1", "on", "true", "yes")
        if not enabled:
            return None
    unknown = sorted(set(value) - set(DEFAULTS) - {"enabled"})
    if unknown:
        raise ValueError("gpu_light: unknown setting(s) " + ", ".join(repr(k) for k in unknown))
    out = dict(DEFAULTS)
    for key, raw in value.items():
        if key == "enabled":
            continue
        if key in COLOR_KEYS:
            out[key] = parse_color(raw)
        elif key in BRIGHTNESS_KEYS:
            out[key] = parse_brightness(raw)
        elif key in ("poll_s", "lettering_pulse_s"):
            try:
                number = float(raw)
            except (TypeError, ValueError) as e:
                raise ValueError(f"gpu_light {key} {raw!r} must be a number of seconds") from e
            low = 0.02 if key == "poll_s" else 0.0
            if not low <= number <= 10.0:
                raise ValueError(f"gpu_light {key} must be between {low} and 10 seconds")
            out[key] = number
    return out


def parse_env_setting(value) -> dict | None:
    """Environment/config value: bool/on/off, a settings dict, or a JSON object string."""
    if value is None:
        return None
    if isinstance(value, dict):
        return parse_settings(value)
    text = str(value).strip()
    if not text:
        return None
    if text[0] in "{[":
        try:
            decoded = json.loads(text)
        except ValueError as e:
            raise ValueError(f"gpu_light: {value!r} is not valid JSON") from e
        return parse_settings(decoded)
    return parse_settings(text)


def _config_env_value(config_doc) -> object:
    if not isinstance(config_doc, dict):
        return None
    if config_doc.get("gpu_light") is not None:
        return config_doc["gpu_light"]
    env_sources = (config_doc.get("env"),
                   (config_doc.get("settings") or {}).get("env") if isinstance(config_doc.get("settings"), dict) else None)
    for env_src in env_sources:
        if isinstance(env_src, dict):
            for key, value in env_src.items():
                if str(key) == MAYA_GPU_LIGHT_ENV and value is not None:
                    return value
    return None


def resolve_setting(explicit=None, config_doc=None, environ=None) -> dict | None:
    """Parsed settings from ``ServeConfig.gpu_light`` / the shell / the active config env; None = off."""
    if explicit is not None:
        return parse_env_setting(explicit)
    environ = os.environ if environ is None else environ
    value = environ.get(MAYA_GPU_LIGHT_ENV)
    if value is not None and str(value).strip():
        return parse_env_setting(value)
    value = _config_env_value(config_doc)
    return parse_env_setting(value) if value is not None else None


class NvApi:
    """The small part of NVAPI the GPU lights use: initialize, enumerate GPUs, read zones, get/set zone control."""

    def __init__(self, library: str | None = None):
        if library is None:
            library = "nvapi64.dll" if os.name == "nt" else "libnvidia-api.so.1"
        try:
            lib = ctypes.CDLL(library)
        except OSError as e:
            raise NvApiError(f"cannot load {library}: {e}") from e
        try:
            query = lib.nvapi_QueryInterface
        except AttributeError as e:
            raise NvApiError(f"{library} does not export nvapi_QueryInterface") from e
        query.argtypes = [ctypes.c_uint32]
        query.restype = ctypes.c_void_p
        self._query = query
        self._init = self._bind(NVAPI_INITIALIZE, ctypes.c_int, [])
        self._enum = self._bind(NVAPI_ENUM_PHYSICAL_GPUS, ctypes.c_int,
                                [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint32)])
        self._get_info = self._bind(NVAPI_GPU_CLIENT_ILLUM_ZONES_GET_INFO, ctypes.c_int,
                                    [ctypes.c_void_p, ctypes.c_void_p])
        self._get_control = self._bind(NVAPI_GPU_CLIENT_ILLUM_ZONES_GET_CONTROL, ctypes.c_int,
                                       [ctypes.c_void_p, ctypes.c_void_p])
        self._set_control = self._bind(NVAPI_GPU_CLIENT_ILLUM_ZONES_SET_CONTROL, ctypes.c_int,
                                       [ctypes.c_void_p, ctypes.c_void_p])
        self._full_name = self._bind(NVAPI_GET_FULL_NAME, ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p],
                                     optional=True)
        status = self._init()
        if status:
            raise NvApiError(f"NVAPI_Initialize failed with status {status}")

    def _bind(self, ident: int, restype, argtypes, optional: bool = False):
        pointer = self._query(ident)
        if not pointer:
            if optional:
                return None
            raise NvApiError(f"NVAPI function id {ident:#010x} is not in this driver")
        return ctypes.CFUNCTYPE(restype, *argtypes)(pointer)

    def gpus(self) -> list[int]:
        handles = (ctypes.c_void_p * 64)()
        count = ctypes.c_uint32(0)
        status = self._enum(handles, ctypes.byref(count))
        if status:
            raise NvApiError(f"NVAPI_EnumPhysicalGPUs failed with status {status}")
        return [int(handles[i]) for i in range(min(count.value, 64)) if handles[i]]

    def name(self, handle: int) -> str:
        if self._full_name is None:
            return "NVIDIA GPU"
        buf = ctypes.create_string_buffer(128)
        status = self._full_name(ctypes.c_void_p(handle), ctypes.cast(buf, ctypes.c_void_p))
        if status:
            return "NVIDIA GPU"
        return buf.value.decode("utf-8", "replace") or "NVIDIA GPU"

    def zones_info(self, handle: int) -> list[ZoneInfo]:
        buf = ctypes.create_string_buffer(ZONES_INFO_SIZE)
        struct.pack_into("<I", buf, 0, _version(ZONES_INFO_SIZE))
        status = self._get_info(ctypes.c_void_p(handle), ctypes.cast(buf, ctypes.c_void_p))
        if status:
            raise NvApiError(f"NVAPI_GPU_ClientIllumZonesGetInfo failed with status {status}")
        _ver, count = struct.unpack_from("<II", buf.raw, 0)
        if count > MAX_ZONES:
            raise NvApiError(f"NVAPI reported {count} illumination zones (more than {MAX_ZONES})")
        zones = []
        for z in range(count):
            off = ZONES_INFO_OFFSET + z * ZONE_INFO_SIZE
            ztype, _device, _provider, location = struct.unpack_from("<iBB2xi", buf.raw, off)
            zones.append(ZoneInfo(ztype, location))
        return zones

    def get_control(self, handle: int, *, saved: bool = False) -> bytearray:
        buf = ctypes.create_string_buffer(ZONES_CONTROL_SIZE)
        struct.pack_into("<III", buf, 0, _version(ZONES_CONTROL_SIZE), 1 if saved else 0, 0)
        status = self._get_control(ctypes.c_void_p(handle), ctypes.cast(buf, ctypes.c_void_p))
        if status:
            what = "saved defaults" if saved else "live control"
            raise NvApiError(f"NVAPI_GPU_ClientIllumZonesGetControl ({what}) failed with status {status}")
        return bytearray(buf.raw)

    def set_control(self, handle: int, control: bytes | bytearray) -> None:
        data = bytes(control)
        if len(data) != ZONES_CONTROL_SIZE:
            raise ValueError(f"zone control must be {ZONES_CONTROL_SIZE} bytes, got {len(data)}")
        buf = (ctypes.c_char * len(data)).from_buffer_copy(data)
        status = self._set_control(ctypes.c_void_p(handle), ctypes.cast(buf, ctypes.c_void_p))
        if status:
            raise NvApiError(f"NVAPI_GPU_ClientIllumZonesSetControl failed with status {status}")


def _brightness_offset(ztype: int) -> int | None:
    """Where a zone's data bytes hold brightness (after its colour bytes, if it has any)."""
    if ztype == ZONE_RGB:
        return 3
    if ztype == ZONE_RGBW:
        return 4
    if ztype in (ZONE_SINGLE_COLOR, ZONE_COLOR_FIXED):
        return 0
    return None


def _type_name(ztype: int) -> str:
    return ZONE_TYPE_NAMES.get(ztype, f"unknown type {ztype}")


def _location_name(location: int) -> str:
    return LOCATION_NAMES.get(location, f"location {location:#x}")


class CardLights:
    """One NVIDIA card's illumination zones, as NVAPI reports them."""

    def __init__(self, api: NvApi, handle: int, name: str):
        self.api, self.handle, self.name = api, handle, name
        self.zones = api.zones_info(handle)
        self.live = api.get_control(handle, saved=False)
        self._control = bytearray(self.live)      # kept between writes: one NVAPI call per pulse step
        try:
            self.default = api.get_control(handle, saved=True)
        except NvApiError:
            self.default = bytearray(self.live)   # (a driver without saved defaults: restore the state seen at start)
        live_count = struct.unpack_from("<I", self.live, 8)[0]
        if live_count != len(self.zones):
            raise NvApiError(f"zones info lists {len(self.zones)}, control lists {live_count}")
        self.controllable = any(_brightness_offset(z.type) is not None for z in self.zones)

    def describe(self) -> str:
        if not self.zones:
            return f"{self.name}: no controllable lighting zones"
        parts = [f"{_location_name(z.location)} {_type_name(z.type)}" for z in self.zones]
        return f"{self.name}: " + ", ".join(parts)

    def set_light(self, color, brightness: int, lettering: int | None = None) -> None:
        """RGB/RGBW zones get `color` and `brightness`; single-colour/fixed zones get `lettering` (or `brightness`).

        RGBW white uses the card's white LED for grey colours; a single-colour zone (the RTX 3090 FE's white
        "GEFORCE RTX" lettering) takes brightness only, 0 = off."""
        if brightness < 0 or brightness > 100 or (lettering is not None and not 0 <= lettering <= 100):
            raise ValueError("brightness must be 0..100")
        lettering_brightness = brightness if lettering is None else lettering
        buf = self._control                        # the card's live control, updated in place
        for z, info in enumerate(self.zones):
            off = ZONES_CONTROL_OFFSET + z * ZONE_CONTROL_SIZE
            ztype = struct.unpack_from("<i", buf, off)[0]
            data = off + 8
            offset = _brightness_offset(ztype)
            if offset is None:
                continue
            mode = struct.unpack_from("<i", buf, off + 4)[0]
            struct.pack_into("<i", buf, off + 4, 0)   # control mode 0: manual RGB/RGBW (a steady value)
            if mode != 0:                             # an animation's second colour is no longer used: clear it
                buf[data + offset + 1:data + 128] = bytes(128 - offset - 1)
            if ztype == ZONE_RGB:
                if color is not None:
                    buf[data:data + 3] = bytes(color)
                buf[data + 3] = brightness
            elif ztype == ZONE_RGBW:
                if color is not None:
                    most, least = max(color), min(color)
                    if most - least <= 10:
                        buf[data:data + 4] = bytes((0, 0, 0, most))
                    else:
                        buf[data:data + 4] = bytes((*color, 0))
                buf[data + 4] = brightness
            else:   # SINGLE_COLOR / COLOR_FIXED: brightness only (the white lettering)
                buf[data] = lettering_brightness
        struct.pack_into("<I", buf, 4, 0)             # live values, not the card's saved defaults
        self.api.set_control(self.handle, buf)
        self.live = bytearray(buf)

    def restore(self) -> None:
        """Put back the card's own saved defaults (or the live state it had when Maya started)."""
        buf = bytearray(self.default)
        struct.pack_into("<I", buf, 4, 0)
        self.api.set_control(self.handle, buf)


def open_cards(api: NvApi | None = None) -> tuple[NvApi, list[CardLights]]:
    """Every NVIDIA card NVAPI finds that has controllable lighting zones; GpuLightUnavailable if none."""
    api = api or NvApi()
    cards = []
    for handle in api.gpus():
        try:
            card = CardLights(api, handle, api.name(handle))
        except NvApiError:
            continue
        if card.controllable:
            cards.append(card)
    if not cards:
        raise GpuLightUnavailable("no NVIDIA card with controllable lighting zones")
    return api, cards


class TrackerLightService:
    """Adapter for MayaEngine's LiveRequestTracker: reads its snapshot at most every ``state_poll_s`` seconds.

    ``Indicator.state()`` reads the same ``status`` / ``status_lock`` / ``active`` fields it reads from the old
    server Service, so the indicator module stays shared between the v1 watcher and the v2 HTTP server."""

    def __init__(self, tracker, state_poll_s: float = 0.2):
        self.tracker = tracker
        self.status_lock = threading.Lock()
        self.status = {"busy": False, "queued": 0, "phase": None}
        self.active = 0
        self._state_poll_s = float(state_poll_s)
        self._last: float | None = None

    def refresh(self, now: float | None = None) -> None:
        now = time.monotonic() if now is None else float(now)
        if self._last is not None and now - self._last < self._state_poll_s - 1e-9:
            return
        self._last = now
        try:
            snapshot = self.tracker.snapshot()
        except Exception:  # noqa: BLE001 - a tracker error must never stop the light thread
            return
        live = snapshot.get("live") if isinstance(snapshot, dict) else None
        if not isinstance(live, dict):
            return
        state = str(live.get("state") or "idle")
        queued = max(0, int(live.get("queued") or 0))
        active = max(0, int(live.get("active") or 0))
        with self.status_lock:
            if state == "generating":
                self.status.update(busy=True, queued=queued, phase=str(live.get("phase") or "answering"))
                self.active = max(1, active)
            elif state == "reading":
                self.status.update(busy=True, queued=queued, phase="reading the prompt")
                self.active = max(1, active)
            else:
                self.status.update(busy=False, queued=queued, phase=None)
                self.active = 0


class Indicator:
    """A daemon thread that keeps the cards' lights on the server's state: idle, reading a prompt, or busy."""

    def __init__(self, service, settings: dict, api: NvApi | None = None, out=print):
        self.service = service
        self.settings = settings
        self.out = out
        api = api or NvApi()
        self.cards: list[CardLights] = []
        for handle in api.gpus():
            try:
                card = CardLights(api, handle, api.name(handle))
            except NvApiError:
                continue
            if card.controllable:
                self.cards.append(card)
        if not self.cards:
            raise GpuLightUnavailable("no NVIDIA card with controllable lighting zones")
        self.api = api
        self.interval = float(settings.get("poll_s", 0.2))
        self._stop = threading.Event()
        self._thread = None
        self._state = None
        self._active_since: float | None = None
        self._last_light = None
        self._broken: set[str] = set()
        self._restored = False
        self._registered = False

    def describe(self) -> str:
        return "; ".join(card.describe() for card in self.cards)

    def state(self, now: float | None = None) -> str:
        """What the server is doing: 'idle', 'reading' (prompt read or queued) or 'busy' (thinking/answering)."""
        refresh = getattr(self.service, "refresh", None)
        if callable(refresh):
            if now is None:
                refresh()
            else:
                try:
                    refresh(now)
                except TypeError:
                    refresh()
        status = getattr(self.service, "status", {}) or {}
        lock = getattr(self.service, "status_lock", None)
        if lock is not None:
            with lock:
                status = dict(status)
                active = getattr(self.service, "active", 0)
        else:
            active = getattr(self.service, "active", 0)
        if status.get("busy") or active:
            phase = str(status.get("phase") or "").strip().lower()
            return "reading" if phase.startswith("reading") else "busy"
        if status.get("queued"):
            return "reading"              # waiting for the engine (which may still be loading)
        return "idle"

    def _light(self, state: str):
        s = self.settings
        if state == "idle":
            return s["idle_color"], s["idle_brightness"]
        if state == "reading":
            return s["reading_color"], s["active_brightness"]
        return s["busy_color"], s["active_brightness"]

    def _lettering(self, state: str, now: float) -> int:
        """Brightness of the single-colour zones: off when idle, breathing between pulse_min and active when busy."""
        s = self.settings
        if state == "idle":
            return s["lettering_idle"]
        peak = s["lettering_active"]
        period = float(s["lettering_pulse_s"])
        low = min(s["lettering_pulse_min"], peak)
        if period <= 0.0 or peak <= 0:
            return peak
        if self._active_since is None:
            self._active_since = now
        phase = ((now - self._active_since) % period) / period
        level = 0.5 - 0.5 * math.cos(2.0 * math.pi * phase)   # 0 at the start, 1 at half a period
        return int(round(low + (peak - low) * level))

    def step(self, now: float | None = None) -> bool:
        """Check the server's state and pulse phase; write the lights when what they should show changed.

        Returns True when a light was written (a state change, or the lettering's next brightness step)."""
        now = time.monotonic() if now is None else float(now)
        state = self.state(now)
        if state == "idle":
            self._active_since = None
        elif self._active_since is None:
            self._active_since = now                   # a request began: the pulse starts at its dimmest point
        color, brightness = self._light(state)
        lettering = self._lettering(state, now)
        key = (state, color, brightness, lettering)
        if key == self._last_light:
            return False
        wrote = False
        for card in self.cards:
            if card.name in self._broken:
                continue
            try:
                card.set_light(color, brightness, lettering)
                wrote = True
            except (NvApiError, OSError, ValueError) as e:
                self._broken.add(card.name)
                self.out(f"[maya] gpu light: {card.name}: {e} - its light is left to the card")
        self._state = state
        self._last_light = key
        return wrote

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.step()
            except Exception as e:  # noqa: BLE001 - a light must never end the thread or the server
                self.out(f"[maya] gpu light: {e} - off for this server")
                self._stop.set()
                return
            # fine steps while a request runs; while idle only the state is watched, slowly
            self._stop.wait(self.interval if self._state != "idle" else max(self.interval, 0.2))

    def start(self) -> None:
        """Apply the current state, then check it in a daemon thread until stop()."""
        self.step()
        self._thread = threading.Thread(target=self._loop, name="gpu-light", daemon=True)
        self._thread.start()
        if not self._registered:
            atexit.register(self.stop)
            self._registered = True

    def stop(self) -> None:
        """Stop the thread and put the cards back to their saved defaults (idempotent)."""
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)
        self._thread = None
        if self._restored:
            return
        self._restored = True
        for card in self.cards:
            try:
                card.restore()
            except (NvApiError, OSError, ValueError) as e:
                self.out(f"[maya] gpu light: {card.name}: could not restore its light ({e})")


def check_report(api: NvApi | None = None, out=None) -> str:
    """Read-only report of the cards and zones NVAPI sees (never writes a light)."""
    lines = []
    try:
        api = api or NvApi()
        handles = api.gpus()
    except NvApiError as e:
        return f"GPU lights unavailable: {e}"
    if not handles:
        return "no NVIDIA GPU found"
    for n, handle in enumerate(handles):
        name = api.name(handle)
        try:
            zones = api.zones_info(handle)
            live = api.get_control(handle, saved=False)
        except NvApiError as e:
            lines.append(f"GPU {n}: {name} - illumination unavailable ({e})")
            continue
        if not zones:
            lines.append(f"GPU {n}: {name} - no illumination zones")
            continue
        lines.append(f"GPU {n}: {name} - {len(zones)} illumination zone(s)")
        for z, info in enumerate(zones):
            off = ZONES_CONTROL_OFFSET + z * ZONE_CONTROL_SIZE
            ztype, mode = struct.unpack_from("<ii", live, off)
            data = bytes(live[off + 8:off + 8 + 8])
            if ztype in (ZONE_RGB, ZONE_RGBW):
                chans = 3 if ztype == ZONE_RGB else 4
                if ztype == ZONE_RGBW:
                    what = f"R,G,B={tuple(data[:3])} white={data[3]} brightness={data[4]}"
                else:
                    what = f"colour={tuple(data[:3])} brightness={data[3]}"
                lines.append(f"  zone {z}: {_location_name(info.location)} {_type_name(ztype)} "
                             f"(mode {mode}, {what}) - colour-capable")
            else:
                lines.append(f"  zone {z}: {_location_name(info.location)} {_type_name(ztype)} "
                             f"(mode {mode}, brightness={data[0]}) - brightness only")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="list the NVIDIA cards and lighting zones, changing nothing")
    a = ap.parse_args(argv)
    if a.check:
        print(check_report())
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
