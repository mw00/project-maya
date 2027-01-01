# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""The Founders Edition GPU light feature over a fake NVAPI and fake tracker (no GPU or driver needed)."""
from __future__ import annotations

import os
import struct
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from maya_app.serve import gpu_light as GL  # noqa: E402
from maya_app.serve import http_server as HTTP  # noqa: E402
from maya_app.serve.supervisor import ModelRuntimeSpec  # noqa: E402


def control(zones, *, saved: int = 0) -> bytearray:
    """A NV_GPU_CLIENT_ILLUM_ZONE_CONTROL_PARAMS_V1 buffer: `zones` is [(type, data bytes), ...]."""
    buf = bytearray(GL.ZONES_CONTROL_SIZE)
    struct.pack_into("<III", buf, 0, GL._version(GL.ZONES_CONTROL_SIZE), saved, len(zones))
    for i, (ztype, data) in enumerate(zones):
        off = GL.ZONES_CONTROL_OFFSET + i * GL.ZONE_CONTROL_SIZE
        struct.pack_into("<ii", buf, off, ztype, 0)
        buf[off + 8:off + 8 + len(data)] = data
    return buf


def zone(buf, i):
    """(type, mode, data bytes) of zone i in a control buffer."""
    off = GL.ZONES_CONTROL_OFFSET + i * GL.ZONE_CONTROL_SIZE
    ztype, mode = struct.unpack_from("<ii", buf, off)
    return ztype, mode, bytes(buf[off + 8:off + 8 + 12])


class FakeApi:
    """A stand-in for NvApi with the same methods and editable control buffers."""

    def __init__(self, cards):
        self.cards = cards
        self.writes = []

    def gpus(self):
        return list(range(len(self.cards)))

    def name(self, handle):
        return self.cards[handle]["name"]

    def zones_info(self, handle):
        return list(self.cards[handle]["zones"])

    def get_control(self, handle, *, saved=False):
        card = self.cards[handle]
        key = "default" if saved else "live"
        if key not in card:
            raise GL.NvApiError("no saved defaults")
        return bytearray(card[key])

    def set_control(self, handle, buf):
        if len(buf) != GL.ZONES_CONTROL_SIZE:
            raise ValueError("wrong size")
        self.cards[handle]["live"] = bytearray(buf)
        self.writes.append((handle, bytes(buf)))


def card_3090(name="NVIDIA GeForce RTX 3090"):
    """The zones three RTX 3090 FE cards report: front RGBW white at full brightness, top single colour."""
    live = control([(GL.ZONE_RGBW, bytes([0, 0, 0, 255, 100])), (GL.ZONE_SINGLE_COLOR, bytes([100]))])
    return {"name": name,
            "zones": [GL.ZoneInfo(GL.ZONE_RGBW, 0x08), GL.ZoneInfo(GL.ZONE_SINGLE_COLOR, 0x00)],
            "live": live, "default": bytearray(live)}


class Settings(unittest.TestCase):
    def test_true_and_defaults(self):
        s = GL.parse_settings(True)
        self.assertEqual(s["idle_color"], (255, 255, 255))
        self.assertEqual(s["idle_brightness"], 20)
        self.assertEqual(s["active_brightness"], 100)
        self.assertEqual(s["busy_color"], (47, 155, 255))
        self.assertEqual((s["lettering_idle"], s["lettering_active"]), (0, 100))
        self.assertEqual((s["lettering_pulse_min"], s["lettering_pulse_s"]), (10, 3.0))
        self.assertEqual(s["poll_s"], 0.03)

    def test_false_is_off(self):
        for v in (None, False, 0, "0", "off", "false", "no", {"enabled": False}):
            self.assertIsNone(GL.parse_settings(v), repr(v))

    def test_colours_and_brightness(self):
        s = GL.parse_settings({"idle_color": "#102030", "reading_color": "#f80", "busy_color": [1, 2, 3],
                               "idle_brightness": 0, "active_brightness": "100", "poll_s": 0.5,
                               "lettering_idle": 5, "lettering_active": 80, "lettering_pulse_min": 15,
                               "lettering_pulse_s": 4})
        self.assertEqual(s["idle_color"], (16, 32, 48))
        self.assertEqual(s["reading_color"], (255, 136, 0))
        self.assertEqual(s["busy_color"], (1, 2, 3))
        self.assertEqual((s["idle_brightness"], s["active_brightness"]), (0, 100))
        self.assertEqual((s["lettering_idle"], s["lettering_active"]), (5, 80))
        self.assertEqual((s["lettering_pulse_min"], s["lettering_pulse_s"]), (15, 4.0))
        self.assertEqual(s["poll_s"], 0.5)

    def test_bad_values_are_rejected(self):
        bad = [{"busy_color": "#12"}, {"busy_color": "nope"}, {"busy_color": 0x1000000},
               {"idle_brightness": 101}, {"idle_brightness": -1}, {"poll_s": 0}, {"poll_s": 0.01},
               {"lettering_idle": 101}, {"lettering_active": -1}, {"lettering_pulse_min": 101},
               {"lettering_pulse_s": -1}, {"nonsense": 1}, {"busy_color": True}]
        for d in bad:
            with self.assertRaises(ValueError):
                GL.parse_settings(d)

    def test_env_json_and_setting_resolution(self):
        opts = GL.parse_env_setting('{"busy_color": "#abcdef", "lettering_pulse_s": 4}')
        self.assertEqual(opts["busy_color"], (0xAB, 0xCD, 0xEF))
        self.assertEqual(opts["lettering_pulse_s"], 4.0)
        self.assertIsNone(GL.parse_env_setting("off"))
        with self.assertRaises(ValueError):
            GL.parse_env_setting("{not json")
        self.assertEqual(GL.resolve_setting(True, environ={})["idle_color"], (255, 255, 255))
        self.assertIsNone(GL.resolve_setting(False, environ={"MAYA_GPU_LIGHT": "1"}))
        self.assertIsNotNone(GL.resolve_setting(None, environ={"MAYA_GPU_LIGHT": "1"}))
        self.assertIsNone(GL.resolve_setting(None, environ={"MAYA_GPU_LIGHT": "off"}))
        cfg = {"env": {"MAYA_GPU_LIGHT": '{"busy_color": "#123456"}'}}
        self.assertEqual(GL.resolve_setting(None, cfg, environ={})["busy_color"], (0x12, 0x34, 0x56))
        # shell env wins over the config env; explicit wins over both
        self.assertIsNone(GL.resolve_setting(None, cfg, environ={"MAYA_GPU_LIGHT": "0"}))
        opts = GL.resolve_setting({"busy_color": "#00ff00"}, cfg, environ={"MAYA_GPU_LIGHT": "0"})
        self.assertEqual(opts["busy_color"], (0, 255, 0))


class CardLightsTests(unittest.TestCase):
    def test_3090_rgbw_strip_and_geforce_rtx_lettering(self):
        api = FakeApi([card_3090()])
        card = GL.CardLights(api, 0, api.name(0))
        self.assertTrue(card.controllable)
        self.assertIn("front RGBW", card.describe())
        self.assertIn("top single colour", card.describe())

        card.set_light((47, 155, 255), 100, lettering=30)  # busy blue strip, pulsing lettering
        live = api.cards[0]["live"]
        ztype, mode, data = zone(live, 0)
        self.assertEqual((ztype, mode), (GL.ZONE_RGBW, 0))
        self.assertEqual(tuple(data[:5]), (47, 155, 255, 0, 100))
        ztype, mode, data = zone(live, 1)
        self.assertEqual((ztype, mode), (GL.ZONE_SINGLE_COLOR, 0))
        self.assertEqual(data[0], 30)                      # lettering: brightness only

        card.set_light((255, 255, 255), 20, lettering=0)   # idle: dim white strip, lettering off
        live = api.cards[0]["live"]
        self.assertEqual(tuple(zone(live, 0)[2][:5]), (0, 0, 0, 255, 20))
        self.assertEqual(zone(live, 1)[2][0], 0)

        card.set_light((255, 255, 255), 20)               # lettering None follows the strip brightness
        self.assertEqual(zone(api.cards[0]["live"], 1)[2][0], 20)
        card.set_light((255, 255, 255), 20, lettering=0)   # back to the idle look for restore

        card.restore()
        self.assertEqual(bytes(api.cards[0]["live"]), bytes(api.cards[0]["default"]))
        self.assertEqual(struct.unpack_from("<I", api.cards[0]["live"], 4)[0], 0)
        self.assertEqual(len(api.writes), 5)

    def test_rgb_zone_and_animated_mode_becomes_steady(self):
        live = control([(GL.ZONE_RGB, bytes([1, 2, 3, 50]))])
        off = GL.ZONES_CONTROL_OFFSET
        struct.pack_into("<i", live, off + 4, 1)              # was an animation mode
        api = FakeApi([{"name": "Fake RGB card", "zones": [GL.ZoneInfo(GL.ZONE_RGB, 0x00)],
                        "live": live, "default": control([(GL.ZONE_RGB, bytes([1, 2, 3, 50]))])}])
        card = GL.CardLights(api, 0, "Fake RGB card")
        card.set_light((10, 20, 30), 60)
        live = api.cards[0]["live"]
        ztype, mode, data = zone(live, 0)
        self.assertEqual((ztype, mode), (GL.ZONE_RGB, 0))
        self.assertEqual(tuple(data[:4]), (10, 20, 30, 60))

    def test_single_colour_only_card_uses_brightness(self):
        live = control([(GL.ZONE_SINGLE_COLOR, bytes([80]))])
        api = FakeApi([{"name": "NVIDIA GeForce RTX 5090", "zones": [GL.ZoneInfo(GL.ZONE_SINGLE_COLOR, 0x00)],
                        "live": live, "default": bytearray(live)}])
        card = GL.CardLights(api, 0, "RTX 5090")
        self.assertTrue(card.controllable)
        card.set_light((0, 255, 0), 100, lettering=0)
        self.assertEqual(zone(api.cards[0]["live"], 0)[2][0], 0)
        card.set_light((0, 255, 0), 20, lettering=70)
        self.assertEqual(zone(api.cards[0]["live"], 0)[2][0], 70)
        card.set_light((0, 255, 0), 20)                    # no lettering argument: follows brightness
        self.assertEqual(zone(api.cards[0]["live"], 0)[2][0], 20)

    def test_card_without_zones_is_not_controllable(self):
        api = FakeApi([{"name": "Quadro RTX 4000", "zones": [],
                        "live": control([]), "default": control([])}])
        card = GL.CardLights(api, 0, "Quadro RTX 4000")
        self.assertFalse(card.controllable)
        self.assertIn("no controllable lighting zones", card.describe())

    def test_missing_saved_defaults_restores_start_state(self):
        live = control([(GL.ZONE_SINGLE_COLOR, bytes([70]))])
        api = FakeApi([{"name": "Older card", "zones": [GL.ZoneInfo(GL.ZONE_SINGLE_COLOR, 0x00)], "live": live}])
        card = GL.CardLights(api, 0, "Older card")
        card.set_light((255, 255, 255), 10)
        card.restore()
        self.assertEqual(zone(api.cards[0]["live"], 0)[2][0], 70)

    def test_check_report_is_read_only(self):
        api = FakeApi([card_3090()])
        text = GL.check_report(api)
        self.assertIn("NVIDIA GeForce RTX 3090", text)
        self.assertIn("front RGBW", text)
        self.assertIn("top single colour", text)
        self.assertIn("colour-capable", text)
        self.assertIn("brightness only", text)
        self.assertEqual(api.writes, [])

    def test_missing_driver_is_reported(self):
        text = GL.check_report(None)
        # (the real test machine may or may not have libnvidia-api; either way check_report must not raise)
        self.assertIsInstance(text, str)
        self.assertTrue(text)
        self.assertIn("no NVIDIA GPU", GL.check_report(FakeApi([])))


class Service:
    status_lock = threading.Lock()

    def __init__(self):
        self.status = {"busy": False, "queued": 0, "phase": None}
        self.active = 0


class IndicatorTests(unittest.TestCase):
    def setUp(self):
        self.api = FakeApi([card_3090()])
        self.svc = Service()
        self.settings = GL.parse_settings(True)

    def test_states_change_the_light_only_on_change(self):
        out = []
        ind = GL.Indicator(self.svc, self.settings, api=self.api, out=out.append)
        t = 100.0
        self.assertTrue(ind.step(t))                       # idle at start: strip dim white, lettering off
        self.assertEqual(len(self.api.writes), 1)
        self.assertEqual(zone(self.api.cards[0]["live"], 0)[2][:5], bytes([0, 0, 0, 255, 20]))
        self.assertEqual(zone(self.api.cards[0]["live"], 1)[2][0], 0)

        self.assertFalse(ind.step(t + 0.01))               # still idle: no NVAPI call
        self.assertEqual(len(self.api.writes), 1)

        self.svc.active = 1
        self.svc.status.update(busy=True, phase="reading the prompt", queued=0)
        self.assertTrue(ind.step(t + 1.0))                 # reading amber, pulse starts at its dimmest point
        self.assertEqual(tuple(zone(self.api.cards[0]["live"], 0)[2][:5]), (255, 176, 32, 0, 100))
        self.assertEqual(zone(self.api.cards[0]["live"], 1)[2][0], 10)

        self.assertTrue(ind.step(t + 1.0 + 1.5))           # half a 3 s breath later: lettering at 100%
        self.assertEqual(tuple(zone(self.api.cards[0]["live"], 0)[2][:5]), (255, 176, 32, 0, 100))
        self.assertEqual(zone(self.api.cards[0]["live"], 1)[2][0], 100)

        self.svc.status["phase"] = "thinking"
        self.assertTrue(ind.step(t + 1.0 + 1.5))           # busy blue at the same pulse phase
        self.assertEqual(tuple(zone(self.api.cards[0]["live"], 0)[2][:5]), (47, 155, 255, 0, 100))
        self.assertEqual(zone(self.api.cards[0]["live"], 1)[2][0], 100)
        self.assertFalse(ind.step(t + 1.0 + 1.5))          # same state and time: no NVAPI call

        self.svc.status["phase"] = "answering"
        self.assertTrue(ind.step(t + 1.0 + 1.8))           # same busy colour, but the pulse stepped
        self.assertEqual(tuple(zone(self.api.cards[0]["live"], 0)[2][:5]), (47, 155, 255, 0, 100))
        self.assertLess(zone(self.api.cards[0]["live"], 1)[2][0], 100)

        self.svc.active = 0
        self.svc.status.update(busy=False, phase=None)
        self.assertTrue(ind.step(t + 2.0))                 # idle again: lettering off
        self.assertEqual(zone(self.api.cards[0]["live"], 0)[2][:5], bytes([0, 0, 0, 255, 20]))
        self.assertEqual(zone(self.api.cards[0]["live"], 1)[2][0], 0)

        self.svc.status["queued"] = 2                      # waiting for the engine (still loading): active amber
        self.assertTrue(ind.step(t + 2.5))
        self.assertEqual(tuple(zone(self.api.cards[0]["live"], 0)[2][:5]), (255, 176, 32, 0, 100))
        self.assertEqual(zone(self.api.cards[0]["live"], 1)[2][0], 10)

        ind.stop()
        self.assertEqual(bytes(self.api.cards[0]["live"]), bytes(self.api.cards[0]["default"]))
        before = len(self.api.writes)
        ind.stop()                                         # idempotent
        self.assertEqual(len(self.api.writes), before)
        self.assertEqual(out, [])

    def test_colour_settings_and_start_stop_thread(self):
        settings = GL.parse_settings({"idle_color": "#000000", "idle_brightness": 0,
                                      "busy_color": "#00ff00", "active_brightness": 80, "poll_s": 0.05})
        ind = GL.Indicator(self.svc, settings, api=self.api, out=lambda _m: None)
        ind.start()
        self.assertTrue(ind._thread.is_alive())
        self.svc.status.update(busy=True, phase="thinking")
        ind._stop.wait(0.3)                                # idle sleeps 0.2 s; the thread notices on its own
        self.assertEqual(tuple(zone(self.api.cards[0]["live"], 0)[2][:5]), (0, 255, 0, 0, 80))
        ind.stop()
        self.assertFalse(ind._thread)
        self.assertEqual(bytes(self.api.cards[0]["live"]), bytes(self.api.cards[0]["default"]))

    def test_no_controllable_card_is_unavailable(self):
        api = FakeApi([{"name": "Quadro RTX 4000", "zones": [], "live": control([]), "default": control([])}])
        with self.assertRaises(GL.GpuLightUnavailable):
            GL.Indicator(self.svc, self.settings, api=api)

    def test_a_writing_card_is_left_alone_without_killing_the_indicator(self):
        out = []
        api = FakeApi([card_3090("Good"), card_3090("Bad")])
        ind = GL.Indicator(self.svc, self.settings, api=api, out=out.append)
        # (Bad's initial buffers are valid; break it by making set_control fail only for it)
        real_set = api.set_control

        def broken_set(handle, buf):
            if handle == 1:
                raise GL.NvApiError("driver said no")
            real_set(handle, buf)

        api.set_control = broken_set
        ind.step()
        self.assertTrue(any("Bad" in m for m in out))
        self.assertEqual(zone(api.cards[0]["live"], 0)[2][4], 20)   # the good card still got idle
        self.svc.status.update(busy=True, phase="thinking")
        self.assertTrue(ind.step())
        self.assertEqual(tuple(zone(api.cards[0]["live"], 0)[2][:5]), (47, 155, 255, 0, 100))


class TrackerLightServiceTests(unittest.TestCase):
    class Tracker:
        def __init__(self):
            self.live = {"state": "idle", "active": 0, "queued": 0, "phase": None}

        def snapshot(self):
            return {"live": dict(self.live)}

    def test_maps_tracker_states_and_throttles_refresh(self):
        tracker = self.Tracker()
        svc = GL.TrackerLightService(tracker, state_poll_s=0.2)
        svc.refresh(0.0)                                   # first read at t=0
        self.assertFalse(svc.status["busy"] or svc.status["queued"])
        tracker.live.update(state="reading", active=1, phase="answering")
        svc.refresh(0.1)                                   # under 0.2 s: cached idle, no snapshot
        self.assertFalse(svc.status["busy"])
        svc.refresh(0.2)
        self.assertEqual((svc.status["busy"], svc.status["phase"], svc.active), (True, "reading the prompt", 1))
        tracker.live.update(state="generating", active=2, phase="thinking")
        svc.refresh(0.4)
        self.assertEqual((svc.status["busy"], svc.status["phase"], svc.active), (True, "thinking", 2))
        tracker.live.update(state="idle", active=0, queued=0)
        svc.refresh(0.6)
        self.assertEqual((svc.status["busy"], svc.status["phase"], svc.active), (False, None, 0))

    def test_indicator_uses_tracker_states(self):
        tracker = self.Tracker()
        svc = GL.TrackerLightService(tracker, state_poll_s=0.2)
        api = FakeApi([card_3090()])
        ind = GL.Indicator(svc, GL.parse_settings(True), api=api, out=lambda _m: None)
        ind.step(10.0)                                     # idle: strip dim white, lettering off
        self.assertEqual(zone(api.cards[0]["live"], 0)[2][:5], bytes([0, 0, 0, 255, 20]))
        self.assertEqual(zone(api.cards[0]["live"], 1)[2][0], 0)
        tracker.live.update(state="reading", active=1)
        ind.step(10.3)                                     # refresh (0.3 > 0.2): reading amber, pulse low
        self.assertEqual(tuple(zone(api.cards[0]["live"], 0)[2][:5]), (255, 176, 32, 0, 100))
        self.assertGreaterEqual(zone(api.cards[0]["live"], 1)[2][0], 10)
        tracker.live.update(state="generating", active=1, phase="thinking")
        ind.step(11.8)                                     # busy blue; half a breath after active start
        self.assertEqual(tuple(zone(api.cards[0]["live"], 0)[2][:5]), (47, 155, 255, 0, 100))
        self.assertEqual(zone(api.cards[0]["live"], 1)[2][0], 100)
        ind.stop()


class ServerWiringTests(unittest.TestCase):
    @staticmethod
    def _engine():
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from test_maya_app_serve_h16 import InProcessMockEngine  # noqa: PLC0415

        return InProcessMockEngine(parallel=1)

    def test_gpu_light_starts_and_stops_with_the_server(self):
        created = []

        class FakeIndicator:
            def __init__(self, service, settings, out=print):
                self.service = service
                self.settings = settings
                self.started = False
                self.stopped = False
                created.append(self)

            def describe(self):
                return "fake card: front RGBW, top single colour"

            def start(self):
                self.started = True

            def stop(self):
                self.stopped = True

        with mock.patch.object(HTTP.gpu_light, "Indicator", FakeIndicator):
            server = HTTP.create_server(
                self._engine(), host="127.0.0.1", port=0, gpu_light={"lettering_pulse_s": 4}
            )
            try:
                self.assertEqual(len(created), 1)
                self.assertTrue(created[0].started)
                self.assertEqual(created[0].settings["lettering_pulse_s"], 4.0)
                self.assertIsInstance(created[0].service, GL.TrackerLightService)
            finally:
                server.server_close()
        self.assertTrue(created[0].stopped)
        # idempotent stop does not call stop twice
        server.server_close()
        self.assertEqual(len(created), 1)

    def test_off_by_default_and_config_env_enables(self):
        created = []

        class FakeIndicator:
            def __init__(self, service, settings, out=print):
                created.append(self)

            def describe(self):
                return "fake card"

            def start(self):
                pass

            def stop(self):
                pass

        with mock.patch.object(HTTP.gpu_light, "Indicator", FakeIndicator):
            server = HTTP.create_server(self._engine(), host="127.0.0.1", port=0)
            try:
                self.assertEqual(created, [])
            finally:
                server.server_close()
            spec = ModelRuntimeSpec(
                model_id="maya-core",
                model_path="",
                config_file="maya-test.json",
                command=(),
                env={"MAYA_GPU_LIGHT": "1"},
                max_context=4096,
                config={"env": {"MAYA_GPU_LIGHT": "1"}},
            )
            server = HTTP.create_server(
                self._engine(), host="127.0.0.1", port=0, initial_spec=spec
            )
            try:
                self.assertEqual(len(created), 1)
            finally:
                server.server_close()
        with mock.patch.dict(os.environ, {"MAYA_GPU_LIGHT": "0"}, clear=False), \
             mock.patch.object(HTTP.gpu_light, "Indicator", FakeIndicator):
            server = HTTP.create_server(self._engine(), host="127.0.0.1", port=0, initial_spec=spec)
            try:
                self.assertEqual(len(created), 1)             # shell env 0 wins over config env 1
            finally:
                server.server_close()


if __name__ == "__main__":
    unittest.main()
