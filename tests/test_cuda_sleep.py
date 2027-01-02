# SPDX-License-Identifier: MIT
"""CPU-only lifecycle, race and HTTP regressions for opt-in CUDA sleep."""
from __future__ import annotations

import ctypes
import http.client
import json
from pathlib import Path
from dataclasses import replace
import sys
import threading
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maya_app.serve.cuda_checkpoint import CheckpointError, CudaCheckpoint
from maya_app.serve.engine_process import EngineBusyError, EngineProcess, GenerationRequest, ReadyHandshake
from maya_app.serve.http_server import GenerationOutcome, create_server
from maya_app.serve.supervisor import EngineSupervisor


class Child:
    pid = 123456
    exited = False
    def poll(self):
        return 0 if self.exited else None


class Driver:
    RUNNING, LOCKED, CHECKPOINTED, FAILED = range(4)
    NAMES = CudaCheckpoint.NAMES
    def __init__(self):
        self.value = 0
        self.calls = []
        self.fail = None
        self.query_fails = False
        self.block = None
    def state(self, pid):
        if self.query_fails:
            raise CheckpointError("query failed")
        return self.value
    def change(self, name, value):
        self.calls.append(name)
        if self.block and name == "checkpoint":
            entered, release = self.block
            entered.set()
            if not release.wait(5):
                raise AssertionError("test release timeout")
        if self.fail == name:
            raise CheckpointError(name + " failed")
        self.value = value
    def lock(self, pid): self.change("lock", 1)
    def checkpoint(self, pid): self.change("checkpoint", 2)
    def restore(self, pid): self.change("restore", 1)
    def unlock(self, pid): self.change("unlock", 0)


def engine():
    obj = EngineProcess(["unused", "--backend", "cuda13"], auto_serve_flag=False)
    obj._proc = Child()
    obj._started = True
    obj.handshake = ReadyHandshake(max_context=4096)
    return obj


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.eng, self.driver = engine(), Driver()
        self.sup = EngineSupervisor(self.eng, enable_cuda_sleep=True, checkpoint_factory=lambda: self.driver)
    def test_roundtrip_idempotency_same_process_and_gate(self):
        original = self.eng._proc
        for _ in range(2):
            self.assertTrue(self.sup.cuda_sleep()["sleeping"])
            self.assertTrue(self.sup.cuda_sleep()["sleeping"])
            self.assertFalse(self.sup.status().loaded)
            self.assertTrue(self.sup.admission_gate.is_frozen)
            self.assertFalse(self.sup.admission_gate.try_admit())
            for call in (self.sup.load, self.sup.unload, self.sup.ensure_started, self.eng.start, self.eng.restart):
                with self.assertRaises(EngineBusyError): call()
            with self.assertRaises(EngineBusyError): self.eng._write_line("STOP")
            with self.assertRaises(EngineBusyError): self.eng.generate(GenerationRequest(prompt_ids=[1]))
            self.assertEqual(self.sup.cuda_sleep(wake=True)["state"], "running")
            self.sup.cuda_sleep(wake=True)
            self.assertIs(self.eng._proc, original)
            self.assertTrue(self.sup.status().loaded)
            self.assertFalse(self.sup.admission_gate.is_frozen)
        self.assertEqual(self.driver.calls, ["lock", "checkpoint", "restore", "unlock"] * 2)
    def test_admitted_busy_is_non_destructive(self):
        self.sup.admission_gate.try_admit()
        with self.assertRaises(EngineBusyError): self.sup.cuda_sleep()
        self.assertEqual(self.driver.calls, [])
        self.assertFalse(self.sup.admission_gate.is_frozen)
        self.assertEqual(self.sup.admission_gate.in_flight, 1)
        self.sup.admission_gate.release()
    def test_opt_in_unload_switch_reject_admitted_work_without_lock_wait(self):
        self.sup.admission_gate.try_admit()
        try:
            for call in (self.sup.unload, lambda: self.sup.switch(self.sup.active_spec)):
                with self.assertRaises(EngineBusyError): call()
                self.assertFalse(self.sup.admission_gate.is_frozen)
                self.assertEqual(self.sup.admission_gate.in_flight, 1)
        finally:
            self.sup.admission_gate.release()

    def test_pending_native_submission_busy_even_without_http(self):
        entered, release = threading.Event(), threading.Event()
        original = self.eng._generate_admitted
        def pending(*args, **kwargs):
            entered.set()
            release.wait(5)
            raise EngineBusyError("test slot timeout")
        def generate():
            try: self.eng.generate(GenerationRequest(prompt_ids=[1]))
            except EngineBusyError: pass
        self.eng._generate_admitted = pending
        worker = threading.Thread(target=generate)
        worker.start()
        self.assertTrue(entered.wait(2))
        try:
            with self.assertRaises(EngineBusyError): self.sup.cuda_sleep()
            self.assertEqual(self.driver.calls, [])
            self.assertFalse(self.eng._cuda_sleep_blocked)
        finally:
            release.set(); worker.join(2)
            self.eng._generate_admitted = original
        self.assertEqual(self.eng._pending_submissions, 0)
    def test_active_native_slot_busy(self):
        self.eng._slots_by_rid[1] = object()
        with self.assertRaises(EngineBusyError): self.sup.cuda_sleep()
        self.assertEqual(self.driver.calls, [])
    def test_checkpoint_error_unlocks_locked_state(self):
        self.driver.fail = "checkpoint"
        with self.assertRaises(CheckpointError): self.sup.cuda_sleep()
        self.assertEqual(self.driver.value, 0)
        self.assertEqual(self.driver.calls, ["lock", "checkpoint", "unlock"])
        self.assertFalse(self.sup.admission_gate.is_frozen)
        self.assertFalse(self.eng._cuda_sleep_blocked)
    def test_failed_restore_preserves_checkpoint_retry(self):
        self.sup.cuda_sleep()
        self.driver.fail = "restore"
        with self.assertRaises(CheckpointError): self.sup.cuda_sleep(wake=True)
        self.assertEqual(self.driver.value, 2)
        self.assertTrue(self.sup.admission_gate.is_frozen)
        self.assertTrue(self.eng._cuda_sleep_blocked)
        self.assertEqual(self.sup.sleep_status()["state"], "checkpointed")
        self.driver.fail = None
        self.sup.cuda_sleep(wake=True)
        self.assertFalse(self.sup.admission_gate.is_frozen)
    def test_failed_unlock_can_retry_without_restore(self):
        self.sup.cuda_sleep()
        self.driver.fail = "unlock"
        with self.assertRaises(CheckpointError): self.sup.cuda_sleep(wake=True)
        self.assertEqual(self.driver.value, 1)
        self.assertTrue(self.sup.admission_gate.is_frozen)
        self.driver.fail = None
        self.sup.cuda_sleep(wake=True)
        self.assertEqual(self.driver.calls.count("restore"), 1)
    def test_unknown_driver_state_never_reopens_admission(self):
        self.driver.query_fails = True
        with self.assertRaises(CheckpointError): self.sup.cuda_sleep()
        self.assertEqual(self.sup.sleep_status()["state"], "unknown")
        self.assertTrue(self.sup.admission_gate.is_frozen)
        self.assertTrue(self.eng._cuda_sleep_blocked)
        for call in (self.sup.load, self.sup.unload):
            with self.assertRaises(EngineBusyError): call()
        self.driver.query_fails = False
        self.sup.cuda_sleep(wake=True)
        self.assertFalse(self.sup.admission_gate.is_frozen)
    def test_no_driver_unsupported_and_disabled(self):
        self.sup._checkpoint_factory = mock.Mock(side_effect=CheckpointError("missing"))
        with self.assertRaises(CheckpointError): self.sup.cuda_sleep()
        self.assertFalse(self.eng._cuda_sleep_blocked)
        self.assertFalse(self.sup.admission_gate.is_frozen)
        self.sup._enable_cuda_sleep = False
        with self.assertRaises(CheckpointError): self.sup.cuda_sleep()
        self.assertEqual(self.sup._checkpoint_factory.call_count, 1)
    def test_unloaded_lazy_sleep_does_not_prevent_later_load(self):
        self.eng._proc = None
        self.eng._started = False
        with self.assertRaises(CheckpointError): self.sup.cuda_sleep()
        self.assertFalse(self.eng._cuda_sleep_blocked)
        self.assertFalse(self.sup.admission_gate.is_frozen)
        self.assertIsNone(self.sup._checkpoint_owner)
        self.assertEqual(self.sup.status().phase, "unloaded")
        with mock.patch.object(self.eng, "start", side_effect=RuntimeError("reached load")) as start:
            with self.assertRaises(RuntimeError): self.sup.load()
            start.assert_called_once()
    def test_exited_checkpoint_owner_requires_explicit_recovery(self):
        self.sup.cuda_sleep()
        self.eng._proc.exited = True
        self.assertEqual(self.sup.status().phase, "sleep_error")
        self.assertFalse(self.sup.status().loaded)
        self.assertIsNone(self.sup.status().pid)
        st = self.sup.sleep_status()
        self.assertFalse(st["sleeping"])
        self.assertEqual(st["state"], "owner_exited")
        self.assertEqual(st["phase"], "sleep_error")
        self.assertIsNone(st["pid"])
        with mock.patch.object(self.sup, "_stop_and_release_locked", return_value=True):
            self.sup.unload()
        self.assertIsNone(self.sup._checkpoint_owner)
        self.assertFalse(self.sup.admission_gate.is_frozen)
        self.assertFalse(self.eng._cuda_sleep_blocked)
    def test_replaced_process_never_receives_old_checkpoint(self):
        self.sup.cuda_sleep()
        self.eng._proc = Child()
        self.assertFalse(self.sup.status().loaded)
        self.assertEqual(self.sup.status().phase, "sleep_error")
        self.assertIsNone(self.sup.status().pid)
        st = self.sup.sleep_status()
        self.assertFalse(st["sleeping"])
        self.assertEqual(st["state"], "owner_changed")
        self.assertEqual(st["phase"], "sleep_error")
        self.assertIsNone(st["pid"])
        count = len(self.driver.calls)
        with self.assertRaises(CheckpointError): self.sup.cuda_sleep(wake=True)
        self.assertEqual(len(self.driver.calls), count)
        self.assertTrue(self.sup.admission_gate.is_frozen)
    def test_concurrent_lifecycle_is_busy_and_process_pinned(self):
        entered, release = threading.Event(), threading.Event()
        self.driver.block = entered, release
        errors = []
        def sleep():
            try: self.sup.cuda_sleep()
            except Exception as exc: errors.append(exc)
        worker = threading.Thread(target=sleep)
        worker.start()
        self.assertTrue(entered.wait(2))
        try:
            with self.assertRaises(EngineBusyError): self.sup.cuda_sleep(wake=True)
            # Native start cannot race a driver call; its lifecycle lock is pinned.
            self.assertFalse(self.eng._lifecycle_lock.acquire(blocking=False))
            self.assertEqual(self.sup.sleep_status()["phase"], "suspending")
        finally:
            release.set(); worker.join(2)
        self.assertFalse(errors)

    def test_non_cuda_and_failed_idle_probe_do_not_touch_driver(self):
        self.sup._spec = replace(self.sup.active_spec, effective_backend="cpu")
        with self.assertRaises(CheckpointError): self.sup.cuda_sleep()
        self.assertFalse(self.sup.admission_gate.is_frozen)
        self.assertFalse(self.eng._cuda_sleep_blocked)
        self.sup._spec = replace(self.sup.active_spec, effective_backend="cuda13")
        self.sup._active_request_count = mock.Mock(side_effect=RuntimeError("probe failed"))
        with self.assertRaisesRegex(CheckpointError, "cannot verify idle"):
            self.sup.cuda_sleep()
        self.assertFalse(self.sup.admission_gate.is_frozen)
        self.assertEqual(self.driver.calls, [])

    def test_same_process_object_new_generation_is_not_old_checkpoint(self):
        self.sup.cuda_sleep()
        self.eng._process_generation += 1
        st = self.sup.sleep_status()
        self.assertEqual(st["state"], "owner_changed")
        self.assertFalse(st["sleeping"])
        self.assertIsNone(st["pid"])
        self.assertEqual(self.sup.status().phase, "sleep_error")
        with self.assertRaises(CheckpointError): self.sup.cuda_sleep(wake=True)
        self.assertEqual(self.driver.calls, ["lock", "checkpoint"])

    def test_owner_exit_during_lock_never_checkpoints_another_pid(self):
        def lock(pid):
            self.driver.calls.append("lock")
            self.eng._proc.exited = True
        self.driver.lock = lock
        with self.assertRaises(CheckpointError): self.sup.cuda_sleep()
        self.assertEqual(self.driver.calls, ["lock"])
        self.assertEqual(self.sup._checkpoint_state, "unknown")
        self.assertEqual(self.sup.sleep_status()["state"], "owner_exited")
        self.assertTrue(self.sup.admission_gate.is_frozen)


class DriverAbiTests(unittest.TestCase):
    def test_driver_argument_types_lock_timeout_and_return_errors(self):
        lib = mock.Mock()
        names = ["cuInit", "cuCheckpointProcessGetState", "cuCheckpointProcessLock",
                 "cuCheckpointProcessCheckpoint", "cuCheckpointProcessRestore", "cuCheckpointProcessUnlock"]
        for name in names:
            getattr(lib, name).return_value = 0
        def state(pid, ptr):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_int)).contents.value = 0
            return 0
        lib.cuCheckpointProcessGetState.side_effect = state
        with mock.patch("maya_app.serve.cuda_checkpoint.sys.platform", "linux"), mock.patch("ctypes.CDLL", return_value=lib):
            driver = CudaCheckpoint()
        self.assertEqual(driver.state(42), 0)
        driver.lock(42)
        args = lib.cuCheckpointProcessLock.call_args.args[1]._obj
        self.assertEqual(ctypes.sizeof(args), 64)
        self.assertEqual(args.timeout_ms, 5000)
        self.assertEqual(list(args.reserved1), [0] * 7)
        driver.checkpoint(42); driver.restore(42); driver.unlock(42)
        lib.cuCheckpointProcessCheckpoint.assert_called_once_with(42, None)
        lib.cuCheckpointProcessRestore.assert_called_once_with(42, None)
        lib.cuCheckpointProcessUnlock.return_value = 999
        with self.assertRaisesRegex(CheckpointError, "CUDA error 999"):
            driver.unlock(42)


class HttpTests(unittest.TestCase):
    def setUp(self):
        self.eng, self.driver = engine(), Driver()
        self.srv = create_server(self.eng, host="127.0.0.1", port=0,
                                 enable_cuda_sleep=True, enable_web_ui=False,
                                 api_key="inference-test", control_api_key="control-test")
        self.srv.supervisor._checkpoint_factory = lambda: self.driver
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()
    def tearDown(self):
        self.srv.shutdown(); self.thread.join(3)
        # No real child was created by these CPU HTTP tests.
        self.eng._proc = None
        self.srv.server_close()
    def request(self, method="POST", path="/sleep", headers=None, body=b""):
        conn = http.client.HTTPConnection("127.0.0.1", self.srv.server_port, timeout=3)
        h = {"X-Maya-Control-Key": "control-test", **(headers or {})}
        try:
            conn.request(method, path, body=body, headers=h)
            res = conn.getresponse()
            return res.status, json.loads(res.read())
        finally: conn.close()
    def test_sleep_wake_status_health_and_busy_load(self):
        self.assertEqual(self.request()[0], 200)
        status, out = self.request("GET", "/sleep/status")
        self.assertEqual(status, 200); self.assertTrue(out["sleeping"])
        _, health = self.request("GET", "/health")
        self.assertEqual(health["status"], "sleeping")
        self.assertFalse(health["model_loaded"])
        self.assertEqual(self.request(path="/models/load")[0], 409)
        self.assertEqual(self.request(path="/models/unload")[0], 409)
        for path in ("/v1/chat/completions", "/v1/messages", "/v1/responses", "/api/count", "/tokenize"):
            self.assertEqual(self.request(path=path, body=b"{}")[0], 409)
        self.assertEqual(self.request(path="/wake")[0], 200)
    def test_auth_origin_host_and_no_inference_key_escalation(self):
        for path in ("/sleep", "/wake", "/sleep/status"):
            method = "GET" if path.endswith("status") else "POST"
            for headers in ({"X-Maya-Control-Key": ""},
                            {"X-Maya-Control-Key": "", "Authorization": "Bearer inference-test"},
                            {"Origin": "http://attacker.invalid"}, {"Host": "attacker.invalid"}):
                self.assertIn(self.request(method, path, headers)[0], (401, 403))
        self.assertEqual(self.driver.calls, [])
    def test_busy_and_failed_restore_http_codes(self):
        self.srv.supervisor.admission_gate.try_admit()
        self.assertEqual(self.request()[0], 409)
        self.srv.supervisor.admission_gate.release()
        self.assertEqual(self.request()[0], 200)
        self.driver.fail = "restore"
        code, out = self.request(path="/wake")
        self.assertEqual(code, 503); self.assertEqual(out["sleep"]["state"], "checkpointed")
        self.driver.fail = None
        self.assertEqual(self.request(path="/wake")[0], 200)
    def test_disabled_default_and_body_validation(self):
        self.assertEqual(self.request(body=b'{"unexpected":1}')[0], 400)
        self.assertEqual(self.request(body=b'{}')[0], 200)
        self.assertEqual(self.request(path="/wake", body=b'{}')[0], 200)
        for raw in (b'null', b'[]', b'broken'):
            self.assertEqual(self.request(body=raw)[0], 400)
        self.srv.config.enable_cuda_sleep = False
        self.assertEqual(self.request()[0], 404)
        self.assertEqual(self.request("GET", "/sleep/status")[0], 404)
    def test_resumable_worker_keeps_admission_and_handles_launch_failure(self):
        cls = self.srv.RequestHandlerClass
        entered, release = threading.Event(), threading.Event()
        def run(handler, **kwargs):
            entered.set()
            release.wait(3)
            return GenerationOutcome("ok", "", "stop", None, 1, 1)
        payload = json.dumps({"messages": [{"role": "user", "content": "hi"}],
                              "stream": True, "maya_resume": True}).encode()
        with mock.patch.object(cls, "_prepare_multimodal_prompt", return_value=([1], [], [], 0, True)), mock.patch.object(cls, "_run_generation", run):
            conn = http.client.HTTPConnection("127.0.0.1", self.srv.server_port, timeout=3)
            try:
                conn.request("POST", "/v1/chat/completions", payload,
                             {"Content-Type": "application/json", "Authorization": "Bearer inference-test"})
                res = conn.getresponse()
                self.assertEqual(res.status, 200)
                self.assertTrue(entered.wait(2))
                # Separate worker lease, in addition to the HTTP handler lease.
                self.assertGreaterEqual(self.srv.supervisor.admission_gate.in_flight, 2)
                self.assertEqual(self.request()[0], 409)
                release.set(); res.read()
            finally:
                release.set(); conn.close()
            original_start = threading.Thread.start
            def fail_worker(thread):
                if thread.name.startswith("maya-stream-"):
                    raise RuntimeError("isolated worker launch failure")
                return original_start(thread)
            with mock.patch.object(threading.Thread, "start", fail_worker):
                self.assertEqual(self.request(path="/v1/chat/completions", body=payload,
                                             headers={"Content-Type": "application/json", "Authorization": "Bearer inference-test"})[0], 503)
        self.assertEqual(self.srv.supervisor.admission_gate.in_flight, 0)

    def test_preprocessing_admission_covers_token_probe(self):
        entered, release = threading.Event(), threading.Event()
        original = self.srv.RequestHandlerClass._handle_tokenize_post
        def probe(handler):
            entered.set(); release.wait(3)
            handler._send_json(200, {"tokens": []})
        self.srv.RequestHandlerClass._handle_tokenize_post = probe
        result = []
        worker = threading.Thread(target=lambda: result.append(self.request(path="/tokenize")))
        worker.start(); self.assertTrue(entered.wait(2))
        try:
            self.assertEqual(self.request()[0], 409)
            self.assertEqual(self.driver.calls, [])
        finally:
            release.set(); worker.join(3)
            self.srv.RequestHandlerClass._handle_tokenize_post = original
        self.assertEqual(result[0][0], 200)
        self.assertEqual(self.srv.supervisor.admission_gate.in_flight, 0)


if __name__ == "__main__":
    unittest.main()
