"""CPU-only regressions for the four PR3 residency admission review blockers."""
import concurrent.futures
import contextlib
import os
import threading
import time
import unittest
from unittest import mock

from serve import models, server
from serve.test_models import Served
from serve import test_fair as fair_fixtures


class ResidencyBlockers(Served):
    def enable(self, engine='mock'):
        self.svc.model_management = True
        self.svc.enable_residency(mock.Mock(engine=engine, script=['</think>hello'], idle_unload=None,
                                             gpu=None, tokenizer='missing', fit_max_tokens=False))
        return self.svc.residency

    def test_remote_queued_current_target_cannot_reload_after_admin_switch(self):
        self.queued_current_target(remote=True, expected=403)

    def test_queued_current_target_rechecks_management_disabled(self):
        self.queued_current_target(remote=False, expected=404, disable=True)

    def test_keyed_remote_queued_current_target_can_load_when_authorized(self):
        self.svc.api_key = 'test-secret'
        self.queued_current_target(remote=True, expected=200,
                                   headers={'Authorization': 'Bearer test-secret'})

    def queued_current_target(self, remote, expected, disable=False, headers=None):
        gate = self.enable()
        original_swap = gate.swap
        swaps = []

        def swap(target):
            swaps.append(target)
            return original_swap(target)

        gate.swap = swap
        accept = self.httpd.get_request

        def remote_client():
            sock, (_, port) = accept()
            return sock, ('192.0.2.10', port)

        # The target is current at HTTP entry, but not when this queued ticket wakes.
        with mock.patch.object(self.httpd, 'get_request', remote_client if remote else accept), \
                concurrent.futures.ThreadPoolExecutor(1) as pool:
            with gate.admit(threading.Event()):
                gate.load(self.other.name)  # authorized administrator, draining the old request
                pending = pool.submit(self.req, 'POST', '/v1/chat/completions', {
                    'model': self.cfg.stem, 'messages': [{'role': 'user', 'content': 'hello'}]}, headers)
                with gate.cv:
                    self.assertTrue(gate.cv.wait_for(lambda: len(gate.queue) == 1, 2))
                if disable:
                    self.svc.model_management = False
            code, out = pending.result(timeout=5)
        self.assertEqual(code, expected, out)
        authorized = expected == 200
        self.assertEqual(swaps, [self.other.name, self.cfg.name] if authorized else [self.other.name])
        with gate.cv:
            self.assertTrue(gate.cv.wait_for(lambda: gate.active == 0 and not gate.queue, 2))
        self.assertEqual((gate.current, gate.state, gate.active),
                         (self.cfg.name if authorized else self.other.name, 'ready', 0))
        self.assertEqual(self.svc.config_path, str(self.cfg if authorized else self.other))
        self.assertEqual(gate.queue, [])

    def test_worker_pre_teardown_validation_preserves_healthy_resident(self):
        gate = self.enable(engine='maya')
        old = self.svc.engine
        old.close = mock.Mock()
        # The HTTP preflight succeeds; the worker's final check rejects before teardown.
        with mock.patch.object(server, 'engine_spawn_from_config',
                               side_effect=[None, ValueError('target config changed')]), \
                mock.patch.object(server, 'build_runtime') as build:
            code, out = self.req('POST', '/models/load', {'model': self.other.stem})
        self.assertEqual(code, 503, out)
        self.assertEqual((gate.current, gate.state, gate.capacity), (self.cfg.name, 'ready', 1))
        self.assertIs(self.svc.engine, old)
        self.assertFalse(self.svc.unloaded)
        old.close.assert_not_called()
        build.assert_not_called()
        self.assertEqual(models.current_config(self.cfg), self.cfg)
        code, out = self.req('POST', '/v1/chat/completions', {
            'messages': [{'role': 'user', 'content': 'still here'}]})
        self.assertEqual(code, 200, out)

    def test_explicit_load_planning_io_failure_preserves_resident(self):
        self.assert_planning_io_failure('/models/load')

    def test_queued_target_planning_io_failure_preserves_resident(self):
        self.assert_planning_io_failure('/v1/chat/completions')

    def assert_planning_io_failure(self, route):
        gate = self.enable(engine='maya')
        old = self.svc.engine
        old.close = mock.Mock()
        models.remember_config(self.cfg)
        body = {'model': self.other.stem, 'messages': [{'role': 'user', 'content': 'queued target'}]}
        # Entry planning succeeds; final worker planning fails with a socket/probe I/O error.
        with mock.patch.object(server, 'engine_spawn_from_config',
                               side_effect=[None, OSError('planning socket unavailable')]) as plan, \
                mock.patch.object(server, 'build_runtime') as build:
            code, result = self.req('POST', route, body)
        self.assertEqual(code, 503, result)
        self.assertIn('planning socket unavailable', str(result))
        self.assertEqual(plan.call_count, 2)
        with gate.cv:
            self.assertTrue(gate.cv.wait_for(lambda: gate.active == 0 and not gate.queue, 2))
        self.assertEqual((gate.current, gate.target, gate.state, gate.capacity, gate.active),
                         (self.cfg.name, self.cfg.name, 'ready', 1, 0))
        self.assertEqual((gate.queue, gate.requested, gate.rejected), ([], {}, {}))
        self.assertIsNone(gate.failure)
        self.assertIs(self.svc.engine, old)
        self.assertFalse(self.svc.unloaded)
        self.assertEqual(self.svc.fifo.capacity, 1)
        old.close.assert_not_called()
        build.assert_not_called()
        self.assertEqual(models.current_config(self.other), self.cfg)
        code, result = self.req('POST', '/v1/chat/completions', {
            'messages': [{'role': 'user', 'content': 'resident remains usable'}]})
        self.assertEqual(code, 200, result)
        with gate.cv:
            self.assertTrue(gate.cv.wait_for(lambda: gate.active == 0 and not gate.queue, 2))
        self.assertEqual((gate.state, gate.active, gate.queue), ('ready', 0, []))

    def test_pointer_write_failure_keeps_ready_engine_and_reports_restart_risk(self):
        gate = self.enable()
        models.remember_config(self.cfg)
        fresh_engines = []
        build_runtime = server.build_runtime

        def build(*args, **kwargs):
            fresh = build_runtime(*args, **kwargs)
            fresh.fifo.set_capacity(2)
            fresh.engine.close = mock.Mock()
            fresh_engines.append(fresh.engine)
            return fresh

        with mock.patch.object(server, 'build_runtime', side_effect=build), \
                mock.patch.object(models, 'remember_config', side_effect=OSError('disk full')):
            code, out = self.req('POST', '/models/load', {'model': self.other.stem})
        self.assertEqual(code, 200, out)
        self.assertEqual((gate.current, gate.state, gate.capacity), (self.other.name, 'ready', 2))
        self.assertIs(self.svc.engine, fresh_engines[0])
        fresh_engines[0].close.assert_not_called()
        self.assertFalse(self.svc.unloaded)
        self.assertEqual(self.svc.fifo.capacity, 2)
        self.assertEqual(models.current_config(self.cfg), self.cfg)
        swap = self.req('GET', '/api/models')[1]['swap']
        self.assertIn('disk full', swap['persistence_error'])
        self.assertIn('restart', swap['persistence_error'])
        code, out = self.req('POST', '/v1/chat/completions', {
            'messages': [{'role': 'user', 'content': 'new engine still works'}]})
        self.assertEqual(code, 200, out)
        self.assertEqual(out['model'], models.read(self.other)['model_name'])
        code, out = self.req('POST', '/models/load', {'model': self.cfg.stem})
        self.assertEqual(code, 200, out)
        self.assertIsNone(self.req('GET', '/api/models')[1]['swap']['persistence_error'])
        self.assertEqual(models.current_config(self.other), self.cfg)

    def fair_race(self, engine_type):
        gate = self.enable()
        engine = engine_type(self.svc.tok, {'long': fair_fixtures.FairSlices.LONG,
                                         'short': fair_fixtures.FairSlices.SHORT})
        self.svc.engine = engine

        def request(user):
            code, out = self.req('POST', '/v1/chat/completions', {
                'model': self.cfg.stem, 'messages': [{'role': 'user', 'content': user}],
                'reasoning_effort': 'none', 'max_tokens': 4096})
            return code, out, time.monotonic()

        with mock.patch.dict(os.environ, {'MAYA_FAIR_SLICE_S': '0.05'}), \
                concurrent.futures.ThreadPoolExecutor(2) as pool:
            long = pool.submit(request, 'long one')
            deadline = time.monotonic() + 3
            while not engine.calls and time.monotonic() < deadline:
                time.sleep(.001)
            self.assertTrue(engine.calls, 'long request never started')
            short = pool.submit(request, 'short one')
            short_code, short_out, short_done = short.result(timeout=5)
            long_code, long_out, long_done = long.result(timeout=5)
        self.assertEqual(short_code, 200, short_out)
        self.assertEqual(long_code, 200, long_out)
        self.assertEqual(short_out['choices'][0]['message']['content'], fair_fixtures.FairSlices.SHORT)
        self.assertEqual(long_out['choices'][0]['message']['content'], fair_fixtures.FairSlices.LONG)
        self.assertLess(short_done, long_done, 'residency hid the waiter from fair slicing')
        self.assertGreaterEqual(len(engine.calls), 3)
        self.assertEqual((gate.active, gate.queue, self.svc.fifo.waiting()), (0, [], 0))
        self.assertFalse(self.svc.fifo.locked())
        if isinstance(engine, fair_fixtures.PausingEngine):
            self.assertGreater(engine.pauses, 0)

    def test_residency_preserves_fair_yield_and_exact_resumption(self):
        self.fair_race(fair_fixtures.ResumingEngine)

    def test_residency_preserves_pause_based_fair_yield(self):
        self.fair_race(fair_fixtures.PausingEngine)


class WorkerRejectionAndDrain(unittest.TestCase):
    def test_pre_teardown_rejection_only_rejects_affected_waiters_and_can_retry(self):
        release = threading.Event()
        self.addCleanup(release.set)

        def swap(target):
            if target == 'bad':
                release.wait(5)
                raise server.LoadRejected('changed config')
            return 2

        gate = server.Residency('old', swap)
        gate.load('bad')

        def admit(target):
            try:
                with gate.admit(threading.Event(), target):
                    return gate.current
            except server.LoadRejected as exc:
                return str(exc)

        with concurrent.futures.ThreadPoolExecutor(3) as pool:
            results = [pool.submit(admit, target) for target in ('bad', 'old', 'bad')]
            with gate.cv:
                self.assertTrue(gate.cv.wait_for(lambda: len(gate.queue) == 3, timeout=3))
            release.set()
            self.assertEqual([f.result(3) for f in results], ['changed config', 'old', 'changed config'])
        with self.assertRaisesRegex(server.LoadRejected, 'changed config'):
            gate.wait()
        self.assertEqual((gate.current, gate.state, gate.active), ('old', 'ready', 0))
        self.assertIsNone(gate.failure)
        self.assertEqual((gate.requested, gate.rejected, gate.queue), ({}, {}, []))
        gate.load('good')
        self.assertEqual(gate.wait(), 'good')
        self.assertEqual(gate.capacity, 2)

    def test_swap_drains_all_pins_including_generation_fifo_waiters(self):
        swapped = threading.Event()

        def swap(target):
            swapped.set()
            return 1

        gate = server.Residency('old', swap)
        with contextlib.ExitStack() as cleanup:
            first = cleanup.enter_context(contextlib.ExitStack())
            second = cleanup.enter_context(contextlib.ExitStack())
            first.enter_context(gate.admit(threading.Event(), 'old'))
            second.enter_context(gate.admit(threading.Event(), 'old'))
            self.assertEqual(gate.active, 2)  # capacity limits execution, not pins
            gate.load('new')
            first.close()
            self.assertEqual((gate.state, gate.active), ('loading', 1))
            self.assertFalse(swapped.is_set(), 'a FIFO waiter or sliced request still owns the old engine')
            second.close()
            self.assertEqual(gate.wait(), 'new')
        self.assertTrue(swapped.is_set())
        self.assertEqual((gate.active, gate.queue), (0, []))


if __name__ == '__main__':
    unittest.main()
