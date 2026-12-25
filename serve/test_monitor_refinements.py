"""Offline Monitor contracts: consent, request identity, live rows and load clocks."""
import json
import os
import threading
import time
import unittest
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

from serve import server
from serve.test_models import Served


class LoadTelemetry(Served):
    def setUp(self):
        with mock.patch.object(server.Service, 'start_telemetry'):
            super().setUp()

    def test_idle_cold_load_is_visible_and_not_a_switch_or_inference(self):
        self.svc.monitor_prompts = True
        self.svc.model_management = True
        self.svc.enable_residency(mock.Mock(engine='mock', script=['hello'], idle_unload=None,
                                             gpu=None, tokenizer='missing', fit_max_tokens=False))
        engine = self.svc.engine
        entered, release = threading.Event(), threading.Event()
        alive = threading.Event()
        alive.set()
        engine.close = alive.clear
        engine.alive = alive.is_set
        def restart():
            entered.set()
            if not release.wait(5):
                raise RuntimeError('test did not release engine startup')
            alive.set()
        engine.restart = restart
        self.assertEqual(self.svc.unload(), 'unloaded')
        with ThreadPoolExecutor(1) as pool:
            request = pool.submit(self.req, 'POST', '/v1/chat/completions',
                                  {'messages': [{'role': 'user', 'content': 'Hello'}], 'max_tokens': 16})
            try:
                self.assertTrue(entered.wait(2))
                time.sleep(.025)
                poll = self.req('GET', '/metrics')[1]
                self.assertEqual(poll['swap']['phase'], 'cold_load')
                self.assertEqual(poll['live']['state'], 'loading')
                row, = poll['queued']
                self.assertEqual(row['load_phase'], 'cold_load')
                self.assertGreater(row['load_s'], 0)
                self.assertEqual(row['switch_s'], 0)
                code, detail = self.req('GET', f"/metrics/requests/{row['id']}")
                self.assertEqual(code, 200, detail)
                self.assertEqual(detail, {'id': row['id'], 'state': 'model_queue'})
            finally:
                release.set()
            self.assertEqual(request.result(timeout=3)[0], 200)
        done, = self.req('GET', '/metrics')[1]['requests']
        self.assertEqual(done['id'], row['id'])
        self.assertGreaterEqual(done['load_s'], row['load_s'])
        self.assertEqual(done['switch_s'], 0)
        detail = self.req('GET', f"/metrics/requests/{row['id']}")[1]
        self.assertIn('Hello', detail['prompt']['text'])

    def test_warm_switch_excludes_drain_and_survives_queue_live_history(self):
        self.svc.model_management = True
        self.svc.enable_residency(mock.Mock(engine='mock', script=['hello'], idle_unload=None,
                                             gpu=None, tokenizer='missing', fit_max_tokens=False))
        gate = self.svc.residency
        loading, loaded, generating, finish = (threading.Event() for _ in range(4))
        def swap(target):
            loading.set()
            if not loaded.wait(5):
                raise RuntimeError('test did not release swap')
            return 1
        gate.swap = swap
        original = self.svc.engine.generate
        def generate(*args, **kwargs):
            gen = original(*args, **kwargs)
            yield next(gen)
            generating.set()
            if not finish.wait(5):
                raise RuntimeError('test did not release generation')
            yield from gen
        self.svc.engine.generate = generate
        with ThreadPoolExecutor(1) as pool:
            try:
                with gate.admit(threading.Event()):
                    gate.load(self.other.name)
                    pending = pool.submit(self.req, 'POST', '/v1/chat/completions', {
                        'model': self.other.stem, 'messages': [{'role': 'user', 'content': 'warm'}], 'max_tokens': 16})
                    with gate.cv:
                        self.assertTrue(gate.cv.wait_for(lambda: len(gate.queue) == 1, 2))
                    time.sleep(.025)
                    poll = self.req('GET', '/metrics')[1]
                    row, = poll['queued']
                    self.assertEqual((row['load_phase'], row['switch_s'], row['load_s']), ('draining', 0, 0))
                self.assertTrue(loading.wait(2))
                time.sleep(.025)
                poll = self.req('GET', '/metrics')[1]
                row, = poll['queued']
                self.assertEqual(poll['swap']['phase'], 'loading')
                self.assertGreater(row['switch_s'], 0)
                self.assertEqual(row['load_s'], 0)
                loaded.set()
                self.assertTrue(generating.wait(2))
                live, = self.req('GET', '/metrics')[1]['inflight']
                self.assertEqual(live['id'], row['id'])
                self.assertGreaterEqual(live['switch_s'], row['switch_s'])
                self.assertEqual(live['load_s'], 0)
            finally:
                loaded.set()
                finish.set()
            self.assertEqual(pending.result(timeout=3)[0], 200)
        done, = self.req('GET', '/metrics')[1]['requests']
        self.assertEqual((done['id'], done['switch_s'], done['load_s']),
                         (live['id'], live['switch_s'], 0))


class Clocks(unittest.TestCase):
    def test_drain_is_excluded_and_cold_load_has_its_own_clock(self):
        gate = server.Residency('a', lambda _: 1)
        gate.state = 'loading'
        gate.hold_started = 10
        gate.load_started = None
        self.assertEqual(gate.switch_clock(90), 0)
        gate.load_started = 90
        self.assertEqual(gate.clocks(93), (3, 0))
        gate.cold = True
        self.assertEqual(gate.clocks(94), (0, 4))
        gate.switch_total, gate.cold_total = gate.clocks(94)
        gate.state = 'ready'
        self.assertEqual(gate.clocks(100), (0, 4))


class PromptDetails(Served):
    def test_history_eviction_expires_prompt_instead_of_falling_back_to_latest(self):
        self.assertEqual(self.req('POST', '/v1/chat/completions', {
            'messages': [{'role': 'user', 'content': 'EXPIRES'}], 'max_tokens': 3})[0], 200)
        row = self.req('GET', '/metrics')[1]['requests'][0]
        self.assertEqual(self.req('GET', f"/metrics/requests/{row['id']}")[0], 200)
        with self.svc.status_lock:
            for i in range(self.svc.history.maxlen):
                self.svc.history.append({'id': row['id'] + i + 1, 'prompt': {'text': 'FOREIGN'}})
        code, detail = self.req('GET', f"/metrics/requests/{row['id']}")
        self.assertEqual(code, 404)
        self.assertNotIn('FOREIGN', json.dumps(detail))

    def test_excerpt_caps_decoded_text_and_decode_failure_does_not_fail_inference(self):
        with mock.patch.object(self.svc.tok, 'decode', return_value='X' * 100000):
            for n in (10, 100000):
                p = self.svc._prompt_excerpt(list(range(n)))
                self.assertTrue(p['text_truncated'])
                self.assertLessEqual(len(p['head']) + len(p['tail']), 10240)
        with mock.patch.object(self.svc.tok, 'decode', side_effect=ValueError('bad decode')):
            self.assertIsNone(self.svc._prompt_excerpt([1]))

    def test_fifo_rows_and_prompt_identity_survive_live_to_history(self):
        entered, release = threading.Event(), threading.Event()
        original = self.svc.engine.generate

        def generate(*args, **kwargs):
            gen = original(*args, **kwargs)
            yield next(gen)
            entered.set()
            if not release.wait(5):
                raise RuntimeError('test did not release generation')
            yield from gen

        self.svc.engine.generate = generate
        def ask(text):
            return self.req('POST', '/v1/chat/completions', {
                'messages': [{'role': 'user', 'content': text}], 'max_tokens': 16})

        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(ask, 'FIRST-PRIVATE')
            try:
                self.assertTrue(entered.wait(2))
                second = pool.submit(ask, 'SECOND-PRIVATE')
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline:
                    poll = self.req('GET', '/metrics')[1]
                    if poll.get('queued'):
                        break
                    time.sleep(.01)
                self.assertEqual(len(poll.get('inflight', [])), 1, poll)
                self.assertEqual(len(poll['queued']), 1, poll)
                running, waiting = poll['inflight'][0], poll['queued'][0]
                self.assertNotEqual(running['id'], waiting['id'])
                self.assertEqual(waiting['state'], 'queued')
                self.assertGreaterEqual(waiting['waited_s'], 0)
                self.assertEqual(running['api'], 'openai')
                self.assertNotIn('PRIVATE', json.dumps(poll))
                for row, own, other in ((running, 'FIRST-PRIVATE', 'SECOND-PRIVATE'),
                                        (waiting, 'SECOND-PRIVATE', 'FIRST-PRIVATE')):
                    code, detail = self.req('GET', f"/metrics/requests/{row['id']}")
                    self.assertEqual(code, 200, detail)
                    self.assertIn(own, detail['prompt']['text'])
                    self.assertNotIn(other, detail['prompt']['text'])
            finally:
                release.set()
            self.assertEqual(first.result(timeout=3)[0], 200)
            self.assertEqual(second.result(timeout=3)[0], 200)
        done = self.req('GET', '/metrics')[1]
        self.assertEqual(done['inflight'], [])
        self.assertEqual(done['queued'], [])
        self.assertEqual({r['id'] for r in done['requests']}, {running['id'], waiting['id']})
        for row, own in ((running, 'FIRST-PRIVATE'), (waiting, 'SECOND-PRIVATE')):
            self.assertIn(own, self.req('GET', f"/metrics/requests/{row['id']}")[1]['prompt']['text'])

    def setUp(self):
        with mock.patch.dict(os.environ, {'MAYA_MONITOR_PROMPTS': '1'}), \
                mock.patch.object(server.Service, 'start_telemetry'):
            super().setUp()

    def test_click_fetches_bounded_prompt_but_poll_never_contains_text(self):
        self.svc.api_key = 'monitor-secret'
        auth = {'Authorization': 'Bearer monitor-secret'}
        text = 'HEAD-MARKER-' + 'x' * 10000 + '-TAIL-MARKER'
        code, answer = self.req('POST', '/v1/chat/completions', {
            'messages': [{'role': 'user', 'content': text}], 'max_tokens': 3}, auth)
        self.assertEqual(code, 200, answer)
        for path in ('/metrics', '/metrics?requests=all'):
            code, poll = self.req('GET', path, headers=auth)
            self.assertEqual(code, 200)
            self.assertNotIn('HEAD-MARKER', json.dumps(poll))
            row, = poll['requests']
            self.assertNotIn('prompt', row)
        path = f"/metrics/requests/{row['id']}"
        self.assertEqual(self.req('GET', path)[0], 401)
        with urllib.request.urlopen(urllib.request.Request(self.base + path, headers=auth)) as response:
            self.assertEqual(response.headers['Cache-Control'], 'private, no-store')
        code, detail = self.req('GET', path, headers=auth)
        self.assertEqual(code, 200, detail)
        self.assertEqual(detail['id'], row['id'])
        prompt = detail['prompt']
        self.assertEqual(prompt['tokens'], row['prompt_tokens'])
        self.assertGreater(prompt['omitted'], 0)
        self.assertIn('HEAD-MARKER', prompt['head'])
        self.assertIn('TAIL-MARKER', prompt['tail'])
        self.assertLess(len(json.dumps(prompt)), 20000)
        self.assertEqual(self.req('GET', '/metrics/requests/nope', headers=auth)[0], 404)
        self.assertEqual(self.req('GET', '/metrics/requests/999999999', headers=auth)[0], 404)
