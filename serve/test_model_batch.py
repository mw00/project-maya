"""CPU-only resident-model scheduling; the generation FIFO remains the capacity gate."""
import os
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

from serve.residency import Residency, Unavailable
from serve import test_models as fixtures


class ModelBatch(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.events = []

    def gate(self, **env):
        with mock.patch.dict(os.environ, env):
            return Residency('a', lambda target: self.events.append(target) or 1)

    def order(self, gate, requests, after_enqueue=lambda gate, i: None, expected_errors=None):
        done, errors, workers = [], [], []

        def ask(label, target, cancel=None, check_load=None):
            try:
                with gate.admit(cancel or threading.Event(), target, check_load=check_load):
                    done.append((label, gate.current))
            except Exception as exc:
                errors.append((label, str(exc)))

        with gate.admit(threading.Event(), 'a'):
            for i, request in enumerate(requests, 1):
                worker = threading.Thread(target=ask, args=request, daemon=True)
                workers.append(worker)
                worker.start()
                with gate.cv:
                    self.assertTrue(gate.cv.wait_for(
                        lambda: len(gate.queue) + len(done) + len(errors) == i, 2))
                    after_enqueue(gate, i)
        for worker in workers:
            worker.join(3)
            self.assertFalse(worker.is_alive(), 'request stuck in model queue')
        self.assertEqual(errors, expected_errors or [])
        with gate.cv:
            self.assertTrue(gate.cv.wait_for(lambda: not gate.active and not gate.queue, 2))
        self.assertEqual((gate.requested, gate.rejected, gate.observed), ({}, {}, {}))
        return done

    def test_cancelled_automatic_head_does_not_load_unneeded_model(self):
        for enabled in ('0', '1'):
            with self.subTest(enabled=enabled):
                self.events.clear()
                cancel = threading.Event()
                gate = self.gate(MAYA_MODEL_BATCH=enabled)
                done = self.order(gate, [('b', 'b', cancel), ('a', 'a')],
                                  lambda gate, i: cancel.set() if i == 1 else None,
                                  expected_errors=[('b', 'disconnected')])
                self.assertEqual(done, [('a', 'a')])
                self.assertEqual(self.events, [])

    def test_default_and_malformed_flags_keep_strict_fifo(self):
        for value in (None, '', '0', 'false', 'off', 'no', 'true', 'yes', '2', '1 ', 'garbage'):
            with self.subTest(value=value):
                self.events.clear()
                env = {'MAYA_MODEL_BATCH_MAX': '100', 'MAYA_MODEL_BATCH_WAIT_S': '100'}
                if value is not None:
                    env['MAYA_MODEL_BATCH'] = value
                self.assertEqual(self.order(self.gate(**env), [('b', 'b'), ('a', 'a')]),
                                 [('b', 'b'), ('a', 'a')])
                self.assertEqual(self.events, ['b', 'a'])

    def test_invalid_fairness_settings_fail_closed(self):
        for key, values in (
                ('MAYA_MODEL_BATCH_MAX', ('0', '-1', '', 'invalid', '1.5')),
                ('MAYA_MODEL_BATCH_WAIT_S', ('0', '-1', '', 'invalid', 'nan', 'inf', '-inf'))):
            for value in values:
                with self.subTest(key=key, value=value):
                    self.events.clear()
                    gate = self.gate(MAYA_MODEL_BATCH='1', **{key: value})
                    self.assertEqual(self.order(gate, [('b', 'b'), ('a', 'a')]),
                                     [('b', 'b'), ('a', 'a')])
                    self.assertEqual(self.events, ['b', 'a'])

    def test_oldest_waiter_age_stops_new_bypasses(self):
        gate = self.gate(MAYA_MODEL_BATCH='1')

        def age_head(gate, i):
            if i == 1:
                gate.queue[0].queued_at -= 61

        self.assertEqual(self.order(gate, [('b', 'b'), ('a', 'a')], age_head),
                         [('b', 'b'), ('a', 'a')])
        self.assertEqual(self.events, ['b', 'a'])

    def test_bypass_count_is_per_waiter_and_survives_switches(self):
        gate = self.gate(MAYA_MODEL_BATCH='1', MAYA_MODEL_BATCH_MAX='1')
        self.assertEqual(self.order(gate, [('b1', 'b'), ('c', 'c'), ('a', 'a'), ('b2', 'b')]),
                         [('a', 'a'), ('b1', 'b'), ('c', 'c'), ('b2', 'b')])
        self.assertEqual(self.events, ['b', 'c', 'b'])

    def test_explicit_opt_in_batches_resident_requests_in_fifo_order(self):
        gate = self.gate(MAYA_MODEL_BATCH='1')
        self.assertEqual(self.order(gate, [('b', 'b'), ('a1', 'a'), ('a2', 'a')]),
                         [('a1', 'a'), ('a2', 'a'), ('b', 'b')])
        self.assertEqual(self.events, ['b'])

    def test_default_budget_is_four_bypasses_within_sixty_seconds(self):
        gate = self.gate(MAYA_MODEL_BATCH='1')
        self.assertEqual((gate.batch_max, gate.batch_wait), (4, 60))
        requests = [('b', 'b')] + [(f'a{i}', 'a') for i in range(1, 6)]
        self.assertEqual(self.order(gate, requests),
                         [(f'a{i}', 'a') for i in range(1, 5)] + [('b', 'b'), ('a5', 'a')])
        self.assertEqual(self.events, ['b', 'a'])

    def test_pinned_reload_unloads_resident_before_drain_finishes(self):
        gate = self.gate(MAYA_MODEL_BATCH='1')

        def unloaded(gate, i):
            if i == 1:
                gate._before_load = 'unloaded'

        self.assertEqual(self.order(gate, [('b', 'b'), ('a', 'a')], unloaded),
                         [('b', 'b'), ('a', 'a')])
        self.assertEqual(self.events, ['b', 'a'])

    def test_implicit_target_is_a_fifo_barrier(self):
        gate = self.gate(MAYA_MODEL_BATCH='1')
        self.assertEqual(self.order(gate, [('b', 'b'), ('implicit', None), ('a', 'a')]),
                         [('b', 'b'), ('implicit', 'b'), ('a', 'a')])
        self.assertEqual(self.events, ['b', 'a'])

    def test_manual_load_disables_pending_batch(self):
        gate = self.gate(MAYA_MODEL_BATCH='1')
        done = self.order(gate, [('b', 'b'), ('a', 'a')],
                          lambda gate, i: gate.load('c') if i == 1 else None)
        self.assertEqual(done, [('b', 'b'), ('a', 'a')])
        self.assertEqual(self.events, ['c', 'b', 'a'])

    def test_cancelled_resident_candidate_does_not_spend_bypass_budget(self):
        gate = self.gate(MAYA_MODEL_BATCH='1', MAYA_MODEL_BATCH_MAX='1')
        cancel = threading.Event()
        cancel.set()
        done = self.order(gate, [('b', 'b'), ('cancel', 'a', cancel), ('a', 'a')],
                          expected_errors=[('cancel', 'disconnected')])
        self.assertEqual(done, [('a', 'a'), ('b', 'b')])
        self.assertEqual(self.events, ['b'])

    def test_cancelled_load_owner_requires_next_head_authorization(self):
        gate = self.gate(MAYA_MODEL_BATCH='1')
        cancel = threading.Event()
        denied = mock.Mock(side_effect=PermissionError('management denied'))
        done = self.order(gate, [('b', 'b', cancel), ('c', 'c', None, denied), ('a', 'a')],
                          lambda gate, i: cancel.set() if i == 1 else None,
                          expected_errors=[('b', 'disconnected'), ('c', 'management denied')])
        self.assertEqual(done, [('a', 'a')])
        denied.assert_called_once_with()
        self.assertEqual(self.events, [])

    def test_no_batching_after_loader_starts_or_on_cold_start(self):
        for state in ('ready', 'unloaded'):
            with self.subTest(state=state):
                gate = self.gate(MAYA_MODEL_BATCH='1')
                gate.state = state
                entered, release = threading.Event(), threading.Event()
                self.addCleanup(release.set)

                def swap(target):
                    entered.set()
                    self.assertTrue(release.wait(3))
                    return 1

                gate.swap = swap

                def ask(target):
                    with gate.admit(threading.Event(), target):
                        return gate.current

                with ThreadPoolExecutor(2) as pool:
                    first = pool.submit(ask, 'b')
                    self.assertTrue(entered.wait(2))
                    second = pool.submit(ask, 'a')
                    with gate.cv:
                        self.assertTrue(gate.cv.wait_for(lambda: len(gate.queue) == 2, 2))
                    self.assertFalse(first.done())
                    self.assertFalse(second.done())
                    release.set()
                    self.assertEqual((first.result(3), second.result(3)), ('b', 'a'))

    def test_batched_pins_enter_generation_fifo_above_capacity_and_drain_before_swap(self):
        from serve.server import FairLock
        gate = self.gate(MAYA_MODEL_BATCH='1')
        fifo = FairLock()

        def ask(target):
            with gate.admit(threading.Event(), target):
                with fifo:
                    return gate.current

        with ThreadPoolExecutor(2) as pool:
            with gate.admit(threading.Event(), 'a'), fifo:
                foreign = pool.submit(ask, 'b')
                with gate.cv:
                    self.assertTrue(gate.cv.wait_for(lambda: len(gate.queue) == 1, 2))
                resident = pool.submit(ask, 'a')
                with gate.cv:
                    self.assertTrue(gate.cv.wait_for(lambda: gate.active == 2, 2))
                self.assertEqual(gate.capacity, 1)
                self.assertEqual(self.events, [])
            self.assertEqual(resident.result(3), 'a')
            self.assertEqual(foreign.result(3), 'b')
        self.assertEqual(self.events, ['b'])
        self.assertEqual((gate.active, gate.queue, fifo.waiting()), (0, [], 0))

    def test_batching_does_not_bypass_hold_queue_limit(self):
        gate = self.gate(MAYA_MODEL_BATCH='1')
        gate.limit = 1
        with ThreadPoolExecutor(1) as pool:
            with gate.admit(threading.Event(), 'a'):
                def foreign_request():
                    with gate.admit(threading.Event(), 'b'):
                        return gate.current
                foreign = pool.submit(foreign_request)
                with gate.cv:
                    self.assertTrue(gate.cv.wait_for(lambda: len(gate.queue) == 1, 2))
                with self.assertRaisesRegex(Unavailable, 'queue full'):
                    with gate.admit(threading.Event(), 'a'):
                        self.fail('hold limit ignored')
            self.assertEqual(foreign.result(3), 'b')


class ModelBatchHTTP(fixtures.Served):
    def enable(self, batch):
        env = {'MAYA_MODEL_BATCH': batch, 'MAYA_MODEL_BATCH_MAX': '4', 'MAYA_MODEL_BATCH_WAIT_S': '60'}
        with mock.patch.dict(os.environ, env):
            self.svc.enable_residency(mock.Mock(engine='mock', script=['hello'], idle_unload=None,
                                               gpu=None, tokenizer='missing', fit_max_tokens=False))
        self.svc.residency.swap = mock.Mock(wraps=self.svc.residency.swap)
        return self.svc.residency

    def completion(self, config):
        return self.req('POST', '/v1/chat/completions',
                        {'model': config.stem, 'messages': [{'role': 'user', 'content': 'hello'}]})

    def test_explicit_opt_in_serves_resident_without_switch_round_trip(self):
        self.svc.model_management = True
        gate = self.enable('1')
        original_model, sock = self.svc.model, self.httpd.socket.fileno()
        with ThreadPoolExecutor(2) as pool:
            with gate.admit(threading.Event()):
                foreign = pool.submit(self.completion, self.other)
                with gate.cv:
                    self.assertTrue(gate.cv.wait_for(lambda: len(gate.queue) == 1, 2))
                live = self.req('GET', '/metrics')[1]
                self.assertEqual(live['swap']['phase'], 'draining')
                resident = pool.submit(self.completion, self.cfg)
                status, result = resident.result(3)
                self.assertEqual((status, result['model']), (200, original_model))
                gate.swap.assert_not_called()
                self.assertFalse(foreign.done())
            status, result = foreign.result(3)
            self.assertEqual((status, result['model']), (200, fixtures.M.read(self.other)['model_name']))
        gate.swap.assert_called_once_with(self.other.name)
        self.assertEqual(self.httpd.socket.fileno(), sock)
        self.assertEqual(self.req('GET', '/metrics')[1]['queued'], [])

    def test_batch_bypass_keeps_monitor_identity_clocks_and_prompt_isolation(self):
        import json
        import time
        self.svc.model_management = True
        self.svc.monitor_prompts = True
        gate = self.enable('1')
        loading, release = threading.Event(), threading.Event()
        original = gate.swap

        def swap(target):
            loading.set()
            if not release.wait(5):
                raise RuntimeError('test did not release swap')
            return original(target)

        gate.swap = swap

        def ask(config, text):
            return self.req('POST', '/v1/chat/completions', {
                'model': config.stem, 'messages': [{'role': 'user', 'content': text}]})

        with ThreadPoolExecutor(1) as pool:
            try:
                with gate.admit(threading.Event(), self.cfg.name):
                    foreign = pool.submit(ask, self.other, 'FOREIGN-PRIVATE')
                    with gate.cv:
                        self.assertTrue(gate.cv.wait_for(lambda: len(gate.queue) == 1, 2))
                    row, = self.req('GET', '/metrics')[1]['queued']
                    self.assertEqual((row['load_phase'], row['switch_s'], row['load_s']), ('draining', 0, 0))
                    self.assertEqual(self.req('GET', f"/metrics/requests/{row['id']}")[1],
                                     {'id': row['id'], 'state': 'model_queue'})
                    self.assertEqual(ask(self.cfg, 'RESIDENT-PRIVATE')[0], 200)
                    poll = self.req('GET', '/metrics?requests=all')[1]
                    self.assertNotIn('PRIVATE', json.dumps(poll))
                    resident, = poll['requests']
                    self.assertNotEqual(resident['id'], row['id'])
                    self.assertEqual((resident['switch_s'], resident['load_s']), (0, 0))
                    self.assertEqual(poll['queued'][0]['id'], row['id'])
                    detail = self.req('GET', f"/metrics/requests/{resident['id']}")[1]
                    self.assertIn('RESIDENT-PRIVATE', detail['prompt']['text'])
                    self.assertNotIn('FOREIGN-PRIVATE', json.dumps(detail))
                    self.assertFalse(loading.is_set())
                self.assertTrue(loading.wait(2))
                time.sleep(.025)
                active_row, = self.req('GET', '/metrics')[1]['queued']
                self.assertEqual(active_row['id'], row['id'])
                self.assertGreater(active_row['switch_s'], 0)
                self.assertEqual(active_row['load_s'], 0)
            finally:
                release.set()
            self.assertEqual(foreign.result(3)[0], 200)
        poll = self.req('GET', '/metrics?requests=all')[1]
        self.assertNotIn('PRIVATE', json.dumps(poll))
        completed = next(r for r in poll['requests'] if r['id'] == row['id'])
        self.assertGreaterEqual(completed['switch_s'], active_row['switch_s'])
        self.assertEqual(completed['load_s'], 0)
        detail = self.req('GET', f"/metrics/requests/{row['id']}")[1]
        self.assertIn('FOREIGN-PRIVATE', detail['prompt']['text'])
        self.assertNotIn('RESIDENT-PRIVATE', json.dumps(detail))
        with gate.cv:
            self.assertTrue(gate.cv.wait_for(lambda: not gate.active and not gate.queue, 2))
        self.assertEqual(gate.observed, {})

    def test_switching_enabled_without_batch_stays_fifo(self):
        self.svc.model_management = True
        gate = self.enable('0')
        with ThreadPoolExecutor(2) as pool:
            with gate.admit(threading.Event()):
                foreign = pool.submit(self.completion, self.other)
                with gate.cv:
                    self.assertTrue(gate.cv.wait_for(lambda: len(gate.queue) == 1, 2))
                resident = pool.submit(self.completion, self.cfg)
                with gate.cv:
                    self.assertTrue(gate.cv.wait_for(lambda: len(gate.queue) == 2, 2))
                self.assertFalse(foreign.done())
                self.assertFalse(resident.done())
            self.assertEqual(foreign.result(3)[0], 200)
            status, result = resident.result(3)
            self.assertEqual((status, result['model']), (200, fixtures.M.read(self.cfg)['model_name']))
        self.assertEqual(gate.swap.call_args_list,
                         [mock.call(self.other.name), mock.call(self.cfg.name)])

    def test_batch_flag_does_not_enable_parent_switching_gate(self):
        from serve.server import model_switching_enabled
        with mock.patch.dict(os.environ, {'MAYA_MODEL_BATCH': '1', 'MAYA_MODEL_SWITCHING': '0'}):
            self.assertFalse(model_switching_enabled({'engine': 'mock'}))
            self.assertIsNone(self.svc.residency)
            original_model = self.svc.model
            status, result = self.completion(self.other)
        self.assertEqual((status, result['model']), (200, original_model))
        self.assertIsNone(self.svc.residency)
        self.assertEqual(self.svc.config_path, str(self.cfg))

    def test_opt_in_does_not_grant_model_management(self):
        gate = self.enable('1')
        self.svc.model_management = False
        original_model = self.svc.model
        status, result = self.completion(self.other)
        self.assertEqual((status, result['model']), (200, original_model))
        self.assertEqual(self.req('POST', '/models/load', {'model': self.other.stem})[0], 404)
        gate.swap.assert_not_called()
        self.assertEqual((gate.active, gate.queue), (0, []))
        self.assertEqual(self.completion(self.cfg)[0], 200)


if __name__ == '__main__':
    unittest.main()
