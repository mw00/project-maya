"""Installed-model discovery and native request switching on the OpenAI-compatible API (CPU mock engine)."""
import json
import os
import unittest
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from serve import model_api, models
from serve.test_models import Served, glm_cfg
from serve import test_model_api as fixtures


class OpenAIModels(Served):
    raw = fixtures.Api.raw

    def setUp(self):
        super().setUp()
        self.svc.model_management = True

    def body(self, path, name):
        if path == '/v1/responses':
            return {'model': name, 'input': 'hello', 'max_output_tokens': 16}
        return {'model': name, 'messages': [{'role': 'user', 'content': 'hello'}],
                'max_tokens': 16, 'stream': False}

    def test_catalog_has_prepared_models_and_legacy_live_alias(self):
        for path in ('/v1/models', '/models'):
            status, data = self.req('GET', path)
            rows = {m['id']: m for m in data['data']}
            self.assertEqual(status, 200)
            self.assertIn(self.svc.model, rows)
            active = rows[model_api.public_name(self.cfg)]
            other = rows[model_api.public_name(self.other)]
            self.assertEqual(active['status']['value'], 'loaded')
            self.assertEqual(active['context_length'], self.svc.engine.max_context)
            self.assertEqual(other['status']['value'], 'unloaded')
            self.assertEqual(other['context_length'], models.describe(self.other, str(self.cfg))['settings']['context'])
            self.assertNotIn('path', other)
        cfg = json.loads(self.other.read_text())
        cfg['args'] = models.set_flag(cfg['args'], '--max-context', '524288')
        self.other.write_text(json.dumps(cfg))
        rows = {m['id']: m for m in self.req('GET', '/v1/models')[1]['data']}
        self.assertEqual(rows[model_api.public_name(self.other)]['context_length'], 524288)

    def test_duplicate_display_names_have_distinct_config_ids(self):
        other = json.loads(self.other.read_text())
        other['model_name'] = self.svc.model
        self.other.write_text(json.dumps(other))
        rows = self.req('GET', '/v1/models')[1]['data']
        ids = [m['id'] for m in rows]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertIn(model_api.public_name(self.cfg), ids)
        self.assertIn(model_api.public_name(self.other), ids)

    def test_canonical_config_id_wins_over_another_configs_short_alias(self):
        first = glm_cfg(self.d, 'maya-example.json')
        second = glm_cfg(self.d, 'maya-maya-example.json')
        os.utime(first, (1, 1))
        self.assertEqual(model_api.find_config(self.d, 'maya-example'), first)
        self.assertEqual(model_api.find_config(self.d, 'maya-maya-example'), second)

    def test_remote_switch_keeps_native_management_auth_rule(self):
        handler = self.httpd.RequestHandlerClass
        original = handler._mapi_gate
        def remote(h, manage=False):
            h.client_address = ('192.0.2.10', 12345)
            return original(h, manage)
        os.environ['MAYA_RESTART_ON_UPDATE'] = '1'
        with mock.patch.object(handler, '_mapi_gate', remote), mock.patch.object(self.svc, 'switch_model') as switch:
            status, _ = self.req('POST', '/v1/chat/completions', self.body('', model_api.public_name(self.other)))
            self.assertEqual(status, 403)
            switch.assert_not_called()
            self.svc.api_key = 'test-key'
            status, _, headers = self.raw('POST', '/v1/chat/completions', self.body('', model_api.public_name(self.other)),
                                          {'Authorization': 'Bearer test-key'})
            self.assertEqual(status, 503)
            self.assertEqual(headers['Retry-After'], '30')
            switch.assert_called_once_with(self.other.name)

    def test_management_off_or_configless_keeps_single_engine_catalog(self):
        for management, config in ((False, str(self.cfg)), (True, None)):
            self.svc.model_management, self.svc.config_path = management, config
            rows = self.req('GET', '/v1/models')[1]['data']
            self.assertEqual([m['id'] for m in rows], [self.svc.model])

    def test_broken_configs_are_not_advertised(self):
        gone = glm_cfg(self.d, 'maya-gone.json')
        cfg = json.loads(gone.read_text())
        cfg['args'] = models.set_flag(cfg['args'], '--glm-pack', str(self.d / 'absent'))
        gone.write_text(json.dumps(cfg))
        ids = [m['id'] for m in self.req('GET', '/v1/models')[1]['data']]
        self.assertNotIn(model_api.public_name(gone), ids)

    def test_api_key_still_protects_catalog_and_switch(self):
        self.svc.api_key = 'test-key'
        self.assertEqual(self.req('GET', '/v1/models')[0], 401)
        with mock.patch.object(self.svc, 'switch_model') as switch:
            self.assertEqual(self.req('POST', '/v1/chat/completions', self.body('', model_api.public_name(self.other)))[0], 401)
        switch.assert_not_called()
        self.assertEqual(self.req('GET', '/v1/models', headers={'Authorization': 'Bearer test-key'})[0], 200)

    def test_installed_target_uses_native_switch_and_retry_for_each_protocol(self):
        os.environ['MAYA_RESTART_ON_UPDATE'] = '1'
        for path in ('/v1/chat/completions', '/v1/responses', '/v1/messages'):
            for stream in (False, True):
                with self.subTest(path=path, stream=stream), mock.patch.object(self.svc, '_restart_into') as restart:
                    body = self.body(path, model_api.public_name(self.other))
                    body['stream'] = stream
                    status, text, headers = self.raw('POST', path, body)
                    self.assertEqual(status, 503, text)
                    self.assertEqual(headers['Retry-After'], '30')
                    self.assertIn('loading', json.loads(text))
                    restart.assert_called_once_with(self.other, 'switch')

    def test_direct_unsupervised_server_explains_it_cannot_switch(self):
        with mock.patch.object(self.svc, 'switch_model') as switch:
            status, body = self.req('POST', '/v1/chat/completions', self.body('', model_api.public_name(self.other)))
        self.assertEqual(status, 409)
        self.assertIn('cannot switch', str(body))
        switch.assert_not_called()

    def test_current_config_and_arbitrary_legacy_alias_generate_without_switch(self):
        for name in (model_api.public_name(self.cfg), self.svc.model, 'legacy-client-alias'):
            with mock.patch.object(self.svc, 'switch_model') as switch:
                status, data = self.req('POST', '/v1/chat/completions', self.body('', name))
            self.assertEqual(status, 200, data)
            self.assertIn('hello', data['choices'][0]['message']['content'])
            switch.assert_not_called()
        body = self.body('', model_api.public_name(self.cfg))
        body['stream'] = True
        status, text, _ = self.raw('POST', '/v1/chat/completions', body)
        self.assertEqual(status, 200)
        self.assertIn('data: [DONE]', text)

    def test_management_off_does_not_enable_implicit_switch(self):
        self.svc.model_management = False
        with mock.patch.object(self.svc, 'switch_model') as switch:
            self.assertEqual(self.req('POST', '/v1/chat/completions', self.body('', model_api.public_name(self.other)))[0], 200)
        switch.assert_not_called()

    def test_invalid_messages_do_not_schedule_switch(self):
        body = self.body('', model_api.public_name(self.other))
        body['messages'] = [123]
        with mock.patch.object(self.svc, 'switch_model') as switch:
            self.assertEqual(self.req('POST', '/v1/chat/completions', body)[0], 400)
        switch.assert_not_called()

    def test_active_config_missing_from_listing_cannot_answer_for_another_model(self):
        os.environ['MAYA_RESTART_ON_UPDATE'] = '1'
        # Custom --config names are valid, although the installed picker only scans maya-*.json.
        custom = self.d / 'custom.json'
        custom.write_text(self.cfg.read_text())
        self.svc.config_path = str(custom)
        for missing_active in (False, True):
            if missing_active:
                self.svc.config_path = str(self.cfg)
                self.cfg.unlink()
            with mock.patch.object(self.svc, '_restart_into') as restart:
                status, data = self.req('POST', '/v1/chat/completions', self.body('', model_api.public_name(self.other)))
            self.assertEqual(status, 503, data)
            self.assertNotIn('choices', data)
            restart.assert_called_once_with(self.other, 'switch')

    def test_pending_different_target_does_not_claim_requested_model_is_loading(self):
        self.svc.model_restart = {'to': 'maya-another.json', 'why': 'switch'}
        with mock.patch.object(self.svc, 'switch_model') as switch:
            status, data = self.req('POST', '/v1/chat/completions', self.body('', model_api.public_name(self.other)))
        self.assertEqual(status, 409)
        self.assertNotIn('loading', data)
        switch.assert_not_called()

    def test_concurrent_different_targets_reserve_only_one_native_restart(self):
        os.environ['MAYA_RESTART_ON_UPDATE'] = '1'
        third = glm_cfg(self.d, 'maya-third.json')
        barrier = threading.Barrier(2)
        original = self.svc._restart_into
        def together(p, why):
            barrier.wait(timeout=5)
            return original(p, why)
        def request(p):
            return self.req('POST', '/v1/chat/completions', self.body('', model_api.public_name(p)))
        with mock.patch.object(self.svc, '_restart_into', side_effect=together), \
             mock.patch.object(self.svc, '_restart_for_models') as restart, ThreadPoolExecutor(2) as pool:
            a, b = pool.map(request, (self.other, third))
        self.assertEqual(sorted([a[0], b[0]]), [409, 503])
        restart.assert_called_once()
        pending = self.svc.model_restart['to']
        note = json.loads((self.d / models.SWITCH_FILE).read_text())
        self.assertEqual(Path(note['config']).name, pending)
        accepted = next(d for status, d in (a, b) if status == 503)
        self.assertEqual(accepted['loading'], model_api.public_name(Path(pending)) + ':latest')
        self.assertTrue(all('choices' not in d for _, d in (a, b)))

    def test_native_busy_transition_error_does_not_generate_with_wrong_model(self):
        os.environ['MAYA_RESTART_ON_UPDATE'] = '1'
        with mock.patch.object(self.svc, 'switch_model', side_effect=ValueError('Maya is already starting again')):
            status, data = self.req('POST', '/v1/chat/completions', self.body('', model_api.public_name(self.other)))
        self.assertEqual(status, 409)
        self.assertNotIn('choices', data)


if __name__ == '__main__':
    unittest.main()
