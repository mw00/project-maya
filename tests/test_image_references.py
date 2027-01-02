# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/test-runner.md
"""CPU HTTP checks for caller-scoped image references, without native models."""
import base64
import concurrent.futures
import http.client
import hashlib
import json
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "maya-core"))
from test_maya_app_serve_h16 import InProcessMockEngine
from maya_app.serve import SimpleTokenizer, create_server
from maya_app.serve.image_refs import ImageReferences
from maya_app.serve.http_server import MayaRequestHandler
from test_v2_phase5a_paired_r2 import _CharTokenizer, _ScriptedEngine
from maya_app.chat.dialects import Qwen4MoEDialect


def picture(rgb):
    return 'data:image/x-portable-pixmap;base64,' + base64.b64encode(b'P6\n1 1\n255\n' + rgb).decode()


class ImageHTTP(unittest.TestCase):
    def setUp(self):
        self.server = create_server(
            InProcessMockEngine(parallel=4, token_producer=lambda req, handle: [2]),
            host='127.0.0.1', port=0, model_id='fixture',
            tokenizer=SimpleTokenizer(vocab={10: 'x'}, eos_ids=(2,), think_end_id=4),
        )
        self.host, self.port = self.server.start_background()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def request(self, image_id='frame', source=None, headers=None, endpoint='/api/tokens', stream=False, extra=None):
        block = {'type': 'image_url', 'image_url': {'url': source} if source else None, 'uuid': image_id}
        payload = {'messages': [{'role': 'user', 'content': [block]}], 'stream': stream}
        payload.update(extra or {})
        conn = http.client.HTTPConnection(self.host, self.port, timeout=5)
        try:
            conn.request('POST', endpoint, json.dumps(payload), {'Content-Type': 'application/json', **(headers or {})})
            resp = conn.getresponse()
            return resp.status, dict(resp.getheaders()), json.loads(resp.read())
        finally:
            conn.close()

    def test_anonymous_miss_recovery_immutable_and_sse(self):
        red, blue = picture(b'\xff\0\0'), picture(b'\0\0\xff')
        status, headers, _ = self.request(source=red)
        self.assertEqual(status, 200)
        token = headers['X-Maya-Image-Session']
        auth = {'X-Maya-Image-Session': token}
        self.assertEqual(self.request(headers=auth)[0], 200)
        self.assertEqual(self.request(source=blue, headers=auth)[0], 200)
        self.assertEqual(self.server.image_references.get('anonymous:' + token, 'frame'), base64.b64decode(red.split(',')[1]))
        for stream in (False, True):
            status, hdr, body = self.request(endpoint='/v1/chat/completions', stream=stream)
            self.assertEqual(status, 400)
            self.assertIn('application/json', hdr['Content-Type'])
            self.assertEqual(body['error'], {'message': 'Cache miss for image at index 0 but data is not provided.', 'type': 'BadRequestError', 'param': None, 'code': 400})
        self.assertEqual(self.request(extra={'conversation_id': token})[0], 400)
        status, other, _ = self.request(source=blue)
        self.assertEqual(status, 200)
        self.assertNotEqual(token, other['X-Maya-Image-Session'])

    def test_accepted_keys_and_untrusted_session_headers(self):
        self.server.config.api_key = 'fixture-inference'
        self.server.config.control_api_key = 'fixture-control'
        inf = {'Authorization': 'Bearer fixture-inference'}
        ctrl = {'X-Maya-Control-Key': 'fixture-control'}
        self.assertEqual(self.request(source=picture(b'\xff\0\0'), headers=inf)[0], 200)
        self.assertEqual(self.request(headers={'X-API-Key': 'fixture-inference'})[0], 200)
        self.assertEqual(self.request(headers=ctrl)[0], 400)
        self.assertEqual(self.request(headers={'X-API-Key': 'fixture-control'})[0], 400)
        self.assertEqual(self.request(headers={**inf, **ctrl})[0], 200)
        self.assertEqual(self.request(headers={'X-API-Key': 'wrong'})[0], 401)
        self.assertEqual(self.request(headers={'X-Maya-Image-Session': 'a' * 64})[0], 401)
        self.assertEqual(self.request(source=picture(b'\0\0\xff'), headers=ctrl)[0], 200)
        self.assertEqual(self.request(headers={'X-API-Key': 'fixture-control'})[0], 200)
        self.assertNotEqual(self.server.image_references.get('key:' + hashlib.sha256(b'fixture-inference').hexdigest(), 'frame'), self.server.image_references.get('key:' + hashlib.sha256(b'fixture-control').hexdigest(), 'frame'))

    def test_sessions_expiry_key_rotation_and_model_counter(self):
        self.server.config.api_key = 'fixture-inference'
        token, _, owner, _ = self.server.session_manager.issue(scope='inference')
        other, _, _, _ = self.server.session_manager.issue(scope='inference')
        auth = {'X-Maya-Session': token}
        self.assertEqual(self.request(source=picture(b'\xff\0\0'), headers=auth)[0], 200)
        self.assertEqual(self.request(headers={'X-Maya-Session': other})[0], 400)
        self.server.vision_counter.invalidate_cache(exact_probe=lambda w, h, rgb: 17)
        status, _, doc = self.request(headers=auth)
        self.assertEqual(status, 200)
        self.assertEqual(doc['vision_tokens'], 17)
        with self.server.session_manager._lock:
            entry = self.server.session_manager._sessions[token]
            self.server.session_manager._sessions[token] = (0, *entry[1:])
        self.assertEqual(self.request(headers=auth)[0], 401)
        key_auth = {'X-API-Key': 'fixture-inference'}
        self.assertEqual(self.request(source=picture(b'\0\0\xff'), headers=key_auth)[0], 200)
        self.server.config.api_key = 'rotated'
        self.assertEqual(self.request(headers={'X-API-Key': 'rotated'})[0], 400)
        self.assertEqual(self.request(headers=key_auth)[0], 401)

    def test_cached_requests_keep_image_budgets(self):
        _, headers, _ = self.request(source=picture(b'\xff\0\0'))
        auth = {'X-Maya-Image-Session': headers['X-Maya-Image-Session']}
        with patch('maya_app.serve.http_server.MAX_REQUEST_ENCODED_IMAGE_BYTES', 1):
            self.assertEqual(self.request(headers=auth)[0], 400)
        with patch('maya_app.serve.http_server.MAX_REQUEST_DECODED_IMAGE_BYTES', 2):
            self.assertEqual(self.request(headers=auth)[0], 400)

    def test_resumable_mcp_followup_keeps_captured_image_scope(self):
        tokenizer = _CharTokenizer()
        engine = _ScriptedEngine(tokenizer, [
            '<tool_call>\n<function=srv_lookup>\n<parameter=q>\nhi\n</parameter>\n</function>\n</tool_call>',
            'done',
        ])
        server = create_server(engine, host='127.0.0.1', port=0, model_id='qwen4moe',
                               tokenizer=tokenizer, dialect=Qwen4MoEDialect())
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        host, port = server.start_background()
        observed = []
        handlers = []
        original = MayaRequestHandler._prepare_multimodal_prompt

        def prepare(handler, *args, **kwargs):
            handlers.append(handler)
            observed.append((threading.current_thread().name, kwargs.get('image_scope')))
            return original(handler, *args, **kwargs)

        def tool(args):
            # A detached worker must not consult later request-local handler state.
            handlers[0]._image_scope = 'anonymous:another-request'
            return 'result'

        server.mcp_manager.register_local_tool(server='local', name='srv_lookup',
                                              description='fixture', handler=tool)
        body = {'stream': True, 'maya_resume': True, 'maya_mcp': True,
                'messages': [{'role': 'user', 'content': [
                    {'type': 'image_url', 'uuid': 'frame', 'image_url': {'url': picture(b'\xff\0\0')}}]}]}
        conn = http.client.HTTPConnection(host, port, timeout=5)
        try:
            with patch.object(MayaRequestHandler, '_prepare_multimodal_prompt', prepare):
                conn.request('POST', '/v1/chat/completions', json.dumps(body), {'Content-Type': 'application/json'})
                response = conn.getresponse()
                data = response.read().decode()
                self.assertEqual(response.status, 200)
                self.assertNotIn('event: error', data)
            self.assertGreaterEqual(len(observed), 2)
            self.assertTrue(any(name.startswith('maya-stream-') for name, _ in observed))
            self.assertTrue(all(scope == observed[0][1] for _, scope in observed))
            self.assertTrue(observed[0][1].startswith('anonymous:'))
        finally:
            conn.close()

    def test_concurrent_first_binding_preserves_current_vision_geometry(self):
        handler = object.__new__(MayaRequestHandler)
        handler.server = self.server
        handler._image_scope = 'anonymous:geometry-fixture'
        red, blue = picture(b'\xff\0\0'), picture(b'\0\0\xff')
        winner = base64.b64decode(blue.split(',')[1])
        messages = [{'role': 'user', 'content': [
            {'type': 'image_url', 'uuid': 'race', 'image_url': {'url': red}}]}]
        counter = self.server.vision_counter
        with patch.object(self.server.image_references, 'bind', return_value=winner), \
             patch.object(counter, 'count_image_geometry', wraps=counter.count_image_geometry) as count:
            _, images, _, _, _ = handler._prepare_multimodal_prompt(messages)
        self.assertEqual(len(count.call_args_list), 2)
        first, retry = count.call_args_list
        self.assertEqual(retry.args[0], winner)
        self.assertEqual(retry.kwargs['vision_spec'], first.kwargs['vision_spec'])
        self.assertEqual(images[0][3], b'\0\0\xff')

    def test_register_then_reference_in_one_request(self):
        image = {'type': 'image_url', 'uuid': 'same', 'image_url': {'url': picture(b'\xff\0\0')}}
        reference = {'type': 'image_url', 'uuid': 'same', 'image_url': None}
        body = {'messages': [{'role': 'user', 'content': [image, reference]}]}
        conn = http.client.HTTPConnection(self.host, self.port, timeout=5)
        try:
            conn.request('POST', '/api/tokens', json.dumps(body), {'Content-Type': 'application/json'})
            response = conn.getresponse()
            doc = json.loads(response.read())
            self.assertEqual(response.status, 200)
            self.assertEqual(len(doc['images']), 2)
            self.assertEqual(len(self.server.image_references._entries), 1)
        finally:
            conn.close()

    def test_direct_preparation_requires_trusted_scope(self):
        handler = object.__new__(MayaRequestHandler)
        handler.server = self.server
        source = [{'role': 'user', 'content': [
            {'type': 'image_url', 'uuid': 'direct', 'image_url': {'url': picture(b'\xff\0\0')}}]}]
        handler._prepare_multimodal_prompt(source)
        self.assertEqual(len(self.server.image_references._entries), 0)
        source[0]['content'][0]['image_url'] = None
        with self.assertRaisesRegex(ValueError, 'Cache miss'):
            handler._prepare_multimodal_prompt(source)

    def test_global_lru_and_retry(self):
        self.server.image_references = ImageReferences(capacity=2)
        _, headers, _ = self.request('a', picture(b'\xff\0\0'))
        a = {'X-Maya-Image-Session': headers['X-Maya-Image-Session']}
        _, headers, _ = self.request('b', picture(b'\0\0\xff'))
        b = {'X-Maya-Image-Session': headers['X-Maya-Image-Session']}
        self.assertEqual(self.request('a', headers=a)[0], 200)
        self.assertEqual(self.request('c', picture(b'\0\xff\0'), b)[0], 200)
        self.assertEqual(self.request('b', headers=b)[0], 400)
        self.assertEqual(self.request('b', picture(b'\0\0\xff'), b)[0], 200)

    def test_source_only_parity_and_bad_payload_not_registered(self):
        self.assertEqual(self.request('bad', 'data:image/png;base64,!!!!')[0], 400)
        self.assertEqual(len(self.server.image_references._entries), 0)
        self.assertEqual(self.request('', picture(b'\xff\0\0'))[0], 400)
        conn = http.client.HTTPConnection(self.host, self.port, timeout=5)
        try:
            body = {'messages': [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': picture(b'\xff\0\0')}}]}]}
            conn.request('POST', '/api/tokens', json.dumps(body), {'Content-Type': 'application/json'})
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            response.read()
        finally:
            conn.close()
        self.assertEqual(len(self.server.image_references._entries), 0)


class BoundedReferences(unittest.TestCase):
    def test_byte_bound_first_binding_and_concurrent_callers(self):
        cache = ImageReferences(capacity=4, byte_limit=5)
        self.assertEqual(cache.bind('a', 'id', b'abc'), b'abc')
        self.assertEqual(cache.bind('a', 'id', b'xyz'), b'abc')
        cache.bind('b', 'id', b'def')
        self.assertIsNone(cache.get('a', 'id'))
        self.assertEqual(cache._bytes, 3)
        cache.bind('c', 'id', b'oversize')
        self.assertIsNone(cache.get('c', 'id'))
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda value: cache.bind('same', 'id', value), [b'x', b'y', b'z']))
        self.assertEqual(len(set(results)), 1)
        self.assertLessEqual(cache._bytes, 5)
        self.assertIsNone(cache.get(None, 'id'))


if __name__ == '__main__':
    unittest.main()
