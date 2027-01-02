# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/grammar.md
import http.client
import json
from pathlib import Path
import subprocess
import sys
import threading
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from maya_app.serve import EngineProcess, SimpleTokenizer, create_server
from maya_app.serve.grammar import extract_grammar, preflight_grammar, replay_count

SOURCE = 'root ::= "ok"'
MOCK_ENGINE = r"""
import sys
print('INFO engine_kind=ds4 grammar=1 grammar_replay=1', flush=True)
print('READY 4096 stop pause', flush=True)
for raw in sys.stdin:
    fields = raw.split()
    if not fields: continue
    if fields[0] == 'QUIT': break
    if fields[0] != 'GEN': continue
    keys = dict(f.split('=',1) for f in fields[2:-1] if '=' in f)
    if 'grammar_hex' in keys:
        assert bytes.fromhex(keys['grammar_hex']).decode() == 'root ::= "ok"'
        assert keys.get('grammar_replay') == '0'
        tid = 10
    else: tid = 11
    print('T', tid, flush=True)
    print('DONE 1 4 1 1 stop 0 0 0 0 0', flush=True)
"""

class NativeGrammar(unittest.TestCase):
    def test_explicit_aliases_only(self):
        for field in ('grammar','guided_grammar'):
            self.assertEqual(extract_grammar({field:SOURCE}), SOURCE)
        self.assertEqual(extract_grammar({'structured_outputs':{'grammar':SOURCE}}),SOURCE)
        for body in ({'grammar':None,'response_format':{'type':'json_object'}}, {'guided_json':{}}, {'structured_outputs':{'json':{}}}):
            self.assertIsNone(extract_grammar(body))
        for body in ({'grammar':''},{'grammar':1},{'grammar':SOURCE,'guided_grammar':'different'},{'grammar':'\0'},{'grammar':'x'*65537},{'grammar':'\ud800'}):
            with self.assertRaises(ValueError): extract_grammar(body)

    def test_replay_final_suffix(self):
        self.assertEqual(replay_count([1],[1,8,9],initial_thinking=False,think_end=4),2)
        self.assertEqual(replay_count([1],[1,8,4,9,10],initial_thinking=True,think_end=4),2)
        self.assertEqual(replay_count([1],[1,8,9],initial_thinking=True,think_end=4),0)
        self.assertEqual(replay_count([1],[1,8,4],initial_thinking=True,think_end=4),0)

    def test_preflight_capability_syntax_and_timeout(self):
        engine = EngineProcess(['maya-core'])
        with self.assertRaises(ValueError): engine.validate_grammar(SOURCE)
        engine.info['grammar'] = 1
        with patch('maya_app.serve.engine_process.subprocess.run',return_value=subprocess.CompletedProcess([],0,'grammar valid\n','')) as run:
            engine.validate_grammar(SOURCE)
            self.assertEqual(run.call_args.args[0],['maya-core','--grammar-check'])
            self.assertEqual(run.call_args.kwargs['input'],SOURCE)
        with patch('maya_app.serve.engine_process.subprocess.run',return_value=subprocess.CompletedProcess([],1,'','grammar: invalid')):
            with self.assertRaisesRegex(ValueError,'invalid'): engine.validate_grammar(SOURCE)
        with patch('maya_app.serve.engine_process.subprocess.run',side_effect=subprocess.TimeoutExpired([],10)):
            with self.assertRaisesRegex(ValueError,'failed'): engine.validate_grammar(SOURCE)
        with self.assertRaises(ValueError): preflight_grammar({'grammar':SOURCE},engine,thinking=False,tools=[{}])
        with self.assertRaises(ValueError): preflight_grammar({'grammar':SOURCE},engine,thinking=True,tools=None)

    def test_live_both_apis_headers_and_disabled_tools(self):
        engine = EngineProcess([sys.executable,'-u','-c',MOCK_ENGINE])
        engine.start()
        engine.validate_grammar = Mock(return_value=None)
        engine.generate = Mock(wraps=engine.generate)
        server = create_server(engine,host='127.0.0.1',port=0,model_id='ds4-test',tokenizer=SimpleTokenizer(vocab={10:'ok',11:'plain'}),enable_loop_guard=False,enable_web_ui=False)
        worker = threading.Thread(target=server.serve_forever,daemon=True); worker.start()
        try:
            def post(route,body):
                conn = http.client.HTTPConnection(*server.server_address,timeout=5)
                conn.request('POST',route,json.dumps(body),{'Content-Type':'application/json'})
                response = conn.getresponse(); status=response.status; raw=response.read(); conn.close(); return status,raw
            base={'model':'ds4-test','messages':[{'role':'user','content':'Return the status object for this sensor.'}],'max_tokens':8}
            for route in ('/v1/chat/completions','/v1/messages'):
                for stream in (False,True):
                    status,raw=post(route,dict(base,stream=stream,grammar=SOURCE))
                    self.assertEqual(status,200,raw)
                    self.assertIn(b'ok',raw)
                    status,raw=post(route,dict(base,stream=stream,grammar=''))
                    self.assertEqual(status,400,raw)
            status,raw=post('/v1/chat/completions',dict(base,grammar=SOURCE,tools=[{'type':'function','function':{'name':'sensor','parameters':{'type':'object'}}}],tool_choice='none'))
            self.assertEqual(status,200,raw)
            for ablate in (False, True):
                for grammar in (None, SOURCE):
                    status,raw=post('/v1/chat/completions',dict(base,ablate=ablate,grammar=grammar))
                    self.assertEqual(status,200,raw)
                    params=engine.generate.call_args.args[0].extra_params
                    self.assertEqual(params['ablate'],int(ablate))
                    self.assertEqual('grammar_hex' in params,grammar is not None)
                    if grammar is not None:
                        self.assertEqual(params['grammar_hex'],SOURCE.encode().hex())
            count=engine.generate.call_count
            status,_=post('/v1/chat/completions',dict(base,grammar=SOURCE,tools=[{'type':'function','function':{'name':'sensor','parameters':{}}}]))
            self.assertEqual(status,400); self.assertEqual(engine.generate.call_count,count)
            engine.validate_grammar.side_effect=ValueError('grammar: invalid')
            status,_=post('/v1/chat/completions',dict(base,grammar=SOURCE,stream=True))
            self.assertEqual(status,400); self.assertEqual(engine.generate.call_count,count)
            engine.validate_grammar.side_effect=None
            status,raw=post('/v1/chat/completions',dict(base,grammar=None,response_format={'type':'json_object'}))
            self.assertEqual(status,200,raw); self.assertIn(b'plain',raw)
            status,_=post('/v1/responses',{'input':'hello','grammar':SOURCE})
            self.assertEqual(status,400)
        finally:
            server.shutdown(); server.server_close(); engine.close(); worker.join(timeout=5)

if __name__ == '__main__': unittest.main()
