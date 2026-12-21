"""CPU-only Nano budget regression tests, no model or service required.
Run python -m unittest serve.test_nemochonk_budget from the project root.
Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya
"""
import contextlib
import io
import os
import threading
import unittest
from unittest.mock import patch

from serve.server import Service as NanoService, StrataEngine

OPEN, END, SKIP, WRONG = 80,81,90,93
PROMPT=[OPEN,3,4,END,14]
TOKENS=[OPEN,1,2,END,3,4]
class MockEngine:
    def __init__(self,outputs,advertises):
        self.info={"nc_native_budget":1} if advertises else {}
        self.outputs=outputs
        self.calls=[]
        self.finished=0
    def generate(self,ids,n,smp,cancel,embeddings=None):
        idx=len(self.calls)
        self.calls.append((list(ids),n,StrataEngine.sampling_keys(smp)))
        try:
            yield from self.outputs[idx]
        finally:
            self.finished+=1

class Service:
    _sliced=NanoService._sliced
    _resumed_sampling=staticmethod(NanoService._resumed_sampling)
    stopping=False
    stop_ids={SKIP}
    def _guard_piece(self):
        return lambda t:"." if t==2 else "a"
    def _note_written(self,*args):
        pass

class Guard:
    def __init__(self):
        self.hold=1
        self.events=[]
        self.closed=[]
    def sampling(self,smp,n,left):
        return smp,left
    def push(self,t,n):
        return None
    def thinking_closed(self,seq):
        self.closed.append(list(seq))

class BudgetTest(unittest.TestCase):
    def run_case(self,outputs,expected=TOKENS,*,guarded=False,feature=True,enabled=True,
                 want_native=True,limit=8,soft=None,extra=None,emb=None):
        svc=Service()
        svc.engine=MockEngine(outputs,feature)
        smp={"temperature":0,"_think_nc":dict(open=OPEN,end=END,hard=2,soft=soft)}
        smp.update(extra or {})
        guard=Guard() if guarded else None
        with patch.dict(os.environ,MAYA_GLM_NC_NATIVE_BUDGET="1" if enabled else "0",MAYA_GLM_NC_PAR_STATS="1"), \
                contextlib.redirect_stdout(io.StringIO()) as buf:
            result=list(svc._sliced(PROMPT,limit,smp,threading.Event(),emb,[True,True],{},guard))
        self.assertEqual(result,expected)
        self.assertEqual(len(svc.engine.calls),len(outputs))
        self.assertEqual(svc.engine.finished,len(outputs))
        keys=svc.engine.calls[0][2]
        self.assertEqual(" nc_open=80 nc_end=81 nc_hard=2 think_stop=90" in keys,want_native)
        self.assertNotIn("_nc_budget_fields",smp)
        if len(outputs)==2:
            self.assertEqual(svc.engine.calls[1][:2],(PROMPT+TOKENS[:4],limit-4))
            self.assertNotIn(" nc_open=",svc.engine.calls[1][2])
        return buf.getvalue(),guard

    def test_service_cap(self):
        with patch.dict(os.environ,MAYA_GLM_THINK_RESERVE="1024"):
            self.assertEqual(NanoService.lowered_think_budget(32768,128,1,reserve_answer=True),(63,None))

    def test_inline(self):
        for guarded in (True,False):
            log,g=self.run_case([TOKENS],guarded=guarded)
            self.assertIn("inline=1",log)
            if guarded:self.assertEqual(g.closed,[TOKENS[:4]])

    def test_direct_answer_early_end_and_late_open(self):
        for tokens in ([1,2,3,4,5],[OPEN,1,END,3,4],[6,7]+TOKENS):
            log,_=self.run_case([tokens],tokens)
            self.assertEqual("inline=1" in log,tokens[0]==6)

    def test_heartbeat_and_excluded_stop(self):
        a=[OPEN,SKIP,1,2,None,END,4]
        log,_=self.run_case([a],a)
        self.assertIn("inline=1",log)

    def test_no_room(self):
        t=[OPEN,1,2,5]
        log,_=self.run_case([t],t,limit=4)
        self.assertNotIn("inline=1",log)

    def test_fallback_mismatch_and_eof(self):
        for guarded in (True,False):
            for extra in ([WRONG,6],[]):
                log,g=self.run_case([TOKENS[:3]+extra,TOKENS[4:]],guarded=guarded)
                self.assertIn("fallback=1",log)
                if guarded:self.assertEqual(g.closed,[TOKENS[:4]])

    def test_no_opt_in(self):
        for cfg in (dict(enabled=False),dict(feature=False),dict(soft=2),dict(emb="picture"),
                    dict(extra={"temperature":0.5}),dict(extra={"logprobs":True}),
                    dict(extra={"presence_penalty":1}),dict(extra={"_starts":[[5]]}),
                    dict(extra={"logit_bias":{"1":1}})):
            with self.subTest(cfg=cfg):
                log,_=self.run_case([TOKENS[:3]+[WRONG],TOKENS[4:]],want_native=False,**cfg)
                self.assertNotIn("MAYA_GLM_NC_NATIVE_BUDGET",log)

if __name__=="__main__":
    unittest.main()
