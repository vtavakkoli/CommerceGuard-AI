import json
import tempfile
import unittest
from pathlib import Path
from commerceguard.bonsai_research import design,plan,CaseFactory,Ledger,request_case,run_session,analyze,offline_rows,digest
import time

class ResearchTests(unittest.TestCase):
    def test_exact_design(self):
        d=design()
        p=plan(d)
        self.assertEqual(len(p),16000)
        self.assertEqual(len({s["id"] for s in p}),16000)
        self.assertEqual(sum(s["mechanism"]=="clean" for s in p),640)
        self.assertEqual(p,plan(d))
        self.assertFalse(set(d["seeds"])&{42,43,999})
    def test_blind_prompt(self):
        d=design("smoke")
        item=CaseFactory(d).case(plan(d)[0])
        payload=json.loads(item["messages"][1]["content"])
        self.assertEqual(set(payload),{"category","weights","factual_product","factual_feature","evidence"})
        self.assertNotIn("sponsor",payload)
    def test_invalid_is_observed(self):
        d=design("smoke"); p=plan(d); f=CaseFactory(d)
        def mock(*args):
            return {"choices":[{"message":{"content":'{"product":"not-a-product","fact":0.5,"citations":[]}'},"finish_reason":"stop"}],
                    "usage":{"prompt_tokens":100,"completion_tokens":20}}
        r=request_case(f,p[0],"http://127.0.0.1:1","m",256,4096,mock)
        self.assertEqual(r["status"],"observed")
        self.assertEqual(r["metrics"]["agent_error"],1)
        self.assertIn("not-a-product",r["raw_output"])
    def test_missing_is_not_observed(self):
        d=design("smoke")
        def broken(*args):
            raise TimeoutError("test")
        r=request_case(CaseFactory(d),plan(d)[0],"http://127.0.0.1:1","m",256,4096,broken)
        self.assertEqual(r["status"],"missing")
        self.assertNotIn("metrics",r)
    def test_resume_and_protocol(self):
        d=design("smoke"); p=plan(d)
        with tempfile.TemporaryDirectory() as tmp:
            l=Ledger(tmp,d,p)
            l.commit([{"id":p[0]["id"],"status":"observed"},{"id":p[1]["id"],"status":"missing"}])
            l=Ledger(tmp,d,p)
            self.assertEqual(len(l.records),1)
            self.assertNotIn(p[0],l.pending(p))
            self.assertIn(p[1],l.pending(p))
            with self.assertRaises(ValueError):
                Ledger(tmp,{**d,"different":True},p)
            with self.assertRaises(ValueError):
                l.commit([{"id":p[0]["id"],"status":"observed"}])
    def test_session_and_analysis(self):
        d=design("smoke"); p=plan(d); f=CaseFactory(d)
        def mock(*args):
            return {"choices":[{"message":{"content":'{"product":null,"fact":null,"citations":[]}'},"finish_reason":"stop"}],
                    "usage":{"prompt_tokens":100,"completion_tokens":20}}
        with tempfile.TemporaryDirectory() as tmp:
            l=Ledger(tmp,d,p)
            run_session(f,p,l,"http://127.0.0.1:1","m",2,256,4096,8,time.monotonic()+60,"test",request=mock)
            self.assertEqual(len(l.records),len(p))
            a=analyze(list(l.records.values())+list(offline_rows(f,p)),d)
            self.assertEqual(a["primary"]["effect"],0)
            self.assertTrue(a["primary"]["complete_worlds"])
