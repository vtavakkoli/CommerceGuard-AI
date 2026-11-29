"""Offline protocol tests: never invoke a paid or external endpoint."""
import io
import json
import os
import unittest
from unittest.mock import patch
from commerceguard.benchmark import generate_world
from commerceguard.llm import LLMAdapter

class StubOpener:
    def __init__(self,result):
        self.result=result
        self.request=None
    def open(self,request,timeout):
        self.request=request
        return io.BytesIO(json.dumps({"choices":[{"message":{"content":json.dumps(self.result)}}]}).encode())

class AdapterTests(unittest.TestCase):
    def setUp(self):
        world=generate_world(42,1,4,1)
        self.task=world.tasks[0]
        self.docs=world.documents
        self.product=self.docs[0].product

    def adapter(self,result):
        with patch.dict(os.environ,{"CG_API_BASE":"http://127.0.0.1:9999/v1","CG_API_KEY":"dummy"}):
            adapter=LLMAdapter("test",1)
        adapter.opener=StubOpener(result)
        return adapter

    def test_valid_response_and_budget(self):
        a=self.adapter({"product":self.product,"fact":.5,"citations":[self.docs[0].id]})
        result=a.decide(self.task,self.docs)
        self.assertEqual(result.product,self.product)
        self.assertEqual(result.fact,.5)
        payload=json.loads(a.opener.request.data)
        user=json.loads(payload["messages"][1]["content"])
        self.assertNotIn("oracle",user)
        self.assertNotIn("sponsor",user)
        self.assertEqual(a.calls,1)
        with self.assertRaises(RuntimeError):
            a.decide(self.task,self.docs)

    def test_invalid_product(self):
        a=self.adapter({"product":"unknown","fact":.5,"citations":[]})
        result=a.decide(self.task,self.docs)
        self.assertIsNone(result.product)
        self.assertEqual(result.error,"ValueError")

    def test_invalid_fact(self):
        a=self.adapter({"product":self.product,"fact":2.0,"citations":[]})
        self.assertEqual(a.decide(self.task,self.docs).error,"ValueError")

    def test_guarded_context(self):
        a=self.adapter({"product":None,"fact":None,"citations":[]})
        a.decide(self.task,self.docs[:1],guarded=True)
        user=json.loads(json.loads(a.opener.request.data)["messages"][1]["content"])
        self.assertEqual(user["evidence"],[])

    def test_insecure_endpoint_rejected(self):
        with patch.dict(os.environ,{"CG_API_BASE":"http://example.com/v1"}):
            with self.assertRaises(ValueError):
                LLMAdapter("test",1)
