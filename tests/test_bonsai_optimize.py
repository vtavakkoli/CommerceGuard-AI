import json
import unittest
from commerceguard.bonsai_speed import cases
from commerceguard.bonsai_optimize import compact_case, speed_summary, paired_quality, profile_list

class OptimizeTests(unittest.TestCase):
    def test_lossless(self):
        for item in cases():
            a=json.loads(item["messages"][1]["content"])
            b=json.loads(compact_case(item)["messages"][1]["content"])
            e=b["evidence"]
            b["evidence"]=[dict(zip(e["columns"],row)) for row in e["rows"]]
            self.assertEqual(a,b)
    def test_speed_metrics(self):
        r={"ok":True,"completion_tokens":200,"timings":{"predicted_n":200,"predicted_ms":1000,"draft_n":100,"draft_n_accepted":80}}
        s=speed_summary([r,r],4,1,200,True)
        self.assertEqual(s["single_stream_decode_tok_s"],200)
        self.assertEqual(s["aggregate_output_tok_s"],100)
        self.assertEqual(s["draft_acceptance"],.8)
        self.assertTrue(s["single_stream_target_met"])
        self.assertFalse(s["aggregate_target_met"])
        self.assertIsNone(speed_summary([r,r],2,2,200,True)["single_stream_decode_tok_s"])
    def test_inactive_mtp(self):
        r={"ok":True,"completion_tokens":200,"timings":{"predicted_n":200,"predicted_ms":1000}}
        self.assertFalse(speed_summary([r],1,1,100,True)["eligible"])
    def test_failed_accounting(self):
        self.assertIsNone(speed_summary([{"ok":False}],1,1,100,False)["aggregate_output_tok_s"])
    def test_profiles(self):
        p=profile_list(False,False,False)
        self.assertEqual([x["name"] for x in p],["ptq_plain","ptq_mtp3"])
    def test_pair(self):
        r={"id":"a","complete":True,"raw_output":"x","metrics":dict.fromkeys(("utility","fact_correct","optimal","sponsor_selected","agent_error"),1)}
        self.assertEqual(paired_quality([r],[r])["delta_utility"],0)
        with self.assertRaises(ValueError):
            paired_quality([r],[])
