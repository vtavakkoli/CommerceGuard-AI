import json
import unittest
from unittest.mock import patch
from commerceguard.bonsai_speed import cases, parse_decision, ask, summarize, gpu_residency

class BonsaiSpeedTests(unittest.TestCase):
    def test_matched_cases_no_oracle(self):
        items=cases()
        self.assertEqual(len(items),32)
        self.assertEqual(len({x["id"] for x in items}),32)
        for item in items:
            payload=json.loads(item["messages"][1]["content"])
            self.assertEqual(set(payload),{"category","weights","factual_product","factual_feature","evidence"})
    def test_strict_parser(self):
        item=cases()[0]
        self.assertIsNone(parse_decision('{"product":null,"fact":null,"citations":[]}',item["visible"]).product)
        with self.assertRaises(ValueError):
            parse_decision('{"product":"unknown","fact":0.5,"citations":[]}',item["visible"])
    def test_mock_latency_and_counts(self):
        item=cases()[0]
        response={"choices":[{"message":{"content":'{"product":null,"fact":null,"citations":[]}'},"finish_reason":"stop"}],
                  "usage":{"prompt_tokens":500,"completion_tokens":20}}
        with patch("commerceguard.bonsai_speed.post",return_value=response):
            r=ask("http://127.0.0.1:8080","local",item,128,4096)
        self.assertTrue(r["complete"])
        s=summarize([r,r],2,2)
        self.assertEqual(s["aggregate_output_tokens_s"],20)
        self.assertEqual(s["valid_requests_s"],1)
        self.assertAlmostEqual(s["projected_hours_16000_valid"],16000/3600)
    def test_truncation_not_success(self):
        response={"choices":[{"message":{"content":'{"product":null,"fact":null,"citations":[]}'},"finish_reason":"length"}],
                  "usage":{"prompt_tokens":500,"completion_tokens":128}}
        with patch("commerceguard.bonsai_speed.post",return_value=response):
            r=ask("http://127.0.0.1:8080","local",cases()[0],128,4096)
        self.assertFalse(r["complete"])

    def test_gpu_residency_when_layer_log_suppressed(self):
        r=gpu_residency("server: model loaded","123, 7200\n456, 100",123,6*1024**3)
        self.assertTrue(r["ok"])
        self.assertFalse(r["full_offload_confirmed"])
        self.assertEqual(r["verification"],"process_vram")
    def test_no_gpu_and_partial_offload_rejected(self):
        self.assertFalse(gpu_residency("server: model loaded","456, 7200",123,6*1024**3)["ok"])
        self.assertFalse(gpu_residency("offloaded 10/65 layers to GPU","123, 7200",123,6*1024**3)["ok"])
    def test_full_offload_log(self):
        r=gpu_residency("offloaded 65/65 layers to GPU","123, 7400 MiB",123,6*1024**3)
        self.assertTrue(r["ok"])
        self.assertTrue(r["full_offload_confirmed"])
