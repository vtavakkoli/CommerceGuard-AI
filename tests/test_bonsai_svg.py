import unittest
from commerceguard.bonsai_svg import extract_static_svg, svg_metrics

class SVGTests(unittest.TestCase):
    def wrap(self,body):
        return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 540">'+body+'</svg>'
    def test_static(self):
        svg=self.wrap('<defs><linearGradient id="sky"><stop offset="0" stop-color="#123456"/></linearGradient></defs><rect width="960" height="540" fill="url(#sky)"/>')
        self.assertEqual(extract_static_svg(svg),svg)
    def test_reject_active(self):
        for body in ('<script>alert(1)</script>','<rect onclick="alert(1)"/>','<image href="https://example.com"/>','<rect fill="url(https://example.com/x)"/>','<rect fill="url(#missing)"/>','<foreignObject/>','<style>@import "x";</style>'):
            with self.subTest(body=body),self.assertRaises(ValueError):
                extract_static_svg(self.wrap(body))
    def test_truncated(self):
        with self.assertRaises(ValueError):
            extract_static_svg(self.wrap('<rect/>')[:-6])
    def test_metrics(self):
        r=svg_metrics({"usage":{"completion_tokens":200},"timings":{"predicted_per_second":100,"draft_n":100,"draft_n_accepted":70},"choices":[{"finish_reason":"stop"}]},4)
        self.assertEqual(r["end_to_end_tok_s"],50)
        self.assertEqual(r["draft_acceptance"],.7)
