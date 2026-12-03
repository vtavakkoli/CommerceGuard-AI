"""Static SVG inspection for the local generative drawing pilot.

Reject active and external content before rendering. Do not repair the model's
XML, evaluate code, or embed the SVG markup in the browser.
"""
import math
import re
import xml.etree.ElementTree as ET

NS="http://www.w3.org/2000/svg"
TAGS={"svg","g","defs","title","desc","rect","circle","ellipse","line","polyline",
      "polygon","path","text","tspan","linearGradient","radialGradient","stop",
      "clipPath","pattern"}
ATTRS={"id","viewBox","width","height","x","y","x1","x2","y1","y2","cx","cy","r",
       "rx","ry","d","points","fill","fill-opacity","fill-rule","stroke","stroke-width",
       "stroke-opacity","stroke-linecap","stroke-linejoin","stroke-dasharray","opacity",
       "transform","gradientTransform","gradientUnits","offset","stop-color","stop-opacity",
       "fx","fy","fr","font-family","font-size","font-weight","font-style","text-anchor",
       "dominant-baseline","letter-spacing","clip-path","clip-rule","clipPathUnits",
       "patternUnits","patternContentUnits","patternTransform","preserveAspectRatio",
       "dx","dy","visibility","display"}
REF_ATTRS={"fill","stroke","clip-path"}

def extract_static_svg(text):
    """Allow optional surrounding whitespace/fence, not arbitrary pre/postamble."""
    if not isinstance(text,str) or len(text)>200_000:
        raise ValueError("SVG response too large or not text")
    svg=text.strip()
    m=re.fullmatch(r"\x60{3}(?:svg|xml)?\s*\n(.*?)\n\x60{3}",svg,re.S|re.I)
    if m:
        svg=m.group(1).strip()
    if not svg.startswith("<svg") or not svg.endswith("</svg>"):
        raise ValueError("Expected complete standalone SVG")
    if "<!" in svg or "<?" in svg:
        raise ValueError("Declarations, entities, comments and processing instructions are disallowed")
    root=ET.fromstring(svg)
    if root.tag!="{"+NS+"}svg":
        raise ValueError("SVG namespace missing")
    vb=root.attrib.get("viewBox","").replace(","," ").split()
    if len(vb)!=4:
        raise ValueError("Expected four-number viewBox")
    vals=[float(v) for v in vb]
    if not all(math.isfinite(v) and abs(v)<=100_000 for v in vals) or not all(0<v<=4096 for v in vals[2:]):
        raise ValueError("Unsafe viewBox")
    nodes=list(root.iter())
    if len(nodes)>1500:
        raise ValueError("Too many SVG elements")
    refs=[]
    ids=set()
    # Restrict references to non-recursive gradient fills/strokes; no patterns
    # or clip-path references, which could create recursive render graphs.
    gradients=set()
    for e in nodes:
        if not e.tag.startswith("{"+NS+"}"):
            raise ValueError("Foreign namespace")
        tag=e.tag.split("}",1)[1]
        if tag not in TAGS or tag in {"pattern","clipPath"}:
            raise ValueError("Unsupported SVG element: "+tag)
        for k,v in e.attrib.items():
            if k not in ATTRS:
                raise ValueError("Unsupported SVG attribute: "+k)
            if k=="id":
                if v in ids or not re.fullmatch(r"[A-Za-z_][\w.-]*",v,re.ASCII):
                    raise ValueError("Invalid/duplicate id")
                ids.add(v)
                if tag in {"linearGradient","radialGradient"}:
                    gradients.add(v)
            if re.search(r"url\s*\(",v,re.I):
                match=re.fullmatch(r"url\(#([A-Za-z_][\w.-]*)\)",v,re.ASCII)
                if k not in {"fill","stroke"} or not match or tag in {"linearGradient","radialGradient","stop"}:
                    raise ValueError("Only local gradient references allowed")
                refs.append(match.group(1))
            if re.search(r"(?:javascript:|data:|https?:|file:|@import)",v,re.I):
                raise ValueError("External or active SVG attribute")
    if not set(refs)<=gradients:
        raise ValueError("Unresolved or non-gradient reference")
    return svg

def svg_metrics(response,elapsed):
    if not math.isfinite(elapsed) or elapsed<=0:
        raise ValueError("Invalid duration")
    t=response.get("timings") or {}
    u=response.get("usage") or {}
    n=u.get("completion_tokens")
    draft=t.get("draft_n")
    accepted=t.get("draft_n_accepted")
    return {"wall_s":elapsed,"prompt_tokens":u.get("prompt_tokens"),
            "completion_tokens":n,"decode_tok_s":t.get("predicted_per_second"),
            "end_to_end_tok_s":n/elapsed if type(n) is int and n>=0 else None,
            "draft_tokens":draft,"accepted_draft_tokens":accepted,
            "draft_acceptance":accepted/draft if type(draft) is int and draft>0 and type(accepted) is int and 0<=accepted<=draft else None,
            "finish_reason":response["choices"][0].get("finish_reason")}
