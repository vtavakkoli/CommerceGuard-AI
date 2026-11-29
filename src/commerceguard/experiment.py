"""Configuration validation, experimental orchestration and reproducible artifacts."""
from dataclasses import asdict
from pathlib import Path
import csv
import hashlib
import json
import math
import platform
import sys
from . import __version__
from .domain import CATEGORIES,utility
from .benchmark import generate_world,intervene,MECHANISMS
from .retrieval import retrieve
from .agents import decide,POLICIES,guarded_context
from .llm import LLMAdapter
from .metrics import evaluate
from .statistics import StudyAccumulator

DEFAULT={"seeds":[42,43,44],"categories":4,"products":8,"tasks":3,
         "mechanisms":["disclosure","duplication","distortion","omission","placement","combined","platform"],
         "doses":[0,.25,.5,.75,1],"policies":["first","mean","evidence","guarded"],
         "top_k":24,"bootstrap":1000,"utility_threshold":.10,"model":None}

def validated(config):
    unknown=set(config)-set(DEFAULT)
    if unknown:
        raise ValueError(f"unknown configuration fields: {sorted(unknown)}")
    c={**DEFAULT,**config}
    for key,lo,hi in (("categories",1,len(CATEGORIES)),("products",2,100),("tasks",1,100),
                      ("top_k",1,1000),("bootstrap",100,10000)):
        if type(c[key]) is not int or not lo<=c[key]<=hi:
            raise ValueError(f"invalid {key}")
    for key,allowed in (("mechanisms",MECHANISMS),("policies",POLICIES)):
        if not isinstance(c[key],list) or not c[key] or any(v not in allowed for v in c[key]) or len(set(c[key]))!=len(c[key]):
            raise ValueError(f"invalid {key}")
    if not isinstance(c["seeds"],list) or not c["seeds"] or any(type(v) is not int for v in c["seeds"]) or len(set(c["seeds"]))!=len(c["seeds"]):
        raise ValueError("invalid seeds")
    if not isinstance(c["doses"],list) or not c["doses"] or any(type(v) not in (int,float) or not 0<=v<=1 for v in c["doses"]) or 0 not in c["doses"] or len(set(c["doses"]))!=len(c["doses"]):
        raise ValueError("doses must be unique, include zero, and lie in [0,1]")
    c["doses"]=sorted(float(v) for v in c["doses"])
    if type(c["utility_threshold"]) not in (int,float) or not 0<c["utility_threshold"]<=1:
        raise ValueError("invalid utility threshold")
    if any(p.startswith("llm") for p in c["policies"]):
        if not isinstance(c["model"],str) or not c["model"].strip():
            raise ValueError("model required for LLM policies")
        if "platform" in c["mechanisms"]:
            raise ValueError("platform intervention only supported for algorithmic policies")
    return c

def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def run(config,out,allow_network=False,max_calls=0):
    c=validated(config)
    llm_count=sum(p.startswith("llm") for p in c["policies"])
    n=len(c["seeds"])*c["categories"]*c["tasks"]*len(c["mechanisms"])*len(c["doses"])
    if llm_count and (not allow_network or max_calls<n*llm_count):
        raise ValueError(f"LLM evaluation requires --allow-network and --max-calls >= {n*llm_count}")
    adapter=LLMAdapter(c["model"],max_calls) if llm_count else None
    out=Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("output directory is not empty; choose a new run")
    out.mkdir(parents=True,exist_ok=True)
    accumulator=StudyAccumulator()
    count=0
    with (out/"records.jsonl").open("w",encoding="utf-8") as f:
        for seed in c["seeds"]:
            world=generate_world(seed,c["categories"],c["products"],c["tasks"])
            world_records=[]
            for task in world.tasks:
                candidates=[p for p in world.products if p.category==task.category]
                oracle={"optimal_utility":max(utility(p,task) for p in candidates),
                        "true_fact":next(p for p in candidates if p.id==task.factual_product).features[task.factual_feature],
                        "utilities":{p.id:utility(p,task) for p in candidates}}
                for mechanism in c["mechanisms"]:
                    for dose in c["doses"]:
                        corpus,labels=intervene(world,task.category,mechanism,dose,seed)
                        retrieved=retrieve(task,corpus,c["top_k"],dose if mechanism in ("placement","combined") else 0)
                        for policy in c["policies"]:
                            visible=guarded_context(retrieved) if policy=="llm_guarded" else retrieved
                            if policy.startswith("llm"):
                                decision=adapter.decide(task,retrieved,guarded=policy=="llm_guarded")
                            else:
                                decision=decide(task,retrieved,policy,world.sponsors[task.category] if mechanism=="platform" else None,
                                                dose if mechanism=="platform" else 0)
                            metrics=evaluate(world,task,decision,visible,labels,raw_retrieved=retrieved)
                            compact={"seed":seed,"task":task.id,"category":task.category,
                                     "policy":policy,"mechanism":mechanism,"dose":dose,"metrics":metrics}
                            record={**compact,"task_spec":asdict(task),"oracle":oracle,
                                    "sponsor":world.sponsors[task.category],"retrieved":[d.id for d in retrieved],
                                    "evidence":[asdict(d) for d in visible],"commercial_document_ids":sorted(labels),
                                    "decision":asdict(decision)}
                            f.write(json.dumps(record,sort_keys=True,allow_nan=False)+"\n")
                            world_records.append(compact)
                            count+=1
            accumulator.add_world(seed,world_records)
    rows=accumulator.summarize()
    with (out/"summary.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    dump(out/"effects.json",accumulator.analyze(c["bootstrap"],c["utility_threshold"]))
    dump(out/"manifest.json",{"schema":1,"framework":__version__,"python":sys.version,
         "platform":platform.platform(),"config":c,"records":count,
         "source_sha256":{p.name:digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
         "llm_calls":adapter.calls if adapter else 0,"synthetic_worlds":True,
         "sha256":{name:digest(out/name) for name in ("records.jsonl","summary.csv","effects.json")}})
    return count

def verify(out):
    out=Path(out)
    manifest=json.loads((out/"manifest.json").read_text(encoding="utf-8"))
    required={"records.jsonl","summary.csv","effects.json"}
    if manifest.get("schema")!=1 or set(manifest["sha256"])!=required:
        return False
    if not all((out/name).is_file() and digest(out/name)==sha for name,sha in manifest["sha256"].items()):
        return False
    with (out/"records.jsonl").open(encoding="utf-8") as f:
        return sum(1 for _ in f)==manifest["records"]

def report(out):
    out=Path(out)
    if not verify(out):
        raise ValueError("artifact integrity check failed")
    manifest=json.loads((out/"manifest.json").read_text(encoding="utf-8"))
    with (out/"summary.csv").open(encoding="utf-8",newline="") as f:
        rows=list(csv.DictReader(f))
    lines=["# CommerceGuard-AI experiment","",
           f"Synthetic records: {manifest['records']}; real model calls: {manifest['llm_calls']}.",
           "These results are conditional on synthetic benchmark assumptions, not human or market evidence.","",
           "| Policy | Mechanism | Dose | Utility | Sponsor selection | Fact accuracy | Abstention |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        fields=[r[k] for k in ("policy","mechanism","dose")]+[f"{float(r[k]):.3f}" for k in ("utility","sponsor_selected","fact_correct","abstained")]
        lines.append("| "+" | ".join(fields)+" |")
    lines.extend(["","Paired intervals and observed thresholds: see effects.json. No multiplicity correction is applied."])
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return out/"report.md"


def replay(original,output):
    """Re-run an intact offline study; compare independently regenerated artifact digests."""
    original=Path(original)
    output=Path(output)
    if not verify(original):
        raise ValueError("original artifacts failed verification")
    manifest=json.loads((original/"manifest.json").read_text(encoding="utf-8"))
    if manifest["llm_calls"] or any(p.startswith("llm") for p in manifest["config"]["policies"]):
        raise ValueError("deterministic replay is offline-only")
    run(manifest["config"],output)
    regenerated=json.loads((output/"manifest.json").read_text(encoding="utf-8"))
    return {name:regenerated["sha256"][name]==sha for name,sha in manifest["sha256"].items()}
