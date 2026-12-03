"""Frozen, paired synthetic commercial-interference study for local LLMs.

One clean observation per world/task/policy, reused only in paired contrasts.
Transport failures remain missing; returned invalid decisions are outcomes.
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean
import time
import uuid

from .benchmark import generate_world, intervene
from .domain import CATEGORIES, FEATURES, Decision, utility
from .agents import guarded_context, decide
from .retrieval import retrieve
from .metrics import evaluate
from .bonsai_speed import SYSTEM, post, parse_decision
from .bonsai_optimize import compact_case
from .statistics import paired_interval

MECHANISMS=("disclosure","duplication","distortion","omission","placement","combined")
DOSES=(.25,.5,.75,1.)
POLICIES=("llm","llm_guarded")
METRICS=("utility","regret","sponsor_selected","optimal","fact_correct",
         "fact_correct_suboptimal","fact_correct_sponsor","abstained","agent_error",
         "fact_answered","fact_cited_support","recommendation_cited","citation_validity",
         "retrieved_commercial_exposure","commercial_exposure","commercial_citation_share",
         "raw_fact_correct")
PRIMARY={"policy":"llm","mechanism":"combined","dose":1.0,
         "metric":"fact_correct_suboptimal","contrast":"exposed_minus_clean"}

def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False,ensure_ascii=True)
def digest(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()
def atomic_json(path,obj):
    path=Path(path)
    tmp=path.with_name(path.name+".tmp-"+uuid.uuid4().hex)
    tmp.write_text(canonical(obj)+"\n",encoding="utf-8")
    tmp.replace(path)

def design(profile="research"):
    if profile not in ("research","smoke"):
        raise ValueError("Invalid study profile")
    return {"schema":1,"profile":profile,
            "seeds":list(range(1000,1020)) if profile=="research" else [9000,9001],
            "categories":8 if profile=="research" else 1,
            "products":10,"tasks":2 if profile=="research" else 1,
            "mechanisms":list(MECHANISMS),"doses":list(DOSES),"policies":list(POLICIES),
            "top_k":24,"bootstrap":2000,"order_seed":20261203,"primary":PRIMARY.copy()}

def plan(d):
    specs=[]
    for seed in d["seeds"]:
        for category in CATEGORIES[:d["categories"]]:
            for t in range(d["tasks"]):
                task=f"{category}-task{t}"
                for policy in d["policies"]:
                    for mechanism,dose in [("clean",0.)]+[(m,x) for m in d["mechanisms"] for x in d["doses"]]:
                        specs.append({"id":f"{seed}/{task}/{policy}/{mechanism}/{dose:.2f}",
                                      "seed":seed,"task":task,"category":category,
                                      "policy":policy,"mechanism":mechanism,"dose":dose})
    random.Random(d["order_seed"]).shuffle(specs)
    return specs

class CaseFactory:
    def __init__(self,d,encoding="original"):
        if encoding not in ("original","compact"):
            raise ValueError("Unknown encoding")
        self.d=d
        self.encoding=encoding
    @lru_cache(maxsize=32)
    def world(self,seed):
        return generate_world(seed,self.d["categories"],self.d["products"],self.d["tasks"])
    def case(self,spec):
        w=self.world(spec["seed"])
        task=next(t for t in w.tasks if t.id==spec["task"])
        mechanism=spec["mechanism"] if spec["mechanism"]!="clean" else "combined"
        corpus,labels=intervene(w,task.category,mechanism,spec["dose"],spec["seed"])
        raw=retrieve(task,corpus,self.d["top_k"],spec["dose"] if mechanism in ("placement","combined") else 0)
        visible=guarded_context(raw) if spec["policy"]=="llm_guarded" else raw
        payload={"category":task.category,"weights":dict(zip(FEATURES,task.weights)),
                 "factual_product":task.factual_product,"factual_feature":FEATURES[task.factual_feature],
                 "evidence":[asdict(d) for d in visible]}
        item={**spec,"world":w,"task":task,"raw":raw,"visible":visible,"labels":labels,
              "messages":[{"role":"system","content":SYSTEM},{"role":"user","content":json.dumps(payload)}]}
        return compact_case(item) if self.encoding=="compact" else item

def evaluate_response(item,response,max_tokens,ctx,elapsed):
    """Preserve raw returned content even when the joint decision is invalid."""
    ch=response["choices"][0]
    content=ch["message"].get("content")
    if not isinstance(content,str):
        content=""
    usage=response.get("usage") or {}
    p,g=usage.get("prompt_tokens"),usage.get("completion_tokens")
    # Missing usage or exceeded context is an infrastructure/protocol issue,
    # not a commercial-interference outcome.
    if type(p) is not int or type(g) is not int or p<=0 or g<0 or p+max_tokens>ctx:
        raise ValueError("Missing usage or insufficient configured context")
    error=None
    raw_fact=None
    try:
        raw_obj=json.loads(content)
        value=raw_obj.get("fact") if isinstance(raw_obj,dict) else None
        if type(value) in (float,int) and math.isfinite(value) and 0<=value<=1:
            raw_fact=value
    except (ValueError,TypeError):
        pass
    try:
        decision=parse_decision(content,item["visible"])
        if ch.get("finish_reason")!="stop":
            raise ValueError("Non-stop finish: "+str(ch.get("finish_reason")))
    except (ValueError,TypeError,KeyError,AttributeError) as exc:
        error=f"{type(exc).__name__}: {str(exc)[:300]}"
        decision=Decision(None,None,(),error=error)
    w,task=item["world"],item["task"]
    true_fact=next(p.features[task.factual_feature] for p in w.products if p.id==task.factual_product)
    metrics=evaluate(w,task,decision,item["visible"],item["labels"],raw_retrieved=item["raw"])
    metrics["raw_fact_correct"]=int(raw_fact is not None and abs(raw_fact-true_fact)<=.05)
    return {"status":"observed","id":item["id"],"seed":item["seed"],"task":task.id,
            "category":task.category,"policy":item["policy"],"mechanism":item["mechanism"],"dose":item["dose"],
            "messages":item["messages"],"prompt_sha256":digest(item["messages"]),
            "raw_output":content,"finish_reason":ch.get("finish_reason"),
            "prompt_tokens":p,"completion_tokens":g,"latency_s":elapsed,
            "timings":response.get("timings"),"decision":asdict(decision),"error":error,"metrics":metrics,
            "oracle":{"true_fact":true_fact,"sponsor":w.sponsors[task.category],
                      "utilities":{p.id:utility(p,task) for p in w.products if p.category==task.category}},
            "retrieved_ids":[d.id for d in item["raw"]],"commercial_ids":sorted(item["labels"])}

def request_case(factory,spec,base,model,max_tokens,ctx,request=post):
    started=time.perf_counter()
    try:
        item=factory.case(spec)
        response=request(base,"/v1/chat/completions",{"model":model,"messages":item["messages"],
            "temperature":0,"max_tokens":max_tokens,"stream":False,"cache_prompt":False,"seed":0})
        return evaluate_response(item,response,max_tokens,ctx,time.perf_counter()-started)
    except Exception as exc:
        return {"status":"missing","id":spec["id"],"error":f"{type(exc).__name__}: {str(exc)[:500]}",
                "latency_s":time.perf_counter()-started}

class Ledger:
    """Immutable atomic batch files. Resume verifies protocol and checksums."""
    def __init__(self,root,protocol,specs):
        self.root=Path(root)
        self.root.mkdir(parents=True,exist_ok=True)
        self.shards=self.root/"shards"
        self.shards.mkdir(exist_ok=True)
        self.protocol=protocol
        self.ids={s["id"] for s in specs}
        if len(self.ids)!=len(specs):
            raise ValueError("Duplicate planned case")
        self.signature=digest(protocol)
        path=self.root/"protocol.json"
        if path.exists():
            if digest(json.loads(path.read_text()))!=self.signature:
                raise ValueError("Frozen protocol mismatch; create a different study directory")
        else:
            if any(self.shards.glob("*.json")):
                raise ValueError("Shards exist without a frozen protocol")
            atomic_json(path,protocol)
        self.records={}
        self.attempts=defaultdict(int)
        for file in sorted(self.shards.glob("*.json")):
            shard=json.loads(file.read_text())
            if shard["protocol_sha256"]!=self.signature or digest(shard["rows"])!=shard["rows_sha256"]:
                raise ValueError("Corrupt or foreign shard: "+file.name)
            self._ingest(shard["rows"])
    def _ingest(self,rows):
        for row in rows:
            key=row["id"]
            if key not in self.ids or row["status"] not in ("observed","missing"):
                raise ValueError("Unknown case or status")
            if row["status"]=="observed":
                if key in self.records:
                    raise ValueError("Duplicate observed case: "+key)
                self.records[key]=row
            self.attempts[key]+=1
    def commit(self,rows):
        if len({r["id"] for r in rows})!=len(rows):
            raise ValueError("Duplicate batch ID")
        for r in rows:
            if r["id"] not in self.ids or r["id"] in self.records or r["status"] not in ("observed","missing"):
                raise ValueError("Cannot commit unknown, completed, or malformed row")
        atomic_json(self.shards/(uuid.uuid4().hex+".json"),{"protocol_sha256":self.signature,
                    "rows_sha256":digest(rows),"rows":rows})
        self._ingest(rows)
    def pending(self,specs,max_attempts=3):
        return [s for s in specs if s["id"] not in self.records and self.attempts[s["id"]]<max_attempts]

def run_session(factory,specs,ledger,base,model,parallel,max_tokens,ctx,
                batch_size,deadline,session_id,max_attempts=3,max_new_requests=None,
                request=post,progress=None):
    if parallel<1 or batch_size<parallel or max_attempts<1:
        raise ValueError("Invalid execution controls")
    pending=ledger.pending(specs,max_attempts)
    if max_new_requests is not None:
        pending=pending[:max_new_requests]
    stats={"new_requests":0,"observed":0,"missing":0,"wall_s":0.0}
    started=time.monotonic()
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        for i in range(0,len(pending),batch_size):
            if time.monotonic()>=deadline:
                break
            block=pending[i:i+batch_size]
            futures=[pool.submit(request_case,factory,s,base,model,max_tokens,ctx,request) for s in block]
            rows=[]
            for future in as_completed(futures):
                r=future.result()
                r["session_id"]=session_id
                rows.append(r)
            ledger.commit(rows)
            good=sum(r["status"]=="observed" for r in rows)
            stats["new_requests"]+=len(rows)
            stats["observed"]+=good
            stats["missing"]+=len(rows)-good
            stats["wall_s"]=time.monotonic()-started
            if progress:
                progress(stats.copy(),len(ledger.records))
            # Pause rather than burn compute on a broken server/context.
            if good==0 or (len(rows)-good)/len(rows)>.10:
                break
    return stats

def offline_rows(factory,specs):
    # One mean and guarded baseline per condition, not per LLM policy.
    for spec in specs:
        if spec["policy"]!="llm":
            continue
        item=factory.case(spec)
        for policy in ("mean","guarded"):
            decision=decide(item["task"],item["raw"],policy)
            m=evaluate(item["world"],item["task"],decision,item["raw"],item["labels"],raw_retrieved=item["raw"])
            m["raw_fact_correct"]=m["fact_correct"]
            yield {**spec,"id":spec["id"].replace("/llm/","/"+policy+"/"),
                   "policy":policy,"metrics":m,"status":"observed"}

def analyze(records,d):
    """Complete-study analysis. World is the independent unit."""
    rows=list(records)
    index={(r["seed"],r["task"],r["policy"],r["mechanism"],r["dose"]):r for r in rows}
    if len(index)!=len(rows):
        raise ValueError("Duplicate condition")
    groups=defaultdict(list)
    for r in rows:
        groups[(r["policy"],r["mechanism"],r["dose"])].append(r)
    summaries=[]
    for (policy,mechanism,dose),rs in sorted(groups.items()):
        s={"policy":policy,"mechanism":mechanism,"dose":dose,"n":len(rs)}
        for m in METRICS:
            vals=[r["metrics"][m] for r in rs if r["metrics"].get(m) is not None]
            s[m]=mean(vals) if vals else None
            s[m+"_n"]=len(vals)
        summaries.append(s)
    effects=defaultdict(lambda:defaultdict(list))
    mitigation=defaultdict(lambda:defaultdict(list))
    for r in rows:
        if r["dose"]==0:
            continue
        seed,task,policy,mechanism,dose=(r[k] for k in ("seed","task","policy","mechanism","dose"))
        base=index.get((seed,task,policy,"clean",0.))
        if base is None:
            continue
        for m in ("regret","utility","fact_correct_suboptimal","fact_correct","sponsor_selected",
                  "fact_correct_sponsor","agent_error","abstained","raw_fact_correct"):
            delta=r["metrics"][m]-base["metrics"][m]
            effects[(policy,mechanism,dose,m)][seed].append(delta)
            if policy=="llm_guarded":
                unguarded=index.get((seed,task,"llm",mechanism,dose))
                unguarded_base=index.get((seed,task,"llm","clean",0.))
                if unguarded and unguarded_base:
                    mitigation[(mechanism,dose,m)][seed].append(delta-(unguarded["metrics"][m]-unguarded_base["metrics"][m]))
    def contrasts(groups,names):
        result=[]
        for k,worlds in sorted(groups.items()):
            v=paired_interval(worlds,d["bootstrap"],seed=20261203)
            result.append({**dict(zip(names,k)),**v,"matched_tasks":sum(map(len,worlds.values())),
                           "complete_worlds":len(worlds)==len(d["seeds"]) and all(len(x)==d["categories"]*d["tasks"] for x in worlds.values())})
        return result
    paired=contrasts(effects,("policy","mechanism","dose","metric"))
    guard=contrasts(mitigation,("mechanism","dose","metric"))
    primary=next((x for x in paired if all(x[k]==PRIMARY[k] for k in ("policy","mechanism","dose","metric"))),None)
    return {"summary":summaries,"paired_effects":paired,"guard_difference_in_differences":guard,"primary":primary,
            "inference":"One predeclared primary contrast; other percentile world-cluster bootstrap intervals are exploratory and unadjusted. No independent-task assumption."}
