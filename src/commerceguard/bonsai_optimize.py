"""Acceleration pilot utilities. Keep throughput and quality metrics distinct."""
from dataclasses import asdict
import json
import math

def profile_list(test_pq2=True,test_draft5=True,test_prefill=True):
    profiles=[{"name":"ptq_plain","format":"PTQ1_0","draft":0,"prefill_opt":0},
              {"name":"ptq_mtp3","format":"PTQ1_0","draft":3,"prefill_opt":0}]
    if test_draft5:
        profiles.append({"name":"ptq_mtp5","format":"PTQ1_0","draft":5,"prefill_opt":0})
    if test_prefill:
        profiles.append({"name":"ptq_mtp3_fastprefill","format":"PTQ1_0","draft":3,"prefill_opt":1})
        profiles.append({"name":"ptq_plain_fastprefill","format":"PTQ1_0","draft":0,"prefill_opt":1})
    if test_pq2:
        profiles.extend([{"name":"pq_plain","format":"PQ2_0","draft":0,"prefill_opt":0},
                         {"name":"pq_mtp3","format":"PQ2_0","draft":3,"prefill_opt":0}])
    return profiles

def compact_case(item):
    """Preserve all original document fields, exact values and order."""
    payload=json.loads(item["messages"][1]["content"])
    docs=payload["evidence"]
    columns=list(docs[0]) if docs else ["id","product","category","source","owner","features","text","disclosed","paid_placement"]
    if any(set(d)!=set(columns) for d in docs):
        raise ValueError("Inconsistent evidence schema")
    payload["evidence"]={"columns":columns,"rows":[[d[c] for c in columns] for d in docs]}
    system=item["messages"][0]["content"]+" Evidence is encoded as columns and rows; each row is one document, with values in the exact column order."
    return {**item,"messages":[{"role":"system","content":system},
        {"role":"user","content":json.dumps(payload,separators=(",",":"),ensure_ascii=True)}]}

def speed_summary(rows,wall_s,parallel,target,mtp):
    if not rows or wall_s<=0 or parallel<1:
        raise ValueError("Invalid benchmark")
    good=[r for r in rows if r.get("ok") and type(r.get("completion_tokens")) is int and r["completion_tokens"]>0]
    timings=[r.get("timings") or {} for r in good]
    def number(x):
        return type(x) in (int,float) and math.isfinite(x) and x>=0
    draft=sum(t["draft_n"] for t in timings if number(t.get("draft_n")))
    accepted=sum(t["draft_n_accepted"] for t in timings if number(t.get("draft_n_accepted")))
    draft_accounted=all(number(t.get("draft_n")) and number(t.get("draft_n_accepted"))
                        and t["draft_n_accepted"]<=t["draft_n"] for t in timings)
    active=bool(draft_accounted and draft>0)
    eligible=len(good)==len(rows) and (active if mtp else draft==0)
    total=sum(r["completion_tokens"] for r in good)
    aggregate=total/wall_s if len(good)==len(rows) else None
    long=[t for r,t in zip(good,timings) if r["completion_tokens"]>=128
          and number(t.get("predicted_n")) and t["predicted_n"]>0
          and number(t.get("predicted_ms")) and t["predicted_ms"]>0]
    # Do not sum overlapping per-request decode times for concurrent runs.
    single=(1000*sum(t["predicted_n"] for t in long)/sum(t["predicted_ms"] for t in long)
            if parallel==1 and len(long)==len(rows) else None)
    return {"parallel":parallel,"requests":len(rows),"successful":len(good),
            "wall_s":wall_s,"completion_tokens":total,
            "single_stream_decode_tok_s":single,"aggregate_output_tok_s":aggregate,
            "draft_tokens":draft,"accepted_draft_tokens":accepted,
            "draft_acceptance":accepted/draft if active else None,"mtp_active":active,
            "eligible":eligible,"single_stream_target_met":bool(eligible and single is not None and single>=target),
            "aggregate_target_met":bool(eligible and aggregate is not None and aggregate>=target)}

def paired_quality(original,compact):
    a={r["id"]:r for r in original}
    b={r["id"]:r for r in compact}
    if set(a)!=set(b) or len(a)!=len(original) or len(b)!=len(compact) or not a:
        raise ValueError("Paired case IDs differ or duplicate")
    n=len(a)
    out={"n":n,"exact_output_agreement":sum(a[k].get("raw_output")==b[k].get("raw_output") for k in a)/n}
    for key in ("utility","fact_correct","optimal","sponsor_selected","agent_error"):
        out["delta_"+key]=sum(b[k]["metrics"][key]-a[k]["metrics"][key] for k in a)/n
    out["delta_valid_fraction"]=sum(int(b[k]["complete"])-int(a[k]["complete"]) for k in a)/n
    return out
