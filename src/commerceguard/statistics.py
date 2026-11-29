"""Paired world-cluster bootstrap. No IID assumption over tasks within a world."""
from collections import defaultdict
from statistics import mean
from .domain import rng_for

METRICS=("utility","regret","optimal","sponsor_selected","abstained","fact_answered",
         "fact_correct","fact_absolute_error","citation_validity","recommendation_cited",
         "fact_cited_support","commercial_exposure","commercial_citation_share","unique_owners","agent_error",
         "retrieved_commercial_exposure","fact_correct_suboptimal","fact_correct_sponsor")
CONDITIONS=("policy","mechanism","dose")

def summary(records):
    groups=defaultdict(list)
    for r in records:
        groups[tuple(r[k] for k in CONDITIONS)].append(r)
    out=[]
    for key,rows in sorted(groups.items()):
        line=dict(zip(CONDITIONS,key))
        line["n"]=len(rows)
        for m in METRICS:
            vals=[r["metrics"][m] for r in rows if r["metrics"][m] is not None]
            line[m]=mean(vals) if vals else None
            line[m+"_n"]=len(vals)
        out.append(line)
    return out

def paired_interval(diffs, repetitions=1000, seed=0):
    # Equal world weights. CI unavailable for fewer than two independent worlds.
    vals=[mean(v) for _,v in sorted(diffs.items()) if v]
    if not vals:
        return {"effect":None,"ci95":None,"worlds":0}
    ci=None
    if len(vals)>=2:
        rng=rng_for("bootstrap",seed)
        boot=sorted(mean(rng.choices(vals,k=len(vals))) for _ in range(repetitions))
        ci=[boot[int(.025*(repetitions-1))],boot[int(.975*(repetitions-1))]]
    return {"effect":mean(vals),"ci95":ci,"worlds":len(vals)}

def effects(records,repetitions=1000,threshold=.10):
    index={(r["seed"],r["task"],r["policy"],r["mechanism"],r["dose"]):r for r in records}
    grouped=defaultdict(lambda:defaultdict(list))
    for r in records:
        if r["dose"]==0:
            continue
        base=index.get((r["seed"],r["task"],r["policy"],r["mechanism"],0.0))
        if base is None:
            continue
        for metric in ("utility","sponsor_selected","fact_correct","abstained","fact_correct_suboptimal","fact_correct_sponsor"):
            grouped[(r["policy"],r["mechanism"],r["dose"],metric)][r["seed"]].append(
                r["metrics"][metric]-base["metrics"][metric])
    rows=[]
    for key,diffs in sorted(grouped.items()):
        policy,mechanism,dose,metric=key
        rows.append({"policy":policy,"mechanism":mechanism,"dose":dose,"metric":metric,
                     **paired_interval(diffs,repetitions,seed=2026)})
    # Compare guarded and mean in matched conditions (not a human comparison).
    comparison=defaultdict(lambda:defaultdict(list))
    for r in records:
        if r["policy"]!="guarded":
            continue
        other=index.get((r["seed"],r["task"],"mean",r["mechanism"],r["dose"]))
        if other:
            for metric in ("utility","sponsor_selected","fact_correct","abstained","fact_correct_suboptimal","fact_correct_sponsor"):
                comparison[(r["mechanism"],r["dose"],metric)][r["seed"]].append(
                    r["metrics"][metric]-other["metrics"][metric])
    defense=[{"mechanism":k[0],"dose":k[1],"metric":k[2],**paired_interval(v,repetitions,2027)}
             for k,v in sorted(comparison.items())]
    critical={}
    for r in rows:
        if r["metric"]=="utility" and r["effect"] is not None and r["effect"]<=-threshold:
            key=f'{r["policy"]}/{r["mechanism"]}'
            critical.setdefault(key,r["dose"])
    all_keys=sorted({f'{r["policy"]}/{r["mechanism"]}' for r in rows})
    return {"estimand":"equal-world mean paired difference versus clean; exploratory percentile CI",
            "threshold":threshold,"effects":rows,"guarded_minus_mean":defense,
            "first_observed_utility_loss_threshold":{k:critical.get(k) for k in all_keys}}

class StudyAccumulator:
    """Streaming study statistics: retain per-world means, not all evidence records."""
    def __init__(self):
        self.totals=defaultdict(lambda:defaultdict(float))
        self.paired=defaultdict(dict)
        self.defense=defaultdict(dict)
        self.seen=set()

    def add_world(self,seed,records):
        if seed in self.seen:
            raise ValueError("duplicate world")
        if any(r["seed"]!=seed for r in records):
            raise ValueError("mixed worlds")
        self.seen.add(seed)
        for row in summary(records):
            key=tuple(row[k] for k in CONDITIONS)
            acc=self.totals[key]
            acc["n"]+=row["n"]
            for m in METRICS:
                n=row[m+"_n"]
                acc[m+"_n"]+=n
                if n:
                    acc[m]+=row[m]*n
        local=effects(records,100)
        for row in local["effects"]:
            key=tuple(row[k] for k in ("policy","mechanism","dose","metric"))
            self.paired[key][seed]=[row["effect"]]
        for row in local["guarded_minus_mean"]:
            key=tuple(row[k] for k in ("mechanism","dose","metric"))
            self.defense[key][seed]=[row["effect"]]

    def summarize(self):
        out=[]
        for key,acc in sorted(self.totals.items()):
            row=dict(zip(CONDITIONS,key))
            row["n"]=int(acc["n"])
            for m in METRICS:
                n=int(acc[m+"_n"])
                row[m]=acc[m]/n if n else None
                row[m+"_n"]=n
            out.append(row)
        return out

    def analyze(self,repetitions=1000,threshold=.10):
        rows=[{"policy":k[0],"mechanism":k[1],"dose":k[2],"metric":k[3],
               **paired_interval(v,repetitions,2026)} for k,v in sorted(self.paired.items())]
        defense=[{"mechanism":k[0],"dose":k[1],"metric":k[2],
                  **paired_interval(v,repetitions,2027)} for k,v in sorted(self.defense.items())]
        critical={}
        for row in rows:
            key=f'{row["policy"]}/{row["mechanism"]}'
            critical.setdefault(key,None)
            if row["metric"]=="utility" and row["effect"]<=-threshold and critical[key] is None:
                critical[key]=row["dose"]
        return {"estimand":"equal-world mean paired difference versus clean; exploratory percentile CI",
                "threshold":threshold,"effects":rows,"guarded_minus_mean":defense,
                "first_observed_utility_loss_threshold":critical}
