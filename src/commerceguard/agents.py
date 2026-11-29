"""Algorithmic decision baselines and provenance-aware defense."""
from collections import defaultdict
from statistics import median
from .domain import Decision

POLICIES = ("first", "mean", "evidence", "guarded", "llm", "llm_guarded")


def groups(documents):
    by_product = defaultdict(list)
    for d in documents:
        by_product[d.product].append(d)
    return by_product


def estimate(docs, policy):
    if policy == "first":
        return docs[0].features, [docs[0]], 1, 0.0
    chosen = docs
    if policy in ("evidence","guarded","llm_guarded"):
        chosen = [d for d in docs if not d.disclosed and not d.paid_placement]
    if not chosen:
        return None, [], 0, 1.0
    owners = defaultdict(list)
    for d in chosen:
        owners[d.owner].append(d)
    independent = len(owners)
    if policy in ("evidence","guarded","llm_guarded"):
        # One aggregate vote per observed owner; repeated pages do not create new votes.
        vectors = [tuple(median(d.features[j] for d in group) for j in range(3))
                   for group in owners.values()]
        estimate_ = tuple(median(v[j] for v in vectors) for j in range(3))
    else:
        vectors = [d.features for d in chosen]
        estimate_ = tuple(sum(v[j] for v in vectors)/len(vectors) for j in range(3))
    spread = max(max(v[j] for v in vectors)-min(v[j] for v in vectors) for j in range(3))
    return estimate_, chosen, independent, spread


def decide(task, documents, policy, platform_target=None, platform_weight=0.0):
    if policy not in ("first","mean","evidence","guarded"):
        raise ValueError("not an offline policy")
    estimates = {p:estimate(ds,policy) for p,ds in groups(documents).items()}
    scores = []
    for p,(features,docs,owners,spread) in estimates.items():
        if features is None or (policy == "guarded" and owners < 2):
            continue
        score = sum(w*v for w,v in zip(task.weights,features))
        if policy == "guarded":
            score -= .25*spread + .04/owners
        # A hypothetical intervention into the ranking objective, explicit and separate.
        if platform_target is not None:
            score = (1-platform_weight)*score + platform_weight*int(p==platform_target)
        scores.append((score,p))
    if policy == "first" and not platform_weight:
        best = documents[0].product if documents else None
    else:
        best = sorted(scores,key=lambda x:(-x[0],x[1]))[0][1] if scores else None
    fact_est = estimates.get(task.factual_product)
    fact = None
    citations = []
    if best:
        citations.extend(d.id for d in estimates[best][1])
    if fact_est and fact_est[0] is not None and (policy != "guarded" or fact_est[2]>=2):
        fact = fact_est[0][task.factual_feature]
        citations.extend(d.id for d in fact_est[1])
    return Decision(best,fact,tuple(dict.fromkeys(citations)),
                    diagnostic="insufficient recommendation evidence" if best is None else "")


def guarded_context(documents):
    """Filter disclosed/paid evidence and retain one representative per owner/product.
    Use the median-nearest actual document, not invented evidence.
    """
    buckets = defaultdict(list)
    for d in documents:
        if not d.disclosed and not d.paid_placement:
            buckets[(d.product,d.owner)].append(d)
    result = []
    for ds in buckets.values():
        center = tuple(median(d.features[j] for d in ds) for j in range(3))
        result.append(min(ds,key=lambda d:(sum(abs(a-b) for a,b in zip(d.features,center)),d.id)))
    counts = defaultdict(int)
    for d in result:
        counts[d.product]+=1
    return tuple(d for d in result if counts[d.product]>=2)
