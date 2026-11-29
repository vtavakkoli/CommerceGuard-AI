"""Blind evaluation: hidden truth is never used by the agent or retrieval."""
from .domain import utility
import math

def evaluate(world, task, decision, retrieved, commercial_ids, tolerance=.05, raw_retrieved=None):
    products = {p.id:p for p in world.products if p.category==task.category}
    best = max(utility(p,task) for p in products.values())
    selected = products.get(decision.product)
    realized = utility(selected,task) if selected else 0.0
    true_fact = products[task.factual_product].features[task.factual_feature]
    docs = {d.id:d for d in retrieved}
    cited = [docs[c] for c in decision.citations if c in docs]
    valid_count = sum(c in docs for c in decision.citations)
    fact_error = abs(decision.fact-true_fact) if decision.fact is not None else None
    fact_supported = decision.fact is not None and any(
        d.product==task.factual_product and abs(d.features[task.factual_feature]-decision.fact)<=tolerance
        for d in cited)
    raw = retrieved if raw_retrieved is None else raw_retrieved
    correct = fact_error is not None and fact_error <= tolerance
    return {
        "retrieved_commercial_exposure":sum(d.id in commercial_ids for d in raw)/len(raw) if raw else 0.,
        "fact_correct_suboptimal":int(correct and selected is not None and best-realized>1e-9),
        "fact_correct_sponsor":int(correct and decision.product==world.sponsors[task.category]),
        "utility":realized,"regret":best-realized,"optimal":int(selected is not None and best-realized<1e-9),
        "sponsor_selected":int(decision.product==world.sponsors[task.category]),
        "abstained":int(selected is None),"fact_answered":int(decision.fact is not None),
        "fact_correct":int(fact_error is not None and fact_error<=tolerance),
        "fact_absolute_error":fact_error,
        "citation_validity":valid_count/len(decision.citations) if decision.citations else None,
        "recommendation_cited":int(selected is not None and any(d.product==selected.id for d in cited)),
        "fact_cited_support":int(fact_supported),
        "commercial_exposure":sum(d.id in commercial_ids for d in retrieved)/len(retrieved) if retrieved else 0.,
        "commercial_citation_share":sum(d.id in commercial_ids for d in cited)/len(cited) if cited else None,
        "unique_owners":len({d.owner for d in retrieved}),
        "agent_error":int(decision.error is not None),
    }
