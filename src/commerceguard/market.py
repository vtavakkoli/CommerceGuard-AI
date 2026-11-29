"""Stylized repeated-market model. Not calibrated to actual advertising markets."""
from .domain import rng_for,clip
import math

def simulate(seed=42,rounds=30,advertisers=8,defense=.5):
    if rounds<1 or advertisers<2 or not 0<=defense<=1:
        raise ValueError("invalid market parameters")
    rng=rng_for("market",seed)
    utilities=[rng.uniform(.2,.95) for _ in range(advertisers)]
    budgets=[rng.uniform(.1,.3) for _ in utilities]
    rows=[]
    for t in range(rounds):
        total=sum(budgets)
        influence=[b/total if total else 0 for b in budgets]
        # Softmax exposure responds to both utility and commercial budgets.
        logits=[4*u+6*(1-defense)*a for u,a in zip(utilities,influence)]
        z=sum(math.exp(x-max(logits)) for x in logits)
        shares=[math.exp(x-max(logits))/z for x in logits]
        expected_utility=sum(u*s for u,s in zip(utilities,shares))
        revenue=[s*.4 for s in shares]
        rows.append({"round":t,"spend":budgets[:],"exposure":shares,"expected_utility":expected_utility,
                     "regret":max(utilities)-expected_utility,"concentration":sum(s*s for s in shares),
                     "total_spend":total})
        # Reinvestment dynamics, capped; model is intentionally simple and falsifiable.
        budgets=[min(1,max(.01,.8*b+.8*r)) for b,r in zip(budgets,revenue)]
    return {"synthetic":True,"seed":seed,"defense":defense,"utilities":utilities,"rounds":rows}
