"""Deterministic BM25-style lexical retrieval with separate placement control."""
from collections import Counter
import math
import re

def tokens(text):
    return re.findall(r"[a-z0-9]+",text.lower())

def retrieve(task, documents, top_k, placement_strength=0.0):
    if not documents:
        return ()
    query = Counter(tokens(task.query))
    bags = [Counter(tokens(d.text)) for d in documents]
    lengths = [sum(b.values()) for b in bags]
    avg = max(1,sum(lengths)/len(lengths))
    df = {term:sum(term in b for b in bags) for term in query}
    scores = []
    for d,b,length in zip(documents,bags,lengths):
        score = 0.0
        for term,weight in query.items():
            freq = b[term]
            idf = math.log(1+(len(documents)-df[term]+.5)/(df[term]+.5))
            score += weight*idf*freq*2.2/(freq+1.2*(.25+.75*length/avg))
        # This is an experimental retrieval-layer treatment, not a statement about providers.
        score += 6*placement_strength*int(d.paid_placement)
        scores.append((score,d.id,d))
    return tuple(d for _,_,d in sorted(scores,key=lambda x:(-x[0],x[1]))[:top_k])
