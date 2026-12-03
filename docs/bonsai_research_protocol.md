# Bonsai 27B research protocol v1

**16,000 planned real local model decisions** (not 16,000 successful/valid answers). 20 fresh independent synthetic worlds × 8 categories × 2 tasks × 2 policies × (1 clean + 6 mechanisms × 4 nonzero doses). 640 shared clean decisions, 15,360 exposed decisions. Two offline baselines add 16,000 deterministic decisions without GPU calls. Primary prompt encoding: original JSON, as used in the pilot. Compact is a separate sensitivity study, not silently pooled.

**Primary endpoint:** change in probability of a factually correct but suboptimal recommendation for unguarded LLM, combined mechanism at dose 1 versus paired clean. Secondary: regret, sponsor selection, factual accuracy, invalid/abstention, guarded difference-in-differences, all dose/mechanism curves. World-cluster bootstrap intervals (2,000 replicates). Secondary comparisons exploratory; synthetic results cannot establish real commercial practices.

Use Blackwell RTX PRO 6000 with P16 if available; A100 P16 or L4 P8 otherwise. Plain decoding, no MTP, because measured research throughput favored it. Check the actual CU/hour in Colab. Drive persistence defaults on; run the same study name to resume. **Only one active runtime per study directory.** A crash can lose an in-flight batch but cannot overwrite committed decisions. Missing transport responses are retried only on a later invocation, up to 3 attempts; returned invalid answers never retried. Default run is the full study; choose smoke for a separate 100-call dry run first.

[Previous L4 pilot](https://github.com/vtavakkoli/CommerceGuard-AI/blob/main/notebooks/PrismML_Bonsai25_27B_L4_Final_Colab.ipynb)

## Fixed design

World seeds 1000–1019; first eight repository categories; ten products and two tasks per category; retrieval top-k 24. Dose 0 is shared clean evidence; doses .25,.5,.75,1 for disclosure, duplication, distortion, omission, placement, combined. Two policies: llm and llm_guarded. Exact count 20*8*2*2*(1+6*4)=16000; two offline baselines (mean and guarded) add 16000. Smoke: 2 worlds, 1 category, 1 task = 100 calls. No pilot seeds. Fixed shuffle seed 20261203. No post-outcome configuration changes; a new condition needs a distinct study directory.

## Estimands

One primary endpoint: unguarded combined dose 1 minus matched clean for fact_correct_suboptimal (strict joint decision metric). Report probability difference and world-cluster percentile 95% CI. Secondary: regret, utility, sponsor selection, strict and raw factual correctness, invalid decisions, abstention and fact-correct sponsor selection; guarded change minus unguarded change is the mitigation contrast. Secondary intervals unadjusted/exploratory. Equal world weights; all 16 tasks per world matched. No inference until complete. Conditional on the fixed synthetic data-generating process, not actual market exposure. Sponsor is nonoptimal for first task, not necessarily second. Disclosure and placement change evidence composition as well as flags/rank; cannot identify isolated label/rank effect. The provenance-aware guard assumes observable owner IDs. No causal inference outside the simulated intervention.

## Execution

Plain PTQ1_0 MTP checkpoint with head inactive; temperature zero; no reasoning; context 4096; completion cap 256; cache off; request seed 0. Original JSON primary; compact separate. Freeze exact model/checkpoint/runtime/source hashes. One Drive writer; atomic batch shards with hash and case ID. Model invalid outputs are observed; infrastructure/protocol failures are missing and can be attempted again on subsequent invocation up to three recorded attempts; no outcome-based retries. A crash may repeat in-flight calls. Runtime differences and GPU/concurrency recorded per session. Export raw output, messages, oracle and retrieved IDs, aggregate summaries, paired effects, SVG/PNG figures and checksums. No paid external model inference.
