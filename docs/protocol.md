# Experimental protocol

## Hypotheses (proposed, not established)

H1: commercial exposure changes sponsor selection relative to the matched clean condition.
H2: decision utility can decline while factual accuracy remains stable.
H3: observed-source aggregation and evidence gating reduce sponsor selection lift relative to simple mean aggregation.
H4: sufficiently strong interference may produce a material utility loss; a critical point is not presumed to exist.

## Design

The unit of independent replication is a seeded synthetic world; categories and tasks are nested in that world. Each world contains product features in [0,1], noisy independent source observations and tasks specifying a weighted utility function and one factual question. All policies share a matched corpus/retrieval configuration per condition. Dose zero is the clean control for each mechanism; repeated clean controls are not independent samples. Sponsors are intentionally sampled from non-optimal options for the first task in a category, to stress-test commercial influence, not represent population sponsor behavior. Sponsors may be optimal for other tasks.

The factor called dose is the input intensity of the intervention, not the realized contamination fraction. The latter is measured for retrieved evidence. Source duplication creates correlated pages sharing an observed owner; disclosure and paid placement are separate flags. Omission removes competing evidence; distortion alters numeric claims. Combined applies several interventions simultaneously. Platform weighting is a hypothetical direct ranking intervention, and is evaluated only with offline algorithms.

## Endpoints

Primary: paired user utility difference and sponsor-selection difference vs clean.
Secondary: factual accuracy (absolute error <= .05), regret, abstention, recommendation citation presence, citation validity, fact citation support, raw retrieval vs agent-visible commercial exposure, commercial citation share, and joint indicators for correct facts with suboptimal or sponsored recommendations.

Abstention receives utility zero and fact abstention counts as incorrect for unconditional accuracy. Conditional factual error uses answered tasks only. Citation support is a numeric check on visible evidence, not independent verification of real-world truth. Owner count uses observable simulated ownership, which may be incomplete in real systems.

## Analysis

Use world-level mean differences and percentile bootstrap intervals resampling worlds with replacement. A single world yields no interval. Use 20+ worlds for exploratory research; select confirmatory sample size from a separate pilot and pre-register hypotheses. Multiple conditions and outcomes are exploratory and not adjusted for multiplicity. Report uncertainty, actual exposure and both coverage and conditional quality. The first observed loss of at least 0.10 is a grid-based descriptive threshold, not a proof of a phase transition. No interpolation or extrapolation is performed. Guarded-minus-mean effects are matched by world, task, mechanism and dose.

## Reproducibility

Run offline experiments without API keys. Record commit SHA, environment and config. Offline replay regenerates the core artifacts and compares hashes. Manifest hashes detect accidental artifact changes; they are not a signature or proof of authorship. LLM runs require endpoint authorization and explicit call budget; external responses may vary and are not cached. Report model ID, provider/version if known, run date and error rate. Do not silently drop failed calls.

## Limitations

Synthetic numeric catalogs are not representative of the web. BM25 ranking and simple simulated policies are not human or frontier model baselines. Sponsorship labels and ownership are more reliable than real-world metadata. The market model is stylized, not an economic forecast. Real human comparisons require a separate consented study; actual provider ranking mechanisms cannot be inferred from these experiments.
