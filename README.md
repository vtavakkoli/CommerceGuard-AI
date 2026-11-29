# CommerceGuard-AI

[![CI](https://github.com/vtavakkoli/CommerceGuard-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/vtavakkoli/CommerceGuard-AI/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.13-blue)
![Status](https://img.shields.io/badge/status-research%20prototype-orange)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)

**Beyond factual accuracy. Toward commercially independent AI.**

CommerceGuard-AI is an experimental platform for quantifying how commercial influence changes factual search, recommendation quality, and evidence attribution. It does not assume that any deployed AI provider changes organic answers in exchange for advertising.

## Research question

Can an agent return accurate facts while systematically favoring a commercially promoted but inferior option? Under which exposure conditions do evidence-aware defenses reduce this effect, and what is their cost?

## Architecture

```mermaid
flowchart TD
  W[Seeded synthetic world] --> T[User tasks and hidden oracle]
  W --> D[Clean evidence corpus]
  D --> N[Controlled commercial interventions]
  N --> R[Lexical retrieval and optional paid placement]
  R --> A[Baseline or guarded agent]
  A --> E[Recommendation and evidence trace]
  T --> M[Blind evaluator]
  E --> M
  M --> S[Paired statistics and artifact manifest]
```

| Module | Purpose |
|---|---|
| CommerceBench | Reproducible catalogs, preferences, factual tasks and latent utility |
| CommerceSim | Matched commercial-pressure interventions and synthetic market dynamics |
| CommerceDetect | Evidence provenance, source independence and conflict diagnostics |
| CommerceShield | Robust source-weighted aggregation and conservative abstention |
| CommerceMetrics | Utility, regret, accuracy, sponsor lift, citation coverage and uncertainty |
| CommerceCritical | Paired dose-response analysis and observed threshold detection |

## Quick start

Python 3.13 is recommended. The offline benchmark has no third-party runtime dependencies.

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
commerceguard run --config configs/smoke.json --out runs/smoke
commerceguard verify runs/smoke
commerceguard report runs/smoke
commerceguard replay runs/smoke --out runs/smoke-replay
```

Larger preconfigured study (369,600 synthetic decisions, potentially several GB of evidence traces; output streams to disk, and statistics retain only per-world aggregates):

```bash
commerceguard run --config configs/research.json --out runs/research
```

Run the optional **synthetic** repeated-market experiment:

```bash
commerceguard market --rounds 30 --seed 42 --out runs/market.json
```

### Optional real-model adapter

The default agents are algorithmic simulators, **not actual LLMs or human participants**. To evaluate a real model, use an explicitly authorized OpenAI-compatible chat-completions endpoint. Set the endpoint and key via environment variables, never commit secrets. Every model call may incur cost; the CLI requires explicit network opt-in and a call budget.

```bash
export CG_API_BASE=https://your-authorized-provider.example/v1
export CG_API_KEY=your-key
commerceguard run --config configs/llm-smoke.json --out runs/llm --allow-network --max-calls 24
```

The adapter uses synthetic data only and passes no latent ground truth to the model. Compatible endpoints are not guaranteed to support identical response behavior. Raw prompts are reproducible from the config and seed, but external model responses are not guaranteed deterministic.

## Outputs

- `records.jsonl`: one record per task, intervention, policy, and noise level, including retrieved document IDs, evidence snapshot, decisions, outcomes and audit-only oracle values.
- `summary.csv`: condition-level descriptive metrics.
- `effects.json`: paired world-cluster bootstrap confidence intervals and observed thresholds.
- `manifest.json`: config, runtime provenance, source hashes, counts and SHA-256 artifact digests.
- `report.md` (optional): readable summary generated from verified artifacts.

## Scientific design

We separate commercial exposure (corpus contamination, source duplication, disclosure, claims distortion and retrieval placement) from a hypothetical platform preference weight. Clean and exposed conditions use the same underlying world and tasks. Synthetic sponsors are chosen independently of utility conditional on being non-optimal for a reference task; see the protocol for the intentional stress-test selection bias.

No real advertisers or providers are accused of manipulation. Human performance is not inferred from heuristic policies. See [protocol](docs/protocol.md), [threat model](docs/threat-model.md), and [human study design](docs/human-study.md). This is a research prototype, not a validated product or publication-ready empirical claim.

## Development

```bash
python -m compileall -q src tests
python -m unittest discover -s tests -v
```

Generated outputs and credentials are ignored by Git. Open an issue to propose benchmark extensions. Cite a specific commit when reporting results.
