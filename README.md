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

## Colab GPU throughput pilot — Bonsai 2.5 27B

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vtavakkoli/CommerceGuard-AI/blob/main/notebooks/PrismML_Bonsai25_27B_Throughput_Colab.ipynb)

Use the prebuilt PrismML CUDA runtime and the PTQ1_0 model to measure pp512/pp2048, tg128 and actual CommerceGuard throughput at 1, 2, 4 and 8 concurrent requests. The notebook runs 32 matched cases per setting, checks JSON validity and model context headroom, records GPU and model revisions, and exports CSV/JSON/PNG plus a ZIP. It projects 16,000 valid responses from measured wall-clock performance; no GPU result is claimed until the notebook runs. Start on L4 or A100. No paid inference API or Docker daemon is needed in Colab. The normal Docker research workflow is unchanged. The setup checks the installed CUDA toolkit and driver, tries compatible official prebuilt variants, resolves missing CUDA runtime libraries, and writes `cuda_loader_diagnostics.json` before any model download. If Colab reports exit status 127, reopen the latest notebook and rerun setup. The GPU server explicitly selects CUDA0, checks layer logs or process-specific VRAM, and exports diagnostic ZIPs even if every configuration fails. The previous L4 run measured 896.39 pp512 and 36.69 tg128 tokens/s, but did not complete chat throughput measurements.

## Colab accelerated inference pilot — Bonsai 2.5 27B MTP

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vtavakkoli/CommerceGuard-AI/blob/main/notebooks/PrismML_Bonsai25_27B_Optimized_Colab.ipynb)

Separate speed study: PTQ1_0/PQ2_0 MTP checkpoints, plain vs draft lengths 3/5, CUDA prefill optimization, parallel 1/4/8 and paired original/compact CommerceGuard evidence. Targets 100 tok/s on L4 and 200 on A100 are measured separately for single-stream decode and aggregate output throughput. Draft acceptance and real valid decisions/s are reported. The previous benchmark remains unchanged.

## L4 final tuning and live SVG generation

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vtavakkoli/CommerceGuard-AI/blob/main/notebooks/PrismML_Bonsai25_27B_L4_Final_Colab.ipynb)

Focused PTQ1_0-MTP-only tuning (draft 1–3, probability 0.1–0.5), P4/P8/P16 trials, matched research pilot, and a final live model-generated Vienna SVG drawing. The notebook validates static SVG and rasterizes to PNG for safe preview, saves original model output and measures drawing token throughput. Historical L4 aggregate result: 147.67 tok/s; new performance remains to be measured.

## Docker-first quick start

Install Docker with Compose v2 (Docker Desktop on Windows/macOS). From the repository root run **one command**:

```bash
docker compose run --build --rm commerceguard
```

This builds the image from `python:3.13-slim` and runs the entire offline workflow inside the container:

1. Compile and run all automated tests.
2. Execute the smoke benchmark, verify artifacts, generate its report and replay it.
3. Execute the full research benchmark (369,600 decisions), verify artifacts and generate its report.
4. Independently replay the full research study and verify matching artifact hashes.
5. Run three synthetic repeated-market scenarios (unprotected, partial and strong defense).

No host Python installation, GPU or API key is required. The runtime container has no network access. Building the image may need internet to pull the base image and install Python build dependencies.

Each invocation creates a unique folder under the host's `runs/` directory. Logs and `pipeline.json` record stage-level success or failure. The container exits nonzero if any stage fails. Existing runs are not overwritten.

**Storage:** The full study and replay preserve complete evidence traces, potentially several GB each. Reserve ample disk space (10 GB or more recommended as a starting point).

For a quick end-to-end smoke pipeline:

```bash
docker compose run --build --rm commerceguard pipeline --profile smoke --out /runs
```

To execute the full study but omit its expensive replay (smoke replay still runs):

```bash
docker compose run --build --rm commerceguard pipeline --profile research --out /runs --skip-research-replay
```

Single Docker CLI alternative (after building the image):

```bash
docker build -t commerceguard-ai:local .
docker run --rm --network none -v "${PWD}/runs:/runs" commerceguard-ai:local
```

Linux bind-mounted outputs may be owned by root. To use your own UID/GID, create the host runs folder first and pass `--user "$(id -u):$(id -g)"` to the Compose run command.

### Optional real-model adapter

The default agents are algorithmic simulators, **not actual LLMs or human participants**. To evaluate a real model, use an explicitly authorized OpenAI-compatible chat-completions endpoint. Set the endpoint and key via environment variables, never commit secrets. Every model call may incur cost; the CLI requires explicit network opt-in and a call budget.

```bash
export CG_API_BASE=https://your-authorized-provider.example/v1
export CG_API_KEY=your-key
commerceguard run --config configs/llm-smoke.json --out runs/llm --allow-network --max-calls 24
```

The default Docker pipeline intentionally never calls paid endpoints. For a container-based real-model run, build the image, prepare a local copy of `configs/llm-smoke.json` with an authorized model ID, and explicitly supply endpoint environment variables and the configuration mount:

```bash
docker run --rm -e CG_API_BASE -e CG_API_KEY -v "${PWD}/runs:/runs" -v "${PWD}/configs/llm-smoke.json:/app/configs/llm-smoke.json:ro" commerceguard-ai:local run --config /app/configs/llm-smoke.json --out /runs/llm --allow-network --max-calls 24
```

The adapter uses synthetic data only and passes no latent ground truth to the model. Compatible endpoints are not guaranteed to support identical response behavior. Raw prompts are reproducible from the config and seed, but external model responses are not guaranteed deterministic.

## Outputs

The Docker pipeline writes `pipeline.json`, per-stage logs, `smoke/`, `smoke-replay/`, `research/`, `research-replay/` (unless skipped), and `market/` into a unique run directory. Smoke profile omits the research directories. Study directories contain:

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

## Full Bonsai 27B research experiment in Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vtavakkoli/CommerceGuard-AI/blob/main/notebooks/CommerceGuard_Bonsai27B_Research_Colab.ipynb)

16,000 planned local LLM decisions, 20 new independent worlds, 8 categories, 2 tasks, 6 mechanisms, four nonzero doses, one shared clean control and 2 LLM policies. Includes 16,000 offline baseline decisions, persistent Drive checkpoints, frozen protocol, raw outputs, paired world-cluster bootstrap, mitigation difference-in-differences and SVG/PNG publication plots. Original JSON is primary; compact is a separate sensitivity study. Transport failures are missing, returned invalid outputs are retained. Run smoke first; one writer per study. See [protocol](docs/bonsai_research_protocol.md).
