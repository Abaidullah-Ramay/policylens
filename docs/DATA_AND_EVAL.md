# Data and evaluation — PolicyLens — Enterprise Knowledge RAG

## Data source and synthetic scenario
Create 28 fictional policy documents (Markdown and text PDFs) with 5 policy families and version metadata, contradictions explicitly resolved by effective dates, near-duplicates, and decoy sections. Write 70 QA examples with expected supporting chunk/section IDs and answer rubric, 45 development and 25 held-out including 10 unsupported/ambiguous questions. Preserve ground-truth references before chunk-generation; map sections to chunks.

Add a seed script or small auditable generated assets to the repository. Use fixed random seed and fixed scenario reference date/time; preserve schema/format, stable IDs, label provenance and version/hash. Never depend on another project, private data, employer data, or downloaded customer data. Document the generating assumptions and known synthetic bias. Keep dev/holdout isolated; do not tune prompts against holdout. Make setup work with no API keys. If generated data are ignored, regenerate them on clean start.

## Evaluation protocol and proposed targets
Measure Recall@5, MRR@10, current-version citation precision, answer grounding and unsupported-question abstention. Compare baseline and advanced on same held-out questions. Targets: Recall@5 >=0.85; zero expired-policy selections on deterministic metadata test suite; unsupported abstention >=0.80. Human review or rubric evaluation for answer quality; state judge model if used.

Targets above are acceptance goals for measured runs, not achieved results. Report actual results (including underperformance). Use deterministic labels and scorers where possible, separate optional real-model execution from fixture CI; clearly label every mode. Preserve test failures for analysis and support reproducible evaluation via documented command. For each run include timestamp, dataset/version/split, sample count, implementation config, model/provider, latency, usage/cost if known, and error breakdown. Record unknown metrics as unavailable rather than zero. Do not publish or infer business-impact metrics from synthetic data.

## Required evaluation report artifacts (generate during build)
- Machine-readable metrics + per-example result artifacts (redacted; small representative outputs may be committed, large runtime output ignored).
- A readable table with denominators and actual results, comparison to the specified baseline where relevant, at least 2 failure/edge cases with discussion (or state none were observed).
- Evaluation command(s) and seed command(s) verified from project root; configuration and current dataset hash/version.
- A note explaining whether results come from live providers, local actual model inference or fixture execution and what remains unvalidated.
