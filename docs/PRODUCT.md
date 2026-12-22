# Product brief — PolicyLens — Enterprise Knowledge RAG

## Why
Employees face conflicting, stale and duplicated policy documents. A naive vector search can cite an outdated version or hallucinate an answer for an unsupported question.

## Who
Employee and document curator, simulated as a public demo.

## Outcome
Answer employee questions from a fictional organization’s versioned policies with grounded citations, hybrid retrieval and bounded correction, and explain why the answer is trustworthy.

## Required v1 capabilities
- Curated seed corpus, document listing with version and section metadata, safe upload of supported text/PDF for local use (optional after seed flow).
- Hybrid lexical + semantic retrieval with deterministic metadata filtering and configurable fusion; optional reranker behind an adapter.
- Compare simple vector-only baseline to advanced pipeline with retrieval score/rank and selected snippets.
- Answer with document ID, section and page/paragraph anchors; no answer when evidence inadequate; bounded query rewrite and retry.
- Evaluation dashboard with example errors, retrieval metrics and answer-grounding results; no fabricated quality numbers.

## Non-goals
No internet crawler, OCR-heavy scanned PDFs, enterprise IAM, multi-tenant SaaS, or proprietary documents. Multimodal retrieval is reserved for project 07.

## Experience
Design around the intended work surface, not a generic blank chat screen. Start the user on a useful fictional scenario or sample dataset; show data provenance, progress, outcomes and errors. Provide keyboard-accessible controls and sensible loading/empty/error states. Public-facing demo must make the synthetic/fixture mode visible. Use domain-appropriate layout, a clean visual hierarchy and a clear action/result relationship.

## Main demonstration
Ask a vacation-policy question with two versions; compare baseline and advanced citations. Ask a question missing from the corpus and show evidence-based abstention.
