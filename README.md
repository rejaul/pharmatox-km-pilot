# `pharmtox-km-copilot`

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Author:** Rejaul Karim, Independent Researcher — karimrej@msu.edu

Full-stack database and audit-verified GenAI web application for FDA CDER/NCTR Pharmacology/Toxicology review knowledge management. It automates structured capture of review notes, meeting minutes, and NOAEL/target-organ precedents, and it checks every extracted claim deterministically against its provenance span.

## Core Capabilities
- **Provenance-First Database** (`src/pharmtox_km/db/`): SQLAlchemy 2.0 models `Application`, `ReviewDocument`, `SourceSpan`, `ToxFinding`, `MeetingMinute` (+ `MinuteDecision`, `MinuteActionItem`) and `AuditLog`. Every finding and minute item points to a `(doc_id, page_number, start_char, end_char, text)` span.
- **Ingestion** (`src/pharmtox_km/ingestion/`): pypdf page-indexed extraction with per-page and global character offsets (pdfminer.six fallback), quote-to-span lookup, a plain-text path for openFDA label sections (`page_number=1`), and a rule-based meeting-minute parser (attendees, decisions, action items with owner and due date).
- **MedDRA/SEND-style TOI-RAG** (`genai/toi_rag.py`): BM25 (`rank_bm25`) plus dense vectors, fused by reciprocal-rank fusion. The query is expanded with a curated Term-of-Interest synonym dictionary. Dense backend: Ollama embeddings when reachable, otherwise a deterministic numpy/scipy TF-IDF + truncated-SVD (LSA) fallback. There is no torch dependency.
- **Extractor** (`genai/extractor.py`): Pydantic `ExtractedFinding` schema. `OllamaProvider` supports free JSON or JSON-schema-constrained decoding; `MockProvider` is a deterministic regex extractor for CI.
- **Deterministic Hallucination Auditor** (`genai/hallucination_auditor.py`): checks values with unit normalisation, duration conversion, multiples (`2.1x`, `2-fold`, `2 times`), species synonyms, study-ID presence, quote-in-span and citation. Reports the UCR. The Arm D filter drops or marks UNVERIFIED findings.
- **REST API + Split-Pane Workbench**: FastAPI (`api/main.py`) and Streamlit (`ui/app.py`).

## Quick Start
```bash
pip install -e ".[dev]"                       # add ,postgres for PostgreSQL + pgvector
python scripts/fetch_project2_data.py --offline-demo
pytest -q
uvicorn pharmtox_km.api.main:app --reload
streamlit run src/pharmtox_km/ui/app.py
```

> **Demo data notice.** The 2 records in `data/benchmark_50nda/sample_gold_annotations.json` (`NDA215866`/MOUNJARO and `NDA214518`/SAMPLEKINASE) are **synthetic illustrations**. Their text, page numbers, study IDs and values are made up and are not quoted from FDA reviews. `--offline-demo` loads them into the local DB so the API and UI have content. Likewise, `tests/fixtures/` holds clearly synthetic text for fictitious applications `NDA900001`–`NDA900003`, used only for tests.

### Database backends
| `DATABASE_URL` | Backend | Embeddings |
|---|---|---|
| unset | SQLite `data/processed/pharmtox_km.db` | JSON list column |
| `sqlite:///path.db` / `sqlite://` | SQLite file / in-memory | JSON list column |
| `postgresql+psycopg://user:pw@host/db` | PostgreSQL | `pgvector` `vector` column if `pgvector` is installed (`CREATE EXTENSION vector` runs automatically); JSON otherwise |

`PHARMTOX_EMBED_DIM` optionally fixes the pgvector dimension.

### Data loading modes (`scripts/fetch_project2_data.py`)
- default: online discovery of Drugs@FDA Pharm/Tox review PDFs + paired openFDA label sections (manifest JSON)
- `--offline-demo [--database-url URL]`: populates the DB from the synthetic sample JSON (idempotent)
- `--openfda-labels --application-numbers NDA021436 BLA125057`: ingests openFDA label nonclinical sections as text documents (with retry/backoff)

## Benchmark results (v0.1.1) and reproduction

The benchmark uses real public text: openFDA label nonclinical sections for 50 NDAs/BLAs (`data/benchmark_openfda_labels/`). It was built because Drugs@FDA review PDFs could not be downloaded programmatically. Reference findings are **LLM-silver** annotations (Claude extraction plus deterministic validation), not human gold. `silver_findings.csv` (v1, frozen) and `silver_findings_v2.csv` (35 rows auto-rejected because the "dose" is really an "N times" exposure multiple) are both provided. The corpus build is documented in `data/benchmark_openfda_labels/corpus_build_report.md`.

All results are in `manuscript/results/` and come from `qwen2.5:14b-instruct` via Ollama on an RTX 5090:

| Folder | Contents |
|---|---|
| `run_v010_silverv1/` | original run with auditor v0.1.0 (adversarial gate failed: 58/60 numeric fabrications) |
| `run_v011_silverv1/`, `run_v011_silverv2/`, `run_v011_silverv2_seed2/` | re-scored from cached generations with auditor v0.1.1 |
| `judge/` | independent LLM judge of every prediction against its cited passage (non-circular UCR) |
| `adversarial_500/` | 500 perturbations drawn from a row-shuffled silver table |
| `llm_cache_qwen2.5-14b.jsonl` | every model generation; pass with `--cache` to re-score with no LLM calls |

```bash
python benchmarks/run_rag_ablation.py --passages data/benchmark_openfda_labels/corpus_passages.csv \
  --silver data/benchmark_openfda_labels/silver_findings.csv --sections data/benchmark_openfda_labels/corpus_sections.csv \
  --provider ollama --model qwen2.5:14b-instruct --embed-backend ollama --embed-model nomic-embed-text \
  --cache manuscript/results/llm_cache_qwen2.5-14b.jsonl --out-dir manuscript/results/rerun
python manuscript/make_figures.py && python manuscript/build_paper.py   # figures + manuscript/paper2_draft.md
```

**Auditor v0.1.1 (strict unit grounding).** v0.1.0 accepted any claimed unit for a number that had no unit attached in the text. As a result, exposure multiples reported as doses, the model's most common error, passed the audit. In v0.1.1 a claimed unit must be attached to that number. A number that appears only as an exposure multiple is rejected as a dose, and phrasings such as `13.8 mg omeprazole/kg/day` and `750 mg per kg per day` are parsed. `verify_finding_against_span(..., strict_units=False)` restores the old behaviour. Measured against the independent judge on Arm C outputs, sensitivity rose from 0.18 to 0.78 at specificity of about 0.90. See `manuscript/paper2_draft.md`.

**Auditor v0.2.0 (dose-role cue check).** A claimed NOAEL or no-effect dose needs a no-effect cue, and a claimed effect dose an effect cue, in the dose's sentence or the next one. On held-out applications, retained findings with any unsupported claim fell from 32.8% to 17.1%. Entity F1 changed by -0.012 (95% CI -0.044 to +0.017). See `manuscript/results/auditor_v020/`. Turn it off with `check_role=False`.

**Known limits.** The role rule is a keyword heuristic. The auditor does not bind an exposure margin to the dose it belongs to; two rule-based attempts did not separate supported from unsupported margins.

## REST API
| Method & path | Purpose |
|---|---|
| `GET /health` | service, DB, dialect, vector backend |
| `POST /ingest` | multipart `file` (PDF or text) or `text` form field (+ `application_number`, `brand_name`, `doc_type`, `section_field`) → document + passage spans |
| `GET /documents`, `GET /documents/{doc_id}` | stored documents with spans |
| `POST /query` | `{query, application_number?, top_k, provider: mock\|ollama, mode: schema\|free, audit, drop_unverified, persist}` → TOI-RAG hits + extracted, audited findings + UCR |
| `POST /minutes`, `POST /minutes/upload`, `GET /minutes` | parse/store meeting minutes; list them |
| `GET /precedents` | cross-NDA search: `organ` (TOI synonyms, e.g. `liver` matches *hepatocellular necrosis*), `species` (synonyms), `min/max_duration_weeks`, `dose_role`, `exclude_application` |
| `POST /audit` | audit a submitted finding against `span_text`, `span_id` or `passage_id` |
| `GET /findings`, `PUT /findings/{id}` | list / edit findings (edits are re-audited and logged) |

## 4-Arm Ablation Benchmark
```
python benchmarks/run_rag_ablation.py --passages corpus_passages.csv --silver silver_findings.csv
    [--sections corpus_sections.csv] [--out-dir manuscript/results] [--provider {mock,ollama}] [--model MODEL]
    [--ollama-url URL] [--embed-backend {auto,lsa,ollama}] [--embed-model MODEL] [--arms A,B,C,D] [--top-k 4]
    [--limit-ndas N] [--n-bootstrap 1000] [--n-perturbations 100] [--seed 20240501] [--cache llm_cache.jsonl]
    [--arm-d-mode {drop,mark}] [--no-figures] [--include-rejected]
```
- **Arms:** A = dense-only retrieval + free JSON; B = TOI hybrid (BM25 + dense, RRF) + free JSON; C = B retrieval + schema-constrained decoding; D = C output passed through the auditor.
- **Retrieval:** 4 fixed TOI queries per NDA, top-k each, restricted to that NDA's passages. Extraction makes one LLM call per retrieved passage.
- **Metrics:**
  - Entity F1: a match needs the same canonical species and the same unit-normalised dose (µg↔mg conversion; mg/kg ≡ mg/kg/day class).
  - Strict numeric fidelity: dose-unit spelling, exposure margin and duration must agree on matched pairs.
  - Exact citation precision: the cited passage contains the dose (with unit) and the margin.
  - UCR: from the auditor.
- **Statistics:**
  - 95% CIs from a 1,000-resample cluster bootstrap over `application_number`.
  - B vs D: Wilcoxon signed-rank on per-NDA metrics, exact McNemar on gold-finding recovery, and a cluster-bootstrap CI for the D−B delta.
- **Adversarial test:** 100 perturbations of gold findings, 20 per type: altered NOAEL/dose digits, exposure-margin changes, species swaps, fabricated study IDs and unit swaps. Each perturbation is checked to be absent from the passage. The test reports detection recall overall and per type (Clopper–Pearson CIs), the ≥99% gate on numeric fabrications, and the false-positive rate on unperturbed gold findings.
- **Outputs** (in `--out-dir`):
  - Tables: `table1_ablation.csv`, `table2_adversarial.csv`, `stats_tests.csv`, `per_nda_metrics_raw.csv`.
  - Raw logs: `predictions_raw.csv`, `llm_calls.csv` (per-call latency, cache flag), `adversarial_cases.csv`, `run_metadata.csv`.
  - Figures: `fig2_ucr_vs_latency.png`, `fig_entity_f1_by_arm.png`, `fig_adversarial_detection.png`, `fig3_precedent_map.png`.
- **Resumable:** generations are appended to a JSONL cache keyed by (mode, provider, model, passage_id, prompt hash). A rerun skips completed calls, and A/B share identical prompts.
- **Mock runs are smoke tests only.** Results produced with `--provider mock` say so in `run_metadata.csv` and must not be reported as research results.

### Ollama call (Arms A–D extraction)
`POST {OLLAMA_BASE_URL}/api/chat` with
```json
{"model": "qwen2.5:14b-instruct", "stream": false, "keep_alive": "30m",
 "messages": [{"role": "system", "content": "<SYSTEM_PROMPT>"}, {"role": "user", "content": "<passages + instructions>"}],
 "options": {"temperature": 0.0, "seed": 42, "top_p": 1.0, "num_ctx": 8192, "num_predict": 2048},
 "format": "<JSON schema of ExtractionOutput, passage_id enum>"}
```
`format` is sent only in schema mode (Arms C/D). The model comes from `--model` / `PHARMTOX_OLLAMA_MODEL`. Embeddings use `POST /api/embed` with `{"model", "input"}`, falling back to legacy `/api/embeddings` with `{"model", "prompt"}`. The model comes from `--embed-model` / `PHARMTOX_EMBED_MODEL` (default `nomic-embed-text`).

## Known limitations
- The auditor checks claims against the **cited passage only**. A finding whose species or study is named only in an earlier passage is flagged even when correct; on the synthetic fixture, 2 of 14 gold findings are flagged this way. These cases show up as the measured false-positive rate.
- With `--arm-d-mode drop`, Arm D's UCR is 0 by construction because the same auditor filters and scores it. Arm D's cost appears as lost recall, and the auditor's sensitivity is measured by the adversarial test.
- The auditor does not check dose *role* (for example, an effect dose relabelled as NOAEL). Its grounding is value-level.
- Scanned (image-only) PDFs need OCR before ingestion.
- The TOI dictionary is a curated SEND/MedDRA-*style* vocabulary written for this project. It is not the licensed MedDRA dictionary or CDISC controlled terminology.


## Citation
If you use this code or benchmark, please cite it using [`CITATION.cff`](CITATION.cff):

> Karim, R. (2026). *pharmtox-km-copilot: audit-verified retrieval-augmented extraction of nonclinical toxicology findings* (Version 0.2.0) [Computer software]. https://github.com/rejaul/pharmtox-km-copilot

## Data notes
- Benchmark text comes from public openFDA drug-label sections (`data/benchmark_openfda_labels/`). The reference findings are LLM-generated *silver* annotations, not human gold.
- `data/benchmark_50nda/sample_gold_annotations.json` and `tests/fixtures/` hold synthetic illustrative records only.
- This software is a research prototype. It is not affiliated with or endorsed by the U.S. FDA, and it is not for regulatory decision-making.

## License
MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Rejaul Karim.
