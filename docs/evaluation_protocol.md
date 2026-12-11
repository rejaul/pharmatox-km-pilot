# Gold-Standard Evaluation Protocol — `pharmtox-km-copilot`

Extends FDA NCTR's **AskFDALabel** (PMC12098182, 2025) and **LabelComp** (PMC11554693, 2024) validation frameworks from static drug labeling to multi-document Pharmacology/Toxicology reviews and Advisory Committee meeting minutes.

## 1. Gold Benchmark Corpus (`data/benchmark_50nda/`)
- 50 public Drugs@FDA NDA/BLA Nonclinical / Pharmacology-Toxicology reviews (small molecules + biologics across oncology, metabolic, CNS, and immunology) + 20 FDA Advisory Committee meeting minute excerpts.
- Structured ground truth per review:
  1. Pivotal repeat-dose findings: `(study_id, species, route, duration_weeks, noael_value, noael_unit, loael_value, exposure_margin, target_organs[])`.
  2. Safety pharmacology & genotoxicity flags (hERG IC50, QTc telemetry, Ames/micronucleus).
  3. Exact provenance spans: `(doc_id, page_number, start_char, end_char)`.
  4. Regulatory translation link to approved Section 5 (Warnings) and Section 13 (Nonclinical Toxicology) openFDA labeling.

## 2. 4-Arm RAG Ablation (Local Open-Weights LLMs via Ollama)
- **Arm A (Baseline)**: Vanilla chunked dense RAG.
- **Arm B (NCTR Reference)**: MedDRA/SEND Term-of-Interest (TOI) expanded RAG.
- **Arm C (Structured)**: TOI-RAG + strict Pydantic schema-constrained decoding.
- **Arm D (Proposed — `pharmtox-km-copilot`)**: Arm C + deterministic numeric & span-entailment Hallucination Auditor.

## 3. Adversarial Confabulation Stress Test
- Inject 100 synthetic perturbations (altered NOAEL digits, swapped rat/monkey species, fabricated study IDs).
- **Acceptance Gate**: $\ge 99\%$ recall on numeric fabrications.

## 4. Statistical Inference
- Metrics: Entity F1, Strict Unit-Normalized Numeric Fidelity, Exact Citation Precision, Unsupported Claim Rate (UCR).
- Compute 1,000-resample cluster-bootstrap 95% CIs (clustered at the NDA level) and paired Wilcoxon signed-rank / McNemar tests comparing Arm B vs. Arm D.
