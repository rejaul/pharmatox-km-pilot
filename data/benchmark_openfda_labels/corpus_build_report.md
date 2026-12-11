# Nonclinical-toxicology benchmark corpus from openFDA drug labels — build report

**Status of annotations: LLM-silver, not human gold.** Every finding was extracted by Claude and then validated by deterministic string checks against the source label text. A sample of 70 findings was re-reviewed by a second, differently-prompted Claude pass. No human has adjudicated any record.

## 1. Purpose and source
This corpus stands in for Drugs@FDA Pharm/Tox review PDFs, which return an automated-traffic block to this sandbox. All text comes verbatim from `https://api.fda.gov/drug/label.json`, the openFDA SPL label endpoint, retrieved on 2026-12-10. Label `effective_time` values range from 20200312 to 20261130. Nothing in the corpus was typed in by hand. Each value in `silver_findings.csv` is either a substring of a passage or a number that literally appears in one, with two derived fields:
- `duration_weeks`, converted from the verbatim `duration_text`;
- `species`, a normalised vocabulary term.

**Fidelity level.** Labels summarise the review. They usually give the key carcinogenicity, fertility and embryo-fetal results with human exposure multiples. They rarely give repeat-dose general-toxicology NOAELs, target-organ tables or individual study IDs, so `study_id` is empty for all findings. Results built on this corpus must be described as label-level, not review-level.

## 2. Selection rule (deterministic, reproducible)
1. **Class sweep.** For each of 57 Established Pharmacologic Class (EPC) terms in `CLASS_TA` (in `corpus_build.py`), the script queries:
   `openfda.pharm_class_epc:"<class>" AND (openfda.application_number:NDA* OR openfda.application_number:BLA*) AND (_exists_:nonclinical_toxicology OR _exists_:carcinogenesis_and_mutagenesis_and_impairment_of_fertility)`
   It fetches pages of 100, at most 500 labels per class. The search returns 404 under load, so a "no match" result is accepted only after 3 tries; failed requests are retried with backoff. All 57 requests are listed in `openfda_query_log.csv`. Nine class strings returned no results (the exact EPC wording differs or no NDA/BLA label carries that class): Programmed Death Receptor-1 Blocker [EPC], Thiazolidinedione [EPC], Bisphosphonate [EPC], Serotonin Reuptake Inhibitor [EPC], Neprilysin Inhibitor [EPC], HIV Integrase Inhibitor [EPC], Fluoroquinolone Antibacterial [EPC], Cephalosporin Antibacterial [EPC], Leukotriene Receptor Antagonist [EPC]. The remaining classes gave enough candidates in every therapeutic area.
2. **One label per application.** Labels that list exactly one NDA/BLA `application_number` are kept. For each application, the label with the latest `effective_time` is used (ties broken by the larger `set_id`). This gave 302 applications.
3. **Therapeutic area.** The area is that of the first `CLASS_TA` entry found in the label's `openfda.pharm_class_epc`. The list is ordered so that specific classes come before generic ones; for example, JAK inhibitors are assigned to immunology before the general "Kinase Inhibitor [EPC]" entry assigns oncology. 289 applications received an area. The basis for each is stored in `corpus_manifest.csv:ta_assignment`.
4. **Quantitative-animal filter.** Sentences from the four animal sections are counted when they contain all three of:
   - a species term;
   - a dose with a per-kg or per-m² unit (`DOSE_RE`);
   - an exposure-multiple cue (`MARGIN_RE`: "N times/fold", MRHD, AUC, human exposure).

   Applications with ≥2 such sentences qualify (173 of 289). Duplicate generic-name strings are removed, keeping the lowest application number.
5. **Seeded balanced draw.** Within each area, qualifying applications are sorted by `application_number` and shuffled with `random.Random(20261210)` (one generator, areas processed in the order ['oncology', 'metabolic_endocrine', 'cns', 'immunology_inflammation', 'cardiovascular', 'anti_infective', 'other']). The target of 50 is split into a quota of 7 per area, plus 1 extra for oncology, the first area in the round-robin. Within an area, up to 3 BLAs are taken first so that biologics are included; NDAs fill the remainder.
6. **Reproducibility check.** A second, independent sweep later in the session selected the same 50 applications with identical SPL `id`s.

Qualifying pool per area: {'oncology': 39, 'metabolic_endocrine': 35, 'cns': 26, 'immunology_inflammation': 22, 'cardiovascular': 21, 'anti_infective': 21, 'other': 9}. Selected: {'oncology': 8, 'metabolic_endocrine': 7, 'cns': 7, 'immunology_inflammation': 7, 'cardiovascular': 7, 'anti_infective': 7, 'other': 7}; 42 NDAs and 8 BLAs. 50 qualifying applications were found, so there was no shortfall.

## 3. Sections and passages
- **Fields stored:** `nonclinical_toxicology`, `carcinogenesis_and_mutagenesis_and_impairment_of_fertility`, `animal_pharmacology_and_or_toxicology`, `pregnancy` (8.1, including Animal Data), and `warnings_and_cautions` (Section 5 linkage). When openFDA returns a field as a list, its elements are joined with `\n`. Section counts: {'nonclinical_toxicology': 49, 'pregnancy': 49, 'warnings_and_cautions': 49, 'carcinogenesis_and_mutagenesis_and_impairment_of_fertility': 48, 'animal_pharmacology_and_or_toxicology': 14}.
- **Passages:** a regex sentence splitter guards common abbreviations. Sentences are grouped greedily into passages of at most 4 sentences and at most 700 characters. A single sentence longer than 700 characters is cut at `; `, `, ` or a space. Result: 1511 passages, with a maximum length of 700 characters. `char_start`/`char_end` index into `corpus_sections.csv:full_text`. The check `full_text[char_start:char_end] == text` holds for every passage when the files are re-read from disk.
- **Provenance per passage:** `set_id`, `spl_id` (the openFDA `id`), `effective_time`; `corpus_manifest.csv` also stores the SPL `version`.

## 4. Silver annotation
- **Candidates.** Candidate passages are passages from the four animal sections that contain a species term and a digit: 427. A further 122 passages were skipped because every substantive sentence (≥40 characters) also appears in a higher-priority section of the same label. openFDA often repeats 13.1 inside `nonclinical_toxicology`. Priority order: 13.1 > 13.2 > 8.1 > 13.
- **Extractor.** `host.llm` with model `claude-sonnet-5` (the platform reasoning default). The prompt is prompt v1 in `EXTRACT_PROMPT`, with a forced tool call against the JSON schema in `BATCH_TOOL`. Each request holds 4 passages from the same section, for 182 requests. The model returned 970 raw items.
- **Deterministic validation and repair** (counts):

| step | count |
|---|---|
| dropped: quote not found in passage (after whitespace-tolerant match) | 3 |
| dropped: `dose_unit` is not an administered-dose unit (e.g. "fold", "x MRHD") | 151 |
| dropped: dose / margin / duration / species text not literally in quote, even after expanding to a sentence window | 56 |
| dropped: species missing or not in normalised vocabulary | 28 |
| dropped: duplicate within passage | 29 |
| dropped: duplicate across sections of the same application (same species, dose, unit, role, margin) | 148 |
| repaired: quote expanded to the smallest enclosing window of whole passage sentences | 177 |
| repaired: unsupported `exposure_margin` set to null | 11 |
| repaired: unsupported `duration_text` set to null | 7 |
| repaired: `duration_text` without a number (e.g. "lifetime", "organogenesis") set to null | 101 |

The repair counts are per raw item, and some repaired items were dropped later.

A number counts as present in the quote only when it appears as a standalone token. Thousands separators ("1,000") and a leading-dot form (".5") are accepted. `duration_weeks` is computed from `duration_text` (day=1/7, month=52/12, year=52 weeks); written-out numbers ("two-year") are supported.

**Result: 555 findings for all 50 applications.** Every application has at least 2 findings (median 10, range 2–25). By area: {'anti_infective': 77, 'cardiovascular': 75, 'cns': 99, 'immunology_inflammation': 65, 'metabolic_endocrine': 89, 'oncology': 80, 'other': 70}. BLAs contribute 43 findings.
- Species: {'rat': 333, 'mouse': 99, 'rabbit': 75, 'cynomolgus monkey': 14, 'monkey': 14, 'dog': 14, 'hamster': 5, 'minipig': 1}.
- Dose role: {'effect_dose': 257, 'no_effect_dose': 257, 'LOAEL': 31, 'NOAEL': 10}.
- An exposure margin is present for 415 findings and a duration for 177.
- Source section of findings: {'pregnancy': 245, 'carcinogenesis_and_mutagenesis_and_impairment_of_fertility': 234, 'nonclinical_toxicology': 50, 'animal_pharmacology_and_or_toxicology': 26}.

## 5. Spot-check (second-pass LLM adjudication)
- **Sample.** 70 findings, stratified by therapeutic area in proportion to stratum size (each area ≥1), drawn with `random_state=20261210`. Per area: {'cns': 13, 'metabolic_endocrine': 11, 'anti_infective': 10, 'oncology': 10, 'cardiovascular': 9, 'other': 9, 'immunology_inflammation': 8}.
- **Adjudicator.** `claude-sonnet-5` with a different, audit-style prompt (`ADJ_PROMPT`) and a per-field correct/incorrect tool schema. It judges each record against the source quote and passage only. The session model could not be used because it does not accept forced `tool_choice`. Extractor and adjudicator are therefore the same model family, so this check estimates self-consistency under a different prompt. It is not independent human agreement.
- **Agreement per field.** Field rows are computed over findings the adjudicator judged valid.

| field           |   n |   agree |   agreement_rate |
|:----------------|----:|--------:|-----------------:|
| finding_valid   |  70 |      67 |            0.957 |
| species         |  67 |      66 |            0.985 |
| route           |  67 |      49 |            0.731 |
| duration        |  67 |      57 |            0.851 |
| dose_value      |  67 |      63 |            0.94  |
| dose_unit       |  67 |      65 |            0.97  |
| dose_role       |  67 |      58 |            0.866 |
| exposure_margin |  67 |      66 |            0.985 |
| exposure_basis  |  67 |      56 |            0.836 |
| target_organs   |  67 |      51 |            0.761 |

- **Resulting `spot_check_status`:** {'': 485, 'corrected': 44, 'confirmed': 20, 'rejected': 6}.
  - `rejected` = the adjudicator judged the record invalid (3), or a correction was unusable (3). Examples of unusable corrections: the corrected dose is not a number in the quote, or the corrected unit is not a dose unit, e.g. the dose was actually an "N times MRHD on a mg/m2 basis" multiple.
  - Corrections were applied only when the corrected numeric value literally appears in the quote. Categorical and text fields were otherwise taken from the adjudicator.
  - Rejected rows are kept and flagged; filter on `spot_check_status != "rejected"`.
- **Main error modes.**
  - `route`: the extractor fills in "oral" from the wider label context when the quote does not state the route.
  - `target_organs`: effects are listed for no-effect doses, or effects stated for a different dose are attached.
  - `dose_role`: a dose listed only as "doses tested" is labelled effect or no-effect.
  - `exposure_basis`: "based on exposure" is mapped to AUC.
- **Implication.** The 485 unsampled findings probably carry similar error rates: about 6% for `dose_value` and 13% for `dose_role`. These rates are estimated from 67 valid findings, so they are approximate.

## 6. Outputs
- `corpus_passages.csv`, `corpus_sections.csv`, `silver_findings.csv`, `corpus_manifest.csv` — the shared-contract files. `silver_findings.csv` adds one column, `duration_text`, which holds the verbatim duration string that `duration_weeks` is derived from.
- `selection_candidates.csv` — all 289 applications that received an area, with quantitative-sentence counts and selection flags.
- `openfda_query_log.csv` — every API request.
- `spot_check_adjudications.csv` and `spot_check_agreement.csv` — the spot-check records and the per-field agreement table.
- `corpus_build.py` — the full pipeline. `main()` reruns every stage; stages 4–5 need the Claude Science kernel (`host.llm`).

## 7. Limitations
1. **Labels are not reviews.** Repeat-dose toxicity NOAELs, safety pharmacology and study-level detail are mostly absent, and `study_id` is empty throughout. Findings lean towards carcinogenicity and developmental and reproductive toxicity (rat 60%).
2. **Silver, not gold.** The adjudication check is one LLM family checking itself, and only 70 of 555 findings were adjudicated. LLM output is not deterministic, so re-running stages 4–5 will not reproduce the findings exactly. The selection and passage stages are fully deterministic.
3. **Therapeutic-area assignment is class-based and approximate.** Examples: remibrutinib (a BTK inhibitor for urticaria) is assigned to oncology through "Kinase Inhibitor [EPC]"; Lantus (BLA021081) is an insulin product transitioned from an NDA to a BLA in 2020; the "other" area had the smallest qualifying pool (9).
4. **Shared ingredients across applications.** Linagliptin appears in Tradjenta, Jentadueto and Glyxambi, and tadalafil in Cialis and Opsynvi. Their nonclinical text partly overlaps, so benchmark train/test splits should group by ingredient.
5. **Biologics are under-represented.** 8 of 50 applications are BLAs, and they yield few quantitative findings (43), because antibody labels rarely give mg/kg doses with exposure multiples.
6. **Quantitative filter.** The filter is regex-based and the passage splitter is heuristic. Some passages break inside tables flattened into label text.
7. **Script history.** The extraction stage ran once over all candidates with the final prompt. The validation code was then refined (sentence-window repair, the "per" dose-unit form, correction guards) and re-applied deterministically to the stored raw responses, without new LLM calls. The CSVs were written from that kernel state rather than from a single end-to-end `main()` run.
