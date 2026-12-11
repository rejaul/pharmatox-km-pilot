# Changelog

## 0.2.0 (2026-12-11)
- Auditor: dose-role cue check (`CHECK_ROLE`, `role_supported()`). A claimed NOAEL or no-effect dose needs a no-effect cue, and a claimed LOAEL or effect dose an effect cue, in the dose's sentence or the one after it. `check_role=False` turns it off. Because the check is on by default, Arm D in drop mode now also drops findings whose role is unsupported. Use `--arm-d-mode mark` to keep them and flag them instead.
- The window was selected on a development half of the benchmark applications and evaluated once on the held-out half: `manuscript/results/auditor_v020/`. Two exposure-margin binding rules were tried and not adopted.
- Tests: `tests/test_auditor_role.py`.

## 0.1.1 (2026-12-10)
- Auditor: strict unit grounding by default (`STRICT_UNITS`). A claimed dose unit must be attached to that number in the cited text, and a number that appears only as an exposure multiple is rejected as a dose. `strict_units=False` gives the 0.1.0 behaviour.
- Auditor: parses doses with a drug-name infix (`13.8 mg omeprazole/kg/day`) and `mg per kg per day`. Normalises unit qualifiers (`mg/kg body weight`, `mg/kg twice weekly`). Multiples accept `1 time`, non-ASCII hyphens (`29‑fold`) and short parentheticals (`36 (rats) and 0.6 (rabbits) times`).
- Tests: `tests/test_auditor_strict_units.py` (5 regression tests drawn from the openFDA label corpus).
- Data: real openFDA label benchmark corpus (`data/benchmark_openfda_labels/`) with silver v1/v2 annotations.
- Manuscript: `manuscript/results/`, `make_figures.py`, `build_paper.py`, `paper2_draft.md`.

## 0.1.0
- Initial implementation of the database, ingestion, TOI-RAG, extractor, auditor, benchmark, API and workbench.
