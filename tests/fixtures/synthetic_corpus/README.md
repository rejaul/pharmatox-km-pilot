# Synthetic fixture corpus (NOT real FDA data)

Hand-written, clearly synthetic label-style text for three fictitious applications
(`NDA900001`-`NDA900003`, brand names `SYNTHETICA-A/B/C`). It exists only to smoke-test the
benchmark loader and the 4-arm pipeline with the deterministic mock provider. Files follow the
shared data contract (`corpus_passages.csv`, `corpus_sections.csv`, `silver_findings.csv`).
No metric computed on this fixture is a research result.

Note: finding `SYNF007` (1.5 mg/kg in monkeys, study SYN-2021-004) is deliberately cited to a passage that does not
name the species, a realistic cross-passage case that the auditor is expected to flag.
