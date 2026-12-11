"""Loader + validator for the shared benchmark data contract.

``corpus_passages.csv``  doc_id, application_number, brand_name, generic_name, therapeutic_area, set_id, spl_id,
                         effective_time, section_field, passage_id, passage_index, char_start, char_end, text
``corpus_sections.csv``  doc_id, application_number, section_field, full_text
``silver_findings.csv``  finding_id, application_number, doc_id, passage_id, study_id, species, species_text, route,
                         duration_weeks, dose_value, dose_unit, dose_role, exposure_margin, exposure_basis,
                         target_organs (JSON list), quote, quote_start, quote_end, annotation_method, spot_check_status
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

PASSAGE_COLUMNS = ["doc_id", "application_number", "brand_name", "generic_name", "therapeutic_area", "set_id", "spl_id",
                   "effective_time", "section_field", "passage_id", "passage_index", "char_start", "char_end", "text"]
SECTION_COLUMNS = ["doc_id", "application_number", "section_field", "full_text"]
SILVER_COLUMNS = ["finding_id", "application_number", "doc_id", "passage_id", "study_id", "species", "species_text", "route",
                  "duration_weeks", "dose_value", "dose_unit", "dose_role", "exposure_margin", "exposure_basis",
                  "target_organs", "quote", "quote_start", "quote_end", "annotation_method", "spot_check_status"]
DOSE_ROLES = {"NOAEL", "LOAEL", "effect_dose", "no_effect_dose"}
_STR_COLS = {"doc_id", "application_number", "brand_name", "generic_name", "therapeutic_area", "set_id", "spl_id",
             "effective_time", "section_field", "passage_id", "text", "full_text", "finding_id", "study_id", "species",
             "species_text", "route", "dose_unit", "dose_role", "exposure_basis", "target_organs", "quote",
             "annotation_method", "spot_check_status"}


def _read(path: Path, required: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={c: str for c in _STR_COLS}, keep_default_na=False, na_values={})
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")
    return df


def _num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.replace({"": None}), errors="coerce")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class BenchmarkCorpus:
    passages: pd.DataFrame
    silver: pd.DataFrame
    sections: pd.DataFrame | None = None
    paths: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def applications(self) -> list[str]:
        return sorted(self.passages["application_number"].unique())

    def passage_text(self) -> dict[str, str]:
        return dict(zip(self.passages["passage_id"], self.passages["text"]))

    def passages_for(self, app: str) -> pd.DataFrame:
        return self.passages[self.passages["application_number"] == app]

    def gold_for(self, app: str) -> pd.DataFrame:
        return self.silver[self.silver["application_number"] == app]

    def limit(self, n: int | None) -> "BenchmarkCorpus":
        if not n:
            return self
        keep = set(self.applications[:n])
        return BenchmarkCorpus(self.passages[self.passages.application_number.isin(keep)].reset_index(drop=True),
                               self.silver[self.silver.application_number.isin(keep)].reset_index(drop=True),
                               None if self.sections is None else self.sections[self.sections.application_number.isin(keep)],
                               self.paths, self.warnings)


def load_corpus(passages_csv: str | Path, silver_csv: str | Path, sections_csv: str | Path | None = None,
                include_rejected: bool = False, strict: bool = True) -> BenchmarkCorpus:
    """Load and validate the contract files. ``strict`` raises on offset/quote violations, else records warnings."""
    passages_csv, silver_csv = Path(passages_csv), Path(silver_csv)
    p = _read(passages_csv, PASSAGE_COLUMNS)
    g = _read(silver_csv, SILVER_COLUMNS)
    s = _read(Path(sections_csv), SECTION_COLUMNS) if sections_csv else None
    for c in ("passage_index", "char_start", "char_end"):
        p[c] = _num(p[c]).astype("Int64")
    for c in ("duration_weeks", "dose_value", "exposure_margin"):
        g[c] = _num(g[c])
    for c in ("quote_start", "quote_end"):
        g[c] = _num(g[c]).astype("Int64")
    problems: list[str] = []
    if p["passage_id"].duplicated().any():
        problems.append(f"duplicate passage_id: {p.loc[p.passage_id.duplicated(), 'passage_id'].tolist()[:5]}")
    if s is not None:
        full = dict(zip(s["doc_id"], s["full_text"]))
        for r in p.itertuples():
            ft = full.get(r.doc_id)
            if ft is None:
                problems.append(f"{r.passage_id}: doc_id not in sections")
            elif ft[int(r.char_start):int(r.char_end)] != r.text:
                problems.append(f"{r.passage_id}: text != full_text[char_start:char_end]")
    ptext = dict(zip(p["passage_id"], p["text"]))
    for r in g.itertuples():
        t = ptext.get(r.passage_id)
        if t is None:
            problems.append(f"{r.finding_id}: passage_id {r.passage_id} not in passages")
            continue
        if pd.notna(r.quote_start) and t[int(r.quote_start):int(r.quote_end)] != r.quote:
            problems.append(f"{r.finding_id}: quote != passage[quote_start:quote_end]")
        if r.dose_role not in DOSE_ROLES:
            problems.append(f"{r.finding_id}: dose_role {r.dose_role!r} not in {sorted(DOSE_ROLES)}")
        try:
            json.loads(r.target_organs or "[]")
        except json.JSONDecodeError:
            problems.append(f"{r.finding_id}: target_organs is not a JSON list")
    if problems and strict:
        raise ValueError("data contract violations:\n  " + "\n  ".join(problems[:50]))
    if not include_rejected:
        g = g[g["spot_check_status"].str.lower() != "rejected"].reset_index(drop=True)
    paths = {"passages": str(passages_csv), "silver": str(silver_csv), "sections": str(sections_csv or "")}
    return BenchmarkCorpus(p.reset_index(drop=True), g, s, paths, problems)
