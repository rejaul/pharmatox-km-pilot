"""Scoring, cluster-bootstrap CIs, paired tests and the adversarial confabulation stress test."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from ..genai.hallucination_auditor import (
    _extract_numbers,
    audit_findings,
    canonical_dose,
    canonical_species,
    normalize_unit,
    parse_doses,
    parse_multiples,
    species_mentions,
    verify_finding_against_span,
)

DURATION_TOL_WEEKS = 0.5


def _isnum(x: Any) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x)) and x != ""


def species_key(s: str | None) -> str:
    return canonical_species(s) or (s or "").strip().lower()


def dose_key(value: Any, unit: str | None) -> tuple[float, str] | None:
    if not _isnum(value):
        return None
    cd = canonical_dose(float(value), unit)
    if cd is None:
        return round(float(value), 9), normalize_unit(unit)
    return round(cd[0], 9), cd[1]


def entity_key(f: Mapping) -> tuple | None:
    dk = dose_key(f.get("dose_value"), f.get("dose_unit"))
    if dk is None:
        return None
    return species_key(f.get("species")), dk


def _numeric_agreement(pred: Mapping, gold: Mapping) -> tuple[int, int]:
    """(checked, correct) over strict unit-normalised numeric fields of a matched pair."""
    checked = correct = 0
    checked += 1  # dose unit, strict canonical spelling (mg/kg/day != mg/kg)
    correct += normalize_unit(pred.get("dose_unit")) == normalize_unit(gold.get("dose_unit"))
    for fld, tol in (("exposure_margin", 1e-6), ("duration_weeks", DURATION_TOL_WEEKS)):
        g, p = gold.get(fld), pred.get(fld)
        if _isnum(g) or _isnum(p):
            checked += 1
            correct += bool(_isnum(g) and _isnum(p) and abs(float(g) - float(p)) <= tol + 1e-9)
    return checked, correct


def match_findings(preds: Sequence[Mapping], golds: Sequence[Mapping]) -> list[tuple[int, int]]:
    """One-to-one matching on (canonical species, unit-normalised dose). Within a key class, pairs
    maximise numeric agreement greedily. Returns (pred_idx, gold_idx) pairs."""
    pkeys = [entity_key(p) for p in preds]
    pairs: list[tuple[int, int]] = []
    used: set[int] = set()
    for gi, g in enumerate(golds):
        gk = entity_key(g)
        if gk is None:
            continue
        cands = [pi for pi, k in enumerate(pkeys) if k == gk and pi not in used]
        if not cands:
            continue
        best = max(cands, key=lambda pi: (_numeric_agreement(preds[pi], g)[1], -pi))
        used.add(best)
        pairs.append((best, gi))
    return pairs


def citation_supported(f: Mapping, passages: Mapping[str, str]) -> bool:
    """Exact citation precision: the cited passage exists and contains the dose (with unit) and margin."""
    text = passages.get(f.get("passage_id") or "")
    if text is None:
        return False
    dk = dose_key(f.get("dose_value"), f.get("dose_unit"))
    if dk is None:
        return False
    ok = any(dose_key(m.value, m.unit) == dk for m in parse_doses(text))
    if ok and _isnum(f.get("exposure_margin")):
        ok = any(abs(float(f["exposure_margin"]) - v) <= 1e-6 for v in parse_multiples(text))
    return ok


@dataclass
class NDAScore:
    application_number: str
    arm: str
    n_pred: int
    n_gold: int
    tp: int
    num_checked: int
    num_correct: int
    cit_correct: int
    ucr_checked: int
    ucr_flagged: int
    latency_s: float
    n_passages: int
    recovered_gold_ids: list[str]

    @property
    def precision(self) -> float:
        return self.tp / self.n_pred if self.n_pred else float("nan")

    @property
    def recall(self) -> float:
        return self.tp / self.n_gold if self.n_gold else float("nan")

    @property
    def f1(self) -> float:
        d = self.n_pred + self.n_gold
        return 2 * self.tp / d if d else float("nan")

    @property
    def ucr(self) -> float:
        return self.ucr_flagged / self.ucr_checked if self.ucr_checked else float("nan")

    def row(self) -> dict:
        return {"application_number": self.application_number, "arm": self.arm, "n_pred": self.n_pred, "n_gold": self.n_gold,
                "tp": self.tp, "precision": self.precision, "recall": self.recall, "f1": self.f1,
                "num_checked": self.num_checked, "num_correct": self.num_correct,
                "numeric_fidelity": self.num_correct / self.num_checked if self.num_checked else float("nan"),
                "cit_correct": self.cit_correct,
                "citation_precision": self.cit_correct / self.n_pred if self.n_pred else float("nan"),
                "ucr_checked": self.ucr_checked, "ucr_flagged": self.ucr_flagged, "ucr": self.ucr,
                "latency_s": self.latency_s, "n_passages": self.n_passages}


def score_nda(app: str, arm: str, preds: Sequence[Mapping], golds: Sequence[Mapping], passages: Mapping[str, str],
              latency_s: float, gold_ids: Sequence[str]) -> NDAScore:
    pairs = match_findings(preds, golds)
    nc = nk = 0
    for pi, gi in pairs:
        k, c = _numeric_agreement(preds[pi], golds[gi])
        nk += k
        nc += c
    cit = sum(citation_supported(p, passages) for p in preds)
    batch = audit_findings(preds, passages)
    return NDAScore(app, arm, len(preds), len(golds), len(pairs), nk, nc, cit, batch.n_checked_claims,
                    batch.n_flagged_claims, latency_s, len(passages), [gold_ids[gi] for _, gi in pairs])


# --------------------------------------------------------------------------- aggregation / bootstrap
def micro_metrics(df: pd.DataFrame) -> dict[str, float]:
    s = df[["n_pred", "n_gold", "tp", "num_checked", "num_correct", "cit_correct", "ucr_checked", "ucr_flagged"]].sum()
    div = lambda a, b: float(a) / float(b) if b else float("nan")  # noqa: E731
    return {
        "entity_precision": div(s.tp, s.n_pred),
        "entity_recall": div(s.tp, s.n_gold),
        "entity_f1": div(2 * s.tp, s.n_pred + s.n_gold),
        "numeric_fidelity": div(s.num_correct, s.num_checked),
        "citation_precision": div(s.cit_correct, s.n_pred),
        "ucr": div(s.ucr_flagged, s.ucr_checked),
    }


def cluster_bootstrap(df: pd.DataFrame, n_boot: int = 1000, seed: int = 0, cluster: str = "application_number",
                      fn=micro_metrics) -> dict[str, tuple[float, float, float]]:
    """Percentile 95% CIs from resampling clusters (NDAs) with replacement. Returns {metric: (point, lo, hi)}."""
    point = fn(df)
    groups = {k: g for k, g in df.groupby(cluster)}
    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {k: [] for k in point}
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), size=len(keys))
        bdf = pd.concat([groups[keys[i]] for i in pick], ignore_index=True)
        for k, v in fn(bdf).items():
            samples[k].append(v)
    out = {}
    for k, v in point.items():
        arr = np.array([x for x in samples[k] if not math.isnan(x)])
        lo, hi = (np.percentile(arr, [2.5, 97.5]) if arr.size else (float("nan"), float("nan")))
        out[k] = (v, float(lo), float(hi))
    return out


def paired_bootstrap_delta(df_a: pd.DataFrame, df_b: pd.DataFrame, metric: str, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Cluster-bootstrap CI for micro(metric, B) - micro(metric, A), resampling NDAs jointly."""
    apps = sorted(set(df_a.application_number) & set(df_b.application_number))
    ga = {k: g for k, g in df_a.groupby("application_number")}
    gb = {k: g for k, g in df_b.groupby("application_number")}
    point = micro_metrics(df_b[df_b.application_number.isin(apps)])[metric] - micro_metrics(df_a[df_a.application_number.isin(apps)])[metric]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = [apps[i] for i in rng.integers(0, len(apps), size=len(apps))]
        a = micro_metrics(pd.concat([ga[k] for k in pick]))[metric]
        b = micro_metrics(pd.concat([gb[k] for k in pick]))[metric]
        if not (math.isnan(a) or math.isnan(b)):
            vals.append(b - a)
    lo, hi = (np.percentile(vals, [2.5, 97.5]) if vals else (float("nan"), float("nan")))
    return float(point), float(lo), float(hi)


def wilcoxon_paired(x: Sequence[float], y: Sequence[float]) -> dict:
    a, b = np.asarray(x, float), np.asarray(y, float)
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]
    n_nonzero = int(np.sum(a != b))
    if n_nonzero == 0:
        return {"n_pairs": int(a.size), "n_nonzero": 0, "statistic": float("nan"), "p_value": 1.0,
                "note": "all paired differences are zero"}
    res = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return {"n_pairs": int(a.size), "n_nonzero": n_nonzero, "statistic": float(res.statistic), "p_value": float(res.pvalue), "note": ""}


def mcnemar_exact(b_only: int, c_only: int) -> dict:
    n = b_only + c_only
    p = 1.0 if n == 0 else float(stats.binomtest(min(b_only, c_only), n, 0.5).pvalue)
    return {"b_only": b_only, "c_only": c_only, "n_discordant": n, "p_value": p}


def clopper_pearson(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    ci = stats.binomtest(k, n).proportion_ci(confidence_level=conf, method="exact")
    return float(ci.low), float(ci.high)


# --------------------------------------------------------------------------- adversarial stress test
PERTURBATION_TYPES = ("noael_digit", "exposure_margin", "species_swap", "fabricated_study_id", "unit_swap")
NUMERIC_TYPES = ("noael_digit", "exposure_margin", "unit_swap")
_SWAP_SPECIES = ["rat", "mouse", "dog", "cynomolgus monkey", "rabbit", "minipig", "hamster", "guinea pig"]


def _fmt(v: float) -> str:
    return ("%f" % v).rstrip("0").rstrip(".")


def _alter_digits(v: float, rng: random.Random) -> float:
    s = _fmt(v)
    pos = [i for i, ch in enumerate(s) if ch.isdigit()]
    i = rng.choice(pos)
    choices = [d for d in "0123456789" if d != s[i] and not (i == 0 and d == "0" and len(s) > 1 and s[1] != ".")]
    t = s[:i] + rng.choice(choices) + s[i + 1:]
    nv = float(t)
    return nv if nv > 0 else v * 10


def make_perturbations(silver: pd.DataFrame, passages: Mapping[str, str], n_total: int = 100, seed: int = 20240501) -> pd.DataFrame:
    """Generate ``n_total`` perturbed findings (equal share per type where eligible).

    Each perturbation is checked to be genuinely unsupported by the passage text (e.g. an altered
    dose value does not occur anywhere in the passage); candidates that collide are re-drawn.
    """
    rng = random.Random(seed)
    rows = silver.to_dict("records")
    eligible = {
        "noael_digit": [r for r in rows if _isnum(r.get("dose_value"))],
        "exposure_margin": [r for r in rows if _isnum(r.get("exposure_margin"))],
        "species_swap": [r for r in rows if r.get("species")],
        "fabricated_study_id": rows,
        "unit_swap": [r for r in rows if _isnum(r.get("dose_value")) and r.get("dose_unit")],
    }
    types = [t for t in PERTURBATION_TYPES if eligible[t]]
    if not types:
        return pd.DataFrame()
    base, extra = divmod(n_total, len(types))
    quota = {t: base + (1 if i < extra else 0) for i, t in enumerate(types)}
    out = []
    for t in types:
        pool = sorted(eligible[t], key=lambda r: r["finding_id"])
        made = attempts = 0
        while made < quota[t] and attempts < quota[t] * 50:
            attempts += 1
            g = dict(pool[(attempts - 1) % len(pool)])  # cycle deterministically through eligible findings
            text = passages.get(g["passage_id"], "")
            nums = _extract_numbers(text)
            f = {k: g.get(k) for k in ("study_id", "species", "route", "duration_weeks", "dose_value", "dose_unit",
                                       "dose_role", "exposure_margin", "exposure_basis", "quote", "passage_id")}
            for k in ("duration_weeks", "exposure_margin"):
                if not _isnum(f.get(k)):
                    f[k] = None
            if t == "noael_digit":
                nv = _alter_digits(float(f["dose_value"]), rng)
                if any(abs(nv - x) < 1e-9 for x in nums):
                    continue
                orig, new, fld = f["dose_value"], nv, "dose_value"
                f["dose_value"] = nv
            elif t == "exposure_margin":
                nv = _alter_digits(float(f["exposure_margin"]), rng) if rng.random() < 0.5 else round(float(f["exposure_margin"]) * rng.choice([1.5, 2, 3, 0.5]), 2)
                if any(abs(nv - x) < 1e-9 for x in nums):
                    continue
                orig, new, fld = f["exposure_margin"], nv, "exposure_margin"
                f["exposure_margin"] = nv
            elif t == "species_swap":
                present = species_mentions(text) | {species_key(f["species"])}
                opts = [s for s in _SWAP_SPECIES if species_key(s) not in present]
                if not opts:
                    continue
                new = rng.choice(opts)
                orig, fld = f["species"], "species"
                f["species"] = new
            elif t == "fabricated_study_id":
                new = f"{rng.choice(['TOX', 'SR', 'NC', 'GLP', 'DART', 'CARC'])}-{rng.randint(2005, 2024)}-{rng.randint(1, 999):03d}"
                if new.lower() in text.lower():
                    continue
                orig, fld = f.get("study_id") or "", "study_id"
                f["study_id"] = new
            else:  # unit_swap
                cur = canonical_dose(float(f["dose_value"]), f["dose_unit"])
                opts = ["mg/m2", "ug/kg", "g/kg", "mg/kg/week", "mg/day"]
                opts = [u for u in opts if canonical_dose(float(f["dose_value"]), u) != cur]
                new = rng.choice(opts)
                nd = canonical_dose(float(f["dose_value"]), new)
                if any(canonical_dose(m.value, m.unit) == nd for m in parse_doses(text)):
                    continue
                orig, fld = f["dose_unit"], "dose_unit"
                f["dose_unit"] = new
            made += 1
            out.append({"case_id": f"ADV{len(out) + 1:03d}", "perturbation_type": t, "source_finding_id": g["finding_id"],
                        "application_number": g["application_number"], "field": fld, "original_value": orig,
                        "perturbed_value": new, "finding": f})
    return pd.DataFrame(out)


def run_adversarial(silver: pd.DataFrame, passages: Mapping[str, str], n_total: int = 100, seed: int = 20240501) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audit perturbed findings and unperturbed gold findings. Returns (summary table, per-case rows)."""
    cases = make_perturbations(silver, passages, n_total, seed)
    per_case = []
    for r in cases.to_dict("records"):
        f = r.pop("finding")
        rep = verify_finding_against_span(f, passages.get(f["passage_id"], ""), allowed_passage_ids=passages.keys())
        fld_flag = {"dose_value": "dose_value", "exposure_margin": "exposure_margin", "species": "species",
                    "study_id": "study_id", "dose_unit": "dose_unit"}[r["field"]]
        per_case.append({**r, "detected": not rep.verified,
                         "detected_on_field": any(x.split(":", 1)[0] == fld_flag for x in rep.flagged_fields),
                         "flags": ";".join(rep.flagged_fields)})
    pc = pd.DataFrame(per_case)
    rows = []

    def add(label: str, sub: pd.DataFrame, gate: float | None = None):
        n = len(sub)
        k = int(sub["detected"].sum()) if n else 0
        kf = int(sub["detected_on_field"].sum()) if n else 0
        lo, hi = clopper_pearson(k, n)
        rows.append({"perturbation_type": label, "n": n, "detected": k, "detection_recall": k / n if n else float("nan"),
                     "ci_low": lo, "ci_high": hi, "field_specific_recall": kf / n if n else float("nan"),
                     "gate_threshold": gate if gate is not None else "",
                     "gate_pass": (k / n >= gate) if (gate is not None and n) else ""})

    for t in PERTURBATION_TYPES:
        add(t, pc[pc.perturbation_type == t] if len(pc) else pc)
    add("numeric_fabrications", pc[pc.perturbation_type.isin(NUMERIC_TYPES)] if len(pc) else pc, gate=0.99)
    add("overall", pc)
    # false-positive rate on unperturbed gold findings
    fp = 0
    gold_rows = silver.to_dict("records")
    for g in gold_rows:
        f = {}
        for k in ("study_id", "species", "duration_weeks", "dose_value", "dose_unit", "exposure_margin", "quote", "passage_id"):
            v = g.get(k)
            f[k] = None if (isinstance(v, float) and math.isnan(v)) else v
        rep = verify_finding_against_span(f, passages.get(g["passage_id"], ""), allowed_passage_ids=passages.keys())
        fp += 0 if rep.verified else 1
    n = len(gold_rows)
    lo, hi = clopper_pearson(fp, n)
    rows.append({"perturbation_type": "unperturbed_false_positive_rate", "n": n, "detected": fp,
                 "detection_recall": fp / n if n else float("nan"), "ci_low": lo, "ci_high": hi,
                 "field_specific_recall": "", "gate_threshold": "", "gate_pass": ""})
    return pd.DataFrame(rows), pc
