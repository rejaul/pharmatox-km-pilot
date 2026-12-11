"""Intentional hallucination traps: each must be caught deterministically."""
import json

import pytest

from pharmtox_km.genai.hallucination_auditor import (
    apply_auditor_filter, audit_findings, canonical_species, duration_supported, normalize_unit, parse_multiples,
    verify_finding_against_span,
)

ITEMS = json.loads(open("data/benchmark_50nda/sample_gold_annotations.json", encoding="utf-8").read())
MONKEY, RAT = ITEMS[0], ITEMS[1]
MULTI = ("In a 13-week study in Sprague-Dawley rats, the NOAEL was 10 mg/kg/day. "
         "In a 39-week study in cynomolgus monkeys, the NOAEL was 3 mg/kg/day (4 times the MRHD).")


def flags(finding, text):
    return verify_finding_against_span(finding, text).flagged_fields


def test_hallucinated_noael_trap():
    f = dict(MONKEY["gold_finding"], noael_value=0.05)
    assert "noael_value:0.05" in flags(f, MONKEY["source_text"])
    f = dict(RAT["gold_finding"], noael_value=300.0)
    assert "noael_value:300.0" in flags(f, RAT["source_text"])


def test_effect_dose_is_not_accepted_as_noael_value_only_if_absent():
    # 100 mg/kg/day is in the text (as the effect dose), so the *value* is grounded; role errors are out of scope
    f = dict(RAT["gold_finding"], noael_value=100.0)
    assert flags(f, RAT["source_text"]) == []


def test_species_swap_traps():
    f = dict(MONKEY["gold_finding"], species="rat")
    assert "species:rat" in flags(f, MONKEY["source_text"])
    # both species occur in the passage; the quote pins the finding to the monkey sentence
    q = "In a 39-week study in cynomolgus monkeys, the NOAEL was 3 mg/kg/day (4 times the MRHD)."
    ok = {"species": "macaque", "noael_value": 3, "noael_unit": "mg/kg/day", "quote": q, "duration_weeks": 39, "exposure_margin": 4}
    assert flags(ok, MULTI) == []
    assert "species:rat" in flags(dict(ok, species="rat"), MULTI)


def test_species_synonyms():
    for s in ("cynomolgus monkey", "Macaca fascicularis", "NHP", "rhesus macaque"):
        assert canonical_species(s) == "nonhuman primate"
    assert canonical_species("Sprague-Dawley rat") == canonical_species("Wistar") == "rat"
    assert canonical_species("beagle") == "dog" and canonical_species("guinea pig") == "guinea pig"
    assert flags({"species": "NHP"}, MONKEY["source_text"]) == []


def test_fabricated_study_id_trap():
    assert "study_id:TOX-2020-041" in flags(dict(MONKEY["gold_finding"], study_id="TOX-2020-041"), MONKEY["source_text"])
    assert "study_id:GLP-2019-777" in flags(dict(RAT["gold_finding"], study_id="GLP-2019-777"), RAT["source_text"])
    assert flags(dict(MONKEY["gold_finding"], study_id="tox 2020 014"), MONKEY["source_text"]) == []


@pytest.mark.parametrize("bad_unit", ["mg/m2", "µg/kg", "mcg/kg", "g/kg", "mg/kg/week"])
def test_unit_swap_traps(bad_unit):
    f = dict(MONKEY["gold_finding"], noael_unit=bad_unit)
    assert f"noael_unit:{bad_unit}" in flags(f, MONKEY["source_text"])


def test_unit_normalisation_accepts_true_equivalents():
    assert normalize_unit("mg/m²") == normalize_unit("mg/m^2") == "mg/m2"
    assert normalize_unit("µg/kg") == normalize_unit("mcg/kg") == normalize_unit("μg/kg") == "ug/kg"
    assert normalize_unit("mg/kg per day") == normalize_unit("mg/kg/d") == "mg/kg/day"
    # 500 µg/kg == 0.5 mg/kg; mg/kg/day vs mg/kg share the per-body-weight class
    assert flags(dict(MONKEY["gold_finding"], noael_value=500, noael_unit="mcg/kg"), MONKEY["source_text"]) == []
    assert flags(dict(MONKEY["gold_finding"], noael_unit="mg/kg/day"), MONKEY["source_text"]) == []


def test_durations_and_multiples():
    assert duration_supported(13, "a 90-day study") and duration_supported(26, "6-month study")
    assert duration_supported(104, "two-year bioassay") and duration_supported(4, "28-day")
    assert not duration_supported(52, "26-week study")
    assert set(parse_multiples("2.1x; 3-fold; 4 times; 5×; 2 and 7 times; 2- to 5-fold")) >= {2.1, 3, 4, 5, 2, 7}
    assert "exposure_margin:21.0" in flags(dict(MONKEY["gold_finding"], exposure_margin=21.0), MONKEY["source_text"])
    assert "duration_weeks:13" in flags(dict(MONKEY["gold_finding"], duration_weeks=13), MONKEY["source_text"])


def test_quote_and_citation_checks():
    f = dict(MONKEY["gold_finding"], quote="The NOAEL was 5 mg/kg.", passage_id="P9")
    rep = verify_finding_against_span(f, MONKEY["source_text"], allowed_passage_ids=["P0", "P1"])
    assert "quote:not_in_span" in rep.flagged_fields and "citation:P9" in rep.flagged_fields


def test_batch_ucr_and_arm_d_filter():
    passages = {"P0": MONKEY["source_text"], "P1": RAT["source_text"]}
    good = dict(MONKEY["gold_finding"], passage_id="P0")
    bad = dict(RAT["gold_finding"], passage_id="P1", noael_value=3.0, species="dog")
    batch = audit_findings([good, bad], passages)
    assert batch.n_findings == 2 and batch.n_unverified_findings == 1
    assert batch.n_flagged_claims == 2 and 0 < batch.ucr < 1
    assert batch.per_field["species"] == {"checked": 2, "flagged": 1}
    kept, _ = apply_auditor_filter([good, bad], passages, mode="drop")
    assert len(kept) == 1 and kept[0]["audit_status"] == "VERIFIED"
    marked, _ = apply_auditor_filter([good, bad], passages, mode="mark")
    assert [m["audit_status"] for m in marked] == ["VERIFIED", "UNVERIFIED"]
