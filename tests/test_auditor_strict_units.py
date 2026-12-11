"""Regression tests for strict unit grounding (v0.1.1) found on the openFDA label corpus."""
from pharmtox_km.genai.hallucination_auditor import parse_doses, parse_multiples, verify_finding_against_span

MULT = ("Rats and rabbits were exposed to insulin glargine in animal reproduction studies during organogenesis, "
        "respectively 50 times and 10 times the human subcutaneous dosage of 0.2 units/kg/day.")


def test_exposure_multiple_is_not_accepted_as_dose():
    rep = verify_finding_against_span({"dose_value": 50.0, "dose_unit": "mg/kg/day", "species": "rat"}, MULT)
    assert "dose_value:50.0" in rep.flagged_fields


def test_unit_swap_on_bare_number_is_flagged():
    text = "Female rats received 30 at the highest level tested; no tumors were seen."
    rep = verify_finding_against_span({"dose_value": 30.0, "dose_unit": "g/kg", "species": "rat"}, text)
    assert any(f.startswith("dose_unit") for f in rep.flagged_fields)
    lenient = verify_finding_against_span({"dose_value": 30.0, "dose_unit": "g/kg", "species": "rat"}, text,
                                          strict_units=False)
    assert lenient.verified


def test_drug_name_infix_and_per_kg_phrasings_parse():
    t1 = "female rats were treated with 13.8 mg omeprazole/kg/day for one year"
    t2 = "no increases in tumor incidence were found in mice at doses up to 750 mg per kg per day"
    assert any(m.value == 13.8 and m.unit == "mg/kg/day" for m in parse_doses(t1))
    assert any(m.value == 750.0 and m.unit == "mg/kg/day" for m in parse_doses(t2))
    assert verify_finding_against_span({"dose_value": 13.8, "dose_unit": "mg/kg/day", "species": "rat"}, t1).verified
    assert verify_finding_against_span({"dose_value": 750, "dose_unit": "mg per kg per day", "species": "mouse"}, t2).verified


def test_unit_qualifiers_are_normalised():
    t = "decreased fertility in male rats treated for 34 weeks at 25 mg/kg body weight"
    assert verify_finding_against_span({"dose_value": 25, "dose_unit": "mg/kg body weight", "species": "rat"}, t).verified


def test_multiple_phrasings():
    assert 1.0 in parse_multiples("up to 40 mg/kg/day (1 time the MRHD based on body surface area)")
    assert 29.0 in parse_multiples("180 mg/kg/day (29\u2011fold the maximally recommended dose)")
    vals = parse_multiples("exposures of up to approximately 36 (rats) and 0.6 (rabbits) times the exposure in humans")
    assert 36.0 in vals and 0.6 in vals
