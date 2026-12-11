"""Dose-role cue check (auditor v0.2.0)."""
from pharmtox_km.genai.hallucination_auditor import role_supported, verify_finding_against_span

ADMIN_ONLY = "In a dedicated fertility study, male and female rats received afatinib daily by oral administration at doses of 4, 6, or 8 mg/kg."
NO_EFFECT = ("Empagliflozin did not increase the incidence of tumors in female mice dosed at 100, 300, or 1,000 mg/kg/day "
             "(up to 62 times the exposure from a 25 mg clinical dose).")
NEXT_SENT = ("In an embryo-fetal development study, pregnant rabbits were given 4, 10, or 25 mg/kg/day of the drug during "
             "organogenesis. The highest dose caused increased early intrauterine deaths and decreased fetal viability at term.")


def test_role_without_outcome_is_flagged():
    rep = verify_finding_against_span({"dose_value": 4, "dose_unit": "mg/kg", "species": "rat", "dose_role": "no_effect_dose"}, ADMIN_ONLY)
    assert "dose_role:no_effect_dose" in rep.flagged_fields


def test_no_effect_role_supported_by_negation():
    assert role_supported("no_effect_dose", 1000, "mg/kg/day", NO_EFFECT) is True
    assert role_supported("NOAEL", 1000, "mg/kg/day", NO_EFFECT) is True


def test_effect_role_uses_following_sentence():
    assert role_supported("effect_dose", 25, "mg/kg/day", NEXT_SENT) is True
    assert role_supported("effect_dose", 25, "mg/kg/day", NEXT_SENT, window=0) is False


def test_role_check_can_be_disabled_and_unknown_roles_ignored():
    f = {"dose_value": 4, "dose_unit": "mg/kg", "species": "rat", "dose_role": "no_effect_dose"}
    assert verify_finding_against_span(f, ADMIN_ONLY, check_role=False).verified
    assert role_supported("mechanistic", 4, "mg/kg", ADMIN_ONLY) is None
