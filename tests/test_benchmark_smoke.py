"""Smoke test of the 4-arm ablation on the synthetic fixture with the deterministic mock provider.
Numbers produced here are NOT research results."""
import pandas as pd

from pharmtox_km.eval.ablation import RunConfig, build_parser, run_ablation
from pharmtox_km.eval.corpus import load_corpus
from pharmtox_km.eval.metrics import clopper_pearson, cluster_bootstrap, match_findings, mcnemar_exact, wilcoxon_paired


def test_contract_loader(fixture_paths):
    c = load_corpus(fixture_paths["passages"], fixture_paths["silver"], fixture_paths["sections"])
    assert c.applications == ["NDA900001", "NDA900002", "NDA900003"]
    assert not c.warnings and len(c.silver) == 14
    for r in c.silver.itertuples():  # contract: numeric values literally present in the quote
        assert ("%g" % r.dose_value) in r.quote


def test_matching_is_unit_normalised():
    gold = [{"species": "cynomolgus monkey", "dose_value": 0.5, "dose_unit": "mg/kg"}]
    assert match_findings([{"species": "NHP", "dose_value": 500, "dose_unit": "mcg/kg"}], gold) == [(0, 0)]
    assert match_findings([{"species": "rat", "dose_value": 0.5, "dose_unit": "mg/kg"}], gold) == []
    assert match_findings([{"species": "monkey", "dose_value": 0.5, "dose_unit": "mg/m2"}], gold) == []


def test_stats_helpers():
    lo, hi = clopper_pearson(100, 100)
    assert 0.96 < lo < 0.97 and hi == 1.0
    assert mcnemar_exact(0, 0)["p_value"] == 1.0 and mcnemar_exact(10, 0)["p_value"] < 0.01
    assert wilcoxon_paired([0.1, 0.2], [0.1, 0.2])["p_value"] == 1.0
    df = pd.DataFrame({"application_number": ["a", "b"], "n_pred": [2, 2], "n_gold": [2, 2], "tp": [2, 1], "num_checked": [1, 1],
                       "num_correct": [1, 1], "cit_correct": [2, 2], "ucr_checked": [4, 4], "ucr_flagged": [0, 1]})
    ci = cluster_bootstrap(df, n_boot=200, seed=1)
    assert ci["entity_f1"][0] == 0.75 and ci["entity_f1"][1] <= 0.75 <= ci["entity_f1"][2]


def test_ablation_smoke_and_resume(fixture_paths, tmp_path):
    out = tmp_path / "res"
    cfg = RunConfig(passages=fixture_paths["passages"], silver=fixture_paths["silver"], sections=fixture_paths["sections"],
                    out_dir=str(out), provider="mock", embed_backend="lsa", n_bootstrap=100)
    r1 = run_ablation(cfg, log=lambda *_: None)
    for name in ("table1_ablation.csv", "table2_adversarial.csv", "per_nda_metrics_raw.csv", "run_metadata.csv",
                 "stats_tests.csv", "predictions_raw.csv", "llm_calls.csv", "adversarial_cases.csv", "llm_cache.jsonl",
                 "fig2_ucr_vs_latency.png", "fig_entity_f1_by_arm.png", "fig_adversarial_detection.png", "fig3_precedent_map.png"):
        assert (out / name).exists(), name
    t1 = pd.read_csv(out / "table1_ablation.csv")
    assert list(t1.arm) == ["A", "B", "C", "D"]
    assert t1.entity_f1.between(0, 1).all()
    assert (t1.entity_f1_ci_low <= t1.entity_f1 + 1e-12).all() and (t1.entity_f1 <= t1.entity_f1_ci_high + 1e-12).all()
    assert t1.set_index("arm").loc["D", "ucr"] == 0.0  # drop mode: 0 by construction
    t2 = pd.read_csv(out / "table2_adversarial.csv").set_index("perturbation_type")
    assert t2.loc["overall", "n"] == 100
    assert t2.loc["numeric_fabrications", "detection_recall"] >= 0.99
    meta = dict(pd.read_csv(out / "run_metadata.csv").values)
    assert "MOCK" in meta["note"] and int(meta["n_perturbations_generated"]) == 100
    tests = pd.read_csv(out / "stats_tests.csv")
    assert {"wilcoxon_signed_rank", "mcnemar_exact", "cluster_bootstrap_delta"} <= set(tests.test)
    # resume: second run must be served entirely from the JSONL cache
    r2 = run_ablation(cfg, log=lambda *_: None)
    assert r2["meta"]["cache_misses"] == 0 and r2["meta"]["cache_hits"] > 0
    pd.testing.assert_frame_equal(r1["per_nda"].drop(columns="latency_s"), r2["per_nda"].drop(columns="latency_s"))


def test_limit_ndas_and_cli_parser(fixture_paths, tmp_path):
    args = build_parser().parse_args(["--passages", fixture_paths["passages"], "--silver", fixture_paths["silver"],
                                      "--limit-ndas", "1", "--provider", "mock"])
    assert args.limit_ndas == 1 and args.n_bootstrap == 1000 and args.n_perturbations == 100
    cfg = RunConfig(passages=fixture_paths["passages"], silver=fixture_paths["silver"], out_dir=str(tmp_path / "one"),
                    embed_backend="lsa", limit_ndas=1, n_bootstrap=20, arms="B,D", figures=False)
    res = run_ablation(cfg, log=lambda *_: None)
    assert set(res["per_nda"].application_number) == {"NDA900001"}
    assert set(res["per_nda"].arm) == {"B", "C", "D"}  # D requires C
