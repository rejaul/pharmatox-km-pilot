"""4-arm RAG ablation + adversarial confabulation stress test.

Arms
----
A  vanilla dense-only retrieval (no TOI expansion)            + free-text JSON extraction
B  TOI-expanded hybrid BM25 + dense (RRF)                     + free-text JSON extraction
C  TOI-expanded hybrid BM25 + dense (RRF)                     + schema-constrained extraction
D  Arm C output passed through the deterministic hallucination auditor (UNVERIFIED dropped or marked)

Extraction is one LLM call per retrieved passage. Calls are cached in a JSONL file keyed by
(generation mode, provider, model, passage_id, prompt hash), so an interrupted run restarts
where it stopped and arms that share an identical prompt (A/B on the same passage) share a call.
Arm D reuses Arm C's generations (no additional LLM calls).

Note on UCR for Arm D: with ``--arm-d-mode drop`` the reported UCR of Arm D is computed on the
auditor-filtered output with the same auditor, so it is 0 by construction; the informative
quantities are Arm D's entity recall/F1 cost and the auditor's adversarial detection recall.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .. import __version__
from ..genai.extractor import (
    PROMPT_VERSION,
    ExtractionResult,
    Extractor,
    build_prompt,
    get_provider,
    prompt_hash,
)
from ..genai.hallucination_auditor import apply_auditor_filter
from ..genai.toi_rag import DenseRetriever, HybridTOIRetriever, get_dense_backend
from .corpus import BenchmarkCorpus, load_corpus, sha256_file
from .metrics import (
    cluster_bootstrap,
    mcnemar_exact,
    paired_bootstrap_delta,
    run_adversarial,
    score_nda,
    wilcoxon_paired,
)

ARMS = {
    "A": {"label": "A: Vanilla dense RAG", "retrieval": "dense", "mode": "free", "audit": False},
    "B": {"label": "B: TOI hybrid RAG", "retrieval": "hybrid", "mode": "free", "audit": False},
    "C": {"label": "C: TOI-RAG + schema", "retrieval": "hybrid", "mode": "schema", "audit": False},
    "D": {"label": "D: TOI-RAG + schema + auditor", "retrieval": "hybrid", "mode": "schema", "audit": True},
}
DEFAULT_QUERIES = [
    "repeat-dose toxicity NOAEL target organ findings",
    "carcinogenicity study tumors dose exposure margin MRHD",
    "embryo-fetal developmental and reproductive toxicity fertility dose",
    "liver kidney thyroid heart toxicity species dose mg/kg",
]


# --------------------------------------------------------------------------- cache
class GenerationCache:
    def __init__(self, path: Path):
        self.path = path
        self.records: dict[str, dict] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # tolerate a truncated last line from an interrupted run
                    self.records[rec["key"]] = rec
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(mode: str, provider: str, model: str, passage_id: str, phash: str) -> str:
        return f"{mode}|{provider}|{model}|{passage_id}|{phash}"

    def get(self, key: str) -> dict | None:
        rec = self.records.get(key)
        if rec is not None and not rec.get("result", {}).get("error"):
            self.hits += 1
            return rec
        return None

    def put(self, key: str, rec: dict) -> None:
        self.misses += 1
        rec = {"key": key, **rec}
        self.records[key] = rec
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())


# --------------------------------------------------------------------------- runner
@dataclass
class RunConfig:
    passages: str
    silver: str
    sections: str | None = None
    out_dir: str = "manuscript/results"
    provider: str = "mock"
    model: str | None = None
    ollama_url: str | None = None
    embed_backend: str = "auto"
    embed_model: str | None = None
    arms: str = "A,B,C,D"
    top_k: int = 4
    limit_ndas: int | None = None
    n_bootstrap: int = 1000
    n_perturbations: int = 100
    seed: int = 20240501
    cache: str | None = None
    arm_d_mode: str = "drop"
    figures: bool = True
    include_rejected: bool = False
    queries: list[str] | None = None


def _provider(cfg: RunConfig):
    if cfg.provider == "ollama":
        kw: dict[str, Any] = {}
        if cfg.model:
            kw["model"] = cfg.model
        if cfg.ollama_url:
            kw["base_url"] = cfg.ollama_url
        return get_provider("ollama", **kw)
    return get_provider("mock")


def retrieve_for_nda(retriever, app: str, queries: list[str], k: int) -> tuple[list[str], float]:
    t0 = time.perf_counter()
    ordered: list[str] = []
    for q in queries:
        for h in retriever.search(q, k=k, application_number=app):
            if h.passage_id not in ordered:
                ordered.append(h.passage_id)
    return ordered, time.perf_counter() - t0


def run_ablation(cfg: RunConfig, log=print) -> dict[str, Any]:
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    corpus: BenchmarkCorpus = load_corpus(cfg.passages, cfg.silver, cfg.sections, include_rejected=cfg.include_rejected).limit(cfg.limit_ndas)
    arms = [a.strip().upper() for a in cfg.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ARMS:
            raise ValueError(f"unknown arm {a}")
    if "D" in arms and "C" not in arms:
        arms = sorted(set(arms) | {"C"})
    queries = cfg.queries or DEFAULT_QUERIES
    provider = _provider(cfg)
    cache = GenerationCache(Path(cfg.cache) if cfg.cache else out / "llm_cache.jsonl")
    ptext = corpus.passage_text()
    records = corpus.passages.to_dict("records")

    backend = get_dense_backend(cfg.embed_backend, model=cfg.embed_model, base_url=cfg.ollama_url,
                                cache_path=out / "embedding_cache.jsonl")
    log(f"[setup] {len(corpus.applications)} NDAs, {len(records)} passages, {len(corpus.silver)} gold findings; "
        f"provider={provider.name}:{provider.model}; dense backend={backend.name}")
    t0 = time.perf_counter()
    dense = DenseRetriever(backend).fit(records) if "A" in arms else None
    hybrid = HybridTOIRetriever(backend).fit(records) if any(ARMS[a]["retrieval"] == "hybrid" for a in arms) else None
    index_time = time.perf_counter() - t0

    calls_log: list[dict] = []
    pred_rows: list[dict] = []
    scores = []
    extractor_free = Extractor(provider, mode="free")
    extractor_schema = Extractor(provider, mode="schema")

    def generate(arm: str, mode: str, pid: str) -> tuple[ExtractionResult, bool]:
        system, user, schema = build_prompt([{"passage_id": pid, "text": ptext[pid]}], mode)
        ph = prompt_hash(system, user, schema)
        key = GenerationCache.key(mode, provider.name, provider.model, pid, ph)
        rec = cache.get(key)
        if rec is not None:
            return ExtractionResult.from_record(rec["result"]), True
        ex = (extractor_free if mode == "free" else extractor_schema).extract([{"passage_id": pid, "text": ptext[pid]}])
        cache.put(key, {"arm": arm, "passage_id": pid, "mode": mode, "provider": provider.name, "model": provider.model,
                        "prompt_version": PROMPT_VERSION, "created_utc": datetime.now(timezone.utc).isoformat(),
                        "result": ex.to_record()})
        return ex, False

    gold_by_app = {app: corpus.gold_for(app) for app in corpus.applications}
    for i, app in enumerate(corpus.applications, start=1):
        golds_df = gold_by_app[app]
        golds = golds_df.to_dict("records")
        gold_ids = golds_df["finding_id"].tolist()
        retrieved = {}
        if dense is not None:
            retrieved["dense"] = retrieve_for_nda(dense, app, queries, cfg.top_k)
        if hybrid is not None:
            retrieved["hybrid"] = retrieve_for_nda(hybrid, app, queries, cfg.top_k)
        c_outputs: list[dict] | None = None
        c_latency = 0.0
        for arm in arms:
            spec = ARMS[arm]
            pids, r_time = retrieved[spec["retrieval"]]
            passages = {pid: ptext[pid] for pid in pids}
            latency = r_time
            if arm == "D":
                t_a = time.perf_counter()
                preds, _ = apply_auditor_filter(c_outputs or [], passages, mode=cfg.arm_d_mode)
                latency = c_latency + (time.perf_counter() - t_a)
            else:
                preds = []
                for pid in pids:
                    ex, cached = generate(arm, spec["mode"], pid)
                    latency += ex.latency_s
                    calls_log.append({"application_number": app, "arm": arm, "passage_id": pid, "mode": spec["mode"],
                                      "provider": provider.name, "model": provider.model, "latency_s": ex.latency_s,
                                      "cached": cached, "parse_ok": ex.parse_ok, "n_findings": len(ex.findings),
                                      "n_invalid": ex.n_invalid, "error": ex.error})
                    for f in ex.findings:
                        d = f.model_dump()
                        if d["passage_id"] not in passages:  # model cited a passage it was not given
                            d["cited_unknown_passage"] = True
                        preds.append(d)
                if arm == "C":
                    c_outputs, c_latency = preds, latency
            sc = score_nda(app, arm, preds, golds, passages, latency, gold_ids)
            scores.append(sc)
            for d in preds:
                pred_rows.append({"application_number": app, "arm": arm, **{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in d.items()}})
        log(f"[{i}/{len(corpus.applications)}] {app}: " + ", ".join(f"{s.arm} F1={s.f1:.3f}" for s in scores if s.application_number == app))

    per_nda = pd.DataFrame([s.row() for s in scores])
    per_nda["recovered_gold_ids"] = [";".join(s.recovered_gold_ids) for s in scores]
    per_nda.to_csv(out / "per_nda_metrics_raw.csv", index=False)
    pd.DataFrame(pred_rows).to_csv(out / "predictions_raw.csv", index=False)
    calls = pd.DataFrame(calls_log)
    calls.to_csv(out / "llm_calls.csv", index=False)

    # ---- Table 1
    t1_rows = []
    for arm in arms:
        sub = per_nda[per_nda.arm == arm]
        ci = cluster_bootstrap(sub, n_boot=cfg.n_bootstrap, seed=cfg.seed)  # same resamples for every arm
        row = {"arm": arm, "arm_label": ARMS[arm]["label"], "provider": provider.name, "model": provider.model,
               "n_ndas": int(sub.application_number.nunique()), "n_gold": int(sub.n_gold.sum()), "n_pred": int(sub.n_pred.sum()),
               "tp": int(sub.tp.sum())}
        for m, (pt, lo, hi) in ci.items():
            row[m], row[f"{m}_ci_low"], row[f"{m}_ci_high"] = pt, lo, hi
        row["median_latency_s_per_nda"] = float(sub.latency_s.median())
        row["mean_latency_s_per_nda"] = float(sub.latency_s.mean())
        if len(calls) and arm != "D":
            ca = calls[calls.arm == arm]
            row["llm_calls"] = int(len(ca))
            row["llm_calls_from_cache"] = int(ca.cached.sum())
            row["parse_failures"] = int((~ca.parse_ok).sum())
        else:
            row["llm_calls"] = 0
            row["llm_calls_from_cache"] = 0
            row["parse_failures"] = 0
        t1_rows.append(row)
    table1 = pd.DataFrame(t1_rows)
    table1.to_csv(out / "table1_ablation.csv", index=False)

    # ---- paired tests B vs D
    tests = []
    if {"B", "D"} <= set(arms):
        b = per_nda[per_nda.arm == "B"].set_index("application_number").sort_index()
        d = per_nda[per_nda.arm == "D"].set_index("application_number").sort_index()
        for metric in ("f1", "ucr", "citation_precision", "numeric_fidelity"):
            w_ = wilcoxon_paired(b[metric].values, d[metric].values)
            tests.append({"comparison": "B vs D", "test": "wilcoxon_signed_rank", "metric": f"per-NDA {metric}", **w_})
        all_gold = per_nda[per_nda.arm == "B"]["n_gold"].sum()
        rb = {g for s in b["recovered_gold_ids"] for g in s.split(";") if g}
        rd = {g for s in d["recovered_gold_ids"] for g in s.split(";") if g}
        gold_ids_all = set(corpus.silver.finding_id)
        mc = mcnemar_exact(len((rb - rd) & gold_ids_all), len((rd - rb) & gold_ids_all))
        tests.append({"comparison": "B vs D", "test": "mcnemar_exact", "metric": "gold finding recovered",
                      "n_pairs": int(all_gold), "n_nonzero": mc["n_discordant"], "statistic": float(mc["b_only"]),
                      "p_value": mc["p_value"], "note": f"B-only={mc['b_only']}, D-only={mc['c_only']}"})
        for metric in ("entity_f1", "ucr"):
            pt, lo, hi = paired_bootstrap_delta(per_nda[per_nda.arm == "B"], per_nda[per_nda.arm == "D"], metric,
                                                n_boot=cfg.n_bootstrap, seed=cfg.seed)
            tests.append({"comparison": "D minus B", "test": "cluster_bootstrap_delta", "metric": metric, "n_pairs": int(len(b)),
                          "n_nonzero": "", "statistic": pt, "p_value": "", "note": f"95% CI [{lo:.4f}, {hi:.4f}]"})
    pd.DataFrame(tests).to_csv(out / "stats_tests.csv", index=False)

    # ---- Table 2: adversarial stress test (auditor only, provider-independent)
    gold_passages = {pid: ptext[pid] for pid in corpus.silver.passage_id.unique() if pid in ptext}
    table2, cases = run_adversarial(corpus.silver, gold_passages, n_total=cfg.n_perturbations, seed=cfg.seed)
    table2.to_csv(out / "table2_adversarial.csv", index=False)
    cases.to_csv(out / "adversarial_cases.csv", index=False)

    # ---- metadata
    meta = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "package_version": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "provider": provider.name,
        "model": provider.model,
        "ollama_base_url": getattr(provider, "base_url", ""),
        "ollama_options": json.dumps(getattr(provider, "options", {})),
        "constrained_decoding": "Ollama 'format' = JSON schema (arms C/D); none (arms A/B)",
        "prompt_version": PROMPT_VERSION,
        "dense_backend": backend.name,
        "arms": ",".join(arms),
        "arm_d_mode": cfg.arm_d_mode,
        "top_k_per_query": cfg.top_k,
        "queries": json.dumps(queries),
        "rrf_k": 60,
        "n_bootstrap": cfg.n_bootstrap,
        "bootstrap_cluster": "application_number",
        "seed": cfg.seed,
        "n_perturbations_requested": cfg.n_perturbations,
        "n_perturbations_generated": int(len(cases)),
        "n_ndas": len(corpus.applications),
        "limit_ndas": cfg.limit_ndas or "",
        "n_passages": len(records),
        "n_gold_findings": len(corpus.silver),
        "passages_csv": cfg.passages, "passages_sha256": sha256_file(cfg.passages),
        "silver_csv": cfg.silver, "silver_sha256": sha256_file(cfg.silver),
        "sections_csv": cfg.sections or "", "sections_sha256": sha256_file(cfg.sections) if cfg.sections else "",
        "contract_warnings": len(corpus.warnings),
        "cache_file": str(cache.path), "cache_hits": cache.hits, "cache_misses": cache.misses,
        "index_build_s": round(index_time, 3),
        "note": ("MOCK PROVIDER SMOKE TEST - not a research result" if provider.name == "mock" else
                 "UCR of arm D (drop mode) is 0 by construction (same auditor filters and scores)."),
    }
    pd.DataFrame(list(meta.items()), columns=["key", "value"]).to_csv(out / "run_metadata.csv", index=False)

    if cfg.figures:
        make_figures(out, table1, table2, corpus)
    log(f"[done] results in {out}")
    return {"table1": table1, "table2": table2, "per_nda": per_nda, "tests": pd.DataFrame(tests), "meta": meta}


# --------------------------------------------------------------------------- figures
def make_figures(out: Path, table1: pd.DataFrame, table2: pd.DataFrame, corpus: BenchmarkCorpus) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    colors = {"A": "#7f7f7f", "B": "#1f77b4", "C": "#ff7f0e", "D": "#2ca02c"}
    # Fig 2: UCR vs latency
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for r in table1.itertuples():
        y, lo, hi = r.ucr, r.ucr_ci_low, r.ucr_ci_high
        yerr = None if any(map(lambda v: v is None or (isinstance(v, float) and math.isnan(v)), (y, lo, hi))) else [[y - lo], [hi - y]]
        ax.errorbar(r.median_latency_s_per_nda, y, yerr=yerr, fmt="o", ms=8, capsize=4, color=colors.get(r.arm, "k"), label=r.arm_label)
    ax.set_xlabel("Median latency per NDA (s)")
    ax.set_ylabel("Unsupported claim rate (UCR)")
    ax.set_title("UCR vs latency by retrieval arm (95% cluster-bootstrap CI)")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    p = out / "fig2_ucr_vs_latency.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    paths.append(p)
    # Entity F1 by arm
    fig, ax = plt.subplots(figsize=(5.5, 4))
    x = np.arange(len(table1))
    f1 = table1.entity_f1.fillna(0).values
    err = np.vstack([f1 - table1.entity_f1_ci_low.fillna(0).values, table1.entity_f1_ci_high.fillna(0).values - f1])
    ax.bar(x, f1, yerr=np.clip(err, 0, None), capsize=4, color=[colors.get(a, "k") for a in table1.arm])
    ax.set_xticks(x, table1.arm_label, rotation=15, ha="right", fontsize=8)
    ax.set_ylabel("Entity F1")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    p = out / "fig_entity_f1_by_arm.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    paths.append(p)
    # Adversarial recall by type
    t = table2[~table2.perturbation_type.isin(["unperturbed_false_positive_rate"])].copy()
    t = t[t.n > 0]
    if len(t):
        fig, ax = plt.subplots(figsize=(6, 4))
        x = np.arange(len(t))
        rec = t.detection_recall.astype(float).values
        err = np.vstack([rec - t.ci_low.astype(float).values, t.ci_high.astype(float).values - rec])
        ax.bar(x, rec, yerr=np.clip(err, 0, None), capsize=4, color="#2ca02c")
        ax.axhline(0.99, ls="--", color="k", lw=1)
        ax.set_xticks(x, t.perturbation_type, rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("Detection recall (Clopper-Pearson 95% CI)")
        ax.set_ylim(0, 1.05)
        fig.tight_layout()
        p = out / "fig_adversarial_detection.png"
        fig.savefig(p, dpi=200)
        plt.close(fig)
        paths.append(p)
    # Fig 3: cross-NDA precedent map (gold findings: target organ x species)
    rows = []
    for r in corpus.silver.itertuples():
        try:
            organs = json.loads(r.target_organs or "[]")
        except json.JSONDecodeError:
            organs = []
        for o in organs or []:
            rows.append({"organ": str(o).lower(), "species": r.species, "app": r.application_number})
    if rows:
        df = pd.DataFrame(rows).drop_duplicates()
        piv = df.pivot_table(index="organ", columns="species", values="app", aggfunc="nunique", fill_value=0)
        fig, ax = plt.subplots(figsize=(1.2 + 0.9 * piv.shape[1], 1.2 + 0.35 * piv.shape[0]))
        im = ax.imshow(piv.values, cmap="Blues", aspect="auto")
        ax.set_xticks(range(piv.shape[1]), piv.columns, rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(piv.shape[0]), piv.index, fontsize=8)
        for (i, j), v in np.ndenumerate(piv.values):
            if v:
                ax.text(j, i, str(v), ha="center", va="center", fontsize=7)
        fig.colorbar(im, ax=ax, label="# applications")
        ax.set_title("Cross-NDA precedent map: target organ x species")
        fig.tight_layout()
        p = out / "fig3_precedent_map.png"
        fig.savefig(p, dpi=200)
        plt.close(fig)
        paths.append(p)
    return paths


# --------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="run_rag_ablation.py", description="4-arm RAG ablation + adversarial stress test")
    ap.add_argument("--passages", required=True, help="corpus_passages.csv")
    ap.add_argument("--silver", required=True, help="silver_findings.csv")
    ap.add_argument("--sections", default=None, help="corpus_sections.csv (enables offset validation)")
    ap.add_argument("--out-dir", default="manuscript/results")
    ap.add_argument("--provider", choices=["mock", "ollama"], default="mock")
    ap.add_argument("--model", default=None, help="Ollama model (default $PHARMTOX_OLLAMA_MODEL or qwen2.5:14b-instruct)")
    ap.add_argument("--ollama-url", default=None, help="default $OLLAMA_BASE_URL or http://localhost:11434")
    ap.add_argument("--embed-backend", choices=["auto", "lsa", "ollama"], default="auto")
    ap.add_argument("--embed-model", default=None, help="Ollama embedding model (default $PHARMTOX_EMBED_MODEL or nomic-embed-text)")
    ap.add_argument("--arms", default="A,B,C,D")
    ap.add_argument("--top-k", type=int, default=4, help="passages retrieved per query per NDA")
    ap.add_argument("--limit-ndas", type=int, default=None)
    ap.add_argument("--n-bootstrap", type=int, default=1000)
    ap.add_argument("--n-perturbations", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20240501)
    ap.add_argument("--cache", default=None, help="JSONL generation cache (default <out-dir>/llm_cache.jsonl)")
    ap.add_argument("--arm-d-mode", choices=["drop", "mark"], default="drop")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--include-rejected", action="store_true", help="keep spot_check_status=rejected gold rows")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    cfg = RunConfig(passages=a.passages, silver=a.silver, sections=a.sections, out_dir=a.out_dir, provider=a.provider,
                    model=a.model, ollama_url=a.ollama_url, embed_backend=a.embed_backend, embed_model=a.embed_model,
                    arms=a.arms, top_k=a.top_k, limit_ndas=a.limit_ndas, n_bootstrap=a.n_bootstrap,
                    n_perturbations=a.n_perturbations, seed=a.seed, cache=a.cache, arm_d_mode=a.arm_d_mode,
                    figures=not a.no_figures, include_rejected=a.include_rejected)
    run_ablation(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
