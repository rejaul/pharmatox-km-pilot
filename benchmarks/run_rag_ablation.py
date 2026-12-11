"""4-Arm RAG Ablation & 100-Perturbation Adversarial Confabulation Stress Test (CLI).

Example (smoke test on the synthetic fixture with the deterministic mock provider):

    python benchmarks/run_rag_ablation.py \
        --passages tests/fixtures/synthetic_corpus/corpus_passages.csv \
        --sections tests/fixtures/synthetic_corpus/corpus_sections.csv \
        --silver   tests/fixtures/synthetic_corpus/silver_findings.csv \
        --provider mock --embed-backend lsa --out-dir /tmp/ablation_smoke

Real run (local Ollama on the GPU host):

    OLLAMA_BASE_URL=http://localhost:11434 python benchmarks/run_rag_ablation.py \
        --passages data/benchmark/corpus_passages.csv --sections data/benchmark/corpus_sections.csv \
        --silver data/benchmark/silver_findings.csv --provider ollama --model qwen2.5:14b-instruct \
        --out-dir manuscript/results
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pharmtox_km.eval.ablation import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
