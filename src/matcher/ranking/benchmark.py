import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence
from matcher.ranking.hybrid_matcher import HybridMatcher

DEFAULT_EVAL_PATH = Path(__file__).resolve().parents[3] / "eval" / "golden_eval.jsonl"


def keyword_baseline_score(candidate: Dict[str, Any], job: Dict[str, Any]) -> float:
    cand_tokens = {str(s).strip().lower() for s in candidate.get("raw_skills", [])}
    cand_tokens |= set(candidate.get("resume_text", "").lower().replace(",", " ").split())
    job_tokens = {
        str(s).strip().lower()
        for s in (job.get("required_skills", []) + job.get("preferred_skills", []))
    }
    if not job_tokens:
        return 0.0
    return (len(cand_tokens & job_tokens) / len(job_tokens)) * 100.0


def precision_at_k(relevances: Sequence[int], k: int = 5, threshold: int = 2) -> float:
    top_k = list(relevances)[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for rel in top_k if rel >= threshold)
    return hits / len(top_k)


def ndcg_at_k(relevances: Sequence[int], k: int = 10) -> float:
    top_k = list(relevances)[:k]
    if not top_k:
        return 0.0
    dcg = sum((2**rel - 1) / math.log2(idx + 2) for idx, rel in enumerate(top_k))
    ideal = sorted(relevances, reverse=True)[:k]
    idcg = sum((2**rel - 1) / math.log2(idx + 2) for idx, rel in enumerate(ideal))
    return (dcg / idcg) if idcg > 0 else 0.0


def run_benchmark(eval_path: Path = DEFAULT_EVAL_PATH) -> Dict[str, Dict[str, float]]:
    records = [
        json.loads(line)
        for line in eval_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        grouped[rec["job"]["job_id"]].append(rec)

    matcher = HybridMatcher()
    metrics: Dict[str, Dict[str, List[float]]] = {
        "baseline": {"p5": [], "ndcg10": []},
        "hybrid": {"p5": [], "ndcg10": []},
    }

    for _, items in sorted(grouped.items()):
        job = items[0]["job"]

        base_ranked = sorted(
            items,
            key=lambda x: (-keyword_baseline_score(x["candidate"], job), x["candidate"]["candidate_id"]),
        )
        base_rels = [x["relevance"] for x in base_ranked]
        metrics["baseline"]["p5"].append(precision_at_k(base_rels, k=5))
        metrics["baseline"]["ndcg10"].append(ndcg_at_k(base_rels, k=10))

        hyb_ranked = sorted(
            items,
            key=lambda x: (-matcher.score_pair(x["candidate"], job)["score"], x["candidate"]["candidate_id"]),
        )
        hyb_rels = [x["relevance"] for x in hyb_ranked]
        metrics["hybrid"]["p5"].append(precision_at_k(hyb_rels, k=5))
        metrics["hybrid"]["ndcg10"].append(ndcg_at_k(hyb_rels, k=10))

    summary = {}
    for model_name, vals in metrics.items():
        summary[model_name] = {
            "Precision@5": round(sum(vals["p5"]) / len(vals["p5"]), 4),
            "NDCG@10": round(sum(vals["ndcg10"]) / len(vals["ndcg10"]), 4),
        }
    return summary


def main() -> None:
    results = run_benchmark()
    base = results["baseline"]
    hyb = results["hybrid"]
    p5_delta = round(hyb["Precision@5"] - base["Precision@5"], 4)
    ndcg_delta = round(hyb["NDCG@10"] - base["NDCG@10"], 4)

    print("| Ranker | Precision@5 | NDCG@10 |")
    print("| :--- | :---: | :---: |")
    print(f"| Baseline (Raw Keyword Overlap) | {base['Precision@5']:.4f} | {base['NDCG@10']:.4f} |")
    print(f"| Hybrid Matcher (`hybrid-matcher-v1.0.0-cpu`) | **{hyb['Precision@5']:.4f}** | **{hyb['NDCG@10']:.4f}** |")
    print(f"| **Gain (Hybrid vs. Baseline)** | **+{p5_delta:.4f}** | **+{ndcg_delta:.4f}** |")


if __name__ == "__main__":
    main()
