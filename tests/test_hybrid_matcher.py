from matcher.ranking.benchmark import run_benchmark
from matcher.ranking.hybrid_matcher import HybridMatcher, load_matcher_config


def test_config_loads_without_magic_numbers():
    cfg = load_matcher_config()
    weights = cfg["weights"]
    assert abs(sum(weights.values()) - 1.0) < 1e-6
    assert cfg["guardrails"]["min_mandatory_coverage_threshold"] == 0.50
    assert cfg["guardrails"]["capped_max_score"] == 55.0


def test_mandatory_skill_guardrail_cap_enforced():
    matcher = HybridMatcher()
    job = {
        "job_id": "J1",
        "title": "Python Backend Engineer",
        "required_skills": ["python", "fastapi", "postgresql", "docker"],
        "preferred_skills": ["aws", "git"],
        "min_years_exp": 2,
    }
    candidate = {
        "candidate_id": "C1",
        "years_exp": 8,
        "raw_skills": ["Python", "AWS", "Git"],
        "resume_text": (
            "Python Backend Engineer with AWS and Git building scalable backend "
            "services and cloud infrastructure."
        ),
    }
    res = matcher.score_pair(candidate, job)
    assert res["score_breakdown"]["mandatory_skill_coverage"] == 0.25
    assert res["guardrail_cap_applied"] is True
    assert res["score"] <= 55.0
    assert 0.0 <= res["score"] <= 100.0


def test_no_cap_when_mandatory_coverage_meets_threshold():
    matcher = HybridMatcher()
    job = {
        "job_id": "J2",
        "title": "Python FastAPI Developer",
        "required_skills": ["python", "fastapi"],
        "preferred_skills": ["docker"],
        "min_years_exp": 1,
    }
    candidate = {
        "candidate_id": "C2",
        "years_exp": 3,
        "raw_skills": ["Python3", "FastAPI", "Docker"],
        "resume_text": "Python FastAPI Developer deploying Dockerized REST APIs.",
    }
    res = matcher.score_pair(candidate, job)
    assert res["score_breakdown"]["mandatory_skill_coverage"] == 1.0
    assert res["guardrail_cap_applied"] is False
    assert res["score"] > 85.0
    assert res["score"] <= 100.0


def test_score_bounds_zero_and_hundred():
    matcher = HybridMatcher()
    job = {
        "job_id": "J3",
        "title": "Rust Systems Engineer",
        "required_skills": ["rust", "linux"],
        "preferred_skills": ["docker"],
        "min_years_exp": 3,
    }
    zero_cand = {
        "candidate_id": "C0",
        "years_exp": 0,
        "raw_skills": [],
        "resume_text": "",
    }
    res = matcher.score_pair(zero_cand, job)
    assert res["score"] == 0.0
    assert set(res.keys()) >= {
        "score",
        "matched_required",
        "missing_required",
        "score_breakdown",
    }


def test_hybrid_beats_keyword_baseline_on_golden_eval():
    results = run_benchmark()
    assert results["hybrid"]["NDCG@10"] >= results["baseline"]["NDCG@10"]
    assert results["hybrid"]["Precision@5"] >= results["baseline"]["Precision@5"]
