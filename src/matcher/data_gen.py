import argparse
import hashlib
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

# Fixed reference epoch so timestamps never drift across runs
BASE_TIMESTAMP = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)

CITIES = [
    "Lahore",
    "Karachi",
    "Islamabad",
    "Rawalpindi",
    "Faisalabad",
    "Peshawar",
    "Multan",
    "Remote",
]

# Canonical skill -> realistic messy variations & aliases
SKILL_VARIANTS: Dict[str, List[str]] = {
    "python": ["Python", "python ", "PYTHON", "Py", "python3"],
    "javascript": ["JavaScript", "javascript", "JS", "js ", "Javascript"],
    "nodejs": ["Node.js", "NodeJS", "node.js", "nodejs ", "Node"],
    "react": ["React", "ReactJS", "react.js", "react "],
    "sql": ["SQL", "sql ", "PostgreSQL", "MySQL", "postgres"],
    "docker": ["Docker", "docker ", "DOCKER", "Containers"],
    "aws": ["AWS", "aws ", "Amazon Web Services", "EC2/S3"],
    "fastapi": ["FastAPI", "fastapi", "Fast Api", "fast-api"],
    "machine_learning": ["Machine Learning", "ML", "machine learning ", "Scikit-Learn"],
    "git": ["Git", "git ", "GitHub", "Version Control"],
    "java": ["Java", "java ", "JAVA", "Spring Boot"],
    "cpp": ["C++", "cpp", "c++ ", "CPP"],
}

CANONICAL_SKILLS = list(SKILL_VARIANTS.keys())

JOB_TEMPLATES = [
    {
        "title": "Junior Python Backend Developer",
        "req": ["python", "sql", "git"],
        "pref": ["fastapi", "docker"],
    },
    {
        "title": "Full Stack Software Engineer",
        "req": ["javascript", "react", "nodejs", "sql"],
        "pref": ["docker", "aws", "git"],
    },
    {
        "title": "Associate Machine Learning Engineer",
        "req": ["python", "machine_learning", "sql"],
        "pref": ["docker", "aws", "fastapi"],
    },
    {
        "title": "Frontend React Developer",
        "req": ["javascript", "react", "git"],
        "pref": ["nodejs", "aws"],
    },
    {
        "title": "Software Engineer (C++ / Systems)",
        "req": ["cpp", "git"],
        "pref": ["python", "docker"],
    },
    {
        "title": "Backend Java Engineer",
        "req": ["java", "sql", "git"],
        "pref": ["docker", "aws"],
    },
]

def _normalize_skill(raw: str) -> str:
    cleaned = raw.strip().lower()
    for canonical, variants in SKILL_VARIANTS.items():
        if cleaned == canonical or cleaned in [v.strip().lower() for v in variants]:
            return canonical
    return cleaned

def _iso_after(days_offset: float) -> str:
    dt = BASE_TIMESTAMP + timedelta(days=days_offset)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")

def generate_candidates(rng: random.Random, count: int = 300) -> List[Dict[str, Any]]:
    candidates = []
    for i in range(1, count + 1):
        cand_id = f"CAND-{i:04d}"
        city = rng.choice(CITIES)

        # ~25% fresh graduates / sparse profiles
        is_fresh_grad = rng.random() < 0.25
        if is_fresh_grad:
            years_exp = 0
            num_skills = rng.randint(1, 3)
        else:
            years_exp = rng.randint(1, 10)
            num_skills = rng.randint(3, 8)

        chosen_canonical = rng.sample(CANONICAL_SKILLS, k=num_skills)
        raw_skills = [rng.choice(SKILL_VARIANTS[s]) for s in chosen_canonical]

        if is_fresh_grad:
            resume_text = (
                f"Recent Computer Science graduate based in {city}. "
                f"Completed academic projects using {', '.join(s.strip() for s in raw_skills)}. "
                f"Seeking entry-level software engineering opportunities."
            )
        else:
            resume_text = (
                f"Software professional in {city} with {years_exp} years of experience. "
                f"Hands-on expertise in {', '.join(s.strip() for s in raw_skills)}. "
                f"Delivered scalable production services and collaborated in agile teams."
            )

        candidates.append(
            {
                "candidate_id": cand_id,
                "city": city,
                "years_exp": years_exp,
                "raw_skills": raw_skills,
                "resume_text": resume_text,
            }
        )
    return candidates

def generate_jobs(rng: random.Random, count: int = 60) -> List[Dict[str, Any]]:
    jobs = []
    for i in range(1, count + 1):
        job_id = f"JOB-{i:03d}"
        template = rng.choice(JOB_TEMPLATES)

        # Inject realistic casing/alias variation into job postings as well
        req_skills = [rng.choice(SKILL_VARIANTS[s]) for s in template["req"]]
        pref_skills = [rng.choice(SKILL_VARIANTS[s]) for s in template["pref"]]

        # Jobs created across the first 150 days of the 6-month (180-day) window
        created_offset = round(rng.uniform(0, 150), 4)

        jobs.append(
            {
                "job_id": job_id,
                "title": template["title"],
                "required_skills": req_skills,
                "preferred_skills": pref_skills,
                "created_at": _iso_after(created_offset),
                "_created_offset": created_offset,
            }
        )
    return jobs

def generate_outcomes(
    rng: random.Random,
    candidates: List[Dict[str, Any]],
    jobs: List[Dict[str, Any]],
    count: int = 1200,
) -> List[Dict[str, Any]]:
    outcomes = []
    seen_pairs = set()

    while len(outcomes) < count:
        cand = rng.choice(candidates)
        job = rng.choice(jobs)
        pair = (cand["candidate_id"], job["job_id"])
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)

        # Application timestamp strictly after job creation, within 180 days (6 months)
        min_day = job["_created_offset"] + 0.05
        max_day = 180.0
        applied_offset = round(rng.uniform(min_day, max_day), 4)

        # Realistic shortlisting probability based on normalized skill overlap + exp
        cand_norm = {_normalize_skill(s) for s in cand["raw_skills"]}
        req_norm = {_normalize_skill(s) for s in job["required_skills"]}
        pref_norm = {_normalize_skill(s) for s in job["preferred_skills"]}

        req_ratio = len(cand_norm & req_norm) / max(len(req_norm), 1)
        pref_ratio = len(cand_norm & pref_norm) / max(len(pref_norm), 1)
        exp_bonus = min(cand["years_exp"] * 0.04, 0.20)

        prob = 0.05 + (0.60 * req_ratio) + (0.15 * pref_ratio) + exp_bonus
        shortlisted = 1 if rng.random() < min(prob, 0.95) else 0

        outcomes.append(
            {
                "candidate_id": cand["candidate_id"],
                "job_id": job["job_id"],
                "applied_at": _iso_after(applied_offset),
                "shortlisted": shortlisted,
            }
        )

    return outcomes

def generate_dataset(seed: int = 42, output_dir: Path = Path("data/synthetic")) -> Dict[str, str]:
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    candidates = generate_candidates(rng, count=300)
    jobs = generate_jobs(rng, count=60)
    outcomes = generate_outcomes(rng, candidates, jobs, count=1200)

    # Strip internal helper key before serialization
    clean_jobs = [{k: v for k, v in j.items() if not k.startswith("_")} for j in jobs]

    datasets = {
        "candidates.jsonl": candidates,
        "jobs.jsonl": clean_jobs,
        "outcomes.jsonl": outcomes,
    }

    checksums: Dict[str, str] = {}
    for filename, records in datasets.items():
        file_path = output_dir / filename
        lines = [json.dumps(rec, sort_keys=True) for rec in records]
        payload = "\n".join(lines) + "\n"
        file_path.write_bytes(payload.encode("utf-8"))
        checksums[filename] = hashlib.sha256(payload.encode("utf-8")).hexdigest()

    return checksums

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic synthetic matching data.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/synthetic"),
        help="Output directory for JSONL files",
    )
    args = parser.parse_args()

    checksums = generate_dataset(seed=args.seed, output_dir=args.output_dir)
    for fname, digest in checksums.items():
        print(f"Generated {args.output_dir / fname} | sha256={digest[:16]}...")

if __name__ == "__main__":
    main()
