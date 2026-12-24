import json
from pathlib import Path
from matcher.data_gen import generate_dataset

def test_deterministic_seed_42(tmp_path: Path) -> None:
    run1_dir = tmp_path / "run1"
    run2_dir = tmp_path / "run2"

    checksums_1 = generate_dataset(seed=42, output_dir=run1_dir)
    checksums_2 = generate_dataset(seed=42, output_dir=run2_dir)

    assert checksums_1 == checksums_2

    for filename in ["candidates.jsonl", "jobs.jsonl", "outcomes.jsonl"]:
        bytes_1 = (run1_dir / filename).read_bytes()
        bytes_2 = (run2_dir / filename).read_bytes()
        assert bytes_1 == bytes_2, f"Byte mismatch detected in {filename}"

def test_dataset_counts_and_schemas(tmp_path: Path) -> None:
    generate_dataset(seed=42, output_dir=tmp_path)

    candidates = [json.loads(line) for line in (tmp_path / "candidates.jsonl").read_text().splitlines()]
    jobs = [json.loads(line) for line in (tmp_path / "jobs.jsonl").read_text().splitlines()]
    outcomes = [json.loads(line) for line in (tmp_path / "outcomes.jsonl").read_text().splitlines()]

    assert len(candidates) == 300
    assert len(jobs) == 60
    assert len(outcomes) == 1200

    assert set(candidates[0].keys()) == {"candidate_id", "city", "years_exp", "raw_skills", "resume_text"}
    assert set(jobs[0].keys()) == {"job_id", "title", "required_skills", "preferred_skills", "created_at"}
    assert set(outcomes[0].keys()) == {"candidate_id", "job_id", "applied_at", "shortlisted"}

    # Verify realistic messiness & sparse profiles exist
    all_raw_skills = [s for c in candidates for s in c["raw_skills"]]
    assert any(s != s.strip() or s != s.lower() for s in all_raw_skills)
    assert any(c["years_exp"] == 0 for c in candidates)
    assert all(o["shortlisted"] in (0, 1) for o in outcomes)
