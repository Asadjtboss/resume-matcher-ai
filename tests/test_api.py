from fastapi.testclient import TestClient
from matcher.api.main import app

def test_healthz_endpoint():
    with TestClient(app) as client:
        response = client.get("/healthz")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert isinstance(body["model_version"], str)
        assert len(body["model_version"]) > 0

def test_valid_match_request():
    payload = {
        "candidate_resume": "BSCS grad skilled in Python, SQL, FastAPI, Git and REST APIs.",
        "candidate_years_exp": 1.5,
        "job_title": "Junior AI Engineer",
        "required_skills": ["python", "fastapi", "sql", "docker"],
        "preferred_skills": ["pytest", "redis"],
    }
    with TestClient(app) as client:
        response = client.post("/api/v1/match", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert set(data.keys()) == {
            "score",
            "matched_required",
            "missing_required",
            "model_version",
            "latency_ms",
            "request_id",
        }
        assert 0.0 <= data["score"] <= 100.0
        assert data["matched_required"] == ["fastapi", "python", "sql"]
        assert data["missing_required"] == ["docker"]
        assert data["request_id"].startswith("req_")
        assert data["latency_ms"] >= 0.0

def test_reject_oversized_skills_list_with_422():
    payload = {
        "candidate_resume": "Experienced Python developer.",
        "candidate_years_exp": 2.0,
        "job_title": "Backend Developer",
        "required_skills": ["python"] * 101,
        "preferred_skills": [],
    }
    with TestClient(app) as client:
        response = client.post("/api/v1/match", json=payload)
        assert response.status_code == 422

def test_reject_oversized_resume_over_50kb_with_422():
    oversized_text = "Python FastAPI " * 4000  # > 50KB
    payload = {
        "candidate_resume": oversized_text,
        "candidate_years_exp": 3.0,
        "job_title": "Senior Engineer",
        "required_skills": ["python"],
        "preferred_skills": [],
    }
    with TestClient(app) as client:
        response = client.post("/api/v1/match", json=payload)
        assert response.status_code == 422

def test_reject_invalid_payload_types_and_negative_exp_with_422():
    payload = {
        "candidate_resume": "",
        "candidate_years_exp": -2.0,
        "job_title": "",
        "required_skills": "not-a-list",
    }
    with TestClient(app) as client:
        response = client.post("/api/v1/match", json=payload)
        assert response.status_code == 422
