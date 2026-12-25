import time
import uuid
from contextlib import asynccontextmanager
from typing import List
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field, field_validator
from matcher.ranking.hybrid_matcher import HybridMatcher
from matcher.taxonomy.normalizer import SkillNormalizer

MAX_RESUME_BYTES = 50 * 1024  # 50 KB strict limit
MAX_SKILLS_COUNT = 100

class MatchRequest(BaseModel):
    candidate_resume: str = Field(..., min_length=1, description="Candidate resume text (max 50KB)")
    candidate_years_exp: float = Field(default=0.0, ge=0.0, le=60.0)
    job_title: str = Field(..., min_length=1, max_length=200)
    required_skills: List[str] = Field(..., max_length=MAX_SKILLS_COUNT)
    preferred_skills: List[str] = Field(default_factory=list, max_length=MAX_SKILLS_COUNT)

    @field_validator("candidate_resume")
    @classmethod
    def validate_resume_size(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("candidate_resume cannot be blank")
        if len(value.encode("utf-8")) > MAX_RESUME_BYTES:
            raise ValueError("candidate_resume exceeds maximum allowed size of 50KB")
        return value

class MatchResponse(BaseModel):
    score: float
    matched_required: List[str]
    missing_required: List[str]
    model_version: str
    latency_ms: float
    request_id: str

class HealthResponse(BaseModel):
    status: str
    model_version: str

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load taxonomy normalizer and hybrid matcher once at startup
    normalizer = SkillNormalizer()
    matcher = HybridMatcher(normalizer=normalizer)
    app.state.normalizer = normalizer
    app.state.matcher = matcher
    yield

app = FastAPI(
    title="Resume Matcher AI Service",
    description="Explainable CPU-only candidate-to-job matching API with canonical skill normalization.",
    version="1.0.0",
    lifespan=lifespan,
)

@app.get("/healthz", response_model=HealthResponse, tags=["System"])
def healthz(request: Request) -> HealthResponse:
    matcher: HybridMatcher = request.app.state.matcher
    return HealthResponse(status="ok", model_version=matcher.model_version)

@app.post("/api/v1/match", response_model=MatchResponse, tags=["Matching"])
def match_candidate(payload: MatchRequest, request: Request) -> MatchResponse:
    start_time = time.perf_counter()
    matcher: HybridMatcher = request.app.state.matcher

    candidate_doc = {
        "candidate_id": "api-candidate",
        "years_exp": payload.candidate_years_exp,
        "raw_skills": [],
        "resume_text": payload.candidate_resume,
    }
    job_doc = {
        "job_id": "api-job",
        "title": payload.job_title,
        "required_skills": payload.required_skills,
        "preferred_skills": payload.preferred_skills,
        "min_years_exp": 0,
    }

    result = matcher.score_pair(candidate_doc, job_doc)
    elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
    req_id = f"req_{uuid.uuid4().hex[:6]}"

    return MatchResponse(
        score=result["score"],
        matched_required=result["matched_required"],
        missing_required=result["missing_required"],
        model_version=result["model_version"],
        latency_ms=elapsed_ms,
        request_id=req_id,
    )
