import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from matcher.taxonomy.normalizer import SkillNormalizer

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "config" / "matcher_weights.json"


def load_matcher_config(config_path: Path = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


class HybridMatcher:
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        normalizer: Optional[SkillNormalizer] = None,
    ) -> None:
        self.config = config if config is not None else load_matcher_config()
        self.weights = self.config["weights"]
        self.guardrails = self.config["guardrails"]
        self.model_version = self.config.get("model_version", "hybrid-matcher-v1.0.0-cpu")
        self.normalizer = normalizer if normalizer is not None else SkillNormalizer()

    def _normalize_list(self, skills: Sequence[str]) -> List[str]:
        if not skills:
            return []
        joined = " , ".join(str(s) for s in skills)
        return self.normalizer.extract_skills(joined)["canonical_skills"]

    def _compute_text_cosine(self, resume_text: str, job_text: str) -> float:
        if not resume_text or not resume_text.strip() or not job_text or not job_text.strip():
            return 0.0
        tfidf_cfg = self.config.get("tfidf", {})
        max_ngram = int(tfidf_cfg.get("max_ngram", 2))
        vectorizer = TfidfVectorizer(
            sublinear_tf=tfidf_cfg.get("sublinear_tf", True),
            ngram_range=(1, max_ngram),
            stop_words=tfidf_cfg.get("stop_words", "english"),
        )
        try:
            matrix = vectorizer.fit_transform([resume_text, job_text])
            sim = float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
            return max(0.0, min(1.0, sim))
        except ValueError:
            return 0.0

    def _compute_experience_alignment(self, candidate_exp: float, min_exp: float) -> float:
        if min_exp <= 0:
            return 1.0
        if candidate_exp >= min_exp:
            return 1.0
        return max(0.0, min(1.0, candidate_exp / min_exp))

    def score_pair(self, candidate: Dict[str, Any], job: Dict[str, Any]) -> Dict[str, Any]:
        cand_from_list = set(self._normalize_list(candidate.get("raw_skills", [])))
        cand_from_text = set(
            self.normalizer.extract_skills(candidate.get("resume_text", ""))["canonical_skills"]
        )
        cand_skills = cand_from_list | cand_from_text

        req_skills = sorted(set(self._normalize_list(job.get("required_skills", []))))
        pref_skills = sorted(set(self._normalize_list(job.get("preferred_skills", []))))

        matched_req = sorted(s for s in req_skills if s in cand_skills)
        missing_req = sorted(s for s in req_skills if s not in cand_skills)
        matched_pref = sorted(s for s in pref_skills if s in cand_skills)
        missing_pref = sorted(s for s in pref_skills if s not in cand_skills)

        mandatory_cov = (len(matched_req) / len(req_skills)) if req_skills else 1.0
        preferred_cov = (len(matched_pref) / len(pref_skills)) if pref_skills else 1.0

        job_text = job.get("description") or (
            f"{job.get('title', '')}. Required: {' '.join(req_skills)}. "
            f"Preferred: {' '.join(pref_skills)}."
        )
        text_cosine = self._compute_text_cosine(candidate.get("resume_text", ""), job_text)

        cand_exp = float(candidate.get("years_exp", 0))
        min_exp = float(job.get("min_years_exp", 0))
        exp_align = self._compute_experience_alignment(cand_exp, min_exp)

        w = self.weights
        raw_weighted = (
            w["mandatory_skill_coverage"] * mandatory_cov
            + w["preferred_skill_coverage"] * preferred_cov
            + w["text_similarity_cosine"] * text_cosine
            + w["experience_alignment"] * exp_align
        ) * 100.0

        threshold = float(self.guardrails["min_mandatory_coverage_threshold"])
        cap_value = float(self.guardrails["capped_max_score"])
        cap_applied = bool(req_skills) and (mandatory_cov < threshold)

        final_score = min(raw_weighted, cap_value) if cap_applied else raw_weighted
        final_score = round(max(0.0, min(100.0, final_score)), 2)

        return {
            "candidate_id": candidate.get("candidate_id", ""),
            "job_id": job.get("job_id", ""),
            "score": final_score,
            "matched_required": matched_req,
            "missing_required": missing_req,
            "matched_preferred": matched_pref,
            "missing_preferred": missing_pref,
            "guardrail_cap_applied": cap_applied,
            "model_version": self.model_version,
            "score_breakdown": {
                "mandatory_skill_coverage": round(mandatory_cov, 4),
                "preferred_skill_coverage": round(preferred_cov, 4),
                "text_similarity_cosine": round(text_cosine, 4),
                "experience_alignment": round(exp_align, 4),
                "uncapped_score": round(max(0.0, min(100.0, raw_weighted)), 2),
            },
        }
