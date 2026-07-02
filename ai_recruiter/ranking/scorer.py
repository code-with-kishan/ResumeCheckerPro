from __future__ import annotations

from dataclasses import asdict
from typing import Any

from ai_recruiter.config import ScoreWeights
from ai_recruiter.ranking.candidate_parser import CandidateProfile
from ai_recruiter.ranking.job_parser import JobProfile


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _score_semantic(job: JobProfile, candidate: CandidateProfile, retrieval_score: float) -> tuple[float, float]:
    must_overlap = len(job.must_have_clusters & candidate.domain_terms)
    preferred_overlap = len(job.preferred_clusters & candidate.domain_terms)
    domain_overlap = len((job.must_have_clusters | job.preferred_clusters) & candidate.skill_clusters)
    production_bonus = min(len(candidate.production_signals) / 4.0, 1.0)
    retrieval_bonus = min(len(candidate.retrieval_signals) / 4.0, 1.0)
    evaluation_bonus = min(len(candidate.evaluation_signals) / 3.0, 1.0)
    recsys_bonus = 0.12 if candidate.recsys_or_search_fit else 0.0
    overlap_score = clamp(
        (must_overlap * 0.18)
        + (preferred_overlap * 0.08)
        + (domain_overlap * 0.08)
        + (production_bonus * 0.14)
        + (retrieval_bonus * 0.16)
        + (evaluation_bonus * 0.10)
        + recsys_bonus
    )
    semantic = clamp((retrieval_score * 0.45) + overlap_score)
    return semantic, float(must_overlap + preferred_overlap + domain_overlap)


def _score_experience(job: JobProfile, candidate: CandidateProfile) -> tuple[float, float]:
    target_mid = 7.0
    years_score = 1.0 - min(abs(candidate.years_experience - target_mid) / 8.0, 1.0)
    seniority_bonus = 0.2 if candidate.years_experience >= 5 else 0.0
    title_match = 0.35 if candidate.title_family in {"ai_engineer", "data_engineer", "technical_generalist"} else 0.0
    if candidate.recsys_or_search_fit:
        title_match += 0.12
    production_depth = min(len(candidate.production_signals) / 5.0, 1.0)
    evaluation_depth = min(len(candidate.evaluation_signals) / 3.0, 1.0)
    return clamp(years_score * 0.38 + seniority_bonus + title_match + production_depth * 0.18 + evaluation_depth * 0.14), production_depth


def _score_behavior(candidate: dict[str, Any]) -> float:
    signals = candidate.get("redrob_signals", {})
    recent_activity = 1.0 - min(candidate.get("_last_active_days", 9999) / 180.0, 1.0)
    response_rate = float(signals.get("recruiter_response_rate", 0.0) or 0.0)
    response_speed = 1.0 - min(float(signals.get("avg_response_time_hours", 9999) or 9999.0) / 168.0, 1.0)
    interview_completion = float(signals.get("interview_completion_rate", 0.0) or 0.0)
    recruiter_interest = min(float(signals.get("saved_by_recruiters_30d", 0) or 0) / 8.0, 1.0)
    open_to_work = 1.0 if signals.get("open_to_work_flag") else 0.35
    return clamp(
        recent_activity * 0.18
        + response_rate * 0.30
        + response_speed * 0.12
        + interview_completion * 0.18
        + recruiter_interest * 0.10
        + open_to_work * 0.12
    )


def _score_growth(candidate: dict[str, Any], parsed: CandidateProfile) -> tuple[float, float]:
    history = candidate.get("career_history", [])
    company_size_values = ["1-10", "11-50", "51-200", "201-500", "501-1000", "1001-5000", "5001-10000", "10001+"]
    size_map = {value: index for index, value in enumerate(company_size_values)}
    avg_tenure = sum(item.get("duration_months", 0) for item in history) / max(len(history), 1)
    tenure_score = clamp(avg_tenure / 36.0)
    leadership = min(len(parsed.leadership_signals) / 3.0, 1.0)
    size_growth = 0.0
    if history:
        first = size_map.get(history[-1].get("company_size", ""), 0)
        last = size_map.get(history[0].get("company_size", ""), 0)
        size_growth = clamp((last - first + 2) / 6.0)
    hopper_penalty = parsed.job_hopper_risk * 0.20
    return clamp(tenure_score * 0.45 + leadership * 0.25 + size_growth * 0.30 - hopper_penalty), leadership


def _score_compensation(candidate: dict[str, Any], job: JobProfile, default_min: float, default_max: float) -> float:
    target_min = job.salary_min_lpa if job.salary_min_lpa is not None else default_min
    target_max = job.salary_max_lpa if job.salary_max_lpa is not None else default_max
    salary = candidate.get("redrob_signals", {}).get("expected_salary_range_inr_lpa", {})
    expected_min = float(salary.get("min", target_min))
    expected_max = float(salary.get("max", target_max))
    if expected_min <= target_max and expected_max >= target_min:
        return 1.0
    gap = min(abs(expected_min - target_max), abs(target_min - expected_max))
    return clamp(1.0 - gap / max(target_max, 1.0))


def _score_availability(candidate: dict[str, Any], job: JobProfile) -> float:
    signals = candidate.get("redrob_signals", {})
    profile = candidate.get("profile", {})
    notice_days = int(signals.get("notice_period_days", 90) or 90)
    notice_score = 1.0 - min(notice_days / 120.0, 1.0)
    work_mode = str(signals.get("preferred_work_mode", "flexible"))
    mode_score = 1.0 if work_mode in {"hybrid", "flexible"} else 0.75 if work_mode == "onsite" else 0.55
    city_text = f"{profile.get('location', '')} {profile.get('country', '')}".lower()
    location_score = 1.0 if any(city in city_text for city in {"pune", "noida", "delhi", "bangalore", "bengaluru", "mumbai"}) else 0.75 if signals.get("willing_to_relocate") else 0.35
    verification_score = 0.2 * float(bool(signals.get("verified_email"))) + 0.2 * float(bool(signals.get("verified_phone")))
    return clamp(notice_score * 0.40 + mode_score * 0.20 + location_score * 0.20 + verification_score)


def honeypot_penalty(candidate: dict[str, Any], parsed: CandidateProfile, semantic_overlap: float) -> tuple[float, float]:
    title_penalty = 0.0
    if parsed.title_family == "adjacent_non_fit" and semantic_overlap >= 5:
        title_penalty += 0.28
    if parsed.title_family == "adjacent_non_fit" and len(parsed.production_signals) < 2:
        title_penalty += 0.18
    if candidate.get("_token_count", 0) < 30 and semantic_overlap >= 4:
        title_penalty += 0.12
    if parsed.framework_only_llm:
        title_penalty += 0.20
    if parsed.research_signals and len(parsed.production_signals) < 2:
        title_penalty += 0.22
    if len(parsed.retrieval_signals) == 0 and semantic_overlap >= 4:
        title_penalty += 0.10
    title_penalty += parsed.job_hopper_risk * 0.10
    return min(title_penalty, 0.55), title_penalty


def score_candidate(
    job: JobProfile,
    candidate: dict[str, Any],
    parsed: CandidateProfile,
    retrieval_score: float,
    weights: ScoreWeights,
    default_salary_min: float,
    default_salary_max: float,
) -> dict[str, Any]:
    semantic, semantic_overlap = _score_semantic(job, parsed, retrieval_score)
    experience, production_depth = _score_experience(job, parsed)
    behavior = _score_behavior(candidate)
    growth, leadership = _score_growth(candidate, parsed)
    compensation = _score_compensation(candidate, job, default_salary_min, default_salary_max)
    availability = _score_availability(candidate, job)
    penalty, title_penalty = honeypot_penalty(candidate, parsed, semantic_overlap)

    final = (
        weights.semantic * semantic
        + weights.experience * experience
        + weights.behavior * behavior
        + weights.growth * growth
        + weights.compensation * compensation
        + weights.availability * availability
    )
    final = clamp(final - penalty)

    return {
        "score": final,
        "breakdown": {
            "semantic": semantic,
            "experience": experience,
            "behavior": behavior,
            "growth": growth,
            "compensation": compensation,
            "availability": availability,
        },
        "semantic_overlap": semantic_overlap,
        "production_depth": production_depth,
        "leadership": leadership,
        "title_penalty": title_penalty,
        "retrieval_score": retrieval_score,
        "weights": asdict(weights),
    }
