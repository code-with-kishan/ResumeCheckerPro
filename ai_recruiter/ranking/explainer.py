from __future__ import annotations

from typing import Any

from ai_recruiter.preprocessing.normalize import normalize_text


def _matched_skills(candidate: dict[str, Any]) -> list[str]:
    priority_terms = {
        "python",
        "sql",
        "spark",
        "airflow",
        "retrieval",
        "ranking",
        "rag",
        "fine-tuning llms",
        "milvus",
        "pinecone",
        "weaviate",
        "faiss",
        "bentoml",
        "weights & biases",
        "nlp",
        "databricks",
        "kafka",
    }
    matches: list[str] = []
    for skill in candidate.get("skills", []):
        name = skill.get("name", "")
        if normalize_text(name) in priority_terms:
            matches.append(name)
    return matches[:3]


def build_reasoning(candidate: dict[str, Any], breakdown: dict[str, float], positives: list[str], risks: list[str]) -> str:
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})
    title = profile.get("current_title", "Candidate")
    years = profile.get("years_of_experience", 0)
    skill_text = ", ".join(_matched_skills(candidate))
    response_rate = float(signals.get("recruiter_response_rate", 0.0) or 0.0)
    top_positive = "; ".join(positives[:2]) if positives else "broad profile match"
    concern = risks[0] if risks else "no major blockers beyond normal shortlist trade-offs"
    skill_clause = f"Relevant evidence includes {skill_text}. " if skill_text else ""
    return (
        f"{title} with {years:.1f} years. {skill_clause}Strong on {top_positive}. "
        f"Main concern: {concern}. "
        f"Response rate {response_rate:.2f}; semantic {breakdown['semantic']:.2f}, behavior {breakdown['behavior']:.2f}."
    )


def build_strengths_and_risks(candidate: dict[str, Any], features: dict[str, Any]) -> tuple[list[str], list[str]]:
    strengths: list[str] = []
    risks: list[str] = []
    breakdown = features["breakdown"]
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})
    matched_skills = _matched_skills(candidate)
    if features["semantic_overlap"] >= 4:
        strengths.append(f"{int(features['semantic_overlap'])} aligned AI/search skill clusters")
    if matched_skills:
        strengths.append(f"relevant stack: {', '.join(matched_skills)}")
    if features["production_depth"] > 0.45:
        strengths.append("clear production-shipping evidence in career history")
    if breakdown["behavior"] > 0.65:
        strengths.append(
            f"healthy recruiter responsiveness ({float(signals.get('recruiter_response_rate', 0.0) or 0.0):.2f}) and recent activity"
        )
    if breakdown["availability"] > 0.70:
        strengths.append("availability/location signals are recruiter-friendly")

    if features["title_penalty"] > 0.2:
        risks.append(f"current title '{profile.get('current_title', '')}' looks adjacent to the JD rather than directly ML/search-focused")
    if breakdown["behavior"] < 0.35:
        risks.append(
            f"weak activity or recruiter response signals (response rate {float(signals.get('recruiter_response_rate', 0.0) or 0.0):.2f})"
        )
    if breakdown["availability"] < 0.45:
        risks.append(
            f"notice period or relocation preference may slow conversion ({int(signals.get('notice_period_days', 0) or 0)} days notice)"
        )
    if features["semantic_overlap"] < 2:
        risks.append("limited hard evidence of retrieval/ranking depth")
    return strengths, risks
