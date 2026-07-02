from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ai_recruiter.preprocessing.normalize import normalize_text
from ai_recruiter.preprocessing.ontology import expand_terms, ontology_lookup, title_family


@dataclass
class CandidateProfile:
    candidate_id: str
    years_experience: float
    current_title: str
    title_family: str
    skill_terms: set[str]
    domain_terms: set[str]
    skill_clusters: set[str]
    production_signals: set[str]
    leadership_signals: set[str]
    evaluation_signals: set[str]
    retrieval_signals: set[str]
    research_signals: set[str]
    framework_only_llm: bool
    job_hopper_risk: float
    recsys_or_search_fit: bool
    text: str


def parse_candidate(candidate: dict[str, Any]) -> CandidateProfile:
    profile = candidate.get("profile", {})
    skills = candidate.get("skills", [])
    career_history = candidate.get("career_history", [])
    skill_names = {normalize_text(skill.get("name", "")) for skill in skills if skill.get("name")}
    expanded_skills = expand_terms(skill_names)
    career_text = " ".join(
        normalize_text(" ".join([item.get("title", ""), item.get("industry", ""), item.get("description", "")]))
        for item in career_history
    )
    production_signals = {
        signal
        for signal in {
            "production",
            "deployed",
            "users",
            "real-time",
            "a/b",
            "evaluation",
            "ranking",
            "retrieval",
            "pipeline",
        }
        if signal in career_text
    }
    leadership_signals = {
        signal
        for signal in {"lead", "led", "mentor", "managed", "mentoring", "hiring"}
        if signal in career_text
    }
    evaluation_signals = {
        signal
        for signal in {"ndcg", "mrr", "map", "evaluation", "ab", "a/b", "offline", "benchmark", "metrics", "experiment"}
        if signal in career_text or signal in expanded_skills
    }
    retrieval_signals = {
        signal
        for signal in {
            "retrieval",
            "ranking",
            "reranking",
            "search",
            "recommendation",
            "recommendation systems",
            "embeddings",
            "vector",
            "faiss",
            "weaviate",
            "pinecone",
            "milvus",
            "qdrant",
        }
        if signal in career_text or signal in expanded_skills
    }
    research_signals = {
        signal
        for signal in {
            "research",
            "laboratory",
            "lab",
            "phd",
            "publication",
            "paper",
            "scientist",
        }
        if signal in career_text
    }
    mapped = ontology_lookup(expanded_skills | set(career_text.split()))
    domain_terms = set(mapped.keys())
    avg_tenure_months = sum(item.get("duration_months", 0) for item in career_history) / max(len(career_history), 1)
    has_llm = "llm" in domain_terms or "langchain" in expanded_skills
    has_foundational_retrieval = bool(retrieval_signals or evaluation_signals or {"vector_db", "retrieval", "evaluation"} & domain_terms)
    title_text = normalize_text(profile.get("current_title", ""))
    recsys_or_search_fit = any(token in title_text for token in {"recommendation", "search", "relevance", "retrieval"})
    return CandidateProfile(
        candidate_id=candidate["candidate_id"],
        years_experience=float(profile.get("years_of_experience", 0.0) or 0.0),
        current_title=profile.get("current_title", ""),
        title_family=title_family(profile.get("current_title", "")),
        skill_terms=expanded_skills,
        domain_terms=domain_terms,
        skill_clusters={key for key in mapped.keys() if key in expanded_skills or key in career_text},
        production_signals=production_signals,
        leadership_signals=leadership_signals,
        evaluation_signals=evaluation_signals,
        retrieval_signals=retrieval_signals,
        research_signals=research_signals,
        framework_only_llm=has_llm and not has_foundational_retrieval,
        job_hopper_risk=max(0.0, min(1.0, (18.0 - avg_tenure_months) / 18.0)),
        recsys_or_search_fit=recsys_or_search_fit,
        text=candidate.get("_candidate_text", ""),
    )
