from __future__ import annotations

from dataclasses import dataclass, field

from ai_recruiter.preprocessing.normalize import normalize_text, tokenize
from ai_recruiter.preprocessing.ontology import SKILL_ONTOLOGY, expand_terms


@dataclass
class JobProfile:
    title: str
    raw_text: str
    normalized_text: str
    must_have: set[str] = field(default_factory=set)
    preferred: set[str] = field(default_factory=set)
    must_have_clusters: set[str] = field(default_factory=set)
    preferred_clusters: set[str] = field(default_factory=set)
    responsibilities: set[str] = field(default_factory=set)
    seniority: str = "senior"
    domain: str = "ai recruiting"
    location: str = "pune/noida"
    work_mode: str = "hybrid"
    salary_min_lpa: float | None = None
    salary_max_lpa: float | None = None


def parse_job_description(
    text: str,
    title: str = "Senior AI Engineer — Founding Team",
    salary_min_lpa: float | None = None,
    salary_max_lpa: float | None = None,
    location: str | None = None,
    preferred_work_mode: str | None = None,
) -> JobProfile:
    normalized = normalize_text(text)
    tokens = set(tokenize(normalized))
    must_have: set[str] = set()
    preferred: set[str] = set()
    must_clusters: set[str] = set()
    preferred_clusters: set[str] = set()
    responsibilities: set[str] = set()

    for canonical, variants in SKILL_ONTOLOGY.items():
        variant_tokens = {normalize_text(v) for v in variants | {canonical}}
        if variant_tokens & set(normalized.split()):
            must_have.add(canonical)
            must_clusters.add(canonical)
        elif any(variant in normalized for variant in variant_tokens):
            preferred.add(canonical)
            preferred_clusters.add(canonical)

    strong_requirements = [
        "production experience with embeddings-based retrieval systems",
        "vector databases or hybrid search infrastructure",
        "strong python",
        "evaluation frameworks for ranking systems",
    ]
    for phrase in strong_requirements:
        if phrase in normalized:
            responsibilities.add(phrase)

    if "learning-to-rank" in normalized or "learning to rank" in normalized:
        preferred.add("retrieval")
    if "fine-tuning" in normalized or "lora" in normalized:
        preferred.add("llm")
    if "offline benchmarks" in normalized or "a/b testing" in normalized:
        must_have.add("evaluation")
    if "product-engineering" in normalized or "shipper" in normalized:
        responsibilities.add("product shipping")
    if "mentoring" in normalized:
        responsibilities.add("mentorship")

    return JobProfile(
        title=title,
        raw_text=text,
        normalized_text=normalized,
        must_have=expand_terms(must_have),
        preferred=expand_terms(preferred),
        must_have_clusters=must_clusters,
        preferred_clusters=preferred_clusters,
        responsibilities=responsibilities,
        seniority="senior",
        domain="ai recruiting",
        location=location or "Pune / Noida",
        work_mode=preferred_work_mode or "hybrid",
        salary_min_lpa=salary_min_lpa,
        salary_max_lpa=salary_max_lpa,
    )
