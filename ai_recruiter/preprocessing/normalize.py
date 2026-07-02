from __future__ import annotations

import re
from datetime import date
from typing import Any

TOKEN_RE = re.compile(r"[a-z0-9\+\#\.-]+")
MULTISPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    lowered = text.lower().replace("/", " ").replace("_", " ")
    cleaned = MULTISPACE_RE.sub(" ", lowered)
    return cleaned.strip()


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(normalize_text(text))


def days_since(date_str: str, reference: date) -> int:
    try:
        year, month, day = map(int, date_str.split("-"))
        observed = date(year, month, day)
        return max((reference - observed).days, 0)
    except Exception:
        return 9999


def normalize_candidate(candidate: dict[str, Any], reference: date) -> dict[str, Any]:
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})
    normalized = dict(candidate)
    normalized["_headline_text"] = normalize_text(profile.get("headline", ""))
    normalized["_summary_text"] = normalize_text(profile.get("summary", ""))
    normalized["_current_title_text"] = normalize_text(profile.get("current_title", ""))
    normalized["_current_industry_text"] = normalize_text(profile.get("current_industry", ""))
    normalized["_last_active_days"] = days_since(signals.get("last_active_date", ""), reference)
    normalized["_signup_age_days"] = days_since(signals.get("signup_date", ""), reference)
    normalized["_candidate_text"] = build_candidate_text(candidate)
    normalized["_token_count"] = len(tokenize(normalized["_candidate_text"]))
    return normalized


def build_candidate_text(candidate: dict[str, Any]) -> str:
    profile = candidate.get("profile", {})
    career_history = candidate.get("career_history", [])
    skills = candidate.get("skills", [])
    certifications = candidate.get("certifications", [])
    sections: list[str] = [
        profile.get("headline", ""),
        profile.get("summary", ""),
        profile.get("current_title", ""),
        profile.get("current_industry", ""),
    ]
    for item in career_history:
        sections.extend(
            [
                item.get("title", ""),
                item.get("industry", ""),
                item.get("description", ""),
            ]
        )
    for skill in skills:
        sections.append(skill.get("name", ""))
    for certification in certifications:
        sections.append(certification.get("name", ""))
    return normalize_text(" ".join(section for section in sections if section))
