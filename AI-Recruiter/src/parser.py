"""Candidate loading and text extraction utilities."""

import json
from pathlib import Path
from typing import Dict, Iterable, Any


def load_candidates(candidates_path: Path) -> Iterable[Dict[str, Any]]:
    """Stream candidates from a JSONL file without loading the full dataset in memory."""
    with open(candidates_path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def candidate_text(candidate: Dict[str, Any]) -> str:
    """Build a searchable text blob from profile, career history, and skills."""
    profile = candidate["profile"]
    parts = [
        profile.get("current_title", ""),
        profile.get("headline", ""),
        profile.get("summary", ""),
        profile.get("current_industry", ""),
        profile.get("current_company", ""),
    ]

    for job in candidate.get("career_history", []):
        parts.extend([
            job.get("title", ""),
            job.get("company", ""),
            job.get("industry", ""),
            job.get("description", ""),
        ])

    parts.extend(skill.get("name", "") for skill in candidate.get("skills", []))
    return " ".join(parts)
