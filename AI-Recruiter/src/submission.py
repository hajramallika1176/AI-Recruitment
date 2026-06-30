"""CSV submission writer."""

import csv
from pathlib import Path
from typing import Sequence, Tuple, Dict, Any

from .scoring import build_reasoning

RankedRow = Tuple[float, str, Dict[str, Any], Dict[str, Any]]


def write_submission(rows: Sequence[RankedRow], output_path: Path) -> None:
    """Write ranked candidates in the required challenge submission format."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank, (raw_score, candidate_id, candidate, score_parts) in enumerate(rows, start=1):
            normalized_score = raw_score / 200.0
            writer.writerow([
                candidate_id,
                rank,
                f"{normalized_score:.9f}",
                build_reasoning(candidate, score_parts),
            ])
