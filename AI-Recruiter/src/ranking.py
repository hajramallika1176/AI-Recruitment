"""Top-N candidate ranking orchestration."""

import heapq
from pathlib import Path
from typing import List, Tuple, Dict, Any

from .parser import load_candidates
from .scoring import score_candidate

RankedRow = Tuple[float, str, Dict[str, Any], Dict[str, Any]]


def rank_candidates(candidates_path: Path, top_n: int = 100) -> List[RankedRow]:
    """Stream all candidates and keep only the best top_n in memory."""
    heap: List[RankedRow] = []

    for candidate in load_candidates(candidates_path):
        raw_score, score_parts = score_candidate(candidate)
        item = (raw_score, candidate["candidate_id"], candidate, score_parts)

        if len(heap) < top_n:
            heapq.heappush(heap, item)
        elif raw_score > heap[0][0] or (raw_score == heap[0][0] and candidate["candidate_id"] < heap[0][1]):
            heapq.heapreplace(heap, item)

    return sorted(heap, key=lambda row: (-row[0], row[1]))
