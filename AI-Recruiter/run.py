#!/usr/bin/env python3
"""Command-line entrypoint for AI-Recruiter."""

import argparse
from pathlib import Path

from src.ranking import rank_candidates
from src.submission import write_submission


def main() -> None:
    parser = argparse.ArgumentParser(description="AI-Recruiter candidate ranking system")
    parser.add_argument("--candidates", required=True, help="Path to hackathon candidates.jsonl")
    parser.add_argument("--out", required=True, help="Output CSV path")
    parser.add_argument("--top-n", type=int, default=100, help="Number of candidates to output")
    args = parser.parse_args()

    rows = rank_candidates(Path(args.candidates), args.top_n)
    write_submission(rows, Path(args.out))
    print(f"Wrote {len(rows)} ranked candidates to {args.out}")


if __name__ == "__main__":
    main()
