# AI-Recruiter: AI Candidate Ranking System

AI-Recruiter is a candidate ranking system built for the Redrob recruitment challenge. It ranks candidates the way a strong recruiter would: by understanding the role and evaluating the full candidate profile, not just by matching keywords.

The system reads a candidate JSONL dataset, scores candidates across multiple recruiter-style signals, and generates a trusted top-100 shortlist in the required CSV format.

---

## Problem Statement

Recruiters often review hundreds of candidate profiles and still miss the right person. Traditional keyword filters can fail because they cannot understand whether a candidate genuinely fits a role.

A weak candidate may mention the right keywords many times, while a strong candidate may describe relevant experience using different language. This project solves that problem by combining role understanding, career evaluation, skills analysis, behavioral signals, logistics fit, and suspicious-profile detection.

---

## Solution Overview

The system evaluates each candidate using a hybrid recruiter-style ranking pipeline.

It considers:

- Job-role relevance
- AI/ML and engineering skills
- Seniority and career history
- Search, ranking, retrieval, LLM, and product-building experience
- Behavioral/platform signals
- Location, relocation, notice period, and salary fit
- Suspicious or inconsistent profile signals
- Keyword-stuffing penalties

The final output is a ranked `submission.csv` file containing the recommended candidates.

---

## Repository Structure

```text
AI-Recruiter/
│
├── run.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── parser.py
│   ├── preprocess.py
│   ├── scoring.py
│   ├── ranking.py
│   └── submission.py
│
├── data/
│   └── README.md
│
├── output/
│   └── submission.csv
│
└── docs/
    └── Architecture.png
```

---

## File Description

| File | Purpose |
|---|---|
| `run.py` | Main command-line entrypoint |
| `src/parser.py` | Loads candidate JSONL data and extracts candidate text |
| `src/preprocess.py` | Shared constants and utility functions |
| `src/scoring.py` | Main scoring logic for skills, experience, behavior, logistics, and risk penalties |
| `src/ranking.py` | Streams candidates and keeps top-N ranked profiles |
| `src/submission.py` | Writes the final ranked CSV file |
| `output/submission.csv` | Final valid ranked candidate output |
| `data/README.md` | Explains where to place the hackathon dataset |
| `docs/Architecture.png` | System architecture diagram |

---

## How the System Works

```text
Job Description + Candidate Dataset
        ↓
Candidate Parsing
        ↓
Profile and Skill Normalization
        ↓
Recruiter-Style Feature Scoring
        ↓
Behavioral and Logistics Evaluation
        ↓
Suspicious Profile Penalty
        ↓
Final Weighted Ranking
        ↓
Top 100 Candidate Shortlist
        ↓
submission.csv
```

---

## Ranking Methodology

### 1. JD Understanding

The system is designed around the Senior AI Engineer role and gives importance to:

- AI/ML engineering
- LLM and GenAI exposure
- Semantic search and vector search
- Ranking, retrieval, and recommendation systems
- Python and backend engineering
- Product-building and production deployment experience

### 2. Candidate Evaluation

Each candidate is evaluated using:

- Current title
- Years of experience
- Skill relevance
- Skill duration and proficiency
- Career history
- Company/industry background
- Profile summary and role descriptions

### 3. Behavioral Signal Evaluation

The system also considers platform and recruiter-facing signals such as:

- Open-to-work status
- Last active date
- Recruiter response rate
- Average response time
- Notice period
- GitHub activity score
- Recruiter saves
- Profile views
- Interview and offer behavior

### 4. Logistics Fit

The ranker rewards candidates who match hiring practicalities such as:

- India-based location
- Pune, Noida, Gurgaon, or Delhi/NCR preference
- Relocation willingness
- Hybrid or flexible work preference
- Reasonable notice period

### 5. Red Flag Detection

The system applies penalties for:

- Impossible dates
- Salary minimum greater than salary maximum
- Experience mismatch
- Unrealistic skill durations
- Keyword stuffing
- Non-technical profiles with AI buzzwords
- Profiles dominated by unrelated AI areas such as CV/speech when search/ranking evidence is weak

---

## How to Run

### Step 1: Add the dataset

Place the hackathon-provided dataset in the `data/` folder:

```text
data/candidates.jsonl
```

The dataset is not included in this repository because it was provided by the hackathon organizers.

### Step 2: Run the system

From the project root, run:

```bash
python3 run.py --candidates data/candidates.jsonl --out output/submission.csv
```

### Optional: choose output size

```bash
python3 run.py --candidates data/candidates.jsonl --out output/submission.csv --top-n 100
```

---

## Output

The system generates:

```text
output/submission.csv
```

The output columns are:

```text
candidate_id, rank, score, reasoning
```

The included `output/submission.csv` has already been generated and validated.

---

## Requirements

This project uses only the Python standard library.

Recommended:

```text
Python 3.10+
```

No external packages are required.

---

## Validation

The generated submission was tested with the official validator and passed:

```text
Submission is valid.
```

---

## Submission Assets

This repository contains:

- Working ranking code
- Modular source files
- Final ranked candidate output
- Architecture diagram
- Complete documentation and run instructions

The presentation deck/PDF can be added separately inside `docs/` before final submission if needed.

---

## Author

Bibek Roy
