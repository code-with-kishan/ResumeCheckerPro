<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Poppins&weight=700&size=28&pause=1200&center=true&vCenter=true&width=900&lines=AI+Recruiter+Candidate+Discovery;Intelligent+Candidate+Ranking+%26+Explainability;FastAPI+%7C+Streamlit+%7C+Python" alt="Animated banner" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas" />
  <img src="https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker" />
</p>

# AI Recruiter Candidate Discovery

Proof of concept for the Data & AI Challenge: Intelligent Candidate Discovery.

This project goes beyond keyword filtering. It understands the job, interprets candidate profiles semantically, combines profile and behavioral signals, and returns a fast, explainable shortlist of the best-fit candidates.

## Overview

- It addresses the challenge brief directly: deep job understanding, contextual relevance, and signal integration.
- It is practical, not just conceptual: the repo already ships a CLI, FastAPI backend, and Streamlit dashboard.
- It is explainable: every ranked candidate includes a score breakdown, strengths, and risks.
- It is deployable: the design works offline, on CPU-only environments, and can be integrated into an ATS or internal hiring tool.
- It is extensible: the current heuristic + retrieval stack can later be upgraded to learning-to-rank with real recruiter feedback.

## Demo Screens

| Upload dataset | Add job description |
|---|---|
| ![Upload Dataset](assests/Upload%20Dataset%20in%20any%20formate.png) | ![Add Job Description](assests/add%20your%20Job%20Description.png) |

| Ranked shortlist | Why this rank |
|---|---|
| ![Rank Table](assests/Rank%20Table%20with%20Download%20options%20in%20many%20formate.png) | ![Explainability](assests/Not%20only%20Rank%20it%20explain%20why%20this%20rank.png) |

| Visual analytics |
|---|
| ![Charts and tables](assests/Graphs%20and%20table%20Visulaisation.png) |

## Problem Statement Fit

The challenge asks for a robust, workable proof of concept that does not just filter candidates, but intelligently ranks them.

This system is designed around that exact goal:

- It reads complex job descriptions and extracts structured hiring intent.
- It evaluates candidates using semantic similarity, role fit, trajectory, and behavior-aware signals.
- It surfaces a shortlist that is fast enough for a recruiter workflow and transparent enough for human review.

## What Makes It Different

Traditional candidate search usually fails in three ways: it depends on keywords, ignores context, and provides little explanation.

This project is different because it:

- understands the intent behind the job description, not just the words in it
- builds a structured candidate profile from multiple data sources
- combines retrieval with reranking so ranking stays fast even on large datasets
- penalizes keyword stuffing and role-incoherent profiles
- returns recruiter-friendly explanations instead of only scores

## System Design

```mermaid
flowchart LR
  A[Candidate Data\nJSONL / JSON / CSV / Parquet / SQLite] --> B[Ingestion + Normalization]
  B --> C[Feature Store]
  B --> D[Candidate Index]
  E[Job Description] --> F[Job Understanding]
  F --> G[Query Embedding / Retrieval Query]
  G --> D
  D --> H[Top-K Candidate Pool]
  C --> I[Multi-Signal Reranker]
  H --> I
  I --> J[Explainability Engine]
  J --> K[FastAPI / Streamlit / CSV Export]
```

## Architecture Diagram

```mermaid
flowchart TB
  subgraph Input Layer
    JD[Job Description]
    DS[Candidate Dataset]
  end

  subgraph Intelligence Layer
    JP[Job Parser]
    CP[Candidate Parser]
    RET[Retrieval Engine]
    RERANK[Reranking Engine]
    EXP[Explanation Generator]
  end

  subgraph Delivery Layer
    API[FastAPI API]
    UI[Streamlit Dashboard]
    CSV[Submission Export]
  end

  DS --> CP
  JD --> JP
  JP --> RET
  CP --> RET
  RET --> RERANK
  CP --> RERANK
  JP --> RERANK
  RERANK --> EXP
  EXP --> API
  EXP --> UI
  EXP --> CSV
```

## How The Ranking Works

### 1. Deep job understanding

The engine parses the job description into structured signals such as:

- must-have skills
- preferred skills
- seniority and role family
- location and work-mode expectations
- compensation constraints when provided

### 2. Candidate understanding

Each profile is normalized into a structured representation:

- headline, summary, role history, skills, and certifications
- ontology-expanded skill clusters
- title family and career trajectory
- production shipping evidence
- leadership and growth evidence

### 3. Fast candidate retrieval

The system first narrows the search space before reranking.

- `scikit-learn` path: TF-IDF / hashing-based retrieval
- optional semantic path: vector-style similarity support
- fallback path: pure Python token overlap for offline safety

### 4. Multi-signal reranking

The final shortlist score blends several signals instead of treating all keywords equally.

```text
FinalScore =
0.35 * Semantic
+ 0.20 * Experience
+ 0.15 * Behavior
+ 0.10 * Growth
+ 0.10 * Compensation
+ 0.10 * Availability
- HoneypotPenalty
```

### 5. Explainable output

Every shortlisted candidate includes:

- fit score out of 100
- score breakdown
- strengths
- risks
- recruiter-ready reasoning

## Feature Highlights

- Load candidates from JSONL, JSON, CSV, Parquet, or SQLite.
- Cache parsed data and retrieval indexes in `artifacts/cache`.
- Handle large candidate corpora without requiring a heavyweight model stack.
- Export a challenge submission CSV in the expected format.
- Show interactive ranking results in the dashboard.
- Provide an API for integration into other systems.
- Keep the system modular so new ranking logic can be added later.

## Why This Is Easy to Implement in a Company

This PoC is structured to fit into a real hiring pipeline with minimal friction:

- It can sit on top of an ATS export, HR database, or candidate warehouse.
- It does not require expensive model training before it becomes useful.
- It can run as a batch ranking service or as a recruiter-facing search app.
- It can start with heuristic scoring and evolve into learning-to-rank when labeled feedback arrives.
- It is easy to govern because each score can be explained and audited.

## Project Structure

- `ai_recruiter`: core ranking, parsing, retrieval, feature store, and explainability logic
- `backend/main.py`: FastAPI service for dataset upload, job parsing, and ranking
- `frontend/app.py`: Streamlit dashboard for interactive review and exports
- `scripts/benchmark_full_run.py`: full corpus benchmark
- `scripts/train_ltr_model.py`: optional learning-to-rank training hook
- `tests`: smoke tests for ranking and export behavior

## Quickstart

### Local setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run the API

```bash
uvicorn backend.main:app --reload
```

### Run the dashboard

```bash
streamlit run frontend/app.py
```

### Generate a ranking

```bash
python3 -m ai_recruiter.cli rank --top-k 20 --pool-size 750
```

### Generate the challenge submission

```bash
python3 -m ai_recruiter.cli generate-submission --output-csv artifacts/redrob_submission.csv
python3 India_runs_data_and_ai_challenge/validate_submission.py artifacts/redrob_submission.csv
```

### Benchmark the full 100k-candidate run

```bash
python3 scripts/benchmark_full_run.py
```

The benchmark writes a report to [artifacts/benchmark_full_run.json](artifacts/benchmark_full_run.json) with load time, ranking time, memory usage, and sample top results.

## API Endpoints

- `GET /health`
- `POST /upload_dataset`
- `POST /upload_candidates`
- `POST /jobs`
- `POST /rank_candidates`
- `GET /candidate/{id}`

## Deployment

```bash
docker compose -f docker/docker-compose.yml up --build
```

This starts:

- API on `http://localhost:8000`
- Dashboard on `http://localhost:8501`

## Learning To Rank Extension

[`ai_recruiter/models/ltr.py`](ai_recruiter/models/ltr.py) is the hook for a future learning-to-rank pipeline once recruiter outcomes or historical hiring labels become available.

Train a pointwise ranker with:

```bash
python3 scripts/train_ltr_model.py --labels path/to/labels.csv
```

Expected label columns:

- `description`
- `candidate_id`
- `label`

## Notes

- The challenge warns against keyword-only ranking. This engine explicitly down-weights profiles that mention the right terms without enough production evidence.
- The default salary band is configurable because the released challenge input may not always include compensation data.
- Ranking is designed to work offline and within CPU-friendly constraints.
