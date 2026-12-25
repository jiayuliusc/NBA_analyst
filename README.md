# NBA RAG Project

## Postgame Web Demo

Generate a source-cited box score from the repository's NBA data snapshot
through January 4, 2026. The form starts with Stephen Curry and `latest`. Enter
another player's full name or a date in YYYY-MM-DD to query a different game.
Each report cites its game and evidence chunk. For example, Curry logged 31
points, 2 rebounds and 5 assists against the Jazz on January 3, 2026. January 4
returns a clear message that the snapshot has no box score for him that day.

**Ask NBA** accepts open-ended questions such as “What did Curry average in
December 2025?” and “Who led the Lakers in scoring on 2026-01-04?” It uses the
existing evidence search and can calculate games played, per-game averages, and
highs for points, rebounds, and assists from every logged game in a player's
requested date range. Results cite the game and chunk IDs. The free OpenRouter
model can write an answer from the evidence, and the site displays the verified
facts when the model is unavailable. Some questions, such as why a coach made a
substitution, require evidence outside the game snapshot.

The demo uses the CSV files in `data/` and a local SQLite job store. Visitors
need no account or API key, and the app runs without Ollama or PostgreSQL.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-postgame.txt
python -m scripts.postgame_web --db /tmp/nba-postgame.sqlite
```

Open <http://127.0.0.1:8001>. The report URL can be reloaded while the job runs
or after it finishes. To run the test suite, use
`python -m unittest discover -s tests -v`. To verify an in-progress reload in
Chrome, install Playwright with `python -m pip install playwright` and run
`python -m scripts.demo_postgame_browser` with Google Chrome installed.

### Free HTTPS hosting

Create a Render Blueprint from the `demo/public-postgame` branch with
[`render.yaml`](render.yaml). It defines one free Python web service and binds to
the Render-assigned port. Render provides an HTTPS URL after deployment. Free
instances can take time to wake from idle and their filesystem is ephemeral.
If a restart clears a saved report URL, open **New report** to rerun it.

For Ask NBA answers, set the server's OPENROUTER_API_KEY in the Render
service's **Environment** settings using a key from <https://openrouter.ai/keys>.
The default model is liquid/lfm-3-1.7b:free. To select a different free model
listed on OpenRouter, set OPENROUTER_MODEL to its explicit :free model ID.

## Retrieval Redesign

The original baseline stores player game logs in one flat pgvector table and retrieves with naive top-k vector search. That fails for many NBA questions because the search space mixes player rows, team questions, season-average questions, recent-game questions, and matchup questions without enough metadata control.

The improved pipeline adds evidence-unit chunking and metadata-aware retrieval:

- `player-game`: one player box-score line from one game.
- `team-game`: one team rollup for one game with totals and top contributors.
- `game-level`: one full game rollup with leading lines from both teams.
- `season-summary`: one player/team/season average chunk.
- `injury/transaction/event`: event-ready chunk type for future feeds.

Every evidence chunk carries `player`, `team`, `opponent`, `date`, `season`, `game_id`, `source_type`, and `chunk_type`. Retrieval now combines NBA query understanding, metadata filtering, dense scoring, keyword/BM25-style fallback, and an intent reranker.

## Current Evaluation

Run:

```bash
python3 -m scripts.chunking
python3 -m scripts.evaluate_retrieval --write-eval
```

Latest local report: `reports/retrieval_ablation_report.md`

| system | recall@3 | recall@5 | recall@10 | MRR | nDCG@10 |
|:--|--:|--:|--:|--:|--:|
| current baseline | 0.367 | 0.367 | 0.383 | 0.358 | 0.364 |
| baseline + metadata filtering | 0.517 | 0.517 | 0.533 | 0.508 | 0.514 |
| baseline + hybrid retrieval | 0.517 | 0.517 | 0.533 | 0.508 | 0.514 |
| baseline + reranker | 0.367 | 0.367 | 0.383 | 0.342 | 0.352 |
| full system | 0.833 | 0.833 | 0.867 | 0.892 | 0.854 |

The labeled set now contains 60 generated-but-deterministic queries. The ablation report makes the main effect clear: metadata-aware candidate control and intent reranking produce the material recall improvement over flat top-k search. The context-budget check shows recall@3 and recall@5 are identical overall, so answer generation now passes the top 5 chunks by default while the demo still shows 10 for inspection.

## Demo UI

Run:

```bash
python3 -m scripts.demo_app
```

Open `http://127.0.0.1:8000` and compare retrieval modes:

- `baseline`
- `metadata`
- `hybrid`
- `reranker`
- `full`

The UI shows the understood intent, metadata filters, evidence scores, and retrieved chunks so it is easy to inspect why an answer is grounded.

## PostgreSQL + pgvector Setup

The project still supports PostgreSQL + pgvector. The schema now includes the original `nba_game_logs` table and a new `nba_evidence_chunks` table with metadata columns, full-text search, and vector embeddings.

```bash
python3 -m scripts.setup_db
python3 -m scripts.ingest_chunks
python3 -m scripts.embed_chunks
```

The retriever can use the database path via `retrieve_evidence(..., use_db=True)`. If Postgres or `psycopg2` is unavailable, scripts fall back to the local evidence CSV and TF-IDF scoring for demo/evaluation.

## Legacy Setup Notes

# Project Setup Guide

This guide provides all the necessary steps to set up your PostgreSQL 16 database and configure the `pgvector` extension for your project.

---

## Prerequisites

Before starting, ensure you have [Homebrew](https://brew.sh/) installed on your macOS machine.

---

## Setup Instructions

### 1. Install PostgreSQL 16

First, you need to install PostgreSQL 16 using Homebrew. Run the following command in your terminal:

```bash
brew install postgresql@16
```

### 2. Install the `pgvector` Extension

```bash
brew install pgvector
```

### 3. Start PostgreSQL Database Service

```bash
brew services start postgresql@16
```

### 4. Access the PostgreSQL Command Line Interface

```bash
psql postgres
```

### 5. Connect to Your Database

```bash
\c nbadb
```

### 6. Enable the pgvector Extension

```bash
CREATE EXTENSION vector;
```

### 7. Exit PostgreSQL CLI

```bash
\q
```
