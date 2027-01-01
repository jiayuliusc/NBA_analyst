# NBA RAG retrieval and answer evaluation v1

On 40 answerable holdout questions, metadata filtering raised Recall@5 from **0.0% to 61.0%**. Rule reranking brought it to **73.5%**. The paired 95% interval for the interaction includes zero. The combined system scored **0.0% (n=40)** for strict whole-answer accuracy with the local model.

## Data and setup

- The corpus has 58,550 evidence chunks derived from 51,421 box-score rows. It covers 2024-10-22 through 2026-01-04.
- The 60 development template questions selected `dense_filter_rerank` by Recall@5, MRR@10 and component count. The independently worded [holdout](../../data/rag_holdout_v1.jsonl) contains 48 questions across six categories. Eight require refusal because the snapshot lacks the needed evidence. We verified numeric facts and source labels against the original rows and evidence text.
- Evidence CSV SHA-256 `faeec3608701a567a3f52d04aba6975ddab0387cd6f76209be71f2db62b785a0`. Box-score CSV SHA-256 `893d4cf09139f1b0302593ce32ebf7ad22ec05e09be50c2818946af1054a2deb`.
- Development SHA-256 `521b714dc69fd7c2f1993b089b58d79747bba9b050d19f7c43fa807e37eb9d5c`. Holdout SHA-256 `246051323c62e745737a5d9b6d55eb63714812afda93f7700affcb62370fbce8`.
- Starting revision `6822dce`. Actual development, holdout and answer revisions were `9c8d5a0`, `145b8c5` and `52344b9`.
- Apple M3, macOS-26.5.2-arm64-arm-64bit-Mach-O, PostgreSQL 16.11 (Homebrew), pgvector 0.8.1, Ollama server 0.24.0 and client 0.6.0. Embedding model `nomic-embed-text:latest`, digest `0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f`. All 58,550 vectors passed the corpus and model preflight.

## Controlled retrieval ablations

The four dense cells used the same Ollama query embeddings, pgvector cosine scorer, and full corpus. The existing metadata constraints applied before retrieval, each cell recalled up to 80 candidates, and reranking only changed the order of those candidates. Results used a 10-chunk cutoff and chunk ID tie-breaks. TF-IDF ran independently on the same corpus. Dense embeddings retain the repository's unprefixed text input.

| Configuration | Dev Recall@5 (60) | Holdout Recall@5 (40) | Holdout MRR@10 | Holdout nDCG@10 | Holdout candidate recall@80 |
|---|---:|---:|---:|---:|---:|
| dense | 0.0% | 0.0% | 0.000 | 0.000 | 4.2% |
| dense_filter | 60.6% | 61.0% | 0.768 | 0.655 | 79.0% |
| dense_rerank | 0.0% | 0.0% | 0.000 | 0.000 | 4.2% |
| dense_filter_rerank | 100.0% | 73.5% | 0.853 | 0.745 | 79.0% |
| tfidf | 36.7% | 26.7% | 0.454 | 0.314 | 58.1% |

| Holdout slice | N | Dense | Filter | Rerank | Filter + rerank | TF-IDF |
|---|---:|---:|---:|---:|---:|---:|
| player_game | 8 | 0.0% | 66.7% | 0.0% | 66.7% | 35.4% |
| player_recent | 8 | 0.0% | 62.5% | 0.0% | 62.5% | 0.0% |
| team_matchup | 8 | 0.0% | 25.0% | 0.0% | 100.0% | 0.0% |
| season_average | 8 | 0.0% | 100.0% | 0.0% | 87.5% | 62.5% |
| multi_evidence | 8 | 0.0% | 51.0% | 0.0% | 51.0% | 35.4% |

| Recall@5 contrast | Dev pp [95% CI] | Holdout pp [95% CI] |
|---|---:|---:|
| Filtering alone | +60.6 [+48.3, +72.2] (n=60) | +61.0 [+48.3, +73.3] (n=40) |
| Reranking alone | +0.0 [+0.0, +0.0] (n=60) | +0.0 [+0.0, +0.0] (n=40) |
| Filtering × reranking | +39.4 [+27.8, +51.7] (n=60) | +12.5 [+0.0, +25.0] (n=40) |
| Reranking with filtering already on | +39.4 [+27.8, +51.7] (n=60) | +12.5 [+0.0, +25.0] (n=40) |

Intervals use 2,000 paired query-level bootstrap draws with seed 20260104. Recall@5 counts all judged relevant chunks, including equivalent sources. All-facts coverage accepts any one support chunk per required fact. On the eight multi-evidence questions, TF-IDF covered all facts at rank five on **100.0%** of queries. The combined dense system covered all facts on **12.5%**. The unfiltered dense pool contained just 4.2% of judged chunks even at rank 80. The zero-width interval for reranking alone reflects identical per-query Recall@5 in these samples.

## Answer accuracy, citations and refusal

The answer runs used `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` via MLX LM 0.30.2, the shipped two-step smoke adapter, temperature 0, and a maximum of 160 completion tokens. The run loaded the cached model snapshot `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562` in offline mode. The three controlled lanes used identical instructions and structured output. The CLI lane used the actual default retrieval and exact or empty-evidence responses. Its generated responses used the structured evaluation prompt.

| Lane | Whole-answer accuracy | Fact coverage | Citation support | Correct citation coverage | Correct refusal | False refusal | Task success |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense top 5 | 0.0% (n=40) | 0.0% (n=77) | 0.0% (n=27) | 0.0% (n=27) | 12.5% (n=8) | 0.0% (n=40) | 2.1% (n=48) |
| Filter + rerank top 5 | 0.0% (n=40) | 9.1% (n=77) | 22.2% (n=27) | 22.2% (n=27) | 50.0% (n=8) | 0.0% (n=40) | 8.3% (n=48) |
| Filter + rerank top 3 | 0.0% (n=40) | 7.8% (n=77) | 19.2% (n=26) | 19.2% (n=26) | 50.0% (n=8) | 0.0% (n=40) | 8.3% (n=48) |
| CLI routes | 35.0% (n=40) | 42.9% (n=77) | 90.9% (n=209) | 90.9% (n=209) | 50.0% (n=8) | 0.0% (n=40) | 37.5% (n=48) |

Whole-answer accuracy requires all requested facts, valid output and no substantive factual errors. Fact coverage counts parsed reference facts, including those from partly malformed responses. Citation support uses cited claims as its denominator. Correct citation coverage uses all parsed claims. Both require at least one supplied citation that supports the claim. Task success counts refusals where appropriate and keeps output and request failures in the denominator.

| Lane | Actual backends | Model calls | Status counts |
|---|---|---:|---|
| Dense top 5 | pgvector 48 | 48 | format_error 25, ok 11, truncated 12 |
| Filter + rerank top 5 | pgvector 48 | 44 | format_error 22, ok 18, truncated 8 |
| Filter + rerank top 3 | pgvector 48 | 44 | format_error 22, ok 18, truncated 8 |
| CLI routes | exact_lookup 23, pgvector 25 | 25 | format_error 12, ok 30, truncated 6 |

The CLI's exact route answered 13/18 answerable requests and correctly declined 4/5 unsupported requests routed there. It made 0 model calls on these requests.

## Latency and token use

| Lane | Retrieval p50 / p95 (ms) | End-to-end p50 / p95 (ms) | Mean prompt / completion tokens | N |
|---|---:|---:|---:|---:|
| Dense top 5 | 317.9 / 709.2 | 5517.1 / 7997.3 | 827.0 / 98.0 | 48 |
| Filter + rerank top 5 | 58.8 / 105.8 | 4503.0 / 7400.8 | 682.1 / 85.6 | 48 |
| Filter + rerank top 3 | 47.6 / 96.5 | 3971.4 / 7365.0 | 583.0 / 87.3 | 48 |
| CLI routes | 52.6 / 105.4 | 2078.6 / 7449.4 | 421.1 / 54.6 | 48 |

Timing uses warm sequential requests with fresh query embeddings and DB retrieval. There were 0 ranking mismatches against the separate quality run across the controlled answer requests. Initial model load plus the warm-up request took 6911.8 ms. Token counts come from MLX. Deterministic responses use zero generation tokens. The run used a local model without billed requests. Going from five to three chunks saved about 99 mean input tokens. It reduced fact coverage from 9.1% to 7.8%. Strict answer accuracy was 0/40 in both lanes.

## Evidence review and failure analysis

- **Improvement (`nba-003`).** Filtering recovered Nikola Jokic's Christmas Day box score and two rollups. The underlying record shows 56 points and 16 rebounds against the Timberwolves (`aa5cc23e85ed3b5e`). The dense-only top five contained no judged source. The combined answer had both right numbers but failed the output protocol by emitting an extra citation field with the example ID. The exact CLI answer correctly returned the stats and source.
- **Wrong context (`nba-001`).** The `Steph` shorthand left the parser without a canonical player. Gold was 39 points and four assists against Toronto (`5522e7434363f29e`). The combined answer reported 26 points and one assist, mentioned Boston and included the example ID. Its top five contained no judged source.
- **Partial answer (`nba-006`).** The model cited the right six rebounds for Jaylin Williams (`91895bcc98ea5433`) and omitted six assists. It also output a redundant source footer. The scored result retains the supported rebound claim.
- **Multi-game filtering (`nba-033`).** The parser passed only 2025-12-25 to the filter. The combined result retained Durant's 25 points from that game and missed his 30 points on 2025-12-27 (`48b4c715d7beaba9`). TF-IDF put evidence for both games in its top five.
- **Correct refusal (`nba-041`).** The exact CLI path reported no Curry game in the snapshot on 2026-01-04 with no model call. Curry's January 3 Jazz box score is a hard negative for that question.
- **Missed refusal (`nba-044`).** The exact CLI route returned Kawhi Leonard's box score (`eb9287662b339ff6`) when the question asked why the coach changed his substitution pattern. The box score contains no reason for that decision.

These examples were checked against raw answers, the matching evidence text and original labels. Review was sampled. The aggregate scores use the documented structured-output checks.

| Gold rerun | Diagnosis from normal retrieval | Gold status | Facts recovered | Strict accuracy |
|---|---|---|---:|---:|
| nba-001 | top5 ranking incomplete | format_error | 0/2 | False |
| nba-009 | generation with sufficient evidence | format_error | 0/2 | False |
| nba-033 | metadata filter removed fact | ok | 2/2 | True |

Gold evidence recovered both of Durant's game totals. The other two reruns still failed the answer protocol with the correct evidence supplied.

## Acceptance checks

| Deliverable | Verified result |
|---|---|
| Evidence index | Full CSV and database contents matched. All 58,550 vectors used the recorded model digest. |
| Retrieval | Four dense cells and an independent lexical control ran on both splits. Strict backend failure has a regression test. |
| Holdout | 48 labels validated against source rows and chunk text. Ordinary retrieval metrics use its 40 answerable queries. |
| Answers | 192 per-query measurements across four lanes, plus three gold-evidence reruns. |
| Performance | Measured warm retrieval and end-to-end latency, model startup plus warm-up, and prompt and completion tokens. |
| Compatibility | Existing CLI scenarios, demo render, historical evaluator and 18 regression tests passed. |

## Reproduction and scope

- [Setup and commands](../../README.md#reproduce-the-benchmark). All 18 tests passed. The local demo, both CLI exact-game scenarios, the historical evaluator, and database and MLX integration smoke runs were also exercised.
- [Development metrics](dev/summary.json) and [per-query retrieval](dev/retrieval.jsonl).
- [Holdout metrics](holdout/summary.json) and [per-query retrieval](holdout/retrieval.jsonl).
- [Answer metrics](answers/summary.json), [raw answers, context and scores](answers/answers.jsonl), and [gold-evidence reruns](answers/gold_evidence.jsonl). Answer metadata includes the adapter file hashes.
- The report covers the frozen local snapshot and benchmark prompt. Hosted demo performance, prose answer quality, index service cold start and billing costs were outside the measurements.
