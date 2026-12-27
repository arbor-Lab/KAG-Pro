# KAG-Pro

[中文](README.md) | **English**

## Executive Summary

**KAG-Pro** is a K-12 Chinese education QA, error-diagnosis, and study-assistant framework combining hybrid dense/lexical retrieval, a curated educational Knowledge Graph with Personalized PageRank (PPR), claim-level factual verification, Bayesian/Deep Knowledge Tracing (BKT/DKT), multimodal problem solving, and an MCP stdio server.

- **Architecture**: FastAPI backend (`frontend/server.py`) + React/TypeScript SPA (`frontend/web/`, fallback `frontend/index.html`) powered by a plugin-based `EducationOrchestrator` (`PluginRegistry` + `EventBus`), local `BAAI/bge-large-zh-v1.5` embeddings on ChromaDB (**2,606** idempotent chunks), a curated K-12 KG (**168** entities, **133** relations), DeepSeek generation/vision APIs, concurrent claim-level `FactualVerifier`, and **13** MCP stdio tools.
- **Honest Corpus Disclosure**: The **475** textbook files (**621,213** Chinese characters across 9 subjects) are **not** official publisher textbooks — **457** files (**607,484** chars, **97.79%** by character count / **96.21%** by file count) are curriculum-outline drafts synthesized via LLM (`gen_*.txt`; **353** logged in `generation_manifest.json` from `deepseek-v4-pro` with **196** `fact_checked=true` and **157** `fact_checked=false`, plus **104** earlier-batch files), alongside **18** hand-curated baseline drafts (**13,729** chars, **2.21%** by character count).
- **Verified Benchmarks** (all traceable to `benchmarks/results/*.json`):
  - **Single-hop retrieval** (`retrieval_frozen_baseline.json`, 100 answerable items, cold-cache): `kg_ppr_lexical` reaches Recall@5 **0.9000**, MRR@5 **0.8758**, NDCG@5 **0.8732** (P50 **56.2 ms**) vs `dense_only` MRR@5 **0.8317**.
  - **Hard multi-hop retrieval** (`hard_multihop_eval.json`, 60 items = 45 answerable + 15 near-boundary traps, zero LLM cost): `kg_ppr_bridge` reaches All-Hop@5 **0.6000** / Partial@5 **0.8481** (Prerequisite Chain `n=15`: **0.8000** vs `dense_lexical` **0.4000**), though overall paired bootstrap vs `dense_lexical` (`p=0.5207` / `p=0.0770`) does **not** reach `p < 0.05`.
  - **End-to-end Stage-C ablation** (`stage_c_ablation.json`, `deepseek-chat`, 120 items): `kag_pro_full` vs `pure_llm` improves Faithfulness **+0.0791** (`0.7778` vs `0.6987`, Cohen's `d=0.541`, `p=4.96e-07`) and out-of-scope refusal (**1.00** vs **0.60**), with ceiling/same-family judge caveats (`n_cross_judged=0`; 20-item human blind audit pending human annotation).
  - **Factual verifier** (`verifier_benchmark.json`, 30 claims, `assistant_hand_labeled_against_store`, **not** teacher-annotated): `p1_7_top3_concurrent_fast` achieves Acc **0.9667**, Macro-F1 **0.9666**, Contradiction Recall **1.0000**, per-answer P50 **411.1 ms**, estimated cost **¥0.0361**.
  - **Error diagnosis & Knowledge Tracing**: 17-class diagnosis jumps from **54.44%** (rule) to **93.33%** (structured LLM, Macro-F1 **0.9323**). On `order_id`-deduplicated ASSISTments 2009 (`kt_calibration_benchmark_dedup.json`, **n=25,839** test interactions after dropping 61,161 duplicate rows / 31.25%), `dkt_masked_calibrated` (`T=1.0859`) achieves AUC **0.7321**, Acc **0.7369**, Brier **0.1815**, NLL **0.5427**, ECE-15 **0.0131** vs `bkt_em` AUC **0.6661**, Brier **0.1968**, ECE-15 **0.0272**.
  - **Tests**: **304 passed / 9 skipped** (`pytest`, 9 skipped for optional CLIP) + **28 passed** (`vitest`).
- **Quick Start**: `pip install -e ".[all]" && cp .env.example .env && python frontend/server.py` (visit `http://127.0.0.1:7860`).

---

A Knowledge-Augmented Generation intelligent QA framework for K-12 education.

Combining RAG retrieval augmentation, Knowledge Graph, factual consistency verification, and error diagnosis across all subjects in elementary, middle, and high school, KAG-Pro provides traceable context grounded in a local textbook study-guide knowledge base built from curriculum outlines to reduce hallucinations and support a closed-loop learning workflow.

## Capabilities Overview

| Capability | Description |
|---|---|
| Intelligent QA | 475 local textbook study guides (621,213 Chinese characters, including 457 LLM-synthesized from curriculum outlines and 18 hand-curated), 9 subjects (politics/general science grouped under `general`), covering elementary through high school with LLM-driven automatic grade-stage detection |
| Knowledge Graph | 168 entities + 133 relations, supporting hybrid dense + lexical + PPR graph-traversal reranking and optional bridge expansion |
| Factual Verification | Claim-level decomposition + top-3 evidence aggregation + concurrent fast judge (`deepseek-chat`), outputting confidence scores and details of contradicted claims |
| Error Diagnosis | 17 error types (rule-based + structured LLM), supporting Chinese and English grade-stage personas, knowledge-point mapping, and BKT/DKT mastery tracking |
| Practice Recommendation & Exam Generation | Three-tier progressive-difficulty practice problem generation, structured exam paper generation based on the curriculum knowledge tree, and exam paper persistence |
| Multimodal Problem Solving | Image upload saved to disk + DeepSeek native vision problem recognition → closed-loop solving through the main RAG/KG/Verifier pipeline |
| Local Embeddings | `BAAI/bge-large-zh-v1.5` running locally with zero embedding API calls |
| DeepSeek-Powered | Default primary generation `deepseek-v4-pro`, fast verification `deepseek-chat`, vision `deepseek-flash`, supporting OpenAI-compatible protocol |
| MCP Server | 13 tools (QA / diagnosis / recommendation / exam generation / knowledge graph / multimodal), connecting to any MCP client via stdio JSON-RPC |

## True Composition of the Textbook Corpus (Honest Disclosure)

`src/kag_pro/data/textbooks/` contains **475** `.txt` documents totaling **621,213 Chinese characters** across 9 subject categories. They are **not** official publisher textbook originals; the actual breakdown is as follows:

| Source Category | Files (Share) | Characters (Share) | Notes |
|---|---:|---:|---|
| Curriculum-outline LLM-synthesized drafts (`gen_*.txt`) | **457 files** (96.21%) | **607,484 chars** (97.79%) | Of these, `generation_manifest.json` logs **353 files** generated by `deepseek-v4-pro` from curriculum outlines (**196** with `fact_checked: true`, **157** with `fact_checked: false`); the other **104 files** come from an earlier generation batch (not recorded in the manifest) |
| Hand-curated baseline drafts (`01_`–`21_`) | **18 files** (3.79%) | **13,729 chars** (2.21%) | Manually authored baseline study guides for math/physics/chemistry/general science |
| **Total** | **475 files** (100%) | **621,213 chars** (100%) | Chunked and indexed into **2,606 chunks** (ChromaDB `kagpro_education`) |

## Project Scale

| Dimension | Value |
|---|---|
| Textbook Study-Guide Corpus | 475 files, 621,213 Chinese characters (457 curriculum-outline synthesized + 18 hand-curated), 9 subjects |
| Vector Index | **2,606 chunks** (ChromaDB, `subject` metadata audited and corrected, idempotent rebuild) |
| Knowledge Graph | **168 entities, 133 relations** (Note: the 2026-12 frozen retrieval/ablation experiments were run on the pre-fix 168-entity / 132-relation graph; erroneous edges for the Lorentz force left-hand rule and English noun plurals were fixed afterward) |
| Error Types | 17 types |
| Python Modules | 73 (under `src/`) |
| MCP Tools | 13 |
| Automated Tests | **313 pytest test cases** (local full run: **304 passed / 9 skipped**, 9 skipped because optional local CLIP dependency is not installed) + **28 Vitest frontend test cases** (6 test files passed) |

## Quick Start

```bash
git clone https://github.com/arbor-Lab/KAG-Pro.git
cd KAG-Pro
pip install -e ".[all]"
cp .env.example .env   # Fill in your DeepSeek API Key
python frontend/server.py   # Launch the Web UI (default: http://127.0.0.1:7860)
```

To build the frontend SPA (FastAPI serves `frontend/dist/index.html` directly when present, and automatically falls back to `frontend/index.html` if missing):

```bash
cd frontend/web && npm install && npm run build
```

## Architecture

```
Student Query → Stage Detection (LLM) → Subject Filtering → Dense + Lexical Retrieval (BGE + ChromaDB) → KG Enhancement (PPR) → Answer Generation (DeepSeek) → Factual Verification (Verifier)
                                                                                                                                    ↓
                                                                                                                            Error Diagnosis → BKT/DKT Mastery Update → [Similar Practice Problems]
```

## Project Structure

```
KAG-Pro/
├── frontend/                   # Web frontend & backend
│   ├── server.py               #   FastAPI backend (single-process shared EducationOrchestrator singleton)
│   ├── web/                    #   React + TypeScript + Vite SPA source
│   └── index.html              #   Single-page HTML fallback UI
├── src/kag_pro/
│   ├── core/                   # Core RAG pipeline & persistence
│   │   ├── bootstrap.py        #   PluginRegistry assembly
│   │   ├── loader.py           #   Document loading (txt/pdf) + stage/subject inference
│   │   ├── splitter.py         #   Chinese semantic text splitting
│   │   ├── embedder.py         #   Local BGE embeddings
│   │   ├── vector_store.py     #   ChromaDB + stage/subject filtering
│   │   ├── retriever.py        #   Dense + lexical retrieval
│   │   ├── hybrid_retriever.py #   BM25 / RRF / conditional rerank retriever
│   │   ├── generator.py        #   LLM generation + formatting
│   │   ├── verifier.py         #   Claim-level factual consistency verification
│   │   ├── multimodal_pipeline.py # Multimodal image retrieval & photo problem-solving loop
│   │   └── paper_store.py      #   Exam paper JSON storage (with ID regex & path boundary checks)
│   ├── orchestration/
│   │   └── orchestrator.py     #   Event-driven EducationOrchestrator
│   ├── diagnosis/              # Error diagnosis & knowledge tracing
│   │   ├── classifier.py       #   17 error types (rule-based + structured LLM)
│   │   ├── diagnoser.py        #   Diagnosis engine + Chinese/English grade-stage persona feedback
│   │   ├── recommender.py      #   Personalized practice recommendation
│   │   └── knowledge_tracing.py #  BKT + DKT (masked BCE + Temperature Scaling)
│   ├── kg/                     # Knowledge Graph
│   │   ├── graph.py            #   Graph storage, traversal, and NetworkX PPR
│   │   ├── extractor.py        #   Hand-curated K-12 KG (168 entities / 133 relations)
│   │   ├── kg_retriever.py     #   KG-augmented retrieval + optional bridge expansion
│   │   └── structured_extractor.py # Automated LLM structured extraction
│   ├── stage/                  # Grade-stage awareness
│   │   └── detector.py         #   Keyword fast path + LLM knowledge-module analysis
│   ├── datasets/               # External dataset loaders & curriculum study-guide generation
│   │   ├── loader.py           #   Math23K / SC-Ques / Smart Learning Partner loaders
│   │   └── textbook_generator.py # Curriculum-outline study-guide generation & verification gating
│   ├── evaluation/             # Evaluation framework
│   │   └── metrics.py          #   BLEU / BERTScore / t-test / ablation experiments
│   ├── mcp_server/             # MCP server
│   │   └── server.py           #   13 tools (stdio JSON-RPC, logs strictly to stderr)
│   └── data/
│       ├── textbooks/          #   475 local textbook study guides + generation_manifest.json
│       └── curriculum_standards.txt
├── benchmarks/                 # Reproducible evaluation scripts, datasets & frozen result JSONs
└── tests/                      # 313 pytest test cases
```

## Evaluation Results (Frozen Baseline, 2026-12)

All figures correspond directly to `benchmarks/results/*.json` and script outputs in this repository; items pending external API execution or human annotation are explicitly marked as such.

### 1. Retrieval Ablation

#### 1a. Single-Hop Answerable Cold-Cache Retrieval (`benchmarks/results/retrieval_frozen_baseline.json`, 2,606 chunks, 100 answerable items)

| Variant | Recall@5 | MRR@5 | NDCG@5 | P50 |
|---|---:|---:|---:|---:|
| `dense_only` | 0.8800 | 0.8317 | 0.8374 | 48.2ms |
| `dense_lexical` (online default base retriever) | **0.9000** | 0.8642 | 0.8623 | 50.8ms |
| `kg_ppr_lexical` (hand-curated K-12 KG) | **0.9000** | **0.8758** | **0.8732** | 56.2ms |

In an earlier full-variant comparison (`benchmarks/results/retrieval_hybrid_ablation.json`, 2,638 chunks): `bm25_dense_rrf` (MRR@5 `0.8367`) and `conditional_rerank` (MRR@5 `0.8517`, P50 `737.8ms`) underperformed `dense_lexical` (MRR@5 `0.8642`, P50 `47.2ms`); while `hybrid_rerank` (`bge-reranker-base`) raised Recall@5 to `0.9100` / MRR@5 `0.8667`, its P50 surged to `785.3ms` (roughly a 15× latency penalty); auto-extracted graphs (`kg_ppr_auto` with 5,082 entities / `kg_ppr_auto_merged` with 4,999 entities, MRR@5 `0.8703`) also trailed the hand-curated graph `kg_ppr_lexical` (MRR@5 `0.8758`).

#### 1b. Hard Multi-Hop / Prerequisite / Confusable-Distractor Offline Retrieval (`benchmarks/results/hard_multihop_eval.json`, 2,606 chunks, 60 items = 45 answerable + 15 near-boundary out-of-scope, zero LLM cost)

| Variant | All-Hop@5 | All-Hop@10 | Partial@5 | Single-Hop MRR@5 | Near-Boundary Refusal AUROC | P50 |
|---|---:|---:|---:|---:|---:|---:|
| `dense_only` | 0.5556 | 0.6889 | 0.7778 | 0.8537 | 0.8919 | 104.2ms |
| `dense_lexical` | 0.5333 | 0.7111 | 0.7778 | 0.9100 | **0.9556** | 110.4ms |
| `bm25_dense_rrf` | **0.6000** | **0.8667** | 0.8222 | 0.9352 | 0.6319 | 107.3ms |
| `kg_ppr_lexical` | 0.5778 | 0.8000 | 0.8222 | **0.9889** | 0.9393 | 117.4ms |
| `kg_ppr_bridge` (prerequisite bridge expansion enabled) | **0.6000** | 0.8444 | **0.8481** | **0.9889** | 0.9393 | 194.7ms |
| `kg_ppr_auto_merged_bridge` (4,999 entities) | 0.5333 | 0.8000 | 0.8111 | 0.9630 | 0.9452 | 274.8ms |

Category breakdown & statistical tests (Paired Bootstrap `B=10,000, seed=42, n=45`): on **Prerequisite Chain (`n=15`)**, `kg_ppr_bridge` lifts All-Hop@5 from `dense_lexical`'s `0.4000` to **0.8000** (Partial@5 `0.6667 → 0.9000`), but is weaker on **Cross-Concept Synthesis (`n=15`)** (`0.2667`). Across all 45 answerable items, the `kg_ppr_bridge` vs `dense_lexical` delta is All-Hop@5 `+0.0667` (95% CI `[-0.1111, +0.2222]`, `p=0.5207`) and Partial@5 `+0.0704` (95% CI `[-0.0074, +0.1519]`, `p=0.0770`), **which does not reach `p < 0.05` statistical significance**. This benchmark evaluates offline retrieval coverage only and does not invoke paid LLMs for end-to-end generation.

### 2. End-to-End Ablation (`benchmarks/results/stage_c_ablation.json` & `stage_c_rejudge_summary.json`, unified `deepseek-chat` generator & judge, 120 items = 100 answerable + 20 out-of-scope)

| Variant | Contains | Cosine | Same-Family Judge Acc | Faithfulness | Out-of-Scope Refusal | P50 | P95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pure_llm` | 0.8100 | 0.5201 | **0.9950** | 0.6987 | 0.60 | 987.8ms | 3296.4ms |
| `naive_rag` | **0.8700** | **0.5328** | 0.9700 | **0.7795** | **1.00** | 1582.8ms | 2312.1ms |
| `rag_kg_ppr` | 0.8300 | 0.5298 | 0.9550 | 0.7767 | 0.95 | 1599.3ms | 2302.4ms |
| `kag_pro_full` | 0.8200 | 0.5309 | 0.9700 | 0.7778 | **1.00** | 2822.7ms | 3737.7ms |

Paired tests (`n=100`): for `kag_pro_full` vs `pure_llm`, the gains in **Faithfulness +0.0791 (Cohen's d=0.541, t-test p=4.96e-07, Wilcoxon p=5.01e-07)** and out-of-scope refusal rate (`0.60 → 1.00`) are the clearest positive findings in this round; Cosine `+0.0108` (`p=0.012`, `d=0.257`) is statistically significant with a small effect size; same-family judge score `-0.025` (t-test `p=0.0584`, Wilcoxon `p=0.0588`, McNemar exact `p=0.125`, Bootstrap 95% CI `[-0.055, -0.005]`). No statistically significant difference is observed between `kag_pro_full` and `naive_rag` across metrics. The cross-family judging pipeline `benchmarks/rejudge_stage_c.py` implements offline statistics and blind-audit export, but external cross-family judging has not yet been executed via paid APIs (`n_cross_judged: 0` in `stage_c_rejudge_summary.json`).

### 3. Factual Verification (`benchmarks/results/verifier_benchmark.json`)

> **Annotation Source Disclosure (`benchmarks/datasets/verifier_eval.jsonl`)**: `label_source: assistant_hand_labeled_against_store`. Contains **30** claims (10 `supported` / 10 `contradicted` / 10 `neutral`), hand-labeled by an assistant against indexed textbook chunks — **not independently blind-annotated by frontline teachers**. Executed in groups of 3 claims per answer (10 answer groups) to mirror the production batch/concurrent verification pipeline; cost is estimated at ¥2.0 / 1M input tokens and ¥8.0 / 1M output tokens.

| Configuration | Model | Acc | Macro-F1 | Contradiction Precision | Contradiction Recall | Per-Answer P50 | Per-Answer P95 | Est. Cost (30 claims) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `legacy_top1_serial` (top1 + serial) | `deepseek-v4-pro` | 0.9000 | 0.8995 | **1.0000** | 0.8000 | 4856.7ms | 9580.0ms | ¥0.0546 |
| `p1_7_top3_batch_fast` (top3 + batch) | `deepseek-chat` | 0.9333 | 0.9333 | 0.9000 | 0.9000 | 397.6ms | 450.9ms | ¥0.0327 |
| `p1_7_top3_concurrent_fast` (top3 + 8 concurrent, online default) | `deepseek-chat` | **0.9667** | **0.9666** | 0.9091 | **1.0000** | 411.1ms | 490.6ms | ¥0.0361 |
| `plan_b_nli_local` (local NLI) | `local-nli` | 0.8000 | 0.8000 | **1.0000** | 0.6000 | **320.9ms** | **429.4ms** | **¥0.0000** |

### 4. Error Diagnosis & Knowledge Tracing

#### 4a. 17-Class Error Diagnosis (`benchmarks/results/error_diagnosis_benchmark.json`, 90 hand-crafted K-12 error items)

| System | Accuracy | Macro-F1 | Weighted-F1 | P50 | Est. Cost (90 items) |
|---|---:|---:|---:|---:|---:|
| `rule_v1` (offline rule baseline) | 0.5444 (54.44%) | 0.4863 | 0.4790 | 0.01ms | ¥0.0000 |
| `structured_llm` (`deepseek-chat`) | **0.9333 (93.33%)** | **0.9323** | **0.9317** | 731.82ms | ¥0.3071 |

#### 4b. Deduplicated Knowledge Tracing Calibration Benchmark (`benchmarks/results/kt_calibration_benchmark_dedup.json`, `n=25,839`)

Dataset: ASSISTments 2009 Skill Builder subset (`data/kt/as_32m.csv`, first attempts only). Strictly deduplicated by `order_id`, dropping **61,161** duplicate rows (**31.25%** duplication rate) out of **195,712** valid pre-dedup rows, retaining **2,724** students, **133,062** interactions, and **41** skills. Split 70/10/20 at the student level (train `1,906` / val `272` / test `546`, zero student overlap). All models are evaluated on the exact same `t >= 1` test set (**n = 25,839**), and Temperature Scaling is fit strictly on the validation set (`n = 13,340`):

| Model | Test n | AUC | Acc | Brier | NLL | ECE-15 | Temperature T |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bkt_default` | 25,839 | 0.6579 | 0.6729 | 0.2127 | 0.6256 | 0.1106 | — |
| `bkt_em` | 25,839 | 0.6661 | 0.7142 | 0.1968 | 0.5807 | 0.0272 | — |
| `dkt_masked_raw` | 25,839 | **0.7321** | **0.7369** | 0.1816 | 0.5430 | **0.0127** | 1.0000 |
| `dkt_masked_calibrated` | 25,839 | **0.7321** | **0.7369** | **0.1815** | **0.5427** | 0.0131 | 1.0859 (`1.085854`) |

> **Methodology Correction Note**:
> - The pre-fix legacy baseline `kt_benchmark.json` (un-deduplicated `n=40,813`, 45 skills, unmasked all-skill BCE loss) previously reported `bkt_em` AUC `0.7393` / Brier `0.1816` and `dkt` AUC `0.7715` / Acc `0.6795` / Brier `0.2373`; the un-deduplicated fixed version `kt_calibration_benchmark.json` (`n=40,863`) produced inflated metrics (AUC `0.8825` / Brier `0.1212`) due to leakage from multi-skill duplicate `order_id` rows.
> - After `order_id` deduplication, that leakage inflation is completely eliminated: both `dkt_masked_raw` and `dkt_masked_calibrated` outperform `bkt_em` across AUC (`0.7321` vs `0.6661`), Acc (`0.7369` vs `0.7142`), Brier (`0.1815` vs `0.1968`), NLL (`0.5427` vs `0.5807`), and ECE-15 (`0.0127`/`0.0131` vs `0.0272`). Temperature Scaling (`T=1.0859`) slightly reduces validation NLL (`0.553469 → 0.552731`) and test NLL/Brier, while test ECE-15 shifts slightly from `0.0127` to `0.0131` (already near the calibration floor, so Temperature Scaling gains should not be overstated).

### 5. Service Load Testing (Single-Process uvicorn, Apple M-series Mac, 2,606 chunks, `load_test_report_tier1.json` & `load_test_report_tier2.json`)

| Tier | Configuration | Results |
|---|---|---|
| Tier 1 (`KAG_LLM_STUB=1`, local pipeline only) | 5 / 10 / 20 concurrency × 30s | QPS **56.68 / 56.80 / 64.11**, 0% error rate, P50 **85.7 / 180.4 / 314.9ms**, peak RSS **690.9MB** |
| Tier 2 (live pipeline, 3 concurrency × 15 queries, same session & process) | `verify=false` | P50 21.8s / P95 44.8s / mean 24.4s, 0 errors, LLM accounts for 99.8% |
| Tier 2 (same query batch, run immediately after) | `verify=true` | P50 20.6s / P95 74.1s / mean 30.2s, 0 errors, verifier mean **2.03s (7.3%)**, LLM accounts for 92.5% |
| Tier 2 (same-session delta) | `verify=true − false` | P50 **−1.18s** (0.95×), P95 +29.2s; delta is dominated by LLM jitter (single-request LLM 4.9–155.4s), so verifier overhead should be measured by its segment mean of 2.03s |

### 6. Engineering

- Containerization: CPU-only PyTorch image is 2.47GB (model weights mounted via volume), `docker compose up -d` → `healthy`, in-container `/api/query` returns 200.
- Idempotent index writes: chunk ID changed from `md5(text)_{batch_index}` to `md5(text)`, keeping rebuilds strictly at 2,606 chunks without growth (`benchmarks/results/subject_metadata_fix.json`).

## Known Limitations (Honest Record)

1. **Corpus Nature**: 97.79% of characters (457 files) in the 475-file local textbook corpus are LLM-synthesized study-guide drafts based on curriculum outlines. Among the 353 files logged in `generation_manifest.json`, 157 still have `fact_checked=false`, and another 104 earlier-batch files are not logged in the manifest; this corpus cannot be treated as authoritative official publisher textbooks.
2. **Single-Hop End-to-End Ceiling Effect**: The 100 single-hop Stage C items are relatively easy for `deepseek-chat` (`pure_llm` judge score `0.995`). Hard multi-hop cases have so far only undergone offline retrieval evaluation (`hard_multihop_eval.json`, where overall gain on `n=45` does not reach `p<0.05`); end-to-end generation evaluation remains pending independent execution.
3. **Same-Family Judge & Pending Human Blind Audit**: Stage C generation and judging share the same model family (`deepseek-chat`), introducing same-family bias; the cross-family judging pipeline has not yet called external paid APIs (`n_cross_judged: 0`), and the 20-item stratified human blind-audit package has been generated and awaits manual blind annotation by the user (see `benchmarks/human_audit/`).
4. **Verifier Annotation Limitations**: `verifier_eval.jsonl` (30 items) was hand-labeled by an assistant against indexed textbook chunks (`assistant_hand_labeled_against_store`), with small sample size and without independent blind annotation by frontline teachers.
5. **Long-Answer Metrics & Latency Variance**: Exact Match is always 0 on long explanatory answers; during Tier 2 load testing, single-request `deepseek-v4-pro` latency fluctuated between 4.9–155.4s, and single-process CPU (BGE encoding + GIL) nears saturation around 10 concurrent requests; multi-worker deployment and standalone embedding services remain unverified.

## Tech Stack

| Component | Choice |
|---|---|
| LLM | DeepSeek (`.env.example` defaults: `deepseek-v4-pro` primary generation / `deepseek-chat` fast verification / `deepseek-flash` vision) |
| Embeddings | `BAAI/bge-large-zh-v1.5` (local) |
| Vector Store | ChromaDB |
| Knowledge Graph | Custom lightweight graph engine + NetworkX PPR |
| Backend | FastAPI + uvicorn |
| Frontend | React + TypeScript + Vite SPA (`frontend/web/` → `frontend/dist/`, retaining `frontend/index.html` fallback) |

## External Dataset Loader Support

`src/kag_pro/datasets/loader.py` provides loaders for the following external education datasets (external data files must be obtained separately from their original sources and are not distributed with this repository), alongside the ASSISTments 2009 subset (`data/kt/as_32m.csv`) used for KT evaluation:

| Dataset | Scale | Subject / Purpose | Loader Location |
|---|---|---|---|
| Math23K | ~23K (22,162 train) | Chinese math word problems | `Math23KLoader` (`src/kag_pro/datasets/loader.py`) |
| SC-Ques | ~289K | English cloze / fill-in-the-blank | `SCQuesLoader` (`src/kag_pro/datasets/loader.py`) |
| Smart Learning Partner (智慧学伴) K-12 | ~314K | 7-subject multidisciplinary assessment | `src/kag_pro/datasets/loader.py` |
| ASSISTments 2009 subset | 133,062 interactions / 2,724 students after dedup | BKT / DKT knowledge tracing evaluation | `benchmarks/results/kt_calibration_benchmark_dedup.json` |

## License

MIT

## CI/CD & Branch Protection

### Current Status

- ✅ GitHub Actions deployed: `.github/workflows/ci.yml` (triggered on PRs and pushes to `main`)
- ✅ Test coverage: ruff lint + pytest (multi-Python version matrix: 3.11 / 3.12)
- ✅ CODEOWNERS enabled: automatic reviewer assignment for core module changes (@arbor-Lab)

### Recommended Configuration (Repository Admin)

1. **Enable branch protection rules** (Settings → Branch protection rules)
   - Protected branch: `main`
   - ☑️ Require a pull request before merging
     - ☑️ Require approvals: **1**
     - ☑️ Dismiss stale reviews on push
   - ☑️ Require status checks to pass before merging
     - Select: **CI** (lint-and-test job)
   - ☑️ Include administrators (optional, enforces PR workflow for everyone)

2. **Optional Enhancements**
   - ☑️ Restrict who can dismiss pull request reviews
     - Specify the core maintainers team
   - ☑️ Require linear history (avoid merge commits)
   - ☑️ Delete branch on merge (automatically clean up merged branches)

### Local Git Flow Conventions

```bash
# Create a feature branch before developing a new feature
git checkout -b feature/my-new-feature

# Run quality gates before committing
make check  # equivalent to make lint && make test

# Push to remote and open a Pull Request
git push origin feature/my-new-feature

# Before merging a Pull Request, ensure:
#   ✓ At least 1 reviewer approval (auto-assigned via CODEOWNERS)
#   ✓ All CI workflows pass
```

### Convenient Setup via gh CLI (Optional)

```bash
# macOS
brew install gh

# Linux (Debian/Ubuntu)
sudo apt-get install gh

# Authenticate and configure branch protection in one command (requires admin privileges)
gh auth login
gh repo edit arbor-Lab/KAG-Pro --add-protected-branch main \
  --required-status-checks ci \
  --strict-required-status-checks \
  --required-linear-history \
  --enforce-admins
```
