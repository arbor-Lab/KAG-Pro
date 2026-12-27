# KAG-Pro

**中文** | [English](README_EN.md)

## Executive Summary (English)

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

面向 K-12 中小学教育的知识增强生成智能问答框架

结合 RAG 检索增强、知识图谱、事实一致性校验与错题诊断，覆盖小学、初中、高中全学科，基于课标大纲构建的本地教材讲义知识库提供可溯源上下文，降低幻觉并支撑学习闭环。

## 能力概览

| 能力 | 说明 |
|---|---|
| 智能问答 | 475 篇本地教材讲义（621,213 字，其中 457 篇按课标大纲由 LLM 合成、18 篇手工整理）、9 个学科（政治/科学综合归入 `general`），覆盖小学至高中，LLM 驱动学段自动识别 |
| 知识图谱 | 168 实体 + 133 关系，支持向量 + 词面 + PPR 图遍历混合重排序与可选桥接扩展 |
| 事实校验 | 声明级拆解 + top-3 证据聚合 + 并发快速判官（`deepseek-chat`），输出可信度与矛盾论断明细 |
| 错题诊断 | 17 种错误类型识别（规则 + 结构化 LLM），兼容中英文学段人设，知识点映射与 BKT/DKT 掌握度追踪 |
| 练习推荐与出卷 | 三层难度递增练习题生成、基于课标知识树的结构化出卷与试卷持久化 |
| 多模态拍题 | 图像上传落盘 + DeepSeek 原生视觉识别题目 → 主链路 RAG/KG/Verifier 闭环解答 |
| 本地嵌入 | `BAAI/bge-large-zh-v1.5` 本地运行，零嵌入 API 调用 |
| DeepSeek 驱动 | 默认主生成 `deepseek-v4-pro`、快速校验 `deepseek-chat`、视觉 `deepseek-flash`，支持 OpenAI 兼容协议 |
| MCP 服务 | 13 个工具（问答 / 诊断 / 推荐 / 出卷 / 图谱 / 多模态），stdio JSON-RPC 协议接入任意 MCP 客户端 |

## 教材语料真实构成（如实披露）

`src/kag_pro/data/textbooks/` 共包含 **475 篇** `.txt` 文档、总计 **621,213 字**（覆盖 9 个学科分类），**并非官方出版社正版教材原文**，真实构成如下：

| 来源类别 | 文件数（占比） | 字数（占比） | 说明 |
|---|---:|---:|---|
| 课标大纲 LLM 合成稿（`gen_*.txt`） | **457 篇**（96.21%） | **607,484 字**（97.79%） | 其中 `generation_manifest.json` 记录 **353 篇** 由 `deepseek-v4-pro` 按课标大纲生成（`fact_checked: true` **196 篇**、`fact_checked: false` **157 篇**）；另 **104 篇** 为早期生成批次（未写入 manifest） |
| 手工整理基础稿（`01_`–`21_`） | **18 篇**（3.79%） | **13,729 字**（2.21%） | 手工编写的数学/物理/化学/科学综合基础讲义 |
| **合计** | **475 篇**（100%） | **621,213 字**（100%） | 切分索引为 **2,606 chunks**（ChromaDB `kagpro_education`） |

## 项目规模

| 维度 | 数值 |
|---|---|
| 教材讲义库 | 475 篇、621,213 字（457 篇课标合成 + 18 篇手工整理）、9 个学科 |
| 向量索引 | **2,606 chunks**（ChromaDB，subject 元数据已审计修正，重建幂等） |
| 知识图谱 | **168 实体、133 关系**（注：2026-12 冻结检索/消融实验基于修复前的 168 实体 / 132 关系图；后续已修复洛伦兹力左手定则与英语名词复数错边） |
| 错误类型 | 17 种 |
| Python 模块 | 73 个（`src/` 目录） |
| MCP 工具 | 13 个 |
| 自动化测试 | **313 个 pytest 用例**（本地全量 **304 passed / 9 skipped**，9 条因未安装本地 CLIP 依赖跳过）+ **28 个 Vitest 前端用例**（6 test files passed） |

## 快速开始

```bash
git clone https://github.com/arbor-Lab/KAG-Pro.git
cd KAG-Pro
pip install -e ".[all]"
cp .env.example .env   # 填入 DeepSeek API Key
python frontend/server.py   # 启动 Web 界面（默认 http://127.0.0.1:7860）
```

如需构建前端 SPA（默认当 `frontend/dist/index.html` 存在时由 FastAPI 直接托管，缺失时自动回退至 `frontend/index.html`）：

```bash
cd frontend/web && npm install && npm run build
```

## 架构

```
学生提问 → 阶段识别(LLM) → 学科过滤 → 向量+词面检索(BGE+ChromaDB) → KG增强(PPR) → 答案生成(DeepSeek) → 事实校验(Verifier)
                                                                            ↓
                                                                    错题诊断 → BKT/DKT掌握度更新 → [相似题目练习]
```

## 项目结构

```
KAG-Pro/
├── frontend/                   # Web 前后端
│   ├── server.py               #   FastAPI 后端（单进程共享 EducationOrchestrator 单例）
│   ├── web/                    #   React + TypeScript + Vite SPA 源码
│   └── index.html              #   单页 HTML 回退界面
├── src/kag_pro/
│   ├── core/                   # RAG 核心管线与持久化
│   │   ├── bootstrap.py        #   PluginRegistry 装配
│   │   ├── loader.py           #   文档加载 (txt/pdf) + 学段/学科推断
│   │   ├── splitter.py         #   中文语义切分
│   │   ├── embedder.py         #   BGE 本地嵌入
│   │   ├── vector_store.py     #   ChromaDB + 学段/学科过滤
│   │   ├── retriever.py        #   向量 + 词面检索
│   │   ├── hybrid_retriever.py #   BM25 / RRF / 条件重排检索器
│   │   ├── generator.py        #   LLM 生成 + 格式化
│   │   ├── verifier.py         #   声明级事实一致性校验
│   │   ├── multimodal_pipeline.py # 多模态图像检索与拍题闭环
│   │   └── paper_store.py      #   试卷 JSON 存储（含 ID 正则与路径边界校验）
│   ├── orchestration/
│   │   └── orchestrator.py     #   事件驱动 EducationOrchestrator
│   ├── diagnosis/              # 错题诊断与知识追踪
│   │   ├── classifier.py       #   17 种错误类型（规则 + 结构化 LLM）
│   │   ├── diagnoser.py        #   诊断引擎 + 中英文学段人设反馈生成
│   │   ├── recommender.py      #   个性化推荐
│   │   └── knowledge_tracing.py #  BKT + DKT（masked BCE + Temperature Scaling）
│   ├── kg/                     # 知识图谱
│   │   ├── graph.py            #   图存储、遍历与 NetworkX PPR
│   │   ├── extractor.py        #   168 实体 / 133 关系手写 K-12 图谱
│   │   ├── kg_retriever.py     #   KG 增强检索 + 可选桥接扩展
│   │   └── structured_extractor.py # LLM 自动结构化抽取
│   ├── stage/                  # 阶段感知
│   │   └── detector.py         #   关键词快路径 + LLM 知识模块分析
│   ├── datasets/               # 外部数据集加载与课标讲义生成
│   │   ├── loader.py           #   Math23K / SC-Ques / 智慧学伴加载器
│   │   └── textbook_generator.py # 按课标大纲生成讲义与校验门控
│   ├── evaluation/             # 评价体系
│   │   └── metrics.py          #   BLEU / BERTScore / t-test / 消融实验
│   ├── mcp_server/             # MCP 服务
│   │   └── server.py           #   13 个工具（stdio JSON-RPC，日志严格走 stderr）
│   └── data/
│       ├── textbooks/          #   475 篇本地教材讲义 + generation_manifest.json
│       └── curriculum_standards.txt
├── benchmarks/                 # 可复现评测脚本、数据集与冻结结果 JSON
└── tests/                      # 313 个 pytest 测试用例
```

## 评测结果（冻结版本，2026-12）

所有数值均直接对应仓库内 `benchmarks/results/*.json` 与脚本输出；未完成外部 API 执行或人工标注的项目均明确标示现状。

### 1. 检索消融

#### 1a. 单跳可答题冷缓存检索（`benchmarks/results/retrieval_frozen_baseline.json`，2,606 chunks，100 道可答题）

| 变体 | Recall@5 | MRR@5 | NDCG@5 | P50 |
|---|---:|---:|---:|---:|
| `dense_only` | 0.8800 | 0.8317 | 0.8374 | 48.2ms |
| `dense_lexical`（线上默认基础检索） | **0.9000** | 0.8642 | 0.8623 | 50.8ms |
| `kg_ppr_lexical`（手写 K-12 图谱） | **0.9000** | **0.8758** | **0.8732** | 56.2ms |

在早期全变体对照实验（`benchmarks/results/retrieval_hybrid_ablation.json`，2,638 chunks）中：`bm25_dense_rrf`（MRR@5 `0.8367`）与 `conditional_rerank`（MRR@5 `0.8517`，P50 `737.8ms`）不及 `dense_lexical`（MRR@5 `0.8642`，P50 `47.2ms`）；`hybrid_rerank`（`bge-reranker-base`）虽将 Recall@5 提至 `0.9100` / MRR@5 `0.8667`，但 P50 飙升至 `785.3ms`（约 15× 延迟代价）；自动抽取图（5,082 实体 `kg_ppr_auto` / 4,999 实体 `kg_ppr_auto_merged`，MRR@5 `0.8703`）亦低于手写图 `kg_ppr_lexical`（MRR@5 `0.8758`）。

#### 1b. 多跳 / 前置依赖 / 易混干扰离线检索难例（`benchmarks/results/hard_multihop_eval.json`，2,606 chunks，60 题 = 45 可答 + 15 近边界超纲，零 LLM 成本）

| 变体 | All-Hop@5 | All-Hop@10 | Partial@5 | Single-Hop MRR@5 | 近边界拒答 AUROC | P50 |
|---|---:|---:|---:|---:|---:|---:|
| `dense_only` | 0.5556 | 0.6889 | 0.7778 | 0.8537 | 0.8919 | 104.2ms |
| `dense_lexical` | 0.5333 | 0.7111 | 0.7778 | 0.9100 | **0.9556** | 110.4ms |
| `bm25_dense_rrf` | **0.6000** | **0.8667** | 0.8222 | 0.9352 | 0.6319 | 107.3ms |
| `kg_ppr_lexical` | 0.5778 | 0.8000 | 0.8222 | **0.9889** | 0.9393 | 117.4ms |
| `kg_ppr_bridge`（启用前置桥接扩展） | **0.6000** | 0.8444 | **0.8481** | **0.9889** | 0.9393 | 194.7ms |
| `kg_ppr_auto_merged_bridge`（4,999 实体） | 0.5333 | 0.8000 | 0.8111 | 0.9630 | 0.9452 | 274.8ms |

分类细目与统计检验（Paired Bootstrap `B=10,000, seed=42, n=45`）：`kg_ppr_bridge` 在 **Prerequisite Chain（`n=15`）** 上将 All-Hop@5 从 `dense_lexical` 的 `0.4000` 提至 **0.8000**（Partial@5 `0.6667 → 0.9000`），但在 **Cross-Concept Synthesis（`n=15`）** 表现偏弱（`0.2667`）；整体 45 题上 `kg_ppr_bridge` vs `dense_lexical` 差值 All-Hop@5 `+0.0667`（95% CI `[-0.1111, +0.2222]`，`p=0.5207`）、Partial@5 `+0.0704`（95% CI `[-0.0074, +0.1519]`，`p=0.0770`），**尚未达到 `p < 0.05` 统计显著性**。本基准仅评测离线检索覆盖率，未调用付费 LLM 跑端到端生成。

### 2. 端到端消融（`benchmarks/results/stage_c_ablation.json` & `stage_c_rejudge_summary.json`，`deepseek-chat` 统一生成与裁判，120 题 = 100 可答 + 20 超纲）

| 变体 | Contains | Cosine | 同源判官正确率 | Faithfulness | 超纲拒答率 | P50 | P95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pure_llm` | 0.8100 | 0.5201 | **0.9950** | 0.6987 | 0.60 | 987.8ms | 3296.4ms |
| `naive_rag` | **0.8700** | **0.5328** | 0.9700 | **0.7795** | **1.00** | 1582.8ms | 2312.1ms |
| `rag_kg_ppr` | 0.8300 | 0.5298 | 0.9550 | 0.7767 | 0.95 | 1599.3ms | 2302.4ms |
| `kag_pro_full` | 0.8200 | 0.5309 | 0.9700 | 0.7778 | **1.00** | 2822.7ms | 3737.7ms |

配对检验（`n=100`）：`kag_pro_full` vs `pure_llm` 的 **Faithfulness +0.0791（Cohen's d=0.541，t-test p=4.96e-07，Wilcoxon p=5.01e-07）** 与超纲拒答率提升（`0.60 → 1.00`）是本轮最明确的正向结论；Cosine `+0.0108`（`p=0.012`，`d=0.257`）显著但效应量小；同源判官分 `-0.025`（t-test `p=0.0584`，Wilcoxon `p=0.0588`，McNemar exact `p=0.125`，Bootstrap 95% CI `[-0.055, -0.005]`）。`kag_pro_full` vs `naive_rag` 各指标均无显著差异。跨家族裁判管线 `benchmarks/rejudge_stage_c.py` 已实现离线统计与盲审导出能力，但外部跨家族裁判尚未调用付费 API 执行（`stage_c_rejudge_summary.json` 中 `n_cross_judged: 0`）。

### 3. 事实校验（`benchmarks/results/verifier_benchmark.json`）

> **标注来源披露（`benchmarks/datasets/verifier_eval.jsonl`）**：`label_source: assistant_hand_labeled_against_store`。共 **30 条** 声明（10 `supported` / 10 `contradicted` / 10 `neutral`），由助手对照已索引教材片段人工标注，**非一线教师独立盲标**。按每答案 3 条声明分组（10 组答案）执行以复现生产批量/并发校验链路，成本按输入 ¥2.0 / 输出 ¥8.0 / 1M tokens 估算。

| 配置 | 模型 | Acc | Macro-F1 | 矛盾 Precision | 矛盾 Recall | 单答案 P50 | 单答案 P95 | 30 条估算成本 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `legacy_top1_serial`（top1 + 串行） | `deepseek-v4-pro` | 0.9000 | 0.8995 | **1.0000** | 0.8000 | 4856.7ms | 9580.0ms | ¥0.0546 |
| `p1_7_top3_batch_fast`（top3 + 批量） | `deepseek-chat` | 0.9333 | 0.9333 | 0.9000 | 0.9000 | 397.6ms | 450.9ms | ¥0.0327 |
| `p1_7_top3_concurrent_fast`（top3 + 8 并发，线上默认） | `deepseek-chat` | **0.9667** | **0.9666** | 0.9091 | **1.0000** | 411.1ms | 490.6ms | ¥0.0361 |
| `plan_b_nli_local`（本地 NLI） | `local-nli` | 0.8000 | 0.8000 | **1.0000** | 0.6000 | **320.9ms** | **429.4ms** | **¥0.0000** |

### 4. 错题诊断与知识追踪

#### 4a. 错题 17 分类（`benchmarks/results/error_diagnosis_benchmark.json`，90 条手工编写 K-12 错题）

| 系统 | Accuracy | Macro-F1 | Weighted-F1 | P50 | 90 条估算成本 |
|---|---:|---:|---:|---:|---:|
| `rule_v1`（离线规则基线） | 0.5444 (54.44%) | 0.4863 | 0.4790 | 0.01ms | ¥0.0000 |
| `structured_llm`（`deepseek-chat`） | **0.9333 (93.33%)** | **0.9323** | **0.9317** | 731.82ms | ¥0.3071 |

#### 4b. 知识追踪去重校准基准（`benchmarks/results/kt_calibration_benchmark_dedup.json`，`n=25,839`）

数据集为 ASSISTments 2009 Skill Builder 子集（`data/kt/as_32m.csv`，仅首次作答）。按 `order_id` 严格去重，从去重前 **195,712** 条有效行中丢弃 **61,161** 条重复行（重复率 **31.25%**），留存 **2,724** 名学生、**133,062** 条交互、**41** 个技能；按学生级 70/10/20 切分（train `1,906` / val `272` / test `546`，零学生重叠），全部模型在完全相同的 `t >= 1` 测试集（**n = 25,839**）上评估，温度缩放（Temperature Scaling）严格仅在验证集（`n = 13,340`）上拟合：

| 模型 | 测试样本 n | AUC | Acc | Brier | NLL | ECE-15 | 温度 T |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bkt_default` | 25,839 | 0.6579 | 0.6729 | 0.2127 | 0.6256 | 0.1106 | — |
| `bkt_em` | 25,839 | 0.6661 | 0.7142 | 0.1968 | 0.5807 | 0.0272 | — |
| `dkt_masked_raw` | 25,839 | **0.7321** | **0.7369** | 0.1816 | 0.5430 | **0.0127** | 1.0000 |
| `dkt_masked_calibrated` | 25,839 | **0.7321** | **0.7369** | **0.1815** | **0.5427** | 0.0131 | 1.0859 (`1.085854`) |

> **口径纠偏说明**：
> - 修复前旧基线 `kt_benchmark.json`（未去重 `n=40,813`、45 技能、未加 mask 的全技能 BCE 损失）曾报告 `bkt_em` AUC `0.7393` / Brier `0.1816`、`dkt` AUC `0.7715` / Acc `0.6795` / Brier `0.2373`；未去重修复版 `kt_calibration_benchmark.json`（`n=40,863`）因多技能重复 `order_id` 行泄漏产生虚高指标（AUC `0.8825` / Brier `0.1212`）。
> - 按 `order_id` 去重后，虚高泄漏完全消除：`dkt_masked_raw` 与 `dkt_masked_calibrated` 在 AUC（`0.7321` vs `0.6661`）、Acc（`0.7369` vs `0.7142`）、Brier（`0.1815` vs `0.1968`）、NLL（`0.5427` vs `0.5807`）和 ECE-15（`0.0127`/`0.0131` vs `0.0272`）上全面优于 `bkt_em`；温度缩放（`T=1.0859`）小幅降低验证集 NLL（`0.553469 → 0.552731`）与测试集 NLL/Brier，但测试集 ECE-15 略微由 `0.0127` 变至 `0.0131`（已接近校准下界，不宜夸大温度缩放增益）。

### 5. 服务压测（单进程 uvicorn，M 系列 Mac，2,606 chunks，`load_test_report_tier1.json` & `load_test_report_tier2.json`）

| 层级 | 配置 | 结果 |
|---|---|---|
| Tier 1（`KAG_LLM_STUB=1`，只压本地链路） | 5 / 10 / 20 并发 × 30s | QPS **56.68 / 56.80 / 64.11**，错误率 0%，P50 **85.7 / 180.4 / 314.9ms**，RSS 峰值 **690.9MB** |
| Tier 2（真实链路，3 并发 × 15 条，同场同进程） | `verify=false` | P50 21.8s / P95 44.8s / mean 24.4s，0 错误，LLM 占 99.8% |
| Tier 2（同一批查询，紧接着跑） | `verify=true` | P50 20.6s / P95 74.1s / mean 30.2s，0 错误，verifier 均值 **2.03s，占 7.3%**，LLM 占 92.5% |
| Tier 2（同场差值） | `verify=true − false` | P50 **−1.18s**（0.95×）、P95 +29.2s；差值被 LLM 抖动主导（单条 LLM 4.9–155.4s），verifier 成本以分段均值 2.03s 为准 |

### 6. 工程化

- 容器化：CPU-only torch 镜像 2.47GB（权重走 volume 挂载），`docker compose up -d` → `healthy`，容器内 `/api/query` 200。
- 索引写入幂等：chunk id 由 `md5(text)_{batch_index}` 改为 `md5(text)`，重建 2,606 条不增长（`benchmarks/results/subject_metadata_fix.json`）。

## 已知局限（如实记录）

1. **语料性质**：475 篇本地教材库中 97.79% 字数（457 篇）为按课标大纲由 LLM 合成的讲义稿，其中 `generation_manifest.json` 记录的 353 篇内仍有 157 篇 `fact_checked=false`、另有 104 篇早期稿未入清单，不能等同于正版教材权威语料。
2. **单跳端到端天花板效应**：Stage C 单跳 100 题对 `deepseek-chat` 偏易（`pure_llm` 判官分 `0.995`），多跳难例目前仅完成离线检索评测（`hard_multihop_eval.json`，`n=45` 总体提升未达 `p<0.05`），端到端生成评测待后续独立执行。
3. **裁判同源与人工盲审待完成**：Stage C 生成与判官同源（均为 `deepseek-chat`），存在同源偏好；跨家族裁判管线尚未调用外部付费 API（`n_cross_judged: 0`），20 条分层人工盲审材料已生成待用户本人盲标（见 `benchmarks/human_audit/`）。
4. **Verifier 标注局限**：`verifier_eval.jsonl`（30 条）由助手对照已索引教材片段人工标注（`assistant_hand_labeled_against_store`），样本量小且非一线教师盲标。
5. **长答案指标与延迟方差**：Exact Match 在长解释型答案上恒为 0；Tier 2 压测中 `deepseek-v4-pro` 单次延迟在 4.9–155.4s 间抖动，单进程 CPU（BGE 编码 + GIL）在 10 并发附近趋于饱和，多 worker / 独立 embedding 服务未验证。

## 技术栈

| 组件 | 选型 |
|---|---|
| LLM | DeepSeek（`.env.example` 默认：`deepseek-v4-pro` 主生成 / `deepseek-chat` 快速校验 / `deepseek-flash` 视觉） |
| 嵌入 | `BAAI/bge-large-zh-v1.5`（本地） |
| 向量库 | ChromaDB |
| 知识图谱 | 自研轻量图引擎 + NetworkX PPR |
| 后端 | FastAPI + uvicorn |
| 前端 | React + TypeScript + Vite SPA（`frontend/web/` → `frontend/dist/`，保留 `frontend/index.html` 回退） |

## 外部数据集加载支持

仓库在 `src/kag_pro/datasets/loader.py` 中提供以下外部教育数据集加载器（外部数据文件需按来源自行获取，不随仓分发），以及 KT 评测使用的 ASSISTments 2009 子集（`data/kt/as_32m.csv`）：

| 数据集 | 规模 | 学科 / 用途 | 加载器位置 |
|---|---|---|---|
| Math23K | ~23K（训练 22,162） | 中文数学应用题 | `Math23KLoader` (`src/kag_pro/datasets/loader.py`) |
| SC-Ques | ~289K | 英语完形/选词填空 | `SCQuesLoader` (`src/kag_pro/datasets/loader.py`) |
| 智慧学伴 K-12 | ~314K | 7 科多学科测评 | `src/kag_pro/datasets/loader.py` |
| ASSISTments 2009 子集 | 去重后 133,062 交互 / 2,724 学生 | BKT / DKT 知识追踪评测 | `benchmarks/results/kt_calibration_benchmark_dedup.json` |

## 许可

MIT

## CI/CD 与分支保护

### 当前状态

- ✅ GitHub Actions 已部署：`.github/workflows/ci.yml`（PR + main 推送触发）
- ✅ 测试覆盖：ruff lint + pytest（多 Python 版本矩阵：3.11 / 3.12）
- ✅ CODEOWNERS 已启用：核心模块变更自动分配 Reviewer (@arbor-Lab)

### 推荐配置（仓库管理员）

1. **启用分支保护规则**（Settings → Branch protection rules）
   - Protected branch: `main`
   - ☑️ Require a pull request before merging
     - ☑️ Require approvals: **1**
     - ☑️ Dismiss stale reviews on push
   - ☑️ Require status checks to pass before merging
     - Select: **CI** (lint-and-test job)
   - ☑️ Include administrators（可选，强制所有人遵守 PR 流程）

2. **可选增强**
   - ☑️ Restrict who can dismiss pull request reviews
     - 指定核心维护者团队
   - ☑️ Require linear history（避免 merge commit）
   - ☑️ Delete branch on merge（自动清理已合入分支）

### Git Flow 本地规范

```bash
# 开发新功能前创建独立分支
git checkout -b feature/my-new-feature

# 开发完成并提交前执行质量门控
make check  # 等价于 make lint && make test

# 推送到远程并发起 Pull Request
git push origin feature/my-new-feature

# 合并请求前确保：
#   ✓ 至少 1 名 Reviewer 审批（CODEOWNERS 自动分配）
#   ✓ CI workflow 全部通过
```

### 安装 gh CLI 便捷配置（可选）

```bash
# macOS 用户
brew install gh

# Linux (Debian/Ubuntu)
sudo apt-get install gh

# 认证后一键配置分支保护（需管理员权限）
gh auth login
gh repo edit arbor-Lab/KAG-Pro --add-protected-branch main \
  --required-status-checks ci \
  --strict-required-status-checks \
  --required-linear-history \
  --enforce-admins
```
