# KAG-Pro

面向 K-12 中小学教育的知识增强生成智能问答框架

结合 RAG 检索增强、知识图谱和错题诊断，覆盖小学、初中、高中全学科，为大模型提供权威教材知识上下文，降低幻觉，提升准确率。

## 能力概览

| 能力 | 说明 |
|---|---|
| 智能问答 | 475 篇教材、约 62.1 万字、9 个学科（政治/科学综合归入 general），覆盖小学至高中，LLM 驱动学段自动识别 |
| 知识图谱 | 168 实体 + 132 关系，向量 + 图遍历混合重排序 |
| 错题诊断 | 17 种错误类型识别，知识点映射，个性化反馈 |
| 练习推荐 | 三层难度递增练习题生成，点击按钮即出 |
| 本地嵌入 | BGE-large-zh 本地运行，零 API 调用 |
| DeepSeek 驱动 | LLM 生成使用 DeepSeek，支持 OpenAI 兼容协议 |
| MCP 服务 | 13 个工具（问答 / 诊断 / 推荐 / 出卷 / 图谱 / 多模态），可被任意 MCP 兼容客户端调用 |

## 项目规模

| 维度 | 数值 |
|---|---|
| 教材 | 475 篇、约 62.1 万字、9 个学科 |
| 向量索引 | **2,606 chunks**（ChromaDB，subject 元数据已审计修正） |
| 知识图谱 | 168 实体、132 关系 |
| 错误类型 | 17 种 |
| Python 模块 | 73 个 |
| MCP 工具 | 13 个 |
| 测试用例 | 259 个（本地全量 **250 passed / 9 skipped**） |

## 快速开始

```bash
git clone https://github.com/arbor-Lab/KAG-Pro.git
cd KAG-Pro
pip install -e ".[all]"
cp .env.example .env   # 填入 DeepSeek API Key
python frontend/server.py   # 启动 Chat 界面
```

## 架构

```
学生提问 → 阶段识别(LLM) → 学科过滤 → 向量检索(BGE+ChromaDB) → KG增强 → 重排序 → 答案生成(DeepSeek) → 事实校验
                                                                       ↓
                                                               错题诊断 → 知识回顾 → [相似题目练习]
```

## 项目结构

```
KAG-Pro/
├── frontend/                   # ChatGPT 风格 Web 界面
│   ├── server.py               #   FastAPI 后端
│   └── index.html              #   单页前端
├── src/kag_pro/
│   ├── core/                   # RAG 核心管线
│   │   ├── loader.py           #   文档加载 (txt/pdf) + 学段/学科推断
│   │   ├── splitter.py         #   中文语义切分
│   │   ├── embedder.py         #   BGE 本地嵌入
│   │   ├── vector_store.py     #   ChromaDB + 学段/学科过滤
│   │   ├── retriever.py        #   检索策略
│   │   ├── generator.py        #   LLM 生成 + 格式化
│   │   ├── verifier.py         #   事实一致性校验
│   │   └── pipeline.py         #   管线编排
│   ├── diagnosis/              # 错题诊断
│   │   ├── classifier.py       #   17 种错误类型
│   │   ├── diagnoser.py        #   诊断引擎 + 反馈生成
│   │   ├── recommender.py      #   个性化推荐
│   │   └── knowledge_tracing.py #  BKT + DKT 知识追踪
│   ├── kg/                     # 知识图谱
│   │   ├── graph.py            #   图存储与遍历
│   │   ├── extractor.py        #   实体关系构建
│   │   ├── kg_retriever.py     #   KG 增强检索 + 重排序
│   │   └── auto_extractor.py   #   自动实体抽取
│   ├── stage/                  # 阶段感知
│   │   └── detector.py         #   LLM 知识模块分析
│   ├── datasets/               # 外部数据集加载
│   │   ├── loader.py           #   Math23K / SC-Ques / 智慧学伴
│   │   └── textbook_generator.py # 278 知识点自动生成
│   ├── evaluation/             # 评价体系
│   │   └── metrics.py          #   BLEU / BERTScore / t-test / 消融实验
│   ├── mcp_server/             # MCP 服务
│   │   └── server.py           #   13 个工具（stdio transport）
│   └── data/
│       ├── textbooks/          #   475 篇教材
│       └── curriculum_standards.txt
└── tests/                      # 259 个测试用例
```

## 评测结果（冻结版本，2026-12）

所有数字均可由仓库内脚本 + `benchmarks/results/*.json` 复现；未测的项目一律标注"未验证"。

### 1. 检索消融（冷缓存隔离，100 道可答题）

| 变体 | Recall@5 | MRR@5 | NDCG@5 | P50 |
|---|---|---|---|---|
| `dense_only` | 0.8800 | 0.8317 | 0.8374 | 48.2ms |
| `dense_lexical`（线上默认） | **0.9000** | 0.8642 | 0.8623 | 50.8ms |
| `kg_ppr_lexical`（168 手写图） | **0.9000** | **0.8758** | 0.8732 | 56.2ms |

`BM25+RRF`、`bge-reranker` 与自动抽取图（5,082 实体）均为负结果，详见 `benchmarks/results/` 下的对照数据。

### 2. 端到端消融（End-to-End Ablation）（`deepseek-chat` 统一生成，120 题 = 100 可答 + 20 超纲）

| 变体 | Contains | Cosine | 判官正确率 | Faithfulness | 超纲拒答率 | P50 | P95 |
|---|---|---|---|---|---|---|---|
| `pure_llm` | 0.8100 | 0.5201 | **0.9950** | 0.6987 | 0.60 | 987.8ms | 3296.4ms |
| `naive_rag` | **0.8700** | 0.5328 | 0.9700 | 0.7795 | **1.00** | 1582.8ms | 2312.1ms |
| `rag_kg_ppr` | 0.8300 | 0.5298 | 0.9550 | 0.7767 | 0.95 | 1599.3ms | 2302.4ms |
| `kag_pro_full` | 0.8200 | 0.5309 | 0.9700 | 0.7778 | **1.00** | 2822.7ms | 3737.7ms |

配对检验（n=100）：`kag_pro_full` vs `pure_llm` 的 **Faithfulness +0.0791（Cohen's d=0.541，p=4.96e-07）** 是本轮最硬的正向结论；Cosine +0.0108（p=0.012，d=0.257）显著但效应小；判官正确率 -0.025（p=0.058）。`kag_pro_full` vs `naive_rag` 各指标无显著差异。

### 3. 事实校验（Verifier，30 条人工标注）

| 配置 | Acc | 矛盾召回 | 单答案 P50 |
|---|---|---|---|
| 推理模型 + top1 + 串行 | 0.9000 | 0.8000 | 4856.7ms |
| 快速判官 + top3 + 8 并发（线上默认） | **0.9667** | **1.0000** | **411.1ms** |

### 4. 错题诊断与知识追踪

| 任务 | 结果 |
|---|---|
| 错题分类（90 条） | 规则 54.4% → 结构化 LLM **93.3%**（Macro-F1 0.9323） |
| KT（同分母 n=40,813） | BKT-EM AUC 0.7393 / Brier **0.1816**；DKT AUC **0.7715** / Brier 0.2373 |

### 5. 服务压测（单进程 uvicorn，M 系列 Mac，2,606 chunks）

| 层级 | 配置 | 结果 |
|---|---|---|
| Tier 1（stub LLM，只压本地链路） | 5 / 10 / 20 并发 × 30s | QPS 56.7 / 56.8 / 64.1，错误率 0%，P50 85.7 / 180.4 / 314.9ms，RSS 峰值 ≈690MB |
| Tier 2（真实链路，3 并发 × 15 条，同场同进程） | `verify=false` | P50 21.8s / P95 44.8s / mean 24.4s，0 错误，LLM 占 99.8% |
| Tier 2（同一批查询，紧接着跑） | `verify=true` | P50 20.6s / P95 74.1s / mean 30.2s，0 错误，verifier 均值 **2.03s，占 7.3%**，LLM 占 92.5% |
| Tier 2（同场差值） | `verify=true − false` | P50 **−1.18s**（0.95×）、P95 +29.2s；差值被 LLM 抖动主导（单条 LLM 4.9–155.4s），verifier 成本以分段均值 2.03s 为准 |

### 6. 工程化

- 容器化：CPU-only torch 镜像 2.47GB（权重走 volume 挂载），`docker compose up -d` → `healthy`，容器内 `/api/query` 200。
- 索引写入幂等：chunk id 由 `md5(text)_{batch_index}` 改为 `md5(text)`，重建 2606 条不增长。

## 已知局限（如实记录）

1. 端到端题集对 `deepseek-chat` 偏易（`pure_llm` 判官分 0.995），存在天花板效应；要拉开准确率差距需更难的教材细节题集。
2. 生成与判官同源（均为 `deepseek-chat`），判官存在同源偏好，20 条判官结论的人工抽检尚未完成。
3. Exact Match 在长解释型答案上恒为 0，仅 Contains / Cosine / 判官分有区分度。
4. Tier 2 已同场重跑（同一 uvicorn 进程、同一批 15 条查询），但 `deepseek-v4-pro` 单次延迟在 4.9–155.4s 之间抖动，E2E 差值被 LLM 方差淹没；verifier 的成本口径取分段均值（2.03s，占 7.3%），不是 E2E 差值。
5. 单进程 CPU（BGE 编码 + GIL）在 10 并发即饱和，多 worker / 独立 embedding 服务未验证。

## 技术栈

| 组件 | 选型 |
|---|---|
| LLM | DeepSeek V4 Pro |
| 嵌入 | BAAI/bge-large-zh-v1.5 (本地) |
| 向量库 | ChromaDB |
| 知识图谱 | 自研轻量图引擎 |
| 后端 | FastAPI + uvicorn |
| 前端 | 单页 HTML (ChatGPT 风格) |

## 外部数据集

详见 [DATA_MANIFEST.md](DATA_MANIFEST.md)

| 数据集 | 数量 | 学科 |
|---|---|---|
| Math23K | 22K | 数学 |
| SC-Ques | 289K | 英语 |
| 智慧学伴 K-12 | 314K | 7 科 |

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
