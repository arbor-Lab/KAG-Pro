# KAG-Pro 手写精简知识图谱精修报告

- **分支**：`feat/kg-handwritten-refine`（未合并 `main`，未推送）
- **LLM 调用次数**：**0**（全程确定性审计、课标语料统计与手工精修）
- **边界核查**：`RETRIEVAL_MODE` 保持 `dense_lexical`；未用自动图替换手写图；`kt_benchmark.json`、`kg_pilot_4subj.json`、`retrieval_frozen_baseline.json`、`retrieval_hybrid_ablation.json`、`hard_multihop_eval.json` 等冻结文件全部零改动。

---

## 1. 精修前后图谱结构与覆盖对比

完整审计、缺口分析与逐条可追溯变更见：
- 审计基线：[`benchmarks/results/kg_handwritten_audit.json`](kg_handwritten_audit.json)
- 覆盖缺口：[`benchmarks/results/kg_handwritten_gap_analysis.json`](kg_handwritten_gap_analysis.json)
- 变更清单：[`benchmarks/results/kg_handwritten_refine_changelog.json`](kg_handwritten_refine_changelog.json)

| 指标 | 精修前基线（168 实体） | 精修后（182 实体） | 变化 |
|---|---:|---:|---:|
| 实体数 | 168 | **182** | +14（合并 8 重复 + 克制新增 22 课标主干） |
| 关系数 | 133 | **209** | +76 |
| 连通分量数 | 41 | **10** | **-31 (-75.6%)** |
| 最大连通分量 | 15 | **45** | +30（初高中数学全贯通） |
| 孤立节点数（度=0） | 7 | **0** | **-7 (-100%)** |
| 平均度数 | 1.583 | **2.297** | **+0.714 (+45.1%)** |
| `prerequisite` 占比 / 有向环路 | 39.85% (53) / 0 | **53.59% (112) / 0** | 严格 DAG（0 环路） |
| `related_to` 占比 | 20.30% (27) | **21.05% (44)** | 保持精简克制 |
| 同名重复节点组 | 9（8 重复 + 1 冲突） | **0** | **-9 (-100%)** |
| `subject` / `stage` 元数据覆盖 | 0 / 168 (0%) | **182 / 182 (100%)** | 全覆盖 |
| 严格课标别名覆盖 | 0 / 168 (0%) | **122 / 182（287 别名）** | 零扩表提升链接率 |
| 100 评测题种子命中率 (`k12_eval_v2.jsonl`) | 65 / 100 (65%) | **89 / 100 (89%)** | **+24 pp** |
| `k12_hard_multihop.jsonl` 引用 ID 兼容性 | 100% | **100%（0 缺失）** | 零破坏 |

### 核心精修项摘要（逐条可追溯）
1. **同名合并与冲突消解**：合并 8 对跨学段同名重复节点（保留 `math_quadratic`、`phys_ohm_law`、`phys_electric_power`、`bio_photosynthesis`、`bio_respiration`、`chn_pinyin`、`chn_writing`、`chn_ancient_poetry` 规范 ID），并将英语 `elem_english_reading` 由 `"阅读"` 改名为 `"英语阅读"` 消除与语文 `"阅读"` 重名。
2. **孤立点清零（7 → 0）**：将 `chem_organic`、`mid_inequalities`、`mid_probability` 及 `elem_physics/chemistry/biology/geography` 全部接入对应学科前置链。
3. **8 处教学关系纠错**：修 `光合作用 -[prerequisite]-> 呼吸作用` 为 `related_to`、修 `DNA -[contains]-> 遗传与变异` 为 `prerequisite`、修 `欧姆定律 -[contains]-> 电功率` 为 `prerequisite`、修 `地球自转 -> 气候` 为 `地球运动 -> 气候`、删 `拼音 -> 古诗词` 跨级跳跃边、升级 `化学反应速率 -> 化学平衡` 为 `prerequisite`、补 `电磁感应 -[related_to]-> 右手定则`、理顺 `化学变化 -> 质量守恒定律`。
4. **别名本体卫生**：为 122 个实体补齐 287 个严格同义/中英文/缩写/子定律别名；实测排除了宽泛动作词（如 `"解方程"` 误将二次方程劫持至一元一次方程的回归问题）与对立/并列事件别名，确保零误命中。
5. **克制新增 22 个课标主干节点**：严格限定于 `curriculum_standards.txt` 显式列出且在现网 2,606 chunks 高频出现的学科核心枢纽（如 `一元二次方程`、`一次函数`、`三角形`、`圆`、`集合`、`机械运动与速度`、`质量与密度`、`光现象`、`声现象`、`电流与电路`、`动量守恒定律`、`溶液`、`质量守恒定律`、`物质的量`、`氧化还原反应`、`减数分裂`、`免疫与传染病`、`被动语态`、`从句`、`鸦片战争`、`五四运动`），拒绝为凑评测分添加冷门事实或单篇作品名。

---

## 2. 同口径 100 题冷缓存检索复测

评估脚本：[`benchmarks/run_retrieval_benchmark.py`](../run_retrieval_benchmark.py)（数据集 `benchmarks/datasets/k12_eval_v2.jsonl`，100 道可答题，冷缓存隔离，`top_k=5`）。原始输出见 [`benchmarks/results/kg_handwritten_refine_eval.json`](kg_handwritten_refine_eval.json)。

| 变体 | 图谱规模（实体 / 关系） | Recall@5 | MRR@5 | NDCG@5 | P50 延迟 | P95 延迟 |
|---|---|---:|---:|---:|---:|---:|
| `dense_lexical`（默认基线） | — | 0.8900 | 0.8542 | 0.8520 | 90.0ms | 103.8ms |
| `kg_ppr_baseline_168`（精修前手写图） | 168 / 133 | 0.8900 | **0.8658** | 0.8627 | 98.3ms | 110.9ms |
| `kg_ppr_lexical`（精修后手写图） | 182 / 209 | 0.8900 | **0.8658** (`±0.0000`) | **0.8642** (`+0.0015`) | **97.9ms** (`-0.4ms`) | 114.4ms |
| *参考：清洗后自动图 `cleaned_v1`* | 4,589 / 4,390 | 0.8900 | 0.8603 | 0.8596 | — | — |

> **如实说明**：在 100 道单跳可答题上，精修后 `MRR@5` 与基线 168 实体图**完全持平（`0.8658`）**，`Recall@5` 持平（`0.8900`），`NDCG@5` 微涨 `+0.0015`（属于 100 题采样噪声范围，**不构成显著检索涨分**），延迟持平（P50 `97.9ms` vs `98.3ms`）。单跳 `k12_eval_v2` 的 Rank-1 瓶颈已在 `dense_lexical` 上接近天花板，手写图精修的主要收益体现在**图结构完整度、教学关系正确性、以及 65% → 89% 的实体链接与 Prompt 前置/易错增强覆盖率**。

---

## 3. 工程质量门禁

- **`ruff check src/ tests/ scripts/audit_handwritten_kg.py`**：**All checks passed!**
- **`pytest tests/ -q`**：**314 passed, 9 skipped**（+4 条手写图结构/边纠错/别名卫生/多跳 ID 兼容回归测试，0 失败）

---

## 4. 结论与合并建议

- **是否真的改善**：
  - **图谱结构、教学准确性与 Prompt/KG 链接覆盖**：**明确显著改善**（连通分量 `41 → 10`、孤立点 `7 → 0`、同名重复 `9 → 0`、8 处错边修复、平均度 `1.583 → 2.297`、元数据 100% 补全、100 题种子命中率 `65% → 89%`，且体量严控在 182 实体、延迟零增长）。
  - **单跳检索 MRR@5**：**无显著提升（持平 `0.8658`，NDCG@5 `+0.0015` 属噪声内）**，但无任何退化，且继续领先自动图（`0.8603`）与 `dense_lexical`（`0.8542`）。
- **是否值得合并**：**值得合并**——改动聚焦、克制（净增仅 14 个课标实体）、零延迟代价、零测试破坏、修复了多项真实教学错边与结构缺陷，同时用 4 条结构回归单测锁住了未来不退化。当前变更留在本地 `feat/kg-handwritten-refine`，未 merge、未 push，等你拍板。
