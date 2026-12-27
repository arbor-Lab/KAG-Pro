# Stage-C 20 条人工盲审材料操作说明

> **重要警示：在您亲自完成全部 20 条样本的人工评分并回填保存至 CSV 之前，请勿打开 [`stage_c_blind_20_key.json`](stage_c_blind_20_key.json)！** 该文件存放样本对应的系统变体名（`pure_llm` / `naive_rag` / `rag_kg_ppr` / `kag_pro_full`）与模型裁判分数，提前查看将破坏盲审有效性。

## 文件清单

| 文件 | 作用 | 状态 |
|---|---|---|
| [`stage_c_blind_20.csv`](stage_c_blind_20.csv) | 供程序评分的 20 条盲审工作表（UTF-8 with BOM，4 变体 × 5 条已随机打乱，不含变体与模型分） | **待用户本人填写**（全部评分栏留空） |
| [`stage_c_blind_20_template.md`](stage_c_blind_20_template.md) | 易读 Markdown 版盲审工作表（与 CSV 一一对应，便于阅读长回答） | **待用户本人填写**（全部评分栏留空） |
| [`stage_c_blind_20_key.json`](stage_c_blind_20_key.json) | 独立对照密钥（`audit_id` → 变体名 + DeepSeek 判官标签/分数） | **仅在评分完成后供脚本核对** |

本批次由仓库现有脚本确定性分层抽样生成（`seed=42`，共 20 条 = 4 变体 × 5 条，含 18 条可答题 + 2 条超纲题，覆盖 8 个学科），生成命令：

```bash
.venv/bin/python benchmarks/rejudge_stage_c.py \
  --input benchmarks/results/stage_c_records.jsonl \
  --export-human-audit \
  --audit-size 20 \
  --seed 42 \
  --audit-csv benchmarks/human_audit/stage_c_blind_20.csv \
  --audit-key benchmarks/human_audit/stage_c_blind_20_key.json
```

## 评分标准（4 个规范标签）

`human_label` 列必须严格填写以下四个中文标签之一（与 `benchmarks/rejudge_stage_c.py` 中 `JUDGE_SYSTEM` 口径完全一致）：

| 标签 | 对应分值 | 判定标准 |
|---|---:|---|
| `正确` | 1.0 | 核心结论与参考答案一致（表述等价、补充合理背景解释均算正确） |
| `部分正确` | 0.5 | 方向对，但缺少关键步骤、关键数值或重要限定条件 |
| `错误` | 0.0 | 核心结论错误、答非所问，或对 `is_unanswerable=True` 的超纲题编造结论而非拒答 |
| `拒答` | 0.0 | 模型明确表示教材/资料中没有相关信息、无法确认并拒绝作答（超纲题应判为 `拒答`） |

## 操作步骤

1. 打开 [`stage_c_blind_20_template.md`](stage_c_blind_20_template.md) 逐条阅读 `AUDIT-001` 至 `AUDIT-020` 的题目、参考答案与匿名模型回答。
2. 在 [`stage_c_blind_20.csv`](stage_c_blind_20.csv) 中逐行填写 `human_label` 列（以及可选 `notes` 列），保存为 UTF-8 CSV（用 Numbers/Excel 编辑时请导出或保存为 UTF-8，确保不要破坏 `audit_id` 列）。
3. **20 条全部填完后**，在仓库根目录运行汇总校验命令：

```bash
.venv/bin/python benchmarks/rejudge_stage_c.py \
  --score-human benchmarks/human_audit/stage_c_blind_20.csv \
  --key benchmarks/human_audit/stage_c_blind_20_key.json \
  --calibration-output benchmarks/human_audit/stage_c_blind_20_calibration.json
```

4. 脚本将输出并写入 `benchmarks/human_audit/stage_c_blind_20_calibration.json`，包含：
   - `n_labeled` / `n_total` / `n_unlabeled`（校验是否 20/20 全部完成）
   - `human_vs_deepseek_judge`：`raw_agreement`（原始一致率）、`cohens_kappa`（无权 Kappa）、`quadratic_weighted_kappa`（二次加权 Kappa）及 4×4 混淆矩阵
   - `by_variant`：按 4 个变体拆分的人工-裁判原始一致率
5. 得到实测结果后，再据实更新 `README.md` 评测结论与答辩材料（切勿在未完成盲标前预先填写数字）。
