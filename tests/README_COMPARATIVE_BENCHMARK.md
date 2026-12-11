# KAG-Pro 教育智能体对比测试框架使用指南

## 概述

本测试框架用于对 **KAG-Pro** 与主流中文 AI 教育智能体（豆包拍题答疑、DeepSeek、作业帮等）进行系统化的多维度对比评估。测试覆盖六大核心维度：问题理解准确性、答案质量与正确性、教学解释清晰度、响应速度、错误诊断能力、个性化推荐效果。

---

## 架构说明

### 核心模块

1. **`comparative_benchmark.py`** - 基准测试引擎
   - `ComparativeBenchmark` 类：封装 RAGPipeline 查询和诊断接口
   - 自动化 Latency 采集、结果保存、报告生成

2. **`benchmark_metrics.py`** - 评估指标系统
   - 定义六大维度的权重配置
   - 计算加权总分函数

3. **`scoring_rubrics.py`** - 评分标准细则
   - 1-5 分制详细评判准则
   - 每个维度的人工评估指引

4. **`test_cases.py`** （待实现）- 标准化测试案例库
   - 6 大学科题目集合（数学 60 题、语文 40 题、英语 40 题、物理 30 题、化学 30 题、生物 20 题）

---

## 快速开始

### 1. 运行示例测试

```bash
cd KAG-Pro
python tests/comparative_benchmark.py
```

这将执行 4 个示例测试案例并生成以下输出：
- `data/benchmark_results.json`：原始数据
- `reports/comparative_analysis.md`：Markdown 格式分析报告

### 2. 查看生成的报告

```bash
# 查看量化性能汇总
cat reports/comparative_analysis.md

# 查看详细原始数据
cat data/benchmark_results.json | jq '.results[] | {test_id, subject, latency}'
```

### 3. 添加自定义测试案例

在 `tests/comparative_benchmark.py` 文件底部的 `SAMPLE_TEST_CASES` 列表中追加新条目：

```python
{
    "id": "math_003",  # 唯一 ID
    "subject": "数学",
    "grade_level": "高一",  # primary/middle/high
    "difficulty": "困难",
    "question": "求函数 f(x)=x³-3x+1 的导数",
    "student_answer": "f'(x)=3x²+1",  # 故意错误的答案
    "correct_answer": "f'(x)=3x²-3",
    "knowledge_point": "多项式求导法则",
    "common_mistakes": ["忘记常数项求导为 0", "指数运算规则错误"],
}
```

### 4. 运行批量测试

修改脚本顶部的测试用例数量后重新运行：

```bash
python tests/comparative_benchmark.py
```

---

## 六大评估维度详解

### 1. 问题理解准确性 (权重 15%)

**评估目标**：AI 是否能正确识别学生问题的意图、题型和关键条件

**评分标准**：
- 5 分：完全理解，准确提取所有隐含条件
- 3 分：基本理解，但遗漏次要细节
- 1 分：严重误解题意

**自动化指标**：
- 关键词覆盖率（Question→Answer 中的术语重合度）
- 条件完整性检查（是否覆盖题干中的所有已知量）

### 2. 答案质量与正确性 (权重 25%)

**评估目标**：回答的事实正确性和逻辑严谨性

**评分标准**：
- 5 分：完全正确，推导步骤完整无瑕疵
- 3 分：答案正确但过程有 minor 错误
- 1 分：答案错误或严重偏离

**自动化指标**：
- 数值答案比对（数值误差<0.1%）
- 公式一致性检查（LaTeX 格式验证）

### 3. 教学解释清晰度 (权重 20%)

**评估目标**：解释的语言是否易懂、步骤是否详尽

**评分标准**：
- 5 分：生动有趣，完美适配学段，步骤详尽
- 3 分：基本清楚但可能过于复杂或简略
- 1 分：混乱无序，无法帮助学生理解

**手工评估流程**：
1. 由学科教师对照 rubric 打分
2. 计算词汇难度（Flesch-Kincaid 中文版）
3. 统计步骤数量（>=3 步为佳）

### 4. 响应速度 (权重 10%)

**评估目标**：API 调用延迟和首字生成时间

**评分标准**：
- 5 分：≤2 秒
- 3 分：3-7 秒
- 1 分：>12