# KAG-Pro 90 秒线上演示脚本与离线备用视频录制清单

> **自动录屏可行性说明**：本机环境核验无 `playwright` 与 `ffmpeg`，且离线桩模式（`KAG_LLM_STUB=1`）仅输出压测占位文案，真实问答、事实核验与错题诊断效果需连接 DeepSeek 付费 API。为保证演示真实性与画面清晰度，**不生成低质占位视频**，请使用本清单在真实 API 环境下由本人亲自完成一次 90 秒备用视频录制。

---

## 一、90 秒线上实时演示脚本（精控 4 段）

适用场景：线上复试屏幕共享演示（推荐浏览器缩放 **110%–125%**，窗口宽度 **≥ 1280px**，以触发右侧固定停靠的 `溯源与核验` 面板）。

### 0:00–0:15｜开场定位与系统现状（15 秒）

- **UI 路径**：浏览器打开 `http://127.0.0.1:7860`，停留在 `智能问答` 欢迎页，目光指向左下角绿色健康状态栏（`已索引 2606 块`）及左侧四个工作台入口（`智能问答` / `知识图谱` / `学情与错题本` / `组卷与收藏`）。
- **核心亮点**：单进程 FastAPI + React/TypeScript SPA + 插件化 `EducationOrchestrator` 单例架构，本地 `BGE-large-zh` 向量索引 2,606 chunks，不依赖外部嵌入 API。
- **中文讲稿要点**：
  > 「这是我独立开发的 K-12 教育知识增强框架 KAG-Pro。界面左下角可以看到本地 ChromaDB 已索引 2,606 个教材切片（由 457 篇按课标大纲合成讲义与 18 篇手工稿构成），核心将混合检索、168 节点手写知识图谱、声明级事实核验和错题知识追踪整合到同一个闭环工作台里。」
- **English Key Points**：
  > "This is KAG-Pro, a K-12 educational RAG framework combining local BGE-large-zh retrieval (2,606 chunks from 457 curriculum-synthesized drafts and 18 hand-curated notes), a 168-entity Knowledge Graph with PPR, claim-level factual verification, and BKT/DKT mastery tracking in one unified workspace."

### 0:15–0:45｜核心问答 + 知识图谱增强 + 声明级事实核验（30 秒）

- **UI 路径**：
  1. 在欢迎页直接点击第一张快捷卡片 **「前置知识链：为什么求函数极值前要先学导数？」**（或提前粘贴问题：`高中数学中，为什么学习函数极值之前必须先掌握导数与单调性？请结合教材前置知识链说明。`）。
  2. 观察流式 SSE 思考步骤折叠栏逐阶段亮起：**问题分析（学段/学科识别）→ 知识检索 → 图谱增强 → 答案流式生成（含 KaTeX 公式渲染）→ 事实校验**。
  3. 回答生成完毕后，点击右上角 **`溯源与核验`** 按钮展开右侧 `辅助检查面板`，依次快速切换三个标签页：
     - **`教材溯源`**：展示命中的教材片段与相关度分数；
     - **`知识图谱`**：展示前置知识（`函数` / `极限` → `导数` → `单调性` / `极值与最值`）与易错点（`导数零点≠极值点`）；
     - **`事实核验`**：展示 `faith_score`、判定等级（`HIGH`/`MEDIUM`/`LOW`）、支持/矛盾论断统计及各阶段耗时明细（`retrieval_ms` / `kg_ms` / `llm_ms` / `verifier_ms`）。
- **核心亮点**：端到端消融中 `kag_pro_full` 相对 `pure_llm` 将 Faithfulness 显著提升 **+0.0791**（`p=4.96e-07`, Cohen's `d=0.541`），超纲拒答率从 `0.60` 提升到 `1.00`；快速并发判官单答案 P50 为 `411.1ms`（30 条助手自标基准）。
- **中文讲稿要点**：
  > 「提出一个前置知识链问题后，前端实时展示五段流水线：学段识别、混合检索、知识图谱 PPR 增强、DeepSeek 生成与并发事实校验。点开右侧『溯源与核验』面板，可以看到每条论断对应的教材出处、前置依赖与易错提醒，以及事实核验得分和分阶段耗时——端到端消融里这套核验与检索组合把 Faithfulness 显著提升了 0.0791，超纲拒答率达到 100%。」
- **English Key Points**：
  > "Asking a prerequisite-chain question streams five stages: stage detection, dense-lexical + KG-PPR retrieval, answer generation with LaTeX rendering, and concurrent claim-level verification. In the right inspector pane, reviewers can inspect textbook citations, prerequisite/common-mistake KG links, and faithfulness scores—improving Faithfulness by +0.0791 (p=4.96e-07) and out-of-scope refusal from 60% to 100%."

### 0:45–1:10｜错题自动诊断 + 学段人设 + 学情与图谱闭环（25 秒）

- **UI 路径**：
  1. 在底部输入框粘贴并发送（或先新建对话点击快捷卡片 **「错题归因诊断」**）：
     `一道物理题：质量为 2kg 的物体静止在光滑水平面上，受 6N 水平拉力作用 2s，我的答案是速度为 3m/s，请问我算对了吗？错在哪里？`
  2. 系统自动触发 `_try_diagnose` 错题诊断路由，输出 17 类错题分类卡片（错误类型、对应知识点、按学段适配的辅导反馈、提示与相似巩固题入口）。
  3. 点击左侧导航 **`学情与错题本`**，展示持久化错题档案与 BKT 知识点掌握度更新；再快切 3 秒到 **`知识图谱`** 视图搜索 `洛伦兹力`（展示已修复的 `左手定则` 关联与易错点 `左右手定则混淆`）。
- **核心亮点**：17 类错题分类准确率从规则基线 `54.44%` 提升至结构化 LLM `93.33%`（Macro-F1 `0.9323`）；KT 在按 `order_id` 去重后的 ASSISTments 2009（`n=25,839`）上，校准 Masked DKT 达 AUC `0.7321` / Brier `0.1815` / ECE-15 `0.0131`，全面优于 BKT-EM（AUC `0.6661` / Brier `0.1968`）。
- **中文讲稿要点**：
  > 「如果学生直接提交错误作答，系统会自动路由到错题诊断引擎，识别 17 类常见错误并按对应学段语气生成反馈，同时联动更新 BKT 知识点掌握度。在去重后的 ASSISTments 2009 基准上，修复掩码并校准后的 DKT 相比 BKT-EM 将 AUC 从 0.6661 提升到 0.7321、Brier 降到 0.1815。」
- **English Key Points**：
  > "When a student submits a wrong answer, KAG-Pro auto-routes to 17-class error diagnosis (93.33% accuracy vs 54.44% rule baseline) with stage-appropriate feedback and updates mastery state in real time. On deduplicated ASSISTments 2009 (n=25,839), masked calibrated DKT reaches 0.7321 AUC and 0.1815 Brier versus 0.6661 / 0.1968 for BKT-EM."

### 1:10–1:30｜工程化收尾、多模态/MCP 扩展与诚实边界（20 秒）

- **UI 路径**：
  1. 简要展示底部输入框的图片上传按钮（提示支持拖拽 / `Cmd+V` 拍题识图与 VQA，可选填作答联动诊断）或切至 **`组卷与收藏`** 一瞥课标知识树出卷界面。
  2. 口头收尾强调工程可验证性与局限意识。
- **核心亮点**：13 个 MCP stdio 工具（日志全走 `stderr` 不污染 JSON-RPC）、304 条 pytest + 28 条 Vitest 自动化回归、共享单例编排器与路径穿越安全校验；坦诚说明语料以课标合成讲义为主及单跳裁判同源边界。
- **中文讲稿要点**：
  > 「除 Web 工作台外，所有能力也封装为 13 个标准 MCP 工具供外部 Agent 调用，前端还支持拍题识图与课标组卷。工程上已通过 304 项后端与 28 项前端自动化测试。同时我也如实记录了项目边界——目前本地教材以课标合成讲义为主，跨家族裁判和 20 条人工盲审仍在推进中。以上就是 KAG-Pro 的演示，欢迎各位老师提问。」
- **English Key Points**：
  > "Beyond the web UI with photo-problem solving and exam generation, all capabilities are exposed via 13 stdio MCP tools, backed by 304 pytest and 28 Vitest automated tests. I also document current limitations transparently—including the curriculum-synthesized corpus and pending human/cross-family judge calibration. Thank you, and I welcome your questions."

---

## 二、离线备用视频录制清单（macOS）

用于线上复试遇网络波动、DeepSeek API 超时或限流时，**10 秒内无缝切换播放**。

### 1. 录前环境与数据预检

在 `/Users/arbor/Projects/KAG-Pro` 目录依次执行：

```bash
# ① 检查 .env 配置（确保填入有效 OPENAI_API_KEY，且关闭 stub）
grep -E "^(OPENAI_BASE_URL|LLM_MODEL|VERIFIER_MODEL|VISION_MODEL|KAG_LLM_STUB|QA_CACHE)=" .env

# ② 确认前端 SPA 已构建（存在 frontend/dist/index.html 时自动托管新版 React 界面）
ls -lh frontend/dist/index.html || (cd frontend/web && npm run build)

# ③ 启动后端服务（端口 7860）
.venv/bin/python frontend/server.py
```

启动完成后新开终端做 3 条健康探针预检：

```bash
# 探针 1：轻量 liveness
curl -s http://127.0.0.1:7860/health
# 期望：{"status":"ok"}

# 探针 2：编排器与索引量（确认 2606 chunks 已加载，非冷启动重建）
curl -s http://127.0.0.1:7860/api/v2/health
# 期望："status":"ok", "document_count":2606

# 探针 3：确认 .env 中 KAG_LLM_STUB 未开启（若为 1 会输出压测占位文案，禁止用于录屏！）
```

> **暖机提示**：由于 DeepSeek 推理模型首次响应可能出现 10–30s 抖动，建议在正式录屏前先用相同提问跑通 1 次（开启 `QA_CACHE=1` 命中语义缓存可把演示响应压到 < 1s；若想录真实流式生成过程，可将 `LLM_MODEL` 临时切换为 `deepseek-chat` 并在录屏时说明模型配置）。

### 2. 浏览器与画面准备

- **分辨率与窗口**：录制区域锁定 **1920×1080（16:9）** 或 **1440×900** 单浏览器窗口（宽度必须 **≥ 1280px**，否则右侧 `溯源与核验` 会变成遮罩抽屉而非并排停靠）。
- **页面缩放**：Chrome / Edge 调整至 **110% 或 125%**，确保腾讯会议/Zoom 屏幕共享下公式、引用来源、指标数字清晰可读。
- **隐私清理**：
  - 使用独立无痕窗口或全新浏览器 Profile，隐藏书签栏与无关扩展图标；
  - 开启 macOS「勿扰模式」（专注模式），关闭微信/通知弹窗；
  - 提前准备好需要复制粘贴的两段演示文本（放在副屏记事本，避免现场慢速打字）。

### 3. macOS 录屏步骤（系统自带，免装第三方软件）

1. 按 **`Shift + Command + 5`** 调出 macOS 截屏与录屏工具栏。
2. 选择 **「录制所选部分」**，框选对齐浏览器主窗口（不含无关桌面与敏感终端 `.env` 内容）。
3. 点击 **「选项」**：
   - 麦克风：选择外接麦克风或 MacBook 清晰拾音设备（若打算纯画面配合现场口播，可选择「无」并另录一版带旁白的视频备用）；
   - 勾选 **「显示鼠标点按」**，方便评委看清点击 `溯源与核验`、`知识图谱`、`学情与错题本` 的动作；
   - 保存位置：建议保存到桌面或项目外专门的复试材料目录（**不要把大体积 `.mov`/`.mp4` 视频提交进 Git 仓库**）。
4. 点击 **「录制」**，严格按照上方 4 段节奏演练（0:00–0:15 / 0:15–0:45 / 0:45–1:10 / 1:10–1:30），结束点击顶部菜单栏停止按钮。
5. 如需将 `.mov` 裁剪首尾空白，直接用 macOS **QuickTime Player** 打开 → `Command + T`（修剪）→ 导出为 **1080p** 即可。

### 4. 录屏后验收清单（逐项打钩）

- [ ] **总时长**：严格控制在 **80–95 秒**（目标 90 秒），无大段空白等待转圈（若某次 API 耗时过长，建议重录或用 QuickTime 修剪）。
- [ ] **关键画面齐全**：
  - [ ] 左下角可见绿色状态点与 `已索引 2606 块`；
  - [ ] 完整展示一次带 LaTeX 公式的流式回答 + 右侧 `教材溯源` / `知识图谱` / `事实核验` 三标签；
  - [ ] 完整展示一次错题诊断卡片 + `学情与错题本` 视图；
  - [ ] 展示 `知识图谱` 检索（含 `洛伦兹力` → `左手定则`）或 `组卷与收藏` 界面。
- [ ] **音画与清晰度**：1080p 回放时正文与公式无模糊锯齿，若带旁白则人声清晰、无明显底噪或爆音。
- [ ] **无敏感信息泄露**：画面全程未暴露 `.env`、API Key、无关聊天通知或个人隐私路径。
- [ ] **兜底演练**：提前用 QuickTime Player 打开该备用视频并暂停在 `0:00` 置底；复试现场如 API 连续 10 秒无响应或报错，直接切窗播放并顺滑口播衔接。
