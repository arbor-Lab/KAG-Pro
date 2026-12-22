# KAG-Pro Frontend Architecture & Product Design Specification

> **目标**：将当前 99 KB 单体 `frontend/index.html` 重构为 **React + TypeScript + Vite + Tailwind CSS** 商用级对话式 AI 教学产品，对齐 **ChatGPT / Gemini Web** 的纯净体验，同时充分释放 `frontend/server.py` 已有 26 个 API 的全部多模态、知识图谱、事实核验与学情诊断能力。
> 必须严格遵守 [DESIGN_SYSTEM_SPEC.md](./DESIGN_SYSTEM_SPEC.md)。

---

## 1. 技术栈与目录结构

- **核心框架**：React 19 + TypeScript 5 + Vite 6 + Tailwind CSS
- **状态与数据**：Zustand（轻量本地会话/UI 状态）+ 原生 `fetch` SSE 流式解析器
- **富文本与数学**：`react-markdown` + `remark-gfm` + `remark-math` + `rehype-katex` + `katex` + 轻量代码高亮（`prism-react-renderer` 或 `shiki`）
- **图标库**：`lucide-react`（统一 1.75px 线宽，克制清爽）
- **部署无缝衔接**：
  - 源码位于 `frontend/web/`（保留 `frontend/server.py` 与 `frontend/uploads/` 不动；构建输出至 `frontend/dist/`）。
  - `frontend/server.py` 在 `frontend/dist/index.html` 存在时优先托管构建产物（`/assets` 静态挂载 + SPA fallback），不存在时优雅回退旧 `index.html`，确保开发、Docker 与现有测试零破坏。

```text
frontend/web/
├── index.html
├── package.json
├── vite.config.ts              # dev 代理 /api 与 /static 至本地 7860 端口 FastAPI 服务
└── src/
    ├── styles/
    │   ├── design-tokens.css   # 三层 Token（Light/Dark 完整对称）
    │   └── globals.css
    ├── api/
    │   ├── client.ts           # 统一 HTTP/错误处理
    │   ├── stream.ts           # /api/query/stream SSE 解析器（支持 AbortController 中断生成）
    │   └── endpoints.ts        # 类型安全的 26 个后端 API 封装
    ├── stores/
    │   ├── chatStore.ts        # 多会话管理、消息流、思考链事件、主动配图状态
    │   └── uiStore.ts          # 主题、左侧栏折叠、右侧 Supporting Pane 状态、灯箱预览
    ├── components/
    │   ├── layout/             # AppShell, Sidebar, TopBar, SupportingPane
    │   ├── chat/               # ChatCanvas, MessageBubble, ReasoningTraceAccordion,
    │   │                       # ProactiveImageStrip, CitationChip, ComposerBar, EmptyWelcome
    │   ├── inspector/          # SourceEvidenceTab, KnowledgeGraphTab, VerificationTab
    │   ├── multimodal/         # ImageUploadPreview, ImageLightbox, PhotoProblemModal
    │   └── workspace/          # KnowledgeTreeView, MasteryReportView, PaperGeneratorView, FavoritesView
    └── App.tsx
```

---

## 2. 视觉风格与色彩策略（ChatGPT / Gemini 级克制美学）

- **整体气质**：温暖克制的学术智能助手（Warm Editorial Intelligence），非廉价炫酷黑客风，非紫蓝霓虹渐变。
- **Light Mode（默认）**：
  - 主画布 `--bg-canvas: #FFFFFF`
  - 侧边栏 / 辅助栏 `--bg-surface: #F7F7F8`（类 ChatGPT/Gemini 柔和浅灰）
  - 悬浮卡片 / 输入框 `--bg-elevated: #FFFFFF` + `1px solid rgba(15, 23, 42, 0.08)` + 极轻阴影
  - 主强调色 `--accent-primary: #1A73E8`（沉稳学术蓝，用于发送按钮、引用角标、思考链激活态）
  - 正文 `--text-primary: #1F2328`，次要 `--text-secondary: #57606A`
- **Dark Mode**：
  - 主画布 `--bg-canvas: #0E1117`，侧边栏 `--bg-surface: #161B22`，浮层 `--bg-elevated: #1C2128`
  - 主强调色 `--accent-primary: #60A5FA`
  - 正文 `--text-primary: #E6EDF3`，次要 `--text-secondary: #8B949E`
- **关键排版**：
  - 对话流容器最大宽度 `760px` 居中；用户消息采用右侧柔和圆角气泡，AI 回答采用**无气泡全宽文档流**（对齐 ChatGPT / Gemini，最大化数学公式、代码块、表格与配图的阅读舒适度）。

---

## 3. 核心交互与商用级功能规格

### 3.1 三栏自适应工作台（Material Design 3 Supporting Pane）
1. **Left Navigation Rail / Sidebar（`260px`，可折叠至 `64px`）**：
   - 顶部：「+ 新建对话」主按钮。
   - 中部：本地持久化的历史对话列表（按“今天 / 7 天内 / 更早”分组，支持重命名与删除）。
   - 下部功能区：清晰入口切换 4 个学习工作台视图——**智能问答（默认）**、**知识图谱检索**（`/api/v2/kg/search` + `/api/knowledge-tree`）、**学情与错题本**（`/api/v2/mastery` + `/api/v2/error-history`）、**智能组卷与收藏**（`/api/generate-paper` + `/api/papers` + `/api/favorites`）。
   - 底部：Light/Dark 主题切换 + 后端健康状态指示灯（`/api/v2/health` 显示已索引教材块数）。
2. **Center Conversational Canvas**：
   - **空态欢迎页（EmptyWelcome）**：居中品牌标题 + 学科快捷引导卡片（如“前置链追问：为什么求极值前要学导数？”、“拍题错因诊断”、“物理受力对比”），点击即填入或发送。
   - **底部悬浮输入栏（ComposerBar，圆角 `24px`）**：
     - 左侧：图片上传按钮（支持点击选择、拖拽入框、Ctrl/Cmd+V 粘贴截图），上传后在输入框上方展示可移除的缩略图预览条。
     - 底部轻量功能胶囊：`深度思考 (show_reasoning)` 开关、`事实核验 (verify)` 徽标、`拍题识图` 快捷模式。
     - 右侧：发送按钮（流式输出期间切换为「停止生成」按钮，通过 `AbortController` 立即中止 SSE）。
3. **Right Supporting Pane（`360px–400px`，默认收起，点击引用/思考链/核验徽标时滑出；Compact 断点下为 Bottom Sheet）**：
   - **Tab 1 — 教材溯源**：展示该条回答引用的全部教材原文 Chunk、来源书目、相关度分值，高亮当前点击的角标。
   - **Tab 2 — 知识图谱关联**：展示本次检索触发的 `kg_enrichment`（前置概念、关联概念 PPR 权重、常见易错点），点击任意实体可直接发起追问。
   - **Tab 3 — 事实核验明细**：展示 `verification` 的 `faith_score`、`verdict`（HIGH/MEDIUM/LOW）、支持条数、矛盾声明列表（`contradicted_claims`）。

### 3.2 可视化思考链（`ReasoningTraceAccordion`）
直接对接 `POST /api/query/stream` 已有的 SSE 事件流（`thought` / `reasoning_delta` / `answer_delta` / `meta` / `diagnosis` / `done`）：
- **生成过程中**：在回答正文上方显示动态脉冲指示器 + 当前阶段文案（如「正在分析学段与知识点…」→「正在进行 KG-PPR 桥接检索（命中 5 条教材片段）…」→「正在深度推理…」→「正在进行事实核验…」），实时累计耗时（如 `3.2s`）。
- **生成完成后**：自动折叠为紧凑一行（如 `已思考 3.4 秒 · 检索 5 条教材证据 · 事实核验通过 ▾`），点击可平滑展开查看完整分步时间线（`timings`）与 `reasoning_delta` 推理原文（同时兼容前端解析模型输出的 `<think>...</think>` 标签）。
- **错题诊断模式**：当后端触发 `diagnosis` 事件时，渲染专属**结构化错题诊断卡片**（错因类型标签、薄弱知识点、学生作答 vs 正确答案对比、引导提示，以及「记录已掌握 / 仍需巩固」按钮对接 `/api/v2/record-answer`）。

### 3.3 主动附加图片 + 多模态交互（`ProactiveImageStrip` & `ImageLightbox`）
分两条闭环设计，做到“该出图时惊艳，不该出图时不乱塞”：
1. **用户主动传图（拍照搜题 / VQA）**：
   - 输入框粘贴/拖拽图片 → 调用 `POST /api/upload-image` 获得 `image_id` → 发送时调用 `POST /api/vqa`（或拍题模式 `/api/v2/photo-problem`）。
   - 用户消息内联展示清晰圆角缩略图，点击打开全屏 `ImageLightbox`（支持缩放与原图查看）。
2. **AI 主动附加相关配图（Proactive Visual Attachment）**：
   - 在 AI 回答流结束后，若 `meta` / `VisualQueryResponse` 返回 `related_images`，**或**当回答涉及可视化强相关学科概念（几何/电路/力学/生物结构/地理气候等）且图库有高相似度匹配时，前端在回答正文下方渲染水平可滚动的 **`ProactiveImageStrip` 教材配图条**（1–3 张卡片，含缩略图、图注/来源教材、相似度标签，点击打开灯箱放大）。
   - **轻量后端配合（Phase 1 允许的最小增强）**：在 `frontend/server.py` 中增加一个静态路由托管已上传/教材图片资源（如 `/api/images/{image_id}/file`）及一个按文本查询相似教材配图的轻量接口 `POST /api/search-images-by-text`（复用已有 CLIP/元数据检索，无匹配或低于阈值时返回空数组，绝不强行附无关图）。

---

## 4. 实施分步计划（供后续 `TASK.md` 拆分为 2 个原子 PR）

- **PR-1（骨架 + 对话核心 + 思考链）**：初始化 `frontend/web/`（React+TS+Vite+Tailwind）、落地 `design-tokens.css`、三栏自适应 `AppShell`、SSE 流式对话与 `ReasoningTraceAccordion`、Markdown/KaTeX/引用角标与右侧 `SupportingPane`，以及 `server.py` 托管 `dist/` 兼容改造。
- **PR-2（主动配图 + 多模态拍题 + 学习工作台）**：完成 `ProactiveImageStrip` + `ImageLightbox` + 输入框图片拖拽/粘贴上传、错题诊断卡片闭环，以及侧边栏 4 个学习工作台视图（知识图谱、学情报告、智能组卷、收藏夹），最终三端截图验收。
