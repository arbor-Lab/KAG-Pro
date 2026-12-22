# Unified Frontend Design System Constitution (Apple HIG × Material Design 3 × Three-Layer Tokens)

> 本文档作为 **KAG-Pro** 与 **SCMS** 前端重构与样式治理的最高视觉与交互约束。所有组件、样式表与页面改动必须遵守本规范；当局部组件库默认样式与本规范冲突时，通过 Token 桥接而非 `!important` 暴力覆盖解决。

---

## 1. 核心设计原则（Design Tenets）

1. **内容优先与材质克制（Apple HIG — Hierarchy & Materials）**
   - 界面通过留白、字号阶梯和克制的边框建立层级，而非堆砌卡片阴影或高饱和渐变。
   - **材质分层铁律**：半透明毛玻璃（`backdrop-filter: blur(...)`）**仅允许用于浮层导航、顶栏、Popover、下拉菜单与模态遮罩**；**严禁用于正文内容卡片（Content Layer）**，以免降低可读性并拖累滚动性能。
   - **语义色唯一性**：同一语义色不得同时表示冲突含义（主色用于核心动作与激活态；红色严格保留给危险/删除/错误；绿色保留给通过/核验成功；琥珀色保留给警告/待审核）。
2. **多端自适应骨架（Google Material Design 3 — Adaptive Layouts）**
   - 统一采用 4 档核心断点，不写零散的魔法像素（如 `900px`）：
     | 断点名称 | 宽度范围 | 典型设备 | 导航形态 | 主布局形态 |
     |---|---|---|---|---|
     | **Compact** | `< 640px` (`< sm`) | 手机竖屏 | 底部导航栏 / 顶部汉堡抽屉 | 单栏流式；辅助面板转为 Bottom Sheet / Drawer |
     | **Medium** | `640px – 1023px` (`sm`–`md`) | 平板竖屏 / 小窗 | 折叠式 Navigation Rail (`72–80px`) | 单栏主内容 + 覆盖式侧边抽屉 |
     | **Expanded** | `1024px – 1279px` (`lg`) | 平板横屏 / 13" 笔电 | 可折叠 Sidebar (`240–264px`) | 双栏（主区 + 可切换辅助栏） |
     | **Large+** | `>= 1280px` (`xl`+) | 桌面显示器 | 完整 Sidebar | **Supporting Pane**（主区 ~2/3 + 辅助栏 ~1/3）或 **List-Detail** |
   - **防横向溢出底线**：任何断点下 `document.documentElement.scrollWidth <= window.innerWidth`；宽表格必须封装在独立横向滚动容器内，绝不允许撑破外层页面。
3. **三层 Design Token 架构（`Primitive → Semantic → Component`）**
   - **Layer 1 — Primitive Tokens**：原始色阶、字阶、圆角、间距（仅在 `design-tokens.css` 内部定义，业务组件禁止直接引用）。
   - **Layer 2 — Semantic Tokens**：按用途抽象（`--bg-canvas`, `--bg-surface`, `--bg-elevated`, `--text-primary`, `--text-secondary`, `--text-tertiary`, `--border-subtle`, `--border-strong`, `--accent-primary`, `--accent-soft`, `--status-success`, `--status-warning`, `--status-danger`），在 `:root`（Light）与 `.dark`（Dark）两套作用域下完整对称定义。
   - **Layer 3 — Component Tokens**：映射到具体组件库或业务组件（如 `--el-color-primary: var(--accent-primary)`、`--chat-max-width: 760px`）。
   - **零硬编码色值铁律**：业务组件与局部样式中禁止直接写裸十六进制色值（如 `#e0e7ff`、`#4338ca`），禁止在 `.dark` 模式下使用 `color-mix(..., white)` 制造刺眼发白背景。
4. **反“AI 模板味”与工程纪律（Anti-Slop & Craft）**
   - 禁用泛滥的紫蓝霓虹渐变背景、纯黑 `#000000`（暗色底色使用深石板灰 `#0B1120` / `#0F172A`）、无意义的大写微标签（all-caps micro-labels）和浮夸的持续悬浮动画。
   - **中英混排字体栈**：优先调用系统原生高质量无衬线与中文字体，保证 macOS / Windows / Linux 渲染清晰：
     `font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Segoe UI", Roboto, "Helvetica Neue", sans-serif;`
     等宽代码与数字表格使用 `ui-monospace, "SF Mono", Menlo, Consolas, monospace`，关键指标与表格数值开启 `font-variant-numeric: tabular-nums`。
   - **移动端输入防缩放**：所有 `<input>` / `<textarea>` 在 Compact 断点下字号必须 `>= 16px`（防止 iOS Safari 聚焦时自动放大页面）。
   - **用户视角文案**：按钮、空状态、错误提示使用清晰自然的中文/双语表达，不暴露内部术语（如用“知识溯源”而非“Chunk Vector Score”，用“正在检索教材”而非“Calling ChromaDB”）。
   - **选择器优先级纪律**：禁止用 `!important` 修补样式冲突；第三方组件库（Element Plus）优先通过 CSS 变量覆盖，自定义工具类放入 `@layer components` / `@layer utilities`。

---

## 2. 基础度量标尺（Spacing, Type & Radius）

- **间距系统**：严格基于 **4px / 8px** 网格（`4, 8, 12, 16, 20, 24, 32, 40, 48`）。
- **字阶规范**：
  - Page Title：`24px–28px` / `font-weight: 700` / `line-height: 1.25`
  - Section Title：`16px–18px` / `font-weight: 600` / `line-height: 1.4`
  - Body（阅读正文 / 对话气泡）：`15px–16px` / `font-weight: 400` / `line-height: 1.7`（对话区最佳行宽 `680px–760px`）
  - UI Control / Table Cell：`14px` / `line-height: 1.5`
  - Caption / Metadata：`12px–13px` / `line-height: 1.45`
- **圆角阶梯**：
  - 小控件（Tag / Badge / Checkbox）：`6px–8px`（胶囊型状态徽章 `9999px`）
  - 输入框 / 按钮：`10px–12px`
  - 卡片 / 面板 / 下拉菜单：`14px–16px`
  - 模态框 / 对话输入栏：`18px–24px`
- **无障碍与动效**：
  - 正文文字对比度 `>= 4.5:1`（WCAG AA），大号标题与图标控件 `>= 3:1`（Light 与 Dark 双模式均需达标）。
  - 所有可交互控件必须有清晰 `:focus-visible` 焦点环（`2px solid var(--accent-primary)`，`outline-offset: 2px`）。
  - 动效时长克制在 `150ms–240ms`（`cubic-bezier(0.2, 0, 0, 1)`），并尊重 `@media (prefers-reduced-motion: reduce)`。

---

## 3. 验收检查清单（Visual QA Gate）

每次前端 PR / 阶段交付必须通过以下 5 项检查：
1. **双模式对比度检查**：Light 与 Dark 模式下，无发白 Tag、无暗底暗字、无刺眼纯白表格行。
2. **三断点巡检**：在 `1440px`（Desktop）、`834px`（Tablet）、`390px`（Mobile）下逐页检查，零横向溢出、零按钮重叠、零文字截断丢失关键信息。
3. **三态完整性**：每个异步数据视图具备加载态（Skeleton / Spinner）、空状态（EmptyState + 引导动作）与错误态（可重试提示）。
4. **静态检查**：`tsc --noEmit` / `vue-tsc --noEmit` 与 `vite build` 零错误。
5. **零 `!important` 新增**：新写 CSS 中不引入非必要的 `!important`。
