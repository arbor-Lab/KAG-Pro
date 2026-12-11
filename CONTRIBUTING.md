# Contributing to KAG-Pro

感谢对 KAG-Pro 的关注与贡献！提交代码前请遵循以下规范：

## 开发流程

1. 从 `main` 分支拉取特性分支：`git checkout -b feat/<your-feature>` 或 `fix/<your-fix>`。
2. 在虚拟环境中安装开发依赖：`pip install -e ".[server,local-embed,dev]"`。
3. 提交前确保代码风格与离线测试全部通过：
   ```bash
   make lint
   make test
   ```
4. 请勿提交 `.env`、真实 API Key、测试上传图片（`frontend/uploads/*`）或本地持久化数据库（`data/chroma_db/`）。

## Commit 规范

建议使用 [Conventional Commits](https://www.conventionalcommits.org/)：
- `feat:` 新增功能
- `fix:` 修复缺陷
- `docs:` 文档更新
- `refactor:` 代码重构
- `test:` 补充或修改测试
- `chore:` 构建、依赖或仓库维护
