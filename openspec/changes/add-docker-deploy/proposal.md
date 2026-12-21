# Proposal: add-docker-deploy

## Why

仓库现在只能用本机环境手工起服务（`make infra` 起基础设施，`run_api.py` 起 API，另开终端起 Celery 与 Next.js）。`deploy/docker-compose.yml` 里 api / worker / web 三个服务仍是注释，仓库里没有任何 Dockerfile，别人拿到仓库无法复现运行环境；JD 高频要求 Docker / docker-compose 部署，也是后续 T2–T12 在统一环境里验收的前提。

## What Changes

- 新增三个镜像构建文件与忽略清单：
  - `deploy/Dockerfile.api`：Python 3.12 后端运行镜像（API 入口）。
  - `deploy/Dockerfile.worker`：与 API 共用同一后端镜像，仅启动命令不同（Celery worker）。
  - `apps/web/Dockerfile`：Next.js 14 前端多阶段构建（`output: "standalone"`）。
  - 仓库根 `.dockerignore`：排除 `.env`、`eval/reports`、`eval/corpus`、`data`、`resume_work`、`docs/升级日志`、`node_modules`、`.venv` 等。
- 补全 `deploy/docker-compose.yml`：取消 api / worker / web 注释，补 `depends_on` 健康检查、环境变量（容器内服务名 `postgres` / `qdrant` / `neo4j` / `minio` / `redis`）、数据卷与端口；`web` 通过 `SL_API_URL=http://api:8000` 走 next rewrite 代理到 API。
- 新增 `deploy/.env.compose.example`：容器内地址版的示例环境变量（不含任何真实密钥）。
- 新增 `docs/LOCAL_SETUP.md` 的"Docker Compose 一键启动"小节与 `deploy/README.md`（启动、停止、查看日志、重建镜像的命令）。

## Capabilities

### New Capabilities

- `deploy/compose`：一条 `docker compose` 命令拉起基础设施 + api + worker + web，并能在容器内完成注册、上传、流式问答的完整链路。

### Modified Capabilities

（无）

## Impact

- 代码：仅 `deploy/`、`apps/web/next.config.mjs`（如需 `output: "standalone"`）、`.dockerignore`、文档；不改 `core/`。
- 依赖：镜像构建需要访问 PyPI / npm；运行时需要 `.env` 中的模型与解析 API key（不进镜像）。
- 不影响本地 `make infra` / `run_api.py` 的开发方式，两者并存。
