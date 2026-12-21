# Proposal: add-docker-deploy

## Why

仓库目前只能在本机手工起服务（`make infra` 起基础设施，`run_api.py` 起 API，另开终端起 Celery 与 Next.js）。`deploy/docker-compose.yml` 里 api / worker / web 三个服务仍是注释，仓库里没有任何 Dockerfile，别人拿到仓库无法复现运行环境；Docker / docker-compose 部署也是招聘 JD 的普遍要求，并且是后续升级任务（LLM 降级、多轮会话、限流、观测看板等）在统一环境里验收的前提。

## What Changes

- 新增仓库根 `.dockerignore`：排除 `.git`、`.venv`、各类缓存目录、`.env*`（保留 `.env.example`）、`eval/reports`、`eval/corpus`、`eval/labels`、`data`、`apps/web/node_modules`、`apps/web/.next`、`resume_work`、`docs/升级日志`、`*.pdf`。
- 新增 `deploy/Dockerfile.api`：Python 3.12 后端运行镜像，用 uv 按 `uv.lock` 安装依赖，启动 FastAPI（`uvicorn apps.api.main:app`）。
- 新增 `deploy/Dockerfile.worker`：与 api 同一份后端镜像内容，启动 Celery worker（`celery -A apps.worker.celery_app worker -l info`）。
- 新增 `apps/web/Dockerfile`：Next.js 14 三阶段构建（依赖 / 构建 / 运行），启用 `output: "standalone"`；`SL_API_URL` 作为构建参数传入，编译期写入 `/api/*` 的 rewrite 目标。
- `apps/web/next.config.mjs`：增加 `output: "standalone"`。
- 补全 `deploy/docker-compose.yml`：为五个基础设施服务补 healthcheck；取消 api / worker / web 注释并补 `build`、`env_file`、容器内地址的环境变量覆盖、`SL_USE_DB=true`、`SL_CACHE_ENABLED=true`、`SL_USE_REAL_ADAPTERS=1`、`depends_on: condition: service_healthy`、`restart: unless-stopped`。
- 新增 `deploy/.env.compose.example`：容器内地址版示例环境变量，不含真实密钥。
- 新增 `deploy/README.md`，并在 `docs/LOCAL_SETUP.md` 增加"Docker Compose 一键启动"小节。

## Capabilities

### New Capabilities

- `deploy/compose`：一条 `docker compose` 命令拉起基础设施（PostgreSQL、Qdrant、Neo4j、对象存储、Redis）与 api、worker、web 三个应用服务，并能在容器内完成注册、上传、流式问答的完整链路。

### Modified Capabilities

（无）

## Impact

- 新增：`deploy/Dockerfile.api`、`deploy/Dockerfile.worker`、`apps/web/Dockerfile`、`deploy/.env.compose.example`、`deploy/README.md`、`.dockerignore`。
- 修改：`deploy/docker-compose.yml`、`apps/web/next.config.mjs`、`docs/LOCAL_SETUP.md`。
- 不改 `core/` 与业务代码；不影响本地 `make infra` / `run_api.py` 开发方式，两者并存。
- 运行时需要 `.env` 里的模型与解析 API key，只通过运行时注入，不进镜像、不进 git。
