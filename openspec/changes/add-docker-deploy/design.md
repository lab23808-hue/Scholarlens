# Design: add-docker-deploy

## Context

当前 `deploy/docker-compose.yml` 只有五个基础设施服务（postgres、qdrant、neo4j、minio→rustfs、redis），api / worker / web 被注释，注释写的是等 `deploy/Dockerfile.api` 与 `Dockerfile.worker` 就绪。仓库内没有任何 Dockerfile，也没有 `.dockerignore`。后端依赖用 uv 管理（`pyproject.toml` + `uv.lock`），FastAPI 入口为 `apps/api/main.py:app`，Celery 入口为 `apps/worker/celery_app.py`，前端为 Next.js 14 + npm，`apps/web/next.config.mjs` 已有 `/api/*` rewrite（读 `SL_API_URL`，默认 `http://localhost:8000`）。配置全部走 `SL_` 前缀环境变量（`core/config.py`），`.env` 不进 git。CORS 只允许 `http://localhost:3000`。

## Goals / Non-Goals

**Goals:**
- 一条 compose 命令从零起全栈；api / worker 共用同一后端镜像；web 走 next rewrite 代理 API，浏览器只访问 3000 端口。
- 镜像构建靠 `uv.lock` / `package-lock.json` 可复现；层缓存让改代码不必重装依赖。
- 不把 `.env`、评测语料/报告、`resume_work`、`docs/升级日志` 带进镜像。

**Non-Goals:**
- 不做生产级编排（K8s、多副本、HTTPS 终止、Nginx），不引入 CI 构建镜像。
- 不改变本地开发方式（`make infra` + `run_api.py` 仍可用）。
- 不在本 change 里改业务代码。

## Decisions

### D1 后端镜像用 `uv` 装依赖，API 与 worker 共用一个镜像

- 构建：`python:3.12-slim` 基础镜像，复制 `pyproject.toml`、`uv.lock`，`uv sync --frozen --no-dev`（或 `uv sync --frozen` 若运行期需要 dev 组外的依赖），再复制 `core/`、`apps/`、`run_api.py`。
- 入口：api 用 `uv run uvicorn apps.api.main:app --host 0.0.0.0 --port 8000`（Linux 下不需要 `run_api.py` 的 SelectorEventLoop 绕行）；worker 用 `uv run celery -A apps.worker.celery_app worker -l info`。
- 两个 Dockerfile 不合并成一个多 target 文件，原因是 compose 注释里已经约定 `deploy/Dockerfile.api` 与 `deploy/Dockerfile.worker` 两个路径；`Dockerfile.worker` 可以 `FROM scholarlens-api:local` 复用，但 compose 分别 build 时会各自构建，简单起见两者用同一份内容、只改 CMD，靠层缓存共享。
- 备选：一个 `Dockerfile` + `target:` 多阶段。放弃原因：与现有注释路径不一致，且 compose 里 `build: {dockerfile: deploy/Dockerfile.api}` 的写法最直白。

### D2 前端用 Next.js standalone 多阶段构建

- 阶段一 `deps`：`npm ci`（用 `package-lock.json`）；阶段二 `builder`：复制源码并 `npm run build`，`next.config.mjs` 加 `output: "standalone"`；阶段三 `runner`：只复制 `.next/standalone`、`.next/static`、`public`，`CMD ["node","server.js"]`。
- `SL_API_URL` 是**构建期**写进 rewrite 的（`next.config.mjs` 在构建时读取），所以 compose 里给 web 的 build args 传 `SL_API_URL=http://api:8000`，`ENV SL_API_URL` 也设一份。这样浏览器请求 `/api/*` 由 web 容器服务端代理到 `api:8000`，不依赖宿主机端口，也不需要放宽 CORS。
- 备选：让浏览器直连 `http://localhost:8000`。放弃原因：要改 CORS 允许来源，且容器网络内外地址不一致。

### D3 compose 依赖与健康检查

- 给 postgres（`pg_isready`）、redis（`redis-cli ping`）、qdrant（HTTP `/readyz` 或 `GET /`）、minio（HTTP 9000）、neo4j（HTTP 7474）加 healthcheck；api 和 worker `depends_on` 用 `condition: service_healthy`。
- neo4j 启动慢，设置 `start_period: 40s`；api 自身也加 healthcheck（`GET /health`），web `depends_on` api healthy。
- 环境变量：优先 `env_file: ../.env`（用户本机已有真实 key），但 compose 里用 `environment:` 覆盖容器内地址项（`SL_POSTGRES_DSN`、`SL_DATABASE_URL`、`SL_QDRANT_URL`、`SL_NEO4J_URI`、`SL_MINIO_ENDPOINT`、`SL_REDIS_URL`），避免 `.env` 里的 localhost 失效；同时设 `SL_USE_DB=true`、`SL_CACHE_ENABLED=true`、`SL_USE_REAL_ADAPTERS=1`。另提供 `deploy/.env.compose.example` 作模板，不含真实密钥。
- 对象存储服务名保持 `minio`、端口 9000 不变（适配器 `core/adapters/minio_blob.py` 不用改）。

### D4 `.dockerignore`

仓库根 `.dockerignore` 排除：`.git`、`.venv`、`**/__pycache__`、`.mypy_cache`、`.pytest_cache`、`.ruff_cache`、`.env*`（保留 `!.env.example`）、`eval/reports`、`eval/corpus`、`eval/labels`、`data`、`apps/web/node_modules`、`apps/web/.next`、`resume_work`、`docs/升级日志`、`diag_*.py`、`*.pdf`。`.env.compose.example` 在 `deploy/` 下不受影响。

## Risks / Trade-offs

- [首次 `docker compose build` 需拉 PyPI / npm / 基础镜像，国内网络可能慢或失败] → 文档给出镜像加速配置提示；层顺序保证依赖层只在 lock 文件变化时重建。
- [`.env` 里所有地址都是 localhost] → compose `environment:` 显式覆盖容器内地址项，优先级高于 `env_file`。
- [Next.js rewrite 地址在构建期固化，改 API 地址要重建 web 镜像] → 在 `apps/web/README` 或 `deploy/README.md` 写明；当前部署形态固定为 compose 服务名，可接受。
- [worker 与 api 共用镜像，升级依赖要重建两个服务] → 同一镜像层，重建成本低。
- [neo4j 慢启动导致 api 首次健康检查失败] → `start_period` + `restart: unless-stopped`。
- [把真实 `.env` 挂进容器] → 通过 `env_file` 注入而非 `COPY`，`.dockerignore` 双保险。

## Migration Plan

新增文件并取消 compose 注释即可；回滚 = 恢复 compose 注释并删除新增 Dockerfile / `.dockerignore` / 文档小节。不影响现有本地开发。

## Open Questions

（无）
