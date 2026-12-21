# Design: add-docker-deploy

## Context

当前 `deploy/docker-compose.yml` 只有五个基础设施服务（postgres、qdrant、neo4j、minio→rustfs、redis），api / worker / web 被注释，注释写的是等 `deploy/Dockerfile.api` 与 `Dockerfile.worker` 就绪。仓库内没有任何 Dockerfile，也没有 `.dockerignore`。

后端依赖用 uv 管理（`pyproject.toml` + `uv.lock`）；FastAPI 入口为 `apps/api/main.py:app`，本地在 Windows 上通过 `run_api.py` 起（绕开 psycopg 与 ProactorEventLoop 的问题，Linux 容器内不需要这个绕行）；Celery 入口为 `apps/worker/celery_app.py`。前端为 Next.js 14 + npm（`apps/web/package-lock.json`），`apps/web/next.config.mjs` 已有 `/api/*` rewrite，读取 `SL_API_URL`（默认 `http://localhost:8000`），该值在 `next build` 时被写进配置。配置全部走 `SL_` 前缀环境变量（`core/config.py`，读取工作目录下的 `.env`），`.env` 不进 git。API 的 CORS 只允许 `http://localhost:3000`。

## Goals / Non-Goals

**Goals:**
- 一条 compose 命令从零起全栈；api / worker 共用同一份后端镜像内容；web 走 next rewrite 代理 API，浏览器只访问 3000 端口，不需要放宽 CORS。
- 依赖安装靠 `uv.lock` / `package-lock.json` 可复现；分层让改代码不必重装依赖。
- 不把 `.env`、评测语料/报告、`resume_work`、`docs/升级日志` 带进镜像。

**Non-Goals:**
- 不做生产级编排（K8s、多副本、HTTPS 终止、Nginx），不引入 CI 构建镜像。
- 不改变本地开发方式（`make infra` + `run_api.py` 仍可用）。
- 不修改业务代码与 `core/`。

## Decisions

### D1 后端镜像用 `uv` 装依赖，API 与 worker 各一个 Dockerfile

- 基础镜像 `python:3.12-slim`；先复制 `pyproject.toml`、`uv.lock`，`uv sync --frozen --no-dev`（如果运行期依赖都在默认组；若有 dev 之外的 extra 按实际 `uv sync --frozen`），再复制 `core/`、`apps/`、`run_api.py`。
- api 启动命令：`uvicorn apps.api.main:app --host 0.0.0.0 --port 8000`；worker 启动命令：`celery -A apps.worker.celery_app worker -l info`。
- 两个 Dockerfile 不合并为一个多 target 文件，原因是 compose 现有注释已约定 `deploy/Dockerfile.api` 与 `deploy/Dockerfile.worker` 两个路径，`build: {dockerfile: ...}` 写法最直白。
- 备选：单个 `Dockerfile` + `target:` 多阶段。放弃原因：与现有注释路径不一致。

### D2 前端用 Next.js standalone 多阶段构建

- 阶段 `deps`：`npm ci`（用 `package-lock.json`，含 `postinstall` 复制 pdf worker）；阶段 `builder`：复制源码并 `npm run build`；阶段 `runner`：只复制 `.next/standalone`、`.next/static`、`public`，`CMD ["node","server.js"]`。
- `next.config.mjs` 增加 `output: "standalone"`。
- `SL_API_URL` 是构建期写进 rewrite 的：`apps/web/Dockerfile` 声明 `ARG SL_API_URL=http://api:8000` 并在 `builder` 阶段 `ENV SL_API_URL=$SL_API_URL`；compose 的 web 服务 `build.args` 传 `SL_API_URL=http://api:8000`。
- 备选：浏览器直连 `http://localhost:8000`。放弃原因：要改 CORS 允许来源，且宿主机与容器内地址不一致。

### D3 compose 健康检查、依赖顺序与环境变量

- healthcheck：postgres 用 `pg_isready -U scholarlens`；redis 用 `redis-cli ping`；qdrant 用 HTTP（`curl` 或 bash `/dev/tcp` 探测 6333）；minio（rustfs）探测 9000；neo4j 探测 7474（`start_period: 40s`）。
- api 与 worker `depends_on` 五个基础设施服务，条件 `service_healthy`；api 自身 healthcheck 探测 `/health`，web `depends_on` api healthy。api / worker / web 设 `restart: unless-stopped`。
- 环境变量：`env_file: ../.env`（用户本机已有真实 key），再用 `environment:` 覆盖容器内地址项：`SL_POSTGRES_DSN`、`SL_DATABASE_URL`、`SL_QDRANT_URL`、`SL_NEO4J_URI`、`SL_MINIO_ENDPOINT`、`SL_REDIS_URL`，并设 `SL_USE_DB=true`、`SL_CACHE_ENABLED=true`、`SL_USE_REAL_ADAPTERS=1`。同时在 `core/config.py` 所在的工作目录（容器内 `/app`）不需要 `.env`，环境变量优先。
- 对象存储服务名保持 `minio`、端口 9000 不变（`core/adapters/minio_blob.py` 无需改动）。
- 备选：让用户把 `.env` 改成服务名地址。放弃原因：破坏本机开发。

### D4 `.dockerignore`

仓库根 `.dockerignore` 排除：`.git`、`.venv`、`**/__pycache__`、`.mypy_cache`、`.pytest_cache`、`.ruff_cache`、`.env*`（`!.env.example`）、`eval/reports`、`eval/corpus`、`eval/labels`、`data`、`apps/web/node_modules`、`apps/web/.next`、`resume_work`、`docs/升级日志`、`diag_*.py`、`*.pdf`。`deploy/.env.compose.example` 在 `deploy/` 下不受影响。

## Risks / Trade-offs

- [首次构建需拉 PyPI / npm / 基础镜像，国内网络可能慢或失败] → 文档给出镜像加速配置提示；依赖层只在 lock 文件变化时重建。
- [`.env` 里所有地址都是 localhost] → compose `environment:` 显式覆盖容器内地址项，优先级高于 `env_file`。
- [Next.js rewrite 地址构建期固化，改 API 地址要重建 web 镜像] → 在 `deploy/README.md` 写明；compose 部署下服务名固定，可接受。
- [neo4j 慢启动导致 api 首次健康检查失败] → `start_period` + `restart: unless-stopped`。
- [把真实 `.env` 打进镜像] → 通过 `env_file` 运行时注入，`.dockerignore` 双保险。

## Migration Plan

新增文件并取消 compose 注释即可；回滚 = 恢复 compose 注释并删除新增 Dockerfile / `.dockerignore` / 文档小节。不影响现有本地开发。

## Open Questions

（无）
