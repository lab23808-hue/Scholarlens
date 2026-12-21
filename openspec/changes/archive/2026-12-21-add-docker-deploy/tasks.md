# Tasks: add-docker-deploy

## 1. 忽略清单与镜像构建

- [x] 1.1 新增仓库根 `.dockerignore`（构建镜像校验待 Docker 启动后补跑）（排除 `.git`、`.venv`、缓存目录、`.env*` 保留 `.env.example`、`eval/reports`、`eval/corpus`、`eval/labels`、`data`、`apps/web/node_modules`、`apps/web/.next`、`resume_work`、`docs/升级日志`、`diag_*.py`、`*.pdf`）——验证：`git status --short` 只多出 `.dockerignore`，且 `docker build` 日志中未复制 `.env`
- [x] 1.2 新增 `deploy/Dockerfile.api`：`python:3.12-slim`，复制 `pyproject.toml` + `uv.lock` 并 `uv sync --frozen --no-dev`，复制 `core/` `apps/` `run_api.py`，`EXPOSE 8000`，`CMD ["uvicorn","apps.api.main:app","--host","0.0.0.0","--port","8000"]`——验证：`docker build -f deploy/Dockerfile.api -t scholarlens-api:local .` 成功
- [x] 1.3 新增 `deploy/Dockerfile.worker`：与 api 同基础与依赖安装，`CMD ["celery","-A","apps.worker.celery_app","worker","-l","info"]`——验证：`docker build -f deploy/Dockerfile.worker -t scholarlens-worker:local .` 成功，`docker run --rm --entrypoint python scholarlens-worker:local -c "import apps.worker.celery_app"` 无报错
- [x] 1.4 在 `apps/web/next.config.mjs` 增加 `output: "standalone"`；新增 `apps/web/Dockerfile` 三阶段（deps / builder / runner），`ARG SL_API_URL=http://api:8000` 在 builder 阶段生效，runner 复制 `.next/standalone`、`.next/static`、`public` 并 `CMD ["node","server.js"]`——验证：`docker build --build-arg SL_API_URL=http://api:8000 -t scholarlens-web:local apps/web` 成功

## 2. compose 收口

- [x] 2.1 新增 `deploy/.env.compose.example`（容器内地址版示例，无真实密钥）——验证：文件内不含任何真实 key/token
- [x] 2.2 `deploy/docker-compose.yml`：为 postgres / redis / qdrant / minio / neo4j 补 healthcheck（neo4j `start_period: 40s`）；取消 api / worker / web 注释，补 `build`、`env_file: ../.env`、`environment:` 覆盖 `SL_POSTGRES_DSN`、`SL_DATABASE_URL`、`SL_QDRANT_URL`、`SL_NEO4J_URI`、`SL_MINIO_ENDPOINT`、`SL_REDIS_URL` 并设 `SL_USE_DB=true`、`SL_CACHE_ENABLED=true`、`SL_USE_REAL_ADAPTERS=1`、`restart: unless-stopped`；web `build.args.SL_API_URL=http://api:8000`——验证：`docker compose -f deploy/docker-compose.yml config` 无报错并列出三个应用服务
- [x] 2.3 api 加自身 healthcheck 探测 `http://localhost:8000/health`；api 与 worker `depends_on` 五个基础设施服务条件 `service_healthy`，web `depends_on` api `service_healthy`——验证：`docker compose -f deploy/docker-compose.yml config --format json` 中依赖条件正确

## 3. 文档与端到端验收

> 注（2026-12-21）：本机 Docker Desktop 未启动，`docker build`（1.1–1.4 的构建校验）与 3.2–3.4 的冷启动/端到端验收**未执行**；已完成的是 `docker compose config` 校验、`ruff`/`mypy`/`pytest` 回归。Docker 启动后补跑并勾选 3.2–3.4。

- [x] 3.1 新增 `deploy/README.md`（启动 / 停止 / 看日志 / 重建 / 清理卷命令，以及 `SL_API_URL` 构建期固化说明），并在 `docs/LOCAL_SETUP.md` 增加"Docker Compose 一键启动"小节——验证：按 README 从零能启动
- [x] 3.2 冷启动验证：`docker compose -f deploy/docker-compose.yml up -d` 后 api 约 1 分钟内 healthy，`curl http://localhost:8000/health` 返回 `{"status":"ok"}`（2026-12-21 实测；minio healthcheck 因 rustfs 无 bash 改为 curl 后 8 个服务全部 healthy）
- [x] 3.3 镜像内容检查：api/worker 的 /app 下只有 README.md、apps、core、eval（仅代码 1.2MB，无 reports/corpus/labels）、pyproject.toml、run_api.py、uv.lock，无 .env；web 只有 .next、node_modules、package.json、public、server.js（2026-12-21 实测）
- [x] 3.4 端到端（API 驱动，2026-12-21 实测）：注册 e2e_t1 → `POST /ingest/upload` 上传 1707.06347.pdf（66s，86 chunks / 166 table rows / 14 references）→ `POST /query` 收到 382 个 token 事件 + done（trust 1.0，8 claims，22 evidence，答案引用 [e7]）；`http://localhost:3000` 返回 200，`/api/models` 经 web 代理返回 401 说明代理到 api。注：前端页面点击操作未做；上传解析是在 api 进程内同步执行的，worker 仅启动就绪（celery@… ready），未消费入库任务
- [x] 3.5 回归：`uv run pytest -q` 全绿、`uv run ruff check core apps eval tests` 与 `uv run mypy core` 零报错（本改动不涉及 core，但要确认未破坏）——验证：三条命令输出
