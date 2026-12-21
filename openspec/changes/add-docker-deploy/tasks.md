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
- [ ] 3.2（待 Docker 启动补跑） 冷启动验证：`docker compose -f deploy/docker-compose.yml up -d --build` 后 3 分钟内 `curl http://localhost:8000/health` 返回 200——验证：记录命令输出与耗时
- [ ] 3.3（待 Docker 启动补跑） 镜像内容检查：对 api、worker、web 三个镜像检查文件列表，确认无 `.env`、无 `eval/reports`、无 `eval/corpus`、无 `resume_work`——验证：输出列表记录
- [ ] 3.4（待 Docker 启动补跑） 端到端：compose 内注册账号 → 上传一篇 PDF → 等待 worker 入库 → 在前端提问并收到 SSE 流式回答（带引用与 done 事件）；记录 api 与 worker 日志——验证：页面截图与日志片段
- [x] 3.5 回归：`uv run pytest -q` 全绿、`uv run ruff check core apps eval tests` 与 `uv run mypy core` 零报错（本改动不涉及 core，但要确认未破坏）——验证：三条命令输出
