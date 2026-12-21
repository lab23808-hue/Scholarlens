# Tasks: add-docker-deploy

## 1. 忽略清单与镜像构建

- [ ] 1.1 新增仓库根 `.dockerignore`（排除 `.git`、`.venv`、缓存目录、`.env*`（保留 `.env.example`）、`eval/reports`、`eval/corpus`、`eval/labels`、`data`、`apps/web/node_modules`、`apps/web/.next`、`resume_work`、`docs/升级日志`、`*.pdf`）——验证：`git status --short` 只多出 `.dockerignore`
- [ ] 1.2 新增 `deploy/Dockerfile.api`：`python:3.12-slim`，复制 `pyproject.toml` + `uv.lock` 并 `uv sync --frozen`，复制 `core/` `apps/` `run_api.py`，`CMD uvicorn apps.api.main:app --host 0.0.0.0 --port 8000`——验证：`docker build -f deploy/Dockerfile.api -t scholarlens-api:local .` 成功
- [ ] 1.3 新增 `deploy/Dockerfile.worker`：与 api 同基础，`CMD celery -A apps.worker.celery_app worker -l info`——验证：`docker build -f deploy/Dockerfile.worker -t scholarlens-worker:local .` 成功，镜像内 `python -c "import apps.worker.celery_app"` 可导入
- [ ] 1.4 新增 `apps/web/Dockerfile`（deps / builder / runner 三阶段）并在 `apps/web/next.config.mjs` 加 `output: "standalone"`，`SL_API_URL` 用 `ARG`/`ENV`——验证：`docker build --build-arg SL_API_URL=http://api:8000 -t scholarlens-web:local apps/web` 成功

## 2. compose 收口

- [ ] 2.1 新增 `deploy/.env.compose.example`（容器内地址版示例，无真实密钥）——验证：文件内不含任何 `sk-` 或真实 token
- [ ] 2.2 `deploy/docker-compose.yml` 为 postgres / redis / qdrant / minio / neo4j 补 healthcheck；取消 api / worker / web 注释，api 与 worker `depends_on: condition: service_healthy`，`environment:` 覆盖 `SL_POSTGRES_DSN`、`SL_DATABASE_URL`、`SL_QDRANT_URL`、`SL_NEO4J_URI`、`SL_MINIO_ENDPOINT`、`SL_REDIS_URL`，设 `SL_USE_DB=true`、`SL_CACHE_ENABLED=true`、`SL_USE_REAL_ADAPTERS=1`；web 传 build arg `SL_API_URL=http://api:8000`——验证：`docker compose -f deploy/docker-compose.yml config` 无报错且三个应用服务出现
- [ ] 2.3 为 api 加自身 healthcheck（`/health`），web `depends_on` api healthy；api / worker / web 设 `restart: unless-stopped`——验证：`docker compose ... ps` 中依赖顺序正确

## 3. 文档与端到端验收

- [ ] 3.1 新增 `deploy/README.md`（启动 / 停止 / 看日志 / 重建 / 清理卷命令）并在 `docs/LOCAL_SETUP.md` 加"一键启动（Docker Compose）"小节——验证：按 README 从零能启动
- [ ] 3.2 冷启动验证：`docker compose -f deploy/docker-compose.yml up -d --build` 后 3 分钟内 `curl http://localhost:8000/health` 返回 200——验证：命令输出与耗时记录
- [ ] 3.3 镜像内容检查：对 api、worker、web 三个镜像执行 `docker run --rm <image> sh -c "ls -a /app 2>/dev/null || ls -a"` 等价检查，确认无 `.env`、无 `eval/reports`、无 `resume_work`——验证：输出列表记录
- [ ] 3.4 端到端：compose 内注册账号 → 上传一篇 PDF → 等待 worker 入库 → 在前端提问并收到 SSE 流式回答（带引用与 done 事件）；记录 API 与 worker 日志——验证：页面截图与日志片段
