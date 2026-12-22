# 部署（Docker Compose）

一条命令启动整套 ScholarLens：PostgreSQL、Qdrant、Neo4j、对象存储（RustFS）、Redis，以及 api、worker、web 三个应用服务。

## 前置

- 已安装 Docker Desktop（或 Docker Engine + Compose v2），并已启动。
- 仓库根目录有 `.env`，至少填好模型与解析相关的 key（可从 `deploy/.env.compose.example` 复制后修改）。容器内服务地址已由 `deploy/docker-compose.yml` 覆盖，`.env` 里写 localhost 也没关系。
- `.env` 含真实密钥，不进 git、不进镜像。

## 常用命令

以下命令都在**仓库根目录**执行。

```bash
# 构建并启动全部服务（首次构建需拉取依赖，较慢）
docker compose -f deploy/docker-compose.yml up -d --build

# 查看服务状态（含健康检查）
docker compose -f deploy/docker-compose.yml ps

# 查看日志
docker compose -f deploy/docker-compose.yml logs -f api
docker compose -f deploy/docker-compose.yml logs -f worker

# 只重建某个服务
docker compose -f deploy/docker-compose.yml up -d --build api

# 停止（保留数据卷）
docker compose -f deploy/docker-compose.yml down

# 停止并清空数据卷（会清掉数据库、向量库、对象存储）
docker compose -f deploy/docker-compose.yml down -v
```

## 访问地址

| 服务 | 地址 |
|---|---|
| 前端 | http://localhost:3000 |
| API 健康检查 | http://localhost:8000/health |
| API 文档 | http://localhost:8000/docs |
| Qdrant 控制台 | http://localhost:6333/dashboard |
| Neo4j Browser | http://localhost:7474 |
| 对象存储控制台 | http://localhost:9001 |

浏览器只访问 3000 端口，前端容器把 `/api/*` 代理到 compose 内的 `http://api:8000`。

## 注意事项

- **`SL_API_URL` 是构建期参数**：`apps/web/Dockerfile` 在 `next build` 时把 `SL_API_URL` 写进 rewrite 配置（compose 里传的是 `http://api:8000`）。如果要换 API 地址，需要重建 web 镜像：`docker compose -f deploy/docker-compose.yml build --no-cache web`。
- **api 与 worker 共用同一份后端镜像内容**（`deploy/Dockerfile.api` 与 `deploy/Dockerfile.worker` 只有启动命令不同），改依赖后两个服务都需要重建。
- **数据库表与 Qdrant collection**：api 启动时自动建表（`SL_USE_DB=true`）；首次入库新论文时按需创建 collection。
- **首次构建慢或失败**：多为拉取 PyPI / npm / 基础镜像慢；可给 Docker 配置镜像加速，或给 `ghcr.io/astral-sh/uv` 换可达的镜像源。
- **neo4j 启动较慢**：api 与 worker 会等它健康后再启动（`start_period: 40s`），首次 `up` 看到 api 稍晚出现属正常。
- 本地不用 Docker 的开发方式（`make infra` + `uv run python scripts/run_api.py` + `npm run dev`）仍然可用，见 `docs/LOCAL_SETUP.md`。
