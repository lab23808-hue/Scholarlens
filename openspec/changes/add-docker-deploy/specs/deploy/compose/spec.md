# Spec Delta

## Purpose

让任何人拿到 ScholarLens 仓库后，只需一条 docker compose 命令即可拉起完整系统（PostgreSQL、Qdrant、Neo4j、S3 兼容对象存储、Redis、API、Celery worker、Web 前端），并在容器内完成注册、上传论文、流式问答的完整链路。

## ADDED Requirements

### Requirement: 一键启动全栈
系统 SHALL 提供一套 `docker compose` 配置，能同时启动基础设施（PostgreSQL、Qdrant、Neo4j、S3 兼容对象存储、Redis）与应用服务（api、worker、web）。

#### Scenario: 冷启动后健康检查通过
- **WHEN** 在仓库根目录执行 `docker compose -f deploy/docker-compose.yml up -d --build` 且环境变量文件已就绪
- **THEN** 3 分钟内 `http://localhost:8000/health` 返回 200 且状态为 OK，`http://localhost:3000` 可打开前端页面

#### Scenario: 应用服务等待基础设施就绪
- **WHEN** compose 启动时数据库或 Redis 尚未就绪
- **THEN** api 与 worker 在依赖服务健康后才启动（`depends_on: condition: service_healthy`），不因首次连接失败而退出

### Requirement: 容器内完成完整业务链路
系统 SHALL 在容器网络内打通 api → 基础设施、worker → 基础设施、web → api 的连接。

#### Scenario: 注册、上传与流式问答
- **WHEN** 用户在前端注册账号、上传一篇 PDF 论文并等待入库完成后提问
- **THEN** 问题以 SSE 流式返回答案，答案带有引用编号和 done 事件，且 worker 日志中可见入库任务执行成功

#### Scenario: 容器间地址正确
- **WHEN** api 或 worker 在容器内连接 PostgreSQL、Qdrant、Neo4j、对象存储、Redis
- **THEN** 使用的是 compose 服务名而非 localhost，不出现连接拒绝错误

#### Scenario: 前端通过代理访问 API
- **WHEN** 浏览器访问 `http://localhost:3000` 并调用 `/api/*`
- **THEN** 请求由前端容器代理到 compose 中的 api 服务（`http://api:8000`），不依赖宿主机 8000 端口

### Requirement: 镜像不包含敏感与无关文件
镜像构建 SHALL 排除敏感信息与大体积本地产物。

#### Scenario: 构建上下文排除
- **WHEN** 构建 api、worker、web 任一镜像
- **THEN** 镜像内不存在 `.env`、`eval/reports`、`eval/corpus`、`data`、`resume_work`、`docs/升级日志`、`.venv`

#### Scenario: 密钥通过运行时注入
- **WHEN** 需要模型 API key、JWT secret 等配置
- **THEN** 通过 compose 的 `env_file` 或环境变量在运行时注入，镜像内不含真实密钥

### Requirement: 离线任务运行在同一后端镜像
Celery worker SHALL 与 API 使用同一份后端运行内容，仅启动命令不同，在 compose 中保持运行并连接到 Redis。

#### Scenario: worker 启动并连接队列
- **WHEN** compose 启动完成
- **THEN** worker 容器处于运行状态，日志出现 `celery@... ready.` 且已连接 `redis://redis:6379/0`

#### Scenario: 上传入库（当前实现为 API 内同步执行）
- **WHEN** api 收到 PDF 上传
- **THEN** 当前由 api 进程同步完成解析、切分、入库并返回 paper_id 与切分统计（已知偏差：上传任务尚未投递给 Celery worker 异步执行，留作后续独立 change 处理）
