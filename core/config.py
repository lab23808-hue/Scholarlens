"""全局配置。从环境变量 / .env 读取。"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="SL_", extra="ignore")

    # --- storage ---
    postgres_dsn: str = "postgresql+psycopg://scholarlens:scholarlens@localhost:5432/scholarlens"
    # 应用数据库（用户/订阅/用量/订单）。默认复用 postgres_dsn；测试可指向 sqlite+aiosqlite
    database_url: str = "postgresql+psycopg://scholarlens:scholarlens@localhost:5432/scholarlens"
    use_db: bool = False  # True=用 Postgres 存储，False=内存（雏形/测试）
    # 缓存
    cache_enabled: bool = False
    embed_cache_ttl_days: int = 7  # 向量缓存 TTL（天）；0 表示不过期
    # 限流（T3）：按用户 + 路由的固定窗口；enabled=False 关闭
    rate_limit_enabled: bool = True
    rate_limit_query_per_min: int = 10
    rate_limit_research_per_min: int = 3
    rate_limit_window_seconds: int = 60
    # Contextual Chunking：入库时为每个 L2 段落生成上下文前缀
    contextual_chunk: bool = True
    contextual_concurrency: int = 5
    contextual_timeout: float = 30.0
    # 混合检索：每一路召回的超时（秒）。<=0 表示不限制。
    retrieval_path_timeout: float = 15.0
    # 第 8 天：每题的上下文快照（预算条、证据状态、最终 prompt）写到 data/context/
    context_snapshot: bool = False
    qdrant_url: str = "http://localhost:6333"
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "scholarlens"
    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin"
    redis_url: str = "redis://localhost:6379/0"

    # --- LLM（经 LiteLLM；airouter 等 OpenAI 兼容网关填 base+key，官方 SDK 留空走环境变量）---
    strong_model: str = "claude-opus-5-5"  # Planner / Writer / 引用校验判官
    small_model: str = "claude-haiku-5-5"  # Reflector / query 改写 / 上下文前缀
    llm_api_base: str | None = None  # 如 https://airouter.cloud/v1
    llm_api_key: str | None = None
    # Claude 网关的协议：openai（OpenAI 兼容，/v1/chat/completions）| anthropic（Anthropic
    # Messages 协议，即 Claude Code 用的 ANTHROPIC_BASE_URL，/v1/messages）
    llm_api_protocol: str = "openai"
    # 模型目录里 Claude 的底层模型名；claude_small_model 留空表示网关没有小模型，
    # 默认小模型就落到 deepseek-chat
    claude_model: str = "claude-opus-5-5"
    claude_small_model: str = "claude-haiku-5-5"
    # Claude 小模型单独的网关（可选）：留空时和强模型共用 llm_api_base / llm_api_key / 协议
    claude_small_api_base: str | None = None
    claude_small_api_key: str | None = None
    claude_small_api_protocol: str | None = None
    # DeepSeek 官方直连（商业化时供用户选择的低价模型）
    deepseek_api_base: str = "https://api.deepseek.com/v1"
    deepseek_api_key: str | None = None
    # --- 第 8 天：分场景模型（方案 B5；填模型目录里的 id，留空按档位取默认）---
    qa_model: str | None = None  # 快速问答生成，默认强模型（opus）
    research_model: str | None = None  # 深度研究写作，默认强模型
    judge_model: str | None = None  # 引用校验 / 评测判官，默认小模型；必须与问答模型不同厂商

    # --- LLM 弹性（T2）：超时、退避重试、按档位降级 ---
    llm_timeout: float = 60.0  # 单次调用超时（秒）
    llm_stream_first_token_timeout: float = 30.0  # 流式首 token 等待上限（秒）
    llm_max_retries: int = 3  # 可重试错误（429/5xx/超时）的最多重试次数
    llm_retry_backoff: float = 0.5  # 退避基数（秒）：min(backoff * 2**attempt, 8)

    # --- 多轮会话（T4）：会话持久化、追问改写、历史注入 ---
    multi_turn_enabled: bool = True  # False 时跳过追问改写（历史仍注入）
    rewrite_max_turns: int = 3  # 追问改写只看最近几轮
    history_budget_tokens: int = 1500  # 历史注入生成 prompt 的 token 配额

    # --- 向量化 / 重排（硅基流动 API，无需 GPU；key 写在 .env）---
    embedding_model: str = "BAAI/bge-m3"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    siliconflow_api_base: str = "https://api.siliconflow.cn/v1"
    siliconflow_api_key: str | None = None

    # --- 引用校验：llm（用 LLM 判官，无需 GPU）| deberta（本地模型）---
    nli_mode: str = "llm"
    nli_model: str = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"

    # --- PDF 解析（MinerU 云 API；token 写在 .env，不进仓库）---
    mineru_api_token: str | None = None
    mineru_api_base: str = "https://mineru.net"
    mineru_model_version: str = "vlm"

    # --- auth ---
    jwt_secret: str = "change-me-in-production"
    billing_webhook_secret: str = "change-me-webhook-secret"
    jwt_algorithm: str = "HS256"

    # --- observability ---
    langfuse_host: str | None = None
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None


settings = Settings()
