"""生产形态的 composition root：用真实 adapter 组装容器。

被 apps/api/deps.py 在 SL_USE_REAL_ADAPTERS=1 时调用。各 adapter 重依赖延迟导入，
因此导入本模块本身不要求装齐所有依赖；只有真正构建时才需要对应库与服务。

默认组合（均无需本地 GPU）：
- LLM：airouter 等 OpenAI 兼容网关（llm_api_base + llm_api_key），强模型 opus、小模型 haiku
- 向量化/重排：硅基流动 API（bge-m3 / bge-reranker-v2-m3）+ 本地词法 sparse
- 引用校验：LLM 判官（nli_mode=llm）或本地 DeBERTa（nli_mode=deberta）
- PDF 解析：MinerU 云 API（有 token）或本地 MinerU

需要运行中的 Qdrant / Neo4j / Postgres / S3 兼容对象存储（compose 里是 RustFS，服务名 minio）。
"""

from __future__ import annotations

import asyncio
import sys

from core.adapters.mineru_cloud import MinerUCloudParser
from core.adapters.mineru_parser import MinerUParser
from core.adapters.minio_blob import MinioBlobStore
from core.adapters.multi_llm import MultiGatewayLLM
from core.adapters.neo4j_graph import Neo4jGraphStore
from core.adapters.postgres_docs import (
    PostgresElementStore,
    PostgresPaperRegistry,
    PostgresParentStore,
    PostgresReferenceStore,
)
from core.adapters.postgres_tables import PostgresTableStore
from core.adapters.qdrant_store import QdrantVectorStore
from core.adapters.siliconflow import SiliconFlowEmbedder, SiliconFlowReranker
from core.config import settings
from core.container import Container, build_container
from core.llm.catalog import build_catalog, default_cheap_id, default_strong_id
from core.ports import Embedder, LLMClient, NLIModel, Parser


def build_real_container() -> Container:
    catalog = build_catalog()
    strong_id = default_strong_id(catalog)
    cheap_id = default_cheap_id(catalog)
    llm = MultiGatewayLLM(catalog, default_id=cheap_id)
    reference_store = PostgresReferenceStore()
    return build_container(
        llm=llm,
        embedder=_embedder(),
        vector_store=QdrantVectorStore(),
        reranker=SiliconFlowReranker(),
        table_store=PostgresTableStore(),
        graph_store=Neo4jGraphStore(),
        nli=default_nli(llm, cheap_id),
        parser=default_parser(),
        blob=MinioBlobStore(),
        registry=PostgresPaperRegistry(),
        parent_store=PostgresParentStore(),
        element_store=PostgresElementStore(),
        reference_store=reference_store,
        paper_aliases=_aliases(),
        strong_model=strong_id,
        small_model=cheap_id,
    )


def _aliases() -> dict[str, list[str]]:
    """论文简称 + 标题 + 卡片别名（问题理解、引用检索用）；连不上库时返回空，不影响启动。"""
    from core.index.paper_card import clean_aliases

    async def load() -> dict[str, list[str]]:
        metas = await PostgresPaperRegistry().list(None)
        return {
            m.paper_id: list(dict.fromkeys([m.title, *clean_aliases(list(m.aliases))]))
            for m in metas
        }

    try:
        if sys.platform == "win32":
            return asyncio.run(load(), loop_factory=asyncio.SelectorEventLoop)
        return asyncio.run(load())
    except Exception:  # noqa: BLE001 - 启动时库还没起，先空着
        return {}


def default_nli(llm: LLMClient, cheap_model_id: str) -> NLIModel:
    """引用校验后端：默认 LLM 判官（无需 GPU），nli_mode=deberta 时用本地模型。"""
    if settings.nli_mode == "deberta":
        from core.adapters.nli import DebertaNLI

        return DebertaNLI()
    from core.adapters.llm_nli import LLMJudgeNLI

    return LLMJudgeNLI(llm, model=cheap_model_id)


def default_parser() -> Parser:
    """有 MinerU 云 token 就用云解析（无需 GPU），否则用本地 MinerU。"""
    return MinerUCloudParser() if settings.mineru_api_token else MinerUParser()


def _embedder() -> Embedder:
    """向量化器；开启缓存时用 Redis 包一层，减少重复文本的 API 调用。"""
    base = SiliconFlowEmbedder()
    if settings.cache_enabled:
        from core.adapters.cached_embedder import CachedEmbedder
        from core.cache.redis_cache import RedisCache

        ttl = settings.embed_cache_ttl_days * 86400 if settings.embed_cache_ttl_days > 0 else None
        return CachedEmbedder(
            base, RedisCache(), model_tag=settings.embedding_model, ttl_seconds=ttl
        )
    return base
