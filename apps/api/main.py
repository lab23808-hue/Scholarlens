"""FastAPI 入口。路由见 PRD 第 06 章 API Gateway。"""

from __future__ import annotations

import os
import time

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from apps.api.routers import (
    auth,
    billing,
    conversations,
    ingest,
    models,
    papers,
    query,
    research,
)
from apps.api.routers import eval as eval_router

app = FastAPI(title="ScholarLens API", version="0.1.0")


@app.on_event("startup")
async def _startup() -> None:
    from core.config import settings
    from core.obs.langfuse import setup_langfuse

    setup_langfuse()
    if settings.use_db:
        from core.db.engine import create_all, get_engine

        await create_all(get_engine())  # 幂等建表
    if os.getenv("SL_USE_REAL_ADAPTERS") == "1":
        # 入库要用的表、约束（幂等）：论文登记、父块、元素、参考文献、数值行、引用图
        from core.adapters.neo4j_graph import Neo4jGraphStore
        from core.adapters.postgres_docs import init_doc_tables
        from core.adapters.postgres_tables import PostgresTableStore

        await init_doc_tables()
        await PostgresTableStore().init()
        graph = Neo4jGraphStore()
        await graph.init()
        await graph.close()


app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # Next.js dev
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router, prefix="/auth", tags=["auth"])
app.include_router(ingest.router, prefix="/ingest", tags=["ingest"])
app.include_router(query.router, prefix="/query", tags=["query"])
app.include_router(research.router, prefix="/research", tags=["research"])
app.include_router(papers.router, prefix="/papers", tags=["papers"])
app.include_router(models.router, prefix="/models", tags=["models"])
app.include_router(billing.router, prefix="/billing", tags=["billing"])
app.include_router(conversations.router, prefix="/conversations", tags=["conversations"])
app.include_router(eval_router.router, prefix="/eval", tags=["eval"])


@app.middleware("http")
async def _prometheus_mw(request: Request, call_next):
    from core.obs.metrics import HTTP_LATENCY, HTTP_REQUESTS

    start = time.perf_counter()
    response = await call_next(request)
    # 用路由模板而非实际路径，避免 path 基数爆炸
    route = request.scope.get("route")
    path = getattr(route, "path", request.url.path)
    HTTP_REQUESTS.labels(method=request.method, path=path, status=response.status_code).inc()
    HTTP_LATENCY.labels(method=request.method, path=path).observe(time.perf_counter() - start)
    return response


@app.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}
