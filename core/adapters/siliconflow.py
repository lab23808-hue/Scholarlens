"""硅基流动 API 向量化与重排（无需本地 GPU）。

- SiliconFlowEmbedder 实现 core.ports.Embedder：
    dense 走硅基流动 /embeddings（bge-m3，1024 维）；
    sparse 由本地词法编码器给出（见 bm25_sparse.py）——因为 OpenAI 兼容的 embeddings
    接口只返回 dense，拿不到 bge-m3 的学习型 sparse。词法 sparse 已能覆盖"专有名词精确
    召回"这一主要价值（模型名、数据集名）。
- SiliconFlowReranker 实现 core.ports.Reranker：走 /rerank（bge-reranker-v2-m3）。

httpx 延迟导入；transport 可注入 MockTransport 便于测试。
"""

from __future__ import annotations

from typing import Any

from core.adapters.bm25_sparse import LexicalSparseEncoder
from core.config import settings
from core.domain import Evidence

EMBED_BATCH = 32


class SiliconFlowEmbedder:
    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        model: str | None = None,
        dimensions: int | None = None,
        transport: Any = None,
    ) -> None:
        self._key = api_key or settings.siliconflow_api_key
        self._base = (base_url or settings.siliconflow_api_base).rstrip("/")
        self._model = model or settings.embedding_model
        self._dims = dimensions  # Qwen3-Embedding 支持截断维度；bge-m3 不传
        self._transport = transport
        self._sparse = LexicalSparseEncoder()

    async def embed(self, texts: list[str]) -> list[tuple[list[float], dict[int, float]]]:
        if not texts:
            return []
        if not self._key:
            raise RuntimeError("未配置 SL_SILICONFLOW_API_KEY")
        import httpx

        dense: list[list[float]] = []
        async with httpx.AsyncClient(timeout=60.0, transport=self._transport) as client:
            for start in range(0, len(texts), EMBED_BATCH):  # 接口单次输入条数有上限
                dense += await self._embed_batch(client, texts[start : start + EMBED_BATCH])
        return [(dense[i], self._sparse.encode(texts[i])) for i in range(len(texts))]

    async def _embed_batch(self, client: Any, batch: list[str]) -> list[list[float]]:
        import asyncio

        import httpx

        for attempt in range(4):
            resp = await client.post(
                f"{self._base}/embeddings",
                headers={"Authorization": f"Bearer {self._key}"},
                json={
                    "model": self._model,
                    "input": batch,
                    **({"dimensions": self._dims} if self._dims else {}),
                },
            )
            if resp.status_code in (429, 503) and attempt < 3:  # 限流：退避后重试
                await asyncio.sleep(2 * (attempt + 1))
                continue
            resp.raise_for_status()
            data = resp.json()["data"]
            # 按 index 排序，保证与输入顺序一致
            return [item["embedding"] for item in sorted(data, key=lambda d: d["index"])]
        raise httpx.HTTPError("embedding 重试仍失败")


class SiliconFlowReranker:
    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        model: str | None = None,
        transport: Any = None,
    ) -> None:
        self._key = api_key or settings.siliconflow_api_key
        self._base = (base_url or settings.siliconflow_api_base).rstrip("/")
        self._model = model or settings.reranker_model
        self._transport = transport

    async def rerank(self, query: str, candidates: list[Evidence], top_k: int) -> list[Evidence]:
        if not candidates:
            return []
        if not self._key:
            raise RuntimeError("未配置 SL_SILICONFLOW_API_KEY")
        import asyncio

        import httpx

        async with httpx.AsyncClient(timeout=60.0, transport=self._transport) as client:
            for attempt in range(5):
                resp = await client.post(
                    f"{self._base}/rerank",
                    headers={"Authorization": f"Bearer {self._key}"},
                    json={
                        "model": self._model,
                        "query": query,
                        "documents": [c.text for c in candidates],
                        "top_n": min(top_k, len(candidates)),
                    },
                )
                if resp.status_code in (429, 503) and attempt < 4:  # 限流：退避后重试
                    await asyncio.sleep(3 * (attempt + 1))
                    continue
                break
            resp.raise_for_status()
            results = resp.json()["results"]
        out: list[Evidence] = []
        for r in results:
            ev = candidates[r["index"]]
            ev.score = float(r["relevance_score"])
            out.append(ev)
        return out
