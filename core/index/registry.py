"""已入库论文的登记表：支撑知识库列表与按 collection 分组。

内存版用于测试和零依赖体验；生产用 Postgres papers 表（core/adapters/postgres_docs.py）。
"""

from __future__ import annotations

import builtins
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass
class PaperMeta:
    paper_id: str
    title: str
    collection: str
    n_chunks: int
    year: int | None = None
    # 论文卡片（入库时由小模型抽取）：路由识别论文、表格检索规范化方法名和数据集名用
    aliases: list[str] = field(default_factory=list)  # 简称和别名，如 YaRN、PI
    methods: list[str] = field(default_factory=list)  # 本文提出的方法
    datasets: list[str] = field(default_factory=list)
    metrics: list[str] = field(default_factory=list)


@runtime_checkable
class PaperRegistry(Protocol):
    async def add(self, meta: PaperMeta) -> None: ...
    async def list(self, collection: str | None = None) -> builtins.list[PaperMeta]: ...
    async def collections(self) -> builtins.list[tuple[str, int]]: ...

    async def get(self, paper_id: str) -> PaperMeta | None: ...


class InMemoryPaperRegistry:
    def __init__(self) -> None:
        self._papers: dict[str, PaperMeta] = {}

    async def add(self, meta: PaperMeta) -> None:
        self._papers[meta.paper_id] = meta

    async def list(self, collection: str | None = None) -> builtins.list[PaperMeta]:
        items = list(self._papers.values())
        if collection:
            items = [p for p in items if p.collection == collection]
        return sorted(items, key=lambda p: p.title)

    async def collections(self) -> builtins.list[tuple[str, int]]:
        counts: dict[str, int] = {}
        for p in self._papers.values():
            counts[p.collection] = counts.get(p.collection, 0) + 1
        return sorted(counts.items())

    async def get(self, paper_id: str) -> PaperMeta | None:
        return self._papers.get(paper_id)
