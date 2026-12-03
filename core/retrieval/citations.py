"""引用检索（第 7 天，方案 `eval/docs/第7天方案.md` 2.2）：按问题理解给出的「谁引用谁」
直接查参考文献表，不走向量排序。

证据有两种：
- reference：参考文献条目本身（`[参考文献 · PI 第 33 条] …（对应库内论文：RoFormer）`），
  id 用 ref_id，排在最前；
- citing：引用者正文里引用它的那段话，在向量库里按 `cites` 过滤、按问题向量取最相关的，
  每篇引用者最多 contexts_per_paper 段。

四种情况（trace["citation"]["case"]）：
- between：A、B 都点名，两个方向都查；
- cited_by：谁引用了 X（X 在库内）；
- cites：X 引用了谁（库内的条目；同时点名了库外工作时只留标题匹配的）；
- external：点名的工作不在库内，按标题匹配库内论文的参考文献，标「库外文献」，记 missing_works；
找不到时 skipped = work_not_found / no_citations，调用方照常走其他检索路。

只依赖 domain、ports，不依赖具体存储。
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from core.domain import CiteSpec, Evidence, ReferenceRecord
from core.ingest.schema import Provenance
from core.ports import ReferenceStore, VectorStore
from core.text.tokens import estimate_tokens


@dataclass
class CitationHits:
    references: list[Evidence] = field(default_factory=list)
    citing: list[Evidence] = field(default_factory=list)
    trace: dict[str, Any] = field(default_factory=dict)


def reference_evidence(r: ReferenceRecord, short: dict[str, str]) -> Evidence:
    src = short.get(r.paper_id, r.paper_id)
    if r.linked_paper_id:
        note = f"（对应库内论文：{short.get(r.linked_paper_id, r.linked_paper_id)}）"
    else:
        note = "（库外文献，库内只有引文信息）"
    # 两种编号都写：「第 N 条」从 1 数（读者看的），ref 编号从 0 数（入库的 ref_id、出题标注用的）
    text = f"[参考文献 · {src} 第 {r.idx + 1} 条（ref{r.idx}）] {r.raw} {note}"
    return Evidence(
        id=r.ref_id,
        text=text,
        score=1.0,
        provenance=Provenance(paper_id=r.paper_id, block_id=r.ref_id, block_ids=[r.ref_id]),
        kind="reference",
        tokens=estimate_tokens(text),
        role="reference",
    )


def _dedupe(refs: list[ReferenceRecord]) -> list[ReferenceRecord]:
    return list({r.ref_id: r for r in refs}.values())


class CitationSearch:
    def __init__(
        self,
        refs: ReferenceStore,
        vector_store: VectorStore,
        short_names: dict[str, str],
        *,
        max_refs: int = 15,
        contexts_per_paper: int = 1,
    ) -> None:
        self._refs = refs
        self._vs = vector_store
        self._short = short_names  # paper_id → 简称
        self._max_refs = max_refs
        self._ctx = contexts_per_paper

    async def _find(self, spec: CiteSpec) -> tuple[str, list[ReferenceRecord], list[str]]:
        """返回 (情况, 参考文献条目, 库外缺失的工作名)。"""
        if spec.source and spec.target:
            a = await self._refs.list_by_paper(spec.source)
            b = await self._refs.list_by_paper(spec.target)
            hits = [r for r in a if r.linked_paper_id == spec.target]
            hits += [r for r in b if r.linked_paper_id == spec.source]
            return "between", hits, []
        if spec.target:
            return "cited_by", await self._refs.cited_by([spec.target]), []
        if spec.source:
            own = await self._refs.list_by_paper(spec.source)
            if spec.work:
                titles = {r.ref_id for r in await self._refs.match_titles(spec.work, 50)}
                return "cites", [r for r in own if r.ref_id in titles], []
            linked = [r for r in own if r.linked_paper_id]
            return "cites", linked or own, []
        if spec.work:
            found = await self._refs.match_titles(spec.work)
            in_lib = {r.linked_paper_id for r in found if r.linked_paper_id}
            if len(in_lib) == 1:  # 名字其实对应一篇库内论文：按「谁引用了它」处理
                return "cited_by", await self._refs.cited_by(list(in_lib)), []
            return "external", found, [spec.work] if found else []
        return "none", [], []

    async def run(
        self, spec: CiteSpec, query_vec: list[float], filters: dict[str, Any] | None = None
    ) -> CitationHits:
        case, refs, missing = await self._find(spec)
        refs = _dedupe(refs)[: self._max_refs]
        trace: dict[str, Any] = {"case": case, "n_refs": len(refs)}
        if missing:
            trace["missing_works"] = missing
        if not refs:
            trace["skipped"] = "work_not_found" if case in ("external", "none") else "no_citations"
            return CitationHits(trace=trace)

        by_paper: dict[str, list[str]] = {}
        for r in refs:
            by_paper.setdefault(r.paper_id, []).append(r.ref_id)
        base = {k: v for k, v in (filters or {}).items() if k == "collection"}

        async def contexts(paper_id: str, ref_ids: list[str]) -> list[Evidence]:
            f = {**base, "paper_ids": [paper_id], "cites": ref_ids}
            return await self._vs.search_dense(query_vec, f, self._ctx)

        lists = await asyncio.gather(*(contexts(p, ids) for p, ids in by_paper.items()))
        citing = [e for lst in lists for e in lst]
        for e in citing:
            e.role = "citing"
        trace["n_citing"] = len(citing)
        return CitationHits(
            references=[reference_evidence(r, self._short) for r in refs],
            citing=citing,
            trace=trace,
        )
