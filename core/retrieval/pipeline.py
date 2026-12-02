"""检索流水线 v2（第 6 天）：信号路由 + 可开关的检索增强。

与 `hybrid.py`（MVP 原检索：稠密 + 稀疏 → RRF → 重排）分开放，不改原检索。
`PipelineConfig` 每项一个开关，全部关闭时行为等同原检索，作为消融的基线。

执行顺序（方案 B2.1，第 6 天续补充问题理解、子查询）：
  1. 路由：意图 + 信号（signals.py）；understand 开启时再调一次 LLM 得到题型、英文查询、
     点名论文、子查询（understand.py），失败退回规则
  2. 查询准备：中文问题补英文检索查询；english_only 时只用英文检索和重排
  3. 并发召回：稠密（每个查询）、稀疏（英文查询优先）、
     只检索 L3 的稠密（l3_path，有数值/图表信号时）；level_control 按题型限制层级；
     paper_scope 把检索限定在点名的论文内
  4. RRF 融合 → 前 fuse_top 条 → 重排
  4b. sub_queries：每个子查询各自检索、重排，与主查询的排序轮流合并
  5. dedupe：覆盖的解析块被更靠前的一条完全包含时去掉（文本包含或覆盖更大）
  6. paper_quota：多论文题按论文轮流取（已用子查询时不再做）
  7. label_lookup：点名的编号从元素表直取，排在最前，不参与排序
  8. 预取扩展：父块（parent，parent_by_kind 时只用于方法、对比题）、图表附件、提及正文

`pack(result, budget, config)` 是纯函数：按排序把切块放进 token 预算，放不下的跳过；
父块替换、附件、提及正文都在这里按预算放入，各自带 role，评测可以分口径统计。
预算按题型取 `result.budget`（budget_for）。
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from typing import Any

from core.domain import ElementRecord, Evidence, ParentBlock
from core.ingest.schema import Provenance
from core.ports import (
    ChunkFetcher,
    ElementStore,
    Embedder,
    LLMClient,
    ParentStore,
    Reranker,
    VectorStore,
)
from core.retrieval.hybrid import rrf_fuse
from core.retrieval.signals import RouteResult, route
from core.retrieval.understand import SubQuery, Understanding, understand
from core.text.tokens import estimate_tokens

TRANSLATE_PROMPT = (
    "把下面的问题改写成用于检索英文学术论文的英文查询。要求：英文术语、缩写、模型名、"
    "数据集名保持原样（如 RoPE、PG19、LLaMA）；中文术语译成论文里的常用说法"
    "（如 困惑度→perplexity，位置插值→position interpolation）；不要补充问题里没有的信息；"
    "只输出英文查询本身。\n\n问题：{question}"
)

_MENTION_LABEL = re.compile(r"^(Table|Figure|Eq\.)\s*(\d+)$")
_KIND_OF = {"Table": "table", "Figure": "figure", "Eq.": "equation"}


@dataclass
class PipelineConfig:
    translate: bool = False  # ① 中文问题补英文查询：稠密(中) + 稠密(英) + 稀疏(英)
    label_lookup: bool = False  # ② 编号直取，排最前
    l3_path: bool = False  # ③ 有数值/图表信号时额外跑一路只检索 L3 的稠密
    level_control: bool = False  # ④ 默认只检 L2/L3；综述、多论文题加上 L0
    dedupe: bool = False  # ⑤ 覆盖的解析块被更靠前的一条包含时去掉
    paper_quota: bool = False  # ⑦ 多论文题每篇保底
    parent: bool = False  # 6.5 子块换成父块（放得下时）
    attachments: bool = False  # 6.4 挂图表附件：占位元素 + 提到的元素
    reverse_mention: bool = False  # D3 命中图表时带上提到它的正文切块
    # 第 6 天续（12-02）
    understand: bool = False  # LLM 问题理解：英文查询、题型、点名论文、子查询（一次调用）
    english_only: bool = False  # 中文问题只用英文查询检索和重排（需要英文查询）
    paper_scope: bool = False  # 点名了论文且不是综述题：检索限定在这些论文内
    sub_queries: bool = False  # 用问题理解拆出的子查询分别检索，轮流合并
    parent_by_kind: bool = False  # 父块替换只用于方法、对比题（需同时打开 parent）
    attach_limit: bool = False  # 附件只在有数值/图表/编号信号时挂，每题最多 attach_max 个
    recall_limit: int = 100
    fuse_top: int = 50
    sub_top: int = 30  # 每个子查询重排的候选数
    quota_per_paper: int = 2
    label_max: int = 3
    attach_max: int = 3
    prefetch_top: int = 40  # 只给排序前 N 条预取扩展（预算内放不了更多）
    max_mention_chunks: int = 2
    translate_model: str | None = None
    understand_model: str | None = None

    @classmethod
    def all_on(cls, **kw: Any) -> PipelineConfig:
        flags = {f: True for f in SWITCHES}
        return cls(**{**flags, **kw})

    @classmethod
    def day6_best(cls, **kw: Any) -> PipelineConfig:
        """第 6 天消融最好的组合：全开 − 父块替换。"""
        flags = {f: True for f in SWITCHES if f != "parent"}
        return cls(**{**flags, **kw})

    @classmethod
    def final(cls, **kw: Any) -> PipelineConfig:
        """第 6 天续方案：第 6 天开关全开 + 新开关全开（父块只用于方法、对比题）。"""
        flags = {f: True for f in (*SWITCHES, *NEW_SWITCHES)}
        return cls(**{**flags, **kw})


SWITCHES = (
    "translate",
    "label_lookup",
    "l3_path",
    "level_control",
    "dedupe",
    "paper_quota",
    "parent",
    "attachments",
    "reverse_mention",
)
NEW_SWITCHES = (
    "understand",
    "english_only",
    "paper_scope",
    "sub_queries",
    "parent_by_kind",
    "attach_limit",
)
LARGE_KINDS = ("method", "comparison", "survey")  # 证据预算放宽的题型
PARENT_KINDS = ("method", "comparison")  # 父块替换的题型


def budget_for(kind: str, small: int = 3500, large: int = 5000) -> int:
    """按题型的证据预算（用户 12-02 定）：事实/数值/位置/引用 3500，方法/对比/综述 5000。"""
    return large if kind in LARGE_KINDS else small


@dataclass
class RetrievalResult:
    route: RouteResult
    queries: dict[str, str]  # {"orig": ..., "en": ...}
    candidates: list[Evidence]  # 融合后送进重排的候选（重排前顺序）
    ranked: list[Evidence]  # 最终排序：编号直取在最前，其后是重排、去重、配额后的命中
    parents: dict[str, Evidence] = field(default_factory=dict)  # parent_id → 父块
    attachments: dict[str, list[Evidence]] = field(default_factory=dict)  # 命中 id → 附件
    mention_chunks: dict[str, list[Evidence]] = field(default_factory=dict)  # 命中 id → 正文
    trace: dict[str, Any] = field(default_factory=dict)
    # 逐步中间结果（观测用）：各路召回、重排后（去重/配额/编号直取之前）
    paths: dict[str, list[Evidence]] = field(default_factory=dict)
    reranked: list[Evidence] = field(default_factory=list)
    kind: str = "fact"  # 题型：问题理解给出，没有时由规则路由推断
    understanding: Understanding | None = None
    sub_ranked: dict[str, list[Evidence]] = field(default_factory=dict)  # 子查询 → 重排结果
    use_parent: bool = False  # 本题是否做父块替换（parent 开关 + 题型）

    @property
    def budget(self) -> int:
        return budget_for(self.kind)


def kind_from_route(r: RouteResult) -> str:
    """没有问题理解时，按规则路由推断题型。"""
    s = r.signals
    if r.intent == "survey":
        return "survey"
    if s.labels:
        return "location"
    if s.citation:
        return "citation"
    if len(s.papers) >= 2:
        return "comparison"
    if s.numeric:
        return "numeric"
    return "fact"


def round_robin(lists: list[list[Evidence]]) -> list[Evidence]:
    """多路排序轮流取（第 1 名们、第 2 名们……），按 id 去重。"""
    out: list[Evidence] = []
    seen: set[str] = set()
    for i in range(max((len(x) for x in lists), default=0)):
        for lst in lists:
            if i < len(lst) and lst[i].id not in seen:
                out.append(lst[i])
                seen.add(lst[i].id)
    return out


# --------------------------------------------------------------------------- #
# 纯函数：去重、配额、装入预算
# --------------------------------------------------------------------------- #


def coverage(ev: Evidence) -> set[str]:
    return set(ev.provenance.block_ids or [ev.provenance.block_id])


def dedupe(ranked: list[Evidence]) -> list[Evidence]:
    """去掉被更靠前的一条包含的切块：覆盖的解析块是其子集，且文本被包含或对方覆盖更大。

    同一段落被切成两块时覆盖相同、文本互不包含，两块都保留。
    """
    kept: list[Evidence] = []
    for ev in ranked:
        cov = coverage(ev)
        norm = " ".join(ev.text.split())
        redundant = False
        for k in kept:
            kcov = coverage(k)
            if cov <= kcov and (len(kcov) > len(cov) or norm in " ".join(k.text.split())):
                redundant = True
                break
        if not redundant:
            kept.append(ev)
    return kept


def quota_order(ranked: list[Evidence], papers: list[str], per_paper: int) -> list[Evidence]:
    """按论文轮流取：每篇取前 per_paper 条排在前面（论文顺序按各自最好的一条），其余保持原序。"""
    groups: dict[str, list[Evidence]] = {p: [] for p in papers}
    for ev in ranked:
        g = groups.get(ev.provenance.paper_id)
        if g is not None and len(g) < per_paper:
            g.append(ev)
    order = sorted((p for p in papers if groups[p]), key=lambda p: ranked.index(groups[p][0]))
    front: list[Evidence] = []
    for i in range(per_paper):
        front += [groups[p][i] for p in order if i < len(groups[p])]
    chosen = {id(e) for e in front}
    return front + [e for e in ranked if id(e) not in chosen]


def pack(result: RetrievalResult, budget: int, cfg: PipelineConfig) -> list[Evidence]:
    """按排序装入 token 预算（放不下的跳过）。

    - parent：命中子块时换成父块，同一父块只放一次；父块放不下时退回子块
    - attachments / reverse_mention：有数值、图表或编号信号时紧跟在命中后面放；
      否则等所有命中放完，用剩余预算再放
    """
    out: list[Evidence] = []
    seen: set[str] = set()
    used = 0
    n_att = 0
    s = result.route.signals
    strong = s.numeric or s.figure or bool(s.labels)
    use_parent = result.use_parent or (cfg.parent and not cfg.parent_by_kind)

    def add(ev: Evidence) -> bool:
        nonlocal used, n_att
        if ev.id in seen:
            return False
        if cfg.attach_limit and ev.role == "attachment" and (not strong or n_att >= cfg.attach_max):
            return False
        t = estimate_tokens(ev.text)
        if used + t > budget:
            return False
        out.append(ev)
        seen.add(ev.id)
        used += t
        if ev.role == "attachment":
            n_att += 1
        return True

    deferred: list[Evidence] = []
    for ev in result.ranked:
        unit = ev
        if use_parent and ev.parent_id and ev.level == 2 and ev.parent_id in result.parents:
            par = result.parents[ev.parent_id]
            if par.id in seen:
                continue
            if used + estimate_tokens(par.text) <= budget:
                unit = par
        if ev.id in seen or not add(unit):
            continue
        extra: list[Evidence] = []
        if cfg.attachments:
            extra += result.attachments.get(ev.id, [])
        if cfg.reverse_mention:
            extra += result.mention_chunks.get(ev.id, [])
        if strong:
            for a in extra:
                add(a)
        else:
            deferred += extra
    for a in deferred:
        add(a)
    return out


def element_evidence(rec: ElementRecord, role: str) -> Evidence:
    """元素表记录 → 证据。id 与元素块相同（<paper>:E:bN），便于和检索命中去重。"""
    body = rec.text or "\n".join(
        x for x in (rec.caption, rec.markdown, f"$${rec.latex}$$" if rec.latex else "") if x
    )
    return Evidence(
        id=f"{rec.paper_id}:E:{rec.block_id.split(':')[-1]}",
        text=body,
        provenance=Provenance(
            paper_id=rec.paper_id, block_id=rec.block_id, block_ids=[rec.block_id]
        ),
        section_path=rec.section_path,
        level=3,
        kind=rec.kind,
        label=rec.label,
        parent_id=rec.parent_id,
        tokens=estimate_tokens(body),
        role=role,
    )


def parent_evidence(p: ParentBlock) -> Evidence:
    return Evidence(
        id=p.id,
        text=p.text,
        provenance=Provenance(
            paper_id=p.paper_id,
            block_id=p.block_ids[0] if p.block_ids else p.id,
            block_ids=p.block_ids,
        ),
        section_path=p.section_path,
        level=2,
        tokens=p.tokens or estimate_tokens(p.text),
        role="parent",
    )


# --------------------------------------------------------------------------- #
# 流水线
# --------------------------------------------------------------------------- #


class RetrievalPipeline:
    def __init__(
        self,
        *,
        embedder: Embedder,
        vector_store: VectorStore,
        reranker: Reranker,
        config: PipelineConfig | None = None,
        llm: LLMClient | None = None,
        parent_store: ParentStore | None = None,
        element_store: ElementStore | None = None,
        chunk_fetcher: ChunkFetcher | None = None,
        chunker: str = "v2",
        paper_aliases: dict[str, list[str]] | None = None,
    ) -> None:
        self.cfg = config or PipelineConfig()
        self._embedder = embedder
        self._vs = vector_store
        self._reranker = reranker
        self._llm = llm
        self._parents = parent_store
        self._elements = element_store
        self._fetcher = chunk_fetcher
        self._chunker = chunker
        self._aliases = paper_aliases or {}
        # 问题理解用：提示词里列简称（每篇第一个名字），解析时简称和别名都能映射回 paper_id
        self._shorts = [names[0] for names in self._aliases.values() if names]
        self._name_to_id = {n: pid for pid, names in self._aliases.items() for n in names}

    async def _translate(self, text: str) -> str | None:
        if self._llm is None:
            return None
        out = await self._llm.complete(
            TRANSLATE_PROMPT.format(question=text), model=self.cfg.translate_model
        )
        out = out.strip().strip('"').strip()
        return out or None

    def _levels(self, r: RouteResult, kind: str | None, papers: list[str]) -> list[int] | None:
        """层级控制：默认只检 L2/L3；综述、对比（有问题理解时按题型）或点名 ≥ 2 篇加上 L0。"""
        if not self.cfg.level_control:
            return None
        wide = kind in ("survey", "comparison") if kind else r.intent == "survey"
        if wide or len(papers) >= 2:
            return [0, 2, 3]
        return [2, 3]

    async def retrieve(self, text: str, filters: dict[str, Any] | None = None) -> RetrievalResult:
        cfg = self.cfg
        r = route(text, self._aliases)
        s = r.signals
        u: Understanding | None = None
        if cfg.understand and self._llm is not None:
            u = await understand(
                text, self._llm, self._shorts, self._name_to_id, model=cfg.understand_model
            )
        kind = u.kind if u else kind_from_route(r)
        papers = list(dict.fromkeys([*(u.papers if u else []), *s.papers]))

        queries = {"orig": text}
        if s.lang == "zh":
            if u:
                queries["en"] = u.english_query
            elif cfg.translate:
                en = await self._translate(text)
                if en:
                    queries["en"] = en
        # english_only：中文问题只用英文查询检索、重排（语料是英文）
        en_only = cfg.english_only and "en" in queries
        search_q = [queries["en"]] if en_only else list(dict.fromkeys(queries.values()))
        rerank_q = queries["en"] if en_only else text
        subs = u.sub_queries if (u and cfg.sub_queries) else []
        texts = list(dict.fromkeys([*search_q, *(q.query for q in subs)]))
        vecs = dict(zip(texts, await self._embedder.embed(texts), strict=True))

        base_filters = dict(filters or {})
        levels = self._levels(r, kind if u else None, papers)
        if levels is not None:
            base_filters["levels"] = levels
        scoped = cfg.paper_scope and bool(papers) and kind != "survey"
        if scoped:
            base_filters["paper_ids"] = papers
        limit = cfg.recall_limit
        sparse_q = queries.get("en", text)  # 稀疏是英文词法，有英文查询就只用它
        jobs: list[tuple[str, Any]] = [
            (f"dense:{i}", self._vs.search_dense(vecs[t][0], base_filters, limit))
            for i, t in enumerate(search_q)
        ]
        jobs.append(("sparse", self._vs.search_sparse(vecs[sparse_q][1], base_filters, limit)))
        if cfg.l3_path and (s.numeric or s.figure):
            l3 = {**base_filters, "levels": [3]}
            jobs.append(("l3", self._vs.search_dense(vecs[search_q[-1]][0], l3, limit)))
        results = await asyncio.gather(*(j for _, j in jobs))
        paths = {name: res for (name, _), res in zip(jobs, results, strict=True)}

        candidates = rrf_fuse(list(paths.values()))[: cfg.fuse_top]
        pre = [c.model_copy() for c in candidates]
        # top_k 取 fuse_top：重排全部候选得到完整排序（与第 5 天评测一致）
        ranked = (
            await self._reranker.rerank(rerank_q, candidates, cfg.fuse_top) if candidates else []
        )
        reranked = [e.model_copy() for e in ranked]

        sub_ranked: dict[str, list[Evidence]] = {}
        if subs:
            sub_ranked = await self._run_subs(subs, vecs, base_filters, scoped)
            ranked = round_robin([ranked, *sub_ranked.values()])
        if cfg.dedupe:
            ranked = dedupe(ranked)
        if cfg.paper_quota and not subs:
            groups = papers if len(papers) >= 2 else []
            if not groups and kind == "survey":
                groups = list(dict.fromkeys(e.provenance.paper_id for e in ranked))[:6]
            if len(groups) >= 2:
                ranked = quota_order(ranked, groups, cfg.quota_per_paper)

        labels: list[Evidence] = []
        if cfg.label_lookup and self._elements is not None and s.labels:
            labels = await self._lookup_labels(rerank_q, r, base_filters, papers)
            ids = {e.id for e in labels}
            ranked = labels + [e for e in ranked if e.id not in ids]

        res = RetrievalResult(
            route=r,
            queries=queries,
            candidates=pre,
            ranked=ranked,
            trace={
                "paths": {k: len(v) for k, v in paths.items()},
                "levels": levels,
                "labels": [e.label for e in labels],
                "kind": kind,
                "papers": papers,
                "scoped": scoped,
                "sub_queries": [q.query for q in subs],
            },
            paths=paths,
            reranked=reranked,
            kind=kind,
            understanding=u,
            sub_ranked=sub_ranked,
            use_parent=cfg.parent and (not cfg.parent_by_kind or kind in PARENT_KINDS),
        )
        await self._prefetch(res)
        return res

    async def _run_subs(
        self,
        subs: list[SubQuery],
        vecs: dict[str, tuple[list[float], dict[int, float]]],
        base_filters: dict[str, Any],
        scoped: bool,
    ) -> dict[str, list[Evidence]]:
        """每个子查询：稠密 + 稀疏 → RRF 前 sub_top → 用子查询重排。带论文的子查询限定到该论文。"""
        cfg = self.cfg

        async def one(q: SubQuery) -> list[Evidence]:
            f = dict(base_filters)
            if q.paper:
                f["paper_ids"] = [q.paper]
            dv, sv = vecs[q.query]
            dense, sparse = await asyncio.gather(
                self._vs.search_dense(dv, f, cfg.recall_limit),
                self._vs.search_sparse(sv, f, cfg.recall_limit),
            )
            cands = rrf_fuse([dense, sparse])[: cfg.sub_top]
            return await self._reranker.rerank(q.query, cands, cfg.sub_top) if cands else []

        lists = await asyncio.gather(*(one(q) for q in subs))
        return {q.query: lst for q, lst in zip(subs, lists, strict=True)}

    async def _lookup_labels(
        self, text: str, r: RouteResult, filters: dict[str, Any], papers: list[str]
    ) -> list[Evidence]:
        assert self._elements is not None
        scope = papers or list(self._aliases) or filters.get("paper_ids", [])
        found: list[Evidence] = []
        for ref in r.signals.labels:
            if ref.kind not in ("table", "figure", "equation") or not ref.no.isdigit():
                continue
            recs = await self._elements.find(scope, ref.kind, int(ref.no), chunker=self._chunker)
            evs = [element_evidence(x, "label") for x in recs]
            if len(evs) > self.cfg.label_max:  # 范围内多篇都有同编号：按与问题的相关度取前几个
                evs = await self._reranker.rerank(text, evs, self.cfg.label_max)
                for e in evs:
                    e.role = "label"
            found += [e for e in evs if e.id not in {f.id for f in found}]
        return found

    async def _prefetch(self, res: RetrievalResult) -> None:
        cfg = self.cfg
        top = res.ranked[: cfg.prefetch_top]
        if res.use_parent and self._parents is not None:
            pids = list(dict.fromkeys(e.parent_id for e in top if e.level == 2 and e.parent_id))
            for p in await self._parents.get(pids, chunker=self._chunker):
                res.parents[p.id] = parent_evidence(p)
        if self._elements is None:
            return
        numeric = res.route.signals.numeric
        if cfg.attachments:
            for ev in top:
                if ev.level != 2:
                    continue
                recs = await self._elements.get(ev.elements, chunker=self._chunker)
                for label in ev.mentions:
                    m = _MENTION_LABEL.match(label)
                    if m:
                        recs += await self._elements.find(
                            [ev.provenance.paper_id],
                            _KIND_OF[m.group(1)],
                            int(m.group(2)),
                            chunker=self._chunker,
                        )
                atts = list({x.block_id: element_evidence(x, "attachment") for x in recs}.values())
                if numeric:  # 数值题优先挂表格
                    atts.sort(key=lambda a: a.kind != "table")
                if atts:
                    res.attachments[ev.id] = atts
        if cfg.reverse_mention and self._fetcher is not None:
            for ev in top:
                if ev.level != 3 or ev.kind not in ("table", "figure"):
                    continue
                recs = await self._elements.get([ev.provenance.block_id], chunker=self._chunker)
                ids = [c for r in recs for c in r.mention_chunk_ids][: cfg.max_mention_chunks]
                chunks = await self._fetcher.fetch(ids)
                for c in chunks:
                    c.role = "mention"
                if chunks:
                    res.mention_chunks[ev.id] = chunks
