"""跨模块共享的领域模型。

与 `core.ingest.schema`（解析产出的 Document IR）分工：
- schema.py 描述「论文被解析成什么」(PaperIR / Block / BBox / Reference)
- domain.py 描述「检索与问答过程中流动的东西」(Chunk / Query / Evidence / Claim)

所有类型都是 Pydantic 模型，便于校验、序列化（API 边界）和测试构造。
"""

from __future__ import annotations

from enum import IntEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.ingest.schema import BBox, Provenance

# --------------------------------------------------------------------------- #
# 多粒度索引单元（PRD 第 08 章）
# --------------------------------------------------------------------------- #


class Granularity(IntEnum):
    """四层索引。数值越小粒度越粗。"""

    PAPER = 0  # L0 整篇：标题 + 摘要 + 结构化摘要
    SECTION = 1  # L1 章节：章节摘要
    CHUNK = 2  # L2 段落：~400 token，主要召回单元
    ELEMENT = 3  # L3 元素：表格行 / 公式 / 图注


ChunkKind = Literal["paper", "section", "text", "table", "figure", "equation"]


class Chunk(BaseModel):
    """一个可被索引和召回的单元。

    `context_prefix` 是 Contextual Retrieval 的上下文前缀（PRD 第 08 章），
    入库时与 `text` 拼接后一起做 embedding 与 BM25，解决 chunk 缺主语的问题。
    """

    id: str
    paper_id: str
    collection: str = ""  # 所属文献库，检索时按它过滤
    level: Granularity
    text: str
    context_prefix: str = ""
    section_path: list[str] = Field(default_factory=list)
    provenance: Provenance
    # 结构化切分（v2）补充的字段；旧切分器不填，保持默认值
    kind: ChunkKind = "text"
    label: str | None = None  # 元素块的编号：Table 2 / Figure 1 / Eq. 4
    parent_id: str | None = None  # 子块、元素块所在的父块
    mentions: list[str] = Field(default_factory=list)  # 子块正文提到的元素编号
    elements: list[str] = Field(default_factory=list)  # 子块里题注占位对应的元素 block_id
    cites: list[str] = Field(default_factory=list)  # 正文引用标记对应的参考文献 ref_id
    lang: str = "en"
    tokens: int = 0

    @property
    def indexed_text(self) -> str:
        """真正进入索引的文本：上下文前缀 + 正文。"""
        return f"{self.context_prefix}\n\n{self.text}".strip() if self.context_prefix else self.text


class ParentBlock(BaseModel):
    """父块：同一节内连续的子块。不向量化，命中子块后整块交给生成模型。"""

    id: str
    paper_id: str
    section_path: list[str] = Field(default_factory=list)
    text: str
    child_ids: list[str] = Field(default_factory=list)
    block_ids: list[str] = Field(default_factory=list)
    tokens: int = 0


class ElementRecord(BaseModel):
    """元素表的一条记录：图、表、编号公式的完整内容，按 block_id 或 论文+编号 取用。"""

    block_id: str
    paper_id: str
    kind: Literal["table", "figure", "equation"]
    label: str | None = None
    label_no: int | None = None
    section_path: list[str] = Field(default_factory=list)
    parent_id: str | None = None
    bboxes: list[BBox] = Field(default_factory=list)
    caption: str = ""
    sub_captions: list[str] = Field(default_factory=list)
    markdown: str = ""  # 表格（最多 40 行）
    html: str = ""  # 表格原始 HTML
    latex: str = ""  # 公式
    img_paths: list[str] = Field(default_factory=list)  # MinerU 压缩包内的截图路径
    mention_chunk_ids: list[str] = Field(default_factory=list)
    text: str = ""  # 元素块的检索文本（无元素块时为空）


def label_text(kind: str, no: int) -> str:
    """元素编号的规范文本，与切分时的 label 一致：Table 2 / Figure 1 / Eq. 4。"""
    return {"table": f"Table {no}", "figure": f"Figure {no}"}.get(kind, f"Eq. {no}")


class ReferenceRecord(BaseModel):
    """一条结构化的参考文献。linked_paper_id 指向库内论文（按规范化标题匹配）。"""

    ref_id: str  # <paper_id>:r<序号>
    paper_id: str
    idx: int  # 在参考文献列表里的序号，从 0 开始；数字式引用 [n] 对应 idx = n - 1
    raw: str
    authors: list[str] = Field(default_factory=list)
    first_author: str = ""  # 第一作者姓氏，作者年份式引用用它匹配
    year: int | None = None
    year_suffix: str = ""  # 2021a 里的 a
    title: str = ""
    title_norm: str = ""
    arxiv_id: str = ""
    doi: str = ""
    linked_paper_id: str | None = None
    n_contexts: int = 0  # 正文里被引用了几处（按正文块计）


class CiteSpec(BaseModel):
    """引用题要查的关系：source 引用了 target。source / target 是库内 paper_id；
    work 是问题里点名、但不在库内的工作名称（按参考文献标题匹配）。"""

    source: str | None = None
    target: str | None = None
    work: str | None = None


class NumericSlots(BaseModel):
    """数值题的槽位，每项可空；conditions 如 {"rank": "8", "context_length": "32768"}。"""

    method: str = ""
    dataset: str = ""
    metric: str = ""
    conditions: dict[str, str] = Field(default_factory=dict)

    def empty(self) -> bool:
        return not (self.method or self.dataset or self.metric)


class ChunkSet(BaseModel):
    """一篇论文的切分结果：可检索的块、父块、元素表。"""

    paper_id: str
    chunker: str
    chunks: list[Chunk]
    parents: list[ParentBlock] = Field(default_factory=list)
    elements: list[ElementRecord] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# 检索
# --------------------------------------------------------------------------- #

QueryIntent = Literal["factoid", "numeric", "survey", "paper_specific"]


class Query(BaseModel):
    """一次检索请求。经 Query 处理后填充 embedding / sparse / intent。"""

    text: str
    intent: QueryIntent = "factoid"
    filters: dict[str, Any] = Field(default_factory=dict)  # year / venue / collection / 权限
    dense_vec: list[float] | None = None
    sparse_vec: dict[int, float] | None = None  # term_id -> weight
    seed_papers: list[str] = Field(default_factory=list)
    top_k: int = 10


class Evidence(BaseModel):
    """一条检索到的证据。`id` 在生成时作为 [eid] 被引用。"""

    id: str
    text: str
    score: float = 0.0
    provenance: Provenance
    section_path: list[str] = Field(default_factory=list)
    # 检索流水线（core/retrieval/pipeline.py）用的切块元数据；旧路径不读，保持默认值
    level: int | None = None
    kind: str = "text"
    label: str | None = None
    parent_id: str | None = None
    mentions: list[str] = Field(default_factory=list)
    elements: list[str] = Field(default_factory=list)
    tokens: int = 0
    # 在上下文里的角色：hit 检索命中 / label 编号直取 / parent 父块 /
    # attachment 图表附件 / mention 提及该图表的正文 /
    # reference 参考文献条目 / citing 正文里引用它的那段话 / row 数值行
    role: str = "hit"

    model_config = {"frozen": False}


# --------------------------------------------------------------------------- #
# 引用校验（PRD 第 11 章）
# --------------------------------------------------------------------------- #


class Claim(BaseModel):
    """答案里的一条「论断 + 引用」。"""

    text: str
    eids: list[str] = Field(default_factory=list)
    supported: bool = False
    best_eid: str | None = None
    span: Provenance | None = None  # 命中证据内最相似句子的位置，供前端精确高亮
    # 第 9 天（V1–V6）
    score: float | None = None  # 判官支持度：1 支持 / 0.5 部分 / 0 不支持；没判过为 None
    label: str = ""  # supported / partial / unsupported / uncited_fact / uncited_other
    numbers_ok: bool = True  # V2：论断里的数字都能在所引证据里找到
    invalid_eids: list[str] = Field(default_factory=list)  # V1：引了证据表里不存在的编号
    raw: str | None = None  # V5：改写前的原句（没改写为 None）
    start: int = -1  # 论断在原答案中的区间（不含引用标记），供改写回写
    end: int = -1


class VerifiedAnswer(BaseModel):
    """校验后的答案。

    `trust` = 有据论断 / (带引用的论断 + 缺引用的事实句)（V6，第 9 天起）；
    `trust_cited` = 旧口径，只在带引用的论断上算。
    """

    answer: str
    claims: list[Claim] = Field(default_factory=list)
    trust: float = 0.0
    answer_raw: str | None = None  # V5：改写回写前的原答案（没有改写为 None）
    trust_cited: float = 0.0
    missing_citation: float = 0.0  # V6：缺引用的事实句 / 全部事实性论断
    invalid_citations: int = 0  # V1：引用编号不在证据表里的次数
