"""结构化切分器（v2）：父子块 + 元素表，不调用 LLM。设计见 eval/docs/切分方案.md。

流程（同一节内，按阅读顺序）：
1. 段落单元：公式与引出句、说明句粘连；列表项跟着引出句；图表在原位置放题注占位；
2. 子块：单元累加到约 300 token（150–450），在单元边界（话题边界）断开；超长单元按句切、重叠 1 句；
3. 父块：同节内连续子块累加到 1200 token；
4. 元素块与元素表：交给 core.index.elements。

旧切分器 core.index.chunker.MultiGranularityChunker 保留为 v1，作为消融实验的对照组。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from core.domain import Chunk, ChunkSet, Granularity, ParentBlock
from core.index.elements import build_elements, find_mentions, placeholder
from core.ingest.schema import BBox, Block, PaperIR, Provenance
from core.text.sentences import split_sentences
from core.text.tokens import estimate_tokens

CHUNK_MIN = 150
CHUNK_TARGET = 300
CHUNK_MAX = 450
TAIL_MERGE_MAX = 550  # 一节最后不足 CHUNK_MIN 的尾巴并入前一块后的上限
PARENT_MAX = 1200

_LIST_ITEM = re.compile(r"^\s*(?:[•·▪●◦\-–]\s|\(?\d{1,2}[.)]\s|\([a-z]\)\s)")
_CONTINUATION = re.compile(
    r"^\s*(?:where|with|for|here|and|which|such|so|or|but|then|thus|i\.e\.|e\.g\.)\b|^\s*[a-z(]"
)


@dataclass
class _Item:
    block: Block
    text: str
    role: str  # text / equation / element（图表占位）


@dataclass
class _Unit:
    items: list[_Item] = field(default_factory=list)

    @property
    def tokens(self) -> int:
        return sum(estimate_tokens(i.text) for i in self.items)


@dataclass
class _Piece:
    """一个子块的内容：来自若干单元的条目；被迫切开的超长单元带重叠句。"""

    items: list[_Item]
    text: str
    overlap: str = ""  # 开头重复上一块的那一句（父块拼接时去掉）


def _render(b: Block) -> _Item | None:
    if b.type == "text":
        return _Item(b, b.content.strip(), "text") if b.content.strip() else None
    if b.type == "equation":
        return _Item(b, f"$${b.content}$$", "equation")
    if b.type in ("table", "figure"):
        ph = placeholder(b)
        return _Item(b, ph, "element") if ph else None
    return None


def _units(blocks: list[Block]) -> list[_Unit]:
    """一节的块组成不可拆的段落单元。"""
    units: list[_Unit] = []
    for b in blocks:
        item = _render(b)
        if item is None:
            continue
        cur = units[-1] if units else None
        last = cur.items[-1] if cur else None
        glue = False
        if cur is not None and last is not None:
            if item.role in ("equation", "element"):
                glue = True  # 公式跟着引出句；图表占位留在原位置
            elif _LIST_ITEM.match(item.text):
                glue = True  # 列表项跟着引出句和前面的列表项
            elif last.role == "equation" and _CONTINUATION.match(item.text):
                glue = True  # where / with / 小写开头：公式的说明句
            elif (
                last.role == "text"
                and _CONTINUATION.match(item.text)
                and not item.text[:1].isdigit()
            ):
                glue = True  # 被版面拆开的同一段落
        if glue and cur is not None:
            cur.items.append(item)
        else:
            units.append(_Unit([item]))
    return units


def _join(items: list[_Item]) -> str:
    return "\n\n".join(i.text for i in items)


def _split_long(unit: _Unit) -> list[_Piece]:
    """超长单元按句切开，相邻两块重叠 1 句。"""
    sents = split_sentences(_join(unit.items))
    pieces: list[_Piece] = []
    cur: list[str] = []
    overlap = ""
    for s in sents:
        if cur and estimate_tokens(" ".join(cur) + s) > CHUNK_TARGET:
            body = " ".join(cur)
            pieces.append(_Piece(unit.items, (overlap + " " + body).strip(), overlap))
            overlap = cur[-1]
            cur = []
        cur.append(s)
    if cur:
        pieces.append(_Piece(unit.items, (overlap + " " + " ".join(cur)).strip(), overlap))
    return pieces


def _pieces(units: list[_Unit]) -> list[_Piece]:
    """单元合并成子块。"""
    out: list[_Piece] = []
    cur: list[_Unit] = []
    tok = 0

    def flush() -> None:
        nonlocal cur, tok
        if cur:
            items = [i for u in cur for i in u.items]
            out.append(_Piece(items, _join(items)))
        cur, tok = [], 0

    for u in units:
        t = u.tokens
        if t > CHUNK_MAX:
            flush()
            out.extend(_split_long(u))
            continue
        if cur and (tok + t > CHUNK_MAX or (tok + t > CHUNK_TARGET and tok >= CHUNK_MIN)):
            flush()
        cur.append(u)
        tok += t
    if cur:
        tail = sum(x.tokens for x in cur)
        prev = out[-1] if out else None
        if (
            prev is not None
            and not prev.overlap
            and tail < CHUNK_MIN
            and estimate_tokens(prev.text) + tail <= TAIL_MERGE_MAX
        ):
            items = prev.items + [i for u in cur for i in u.items]
            out[-1] = _Piece(items, _join(items))
            cur = []
        flush()
    return out


def _sections(paper: PaperIR) -> list[tuple[list[str], list[Block]]]:
    """按阅读顺序把块分成连续的章节段。"""
    out: list[tuple[list[str], list[Block]]] = []
    for b in paper.blocks:
        if b.type not in ("text", "equation", "table", "figure"):
            continue
        if out and out[-1][0] == b.section_path:
            out[-1][1].append(b)
        else:
            out.append((list(b.section_path), [b]))
    return out


def _bboxes(items: list[_Item]) -> list[BBox]:
    seen: list[BBox] = []
    for i in items:
        if i.role != "element":
            seen += [bb for bb in i.block.bboxes if bb not in seen]
    return seen


class StructuredChunker:
    name = "v2"

    def prefix(self, paper: PaperIR, section_path: list[str]) -> str:
        path = " > ".join([paper.title, *section_path])
        return f"[{path}]"

    def split(self, paper: PaperIR) -> ChunkSet:
        pid = paper.paper_id
        chunks: list[Chunk] = []
        parents: list[ParentBlock] = []
        prefix_of: dict[str, str] = {}
        parent_of: dict[str, str] = {}
        mention_index: dict[str, list[str]] = {}

        abstract = f"{paper.title}\n\n{paper.abstract}".strip()
        chunks.append(
            Chunk(
                id=f"{pid}:L0",
                paper_id=pid,
                level=Granularity.PAPER,
                kind="paper",
                text=abstract,
                provenance=Provenance(paper_id=pid, block_id="__paper__"),
                tokens=estimate_tokens(abstract),
            )
        )
        n = 0
        for path, blocks in _sections(paper):
            prefix = self.prefix(paper, path)
            for b in blocks:
                prefix_of[b.id] = prefix
            group: list[Chunk] = []
            group_text: list[str] = []
            group_tok = 0

            def close_parent(path: list[str] = path) -> None:
                nonlocal group, group_text, group_tok
                if not group:
                    return
                par_id = f"{pid}:P{len(parents)}"
                block_ids: list[str] = []
                for c in group:
                    c.parent_id = par_id
                    block_ids += [
                        x for x in [*c.provenance.block_ids, *c.elements] if x not in block_ids
                    ]
                for bid in block_ids:
                    parent_of[bid] = par_id
                text = "\n\n".join(group_text)
                parents.append(
                    ParentBlock(
                        id=par_id,
                        paper_id=pid,
                        section_path=path,
                        text=text,
                        child_ids=[c.id for c in group],
                        block_ids=block_ids,
                        tokens=estimate_tokens(text),
                    )
                )
                group, group_text, group_tok = [], [], 0

            for piece in _pieces(_units(blocks)):
                body_items = [i for i in piece.items if i.role != "element"]
                block_ids = list(dict.fromkeys(i.block.id for i in body_items))
                if not block_ids:  # 只有图表占位：并到前一个子块
                    if group:
                        group[-1].elements += [i.block.id for i in piece.items]
                        group[-1].text += "\n\n" + piece.text
                        group_text[-1] += "\n\n" + piece.text
                    continue
                c = Chunk(
                    id=f"{pid}:C{n}",
                    paper_id=pid,
                    level=Granularity.CHUNK,
                    kind="text",
                    text=piece.text,
                    context_prefix=prefix,
                    section_path=path,
                    provenance=Provenance(
                        paper_id=pid,
                        block_id=block_ids[0],
                        block_ids=block_ids,
                        bboxes=_bboxes(body_items),
                    ),
                    mentions=find_mentions(_join(body_items)),
                    elements=[i.block.id for i in piece.items if i.role == "element"],
                    tokens=estimate_tokens(piece.text),
                )
                n += 1
                core_text = (
                    piece.text[len(piece.overlap) :].strip() if piece.overlap else piece.text
                )
                if group and group_tok + c.tokens > PARENT_MAX:
                    close_parent()
                group.append(c)
                group_text.append(core_text)
                group_tok += c.tokens
                for label in c.mentions:
                    mention_index.setdefault(label, []).append(c.id)
                chunks.append(c)
            close_parent()

        records, element_chunks = build_elements(
            paper, prefix_of=prefix_of, parent_of=parent_of, mention_index=mention_index
        )
        return ChunkSet(
            paper_id=pid,
            chunker=self.name,
            chunks=chunks + element_chunks,
            parents=parents,
            elements=records,
        )

    async def chunk(self, paper: PaperIR) -> list[Chunk]:
        """与旧切分器相同的接口：只返回要向量化的块。"""
        return self.split(paper).chunks
