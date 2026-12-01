"""元素块（L3）与元素表：图、表、编号公式。

子块里图表只留一行题注占位；完整内容放元素表（ElementRecord），命中子块后作为附件取用。
元素块是给向量检索用的文本：题注 + 内容 + 引出句 + 提及句，专门回答「图表公式本身」的问题。
只依赖 schema、domain、text，不调用 LLM。
"""

from __future__ import annotations

import html
import re

from core.domain import Chunk, ElementRecord, Granularity
from core.ingest.schema import Block, PaperIR, Provenance
from core.text.sentences import split_sentences
from core.text.tokens import estimate_tokens

MAX_TABLE_ROWS = 40
MAX_MENTIONS = 3

_MENTION = re.compile(r"\b(Table|Tab\.|Figure|Fig\.|Equation|Eq\.)\s*\(?(\d+)\)?", re.I)
_KIND_OF = {"table": "Table", "tab.": "Table", "figure": "Figure", "fig.": "Figure"}
_ROW = re.compile(r"<tr\b[^>]*>(.*?)</tr\s*>", re.I | re.S)
_CELL = re.compile(r"<t([dh])\b([^>]*)>(.*?)</t[dh]\s*>", re.I | re.S)
_COLSPAN = re.compile(r"colspan\s*=\s*\"?(\d+)", re.I)
_ROWSPAN = re.compile(r"rowspan\s*=\s*\"?(\d+)", re.I)
_TAG = re.compile(r"<[^>]+>")
# 引出公式的句子结尾 / 说明公式的句子开头
_INTRO_END = re.compile(
    r"(?::|\b(?:as|by|is|are|be|define|defines|follows|following|given|computed|calculated|written|form|obtain|have|get|becomes|yields|where))\s*$",
    re.I,
)
_EXPLAIN_START = re.compile(
    r"^\s*(?:where|with|for|here|and|which|such|so|in which|wherein)\b|^\s*[a-z]"
)


def norm_label(kind: str, no: str) -> str:
    k = kind.lower()
    if k.startswith(("eq", "equation")):
        return f"Eq. {no}"
    return f"{_KIND_OF.get(k, kind.title())} {no}"


def find_mentions(text: str) -> list[str]:
    """正文里提到的元素编号，按出现顺序去重：Table 2 / Figure 1 / Eq. 4。"""
    out: list[str] = []
    for m in _MENTION.finditer(text):
        label = norm_label(m.group(1), m.group(2))
        if label not in out:
            out.append(label)
    return out


def table_markdown(table_html: str, max_rows: int = MAX_TABLE_ROWS) -> str:
    """HTML 表格转 Markdown：按网格展开合并单元格，第一行作表头，超过 max_rows 截断。

    rowspan 的内容在下面几行重复（每行自成一句，如「7B」跨两行），colspan 展开为空格子。
    """
    grid: dict[tuple[int, int], str] = {}
    n_rows = 0
    for i, r in enumerate(_ROW.findall(table_html)):
        col = 0
        for _, attrs, body in _CELL.findall(r):
            while (i, col) in grid:
                col += 1
            text = " ".join(html.unescape(_TAG.sub(" ", body)).split()).replace("|", "\\|")
            cs = _COLSPAN.search(attrs)
            rs = _ROWSPAN.search(attrs)
            for dr in range(int(rs.group(1)) if rs else 1):
                for dc in range(int(cs.group(1)) if cs else 1):
                    grid[(i + dr, col + dc)] = text if dc == 0 else ""
            col += int(cs.group(1)) if cs else 1
        n_rows = i + 1
    if not grid:
        return ""
    width = max(c for _, c in grid) + 1
    rows = [[grid.get((i, c), "") for c in range(width)] for i in range(n_rows)]
    rows = [r for r in rows if any(r)]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1 : max_rows + 1]]
    if len(rows) - 1 > max_rows:
        lines.append(f"| …（共 {len(rows) - 1} 行，此处只列前 {max_rows} 行） |")
    return "\n".join(lines)


def placeholder(b: Block) -> str:
    """子块里图表的占位行；无编号也无题注的图返回空串（不占位）。"""
    caption = " ".join((b.caption or "").split())
    if b.label and caption:
        return (
            f"〔{caption}〕"
            if caption.startswith(b.label.split()[0])
            else f"〔{b.label}: {caption}〕"
        )
    if caption:
        return f"〔{caption}〕"
    return f"〔{b.label}〕" if b.label else ""


def intro_sentence(prev: Block | None, *, colon_only: bool = False) -> str:
    """紧挨在元素前面的引出句：前一个正文块的最后一句，以冒号（或 as / define 等）结尾。"""
    if prev is None or prev.type != "text":
        return ""
    sents = split_sentences(prev.content)
    last = sents[-1] if sents else ""
    if colon_only:
        return last if last.rstrip().endswith(":") else ""
    return last if _INTRO_END.search(last) else ""


def explain_sentence(nxt: Block | None) -> str:
    """紧跟在公式后面的说明句：下一个正文块以 where / with / for 或小写开头时取第一句。"""
    if nxt is None or nxt.type != "text" or not _EXPLAIN_START.match(nxt.content):
        return ""
    sents = split_sentences(nxt.content)
    return sents[0] if sents else ""


def _mention_sentences(paper: PaperIR, label: str, skip: set[str]) -> list[str]:
    kind, _, no = label.partition(" ")
    out: list[str] = []
    for b in paper.blocks:
        if b.type != "text" or not re.search(
            rf"\b(?:{kind[:3]})\w*\.?\s*\(?{re.escape(no)}\)?(?!\d)", b.content, re.I
        ):
            continue
        for s in split_sentences(b.content):
            if label in find_mentions(s) and s not in skip and s not in out:
                out.append(s)
                if len(out) >= MAX_MENTIONS:
                    return out
    return out


def build_elements(
    paper: PaperIR,
    *,
    prefix_of: dict[str, str],
    parent_of: dict[str, str],
    mention_index: dict[str, list[str]],
) -> tuple[list[ElementRecord], list[Chunk]]:
    """为每个表、图、编号公式生成元素记录和元素块。

    prefix_of：block_id → 检索前缀 [论文 > 章节]；parent_of：block_id → 父块 id；
    mention_index：元素编号 → 提到它的子块 id。
    """
    blocks = paper.blocks
    records: list[ElementRecord] = []
    chunks: list[Chunk] = []
    for i, b in enumerate(blocks):
        if b.type not in ("table", "figure", "equation"):
            continue
        if b.type == "equation" and not b.label:
            continue  # 无编号公式只在子块里内联
        prev = blocks[i - 1] if i else None
        nxt = blocks[i + 1] if i + 1 < len(blocks) else None
        rec = ElementRecord(
            block_id=b.id,
            paper_id=paper.paper_id,
            kind=b.type,
            label=b.label,
            label_no=b.label_no,
            section_path=b.section_path,
            parent_id=parent_of.get(b.id),
            bboxes=b.bboxes,
            caption=" ".join((b.caption or "").split()),
            sub_captions=b.sub_captions,
            img_paths=b.img_paths,
            mention_chunk_ids=mention_index.get(b.label or "", []),
        )
        parts: list[str] = []
        if b.type == "table":
            rec.html = b.content
            rec.markdown = table_markdown(b.content)
            parts = [rec.caption, rec.markdown]
            intro = ""
        elif b.type == "figure":
            intro = intro_sentence(prev, colon_only=True)
            parts = [rec.caption, *b.sub_captions, intro]
        else:
            rec.latex = b.content
            intro = intro_sentence(prev)
            parts = [b.label or "", intro, f"$${b.content}$$", explain_sentence(nxt)]
        if b.label and b.type != "equation":
            parts += _mention_sentences(paper, b.label, {intro})
        records.append(rec)
        text = "\n".join(p for p in parts if p and p.strip())
        if not text.strip():
            continue  # 无题注、无引出句、无提及句的图不建元素块，只留在元素表
        rec.text = text
        chunks.append(
            Chunk(
                id=f"{paper.paper_id}:E:{b.id.split(':')[-1]}",
                paper_id=paper.paper_id,
                level=Granularity.ELEMENT,
                kind=b.type,
                label=b.label,
                text=text,
                context_prefix=prefix_of.get(b.id, ""),
                section_path=b.section_path,
                parent_id=rec.parent_id,
                provenance=Provenance(
                    paper_id=paper.paper_id, block_id=b.id, block_ids=[b.id], bboxes=b.bboxes
                ),
                tokens=estimate_tokens(text),
            )
        )
    return records, chunks
