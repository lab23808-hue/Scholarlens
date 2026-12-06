# ruff: noqa: E501  文件后半是 HTML/CSS 模板
"""切分预览与验收：v1（旧切分器）/ v2（结构化切分器）对比。不调用 LLM，只写本地。

    uv run python -m eval.corpus_tools.chunk_preview YaRN            # 生成 YaRN 的 v1、v2 切分和对比页
    uv run python -m eval.corpus_tools.corpus_cli chunk              # 20 篇批量切分（见 corpus_cli）

输出：eval/corpus/chunks/<v1|v2>/<paper_id>.json、eval/reports/chunks/<paper_id>.html。
验收检查（acceptance）是本阶段的自查项，不是正式的切分质检（C-01~C-07 等用户看完预览再定）。
"""

from __future__ import annotations

import asyncio
import html
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from core.domain import Chunk, ChunkSet, Granularity
from core.index.chunker import MultiGranularityChunker
from core.index.structured_chunker import StructuredChunker
from core.ingest.schema import PaperIR
from core.text.tokens import estimate_tokens
from eval.common.paths import EVAL_DIR

EVAL = EVAL_DIR
CORPUS = EVAL / "corpus"
OUT_JSON = CORPUS / "chunks"
OUT_HTML = EVAL / "reports" / "chunks"
_BROKEN_DECIMAL = re.compile(r"\d\. \d")
_PLACEHOLDER = re.compile(r"〔[^〕]*〕")
_LEVEL = {0: "L0 论文", 1: "L1 章节", 2: "L2 子块", 3: "L3 元素"}


def load_paper(pid: str) -> PaperIR:
    return PaperIR.model_validate_json((CORPUS / "ir" / f"{pid}.json").read_text("utf-8"))


def run(version: str, paper: PaperIR) -> ChunkSet:
    if version == "v2":
        return StructuredChunker().split(paper)
    chunks = asyncio.run(MultiGranularityChunker(llm=None).chunk(paper))
    return ChunkSet(paper_id=paper.paper_id, chunker="v1", chunks=chunks)


def save(cs: ChunkSet) -> Path:
    path = OUT_JSON / cs.chunker / f"{cs.paper_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(cs.model_dump_json(indent=1), "utf-8", newline="\n")
    return path


def _squash(s: str) -> str:
    return re.sub(r"\s+", "", s.replace("$$", ""))


def acceptance(paper: PaperIR, cs: ChunkSet) -> dict[str, Any]:
    """本阶段验收：小数切断、正文覆盖、文字保真、占位可查、元素齐全。"""
    l2 = [c for c in cs.chunks if c.level == Granularity.CHUNK]
    covered = {b for c in l2 for b in (c.provenance.block_ids or [c.provenance.block_id])}
    body = [b for b in paper.blocks if b.type == "text" or (b.type == "equation")]
    missing = [b.id for b in body if b.id not in covered and b.content.strip()]
    # v2 用父块比对（父块去掉了被迫切开时的重叠句）；v1 没有父块，用子块
    texts = [p.text for p in cs.parents] if cs.parents else [c.text for c in l2]
    joined = _squash("".join(_PLACEHOLDER.sub("", t) for t in texts))
    altered = [b.id for b in body if b.content.strip() and _squash(b.content) not in joined]
    records = {e.block_id for e in cs.elements}
    orphan = [e for c in l2 for e in c.elements if e not in records]
    labeled = [b.id for b in paper.blocks if b.type in ("table", "figure", "equation") and b.label]
    no_record = [b for b in labeled if b not in records] if cs.chunker == "v2" else []
    toks = [c.tokens or estimate_tokens(c.text) for c in l2]
    return {
        "l2": len(l2),
        "l3": sum(c.level == Granularity.ELEMENT for c in cs.chunks),
        "parents": len(cs.parents),
        "l2_lt150": sum(t < 150 for t in toks),
        "l2_gt450": sum(t > 450 for t in toks),
        # 只算切分新造成的：解析结果里本来就有的「1. 5」（MinerU 的 LaTeX 空格）不算
        "broken_decimal": max(
            0,
            sum(len(_BROKEN_DECIMAL.findall(c.text)) for c in l2)
            - sum(len(_BROKEN_DECIMAL.findall(b.content)) for b in body),
        ),
        "missing_blocks": missing,
        "altered_blocks": altered,
        "orphan_placeholders": orphan,
        "labeled_without_record": no_record,
    }


def _hist(toks: list[int]) -> str:
    h = Counter(min(t // 100 * 100, 600) for t in toks)
    return " ".join(f"{k}{'+' if k == 600 else '–' + str(k + 99)}: {h[k]}" for k in sorted(h))


def _chunk_html(c: Chunk) -> str:
    t = c.tokens or estimate_tokens(c.text)
    flags = []
    if c.level == Granularity.CHUNK and t < 150:
        flags.append("过短")
    if c.level == Granularity.CHUNK and t > 450:
        flags.append("过长")
    if _BROKEN_DECIMAL.search(c.text):
        flags.append("小数被切断")
    src = c.provenance.block_ids or [c.provenance.block_id]
    meta = [f"{t} token", f"来源 {', '.join(b.split(':')[-1] for b in src)}"]
    if c.label:
        meta.insert(0, html.escape(c.label))
    if c.mentions:
        meta.append("提到 " + "、".join(c.mentions))
    if c.elements:
        meta.append("占位 " + ", ".join(e.split(":")[-1] for e in c.elements))
    text = html.escape(c.text if len(c.text) < 5000 else c.text[:5000] + " …")
    text = re.sub(r"〔[^〕]*〕", lambda m: f'<span class="ph">{m.group(0)}</span>', text)
    return (
        f'<div class="c lv{int(c.level)}"><div class="h"><b>{_LEVEL[int(c.level)]}</b> '
        f"<code>{html.escape(c.id.split(':', 1)[1])}</code> · {' · '.join(meta)}"
        + "".join(f' <span class="f">{f}</span>' for f in flags)
        + (f'<div class="pre">{html.escape(c.context_prefix)}</div>' if c.context_prefix else "")
        + f"</div><pre>{text}</pre></div>"
    )


def render(paper: PaperIR, v1: ChunkSet, v2: ChunkSet) -> str:
    a1, a2 = acceptance(paper, v1), acceptance(paper, v2)
    rows = [
        ("L2 子块数", a1["l2"], a2["l2"]),
        ("L3 元素块数", a1["l3"], a2["l3"]),
        ("父块数", "—", a2["parents"]),
        ("L2 < 150 token", a1["l2_lt150"], a2["l2_lt150"]),
        ("L2 > 450 token", a1["l2_gt450"], a2["l2_gt450"]),
        ("小数被切断", a1["broken_decimal"], a2["broken_decimal"]),
        ("没进任何子块的正文/公式块", len(a1["missing_blocks"]), len(a2["missing_blocks"])),
        ("文字被改动的块", len(a1["altered_blocks"]), len(a2["altered_blocks"])),
        (
            "L2 长度分布",
            _hist([c.tokens or estimate_tokens(c.text) for c in v1.chunks if c.level == 2]),
            _hist([c.tokens for c in v2.chunks if c.level == 2]),
        ),
    ]
    table = "".join(f"<tr><td>{k}</td><td>{x}</td><td>{y}</td></tr>" for k, x, y in rows)
    by_parent: dict[str | None, list[Chunk]] = {}
    for c in v2.chunks:
        by_parent.setdefault(c.parent_id, []).append(c)
    body = ["<h3>L0</h3>", *(_chunk_html(c) for c in by_parent.pop(None, []))]
    for p in v2.parents:
        body.append(
            f"<details open><summary><b>{html.escape(p.id.split(':', 1)[1])}</b> · "
            f"{html.escape(' > '.join(p.section_path) or '（无章节）')} · {p.tokens} token · "
            f"{len(p.child_ids)} 个子块</summary>"
        )
        body += [_chunk_html(c) for c in by_parent.get(p.id, [])]
        body.append("</details>")
    elems = "".join(
        f"<tr><td>{html.escape(e.label or '')}</td><td>{e.kind}</td><td>{html.escape(e.block_id.split(':')[-1])}</td>"
        f"<td>{html.escape((e.parent_id or '').split(':')[-1])}</td><td>{html.escape(e.caption[:120])}</td>"
        f"<td>{len(e.mention_chunk_ids)}</td><td>{len(e.img_paths)}</td></tr>"
        for e in v2.elements
    )
    return f"""<!doctype html><meta charset="utf-8"><title>切分 v1/v2 · {html.escape(paper.title)}</title>
<style>body{{font:14px/1.6 system-ui,"Microsoft YaHei",sans-serif;margin:24px;background:#0f1115;color:#e6e6e6}}
table{{border-collapse:collapse;margin:8px 0 18px}}td,th{{border:1px solid #333;padding:4px 10px;text-align:left;vertical-align:top}}
.c{{border-left:4px solid #555;margin:8px 0 8px 14px;padding:6px 10px;background:#171a21}}
.lv0{{border-color:#a78bfa}}.lv2{{border-color:#34d399}}.lv3{{border-color:#fbbf24}}
.h{{font-size:12.5px;color:#aab}}.pre{{color:#7c8698;font-size:12px}}
pre{{white-space:pre-wrap;margin:6px 0 0;font:13px/1.55 Consolas,monospace}}
.ph{{color:#fbbf24}}.f{{background:#5b1d1d;color:#fca5a5;border-radius:4px;padding:0 6px;margin-left:4px}}
details{{margin:12px 0;border:1px solid #2a2f3a;border-radius:6px;padding:4px 8px}}summary{{cursor:pointer;color:#93c5fd}}</style>
<h2>切分 v1 / v2 对比：{html.escape(paper.title)}</h2>
<table><tr><th>项目</th><th>v1 旧切分器</th><th>v2 结构化切分器</th></tr>{table}</table>
<h3>v2 切分结果（按父块分组；绿色 = 子块，黄色 = 元素块，黄字 = 图表占位）</h3>{"".join(body)}
<h3>v2 元素表（{len(v2.elements)} 条）</h3>
<table><tr><th>编号</th><th>类型</th><th>块</th><th>父块</th><th>题注</th><th>被提及</th><th>图片</th></tr>{elems}</table>"""


def preview(pid: str) -> Path:
    paper = load_paper(pid)
    v1, v2 = run("v1", paper), run("v2", paper)
    save(v1)
    save(v2)
    OUT_HTML.mkdir(parents=True, exist_ok=True)
    page = OUT_HTML / f"{pid}.html"
    page.write_text(render(paper, v1, v2), "utf-8", newline="\n")
    return page


def main(short: str) -> int:
    manifest = json.loads((CORPUS / "manifest.json").read_text("utf-8"))
    m = next((x for x in manifest if x["short"].lower() == short.lower()), None)
    if m is None:
        print(f"找不到论文：{short}")
        return 1
    print(preview(m["paper_id"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "YaRN"))
