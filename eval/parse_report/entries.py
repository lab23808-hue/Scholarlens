"""把 MinerU 的 content_list 逐项对应到 PaperIR，得到报告里每一项要显示的内容。

只决定「每个解析元素在报告里归为哪一类、对应哪个 IR 块、附带什么说明」，不涉及 HTML。
"""

from __future__ import annotations

from typing import Any

from core.ingest.schema import Block, PaperIR

BoxKey = tuple[int, tuple[float, float, float, float]]


def _key(page_idx: int, bbox: list[float] | None) -> BoxKey | None:
    if not bbox or len(bbox) != 4:
        return None
    x0, y0, x1, y1 = (float(v) for v in bbox)
    return (page_idx, (x0, y0, x1, y1))


def index_blocks(paper: PaperIR) -> dict[BoxKey, list[Block]]:
    """按坐标框索引 IR 块。合并后的多子图有多个框，每个框都索引到同一个块。"""
    out: dict[BoxKey, list[Block]] = {}
    for b in paper.blocks:
        for bb in b.bboxes:
            out.setdefault((bb.page - 1, (bb.x0, bb.y0, bb.x1, bb.y1)), []).append(b)
    return out


def build_entries(paper: PaperIR, content_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """按 MinerU 的阅读顺序，把每个元素标注成报告里的一项。

    每项字段：page、bbox、kind（见 templates.KIND_STYLE）、content、blocks（对应的 IR 块）、
    main（图/表/公式对应的元素块）、leftover（从题注里还回正文的段落）、note（说明）、raw（原始元素）。
    """
    by_box = index_blocks(paper)
    entries: list[dict[str, Any]] = []
    seen_title = False
    for it in content_list:
        t = it.get("type", "")
        page = it.get("page_idx", 0)
        key = _key(page, it.get("bbox"))
        blocks = by_box.get(key, []) if key else []
        text = it.get("text", "") or ""
        ent: dict[str, Any] = {"page": page, "bbox": it.get("bbox"), "blocks": blocks, "raw": it}

        if t == "text" and it.get("text_level"):
            ent["kind"] = "title" if it.get("text_level") == 1 and not seen_title else "heading"
            seen_title = seen_title or ent["kind"] == "title"
            ent["content"] = text
        elif t == "text" and not text.strip():
            ent["kind"], ent["content"] = "empty", ""
            ent["note"] = "跨页续段：这段文字已被并入上一页的段落，此处留空属正常"
        elif t == "text" and any(b.type == "figure" for b in blocks):
            # MinerU 把题注识别成了正文，解析时已把它当作图的题注并入
            fig = next(b for b in blocks if b.type == "figure")
            ent.update(kind="figure", main=fig, content="", caption_only=True)
            ent["note"] = f"MinerU 把这段识别成了正文，已作为 {fig.label} 的题注"
        elif t == "text":
            if blocks:
                ent["kind"] = "text"
            elif text.strip()[:40] and text.strip()[:40] in paper.abstract:
                ent["kind"], ent["note"] = "meta", "归入摘要"
            elif any(text.strip()[:30] in a for a in paper.authors):
                ent["kind"], ent["note"] = "meta", "归入作者/单位"
            else:
                ent["kind"], ent["note"] = "dropped", "未入库"
            ent["content"] = text
        elif t in ("table", "chart", "image", "equation"):
            main = next((b for b in blocks if b.type != "text"), None)
            ent["kind"] = {"chart": "figure", "image": "figure"}.get(t, t)
            ent["main"] = main
            ent["leftover"] = [b for b in blocks if b.type == "text"]
            ent["content"] = it.get("table_body") if t == "table" else (it.get("content") or text)
            if main is not None and t == "table":
                ent["content"] = main.content
            if main is not None and len(main.bboxes) > 1 and ent["kind"] == "figure":
                k = next(
                    (
                        i
                        for i, bb in enumerate(main.bboxes)
                        if (bb.page - 1, (bb.x0, bb.y0, bb.x1, bb.y1)) == key
                    ),
                    0,
                )
                ent["panel"] = (k + 1, len(main.bboxes))
        elif t == "code":
            ent["kind"], ent["content"] = "code", it.get("code_body", "")
        elif t == "ref_text":
            ent["kind"], ent["content"] = "ref", text
        elif t == "page_footnote" and blocks:
            ent["kind"], ent["content"], ent["note"] = "text", text, "页脚注，已保留为正文"
        else:
            ent["kind"], ent["content"], ent["note"] = "dropped", text, t
        entries.append(ent)
    return entries
