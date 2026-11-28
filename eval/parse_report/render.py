"""把一篇论文渲染成解析报告 HTML，以及多篇论文的汇总页。

页面截图和图表图片写到输出目录下的 <paper_id>/ 子目录，HTML 用相对路径引用。
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

from core.ingest.judge import DIMENSIONS as JUDGE_DIMS
from core.ingest.judge import summarize as summarize_judge
from core.ingest.quality import QualityReport, check_paper, pdf_page_texts
from eval.parse_report import templates as T
from eval.parse_report.entries import build_entries
from eval.parse_report.sources import PaperSource

RENDER_SCALE = 1.5
LEVEL_CN = {"ok": "通过", "warn": "警告", "fail": "不合格"}

_ALLOWED_TABLE_TAGS = {"table", "thead", "tbody", "tr", "td", "th"}
_TAG = re.compile(r"<(/?)([a-zA-Z0-9]+)([^>]*)>")
_SPAN_ATTR = re.compile(r"\b(rowspan|colspan)\s*=\s*\"?(\d+)\"?", re.I)


def e(s: Any) -> str:
    return html.escape(str(s if s is not None else ""))


def safe_table_html(raw: str) -> str:
    """MinerU 的表格 HTML 只保留表格标签和 rowspan/colspan，其余标签与属性全部去掉。"""

    def repl(m: re.Match[str]) -> str:
        closing, tag, attrs = m.group(1), m.group(2).lower(), m.group(3)
        if tag not in _ALLOWED_TABLE_TAGS:
            return ""
        kept = (
            " ".join(f'{a.lower()}="{v}"' for a, v in _SPAN_ATTR.findall(attrs))
            if not closing
            else ""
        )
        return f"<{closing}{tag}{(' ' + kept) if kept else ''}>"

    parts = re.split(r"(<[^>]+>)", raw or "")
    return "".join(
        _TAG.sub(repl, p) if p.startswith("<") else html.escape(html.unescape(p)) for p in parts
    )


def render_pages(pdf: bytes, out_dir: Path) -> list[tuple[int, int]]:
    """把每页渲染成 JPEG，返回每页像素尺寸。已存在则跳过。"""
    import pypdfium2 as pdfium

    out_dir.mkdir(parents=True, exist_ok=True)
    doc = pdfium.PdfDocument(pdf)
    sizes = []
    for i in range(len(doc)):
        path = out_dir / f"p{i + 1}.jpg"
        page = doc[i]
        w, h = page.get_size()
        sizes.append((int(w * RENDER_SCALE), int(h * RENDER_SCALE)))
        if not path.exists():
            page.render(scale=RENDER_SCALE).to_pil().convert("RGB").save(path, quality=72)
    return sizes


def _entry_html(n: int, ent: dict[str, Any], src: PaperSource, img_dir: Path) -> str:
    kind = ent["kind"]
    label, color = T.KIND_STYLE[kind]
    head = [f'<span class="k" style="--c:{color}">{label}</span>', f'<span class="n">#{n}</span>']
    body: list[str] = []
    blocks = ent.get("blocks", [])
    main = ent.get("main")
    ref_block = main or (blocks[0] if blocks else None)
    if ref_block is not None:
        head.append(f'<span class="bid">{e(ref_block.id.split(":")[-1])}</span>')
        if ref_block.section_path:
            head.append(f'<span class="sec">{e(" › ".join(ref_block.section_path))}</span>')
    if ent.get("panel"):
        k, total = ent["panel"]
        head.append(f'<span class="note">子图 {k}/{total}，已合并</span>')
    if ent.get("note"):
        head.append(f'<span class="note">{e(ent["note"])}</span>')

    if kind in ("table", "figure", "equation") and main is not None:
        if main.label:
            head.append(f'<span class="lbl">{e(main.label)}</span>')
        cap = main.caption
        body.append(
            f'<div class="cap{"" if cap else " miss"}">{e(cap) if cap else "（无题注）"}</div>'
        )
        if main.sub_captions and (not ent.get("panel") or ent["panel"][0] == ent["panel"][1]):
            body.append(f'<div class="subcap">子图：{e(" ｜ ".join(main.sub_captions))}</div>')

    if ent.get("caption_only"):
        pass
    elif kind == "table":
        body.append(f'<div class="tbl">{safe_table_html(ent["content"])}</div>')
    elif kind == "figure":
        ip = ent["raw"].get("img_path")
        if ip and ip in src.raw_zip.namelist():
            dest = img_dir / Path(ip).name
            if not dest.exists():
                dest.write_bytes(src.raw_zip.read(ip))
            body.append(
                f'<img class="fig" loading="lazy" src="{e(src.paper_id)}/img/{e(dest.name)}">'
            )
        if ent["content"]:
            body.append(f'<div class="txt small">描述：{e(ent["content"])}</div>')
    elif kind in ("equation", "code"):
        shown = main.content if (kind == "equation" and main is not None) else ent["content"]
        body.append(f'<pre class="tex">{e(shown)}</pre>')
    else:
        shown = (
            blocks[0].content if (kind == "text" and blocks) else ent["content"]
        )  # 正文显示清洗后的文本
        body.append(f'<div class="txt">{e(shown)}</div>')
    for lb in ent.get("leftover", []):
        body.append(
            f'<div class="warnbox">原本混在题注里的正文，已放回正文流'
            f"（{e(lb.id.split(':')[-1])}）：{e(lb.content[:300])}</div>"
        )
    return (
        f'<div class="ent" data-n="{n}" style="--c:{color}">'
        f'<div class="h">{"".join(head)}</div>{"".join(body)}</div>'
    )


def _llm_page_html(j: dict[str, Any] | None) -> tuple[str, str]:
    """页头的 LLM 判断标记，以及不通过项的说明。"""
    if not j or j["overall"] == "na":
        return "", ""
    if j["overall"] == "pass":
        return '<span class="llm ok">LLM 图表：通过</span>', ""
    if j["overall"] != "fail":
        return f'<span class="llm na">LLM：{e(j.get("note") or j["overall"])[:40]}</span>', ""
    names = {k: n for k, (n, _) in JUDGE_DIMS.items()}
    fails = [(k, v) for k, v in j["checks"].items() if v.get("label") == "fail"]
    badge = f'<span class="llm bad">LLM 图表：{len(fails)} 项有问题</span>'
    detail = "".join(
        f"<li><b>{e(names.get(k, k))}</b>：{e(v.get('reason'))}</li>" for k, v in fails
    )
    return badge, f'<ul class="llmd">{detail}</ul>'


def build_report(
    src: PaperSource, out_dir: Path, judge: list[dict[str, Any]] | None = None
) -> QualityReport:
    """生成一篇论文的报告，写到 out_dir/<paper_id>.html，返回规则检查结果。

    judge 是 judge.judge_paper 的逐页结果；给了就在每页页头显示 LLM 判断。
    """
    judged = {j["page"]: j for j in judge or []}
    pid = src.paper_id
    img_dir = out_dir / pid / "img"
    img_dir.mkdir(parents=True, exist_ok=True)
    sizes = render_pages(src.pdf, out_dir / pid)
    report = check_paper(src.paper, src.content_list, pdf_page_texts(src.pdf))
    entries = build_entries(src.paper, src.content_list)

    by_page: dict[int, list[tuple[int, dict[str, Any]]]] = {}
    for n, ent in enumerate(entries, 1):
        by_page.setdefault(ent["page"], []).append((n, ent))

    pages_html = []
    for p in range(len(sizes)):
        items = by_page.get(p, [])
        boxes = []
        for n, ent in items:
            bb = ent.get("bbox")
            if not bb or len(bb) != 4:
                continue
            x0, y0, x1, y1 = (v / 10 for v in bb)  # 0–1000 → 百分比
            color = T.KIND_STYLE[ent["kind"]][1]
            style = (
                " dash" if ent["kind"] == "dropped" else " empty" if ent["kind"] == "empty" else ""
            )
            boxes.append(
                f'<div class="box{style}" data-n="{n}" style="--c:{color};left:{x0}%;top:{y0}%;'
                f'width:{x1 - x0}%;height:{y1 - y0}%"><span>{n}</span></div>'
            )
        cov = report.page_coverage[p] if p < len(report.page_coverage) else None
        cov_html = (
            f'<span class="cov{" low" if cov < 0.85 else ""}">文字覆盖率 {cov:.0%}</span>'
            if cov is not None
            else '<span class="cov">无文字层</span>'
        )
        llm_badge, llm_detail = _llm_page_html(judged.get(p + 1))
        w, h = sizes[p]
        listing = (
            "".join(_entry_html(n, ent, src, img_dir) for n, ent in items)
            or "<p class=empty>（这一页没有解析出任何元素）</p>"
        )
        pages_html.append(
            f'<section class="page" id="page-{p + 1}">'
            f'<div class="ph"><b>第 {p + 1} 页</b>{cov_html}'
            f'<span class="cnt">{len(items)} 个元素</span>{llm_badge}'
            f'<label class="flag"><input type="checkbox" data-page="{p + 1}"> 此页有问题</label>'
            f'<input class="pnote" data-page="{p + 1}" placeholder="问题说明（可选）"></div>'
            f"{llm_detail}"
            f'<div class="row"><div class="sheet"><div class="pg" style="aspect-ratio:{w}/{h}">'
            f'<img loading="lazy" src="{e(pid)}/p{p + 1}.jpg">{"".join(boxes)}</div></div>'
            f'<div class="list">{listing}</div></div></section>'
        )

    paper = src.paper
    doc = T.PAGE.format(
        pid=e(pid),
        short=e(src.short),
        origin=e(src.origin),
        title=e(paper.title),
        level=report.level,
        level_cn=LEVEL_CN[report.level],
        checks=_checks_html(report) + _llm_summary_html(judge),
        legend="".join(
            f'<span class="k" style="--c:{c}">{e(n)}</span>' for n, c in T.KIND_STYLE.values()
        ),
        meta=_meta_html(src),
        pages="".join(pages_html),
        n_pages=len(sizes),
        refs="".join(f"<li>{e(r.raw)}</li>" for r in paper.references),
        n_refs=len(paper.references),
        form=_form_html(),
        css=T.CSS,
        js=T.JS.replace("__PID__", pid).replace("__SHORT__", src.short.replace('"', "")),
    )
    (out_dir / f"{pid}.html").write_text(doc, "utf-8")
    return report


def _checks_html(r: QualityReport) -> str:
    rows = "".join(
        f'<tr class="{c.level}"><td>{e(c.code)}</td><td>{e(c.name)}</td>'
        f'<td><span class="lv {c.level}">{LEVEL_CN[c.level]}</span></td>'
        f"<td>{e(c.value)}</td><td>{e(c.detail)}</td></tr>"
        for c in r.checks
    )
    head = "<tr><th>编号</th><th>检查项</th><th>结果</th><th>数值</th><th>说明</th></tr>"
    return f"<table class='checks'>{head}{rows}</table>"


def _llm_summary_html(judge: list[dict[str, Any]] | None) -> str:
    if not judge:
        return '<p class="t">LLM 图表判断：未运行（生成报告时加 --judge）</p>'
    s = summarize_judge(judge)
    names = {k: n for k, (n, _) in JUDGE_DIMS.items()}
    dims = "，".join(f"{names[k]} {len(v)} 页" for k, v in s["by_dimension"].items() if v)
    bad = s["pages_failed"]
    text = f"判断了 {s['pages_judged']} 页有图表的页，{len(bad)} 页有问题" + (
        f"（{dims}）：第 {bad} 页" if bad else ""
    )
    if s["pages_error"]:
        text += f"；调用失败 {len(s['pages_error'])} 页"
    return f'<p class="llmsum">LLM 图表判断：{e(text)}</p>'


def _meta_html(src: PaperSource) -> str:
    p = src.paper
    return (
        f"<dl><dt>作者/单位</dt><dd>{e(' | '.join(p.authors)) or '（未识别）'}</dd>"
        f"<dt>年份</dt><dd>{e(p.year) or '（未识别）'}</dd>"
        f"<dt>摘要</dt><dd>{e(p.abstract) or '（未识别）'}</dd></dl>"
    )


def _form_html() -> str:
    return "".join(
        f'<tr><td><b>{e(name)}</b><div class="hint">{e(desc)}</div></td><td class="opts">'
        + "".join(
            f'<label><input type="radio" name="{key}" value="{v}"> {lbl}</label>'
            for v, lbl in (("pass", "合格"), ("fail", "不合格"), ("na", "不适用"))
        )
        + f'</td><td><input class="note" data-key="{key}" placeholder="备注"></td></tr>'
        for key, name, desc in T.CHECKLIST
    )


IndexRow = tuple[PaperSource, QualityReport, int, dict[str, Any] | None]


def write_index(rows: list[IndexRow], out_dir: Path) -> Path:
    """汇总页 index.html + 机器可读的 summary.json。每行最后一项是 LLM 判断汇总（可为 None）。"""
    html_rows = []
    for src, rep, pages, llm in rows:
        llm_cell = f"{len(llm['pages_failed'])}/{llm['pages_judged']} 页" if llm else "未运行"
        c = {x.code: x for x in rep.checks}
        issues = "；".join(f"{x.code} {x.name}" for x in rep.checks if x.level != "ok")
        html_rows.append(
            f'<tr><td><a href="{e(rep.paper_id)}.html">{e(src.short)}</a></td>'
            f'<td class="t">{e(src.paper.title[:80])}</td><td>{e(src.role)}</td><td>{pages}</td>'
            f'<td><span class="lv {rep.level}">{LEVEL_CN[rep.level]}</span></td>'
            f"<td>{e(c['P-02'].value)}</td><td>{len(src.paper.blocks)}</td><td>{len(src.paper.references)}</td>"
            f'<td class="t">{e(issues)}</td><td>{e(llm_cell)}</td>'
            f'<td class="done" data-pid="{e(rep.paper_id)}"></td></tr>'
        )
    index = out_dir / "index.html"
    index.write_text(T.INDEX.format(rows="".join(html_rows), n=len(rows), css=T.CSS), "utf-8")
    (out_dir / "summary.json").write_text(
        json.dumps(
            [
                {"short": s.short, "origin": s.origin, **r.to_dict(), "llm": llm}
                for s, r, _, llm in rows
            ],
            ensure_ascii=False,
            indent=1,
        ),
        "utf-8",
    )
    return index
