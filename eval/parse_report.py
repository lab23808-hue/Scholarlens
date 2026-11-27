"""解析可视化报告（RAG MVP 方案 A1.3）。

    python -m eval.parse_report               # 生成全部论文的报告 + 索引页
    python -m eval.parse_report --paper YaRN  # 只生成一篇（按 papers.yaml 里的 short 名）

输出到 eval/reports/parse/：
    index.html                 20 篇论文的质检汇总
    <paper_id>.html            单篇报告：每页原图叠加解析框，右侧列出解析内容，底部是人工判定表单
    <paper_id>/p<N>.jpg        页面截图
    <paper_id>/img/...         MinerU 截出的图表图片
人工判定在浏览器里填写，自动保存在浏览器本地，点「导出 JSON」后存到 eval/labels/parse/。
"""

from __future__ import annotations

import argparse
import html
import io
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Any

from core.ingest.quality import QualityReport, check_paper, pdf_page_texts
from core.ingest.schema import Block, PaperIR

ROOT = Path(__file__).parent
CORPUS = ROOT / "corpus"
OUT = ROOT / "reports" / "parse"
PROJECT = ROOT.parent
RENDER_SCALE = 1.5

KIND_STYLE = {
    # kind: (中文名, 颜色)
    "title": ("论文标题", "#f5c66b"),
    "heading": ("章节标题", "#f5c66b"),
    "meta": ("作者/摘要", "#c084fc"),
    "text": ("正文", "#4f8cff"),
    "table": ("表格", "#fb923c"),
    "figure": ("图", "#34d399"),
    "equation": ("公式", "#a78bfa"),
    "code": ("代码", "#22d3ee"),
    "ref": ("参考文献", "#94a3b8"),
    "dropped": ("已丢弃", "#f87171"),
    "empty": ("跨页续段", "#64748b"),
}

CHECKLIST = [
    ("completeness", "正文完整", "原文中的正文段落都被解析出来，没有整段漏掉"),
    ("order", "阅读顺序", "块的顺序与原文一致，双栏论文没有左右栏串行"),
    ("headings", "章节标题", "章节标题被识别为标题，层级正确，没有把正文当标题"),
    ("captions", "题注配对", "每个表、图的题注正确，没有配错，没有把正文当题注"),
    ("noise", "噪声去除", "页眉、页脚、页码、水印没有混进正文"),
    ("formulas", "公式", "公式完整，没有被拆成多段或混进正文"),
    ("tables", "表格结构", "表格行列没有错乱，数值和表头对得上"),
    ("references", "参考文献", "参考文献条目完整，没有多条粘在一起或被拆开"),
]

_ALLOWED_TABLE_TAGS = {"table", "thead", "tbody", "tr", "td", "th"}
_TAG = re.compile(r"<(/?)([a-zA-Z0-9]+)([^>]*)>")
_SPAN_ATTR = re.compile(r"\b(rowspan|colspan)\s*=\s*\"?(\d+)\"?", re.I)


def safe_table_html(raw: str) -> str:
    """MinerU 的表格 HTML 只保留表格标签和 rowspan/colspan，其余标签与属性全部去掉。"""

    def repl(m: re.Match[str]) -> str:
        closing, tag, attrs = m.group(1), m.group(2).lower(), m.group(3)
        if tag not in _ALLOWED_TABLE_TAGS:
            return ""
        kept = " ".join(f'{a.lower()}="{v}"' for a, v in _SPAN_ATTR.findall(attrs)) if not closing else ""
        return f"<{closing}{tag}{(' ' + kept) if kept else ''}>"

    parts = re.split(r"(<[^>]+>)", raw)
    return "".join(_TAG.sub(repl, p) if p.startswith("<") else html.escape(html.unescape(p)) for p in parts)


def e(s: Any) -> str:
    return html.escape(str(s if s is not None else ""))


def load_paper(entry: dict[str, Any]) -> tuple[PaperIR, list[dict[str, Any]], zipfile.ZipFile, bytes]:
    pid = entry["paper_id"]
    z = zipfile.ZipFile(io.BytesIO((CORPUS / "raw" / f"{pid}.zip").read_bytes()))
    name = next(n for n in z.namelist() if n.endswith("_content_list.json"))
    content_list = json.loads(z.read(name))
    paper = PaperIR.model_validate_json((CORPUS / "ir" / f"{pid}.json").read_text("utf-8"))
    pdf = (PROJECT / entry["pdf"]).read_bytes()
    return paper, content_list, z, pdf


def render_pages(pdf: bytes, out_dir: Path) -> list[tuple[int, int]]:
    """把每页渲染成 JPEG，返回每页像素尺寸。已存在则跳过渲染。"""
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


def _bkey(page: int, bbox: list[float] | None) -> tuple[int, tuple[float, ...]] | None:
    return (page, tuple(float(x) for x in bbox)) if bbox and len(bbox) == 4 else None


def build_entries(paper: PaperIR, content_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """按 MinerU 的阅读顺序，把每个元素标注成报告里的一项（类型、对应的 IR 块、内容）。"""
    by_box: dict[tuple[int, tuple[float, ...]], list[Block]] = {}
    for b in paper.blocks:
        for bb in b.bboxes[:1]:
            k = (bb.page - 1, (bb.x0, bb.y0, bb.x1, bb.y1))
            by_box.setdefault(k, []).append(b)

    entries: list[dict[str, Any]] = []
    seen_title = False
    for it in content_list:
        t = it.get("type", "")
        page = it.get("page_idx", 0)
        key = _bkey(page, it.get("bbox"))
        blocks = by_box.get(key, []) if key else []
        text = it.get("text", "") or ""
        ent: dict[str, Any] = {"page": page, "bbox": it.get("bbox"), "blocks": blocks, "raw": it}
        if t == "text" and it.get("text_level"):
            if it.get("text_level") == 1 and not seen_title:
                ent["kind"], seen_title = "title", True
            else:
                ent["kind"] = "heading"
            ent["content"] = text
        elif t == "text" and not text.strip():
            ent["kind"], ent["content"] = "empty", ""
            ent["note"] = "跨页续段：这段文字已被并入上一页的段落，此处留空属正常"
        elif t == "text":
            if blocks:
                ent["kind"] = "text"
            else:
                ent["kind"] = "meta"  # 被归入作者或摘要
                ent["note"] = "归入摘要" if text.strip() and text.strip()[:40] in paper.abstract else "归入作者/单位"
            ent["content"] = text
        elif t in ("table", "chart", "image", "equation", "code"):
            main = next((b for b in blocks if b.type != "text"), None)
            ent["kind"] = {"chart": "figure", "image": "figure", "code": "text"}.get(t, t) if t != "code" else "code"
            ent["main"] = main
            ent["leftover"] = [b for b in blocks if b.type == "text"] if t != "code" else []
            ent["content"] = (main.content if main else "") or it.get("content", "") or it.get("code_body", "")
        elif t == "ref_text":
            ent["kind"], ent["content"] = "ref", text
        else:
            ent["kind"], ent["content"] = "dropped", text
            ent["note"] = t
        entries.append(ent)
    return entries


def _entry_html(n: int, ent: dict[str, Any], pid: str, z: zipfile.ZipFile, img_dir: Path) -> str:
    kind = ent["kind"]
    label, color = KIND_STYLE[kind]
    head = [f'<span class="k" style="--c:{color}">{label}</span>', f'<span class="n">#{n}</span>']
    body: list[str] = []
    blocks: list[Block] = ent.get("blocks", [])
    main: Block | None = ent.get("main")
    ref_block = main or (blocks[0] if blocks else None)
    if ref_block is not None:
        head.append(f'<span class="bid">{e(ref_block.id.split(":")[-1])}</span>')
        if ref_block.section_path:
            head.append(f'<span class="sec">{e(" › ".join(ref_block.section_path))}</span>')
    if ent.get("note"):
        head.append(f'<span class="note">{e(ent["note"])}</span>')

    if kind in ("table", "figure", "equation") and main is not None:
        if main.label:
            head.append(f'<span class="lbl">{e(main.label)}</span>')
        cap = main.caption
        body.append(
            f'<div class="cap{"" if cap else " miss"}">{e(cap) if cap else "（无题注）"}</div>'
        )
    if kind == "table":
        body.append(f'<div class="tbl">{safe_table_html(ent["content"])}</div>')
    elif kind == "figure":
        ip = ent["raw"].get("img_path")
        if ip and ip in z.namelist():
            dest = img_dir / Path(ip).name
            if not dest.exists():
                dest.write_bytes(z.read(ip))
            body.append(f'<img class="fig" loading="lazy" src="{e(pid)}/img/{e(dest.name)}">')
        if ent["content"]:
            body.append(f'<div class="txt small">描述：{e(ent["content"])}</div>')
    elif kind == "equation":
        body.append(f'<pre class="tex">{e(ent["content"])}</pre>')
    elif kind == "code":
        body.append(f'<pre class="tex">{e(ent["content"])}</pre>')
    else:
        body.append(f'<div class="txt">{e(ent["content"])}</div>')
    for lb in ent.get("leftover", []):
        body.append(
            f'<div class="warnbox">原本混在题注里的正文，已放回正文流（{e(lb.id.split(":")[-1])}）：{e(lb.content[:300])}</div>'
        )
    return (
        f'<div class="ent" data-n="{n}" style="--c:{color}"><div class="h">{"".join(head)}</div>{"".join(body)}</div>'
    )


def build_report(entry: dict[str, Any]) -> dict[str, Any]:
    paper, content_list, z, pdf = load_paper(entry)
    pid = paper.paper_id
    page_dir = OUT / pid
    img_dir = page_dir / "img"
    img_dir.mkdir(parents=True, exist_ok=True)
    sizes = render_pages(pdf, page_dir)
    report = check_paper(paper, content_list, pdf_page_texts(pdf), source_hint=f"{entry['arxiv_id']}.pdf")
    entries = build_entries(paper, content_list)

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
            color = KIND_STYLE[ent["kind"]][1]
            dash = " dash" if ent["kind"] == "dropped" else " empty" if ent["kind"] == "empty" else ""
            boxes.append(
                f'<div class="box{dash}" data-n="{n}" style="--c:{color};left:{x0}%;top:{y0}%;'
                f'width:{x1 - x0}%;height:{y1 - y0}%"><span>{n}</span></div>'
            )
        cov = report.page_coverage[p] if p < len(report.page_coverage) else None
        cov_html = (
            f'<span class="cov{" low" if cov is not None and cov < 0.85 else ""}">文字覆盖率 {cov:.0%}</span>'
            if cov is not None
            else '<span class="cov">无文字层</span>'
        )
        w, h = sizes[p]
        pages_html.append(
            f'<section class="page" id="page-{p + 1}"><div class="ph"><b>第 {p + 1} 页</b>{cov_html}'
            f'<span class="cnt">{len(items)} 个元素</span>'
            f'<label class="flag"><input type="checkbox" data-page="{p + 1}"> 此页有问题</label>'
            f'<input class="pnote" data-page="{p + 1}" placeholder="问题说明（可选）"></div>'
            f'<div class="row"><div class="sheet"><div class="pg" style="aspect-ratio:{w}/{h}">'
            f'<img loading="lazy" src="{e(pid)}/p{p + 1}.jpg">{"".join(boxes)}</div></div>'
            f'<div class="list">{"".join(_entry_html(n, ent, pid, z, img_dir) for n, ent in items) or "<p class=empty>（这一页没有解析出任何元素）</p>"}</div>'
            f"</div></section>"
        )

    refs_html = "".join(f"<li>{e(r.raw)}</li>" for r in paper.references)
    html_doc = _PAGE.format(
        pid=e(pid),
        short=e(entry["short"]),
        arxiv=e(entry["arxiv_id"]),
        title=e(paper.title),
        level=report.level,
        level_cn={"ok": "通过", "warn": "警告", "fail": "不合格"}[report.level],
        checks=_checks_html(report),
        legend="".join(
            f'<span class="k" style="--c:{c}">{e(n)}</span>' for n, c in KIND_STYLE.values()
        ),
        meta=_meta_html(paper),
        pages="".join(pages_html),
        n_pages=len(sizes),
        refs=refs_html,
        n_refs=len(paper.references),
        form=_form_html(),
        css=_CSS,
        js=_JS.replace("__PID__", pid).replace("__SHORT__", entry["short"]),
    )
    (OUT / f"{pid}.html").write_text(html_doc, "utf-8")
    return {"entry": entry, "report": report, "pages": len(sizes), "paper": paper}


def _checks_html(r: QualityReport) -> str:
    rows = "".join(
        f'<tr class="{c.level}"><td>{e(c.code)}</td><td>{e(c.name)}</td>'
        f'<td><span class="lv {c.level}">{ {"ok": "通过", "warn": "警告", "fail": "不合格"}[c.level]}</span></td>'
        f"<td>{e(c.value)}</td><td>{e(c.detail)}</td></tr>"
        for c in r.checks
    )
    return f"<table class='checks'><tr><th>编号</th><th>检查项</th><th>结果</th><th>数值</th><th>说明</th></tr>{rows}</table>"


def _meta_html(p: PaperIR) -> str:
    return (
        f"<dl><dt>作者/单位</dt><dd>{e(' | '.join(p.authors)) or '（未识别）'}</dd>"
        f"<dt>年份</dt><dd>{e(p.year) or '（未识别）'}</dd>"
        f"<dt>摘要</dt><dd>{e(p.abstract) or '（未识别）'}</dd></dl>"
    )


def _form_html() -> str:
    rows = "".join(
        f'<tr><td><b>{e(name)}</b><div class="hint">{e(desc)}</div></td>'
        f'<td class="opts">'
        + "".join(
            f'<label><input type="radio" name="{key}" value="{v}"> {lbl}</label>'
            for v, lbl in (("pass", "合格"), ("fail", "不合格"), ("na", "不适用"))
        )
        + f'</td><td><input class="note" data-key="{key}" placeholder="备注"></td></tr>'
        for key, name, desc in CHECKLIST
    )
    return rows


def write_index(results: list[dict[str, Any]]) -> None:
    rows = []
    for r in results:
        ent, rep = r["entry"], r["report"]
        c = {x.code: x for x in rep.checks}
        issues = "；".join(f"{x.code} {x.name}" for x in rep.checks if x.level != "ok")
        rows.append(
            f'<tr><td><a href="{e(rep.paper_id)}.html">{e(ent["short"])}</a></td>'
            f'<td class="t">{e(r["paper"].title[:80])}</td><td>{e(ent["role"])}</td><td>{r["pages"]}</td>'
            f'<td><span class="lv {rep.level}">{ {"ok": "通过", "warn": "警告", "fail": "不合格"}[rep.level]}</span></td>'
            f'<td>{e(c["P-02"].value)}</td><td>{len(r["paper"].blocks)}</td><td>{len(r["paper"].references)}</td>'
            f'<td class="t">{e(issues)}</td><td class="done" data-pid="{e(rep.paper_id)}"></td></tr>'
        )
    doc = _INDEX.format(rows="".join(rows), n=len(results), css=_CSS)
    (OUT / "index.html").write_text(doc, "utf-8")
    (OUT / "summary.json").write_text(
        json.dumps([{"short": r["entry"]["short"], **r["report"].to_dict()} for r in results], ensure_ascii=False, indent=1),
        "utf-8",
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", help="只生成这一篇（papers.yaml 里的 short 名）")
    args = ap.parse_args()
    manifest = json.loads((CORPUS / "manifest.json").read_text("utf-8"))
    todo = [m for m in manifest if not args.paper or m["short"].lower() == args.paper.lower()]
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for m in todo:
        r = build_report(m)
        print(f"{m['short']:<17} {r['report'].level:<4} {r['pages']:>3} 页  -> {OUT / (r['report'].paper_id + '.html')}")
        results.append(r)
    if not args.paper:
        write_index(results)
        print(f"索引页：{OUT / 'index.html'}")
    return 0


_CSS = r"""
:root{--bg:#0b0d12;--s:#12161f;--s2:#171c27;--line:rgba(255,255,255,.08);--t:#e7e9ef;--m:#98a1b3;--d:#6b7385}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--t);font:14px/1.6 "Inter","PingFang SC","Microsoft YaHei",system-ui,sans-serif}
a{color:#67e8f9}header{padding:24px 32px;border-bottom:1px solid var(--line);position:sticky;top:0;background:rgba(11,13,18,.95);z-index:20;backdrop-filter:blur(8px)}
h1{margin:0 0 4px;font-size:20px}.sub{color:var(--m);font-size:13px}.wrap{padding:20px 32px 80px}
.lv{font-size:12px;padding:1px 8px;border-radius:6px;font-weight:600}.lv.ok{background:#064e3b;color:#6ee7b7}.lv.warn{background:#4a3a0b;color:#fcd34d}.lv.fail{background:#4c1414;color:#fca5a5}
table{border-collapse:collapse;width:100%}th,td{border-bottom:1px solid var(--line);padding:6px 10px;text-align:left;vertical-align:top}th{color:var(--m);font-weight:600;font-size:12px}
.checks td:nth-child(5){color:var(--m);font-size:12.5px}.t{font-size:12.5px;color:var(--m)}
.k{display:inline-block;font-size:11.5px;padding:0 7px;border-radius:5px;border:1px solid var(--c);color:var(--c);margin-right:6px}
.legend{margin:10px 0}.toc{margin:8px 0;font-size:12.5px}.toc a{margin-right:8px}
dl{display:grid;grid-template-columns:90px 1fr;gap:4px 12px;font-size:13px;color:var(--m)}dt{color:var(--d)}dd{margin:0}
.page{margin:28px 0;border:1px solid var(--line);border-radius:14px;overflow:hidden;background:var(--s)}
.ph{display:flex;gap:14px;align-items:center;padding:8px 14px;background:var(--s2);border-bottom:1px solid var(--line);font-size:13px;flex-wrap:wrap}
.cov{color:#6ee7b7}.cov.low{color:#fca5a5;font-weight:600}.cnt{color:var(--d)}.flag{margin-left:auto;color:#fcd34d}.pnote{background:#0b0d12;border:1px solid var(--line);color:var(--t);border-radius:6px;padding:3px 8px;width:260px}
.row{display:grid;grid-template-columns:minmax(420px,46%) 1fr;gap:0}
.sheet{padding:12px;border-right:1px solid var(--line);position:sticky;top:78px;align-self:start;max-height:calc(100vh - 90px);overflow:auto}.pg{position:relative;width:100%;background:#fff}.pg img{width:100%;height:100%;display:block}
.box{position:absolute;border:1.5px solid var(--c);background:color-mix(in srgb,var(--c) 10%,transparent);cursor:pointer}
.box.dash{border-style:dashed}.box.empty{border-style:dotted}.box span{position:absolute;left:-1px;top:-15px;font:10px/14px monospace;background:var(--c);color:#000;padding:0 3px;border-radius:3px 3px 0 0}
.box.on{background:color-mix(in srgb,var(--c) 35%,transparent);outline:2px solid var(--c);z-index:5}
.list{padding:10px 14px;max-height:none;overflow:auto}
.ent{border-left:3px solid var(--c);background:#0f131b;border-radius:6px;padding:7px 10px;margin:8px 0}.ent.on{background:#1b2232;outline:1px solid var(--c)}
.ent .h{display:flex;gap:8px;flex-wrap:wrap;align-items:center;font-size:12px;margin-bottom:4px}
.n{font-family:monospace;color:var(--d)}.bid{font-family:monospace;color:var(--d)}.sec{color:#a5b4fc}.note{color:#fca5a5}.lbl{color:#fdba74;font-weight:600}
.txt{white-space:pre-wrap;font-size:13px;color:#cfd3dc}.txt.small{font-size:12px;color:var(--m)}
.cap{font-size:12.5px;color:#fde68a;margin:2px 0 6px}.cap.miss{color:#fca5a5}
.tbl{overflow:auto;max-height:420px}.tbl table{font-size:11.5px;background:#0b0d12}.tbl td,.tbl th{border:1px solid #2a3142;padding:2px 5px}
.fig{max-width:100%;max-height:300px;background:#fff;border-radius:4px}
pre.tex{white-space:pre-wrap;font-size:12px;color:#c4b5fd;margin:0}
.warnbox{margin-top:6px;font-size:12px;color:#fcd34d;border:1px dashed #a16207;border-radius:6px;padding:4px 8px}
.empty{color:var(--d)}
.form{border:1px solid #3b4a6b;border-radius:14px;padding:18px;background:#0f1522;margin-top:30px}
.form h2{margin:0 0 6px;font-size:17px}.form .hint{font-size:12px;color:var(--m)}.opts label{margin-right:12px;white-space:nowrap}
.form input.note,.form input.txtin{background:#0b0d12;border:1px solid var(--line);color:var(--t);border-radius:6px;padding:4px 8px;width:100%}
.form .bar{display:flex;gap:12px;align-items:center;margin-top:14px;flex-wrap:wrap}
button{background:#4f46e5;color:#fff;border:0;border-radius:8px;padding:8px 16px;font-weight:600;cursor:pointer}button.sec2{background:#334155}
.saved{color:#6ee7b7;font-size:12.5px}
details{margin:16px 0}summary{cursor:pointer;color:var(--m)}ol.refs{font-size:12.5px;color:var(--m)}
.done{font-size:12px;color:#6ee7b7}
"""

_JS = r"""
<script>
const PID = "__PID__", SHORT = "__SHORT__", KEY = "parse-label-" + PID;
// 左右联动：悬停高亮，点击跳转
document.querySelectorAll('.page').forEach(sec => {
  const pick = n => sec.querySelectorAll(`[data-n="${n}"]`);
  sec.addEventListener('mouseover', ev => { const t = ev.target.closest('[data-n]'); if (t) pick(t.dataset.n).forEach(x => x.classList.add('on')); });
  sec.addEventListener('mouseout', ev => { const t = ev.target.closest('[data-n]'); if (t) pick(t.dataset.n).forEach(x => x.classList.remove('on')); });
  sec.addEventListener('click', ev => { const b = ev.target.closest('.box'); if (b) sec.querySelector(`.ent[data-n="${b.dataset.n}"]`)?.scrollIntoView({behavior:'smooth', block:'center'}); });
});
// 人工判定：自动保存到浏览器本地，导出 JSON
function collect() {
  const checks = {};
  document.querySelectorAll('.form tr').forEach(tr => {
    const r = tr.querySelector('input[type=radio]:checked'), n = tr.querySelector('input.note');
    if (n) checks[n.dataset.key] = { label: r ? r.value : null, note: n.value };
  });
  const pages = [];
  document.querySelectorAll('.flag input').forEach(cb => {
    const note = document.querySelector(`.pnote[data-page="${cb.dataset.page}"]`).value;
    if (cb.checked || note) pages.push({ page: +cb.dataset.page, problem: cb.checked, note });
  });
  const ov = document.querySelector('input[name=overall]:checked');
  return { paper_id: PID, short: SHORT, reviewer: document.getElementById('reviewer').value,
           overall: ov ? ov.value : null, comment: document.getElementById('comment').value,
           checks, pages, saved_at: new Date().toISOString() };
}
function save() { localStorage.setItem(KEY, JSON.stringify(collect())); const s = document.getElementById('saved'); s.textContent = '已自动保存 ' + new Date().toLocaleTimeString(); }
function restore() {
  const d = JSON.parse(localStorage.getItem(KEY) || 'null'); if (!d) return;
  document.getElementById('reviewer').value = d.reviewer || ''; document.getElementById('comment').value = d.comment || '';
  if (d.overall) { const o = document.querySelector(`input[name=overall][value=${d.overall}]`); if (o) o.checked = true; }
  for (const [k, v] of Object.entries(d.checks || {})) {
    if (v.label) { const r = document.querySelector(`input[name=${k}][value=${v.label}]`); if (r) r.checked = true; }
    const n = document.querySelector(`input.note[data-key=${k}]`); if (n) n.value = v.note || '';
  }
  for (const p of d.pages || []) {
    const cb = document.querySelector(`.flag input[data-page="${p.page}"]`); if (cb) cb.checked = p.problem;
    const n = document.querySelector(`.pnote[data-page="${p.page}"]`); if (n) n.value = p.note || '';
  }
}
function exportJson() {
  const blob = new Blob([JSON.stringify(collect(), null, 2)], { type: 'application/json' });
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = PID + '.json'; a.click();
}
restore();
document.addEventListener('input', ev => { if (ev.target.closest('.form, .ph')) save(); });
document.addEventListener('change', ev => { if (ev.target.closest('.form, .ph')) save(); });
</script>
"""

_PAGE = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>解析报告 · {short}</title><style>{css}</style></head><body>
<header><h1>{short} · <span class="lv {level}">{level_cn}</span></h1>
<div class="sub">{title} · arXiv {arxiv} · paper_id {pid} · 共 {n_pages} 页 · <a href="index.html">返回汇总</a> · <a href="#form">去填写人工判定</a></div></header>
<div class="wrap">
<h3>规则检查</h3>{checks}
<details><summary>论文元信息（作者、年份、摘要）</summary>{meta}</details>
<div class="legend">图例：{legend}　框上的数字与右侧列表 # 编号一一对应，悬停高亮，点击框可跳到对应内容；虚线框是被丢弃的元素（页眉、页脚、页码、脚注等）。</div>
{pages}
<details><summary>参考文献（{n_refs} 条）</summary><ol class="refs">{refs}</ol></details>
<div class="form" id="form"><h2>人工判定</h2>
<div class="hint">对照上面的原页和解析结果逐项判断。内容会自动保存在本浏览器里；填完点「导出 JSON」，把下载的文件放到项目的 eval/labels/parse/ 目录。</div>
<table>{form}</table>
<div class="bar"><b>整体结论：</b>
<label><input type="radio" name="overall" value="pass"> 合格</label>
<label><input type="radio" name="overall" value="usable"> 有问题但可用</label>
<label><input type="radio" name="overall" value="fail"> 不合格</label></div>
<div class="bar"><input class="txtin" id="reviewer" placeholder="判定人" style="width:160px"><input class="txtin" id="comment" placeholder="总体备注" style="flex:1"></div>
<div class="bar"><button onclick="exportJson()">导出 JSON</button><span class="saved" id="saved"></span></div></div>
</div>{js}</body></html>"""

_INDEX = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>解析质检汇总</title><style>{css}</style></head><body>
<header><h1>解析质检汇总（{n} 篇）</h1><div class="sub">点论文名打开单篇报告。「已判定」列显示本浏览器里已保存过人工判定的论文。</div></header>
<div class="wrap"><table><tr><th>论文</th><th>标题</th><th>角色</th><th>页数</th><th>规则检查</th><th>文字覆盖率</th><th>解析块</th><th>参考文献</th><th>非通过项</th><th>已判定</th></tr>{rows}</table></div>
<script>document.querySelectorAll('.done').forEach(td => {{ const d = JSON.parse(localStorage.getItem('parse-label-' + td.dataset.pid) || 'null'); if (d && d.overall) td.textContent = '✓ ' + ({{pass:'合格',usable:'可用',fail:'不合格'}})[d.overall]; }});</script>
</body></html>"""


if __name__ == "__main__":
    sys.exit(main())
