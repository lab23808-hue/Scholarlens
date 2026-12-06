"""路由报告（第 6 天 6.1/6.2）：意图与信号的准确率、混淆矩阵、逐题对照。

    python -m eval.retrieval.route_report                 # 生成 eval/reports/router.html
    python -m eval.retrieval.route_report "表 3 里 YaRN 的困惑度"   # 命令行看单条路由结果

标准答案：候选题自带的 intent / signals / papers（中、英两个问法各算一条），
加上方案附录 A.3 的边界用例（只有标准意图）。预测和标准不一致的行标红。
"""

from __future__ import annotations

import html
import json
import sys
from collections import Counter
from typing import Any

from core.retrieval.signals import RouteResult, route
from eval.common.library import fetch_aliases, short_names
from eval.common.paths import EVAL_DIR

ROOT = EVAL_DIR
QUESTIONS = ROOT / "reports" / "questions" / "candidates.jsonl"
GOLD = ROOT / "labels" / "route_gold.json"  # 按题目文字重标的标准（12-02），没有时用出题时的标注
OUT = ROOT / "reports" / "router.html"
INTENTS = ["factoid", "numeric", "survey", "paper_specific"]

# 方案附录 A.3：现有 classify_rule 的边界用例 →（应判意图，应有的信号）
BOUNDARY: list[tuple[str, str, dict[str, Any]]] = [
    ("表 3 里 YaRN 在 PG19 上的困惑度是多少", "paper_specific",
     {"labels": ["Table 3"], "numeric": True}),
    ("图 2 展示了什么", "paper_specific", {"labels": ["Figure 2"]}),
    ("Fig. 3 shows what", "paper_specific", {"labels": ["Figure 3"]}),
    ("公式 (3) 中 s 的含义", "paper_specific", {"labels": ["Eq. 3"]}),
    ("Eq. 5 中的温度系数", "paper_specific", {"labels": ["Eq. 5"]}),
    ("这代表 3 种不同的插值方式吗", "factoid", {"labels": []}),
    ("What are the best practices for RoPE scaling?", "factoid", {"numeric": False}),
    ("PI 在 PG19 上 8192 长度的困惑度", "numeric", {"numeric": True}),
    ("哪些论文引用了 Position Interpolation", "factoid", {"citation": True}),
    ("第 3 节讲了什么", "paper_specific", {"labels": ["Section 3"]}),
    ("附录 A 的实验设置", "paper_specific", {"labels": ["Appendix A"]}),
]  # fmt: skip


def pred_row(r: RouteResult, shorts: dict[str, str]) -> dict[str, Any]:
    s = r.signals
    return {
        "intent": r.intent,
        "labels": [x.label for x in s.labels],
        "numeric": s.numeric,
        "figure": s.figure,
        "citation": s.citation,
        "papers": [shorts.get(p, p) for p in s.papers],
        "lang": s.lang,
        "matched": s.matched,
    }


def build_rows(aliases: dict[str, list[str]]) -> list[dict[str, Any]]:
    shorts = short_names()
    rows: list[dict[str, Any]] = []
    fixed = json.loads(GOLD.read_text("utf-8")) if GOLD.exists() else {}
    for line in QUESTIONS.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        q = json.loads(line)
        orig = {
            "intent": q["intent"],
            "labels": q["signals"].get("labels", []),
            "numeric": q["signals"].get("numeric", False),
            "figure": q["signals"].get("figure", False),
            "citation": q["signals"].get("citation", False),
            "papers": q.get("papers", []),
        }
        if fixed and q["qid"] not in fixed:
            continue  # 已删除的题
        gold = {k: v for k, v in fixed.get(q["qid"], orig).items() if k != "note"}
        for lang in ("zh", "en"):
            text = q[f"question_{lang}"]
            rows.append(
                {
                    "id": f"{q['qid']}/{lang}",
                    "set": "候选题",
                    "text": text,
                    "gold": gold,
                    "orig": orig,
                    "note": fixed.get(q["qid"], {}).get("note", ""),
                    "pred": pred_row(route(text, aliases), shorts),
                }
            )
    for i, (text, intent, sig) in enumerate(BOUNDARY, 1):
        rows.append(
            {
                "id": f"A.3-{i}",
                "set": "附录A.3",
                "text": text,
                "gold": {"intent": intent, **sig},
                "pred": pred_row(route(text, aliases), shorts),
            }
        )
    return rows


FIELDS = ["labels", "numeric", "figure", "citation", "papers"]


def same(field: str, g: Any, p: Any) -> bool:
    if field in ("labels", "papers"):
        return sorted(g) == sorted(p)
    return bool(g) == bool(p)


def _acc(rs: list[dict[str, Any]], key: str) -> dict[str, float]:
    acc = {"intent": sum(r[key]["intent"] == r["pred"]["intent"] for r in rs) / len(rs)}
    for f in FIELDS:
        judged = [r for r in rs if f in r[key]]
        if judged:
            acc[f] = sum(same(f, r[key][f], r["pred"][f]) for r in judged) / len(judged)
    return acc


def stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in ("候选题", "附录A.3"):
        rs = [r for r in rows if r["set"] == name]
        out[name] = {"n": len(rs), "acc": _acc(rs, "gold")}
    cand = [r for r in rows if r["set"] == "候选题"]
    if cand and "orig" in cand[0]:
        out["候选题（出题时的原标注）"] = {"n": len(cand), "acc": _acc(cand, "orig")}
    out["confusion"] = Counter((r["gold"]["intent"], r["pred"]["intent"]) for r in cand)
    return out


def _highlight(text: str, matched: list[tuple[str, str]]) -> str:
    out = html.escape(text)
    for _, frag in sorted(set(matched), key=lambda m: -len(m[1])):
        f = html.escape(frag)
        if f and f in out:
            out = out.replace(f, f"<mark>{f}</mark>", 1)
    return out


def _cell(field: str, g: Any, p: Any) -> str:
    def fmt(v: Any) -> str:
        if isinstance(v, list):
            return ", ".join(v) or "—"
        return "✓" if v else "·"

    if g is None:
        return f"<td>{html.escape(fmt(p))}</td>"
    bad = "" if same(field, g, p) else ' class="bad"'
    return f"<td{bad}>{html.escape(fmt(p))}<br><small>标准 {html.escape(fmt(g))}</small></td>"


def render(rows: list[dict[str, Any]]) -> str:
    st = stats(rows)
    acc_rows = "".join(
        f"<tr><td>{name}</td><td>{v['n']}</td>"
        + "".join(
            f"<td>{v['acc'][k]:.1%}</td>" if k in v["acc"] else "<td>—</td>"
            for k in ["intent", *FIELDS]
        )
        + "</tr>"
        for name, v in ((k, st[k]) for k in st if k != "confusion")
    )
    conf = st["confusion"]
    conf_html = "<tr><th>标准＼预测</th>" + "".join(f"<th>{i}</th>" for i in INTENTS) + "</tr>"
    for g in INTENTS:
        conf_html += (
            f"<tr><th>{g}</th>"
            + "".join(
                f'<td class="{"diag" if g == p else ("bad" if conf[(g, p)] else "")}">'
                f"{conf[(g, p)] or ''}</td>"
                for p in INTENTS
            )
            + "</tr>"
        )
    body = ""
    for r in rows:
        g, p = r["gold"], r["pred"]
        bad = g["intent"] != p["intent"]
        body += (
            f'<tr class="{"badrow" if bad else ""}"><td>{r["id"]}</td>'
            f"<td>{_highlight(r['text'], p['matched'])}"
            + (f"<br><small>注：{html.escape(r['note'])}</small>" if r.get("note") else "")
            + "</td>"
            f"<td>{p['intent']}<br><small>标准 {g['intent']}</small></td>"
            + "".join(_cell(f, g.get(f), p[f]) for f in FIELDS)
            + f"<td>{p['lang']}</td></tr>"
        )
    return f"""<!doctype html><html lang="zh"><meta charset="utf-8"><title>路由报告</title>
<style>
body{{font:14px/1.5 system-ui,sans-serif;margin:24px;color:#222}}
table{{border-collapse:collapse;margin:12px 0}} td,th{{border:1px solid #ddd;padding:4px 8px;vertical-align:top}}
th{{background:#f5f5f5}} .bad{{background:#fde2e2}} .badrow td:first-child{{border-left:4px solid #d33}}
.diag{{background:#e3f4e3;font-weight:600}} mark{{background:#ffe58a}} small{{color:#888}}
</style>
<h1>路由报告</h1>
<p>规则：<code>core/retrieval/signals.py</code>。标准答案取候选题自带的 intent / signals / papers（中、英各一条）和方案附录 A.3。
红底 = 与标准不一致；问题里的黄色是命中的规则片段。</p>
<h2>准确率</h2>
<table><tr><th>集合</th><th>条数</th><th>意图</th><th>编号</th><th>数值</th><th>图表</th><th>引用</th><th>论文</th></tr>{acc_rows}</table>
<h2>意图混淆矩阵（候选题）</h2><table>{conf_html}</table>
<h2>逐条</h2>
<table><tr><th>题</th><th>问题</th><th>意图</th><th>编号</th><th>数值</th><th>图表</th><th>引用</th><th>论文</th><th>语言</th></tr>
{body}</table></html>
"""  # noqa: E501


def main() -> int:
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    aliases = fetch_aliases()
    if len(sys.argv) > 1:
        r = route(" ".join(sys.argv[1:]), aliases)
        print(json.dumps(pred_row(r, short_names()), ensure_ascii=False, indent=1))
        return 0
    rows = build_rows(aliases)
    OUT.write_text(render(rows), "utf-8", newline="\n")
    st = stats(rows)
    for name in (k for k in st if k != "confusion"):
        acc = st[name]["acc"]
        print(name, st[name]["n"], "条：" + "，".join(f"{k} {v:.1%}" for k, v in acc.items()))
    print(f"报告：{OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
