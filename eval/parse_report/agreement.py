"""人工判定与 LLM 判官的一致率。

    uv run python -m eval.parse_report.agreement

人工判定在 eval/labels/parse/*.json（报告页面导出），LLM 结果在 eval/reports/parse/judge/*.json。
判官只查图表，所以只比较三个维度：figures、captions、tables。

- 整篇级：LLM 某维度只要有一页 fail，就算这篇该维度 fail；和人工的整篇判定比较。
- 页面级：人工勾选「此页有问题」且未标 resolved 的页（若写了 dims 只算这些维度）对 LLM 的 fail 页。
  人工没勾的页算没问题。报告页数少、问题页更少，页面级主要看 LLM 有没有误报。
"""

from __future__ import annotations

import json
from pathlib import Path

from core.ingest.judge import DIMENSIONS

EVAL = Path(__file__).resolve().parent.parent
LABELS = EVAL / "labels" / "parse"
JUDGE = EVAL / "reports" / "parse" / "judge"
PASS_LINE = 0.8


def _human(label: dict) -> tuple[dict[str, str], dict[int, set[str]]]:
    checks = {}
    for k in DIMENSIONS:
        v = (label["checks"].get(k) or {}).get("label")
        checks[k] = v or ("pass" if label.get("overall") == "pass" else "")
    pages: dict[int, set[str]] = {}
    for p in label.get("pages", []):
        if p.get("problem") and not p.get("resolved"):
            pages[p["page"]] = set(p.get("dims") or DIMENSIONS)
    return checks, pages


def main() -> int:
    paper_hits = {k: [0, 0] for k in DIMENSIONS}  # [一致, 总数]
    page_hits = {k: [0, 0] for k in DIMENSIONS}
    rows = []
    for f in sorted(LABELS.glob("*.json")):
        label = json.loads(f.read_text("utf-8"))
        jf = JUDGE / f"{label['paper_id']}.json"
        if not jf.exists():
            print(f"{label['short']}: 没有 LLM 判断结果，跳过")
            continue
        llm_pages = json.loads(jf.read_text("utf-8"))["pages"]
        human, human_pages = _human(label)
        for k in DIMENSIONS:
            llm_fail = {
                p["page"] for p in llm_pages if p["checks"].get(k, {}).get("label") == "fail"
            }
            if human[k]:
                llm_paper = "fail" if llm_fail else "pass"
                paper_hits[k][0] += llm_paper == human[k]
                paper_hits[k][1] += 1
                if llm_paper != human[k]:
                    rows.append(f"  {label['short']} {k}：人工 {human[k]}，LLM {llm_paper}")
            judged = [p["page"] for p in llm_pages if p["overall"] in ("pass", "fail")]
            for pg in judged:
                truth = k in human_pages.get(pg, set())
                page_hits[k][0] += (pg in llm_fail) == truth
                page_hits[k][1] += 1
                if (pg in llm_fail) != truth:
                    reason = next(
                        (p["checks"][k].get("reason", "") for p in llm_pages if p["page"] == pg), ""
                    )
                    side = "漏报" if truth else "误报"
                    rows.append(f"  {label['short']} 第 {pg} 页 {k} {side}：{reason}")

    print(f"{'维度':<10}{'整篇一致':>12}{'页面一致':>12}  结论")
    for k, (name, _) in DIMENSIONS.items():
        a, n = paper_hits[k]
        b, m = page_hits[k]
        ok = n and a / n >= PASS_LINE and m and b / m >= PASS_LINE
        pa, pb = (a / n if n else 0), (b / m if m else 0)
        verdict = "达标" if ok else "不达标"
        print(f"{name:<8}{a:>5}/{n:<3}{pa:>5.0%}{b:>6}/{m:<3}{pb:>5.0%}  {verdict}")
    if rows:
        print("不一致：")
        print("\n".join(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
