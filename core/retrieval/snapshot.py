"""上下文快照 HTML（方案 B4）：预算条、证据表（状态）、完整 prompt。

评测每题生成一份（`eval/reports/context/<qid>_<lang>.html`）；
线上 `SL_CONTEXT_SNAPSHOT=1` 时写本地。
纯字符串拼接，不依赖外部库。
"""

from __future__ import annotations

import html

from core.retrieval.context import ContextPack

_STATUS = {
    "kept": "保留",
    "merged": "并入",
    "dup": "去重丢弃",
    "low_score": "低分丢弃",
    "over_budget": "超预算丢弃",
    "attach_limit": "附件超上限",
}
_COLOR = {"system": "#8e8e93", "question": "#5856d6", "reserve": "#c7c7cc", "free": "#f2f2f7"}
_EV_COLORS = ("#34c759", "#30b0c7", "#007aff", "#ff9500", "#af52de", "#ff2d55")

_CSS = """
body{font:14px/1.5 -apple-system,Segoe UI,Microsoft YaHei,sans-serif;margin:24px;color:#1c1c1e}
h1{font-size:18px}h2{font-size:15px;margin-top:24px}
.bar{display:flex;height:28px;border:1px solid #d1d1d6;border-radius:4px;overflow:hidden}
.bar div{height:100%;font-size:11px;color:#fff;overflow:hidden;white-space:nowrap;
 padding-left:2px;box-sizing:border-box}
table{border-collapse:collapse;width:100%}td,th{border:1px solid #e5e5ea;padding:4px 6px;
 vertical-align:top;font-size:13px}th{background:#f2f2f7;text-align:left}
.drop td{color:#8e8e93}.refused{background:#fff3cd;padding:8px;border-radius:4px}
pre{white-space:pre-wrap;background:#f9f9fb;padding:8px;border:1px solid #e5e5ea}
.legend span{display:inline-block;margin-right:12px;font-size:12px}
.legend i{display:inline-block;width:10px;height:10px;margin-right:4px}
"""


def render_snapshot(pack: ContextPack, title: str = "") -> str:
    e = html.escape
    total = pack.cap
    segs: list[tuple[str, int, str]] = [
        ("系统提示", pack.system_tokens, _COLOR["system"]),
        ("问题", pack.question_tokens, _COLOR["question"]),
    ]
    kept = [i for i in pack.items if i.status in ("kept", "merged")]
    for n, it in enumerate(kept):
        segs.append((it.eid or "", it.tokens, _EV_COLORS[n % len(_EV_COLORS)]))
    free = total - pack.system_tokens - pack.question_tokens - pack.used - pack.reserve
    if free > 0:
        segs.append(("未用", free, _COLOR["free"]))
    segs.append(("回答预留", pack.reserve, _COLOR["reserve"]))
    bar = "".join(
        f'<div style="width:{max(t, 0) / total * 100:.2f}%;background:{c}" '
        f'title="{e(name)} {t}">{e(name)}</div>'
        for name, t, c in segs
    )
    head = (
        f"<p>题型预算 {pack.kind_budget} · 上限公式 {pack.cap} − 系统 {pack.system_tokens} − "
        f"问题 {pack.question_tokens} − 回答预留 {pack.reserve} = {pack.cap_budget} · "
        f"<b>本题证据预算 {pack.budget}，实际 {pack.used}</b>"
        f"{'（<b style=color:#ff3b30>超预算</b>）' if pack.over_budget else ''} · "
        f"重排第一名 {pack.top_score:.3f}</p>"
    )
    rows = []
    for it in pack.items:
        ev = it.ev
        cls = "" if it.status in ("kept", "merged") else ' class="drop"'
        status = _STATUS.get(it.status, it.status)
        if it.status in ("merged", "dup") and it.eid:
            status += f" → {it.eid}"
        if it.note == "truncated":
            status += "（表格截断）"
        rows.append(
            f"<tr{cls}><td>{e(it.eid or '') if it.status == 'kept' else ''}</td>"
            f"<td>{e(ev.provenance.paper_id)}</td><td>{e(ev.role)}</td>"
            f"<td>{e(ev.label or ev.kind)}</td><td>{ev.score:.3f}</td><td>{it.tokens}</td>"
            f"<td>{e(status)}</td><td>{e(ev.text[:160])}</td></tr>"
        )
    table = (
        "<table><tr><th>编号</th><th>论文</th><th>角色</th><th>类型</th><th>重排分</th>"
        "<th>token</th><th>状态</th><th>开头</th></tr>" + "".join(rows) + "</table>"
    )
    refused = f'<p class="refused">阈值拒答：{e(pack.refuse_reason)}</p>' if pack.refused else ""
    legend = "".join(
        f'<span><i style="background:{c}"></i>{e(n)}</span>'
        for n, c in (("系统提示", _COLOR["system"]), ("问题", _COLOR["question"]),
                     ("证据", _EV_COLORS[0]), ("未用", _COLOR["free"]),
                     ("回答预留", _COLOR["reserve"]))
    )  # fmt: skip
    return (
        f"<!doctype html><html><head><meta charset='utf-8'><title>{e(title)}</title>"
        f"<style>{_CSS}</style></head><body><h1>上下文快照 {e(title)}</h1>"
        f"<p>{e(pack.question)}</p>{refused}{head}<div class='bar'>{bar}</div>"
        f"<p class='legend'>{legend}</p><h2>证据（{len(kept)} 条保留，"
        f"{len(pack.items) - len(kept)} 条丢弃）</h2>{table}"
        f"<h2>最终 prompt</h2><details><summary>系统提示</summary><pre>{e(pack.system)}</pre>"
        f"</details><details open><summary>用户 prompt</summary><pre>{e(pack.prompt)}</pre>"
        f"</details></body></html>"
    )
