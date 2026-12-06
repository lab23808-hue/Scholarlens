# ruff: noqa: E501  标注页的 HTML/CSS 与中文说明是长行，不折行
"""第 9 天 9.2–9.4：判官校准（抽样 → 标注页 → 一致率）。

    uv run python -m eval.e2e.judge_calib sample              # 从端到端结果分层抽样，生成标注页
    uv run python -m eval.e2e.judge_calib agree [标注 JSON]    # 人工判定与判官的一致率 → judge 报告

两类判官都要校准：
- A 引用判官（core/adapters/llm_nli.py）：(论断, 所引证据) → supported / partial / unsupported；
  它决定引用可信度 trust；
- B 要点判官（eval/e2e/e2e_eval.py 的 JUDGE_PROMPT）：(回答, 一条标准要点) → covered / partial / missing；
  它决定主指标「要点覆盖」。

抽样按判官的结论分层（各约 1/3），不按自然比例：判官大多判「支持」，按自然比例抽几乎全是支持，
算不出判官会不会漏判。中英各半；A 里尽量带上数值句、表格证据、参考文献证据、改写过的句子。
标注页不显示判官的结论。

输出：eval/reports/judge/samples.json（抽样，含判官结论）、annotate.html（标注页）、
agreement_<日期>.md（一致率）；人工判定导出到 eval/labels/judge/（本地，不进 git）。
"""

from __future__ import annotations

import argparse
import asyncio
import html
import json
import random
import sys
from datetime import date
from pathlib import Path
from typing import Any

from eval.common.dataset import load_candidates
from eval.common.paths import EVAL_DIR
from eval.retrieval.retrieval_eval import QUESTIONS

ROOT = EVAL_DIR
E2E = ROOT / "reports" / "e2e"
OUT = ROOT / "reports" / "judge"
LABELS = ROOT / "labels" / "judge"
SEED = 20261203
N_CITE = 40
N_POINT = 30

CITE_LABELS = ("supported", "partial", "unsupported")
POINT_LABELS = ("covered", "partial", "missing")


def _latest_batch() -> Path:
    files = sorted(E2E.glob("batch_2*.json"))
    if not files:
        raise SystemExit("没有端到端结果，先跑 python -m eval.e2e.e2e_eval --configs day8")
    return files[-1]


def _stratified(
    pool: list[dict[str, Any]], key: str, labels: tuple[str, ...], n: int, rng: random.Random
) -> list[dict[str, Any]]:
    """每档约 n/3；某档不够时由其余档补齐。每档内中英交替抽。"""
    out: list[dict[str, Any]] = []
    per = n // len(labels)
    leftovers: list[dict[str, Any]] = []
    for lab in labels:
        group = [x for x in pool if x[key] == lab]
        rng.shuffle(group)
        zh = [x for x in group if x["lang"] == "zh"]
        en = [x for x in group if x["lang"] == "en"]
        take: list[dict[str, Any]] = []
        while len(take) < per and (zh or en):
            src = zh if (len(take) % 2 == 0 and zh) or not en else en
            take.append(src.pop())
        out += take
        leftovers += zh + en
    rng.shuffle(leftovers)
    out += leftovers[: n - len(out)]
    return out


def _cite_pool(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pool = []
    for r in rows:
        for i, c in enumerate(r.get("claims") or []):
            if c.get("label") not in CITE_LABELS:
                continue
            cited = [e for e in c["eids"] if e in r["evidence"]]
            if not cited:
                continue
            ev_text = "\n\n".join(
                f"[{e}] 《{r['evidence'][e]['paper']}》\n{r['evidence'][e]['text']}" for e in cited
            )
            pool.append(
                {
                    "id": f"A-{r['qid']}-{r['lang']}-{i}",
                    "qid": r["qid"],
                    "lang": r["lang"],
                    "claim": c["text"],
                    "raw": c.get("raw"),
                    "evidence": ev_text,
                    "judge": c["label"],
                    "numbers_ok": c.get("numbers_ok", True),
                    "has_number": any(ch.isdigit() for ch in c["text"]),
                    "has_table": "|" in ev_text,
                    "has_ref": "参考文献" in ev_text or "References" in ev_text,
                }
            )
    return pool


def _point_pool(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    exs = {e.qid: e for e in load_candidates(QUESTIONS)}
    pool = []
    for r in rows:
        ex = exs.get(r["qid"])
        if ex is None or not r["answerable"]:
            continue
        points = ex.key_points or [ex.gold_answer]
        for i, (p, v) in enumerate(zip(points, r["verdicts"], strict=False)):
            pool.append(
                {
                    "id": f"B-{r['qid']}-{r['lang']}-{i}",
                    "qid": r["qid"],
                    "lang": r["lang"],
                    "question": ex.question_zh if r["lang"] == "zh" else ex.question_en,
                    "point": p,
                    "answer": r["answer"],
                    "judge": v if v in POINT_LABELS else "missing",
                }
            )
    return pool


def sample() -> Path:
    src = _latest_batch()
    rows = [r for r in json.loads(src.read_text("utf-8")) if r["config"] == "day8"]
    rng = random.Random(SEED)
    cite_pool = _cite_pool(rows)
    # 先保证特殊类别：数值 ≥ 10、表格 ≥ 5、参考文献 ≥ 3、改写 ≥ 3（每类在三档里按判官结论分布抽）
    must: list[dict[str, Any]] = []
    for flag, k in (("raw", 3), ("has_ref", 3), ("has_table", 5), ("has_number", 10)):
        cand = [x for x in cite_pool if x.get(flag) and x not in must]
        have = sum(1 for x in must if x.get(flag))
        rng.shuffle(cand)
        cand.sort(key=lambda x: x["judge"] == "supported")  # 先拿非 supported，补稀有档
        must += cand[: max(0, k - have)]
    rest = [x for x in cite_pool if x not in must]
    need = {lab: N_CITE // 3 - sum(x["judge"] == lab for x in must) for lab in CITE_LABELS}
    picked_a = list(must)
    for lab in CITE_LABELS:
        group = [x for x in rest if x["judge"] == lab]
        rng.shuffle(group)
        picked_a += group[: max(0, need[lab])]
    if len(picked_a) < N_CITE:
        extra = [x for x in rest if x not in picked_a]
        rng.shuffle(extra)
        picked_a += extra[: N_CITE - len(picked_a)]
    picked_a = picked_a[:N_CITE]
    picked_b = _stratified(_point_pool(rows), "judge", POINT_LABELS, N_POINT, rng)
    rng.shuffle(picked_a)
    rng.shuffle(picked_b)

    OUT.mkdir(parents=True, exist_ok=True)
    data = {
        "source": src.name,
        "seed": SEED,
        "A": picked_a,
        "B": picked_b,
        "pool": {"A": len(cite_pool), "B": len(_point_pool(rows))},
    }
    (OUT / "samples.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=1), "utf-8", newline="\n"
    )
    page = OUT / "annotate.html"
    page.write_text(_render(picked_a, picked_b), "utf-8", newline="\n")
    dist_a = {lab: sum(x["judge"] == lab for x in picked_a) for lab in CITE_LABELS}
    dist_b = {lab: sum(x["judge"] == lab for x in picked_b) for lab in POINT_LABELS}
    print(f"来源 {src.name}；A 池 {len(cite_pool)} 条，抽 {len(picked_a)}：{dist_a}")
    print(
        f"  其中数值 {sum(x['has_number'] for x in picked_a)}、表格 {sum(x['has_table'] for x in picked_a)}、"
        f"参考文献 {sum(x['has_ref'] for x in picked_a)}、改写 {sum(bool(x['raw']) for x in picked_a)}；"
        f"中文 {sum(x['lang'] == 'zh' for x in picked_a)}"
    )
    print(f"B 池 {data['pool']['B']} 条，抽 {len(picked_b)}：{dist_b}")
    print(f"标注页：{page}")
    return page


# --------------------------------------------------------------------------- #
# 标注页
# --------------------------------------------------------------------------- #

_CSS = """
body{font:14px/1.6 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#222}
h1{font-size:20px}h2{font-size:17px;margin-top:32px;border-bottom:1px solid #ddd;padding-bottom:4px}
.card{border:1px solid #ddd;border-radius:6px;padding:12px 14px;margin:14px 0;background:#fff}
.card.done{border-color:#7aa874;background:#f6fbf5}
.meta{color:#888;font-size:12px}.claim{font-weight:600;margin:6px 0}
pre{white-space:pre-wrap;background:#f7f7f7;padding:8px;border-radius:4px;max-height:320px;overflow:auto;font:13px/1.5 Consolas,monospace}
label{margin-right:14px;cursor:pointer}textarea{width:100%;height:36px;margin-top:6px}
.bar{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #eee;z-index:2}
button{padding:6px 14px;font-size:14px;cursor:pointer}.help{background:#fffbe6;border:1px solid #f0e0a0;padding:8px 12px;border-radius:4px}
"""

_JS = """
const KEY='sl_judge_labels_v1';
function load(){const d=JSON.parse(localStorage.getItem(KEY)||'{}');
 for(const [id,v] of Object.entries(d)){const r=document.querySelector(`input[name="${id}"][value="${v.label}"]`);if(r)r.checked=true;
  const t=document.querySelector(`textarea[data-id="${id}"]`);if(t)t.value=v.note||'';}
 refresh();}
function save(){const d={};document.querySelectorAll('.card').forEach(c=>{const id=c.dataset.id;
 const r=c.querySelector('input:checked');const t=c.querySelector('textarea');
 if(r||t.value)d[id]={label:r?r.value:'',note:t.value};});localStorage.setItem(KEY,JSON.stringify(d));refresh();}
function refresh(){let n=0,t=0;document.querySelectorAll('.card').forEach(c=>{t++;const ok=!!c.querySelector('input:checked');c.classList.toggle('done',ok);if(ok)n++;});
 document.getElementById('prog').textContent=`已判 ${n} / ${t}`;}
function exportJson(){save();const d=JSON.parse(localStorage.getItem(KEY)||'{}');
 const blob=new Blob([JSON.stringify({exported:new Date().toISOString(),labels:d},null,1)],{type:'application/json'});
 const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='judge_labels.json';a.click();}
document.addEventListener('change',save);document.addEventListener('input',e=>{if(e.target.tagName==='TEXTAREA')save();});
window.onload=load;
"""


def _radios(item_id: str, options: list[tuple[str, str]]) -> str:
    return "".join(
        f'<label><input type="radio" name="{item_id}" value="{v}"> {t}</label>' for v, t in options
    )


def _render(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> str:
    e = html.escape
    out = [
        "<!doctype html><meta charset='utf-8'><title>判官校准：人工判定</title>",
        f"<style>{_CSS}</style><script>{_JS}</script>",
        "<h1>判官校准：人工判定（第 9 天 9.3）</h1>",
        "<div class='help'>每条只看页面上给出的内容判断，<b>不要用自己对论文的了解</b>。"
        "判定自动保存在浏览器里（可以分几次做）；做完点「导出」，把下载的 <code>judge_labels.json</code> "
        "放到 <code>eval/labels/judge/</code>。备注选填，判得犹豫时写一句原因最有用。"
        "<br><b>A 引用判断</b>：证据能不能支持这句话。支持＝每一部分证据里都有（数字、单位、条件都要对上）；"
        "部分支持＝一部分有、一部分证据里没有或说得更多；不支持＝无关或矛盾。证据是英文、论断是中文时按意思判断。"
        "<br><b>B 要点判断</b>：回答有没有覆盖这条标准要点。覆盖＝明确给出了要点内容（措辞可不同，数字必须一致）；"
        "部分＝只说对一部分；未覆盖＝没提到或说错。</div>",
        "<div class='bar'><button onclick='exportJson()'>导出判定 JSON</button> "
        "<span id='prog'></span></div>",
        f"<h2>A. 引用判断（{len(a)} 条）</h2>",
    ]
    cite_opts = [("supported", "支持"), ("partial", "部分支持"), ("unsupported", "不支持")]
    for k, x in enumerate(a, 1):
        out.append(
            f"<div class='card' data-id='{x['id']}'><div class='meta'>A{k} · {x['qid']} · {x['lang']}</div>"
            f"<div class='claim'>论断：{e(x['claim'])}</div>"
            f"<div class='meta'>所引证据</div><pre>{e(x['evidence'])}</pre>"
            f"{_radios(x['id'], cite_opts)}"
            f"<textarea data-id='{x['id']}' placeholder='备注（选填）'></textarea></div>"
        )
    out.append(f"<h2>B. 要点判断（{len(b)} 条）</h2>")
    point_opts = [("covered", "覆盖"), ("partial", "部分"), ("missing", "未覆盖")]
    for k, x in enumerate(b, 1):
        out.append(
            f"<div class='card' data-id='{x['id']}'><div class='meta'>B{k} · {x['qid']} · {x['lang']}</div>"
            f"<div>问题：{e(x['question'])}</div>"
            f"<div class='claim'>标准要点：{e(x['point'])}</div>"
            f"<div class='meta'>回答</div><pre>{e(x['answer'])}</pre>"
            f"{_radios(x['id'], point_opts)}"
            f"<textarea data-id='{x['id']}' placeholder='备注（选填）'></textarea></div>"
        )
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# 一致率
# --------------------------------------------------------------------------- #


def _kappa(pairs: list[tuple[str, str]], labels: tuple[str, ...]) -> float:
    n = len(pairs)
    if not n:
        return float("nan")
    po = sum(h == j for h, j in pairs) / n
    pe = sum(
        (sum(h == lab for h, _ in pairs) / n) * (sum(j == lab for _, j in pairs) / n)
        for lab in labels
    )
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def _weighted(
    items: list[dict[str, Any]],
    human: dict[str, Any],
    labels: tuple[str, ...],
    pool: dict[str, int],
    get: Any,
) -> tuple[float, float]:
    """按真实分布加权：样本按原判官结论分层抽，层内的比例按该层在全体里的占比加权。

    返回（二分类一致率估计，人工判第一档的比例估计）。
    """
    total = sum(pool.values())
    agree_w = pos_w = 0.0
    for lab, n in pool.items():
        layer = [
            x for x in items if x["judge"] == lab and human.get(x["id"], {}).get("label") in labels
        ]
        if not layer or not total:
            continue
        w = n / total
        hits = sum((human[x["id"]]["label"] == labels[0]) == (get(x) == labels[0]) for x in layer)
        agree_w += w * hits / len(layer)
        pos_w += w * sum(human[x["id"]]["label"] == labels[0] for x in layer) / len(layer)
    return agree_w, pos_w


def _section(
    name: str,
    items: list[dict[str, Any]],
    human: dict[str, Any],
    labels: tuple[str, ...],
    get: Any = None,
    pool: dict[str, int] | None = None,
) -> list[str]:
    getter = get or (lambda x: x["judge"])
    pairs = [
        (human[x["id"]]["label"], getter(x), x)
        for x in items
        if human.get(x["id"], {}).get("label") in labels
    ]
    n = len(pairs)
    if not n:
        return [f"## {name}\n", "没有人工判定。\n"]
    exact = sum(h == j for h, j, _ in pairs) / n
    pos = labels[0]
    binary = sum((h == pos) == (j == pos) for h, j, _ in pairs) / n
    k3 = _kappa([(h, j) for h, j, _ in pairs], labels)
    k2 = _kappa(
        [("p" if h == pos else "n", "p" if j == pos else "n") for h, j, _ in pairs], ("p", "n")
    )
    ok = binary >= 0.85 and k2 >= 0.6
    out = [
        f"## {name}（{n} 条已判）\n",
        "| 指标 | 值 |\n|---|---|",
        f"| 三档一致率 | {exact:.2f} |",
        f"| 三档 Cohen's κ | {k3:.2f} |",
        f"| 二分类一致率（{pos} vs 其余） | {binary:.2f} |",
        f"| 二分类 κ | {k2:.2f} |",
        f"| 合格（二分类 ≥ 0.85 且 κ ≥ 0.6） | {'✅' if ok else '❌'} |",
    ]
    if pool:
        wa, wp = _weighted(items, human, labels, pool, getter)
        out += [
            f"| 按真实分布加权的二分类一致率（估计） | {wa:.2f} |",
            f"| 按真实分布加权的人工「{pos}」比例（估计） | {wp:.2f} |",
        ]
    out += [
        "",
        "混淆矩阵（行 = 人工，列 = 判官）：\n",
        "| 人工 \\ 判官 | " + " | ".join(labels) + " |\n|---|" + "---|" * len(labels),
    ]
    for h in labels:
        out.append(
            f"| {h} | "
            + " | ".join(str(sum(1 for a, b, _ in pairs if a == h and b == j)) for j in labels)
            + " |"
        )
    loose = sum(1 for h, j, _ in pairs if labels.index(j) < labels.index(h))
    strict = sum(1 for h, j, _ in pairs if labels.index(j) > labels.index(h))
    out.append(f"\n判官比人工宽 {loose} 条、严 {strict} 条。\n")
    out.append("### 分歧逐条\n")
    for h, j, x in pairs:
        if h == j:
            continue
        note = human[x["id"]].get("note") or ""
        text = x.get("claim") or x.get("point")
        out.append(
            f"- `{x['id']}` 人工 **{h}** / 判官 {j}：{text[:120]}"
            + (f"（备注：{note}）" if note else "")
        )
    return out


def _pools(data: dict[str, Any]) -> tuple[dict[str, int], dict[str, int]]:
    """原判官在全体（论断 / 要点）上的结论分布，加权用。"""
    rows = [
        r for r in json.loads((E2E / data["source"]).read_text("utf-8")) if r["config"] == "day8"
    ]
    pa: dict[str, int] = {}
    for x in _cite_pool(rows):
        pa[x["judge"]] = pa.get(x["judge"], 0) + 1
    pb: dict[str, int] = {}
    for x in _point_pool(rows):
        pb[x["judge"]] = pb.get(x["judge"], 0) + 1
    return pa, pb


async def _rejudge_async(data: dict[str, Any]) -> None:
    """用当前版本的两个判官重判同一批样本，结果按版本存进 samples.json。"""
    from core.adapters.llm_nli import JUDGE_VERSION, LLMJudgeNLI
    from core.adapters.multi_llm import MultiGatewayLLM
    from eval.e2e.e2e_eval import JUDGE_MODEL, KP_JUDGE_VERSION, judge
    from eval.retrieval.retrieval_ablation import CachedLLM
    from eval.retrieval.retrieval_eval import CACHE

    rows = {
        (r["qid"], r["lang"]): r
        for r in json.loads((E2E / data["source"]).read_text("utf-8"))
        if r["config"] == "day8"
    }
    llm = CachedLLM(MultiGatewayLLM(default_id=JUDGE_MODEL), CACHE / "judge_calib.json")
    nli = LLMJudgeNLI(llm, model=JUDGE_MODEL)  # type: ignore[arg-type]
    exs = {e.qid: e for e in load_candidates(QUESTIONS)}
    inv = {1.0: "supported", 0.5: "partial", 0.0: "unsupported"}

    async def one_a(x: dict[str, Any]) -> None:
        r = rows[(x["qid"], x["lang"])]
        i = int(x["id"].rsplit("-", 1)[1])
        ctx = r["claims"][i - 1]["text"] if i > 0 else ""
        score = await nli.judge(x["evidence"], x["claim"], ctx)
        x.setdefault("by_version", {})[JUDGE_VERSION] = inv.get(score, "unsupported")

    async def one_b(x: dict[str, Any]) -> None:
        r = rows[(x["qid"], x["lang"])]
        i = int(x["id"].rsplit("-", 1)[1])
        j = await judge(llm, exs[x["qid"]], x["question"], r["answer"])
        v = j["verdicts"][i]
        x.setdefault("by_version", {})[KP_JUDGE_VERSION] = v if v in POINT_LABELS else "missing"

    await asyncio.gather(*(one_a(x) for x in data["A"]), *(one_b(x) for x in data["B"]))
    (OUT / "samples.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=1), "utf-8", newline="\n"
    )


def _resplit_gone(data: dict[str, Any]) -> set[str]:
    """抽样里那些用现在的切分器已经切不出来的论断（切分改动后不再是判官的问题）。"""
    from core.verify.citation import split_claims

    rows = {
        (r["qid"], r["lang"]): r
        for r in json.loads((E2E / data["source"]).read_text("utf-8"))
        if r["config"] == "day8"
    }
    gone = set()
    for x in data["A"]:
        texts = {c.text for c in split_claims(rows[(x["qid"], x["lang"])]["answer"])}
        if x["claim"] not in texts:
            gone.add(x["id"])
    return gone


def agree(label_file: Path | None, rejudge: bool = False) -> Path:
    data = json.loads((OUT / "samples.json").read_text("utf-8"))
    files = [label_file] if label_file else sorted(LABELS.glob("*.json"))
    if not files:
        raise SystemExit(f"没有人工判定，把导出的 JSON 放到 {LABELS}")
    human: dict[str, Any] = {}
    for f in files:
        human.update(json.loads(Path(f).read_text("utf-8"))["labels"])
    if rejudge:
        kw: dict[str, Any] = {}
        if sys.platform == "win32":
            kw["loop_factory"] = asyncio.SelectorEventLoop
        asyncio.run(_rejudge_async(data), **kw)
    pa, pb = _pools(data)
    gone = _resplit_gone(data)
    data["A_kept"] = [x for x in data["A"] if x["id"] not in gone]
    lines = [
        f"# 判官一致率（{date.today()}）\n",
        f"样本来源 `{data['source']}`，随机种子 {data['seed']}。样本按**原判官**结论分层抽"
        f"（各档约 1/3）；全体里原判官判 supported 的占 {pa.get('supported', 0)}/{sum(pa.values())}、"
        f"判 covered 的占 {pb.get('covered', 0)}/{sum(pb.values())}，所以另给按真实分布加权的估计"
        "（A 组为保证数值、表格等类别有少量定向抽取，加权是近似）。\n",
        *_section("A. 引用判官 cite-v2（抽样时的版本）", data["A"], human, CITE_LABELS, pool=pa),
        "",
        *_section("B. 要点判官 kp-v1（抽样时的版本）", data["B"], human, POINT_LABELS, pool=pb),
    ]
    if gone:
        lines += [
            "",
            f"> A 组有 {len(gone)} 条论断是旧切分器的产物（作者名缩写被切断、引导句等），"
            "新切分器已不再产生，下面的「重判」各节另给去掉它们后的结果（标「现切分」）："
            + "、".join(f"`{g}`" for g in sorted(gone)),
        ]
    for key, labels, pool, title in (
        ("A", CITE_LABELS, pa, "引用判官"),
        ("A_kept", CITE_LABELS, pa, "引用判官（现切分）"),
        ("B", POINT_LABELS, pb, "要点判官"),
    ):
        for v in sorted({v for x in data[key] for v in x.get("by_version", {})}):
            if key == "A_kept" and len(data["A_kept"]) == len(data["A"]):
                continue
            lines += [
                "",
                *_section(
                    f"{key}. {title} {v}（同一批样本重判）",
                    data[key],
                    human,
                    labels,
                    get=lambda x, v=v: x.get("by_version", {}).get(v, x["judge"]),
                    pool=pool,
                ),
            ]
    path = OUT / f"agreement_{date.today()}.md"
    path.write_text("\n".join(lines) + "\n", "utf-8", newline="\n")
    print("\n".join(lines))
    return path


def main() -> int:
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    ap = argparse.ArgumentParser(description="判官校准")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sample")
    p = sub.add_parser("agree")
    p.add_argument("file", nargs="?", type=Path)
    p.add_argument("--rejudge", action="store_true", help="先用当前版本的判官重判同一批样本")
    args = ap.parse_args()
    if args.cmd == "sample":
        sample()
    else:
        agree(args.file, args.rejudge)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
