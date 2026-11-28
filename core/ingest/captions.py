"""题注还原：把 MinerU 挂错位置的题注还给对应的图/表（解析基准线的一部分）。

MinerU 有时把同一页几条题注都挂到同一个元素上：
- 上方组图的 "Figure 8" 挂到了下面的 Figure 9 上，组图没有编号，随后被子图合并整组吞掉；
- 表格题注在表下方时，配对整体错位一格（第一张表没题注，第二张表挂两条）；
- 左右并排的两张图被识别成一个元素，两条题注都挂在它上面。

两道处理，都只动「挂了多条正式题注」的页面：
1. 坐标（fix_by_layout）：用 layout.json 里每条题注的坐标，配给水平重叠、距离最近的同类主体。
   「题注在下」「题注在上」两个方向各试一次，取配上更多的方向；一个主体配到左右并排的
   多条题注时，按题注把主体左右切开。
2. 顺序（fix_by_order）：没有 layout 或坐标配不上时兜底，多出来的题注按顺序还给同页前面
   没有题注的同类元素。
"""

from __future__ import annotations

import copy
import re
from typing import Any

_FORMAL = re.compile(r"^\s*(?:(Figure|FIGURE|Fig\.)|(Table|TABLE|Tab\.))\s*([A-Z]?\d+)\s*[:.]")
_VISUAL = {"image": "figure", "chart": "figure", "table": "table"}
# 坐标统一按 0–1000 归一化（与 content_list 相同）
_MAX_GAP = 180
_MIN_GAP = -25
_MIN_X_OVERLAP = 0.5
_BOX_MATCH = 4

Item = dict[str, Any]
Box = tuple[float, float, float, float]


def _cap_key(item: Item) -> str:
    return f"{item['type']}_caption"


def _formal(text: str) -> tuple[str, str] | None:
    """正式题注返回 (类别, 编号)，如 ("figure", "8")。"""
    m = _FORMAL.match(text)
    if not m:
        return None
    return ("figure" if m.group(1) else "table", m.group(3))


def _formal_caps(item: Item) -> list[str]:
    return [c for c in item.get(_cap_key(item)) or [] if _formal(c)]


def _pages_to_fix(content_list: list[Item]) -> set[int]:
    return {
        it.get("page_idx", 0)
        for it in content_list
        if it.get("type") in _VISUAL and len(_formal_caps(it)) >= 2
    }


def _set_formal(item: Item, caps: list[str]) -> None:
    """替换元素的正式题注，保留其他项（子图小标题、坐标轴文字等）。"""
    others = [c for c in item.get(_cap_key(item)) or [] if not _formal(c)]
    item[_cap_key(item)] = [*caps, *others]


# --------------------------------------------------------------------------- #
# 1. 坐标
# --------------------------------------------------------------------------- #


def _norm(bbox: list[float], size: list[float]) -> Box:
    w, h = size
    return (bbox[0] * 1000 / w, bbox[1] * 1000 / h, bbox[2] * 1000 / w, bbox[3] * 1000 / h)


def _span_text(block: dict[str, Any]) -> str:
    return "".join(
        sp.get("content", "") for ln in block.get("lines", []) for sp in ln.get("spans", [])
    )


def _x_overlap(a: Box, b: Box) -> float:
    inter = min(a[2], b[2]) - max(a[0], b[0])
    return max(inter, 0) / max(min(a[2] - a[0], b[2] - b[0]), 1)


def _gap(cap: Box, body: Box, direction: str) -> float:
    return cap[1] - body[3] if direction == "below" else body[1] - cap[3]


def _assign(
    caps: list[tuple[str, Box]], bodies: list[tuple[str, Box]], direction: str
) -> tuple[dict[int, list[int]], float]:
    """每条题注配给同类、水平重叠、该方向上最近的主体。返回 {主体序号: [题注序号]} 与总间距。"""
    taken: dict[int, list[tuple[float, int]]] = {}
    for ci, (kind, cbox) in enumerate(caps):
        best: tuple[float, int] | None = None
        for bi, (bkind, bbox) in enumerate(bodies):
            if bkind != kind or _x_overlap(cbox, bbox) < _MIN_X_OVERLAP:
                continue
            g = _gap(cbox, bbox, direction)
            # 间距相同（同一排的子图）时取阅读顺序靠后的，和 MinerU 把题注挂在最后一张子图的习惯一致
            if _MIN_GAP <= g <= _MAX_GAP and (best is None or g <= best[0] + 3):
                best = (g, bi)
        if best is not None:
            taken.setdefault(best[1], []).append((best[0], ci))
    out: dict[int, list[int]] = {}
    total = 0.0
    for bi, lst in taken.items():
        lst.sort()
        boxes = [caps[ci][1] for _, ci in lst]
        side_by_side = all(
            _x_overlap(boxes[i], boxes[j]) < 0.2
            for i in range(len(boxes))
            for j in range(i + 1, len(boxes))
        )
        keep = lst if side_by_side else lst[:1]
        out[bi] = [ci for _, ci in keep]
        total += sum(g for g, _ in keep)
    return out, total


def _split_x(item: Item, cap_boxes: list[Box]) -> list[Item]:
    """把一个主体按左右并排的题注切成多个元素，切线取相邻题注之间的中点。"""
    order = sorted(range(len(cap_boxes)), key=lambda i: cap_boxes[i][0])
    x0, y0, x1, y1 = item["bbox"]
    cuts = [x0]
    for a, b in zip(order, order[1:], strict=False):
        cuts.append(round((cap_boxes[a][2] + cap_boxes[b][0]) / 2))
    cuts.append(x1)
    parts = []
    for k in range(len(order)):
        part = copy.deepcopy(item)
        part["bbox"] = [cuts[k], y0, cuts[k + 1], y1]
        parts.append(part)
    return parts


def fix_by_layout(content_list: list[Item], layout: dict[str, Any] | None) -> list[Item]:
    pages = _pages_to_fix(content_list)
    if not layout or not pages:
        return content_list
    pdf_info = layout.get("pdf_info") or []
    out = [copy.deepcopy(it) for it in content_list]
    replace: dict[int, list[Item]] = {}
    for page in pages:
        if page >= len(pdf_info):
            continue
        info = pdf_info[page]
        size = info.get("page_size")
        if not size:
            continue
        idx = [
            i
            for i, it in enumerate(out)
            if it.get("page_idx") == page and it.get("type") in _VISUAL
        ]
        # 题注文本以 content_list 为准（内联公式已处理好），坐标取 layout 里编号相同的那条
        texts = {_formal(c): c for i in idx for c in _formal_caps(out[i])}
        bodies: list[tuple[str, Box]] = []
        body_item: list[int | None] = []
        caps: list[tuple[str, Box]] = []
        cap_text: list[str] = []
        for blk in info.get("para_blocks", []):
            for sub in blk.get("blocks", []):
                t = sub.get("type", "")
                box = _norm(sub["bbox"], size)
                if t.endswith("_body") and blk.get("type") in _VISUAL:
                    hit = next(
                        (
                            i
                            for i in idx
                            if all(
                                abs(a - b) <= _BOX_MATCH
                                for a, b in zip(out[i]["bbox"], box, strict=False)
                            )
                        ),
                        None,
                    )
                    bodies.append((_VISUAL[blk["type"]], box))
                    body_item.append(hit)
                elif t.endswith("_caption"):
                    key = _formal(_span_text(sub))
                    if key and key in texts and texts[key] not in cap_text:
                        caps.append((key[0], box))
                        cap_text.append(texts[key])
        if not caps or None in body_item:
            continue  # 坐标和 content_list 对不上，交给顺序兜底
        below = _assign(caps, bodies, "below")
        above = _assign(caps, bodies, "above")
        assigned, _ = max((below, above), key=lambda r: (sum(len(v) for v in r[0].values()), -r[1]))
        placed = {ci for v in assigned.values() for ci in v}
        for i in idx:  # 先清掉配上了的题注，没配上的留在原处
            _set_formal(
                out[i],
                [c for c in _formal_caps(out[i]) if c not in {cap_text[ci] for ci in placed}],
            )
        for bi, cis in assigned.items():
            item = out[body_item[bi]]  # type: ignore[index]
            if len(cis) == 1:
                _set_formal(item, [cap_text[cis[0]], *_formal_caps(item)])
                continue
            boxes = [caps[ci][1] for ci in cis]
            parts = _split_x(item, boxes)
            for part, ci in zip(parts, sorted(cis, key=lambda c: caps[c][1][0]), strict=False):
                _set_formal(part, [cap_text[ci]])
            replace[body_item[bi]] = parts  # type: ignore[index]
    result: list[Item] = []
    for i, it in enumerate(out):
        result.extend(replace.get(i, [it]))
    return result


# --------------------------------------------------------------------------- #
# 2. 顺序兜底
# --------------------------------------------------------------------------- #


def fix_by_order(content_list: list[Item]) -> list[Item]:
    pages = _pages_to_fix(content_list)
    if not pages:
        return content_list
    out = [copy.deepcopy(it) for it in content_list]
    vis = [i for i, it in enumerate(out) if it.get("type") in _VISUAL]
    for n, i in enumerate(vis):
        item = out[i]
        caps = _formal_caps(item)
        if len(caps) < 2:
            continue
        page = item.get("page_idx")
        own = _VISUAL[item["type"]]
        keep = [c for c in caps if _formal(c)[0] == own][-1:]  # type: ignore[index]
        spare = [c for c in caps if c not in keep]
        # 同页、同类、没有正式题注的元素；前面的优先，从近到远
        before = [j for j in reversed(vis[:n]) if out[j].get("page_idx") == page]
        after = [j for j in vis[n + 1 :] if out[j].get("page_idx") == page]
        for c in reversed(spare):
            kind = _formal(c)[0]  # type: ignore[index]
            target = next(
                (
                    j
                    for j in [*before, *after]
                    if _VISUAL[out[j]["type"]] == kind and not _formal_caps(out[j])
                ),
                None,
            )
            if target is None:
                keep.insert(0, c)
            else:
                _set_formal(out[target], [c])
        _set_formal(item, keep)
    return out


def fix_captions(content_list: list[Item], layout: dict[str, Any] | None = None) -> list[Item]:
    return fix_by_order(fix_by_layout(content_list, layout))
