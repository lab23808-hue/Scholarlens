"""多子图合并（解析基准线的一部分）。

MinerU 会把一张由多个子图组成的 Figure 拆成几个独立的图元素，只有最后一个带题注
（评测语料里 87 张无题注的图中有 67 张属于这种情况）。这里把它们合并回一个图元素：
共用题注和编号，坐标框和截图保留全部子图，子图小标题 "(a) ..." 收进 sub_captions。

合并条件（全部满足才合并，避免把无关的图并到一起）：
- 同一页、在阅读顺序上相邻（中间没有正文等其他块）；
- 垂直方向有重叠，或上下间距不超过 MAX_VERTICAL_GAP（坐标按 0–1000 归一化）；
- 候选图旁边同一高度没有正文（双栏里一栏是图、另一栏是正文时，它是独立的图）；
- 一组里恰好有一个带正式编号（Figure N）的图，其余的没有编号。

另外处理一种情况：MinerU 有时把题注识别成一段普通正文，紧跟在图后面
（"Figure 5: Comparison ..."）。这段正文会被当成前面这组图的题注。
"""

from __future__ import annotations

import re

from core.ingest.schema import BBox, Block

MAX_VERTICAL_GAP = 160
_SUB_CAPTION = re.compile(r"^\s*\(?[a-z]\)\s*")
_FIGURE_CAPTION = re.compile(r"^\s*(?:Figure|FIGURE|Fig\.)\s*(\d+)\s*[:.]")


def _box(b: Block) -> BBox | None:
    return b.bboxes[0] if b.bboxes else None


def _near(a: Block, b: Block) -> bool:
    ba, bb = _box(a), _box(b)
    if ba is None or bb is None or ba.page != bb.page:
        return False
    # 子图可能并排，也可能上下排列；用 a 的全部框（合并后可能有多个）与 b 比较
    for x in a.bboxes:
        if x.page != bb.page:
            continue
        if min(x.y1, bb.y1) >= max(x.y0, bb.y0):
            return True
        if max(x.y0, bb.y0) - min(x.y1, bb.y1) <= MAX_VERTICAL_GAP:
            return True
    return False


def _subs_of(b: Block, *, is_main: bool) -> list[str]:
    own = list(b.sub_captions)
    if not is_main and b.caption and _SUB_CAPTION.match(b.caption):
        own.append(b.caption)
    return own


def _merge(group: list[Block]) -> Block:
    main = next(b for b in group if b.label)
    subs = [b for b in group if b is not main]
    merged = main.model_copy(deep=True)
    merged.bboxes = [bb for b in group for bb in b.bboxes]
    merged.img_paths = [p for b in group for p in b.img_paths]
    merged.sub_captions = [c for b in group for c in _subs_of(b, is_main=b is main)]
    extra = [b.content for b in subs if b.content]
    if extra:
        merged.content = "\n".join([*extra, merged.content]).strip()
    return merged


def _caption_from_text(run: list[Block], nxt: Block) -> Block | None:
    """图后面紧跟的 "Figure N: ..." 正文段，转成一个只有题注的图元素，用作这组图的编号图。"""
    m = _FIGURE_CAPTION.match(nxt.content)
    if nxt.type != "text" or not m or any(b.label for b in run) or not _near(run[-1], nxt):
        return None
    return Block(
        id=nxt.id,
        type="figure",
        content="",
        bboxes=nxt.bboxes,
        section_path=nxt.section_path,
        caption=nxt.content,
        label=f"Figure {m.group(1)}",
        label_no=int(m.group(1)),
    )


def _x_span(run: list[Block]) -> tuple[float, float]:
    boxes = [bb for b in run for bb in b.bboxes]
    return min(bb.x0 for bb in boxes), max(bb.x1 for bb in boxes)


def _text_beside(run: list[Block], cand: Block, texts: list[Block]) -> bool:
    """候选图旁边同一高度有正文，且这段正文落在这组图的横向范围内：
    说明候选图在双栏的一栏里、另一栏是正文，它不是上面那组图的子图。"""
    cb = _box(cand)
    if cb is None:
        return False
    x0, x1 = _x_span(run)
    for t in texts:
        tb = _box(t)
        if tb is None or tb.page != cb.page:
            continue
        v_overlap = min(tb.y1, cb.y1) - max(tb.y0, cb.y0)
        beside = tb.x1 <= cb.x0 or tb.x0 >= cb.x1
        if v_overlap > 10 and beside and min(tb.x1, x1) > max(tb.x0, x0):
            return True
    return False


def _inside_figure(t: Block, figures: list[Block]) -> bool:
    tb = _box(t)
    return tb is not None and any(
        fb.page == tb.page
        and fb.x0 - 2 <= tb.x0
        and tb.x1 <= fb.x1 + 2
        and fb.y0 - 2 <= tb.y0
        and tb.y1 <= fb.y1 + 2
        for f in figures
        for fb in f.bboxes
    )


def group_subfigures(blocks: list[Block]) -> list[Block]:
    """把相邻的子图并入带编号的那张图。返回新的块列表，合并后的图放在这组第一个子图的位置。"""
    figures = [b for b in blocks if b.type == "figure"]
    # 图里的图例、坐标轴文字被 MinerU 当成题注、再还回正文流时，坐标就是图本身，不算旁边的正文
    texts = [b for b in blocks if b.type == "text" and not _inside_figure(b, figures)]
    out: list[Block] = []
    i = 0
    while i < len(blocks):
        b = blocks[i]
        if b.type != "figure":
            out.append(b)
            i += 1
            continue
        run = [b]
        inner: list[Block] = []  # 夹在子图之间、坐标落在下一张子图内部的图例文字
        j = i + 1
        while j < len(blocks):
            k = j
            legend: list[Block] = []
            while (
                k + 1 < len(blocks)
                and blocks[k].type == "text"
                and blocks[k + 1].type == "figure"
                and _inside_figure(blocks[k], [blocks[k + 1]])
            ):
                legend.append(blocks[k])
                k += 1
            nxt = blocks[k]
            if not (
                nxt.type == "figure" and _near(run[-1], nxt) and not _text_beside(run, nxt, texts)
            ):
                break
            run.append(nxt)
            inner.extend(legend)
            j = k + 1
        if j < len(blocks):
            cap = _caption_from_text(run, blocks[j])
            if cap is not None:
                run.append(cap)
                j += 1
        out.extend(_split_run(run))
        out.extend(inner)
        i = j
    return out


def _split_run(run: list[Block]) -> list[Block]:
    """一串相邻的图里可能有多张带编号的图（如 Figure 3、Figure 4 并排），按编号切成多组。"""
    labeled = [k for k, b in enumerate(run) if b.label]
    if not labeled or len(run) == 1:
        return run
    groups: list[list[Block]] = []
    start = 0
    for n, k in enumerate(labeled):
        # MinerU 习惯把题注放在最后一张子图上，所以编号图之前的无编号图属于这一组；
        # 只有最后一组才把尾部的无编号图也收进来
        end = k + 1 if n + 1 < len(labeled) else len(run)
        groups.append(run[start:end])
        start = end
    return [_merge(g) if len(g) > 1 else g[0] for g in groups]
