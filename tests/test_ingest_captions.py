"""题注还原：坐标配对与顺序兜底。坐标取自评测语料的真实 MinerU 输出。"""

from core.ingest.captions import fix_by_layout, fix_by_order, fix_captions


def _norm(box, size):
    w, h = size
    return [
        round(box[0] * 1000 / w),
        round(box[1] * 1000 / h),
        round(box[2] * 1000 / w),
        round(box[3] * 1000 / h),
    ]


def _page(size, page, elems):
    """elems: [(类型, 主体框, [(题注, 题注框)])]，框用 layout.json 的 PDF 坐标。
    content_list 里题注全部挂在 MinerU 实际挂的元素上，由 mineru 字段指定。"""
    cl, blocks = [], []
    for kind, body, caps, mineru_caps in elems:
        cl.append(
            {
                "type": kind,
                "page_idx": page,
                "bbox": _norm(body, size),
                f"{kind}_caption": mineru_caps,
            }
        )
        subs = [{"type": f"{kind}_body", "bbox": body}]
        subs += [
            {"type": f"{kind}_caption", "bbox": cb, "lines": [{"spans": [{"content": text}]}]}
            for text, cb in caps
        ]
        blocks.append({"type": kind, "bbox": body, "blocks": subs})
    pdf_info = [{"page_size": size, "para_blocks": []} for _ in range(page)]
    pdf_info.append({"page_size": size, "para_blocks": blocks})
    return cl, {"pdf_info": pdf_info}


def _caps(cl):
    return [it[f"{it['type']}_caption"] for it in cl]


F8 = "Figure 8: When encoder-decoder models ..."
F9 = "Figure 9: Query-aware contextualization ..."


def test_group_caption_returned_to_top_row():
    # LostInTheMiddle 第 8 页：顶部三个子图没有题注，Figure 8 的题注挂在左栏的 Figure 9 上
    size = [595, 841]
    cl, layout = _page(
        size,
        7,
        [
            ("chart", [71, 61, 225, 178], [], []),
            ("chart", [224, 61, 376, 178], [], []),
            ("chart", [376, 61, 524, 177], [], []),
            (
                "chart",
                [84, 300, 277, 478],
                [(F8, [68, 209, 528, 282]), (F9, [68, 492, 292, 577])],
                [F8, F9],
            ),
        ],
    )
    assert _caps(fix_by_layout(cl, layout)) == [[], [], [F8], [F9]]


def test_captions_below_tables_realigned():
    # ResNet 第 6 页：题注在表下方，MinerU 按「在上方」配对，整体错位一格
    t3, t4, t5 = "Table 3. Error rates", "Table 4. Error rates", "Table 5. Error rates"
    cl, layout = _page(
        [612, 792],
        5,
        [
            ("table", [88, 72, 248, 208], [], []),
            (
                "table",
                [57, 253, 278, 388],
                [(t3, [46, 212, 288, 247]), (t4, [47, 393, 287, 415])],
                [t3, t4],
            ),
            ("table", [58, 423, 276, 511], [(t5, [46, 516, 288, 539])], [t5]),
        ],
    )
    assert _caps(fix_by_layout(cl, layout)) == [[t3], [t4], [t5]]


def test_captions_above_side_by_side_tables():
    # RAG 第 6 页：两张并排的表，题注在上方，都挂在左边那张上
    t1, t2 = "Table 1: Open-Domain QA", "Table 2: Generation"
    cl, layout = _page(
        [612, 792],
        5,
        [
            (
                "table",
                [108, 126, 300, 213],
                [(t1, [105, 77, 303, 122]), (t2, [307, 77, 506, 122])],
                [t1, t2],
            ),
            ("table", [310, 134, 502, 212], [], []),
        ],
    )
    assert _caps(fix_by_layout(cl, layout)) == [[t1], [t2]]


def test_two_figures_detected_as_one_are_split():
    # LostInTheMiddle 第 4 页：并排的 Figure 3、Figure 4 被识别成一张图，三条题注都挂在它上面
    f2, f3, f4 = "Figure 2: Example", "Figure 3: Position", "Figure 4: Length"
    cl, layout = _page(
        [595, 841],
        3,
        [
            ("image", [95, 63, 501, 223], [], []),
            (
                "image",
                [81, 282, 514, 428],
                [(f2, [68, 244, 527, 269]), (f3, [68, 426, 293, 488]), (f4, [303, 444, 527, 505])],
                [f2, f3, f4],
            ),
        ],
    )
    out = fix_by_layout(cl, layout)
    assert _caps(out) == [[f2], [f3], [f4]]
    left, right = out[1]["bbox"], out[2]["bbox"]
    assert left[0] == cl[1]["bbox"][0] and right[2] == cl[1]["bbox"][2] and left[2] == right[0]


def test_order_fallback_without_layout():
    cl = [
        {"type": "table", "page_idx": 5, "bbox": [0, 0, 1, 1], "table_caption": []},
        {
            "type": "table",
            "page_idx": 5,
            "bbox": [0, 2, 1, 3],
            "table_caption": ["Table 3. a", "Table 4. b"],
        },
        {
            "type": "image",
            "page_idx": 5,
            "bbox": [0, 4, 1, 5],
            "image_caption": ["Figure 5. c", "(a) sub"],
        },
    ]
    assert _caps(fix_captions(cl)) == [["Table 3. a"], ["Table 4. b"], ["Figure 5. c", "(a) sub"]]


def test_untouched_pages_are_left_alone():
    cl = [{"type": "table", "page_idx": 0, "bbox": [0, 0, 1, 1], "table_caption": ["Table 1: x"]}]
    assert fix_by_order(cl) is cl and fix_by_layout(cl, {"pdf_info": []}) is cl
