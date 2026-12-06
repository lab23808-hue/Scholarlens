from eval.e2e.judge_calib import CITE_LABELS, _kappa, _section


def test_kappa_perfect_and_chance():
    assert _kappa([("a", "a"), ("b", "b")], ("a", "b")) == 1.0
    # 判官全判 a、人工一半 a 一半 b：一致率 0.5，κ = 0
    assert _kappa([("a", "a"), ("b", "a")], ("a", "b")) == 0.0


def test_section_reports_disagreement_and_direction():
    items = [
        {"id": "1", "judge": "supported", "claim": "x"},
        {"id": "2", "judge": "supported", "claim": "y"},
        {"id": "3", "judge": "unsupported", "claim": "z"},
    ]
    human = {
        "1": {"label": "supported"},
        "2": {"label": "unsupported", "note": "数字不对"},
        "3": {"label": "unsupported"},
    }
    text = "\n".join(_section("A", items, human, CITE_LABELS))
    assert "3 条已判" in text
    assert "判官比人工宽 1 条、严 0 条" in text
    assert "数字不对" in text
