"""最终配置 `eval/configs/final.yaml` 的读取（第 10 天 10.2）。

core 不读文件（`PipelineConfig.from_dict` 只收字典），读 YAML 在 eval 这一层。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from core.llm.catalog import cheap_id
from core.retrieval.pipeline import PipelineConfig
from eval.common.paths import EVAL_DIR

FINAL = EVAL_DIR / "configs" / "final.yaml"


def load_raw(path: Path = FINAL) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(path.read_text("utf-8"))
    return data


def load_final(path: Path = FINAL, **kw: Any) -> PipelineConfig:
    """检索配置；问题理解、翻译用小模型（与线上 container.py 一致），可用 kw 覆盖。"""
    small = {"translate_model": cheap_id(), "understand_model": cheap_id()}
    return PipelineConfig.from_dict({**load_raw(path)["retrieval"], **small, **kw})
