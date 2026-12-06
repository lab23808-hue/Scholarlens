"""评测目录常量。脚本分散在 eval 的各个子包里，数据目录统一以 eval/ 为根。"""

from __future__ import annotations

from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent.parent  # eval/
PROJECT_DIR = EVAL_DIR.parent  # 仓库根目录
