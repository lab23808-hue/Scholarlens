"""粗略 token 估算，切分决策和预算控制用。"""

from __future__ import annotations


def estimate_tokens(text: str) -> int:
    """中文按字符、英文按约 4 字符 / token。"""
    ascii_chars = sum(1 for c in text if c.isascii())
    cjk_chars = len(text) - ascii_chars
    return cjk_chars + ascii_chars // 4


# 生成模型（Opus）实际分词 ÷ estimate_tokens 的比值。第 10 天按网关返回的实际输入 token 标定：
# 93 次问答中位数 1.54（p10 1.32，p90 1.91；数值表格偏高、综述偏低）。litellm 不认识
# 这个模型的分词器（同一 prompt 计 3940，实际 5709），本地没有准确的分词器，所以用校准系数。
GEN_TOKEN_RATIO = 1.55


def generation_tokens(text: str) -> int:
    """按生成模型的真实 token 估计（上下文预算用）：估算 × 校准系数。单次误差约 ±25%。"""
    return int(estimate_tokens(text) * GEN_TOKEN_RATIO + 0.5)
