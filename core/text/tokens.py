"""粗略 token 估算，切分决策和预算控制用。"""

from __future__ import annotations


def estimate_tokens(text: str) -> int:
    """中文按字符、英文按约 4 字符 / token。"""
    ascii_chars = sum(1 for c in text if c.isascii())
    cjk_chars = len(text) - ascii_chars
    return cjk_chars + ascii_chars // 4
