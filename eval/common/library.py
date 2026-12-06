"""评测语料的论文库信息：paper_id ↔ 简称，以及路由识别论文用的别名表。"""

from __future__ import annotations

import asyncio
import sys
from typing import Any

from eval.corpus_tools.corpus_cli import COLLECTION, load_ir, load_manifest


def short_names() -> dict[str, str]:
    """paper_id → 语料清单里的简称（PI、YaRN……）。"""
    return {e["paper_id"]: e["short"] for e in load_manifest() if e.get("paper_id")}


async def _card_aliases() -> dict[str, list[str]]:
    """Postgres papers 表里论文卡片抽出的别名；连不上时返回空。"""
    try:
        from core.adapters.postgres_docs import PostgresPaperRegistry

        metas = await asyncio.wait_for(PostgresPaperRegistry().list(COLLECTION), timeout=10)
    except Exception as exc:  # noqa: BLE001
        print(f"[提示] 读取论文卡片别名失败，只用简称和标题：{exc}", file=sys.stderr)
        return {}
    return {m.paper_id: list(m.aliases) for m in metas}


def load_aliases(card_aliases: dict[str, list[str]] | None = None) -> dict[str, list[str]]:
    """paper_id → [简称, 标题, 论文卡片别名...]（去重）。卡片别名去掉基座模型名。"""
    from core.index.paper_card import clean_aliases

    out: dict[str, list[str]] = {}
    for pid, short in short_names().items():
        cards = clean_aliases([str(a) for a in (card_aliases or {}).get(pid, [])])
        names: list[Any] = [short, load_ir(pid).title, *cards]
        out[pid] = list(dict.fromkeys(str(n).strip() for n in names if n and str(n).strip()))
    return out


def fetch_aliases() -> dict[str, list[str]]:
    """同步入口：读论文卡片别名（Windows 上 psycopg 异步需要 SelectorEventLoop）。"""
    if sys.platform == "win32":
        cards = asyncio.run(_card_aliases(), loop_factory=asyncio.SelectorEventLoop)
    else:
        cards = asyncio.run(_card_aliases())
    return load_aliases(cards)
