"""评测端的 LLM 判官：调用 core.ingest.judge，按论文缓存结果。

判断逻辑和判定标准在 core（离线入库解析后也直接用）；这里只负责缓存，避免重复花钱。
缓存记录判官版本，版本变了（改了提示词或维度）自动重跑。
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from core.ingest.judge import JUDGE_VERSION
from core.ingest.judge import judge_paper as _judge
from core.ingest.judge import summarize as summarize
from core.ingest.quality import pdf_page_texts
from eval.parse_report.sources import PaperSource


async def judge_paper(
    src: PaperSource,
    llm: Any,
    *,
    model: str,
    cache_dir: Path,
    concurrency: int = 8,
    force: bool = False,
) -> list[dict[str, Any]]:
    cache = cache_dir / f"{src.paper_id}.json"
    # 有缓存时只重跑上次调用失败的页（如限流、余额不足）
    cached = {} if force else await asyncio.to_thread(_load_cache, cache)
    keep = {k: v for k, v in cached.items() if v["overall"] != "error"}
    if cached and len(keep) == len(cached):
        return [cached[k] for k in sorted(cached)]
    pages = await _judge(
        src.paper,
        pdf_page_texts(src.pdf),
        llm,
        model=model,
        concurrency=concurrency,
        skip_pages=keep,
    )
    await asyncio.to_thread(_save_cache, cache, src.paper_id, model, pages)
    return pages


def _load_cache(cache: Path) -> dict[int, dict[str, Any]]:
    if not cache.exists():
        return {}
    body = json.loads(cache.read_text("utf-8"))
    if body.get("version") != JUDGE_VERSION:
        return {}
    return {p["page"]: p for p in body["pages"]}


def _save_cache(cache: Path, paper_id: str, model: str, pages: list[dict[str, Any]]) -> None:
    cache.parent.mkdir(parents=True, exist_ok=True)
    body = {"paper_id": paper_id, "model": model, "version": JUDGE_VERSION, "pages": pages}
    cache.write_text(json.dumps(body, ensure_ascii=False, indent=1), "utf-8", newline="\n")
