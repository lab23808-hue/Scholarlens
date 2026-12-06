"""冻结问题理解：所有评测脚本共用同一份问题理解输出。

为什么：deepseek-chat 在 temperature=0 下输出仍不完全确定，子查询措辞的小变化能让单题
原文召回在 0.33–1.00 之间跳（12-03 实测检索召回噪声约 ±0.07）。各脚本原来各自缓存，
同一道题在检索消融和端到端里拿到的问题理解不同，配置间的差距被噪声淹没。

做法：只拦截问题理解那一次调用（按提示词开头识别），键为提示词全文的哈希，
存 `eval/reports/understand/frozen.json`；其余调用（翻译、生成、判分）原样转给内层。
首次遇到的提示词照常调用内层（内层通常带缓存，所以会沿用之前那次运行的结果）并写入。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from core.retrieval.understand import UNDERSTAND_PROMPT
from eval.common.paths import EVAL_DIR
from eval.retrieval.retrieval_eval import _key, load_cache, save_cache

ROOT = EVAL_DIR
FROZEN = Path(os.environ.get("SL_EVAL_FROZEN", ROOT / "reports" / "understand" / "frozen.json"))
_MARK = UNDERSTAND_PROMPT.split("\n", 1)[0]


class FrozenUnderstandingLLM:
    def __init__(self, inner: Any, path: Path = FROZEN) -> None:
        self._inner = inner
        self._path = path
        self._data: dict[str, str] = load_cache(path)
        self.hits = 0
        self.misses = 0

    async def complete(
        self,
        prompt: str,
        *,
        model: str | None = None,
        system: str | None = None,
        temperature: float | None = None,
    ) -> str:
        if not prompt.startswith(_MARK):
            return str(
                await self._inner.complete(
                    prompt, model=model, system=system, temperature=temperature
                )
            )
        k = _key(prompt)
        if k in self._data:
            self.hits += 1
            return self._data[k]
        self.misses += 1
        out = str(
            await self._inner.complete(prompt, model=model, system=system, temperature=temperature)
        )
        if out.strip():
            self._data[k] = out
            self._path.parent.mkdir(parents=True, exist_ok=True)
            save_cache(self._path, self._data)
        return out

    def __getattr__(self, name: str) -> Any:  # token_counter 等其余属性转给内层
        return getattr(self._inner, name)
