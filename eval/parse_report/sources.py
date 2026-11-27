"""报告的数据来源：评测语料（本地存档）或后端上传的论文（RustFS 存档）。

两种来源都整理成同一个 PaperSource，后面的报告生成不关心数据从哪来。
后端上传论文时会把这些对象存进 RustFS（apps/api/routers/ingest.py）：
    pdf/<paper_id>.pdf          PDF 原件
    raw/<paper_id>/mineru.zip   MinerU 原始压缩包
    ir/<paper_id>.json          入库时用的 PaperIR
"""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.adapters.mineru_cloud import content_list_to_paper_ir
from core.ingest.schema import PaperIR

EVAL_DIR = Path(__file__).resolve().parent.parent
CORPUS = EVAL_DIR / "corpus"
PROJECT = EVAL_DIR.parent


@dataclass
class PaperSource:
    paper_id: str
    short: str  # 报告里显示的简称
    origin: str  # 来源说明，如 "arXiv 2309.00071" / "后端上传"
    role: str  # core / distractor / uploaded
    pdf: bytes
    raw_zip: zipfile.ZipFile
    content_list: list[dict[str, Any]]
    paper: PaperIR


def _content_list(z: zipfile.ZipFile) -> list[dict[str, Any]]:
    name = next(n for n in z.namelist() if n.endswith("_content_list.json"))
    data: list[dict[str, Any]] = json.loads(z.read(name))
    return data


def from_corpus(only: str | None = None) -> Iterator[PaperSource]:
    """评测语料：eval/corpus/manifest.json 里的论文，读本地存档。

    only 是 papers.yaml 里的 short 名。
    """
    for m in json.loads((CORPUS / "manifest.json").read_text("utf-8")):
        if only and m["short"].lower() != only.lower():
            continue
        pid = m["paper_id"]
        z = zipfile.ZipFile(io.BytesIO((CORPUS / "raw" / f"{pid}.zip").read_bytes()))
        yield PaperSource(
            paper_id=pid,
            short=m["short"],
            origin=f"arXiv {m['arxiv_id']}",
            role=m.get("role", ""),
            pdf=(PROJECT / m["pdf"]).read_bytes(),
            raw_zip=z,
            content_list=_content_list(z),
            paper=PaperIR.model_validate_json((CORPUS / "ir" / f"{pid}.json").read_text("utf-8")),
        )


async def from_store(
    blob: Any, only: str | None = None, *, rebuild: bool = False
) -> AsyncIterator[PaperSource]:
    """后端上传的论文：从对象存储里找出所有有 MinerU 存档的论文。

    rebuild=False 时展示入库时实际使用的 PaperIR；rebuild=True 时用当前代码从存档重新映射，
    用来检查改过的清洗/映射规则在已上传论文上的效果。
    """
    keys = await blob.list_keys("raw/")
    pids = sorted({k.split("/")[1] for k in keys if k.endswith("/mineru.zip")})
    for pid in pids:
        if only and pid != only:
            continue
        z = zipfile.ZipFile(io.BytesIO(await blob.get(f"raw/{pid}/mineru.zip")))
        content_list = _content_list(z)
        if not rebuild and await blob.exists(f"ir/{pid}.json"):
            paper = PaperIR.model_validate_json(await blob.get(f"ir/{pid}.json"))
        else:
            paper = content_list_to_paper_ir(content_list, paper_id=pid)
        yield PaperSource(
            paper_id=pid,
            short=paper.title[:40] or pid,
            origin="后端上传",
            role="uploaded",
            pdf=await blob.get(f"pdf/{pid}.pdf"),
            raw_zip=z,
            content_list=content_list,
            paper=paper,
        )
