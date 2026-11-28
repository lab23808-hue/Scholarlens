"""MinerU 云解析 adapter：调用 mineru.net 的精准解析 API，输出 PaperIR。

实现 core.ports.Parser，无需本地 GPU。流程（官方文档 https://mineru.net/apiManage/docs）：
  1. POST /api/v4/file-urls/batch            申请上传链接，得到 batch_id
  2. PUT  <上传链接>                          上传 PDF（不能带 Content-Type，否则签名失效）
  3. GET  /api/v4/extract-results/batch/{id}  轮询直到 state=done
  4. 下载 full_zip_url，读取其中的 *_content_list.json

映射逻辑 `content_list_to_paper_ir` 是纯函数，用真实返回样本做了单测
（tests/fixtures/mineru_content_list_sample.json）。

坐标约定：MinerU 返回的 bbox 已按页面尺寸归一化到 0–1000，这里原样保留；
前端高亮时按「渲染页宽高 / 1000」缩放。页码转成从 1 开始。

Token 从环境变量 SL_MINERU_API_TOKEN 读取（写在 .env 里，不进仓库）。
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import re
import zipfile
from typing import Any

from core.config import settings
from core.ingest.captions import fix_by_order, fix_captions
from core.ingest.clean import (
    clean_table_html,
    clean_text,
    clean_title,
    compact_latex,
    is_useful_footnote,
)
from core.ingest.figures import group_subfigures
from core.ingest.schema import BBox, Block, PaperIR, Reference

# 不进入正文的版面元素（页脚注单独处理：有信息量的保留为正文）
_SKIP_TYPES = {"page_number", "aside_text", "header", "footer"}
# 章节编号：'2' / '2.1' / '3.2.1'，也兼容附录 'A' / 'A.1'
_SECTION_NO = re.compile(r"^((?:\d+|[A-Z])(?:\.\d+)*)\.?\s+\S")
_YEAR = re.compile(r"\b(19|20)\d{2}\b")
_ARXIV_STAMP = re.compile(r"arXiv:\S+.*?\b((?:19|20)\d{2})\b")
# 题注开头的编号。MinerU 的 caption 列表里可能混进正文段落，只有以编号开头的项才是题注
_CAPTION_LABEL = {
    "table": re.compile(r"^\s*(?:Table|TABLE|Tab\.)\s*([A-Z]?\d+)|^\s*表\s*([A-Z]?\d+)"),
    "figure": re.compile(r"^\s*(?:Figure|FIGURE|Fig\.)\s*([A-Z]?\d+)|^\s*图\s*([A-Z]?\d+)"),
}
_LABEL_PREFIX = {"table": "Table", "figure": "Figure"}
_EQ_TAG = re.compile(r"\\tag\s*\{\s*(\d+)\s*\}")
# 没有编号但足够短的单项 caption 仍按题注处理；更长的视为误混入的正文
_MAX_UNLABELED_CAPTION = 300
# 子图小标题："(a) RoPE"、"a) ..."
_SUB_CAPTION = re.compile(r"^\s*\(?[a-z]\)\s*")


class MinerUError(RuntimeError):
    """MinerU 云 API 返回失败或超时。"""


# --------------------------------------------------------------------------- #
# 纯映射：content_list.json → PaperIR
# --------------------------------------------------------------------------- #


def _bbox(item: dict[str, Any]) -> list[BBox]:
    box = item.get("bbox")
    if not box or len(box) != 4:
        return []
    return [BBox(page=item.get("page_idx", 0) + 1, x0=box[0], y0=box[1], x1=box[2], y1=box[3])]


def _join(parts: list[str] | None) -> str:
    return " ".join(p.strip() for p in (parts or []) if p and p.strip())


def _section_depth(heading: str) -> int:
    """按编号推断层级：'2 METHOD' → 1，'2.1 BACKGROUND' → 2；无编号视为顶层。"""
    m = _SECTION_NO.match(heading)
    return m.group(1).count(".") + 1 if m else 1


def _strip_latex_fence(text: str) -> str:
    return text.strip().removeprefix("$$").removesuffix("$$").strip()


def _reference(index: int, raw: str) -> Reference:
    years = [m.group(0) for m in _YEAR.finditer(raw)]
    year = int(years[-1]) if years else None  # 引文里最后出现的年份通常是发表年
    return Reference(key=f"ref{index}", raw=raw.strip(), year=year)


def split_caption(
    items: list[str] | None, kind: str
) -> tuple[str, str | None, int | None, list[str], list[str]]:
    """把 MinerU 的 caption 列表拆成 (题注, 编号, 编号数字, 误混入的正文段落, 子图小标题)。

    真实样本里 table_caption 的第一项是一整段正文（"In Table 3 we report ..."），
    第二项才是 "Table 1: ..."。以编号开头的项是题注；"(c) ..." 这类子图小标题单独返回；
    其余项还给正文流。
    """
    parts = [p.strip() for p in (items or []) if p and p.strip()]
    pattern = _CAPTION_LABEL[kind]
    captions: list[str] = []
    leftovers: list[str] = []
    subs: list[str] = []
    label: str | None = None
    label_no: int | None = None
    for p in parts:
        m = pattern.match(p)
        # "Table 2, Table 3, and ..." / "Table 7 lists ..." 是正文在引用表，不是题注
        rest = p[m.end() :].lstrip() if m else ""
        if m and (rest.startswith((",", "-")) or rest[:1].islower()):
            m = None
        if m:
            captions.append(p)
            if label is None:
                num = m.group(1) or m.group(2)
                label = f"{_LABEL_PREFIX[kind]} {num}"
                label_no = int(num) if num.isdigit() else None
        elif kind == "figure" and _SUB_CAPTION.match(p) and len(p) <= _MAX_UNLABELED_CAPTION:
            subs.append(p)
        else:
            leftovers.append(p)
    if (
        not captions
        and not subs
        and len(leftovers) == 1
        and len(leftovers[0]) <= _MAX_UNLABELED_CAPTION
    ):
        captions, leftovers = leftovers, []
    return " ".join(captions), label, label_no, leftovers, subs


def content_list_to_paper_ir(
    content_list: list[dict[str, Any]], *, paper_id: str, source_hint: str | None = None
) -> PaperIR:
    """把 MinerU 的 content_list 归一化为 PaperIR。

    - 标题：第一个 text_level == 1 的块
    - 章节路径：由章节标题的编号维护一个层级栈
    - 摘要：'ABSTRACT' 标题下的正文
    - 作者：标题与第一个章节标题之间的文本行（原样保留，不强行拆分人名）
    """
    title = ""
    authors: list[str] = []
    abstract_parts: list[str] = []
    year: int | None = None
    blocks: list[Block] = []
    references: list[Reference] = []

    section_stack: list[str] = []
    seen_title = False
    seen_heading = False
    in_abstract = False

    def add_block(
        kind: str,
        content: str,
        item: dict[str, Any],
        caption: str | None = None,
        *,
        label: str | None = None,
        label_no: int | None = None,
        keep_empty: bool = False,
    ) -> None:
        if not content.strip() and not keep_empty:
            return
        img = item.get("img_path")
        blocks.append(
            Block(
                id=f"{paper_id}:b{len(blocks)}",
                type=kind,  # type: ignore[arg-type]
                content=content.strip(),
                bboxes=_bbox(item),
                section_path=list(section_stack),
                caption=caption or None,
                label=label,
                label_no=label_no,
                img_paths=[img] if img else [],
            )
        )

    def with_footnotes(caption: str, item: dict[str, Any], key: str) -> str:
        notes = [clean_text(n) for n in item.get(key) or [] if n and is_useful_footnote(n)]
        return " ".join([caption, *(f"注：{n}" for n in notes)]).strip()

    for item in fix_by_order(content_list):
        kind = item.get("type", "")

        if kind == "aside_text":
            m = _ARXIV_STAMP.search(item.get("text", ""))
            if m and year is None:
                year = int(m.group(1))
            continue
        if kind in _SKIP_TYPES:
            continue

        if kind == "page_footnote":
            raw = item.get("text", "")
            if is_useful_footnote(raw):
                add_block("text", clean_text(raw), item)
            continue

        if kind == "ref_text":
            references.append(_reference(len(references), clean_text(item.get("text", ""))))
            continue

        if kind == "text":
            text = clean_text(item.get("text", ""))
            if not text:
                continue
            level = item.get("text_level")
            if level == 1 and not seen_title:
                title, seen_title = text, True
                continue
            if level:  # 章节标题
                seen_heading = True
                in_abstract = text.lower() == "abstract"
                if not in_abstract:
                    depth = _section_depth(text)
                    del section_stack[depth - 1 :]
                    section_stack.append(text)
                continue
            if seen_title and not seen_heading:
                authors.append(text)  # 标题之后、首个章节之前：作者 / 单位 / 邮箱
                continue
            if in_abstract:
                abstract_parts.append(text)
                continue
            add_block("text", text, item)

        elif kind == "equation":
            latex = compact_latex(_strip_latex_fence(item.get("text", "")))
            tag = _EQ_TAG.search(latex)
            no = int(tag.group(1)) if tag else None
            add_block("equation", latex, item, label=f"Eq. {no}" if no else None, label_no=no)

        elif kind == "table":
            caption, label, label_no, leftovers, _ = split_caption(
                item.get("table_caption"), "table"
            )
            for text in leftovers:  # 误混入题注的正文段落，放回正文流
                add_block("text", clean_text(text), item)
            add_block(
                "table",
                clean_table_html(item.get("table_body", "")),
                item,
                with_footnotes(clean_text(caption), item, "table_footnote"),
                label=label,
                label_no=label_no,
            )

        elif kind in ("chart", "image"):
            caption, label, label_no, leftovers, subs = split_caption(
                item.get(f"{kind}_caption"), "figure"
            )
            for text in leftovers:
                add_block("text", clean_text(text), item)
            # 图没有可检索的正文，content 放 VLM 描述（MinerU 有时为空）；无题注的图也保留，
            # 以便按编号直取和前端展示；多子图在循环结束后合并
            add_block(
                "figure",
                clean_text(item.get("content") or ""),
                item,
                with_footnotes(clean_text(caption), item, f"{kind}_footnote"),
                label=label,
                label_no=label_no,
                keep_empty=True,
            )
            blocks[-1].sub_captions = [clean_text(x) for x in subs]

        elif kind == "code":
            caption = clean_text(_join(item.get("code_caption")))
            add_block("text", item.get("code_body", ""), item, caption)

    # 标题和章节标题里的换行断词（LAN-GUAGE），要用全文判断哪些连字符是真的
    abstract = " ".join(abstract_parts)
    body = " ".join([abstract, *(b.content for b in blocks if b.type == "text")])
    fixed: dict[str, str] = {}
    for b in blocks:
        b.section_path = [fixed.setdefault(h, clean_title(h, body)) for h in b.section_path]

    return PaperIR(
        paper_id=paper_id,
        title=clean_title(title, body) if title else (source_hint or paper_id),
        authors=authors,
        year=year,
        abstract=abstract,
        blocks=group_subfigures(blocks),
        references=references,
    )


def read_content_list(z: zipfile.ZipFile) -> list[dict[str, Any]]:
    """取出 *_content_list.json，并用 layout.json 的坐标把挂错位置的题注还回去。"""
    names = [n for n in z.namelist() if n.endswith("_content_list.json")]
    if not names:
        raise MinerUError("结果压缩包中没有 content_list.json")
    data: list[dict[str, Any]] = json.loads(z.read(names[0]))
    layout = json.loads(z.read("layout.json")) if "layout.json" in z.namelist() else None
    return fix_captions(data, layout)


def extract_content_list(zip_bytes: bytes) -> list[dict[str, Any]]:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        return read_content_list(z)


# --------------------------------------------------------------------------- #
# API 客户端
# --------------------------------------------------------------------------- #


class MinerUCloudParser:
    def __init__(
        self,
        token: str | None = None,
        *,
        base_url: str | None = None,
        model_version: str | None = None,
        poll_interval: float = 3.0,
        timeout: float = 600.0,
        transport: Any = None,  # 测试时注入 httpx.MockTransport
    ) -> None:
        self._token = token or settings.mineru_api_token
        self._base = (base_url or settings.mineru_api_base).rstrip("/")
        self._model_version = model_version or settings.mineru_model_version
        self._poll_interval = poll_interval
        self._timeout = timeout
        self._transport = transport

    def _headers(self) -> dict[str, str]:
        if not self._token:
            raise MinerUError("未配置 SL_MINERU_API_TOKEN")
        return {"Authorization": f"Bearer {self._token}", "Content-Type": "application/json"}

    @staticmethod
    def _unwrap(resp: Any) -> dict[str, Any]:
        resp.raise_for_status()
        body = resp.json()
        if body.get("code") != 0:
            raise MinerUError(
                f"MinerU API 错误：{body.get('msg')} (trace_id={body.get('trace_id')})"
            )
        data: dict[str, Any] = body["data"]
        return data

    async def _submit_and_upload(self, client: Any, pdf_bytes: bytes, name: str) -> str:
        data = self._unwrap(
            await client.post(
                f"{self._base}/api/v4/file-urls/batch",
                headers=self._headers(),
                json={"files": [{"name": name}], "model_version": self._model_version},
            )
        )
        # 上传链接是预签名的：不能附带任何额外 header
        upload = await client.put(data["file_urls"][0], content=pdf_bytes)
        upload.raise_for_status()
        return str(data["batch_id"])

    async def _wait_for_zip_url(self, client: Any, batch_id: str) -> str:
        waited = 0.0
        while waited < self._timeout:
            data = self._unwrap(
                await client.get(
                    f"{self._base}/api/v4/extract-results/batch/{batch_id}", headers=self._headers()
                )
            )
            result = data["extract_result"][0]
            state = result.get("state")
            if state == "done":
                return str(result["full_zip_url"])
            if state == "failed":
                raise MinerUError(f"解析失败：{result.get('err_msg')}")
            await asyncio.sleep(self._poll_interval)
            waited += self._poll_interval
        raise MinerUError(f"解析超时（>{self._timeout:.0f}s），batch_id={batch_id}")

    async def parse(self, pdf_bytes: bytes, *, source_hint: str | None = None) -> PaperIR:
        paper, _ = await self.parse_with_archive(pdf_bytes, source_hint=source_hint)
        return paper

    async def parse_with_archive(
        self, pdf_bytes: bytes, *, source_hint: str | None = None
    ) -> tuple[PaperIR, bytes]:
        """解析并返回 MinerU 原始压缩包，供存档后离线重建（ir_from_zip），无需再次调用 API。"""
        import httpx

        paper_id = hashlib.sha256(pdf_bytes).hexdigest()[:16]
        name = (
            source_hint
            if source_hint and source_hint.lower().endswith(".pdf")
            else f"{paper_id}.pdf"
        )
        async with httpx.AsyncClient(
            timeout=120.0, follow_redirects=True, transport=self._transport
        ) as client:
            batch_id = await self._submit_and_upload(client, pdf_bytes, name)
            zip_url = await self._wait_for_zip_url(client, batch_id)
            zip_resp = await client.get(zip_url)
            zip_resp.raise_for_status()
        return ir_from_zip(
            zip_resp.content, paper_id=paper_id, source_hint=source_hint
        ), zip_resp.content


def ir_from_zip(zip_bytes: bytes, *, paper_id: str, source_hint: str | None = None) -> PaperIR:
    """从存档的 MinerU 压缩包重建 PaperIR。映射逻辑改了之后用它重跑，不花 MinerU 额度。"""
    return content_list_to_paper_ir(
        extract_content_list(zip_bytes), paper_id=paper_id, source_hint=source_hint
    )
