"""Document Intermediate Representation (Document IR).

所有解析器（MinerU / GROBID / ...）的输出都归一到这里定义的 Pydantic 模型。
下游模块（index / retrieval / agent）只依赖这组 IR，因此更换解析器不需要改动下游代码。

参见 PRD 第 07 章「文档解析流水线」。
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

BlockType = Literal["text", "equation", "table", "figure", "caption"]


class BBox(BaseModel):
    """页面坐标框，前端用于原文高亮。

    page 从 1 开始；坐标按页面尺寸归一化到 0–1000（MinerU 的输出约定），
    前端按「渲染页宽高 / 1000」缩放。
    """

    page: int
    x0: float
    y0: float
    x1: float
    y1: float


class Reference(BaseModel):
    """一条参考文献，已尽量对齐到 Semantic Scholar paperId。"""

    key: str  # 文内引用 key，如 "chen2023pi"
    raw: str  # 原始引文字符串
    title: str | None = None
    year: int | None = None
    s2_paper_id: str | None = None  # 对齐后的 Semantic Scholar id（可能为空）


class Block(BaseModel):
    """版面切分后的最小语义块。"""

    id: str
    type: BlockType
    content: str  # 文本 / LaTeX / HTML 表格 / VLM 图像描述
    bboxes: list[BBox]  # 跨页元素有多个 bbox
    section_path: list[str] = Field(default_factory=list)  # ["3 Method", "3.2 ..."]
    refs: list[str] = Field(default_factory=list)  # 块内引用的参考文献 key
    caption: str | None = None  # 表格 / 图的标题
    label: str | None = None  # 元素编号，如 "Table 1" / "Figure 2" / "Eq. 3"
    label_no: int | None = None  # 编号里的数字，用于「表 3」这类按编号直取
    # MinerU 压缩包内的截图路径；多子图的图有多张
    img_paths: list[str] = Field(default_factory=list)
    sub_captions: list[str] = Field(default_factory=list)  # 子图小标题，如 "(a) RoPE"


class PaperIR(BaseModel):
    """一篇论文的完整中间表示。"""

    paper_id: str  # 内部 id（SHA-256 前缀）
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str | None = None
    abstract: str = ""
    blocks: list[Block] = Field(default_factory=list)
    references: list[Reference] = Field(default_factory=list)


class Provenance(BaseModel):
    """溯源信息：一条内容来自哪篇论文的哪个块的哪些坐标框。"""

    paper_id: str
    block_id: str  # 第一个来源块；合并块的全部来源在 block_ids
    bboxes: list[BBox] = Field(default_factory=list)
    block_ids: list[str] = Field(default_factory=list)


class ResultRow(BaseModel):
    """实验结果表格抽取出的数值行 (method, dataset, metric, value) + 取值条件。

    conditions 记下数值依赖的设置，如 {"eval_length": "8192"}；没有它，同一方法在不同
    评测长度下的多个数值会被混成一条。source.block_id 即表格元素的 block_id。
    """

    method: str
    dataset: str
    metric: str
    value: float
    conditions: dict[str, str] = Field(default_factory=dict)
    source: Provenance | None = None
