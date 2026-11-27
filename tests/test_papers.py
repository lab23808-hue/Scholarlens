"""论文登记、collection 分组、PDF 存取。"""

import io

import pytest
from fastapi.testclient import TestClient

from apps.api.deps import get_container
from apps.api.main import app


@pytest.fixture
def client(paper):
    get_container.cache_clear()
    c = get_container()
    # 装一个假 parser，让 /ingest 能解析任意上传
    from core.adapters.fakes import FakeParser

    c.parser = FakeParser(paper)
    return TestClient(app)


def _pdf_upload(client, auth, collection="long-context"):
    h = auth(client, "pu")
    return client.post(
        "/ingest/upload",
        files={"files": ("paper.pdf", io.BytesIO(b"%PDF-fake"), "application/pdf")},
        data={"collection": collection},
        headers=h,
    ), h


def test_ingest_registers_paper_and_collection(client, auth):
    r, h = _pdf_upload(client, auth)
    assert r.status_code == 200
    body = r.json()[0]
    assert body["collection"] == "long-context" and body["n_chunks"] > 0
    # 列表与分组
    papers = client.get("/papers", headers=h).json()
    assert any(p["title"].startswith("YaRN") for p in papers)
    cols = client.get("/papers/collections", headers=h).json()
    assert {"name": "long-context", "count": 1} in cols


def test_pdf_served_back(client, auth):
    r, h = _pdf_upload(client, auth)
    pid = r.json()[0]["paper_id"]
    pdf = client.get(f"/papers/{pid}/pdf", headers=h)
    assert pdf.status_code == 200
    assert pdf.headers["content-type"] == "application/pdf"
    assert pdf.content == b"%PDF-fake"


def test_pdf_404_when_missing(client, auth):
    h = auth(client, "pu")
    assert client.get("/papers/nope/pdf", headers=h).status_code == 404


def test_upload_archives_mineru_zip_and_ir(client, auth, paper):
    """云解析器提供 parse_with_archive 时，上传会存下原始压缩包和 PaperIR，供评测端生成解析报告。"""

    class ArchivingParser:
        async def parse_with_archive(self, pdf_bytes, *, source_hint=None):
            return paper, b"PK-fake-zip"

    c = get_container()
    c.parser = ArchivingParser()
    r, _ = _pdf_upload(client, auth)
    pid = r.json()[0]["paper_id"]
    store = c.blob._store
    assert store[f"raw/{pid}/mineru.zip"] == b"PK-fake-zip"
    assert f"ir/{pid}.json" in store and f"pdf/{pid}.pdf" in store


def test_parse_report_from_store_finds_uploaded_papers():
    """评测端的 store 数据源：从对象存储里按 raw/<paper_id>/mineru.zip 找出已上传的论文。"""
    import asyncio
    import json
    import zipfile
    from pathlib import Path

    from core.adapters.fakes import FakeBlobStore
    from eval.parse_report.sources import from_store

    sample = (Path(__file__).parent / "fixtures" / "mineru_content_list_sample.json").read_text(
        "utf-8"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("x_content_list.json", sample)
    blob = FakeBlobStore()

    async def run():
        await blob.put("raw/pid1/mineru.zip", buf.getvalue())
        await blob.put("pdf/pid1.pdf", b"%PDF")
        await blob.put("pdf/other.pdf", b"%PDF")  # 没有存档的论文不应出现
        return [s async for s in from_store(blob)]

    found = asyncio.run(run())
    assert [s.paper_id for s in found] == ["pid1"]
    assert found[0].paper.title.startswith("EXTENDING") and found[0].role == "uploaded"
    assert len(found[0].content_list) == len(json.loads(sample))
