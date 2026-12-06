"""下载评测语料并校验标题。

    python -m eval.corpus_tools.fetch            # 下载 papers.yaml 里还没下载的论文
    python -m eval.corpus_tools.fetch --check    # 只做标题校验，不下载

PDF 存到 eval/corpus/pdf/<arxiv_id>.pdf（已加入 .gitignore），清单写到 eval/corpus/manifest.json。
paper_id 与 MinerU 解析器一致：PDF 字节 SHA-256 的前 16 位。
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
import sys
import time
import xml.etree.ElementTree as ET

import httpx
import yaml

from eval.common.paths import EVAL_DIR

ROOT = EVAL_DIR / "corpus"
PDF_DIR = ROOT / "pdf"
MANIFEST = ROOT / "manifest.json"
_ATOM = {"a": "http://www.w3.org/2005/Atom"}
_HEADERS = {"User-Agent": "scholarlens-eval/0.1"}
_PAUSE = 3.0  # arXiv 要求的请求间隔


def load_list() -> dict:
    return yaml.safe_load((ROOT / "papers.yaml").read_text(encoding="utf-8"))


def norm_title(t: str) -> str:
    t = t.lower().replace("’", "'")
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return " ".join(t.split())


def arxiv_titles(ids: list[str], client: httpx.Client) -> dict[str, str]:
    r = client.get(
        "https://export.arxiv.org/api/query",
        params={"id_list": ",".join(ids), "max_results": len(ids)},
    )
    r.raise_for_status()
    out: dict[str, str] = {}
    for entry in ET.fromstring(r.text).findall("a:entry", _ATOM):
        raw_id = entry.findtext("a:id", default="", namespaces=_ATOM)
        m = re.search(r"abs/([^v/]+(?:/\d+)?)", raw_id)
        title = " ".join(entry.findtext("a:title", default="", namespaces=_ATOM).split())
        if m:
            out[m.group(1)] = title
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只校验标题，不下载")
    args = ap.parse_args()

    spec = load_list()
    papers = spec["papers"]
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    manifest = (
        {p["arxiv_id"]: p for p in json.loads(MANIFEST.read_text("utf-8"))}
        if MANIFEST.exists()
        else {}
    )

    with httpx.Client(timeout=120, follow_redirects=True, headers=_HEADERS) as client:
        titles = arxiv_titles([p["arxiv_id"] for p in papers], client)
        bad = 0
        for p in papers:
            aid = p["arxiv_id"]
            got = titles.get(aid, "")
            ratio = difflib.SequenceMatcher(None, norm_title(p["title"]), norm_title(got)).ratio()
            ok = ratio >= 0.85
            bad += not ok
            mark = "OK " if ok else "BAD"
            print(f"[{mark}] {aid}  {p['short']:<17} sim={ratio:.2f}  arXiv: {got or '(未找到)'}")
            entry = {**p, "arxiv_title": got, "title_match": ok}

            pdf_path = PDF_DIR / f"{aid}.pdf"
            if not args.check and ok and not pdf_path.exists():
                time.sleep(_PAUSE)
                r = client.get(f"https://arxiv.org/pdf/{aid}")
                r.raise_for_status()
                if not r.content.startswith(b"%PDF"):
                    print(f"      下载内容不是 PDF：{aid}")
                    bad += 1
                    continue
                pdf_path.write_bytes(r.content)
                print(f"      已下载 {len(r.content) // 1024} KB")
            if pdf_path.exists():
                data = pdf_path.read_bytes()
                entry["paper_id"] = hashlib.sha256(data).hexdigest()[:16]
                entry["pdf"] = str(pdf_path.relative_to(ROOT.parent.parent)).replace("\\", "/")
                entry["bytes"] = len(data)
            manifest[aid] = entry

    MANIFEST.write_text(json.dumps(list(manifest.values()), ensure_ascii=False, indent=2), "utf-8")
    n_pdf = sum(1 for p in manifest.values() if p.get("paper_id"))
    print(f"\n标题不一致或下载失败：{bad} 篇；已有 PDF：{n_pdf}/{len(papers)}；清单：{MANIFEST}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
