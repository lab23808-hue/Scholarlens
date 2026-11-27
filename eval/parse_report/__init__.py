"""解析报告（RAG MVP 方案 A1.3）：对解析结果做规则检查并生成可视化报告。

    python -m eval.parse_report                         # 评测语料（eval/corpus），全部论文
    python -m eval.parse_report --paper YaRN            # 评测语料里的一篇（papers.yaml 的 short 名）
    python -m eval.parse_report --source store          # 后端上传的全部论文（从 RustFS 读存档）
    python -m eval.parse_report --source store --paper <paper_id>
    python -m eval.parse_report --source store --rebuild  # 用当前清洗/映射规则重新映射后再出报告

默认输出到 eval/reports/parse/（评测语料）或 eval/reports/parse_store/（后端上传），可用 --out 指定。

各部分分开放，改哪部分只动对应文件：
    core/ingest/quality.py         规则检查（检查项、阈值）
    eval/parse_report/sources.py   数据来源（评测语料 / RustFS）
    eval/parse_report/entries.py   解析元素在报告里如何归类、附带什么说明
    eval/parse_report/render.py    报告页面的组装
    eval/parse_report/templates.py 外观：配色、人工判定清单、CSS/JS/HTML 模板
"""

from eval.parse_report.render import build_report, safe_table_html, write_index

__all__ = ["build_report", "safe_table_html", "write_index"]
