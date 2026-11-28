"""解析报告的外观：颜色图例、人工判定清单、CSS / JS / HTML 模板。

只改报告长什么样（配色、版式、表单项）时改这个文件；数据怎么取看 sources.py，
页面内容怎么组织看 entries.py / render.py，规则检查在 core/ingest/quality.py。
"""

# fmt: off
KIND_STYLE = {
    # kind: (中文名, 颜色)
    "title": ("论文标题", "#f5c66b"),
    "heading": ("章节标题", "#f5c66b"),
    "meta": ("作者/摘要", "#c084fc"),
    "text": ("正文", "#4f8cff"),
    "table": ("表格", "#fb923c"),
    "figure": ("图", "#34d399"),
    "equation": ("公式", "#a78bfa"),
    "code": ("代码", "#22d3ee"),
    "ref": ("参考文献", "#94a3b8"),
    "dropped": ("已丢弃", "#f87171"),
    "empty": ("跨页续段", "#64748b"),
}

CHECKLIST = [
    ("completeness", "正文完整", "原文中的正文段落都被解析出来，没有整段漏掉"),
    ("order", "阅读顺序", "块的顺序与原文一致，双栏论文没有左右栏串行"),
    ("headings", "章节标题", "章节标题被识别为标题，层级正确，没有把正文当标题"),
    ("captions", "题注配对", "每个表、图的题注正确，没有配错，没有把正文当题注"),
    ("figures", "图的拆合", "不同编号的图没有被并成一张；同一个图的子图合在一起是正确的"),
    ("noise", "噪声去除", "页眉、页脚、页码、水印没有混进正文"),
    ("formulas", "公式", "公式完整，没有被拆成多段或混进正文"),
    ("tables", "表格结构", "表格行列没有错乱，数值和表头对得上"),
    ("references", "参考文献", "参考文献条目完整，没有多条粘在一起或被拆开"),
]

CSS = r"""
:root{--bg:#0b0d12;--s:#12161f;--s2:#171c27;--line:rgba(255,255,255,.08);--t:#e7e9ef;--m:#98a1b3;--d:#6b7385}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--t);font:14px/1.6 "Inter","PingFang SC","Microsoft YaHei",system-ui,sans-serif}
a{color:#67e8f9}header{padding:24px 32px;border-bottom:1px solid var(--line);position:sticky;top:0;background:rgba(11,13,18,.95);z-index:20;backdrop-filter:blur(8px)}
h1{margin:0 0 4px;font-size:20px}.sub{color:var(--m);font-size:13px}.wrap{padding:20px 32px 80px}
.lv{font-size:12px;padding:1px 8px;border-radius:6px;font-weight:600}.lv.ok{background:#064e3b;color:#6ee7b7}.lv.warn{background:#4a3a0b;color:#fcd34d}.lv.fail{background:#4c1414;color:#fca5a5}
table{border-collapse:collapse;width:100%}th,td{border-bottom:1px solid var(--line);padding:6px 10px;text-align:left;vertical-align:top}th{color:var(--m);font-weight:600;font-size:12px}
.checks td:nth-child(5){color:var(--m);font-size:12.5px}.t{font-size:12.5px;color:var(--m)}
.k{display:inline-block;font-size:11.5px;padding:0 7px;border-radius:5px;border:1px solid var(--c);color:var(--c);margin-right:6px}
.legend{margin:10px 0}.toc{margin:8px 0;font-size:12.5px}.toc a{margin-right:8px}
dl{display:grid;grid-template-columns:90px 1fr;gap:4px 12px;font-size:13px;color:var(--m)}dt{color:var(--d)}dd{margin:0}
.page{margin:28px 0;border:1px solid var(--line);border-radius:14px;overflow:hidden;background:var(--s)}
.ph{display:flex;gap:14px;align-items:center;padding:8px 14px;background:var(--s2);border-bottom:1px solid var(--line);font-size:13px;flex-wrap:wrap}
.cov{color:#6ee7b7}.cov.low{color:#fca5a5;font-weight:600}.cnt{color:var(--d)}.flag{margin-left:auto;color:#fcd34d}.pnote{background:#0b0d12;border:1px solid var(--line);color:var(--t);border-radius:6px;padding:3px 8px;width:260px}
.row{display:grid;grid-template-columns:minmax(420px,46%) 1fr;gap:0}
.sheet{padding:12px;border-right:1px solid var(--line);position:sticky;top:78px;align-self:start;max-height:calc(100vh - 90px);overflow:auto}.pg{position:relative;width:100%;background:#fff}.pg img{width:100%;height:100%;display:block}
.box{position:absolute;border:1.5px solid var(--c);background:color-mix(in srgb,var(--c) 10%,transparent);cursor:pointer}
.box.dash{border-style:dashed}.box.empty{border-style:dotted}.box span{position:absolute;left:-1px;top:-15px;font:10px/14px monospace;background:var(--c);color:#000;padding:0 3px;border-radius:3px 3px 0 0}
.box.on{background:color-mix(in srgb,var(--c) 35%,transparent);outline:2px solid var(--c);z-index:5}
.list{padding:10px 14px;max-height:none;overflow:auto}
.ent{border-left:3px solid var(--c);background:#0f131b;border-radius:6px;padding:7px 10px;margin:8px 0}.ent.on{background:#1b2232;outline:1px solid var(--c)}
.ent .h{display:flex;gap:8px;flex-wrap:wrap;align-items:center;font-size:12px;margin-bottom:4px}
.n{font-family:monospace;color:var(--d)}.bid{font-family:monospace;color:var(--d)}.sec{color:#a5b4fc}.note{color:#fca5a5}.lbl{color:#fdba74;font-weight:600}
.txt{white-space:pre-wrap;font-size:13px;color:#cfd3dc}.txt.small{font-size:12px;color:var(--m)}
.cap{font-size:12.5px;color:#fde68a;margin:2px 0 6px}.cap.miss{color:#fca5a5}.subcap{font-size:12px;color:#a7f3d0;margin:-2px 0 6px}
.tbl{overflow:auto;max-height:420px}.tbl table{font-size:11.5px;background:#0b0d12}.tbl td,.tbl th{border:1px solid #2a3142;padding:2px 5px}
.fig{max-width:100%;max-height:300px;background:#fff;border-radius:4px}
pre.tex{white-space:pre-wrap;font-size:12px;color:#c4b5fd;margin:0}
.warnbox{margin-top:6px;font-size:12px;color:#fcd34d;border:1px dashed #a16207;border-radius:6px;padding:4px 8px}
.empty{color:var(--d)}
.form{border:1px solid #3b4a6b;border-radius:14px;padding:18px;background:#0f1522;margin-top:30px}
.form h2{margin:0 0 6px;font-size:17px}.form .hint{font-size:12px;color:var(--m)}.opts label{margin-right:12px;white-space:nowrap}
.form input.note,.form input.txtin{background:#0b0d12;border:1px solid var(--line);color:var(--t);border-radius:6px;padding:4px 8px;width:100%}
.form .bar{display:flex;gap:12px;align-items:center;margin-top:14px;flex-wrap:wrap}
button{background:#4f46e5;color:#fff;border:0;border-radius:8px;padding:8px 16px;font-weight:600;cursor:pointer}button.sec2{background:#334155}
.saved{color:#6ee7b7;font-size:12.5px}
details{margin:16px 0}summary{cursor:pointer;color:var(--m)}ol.refs{font-size:12.5px;color:var(--m)}
.done{font-size:12px;color:#6ee7b7}
.llm{font-size:12px;padding:0 8px;border-radius:6px}.llm.ok{background:#064e3b;color:#6ee7b7}.llm.bad{background:#4c1414;color:#fca5a5}.llm.na{background:#334155;color:#cbd5e1}
.llmd{margin:0;padding:6px 14px 8px 32px;font-size:12.5px;color:#fecaca;background:#1a1216;border-bottom:1px solid var(--line)}.llmd li{margin:2px 0}.llmsum{font-size:13px;color:#fcd34d;margin:8px 0}
"""

JS = r"""
<script>
const PID = "__PID__", SHORT = "__SHORT__", KEY = "parse-label-" + PID;
// 左右联动：悬停高亮，点击跳转
document.querySelectorAll('.page').forEach(sec => {
  const pick = n => sec.querySelectorAll(`[data-n="${n}"]`);
  sec.addEventListener('mouseover', ev => { const t = ev.target.closest('[data-n]'); if (t) pick(t.dataset.n).forEach(x => x.classList.add('on')); });
  sec.addEventListener('mouseout', ev => { const t = ev.target.closest('[data-n]'); if (t) pick(t.dataset.n).forEach(x => x.classList.remove('on')); });
  sec.addEventListener('click', ev => { const b = ev.target.closest('.box'); if (b) sec.querySelector(`.ent[data-n="${b.dataset.n}"]`)?.scrollIntoView({behavior:'smooth', block:'center'}); });
});
// 人工判定：自动保存到浏览器本地，导出 JSON
function collect() {
  const checks = {};
  document.querySelectorAll('.form tr').forEach(tr => {
    const r = tr.querySelector('input[type=radio]:checked'), n = tr.querySelector('input.note');
    if (n) checks[n.dataset.key] = { label: r ? r.value : null, note: n.value };
  });
  const pages = [];
  document.querySelectorAll('.flag input').forEach(cb => {
    const note = document.querySelector(`.pnote[data-page="${cb.dataset.page}"]`).value;
    if (cb.checked || note) pages.push({ page: +cb.dataset.page, problem: cb.checked, note });
  });
  const ov = document.querySelector('input[name=overall]:checked');
  return { paper_id: PID, short: SHORT, reviewer: document.getElementById('reviewer').value,
           overall: ov ? ov.value : null, comment: document.getElementById('comment').value,
           checks, pages, saved_at: new Date().toISOString() };
}
function save() { localStorage.setItem(KEY, JSON.stringify(collect())); const s = document.getElementById('saved'); s.textContent = '已自动保存 ' + new Date().toLocaleTimeString(); }
function restore() {
  const d = JSON.parse(localStorage.getItem(KEY) || 'null'); if (!d) return;
  document.getElementById('reviewer').value = d.reviewer || ''; document.getElementById('comment').value = d.comment || '';
  if (d.overall) { const o = document.querySelector(`input[name=overall][value=${d.overall}]`); if (o) o.checked = true; }
  for (const [k, v] of Object.entries(d.checks || {})) {
    if (v.label) { const r = document.querySelector(`input[name=${k}][value=${v.label}]`); if (r) r.checked = true; }
    const n = document.querySelector(`input.note[data-key=${k}]`); if (n) n.value = v.note || '';
  }
  for (const p of d.pages || []) {
    const cb = document.querySelector(`.flag input[data-page="${p.page}"]`); if (cb) cb.checked = p.problem;
    const n = document.querySelector(`.pnote[data-page="${p.page}"]`); if (n) n.value = p.note || '';
  }
}
function exportJson() {
  const blob = new Blob([JSON.stringify(collect(), null, 2)], { type: 'application/json' });
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = PID + '.json'; a.click();
}
restore();
document.addEventListener('input', ev => { if (ev.target.closest('.form, .ph')) save(); });
document.addEventListener('change', ev => { if (ev.target.closest('.form, .ph')) save(); });
</script>
"""

PAGE = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>解析报告 · {short}</title><style>{css}</style></head><body>
<header><h1>{short} · <span class="lv {level}">{level_cn}</span></h1>
<div class="sub">{title} · {origin} · paper_id {pid} · 共 {n_pages} 页 · <a href="index.html">返回汇总</a> · <a href="#form">去填写人工判定</a></div></header>
<div class="wrap">
<h3>规则检查</h3>{checks}
<details><summary>论文元信息（作者、年份、摘要）</summary>{meta}</details>
<div class="legend">图例：{legend}　框上的数字与右侧列表 # 编号一一对应，悬停高亮，点击框可跳到对应内容；虚线框是被丢弃的元素（页眉、页脚、页码、脚注等）。</div>
{pages}
<details><summary>参考文献（{n_refs} 条）</summary><ol class="refs">{refs}</ol></details>
<div class="form" id="form"><h2>人工判定</h2>
<div class="hint">对照上面的原页和解析结果逐项判断。内容会自动保存在本浏览器里；填完点「导出 JSON」，把下载的文件放到项目的 eval/labels/parse/ 目录。</div>
<table>{form}</table>
<div class="bar"><b>整体结论：</b>
<label><input type="radio" name="overall" value="pass"> 合格</label>
<label><input type="radio" name="overall" value="usable"> 有问题但可用</label>
<label><input type="radio" name="overall" value="fail"> 不合格</label></div>
<div class="bar"><input class="txtin" id="reviewer" placeholder="判定人" style="width:160px"><input class="txtin" id="comment" placeholder="总体备注" style="flex:1"></div>
<div class="bar"><button onclick="exportJson()">导出 JSON</button><span class="saved" id="saved"></span></div></div>
</div>{js}</body></html>"""

INDEX = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>解析质检汇总</title><style>{css}</style></head><body>
<header><h1>解析质检汇总（{n} 篇）</h1><div class="sub">点论文名打开单篇报告。「已判定」列显示本浏览器里已保存过人工判定的论文。</div></header>
<div class="wrap"><table><tr><th>论文</th><th>标题</th><th>角色</th><th>页数</th><th>规则检查</th><th>文字覆盖率</th><th>解析块</th><th>参考文献</th><th>规则非通过项</th><th>LLM 有问题的页</th><th>已判定</th></tr>{rows}</table></div>
<script>document.querySelectorAll('.done').forEach(td => {{ const d = JSON.parse(localStorage.getItem('parse-label-' + td.dataset.pid) || 'null'); if (d && d.overall) td.textContent = '✓ ' + ({{pass:'合格',usable:'可用',fail:'不合格'}})[d.overall]; }});</script>
</body></html>"""
