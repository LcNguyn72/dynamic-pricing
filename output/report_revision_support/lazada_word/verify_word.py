"""Validate preserved report material and daily results after Word refresh."""
from pathlib import Path
import hashlib,json
import pandas as pd
from docx import Document
from docx.oxml.ns import qn
from pypdf import PdfReader

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RUN=ROOT/'experiments/artifacts/lazada_daily_v2'
e=json.loads((HERE/'build_evidence.json').read_text(encoding='utf-8'))
dest=Path(e['output']);doc=Document(dest)
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha((RUN/'manifest.json').read_bytes())==e['run_manifest_sha256']
assert sha((RUN/'metrics_summary.csv').read_bytes())==e['metrics_summary_sha256']
nodes=list(doc._element.body)
txt=lambda n:''.join(n.xpath('.//w:t/text()'))
start=next(i for i,n in enumerate(nodes) if n.tag==qn('w:p') and txt(n)=='Các nghiên cứu liên quan')
end=next(i for i in range(start+1,len(nodes)) if nodes[i].tag==qn('w:p') and txt(nodes[i])=='Dữ liệu sử dụng trong thực nghiệm')
assert [txt(n) for n in nodes[start:end]]==e['section21_text'],'Section 2.1 changed'
caps=[p.text for p in doc.paragraphs if p.style.name in ['ReportFigureCaption','ReportTableCaption']]
assert [c for c in caps if c in e['old_captions']]==e['old_captions']
pics=[sha(doc.part.related_parts[r].blob) for r in doc._element.xpath('.//a:blip/@r:embed')]
assert [h for h in pics if h in e['old_pictures']]==e['old_pictures']
assert len(pics)==len(e['old_pictures'])+3
tables=[[[c.text for c in r.cells] for r in t.rows] for t in doc.tables]
expected=e['old_tables']
change='5.554 / 5.394 theo thông tin lần bàn giao ban đầu; tệp ngày tương ứng của lần này chưa được đối chiếu lại. Nguồn ngày bổ sung được mô tả riêng ở Bảng 2.11.'
source=Document(e['source'])
source_tables=[[[c.text for c in r.cells] for r in t.rows] for t in source.tables]
assert source_tables==expected
# Only this explicit provenance cell is changed among old tables.
assert expected[10][2][0]=='Dòng ngày gốc / hợp lệ'
expected[10][2][1]=change
pos=0
for table in tables:
    if pos<len(expected) and table==expected[pos]:pos+=1
assert pos==len(expected),f'Old table mismatch at {pos}'
assert len(tables)==len(expected)+5

def table_after(prefix):
    p=next(p for p in doc.paragraphs if p.style.name=='ReportTableCaption' and p.text.startswith(prefix))
    n=p._p.getnext()
    while n.tag!=qn('w:tbl'):n=n.getnext()
    return next(t for t in doc.tables if t._tbl is n)
num=lambda x,d=3:f'{float(x):.{d}f}'.replace('.',',')
def ms(r,key):
    v=num(r[key+'_mean'])
    return v+' ± '+num(r[key+'_sample_std']) if int(r.runs)>1 else v
order=['naive_last','mean_7','ols_fallback','arimax_fallback','xgboost','lstm','transformer']
summary=pd.read_csv(RUN/'metrics_summary.csv');summary=summary.loc[summary.split.eq('test')].set_index('method')
main=table_after('Bảng 5.15');extra=table_after('Bảng 5.16');native=table_after('Bảng 5.17')
native_csv=pd.read_csv(RUN/'metrics_native_common.csv')
for i,m in enumerate(order,1):
    r=summary.loc[m]
    assert [c.text for c in main.rows[i].cells][1:]==[ms(r,'mae'),ms(r,'rmse'),num(r.wape_pct_mean,2),num(r.r2_mean),str(int(r.runs))]
    assert [c.text for c in extra.rows[i].cells][1:]==[num(r.mae_log1p_mean),num(r.mape_positive_pct_mean,2),num(r.bias_mean),num(r.macro_sku_mae),num(100*r.native_fraction,2)]
    g=native_csv.loc[native_csv.method.eq(m)]
    assert set(g.n)=={194} and set(g.skus)=={52}
    values=[num(g[k].mean())+(' ± '+num(g[k].std(ddof=1)) if len(g)>1 else '') for k in ['mae','rmse']]
    assert [c.text for c in native.rows[i].cells][1:]==values
pdf=PdfReader(HERE/'render/report.pdf')
pages=[p.extract_text() or '' for p in pdf.pages]
assert all(len(t.strip())>8 for t in pages),'Unexpected blank page'
assert not any(s in '\n'.join(pages) for s in ['Error! Reference source not found.','Error! Bookmark not defined.'])
result={'verified':True,'source_sha256':e['source_sha256'],'output_sha256':sha(dest.read_bytes()),
        'pdf_pages':len(pages),'old_tables_preserved':len(expected),'old_images_preserved':len(e['old_pictures']),
        'section21_preserved':True,'daily_metrics_match_csv':True,
        'new_content_pages':[i+1 for i,t in enumerate(pages) if any(s in t for s in ['Bảng 2.11 Phạm vi','Bảng 5.15 Sai số','Hình 5.11 So sánh','Hình 5.12 Đường học'])]}
(HERE/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
(HERE/'render/page_text.txt').write_text('\n\n'.join(f'PAGE {i+1}\n{t}' for i,t in enumerate(pages)),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False,indent=2))
