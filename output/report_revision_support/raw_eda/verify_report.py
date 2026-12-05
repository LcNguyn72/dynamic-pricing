"""Verify source identity, full histogram coverage, model claims and preservation."""
from pathlib import Path
import csv
import hashlib
import json
import re
from docx import Document
from docx.oxml.ns import qn
from pypdf import PdfReader

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
DOC=ROOT/'output/documents/CT25502-02_final-bo-sung-du-lieu-va-tham-so.docx'


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


raw=json.loads((HERE/'raw_summary.json').read_text(encoding='utf-8'))
for name,expected in raw['sha256'].items():assert sha(ROOT/name)==expected,name
for name,n in [('uci_raw_quantity_hist',raw['uci']['rows']),('uci_raw_price_hist',raw['uci']['rows']),
               ('m5_raw_quantity_hist',raw['m5']['daily_cells']),('m5_raw_price_hist',raw['m5']['price_rows'])]:
    with (HERE/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        assert sum(int(row['count']) for row in csv.DictReader(f))==n,name
m=raw['m5']
assert m['daily_cells']==m['series']*m['days']
assert m['zero_cells']==m['zero_priced_cells']+m['zero_unpriced_cells']
assert m['daily_cells']==m['priced_daily_cells']+m['unpriced_daily_cells']
for name in ['uci_raw_distribution','uci_raw_time','uci_raw_quality','m5_raw_distribution','m5_raw_time','m5_raw_quality']:
    assert (HERE/(name+'.png')).stat().st_size>10000

ev=json.loads((HERE/'hyperparameter_evidence.json').read_text(encoding='utf-8'))
for dataset in ['uci','m5']:
    selection=ev[dataset]['selection']
    winner=min(selection['candidates'],key=lambda r:r['validation_rmse'])
    assert selection['learning_rate']==winner['identity']['lr']==.001
    assert {c['identity']['lr'] for c in selection['candidates']}=={.001,.0003}
    assert len(ev[dataset]['seeds'])==5
    for c in selection['candidates']:
        s=c['identity']['settings']
        assert (s['layers'],s['heads'],s['width'],s['lookback'])==(4,8,128,12)
        assert (s['max_epochs'],s['min_epochs'],s['patience'],s['gradient_clip'])==(30,5,5,1.)
        assert s['batch_size']==(512 if dataset=='uci' else 4096)

doc=Document(DOC);nodes=list(doc._element.body)
start=next(i for i,n in enumerate(nodes) if n.tag==qn('w:p') and ''.join(n.xpath('.//w:t/text()'))=='Các nghiên cứu liên quan')
end=next(i for i in range(start+1,len(nodes)) if nodes[i].tag==qn('w:p') and ''.join(nodes[i].xpath('.//w:t/text()'))=='Dữ liệu sử dụng trong thực nghiệm')
nodes=nodes[start:end]
sig={'text':[''.join(n.xpath('.//w:t/text()')) for n in nodes],
     'table_shape':[[len(n.xpath('./w:tr')),[len(r.xpath('./w:tc')) for r in n.xpath('./w:tr')]] for n in nodes if n.tag==qn('w:tbl')]}
assert sig==json.loads((HERE/'section21_original.json').read_text(encoding='utf-8'))
assert len(doc.tables)==len(Document(HERE/'source_original.docx').tables)+9==38
captions=[p.text for p in doc.paragraphs if p.style.name in ['ReportTableCaption','ReportFigureCaption']]
for prefix,n in [('Bảng 2.',10),('Hình 2.',10),('Bảng 3.',11)]:
    nums=[int(re.match(re.escape(prefix)+r'(\d+)',c)[1]) for c in captions if c.startswith(prefix)]
    assert nums==(list(range(3,n+1)) if prefix=='Bảng 2.' else list(range(1,n+1))),nums
in_refs=False;refs=[]
for p in doc.paragraphs:
    if p.style.name=='Heading 1' and p.text=='TÀI LIỆU THAM KHẢO':in_refs=True;continue
    if in_refs and p.text.strip():refs.append(int(re.match(r'\s*\[(\d+)\]',p.text)[1]))
assert refs==list(range(1,14)),refs
pdf=PdfReader(HERE/'final_render/report.pdf')
for i,p in enumerate(pdf.pages):
    t=p.extract_text()
    assert len(t.strip())>60,(i+1,'near-empty page')
    for bad in ['Error! Reference source not found','Error! Bookmark','Lỗi! Không tìm thấy','[TODO','TBD']:
        assert bad not in t,(i+1,bad)
result={'pages':len(pdf.pages),'raw_hashes_match':True,'histograms_cover_all_raw_values':True,
        'six_raw_figures':True,'nine_tables_added':True,'model_selection_evidence_checked':True,
        'section21_preserved_after_word_refresh':True,'captions_sequential':True,
        'bibliography_items':len(refs),'no_blank_final_page':True,
        'final_docx_sha256':sha(DOC),'original_docx_sha256':sha(HERE/'source_original.docx')}
(HERE/'content_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
