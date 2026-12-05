"""Verify precisely four replaced diagrams, two additions, and preserved report."""
from pathlib import Path
import hashlib
import json
from zipfile import ZipFile
from docx import Document
from docx.oxml.ns import qn
from pypdf import PdfReader

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
e=json.loads((HERE/'replacement_evidence.json').read_text(encoding='utf-8'))
source=Document(e['source']);dest=Document(e['output'])


def sha(b):return hashlib.sha256(b).hexdigest()


def section_sig(d):
    ns=list(d._element.body)
    def text(n):return ''.join(n.xpath('.//w:t/text()'))
    start=next(i for i,n in enumerate(ns) if n.tag==qn('w:p') and text(n)=='Các nghiên cứu liên quan')
    end=next(i for i in range(start+1,len(ns)) if ns[i].tag==qn('w:p') and text(ns[i])=='Dữ liệu sử dụng trong thực nghiệm')
    return {'text':[text(n) for n in ns[start:end]],
            'table_shape':[[len(n.xpath('./w:tr')),[len(r.xpath('./w:tc')) for r in n.xpath('./w:tr')]]
                           for n in ns[start:end] if n.tag==qn('w:tbl')]}


def pictures(d):
    return [sha(d.part.related_parts[rid].blob) for rid in d._element.xpath('.//a:blip/@r:embed')]


assert section_sig(dest)==e['section21']
assert [[[c.text for c in r.cells] for r in t.rows] for t in dest.tables]==e['tables']
removed={h for record in e['removed'] for h in record['image_sha256']}
expected_pictures=[h for h in pictures(source) if h not in removed]
actual_pictures=pictures(dest)
assert [h for h in actual_pictures if h in set(expected_pictures)]==expected_pictures
assert len(actual_pictures)==len(pictures(source))-4+2
assert not removed.intersection(actual_pictures)
with ZipFile(e['output']) as z:
    media={sha(z.read(n)) for n in z.namelist() if n.startswith('word/media/')}
    assert not media.intersection(removed),'Removed image still embedded'
captions=[p.text for p in dest.paragraphs if p.style.name=='ReportFigureCaption']
assert [c for c in captions if not c.startswith('Hình 4.')]==e['preserved_figure_captions']
assert [c for c in captions if c.startswith('Hình 4.')]==[
 'Hình 4.1 Kiến trúc tổng thể của nền tảng tối ưu giá bán động',
 'Hình 4.2 Luồng dữ liệu từ nguồn đầu vào đến đề xuất giá và phản hồi']
assert len(captions)==e['expected_total_figure_captions']==22
assert not any(c.startswith('Hình 3.') for c in captions)
pdf=PdfReader(HERE/'render/report.pdf')
pages=[];texts=[]
for i,page in enumerate(pdf.pages):
    t=page.extract_text();texts.append(t)
    assert len(t.strip())>60,(i+1,'Blank or near-empty page')
    for record in e['removed']:assert record['caption'] not in t,(i+1,'Old diagram caption remains')
    for bad in ['Error! Reference source not found','Error! Bookmark','Lỗi! Không tìm thấy']:
        assert bad not in t,(i+1,bad)
    if i>10 and ('Hình 4.1 Kiến trúc tổng thể' in t or 'Hình 4.2 Luồng dữ liệu' in t):pages.append(i+1)
assert len(pages)==2,pages
(HERE/'render/page_text.txt').write_text('\n'.join(f'PAGE {i+1}\n{t}' for i,t in enumerate(texts)),encoding='utf-8')
result={'source_sha256':sha(Path(e['source']).read_bytes()),'output_sha256':sha(Path(e['output']).read_bytes()),
        'pages':len(pdf.pages),'diagram_pages':pages,'old_diagrams_removed':4,'new_diagrams':2,
        'old_diagram_media_removed':True,'all_other_images_binary_identical':True,
        'all_tables_unchanged':True,'section21_preserved':True,
        'total_figure_captions':len(captions),'no_old_captions_or_field_errors':True}
(HERE/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
