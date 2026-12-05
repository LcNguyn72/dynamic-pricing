"""Apply the exact diagram replacement approved by the user, preserving content."""
from pathlib import Path
from copy import deepcopy
import hashlib
import json
import argparse
from docx import Document
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from lxml import etree

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source',type=Path,default=HERE/'source_original.docx')
SOURCE=parser.parse_args().source.resolve()
DEST=ROOT/'output/documents/CT25502-02_final-so-do-he-thong.docx'
doc=Document(SOURCE)
OLD=[
 'Hình 3.1 Luồng dự báo và định giá theo mô tả của Song 2026',
 'Hình 3.2 Luồng khảo sát ban đầu với dự báo và định giá',
 'Hình 3.3 Luồng yêu cầu M5 trong hệ thống phục vụ cuối',
 'Hình 4.1 Kiến trúc dữ liệu và dịch vụ của nền tảng M5',
]


def sha(data):return hashlib.sha256(data).hexdigest()


def section21(d):
    nodes=list(d._element.body)
    def txt(n):return ''.join(n.xpath('.//w:t/text()'))
    start=next(i for i,n in enumerate(nodes) if n.tag==qn('w:p') and txt(n)=='Các nghiên cứu liên quan')
    end=next(i for i in range(start+1,len(nodes)) if nodes[i].tag==qn('w:p') and txt(nodes[i])=='Dữ liệu sử dụng trong thực nghiệm')
    return nodes[start:end]


def sig21(d):
    return {'text':[''.join(n.xpath('.//w:t/text()')) for n in section21(d)],
            'table_shape':[[len(n.xpath('./w:tr')),[len(r.xpath('./w:tc')) for r in n.xpath('./w:tr')]]
                           for n in section21(d) if n.tag==qn('w:tbl')]}


before21=[etree.tostring(n) for n in section21(doc)]
before_sig=sig21(doc)
table_sig=[[[c.text for c in r.cells] for r in t.rows] for t in doc.tables]
original_captions=[p.text for p in doc.paragraphs if p.style.name=='ReportFigureCaption']


def find(s):return next(p for p in doc.paragraphs if p.text==s)


body_pr=deepcopy(find('Kiến trúc tổng thể và phân tách trách nhiệm')._p.getnext().find(qn('w:pPr')))


def font(run,size=13,bold=False):
    run.font.name='Times New Roman';run.font.size=Pt(size);run.font.color.rgb=RGBColor(0,0,0);run.bold=bold
    rf=run._element.get_or_add_rPr().get_or_add_rFonts()
    for key in ['ascii','hAnsi','eastAsia','cs']:rf.set(qn('w:'+key),'Times New Roman')


def para(s):
    p=doc.add_paragraph()
    if body_pr is not None:p._p.insert(0,deepcopy(body_pr))
    p.paragraph_format.keep_with_next=False;p.paragraph_format.keep_together=True
    font(p.add_run(s));return p


def change(p,s):
    p.clear();font(p.add_run(s),bold=p.style.name.startswith('Heading'))


def insert(anchor,nodes):
    for p in nodes:anchor._p.addprevious(p._p)


removed=[]
for caption_text in OLD:
    p=find(caption_text);image=p._p.getprevious()
    assert image.tag==qn('w:p') and len(image.xpath('.//w:drawing'))==1
    assert not ''.join(image.xpath('.//w:t/text()')).strip()
    rids=image.xpath('.//a:blip/@r:embed')
    hashes=[sha(doc.part.related_parts[rid].blob) for rid in rids]
    image.getparent().remove(image);p._p.getparent().remove(p._p)
    for rid in rids:
        if not doc._element.xpath(f'.//*[@r:embed="{rid}"]'):doc.part.drop_rel(rid)
    removed.append({'caption':caption_text,'image_sha256':hashes})

# Only this sentence explicitly referred to an eliminated diagram.
p=next(p for p in doc.paragraphs if p.text.startswith('Giới hạn của hình tái dựng là'))
change(p,p.text.replace('Giới hạn của hình tái dựng là','Giới hạn của việc tái dựng phương pháp là',1))

intro=find('Kiến trúc tổng thể và phân tách trách nhiệm')._p.getnext()
from docx.text.paragraph import Paragraph
change(Paragraph(intro,doc._body),
 'Hình 4.1 mô tả kiến trúc tổng thể, gồm khối chuẩn bị dữ liệu và huấn luyện, khối thực nghiệm và các thành phần ứng dụng. Dữ liệu M5 cung cấp lượng bán, giá và lịch; UCI dùng khảo sát dự báo, còn Lazada được đánh giá riêng. Sau xử lý theo từng nguồn và chia tập theo thời gian, các mô hình được huấn luyện hoặc đối sánh; lịch sử tuần M5 và bộ mô hình phục vụ được đưa vào hai nơi lưu trữ riêng.')


def figure(name,caption,width=15.2):
    p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent=Cm(0)
    p.paragraph_format.space_before=Pt(0);p.paragraph_format.space_after=Pt(3)
    p.paragraph_format.keep_with_next=True;p.paragraph_format.keep_together=True
    p.paragraph_format.page_break_before=False
    run=p.add_run();run.add_picture(str(HERE/(name+'.png')),width=Cm(width))
    for n in run._r.xpath('.//wp:docPr'):n.set('descr',caption)
    cp=doc.add_paragraph(style='ReportFigureCaption');font(cp.add_run(caption),12,True)
    cp.paragraph_format.keep_together=True;cp.paragraph_format.keep_with_next=False
    cp.paragraph_format.space_before=Pt(3);cp.paragraph_format.space_after=Pt(6)
    return [p,cp]


anchor=find('Bảng 4.1 Vai trò các thành phần của nền tảng')
nodes=figure('system_architecture','Hình 4.1 Kiến trúc tổng thể của nền tảng tối ưu giá bán động',width=14.8)
nodes.append(Paragraph(intro,doc._body))
nodes.append(para('Giao diện gửi yêu cầu đến backend ứng dụng. Backend đọc danh mục, giá, lượng bán và phản hồi từ cơ sở dữ liệu SQL, rồi chuyển lịch sử cùng yêu cầu hợp lệ đến dịch vụ mô hình. Dịch vụ sử dụng ARIMAX để dự báo lượng bán tại giá ứng viên; lưới giá hoặc chính sách PPO lựa chọn giá trong cùng miền hỗ trợ. Kết quả quay về giao diện gồm giá đề xuất, lượng bán dự báo và doanh thu dự kiến.'))
nodes.append(para('Transformer và các baseline nằm ở khối thực nghiệm; sơ đồ không đặt Transformer vào luồng phục vụ giá của giao diện M5. Nhánh dự báo UCI của dịch vụ dùng trung bình bốn tuần khi đủ lịch sử. Việc lưu giá mới cần người dùng xác nhận; phản hồi về giá đã áp dụng và lượng bán đã quan sát được lưu cho các yêu cầu về sau. Hiệu chỉnh hệ số giá của ARIMAX theo phản hồi không đồng nghĩa huấn luyện lại mạng PPO sau mỗi yêu cầu.'))
insert(anchor,nodes)

heading=find('Luồng xử lý một yêu cầu đề xuất giá')
change(heading,'Luồng dữ liệu và xử lý yêu cầu đề xuất giá')
anchor=next(p for p in doc.paragraphs if p.text.startswith('Bước đầu, hệ thống kiểm tra sản phẩm, cửa hàng, tuần dự báo'))
nodes=figure('system_data_flow','Hình 4.2 Luồng dữ liệu từ nguồn đầu vào đến đề xuất giá và phản hồi')
nodes.append(para('Hình 4.2 trình bày đầu vào, các phép xử lý và đầu ra của hai giai đoạn. Trong giai đoạn chuẩn bị, dữ liệu được kiểm tra, tổng hợp theo thời gian của từng nguồn, chia tập và tạo đặc trưng. Mô hình và cấu hình được lưu sau quá trình huấn luyện, lựa chọn và đánh giá; đây là bước riêng, không chạy lại toàn bộ khi người dùng yêu cầu một giá đề xuất.'))
nodes.append(para('Ở giai đoạn sử dụng, đầu vào gồm sản phẩm, cửa hàng, tuần mục tiêu, phương án định giá và giá hiện tại khi có. Hệ thống ghép yêu cầu với lịch sử trước tuần mục tiêu, các phản hồi đủ điều kiện và mô hình của đúng chuỗi. Nếu không đáp ứng điều kiện về lịch sử, mô hình hoặc miền giá, hệ thống trả thông báo và dừng đề xuất giá.'))
insert(anchor,nodes)

assert [etree.tostring(n) for n in section21(doc)]==before21
assert table_sig==[[[c.text for c in r.cells] for r in t.rows] for t in doc.tables]
after_captions=[p.text for p in doc.paragraphs if p.style.name=='ReportFigureCaption']
expected=[c for c in original_captions if c not in OLD]
assert [c for c in after_captions if not c.startswith('Hình 4.')]==expected
assert len(after_captions)==len(original_captions)-2
DEST.parent.mkdir(parents=True,exist_ok=True);doc.save(DEST)
assert sig21(Document(DEST))==before_sig
baseline={'source':str(SOURCE),'source_sha256':sha(SOURCE.read_bytes()),'output':str(DEST),
          'removed':removed,'section21':before_sig,'tables':table_sig,
          'preserved_figure_captions':expected,'new_figure_count':2,
          'expected_total_figure_captions':len(original_captions)-2}
(HERE/'replacement_evidence.json').write_text(json.dumps(baseline,ensure_ascii=False,indent=2),encoding='utf-8')
print(DEST)
