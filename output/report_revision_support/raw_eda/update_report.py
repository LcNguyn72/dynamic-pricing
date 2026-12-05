"""Insert verified raw EDA and model specification into the supplied thesis.

Uses the Codex bundled python-docx runtime. Native Word refresh/render is a
separate step. The original supplied document is never overwritten here.
"""
from pathlib import Path
from copy import deepcopy
import hashlib
import json
import re
from lxml import etree
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
SOURCE=HERE/'source_original.docx'
DEST=ROOT/'output/documents/CT25502-02_final-bo-sung-du-lieu-va-tham-so.docx'
doc=Document(SOURCE)
raw=json.loads((HERE/'raw_summary.json').read_text(encoding='utf-8'))
evidence=json.loads((HERE/'hyperparameter_evidence.json').read_text(encoding='utf-8'))


def section21(d):
    nodes=list(d._element.body)
    def text(n):return ''.join(n.itertext())
    # Identify actual body headings, avoiding front-matter field results.
    start=next(i for i,n in enumerate(nodes) if n.tag==qn('w:p') and
               ''.join(n.xpath('.//w:t/text()'))=='Các nghiên cứu liên quan')
    end=next(i for i in range(start+1,len(nodes)) if nodes[i].tag==qn('w:p') and
             ''.join(nodes[i].xpath('.//w:t/text()'))=='Dữ liệu sử dụng trong thực nghiệm')
    return nodes[start:end]


def signature(nodes):
    return {'text': [''.join(n.xpath('.//w:t/text()')) for n in nodes],
            'table_shape': [[len(n.xpath('./w:tr')), [len(r.xpath('./w:tc')) for r in n.xpath('./w:tr')]]
                            for n in nodes if n.tag==qn('w:tbl')]}


original21=section21(doc)
original_xml=[etree.tostring(n) for n in original21]
original_sig=signature(original21)
(HERE/'section21_original.json').write_text(json.dumps(original_sig,ensure_ascii=False),encoding='utf-8')


def find(text):
    return next(p for p in doc.paragraphs if p.text==text)


body_template=deepcopy(find('UCI Online Retail một năm')._p.getnext())
template_ppr=deepcopy(body_template.find(qn('w:pPr')))
heading3_num=deepcopy(find('UCI Online Retail một năm')._p.pPr.find(qn('w:numPr')))


def font(run,size=13,bold=False):
    run.font.name='Times New Roman';run.font.size=Pt(size)
    run.font.color.rgb=RGBColor(0,0,0);run.bold=bold
    rf=run._element.get_or_add_rPr().get_or_add_rFonts()
    for key in ['ascii','hAnsi','eastAsia','cs']:rf.set(qn('w:'+key),'Times New Roman')


def para(text='',style='Normal'):
    p=doc.add_paragraph(style=style)
    if style=='Normal' and template_ppr is not None:
        p._p.insert(0,deepcopy(template_ppr))
    p.paragraph_format.keep_together=True
    p.paragraph_format.keep_with_next=False
    if style.startswith('Heading'):
        p.paragraph_format.keep_with_next=True
        p.paragraph_format.space_before=Pt(10);p.paragraph_format.space_after=Pt(5)
        if style=='Heading 3':p._p.get_or_add_pPr().append(deepcopy(heading3_num))
    if text:font(p.add_run(text),13,style.startswith('Heading'))
    return p._p


def caption(text,figure=False):
    p=doc.add_paragraph(style='ReportFigureCaption' if figure else 'ReportTableCaption')
    font(p.add_run(text),12,True)
    p.paragraph_format.keep_with_next=True;p.paragraph_format.keep_together=True
    p.paragraph_format.space_before=Pt(6);p.paragraph_format.space_after=Pt(6)
    return p._p


def table(title,headers,rows,widths):
    nodes=[caption(title)]
    t=doc.add_table(rows=1, cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
    for col,w in zip(t.columns,widths):col.width=Cm(w)
    pr=t._tbl.tblPr
    borders=OxmlElement('w:tblBorders')
    for edge in ['top','left','bottom','right','insideH','insideV']:
        tag=OxmlElement('w:'+edge);tag.set(qn('w:val'),'single');tag.set(qn('w:sz'),'5');tag.set(qn('w:color'),'D9D9D9');borders.append(tag)
    pr.append(borders)
    margins=OxmlElement('w:tblCellMar')
    for side,value in [('top',85),('bottom',85),('left',90),('right',90)]:
        tag=OxmlElement('w:'+side);tag.set(qn('w:w'),str(value));tag.set(qn('w:type'),'dxa');margins.append(tag)
    pr.append(margins)
    for ri,values in enumerate([headers,*rows]):
        r=t.rows[0] if ri==0 else t.add_row()
        cant=OxmlElement('w:cantSplit');r._tr.get_or_add_trPr().append(cant)
        if ri==0:r._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
        for j,(cell,value,w) in enumerate(zip(r.cells,values,widths)):
            cell.width=Cm(w);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p=cell.paragraphs[0];p.paragraph_format.space_before=Pt(0);p.paragraph_format.space_after=Pt(0)
            p.paragraph_format.first_line_indent=Cm(0)
            p.paragraph_format.left_indent=Cm(0);p.paragraph_format.right_indent=Cm(0)
            p.paragraph_format.line_spacing=1.08;p.paragraph_format.keep_together=True
            p.paragraph_format.keep_with_next=ri==0
            p.alignment=WD_ALIGN_PARAGRAPH.LEFT
            font(p.add_run(str(value)),11,ri==0)
            fill=OxmlElement('w:shd');fill.set(qn('w:fill'),'DDE8F0' if ri==0 else ('F7F9FB' if ri%2==0 else 'FFFFFF'))
            cell._tc.get_or_add_tcPr().append(fill)
    nodes.append(t._tbl)
    return nodes


def figure(name,title,description):
    p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next=True;p.paragraph_format.space_after=Pt(2)
    r=p.add_run();r.add_picture(str(HERE/(name+'.png')),width=Cm(15.8))
    for prop in r._r.xpath('.//wp:docPr'):prop.set('descr',title)
    return [p._p,caption(title,True),para(description)]


def insert(anchor,nodes):
    for n in nodes:anchor._p.addprevious(n)


def replace_text(p,text):
    # Used on designated report paragraphs/captions only, never in preserved 2.1.
    p.clear();font(p.add_run(text),12 if 'Caption' in p.style.name else 13,'Caption' in p.style.name)


# Remap existing caption references simultaneously before inserting new numbers.
mapping={'Bảng 2.4':'Bảng 2.7','Bảng 2.5':'Bảng 2.9','Bảng 2.6':'Bảng 2.10',
         'Hình 2.1':'Hình 2.7','Hình 2.2':'Hình 2.8','Hình 2.3':'Hình 2.9','Hình 2.4':'Hình 2.10',
         'Bảng 3.6':'Bảng 3.11'}
pattern=re.compile('|'.join(re.escape(k)+r'(?!\d)' for k in mapping))
for p in list(doc.paragraphs):
    if p._p in original21 or p.style.name.lower().startswith('toc'):continue
    if pattern.search(p.text):
        # Existing captions contain SEQ fields split across runs with explicit
        # reset numbers. Materialize just these edited captions; the lists of
        # figures/tables are generated by their paragraph styles, not by SEQ.
        replace_text(p,pattern.sub(lambda m:mapping[m.group()],p.text))

# Source dictionaries, distinct from the already-present processed weekly table.
anchor=next(p for p in doc.paragraphs if p.text.startswith('Bảng 2.7 Các thuộc tính'))
nodes=[para('Các bảng dưới đây mô tả thuộc tính của nguồn ban đầu. Tên trường được giữ để đối chiếu với dữ liệu công khai; vai trò trong mô hình được trình bày riêng, vì một thuộc tính có trong nguồn không đồng nghĩa được đưa trực tiếp vào mô hình. Thống kê được tính lại trên toàn bộ tệp gốc có mã băm khớp nguồn đã sử dụng. UCI [2] là Online Retail một năm, không phải Online Retail II hai năm. M5 gồm ba bảng liên kết bằng sản phẩm, cửa hàng, mã tuần và mã ngày [10].')]
nodes+=table('Bảng 2.4 Thuộc tính của UCI Online Retail trước xử lý',
 ['Thuộc tính','Kiểu và đơn vị','Ý nghĩa và vai trò trong đề tài'],[
 ['InvoiceNo','Mã định danh','Mã hóa đơn; tiền tố C chỉ hóa đơn hủy. Dùng nhận diện giao dịch hủy, không làm đặc trưng số.'],
 ['StockCode','Mã định danh','Mã hàng; có 4.070 mã phân biệt trong nguồn. Dùng khóa tổng hợp theo sản phẩm.'],
 ['Description','Văn bản','Mô tả hàng hóa; thiếu 1.454 dòng. Không sử dụng nội dung văn bản trong hai mô hình đang đối sánh.'],
 ['Quantity','Số nguyên; sản phẩm/dòng','Số lượng ghi nhận trên dòng hóa đơn; có giá trị âm. Sau quy tắc hợp lệ, tổng hợp thành lượng bán tuần.'],
 ['InvoiceDate','Ngày và giờ','Thời điểm lập hóa đơn. Dùng sắp xếp, gộp tuần và sinh đặc trưng lịch.'],
 ['UnitPrice','Số thực; GBP/sản phẩm','Đơn giá của dòng giao dịch. Có giá âm và giá bằng 0 cần kiểm tra trước tổng hợp.'],
 ['CustomerID','Mã định danh','Mã khách hàng; thiếu 135.080 dòng. Không dùng làm đầu vào Transformer/ARIMAX.'],
 ['Country','Phân loại','Quốc gia của khách hàng; 38 giá trị. Không phải biến ngoại sinh trong cấu hình đang đối sánh.']], [3.0,3.3,9.7])
nodes.append(para('Nguồn định nghĩa thuộc tính: UCI [2]. Số dòng thiếu được đếm trực tiếp từ tệp gốc; không suy từ mô tả tổng quan của trang dữ liệu. Một dòng hóa đơn không tương đương một đơn hàng hay một sản phẩm bán được.'))
nodes+=table('Bảng 2.5 Thuộc tính lượng bán và giá trong M5 trước xử lý',
 ['Bảng nguồn','Thuộc tính','Kiểu và ý nghĩa'],[
 ['Lượng bán','id','Mã chuỗi sản phẩm–cửa hàng và hậu tố phiên bản. Không dùng như biến liên tục.'],
 ['Lượng bán','item_id','Mã sản phẩm; 3.049 sản phẩm. Kết hợp store_id để nhận diện chuỗi.'],
 ['Lượng bán','dept_id / cat_id','Mã ngành hàng / nhóm hàng; 7 ngành và 3 nhóm. Có trong nguồn nhưng chưa dùng làm đặc trưng mô hình đang đối sánh.'],
 ['Lượng bán và giá','store_id','Mã cửa hàng; 10 cửa hàng. Khóa ghép, đồng thời xác định chuỗi theo từng cửa hàng.'],
 ['Lượng bán','state_id','Bang CA, TX hoặc WI. Dùng chọn cờ SNAP đúng bang khi tổng hợp lịch.'],
 ['Lượng bán','d_1 … d_1941','1.941 cột số nguyên không âm, mỗi cột là số sản phẩm bán trong một ngày. Ghép với cột d của lịch.'],
 ['Giá','item_id / store_id / wm_yr_wk','Khóa của một mức giá sản phẩm–cửa hàng–tuần Walmart. Không có khóa trùng trong nguồn kiểm tra.'],
 ['Giá','sell_price','Số thực dương, USD/sản phẩm. Giá nguồn theo tuần Walmart, không phải giá giao dịch từng ngày.']], [3.0,4.5,8.5])
nodes.append(para('Nguồn: hướng dẫn M5 [10] và kiểm tra ba tệp nguyên bản. Bảng lượng bán có 30.490 dòng × 1.947 cột, gồm 6 cột định danh và 1.941 cột ngày. Bảng giá có 6.841.121 dòng; mỗi dòng giá được tính một lần trong histogram giá, không nhân lên thành bảy quan sát ngày.'))
nodes+=table('Bảng 2.6 Thuộc tính lịch và cách liên kết dữ liệu M5',
 ['Thuộc tính','Kiểu và ý nghĩa','Cách sử dụng'],[
 ['date / d','Ngày lịch / mã ngày d_i','Liên kết cột lượng bán với ngày thực; nguồn lịch có 1.969 ngày.'],
 ['wm_yr_wk','Mã tuần Walmart','Ghép giá theo tuần gốc trước khi gộp lại theo tuần bắt đầu thứ Hai của đề tài. Hai định nghĩa tuần không được đồng nhất.'],
 ['weekday / wday','Tên thứ / mã thứ 1–7','wday bắt đầu từ thứ Bảy theo lịch M5. Không đưa trực tiếp vào cấu hình dự báo tuần.'],
 ['month / year','Tháng / năm','Đối chiếu lịch; mô hình tuần dùng sin/cos của tháng và số tuần tính từ mốc thứ Hai.'],
 ['event_name_1 / event_type_1','Tên / loại sự kiện thứ nhất','Sinh cờ có sự kiện theo ngày, rồi đếm số ngày có ít nhất một sự kiện trong tuần.'],
 ['event_name_2 / event_type_2','Tên / loại sự kiện thứ hai','Bổ sung sự kiện cùng ngày; không đếm một ngày hai lần trong event_days.'],
 ['snap_CA / snap_TX / snap_WI','Cờ nhị phân hỗ trợ mua hàng theo bang','Chọn bang của cửa hàng, cộng số ngày được phép dùng SNAP trong tuần và chia 7 khi đưa vào Transformer.']], [5.0,4.6,6.4])
nodes.append(para('Nguồn: [10]. Ô trống trong các cột sự kiện thể hiện không ghi nhận sự kiện ở vị trí tương ứng, không tự động được xem là lỗi dữ liệu. SNAP là chương trình hỗ trợ mua thực phẩm, không phải nhãn khuyến mãi của người bán. Dữ liệu không có giá vốn, tồn kho hay cờ khuyến mãi thực đã xác nhận.'))
insert(anchor,nodes)

# Raw EDA precedes the existing processed EDA in section 2.3.
anchor=find('Phân tích mô tả được thực hiện trên dữ liệu đã kiểm tra tính nhất quán. UCI có 182.898 bản ghi sản phẩm–tuần, trong đó 97.406 bản ghi quan sát hợp lệ. M5 có 6.596.591 quan sát hợp lệ trong tổng số 8.052.113 bản ghi; 1.589.024 quan sát có lượng bán bằng 0, tương đương 24,09% số quan sát hợp lệ. Các thống kê này mô tả toàn bộ dữ liệu, còn các độ đo dự báo được tính riêng trên tập kiểm thử.')
nodes=[para('Dữ liệu nguồn trước làm sạch','Heading 3'),
 para('Phân tích ban đầu giữ nguyên toàn bộ dòng nguồn: chưa loại giao dịch hủy, số lượng âm, giá không dương, dòng trùng hoặc ngoại lệ; chưa chọn SKU theo tập huấn luyện và chưa điền giá thiếu. Việc cộng theo tháng/ngày hoặc ghép lịch trong các hình chỉ phục vụ mô tả nguồn, không thay đổi quy trình huấn luyện. Các thống kê toàn thời gian ở đây không được dùng để chọn siêu tham số hay ước lượng bộ chuẩn hóa.')]
nodes+=table('Bảng 2.8 Thống kê quy mô và chất lượng dữ liệu gốc',
 ['Nội dung','UCI Online Retail','M5'],[
 ['Phạm vi lượng bán','541.909 dòng hóa đơn; 4.070 mã hàng','30.490 chuỗi × 1.941 ngày = 59.181.090 quan sát ngày'],
 ['Thời gian có lượng bán','01/12/2010–09/12/2011','29/01/2011–22/05/2016'],
 ['Phạm vi giá và lịch','Giá trên từng dòng hóa đơn; GBP','6.841.121 dòng giá; lịch 1.969 ngày đến 19/06/2016; USD'],
 ['Lượng bán bằng 0 / âm','0 / 10.624 dòng','40.241.819 quan sát bằng 0 (68,00%); không có lượng âm'],
 ['Giá bằng 0 / âm','2.515 / 2 dòng','0 / 0 trong các dòng giá có sẵn'],
 ['Ô thiếu hoặc giá vắng khi ghép','CustomerID: 135.080; Description: 1.454','Không thiếu ô lượng bán; 12.299.413 quan sát ngày không ghép được giá'],
 ['Dấu hiệu trùng lặp','5.268 dòng dư trùng hoàn toàn tám thuộc tính','0 khóa sản phẩm–cửa hàng trùng; 0 khóa giá trùng'],
 ['Khoảng giá ghi nhận','−11.062,06 đến 38.970 GBP','0,01 đến 107,32 USD']], [4.4,5.8,5.8])
nodes.append(para('Nguồn: tính lại từ các tệp UCI/M5 nguyên bản đã xác minh. Dòng trùng dư được đếm sau lần xuất hiện đầu tiên, chưa khẳng định là giao dịch sai. Các dấu hiệu UCI có thể chồng lấp nên không cộng chúng thành tổng số dòng phải loại. Với M5, thiếu bản ghi giá sau phép ghép khác với ô sell_price bị trống trong bảng giá.'))
nodes+=figure('uci_raw_distribution','Hình 2.1 Phân bố số lượng và đơn giá UCI trước làm sạch',
 'Mỗi biểu đồ sử dụng đủ 541.909 dòng. Trục ngang dùng biến đổi giữ dấu sign(x) × log₁₀(1 + |x|), trục dọc là số đếm trên thang log; không cắt bỏ phần đuôi. Trung vị số lượng là 3, phân vị 99% là 100, nhưng hai cực trị đạt −80.995 và 80.995. Trung vị đơn giá là 2,08 GBP, trong khi giá âm và giá rất lớn vẫn xuất hiện. Đây là căn cứ kiểm tra tính hợp lệ và ngoại lệ, chưa phải bằng chứng mọi giá trị lớn đều sai.')
nodes+=figure('uci_raw_time','Hình 2.2 Số dòng giao dịch số lượng và giá UCI theo thời gian nguồn',
 'Các đường tổng số lượng dương và trị tuyệt đối số lượng âm được tách riêng để tránh che khuất hoàn/hủy và các điều chỉnh khác. Đây là tổng số lượng ghi nhận, chưa phải lượng bán hợp lệ sau xử lý. Tháng 12/2011 chỉ có dữ liệu đến ngày 09 nên không so trực tiếp tổng tháng này với một tháng đủ ngày. Trung vị đơn giá trên tất cả mặt hàng còn chịu ảnh hưởng cơ cấu mặt hàng và số dòng giao dịch, không đại diện biến động giá của một SKU cố định.')
nodes+=figure('uci_raw_quality','Hình 2.3 Giá trị thiếu và dấu hiệu cần kiểm tra trong UCI gốc',
 'CustomerID thiếu 24,93% và Description thiếu 0,27% số dòng, nhưng hai trường này không phải đầu vào trực tiếp của Transformer/ARIMAX nên không có căn cứ loại mọi dòng chỉ vì thiếu chúng. Nguồn có 9.288 dòng hóa đơn bắt đầu bằng C và 10.624 dòng có số lượng âm; hai con số khác nhau cho thấy không thể đồng nhất mọi lượng âm với riêng giao dịch mang mã hủy. Các tỷ lệ trong hình tính trên 541.909 dòng và các nhóm có thể giao nhau.')
nodes+=figure('m5_raw_distribution','Hình 2.4 Phân bố lượng bán ngày và giá tuần M5 trước làm sạch',
 'Histogram lượng bán tính trên đủ 59.181.090 quan sát sản phẩm–cửa hàng–ngày; histogram giá tính trên 6.841.121 bản ghi sản phẩm–cửa hàng–tuần Walmart. Cả hai dùng log₁₀(1 + x) cho trục ngang và thang log cho số đếm. Lượng bán lớn nhất là 763 sản phẩm/ngày; giá có trung vị 3,47 USD và lớn nhất 107,32 USD. Hai histogram có độ hạt khác nhau nên không ghép từng cột thành quan hệ nhân quả giá–cầu.')
nodes+=figure('m5_raw_time','Hình 2.5 Lượng bán giá và độ phủ giá M5 theo thời gian nguồn',
 'Tổng lượng bán được cộng trên toàn bộ 30.490 chuỗi từng ngày, còn giá là trung vị của các bản ghi có sẵn trong từng tuần Walmart. Nguồn lượng bán dừng ở 22/05/2016; giá và lịch còn phủ đến giai đoạn sau đó, không tạo thêm nhãn lượng bán cho 28 ngày chưa có trong tệp lượng bán. Độ phủ giá tăng rõ theo thời gian, vì vậy một phần biến động tổng lượng bán có thể đi cùng thay đổi phạm vi mặt hàng có giá. Không suy ra tác động của việc tăng giá từ hai đường tổng hợp này.')
nodes+=figure('m5_raw_quality','Hình 2.6 Lượng bán bằng không và tình trạng có giá trong M5 gốc',
 'Có 40.241.819 quan sát lượng bán bằng 0, chiếm 68,00% toàn bộ quan sát ngày. Trong đó 27.942.406 quan sát có giá và 12.299.413 quan sát không ghép được giá; nhóm thứ hai chiếm 20,78% toàn bộ quan sát. Phép ghép dùng đúng sản phẩm, cửa hàng và mã tuần của ngày. Không có giá có thể liên quan mặt hàng chưa được bán ở giai đoạn đó; không được coi tất cả các số 0 này là cầu bằng 0 tại một mức giá đã biết. Ngay cả khi có giá, lượng bán quan sát vẫn chưa đo được cầu tiềm ẩn nếu thiếu thông tin tồn kho.')
nodes.append(para('Dữ liệu sau xử lý và tổng hợp theo tuần','Heading 3'))
insert(anchor,nodes)

# Model features and hyperparameters: add after the existing initial-survey tables.
anchor=find('Phân tích độ phức tạp')
nodes=[para('Đặc trưng đầu vào của Transformer và ARIMAX','Heading 3'),
 para('Bảng 3.6 mô tả đúng cấu hình đối sánh mở rộng ở Chương 5 và mô hình ARIMAX dùng trong nền tảng. Transformer tái dựng từ Song [1, mục 3.2] nhận lịch sử 12 tuần với 9 đặc trưng mỗi tuần, cùng 8 đặc trưng của tuần cần dự báo; đầu ra là lượng bán chuẩn hóa của một tuần. ARIMAX được ước lượng riêng cho từng chuỗi, sử dụng lượng bán lịch sử làm biến nội sinh và giá làm biến ngoại sinh. Cả hai không nhận lượng bán thực của tuần cần dự báo làm đầu vào.')]
nodes+=table('Bảng 3.6 Đặc trưng đầu vào của Transformer và ARIMAX',
 ['Đặc trưng hoặc thành phần','Transformer','ARIMAX'],[
 ['Lượng bán q','12 giá trị q của các tuần t−12 đến t−1; chuẩn hóa bằng trung bình và độ lệch chuẩn train của từng chuỗi.','Chuỗi lượng bán train để ước lượng; dự báo một bước dùng lượng bán quan sát tuần t−1. Chuẩn hóa riêng từng chuỗi.'],
 ['Giá p','12 giá lịch sử và giá tuần t. Giá ứng viên khi chọn giá; giá quan sát khi chấm dự báo có điều kiện.','Chuỗi giá train là biến ngoại sinh; phương trình dự báo dùng giá t và giá t−1, chuẩn hóa bằng thống kê train.'],
 ['Tháng','Hai đặc trưng sin(2πm/12), cos(2πm/12) cho từng tuần lịch sử và tuần t.','Không sử dụng làm biến ngoại sinh trong cấu hình hiện tại.'],
 ['Số tuần trong năm','Hai đặc trưng sin(2πw/52,18), cos(2πw/52,18), tính từ mốc tuần.','Không sử dụng làm biến ngoại sinh trong cấu hình hiện tại.'],
 ['Số ngày có sự kiện','M5: số ngày có ít nhất một sự kiện trong tuần / 7. UCI: vị trí này bằng 0 vì nguồn không có cờ sự kiện tương ứng.','Không sử dụng.'],
 ['Số ngày SNAP','M5: số ngày SNAP theo bang của cửa hàng / 7. UCI: bằng 0.','Không sử dụng.'],
 ['Cờ khuyến mãi','Có một vị trí đầu vào nhưng bằng 0 ở cả hai nguồn vì không có nhãn khuyến mãi thực. Không thay bằng dấu hiệu giảm giá.','Không sử dụng.'],
 ['Mã sản phẩm và cửa hàng','Dùng chọn chuỗi và bộ chuẩn hóa; không có embedding SKU/cửa hàng trong mạng này.','Khóa chọn mô hình riêng theo sản phẩm–cửa hàng; không đưa mã thành số liên tục.'],
 ['Mốc thời gian và cờ quan sát','Dùng tạo cửa sổ, chia tập và chọn nhãn hợp lệ; cờ quan sát không phải kênh đầu vào của mạng.','Dùng giữ đúng thứ tự lịch; lượng bán chưa xác nhận được giữ thiếu khi ước lượng, không nén mất khoảng tuần.'],
 ['Nhãn cần dự báo','z-score của lượng bán tuần t trong huấn luyện; hoàn nguyên và chặn dưới 0 trước khi tính chỉ số.','Lượng bán tuần t; dự báo hoàn nguyên và chặn dưới 0. Đây là nhãn, không phải đặc trưng biết trước.']], [3.1,6.45,6.45])
nodes.append(para('Các nhóm lịch sử gồm 1 lượng bán + 1 giá + 2 đặc trưng tháng + 2 đặc trưng tuần + 1 sự kiện + 1 SNAP + 1 khuyến mãi = 9 kênh. Nhánh hiện tại bỏ lượng bán nên còn 8 kênh. Kênh bằng 0 chỉ giữ nhất quán kích thước, không mang thông tin mới. UCI không có ba nhóm sự kiện, SNAP, khuyến mãi như M5. Không đồng nhất danh sách trường nguồn ở Chương 2 với các đầu vào thực sự này.'))
nodes.append(para('Sau nhúng tuyến tính 9→128 và cộng vị trí học được, Transformer đi qua bốn lớp encoder, lấy biểu diễn của tuần lịch sử cuối, chuẩn hóa rồi ghép với 8 đặc trưng hiện tại. Mạng đầu ra có chiều 136→128→1 với ReLU ở lớp ẩn. Đây là cách tái dựng của đề tài; bài Song không công bố đầy đủ mọi chiều của mạng đầu ra. Với ARIMAX, nếu z là lượng bán chuẩn hóa và x là giá chuẩn hóa thì dự báo phục vụ có dạng: ẑₜ = c + φ(zₜ₋₁ − βxₜ₋₁) + βxₜ. Mô hình chỉ có một thành phần tự hồi quy, một hệ số giá và hằng số; không có encoder hoặc cơ chế attention.'))
nodes+=[para('Mặc định và căn cứ chọn kiến trúc Transformer','Heading 3'),
 para('Mặc định trong các bảng sau được đối chiếu với PyTorch 2.9.1 và statsmodels 0.15.0 của môi trường thực nghiệm [8, 11–13]. “Không có” nghĩa là thư viện yêu cầu truyền giá trị hoặc tham số thuộc quy trình do đề tài đặt ra. Không dùng giá trị trong ví dụ tài liệu làm mặc định. Các lý do về kích thước và chi phí là lập luận thiết kế; khi chưa có khảo sát độ nhạy, chúng không chứng minh cấu hình là tối ưu.')]
nodes+=table('Bảng 3.7 Mặc định và giá trị kiến trúc Transformer được sử dụng',
 ['Tham số','Mặc định thư viện','Giá trị sử dụng','Căn cứ và lý do'],[
 ['Cửa sổ lịch sử L','Không có','12 tuần','Kế thừa Song [1, mục 3.2], giữ khoảng ba tháng ngữ cảnh và cùng phạm vi đối sánh. Chưa thử nhiều L.'],
 ['Số lớp encoder','Không có; bắt buộc khai báo','4','Song [1, mục 3.5]. Giữ kiến trúc khi tái dựng phương pháp tham khảo; chưa chứng minh 4 lớp tốt nhất.'],
 ['Chiều nhúng d_model','Không có; bắt buộc khai báo','128','Song [1, mục 3.5]. Dùng chung cho hai nguồn, kiểm soát quy mô mạng.'],
 ['Số head','Không có; bắt buộc khai báo','8','Song [1, mục 3.5]. 128 chia hết cho 8, tương ứng 16 chiều/head. Đây là điều kiện cấu trúc, không phải kết quả tinh chỉnh.'],
 ['Chiều feedforward','2.048 [11]','512','Bài không nêu rõ. Đề tài dùng 4 × 128, giảm số tham số và chi phí so với mặc định; chưa có ablation 512/2.048.'],
 ['Dropout','0,1 [11]','0,1','Giữ mặc định thư viện để regularization. Không trích 0,1 thành thông số công bố của Song vì bài không nêu rõ.'],
 ['Hàm kích hoạt encoder','ReLU [11]','ReLU','Giữ mặc định triển khai; bài chưa mô tả rõ hàm kích hoạt encoder.'],
 ['Lớp đầu ra','Không có','136→128→1','Ghép 128 chiều lịch sử với 8 đặc trưng hiện tại. Lớp ẩn 128 là lựa chọn tái dựng, không phải số đã được bài xác nhận.']], [3.2,3.0,2.7,7.1])
nodes.append(para('Bài Song còn mô tả mã vị trí học được và khởi tạo Xavier [1, mục 3.2 và 3.5]. Trong bản tái dựng, các lớp tuyến tính được khởi tạo Xavier, còn mã vị trí được khởi tạo chuẩn với độ lệch chuẩn 0,02. Độ lệch chuẩn 0,02 là chi tiết triển khai của đề tài, không phải siêu tham số đã công bố trong bài.'))
nodes+=[para('Mặc định và lựa chọn khi huấn luyện Transformer','Heading 3')]
nodes+=table('Bảng 3.8 Mặc định và cấu hình huấn luyện Transformer trong lượt mở rộng',
 ['Tham số','Mặc định thư viện','Giá trị sử dụng','Căn cứ và lý do'],[
 ['Bộ tối ưu','Không có bộ tối ưu mặc định của mạng','Adam','Kế thừa Song [1, mục 3.5]; không so sánh các bộ tối ưu khác.'],
 ['Learning rate','Adam: 0,001 [12]','Thử 0,001 và 0,0003; chọn 0,001 cho UCI và M5','0,001 cũng là giá trị Song công bố. Được chọn bằng RMSE validation tại seed 42; bằng chứng ở Bảng 3.10.'],
 ['Adam β₁ / β₂ / ε','0,9 / 0,999 / 10⁻⁸ [12]','Giữ các mặc định','Không khai báo đè trong lượt chạy. Chưa khảo sát độ nhạy của các giá trị này.'],
 ['Weight decay','Adam: 0 [12]','0','Giữ mặc định; không gọi đây là regularization L2 đã được tinh chỉnh.'],
 ['Kích thước lô huấn luyện','Không có mặc định chung cho thuật toán','UCI: 512; M5: 4.096','Lựa chọn triển khai theo quy mô dữ liệu và bộ nhớ GPU. Bài không nêu đủ lô pretrain; không nhầm với batch phản hồi 32. Chưa so các batch công bằng.'],
 ['Ngân sách và dừng sớm','Không có','Tối đa 30 epoch; xét dừng từ epoch 5; patience = 5','Giới hạn tài nguyên và dừng sau 5 epoch không cải thiện RMSE validation. Epoch tốt nhất vẫn có thể nhỏ hơn 5. Không chọn epoch bằng test.'],
 ['Chặn chuẩn gradient','Không tự bật','Chuẩn tối đa 1,0','Biện pháp ổn định cập nhật của đề tài; bài không công bố rõ và chưa có ablation có/không clipping.'],
 ['Loss và tiêu chí chọn','Không tự chọn','Huấn luyện: MSE trên z-score; chọn: RMSE validation ở đơn vị gốc','MSE kế thừa [1, mục 3.2]; dùng RMSE lượng bán thực để chọn cấu hình phù hợp chỉ số báo cáo.'],
 ['Seed lựa chọn và lặp lại','Không cố định sẵn','Chọn LR: 42; lặp: 42, 123, 456, 789, 1024','Bài dùng seed 42 cho khởi tạo và 5 lượt định giá [1, mục 3.5]. Đề tài bổ sung 5 seed dự báo để mô tả biến động.']], [3.2,3.0,3.3,6.5])
nodes.append(para('Các tham số được fit trên train; validation dùng chọn learning rate và mốc lưu trọng số. Lượt mở rộng này không fit lại Transformer trên train cộng validation. Với M5, huấn luyện dùng BF16 khi GPU hỗ trợ, còn validation và dự báo kiểm thử dùng FP32; đây là cấu hình tính toán của lượt chạy, không phải cấu hình phần cứng A100 của bài tham khảo.'))

rows=[]
for dataset in ['uci','m5']:
    selection=evidence[dataset]['selection']
    for candidate in selection['candidates']:
        lr=candidate['identity']['lr']; rmse=candidate['validation_rmse']
        rows.append([dataset.upper(),str(lr).replace('.',','),f'{rmse:.3f}'.replace('.',','),
                     str(candidate['best_epoch']),str(candidate['epochs_run']),
                     'Được chọn' if lr==selection['learning_rate'] else 'Không chọn'])

# Keep numbering sequential: ARIMAX table 3.9 precedes validation evidence 3.10.
nodes+=[para('Mặc định và căn cứ chọn ARIMAX','Heading 3'),
 para('ARIMAX ở đây là hồi quy có sai số ARIMA, được ước lượng bằng SARIMAX của statsmodels [8, 13]. Bài Song khảo sát ARIMA nhưng không công bố cấu hình ARIMAX dùng giá tương ứng với mô hình của đề tài. Vì vậy không lấy bậc ARIMAX, số vòng ước lượng hay điều kiện đủ dữ liệu dưới đây làm thông số được kế thừa từ bài.')]
nodes+=table('Bảng 3.9 Mặc định và cấu hình ARIMAX của đề tài',
 ['Tham số','Mặc định thư viện','Giá trị sử dụng','Căn cứ và lý do'],[
 ['Bậc (p,d,q)','(1,0,0) [8]','(1,0,0)','Giữ mô hình bậc thấp, thuận tiện dự báo một bước và giải thích. Trùng mặc định thư viện; chưa grid search hoặc chọn bằng AIC/BIC nên không khẳng định bậc tối ưu.'],
 ['Bậc mùa vụ (P,D,Q,s)','(0,0,0,0) [8]','(0,0,0,0)','Không thêm khối mùa vụ; giữ mô hình gọn cho nhiều chuỗi. Chưa kiểm chứng cấu hình mùa vụ khác.'],
 ['Hằng số trend','None [8]','Có hằng số c','Cho phép mức nền của phần tự hồi quy khác 0. Đây là lựa chọn của đề tài; chưa so có/không hằng số.'],
 ['Biến ngoại sinh exog','None [8]','Giá chuẩn hóa của cùng tuần','Đưa giá vào mô hình cầu. Dự báo dùng giá quan sát hoặc giá ứng viên, không dùng lượng bán tương lai.'],
 ['Ràng buộc dừng','enforce_stationarity = True [8]','Giữ True','Ràng buộc thành phần AR ổn định. Không ràng buộc dấu âm cho hệ số giá, không chứng minh quan hệ nhân quả giá–cầu.'],
 ['Bộ giải và số vòng','L-BFGS; maxiter = 50 [13]','Giữ L-BFGS; tối đa 50 vòng','Giữ ngân sách ước lượng hữu hạn trên nhiều chuỗi. Không có hội tụ hoặc tham số không hữu hạn thì không nhận mô hình. Đây không phải 50 epoch.'],
 ['Số cặp quan sát liền kề tối thiểu','Không có trong SARIMAX','12 cặp tuần liên tiếp có lượng bán quan sát','Quy tắc đủ dữ liệu của đề tài để tránh ước lượng chuỗi quá thưa. 12 cặp khác 12 tuần lookback của Transformer và không phải bảo đảm thống kê.'],
 ['Biến thiên lượng bán và giá','Không có ngưỡng tương ứng tự đặt','Không nhận độ lệch chuẩn lượng bán ≤ 10⁻⁸; không nhận khoảng giá trên cặp quan sát ≤ 10⁻⁸','Tránh bài toán suy biến khi lượng bán hoặc giá hằng. Ngưỡng là dung sai số học, không phải tham số được tối ưu bằng test.'],
 ['Chuẩn hóa và phạm vi fit','Không tự chuẩn hóa hoặc chia tập','z-score riêng chuỗi; chỉ dùng train','Giảm chênh lệch thang lượng bán và giá. Tập xác thực/kiểm thử không được dùng tính trung bình hoặc độ lệch chuẩn.']], [3.3,3.1,3.2,6.4])
nodes.append(para('ARIMAX không có learning rate, batch size hay số epoch như mạng nơ-ron. Các hệ số c, φ, β và phương sai nhiễu là tham số được ước lượng, không phải siêu tham số tự chọn. Khi ARIMAX không đủ điều kiện, phép đối sánh M5 dùng tuần trước làm dự phòng. Trong lượt mở rộng, phương án của nền tảng trên UCI là trung bình bốn tuần; ARIMAX phục vụ M5. Kết quả có dự phòng cần ghi tỷ lệ sử dụng, không được gọi toàn bộ là ARIMAX thuần.'))
nodes+=[para('Bằng chứng lựa chọn và giới hạn của tinh chỉnh','Heading 3')]
nodes+=table('Bảng 3.10 Kết quả chọn learning rate Transformer bằng validation tại seed 42',
 ['Nguồn','LR','RMSE val','Epoch tốt nhất','Epoch đã chạy','Quyết định'],rows,[1.5,2.0,2.5,2.4,2.4,5.2])
nodes.append(para('RMSE trong Bảng 3.10 có đơn vị sản phẩm/chuỗi–tuần và chỉ dùng so ứng viên trong cùng một nguồn. UCI chọn 0,001 vì 113,021 nhỏ hơn 113,971; M5 chọn 0,001 vì 9,022 nhỏ hơn 9,193. Việc cùng chọn 0,001 với bài Song là kết quả đối chiếu validation của hai ứng viên, không chỉ là sao chép cấu hình. Bảng này không sử dụng kết quả test để xếp ứng viên.'))
nodes.append(para('Qua năm seed, epoch lưu trọng số tốt nhất của UCI nằm trong 1–5 và của M5 trong 2–17; số epoch thực chạy lần lượt là 6–10 và 7–22. Tất cả các lượt được kiểm tra dừng trước trần 30 epoch theo quy tắc patience. Điều này xác nhận cách thực hiện dừng sớm trong ngân sách đã đặt, chưa chứng minh không còn cấu hình hoặc chế độ học tốt hơn.'))
nodes.append(para('Căn cứ lựa chọn được chia thành ba mức: kế thừa trực tiếp kiến trúc/loss/Adam từ Song; giữ mặc định hoặc đặt quy tắc triển khai để ổn định và kiểm soát chi phí; lựa chọn có số liệu validation như learning rate. Các giá trị 512 cho feedforward, dropout 0,1, lô 512/4.096, clipping 1,0 và bậc ARIMAX hiện chưa có khảo sát độ nhạy đầy đủ. Báo cáo không dùng chúng để khẳng định tối ưu toàn cục. Nếu khảo sát tiếp, phải chọn bằng validation trên train giữ nguyên, ghi chi phí và tỷ lệ chuỗi đủ điều kiện, rồi đánh giá một lần trên tập tương lai độc lập.'))
insert(anchor,nodes)

# Update the section introduction to acknowledge both stages and new evidence.
p=next(p for p in doc.paragraphs if p.text.startswith('Các bảng 3.2–3.5 trình bày'))
replace_text(p,'Các bảng 3.2–3.5 trình bày cấu hình khảo sát ban đầu và các thành phần phục vụ. Các bảng 3.6–3.10 bổ sung đặc trưng đầu vào, mặc định thư viện, cấu hình đã thực hiện và bằng chứng lựa chọn của lượt đối sánh mở rộng ở Chương 5. Các thông số giữ cố định được phân biệt với thông số có lựa chọn bằng validation; không tuyên bố mọi giá trị đều đã được tối ưu. Cấu hình đối sánh tổng thể được nêu ở Bảng 5.9.')

# Restore the missing primary-paper bibliography item and add official API sources.
anchor=next(p for p in doc.paragraphs if p.text.lstrip().startswith('[2] Chen'))
insert(anchor,[para('[1] Song, C. (2026). Research on the application of deep learning in E-commerce dynamic pricing and demand forecasting. Discover Computing, 29, 776. https://doi.org/10.1007/s10791-026-10745-2. Tham khảo mục 3.2 và 3.5 cho Transformer; mục 4.1 cho dữ liệu và đánh giá.')])
anchor=next((p for p in doc.paragraphs if p.text.strip()=='Google.com'),None)
refs=[
 '[10] M5 Competition (2020). Competitors’ Guide, bản ngày 10/03/2020, mục The dataset, tr. 3–5. https://storage.googleapis.com/kaggle-forum-message-attachments/772349/15032/M5-Competitors-Guide-Final-10-March-2020.pdf. Truy cập 28/11/2026.',
 '[11] PyTorch. Tài liệu phiên bản 2.9: TransformerEncoderLayer và TransformerEncoder. https://docs.pytorch.org/docs/2.9/generated/torch.nn.TransformerEncoderLayer.html ; https://docs.pytorch.org/docs/2.9/generated/torch.nn.TransformerEncoder.html. Truy cập 28/11/2026.',
 '[12] PyTorch. Tài liệu phiên bản 2.9: Adam. https://docs.pytorch.org/docs/2.9/generated/torch.optim.Adam.html. Truy cập 28/11/2026.',
 '[13] statsmodels. Tài liệu phiên bản 0.15.0: SARIMAX.fit. https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.sarimax.SARIMAX.fit.html. Truy cập 28/11/2026.'
]
if anchor:
    insert(anchor,[para(r) for r in refs]);anchor._p.getparent().remove(anchor._p)
else:
    for r in refs:para(r)

# Match table geometry to the report body without inheriting its first-line
# indent. Remove the original terminal page break and use compact bibliography
# paragraphs to avoid an isolated final citation or a blank final page.
while doc.paragraphs and not doc.paragraphs[-1].text.strip():
    last=doc.paragraphs[-1]
    if last._p.xpath('./w:pPr/w:sectPr') or last._p.xpath('.//w:drawing'):break
    last._p.getparent().remove(last._p)
in_refs=False
for p in doc.paragraphs:
    if p.style.name=='Heading 1' and p.text=='TÀI LIỆU THAM KHẢO':in_refs=True;continue
    if in_refs:
        p.alignment=WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.first_line_indent=Cm(0)
        p.paragraph_format.line_spacing=1.15
        p.paragraph_format.space_after=Pt(6)
        p.paragraph_format.keep_together=True
        for r in p.runs:font(r,12)

assert [etree.tostring(n) for n in section21(doc)]==original_xml,'Preserved 2.1 XML changed'
assert signature(section21(doc))==original_sig
for hist,n in [('uci_raw_quantity_hist',541909),('uci_raw_price_hist',541909),
               ('m5_raw_quantity_hist',59181090),('m5_raw_price_hist',6841121)]:
    import csv
    with (HERE/(hist+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        assert sum(int(r['count']) for r in csv.DictReader(f))==n
settings=doc.settings._element
update=settings.find(qn('w:updateFields'))
if update is None:update=OxmlElement('w:updateFields');settings.append(update)
update.set(qn('w:val'),'true')
DEST.parent.mkdir(parents=True,exist_ok=True);doc.save(DEST)
check=Document(DEST)
assert signature(section21(check))==original_sig
(HERE/'build_verification.json').write_text(json.dumps({
    'source':str(SOURCE),'output':str(DEST),'section21_xml_unchanged_before_native_word_refresh':True,
    'section21_text_and_table_shape_unchanged':True,'new_figures':6,'new_tables':9,
    'histogram_counts_verified':True,'tables_after':len(check.tables),
    'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest()},indent=2),encoding='utf-8')
print(DEST)
