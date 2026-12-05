"""Add completed daily Lazada results; preserve prior three-day evidence."""
from pathlib import Path
from copy import deepcopy
import hashlib,json
import numpy as np
import pandas as pd
from lxml import etree
from docx import Document
from docx.shared import Cm,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RUN=ROOT/'experiments/artifacts/lazada_daily_v2'
SOURCE=HERE/'source_original.docx'
DEST=ROOT/'output/documents/CT25502-02_final-them-doi-sanh-lazada.docx'
doc=Document(SOURCE)
summary=pd.read_csv(RUN/'metrics_summary.csv');summary=summary.loc[summary.split.eq('test')].set_index('method')
manifest=json.loads((RUN/'manifest.json').read_text(encoding='utf-8'))
verified=json.loads((RUN/'verification.json').read_text(encoding='utf-8'))
assert verified['complete'] and verified['all_methods_same_keys'] and verified['common_test_rows']==489
assert not verified['test_labels_capped']
ORDER=['naive_last','mean_7','ols_fallback','arimax_fallback','xgboost','lstm','transformer']
LABEL=['Ngày trước','Trung bình 7 ngày','OLS + dự phòng','ARIMAX + dự phòng','XGBoost','LSTM','Transformer']


def sha(b):return hashlib.sha256(b).hexdigest()


def section21(d):
    ns=list(d._element.body)
    def txt(n):return ''.join(n.xpath('.//w:t/text()'))
    start=next(i for i,n in enumerate(ns) if n.tag==qn('w:p') and txt(n)=='Các nghiên cứu liên quan')
    end=next(i for i in range(start+1,len(ns)) if ns[i].tag==qn('w:p') and txt(ns[i])=='Dữ liệu sử dụng trong thực nghiệm')
    return ns[start:end]


def table_text(d):return [[[c.text for c in r.cells] for r in t.rows] for t in d.tables]
before21=[etree.tostring(n) for n in section21(doc)]
old_tables=table_text(doc)
old_paragraphs=[p.text for p in doc.paragraphs]
old_captions=[p.text for p in doc.paragraphs if p.style.name in ['ReportFigureCaption','ReportTableCaption']]
old_pictures=[sha(doc.part.related_parts[r].blob) for r in doc._element.xpath('.//a:blip/@r:embed')]


def find(s):return next(p for p in doc.paragraphs if p.text==s)
body_pr=deepcopy(next(p for p in doc.paragraphs if p.text.startswith('Đánh giá Lazada sử dụng 172'))._p.pPr)
heading_num=deepcopy(find('UCI Online Retail một năm')._p.pPr.find(qn('w:numPr')))


def font(r,size=13,bold=False):
    r.font.name='Times New Roman';r.font.size=Pt(size);r.font.color.rgb=RGBColor(0,0,0);r.bold=bold
    rf=r._element.get_or_add_rPr().get_or_add_rFonts()
    for k in ['ascii','hAnsi','eastAsia','cs']:rf.set(qn('w:'+k),'Times New Roman')


def para(s,heading=False):
    p=doc.add_paragraph(style='Heading 3' if heading else 'Normal')
    if heading:p._p.get_or_add_pPr().append(deepcopy(heading_num))
    elif body_pr is not None:p._p.insert(0,deepcopy(body_pr))
    p.paragraph_format.keep_with_next=heading;p.paragraph_format.keep_together=True
    if heading:p.paragraph_format.space_before=Pt(10);p.paragraph_format.space_after=Pt(5)
    font(p.add_run(s),bold=heading);return p


def replace(p,s):
    p.clear();font(p.add_run(s),bold=p.style.name.startswith('Heading'))


def insert(anchor,paragraphs):
    for p in paragraphs:anchor._p.addprevious(p._p if hasattr(p,'_p') else p)


def caption(s,figure=False):
    p=doc.add_paragraph(style='ReportFigureCaption' if figure else 'ReportTableCaption')
    font(p.add_run(s),12,True);p.paragraph_format.keep_with_next=not figure
    p.paragraph_format.keep_together=True;p.paragraph_format.space_before=Pt(6);p.paragraph_format.space_after=Pt(5)
    return p


def table(title,headers,rows,widths):
    t=doc.add_table(rows=1,cols=len(headers));t.autofit=False;t.alignment=WD_TABLE_ALIGNMENT.CENTER
    for col,w in zip(t.columns,widths):col.width=Cm(w)
    borders=OxmlElement('w:tblBorders')
    for edge in ['top','bottom','left','right','insideH','insideV']:
        n=OxmlElement('w:'+edge)
        for k,v in [('val','single'),('sz','5'),('color','D9D9D9')]:n.set(qn('w:'+k),v)
        borders.append(n)
    t._tbl.tblPr.append(borders)
    margin=OxmlElement('w:tblCellMar')
    for side,value in [('top',85),('bottom',85),('left',85),('right',85)]:
        n=OxmlElement('w:'+side);n.set(qn('w:w'),str(value));n.set(qn('w:type'),'dxa');margin.append(n)
    t._tbl.tblPr.append(margin)
    for i,values in enumerate([headers,*rows]):
        row=t.rows[0] if i==0 else t.add_row()
        row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
        if i==0:row._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
        for j,(cell,text,w) in enumerate(zip(row.cells,values,widths)):
            cell.width=Cm(w);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p=cell.paragraphs[0];fmt=p.paragraph_format
            fmt.first_line_indent=Cm(0);fmt.left_indent=Cm(0);fmt.right_indent=Cm(0)
            fmt.space_before=Pt(0);fmt.space_after=Pt(0);fmt.line_spacing=1.08
            fmt.keep_together=True;fmt.keep_with_next=i==0
            p.alignment=WD_ALIGN_PARAGRAPH.LEFT if j==0 or len(headers)<=3 else WD_ALIGN_PARAGRAPH.CENTER
            font(p.add_run(str(text)),11,i==0)
            shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'DDE8F0' if i==0 else ('F7F9FB' if i%2==0 else 'FFFFFF'))
            cell._tc.get_or_add_tcPr().append(shade)
    return [caption(title),t._tbl]


def fig(name,title):
    p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent=Cm(0);p.paragraph_format.keep_with_next=True
    p.paragraph_format.space_after=Pt(2)
    run=p.add_run();run.add_picture(str(HERE/(name+'.png')),width=Cm(15.8))
    for n in run._r.xpath('.//wp:docPr'):n.set('descr',title)
    return [p,caption(title,True)]


def number(x,decimals=3):return f'{float(x):.{decimals}f}'.replace('.',',')
def mean_sd(row,key):
    mean=number(row[key+'_mean'])
    sd=row.get(key+'_sample_std',np.nan)
    return mean+' ± '+number(sd) if pd.notna(sd) else mean


# Preserve historical three-day source; make the temporal scope explicit.
anchor=next(p for p in doc.paragraphs if p.text.startswith('Bộ dữ liệu Lazada bổ sung một nguồn'))
insert(anchor,[para('Nguồn ban đầu tổng hợp theo kỳ ba ngày',True)])
replace(anchor,'Nguồn Lazada ban đầu được bàn giao dưới dạng panel theo kỳ ba ngày. Theo người cung cấp, lượng bán gốc là số sản phẩm bán từng ngày và giá tính bằng VNĐ. Phần này giữ nguyên kết quả kiểm tra panel và dự báo OLS đã được cung cấp. Nguồn ngày được bàn giao bổ sung có phạm vi thời gian khác và được mô tả ở mục tiếp theo; không coi hai bộ là cùng một tập kiểm thử.')
for t in doc.tables:
    if t.cell(0,0).text=='Thuộc tính' and any('Dòng ngày gốc / hợp lệ' in c.text for r in t.rows for c in r.cells):
        target=t.cell(2,1)
        target.text='5.554 / 5.394 theo thông tin lần bàn giao ban đầu; tệp ngày tương ứng của lần này chưa được đối chiếu lại. Nguồn ngày bổ sung được mô tả riêng ở Bảng 2.11.'
        for p in target.paragraphs:
            p.paragraph_format.first_line_indent=Cm(0)
            for r in p.runs:font(r,11)

anchor=find('PHƯƠNG PHÁP VÀ THIẾT KẾ THỰC NGHIỆM')
nodes=[para('Dữ liệu ngày cho đối sánh bổ sung',True),
 para('Lượt bổ sung sử dụng dữ liệu Lazada theo sản phẩm–ngày từ 12/10/2026 đến 22/11/2026. Nguồn có 5.712 dòng, sau kiểm tra giá dương, lượng bán không âm và giữ lần ghi nhận hợp lệ cuối trong cùng sản phẩm–ngày còn 5.552 quan sát của 142 SKU. Những ngày thiếu không được điền lượng bán bằng 0. Thống kê của lượt này được tính từ nguồn ngày mới, không dùng thay các số liệu của panel ba ngày đã bàn giao trước đó.')]
nodes+=table('Bảng 2.11 Phạm vi dữ liệu Lazada theo ngày và tập đánh giá chung',
 ['Nội dung','Giá trị và quy tắc'],[
 ['Nguồn và đơn vị','12/10–22/11/2026; lượng bán tính bằng sản phẩm/ngày, giá VNĐ/sản phẩm.'],
 ['Quy mô','5.712 dòng nguồn; 5.552 quan sát hợp lệ; 142 SKU; 42 ngày lịch, có dữ liệu ở 41 ngày.'],
 ['Chia theo lịch','Train: 12/10–09/11, 29 ngày; validation: 10/11–15/11, 6 ngày; test dự kiến: 16/11–22/11, 7 ngày.'],
 ['Điều kiện chọn SKU','Ít nhất 14 quan sát train và ít nhất một cửa sổ train có đủ 7 ngày lịch sử liên tiếp; 140 SKU đủ điều kiện.'],
 ['Cửa sổ hợp lệ','2.955 cửa sổ train; 692 validation; 489 test. Mọi phương pháp dùng cùng khóa sản phẩm–ngày.'],
 ['Test thực tế','489 quan sát của 136 SKU trong 5 ngày 16/11–20/11. Không yêu cầu mọi SKU đều có nhãn ở cả 5 ngày.'],
 ['Ngày vắng và loại cửa sổ','21/11 không có dữ liệu nguồn; 22/11 không đủ 7 ngày lịch sử liên tiếp do thiếu 21/11. Các khoảng thiếu riêng SKU cũng bị loại theo cùng quy tắc.'],
 ['Độ thưa và cực trị','Trong test, 400/489 nhãn bằng 0 (81,80%), 89 nhãn dương; lượng bán lớn nhất train / validation / test là 1.201 / 600 / 6.']], [4.0,12.0])
nodes.append(para('Các cửa sổ dự báo giữ đúng lịch ngày; không nén các ngày có dữ liệu để biến ngày quan sát trước thành ngày liền trước. Mẫu chỉ được chấm khi ngày mục tiêu và bảy ngày lịch trước đều có lượng bán, giá hợp lệ. Giá của ngày mục tiêu được cung cấp như một điều kiện biết trước. Lượng bán ngày mục tiêu không tham gia đầu vào; ở chế độ cuốn chiếu, lượng bán của những ngày kiểm thử đã qua có thể dùng làm lịch sử cho ngày sau.'))
nodes+=fig('lazada_daily_data','Hình 2.11 Phân bố lượng bán giá và độ phủ dữ liệu Lazada theo ngày')
nodes.append(para('Hình 2.11 mô tả 5.552 quan sát ngày đã được kiểm tra, chưa hạ trần đột biến. Lượng bán bằng 0 chiếm 84,40% toàn panel, khác tỷ lệ 81,80% của các cửa sổ test hợp lệ. Hai vạch dọc đánh dấu bắt đầu validation và test. Độ phủ cửa sổ giảm sau các ngày thiếu; phần đuôi lượng bán tập trung ở train/validation, trong khi test rất ngắn và ít lượng bán dương. Do đó, chênh lệch sai số giữa validation và test còn phản ánh sự khác nhau của phân bố nhãn.'))
insert(anchor,nodes)

# Ch.5: retain original OLS check, then add an independently scoped daily benchmark.
anchor=next(p for p in doc.paragraphs if p.text.startswith('Đánh giá Lazada sử dụng 172 dự báo'))
insert(anchor,[para('Kiểm tra đầu ra OLS theo kỳ ba ngày',True)])
anchor=find('Giới hạn của bằng chứng thực nghiệm')
nodes=[para('Đối sánh các phương pháp dự báo theo ngày',True),
 para('Bảy phương pháp được huấn luyện hoặc áp dụng lại trên nguồn Lazada theo ngày, gồm ngày trước, trung bình bảy ngày, OLS, ARIMAX, XGBoost, LSTM và Transformer. Đây là dự báo một ngày với giá ngày mục tiêu đã biết; không chuyển nguyên trọng số từ UCI/M5, không đánh giá doanh thu tối ưu giá và không so trực tiếp điểm số với Bảng 5.13 theo kỳ ba ngày. Đặc trưng và bộ chuẩn hóa chỉ được ước lượng từ train; validation chọn cấu hình, test giữ nguyên nhãn gốc, không loại hoặc hạ trần đột biến.')]
nodes+=table('Bảng 5.14 Đặc trưng và cấu hình của các phương pháp trên Lazada theo ngày',
 ['Phương pháp','Đặc trưng hoặc cấu trúc','Cấu hình thực hiện'],[
 ['Ngày trước / trung bình 7 ngày','Lượng bán ngày t−1 hoặc trung bình của 7 ngày lịch trước t.','Không fit tham số; cùng quy tắc cửa sổ và tập test với các mô hình.'],
 ['OLS + dự phòng','Hồi quy log(1 + lượng bán) theo log(giá) và xu hướng ngày, riêng từng SKU.','Fit trên train; không đủ hạng thiết kế thì dùng trung bình 7 ngày.'],
 ['ARIMAX + dự phòng','Lượng bán nội sinh, giá ngoại sinh; bậc (1,0,0) có hằng số, chuẩn hóa tuyến tính riêng SKU.','Ít nhất 12 cặp ngày liền kề; tối đa 50 vòng ước lượng; không có mô hình hợp lệ thì dùng trung bình 7 ngày.'],
 ['XGBoost','Lịch sử 7 × 2, 6 đặc trưng hiện tại/lịch và mã SKU one-hot; nhãn log(1 + lượng bán).','Độ sâu 2, 300 cây, tốc độ học 0,05; chọn từ độ sâu {2,3} × số cây {100,300} bằng validation.'],
 ['LSTM','Một lớp 32 đơn vị; lịch sử 7 × 2, 6 đặc trưng hiện tại/lịch và embedding SKU 8 chiều; 7.265 tham số.','Adam; learning rate 0,0003 được chọn giữa 0,001 và 0,0003 tại seed 42.'],
 ['Transformer','2 lớp encoder, chiều 32, 4 head, feedforward 64, GELU, dropout 0,1; embedding SKU 8 chiều; 20.129 tham số.','Adam; learning rate 0,001 được chọn giữa 0,001 và 0,0003 tại seed 42. Đây là bản điều chỉnh cho dữ liệu ngày ngắn.'],
 ['Huấn luyện mạng nơ-ron','Nhãn log lượng bán được chuẩn hóa theo từng SKU từ train. Mạng đầu ra 46→32→1 với Softplus.','Lô 256; tối đa 80 epoch; xét dừng từ epoch 10, patience 10; chặn chuẩn gradient 1,0; không fit lại trên train cộng validation.']], [3.25,6.45,6.3])
nodes.append(para('Hai kênh lịch sử là log(1 + lượng bán) và log(giá), được chuẩn hóa riêng SKU. Sáu đặc trưng bổ sung gồm giá ngày mục tiêu đã chuẩn hóa, sin/cos của thứ trong tuần, sin/cos của tháng và xu hướng thời gian chia cho độ dài train. Không tạo cờ SNAP hoặc khuyến mãi giả cho Lazada. Cấu hình mạng 2 lớp/32 chiều/4 head ở đây khác Transformer 4 lớp/128 chiều/8 head theo Song trên UCI/M5; kết quả của hai kiến trúc không được gọi chung là một mô hình không đổi.'))
nodes.append(para('XGBoost, LSTM và Transformer được chạy với năm seed 42, 123, 456, 789, 1024 sau khi chọn cấu hình tại seed 42. Các phương pháp xác định có một kết quả. Trên seed lựa chọn, RMSE validation của LSTM là 21,984 với learning rate 0,0003 so với 22,313 ở 0,001; Transformer là 22,688 ở 0,001 so với 22,715 ở 0,0003. Những lựa chọn kiến trúc và ngân sách giữ cố định chưa được khảo sát độ nhạy toàn diện.'))
primary=[];additional=[]
for method,label in zip(ORDER,LABEL):
    r=summary.loc[method]
    primary.append([label,mean_sd(r,'mae'),mean_sd(r,'rmse'),number(r.wape_pct_mean,2),number(r.r2_mean),str(int(r.runs))])
    additional.append([label,number(r.mae_log1p_mean),number(r.mape_positive_pct_mean,2),number(r.bias_mean),number(r.macro_sku_mae),number(100*r.native_fraction,2)])
nodes+=table('Bảng 5.15 Sai số dự báo trên 489 quan sát Lazada theo ngày dùng chung',
 ['Phương pháp','MAE','RMSE','WAPE %','R²','Số lượt'],primary,[3.7,3.15,3.15,2.0,2.0,2.0])
nodes.append(para('MAE/RMSE có đơn vị sản phẩm/ngày. Với ba mô hình ngẫu nhiên, MAE/RMSE trình bày trung bình ± độ lệch chuẩn mẫu của năm seed; WAPE và R² là trung bình chỉ số của từng seed. Đây không phải độ lệch chuẩn theo 489 dòng hoặc khoảng tin cậy tổng quát. Các hàng có dự phòng bao gồm cả dự báo từ mô hình chính và trung bình bảy ngày.'))
nodes+=fig('lazada_daily_comparison','Hình 5.11 So sánh MAE và RMSE của các phương pháp trên Lazada theo ngày')
nodes.append(para('Thanh sai số trong Hình 5.11 là độ lệch chuẩn mẫu của năm seed, không phải khoảng tin cậy; phương pháp xác định chỉ có một kết quả. Trong bảy phương pháp đã định trước, Transformer có MAE trung bình 0,337 và RMSE 0,671, thấp nhất trên mẫu chung; ngày trước đạt RMSE 0,959. LSTM có độ lệch chuẩn RMSE lớn (0,969), cho thấy kết quả nhạy với khởi tạo. Thứ hạng này mô tả cấu hình đã chạy trên một tập nhỏ, chưa chứng minh ưu thế cố hữu của Transformer hoặc khả năng tổng quát sang giai đoạn khác.'))
nodes.append(para('Dấu † trong hình là tham chiếu luôn dự báo lượng bán bằng 0, được bổ sung sau khi xem kết quả lượt trước và không dùng để chọn siêu tham số. Trên cùng 489 nhãn, tham chiếu này có MAE 0,286, RMSE 0,814 và WAPE 100%. Transformer tốt hơn tham chiếu về RMSE nhưng có MAE và WAPE lớn hơn. Vì vậy không thể kết luận Transformer thắng mọi chỉ số; tỷ lệ 81,80% nhãn bằng 0 khiến dự báo 0 có lợi thế trên sai số tuyệt đối.'))
nodes+=table('Bảng 5.16 Chỉ số bổ sung và độ phủ mô hình chính trên Lazada theo ngày',
 ['Phương pháp','MAE log','MAPE+ %','Bias','MAE theo SKU','Mô hình chính %'],additional,[3.6,2.1,2.3,2.2,2.6,3.2])
nodes.append(para('MAE log dùng log(1 + lượng bán); MAPE+ chỉ tính trên 89 nhãn dương, không áp dụng chia cho lượng bán bằng 0. Bias là dự báo trừ quan sát, giá trị dương thể hiện dự báo dư bình quân. MAE theo SKU lấy trung bình đều giữa sản phẩm; các mô hình ngẫu nhiên được lấy trung bình qua seed. Độ phủ mô hình chính tính theo quan sát test; 100% ở baseline không có nghĩa baseline đã được huấn luyện. XGBoost có MAE log thấp nhất trong bảy phương pháp, cho thấy lựa chọn mô hình còn phụ thuộc mục tiêu sai số. WAPE có thể vượt 100% khi tổng lỗi tuyệt đối lớn hơn tổng lượng bán thực của mẫu thưa.'))
nodes.append(para('Trong 140 SKU đủ điều kiện từ train, OLS ước lượng được 67 mô hình và ARIMAX ước lượng được 54. ARIMAX không nhận 47 chuỗi giá hằng và 39 chuỗi lượng bán hằng. Trên test, OLS dùng mô hình chính ở 241/489 quan sát (49,28%), ARIMAX ở 194/489 (39,67%); các quan sát còn lại dùng trung bình bảy ngày. Vì vậy các hàng “+ dự phòng” ở bảng chính không được diễn giải là hiệu năng mô hình thuần trên toàn bộ sản phẩm.'))
native=pd.read_csv(RUN/'metrics_native_common.csv')
native_rows=[]
for method,label in zip(ORDER,LABEL):
    g=native.loc[native.method.eq(method)]
    assert set(g.n)=={194} and set(g.skus)=={52}
    values=[]
    for metric in ['mae','rmse']:
        values.append(number(g[metric].mean())+(' ± '+number(g[metric].std(ddof=1)) if len(g)>1 else ''))
    native_rows.append([label.replace(' + dự phòng',''),*values])
nodes+=table('Bảng 5.17 Đối chiếu trên mẫu chung có mô hình OLS và ARIMAX thuần',
 ['Phương pháp','MAE','RMSE'],native_rows,[6.0,5.0,5.0])
nodes.append(para('Bảng 5.17 dùng đúng cùng 194 quan sát của 52 SKU mà cả OLS và ARIMAX đều có mô hình chính; hai phương pháp này không dùng dự phòng trên mẫu phụ. Các mô hình còn lại cũng được chấm trên đúng các khóa đó. Bảng nhằm tách hiệu năng mô hình thuần khỏi cơ chế dự phòng, không thay thế bảng chính 489 quan sát và không cho phép so trực tiếp điểm giữa hai mẫu khác nhau.'))
nodes.append(para('Cột trái thể hiện MSE train/validation trên log lượng bán đã chuẩn hóa tại seed 42; cột phải thể hiện RMSE validation ở đơn vị gốc qua năm seed. Điểm đánh dấu là epoch có RMSE validation thấp nhất tại seed 42. LSTM có thể giảm loss trên thang biến đổi trong khi RMSE gốc tăng; vì vậy mốc lưu trọng số được chọn bằng RMSE gốc, không bằng loss train hoặc độ chính xác phân loại. Với seed 42, epoch tốt nhất là 1 cho LSTM và 19 cho Transformer; ngưỡng xét dừng từ epoch 10 không buộc epoch tốt nhất phải từ 10 trở đi.'))
nodes.append(para('Một giới hạn của bản mạng đang dùng là hàm Softplus được đặt ở đầu ra trên thang log đã chuẩn hóa. Do đầu ra không âm, mô hình không biểu diễn được giá trị z-log âm, tức thấp hơn mức trung bình log của từng SKU trong train. Đây là ràng buộc cần khảo sát lại bằng đối chứng đầu ra tuyến tính; chưa có thực nghiệm loại bỏ ràng buộc để quy nguyên nhân chênh lệch kết quả cho riêng yếu tố này.'))
nodes+=fig('lazada_daily_learning','Hình 5.12 Đường học của LSTM và Transformer trên dữ liệu Lazada theo ngày')
nodes.append(para('Nguồn ngày đã được xem trong các lượt khảo sát trước; test chỉ gồm năm ngày hợp lệ và 89 nhãn dương, trong khi các đột biến lớn nằm ở train/validation. Năm seed phản ánh biến động khởi tạo có điều kiện theo cùng mẫu, không thay thế đánh giá nhiều giai đoạn độc lập. Kết quả phù hợp để khảo sát dự báo trên dữ liệu thu thập, chưa xác nhận tác động của thay giá, doanh thu thực hoặc hiệu quả triển khai chính sách giá trên Lazada.'))
insert(anchor,nodes)

# Consistency edits outside preserved 2.1 and unchanged UCI/M5 conclusions.
for p in list(doc.paragraphs):
    if p.text.startswith('Nguồn Lazada được bổ sung để mô tả dữ liệu thu thập'):
        replace(p,'Nguồn Lazada được khảo sát riêng theo hai phạm vi: kiểm tra đầu ra OLS được cung cấp theo kỳ ba ngày và đối sánh bảy phương pháp huấn luyện trên dữ liệu ngày. Trên 489 quan sát ngày của 136 SKU, Transformer có RMSE trung bình 0,671 sản phẩm/ngày, thấp nhất trong bảy phương pháp; tham chiếu luôn dự báo 0 có MAE thấp hơn. Do test ngắn và nhiều lượng bán bằng 0, các kết quả là bằng chứng thăm dò về dự báo, chưa chứng minh hiệu quả định giá ngoài thị trường.')
    elif p.text.startswith('Báo cáo đã bổ sung đối sánh năm seed trên toàn bộ quan sát kiểm thử'):
        replace(p,'Báo cáo đã bổ sung đối sánh năm seed trên UCI/M5 và đối sánh bảy phương pháp Lazada theo ngày, tách riêng kiểm tra OLS kỳ ba ngày. Ngân sách PPO 8.192 bước mới tương tác khoảng 402–407 chuỗi train mỗi lượt, chưa chứng minh hội tụ trên tập 18.055 chuỗi. Với Lazada theo ngày, dữ liệu, cấu hình và mô hình đã được lưu để kiểm tra lại, nhưng test chỉ có năm ngày hợp lệ, nhiều nhãn bằng 0 và nguồn đã được khảo sát trước. Tệp mô hình gốc của OLS kỳ ba ngày chưa được cung cấp; không đồng nhất hạn chế của bộ đó với lượt huấn luyện ngày mới.')
    elif p.text.startswith('Hướng phát triển tiếp theo là tăng ngân sách PPO'):
        replace(p,'Hướng phát triển tiếp theo là tăng ngân sách PPO và số lần lặp, theo dõi độ hội tụ, mở rộng độ phủ chuỗi train và đánh giá trên khoảng thời gian mới chưa từng khảo sát. Nền tảng cần được kiểm tra toàn bộ quá trình xử lý và đo thời gian đáp ứng. Với Lazada, cần kéo dài thời gian thu thập, giảm khoảng trống, đánh giá nhiều cửa sổ tương lai, kiểm tra đầu ra mạng và tính ổn định của mô hình. Nếu đưa vào phương án định giá tuần hiện tại, cần xây dựng và đánh giá lại dữ liệu tuần thay vì chuyển trực tiếp điểm số ngày sang tuần.')

anchor=find('Những hạn chế còn tồn tại')
insert(anchor,[para('Đối sánh Lazada theo ngày cho thấy các cấu hình học máy có thể được huấn luyện lại trên nguồn thu thập với cùng tập kiểm thử. Transformer đạt RMSE thấp nhất trong bảy phương pháp đã định trước, nhưng không vượt tham chiếu dự báo 0 về MAE; XGBoost có MAE log tốt hơn. Kết luận lựa chọn phương pháp cần gắn với chỉ số, độ thưa, mức dự phòng và độ dài giai đoạn đánh giá, không chỉ một thứ hạng tổng hợp.')])

assert [etree.tostring(n) for n in section21(doc)]==before21
assert [p.text for p in doc.paragraphs if p.style.name in ['ReportFigureCaption','ReportTableCaption'] and p.text in old_captions]==old_captions
assert [sha(doc.part.related_parts[r].blob) for r in doc._element.xpath('.//a:blip/@r:embed') if sha(doc.part.related_parts[r].blob) in old_pictures]==old_pictures
assert len(doc.tables)==len(old_tables)+5
# Keep each front-matter list boundary on one page transition. A separate
# large-font page-break paragraph can itself overflow after an updated list.
for title in ['DANH MỤC HÌNH','DANH MỤC BẢNG','LỜI CẢM ƠN']:
    p=find(title)
    prev=p._p.getprevious()
    while prev is not None and prev.tag==qn('w:p') and not ''.join(prev.xpath('.//w:t/text()')).strip():
        earlier=prev.getprevious()
        if prev.xpath('.//w:fldChar'):
            from docx.text.paragraph import Paragraph
            endp=Paragraph(prev,doc._body)
            endp.paragraph_format.space_before=Pt(0)
            endp.paragraph_format.space_after=Pt(0)
            endp.paragraph_format.line_spacing=Pt(1)
            break
        if prev.xpath('.//w:sectPr | .//w:drawing'):
            break
        prev.getparent().remove(prev)
        prev=earlier
    p.paragraph_format.page_break_before=True

# This short comparison fits on a page; avoid leaving only its first row above
# a page boundary while retaining repeat headers for the longer config table.
for t in doc.tables:
    if t.cell(0,0).text=='Phương pháp' and len(t.columns)==3 and t.cell(0,1).text=='MAE':
        for row in t.rows[:-1]:
            for cell in row.cells:
                for p in cell.paragraphs:p.paragraph_format.keep_with_next=True
DEST.parent.mkdir(parents=True,exist_ok=True);doc.save(DEST)
evidence={'source':str(SOURCE),'source_sha256':sha(SOURCE.read_bytes()),'output':str(DEST),
          'source_table_count':len(old_tables),'old_tables':old_tables,'old_pictures':old_pictures,
          'old_captions':old_captions,'section21_text':[''.join(n.xpath('.//w:t/text()')) for n in section21(doc)],
          'added_tables':5,'added_figures':3,'run_manifest_sha256':sha((RUN/'manifest.json').read_bytes()),
          'metrics_summary_sha256':sha((RUN/'metrics_summary.csv').read_bytes())}
(HERE/'build_evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')
print(DEST)
