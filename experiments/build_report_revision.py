"""Build the separate, reviewable report change record; never edit the DOCX."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SUPPORT = ROOT/'output/report_revision_support'
EVIDENCE = SUPPORT/'revision_20261206'
ABLATION = ROOT/'experiments/artifacts/lazada_report_ablation_489'
ARCHIVE = ROOT/'data/reproduction/training_archive'


def read(path):
    return json.loads(path.read_text('utf8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def number(value, places=3):
    return f'{value:.{places}f}'.replace('.', ',')


def main():
    word = ROOT/'nhom02.docx'
    word_hash = sha(word)
    assert read(ABLATION/'verification.json')['passed']
    assert read(EVIDENCE/'m5_scope_verification.json')['passed']
    scaler_check = read(EVIDENCE/'train_only_scaler_verification.json')
    assert scaler_check['passed'] and scaler_check['series_total']==32456
    assert 'Ran 12 tests' in (EVIDENCE/'tests.txt').read_text() and '\nOK\n' in (EVIDENCE/'tests.txt').read_text()
    ns = {'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    with ZipFile(word) as archive:
        document = ET.fromstring(archive.read('word/document.xml'))
    paragraphs = [''.join(t.text or '' for t in el.findall('.//w:t',ns))
                  for el in document.findall('.//w:body/w:p',ns)]
    metrics = pd.read_csv(ABLATION/'metrics_summary.csv')
    test = metrics.loc[metrics.split.eq('test') & metrics.primary]
    assert len(test)==5 and set(test.n)=={489}
    def result(architecture, activation):
        return test.loc[test.architecture.eq(architecture)&test.activation.eq(activation)].iloc[0]
    lstm_s = result('lstm','softplus')
    lstm_l = result('lstm','linear')
    trans_s = result('transformer','softplus')
    trans_l = result('transformer','linear')
    zero = result('always_zero','zero')
    table = ['Phương pháp | MAE | RMSE | WAPE (%) | R²',
             f"Luôn dự báo 0 | {number(zero.mae_mean)} | {number(zero.rmse_mean)} | {number(zero.wape_pct_mean,2)} | {number(zero.r2_mean)}"]
    for arch, act, label in [('lstm','softplus','LSTM – Softplus'), ('lstm','linear','LSTM – tuyến tính'),
                             ('transformer','softplus','Transformer – Softplus'), ('transformer','linear','Transformer – tuyến tính')]:
        r = result(arch,act)
        table.append(f"{label} | {number(r.mae_mean)} ± {number(r.mae_sample_std)} | {number(r.rmse_mean)} ± {number(r.rmse_sample_std)} | {number(r.wape_pct_mean,2)} | {number(r.r2_mean)}")
    table = '\n'.join(table)
    interpretation = (
        f"Với LSTM, đầu ra tuyến tính giảm MAE từ {number(lstm_s.mae_mean)} xuống {number(lstm_l.mae_mean)} "
        f"và RMSE từ {number(lstm_s.rmse_mean)} xuống {number(lstm_l.rmse_mean)} so với Softplus. "
        f"Với Transformer, đầu ra tuyến tính có MAE {number(trans_l.mae_mean)} và RMSE {number(trans_l.rmse_mean)}, "
        f"cao hơn tương ứng {number(trans_s.mae_mean)} và {number(trans_s.rmse_mean)} của Softplus. "
        f"Hai cấu hình tuyến tính đều chưa vượt tham chiếu luôn dự báo 0 về MAE ({number(zero.mae_mean)}); "
        f"Transformer tuyến tính có RMSE {number(trans_l.rmse_mean)}, thấp hơn RMSE {number(zero.rmse_mean)} của tham chiếu 0. "
        "Do đó, bỏ Softplus sửa ràng buộc biểu diễn trên nhãn chuẩn hóa nhưng không bảo đảm cải thiện cả hai kiến trúc. "
        "Đối chứng này chưa đủ để khẳng định mạng đã học tốt toàn bộ phân phối thưa hoặc thắng tham chiếu 0 trên mọi chỉ số.")
    changes = []
    def add(tag, position, before, after, evidence):
        changes.append({'id':f'R{len(changes)+1:02d}', 'tag':tag, 'vi_tri':position,
            'hien_tai':before, 'sau_khi_sua' if tag=='SỬA' else 'noi_dung':after,
            'bang_chung':evidence, 'trang_thai':'Đã chuẩn bị, chưa áp dụng vào Word'})

    add('SỬA', 'Mục 6.6.1, Bảng 6.9 (trang 124), hàng “Phạm vi định giá”.',
        'Toàn bộ 18.055 chuỗi có ARIMAX fit được, đủ biến thiên giá và 12 tuần lịch sử; 20 tuần test đầu',
        '18.055 chuỗi đủ điều kiện định giá trong 18.246 chuỗi ARIMAX fit đạt. Loại thêm 191 chuỗi do không có điểm bắt đầu episode huấn luyện 20 tuần thỏa điều kiện 12 tuần lịch sử giá liên tiếp, hữu hạn và dương trước episode. Đánh giá trên 20 tuần test đầu.',
        ['m5_scope_verification.json','m5_191_excluded_series.csv','m5_scope_by_store.csv'])
    add('SỬA', 'Mục 6.6.1, ngay sau Bảng 6.9, đoạn bắt đầu “Định giá chỉ đánh giá 18.055 chuỗi...”.',
        paragraphs[510],
        'Đánh giá dự báo bao gồm 29.069 chuỗi M5, trong đó 18.246 chuỗi ARIMAX fit đạt. Bước chuẩn bị định giá tiếp tục kiểm tra khả năng khởi tạo episode huấn luyện 20 tuần với đủ 12 tuần lịch sử giá trước thời điểm bắt đầu. Có 191 chuỗi không có điểm bắt đầu hợp lệ theo điều kiện này, nên phạm vi định giá còn 18.055 chuỗi. Chênh lệch không xuất phát từ ARIMAX fit thất bại hay từ việc loại chuỗi theo sai số test. Hai kiến trúc PPO được huấn luyện trên phạm vi định giá này. Sau mỗi quyết định giá, môi trường mô phỏng tạo lượng bán để cập nhật lịch sử riêng của chính sách; nhãn kiểm thử thật không được gán làm lượng bán của một giá chưa từng quan sát.',
        ['m5_scope_verification.json','m5_191_excluded_series.csv'])
    add('SỬA', 'Mục 6.6.2, đoạn giải thích sau Bảng 6.10 (trang 125), câu cuối nêu 18.246/29.069.',
        paragraphs[513],
        'RMSE và MAE có đơn vị sản phẩm mỗi tuần; WAPE là phần trăm. Transformer báo trung bình RMSE ± độ lệch chuẩn mẫu qua năm seed, còn MAE/WAPE là trung bình qua seed. ARIMAX + fallback dùng lượng bán tuần trước cho chuỗi không fit được; 18.246/29.069 chuỗi có ARIMAX fit đạt. Đây là số chuỗi có mô hình thống kê hợp lệ trong đánh giá dự báo; sau kiểm tra điều kiện khởi tạo episode định giá tại Mục 6.6.1, 18.055 chuỗi được giữ cho đánh giá chính sách.',
        ['m5_scope_verification.json'])

    add('THÊM', 'Mục 6.7.2, sau Bảng 6.17 và phần đọc đường học, trước đoạn “Một giới hạn của bản mạng đang dùng...”. Thêm đoạn thiết kế và một bảng mang tên “Đối chứng hàm kích hoạt đầu ra trên cùng tập Lazada theo ngày”.',
        'Chưa có bảng đối chứng hàm kích hoạt đầu ra.',
        'Để kiểm tra riêng ảnh hưởng của hàm kích hoạt đầu ra, nhóm sử dụng lại snapshot đã lưu của lượt Lazada theo ngày, gồm đúng 489 quan sát test của 136 SKU. Các khóa SKU–ngày, nhãn, giá, cửa sổ lịch sử và bộ chuẩn hóa Train được đối chiếu với bản lưu bằng hash và bằng cách tái dựng từ dữ liệu ngày. Hai kiến trúc được chạy với Softplus và đầu ra tuyến tính trên thang z-score của log(1 + lượng bán), mỗi cấu hình dùng năm seed 42, 123, 456, 789, 1024. Giữ learning rate 0,0003 cho LSTM và 0,001 cho Transformer theo lựa chọn validation gốc; không tìm lại siêu tham số. Các yếu tố còn lại giữ nguyên: batch 256, tối đa 80 epoch, xét dừng từ epoch 10, patience 10 và chặn chuẩn gradient 1,0. Scaler và trọng số chỉ được học từ Train; Validation chọn epoch, không fit lại Train + Validation. Lượng bán dự báo được hoàn nguyên theo quy tắc có sẵn và chặn dưới 0; không thay giá đầu vào hay loại ngoại lệ test.\n\n'+table+'\n\nMAE và RMSE có đơn vị sản phẩm/ngày. Các hàng mạng trình bày trung bình ± độ lệch chuẩn mẫu qua năm seed; WAPE và R² là trung bình qua seed. Baseline 0 là dự báo xác định. Tất cả các hàng dùng cùng 489 quan sát, trong đó 81,80% nhãn bằng 0. Đây là đối chứng với siêu tham số giữ cố định, không phải kết quả tối ưu lại riêng từng hàm đầu ra.',
        ['../../../experiments/artifacts/lazada_report_ablation_489/metrics_summary.csv','../../../experiments/artifacts/lazada_report_ablation_489/verification.json','../../../experiments/artifacts/lazada_report_ablation_489/data_check.json'])
    add('THÊM', 'Mục 6.7.2, ngay sau bảng đối chứng đầu ra mới, trước phần diễn giải kết quả.',
        'Các kết quả gốc được chạy trên GPU; đối chứng bổ sung chạy trên CPU.',
        'Đối chứng bổ sung chạy toàn bộ 20 lượt trên CPU trong cùng môi trường PyTorch 2.9.1+cpu, NumPy 2.2.6 và pandas 2.3.3. Kiểm tra tái lập tại seed 42 cho thấy LSTM gần như khớp lượt GPU gốc, còn Transformer thay đổi epoch tốt nhất từ 19 sang 11 và MAE test chênh khoảng 1,12%. Vì vậy, cả Softplus và tuyến tính đều được chạy lại đủ năm seed trên CPU để đối chiếu trong cùng môi trường. Các số của bảng đối chứng CPU được trình bày riêng, không ghi đè Bảng 6.15 của lượt GPU gốc.',
        ['../../../experiments/artifacts/lazada_report_ablation_489/reproduction_check.json','../../../experiments/artifacts/lazada_report_ablation_489/manifest.json'])
    add('SỬA', 'Mục 6.7.2, đoạn bắt đầu “Một giới hạn của bản mạng đang dùng là hàm Softplus...”.',
        paragraphs[552],
        'Softplus ở đầu ra z-log chỉ cho phép giá trị không âm, nên mô hình không biểu diễn được nhãn chuẩn hóa thấp hơn 0, tương ứng mức log lượng bán thấp hơn trung bình của SKU trong Train. Đầu ra tuyến tính loại bỏ ràng buộc này. '+interpretation,
        ['../../../experiments/artifacts/lazada_report_ablation_489/metrics_summary.csv'])
    add('SỬA', 'Bảng 6.14, hàng “Huấn luyện mạng nơ-ron”, ô mô tả đầu ra; giữ nguyên cấu hình các hàng còn lại.',
        'Nhãn log lượng bán được chuẩn hóa theo từng SKU từ train. Mạng đầu ra 46→32→1 với Softplus.',
        'Nhãn log lượng bán được chuẩn hóa theo từng SKU từ Train. Mạng đầu ra 46→32→1: lượt gốc tại Bảng 6.15 dùng Softplus; đối chứng bổ sung giữ nguyên kiến trúc và so sánh Softplus với đầu ra tuyến tính trên thang z-log.',
        ['../../../experiments/artifacts/lazada_report_ablation_489/source_snapshot/experiments/forecast_torch.py'])

    add('SỬA', 'Mục 2.5.1 (trang 80), đoạn mở đầu “Nguồn Lazada ban đầu được bàn giao...”.',
        paragraphs[290],
        'Nguồn Lazada ban đầu được bàn giao dưới dạng panel theo kỳ ba ngày. Theo người cung cấp, lượng bán gốc là số sản phẩm bán từng ngày và giá tính bằng VNĐ. Panel được dùng để mô tả dữ liệu; phần kiểm tra 172 đầu ra OLS được cung cấp chuyển sang phụ lục chẩn đoán, không tham gia đối sánh hiệu năng chính. Nguồn ngày được bàn giao bổ sung có phạm vi thời gian khác và được mô tả ở mục tiếp theo; không coi hai bộ là cùng một tập kiểm thử.',
        ['../comparison_word/lazada_audit.json','ols_provenance_check.json'])
    add('SỬA', 'Mục 6.7.1 (trang 129), đổi tiêu đề “Kiểm tra đầu ra OLS theo kỳ ba ngày” và thay đoạn mở đầu.',
        paragraphs[530]+'\n'+paragraphs[531],
        'Phạm vi sử dụng nguồn Lazada theo kỳ ba ngày\n\nPanel kỳ ba ngày được giữ cho phần mô tả nguồn dữ liệu. Bộ 172 dự báo OLS của 58 SKU là đầu ra bàn giao, không được dùng làm đối chứng huấn luyện trong phần kết quả chính. Việc kiểm tra khóa, nhãn và sai số của bộ đầu ra này được lưu ở phụ lục chẩn đoán. Đối sánh mô hình có quy trình huấn luyện và snapshot kiểm tra được trình bày trên nguồn ngày tại Mục 6.7.2.',
        ['../comparison_word/lazada_audit.json','ols_provenance_check.json'])
    add('XÓA', 'Mục 6.7.1, Bảng 6.13 hiện tại và hai đoạn đọc kết quả ngay dưới bảng, bắt đầu “MAE/RMSE của bảng...” và “Nguồn Lazada cho thấy...”.',
        'Bảng 6.13 và các đoạn 533–534 trong bản trích xuất.',
        'Gỡ khỏi phần đối sánh kết quả chính và chuyển nội dung kiểm tra sang phụ lục theo mục THÊM bên dưới. Không thay bằng chỉ số của run OLS mới có 181 dự báo, vì đó là lượt khác dữ liệu, ranh giới chia tập và số SKU.',
        ['../comparison_word/lazada_predictions_and_baselines.csv','ols_provenance_check.json'])
    add('THÊM', 'Phụ lục, thêm mục “Kiểm tra đầu ra OLS Lazada được bàn giao theo kỳ ba ngày”. Chuyển Bảng 6.13 cũ vào đây và đổi caption theo phụ lục.',
        'Nội dung đang nằm ở phần kết quả chính.',
        'Phụ lục này kiểm tra 172 đầu ra được bàn giao trên 58 SKU. Các giá trị MAE 31,081, RMSE 333,726 và R² −51,477 được tính lại từ dự báo và nhãn lưu trữ; hai quy tắc tham chiếu dùng kỳ Train cuối và trung bình ba kỳ Train cuối. File mô hình và quy trình fit tạo đúng bộ 172 dự báo chưa được khôi phục, nên không dùng bảng này để xếp hạng các mô hình do nhóm huấn luyện hoặc khẳng định nguyên nhân sai số là rò rỉ dữ liệu. Một dự báo 4.347,485 so với nhãn 3 đóng góp khoảng 98,53% tổng bình phương sai số OLS. Run OLS mới tìm lại có 181 dự báo và RMSE 45,504, không phải run tạo các số liệu trên.\n\nGiữ nguyên toàn bộ số liệu trong bảng cũ; đổi tên thành “Kiểm tra sai số đầu ra bàn giao và hai quy tắc tham chiếu trên cùng 172 quan sát”.',
        ['../comparison_word/lazada_audit.json','../comparison_word/lazada_predictions_and_baselines.csv','ols_provenance_check.json'])
    add('SỬA', 'Mục 6.7.2, đoạn giới thiệu bảy phương pháp, câu đang dẫn trực tiếp Bảng 6.13.',
        'không so trực tiếp điểm số với Bảng 6.13 theo kỳ ba ngày',
        'không so trực tiếp điểm số với phần kiểm tra đầu ra kỳ ba ngày trong phụ lục',
        ['report_original_paragraphs.txt'])

    add('THÊM', 'Ngay dưới Bảng 3.6, trước khi chuyển sang phần phương pháp tiếp theo.',
        'Bảng liệt kê đầu vào nhưng chưa phân biệt đủ phạm vi đối sánh cấu hình.',
        'Bảng này mô tả Transformer theo Song trên UCI/M5, không phải kiến trúc điều chỉnh cho Lazada ngày. Với UCI, các vị trí sự kiện, SNAP và khuyến mãi bằng 0; với M5, sự kiện và SNAP lấy từ lịch thực, chỉ cờ khuyến mãi giữ 0. Các vị trí hằng 0 không mang thêm thông tin quan sát. ARIMAX chỉ sử dụng lượng bán và giá, trong khi Transformer còn nhận thông tin lịch. Vì vậy, phép đối sánh phản ánh các cấu hình phương pháp đã công bố trên cùng khóa đánh giá, không phải phép cô lập riêng ảnh hưởng kiến trúc với bộ đặc trưng hoàn toàn giống nhau.',
        ['transformer_feature_channels.csv','m5_scope_verification.json'])
    add('THÊM', 'Mục 6.7.2, ngay sau đoạn giải thích hai kênh lịch sử và sáu đặc trưng bổ sung, trước đoạn chọn siêu tham số.',
        'Chưa giải thích rõ khác biệt one-hot và embedding trong cùng đối sánh Lazada.',
        'Ba mô hình học máy dùng cùng thông tin quan sát: bảy ngày lịch sử lượng bán và giá, sáu đặc trưng hiện tại/lịch và định danh SKU. XGBoost biểu diễn 140 SKU đủ điều kiện Train bằng one-hot, nên có 14 + 6 + 140 = 160 chiều đầu vào; LSTM và Transformer học embedding SKU 8 chiều. Đây là hai cách biểu diễn cùng định danh theo cấu trúc mô hình, không phải bổ sung dữ liệu quan sát cho riêng một phương pháp. Kết quả cần được đọc như so sánh các cấu hình hoàn chỉnh; chưa tách riêng ảnh hưởng của kiểu mã hóa SKU. Lazada ngày không nhận các kênh sự kiện, SNAP hoặc khuyến mãi giả bằng 0.',
        ['../../../experiments/artifacts/lazada_report_ablation_489/reference/scalers.json','../../../experiments/artifacts/lazada_report_ablation_489/source_snapshot/experiments/lazada_daily/data.py','../../../experiments/artifacts/lazada_report_ablation_489/source_snapshot/experiments/lazada_daily/models.py'])

    add('SỬA', 'Mục 3.2.2 (trang 85), đoạn bắt đầu “Trong khảo sát ban đầu, sau khi chọn cấu hình...”.',
        paragraphs[314],
        'Theo quy trình mã nguồn khảo sát ban đầu được lưu, tham số chuẩn hóa theo SKU được ước lượng từ Train và giữ cố định khi tạo đặc trưng cho Validation và Test. Validation dùng để chọn cấu hình và số epoch; sau đó chỉ trọng số mô hình dự báo được ước lượng lại trên Train + Validation trước khi đánh giá trên tập Test đã cố định, không tính lại scaler trên tập gộp. Đây là giao thức refit khác với lượt đối sánh mở rộng tại Mục 6.6, nơi cả scaler và trọng số chỉ được học từ Train, còn Validation chỉ dùng để lựa chọn. Việc refit trọng số sau lựa chọn không đồng nghĩa với sử dụng nhãn Test; kết quả của hai giao thức được trình bày riêng. Nhánh định giá dùng mô hình cầu chỉ học từ Train và chọn thời điểm dừng bằng Validation. Các chính sách khảo sát ban đầu được đánh giá trên 10 chuỗi M5 trong 20 tuần, tạo 200 quyết định mỗi lần chạy; lịch sử sau hành động dùng lượng bán do mô phỏng tạo ra.',
        ['train_only_scaler_verification.json','source_review.json'])
    add('THÊM', 'Mục 6.6.1, sau phần mô tả phạm vi huấn luyện hoặc ngay dưới Bảng 6.9.',
        'Đã nêu train-only nhưng chưa có kết quả kiểm tra lại scaler trên bản lưu.',
        'Kiểm tra lại các artifact của lượt mở rộng đã tái tính thống kê chuẩn hóa từ các tuần Train có quan sát cho 29.069 chuỗi M5 và 3.387 SKU UCI; các giá trị khớp với scaler lưu trữ trong sai số số học. Tập SKU đủ điều kiện được xác định từ lịch sử Train; thông tin lịch được mã hóa theo quy tắc cố định. Không dùng phân bố nhãn Validation hoặc Test để ước lượng scaler hay chọn SKU cho lượt này. Mô hình dự báo mở rộng sử dụng checkpoint được chọn trên Validation sau khi chỉ cập nhật trọng số bằng các batch Train.',
        ['train_only_scaler_verification.json','source_review.json'])
    add('SỬA', 'Mục 6.2.1 (trang 116), đoạn “LSTM + giá và Transformer + giá có một số dự báo cực lớn...”.',
        paragraphs[465],
        'LSTM + giá và Transformer + giá trong khảo sát ban đầu có một số dự báo cực lớn, khiến RMSE tăng đến thang 10¹⁸ và 10¹⁴. Kiểm tra lại đầu vào trên các khóa Test UCI cố định cho thấy 2.221/18.542 giá tuần mục tiêu nằm ngoài khoảng giá quan sát của Train theo SKU; độ lớn z-score giá lớn nhất xấp xỉ 643,42. Chẳng hạn, SKU 23140 có giá tuần 24/10/2011 là 8,29 trong khi khoảng giá Train là 4,13–4,15. Nhánh mạng khảo sát ban đầu dự báo trên thang log(1 + lượng bán) và hoàn nguyên bằng hàm mũ, nên đầu ra log lớn có thể khuếch đại mạnh sai số trên thang lượng bán. Tuy nhiên, chưa khôi phục được checkpoint và dự báo từng dòng của đúng lượt khảo sát này để quy toàn bộ sai số cho một biến hay khẳng định rò rỉ phân phối. Các kết quả cực lớn được giữ như kết quả khảo sát cấu hình, không dùng làm bằng chứng lựa chọn mô hình định giá.',
        ['uci_test_price_support.json','uci_test_price_support.csv','source_review.json'])
    add('THÊM', 'Mục 6.2.1, ngay sau đoạn chẩn đoán dự báo cực lớn; đồng thời đối chiếu phần miền giá trong mô-đun định giá.',
        'Chưa phân biệt xử lý giá khi chấm dự báo và khi chọn hành động định giá.',
        'Khi chấm dự báo có điều kiện, giá quan sát được giữ nguyên để mọi phương pháp trả lời cùng bài toán. Trong mô-đun thử giá, miền hành động được giới hạn theo mức hỗ trợ giá của Train. Hai quy tắc có mục đích khác nhau. Đối chứng hàm đầu ra Lazada không thêm bước clipping giá, nhằm chỉ thay đổi một yếu tố; phép hoàn nguyên có chặn biên số học theo mã ngày gốc. Việc clipping giá đầu vào nếu được khảo sát tiếp phải là một cấu hình riêng và không được mô tả như đã áp dụng cho các chỉ số hiện có.',
        ['source_review.json','../../../experiments/artifacts/lazada_report_ablation_489/source_snapshot/experiments/lazada_daily/data.py'])

    add('SỬA', 'Tóm tắt đầu báo cáo, đoạn Lazada bắt đầu “Nguồn Lazada được khảo sát riêng...”.',
        paragraphs[208],
        'Nguồn Lazada được sử dụng để mô tả panel kỳ ba ngày và đối sánh mô hình trên dữ liệu ngày; phần kiểm tra đầu ra OLS bàn giao được lưu riêng trong phụ lục. Trên 489 quan sát ngày của 136 SKU, Transformer của lượt gốc có RMSE trung bình 0,671 sản phẩm/ngày, thấp nhất trong bảy phương pháp của bảng gốc; tham chiếu luôn dự báo 0 có MAE thấp hơn. Đối chứng đầu ra tuyến tính trên cùng snapshot cải thiện LSTM nhưng không cải thiện Transformer so với Softplus trong lượt CPU. Do Test ngắn và nhiều lượng bán bằng 0, các kết quả là bằng chứng thăm dò về dự báo, chưa chứng minh hiệu quả định giá ngoài thị trường.',
        ['../../../experiments/artifacts/lazada_report_ablation_489/metrics_summary.csv'])
    add('SỬA', 'Chương kết luận, đoạn Lazada bắt đầu “Đối sánh Lazada theo ngày cho thấy...”.',
        paragraphs[564],
        'Đối sánh Lazada theo ngày sử dụng cùng 489 quan sát test cho các phương pháp. Trong bảng bảy phương pháp gốc, Transformer có RMSE thấp nhất nhưng không vượt baseline 0 về MAE. Đối chứng trên CPU cho thấy đầu ra tuyến tính loại bỏ ràng buộc không âm của z-log và giảm MAE/RMSE của LSTM, nhưng không cải thiện Transformer so với Softplus. Vì vậy, kết luận lựa chọn mô hình cần gắn với chỉ số, độ thưa, quy trình hoàn nguyên và độ dài giai đoạn đánh giá; sửa ràng buộc đầu ra không tự bảo đảm hiệu năng vượt baseline đơn giản.',
        ['../../../experiments/artifacts/lazada_report_ablation_489/metrics_summary.csv'])
    add('SỬA', 'Chương kết luận, đoạn hạn chế bắt đầu “Báo cáo đã bổ sung đối sánh năm seed...”.',
        paragraphs[567],
        'Báo cáo có đối sánh năm seed trên UCI/M5, đối sánh bảy phương pháp Lazada ngày và đối chứng riêng hàm kích hoạt đầu ra trên cùng snapshot Lazada. Ngân sách PPO 8.192 bước mới tương tác khoảng 402–407 chuỗi Train mỗi lượt, chưa chứng minh hội tụ trên tập 18.055 chuỗi. Với Lazada ngày, snapshot, cấu hình, checkpoint và dự báo được lưu để kiểm tra lại, nhưng Test chỉ có năm ngày hợp lệ, nhiều nhãn bằng 0 và nguồn đã được khảo sát trước. Phần kiểm tra OLS kỳ ba ngày được tách sang phụ lục và không dùng như đối chứng huấn luyện trong kết quả chính.',
        ['../../../experiments/artifacts/lazada_report_ablation_489/verification.json','ols_provenance_check.json'])

    changes = narrow_to_review_comments(changes, test, paragraphs)
    header = '''BẢN GHI THAY ĐỔI BÁO CÁO — 06/12/2026
Phạm vi: chỉ xử lý 5 nhận xét đã nhận; không sửa trực tiếp nhom02.docx.
Không đề xuất thay đổi mục mô tả môi trường thực nghiệm, tóm tắt hoặc kết luận. Giữ mô tả máy chạy chính trong báo cáo hiện tại.
Chỉ thêm bảng và hình ablation Lazada cùng các nội dung cần thiết tại vị trí được nhận xét; các hình hiện có giữ nguyên. Giữ Bảng 6.13 tại Mục 6.7.1 với vai trò kiểm tra đầu ra bàn giao.
File này thay thế đề xuất cũ trong thay_doi_ablation_lazada.txt. Số liệu ablation dùng đúng 489 mẫu/136 SKU; không dùng lượt 693 mẫu.
Mỗi mục dùng một trong ba tag THÊM / SỬA / XÓA, kèm vị trí, nội dung hiện tại, nội dung sau thay đổi và bằng chứng.
Vị trí và số bảng theo Word hiện tại; sau khi áp dụng chỉ cập nhật số bảng, số hình và dẫn chiếu bị ảnh hưởng. Bảng 6.15 giữ nguyên; kết quả ablation trình bày trong bảng và hình bổ sung riêng.
Các đường dẫn bằng chứng được ghi theo thư mục revision_20261206; đường dẫn artifact đầy đủ xem evidence_index.json.

'''
    parts = [header]
    for change in changes:
        parts.append(f"{change['id']} [{change['tag']}]\nNhận xét: {change['nhan_xet']}\nVị trí: {change['vi_tri']}\nHiện tại: {change['hien_tai']}\n"+
            ('Sau khi sửa: ' if change['tag']=='SỬA' else 'Nội dung: ')+
            change.get('sau_khi_sua',change.get('noi_dung',''))+'\nBằng chứng: '+', '.join(change['bang_chung'])+'\nTrạng thái: '+change['trang_thai']+'\n')
    path = SUPPORT/'thay_doi_bao_cao_20261206.txt'
    path.write_text('\n'.join(parts),encoding='utf8')
    (EVIDENCE/'change_records.json').write_text(json.dumps(changes,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    assert sha(word)==word_hash
    write_index(word_hash, path, len(changes), table, interpretation)
    print(f'Wrote {path}: {len(changes)} concrete changes; DOCX unchanged',flush=True)


def narrow_to_review_comments(changes, test, paragraphs):
    """Keep only requested corrections; hardware provenance stays in run artifacts."""
    source = {c['id']: c for c in changes}
    selected = [4,6,7,8,9,10,11,12,13,14,15,17,18,1,2,3]
    table = ['Phương pháp | Đầu ra | MAE | RMSE', 'Luôn dự báo 0 | — | 0,286 | 0,814']
    for architecture, activation, label in [('lstm','softplus','LSTM'),('lstm','linear','LSTM'),
                                           ('transformer','softplus','Transformer'),('transformer','linear','Transformer')]:
        row = test.loc[test.architecture.eq(architecture)&test.activation.eq(activation)].iloc[0]
        table.append(f"{label} | {'Tuyến tính' if activation=='linear' else 'Softplus'} | "
            f"{number(row.mae_mean)} ± {number(row.mae_sample_std)} | {number(row.rmse_mean)} ± {number(row.rmse_sample_std)}")
    source['R04']['noi_dung'] = (
        'Thực nghiệm kiểm tra ảnh hưởng của hàm kích hoạt đầu ra trên đúng 489 quan sát test của 136 SKU đã dùng trong đối sánh Lazada ngày. '
        'LSTM và Transformer được chạy với Softplus và đầu ra tuyến tính trên thang z-score của log(1 + lượng bán), '
        'mỗi cấu hình dùng năm seed 42, 123, 456, 789, 1024. Giữ nguyên đặc trưng, kiến trúc, scaler và cấu hình huấn luyện; '
        'learning rate là 0,0003 cho LSTM và 0,001 cho Transformer theo lựa chọn Validation ban đầu. '
        'Chỉ Train được dùng để fit scaler và cập nhật trọng số; Validation chọn epoch. '
        'Dự báo được hoàn nguyên về lượng bán và chặn dưới 0 theo quy tắc có sẵn. '
        'Các hàng Softplus và tuyến tính dưới đây đều thuộc lượt chạy đối chứng bổ sung, dùng cùng khóa đánh giá. '
        'Bảng này được trình bày riêng, giữ nguyên các số liệu của Bảng 6.15.\n\n'+'\n'.join(table)+
        '\n\nMAE và RMSE có đơn vị sản phẩm/ngày. Các hàng mạng trình bày trung bình ± độ lệch chuẩn mẫu qua năm seed. '
        'Baseline luôn dự báo 0 là dự báo xác định; 81,80% nhãn test bằng 0.')
    source['R10']['noi_dung'] = 'Gỡ bảng và hai đoạn diễn giải khỏi phần kết quả chính; chuyển nguyên các chỉ số sang phụ lục chẩn đoán theo mục THÊM bên dưới.'
    source['R11']['noi_dung'] = (
        'Phần này kiểm tra 172 dự báo OLS được bàn giao trên 58 SKU. Các chỉ số MAE 31,081, RMSE 333,726 và R² −51,477 '
        'được tính lại từ dự báo và nhãn lưu trữ; hai quy tắc tham chiếu dùng kỳ Train cuối và trung bình ba kỳ Train cuối. '
        'Chưa xác minh được công thức hồi quy và quy trình fit của đúng bộ dự báo này, nên bảng chỉ dùng để kiểm tra đầu ra bàn giao, '
        'không dùng trong đối sánh hiệu năng chính.\n\nGiữ nguyên số liệu của Bảng 6.13 cũ; '
        'đổi caption thành “Kiểm tra đầu ra OLS được bàn giao và hai quy tắc tham chiếu trên cùng 172 quan sát”.')
    source['R17']['sau_khi_sua'] = (
        'LSTM + giá và Transformer + giá trong khảo sát ban đầu có một số dự báo cực lớn, khiến RMSE tăng đến thang 10¹⁸ và 10¹⁴. '
        'Kiểm tra trên các khóa Test UCI cố định cho thấy 2.221/18.542 giá tuần mục tiêu nằm ngoài khoảng giá Train theo SKU; '
        'độ lớn z-score giá lớn nhất xấp xỉ 643,42. Chẳng hạn, SKU 23140 có giá tuần 24/10/2011 là 8,29 trong khi khoảng giá Train là 4,13–4,15. '
        'Nhánh mạng khảo sát ban đầu dự báo log(1 + lượng bán) và hoàn nguyên bằng hàm mũ, nên đầu ra log lớn có thể khuếch đại mạnh sai số. '
        'Các quan sát này cho thấy rủi ro ngoại suy giá và khuếch đại khi hoàn nguyên; chúng không tự chứng minh scaler đã sử dụng dữ liệu Test.')
    source['R18']['noi_dung'] = (
        'Khi đánh giá dự báo có điều kiện, giá quan sát được giữ nguyên trên cùng khóa Test. Khi thử giá trong mô-đun định giá, '
        'miền hành động giới hạn theo mức hỗ trợ giá của Train. Các chỉ số hiện có không bao gồm một cấu hình clipping giá đầu vào mới; '
        'đối chứng đầu ra Lazada giữ nguyên giá để chỉ khảo sát tác động của Softplus và đầu ra tuyến tính.')
    groups = {1:'Chênh lệch 191 chuỗi ARIMAX giữa dự báo và định giá M5',
              2:'Chênh lệch 191 chuỗi ARIMAX giữa dự báo và định giá M5',
              3:'Chênh lệch 191 chuỗi ARIMAX giữa dự báo và định giá M5',
              4:'Ablation hàm kích hoạt đầu ra LSTM/Transformer trên Lazada',
              6:'Ablation hàm kích hoạt đầu ra LSTM/Transformer trên Lazada',
              7:'Ablation hàm kích hoạt đầu ra LSTM/Transformer trên Lazada',
              8:'Nguồn gốc và quy trình fit OLS Lazada kỳ ba ngày',
              9:'Nguồn gốc và quy trình fit OLS Lazada kỳ ba ngày',
              10:'Nguồn gốc và quy trình fit OLS Lazada kỳ ba ngày',
              11:'Nguồn gốc và quy trình fit OLS Lazada kỳ ba ngày',
              12:'Dẫn chiếu trực tiếp sau khi chuyển bảng OLS sang phụ lục',
              13:'Đặc trưng đầu vào và cách biểu diễn SKU giữa các mô hình',
              14:'Đặc trưng đầu vào và cách biểu diễn SKU giữa các mô hình',
              15:'Chuẩn hóa, refit và nguy cơ rò rỉ phân phối',
              17:'Ngoại suy giá và dự báo cực lớn trong khảo sát ban đầu',
              18:'Quy tắc giữ giá quan sát và giới hạn miền thử giá'}
    result = []
    for number_old in selected:
        item = dict(source[f'R{number_old:02d}'])
        item['id'] = f'R{len(result)+1:02d}'
        item['nhan_xet'] = groups[number_old]
        result.append(item)
    figures = EVIDENCE/'figures'
    figure_manifest = read(figures/'figure_manifest.json')
    assert figure_manifest['passed'] and figure_manifest['test_rows']==489
    assert figure_manifest['source_metrics']['sha256']==sha(ABLATION/'metrics_summary.csv')
    for name, info in figure_manifest['files'].items():
        assert sha(figures/name)==info['sha256']
    stem = 'lazada_output_activation_ablation'
    relative = 'output/report_revision_support/revision_20261206/figures/'
    figure_change = {'id':'', 'tag':'THÊM',
        'nhan_xet':'Ablation hàm kích hoạt đầu ra LSTM/Transformer trên Lazada',
        'vi_tri':'Mục 6.7.2, ngay sau bảng đối chứng hàm kích hoạt đầu ra mới và trước đoạn diễn giải kết quả. Đánh số hình theo thứ tự chèn trong báo cáo.',
        'hien_tai':'Chưa có hình so sánh hai hàm đầu ra với baseline luôn dự báo 0 trên cùng 489 mẫu.',
        'noi_dung':(
            'Chèn hình “Ảnh hưởng của hàm kích hoạt đầu ra đến MAE và RMSE trên Lazada”. '
            'Hình gồm hai ô: (a) MAE, (b) RMSE; mỗi ô có hai nhóm LSTM và Transformer, mỗi nhóm so sánh Softplus với tuyến tính. '
            'Đường nét đứt là baseline luôn dự báo 0.\n\n'
            'Chú thích dưới hình: Đối chứng hàm kích hoạt đầu ra trên cùng 489 quan sát test của 136 SKU. '
            'Cột biểu diễn trung bình, thanh sai số biểu diễn ±1 độ lệch chuẩn mẫu qua năm seed, không phải khoảng tin cậy. '
            'Baseline luôn dự báo 0 có MAE 0,286 và RMSE 0,814. Đơn vị sản phẩm/ngày; sai số thấp hơn là tốt hơn.\n\n'
            'Đoạn nhận xét đặt sau hình:\n'
            'Đầu ra tuyến tính làm giảm cả MAE và RMSE của LSTM, nhưng không cải thiện Transformer so với Softplus. '
            'Các cấu hình tuyến tính vẫn có MAE cao hơn mốc dự báo 0; Transformer tuyến tính có RMSE thấp hơn mốc này. '
            'Như vậy, tác động của việc bỏ Softplus phụ thuộc vào kiến trúc và chỉ số đánh giá.\n\n'
            'Đường dẫn từ gốc thư mục dynamic-pricing/:\n'
            f'- PNG để chèn Word: {relative}{stem}.png\n'
            f'- SVG vector: {relative}{stem}.svg\n'
            f'- PDF vector: {relative}{stem}.pdf\n'
            f'- Số liệu vẽ: {relative}{stem}_data.csv\n'
            'Code gen hình: experiments/report_revision_charts.py\n'
            'Lệnh gen: python -m experiments.report_revision_charts (dùng Python có Matplotlib).'),
        'bang_chung':[f'figures/{stem}.png',f'figures/{stem}.svg',f'figures/{stem}.pdf',
                     f'figures/{stem}_data.csv','figures/figure_manifest.json','../../../experiments/report_revision_charts.py'],
        'trang_thai':'Đã tạo PNG/SVG/PDF và kiểm tra số liệu; chưa chèn vào Word'}
    result.insert(1,figure_change)
    for i,item in enumerate(result,1):
        item['id'] = f'R{i:02d}'
    anchor_and_keep_ols_in_section(result, paragraphs)
    return result


def anchor_and_keep_ols_in_section(records, paragraphs):
    """Stable R01–R17 labels, concrete anchors, and in-section OLS diagnostics."""
    items = {item['id']:item for item in records}
    items['R05']['sau_khi_sua'] = (
        'Nguồn Lazada ban đầu được bàn giao dưới dạng panel theo kỳ ba ngày. Theo người cung cấp, lượng bán gốc là số sản phẩm bán từng ngày và giá tính bằng VNĐ. '
        'Panel và 172 dự báo OLS bàn giao được dùng để mô tả dữ liệu và kiểm tra đầu ra tại Mục 6.7.1; '
        'các chỉ số của bộ dự báo bàn giao không dùng để xếp hạng các mô hình do nhóm huấn luyện. '
        'Nguồn ngày được bàn giao bổ sung có phạm vi thời gian khác và được mô tả ở mục tiếp theo; không coi hai bộ là cùng một tập kiểm thử.')
    items['R06']['hien_tai'] = paragraphs[531]
    items['R06']['sau_khi_sua'] = (
        'Mục này kiểm tra 172 dự báo OLS được bàn giao của 58 SKU trên panel Lazada theo kỳ ba ngày. '
        'Các khóa, nhãn và chỉ số được đối chiếu lại với dữ liệu lưu trữ. Chưa xác minh được công thức hồi quy và quy trình fit của đúng bộ dự báo này, '
        'nên Bảng 6.13 được dùng như kiểm tra đầu ra bàn giao, không phải đối sánh hiệu năng các mô hình do nhóm huấn luyện. '
        'Đối sánh có quy trình huấn luyện và snapshot kiểm tra được trình bày trên dữ liệu ngày tại Mục 6.7.2.')
    items['R07']['hien_tai'] = paragraphs[533]+'\n\n'+paragraphs[534]
    items['R07']['noi_dung'] = (
        'Bỏ hai đoạn diễn giải cũ ngay sau Bảng 6.13 để thay bằng đoạn kiểm tra đầu ra tại R08. '
        'Giữ nguyên vị trí và toàn bộ số liệu của Bảng 6.13 trong Mục 6.7.1.')
    items['R08']['hien_tai'] = 'Bảng 6.13 đang có tên “Chỉ số trên cùng tập dự báo Lazada theo kỳ ba ngày”; hai đoạn dưới bảng cần làm rõ vai trò kiểm tra đầu ra bàn giao.'
    items['R08']['noi_dung'] = (
        'Đổi caption Bảng 6.13 thành “Kiểm tra đầu ra OLS được bàn giao và hai quy tắc tham chiếu trên cùng 172 quan sát”. '
        'Giữ nguyên bảng tại Mục 6.7.1 và thêm đoạn ngay dưới bảng:\n\n'
        'MAE và RMSE có đơn vị sản phẩm mỗi kỳ ba ngày; MAE log được tính trên log(1 + lượng bán). '
        'Các chỉ số MAE 31,081, RMSE 333,726 và R² −51,477 mô tả sai số của bộ đầu ra OLS được cung cấp. '
        'Một dự báo 4.347,485 so với nhãn 3 đóng góp khoảng 98,53% tổng bình phương sai số OLS, cho thấy kết quả bị chi phối bởi một điểm sai số lớn. '
        'Hai quy tắc tham chiếu dùng kỳ Train cuối và trung bình ba kỳ Train cuối để kiểm tra mức sai lệch trên cùng nhãn. '
        'Các giá trị này không được dùng để khẳng định ưu thế của một kiến trúc hay quy nguyên nhân cho rò rỉ dữ liệu khi chưa xác minh được quy trình fit.')
    items['R08']['embed_ols_table'] = True
    items['R09']['nhan_xet'] = 'Phân biệt đối sánh Lazada ngày với kiểm tra đầu ra kỳ ba ngày'
    items['R09']['sau_khi_sua'] = 'không so trực tiếp điểm số với phần kiểm tra đầu ra bàn giao theo kỳ ba ngày tại Bảng 6.13, Mục 6.7.1'
    positions = {
        'R01':'Mục 6.7.2 (sau đoạn bắt đầu “Cột trái thể hiện MSE train/validation...” và kết thúc “không buộc epoch tốt nhất phải từ 10 trở đi.”; trước đoạn “Một giới hạn của bản mạng đang dùng là hàm Softplus...”). Chèn đoạn thiết kế và bảng “Đối chứng hàm kích hoạt đầu ra trên cùng tập Lazada theo ngày”.',
        'R02':'Mục 6.7.2 (ngay sau bảng “Đối chứng hàm kích hoạt đầu ra trên cùng tập Lazada theo ngày” được thêm ở R01; trước đoạn thay thế ở R03). Chèn hình, chú thích và đoạn nhận xét bên dưới.',
        'R03':'Mục 6.7.2 (thay toàn bộ đoạn bắt đầu “Một giới hạn của bản mạng đang dùng là hàm Softplus...” và kết thúc “cho riêng yếu tố này.”; sau khi chèn R01–R02, đoạn này nằm ngay sau hình ablation và đoạn nhận xét hình).',
        'R04':'Bảng 6.14, hàng “Huấn luyện mạng nơ-ron” (trong ô mô tả có câu “Nhãn log lượng bán được chuẩn hóa theo từng SKU từ train. Mạng đầu ra 46→32→1 với Softplus.”; chỉ thay câu mô tả đầu ra, giữ phần batch, epoch, patience và gradient).',
        'R05':'Mục 2.5.1, trang 80 (thay đoạn đầu tiên ngay dưới tiêu đề “Nguồn ban đầu tổng hợp theo kỳ ba ngày”, bắt đầu “Nguồn Lazada ban đầu được bàn giao...”; trước Bảng 2.10).',
        'R06':'Mục 6.7.1, trang 129 (thay đoạn đầu tiên ngay sau tiêu đề “Kiểm tra đầu ra OLS theo kỳ ba ngày”, bắt đầu “Đánh giá Lazada sử dụng 172 dự báo của 58 SKU...”; trước caption Bảng 6.13). Giữ nguyên tiêu đề mục.',
        'R07':'Mục 6.7.1 (xóa hai đoạn ngay sau Bảng 6.13: đoạn bắt đầu “MAE/RMSE của bảng đo lượng bán mỗi kỳ ba ngày...” và đoạn bắt đầu “Nguồn Lazada cho thấy giá trị của việc kiểm tra dữ liệu...” ; dừng trước tiêu đề “Đối sánh các phương pháp dự báo theo ngày”). Giữ Bảng 6.13.',
        'R08':'Mục 6.7.1 (đổi caption ngay trên Bảng 6.13; chèn đoạn mới ngay dưới bảng, vào chỗ hai đoạn đã xóa tại R07, trước tiêu đề Mục 6.7.2 “Đối sánh các phương pháp dự báo theo ngày”).',
        'R09':'Mục 6.7.2 (trong đoạn đầu tiên bắt đầu “Bảy phương pháp được huấn luyện hoặc áp dụng lại...”, ngay trước Bảng 6.14; chỉ thay cụm “không so trực tiếp điểm số với Bảng 6.13 theo kỳ ba ngày”).',
        'R10':'Phần “Đặc trưng đầu vào của Transformer và ARIMAX”, sau Bảng 3.6, trang 96 (chèn sau đoạn bắt đầu “Các nhóm lịch sử gồm 1 lượng bán + 1 giá...” và kết thúc “Không đồng nhất danh sách trường nguồn ở Chương 2 với các đầu vào thực sự này.”; trước đoạn bắt đầu “Sau nhúng tuyến tính 9→128 và cộng vị trí học được...”).',
        'R11':'Mục 6.7.2 (chèn sau đoạn bắt đầu “Hai kênh lịch sử là log(1 + lượng bán) và log(giá)...”, kết thúc “không được gọi chung là một mô hình không đổi.”; trước đoạn “XGBoost, LSTM và Transformer được chạy với năm seed...”).',
        'R12':'Mục 3.2.2, trang 85 (thay đoạn bắt đầu “Trong khảo sát ban đầu, sau khi chọn cấu hình...” và kết thúc “Mỗi chính sách cập nhật lịch sử bằng kết quả do môi trường mô phỏng tạo ra.”; trước tiêu đề “Kiến trúc suy luận và phản hồi của hệ thống cuối”).',
        'R13':'Mục 6.2.1, trang 116 (thay đoạn bắt đầu “LSTM + giá và Transformer + giá có một số dự báo cực lớn...” và kết thúc “nằm rất xa miền chuẩn hóa train.”; đoạn này đứng trước tiêu đề “Kết quả trên M5”).',
        'R14':'Mục 6.2.1 (chèn ngay sau đoạn chẩn đoán dự báo cực lớn vừa sửa tại R13; trước tiêu đề “Kết quả trên M5” và Bảng 6.2).',
        'R15':'Mục 6.6.1, Bảng 6.9, trang 124 (trong hàng “Phạm vi định giá”, thay ô đang ghi “Toàn bộ 18.055 chuỗi có ARIMAX fit được, đủ biến thiên giá và 12 tuần lịch sử; 20 tuần test đầu”).',
        'R16':'Mục 6.6.1 (thay đoạn ngay sau Bảng 6.9, bắt đầu “Định giá chỉ đánh giá 18.055 chuỗi đủ điều kiện...” và kết thúc “một giá chưa từng quan sát.”; trước tiêu đề “Kết quả dự báo trên cùng tập kiểm thử”).',
        'R17':'Mục 6.6.2, trang 125 (thay đoạn ngay sau Bảng 6.10, bắt đầu “RMSE và MAE có đơn vị sản phẩm mỗi tuần...” và kết thúc “18.246/29.069 chuỗi có ARIMAX fit đạt trong lượt này.”).'}
    for key,value in positions.items():
        items[key]['vi_tri'] = value


def write_index(word_hash, path, count, table, interpretation):
    index = {'report':str(ROOT/'nhom02.docx'), 'report_sha256':word_hash, 'docx_modified':False,
        'change_record':str(path), 'change_count':count, 'archive_read_only':str(ARCHIVE),
        'primary_ablation':str(ABLATION), 'supplemental_693_not_used_for_main_revision':str(ROOT/'experiments/artifacts/lazada_activation_ablation'),
        'm5_verification':str(EVIDENCE/'m5_scope_verification.json'),
        'scaler_verification':str(EVIDENCE/'train_only_scaler_verification.json'),
        'feature_audit':str(EVIDENCE/'transformer_feature_channels.csv'),
        'ols_provenance':str(EVIDENCE/'ols_provenance_check.json'),
        'price_support':str(EVIDENCE/'uci_test_price_support.json'), 'tests':str(EVIDENCE/'tests.txt'),
        'figure_manifest':str(EVIDENCE/'figures/figure_manifest.json')}
    (EVIDENCE/'evidence_index.json').write_text(json.dumps(index,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    results = ('LAZADA 489 MẪU — ĐỐI CHỨNG ĐẦU RA, HOÀN TẤT\n\n'+table+'\n\n'+interpretation+
        '\n\nĐã chạy 20 lượt CPU, cùng seed/cấu hình/khóa/nhãn/giá/scaler. Không tối ưu lại learning rate.\n'
        'Bảng gốc GPU không bị ghi đè. Sai khác tái lập CPU/GPU nằm trong reproduction_check.json.\n'
        'verification.json: passed=true; exact 489 test rows/136 SKUs; rebuilt train-only scalers match original.\n'
        'Lượt 693 mẫu trước đó không dùng làm đối chứng chính sau khi khôi phục snapshot gốc.\n'
        'Môi trường Ubuntu CPU trên NTFS: ../.conda-envs/pricing-ablation. Không cài thêm thư viện cho lượt này.\n'
        'Chạy tiếp/tái sử dụng checkpoint từ gốc repo: python -m experiments.lazada_daily.report_ablation\n'
        'Xem bản ghi thay đổi báo cáo: output/report_revision_support/thay_doi_bao_cao_20261206.txt\n')
    (ABLATION/'RESULTS.txt').write_text(results,encoding='utf8')
    (EVIDENCE/'README.txt').write_text(
        'Kết quả rà soát và thay đổi báo cáo ngày 06/12/2026.\n'
        'Đọc ../thay_doi_bao_cao_20261206.txt để áp dụng thủ công các mục THÊM/SỬA/XÓA; Word giữ nguyên.\n'
        'evidence_index.json ghi đầy đủ đường dẫn nguồn và hash Word.\n'
        'm5_191_excluded_series.csv: danh sách 191 SKU, điều kiện đã tính lại độc lập từ panel.\n'
        'm5_scope_by_store.csv: số ARIMAX fit, số định giá, số bị loại theo cửa hàng.\n'
        'train_only_scaler_verification.json: tính lại thống kê observed Train của toàn bộ UCI/M5.\n'
        'transformer_feature_channels.csv: kênh thực tế của Song theo từng shard.\n'
        'uci_test_price_support.csv/json: đầu vào giá ngoài miền Train; không phải kết luận nhân quả của lỗi mạng.\n'
        'ols_provenance_check.json: phân biệt OLS 172 mẫu trong Word với run 181 mẫu đã khôi phục.\n'
        'source_review.json: đoạn mã nguồn gốc đã xác minh hash, tách refit trọng số khỏi fit scaler.\n'
        'tests.txt: 12 kiểm tra đã qua.\n'
        'figures/: hình ablation Lazada PNG/SVG/PDF và bảng số liệu, dùng đúng 489 mẫu.\n'
        'Tái lập audit: python -m experiments.report_revision_audit\n'
        'Thu thập nguồn/OLS/chẩn đoán giá: python -m experiments.report_revision_sources\n'
        'Tái lập bảng ablation: python -m experiments.lazada_daily.report_ablation\n'
        'Gen hình bằng Python có Matplotlib: python -m experiments.report_revision_charts\n'
        'Tạo lại bản ghi: python -m experiments.build_report_revision\n',encoding='utf8')


if __name__ == '__main__':
    main()
