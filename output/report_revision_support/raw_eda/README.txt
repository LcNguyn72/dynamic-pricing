BỔ SUNG BÁO CÁO NGÀY 28/11/2026

Nội dung: sáu hình dữ liệu UCI 352 / toàn M5 trước làm sạch, ba bảng từ điển dữ liệu, một bảng thống kê gốc, một bảng đặc trưng Transformer–ARIMAX, ba bảng mặc định/cấu hình/căn cứ và một bảng chọn learning rate bằng validation. Phần 2.1 chương 2 được giữ nguyên.

Mã tạo biểu đồ: experiments/report_raw_eda.py.
Chạy bằng môi trường thực nghiệm có pandas, numpy, matplotlib, openpyxl.
Lệnh trong thư mục dự án: python -m experiments.report_raw_eda
Đầu vào: final_system/runtime/raw/online_retail/Online Retail.xlsx và ba CSV M5 trong final_system/runtime/raw/m5. Mã băm SHA256 phải khớp giao thức của dự án.
Đầu ra: sáu hình PNG/SVG, các CSV histogram và chuỗi thời gian, raw_summary.json trong thư mục này. Không xóa ngoại lệ, không bỏ dòng trùng, không điền thiếu, không fit mô hình.

Tần suất gốc: UCI là dòng hóa đơn; M5 lượng bán là sản phẩm–cửa hàng–ngày, giá là sản phẩm–cửa hàng–tuần Walmart. Histogram đếm toàn miền, giữ giá trị âm/bằng 0 và phần đuôi. Phép tổng hợp và ghép lịch chỉ phục vụ mô tả nguồn.

Nguồn siêu tham số thực chạy: các selection.json và selected.json của đối sánh mở rộng; bản trích lưu trong hyperparameter_evidence.json. Hai ứng viên LR được chọn bằng validation ở seed 42. Các lựa chọn giữ cố định khác không được gọi là tối ưu đã chứng minh.

source_original.docx là ảnh chụp nguyên bản file người dùng gửi, để trình tạo không chèn lặp khi chạy lại. update_report.py dùng Python đi kèm Codex và tạo bản bổ sung trong output/documents. refresh_word.ps1 dùng Microsoft Word chạy ẩn, cập nhật mục lục/danh mục, lưu và xuất PDF để kiểm tra. Máy không có LibreOffice; render_docx.py mặc định đã được thử và báo thiếu soffice, nên dùng Word native và Poppler.

verify_report.py kiểm tra lại mã băm nguồn, số đếm histogram, cấu hình đã chạy, thứ tự số bảng/hình, 13 nguồn tham khảo, và nội dung/cấu trúc bảng mục 2.1 sau cập nhật Word. content_verification.json lưu kết quả mới nhất. final_render là sản phẩm kiểm tra nội bộ, không phải bản PDF được yêu cầu giao.
