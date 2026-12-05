# Bổ sung mô tả dữ liệu gốc và cấu hình mô hình

Phạm vi đã được người dùng yêu cầu: bổ sung vào CT25502-02_final.docx các hình dữ liệu gốc UCI/M5, từ điển thuộc tính, đặc trưng Transformer/ARIMAX và mặc định–giá trị dùng–lý do của siêu tham số. Không thay mục 2.1 Chương 2, không chạy lại mô hình, không thay kết quả cũ.

- [x] Đọc Word và cấu hình, đối chiếu bài Song được cung cấp và tài liệu chính thức.
- [x] Tải lại nguồn nguyên bản; dùng SHA256 trong giao thức để xác minh độc lập (trình tải dùng Python 3.10 bị lỗi ở hàm hashlib.file_digest sau khi đã tải đủ).
- [x] Chạy thống kê toàn bộ dữ liệu gốc, xuất sáu hình và CSV đếm; không làm sạch hoặc điền thiếu.
- [x] Bổ sung các mục phù hợp, cập nhật số bảng/hình và nguồn, lưu bản hoàn chỉnh trong workspace.
- [x] So sánh nội dung mục 2.1, kiểm tra thống kê và số đếm biểu đồ, xuất bằng Word, kiểm tra ảnh trang.
- [x] Sao lưu rồi cập nhật đúng file Word người dùng chỉ định.

Kết quả cuối: 131 trang, 6 hình và 9 bảng bổ sung; 13 mục tài liệu tham khảo. Đã xem toàn bộ trang qua contact sheets và kiểm tra các trang mới ở kích thước đầy đủ. Mục 2.1 giữ nguyên XML khi dựng, giữ nguyên văn bản và cấu trúc bảng sau Word cập nhật. Bản giao và bản trong workspace khớp SHA256; đường dẫn bản sao lưu và mã băm được ghi trong delivery.json.

Mặc định được xác định theo PyTorch 2.9.1 và statsmodels 0.15.0 đã cài trong môi trường thực nghiệm. Khi tham số bắt buộc hoặc do quy trình tự định nghĩa thì ghi không có mặc định, không lấy cấu hình ví dụ làm mặc định. Chỉ learning rate có phép chọn được xác minh bằng hai ứng viên validation; các lựa chọn còn lại không được tuyên bố là tối ưu thực nghiệm.
