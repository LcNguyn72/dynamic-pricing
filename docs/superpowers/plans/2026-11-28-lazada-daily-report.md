# Bổ sung đối sánh Lazada theo ngày vào báo cáo

Người dùng đồng ý bổ sung sau khi đã được thông báo bản Word hiện chỉ có OLS và hai baseline theo kỳ ba ngày. Dùng kết quả đã chạy, không huấn luyện lại và không trộn điểm số khác độ hạt.

- [x] Kiểm tra lại kết quả: bảy họ phương pháp, 19 đơn vị phương pháp/seed, 489 khóa test chung và 136 SKU; nhãn gốc không hạ trần.
- [x] Bổ sung mô tả dữ liệu ngày ở Chương 2; nguồn ban đầu kỳ ba ngày giữ riêng.
- [x] Thêm cấu hình, bảng chỉ số, độ phủ mô hình chính/dự phòng, mẫu chung mô hình thuần và biểu đồ vào mục Lazada ở Chương 5.
- [x] Cập nhật tóm tắt, hạn chế và hướng phát triển để không còn nói dữ liệu ngày chưa được cung cấp; giữ mục 2.1 Chương 2, các sửa bảng của người dùng và hai sơ đồ mới.
- [x] Xuất Word, cập nhật mục lục/danh mục; kiểm tra ảnh trang và nội dung so nguồn kết quả.
- [x] Sao lưu rồi cập nhật đúng file Word; kiểm tra mã băm bản giao.

Nguồn duy nhất của số liệu: experiments/artifacts/lazada_daily_v2/. Kiến trúc Lazada là mô hình điều chỉnh theo dữ liệu ngày ngắn (Transformer 2 lớp, chiều 32, 4 head), không phải Transformer theo Song trên dữ liệu tuần. Giá ngày mục tiêu là điều kiện biết trước. Tập test chỉ có 5 ngày hợp lệ, 81,80% lượng bán bằng 0; dự báo luôn 0 là kiểm tra bổ sung sau khi xem kết quả, không dùng chọn mô hình. Không tuyên bố hiệu quả định giá thực hoặc thắng mọi chỉ số.

