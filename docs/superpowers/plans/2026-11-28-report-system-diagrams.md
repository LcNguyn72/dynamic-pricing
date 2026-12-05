# Thay sơ đồ kiến trúc và luồng dữ liệu trong báo cáo

Phạm vi người dùng đã duyệt: bỏ hình và chú thích của Hình 3.1, 3.2, 3.3 và Hình 4.1 cũ trong CT25502-02_final.docx; thêm hai sơ đồ mới ở Chương 4; chỉnh câu dẫn và danh mục. Giữ mục 2.1 Chương 2, bảng và các biểu đồ dataset/thực nghiệm.

Thiết kế đã duyệt: Hình 4.1 kiến trúc tổng thể, phân biệt chuẩn bị/huấn luyện/đối sánh với ứng dụng; Hình 4.2 luồng dữ liệu có đầu vào, xử lý, đầu ra và phản hồi. Dùng tiếng Việt, không thêm lệnh, payload hay tên kiểm thử vào báo cáo.

- [x] Kiểm tra ảnh/chú thích hiện có và luồng backend, cơ sở dữ liệu, mô hình.
- [x] Tạo hai hình PNG/SVG bằng mã trong experiments/report_system_diagrams.py, kiểm tra bố cục.
- [x] Chụp bản nguồn, thay đúng bốn hình, bổ sung hai hình/câu dẫn vào bản Word trong workspace.
- [x] So sánh mục 2.1, bảng và ảnh còn lại; cập nhật mục lục, kết xuất Word, kiểm tra ảnh trang.
- [x] Sao lưu và cập nhật file Word được chỉ định, xác minh mã băm bản giao.

Bản hoàn chỉnh: output/documents/CT25502-02_final-so-do-he-thong.docx, 131 trang. Hình mới ở trang PDF 108 và 111 (số trang in 107 và 110). Đã kiểm tra hình cũ không còn nhúng, mọi ảnh còn lại giống từng byte, 38 bảng không đổi và mục 2.1 giữ nguyên. Đã xem ảnh toàn bộ trang qua contact sheets và kiểm tra trang sửa ở kích thước đầy đủ. Hai lần cập nhật file gốc bị Windows chặn ngay ở bước đọc mã băm vì file đang được tiến trình khác giữ; chưa tạo bản sao lưu ngoài workspace hay ghi đè file gốc. Cần file gốc được đóng để thực hiện bước cuối, không cần xin lại quyền thay sơ đồ đã duyệt.

Hoàn tất sau khi người dùng đóng file: phát hiện bản vừa lưu có thay đổi cột bảng thuộc tính và tiêu đề “Giá trị mặc nhiên”. Đã chụp source_closed_current.docx, dựng lại từ bản mới nhất và kiểm tra bảng/ảnh/mục 2.1 so với bản này. Đã sao lưu thành CT25502-02_final_truoc-doi-so-do-20261128.docx và cập nhật file gốc; mã băm bản giao khớp bản kiểm tra, ghi trong delivery.json.

Căn cứ mã nguồn: final_system/data_pipeline.py; final_system/training.py; final_system/engine.py; final_system/feedback.py; backend/m5_api.py; database/m5_repository.py; experiments/comparison_v3/ và experiments/lazada_daily/. Định giá ứng dụng dùng M5, UCI là nhánh dự báo lượng bán, Lazada khảo sát riêng. Không vẽ Transformer như mô hình đang phục vụ giao diện; không vẽ phản hồi tự thay nhãn train hoặc huấn luyện lại PPO theo từng yêu cầu. Không vẽ tự động triển khai giá ngoài thị trường.

Đây là thay đổi tài liệu và mã vẽ hình, không thay đổi hành vi ứng dụng hoặc huấn luyện lại mô hình. Kiểm tra cần thiết là tính đúng sơ đồ, bảo toàn nội dung và bố cục Word, không thêm kiểm thử mô phỏng cho mã bố trí hình.
