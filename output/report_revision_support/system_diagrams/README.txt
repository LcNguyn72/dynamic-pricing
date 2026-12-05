THAY SƠ ĐỒ BÁO CÁO NGÀY 28/11/2026

Phạm vi đã được người dùng đồng ý: bỏ Hình 3.1, 3.2, 3.3 và Hình 4.1 cũ, gồm hình và chú thích. Thêm Hình 4.1 Kiến trúc tổng thể và Hình 4.2 Luồng dữ liệu tại Chương 4. Chỉnh câu dẫn liên quan và danh mục hình; giữ bảng, biểu đồ dữ liệu/thực nghiệm và mục 2.1 Chương 2.

Mã vẽ: experiments/report_system_diagrams.py.
Chạy từ thư mục dự án bằng môi trường có matplotlib:
python -m experiments.report_system_diagrams

system_architecture.png / .svg: phân tách khối chuẩn bị và huấn luyện, khối thực nghiệm, dữ liệu tuần M5 và mô hình phục vụ; giao diện, backend, cơ sở dữ liệu và dịch vụ mô hình. Nét đứt màu xanh lá là luồng nạp dữ liệu/mô hình; các liên kết hai chiều là yêu cầu–kết quả hoặc đọc–ghi dữ liệu.

system_data_flow.png / .svg: đầu vào nguồn, tiền xử lý, dữ liệu chia tập, huấn luyện, mô hình; yêu cầu định giá, lịch sử trước tuần mục tiêu, phản hồi, kiểm tra và hiệu chỉnh, dự báo/chọn giá và đầu ra; phản hồi được lưu cho các yêu cầu tương lai. Không đưa lượng bán tương lai vào dự báo; không đưa phản hồi vào nhãn train đã khóa.

Căn cứ: final_system/data_pipeline.py, training.py, engine.py, feedback.py; backend/m5_api.py; database/m5_repository.py; experiments/comparison_v3/ và experiments/lazada_daily/. Transformer nằm trong phần thực nghiệm, ARIMAX phục vụ M5. UCI có nhánh dự báo lượng bán; Lazada khảo sát riêng. PPO giữ trọng số khi suy luận; hệ số giá ARIMAX được hiệu chỉnh theo phản hồi hợp lệ. Lưu giá do người dùng xác nhận vào cơ sở dữ liệu không đồng nghĩa giá đã được triển khai ngoài thị trường.

source_original.docx: bản chụp nguồn trước thay sơ đồ.
source_closed_current.docx: bản người dùng vừa đóng và lưu, có sửa các bảng thuộc tính và đổi tiêu đề thành “Giá trị mặc nhiên”. Đây là nguồn thực tế của bản giao cuối; các chỉnh sửa đó được giữ nguyên. Có thể tái dựng bằng update_word.py --source output/report_revision_support/system_diagrams/source_closed_current.docx.
update_word.py: tạo bản Word mới trong output/documents; không tự ghi đè file người dùng.
replacement_evidence.json: danh sách bốn hình đã bỏ, mã băm, nội dung mục 2.1 và bảng để đối chiếu.
verify_diagrams.py / verification.json: kiểm tra bốn ảnh cũ không còn được nhúng, toàn bộ ảnh còn lại giống từng byte, bảng và mục 2.1 không đổi, chỉ có hai hình kiến trúc/luồng mới và không có chú thích hay tham chiếu lỗi.
render/: ảnh trang và PDF phục vụ kiểm tra nội bộ. LibreOffice không có trên máy; trình kết xuất mặc định được thử và lưu lỗi trong render_attempt.log. Bản Word được cập nhật mục lục và xuất bằng Microsoft Word chạy ẩn, sau đó chuyển PDF thành ảnh bằng Poppler.
