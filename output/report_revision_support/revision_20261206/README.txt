Kết quả rà soát và thay đổi báo cáo ngày 06/12/2026.
Đọc ../thay_doi_bao_cao_20261206.txt để áp dụng thủ công các mục THÊM/SỬA/XÓA; Word giữ nguyên.
evidence_index.json ghi đầy đủ đường dẫn nguồn và hash Word.
m5_191_excluded_series.csv: danh sách 191 SKU, điều kiện đã tính lại độc lập từ panel.
m5_scope_by_store.csv: số ARIMAX fit, số định giá, số bị loại theo cửa hàng.
train_only_scaler_verification.json: tính lại thống kê observed Train của toàn bộ UCI/M5.
transformer_feature_channels.csv: kênh thực tế của Song theo từng shard.
uci_test_price_support.csv/json: đầu vào giá ngoài miền Train; không phải kết luận nhân quả của lỗi mạng.
ols_provenance_check.json: phân biệt OLS 172 mẫu trong Word với run 181 mẫu đã khôi phục.
source_review.json: đoạn mã nguồn gốc đã xác minh hash, tách refit trọng số khỏi fit scaler.
tests.txt: 12 kiểm tra đã qua.
figures/: hình ablation Lazada PNG/SVG/PDF và bảng số liệu, dùng đúng 489 mẫu.
Tái lập audit: python -m experiments.report_revision_audit
Thu thập nguồn/OLS/chẩn đoán giá: python -m experiments.report_revision_sources
Tái lập bảng ablation: python -m experiments.lazada_daily.report_ablation
Gen hình bằng Python có Matplotlib: python -m experiments.report_revision_charts
Tạo lại bản ghi: python -m experiments.build_report_revision
