# Thực nghiệm 3 · Ràng buộc hệ số giá của Lưới ARIMAX

## Dữ liệu và phạm vi

Dùng [gói M5 V2 của dự án](https://github.com/LcNguyn72/dynamic-pricing/releases/tag/du-lieu-v2). SHA-256 của zip là `f7341149c5291a44d92853fbd04648a50e3859b4c825ca086a7584464c9a2f6e`. Panel có 193 tuần train, 42 tuần validation và 42 tuần test. Hai lưới dùng 20 tuần test đầu. Giữ nguyên miền giá, tie-break, 41 giá lưới kèm giá hiện tại, quy tắc phản hồi, hai simulator và năm seed của comparison_v3.

- `scope/`, `unrestricted/`, `cohort.json`, `roster.csv` giữ nguyên kết quả fit theo mặc định của V3. Bộ tối ưu báo chưa hội tụ ở hai chuỗi. Lượt mặc định có 18.245 fit và 18.054 chuỗi định giá.
- `optimizer_retry.csv` ghi lần thử lại cho mọi lỗi số có điểm khởi đầu train-only V2. Cùng mô hình, dữ liệu train và tối đa 50 vòng lặp. Bộ tham số V2 chỉ dùng làm điểm khởi đầu. Chỉ một trong hai chuỗi có bộ này và hội tụ khi ước lượng lại. `free_for_pricing/`, `reconciled_scope/`, `pricing_roster.csv` và `cohort_reconciled.json` lưu tập tái dựng 18.055 chuỗi. Danh sách mã của lần chạy gốc chưa có để xác nhận từng mã. Các tệp bắt đầu bằng `strict_` cho biết kết quả ablation khi giữ riêng 18.054 chuỗi của lượt mặc định.
- `scope_by_store.csv` và `forecast_status_by_store.csv` đối chiếu số lượng theo cửa hàng. Lý do loại là quy tắc đầu tiên không đạt theo thứ tự trong hàm `load_store` của V3. Chương trình đối chiếu độc lập các mã bị loại với hàm gốc.

## Mô hình và cách chấm

Giữ nghiệm tự do nếu hệ số giá đã không dương. Với nghiệm dương, ước lượng lại bằng likelihood SARIMAX(1,0,0) có chặn trên 0 cho hệ số giá. Xét hai điểm bắt đầu khả thi và nghiệm biên ở 0 (ước lượng lại hệ số chặn, AR và phương sai). Chọn nghiệm khả thi đã hội tụ có log-likelihood lớn nhất trong các ứng viên. Từng cập nhật phản hồi ridge một biến cũng được giới hạn ở 0. Hai chính sách dùng cùng chuỗi, lịch, lịch sử trước test và luồng nhiễu ghép cặp theo SKU–seed, sau đó duy trì lịch sử mô phỏng riêng.

- `coefficients/`, `nonpositive/`, `signs.json` lưu tham số và thống kê dấu trên train. Độ co giãn tham chiếu lấy độ dốc tuyến tính nhân với giá trung bình train chia lượng bình quân train, trước khi chặn lượng dự báo ở 0. Báo riêng dương sang biên 0 và dương sang âm.
- `actions/<store>/<simulator>_seed<seed>.npz` lưu hai mảng `prices`, `units` theo thứ tự [nhánh, SKU, tuần]. `branches`, `sku`, `week`, `bounds` định danh từng trục. `controls[:,0]` là tổng doanh thu 20 tuần tại cận trên train, `controls[:,1]` là tổng doanh thu giữ nguyên mức giá tuần đầu do lưới tự do chọn. Tệp JSON cạnh mỗi tệp NPZ lưu SHA-256.
- `revenue_by_seed.csv` và `contrasts.csv` chứa doanh thu mô phỏng và các so sánh ghép cặp. Tính 100 × (doanh thu A / doanh thu B − 1) cho từng seed, sau đó lấy trung bình. Bootstrap 10.000 mẫu trên năm cặp seed theo giao thức của nhóm, có điều kiện theo danh mục và simulator.
- `action_summary.csv` và `action_counts_by_seed.csv` chứa số lượt và tỷ lệ chạm biên, chuyển giá và giữ giá. Tỷ lệ đổi giá dùng 19 lần chuyển giữa các tuần/episode. Phân loại biên và đổi giá với dung sai 10⁻⁸ của độ rộng miền giá train. Thuật ngữ “chuỗi giữ nguyên giá” trong tổng hợp nhiều seed được tính theo cặp SKU–seed. Có thể tách hành vi theo dấu hệ số train của lưới tự do qua cột `group`.
- `audit.json` ghi môi trường thực chạy, dấu vân tay dữ liệu/chương trình và đối chiếu doanh thu lưới tự do với Bảng 6.11 của báo cáo.
- `policy_action_differences.csv` đếm số quyết định, số episode và số mã có chênh lệch giá giữa hai nhánh sau khi áp cùng dung sai. `independent_check.json` ghi kết quả phát lại một mẫu từ cả 10 cửa hàng bằng hàm dự báo vô hướng và kernel gốc của dự án.

## Chạy lại

Từ thư mục gốc repo, dùng môi trường có các dependency của `experiments/comparison_v3/requirements.txt`. Thư mục cache là thư mục mới trên ổ cứng cục bộ. Chạy trong một bản sao riêng để giữ bản kết quả này.

```powershell
$m5zip = 'D:\M5-inputs\du-lieu-v2.zip'
$panels = Join-Path $env:TEMP ('m5-ablation-' + [guid]::NewGuid())
python -m experiments.m5_sign_cohort --v2-zip $m5zip --cache $panels --workers 5
python -m experiments.m5_sign_reconcile --cache $panels
python -m experiments.m5_sign_ablation fit --cache $panels --workers 5
python -m experiments.m5_sign_ablation simulate --cache $panels --workers 5
python -m experiments.m5_sign_summary
python -m experiments.m5_sign_verify --cache $panels
```

