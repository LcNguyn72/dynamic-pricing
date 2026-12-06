# Đối chứng về tập test M5 và ngân sách PPO

## Dữ liệu và phạm vi

- Dữ liệu lịch sử lấy từ [gói V2 của dự án](https://github.com/LcNguyn72/dynamic-pricing/releases/tag/du-lieu-v2). Danh sách chuỗi dự báo và các khóa test lấy từ chính gói này. Hệ số ARIMAX cố định nằm trong `final_system/runtime/models`.
- Bốn tuần kế tiếp dùng [bản sao M5 trên Nixtla](https://github.com/Nixtla/m5-forecasts/blob/72b8e7fd3b565b3c538adcb1d1a05117d8562d7e/datasets/m5.zip), với nhãn từ `sales_test_evaluation.csv`. [Ban tổ chức M5](https://github.com/Mcompetitions/M5-methods) mô tả riêng hai giai đoạn validation và evaluation. Script kiểm tra SHA-256 của gói V2, gói ngoài kỳ và bộ tham số trước khi chấm.
- Quy ước dự báo được cố định trong [giao thức](../../test_reuse_ppo_protocol.json). Hai nửa 21 tuần của M5 đã xuất hiện trong các lượt đối sánh cũ. Bốn tuần sau ngày 22/05/2016 được dành cho lần chấm mô hình cố định này. Các lần điều chỉnh về sau cần một giai đoạn mới để xác nhận độc lập.
- Thử nghiệm ngân sách dùng 100 chuỗi chọn theo dữ liệu huấn luyện của mười cửa hàng. Cùng mười chuỗi đại diện dùng để chấm trong 20 tuần validation. Cấu hình ban đầu có bốn mốc đến 32.768. [Phần mở rộng](../../ppo_budget_extension.json) thêm ba mốc đã định đến 200.192 bước theo góp ý của giáo viên, trước khi huấn luyện chính sách Song. Mọi mốc đều được báo cáo. Ba seed của chính sách cùng dùng một bộ trọng số Song ban đầu huấn luyện lại trên train. Chênh lệch giữa các seed chưa bao gồm biến động do khởi tạo lại bộ dự báo ban đầu.

## Chạy lại từ thư mục gốc của repo

Cần Python, NumPy, pandas, PyTorch CPU, Stable-Baselines3, Gymnasium, threadpoolctl, Pydantic và Matplotlib. Phiên bản thực chạy được ghi trong `budget_audit.json`. Tải hai tệp zip theo liên kết trên. Ví dụ dùng PowerShell với thư mục dữ liệu và thư mục tạm riêng cho lần chạy.

```powershell
$inputDir = 'D:\M5-inputs'
$runCache = Join-Path $env:TEMP ('m5-budget-' + [guid]::NewGuid())
python -m experiments.test_reuse_holdout --v2-zip "$inputDir\du-lieu-v2.zip" --external-m5 "$inputDir\m5.zip"
python -m experiments.ppo_budget_validation prepare --v2-zip "$inputDir\du-lieu-v2.zip" --cache $runCache
python -m experiments.ppo_budget_validation grid --cache $runCache
foreach ($branch in 'arimax','song') {
    foreach ($seed in 42,123,456) {
        python -m experiments.ppo_budget_validation $branch --cache $runCache --seed $seed
    }
}
python -m experiments.ppo_budget_summary
```

## Đối chiếu số liệu

| Tệp | Nội dung |
| --- | --- |
| `forecast_summary.csv` và `forecast_by_store_week.csv` | MAE, RMSE gộp theo quan sát và thành phần sai số theo cửa hàng, tuần. Ngày trong tệp là thứ Hai đầu tuần. |
| `forecast_audit.json` | Dấu vân tay dữ liệu, phạm vi chuỗi, đối chiếu tuần nối tiếp và số quan sát bị loại. |
| `ppo_roster.csv`, `song_pretraining.csv` | Danh sách 100 chuỗi, 10 chuỗi chấm validation và sai số train của năm epoch tiền huấn luyện. |
| `ppo_arimax_*.csv`, `ppo_song_*.csv` | Doanh thu PPO và lưới ghép cặp theo seed, chuỗi, simulator và mốc bước. `training_seconds` là thời gian huấn luyện tích lũy, không gồm thời gian chấm validation. |
| `budget_by_seed.csv`, `budget_summary.csv`, `budget_curve.png` | Tổng doanh thu theo seed, chênh lệch phần trăm so với cùng lưới, trung bình và độ lệch chuẩn mẫu của ba seed. |
| `sampler_coverage.csv` | Số chuỗi kỳ vọng được ít nhất một hành động và kết quả của 1.000 lần mô phỏng cách lấy mẫu. |
| `grid_validation_counts.csv` | Số giá thực sự được lưới chấm trên từng episode validation sau khi khử trùng và doanh thu dùng đối chiếu lại với cả hai nhánh PPO. |
| `budget_audit.json` | Phiên bản môi trường, mã băm chương trình, số tương tác và các chuỗi chấm validation. |

