# Chạy lại phần bổ sung theo nhận xét

Tất cả đường dẫn mặc định được tính từ thư mục chứa README này, không phụ thuộc tên người dùng, ổ đĩa hay đường dẫn máy train. Chạy các lệnh dưới đây tại thư mục gốc dự án. Dùng Python 3.11, CPU trên Linux hoặc Windows; không cần Conda nếu đã có Python phù hợp.

## 1. Nội dung bàn giao

Nộp mã nguồn qua Git và gửi riêng folder `data/reproduction/` (có thể nén ZIP). Bản đầu vào đã được chuẩn bị trong dự án này: 224 file, khoảng 188 MB theo dung lượng byte. Không cần gửi folder máy train đầy đủ.

```text
dynamic-pricing/
├── README_REPRODUCTION.md
├── experiments/
│   ├── __init__.py
│   ├── forecast_torch.py
│   ├── test_lazada_daily.py
│   ├── report_revision_audit.py
│   ├── report_revision_sources.py
│   ├── report_revision_charts.py
│   └── lazada_daily/           # giữ các file .py, protocol.json, README và requirements
└── data/reproduction/          # gửi riêng, không lưu trong Git
    ├── input_manifest.json
    ├── ols_3day/
    └── training_archive/
        ├── experiments/artifacts/lazada_daily_v2/
        ├── experiments/artifacts/comparison_v3/
        └── final_system/runtime/source_runs/lazada/20261127T081012978950Z-lazada/
```

Các file có tên `artifacts` hoặc `runtime` **bên trong `data/reproduction/` là đầu vào đóng băng**, dùng kiểm tra cùng khóa test, tham số lựa chọn cũ, trạng thái ARIMAX và nguồn OLS. Giữ nguyên tên/cấu trúc để kiểm tra hash. Bộ này không chứa checkpoint neural hay hình/log của lượt bổ sung. Không xóa các dự báo cũ trong bộ đầu vào: đối chứng chính cần chúng để đối chiếu lượt gốc.

`experiments/lazada_daily/` cần các file `__init__.py`, `__main__.py`, `data.py`, `models.py`, `run.py`, `analysis.py`, `charts.py`, `protocol.json`, `report_ablation.py`, `ablation.py`, `test_ablation.py`, `requirements-ablation.txt`, `README.md`. Có thể nộp nguyên thư mục, trừ `__pycache__/`.

## 2. Cài đặt

```bash
python -m venv .venv
```

Kích hoạt trên Linux: `source .venv/bin/activate`. Trên Windows PowerShell: `.venv\Scripts\Activate.ps1`.

```bash
python -m pip install -r experiments/lazada_daily/requirements-ablation.txt
```

Chỉ khi cần sinh biểu đồ:

```bash
python -m pip install "matplotlib>=3.9,<4"
```

Hai script kiểm tra M5/OLS chỉ cần NumPy và pandas, không train mô hình. Không cần cài toàn bộ `requirements-experiments.txt` cho ablation LSTM/Transformer và các kiểm tra này.

## 3. Kiểm tra dữ liệu và chạy đối chứng chính

```bash
python -m unittest experiments.lazada_daily.test_ablation -v
python -m experiments.lazada_daily.report_ablation --prepare-only
python -m experiments.lazada_daily.report_ablation
```

Lệnh chính kiểm tra đúng 489 quan sát test của 136 SKU, so sánh Softplus/tuyến tính với tham chiếu luôn dự báo 0. Kết quả mới được ghi vào `experiments/artifacts/lazada_report_ablation_489/`; dữ liệu đóng băng không bị sửa. Muốn chạy độc lập vào folder khác:

```bash
python -m experiments.lazada_daily.report_ablation --output experiments/artifacts/lazada_report_ablation_new
```

`ablation.py` là lượt đối chứng trực tiếp từ CSV, không phải lệnh chính để tái lập bảng bổ sung có kiểm tra khóa lịch sử. Khi cần khảo sát dữ liệu mới có thể truyền `--source`; không thay dữ liệu mới vào bảng của lượt cũ.

Lệnh kiểm thử trên chỉ chạy các kiểm tra ablation; file `experiments/test_lazada_daily.py` vẫn cần được nộp vì cung cấp dữ liệu giả cho các kiểm tra này. Muốn chạy toàn bộ bộ test Lazada gốc hoặc đối sánh cả OLS/ARIMAX/XGBoost, cần nộp thêm `final_system/` và cài các thư viện đầy đủ theo `requirements-experiments.txt`.

## 4. Kiểm tra giải trình và sinh hình

```bash
python -m experiments.report_revision_audit
python -m experiments.report_revision_sources
python -m experiments.report_revision_charts
```

Audit kiểm tra scaler Train-only và phân hoạch 18.246 = 18.055 + 191 trên M5. Script sources kiểm tra nguồn OLS, mã nguồn lưu và miền giá UCI. Script charts cần chạy đối chứng chính xong trước; hình ghi vào `output/report_revision_support/revision_20261206/figures/`.

Các lệnh đọc mặc định bộ `data/reproduction/`. Nếu cần dùng nguyên folder máy train ở vị trí khác, audit/sources nhận `--archive`; đối chứng nhận `--reference` trỏ đến thư mục `lazada_daily_v2`. Đường dẫn tương đối truyền qua các tùy chọn được tính từ thư mục đang chạy lệnh; các đường dẫn mặc định được đặt trực tiếp trong script theo gốc dự án.

## 5. Không cần nộp

- `experiments/artifacts/` ở gốc dự án: checkpoint, dự báo, metric và hình được sinh khi chạy.
- `output/`, `tmp/`, `models_2y/`, `__pycache__/`, `.venv/`, `.conda-envs/`, `.runtime-cache/`.
- `.env`, thông tin đăng nhập, môi trường Python/Conda.
- Các script dựng bản ghi thay đổi và xuất Word không bắt buộc để chạy mô hình: `build_report_revision.py`, `export_report_revision_docx.py`, `export_revision_submission_docx.py`.

Nếu nộp cả hệ thống ban đầu, giữ thêm toàn bộ mã nguồn `experiments/`, `final_system/`, `backend/`, `frontend/`, `database/`, `crawler/`, các file requirements và hướng dẫn hiện có. Bỏ `final_system/runtime/` ở gốc dự án; cần gửi thêm dữ liệu nguồn M5/UCI hoặc làm bước tải và chuẩn bị dữ liệu trong README chính. Bộ `data/reproduction/` phục vụ tái lập phần nhận xét, không thay thế toàn bộ dữ liệu để train lại mọi thí nghiệm của luận văn.
