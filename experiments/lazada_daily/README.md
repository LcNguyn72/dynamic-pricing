# Đối sánh dự báo Lazada theo ngày

## Đối chứng bổ sung và đường dẫn dùng khi bàn giao

Xem [hướng dẫn tái lập](../../README_REPRODUCTION.md). Đầu vào mặc định hiện nằm trong `data/reproduction/training_archive/experiments/artifacts/lazada_daily_v2/`, gồm bản CSV đóng băng từ máy train; không dùng CSV crawler đang cập nhật. Các đầu ra mới vẫn ghi ở `experiments/artifacts/`.

Đối chứng chính cho bảng bổ sung 489 quan sát:

```bash
python -m pip install -r experiments/lazada_daily/requirements-ablation.txt
python -m experiments.lazada_daily.report_ablation --prepare-only
python -m experiments.lazada_daily.report_ablation
```

Thực nghiệm này dự báo lượng bán một ngày tiếp theo với giá của ngày mục tiêu được cung cấp. Nó dùng dữ liệu Lazada để huấn luyện lại mô hình; không chuyển nguyên trọng số UCI/M5 và không đánh giá doanh thu tối ưu giá.

## Chạy và chạy tiếp

Từ thư mục gốc dự án, dùng môi trường đã có PyTorch, XGBoost, statsmodels, pandas và Matplotlib:

```powershell
python -m experiments.lazada_daily --device auto
```

Đầu ra mặc định: `experiments/artifacts/lazada_daily_v2`.

Nếu dừng bằng Ctrl+C, chạy lại đúng lệnh để tiếp tục. Mỗi epoch neural lưu mô hình hiện tại, mô hình tốt nhất, bộ tối ưu và trạng thái ngẫu nhiên. Các đơn vị XGBoost đã hoàn thành và các mô hình thống kê từng sản phẩm được dùng lại. Công việc đang thực hiện giữa hai lần lưu sẽ làm lại. Thư mục đầu ra có khóa chống hai tiến trình cùng ghi.

Nguồn dữ liệu, cấu hình hoặc mã huấn luyện thay đổi sẽ bị từ chối dùng lại kết quả cũ. Khi đó dùng thư mục mới qua `--output`. Kiến trúc neural từ chối tiếp tục checkpoint trên thiết bị khác; cần dùng cùng môi trường thư viện và thiết bị để bảo đảm tái lập.

Chỉ kiểm tra lại kết quả hoặc vẽ hình:

```powershell
python -m experiments.lazada_daily --stage verify
python -m experiments.lazada_daily --stage charts
python -m unittest experiments.test_lazada_daily -v
```

## Giao thức

- Lượng bán là `daily_sold`, giá tính bằng VNĐ; một bản ghi cho từng sản phẩm–ngày. Nhiều lần chụp cùng ngày giữ lần hợp lệ cuối cùng.
- Giữ lịch ngày đầy đủ. Không thay ngày thiếu bằng lượng bán 0; không nén lịch rồi dùng ngày quan sát trước làm ngày liền trước.
- Chia theo lịch: 70% huấn luyện, đến mốc 85% xác thực, phần còn lại kiểm thử. Tham số mô hình và chuẩn hóa chỉ được học từ huấn luyện; không ước lượng lại trên huấn luyện cộng xác thực.
- Chọn sản phẩm bằng huấn luyện: ít nhất 14 ngày quan sát và ít nhất một cửa sổ huấn luyện gồm bảy ngày lịch liên tiếp.
- Mọi phương pháp cùng đánh giá một quan sát nếu nhãn ngày đó và bảy ngày lịch trước đều có lượng bán, giá hợp lệ. Thứ hạng phải đọc cùng độ phủ và các ngày bị loại.
- Dự báo cuốn chiếu một ngày: lượng bán của những ngày kiểm thử đã qua có thể làm lịch sử; lượng bán ngày mục tiêu không vào đặc trưng. Giá ngày mục tiêu được coi là điều kiện đã biết.
- Không hạ trần đột biến trong lượt chính. Các dự báo được hoàn nguyên và chấm trên lượng bán gốc, kể cả các đột biến.
- Hai mốc: ngày trước và trung bình bảy ngày. OLS theo giá và xu hướng, ARIMAX(1,0,0) theo từng sản phẩm. Khi không ước lượng được, dùng trung bình bảy ngày và ghi rõ trạng thái dự phòng.
- XGBoost, LSTM và Transformer huấn luyện chung nhiều sản phẩm. Sử dụng đặc trưng lịch sử lượng bán, giá, lịch ngày và biểu diễn sản phẩm. Không bịa nhãn khuyến mãi hoặc đặc trưng SNAP cho Lazada.
- XGBoost dùng nhãn log lượng bán; neural dùng nhãn log lượng bán chuẩn hóa theo thống kê huấn luyện từng sản phẩm. ARIMAX sử dụng chuẩn hóa tuyến tính như mô hình sẵn có của dự án.
- LSTM một lớp 32 đơn vị; Transformer hai lớp, chiều biểu diễn 32, bốn đầu chú ý; biểu diễn sản phẩm 8 chiều. Đây là kiến trúc điều chỉnh cho dữ liệu ngày ngắn, không phải tái lập Transformer theo Song.
- Chọn siêu tham số ở seed 42 theo RMSE xác thực trên lượng bán gốc, rồi giữ cấu hình cho năm seed. Chi tiết trong `protocol.json` và các tệp lựa chọn mô hình.

## Đọc kết quả

- `metrics_summary.csv`: trung bình và độ lệch chuẩn mẫu qua seed; phương pháp xác định chỉ báo một kết quả.
- `metrics_per_seed.csv`, `metrics_per_sku.csv`: chi tiết theo lần chạy và sản phẩm; MAE/RMSE có đơn vị sản phẩm/ngày, WAPE là phần trăm.
- `predictions`: từng dự báo với nhãn gốc, ngày, giá và trạng thái dùng mô hình chính/dự phòng.
- `statistics/native_coverage.csv`: mô hình nào thực sự ước lượng được và lý do ARIMAX phải dự phòng.
- `metrics_native_common.csv`: bảng bổ sung trên cùng quan sát mà cả OLS và ARIMAX có mô hình chính; không thay mẫu số bảng chính.
- `daily_coverage.csv`, `split_distributions.csv`: ngày thiếu, độ phủ và phân bố lượng bán theo tập.
- `sanity_zero_baseline.json`: tham chiếu dự báo luôn bằng 0, được bổ sung sau khi xem lượt v1 để làm rõ ảnh hưởng của dữ liệu thưa; không dùng để tinh chỉnh mô hình và không được gọi là đối chứng đã định trước.
- `RESULTS.txt`: giải thích ngắn kết quả và giới hạn.
- `figures`: sáu cặp PNG/SVG gồm so sánh sai số, phân bố lỗi, dự báo so với quan sát, đường học, histogram và độ phủ, sai số theo sản phẩm.
- `verification.json`: kiểm tra đủ phương pháp/seed, cùng khóa đánh giá, nhãn gốc và mã băm dữ liệu. `source_snapshot` giữ mã nguồn của lượt chạy.

Không so trực tiếp điểm theo ngày với điểm của các lượt Lazada kỳ ba ngày. Dữ liệu ngắn, nhiều lượng bán bằng 0 và đã được khảo sát trước; kết quả có tính thăm dò, chưa chứng minh tổng quát hóa hay hiệu quả định giá ngoài thị trường. v1 được giữ riêng; v2 bổ sung sửa lỗi chạy tiếp đúng tại ranh giới early stopping và đã chạy lại toàn bộ.
