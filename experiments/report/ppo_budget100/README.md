# Thực nghiệm 2 · Validation trên 100 chuỗi M5

Hai chính sách PPO + ARIMAX và PPO + Song được huấn luyện lại với seed 42, 123 và 456. Mỗi lượt dùng cùng 100 chuỗi V2 (10 chuỗi/cửa hàng), cùng khởi đầu, môi trường Gaussian và các tham số của lượt đối chứng trước. Mỗi lượt đi liên tục tới 200.192 bước. Sau mỗi mốc 2.048, 8.192, 16.384, 32.768, 65.536, 100.096 và 200.192, chương trình ghi checkpoint sau khi cập nhật chính sách.

## Checkpoint

Trong `checkpoints/<nhánh>/seed_<seed>/step_<mốc>/` có chính sách SB3 `policy.zip` và `checkpoint.json` ghi seed, số bước, độ phủ và SHA-256. Với nhánh Song, `song_feedback.pt` chứa trọng số bộ dự báo sau phản hồi tại chính mốc đó. Đánh giá nạp lại cả hai thành phần của nhánh Song, khởi tạo lại lịch sử phản hồi ở đầu mỗi chuỗi và dùng hành động tất định. Trạng thái và bộ chuẩn hóa ARIMAX của từng chuỗi nằm trong đầu vào cố định. Chỉ nạp các tệp mô hình và pickle tin cậy.

- `inputs/pilot.pkl` là danh sách chuỗi, bộ mô phỏng đã fit, thang chuẩn hóa và danh sách 10 chuỗi đối chiếu của lượt cũ. Phần tuần validation lưu ngày, sự kiện, SNAP. Nhu cầu dùng tính doanh thu do simulator sinh theo giá mà chính sách chọn.
- `inputs/song.pt` là bộ dự báo Song ban đầu, đã học trên 16.002 cửa sổ train trong năm epoch. Cả ba seed dùng chung bộ này.
- `checkpoint_index.csv` lập chỉ mục 42 checkpoint của sáu lượt huấn luyện. Có thể chấm lại một mốc tùy chọn từ các tệp này.
- `validation/<nhánh>/seed_<seed>/step_<mốc>.csv` ghi doanh thu từng chuỗi trên cả hai môi trường. `grid.csv` là doanh thu và số giá ứng viên thực tế của lưới với cùng SKU, seed và môi trường.
- `by_seed.csv`, `summary.csv` và `budget_curve.png` chứa số liệu gộp và hình đưa vào báo cáo. `check_original10.csv` đối chiếu từng doanh thu PPO và lưới trên 10 chuỗi cũ. `roster.csv` và `audit.json` lưu phạm vi và kiểm tra tính đầy đủ.

## Chấm lại

Chạy từ thư mục gốc repo, với môi trường Python ghi trong `audit.json`. Ví dụ chấm lại riêng checkpoint 200.192 của PPO + Song.

```powershell
python -m experiments.ppo_budget100 score --branch song --seed 42 --steps 200192
```

Để chấm lại toàn bộ từ checkpoint, chạy các lệnh sau.

```powershell
python -m experiments.ppo_budget100 grid
foreach ($branch in 'arimax','song') {
    foreach ($seed in 42,123,456) {
        python -m experiments.ppo_budget100 score --branch $branch --seed $seed
    }
}
python -m experiments.ppo_budget100_report
```

Để tái tạo trong một bản sao repo chỉ còn `inputs/` và chưa có checkpoint, thay `score` bằng `run` trong vòng lặp. Lệnh `train` chỉ huấn luyện. Khi checkpoint cuối cùng đã tồn tại, chương trình xác minh các tệp của cả bảy mốc trước khi sử dụng.

## Phạm vi diễn giải

Chấm 100 chuỗi × 20 tuần validation đầu tiên cho mỗi phương pháp, seed và simulator (Gaussian hoặc kernel có trễ 0,75). Gộp doanh thu theo seed rồi tính 100 × (doanh thu PPO / doanh thu lưới − 1). Bảng và đường học dùng trung bình cùng độ lệch chuẩn mẫu qua ba seed. Các tuần validation nằm sau train và sử dụng cùng danh mục chuỗi. Chênh lệch giữa các seed phản ánh cả ngẫu nhiên khi học chính sách và nhiễu mô phỏng ghép cặp. Bảy mốc được công bố đầy đủ, không chọn theo kết quả test.

