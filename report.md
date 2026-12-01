# Báo cáo Day 17 · Neural Network Architectures

**Thiết lập chung:** Toàn bộ thí nghiệm phân loại chạy trên CPU (`torch 2.15.0+cpu`), `n_train = 55,000`, `epochs = 2`. Các số liệu dưới đây trích trực tiếp từ `results.csv` và `diffusion.csv`.

---

## 1. So sánh MLP (`raw_mlp`) và CNN (`cnn w8-flatten`)

| Model | Config | Params | `val_acc` (3 seed) | `test_acc` (3 seed) | `shift4_acc` (3 seed) | `p95_ms` (trung bình) | `train_s` (trung bình) |
|---|---|---:|---:|---:|---:|---:|---:|
| `raw_mlp` | `default` | 50,890 | 0.9523 ± 0.0041 (95.23%) | 0.9583 ± 0.0034 (95.83%) | 0.2914 ± 0.0105 (29.14%) | 0.050 | 1.8 s |
| `cnn` | `w8-flatten` | 9,098 | 0.9809 ± 0.0016 (98.09%) | 0.9848 ± 0.0010 (98.48%) | 0.6306 ± 0.0125 (63.06%) | 0.434 | 18.7 s |

- **Hiệu quả tham số và độ chính xác:** CNN có **9,098 tham số** (ít hơn MLP **5.59 lần**, so với 50,890 tham số) nhưng đạt `val_acc` cao hơn **+2.86 điểm %** (98.09% so với 95.23%) và `test_acc` cao hơn **+2.65 điểm %** (98.48% so với 95.83%).
- **Vai trò của việc dùng chung kernel (weight sharing):** Trong `RawMLP`, mỗi pixel đầu vào (784 chiều) kết nối riêng với từng nơ-ron ẩn nên cùng một nét gạch ở hai vị trí khác nhau phải học lại trọng số riêng. Ngược lại, `conv2d` trượt **cùng một kernel 3×3** qua mọi ô cục bộ (`F.unfold`), giúp giảm mạnh số tham số, khai thác tính cục bộ 2D (cạnh, góc, vòng cung) và tổng quát hóa tốt hơn ngay cả khi ảnh bị dịch nhẹ (`shift4_acc` của CNN đạt 63.06% so với 29.14% của MLP). Tuy nhiên, CNN gốc vẫn dùng `flatten` ở lớp phân loại nên khi dịch 4 pixel, `val_acc` vẫn giảm mạnh từ 0.9820 xuống `val_shift4 = 0.6126` (seed 0).

---

## 2. Ảnh hưởng của phép xáo pixel (`--permute`) ở seed 0

| Model | Config | Ảnh gốc `val_acc` | Ảnh xáo `val_acc` | Chênh lệch `val_acc` | Ảnh gốc `test_acc` | Ảnh xáo `test_acc` | Chênh lệch `test_acc` |
|---|---|---:|---:|---:|---:|---:|---:|
| `raw_mlp` | `default` | 0.9482 | 0.9528 | +0.0046 (+0.46 pp) | 0.9552 | 0.9586 | +0.0034 (+0.34 pp) |
| `cnn` | `w8-flatten` | 0.9820 | 0.9452 | -0.0368 (-3.68 pp) | 0.9847 | 0.9492 | -0.0355 (-3.55 pp) |

- **Giải thích:** MLP xem ảnh là vector 784 phần tử phẳng và mọi cặp đầu vào–nơ-ron ẩn đều bình đẳng, nên một hoán vị pixel cố định chỉ tương đương việc đổi thứ tự các hàng của ma trận `W1` — độ chính xác gần như không đổi (thậm chí nhỉnh nhẹ +0.46 pp do nhiễu khởi tạo/ngẫu nhiên).
- Ngược lại, CNN phụ thuộc mạnh vào **vị trí tương đối (tính lân cận 2D)** của các pixel trong cửa sổ 3×3 và phép gộp `MaxPool2d(2)`. Khi xáo pixel, các pixel cạnh nhau không còn tạo thành nét hay cạnh có nghĩa, phá vỡ inductive bias cục bộ của convolution khiến `val_acc` của CNN tụt **3.68 điểm %** (từ 0.9820 xuống 0.9452) và thấp hơn cả MLP trên dữ liệu đã xáo.

---

## 3. Thử nghiệm cải tiến ở seed 0 và so sánh kiến trúc (Bước 3)

Baseline đối chiếu tại seed 0: `cnn w8-flatten` (`val_acc = 0.9820`, `val_shift4 = 0.6126`). Ngưỡng lọc theo rubric: `val_acc >= 0.9820 - 0.0050 = 0.9770`.

| Model | Config | Họ kiến trúc | Params | `val_acc` | `val_shift4` | Đạt ngưỡng val? | `p95_ms` | `train_s` |
|---|---|---|---:|---:|---:|---|---:|---:|
| `cnn` (gốc) | `w8-flatten` | CNN | 9,098 | 0.9820 | 0.6126 | Baseline | 0.469 | 18.7 s |
| `cnn` | `w8-flatten-aug2` | CNN | 9,098 | **0.9800** | **0.9088** | **Đạt** (-0.20 pp) | 0.278 | 21.0 s |
| `cnn_attn` | `default` | CNN+attention | 15,306 | **0.9792** | **0.8840** | **Đạt** (-0.28 pp) | 0.779 | 25.4 s |
| `cnn` | `w8-flatten-bn` | CNN | 9,146 | **0.9816** | 0.6386 | **Đạt** (-0.04 pp) | 0.431 | 21.2 s |
| `lstm` | `default` | recurrence | 24,714 | 0.9682 | 0.4762 | Loại (-1.38 pp) | 0.469 | 7.4 s |
| `cnn` | `w8-gap` | CNN | 1,418 | 0.6622 | 0.6484 | Loại (-31.98 pp) | 0.530 | 18.4 s |

- **So sánh với kiến trúc khác CNN và sự đánh đổi:**
  - `cnn_attn` (15,306 tham số) kết hợp conv stem với self-attention trên lưới 7×7 và global pooling giúp tăng mạnh `val_shift4` lên **0.8840** (+27.14 pp so với CNN gốc) mà vẫn giữ `val_acc = 0.9792`. Tuy nhiên, cái giá phải trả là tăng **1.68× số tham số**, tăng độ trễ inference (`p95_ms = 0.779 ms` so với `0.469 ms`) và tăng thời gian huấn luyện (`25.4 s` so với `18.7 s`).
  - `lstm` (24,714 tham số) đọc ảnh tuần tự theo từng hàng 28 pixel nên huấn luyện rất nhanh trên CPU (`7.4 s`), nhưng thiếu inductive bias không gian 2D khiến cả `val_acc` (`0.9682`) và `val_shift4` (`0.4762`) đều kém CNN gốc đáng kể.
  - `cnn w8-gap` (1,418 tham số) gần như bất biến dịch chuyển (`val_shift4 = 0.6484` gần bằng `val_acc = 0.6622`), nhưng việc lấy trung bình toàn ảnh trên chỉ 16 kênh làm mất thông tin vị trí tương đối giữa các nét (dễ nhầm các chữ số đối xứng/gần giống), khiến `val_acc` tụt mạnh.
  - `cnn w8-flatten-bn` ổn định nhẹ (`val_shift4` tăng +2.60 pp) nhưng không giải quyết tận gốc việc lớp `flatten` học thuộc tọa độ trung tâm.

---

## 4. Cấu hình đề xuất, kết quả qua 3 seed và rủi ro thực tế

- **Cấu hình chọn:** Model `cnn`, config `w8-flatten-aug2` (`--model cnn --augment 2`).
- **Lý do chọn (theo tập validation):** Trong 3 cấu hình đạt ngưỡng `val_acc >= 0.9770` ở seed 0 (`w8-flatten-aug2`, `cnn_attn default`, `w8-flatten-bn`), `cnn w8-flatten-aug2` đạt **`val_shift4 = 0.9088` cao nhất** (+29.62 pp so với CNN gốc), chỉ giảm 0.20 pp trên `val_acc` (`0.9800` vs `0.9820`), đồng thời **không tăng số tham số** (giữ nguyên 9,098 tham số) và không tăng độ trễ dự đoán lúc suy luận.

**Đối chiếu qua 3 seed (0, 1, 2) — báo cáo số đo trên tập test:**

| Model & Config | `val_acc` | `val_shift4` | `test_acc` | `shift2_acc` | `shift4_acc` | `train_s` | `p95_ms` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cnn w8-flatten` (gốc) | 0.9809 ± 0.0016 | 0.6055 ± 0.0112 | 0.9848 ± 0.0010 | 0.9530 ± 0.0068 | 0.6306 ± 0.0125 | 18.7 ± 0.1 s | 0.434 ± 0.039 |
| `cnn w8-flatten-aug2` (chọn) | 0.9791 ± 0.0009 | **0.9002 ± 0.0076** | **0.9851 ± 0.0007** | **0.9770 ± 0.0009** | **0.9099 ± 0.0064** | 21.2 ± 0.4 s | 0.502 ± 0.195 |

Trên tập test qua 3 seed, `cnn w8-flatten-aug2` giữ vững `test_acc` (**98.51 ± 0.07%** so với **98.48 ± 0.10%** của baseline), tăng `shift2_acc` từ **95.30%** lên **97.70%** (+2.40 pp), và cải thiện vượt bậc `shift4_acc` từ **63.06 ± 1.25%** lên **90.99 ± 0.64%** (+27.93 pp, vượt xa độ lệch chuẩn).

- **Một rủi ro khi dùng thực tế:** Mô hình chỉ được huấn luyện với phép dịch ngẫu nhiên giới hạn trong **±2 pixel** trên nền đen sạch của MNIST và vẫn dùng đầu phân loại `flatten` (phụ thuộc tọa độ tuyệt đối). Khi triển khai thực tế (ví dụ đọc chữ số viết tay từ ảnh chụp biểu mẫu), nếu chữ số bị **lệch lớn hơn (>4–6 pixel), xoay nghiêng, thay đổi tỷ lệ kích thước, bị cắt viền hoặc có nhiễu nền/ánh sáng**, độ chính xác vẫn có thể sụt giảm mạnh; cần kết hợp bước căn chỉnh vùng chữ số (crop/deskew) hoặc mở rộng augmentation và kiến trúc bất biến hơn.

---

## 5. Phần Bonus · Bước 4 Diffusion (`TinyUNet`, `ddim_eta1`)

Huấn luyện `TinyUNet` (349,633 tham số) trên CPU trong 3 epoch với toàn bộ `n_train = 55,000` (`train_s = 679.0 s`, loss giảm từ `0.1323` → `0.0422` → `0.0364`), sinh 64 ảnh cùng seed với 200, 20 và 5 lần gọi mạng (`diffusion.csv`):

| Số lần gọi mạng (`network_calls`) | Thời gian sinh 64 ảnh (`seconds_for_64`) | Thời gian / 1 lần gọi (`ms_per_call`) | Ảnh mẫu | Nhận xét chất lượng |
|---:|---:|---:|---|---|
| 200 | 19.95 s | 99.7 ms | `samples_200.png` | Nét chữ sắc nét nhất, nền đen sạch, nhiều chữ số (0, 1, 2, 3, 4, 6, 7, 9) hiện rõ ràng và liền mạch. |
| 20 | 1.94 s | 96.9 ms | `samples_20.png` | Nhanh gấp **~10.3×** so với 200 bước; chất lượng nét và độ sạch nền gần tương đương 200 bước. |
| 5 | 0.48 s | 96.8 ms | `samples_5.png` | Nhanh gấp **~41.6×**, nhưng bước nhảy khử nhiễu quá lớn khiến viền nét bị nhòe mờ và còn nhiễu xám quanh chữ. |

| 200 lần gọi mạng (19.95 s) | 20 lần gọi mạng (1.94 s) | 5 lần gọi mạng (0.48 s) |
|---|---|---|
| ![200 steps](samples_200.png) | ![20 steps](samples_20.png) | ![5 steps](samples_5.png) |

Kết quả xác nhận thời gian lấy mẫu diffusion tỉ lệ tuyến tính gần như tuyệt đối với số lần gọi mạng (`ms_per_call` ổn định quanh `96.8–99.7 ms/lần gọi`), và việc dùng DDIM 20 bước mang lại điểm cân bằng tốt nhất giữa tốc độ và chất lượng ảnh.
