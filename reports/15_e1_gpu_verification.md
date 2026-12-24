# Kiểm chứng kỹ thuật trên GPU cho E1 QLoRA (Bước 15.8–15.9)

**Research Hash:** `47e880d682b81b75986bc427db21110c99cfa0b023154be844ccdd19f201812d` · **GPU:** `NVIDIA GeForce RTX 4050 Laptop GPU` (6 GiB VRAM, BF16)

Toàn bộ các phép thử bước **15.8** và **15.9** được thực thi ngoại tuyến bằng [scripts/smoke_e1_qlora_gpu.py](../scripts/smoke_e1_qlora_gpu.py) trong bốn tiến trình con cô lập (`15.8-train`, `15.8-infer`, `15.9-cont`, `15.9-resume`) để bảo đảm thu hồi 100% CPU RSS và VRAM giữa mỗi lần nạp mô hình. Tổng thời gian hoàn tất cả hai bước là **2 phút 02 giây**, đạt toàn bộ điều kiện kỹ thuật trước huấn luyện chính thức (`E1-AC02`, `AC07`–`AC15`, `AC17`).

## 1. Bước 15.8 — Nạp Qwen NF4, lô 2 × 8 rộng 246 token và suy luận nền mới

### Khởi tạo mô hình và cấu trúc LoRA

- Thời gian nạp `Qwen/Qwen2.5-3B-Instruct` revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`: **10,8672 giây**.
- RAM trống trước nạp: **7.138,89 MiB** (6,97 GiB); NVML VRAM trống trước nạp: **5.920,0 MiB**.
- Cấu trúc kiểm định thực tế: **36 block**, **252 projection `Linear4bit`** (`36 × 7`), **504 tensor LoRA** (`252 A + 252 B`), **3.085.938.688** tham số logic nền đóng băng, **14.966.784** tham số LoRA FP32 được phép học (**0,482659%** tổng tham số logic), `182` tham số nền không lượng tử hóa chuyển BF16 → FP32 qua `prepare_model_for_kbit_training`.

### Tổ hợp bắt buộc `2 × 8` với lô dài nhất 246 token ở cuối cửa sổ tích lũy (E1-AC13)

Chọn 16 mẫu Train `v1` dài nhất và đặt cặp chứa mẫu **246 token** vào micro-batch cuối (thứ 8/8, độ rộng các micro-batch: `[158, 159, 162, 170, 178, 181, 184, 246]`, `64` đích giám sát mỗi bước):

| Bước | LR đã dùng | Loss | Grad norm trước → sau clip | Thời gian (s) | Peak Allocated (MiB) | Peak Reserved (MiB) | NVML trống (MiB) | Nhiệt độ (°C) |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `0,0` | 0,469068 | 3,5878 → 1,0000 | 6,9851 | 4.289,49 | 5.150,00 | 660,0 | 44,00 |
| 2 | `1,5385e-6` | 0,469068 | 3,5809 → 1,0000 | 6,2660 | 4.403,68 | 5.176,00 | 634,0 | 50,26 |
| 3 | `3,0769e-6` | 0,469032 | 3,5764 → 1,0000 | 6,3650 | 4.403,68 | 5.176,00 | 634,0 | 48,65 |

- Ở bước 2 và bước 3 khi **toàn bộ trạng thái moment AdamW FP32 đã cấp phát đầy đủ** và lô rộng **246 token** chạy ở cuối cửa sổ tích lũy, hệ thống giữ ổn định đỉnh reserved **5.176,00 MiB** (còn **634,0 MiB** NVML trống), không xảy ra CUDA OOM. **Phê duyệt giữ nguyên cấu hình chính `2 × 8`, `max_length=256`**, không cần chuyển phương án dự phòng `1 × 16`.

### Kiểm thử Validation loss và Generation trên nền mới

- **Validation loss (8 mẫu Validation dài nhất, gồm mẫu 232 + 5 = 237 token):** 4 lô cỡ 2, 32 đích giám sát, loss = `0,458801`, mất **1,0071 giây**, đỉnh allocated `3.519,71 MiB`; sau khi chạy xong khôi phục chính xác `model.training=True` và `use_cache=False`.
- **Generation (tiến trình con nạp mới nền NF4 BF16 theo E0, gắn adapter vừa lưu ở chế độ `inference`, không merge):** 8 mẫu Validation dài nhất (đến 232 token, 2 lô cỡ 4), `0` đầu ra không hợp lệ, mất **2,0334 giây**, đỉnh allocated `2.208,27 MiB`, đỉnh reserved `2.266,00 MiB`, NVML trống `3.552,0 MiB`.

## 2. Bước 15.9 — Đối chiếu chạy liên tục vs dừng và khôi phục từ đĩa trên GPU (E1-AC14, E1-AC15)

Chạy 3 bước liên tiếp trên dữ liệu Train `v1` thật (`seed=42`, `data_seed=42`, `offset=48`, `permutation_sha256=e64265a365911bbede2cc87989a9cf1550de359137a1300e1c7957bd57b3c1f4`). Nhánh A chạy liên tục 3 bước và lưu checkpoint nguyên tử ở bước 2; Nhánh B chạy trong tiến trình con mới với seed khởi tạo khác (`seed+999`), nạp checkpoint bước 2 từ đĩa qua `find_latest_valid_checkpoint` + `load_model(..., "resume")` + `load_checkpoint_into_loop` + `restore_rng_state`, rồi chạy tiếp bước 3.

| Đại lượng đối chiếu tại bước 3 | Nhánh liên tục | Nhánh khôi phục từ đĩa | Sai khác cực đại | Dung sai khóa trước | Kết quả |
| --- | ---: | ---: | ---: | ---: | --- |
| Thứ tự mẫu & `offset` | 48 | 48 | Khớp tuyệt đối | Khớp tuyệt đối | Đạt |
| `lr_used` / `lr_next` | `3,0769e-6` / `4,6154e-6` | `3,0769e-6` / `4,6154e-6` | `0,0` | `0,0` | Đạt |
| Training loss | `0,2764050777441298` | `0,2764050777441298` | **`0,0`** | `≤ 1e-3` | Đạt |
| Grad norm trước clip | `4,860154628753662` | `4,860154628753662` | **`0,0`** | `≤ 1e-2` | Đạt |
| Grad norm sau clip | `0,9999997019767761` | `0,9999997019767761` | **`0,0`** | `≤ 1e-2` | Đạt |
| 14.966.784 tham số LoRA A/B | — | — | **`0,0`** | `≤ 1e-4` | Đạt |
| Moment AdamW (`exp_avg`, `exp_avg_sq`) | — | — | **`0,0`** | `≤ 1e-4` | Đạt |

Hệ thống sẵn sàng chuyển sang **bước 15.10–15.11** (huấn luyện chính thức E1 QLoRA 3 epoch, 2.142 bước cập nhật).
