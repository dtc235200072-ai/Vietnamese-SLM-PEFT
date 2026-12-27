# Kết quả thực nghiệm E2 — Phân loại Chủ đề 4 lớp trên UIT-VSFC (Qwen2.5-3B QLoRA NF4)

**Cấu hình khóa:** [e2_uit_vsfc_topic_qwen3b_qlora_nf4.json](../configs/experiments/e2_uit_vsfc_topic_qwen3b_qlora_nf4.json) · **Research Hash:** `d7d842a3cfba0c30197ea1aa2f487a977c9112fa2fb3869f0acf8eadd3add441` · **Cùng nền `Qwen/Qwen2.5-3B-Instruct` NF4 (`aa8e7253`), cùng tập `UIT-VSFC v1` (`11.424` Train / `1.583` Val / `3.166` Test), `r=8, α=16`, 7 module (`14.966.784` tham số = `0,4827%`), 3 epoch (`2.142` bước), seed `42`, đánh giá Test duy nhất một lần.**

## 1. Phân bố dữ liệu 4 lớp chủ đề và phạm vi chuỗi

- **Ánh xạ nhãn:** `0 = Giảng viên`, `1 = Chương trình đào tạo`, `2 = Cơ sở vật chất`, `3 = Khác`.
- **Train v1 (`11.424` mẫu):** `8.164 / 2.201 / 497 / 562` (tỷ số mất cân bằng `IR = 16,43×`, lớp `Cơ sở vật chất` chiếm `4,35%`). Độ dài chuỗi tối đa `252` token (`0` mẫu vượt `256`).
- **Validation v1 (`1.583` mẫu):** `1.151 / 267 / 70 / 95`. Độ dài prompt tối đa `238` token (`0` mẫu vượt `256`).
- **Test chính thức (`3.166` mẫu · SHA-256 `74a223204066690a2d6b6c3dac85178e8acc43b0a7f2b11e25e52d5837911e78`):** `2290 / 572 / 145 / 159`, độ dài tối đa `185` token (`0` mẫu vượt `256`).

## 2. Huấn luyện 3 epoch và lựa chọn ứng viên trên Validation (`N = 1.583`)

- **Thời gian huấn luyện 3 epoch:** **`188.63` phút** (`0` OOM, `0` NaN, VRAM đỉnh allocated/reserved `4427.6 / 5372.0` MiB).
- **Dung lượng adapter FP32 (`adapter_model.safetensors`):** **`57.16` MiB** (`59,933,632` byte).

| Ứng viên | Step | Val Loss | Macro-F1 | Accuracy | Min-Class F1 | Không hợp lệ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Epoch 1 | 714 | 0.068785 | 79.5711% | 88.5028% | 62.7907% | 0 |
| Epoch 2 | 1428 | 0.069602 | 79.9774% | 89.1346% | 57.8313% | 0 |
| Epoch 3 *(được chọn)* | 2142 | 0.075240 | 80.0839% | 89.1977% | 56.8306% | 0 |

- **So sánh trên Validation (`N = 1.583`):** Base Zero-shot Chủ đề đạt **`64.5224%`** Macro-F1 (`80.4801%` Acc, `9` không hợp lệ) → **E2 Chủ đề QLoRA (Epoch 3)** đạt **`80.0839%`** Macro-F1 (`89.1977%` Acc, `0` không hợp lệ), tăng **`+15.5615` điểm Macro-F1** (CI 95% `[+12.1238; +19.2327]`, McNemar `p = 2.46821e-21`).

## 3. Đánh giá cuối cùng trên UIT-VSFC Test (`N = 3.166`, đánh giá một lần duy nhất)

| Phương pháp | Macro-F1 | Accuracy | Weighted-F1 | Min-Class F1 | Không hợp lệ | Thông lượng (mẫu/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Zero-shot Chủ đề (Qwen2.5-3B NF4) | 64.1995% | 80.0695% | 78.0182% | 42.7046% | 23 | 11.09 |
| **E2 Chủ đề QLoRA (Best Adapter)** | **79.8846%** | **89.1977%** | **89.0583%** | **55.8824%** | **0** | **5.73** |

- **Chênh lệch Macro-F1 (E2 − Base Zero-shot):** **`+15.6851` điểm phần trăm** (CI 95% bootstrap ghép cặp 10.000 lần: `[+13.1525; +18.3101]`).
- **Kiểm định McNemar chính xác hai phía:** cải thiện `376` mẫu, suy giảm `87` mẫu, tăng ròng **`+289` mẫu đúng**, `p = 7.39006e-44`.

### Chi tiết từng lớp chủ đề trên Test (`N = 3.166`)

| Lớp chủ đề (Support) | F1 Base Zero-shot | F1 E2 QLoRA | Δ F1 | Precision E2 | Recall E2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Giảng viên (2290) | 88.8346% | 94.3404% | +5.5059 điểm | 92.9996% | 95.7205% |
| Chương trình đào tạo (572) | 43.6108% | 76.0724% | +32.4617 điểm | 83.6478% | 69.7552% |
| Cơ sở vật chất (145) | 81.6479% | 93.2432% | +11.5953 điểm | 91.3907% | 95.1724% |
| Khác (159) | 42.7046% | 55.8824% | +13.1777 điểm | 52.4862% | 59.7484% |

![Kết quả và ma trận nhầm lẫn E2 Chủ đề trên UIT-VSFC Test](../figures/41_e2_topic_metrics_and_cm.png)

## 4. Lợi thế lưu trữ và triển khai đa tác vụ của PEFT

Khi triển khai đồng thời cả hai tác vụ **Cảm xúc (3 lớp)** và **Chủ đề (4 lớp)** trên cùng hệ thống GPU 6 GiB:
- **Mô hình encoder tinh chỉnh toàn phần (như PhoBERT-base):** mỗi tác vụ đòi hỏi một bộ trọng số độc lập (`516,95 MiB × 2 = 1.033,90 MiB ≈ 1,01 GiB` lưu trữ) và phải nạp hai bản mô hình riêng biệt.
- **SLM + PEFT QLoRA (`Qwen2.5-3B-Instruct` NF4):** chỉ nạp **một nền NF4 duy nhất** (`≈ 1,95 GiB` VRAM) và chuyển nóng giữa hai adapter nhẹ (`57,16 MiB` Cảm xúc + `57.16 MiB` Chủ đề = **`114.32` MiB** tổng dung lượng thích nghi), cho phép ứng dụng Demo `demo/app.py` phân tích đồng thời cả Cảm xúc và Chủ đề trong giới hạn VRAM 6 GiB.
