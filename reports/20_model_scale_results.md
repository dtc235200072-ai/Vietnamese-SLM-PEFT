# Kết quả khảo sát quy mô mô hình (Bước 20): Qwen2.5 với cùng kỹ thuật QLoRA trên UIT-VSFC

**Giao thức đã khóa trước khi chạy:** [20_model_scale_protocol.md](20_model_scale_protocol.md) · **Cùng dữ liệu v1, cùng tokenizer (khớp SHA-256 100%), cùng NF4 double quant BF16, cùng LoRA `r=8, α=16`, 7 module, `lr=1e-4`, `2×8`, 3 epoch, seed 42, chọn epoch trên Validation và đánh giá Test MỘT LẦN DUY NHẤT.**

---

## 1. Kết quả trên UIT-VSFC Validation (`N = 1.583`)

| Mô hình & Phương pháp | Macro-F1 | Accuracy | Weighted-F1 | F1 Trung tính | Không hợp lệ | Thông lượng (mẫu/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen2.5-0.5B — Base Zero-shot** | 24.8443% | 34.0493% | 30.6819% | 6.2914% | 233 | 12.98 |
| **Qwen2.5-0.5B — E1 QLoRA (Ep 3)** | **84.3507%** | 94.3778% | 94.2801% | 61.3139% | 0 | 14.31 |
| **Qwen2.5-1.5B — Base Zero-shot** | 61.8111% | 76.7530% | 80.3157% | 18.5759% | 1 | 19.24 |
| **Qwen2.5-1.5B — E1 QLoRA (Ep 3)** | **86.0727%** | 95.0095% | 94.8642% | 65.6489% | 0 | 11.33 |
| **Qwen2.5-3B — Base Zero-shot** | 70.7954% | 82.6279% | 82.4737% | 44.0000% | 0 | 12.84 |
| **Qwen2.5-3B — E1 QLoRA (Ep 3)** | **86.2613%** | 95.2622% | 95.1457% | 65.6716% | 0 | 8.16 |

### Diễn biến 3 ứng viên cuối epoch — Qwen2.5-0.5B (`Qwen/Qwen2.5-0.5B-Instruct`)

| Ứng viên | Step | Val Loss | Macro-F1 | Accuracy | F1 Trung tính | Invalid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Epoch 1 | 714 | 0.055586 | 77.3299% | 93.8724% | 40.8163% | 0.0000% |
| Epoch 2 | 1428 | 0.048296 | 84.2220% | 94.3778% | 60.8696% | 0.0000% |
| Epoch 3 *(được chọn)* | 2142 | 0.053142 | 84.3507% | 94.3778% | 61.3139% | 0.0000% |

### Diễn biến 3 ứng viên cuối epoch — Qwen2.5-1.5B (`Qwen/Qwen2.5-1.5B-Instruct`)

| Ứng viên | Step | Val Loss | Macro-F1 | Accuracy | F1 Trung tính | Invalid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Epoch 1 | 714 | 0.048042 | 84.4898% | 94.6304% | 61.4173% | 0.0000% |
| Epoch 2 | 1428 | 0.044066 | 85.3373% | 94.9463% | 63.4921% | 0.0000% |
| Epoch 3 *(được chọn)* | 2142 | 0.047440 | 86.0727% | 95.0095% | 65.6489% | 0.0000% |

---

## 2. Đánh giá cuối cùng trên UIT-VSFC Test (`N = 3.166`, một lần duy nhất mỗi mô hình)

| Mô hình & Phương pháp | Macro-F1 | Accuracy | Weighted-F1 | F1 Trung tính | Không hợp lệ | Thông lượng (mẫu/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen2.5-0.5B — Base Zero-shot** | 24.9239% | 34.2388% | 30.9030% | 6.0504% | 502 | 12.74 |
| **Qwen2.5-0.5B — E1 QLoRA (Best)** | **83.6587%** | 93.6513% | 93.4537% | 60.4027% | 0 | 14.94 |
| **Qwen2.5-1.5B — Base Zero-shot** | 61.5108% | 75.1421% | 78.3483% | 21.1765% | 1 | 19.54 |
| **Qwen2.5-1.5B — E1 QLoRA (Best)** | **83.5248%** | 93.8724% | 93.6560% | 59.4595% | 0 | 11.48 |
| **Qwen2.5-3B — Base Zero-shot** | 69.3203% | 81.9015% | 81.7366% | 40.1180% | 0 | 13.56 |
| **Qwen2.5-3B — E1 QLoRA (Best)** | **84.0559%** | 94.1251% | 93.9193% | 60.6061% | 0 | 7.97 |

![Macro-F1 theo quy mô mô hình trên Validation và Test](../figures/37_model_scale_macro_f1.png)

---

## 3. Phân tích ghép cặp trên Test (`N = 3.166`, bootstrap 10.000 lần seed 42, McNemar chính xác 2 phía)

| Cặp so sánh (`B − A`) | Δ Macro-F1 (điểm %) | CI 95% Bootstrap | Cải thiện / Suy giảm (Ròng) | McNemar `p` (2 phía) |
| --- | ---: | :---: | :---: | ---: |
| **E1-Qwen2.5-0.5B − Zero-shot-Qwen2.5-0.5B** | +58.7348 | `[+56.0918; +61.2548]` | 1932 / 51 (+1881) | 0 |
| **E1-Qwen2.5-0.5B − E1-Qwen2.5-3B** | -0.3971 | `[-2.2389; +1.4663]` | 40 / 55 (-15) | 0.150518 |
| **E1-Qwen2.5-1.5B − Zero-shot-Qwen2.5-1.5B** | +22.0140 | `[+19.2895; +24.6240]` | 645 / 52 (+593) | 4.10773e-131 |
| **E1-Qwen2.5-1.5B − E1-Qwen2.5-3B** | -0.5311 | `[-2.0864; +1.0392]` | 30 / 38 (-8) | 0.396125 |
| **E1-Qwen2.5-3B − Zero-shot-Qwen2.5-3B** | +14.7355 | `[+12.1440; +17.3495]` | 434 / 47 (+387) | 1.56373e-79 |

---

## 4. So sánh chi phí huấn luyện, VRAM, dung lượng adapter và tốc độ suy luận

| Mô hình | Block | Tham số nền | Tham số trainable (%) | Thời gian 3 epoch | VRAM đỉnh train alloc / res (MiB) | Adapter FP32 | Thông lượng Test (ZS → QLoRA) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen2.5-0.5B** | 24 | 494,032,768 | 4,399,104 (0.8826%) | 120.28 phút | 1942.2 / 4410.0 | 16.82 MiB | 12.74 → 14.94 |
| **Qwen2.5-1.5B** | 28 | 1,543,714,304 | 9,232,384 (0.5945%) | 144.63 phút | 3093.3 / 5556.0 | 35.27 MiB | 19.54 → 11.48 |
| **Qwen2.5-3B** | 36 | 3,085,938,688 | 14,966,784 (0.4827%) | 165.28 phút | 4403.7 / 5176.0 | 57.16 MiB | 13.56 → 7.97 |

![Chi phí huấn luyện, VRAM, adapter và thông lượng theo quy mô](../figures/38_model_scale_cost.png)

---

## 5. Nhận xét chính và giới hạn

- **Lợi ích của QLoRA tăng vọt khi quy mô mô hình nền giảm:** Ở chế độ Zero-shot, chất lượng phân loại tiếng Việt phụ thuộc rất mạnh vào quy mô mô hình (`24,92% → 61,51% → 69,32%` Macro-F1 trên Test); đặc biệt `Qwen2.5-0.5B-Instruct` sinh tới `502` đầu ra sai định dạng trên Test (`233` trên Validation) và dự đoán `0` mẫu `Tích cực`. Sau khi tinh chỉnh QLoRA (`r=8`, 7 module, `< 1%` tham số), cả ba quy mô đều đạt `0` đầu ra sai định dạng và hội tụ lên cùng vùng chất lượng cao trên Test (**`83,66%`**, **`83,52%`**, **`84,06%`**), mang lại bước nhảy tương ứng **`+58,73`**, **`+22,01`** và **`+14,74` điểm Macro-F1** (mọi CI 95% đều nằm hoàn toàn phía trên `0`).
- **So sánh ghép cặp với E1-3B trên Test:** Hiệu Macro-F1 của `E1-1.5B − E1-3B` là **`−0,5311` điểm** (CI 95% `[−2,0864; +1,0392]`, McNemar `p = 0,396`) và của `E1-0.5B − E1-3B` là **`−0,3971` điểm** (CI 95% `[−2,2389; +1,4663]`, McNemar `p = 0,151`). Trên 1 seed (`42`), chưa có bằng chứng thống kê cho thấy 3B vượt trội rõ rệt hơn 1.5B hay 0.5B về Macro-F1 sau khi đã tinh chỉnh QLoRA cho bài toán phân loại đóng UIT-VSFC (Accuracy vẫn tăng nhẹ đơn điệu theo quy mô: `93,65% → 93,87% → 94,13%`).
- **Đánh đổi chi phí và thông lượng:** Giảm quy mô từ 3B xuống 1.5B và 0.5B giúp giảm đơn điệu **VRAM đỉnh allocated** (`4.403,7 → 3.093,3 → 1.942,2 MiB`), **dung lượng adapter** (`57,16 → 35,27 → 16,82 MiB`), **thời gian huấn luyện 3 epoch** (`165,28 → 144,63 → 120,28 phút`), đồng thời tăng mạnh **thông lượng suy luận QLoRA trên Test** (`7,97 → 11,48 → 14,94 mẫu/giây`). Lưu ý hai hiện tượng kỹ thuật đáng chú ý: (1) ở `0.5B`, QLoRA suy luận nhanh hơn chính Base Zero-shot (`14,94` vs `12,74 mẫu/giây`) vì Base Zero-shot sinh `502` chuỗi lỗi kéo dài tới `16` token trong khi QLoRA luôn dừng đúng ở `4` token; (2) `peak_reserved` của bộ cấp phát bộ nhớ đệm PyTorch ở `1.5B` (`5.556 MiB`) cao hơn `3B` (`5.176 MiB`) do phân mảnh cache động trong phiên huấn luyện 3 epoch, trong khi bộ nhớ tensor thực dùng (`peak_allocated`) vẫn tăng chặt theo quy mô (`1.942 → 3.093 → 4.404 MiB`).
- **Giới hạn:** Thực nghiệm sử dụng **1 seed (`42`)** trên một họ mô hình (`Qwen2.5-Instruct`) và một bộ dữ liệu phân loại câu ngắn (`UIT-VSFC`); chênh lệch năng lực giữa `0.5B`, `1.5B` và `3B` có thể thể hiện rõ hơn ở các tác vụ sinh phức tạp hoặc lập luận dài.
