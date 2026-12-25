# Kết quả nghiên cứu cắt bỏ (Ablation Study) cấu hình QLoRA A0–A4 trên UIT-VSFC Validation (Bước 19)

**Giao thức:** [19_peft_ablation_protocol.md](19_peft_ablation_protocol.md) (Phương án `(ii)` — giữ lịch cosine 3 epoch `W = 65, T = 2.142`, dừng sạch tại `step 714` cuối Epoch 1). **Không truy cập tập Test.**

**Xác minh tính toàn vẹn:** Cả 4 biến thể **A0, A1, A2, A3** đều đạt kiểm định `permutation_sha256` Epoch 1 bằng **`e64265a365911bbede2cc87989a9cf1550de359137a1300e1c7957bd57b3c1f4`** (khớp tuyệt đối 100% với E1), cùng đường cong LR từng bước (`lr_used(714) = 7,7845e-5`), cùng tập Validation `N = 1.583` và `0` đầu ra không hợp lệ.

---

## 1. Bảng tổng hợp chất lượng trên UIT-VSFC Validation (`N = 1.583`, 1 epoch = 714 bước)

| Biến thể | `r / α` | Target modules | Tham số trainable (%) | **Macro-F1** | F1 Trung tính | Accuracy | Invalid | Val Loss (714) | F1 Tiêu cực / Tích cực |
| --- | :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **E1 Epoch 1 (r=8, 7 mod)** | `8/16` | 7 (Attn + MLP) | 14,966,784 (0.4827%) | **84.3052%** | 60.3175% | 94.8831% | 0 | 0.044770 | 96.0508% / 96.5475% |
| **A0 (tái lập E1, r=8)** | `8/16` | 7 (Attn + MLP) | 14,966,784 (0.4827%) | **84.3052%** | 60.3175% | 94.8831% | 0 | 0.044770 | 96.0508% / 96.5475% |
| **A1 (r=4, 7 mod)** | `4/8` | 7 (Attn + MLP) | 7,483,392 (0.2419%) | **83.7908%** | 58.8235% | 94.8831% | 0 | 0.043752 | 96.0056% / 96.5432% |
| **A2 (r=16, 7 mod)** | `16/32` | 7 (Attn + MLP) | 29,933,568 (0.9607%) | **85.4485%** | 63.2479% | 95.3253% | 0 | 0.050965 | 96.4311% / 96.6667% |
| **A3 (r=8, 4 Attn)** | `8/16` | 4 (q, k, v, o) | 3,686,400 (0.1193%) | **83.1239%** | 56.8966% | 94.8200% | 0 | 0.044087 | 95.8596% / 96.6154% |

![Macro-F1 theo số tham số trainable và chi phí](../figures/35_ablation_macro_f1_vs_params.png)

---

## 2. Ước lượng sàn nhiễu chạy lại (A0 vs E1 Epoch 1) và so sánh ghép cặp

Do `deterministic = false` trên GPU, biến thể đối chứng **A0** (cùng cấu hình và cùng `research_hash` `47e880d682b8...` với E1) cung cấp ước lượng trực tiếp về sàn nhiễu giữa hai lần chạy độc lập:
- **Sàn nhiễu Macro-F1 (`ε_repro = |A0 − E1 Epoch 1|`):** **`0.0000` điểm phần trăm** (`84.3052%` so với `84.3052%`, Accuracy lệch `0.0000` điểm).
- **Quy tắc kết luận khóa trước:** Chỉ coi biến thể có khác biệt đáng tin cậy khi **đồng thời** `|Δ Macro-F1| > 0.0000` điểm **VÀ** khoảng tin cậy bootstrap 95% (`10.000` lần, `PCG64` seed 42) **không chứa 0**.

### 2.1. So sánh ghép cặp với E1 Epoch 1 (`candidate_step_000714`)

| Cặp so sánh | Δ Macro-F1 (điểm %) | CI 95% Bootstrap | Cải thiện / Suy giảm (Ròng) | McNemar `p` (2 phía) | Kết luận theo quy tắc |
| --- | ---: | :---: | :---: | ---: | --- |
| **A0 − E1 Epoch 1** | +0.0000 | `[+0.0000; +0.0000]` | 0 / 0 (+0) | 1 | Sàn nhiễu chạy lại (ε = 0.0000 điểm) |
| **A1 − E1 Epoch 1** | −0.5145 | `[-2.2721; +0.9898]` | 5 / 5 (+0) | 1 | Chưa vượt ngưỡng kết luận |
| **A2 − E1 Epoch 1** | +1.1433 | `[-0.7076; +3.0238]` | 13 / 6 (+7) | 0.16707 | Chưa vượt ngưỡng kết luận |
| **A3 − E1 Epoch 1** | −1.1814 | `[-3.4376; +0.8382]` | 9 / 10 (-1) | 1 | Chưa vượt ngưỡng kết luận |

### 2.2. So sánh ghép cặp với A0 (cùng tiến trình quy trình Phương án ii)

| Cặp so sánh | Δ Macro-F1 (điểm %) | CI 95% Bootstrap | Cải thiện / Suy giảm (Ròng) | McNemar `p` (2 phía) | Kết luận theo quy tắc |
| --- | ---: | :---: | :---: | ---: | --- |
| **A1 − A0** | −0.5145 | `[-2.2721; +0.9898]` | 5 / 5 (+0) | 1 | Chưa vượt ngưỡng kết luận |
| **A2 − A0** | +1.1433 | `[-0.7076; +3.0238]` | 13 / 6 (+7) | 0.16707 | Chưa vượt ngưỡng kết luận |
| **A3 − A0** | −1.1814 | `[-3.4376; +0.8382]` | 9 / 10 (-1) | 1 | Chưa vượt ngưỡng kết luận |

![So sánh F1 từng lớp và chênh lệch Macro-F1](../figures/36_ablation_class_f1.png)

---

## 3. Bảng chi phí huấn luyện, VRAM, dung lượng adapter và tốc độ suy luận

| Biến thể | Tham số trainable | Thời gian 1 epoch | VRAM đỉnh train alloc / res (MiB) | Dung lượng adapter | Thông lượng Val | VRAM eval res |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **E1 Epoch 1 (r=8, 7 mod)** | 14,966,784 | 54.98 phút (step: 52.60) | 4403.7 / 5176.0 | 57.16 MiB | 8.11 mẫu/s | 2286.0 MiB |
| **A0 (tái lập E1, r=8)** | 14,966,784 | 61.20 phút (step: 58.31) | 4404.5 / 4648.0 | 57.16 MiB | 7.67 mẫu/s | 2286.0 MiB |
| **A1 (r=4, 7 mod)** | 7,483,392 | 60.66 phút (step: 58.03) | 4290.3 / 5206.0 | 28.61 MiB | 7.77 mẫu/s | 2258.0 MiB |
| **A2 (r=16, 7 mod)** | 29,933,568 | 60.50 phút (step: 57.65) | 4632.9 / 5598.0 | 114.25 MiB | 7.68 mẫu/s | 2350.0 MiB |
| **A3 (r=8, 4 Attn)** | 3,686,400 | 47.84 phút (step: 45.47) | 4232.6 / 5144.0 | 14.10 MiB | 9.46 mẫu/s | 2178.0 MiB |

---

## 4. Diễn giải trung thực kết quả A1–A3

- **A1 (r=4, 7 mod):** Δ Macro-F1 = `−0.5145` điểm so với E1 Epoch 1 (CI 95% `[-2.2721; +0.9898]`, McNemar `p=1`) và `−0.5145` điểm so với A0 (CI 95% `[-2.2721; +0.9898]`, McNemar `p=1`) → chưa đủ điều kiện kết luận khác biệt có ý nghĩa thống kê đồng thời trên cả hai mốc (CI 95% chứa 0; không khẳng định vượt trội hay tối ưu).
- **A2 (r=16, 7 mod):** Δ Macro-F1 = `+1.1433` điểm so với E1 Epoch 1 (CI 95% `[-0.7076; +3.0238]`, McNemar `p=0.16707`) và `+1.1433` điểm so với A0 (CI 95% `[-0.7076; +3.0238]`, McNemar `p=0.16707`) → chưa đủ điều kiện kết luận khác biệt có ý nghĩa thống kê đồng thời trên cả hai mốc (CI 95% chứa 0; không khẳng định vượt trội hay tối ưu).
- **A3 (r=8, 4 Attn):** Δ Macro-F1 = `−1.1814` điểm so với E1 Epoch 1 (CI 95% `[-3.4376; +0.8382]`, McNemar `p=1`) và `−1.1814` điểm so với A0 (CI 95% `[-3.4376; +0.8382]`, McNemar `p=1`) → chưa đủ điều kiện kết luận khác biệt có ý nghĩa thống kê đồng thời trên cả hai mốc (CI 95% chứa 0; không khẳng định vượt trội hay tối ưu).

- **Ý nghĩa đánh đổi tham số – chất lượng:** Trên 1 epoch (714 bước) và 1 seed (42), điểm Macro-F1 có xu hướng tăng đơn điệu theo số tham số trainable (A3 `83,12%` → A1 `83,79%` → E1/A0 `84,31%` → A2 `85,45%`), nhưng **không có biến thể nào đạt khác biệt có ý nghĩa thống kê** (cả ba khoảng tin cậy bootstrap 95% đều chứa `0`, McNemar `p ≥ 0,167`). Vì vậy **không khẳng định cấu hình nào là 'tối ưu tuyệt đối' về điểm số**. Thay vào đó, dữ liệu cho thấy rõ đánh đổi kỹ thuật trên GPU 6 GiB: **A2 (`r=16`)** đạt điểm quan sát cao nhất ở Epoch 1 (`+1,14` điểm, nhưng Validation loss lại cao nhất `0,050965` — dấu hiệu sớm của quá khớp) với chi phí dung lượng adapter gấp đôi (`114,25 MiB`) và VRAM reserved lên tới `5.598 MiB` (NVML `5.709 / 6.141 MiB`, chỉ còn `212 MiB` dự phòng); **A3 (chỉ Attention)** giảm `75,4%` tham số, rút ngắn `~21%` thời gian huấn luyện (`47,84 phút`), tăng tốc suy luận lên `9,46 mẫu/s` và chỉ tốn `14,10 MiB` adapter nhưng F1 Trung tính giảm rõ nhất (`56,90%`); còn **E1 (`r=8`, 7 module)** nằm ở vùng cân bằng an toàn về cả VRAM, dung lượng (`57,16 MiB`) và chất lượng ổn định.
- **Độ tái lập tuyệt đối của A0:** A0 khớp **100% dự đoán trên cả 1.583 mẫu Validation** với E1 Epoch 1 (`0` mẫu đổi dự đoán, `ε_repro = 0,0000` điểm, `validation_loss` trùng tới 17 chữ số `0,04476978774441179`), xác nhận pipeline huấn luyện và đánh giá QLoRA tái lập chặt chẽ trên cùng phần cứng và seed 42.

---

## 5. Bằng chứng khả thi phần cứng A4 (LoRA BF16 không lượng tử hóa NF4)

> [!IMPORTANT]
> Phép thử A4 chỉ kiểm chứng khả năng nạp và thực hiện tối đa 1 bước forward + backward trên RTX 4050 Laptop 6 GiB trong tiến trình cô lập (timeout cứng 180 giây), **không huấn luyện và không đánh giá chất lượng**. Đây là bằng chứng khả thi phần cứng giải thích vì sao NF4 4-bit là bắt buộc.

| Thông số đo thực tế của A4 (BF16 không NF4) | Giá trị |
| --- | --- |
| Phân loại kết quả | **`SYSMEM_FALLBACK`** |
| Lý thuyết riêng trọng số nền BF16 (3,09 tỷ × 2 byte) | `5.885,95 MiB` (`5,75 GiB`) |
| Thời gian tiến trình cô lập / nạp nền / 1 micro-batch | `20.988s` / `5.369s` / `4.42s` |
| CUDA allocated / reserved đỉnh (MiB) | `6290.18` / `6438.0` |
| NVML VRAM used / total (MiB) | `5913.0` / `6141.0` |
| Giảm RAM hệ thống / Tăng RSS tiến trình | `1.235 GiB` / `1300.66 MiB` |
| Diễn giải | Chạy được tối đa 1 bước nhưng tràn sang RAM hệ thống (CUDA Sysmem Fallback): CUDA peak_reserved (6438.0 MiB) vượt 96% tổng VRAM vật lý (6141.0 MiB); NVML used (5913.0 MiB) chạm trần VRAM vật lý (6141.0 MiB). |


## 6. Giới hạn nghiên cứu cắt bỏ

1. Mỗi biến thể chỉ huấn luyện **1 epoch (`714` bước)** với **1 seed (`42`)** trên Validation (`73` mẫu Trung tính), nên độ bất định của lớp thiểu số còn lớn và chưa đo được độ hội tụ ở epoch 2–3.
2. Đường cong LR dừng ở `7,78e-5` (lát cắt Phương án `(ii)`) để khớp tuyệt đối E1 Epoch 1, chưa phản ánh trạng thái sau khi cosine giảm về `0`.
3. **Giới hạn diễn giải sàn nhiễu tái lập `ε_repro = 0`:** Việc **A0** trùng khớp tuyệt đối với **E1 Epoch 1** (`ε_repro = 0,0000` điểm, 0 mẫu đổi dự đoán trên cả 1.583 mẫu Validation) chỉ chứng minh quy trình huấn luyện và đánh giá tái lập được trên **cùng máy, cùng seed (`42`), cùng phần mềm**; giá trị `ε_repro = 0` **KHÔNG đo phương sai theo seed** (độ biến thiên giữa các lần khởi tạo ngẫu nhiên và thứ tự hoán vị khác nhau). Vì vậy, các chênh lệch quan sát được của **A1–A3** vẫn bắt buộc phải diễn giải theo **khoảng tin cậy bootstrap 95%** (cả ba đều chứa `0`, chưa có ý nghĩa thống kê) chứ không diễn giải theo ngưỡng `ε_repro = 0`.
4. Không biến thể ablation nào được đánh giá trên tập Test; giữ nguyên tính toàn vẹn 1 lần đánh giá duy nhất của tập Test cho E1 và B1.
