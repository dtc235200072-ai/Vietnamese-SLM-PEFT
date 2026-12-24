# Kết quả thực nghiệm B1: Fine-tune toàn phần PhoBERT-base và đối chiếu với E1 QLoRA trên UIT-VSFC

**Bước 17 · Mô hình `vinai/phobert-base` (revision `ce23bbd954438fd5299906435183a8f9c93d009a`) · Tách từ `underthesea==9.6.0` · Research Hash `8344bb5df8d72fb643afc69ea5d18fd24b66f2692d32438a0b671adebd6ec411`**

Trên tập Test (N = 3.166, neo tại seed 42), hiệu Macro-F1 giữa E1 QLoRA và B1 PhoBERT-base là **`-0.4758` điểm** (CI 95% `[-2.3507; +1.3866]` chứa 0; McNemar `p = 0.51041`), tức **chưa đủ bằng chứng thống kê khẳng định một bên vượt trội về Macro-F1**.

## 1. Cổng đo độ dài subword, tỷ lệ `<unk>` và 5 ví dụ tách từ (Train `v1`)

| Tập | Số mẫu | Min | Trung vị | Trung bình | P95 | P99 | Max | Bị cắt (> 256) | Tỷ lệ `<unk>` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train `v1` | 11424 | 4 | 11 | 13.56 | 30 | 46 | 129 | 0 (0.0000%) | 32/154865 (0.0207%) |
| Validation `v1` | 1583 | 4 | 10 | 12.94 | 28 | 42 | 138 | 0 (0.0000%) | 7/20485 (0.0342%) |

- **5 ví dụ trước và sau tách từ trên Train (chọn cố định bằng seed 42):**

| Index (Nhãn) | Trước tách từ (`sentence_model`) | Sau tách từ (`underthesea`) | Subword |
| --- | --- | --- | ---: |
| 10476 (Tiêu cực) | giảng viên cần quan tâm đến sinh viên nhiều hơn nữa , lớp học đông giảng viên chưa quan tâm nhiệt tình . | `giảng_viên cần quan_tâm đến sinh_viên nhiều hơn_nữa , lớp_học đông giảng_viên chưa quan_tâm nhiệt_tình .` | 17 |
| 1824 (Tích cực) | giảng viên rất có tâm huyết . | `giảng_viên rất có tâm_huyết .` | 7 |
| 409 (Tích cực) | giảng viên rất hòa đồng vui vẻ , nhiệt tình trong giảng dạy . | `giảng_viên rất hòa đồng vui_vẻ , nhiệt_tình trong giảng_dạy .` | 13 |
| 4506 (Tiêu cực) | kiến thức truyền đạt còn ít , thời gian lên lớp thường trễ . | `kiến_thức truyền_đạt còn ít , thời_gian lên lớp thường trễ .` | 13 |
| 4012 (Tiêu cực) | nên tăng thời gian học . | `nên tăng thời_gian học .` | 7 |

## 2. Kết quả trên UIT-VSFC Validation (3 seed: 42, 43, 44)

| Cấu hình | Epoch chọn | Val Loss | Macro-F1 | Accuracy | Weighted-F1 | F1 Trung tính | Thời gian 5 epoch |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seed 42 | Epoch 5 | 0.253747 | 87.1624% | 95.2622% | 95.1055% | 68.7500% | 6.53 phút |
| Seed 43 | Epoch 4 | 0.250978 | 86.1548% | 95.2622% | 95.0281% | 65.5738% | 6.53 phút |
| Seed 44 | Epoch 5 | 0.245788 | 86.0778% | 95.3253% | 95.1263% | 65.0794% | 6.56 phút |
| **Trung bình ± ĐLC (3 seed)** | — | — | **86.4650% ± 0.6052%** | **95.2832% ± 0.0365%** | **95.0866% ± 0.0517%** | **66.4677% ± 1.9919%** | — |

## 3. Đánh giá cuối cùng trên UIT-VSFC Test (N = 3.166)

Tập Test có độ dài subword PhoBERT từ `4` đến `85` token, bị cắt: `0` mẫu (`0.0000%`), tỷ lệ `<unk>`: `0.0187%`.

### So sánh 3 phương pháp trên Test (neo tại Seed 42)

| Phương pháp | Macro-F1 | Accuracy | Weighted-F1 | F1 Tiêu cực | F1 Trung tính | F1 Tích cực | Không hợp lệ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Zero-shot (Qwen2.5-3B NF4) | 69.3203% | 81.9015% | 81.7366% | 81.7247% | 40.1180% | 86.1183% | 0 |
| **B1 PhoBERT-base (Seed 42 · chính)** | **84.5317%** | **94.3462%** | **94.0986%** | **95.8596%** | **61.8056%** | **95.9299%** | **0** |
| **E1 QLoRA (Qwen2.5-3B NF4 · Seed 42)** | **84.0559%** | **94.1251%** | **93.9193%** | **95.8875%** | **60.6061%** | **95.6740%** | **0** |

### Kiểm định ghép cặp trên Test (bootstrap 10.000 lần PCG64 seed 42 & McNemar 2 phía)

| Cặp so sánh (B − A) | Cùng đúng | Cùng sai | Cải thiện | Suy giảm | Tăng ròng | Δ Macro-F1 | CI 95% Bootstrap | McNemar p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| **E1 QLoRA − B1 PhoBERT (seed 42)** | 2942 | 141 | 38 | 45 | -7 | -0.4758 điểm | `[-2.3507; +1.3866]` | 0.51041 |
| B1 PhoBERT (seed 42) − Base Zero-shot | 2536 | 122 | 451 | 57 | +394 | +15.2114 điểm | `[+12.4328; +17.9545]` | 4.41172e-77 |

### Thông tin bổ sung: độ ổn định 3 seed của B1 trên Test (không dùng để lựa chọn)

| Seed | Macro-F1 Test | Accuracy Test | Weighted-F1 Test | F1 Trung tính Test | Tốc độ suy luận (mẫu/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seed 42 **(chính)** | 84.5317% | 94.3462% | 94.0986% | 61.8056% | 1482.59 |
| Seed 43 (bổ sung) | 81.7532% | 93.8092% | 93.3898% | 54.0741% | 1656.06 |
| Seed 44 (bổ sung) | 83.0397% | 94.1251% | 93.8098% | 57.4468% | 1618.73 |
| **Trung bình ± ĐLC (3 seed)** | **83.1082% ± 1.3905%** | **94.0935% ± 0.2699%** | **93.7661% ± 0.3564%** | **57.7755% ± 3.8762%** | — |

![So sánh Test giữa Base Zero-shot, B1 PhoBERT và E1 QLoRA](../figures/32_b1_phobert_vs_e1_test_comparison.png)

## 4. So sánh chi phí tài nguyên, tốc độ và kích thước lưu trữ (RTX 4050 Laptop 6 GiB)

| Tiêu chí | Base Zero-shot (3B NF4) | B1 PhoBERT-base (Seed 42) | E1 QLoRA (3B NF4) |
| --- | ---: | ---: | ---: |
| Tổng tham số | 3.085.938.688 | 135,000,579 | 3.100.905.472 |
| Tham số huấn luyện | 0 (0%) | 135,000,579 (100%) | 14.966.784 (0,4827%) |
| Thời gian huấn luyện (1 seed) | 0 phút | **6.53 phút** (5 epoch) | 165,28 phút (3 epoch) |
| Đỉnh VRAM huấn luyện (reserved) | — | **3106.00 MiB** | ~5.176 MiB |
| Tốc độ suy luận Test (mẫu/giây) | 13.56 | **1482.59** | 7.97 |
| Dung lượng lưu trữ sản phẩm | 0 MiB | **516.95 MiB** (full checkpoint) | **~57,1 MiB** (chỉ adapter LoRA) |

![Ma trận nhầm lẫn B1 và tốc độ suy luận](../figures/33_b1_phobert_confusion_and_efficiency.png)

## 5. Thảo luận đánh đổi và giới hạn thực nghiệm

- **Đánh đổi chất lượng – chi phí – tính tổng quát:**
  - **B1 PhoBERT-base** vượt trội về tốc độ huấn luyện (6.53 phút vs 165,28 phút — nhanh hơn ~25 lần), tốc độ suy luận Test (1482.6 vs 7.97 mẫu/giây — nhanh hơn ~186 lần) và mức tiêu thụ VRAM. Tuy nhiên mỗi tác vụ cần một bản trọng số đầy đủ (~517 MiB), phụ thuộc pipeline tách từ tiếng Việt và chỉ làm được phân loại đóng.
  - **E1 QLoRA trên Qwen2.5-3B-Instruct** nặng hơn đáng kể khi huấn luyện/suy luận, nhưng chỉ cần lưu **~57 MiB adapter** (`0,48%` tham số), không cần tách từ tiếng Việt, giữ nguyên năng lực đa tác vụ của SLM nền (dễ mở rộng sang suy luận NLI, tóm tắt, hỏi–đáp hay chuyển đổi nhiều adapter trên cùng một mô hình nền NF4 2 GiB như đã minh họa trong `demo/app.py`).
- **Giới hạn thiết kế:** B1 chạy 5 epoch và 3 seed theo cấu hình chuẩn của encoder, trong khi E1 chạy 3 epoch và 1 seed (`42`) theo cấu hình chuẩn và ngân sách GPU cho SLM 3B. Mỗi phương pháp giữ nguyên siêu tham số khóa trước, không dò tham số trên Validation.
