# Đánh giá cuối cùng trên tập UIT-VSFC Test (N = 3.166)

**Đánh giá một lần duy nhất sau khi khóa mô hình trên Validation · SHA-256 Test `74a223204066690a2d6b6c3dac85178e8acc43b0a7f2b11e25e52d5837911e78`**

## 1. Phạm vi và tính toàn vẹn dữ liệu Test

- Tập Test chính thức gồm **3.166 phản hồi** (phân bố lớp 0 / 1 / 2: `1409 / 167 / 1590`).
- Áp dụng đúng chuẩn hóa `normalize_for_model` và prompt Zero-shot đã khóa. Độ dài đầu vào từ 68 đến 179 token (số mẫu vượt 256: 0, không cắt xén).
- Không dùng kết quả Test để điều chỉnh siêu tham số, prompt hay lựa chọn adapter.

## 2. Kết quả tổng thể trên tập Test

| Phương pháp | Macro-F1 | Accuracy | Weighted-F1 | F1 Trung tính | Không hợp lệ | Thông lượng sinh (mẫu/giây) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Zero-shot (Qwen2.5-3B NF4) | 69.3203% | 81.9015% | 81.7366% | 40.1180% | 0 | 13.5557 |
| **E1 QLoRA (Best Adapter)** | **84.0559%** | **94.1251%** | **93.9193%** | **60.6061%** | **0** | **7.9696** |

- **Chênh lệch Macro-F1 (E1 − Zero-shot):** **+14.7355 điểm phần trăm** (CI 95% bootstrap ghép cặp 10.000 lần: `[+12.1440; +17.3495]`).
- **Kiểm định McNemar chính xác hai phía:** cải thiện 434 mẫu, suy giảm 47 mẫu, tăng ròng **+387 mẫu đúng**, `p = 1.56373e-79`.

## 3. Chi tiết theo từng lớp cảm xúc trên Test

| Lớp (Support) | F1 Zero-shot | F1 E1 QLoRA | Δ F1 | Precision E1 | Recall E1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tiêu cực (1409) | 81.7247% | 95.8875% | +14.1628 điểm | 94.9861% | 96.8062% |
| Trung tính (167) | 40.1180% | 60.6061% | +20.4881 điểm | 69.2308% | 53.8922% |
| Tích cực (1590) | 86.1183% | 95.6740% | +9.5557 điểm | 95.3750% | 95.9748% |

![So sánh chỉ số trên Test](../figures/30_test_zero_shot_vs_e1_metrics.png)
![Ma trận nhầm lẫn trên Test](../figures/31_test_confusion_matrices.png)
