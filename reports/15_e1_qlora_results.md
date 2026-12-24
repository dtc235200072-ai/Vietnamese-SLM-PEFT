# Kết quả thực nghiệm E1 QLoRA và so sánh ghép cặp với E0 trên UIT-VSFC Validation

**Bước 15.13–15.14 · Research Hash `47e880d682b81b75986bc427db21110c99cfa0b023154be844ccdd19f201812d`**

Trên cùng 1.583 phản hồi UIT-VSFC Validation v1, ứng viên tốt nhất **E1 QLoRA (Epoch 3, step 2142)** đạt **Macro-F1 86.2613%**, **Accuracy 95.2622%**, **Weighted-F1 95.1457%**, **F1 Trung tính 65.6716%** và **0 đầu ra không hợp lệ**.

So với đối chứng trực tiếp **E0 Zero-shot** (Macro-F1 70.7954%), chênh lệch quan sát là **+15.4659 điểm** (khoảng tin cậy bootstrap ghép cặp 95%: `[+12.0926; +18.9660]` điểm phần trăm; McNemar hai phía `p = 6.20197e-46`). So với **E0 Five-shot** (Macro-F1 70.9506%), chênh lệch là **+15.3107 điểm** (CI 95%: `[+11.9972; +18.5666]` điểm; McNemar `p = 1.09318e-37`).

## 1. Diễn biến huấn luyện và 3 ứng viên cuối epoch (15.13)

- Tổng số bước cập nhật hoàn tất: **2142 / 2142** bước.
- Thời gian chạy tổng cộng các phiên huấn luyện: **165.28 phút** (riêng thời gian tính toán bước cập nhật: 157.29 phút).
- Loss bước đầu → bước cuối: **0.148266 → 0.031717** (chuẩn gradient trước clip trung bình: 0.4200, cực đại: 10.7688).

| Ứng viên | Global Step | Validation Loss | Macro-F1 | Accuracy | Weighted-F1 | F1 Trung tính | Tỷ lệ không hợp lệ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Epoch 1 | 714 | 0.044770 | 84.3052% | 94.8831% | 94.6555% | 60.3175% | 0.0000% |
| Epoch 2 | 1428 | 0.045069 | 85.8697% | 94.6936% | 94.5792% | 65.6716% | 0.0000% |
| Epoch 3 | 2142 | 0.046818 | 86.2613% | 95.2622% | 95.1457% | 65.6716% | 0.0000% |

- **Ứng viên được chọn (Best Adapter):** Epoch **3** (step **2142**), phân định theo tiêu chí `macro_f1_desc` bằng số liệu chưa làm tròn.
- **Ứng viên cuối (Final Adapter):** Epoch **3** (step **2142**).

![Quá trình huấn luyện E1](../figures/24_e1_training_loss_and_lr.png)
![Diễn biến 3 ứng viên cuối epoch](../figures/25_e1_epoch_candidates_progression.png)

## 2. So sánh tổng thể E1 QLoRA với hai mốc đối chứng E0 (15.14)

| Phương pháp | Macro-F1 | Accuracy | Weighted-F1 | F1 Trung tính | Không hợp lệ | Thông lượng sinh (mẫu/giây) | Đỉnh CUDA Reserved (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 Zero-shot (trực tiếp) | 70.7954% | 82.6279% | 82.4737% | 44.0000% | 0 | 12.8442 | 2160.00 |
| E0 Five-shot (bổ sung) | 70.9506% | 83.7650% | 85.8803% | 36.8056% | 0 | 5.7948 | 2476.00 |
| **E1 QLoRA (Best)** | **86.2613%** | **95.2622%** | **95.1457%** | **65.6716%** | **0** | **8.1614** | **2286.00** |

![So sánh tổng thể E0 và E1](../figures/26_e1_vs_e0_overall_metrics.png)
![Ma trận nhầm lẫn E1](../figures/27_e1_confusion_matrix.png)

## 3. Phân tích từng lớp cảm xúc và lớp Trung tính

| Lớp (Support) | F1 Zero-shot | F1 E1 QLoRA | Δ F1 (E1 − Zero-shot) | Precision E1 | Recall E1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tiêu cực (705) | 82.0717% | 96.3380% | +14.2663 điểm | 95.6643% | 97.0213% |
| Trung tính (73) | 44.0000% | 65.6716% | +21.6716 điểm | 72.1311% | 60.2740% |
| Tích cực (805) | 86.3146% | 96.7742% | +10.4596 điểm | 96.6543% | 96.8944% |

![So sánh F1 từng lớp](../figures/28_e1_vs_e0_class_f1.png)

## 4. Phân tích ghép cặp và kiểm định thống kê

| Cặp so sánh (B − A) | Cùng đúng | Cùng sai | Cải thiện (Sai→Đúng) | Suy giảm (Đúng→Sai) | Tăng ròng | Δ Macro-F1 | CI 95% Bootstrap (10.000 lần) | McNemar p (2 phía) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 QLoRA − Zero-shot | 1292 | 59 | 216 | 16 | +200 | +15.4659 điểm | `[+12.0926; +18.9660]` | 6.20197e-46 |
| E1 QLoRA − Five-shot | 1303 | 52 | 205 | 23 | +182 | +15.3107 điểm | `[+11.9972; +18.5666]` | 1.09318e-37 |

![Chuyển dịch lỗi và hiệu năng](../figures/29_e1_vs_e0_error_transition_and_efficiency.png)
