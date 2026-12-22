# E0 Few-shot trên UIT-VSFC Validation và đối chiếu ghép cặp với Zero-shot

**Bước 14.4.7 · 22/12/2026 · Qwen2.5-3B-Instruct NF4**

Thêm năm ví dụ vào ngữ cảnh làm thay đổi dự đoán của **226/1.583 phản hồi**. Few-shot sửa đúng 86 mẫu, làm sai 68 mẫu và đổi nhãn ở 72 mẫu vẫn sai. **Macro-F1 đạt 70,9506%, cao hơn 0,1551 điểm phần trăm**. Khoảng bootstrap 95% cho chênh lệch này trải từ −2,8909 đến +3,3827 điểm. Với hai cấu hình cố định, dữ liệu chưa cho thấy ưu thế rõ ràng về chỉ số chính. Thời gian toàn vòng suy luận tăng từ 128,10 lên 274,45 giây.

## 1. Mục tiêu và phạm vi thực nghiệm

Phân tích đánh giá ảnh hưởng quan sát được của năm ví dụ có nhãn đối với phân loại cảm xúc, đặc biệt là lớp Trung tính. Đơn vị đối chiếu là cùng một phản hồi ở hai lần đánh giá chính thức. Nghiên cứu đồng thời xem xét chi phí xử lý ngữ cảnh dài hơn trên cùng GPU.

Phạm vi gồm toàn bộ 1.583 mẫu Validation UIT-VSFC v1, revision dữ liệu `2d76906157232f87e9883fa37ebfc91ffdee1f83`. Đầu vào bắt nguồn từ `sentence`, dạng dùng cho mô hình là `sentence_model`, nhãn đích là `sentiment`. Phân tích chỉ đọc kết quả đã lưu và cấu hình liên quan. Không sử dụng dự đoán smoke-test, đọc bản ghi Test, gọi tokenizer, nạp mô hình hay sinh lại dự đoán.

## 2. Cấu hình và giao thức

Áp dụng [giao thức Zero-shot](14_e0_experimental_protocol.md) và [giao thức Few-shot](14_e0_few_shot_protocol.md). Cả hai dùng mô hình và tokenizer `Qwen/Qwen2.5-3B-Instruct` tại revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`. Mô hình nền dùng NF4 4-bit, lượng tử hóa kép và BF16 trên `cuda:0`, không gắn adapter hoặc offload. Giữ seed và data seed 42, thứ tự nguồn, lô 4, đệm trái động, không cắt chuỗi. Sinh greedy một chuỗi với một beam, dùng KV cache, repetition penalty 1,05 và tối đa 16 token mới.

[Zero-shot](../configs/experiments/e0_uit_vsfc_qwen3b_zero_shot_nf4.json) dùng một chỉ dẫn hệ thống và một truy vấn. [Few-shot](../configs/experiments/e0_uit_vsfc_qwen3b_few_shot_5_nf4.json) xen năm cặp user/assistant trước truy vấn, tổng cộng 12 thông điệp. [Danh mục cố định](../configs/few_shot/uit_vsfc_v1_5shot_seed42.json) dùng seed 42, lần lượt lấy các index Train 11194, 4614, 373, 1916, 4122 với nhãn 0, 2, 1, 0, 2. Trần đầu vào tăng từ 256 lên 576 để bao phủ cực đại tương ứng 232 và 553 token. Hai trần đều không làm mất nội dung. Ngoài định danh, phương pháp, số ví dụ và trần đầu vào, cấu hình Few-shot ghi tường minh quy tắc đệm, cắt, hội thoại, danh mục, seed ví dụ và cách tính điểm. Hai cấu hình dùng cùng chỉ dẫn, khuôn chat, ánh xạ nhãn, tham số sinh và parser.

Cả hai run ghi Windows 64-bit, Python 3.12.10, PyTorch 2.10.0+cu128, CUDA 12.8, Transformers 5.27.1, NumPy 2.5.5 và scikit-learn 1.10.0. Sự kiện `validated` ghi bitsandbytes 0.51.0. Trường `environment.gpu_name=null` trong cả hai tệp metadata. Trường `gpu` của hai tệp resources.json xác nhận NVIDIA GeForce RTX 4050 Laptop GPU.

## 3. Kiểm định tính toàn vẹn dữ liệu

| Phương pháp | Ngày đánh giá | Run ID | Git HEAD khi chạy |
| --- | --- | --- | --- |
| Zero-shot | 20/12/2026 | `58c711ad890d4058846fb3fe97392a0a` | `14b64a5f4b409e7a113411c912a47eb37a3f6246` |
| Few-shot | 22/12/2026 | `9f1784f2462845a6867165897dad0422` | `c32195ff56ab60eb873db044c5d1c04686e2d92f` |

Phân tích bắt đầu trên `master` sạch tại `c32195ff` (23 commit). Mỗi run có `group=E0`, `status=completed`, `official=true`, Git sạch và chuỗi sự kiện running → validated → completed. Các tệp nguồn nằm trong `results/<experiment_id>/<run_id>/` và `logs/<experiment_id>/<run_id>/events.jsonl`. Hai thư mục cục bộ này nằm ngoài Git.

| Đối tượng | SHA-256 |
| --- | --- |
| Cấu hình nghiên cứu Zero-shot | `a84d8f08b43187703b674e5fbf8d9baa5c72df143fb92f1e5d06629264081d7e` |
| Cấu hình nghiên cứu Few-shot | `90487333b4f5dd65e7556ed618020f0cb48db9944f3862d128f84dd43cf6db10` |
| Manifest Few-shot | `96d51705bfb4cf094b5cce147926ce5e64bfffe88d3328715315588e36e624f6` |
| Dấu vân tay token đã ghi | `f06d220868bc1adb4a48620ca97f05af8bac3bf577993c2f53dda9b166b58830` |
| predictions.jsonl Zero-shot | `9484f9751871138ef6ff187c21b71e4098503f6141b4a662ef59672b4f3a8d0e` |
| predictions.jsonl Few-shot | `4aec1ccf814ea2483863f8efe646cb71a727d94a283482ec543b6755d9809a5e` |

[Script phân tích](../scripts/analyze_uit_vsfc_few_shot.py) lưu mốc SHA-256 của cả 17 tệp trước phân tích. Script kiểm tra byte của từng tệp, tính lại hai mã băm nghiên cứu theo quy tắc loại định danh và đường dẫn, đối chiếu manifest và dấu vân tay token đã lưu ở bước kiểm định CPU. Mỗi tệp dự đoán có đủ index 0–1582 duy nhất. Hai bảng được ghép theo `original_index`, nhãn thật khớp 1.583/1.583 cặp. Mỗi đầu vào Few-shot dài hơn đúng 321 token.

Sau khi chuẩn hóa NFC, loại khoảng trắng hai đầu và dùng `casefold`, toàn bộ completion phải khớp tên lớp. Nếu sai định dạng, ID −1 vẫn thuộc mẫu số và cột cuối của ma trận. Script tính lại chỉ số từ từng dự đoán, đối chiếu metrics.json, confusion_matrix.csv và class_metrics.csv. Số đếm khớp tuyệt đối, chỉ số thực khớp với sai số tuyệt đối tối đa 10⁻¹². Số liệu dưới đây được làm tròn sau khi tính chênh lệch từ giá trị đầy đủ.

## 4. Kết quả đánh giá tổng thể

Few-shot phân loại đúng **1.326** và sai **257** mẫu. Zero-shot đúng 1.308 và sai 275. Mỗi run có 1.583/1.583 đầu ra hợp lệ, tỷ lệ không hợp lệ 0%, tất cả dừng bằng EOS và sinh 4 token kể cả EOS. Tuân thủ định dạng chỉ xác nhận parser nhận diện được tên lớp.

Quy ước Δ là Few-shot trừ Zero-shot. Với chỉ số chất lượng, Δ có đơn vị điểm phần trăm.

| Chỉ số | Zero-shot | Few-shot | Δ (điểm %) |
| --- | ---: | ---: | ---: |
| Macro-F1 | 70,7954% | 70,9506% | +0,1551 |
| Accuracy | 82,6279% | 83,7650% | +1,1371 |
| Weighted-F1 | 82,4737% | 85,8803% | +3,4066 |
| Macro Precision | 71,9971% | 70,6138% | −1,3833 |
| Macro Recall | 70,8884% | 80,0319% | +9,1436 |

Accuracy tính trên toàn bộ mẫu. Macro-F1 là trung bình F1 của ba nhãn cố định, mỗi nhãn có trọng số 1/3. Weighted-F1 dùng tỷ trọng nhãn thật. Vì hai lớp Tiêu cực và Tích cực chiếm 1.510/1.583 phản hồi, mức tăng F1 của chúng tác động mạnh hơn lên Weighted-F1.

## 5. Kết quả từng lớp

Với mỗi lớp, TP là số dự đoán đúng lớp đó, FP là số mẫu thuộc lớp khác bị gán vào lớp, FN là số mẫu thật bị bỏ sót. Precision = TP/(TP + FP), Recall = TP/(TP + FN) và F1 = 2TP/(2TP + FP + FN).

| Nhãn thật | Support | Precision | Recall | F1 | TP | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tiêu cực | 705 | 96,3702% | 75,3191% | 84,5541% | 531 | 20 | 174 |
| Trung tính | 73 | 24,6512% | 72,6027% | 36,8056% | 53 | 162 | 20 |
| Tích cực | 805 | 90,8201% | 92,1739% | 91,4920% | 742 | 75 | 63 |

Few-shot có Precision cao nhất ở Tiêu cực, nhưng bỏ sót 174 mẫu thuộc lớp này. Tích cực có Recall và F1 cao nhất. Trung tính có 162 FP, nhiều hơn tổng FP của hai lớp còn lại.

![Hình 19. Precision, Recall và F1 từng lớp của Few-shot](../figures/19_e0_few_shot_class_metrics.png)

### Phân bố nhãn

| Nhãn | Thật | Zero-shot | Few-shot |
| --- | ---: | ---: | ---: |
| Tiêu cực | 705 (44,5357%) | 550 (34,7442%) | 551 (34,8073%) |
| Trung tính | 73 (4,6115%) | 77 (4,8642%) | 215 (13,5818%) |
| Tích cực | 805 (50,8528%) | 956 (60,3917%) | 817 (51,6109%) |
| Không hợp lệ | 0 (0,0000%) | 0 (0,0000%) | 0 (0,0000%) |

Số dự đoán Tiêu cực chỉ tăng một mẫu, dù có nhiều thay đổi theo từng phản hồi. Số dự đoán Trung tính tăng 138 và số dự đoán Tích cực giảm 139. Mục 9 trình bày luồng chuyển nhãn cụ thể.

## 6. Phân tích ma trận nhầm lẫn

Mỗi ô ghi số mẫu và tỷ lệ trên tổng hàng của Few-shot. Đường chéo cộng thành 1.326 mẫu đúng.

| Thật ↓ / Dự đoán → | Tiêu cực | Trung tính | Tích cực | Không hợp lệ |
| --- | ---: | ---: | ---: | ---: |
| Tiêu cực | 531 (75,3191%) | 115 (16,3121%) | 59 (8,3688%) | 0 (0,0000%) |
| Trung tính | 4 (5,4795%) | 53 (72,6027%) | 16 (21,9178%) | 0 (0,0000%) |
| Tích cực | 16 (1,9876%) | 47 (5,8385%) | 742 (92,1739%) | 0 (0,0000%) |

![Hình 18. Ma trận đếm và tỷ lệ chuẩn hóa theo hàng của Few-shot](../figures/18_e0_few_shot_confusion_matrix.png)

### Sáu hướng nhầm lẫn

| Thật → Dự đoán | Zero-shot | Few-shot | Δ số lỗi | Tỷ trọng trong 257 lỗi Few-shot |
| --- | ---: | ---: | ---: | ---: |
| Tiêu cực → Trung tính | 19 | 115 | +96 | 44,7471% |
| Tiêu cực → Tích cực | 171 | 59 | −112 | 22,9572% |
| Trung tính → Tiêu cực | 15 | 4 | −11 | 1,5564% |
| Trung tính → Tích cực | 25 | 16 | −9 | 6,2257% |
| Tích cực → Tiêu cực | 20 | 16 | −4 | 6,2257% |
| Tích cực → Trung tính | 25 | 47 | +22 | 18,2879% |

Tiêu cực → Trung tính chiếm gần 45% số lỗi Few-shot. Hướng Tiêu cực → Tích cực giảm 112 lỗi, nhưng Tiêu cực → Trung tính tăng 96 lỗi. Vì thế số mẫu Tiêu cực đúng chỉ tăng ròng 16. Các chênh lệch theo ô là thay đổi tổng số, không xác định trực tiếp đường đi của từng mẫu.

## 7. Vì sao Recall Trung tính tăng trong khi F1 giảm?

**Quan sát.** Trên 73 mẫu Trung tính thật, Few-shot giữ cả 33 mẫu Zero-shot đã phân loại đúng và nhận diện thêm 20. FN giảm từ 40 xuống 20. Đồng thời, số FP tăng từ 44 lên 162, gồm 115 mẫu Tiêu cực và 47 mẫu Tích cực ở Few-shot.

**Hệ quả từ số đếm.** Recall tăng từ 33/73 lên 53/73. Precision giảm từ 33/77 xuống 53/215 vì mẫu số tăng nhanh hơn số dự đoán đúng. Với F1 = 2TP/(số mẫu thật + số dự đoán), tỷ số chuyển từ 66/150 = 44,0000% xuống 106/288 = 36,8056%. Như vậy, nhận diện thêm 20 phản hồi Trung tính đi cùng mức tăng ròng 118 dự đoán Trung tính sai.

**Giả thuyết.** Trung tính chiếm 1/5 vị trí minh họa, cao hơn tỷ lệ 73/1.583 trong Validation. Sự hiện diện, nội dung hoặc vị trí của ví dụ này có thể liên quan đến việc mô hình chọn nhãn Trung tính thường xuyên hơn. Một danh mục cố định không cho phép tách riêng các yếu tố đó hoặc chứng minh quan hệ nhân quả.

## 8. So sánh với Zero-shot

Tham chiếu [báo cáo Zero-shot](14_e0_zero_shot_validation.md). Hình 20 dùng cùng thang đo từ 0 cho cả hai phương pháp.

![Hình 20. Chỉ số tổng thể của hai phương pháp](../figures/20_e0_zero_vs_few_shot_metrics.png)

| Lớp | Chỉ số | Zero-shot | Few-shot | Δ (điểm %) |
| --- | ---: | ---: | ---: | ---: |
| Tiêu cực | Precision | 93,6364% | 96,3702% | +2,7339 |
| Tiêu cực | Recall | 73,0496% | 75,3191% | +2,2695 |
| Tiêu cực | F1 | 82,0717% | 84,5541% | +2,4824 |
| Trung tính | Precision | 42,8571% | 24,6512% | −18,2060 |
| Trung tính | Recall | 45,2055% | 72,6027% | +27,3973 |
| Trung tính | F1 | 44,0000% | 36,8056% | −7,1944 |
| Tích cực | Precision | 79,4979% | 90,8201% | +11,3222 |
| Tích cực | Recall | 94,4099% | 92,1739% | −2,2360 |
| Tích cực | F1 | 86,3146% | 91,4920% | +5,1774 |

![Hình 21. F1 từng lớp của hai phương pháp](../figures/21_e0_zero_vs_few_shot_class_f1.png)

F1 Tiêu cực và Tích cực tăng lần lượt 2,4824 và 5,1774 điểm. F1 Trung tính giảm 7,1944 điểm, gần triệt tiêu mức tăng của hai lớp còn lại khi lấy trung bình đều. Riêng Tích cực, FP giảm từ 196 xuống 75 trong khi FN tăng từ 45 lên 63. Điều này giải thích vì sao F1 của lớp tăng dù có ít hơn 18 mẫu Tích cực được nhận diện đúng.

## 9. Phân tích dự đoán ghép cặp

Các mũi tên chỉ chiều Zero-shot → Few-shot. Bốn cột kết quả đúng sai đầu tiên phân hoạch toàn bộ mẫu của từng hàng. Cột cùng sai và đổi nhãn là tập con của cả nhóm cùng sai lẫn nhóm đổi nhãn.

| Nhãn thật | Cùng đúng | Cùng sai | Sai → Đúng | Đúng → Sai | Cùng nhãn | Đổi nhãn | Cùng sai, đổi nhãn | Δ đúng |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tất cả | 1.240 | 189 | 86 | 68 | 1.357 | 226 | 72 | +18 |
| Tiêu cực | 474 | 133 | 57 | 41 | 542 | 163 | 65 | +16 |
| Trung tính | 33 | 20 | 20 | 0 | 52 | 21 | 1 | +20 |
| Tích cực | 733 | 36 | 9 | 27 | 763 | 42 | 6 | −18 |

**86 − 68 = 18** là số mẫu đúng tăng ròng. Có 154 cặp đổi trạng thái đúng sai và 72 cặp cùng sai nhưng chuyển sang nhãn sai khác. Do đó 226 mẫu đổi dự đoán. Trong 189 cặp cùng sai, 117 cặp giữ nguyên nhãn sai.

![Hình 22. Bốn nhóm kết quả trên các mẫu ghép cặp](../figures/22_e0_zero_vs_few_shot_error_transition.png)

### Ma trận chuyển nhãn dự đoán

Hàng là dự đoán Zero-shot, cột là dự đoán Few-shot. Hai trục đều là nhãn dự đoán. Không có nhãn −1 ở cả hai phía.

| Zero-shot ↓ / Few-shot → | Tiêu cực | Trung tính | Tích cực | Tổng |
| --- | ---: | ---: | ---: | ---: |
| Tiêu cực | 489 | 54 | 7 | 550 |
| Trung tính | 7 | 64 | 6 | 77 |
| Tích cực | 55 | 97 | 804 | 956 |
| Tổng | 551 | 215 | 817 | 1.583 |

Đường chéo gồm 1.357 dự đoán giữ nguyên. Có 54 + 97 = 151 phản hồi chuyển vào Trung tính và 7 + 6 = 13 phản hồi rời Trung tính. Chênh lệch 138 khớp với thay đổi số dự đoán của lớp ở mục 5.

## 10. Độ bất định thống kê

Đây là phân tích thăm dò bổ sung trên Validation. Chỉ số chính và giao thức tính điểm chính thức được giữ nguyên.

### Bootstrap ghép cặp

Dùng NumPy 2.5.5, Generator PCG64 với seed 42. Mỗi lần trong 10.000 lần lấy 1.583 index có hoàn lại từ toàn bộ Validation, không phân tầng. Dùng cùng dãy index cho hai phương pháp, giữ cả số lần xuất hiện lặp lại, tính lại các chỉ số rồi lấy hiệu Few-shot trừ Zero-shot. Tập nhãn luôn là [0, 1, 2]. Khi mẫu số bằng 0, chỉ số tương ứng nhận 0. Lớp thiếu vẫn tham gia Macro-F1, trọng số trong Weighted-F1 bằng tỷ trọng thật của lớp trong lần lấy mẫu. Không lần nào thiếu lớp.

Khoảng percentile 95% dùng hai phân vị 2,5 và 97,5 với nội suy tuyến tính. Tất cả giá trị trong bảng có đơn vị điểm phần trăm.

| Chỉ số | Δ quan sát | Cận 2,5% | Cận 97,5% |
| --- | ---: | ---: | ---: |
| Macro-F1 | +0,1551 | −2,8909 | +3,3827 |
| Accuracy | +1,1371 | −0,3790 | +2,6532 |
| Weighted-F1 | +3,4066 | +2,0019 | +4,8413 |
| F1 Tiêu cực | +2,4824 | +0,5574 | +4,4286 |
| F1 Trung tính | −7,1944 | −15,3065 | +1,5635 |
| F1 Tích cực | +5,1774 | +3,8010 | +6,6181 |

Khoảng cho Macro-F1 bao gồm cả mức giảm và mức tăng. Khoảng cho Accuracy và F1 Trung tính cũng chứa 0. Các khoảng cho Weighted-F1, F1 Tiêu cực và F1 Tích cực nằm phía trên 0 trong phân tích này. Đây là các khoảng riêng lẻ, chưa hiệu chỉnh cho nhiều chỉ số. Không suy ra hai phương pháp tương đương từ việc một khoảng chứa 0.

### McNemar chính xác hai phía

Giả thuyết không là hai hướng bất đồng đúng sai có xác suất bằng nhau. Với 154 cặp bất đồng, hai số đếm là 86 và 68. Dưới giả thuyết không, lấy X có phân phối nhị thức với n = 154 và p = 0,5. Hai lần xác suất X ≤ 68 cho **p = 0,170517**. Ở mức tham chiếu α = 0,05, chưa đủ bằng chứng bác bỏ giả thuyết không về tỷ lệ phân loại đúng. Phép kiểm này chỉ xét tính đúng sai, không kiểm định Macro-F1.

## 11. Chi phí tài nguyên và hiệu năng

Các phép đo lấy từ resources.json và predictions.jsonl. Δ tương đối bằng 100 × (Few-shot − Zero-shot)/Zero-shot. Cả hai có 395 lô bốn mẫu và một lô cuối ba mẫu.

### Khối lượng và thời gian

| Phép đo | Zero-shot | Few-shot | Δ cùng đơn vị | Δ tương đối |
| --- | ---: | ---: | ---: | ---: |
| Token vào thực | 127.560 | 635.703 | +508.143 | +398,3561% |
| PAD | 16.718 | 16.718 | 0 | 0,0000% |
| Vị trí sau đệm | 144.278 | 652.421 | +508.143 | +352,1971% |
| Token sinh | 6.332 | 6.332 | 0 | 0,0000% |
| Nạp mô hình (s) | 10,8520 | 8,4245 | −2,4274 | −22,3687% |
| Generation (s) | 123,2463 | 273,1781 | +149,9318 | +121,6522% |
| Toàn vòng (s) | 128,1021 | 274,4543 | +146,3522 | +114,2465% |

Mỗi mẫu tăng đúng 321 token thực, tổng lượng token vào bằng 4,9836 lần Zero-shot. Cộng cùng một hằng số vào mọi chiều dài trong lô giữ nguyên khoảng cách đến mẫu dài nhất, vì vậy số PAD không đổi. Kết quả phù hợp với [khảo sát token](14_e0_few_shot_token_analysis.md). Không cộng thời gian generation lần thứ hai vào toàn vòng.

### Thông lượng

| Phép đo | Zero-shot | Few-shot | Δ cùng đơn vị | Δ tương đối |
| --- | ---: | ---: | ---: | ---: |
| Generation · mẫu/s | 12,8442 | 5,7948 | −7,0494 | −54,8843% |
| Generation · token vào/s | 1.035,0008 | 2.327,0646 | +1.292,0638 | +124,8370% |
| Generation · token sinh/s | 51,3768 | 23,1790 | −28,1978 | −54,8843% |
| Toàn vòng · mẫu/s | 12,3573 | 5,7678 | −6,5895 | −53,3248% |
| Toàn vòng · token vào/s | 995,7685 | 2.316,2440 | +1.320,4755 | +132,6087% |
| Toàn vòng · token sinh/s | 49,4293 | 23,0712 | −26,3581 | −53,3248% |

Generation cộng thời gian gọi sinh đã đồng bộ CUDA, tính một lần mỗi lô, gồm cả lô đầu. Toàn vòng còn gồm chuẩn bị lô, chuyển dữ liệu, giải mã và xử lý kết quả trong hàm dự đoán. Cả hai phạm vi đều loại thời gian nạp mô hình. Run Zero-shot chỉ lưu trường rates. Để đồng nhất, cả hai bảng tốc độ đều dùng số đếm chia thời gian tương ứng và đối chiếu với các trường đã lưu khi có.

Thông lượng token vào tăng vì mỗi phản hồi chứa nhiều token hơn, trong khi số phản hồi xử lý mỗi giây giảm. Đây là số token đầu vào chia thời gian của cả phạm vi đo, không phải phép đo riêng tốc độ xử lý tiền tố. Mỗi mẫu sinh đúng bốn token nên tỷ lệ thay đổi token sinh/giây bằng tỷ lệ thay đổi mẫu/giây trong cùng phạm vi.

### Bộ nhớ

| Phép đo | Zero-shot | Few-shot | Δ cùng đơn vị | Δ tương đối |
| --- | ---: | ---: | ---: | ---: |
| Nạp · đỉnh allocated (MiB) | 2.009,9131 | 2.009,9131 | 0,0000 | 0,0000% |
| Nạp · đỉnh reserved (MiB) | 2.030,0000 | 2.030,0000 | 0,0000 | 0,0000% |
| Đầu nạp · RAM trống (GiB) | 7,0756 | 7,1338 | +0,0582 | +0,8225% |
| Đầu nạp · RSS (MiB) | 808,8828 | 850,6914 | +41,8086 | +5,1687% |
| Cuối nạp · RAM trống (GiB) | 6,8713 | 6,9232 | +0,0519 | +0,7555% |
| Cuối nạp · RSS (MiB) | 993,8086 | 1.033,1992 | +39,3906 | +3,9636% |
| Suy luận · đỉnh allocated (MiB) | 2.112,9873 | 2.237,0005 | +124,0132 | +5,8691% |
| Suy luận · đỉnh reserved (MiB) | 2.160,0000 | 2.476,0000 | +316,0000 | +14,6296% |
| Đầu suy luận · RAM trống (GiB) | 6,8713 | 6,9232 | +0,0519 | +0,7548% |
| Đầu suy luận · RSS (MiB) | 993,8086 | 1.033,2070 | +39,3984 | +3,9644% |
| Cuối suy luận · RAM trống (GiB) | 6,2782 | 5,8572 | −0,4210 | −6,7064% |
| Cuối suy luận · RSS (MiB) | 1.634,1563 | 1.677,0273 | +42,8711 | +2,6234% |

Đỉnh allocated và reserved thuộc bộ cấp phát PyTorch trong từng pha. RAM trống là số đo toàn hệ thống, RSS là bộ nhớ thường trú của tiến trình. Các mốc đầu và cuối pha không biểu thị đỉnh RSS. Không so sánh cực trị giám sát ngoài pipeline khi thiếu phép đo tương ứng của Zero-shot.

![Hình 23. Token thực, thông lượng toàn vòng và đỉnh CUDA allocated khi suy luận](../figures/23_e0_zero_vs_few_shot_efficiency.png)

Với mức tăng quan sát 0,1551 điểm Macro-F1, Few-shot cần thêm 146,3522 giây cho toàn vòng và 124,0132 MiB ở đỉnh allocated khi suy luận. Thông lượng toàn vòng giảm 53,3248%. Thời gian nạp thấp hơn ở run Few-shot chỉ là chênh lệch giữa hai lần đo.

## 12. Giới hạn thực nghiệm

- Hai run dùng cùng tập phát triển Validation. Các kết quả chưa đánh giá khả năng khái quát trên Test.
- Bootstrap giả định lấy mẫu theo từng phản hồi. Khoảng ước lượng phản ánh biến động lấy mẫu có điều kiện trên hai bộ dự đoán cố định. Chưa đo biến động do chọn ví dụ, thứ tự, seed, phụ thuộc giữa các phản hồi hoặc lần chạy mô hình khác.
- Lớp Trung tính chỉ có 73 mẫu thật. Khoảng cho F1 của lớp này rộng, cần thận trọng khi diễn giải mức giảm quan sát được.
- Mỗi cấu hình có một lần đo trên GPU, khác ngày và commit. Tải hệ thống, trạng thái bộ nhớ đệm và nhiệt độ có thể thay đổi. Không có phép đo điện năng.

## 13. Kết luận và ý nghĩa đối với PEFT

Few-shot đạt Macro-F1 70,9506% và nhận diện đúng thêm 20 mẫu Trung tính, đồng thời tạo thêm 118 FP ở lớp này. Mức tăng Macro-F1 nhỏ so với độ bất định ước lượng và đi cùng chi phí suy luận cao hơn. Hai cấu hình E0 cung cấp mốc đối chiếu cho PEFT về chất lượng, đánh đổi Precision–Recall của lớp hiếm và chi phí thực thi. Chưa có thực nghiệm PEFT chính thức trong phân tích này để kết luận về hiệu quả của QLoRA hay phương pháp khác.

## 14. Hướng dẫn tái lập phân tích

Chạy từ thư mục gốc với Python trong `.venv` và đủ 17 tệp cục bộ theo hai Run ID ở mục 3. Script chỉ dùng CPU, mặc định in JSON ra màn hình. Mảng `pairs` theo thứ tự hàng và bảy cột đếm ở mục 9. Mảng `intervals` theo thứ tự sáu hàng ở mục 10, lưu tỷ lệ trước khi nhân 100. Mỗi dòng `costs` lần lượt lưu Zero-shot, Few-shot, chênh lệch cùng đơn vị và chênh lệch tương đối dạng tỷ số.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 scripts/analyze_uit_vsfc_few_shot.py
.\.venv\Scripts\python.exe -B -X utf8 -m unittest tests.test_few_shot_analysis -v
```

Để tái tạo hình 18–23 với Matplotlib 3.11.2, dùng thư mục trống mới. Lệnh dưới đây dừng nếu thư mục đã tồn tại. Script từ chối ghi đè bất kỳ tên hình nào. Sáu PNG dùng DejaVu Sans, kích thước 3.300 × 1.890 px, 300 DPI.

```powershell
$folder = New-Item -ItemType Directory -Path .\figures\reproduction_14_4_7 -ErrorAction Stop
.\.venv\Scripts\python.exe -B -X utf8 scripts/analyze_uit_vsfc_few_shot.py --figures $folder.FullName
```

[Bộ kiểm thử](../tests/test_few_shot_analysis.py) dùng dữ liệu giả lập, đối chiếu với scikit-learn và SciPy 1.18.1, bao gồm mất lớp, dự đoán −1, ghép cặp khác thứ tự, phân vị và kiểm tra chống ghi đè.
