# Baseline E0 trên UIT-VSFC Validation và các mốc đối chứng cho PEFT

**Tổng kết giai đoạn 14 · Bước 14.5 · 22/12/2026**

Trên 1.583 phản hồi Validation, **Zero-shot đạt Macro-F1 70,7954% và Five-shot đạt 70,9506%**. Chênh lệch quan sát +0,1551 điểm phần trăm nhỏ so với độ bất định của phép so sánh ghép cặp. Five-shot nhận diện thêm 20 phản hồi Trung tính nhưng gán nhầm thêm 118 phản hồi vào lớp này. Thời gian cho toàn vòng suy luận tăng 114,25%.

**Quyết định nghiên cứu.** Giữ cả hai mốc E0. Khi E1 dùng cùng chỉ dẫn và không có ví dụ trong ngữ cảnh, Zero-shot là đối chứng trực tiếp để khảo sát tác động của tinh chỉnh. Five-shot là đối chứng bổ sung để đánh giá khả năng học trong ngữ cảnh của mô hình nền.

## 1. Mục tiêu thực nghiệm

Giai đoạn E0 đo khả năng phân loại cảm xúc tiếng Việt của Qwen2.5-3B-Instruct trước khi tinh chỉnh cho UIT-VSFC. Mục tiêu thứ nhất là xác định chất lượng phân loại khi mô hình chỉ nhận chỉ dẫn và truy vấn. Mục tiêu thứ hai là đo thay đổi về chất lượng và chi phí suy luận khi thêm năm ví dụ có nhãn. Phân tích chỉ sử dụng hai lần đánh giá chính thức, loại trừ các phép thử kỹ thuật và dự đoán mô phỏng.

## 2. Vai trò của đối chứng trong nghiên cứu PEFT

Tinh chỉnh hiệu quả tham số (PEFT) chỉ cập nhật một phần nhỏ tham số cho tác vụ đích. Trong E0, mô hình giữ nguyên trọng số và nhận hai dạng ngữ cảnh. Khi so sánh E1 với Zero-shot, việc giữ nguyên đầu vào giúp hạn chế ảnh hưởng của khác biệt về prompt. Five-shot cung cấp thêm một mốc so sánh khi mô hình đã thấy ví dụ có nhãn ngay trong ngữ cảnh.

## 3. Dữ liệu, mô hình và môi trường

| Thành phần | Điều kiện chung của hai run |
| --- | --- |
| Dữ liệu | UIT-VSFC processed v1, revision `2d76906157232f87e9883fa37ebfc91ffdee1f83`, toàn bộ Validation theo thứ tự gốc |
| Đầu vào và đích | `sentence` được chuẩn hóa thành `sentence_model`. Nhãn đích là `sentiment` |
| Nhãn thật | 0 Tiêu cực, 705 mẫu · 1 Trung tính, 73 mẫu · 2 Tích cực, 805 mẫu |
| Mô hình và tokenizer | `Qwen/Qwen2.5-3B-Instruct`, cùng revision `aa8e72537993ba99e69dfaafa59ed015b17504d1` |
| Mô hình nền | NF4 4-bit, lượng tử hóa kép, tính toán BF16, không adapter, không chuyển lớp sang CPU hoặc đĩa |
| Môi trường | Windows 64-bit, Python 3.12.10, PyTorch 2.10.0+cu128, CUDA 12.8, Transformers 5.27.1, bitsandbytes 0.51.0 |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU, 6 GiB |

Cả hai tệp `metadata.json` đều ghi `environment.gpu_name=null`. Tên GPU được xác minh từ trường `gpu` trong từng tệp `resources.json`. Phiên bản bitsandbytes lấy từ sự kiện `validated`. [Báo cáo phần cứng](13_qwen_nf4_loading.md) mô tả cách kiểm tra mô hình NF4 trên thiết bị này.

## 4. Thiết kế Zero-shot và Five-shot

Trong dự án, **Five-shot** là điều kiện Few-shot với đúng năm ví dụ. Tên tệp và mã nguồn giữ thuật ngữ `few_shot`. Hai phương pháp dùng cùng chỉ dẫn tiếng Việt, khuôn hội thoại Qwen và tiền tố chờ câu trả lời.

| Thuộc tính | Zero-shot | Five-shot |
| --- | --- | --- |
| Ngữ cảnh trước truy vấn | Chỉ dẫn hệ thống | Chỉ dẫn hệ thống và năm cặp hỏi–đáp mẫu |
| Số thông điệp hoàn chỉnh | 2 | 12 |
| Giới hạn đầu vào | 256 token | 576 token |
| Đầu vào dài nhất quan sát được | 232 token | 553 token |
| Số mẫu bị cắt | 0 | 0 |
| Tài liệu | [Giao thức](14_e0_experimental_protocol.md) · [Cấu hình](../configs/experiments/e0_uit_vsfc_qwen3b_zero_shot_nf4.json) | [Giao thức](14_e0_few_shot_protocol.md) · [Cấu hình](../configs/experiments/e0_uit_vsfc_qwen3b_few_shot_5_nf4.json) |

[Danh mục Five-shot](../configs/few_shot/uit_vsfc_v1_5shot_seed42.json) được chọn phân tầng trên Train v1 bằng seed 42. Thứ tự index là 11194, 4614, 373, 1916, 4122, tương ứng nhãn 0, 2, 1, 0, 2. Mọi truy vấn dùng cùng danh mục. Không dùng dự đoán Zero-shot để chọn ví dụ. [Khảo sát token](14_e0_few_shot_token_analysis.md) xác nhận năm ví dụ không trùng khóa văn bản chuẩn hóa với Validation và làm tăng đúng 321 token trên mỗi truy vấn.

## 5. Tính công bằng và khả năng tái lập

| Phương pháp | Run ID chính thức | Git khi đánh giá | Nguồn phân tích |
| --- | --- | --- | --- |
| Zero-shot | `58c711ad890d4058846fb3fe97392a0a` | `14b64a5f` | [Kết quả Zero-shot](14_e0_zero_shot_validation.md) |
| Five-shot | `9f1784f2462845a6867165897dad0422` | `c32195ff` | [Kết quả Five-shot và so sánh ghép cặp](14_e0_few_shot_results.md) |

Hai run có `group=E0`, trạng thái `completed` và `official=true`. Mỗi run có 1.583 index duy nhất từ 0 đến 1.582. Nhãn tham chiếu khớp ở mọi cặp và chỉ được ghép sau khi sinh. [Script Five-shot](../scripts/evaluate_uit_vsfc_few_shot.py) dùng lại các hàm tạo lô, nạp mô hình, dự đoán và lưu kết quả của [Zero-shot](../scripts/evaluate_uit_vsfc_zero_shot.py). Mã dùng chung cho các chức năng này, giải mã và tính điểm không đổi giữa hai commit đánh giá.

- **Đầu vào.** Seed và data seed đều bằng 42. Mỗi phương pháp có 396 lô, tối đa 4 mẫu, lô cuối 3 mẫu. Đệm trái theo chuỗi dài nhất từng lô. Hai trần độ dài khác nhau đều giữ nguyên truy vấn. Trần 576 chỉ áp dụng cho suy luận Five-shot.
- **Sinh và giải mã.** Cùng giải mã tham lam (greedy), một beam, một chuỗi, tối đa 16 token mới, dùng bộ nhớ đệm KV và hệ số phạt lặp 1,05. [Bộ giải mã](../src/evaluation/generation.py) tách phần sinh sau chiều rộng đầu vào đã đệm, tính cả EOS đầu tiên và bỏ PAD sau đó.
- **Chấm điểm.** [Bộ phân loại](../src/evaluation/classification.py) chuẩn hóa NFC, bỏ khoảng trắng hai đầu và dùng `casefold` trước khi khớp toàn chuỗi với tên lớp. Đầu ra không hợp lệ nhận −1, tính sai và giữ trong mẫu số. Cột −1 của ma trận 3 × 4 không tạo thêm lớp khi tính Macro-F1.

Các điều kiện trên cho phép đối chiếu hai cách tạo ngữ cảnh trên cùng tập mẫu. Số ví dụ, nội dung, thứ tự và chi phí token của chúng cùng thay đổi khi chuyển từ Zero-shot sang Five-shot. Phép so sánh không tách riêng tác động của từng yếu tố này.

[Script phân tích CPU](../scripts/analyze_uit_vsfc_few_shot.py) lưu SHA-256 của 17 tệp của hai run (8 tệp Zero-shot và 9 tệp Five-shot, gồm cả nhật ký), kiểm tra cấu hình nghiên cứu và danh mục, rồi tính lại chỉ số từ dự đoán. Kết quả thô và nhật ký nằm ngoài Git tại `results/<experiment_id>/<run_id>/` và `logs/<experiment_id>/<run_id>/`. Mã băm nghiên cứu và lệnh tái lập có trong mục 3 và 14 của [báo cáo ghép cặp](14_e0_few_shot_results.md). Các tài liệu giao thức mô tả trạng thái khi khóa thiết kế. Hai báo cáo kết quả ghi nhận các lần đánh giá sau đó.

## 6. Kết quả phân loại tổng thể

Trong các bảng, Δ bằng Five-shot trừ Zero-shot, tính từ số liệu đầy đủ trước khi làm tròn. Chênh lệch giữa hai tỷ lệ được trình bày bằng điểm phần trăm.

| Chỉ tiêu | Zero-shot | Five-shot | Δ |
| --- | ---: | ---: | ---: |
| **Macro-F1** | **70,7954%** | **70,9506%** | **+0,1551 điểm** |
| Accuracy | 82,6279% | 83,7650% | +1,1371 điểm |
| Weighted-F1 | 82,4737% | 85,8803% | +3,4066 điểm |
| Đúng | 1.308 | 1.326 | +18 |
| Sai | 275 | 257 | −18 |
| Không hợp lệ | 0 (0%) | 0 (0%) | 0 |

Macro-F1 lấy trung bình đều F1 của ba lớp. Weighted-F1 lấy trọng số theo số mẫu thật. Hai lớp Tiêu cực và Tích cực chiếm 1.510/1.583 mẫu nên mức tăng F1 ở hai lớp này ảnh hưởng mạnh hơn đến Weighted-F1. Trên tập này, cả hai phương pháp sinh tên lớp hợp lệ cho 100% phản hồi, kể cả các trường hợp sai nhãn. Xem [hình so sánh tổng thể](../figures/20_e0_zero_vs_few_shot_metrics.png).

## 7. Kết quả theo lớp cảm xúc

| Lớp | F1 Zero-shot | F1 Five-shot | Δ (điểm phần trăm) |
| --- | ---: | ---: | ---: |
| Tiêu cực | 82,0717% | 84,5541% | +2,4824 |
| Trung tính | 44,0000% | 36,8056% | −7,1944 |
| Tích cực | 86,3146% | 91,4920% | +5,1774 |

**Trung tính** chỉ chiếm 73/1.583 mẫu (4,6115%). Five-shot nhận diện đúng 53 thay vì 33 mẫu, nâng Recall từ 45,2055% lên 72,6027%. Tuy nhiên, số dự đoán Trung tính tăng từ 77 lên 215, trong đó số phản hồi thuộc lớp khác bị gán nhầm vào Trung tính (FP) tăng từ 44 lên 162. Precision giảm từ 42,8571% xuống 24,6512%. Theo công thức F1 = 2 × số mẫu đúng của lớp / (số mẫu thật + số dự đoán của lớp), F1 giảm từ 66/150 xuống 106/288.

**Tiêu cực và Tích cực** đều tăng F1, nhưng theo hai cách khác nhau. Với Tiêu cực, cả Precision và Recall tăng. Với Tích cực, số dự đoán sai vào lớp giảm từ 196 xuống 75, trong khi số mẫu thật bị bỏ sót tăng từ 45 lên 63. Precision tăng đủ để F1 vẫn tăng dù Recall giảm. Xem [F1 từng lớp](../figures/21_e0_zero_vs_few_shot_class_f1.png) và ma trận [Zero-shot](../figures/11_e0_zero_shot_confusion_matrix.png), [Five-shot](../figures/18_e0_few_shot_confusion_matrix.png).

## 8. Thay đổi dự đoán ghép cặp

Ghép theo `original_index` cho bốn nhóm loại trừ nhau. Hàng biểu thị kết quả Zero-shot, cột biểu thị kết quả Five-shot.

| Zero-shot ↓ / Five-shot → | Đúng | Sai | Tổng |
| --- | ---: | ---: | ---: |
| Đúng | 1.240 | 68 | 1.308 |
| Sai | 86 | 189 | 275 |
| Tổng | 1.326 | 257 | 1.583 |

Five-shot sửa đúng 86 mẫu và làm sai 68 mẫu từng được phân loại đúng, tăng ròng **18 mẫu**. Trong 189 mẫu cùng sai, 72 mẫu chuyển sang một nhãn sai khác. Vì vậy có **226 mẫu đổi dự đoán** (86 + 68 + 72). Theo nhãn thật, số mẫu đúng thay đổi lần lượt +16, +20 và −18 ở Tiêu cực, Trung tính và Tích cực. [Hình ghép cặp](../figures/22_e0_zero_vs_few_shot_error_transition.png) thể hiện quy mô từng nhóm.

## 9. Độ bất định thống kê

Phân tích thăm dò dùng bootstrap ghép cặp 10.000 lần với seed 42. Mỗi lần lấy 1.583 index có hoàn lại và dùng cùng dãy cho hai phương pháp. Giữ ba lớp cố định, tính lại hiệu Macro-F1 rồi lấy phân vị 2,5% và 97,5%. **Khoảng tin cậy percentile 95% của Δ Macro-F1 từ −2,8909 đến +3,3827 điểm phần trăm**. Khoảng này bao gồm 0 và rộng so với chênh lệch quan sát +0,1551 điểm. Chưa đủ bằng chứng để khẳng định Five-shot vượt trội về Macro-F1.

McNemar chính xác hai phía dùng 86 và 68 cặp bất đồng về tính đúng sai, cho **p = 0,1705165486**. Ở α = 0,05, chưa đủ bằng chứng bác bỏ giả thuyết hai hướng bất đồng có cùng xác suất. McNemar chỉ kiểm định khác biệt về tỷ lệ phân loại đúng, không kiểm định Macro-F1. Kết quả chưa có ý nghĩa thống kê cũng không chứng minh hai phương pháp tương đương.

## 10. Chi phí tài nguyên và hiệu năng

| Phép đo | Zero-shot | Five-shot | Δ cùng đơn vị | Δ tương đối |
| --- | ---: | ---: | ---: | ---: |
| Token đầu vào thực | 127.560 | 635.703 | +508.143 | +398,36% |
| Thời gian sinh (giây) | 123,2463 | 273,1781 | +149,9318 | +121,65% |
| Thông lượng riêng khi sinh (mẫu/giây) | 12,8442 | 5,7948 | −7,0494 | −54,88% |
| Thời gian toàn vòng (giây) | 128,1021 | 274,4543 | +146,3522 | +114,25% |
| Thông lượng toàn vòng (mẫu/giây) | 12,3573 | 5,7678 | −6,5895 | −53,32% |
| Đỉnh CUDA allocated khi suy luận (MiB) | 2.112,99 | 2.237,00 | +124,01 | +5,87% |
| Đỉnh CUDA reserved khi suy luận (MiB) | 2.160,00 | 2.476,00 | +316,00 | +14,63% |

Δ tương đối bằng 100 × Δ/giá trị Zero-shot. Cả hai có 16.718 vị trí PAD và 6.332 token sinh. Năm ví dụ làm lượng token vào thực tăng lên 4,9836 lần. Số PAD giữ nguyên vì mỗi mẫu trong lô cùng tăng 321 token. Hai đỉnh bộ nhớ thuộc bộ cấp phát PyTorch, tính theo MiB (2²⁰ byte), không đo toàn bộ thiết bị.

Thông lượng bằng 1.583 chia số giây của phạm vi tương ứng. Thời gian sinh cộng các lần gọi `generate()` đã đồng bộ CUDA, mỗi lô tính một lần. Thời gian toàn vòng bao gồm sinh, duyệt lô, chuyển đầu vào và giải mã, không gồm nạp mô hình. Khi so sánh toàn vòng, cần lưu ý Zero-shot tạo DataLoader trong khoảng đo, còn Five-shot tạo trước khoảng đo. Không có số đo riêng để tách thời gian khởi tạo đó. Trường `loop_rates` chỉ có ở run Five-shot, nên thông lượng toàn vòng được tính lại cho cả hai từ số mẫu và thời gian. [Hình hiệu năng](../figures/23_e0_zero_vs_few_shot_efficiency.png) dùng thông lượng toàn vòng.

## 11. Những phát hiện chính

**Kết quả thực nghiệm.** Five-shot có Weighted-F1 cao hơn 3,4066 điểm, trong khi Macro-F1 chỉ cao hơn 0,1551 điểm. Mức giảm F1 Trung tính gần bù hết mức tăng F1 của hai lớp còn lại khi mỗi lớp có trọng số bằng nhau. Đồng thời, thời gian sinh tăng hơn hai lần. Đánh giá chỉ dựa trên Accuracy hoặc Weighted-F1 sẽ bỏ qua một phần đánh đổi này.

**Giả thuyết giải thích.** Ví dụ Trung tính chiếm một trong năm vị trí minh họa, cao hơn tỷ trọng lớp này trong Validation. Tỷ trọng, cách diễn đạt hoặc vị trí ví dụ có thể liên quan đến xu hướng dự đoán Trung tính thường xuyên hơn. Một bộ ví dụ duy nhất chưa cho phép xác định quan hệ nhân quả.

## 12. Giới hạn của thực nghiệm

- Cả hai phương pháp chỉ được đánh giá trên Validation. Chưa đánh giá chính thức trên Test và chưa xác minh độ bao phủ độ dài đầu vào trên Test.
- Five-shot dùng một danh mục, một seed lựa chọn và một thứ tự. Bootstrap phản ánh biến động lấy mẫu phản hồi đối với hai cấu hình cố định. Nó không bao quát biến động do chọn lại ví dụ hoặc đổi thứ tự.
- Nghiên cứu dùng một mô hình, một cấu hình lượng tử hóa và một môi trường phần cứng. Mỗi phương pháp có một lần chạy chính thức, vào hai ngày khác nhau. Chưa đo độ biến thiên giữa các lần chạy GPU hay mức tiêu thụ điện năng.
- [Khảo sát QLoRA ở giai đoạn 13](13_qwen_qlora_feasibility.md) chỉ kiểm tra tính khả thi về tài nguyên. Chưa huấn luyện QLoRA chính thức hoặc có kết quả E1 để so sánh.

## 13. Mốc đối chứng và nguyên tắc đánh giá PEFT

| Câu hỏi nghiên cứu | Mốc đối chứng | Điều kiện diễn giải |
| --- | --- | --- |
| Việc tinh chỉnh thay đổi chất lượng thế nào? | Zero-shot, Macro-F1 70,7954% | Đối chứng trực tiếp khi E1 dùng cùng prompt không có ví dụ và giữ các điều kiện suy luận tương ứng |
| Kết quả so với học trong ngữ cảnh thế nào? | Five-shot, Macro-F1 70,9506% | Đối chứng bổ sung với năm ví dụ đã khóa. Khác biệt có thể bao gồm cả cách cung cấp thông tin về tác vụ |

Các lần so sánh tiếp theo áp dụng năm nguyên tắc đã thống nhất.

1. Giữ cả hai mốc E0. Dùng cùng 1.583 mẫu Validation, cách ghép theo index, ánh xạ nhãn, quy tắc sinh, giải mã, chuẩn hóa, xử lý đầu ra sai định dạng và cách tính chỉ số. Ghi rõ mọi khác biệt có thể ảnh hưởng đến diễn giải.
2. Giữ **Macro-F1** làm chỉ số chính. Báo cáo thêm Accuracy, Weighted-F1, Precision, Recall, F1 từng lớp, tỷ lệ không hợp lệ và ma trận nhầm lẫn. Xem riêng Precision, Recall và số mẫu gán nhầm vào lớp và số mẫu bỏ sót của lớp Trung tính do mất cân bằng nhãn.
3. Báo cáo riêng chi phí huấn luyện và suy luận. Khi so sánh suy luận, dùng cùng đơn vị, phạm vi đo và phân biệt thời gian sinh với toàn vòng. E0 không có bước cập nhật trọng số cho tác vụ.
4. Dùng Validation để lựa chọn cấu hình. Dành Test cho đánh giá cuối, không dùng để chọn mô hình, checkpoint hay siêu tham số.
5. Các số đo E0 là mốc tham chiếu. Không đặt ngưỡng Macro-F1 bắt buộc và không giả định PEFT sẽ cải thiện chất lượng.

## 14. Kết luận giai đoạn E0

Giai đoạn 14 đã xác lập hai mốc đối chứng có thể truy vết cho cùng tập Validation. Kết quả cho thấy cần xem xét đồng thời Macro-F1, sai số của lớp Trung tính và chi phí suy luận khi đánh giá phương pháp thích nghi.

**Đề xuất tiếp theo.** Trước khi triển khai giai đoạn 15, rà soát và phê duyệt phạm vi E1, đặc biệt là điều kiện ghép với Zero-shot và cách tách chi phí huấn luyện khỏi suy luận. Khảo sát độ nhạy của bộ ví dụ (FS-14) vẫn cần phê duyệt riêng. Bước 14.5 không thiết kế cấu hình hay triển khai huấn luyện E1.
