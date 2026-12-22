# Giao thức E1 QLoRA trên UIT-VSFC Validation

**Phiên bản `e1_v1` · Bước 15.2 · 22/12/2026**

Người dùng đã nghiệm thu thiết kế 15.1 và phê duyệt 32 quyết định cùng 20 điều kiện nghiệm thu. Bước 15.2 triển khai [cấu hình đã resolve](../configs/experiments/e1_uit_vsfc_qwen3b_qlora_nf4.json), [schema và phép tính lịch](../src/e1_config.py) cùng [kiểm thử cấu hình](../tests/test_e1_config.py). Các mục mô tả chạy E1 dưới đây là giao thức đã duyệt cho các bước sau. Chưa có kết quả huấn luyện hoặc chất lượng E1.

## 1. Phạm vi và bằng chứng hiện có

| Trạng thái | Phạm vi |
|---|---|
| Đã phê duyệt | E1-01 đến E1-32, E1-AC01 đến E1-AC20 và các làm rõ tại 15.2 |
| Đã triển khai ở 15.2 | Hợp đồng JSON riêng cho E1, kiểm định kiểu và giá trị, lịch dẫn xuất, SHA-256 nghiên cứu và kiểm thử CPU |
| Đã kiểm chứng trước E1 | [Nạp NF4](13_qwen_nf4_loading.md), [suy luận](13_qwen_nf4_inference.md), [một cập nhật LoRA](13_qwen_qlora_training.md), [khảo sát 13.9](13_qwen_qlora_feasibility.md) và [hai đối chứng E0](14_e0_baseline_summary.md) |
| Chưa kiểm chứng cho E1 | Nạp và gắn adapter bằng pipeline chính thức, huấn luyện dài, lô rộng 246 với tích lũy 8, loss Validation, khôi phục, đánh giá ba adapter và so sánh ghép cặp |

E1 khảo sát thích nghi Qwen2.5-3B-Instruct bằng QLoRA cho phân loại cảm xúc phản hồi sinh viên tiếng Việt trên RTX 4050 Laptop GPU 6 GiB, RAM danh định 16 GB. Đánh giá đồng thời chất lượng, lớp thiểu số, số tham số cập nhật, chi phí huấn luyện và suy luận. Giữ nguyên các tập chính thức. Chỉ Train tham gia cập nhật. Validation dùng để lựa chọn. Test được bảo toàn, không đọc bản ghi, không chọn checkpoint, cấu hình, prompt hoặc ngưỡng theo Test. FS-14 cần phê duyệt riêng.

## 2. Câu hỏi, giả thuyết và biến nghiên cứu

| Câu hỏi | Đại lượng cần quan sát |
|---|---|
| RQ1. Macro-F1 thay đổi thế nào so với Zero-shot? | Hiệu ghép cặp E1 trừ Zero-shot theo điểm phần trăm |
| RQ2. Khả năng nhận diện Trung tính thay đổi thế nào? | Precision, Recall, F1, TP, FP, FN và số dự đoán của lớp 1 |
| RQ3. E1 so với Five-shot về chất lượng và chi phí ra sao? | Điểm phân loại, token đầu vào, thông lượng và VRAM |
| RQ4. Mức thích nghi đạt được với bao nhiêu tham số? | Tỷ lệ tham số được phép học, gradient và thay đổi thực tế của adapter |
| RQ5. Chi phí huấn luyện bao nhiêu? | Thời gian, RAM, VRAM, dung lượng adapter và checkpoint |
| RQ6. Hệ thống duy trì ổn định trên GPU 6 GiB được không? | Lỗi bộ nhớ, số học, nhiệt độ, tốc độ dài hạn và khả năng phục hồi |
| RQ7. Chất lượng biến đổi thế nào qua ba epoch? | Loss Train, loss Validation và Macro-F1 từ sinh nhãn của từng ứng viên |

Với Δ là Macro-F1 của E1 trừ Zero-shot, giả thuyết chính hai phía là H₀ với Δ = 0 và H₁ với Δ ≠ 0. Các giả thuyết bổ sung gồm khả năng Precision và Recall Trung tính biến động trái chiều, Weighted-F1 khác xu hướng Macro-F1, chi phí adapter bù trừ một phần lợi ích của prompt ngắn hơn Five-shot và khả năng duy trì cấu hình 2 × 8 qua nhiều epoch. Không đặt trước chiều cải thiện hoặc ngưỡng Macro-F1 nghiệm thu.

Biến độc lập chính là phương pháp thích nghi. Đối chiếu bổ sung thay đổi cả số ví dụ trong ngữ cảnh. Biến phụ thuộc gồm các chỉ số trong bảng, Accuracy, Weighted-F1, tỷ lệ sai định dạng, loss và chuẩn gradient. Kiểm soát dữ liệu, revision, khuôn hội thoại, nhãn, lượng tử hóa, điều kiện sinh, parser, thứ tự Validation và cách đo. Khóa siêu tham số và seed của E1. Phân tích riêng ảnh hưởng có thể có của mất cân bằng lớp, dropout, dtype, cache, nhiệt độ, tải nền, thứ tự mẫu và lựa chọn trên Validation.

## 3. Mốc đối chứng E0

| Vai trò | Run ID chính thức | Macro-F1 | Accuracy | Weighted-F1 | F1 Trung tính |
|---|---|---:|---:|---:|---:|
| [Zero-shot trực tiếp](14_e0_zero_shot_validation.md) | `58c711ad890d4058846fb3fe97392a0a` | 70,7954% | 82,6279% | 82,4737% | 44,0000% |
| [Five-shot bổ sung](14_e0_few_shot_results.md) | `9f1784f2462845a6867165897dad0422` | 70,9506% | 83,7650% | 85,8803% | 36,8056% |

E1 giữ [prompt Zero-shot](14_e0_experimental_protocol.md) không có ví dụ. [Five-shot](14_e0_few_shot_protocol.md) có năm ví dụ cố định, thêm 321 token mỗi truy vấn và dùng trần 576 riêng. Toàn vòng Zero-shot và Five-shot lần lượt mất 128,1021 và 274,4543 giây. Hai run đều có 0 đầu ra không hợp lệ. Chênh lệch Five-shot trừ Zero-shot là +0,1551 điểm Macro-F1, khoảng bootstrap 95% từ −2,8909 đến +3,3827 điểm. McNemar chính xác hai phía cho tỷ lệ đúng có p = 0,1705165486. Chưa đủ bằng chứng kết luận vượt trội hoặc tương đương.

## 4. Danh mục quyết định đã phê duyệt

| Mã | Quyết định |
|---|---|
| E1-01 | QLoRA trên Qwen2.5-3B-Instruct NF4 cho UIT-VSFC v1 |
| E1-02 | Đối chứng trực tiếp Zero-shot, bổ sung Five-shot |
| E1-03 | Vòng lặp PyTorch tự xây dựng, dùng Transformers, PEFT và bitsandbytes |
| E1-04 | Tối đa 3 epoch |
| E1-05 | Cosine decay nửa chu kỳ, không khởi động lại |
| E1-06 | Warmup tuyến tính 0,03, làm tròn lên số optimizer step |
| E1-07 | Learning rate tối thiểu bằng 0 |
| E1-08 | Tắt early stopping |
| E1-09 | Khởi tạo mặc định PEFT, A Kaiming uniform, B bằng 0 |
| E1-10 | AdamW, beta1 0,9, beta2 0,999, epsilon 1e-8, foreach tắt |
| E1-11 | Hoán vị Train mỗi epoch từ bộ sinh riêng |
| E1-12 | Không packing hoặc nhóm mẫu theo độ dài |
| E1-13 | Không worker phụ, giữ lô cuối |
| E1-14 | Dựng completion tham chiếu riêng trong bộ nhớ cho Validation loss |
| E1-15 | Validation loss theo lô 2 |
| E1-16 | Generation theo lô 4 |
| E1-17 | Đánh giá đúng ba trạng thái cuối epoch |
| E1-18 | Nạp mới nền theo E0 rồi gắn adapter tương ứng, không merge |
| E1-19 | Sinh nhãn cho ba adapter sau huấn luyện ở 15.12 |
| E1-20 | Chọn theo Macro-F1, F1 Trung tính, invalid rate, Validation loss rồi step theo mục 9 |
| E1-21 | Bootstrap ghép cặp 10.000 lần, seed 42 và McNemar exact hai phía |
| E1-22 | Ghi mỗi optimizer step, tổng hợp mỗi 25 step |
| E1-23 | Lưu checkpoint mỗi 119 optimizer step |
| E1-24 | Giữ hai checkpoint resume gần nhất và ba adapter ứng viên độc lập |
| E1-25 | Khôi phục toàn bộ trạng thái ở ranh giới optimizer step hoàn chỉnh |
| E1-26 | Run ID mới liên kết với phiên nguồn khi resume |
| E1-27 | Bắt buộc kiểm chứng lô 2 rộng 246 với tích lũy 8 và đủ trạng thái AdamW |
| E1-28 | Trước nạp cần RAM trống ≥ 6 GiB và VRAM trống ≥ 4.608 MiB, còn phải kiểm định dư địa cho training |
| E1-29 | Pilot chỉ khi có nhu cầu kỹ thuật và phê duyệt riêng |
| E1-30 | Nhiều seed dành cho mở rộng sau này |
| E1-31 | Theo lộ trình 15.1–15.15 ở mục 15 |
| E1-32 | Áp dụng 20 điều kiện nghiệm thu ở mục 14 |

## 5. Dữ liệu, mô hình và tham số

UIT-VSFC processed v1, schema 1, revision `2d76906157232f87e9883fa37ebfc91ffdee1f83`. Dùng `sentence` đã chuẩn hóa thành `sentence_model`, đích `sentiment`, không dùng `topic`. Giữ thứ tự 0 Tiêu cực, 1 Trung tính, 2 Tích cực. Train có 5.324, 458, 5.642 mẫu tương ứng. Hai index mâu thuẫn 11293 và 11417 vẫn tách riêng. Không sửa nhãn, lấy mẫu tăng hoặc giảm, thêm trọng số lớp, lọc IQR hay loại gần trùng. Validation có 705, 73, 805 mẫu. Không ghi lại processed v1.

Dùng prompt, tiền xử lý và chat template đã khóa theo ba SHA-256 trong JSON E1. Mô hình và tokenizer cùng dùng `Qwen/Qwen2.5-3B-Instruct` ở revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`. Chỉ dùng safetensors cục bộ, tắt mã từ xa, Hub kernels và nạp bất đồng bộ. Toàn bộ nền trên `cuda:0`, NF4 4-bit, double quantization, compute BF16, không offload CPU hoặc đĩa.

[Script 13.8](../scripts/smoke_qwen_qlora_training.py) xác định đúng thứ tự `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`. LoRA cho causal LM, rank 8, alpha 16, tỷ lệ alpha/r = 2, dropout 0,05, bias none, tắt rsLoRA, DoRA và inference mode khi học. Adapter FP32. B bằng 0 nên gradient A ban đầu có thể bằng 0.

Kỳ vọng kiểm tra trên mô hình thật ở bước sau gồm 36 block × 7 = 252 projection, 504 tensor A/B và 14.966.784 tham số trainable. Giai đoạn 13 ghi nhận 3.085.938.688 tham số nền đóng băng và tổng 3.100.905.472 tham số logic, tỷ lệ LoRA 0,482659%. Đếm ma trận 4-bit theo kích thước logic và chỉ đếm trọng số dùng chung một lần. Tách quyền cập nhật khỏi số tensor nhận gradient và thực sự thay đổi.

## 6. Lịch huấn luyện và quy ước bước

Seed và data seed đều bằng 42. Đặt PYTHONHASHSEED trước khi mở tiến trình, đặt seed Python, NumPy, PyTorch CPU và CUDA, không ép thuật toán xác định nghiêm ngặt. Dùng bộ sinh CPU riêng cho hoán vị từng epoch, tách RNG DataLoader khỏi dropout. Mỗi mẫu xuất hiện đúng một lần trong epoch. Không pin bộ nhớ. `experiment.training` khai báo lô và shuffle khi học. `experiment.batch_size` và `experiment.shuffle` dùng cho generation. Cả hai luồng Validation giữ nguyên thứ tự, dùng 0 worker phụ và giữ lô cuối.

Các đại lượng dưới đây do `config.experiment.plan` tính từ cấu hình gốc. JSON không nhận thêm bản sao của kết quả dẫn xuất.

| Đại lượng | Cách tính | Kết quả |
|---|---|---:|
| Mẫu Train | 5.324 + 458 + 5.642 | 11.424 |
| Lô hiệu dụng trên một GPU | 2 × 8 | 16 |
| Micro batch mỗi epoch | ceil(11.424 / 2) | 5.712 |
| Optimizer step mỗi epoch | ceil(5.712 / 8) | 714 |
| Tổng optimizer step | 714 × 3 | 2.142 |
| Warmup step | ceil(2.142 × 0,03) | 65 |
| Khoảng checkpoint | Số bước cập nhật theo E1-23 | 119 |
| Mốc định kỳ | floor(2.142 / 119) | 18 |
| Step của adapter ứng viên | 714 × số thứ tự epoch | 714, 1428, 2142 |

Dùng AdamW với LR cực đại 1e-4, weight decay 0,0 và tham số E1-10. `global_step` đếm số lần gọi optimizer thành công đã hoàn tất, khởi đầu 0. Lần cập nhật thứ k dùng `lr_used = η(k−1)`. Sau optimizer, gọi scheduler đúng một lần rồi ghi `global_step = k` và `lr_next = η(k)`. Không tăng bước theo micro batch. Không tiến lịch nếu cập nhật thất bại.

Với t là số bước đã hoàn tất, W = 65, T = 2.142, trong warmup dùng η(t) = 1e-4 × t/W. Từ W đến T dùng η(t) = 1e-4 × [1 + cos(π × (t − W)/(T − W))]/2. Scheduler có thể khởi tạo LR đầu tiên bằng 0. Khi đó lần gọi optimizer đầu tiên có thể tạo moment mà chưa đổi trọng số. η(W) là LR cho lần cập nhật W + 1. η(T) bằng 0 là trạng thái cuối lịch, không phát sinh bước thứ T + 1. Cần kiểm thử các ranh giới này với thư viện thực tế.

## 7. Thuật toán huấn luyện dự kiến

Dùng [TrainingCollator](../src/data/collators.py) đệm động bên phải tới chiều rộng lớn nhất lô, tối đa 256, không cắt, ghép hay nhóm theo độ dài. Trước đệm, mặt nạ toàn 1. Sau đệm, PAD 151643 nhận mask 0 và label −100. Ba token tên lớp và EOS Assistant 151645 là bốn đích. Prompt và newline 198 sau EOS nhận −100. Giữ nguyên labels cùng vị trí với input IDs. Loss causal LM bên trong Qwen dịch đích đúng một lần để logits tại t dự đoán đích t + 1. Prompt vẫn cung cấp ngữ cảnh.

1. Xác minh điều kiện trước chạy, seed, dữ liệu, mô hình và phạm vi cập nhật. Chuẩn bị k-bit theo [khảo sát 13.9](../scripts/profile_qwen_qlora_training.py) với gradient checkpointing bật, `activation_checkpointing_kwargs={"use_reentrant": False}` và `use_cache=False`. Khởi tạo optimizer chỉ trên LoRA, dựng scheduler, khôi phục nếu có.
2. Vào `train()`. Lấy tối đa tám micro batch của hoán vị hiện tại. Đếm nᵢ là số đích khác −100 sau dịch ở từng lô và N là tổng nᵢ thực của cửa sổ. Dừng nếu thiếu đích theo hợp đồng. Với v1, lô đủ có 8 đích và cửa sổ đủ có 64.
3. Forward từng micro batch với BF16 autocast, không GradScaler. Nếu mô hình trả loss trung bình Lᵢ, backward ngay trên Lᵢ × nᵢ/N. Không chuẩn hóa lần nữa và không chia cố định cho 8. Giải phóng đồ thị sau từng backward, giữ gradient cho cửa sổ. Tính loss báo cáo bằng tổng Lᵢ × nᵢ chia tổng nᵢ.
4. Xác minh gradient chỉ thuộc adapter và hữu hạn. Đo chuẩn L2 toàn cục trước clipping, clip một lần với max norm 1,0 rồi đo lại. Cập nhật AdamW, kiểm tra trạng thái, tiến scheduler và xóa gradient bằng `set_to_none=True`. Chỉ sau đó xác nhận tiến độ, ghi log và lưu nếu đến hạn.
5. Giữ micro batch hoặc cửa sổ cuối thiếu và dùng N thực. V1 hiện chia hết. Kiểm tra 45.696 đích mỗi epoch và 137.088 đích nếu hoàn tất ba epoch. Cuối epoch tính Validation loss, xuất adapter và ghi rõ trạng thái từng việc để resume đúng.

## 8. Hai luồng Validation

### A. Loss cuối mỗi epoch

[Processed v1](../src/data/processed.py) chỉ có prompt Validation và bảng nhãn riêng. Tạo bản sao trong bộ nhớ, nối ba ID tên lớp theo `original_index`, EOS và newline. Giữ mask loss như Train. Không ghi ngược và không dùng bản sao này để sinh. Đệm phải động theo lô 2, giữ lô cuối một mẫu, `eval()`, tắt gradient và cache. Cộng loss theo số đích thực, chia tổng số đích toàn tập. Không giữ logits toàn tập. Bảo toàn RNG training và khôi phục mode, dropout, cấu hình cache, checkpointing trước khi tiếp tục học, kể cả khi phải xử lý ngoại lệ.

| Đại lượng dự kiến từ hợp đồng | Giá trị cần xác minh tại 15.5–15.8 |
|---|---:|
| Mẫu và lô | 1.583 mẫu, 792 lô |
| Prompt token | 127.560 |
| Hậu tố thêm | 1.583 × 5 = 7.915 |
| Token thực | 127.560 + 7.915 = 135.475 |
| Đích giám sát | 1.583 × 4 = 6.332 |
| Dài nhất | 232 + 5 = 237 |

Đây là số dự kiến. Bước 15.2 chưa dựng hoặc đo các batch này.

### B. Sinh nhãn ở 15.12

Kết thúc huấn luyện, giải phóng tiến trình training. Đánh giá riêng lần lượt ba adapter cuối epoch trên nền NF4 nạp mới theo [Zero-shot](../configs/experiments/e0_uit_vsfc_qwen3b_zero_shot_nf4.json). Khi học, chuẩn bị k-bit chuyển embedding, 73 RMSNorm và lm_head từ BF16 sang FP32 trong phép thử 13.8. Khi suy luận, giữ dtype nền và compute BF16 như E0, không gọi bước chuẩn bị training, gắn adapter FP32 đã lưu ở chế độ suy luận và không merge. Kiểm tra dtype thực, trọng số dùng chung, adapter đang hoạt động và cấu hình sinh hiệu lực. Không đồng thời giữ hai nền trên GPU.

Dùng `eval()` và `inference_mode()`. Thứ tự index 0–1582, 396 lô cỡ 4, lô cuối 3. Đệm trái động, trần đầu vào 256 riêng với tối đa 16 token mới, không cắt. Chỉ đưa `input_ids` và `attention_mask` của prompt không ví dụ vào mô hình cùng tùy chọn sinh. Đổi nhãn giả phải giữ nguyên đầu vào. Không đưa nhãn, completion tham chiếu hoặc metadata vào generation.

Greedy với `do_sample=False`, một beam, một chuỗi, penalty lặp 1,05, KV cache bật, temperature, top_k và top_p đều null. PAD 151643, EOS theo thứ tự 151645 và 151643. [Bộ giải mã](../src/evaluation/generation.py) kiểm tra tiền tố, tách theo chiều rộng đã đệm, tính đến hết EOS đầu và bỏ PAD sau EOS. Decode bỏ token đặc biệt, không tự sửa khoảng trắng. Ghi số token và lý do dừng thực tế, không ép đầu ra dài bốn token.

[Parser](../src/evaluation/classification.py) chuẩn hóa NFC, strip, casefold, khớp toàn chuỗi và giữ dấu. Đầu ra khác tên lớp nhận −1, tính sai, giữ trong mẫu số. Ghép nhãn sau sinh bằng index duy nhất, đủ 1.583 mẫu. Ma trận 3 × 4 gồm ba hàng nhãn thật 0, 1, 2 và cột dự đoán 0, 1, 2, −1. Macro-F1 chỉ lấy trung bình ba lớp thật, dùng zero_division = 0. Báo cáo thêm Accuracy, Weighted-F1, Macro Precision, Macro Recall, Precision, Recall, F1, support từng lớp và số lượng, tỷ lệ invalid.

## 9. Lựa chọn và phân tích thống kê

Chỉ chọn khi đã có kết quả đầy đủ, đúng cấu trúc của cả ba ứng viên. So sánh lần lượt bằng số liệu **chưa làm tròn**, chỉ chuyển tiêu chí khi bằng nhau.

1. Macro-F1 generation cao nhất.
2. F1 Trung tính cao nhất.
3. Invalid rate thấp nhất.
4. Validation loss thấp nhất.
5. Global optimizer step sớm nhất.

Giữ kết quả cả ba epoch, nêu rõ adapter tốt nhất và adapter cuối. Không đổi thứ tự, prompt, seed hoặc số epoch sau khi xem điểm. Đối chiếu E1 trừ Zero-shot trước, E1 trừ Five-shot bổ sung. Ghép theo index và kiểm tra nhãn thật trùng khớp. Báo cáo cùng đúng, cùng sai, sai sang đúng, đúng sang sai, mọi thay đổi dự đoán và luồng lỗi của lớp Trung tính.

Kế thừa [phương pháp phân tích E0](../scripts/analyze_uit_vsfc_few_shot.py). Bootstrap ghép cặp 10.000 lần bằng PCG64 seed 42, mỗi lần lấy 1.583 index có hoàn lại, không phân tầng, dùng chung dãy cho hai phương pháp. Tính lại hiệu Macro-F1 với ba lớp cố định, lấy phân vị 2,5% và 97,5% bằng nội suy tuyến tính. McNemar exact hai phía dùng hai nhóm bất đồng đúng sai, chỉ kiểm định tỷ lệ đúng. Phân tích mang tính thăm dò do chọn adapter trên chính Validation. Bootstrap ứng viên đã chọn chưa phản ánh toàn bộ độ bất định của lựa chọn và khác biệt giữa seed.

## 10. Checkpoint và khôi phục

Giữ hai training checkpoint hợp lệ gần nhất, lưu mỗi 119 bước đã hoàn tất, gồm cả ranh giới epoch. Ba adapter ứng viên có vòng đời riêng, không xóa theo retention của checkpoint. Best adapter phục vụ suy luận gồm trọng số LoRA, cấu hình, mã băm và nguồn gốc. Không lặp lại trọng số nền Qwen. Adapter riêng không đủ để resume.

| Nhóm | Trạng thái phải lưu cho resume |
|---|---|
| Mô hình | LoRA weights và cấu hình, tên, thứ tự, shape và dtype của A/B |
| Tối ưu | AdamW state, scheduler state, LR, tổng bước, warmup và bộ đếm bước |
| Dữ liệu | Epoch, global_step, bước trong epoch, offset mẫu kế tiếp, số mẫu và đích đã xử lý, hoán vị, trạng thái sampler và generator DataLoader |
| Ngẫu nhiên | Python RNG, NumPy RNG, PyTorch CPU RNG và CUDA RNG |
| Tiến độ | Tổng loss và mẫu số, Validation loss, tình trạng xuất ứng viên, metric tốt nhất nếu đã có, trạng thái early stopping tắt |
| Truy vết | Cấu hình, research hash, dataset fingerprint, revision, phiên bản mã và thư viện, Run ID nguồn, phiên cha và SHA-256 checkpoint |

Chỉ lưu sau optimizer, scheduler và xóa gradient. Cờ tiến độ cuối epoch phải phân biệt đã cập nhật, đã tính loss và đã xuất adapter để xử lý đúng khi gián đoạn giữa các việc. Best generation metric còn trống đến 15.12. Không ghi đè lịch sử để bổ sung điểm về sau.

Đề xuất ghi thư mục tạm cùng ổ đĩa, flush, đồng bộ, đóng tệp, lập manifest SHA-256, đọc lại kiểm tra schema, kích thước và tensor. Đánh dấu hoàn tất, đổi tên thư mục rồi cập nhật con trỏ mới nhất bằng thay thế nguyên tử. Xác minh lại trước khi loại checkpoint cũ. Khi mất điện, bỏ qua bản dở dang và tìm bản hoàn tất gần nhất còn đúng checksum. Cần kiểm thử hành vi thực tế trên Windows.

Resume dùng Run ID mới liên kết với Run ID gốc và phiên trước, giữ nguyên research hash. So khớp cấu hình, fingerprint, revision, mã, thư viện, thứ tự tham số, trạng thái số học và dữ liệu trước khi tiếp tục. Từ chối trạng thái không tương thích. Dựng lại mô hình, adapter, optimizer và scheduler theo lịch gốc rồi nạp trạng thái, kiểm tra LR kế tiếp. Dựng sampler từ hoán vị đã lưu, phân biệt vị trí Dataset với index gốc vì có hai mẫu đã tách. Khôi phục RNG sau các thao tác khởi tạo có tiêu thụ ngẫu nhiên. Không lặp warmup hoặc tính lại lịch theo số bước còn lại.

Ở bước 119, offset kế tiếp là 1.904 trong hoán vị đánh số từ 0. Sau sự cố chỉ tái thực hiện phần chưa được bảo toàn kể từ checkpoint khôi phục. Đối chiếu chạy liên tục và chạy ngắt rồi resume trên CPU và GPU về dãy mẫu, LR, loss, gradient, adapter, moment và RNG. Khóa dung sai số học trước kiểm thử GPU, chưa cam kết đồng nhất từng bit.

## 11. Logging, thời gian và tài nguyên

Mỗi optimizer step ghi epoch, global_step, số mẫu, độ rộng lô, token thực, PAD và đích, loss theo cửa sổ, LR đã dùng và kế tiếp, chuẩn gradient trước và sau clip. Tổng hợp mỗi 25 step. Theo dõi Validation loss theo epoch và metrics sinh theo từng ứng viên. Đo RAM khả dụng, RSS, allocated và reserved hiện tại cùng đỉnh CUDA theo pha, CUDA free, VRAM toàn thiết bị và nhiệt độ. Ghi GPU thực trong resources và sự kiện kiểm định vì metadata E0 có `environment.gpu_name=null`. Không cộng allocated với reserved. Các cực trị lấy mẫu có thể bỏ sót đỉnh ngắn.

Dùng đồng hồ đơn điệu, đồng bộ CUDA ở hai đầu khoảng đo GPU. Tách kiểm định, nạp nền, chuẩn bị adapter, tạo DataLoader, training thuần, toàn vòng training, Validation loss, sinh, toàn vòng generation, chấm điểm, checkpoint và tổng thời gian. Tạo DataLoader trước vòng đo, ghi thời gian tạo riêng cho mọi pha. E0 Zero-shot từng tạo DataLoader trong thời gian toàn vòng, Five-shot tạo trước nên khi so tốc độ sinh ưu tiên tổng thời gian gọi generate đã đồng bộ. Tính mỗi lô một lần, kể cả lô đầu. Không cộng lại các khoảng nằm trong toàn vòng.

Throughput dùng tổng mẫu hoặc tổng từng loại token chia thời gian tương ứng. Token thực loại PAD, token giám sát loại −100, token sinh tính cả EOS đầu tiên. Phân biệt chi phí huấn luyện với suy luận. Kết quả và sự kiện thuộc `results/<experiment_id>/<run_id>/` và `logs/<experiment_id>/<run_id>/` ngoài Git, mỗi phiên có thư mục mới. Chỉ lưu thông tin cần truy vết, không ghi phản hồi gốc, bí mật hoặc đường dẫn cá nhân.

Kiểm tra RAM và VRAM ban đầu và ngay trước khi nạp. Không nạp nếu RAM khả dụng dưới 6 GiB hoặc VRAM khả dụng dưới 4.608 MiB. Đối chiếu riêng CUDA và NVML. [CSV 13.9](13_qwen_qlora_feasibility.csv) cho thấy F rộng 246 ở 2 × 1 có đỉnh reserved 4.624 MiB và ít nhất 420 MiB CUDA trống cuối bước. S ở 2 × 8 chỉ dài tối đa 178, đỉnh reserved 4.284 MiB. Ngưỡng trước nạp chỉ sàng lọc. Bắt buộc thử 2 × 8 rộng 246 với đủ AdamW state, kể cả lô dài ở cuối cửa sổ khi gradient đã tích lũy.

Trung bình bước 2–10 của S là 5,113661 giây. Ngoại suy 60,85 phút mỗi epoch và 182,56 phút cho ba epoch training thuần, chưa tính Validation, checkpoint, nhiệt độ và tải nền. Một adapter FP32 dự kiến 57,09 MiB tensor, cộng hai moment AdamW thành khoảng 171,28 MiB cho phần tensor chính của mỗi checkpoint. Chưa đo thời gian hoặc dung lượng sản phẩm E1 thực.

## 12. Chính sách lỗi, dừng và thay đổi thiết kế

- Tạm dừng khi sai cấu hình, dữ liệu, phạm vi gradient, nghi rò rỉ nhãn, thiếu tài nguyên, lỗi lưu, bất ổn phần cứng hoặc người dùng yêu cầu. Khi dừng có kế hoạch, chỉ lưu sau cửa sổ hoàn chỉnh còn an toàn.
- NaN hoặc Infinity ở loss, gradient hay chuẩn gradient buộc dừng trước cập nhật. Nếu adapter hoặc optimizer hỏng sau cập nhật, đánh dấu phiên lỗi, không công bố checkpoint mới. Không bỏ qua mẫu lỗi.
- Khi CUDA OOM, hủy cửa sổ dở dang, lưu thông tin pha và bộ nhớ, bảo toàn checkpoint hợp lệ. Kiểm tra tải nền, đồ thị và tensor bị giữ. Nếu lỗi lúc đánh giá, đánh dấu đánh giá chưa hoàn tất. Không tự đổi cấu hình.
- Phương án 1 × 16 vẫn dùng lô hiệu dụng 16 và độ dài 256. Chỉ chuyển khi có bằng chứng và phê duyệt riêng, tạo cấu hình hoạt động, research hash và run mới. Schema v1 hiện chỉ chấp nhận training 2 × 8. Mốc 192 trong metadata v1 là thông tin dự phòng lịch sử, không kích hoạt bằng E1 v1.
- Đổi thiết kế, seed, phương pháp, dữ liệu, lịch LR, tiêu chí hoặc mã ảnh hưởng thuật toán cần thực nghiệm mới. Chỉ resume cùng thiết kế khi đủ trạng thái theo mục 10. Smoke-test và pilot có định danh riêng, không dùng điểm hoặc adapter của chúng thay kết quả chính thức. Official run khởi tạo mới từ nền gốc.

## 13. Research hash và dấu vân tay dữ liệu

SHA-256 nghiên cứu E1 v1 là `47e880d682b81b75986bc427db21110c99cfa0b023154be844ccdd19f201812d`.

Từ JSON đã resolve qua schema, bỏ `experiment.experiment_id` và ba khóa `processed_dir`, `metadata_path`, `checksums_path` trong dataset. Giữ toàn bộ trường còn lại, gồm phiên bản giao thức, dữ liệu, fingerprint, tiền xử lý, prompt, chat template, hai revision, lượng tử hóa, LoRA, tối ưu, lịch, seed, sampler, loss, Validation, generation, parser, metrics, lựa chọn, so sánh và các chính sách checkpoint, giám sát đã khóa. Lịch dẫn xuất được tính từ đầu vào, không có bản sao độc lập trong JSON.

Dùng JSON UTF-8 sắp khóa, giữ nguyên Unicode và thứ tự mảng, không khoảng trắng thừa, không thêm dòng cuối vào chuỗi băm. Dùng quy ước Python 3.12 với `sort_keys=True`, `ensure_ascii=False`, `separators=(",", ":")`, `allow_nan=False`. Từ chối khóa lặp, NaN, Infinity, ép kiểu ngầm và boolean thay số. Cùng giá trị float như 1e-4 và 0.0001 có cùng biểu diễn sau đọc. Giữ phân biệt số nguyên với số thực theo schema. Mã băm này khác SHA-256 trên byte của tệp JSON trình bày.

Run ID, timestamp, tên máy, đường dẫn lưu trữ, Git commit, số đo thực tế và quan hệ resume nằm ngoài cấu hình nghiên cứu. Không tạo fingerprint resume giả định. Kiểm tra tương thích khi nạp checkpoint là công việc riêng ở 15.6–15.9.

`dataset_fingerprint` là SHA-256 trên byte của `checksums.sha256` hiện có, bằng `dcb0ab218b0778dd2f5e6f80329ebd74f384da0c1711e42f799f861d3c34ac25`. Danh mục chứa sáu mục, trong đó SHA-256 của `metadata.json` là `0f4f5c962e5b27c1a19fbc0c9ca9fc9368f54f5bbcb662a3bff5ba83588c5024`. Đã đối chiếu metadata và danh mục ở 15.2. Chưa đọc lại Parquet hoặc xác thực byte của năm bảng ở bước này. Khi được phép phải kiểm tra payload và hợp đồng từng mẫu trước training.

Có thể kiểm tra riêng cấu hình từ thư mục gốc bằng `.\.venv\Scripts\python.exe -B -m unittest tests.test_e1_config -v`. Hàm `load_e1()` kiểm tra hợp đồng JSON. Đối chiếu với metadata trên ổ đĩa dùng riêng `validate_metadata()` và kiểm tra mã băm danh mục.

## 14. Hai mươi điều kiện nghiệm thu kỹ thuật

Bảng ghi yêu cầu và mốc thu thập bằng chứng. Việc phê duyệt tiêu chí không xác nhận một run đã đạt. Tại 15.2 mới có bằng chứng về cấu hình, kiểm thử tĩnh và metadata. Các điều kiện phụ thuộc thực thi E1 còn chờ kiểm chứng.

| Mã | Điều kiện | Mốc kiểm chứng |
|---|---|---|
| E1-AC01 | Phê duyệt cấu hình, khóa research hash và đối chiếu lại trước official run | 15.2 và 15.10 |
| E1-AC02 | Mô hình và tokenizer thực tế đúng revision | 15.3, 15.8 |
| E1-AC03 | Processed v1 đúng fingerprint, schema và quy mô | 15.7, 15.10 |
| E1-AC04 | Mỗi epoch đủ 11.424 mẫu, đúng phân bố lớp | 15.7, 15.11 |
| E1-AC05 | Validation đủ 1.583 mẫu, không truy cập bản ghi Test | 15.5–15.12 |
| E1-AC06 | Completion-only Loss có 45.696 đích mỗi epoch | 15.7, 15.11 |
| E1-AC07 | Mask chính xác prompt, PAD và newline sau EOS | 15.4–15.8 |
| E1-AC08 | NF4 double quantization BF16, đúng GPU và không offload | 15.8, 15.11 |
| E1-AC09 | Đúng 252 projection và 504 tensor LoRA | 15.8, 15.11 |
| E1-AC10 | Đúng 14.966.784 tham số được phép học, nền đóng băng | 15.8, 15.11 |
| E1-AC11 | Tích lũy, clipping, optimizer và scheduler đúng thứ tự | 15.7–15.11 |
| E1-AC12 | Không có NaN hoặc Infinity chưa xử lý trong loss, gradient và checkpoint | 15.7–15.11 |
| E1-AC13 | Kiểm chứng tổ hợp 2 × 8 rộng 246 khi đủ AdamW state, nếu thiếu bộ nhớ phải có phương án dự phòng được duyệt và kiểm chứng | 15.8–15.10 |
| E1-AC14 | Checkpoint có SHA-256, ghi an toàn và phục hồi được | 15.6–15.9 |
| E1-AC15 | So sánh liên tục với resume đạt tiêu chí khóa trước | 15.9 |
| E1-AC16 | Generation Validation không chứa nhãn tham chiếu | 15.5, 15.7, 15.12 |
| E1-AC17 | Generation và parser tương thích Zero-shot | 15.5, 15.8, 15.12 |
| E1-AC18 | Chọn best adapter bằng Macro-F1 chưa làm tròn và đủ quy tắc phân xử | 15.12 |
| E1-AC19 | Báo cáo đủ chất lượng, tài nguyên, thời gian và giới hạn | 15.13–15.15 |
| E1-AC20 | Bảo toàn E0, dữ liệu, nền, nhật ký và phạm vi Git | Xuyên suốt đến 15.15 |

## 15. Lộ trình đã duyệt và giới hạn

| Bước | Sản phẩm và phạm vi |
|---|---|
| 15.1 | Thiết kế E1 trong hội thoại, đã nghiệm thu |
| 15.2 | Khóa cấu hình, giao thức và kiểm thử CPU riêng, phạm vi hiện tại |
| 15.3 | Bộ nạp mô hình và LoRA, kiểm tra bằng mô phỏng trước GPU |
| 15.4 | Vòng lặp, sampler và giao diện trạng thái checkpoint |
| 15.5 | Hai luồng Validation và phép thử chống rò rỉ |
| 15.6 | Ghi checkpoint và khôi phục có kiểm tra tính toàn vẹn |
| 15.7 | Tích hợp CPU, trường hợp biên, lỗi và hồi quy E0 |
| 15.8 | Smoke-test GPU gồm lô 246 và đo dư địa |
| 15.9 | Đối chiếu liên tục với gián đoạn và resume |
| 15.10 | Kiểm định trước training, khóa mã, điều kiện tài nguyên và khả năng phục hồi |
| 15.11 | Huấn luyện chính thức, lưu loss và ba adapter cuối epoch |
| 15.12 | Đánh giá ba adapter, chọn và xác minh best adapter |
| 15.13 | Phân tích quá trình học, gradient, tài nguyên và thời gian |
| 15.14 | So sánh ghép cặp E1 với cả hai E0 |
| 15.15 | Tổng kết E1, giới hạn và quyết định nghiên cứu tiếp theo |

Kiểm thử đơn vị đi cùng từng module. Chỉ một seed, một mô hình, một GPU và 73 mẫu Trung tính trên Validation giới hạn khả năng khái quát. Không chọn seed theo điểm. Nếu mở rộng nhiều seed, cần đăng ký trước và báo cáo toàn bộ kết quả. Không diễn giải kết quả Validation như đánh giá cuối trên Test. Chất lượng thấp hơn E0 vẫn là kết quả nghiên cứu có giá trị nếu giao thức được tuân thủ.
