# Giao thức E0 — Phân loại cảm xúc UIT-VSFC với Qwen2.5-3B-Instruct NF4

Ngày 19/12/2026 · Bước 14.1–14.2 · Mã nguồn nền `b3d65da5`

**Trạng thái.** Đã chuẩn bị Zero-shot và kiểm định đầu vào trên CPU. Chưa sinh dự đoán Validation, chưa có điểm E0. Few-shot mới ở mức kế hoạch.

## 1. Mục tiêu

Thiết lập mốc đối chiếu cho các thực nghiệm thích nghi tham số về sau. Đo khả năng phân loại phản hồi sinh viên bằng chỉ dẫn tiếng Việt với checkpoint Instruct nguyên bản, chưa tinh chỉnh cho UIT-VSFC. Không gắn hoặc hợp nhất adapter, không cập nhật trọng số.

## 2. Câu hỏi nghiên cứu

- Mô hình Zero-shot đạt Macro-F1 nào trên Validation? Lớp trung tính thường bị nhầm với lớp nào?
- Bao nhiêu đầu ra không khớp chính xác định dạng nhãn sau chuẩn hóa?
- Với cùng cách đệm và sinh, độ trễ, thông lượng và đỉnh bộ nhớ là bao nhiêu?
- Trong nghiên cứu sau, thêm năm ví dụ Train thay đổi các chỉ số trên như thế nào?

## 3. Dữ liệu

Nguồn `uitnlp/vietnamese_students_feedback`, revision Parquet `2d76906157232f87e9883fa37ebfc91ffdee1f83`, bản xử lý v1. Trường gốc là `sentence`, nội dung đưa vào khuôn là `sentence_model`, nhãn là `sentiment`. Ánh xạ cố định theo thứ tự 0 Tiêu cực, 1 Trung tính, 2 Tích cực. Không dùng topic.

## 4. Phân chia và vai trò

| Tập | Số mẫu | Vai trò |
| --- | ---: | --- |
| Train | 11.426 gốc, 11.424 sau xử lý | Nguồn ví dụ dự kiến cho Few-shot và dữ liệu huấn luyện ở giai đoạn sau |
| Validation | 1.583 | Phát triển và đánh giá giao thức trên toàn tập theo thứ tự gốc |
| Test | 3.166 theo metadata | Dành riêng cho đánh giá cuối |

Pipeline Zero-shot chỉ mở metadata, danh mục checksum và hai bảng Validation của v1. Bảng token và bảng nhãn dùng cùng dãy original_index từ 0 đến 1.582. Nhãn nằm ngoài đầu vào mô hình. Không cân bằng lại lớp hay loại bỏ câu dài.

## 5. Bảo toàn Test

Cấu hình hiện tại chỉ chấp nhận Validation. Không dùng Test để chọn chỉ dẫn, ví dụ, siêu tham số, ngưỡng xử lý hay phương pháp. Chỉ lập lần đánh giá Test cuối sau khi khóa giao thức nghiên cứu. Không sử dụng CLI hiện tại để đổi tập.

## 6. Mô hình và tokenizer

Dùng `Qwen/Qwen2.5-3B-Instruct` cho cả mô hình và tokenizer ở revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`. Nạp ngoại tuyến từ `.cache/huggingface/hub`, chỉ safetensors, tắt mã từ xa và Hub kernels. Không dùng lại adapter của giai đoạn 13. Kiểm định CPU đọc JSON snapshot và tokenizer cục bộ, không mở trọng số. Khi chạy GPU phải xác nhận 36 block, 252 Linear4bit và vị trí tham số, buffer trên cuda:0.

## 7. Lượng tử hóa

Dùng bitsandbytes NF4 4-bit với double quantization, tính toán BF16, không chuyển lớp sang CPU hoặc đĩa. BF16 ở đây là kiểu tính toán của lớp lượng tử hóa. Baseline lưu toàn bộ trọng số BF16 sẽ là một điều kiện thực nghiệm khác, cần đo riêng. Xem [kiểm định mô hình](13_qwen_nf4_loading.md).

## 8. Thiết kế Zero-shot

Dùng trực tiếp input_ids Validation, không thêm ví dụ, ID hay đáp án. Giữ nguyên prompt bước 10.4.6 trong [Notebook 01](../notebooks/01_uit_vsfc_analysis.ipynb), [Notebook 02](../notebooks/02_uit_vsfc_preprocessing.ipynb) và metadata.

**Thông điệp hệ thống**

```text
Bạn là hệ thống phân loại cảm xúc tiếng Việt.
```

**Thông điệp người dùng**

```text
Hãy phân loại cảm xúc của phản hồi sau thành
một trong ba nhãn: Tiêu cực, Trung tính, Tích cực.
Chỉ trả về tên nhãn.

Phản hồi: {sentence}
```

Đối chiếu toàn văn giải mã từng prompt với khuôn chat chứa đúng hai thông điệp và tiền tố assistant. Chỉ mã hóa lại bốn mẫu đại diện bằng add_generation_prompt=True. Dừng khi phát hiện sai khác. Không tự cắt chuỗi.

Dùng [GenerationCollator](../src/data/collators.py) đệm trái động. Lô 4 dựa trên [kiểm thử 13.6](13_qwen_nf4_inference.md), không áp dụng tích lũy gradient 2 × 8. Giữ thứ tự, không bỏ lô cuối, không có worker phụ. Giới hạn đầu vào 256 và ngân sách sinh thêm 16 token độc lập. Một prompt đủ 256 token vẫn được phép sinh thêm 16 token.

Sinh greedy trong eval và inference_mode, do_sample=False, một beam, một chuỗi trả về, use_cache=True. Giữ repetition_penalty=1,05 của snapshot, vô hiệu hóa temperature, top_p và top_k. Kiểm tra cấu hình hợp nhất trước khi sinh. Không ép từ vựng về ba nhãn.

## 9. Kế hoạch Few-shot

Dự kiến lấy đúng năm ví dụ khác nhau từ Train processed v1, tách biệt với câu cần phân loại. Trước khi chạy cần chốt cách chọn, seed, thứ tự, cách trình bày và giới hạn ngữ cảnh. Ghi lại original_index cùng mã băm cấu hình riêng. Không chọn ví dụ từ Validation hay Test. Chưa chọn câu hoặc triển khai Few-shot.

## 10. Xử lý đầu ra

[Module generation](../src/evaluation/generation.py) xác minh tiền tố và cắt theo chiều rộng chung của input_ids sau đệm. Giữ đến hết EOS đầu tiên trong [151645, 151643]. PAD 151643 cũng là EOS hợp lệ. Chỉ loại PAD sau EOS. Đếm cả EOS đầu tiên trong số token sinh. Không có EOS khi đủ 16 token thì ghi max_new_tokens. Không có token nào thì ghi empty. Dừng sớm sai cấu trúc hoặc có token khác PAD sau EOS làm lần chạy thất bại.

Giải mã với skip_special_tokens=True và lưu nguyên chuỗi trước parsing. [Bộ phân loại](../src/evaluation/classification.py) chuẩn hóa NFC, strip, casefold và khớp toàn chuỗi. Chỉ sinh EOS, văn bản rỗng, thêm dấu câu hoặc giải thích không khớp nhận −1. Không sửa nhãn, không loại dòng. Ghép nhãn thật theo original_index sau khi đã có dự đoán.

## 11. Đánh giá

**Macro-F1** là trung bình F1 của ba lớp 0, 1, 2, mỗi lớp có trọng số bằng nhau. Báo cáo Accuracy, Macro Precision, Macro Recall, Weighted-F1, Precision, Recall, F1 và support từng lớp, số và tỷ lệ không hợp lệ. Ma trận 3 × 4 có hàng là lớp thật 0, 1, 2 và cột là dự đoán 0, 1, 2, −1. Dự đoán −1 vẫn thuộc mẫu số và làm giảm recall của lớp thật. Không tính −1 như lớp thứ tư trong Macro-F1.

## 12. Hiệu năng

Đo riêng nạp mô hình, toàn vòng đánh giá và tổng thời gian generate. Đồng bộ CUDA hai đầu khoảng đo. Thời gian generate bao gồm lô đầu, loại chuyển đầu vào, decode, ghi tệp và nạp mô hình. Mẫu/s, token vào không đệm/s và token sinh/s dùng tổng thời gian generate. Độ trễ lưu theo lô, không cộng lặp cùng giá trị trên từng dòng. [resources.py](../src/utils/resources.py) ghi RAM khả dụng và RSS đầu/cuối, CUDA allocated và reserved hiện tại cùng đỉnh từng pha. Đây là số của bộ cấp phát PyTorch, không phải đỉnh toàn thiết bị.

## 13. Lưu kết quả

[Script](../scripts/evaluate_uit_vsfc_zero_shot.py) mặc định dry-run. Chỉ chọn một chế độ.

| Chế độ | Phạm vi | Cách nhận diện |
| --- | --- | --- |
| `--dry-run` | Kiểm tra toàn bộ đầu vào trên CPU và quyền truy cập thư mục | Không tạo run hoặc ghi dự đoán |
| `--smoke-test` | Dự kiến thử 7 mẫu đầu để có lô 4 và lô 3 | group=smoke, official=false |
| `--run` | Dự kiến đánh giá đủ 1.583 mẫu | group=E0, official=true khi đủ dữ liệu |

[ExperimentRun](../src/utils/experiment.py) tạo run_id riêng, không ghi đè. Trong `results/<experiment_id>/<run_id>/` lưu config.json, metadata.json, resources.json, predictions.jsonl, confusion_matrix.csv, class_metrics.csv và metrics.json. Sự kiện nằm trong `logs/<experiment_id>/<run_id>/events.jsonl`. Mỗi bản ghi dự đoán gồm original_index, ID và tên hai nhãn, completion gốc, số token vào và ra, lý do dừng, tính hợp lệ, chỉ số lô từ 0 và thời gian lô tính bằng giây. Không lưu prompt hay câu gốc.

Chỉ sử dụng kết quả chính thức khi metadata ghi completed, group E0, metrics có official=true và đủ 1.583 bản ghi đúng cấu trúc, mỗi original_index đúng một lần. Khi có ngoại lệ trong run, ghi failed và loại lỗi, không lưu traceback. Loại khỏi báo cáo các run failed hoặc còn running, kể cả khi đã có một phần tệp.

## 14. Tái lập và kiểm định CPU

[Cấu hình JSON](../configs/experiments/e0_uit_vsfc_qwen3b_zero_shot_nf4.json) và [schema E0](../src/e0_config.py) tách riêng khỏi cấu hình smoke CPU. Seed và data seed 42. Không bảo đảm kết quả bitwise giữa phần cứng hoặc phiên bản khác nhau. Lưu trạng thái Git, phiên bản thư viện, GPU và dấu vân tay dữ liệu cùng run. Lệnh kiểm định từ gốc dự án trong PowerShell được dùng dưới đây.

```powershell
$env:PYTHONHASHSEED = "42"
.\.venv\Scripts\python.exe -B scripts/evaluate_uit_vsfc_zero_shot.py --dry-run
```

SHA-256 nghiên cứu tính trên JSON UTF-8 đã resolve, sắp khóa, không khoảng trắng thừa, bỏ experiment_id và ba trường đường dẫn dữ liệu. Không chứa run_id hoặc thời gian. Mã băm đầu vào được ghi riêng trong sự kiện validated và resources.json.

| Thành phần | SHA-256 |
| --- | --- |
| Cấu hình E0 | `a84d8f08b43187703b674e5fbf8d9baa5c72df143fb92f1e5d06629264081d7e` |
| Prompt v1 | `67f0f4f4474d28cb96ef99cf7115a7ae4a7ab43564862a27606d89f6ee8b721b` |
| Chat template | `cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f` |
| metadata.json | `0f4f5c962e5b27c1a19fbc0c9ca9fc9368f54f5bbcb662a3bff5ba83588c5024` |
| qwen2_5_3b_instruct/validation.parquet | `90eaaa3676848f79d1673d904539c39c228a08eaf556649da8606449dbc1ddfd` |
| text/validation.parquet | `1a87d0cd7bb277683b475019dc1885ff7e4addbaff819c964c567ee313edc80b` |

Kiểm định CPU đạt 1.583 mẫu, 396 lô, lô cuối 3 mẫu, 127.560 token thực, 144.278 vị trí sau đệm, 16.718 PAD, dài nhất 232 token. Bốn original_index 0, 791, 1066 và 1582 có token khớp hoàn toàn. Không tạo kết quả đánh giá.

## 15. So sánh công bằng

Giữ cố định tập, thứ tự, ánh xạ lớp, tokenizer, revision, cách đo, ngân sách sinh, parser và mẫu số khi so sánh. Chỉ thay yếu tố nghiên cứu đã định trước và ghi lại khác biệt, đặc biệt độ dài prompt Few-shot, độ chính xác số và adapter. Không chọn lại prompt sau khi xem dự đoán trong cùng giao thức. Báo cáo riêng chất lượng, tốc độ và bộ nhớ.

## 16. Giới hạn

Dry-run kiểm tra dữ liệu và đường đi trên CPU. Các kiểm thử mô phỏng kiểm tra định dạng và lưu trữ. Chưa kiểm chứng đường chạy GPU E0, độ trễ, VRAM, tỷ lệ hợp lệ hoặc chất lượng trên Validation. Kết quả 15 câu thủ công và thử huấn luyện giai đoạn 13 không được dùng làm điểm E0. Chưa triển khai bước 14.3.
