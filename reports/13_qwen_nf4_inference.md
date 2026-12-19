# Bước 13.6 — Suy luận tiếng Việt với Qwen2.5-3B-Instruct NF4

Ngày 19/12/2026 · Mã nguồn nền `6e5af972` · [Script thực nghiệm](../scripts/smoke_qwen_nf4_inference.py)

## 1. Mục tiêu

Kiểm tra đường đi từ phản hồi tiếng Việt qua chat template, sinh tự do, tách câu trả lời và phân loại đến đo hiệu năng trên GPU. So sánh suy luận từng câu với đệm trái theo lô. Đây là kiểm thử kỹ thuật trước E0.

## 2. Môi trường thực nghiệm

Windows 64-bit, Python 3.12.10 trong `.venv`, NumPy 2.5.5, PyTorch 2.10.0+cu128, Transformers 5.27.1, bitsandbytes 0.51.0. Máy có RAM 15,73 GiB và RTX 4050 Laptop GPU 6 GiB. Số liệu ngoài tiến trình lấy bằng psutil và nvidia-smi.

| Mốc | RAM khả dụng (MiB) | VRAM trống / tổng (MiB) | Tải GPU | Nhiệt độ |
| --- | ---: | ---: | ---: | ---: |
| Trước thử | 5269,36 | 5.920 / 6.141 | 0% | 32,93 °C |
| Sau khi tiến trình thoát | 5745,16 | 5.920 / 6.141 | 0% | 37,63 °C |

## 3. Cấu hình mô hình

Nạp một lần từ `.cache/huggingface/hub` với `Qwen/Qwen2.5-3B-Instruct` và tokenizer cùng revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`. Giữ [cấu hình bước 13.5](13_qwen_nf4_loading.md), chỉ dùng safetensors cục bộ, tắt Hub kernels và nạp bất đồng bộ, không cho phép mã từ xa. Kiểm tra thực tế xác nhận 36 block, 252 Linear4bit NF4 với double quantization và tính toán BF16. Toàn bộ tham số và buffer ở CUDA 0, không offload. Dùng `model.eval()` và `torch.inference_mode()`.

## 4. Phương pháp suy luận

Giữ nguyên hai thông điệp trong [Notebook 02](../notebooks/02_uit_vsfc_preprocessing.ipynb). Chỉ thay trường `{sentence}` bằng nguyên văn câu kiểm thử. Không đưa ID, nhãn tham chiếu hay ví dụ vào hội thoại.

**System**

```text
Bạn là hệ thống phân loại cảm xúc tiếng Việt.
```

**User**

```text
Hãy phân loại cảm xúc của phản hồi sau thành
một trong ba nhãn: Tiêu cực, Trung tính, Tích cực.
Chỉ trả về tên nhãn.

Phản hồi: {sentence}
```

Gọi chat template một lần với `tokenize=True`, `add_generation_prompt=True`. Prompt dài 77–81 token, đủ chỗ sinh thêm 16 token trong giới hạn 256, không cắt ngắn. [GenerationCollator](../src/data/collators.py) đệm trái và tạo attention mask.

Cấu hình đã kiểm tra sau khi hợp nhất mặc định là greedy với `do_sample=False`, `num_beams=1`, `num_return_sequences=1`, `max_new_tokens=16`, `use_cache=True`. Đặt temperature, top_p, top_k về None cho lời gọi, giữ repetition_penalty 1,05 của mô hình. PAD là 151643, EOS gồm 151645 và 151643. Không ràng buộc từ vựng.

Cắt tiền tố theo chiều rộng input_ids đã đệm của cả lô. Giữ đến hết EOS đầu tiên và bỏ PAD phía sau. Decode với `skip_special_tokens=True`. [Bộ phân loại](../src/evaluation/classification.py) đối chiếu toàn chuỗi sau chuẩn hóa NFC, bỏ khoảng trắng hai đầu và chuẩn hóa hoa thường. Chuỗi không khớp nhận −1 và vẫn được tính vào đánh giá.

## 5. Bộ câu kiểm thử

15 câu tự xây dựng, theo thứ tự cố định. Mỗi lớp có bốn câu mang nhãn kỳ vọng. M01–M03 có cảm xúc hỗn hợp và không có nhãn tham chiếu. Không đọc các tập UIT-VSFC trong tiến trình suy luận. Khởi động một lần riêng với “Buổi thực hành hôm nay giúp em hiểu rõ lý thuyết.”, ngoài thống kê chính.

## 6. Kết quả chi tiết

Hai cỡ lô cho cùng văn bản đã decode và cùng ID. Cột vào loại trừ PAD, cột ra tính cả EOS. Thời gian từng câu đo khi chạy lô 1.

| ID | Phản hồi | Kỳ vọng | Đầu ra gốc | ID dự đoán | Vào | Ra | Dừng | Generate (ms) |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- | ---: |
| P01 | Thầy giảng bài rất dễ hiểu và nhiệt tình. | 2 | Tích cực | 2 | 77 | 4 | EOS | 260,21 |
| P02 | Cô luôn sẵn sàng giải đáp thắc mắc của sinh viên. | 2 | Tích cực | 2 | 79 | 4 | EOS | 263,12 |
| P03 | Nội dung môn học rất bổ ích và có tính ứng dụng cao. | 2 | Tích cực | 2 | 81 | 4 | EOS | 258,41 |
| P04 | Em rất hài lòng với phương pháp giảng dạy của giảng viên. | 2 | Tích cực | 2 | 79 | 4 | EOS | 260,29 |
| N01 | Thầy giảng quá nhanh khiến em không hiểu bài. | 0 | Tiêu cực | 0 | 79 | 4 | EOS | 248,76 |
| N02 | Phòng học quá nóng và thiết bị thường xuyên bị hỏng. | 0 | Tiêu cực | 0 | 78 | 4 | EOS | 256,26 |
| N03 | Nội dung bài giảng rất nhàm chán và khó tiếp thu. | 0 | Tiêu cực | 0 | 80 | 4 | EOS | 234,95 |
| N04 | Em không hài lòng với cách đánh giá điểm của môn học. | 0 | Tiêu cực | 0 | 79 | 4 | EOS | 247,49 |
| U01 | Môn học được tổ chức vào sáng thứ hai. | 1 | Trung tính | 1 | 77 | 4 | EOS | 240,12 |
| U02 | Lớp học có 45 sinh viên. | 1 | Trung tính | 1 | 77 | 4 | EOS | 255,84 |
| U03 | Giáo trình gồm 8 chương và 2 phần phụ lục. | 1 | Trung tính | 1 | 80 | 4 | EOS | 248,48 |
| U04 | Sinh viên nộp bài tập thông qua hệ thống trực tuyến. | 1 | Trung tính | 1 | 79 | 4 | EOS | 286,52 |
| M01 | Thầy giảng rất hay nhưng giao quá nhiều bài tập. | — | Tiêu cực | 0 | 79 | 4 | EOS | 250,61 |
| M02 | Phòng học sạch sẽ nhưng máy chiếu thường xuyên gặp sự cố. | — | Trung tính | 1 | 79 | 4 | EOS | 237,20 |
| M03 | Cô rất nhiệt tình, tuy nhiên cách truyền đạt đôi lúc khó hiểu. | — | Tích cực | 2 | 81 | 4 | EOS | 240,14 |

Mọi câu kết thúc bằng 151645. Không câu nào chạm giới hạn 16 token.

## 7. Chỉ số đánh giá

Chỉ dùng 12 câu có nhãn cho các chỉ số có giám sát. Tỷ lệ tuân thủ định dạng dùng cả 15 câu.

| Chỉ số | Lô 1 | Lô 4 |
| --- | ---: | ---: |
| Số đúng | 12/12 | 12/12 |
| Accuracy | 1,000 | 1,000 |
| Macro Precision | 1,000 | 1,000 |
| Macro Recall | 1,000 | 1,000 |
| **Macro-F1** | **1,000** | **1,000** |
| Weighted-F1 | 1,000 | 1,000 |
| Không hợp lệ | 0/12 (0%) | 0/12 (0%) |
| Tuân thủ định dạng | 15/15 (100%) | 15/15 (100%) |

| Lớp | Precision | Recall | F1 | Support mỗi kịch bản |
| --- | ---: | ---: | ---: | ---: |
| 0 · Tiêu cực | 1,000 | 1,000 | 1,000 | 4 |
| 1 · Trung tính | 1,000 | 1,000 | 1,000 | 4 |
| 2 · Tích cực | 1,000 | 1,000 | 1,000 | 4 |

## 8. Ma trận nhầm lẫn

Hàng là nhãn kỳ vọng, cột là dự đoán. Cùng một ma trận cho mỗi cỡ lô, không cộng gộp hai lần chạy.

| Kỳ vọng | 0 | 1 | 2 | −1 |
| --- | ---: | ---: | ---: | ---: |
| 0 · Tiêu cực | 4 | 0 | 0 | 0 |
| 1 · Trung tính | 0 | 4 | 0 | 0 |
| 2 · Tích cực | 0 | 0 | 4 | 0 |

## 9. Phản hồi hỗn hợp

- **M01 · Tiêu cực.** Nhãn phù hợp với lời phàn nàn về lượng bài tập, dù người viết khen cách giảng.
- **M02 · Trung tính.** Câu vừa khen vệ sinh vừa nêu sự cố máy chiếu. Một nhãn trung tính không thể hiện riêng hai đánh giá trái chiều.
- **M03 · Tích cực.** Nhãn phù hợp với lời khen sự nhiệt tình, dù người viết cũng nêu khó khăn khi tiếp thu.

Ba đầu ra minh họa giới hạn của phân loại một nhãn. Không có căn cứ chấm đúng sai hay suy ra quy tắc mô hình ưu tiên vế trước hoặc sau.

## 10. So sánh cỡ lô

Giữ thứ tự 15 câu. Bốn lô có kích thước 4, 4, 4, 3 và chiều rộng lần lượt 81, 80, 80, 81. Thời gian generate tương ứng 333,07 / 294,84 / 283,68 / 272,32 ms. Cả 15 cặp khớp về ID đầu vào trước đệm, ID sinh mới, văn bản và nhãn. Không có sai khác cần điều tra trong lần này.

## 11. Tài nguyên và tốc độ

Nạp chung mất 7,813 giây. Warm-up mất 0,985 giây cho generate. Đồng bộ CUDA trước và sau từng generate. Tốc độ chỉ dùng tổng thời gian generate, loại trừ nạp, warm-up, mã hóa, đệm, chuyển đầu vào, decode, chấm điểm và lượt chạy lại. Tính cả EOS đầu tiên trong throughput, loại PAD sau EOS.

| Đại lượng | Lô 1 | Lô 4 |
| --- | ---: | ---: |
| Tổng generate (giây) | 3,788403 | 1,183911 |
| Trung bình phân bổ (ms/mẫu) | 252,56 | 78,93 |
| Trung vị độ trễ (ms) | 250,61 | — |
| P95 độ trễ (ms) | 270,14 | — |
| Mẫu/giây | 3,959 | 12,670 |
| Token sinh/giây | 15,838 | 50,679 |
| Token vào thực | 1.184 | 1.184 |
| Token sinh thực | 60 | 60 |
| CUDA allocated cuối (MiB) | 1.978,45 | 1.978,45 |
| CUDA reserved cuối (MiB) | 2.038 | 2.090 |
| Đỉnh CUDA allocated (MiB) | 1.991,75 | 2.056,04 |
| Đỉnh CUDA reserved (MiB) | 2.038 | 2.090 |
| VRAM trống theo CUDA cuối (MiB) | 3.014 | 2.960 |
| RAM khả dụng cuối (MiB) | 4.085,13 | 4.045,54 |
| RSS cuối (MiB) | 1.728,20 | 1.776,54 |

[measure_phase](../src/utils/resources.py) đặt lại đỉnh trước mỗi kịch bản. Đỉnh phản ánh bộ cấp phát PyTorch trong cả kịch bản, bao gồm mô hình đã nạp. Không đo liên tục đỉnh VRAM toàn thiết bị. RAM và RSS là ảnh chụp cuối kỳ. Không xảy ra CUDA OOM.

Lô 4 đạt thông lượng khoảng 3,20 lần lô 1 với đỉnh allocated tăng 64,29 MiB. Thời gian phân bổ 78,93 ms là tổng chia 15, không đại diện cho thời gian chờ của một yêu cầu trong lô. P95 dùng nội suy tuyến tính của NumPy trên 15 lần sinh đơn.

## 12. Khả năng tái lập

Chạy từ gốc dự án bằng PowerShell trong môi trường đã có cache.

```powershell
$env:PYTHONHASHSEED = "42"
.\.venv\Scripts\python.exe -B -u scripts/smoke_qwen_nf4_inference.py
```

Seed 42 cho Python, NumPy, PyTorch CPU và CUDA. Không ép thuật toán xác định. Script in JSON theo giai đoạn. Sau lô 1, chạy lại P01, N01, U01 riêng từng câu trong cùng tiến trình. Cả ba khớp tuyệt đối về ID đầu vào, ID sinh mới, văn bản và nhãn.

| Câu | ID sinh mới gồm EOS | Nhãn |
| --- | --- | ---: |
| P01 | 51, 125531, 129541, 151645 | 2 |
| N01 | 45351, 124634, 129541, 151645 | 0 |
| U01 | 1282, 2185, 128439, 151645 | 1 |

Kiểm thử hồi quy CPU tách biệt đạt 79/79 trong 14,138 giây theo unittest. Chỉ các kiểm thử cũ được phép đọc dữ liệu đã xử lý theo thiết kế.

## 13. Hạn chế

Mẫu thủ công nhỏ, cân bằng và có nhiều tín hiệu rõ ràng. Bốn câu trung tính chưa đủ để đánh giá lớp này trên phản hồi thực. Mọi đầu ra dài bằng nhau nên chưa quan sát PAD sau EOS trong một lô sinh có độ dài khác nhau. Chỉ đo một phiên, lô 4 chạy sau lô 1 và dùng chung cache bộ cấp phát. Chưa kiểm chứng độ ổn định qua tiến trình hoặc phần cứng khác.

## 14. Kết luận

Hoàn thành kiểm thử kỹ thuật 13.6. Mô hình sinh đúng định dạng trên cả 15 câu và khớp 12 nhãn kỳ vọng ở cả hai cỡ lô. Kết quả không phải E0 chính thức và không ước lượng hiệu quả trên UIT-VSFC. Chưa huấn luyện hay triển khai bước 13.7.
