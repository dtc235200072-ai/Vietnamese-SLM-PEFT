# Baseline E0 Zero-shot trên UIT-VSFC Validation

**Ngày 20/12/2026 · Bước 14.3.4 · Qwen2.5-3B-Instruct NF4**

Trên 1.583 phản hồi Validation, mô hình phân loại đúng 1.308 mẫu, đạt **Macro-F1 70,7954%** và **Accuracy 82,6279%**. Hai kết quả cần phân biệt khi đánh giá các mô hình tiếp theo là tỷ lệ bỏ sót cao ở lớp Trung tính (40/73) và số lỗi lớn theo hướng Tiêu cực → Tích cực (171/275 lỗi).

## 1. Mục tiêu thực nghiệm

Đo khả năng phân loại cảm xúc của mô hình nền khi chỉ nhận chỉ dẫn tiếng Việt và một phản hồi sinh viên. Phân tích tập trung vào mức chính xác của từng lớp, sự khác biệt giữa phân bố dự đoán và nhãn tham chiếu, cùng chi phí suy luận trên một GPU. Kết quả dùng làm mốc so sánh cho các thực nghiệm có cùng điều kiện đánh giá.

## 2. Giao thức và cấu hình đánh giá

Áp dụng [giao thức E0](14_e0_experimental_protocol.md) và [cấu hình đã phê duyệt](../configs/experiments/e0_uit_vsfc_qwen3b_zero_shot_nf4.json). [Chương trình đánh giá](../scripts/evaluate_uit_vsfc_zero_shot.py) chạy ngoại tuyến với `--run`. Mô hình ở chế độ đánh giá, dùng `torch.inference_mode()`, không gắn adapter, không cập nhật trọng số và không có ví dụ minh họa trong prompt.

| Thành phần | Giá trị |
| --- | --- |
| Mô hình và tokenizer | `Qwen/Qwen2.5-3B-Instruct`, revision `aa8e72537993ba99e69dfaafa59ed015b17504d1` |
| Lượng tử hóa | NF4 4-bit, lượng tử hóa kép, tính toán BF16, toàn bộ trên `cuda:0` |
| Thứ tự và đệm | Seed và data seed 42, không xáo trộn, lô 4, đệm trái động, giữ lô cuối |
| Giới hạn | Tối đa 256 token đầu vào và 16 token sinh riêng |
| Sinh | Greedy, một beam, một chuỗi, không lấy mẫu, repetition penalty 1,05, dùng bộ nhớ đệm KV |
| Token đặc biệt | PAD 151643, EOS 151645 hoặc 151643. Đếm EOS đầu tiên, loại PAD sau EOS |

Mô hình nhận `input_ids` và `attention_mask` của prompt. Chương trình cắt tiền tố theo chiều rộng lô đã đệm và chỉ giải mã phần sinh mới. Sau chuẩn hóa Unicode NFC, loại khoảng trắng hai đầu và `casefold`, toàn bộ chuỗi phải khớp một tên lớp. Dự đoán khác nhận ID −1 và vẫn thuộc mẫu số. Nhãn tham chiếu được ghép theo `original_index` sau khi sinh.

## 3. Dữ liệu và phạm vi

Dùng toàn bộ Validation của UIT-VSFC v1, revision dữ liệu `2d76906157232f87e9883fa37ebfc91ffdee1f83`. Trường `sentence` cung cấp văn bản gốc, `sentence_model` là bản đưa vào khuôn hội thoại và `sentiment` là nhãn tham chiếu. Thứ tự lớp cố định là 0 Tiêu cực, 1 Trung tính, 2 Tích cực.

Trong 396 lô có 395 lô đủ 4 mẫu và một lô cuối 3 mẫu. Tổng cộng 127.560 token đầu vào thực và 16.718 vị trí PAD tạo thành 144.278 vị trí sau đệm. Chuỗi dài nhất có 232 token. Kiểm tra đầu vào của lần chạy xác nhận không cắt mẫu nào. Phân tích chỉ dùng Validation, chưa đánh giá trên Test.

## 4. Kiểm định độc lập

| Định danh | Giá trị |
| --- | --- |
| Run ID chính thức | `58c711ad890d4058846fb3fe97392a0a` |
| Git của lần đánh giá | `14b64a5f4b409e7a113411c912a47eb37a3f6246`, cây làm việc sạch |
| Research hash | `a84d8f08b43187703b674e5fbf8d9baa5c72df143fb92f1e5d06629264081d7e` |
| Trạng thái | `group=E0`, `completed`, `official=true`, không có ngoại lệ |
| SHA-256 của predictions.jsonl | `9484f9751871138ef6ff187c21b71e4098503f6141b4a662ef59672b4f3a8d0e` |

Lần smoke-test `cffe8bacef0a45068f800dbab2e9cbbe` chỉ kiểm tra kỹ thuật trên 7 mẫu. Lần `86a7310c4f9e4b2f9924e1017831af0d` dừng vì thiếu RAM trước khi nạp trọng số. Cả hai đều bị loại khỏi phân tích. Lần chính thức sinh mới toàn bộ 1.583 dự đoán.

[Script phân tích CPU](../scripts/analyze_e0_zero_shot.py) đối chiếu SHA-256 của bảy tệp kết quả và nhật ký sự kiện với mốc 14.3.3, tính lại research hash và kiểm tra ba dấu vân tay đầu vào. Dãy chỉ số từ 0 đến 1.582 khớp thứ tự và nhãn trong bảng Validation. Không có mẫu thiếu, trùng hoặc sai nhãn tham chiếu. Việc phân tích lại chuỗi đầu ra cho cùng ID và trạng thái hợp lệ ở mọi dòng.

Từ ma trận đếm, với mỗi lớp có số dự đoán đúng là *d*, tổng hàng là *r* và tổng cột là *c*, Precision bằng *d/c*, Recall bằng *d/r* và F1 bằng *2d/(r+c)*. Accuracy bằng tổng đường chéo chia cho 1.583. Macro-F1 là trung bình ba F1 với trọng số bằng nhau. Weighted-F1 dùng tỷ trọng từng lớp tham chiếu. Cột −1 không tạo thêm lớp khi lấy trung bình.

Kết quả từ công thức, scikit-learn và các chỉ số đã lưu khớp trong sai số tuyệt đối 10⁻¹². Hai ma trận đếm và chuẩn hóa theo hàng được đối chiếu độc lập với scikit-learn. Ma trận đếm và bảng từng lớp cũng khớp hai tệp CSV. Phân tích không gọi lại hàm tính điểm của dự án hay chạy lại mô hình.

## 5. Kết quả tổng thể

| Chỉ số | Kết quả |
| --- | ---: |
| **Macro-F1** | **70,7954%** |
| Accuracy | 82,6279% |
| Macro Precision | 71,9971% |
| Macro Recall | 70,8884% |
| Weighted-F1 | 82,4737% |
| Dự đoán đúng / sai | 1.308 / 275 |
| Đầu ra không hợp lệ | 0 / 1.583 (0,0000%) |

Accuracy cao hơn Macro-F1 **11,8325 điểm phần trăm**. Hai lớp Tiêu cực và Tích cực chiếm 1.510/1.583 mẫu, nên kết quả trên hai lớp này có trọng số lớn trong Accuracy và Weighted-F1. Lớp Trung tính chỉ chiếm 4,6115% số mẫu nhưng đóng góp một phần ba vào Macro-F1. Khoảng cách giữa các chỉ số phản ánh cả cách tính và sự khác biệt về kết quả theo lớp. Phân bố nhãn quan sát được chưa chứng minh nguyên nhân mô hình phân loại sai.

## 6. Kết quả theo từng lớp

| Lớp | Precision | Recall | F1 | Số mẫu thật | Số dự đoán | Số lỗi theo nhãn thật | Tỷ lệ lỗi |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tiêu cực | 93,6364% | 73,0496% | 82,0717% | 705 | 550 | 190 | 26,9504% |
| Trung tính | 42,8571% | 45,2055% | 44,0000% | 73 | 77 | 40 | 54,7945% |
| Tích cực | 79,4979% | 94,4099% | 86,3146% | 805 | 956 | 45 | 5,5901% |

![Precision, Recall và F1 của ba lớp trên Validation](../figures/13_e0_zero_shot_class_metrics.png)

**Tiêu cực** có Precision cao nhất. Trong 550 dự đoán Tiêu cực có 515 mẫu đúng, song mô hình bỏ sót 190 phản hồi mang nhãn này. **Tích cực** có Recall cao nhất, nhận diện đúng 760/805 mẫu, đồng thời nhận nhầm 196 phản hồi từ hai lớp khác.

**Trung tính** có cả Precision và Recall thấp nhất. Mô hình dự đoán 77 mẫu Trung tính, gần với 73 mẫu tham chiếu, nhưng hai tập chỉ giao nhau ở 33 mẫu. Có 44 mẫu bị gán nhầm vào lớp này và 40 mẫu bị gán sang lớp khác. Sự gần nhau về số lượng không phản ánh mức khớp theo từng phản hồi.

## 7. Ma trận nhầm lẫn và sáu hướng lỗi

Hàng là nhãn tham chiếu, cột là nhãn dự đoán. Mỗi ô ghi số mẫu và tỷ lệ trên tổng hàng. Tỷ lệ được làm tròn độc lập.

| Tham chiếu / Dự đoán | Tiêu cực | Trung tính | Tích cực | Không hợp lệ |
| --- | ---: | ---: | ---: | ---: |
| Tiêu cực | 515 (73,0496%) | 19 (2,6950%) | 171 (24,2553%) | 0 (0,0000%) |
| Trung tính | 15 (20,5479%) | 33 (45,2055%) | 25 (34,2466%) | 0 (0,0000%) |
| Tích cực | 20 (2,4845%) | 25 (3,1056%) | 760 (94,4099%) | 0 (0,0000%) |

![Số phản hồi trong từng ô của ma trận nhầm lẫn](../figures/11_e0_zero_shot_confusion_matrix.png)

![Tỷ lệ theo hàng trong ma trận nhầm lẫn](../figures/12_e0_zero_shot_normalized_confusion_matrix.png)

| Hướng nhầm lẫn | Số lỗi | Tỷ trọng trong 275 lỗi | Tỷ lệ trên lớp tham chiếu |
| --- | ---: | ---: | ---: |
| Tiêu cực → Trung tính | 19 | 6,9091% | 2,6950% |
| **Tiêu cực → Tích cực** | **171** | **62,1818%** | **24,2553%** |
| Trung tính → Tiêu cực | 15 | 5,4545% | 20,5479% |
| Trung tính → Tích cực | 25 | 9,0909% | 34,2466% |
| Tích cực → Tiêu cực | 20 | 7,2727% | 2,4845% |
| Tích cực → Trung tính | 25 | 9,0909% | 3,1056% |

**Tiêu cực → Tích cực** chiếm 171/190 = 90,0000% số lỗi của lớp Tiêu cực. Theo chiều ngược lại, chỉ 20/805 mẫu Tích cực được gán Tiêu cực. Sự bất đối xứng vẫn rõ khi chuẩn hóa theo quy mô từng lớp (24,2553% so với 2,4845%). Trong 196 dự đoán Tích cực sai, riêng lớp Tiêu cực đóng góp 171 mẫu. Vì vậy, nhóm lỗi này đồng thời làm giảm Recall của lớp Tiêu cực và Precision của lớp Tích cực.

## 8. Phân bố nhãn dự đoán

| Lớp | Tham chiếu | Dự đoán | Chênh lệch số mẫu | Chênh lệch điểm phần trăm |
| --- | ---: | ---: | ---: | ---: |
| Tiêu cực | 705 (44,5357%) | 550 (34,7442%) | −155 | −9,7915 |
| Trung tính | 73 (4,6115%) | 77 (4,8642%) | +4 | +0,2527 |
| Tích cực | 805 (50,8528%) | 956 (60,3917%) | +151 | +9,5389 |

![So sánh số lượng và tỷ trọng nhãn tham chiếu với dự đoán](../figures/14_e0_zero_shot_label_distribution.png)

Số dự đoán Tích cực vượt số mẫu tham chiếu 151. Hai hướng giữa Trung tính và Tích cực có cùng 25 lỗi nên triệt tiêu nhau khi tính chênh lệch số lượng. Toàn bộ mức tăng ròng của Tích cực do chênh lệch giữa 171 mẫu Tiêu cực → Tích cực và 20 mẫu theo chiều ngược lại. Đây là xu hướng quan sát được trên Validation với giao thức hiện tại.

## 9. Phân tích lỗi định tính

### Phương pháp chọn mẫu

Trước khi xem nội dung, mỗi hướng lỗi được quy định lấy ba phản hồi, không hoàn lại. Dùng một bộ sinh `random.Random(42)` của Python 3.12.10, lần lượt duyệt các cặp ID (0,1), (0,2), (1,0), (1,2), (2,0), (2,1). Ở mỗi cặp, áp dụng `sample(pool, 3)` lên danh sách `original_index` tăng dần rồi sắp ba chỉ số để trình bày. Không khởi tạo lại seed giữa các cặp. Không thay mẫu sau khi đọc.

Bảng trích các cụm từ trong `sentence_model` của 18 phản hồi Validation. Các chỉ số là `original_index` bắt đầu từ 0. Dấu […] chỉ phần lược bớt. Giữ cách viết của dữ liệu và nhãn gốc. Các ví dụ minh họa cách diễn đạt, không dùng để ước tính tần suất hiện tượng trong 275 lỗi.

### Các trường hợp quan sát được

| Hướng | Chỉ số và trích đoạn | Nhận xét về văn bản |
| --- | --- | --- |
| Tiêu cực → Trung tính | 69 “không check mail mỗi khi hỏi bài” · 201 “giảng viên cần đảm bảo thời gian lên lớp” · 418 “nâng cấp phiên bản của các phần mềm” | Mẫu 69 phủ định một hành động và dùng từ tiếng Anh. Hai mẫu sau nêu yêu cầu cải thiện mà không trực tiếp diễn đạt cảm xúc. |
| Tiêu cực → Tích cực | 335 “nên có giờ thực hành của môn học này” · 599 “nếu được thì mong […] giới thiệu rõ hơn về môn học” · 629 “mong khoa đổi giảng viên cho môn này vào năm học sau” | Cả ba đều diễn đạt điều mong muốn. Mẫu 629 đề nghị thay đổi người dạy. Mẫu 599 dùng cách diễn đạt có điều kiện và từ “hơn” để so sánh với tình trạng hiện tại. |
| Trung tính → Tiêu cực | 87 “được 200 điểm là đươc 1 điểm quá trình” · 885 “em không học giáo viên này ạ !” · 966 “trong khi đề thi lại có 50% bài tập” | Mẫu 87 mô tả cách quy điểm, có biến thể chính tả “đươc”. Mẫu 885 phủ định việc theo học. Mẫu 966 mở đầu bằng “trong khi” nhưng thiếu vế đối chiếu. |
| Trung tính → Tích cực | 156 “giảng viên giảng dạy theo đúng quy trình” · 1125 “không có điều nào không hài lòng” · 1539 “đưa slide , bài tập lên moodle để sinh viên tham khảo” | Mẫu 156 mô tả việc tuân thủ quy trình. Mẫu 1125 có hai lần phủ định, có thể được hiểu là không có phàn nàn. Mẫu 1539 nêu hoạt động và mục đích. Ranh giới giữa mô tả và khen ngợi phụ thuộc cách đọc. |
| Tích cực → Tiêu cực | 175 “thầy ít có giảng về bài tập , chỉ cho sinh viên tự tìm hiểu” · 1042 “ứng dụng thực tế vô giảng dạy” · 1410 “cô hiền coloncontemn” | Mẫu 175 có “ít” và “chỉ”, nhưng chưa rõ người viết đánh giá việc tự học ra sao. Mẫu 1042 ngắn, dùng “vô” theo khẩu ngữ. Mẫu 1410 có chuỗi “coloncontemn” chưa đủ căn cứ để diễn giải. |
| Tích cực → Trung tính | 52 “đề cập về tính thực tế […]” · 354 “giáo viên lên lớp đúng giờ” · 582 “hoạt động giảng dạy logic và dễ hiểu không có gì để ý kiến” | Mẫu 52 và 354 có thể được đọc như mô tả sự việc. Mẫu 582 có từ đánh giá “dễ hiểu” đi cùng cụm phủ định “không có gì để ý kiến”. |

### Giả thuyết và giới hạn diễn giải

Ba mẫu Tiêu cực → Tích cực gợi ý một giả thuyết về **đối tượng được đánh giá**. Người viết có thể kỳ vọng một thay đổi có lợi trong tương lai và đồng thời ngụ ý rằng hiện trạng chưa đáp ứng mong muốn. Một cách đọc chỉ tập trung vào lợi ích của thay đổi có thể bỏ sót sự không hài lòng hàm ẩn. Đầu ra một tên lớp không cho biết mô hình đã diễn giải câu theo cách nào.

Một đối chiếu khác là mẫu 885 và 1125. Cả hai có “không” nhưng một câu phủ định việc theo học, câu kia phủ định sự không hài lòng. Hai dự đoán đi về hai cực khác nhau. Chỉ dựa vào sự hiện diện của từ phủ định không đủ để giải thích hai lỗi này.

Muốn kiểm chứng giả thuyết về lời đề nghị, cần quy tắc mã hóa hiện tượng được xác định trước và đối chiếu với cả những trường hợp dự đoán đúng trong cùng lớp. Phân tích hiện tại chưa thực hiện phép so sánh đó. Không có đủ bằng chứng để gán cảm xúc hỗn hợp cho các trường hợp mơ hồ, kết luận nhãn gốc sai hay quy lỗi cho một từ cụ thể. Không điều chỉnh prompt hoặc parser từ các ví dụ này.

## 10. Hiệu năng và tài nguyên

GPU NVIDIA GeForce RTX 4050 Laptop, PyTorch 2.10.0+cu128, Transformers 5.27.1 và bitsandbytes 0.51.0. Tổng cộng 6.332 token sinh, kể cả EOS đầu tiên. Cả 1.583 mẫu dừng bằng EOS. Không có lượt khởi động riêng.

| Phạm vi đo | Giây | Mẫu/giây | Token vào thực/giây | Token sinh/giây |
| --- | ---: | ---: | ---: | ---: |
| Nạp và kiểm tra mô hình | 10,8520 | — | — | — |
| Tổng các lần gọi sinh, kể cả lô đầu | 123,2463 | 12,8442 | 1.035,0008 | 51,3768 |
| Toàn vòng suy luận | 128,1021 | 12,3573 | 995,7685 | 49,4293 |
| Từ lúc tạo run đến khi hoàn tất | 144,4761 | — | — | — |

Thời gian sinh được cộng đúng một lần mỗi lô, có đồng bộ CUDA ở hai đầu. Vòng suy luận bao gồm thời gian sinh, chuẩn bị lô, chuyển đầu vào, giải mã và phân tích đầu ra. Hai khoảng đo này lồng nhau. Thời gian toàn lần chạy lấy từ metadata, bao gồm kiểm tra đầu vào, nạp mô hình, suy luận và ghi kết quả, không tính thời gian khởi động Python trước khi tạo run.

| Pha | RAM khả dụng đầu → cuối (GiB) | Đỉnh CUDA allocated (MiB) | Đỉnh CUDA reserved (MiB) |
| --- | ---: | ---: | ---: |
| Nạp mô hình | 7,0756 → 6,8713 | 2.009,91 | 2.030 |
| Suy luận | 6,8713 → 6,2782 | 2.112,99 | 2.160 |

Các đỉnh CUDA thuộc bộ cấp phát PyTorch. Hai lần đọc RAM mỗi pha chỉ mô tả đầu và cuối khoảng đo. Không suy ra đỉnh RAM hay VRAM toàn thiết bị từ các giá trị này.

## 11. Khả năng tái lập

Từ gốc dự án trên Windows, dùng Python 3.12.10 trong `.venv`, NumPy 2.5.5, PyArrow 26.0.1, scikit-learn 1.10.0 và Matplotlib 3.11.2. Các lệnh sau chỉ chạy CPU. Lệnh đầu kiểm định và in số liệu cùng chỉ số mẫu. Lệnh thứ hai thực hiện lại kiểm định và dựng hình 300 DPI.

```powershell
.\.venv\Scripts\python.exe -B scripts/analyze_e0_zero_shot.py --check-only
.\.venv\Scripts\python.exe -B scripts/analyze_e0_zero_shot.py
```

Cần có dữ liệu v1 tại `data/processed/uit_vsfc/v1/`, bảy tệp trong `results/e0_uit_vsfc_qwen3b_zero_shot_nf4/58c711ad890d4058846fb3fe97392a0a/` và `events.jsonl` trong thư mục tương ứng dưới `logs/`. Các tệp thực nghiệm cục bộ nằm ngoài Git. Script lưu dấu vân tay của cả tám tệp, chỉ tạo PNG chưa tồn tại, giữ tệp trùng byte và dừng nếu một đường dẫn chứa nội dung khác. Phiên bản thư viện và phông chữ có thể ảnh hưởng đến byte của PNG.

## 12. Hạn chế

Một lần chạy với một mô hình, một prompt và một cấu hình lượng tử hóa chưa cho phép tách tác động của từng yếu tố. Chỉ có 73 phản hồi Trung tính, nên thay đổi kết quả của một mẫu thuộc lớp này tương ứng khoảng 1,3699 điểm phần trăm Recall. Mỗi hướng lỗi được chọn cùng số ví dụ dù quy mô khác nhau. Phân tích định tính vì thế chỉ có giá trị minh họa. Các phép đo tốc độ phụ thuộc môi trường và không có ước lượng biến thiên qua nhiều lần chạy.

## 13. Kết luận và vai trò của E0

Trên Validation, E0 đạt **Macro-F1 70,7954%**, với F1 Trung tính **44,0000%**. Mọi đầu ra đều hợp lệ nhưng 275 dự đoán khác nhãn tham chiếu. Khi so sánh với các điều kiện tiếp theo, cần giữ cùng tập, thứ tự lớp, cách xử lý đầu ra và mẫu số. Ngoài Macro-F1, nên đối chiếu số lỗi Tiêu cực → Tích cực và cả Precision lẫn Recall của Trung tính. Chưa có kết quả tương ứng để đánh giá tác động của QLoRA. Kết luận về Test được dành cho đánh giá cuối sau khi khóa giao thức.
