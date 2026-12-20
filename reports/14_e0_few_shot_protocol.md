# Giao thức E0 Few-shot trên UIT-VSFC

**20/12/2026 · Bước 14.4.1–14.4.3 · Mốc đã khóa danh mục `6674151d`**

Đã phê duyệt FS-01 đến FS-10, khóa một bộ năm ví dụ và hoàn thành khảo sát token trên CPU. FS-11 (giới hạn đầu vào) và FS-12 (cỡ lô) đã được phê duyệt ngày 20/12/2026, lần lượt là 576 token và cỡ lô khởi điểm 4. FS-13 đã được duyệt ở mức kế hoạch kiểm thử GPU. FS-14 là khảo sát bổ sung. Chưa chạy suy luận hoặc đo chất lượng Few-shot.

## 1. Mục tiêu

Đo ảnh hưởng của việc đưa năm phản hồi sinh viên có nhãn vào ngữ cảnh phân loại cảm xúc tiếng Việt của Qwen2.5-3B-Instruct NF4. Dùng cùng một danh mục cho mọi truy vấn. Không huấn luyện, gắn adapter hoặc cập nhật trọng số. Dự kiến so sánh chất lượng, số token, thời gian và bộ nhớ trên cùng tập Validation.

## 2. Quan hệ với Baseline Zero-shot

Kế thừa [giao thức E0](14_e0_experimental_protocol.md) và dùng [kết quả Zero-shot](14_e0_zero_shot_validation.md) làm mốc so sánh sau này. Hai điều kiện dùng cùng mô hình nền và tokenizer tại revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`, NF4 4-bit, lượng tử hóa kép, BF16, sinh greedy và ngân sách 16 token mới. Dự kiến giữ thứ tự Validation, đệm trái động, seed và data seed 42, parser và cách xử lý đầu ra không hợp lệ. Macro-F1 trên ba lớp là chỉ số chính. Báo cáo thêm Accuracy, Precision, Recall, F1 từng lớp, ma trận nhầm lẫn và tỷ lệ không hợp lệ.

Bộ ví dụ là thông tin cung cấp khi suy luận. Không dùng điểm số, đầu ra hoặc lỗi Zero-shot để chọn ví dụ. Không sửa cấu hình hay kết quả Zero-shot. Việc so sánh với QLoRA cần đợi thực nghiệm tương ứng.

## 3. Các phương pháp đã xem xét

| Phương pháp | Lợi thế | Giới hạn với năm vị trí |
| --- | --- | --- |
| Ngẫu nhiên trên toàn Train | Dễ tái lập và giữ phân bố tự nhiên theo kỳ vọng | Có thể thiếu lớp Trung tính |
| Phân tầng theo tỷ lệ tự nhiên | Cố định số lượng theo quy mô lớp | Phân bổ theo phần dư lớn nhất cho 2/0/3 |
| Phân tầng cố định 2/1/2 | Minh họa đủ ba nhãn, chi phí thấp và dễ kiểm định | Tăng tỷ trọng lớp Trung tính trong ngữ cảnh |
| Truy xuất theo độ tương đồng | Ví dụ có thể gần nội dung truy vấn | Bộ ví dụ thay đổi theo câu, có thêm chi phí và yếu tố truy xuất cần kiểm soát |

## 4. Căn cứ chọn phân bố 2/1/2

| ID | Nhãn | Số mẫu Train | Tỷ lệ Train | Số ví dụ | Tỷ lệ trong ngữ cảnh |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | Tiêu cực | 5.324 | 46,6036% | 2 | 40% |
| 1 | Trung tính | 458 | 4,0091% | 1 | 20% |
| 2 | Tích cực | 5.642 | 49,3873% | 2 | 40% |

Nếu rút ngẫu nhiên đều năm mẫu không hoàn lại, xác suất thiếu Trung tính là C(10.966, 5) / C(11.424, 5) ≈ 81,4956%. Phân bố gần cân bằng đã duyệt bảo đảm có ví dụ cho cả ba lớp. Trung tính chiếm 20% trong năm ví dụ, gần gấp năm lần tỷ lệ tự nhiên khoảng 4,01% của Train. Quy tắc này chỉ áp dụng cho ngữ cảnh. Phân bố dữ liệu nguồn và tập đánh giá được giữ nguyên.

## 5. Nguồn dữ liệu và kiểm soát rò rỉ

Nguồn duy nhất là `data/processed/uit_vsfc/v1/text/train.parquet` thuộc UIT-VSFC v1, revision `2d76906157232f87e9883fa37ebfc91ffdee1f83`. Đối chiếu quy mô và nhãn với `metadata.json`, đối chiếu mã băm của cả bảng Train và metadata với `checksums.sha256` cùng các giá trị đã khóa trong [module lựa chọn](../src/data/few_shot.py).

Đã kiểm tra 11.424 chỉ số gốc duy nhất trong khoảng 0–11.425, loại trừ đúng 11293 và 11417 đã tách ở bước 11.4. Có 11.424 khóa `sentence_audit` khác nhau. Cả hai dạng văn bản đều không rỗng và khớp quy tắc của [Notebook 02](../notebooks/02_uit_vsfc_preprocessing.ipynb). Dạng `sentence_model` giữ hoa thường và xuống dòng bên trong sau NFC, cắt hai đầu và gộp khoảng trắng ngang. Dạng `sentence_audit` dùng NFC, chữ thường, gộp khoảng trắng và bỏ khoảng trắng trước các dấu câu quy định.

Không đọc bảng mâu thuẫn, bản ghi Validation hoặc Test trong bước chọn. Khi kiểm tra truy vấn ở bước sau, nếu phát hiện trùng nội dung với ví dụ, phải dừng và báo cáo. Không thay bộ ví dụ dựa trên truy vấn.

## 6. Thuật toán lựa chọn

1. Kiểm định toàn bộ nguồn như mục 5. Dừng khi dữ liệu vi phạm hợp đồng.
2. Sắp xếp theo `original_index` tăng dần, chia thành ba danh sách theo `sentiment` và bảo toàn thứ tự.
3. Khởi tạo một bộ sinh cục bộ. Gọi `rng.sample` đúng ba lần theo ID 0, 1, 2 với số phần tử lần lượt là 2, 1, 2. Lấy không hoàn lại và giữ thứ tự trả về trong từng lớp.
4. Xen kẽ theo mục 7. Kiểm tra năm index và năm khóa đối chiếu khác nhau, đúng thứ tự nhãn và số lượng.
5. Lưu [danh mục đã khóa](../configs/few_shot/uit_vsfc_v1_5shot_seed42.json) bằng chế độ tạo mới độc quyền.

Không xáo trộn bổ sung, không lọc độ dài, không xét chủ đề, không chọn thủ công và không rút mẫu thay thế.

## 7. Seed và thứ tự trình bày

Dùng Python 3.12.10, một đối tượng `random.Random(42)` dùng MT19937 cho mỗi lần tái lập. Không đặt seed toàn cục. Trình tự đã duyệt là Tiêu cực thứ nhất, Tích cực thứ nhất, Trung tính, Tiêu cực thứ hai, Tích cực thứ hai. Như vậy không có hai lượt minh họa cùng lớp liền nhau. Vị trí cuối thuộc lớp Tích cực, một yếu tố cần lưu ý khi diễn giải.

## 8. Danh mục năm ví dụ đã khóa

Các mã dưới đây là 12 ký tự đầu của SHA-256 trên byte UTF-8 của từng trường. Danh mục JSON giữ đủ 64 ký tự. Không lưu nguyên văn phản hồi vào Git.

| Vị trí | original_index | ID | Nhãn | sentence_model | sentence_audit |
| ---: | ---: | ---: | --- | --- | --- |
| 1 | 11194 | 0 | Tiêu cực | `2be49675823b` | `9df0822e2d4f` |
| 2 | 4614 | 2 | Tích cực | `9b287b623718` | `da77f48d38d6` |
| 3 | 373 | 1 | Trung tính | `e7c9046bd32a` | `5037e76b6b61` |
| 4 | 1916 | 0 | Tiêu cực | `26c24632a9c4` | `5e4cf2fd1e9a` |
| 5 | 4122 | 2 | Tích cực | `e26146f82d79` | `0a48feef2dfb` |

## 9. Checksum và khả năng tái lập

| Đối tượng | SHA-256 |
| --- | --- |
| metadata.json của v1 | `0f4f5c962e5b27c1a19fbc0c9ca9fc9368f54f5bbcb662a3bff5ba83588c5024` |
| text/train.parquet | `c96642d05fdc68a0f89d683300603bc9c80438eb2cc49e4e0a95becc878608e5` |
| Manifest 1.925 byte | `96d51705bfb4cf094b5cce147926ce5e64bfffe88d3328715315588e36e624f6` |

JSON schema 1 dùng UTF-8 không BOM, sắp khóa tăng dần, giữ ký tự Unicode, không cho phép NaN, dùng dấu phẩy và dấu hai chấm không kèm khoảng trắng, không có ký tự xuống dòng cuối. Mảng ví dụ giữ nguyên thứ tự trình bày. Phiên bản Python thuộc nội dung danh mục, nên cần dùng đúng 3.12.10 để đối chiếu từng byte. Không lưu thời gian, đường dẫn máy hoặc mã băm tự tham chiếu. SHA-256 của danh mục được tính trên toàn bộ byte sau khi lưu. Research hash Few-shot sẽ được tính riêng khi khóa cấu hình đánh giá.

Từ gốc dự án, kiểm tra lại bằng [script CPU](../scripts/select_uit_vsfc_few_shot.py) với lệnh sau.

```powershell
.\.venv\Scripts\python.exe -B scripts/select_uit_vsfc_few_shot.py --check-only
```

Chế độ `--create` chỉ dành cho lần tạo đầu tiên khi chưa có tệp. Chế độ `--check-only` dựng lại trong bộ nhớ, so sánh từng byte và dừng nếu tệp thiếu hoặc sai khác. Hai tiến trình kiểm tra độc lập từ gốc và từ `notebooks/` cho cùng chỉ số, nhãn, thứ tự và mã băm. [Kiểm thử](../tests/test_few_shot_selection.py) bao gồm dữ liệu giả lập và đối chiếu danh mục với Train v1.

## 10. Hội thoại đã xây dựng và kiểm định

Giữ nguyên `SYSTEM_PROMPT`, `USER_PROMPT`, dấu xuống dòng và chat template chính thức của Qwen2.5 như [giao thức E0](14_e0_experimental_protocol.md). Dùng một thông điệp hệ thống, năm cặp user/assistant theo thứ tự danh mục, rồi một lượt user chứa phản hồi cần phân loại. Mỗi câu ví dụ dùng `sentence_model` đã kiểm tra mã băm và lượt assistant tương ứng chỉ chứa tên nhãn. Lượt cuối chờ mô hình sinh, không chứa nhãn tham chiếu của truy vấn. [Module dùng chung](../src/data/few_shot.py) đã triển khai cấu trúc này cho toàn bộ 1583 mẫu Validation.

Kiểm định trên CPU cho đúng 12 message, 13 token mở lượt và 12 token kết thúc theo chat template thực tế, có tiền tố assistant cuối. Input chỉ chứa `input_ids` và `attention_mask`. Không có giao giữa năm khóa `sentence_audit` và Validation. Mã hóa Zero-shot tái tạo khớp từng token với processed v1 ở cả 1583 mẫu. Manifest và checksum từng ví dụ giữ nguyên. Kiểm thử thay nhãn tham chiếu giả lập cho cùng prompt và input_ids.

## 11. Kết quả khảo sát token bước 14.4.3

[Báo cáo khảo sát](14_e0_few_shot_token_analysis.md) lưu đầy đủ phương pháp, bảng số liệu và ba hình 15–17. Đo ngoại tuyến không đệm, không cắt trên CPU bằng tokenizer revision đã khóa. Few-shot có 635703 token thực, trung bình 401,581175, trung vị 399, P95 421, P99 439, nhỏ nhất 389 và lớn nhất 553. Độ lệch chuẩn tổng thể với ddof=0 là 10,622843. Overhead được tính từng mẫu và kiểm tra ranh giới token, bằng 321 ở mọi mẫu, tổng tăng 508143 token, hệ số tổng 4,983561 lần Zero-shot.

Ngưỡng 256 và 384 không bao phủ mẫu nào. Ngưỡng 512 bao phủ 1582/1583 mẫu, thiếu index 1066 dài 553 token. Bổ sung khảo sát 576 và 640 để đánh giá khoảng dự phòng giữa 512 và 768. Cả 576, 640 và 768 bao phủ đủ. Độ dài tối thiểu bao phủ toàn Validation là 553. FS-11 đã phê duyệt là `max_input_length=576`, dự phòng 23 token trên cực đại, ngân sách sinh riêng 16 và tổng tối đa theo giới hạn đề xuất là 592. Quyết định này không thay đổi `max_length=256` của huấn luyện QLoRA.

Đã mô phỏng đệm động cỡ lô 1, 2, 4 và 8 theo thứ tự nguồn, không bỏ lô cuối. Với cỡ lô 4, có 396 lô, lô cuối 3, 16718 PAD và 652421 vị trí sau đệm, tỷ lệ PAD 2,562456%. Đệm trái thật trên CPU và attention mask của toàn bộ 396 lô đều khớp mô phỏng. Lô dài nhất [1064,1065,1066,1067] có chiều rộng 553 và 2212 vị trí. FS-12 đã phê duyệt là cỡ lô khởi điểm 4, còn cần kiểm chứng GPU. Các con số padding không xác định VRAM hoặc throughput GPU.

Hai tiến trình Python độc lập tại gốc và notebooks/ cho cùng thống kê và SHA-256 token `f06d220868bc1adb4a48620ca97f05af8bac3bf577993c2f53dda9b166b58830`. Chạy đủ 122 unittest cũ và 26 ca mới, đạt 148/148, không có ca bỏ qua. Chưa kiểm tra GPU hoặc chất lượng Few-shot.

## 12. Giới hạn và thiên lệch

Một bộ năm ví dụ không mô tả hết sự đa dạng trong từng lớp. Tỷ lệ 2/1/2 làm tăng trọng số minh họa của Trung tính, dù chỉ một câu đại diện cho lớp này. Nội dung, độ dài và vị trí ví dụ có thể ảnh hưởng đến kết quả. Không có căn cứ để coi bộ đã chọn là tối ưu. Nếu thực hiện khảo sát độ nhạy, cần đăng ký trước điều kiện thay đổi seed hoặc thứ tự và công bố toàn bộ kết quả, giữ nguyên mốc chính.

## 13. Kế hoạch tiếp theo

| Bước | Phạm vi dự kiến |
| --- | --- |
| 14.4.3 | Đã hoàn thành trên CPU, FS-11 và FS-12 đã phê duyệt |
| 14.4.4 | Xây dựng pipeline, kiểm thử CPU, xem xét cỡ lô 4 theo FS-12 và khóa cấu hình |
| 14.4.5 | Theo kế hoạch FS-13, kiểm thử GPU trên bảy mẫu đầu và lô dài nhất, tránh chạy trùng lô |
| 14.4.6 | Đánh giá chính thức Validation sau phê duyệt |
| 14.4.7 | Phân tích và so sánh với Zero-shot. FS-14 chỉ thực hiện khi được phê duyệt riêng |

Đã hoàn thành 14.4.3. Bước tiếp theo dự kiến là 14.4.4 với thông số đã phê duyệt, chưa triển khai trong nhiệm vụ hiện tại. Chưa có số liệu về chất lượng, thời gian hay bộ nhớ GPU của E0 Few-shot.

FS-11 đã duyệt: max_input_length=576, max_new_tokens=16, tổng giới hạn 592 token; không truncate, Dynamic Left Padding, bảo toàn toàn bộ năm ví dụ và nội dung truy vấn. 576 là ngưỡng nhỏ nhất trong các ngưỡng khảo sát đạt 100% coverage Validation; độ dài đầu vào tối thiểu bao phủ toàn bộ Validation quan sát được là 553 token, khoảng dự phòng 23 token. Dynamic Padding chỉ đệm theo câu dài nhất từng lô, không đệm mọi mẫu lên 576 token.

FS-12 đã duyệt: batch size khởi điểm 4; dự phòng 2 nếu có bằng chứng thực nghiệm GPU không đáp ứng. Không tự động thay đổi batch size trong cùng một lần đánh giá chính thức. Chưa xác minh coverage trên Test hoặc VRAM, throughput, chất lượng Few-shot trên GPU. max_length huấn luyện QLoRA vẫn là 256. Chưa triển khai pipeline và chưa tạo tệp cấu hình đánh giá Few-shot chính thức.
