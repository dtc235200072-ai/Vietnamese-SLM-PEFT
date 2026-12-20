# Khảo sát token E0 Few-shot trên UIT-VSFC Validation

Ngày 20/12/2026 · Bước 14.4.3 · Mốc Git `6674151d` · Chỉ xử lý CPU

## 1. Mục tiêu khảo sát

Định lượng chi phí đầu vào khi bổ sung năm ví dụ Train đã khóa vào hội thoại phân loại cảm xúc. Khảo sát độ dài nguyên vẹn, độ bao phủ và chi phí đệm để đề xuất FS-11 và FS-12 cho bước tiếp theo. FS-11 và FS-12 đã được phê duyệt ngày 20/12/2026.

## 2. Nguồn dữ liệu và phạm vi

Dùng UIT-VSFC processed v1 tại `data/processed/uit_vsfc/v1/`, revision dữ liệu `2d76906157232f87e9883fa37ebfc91ffdee1f83`. Năm ví dụ lấy từ bảng Train 11424 mẫu. Truy vấn là toàn bộ 1583 mẫu Validation theo `original_index` tăng dần từ 0 đến 1582. Hàm đọc khảo sát chỉ chọn `original_index`, `sentence_model` và `sentence_audit` từ bảng văn bản Validation. Bảng token Validation cung cấp đầu vào Zero-shot đã lưu để đối chiếu.

Không dùng bản ghi Test hoặc dự đoán Zero-shot trong khảo sát. Năm ví dụ giữ thứ tự 11194, 4614, 373, 1916, 4122 và nhãn 0/2/1/0/2. Seed lựa chọn đã khóa là 42. Khảo sát này không lấy mẫu lại hoặc dùng bộ sinh ngẫu nhiên.

| Nguồn được kiểm định | SHA-256 trước và sau |
| --- | --- |
| [Manifest](../configs/few_shot/uit_vsfc_v1_5shot_seed42.json) | `96d51705bfb4cf094b5cce147926ce5e64bfffe88d3328715315588e36e624f6` |
| metadata.json | `0f4f5c962e5b27c1a19fbc0c9ca9fc9368f54f5bbcb662a3bff5ba83588c5024` |
| text/train.parquet | `c96642d05fdc68a0f89d683300603bc9c80438eb2cc49e4e0a95becc878608e5` |
| text/validation.parquet | `1a87d0cd7bb277683b475019dc1885ff7e4addbaff819c964c567ee313edc80b` |
| qwen2_5_3b_instruct/validation.parquet | `90eaaa3676848f79d1673d904539c39c228a08eaf556649da8606449dbc1ddfd` |

Trạng thái ban đầu đúng branch master, HEAD `6674151d011b9c46856fec683547b2d61ad68c7b`, tổng 21 commit. Working tree ban đầu có bản sửa `src/data/few_shot.py` và script khảo sát chưa được Git quản lý. Đã rà soát và hoàn thiện hai tệp này trong phạm vi được giao. Tại thời điểm bắt đầu chưa có báo cáo, kiểm thử prompt hoặc hình 15–17 của bước 14.4.3.

## 3. Tokenizer và cấu hình

Dùng Python 3.12.10 trong `.venv`. Model ID và tokenizer ID là `Qwen/Qwen2.5-3B-Instruct`, revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`. Khởi tạo từ đường dẫn snapshot cục bộ với `use_fast=True`, `local_files_only=True`, `trust_remote_code=False`. Các cờ `HF_HUB_OFFLINE`, `HF_DATASETS_OFFLINE` và `TRANSFORMERS_OFFLINE` đều bằng 1 trước khi import Transformers. Đã kiểm tra giao diện và template thực tế trước lần đo.

Tokenizer thực tế là Qwen2Tokenizer nhanh, 151665 mục. Tokenizer khai báo `model_max_length=131072`. `config.json` của snapshot khai báo `max_position_embeddings=32768`. Dùng giới hạn 32768 khi kiểm tra tổng ngữ cảnh trong khảo sát này.

| Thành phần | Phiên bản |
| --- | --- |
| NumPy | 2.5.5 |
| PyTorch | 2.10.0+cu128 |
| Transformers | 5.27.1 |
| Tokenizers | 0.23.3 |
| PyArrow | 26.0.1 |
| Matplotlib | 3.11.2 |

| Tệp hoặc template | SHA-256 |
| --- | --- |
| config.json snapshot | `eed00b17e22553979d090fa492e587e92885e328914c8e0b0b78f0a0d3576b3b` |
| tokenizer.json | `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539` |
| tokenizer_config.json | `5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583` |
| Chat template | `cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f` |

Tất cả độ dài gốc dùng `padding=False`, `truncation=False`. Không đặt giới hạn đầu vào khi đo. Các phép tính dùng số nguyên và số thực độ chính xác kép, chỉ làm tròn bảng trình bày đến sáu chữ số thập phân. Độ lệch chuẩn dùng `ddof=0`. Percentile dùng NumPy `method="linear"`, nội suy giữa hai thứ hạng kề tại vị trí `(n-1) × p/100`.

## 4. Cấu trúc hội thoại Few-shot

[Module dùng chung](../src/data/few_shot.py) đọc system và user prompt từ metadata đã kiểm tra SHA-256, giữ nguyên dấu câu, Unicode và xuống dòng. Hai hằng prompt trong Notebook 01 ô 67 và Notebook 02 ô 13 đã được đọc qua JSON và đối chiếu với metadata, không thực thi notebook.

Hội thoại gồm một system message, năm cặp user/assistant theo manifest, rồi một user message chứa `sentence_model` của truy vấn. Assistant của năm ví dụ lần lượt chỉ chứa Tiêu cực, Tích cực, Trung tính, Tiêu cực, Tích cực. Hàm dựng hội thoại chỉ nhận văn bản truy vấn. Áp dụng `apply_chat_template(..., add_generation_prompt=True)` để tạo tiền tố chờ assistant.

Với template thực tế không dùng tools, mỗi message hoàn chỉnh có dạng điều khiển `<|im_start|>role\\ncontent<|im_end|>\\n`. Cuối prompt có `<|im_start|>assistant\\n`. Trong ký hiệu này, `\\n` biểu thị một ký tự xuống dòng. Không tự ghép dạng điều khiển này để tạo prompt.

| Token hoặc đoạn điều khiển | ID |
| --- | --- |
| Mở lượt | 151644 |
| Kết thúc lượt | 151645 |
| PAD | 151643 |
| system | 8948 |
| user | 872 |
| assistant | 77091 |
| Xuống dòng ở ranh giới đã kiểm định | 198 |
| Năm ID cuối prompt | 151645, 198, 151644, 77091, 198 |

Few-shot có 12 message hoàn chỉnh, 13 token mở lượt và 12 token kết thúc lượt, bao gồm tiền tố assistant cuối chưa có nội dung. Zero-shot có hai message hoàn chỉnh, ba token mở và hai token kết thúc. Các số này được kiểm tra theo cấu trúc từng hội thoại.

## 5. Kiểm tra tính toàn vẹn và chống rò rỉ

Đã xác minh checksum `sentence_model` và `sentence_audit` của cả năm ví dụ với Train processed, nhãn và thứ tự manifest. Số giao giữa năm khóa `sentence_audit` và Validation bằng 0.

Trên toàn bộ 1583 truy vấn, đã đối chiếu chính xác 12 message, role, nội dung system, năm cặp minh họa cố định và query ở user cuối. Đầu vào mã hóa chỉ có `input_ids` và `attention_mask`. Các message không có assistant trả lời query. Kiểm thử với bản ghi giả lập thay nhãn tham chiếu sang từng giá trị khác chứng minh prompt và input_ids không đổi.

Đã đối chiếu từng token Zero-shot tái tạo với v1 ở cả 1583 mẫu, cùng mask, prompt_length và sequence_length. Dãy original_index ở hai bảng đều đúng 0–1582. Kết quả khớp tổng 127560 token, lớn nhất 232, 396 lô cỡ 4, lô cuối 3, 16718 PAD và 144278 vị trí sau đệm.

Với cả hai điều kiện, kết quả `apply_chat_template(tokenize=True)` khớp mã hóa lại chuỗi template bằng `add_special_tokens=False`. Giải mã bảo toàn toàn bộ chuỗi và nội dung từng message. Không có PAD trước đệm, không có token điều khiển ngoài cấu trúc mong đợi và không có mẫu bị cắt. Phép mã hóa lại là một kiểm tra độc lập, không dùng đầu ra mã hóa lần một làm đầu vào lần hai.

## 6. Phân bố độ dài Zero-shot và Few-shot

| Thống kê | Zero-shot | Few-shot |
| --- | ---: | ---: |
| Số mẫu | 1583 | 1583 |
| Tổng token thực | 127560 | 635703 |
| Trung bình | 80.581175 | 401.581175 |
| Độ lệch chuẩn tổng thể | 10.622843 | 10.622843 |
| Nhỏ nhất | 68 | 389 |
| P25 | 74 | 395 |
| Trung vị | 78 | 399 |
| P75 | 84 | 405 |
| P90 | 93 | 414 |
| P95 | 100 | 421 |
| P99 | 118 | 439 |
| Lớn nhất | 232 | 553 |

![Hình 15, phân bố độ dài đầu vào Few-shot](../figures/15_e0_few_shot_token_distribution.png)

![Hình 16, so sánh Zero-shot và Few-shot trên cùng Validation](../figures/16_e0_zero_vs_few_shot_token_length.png)

Các hình dùng số token đầu vào, gồm chỉ dẫn, cấu trúc hội thoại và truy vấn. Đây không phải số ký tự hoặc số đơn vị tách theo khoảng trắng. Giữ nguyên toàn bộ mẫu dài.

## 7. Phân tích token overhead

Tính riêng từng original_index bằng `few_shot_input_length - zero_shot_input_length`. Có đúng một giá trị phân biệt là 321 token trên cả 1583 mẫu. Nhỏ nhất, lớn nhất, trung bình và trung vị overhead đều bằng 321.

Tổng tăng thêm là 508143 token. Tỷ lệ tăng tổng token bằng `508143/127560`, tương đương 398,356068%. Hệ số tổng Few-shot/Zero-shot bằng `635703/127560 = 4,983560677328316`.

Đã kiểm tra tính cộng được trực tiếp trên token của hội thoại đầy đủ cho mọi query. Bỏ đoạn năm cặp minh họa khỏi dãy Few-shot thì phần system cộng phần query và tiền tố assistant khớp chính xác dãy Zero-shot đã lưu. Đoạn bị bỏ giống nhau ở mọi mẫu. Kết quả này xác minh overhead cố định cho snapshot và bộ ví dụ hiện tại. Ranh giới token của phần giữ lại không đổi trong dữ liệu đã đo.

Các chi phí sau được lấy bằng các lát cắt trong dãy token đầy đủ. Cột user gồm toàn bộ chỉ dẫn user và câu minh họa. Mỗi cặp có 10 token cấu trúc, gồm hai token mở lượt, hai role, hai xuống dòng sau role, hai token kết thúc và hai xuống dòng cuối lượt.

| original_index Train | Nội dung user | Tên nhãn assistant | Cấu trúc hai lượt | Tổng |
| ---: | ---: | ---: | ---: | ---: |
| 11194 | 50 | 3 | 10 | 63 |
| 4614 | 53 | 3 | 10 | 66 |
| 373 | 46 | 3 | 10 | 59 |
| 1916 | 52 | 3 | 10 | 65 |
| 4122 | 55 | 3 | 10 | 68 |
| Tổng | 256 | 15 | 50 | 321 |

Không quy riêng 256 token user thành số token của câu minh họa và số token chỉ dẫn bằng cách cộng các đoạn được mã hóa độc lập. Việc phân rã ở bảng đã bảo toàn đúng các ranh giới kiểm tra được trong hội thoại.

## 8. Phân tích độ bao phủ

Với độ dài gốc `L_i` và ngưỡng `T`, số được bao phủ là `count(L_i <= T)`. Tổng token vượt là `sum(max(L_i-T, 0))`, mức vượt lớn nhất là `max(max(L_i-T, 0))`. Tỷ lệ fixed padding giả định là `sum(max(T-L_i, 0))/(n × T)`.

Khi có mẫu dài hơn T, công thức fixed padding tương ứng với giả định chỉ chứa `min(L_i,T)` vị trí thực trong n hàng cố định T. Đây chỉ là phép tính trên độ dài. Khảo sát không thực hiện cắt chuỗi. Tỷ lệ đệm bằng 0 ở các ngưỡng quá thấp không chứng minh cấu hình đó hợp lệ.

| T | Bao phủ, mẫu | Bao phủ, % | Vượt, mẫu | Vượt, % | Tổng token vượt | Vượt lớn nhất | Fixed PAD, % |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 0 | 0.000000 | 1583 | 100.000000 | 230455 | 297 | 0.000000 |
| 384 | 0 | 0.000000 | 1583 | 100.000000 | 27831 | 169 | 0.000000 |
| 512 | 1582 | 99.936829 | 1 | 0.063171 | 41 | 41 | 21.571235 |
| 576 | 1583 | 100.000000 | 0 | 0.000000 | 0 | 0 | 30.281046 |
| 640 | 1583 | 100.000000 | 0 | 0.000000 | 0 | 0 | 37.252941 |
| 768 | 1583 | 100.000000 | 0 | 0.000000 | 0 | 0 | 47.710785 |

Độ dài nhỏ nhất bao phủ 100% Validation là 553 token. Mẫu dài nhất duy nhất có original_index 1066. Ngưỡng 512 thiếu đúng mẫu này, vượt 41 token. Bổ sung 576 và 640 vì cực đại nằm giữa 512 và 768, nhằm so sánh hai mức dự phòng sau khi quan sát độ dài, không dùng nhãn hoặc chất lượng dự đoán. Không cần khảo sát 1024 vì 768 đã bao phủ toàn bộ.

![Hình 17, tỷ lệ bao phủ theo giới hạn đầu vào](../figures/17_e0_few_shot_token_coverage.png)

## 9. Phân tích Dynamic Left Padding

Mô phỏng giữ nguyên thứ tự Validation, không shuffle, không drop_last, không bucketing. Với lô b có k_b mẫu và chiều rộng w_b bằng độ dài lớn nhất trong lô, số vị trí sau đệm là `sum(k_b × w_b)`. PAD là số vị trí trừ tổng độ dài gốc. Tỷ lệ padding bằng PAD chia số vị trí sau đệm. Chiều rộng trung bình là trung bình số học trên các lô, không trọng số theo số mẫu.

| Điều kiện | Cỡ lô | Số lô | Lô cuối | Token thực | PAD | Vị trí sau đệm | PAD, % | Rộng trung bình | Rộng lớn nhất | Vị trí lớn nhất/lô |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Few-shot | 1 | 1583 | 1 | 635703 | 0 | 635703 | 0.000000 | 401.581175 | 553 | 553 |
| Few-shot | 2 | 792 | 1 | 635703 | 7468 | 643171 | 1.161122 | 406.294192 | 553 | 1106 |
| Few-shot | 4 | 396 | 3 | 635703 | 16718 | 652421 | 2.562456 | 412.141414 | 553 | 2212 |
| Few-shot | 8 | 198 | 7 | 635703 | 26957 | 662660 | 4.067999 | 418.606061 | 553 | 4424 |
| Zero-shot | 1 | 1583 | 1 | 127560 | 0 | 127560 | 0.000000 | 80.581175 | 232 | 232 |
| Zero-shot | 2 | 792 | 1 | 127560 | 7468 | 135028 | 5.530705 | 85.294192 | 232 | 464 |
| Zero-shot | 4 | 396 | 3 | 127560 | 16718 | 144278 | 11.587352 | 91.141414 | 232 | 928 |
| Zero-shot | 8 | 198 | 7 | 127560 | 26957 | 154517 | 17.445977 | 97.606061 | 232 | 1856 |

| Cỡ lô | original_index của lô rộng nhất, giống nhau cho hai điều kiện |
| ---: | --- |
| 1 | [1066] |
| 2 | [1066, 1067] |
| 4 | [1064, 1065, 1066, 1067] |
| 8 | [1064, 1065, 1066, 1067, 1068, 1069, 1070, 1071] |

Tại cỡ lô 4, tổng token thực tăng 508143 và tổng vị trí cũng tăng 508143, còn PAD giữ nguyên 16718. Tỷ lệ PAD giảm từ 11,587352% xuống 2,562456% vì mẫu số lớn hơn. Tổng vị trí sau đệm Few-shot/Zero-shot bằng `652421/144278`, khoảng 4.521971 lần. Chi phí đầu vào tăng dù tỷ lệ PAD giảm.

Đã đệm trái thật bằng `tokenizer.pad(..., padding_side="left", return_tensors="pt")` trên toàn bộ 396 lô cỡ 4 của mỗi điều kiện. Mỗi hàng khớp dãy PAD bên trái cộng token gốc, mask là 0 cho PAD và 1 cho token gốc. Tensor chỉ ở CPU và chỉ chứa input_ids, attention_mask. Tổng đếm khớp mô phỏng. Các cỡ lô 1, 2 và 8 trong bảng chỉ là mô phỏng theo độ dài.

## 10. Đề xuất giới hạn đầu vào và batch size

**FS-11 đã phê duyệt là max_input_length=576.** Ngưỡng này bao phủ toàn bộ Validation với dự phòng 23 token trên cực đại đã đo. Ngân sách sinh riêng là max_new_tokens=16, nên đầu vào chạm trần 576 cần tổng ngữ cảnh 592. Mẫu dài nhất hiện tại cần tối đa 553 + 16 = 569 token. Cả hai nằm trong giới hạn cấu hình snapshot 32768. Ngưỡng 640 và 768 tăng phần dự phòng nhưng chưa có nhu cầu từ tập đã đo. Không suy rộng độ bao phủ này sang Test.

Với đệm động, 576 là điều kiện kiểm tra độ dài, không bắt buộc mọi lô có chiều rộng 576. Chọn 576 thay cho 640 hoặc 768 không tự làm giảm số vị trí của các lô hiện tại khi cùng dùng đệm động, giữ nguyên dữ liệu và mọi mẫu đều hợp lệ.

**FS-12 đã phê duyệt là cỡ lô khởi điểm 4, còn cần kiểm chứng GPU.** Đây là ứng viên để giữ khả năng đối chiếu với Zero-shot. Mô phỏng cho thấy lô nặng nhất tăng từ 928 lên 2212 vị trí đầu vào. Chưa có số đo VRAM hay throughput Few-shot trên GPU 6 GiB. Cỡ lô dự phòng là 2 nếu có bằng chứng thực nghiệm GPU không đáp ứng; không tự động thay đổi cỡ lô trong cùng một lần đánh giá chính thức. Bảo toàn năm ví dụ và chiều dài đầu vào. Cỡ lô 8 có lô lớn nhất 4424 vị trí và chưa có căn cứ GPU để ưu tiên.

Theo kế hoạch FS-13, bước 14.4.5 cần kiểm tra bảy mẫu đầu theo hai lô [0,1,2,3] và [4,5,6], cùng lô dài nhất [1064,1065,1066,1067]. Khi xây dựng bước kiểm thử cần xử lý lô cuối ba mẫu đúng hợp đồng. Bước 14.4.3 chưa chạy bất kỳ lô GPU nào và chưa chốt cấu hình chính thức.

## 11. Các giới hạn và kiểm chứng

Kết quả đo thực tế trên CPU gồm tokenization, cấu trúc, đối chiếu nội dung và kiểm tra đệm cỡ lô 4. Coverage, fixed padding và các bảng dynamic padding là thống kê hoặc mô phỏng. Chúng không đo độ trễ suy luận, thời gian prefill, KV cache, VRAM hay chất lượng mô hình. Chưa kiểm chứng khả năng chạy Few-shot trên RTX 4050 Laptop 6 GiB. Bộ ví dụ cố định và phân bố 2/1/2 vẫn mang các giới hạn trong [giao thức Few-shot](14_e0_few_shot_protocol.md).

[Kiểm thử mới](../tests/test_few_shot_prompt.py) có 26 ca, gồm 12 ca hội thoại và manifest, 7 ca tokenizer thật, 7 ca thống kê và bảo vệ hình đã tồn tại. Chạy đủ 122 ca cũ cùng 26 ca mới, tổng 148 ca thành công trong 50,608 giây, không có thất bại, lỗi hoặc ca bỏ qua. Đã rà soát các luồng dùng bảng Validation, notebook JSON và bộ giải mã giả trước khi chạy. Toàn bộ 23 ca cũ hoãn ở bước trước thuộc tập 122 ca đã chạy lại. Không có ca kiểm thử phải để lại do đọc Test. Các phép sửa dữ liệu phục vụ kiểm thử chỉ nằm trong thư mục tạm. Kiểm thử mô phỏng sinh không gọi Qwen.

Hai tiến trình Python độc lập từ gốc và notebooks/ cho cùng thống kê và mã băm token `f06d220868bc1adb4a48620ca97f05af8bac3bf577993c2f53dda9b166b58830`. Mã băm được cập nhật theo thứ tự zero, few và original_index, trên JSON chuẩn hóa [mode, original_index, input_ids] cộng một byte xuống dòng. Không lưu phản hồi nguồn trong báo cáo hoặc hình.

[Script khảo sát](../scripts/profile_uit_vsfc_few_shot_tokens.py) hỗ trợ `--check-only`, chỉ đo lại và in JSON đầy đủ ra stdout. Chế độ `--figures` tạo ba hình mới, từ chối khi tên đích hoặc số thứ tự đã tồn tại. Lệnh tái lập từ gốc dự án dùng dưới đây.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 scripts/profile_uit_vsfc_few_shot_tokens.py --check-only
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -v
```

Đã đối chiếu SHA-256 trước và sau của manifest, dữ liệu processed, snapshot JSON, notebook, cấu hình và toàn bộ kết quả cùng nhật ký Zero-shot hiện có. Đã kiểm tra cú pháp Python, liên kết tương đối và `git diff --check`. Ba hình dùng DejaVu Sans, bảng màu E0, PNG 300 DPI và đã được xem trực quan. Tệp báo cáo và mã mới không chứa nguyên văn năm ví dụ hoặc phản hồi Validation.

## 12. Kết luận và bước tiếp theo

Đã hoàn thành dựng và kiểm định hội thoại 12 message, khảo sát 1583 mẫu và chi phí 321 token cố định của năm ví dụ. Giữ nguyên manifest cùng dữ liệu nguồn. Đã phê duyệt FS-11 max_input_length=576 và FS-12 batch size khởi điểm 4. Chưa tạo tệp cấu hình đánh giá Few-shot chính thức.

Bước tiếp theo dự kiến là 14.4.4 với thông số đã phê duyệt. Chưa triển khai pipeline Few-shot, chưa kiểm tra GPU hoặc đánh giá chất lượng Few-shot. Giới hạn QLoRA 256 và pipeline Zero-shot được giữ nguyên. Công việc dừng ở bước 14.4.3, các thay đổi được chấp nhận để lưu trong commit thứ 22; chưa push.

FS-11 đã duyệt: max_input_length=576, max_new_tokens=16, tổng giới hạn 592 token; không truncate, Dynamic Left Padding, bảo toàn toàn bộ năm ví dụ và nội dung truy vấn. 576 là ngưỡng nhỏ nhất trong các ngưỡng khảo sát đạt 100% coverage Validation; độ dài đầu vào tối thiểu bao phủ toàn bộ Validation quan sát được là 553 token, khoảng dự phòng 23 token. Dynamic Padding chỉ đệm theo câu dài nhất từng lô, không đệm mọi mẫu lên 576 token.

FS-12 đã duyệt: batch size khởi điểm 4; dự phòng 2 nếu có bằng chứng thực nghiệm GPU không đáp ứng. Không tự động thay đổi batch size trong cùng một lần đánh giá chính thức. Chưa xác minh coverage trên Test hoặc VRAM, throughput, chất lượng Few-shot trên GPU. max_length huấn luyện QLoRA vẫn là 256. Chưa triển khai pipeline và chưa tạo tệp cấu hình đánh giá Few-shot chính thức.
