# Tiến độ Vietnamese-SLM-PEFT

**Đã hoàn thành toàn bộ đề tài tới trạng thái nộp cuối hoàn chỉnh: E0, E1 QLoRA Cảm xúc, E2 QLoRA Chủ đề 4 lớp (3 epoch + đánh giá Test 1 lần + Demo 2 Adapter), đối chứng encoder B1 (`vinai/phobert-base` 3 seed), phân tích lỗi (Bước 18), nghiên cứu cắt bỏ cấu hình QLoRA A0–A4 (Bước 19), khảo sát quy mô mô hình Qwen2.5-0.5B/1.5B/3B (Bước 20), dữ liệu tổng hợp `reports/data/` (165 tệp, 478 KiB), báo cáo chuẩn ICTU LaTeX/PDF/Word (`116/116` chỉ số khớp), 336/336 kiểm thử CPU và Đề cương 14 slide bảo vệ.**

**Kết quả chính thức đã xác minh:** Trên Test (`N = 3.166`, neo tại seed `42`), **B1 PhoBERT-base** đạt **Macro-F1 84,5317% / Accuracy 94,3462% / F1 Trung tính 61,8056%** (`1.482,6` mẫu/giây, `6,53` phút huấn luyện, checkpoint `516,95 MiB`), còn **E1 QLoRA** (chỉ `0,4827%` tham số trainable, adapter `~57,1 MiB`) đạt **Macro-F1 84,0559% / Accuracy 94,1251% / F1 Trung tính 60,6061%** — hiệu E1 − B1 là **−0,4758 điểm** (CI 95% `[−2,3507; +1,3866]` chứa 0, McNemar `p = 0,51041`), cho thấy chất lượng tương đương nhau về mặt thống kê. Xem [kết quả B1 PhoBERT](reports/17_b1_phobert_results.md), [tổng kết E1](reports/15_e1_summary.md) và [đánh giá Test cuối cùng](reports/16_final_test_evaluation.md).

## Công việc đã hoàn thành

- Thiết lập dự án trên Windows, môi trường `.venv`, GPU và kernel Jupyter. Đã lưu 118 phiên bản thư viện trong [requirements.txt](requirements.txt). Các phiên bản khớp với môi trường đã kiểm tra. `pip check` không báo xung đột.
- [Notebook 00](notebooks/00_environment_check.ipynb) có 23 ô mã, gồm một ô trống cuối cùng. Đã kiểm tra Python, PyTorch, CUDA, phép nhân ma trận trên GPU, các thư viện PEFT, NF4, ví dụ chỉ số phân loại và ma trận nhầm lẫn.
- [Notebook 01](notebooks/01_uit_vsfc_analysis.ipynb) hiện có 137 ô gồm 70 ô mã và 67 ô Markdown, với chín biểu đồ nhúng. Các mô tả bảo toàn ô tại từng mốc dưới đây áp dụng cho phiên bản ở mốc đó. Bước 10.8 đã chỉnh sửa mã và Markdown, giữ nguyên đầu ra cũ.
- Đã thu thập UIT-VSFC, kiểm tra dữ liệu thiếu, trùng lặp và mâu thuẫn nhãn, phân tích phân bố cảm xúc, độ dài, các phân vị và ngoại lệ theo IQR.
- Đã kiểm định UIT-VSFC v1, xây dựng quy trình đánh giá, kiểm thử khả năng triển khai trên GPU và đánh giá chính thức Zero-shot cùng Five-shot trên 1.583 mẫu Validation.
- Đã bổ sung [hướng dẫn tái lập](README.md), [quy tắc cho Codex](AGENTS.md), [quy tắc loại trừ Git](.gitignore) và nhật ký này. Kiểm tra trạng thái bản lưu cục bộ bằng `git status` và `git log -1` khi có commit.

## Môi trường đã kiểm tra

| Thành phần | Kết quả |
| --- | --- |
| Hệ điều hành và trình soạn thảo | Windows 64-bit, VS Code, Jupyter Notebook |
| Python | 3.12.10 trong `.venv`, ipykernel 7.4.0 |
| Phần cứng | RTX 4050 Laptop, VRAM khoảng 6 GiB, RAM 16 GB (hệ thống nhận diện 15,73 GiB) |
| GPU | Driver 621.47, compute capability 8.9, CUDA khả dụng, hỗ trợ BF16 |
| PyTorch | 2.10.0+cu128, CUDA 12.8 |
| Thư viện chính | transformers 5.27.1, peft 0.22.0, accelerate 1.16.0, bitsandbytes 0.51.0, trl 1.20.0, datasets 5.2.0 |

Ô 16 của Notebook 00 đã thử NF4 trên ma trận FP16 giả lập 1.024 × 1.024, seed 42, thiết bị `cuda:0`. Tensor trọng số giảm từ 2 MiB xuống 0,5 MiB (75%). Sai số tuyệt đối trung bình xấp xỉ 0,07281. Phép tính chưa bao gồm `quant_state`, kích hoạt hoặc trạng thái tối ưu hóa. Chưa đo mức giảm VRAM khi huấn luyện QLoRA.

## Kết quả UIT-VSFC đến bước 10.4.4

### Nguồn và chất lượng dữ liệu

- Nguồn Hugging Face `uitnlp/vietnamese_students_feedback`, nhánh `refs/convert/parquet`, revision cục bộ `2d76906157232f87e9883fa37ebfc91ffdee1f83`.
- Ba tệp tại `data/raw/uit_vsfc/default/<tập>/0000.parquet` có SHA-256 khớp metadata tải xuống. Mỗi mẫu gồm `sentence`, `sentiment` và `topic`.
- Tổng cộng **16.175 mẫu**, gồm train 11.426, validation 1.583 và test 3.166. Kết quả đã lưu cho thấy không có giá trị null hay dòng trùng toàn bộ trong từng tập.
- Đối chiếu riêng ngoài notebook cho thấy train và validation không có câu trùng nguyên văn. Kiểm tra trùng trong từng tập ở ô 12 chưa thay thế cho kiểm tra giao nhau giữa các tập.
- Có một câu xuất hiện hai lần trong train. Hai chỉ số DataFrame `11293` và `11417` cùng chủ đề giảng viên (`topic = 0`), lần lượt mang nhãn tích cực (2) và tiêu cực (0). Câu chứa cả lời khen và phê bình. Hai dòng chiếm 0,0175% tập train.
- Phương án tách hai dòng mâu thuẫn ở mục 2.1.3 đã được chấp nhận sau bước 10.6 và chưa thực hiện. Các số liệu dưới đây vẫn tính trên đủ 11.426 dòng gốc.

### Phân bố nhãn

| Nhãn | Train | Tỷ lệ train | Validation | Tỷ lệ validation |
| --- | ---: | ---: | ---: | ---: |
| 0 — Tiêu cực | 5.325 | 46,60% | 705 | 44,54% |
| 1 — Trung tính | 458 | 4,01% | 73 | 4,61% |
| 2 — Tích cực | 5.643 | 49,39% | 805 | 50,85% |

Lớp lớn nhất có số mẫu gấp 12,32 lần lớp nhỏ nhất. Lớp trung tính ít mẫu nhất ở cả hai tập. Chênh lệch tuyệt đối lớn nhất giữa tỷ lệ cùng lớp ở train và validation là khoảng 2,07 điểm phần trăm khi tính trực tiếp từ số mẫu.

### Độ dài trên tập train

| Thống kê | Ký tự | Đơn vị tách theo khoảng trắng |
| --- | ---: | ---: |
| Trung bình | 59,08 | 14,31 |
| Độ lệch chuẩn | 43,09 | 10,09 |
| Nhỏ nhất | 4 | 2 |
| Q1 | 31 | 8 |
| Trung vị | 47 | 11 |
| Q3 | 73 | 17 |
| Phân vị 90% | 110 | 26 |
| Phân vị 95% | 141 | 33 |
| Phân vị 99% | 218,75 | 52 |
| Lớn nhất | 660 | 159 |
| IQR | 42 | 9 |
| Ngưỡng dưới (Q1 − 1,5 × IQR) | −32 | −5,5 |
| Ngưỡng trên (Q3 + 1,5 × IQR) | 136 | 30,5 |
| Số mẫu vượt ngưỡng | 632 (5,53%) | 755 (6,61%) |

Phân bố lệch phải. Ô 42 xác nhận 627 mẫu vượt cả hai ngưỡng trên và 760 mẫu vượt ít nhất một ngưỡng. Hai nhóm có phần giao nhau. Hai tiêu chí này không đo số token của Qwen.

Các hình đã lưu gồm [phân bố cảm xúc](figures/01_sentiment_distribution.png), [so sánh train và validation](figures/02_train_validation_distribution.png), [histogram độ dài](figures/03_text_length_histogram.png) và [boxplot độ dài](figures/04_text_length_boxplot.png).

## Bước 10.4.5 đã hoàn thành — độ dài token trên tập train

Đã dùng `AutoTokenizer` với `Qwen/Qwen2.5-3B-Instruct`, revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`, Transformers 5.27.1. Tokenizer nhanh `Qwen2Tokenizer` có 151.643 mục cơ sở và 151.665 mục khi tính các token bổ sung. Chỉ tải `tokenizer_config.json`, `tokenizer.json` và `config.json` vào bộ nhớ đệm cục bộ.

Phần này chỉ đọc tệp train. Bảng `df_tokens` giữ đủ 11.426 phản hồi, gồm cả hai dòng mâu thuẫn nhãn. Mã hóa theo lô 256 câu với `add_special_tokens=False`, `truncation=False`, `padding=False`. Chưa thêm chỉ dẫn, khuôn hội thoại hoặc nhãn đầu ra.

- Tổng cộng 185.964 token. Trung bình 16,2755 token, độ lệch chuẩn mẫu 10,9650, nhỏ nhất 2 và lớn nhất 176. Số token trung bình cao hơn số đơn vị tách theo khoảng trắng 1,9667 đơn vị mỗi phản hồi.
- P25, P50, P75, P90, P95, P97,5, P99 và P99,5 lần lượt bằng 9, 13, 20, 29, 37, 46, 56,75 và 67,875 token. Các ví dụ ở chỉ số 0, 27 và 1930 có 6, 13 và 57 token, đều giải mã đúng câu gốc.

| Ngưỡng token | Số mẫu bao phủ | Tỷ lệ bao phủ | Số mẫu vượt |
| ---: | ---: | ---: | ---: |
| 32 | 10.556 | 92,3858% | 870 |
| 64 | 11.352 | 99,3524% | 74 |
| 96 | 11.417 | 99,9212% | 9 |
| 128 | 11.424 | 99,9825% | 2 |
| 160 | 11.425 | 99,9912% | 1 |
| 192, 256, 384 và 512 | 11.426 | 100% | 0 |

Trong 74 phản hồi vượt 64 token có 67 mẫu tiêu cực (1,2582% của lớp), 3 mẫu trung tính (0,6550%) và 4 mẫu tích cực (0,0709%). Cả hai mẫu vượt 128 token thuộc lớp tiêu cực. Chưa cắt ngắn văn bản hay đánh giá tác động đến chất lượng phân loại.

Đã lưu [histogram và KDE](figures/05_token_length_distribution.png) cùng [đường ECDF](figures/06_token_length_coverage.png) ở 300 DPI. Đếm lại từng câu độc lập cho kết quả khớp với phép đếm theo lô. Đã kiểm tra số mẫu theo lớp, tính đơn điệu của ECDF, tổng ở mỗi ngưỡng, thứ tự dòng và SHA-256 của tệp train. Không có số token bị thiếu hoặc âm. Bốn biểu đồ cũ giữ nguyên.

## Bước 10.4.6 đã hoàn thành — khảo sát độ dài chuỗi sinh nhãn

Đã dùng lại tokenizer cục bộ của Qwen2.5-3B-Instruct tại đúng revision của bước 10.4.5. Prompt cố định ở ô 67 giữ nguyên các dấu xuống dòng, kể cả sau từ “thành”. Bảng `df_sequence_lengths` chứa đủ 11.426 mẫu train theo chỉ số gốc, gồm cả hai mẫu mâu thuẫn. Chỉ dùng `sentence` để tạo yêu cầu và `sentiment` để gán câu trả lời cho lượt trợ lý.

Đã đo trực tiếp `input_ids` từ `apply_chat_template` theo lô 256 mẫu, không đệm hay cắt. Tất cả chuỗi suy luận là tiền tố của chuỗi huấn luyện tương ứng. Phần sau tiền tố có 3 token nhãn, `<|im_end|>` (151645) và ký tự xuống dòng (198). Độ dài huấn luyện tăng 69–72 token so với phản hồi gốc. Đã đối chiếu các mẫu 4117, 27 và 3754 bằng cách kết xuất văn bản rồi mã hóa với `add_special_tokens=False`.

| Dạng chuỗi | Trung bình | P50 | P95 | P99 | Lớn nhất |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phản hồi gốc | 16,2755 | 13 | 37 | 56,75 | 176 |
| Suy luận | 81,3516 | 78 | 102 | 122 | 241 |
| Huấn luyện | 86,3516 | 83 | 107 | 127 | 246 |

| Giới hạn | Bao phủ huấn luyện | Mẫu vượt | Tổng token vượt | Đệm cố định |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 0% | 11.426 | 255.389 | 0% |
| 96 | 87,1871% | 1.464 | 18.463 | 11,7337% |
| 128 | 99,0985% | 103 | 1.716 | 32,6552% |
| 160 | 99,8950% | 12 | 261 | 46,0445% |
| 192 | 99,9825% | 2 | 67 | 55,0283% |
| 256 | 100% | 0 | 0 | 66,2689% |
| 384 | 100% | 0 | 0 | 77,5126% |
| 512 | 100% | 0 | 0 | 83,1345% |

Các ngưỡng nhỏ nhất trong danh sách đạt 99%, 99,5%, 99,9% và 100% lần lượt là 128, 160, 192 và 256. Ở mức 128, có 90 mẫu tiêu cực, 3 trung tính và 10 tích cực vượt ngưỡng. Hai mẫu vượt 192 đều thuộc lớp tiêu cực.

Đã kiểm tra các bảng theo ngưỡng và lớp, tính đơn điệu, tổng số vị trí đệm, SHA-256 của tập train và sáu hình cũ. Hai hình mới ở 300 DPI gồm [so sánh độ dài chuỗi](figures/07_sequence_length_comparison.png) và [phân tích giới hạn độ dài](figures/08_max_length_analysis.png).

## Bước 10.5 đã hoàn thành — kiểm tra giao nhau giữa các tập UIT-VSFC

Đã nối mục 2.5 (ô 90–108) và chỉ chạy 9 ô mã mới trong kernel riêng của `.venv`. Giữ nguyên 89 ô trước, đầu ra và metadata so với `3b6ecdcb`. Chỉ đọc cột `sentence` từ ba tệp Parquet chính thức, gồm 11.426 mẫu Train, 1.583 Validation và 3.166 Test. Test chỉ phục vụ kiểm tra tính toàn vẹn và giao nhau, chỉ báo cáo thống kê tổng hợp.

- Không có khóa chung hay bản ghi bị ảnh hưởng trong cả ba giao đôi và giao ba, trước và sau chuẩn hóa. Số khóa riêng biệt lần lượt là 11.425, 1.583 và 3.166 ở cả hai cách so sánh. Không tạo hình 09 vì mọi số đếm giao đều bằng 0.
- Hàm `normalize_for_audit` dùng NFC, chữ thường, thu gọn khoảng trắng và bỏ khoảng trắng trước dấu câu thông dụng. Đã kiểm tra tính lũy đẳng trên 16.175 câu và đối chiếu phép giao bằng bảng tần số. Đây chỉ là khóa kiểm tra.
- TF-IDF ký tự 3–5, L2, float64, scikit-learn 1.10.0, chỉ fit trên Train. Có 79.320 đặc trưng, không có câu dưới ba ký tự và có một vector bằng 0 trên Test. Tích ma trận thưa theo lô 128 hàng, loại cặp cùng khóa chuẩn hóa. Lần chạy ở bước 10.5 mất 6,227 giây, trong đó so sánh cosine mất 1,737 giây.

| Cặp tập | ≥ 0,90 | ≥ 0,95 | ≥ 0,98 | ≥ 0,99 |
| --- | ---: | ---: | ---: | ---: |
| Train – Validation | 41 | 1 | 0 | 0 |
| Train – Test | 82 | 6 | 0 | 0 |
| Validation – Test | 15 | 2 | 0 | 0 |

[Hình 10](figures/10_near_duplicate_similarity.png) ở 300 DPI thể hiện số cặp bản ghi theo bốn ngưỡng cố định. Một bản ghi có thể xuất hiện trong nhiều cặp. Đã kiểm tra điểm từng cặp đạt ngưỡng, tính duy nhất, tính đơn điệu, số liệu trên hình và SHA-256 của ba Parquet cùng tám hình cũ. Chỉ minh họa nội dung Train – Validation.

Cách diễn đạt phổ biến có thể tạo điểm cao tự nhiên. Sự tương đồng ký tự chưa chứng minh rò rỉ, đồng nghĩa hay cùng nhãn. Phép kiểm tra có thể bỏ sót câu diễn đạt lại và không đánh giá được cosine của vector 0. Giữ nguyên toàn bộ dữ liệu, cách chia và cấu hình nghiên cứu. Chưa quyết định loại mẫu.

## Bước 10.6 đã hoàn thành — kiểm tra mâu thuẫn nhãn trên Train

Mục 2.6 (ô 109–126) dùng riêng 11.426 bản ghi Train. Đã chạy tám ô mã mới và ô 95 định nghĩa `normalize_for_audit` trong kernel `.venv`. Bảo toàn 108 ô đầu, đầu ra, metadata và chín hình so với `21ef4c2b`. SHA-256 của Parquet Train trước và sau đều là `7545fbab6bcebf2ee8bc529d455edb6ce626f71354c24e0422e9f2832806311a`.

- **Quan sát.** Trước và sau chuẩn hóa đều có 11.425 nội dung, gồm 11.424 nội dung xuất hiện một lần và một nhóm trùng có nhãn cảm xúc mâu thuẫn. Hai bản ghi 11293 (tích cực) và 11417 (tiêu cực) chiếm 0,017504% Train, cùng chủ đề 0. Không có nhóm gộp, nhóm mâu thuẫn mới, bản ghi mới bị ảnh hưởng hay mâu thuẫn chủ đề. Đã đối chiếu từng nhóm bằng phép gom nhóm và các tập hợp lập độc lập theo index.
- **Mô phỏng trong bộ nhớ.** Tách cả nhóm còn 11.424 mẫu (99,982496%), gồm 5.324 tiêu cực, 458 trung tính và 5.642 tích cực. Tỷ lệ lần lượt là 46,603641%, 4,009104% và 49,387255%. Tỷ số giữa lớp lớn nhất và nhỏ nhất giảm từ 12,320961 xuống 12,318777. Đã kiểm tra từng dòng giữ lại, tổng mẫu và tỷ lệ lớp.
- **Căn cứ lựa chọn.** Câu có cả lời khen và phê bình, không đủ căn cứ chọn một trong hai nhãn. Tách cả nhóm trong mô phỏng làm thay đổi rất ít tỷ lệ từng lớp. Chưa có kết quả thực nghiệm để kết luận phương án này cải thiện Macro-F1.

## Bước 10.7 đã hoàn thành — tổng kết phân tích khám phá UIT-VSFC

Ở bước 10.7, mục 2.7 (ô 127–137) gồm 11 ô Markdown, 10 tiểu mục và 9 bảng. Đã kiểm tra JSON, thứ tự đề mục, cấu trúc bảng và đối chiếu toàn bộ 126 ô cũ cùng metadata với `61e40d73`. Giữ nguyên chín biểu đồ nhúng, không chạy lại ô mã.

- Đã đối chiếu số đếm Validation trong nhật ký với quy mô tập và tỷ lệ ở ô 26. Chênh lệch lớn nhất tính từ số đếm là 2,07 điểm phần trăm. Đọc riêng cột `sentence` của Train ngoài notebook xác nhận 627 mẫu vượt cả hai ngưỡng IQR và 760 mẫu vượt ít nhất một ngưỡng. Ô 41 lưu số đếm riêng từng tiêu chí. Ô 42 bổ sung ở bước 10.8 lưu cả giao và hợp.
- Giữ quyết định tách nhóm mâu thuẫn khi tiền xử lý, bảo toàn phân bố tự nhiên và dùng chung Train đã xử lý. Quy mô 11.424 mẫu chỉ là mô phỏng. Không loại mẫu chỉ vì IQR hoặc gần trùng. Giữ giới hạn khởi điểm 256 token, đệm động và Macro-F1 làm chỉ số chính. Chưa tạo dữ liệu đã xử lý hoặc đo hiệu quả huấn luyện.

## Bước 10.8 đã hoàn thành — rà soát Notebook 01 và tài liệu

Mốc đối chiếu là `41f5aa32`. Trước khi sửa có 137 ô (69 mã, 68 Markdown). Đã bỏ ô Markdown 43 cũ hoàn toàn trống, chuyển tiêu đề 2.4 lên trước hai ví dụ và thêm ô mã 42. Giữ ID, metadata, số lần thực thi và đầu ra của 136 ô được giữ lại. Không sửa thủ công kết quả cũ.

- **Cấu trúc và nội dung.** Đã bổ sung nguồn, phạm vi, vai trò từng tập và hướng dẫn thiết lập. Sửa tiêu đề 2.31, loại đánh số trùng, chuẩn hóa thuật ngữ, phân biệt đơn vị khoảng trắng với từ và token. Từ số đếm Train và Validation, chênh lệch lớn nhất là 2,068544 điểm phần trăm, hiển thị 2,07. Mục 2.6.8 ghi quyết định tách cả nhóm 11293 và 11417 trong tương lai. Quy mô 11.424 chỉ là mô phỏng.
- **Mã nguồn.** Thay đường dẫn cố định và các cách tìm gốc riêng lẻ bằng thiết lập chung ở ô 2–3. Tách biến đếm theo câu và theo lớp, bỏ khởi tạo lại DataFrame, dùng chung hàm định dạng và lưu hình mới. Tách thiết lập đồ họa hình 10. Dùng ba Parquet đã xác minh SHA-256 và đúng thư mục tokenizer cục bộ. README cập nhật tiến độ, chín hình, quyết định và hướng dẫn chuẩn bị có cờ tải mặc định tắt.
- **Thực thi giới hạn.** Kernel riêng của `.venv` đọc trực tiếp Train, chỉ chạy mã phụ thuộc 33, 40, 41 và ô 42. Kết quả thật theo index gồm 632 ngoại lệ ký tự, 755 ngoại lệ theo khoảng trắng, 627 chung, 5 chỉ theo ký tự, 128 chỉ theo khoảng trắng và 760 thuộc hợp (6,651497%). Kiểm tra bao hàm – loại trừ đạt. Mục 2.7.4 tham chiếu ô 42.
- **Kiểm tra.** JSON và ID hợp lệ, 70 ô mã phân tích được bằng AST, không phát hiện tham chiếu toàn cục thiếu qua kiểm tra tĩnh. Đã kiểm tra 70 tiêu đề có số, 11 bảng Notebook và bốn bảng README. Không có đầu ra lỗi. Kiểm tra ngoài kernel tìm đúng thư mục gốc từ gốc và `notebooks/`, báo lỗi ở thư mục cha. Đã kiểm tra ba tệp JSON đúng thư mục revision, chưa nạp tokenizer. SHA-256 của Notebook 00, ba Parquet, chín PNG và `requirements.txt` không đổi. Không thay đổi thiết kế hoặc áp dụng tiền xử lý.
- **Giới hạn.** IPython cảnh báo về quyền đặt thuộc tính thư mục security/pid và kết nối TCP không mã hóa. Git cảnh báo chuyển LF sang CRLF khi xử lý tệp sau này.
- **Tài liệu tham khảo UIT-VSFC.** Đã dẫn bài báo của Nguyen và cộng sự (KSE 2018, IEEE, tr. 19–24) tại ô 1, bổ sung mục 3 ở ô 137 và cập nhật README. Đã đối chiếu tên bài, năm tác giả, số trang và [DOI 10.1109/KSE.2018.8573337](https://doi.org/10.1109/KSE.2018.8573337) với [DBLP](https://dblp.org/rec/conf/kse/NguyenNNTN18.html). IEEE Xplore yêu cầu xác minh JavaScript. Nguồn tải Parquet vẫn là Hugging Face tại revision `2d76906157232f87e9883fa37ebfc91ffdee1f83`. Chỉ sửa hai ô Markdown, giữ nguyên mã và đầu ra sau bước 10.8.

## Bước 10.9 đã hoàn thành — kiểm tra tái lập ngày 17/12/2026

Nguồn `9dbec50f12029fe92269617b88c2b31e8038be94`, Git sạch. Một lần chạy riêng theo [quy trình ngoại tuyến](README.md) với `.venv\Scripts\python.exe` của dự án, Python 3.12.10 trên Windows. Từ lúc khởi động đến khi đóng kernel mất 126,061 giây, gồm cả lưu bản sao. Kernel cấp số 1–70 theo thứ tự vật lý, kể cả ô 11–12 và 40–42. Không có lỗi ô hay cảnh báo trong đầu ra. Giữ 137 ID, 67 ô Markdown và chín hình nhúng. Chỉ sửa cách in đường dẫn ở ô 3, 4, 91, 111 trước khi chạy và cập nhật trạng thái ô 1. Ô 4 chỉ báo xác minh Parquet.

- Cả ba tập khớp 11.426 / 1.583 / 3.166, không thiếu giá trị hoặc trùng cả dòng. Bảo toàn index. Phân bố nhãn Train và Validation khớp, IR Train 12,320961, chênh lệch lớn nhất 2,07 điểm phần trăm.
- Trung bình 59,08 ký tự và 14,31 đơn vị theo khoảng trắng. Ngưỡng IQR 136 và 30,5 cho 632 và 755 ngoại lệ, giao 627, riêng 5 và 128, hợp 760.
- Qwen2.5-3B-Instruct từ ba JSON cục bộ tại `aa8e72537993ba99e69dfaafa59ed015b17504d1`. Mã hóa đủ Train, giữ prompt, kiểm tra tiền tố và năm token trả lời kèm kết thúc. Tổng gốc / suy luận / huấn luyện là 185.964 / 929.523 / 986.653. Các phân vị khớp. Số mẫu vượt 128 / 160 / 192 / 256 là 103 / 12 / 2 / 0. Đệm cố định tại 256 chiếm 66,2689%. Giữ cấu hình đã chọn.
- Không giao nguyên văn hay sau chuẩn hóa. TF-IDF chỉ fit Train, 79.320 đặc trưng, vector 0 lần lượt 0 / 0 / 1. Cosine từ 0,90 có 138 cặp, từ 0,95 có 9, từ 0,98 và 0,99 đều không có. So sánh mất 1,504 giây trong tổng 3,879 giây của mục 2.5.
- Trước và sau chuẩn hóa chỉ có nhóm 11293 và 11417. Mô phỏng còn 11.424 mẫu, IR 12,318777, giữ 99,982496%. Chưa loại dòng hay tạo dữ liệu processed.
- Văn bản đầu ra chỉ khác ở đường dẫn, nhật ký tải, thanh tiến độ và thời gian. Console kiểm tra ban đầu dùng CP1258 gây lỗi in tiếng Việt, đã chuyển tiến trình sang UTF-8. ipykernel cảnh báo TCP chưa mã hóa dù giới hạn loopback và có xác thực. ZeroMQ dùng thêm luồng selector qua Tornado trên Windows.
- Tạo đủ chín PNG, không có hình 09. Giải mã thành công ở 299,9994 DPI. Kiểm tra tiêu đề, trục, chú thích, dấu tiếng Việt và dữ liệu không thấy chồng chữ nghiêm trọng. Hình 01–04 và 10 trùng từng byte. Hình 05–08 dùng DejaVu Sans theo mã, metadata cùng Matplotlib 3.11.2, khác kích thước và pixel sau quy đổi về cùng kích thước. Chưa xác định chính xác nguyên nhân kết xuất hoặc thử trên máy khác.

### SHA-256 tại mốc nguồn và bản kiểm tra

Các tệp gốc ngoài Notebook 01, README và nhật ký được giữ nguyên. Cột cuối cho PNG là kết quả xuất riêng.

| Tệp | SHA-256 ban đầu | Bản kiểm tra |
| --- | --- | --- |
| `notebooks/00_environment_check.ipynb` | `2439382b2f0eb13fb87eb4775b0ba5667bfc3c855cd2f795251317e3e17baedf` | Trùng |
| `notebooks/01_uit_vsfc_analysis.ipynb` | `144f1d03150b1834082fd115e8ab5c2e5033d90731b6b7c24a5d4854f7d5e642` | `53e7057cc016646eec935a23a473e39f665956ff09f6e96bb5f445b5681b4a29` |
| `data/raw/uit_vsfc/default/test/0000.parquet` | `74a223204066690a2d6b6c3dac85178e8acc43b0a7f2b11e25e52d5837911e78` | Trùng |
| `data/raw/uit_vsfc/default/train/0000.parquet` | `7545fbab6bcebf2ee8bc529d455edb6ce626f71354c24e0422e9f2832806311a` | Trùng |
| `data/raw/uit_vsfc/default/validation/0000.parquet` | `68b0a7c97ced26c8c971e0a996719a345e7897870e8d3ea0d319cdce16b90514` | Trùng |
| `figures/01_sentiment_distribution.png` | `c2d330d7d42c54dd51c85d6c5f32ee820708caacecc17e31b83534e5858770d0` | Trùng |
| `figures/02_train_validation_distribution.png` | `446e01aaa5ae6dae2dec9e1d30ad04a6f881bf09e2ab5ecd024749ef1d677a29` | Trùng |
| `figures/03_text_length_histogram.png` | `0a764cd65ae07ca79c74079abf6f931b5a1e506e04f36f1431530a09109a2ba9` | Trùng |
| `figures/04_text_length_boxplot.png` | `519273eefbd8480fbf0505047b6a57d3368086eba54a911fe2c7e38426b23f4b` | Trùng |
| `figures/05_token_length_distribution.png` | `10678f698d64cb6a6d469e9ce353145eb774217e03c473839f44b45617755945` | `3bb5df8c6f700f532fc8a98de7ff76c46e10320893efc5dcdea851b1de77d14b` |
| `figures/06_token_length_coverage.png` | `7bf21feb315b6a08f5628489d97f9db316b750ecf776845d7bfac649d752e09d` | `88d04e7107ff28d5d7d68b3127b88ce10b3deab4b62781e5bbe7a660fc802d43` |
| `figures/07_sequence_length_comparison.png` | `9ef9bd9b478ac753c65723c25a7575f01b25b54448add47fd77d5421c6eb4721` | `4fadcddd3a53784b27cf5b63afb1c98e0d603b8d4f21e192d06ab6f202116e01` |
| `figures/08_max_length_analysis.png` | `8ab2a3b13eb77640e95bac2554f0aabeb37306952c31583ccc3b1c82b3f79ec0` | `2bbebb4eac679dddb09df51a791c6a5f721afcc476f055d18a26b7766c38501f` |
| `figures/10_near_duplicate_similarity.png` | `485f4ecd5e973cec3084e2620eb71672c5dc78ad5ae3d8fc3b69f5063f399008` | Trùng |
| `requirements.txt` | `4d969687aca6d4ea89140042bf742f1a43e50f7f8c43d1e4b4ea27fac84d4553` | Trùng |
| `README.md` | `8b46f9979cda1c70660d2634ac74af42f848747157b66ad553abf2e09ef58c90` | `7b942461120b2539d4f814b62c61445a16bcde475203c7657fa15120e7dd1e97` |
| `AGENTS.md` | `da9f4196127fd045b0be793e578843aef6f62d9628b8a049fa55b0e744dbaca4` | Trùng |
| `.gitignore` | `daf0ba6135365d61e2656b707f25790c9b00acacd57ebff6ae9336d9128c68cd` | Trùng |

## Quyết định nghiên cứu đã thống nhất

### Xử lý mâu thuẫn nhãn trong các thực nghiệm chính trên UIT-VSFC

**Đã quyết định sau bước 10.6, áp dụng tại bước 11.4 và lưu tại bước 11.11.** Hai bản ghi mâu thuẫn nằm riêng trong `data/processed/uit_vsfc/v1/text/train_conflicts.parquet`.

- Khi tiền xử lý chính thức, nhóm các bản ghi Train theo nội dung chuẩn hóa bằng `normalize_for_audit` ở bước 10.5. Nếu một nhóm có nhiều giá trị `sentiment` khác nhau, tách toàn bộ nhóm khỏi Train và lưu riêng cùng index gốc để truy vết và phân tích định tính. Không tự ý sửa nhãn.
- Với dữ liệu hiện tại, chỉ một nhóm thỏa tiêu chí, gồm hai index `11293` và `11417`. Theo mô phỏng ở bước 10.6, Train dự kiến còn 11.424 trong 11.426 mẫu, bảo toàn 99,982496%. Số mẫu tiêu cực, trung tính và tích cực lần lượt là 5.324, 458 và 5.642. Imbalance Ratio dự kiến là 12,318777.
- Giữ nguyên dữ liệu gốc, Validation và Test. Không loại mẫu chỉ vì gần trùng lặp hoặc vượt ngưỡng IQR.
- Dùng cùng một tập Train đã xử lý để so sánh các phương pháp. Giữ phân bố nhãn tự nhiên của tập này, không thực hiện oversampling hoặc undersampling trong các thực nghiệm chính.

### Cấu hình khởi điểm cho phân loại cảm xúc UIT-VSFC với Qwen2.5-3B-Instruct

- Chọn `max_length = 256` cho **chuỗi huấn luyện hoàn chỉnh**. Dùng đệm động (Dynamic Padding) đến độ dài của chuỗi dài nhất trong từng batch.
- Giữ nguyên prompt khảo sát tại bước 10.4.6, gồm `SYSTEM_PROMPT`, `USER_PROMPT` và các dấu xuống dòng trong ô 67 của [Notebook 01](notebooks/01_uit_vsfc_analysis.ipynb).
- Đã tạo nhãn **Completion-only Loss** ở bước 11.9. Giám sát tên lớp và EOS Assistant, bỏ qua prompt và xuống dòng sau EOS. Đã kiểm thử hàm mất mát với logits giả lập trên CPU.
- Nếu cần cắt ngắn, chỉ giới hạn nội dung phản hồi. Giữ nguyên chỉ dẫn, nhãn đầu ra và token kết thúc, sau đó dựng lại hội thoại và kiểm tra độ dài toàn chuỗi.
- Giữ nguyên phân bố nhãn tự nhiên và dùng **Macro-F1** làm chỉ số đánh giá chính. Chỉ cân nhắc phương án dự phòng `max_length = 192` khi thực nghiệm cho thấy giới hạn bộ nhớ.

**Căn cứ lựa chọn.** Trên 11.426 mẫu train, chuỗi huấn luyện dài trung bình 86,3516 token, trung vị 83, P95 bằng 107, P99 bằng 127 và dài nhất 246 token. Ngưỡng 128 bao phủ 99,0985% và ngưỡng 192 bao phủ 99,9825%. Ngưỡng 256 là mức nhỏ nhất trong danh sách khảo sát bao phủ 100% mẫu. Đệm cố định (Fixed Padding) tại 256 sẽ dành 66,2689% tổng số vị trí cho phần đệm. Đệm động cho phép các lô có chuỗi ngắn dùng ít vị trí hơn.

**Phạm vi áp dụng.** Quyết định dựa trên phân tích độ dài dữ liệu. Chưa có thực nghiệm huấn luyện xác nhận cấu hình này tối ưu về VRAM, thời gian huấn luyện hay chất lượng mô hình. Cần đo lại độ dài và đánh giá lại lựa chọn khi thay đổi tokenizer, mô hình, prompt hoặc bộ dữ liệu.

### Quy ước dữ liệu và đánh giá

- Dùng `sentence` làm đầu vào, `sentiment` làm đích. Giữ quy ước 0 = Tiêu cực, 1 = Trung tính, 2 = Tích cực và phân bố nhãn tự nhiên trong các thực nghiệm chính.
- Chọn **Macro-F1** làm chỉ số chính cho UIT-VSFC. Báo cáo thêm Accuracy, Precision, Recall, F1 từng lớp và ma trận nhầm lẫn. Chú ý lớp trung tính.
- Giữ nguyên cách chia dữ liệu chính thức và dữ liệu gốc. Dùng train để xây dựng quy trình và validation để chọn cấu hình. Không dùng test để chọn mô hình, siêu tham số hoặc ngưỡng tiền xử lý.
- Giữ các phản hồi ngắn có ý nghĩa. Không tự động loại mẫu dài vì vượt IQR. Ghi nhận quyết định tiền xử lý và số mẫu bị ảnh hưởng trước khi so sánh các phương pháp.

## Vấn đề còn mở và việc cần chỉnh sửa sau này

Số ô bên dưới tính từ 1, gồm cả Markdown.

| Vị trí | Vấn đề và hướng xử lý |
| --- | --- |
| Notebook 00, ô 20–21 | Ví dụ dùng 0 tích cực và 2 tiêu cực, đảo với UIT-VSFC. Thống nhất tên lớp trước khi dùng lại. Điểm số từ bốn mẫu minh họa không đại diện cho kết quả mô hình. |
| Notebook 00, các ô cài đặt và ô 22 | Chạy toàn bộ có thể cài lại gói và ghi đè `requirements.txt`. Các cảnh báo kết nối, NumPy và IProgress thuộc lần thiết lập ban đầu. Các ô sau đã nhập được NumPy và ipywidgets. |
| Notebook 00 | Đường dẫn gốc vẫn cố định trên máy ban đầu. Chưa chỉnh sửa Notebook 00. |
| Tiền xử lý | Khi áp dụng quyết định sau bước 10.6, đối chiếu số mẫu thực tế với mô phỏng và ghi lại nơi lưu Train đã xử lý cùng các bản ghi tách riêng. |
| Kết quả tổng hợp và Demo | **Đã giải quyết ở bước 21:** [scripts/export_summary_data.py](scripts/export_summary_data.py) đã xuất 145 tệp tổng hợp nhỏ (`416,58 KiB < 5 MB`, lọc sạch đường dẫn cá nhân và tên máy, không chứa `predictions.jsonl` hay trọng số) vào [reports/data/](reports/data/) kèm [manifest.json](reports/data/manifest.json); [demo/app.py](demo/app.py) ưu tiên đọc từ `reports/data/` rồi mới tới `results/`. |
| Phân phối Best adapter | **Đã giải quyết ở bước 21:** [scripts/package_adapter.py](scripts/package_adapter.py) đã đóng gói best adapter E1 (3B) thành `dist/e1_qwen3b_qlora_best_adapter.zip` (`52,94 MiB`, thư mục `dist/` nằm trong `.gitignore`), ghi mã băm SHA-256 của tệp zip và từng tệp bên trong vào [reports/data/adapter_checksums.json](reports/data/adapter_checksums.json) kèm hướng dẫn giải nén & kiểm tra trong [README.md](README.md). |

## Bước 11.1 đã hoàn thành — khởi tạo cấu hình tiền xử lý UIT-VSFC

Từ mốc `29a1a0e7`, đã tạo [Notebook 02](notebooks/02_uit_vsfc_preprocessing.ipynb) gồm 10 ô Markdown và 5 ô mã. Kế thừa prompt ô 67, revision tokenizer ô 46 của Notebook 01, thứ tự nhãn và Macro-F1. Giữ giới hạn 256 token, dự phòng 192 và đệm động theo lô. Các số 11.426 / 1.583 / 3.166 và 11.424 mẫu Train sau khi tách nhóm mâu thuẫn là kỳ vọng từ EDA.

Đã chạy tuần tự 5/5 ô mã trên mỗi kernel mới của `.venv` (Windows, Python 3.12.10), một lần từ gốc và một lần từ `notebooks/`. Lưu đầu ra lần thứ hai, số thực thi 1–5. Cả hai lần xác định đúng gốc, tìm thấy ba Parquet và kiểm tra cấu hình thành công. Không có đầu ra lỗi. Cảnh báo TCP chưa mã hóa trên loopback và luồng selector của ZeroMQ xuất hiện ở tiến trình kiểm tra.

Ở bước 11.1 chỉ kiểm tra sự tồn tại của tệp.

## Bước 11.2 đã hoàn thành — đọc và kiểm tra dữ liệu gốc UIT-VSFC

Đã bổ sung mục 3.1–3.8 vào [Notebook 02](notebooks/02_uit_vsfc_preprocessing.ipynb), giữ nguyên 15 ô đầu. Kernel mới của `.venv` chạy ngoại tuyến 12/12 ô mã theo thứ tự từ thư mục `notebooks/`. Notebook có 19 ô Markdown và 12 ô mã. Không có đầu ra lỗi. Tiến trình kiểm tra vẫn có hai cảnh báo hạ tầng như bước 11.1.

- SHA-256 tính theo khối 1 MiB trước và sau khi đọc đều khớp ba mã ở bước 10.9. Đọc riêng bằng `pandas.read_parquet`, giữ thứ tự và chỉ số gốc. Train 11.426, Validation 1.583 và Test 3.166, tổng 16.175 mẫu.
- Mỗi bảng có ba cột riêng biệt, chỉ số dòng duy nhất. Kiểu dữ liệu là `str` cho sentence và `int64` cho sentiment, topic. Không có giá trị thiếu, văn bản rỗng, chỉ chứa khoảng trắng hoặc sai kiểu. Không có mã cảm xúc ngoài 0–2 hay mã chủ đề ngoài 0–3.
- Số mẫu tiêu cực, trung tính và tích cực lần lượt là 5.325 / 458 / 5.643 trên Train và 705 / 73 / 805 trên Validation, khớp EDA. Test chỉ được kiểm tra tính toàn vẹn và hợp lệ.

Ở bước 11.2 chưa chuẩn hóa, tách nhóm mâu thuẫn, tạo dữ liệu processed hay khởi tạo tokenizer. Train 11.424 mẫu vẫn là dự kiến.

## Bước 11.3 đã hoàn thành — chuẩn hóa văn bản tiếng Việt

Mục 4 của [Notebook 02](notebooks/02_uit_vsfc_preprocessing.ipynb) giữ nguyên 31 ô trước, bổ sung 9 ô Markdown và 6 ô mã. Đã chạy 18/18 ô mã từ kernel mới của `.venv` ngoại tuyến. Hai hàm đều đạt 17/17 ca kiểm thử, kể cả từ chối đầu vào sai kiểu. Không có lỗi ô. Cảnh báo hạ tầng Jupyter giống bước 11.1.

- Tạo ba bản sao sâu trong bộ nhớ. Giữ chỉ số gốc trong `original_index`. Hàm `normalize_for_audit` kế thừa thân hàm ô 95 của Notebook 01 để tạo khóa đối chiếu. Hàm `normalize_for_model` áp dụng NFC, bỏ khoảng trắng hai đầu và thu gọn tab cùng khoảng trắng ngang, giữ xuống dòng bên trong để hạn chế thay đổi dấu hiệu cảm xúc.
- Train giữ 11.426 mẫu, 5 mẫu thay đổi (0,043760%) do khoảng trắng ngang, 11.421 mẫu giữ nguyên. Tổng ký tự 675.104 → 675.099, trung bình 59,084894 → 59,084457. Validation giữ 1.583 mẫu, 89.221 ký tự, trung bình 56,361971. Không có thay đổi do NFC hoặc bỏ khoảng trắng hai đầu, không có nhóm mới đồng nhất trên từng tập này.
- Test giữ 3.166 mẫu. Cả ba tập giữ nguyên dữ liệu gốc, nhãn, thứ tự và index. Không có giá trị thiếu hay văn bản rỗng. Đầu vào mô hình đạt NFC, cả hai hàm lũy đẳng trên dữ liệu. SHA-256 ba Parquet không đổi.

Ở bước 11.3 chưa tách nhóm mâu thuẫn, ghi dữ liệu processed hoặc khởi tạo tokenizer. Cần đo lại độ dài token và độ bao phủ khi mã hóa.

## Bước 11.4 đã hoàn thành — tách nhóm mâu thuẫn cảm xúc trên Train

Mục 5 của [Notebook 02](notebooks/02_uit_vsfc_preprocessing.ipynb) dùng `groupby` theo `sentence_audit` và `transform("nunique")` trên sentiment để đánh dấu mọi thành viên của nhóm có nhiều nhãn. Không dùng topic hoặc index để chọn mẫu. Cả 15 ca kiểm thử đều đạt. Đã chạy ngoại tuyến 25/25 ô mã từ kernel mới của `.venv`, giữ nguyên 46 ô trước. Không có lỗi ô. Hai cảnh báo hạ tầng như bước 11.1.

Trong 11.425 khóa phân biệt chỉ có một nhóm lặp, gồm index 11293 (tích cực) và 11417 (tiêu cực). Kết quả khớp bước 10.6. Không có nhóm mâu thuẫn bổ sung theo `sentence_model`. Phản hồi có cả khen và phê bình, chưa xác nhận nhãn nào sai.

| Chỉ tiêu | Train ban đầu | Train sau tách |
| --- | ---: | ---: |
| Tổng mẫu | 11.426 | 11.424 |
| Tiêu cực | 5.325 | 5.324 |
| Trung tính | 458 | 458 |
| Tích cực | 5.643 | 5.642 |
| IR | 12,320961 | 12,318777 |

Đã tạo trong bộ nhớ `df_train_clean` (99,982496%) và `df_train_conflicts` (2 dòng, 0,017504%). Hai phần không giao nhau, ghép lại khôi phục chính xác Train. Các bảng gốc, bảng làm việc, Validation, Test và ba Parquet không đổi. Chưa ghi dữ liệu processed. Các phương pháp chính sẽ dùng cùng Train sau tách. Bước 11.5 chưa triển khai.

## Bước 11.5 đã hoàn thành — kiểm tra chất lượng sau tiền xử lý

Mục 6 của [Notebook 02](notebooks/02_uit_vsfc_preprocessing.ipynb) giữ nguyên 63 ô trước. Kernel mới của `.venv` chạy ngoại tuyến thành công 32/32 ô mã. Notebook có 47 ô Markdown. Bảng kiểm định có 21 điều kiện bắt buộc đạt và 6 kết quả mô tả. Không có lỗi ô. Cảnh báo hạ tầng như bước 11.1.

- Train 11.424, Validation 1.583 và Test 3.166, tổng 16.173 mẫu thực nghiệm. Cả 16.175 dòng kể cả hai dòng tách riêng đều khớp nội dung, nhãn và thứ tự nguồn. Đề xuất dùng cặp `(split, original_index)` khi lưu. SHA-256 ba Parquet không đổi.
- Bốn bảng đúng cấu trúc, không có lỗi văn bản, chuẩn hóa hay miền nhãn. Train sau tách không còn nhóm trùng theo ba cột gốc hoặc từng khóa văn bản, không còn mâu thuẫn theo hai khóa chuẩn hóa. Cả chín phép giao chính xác đều bằng 0. Chưa loại trừ gần trùng hoặc các dạng rò rỉ khác.
- Theo thứ tự tiêu cực, trung tính, tích cực, Train có 5.324 / 458 / 5.642 mẫu, Validation có 705 / 73 / 805. IR Train 12,318777. Chênh lệch tuyệt đối lớn nhất 2,067950 điểm phần trăm ở lớp tiêu cực.

Dữ liệu đủ điều kiện chuyển sang xây dựng prompt và mã hóa với `sentence_model`. Chỉ dùng `sentence_audit` để kiểm tra. Các bước 11.1–11.5 đã được lưu tại `e23c5d44`.

## Bước 11.6 đã hoàn thành — xây dựng Prompt và khuôn hội thoại

Mục 7 của [Notebook 02](notebooks/02_uit_vsfc_preprocessing.ipynb) giữ nguyên 79 ô trước. Kernel mới của `.venv` chạy ngoại tuyến 41/41 ô mã, không có đầu ra lỗi. Notebook có 57 ô Markdown. Cảnh báo TCP loopback và luồng selector như bước 11.1.

- Dùng Qwen2Tokenizer nhanh của `Qwen/Qwen2.5-3B-Instruct` với Transformers 5.27.1, snapshot cục bộ `aa8e72537993ba99e69dfaafa59ed015b17504d1`. Đối chiếu revision với ô 46 và so sánh chính xác hai prompt, ánh xạ nhãn với ô 67 của Notebook 01. Giữ nguyên khuôn mặc định.
- `build_inference_messages` chỉ nhận phản hồi. `build_training_messages` thêm tên lớp ở lượt trợ lý. `render_inference_prompt` và `render_training_prompt` gọi `apply_chat_template` với `tokenize=False`. Minh họa Train theo index nhỏ nhất mỗi lớp (2, 6, 0 theo thứ tự ID).
- 22/22 ca kiểm thử đạt. Không phát hiện token đặc biệt trong phản hồi hai tập. Cả 11.424 mẫu Train đạt kiểm tra vai trò, nội dung, tiền tố chuỗi và hậu tố. Cả 1.583 mẫu Validation đạt kiểm tra suy luận. Không tạo hội thoại Test. DataFrame, ba tệp Parquet và ba JSON tokenizer không đổi.

Ở bước 11.6 chỉ kiểm tra chuỗi văn bản trước khi mã hóa hàng loạt.

## Bước 11.7 đã hoàn thành — mã hóa và kiểm định chuỗi token

Mục 8 của [Notebook 02](notebooks/02_uit_vsfc_preprocessing.ipynb) giữ nguyên 98 ô trước. Kernel mới của `.venv` chạy ngoại tuyến thành công 50/50 ô mã, 69 ô Markdown. Không có đầu ra lỗi. Cảnh báo hạ tầng như bước 11.1. Dùng lại tokenizer mục 7. Kết quả trực tiếp là BatchEncoding chỉ có input_ids, mỗi mẫu là danh sách số nguyên. Kiểm tra miền ID theo toàn bộ từ vựng, thứ tự token đặc biệt và giải mã giữ nguyên khoảng trắng. Cả 20 ca kiểm thử đạt.

Đã kiểm tra 37.438 chuỗi, không có chuỗi rỗng hoặc PAD. Mọi hội thoại mã hóa trực tiếp bằng khuôn đều khớp cách mã hóa văn bản đã kết xuất với `add_special_tokens=False`. Hai bảng `train_tokens` và `validation_tokens` dùng original_index trong bộ nhớ. Không mã hóa Test.

| Tập và dạng chuỗi | Mẫu | Tổng token | Trung bình | P50 | P95 | P99 | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train, phản hồi | 11.424 | 185.905 | 16,273197 | 13 | 37 | 56,77 | 176 |
| Train, suy luận | 11.424 | 929.334 | 81,349265 | 78 | 102 | 122 | 241 |
| Train, huấn luyện | 11.424 | 986.454 | 86,349265 | 83 | 107 | 127 | 246 |
| Validation, phản hồi | 1.583 | 24.551 | 15,509160 | 13 | 35 | 53 | 167 |
| Validation, suy luận | 1.583 | 127.560 | 80,581175 | 78 | 100 | 118 | 232 |

Tái dựng đúng mốc Notebook 01 theo index. Tách hai mẫu giảm lần lượt 54 / 184 / 194 token ở ba dạng Train. Năm thay đổi khoảng trắng giảm thêm 5 token ở mỗi dạng. Mức 256 bao phủ 100% chuỗi Train và đầu vào Validation. Mức 192 có 2 chuỗi huấn luyện và 1 đầu vào Validation vượt ngưỡng. Chưa đệm hay cắt.

Tiền tố khớp 11.424/11.424. Sau khi tách hậu tố theo độ dài suy luận, thu được ID tiêu cực `[45351, 124634, 129541]`, trung tính `[1282, 2185, 128439]`, tích cực `[51, 125531, 129541]`. Cả ba kết thúc bằng EOS 151645 và xuống dòng 198. Các bảng nguồn, ba Parquet và ba JSON tokenizer không đổi.

Ở bước 11.7 chưa tạo attention mask hoặc nhãn huấn luyện. Nếu cắt phản hồi phải dựng lại chuỗi và kiểm tra lại tiền tố. Khi suy luận cần dự trù ngân sách sinh riêng.

## Bước 11.8 đã hoàn thành — xây dựng Input IDs và Attention Mask

Mục 9 của [Notebook 02](notebooks/02_uit_vsfc_preprocessing.ipynb) giữ nguyên 119 ô trước. Kernel mới của `.venv` chạy ngoại tuyến 58/58 ô mã, không có đầu ra lỗi. Notebook có 81 ô Markdown. Cảnh báo hạ tầng giống bước 11.1.

- Dùng lại `checked_ids` trong `validate_sequence`. Các hàm `base_features`, `build_attention_mask`, `build_training_features` và `build_inference_features` tạo danh sách ID và mặt nạ độc lập. Đạt 21/21 ca kiểm thử.
- Hai danh sách bản ghi có `input_ids`, `attention_mask` và metadata `original_index`, `prompt_length`, `sequence_length`. Riêng `train_features` có thêm `completion_length`. Nhãn tham chiếu Validation nằm trong `df_validation_work`.
- Train có 11.424 mẫu, 986.454 token (929.334 prompt và 57.120 completion), tổng mặt nạ 986.454, dài nhất 246. Validation có 1.583 mẫu, 127.560 token suy luận, tổng mặt nạ 127.560, dài nhất 232. Mọi đầu vào Validation đều khớp `encode_inference`.
- Cả 13.007 mẫu giữ thứ tự và index, 26.014 danh sách độc lập, không có PAD, chuỗi rỗng, cắt ngắn hoặc vượt 256. Các bảng nguồn, ID, khuôn, từ vựng, Parquet và ba JSON tokenizer không đổi. Ước tính đệ quy các đối tượng Python có thể truy cập từ hai tập là 46,349 MiB (Train riêng 41,108, Validation riêng 5,248). Đây không phải bộ nhớ tăng thêm hoặc VRAM.

Chưa tạo đặc trưng Test, ghi dữ liệu processed, tạo nhãn huấn luyện hay tính mất mát. Bước 11.9 cần dùng ranh giới theo từng mẫu, phân biệt EOS, xuống dòng và vị trí đệm khi xác định phần tính mất mát.

## Bước 11.9 đã hoàn thành — nhãn huấn luyện và Completion-only Loss

Mục 10 của [Notebook 02](notebooks/02_uit_vsfc_preprocessing.ipynb) bổ sung 23 ô, giữ nguyên mã, Markdown, ID và thứ tự 139 ô trước. Kernel Jupyter mới của `.venv` chạy tuần tự ngoại tuyến 66/66 ô mã, không có đầu ra lỗi. Notebook có 96 ô Markdown. Lần đầu Windows khóa lịch sử IPython tạm khi đóng kernel trước khi lưu. Lần chạy lại dùng lịch sử trong bộ nhớ. Cảnh báo TCP và luồng selector như bước 11.1.

- `build_completion_labels` đối chiếu tiền tố suy luận của từng mẫu, tìm EOS duy nhất trong completion và giải mã tên lớp theo sentiment nguồn. Giám sát toàn bộ tên lớp để học câu trả lời và EOS 151645 để học điểm dừng. Gán `IGNORE_INDEX = -100` cho prompt và xuống dòng 198 sau EOS vì đây là ký tự phân cách lượt. Vị trí đệm sau này cũng sẽ nhận -100.
- `build_labeled_training_features` sao chép ID và attention mask, thêm labels cùng vị trí và supervised_token_count. Chỉ tạo `train_labeled_features` trong bộ nhớ. Không đưa metadata vào đối số dự kiến của mô hình. Không tạo nhãn huấn luyện cho Validation hay đặc trưng Test.
- Đọc mã Transformers 5.27.1 trong `.venv`. Đường mặc định từ Qwen2ForCausalLM tới ForCausalLMLoss ghép logits ở vị trí t với đích ở t+1. Không dịch labels khi lưu.
- Đạt 29/29 ca thử. Với PyTorch 2.10.0+cu128 trên CPU, seed 42 và từ vựng giả lập 8 ID, Cross-Entropy bằng 2,624278 khi dùng ignore_index, khi chỉ chọn đích hợp lệ và khi đổi logits ở các hàng bị bỏ qua. Tăng và giảm logit đúng 2 đơn vị lần lượt cho loss 1,069331 và 4,532970. Gradient trực tiếp ở các hàng bị bỏ qua bằng 0. Logits tại 2 và 4 dự đoán nhãn đầu tiên và EOS tại 3 và 5.

| Phần chuỗi Train | Số token | Số đích tính loss |
| --- | ---: | ---: |
| Prompt | 929.334 | 0 |
| Tên lớp | 34.272 | 34.272 |
| EOS Assistant | 11.424 | 11.424 |
| Xuống dòng sau EOS | 11.424 | 0 |
| Tổng | 986.454 | 45.696 |

Trong 57.120 token completion, mỗi mẫu đóng góp đúng 4 đích. Trên toàn chuỗi, 4,632350% vị trí được giám sát và 940.758 vị trí bị bỏ qua (95,367650%). Sau dịch, 45.696 trong 975.030 cặp dự đoán đóng góp vào loss (4,686625%). Tổng đích theo thứ tự tiêu cực, trung tính, tích cực là 21.296, 1.832 và 22.568.

Kiểm định trên 11.424 mẫu không phát hiện lỗi. Hai index 11293 và 11417 vẫn bị tách. Có 60.286 danh sách độc lập giữa ba tập đặc trưng. DataFrame, bảng token, hai tập đặc trưng ban đầu, ba Parquet, cache và Notebook 00–01 không đổi.

Chính sách ban đầu chưa được chứng minh tối ưu. Prompt vẫn cung cấp ngữ cảnh và có thể tham gia lan truyền gradient. Tỷ lệ mục tiêu thấp không đồng nghĩa chi phí giảm tương ứng. Chưa chạy forward, huấn luyện thật hoặc đo Macro-F1. Bước tiếp theo là 11.10.

## Bước 11.10 đã hoàn thành — Data Collator và đệm động

Mục 11 của [Notebook 02](notebooks/02_uit_vsfc_preprocessing.ipynb) bổ sung 25 ô. Giữ nguyên cả 162 ô trước, gồm cả đầu ra. Kernel mới của `.venv` chạy ngoại tuyến 77/77 ô mã, không có đầu ra lỗi. Có 110 ô Markdown. Cảnh báo TCP và luồng selector như bước 11.1.

- `collate_training_batch` đệm phải với PAD của tokenizer (151643), attention mask bằng 0 và labels bằng -100. Giữ nguyên nhãn bước 11.9, kể cả EOS Assistant (151645). `collate_inference_batch` đệm trái, chỉ xuất ID và mặt nạ, giữ token thực ở cột cuối. Cả hai chỉ cần trường mô hình, trả tensor torch.long trên CPU và giữ nguyên phía đệm của tokenizer.
- Đệm đến độ dài lớn nhất từng lô. Giữ giới hạn 256, chưa dùng ngưỡng dự phòng 192, không làm tròn lên bội số, không cắt hay ghép chuỗi. Đạt 35/35 ca thử.
- DataLoader dùng cỡ lô 4, shuffle=False, drop_last=False và num_workers=0. Đã kiểm tra lô đầu, giữa, cuối và khôi phục chính xác mọi hàng theo thứ tự gốc. Validation kết thúc bằng lô 3 mẫu. Train giữ 34.272 token tên lớp và 11.424 EOS. Số vị trí bỏ qua tăng từ 940.758 lên 1.072.036, đúng bằng phần đệm thêm.

| Tập | Mẫu | Lô | Độ rộng lô | Token thực | Đệm | Tổng vị trí |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 11.424 | 2.856 | 77–246 | 986.454 | 131.278 | 1.117.732 |
| Validation | 1.583 | 396 | 73–232 | 127.560 | 16.718 | 144.278 |

Khảo sát 24 cấu hình từ độ dài Train, dùng cùng một hoán vị seed 42. Bảng ghi tỷ lệ đệm (%). Đệm cố định 256 cần 2.924.544 vị trí, gồm 1.938.090 PAD. Ở cỡ lô 4 theo thứ tự gốc, kết quả khớp DataLoader, sử dụng 88,2550% vị trí và giảm 1.806.812 vị trí (61,7810%) so với đệm cố định.

| Cỡ lô | Cố định | Thứ tự gốc | Xáo trộn | Xếp theo độ dài |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 66,2698 | 0,0000 | 0,0000 | 0,0000 |
| 2 | 66,2698 | 5,7239 | 5,7252 | 0,0101 |
| 4 | 66,2698 | 11,7450 | 11,8072 | 0,0334 |
| 8 | 66,2698 | 17,6737 | 17,6731 | 0,0772 |
| 16 | 66,2698 | 23,4984 | 23,4357 | 0,1726 |
| 32 | 66,2698 | 28,6039 | 28,8888 | 0,3759 |

Đã xuất và kiểm tra trực quan [Hình 11](figures/11_padding_strategy_comparison.png) và [Hình 12](figures/12_dynamic_padding_efficiency.png) ở 320 DPI. Ảnh nhúng trùng từng byte với PNG. SHA-256 của chín hình cũ, Notebook 00–01, ba Parquet và năm tệp cache không đổi.

Giữ đệm động. Sắp xếp toàn cục chỉ là tham chiếu. Chưa chọn cỡ lô huấn luyện, kiểm chứng generate(), đo VRAM, thời gian hay khả năng chạy GPU 6 GB. Nhóm 11.6–11.10 đã được lưu tại commit thứ mười `477d1bab`.

## Bước 11.11 đã hoàn thành — lưu trữ và kiểm định UIT-VSFC v1

Mục 12 của [Notebook 02](notebooks/02_uit_vsfc_preprocessing.ipynb) bổ sung 22 ô, giữ nguyên 187 ô ở commit `477d1bab`, kể cả đầu ra. Kernel mới của `.venv` chạy tuần tự ngoại tuyến 86/86 ô mã, không có đầu ra lỗi. Notebook có 123 ô Markdown. Cảnh báo TCP và luồng selector như bước 11.1.

Lần xuất đầu vào `data/processed/uit_vsfc/v1/` dùng pandas 3.1.2, PyArrow 26.0.1 và Zstandard. Git bỏ qua cả bảy đường dẫn. Đã ghi trong thư mục tạm cùng ổ đĩa, đọc lại, đối chiếu toàn bộ bản ghi và kiểm tra DataLoader trước khi đổi tên thư mục. Nếu v1 đã tồn tại, notebook chỉ kiểm tra và tái sử dụng khi tương đương, dừng nếu khác biệt.

| Tệp trong v1 | Dòng | Cột | Byte |
| --- | ---: | ---: | ---: |
| `text/train.parquet` | 11.424 | 6 | 944.801 |
| `text/validation.parquet` | 1.583 | 6 | 133.893 |
| `text/train_conflicts.parquet` | 2 | 6 | 3.840 |
| `qwen2_5_3b_instruct/train.parquet` | 11.424 | 8 | 380.293 |
| `qwen2_5_3b_instruct/validation.parquet` | 1.583 | 5 | 49.876 |
| `metadata.json` | — | — | 5.915 |
| `checksums.sha256` | — | — | 555 |
| Tổng | | | 1.519.173 |

Tổng 1,448796 MiB. Schema phiên bản 1 dùng original_index int64. Ba bảng văn bản giữ sentence, sentence_audit, sentence_model dạng string và sentiment, topic dạng int32. Hai bảng token giữ input_ids list<int32>, attention_mask list<int8>, prompt_length và sequence_length int32. Riêng Train thêm labels list<int32>, completion_length và supervised_token_count int32. Chưa đệm hoặc cắt. Nhãn tham chiếu Validation truy xuất qua original_index trong bảng văn bản. Không xuất Test.

Đối chiếu từng trường và thứ tự của năm bảng đều khớp, không có null. Index 11293 và 11417 chỉ nằm trong nhóm mâu thuẫn của Train. Tổng ID và tổng mặt nạ đều bằng 986.454 trên Train và 127.560 trên Validation. Độ dài lớn nhất lần lượt 246 và 232, bao phủ 100% ở ngưỡng 256. Train có 929.334 token prompt, 57.120 completion, 34.272 token tên lớp, 11.424 EOS được giám sát, 45.696 đích và 940.758 vị trí bỏ qua.

DataLoader CPU cỡ lô 4, giữ thứ tự và lô cuối, num_workers=0. Train có 2.856 lô, 1.117.732 vị trí, 131.278 PAD, 45.696 đích và 1.072.036 vị trí bỏ qua. Validation có 396 lô, 144.278 vị trí và 16.718 PAD. Khớp toàn bộ bộ đếm ở mục 11.8.

Metadata UTF-8 ghi revision, ba SHA-256 nguồn, cấu hình prompt, tokenizer, loss, đệm, schema và môi trường. SHA-256 khuôn hội thoại là `cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f`. Sáu mã SHA-256 trong danh mục đều khớp sau khi công bố. Danh mục không tự băm. Xem đầy đủ tại mục 12.11. Hai notebook trước, 11 PNG, ba Parquet gốc và năm tệp cache không đổi.

Kiểm tra đọc lại của bước 11.11 xác nhận độ trung thực khi lưu trong cùng phiên. Các phép kiểm tra độc lập và tái sử dụng được thực hiện ở bước 11.12.

## Bước 11.12 đã hoàn thành — tái lập quy trình tiền xử lý UIT-VSFC

Đã bổ sung mục 13 và 14 của [Notebook 02](notebooks/02_uit_vsfc_preprocessing.ipynb) bằng 15 ô Markdown. Tổng 224 ô gồm 86 ô mã và 138 ô Markdown. Giữ nguyên 209 ô cũ và đầu ra. Bản trước khi thêm báo cáo có SHA-256 `0a30d8d4fd4eb606001ac83d3f444a4dd6f1b09a171b5be378df01e574e16146`. Mã bước 11.11 chưa commit, nền Git là `477d1bab`.

| Kiểm tra | Giây | Kết quả |
| --- | ---: | --- |
| A, đọc đĩa và mã hóa độc lập | 45,85 | 6/6 mã băm khớp. Đúng schema, chỉ số, văn bản, nhãn và tất cả chuỗi Train, Validation |
| B, có sẵn v1 | 138,09 | 86/86 ô mã, tái sử dụng cả bảy tệp, giữ SHA-256 và thời gian sửa, không tạo bản dư |
| C, chưa có v1 | 178,59 | 86/86 ô mã, tự tạo bảy tệp trùng từng byte với bản chính |
| DataLoader từ tiến trình riêng | 12,34 | Khôi phục chính xác 13.007 mẫu sau đệm, số liệu khớp bước 11.10 |

B và C dùng hai kernel mới trên Windows, ngoại tuyến, CPU, vùng tạm riêng và bản sao Git cục bộ không liên kết cứng. Sao chép trình khởi chạy cùng pyvenv.cfg và đọc thư viện đã cài trong .venv qua tệp .pth. Không sửa mã notebook. Cả hai chạy đủ số thực thi 1–86. Thời gian tính từ khởi động kernel đến hết ô mã cuối. Các tiến trình có chạy đồng thời. Đã dọn bản sao tạm.

So khớp từng trường theo thứ tự và từng phần tử danh sách của cả năm Parquet. Không có khác biệt metadata. Kiểm tra riêng từng danh mục. Cả hai lần tạo lại hình 11–12 đều trùng số liệu của bảng 24 cấu hình, kích thước, DPI, pixel và SHA-256. A xác nhận Train sạch 11.424/11.426 (99,982496%), tỷ số mất cân bằng 12,318777 và 45.696 đích. DataLoader cỡ lô 4 dùng lại bảy định nghĩa hàm từ notebook. Train có 1.117.732 vị trí, 131.278 PAD, 1.072.036 nhãn -100. Validation có 144.278 vị trí, 16.718 PAD.

Sáu bản thử thiếu Parquet, sai hash, khác revision tokenizer, khác MAX_LENGTH, sai một nhãn và sai schema đều bị từ chối, không bị ghi đè. Bốn ca cuối đã cập nhật checksum để kiểm tra nội dung. Thử thêm prompt, revision dữ liệu và hash gốc sai cũng bị từ chối. Mục 12.8 chấp nhận commit tổ tiên. V1 không lưu thời gian. Với cùng tập khóa provenance, giá trị created_at khác nhau được chấp nhận trong thử nghiệm mô phỏng. Thêm khóa này chỉ ở tệp lưu bị từ chối do thay đổi schema.

Chưa kiểm tra trên máy khác hoặc môi trường thư viện khác. Chưa huấn luyện, đo Macro-F1 hoặc đánh giá Test. Đã cập nhật [README](README.md) với cách tái tạo và đọc v1. Kết thúc giai đoạn 11 trong phạm vi cấu hình đã kiểm tra. Chưa stage hay commit.

## Bước 12.1–12.3 — cấu hình và khả năng tái lập trên CPU

Đã chấp nhận 12 quyết định kiến trúc của bước 12.1 theo xác nhận của người dùng. Hoàn thành 12.2 và 12.3 trên nền `74f8ed4d`. Các tệp triển khai chưa stage hoặc commit.

- [src/config.py](src/config.py) đọc JSON UTF-8, kiểm tra schema bằng Pydantic, tổng hợp cấu hình và tách riêng việc đối chiếu metadata v1. SHA-256 dùng JSON sắp khóa, loại đường dẫn, tên lần chạy và thông tin môi trường.
- [uit_vsfc.json](configs/datasets/uit_vsfc.json) giữ ba nhãn theo thứ tự Tiêu cực, Trung tính, Tích cực và Macro-F1. [qwen2_5_3b.json](configs/models/qwen2_5_3b.json) dùng Qwen/Qwen2.5-3B-Instruct, revision tokenizer theo v1, revision trọng số còn null. Chỉ cho phép tài nguyên cục bộ, tắt trust_remote_code.
- [uit_vsfc_smoke.json](configs/experiments/uit_vsfc_smoke.json) dùng độ dài 256, dự phòng 192, đệm động bên phải khi huấn luyện và bên trái khi suy luận. Completion-only Loss giám sát tên nhãn và EOS của assistant, ignore_index = -100. Cỡ lô 4 chỉ dùng thử DataLoader CPU. Chưa tạo thư mục kết quả hoặc chọn siêu tham số huấn luyện.
- [src/utils/reproducibility.py](src/utils/reproducibility.py) dùng seed nguyên từ 0 đến 2³² − 1. Seed chính 42 cho Python, NumPy và PyTorch CPU. Data seed 42 dùng bộ sinh riêng. Seed phân bổ rank và few-shot còn null. Chế độ nghiêm ngặt là tùy chọn. Cấu hình thử tắt thuật toán xác định bắt buộc, cuDNN deterministic và benchmark. PYTHONHASHSEED và CUBLAS_WORKSPACE_CONFIG đều chưa đặt. PYTHONHASHSEED cần thiết lập trước khi khởi động Python.

Trên Windows, Python 3.12.10 trong `.venv`, Pydantic 2.14.4, NumPy 2.5.5 và PyTorch 2.10.0+cu128, lệnh `.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v` đạt 24/24 trong 5,492 giây. Gồm 16 ca [cấu hình](tests/test_config.py) và 8 ca [tái lập](tests/test_reproducibility.py). DataLoader dùng dữ liệu giả lập và num_workers=0, kiểm tra seed_worker riêng.

Hai tiến trình chạy từ gốc và `notebooks/` cùng khớp metadata v1, tái lập chuỗi của cả ba bộ sinh và cho cùng SHA-256 cấu hình `6c76657dc658b1cf02431ede2af248d2b3f3854c728599f122e30cd2817ece91`. Từ notebooks cần thêm gốc vào sys.path của tiến trình để import src. Không khởi tạo CUDA. Chỉ kiểm tra sự hiện diện của danh mục checksum, chưa kiểm lại nội dung Parquet ở bước này. Chưa xác minh đa tiến trình DataLoader, Linux, GPU hoặc môi trường khác. Seed không bảo đảm kết quả giống tuyệt đối giữa các nền tảng.

## Bước 12.4–12.5 đã hoàn thành — đọc UIT-VSFC v1 và đệm động

Người dùng đã chấp nhận 12.2–12.3. Giữ nguyên mã, cấu hình và kiểm thử của hai bước trước trên nền `74f8ed4d`. Thêm gói [src/data](src/data/__init__.py), chưa stage hoặc commit.

- [processed.py](src/data/processed.py) xác minh danh mục, 6/6 SHA-256, metadata và 5/5 schema Parquet. Kiểm tra thứ tự original_index, đối chiếu nhãn Train với token tên lớp ở ô 145 của Notebook 02, EOS, xuống dòng, masking và độ dài. Hai chỉ số 11293 và 11417 thuộc train_conflicts, không vào Train. `load_processed(config)` trả hai Dataset chưa đệm và bảng `validation_labels[original_index]` riêng. Không đọc Test.
- [collators.py](src/data/collators.py) đệm động trên CPU bằng torch.long. TrainingCollator đệm phải, giữ nguyên labels và che PAD bằng -100. GenerationCollator đệm trái, chỉ trả input_ids và attention_mask. Cả hai dùng cấu hình smoke và bỏ metadata khỏi đầu ra.

Lệnh `.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v` đạt 38/38 trong 19,787 giây trên Windows, gồm 24 ca cũ, 9 ca [đọc dữ liệu](tests/test_processed.py) và 5 ca [collator và tích hợp](tests/test_collators.py). Thử lỗi trên bản sao tạm hoặc mẫu độc lập. Đã kiểm tra từ gốc và thử tải hai tập, đệm hai lô từ notebooks/ với gốc trong sys.path.

DataLoader CPU dùng seed và data_seed 42, batch_size 4, shuffle=False, num_workers=0, drop_last=False. Khôi phục và đối chiếu với Parquet từng mẫu sau bỏ đệm, khớp 13.007/13.007. Mọi số đếm khớp Notebook 02.

| Tập | Mẫu | Lô | Token thực | Vị trí sau đệm | PAD | Dài nhất | Đích | Labels = -100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 11.424 | 2.856 | 986.454 | 1.117.732 | 131.278 | 246 | 45.696 | 1.072.036 |
| Validation | 1.583 | 396 | 127.560 | 144.278 | 16.718 | 232 | — | — |

Chỉ xác minh bản v1 và tokenizer đã chốt, không mã hóa lại văn bản. Chưa chạy đa worker, GPU, Trainer hoặc generate. Chưa triển khai 12.6, chờ rà soát trước khi commit.

## Bước 12.6 đã hoàn thành — đánh giá phân loại UIT-VSFC

Các bước 12.2–12.5 đã được chấp nhận và lưu ở commit thứ 12 `14c05924`. Thêm [gói đánh giá](src/evaluation/__init__.py), [classification.py](src/evaluation/classification.py) và [kiểm thử](tests/test_classification.py). Chưa stage hoặc commit bước 12.6.

- `parse_completion` chỉ nhận nội dung trả lời đã decode, không cắt prompt. Chuẩn hóa NFC, strip và casefold rồi khớp toàn chuỗi theo DatasetConfig. Giữ dấu tiếng Việt, dấu câu và khoảng trắng bên trong. Không suy diễn, tìm chuỗi con hay chuyển chữ số thành nhãn. Chuỗi rỗng, nhiều nhãn hoặc kèm giải thích trả về -1. Sai kiểu gây TypeError.
- `evaluate_texts` và `evaluate_ids` giữ mọi dự đoán -1 trong mẫu số và tính sai, tăng FN của lớp thật. Macro-F1 là trung bình F1 trên đúng ba lớp 0 Tiêu cực, 1 Trung tính, 2 Tích cực, kể cả lớp vắng mặt. Dùng zero_division=0. Ma trận 3 × 4 có hàng là lớp thật, cột là lớp dự đoán theo cùng thứ tự và cột cuối Không hợp lệ. Kết quả xuất JSON không làm tròn.
- Ví dụ sáu mẫu tính tay khớp Accuracy 4/6, F1 từng lớp 2/3, 1/2, 1, Macro-F1 13/18 và tỷ lệ không hợp lệ 1/6.

**Dự đoán mô phỏng để kiểm thử**, không phải kết quả thực nghiệm mô hình. Dùng 1.583 nhãn Validation v1, support 705, 73, 805. Đã đối chiếu ma trận và kiểm tra ghép nhãn theo original_index khi xáo trộn với data_seed 42.

| Mô phỏng | Accuracy | Macro-F1 | Tỷ lệ không hợp lệ |
| --- | ---: | ---: | ---: |
| Đúng toàn bộ | 1 | 1 | 0 |
| Luôn Tích cực | 805/1583 | 1610/(2388 × 3) | 0 |
| Toàn bộ không hợp lệ | 0 | 0 | 1 |

Python trong .venv, NumPy 2.5.5 và scikit-learn 1.10.0. Lệnh `.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v` đạt 57/57 trong 7,176 giây tính theo unittest, gồm 38 ca cũ và 19 ca mới. Không đọc Test, không chạy mô hình hoặc GPU. Chưa xác minh đầu ra sinh thật. Dừng trước 12.7.

## Bước 12.7–12.8 — đo tài nguyên và quản lý lần chạy

Người dùng đã chấp nhận 12.6. Giữ nguyên phần 12.6 chưa commit trên nền `14c05924`. Hoàn thành kiểm thử CPU cho hai module mới với psutil 7.2.2 và PyTorch 2.10.0+cu128 trong .venv.

- [resources.py](src/utils/resources.py) đo giây bằng perf_counter cho nạp mô hình, tiền xử lý, huấn luyện, đánh giá và suy luận. RAM hệ thống và RSS tiến trình lấy ở hai đầu khoảng đo. Chênh lệch RSS bằng cuối trừ đầu, chưa đo đỉnh RSS. Bộ nhớ CUDA do PyTorch quản lý trả null trên CPU. Chỉ thử đồng bộ, đặt lại đỉnh và đọc các bộ đếm CUDA bằng mock. Không đo tổng VRAM thiết bị.
- Đếm tham số theo numel và requires_grad, bỏ trùng đối tượng Parameter dùng chung. Chưa xác minh trọng số đóng gói 4-bit hay QLoRA. Tốc độ bằng từng số đếm chia số giây, giữ riêng mẫu, token không đệm, token sinh và token được giám sát. Dung lượng logic tính bằng byte, MiB và GiB chia lần lượt cho 2²⁰ và 2³⁰. Tách tệp trọng số adapter chuẩn khỏi tổng thư mục.
- [experiment.py](src/utils/experiment.py) dùng start_run với thư mục gốc chỉ định, nhóm smoke hoặc E0–E4. Mỗi run có định danh riêng. Lưu config.json, metadata.json, metrics.json, resources.json trong results/<experiment_id>/<run_id>/ và events.jsonl trong logs/<experiment_id>/<run_id>/. JSON thay thế nguyên tử từng tệp, nhật ký nối dòng. Chỉ hỗ trợ một tiến trình ghi. Metadata có SHA-256 cấu hình, Git, môi trường, seed, thời gian UTC và trạng thái running, completed hoặc failed. Chỉ lưu loại ngoại lệ, không lưu thông báo thô. Không truyền bí mật vào các trường tự do.

**Kiểm thử tích hợp mô phỏng trong TemporaryDirectory.** Cấu hình uit_vsfc_smoke, seed 42, nn.Linear(4, 3) có 15 tham số. Khi đóng băng trọng số còn 3 tham số được huấn luyện (20%). Dự đoán tổng hợp có 2/3 đúng và 1 không hợp lệ. Đã đọc lại các bản ghi, xác minh run thành công và run cố ý gây RuntimeError, giữ ngoại lệ gốc kể cả khi ghi sự kiện lỗi thất bại. Không phải kết quả Qwen hoặc PEFT. Không ghi vào results/ hay logs/ chính thức.

Lệnh `.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v` đạt 77/77 trong 18,792 giây theo unittest, gồm 57 ca cũ, 10 ca [tài nguyên](tests/test_resources.py) và 10 ca [quản lý run](tests/test_experiment.py). Chưa đo GPU thật, huấn luyện hoặc chạy suy luận Qwen. Chưa stage hay commit. Dừng trước 12.9.

## Bước 12.9–12.10 — tích hợp CPU và kiểm định tái lập

Nhóm 12.6–12.8 đã được chấp nhận và lưu ở commit thứ 13 `afb8767e`. Đã hoàn thành hai bước cuối của giai đoạn 12 trên Windows 64-bit, Python 3.12.10 trong .venv, PyTorch 2.10.0+cu128 chạy CPU, NumPy 2.5.5, PyArrow 26.0.1, scikit-learn 1.10.0, psutil 7.2.2 và Pydantic 2.14.4.

[Kiểm thử tích hợp](tests/test_pipeline_integration.py) dùng cấu hình smoke, seed và data_seed 42, lô 4, shuffle=False, num_workers=0, drop_last=False. Xác minh sáu SHA-256 qua load_processed, đối chiếu từng mẫu trước và sau collator, đúng số liệu 12.4–12.5 ở bảng trên. Train có 11.424 mẫu và 45.696 đích, Validation có 1.583 prompt với lô cuối ba mẫu. Giữ phân bố tự nhiên. Chỉ dùng original_index của Validation để nối nhãn, kể cả khi xáo trộn. Không đọc tập Test.

Tiếp tục dùng Qwen/Qwen2.5-3B-Instruct, revision tokenizer `aa8e72537993ba99e69dfaafa59ed015b17504d1`, model_revision null, độ dài 256 và dự phòng 192, đệm động, Completion-only Loss và Macro-F1 chính. Chưa mở rộng schema. Khi xây dựng E0–E4 chính thức phải đưa phương pháp PEFT, siêu tham số, cấu hình sinh và mọi thông số ảnh hưởng đến kết quả vào cấu hình tính SHA-256. Chỉ ghi chúng vào metadata riêng sẽ không làm thay đổi research_hash hiện tại.

**Bốn kịch bản mô phỏng phục vụ kiểm thử, không phải số đo chất lượng Qwen.** Tính lại độc lập theo từng ô ma trận và support 705, 73, 805. Kịch bản hỗn hợp dùng random.Random(42) chọn đều từ [0, 1, 2, -1] theo thứ tự Validation, biểu diễn -1 bằng chuỗi “Tích cực.”.

| Mô phỏng | Accuracy | Macro Precision | Macro Recall | Macro-F1 | Weighted-F1 | Không hợp lệ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Đúng toàn bộ | 1 | 1 | 1 | 1 | 1 | 0 |
| Luôn Tích cực | 0,508528 | 0,169509 | 0,333333 | 0,224735 | 0,342852 | 0 |
| Toàn bộ không hợp lệ | 0 | 0 | 0 | 0 | 0 | 1.583 |
| Hỗn hợp | 0,243841 | 0,322967 | 0,228360 | 0,235601 | 0,310354 | 407 |

Hai run thành công có ID riêng, giữ nguyên từng byte của run trước. Run cố ý gây RuntimeError ghi failed, giữ ngoại lệ gốc và không lưu nội dung lỗi. Kiểm tra UTC, đọc lại bốn JSON và events.jsonl trong TemporaryDirectory. VRAM null. Hai thư mục results/ và logs/ chính thức vẫn trống.

### Tái lập ngoại tuyến

Đặt PYTHONHASHSEED trước khi mở từng tiến trình, bật HF_HUB_OFFLINE, HF_DATASETS_OFFLINE và TRANSFORMERS_OFFLINE. Hai tiến trình seed 42 từ gốc và notebooks/ khớp mã băm cấu hình `6c76657dc658b1cf02431ede2af248d2b3f3854c728599f122e30cd2817ece91`, thứ tự xáo trộn, original_index, nhãn tham chiếu, bản ghi nguồn, input_ids, attention_mask, labels, tensor sau đệm, thống kê token, dự đoán và toàn bộ chỉ số kể cả ma trận. SHA-256 của bốn báo cáo đánh giá chuẩn hóa là `e037483f2f00a7c28cc7ce9771b77deffdbab018783bf9f769842a6bbc2905c7`.

Tiến trình thứ ba đổi seed, data_seed và PYTHONHASHSEED sang 43 trong bộ nhớ và môi trường tiến trình. Mã băm cấu hình, hoán vị, dự đoán hỗn hợp và chỉ số thay đổi. Dữ liệu, nhãn và lô không xáo trộn giữ nguyên. Không yêu cầu trùng ID, UTC, thời gian hoặc RAM. Khoảng đo evaluation gồm duyệt lô, kiểm tra, băm và đánh giá mô phỏng, không gồm tải dữ liệu. RSS chỉ đo hai đầu, không phải đỉnh.

| Thư mục | Seed | Giây | RSS đầu (byte) | RSS cuối (byte) |
| --- | ---: | ---: | ---: | ---: |
| Gốc | 42 | 2,428972 | 683515904 | 685551616 |
| notebooks/ | 42 | 2,328331 | 676712448 | 678846464 |
| Gốc | 43 | 2,361658 | 683962368 | 685494272 |

Lệnh `.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v` đạt 79/79 trong 14,707 giây theo unittest, gồm 77 ca cũ và 2 ca tích hợp mới. SHA-256 trước và sau khớp 33 tệp gồm ba notebook, bảy tệp v1, requirements.txt, src, configs và kiểm thử cũ. [README](README.md) đã bổ sung hướng dẫn. Chỉ thêm /results/ vào .gitignore. git check-ignore --no-index xác nhận 16 đường dẫn cần bỏ qua và 10 đường dẫn cần giữ.

Mốc tiếp theo là **giai đoạn 13**, chưa triển khai. Còn phải xác minh trọng số, khả năng chạy trên GPU 6 GiB, số tham số lượng tử hóa, đồng bộ và VRAM thực tế, đầu ra sinh, thời gian và chất lượng mô hình. Chưa kiểm chứng tái lập trên Linux, GPU hoặc nhiều worker. Chưa stage hay commit hai bước cuối.

## Bước 13.1–13.5 — nạp Qwen NF4 và đo tài nguyên ngày 19/12/2026

Giai đoạn 12 đã hoàn thành tại commit thứ 14 `4e3bf1d3`. Đã chấp nhận kết quả năm bước dưới đây. [Báo cáo thực nghiệm](reports/13_qwen_nf4_loading.md) lưu cấu hình, bảng T0–T7, kiểm tra projection và giới hạn phép đo.

| Bước đã hoàn thành | Kết quả |
| --- | --- |
| 13.1 · Kiểm tra phần cứng | RTX 4050 Laptop GPU 6 GiB, RAM 15,73 GiB. CUDA, FP16, BF16 và Linear4bit hoạt động. |
| 13.2 · Xác minh mô hình | Qwen/Qwen2.5-3B-Instruct, revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`, truy xuất ngoại tuyến 7/7 tệp. |
| 13.3 · Kiểm định trọng số | SHA-256 khớp cả hai shard, 434/434 tensor hợp lệ, 3.085.938.688 tham số logic. |
| 13.4 · Khởi tạo Qwen NF4 | Nạp trong 13,524 giây, double quantization, tính toán BF16, 252/252 projection trên 36 block, không offload. |
| 13.5 · Đo tài nguyên thực tế | Footprint 1,872 GiB, đỉnh CUDA allocated 1,963 GiB và reserved 1,982 GiB. Sau nạp còn 3.038 MiB theo CUDA và 3.805,41 MiB theo NVML. Không CUDA OOM, đã giải phóng tài nguyên. |

Chưa chạy suy luận hoặc huấn luyện QLoRA. **Bước tiếp theo là 13.6**, kiểm thử suy luận văn bản tiếng Việt với Qwen2.5-3B-Instruct NF4.

## Bước 13.6 — kiểm thử suy luận tiếng Việt ngày 19/12/2026

Sau commit thứ 15 `6e5af972`, [script ngoại tuyến](scripts/smoke_qwen_nf4_inference.py) đã chạy 15 câu tự xây dựng với prompt Notebook 02, seed 42, greedy, tối đa 16 token mới. Không dùng các tập UIT-VSFC cho suy luận. [Báo cáo chi tiết](reports/13_qwen_nf4_inference.md) lưu đầu ra, ma trận, cấu hình và số đo.

Hai cỡ lô khớp 15/15 đầu ra, tất cả đúng định dạng và dừng bằng EOS. Trên 12 câu có nhãn kỳ vọng, Accuracy và Macro-F1 đều bằng 1. Ba câu hỗn hợp chỉ phân tích định tính. Chạy lại P01, N01, U01 khớp ID đầu vào, ID sinh, văn bản và nhãn.

Lô 1 và 4 lần lượt đạt 3,959 và 12,670 mẫu/giây, đỉnh CUDA allocated 1.991,75 và 2.056,04 MiB. Không CUDA OOM. Sau khi tiến trình thoát, GPU còn trống 5.920 MiB như ban đầu. Kiểm thử hồi quy CPU riêng đạt 79/79.

Đây là kiểm thử kỹ thuật quy mô nhỏ, chưa đánh giá E0 chính thức hoặc huấn luyện. Dừng sau 13.6 để rà soát.

## Bước 13.7–13.8 — kiểm thử một bước QLoRA ngày 19/12/2026

Bước 13.6 đã lưu tại commit thứ 16 `850019d4`. [Script thử nghiệm](scripts/smoke_qwen_qlora_training.py) dùng seed 42, nền Qwen2.5-3B-Instruct NF4, BF16 autocast, checkpointing không tái nhập. [Báo cáo](reports/13_qwen_qlora_training.md) ghi số đo T0–T9 và giới hạn.

- **13.7.** Gắn LoRA r = 8, alpha = 16, dropout = 0,05 trên 252 projection của 36 block. Đóng băng 3.085.938.688 tham số nền. Có 14.966.784 tham số adapter FP32, chiếm 0,482659% tổng tham số logic.
- **13.8.** Chọn Train v1 original_index 27 (Tiêu cực), đúng trung vị 83 token, bốn đích. Batch 1, AdamW 1e-4, cập nhật đúng một lần. Training loss 0,307295144. Eval trên cùng mẫu từ 0,307295144 xuống 0,000200960. Gradient hữu hạn, chuẩn 53,844501 về 1 sau clipping. Cả 252 B thay đổi, 252 A giữ nguyên. Đỉnh CUDA allocated trong bước huấn luyện 3.397,37 MiB và reserved 3.604 MiB. Không CUDA OOM. Hồi quy CPU đạt 79/79.

Không lưu hay merge adapter. E0 phải khởi tạo từ trọng số gốc. Chưa huấn luyện chính thức, chưa đánh giá chất lượng, chưa triển khai 13.9.

## Bước 13.9 — khảo sát tính khả thi của QLoRA ngày 19/12/2026

Sau commit thứ 17 `bf4e158e`, [script khảo sát](scripts/profile_qwen_qlora_training.py) chạy ngoại tuyến trên Train v1 với cấu hình 13.8. [Báo cáo](reports/13_qwen_qlora_feasibility.md) và [CSV](reports/13_qwen_qlora_feasibility.csv) lưu số đo. Nhật ký thô trong `results/smoke_qlora_feasibility/` được Git bỏ qua.

A–G hoàn thành 21 cập nhật. G còn 98 MiB trống theo CUDA nên bỏ qua H vì rủi ro bộ nhớ. Không ghi nhận OOM. Sau khi sửa lỗi chọn mẫu trước nạp mô hình, S chạy 10 bước micro batch 2 × 8 trên 160 mẫu khác nhau, 640 đích. Tổng 31 cập nhật. Đỉnh allocated/reserved của S là 4.126,89/4.284 MiB. Bước 2–10 đạt 3,129 mẫu/giây, ước tính 60,85 phút huấn luyện thuần mỗi epoch, chưa tính đánh giá hoặc lưu checkpoint. Hồi quy CPU đạt 79/79.

### Quyết định sau khi rà soát bước 13.9

Đã phê duyệt cấu hình khởi điểm dưới đây dựa trên khả năng đáp ứng tài nguyên của RTX 4050 Laptop GPU 6 GiB. Chưa đánh giá chất lượng trên Validation nên chưa xác định cấu hình tối ưu về chất lượng mô hình.

| Thành phần | Cấu hình khởi điểm đã phê duyệt |
| --- | --- |
| Lô huấn luyện | Micro batch size 2, gradient accumulation 8, effective batch size 16 |
| Chuỗi và hàm mất mát | `max_length=256`, đệm động bên phải (Dynamic Padding), Completion-only Loss |
| Mô hình | Qwen2.5-3B-Instruct NF4 4-bit, double quantization bật, compute dtype BF16 |
| Bộ nhớ | Gradient checkpointing bật với `use_reentrant=False`, `use_cache=False` |
| LoRA | Rank 8, alpha 16, dropout 0,05, bias none trên 252 projection như bước 13.7 |
| Tối ưu hóa | AdamW, learning rate 1e-4, weight decay 0, gradient clipping với max_norm 1,0 |
| Tái lập | Seed 42 và data seed 42 |

**Phương án dự phòng.** Nếu thiếu bộ nhớ, ưu tiên giảm micro batch xuống 1 và tăng gradient accumulation lên 16 để giữ lô hiệu dụng 16 và `max_length=256`. Chỉ xem xét `max_length=192` khi có bằng chứng thực nghiệm cho thấy cần giảm độ dài.

**Giới hạn.** Chuỗi dài nhất trong 160 mẫu tích lũy là 178 token. Kịch bản F đạt với micro batch 2 và chiều rộng 246 token ở accumulation 1. Chưa thử chiều rộng này với accumulation 8 hoặc xác minh độ ổn định suốt một epoch. Thời gian 60,85 phút/epoch là ngoại suy từ bước 2–10, chưa phải thời gian đo trọn epoch.

**Kết thúc giai đoạn 13.** Đã hoàn thành khảo sát và kiểm thử khả năng triển khai. Không lưu adapter hoặc trạng thái optimizer. Chưa thực hiện E0 hay E1 chính thức. Giai đoạn 14 sẽ bắt đầu với Baseline E0 trên UIT-VSFC từ trọng số nền gốc chưa gắn adapter.

## Bước 14.1–14.2 — chuẩn bị Baseline E0 Zero-shot trên UIT-VSFC

Giai đoạn 13 đã lưu tại commit thứ 18 `b3d65da5`. [Giao thức E0](reports/14_e0_experimental_protocol.md) quy định dùng nền Qwen2.5-3B-Instruct NF4 chưa gắn adapter, không cập nhật trọng số. Chỉ dùng Validation để phát triển. Few-shot với năm ví dụ Train mới là kế hoạch. Giữ Test cho đánh giá cuối sau khi khóa giao thức.

[JSON E0](configs/experiments/e0_uit_vsfc_qwen3b_zero_shot_nf4.json) dùng [schema riêng](src/e0_config.py). Revision mô hình và tokenizer `aa8e72537993ba99e69dfaafa59ed015b17504d1`, seed và data seed 42. Lô suy luận 4, đệm trái, giới hạn 256 token đầu vào và 16 token sinh riêng, greedy, repetition penalty 1,05 như bước 13.6. Không áp dụng lô huấn luyện 2 × 8. SHA-256 nghiên cứu `a84d8f08b43187703b674e5fbf8d9baa5c72df143fb92f1e5d06629264081d7e`. Hash smoke CPU cũ giữ nguyên.

[Script](scripts/evaluate_uit_vsfc_zero_shot.py) và [module generation](src/evaluation/generation.py) dùng GenerationCollator, parser và bộ đo giai đoạn 12. Dự đoán −1 vẫn thuộc mẫu số. Yêu cầu đủ 1.583 original_index duy nhất trước khi tính chỉ số chính thức. Macro-F1 trên ba lớp là chỉ số chính.

Dry-run ngoại tuyến từ gốc và notebooks/ khớp cả ba SHA-256 đầu vào, 1.583 prompt, 396 lô, lô cuối 3 mẫu, 127.560 token thực, 144.278 vị trí sau đệm, 16.718 PAD và tối đa 232 token. Kiểm tra nguyên văn toàn bộ prompt, đối chiếu mã hóa lại ở index 0, 791, 1066 và 1582. Cả hai lần không khởi tạo CUDA hoặc tạo run. Unittest CPU đạt 99/99 trong 13,029 giây, gồm 79 ca cũ và 20 ca mới về [generation](tests/test_generation.py) và [E0](tests/test_e0_zero_shot.py).

Tại thời điểm kết thúc bước 14.2, chưa sinh dự đoán. Giao thức và mã đánh giá đã được lưu tại commit thứ 19 `14b64a5f`.

## Bước 14.3.1–14.3.4 — Baseline E0 Zero-shot trên Validation ngày 20/12/2026

**14.3.1 — Điều kiện thực nghiệm.** Dùng Python 3.12.10 trong `.venv`, RTX 4050 Laptop, CUDA 12.8, BF16 và đủ bảy tệp snapshot cục bộ. Giữ ngưỡng trước khi nạp mô hình ở 6 GiB RAM và 4.608 MiB VRAM khả dụng. Trước smoke-test, RAM khả dụng 6,202 GiB và CUDA báo trống 5.080 MiB.

**14.3.2 — Smoke-test.** Run `cffe8bacef0a45068f800dbab2e9cbbe` hoàn thành trên bảy mẫu đầu, hai lô 4 và 3, đạt 11/11 điều kiện kỹ thuật. Cả bảy đầu ra hợp lệ. Giữ `group=smoke`, `official=false`. Không dùng dự đoán hoặc điểm smoke-test để điều chỉnh giao thức hay tính điểm chính thức.

**14.3.3 — Kiểm tra tài nguyên và đánh giá chính thức.** Run `86a7310c4f9e4b2f9924e1017831af0d` dừng sau kiểm định đầu vào vì RAM còn 5,9310 GiB, thiếu 70,61 MiB. Trạng thái `failed`, chưa nạp trọng số hoặc sinh dự đoán. Một lần kiểm tra tiếp theo thiếu RAM trước khi khởi chạy nên không tạo run. Giữ nguyên bằng chứng và ngưỡng tài nguyên.

Sau khi được phép thử lại, RAM ngay trước nạp đạt 7,0756 GiB và CUDA báo trống 5.080 MiB. Run `58c711ad890d4058846fb3fe97392a0a` hoàn thành với `group=E0`, `official=true` tại commit `14b64a5f`, giữ research hash của bước 14.2. Bảy tệp kết quả trong `results/e0_uit_vsfc_qwen3b_zero_shot_nf4/58c711ad890d4058846fb3fe97392a0a/` và nhật ký tương ứng dưới `logs/` nằm ngoài Git.

Đã suy luận mới 1.583 mẫu Validation trong 396 lô, đúng 1.308, sai 275, không có đầu ra không hợp lệ. Macro-F1 70,7954%, Accuracy 82,6279%, F1 Trung tính 44,0000%. Sinh 6.332 token trong 123,2463 giây (12,8442 mẫu/giây). Toàn vòng suy luận mất 128,1021 giây (12,3573 mẫu/giây). Đỉnh allocated và reserved của PyTorch trong pha này lần lượt là 2.112,99 và 2.160 MiB, không gặp CUDA OOM.

**14.3.4 — Kiểm định và phân tích.** [Script CPU](scripts/analyze_e0_zero_shot.py) đối chiếu SHA-256, nhãn và thứ tự Validation, tính lại chỉ số từ dự đoán bằng công thức và scikit-learn. Kết quả khớp trong sai số tuyệt đối 10⁻¹². [Báo cáo khoa học](reports/14_e0_zero_shot_validation.md) trình bày sáu hướng lỗi và 18 ví dụ chọn bằng seed 42. Tiêu cực → Tích cực chiếm 171/275 lỗi (62,1818%). Trung tính có tỷ lệ lỗi cao nhất trong từng lớp (40/73). Các ví dụ chưa chứng minh nguyên nhân.

Bốn hình 300 DPI gồm [ma trận đếm](figures/11_e0_zero_shot_confusion_matrix.png), [ma trận chuẩn hóa theo hàng](figures/12_e0_zero_shot_normalized_confusion_matrix.png), [chỉ số từng lớp](figures/13_e0_zero_shot_class_metrics.png) và [phân bố nhãn](figures/14_e0_zero_shot_label_distribution.png). Giữ nguyên prompt, parser, nhãn và toàn bộ kết quả cũ. Bước 14.3.4 chỉ dùng CPU và dữ liệu đã lưu. Chưa sử dụng Test, chưa triển khai Few-shot hoặc so sánh chất lượng với mô hình tinh chỉnh.

## Bước 14.4.1–14.4.2 — thiết kế và khóa danh mục E0 Few-shot ngày 20/12/2026

**14.4.1 — Thiết kế.** Phân tích Zero-shot đã lưu tại commit thứ 20 `81755016`. [Giao thức Few-shot](reports/14_e0_few_shot_protocol.md) ghi nhận FS-01 đến FS-10 đã phê duyệt. Dùng năm ví dụ Train v1 cố định cho mọi truy vấn, phân bố gần cân bằng 2/1/2, không lọc độ dài hoặc chọn thủ công. Tỷ trọng Trung tính trong ngữ cảnh là 20% so với 4,0091% ở Train. Giữ nguyên hai prompt và dùng hội thoại nhiều lượt theo chat template Qwen2.5. Không dùng dự đoán Zero-shot để chọn ví dụ.

**14.4.2 — Khóa danh mục.** [Module](src/data/few_shot.py) và [script CPU](scripts/select_uit_vsfc_few_shot.py) chỉ đọc bảng văn bản Train cùng metadata và checksum v1. Đã xác minh 11.424 mẫu, phân bố 5.324/458/5.642, không chứa index 11293 và 11417. Sau khi sắp tăng theo `original_index`, dùng một `random.Random(42)` lấy không hoàn lại 2, 1, 2 mẫu theo lớp 0, 1, 2 bằng ba lần gọi `sample`. Giữ thứ tự rút trong từng lớp. Thứ tự trình bày 0/2/1/0/2 tương ứng các index **11194, 4614, 373, 1916, 4122**.

[Manifest](configs/few_shot/uit_vsfc_v1_5shot_seed42.json) không chứa văn bản gốc. SHA-256 `96d51705bfb4cf094b5cce147926ce5e64bfffe88d3328715315588e36e624f6`. Hai tiến trình Python 3.12.10 độc lập kiểm tra từ gốc và từ `notebooks/` cho cùng danh mục và SHA-256. [Kiểm thử mới](tests/test_few_shot_selection.py) đạt 23/23 và nhóm hồi quy CPU đã chọn đạt 76/76. Chưa chạy toàn bộ 99 ca cũ để tránh các luồng đọc Validation, notebook có đầu ra và các kiểm thử dùng bộ giải mã giả. Không đọc bản ghi Validation hoặc Test, không khởi tạo tokenizer, CUDA hay mô hình.

**Trạng thái tại mốc 14.4.2:** Chưa dựng prompt hoặc khảo sát token. Dự kiến kiểm tra các ngưỡng 256, 384, 512 và 768. FS-11 (giới hạn suy luận) và FS-12 (cỡ lô) chưa chốt tại mốc 14.4.2; quyết định mới được ghi bên dưới. FS-13 đã duyệt về kế hoạch smoke-test GPU. FS-14 là khảo sát bổ sung chưa thực hiện. Giữ nguyên giới hạn huấn luyện QLoRA và giao thức Zero-shot.

## Bước 14.4.3 — hội thoại Few-shot và khảo sát token CPU ngày 20/12/2026

Tiếp tục từ commit thứ 21 `6674151d` trên master, tổng 21 commit. Ban đầu có hai tệp làm dở trong phạm vi nhiệm vụ, gồm `src/data/few_shot.py` và script khảo sát chưa được Git quản lý. Đã kiểm tra và hoàn thiện, không khôi phục hoặc ghi đè phần khác. Các thay đổi được chấp nhận để lưu trong commit thứ 22.

[Module hội thoại](src/data/few_shot.py) dựng 12 message bằng prompt và chat template đã khóa. [Script CPU](scripts/profile_uit_vsfc_few_shot_tokens.py) đọc Train và Validation v1, chỉ chọn cột truy vấn không có sentiment khi khảo sát. Manifest vẫn có SHA-256 `96d51705bfb4cf094b5cce147926ce5e64bfffe88d3328715315588e36e624f6`, giữ nguyên năm index và thứ tự 0/2/1/0/2. Checksum từng ví dụ đều khớp. Không giao khóa sentence_audit của năm ví dụ với Validation.

Tokenizer Qwen2Tokenizer nhanh dùng snapshot cục bộ revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`, ngoại tuyến, không mã từ xa. Đã đối chiếu toàn bộ 1583 dãy Zero-shot với processed v1, khớp 127560 token, 396 lô cỡ 4, 16718 PAD, 144278 vị trí và cực đại 232. Few-shot đạt 635703 token, trung bình 401,581175, trung vị 399, P95 421, P99 439, cực đại 553. Overhead cố định 321 token/mẫu được xác minh từ ranh giới dãy token đầy đủ, tổng tăng 508143 token, hệ số 4,983561 lần.

[Báo cáo khoa học](reports/14_e0_few_shot_token_analysis.md) có bảng phân bố, coverage và mô phỏng cỡ lô 1/2/4/8. Ngưỡng 512 thiếu một mẫu ở index 1066, dài 553. Bổ sung khảo sát 576 và 640 giữa 512 và 768. Cả ba ngưỡng 576/640/768 bao phủ đủ. Cỡ lô 4 có 396 lô, lô cuối 3, 16718 PAD, 652421 vị trí và 2,562456% PAD. Đã kiểm tra đệm trái thật và attention mask trên CPU cho cả Zero-shot và Few-shot. Lô rộng nhất [1064,1065,1066,1067] có 2212 vị trí Few-shot, cần kiểm tra GPU ở bước 14.4.5.

Đã tạo mới và xem trực quan ba PNG 300 DPI gồm [phân bố Few-shot](figures/15_e0_few_shot_token_distribution.png), [so sánh độ dài](figures/16_e0_zero_vs_few_shot_token_length.png) và [độ bao phủ](figures/17_e0_few_shot_token_coverage.png). [Kiểm thử mới](tests/test_few_shot_prompt.py) có 26 ca. Chạy đủ 122 ca cũ cùng các ca mới, đạt 148/148 trong 50,608 giây, không thất bại hoặc bỏ qua, bao gồm 23 ca hoãn trước đó. Hai tiến trình độc lập từ gốc và notebooks/ cho cùng thống kê và SHA-256 token `f06d220868bc1adb4a48620ca97f05af8bac3bf577993c2f53dda9b166b58830`.

**FS-11 và FS-12 đã được phê duyệt ngày 20/12/2026.** Chốt `max_input_length=576`, ngân sách sinh riêng 16, tổng giới hạn 592 và cỡ lô khởi điểm 4. Chưa kiểm chứng VRAM, throughput hoặc chất lượng Few-shot. Chưa đọc Test, khởi tạo CUDA, nạp trọng số hay sinh dự đoán. Giữ nguyên dữ liệu, notebook, cấu hình QLoRA và pipeline cùng kết quả Zero-shot. Đã đối chiếu checksum trước và sau, kiểm tra cú pháp, liên kết Markdown và `git diff --check`. Dừng ở 14.4.3. Bước tiếp theo dự kiến là 14.4.4, chưa triển khai.

## Bước 14.4.4 — pipeline E0 Few-shot và dry-run CPU

Bắt đầu từ master sạch tại commit thứ 22 `d258bdbe`. [Cấu hình](configs/experiments/e0_uit_vsfc_qwen3b_few_shot_5_nf4.json) và [schema](src/e0_few_shot_config.py) khóa UIT-VSFC v1 Validation, Qwen2.5-3B-Instruct NF4 BF16, ba seed 42, năm ví dụ, đầu vào 576, sinh greedy tối đa 16 token, lô 4 đệm trái động. Cỡ 2 chỉ dự phòng nếu có bằng chứng GPU không đáp ứng, không chuyển tự động. Không cắt truy vấn hoặc ví dụ. Mức 576 là ngưỡng khảo sát nhỏ nhất bao phủ đầy đủ Validation, dư 23 token so với cực đại 553. Đệm theo mẫu dài nhất từng lô. Chưa xác minh độ bao phủ Test. Giữ QLoRA 256.

[Script](scripts/evaluate_uit_vsfc_few_shot.py) dùng lại hội thoại 12 message, tách nhãn trước khi ghép kết quả, dùng chung GenerationCollator, predict, parser, metrics và ExperimentRun với Zero-shot. Từ gốc chạy `.\.venv\Scripts\python.exe -B -X utf8 scripts/evaluate_uit_vsfc_few_shot.py --dry-run` trên CPU. Không cờ cũng chỉ kiểm định. Hai chế độ GPU `--smoke-test` và `--run` dành cho các bước sau. [Giao thức mục 14](reports/14_e0_few_shot_protocol.md) ghi chi tiết cấu hình, lưu run và phạm vi đo.

Research hash Few-shot `90487333b4f5dd65e7556ed618020f0cb48db9944f3862d128f84dd43cf6db10` khớp phép tính độc lập. Manifest `96d51705bfb4cf094b5cce147926ce5e64bfffe88d3328715315588e36e624f6` và mã băm token bước 14.4.3 giữ nguyên. Đã đối chiếu từng hàng và mask trên 1.583 index duy nhất, 396 lô, lô cuối 3. Tổng 635.703 token thực, 16.718 PAD, 652.421 vị trí. Trung vị 399, P95 421, P99 439, lớn nhất 553. Tăng 321 token/mẫu, không mất, trùng hay cắt mẫu. Lô số 266 tính từ 0 gồm [1064,1065,1066,1067], rộng 553, có 1.746 token thực và 466 PAD trong 2.212 vị trí.

Dry-run Zero-shot giữ nguyên research hash và toàn bộ thống kê. [16 ca mới](tests/test_e0_few_shot.py) và 148 ca cũ đạt 164/164 trong 74,189 giây, không lỗi hay bỏ qua. Chỉ mô phỏng sinh và lưu run trong thư mục tạm. Chưa đọc Test, chưa khởi tạo CUDA hoặc nạp trọng số. Chưa có kết quả chất lượng, VRAM hay thông lượng Few-shot. Dừng ở 14.4.4. Bước tiếp theo là 14.4.5, kiểm thử GPU bảy mẫu đầu và lô rộng nhất sau phê duyệt.

## Bước 14.4.5–14.4.7 — Baseline E0 Few-shot trên Validation ngày 22/12/2026

Pipeline bước 14.4.4 đã lưu tại commit thứ 23 `c32195ff`. Ba bước sau tiếp tục từ mốc này. Giữ nguyên [giao thức Few-shot](reports/14_e0_few_shot_protocol.md), cấu hình NF4 BF16, năm ví dụ, seed 42, lô 4, đệm trái động, đầu vào tối đa 576 và sinh tối đa 16 token.

**14.4.5 — Smoke-test GPU đã nghiệm thu.** Run `7bc5216d465e4e2491ffbe4af6f3da9f`, group smoke, official=false. Một lần kiểm tra thiếu RAM dừng trước khi tạo run. Ngay trước nạp trọng số trong lần chạy thành công, RAM trống 6.636,65 MiB, CUDA trống 5.080 MiB. Cả ba lô [0,1,2,3], [4,5,6] và [1064,1065,1066,1067] hoàn thành, bao gồm mẫu 553 token. Cả 11 đầu ra hợp lệ và dừng bằng EOS. Đỉnh allocated/reserved khi suy luận 2.237,60/2.394 MiB, không CUDA OOM. Đã chấp nhận 15 nhóm điều kiện kỹ thuật. Loại kết quả smoke khỏi phân tích chất lượng.

**14.4.6 — Đánh giá chính thức đã nghiệm thu.** Run duy nhất `9f1784f2462845a6867165897dad0422`, group E0, official=true, completed. RAM trống 7.248,21 MiB và CUDA trống 5.080 MiB ngay trước nạp. Đánh giá 1.583 index duy nhất, 396 lô, 635.703 token thực, 16.718 PAD, 6.332 token sinh. Đúng 1.326, sai 257, không có đầu ra không hợp lệ. Macro-F1 70,9506%, Accuracy 83,7650%, Weighted-F1 85,8803%, F1 Trung tính 36,8056%. Generation mất 273,1781 giây, toàn vòng 274,4543 giây (5,7678 mẫu/giây). Đỉnh allocated/reserved khi suy luận 2.237,00/2.476 MiB. Nhiệt độ tối đa quan sát 74°C, không CUDA OOM. Tám tệp kết quả và nhật ký thuộc results/ và logs/ nằm ngoài Git.

**14.4.7 — Phân tích trên CPU.** [Script](scripts/analyze_uit_vsfc_few_shot.py) đối chiếu 17 tệp của hai run chính thức, ghép với Zero-shot `58c711ad890d4058846fb3fe97392a0a` theo original_index. Có 1.240 cặp cùng đúng, 189 cùng sai, 86 cải thiện và 68 suy giảm. Trong 226 mẫu đổi dự đoán, 72 mẫu cùng sai nhưng khác nhãn. Mức tăng ròng 18 mẫu đúng tương ứng +1,1371 điểm Accuracy. Recall Trung tính tăng 27,3973 điểm nhưng Precision giảm 18,2060 điểm và F1 giảm 7,1944 điểm phần trăm.

Chênh lệch Macro-F1 là +0,1551 điểm phần trăm. Bootstrap ghép cặp 10.000 lần, seed 42, cho khoảng percentile 95% [−2,8909, +3,3827] điểm. McNemar chính xác hai phía cho tỷ lệ đúng có p = 0,170517. Phân tích thăm dò trên hai cấu hình cố định chưa cho thấy ưu thế rõ về Macro-F1. Thời gian toàn vòng tăng 114,2465%. [Báo cáo kết quả](reports/14_e0_few_shot_results.md) trình bày phương pháp, giới hạn và sáu hình 18–23.

[12 kiểm thử mới](tests/test_few_shot_analysis.py) và 120 ca hồi quy CPU đã chọn đạt. Không chạy 44 ca cũ liên quan đến dữ liệu ngoài phạm vi, notebook, tokenizer thật hoặc luồng tích hợp dùng dữ liệu nguồn. Bước phân tích không khởi tạo CUDA, nạp tokenizer, chạy lại mô hình hoặc đọc bản ghi Test. Dừng sau 14.4.7, chưa stage hay commit các thay đổi phân tích.

## Bước 14.5 — tổng kết E0 và xác lập đối chứng PEFT ngày 22/12/2026

Đã chấp nhận phân tích bước 14.4.7 và commit thứ 24 `8e664a88`. [Tổng kết E0](reports/14_e0_baseline_summary.md) và [README](README.md) đồng bộ kết quả Validation. Các trạng thái chờ phê duyệt hoặc chưa chạy trong những mục trước phản ánh thời điểm ghi nhận từng bước.

| Mốc | Kết quả đã xác minh |
| --- | --- |
| 14.1–14.3 · [Zero-shot](reports/14_e0_zero_shot_validation.md) | Run `58c711ad890d4058846fb3fe97392a0a`. Macro-F1 70,7954%, Accuracy 82,6279%, Weighted-F1 82,4737%, F1 Trung tính 44,0000%. |
| 14.4 · [Five-shot](reports/14_e0_few_shot_results.md) | Run `9f1784f2462845a6867165897dad0422`. Macro-F1 70,9506%, Accuracy 83,7650%, Weighted-F1 85,8803%, F1 Trung tính 36,8056%. |
| 14.5 · Đối chiếu | Ghép đủ 1.583 cặp cùng nhãn thật. Có 226 mẫu đổi dự đoán, tăng ròng 18 mẫu đúng. Không có đầu ra không hợp lệ ở cả hai run. Không chạy lại mô hình. |

**Diễn giải.** Five-shot có Macro-F1 cao hơn 0,1551 điểm phần trăm, khoảng bootstrap ghép cặp 95% từ −2,8909 đến +3,3827 điểm (10.000 lần, seed 42). McNemar hai phía cho tỷ lệ đúng có p = 0,1705165486. Chưa đủ bằng chứng kết luận Five-shot vượt trội về Macro-F1 hoặc hai phương pháp tương đương. Mỗi truy vấn thêm 321 token, thông lượng riêng khi sinh giảm từ 12,8442 xuống 5,7948 mẫu/giây.

**Quyết định đã thống nhất.** Giữ cả hai mốc E0. Zero-shot là đối chứng trực tiếp nếu E1 dùng cùng prompt không có ví dụ. Five-shot là đối chứng bổ sung về học trong ngữ cảnh. So sánh trên cùng Validation với cùng quy tắc chấm điểm. Macro-F1 là chỉ số chính, kèm Accuracy, Weighted-F1, Precision, Recall, F1 từng lớp và tỷ lệ không hợp lệ. Phân tích riêng lớp Trung tính. Tách chi phí huấn luyện và suy luận. Không đặt ngưỡng Macro-F1 bắt buộc hoặc giả định trước PEFT sẽ cải thiện chất lượng. Không dùng Test để chọn mô hình, checkpoint hay siêu tham số.

**Giới hạn và kế hoạch.** Giao thức Few-shot ghi kế hoạch đến 14.4.7. Bước 14.5 chỉ tổng hợp các kết quả hiện có. Một bộ năm ví dụ với một seed và thứ tự cố định, một mô hình NF4, một môi trường GPU và một lần chạy chính thức mỗi phương pháp chưa cho phép đánh giá độ biến thiên giữa các lần chạy hoặc quy nguyên nhân cho cách chọn ví dụ. FS-14 vẫn cần phê duyệt riêng. Chưa đánh giá chính thức trên Test hay huấn luyện QLoRA chính thức.

## Bước 15.1 — thiết kế E1 QLoRA

Người dùng đã nghiệm thu báo cáo trong hội thoại và phê duyệt E1-01 đến E1-32 cùng E1-AC01 đến E1-AC20. Giữ cấu hình khởi điểm từ bước 13.9 và cả hai đối chứng E0. Thiết kế dùng vòng lặp PyTorch, cập nhật LoRA trên Train v1 theo phân bố tự nhiên, theo dõi Validation loss mỗi epoch rồi sinh nhãn cho ba adapter sau huấn luyện. Macro-F1 generation là tiêu chí chính. Không đặt trước kết luận về ưu thế của E1.

## Bước 15.2 — khóa cấu hình và giao thức E1 ngày 22/12/2026

Trên nền `master` tại `4bbfb0c0`, [schema E1](src/e1_config.py) kiểm định [JSON đã resolve](configs/experiments/e1_uit_vsfc_qwen3b_qlora_nf4.json) và tính lịch từ các trường gốc. [Giao thức E1](reports/15_e1_experimental_protocol.md) ghi 32 quyết định, 20 điều kiện nghiệm thu, quy ước đo và lộ trình. Research hash SHA-256 là `47e880d682b81b75986bc427db21110c99cfa0b023154be844ccdd19f201812d`.

- 11.424 mẫu, 5.712 micro batch và 714 optimizer step mỗi epoch. Ba epoch có 2.142 bước, warmup 65 bước, cosine không restart. Ghi mỗi bước, tổng hợp mỗi 25 bước. Cứ 119 bước lưu một checkpoint, tổng 18 mốc. Giữ hai bản resume gần nhất và ba adapter ở bước 714, 1428, 2142 độc lập với retention.
- Loss Validation lô 2 dùng hậu tố tham chiếu riêng trong bộ nhớ. Tại 15.12 nạp mới nền theo E0, gắn từng adapter và sinh trên đủ 1.583 prompt Validation theo lô 4. Chọn bằng Macro-F1, F1 Trung tính, invalid rate, Validation loss và step theo thứ tự đã khóa, dùng số liệu chưa làm tròn.
- [29 kiểm thử E1](tests/test_e1_config.py) và 131 kiểm thử hồi quy CPU đều đạt. Loại 45 ca liên quan Parquet, dữ liệu, tokenizer hoặc notebook khỏi lượt chạy. Đã đối chiếu metadata và SHA-256 danh mục v1, không đọc lại Parquet, không truy cập bản ghi Test, không khởi tạo CUDA, không nạp tokenizer hoặc trọng số.
- Các giá trị về cấu trúc adapter, token Validation loss và độ ổn định E1 còn chờ kiểm chứng. Ngưỡng trước nạp là 6 GiB RAM và 4.608 MiB VRAM khả dụng. Bắt buộc thử lô 2 rộng 246 token với tích lũy 8 và đủ trạng thái AdamW. Phương án 1 × 16 cần bằng chứng, phê duyệt riêng, cấu hình, mã băm và run mới.

## Bước 15.3 — bộ nạp NF4 và adapter LoRA trên CPU ngày 23/12/2026

Xuất phát từ `master` sạch tại `c7dd4ab9`. [Module mô hình](src/models/qwen_qlora.py) kiểm định lại [E1Config](src/e1_config.py). Research hash giữ nguyên `47e880d682b81b75986bc427db21110c99cfa0b023154be844ccdd19f201812d`. Không thay đổi thiết kế, dữ liệu hoặc E0.

### API và trách nhiệm của pipeline

Truyền kết quả `load_e1()` và chế độ vào `load_model(config, mode, ...)`. Kết quả `LoadedModel` gồm mô hình PEFT, thống kê `stats` và bảng `dtype_changes` theo tên tham số nền. Có thể kiểm tra riêng bằng `check_snapshot`, `build_quantization_config`, `build_lora_config`, `validate_base` và `validate_adapter`. Dùng `validate_adapter` ngay sau khởi tạo, vì chế độ training kiểm tra cả trạng thái ban đầu của A/B.

| Chế độ | Khởi tạo | Trạng thái sau kiểm định |
| --- | --- | --- |
| `training` | Nền mới, `prepare_training`, adapter mới theo PEFT, A Kaiming uniform, B bằng 0 | `train()`, chỉ A/B FP32 được học, checkpointing không tái nhập, tắt cache |
| `resume` | Nền mới, chuẩn bị k-bit, nạp A/B FP32 từ `adapter_dir`, cho phép B khác 0 | Như training về quyền học. Chỉ khôi phục phần mô hình và adapter |
| `inference` | Nền BF16 mới theo E0, bỏ qua chuẩn bị k-bit, nạp adapter từ `adapter_dir`, không merge | `eval()`, đóng băng tất cả, bật cache theo generation |

Pipeline đặt `HF_HUB_OFFLINE=1`, `USE_HUB_KERNELS=0` và `HF_DEACTIVATE_ASYNC_LOAD=1` trước khi import thư viện. Pipeline quản lý seed, kiểm tra tài nguyên ban đầu, đo CUDA/NVML, autocast, `inference_mode()` và giải phóng nền trước lần nạp tiếp theo. Bộ nạp kiểm tra lại RAM trống ≥ 6 GiB và VRAM trống ≥ 4.608 MiB ngay trước nạp. Khi lỗi, dừng và chuyển lỗi cho pipeline. Không tự thử lại hoặc chuyển thiết bị.

Chỉ dùng safetensors cục bộ theo model ID và revision đã khóa, không mã từ xa, ánh xạ toàn bộ lên `cuda:0`. Kiểm tra NF4 đóng gói UINT8, double quantization, compute BF16, thiết bị của tham số, buffer và trạng thái lượng tử. Khi học, kiểm tra thay đổi BF16 sang FP32 do PEFT trên phần nền không lượng tử hóa và bảo toàn trọng số dùng chung của embedding và lm_head.

Adapter cần `adapter_config.json` và `adapter_model.safetensors` chuẩn PEFT chỉ có A/B. Kiểm tra phương pháp, tập đích, từng khóa, shape, FP32 và giá trị hữu hạn trước khi gắn. PEFT lưu tập đích không bảo toàn thứ tự, còn E1Config kiểm tra đúng thứ tự đã khóa. Khi thiếu ID hoặc revision, tham số `metadata` nhận `model_id`, `model_revision` từ nguồn đã xác minh. Đối chiếu `research_hash` nếu có. Từ chối thiếu căn cứ hoặc mâu thuẫn. Bước 15.6 chịu trách nhiệm xác minh nguồn, checksum và khôi phục trạng thái ngoài mô hình.

### Bằng chứng và giới hạn

Kỳ vọng theo giao thức và đối chiếu trên cấu trúc giả lập gồm 36 block, mỗi loại projection có 36 vị trí, tổng 252 vị trí và 252 A + 252 B. Tổng `r × (in_features + out_features)` trên từng projection là 14.966.784 tham số LoRA. Nền có 3.085.938.688 tham số logic, tổng 3.100.905.472. Tỷ lệ được học dự kiến 0,482659% khi training hoặc resume và 0% khi inference. Đếm trọng số chung một lần, dùng kích thước ma trận trước đóng gói cho NF4. Số phần tử lưu trữ được báo riêng, chưa đo bộ nhớ thực tế E1.

[42 kiểm thử mới](tests/test_e1_model.py) và 160 ca hồi quy CPU đạt 202/202, không lỗi hoặc bỏ qua trong nhóm đã chạy. Loại 45 ca cũ như bước 15.2 để tránh Parquet, dữ liệu, tokenizer thật và notebook. Đã dùng PEFT 0.22.0 trên mô hình PyTorch nhỏ tự tạo, đối chiếu chính xác tensor FP32 sau lưu và nạp lại trong thư mục tạm. Đã kiểm tra JSON kiến trúc, danh mục và sự hiện diện các shard của snapshot cục bộ. Không đọc trọng số Qwen, không khởi tạo CUDA, không huấn luyện, không tạo adapter, checkpoint, kết quả hay nhật ký chính thức.

SHA-256 trước và sau khớp từng tệp trong 135 tệp bảo toàn, gồm cấu hình, báo cáo, mã nguồn và kiểm thử cũ, script, hình, 43 tệp kết quả, 5 nhật ký, README, AGENTS và requirements. SHA-256 của bảng ánh xạ đường dẫn tương đối dùng dấu `/` sang mã băm từng tệp, mã hóa bằng `json.dumps(hashes, sort_keys=True).encode()`, là `285e392c207bab1b56f4dfc1dc08bc2258a1225080f749322f57de9e33be7bc6` ở cả hai lần. Phạm vi này không gồm dữ liệu, notebook hoặc trọng số nền.

Tại 15.8 cần kiểm chứng revision thực của nền và tokenizer, 252 Linear4bit, dtype trước và sau chuẩn bị, adapter hoạt động, cache, tham số được học, gradient hữu hạn, generation và dư địa RAM/VRAM. Thử lô 2 rộng 246 token với tích lũy 8, đủ trạng thái AdamW và lô dài cuối cửa sổ. Kiểm chứng resume liên tục và sau gián đoạn ở 15.9. Các tiêu chí cần GPU vẫn mở.

## Bước 15.4–15.7 — vòng lặp huấn luyện, Validation, checkpoint nguyên tử và tích hợp CPU ngày 23/12/2026

Xuất phát từ `master` tại commit thứ 27 `ce2cbc18` (đã lưu bước 15.3). Giữ nguyên thiết kế E1, dữ liệu gốc/processed v1, hai đối chứng E0 và research hash `47e880d682b81b75986bc427db21110c99cfa0b023154be844ccdd19f201812d`. Các tệp dưới đây chưa stage hoặc commit.

- **15.4 · Vòng lặp, sampler và trạng thái trong bộ nhớ.** [sampler.py](src/training/sampler.py) và [loop.py](src/training/loop.py) khóa hoán vị từng epoch theo `data_seed + epoch` kèm `permutation_sha256` và `offset`, chuẩn hóa loss theo số `supervised_tokens` thực trong từng cửa sổ tích lũy, kiểm tra NaN/Inf trên loss, gradient, adapter và moment AdamW, đúng lịch warmup 65 bước + cosine 2.142 bước và chuỗi sự kiện ranh giới (`checkpoint`, `epoch_end`, `validation_loss`, `candidate_adapter`, `training_end`). [32 kiểm thử mới](tests/test_e1_training_loop.py) (cùng [5 ca sampler](tests/test_e1_sampler.py)) đều đạt trên CPU.
- **15.5 · Hai luồng Validation và chống rò rỉ nhãn.** [validation.py](src/training/validation.py) dựng bản sao trong bộ nhớ cho Validation loss lô 2 (không sửa dataset nguồn, không ghi đĩa), bảo toàn và khôi phục mode `train/eval`, `use_cache`, gradient checkpointing và RNG trong `try...finally` kể cả khi xảy ra ngoại lệ. Luồng generation lô 4 đệm trái động chặn mọi khóa nhãn/completion (`labels`, `sentiment`, `completion_length`, `supervised_token_count`) và giữ đầu vào bất biến khi đổi nhãn tham chiếu giả. Hàm `select_best_candidate` xếp hạng theo đúng 5 tiêu chí chưa làm tròn (`macro_f1_desc`, `neutral_f1_desc`, `invalid_rate_asc`, `validation_loss_asc`, `global_step_asc`). [9 kiểm thử mới](tests/test_e1_validation.py) đạt 9/9.
- **15.6 · Checkpoint nguyên tử có SHA-256 và khôi phục.** [checkpoint.py](src/training/checkpoint.py) ghi vào thư mục tạm cùng ổ đĩa, `fsync` từng tệp, lưu riêng adapter FP32 (không lưu nền), `optimizer.pt`, `scheduler.pt`, `rng_state.pt`, `training_state.json`, lập và kiểm định lại `checksums.sha256` cùng dấu `COMPLETE` trước khi đổi tên nguyên tử và cập nhật `latest.json`. Cơ chế retention `keep_latest=2` chỉ xóa checkpoint cũ sau khi xác minh bản mới và độc lập hoàn toàn với 3 adapter ứng viên trong `candidates/`. Hỗ trợ idempotent khi resume từ ranh giới cuối epoch sau sự cố. [4 kiểm thử mới](tests/test_e1_checkpoint.py) xác nhận khớp tuyệt đối giữa chạy liên tục và dừng–khôi phục từ đĩa kể cả khi bật dropout, đồng thời bỏ qua bản dở dang hoặc hỏng checksum.
- **15.7 · Điều phối tích hợp CPU và CLI E1.** [pipeline.py](src/training/pipeline.py) nối toàn bộ vòng đời huấn luyện, `ExperimentRun`, ghi nhận sự kiện, đánh giá 3 ứng viên sau huấn luyện, xuất `best_adapter/` và `selection_summary.json`, kèm hàm `preflight_e1_cpu`. [train_uit_vsfc_qlora.py](scripts/train_uit_vsfc_qlora.py) mở hai chế độ CPU `--plan` (mặc định, `official_training_enabled: false`) và `--dry-run`, chưa mở cờ huấn luyện GPU chính thức. [3 ca tích hợp](tests/test_e1_integration.py) kiểm chứng đủ chu kỳ 3 epoch + chọn best adapter, resume từ đĩa khớp từng phần tử, và xử lý sự cố OOM đánh dấu `failed` nhưng bảo toàn checkpoint trước đó.

- **15.8–15.15, đánh giá Test cuối và Demo (mã nguồn sẵn sàng, đang chờ mở khóa hai điều kiện máy chủ để chạy GPU):**
  - [smoke_e1_qlora_gpu.py](scripts/smoke_e1_qlora_gpu.py): kiểm thử GPU 15.8 (nạp Qwen NF4, 3 bước `2 × 8` với lô rộng 246 token ở cuối cửa sổ đủ trạng thái AdamW, Validation loss mẫu 237 token, xuất adapter & generation trên nền mới) và 15.9 (đối chiếu chạy liên tục vs dừng–khôi phục từ đĩa trên GPU).
  - [run_e1_qlora_training.py](scripts/run_e1_qlora_training.py): điều phối huấn luyện chính thức 3 epoch (15.10–15.11) với `--run` / `--resume`, kiểm định ngưỡng RAM/VRAM, dừng an toàn bằng Ctrl+C và xuất `training_manifest.json`.
  - [evaluate_e1_candidates.py](scripts/evaluate_e1_candidates.py): đánh giá lần lượt 3 adapter cuối epoch trên nền E0 NF4 BF16 mới, chọn và xuất `best_adapter/` cùng `selection_summary.json` (15.12).
  - [analyze_e1_results.py](scripts/analyze_e1_results.py): đối chiếu ghép cặp (bootstrap 10.000 lần PCG64 seed 42 + McNemar hai phía), sinh 6 biểu đồ 300 DPI (`24_`–`29_`) và hai báo cáo `15_e1_qlora_results.md`, `15_e1_summary.md` (15.13–15.15).
  - [evaluate_uit_vsfc_test.py](scripts/evaluate_uit_vsfc_test.py): đánh giá duy nhất một lần trên 3.166 mẫu UIT-VSFC Test (Base Zero-shot vs E1 Best Adapter), sinh 2 biểu đồ (`30_`–`31_`) và `reports/16_final_test_evaluation.md`.
  - [demo/app.py](demo/app.py): ứng dụng web tiếng Việt dùng `tornado` sẵn có trong `.venv` (không thay đổi `requirements.txt`), so sánh trực tiếp Base Zero-shot và E1 QLoRA trên cùng một nền NF4 qua `disable_adapter()`, hỗ trợ phân loại lô/CSV và bảng kết quả thực tế đọc từ `results/`.

**Kiểm thử xác minh trên CPU và dữ liệu thật `v1` (Windows, `.venv` Python 3.12.10, ngoại tuyến, `PYTHONHASHSEED=42`):**
- `scripts/train_uit_vsfc_qlora.py --dry-run` **đạt 100%** trên dữ liệu `UIT-VSFC v1` thật (`cuda_initialized=false`, `train_samples=11.424`, `validation_samples=1.583`, Validation loss đúng **792 lô**, **127.560** prompt + **7.915** suffix = **135.475** token thực, **6.332** đích giám sát, dài nhất **237** token; Validation generation đúng **396 lô**, **144.278** vị trí, **16.718** PAD, dài nhất **232** token; snapshot `aa8e72537993ba99e69dfaafa59ed015b17504d1` hợp lệ).
- `.\.venv\Scripts\python.exe -B -m unittest discover -s tests`: **đạt 299/299 ca** trong 43,037 giây (bao phủ toàn bộ kho mã nguồn: E0 Zero-shot, Five-shot, dữ liệu `v1`, collators, pipeline tích hợp, E1 15.2–15.7, phân tích ghép cặp và Demo Tornado).

## Bước 15.8–15.15, đánh giá Test cuối cùng và Demo GPU ngày 23/12/2026

Sau khi mở khóa quyền đọc `data/processed/uit_vsfc/v1/` và giải phóng RAM lên `6,987 GiB`, toàn bộ pha GPU đã chạy liên tiếp ngoại tuyến trên `NVIDIA GeForce RTX 4050 Laptop GPU` (6 GiB VRAM, BF16, `PYTHONHASHSEED=42`), giữ nguyên research hash `47e880d682b81b75986bc427db21110c99cfa0b023154be844ccdd19f201812d`:

- **15.8–15.9 · Kiểm chứng GPU ([15_e1_gpu_verification.md](reports/15_e1_gpu_verification.md)):** Hoàn tất trong 2 phút 02 giây qua 4 tiến trình con cô lập. Tổ hợp bắt buộc `2 × 8` rộng **246 token** ở cuối cửa sổ tích lũy với đủ trạng thái AdamW chạy ổn định không OOM (`peak_allocated = 4.403,68 MiB`, `peak_reserved = 5.176,00 MiB`, NVML trống `634 MiB`, `48,7–50,3°C`). Đối chiếu chạy liên tục vs dừng–resume từ đĩa trên GPU khớp **tuyệt đối `0,0`** trên loss, chuẩn gradient, 14.966.784 tham số LoRA và toàn bộ moment AdamW.
- **15.10–15.11 · Huấn luyện chính thức 3 epoch:** Run `aac47f9d8ec44b618158145f3c1d59f4` (`group=E1`) hoàn thành đủ **2.142 / 2.142 bước** trong **2 giờ 45 phút 43 giây** (`9.916,9 giây`), 0 OOM, 0 NaN, 18/18 checkpoint nguyên tử có SHA-256. Validation loss cuối 3 epoch lần lượt là `0,044770` (step 714), `0,045069` (step 1428) và `0,046818` (step 2142).
- **15.12 · Đánh giá 3 ứng viên trên Validation (N = 1.583):** Run `60cab487921447239cce6aff4b09d48b` đánh giá lần lượt 3 adapter trong 3 tiến trình con độc lập (11 phút 34 giây): Epoch 1 đạt **84,3052% Macro-F1** (Acc 94,88%), Epoch 2 đạt **85,8697%** (Acc 94,69%), **Epoch 3 đạt 86,2613% Macro-F1 / 95,2622% Accuracy / 65,6716% F1 Trung tính / 0 không hợp lệ** → chọn **Epoch 3 (step 2142)** theo `macro_f1_desc` chưa làm tròn và xuất `adapters/e1_uit_vsfc_qwen3b_qlora_nf4/best_adapter/`.
- **15.13–15.15 · Phân tích ghép cặp & báo cáo:** [15_e1_qlora_results.md](reports/15_e1_qlora_results.md), [15_e1_summary.md](reports/15_e1_summary.md) và 6 biểu đồ 300 DPI (`24_`–`29_`). E1 vượt Zero-shot **+15,4659 điểm Macro-F1** (CI 95% `[+12,0926; +18,9660]`, McNemar `p = 6,20e-46`) và vượt Five-shot **+15,3107 điểm** (CI 95% `[+11,9972; +18,5666]`, McNemar `p = 1,09e-37`), trong khi suy luận nhanh hơn Five-shot +40,8% (`8,16` vs `5,79` mẫu/giây).
- **Đánh giá cuối cùng trên UIT-VSFC Test (N = 3.166 · [16_final_test_evaluation.md](reports/16_final_test_evaluation.md)):** Thực thi duy nhất 1 lần trong 11 phút 23 giây (0 mẫu vượt 256 token, 0 đầu ra không hợp lệ). Base Zero-shot đạt **69,3203% Macro-F1 / 81,9015% Accuracy / 40,1180% F1 Trung tính**; **E1 QLoRA Best Adapter đạt 84,0559% Macro-F1 / 94,1251% Accuracy / 60,6061% F1 Trung tính** (**+14,7355 điểm Macro-F1**, CI 95% `[+12,1440; +17,3495]`, McNemar `p = 1,56e-79`, tăng ròng +387 mẫu đúng). Xuất 2 biểu đồ 300 DPI (`30_`–`31_`).
- **Ứng dụng Demo trực quan ([demo/app.py](demo/app.py)):** Kiểm thử thực tế trên GPU RTX 4050 nạp nền NF4 + `best_adapter` (434/434 tensor, độ trễ suy luận ~300–510 ms/câu), xác nhận 200 OK trên `/api/status`, `/api/benchmarks` (trả đúng cả 5 mốc Validation & Test thực tế) và `/api/predict` (so sánh trực tiếp Base Zero-shot vs E1 QLoRA qua `disable_adapter()`).

## Bước 17 — Baseline encoder B1 (`vinai/phobert-base`) fine-tune toàn phần ngày 24/12/2026

Xuất phát từ `master` sạch tại `13549f2d`. Đã khóa [giao thức B1](reports/17_b1_phobert_protocol.md), [cấu hình B1](configs/experiments/b1_uit_vsfc_phobert_base.json) (`research_hash = 8344bb5df8d72fb643afc69ea5d18fd24b66f2692d32438a0b671adebd6ec411`), [schema](src/b1_config.py), [script](scripts/train_uit_vsfc_phobert.py) và [kiểm thử CPU](tests/test_b1_phobert.py); mở rộng `group="B1"` trong [experiment.py](src/utils/experiment.py).

- **Cài đặt an toàn & tải mô hình:** `pip install --dry-run underthesea` xác nhận 0/118 gói gốc bị thay đổi; đã cài `underthesea==9.6.0` và `underthesea_core==3.3.3` (`pip check` sạch, ghi riêng vào [requirements-b1.txt](requirements-b1.txt), giữ nguyên `requirements.txt`). Tải `vinai/phobert-base` revision `ce23bbd954438fd5299906435183a8f9c93d009a` vào `.cache/huggingface/hub` (nạp với `transformers 5.27.1` không phát sinh cảnh báo; 135.000.579 tham số).
- **Cổng đo độ dài & `<unk>`:** Train `v1` (11.424 mẫu) max `129` token, **0 mẫu bị cắt (`0,0000%`)**, tỷ lệ `<unk>` = `0,0207%` (`32/154.865`); Validation `v1` (1.583 mẫu) max `138` token, **0 mẫu bị cắt**, `<unk>` = `0,0342%`.
- **Smoke-test 20 bước & huấn luyện 3 seed (`42, 43, 44`) × 5 epoch trên RTX 4050:** Smoke-test đạt `0,1283 s/bước`, đỉnh reserved `2.916 MiB`. Huấn luyện đủ 3 seed mất `20 phút 47 giây` (~`6,53 phút`/seed, đỉnh reserved `3.106 MiB`), chỉ giữ 1 checkpoint tốt nhất (safetensors + SHA-256, `516,95 MiB`) mỗi seed tại `models/b1_uit_vsfc_phobert_base/seed_<s>/best/`. Validation 3 seed: Macro-F1 **`86,4650% ± 0,6052%`**, Accuracy **`95,2832% ± 0,0365%`**, F1 Trung tính **`66,4677% ± 1,9919%`** (seed 42: `87,1624%`).
- **Đánh giá Test (1 lần/seed, `N = 3.166`, 0 mẫu bị cắt, `<unk>` = `0,0187%`):** Seed 42 (mốc chính) đạt **Macro-F1 `84,5317%`**, Accuracy **`94,3462%`**, F1 Trung tính **`61,8056%`** (`1.482,6` mẫu/giây); 3 seed bổ sung đạt **`83,1082% ± 1,3905%`**. So sánh ghép cặp trên Test (`E1 QLoRA − B1 PhoBERT seed 42`): Δ = **`−0,4758` điểm** (CI 95% `[−2,3507; +1,3866]`, McNemar `p = 0,51041`), chưa có khác biệt có ý nghĩa thống kê về Macro-F1; chi tiết đánh đổi tại [17_b1_phobert_results.md](reports/17_b1_phobert_results.md) và hai hình [32](figures/32_b1_phobert_vs_e1_test_comparison.png), [33](figures/33_b1_phobert_confusion_and_efficiency.png). Đã lưu tại commit `b6494c9`.

## Bước 18 — Phân tích lỗi định lượng và định tính trên UIT-VSFC ngày 24/12/2026

Xuất phát từ `master` sạch tại `b6494c9`. Không huấn luyện lại, không chạy lại suy luận; [scripts/analyze_errors.py](scripts/analyze_errors.py) chỉ đọc `predictions.jsonl` đã có, tự động xác minh duy nhất 1 run chính thức (`official=true` trong `metrics.json`, `status="completed"`, `group != "smoke"`) cho mỗi nhóm E0 Zero-shot (`58c711ad...`), E0 Five-shot (`9f1784f2...`), E1 Candidate Eval (`60cab487...`, best step `2142`) và đối chiếu khớp tuyệt đối `paired_analysis.json` (Validation) cùng `test_summary.json` (Test). Phân tích chính thực hiện trên Validation (`N = 1.583`); phân tích Test (`N = 3.166`) chỉ mang tính mô tả sau khi khóa mô hình.

- **Chuyển dịch theo lớp & cặp lỗi:** Trên Validation, `178/216` mẫu cải thiện Base Zero-shot → E1 (`82,41%`) thuộc lớp `0 — Tiêu cực` (Recall tăng `+23,97` điểm; cặp `0→2` giảm từ `171` xuống `11`). Lỗi liên quan lớp Trung tính chiếm **`46/75` (`61,33%`)** tổng số lỗi E1 trên Validation (`29` FN: `13` mẫu `1→0` + `16` mẫu `1→2`; `17` FP: `10` mẫu `0→1` + `7` mẫu `2→1`) và **`117/186` (`62,90%`)** trên Test (`31` mẫu `1→0`, `46` mẫu `1→2`, `17` mẫu `0→1`, `23` mẫu `2→1`).
- **Theo chủ đề & độ dài token:** E1 giảm mạnh lỗi trên `topic=2` (Cơ sở vật chất: từ `35,71%` xuống `0,00%` trên Val; `29,66%` xuống `2,07%` trên Test) và trên nhóm câu dài `>=96` input_tokens (từ `31,50%` xuống `3,15%` trên Val; `25,26%` xuống `3,16%` trên Test), trong khi `topic=0` (Giảng viên) có F1 Trung tính thấp nhất trên Validation (`42,31%`) và nhóm độ dài trung bình (`76–95` token) có F1 Trung tính sụt giảm mạnh.
- **Định tính & ví dụ slide/demo:** Đã gán mã thủ công `(a)–(f)` (do agent thực hiện, cần người dùng rà soát, không khẳng định nhãn gốc sai) cho đủ `46/46` lỗi Trung tính của E1 trên Validation: `(b)` mô tả sự kiện có từ cảm xúc `13` (`28,26%`), `(d)` nhãn gốc có thể chưa nhất quán `10` (`21,74%`), `(f)` khác/thiếu ngữ cảnh `10` (`21,74%`), `(e)` lỗi chính tả/ký hiệu mã hóa `wzjwz`/`fraction`/`coloncontemn` `6` (`13,04%`), `(a)` khen–chê pha trộn `4` (`8,70%`), `(c)` đề xuất trung lập `3` (`6,52%`). Đã tuyển chọn `10` ví dụ tiêu biểu `Improved` và `10` ví dụ `Degraded` từ Validation.
- **Sản phẩm & kiểm thử:** [reports/18_error_analysis.md](reports/18_error_analysis.md), hai hình 300 DPI [34_error_by_topic.png](figures/34_error_by_topic.png) và [34_error_by_token_length.png](figures/34_error_by_token_length.png), 15 tệp CSV + `error_analysis_summary.json` trong `results/error_analysis/` (bị `.gitignore` loại trừ), và [tests/test_error_analysis.py](tests/test_error_analysis.py). Đã lưu tại commit `80398d9`.

## Bước 19 — Nghiên cứu cắt bỏ (Ablation Study) cấu hình QLoRA A0–A4 trên UIT-VSFC Validation ngày 25/12/2026

Xuất phát từ `master` sạch tại `80398d9`. Thực hiện đúng [giao thức 19](reports/19_peft_ablation_protocol.md) theo **Phương án `(ii)`** (giữ lịch cosine 3 epoch `W = 65, T = 2.142`, dừng sạch ở `step 714` cuối Epoch 1), bảo toàn tuyệt đối tập Test và hành vi E1 (siết kiểm tra kiểu `revalidate_strict_config` trong [validation.py](src/training/validation.py) chỉ chấp nhận `E1Config` hoặc [AblationConfig](src/ablation_config.py), tránh import vòng).

- **Cấu hình, cổng `permutation_sha256` & Smoke test GPU:** Đã khóa 4 tệp cấu hình [a0](configs/experiments/a0_uit_vsfc_qwen3b_qlora_nf4_repro.json)–[a3](configs/experiments/a3_uit_vsfc_qwen3b_qlora_nf4_attn_only.json) (riêng A0 trùng tuyệt đối `research_hash` E1 `47e880d682b8...`), bộ nạp [qwen_ablation.py](src/models/qwen_ablation.py), script [run_peft_ablation.py](scripts/run_peft_ablation.py) và [probe_a4_bf16_feasibility.py](scripts/probe_a4_bf16_feasibility.py). Cả 4 smoke test GPU (gồm lô rộng `246` token ở cửa sổ `2 × 8` đủ AdamW) đạt `0` OOM (A2 đỉnh reserved `4.910 MiB` ở smoke, `5.598 MiB` khi train) và xác nhận `permutation_sha256` Epoch 1 bằng `e64265a365911bbede2cc87989a9cf1550de359137a1300e1c7957bd57b3c1f4` khớp 100% E1.
- **Phép thử khả thi phần cứng A4 (LoRA BF16 không NF4, tiến trình cô lập, timeout 180s):** Phân loại **`SYSMEM_FALLBACK`** (không huấn luyện, không đánh giá chất lượng). Riêng nạp nền BF16 chiếm `5.905 MiB` (`cuda_free = 0`), sau 1 micro-batch `[2, 84]` chưa có AdamW đã đẩy `peak_reserved = 6.438 MiB` (> tổng VRAM vật lý `6.141 MiB`, NVML `5.913 MiB`, RAM hệ thống giảm `1,235 GiB`, tốc độ `4,42s` cho 1 micro-batch — chậm ~6,5× so với QLoRA NF4), chứng minh tính bắt buộc của NF4 4-bit trên GPU 6 GiB.
- **Kết quả A0–A3 trên Validation (`N = 1.583`, 1 epoch = 714 bước, `0` đầu ra không hợp lệ):**
  - **A0 (`r=8`, 7 module, 14,97M — tái lập E1):** Macro-F1 **`84,3052%`**, Acc `94,8831%`, F1 Trung tính `60,3175%`, Val loss `0,044770` → **khớp 100% từng dự đoán với E1 Epoch 1 (`ε_repro = 0,0000` điểm, 0 mẫu đổi dự đoán)**.
  - **A1 (`r=4`, 7 module, 7,48M, adapter `28,61 MiB`, `60,66 phút`):** Macro-F1 **`83,7908%`** (`Δ = −0,5145`, CI 95% `[−2,2721; +0,9898]`, McNemar `p = 1`).
  - **A2 (`r=16`, 7 module, 29,93M, adapter `114,25 MiB`, `60,50 phút`, VRAM reserved `5.598 MiB`):** Macro-F1 **`85,4485%`** (`Δ = +1,1433`, CI 95% `[−0,7076; +3,0238]`, McNemar `p = 0,16707`, Val loss `0,050965` cao nhất).
  - **A3 (`r=8`, 4 Attention, 3,69M, adapter `14,10 MiB`, `47,84 phút`, `9,46 mẫu/s`):** Macro-F1 **`83,1239%`** (`Δ = −1,1814`, CI 95% `[−3,4376; +0,8382]`, McNemar `p = 1`).
- **Kết luận trung thực & sản phẩm:** Trên 1 epoch / 1 seed, cả ba biến thể A1–A3 đều có CI 95% bootstrap chứa `0` nên **chưa đủ bằng chứng thống kê để khẳng định một cấu hình là "tối ưu tuyệt đối"**; `ε_repro = 0` của A0 chỉ chứng minh tái lập cùng máy/seed/phần mềm chứ không đo phương sai theo seed; E1 (`r=8`, 7 module) là điểm cân bằng hợp lý giữa chất lượng ổn định, dung lượng adapter (`57,16 MiB`) và dư địa VRAM trên GPU 6 GiB. Đã xuất [reports/19_peft_ablation_results.md](reports/19_peft_ablation_results.md), hai hình 300 DPI [35_ablation_macro_f1_vs_params.png](figures/35_ablation_macro_f1_vs_params.png), [36_ablation_class_f1.png](figures/36_ablation_class_f1.png) và kiểm thử CPU [tests/test_peft_ablation.py](tests/test_peft_ablation.py). Đã lưu tại commit `ba42c46`.

## Bước 20 — Khảo sát quy mô mô hình (`Qwen2.5-0.5B`, `1.5B`, `3B`) với cùng kỹ thuật QLoRA ngày 25–26/12/2026

Xuất phát từ `master` sạch tại `ba42c46`. Đã khóa và commit [giao thức 20](reports/20_model_scale_protocol.md) cùng 2 cấu hình [1.5B](configs/experiments/s1_uit_vsfc_qwen1_5b_qlora_nf4.json) (`research_hash = c3749b286afe...`) và [0.5B](configs/experiments/s2_uit_vsfc_qwen0_5b_qlora_nf4.json) (`research_hash = 30163171feab...`), schema [scale_config.py](src/scale_config.py), bộ nạp [qwen_scale.py](src/models/qwen_scale.py), script [run_model_scale.py](scripts/run_model_scale.py) và kiểm thử CPU [test_model_scale.py](tests/test_model_scale.py) tại commit `7e4424c` **trước khi chạy GPU**.

- **Kiểm định tokenizer & cổng toàn vẹn:** Tải `Qwen/Qwen2.5-1.5B-Instruct` (`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`) và `Qwen/Qwen2.5-0.5B-Instruct` (`7ae557604adf67be50417f59c2c2f167def9a775`) vào `.cache/huggingface/hub`. Cả ba quy mô (`0.5B`, `1.5B`, `3B`) trùng khớp **100% SHA-256** trên `tokenizer.json`, `tokenizer_config.json` và `chat_template` (`0` sai khác trên 204 mẫu Train đại diện và đủ `1.583` mẫu Validation; cùng `permutation_sha256` Epoch 1). Smoke test GPU lô rộng nhất `246` token đạt `0` OOM (`1.5B`: `3.093 MiB` alloc; `0.5B`: `1.942 MiB` alloc).
- **Kết quả Validation (`N = 1.583`, đều chọn Epoch 3 step `2142` theo `macro_f1_desc`, `0` invalid sau QLoRA):**
  - **Qwen2.5-0.5B** (`24` block, `4,40M` trainable = `0,8826%`, `16,82 MiB` adapter, `120,28 phút`): Base Zero-shot `24,8443%` (`233` invalid, `0` dự đoán Tích cực) → **E1 QLoRA `84,3507%`** (Acc `94,38%`, F1 TT `61,31%`).
  - **Qwen2.5-1.5B** (`28` block, `9,23M` trainable = `0,5945%`, `35,27 MiB` adapter, `144,63 phút`): Base Zero-shot `61,8111%` (`1` invalid) → **E1 QLoRA `86,0727%`** (Acc `95,01%`, F1 TT `65,65%`).
- **Đánh giá Test duy nhất một lần (`N = 3.166`) & kiểm định ghép cặp (bootstrap 10.000 seed 42, McNemar 2 phía):**
  - **Qwen2.5-0.5B:** Base Zero-shot `24,9239%` (`502` invalid) → **E1 QLoRA `83,6587%`** (Acc `93,65%`, F1 TT `60,40%`, `14,94 mẫu/s`, **Δ = `+58,7348` điểm**, CI `[+56,0918; +61,2548]`, `p ≈ 0`). So với E1-3B (`84,0559%`): Δ = `−0,3971` điểm (CI `[−2,2389; +1,4663]` chứa `0`, `p = 0,151`).
  - **Qwen2.5-1.5B:** Base Zero-shot `61,5108%` (`1` invalid) → **E1 QLoRA `83,5248%`** (Acc `93,87%`, F1 TT `59,46%`, `11,48 mẫu/s`, **Δ = `+22,0140` điểm**, CI `[+19,2895; +24,6240]`, `p = 4,11e-131`). So với E1-3B: Δ = `−0,5311` điểm (CI `[−2,0864; +1,0392]` chứa `0`, `p = 0,396`).
- **Sản phẩm:** [reports/20_model_scale_results.md](reports/20_model_scale_results.md), hai biểu đồ 300 DPI [37_model_scale_macro_f1.png](figures/37_model_scale_macro_f1.png) và [38_model_scale_cost.png](figures/38_model_scale_cost.png). Đã lưu tại commit `957aff0`.

## Bước 21 — Dữ liệu tổng hợp (`reports/data/`), đóng gói adapter và nâng cấp Demo ngày 26/12/2026

Xuất phát từ `master` sạch tại `957aff0`. Đã đóng hoàn toàn hai mục mở trong bảng "Vấn đề còn mở":

- **Xuất dữ liệu tổng hợp [reports/data/](reports/data/):** [scripts/export_summary_data.py](scripts/export_summary_data.py) đã xuất **145 tệp tổng hợp nhỏ** (tổng dung lượng **`416,58 KiB`**, `< 5 MB`, 0 tệp `predictions.jsonl`, 0 tệp trọng số, đã lọc sạch đường dẫn tuyệt đối và tên máy) cho E0 (Zero/Five-shot), E1 (3B), B1 (PhoBERT 3 seed + Test), phân tích lỗi bước 18, cắt bỏ A0–A4 bước 19, quy mô 1.5B/0.5B bước 20 và Test cuối, kèm [reports/data/manifest.json](reports/data/manifest.json) (ghi nguồn, `run_id`, SHA-256 từng tệp) và [reports/data/e1_model_card.json](reports/data/e1_model_card.json).
- **Đóng gói phân phối Best Adapter E1 (3B):** Thêm `/dist/` vào [.gitignore](.gitignore). [scripts/package_adapter.py](scripts/package_adapter.py) đóng gói `adapters/e1_uit_vsfc_qwen3b_qlora_nf4/best_adapter` thành `dist/e1_qwen3b_qlora_best_adapter.zip` (`55.515.446` byte ≈ `52,94 MiB`, SHA-256 `5f838acb8254efa9a3942e3b9801160c93c573349df1ea6996442c3935025273`, không tải lên mạng và không đưa vào Git), đồng thời ghi SHA-256 của tệp zip và từng tệp bên trong vào [reports/data/adapter_checksums.json](reports/data/adapter_checksums.json). Đã bổ sung mục "Cách chạy demo với adapter" vào [README.md](README.md).
- **Nâng cấp [demo/app.py](demo/app.py) & [demo/examples.json](demo/examples.json):**
  - Ưu tiên đọc số liệu từ `reports/data/` rồi mới fallback sang `results/`; tự động ẩn mục nếu thiếu tệp, không hiển thị số giả.
  - Tạo [demo/examples.json](demo/examples.json) gồm 9 câu mẫu **chỉ lấy từ Validation** theo kết quả bước 18 (5 câu Base sai/E1 đúng: `#33, #55, #69, #124, #1474`; 2 câu Trung tính E1 đúng: `#18, #616`; 2 ví dụ khó E1 vẫn sai: `#856, #179`), lưu `original_index`, nhãn thật và dự đoán đã ghi nhận.
  - Tính độ tin cậy 3 nhãn bằng `softmax` trên tổng log-likelihood chuỗi token nhãn đầy đủ (nhiều token) và ghi rõ công thức trên giao diện; dự đoán chính thức vẫn dùng sinh greedy (`max_new_tokens=16`) + chuẩn hóa khớp toàn chuỗi như E1.
  - Hiển thị thời gian suy luận (`ms`) của mỗi mô hình cho từng câu ở cả Tab 1 và Tab 2; Tab 3 tách riêng bảng Validation và bảng Test (làm tròn 2 chữ số, tên phương pháp thống nhất, cột `Δ vs Base Zero-shot`), hộp thông tin cấu hình E1 đọc từ tệp và nhúng 4 hình `27_`, `31_`, `35_`, `37_`.
- **Kiểm thử GPU & CPU:** Chạy thực [demo/app.py](demo/app.py) trên RTX 4050 với `Qwen2.5-3B-Instruct` NF4 + `best_adapter`, xác nhận 200 OK trên mọi API (`/api/status`, `/api/benchmarks`, `/api/predict`, `/api/batch`, `/figures/*`) và chụp 3 ảnh màn hình [demo_tab1.png](figures/demo_tab1.png), [demo_tab2.png](figures/demo_tab2.png), [demo_tab3.png](figures/demo_tab3.png) (đã kiểm tra trực quan và lọc sạch metadata PNG). Cập nhật [tests/test_e1_analysis_and_demo.py](tests/test_e1_analysis_and_demo.py) kiểm thử CPU cho `reports/data/`, `examples.json`, `softmax` chuỗi nhiều token và `/figures/`. Đã lưu tại commit `4e0d02c`.

## Bước 22 — Báo cáo tổng kết cuối, kiểm chứng số liệu tự động và đề cương slide bảo vệ ngày 26/12/2026

Xuất phát từ `master` sạch tại `4e0d02c`. Hoàn thiện bộ hồ sơ học thuật nộp cuối:

- **Báo cáo tổng kết cuối ([reports/final_report.md](reports/final_report.md)):** Gồm mục lục và đủ 10 mục theo chuẩn học thuật tiếng Việt — (1) Tóm tắt (`231` từ `≤ 250` từ), (2) Giới thiệu & 10 câu hỏi nghiên cứu (RQ1–RQ10), (3) Cơ sở lý thuyết và nghiên cứu liên quan (LoRA, QLoRA, NF4 & double quantization, PEFT, Qwen2.5, PhoBERT, XLM-R, UIT-VSFC KSE 2018 DOI `10.1109/KSE.2018.8573337`; đánh dấu rõ `[CẦN KIỂM TRA]` cho các mốc y văn ngoài chưa tự xác minh số liệu), (4) Dữ liệu và EDA (hình 01–10, 12), (5) Phương pháp và giao thức chống rò rỉ Test, (6) Kết quả tổng hợp Validation, Test, B1 vs E1, phân tích lỗi bước 18, cắt bỏ A0–A4 bước 19, quy mô 0.5B/1.5B/3B bước 20 và chi phí tài nguyên + Demo, (7) Thảo luận trung thực đủ 5 trọng tâm bắt buộc (E1 vs B1 ngang điểm Macro-F1; lớp Trung tính; suy giảm tốc độ suy luận khi gắn adapter và hướng khắc phục chưa đo; hàm ý cắt bỏ A0–A4 & tính bắt buộc của NF4; tác động quy mô), (8) Giới hạn trung thực, (9) Kết luận & hướng phát triển, (10) Phụ lục (mã băm `research_hash`, môi trường, hướng dẫn tái lập, bảng truy nguồn số liệu trực tiếp về `reports/data/` và tài liệu tham khảo).
- **Kiểm chứng số liệu tự động ([scripts/verify_report_numbers.py](scripts/verify_report_numbers.py) & [tests/test_report_verification.py](tests/test_report_verification.py)):** Đối chiếu tự động **102 chỉ số** từ `reports/data/` với `reports/final_report.md`, kiểm tra giới hạn số từ mục Tóm tắt (`≤ 250`) và sự tồn tại của mọi liên kết nội bộ (`figures/`, `reports/data/`), đạt **102/102 khớp (0 sai lệch)** và bắt được sai số cố ý trong unit test.
- **Đề cương slide bảo vệ ([reports/slides_outline.md](reports/slides_outline.md)):** 14 slide hoàn chỉnh kèm tiêu đề, 3–5 ý trọng tâm, đường dẫn `figures/` (bao gồm Slide 11 Demo dùng `figures/demo_tab1.png`–`demo_tab3.png`), ghi chú lời nói và Slide 14 trả lời ngắn gọn đủ 6 câu hỏi dự kiến của Hội đồng.
- **Cập nhật [README.md](README.md):** Bổ sung mục lục kết quả, liên kết trực tiếp tới báo cáo cuối và đề cương slide, và chuẩn hóa câu lệnh xác minh SHA-256 adapter.

## Bước 23 — Tác vụ E2 Phân loại Chủ đề 4 lớp, Demo 2 Adapter và đồng bộ hồ sơ nộp cuối ngày 27/12/2026

Triển khai trọn vẹn tác vụ **E2 Chủ đề 4 lớp** trên cùng tập `UIT-VSFC v1` (`0 = Giảng viên`, `1 = Chương trình đào tạo`, `2 = Cơ sở vật chất`, `3 = Khác`; Train `8.164 / 2.201 / 497 / 562`, `IR = 16,43×`) chia sẻ chung nền `Qwen2.5-3B-Instruct` NF4 (`aa8e7253`) và siêu tham số QLoRA của E1 (`r=8, α=16`, 7 lớp chiếu, `14.966.784` tham số = `0,4827%`, 3 epoch = `2.142` bước, seed `42`), không chỉnh sửa mã lõi E0/E1/B1/Ablation/Scale:

- **Mã nguồn & kiểm thử CPU:** Tạo [e2_uit_vsfc_topic_qwen3b_qlora_nf4.json](configs/experiments/e2_uit_vsfc_topic_qwen3b_qlora_nf4.json) (`research_hash = d7d842a3cfba0c30197ea1aa2f487a977c9112fa2fb3869f0acf8eadd3add441`), [src/e2_topic_config.py](src/e2_topic_config.py), [src/models/qwen_topic.py](src/models/qwen_topic.py), [src/e2_topic_pipeline.py](src/e2_topic_pipeline.py), [scripts/run_e2_topic.py](scripts/run_e2_topic.py) và [tests/test_e2_topic.py](tests/test_e2_topic.py) (`6/6` ca CPU đạt). Dry-run xác nhận `permutation_sha256` Epoch 1 trùng 100% E1 (`e64265a3...`), chuỗi huấn luyện dài nhất `252 ≤ 256` (`50.530` token giám sát).
- **Smoke test, Base Zero-shot & Huấn luyện 3 epoch GPU (RTX 4050 6 GiB):** Smoke test lô rộng `252` token đạt `0` OOM (`peak_allocated = 4.427,59 MiB`, `peak_reserved = 4.664,0 MiB`). Huấn luyện 3 epoch hoàn tất `2.142/2.142` bước trong **`188,63` phút** (`3 giờ 08 phút 51 giây`, `0` OOM, `0` NaN, `18/18` checkpoint nguyên tử, `peak_reserved = 5.372,0 MiB`), xuất 3 ứng viên (`57,16 MiB`/adapter).
- **Lựa chọn Validation (`N = 1.583`) & Đánh giá Test một lần (`N = 3.166`):**
  - Validation: Base Zero-shot `64,5224%` (`9` invalid) → Epoch 1 `79,5711%` → Epoch 2 `79,9774%` → **Epoch 3 (chọn) `80,0839%`** (Acc `89,20%`, `0` invalid, Δ = `+15,5615` điểm, CI `[+12,12; +19,23]`, `p = 2,47e-21`).
  - Test một lần duy nhất (`N = 3.166`, `max = 185` tok, `0` cắt): Base Zero-shot `64,1995%` (Acc `80,07%`, `23` invalid, `11,09` mẫu/s) → **E2 QLoRA `79,8846%`** (Acc `89,20%`, W-F1 `89,06%`, `0` invalid, `5,73` mẫu/s; **Δ = `+15,6851` điểm**, CI `[+13,15; +18,31]`, cải thiện `376` / suy giảm `87` / ròng `+289`, McNemar `p = 7,39e-44`). Theo lớp: `Giảng viên` `94,34%`, `Chương trình đào tạo` `76,07%` (`+32,46`), `Cơ sở vật chất` `93,24%` (`+11,60`), `Khác` `55,88%` (`+13,18`).
- **Đóng gói, dữ liệu tổng hợp & Demo 2 Adapter:** Xuất [reports/23_e2_topic_results.md](reports/23_e2_topic_results.md), biểu đồ 300 DPI [41_e2_topic_metrics_and_cm.png](figures/41_e2_topic_metrics_and_cm.png), đóng gói `dist/e2_qwen3b_topic_best_adapter.zip` (SHA-256 `dbb86835...` tại [reports/data/e2_topic_adapter_checksums.json](reports/data/e2_topic_adapter_checksums.json)), cập nhật [reports/data/manifest.json](reports/data/manifest.json) (`165` tệp, `477,97 KiB`). Nâng cấp [demo/app.py](demo/app.py) và [demo/examples.json](demo/examples.json) nạp 1 nền NF4 + 2 adapter (`default` Cảm xúc + `topic` Chủ đề, tổng `114,32 MiB` vs `1.033,90 MiB` của `2 × PhoBERT-base`), chụp lại toàn bộ 3 ảnh GPU [demo_tab1.png](figures/demo_tab1.png)–[demo_tab3.png](figures/demo_tab3.png) và 2 sơ đồ kiến trúc [39](figures/39_research_pipeline_architecture.png)–[40](figures/40_qlora_architecture_and_demo_switch.png).
- **Đồng bộ toàn bộ báo cáo, kiểm chứng số liệu & xuất bản nộp cuối:** Cập nhật [reports/latex/main.tex](reports/latex/main.tex), [reports/submission_report.md](reports/submission_report.md), [reports/final_report.md](reports/final_report.md), [reports/slides_outline.md](reports/slides_outline.md), bảng phân công nhiệm vụ 3 thành viên (Nhóm 9), mở rộng [scripts/verify_report_numbers.py](scripts/verify_report_numbers.py) lên `116/116` chỉ số và tái xuất `dist/BaoCao_Vietnamese_SLM_PEFT.pdf` cùng `dist/BaoCao_Vietnamese_SLM_PEFT.docx`.

## Phần mở rộng dự kiến sau khi hoàn thiện trục chính

Trục chính của đồ án trên UIT-VSFC (EDA → Tiền xử lý v1 → Baseline E0 → QLoRA E1 → Đánh giá Test cuối → Demo trực quan) đã hoàn tất trọn vẹn. Các hướng nghiên cứu mở rộng cho phiên bản sau bao gồm: so sánh thêm QDoRA / AdaLoRA / Qwen2.5-1.5B, phân bổ rank LoRA theo độ quan trọng dựa trên gradient cùng ngân sách tham số, và mở rộng sang ViNLI / VietNews.
