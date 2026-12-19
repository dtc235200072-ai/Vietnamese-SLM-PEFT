# Bước 13.9 — Khảo sát tài nguyên huấn luyện QLoRA trên RTX 4050 Laptop GPU

19/12/2026 · Nền mã nguồn `bf4e158e` · [Script](../scripts/profile_qwen_qlora_training.py) · [CSV từng bước](13_qwen_qlora_feasibility.csv)

## 1. Mục tiêu

Đo ảnh hưởng của độ dài và kích thước lô đến bộ nhớ, tốc độ và tính ổn định của một số bước cập nhật. Chọn một cấu hình để thử tích lũy gradient với lô hiệu dụng 16. Không dùng các phép đo này để đánh giá chất lượng E0 hoặc E1.

## 2. Môi trường

Windows 64-bit, Python 3.12.10 trong `.venv`, RAM 15,73 GiB, NVIDIA RTX 4050 Laptop GPU 6.141 MiB. Ban đầu nvidia-smi báo trống 5.920 MiB, tải 0%, 32,34 °C. PyTorch 2.10.0+cu128, Transformers 5.27.1, PEFT 0.22.0 và bitsandbytes 0.51.0. CUDA 0 hỗ trợ BF16. Sau khởi tạo, CUDA báo trống 5.080 MiB. Hai API có cách tính khác nhau như đã ghi ở [bước 13.5](13_qwen_nf4_loading.md).

## 3. Thiết kế kịch bản

A–D dùng micro batch 1, E–F dùng 2, G–H dự kiến dùng 4. A–G chạy tuần tự trong các tiến trình riêng, mỗi tiến trình nạp lại nền gốc, tạo mới adapter và AdamW, lặp cùng một lô ba lần với accumulation 1. Mỗi kịch bản bắt đầu với seed 42. Bước đầu gồm khởi tạo trạng thái AdamW. Số đo tốc độ trong bảng A–H lấy tổng khối lượng bước 2–3 chia tổng thời gian hai bước này.

Từ gốc dự án, đặt `$env:PYTHONHASHSEED = "42"` trước khi chạy. Lệnh `.\.venv\Scripts\python.exe -B -u scripts/profile_qwen_qlora_training.py A` chạy riêng A. Thay A bằng ID tương ứng sau khi xem xét bộ nhớ. Kịch bản tích lũy dùng `S --micro 2`. Script không tự quyết định độ an toàn của H. Nhật ký JSONL theo thời điểm UTC ở `results/smoke_qlora_feasibility/` được Git bỏ qua.

## 4. Chọn mẫu

Chỉ đọc bảng Train v1 đã xử lý. Kiểm tra SHA-256 của metadata và hai bảng Train. Xếp 11.424 mẫu theo khoảng cách tuyệt đối từ sequence_length đến mục tiêu, rồi theo original_index tăng dần. Các mẫu trong mỗi lô khác nhau. Giữa kịch bản có thể trùng mẫu. C gần 192 nhất ở 184 token. Chiều dài tối đa thực tế là 246. Không cắt chuỗi hoặc sửa labels. Đệm động bên phải đến chiều rộng lớn nhất trong lô.

## 5. Cấu hình và phương pháp đo

Giữ [cấu hình 13.8](13_qwen_qlora_training.md). Nạp ngoại tuyến Qwen/Qwen2.5-3B-Instruct revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`, NF4 double quantization, BF16 autocast, không offload. Checkpointing không tái nhập, use_cache=False. Kiểm tra 36 block, 252 projection thuộc q/k/v/o/gate/up/down và 14.966.784 tham số LoRA. Rank 8, alpha 16, dropout 0,05, bias none. AdamW 1e-4, weight decay 0, betas (0,9 và 0,999), eps 1e-8, foreach=False, clipping 1,0. Seed và data seed 42. Max length 256, Completion-only Loss, bốn token giám sát mỗi mẫu.

Đồng bộ CUDA khi đo thời gian. Mỗi bước gồm xóa gradient ở đầu, chuyển lô lên GPU, forward, backward, kiểm tra gradient, clipping và cập nhật. Loại trừ nạp, chuẩn bị lô CPU, sao chép adapter đối chiếu trước bước và kiểm tra thay đổi sau bước. Tốc độ token thực loại PAD. CSV dùng dấu chấm thập phân và dấu | để tách dãy số trong một trường. Các cột RAM, RSS, CUDA trống, allocated, reserved và nhiệt độ là số đo cuối bước. Đỉnh là thống kê bộ cấp phát PyTorch sau reset, không đo liên tục toàn thiết bị.

## 6. Kết quả A–H

Thời gian từng bước tính bằng giây. Đỉnh allocated (A), reserved (R) và mức CUDA trống cuối bước thấp nhất tính bằng MiB. Token thực, PAD và số đích tính cho một bước.

| ID | Lô | Mục tiêu | original_index | Độ dài thật | Rộng | Thực | PAD | Đích | Giây bước 1 / 2 / 3 | Mẫu/s | Token thực/s | Đỉnh A | Đỉnh R | Trống |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| A | 1 | 83 | 27 | 83 | 83 | 83 | 0 | 4 | 1,369 / 0,707 / 0,665 | 1,458 | 121,01 | 3520,68 | 3664 | 1380 |
| B | 1 | 128 | 1101 | 128 | 128 | 128 | 0 | 4 | 1,387 / 0,716 / 0,700 | 1,413 | 180,80 | 3606,84 | 3732 | 1310 |
| C | 1 | 192 | 7057 | 184 | 184 | 184 | 0 | 4 | 1,493 / 0,722 / 0,708 | 1,399 | 257,39 | 3722,17 | 4056 | 986 |
| D | 1 | 246 | 3754 | 246 | 246 | 246 | 0 | 4 | 1,377 / 0,704 / 0,707 | 1,417 | 348,54 | 3847,05 | 4056 | 986 |
| E | 2 | 128 | 1101, 2722 | 128, 128 | 128 | 256 | 0 | 8 | 1,387 / 0,687 / 0,705 | 2,874 | 367,81 | 3867,78 | 4056 | 988 |
| F | 2 | 246 | 3754, 8670 | 246, 205 | 246 | 451 | 41 | 8 | 1,741 / 1,062 / 1,055 | 1,889 | 426,08 | 4346,55 | 4624 | 420 |
| G | 4 | 128 | 1101, 2722, 3737, 4731 | 128, 128, 128, 128 | 128 | 512 | 0 | 16 | 1,793 / 1,097 / 1,089 | 3,659 | 468,40 | 4386,04 | 4946 | 98 |
| H | 4 | 246 | — | — | — | — | — | — | Bỏ qua | — | — | — | — | — |

A–G hoàn thành 21 cập nhật. Đỉnh nạp, chuẩn bị (gồm gắn adapter), huấn luyện và toàn tiến trình được tách trong CSV. Đỉnh huấn luyện trong bảng là cực đại của ba bước. Tất cả loss và chuẩn gradient hữu hạn. Lô cố định lặp lại nên loss giảm không cung cấp bằng chứng về khả năng tổng quát hóa.

## 7. Ảnh hưởng của kích thước lô

Ở chiều rộng 128, tăng lô 1 → 2 → 4 nâng thông lượng 1,413 → 2,874 → 3,659 mẫu/s. Đỉnh allocated tăng khoảng 261 rồi 518 MiB. Lô G có 512 vị trí, chỉ hơn F 20 vị trí, nhưng reserved đạt 4.946 MiB và CUDA chỉ còn 98 MiB trống. H sẽ cần 984 vị trí. Bỏ qua H để tránh rủi ro thiếu bộ nhớ. Chưa quan sát OOM ở H vì chưa chạy.

## 8. Ảnh hưởng của độ dài

Lô 1 từ 83 lên 246 token làm tăng đỉnh allocated khoảng 326 MiB. Lô 2 từ 128 lên 246 làm tăng khoảng 479 MiB, thông lượng giảm từ 2,874 xuống 1,889 mẫu/s trong khi số token thực mỗi giây tăng. F có 41 PAD trên 492 vị trí, cuối bước còn ít nhất 420 MiB trống. Cùng chiều rộng 246, F vẫn nhanh hơn D về mẫu/s. Vì vậy chọn **micro batch 2 × 8** cho phép thử S. Lô 4 chưa được kiểm chứng ở chiều dài lớn nhất.

## 9. Tích lũy gradient

S dùng nền, adapter và AdamW mới. Lần chuẩn bị đầu gặp TypeError do biến tên tệp che tên kịch bản khi chọn mẫu. Đã sửa tên biến, giữ nhật ký lỗi và chạy lại riêng S. Lỗi xảy ra trước nạp mô hình, không có cập nhật. CSV ghi riêng dòng failed_preparation. Tổng số cập nhật thành công toàn khảo sát là 21 + 10 = 31.

Dùng random.Random(42).sample trên thứ tự 11.424 dòng Train, lấy 160 vị trí không hoàn lại trước khi xem nhãn. Có 85 tiêu cực, 8 trung tính, 67 tích cực. Độ dài nhỏ nhất 73, trung vị 84, lớn nhất 178, trung bình 87,68 token. Tổng 14.029 token thực và 975 PAD. CSV ghi phân bố đầy đủ qua lengths_tokens, thứ tự original_indices và tám chiều rộng sau đệm mỗi bước.

Mỗi bước gồm 8 micro batch × 2 mẫu × 4 đích = 64 token giám sát. Chia loss từng micro batch cho 8 trước backward vì mỗi micro batch có cùng 8 đích. Không giữ đồ thị sau backward, không xóa gradient giữa các micro batch. Clipping và cập nhật một lần sau khi tích lũy đủ. Tổng 80 micro batch, 160 mẫu khác nhau, 640 đích.

## 10. Độ ổn định

Loss là trung bình tám micro batch. Hai cột A, B đếm số tensor thay đổi so với ngay trước bước đó. Bộ nhớ theo MiB. Allocated và reserved cuối bước được đo khi gradient vẫn còn. Trống là số CUDA báo cuối bước.

| Bước | Loss | Norm trước | Norm sau | A đổi | B đổi | Giây | Allocated cuối | Đỉnh allocated | Reserved cuối | Trống |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0,250390 | 5,99010 | 1,00000 | 0 | 252 | 5,696 | 2810,74 | 3822,02 | 4048 | 994 |
| 2 | 0,126014 | 1,95075 | 1,00000 | 252 | 252 | 5,250 | 2810,74 | 3826,69 | 4076 | 966 |
| 3 | 0,156505 | 2,23404 | 1,00000 | 252 | 252 | 5,032 | 2810,74 | 3803,35 | 4076 | 966 |
| 4 | 0,012567 | 0,62940 | 0,62940 | 252 | 252 | 5,036 | 2810,74 | 3891,57 | 4076 | 966 |
| 5 | 0,776412 | 5,51930 | 1,00000 | 252 | 252 | 5,176 | 2810,74 | 4126,89 | 4284 | 758 |
| 6 | 0,101466 | 1,69079 | 1,00000 | 252 | 252 | 5,156 | 2810,74 | 3949,22 | 4284 | 758 |
| 7 | 0,161287 | 1,55311 | 1,00000 | 252 | 252 | 4,994 | 2810,74 | 3855,06 | 4284 | 758 |
| 8 | 0,103657 | 1,84997 | 1,00000 | 252 | 252 | 5,251 | 2810,74 | 4061,98 | 4284 | 758 |
| 9 | 0,565505 | 4,05368 | 1,00000 | 252 | 252 | 5,045 | 2810,74 | 3818,61 | 4284 | 758 |
| 10 | 0,367462 | 2,25406 | 1,00000 | 252 | 252 | 5,085 | 2810,74 | 3859,12 | 4284 | 758 |

Cả 10 bước có loss, chuẩn gradient và chênh lệch adapter hữu hạn. Mọi tensor adapter nhận gradient, nền không có gradient. Bước 1 chỉ B thay đổi như ở 13.8 khi B khởi tạo bằng 0. Bước 2–10 cả 252 A và 252 B đều đổi. Chín bước có norm trước clipping lớn hơn 1. Loss dao động giữa các lô khác nhau, không dùng xu hướng này để chọn mô hình.

Allocated cuối bước giữ ở 2.810,74 MiB. Reserved tăng từ 4.048 lên 4.076 rồi 4.284 MiB tại bước 5, giữ mức này đến bước 10 dù đỉnh allocated dao động. Điều này phù hợp với việc bộ cấp phát giữ vùng nhớ để tái sử dụng. Mười bước chưa đủ để kết luận về rò rỉ dài hạn. Nhiệt độ cao nhất quan sát cuối bước S là 63,60 °C.

Trong các tiến trình hoàn chỉnh, đỉnh allocated/reserved khi nạp là 2.009,91/2.030 MiB và khi chuẩn bị gồm gắn adapter là 3.157,33/3.274 MiB. Đỉnh huấn luyện cũng là đỉnh toàn phiên tương ứng. Mức cao nhất trong khảo sát là G với 4.386,04/4.946 MiB. Không có CUDA OOM trong các kịch bản đã chạy.

## 11. Ước tính thời gian huấn luyện thuần

Tổng thời gian đo 10 bước S là 51,719 giây. Bước đầu mất 5,696 giây. Chín bước sau mất 46,023 giây cho 144 mẫu, tương đương 5,113661 giây/bước, 3,129 mẫu/s, 274,385 token thực/s và 12,515 token giám sát/s. Dùng trung bình bước 2–10 nhân với 11.424 / 16 = 714 bước mỗi epoch.

| Epoch | Bước | Phút huấn luyện thuần ước tính |
| ---: | ---: | ---: |
| 1 | 714 | 60,85 |
| 2 | 1.428 | 121,71 |
| 3 | 2.142 | 182,56 |

Chưa đo thời gian đánh giá Validation, lưu checkpoint và chuẩn bị dữ liệu trong vòng lặp dài. Chưa tính khởi động, chênh lệch phân bố độ dài, tải nền, nhiệt độ và giới hạn công suất kéo dài. Đây là ngoại suy từ thời gian huấn luyện ngắn, không cam kết thời gian thực tế.

## 12. Cấu hình đề xuất

Đề xuất thử tiếp micro batch 2, accumulation 8, lô hiệu dụng 16, max_length 256 và đệm động. Lô 2 chạy được chuỗi dài nhất và còn 758 MiB trống ở cuối các bước S nặng nhất theo chỉ số CUDA trống. Cần chú ý F chỉ còn 420 MiB khi có chuỗi 246. Chưa phê duyệt cấu hình chính thức. Chưa cần hạ giới hạn xuống 192.

## 13. Giới hạn

Ba bước lặp cùng lô không đại diện thông lượng dài hạn. S chưa chứa chuỗi 246 token và chưa thử tích lũy trên các lô cực dài liên tiếp. Không kiểm chứng 256 token thực vì Train dài nhất 246. Chưa đo H, chưa đánh giá Validation hoặc Test trong khảo sát. Dữ liệu và nhãn chỉ phục vụ kiểm tra kỹ thuật. Không lưu hay merge adapter, không lưu trạng thái AdamW hoặc checkpoint.

## 14. Kết luận

Micro batch 2 × 8 khả thi trong 10 bước đã đo trên GPU 6 GiB. Sau khi tiến trình kết thúc, GPU trống 5.920 MiB, tải 0%, nhiệt độ 51,08 °C. SHA-256 khớp trước và sau cho 7 tệp snapshot, 3 notebook và 7 tệp processed v1. Kiểm thử CPU độc lập đạt 79/79 trong 12,470 giây. Chưa tiến hành huấn luyện chính thức. E0/E1 phải khởi tạo riêng từ nền gốc.
