# Bước 13.7–13.8 — Kiểm thử một bước QLoRA trên Qwen2.5-3B-Instruct

19/12/2026 · Mã nguồn nền `850019d4` · [Script thực nghiệm](../scripts/smoke_qwen_qlora_training.py)

## 1. Mục tiêu

Xác minh có thể gắn LoRA, truyền gradient và cập nhật adapter đúng một lần trên RTX 4050 Laptop GPU 6 GiB. Phép thử dùng một mẫu Train để kiểm tra kỹ thuật. Không đánh giá chất lượng phân loại.

## 2. Phần cứng và phần mềm

Windows 64-bit, RAM 15,73 GiB, RTX 4050 Laptop GPU 6.141 MiB, Python 3.12.10 trong `.venv`, PyTorch 2.10.0+cu128, Transformers 5.27.1, PEFT 0.22.0 và bitsandbytes 0.51.0. CUDA hoạt động và kiểm tra hỗ trợ BF16 đạt. Seed 42 cho Python, NumPy, PyTorch và CUDA, không ép thuật toán xác định. Lệnh đã dùng từ gốc dự án trong PowerShell dưới đây thực hiện một cập nhật mỗi lần chạy.

```powershell
$env:PYTHONHASHSEED = "42"
.\.venv\Scripts\python.exe -B -u scripts/smoke_qwen_qlora_training.py
```

## 3. Cấu hình QLoRA

Nạp ngoại tuyến `Qwen/Qwen2.5-3B-Instruct`, revision `aa8e72537993ba99e69dfaafa59ed015b17504d1` từ safetensors trong `.cache/huggingface/hub`, theo [bước 13.5](13_qwen_nf4_loading.md). NF4 4-bit, double quantization, tính toán BF16, tắt Hub kernels và nạp bất đồng bộ. Toàn bộ tham số và buffer ở cuda:0, không có meta hoặc offload.

Đặt `use_cache=False`. Gọi `prepare_model_for_kbit_training` với `use_gradient_checkpointing=True` và `activation_checkpointing_kwargs={"use_reentrant": False}` theo API cục bộ. Xác nhận checkpointing hoạt động và toàn bộ nền đóng băng. Embedding, 73 RMSNorm và lm_head chuyển từ BF16 sang FP32. Embedding và lm_head vẫn dùng chung trọng số. CUDA allocated tăng từ 1.969,33 lên 2.564,29 MiB ở bước này.

Gắn bằng `get_peft_model` với CAUSAL_LM, r = 8, alpha = 16, dropout = 0,05, bias = none. Tắt inference_mode, rsLoRA và DoRA. Cấu hình chỉ tồn tại trong phép thử.

## 4. Các module mục tiêu

Mỗi block có đúng một lớp Linear4bit của từng nhóm. Kiểm tra kích thước A = (8, đầu vào), B = (đầu ra, 8) trên từng lớp.

| Projection | Đầu vào | Đầu ra | Số lớp | Tham số LoRA/lớp | Tổng |
| --- | ---: | ---: | ---: | ---: | ---: |
| q_proj | 2.048 | 2.048 | 36 | 32.768 | 1.179.648 |
| k_proj | 2.048 | 256 | 36 | 18.432 | 663.552 |
| v_proj | 2.048 | 256 | 36 | 18.432 | 663.552 |
| o_proj | 2.048 | 2.048 | 36 | 32.768 | 1.179.648 |
| gate_proj | 2.048 | 11.008 | 36 | 104.448 | 3.760.128 |
| up_proj | 2.048 | 11.008 | 36 | 104.448 | 3.760.128 |
| down_proj | 11.008 | 2.048 | 36 | 104.448 | 3.760.128 |
| Tổng | | | 252 | | 14.966.784 |

## 5. Số tham số huấn luyện

Tổng lý thuyết của 8 × (đầu vào + đầu ra) khớp tổng số phần tử thực của 504 tensor FP32. Adapter chiếm 59.867.136 byte (57,09 MiB). Với nền NF4, dùng kích thước logic của từng ma trận thay cho số phần tử UINT8 đóng gói và chỉ đếm trọng số dùng chung một lần.

| Đại lượng | Giá trị |
| --- | ---: |
| Tham số nền đóng băng | 3.085.938.688 |
| Tham số LoRA được phép huấn luyện | 14.966.784 |
| Tổng tham số logic | 3.100.905.472 |
| Tỷ lệ được phép huấn luyện | 0,482659% |

Đối chiếu tập đối tượng tham số xác nhận chỉ A và B được truyền cho optimizer. Tỷ lệ trên mô tả quyền cập nhật. Mục 10 báo cáo thay đổi thực ở cấp tensor.

## 6. Chuẩn bị dữ liệu

Kiểm tra metadata và SHA-256 của metadata, bảng văn bản Train và bảng token Train v1. Tái sử dụng [TokenDataset](../src/data/processed.py) và [TrainingCollator](../src/data/collators.py) trực tiếp để chỉ mở bảng Train. Trong 11.424 mẫu, chọn khoảng cách tuyệt đối nhỏ nhất đến trung vị sequence_length, rồi ưu tiên original_index nhỏ nhất. Không dùng loss hoặc dự đoán để chọn.

| original_index | Cảm xúc | Trung vị | Prompt | Chuỗi | Completion | Giám sát |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 27 | 0 · Tiêu cực | 83 | 78 | 83 | 5 | 4 |

Batch size 1, tích lũy 1, giới hạn 256, đệm động bên phải. Không đọc bảng Validation hoặc Test trong tiến trình huấn luyện.

## 7. Completion-only Loss

Kiểm tra input_ids, attention_mask và labels sau collator khớp mẫu đã lưu. Toàn bộ 78 token prompt có nhãn −100. Bốn đích là `45351, 124634, 129541` (Tiêu cực) và EOS `151645`. Token xuống dòng cuối `198` có nhãn −100. Lô một mẫu không phát sinh PAD, do đó chưa kiểm chứng vị trí PAD thực trong lần chạy này. Không dựng lại hoặc dịch labels. Mô hình xử lý dịch đích nội bộ.

## 8. Forward và backward

Dùng PyTorch trực tiếp, BF16 autocast, không GradScaler hoặc scheduler. AdamW chỉ nhận adapter với learning rate 1e-4, weight decay 0, betas (0,9 và 0,999), eps 1e-8, foreach=False. Sau phép đo eval đầu, chuyển về train, xóa gradient bằng set_to_none=True và đọc loss từ forward. Loss hữu hạn, requires_grad=True, đồ thị NllLossBackward0. Chạy một backward, kiểm tra gradient, clipping rồi gọi đúng một optimizer.step(). Xóa gradient sau kiểm tra và xác nhận không còn gradient trên các tham số.

## 9. Kiểm định gradient

| Nhóm | Tensor có gradient | Khác 0 | Bằng 0 | Thiếu | NaN | Inf | Chuẩn L2 | Trị tuyệt đối lớn nhất |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 252 | 0 | 252 | 0 | 0 | 0 | 0 | 0 |
| B | 252 | 252 | 0 | 0 | 0 | 0 | 53,844501 | 5,40625 |
| Tổng | 504 | 252 | 252 | 0 | 0 | 0 | 53,844501 | 5,40625 |

Nền không có gradient. Chuẩn toàn cục trước clipping là 53,844501, sau clipping là 1,000000 với max_norm = 1. Khởi tạo thực tế cho thấy 252 A khác 0 và 252 B bằng 0. Với nhánh LoRA tỷ lệ với BA, đạo hàm theo A chứa B nên gradient A bằng 0 ở lần backward đầu phù hợp với khởi tạo.

## 10. Kiểm định cập nhật tham số

Giữ bản sao adapter trên CPU và so sánh sau cập nhật. Không sao chép toàn bộ nền.

| Nhóm | Tensor đổi | Không đổi | L2 của chênh lệch | Mức đổi tuyệt đối lớn nhất |
| --- | ---: | ---: | ---: | ---: |
| A | 0 | 252 | 0 | 0 |
| B | 252 | 0 | 0,2847999433 | 0,000100000012 |
| Tổng | 252 | 252 | 0,2847999433 | 0,000100000012 |

50% tensor adapter thay đổi. Không đếm số phần tử riêng lẻ thay đổi. Ba ma trận nền q_proj đóng gói ở block 0, 18 và 35 bằng nhau từng phần tử trước và sau bước cập nhật. So sánh trực tiếp này chỉ bao phủ ba ma trận đại diện.

## 11. Phân tích loss

| Phép đo trên cùng mẫu Train | Loss |
| --- | ---: |
| Eval trước | 0,307295144 |
| Train | 0,307295144 |
| Eval sau | 0,000200960 |
| Eval sau trừ trước | −0,307094184 |

Hai phép đo eval dùng eval() và no_grad(), tắt dropout. Ban đầu B bằng 0 nên nhánh LoRA chưa đóng góp dù dropout bật khi train. Mức giảm chỉ phản ánh bốn đích trên chính câu vừa cập nhật, không đo khả năng tổng quát hóa.

## 12. RAM và VRAM

Dùng memory_snapshot từ [resources.py](../src/utils/resources.py), bộ cấp phát PyTorch và nvidia-smi. Đơn vị bộ nhớ là MiB. A/R là allocated/reserved của PyTorch. Đỉnh A/R tính từ lần đặt lại gần nhất. Hai cột GPU dùng và trống là số toàn thiết bị do nvidia-smi báo, có thể không cộng đủ 6.141 MiB. Cột CUDA trống dùng mem_get_info.

| Mốc | RAM trống | RSS | A | R | Đỉnh A | Đỉnh R | CUDA trống | GPU dùng | GPU trống | Tải % | °C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T0 | 4563,59 | 483,01 | — | — | — | — | — | 0 | 5920 | 0 | 37,83 |
| T1 | 4544,05 | 603,64 | 0,00 | 0,00 | 0,00 | 0,00 | 5080,00 | 73 | 5848 | 5 | 38,79 |
| T2 | 4156,82 | 956,79 | 1969,33 | 2030,00 | 2009,91 | 2030,00 | 3038,00 | 2115 | 3806 | 19 | 40,41 |
| T3 | 4143,88 | 971,43 | 2564,29 | 3218,00 | 3157,33 | 3218,00 | 1850,00 | 3303 | 2618 | 0 | 40,35 |
| T4 | 4139,88 | 985,62 | 2621,38 | 3274,00 | 2621,52 | 3274,00 | 1794,00 | 3359 | 2562 | 1 | 42,13 |
| T5 | 4084,75 | 1054,20 | 2621,39 | 3274,00 | 2621,39 | 3274,00 | 1794,00 | 3359 | 2562 | 0 | 42,08 |
| T6 | 3455,16 | 1668,63 | 3296,02 | 3434,00 | 3397,37 | 3434,00 | 1618,00 | 3535 | 2386 | 16 | 43,55 |
| T7 | 3415,25 | 1672,97 | 2696,55 | 3498,00 | 3392,23 | 3498,00 | 1546,00 | 3607 | 2314 | 25 | 43,01 |
| T8 | 3299,16 | 1777,47 | 2810,74 | 3604,00 | 2811,75 | 3604,00 | 1440,00 | 3713 | 2208 | 7 | 41,96 |
| T9 | 3285,68 | 1784,25 | 18,25 | 1974,00 | 3400,72 | 3604,00 | 3070,00 | 2083 | 3838 | 0 | 42,02 |

T0 trước CUDA, T1 sau khởi tạo, T2 sau nạp NF4, T3 sau chuẩn bị k-bit, T4 sau gắn adapter, T5 sau tạo optimizer, T6 sau forward, T7 sau backward, T8 sau cập nhật và T9 sau thu gom rác, giải phóng cache trong tiến trình. Ngay trước nạp, RAM khả dụng 4.130,63 MiB, RSS 879,21 MiB, CUDA trống 5.080 MiB.

Đỉnh allocated của bước huấn luyện là **3.397,37 MiB** ở forward. Đỉnh toàn phiên là **3.400,72 MiB** khi eval sau cập nhật. Đỉnh reserved đạt **3.604 MiB**. Các số này gồm nền, adapter và bộ nhớ tính toán, không phải footprint trọng số. AdamW sau cập nhật có 119.734.272 byte tensor trạng thái trên GPU (114,19 MiB) và 2.016 byte trên CPU.

T9 vẫn còn 18,25 MiB allocated và 1.974 MiB reserved trong tiến trình. Đỉnh tại T9 bao gồm eval sau. Khi tiến trình đã thoát, nvidia-smi báo 0 MiB dùng, 5.920 MiB trống như T0, tải 0%, 41,54 °C. Không xảy ra CUDA OOM.

## 13. Thời gian thực thi

Đồng bộ CUDA trước và sau từng khoảng, đặt lại thống kê đỉnh theo giai đoạn và giữ cực đại toàn phiên.

| Giai đoạn | Giây | Đỉnh allocated (MiB) | Đỉnh reserved (MiB) |
| --- | ---: | ---: | ---: |
| Nạp NF4 | 11,746393 | 2009,91 | 2030,00 |
| Chuẩn bị k-bit | 0,226550 | 3157,33 | 3218,00 |
| Gắn LoRA | 0,741256 | 2621,52 | 3274,00 |
| Tạo AdamW | 0,000537 | 2621,39 | 3274,00 |
| Đánh giá trước | 1,468506 | 3277,41 | 3312,00 |
| Forward | 0,601379 | 3397,37 | 3434,00 |
| Backward | 1,145383 | 3392,23 | 3498,00 |
| Cập nhật AdamW | 0,318114 | 2811,75 | 3604,00 |
| Đánh giá sau | 0,352163 | 3400,72 | 3604,00 |

Từ ngay trước forward đến hết cập nhật mất **2,715179 giây**, gồm đo tài nguyên giữa các pha, kiểm tra gradient và clipping. Tổng này loại trừ hai lần eval, nạp mô hình và đối chiếu sau cập nhật.

## 14. Giới hạn thực nghiệm

Một mẫu dài 83 token, một lần cập nhật, không đo liên tục đỉnh RAM hay toàn bộ VRAM thiết bị. Chưa xác minh độ ổn định khi lặp nhiều bước, chuỗi dài 256 token, lô lớn hơn hoặc cấu hình khác. Không dùng phép đo này để kết luận về chất lượng phân loại, E0 hoặc E1.

## 15. Kết luận

Hoàn thành khởi tạo adapter và một bước QLoRA thực trên GPU. Đường truyền gradient, clipping, cập nhật B và thu hồi tài nguyên hoạt động trong điều kiện đã thử. Kiểm thử CPU độc lập đạt 79/79 trong 37,575 giây. SHA-256 trước và sau khớp cả 7 tệp snapshot, 3 notebook và 7 tệp processed v1.

Adapter và optimizer chỉ tồn tại trong bộ nhớ. Không lưu, không merge, không tạo checkpoint. E0 phải nạp lại nền gốc chưa gắn adapter. Có thể xem xét bước 13.9 sau rà soát. Chưa triển khai bước đó.
