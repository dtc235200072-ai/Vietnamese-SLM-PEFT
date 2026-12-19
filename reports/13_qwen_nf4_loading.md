# Nạp Qwen2.5-3B-Instruct NF4 và đo bộ nhớ trên RTX 4050 Laptop GPU

Ngày 19/12/2026 · Bước 13.1–13.5 · Mã nguồn tại `4e3bf1d3`

**Kết quả chính.** Qwen2.5-3B-Instruct nạp thành công trong 13,524 giây trên một GPU 6 GiB. Cả 252 projection đều dùng NF4. CUDA báo còn 3.038 MiB ngay sau khi nạp. Phép thử kết thúc sau kiểm tra cấu trúc và giải phóng bộ nhớ, trước khi chạy suy luận.

## 1. Mục tiêu thực nghiệm

Kiểm tra liệu GPU có chứa được toàn bộ mô hình lượng tử hóa khi không chuyển trọng số sang CPU hoặc đĩa. Đo chi phí nạp, xác nhận vị trí và kiểu dữ liệu của các lớp dự kiến dùng cho PEFT, đồng thời kiểm tra khả năng thu hồi bộ nhớ sau khi kết thúc tiến trình.

## 2. Phần cứng và phần mềm

| Thành phần | Môi trường thực nghiệm |
| --- | --- |
| Hệ thống | Windows 64-bit, RAM 15,73 GiB |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU 6 GiB, NVML báo 6.141 MiB |
| Trình điều khiển và GPU | 621.47, compute capability 8.9 |
| Python | 3.12.10 trong `.venv`, chạy với `-B` |
| PyTorch | 2.10.0+cu128 |
| Transformers và bitsandbytes | 5.27.1 và 0.51.0 |
| Phiên bản trong [requirements.txt](../requirements.txt) | Accelerate 1.16.0, psutil 7.2.2 |

Bước 13.1 xác nhận CUDA, FP16, BF16, NF4 và Linear4bit hoạt động. Không thay đổi pagefile hay cấu hình hệ thống.

## 3. Nguồn và phiên bản mô hình

Bước 13.2 xác nhận truy xuất ngoại tuyến 7/7 tệp của [Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1) trong `.cache/huggingface/hub`. Mô hình và tokenizer cùng dùng revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`. Phép thử truyền revision trực tiếp khi nạp, giữ nguyên `model_revision: null` trong [cấu hình dự án](../configs/models/qwen2_5_3b.json).

## 4. Kiểm định trọng số

Ở bước 13.3, SHA-256 của cả hai tệp safetensors khớp với nguồn chính thức. Khi kiểm tra lại cấu trúc trước bước 13.4, tên tensor và tệp chứa khớp với `model.safetensors.index.json`. Các khoảng byte liên tiếp, không trùng tên, kích thước khớp với hình dạng tensor BF16. Lần kiểm tra cấu trúc này không tính lại SHA-256.

| Tệp | Tensor | Byte dữ liệu tensor, chưa gồm tiêu đề |
| --- | ---: | ---: |
| `model-00001-of-00002.safetensors` | 264 | 3.968.628.736 |
| `model-00002-of-00002.safetensors` | 170 | 2.203.248.640 |
| Tổng | 434 | 6.171.877.376 |

Mỗi phần tử BF16 chiếm hai byte. Tổng cộng có 3.085.938.688 tham số logic.

## 5. Phương pháp lượng tử hóa NF4

bitsandbytes lượng tử hóa trọng số của bảy projection trong mỗi block khi nạp. Hai mã NF4 4-bit được đóng gói trong một phần tử UINT8. Double quantization lượng tử hóa thêm các hệ số tỷ lệ. Phép tính của Linear4bit dùng BF16. Embedding, các lớp chuẩn hóa, bias và đầu ra dùng BF16.

Để kiểm tra số tham số logic, cộng tích số chiều đầu vào và đầu ra của từng ma trận lượng tử hóa với số phần tử của các tham số còn lại. Chỉ đếm một lần mỗi đối tượng trọng số dùng chung. Giá trị `numel()` của Params4bit phản ánh các phần tử đã đóng gói.

## 6. Cấu hình khởi tạo

Tiến trình đặt `HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` trước khi nhập thư viện và dùng `PYTHONHASHSEED=42`. Không lấy mẫu từ dữ liệu nghiên cứu.

| Thành phần | Giá trị của lần hoàn chỉnh |
| --- | --- |
| BitsAndBytesConfig | `load_in_4bit=True`, `bnb_4bit_quant_type="nf4"`, `bnb_4bit_use_double_quant=True`, `bnb_4bit_compute_dtype=torch.bfloat16` |
| AutoModelForCausalLM.from_pretrained | `dtype=torch.bfloat16`, `device_map={"": 0}`, `use_safetensors=True` |
| Truy xuất cục bộ | `local_files_only=True`, `trust_remote_code=False` |
| Đọc trọng số | `disable_mmap=False`, `HF_DEACTIVATE_ASYNC_LOAD=1` để ánh xạ tệp vào bộ nhớ và tắt nạp bất đồng bộ |
| Kernel | `USE_HUB_KERNELS=0`, `use_kernels=False` |
| Sau khi nạp | `model.eval()`, xác nhận `model.training=False` |

Lần đầu dừng lúc 18:41:58 vì Transformers tìm phiên bản 2 của `kernels-community/rotary` ngoài cache ngoại tuyến. Tắt Hub kernels trong tiến trình cho phép dùng triển khai sẵn có. Lần thứ hai nạp xong trong 14,097 giây nhưng phép kiểm tra lúc 18:42:52 gặp `AttributeError` khi truy cập `hf_device_map`. Lần thứ ba kiểm tra thiết bị trực tiếp và hoàn tất với mã thoát 0. Các bảng dưới đây chỉ dùng lần thứ ba.

## 7. Phương pháp đo tài nguyên

[measure_phase](../src/utils/resources.py) đồng bộ CUDA và đặt lại thống kê đỉnh trước khi nạp, rồi đồng bộ khi kết thúc khoảng đo. Thời gian nạp loại trừ khởi tạo tokenizer và kiểm tra cấu trúc. Một tiến trình bên ngoài theo dõi RAM khả dụng, RSS (bộ nhớ thường trú của tiến trình), bộ nhớ cam kết của Windows và GPU qua psutil, Windows Performance API và NVML.

Chu kỳ mục tiêu là 100 ms. Trong khoảng nạp, 134 mẫu có khoảng cách trung bình 101,31 ms. Toàn phiên có 316 mẫu. Lấy mẫu có thể bỏ sót đỉnh ngắn. PyTorch ghi đỉnh riêng bằng bộ cấp phát CUDA. Đơn vị MiB và GiB tương ứng 2²⁰ và 2³⁰ byte.

## 8. Kết quả đo RAM và VRAM

### Toàn hệ thống và tiến trình

Các cột bộ nhớ dùng MiB. VRAM dùng và trống là số đo NVML toàn thiết bị. Committed là lượng bộ nhớ Windows đã cam kết cho toàn hệ thống. Dấu gạch ngang chỉ giá trị không áp dụng.

| Mốc | RAM khả dụng | RSS | Committed | VRAM dùng | VRAM trống | GPU | °C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T0 · Trước CUDA | 5.793,70 | 506,02 | 15.027,80 | 221,00 | 5.920,00 | 0% | 39 |
| T1 · Sau khởi tạo và đồng bộ CUDA | 5.690,98 | 626,80 | 15.200,33 | 293,59 | 5.847,41 | 0% | 40 |
| T2 · Sau tokenizer | 5.497,40 | 840,29 | 15.406,64 | 293,59 | 5.847,41 | 0% | 41 |
| T3 · Trước nạp | 5.494,98 | 840,40 | 15.404,35 | 293,59 | 5.847,41 | 0% | 41 |
| T4 · Sau nạp NF4 | 5.431,86 | 975,30 | 18.198,34 | 2.335,59 | 3.805,41 | 19% | 41 |
| T5 · Sau kiểm tra cấu trúc | 5.426,76 | 975,38 | 18.207,38 | 2.335,59 | 3.805,41 | 19% | 41 |
| T6 · Sau giải phóng mô hình | 5.435,08 | 975,41 | 16.425,48 | 307,59 | 5.833,41 | 0% | 41 |
| T7 · Sau khi tiến trình kết thúc | 6.412,52 | — | 13.492,50 | 221,00 | 5.920,00 | 0% | 39 |

### Bộ cấp phát CUDA của PyTorch

Allocated là bộ nhớ đang cấp cho tensor. Reserved là bộ nhớ do bộ cấp phát giữ, bao gồm phần đang dùng và phần dự trữ. Các cột dùng MiB. T6 vẫn hiển thị đỉnh lịch sử.

| Mốc | Allocated | Reserved | Đỉnh allocated | Đỉnh reserved |
| --- | ---: | ---: | ---: | ---: |
| T0 | — | — | — | — |
| T1 | 0 | 0 | 0 | 0 |
| T2 | 0 | 0 | 0 | 0 |
| T3 | 0 | 0 | 0 | 0 |
| T4 | 1.969,33 | 2.030 | 2.009,91 | 2.030 |
| T5 | 1.969,33 | 2.030 | 2.009,91 | 2.030 |
| T6 | 0,001 | 2 | 2.009,91 | 2.030 |
| T7 | — | — | — | — |

Trong 13,524 giây nạp, RAM khả dụng thấp nhất quan sát được là 4.273,32 MiB (4,17 GiB). Đỉnh RSS lấy mẫu đạt 2.080,34 MiB, gần với đỉnh 2.080,57 MiB do Windows ghi cho tiến trình. NVML ghi nhận tối đa 2.335,59 MiB VRAM dùng, GPU hoạt động 99% và nhiệt độ 42 °C.

Committed đạt tối đa 19.248,77 MiB trên giới hạn 26.855,87 MiB. Khi kiểm tra trước phép thử, pagefile dùng 120 trên 10.752 MiB. Đỉnh pagefile 2.050 MiB do Windows báo bao gồm hoạt động khác của hệ thống.

Sau khi xóa tham chiếu, thu gom rác và giải phóng cache CUDA, PyTorch còn giữ 2 MiB ở T6. Tại T7, NVML và nvidia-smi cùng báo 5.920 MiB trống, bằng T0. Không xảy ra CUDA OOM.

## 9. Kiểm định cấu trúc mô hình

`Qwen2ForCausalLM` có kiểu `qwen2`, 36 block, chiều ẩn 2.048, chiều trung gian 11.008, 16 đầu attention, 2 đầu key-value và từ vựng 151.936 token. Thuộc tính `is_loaded_in_4bit=True`. Cả 434 tensor tham số và hai buffer đều ở `cuda:0`. Không có tham số trên CPU hoặc meta, không phát hiện offload sang CPU hoặc đĩa.

Mỗi block chứa đúng một projection thuộc từng nhóm dưới đây. Cả 252/252 lớp đều dùng NF4 với double quantization.

| Projection | Số lớp | Đầu vào | Đầu ra | Kiểu lớp | Lưu trữ | Tính toán |
| --- | ---: | ---: | ---: | --- | --- | --- |
| `q_proj` | 36 | 2.048 | 2.048 | Linear4bit | UINT8 | BF16 |
| `k_proj` | 36 | 2.048 | 256 | Linear4bit | UINT8 | BF16 |
| `v_proj` | 36 | 2.048 | 256 | Linear4bit | UINT8 | BF16 |
| `o_proj` | 36 | 2.048 | 2.048 | Linear4bit | UINT8 | BF16 |
| `gate_proj` | 36 | 2.048 | 11.008 | Linear4bit | UINT8 | BF16 |
| `up_proj` | 36 | 2.048 | 11.008 | Linear4bit | UINT8 | BF16 |
| `down_proj` | 36 | 11.008 | 2.048 | Linear4bit | UINT8 | BF16 |

Có 73 lớp Qwen2RMSNorm, một Embedding và một Linear thông thường là `lm_head`, đều dùng BF16. Đã xác nhận `lm_head` và embedding dùng chung đối tượng trọng số.

| Nguồn | EOS ID | PAD ID |
| --- | --- | --- |
| Tokenizer | 151645 | 151643 |
| Cấu hình mô hình | 151645 | `None` |
| Cấu hình sinh | `[151645, 151643]` | 151643 |

## 10. Phân tích kết quả

### Tham số và dung lượng

| Trạng thái khi nạp | Tham số logic | Phần tử lưu trữ |
| --- | ---: | ---: |
| 252 tensor UINT8 đóng gói, `requires_grad=False` | 2.774.532.096 | 1.387.266.048 |
| 182 tensor BF16, `requires_grad=True` | 311.406.592 | 311.406.592 |
| Tổng | 3.085.938.688 | 1.698.672.640 |

Chế độ `eval()` vẫn giữ cờ gradient của tham số BF16. Chưa thực hiện bước chuẩn bị cho huấn luyện k-bit.

| Đại lượng | Byte | GiB |
| --- | ---: | ---: |
| BF16 lý thuyết | 6.171.877.376 | 5,748 |
| NF4 lý tưởng nếu mọi tham số chiếm 4 bit | 1.542.969.344 | 1,437 |
| Footprint do `model.get_memory_footprint()` báo | 2.010.079.744 | 1,872 |
| CUDA allocated tại T4 | 2.064.990.208 | 1,923 |
| Đỉnh CUDA allocated | 2.107.546.624 | 1,963 |
| Đỉnh CUDA reserved | 2.128.609.280 | 1,982 |

Footprint gồm 2.010.079.232 byte tham số và 512 byte buffer. Phần trọng số BF16 giải thích phần lớn chênh lệch so với mức 4-bit lý tưởng. Các tensor trạng thái lượng tử hóa quan sát được chiếm thêm 44.304.624 byte (42,25 MiB) ngoài footprint. Bộ cấp phát còn giữ vùng dự trữ. Không cộng footprint, allocated và reserved vì các phạm vi này chồng lấp.

Tính theo byte, `(1 − 2.010.079.744 / 6.171.877.376) × 100` cho mức giảm **67,43%** của footprint so với dung lượng trọng số BF16 lý thuyết. Chưa đo mức giảm tổng VRAM khi huấn luyện.

### Chênh lệch giữa NVML và CUDA

Ở T1, NVML báo 5.847,41 MiB trống và `torch.cuda.mem_get_info()` báo 5.080 MiB. So với 5.920 MiB tại T0, NVML ghi nhận giảm 72,59 MiB. Phần còn lại của chênh lệch 840 MiB là 767,41 MiB giữa hai API ở T1. Tại T4, NVML báo **3.805,41 MiB** trống và CUDA báo **3.038 MiB**, vẫn lệch 767,41 MiB. Chưa xác định được nguyên nhân ở cấp trình điều khiển hoặc hệ điều hành.

## 11. Giới hạn thực nghiệm

Thời gian báo cáo thuộc một lần hoàn chỉnh trên một máy sau hai lần xử lý lỗi tương thích. Chưa đánh giá độ biến thiên giữa các lần nạp hay ảnh hưởng của cache. Không đọc Train, Validation hoặc Test. Chưa chạy forward, sinh văn bản, đo KV cache, activation, tốc độ hay chất lượng đầu ra. Chưa gắn adapter, tính gradient hoặc tạo optimizer. Chưa thể kết luận về khả năng huấn luyện QLoRA ổn định.

## 12. Kết luận và hướng tiếp theo

Mô hình nền NF4 nằm trọn trên RTX 4050 Laptop GPU 6 GiB và giải phóng thành công sau phép thử. Mức trống 3.038 MiB theo CUDA là căn cứ thận trọng để lên kế hoạch đo suy luận. Bước **13.6** dự kiến kiểm thử suy luận văn bản tiếng Việt với Qwen2.5-3B-Instruct NF4. Bước này chưa thực hiện.
