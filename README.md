# Vietnamese-SLM-PEFT

**Đề tài đồ án môn Học máy**

Tối ưu thích nghi các mô hình ngôn ngữ nhỏ bằng kỹ thuật tinh chỉnh tham số hiệu quả cho xử lý ngôn ngữ tiếng Việt.

**Đã hoàn thành bước 10.4.4** về phân tích độ dài phản hồi UIT-VSFC bằng histogram, boxplot và khoảng tứ phân vị (IQR). Bước 10.4.5 sẽ đo độ dài theo token của Qwen2.5-3B-Instruct. Xem [nhật ký tiến độ](PROGRESS.md) để biết các số liệu và vấn đề còn mở.

## Mục tiêu và phạm vi nghiên cứu

- So sánh LoRA, QLoRA, DoRA và AdaLoRA trên Qwen2.5-1.5B-Instruct và Qwen2.5-3B-Instruct.
- Nghiên cứu cách phân bổ rank LoRA theo độ quan trọng của từng lớp dựa trên gradient.
- Đánh giá chất lượng theo tác vụ, mức sử dụng VRAM và thời gian huấn luyện.
- Xây dựng ứng dụng minh họa bằng Gradio sau khi có mô hình phù hợp.

| Bộ dữ liệu | Tác vụ | Trạng thái |
| --- | --- | --- |
| UIT-VSFC | Phân loại cảm xúc phản hồi sinh viên | Đã tải và phân tích khám phá đến bước 10.4.4 |
| ViNLI | Suy luận ngôn ngữ tự nhiên tiếng Việt | Dự kiến |
| VietNews | Tóm tắt văn bản tiếng Việt | Dự kiến |

Với UIT-VSFC, đầu vào là `sentence`, nhãn đích là `sentiment`. Ba lớp gồm `0` tiêu cực, `1` trung tính và `2` tích cực. Macro-F1 là chỉ số chính. Giữ nguyên các tập chính thức, dùng tập validation để lựa chọn cấu hình và dành tập test cho đánh giá cuối cùng.

Đến mốc này, dự án đã kiểm tra GPU, thử NF4 với ma trận giả lập và phân tích dữ liệu. Chưa có kết quả huấn luyện, so sánh các phương pháp PEFT hoặc đo VRAM khi tinh chỉnh Qwen.

## Cấu trúc dự án

| Đường dẫn | Chức năng |
| --- | --- |
| [notebooks/00_environment_check.ipynb](notebooks/00_environment_check.ipynb) | Kiểm tra môi trường, GPU, NF4 và ví dụ về chỉ số đánh giá |
| [notebooks/01_uit_vsfc_analysis.ipynb](notebooks/01_uit_vsfc_analysis.ipynb) | Thu thập và phân tích khám phá UIT-VSFC |
| [figures/](figures/) | Bốn biểu đồ PNG đã xuất từ Notebook 01 |
| `data/raw/`, `data/processed/` | Dữ liệu gốc và dữ liệu sau tiền xử lý, lưu riêng trên máy |
| `src/`, `configs/` | Dự kiến chứa mã nguồn dùng chung và cấu hình thực nghiệm |
| `models/`, `adapters/`, `logs/` | Trọng số, adapter và nhật ký cục bộ |
| `results/`, `reports/` | Kết quả tổng hợp và tài liệu nghiên cứu |
| `demo/` | Ứng dụng Gradio dự kiến |
| [requirements.txt](requirements.txt) | 118 gói đã ghi phiên bản |
| [AGENTS.md](AGENTS.md), [PROGRESS.md](PROGRESS.md) | Quy tắc làm việc với Codex và tiến độ dự án |
| [.gitignore](.gitignore) | Quy định các tệp cục bộ không đưa vào Git |

Git không lưu thư mục rỗng. Một số thư mục trong bảng chỉ có trên máy làm việc cho đến khi có tệp được quản lý.

## Môi trường đã kiểm tra

| Thành phần | Cấu hình |
| --- | --- |
| Hệ điều hành và công cụ | Windows 64-bit, PowerShell, VS Code, Jupyter Notebook |
| Phần cứng | NVIDIA GeForce RTX 4050 Laptop GPU, VRAM khoảng 6 GiB, RAM 16 GB |
| Trình điều khiển và tính toán | NVIDIA 621.47, PyTorch 2.10.0+cu128, CUDA 12.8 của PyTorch, hỗ trợ BF16 |
| Python và kernel | Python 3.12.10, môi trường `.venv`, ipykernel 7.4.0 |
| Thư viện mô hình | transformers 5.27.1, peft 0.22.0, accelerate 1.16.0, bitsandbytes 0.51.0, trl 1.20.0 |
| Phân tích dữ liệu | datasets 5.2.0, pandas 3.1.2, numpy 2.5.5, matplotlib 3.11.2, seaborn 0.13.2 |

## Sử dụng trên Windows

### Môi trường hiện có

Mở PowerShell tại thư mục gốc của dự án. Trên máy hiện tại, đường dẫn là `D:\Vietnamese-SLM-PEFT`.

```powershell
Set-Location D:\Vietnamese-SLM-PEFT
.\.venv\Scripts\Activate.ps1
python -c "import sys, torch; print(sys.executable, sys.version); print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python -m pip check
```

Nếu PowerShell không cho kích hoạt tập lệnh, có thể gọi thẳng `.\.venv\Scripts\python.exe` thay cho `python`. Trong VS Code, chọn đúng trình thông dịch này ở **Python: Select Interpreter** và chọn kernel **.venv (3.12.10)** trong mỗi notebook. Kiểm tra `sys.executable` khi cần xác nhận.

### Dựng lại trên máy mới

Chỉ dùng các lệnh sau trong **bản dự án mới chưa có môi trường ảo**, với Python 3.12.10 và trình điều khiển GPU phù hợp. Các lệnh cài thư viện cần kết nối mạng. Bản PyTorch dùng CUDA có nguồn cài riêng được ghi trong Notebook 00.

```powershell
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "torch==2.10.0+cu128" --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

## Tái lập phần đã hoàn thành

Nếu chỉ cần xem kết quả, mở hai notebook và các hình trong `figures/`. Để tính lại, dùng bản làm việc riêng và chạy từng ô theo thứ tự bên dưới. Số ô được đếm từ 1, gồm cả Markdown. Các ô vẽ hình ghi tệp PNG theo tên cố định.

1. **Kiểm tra môi trường.** Trong Notebook 00, chọn các ô kiểm tra Python, CUDA và nhân ma trận (1, 3, 5), kiểm tra bitsandbytes (14) và thử NF4 (16). Ô 16 dùng seed 42 và ma trận FP16 kích thước 1.024 × 1.024. Bỏ qua các ô `%pip install` và ô 22 ghi lại `requirements.txt`. Các ô 20–21 dùng nhãn ví dụ khác UIT-VSFC.
2. **Chuẩn bị đường dẫn.** Chạy ô 2–3 của Notebook 01 rồi chạy đoạn mã “Đặt đường dẫn trong phiên Jupyter” bên dưới để khởi tạo `DATASET_DIR` trước khi bỏ qua ô 4. Hai notebook có đường dẫn tuyệt đối của máy ban đầu. Đoạn mã này lấy thư mục gốc theo vị trí chạy hiện tại, từ thư mục gốc hoặc `notebooks/`.
3. **Chuẩn bị UIT-VSFC.** Nguồn là `uitnlp/vietnamese_students_feedback` trên Hugging Face. Dữ liệu gốc không nằm trong Git. Nếu đã có đủ ba tệp Parquet, bỏ qua ô 4 tải dữ liệu. Nếu dựng lại từ đầu, dùng đoạn tải riêng bên dưới trong thư mục đích mới, trống. Bản cục bộ ghi nhận revision `2d76906157232f87e9883fa37ebfc91ffdee1f83` của nhánh `refs/convert/parquet`.
4. **Đọc và kiểm tra.** Chạy lần lượt các ô mã từ 5 đến 23. Đối chiếu 11.426 mẫu train, 1.583 mẫu validation, 3.166 mẫu test và hai dòng train có nhãn mâu thuẫn. Với test, các ô hiện có chỉ kiểm tra cấu trúc và chất lượng dữ liệu.
5. **Phân tích và đối chiếu.** Chạy các ô mã 25–39 trong bản làm việc riêng để tạo biểu đồ, sau đó chạy ô 40 định nghĩa hàm IQR trước ô 41 gọi hàm. So sánh với [số liệu đã ghi nhận](PROGRESS.md). Các thống kê độ dài và IQR được tính trên tập train.

### Đặt đường dẫn trong phiên Jupyter

Đoạn mã này cũng khởi tạo `DATASET_DIR` khi bỏ qua ô tải dữ liệu. Các đường dẫn xuất hình trỏ đến bản làm việc đang dùng.

```python
from pathlib import Path

current_dir = Path.cwd()
PROJECT_ROOT = current_dir.parent if current_dir.name == "notebooks" else current_dir
RAW_DATA = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"
FIGURES = PROJECT_ROOT / "figures"
DATASET_DIR = RAW_DATA / "uit_vsfc"
```

### Tải lại riêng UIT-VSFC trên bản dự án mới

Chỉ thực hiện khi cần tải dữ liệu vào thư mục trống. Đoạn mã ghim revision để tái lập bản Parquet đã phân tích.

```python
from huggingface_hub import snapshot_download

if DATASET_DIR.exists() and any(DATASET_DIR.iterdir()):
    raise FileExistsError("Thư mục đã có dữ liệu. Hãy kiểm tra trước khi tải.")

snapshot_download(
    repo_id="uitnlp/vietnamese_students_feedback",
    repo_type="dataset",
    revision="2d76906157232f87e9883fa37ebfc91ffdee1f83",
    allow_patterns=["default/*/*.parquet"],
    local_dir=DATASET_DIR,
)
```

Mỗi tập có một tệp tại `data/raw/uit_vsfc/default/<tập>/0000.parquet`, với tên tập là `train`, `validation` hoặc `test`. Việc tái lập đến bước 10.4.4 không cần tokenizer hay trọng số Qwen.
