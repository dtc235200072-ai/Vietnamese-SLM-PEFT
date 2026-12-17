# Vietnamese-SLM-PEFT

**Đề tài đồ án môn Học máy**

Tối ưu thích nghi các mô hình ngôn ngữ nhỏ bằng kỹ thuật tinh chỉnh tham số hiệu quả cho xử lý ngôn ngữ tiếng Việt.

**Tiến độ đến bước 10.9.** Đã tổng kết phân tích khám phá dữ liệu (EDA) UIT-VSFC và rà soát Notebook 01. Đã chạy thành công 70/70 ô mã từ kernel mới trên Windows. Xem [nhật ký tiến độ](PROGRESS.md) để biết các kiểm tra đã thực hiện và hạn chế còn lại.

## Mục tiêu và phạm vi nghiên cứu

- So sánh LoRA, QLoRA, DoRA và AdaLoRA trên Qwen2.5-1.5B-Instruct và Qwen2.5-3B-Instruct.
- Nghiên cứu cách phân bổ rank LoRA theo độ quan trọng của từng lớp dựa trên gradient.
- Đánh giá chất lượng theo tác vụ, mức sử dụng VRAM và thời gian huấn luyện.
- Xây dựng ứng dụng minh họa bằng Gradio sau khi có mô hình phù hợp.

| Bộ dữ liệu | Tác vụ | Trạng thái |
| --- | --- | --- |
| UIT-VSFC | Phân loại cảm xúc phản hồi sinh viên | Đã hoàn thành EDA, chưa thực hiện tiền xử lý chính thức |
| ViNLI | Suy luận ngôn ngữ tự nhiên tiếng Việt | Dự kiến |
| VietNews | Tóm tắt văn bản tiếng Việt | Dự kiến |

Với UIT-VSFC, đầu vào là `sentence`, nhãn đích là `sentiment`. Ba lớp gồm `0` tiêu cực, `1` trung tính và `2` tích cực. Macro-F1 là chỉ số chính. Giữ nguyên các tập chính thức, dùng tập validation để lựa chọn cấu hình và dành tập test cho đánh giá cuối cùng.

Đến mốc này, dự án đã kiểm tra GPU, thử NF4 với ma trận giả lập và phân tích dữ liệu. Chưa có kết quả huấn luyện, so sánh các phương pháp PEFT hoặc đo VRAM khi tinh chỉnh Qwen.

## Cấu trúc dự án

| Đường dẫn | Chức năng |
| --- | --- |
| [notebooks/00_environment_check.ipynb](notebooks/00_environment_check.ipynb) | Kiểm tra môi trường, GPU, NF4 và ví dụ về chỉ số đánh giá |
| [notebooks/01_uit_vsfc_analysis.ipynb](notebooks/01_uit_vsfc_analysis.ipynb) | EDA UIT-VSFC, 137 ô gồm 70 ô mã và 67 ô Markdown |
| [figures/](figures/) | Chín biểu đồ PNG đã xuất từ Notebook 01 |
| `data/raw/`, `data/processed/` | Dữ liệu gốc cục bộ và nơi dự kiến lưu sản phẩm tiền xử lý |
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
| Phân tích dữ liệu | datasets 5.2.0, pandas 3.1.2, numpy 2.5.5, matplotlib 3.11.2, seaborn 0.13.2, scikit-learn 1.10.0, SciPy 1.18.1, PyArrow 26.0.1 |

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

## Dữ liệu và kết quả EDA

UIT-VSFC gồm 16.175 phản hồi sinh viên. Mỗi bản ghi có `sentence`, `sentiment` và `topic`. Giữ nguyên cách chia chính thức.

| Tập | Số mẫu | Vai trò |
| --- | ---: | --- |
| Train | 11.426 | Phân tích, xây dựng quy trình và huấn luyện |
| Validation | 1.583 | Lựa chọn cấu hình |
| Test | 3.166 | Đánh giá cuối cùng, trong EDA chỉ kiểm tra tính toàn vẹn và giao nhau |

- Không phát hiện giá trị thiếu, dòng trùng toàn bộ trong từng tập hay câu chung giữa các tập theo nguyên văn và khóa chuẩn hóa. TF-IDF ký tự 3–5 chỉ học trên Train. Có 138 cặp đạt cosine ≥ 0,90 và 9 cặp đạt ≥ 0,95. Đây là số cặp, chưa đủ để kết luận có hoặc không có rò rỉ dữ liệu.
- Train có 5.325 mẫu tiêu cực, 458 trung tính và 5.643 tích cực. Lớp lớn nhất gấp 12,32 lần lớp nhỏ nhất. Bên cạnh Macro-F1, dự kiến báo cáo Accuracy, Precision, Recall, F1 từng lớp và ma trận nhầm lẫn.
- Phân tích độ dài phân biệt ký tự, đơn vị tách theo khoảng trắng và token. Có 627 mẫu vượt cả hai ngưỡng IQR và 760 mẫu vượt ít nhất một ngưỡng. Không loại mẫu chỉ vì vượt IQR hoặc gần trùng.
- Khi tiền xử lý, tách khỏi Train toàn bộ nhóm cùng nội dung chuẩn hóa nhưng khác `sentiment`. Lưu riêng để truy vết và phân tích định tính, không tự sửa nhãn. Mô phỏng tách index 11293 và 11417 còn 11.424 mẫu. Chưa tạo dữ liệu đã xử lý. Giữ nguyên dữ liệu gốc, Validation và Test. Các phương pháp PEFT dùng chung Train đã xử lý với phân bố tự nhiên, không lấy mẫu tăng hoặc giảm theo lớp.
- Với prompt ô 67 và tokenizer hiện tại, chuỗi huấn luyện dài nhất là 246 token trên Train ban đầu. Chọn `max_length = 256` và đệm động (Dynamic Padding) theo lô, dự phòng 192 nếu thực nghiệm cho thấy thiếu bộ nhớ. Nếu cần cắt, chỉ rút ngắn phản hồi, bảo toàn nhãn và token kết thúc. Dự kiến dùng Completion-only Loss. Chưa xác minh cấu hình tối ưu về VRAM, thời gian hay chất lượng.

### Chín biểu đồ đã lưu

- [01_sentiment_distribution.png](figures/01_sentiment_distribution.png) — Phân bố cảm xúc trên Train.
- [02_train_validation_distribution.png](figures/02_train_validation_distribution.png) — So sánh Train và Validation.
- [03_text_length_histogram.png](figures/03_text_length_histogram.png) — Phân bố độ dài văn bản.
- [04_text_length_boxplot.png](figures/04_text_length_boxplot.png) — Biểu đồ hộp độ dài.
- [05_token_length_distribution.png](figures/05_token_length_distribution.png) — Phân bố token phản hồi.
- [06_token_length_coverage.png](figures/06_token_length_coverage.png) — Độ bao phủ token phản hồi.
- [07_sequence_length_comparison.png](figures/07_sequence_length_comparison.png) — So sánh ba dạng chuỗi.
- [08_max_length_analysis.png](figures/08_max_length_analysis.png) — Độ bao phủ và đệm cố định.
- [10_near_duplicate_similarity.png](figures/10_near_duplicate_similarity.png) — Số cặp gần trùng theo ngưỡng Cosine.


Hình 09 không được tạo vì số khóa giao nhau giữa các tập đều bằng 0 trước và sau chuẩn hóa. Các bảng ở mục 2.5 trình bày đầy đủ kết quả này.

## Chuẩn bị UIT-VSFC và tokenizer

**Nguồn học thuật.** Nguyen và cộng sự giới thiệu bộ dữ liệu UIT-VSFC trong bài báo công bố tại KSE 2018 [1].

[1] K. V. Nguyen, V. D. Nguyen, P. X. V. Nguyen, T. T. H. Truong, and N. L.-T. Nguyen, “UIT-VSFC: Vietnamese Students' Feedback Corpus for Sentiment Analysis,” in *2018 10th International Conference on Knowledge and Systems Engineering (KSE)*, IEEE, 2018, pp. 19–24, doi: [10.1109/KSE.2018.8573337](https://doi.org/10.1109/KSE.2018.8573337). [IEEE Xplore](https://ieeexplore.ieee.org/document/8573337).

**Nguồn tải dữ liệu.** Nghiên cứu sử dụng [kho dữ liệu UIT-VSFC trên Hugging Face](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback), nhánh `refs/convert/parquet` tại revision `2d76906157232f87e9883fa37ebfc91ffdee1f83`. Mỗi tập có một tệp `data/raw/uit_vsfc/default/<tập>/0000.parquet`, với tên tập là `train`, `validation` hoặc `test`.

Bộ tách token `Qwen2Tokenizer` thuộc [Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct), revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`. Ô 46 đọc ba tệp JSON trong `.cache/huggingface/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/<revision>/`. Không cần trọng số mô hình.

**Nếu đã có dữ liệu và tokenizer, bỏ qua đoạn chuẩn bị sau.** Chỉ dùng khi dựng môi trường mới có mạng. Chạy bằng Python trong `.venv` từ thư mục gốc. Mỗi cờ mặc định tắt. Chỉ bật phần còn thiếu. Nếu thư mục đích đã có dữ liệu chưa đủ hoặc sai mã băm, kiểm tra bản tải riêng trước khi thay thế.

```python
from pathlib import Path
from huggingface_hub import snapshot_download

download_data = False
download_tokenizer = False
root = Path.cwd()
if not (root / "notebooks/01_uit_vsfc_analysis.ipynb").is_file():
    raise RuntimeError("Hãy mở thư mục gốc dự án.")
if download_data:
    destination = root / "data/raw/uit_vsfc"
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(destination)
    snapshot_download(
        repo_id="uitnlp/vietnamese_students_feedback", repo_type="dataset",
        revision="2d76906157232f87e9883fa37ebfc91ffdee1f83",
        allow_patterns=["default/*/0000.parquet"], local_dir=destination,
    )
if download_tokenizer:
    snapshot_download(
        repo_id="Qwen/Qwen2.5-3B-Instruct",
        revision="aa8e72537993ba99e69dfaafa59ed015b17504d1",
        allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json"],
        cache_dir=root / ".cache/huggingface/hub",
    )
```

## Xem kết quả và chạy từng phần

Có thể đọc trực tiếp đầu ra đã lưu mà không chạy lại. Để kiểm tra trên máy khác, mở thư mục gốc trong VS Code, chọn kernel Python của `.venv` và kiểm tra `sys.executable`, `Path.cwd()`. Trong PowerShell có thể đặt `$env:HF_HUB_OFFLINE = "1"` và `$env:HF_DATASETS_OFFLINE = "1"` trước khi khởi động Jupyter để kiểm tra ngoại tuyến.

1. **Notebook 00.** Các ô 1, 3, 5 kiểm tra môi trường và GPU. Ô 14 kiểm tra bitsandbytes, ô 16 thử NF4 trên ma trận giả lập với seed 42. Tránh các ô cài đặt và ô 22 ghi đè `requirements.txt`. Nhãn minh họa ở ô 20–21 khác quy ước UIT-VSFC. Notebook này còn đường dẫn cố định của máy ban đầu.
2. **Notebook 01.** Đếm ô từ 1, kể cả Markdown. Chạy ô 2–3 để thiết lập thư viện và đường dẫn. Kernel có thể bắt đầu tại thư mục gốc hoặc `notebooks/`. Cần có `requirements.txt`, Notebook 01 và thư mục `data/raw/`. Ô 4 xác minh SHA-256, ô 5 đọc Parquet cục bộ.
3. **Chất lượng và độ dài.** Sau ô 2–5, chạy các ô mã 6–42 theo thứ tự vật lý. Ô 40 định nghĩa hàm IQR, ô 41 gọi hàm, ô 42 tính giao và hợp theo index.
4. **Tokenizer và chuỗi.** Sau ô 2–3, chạy các ô mã 45–89 theo thứ tự. Nếu chỉ phân tích chuỗi hoàn chỉnh, chạy ô 45–46 trước ô 65–89. Ô 65 dùng lại tokenizer cục bộ ở ô 46.
5. **Giao nhau và mâu thuẫn.** Sau ô 2–3, mục 2.5 sử dụng ba Parquet và tám hình 01–08. Mục 2.6 chỉ cần Train và hàm ở ô 95. Khi chạy riêng mục 2.6, thực thi ô 2–3, 95 rồi các ô mã 111–124. Mục 2.7 tổng kết kết quả và quyết định.

Các ô vẽ giữ tệp PNG đã có. Ô 105 kiểm tra cả nội dung nhị phân của hình 10, có thể phát hiện khác biệt do môi trường kết xuất. Khi kiểm tra tái lập, dùng bản làm việc riêng và đối chiếu với chín hình gốc.

### Kiểm tra tuần tự đã thực hiện ngày 17/12/2026

Dùng bản sao riêng có Notebook 01, requirements.txt, ba Parquet và ba JSON đúng đường dẫn revision ở trên. Tạo thư mục figures trống và liên kết thư mục .venv của bản sao tới .venv gốc bằng junction trên Windows. Chạy từ gốc bản sao với Python 3.12.10.

Trong tiến trình kiểm tra, đặt `HF_HUB_OFFLINE`, `HF_DATASETS_OFFLINE`, `TRANSFORMERS_OFFLINE` và `HF_DATASETS_DISABLE_PROGRESS_BARS` bằng `1`. Dùng thư mục tạm riêng cho IPYTHONDIR, MPLCONFIGDIR, HF_HOME và HF_DATASETS_CACHE. Đặt `MPLBACKEND=module://matplotlib_inline.backend_inline`. Xóa đầu ra và số lần thực thi trên bản sao. Dùng jupyter_client 8.10.0 khởi động ipykernel 7.4.0 mới trên 127.0.0.1 có khóa xác thực, gọi `execute_interactive` theo thứ tự từng ô mã và đóng kernel sau khi thu đầu ra.

Số liệu khớp với mốc `9dbec50f`. Hình 01–04 và 10 trùng từng byte. Hình 05–08 thể hiện cùng dữ liệu nhưng khác kích thước và pixel. Các PNG gốc được giữ nguyên. Chưa kiểm tra trên máy khác hay Linux.

**Công việc tiếp theo.** Tiền xử lý chính thức, thực nghiệm PEFT, đo tài nguyên và demo Gradio chưa triển khai.
