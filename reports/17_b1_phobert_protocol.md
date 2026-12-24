# Giao thức thực nghiệm B1: Fine-tune toàn phần PhoBERT-base trên UIT-VSFC

**Phiên bản `b1_v1` · Bước 17 · Đã phê duyệt ngày 24/12/2026 (sẵn sàng triển khai Pha B)**

Tài liệu này khóa thiết kế cho đối chứng encoder fine-tune toàn phần **B1 (`vinai/phobert-base`)** trên UIT-VSFC nhằm trả lời trực tiếp câu hỏi trọng tâm khi bảo vệ đồ án: *“Mô hình 3B + QLoRA (E1) có vượt trội hơn một encoder tiếng Việt được fine-tune toàn phần như PhoBERT hay không, và với chi phí tài nguyên–thời gian như thế nào?”*

**Các lựa chọn đã phê duyệt:** tách từ `underthesea` (dự phòng `pyvi` theo quy trình `--dry-run` an toàn), `batch_size = 16`, chạy kiểm thử bằng `unittest` trong `.venv` hiện có, lưu snapshot mô hình tại `.cache/huggingface/hub`, và giữ trọn 6 điều chỉnh bắt buộc dưới đây.

---

## 1. Dữ liệu, tính toàn vẹn và vai trò từng tập

Đối chiếu thực tế cấu trúc đĩa tại ngày lập giao thức (`git HEAD` = `13549f2d`, nhánh `master` sạch):

| Tập | Nguồn đọc thực tế | Số mẫu | Phân bố lớp (`0 / 1 / 2`) | Vai trò trong B1 |
| --- | --- | ---: | --- | --- |
| **Train** | `data/processed/uit_vsfc/v1/text/train.parquet` (cột `sentence_model`, `sentiment`) | 11.424 | `5.324 / 458 / 5.642` | Huấn luyện 3 seed; đã tách 2 mẫu mâu thuẫn (`11293`, `11417`) giống hệt E1. |
| **Validation** | `data/processed/uit_vsfc/v1/text/validation.parquet` (cột `sentence_model`, `sentiment`) | 1.583 | `705 / 73 / 805` | Đánh giá cuối mỗi epoch, chọn epoch tốt nhất cho từng seed và báo cáo trung bình ± độ lệch chuẩn (3 seed). |
| **Test** | `data/raw/uit_vsfc/default/test/0000.parquet` (SHA-256 `74a223204066690a2d6b6c3dac85178e8acc43b0a7f2b11e25e52d5837911e78`) | 3.166 | `1.409 / 167 / 1.590` | Đánh giá **duy nhất một lần** sau khi khóa checkpoint trên Validation; áp dụng đúng `normalize_for_model` tại thời điểm chạy Test. |

**Lưu ý đối chiếu tệp thực tế:** Thư mục `data/processed/uit_vsfc/v1/` theo thiết kế Notebook 02 chỉ lưu 7 tệp cho Train và Validation (không có `text/test.parquet` nhằm bảo toàn tập Test). Do đó B1 đọc Train/Validation từ `v1/text/` sau khi xác minh đủ `checksums.sha256` (`dataset_fingerprint = dcb0ab218b0778dd2f5e6f80329ebd74f384da0c1711e42f799f861d3c34ac25`), còn Test đọc trực tiếp từ `data/raw/uit_vsfc/default/test/0000.parquet` (chỉ đọc, không sửa `data/raw/`) và áp dụng đúng hàm `normalize_for_model` giống hệt [scripts/evaluate_uit_vsfc_test.py](../scripts/evaluate_uit_vsfc_test.py).

- **Đầu vào & đích:** `sentence` sau `normalize_for_model` (NFC, bỏ khoảng trắng hai đầu, thu gọn khoảng trắng ngang, giữ xuống dòng nội bộ) → nhãn `sentiment` theo đúng thứ tự khóa `0 = Tiêu cực`, `1 = Trung tính`, `2 = Tích cực`. Không sử dụng cột `topic`.
- **Không rò rỉ dữ liệu:** Tuyệt đối không dùng Test để chọn mô hình, siêu tham số, phương án tách từ, `max_length` hay epoch. Không ghi đè bất kỳ tệp nào trong `data/raw/` hoặc `data/processed/uit_vsfc/v1/`.

---

## 2. Khảo sát tách từ tiếng Việt và đề xuất chờ duyệt

### Hiện trạng môi trường đã kiểm tra thực tế

- Trình thông dịch: `.venv` (Python `3.12.10`, `transformers==5.27.1`, `sentencepiece==0.2.3`, `torch==2.10.0+cu128`).
- Hệ thống hiện **chưa có Java (`java` không tồn tại trong `PATH`)** và `.venv` **chưa cài** `py_vncorenlp`, `vncorenlp`, `underthesea`, `pyvi` hay `pytest`.
- Trên 11.424 câu Train `v1`, có `0` câu chứa ký tự xuống dòng và `1` câu chứa ký tự gạch dưới `_` (cần lưu ý vì bộ tách từ của PhoBERT nối âm tiết bằng `_`).

### So sánh các phương án

| Phương án | Yêu cầu cài đặt bổ sung | Ưu điểm | Nhược điểm & rủi ro |
| --- | --- | --- | --- |
| **A. `py_vncorenlp` / VnCoreNLP (RDRSegmenter gốc)** | Cần cài **Java (JDK/JRE)** trên Windows + gói `py_vncorenlp` + tải bộ JAR/model VnCoreNLP (~50–100 MB) | Khớp 100% quy trình tiền huấn luyện gốc của `vinai/phobert-base` (Nguyen & Nguyen, 2020), chất lượng tách từ chuẩn học thuật cao nhất. | Hiện máy **không có Java**; cấu hình `JAVA_HOME`/`pyjnius` trên Windows dễ lỗi và khó tái lập khi chuyển máy. |
| **B. `underthesea` (`word_tokenize(..., format="text")`)** | Cài `underthesea` (thuần Python, không cần Java) | Không cần Java; nối âm tiết đúng định dạng `từ_ghép` của PhoBERT; phổ biến trong NLP tiếng Việt. | Khác bộ tách từ gốc VnCoreNLP; trên Python `3.12` + `numpy==2.5.5` cần kiểm tra tương thích wheel (`python-crfsuite`, phụ thuộc kèm theo) và `pip check`. |
| **C. `pyvi` (`ViTokenizer.tokenize`)** | Cài `pyvi` (thuần Python, phụ thuộc tối giản) | Không cần Java; chỉ dùng `scikit-learn`/`sklearn-crfsuite` rất nhẹ, rủi ro xung đột `requirements.txt` thấp nhất; xuất đúng định dạng `_` của PhoBERT; chạy rất nhanh (< 2 giây cho 11.424 câu). | Độ chính xác tách từ kém VnCoreNLP nhẹ trên văn bản dài/phức tạp (ảnh hưởng nhỏ hơn trên UIT-VSFC do câu ngắn, trung vị 11 âm tiết). |
| **D. Không tách từ (đưa thẳng âm tiết vào PhoBERT)** | Không cài thêm gì | Không rủi ro thư viện, tái lập tức thì. | **Không đúng khuyến nghị chính thức của PhoBERT** (từ vựng BPE 64k được học trên từ đã tách ghép `_`), có nguy cơ làm suy giảm điểm PhoBERT và giảm tính thuyết phục của đối chứng khi phản biện. |
| **Dự phòng (B1-fallback): `xlm-roberta-base`** | **Không cần cài thêm gói nào** (`sentencepiece==0.2.3` đã có trong `.venv`) | Không cần tách từ tiếng Việt; `max_length` hỗ trợ đến 512; tái lập sạch 100% trên `.venv` hiện có; điểm trên tiếng Việt rất mạnh. | Là encoder đa ngôn ngữ (~278M tham số, bảng embedding 250k từ vựng) thay vì encoder đơn ngữ tiếng Việt ~135M như PhoBERT; chỉ dùng như **baseline thay thế** nếu không cài được bộ tách từ cho PhoBERT. |

### Phương án đã phê duyệt và quy trình cài đặt an toàn

1. **Quy trình cài bộ tách từ an toàn (bắt buộc):**
   - Trước khi cài, chạy `.\.venv\Scripts\python.exe -m pip install --dry-run underthesea` và đối chiếu toàn bộ danh sách thay đổi với **118 gói hiện có** trong [requirements.txt](../requirements.txt).
   - Nếu **bất kỳ gói nào trong 118 gói hiện có bị thay đổi phiên bản** (nâng cấp, hạ cấp hoặc gỡ bỏ), **dừng cài `underthesea`** và kiểm tra dự phòng `pyvi` theo cùng quy trình `--dry-run`. Nếu cả hai đều làm thay đổi bất kỳ gói nào trong 118 gói gốc thì **dừng và báo cáo**.
   - Sau khi cài thành công gói không làm đổi 118 gói gốc: chạy `pip check` xác minh 0 xung đột, ghi phiên bản chính xác của các gói mới cài vào tệp riêng **`requirements-b1.txt`**; **tuyệt đối không sửa `requirements.txt`**.
   - Dùng **cùng một bộ tách từ và đúng một phiên bản** cho cả Train, Validation và Test.
2. **Kiểm tra tương thích `vinai/phobert-base` với `transformers==5.27.1`:**
   - Khi tải `vinai/phobert-base` vào `.cache/huggingface/hub`, ghi khóa rõ **commit `revision`** cụ thể.
   - Nếu tokenizer không nạp được hoặc phát sinh cảnh báo bất thường với `transformers 5.27.1`, **dừng và báo ngay**, không nâng/hạ cấp thư viện.
3. **Trình chạy kiểm thử:** giữ `unittest` sẵn có trong `.venv`, không cài `pytest`.

---

## 3. Phân tích độ dài và chọn `max_length`

### Dữ liệu đã đo thực tế trên Train `v1` (11.424 mẫu, không chạm Validation/Test)

Vì Pha A **không tải trọng số hay tokenizer**, chưa có số đo subword BPE trực tiếp của PhoBERT. Dưới đây là số đo đã xác minh trực tiếp từ `data/processed/uit_vsfc/v1/text/train.parquet` (cột `sentence_model`):

| Đại lượng trên Train `v1` (N = 11.424) | Nhỏ nhất | Trung vị (P50) | Trung bình | P95 | P99 | P99,5 | Lớn nhất | Mẫu > 128 | Mẫu > 192 | Mẫu > 256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Số đơn vị tách theo khoảng trắng | 2 | 11 | 14,3069 | 33 | 52 | 61,89 | 159 | 1 | 0 | 0 |
| Số ký tự | 4 | 47 | 59,0761 | 141 | 219 | — | 660 | — | — | — |

*(Tham chiếu thêm từ EDA bước 10.4.5 trên cùng tập phản hồi: bộ tách Qwen2.5 cho lớn nhất 176 token, 0 mẫu vượt 192 và 0 mẫu vượt 256.)*

### Quyết định độ dài khóa trước & cổng xác minh đầu Pha B

- **Chọn `max_length = 256`** cho `vinai/phobert-base` (đây là giới hạn vị trí tối đa của PhoBERT với `max_position_embeddings = 258`, hiệu dụng 256 token gồm `<s>` và `</s>`). Dùng **đệm động theo lô (Dynamic Padding)** đến chiều rộng lớn nhất trong batch, không vượt 256; bật `truncation=True` ở trần 256 để bảo đảm an toàn cấu trúc vị trí.
- **Cổng đo bắt buộc ngay đầu Pha B (sau khi cài bộ tách từ và tải tokenizer PhoBERT):**
  1. Đo phân bố số subword token thực tế của `vinai/phobert-base` trên **riêng Train `v1` (11.424 mẫu)** sau tách từ (min, P50, mean, P95, P99, P99,5, max và độ bao phủ tại 64/128/192/256).
  2. Đo **tỷ lệ token `<unk>`** trên toàn bộ Train sau tách từ và trình bày **5 ví dụ trước/sau tách từ** (lấy cố định từ Train bằng seed 42).
  3. Ghi nhận chính xác số mẫu và tỷ lệ bị cắt (`length > 256`) trên **Train** và **Validation**. **Điều kiện tiếp tục tự động:** chỉ chạy tiếp smoke-test GPU khi số mẫu bị cắt ở cả Train và Validation đều bằng `0` hoặc `≤ 0,1%`; ngược lại **dừng lại hỏi người dùng**.
  4. Không đo hay dùng độ dài Test để điều chỉnh `max_length`; trên Test chỉ ghi nhận số mẫu bị cắt (nếu có) như thống kê báo cáo ở lần đánh giá cuối.

---

## 4. Siêu tham số khóa trước (cấu hình chuẩn, không dò tham số)

Đây là **cấu hình fine-tune chuẩn cho RoBERTa/PhoBERT**, khóa cố định trước khi huấn luyện và **không thực hiện hyperparameter tuning** (grid/random search) trên Validation:

| Thành phần | Giá trị khóa trước | Ghi chú |
| --- | --- | --- |
| Kiến trúc | `AutoModelForSequenceClassification` (`vinai/phobert-base`, `num_labels=3`) | Fine-tune **toàn phần 100% tham số** (~135M tham số, gồm encoder 12 lớp + classification head 3 lớp). |
| Bộ tối ưu | `AdamW`, `lr = 2e-5`, `weight_decay = 0,01`, `betas = (0,9, 0,999)`, `eps = 1e-8` | Loại `bias` và `LayerNorm.weight` khỏi weight decay (quy ước chuẩn Transformers). |
| Lịch học | Warmup tuyến tính **6%** (`ceil(total_steps × 0,06)`), sau đó **linear decay** về `0,0` | Bước scheduler sau mỗi lần cập nhật optimizer thành công. |
| Gradient clipping | `max_grad_norm = 1,0` | Kiểm tra NaN/Inf trước khi cập nhật; dừng nếu gặp giá trị không hữu hạn. |
| Cỡ lô huấn luyện | **Mặc định khóa `batch_size = 16`** (`grad_accum = 1`, lô hiệu dụng 16) | `11.424 / 16 = 714` bước/epoch (chia hết), 5 epoch = `3.570` bước, warmup = `215` bước; đồng bộ lô hiệu dụng 16 với E1. *(Có thể chọn `batch_size = 32` — 357 bước/epoch, 1.785 tổng bước, warmup 108 — nếu bạn muốn chốt 32 ngay trước khi khóa cấu hình; không đổi giữa các seed.)* |
| Số epoch tối đa | **5 epoch** (tắt early stopping; chạy đủ 5 epoch) | Đánh giá Validation cuối mỗi epoch (`1..5`), lưu checkpoint tốt nhất theo quy tắc bên dưới. |
| Độ chính xác tính toán | `BF16` autocast trên RTX 4050 (không cần GradScaler, giữ trọng số master FP32) | Nhất quán với khả năng phần cứng đã kiểm chứng của RTX 4050. |
| Mất cân bằng lớp | **Không class weight, không oversampling/undersampling** | Giữ phân bố tự nhiên giống hệt E1 để so sánh công bằng phương pháp thích nghi. |
| Hàm mất mát | `CrossEntropyLoss` tiêu chuẩn trên 3 lớp (`0, 1, 2`) | Tính Validation loss trung bình chính xác theo tổng số mẫu Validation (`1.583`). |
| Tiêu chí chọn epoch tốt nhất | Thứ tự chưa làm tròn: **(1) Validation Macro-F1 cao nhất → (2) F1 Trung tính cao nhất → (3) Validation loss thấp nhất → (4) Epoch sớm nhất** | Áp dụng độc lập cho từng seed; lưu đầy đủ bảng 5 epoch vào báo cáo. |

---

## 5. Chính sách đa seed và khả năng tái lập

- Do chi phí huấn luyện encoder 135M trên RTX 4050 thấp hơn rất nhiều so với Qwen2.5-3B QLoRA, B1 chạy **3 seed cố định: `42`, `43`, `44`** (đặt đồng thời `seed` và `data_seed` bằng giá trị từng seed, `PYTHONHASHSEED` đặt trước khi khởi động tiến trình, hoán vị Train bằng bộ sinh độc lập `make_generator`, `num_workers = 0`, `drop_last = False`).
- Trên **Validation (`N = 1.583`)**: báo cáo đầy đủ kết quả từng seed (`42`, `43`, `44`) và **trung bình ± độ lệch chuẩn mẫu (`ddof = 1`)** cho Macro-F1, Accuracy, Weighted-F1 và F1 từng lớp (nhất là Trung tính).
- **Đánh giá Test khóa trước (sau khi cả 3 seed đã khóa checkpoint tốt nhất trên Validation):**
  - Đánh giá Test **đúng MỘT lần cho mỗi checkpoint** trong 3 seed (`42`, `43`, `44`).
  - **Seed `42`** là **kết quả chính** dùng cho so sánh ghép cặp với E1 QLoRA và Base Zero-shot (trùng seed gốc của E0 và E1).
  - Trung bình ± độ lệch chuẩn Test của 3 seed (`42`, `43`, `44`) chỉ là **thông tin bổ sung về độ ổn định**, tuyệt đối **không dùng để chọn mô hình, seed hay siêu tham số**.
- **Lưu trữ checkpoint (mỗi seed chỉ giữ bản tốt nhất):** lưu duy nhất checkpoint tốt nhất (`safetensors` + `config.json` + `tokenizer` metadata + `checksums.sha256`) tại `models/b1_uit_vsfc_phobert_base/seed_<s>/best/` (thư mục `/models/` nằm trong `.gitignore`); **xóa bỏ mọi checkpoint trung gian** của các epoch không được chọn.

---

## 6. Giao thức đánh giá Test một lần duy nhất & so sánh ghép cặp

- **Chỉ đánh giá Test đúng MỘT lần cho mỗi checkpoint** sau khi cả 3 seed (`42`, `43`, `44`) đã hoàn tất huấn luyện và khóa checkpoint tốt nhất trên Validation. **Seed 42** là mốc chính cho so sánh ghép cặp; trung bình ± độ lệch chuẩn Test 3 seed là số liệu bổ sung về độ biến thiên, không dùng để lựa chọn.
- Suy luận trên 3.166 mẫu Test (`eval()`, `torch.inference_mode()`, `batch_size = 32` đệm động theo lô, thứ tự `original_index` tăng dần `0..3165`), dự đoán `y_pred = argmax(logits, dim=-1)` trong `{0, 1, 2}` (luôn hợp lệ, `invalid_count = 0`).
- Tính toàn bộ chỉ số bằng chính hàm **`evaluate_ids`** trong [src/evaluation/classification.py](../src/evaluation/classification.py) để đảm bảo thống nhất 100% công thức với E0 và E1 (Macro-F1, Accuracy, Weighted-F1, P/R/F1 từng lớp, ma trận nhầm lẫn 3 × 4).
- **So sánh ghép cặp trên Test (`N = 3.166`)** bằng chính hàm **`paired_comparison`** trong [scripts/analyze_e1_results.py](../scripts/analyze_e1_results.py) (10.000 lần paired bootstrap `PCG64` seed `42`, CI percentile 95% nội suy tuyến tính, và kiểm định **McNemar chính xác hai phía**):
  1. **So sánh chính:** `E1 QLoRA (Best Adapter)` trừ `B1 PhoBERT (seed 42)` — đối chiếu với `results/final_test_uit_vsfc/official_test/e1_qlora_best/predictions.jsonl` đã khóa.
  2. **So sánh bổ sung:** `B1 PhoBERT (seed 42)` trừ `Base Zero-shot` — đối chiếu với `results/final_test_uit_vsfc/official_test/base_zero_shot/predictions.jsonl`.
- **Nguyên tắc diễn giải trung thực:** Không giả định trước E1 thắng B1. Nếu B1 PhoBERT ngang bằng hoặc vượt E1 về Macro-F1, báo cáo kết quả nguyên trạng và phân tích rõ sự đánh đổi đa chiều (kích thước 135M vs 3,10B; chi phí huấn luyện/suy luận; yêu cầu tách từ đặc thù tiếng Việt; năng lực đa tác vụ/sinh ngôn ngữ của LLM vs chuyên biệt phân loại của encoder).

---

## 7. Đo lường chi phí và định dạng tài nguyên

Tái sử dụng trực tiếp [src/utils/resources.py](../src/utils/resources.py) (`measure_phase`, `count_parameters`, `throughput`, `size_bytes`) và ghi vào `resources.json` cùng chuẩn E0/E1:

- **Tham số:** `total_parameters`, `trainable_parameters`, `frozen_parameters`, `trainable_percent` (100% đối với fine-tune toàn phần).
- **Thời gian (đồng hồ đơn điệu + `torch.cuda.synchronize()` hai đầu pha GPU):** tách riêng thời gian nạp mô hình, tách từ/tiền xử lý, tạo DataLoader, huấn luyện thuần từng epoch & tổng 5 epoch, đánh giá Validation, lưu checkpoint và suy luận Test.
- **Bộ nhớ:** RAM khả dụng, RSS tiến trình đầu/cuối pha, `torch_peak_allocated_bytes`, `torch_peak_reserved_bytes`, NVML memory & nhiệt độ GPU tối đa.
- **Hiệu năng & lưu trữ:** thông lượng huấn luyện và suy luận (`samples_per_second`, `non_padding_tokens_per_second`), dung lượng thư mục checkpoint tốt nhất (byte & MiB, so trực tiếp với ~57 MiB adapter QLoRA của E1).

---

## 8. Cấu trúc lưu trữ, tái sử dụng hạ tầng và điểm cần mở rộng ở Pha B

| Đường dẫn dự kiến (Pha B) | Chức năng |
| --- | --- |
| `configs/experiments/b1_uit_vsfc_phobert_base.json` | Cấu hình khóa của B1 (gồm phương án tách từ, revision mô hình sau khi tải, siêu tham số, 3 seed, `research_hash` riêng). |
| `src/b1_config.py` | Schema Pydantic strict riêng cho B1 (không đụng `src/e0_config.py`, `src/e1_config.py` để bảo toàn 100% hash E0/E1). |
| `scripts/train_uit_vsfc_phobert.py` | Script hỗ trợ `--dry-run` (CPU), `--smoke-test` (20 bước GPU), `--train` (3 seed) và `--eval-test` (1 lần duy nhất seed 42). |
| `tests/test_b1_phobert.py` | Kiểm thử đơn vị CPU trên dữ liệu giả lập nhỏ (config, tách từ, collator, 1 bước cập nhật, chọn epoch, chống rò rỉ Test). |
| `results/b1_uit_vsfc_phobert_base/<run_id>/` | Lưu `config.json`, `metadata.json`, `metrics.json`, `resources.json`, `predictions.jsonl`, `confusion_matrix.csv`, `class_metrics.csv` (Git bỏ qua). |
| `logs/b1_uit_vsfc_phobert_base/<run_id>/events.jsonl` | Nhật ký sự kiện từng bước/epoch (Git bỏ qua). |
| `reports/17_b1_phobert_results.md`, `figures/32_*.png`, `figures/33_*.png` | Báo cáo tổng hợp Validation (3 seed), Test (Base Zero-shot vs B1 PhoBERT vs E1 QLoRA), bảng chi phí và biểu đồ 300 DPI. |

**Điểm kỹ thuật cần lưu ý trong mã dùng chung:**
1. Hàm `start_run` trong [src/utils/experiment.py](../src/utils/experiment.py) hiện chỉ chấp nhận `group` trong `("smoke", "E0", "E1", "E2", "E3", "E4")`. Khi vào Pha B, cần mở rộng thêm `"B1"` vào danh sách hợp lệ (bảo toàn tương thích ngược với 299 ca kiểm thử cũ).
2. Vị trí lưu snapshot mô hình tải mới: dự án hiện lưu snapshot Hugging Face trong `.cache/huggingface/hub/` (hoặc có thể lưu trong `.cache/models/` như đề cập ở Pha B bước 2 — cả hai đều nằm dưới `.cache/` đã được [.gitignore](../.gitignore) bỏ qua).

---

## 9. Giới hạn thiết kế cần nêu rõ trong báo cáo

- **Khác biệt số epoch theo cấu hình chuẩn riêng:** B1 dùng **5 epoch** (cấu hình fine-tune chuẩn cho encoder PhoBERT/RoBERTa), trong khi E1 QLoRA dùng **3 epoch** (cấu hình tinh chỉnh chuẩn cho SLM 3B). Mỗi phương pháp được chạy theo cấu hình chuẩn riêng đã khóa trước, không dò tham số.
- **Khác biệt số seed:** B1 chạy **3 seed (`42, 43, 44`)** do chi phí GPU thấp, trong khi E1 QLoRA chỉ có **1 seed (`42`)** do mỗi lần huấn luyện mất ~2 giờ 46 phút trên RTX 4050 6 GiB. Vì vậy mọi so sánh ghép cặp trực tiếp trên Test được neo chặt tại **seed `42`** của cả hai phương pháp.
- **Khác biệt kiến trúc & đầu vào:** B1 là encoder phân loại chuyên biệt (~135M tham số) cần bước tách từ tiếng Việt trước khi mã hóa, còn E1 là mô hình ngôn ngữ sinh 3,10B tham số NF4 không cần tách từ tiếng Việt và nhận đầu vào dạng hội thoại Zero-shot.

## 10. Trạng thái phê duyệt (ngày 24/12/2026)

1. **Tách từ & mô hình:** Đã duyệt `vinai/phobert-base` + cài an toàn `underthesea` (dự phòng `pyvi` qua `--dry-run`, ghi `requirements-b1.txt`, giữ nguyên `requirements.txt`).
2. **Cỡ lô huấn luyện:** Đã khóa `batch_size = 16` (`714` bước/epoch, 5 epoch = `3.570` bước, warmup 6% = `215` bước).
3. **Trình chạy test:** Đã khóa `unittest` trong `.venv`.
4. **Thư mục cache mô hình:** Đã khóa `.cache/huggingface/hub`.
5. **Checkpoint & Test:** Mỗi seed chỉ giữ `models/b1_uit_vsfc_phobert_base/seed_<s>/best/` (safetensors + SHA-256), xóa bản trung gian; đánh giá Test 1 lần/seed (seed 42 làm mốc chính cho so sánh ghép cặp).
