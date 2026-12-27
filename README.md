# Vietnamese-SLM-PEFT

**Đề tài đồ án môn Học máy**

Tối ưu thích nghi các mô hình ngôn ngữ nhỏ bằng kỹ thuật tinh chỉnh tham số hiệu quả cho xử lý ngôn ngữ tiếng Việt.

**Đã hoàn thành toàn bộ đề tài tới trạng thái nộp cuối hoàn chỉnh: E0, E1 QLoRA Cảm xúc, E2 QLoRA Chủ đề 4 lớp (3 epoch + đánh giá Test 1 lần + Demo 2 Adapter), đối chứng encoder B1 (`vinai/phobert-base` 3 seed), phân tích lỗi (Bước 18), nghiên cứu cắt bỏ cấu hình QLoRA A0–A4 (Bước 19), khảo sát quy mô mô hình Qwen2.5-0.5B/1.5B/3B (Bước 20), dữ liệu tổng hợp `reports/data/` (165 tệp, 478 KiB), báo cáo chuẩn ICTU LaTeX/Word/PDF và Đề cương 14 slide bảo vệ.**

**[Báo cáo cuối (Final Report)](reports/final_report.md)** · **[Báo cáo ICTU (LaTeX)](reports/latex/main.tex)** · **[Đề cương Slide bảo vệ (14 slide)](reports/slides_outline.md)** · [E2 Chủ đề 4 lớp](reports/23_e2_topic_results.md) · [Quy mô 0.5B–3B](reports/20_model_scale_results.md) · [Cắt bỏ QLoRA A0–A4](reports/19_peft_ablation_results.md) · [Phân tích lỗi](reports/18_error_analysis.md) · [Đối chiếu B1 PhoBERT vs E1](reports/17_b1_phobert_results.md) · [Tổng kết E1 QLoRA](reports/15_e1_summary.md) · [Đánh giá Test cuối](reports/16_final_test_evaluation.md) · [Tổng kết E0](reports/14_e0_baseline_summary.md) · [Nhật ký tiến độ](PROGRESS.md)

## Mục lục kết quả và tài liệu báo cáo

| Tài liệu / Sản phẩm | Nội dung chính |
| --- | --- |
| **[reports/final_report.md](reports/final_report.md)** · **[reports/latex/main.tex](reports/latex/main.tex)** | Báo cáo tổng kết học thuật đầy đủ (bản Markdown, Word `submission_report.md` và LaTeX chuẩn ICTU) |
| **[reports/slides_outline.md](reports/slides_outline.md)** | Đề cương 14 slide bảo vệ kèm đường dẫn hình ảnh `figures/`, ghi chú lời nói, slide E2 & Demo 2 Adapter và 6 câu hỏi dự kiến |
| [scripts/verify_report_numbers.py](scripts/verify_report_numbers.py) | Script tự động đối chiếu **116 chỉ số chính** trong 3 báo cáo với [reports/data/](reports/data/) và kiểm tra giới hạn tóm tắt |
| [reports/14_e0_baseline_summary.md](reports/14_e0_baseline_summary.md) | Đối chứng nền E0 Zero-shot và Five-shot trên UIT-VSFC Validation |
| [reports/15_e1_summary.md](reports/15_e1_summary.md) · [16_final_test_evaluation.md](reports/16_final_test_evaluation.md) | Huấn luyện E1 QLoRA Cảm xúc (3B), chọn ứng viên trên Validation và đánh giá Test một lần duy nhất |
| [reports/23_e2_topic_results.md](reports/23_e2_topic_results.md) | Huấn luyện E2 QLoRA Chủ đề 4 lớp (3B, 3 epoch), đánh giá Test một lần và so sánh dung lượng đa tác vụ |
| [reports/17_b1_phobert_results.md](reports/17_b1_phobert_results.md) | Baseline encoder B1 (`vinai/phobert-base`, 3 seed) và so sánh ghép cặp với E1 trên Test |
| [reports/18_error_analysis.md](reports/18_error_analysis.md) | Phân tích lỗi định lượng (theo lớp, cặp lỗi, chủ đề, độ dài) và định tính 46/46 lỗi Trung tính |
| [reports/19_peft_ablation_results.md](reports/19_peft_ablation_results.md) | Nghiên cứu cắt bỏ A0–A3 trên Validation và bằng chứng phần cứng A4 (`SYSMEM_FALLBACK`) |
| [reports/20_model_scale_results.md](reports/20_model_scale_results.md) | Khảo sát quy mô mô hình `Qwen2.5-0.5B / 1.5B / 3B` với cùng kỹ thuật QLoRA |
| [reports/data/manifest.json](reports/data/manifest.json) · [adapter_checksums.json](reports/data/adapter_checksums.json) · [e2_topic_adapter_checksums.json](reports/data/e2_topic_adapter_checksums.json) | Gói dữ liệu tổng hợp nhẹ (`165` tệp, `478 KiB < 5 MB`) có SHA-256 và mã băm đối chiếu 2 gói adapter E1 & E2 |

## Kết quả chính thức trên UIT-VSFC (Validation & Test)

Toàn bộ thực nghiệm dùng chung nền `Qwen/Qwen2.5-3B-Instruct` lượng tử hóa NF4 4-bit (compute BF16), cùng prompt tiếng Việt và cùng bộ giải mã/chấm điểm. **E1 QLoRA** chỉ cập nhật **14.966.784 tham số LoRA FP32 (0,482659% tổng tham số logic 3,10 tỷ)** trên 3 epoch (`2.142` bước, lô hiệu dụng `2 × 8`, `max_length=256`, Completion-only Loss) và được chọn ứng viên tốt nhất (**Epoch 3, step 2142**) trên Validation trước khi đánh giá duy nhất một lần trên tập Test.

### Trên UIT-VSFC Validation (N = 1.583)

| Phương pháp | Macro-F1 | Accuracy | Weighted-F1 | F1 Trung tính | Không hợp lệ | Mẫu/giây khi sinh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [E0 Zero-shot](reports/14_e0_zero_shot_validation.md) | 70,7954% | 82,6279% | 82,4737% | 44,0000% | 0 | 12,8442 |
| [E0 Five-shot](reports/14_e0_few_shot_results.md) | 70,9506% | 83,7650% | 85,8803% | 36,8056% | 0 | 5,7948 |
| **[E1 QLoRA (Best · Epoch 3)](reports/15_e1_qlora_results.md)** | **86,2613%** | **95,2622%** | **95,1457%** | **65,6716%** | **0** | **8,1614** |

- So với **Zero-shot**: E1 tăng **+15,4659 điểm Macro-F1** (CI 95% bootstrap ghép cặp 10.000 lần: `[+12,0926; +18,9660]`; McNemar `p = 6,20e-46`; sửa đúng 216 mẫu, tăng ròng +200 mẫu đúng). Lớp thiểu số **Trung tính** tăng **+21,6716 điểm F1**.
- So với **Five-shot**: E1 tăng **+15,3107 điểm Macro-F1** (CI 95%: `[+11,9972; +18,5666]`; McNemar `p = 1,09e-37`), đồng thời sinh nhanh hơn **+40,8%** và tốn ít VRAM hơn (`2.286 MiB` vs `2.476 MiB` peak reserved).

### Đánh giá cuối cùng trên UIT-VSFC Test (N = 3.166)

| Phương pháp | Macro-F1 | Accuracy | Weighted-F1 | F1 Trung tính | Không hợp lệ | Mẫu/giây khi sinh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Zero-shot (Qwen2.5-3B NF4) | 69,3203% | 81,9015% | 81,7366% | 40,1180% | 0 | 13,5557 |
| [B1 PhoBERT-base (Seed 42 · 135M FT)](reports/17_b1_phobert_results.md) | 84,5317% | 94,3462% | 94,0986% | 61,8056% | 0 | 1.482,59 |
| **[E1 QLoRA (Best Adapter · 0,48% params)](reports/16_final_test_evaluation.md)** | **84,0559%** | **94,1251%** | **93,9193%** | **60,6061%** | **0** | **7,9696** |

- So với **Base Zero-shot** trên 3.166 mẫu Test độc lập (0 mẫu bị cắt, 0 đầu ra không hợp lệ), E1 QLoRA tăng **+14,7355 điểm Macro-F1** (CI 95%: `[+12,1440; +17,3495]`; McNemar `p = 1,56e-79`, tăng ròng +387 mẫu đúng).
- So với đối chứng encoder **B1 PhoBERT-base (seed 42)**, hiệu E1 − B1 là **−0,4758 điểm Macro-F1** (CI 95%: `[−2,3507; +1,3866]`, McNemar `p = 0,51041` — tương đương về thống kê; B1 3 seed trên Test đạt `83,11% ± 1,39%`). B1 nhanh hơn rõ rệt khi huấn luyện (`6,53` vs `165,28` phút) và suy luận, trong khi E1 chỉ lưu **~57,1 MiB adapter** (so với `516,95 MiB` full checkpoint của B1), không cần tách từ tiếng Việt và giữ nguyên năng lực đa tác vụ của SLM.

### Nghiên cứu cắt bỏ QLoRA A0–A4 trên Validation (1 epoch = 714 bước, Phương án ii)

| Biến thể | `r / α` | Target modules | Tham số trainable | Macro-F1 Val | Δ vs E1 Ep1 (CI 95%) | Adapter | Thời gian / VRAM res |
| --- | :---: | --- | ---: | ---: | :---: | ---: | ---: |
| **E1 Epoch 1** / **A0** *(repro)* | 8 / 16 | 7 (Attn + MLP) | 14,97M (0,48%) | **84,3052%** | `0,00` (`ε_repro = 0,00`) | 57,16 MiB | 55,0 phút / 5.176 MiB |
| **A1** *(giảm rank)* | 4 / 8 | 7 (Attn + MLP) | 7,48M (0,24%) | 83,7908% | `−0,51` `[−2,27; +0,99]` | 28,61 MiB | 60,7 phút / 5.206 MiB |
| **A2** *(tăng rank)* | 16 / 32 | 7 (Attn + MLP) | 29,93M (0,96%) | 85,4485% | `+1,14` `[−0,71; +3,02]` | 114,25 MiB | 60,5 phút / 5.598 MiB |
| **A3** *(chỉ Attention)* | 8 / 16 | 4 (`q, k, v, o`) | 3,69M (0,12%) | 83,1239% | `−1,18` `[−3,44; +0,84]` | 14,10 MiB | 47,8 phút / 5.144 MiB |
| **A4** *(BF16 không NF4)* | 8 / 16 | 7 (Attn + MLP) | 14,97M | *(chỉ probe phần cứng)* | **`SYSMEM_FALLBACK`** (`peak_res 6.438 MiB > 6.141 MiB`, `4,42s`/micro-batch) | — | — |

Xem chi tiết tại [reports/19_peft_ablation_results.md](reports/19_peft_ablation_results.md) (không đánh giá Test cho các biến thể ablation; cả A1–A3 đều có CI 95% chứa 0 nên chưa khẳng định cấu hình "tối ưu tuyệt đối" về điểm số, E1 là điểm cân bằng hợp lý trên GPU 6 GiB).

### Khảo sát quy mô mô hình Qwen2.5-0.5B / 1.5B / 3B với cùng QLoRA (Bước 20)

| Quy mô mô hình | Tham số trainable (%) | Val Zero-shot → QLoRA | Test Zero-shot → QLoRA | Δ Test vs ZS (CI 95%) | Adapter | Thời gian 3 ep / Test QLoRA |
| --- | ---: | :---: | :---: | :---: | ---: | ---: |
| **Qwen2.5-0.5B** | 4,40M (0,88%) | 24,84% → **84,35%** | 24,92% → **83,66%** | `+58,73` `[+56,09; +61,25]` | 16,82 MiB | 120,3 phút / 14,94 mẫu/s |
| **Qwen2.5-1.5B** | 9,23M (0,59%) | 61,81% → **86,07%** | 61,51% → **83,52%** | `+22,01` `[+19,29; +24,62]` | 35,27 MiB | 144,6 phút / 11,48 mẫu/s |
| **Qwen2.5-3B** *(E1)* | 14,97M (0,48%) | 70,80% → **86,26%** | 69,32% → **84,06%** | `+14,74` `[+12,14; +17,35]` | 57,16 MiB | 165,3 phút / 7,97 mẫu/s |

Xem chi tiết tại [reports/20_model_scale_results.md](reports/20_model_scale_results.md) và hai hình [37](figures/37_model_scale_macro_f1.png), [38](figures/38_model_scale_cost.png). QLoRA xóa bỏ gần như hoàn toàn khoảng cách quy mô ở chế độ Zero-shot (`24,92% → 69,32%`), đưa cả ba quy mô lên vùng `83,52%–84,06%` Macro-F1 trên Test với `0` đầu ra sai định dạng.

### Thực nghiệm E2: Phân loại Chủ đề 4 lớp trên cùng nền NF4 3B

Chia sẻ chung nền `Qwen2.5-3B-Instruct` NF4 (`aa8e7253`) và siêu tham số QLoRA của E1 (`r=8, α=16`, 7 lớp chiếu, `14.966.784` tham số = `0,4827%`, 3 epoch = `188,63` phút, adapter `57,16 MiB`), E2 giải quyết bài toán phân loại 4 chủ đề (`0 = Giảng viên`, `1 = Chương trình đào tạo`, `2 = Cơ sở vật chất`, `3 = Khác`, `IR = 16,43×`):

| Tập & Phương pháp (Chủ đề 4 lớp) | Macro-F1 | Accuracy | Weighted-F1 | Min-Class F1 | Không hợp lệ | Mẫu/giây |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation · Base Zero-shot Chủ đề (`N = 1.583`) | 64,5224% | 80,4801% | 78,2977% | 42,3174% | 9 | 10,75 |
| **Validation · E2 QLoRA (Best · Epoch 3)** | **80,0839%** | **89,1977%** | **88,9967%** | **56,8306%** | **0** | **6,13** |
| Test · Base Zero-shot Chủ đề (`N = 3.166`) | 64,1995% | 80,0695% | 78,0182% | 42,7046% | 23 | 11,09 |
| **Test · E2 Chủ đề QLoRA (Best)** | **79,8846%** | **89,1977%** | **89,0583%** | **55,8824%** | **0** | **5,73** |

- Trên Test (`N = 3.166`), E2 tăng **`+15,6851` điểm Macro-F1** (CI 95% `[+13,1525; +18,3101]`, cải thiện `376` / suy giảm `87` / ròng `+289`, McNemar `p = 7,39e-44`), nâng mạnh `Chương trình đào tạo` (`+32,46` điểm) và `Cơ sở vật chất` (`93,24%` F1). Tổng dung lượng 2 adapter E1 + E2 chỉ **`114,32 MiB`** trên 1 nền NF4 so với `1.033,90 MiB` của `2 × PhoBERT-base` (`9,04×`). Xem [reports/23_e2_topic_results.md](reports/23_e2_topic_results.md) và [41_e2_topic_metrics_and_cm.png](figures/41_e2_topic_metrics_and_cm.png).

## Khởi chạy ứng dụng Demo 2 Adapter trực quan

Ứng dụng [demo/app.py](demo/app.py) chạy trực tiếp trong `.venv` hiện có bằng `tornado` (không cần cài thêm gói ngoài `requirements.txt`), nạp duy nhất **1 nền `Qwen2.5-3B-Instruct` NF4** cùng lúc **2 adapter** (`default` cho Cảm xúc và `topic` cho Chủ đề, tổng `114,32 MiB`) trên GPU 6 GiB và chuyển nóng bằng `disable_adapter()` / `set_adapter()`:

- **Tab 1 — Phân tích & So sánh đơn ([demo_tab1.png](figures/demo_tab1.png)):** Nạp 9 câu mẫu từ tập Validation ([demo/examples.json](demo/examples.json)), hiển thị đồng thời nhãn thật, dự đoán greedy chính thức, độ tin cậy (`softmax` log-likelihood chuỗi nhãn 3 lớp Cảm xúc & 4 lớp Chủ đề) và độ trễ (`ms`) cho cả Base Zero-shot và E1/E2 QLoRA (ví dụ `#55` sửa đúng đồng thời cả Cảm xúc lẫn Chủ đề).
- **Tab 2 — Phân loại theo lô & Xuất CSV ([demo_tab2.png](figures/demo_tab2.png)):** Xử lý nhiều câu nối tiếp cho cả hai tác vụ, thống kê phân bố song song Cảm xúc & Chủ đề, hiển thị `ms`/câu và xuất CSV UTF-8 BOM.
- **Tab 3 — Kết quả Thực nghiệm & Biểu đồ ([demo_tab3.png](figures/demo_tab3.png)):** Ưu tiên đọc dữ liệu tổng hợp nhẹ từ [reports/data/](reports/data/) (`165` tệp, `478 KiB`, chạy độc lập ngay sau khi clone repo không cần thư mục `results/`), gồm hộp thông tin 2 Adapter, 3 bảng (Validation/Test Cảm xúc và E2 Chủ đề) cùng 5 biểu đồ 300 DPI (`27_`, `31_`, `35_`, `37_`, `41_`).

### Cách chạy demo với 2 adapter (E1 Cảm xúc & E2 Chủ đề)

Vì trọng số adapter (`57,16 MiB`/tác vụ) không lưu trực tiếp trong Git, các gói phân phối kèm bảng mã băm SHA-256 đối chiếu gồm:

- **Adapter E1 Cảm xúc (`e1_qwen3b_qlora_best_adapter.zip`, `52,94 MiB`):** Release [`v1.0`](https://github.com/dtc235200072-ai/Vietnamese-SLM-PEFT/releases/tag/v1.0), SHA-256 `5f838acb8254efa9a3942e3b9801160c93c573349df1ea6996442c3935025273` ([reports/data/adapter_checksums.json](reports/data/adapter_checksums.json)), giải nén vào `adapters/e1_uit_vsfc_qwen3b_qlora_nf4/best_adapter`.
- **Adapter E2 Chủ đề (`e2_qwen3b_topic_best_adapter.zip`):** SHA-256 `dbb868350e9ad66432fee3c7d2dba293ca0d2fc1b288360b173abf632f865a0e` ([reports/data/e2_topic_adapter_checksums.json](reports/data/e2_topic_adapter_checksums.json)), giải nén vào `adapters/e2_uit_vsfc_topic_qwen3b_qlora_nf4/best_adapter`.

Khi triển khai trên máy mới (sau khi đã có nền `Qwen/Qwen2.5-3B-Instruct` revision `aa8e72537993ba99e69dfaafa59ed015b17504d1` trong `.cache/huggingface/hub`):

0. **Tải tệp zip về `dist/e1_qwen3b_qlora_best_adapter.zip`** (hoặc tải bằng trình duyệt rồi đặt vào thư mục `dist/`):

```powershell
New-Item -ItemType Directory -Force -Path .\dist | Out-Null
Invoke-WebRequest -Uri "https://github.com/dtc235200072-ai/Vietnamese-SLM-PEFT/releases/download/v1.0/e1_qwen3b_qlora_best_adapter.zip" -OutFile .\dist\e1_qwen3b_qlora_best_adapter.zip
```

1. **Kiểm tra SHA-256 của tệp zip** so với trường `archive_sha256` trong [reports/data/adapter_checksums.json](reports/data/adapter_checksums.json) (`5f838acb8254efa9a3942e3b9801160c93c573349df1ea6996442c3935025273`):

```powershell
Get-FileHash .\dist\e1_qwen3b_qlora_best_adapter.zip -Algorithm SHA256
```

2. **Giải nén đúng thư mục đích** `adapters/e1_uit_vsfc_qwen3b_qlora_nf4/best_adapter`:

```powershell
Expand-Archive -Path .\dist\e1_qwen3b_qlora_best_adapter.zip -DestinationPath .\adapters\e1_uit_vsfc_qwen3b_qlora_nf4\best_adapter -Force
```

3. **Xác minh SHA-256 từng tệp bên trong adapter** khớp danh sách `files` trong `reports/data/adapter_checksums.json`:

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -c "import hashlib, json; from pathlib import Path; c=json.loads(Path('reports/data/adapter_checksums.json').read_text('utf-8')); d=Path('adapters/e1_uit_vsfc_qwen3b_qlora_nf4/best_adapter'); assert all(hashlib.sha256((d/f['name']).read_bytes()).hexdigest()==f['sha256'] for f in c['files']); print('OK: Adapter SHA-256 khớp 100%!')"
```

4. **Khởi chạy ứng dụng Demo:**

```powershell
# Chạy thực trên GPU (RTX 4050 / GPU hỗ trợ BF16 >= 6 GiB VRAM)
.\.venv\Scripts\python.exe -B -X utf8 demo/app.py --port 7860

# Chạy chế độ kiểm thử giao diện trên CPU (không cần GPU hoặc trọng số; vẫn đọc bảng thực từ reports/data/)
.\.venv\Scripts\python.exe -B -X utf8 demo/app.py --mock --port 7860
```

Sau đó mở trình duyệt tại `http://127.0.0.1:7860`. Để tái tạo gói dữ liệu tổng hợp `reports/data/` từ `results/` cục bộ, chạy `.\.venv\Scripts\python.exe -B -X utf8 scripts/export_summary_data.py`.

## Mục tiêu và phạm vi nghiên cứu

Các hướng nghiên cứu sau E0 còn ở giai đoạn dự kiến.

- So sánh LoRA, QLoRA, DoRA và AdaLoRA trên Qwen2.5-1.5B-Instruct và Qwen2.5-3B-Instruct.
- Nghiên cứu cách phân bổ rank LoRA theo độ quan trọng của từng lớp dựa trên gradient.
- Đánh giá chất lượng theo tác vụ, mức sử dụng VRAM và thời gian huấn luyện.
- Xây dựng ứng dụng minh họa bằng Gradio sau khi có mô hình phù hợp.

| Bộ dữ liệu | Tác vụ | Trạng thái |
| --- | --- | --- |
| UIT-VSFC | Phân loại cảm xúc phản hồi sinh viên | Đã hoàn thành E0 (Zero/Five-shot), E1 QLoRA (3 epoch + đánh giá 3 ứng viên), đánh giá Test cuối (3.166 mẫu) và Demo trực quan |
| ViNLI | Suy luận ngôn ngữ tự nhiên tiếng Việt | Dự kiến |
| VietNews | Tóm tắt văn bản tiếng Việt | Dự kiến |

Với UIT-VSFC, đầu vào là `sentence`, nhãn đích là `sentiment`. Ba lớp gồm `0` tiêu cực, `1` trung tính và `2` tích cực. Macro-F1 là chỉ số chính. Giữ nguyên các tập chính thức, dùng tập validation để lựa chọn cấu hình và dành tập test cho đánh giá cuối cùng.

Đã kiểm định dữ liệu UIT-VSFC v1 trong [Notebook 02](notebooks/02_uit_vsfc_preprocessing.ipynb) và chạy tích hợp trên CPU. Các dự đoán ở giai đoạn 12 đều được mô phỏng để kiểm tra mã đánh giá.

## Cấu trúc dự án

| Đường dẫn | Chức năng |
| --- | --- |
| [notebooks/00_environment_check.ipynb](notebooks/00_environment_check.ipynb) | Kiểm tra môi trường, GPU, NF4 và ví dụ về chỉ số đánh giá |
| [notebooks/01_uit_vsfc_analysis.ipynb](notebooks/01_uit_vsfc_analysis.ipynb) | EDA UIT-VSFC, 137 ô gồm 70 ô mã và 67 ô Markdown |
| [notebooks/02_uit_vsfc_preprocessing.ipynb](notebooks/02_uit_vsfc_preprocessing.ipynb) | Tiền xử lý, mã hóa và kiểm định v1, 86 ô mã và 138 ô Markdown |
| [figures/](figures/) | 11 hình EDA/tiền xử lý, 13 hình E0, 6 hình E1 (`24_`–`29_`) và 2 hình Test cuối (`30_`–`31_`) |
| `data/raw/`, `data/processed/` | Dữ liệu gốc và sản phẩm tiền xử lý v1 cục bộ, được Git bỏ qua |
| [src/](src/), [configs/](configs/) | Module Python dùng chung và cấu hình JSON cho dữ liệu, mô hình, thực nghiệm |
| [scripts/](scripts/) | Kiểm thử kỹ thuật, đánh giá E0 và phân tích kết quả |
| [tests/](tests/) | Kiểm thử đơn vị, hồi quy và tích hợp CPU bằng unittest |
| `models/`, `adapters/` | Trọng số và adapter cục bộ |
| `results/`, `logs/` | Kết quả thô và nhật ký của từng lần chạy, không nằm trong Git |
| [reports/](reports/) | Giao thức, báo cáo kỹ thuật, kết quả nghiên cứu và tổng kết E0 |
| [demo/app.py](demo/app.py) | Ứng dụng Web Demo tiếng Việt so sánh Base Zero-shot và E1 QLoRA theo thời gian thực |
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
- Train gốc có 5.325 mẫu tiêu cực, 458 trung tính và 5.643 tích cực. Lớp lớn nhất gấp 12,32 lần lớp nhỏ nhất. Ngoài Macro-F1, báo cáo E0 trình bày Accuracy, Weighted-F1, Precision, Recall, F1 từng lớp, ma trận nhầm lẫn và tỷ lệ đầu ra không hợp lệ.
- Phân tích độ dài phân biệt ký tự, đơn vị tách theo khoảng trắng và token. Có 627 mẫu vượt cả hai ngưỡng IQR và 760 mẫu vượt ít nhất một ngưỡng. Không loại mẫu chỉ vì vượt IQR hoặc gần trùng.
- Đã tách riêng index 11293 và 11417 của Train do cùng nội dung chuẩn hóa nhưng khác sentiment. Giữ 11.424 mẫu, không sửa nhãn, không lấy mẫu lại. Dữ liệu gốc và cách chia tập chính thức được bảo toàn.
- Với prompt ô 67 và tokenizer hiện tại, chuỗi huấn luyện dài nhất là 246 token trên Train ban đầu. Chọn `max_length = 256` và đệm động (Dynamic Padding) theo lô, dự phòng 192 nếu thực nghiệm cho thấy thiếu bộ nhớ. Nếu cần cắt, chỉ rút ngắn phản hồi, bảo toàn nhãn và token kết thúc. Đã tạo labels cho Completion-only Loss, giám sát tên lớp và EOS Assistant, bỏ qua prompt, xuống dòng sau EOS và PAD. Chưa xác minh cấu hình tối ưu về VRAM, thời gian hay chất lượng.

### Mười một biểu đồ phân tích và tiền xử lý dữ liệu

- [01_sentiment_distribution.png](figures/01_sentiment_distribution.png) — Phân bố cảm xúc trên Train.
- [02_train_validation_distribution.png](figures/02_train_validation_distribution.png) — So sánh Train và Validation.
- [03_text_length_histogram.png](figures/03_text_length_histogram.png) — Phân bố độ dài văn bản.
- [04_text_length_boxplot.png](figures/04_text_length_boxplot.png) — Biểu đồ hộp độ dài.
- [05_token_length_distribution.png](figures/05_token_length_distribution.png) — Phân bố token phản hồi.
- [06_token_length_coverage.png](figures/06_token_length_coverage.png) — Độ bao phủ token phản hồi.
- [07_sequence_length_comparison.png](figures/07_sequence_length_comparison.png) — So sánh ba dạng chuỗi.
- [08_max_length_analysis.png](figures/08_max_length_analysis.png) — Độ bao phủ và đệm cố định.
- [10_near_duplicate_similarity.png](figures/10_near_duplicate_similarity.png) — Số cặp gần trùng theo ngưỡng Cosine.
- [11_padding_strategy_comparison.png](figures/11_padding_strategy_comparison.png) — Tỷ lệ đệm theo cỡ lô và thứ tự mẫu.
- [12_dynamic_padding_efficiency.png](figures/12_dynamic_padding_efficiency.png) — Tỷ lệ sử dụng và mức giảm vị trí so với đệm cố định.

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

## Tái tạo và sử dụng UIT-VSFC v1

[Notebook 02](notebooks/02_uit_vsfc_preprocessing.ipynb) chuẩn hóa văn bản, tách nhóm mâu thuẫn, dựng hội thoại, mã hóa, tạo nhãn và kiểm tra hai Data Collator. Mục 12 xuất dữ liệu. Mục 13–14 ghi kết quả kiểm tra và tổng kết. Notebook này không nạp trọng số hoặc đo Macro-F1 của Qwen.

### Tái tạo ngoại tuyến

1. Dùng bản Git có lịch sử đầy đủ, `.gitignore`, `requirements.txt`, Notebook 01–02 và thư mục `figures/`. Kiểm tra ba Parquet gốc và ba JSON tokenizer tại đúng revision nêu trên. Notebook 02 đọc cấu hình từ Notebook 01. Không cần chạy Notebook 01 trước.
2. Để tái tạo từ đầu, dùng bản làm việc riêng với `figures/` trống và chưa có `data/processed/uit_vsfc/v1/`. Không xóa bản đang dùng. Chọn kernel Python 3.12.10 của `.venv` tại gốc bản làm việc, khởi động kernel mới từ gốc hoặc `notebooks/` rồi chạy tuần tự 86 ô mã của Notebook 02. Các ô đầu bật chế độ ngoại tuyến. Không cần GPU.
3. Mục 11 tạo hình 11–12. Nếu PNG đã tồn tại, notebook yêu cầu nội dung trùng từng byte và dừng khi khác. Mục 12 kiểm tra Git bỏ qua đủ bảy đường dẫn, ghi vào thư mục tạm cùng ổ đĩa và chỉ công bố `v1` sau khi kiểm tra dữ liệu và DataLoader.
4. Nếu đã có `v1`, cùng quy trình sẽ kiểm tra lại và tái sử dụng khi hợp lệ. Commit nền phải nằm trong lịch sử HEAD. Khi gặp sai lệch, giữ nguyên bản hiện có và so với bản tái tạo riêng. Không sửa danh mục để bỏ qua lỗi.

### Cấu trúc cục bộ

Git bỏ qua `data/processed/uit_vsfc/v1/`. Các đường dẫn dưới đây tính từ thư mục đó.

| Đường dẫn | Nội dung |
| --- | --- |
| `text/train.parquet` | 11.424 mẫu Train sạch, giữ văn bản gốc, hai dạng chuẩn hóa, sentiment, topic và original_index |
| `text/validation.parquet` | 1.583 mẫu và nhãn tham chiếu |
| `text/train_conflicts.parquet` | Hai mẫu mâu thuẫn tách riêng, index 11293 và 11417 |
| `qwen2_5_3b_instruct/train.parquet` | ID, mặt nạ, nhãn theo token và thông tin truy vết, chưa đệm |
| `qwen2_5_3b_instruct/validation.parquet` | Prompt suy luận chưa đệm, không có đáp án hay labels |
| `metadata.json` | Nguồn, schema, chính sách xử lý, prompt, revision, thống kê và môi trường xuất |
| `checksums.sha256` | Sáu SHA-256 của năm Parquet và metadata, không tự băm |

Test gồm 3.166 mẫu gốc. Notebook kiểm tra dữ liệu nguồn nhưng chưa xuất Test hay tạo đầu vào suy luận hàng loạt cho tập này. Chỉ áp dụng quy trình cố định cho Test khi đánh giá cuối cùng.

### Kiểm tra và đọc lại

Từ gốc dự án, dùng Python trong `.venv`. Ví dụ kiểm tra đúng sáu tên và mã băm trước khi đọc. Danh mục cần đến từ nguồn tin cậy. So sánh SHA-256 kiểm tra từng byte, còn mục 12 kiểm tra thêm schema, giá trị và thứ tự bản ghi.

```python
from pathlib import Path
from hashlib import file_digest
import pyarrow.parquet as pq

base = Path("data/processed/uit_vsfc/v1")
model_dir = "qwen2_5_3b_instruct"
names = ["metadata.json", "text/train_conflicts.parquet"]
names += [f"{folder}/{split}.parquet" for folder in ("text", model_dir)
          for split in ("train", "validation")]
lines = []
for name in sorted(names):
    with (base / name).open("rb") as stream:
        lines.append(f"{file_digest(stream, 'sha256').hexdigest()}  {name}")
if lines != (base / "checksums.sha256").read_text(encoding="utf-8").splitlines():
    raise ValueError("Danh mục SHA-256 không khớp.")

train = pq.read_table(base / model_dir / "train.parquet").to_pylist()
validation = pq.read_table(base / model_dir / "validation.parquet").to_pylist()
reference = pq.read_table(base / "text/validation.parquet").to_pylist()
by_index = {row["original_index"]: row["sentiment"] for row in reference}
expected = [by_index[row["original_index"]] for row in validation]
```

Trong Notebook 02 đã khởi tạo đến mục 12, có thể dùng `read_processed(train_file)` và `read_processed(val_file)`. Dùng `collate_training_batch` để đệm phải, `collate_inference_batch` để đệm trái. Chỉ ghép nhãn tham chiếu theo original_index trong cùng tập khi đánh giá. Không đưa metadata vào mô hình. Khi thay tokenizer hoặc khuôn hội thoại, cần mã hóa và kiểm định lại từ bảng văn bản.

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

## Hạ tầng thực nghiệm trên CPU

### Từ cấu hình đến đánh giá

1. [src/config.py](src/config.py) đọc [cấu hình smoke](configs/experiments/uit_vsfc_smoke.json) rồi giải quyết tham chiếu tới [UIT-VSFC](configs/datasets/uit_vsfc.json) và [Qwen](configs/models/qwen2_5_3b.json). Pydantic kiểm tra kiểu và trường khai báo. `research_hash()` băm JSON UTF-8 sắp khóa, loại tên lần chạy và đường dẫn lưu trữ. Revision trọng số trong cấu hình smoke CPU là null. Hai cấu hình E0 chính thức đều khóa revision mô hình và tokenizer.
2. [reproducibility.py](src/utils/reproducibility.py) đặt seed Python, NumPy và PyTorch CPU, tạo bộ sinh riêng cho dữ liệu. Cấu hình smoke dùng seed và data_seed 42, chưa bật chế độ deterministic nghiêm ngặt.
3. [processed.py](src/data/processed.py) kiểm tra sáu SHA-256, metadata, năm schema Parquet và từng mẫu. [collators.py](src/data/collators.py) đệm động theo chuỗi dài nhất trong lô, bên phải cho Train và bên trái cho Validation. Giới hạn 256 token, dự phòng 192. Completion-only Loss giữ tên lớp và EOS của assistant, che prompt, xuống dòng cuối và PAD bằng -100. Validation chỉ có prompt, tra nhãn riêng theo `original_index`.
4. [classification.py](src/evaluation/classification.py) nhận riêng completion đã decode. Chuẩn hóa NFC, bỏ khoảng trắng hai đầu và dùng casefold trước khi so toàn chuỗi. Giữ dấu và dấu câu. Câu trả lời khác tên lớp nhận -1 và tính sai, kể cả khi chứa tên lớp trong lời giải thích. Macro-F1 lấy trung bình đúng ba lớp theo thứ tự Tiêu cực, Trung tính, Tích cực. Ma trận có ba hàng nhãn thật và bốn cột dự đoán, cột cuối dành cho -1.

### Chạy kiểm thử ngoại tuyến trên Windows

Cần .venv đã cài các phiên bản trong requirements.txt và đủ bảy tệp processed v1 cục bộ. Chạy từ thư mục gốc trong PowerShell. Đặt PYTHONHASHSEED trước khi mở tiến trình Python. Hai lệnh cuối lần lượt chạy riêng kiểm thử tích hợp và toàn bộ bộ kiểm thử. Một số ca E0 trong bộ đầy đủ cần tokenizer thật từ snapshot cục bộ và các tệp cấu hình đi kèm.

```powershell
$env:PYTHONHASHSEED = "42"
$env:HF_HUB_OFFLINE = "1"
$env:HF_DATASETS_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
.\.venv\Scripts\python.exe -B -m unittest tests.test_pipeline_integration -v
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

[Kiểm thử tích hợp](tests/test_pipeline_integration.py) đọc 11.424 mẫu Train và 1.583 mẫu Validation theo thứ tự, lô 4, num_workers=0, không bỏ lô cuối. Cỡ lô kiểm thử CPU được cấu hình riêng với cỡ lô suy luận E0. Bốn bộ dự đoán mô phỏng gồm đúng toàn bộ, luôn Tích cực, toàn bộ không hợp lệ và hỗn hợp theo seed. Mã kiểm thử đối chiếu chỉ số bằng số đếm độc lập, kiểm tra ghép nhãn sau xáo trộn, đọc lại hai run thành công và một run lỗi trong thư mục tạm. Không cần tokenizer, trọng số hoặc dữ liệu Test.

Khi chạy từ `notebooks/`, thêm thư mục cha vào đường dẫn import của tiến trình. Ví dụ sau cho phép in các mã băm để đối chiếu với một tiến trình mới từ gốc. Chạy cùng đoạn Python ở mỗi vị trí với các biến ngoại tuyến ở trên.

```python
import sys
from pathlib import Path

if Path.cwd().name == "notebooks":
    sys.path.insert(0, str(Path.cwd().parent))

from tests.test_pipeline_integration import PipelineTests

case = PipelineTests("test_repeated_pipeline")
try:
    case.setUp()
    print(case.pipeline(case.config)["stable"])
    case.tearDown()
finally:
    case.doCleanups()
```

### Tài nguyên và lưu kết quả

[resources.py](src/utils/resources.py) đo giây bằng perf_counter, RAM hệ thống và RSS tiến trình ở đầu và cuối khoảng đo. Hai lần đọc RSS không xác định được đỉnh. Các tốc độ chia số mẫu hoặc từng loại token cho số giây. Tham số dùng chung được đếm một lần theo đối tượng Parameter. Với trọng số 4-bit, hàm đếm trả về số phần tử lưu trữ. Bước 13.5 kiểm tra riêng số tham số logic bằng kích thước ma trận. Trên CPU, chỉ số VRAM là null.

[experiment.py](src/utils/experiment.py) tạo run_id riêng bằng `start_run`. Mỗi lần chạy có config.json, metadata.json, metrics.json và resources.json trong `results/<experiment_id>/<run_id>/`, cùng events.jsonl trong `logs/<experiment_id>/<run_id>/`. Git bỏ qua cả hai cây. Một tiến trình ghi cho mỗi run. Trạng thái chuyển từ running sang completed hoặc failed. Không truyền bí mật vào các trường tự do.

### Phạm vi tái lập và hướng tiếp theo

Trên Windows với .venv hiện tại, hai tiến trình cùng seed cho cùng mã băm cấu hình, dữ liệu, lô đã đệm, thứ tự xáo trộn, dự đoán mô phỏng và chỉ số. Run ID, thời gian UTC, thời lượng và RSS có thể khác. Chưa kiểm chứng trên Linux, nhiều worker hoặc GPU thật cho quy trình này.

## Giai đoạn 13 — kiểm tra Qwen trên GPU

| Bước và báo cáo | Kết quả kiểm thử kỹ thuật |
| --- | --- |
| [13.1–13.5 · Nạp Qwen NF4](reports/13_qwen_nf4_loading.md) | Nạp ngoại tuyến Qwen2.5-3B-Instruct trong 13,524 giây. Toàn bộ trọng số nằm trên GPU, footprint 1,872 GiB. Cả 252 projection trong 36 block dùng NF4 với double quantization và tính toán BF16. |
| [13.6 · Suy luận tiếng Việt](reports/13_qwen_nf4_inference.md) | Hai cỡ lô cho cùng đầu ra trên 15 câu thủ công. Cả 15 câu đúng định dạng, 12 câu có nhãn đều khớp kỳ vọng. |
| [13.7–13.8 · Khởi tạo LoRA và cập nhật một bước](reports/13_qwen_qlora_training.md) | Gắn adapter với 14.966.784 tham số được phép huấn luyện (0,482659% tổng tham số logic). Forward, backward và cập nhật AdamW thành công. |
| [13.9 · Khảo sát QLoRA](reports/13_qwen_qlora_feasibility.md) · [CSV từng bước](reports/13_qwen_qlora_feasibility.csv) | Hoàn thành 21 bước khảo sát và 10 bước cập nhật có tích lũy gradient trên 160 mẫu Train khác nhau. Bỏ qua H do rủi ro bộ nhớ. |

**Cấu hình khởi điểm đã phê duyệt về tài nguyên** dùng micro batch 2 × 8 lần tích lũy gradient, lô hiệu dụng 16 và `max_length=256`. Từ bước 2–10 của phép thử tích lũy, ước tính khoảng **60,85 phút huấn luyện thuần mỗi epoch** (714 bước), chưa tính đánh giá Validation và lưu checkpoint. Chưa kiểm chứng độ ổn định suốt một epoch.

Giai đoạn 13 kiểm tra khả năng triển khai. Cấu hình khởi điểm dựa trên tài nguyên đã đo, chưa được xác nhận là tối ưu về chất lượng.

## Giai đoạn 14 — thực nghiệm E0 đã hoàn thành

| Mốc | Tài liệu và kết quả |
| --- | --- |
| 14.1–14.3 | [Giao thức Zero-shot](reports/14_e0_experimental_protocol.md) và [kết quả Validation](reports/14_e0_zero_shot_validation.md) trên mô hình nền |
| 14.4.1–14.4.4 | [Giao thức Few-shot](reports/14_e0_few_shot_protocol.md), [danh mục năm ví dụ](configs/few_shot/uit_vsfc_v1_5shot_seed42.json) và [khảo sát độ dài token](reports/14_e0_few_shot_token_analysis.md) |
| 14.4.5–14.4.7 | Kiểm thử GPU, đánh giá chính thức và [phân tích ghép cặp](reports/14_e0_few_shot_results.md) |
| 14.5 | [Tổng kết chất lượng, chi phí và mốc đối chứng PEFT](reports/14_e0_baseline_summary.md) |

Hai cấu hình [Zero-shot](configs/experiments/e0_uit_vsfc_qwen3b_zero_shot_nf4.json) và [Five-shot](configs/experiments/e0_uit_vsfc_qwen3b_few_shot_5_nf4.json) dùng giới hạn đầu vào lần lượt 256 và 576 token. Cả hai giữ nguyên mọi truy vấn, đệm trái động theo lô 4 và dành riêng tối đa 16 token sinh. Giới hạn 576 chỉ áp dụng cho suy luận Five-shot.

### Đối chiếu kết quả đã lưu trên CPU

Bản sao Git có báo cáo và hình. Để tính lại các bảng từ dự đoán, cần thêm 17 tệp cục bộ của hai run chính thức được liệt kê ở mục 5 của [báo cáo tổng kết](reports/14_e0_baseline_summary.md). Từ thư mục gốc, lệnh sau chỉ đọc các tệp đã lưu, kiểm tra SHA-256 và in số liệu phân tích, không nạp Qwen.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 scripts/analyze_uit_vsfc_few_shot.py
```

### Giai đoạn 15–16 — E1 QLoRA, Test cuối cùng và Demo đã hoàn thành

- **15.1–15.10:** Khóa [giao thức E1](reports/15_e1_experimental_protocol.md), xây dựng bộ nạp NF4/LoRA, vòng lặp huấn luyện, hai luồng Validation, checkpoint nguyên tử có SHA-256 và vượt [kiểm chứng GPU 15.8–15.9](reports/15_e1_gpu_verification.md) (lô `2 × 8` rộng 246 token không OOM; đối chiếu liên tục vs khôi phục từ đĩa trên GPU khớp tuyệt đối `0,0`).
- **15.11–15.15:** Hoàn thành huấn luyện 3 epoch (run `aac47f9d8ec44b618158145f3c1d59f4`, 2 giờ 45 phút 43 giây, 2.142 bước), chấm 3 ứng viên (run `60cab487921447239cce6aff4b09d48b`), chọn **Epoch 3 (step 2142)** đạt **86,2613% Macro-F1 / 95,2622% Accuracy** và xuất [báo cáo chi tiết](reports/15_e1_qlora_results.md) cùng [tổng kết E1](reports/15_e1_summary.md).
- **Đánh giá Test cuối cùng (N = 3.166):** Đạt **84,0559% Macro-F1 / 94,1251% Accuracy** (+14,7355 điểm so với Base Zero-shot `69,3203%`), chi tiết tại [16_final_test_evaluation.md](reports/16_final_test_evaluation.md).
- **Demo trực quan:** Đã kiểm thử thực tế [demo/app.py](demo/app.py) trên RTX 4050 cùng `best_adapter` thật. Các hướng mở rộng tiếp theo (QDoRA, AdaLoRA, Qwen2.5-1.5B, phân bổ rank theo gradient, ViNLI/VietNews) sẵn sàng kế thừa hạ tầng này.
