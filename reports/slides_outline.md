# Đề cương Slide bảo vệ đồ án — Vietnamese-SLM-PEFT

**Đề tài:** *Tối ưu thích nghi các mô hình ngôn ngữ nhỏ bằng kỹ thuật tinh chỉnh tham số hiệu quả cho xử lý ngôn ngữ tiếng Việt*  
**Tổng số slide:** 14 slide · **Thời lượng trình bày dự kiến:** 12–15 phút (+ 5–10 phút hỏi đáp Hội đồng)  
**Nguồn số liệu:** Toàn bộ số liệu truy vết trực tiếp về [`reports/data/`](data/) và đã kiểm chứng tự động qua [`scripts/verify_report_numbers.py`](../scripts/verify_report_numbers.py).

---

## Slide 1 — Trang bìa & Mục tiêu đề tài

- **Tiêu đề:** Tối ưu thích nghi các mô hình ngôn ngữ nhỏ bằng kỹ thuật tinh chỉnh tham số hiệu quả cho xử lý ngôn ngữ tiếng Việt
- **Nội dung chính:**
  - Bài toán trọng tâm: Xử lý ngôn ngữ tiếng Việt đa tác vụ trên bộ dữ liệu chuẩn **UIT-VSFC** (`16.175` mẫu): **Cảm xúc 3 lớp** (`Tiêu cực / Trung tính / Tích cực`) và **Chủ đề 4 lớp** (`Giảng viên / Chương trình đào tạo / Cơ sở vật chất / Khác`).
  - Đối tượng nghiên cứu: Họ mô hình ngôn ngữ nhỏ **Qwen2.5-Instruct** (`0.5B / 1.5B / 3B`) tinh chỉnh bằng **QLoRA (NF4 4-bit)** trên phần cứng GPU phổ thông `6 GiB VRAM`.
  - Đối chứng đầy đủ: Base Zero-shot, Base Five-shot và fine-tune toàn phần encoder tiếng Việt **PhoBERT-base** (`135M`).
  - Sản phẩm đi kèm: Quy trình tái lập có kiểm định SHA-256, 2 adapter chuyên biệt chia sẻ chung 1 nền NF4 (`114,32 MiB`), dữ liệu tổng hợp `reports/data/` và ứng dụng Demo 2 Adapter thời gian thực.
- **Hình / Bảng sử dụng:** Không (trang bìa tối giản + hộp thông số môi trường RTX 4050 6 GiB).
- **Ghi chú lời nói:** Giới thiệu tên đề tài, bối cảnh ứng dụng phân tích cảm xúc tiếng Việt trong giáo dục đại học và câu hỏi lớn: liệu có thể thích nghi hiệu quả mô hình ngôn ngữ nhỏ 0,5–3 tỷ tham số trên một chiếc laptop 6 GiB VRAM mà vẫn đạt chuẩn nghiên cứu khoa học chặt chẽ hay không.

---

## Slide 2 — Động lực nghiên cứu & 10 Câu hỏi nghiên cứu

- **Tiêu đề:** Vì sao cần PEFT/QLoRA cho SLM tiếng Việt trên phần cứng hạn chế?
- **Nội dung chính:**
  - Tinh chỉnh toàn phần mô hình `3B` ở `BF16` cần `~5,89 GiB` riêng cho trọng số — vượt trần VRAM của GPU `6 GiB` khi cộng thêm gradient và AdamW.
  - Dữ liệu thực tế tiếng Việt (UIT-VSFC) mất cân bằng lớp nghiêm trọng (`12,32×`, lớp Trung tính chỉ `4,01%` Train), nhiều câu góp ý lịch sự mang nhãn Tiêu cực.
  - Bốn trục câu hỏi nghiên cứu: **(1)** Hiệu quả QLoRA so với Zero-shot & Five-shot (RQ1–RQ7); **(2)** Đánh đổi với encoder chuyên biệt PhoBERT-base (RQ8); **(3)** Tác động của rank/target modules/NF4 qua cắt bỏ A0–A4 (RQ9); **(4)** Tác động quy mô `0.5B / 1.5B / 3B` (RQ10).
- **Hình / Bảng sử dụng:** Sơ đồ khối 4 trục thực nghiệm (E0 → E1 → B1 → Error Analysis → Ablation A0–A4 → Model Scale 0.5B–3B → Demo).
- **Ghi chú lời nói:** Nhấn mạnh bài toán thực tiễn: sinh viên/nhóm nghiên cứu thường chỉ có laptop GPU 6 GiB. Do đó mọi quyết định kỹ thuật đều gắn với bài toán cân bằng giữa chất lượng Macro-F1, bộ nhớ VRAM, thời gian và kích thước phân phối.

---

## Slide 3 — Cơ sở lý thuyết: LoRA, QLoRA (NF4) & Đối chứng Encoder

- **Tiêu đề:** Nguyên lý LoRA, QLoRA và so sánh kiến trúc với PhoBERT
- **Nội dung chính:**
  - **LoRA (Hu et al., 2021):** Đóng băng trọng số nền $W_0$, chỉ học cập nhật hạng thấp $\Delta W = \frac{\alpha}{r} B A$ (`r=8, α=16` trên 7 lớp chiếu Attention + MLP → chỉ `0,4827%` tham số cho 3B).
  - **QLoRA (Dettmers et al., 2023):** Nén nền bằng lượng tử hóa **NF4 4-bit** + **Double Quantization**, tính toán bằng **BF16**, giữ nhánh LoRA `FP32` → nền 3B chỉ chiếm ~`1,87 GiB` VRAM.
  - **Đối chứng B1 PhoBERT-base (Nguyen & Nguyen, 2020):** Encoder RoBERTa tiếng Việt `135M` tham số, fine-tune 100%, đòi hỏi tách từ (`underthesea`) và lưu trọn checkpoint `516,95 MiB`.
  - **Completion-only Loss:** Che toàn bộ prompt và PAD bằng `-100`, chỉ tính loss trên đúng 3 token tên lớp + `<|im_end|>`.
- **Hình / Bảng sử dụng:** Sơ đồ nhánh song song `Linear4bit (NF4, đóng băng) + LoRA A/B (FP32)` và bảng so sánh kiến trúc `Qwen2.5-3B QLoRA` vs `PhoBERT-base`.
- **Ghi chú lời nói:** Giải thích trực quan vì sao NF4 và Completion-only Loss kết hợp giúp vừa tiết kiệm bộ nhớ vừa ép mô hình sinh chuẩn tên nhãn (`0` đầu ra sai định dạng trên toàn bộ 4.749 mẫu Validation + Test).

---

## Slide 4 — Dữ liệu UIT-VSFC, EDA & Tiền xử lý v1

- **Tiêu đề:** Đặc trưng dữ liệu UIT-VSFC và các quyết định tiền xử lý có kiểm chứng
- **Nội dung chính:**
  - Nguồn chuẩn: `uitnlp/vietnamese_students_feedback` (`16.175` mẫu: `11.426` Train / `1.583` Val / `3.166` Test, khóa SHA-256).
  - Mất cân bằng lớp mạnh (`12,32×`): lớp Trung tính chỉ chiếm `4,01%` Train (`458` mẫu) và `4,61%` Val (`73` mẫu) → chọn **Macro-F1** làm chỉ số chính.
  - Tách riêng 1 nhóm mâu thuẫn nhãn duy nhất trên Train (`11293` & `11417`) → còn **`11.424` mẫu Train sạch**, giữ nguyên Validation và Test; **không cắt câu dài vượt IQR**.
  - Độ dài chuỗi huấn luyện Qwen2.5 dài nhất `246` token → chọn **`max_length = 256`** (`100%` bao phủ) kết hợp **đệm động (Dynamic Padding)** thay vì đệm cố định vốn lãng phí `66,27%` PAD.
- **Hình / Bảng sử dụng:**
  - `figures/02_train_validation_distribution.png`
  - `figures/08_max_length_analysis.png`
  - `figures/12_dynamic_padding_efficiency.png`
- **Ghi chú lời nói:** Nhấn mạnh kỷ luật dữ liệu: không sửa nhãn cảm tính, không rò rỉ dữ liệu giữa 3 tập (`0` câu trùng lặp nguyên văn hoặc chuẩn hóa), và toàn bộ dữ liệu xử lý `v1` được kiểm định bằng `checksums.sha256` trước khi nạp vào mọi mô hình.

---

## Slide 5 — Giao thức thực nghiệm chống rò rỉ & Kiểm định thống kê

- **Tiêu đề:** Thiết kế thực nghiệm nghiêm ngặt: Validation để chọn, Test chạy duy nhất 1 lần
- **Nội dung chính:**
  - Mỗi thực nghiệm được khóa cấu hình JSON, mã băm **`research_hash`** và tài liệu giao thức (`reports/*_protocol.md`) **trước khi chạy GPU**.
  - Huấn luyện E1 ổn định trên RTX 4050 (`2 × 8`, `lr = 1e-4` cosine warmup 3%, 3 epoch = `2.142` bước, checkpoint nguyên tử có SHA-256, đối chiếu resume trên GPU sai số `0,0`).
  - Lựa chọn ứng viên trên Validation theo thứ tự ưu tiên chưa làm tròn (`macro_f1_desc → neutral_f1_desc → invalid_rate_asc → val_loss_asc → step_asc`).
  - Mọi đánh giá Test chỉ thực hiện **một lần duy nhất** cho từng mô hình đã khóa; so sánh cặp bằng **bootstrap ghép cặp `10.000` lần** (seed `42`) và **McNemar chính xác hai phía**.
- **Hình / Bảng sử dụng:** Sơ đồ luồng `Train v1 → 3 Epoch Candidates → Validation Selection → Lock Best Adapter → Single Test Eval + Paired Bootstrap/McNemar`.
- **Ghi chú lời nói:** Giải thích vì sao đồ án đầu tư mạnh vào kiểm định ghép cặp và quy tắc Test một lần: tránh "overfitting thầm lặng" vào tập Test và phân biệt rõ sự chênh lệch có ý nghĩa thống kê với nhiễu lấy mẫu ngẫu nhiên.

---

## Slide 6 — Kết quả E0 vs E1 QLoRA trên Validation (`N = 1.583`)

- **Tiêu đề:** E1 QLoRA (0,48% tham số) vượt xa Zero-shot và Five-shot trên Validation
- **Nội dung chính:**
  - **Base Zero-shot (3B):** Macro-F1 `70,80%`, Acc `82,63%`, F1 Trung tính `44,00%` (`12,84` mẫu/s).
  - **Base Five-shot (3B):** Macro-F1 `70,95%` (`+0,16` điểm, CI `[−2,89; +3,38]` chứa 0), F1 Trung tính **giảm xuống `36,81%`** (dương tính giả Trung tính vọt từ `44` lên `162`), chậm đi hơn 2 lần (`5,79` mẫu/s).
  - **E1 QLoRA (Best · Epoch 3, step `2142`):** Macro-F1 **`86,26%`**, Acc **`95,26%`**, F1 Trung tính **`65,67%`**, `0` không hợp lệ (`8,16` mẫu/s — nhanh hơn Five-shot `+40,8%`).
  - Bước nhảy ghép cặp E1 vs Zero-shot: **`+15,47` điểm Macro-F1** (CI `[+12,09; +18,97]`, McNemar `p = 6,20e-46`, sửa đúng `216` mẫu, tăng ròng `+200`).
- **Hình / Bảng sử dụng:**
  - `figures/25_e1_epoch_candidates_progression.png`
  - `figures/26_e1_vs_e0_overall_metrics.png`
  - `figures/27_e1_confusion_matrix.png`
- **Ghi chú lời nói:** Chỉ rõ Five-shot tưởng như giúp mô hình thấy ví dụ nhưng thực tế làm lệch dự đoán vào lớp Trung tính (Precision tụt còn `24,65%`) và tốn gấp đôi thời gian sinh, trong khi QLoRA cải thiện đồng đều cả ba lớp và nhanh hơn Five-shot.

---

## Slide 7 — Đánh giá Test một lần & Đối chiếu B1 PhoBERT vs E1 QLoRA

- **Tiêu đề:** Kết quả tập Test độc lập (`N = 3.166`): E1 QLoRA ngang hàng B1 PhoBERT-base
- **Nội dung chính:**
  - **Base Zero-shot (3B):** Macro-F1 `69,32%`, Acc `81,90%`, F1 Trung tính `40,12%` (`13,56` mẫu/s).
  - **E1 QLoRA (3B · Best Adapter):** Macro-F1 **`84,06%`**, Acc **`94,13%`**, F1 Trung tính **`60,61%`** (**`+14,74` điểm** vs Zero-shot, CI `[+12,14; +17,35]`, `p = 1,56e-79`, tăng ròng `+387` mẫu).
  - **B1 PhoBERT-base (Seed 42 chính):** Macro-F1 **`84,53%`**, Acc **`94,35%`**, F1 Trung tính **`61,81%`** (3-seed bổ sung: `83,11% ± 1,39%`).
  - **Kiểm định ghép cặp `E1 − B1 (seed 42)`:** `Δ = −0,48` điểm (CI `[−2,35; +1,39]` chứa 0, McNemar `p = 0,51`) → **tương đương về mặt thống kê**, nhưng đánh đổi rất rõ giữa tốc độ (`6,53` vs `165,28` phút train; `1.482,59` vs `7,97` mẫu/s) và kích thước lưu trữ (`516,95 MiB` full vs `57,16 MiB` adapter, không tách từ, đa tác vụ).
- **Hình / Bảng sử dụng:**
  - `figures/31_test_confusion_matrices.png`
  - `figures/32_b1_phobert_vs_e1_test_comparison.png`
  - `figures/33_b1_phobert_confusion_and_efficiency.png`
- **Ghi chú lời nói:** Trình bày trung thực, khách quan: không thổi phồng E1 vượt PhoBERT; giải thích rõ hai bức tranh ứng dụng khác nhau cho encoder chuyên biệt và SLM dùng adapter.

---

## Slide 8 — Phân tích lỗi định lượng & định tính (Bước 18)

- **Tiêu đề:** Giải mã cơ chế sửa lỗi và nút thắt lớp Trung tính
- **Nội dung chính:**
  - **Điểm mạnh của E1:** Xóa gần hết lỗi nhầm `Tiêu cực → Tích cực` (`171 → 11` trên Val, `327 → 28` trên Test); trên câu dài `≥ 96` token, tỷ lệ lỗi đảo ngược từ cao nhất ở Base (`31,50%` Val) xuống thấp nhất ở E1 (`3,15%` Val, `3,16%` Test).
  - **Nút thắt lớp Trung tính:** Chiếm **`61,33%`** (`46/75`) tổng lỗi E1 trên Val và **`62,90%`** (`117/186`) trên Test; khó nhất ở `topic=0` Giảng viên (F1 Trung tính Val `42,31%`).
  - **6 nguyên nhân định tính trên 46 lỗi Trung tính Val:** `(b)` mô tả sự kiện có từ cảm xúc (`28,26%`), `(d)` ranh giới nhãn gốc có thể chưa nhất quán (`21,74%`), `(f)` cụm cụt thiếu ngữ cảnh (`21,74%`), `(e)` chuỗi ẩn danh/mã hóa `wzjwz`/`fraction`/`coloncontemn` (`13,04%`), `(a)` khen–chê pha trộn (`8,70%`), `(c)` đề xuất trung lập (`6,52%`).
  - **Mặt trái nhỏ cần lưu ý:** Tỷ lệ sửa/hỏng là `216 : 16` (`13,5 : 1`) trên Val; một số câu đề xuất mang nhãn Tích cực (`#179`) bị kéo sang Tiêu cực do quy luật góp ý trong Train.
- **Hình / Bảng sử dụng:**
  - `figures/34_error_by_topic.png`
  - `figures/34_error_by_token_length.png`
- **Ghi chú lời nói:** Nêu 1–2 ví dụ sinh động từ Validation (ví dụ *"mong thầy dạy tận tâm hơn !"* Base sai sang Tích cực nhưng E1 sửa đúng Tiêu cực; *"10 fraction 10"* hay *"chưa từng gặp giảng viên wzjwz144"* minh họa độ khó thực tế của dữ liệu).

---

## Slide 9 — Nghiên cứu cắt bỏ QLoRA A0–A3 & Bằng chứng phần cứng A4 (Bước 19)

- **Tiêu đề:** Tác động của Rank, Target Modules và tính bắt buộc của NF4 trên GPU 6 GiB
- **Nội dung chính:**
  - Phương án `(ii)` (1 epoch = `714` bước, cùng `permutation_sha256`, chỉ Validation): **A0 tái lập khớp tuyệt đối 100% E1 Epoch 1** (`84,31%`, `ε_repro = 0,0000`, `0` mẫu đổi dự đoán — chứng minh tái lập cùng máy/seed, không đo phương sai theo seed).
  - Macro-F1 tăng đơn điệu theo tham số trainable: **A3** (`3,69M`, 4 Attn: `83,12%`) → **A1** (`7,48M`, `r=4`: `83,79%`) → **E1/A0** (`14,97M`, `r=8`: `84,31%`) → **A2** (`29,93M`, `r=16`: `85,45%`), nhưng **tất cả CI 95% đều chứa `0`** (`p ≥ 0,167`) → chưa đủ bằng chứng thống kê kết luận cấu hình "tối ưu tuyệt đối".
  - **Cân bằng kỹ thuật:** `E1 (r=8, 7 mod)` giữ VRAM an toàn (`5.176 MiB`), adapter gọn (`57,16 MiB`), tránh sát trần bộ nhớ (`5.598 MiB`) và Val loss tăng sớm (`0,050965`) của A2 (`114,25 MiB`).
  - **Bằng chứng phần cứng A4 (BF16 không NF4):** Rơi vào **`SYSMEM_FALLBACK`** (`peak_reserved = 6.438 > 6.141 MiB`, RAM giảm `1,235 GiB`, chậm ~`6,5×`) → chứng minh NF4 4-bit là **điều kiện cần** trên GPU 6 GiB.
- **Hình / Bảng sử dụng:**
  - `figures/35_ablation_macro_f1_vs_params.png`
  - `figures/36_ablation_class_f1.png`
- **Ghi chú lời nói:** Nhấn mạnh cách diễn giải trung thực khoa học: không ngộ nhận A2 thắng chắc chắn khi CI chứa 0, đồng thời làm nổi bật kết quả A4 giải thích vì sao QLoRA là chìa khóa bắt buộc trên phần cứng 6 GiB.

---

## Slide 10 — Khảo sát quy mô mô hình Qwen2.5-0.5B / 1.5B / 3B (Bước 20)

- **Tiêu đề:** Cùng kỹ thuật QLoRA trên 3 quy mô SLM: xóa bỏ khoảng cách Zero-shot
- **Nội dung chính:**
  - Cả ba quy mô dùng chung **chính xác 1 tokenizer** (trùng `100%` SHA-256) và giữ nguyên 100% giao thức E1 QLoRA (`r=8`, 7 mod, 3 epoch, seed `42`).
  - **Chế độ Zero-shot trên Test phụ thuộc cực mạnh vào quy mô:** `0.5B` sụp đổ (`24,92%`, `502` lỗi định dạng) → `1.5B` (`61,51%`, `1` lỗi) → `3B` (`69,32%`, `0` lỗi).
  - **Sau QLoRA trên Test, cả ba hội tụ lên vùng `83,52%–84,06%` (`0` lỗi):** `0.5B` đạt **`83,66%`** (`+58,73` điểm), `1.5B` đạt **`83,52%`** (`+22,01` điểm), `3B` đạt **`84,06%`** (`+14,74` điểm); khác biệt giữa `0.5B`/`1.5B` với `3B` chưa có ý nghĩa thống kê (CI chứa 0, `p = 0,151` và `0,396`).
  - **Lợi thế chi phí của mô hình nhỏ hơn:** `0.5B` chỉ tốn `16,82 MiB` adapter, `1.942 MiB` VRAM alloc, huấn luyện `120,3` phút và suy luận nhanh gần gấp đôi 3B (`14,94` vs `7,97` mẫu/s).
- **Hình / Bảng sử dụng:**
  - `figures/37_model_scale_macro_f1.png`
  - `figures/38_model_scale_cost.png`
- **Ghi chú lời nói:** Đây là phát hiện thực tiễn giá trị nhất cho tên đề tài "các mô hình ngôn ngữ nhỏ": với bài toán phân loại cảm xúc tiếng Việt có cấu trúc chặt, QLoRA giúp SLM 0.5B–1.5B đạt hiệu quả tiệm cận 3B với chi phí triển khai nhẹ hơn đáng kể.

---

## Slide 11 — Tác vụ E2 Chủ đề 4 lớp & Ứng dụng Demo 2 Adapter trên GPU

- **Tiêu đề:** Thực nghiệm E2 Chủ đề 4 lớp và Web Demo chuyển nóng 2 Adapter trên 1 nền NF4
- **Nội dung chính:**
  - **E2 Chủ đề 4 lớp (cùng nền NF4 3B, `r=8`, 3 epoch = `188,63` phút, adapter `57,16 MiB`):** Nâng Macro-F1 Test (`N = 3.166`) từ `64,20%` (`23` lỗi) lên **`79,88%`** (`+15,69` điểm, CI `[+13,15; +18,31]`, `p = 7,39e-44`, Acc `89,20%`, `0` lỗi); nổi bật `Chương trình đào tạo` `+32,46` điểm (`43,61% → 76,07%`) và `Cơ sở vật chất` `93,24%` F1.
  - **Lợi thế đa tác vụ PEFT:** 2 tác vụ trên 1 nền NF4 chỉ cần **`114,32 MiB`** (`57,16 × 2`), nhỏ hơn **`9,04×`** so với `2 × PhoBERT-base` (`1.033,90 MiB`).
  - **Web Demo 2 Adapter (`demo/app.py`):** Chuyển nóng `disable_adapter()` / `set_adapter("default" / "topic")` trên 1 nền NF4; ở mẫu Validation `#55` (*"nhà trường nên cập nhật visual studio..."*), Base sai cả 2 (`Tích cực` / `Giảng viên`), E1 & E2 sửa đúng cả 2 (`Tiêu cực` 99,63% / `Cơ sở vật chất` 87,22%).
  - **Tab 2 (Lô & CSV 2 tác vụ) & Tab 3 (`reports/data/`):** Đọc 3 bảng Val/Test/E2 và 5 biểu đồ 300 DPI độc lập ngay trên Clean Clone.
- **Hình / Bảng sử dụng:**
  - `figures/41_e2_topic_metrics_and_cm.png`
  - `figures/demo_tab1.png`
  - `figures/demo_tab2.png`
  - `figures/demo_tab3.png`
- **Ghi chú lời nói:** Nhấn mạnh bằng chứng trực quan thuyết phục nhất của PEFT: cùng 1 nền Qwen2.5-3B NF4, chỉ cần 2 tệp adapter 57 MiB để phục vụ đồng thời cả Cảm xúc lẫn Chủ đề, minh họa trực tiếp bằng mẫu `#55` trên GPU và sẵn sàng chạy Demo trực tiếp khi Hội đồng yêu cầu.

---

## Slide 12 — Thảo luận đánh đổi & Giới hạn trung thực

- **Tiêu đề:** Đánh đổi triển khai thực tế và các giới hạn cần ghi nhận
- **Nội dung chính:**
  - **Tốc độ suy luận giảm khi gắn adapter rời** (`13,56 → 7,97` mẫu/s ở 3B; `19,54 → 11,48` ở 1.5B) do 252 nhánh LoRA `FP32` song song; hướng khắc phục tiềm năng gồm gộp adapter (cẩn trọng sai số NF4), dynamic batching hoặc động cơ vLLM/tính logits trực tiếp *(định hướng, chưa đo định lượng)*.
  - **Hạn chế về phương sai seed:** Các mô hình SLM mới chạy **1 seed (`42`)** do ngân sách GPU (`2–2,75` giờ/mô hình); bootstrap chỉ đo biến động tập đánh giá, không đo phương sai giữa các seed huấn luyện.
  - **Phạm vi dữ liệu & cấu hình:** 1 bộ dữ liệu phân loại câu ngắn (`UIT-VSFC`), 1 cấu hình phần cứng (`RTX 4050` Windows), Validation chỉ có `73` mẫu Trung tính, ablation chỉ chạy 1 epoch (`714` bước), B1 chạy 5 epoch so với E1 chạy 3 epoch.
- **Hình / Bảng sử dụng:** Bảng tổng hợp 4 chiều đánh đổi (Macro-F1, Tốc độ, VRAM/Dung lượng, Khả năng mở rộng đa tác vụ) giữa `B1 PhoBERT`, `0.5B`, `1.5B`, `3B QLoRA`.
- **Ghi chú lời nói:** Thể hiện sự chín chắn khoa học: chủ động nêu rõ điểm mạnh lẫn hạn chế của phương pháp thay vì che giấu, giúp Hội đồng đánh giá cao tính trung thực thực nghiệm.

---

## Slide 13 — Kết luận & Hướng phát triển

- **Tiêu đề:** Kết luận chính và lộ trình nghiên cứu tiếp theo
- **Nội dung chính:**
  - **Kết luận 1:** QLoRA NF4 4-bit giúp thích nghi hiệu quả các SLM `Qwen2.5` (`0.5B–3B`) ngay trên GPU `6 GiB`, đạt **`83,52%–84,06%`** Macro-F1 Test ở Cảm xúc (`+14,74` đến `+58,73` điểm) và **`79,88%`** ở Chủ đề 4 lớp (`+15,69` điểm, `0` lỗi định dạng).
  - **Kết luận 2:** Chất lượng E1 QLoRA tương đương thống kê với fine-tune toàn phần **PhoBERT-base** (`84,06%` vs `84,53%`, `p = 0,51`), đồng thời chứng minh thực nghiệm ưu thế đa tác vụ: 2 adapter E1 + E2 chỉ tốn **`114,32 MiB`** trên 1 nền NF4 thay vì `1.033,90 MiB` của 2 mô hình PhoBERT rời.
  - **Kết luận 3:** Toàn bộ quy trình đạt tính tái lập cao (`336/336` kiểm thử tự động, kiểm định SHA-256 dữ liệu/adapter, xác minh tự động `116/116` con số báo cáo).
  - **Hướng phát triển:** Chạy đa seed cho SLM; so sánh **DoRA / IA³ / AdaLoRA** và phân bổ rank theo gradient; xử lý mất cân bằng lớp Trung tính; mở rộng sang các tác vụ sinh/lập luận tiếng Việt (NER, ViNLI, tóm tắt VietNews).
- **Hình / Bảng sử dụng:** Lộ trình 4 nhánh mở rộng kế thừa trực tiếp hạ tầng mã nguồn hiện có.
- **Ghi chú lời nói:** Tóm gọn ba thông điệp đọng lại sau bài trình bày và mời Hội đồng đặt câu hỏi.

---

## Slide 14 — Câu hỏi dự kiến của Hội đồng & Trả lời ngắn

- **Tiêu đề:** Câu hỏi dự kiến & Giải đáp nhanh
- **Nội dung chính (6 câu hỏi trọng tâm):**
  1. **Vì sao không dùng tập Test để chọn epoch hay cấu hình tốt nhất?**  
     *Trả lời:* Dùng Test để chọn gây rò rỉ thông tin và ước lượng lạc quan sai lệch về khả năng tổng quát. Mọi quyết định chọn epoch/cấu hình trong đồ án chỉ thực hiện trên Validation (`1.583` mẫu); mỗi mô hình đã khóa chỉ chạm tập Test (`3.166` mẫu) **duy nhất một lần** sau khi đã commit giao thức.
  2. **Vì sao chọn Macro-F1 làm chỉ số chính thay vì Accuracy hay Weighted-F1?**  
     *Trả lời:* UIT-VSFC mất cân bằng `12,32×` (lớp Trung tính chỉ `4,01%` Train). Nếu mô hình bỏ hoàn toàn lớp Trung tính, Accuracy và Weighted-F1 vẫn có thể vượt `90%`. Macro-F1 đánh trọng số bằng nhau cho cả 3 lớp nên phản ánh trung thực năng lực nhận diện lớp thiểu số.
  3. **Vì sao dùng Qwen2.5-3B khi PhoBERT-base (135M) ngang điểm mà nhanh hơn rất nhiều?**  
     *Trả lời:* Chúng tôi thừa nhận trung thực B1 PhoBERT tối ưu hơn cho phân loại đóng đơn tác vụ tốc độ cao. Tuy nhiên, cặp thực nghiệm E1 (Cảm xúc) + E2 (Chủ đề) đã chứng minh trực tiếp lợi thế đa tác vụ của PEFT: cùng 1 nền Qwen2.5-3B NF4, 2 adapter chỉ tốn **`114,32 MiB`** (nhỏ hơn `9,04×` so với `1.033,90 MiB` của 2 mô hình PhoBERT), không phụ thuộc công cụ tách từ tiếng Việt và chuyển nóng trực tiếp trong Web Demo. Ngoài ra khảo sát quy mô còn cho thấy `0.5B`/`1.5B` QLoRA thu hẹp đáng kể chi phí.
  4. **Vì sao các thực nghiệm SLM chỉ chạy 1 seed (`42`)?**  
     *Trả lời:* Mỗi lần huấn luyện 3 epoch trên RTX 4050 Laptop mất `2,0–2,75` giờ (tổng thời gian GPU cho E1 + 4 ablation + 1.5B + 0.5B đã vượt `12` giờ tính toán liên tục). Chúng tôi đã bù đắp phần nào bằng bootstrap ghép cặp `10.000` lần, kiểm định tái lập A0 (`ε_repro = 0`), chạy đủ 3 seed cho B1 và ghi nhận rõ giới hạn 1 seed trong báo cáo thay vì che giấu.
  5. **QLoRA khác LoRA tiêu chuẩn ở điểm nào?**  
     *Trả lời:* LoRA giữ trọng số nền ở `FP16/BF16` rồi gắn nhánh hạng thấp $BA$, nên với 3B trọng số nền đã chiếm `~5,9 GiB` và gây `SYSMEM_FALLBACK` trên GPU 6 GiB (như phép thử A4 đã chứng minh). QLoRA nén trọng số nền xuống **NF4 4-bit** kèm **Double Quantization** (giảm footprint nền xuống `~1,87 GiB`), chỉ giải lượng tử động sang `BF16` khi tính toán và giữ nhánh LoRA ở `FP32`.
  6. **Vì sao lớp Trung tính vẫn khó ngay cả sau khi tinh chỉnh QLoRA?**  
     *Trả lời:* Do bốn yếu tố cộng hưởng từ phân tích bước 18: (i) chỉ có `458` mẫu Train (`4,01%`); (ii) nhiều câu mô tả sự kiện trung lập lại chứa từ khóa cảm xúc (`28,26%` lỗi); (iii) câu ngắn cụt thiếu ngữ cảnh (`21,74%`) và vùng biên nhãn gốc chưa thật đồng nhất (`21,74%`, nơi cả 3 mô hình đồng thuận nhãn khác); (iv) ký hiệu ẩn danh/mã hóa đặc thù (`wzjwz`, `fraction`, `coloncontemn` — `13,04%`).
- **Hình / Bảng sử dụng:** Slide tra cứu nhanh (chỉ trình chiếu khi vào phiên Hỏi – Đáp).
- **Ghi chú lời nói:** Trả lời ngắn gọn, bám sát con số đã đo trong `reports/data/` và luôn tách bạch giữa điều đã đo được với hướng nghiên cứu tương lai.
