::: {custom-style="CoverBlock"}
**ĐẠI HỌC THÁI NGUYÊN**

**TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN VÀ TRUYỀN THÔNG**

**KHOA CÔNG NGHỆ THÔNG TIN**

---

![](latex/ictu_logo.png){ width=2.4cm }

**BÁO CÁO HỌC PHẦN**

**HỌC PHẦN: HỌC MÁY**

**ĐỀ TÀI**

**TỐI ƯU THÍCH NGHI CÁC MÔ HÌNH NGÔN NGỮ NHỎ BẰNG KỸ THUẬT TINH CHỈNH THAM SỐ HIỆU QUẢ CHO XỬ LÝ NGÔN NGỮ TIẾNG VIỆT**

| | |
| :--- | :--- |
| **Giảng viên hướng dẫn:** | TS. Trần Quang Quý |
| **Nhóm thực hiện:** | Nhóm 9 |
| **Sinh viên thực hiện:** | 1. Hà Văn Cảnh (Nhóm trưởng) |
| | 2. Hoàng Thế Hiếu |
| | 3. Nguyễn Tấn Tài |
| **Lớp:** | CNTT K22D |

*THÁI NGUYÊN, NĂM 2026*
:::

# LỜI CAM ĐOAN

Nhóm chúng tôi xin cam đoan báo cáo học phần Học máy với đề tài **“Tối ưu thích nghi các mô hình ngôn ngữ nhỏ bằng kỹ thuật tinh chỉnh tham số hiệu quả cho xử lý ngôn ngữ tiếng Việt”** là kết quả nghiên cứu và thực nghiệm nghiêm túc của các thành viên trong Nhóm 9 dưới sự hướng dẫn của TS. Trần Quang Quý.

Toàn bộ dữ liệu thực nghiệm, cấu hình huấn luyện, mã băm kiểm chứng (`SHA-256`), kết quả định lượng, phân tích lỗi và biểu đồ trong báo cáo đều được đo đạc thực tế trên hệ thống phần cứng đã nêu, không sao chép hay tạo lập số liệu giả mạo. Mọi tài liệu tham khảo, bộ dữ liệu chuẩn và mô hình nền mã nguồn mở sử dụng trong nghiên cứu đều được trích dẫn đầy đủ, trung thực về nguồn gốc.

*Thái Nguyên, ngày `[...]` tháng `[...]` năm 2026*

**Nhóm sinh viên thực hiện** *(Ký và ghi rõ họ tên)*

| Hà Văn Cảnh | Hoàng Thế Hiếu | Nguyễn Tấn Tài |
| :---: | :---: | :---: |

# LỜI CẢM ƠN

Trước hết, nhóm chúng em xin gửi lời cảm ơn chân thành và sâu sắc nhất tới TS. Trần Quang Quý — người đã tận tình định hướng đề tài, góp ý phương pháp thiết kế thực nghiệm và tạo điều kiện thuận lợi để nhóm hoàn thành đồ án học phần Học máy này.

Nhóm cũng xin cảm ơn quý thầy cô Khoa Công nghệ Thông tin, Trường Đại học Công nghệ Thông tin và Truyền thông — Đại học Thái Nguyên đã trang bị nền tảng kiến thức về Học máy, Học sâu, Xử lý ngôn ngữ tự nhiên và tư duy thực nghiệm khoa học trong suốt quá trình học tập.

Cuối cùng, nhóm xin trân trọng cảm ơn cộng đồng nghiên cứu mã nguồn mở và các nhóm tác giả đã công bố bộ dữ liệu UIT-VSFC (UIT-NLP), mô hình nền Qwen2.5-Instruct, PhoBERT cùng hệ sinh thái PyTorch, Hugging Face Transformers, PEFT và bitsandbytes — nền tảng giúp đồ án triển khai đầy đủ và tái lập minh bạch ngay trên phần cứng phổ thông.

Do hạn chế về thời gian và tài nguyên tính toán, báo cáo khó tránh khỏi những thiếu sót nhất định. Nhóm rất mong nhận được ý kiến đóng góp quý báu của quý thầy cô trong Hội đồng để tiếp tục hoàn thiện hướng nghiên cứu trong tương lai.

Nhóm chúng em xin trân trọng cảm ơn!

*Thái Nguyên, ngày `[...]` tháng `[...]` năm 2026*

**Nhóm sinh viên thực hiện — NHÓM 9**

# BẢNG PHÂN CÔNG NHIỆM VỤ

Để bảo đảm tiến độ, tính độc lập kiểm chứng chéo và chất lượng đồng đều giữa các hạng mục kỹ thuật — học thuật, Nhóm 9 phân công nhiệm vụ cụ thể cho 3 thành viên theo bảng dưới đây.

| STT | Thành viên | Vai trò | Nhiệm vụ chính đảm nhiệm | Sản phẩm bàn giao | Hoàn thành |
| :---: | --- | --- | --- | --- | :---: |
| 1 | Hà Văn Cảnh | Nhóm trưởng, Dữ liệu & Huấn luyện mô hình | Phân tích và tiền xử lý bộ dữ liệu UIT-VSFC (kiểm tra trùng lặp, chuẩn hóa dữ liệu); thiết kế câu lệnh tiếng Việt; thiết lập và chạy huấn luyện QLoRA cho hai tác vụ phân loại Cảm xúc và phân loại Chủ đề trên mô hình Qwen2.5-3B; tổng hợp kết quả đánh giá trên tập Test và quản lý kho mã nguồn. | `notebooks/00–02`, `src/training/`, `scripts/run_e2_topic.py`, 2 Adapter E1 & E2 (`57,16 MiB`/tác vụ) | 100% |
| 2 | Hoàng Thế Hiếu | Đối chứng mô hình, Thử nghiệm cấu hình & Phân tích lỗi | Xây dựng và huấn luyện mô hình đối chứng PhoBERT-base để so sánh hiệu quả; thực nghiệm thay đổi cấu hình LoRA (hạng `r = 4, 8, 16`, vị trí gắn lớp và thử nghiệm bộ nhớ 16-bit); phân tích chi tiết các lỗi dự đoán sai (đặc biệt lớp Trung tính và phân bố theo chủ đề) cùng kiểm định thống kê kết quả. | `scripts/train_uit_vsfc_phobert.py`, `analyze_errors.py`, `run_peft_ablation.py`, `probe_a4`, báo cáo 17–19 | 100% |
| 3 | Nguyễn Tấn Tài | Quy mô mô hình, Ứng dụng Demo, Kiểm thử & Báo cáo | Khảo sát và so sánh hiệu năng giữa các cỡ mô hình Qwen2.5 (0.5B, 1.5B, 3B); xây dựng ứng dụng Web Demo chuyển đổi hai adapter Cảm xúc và Chủ đề trên cùng một nền 6 GiB (có xử lý lô và xuất CSV); kiểm thử tự động mã nguồn, đóng gói dữ liệu kết quả, hoàn thiện báo cáo và slide bảo vệ. | `run_model_scale.py`, `demo/app.py`, `reports/data/`, `verify_report_numbers.py`, `reports/latex/`, 14 slide | 100% |

# TÓM TẮT

Nghiên cứu khảo sát khả năng thích nghi các mô hình ngôn ngữ nhỏ (SLM) họ `Qwen2.5-Instruct` cho xử lý ngôn ngữ tiếng Việt trên bộ dữ liệu UIT-VSFC (16.175 phản hồi sinh viên với hai tác vụ phân loại mất cân bằng: **Cảm xúc 3 lớp** `IR = 12,32×` và **Chủ đề 4 lớp** `IR = 16,43×`) trong giới hạn phần cứng 6 GiB VRAM. Sử dụng QLoRA (lượng tử hóa NF4 4-bit kép, tính toán BF16, LoRA `r=8`, `α=16`, 7 lớp chiếu, Completion-only Loss) chỉ cập nhật `14.966.784` tham số (`0,4827%` tổng 3,10 tỷ tham số) cho mỗi tác vụ: ở tác vụ **Cảm xúc (E1)**, mô hình nâng Macro-F1 Validation (`N = 1.583`) từ `70,80%` (Zero-shot) và `70,95%` (Five-shot) lên **`86,26%`**, và trên tập Test độc lập (`N = 3.166`) đạt **`84,06%`** (`+14,74` điểm so với Base Zero-shot `69,32%`, CI 95% `[+12,14; +17,35]`, McNemar `p = 1,56e-79`, `0` lỗi định dạng), tương đương thống kê với fine-tune toàn phần **B1 PhoBERT-base** (`84,53%`, `Δ = −0,48` điểm, `p = 0,51`); ở tác vụ **Chủ đề 4 lớp (E2)**, QLoRA nâng Macro-F1 Test từ `64,20%` lên **`79,88%`** (`+15,69` điểm, CI 95% `[+13,15; +18,31]`, `p = 7,39e-44`, Accuracy `89,20%`, `0` lỗi), chỉ tốn tổng **`114,32 MiB`** cho cả hai adapter chia sẻ chung 1 nền NF4 thay vì `1.033,90 MiB` của hai mô hình PhoBERT riêng biệt. Nghiên cứu cắt bỏ A0–A4 chứng minh NF4 là điều kiện bắt buộc trên GPU 6 GiB, còn khảo sát quy mô `0.5B / 1.5B / 3B` cho thấy QLoRA đưa cả ba cỡ lên vùng `83,52%–84,06%` Macro-F1 Test với adapter chỉ `16,82–57,16 MiB`.

**Từ khóa:** Mô hình ngôn ngữ nhỏ (SLM), Tinh chỉnh tham số hiệu quả (PEFT), QLoRA, NF4 4-bit, Đa tác vụ Cảm xúc & Chủ đề tiếng Việt, UIT-VSFC, Qwen2.5-Instruct, PhoBERT.

# DANH MỤC CHỮ VIẾT TẮT VÀ KÝ HIỆU

| Chữ viết tắt / Ký hiệu | Tiếng Anh đầy đủ | Ý nghĩa trong báo cáo |
| :--- | :--- | :--- |
| **BF16** | Brain Floating Point 16-bit | Định dạng dấu phẩy động 16-bit dùng cho tính toán hỗn hợp trên GPU |
| **CI** | Confidence Interval | Khoảng tin cậy (trong báo cáo dùng mức 95% theo bootstrap ghép cặp) |
| **EDA** | Exploratory Data Analysis | Phân tích khám phá dữ liệu |
| **EOS** | End of Sequence | Token kết thúc lượt trả lời (`<|im_end|>`) |
| **FN / FP** | False Negative / False Positive | Âm tính giả / Dương tính giả |
| **FP32** | Single-Precision Floating Point | Định dạng dấu phẩy động 32-bit (dùng cho nhánh trọng số LoRA) |
| **GQA** | Grouped-Query Attention | Cơ chế chú ý truy vấn nhóm trong kiến trúc Qwen2.5 |
| **IQR** | Interquartile Range | Khoảng tứ phân vị (`Q3 − Q1`) |
| **IR** | Imbalance Ratio | Tỷ số mất cân bằng giữa lớp lớn nhất và lớp nhỏ nhất |
| **LLM** | Large Language Model | Mô hình ngôn ngữ lớn |
| **LoRA** | Low-Rank Adaptation | Kỹ thuật thích nghi hạng thấp cập nhật phần bù trọng số `ΔW = (α/r)BA` |
| **NF4** | 4-bit NormalFloat | Kiểu lượng tử hóa 4-bit tối ưu cho phân bố chuẩn trong QLoRA |
| **OOM** | Out of Memory | Lỗi tràn bộ nhớ GPU |
| **PAD** | Padding Token | Token đệm đồng bộ độ dài chuỗi trong một lô dữ liệu |
| **PEFT** | Parameter-Efficient Fine-Tuning | Tinh chỉnh tham số hiệu quả |
| **QLoRA** | Quantized Low-Rank Adaptation | Kết hợp lượng tử hóa nền NF4 4-bit kép với LoRA |
| **RoPE** | Rotary Position Embedding | Cơ chế nhúng vị trí quay cho Transformer |
| **SLM** | Small Language Model | Mô hình ngôn ngữ nhỏ (khoảng `0,5–3` tỷ tham số) |
| **UIT-VSFC** | Vietnamese Students' Feedback Corpus | Bộ dữ liệu chuẩn phân loại cảm xúc phản hồi sinh viên tiếng Việt |
| **VRAM** | Video Random Access Memory | Bộ nhớ đồ họa chuyên dụng của GPU |

# DANH MỤC THUẬT NGỮ

| Thuật ngữ | Tiếng Anh | Viết tắt | Giải thích trong đồ án |
| :--- | :--- | :---: | :--- |
| Mô hình ngôn ngữ nhỏ | Small Language Model | SLM | Mô hình Transformer decoder-only cỡ `0,5–3` tỷ tham số (họ `Qwen2.5-Instruct`) có thể tinh chỉnh cục bộ trên GPU phổ thông. |
| Tinh chỉnh tham số hiệu quả | Parameter-Efficient Fine-Tuning | PEFT | Họ kỹ thuật đóng băng phần lớn trọng số nền và chỉ cập nhật một tập nhỏ tham số thích nghi (`< 1%`). |
| Thích nghi hạng thấp | Low-Rank Adaptation | LoRA | Biểu diễn cập nhật trọng số bằng tích hai ma trận hạng thấp `ΔW = (α/r)BA` gắn lên 7 lớp chiếu Attention và MLP. |
| Lượng tử hóa 4-bit chuẩn | 4-bit NormalFloat | NF4 | Kiểu lượng tử hóa 4-bit phân bố theo phân vị chuẩn tắc `N(0, 1)`, nén trọng số nền 3B xuống `≈ 1,95 GiB` VRAM. |
| Lượng tử hóa kép | Double Quantization | — | Lượng tử hóa lần hai các hằng số tỷ lệ `FP32` sang 8-bit theo khối 256, tiết kiệm thêm `≈ 0,37` bit/tham số. |
| Tính toán hỗn hợp | Mixed-Precision Compute | BF16/FP32 | Giải lượng tử động nền sang `BF16` khi lan truyền, giữ nhánh adapter và trạng thái AdamW ở `FP32`. |
| Mất mát phần trả lời | Completion-only Loss | — | Chỉ tính Cross-Entropy trên các token nhãn đích + `<|im_end|>` (4 token ở Cảm xúc; 3–6 token ở Chủ đề), che tiền tố prompt và PAD bằng `-100`. |
| Đệm động theo lô | Dynamic Padding | — | Đệm chuỗi tới độ dài lớn nhất của từng micro-batch thay vì đệm cố định 256 (giảm `66,27%` PAD lãng phí). |
| Tích lũy gradient chuẩn hóa token | Token-Normalized Grad. Accum. | — | Nhân ngược mất mát từng micro-batch với tỷ trọng `T_m / T_win` cho lô hiệu dụng `2 × 8 = 16`. |
| Lưu điểm kiểm tra kích hoạt | Gradient Checkpointing | — | Tính lại kích hoạt trung gian khi backward thay vì giữ toàn bộ trên VRAM để không vượt 6 GiB. |
| Nhúng vị trí quay | Rotary Position Embedding | RoPE | Phép quay vector truy vấn/khóa theo góc vị trí token để điểm chú ý phụ thuộc khoảng cách tương đối. |
| Chú ý truy vấn nhóm | Grouped-Query Attention | GQA | Chia sẻ chung các đầu KV giữa nhiều đầu Q nhằm giảm mạnh bộ nhớ KV-cache. |
| Chuẩn hóa RMS | Root Mean Square Norm | RMSNorm | Chuẩn hóa vector ẩn theo căn bậc hai trung bình bình phương mà không cần tính kỳ vọng. |
| Học không mẫu / ít mẫu | Zero-shot / Five-shot Prompting | E0 | Suy luận trực tiếp bằng prompt tiếng Việt không cập nhật trọng số (0 ví dụ hoặc 5 ví dụ phân tầng). |
| Khớp nhãn toàn chuỗi | Exact-Match Label Parser | — | Chuẩn hóa `NFC → strip → casefold` và yêu cầu đầu ra khớp toàn chuỗi đúng 1 nhãn hợp lệ (3 nhãn Cảm xúc hoặc 4 nhãn Chủ đề). |
| Trung bình F1 theo lớp | Macro-averaged F1 | Macro-F1 | Trung bình cộng không trọng số của F1 ba lớp; chỉ số đánh giá chính bảo vệ lớp thiểu số Trung tính. |
| Bootstrap ghép cặp | Paired Bootstrap Resampling | — | Lấy mẫu lại 10.000 lần (PCG64 seed 42) trên cùng chỉ số mẫu để tính CI 95% hiệu `Δ` Macro-F1. |
| Kiểm định McNemar hai phía | Exact Two-sided McNemar Test | — | Kiểm định nhị thức chính xác trên hai ô bất đồng đúng/sai giữa hai mô hình trên cùng tập mẫu. |
| Chống rò rỉ dữ liệu | Anti-Leakage Protocol | — | Cách ly tuyệt đối tập Test (`N = 3.166`), chỉ mở duy nhất 1 lần cuối cho mỗi mô hình đã khóa. |
| Mã băm nghiên cứu | Research Hash | SHA-256 | Mã băm 64 ký tự khóa siêu tham số, phiên bản dữ liệu v1 và revision mô hình trước khi chạy GPU. |
| Tràn bộ nhớ hệ thống | CUDA Sysmem Fallback | — | Trình điều khiển Windows đẩy phần VRAM vượt trần 6.141 MiB sang RAM chung, ghi nhận ở phép thử A4. |
| Chuyển nóng đa adapter | Runtime Adapter Switching | — | Dùng `disable_adapter()` và `set_adapter("default" / "topic")` trong `peft` để chạy Base Zero-shot, E1 Cảm xúc và E2 Chủ đề trên cùng 1 nền NF4. |

# CHƯƠNG 1. MỞ ĐẦU

## 1.1. Đặt vấn đề và động lực nghiên cứu

Phân tích văn bản tiếng Việt trên bộ dữ liệu chuẩn `UIT-VSFC` [9] (gồm hai tác vụ **Cảm xúc 3 lớp** và **Chủ đề 4 lớp**) đặt ra đồng thời ba thách thức điển hình: (i) **mất cân bằng lớp cực đoan** (`IR = 12,32×` cho Cảm xúc, lớp `Trung tính` chỉ `4,01%` Train; `IR = 16,43×` cho Chủ đề); (ii) **đặc thù ngôn ngữ thực tế** với nhiều câu góp ý lịch sự mang nhãn `Tiêu cực`, phủ định kép mang nghĩa `Trung tính`, cụm cụt thiếu ngữ cảnh và chuỗi ẩn danh (`wzjwz144`); và (iii) **giới hạn phần cứng phổ thông** tại phòng thí nghiệm hoặc máy cá nhân (GPU `6 GiB` VRAM, RAM `16 GB`).

Sự phát triển của các mô hình ngôn ngữ nhỏ (SLM, `0,5–3` tỷ tham số) dựa trên kiến trúc Transformer [1], tiêu biểu là họ `Qwen2.5-Instruct` [6], mở ra khả năng xử lý thống nhất nhiều tác vụ tiếng Việt mà không cần bộ tách từ rời. Dẫu vậy, tinh chỉnh toàn phần một SLM 3 tỷ tham số ở `BF16` đòi hỏi riêng phần trọng số gần `5,89 GiB`, vượt trần VRAM 6 GiB khi cộng thêm gradient và trạng thái tối ưu hóa AdamW [4]. Kỹ thuật **PEFT** dạng LoRA [2] kết hợp lượng tử hóa 4-bit (**QLoRA** [3]) cho phép đóng băng nền NF4 và chỉ học dưới `1%` tham số adapter `FP32`, giúp triển khai thực nghiệm khoa học đầy đủ ngay trên phần cứng phổ thông.

## 1.2. Mục tiêu và 10 câu hỏi nghiên cứu

Toàn bộ thực nghiệm được tổ chức xung quanh **10 câu hỏi nghiên cứu** bám sát bốn trục từ đối chứng nền đến mở rộng:

- **RQ1 (Hiệu quả thích nghi E1 vs Zero-shot):** Tinh chỉnh QLoRA (`Qwen2.5-3B-Instruct` NF4) cải thiện Macro-F1 và độ chính xác ra sao so với mô hình nền Zero-shot trên cùng prompt?
- **RQ2 (Cải thiện lớp thiểu số Trung tính):** QLoRA khắc phục bài toán mất cân bằng trên lớp `Trung tính` ở mức độ nào (Precision, Recall, F1)?
- **RQ3 (So sánh với học trong ngữ cảnh Five-shot):** QLoRA đánh đổi chất lượng, thông lượng suy luận và bộ nhớ ra sao so với Five-shot?
- **RQ4 (Hiệu quả tham số):** Tỷ lệ tham số cập nhật thực tế và dung lượng adapter cần lưu trữ là bao nhiêu?
- **RQ5 (Chi phí huấn luyện):** Thời gian huấn luyện và mức tiêu thụ tài nguyên thực tế trên GPU `6 GiB` ra sao?
- **RQ6 (Độ ổn định trên GPU `6 GiB`):** Quy trình `2 × 8`, `max_length = 256`, Completion-only Loss và checkpoint nguyên tử có vận hành ổn định không OOM, không NaN qua toàn bộ chu kỳ huấn luyện hay không?
- **RQ7 (Diễn biến qua các epoch):** Chất lượng phân loại biến thiên thế nào qua 3 epoch và tiêu chí chọn ứng viên trên Validation hoạt động ra sao?
- **RQ8 (Đối chiếu encoder chuyên biệt B1 PhoBERT-base):** So với fine-tune toàn phần `vinai/phobert-base` [7] (135M tham số), E1 QLoRA đứng ở đâu về Macro-F1, tốc độ huấn luyện/suy luận, dung lượng lưu trữ và tính tổng quát?
- **RQ9 (Cắt bỏ cấu hình PEFT A0–A4):** Rank `r`, tập module đích (Attention + MLP so với chỉ Attention) và lượng tử hóa NF4 tác động thế nào đến chất lượng, VRAM, dung lượng adapter và tính khả thi phần cứng?
- **RQ10 (Tác động của quy mô mô hình `0.5B / 1.5B / 3B`):** Cùng một kỹ thuật QLoRA mang lại mức cải thiện và đánh đổi chi phí như thế nào khi thay đổi quy mô SLM trong cùng họ `Qwen2.5-Instruct`?

## 1.3. Đối tượng, phạm vi và tiêu chuẩn nghiệm thu kỹ thuật

- **Bộ dữ liệu chuẩn:** `UIT-VSFC` [9] (16.175 phản hồi sinh viên tiếng Việt, giữ nguyên cách chia Train / Validation / Test chính thức).
- **Đối tượng mô hình:** Ba quy mô SLM họ `Qwen2.5-Instruct` (`0.5B`, `1.5B`, `3B`) [6] thích nghi bằng QLoRA NF4, đối chứng với Zero-shot, Five-shot và encoder tiếng Việt `vinai/phobert-base` [7] (135M).
- **Phạm vi phần cứng:** Mọi thực nghiệm chạy ngoại tuyến trên Windows 64-bit với GPU `NVIDIA GeForce RTX 4050 Laptop (6 GiB VRAM)` và `16 GB` RAM.

**Bảng 1.1.** *Các tiêu chuẩn nghiệm thu kỹ thuật và cơ chế kiểm chứng của đồ án.*

| Mã | Tiêu chuẩn nghiệm thu | Yêu cầu định lượng / kỹ thuật | Cơ chế kiểm chứng |
| :---: | --- | --- | --- |
| TC1 | Toàn vẹn & chống rò rỉ dữ liệu | Bảo toàn `data/raw/`; 0 câu giao nhau giữa 3 tập; chỉ mở tập Test đúng 1 lần cho mỗi mô hình đã khóa | SHA-256 + khóa cứng trong script đánh giá Test |
| TC2 | Độ ổn định trên GPU 6 GiB | Huấn luyện trọn 3 epoch (2.142 bước) 0 OOM, 0 NaN/Inf, không rò gradient sang nền NF4, hỗ trợ `--resume` | Khảo sát Bước 13 + kiểm định trạng thái AdamW |
| TC3 | Chặt chẽ thống kê | Mọi so sánh cặp mô hình có CI 95% bootstrap 10.000 lần và McNemar chính xác hai phía | Hàm `paired_comparison` + test tái lập E0 |
| TC4 | Khớp 100% số liệu báo cáo | Không tạo số liệu giả; mọi chỉ số chính khớp tuyệt đối với tệp JSON/CSV trong `reports/data/` | `verify_report_numbers.py` (116/116 chỉ số) |
| TC5 | Kiểm thử tự động & tái lập | Toàn bộ lõi xử lý, huấn luyện E1/E2, đánh giá, phân tích và Demo có bộ unit test CPU chạy ngoại tuyến đạt 100% | 28 module `unittest` (336/336 ca đạt) |
| TC6 | Ứng dụng Demo 2 Adapter thực | Nạp 1 nền NF4 6 GiB + 2 adapter (Cảm xúc & Chủ đề), chuyển nóng trực tiếp so sánh Base vs QLoRA, xuất CSV và chế độ `--mock` | `demo/app.py` + kiểm tra trên GPU & clean clone |

## 1.4. Đóng góp chính và bố cục báo cáo

1. **Quy trình nghiên cứu chặt chẽ, chống rò rỉ và tái lập cao:** Tách hoàn toàn phân tích/tiền xử lý v1 (xác minh SHA-256), khóa giao thức bằng `research_hash`, đánh giá Test duy nhất một lần kèm bootstrap 10.000 lần [15] và McNemar hai phía [14].
2. **Đánh giá toàn diện đa trục và đa tác vụ trên tiếng Việt bản địa:** Bao phủ E0, E1 Cảm xúc (3B), E2 Chủ đề 4 lớp (3B), B1 PhoBERT (3 seed), phân tích lỗi định lượng/định tính 46/46 lỗi Trung tính, cắt bỏ A0–A4 (kèm bằng chứng phần cứng `SYSMEM_FALLBACK`) và khảo sát 3 quy mô `0.5B / 1.5B / 3B`.
3. **Hệ sinh thái kiểm thử & Demo 2 Adapter trên GPU thực tế:** Gói nhẹ `reports/data/` (`< 5 MB`), 2 Best Adapter E1 & E2 kèm SHA-256 (tổng `114,32 MiB` trên 1 nền NF4), 336 ca kiểm thử CPU, 116/116 kiểm chứng số liệu và ứng dụng Web Demo [`demo/app.py`](../demo/app.py).

Báo cáo gồm 5 chương: Mở đầu (Chương 1), Cơ sở lý thuyết và nghiên cứu liên quan (Chương 2), Dữ liệu và phương pháp thực nghiệm (Chương 3), Kết quả thực nghiệm, thảo luận và ứng dụng Demo (Chương 4), và Kết luận cùng hướng phát triển (Chương 5).

# CHƯƠNG 2. CƠ SỞ LÝ THUYẾT VÀ NGHIÊN CỨU LIÊN QUAN

## 2.1. Kiến trúc Transformer Decoder hiện đại trên họ `Qwen2.5-Instruct`

Họ mô hình ngôn ngữ nhỏ `Qwen2.5-Instruct` [6] kế thừa kiến trúc Transformer decoder-only tự hồi quy [1] kết hợp bốn cải tiến trọng tâm:

- **Chú ý truy vấn nhóm (Grouped-Query Attention — GQA):** Thay vì mỗi đầu truy vấn có một cặp khóa–giá trị riêng, GQA chia $n_q$ đầu truy vấn thành $n_{kv}$ nhóm ($n_{kv} \ll n_q$) dùng chung $K, V$:

$$\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^{\top}}{\sqrt{d_h}} + M_{\text{causal}}\right) V, \qquad \text{head}_j = \operatorname{Attention}\!\left(Q_j, K_{\lfloor j / g \rfloor}, V_{\lfloor j / g \rfloor}\right)$$

Trên `Qwen2.5-3B` ($n_q = 16, n_{kv} = 2, d_h = 128$), mỗi nhóm $g = 8$ đầu truy vấn dùng chung 1 đầu KV, giảm KV-cache $8\times$ và thu gọn chiều ra của `k_proj`, `v_proj` xuống $256$.

- **Chuẩn hóa tiền lớp RMSNorm, khối SwiGLU và nhúng vị trí quay RoPE [5]:**

$$\operatorname{RMSNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}} \odot \boldsymbol{\gamma}, \qquad \operatorname{FFN}_{\text{SwiGLU}}(\mathbf{x}) = \left(\operatorname{SiLU}(\mathbf{x} W_{\text{gate}}) \odot (\mathbf{x} W_{\text{up}})\right) W_{\text{down}}$$

## 2.2. Tinh chỉnh tham số hiệu quả (PEFT), LoRA và QLoRA

**LoRA (Hu et al., 2022 [2])** đóng băng trọng số nền $W_0 \in \mathbb{R}^{d \times k}$ và biểu diễn phần cập nhật hạng thấp qua $A \in \mathbb{R}^{r \times k}$ (Kaiming uniform) và $B \in \mathbb{R}^{d \times r}$ (khởi tạo bằng $0$):

$$W = W_0 + \frac{\alpha}{r} B A, \qquad N_{\text{LoRA}} = L \sum_{m \in \mathcal{M}} r \cdot (\text{in}_m + \text{out}_m)$$

**QLoRA (Dettmers et al., 2023 [3])** kết hợp ba kỹ thuật để huấn luyện trên GPU bộ nhớ nhỏ: (1) lượng tử hóa **NF4 4-bit** theo 16 mức phân vị chuẩn tắc $\mathcal{N}(0, 1)$ trên từng khối 64 trọng số; (2) **Double Quantization** nén hằng số tỷ lệ từ 32-bit xuống 8-bit (tiết kiệm `~0,37` bit/tham số); và (3) giải lượng tử động sang `BF16` khi lan truyền:

$$Y^{\text{BF16}} = X^{\text{BF16}} \cdot \operatorname{dequant}_{\text{NF4}\to\text{BF16}}\!\left(c_1^{\text{FP32}}, c_2^{\text{8-bit}}, W_0^{\text{NF4}}\right)^{\top} + \frac{\alpha}{r} X^{\text{BF16}} A^{\top} B^{\top}$$

**Bảng 2.1.** *Ước tính lý thuyết bộ nhớ tĩnh của `Qwen2.5-3B-Instruct` trên GPU 6 GiB.*

| Phương pháp tinh chỉnh | Trọng số nền | Adapter + Grad | AdamW ($m_t, v_t$) | Tổng tĩnh lý thuyết | Khả thi trên 6 GiB |
| --- | ---: | ---: | ---: | ---: | --- |
| Full Fine-Tuning (BF16 + FP32 states) | 5.886 MiB | 17.658 MiB | 23.544 MiB | ~47,1 GiB | Không khả thi (vượt ~8×) |
| LoRA BF16 không NF4 (`r=8`, 7 mod — A4) | 5.886 MiB | 114 MiB | 114 MiB | ~6,11 GiB (+ kích hoạt) | Tràn RAM (`SYSMEM_FALLBACK`) |
| **QLoRA NF4 4-bit (`r=8`, 7 mod — E1)** | **~1.950 MiB** | **114 MiB** | **114 MiB** | **~2,18 GiB (+ kích hoạt)** | **Khả thi ổn định (0 OOM)** |

## 2.3. Tối ưu hóa AdamW, lịch Cosine Warmup và Completion-only Loss

Các tham số LoRA `FP32` được cập nhật bằng **AdamW** [4] ($\beta_1 = 0{,}9, \beta_2 = 0{,}999, \epsilon = 10^{-8}, \lambda = 0{,}0$, cắt chuẩn gradient $\|\mathbf{g}\|_2 \le 1{,}0$) theo lịch Cosine Decay với Warmup tuyến tính $W = 65$ bước trên tổng $T = 2.142$ bước. Khác với Full-sequence Loss (nơi `94,2%` token là đề bài và câu đầu vào), **Completion-only Loss** che toàn bộ tiền tố và đệm bằng `-100`, chỉ giám sát đúng `4` token mục tiêu (3 token tên lớp + `<|im_end|>`) và chuẩn hóa theo tổng số token giám sát trong cửa sổ tích lũy $G = 8$:

$$\mathcal{L}_{\text{window}}(\theta) = -\frac{1}{\sum_{m=1}^{G} T_m} \sum_{m=1}^{G} \sum_{(i, t) \in \Omega_m} \log P_{\theta}\!\left(x_{i, t} \mid x_{i, <t}\right)$$

## 2.4. Phân rã tham số LoRA theo quy mô Qwen2.5 và đối chứng Encoder

**Bảng 2.2.** *Phân rã kích thước ma trận và số tham số LoRA theo 7 lớp chiếu (`r = 8`) cho họ `Qwen2.5-Instruct`.*

| Nhóm / Quy mô | Thành phần / Lớp chiếu | Kích thước (`in × out`) | `in + out` | Tỷ trọng | LoRA / block | Tổng LoRA | Tổng logic (% train) |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: |
| Attention (3B) | `q_proj`, `o_proj` (mỗi lớp) | `2.048 × 2.048` | 4.096 | 7,88% × 2 | 32.768 × 2 | — | — |
| Attention (3B) | `k_proj`, `v_proj` (mỗi lớp) | `2.048 × 256` | 2.304 | 4,43% × 2 | 18.432 × 2 | — | — |
| *Tổng 4 Attention* | `q, k, v, o` (`A3`) | — | **12.800** | **24,63%** | **102.400** | **3.686.400** | `0,1193%` (chỉ Attn) |
| MLP SwiGLU (3B) | `gate_proj`, `up_proj`, `down_proj` | `2.048 × 11.008` *(×2)* & `11.008 × 2.048` | 13.056 × 3 | 25,12% × 3 | 104.448 × 3 | — | — |
| *Tổng 3 MLP* | `gate, up, down` | — | **39.168** | **75,37%** | **313.344** | **11.280.384** | — |
| **Qwen2.5-3B (E1)** | `L=36`, `H=2.048`, `I=11.008` | `252` `Linear4bit` (`504` tensor) | **51.968** | **100,00%** | **415.744** | **14.966.784** | **3.100.905.472 (0,4827%)** |
| **Qwen2.5-1.5B (S1)** | `L=28`, `H=1.536`, `I=8.960` | `196` `Linear4bit` (`392` tensor) | 41.216 | 100,00% | 329.728 | **9.232.384** | **1.552.946.688 (0,5945%)** |
| **Qwen2.5-0.5B (S2)** | `L=24`, `H=896`, `I=4.864` | `168` `Linear4bit` (`336` tensor) | 22.912 | 100,00% | 183.296 | **4.399.104** | **498.431.872 (0,8826%)** |

Bên cạnh 3 quy mô decoder-only cùng tokenizer SHA-256, nghiên cứu đối chứng trực tiếp với encoder đơn ngữ tiếng Việt **PhoBERT-base** [7] (135M tham số, tách từ `underthesea`) và tham chiếu y văn đa ngôn ngữ **XLM-R** [8].

![Hình 2.1. Kiến trúc QLoRA NF4 4-bit trên 7 lớp chiếu Qwen2.5-3B và chuyển nóng 2 Adapter E1/E2](../figures/40_qlora_architecture_and_demo_switch.png)

## 2.5. Chỉ số đánh giá mất cân bằng, kiểm định ghép cặp và nghiên cứu liên quan

Do lớp `Trung tính` chỉ chiếm `~4%–5%`, nghiên cứu lấy **Macro-F1** ($\frac{1}{3}\sum_{c=0}^{2} F_1^{(c)}$) làm chỉ số chính, theo dõi thêm Accuracy, Weighted-F1, P/R/F1 từng lớp và ma trận nhầm lẫn `3 × 4` (giữ nguyên mẫu sai định dạng `-1` trong mẫu số). Mọi so sánh cặp mô hình `(B − A)` đều sử dụng **bootstrap ghép cặp `10.000` lần** [15] (`PCG64`, seed `42`, CI 95% tuyến tính) kết hợp **kiểm định McNemar chính xác hai phía** [14] trên số cặp bất đồng $(n_{01}, n_{10})$.

**Bảng 2.3.** *Tổng hợp các kết quả đã công bố trên bộ dữ liệu UIT-VSFC Sentiment.*

| Công trình & Nguồn | Mô hình trên UIT-VSFC Sentiment | Chỉ số báo cáo gốc | Macro-F1 (%) | Ghi chú đối chiếu |
| --- | --- | --- | ---: | --- |
| Nguyen et al. (KSE 2018) [9]; Luu et al. (2020) [11] | Maximum Entropy *(baseline gốc)* | Micro-F1: `87,94%` *(chủ đề: `84,03%`)* | `68,47` | Minh họa khoảng cách `~19,5` điểm giữa Micro-F1 và Macro-F1. |
| Nguyen et al. (2019, NICS 2018) [10] | Bi-LSTM | F1 tổng thể: `92,0%` *(chủ đề: `89,6%`)* | — | Vượt baseline Maximum Entropy gốc (`87,94%`). |
| Doan & Luu (IALP 2022, Bảng VII) [12] | Text-CNN / Text-CNN + VnEmoLex | Acc `87,40%` / `89,12%`; W-F1 `86,11%` / `88,37%` | `67,31` / `69,74` | Cùng bộ Test chuẩn UIT-VSFC. |
| Doan & Luu (IALP 2022, Bảng VII) [12] | XLM-R / XLM-R + VnEmoLex | Acc `94,13%` / `94,25%`; W-F1 `93,74%` / `93,97%` | `83,09` / `83,40` | Xác nhận chênh lệch `~10,6` điểm giữa Weighted-F1 và Macro-F1. |
| Nguyen et al. (2026, *BamiBERT*) [13] | PhoBERT-base / XLM-R / ViSoBERT | *(chuẩn hóa đánh giá theo Macro-F1)* | `83,27` / `82,20` / `81,49` | Khớp chặt với thực đo 3 seed của B1 (`83,11% ± 1,39%`). |

# CHƯƠNG 3. DỮ LIỆU VÀ PHƯƠNG PHÁP THỰC NGHIỆM

Toàn bộ phân tích khám phá và tiền xử lý được thực hiện ngoại tuyến trong [Notebook 01](../notebooks/01_uit_vsfc_analysis.ipynb) và [Notebook 02](../notebooks/02_uit_vsfc_preprocessing.ipynb), bảo toàn nguyên vẹn dữ liệu gốc trong `data/raw/`.

## 3.1. Nguồn dữ liệu, phiên bản và phân bố lớp

Nguồn dữ liệu chính thức là `uitnlp/vietnamese_students_feedback` (revision `2d76906157232f87e9883fa37ebfc91ffdee1f83`; SHA-256 tập Test: `74a223204066690a2d6b6c3dac85178e8acc43b0a7f2b11e25e52d5837911e78`). Quy ước nhãn giữ thống nhất: **`0 = Tiêu cực`**, **`1 = Trung tính`**, **`2 = Tích cực`**.

**Bảng 3.1.** *Thống kê quy mô và phân bố lớp trên ba tập dữ liệu UIT-VSFC.*

| Tập dữ liệu | Tổng mẫu gốc | Sau tiền xử lý v1 | `0 — Tiêu cực` | `1 — Trung tính` | `2 — Tích cực` | IR | Vai trò |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Train** | 11.426 | **11.424** | 5.324 (46,60%) | 458 (4,01%) | 5.642 (49,39%) | 12,32 | Phân tích, huấn luyện |
| **Validation** | 1.583 | **1.583** | 705 (44,54%) | 73 (4,61%) | 805 (50,85%) | 11,03 | Chọn cấu hình & phân tích lỗi |
| **Test** | 3.166 | **3.166** | 1.409 (44,50%) | 167 (5,27%) | 1.590 (50,22%) | 9,52 | Đánh giá cuối 1 lần/mô hình |
| **Tổng cộng** | **16.175** | **16.173** | **7.438** | **698** | **8.037** | — | *(2 mẫu mâu thuẫn tách riêng)* |

![Hình 3.1. Phân bố cảm xúc trên tập Train UIT-VSFC](../figures/01_sentiment_distribution.png)

![Hình 3.2. So sánh phân bố nhãn giữa Train và Validation](../figures/02_train_validation_distribution.png)

## 3.2. Phân tích độ dài văn bản, phân vị và chuỗi token Qwen2.5

**Bảng 3.2.** *Thống kê phân vị độ dài ký tự, đơn vị tách khoảng trắng và token `Qwen2Tokenizer` trên Train.*

| Đơn vị đo (Train) | TB | Độ lệch | Min | Q1 | P50 | Q3 | P90 | P95 | P99 | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ký tự (phản hồi gốc) | 59,08 | 43,09 | 4 | 31 | 47 | 73 | 110 | 141 | 218,75 | 660 |
| Đơn vị tách khoảng trắng | 14,31 | 10,09 | 2 | 8 | 11 | 17 | 26 | 33 | 52,00 | 159 |
| Token Qwen2.5 (chỉ câu gốc) | 16,28 | 10,97 | 2 | 9 | 13 | 20 | 29 | 37 | 56,75 | 176 |
| Token Qwen2.5 (chuỗi suy luận) | 81,35 | — | — | — | 78 | — | — | 102 | 122,00 | 241 |
| **Token Qwen2.5 (chuỗi huấn luyện)** | **86,35** | — | — | — | **83** | — | — | **107** | **127,00** | **246** |

**Bảng 3.3.** *Độ bao phủ và tỷ lệ đệm cố định theo giới hạn `max_length` trên chuỗi huấn luyện Train (11.426 mẫu).*

| Giới hạn `max_length` | Bao phủ (%) | Số mẫu vượt | Tổng token bị cắt | Đệm cố định (%) | Đánh giá |
| ---: | ---: | ---: | ---: | ---: | --- |
| 64 | 0,0000% | 11.426 | 255.389 | 0,00% | Không khả dụng |
| 96 | 87,1871% | 1.464 | 18.463 | 11,73% | Cắt nhiều mẫu |
| 128 | 99,0985% | 103 | 1.716 | 32,66% | Cắt 90 mẫu Tiêu cực |
| 160 | 99,8950% | 12 | 261 | 46,04% | Cắt 12 câu dài nhất |
| 192 | 99,9825% | 2 | 67 | 55,03% | Dự phòng VRAM |
| **256 (Đã chọn)** | **100,0000%** | **0** | **0** | **66,27%** | **Bao phủ 100%, dùng đệm động** |
| 384 / 512 | 100,0000% | 0 | 0 | 77,51% / 83,13% | Lãng phí đệm |

![Hình 3.3. Biểu đồ tần suất độ dài văn bản trên tập Train](../figures/03_text_length_histogram.png)

![Hình 3.4. Biểu đồ hộp độ dài văn bản và ngoại lệ theo IQR](../figures/04_text_length_boxplot.png)

![Hình 3.5. Phân bố số lượng token phản hồi theo bộ tách từ Qwen2Tokenizer](../figures/05_token_length_distribution.png)

![Hình 3.6. Đường phân phối tích lũy độ bao phủ token phản hồi](../figures/06_token_length_coverage.png)

![Hình 3.7. So sánh độ dài ba dạng chuỗi Qwen2.5](../figures/07_sequence_length_comparison.png)

![Hình 3.8. Phân tích ngưỡng max_length và tỷ lệ đệm cố định](../figures/08_max_length_analysis.png)

![Hình 3.9. Hiệu quả đệm động so với đệm cố định theo cỡ lô](../figures/12_dynamic_padding_efficiency.png)

## 3.3. Kiểm tra rò rỉ dữ liệu và xử lý mâu thuẫn nhãn (tiền xử lý v1)

Không có câu trùng nguyên văn hay sau chuẩn hóa `normalize_for_audit` giữa bất kỳ cặp tập nào (TF-IDF n-gram ký tự 3–5 ghi nhận `138` cặp cosine `≥ 0,90`, `9` cặp `≥ 0,95`, `0` cặp `≥ 0,98`; giữ nguyên cách chia chính thức). Trong Train phát hiện đúng `1` nhóm trùng mâu thuẫn nhãn là chỉ số **`11293`** (`Tích cực`) và **`11417`** (`Tiêu cực`, `0,0175%` Train), tách nguyên nhóm sang `train_conflicts.parquet` còn lại **`11.424`** mẫu sạch (`dataset_fingerprint = dcb0ab218b0778dd2f5e6f80329ebd74f384da0c1711e42f799f861d3c34ac25`).

![Hình 3.10. Số cặp phản hồi gần trùng giữa các tập theo ngưỡng Cosine TF-IDF](../figures/10_near_duplicate_similarity.png)

## 3.4. Quy trình tổng thể, thiết kế Prompt (Zero-shot, Five-shot) và khảo sát GPU 6 GiB

![Hình 3.11. Sơ đồ quy trình nghiên cứu tổng thể chống rò rỉ dữ liệu Vietnamese-SLM-PEFT](../figures/39_research_pipeline_architecture.png)

**Bảng 3.4.** *Năm ví dụ minh họa cố định của đối chứng E0 Five-shot trích từ tập Train v1 (`seed = 42`).*

| Vị trí | Index Train | Nhãn đích | Nội dung phản hồi (`normalize_for_model`) |
| :---: | ---: | --- | --- |
| 1 | 11194 | 0 — Tiêu cực | `cho chép bài quá nhiều .` |
| 2 | 4614 | 2 — Tích cực | `thầy dạy khá chi tiết và giải bài tập nhiều .` |
| 3 | 373 | 1 — Trung tính | `làm bài tập .` |
| 4 | 1916 | 0 — Tiêu cực | `cần cho sinh viên làm bài tập nhiều hơn .` |
| 5 | 4122 | 2 — Tích cực | `nhiệt tình , luôn đảm bảo giờ giấc sinh hoạt ở lớp .` |

**Bảng 3.5.** *Kết quả khảo sát khả thi phần cứng QLoRA trên RTX 4050 Laptop 6 GiB (Bước 13.9).*

| Kịch bản | Lô (Micro) | Chiều rộng | Token thực / PAD | Giây bước 2 / 3 | Mẫu/s | Đỉnh Alloc (MiB) | Đỉnh Res (MiB) | CUDA trống (MiB) |
| :---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| A | 1 | 83 | 83 / 0 | 0,707 / 0,665 | 1,458 | 3.520,68 | 3.664 | 1.380 |
| B | 1 | 128 | 128 / 0 | 0,716 / 0,700 | 1,413 | 3.606,84 | 3.732 | 1.310 |
| C | 1 | 184 | 184 / 0 | 0,722 / 0,708 | 1,399 | 3.722,17 | 4.056 | 986 |
| D | 1 | 246 | 246 / 0 | 0,704 / 0,707 | 1,417 | 3.847,05 | 4.056 | 986 |
| E | 2 | 128 | 256 / 0 | 0,687 / 0,705 | 2,874 | 3.867,78 | 4.056 | 988 |
| **F (Lô 2 dài nhất)** | **2** | **246** | **451 / 41** | **1,062 / 1,055** | **1,889** | **4.346,55** | **4.624** | **420** |
| G | 4 | 128 | 512 / 0 | 1,097 / 1,089 | 3,659 | 4.386,04 | 4.946 | **98** |
| H | 4 | 246 | — | Bỏ qua | — | — | — | Rủi ro OOM |

Từ Bảng 3.5 và 10 bước tích lũy liên tiếp S (`micro_batch = 2 × 8`, reserved phẳng `4.284 MiB`, `758 MiB` trống, nhiệt đỉnh `63,60 °C`, 0 OOM), nhóm chốt cấu hình **`2 × 8`**, `max_length = 256` và đệm động.

## 3.5. Cấu hình thực nghiệm và Thuật toán huấn luyện QLoRA

**Bảng 3.6.** *Tổng hợp cấu hình các nhóm thực nghiệm E0, E1, E2, B1, A0–A4 và quy mô mô hình.*

| Nhóm thực nghiệm | Mô hình & Revision | Kỹ thuật thích nghi | Cấu hình chính | Dữ liệu đánh giá |
| --- | --- | --- | --- | --- |
| **E0 Zero / Five-shot** | `Qwen2.5-3B-Instruct` (`aa8e7253`) | Không huấn luyện (NF4 4-bit, BF16) | Zero-shot (`max_in=256`); Five-shot (5 ví dụ seed 42, `max_in=576`) | Validation (cả hai); Test 1 lần (ZS) |
| **E1 Cảm xúc (3B)** | `Qwen2.5-3B-Instruct` (`aa8e7253`) | QLoRA NF4 + BF16 + LoRA `FP32` | `r=8, α=16, dropout=0,05`, 7 module, `lr=1e-4` cosine warmup 3% (`65 / 2.142`), lô `2×8`, 3 epoch, seed 42, 3 lớp cảm xúc | Validation (3 ep) → Test 1 lần |
| **E2 Chủ đề (3B)** | `Qwen2.5-3B-Instruct` (`aa8e7253`) | Cùng nền NF4 & siêu tham số E1 | `r=8, α=16`, 7 module (`57,16 MiB`), `lr=1e-4` cosine, lô `2×8`, 3 epoch, seed 42, 4 lớp chủ đề (`max_len=256`) | Validation (3 ep) → Test 1 lần |
| **B1 PhoBERT-base** | `vinai/phobert-base` (`ce23bbd9`) | Fine-tune toàn phần 135M (`100%`) | `underthesea==9.6.0`, `max_len=256`, `lr=2e-5` linear warmup 6% (`215 / 3.570`), lô `16`, 5 epoch, **3 seed** (`42, 43, 44`) | Validation → Test 1 lần/seed |
| **Ablation A0–A3** | `Qwen2.5-3B-Instruct` (`aa8e7253`) | QLoRA NF4, dừng ở `step 714` (Ep 1) | A0 (tái lập E1), A1 (`r=4`), A2 (`r=16`), A3 (4 Attn); giữ lịch LR `W=65, T=2.142` | **Chỉ Validation** (không chạm Test) |
| **Probe A4** | `Qwen2.5-3B-Instruct` (`aa8e7253`) | LoRA BF16 **không NF4** (`r=8`) | Tiến trình cô lập, timeout 180s, 1 micro-batch forward + backward | **Chỉ đo phần cứng** |
| **Quy mô 1.5B / 0.5B** | `Qwen2.5-1.5B` (`989aa798`), `0.5B` (`7ae55760`) | Giữ nguyên 100% giao thức E0/E1 | Tokenizer trùng 100% SHA-256 với 3B; `r=8, α=16`, 7 mod, `lr=1e-4`, `2×8`, 3 ep, seed 42 | Validation → Test 1 lần/mô hình |

**Thuật toán 3.1.** *Vòng lặp huấn luyện QLoRA Completion-only Loss tích lũy gradient `2 × 8` và checkpoint nguyên tử trên GPU `6 GiB` ([`src/training/loop.py`](../src/training/loop.py)).*

```text
Đầu vào: Tập Train v1 D_tr (11.424 mẫu), cấu hình khóa C (research_hash), nền NF4 đóng băng W_0,
         nhánh LoRA FP32 θ = {(A_i, B_i)}, AdamW (lr_max = 1e-4, wd = 0), lịch Cosine (W = 65, T = 2.142).
Đầu ra:  3 adapter ứng viên cuối epoch (step 714, 1428, 2142) và nhật ký checkpoint SHA-256.

1:  Khóa seed RNG = 42; xác minh SHA-256 tập v1 và chữ ký tham số θ.
2:  Khởi tạo EpochSampler(seed = 42) -> ghi permutation_sha256 đầu mỗi epoch.
3:  Với mỗi epoch e ∈ {0, 1, 2} thực hiện:
4:      Chia hoán vị D_tr thành 714 cửa sổ, mỗi cửa sổ gồm G = 8 micro-batch (2 mẫu/lô).
5:      Với mỗi cửa sổ B = {b_1, ..., b_G} thực hiện:
6:          Kiểm định nhãn Completion-only Loss (4 token nhãn + EOS, còn lại = -100) và đếm T_win = sum(T_m).
7:          Với mỗi m = 1..G: đệm động phải <= 256, tính L_m dưới autocast(BF16), kiểm tra hữu hạn,
            lan truyền ngược có trọng số token (L_m * T_m / T_win).backward().
8:          Xác minh 0 gradient rò sang nền W_0; cắt chuẩn gradient ||g||_2 <= 1,0.
9:          Cập nhật AdamW(θ); kiểm tra θ và (m_t, v_t) hữu hạn; cập nhật Cosine LR; zero_grad(set_to_none=True).
10:         Nếu global_step % 119 == 0: lưu checkpoint nguyên tử (adapter + AdamW + RNG + SHA-256).
11:     Tính Validation Loss (1.583 mẫu) và xuất adapter ứng viên cuối epoch e + 1.
```

# CHƯƠNG 4. KẾT QUẢ THỰC NGHIỆM, THẢO LUẬN VÀ ỨNG DỤNG DEMO

Mọi số liệu trong chương này đều đọc trực tiếp từ [`reports/data/`](data/) và được kiểm chứng tự động `116/116` chỉ số bằng [`scripts/verify_report_numbers.py`](../scripts/verify_report_numbers.py).

## 4.1. Môi trường thực nghiệm và cấu hình phần cứng

**Bảng 4.1.** *Thông số phần cứng, phần mềm và thư viện thực nghiệm.*

| Thành phần | Phiên bản / Thông số đã kiểm tra |
| --- | --- |
| Hệ điều hành & Python | Windows 64-bit, Python `3.12.10` (`.venv`), `PYTHONHASHSEED=42` |
| GPU & Driver | NVIDIA GeForce RTX 4050 Laptop GPU (`6.141 MiB` VRAM, compute capability `8.9`, BF16 phần cứng), Driver `621.47`, RAM `16 GB` |
| Khung học sâu & PEFT | `torch 2.10.0+cu128` (CUDA 12.8), `transformers 5.27.1`, `peft 0.22.0`, `accelerate 1.16.0`, `bitsandbytes 0.51.0`, `trl 1.20.0` |
| Dữ liệu & Kiểm định | `datasets 5.2.0`, `pandas 3.1.2`, `numpy 2.5.5`, `scikit-learn 1.10.0`, `scipy 1.18.1`, `pyarrow 26.0.1`, `matplotlib 3.11.2`, `underthesea 9.6.0` (chỉ riêng B1 tại [`requirements-b1.txt`](../requirements-b1.txt)) |

## 4.2. Diễn biến huấn luyện và kết quả trên tập Validation (`N = 1.583`)

![Hình 4.1. Đường cong Completion-only Loss và lịch Cosine Learning Rate của E1 QLoRA](../figures/24_e1_training_loss_and_lr.png)

![Hình 4.2. Phân bố nhãn tham chiếu và nhãn dự đoán của E0 Zero-shot trên Validation](../figures/14_e0_zero_shot_label_distribution.png)

![Hình 4.3. Đối chiếu các chỉ số tổng thể giữa E0 Zero-shot và E0 Five-shot trên Validation](../figures/20_e0_zero_vs_few_shot_metrics.png)

**Bảng 4.2.** *Kết quả tổng hợp trên tập UIT-VSFC Validation (`N = 1.583`).*

| Phương pháp | Macro-F1 (%) | Δ vs Base ZS 3B | Accuracy (%) | Weighted-F1 (%) | F1 Tiêu cực (%) | F1 Trung tính (%) | F1 Tích cực (%) | Invalid | Mẫu/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base Zero-shot (3B)** | 70,80 (70,7954) | 0,00 | 82,63 | 82,47 | 82,07 | 44,00 | 86,31 | 0 | 12,84 |
| **Base Five-shot (3B)** | 70,95 (70,9506) | +0,16 | 83,77 | 85,88 | 84,55 | 36,81 | 91,49 | 0 | 5,79 |
| **E1 QLoRA 3B (Ep 1 · 714)** | 84,31 (84,3052) | +13,51 | 94,88 | 94,66 | 96,05 | 60,32 | 96,55 | 0 | 8,11 |
| **E1 QLoRA 3B (Ep 2 · 1428)** | 85,87 (85,8697) | +15,07 | 94,69 | 94,58 | 95,85 | 65,67 | 96,09 | 0 | — |
| **E1 QLoRA 3B (Best · Ep 3)** | **86,26 (86,2613)** | **+15,47** | **95,26** | **95,15** | **96,34** | **65,67** | **96,77** | **0** | **8,16** |
| **B1 PhoBERT-base (Seed 42)** | 87,16 (87,1624) | +16,37 | 95,26 | 95,11 | 96,21 | 68,75 | 96,53 | 0 | — |
| *B1 PhoBERT-base (3 seed)* | *86,46 ± 0,61* | — | *95,28 ± 0,04* | *95,09 ± 0,05* | — | *66,47 ± 1,99* | — | *0* | — |
| **Qwen2.5-1.5B Base ZS** | 61,81 (61,8111) | −8,98 | 76,75 | 80,32 | 78,24 | 18,58 | 88,61 | 1 | 19,24 |
| **Qwen2.5-1.5B QLoRA (Ep 3)** | **86,07 (86,0727)** | **+15,28** | 95,01 | 94,86 | 96,02 | 65,65 | 96,55 | 0 | 11,33 |
| **Qwen2.5-0.5B Base ZS** | 24,84 (24,8443) | −45,95 | 34,05 | 30,68 | 68,24 | 6,29 | 0,00 | 233 | 12,98 |
| **Qwen2.5-0.5B QLoRA (Ep 3)** | **84,35 (84,3507)** | **+13,56** | 94,38 | 94,28 | 95,80 | 61,31 | 95,94 | 0 | 14,31 |

**Bảng 4.3.** *Chi tiết Precision, Recall và F1 từng lớp (%) trên Validation (`N = 1.583`).*

| Mô hình (Validation) | P Neg | R Neg | F1 Neg | P Neu | R Neu | F1 Neu | P Pos | R Pos | F1 Pos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Zero-shot (3B) | 93,64 | 73,05 | 82,07 | 42,86 | 45,21 | 44,00 | 79,50 | 94,41 | 86,31 |
| Base Five-shot (3B) | 96,37 | 75,32 | 84,55 | 24,65 | 72,60 | 36,81 | 90,82 | 92,17 | 91,49 |
| **E1 QLoRA (3B · Best)** | **95,66** | **97,02** | **96,34** | **72,13** | **60,27** | **65,67** | **96,65** | **96,89** | **96,77** |
| B1 PhoBERT-base (Seed 42) | 95,40 | 97,02 | 96,20 | 80,00 | 60,27 | 68,75 | 96,18 | 96,89 | 96,53 |
| Qwen2.5-1.5B QLoRA (Ep 3) | 95,80 | 97,02 | 96,41 | 74,14 | 58,90 | 65,65 | 95,81 | 96,52 | 96,16 |
| Qwen2.5-0.5B QLoRA (Ep 3) | 94,61 | 97,02 | 95,80 | 65,62 | 57,53 | 61,31 | 96,48 | 95,40 | 95,94 |

- **Base Five-shot − Base Zero-shot:** `Δ = +0,1551`, CI 95% `[−2,8909; +3,3827]`, McNemar `p = 0,17052` (`86 / 68`, ròng `+18`).
- **E1 QLoRA (3B) − Base Zero-shot:** `Δ = +15,4659`, CI 95% `[+12,0926; +18,9660]`, McNemar `p = 6,20e-46` (`216 / 16`, ròng `+200`).
- **E1 QLoRA (3B) − Base Five-shot:** `Δ = +15,3107`, CI 95% `[+11,9972; +18,5666]`, McNemar `p = 1,09e-37` (`205 / 23`, ròng `+182`), sinh nhanh hơn `+40,8%` (`8,16` vs `5,79` mẫu/giây).

![Hình 4.4. Diễn biến 3 ứng viên cuối epoch của E1 trên Validation](../figures/25_e1_epoch_candidates_progression.png)

![Hình 4.5. So sánh chỉ số tổng thể E1 QLoRA và E0 trên Validation](../figures/26_e1_vs_e0_overall_metrics.png)

![Hình 4.6. So sánh F1 theo từng lớp cảm xúc giữa E0 và E1 trên Validation](../figures/28_e1_vs_e0_class_f1.png)

![Hình 4.7. Chuyển dịch đúng/sai ghép cặp và tốc độ suy luận giữa E0 và E1 trên Validation](../figures/29_e1_vs_e0_error_transition_and_efficiency.png)

![Hình 4.8. Ma trận nhầm lẫn E1 QLoRA trên Validation](../figures/27_e1_confusion_matrix.png)

## 4.3. Đánh giá cuối cùng trên tập Test (`N = 3.166`) và đối chiếu B1 PhoBERT

**Bảng 4.4.** *Đánh giá cuối cùng trên tập UIT-VSFC Test (`N = 3.166`, một lần duy nhất mỗi mô hình).*

| Phương pháp | Macro-F1 (%) | Δ vs Base ZS 3B | Accuracy (%) | Weighted-F1 (%) | F1 Neg (%) | F1 Neu (%) | F1 Pos (%) | Invalid | Mẫu/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base Zero-shot (3B)** | 69,32 (69,3203) | 0,00 | 81,90 | 81,74 | 81,72 | 40,12 | 86,12 | 0 | 13,56 |
| **E1 QLoRA (3B · Best)** | **84,06 (84,0559)** | **+14,74** | **94,13** | **93,92** | **95,89** | **60,61** | **95,67** | **0** | **7,97** |
| **B1 PhoBERT (Seed 42 · chính)** | **84,53 (84,5317)** | **+15,21** | **94,35** | **94,10** | **95,86** | **61,81** | **95,93** | **0** | **1.482,59** |
| *B1 PhoBERT (3 seed · bổ sung)* | *83,11 ± 1,39* | — | *94,09 ± 0,27* | *93,77 ± 0,36* | — | *57,78 ± 3,88* | — | *0* | — |
| **Qwen2.5-1.5B Base ZS** | 61,51 (61,5108) | −7,81 | 75,14 | 78,35 | 76,78 | 21,18 | 86,58 | 1 | 19,54 |
| **Qwen2.5-1.5B QLoRA (Best)** | **83,52 (83,5248)** | **+14,20** | 93,87 | 93,66 | 95,43 | 59,46 | 95,69 | 0 | 11,48 |
| **Qwen2.5-0.5B Base ZS** | 24,92 (24,9239) | −44,40 | 34,24 | 30,90 | 68,72 | 6,05 | 0,00 | 502 | 12,74 |
| **Qwen2.5-0.5B QLoRA (Best)** | **83,66 (83,6587)** | **+14,34** | 93,65 | 93,45 | 95,12 | 60,40 | 95,45 | 0 | 14,94 |

**Bảng 4.5.** *Chi tiết Precision, Recall và F1 từng lớp (%) trên Test (`N = 3.166`).*

| Mô hình (Test) | P Neg | R Neg | F1 Neg | P Neu | R Neu | F1 Neu | P Pos | R Pos | F1 Pos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Zero-shot (3B) | 92,31 | 73,31 | 81,72 | 39,53 | 40,72 | 40,12 | 79,57 | 93,84 | 86,12 |
| **E1 QLoRA (3B · Best)** | **94,99** | **96,81** | **95,89** | **69,23** | **53,89** | **60,61** | **95,38** | **95,97** | **95,67** |
| B1 PhoBERT-base (Seed 42) | 94,80 | 96,95 | 95,86 | 73,55 | 53,29 | 61,81 | 95,51 | 96,35 | 95,93 |
| Qwen2.5-1.5B QLoRA (Best) | 94,39 | 96,66 | 95,51 | 68,22 | 52,69 | 59,46 | 95,48 | 95,72 | 95,60 |
| Qwen2.5-0.5B QLoRA (Best) | 93,98 | 96,38 | 95,16 | 68,70 | 53,89 | 60,40 | 95,41 | 95,41 | 95,41 |

**Bảng 4.6.** *Tổng hợp kiểm định ghép cặp trên Test (`N = 3.166`, bootstrap 10.000 lần seed 42, McNemar hai phía).*

| Cặp so sánh (`B − A`) | Δ Macro-F1 (điểm) | CI 95% Bootstrap | Cải thiện / Giảm (Ròng) | McNemar `p` | Ý nghĩa thống kê |
| --- | ---: | :---: | :---: | ---: | --- |
| **E1-3B − Base ZS 3B** | **+14,7355** | `[+12,1440; +17,3495]` | 434 / 47 (+387) | `1,56e-79` | Có (CI > 0) |
| **B1 PhoBERT (s42) − Base ZS 3B** | **+15,2114** | `[+12,4328; +17,9545]` | 451 / 57 (+394) | `4,41e-77` | Có (CI > 0) |
| **E1-3B − B1 PhoBERT (s42)** | **−0,4758** | `[−2,3507; +1,3866]` | 38 / 45 (−7) | `0,51041` | **Không** (tương đương) |
| **E1-1.5B − Base ZS 1.5B** | **+22,0140** | `[+19,2895; +24,6240]` | 645 / 52 (+593) | `4,11e-131` | Có (CI > 0) |
| **E1-1.5B − E1-3B** | −0,5311 | `[−2,0864; +1,0392]` | 30 / 38 (−8) | `0,39613` | **Không** (CI chứa 0) |
| **E1-0.5B − Base ZS 0.5B** | **+58,7348** | `[+56,0918; +61,2548]` | 1.932 / 51 (+1.881) | `0` | Có (CI > 0) |
| **E1-0.5B − E1-3B** | −0,3971 | `[−2,2389; +1,4663]` | 40 / 55 (−15) | `0,15052` | **Không** (CI chứa 0) |

![Hình 4.9. So sánh chỉ số đánh giá chính giữa Base Zero-shot và E1 QLoRA trên Test](../figures/30_test_zero_shot_vs_e1_metrics.png)

![Hình 4.10. Ma trận nhầm lẫn Base Zero-shot vs E1 QLoRA trên Test](../figures/31_test_confusion_matrices.png)

![Hình 4.11. Đối chiếu kết quả Test giữa Base Zero-shot, B1 PhoBERT và E1 QLoRA](../figures/32_b1_phobert_vs_e1_test_comparison.png)

![Hình 4.12. Ma trận nhầm lẫn B1 và so sánh tốc độ suy luận](../figures/33_b1_phobert_confusion_and_efficiency.png)

## 4.4. Phân tích lỗi định lượng và định tính chuyên sâu (Bước 18)

Chi tiết đầy đủ tại [reports/18_error_analysis.md](18_error_analysis.md).

**Bảng 4.7.** *Ma trận chuyển dịch ghép cặp `Base Zero-shot → E1 QLoRA` theo từng lớp trên Validation và Test.*

| Tập | Lớp thật (Support) | Đúng→Đúng | Sai→Đúng | Đúng→Sai | Sai→Sai | Tăng ròng | R Base (%) | R E1 (%) | Δ Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Val | 0 — Tiêu cực (705) | 506 | **178** | 9 | 12 | **+169** | 73,05 | 97,02 | **+23,97** |
| Val | 1 — Trung tính (73) | 30 | **14** | 3 | 26 | **+11** | 45,21 | 60,27 | **+15,07** |
| Val | 2 — Tích cực (805) | 756 | **24** | 4 | 21 | **+20** | 94,41 | 96,89 | **+2,48** |
| **Val** | **Tổng cộng (1.583)** | **1.292** | **216** | **16** | **59** | **+200** | **82,63** | **95,26** | **+12,63** |
| Test | 0 — Tiêu cực (1.409) | 1.023 | **341** | 10 | 35 | **+331** | 73,31 | 96,81 | **+23,49** |
| Test | 1 — Trung tính (167) | 55 | **35** | 13 | 64 | **+22** | 40,72 | 53,89 | **+13,17** |
| Test | 2 — Tích cực (1.590) | 1.468 | **58** | 24 | 40 | **+34** | 93,84 | 95,97 | **+2,14** |
| **Test** | **Tổng cộng (3.166)** | **2.546** | **434** | **47** | **139** | **+387** | **81,90** | **94,13** | **+12,22** |

**Bảng 4.8.** *Phân tích tỷ lệ lỗi và F1 Trung tính theo 4 chủ đề (`topic` 0–3) trên Validation và Test.*

| Tập | Chủ đề (`topic`) | Số mẫu (`0/1/2`) | Lỗi Base (%) | Lỗi E1 (%) | F1 TT Base | F1 TT E1 | TP/FP/FN TT | Macro-F1 E1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| Val | 0 — Giảng viên | 1.151 (405/32/714) | 13,21% | 4,34% | 18,75% | **42,31%** | 11/9/21 | 78,56% |
| Val | 1 — Chương trình ĐT | 267 (196/14/57) | 30,71% | 5,99% | 43,75% | **72,00%** | 9/2/5 | 86,14% |
| Val | 2 — Cơ sở vật chất | 70 (69/1/0) | 35,71% | **0,00%** | 40,00% | **100,00%** | 1/0/0 | 100,00%\* |
| Val | 3 — Khác | 95 (35/26/34) | 16,84% | 9,47% | 77,55% | **83,64%** | 23/6/3 | 90,11% |
| Test | 0 — Giảng viên | 2.290 (791/74/1425) | 11,83% | 4,50% | 38,71% | **54,40%** | 34/17/40 | 82,49% |
| Test | 1 — Chương trình ĐT | 572 (416/47/109) | 36,89% | 10,14% | 37,84% | **50,00%** | 20/13/27 | 76,17% |
| Test | 2 — Cơ sở vật chất | 145 (138/2/5) | 29,66% | **2,07%** | 57,14% | **50,00%** | 1/1/1 | 76,43% |
| Test | 3 — Khác | 159 (64/44/51) | 30,19% | 13,84% | 45,45% | **79,55%** | 35/9/9 | 85,64% |

**Bảng 4.9.** *Phân tích tỷ lệ lỗi theo 4 khoảng độ dài `input_tokens` trên Validation và Test.*

| Tập | Khoảng `input_tokens` | Số mẫu (%) | Lỗi Base (%) | Lỗi E1 (%) | Support TT | F1 TT Base | F1 TT E1 | Macro-F1 E1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Val | `<=75` | 571 (36,07%) | 13,13% | 4,90% | 48 | 54,37% | 74,73% | 89,44% |
| Val | `76-82` | 548 (34,62%) | 17,15% | 5,29% | 13 | 13,79% | 41,67% | 77,71% |
| Val | `83-95` | 337 (21,29%) | 19,58% | 4,15% | 8 | 33,33% | 46,15% | 79,92% |
| **Val** | **`>=96`** | **127 (8,02%)** | **31,50%** | **3,15%** | **4** | **33,33%** | **66,67%** | **86,66%** |
| Test | `<=75` | 1.122 (35,44%) | 14,44% | 6,24% | 93 | 53,73% | 71,82% | 87,72% |
| Test | `76-82` | 1.052 (33,23%) | 18,63% | 6,37% | 45 | 23,40% | 48,65% | 79,63% |
| Test | `83-95` | 707 (22,33%) | 20,23% | 5,66% | 25 | 16,22% | 33,33% | 75,00% |
| **Test** | **`>=96`** | **285 (9,00%)** | **25,26%** | **3,16%** | **4** | **0,00%** | **33,33%** | **75,20%** |

![Hình 4.13. Phân tích lỗi theo chủ đề Topic 0–3](../figures/34_error_by_topic.png)

![Hình 4.14. Phân tích lỗi theo độ dài chuỗi token đầu vào](../figures/34_error_by_token_length.png)

**Bảng 4.10.** *Phân bố 6 nhóm nguyên nhân định tính `(a)–(f)` trên 100% (`46/46`) lỗi Trung tính của E1 trên Validation.*

| Mã | Nhóm nguyên nhân định tính | FN (`n=29`) | Tỷ lệ FN | FP (`n=17`) | Tỷ lệ FP | Tổng (`n=46`) | Tỷ lệ tổng |
| :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| (a) | Câu có cả khen và chê pha trộn | 3 | 10,34% | 1 | 5,88% | 4 | 8,70% |
| (b) | Mô tả sự kiện nhưng có từ/bối cảnh cảm xúc | 8 | 27,59% | 5 | 29,41% | **13** | **28,26%** |
| (c) | Đề xuất / góp ý trung lập | 3 | 10,34% | 0 | 0,00% | 3 | 6,52% |
| (d) | Ranh giới nhãn gốc có thể chưa nhất quán | **9** | **31,03%** | 1 | 5,88% | **10** | **21,74%** |
| (e) | Viết tắt / sai dấu / chuỗi ẩn danh hoặc mã hóa | 2 | 6,90% | 4 | 23,53% | 6 | 13,04% |
| (f) | Thiếu ngữ cảnh, cụm cụt, bẫy phủ định ngắn | 4 | 13,79% | **6** | **35,29%** | **10** | **21,74%** |
| | **Tổng cộng** | **29** | **100,00%** | **17** | **100,00%** | **46** | **100,00%** |

**Bảng 4.11.** *Ví dụ phản hồi tiếng Việt thực tế từ tập Validation v1 minh họa 6 nhóm lỗi Trung tính và cơ chế cải thiện / suy giảm của E1.*

| Index | Nhóm | Thật / ZS / E1 | Câu phản hồi gốc (Validation v1) | Phân tích cơ chế mô hình |
| ---: | :---: | :---: | --- | --- |
| 726 | Lỗi (a) | TT / Pos / Pos | *“thầy dạy đủ để thi .”* | Ranh giới khen nhẹ – bình thường; cả Base và E1 nghiêng Tích cực. |
| 154 | Lỗi (b) | TT / TT / Neg | *“theo như danh sách phòng đào tạo đưa xuống , lớp học có gần 140 sinh viên đăng kí .”* | Tường thuật sĩ số lớp đông gợi bối cảnh phàn nàn trong Train. |
| 532 | Lỗi (c) | TT / Pos / Neg | *“mở rộng hệ thống bài giảng .”* | Đề xuất trung lập bị ảnh hưởng bởi thiên lệch câu góp ý → Tiêu cực. |
| 610 | Lỗi (d) | TT / Neg / Neg | *“môn học rất khó hiểu .”* | Sắc thái tiêu cực trực tiếp; cả ZS, 5S và E1 đồng thuận Tiêu cực. |
| 941 | Lỗi (e) | Pos / Neg / TT | *“nói chung again 10 fraction 10 .”* | Chuỗi mã hóa điểm số `10 fraction 10` (10/10) gây nhiễu ngữ nghĩa. |
| 855 | Lỗi (f) | TT / TT / Pos | *“nhanh .”* | Từ đơn cụt tách khỏi ngữ cảnh gốc; E1 đẩy sang Tích cực. |
| 33 | **Sửa đúng** | Neg / Pos / **Neg** | *“mong thầy dạy tận tâm hơn !”* | Góp ý lịch sự chứa từ *“tận tâm”*: ZS/5S bị đánh lừa, E1 sửa đúng. |
| 18 | **Sửa đúng** | TT / Pos / **TT** | *“em không có bất cứ một lời phê bình nào .”* | Phủ định kép mang nghĩa Trung tính; E1 phân biệt đúng khỏi khen. |
| 124 | **Sửa đúng** | Pos / Neg / **Pos** | *“khi nào sinh viên chưa hiểu đều giảng nhiệt tình .”* | Câu khen có từ phủ định *“chưa hiểu”*: ZS bị bẫy, E1 sửa đúng. |
| 856 | Suy giảm | Neg / Neg / Pos | *“thầy dạy thiếu nhiệt tình .”* | Đảo cực tính `0→2` do E1 bám quá mạnh vào từ khóa *“nhiệt tình”*. |
| 179 | Suy giảm | Pos / Pos / Neg | *“có thể tổ chức các buổi seminar nhằm kích thích sinh viên tìm hiểu thêm...”* | Mặt trái thiên lệch câu đề xuất: kéo câu góp ý xây dựng Pos về Neg. |

## 4.5. Nghiên cứu cắt bỏ QLoRA A0–A4 (Validation, 1 epoch = 714 bước)

Toàn bộ biến thể A0–A3 đều vượt kiểm định `permutation_sha256` Epoch 1 khớp 100% E1 (`e64265a36591...`) và không chạm tập Test ([19_peft_ablation_results.md](19_peft_ablation_results.md)).

**Bảng 4.12.** *Kết quả nghiên cứu cắt bỏ QLoRA A0–A4 trên Validation (1 epoch = 714 bước).*

| Biến thể | `r / α` | Target modules | Tham số trainable (%) | Macro-F1 (%) | F1 Neu (%) | Δ vs E1 Ep1 (CI 95%) | McNemar `p` | Adapter | Thời gian / VRAM res |
| --- | :---: | --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **E1 Ep 1** | `8/16` | 7 (Attn + MLP) | 14.966.784 (0,48%) | 84,31 (84,3052) | 60,32 | Mốc gốc | — | 57,16 MiB | 54,98p / 5.176 MiB |
| **A0** *(tái lập)* | `8/16` | 7 (Attn + MLP) | 14.966.784 (0,48%) | **84,31 (84,3052)** | 60,32 | `0,00` (`ε_repro = 0`) | 1,00 | 57,16 MiB | 61,20p / 4.648 MiB |
| **A1** *(rank nhỏ)* | `4/8` | 7 (Attn + MLP) | 7.483.392 (0,24%) | 83,79 (83,7908) | 58,82 | `−0,51` `[−2,27; +0,99]` | 1,00 | 28,61 MiB | 60,66p / 5.206 MiB |
| **A2** *(rank lớn)* | `16/32` | 7 (Attn + MLP) | 29.933.568 (0,96%) | 85,45 (85,4485) | 63,25 | `+1,14` `[−0,71; +3,02]` | 0,167 | 114,25 MiB | 60,50p / 5.598 MiB |
| **A3** *(chỉ Attn)* | `8/16` | 4 (`q, k, v, o`) | 3.686.400 (0,12%) | 83,12 (83,1239) | 56,90 | `−1,18` `[−3,44; +0,84]` | 1,00 | 14,10 MiB | 47,84p / 5.144 MiB |
| **A4** *(BF16)* | `8/16` | 7 (không NF4) | 14.966.784 | *(probe phần cứng)* | — | **`SYSMEM_FALLBACK`** (`6.438 > 6.141 MiB`, RAM giảm `1,235 GiB`) | — | — | — |

**Bảng 4.13.** *Nhật ký tài nguyên từng chặng của phép thử phần cứng A4 (LoRA BF16 không NF4, micro-batch `[2, 84]`, RTX 4050 6.141 MiB).*

| Giai đoạn đo (A4 BF16) | CUDA Alloc | CUDA Peak Res | CUDA Trống | NVML Used / Free | RAM Trống | Process RSS | Nhiệt GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Trước khi nạp mô hình | 0,00 MiB | 0,0 MiB | 5.080,0 MiB | 73 / 5.848 MiB | 6,410 GiB | 848,11 MiB | 39,81 °C |
| 2. Sau nạp nền BF16 (5,37s) | 5.904,96 MiB | 5.942,0 MiB | **0,0 MiB** | 5.907 / 14 MiB | 6,317 GiB | 960,71 MiB | 41,74 °C |
| 3. Sau gắn LoRA FP32 | 5.962,06 MiB | 6.000,0 MiB | **0,0 MiB** | 5.903 / 18 MiB | 6,194 GiB | 1.107,18 MiB | 41,91 °C |
| **4. Sau 1 bước F+B (4,42s)** | **6.038,72 MiB** | **6.438,0 MiB** | **0,0 MiB** | **5.913 / 8 MiB** | **5,175 GiB** | **2.148,77 MiB** | **44,26 °C** |

![Hình 4.15. Nghiên cứu cắt bỏ A0–A3: Macro-F1 theo số tham số trainable và chi phí](../figures/35_ablation_macro_f1_vs_params.png)

![Hình 4.16. So sánh F1 từng lớp giữa các biến thể cắt bỏ](../figures/36_ablation_class_f1.png)

## 4.6. Khảo sát quy mô mô hình `Qwen2.5-0.5B / 1.5B / 3B` và chi phí tài nguyên

**Bảng 4.14.** *Kết quả khảo sát quy mô mô hình `Qwen2.5-0.5B / 1.5B / 3B` trên Validation và Test.*

| Quy mô | Block | Tham số nền | Trainable (%) | Val ZS → QLoRA | Test ZS → QLoRA | Δ Test (CI 95%) | 3 ep (phút) | VRAM alloc / res | Adapter | Test mẫu/s |
| --- | ---: | ---: | ---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| **Qwen2.5-0.5B** | 24 | 494,03M | 4.399.104 (0,88%) | 24,84 → **84,35** | 24,92 → **83,66** | `+58,73` `[+56,09; +61,25]` | 120,28 | 1.942,2 / 4.410,0 | 16,82 MiB | 12,74 → **14,94** |
| **Qwen2.5-1.5B** | 28 | 1.543,71M | 9.232.384 (0,59%) | 61,81 → **86,07** | 61,51 → **83,52** | `+22,01` `[+19,29; +24,62]` | 144,63 | 3.093,3 / 5.556,0 | 35,27 MiB | 19,54 → 11,48 |
| **Qwen2.5-3B** | 36 | 3.085,94M | 14.966.784 (0,48%) | 70,80 → **86,26** | 69,32 → **84,06** | `+14,74` `[+12,14; +17,35]` | 165,28 | 4.403,7 / 5.176,0 | 57,16 MiB | 13,56 → 7,97 |

![Hình 4.17. Macro-F1 theo quy mô mô hình trên Validation và Test](../figures/37_model_scale_macro_f1.png)

![Hình 4.18. Chi phí huấn luyện, VRAM, adapter và thông lượng theo quy mô](../figures/38_model_scale_cost.png)

**Bảng 4.15.** *Tổng hợp chi phí tài nguyên giữa B1 PhoBERT-base và ba quy mô QLoRA trên RTX 4050 6 GiB.*

| Tiêu chí | B1 PhoBERT (s42) | Qwen2.5-0.5B QLoRA | Qwen2.5-1.5B QLoRA | E1 QLoRA (3B) |
| --- | ---: | ---: | ---: | ---: |
| Tổng tham số | 135.000.579 | 498.431.872 | 1.552.946.688 | 3.100.905.472 |
| Tham số huấn luyện (%) | 135.000.579 (100%) | 4.399.104 (0,88%) | 9.232.384 (0,59%) | 14.966.784 (0,48%) |
| Thời gian huấn luyện (1 seed) | **6,53 phút** (5 ep) | 120,28 phút (3 ep) | 144,63 phút (3 ep) | 165,28 phút (3 ep) |
| Đỉnh VRAM huấn luyện (reserved) | **3.106 MiB** | 4.410 MiB | 5.556 MiB | 5.176 MiB |
| Thông lượng suy luận Test (mẫu/s) | **1.482,59** | 14,94 | 11,48 | 7,97 |
| Dung lượng sản phẩm phân phối | 516,95 MiB (full) | **16,82 MiB** (adapter) | 35,27 MiB (adapter) | 57,16 MiB (adapter) |
| Tách từ tiếng Việt ngoài | Bắt buộc (`underthesea`) | Không | Không | Không |

## 4.7. Thực nghiệm E2: Phân loại Chủ đề 4 lớp và lợi thế đa tác vụ PEFT

Song song với bài toán Cảm xúc 3 lớp (E1), đồ án thực nghiệm tác vụ **E2 Chủ đề 4 lớp** trên cùng bộ `UIT-VSFC v1` (`0 = Giảng viên`, `1 = Chương trình đào tạo`, `2 = Cơ sở vật chất`, `3 = Khác`; Train `8.164 / 2.201 / 497 / 562`, `IR = 16,43×`) dùng cùng nền `Qwen2.5-3B-Instruct` NF4 4-bit và cùng siêu tham số QLoRA (`r=8, α=16`, 7 module, `14.966.784` tham số = `0,4827%`, 3 epoch = `2.142` bước, seed `42`). Toàn bộ chuỗi huấn luyện dài nhất `252` token (`100%` bao phủ dưới `max_length = 256`), hoàn tất 3 epoch trong **`188,63` phút** (`0` OOM, `0` NaN, đỉnh VRAM `4.427,6 / 5.372,0 MiB`), xuất adapter FP32 đúng **`57,16 MiB`** ([23_e2_topic_results.md](23_e2_topic_results.md)).

**Bảng 4.16.** *Kết quả phân loại Chủ đề 4 lớp (E2) trên UIT-VSFC Validation (`N = 1.583`) và Test một lần (`N = 3.166`).*

| Tập & Phương pháp (Chủ đề 4 lớp) | Macro-F1 (%) | Accuracy (%) | Weighted-F1 (%) | Min-Class F1 (%) | Invalid | Mẫu/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation · Base Zero-shot Chủ đề | 64,52 (64,5224) | 80,48 | 78,30 | 42,32 | 9 | 10,75 |
| Validation · E2 QLoRA Epoch 1 (step 714) | 79,57 (79,5711) | 88,50 | 87,88 | 62,79 | 0 | 6,41 |
| Validation · E2 QLoRA Epoch 2 (step 1428) | 79,98 (79,9774) | 89,13 | 88,63 | 57,83 | 0 | 6,20 |
| **Validation · E2 QLoRA Epoch 3 (chọn)** | **80,08** (80,0839) | **89,20** | **89,00** | **56,83** | **0** | 6,13 |
| Test · Base Zero-shot Chủ đề (`N = 3.166`) | 64,20 (64,1995) | 80,07 | 78,02 | 42,70 | 23 | 11,09 |
| **Test · E2 Chủ đề QLoRA (Best)** | **79,88** (79,8846) | **89,20** | **89,06** | **55,88** | **0** | 5,73 |

- Trên Validation, E2 tăng **`+15,56` điểm Macro-F1** (`+15,5615`, CI 95% `[+12,12; +19,23]`, McNemar `p = 2,47e-21`). Trên tập Test một lần duy nhất (`N = 3.166`), E2 đạt **`79,88%` Macro-F1** (**`+15,69` điểm**, chính xác `+15,6851`, CI 95% `[+13,15; +18,31]`, cải thiện **`376`** mẫu, suy giảm **`87`** mẫu, tăng ròng `+289` mẫu, McNemar `p = 7,39e-44`, `0` đầu ra không hợp lệ).
- **Chi tiết 4 lớp trên Test:** `Giảng viên` `88,83% → 94,34%` (`+5,51`); `Chương trình đào tạo` `43,61% → 76,07%` (**`+32,46`** điểm); `Cơ sở vật chất` `81,65% → 93,24%` (**`+11,60`** điểm, `138/145` đúng); `Khác` `42,70% → 55,88%` (`+13,18`).
- **Lợi thế lưu trữ đa tác vụ:** Triển khai đồng thời Cảm xúc + Chủ đề bằng tinh chỉnh toàn phần `2 × PhoBERT-base` cần `516,95 × 2 = 1.033,90 MiB` (`≈ 1,01 GiB`, 2 mô hình riêng), trong khi PEFT QLoRA chỉ nạp **1 nền NF4 duy nhất (`≈ 1,95 GiB`)** và chuyển nóng 2 adapter tổng dung lượng chỉ **`114,32 MiB`** (`57,16 × 2`, nhỏ hơn `≈ 9×`).

![Hình 4.19. Kết quả phân loại Chủ đề 4 lớp và ma trận nhầm lẫn trên UIT-VSFC Test (N = 3.166)](../figures/41_e2_topic_metrics_and_cm.png)

## 4.8. Ứng dụng Demo 2 Adapter trên GPU và kiểm thử phần mềm tự động

Ứng dụng Demo [`demo/app.py`](../demo/app.py) sử dụng `tornado` có sẵn trong `.venv`, nạp duy nhất **1 nền `Qwen2.5-3B-Instruct` NF4** cùng lúc **2 adapter QLoRA** (`default` cho Cảm xúc và `topic` cho Chủ đề, tổng `114,32 MiB`) và chuyển nóng bằng `disable_adapter()` / `set_adapter()` qua 3 tab trực quan (Hình 4.20–4.22). Điển hình ở mẫu Validation `#55` (*“nhà trường nên cập nhật visual studio lên phiên bản mới nhất để tụi em thực hành tốt hơn .”*), Base Zero-shot đoán sai cả hai tác vụ (`Tích cực` và `Giảng viên`), còn hai adapter QLoRA trên cùng nền NF4 sửa đúng trọn vẹn cả hai (`Tiêu cực` và `Cơ sở vật chất`). Toàn bộ mã nguồn được bảo vệ bởi **28 module kiểm thử CPU (`336/336` ca đạt 100%)**, bộ kiểm chứng số liệu `116/116` ([`scripts/verify_report_numbers.py`](../scripts/verify_report_numbers.py)) và vận hành độc lập trên bản `git clone` sạch chỉ từ gói nhẹ `reports/data/` (`478 KiB`).

![Hình 4.20. Ứng dụng Demo Tab 1: Phân tích đồng thời Cảm xúc (E1) và Chủ đề (E2) trên 1 nền NF4 GPU RTX 4050](../figures/demo_tab1.png)

![Hình 4.21. Ứng dụng Demo Tab 2: Phân loại hàng loạt 2 tác vụ và xuất tệp CSV](../figures/demo_tab2.png)

![Hình 4.22. Ứng dụng Demo Tab 3: Bảng kết quả thực nghiệm (Cảm xúc + E2 Chủ đề) và 5 biểu đồ từ reports/data/](../figures/demo_tab3.png)

## 4.9. Thảo luận tổng hợp

- **E1 QLoRA vs B1 PhoBERT-base:** Trên Test (`N = 3.166`, seed 42), hiệu `E1 − B1 = −0,48` điểm (`−0,4758`, CI 95% `[−2,3507; +1,3866]`, McNemar `p = 0,51041`) xác nhận hai mô hình tương đương về thống kê. PhoBERT vượt trội về tốc độ huấn luyện (~25×) và suy luận (~186×) cho bài toán phân loại đơn nhiệm cố định, còn E1 QLoRA nhỏ gọn hơn ~9× về dung lượng phân phối (`57,16 MiB` vs `516,95 MiB`), không cần tách từ ngoài và dễ mở rộng đa tác vụ trên cùng một nền NF4 ~2 GiB VRAM.
- **Nút thắt lớp Trung tính:** Chiếm `61,33%` tổng lỗi Validation và `62,90%` Test do mất cân bằng cực đoan (`4,01%`), câu tường thuật có từ cảm xúc (`(b)` `28,26%`), ranh giới nhãn vùng biên (`(d)` `21,74%`), cụm cụt (`(f)` `21,74%`) và chuỗi ẩn danh (`(e)` `13,04%`).
- **Tốc độ suy luận khi gắn adapter:** Gắn adapter rời làm giảm thông lượng `−41,2%` trên 3B (`13,56 → 7,97` mẫu/s) và 1.5B (`19,54 → 11,48` mẫu/s); định hướng khắc phục gồm gộp adapter sau giải lượng tử tạm, dynamic batching hoặc dùng vLLM/SGLang *(chưa đo định lượng trong đồ án)*.
- **Cắt bỏ A0–A4 & Quy mô 0.5B–3B:** Điểm Macro-F1 tăng đơn điệu theo số tham số trainable (`83,12% → 83,79% → 84,31% → 85,45%`) nhưng các CI 95% đều chứa `0`; A4 chứng minh NF4 là điều kiện bắt buộc trên GPU 6 GiB. Khảo sát quy mô chứng minh QLoRA xóa gần hết khoảng cách giữa `0.5B`, `1.5B` và `3B` trên tác vụ đóng (`83,66% / 83,52% / 84,06%` Test, `+58,73 / +22,01 / +14,74` điểm).

# CHƯƠNG 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

## 5.1. Kết luận chung

Đồ án đã trả lời trọn vẹn cả 10 câu hỏi nghiên cứu **RQ1–RQ10** bằng số liệu thực đo ngoại tuyến trên GPU phổ thông 6 GiB (`336/336` ca kiểm thử CPU đạt, `116/116` chỉ số khớp tự động): QLoRA NF4 4-bit nâng Macro-F1 trên Test lên **`84,06%`** (`3B`), **`83,52%`** (`1.5B`) và **`83,66%`** (`0.5B`) ở tác vụ Cảm xúc (ngang hàng thống kê với **B1 PhoBERT-base** `84,53%`, `p = 0,51`), đồng thời đạt **`79,88%`** (`+15,69` điểm so với Base Zero-shot `64,20%`) ở tác vụ **E2 Chủ đề 4 lớp** với tổng dung lượng 2 adapter chỉ **`114,32 MiB`** trên cùng 1 nền NF4 (`0` lỗi định dạng).

**Bảng 5.1.** *Tổng hợp đối chiếu trực tiếp 10 câu hỏi nghiên cứu (`RQ1–RQ10`) và tiêu chuẩn nghiệm thu với kết quả thực đo.*

| Mã | Câu hỏi / Tiêu chí | Kết quả thực đo và bằng chứng định lượng | Đáp ứng |
| :---: | --- | --- | :---: |
| RQ1 | Hiệu quả thích nghi E1 vs Zero-shot | Macro-F1 Test tăng `69,32% → 84,06%` (`+14,74` điểm, CI 95% `[+12,14; +17,35]`, `p = 1,56e-79`, `0` lỗi định dạng). | **Đạt 100%** |
| RQ2 | Cải thiện lớp thiểu số Trung tính | F1 Trung tính tăng `+21,67` điểm trên Val (`44,00% → 65,67%`) và `+20,49` điểm trên Test (`40,12% → 60,61%`). | **Đạt 100%** |
| RQ3 | So sánh với Five-shot | E1 vượt Five-shot `+15,31` điểm Macro-F1 Val (`86,26%` vs `70,95%`), F1 Trung tính `+28,86` điểm, nhanh hơn `+40,8%`. | **Đạt 100%** |
| RQ4 | Hiệu quả tham số & đa adapter | Cập nhật `14.966.784` tham số (`0,4827%`/tác vụ); 2 adapter E1 + E2 (`79,88%` Test, `+15,69` điểm) chỉ tốn `114,32 MiB` trên 1 nền NF4. | **Đạt 100%** |
| RQ5 | Chi phí tài nguyên 6 GiB | 3 epoch tốn `165,28` phút (E1) và `188,63` phút (E2); đỉnh VRAM huấn luyện `≤ 5.372` MiB reserved, `0` OOM. | **Đạt 100%** |
| RQ6 | Ổn định huấn luyện 6 GiB | Lô `2 × 8`, `max_length = 256` (đệm động), Completion-only Loss chạy trọn 2.142 bước `0` OOM, `0` NaN. | **Đạt 100%** |
| RQ7 | Diễn biến qua 3 epoch | Macro-F1 Val tăng đều `84,31% → 85,87% → 86,26%` (E1) và `79,57% → 79,98% → 80,08%` (E2). | **Đạt 100%** |
| RQ8 | Đối chiếu B1 PhoBERT-base | Ngang nhau thống kê trên Test: E1 `84,06%` vs B1 `84,53%` (`Δ = −0,48`, CI 95% `[−2,35; +1,39]`, `p = 0,51`). | **Đạt 100%** |
| RQ9 | Nghiên cứu cắt bỏ A0–A4 | A0 tái lập 100% (`ε_repro = 0`); A1–A3 làm rõ biên đánh đổi VRAM/adapter/F1; A4 chứng minh BF16 bị `SYSMEM_FALLBACK`. | **Đạt 100%** |
| RQ10 | Quy mô SLM 0.5B / 1.5B / 3B | QLoRA nâng cả 3 quy mô lên `83,52%–84,06%` Test (`0.5B` tăng `+58,73` điểm, adapter `16,82 MiB`, `14,94` mẫu/s). | **Đạt 100%** |
| TC1–6 | Nghiệm thu kỹ thuật | 0 rò rỉ dữ liệu, Test mở đúng 1 lần/tác vụ, `336/336` ca `unittest` CPU, `116/116` chỉ số khớp, Demo 2 Adapter & Clean Clone đạt. | **Đạt 6/6** |

## 5.2. Giới hạn trung thực và hướng phát triển

**7 giới hạn trung thực:** (1) 1 seed (`42`) cho các thực nghiệm SLM; (2) mới kiểm chứng trên hai tác vụ phân loại của kho dữ liệu câu ngắn `UIT-VSFC`; (3) 1 cấu hình phần cứng Windows + RTX 4050 6 GiB; (4) nghiên cứu cắt bỏ A0–A3 chạy lát cắt 1 epoch (`714` bước); (5) lớp Trung tính Validation chỉ có `73` mẫu khiến khoảng tin cậy rộng; (6) chênh lệch ngân sách epoch/seed giữa B1 (5 ep × 3 seed) và E1 (3 ep × 1 seed); và (7) gán mã định tính bước 18 chưa đo độ đồng thuận đa người đánh giá.

**4 hướng phát triển:** (1) đánh giá đa seed (`3–5` seed) cho SLM; (2) mở rộng sang **DoRA**, **IA³**, **AdaLoRA**; (3) cải thiện lớp Trung tính bằng Focal Loss / trọng số lớp trên Completion-only Loss; và (4) triển khai thêm các tác vụ sinh và lập luận tiếng Việt (NER, ViNLI, VietNews) trên cùng một bản nền NF4 hoán đổi nhiều adapter nhẹ.

# TÀI LIỆU THAM KHẢO

1. **[1] Vaswani, A., et al. (2017).** *Attention Is All You Need.* NeurIPS 2017, vol. 30, pp. 5998–6008.
2. **[2] Hu, E. J., et al. (2022).** *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022, arXiv:2106.09685.
3. **[3] Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023).** *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS 2023, arXiv:2305.14314.
4. **[4] Loshchilov, I., & Hutter, F. (2019).** *Decoupled Weight Decay Regularization.* ICLR 2019, arXiv:1711.05101.
5. **[5] Su, J., et al. (2024).** *RoFormer: Enhanced Transformer with Rotary Position Embedding.* Neurocomputing, vol. 568, 127063.
6. **[6] Qwen Team / Yang, A., et al. (2024).** *Qwen2.5 Technical Report.* arXiv:2412.15115.
7. **[7] Nguyen, D. Q., & Nguyen, A. T. (2020).** *PhoBERT: Pre-trained language models for Vietnamese.* Findings of EMNLP 2020, pp. 1037–1042.
8. **[8] Conneau, A., et al. (2020).** *Unsupervised Cross-lingual Representation Learning at Scale (XLM-R).* ACL 2020, pp. 8440–8451.
9. **[9] Nguyen, K. V., et al. (2018).** *UIT-VSFC: Vietnamese Students' Feedback Corpus for Sentiment Analysis.* IEEE KSE 2018, pp. 19–24, DOI: `10.1109/KSE.2018.8573337`.
10. **[10] Nguyen, P. X. V., et al. (2019).** *Deep Learning versus Traditional Classifiers on Vietnamese Students' Feedback Corpus.* arXiv:1911.07223.
11. **[11] Luu, S. T., Nguyen, K. V., & Nguyen, N. L.-T. (2020).** *Empirical Study of Text Augmentation on Social Media Text in Vietnamese.* PACLIC 34.
12. **[12] Doan, A. L., & Luu, S. T. (2022).** *Improving Sentiment Analysis By Emotion Lexicon Approach on Vietnamese Texts.* IALP 2022, arXiv:2210.02063.
13. **[13] Nguyen, D. Q., Pham, T., Tran, C., & Nguyen, L. T. (2026).** *BamiBERT: A New BERT-based Language Model for Vietnamese.* arXiv:2607.02259.
14. **[14] McNemar, Q. (1947).** *Note on the sampling error of the difference between correlated proportions or percentages.* Psychometrika, 12(2), pp. 153–157.
15. **[15] Efron, B., & Tibshirani, R. J. (1993).** *An Introduction to the Bootstrap.* Chapman & Hall/CRC.
16. **[16] Nhóm 9 — Hà Văn Cảnh, Hoàng Thế Hiếu, & Nguyễn Tấn Tài (2026).** *Vietnamese-SLM-PEFT: Mã nguồn thực nghiệm, cấu hình khóa, dữ liệu tổng hợp và 2 Best Adapter E1/E2.* GitHub: https://github.com/dtc235200072-ai/Vietnamese-SLM-PEFT

# PHỤ LỤC

## Phụ lục A. Cấu hình khóa và mã băm nghiên cứu (`research_hash`)

| Thực nghiệm | Tệp cấu hình | Mô hình / Revision | `research_hash` (SHA-256) |
| --- | --- | --- | --- |
| **E0 Zero-shot** | [`e0_uit_vsfc_qwen3b_zero_shot_nf4.json`](../configs/experiments/e0_uit_vsfc_qwen3b_zero_shot_nf4.json) | `Qwen/Qwen2.5-3B-Instruct` (`aa8e7253`) | `a84d8f08b43187703b674e5fbf8d9baa5c72df143fb92f1e5d06629264081d7e` |
| **E0 Five-shot** | [`e0_uit_vsfc_qwen3b_few_shot_5_nf4.json`](../configs/experiments/e0_uit_vsfc_qwen3b_few_shot_5_nf4.json) | `Qwen/Qwen2.5-3B-Instruct` (`aa8e7253`) | `90487333b4f5dd65e7556ed618020f0cb48db9944f3862d128f84dd43cf6db10` |
| **E1 3B & A0** | [`e1_uit_vsfc_qwen3b_qlora_nf4.json`](../configs/experiments/e1_uit_vsfc_qwen3b_qlora_nf4.json) | `Qwen/Qwen2.5-3B-Instruct` (`aa8e7253`) | `47e880d682b81b75986bc427db21110c99cfa0b023154be844ccdd19f201812d` |
| **E2 Chủ đề 3B** | [`e2_uit_vsfc_topic_qwen3b_qlora_nf4.json`](../configs/experiments/e2_uit_vsfc_topic_qwen3b_qlora_nf4.json) | `Qwen/Qwen2.5-3B-Instruct` (`aa8e7253`) | `d7d842a3cfba0c30197ea1aa2f487a977c9112fa2fb3869f0acf8eadd3add441` |
| **B1 PhoBERT** | [`b1_uit_vsfc_phobert_base.json`](../configs/experiments/b1_uit_vsfc_phobert_base.json) | `vinai/phobert-base` (`ce23bbd9`) | `8344bb5df8d72fb643afc69ea5d18fd24b66f2692d32438a0b671adebd6ec411` |
| **A1 (`r=4`)** | [`a1_uit_vsfc_qwen3b_qlora_nf4_r4.json`](../configs/experiments/a1_uit_vsfc_qwen3b_qlora_nf4_r4.json) | `Qwen/Qwen2.5-3B-Instruct` (`aa8e7253`) | `e1d3115ad67b13eec4a47e0a9c57e888bed4ceb4010a264db1418809131a3580` |
| **A2 (`r=16`)** | [`a2_uit_vsfc_qwen3b_qlora_nf4_r16.json`](../configs/experiments/a2_uit_vsfc_qwen3b_qlora_nf4_r16.json) | `Qwen/Qwen2.5-3B-Instruct` (`aa8e7253`) | `4d2600e2c37282de4cd3ce9084511dd817ec980a223d6eb4975a6b3bdc592e14` |
| **A3 (4 Attn)** | [`a3_uit_vsfc_qwen3b_qlora_nf4_attn_only.json`](../configs/experiments/a3_uit_vsfc_qwen3b_qlora_nf4_attn_only.json) | `Qwen/Qwen2.5-3B-Instruct` (`aa8e7253`) | `c1cfe26bca49590aeb681d848aeeb16a5c2e5116dca0adda2fff116197a91393` |
| **S1 1.5B** | [`s1_uit_vsfc_qwen1_5b_qlora_nf4.json`](../configs/experiments/s1_uit_vsfc_qwen1_5b_qlora_nf4.json) | `Qwen/Qwen2.5-1.5B-Instruct` (`989aa798`) | `c3749b286afeae3d871ca185cf62268b68a5d772b51235236f803a887a76b3f8` |
| **S2 0.5B** | [`s2_uit_vsfc_qwen0_5b_qlora_nf4.json`](../configs/experiments/s2_uit_vsfc_qwen0_5b_qlora_nf4.json) | `Qwen/Qwen2.5-0.5B-Instruct` (`7ae55760`) | `30163171feab9c48c8c051539dc9b2ec457bcde9849bff07943ad58f3881ba38` |

## Phụ lục B. Cây thư mục, 28 module kiểm thử CPU (336 ca) và trích đoạn mã lõi

| Nhóm chức năng | Các module kiểm thử trong `tests/` | Module | Số ca |
| --- | --- | ---: | ---: |
| Cấu hình, dữ liệu & đệm động | `test_config` (16), `test_processed` (9), `test_collators` (5), `test_reproducibility` (8), `test_resources` (10), `test_experiment` (10) | 6 | 58 |
| Đánh giá, sinh & E0 Zero/Five-shot | `test_classification` (19), `test_generation` (10), `test_e0_zero_shot` (10), `test_e0_few_shot` (16), `test_few_shot_selection` (23), `test_few_shot_prompt` (26), `test_few_shot_analysis` (12), `test_pipeline_integration` (2) | 8 | 118 |
| Lõi huấn luyện E1 & E2 QLoRA | `test_e1_config` (29), `test_e1_model` (42), `test_e1_sampler` (5), `test_e1_training_loop` (27), `test_e1_validation` (9), `test_e1_checkpoint` (4), `test_e1_integration` (3), `test_e2_topic` (6) | 8 | 125 |
| B1 PhoBERT, Lỗi, Ablation & Quy mô | `test_b1_phobert` (4), `test_error_analysis` (5), `test_peft_ablation` (7), `test_model_scale` (6) | 4 | 22 |
| Phân tích, Demo Web & Báo cáo | `test_e1_analysis_and_demo` (8), `test_report_verification` (5) | 2 | 13 |
| **Tổng cộng** | **Chạy ngoại tuyến bằng `unittest discover -s tests`** | **28** | **336** |

**Trích đoạn mã lõi (Completion-only Loss, Bootstrap/McNemar và chuyển nóng 2 adapter):** Xem đầy đủ các trích đoạn tô màu cú pháp tại [`reports/latex/main.tex`](latex/main.tex) và mã nguồn gốc tại [`src/training/loop.py`](../src/training/loop.py), [`scripts/analyze_e1_results.py`](../scripts/analyze_e1_results.py), [`demo/app.py`](../demo/app.py).

## Phụ lục C. Kho mã nguồn, phân phối Best Adapter và hướng dẫn tái lập

- **GitHub:** https://github.com/dtc235200072-ai/Vietnamese-SLM-PEFT
- **Best Adapter E1 Cảm xúc (`v1.0`):** `52,94 MiB`, `archive_sha256 = 5f838acb8254efa9a3942e3b9801160c93c573349df1ea6996442c3935025273` ([`reports/data/adapter_checksums.json`](data/adapter_checksums.json)).
- **Best Adapter E2 Chủ đề:** `e2_qwen3b_topic_best_adapter.zip`, `archive_sha256 = dbb868350e9ad66432fee3c7d2dba293ca0d2fc1b288360b173abf632f865a0e` ([`reports/data/e2_topic_adapter_checksums.json`](data/e2_topic_adapter_checksums.json)).

**Bảng C.1.** *Bảng thao tác kiểm tra vận hành ứng dụng Web Demo 2 Adapter và dấu hiệu xác nhận.*

| Hạng mục kiểm tra | Thao tác thực hiện | Dấu hiệu cần quan sát |
| --- | --- | --- |
| 1. Khởi chạy trên GPU 6 GiB | Chạy `demo/app.py --port 7860` (đã đặt 2 Best Adapter E1 & E2 trong `adapters/`). | Thẻ trạng thái góc phải hiện màu xanh: *1 nền NF4 · 2 Adapter (Cảm xúc + Chủ đề)*. |
| 2. Tab 1 — Mẫu Validation | Chọn *Mẫu 2 (#55)* và nhấn *Phân tích Cảm xúc & Chủ đề*. | Base đoán sai cả hai (`Tích cực` / `Giảng viên`); E1 & E2 sửa đúng trọn vẹn (`Tiêu cực` / `Cơ sở vật chất`) kèm xác suất softmax và độ trễ (ms). |
| 3. Tab 1 — Chuyển nóng Adapter | Nhập câu tiếng Việt tự do mô tả giảng viên, chương trình học hoặc cơ sở vật chất. | Cùng 1 nền NF4, `disable_adapter()`, `set_adapter("default")` và `set_adapter("topic")` trả phân bố độc lập. |
| 4. Tab 2 — Phân loại lô & CSV | Chuyển sang Tab 2, nhấn *Phân loại toàn bộ lô (2 tác vụ)* rồi *Tải kết quả CSV*. | Hiển thị phân bố song song Cảm xúc & Chủ đề, bảng so sánh kèm độ trễ và tải CSV UTF-8 BOM mở chuẩn trên Excel. |
| 5. Tab 3 — Tái lập Clean Clone | Chạy `demo/app.py --mock` trên bản clone sạch không có thư mục `results/`. | Tải đủ hộp thông tin đa adapter, 3 bảng (Val/Test Cảm xúc & E2 Chủ đề) từ `reports/data/` và 5 biểu đồ 300 DPI. |
| 6. Cổng kiểm thử & số liệu | Chạy `unittest discover -s tests` và `scripts/verify_report_numbers.py`. | Đạt 336/336 ca kiểm thử CPU (0 lỗi) và 116/116 chỉ số báo cáo khớp tuyệt đối (0 sai lệch). |

## Phụ lục D. Bảng truy nguồn số liệu báo cáo

| Hạng mục số liệu trong báo cáo | Tệp nguồn trực tiếp trong `reports/data/` |
| --- | --- |
| E0 Zero-shot / Five-shot Validation | [`data/e0_zero_shot_val/metrics.json`](data/e0_zero_shot_val/metrics.json), [`data/e0_five_shot_val/metrics.json`](data/e0_five_shot_val/metrics.json) |
| E1 QLoRA (3B) Validation, Model Card & Adapter | [`data/e1_qlora_3b_val/metrics.json`](data/e1_qlora_3b_val/metrics.json), [`data/e1_model_card.json`](data/e1_model_card.json), [`data/adapter_checksums.json`](data/adapter_checksums.json) |
| Đánh giá Test 3B & B1 PhoBERT | [`data/final_test_3b/test_summary.json`](data/final_test_3b/test_summary.json), [`data/b1_phobert/official_test/b1_test_summary.json`](data/b1_phobert/official_test/b1_test_summary.json) |
| Phân tích lỗi (Bước 18) | [`data/error_analysis/error_analysis_summary.json`](data/error_analysis/error_analysis_summary.json), [`data/error_analysis/val_e1_neutral_errors_cause_summary.csv`](data/error_analysis/val_e1_neutral_errors_cause_summary.csv) |
| Cắt bỏ A0–A4 (Bước 19) | [`data/peft_ablation/ablation_summary.json`](data/peft_ablation/ablation_summary.json), [`data/peft_ablation/a4_bf16_feasibility.json`](data/peft_ablation/a4_bf16_feasibility.json) |
| Khảo sát quy mô 0.5B / 1.5B / 3B (Bước 20) | [`data/model_scale/model_scale_summary.json`](data/model_scale/model_scale_summary.json), [`data/model_scale/1_5b/official_test/test_summary.json`](data/model_scale/1_5b/official_test/test_summary.json), [`data/model_scale/0_5b/official_test/test_summary.json`](data/model_scale/0_5b/official_test/test_summary.json) |
| Thực nghiệm E2 Phân loại Chủ đề 4 lớp | [`data/e2_topic/e2_topic_summary.json`](data/e2_topic/e2_topic_summary.json), [`data/e2_topic/official_test/test_summary.json`](data/e2_topic/official_test/test_summary.json), [`data/e2_topic_adapter_checksums.json`](data/e2_topic_adapter_checksums.json) |
