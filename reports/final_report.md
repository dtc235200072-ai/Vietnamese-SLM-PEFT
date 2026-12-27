# Tối ưu thích nghi các mô hình ngôn ngữ nhỏ bằng kỹ thuật tinh chỉnh tham số hiệu quả cho xử lý ngôn ngữ tiếng Việt

**Báo cáo tổng kết đồ án môn Học máy · Bộ dữ liệu UIT-VSFC · Phần cứng thực nghiệm: NVIDIA GeForce RTX 4050 Laptop GPU (6 GiB VRAM)**

---

## Mục lục

1. [Tóm tắt](#1-tóm-tắt)
2. [Giới thiệu](#2-giới-thiệu)
3. [Cơ sở lý thuyết và nghiên cứu liên quan](#3-cơ-sở-lý-thuyết-và-nghiên-cứu-liên-quan)
4. [Dữ liệu và phân tích khám phá (EDA)](#4-dữ-liệu-và-phân-tích-khám-phá-eda)
5. [Phương pháp và giao thức thực nghiệm](#5-phương-pháp-và-giao-thức-thực-nghiệm)
6. [Kết quả thực nghiệm](#6-kết-quả-thực-nghiệm)
7. [Thảo luận](#7-thảo-luận)
8. [Giới hạn trung thực](#8-giới-hạn-trung-thực)
9. [Kết luận và hướng phát triển](#9-kết-luận-và-hướng-phát-triển)
10. [Phụ lục](#10-phụ-lục)

---

## 1. Tóm tắt

Nghiên cứu khảo sát khả năng thích nghi các mô hình ngôn ngữ nhỏ (SLM) họ `Qwen2.5-Instruct` cho xử lý ngôn ngữ tiếng Việt trên bộ dữ liệu UIT-VSFC (16.175 phản hồi, gồm Cảm xúc 3 lớp `12,32×` và Chủ đề 4 lớp `16,43×`) trên GPU phổ thông 6 GiB VRAM. Sử dụng QLoRA (NF4 4-bit kép, BF16, LoRA `r=8`, `α=16`, 7 lớp chiếu, Completion-only Loss) chỉ cập nhật `14.966.784` tham số (`0,4827%`) mỗi tác vụ: ở **Cảm xúc (E1)**, mô hình nâng Macro-F1 Validation từ `70,80%` (Zero-shot) và `70,95%` (Five-shot) lên **`86,26%`**, đạt **`84,06%`** trên Test (`+14,74` điểm vs `69,32%`, `p = 1,56e-79`, `0` lỗi) và tương đương thống kê với fine-tune toàn phần **B1 PhoBERT-base** (`84,53%`, `p = 0,51`); ở **Chủ đề 4 lớp (E2)**, QLoRA nâng Macro-F1 Test từ `64,20%` lên **`79,88%`** (`+15,69` điểm, `p = 7,39e-44`, Accuracy `89,20%`), chỉ tốn **`114,32 MiB`** cho 2 adapter chia sẻ 1 nền NF4. Nghiên cứu cắt bỏ A0–A4 chứng minh NF4 là điều kiện bắt buộc trên 6 GiB, còn khảo sát quy mô `0.5B / 1.5B / 3B` đưa cả ba lên vùng `83,52%–84,06%` Test với adapter chỉ `16,82–57,16 MiB`.

---

## 2. Giới thiệu

### 2.1. Bài toán và động lực nghiên cứu

Phân loại cảm xúc văn bản tiếng Việt từ phản hồi sinh viên (UIT-VSFC) là bài toán ứng dụng thiết thực giúp cơ sở giáo dục nhận diện kịp thời các vấn đề giảng dạy, chương trình đào tạo và cơ sở vật chất. Tuy nhiên, bài toán đặt ra ba thách thức đồng thời: (i) **mất cân bằng lớp nghiêm trọng** khi lớp `Trung tính` chỉ chiếm `~4%` tập huấn luyện; (ii) **đặc thù ngôn ngữ thực tế** với nhiều câu góp ý lịch sự mang nhãn `Tiêu cực`, phủ định kép, văn phong đời thường và chuỗi ẩn danh; và (iii) **giới hạn phần cứng phổ thông** tại phòng thí nghiệm hoặc máy cá nhân (GPU `6 GiB` VRAM, RAM `16 GB`).

Sự phát triển của các mô hình ngôn ngữ nhỏ (Small Language Models — SLM, khoảng `0,5–3` tỷ tham số) mở ra hướng tiếp cận thống nhất nhiều tác vụ ngôn ngữ bằng giao diện hội thoại mà không cần đường ống tiền xử lý tách từ tiếng Việt riêng biệt. Dẫu vậy, tinh chỉnh toàn phần (Full Fine-Tuning) một SLM 3 tỷ tham số ở `BF16` đòi hỏi riêng phần trọng số gần `5,89 GiB`, vượt trần VRAM của GPU 6 GiB khi cộng thêm gradient và trạng thái tối ưu hóa AdamW. Kỹ thuật **tinh chỉnh tham số hiệu quả (PEFT)** kết hợp lượng tử hóa 4-bit (**QLoRA**) cho phép đóng băng nền NF4 và chỉ học một phần rất nhỏ tham số adapter (`< 1%`), giúp triển khai thực nghiệm khoa học đầy đủ ngay trên phần cứng phổ thông.

### 2.2. Câu hỏi nghiên cứu

Nghiên cứu được tổ chức xung quanh **10 câu hỏi nghiên cứu** bám sát trục thực nghiệm từ đối chứng nền đến mở rộng:

- **RQ1 (Hiệu quả thích nghi E1 vs Zero-shot):** Tinh chỉnh QLoRA (`Qwen2.5-3B-Instruct` NF4) cải thiện Macro-F1 và độ chính xác ra sao so với mô hình nền Zero-shot trên cùng prompt?
- **RQ2 (Cải thiện lớp thiểu số Trung tính):** QLoRA khắc phục bài toán mất cân bằng trên lớp `Trung tính` ở mức độ nào (Precision, Recall, F1)?
- **RQ3 (So sánh với học trong ngữ cảnh Five-shot):** QLoRA đánh đổi chất lượng, thông lượng suy luận và bộ nhớ ra sao so với Five-shot?
- **RQ4 (Hiệu quả tham số):** Tỷ lệ tham số cập nhật thực tế và dung lượng adapter cần lưu trữ là bao nhiêu?
- **RQ5 (Chi phí huấn luyện):** Thời gian huấn luyện và mức tiêu thụ tài nguyên thực tế trên GPU `6 GiB` ra sao?
- **RQ6 (Độ ổn định trên GPU `6 GiB`):** Quy trình `2 × 8`, `max_length = 256`, Completion-only Loss và checkpoint nguyên tử có vận hành ổn định không OOM, không NaN qua toàn bộ chu kỳ huấn luyện hay không?
- **RQ7 (Diễn biến qua các epoch):** Chất lượng phân loại biến thiên thế nào qua 3 epoch và tiêu chí chọn ứng viên trên Validation hoạt động ra sao?
- **RQ8 (Đối chiếu encoder chuyên biệt B1 PhoBERT-base):** So với fine-tune toàn phần một encoder tiếng Việt chuyên dụng (`vinai/phobert-base`, 135M tham số), E1 QLoRA đứng ở đâu về Macro-F1, tốc độ huấn luyện/suy luận, dung lượng lưu trữ và tính tổng quát?
- **RQ9 (Cắt bỏ cấu hình PEFT A0–A4):** Rank `r`, tập module đích (Attention + MLP so với chỉ Attention) và lượng tử hóa NF4 tác động thế nào đến chất lượng, VRAM, dung lượng adapter và tính khả thi phần cứng trên GPU 6 GiB?
- **RQ10 (Tác động của quy mô mô hình `0.5B / 1.5B / 3B`):** Cùng một kỹ thuật QLoRA mang lại mức cải thiện và đánh đổi chi phí như thế nào khi thay đổi quy mô SLM trong cùng họ `Qwen2.5-Instruct`?

### 2.3. Đóng góp chính của đồ án

1. **Quy trình nghiên cứu chặt chẽ, chống rò rỉ dữ liệu và tái lập cao:** Tách hoàn toàn phân tích/tiền xử lý v1 (xác minh SHA-256), khóa giao thức trước mỗi thực nghiệm bằng `research_hash`, chọn cấu hình trên Validation và đánh giá Test **duy nhất một lần** cho mỗi mô hình đã khóa, kết hợp kiểm định ghép cặp bootstrap `10.000` lần và McNemar chính xác hai phía.
2. **Đánh giá toàn diện nhiều trục trên cùng bài toán tiếng Việt:** Bao phủ đầy đủ E0 (Zero-shot, Five-shot), E1 QLoRA (3B), B1 PhoBERT-base (3 seed), phân tích lỗi định lượng và định tính 100% lỗi lớp Trung tính trên Validation, nghiên cứu cắt bỏ A0–A4 (kèm bằng chứng phần cứng `SYSMEM_FALLBACK` cho A4) và khảo sát 3 quy mô mô hình `0.5B / 1.5B / 3B`.
3. **Hệ sinh thái mã nguồn kiểm thử và ứng dụng Demo thực tế:** Đóng gói dữ liệu tổng hợp nhẹ trong [`reports/data/`](data/) (`< 5 MB`), đóng gói adapter kèm SHA-256 và phát triển ứng dụng web trực quan [`demo/app.py`](../demo/app.py) so sánh song song Base Zero-shot và E1 QLoRA trực tiếp trên cùng một nền NF4 6 GiB (có độ tin cậy 3 lớp và độ trễ suy luận theo câu).

---

## 3. Cơ sở lý thuyết và nghiên cứu liên quan

### 3.1. Tinh chỉnh tham số hiệu quả (PEFT), LoRA và QLoRA

Trong tinh chỉnh toàn phần, toàn bộ ma trận trọng số $W_0 \in \mathbb{R}^{d \times k}$ của mô hình ngôn ngữ lớn được cập nhật, kéo theo chi phí lưu trữ bản sao trọng số riêng cho từng tác vụ và bộ nhớ tối ưu hóa AdamW gấp nhiều lần kích thước mô hình. **PEFT (Parameter-Efficient Fine-Tuning)** giải quyết nút thắt này bằng cách đóng băng phần lớn trọng số nền và chỉ học một tập nhỏ tham số thích nghi.

**LoRA (Low-Rank Adaptation; Hu et al., 2021)** giả thuyết rằng phần cập nhật trọng số $\Delta W$ trong quá trình thích nghi tác vụ có hạng nội tại thấp, do đó phân rã:

$$W = W_0 + \Delta W = W_0 + \frac{\alpha}{r} B A, \qquad A \in \mathbb{R}^{r \times k},\; B \in \mathbb{R}^{d \times r},\; r \ll \min(d, k)$$

trong đó $W_0$ bị đóng băng, ma trận $A$ khởi tạo ngẫu nhiên (Kaiming uniform) và $B$ khởi tạo bằng $0$ để tại bước đầu $\Delta W = 0$. Tổng số tham số huấn luyện cho mỗi lớp chiếu chỉ còn $r(d + k)$, độc lập với độ sâu đường truyền suy luận nếu adapter được gộp về sau, hoặc có thể bật/tắt linh hoạt bằng cơ chế adapter rời khi phục vụ đa tác vụ.

**QLoRA (Dettmers et al., 2023)** mở rộng LoRA bằng ba kỹ thuật trọng tâm để huấn luyện mô hình lớn trên GPU bộ nhớ hạn chế mà vẫn bảo toàn chất lượng xấp xỉ 16-bit:

1. **Kiểu dữ liệu NF4 (4-bit NormalFloat):** Kiểu lượng tử hóa tối ưu theo lý thuyết thông tin cho các trọng số mạng nơ-ron tuân theo phân bố chuẩn chuẩn hóa, sử dụng các mức lượng tử có xác suất bằng nhau thay vì chia đều tuyến tính.
2. **Lượng tử hóa kép (Double Quantization):** Lượng tử hóa tiếp các hằng số chia tỷ lệ (quantization constants) của khối lượng tử hóa từ 32-bit xuống 8-bit, giảm thêm khoảng `~0,37` bit/tham số bộ nhớ phụ trợ.
3. **Tính toán chính xác hỗn hợp với BF16 và trạng thái tối ưu hóa quản lý bộ nhớ:** Trọng số nền lưu ở 4-bit NF4 và chỉ giải lượng tử động sang `BF16` trong phép nhân ma trận forward/backward, trong khi gradient chỉ đi qua các nhánh LoRA `FP32` nhỏ gọn.

### 3.2. Mô hình nền Qwen2.5-Instruct và đối chứng Encoder tiếng Việt

- **Qwen2.5-Instruct (Qwen Team / Yang et al., 2024):** Họ mô hình Transformer decoder-only hỗ trợ đa ngôn ngữ mạnh (gồm tiếng Việt), sử dụng cơ chế chú ý truy vấn nhóm (GQA), chuẩn hóa RMSNorm, hàm kích hoạt SwiGLU và nhúng vị trí quay (RoPE). Điểm thuận lợi đặc biệt cho nghiên cứu quy mô là các phiên bản `Qwen2.5-0.5B-Instruct` (`24` block), `Qwen2.5-1.5B-Instruct` (`28` block) và `Qwen2.5-3B-Instruct` (`36` block) dùng chung chính xác cùng một bộ tách từ `Qwen2Tokenizer` (`151.665` mục) và cùng `chat_template`, cho phép cô lập biến số quy mô mô hình.
- **PhoBERT (Nguyen & Nguyen, Findings of EMNLP 2020):** Mô hình encoder đơn ngữ tiếng Việt dựa trên kiến trúc RoBERTa (`vinai/phobert-base`, ~`135` triệu tham số), được tiền huấn luyện trên kho ngữ liệu tiếng Việt quy mô lớn đã tách từ cấp âm tiết sang cấp từ ghép bằng dấu gạch dưới (ví dụ `giảng_viên`, `nhiệt_tình`). PhoBERT là mốc đối chứng mạnh, nhanh và phổ biến cho phân loại văn bản tiếng Việt.
- **XLM-RoBERTa / XLM-R (Conneau et al., ACL 2020):** Mô hình encoder đa ngôn ngữ tiền huấn luyện trên 100 ngôn ngữ (bao gồm tiếng Việt) bằng SentencePiece không cần tách từ; thường được xem là một đối chứng đa ngôn ngữ tiêu chuẩn bên cạnh PhoBERT trong các nghiên cứu NLP tiếng Việt.

### 3.3. Bộ dữ liệu UIT-VSFC và các kết quả đã công bố

Bộ dữ liệu **UIT-VSFC (Vietnamese Students' Feedback Corpus)** do Nguyen và cộng sự công bố tại hội nghị IEEE KSE 2018 (DOI: `10.1109/KSE.2018.8573337`, tr. 19–24) gồm `16.175` câu phản hồi sinh viên được gán nhãn thủ công theo 3 mức cảm xúc (`Tiêu cực`, `Trung tính`, `Tích cực`) và 4 chủ đề (`Giảng viên`, `Chương trình đào tạo`, `Cơ sở vật chất`, `Khác`).

Trong y văn, nhiều nghiên cứu đã đánh giá các nhóm mô hình từ học máy truyền thống, mạng học sâu tuần tự đến mô hình ngôn ngữ tiền huấn luyện trên tập Test chuẩn (`3.166` mẫu) của UIT-VSFC. Khi đối chiếu kết quả giữa các công trình, cần **phân biệt chặt chẽ giữa Micro-F1 / Weighted-F1 / Accuracy với Macro-F1**: do lớp `Trung tính` chỉ chiếm `~4%–5%`, Macro-F1 thường thấp hơn Weighted-F1 hoặc Micro-F1 khoảng `10–20` điểm phần trăm. Bảng dưới đây tổng hợp các mốc tiêu biểu đã công bố kèm đúng loại chỉ số của từng nguồn:

| Công trình & Nguồn | Mô hình trên UIT-VSFC Sentiment | Chỉ số báo cáo gốc | Macro-F1 (%) | Ghi chú đối chiếu |
| --- | --- | --- | ---: | --- |
| Nguyen et al. (KSE 2018); làm rõ chỉ số tại Luu et al. (PACLIC 2020) | Maximum Entropy *(baseline gốc)* | Micro-F1: `87,94%` *(chủ đề: `84,03%`)* | `68,47` | Minh họa khoảng cách `~19,5` điểm giữa Micro-F1 và Macro-F1. |
| Nguyen et al. (2019, `arXiv:1911.07223` / NICS 2018) | Bi-LSTM | F1 tổng thể: `92,0%` *(chủ đề: `89,6%`)* | — | Vượt baseline Maximum Entropy gốc (`87,94%`). |
| Doan & Luu (IALP 2022, `arXiv:2210.02063`, Bảng VII) | Text-CNN / Text-CNN + VnEmoLex | Acc `87,40%` / `89,12%`; Weighted-F1 `86,11%` / `88,37%` | `67,31` / `69,74` | Cùng bộ Test chuẩn UIT-VSFC. |
| Doan & Luu (IALP 2022, `arXiv:2210.02063`, Bảng VII) | XLM-R / XLM-R + VnEmoLex | Acc `94,13%` / `94,25%`; Weighted-F1 `93,74%` / `93,97%` | `83,09` / `83,40` | Xác nhận chênh lệch `~10,6` điểm giữa Weighted-F1 và Macro-F1. |
| Nguyen et al. (2026, `arXiv:2607.02259`, *BamiBERT*) | PhoBERT-base / XLM-R-base / ViSoBERT | *(chuẩn hóa đánh giá theo Macro-F1)* | `83,27` / `82,20` / `81,49` | Mốc PhoBERT-base `83,27%` tương khớp chặt với thực đo 3 seed của B1 trong đồ án (`83,11% ± 1,39%`). |

*(Lưu ý: các số liệu trong bảng trên được dẫn để định vị bối cảnh học thuật, không dùng thay thế cho phép đo đối chứng trực tiếp trên cùng điều kiện dữ liệu v1 và phần cứng ở Mục 6; riêng đối chứng trực tiếp với **B1 PhoBERT-base** do chính đồ án tự huấn luyện và đánh giá trên cùng quy trình.)*

---

## 4. Dữ liệu và phân tích khám phá (EDA)

Toàn bộ phân tích khám phá và tiền xử lý được thực hiện ngoại tuyến trong [Notebook 01](../notebooks/01_uit_vsfc_analysis.ipynb) và [Notebook 02](../notebooks/02_uit_vsfc_preprocessing.ipynb), bảo toàn nguyên vẹn dữ liệu gốc trong `data/raw/`.

### 4.1. Nguồn dữ liệu, phiên bản và phân bố lớp

Nguồn dữ liệu chính thức là `uitnlp/vietnamese_students_feedback` trên Hugging Face (nhánh `refs/convert/parquet`, revision `2d76906157232f87e9883fa37ebfc91ffdee1f83`), với mã băm SHA-256 của 3 tệp Parquet gốc được khóa trước mọi bước xử lý (riêng tập Test: `74a223204066690a2d6b6c3dac85178e8acc43b0a7f2b11e25e52d5837911e78`). Quy ước nhãn giữ thống nhất xuyên suốt toàn đồ án: **`0 = Tiêu cực`**, **`1 = Trung tính`**, **`2 = Tích cực`**.

| Tập dữ liệu | Tổng mẫu gốc | Sau tiền xử lý v1 | `0 — Tiêu cực` | `1 — Trung tính` | `2 — Tích cực` | Tỷ số mất cân bằng (IR) | Vai trò |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Train** | 11.426 | **11.424** | 5.324 (46,60%) | 458 (4,01%) | 5.642 (49,39%) | 12,32 | Phân tích, huấn luyện |
| **Validation** | 1.583 | **1.583** | 705 (44,54%) | 73 (4,61%) | 805 (50,85%) | 11,03 | Lựa chọn cấu hình & phân tích lỗi |
| **Test** | 3.166 | **3.166** | 1.409 (44,50%) | 167 (5,27%) | 1.590 (50,22%) | 9,52 | Đánh giá cuối duy nhất 1 lần/mô hình |
| **Tổng cộng** | **16.175** | **16.173** | **7.438** | **698** | **8.037** | — | *(2 mẫu mâu thuẫn tách riêng)* |

Lớp `Trung tính` là lớp thiểu số cực mạnh (`4,01%` trên Train, chỉ `73` mẫu trên Validation và `167` mẫu trên Test; tỷ lệ lớp lớn nhất / lớp nhỏ nhất trên Train gốc là `12,320961`, sau tách mâu thuẫn là `12,318777`). Vì vậy, **Macro-F1** (trung bình đều F1 của 3 lớp) được chọn làm chỉ số chính thay vì chỉ dựa vào Accuracy hay Weighted-F1 (vốn bị chi phối hơn `95%` bởi hai lớp lớn).

![Phân bố cảm xúc trên Train](../figures/01_sentiment_distribution.png)

![So sánh phân bố Train và Validation](../figures/02_train_validation_distribution.png)

### 4.2. Phân tích độ dài văn bản và chuỗi token Qwen2.5

Thực hiện đúng nguyên tắc phân biệt rõ **số ký tự**, **số đơn vị tách theo khoảng trắng** và **số token của mô hình** (không tự động cắt bỏ văn bản dài chỉ vì vượt ngưỡng IQR):

- Trên 11.426 phản hồi Train gốc: độ dài trung bình là `59,08` ký tự (trung vị `47`, lớn nhất `660`, `632` mẫu vượt ngưỡng trên IQR `136`) và `14,31` đơn vị tách theo khoảng trắng (trung vị `11`, lớn nhất `159`, `755` mẫu vượt ngưỡng trên IQR `30,5`; `627` mẫu vượt cả hai ngưỡng và `760` mẫu vượt ít nhất một ngưỡng).
- Với `Qwen2Tokenizer` (`Qwen/Qwen2.5-3B-Instruct`, revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`), tổng cộng `185.905` token phản hồi trên 11.424 mẫu Train v1 (trung bình `16,27` token, P95 `37`, P99 `56,77`, tối đa `176`). Khi ghép đủ khung hội thoại prompt tiếng Việt + nhãn + EOS:
  - **Train huấn luyện (`11.424` mẫu):** trung bình `86,35` token, P50 `83`, P95 `107`, P99 `127`, lớn nhất **`246` token**.
  - **Validation suy luận (`1.583` mẫu):** trung bình `80,58` token, P50 `78`, P95 `100`, P99 `118`, lớn nhất **`232` token**.
  - **Test suy luận (`3.166` mẫu, đo khi đánh giá cuối):** độ dài từ `68` đến **`179` token**, `0` mẫu vượt `256`.

Ngưỡng **`max_length = 256`** là ngưỡng nhỏ nhất trong danh sách khảo sát đạt **độ bao phủ `100%`** (`0` mẫu bị cắt trên cả Train, Validation và Test). Do đệm cố định tại 256 lãng phí `66,27%` vị trí cho token PAD, nghiên cứu áp dụng **đệm động (Dynamic Padding)** theo chuỗi dài nhất từng lô (bên phải khi huấn luyện, bên trái khi sinh).

![Biểu đồ phân bố và hộp độ dài văn bản](../figures/03_text_length_histogram.png)

![Biểu đồ hộp độ dài văn bản](../figures/04_text_length_boxplot.png)

![Phân bố token phản hồi](../figures/05_token_length_distribution.png)

![Độ bao phủ token phản hồi](../figures/06_token_length_coverage.png)

![So sánh độ dài ba dạng chuỗi Qwen2.5](../figures/07_sequence_length_comparison.png)

![Phân tích ngưỡng max_length và đệm cố định](../figures/08_max_length_analysis.png)

![Hiệu quả đệm động so với đệm cố định](../figures/12_dynamic_padding_efficiency.png)

### 4.3. Kiểm tra rò rỉ dữ liệu và xử lý mâu thuẫn nhãn

- **Kiểm tra giao nhau giữa 3 tập:** Không có câu trùng lặp nguyên văn hay sau chuẩn hóa `normalize_for_audit` (NFC, chữ thường, thu gọn khoảng trắng, bỏ khoảng trắng trước dấu câu) giữa bất kỳ cặp tập nào (vì mọi giao đều bằng `0`, hình `09` không được tạo). Kiểm tra gần trùng bằng TF-IDF n-gram ký tự `3–5` (chỉ fit trên Train, `79.320` đặc trưng) ghi nhận `138` cặp có cosine `≥ 0,90` (`41` Train–Val, `82` Train–Test, `15` Val–Test) và `9` cặp `≥ 0,95` (`0` cặp `≥ 0,98`); giữ nguyên toàn bộ để bảo toàn cách chia chính thức của UIT-VSFC.
- **Tách nhóm mâu thuẫn nhãn trên Train:** Phát hiện đúng `1` nhóm trùng nội dung chuẩn hóa mang nhãn cảm xúc trái ngược trong Train là hai chỉ số **`11293`** (`Tích cực`) và **`11417`** (`Tiêu cực`), cùng `topic = 0`, chiếm `0,0175%` Train. Hai mẫu này được tách nguyên nhóm vào `train_conflicts.parquet` (không tự ý sửa nhãn), giữ lại **`11.424`** mẫu Train sạch dùng chung cho toàn bộ thực nghiệm (`dataset_fingerprint = dcb0ab218b0778dd2f5e6f80329ebd74f384da0c1711e42f799f861d3c34ac25`). Chuẩn hóa `normalize_for_model` (NFC + thu gọn khoảng trắng ngang, giữ dấu và xuống dòng) chỉ thay đổi khoảng trắng ở `5/11.426` mẫu Train (`0,0438%`) và `0` mẫu Validation.

![Số cặp gần trùng theo ngưỡng Cosine](../figures/10_near_duplicate_similarity.png)

---

## 5. Phương pháp và giao thức thực nghiệm

### 5.1. Thiết kế Prompt, khuôn hội thoại và Completion-only Loss

Mọi thực nghiệm SLM (E0 Zero-shot, E1 3B, Ablation A0–A3, Quy mô 0.5B/1.5B) sử dụng đúng một mẫu prompt tiếng Việt kết xuất qua `apply_chat_template` mặc định của `Qwen2.5-Instruct`:

- **System:** `Bạn là hệ thống phân loại cảm xúc tiếng Việt.`
- **User:** `Hãy phân loại cảm xúc của phản hồi sau thành\nmột trong ba nhãn: Tiêu cực, Trung tính, Tích cực.\nChỉ trả về tên nhãn.\n\nPhản hồi: {sentence}`
- **Assistant (chỉ khi huấn luyện / tính Validation loss):** tên lớp chính xác (`Tiêu cực`, `Trung tính` hoặc `Tích cực`) theo sau bởi token kết thúc lượt `<|im_end|>` (`151645`).

**Completion-only Loss:** Toàn bộ token thuộc khung chỉ dẫn, phản hồi đầu vào, ký tự xuống dòng sau EOS (`198`) và vị trí PAD đều được gán nhãn bỏ qua `IGNORE_INDEX = -100`. Hàm mất mát chỉ giám sát đúng chuỗi tên lớp (3 token) và token `<|im_end|>` (tổng `4` token/mẫu), giúp tối ưu trực tiếp năng lực phân loại và điểm dừng mà không lãng phí gradient vào việc tái tạo lại đề bài. Khi suy luận, mô hình chỉ nhận tiền tố chờ câu trả lời (`add_generation_prompt=True`), sinh tham lam (`do_sample=False`, `max_new_tokens=16`, `repetition_penalty=1,05`), tách phần sinh mới rồi chuẩn hóa `NFC → strip → casefold` để **khớp toàn chuỗi** với ba tên lớp hợp lệ; mọi đầu ra khác gán `-1` (tính sai, giữ nguyên trong mẫu số khi tính chỉ số và biểu diễn ở cột thứ 4 của ma trận nhầm lẫn `3 × 4`).

### 5.2. Cấu hình các nhóm thực nghiệm

| Nhóm thực nghiệm | Mô hình & Revision | Kỹ thuật thích nghi | Cấu hình chính | Dữ liệu đánh giá |
| --- | --- | --- | --- | --- |
| **E0 Zero-shot / Five-shot** | `Qwen2.5-3B-Instruct` (`aa8e7253...`) | Không huấn luyện (NF4 4-bit double quant, BF16) | Zero-shot (`max_in=256`); Five-shot (5 ví dụ phân tầng Train seed 42, `max_in=576`, +321 tok/mẫu) | Validation (cả hai); Test 1 lần (Zero-shot) |
| **E1 QLoRA (3B)** | `Qwen2.5-3B-Instruct` (`aa8e7253...`) | QLoRA NF4 + BF16 + LoRA `FP32` | `r=8, α=16, dropout=0,05`, 7 module (`q,k,v,o,gate,up,down`), `lr=1e-4` cosine warmup 3% (`65 / 2.142` bước), lô hiệu dụng `2×8`, 3 epoch, AdamW, seed 42 | Validation (chọn ứng viên cuối 3 epoch) → Test 1 lần |
| **B1 PhoBERT-base** | `vinai/phobert-base` (`ce23bbd9...`) | Fine-tune toàn phần `135.000.579` tham số (`100%`) | Tách từ `underthesea==9.6.0`, `max_length=256`, `lr=2e-5` linear warmup 6% (`215 / 3.570` bước), lô `16`, 5 epoch, **3 seed** (`42, 43, 44`, neo chính seed 42) | Validation (chọn epoch/seed) → Test 1 lần/seed |
| **Ablation A0–A3** | `Qwen2.5-3B-Instruct` (`aa8e7253...`) | QLoRA NF4, Phương án `(ii)` dừng tại `step 714` (Epoch 1) | A0 (`r=8`, 7 mod, tái lập E1), A1 (`r=4`, 7 mod), A2 (`r=16`, 7 mod), A3 (`r=8`, 4 Attn); giữ cùng lịch LR `W=65, T=2.142` và cùng `permutation_sha256` | **Chỉ Validation** (không đụng Test) |
| **Probe A4** | `Qwen2.5-3B-Instruct` (`aa8e7253...`) | LoRA BF16 **không NF4** (`r=8`, 7 mod) | Tiến trình cô lập, timeout 180s, kiểm chứng 1 micro-batch forward + backward | **Chỉ đo phần cứng** (không huấn luyện/đánh giá) |
| **Quy mô 1.5B / 0.5B** | `Qwen2.5-1.5B` (`989aa798...`), `0.5B` (`7ae55760...`) | Giữ NGUYÊN 100% giao thức E0 Zero-shot và E1 QLoRA | Tokenizer khớp 100% SHA-256 với 3B; `r=8, α=16`, 7 mod, `lr=1e-4`, `2×8`, 3 epoch, seed 42 | Validation (chọn epoch) → Test 1 lần/mô hình |

### 5.3. Quy tắc lựa chọn trên Validation, đánh giá Test một lần và kiểm định thống kê

- **Lựa chọn ứng viên trên Validation:** Ba adapter cuối epoch (step `714`, `1428`, `2142`) được đánh giá độc lập trên nền E0 NF4 BF16 mới theo thứ tự ưu tiên chưa làm tròn: `macro_f1_desc → neutral_f1_desc → invalid_rate_asc → validation_loss_asc → global_step_asc`.
- **Nguyên tắc Test một lần duy nhất:** Mọi quyết định đánh giá Test đều được khóa bằng giao thức và commit Git **trước khi chạy GPU**. Mỗi mô hình đã khóa (`Base Zero-shot 3B`, `E1-3B`, `B1 PhoBERT`, `Zero-shot/E1 1.5B`, `Zero-shot/E1 0.5B`) chỉ chạy suy luận trên 3.166 mẫu Test **một lần duy nhất**; không biến thể ablation nào chạm tập Test.
- **Kiểm định thống kê ghép cặp:** Mọi so sánh cặp mô hình `(B − A)` cùng sử dụng `paired_comparison` trên từng chỉ số mẫu khớp `original_index`: **bootstrap ghép cặp `10.000` lần** (`PCG64`, seed `42`, khoảng tin cậy percentile 95% cho $\Delta\text{Macro-F1}$) kết hợp **kiểm định McNemar chính xác hai phía** trên số cặp bất đồng đúng/sai. Chỉ coi có khác biệt thống kê về Macro-F1 khi CI 95% không chứa `0`.

---

## 6. Kết quả thực nghiệm

Mọi số liệu trong mục này đều đọc trực tiếp từ các tệp tổng hợp trong [`reports/data/`](data/) và được kiểm chứng tự động bằng [`scripts/verify_report_numbers.py`](../scripts/verify_report_numbers.py).

### 6.1. Kết quả tổng hợp trên UIT-VSFC Validation (`N = 1.583`)

| Phương pháp | Macro-F1 (%) | Δ vs Base ZS 3B (điểm) | Accuracy (%) | Weighted-F1 (%) | F1 Tiêu cực (%) | F1 Trung tính (%) | F1 Tích cực (%) | Không hợp lệ | Thông lượng (mẫu/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base Zero-shot (3B)** | 70,80 (70,7954) | 0,00 | 82,63 | 82,47 | 82,07 | 44,00 | 86,31 | 0 | 12,84 |
| **Base Five-shot (3B)** | 70,95 (70,9506) | +0,16 | 83,77 | 85,88 | 84,55 | 36,81 | 91,49 | 0 | 5,79 |
| **E1 QLoRA 3B (Ep 1 · 714)** | 84,31 (84,3052) | +13,51 | 94,88 | 94,66 | 96,05 | 60,32 | 96,55 | 0 | 8,11 |
| **E1 QLoRA 3B (Ep 2 · 1428)** | 85,87 (85,8697) | +15,07 | 94,69 | 94,58 | 95,85 | 65,67 | 96,09 | 0 | — |
| **E1 QLoRA 3B (Best · Ep 3 · 2142)** | **86,26 (86,2613)** | **+15,47** | **95,26** | **95,15** | **96,34** | **65,67** | **96,77** | **0** | **8,16** |
| **B1 PhoBERT-base (Seed 42)** | 87,16 (87,1624) | +16,37 | 95,26 | 95,11 | 96,21 | 68,75 | 96,53 | 0 | — |
| **B1 PhoBERT-base (3 seed)** | 86,46 ± 0,61 (86,4650) | — | 95,28 ± 0,04 | 95,09 ± 0,05 | — | 66,47 ± 1,99 | — | 0 | — |
| **Qwen2.5-1.5B Base Zero-shot** | 61,81 (61,8111) | −8,98 | 76,75 | 80,32 | 78,24 | 18,58 | 88,61 | 1 | 19,24 |
| **Qwen2.5-1.5B QLoRA (Ep 3)** | **86,07 (86,0727)** | **+15,28** | 95,01 | 94,86 | 96,02 | 65,65 | 96,55 | 0 | 11,33 |
| **Qwen2.5-0.5B Base Zero-shot** | 24,84 (24,8443) | −45,95 | 34,05 | 30,68 | 68,24 | 6,29 | 0,00 | 233 | 12,98 |
| **Qwen2.5-0.5B QLoRA (Ep 3)** | **84,35 (84,3507)** | **+13,56** | 94,38 | 94,28 | 95,80 | 61,31 | 95,94 | 0 | 14,31 |

**Các kiểm định ghép cặp chính trên Validation (`N = 1.583`):**
- **Base Five-shot − Base Zero-shot:** `Δ = +0,1551` điểm, CI 95% `[−2,8909; +3,3827]` (chứa 0), McNemar `p = 0,17052` (cải thiện `86`, suy giảm `68`, ròng `+18`), trong khi thời gian toàn vòng tăng `+114,25%` (`128,10s → 274,45s`) và F1 Trung tính giảm từ `44,00%` xuống `36,81%` do tăng dương tính giả Trung tính từ `44` lên `162`.
- **E1 QLoRA (3B) − Base Zero-shot:** `Δ = +15,4659` điểm, CI 95% `[+12,0926; +18,9660]`, McNemar `p = 6,20e-46` (cải thiện `216`, suy giảm `16`, ròng `+200`). F1 Trung tính tăng `+21,6716` điểm (`44,00% → 65,67%`; Precision `42,86% → 72,13%`, Recall `45,21% → 60,27%`).
- **E1 QLoRA (3B) − Base Five-shot:** `Δ = +15,3107` điểm, CI 95% `[+11,9972; +18,5666]`, McNemar `p = 1,09e-37` (cải thiện `205`, suy giảm `23`, ròng `+182`), đồng thời sinh nhanh hơn `+40,8%` (`8,16` vs `5,79` mẫu/giây) và tốn ít VRAM reserved hơn (`2.286` vs `2.476 MiB`).

![Diễn biến 3 ứng viên cuối epoch của E1 trên Validation](../figures/25_e1_epoch_candidates_progression.png)

![So sánh chỉ số tổng thể E1 QLoRA và E0 trên Validation](../figures/26_e1_vs_e0_overall_metrics.png)

![Ma trận nhầm lẫn E1 QLoRA trên Validation](../figures/27_e1_confusion_matrix.png)

### 6.2. Đánh giá cuối cùng trên UIT-VSFC Test (`N = 3.166`, một lần duy nhất mỗi mô hình)

| Phương pháp | Macro-F1 (%) | Δ vs Base ZS 3B (điểm) | Accuracy (%) | Weighted-F1 (%) | F1 Tiêu cực (%) | F1 Trung tính (%) | F1 Tích cực (%) | Không hợp lệ | Thông lượng (mẫu/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base Zero-shot (3B)** | 69,32 (69,3203) | 0,00 | 81,90 | 81,74 | 81,72 | 40,12 | 86,12 | 0 | 13,56 |
| **E1 QLoRA (3B · Best)** | **84,06 (84,0559)** | **+14,74** | **94,13** | **93,92** | **95,89** | **60,61** | **95,67** | **0** | **7,97** |
| **B1 PhoBERT-base (Seed 42 · chính)** | **84,53 (84,5317)** | **+15,21** | **94,35** | **94,10** | **95,86** | **61,81** | **95,93** | **0** | **1.482,59** |
| *B1 PhoBERT-base (3 seed · bổ sung)* | *83,11 ± 1,39* | — | *94,09 ± 0,27* | *93,77 ± 0,36* | — | *57,78 ± 3,88* | — | *0* | — |
| **Qwen2.5-1.5B Base Zero-shot** | 61,51 (61,5108) | −7,81 | 75,14 | 78,35 | 76,78 | 21,18 | 86,58 | 1 | 19,54 |
| **Qwen2.5-1.5B QLoRA (Best)** | **83,52 (83,5248)** | **+14,20** | 93,87 | 93,66 | 95,43 | 59,46 | 95,69 | 0 | 11,48 |
| **Qwen2.5-0.5B Base Zero-shot** | 24,92 (24,9239) | −44,40 | 34,24 | 30,90 | 68,72 | 6,05 | 0,00 | 502 | 12,74 |
| **Qwen2.5-0.5B QLoRA (Best)** | **83,66 (83,6587)** | **+14,34** | 93,65 | 93,45 | 95,12 | 60,40 | 95,45 | 0 | 14,94 |

**Chi tiết Precision / Recall / F1 từng lớp của E1 QLoRA (3B) trên Test (`N = 3.166`):**
- `0 — Tiêu cực` (`1.409` mẫu): Precision `94,99%`, Recall `96,81%`, F1 **`95,89%`** (`+14,16` điểm so với Base Zero-shot `81,72%`).
- `1 — Trung tính` (`167` mẫu): Precision `69,23%`, Recall `53,89%`, F1 **`60,61%`** (`+20,49` điểm so với Base Zero-shot `40,12%`).
- `2 — Tích cực` (`1.590` mẫu): Precision `95,38%`, Recall `95,97%`, F1 **`95,67%`** (`+9,56` điểm so với Base Zero-shot `86,12%`).

**Tổng hợp toàn bộ kiểm định ghép cặp trên Test (`N = 3.166`, bootstrap `10.000` lần seed `42`, McNemar 2 phía):**

| Cặp so sánh (`B − A`) | Δ Macro-F1 (điểm) | CI 95% Bootstrap | Cải thiện / Suy giảm (Ròng) | McNemar `p` | Ý nghĩa thống kê |
| --- | ---: | :---: | :---: | ---: | --- |
| **E1-3B − Base Zero-shot 3B** | **+14,7355** | `[+12,1440; +17,3495]` | 434 / 47 (+387) | `1,56e-79` | Có (CI > 0) |
| **B1 PhoBERT (s42) − Base Zero-shot 3B** | **+15,2114** | `[+12,4328; +17,9545]` | 451 / 57 (+394) | `4,41e-77` | Có (CI > 0) |
| **E1-3B − B1 PhoBERT (s42)** | **−0,4758** | `[−2,3507; +1,3866]` | 38 / 45 (−7) | `0,51041` | **Không** (tương đương) |
| **E1-1.5B − Base Zero-shot 1.5B** | **+22,0140** | `[+19,2895; +24,6240]` | 645 / 52 (+593) | `4,11e-131` | Có (CI > 0) |
| **E1-1.5B − E1-3B** | **−0,5311** | `[−2,0864; +1,0392]` | 30 / 38 (−8) | `0,39613` | **Không** (CI chứa 0) |
| **E1-0.5B − Base Zero-shot 0.5B** | **+58,7348** | `[+56,0918; +61,2548]` | 1.932 / 51 (+1.881) | `0` | Có (CI > 0) |
| **E1-0.5B − E1-3B** | **−0,3971** | `[−2,2389; +1,4663]` | 40 / 55 (−15) | `0,15052` | **Không** (CI chứa 0) |

![Ma trận nhầm lẫn Base Zero-shot vs E1 QLoRA trên Test](../figures/31_test_confusion_matrices.png)

![Đối chiếu Test giữa Base Zero-shot, B1 PhoBERT và E1 QLoRA](../figures/32_b1_phobert_vs_e1_test_comparison.png)

![Ma trận nhầm lẫn B1 và so sánh tốc độ suy luận](../figures/33_b1_phobert_confusion_and_efficiency.png)

### 6.3. Phân tích lỗi định lượng và định tính (Bước 18)

Chi tiết đầy đủ nằm tại [reports/18_error_analysis.md](18_error_analysis.md). Những phát hiện định lượng cốt lõi gồm:

1. **Động lực sửa lỗi áp đảo ở lớp Tiêu cực:** `178/216` (`82,41%`) mẫu cải thiện trên Validation và `341/434` (`78,57%`) trên Test thuộc lớp `0 — Tiêu cực`. E1 giảm cặp lỗi lớn nhất của Zero-shot (`Tiêu cực → Tích cực`) từ `171` xuống `11` trên Validation (`−93,6%`) và từ `327` xuống `28` trên Test (`−91,4%`).
2. **Tập trung lỗi vào lớp Trung tính:** Sau tinh chỉnh, lỗi liên quan lớp Trung tính chiếm **`46/75` (`61,33%`)** tổng số lỗi E1 trên Validation (`29` FN: `13` mẫu `1→0`, `16` mẫu `1→2`; `17` FP: `10` mẫu `0→1`, `7` mẫu `2→1`) và **`117/186` (`62,90%`)** trên Test (`77` FN + `40` FP).
3. **Phân tầng theo chủ đề (`topic 0–3`):** E1 giảm lỗi ngoạn mục trên `topic=2` (Cơ sở vật chất: `35,71% → 0,00%` trên Val; `29,66% → 2,07%` trên Test), trong khi `topic=0` (Giảng viên) là nút thắt lớn nhất của lớp Trung tính trên Validation (`F1 = 42,31%`, bỏ sót `21/32` mẫu).
4. **Đảo ngược xu hướng lỗi theo độ dài chuỗi token:** Trên Base Zero-shot, câu dài (`≥ 96` input_tokens) có tỷ lệ lỗi cao nhất (`31,50%` Val, `25,26%` Test); ngược lại, trên E1 QLoRA đây lại là nhóm có tỷ lệ lỗi **thấp nhất** (`3,15%` Val, `3,16%` Test) — khẳng định tính đúng đắn của quyết định giữ nguyên văn bản dài vượt IQR.
5. **Phân loại định tính 46/46 lỗi Trung tính trên Validation (do agent gán mã ban đầu, cần người dùng rà soát):** Ba nhóm chi phối `71,74%` gồm `(b)` mô tả sự kiện có từ/bối cảnh cảm xúc (`13` mẫu, `28,26%`), `(d)` ranh giới nhãn gốc có thể chưa nhất quán (`10` mẫu, `21,74%`, tập trung ở FN — `9/29` mẫu), và `(f)` cụm quá ngắn/thiếu ngữ cảnh (`10` mẫu, `21,74%`); tiếp theo là `(e)` chuỗi ẩn danh/mã hóa (`wzjwz144`, `doubledot`, `fraction`, `coloncontemn` — `6` mẫu, `13,04%`), `(a)` khen–chê pha trộn (`4` mẫu, `8,70%`) và `(c)` đề xuất trung lập (`3` mẫu, `6,52%`).

![Phân tích lỗi theo chủ đề Topic 0–3](../figures/34_error_by_topic.png)

![Phân tích lỗi theo độ dài chuỗi token đầu vào](../figures/34_error_by_token_length.png)

### 6.4. Nghiên cứu cắt bỏ QLoRA A0–A4 (Bước 19 · Validation, 1 epoch = 714 bước)

Toàn bộ biến thể A0–A3 đều vượt kiểm định `permutation_sha256` Epoch 1 khớp 100% E1 (`e64265a36591...`) và không truy cập tập Test ([19_peft_ablation_results.md](19_peft_ablation_results.md)):

| Biến thể | `r / α` | Target modules | Tham số trainable (%) | Macro-F1 Val (%) | F1 Trung tính (%) | Δ vs E1 Ep1 (CI 95%) | McNemar `p` | Adapter (MiB) | Thời gian 1 ep / VRAM res |
| --- | :---: | --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **E1 Epoch 1** | `8 / 16` | 7 (Attn + MLP) | 14.966.784 (0,48%) | 84,31 (84,3052) | 60,32 | Mốc gốc | — | 57,16 | 54,98 phút / 5.176 MiB |
| **A0** *(tái lập)* | `8 / 16` | 7 (Attn + MLP) | 14.966.784 (0,48%) | **84,31 (84,3052)** | 60,32 | `0,00` (`ε_repro = 0,0000`) | 1,00 | 57,16 | 61,20 phút / 4.648 MiB |
| **A1** *(rank nhỏ)* | `4 / 8` | 7 (Attn + MLP) | 7.483.392 (0,24%) | 83,79 (83,7908) | 58,82 | `−0,51` `[−2,27; +0,99]` | 1,00 | 28,61 | 60,66 phút / 5.206 MiB |
| **A2** *(rank lớn)* | `16 / 32` | 7 (Attn + MLP) | 29.933.568 (0,96%) | 85,45 (85,4485) | 63,25 | `+1,14` `[−0,71; +3,02]` | 0,167 | 114,25 | 60,50 phút / 5.598 MiB |
| **A3** *(chỉ Attn)* | `8 / 16` | 4 (`q, k, v, o`) | 3.686.400 (0,12%) | 83,12 (83,1239) | 56,90 | `−1,18` `[−3,44; +0,84]` | 1,00 | 14,10 | 47,84 phút / 5.144 MiB |
| **A4** *(BF16 không NF4)* | `8 / 16` | 7 (Attn + MLP) | 14.966.784 | *(chỉ probe phần cứng)* | — | **`SYSMEM_FALLBACK`** (`peak_res 6.438 > 6.141 MiB`, `4,42s`/micro-batch, RAM giảm `1,235 GiB`) | — | — | — |

![Nghiên cứu cắt bỏ A0–A3: Macro-F1 theo số tham số trainable và chi phí](../figures/35_ablation_macro_f1_vs_params.png)

![So sánh F1 từng lớp giữa các biến thể cắt bỏ](../figures/36_ablation_class_f1.png)

### 6.5. Khảo sát quy mô mô hình `Qwen2.5-0.5B / 1.5B / 3B` (Bước 20)

Cả ba quy mô dùng chung chính xác một tokenizer (SHA-256 trùng 100%) và cùng giao thức QLoRA (`r=8`, 7 module, 3 epoch, seed 42, đều chọn Epoch 3 trên Validation; [20_model_scale_results.md](20_model_scale_results.md)):

| Quy mô mô hình | Block | Tham số nền | Trainable (%) | Val ZS → QLoRA (%) | Test ZS → QLoRA (%) | Δ Test vs ZS (CI 95%) | Thời gian 3 ep | VRAM đỉnh alloc / res (MiB) | Adapter (MiB) | Thông lượng Test (ZS → QLoRA) |
| --- | ---: | ---: | ---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| **Qwen2.5-0.5B** | 24 | 494.032.768 | 4.399.104 (0,88%) | 24,84 → **84,35** | 24,92 → **83,66** | `+58,73` `[+56,09; +61,25]` | 120,28 phút | 1.942,2 / 4.410,0 | 16,82 | 12,74 → **14,94** |
| **Qwen2.5-1.5B** | 28 | 1.543.714.304 | 9.232.384 (0,59%) | 61,81 → **86,07** | 61,51 → **83,52** | `+22,01` `[+19,29; +24,62]` | 144,63 phút | 3.093,3 / 5.556,0 | 35,27 | 19,54 → 11,48 |
| **Qwen2.5-3B** *(E1)* | 36 | 3.085.938.688 | 14.966.784 (0,48%) | 70,80 → **86,26** | 69,32 → **84,06** | `+14,74` `[+12,14; +17,35]` | 165,28 phút | 4.403,7 / 5.176,0 | 57,16 | 13,56 → 7,97 |

![Macro-F1 theo quy mô mô hình trên Validation và Test](../figures/37_model_scale_macro_f1.png)

![Chi phí huấn luyện, VRAM, adapter và thông lượng theo quy mô](../figures/38_model_scale_cost.png)

### 6.6. Tổng hợp chi phí tài nguyên và ứng dụng Demo trực quan (Bước 21)

So sánh tổng thể chi phí giữa ba hướng tiếp cận chính trên cùng GPU **RTX 4050 Laptop 6 GiB**:

| Tiêu chí | B1 PhoBERT-base (Seed 42) | Qwen2.5-0.5B QLoRA | Qwen2.5-1.5B QLoRA | E1 QLoRA (Qwen2.5-3B) |
| --- | ---: | ---: | ---: | ---: |
| Tổng tham số | 135.000.579 | 498.431.872 | 1.552.946.688 | 3.100.905.472 |
| Tham số huấn luyện (%) | 135.000.579 (100%) | 4.399.104 (0,88%) | 9.232.384 (0,59%) | 14.966.784 (0,48%) |
| Thời gian huấn luyện (1 seed) | **6,53 phút** (5 ep) | 120,28 phút (3 ep) | 144,63 phút (3 ep) | 165,28 phút (3 ep) |
| Đỉnh VRAM huấn luyện (reserved) | **3.106 MiB** | 4.410 MiB | 5.556 MiB | 5.176 MiB |
| Thông lượng suy luận Test (mẫu/s) | **1.482,59** | 14,94 | 11,48 | 7,97 |
| Dung lượng sản phẩm cần phân phối | 516,95 MiB (full) | **16,82 MiB** (adapter) | 35,27 MiB (adapter) | 57,16 MiB (adapter) |
| Tách từ tiếng Việt ngoài | Bắt buộc (`underthesea`) | Không | Không | Không |

### 6.7. Thực nghiệm E2 — Phân loại Chủ đề 4 lớp và lợi thế đa tác vụ PEFT

Song song với bài toán Cảm xúc 3 lớp (E1), tác vụ **E2 Chủ đề 4 lớp** (`0 = Giảng viên`, `1 = Chương trình đào tạo`, `2 = Cơ sở vật chất`, `3 = Khác`; Train `8.164 / 2.201 / 497 / 562`, `IR = 16,43×`) sử dụng cùng nền `Qwen2.5-3B-Instruct` NF4 và cấu hình QLoRA (`r=8, α=16`, 7 module, `14.966.784` tham số = `0,4827%`, 3 epoch = `2.142` bước, `188,63` phút, adapter `57,16 MiB`, chi tiết tại [`23_e2_topic_results.md`](23_e2_topic_results.md)):

| Tập & Phương pháp (Chủ đề 4 lớp) | Macro-F1 (%) | Accuracy (%) | Weighted-F1 (%) | Min-Class F1 (%) | Invalid | Mẫu/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation · Base Zero-shot Chủ đề (`N = 1.583`) | 64,52 (64,5224) | 80,48 | 78,30 | 42,32 | 9 | 10,75 |
| **Validation · E2 Chủ đề QLoRA (Epoch 3)** | **80,08** (80,0839) | **89,20** | **89,00** | **56,83** | **0** | 6,13 |
| Test · Base Zero-shot Chủ đề (`N = 3.166`) | 64,20 (64,1995) | 80,07 | 78,02 | 42,70 | 23 | 11,09 |
| **Test · E2 Chủ đề QLoRA (Best Adapter)** | **79,88** (79,8846) | **89,20** | **89,06** | **55,88** | **0** | 5,73 |

- **Kiểm định ghép cặp:** Validation tăng **`+15,56` điểm Macro-F1** (`+15,5615`, CI 95% `[+12,12; +19,23]`, `p = 2,47e-21`); Test tăng **`+15,69` điểm** (`+15,6851`, CI 95% `[+13,15; +18,31]`, cải thiện `376`, suy giảm `87`, `p = 7,39e-44`, `0` lỗi).
- **Lợi thế đa tác vụ:** Hai adapter E1 + E2 chỉ tốn **`114,32 MiB`** trên cùng 1 nền NF4 (`≈ 1,95 GiB`), nhỏ hơn `≈ 9×` so với `2 × PhoBERT-base` (`1.033,90 MiB`).

![Kết quả và ma trận nhầm lẫn E2 Chủ đề 4 lớp trên UIT-VSFC Test](../figures/41_e2_topic_metrics_and_cm.png)

Ứng dụng Demo [`demo/app.py`](../demo/app.py) đã được kiểm thử thực tế trên RTX 4050 nạp đồng thời 1 nền NF4 và **2 adapter E1 (Cảm xúc) + E2 (Chủ đề)**, chuyển nóng bằng `disable_adapter()` và `set_adapter("default" / "topic")` để phân tích đồng thời cả hai tác vụ (độ tin cậy softmax log-likelihood, độ trễ theo câu, phân loại lô + xuất CSV và bảng kết quả đọc trực tiếp từ [`reports/data/`](data/)):

![Demo Tab 1: So sánh phản hồi đơn trên GPU RTX 4050](../figures/demo_tab1.png)

![Demo Tab 2: Phân loại theo lô và xuất CSV trên GPU](../figures/demo_tab2.png)

![Demo Tab 3: Bảng kết quả thực nghiệm và biểu đồ từ reports/data/](../figures/demo_tab3.png)

---

## 7. Thảo luận

### 7.1. Đối chiếu E1 QLoRA và B1 PhoBERT-base: ngang nhau về Macro-F1 và bài toán đánh đổi

Trên tập Test (`N = 3.166`, neo tại seed `42`), **E1 QLoRA (`84,06%`) và B1 PhoBERT-base (`84,53%`) ngang nhau về mặt thống kê về Macro-F1**: hiệu `E1 − B1 = −0,48` điểm (`−0,4758` điểm), khoảng tin cậy bootstrap 95% `[−2,35; +1,39]` chứa `0` và McNemar `p = 0,51` (`0,51041`, E1 thắng 38 mẫu, B1 thắng 45 mẫu). Không thể và không nên thổi phồng E1 QLoRA như một giải pháp "vượt trội mọi mặt" so với encoder chuyên biệt cho phân loại đóng.

Thay vào đó, thực nghiệm làm rõ hai điểm tối ưu phục vụ hai bài toán triển khai khác nhau:

- **Khi chỉ triển khai phân loại đóng cường độ cao cho một tác vụ tiếng Việt cố định:** B1 PhoBERT-base (135M tham số) có ưu thế vượt trội về chi phí tính toán — huấn luyện nhanh hơn **~25 lần** (`6,53` so với `165,28` phút), suy luận nhanh hơn **~186 lần** (`1.482,59` so với `7,97` mẫu/giây) và tiêu thụ VRAM thấp hơn (`3.106` vs `5.176 MiB`). Đánh đổi lại, B1 phụ thuộc bộ tách từ tiếng Việt (`underthesea`), mỗi tác vụ cần lưu riêng một bản trọng số đầy đủ `516,95 MiB` và không thể xử lý các tác vụ sinh ngôn ngữ.
- **Khi xây dựng hệ thống SLM đa tác vụ dưới ngân sách bộ nhớ hạn chế:** E1 QLoRA trên `Qwen2.5-3B-Instruct` (3,1B tham số) chỉ cần lưu thêm **`57,16 MiB` adapter** (nhỏ hơn ~9 lần so với checkpoint B1), không cần bước tách từ ngoài, giữ nguyên hoàn toàn năng lực tổng quát của mô hình nền và có thể chuyển đổi nóng nhiều adapter tác vụ khác nhau trên cùng một bản nền NF4 ~2 GiB VRAM (như cơ chế `disable_adapter()` đã triển khai thực tế trong `demo/app.py`).

### 7.2. Vì sao lớp Trung tính vẫn là nút thắt lớn nhất?

Dù QLoRA nâng F1 Trung tính thêm `+21,67` điểm trên Validation (`44,00% → 65,67%`) và `+20,49` điểm trên Test (`40,12% → 60,61%`), lớp này vẫn chiếm tới **`61,33%`** tổng lỗi trên Validation và **`62,90%`** trên Test. Phân tích bước 18 chỉ ra bốn nguyên nhân cộng hưởng:

1. **Mất cân bằng dữ liệu cực đoan:** Chỉ có `458` mẫu Trung tính trong Train (`4,01%`) và `73` mẫu trong Validation, khiến ranh giới quyết định của lớp 1 dễ bị hai lớp lớn (`95,99%`) lấn át.
2. **Sắc thái ngữ nghĩa nằm ở vùng giao thoa (`(b)` `28,26%` và `(a)` `8,70%`):** Nhiều phản hồi tường thuật sự kiện trung lập lại chứa từ khóa thường xuất hiện trong ngữ cảnh khen hoặc chê (ví dụ *"giảng dạy theo đúng quy trình"*, *"gần 140 sinh viên đăng kí"*), đặc biệt ở `topic=0` (Giảng viên, F1 Trung tính Validation chỉ `42,31%`).
3. **Tính mơ hồ ngữ cảnh và độ nhất quán ranh giới nhãn (`(d)` `21,74%` và `(f)` `21,74%`):** Một bộ phận mẫu chỉ gồm cụm cụt tách khỏi đoạn gốc (*"nhanh ."*, *"quay video quá trình dạy ."*), hoặc các mẫu có nội dung tương đồng (*"chưa từng gặp giảng viên này"*) vừa xuất hiện ở nhãn `0` vừa ở nhãn `1`; ở `9/29` mẫu FN Trung tính, cả Zero-shot, Five-shot và E1 đều đồng thuận về cùng một cực tính.
4. **Nhiễu tiền xử lý gốc của kho dữ liệu (`(e)` `13,04%`):** Chuỗi ẩn danh (`wzjwz144`, `wzjwz260`) và chuỗi thay thế ký hiệu (`doubledot`, `fraction`, `coloncontemn`) làm suy giảm ngữ nghĩa tự nhiên mà mô hình ngôn ngữ tiền huấn luyện quen thuộc.

### 7.3. Suy giảm tốc độ suy luận khi gắn adapter và hướng khắc phục

Một kết quả thực nghiệm đáng chú ý là khi gắn adapter LoRA ở chế độ suy luận tách rời (`merge_adapter = False`), thông lượng sinh giảm rõ rệt so với chính mô hình nền NF4: trên Test, **`Qwen2.5-3B` giảm từ `13,56` xuống `7,97` mẫu/giây (`−41,2%`)**, còn **`Qwen2.5-1.5B` giảm từ `19,54` xuống `11,48` mẫu/giây (`−41,2%`)**. Nguyên nhân kỹ thuật là mỗi bước giải mã phải thực thi song song thêm 252 nhánh nhân ma trận LoRA `FP32` (cộng chi phí điều phối `peft` và chuyển đổi kiểu giữa `BF16`/`FP32`) trên cùng các lớp `Linear4bit`. Ngoại lệ duy nhất ở `Qwen2.5-0.5B` (thông lượng tăng từ `12,74` lên `14,94` mẫu/giây) xuất phát từ việc Base Zero-shot sinh tới `502` chuỗi sai định dạng chạm trần `16` token trong khi QLoRA luôn dừng chuẩn ở `4` token.

Để cải thiện tốc độ triển khai thực tế trong giai đoạn tiếp theo, có thể cân nhắc các **hướng kỹ thuật sau** *(lưu ý: đây là định hướng giải pháp, đồ án chưa đo lường định lượng hiệu quả thực tế của các hướng này)*:
- **Gộp adapter (`merge_and_unload`)** khi triển khai cố định một tác vụ duy nhất (cần chú ý giải lượng tử NF4 về BF16/FP16 trước khi gộp rồi lượng tử hóa lại để tránh sai số số học khi gộp trực tiếp lên trọng số 4-bit).
- **Tăng cỡ lô suy luận (dynamic batching)** khi phục vụ ngoại tuyến hoặc nhiều truy vấn đồng thời, thay vì cỡ lô 4 cố định theo giao thức đánh giá.
- **Tối ưu tầng thực thi suy luận:** sử dụng các bộ suy luận chuyên dụng hỗ trợ đa LoRA/batching liên tục (như vLLM, SGLang hoặc llama.cpp/GGUF) hoặc tính trực tiếp phân phối log-likelihood trên 3 chuỗi nhãn cố định trong một lượt forward thay vì giải mã tự hồi quy nhiều bước (khi không cần sinh tự do).

### 7.4. Hàm ý từ nghiên cứu cắt bỏ A0–A4

Trên lát cắt 1 epoch (`714` bước, seed `42`), Macro-F1 trên Validation **tăng đơn điệu theo số tham số trainable**: A3 (`3,69M`: `83,12%`) → A1 (`7,48M`: `83,79%`) → E1/A0 (`14,97M`: `84,31%`) → A2 (`29,93M`: `85,45%`). Tuy nhiên, **chưa có sự khác biệt nào đạt ý nghĩa thống kê** do cả ba khoảng tin cậy bootstrap 95% của A1–A3 đều chứa `0` (McNemar `p ≥ 0,167`), và sàn nhiễu `ε_repro = 0,0000` của A0 chỉ xác nhận tính tái lập trên cùng máy/seed/phần mềm chứ không đo phương sai giữa các seed khác nhau. Do đó, báo cáo không khẳng định cấu hình nào "tối ưu tuyệt đối" về điểm số; về mặt kỹ thuật, **E1 (`r=8`, 7 module)** là điểm cân bằng hợp lý trên GPU `6 GiB` vì tránh được trạng thái sát trần VRAM (`5.598 MiB` reserved, chỉ còn `212 MiB` dự phòng) và dấu hiệu tăng Validation loss sớm (`0,050965`) của A2 (`r=16`, adapter `114,25 MiB`), đồng thời tránh mức giảm F1 Trung tính của A3 (`56,90%`).

Quan trọng hơn, phép thử phần cứng **A4 (LoRA BF16 không NF4)** cung cấp bằng chứng trực tiếp rằng **NF4 4-bit là điều kiện cần chứ không chỉ là lựa chọn tối ưu hóa** trên GPU `6 GiB`: mới nạp nền BF16 đã chiếm `5.905 MiB` (`cuda_free = 0`), và chỉ sau 1 micro-batch `[2, 84]` chưa có trạng thái AdamW, hệ thống đã tràn sang RAM (**`SYSMEM_FALLBACK`**, `peak_reserved = 6.438 MiB > 6.141 MiB`, RAM hệ thống giảm `1,235 GiB`, chậm ~`6,5×`).

### 7.5. Tác động của quy mô mô hình (`0.5B / 1.5B / 3B`)

Khảo sát bước 20 cho thấy một phát hiện giàu ý nghĩa cho chủ đề **"các mô hình ngôn ngữ nhỏ"**:

- **Ở chế độ Zero-shot, quy mô quyết định gần như hoàn toàn chất lượng:** `0.5B` sụp đổ (`24,92%` Macro-F1 trên Test, `502` lỗi định dạng, `0` dự đoán Tích cực), `1.5B` cải thiện mạnh (`61,51%`, `1` lỗi) và `3B` đạt `69,32%` (`0` lỗi).
- **Sau khi tinh chỉnh QLoRA, lợi ích tăng vọt ở quy mô nhỏ nhất và xóa gần hết khoảng cách quy mô trên tác vụ đóng:** Mức tăng trên Test đạt **`+58,73` điểm** (`0.5B`), **`+22,01` điểm** (`1.5B`) và **`+14,74` điểm** (`3B`), đưa cả ba về sát nhau trong vùng **`83,52%–84,06%`** (`0` lỗi định dạng; hiệu `0.5B − 3B = −0,40` điểm với `p = 0,151`, `1.5B − 3B = −0,53` điểm với `p = 0,396`, cả hai CI đều chứa `0`).
- **Hàm ý thực tiễn:** Đối với tác vụ phân loại tiếng Việt có cấu trúc chặt như UIT-VSFC trên thiết bị biên hoặc GPU rất nhỏ (`4–6 GiB`), `Qwen2.5-0.5B` hoặc `1.5B` kết hợp QLoRA có thể đạt chất lượng Macro-F1 tiệm cận bản `3B` trong khi giảm `30%–70%` dung lượng adapter (`16,82–35,27 MiB`), giảm mạnh VRAM đỉnh (`1.942–3.093 MiB` alloc) và tăng tốc độ suy luận lên **`11,48–14,94` mẫu/giây** (`+44%` đến `+87%` so với 3B QLoRA).

---

## 8. Giới hạn trung thực

1. **Một seed duy nhất (`42`) cho toàn bộ thực nghiệm SLM:** E0, E1 (3B), A0–A3 và hai quy mô 1.5B/0.5B đều chỉ chạy 1 seed do ngân sách thời gian GPU (`~2–2,75` giờ/lần huấn luyện 3 epoch trên RTX 4050 Laptop). Bootstrap ghép cặp chỉ đo bất định lấy mẫu dữ liệu đánh giá, **không đo phương sai theo seed huấn luyện**.
2. **Một kho dữ liệu câu ngắn:** Toàn bộ kết quả kiểm chứng trên hai tác vụ phân loại (Cảm xúc 3 lớp và Chủ đề 4 lớp) của kho `UIT-VSFC`; các kết luận không được khái quát hóa tự động sang suy luận NLI, tóm tắt hay hỏi–đáp mở.
3. **Một cấu hình phần cứng và hệ điều hành:** Mọi phép đo thời gian, VRAM và tính tái lập được xác minh trên Windows 64-bit với `RTX 4050 Laptop 6 GiB`, chưa kiểm chứng trên Linux hay dòng GPU trung tâm dữ liệu.
4. **Nghiên cứu cắt bỏ chỉ chạy 1 epoch (`714` bước):** Cắt dừng theo Phương án `(ii)` trước khi lịch cosine giảm về `0` chưa phản ánh đầy đủ khả năng hội tụ hay quá khớp ở epoch 2–3 của A1–A3.
5. **Quy mô lớp Trung tính nhỏ trên Validation (`73` mẫu):** Mỗi thay đổi đúng/sai của 1 mẫu Trung tính làm biến động đáng kể F1 lớp 1 và nới rộng khoảng tin cậy bootstrap của Macro-F1.
6. **Chênh lệch ngân sách epoch/seed giữa B1 và E1:** B1 PhoBERT được huấn luyện 5 epoch × 3 seed theo chuẩn thực hành của encoder, trong khi E1 QLoRA huấn luyện 3 epoch × 1 seed; đối chiếu chính neo công bằng tại `seed 42` nhưng vẫn tồn tại khác biệt bản chất về số vòng duyệt dữ liệu.
7. **Gán mã định tính bước 18:** Nhãn nguyên nhân `(a)–(f)` trên 46 lỗi Trung tính do agent thực hiện bước đầu, cần người thực hiện đồ án rà soát lại trước khi trích dẫn chính thức.

---

## 9. Kết luận và hướng phát triển

Đồ án đã hoàn thành toàn bộ chu trình nghiên cứu khoa học từ phân tích dữ liệu, tiền xử lý có kiểm định mã băm, thiết lập đối chứng Zero-shot/Five-shot và encoder PhoBERT-base, huấn luyện tinh chỉnh QLoRA ổn định trên GPU phổ thông `6 GiB`, phân tích lỗi chuyên sâu, cắt bỏ cấu hình PEFT, khảo sát quy mô mô hình `0.5B / 1.5B / 3B` đến xây dựng ứng dụng Demo trực quan và hệ thống tái lập tự động.

**Các kết luận cốt lõi:**
- QLoRA NF4 4-bit là giải pháp hiệu quả và khả thi về phần cứng trên GPU `6 GiB` (nơi LoRA BF16 không lượng tử hóa bị `SYSMEM_FALLBACK`), nâng Macro-F1 trên Test lên **`84,06%`** (`+14,74` điểm cho 3B), **`83,52%`** (`+22,01` điểm cho 1.5B) và **`83,66%`** (`+58,73` điểm cho 0.5B) với `< 1%` tham số trainable và `0` đầu ra sai định dạng.
- E1 QLoRA đạt chất lượng **tương đương về mặt thống kê với fine-tune toàn phần B1 PhoBERT-base** trên Test (`84,06%` vs `84,53%`, `p = 0,51`), phản ánh sự đánh đổi rõ ràng giữa tốc độ/chi phí chuyên biệt của encoder nhỏ và dung lượng adapter gọn (`57,16 MiB`), không cần tách từ, khả năng đa tác vụ của SLM.
- Lớp thiểu số `Trung tính` (`61%–63%` tổng lỗi còn lại) và tốc độ suy luận khi gắn adapter rời là hai nút thắt quan trọng nhất cần giải quyết ở giai đoạn tiếp theo.

**Hướng phát triển đề xuất:**
1. **Đánh giá đa seed (`3–5` seed) cho SLM** khi có tài nguyên GPU lớn hơn để đo phương sai huấn luyện thực tế cho cả E1, ablation và quy mô.
2. **Mở rộng phương pháp PEFT:** So sánh cùng ngân sách tham số với **DoRA** (Weight-Decomposed Low-Rank Adaptation), **IA³**, **AdaLoRA** và phân bổ rank thích ứng theo độ nhạy gradient từng lớp.
3. **Cải thiện lớp thiểu số Trung tính:** Thử nghiệm hàm mất mát có trọng số theo lớp / Focal Loss trên Completion-only Loss và rà soát chất lượng gán nhãn vùng biên.
4. **Mở rộng sang các tác vụ sinh và lập luận tiếng Việt trên cùng nền NF4:** Nhận diện thực thể có tên (NER), suy luận ngôn ngữ tự nhiên tiếng Việt (ViNLI) và tóm tắt văn bản (VietNews), tận dụng ưu thế hoán đổi nhiều adapter nhẹ trên cùng một mô hình nền SLM.

---

## 10. Phụ lục

### 10.1. Cấu hình khóa và mã băm nghiên cứu (`research_hash`)

| Thực nghiệm | Tệp cấu hình | Mô hình / Revision | `research_hash` (SHA-256) |
| --- | --- | --- | --- |
| **E0 Zero-shot** | [`e0_uit_vsfc_qwen3b_zero_shot_nf4.json`](../configs/experiments/e0_uit_vsfc_qwen3b_zero_shot_nf4.json) | `Qwen/Qwen2.5-3B-Instruct` (`aa8e7253...`) | `a84d8f08b43187703b674e5fbf8d9baa5c72df143fb92f1e5d06629264081d7e` |
| **E0 Five-shot** | [`e0_uit_vsfc_qwen3b_few_shot_5_nf4.json`](../configs/experiments/e0_uit_vsfc_qwen3b_few_shot_5_nf4.json) | `Qwen/Qwen2.5-3B-Instruct` (`aa8e7253...`) | `90487333b4f5dd65e7556ed618020f0cb48db9944f3862d128f84dd43cf6db10` |
| **E1 QLoRA (3B) & A0** | [`e1_uit_vsfc_qwen3b_qlora_nf4.json`](../configs/experiments/e1_uit_vsfc_qwen3b_qlora_nf4.json) | `Qwen/Qwen2.5-3B-Instruct` (`aa8e7253...`) | `47e880d682b81b75986bc427db21110c99cfa0b023154be844ccdd19f201812d` |
| **E2 Chủ đề (3B)** | [`e2_uit_vsfc_topic_qwen3b_qlora_nf4.json`](../configs/experiments/e2_uit_vsfc_topic_qwen3b_qlora_nf4.json) | `Qwen/Qwen2.5-3B-Instruct` (`aa8e7253...`) | `d7d842a3cfba0c30197ea1aa2f487a977c9112fa2fb3869f0acf8eadd3add441` |
| **B1 PhoBERT-base** | [`b1_uit_vsfc_phobert_base.json`](../configs/experiments/b1_uit_vsfc_phobert_base.json) | `vinai/phobert-base` (`ce23bbd9...`) | `8344bb5df8d72fb643afc69ea5d18fd24b66f2692d32438a0b671adebd6ec411` |
| **A1 (`r=4`, 7 mod)** | [`a1_uit_vsfc_qwen3b_qlora_nf4_r4.json`](../configs/experiments/a1_uit_vsfc_qwen3b_qlora_nf4_r4.json) | `Qwen/Qwen2.5-3B-Instruct` (`aa8e7253...`) | `e1d3115ad67b13eec4a47e0a9c57e888bed4ceb4010a264db1418809131a3580` |
| **A2 (`r=16`, 7 mod)** | [`a2_uit_vsfc_qwen3b_qlora_nf4_r16.json`](../configs/experiments/a2_uit_vsfc_qwen3b_qlora_nf4_r16.json) | `Qwen/Qwen2.5-3B-Instruct` (`aa8e7253...`) | `4d2600e2c37282de4cd3ce9084511dd817ec980a223d6eb4975a6b3bdc592e14` |
| **A3 (`r=8`, 4 Attn)** | [`a3_uit_vsfc_qwen3b_qlora_nf4_attn_only.json`](../configs/experiments/a3_uit_vsfc_qwen3b_qlora_nf4_attn_only.json) | `Qwen/Qwen2.5-3B-Instruct` (`aa8e7253...`) | `c1cfe26bca49590aeb681d848aeeb16a5c2e5116dca0adda2fff116197a91393` |
| **S1 Qwen2.5-1.5B** | [`s1_uit_vsfc_qwen1_5b_qlora_nf4.json`](../configs/experiments/s1_uit_vsfc_qwen1_5b_qlora_nf4.json) | `Qwen/Qwen2.5-1.5B-Instruct` (`989aa798...`) | `c3749b286afeae3d871ca185cf62268b68a5d772b51235236f803a887a76b3f8` |
| **S2 Qwen2.5-0.5B** | [`s2_uit_vsfc_qwen0_5b_qlora_nf4.json`](../configs/experiments/s2_uit_vsfc_qwen0_5b_qlora_nf4.json) | `Qwen/Qwen2.5-0.5B-Instruct` (`7ae55760...`) | `30163171feab9c48c8c051539dc9b2ec457bcde9849bff07943ad58f3881ba38` |

- **Dữ liệu nguồn UIT-VSFC:** `uitnlp/vietnamese_students_feedback`, revision `2d76906157232f87e9883fa37ebfc91ffdee1f83`; `dataset_fingerprint` v1 = `dcb0ab218b0778dd2f5e6f80329ebd74f384da0c1711e42f799f861d3c34ac25`; SHA-256 tập Test = `74a223204066690a2d6b6c3dac85178e8acc43b0a7f2b11e25e52d5837911e78`.
- **Gói Best Adapter E1 (3B):** `e1_qwen3b_qlora_best_adapter.zip` (`55.515.446` byte ≈ `52,94 MiB`, `archive_sha256 = 5f838acb8254efa9a3942e3b9801160c93c573349df1ea6996442c3935025273`), xem danh sách mã băm từng tệp tại [`reports/data/adapter_checksums.json`](data/adapter_checksums.json).

### 10.2. Môi trường thực nghiệm

| Thành phần | Phiên bản / Thông số đã kiểm tra |
| --- | --- |
| Hệ điều hành & Python | Windows 64-bit, Python `3.12.10` (`.venv`), `PYTHONHASHSEED=42` |
| GPU & Driver | NVIDIA GeForce RTX 4050 Laptop GPU (`6.141 MiB` VRAM, compute capability `8.9`, hỗ trợ BF16 phần cứng), Driver `621.47`, RAM `16 GB` |
| Khung học sâu & PEFT | `torch 2.10.0+cu128` (CUDA 12.8), `transformers 5.27.1`, `peft 0.22.0`, `accelerate 1.16.0`, `bitsandbytes 0.51.0`, `trl 1.20.0` |
| Dữ liệu & Kiểm định | `datasets 5.2.0`, `pandas 3.1.2`, `numpy 2.5.5`, `scikit-learn 1.10.0`, `scipy 1.18.1`, `pyarrow 26.0.1`, `matplotlib 3.11.2`, `underthesea 9.6.0` (chỉ riêng B1, ghi tại [`requirements-b1.txt`](../requirements-b1.txt)) |

### 10.3. Hướng dẫn tái lập và kiểm chứng nhanh

1. **Kiểm thử toàn bộ bộ `unittest` (CPU, ngoại tuyến):**
   ```powershell
   $env:PYTHONHASHSEED = "42"; $env:HF_HUB_OFFLINE = "1"; $env:HF_DATASETS_OFFLINE = "1"; $env:TRANSFORMERS_OFFLINE = "1"
   .\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -q
   ```
2. **Kiểm chứng tự động mọi con số trong báo cáo cuối này với `reports/data/`:**
   ```powershell
   .\.venv\Scripts\python.exe -B -X utf8 scripts/verify_report_numbers.py
   ```
3. **Khởi chạy Demo trực quan** (chế độ CPU `--mock` chạy ngay sau khi clone repo nhờ `reports/data/`, hoặc chế độ GPU sau khi giải nén `best_adapter` theo hướng dẫn trong [README.md](../README.md)):
   ```powershell
   .\.venv\Scripts\python.exe -B -X utf8 demo/app.py --mock --port 7860
   ```

### 10.4. Bảng truy nguồn số liệu

Mỗi nhóm con số chính trong báo cáo đều truy vết trực tiếp về các tệp tổng hợp đã được kiểm định SHA-256 trong [`reports/data/manifest.json`](data/manifest.json):

| Hạng mục số liệu trong báo cáo | Tệp nguồn trực tiếp trong `reports/data/` |
| --- | --- |
| E0 Zero-shot Validation (Macro-F1, Acc, per-class, throughput) | [`data/e0_zero_shot_val/metrics.json`](data/e0_zero_shot_val/metrics.json), [`data/e0_zero_shot_val/resources.json`](data/e0_zero_shot_val/resources.json) |
| E0 Five-shot Validation & đối chiếu ghép cặp E0 | [`data/e0_five_shot_val/metrics.json`](data/e0_five_shot_val/metrics.json), [`data/e0_five_shot_val/resources.json`](data/e0_five_shot_val/resources.json), [`data/e1_qlora_3b_val/paired_analysis.json`](data/e1_qlora_3b_val/paired_analysis.json) |
| E1 QLoRA (3B) Validation 3 ứng viên, Best Ep 3 & ghép cặp | [`data/e1_qlora_3b_val/metrics.json`](data/e1_qlora_3b_val/metrics.json), [`data/e1_qlora_3b_val/selection_summary.json`](data/e1_qlora_3b_val/selection_summary.json), [`data/e1_qlora_3b_val/paired_analysis.json`](data/e1_qlora_3b_val/paired_analysis.json) |
| Thông số cấu hình, tham số, thời gian & adapter E1 (3B) | [`data/e1_model_card.json`](data/e1_model_card.json), [`data/adapter_checksums.json`](data/adapter_checksums.json) |
| Đánh giá Test cuối cùng 3B (Base ZS vs E1 Best & ghép cặp) | [`data/final_test_3b/test_summary.json`](data/final_test_3b/test_summary.json), [`data/final_test_3b/base_zero_shot/resources.json`](data/final_test_3b/base_zero_shot/resources.json), [`data/final_test_3b/e1_qlora_best/resources.json`](data/final_test_3b/e1_qlora_best/resources.json) |
| B1 PhoBERT-base Validation (3 seed), Test (3 seed & ghép cặp vs E1) | [`data/b1_phobert/train_3seeds_summary.json`](data/b1_phobert/train_3seeds_summary.json), [`data/b1_phobert/official_test/b1_test_summary.json`](data/b1_phobert/official_test/b1_test_summary.json), [`data/b1_phobert/val_seed_42/metrics.json`](data/b1_phobert/val_seed_42/metrics.json) |
| Phân tích lỗi bước 18 (chuyển dịch, cặp lỗi, topic, token, 46 lỗi TT) | [`data/error_analysis/error_analysis_summary.json`](data/error_analysis/error_analysis_summary.json), [`data/error_analysis/val_e1_neutral_errors_cause_summary.csv`](data/error_analysis/val_e1_neutral_errors_cause_summary.csv) |
| Nghiên cứu cắt bỏ A0–A3 & probe phần cứng A4 (bước 19) | [`data/peft_ablation/ablation_summary.json`](data/peft_ablation/ablation_summary.json), [`data/peft_ablation/a4_bf16_feasibility.json`](data/peft_ablation/a4_bf16_feasibility.json) |
| Khảo sát quy mô 0.5B / 1.5B / 3B Validation, Test & chi phí (bước 20) | [`data/model_scale/model_scale_summary.json`](data/model_scale/model_scale_summary.json), [`data/model_scale/1_5b/official_test/test_summary.json`](data/model_scale/1_5b/official_test/test_summary.json), [`data/model_scale/0_5b/official_test/test_summary.json`](data/model_scale/0_5b/official_test/test_summary.json) |
| Thực nghiệm E2 Phân loại Chủ đề 4 lớp (Val, Test & adapter) | [`data/e2_topic/e2_topic_summary.json`](data/e2_topic/e2_topic_summary.json), [`data/e2_topic/official_test/test_summary.json`](data/e2_topic/official_test/test_summary.json), [`data/e2_topic_adapter_checksums.json`](data/e2_topic_adapter_checksums.json) |

### 10.5. Tài liệu tham khảo

1. **Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022).** *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022 (arXiv:2106.09685, 2021).
2. **Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023).** *QLoRA: Efficient Finetuning of Quantized LLMs.* Advances in Neural Information Processing Systems (NeurIPS 2023), arXiv:2305.14314.
3. **Nguyen, K. V., Nguyen, V. D., Nguyen, P. X. V., Truong, T. T. H., & Nguyen, N. L.-T. (2018).** *UIT-VSFC: Vietnamese Students' Feedback Corpus for Sentiment Analysis.* 2018 10th International Conference on Knowledge and Systems Engineering (KSE), IEEE, pp. 19–24, DOI: `10.1109/KSE.2018.8573337`.
4. **Nguyen, D. Q., & Nguyen, A. T. (2020).** *PhoBERT: Pre-trained language models for Vietnamese.* Findings of the Association for Computational Linguistics: EMNLP 2020, pp. 1037–1042.
5. **Conneau, A., Khandelwal, K., Goyal, N., Chaudhary, V., Wenzek, G., Guzmán, F., Grave, E., Ott, M., Zettlemoyer, L., & Stoyanov, V. (2020).** *Unsupervised Cross-lingual Representation Learning at Scale (XLM-R).* Proceedings of ACL 2020, pp. 8440–8451.
6. **Qwen Team / Yang, A., et al. (2024).** *Qwen2.5 Technical Report.* arXiv:2412.15115.
7. **Nguyen, P. X. V., Hong, T. T. T., Nguyen, K. V., & Nguyen, N. L.-T. (2019).** *Deep Learning versus Traditional Classifiers on Vietnamese Students' Feedback Corpus.* arXiv:1911.07223 (bản mở rộng từ NICS 2018).
8. **Luu, S. T., Nguyen, K. V., & Nguyen, N. L.-T. (2020).** *Empirical Study of Text Augmentation on Social Media Text in Vietnamese.* Proceedings of the 34th Pacific Asia Conference on Language, Information and Computation (PACLIC 34), ACL Anthology.
9. **Doan, A. L., & Luu, S. T. (2022).** *Improving Sentiment Analysis By Emotion Lexicon Approach on Vietnamese Texts.* International Conference on Asian Language Processing (IALP 2022), arXiv:2210.02063.
10. **Nguyen, D. Q., Pham, T., Tran, C., & Nguyen, L. T. (2026).** *BamiBERT: A New BERT-based Language Model for Vietnamese.* arXiv:2607.02259.
