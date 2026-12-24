# Phân tích lỗi định lượng và định tính trên UIT-VSFC (Bước 18)

**Phạm vi:** Chỉ đọc các tệp `predictions.jsonl` đã có và dữ liệu chuẩn hóa — **không huấn luyện lại, không chạy lại suy luận**. Phân tích **chính** thực hiện trên tập **Validation (`N = 1.583`)**. Toàn bộ phần phân tích trên tập **Test (`N = 3.166`)** chỉ mang tính **mô tả sau khi mô hình đã khóa**; tuyệt đối không dùng kết quả Test để điều chỉnh mô hình, siêu tham số, prompt hay ngưỡng quyết định.

**Quy ước nhãn và chỉ số:** `0 = Tiêu cực`, `1 = Trung tính`, `2 = Tích cực`. Chỉ số đánh giá chính là **Macro-F1**, theo dõi thêm Accuracy, tỷ lệ lỗi và Precision/Recall/F1 của từng lớp (đặc biệt lớp Trung tính).

---

## 1. Xác minh nguồn dữ liệu và run chính thức (`official=true`)

Tập lệnh [`scripts/analyze_errors.py`](../scripts/analyze_errors.py) quét toàn bộ thư mục con chứa `metadata.json` (đối chiếu `status="completed"`, `group != "smoke"`, `method`) kết hợp cờ `official=true` trong `metrics.json` (nơi hệ thống `ExperimentRun` lưu cờ chính thức). Mỗi nhóm thực nghiệm đều có **duy nhất 1 run chính thức** hợp lệ:

| Thực nghiệm | Tập | Tổng run tìm thấy | Run chính thức (`official=true`) | Các run loại trừ (lý do) |
| --- | --- | ---: | --- | --- |
| E0 Base Zero-shot (`Qwen2.5-3B` NF4) | Validation | 3 | `58c711ad890d4058846fb3fe97392a0a` (`group=E0`, `completed`) | `86a7310c...` (`failed` thiếu RAM), `cffe8bac...` (`group=smoke`, `official=false`) |
| E0 Base Five-shot (`Qwen2.5-3B` NF4) | Validation | 2 | `9f1784f2462845a6867165897dad0422` (`group=E0`, `completed`) | `7bc5216d...` (`group=smoke`, `official=false`) |
| E1 QLoRA Candidate Eval (`best_step=2142`) | Validation | 2 | `60cab487921447239cce6aff4b09d48b` (`method=qlora_candidate_eval`) | `aac47f9d...` (`method=qlora`, run huấn luyện không có predictions) |
| Đánh giá Test cuối cùng (một lần) | Test | 2 tệp | `official_test/base_zero_shot` & `official_test/e1_qlora_best` | Không có run trùng lặp |

Dữ liệu câu và chủ đề (`topic` 0–3) được đối chiếu nguyên vẹn theo `original_index` và `sentiment` từ `data/processed/uit_vsfc/v1/text/validation.parquet` (1.583 mẫu) và `data/raw/uit_vsfc/default/test/0000.parquet` (3.166 mẫu, chỉ đọc). Toàn bộ các tổng hợp ghép cặp được kiểm chứng **khớp tuyệt đối (sai số 0)** với `paired_analysis.json` (Validation) và `test_summary.json` (Test) đã khóa trước đó.

---

## 2. Ma trận chuyển dịch theo từng lớp (`đúng→đúng`, `sai→đúng`, `đúng→sai`, `sai→sai`)

### 2.1. Tập Validation — Phân tích chính (`N = 1.583`)

Số liệu tổng cộng dùng lại trực tiếp từ `paired_analysis.json` (`Δ Macro-F1 = +15,4659` điểm, CI 95% bootstrap 10.000 lần seed 42: `[+12,0926; +18,9660]`, McNemar hai phía `p = 6,20197e-46`):

| Lớp thật (Support) | Đúng → Đúng | Sai → Đúng (Cải thiện) | Đúng → Sai (Suy giảm) | Sai → Sai (Cùng nhãn / Khác nhãn) | Tăng ròng | Đổi dự đoán | Recall Base (%) | Recall E1 (%) | Δ Recall (điểm %) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0 — Tiêu cực** (705) | 506 | **178** | 9 | 12 (11 / 1) | **+169** | 188 | 73,05 | 97,02 | **+23,97** |
| **1 — Trung tính** (73) | 30 | **14** | 3 | 26 (20 / 6) | **+11** | 23 | 45,21 | 60,27 | **+15,07** |
| **2 — Tích cực** (805) | 756 | **24** | 4 | 21 (18 / 3) | **+20** | 31 | 94,41 | 96,89 | **+2,48** |
| **Tổng cộng** (1.583) | **1.292** | **216** | **16** | **59 (49 / 10)** | **+200** | **242** | **82,63** | **95,26** | **+12,63** |

**Đối chứng bổ sung: E0 Five-shot → E1 QLoRA trên Validation** (khớp tuyệt đối `paired_analysis.json["comp_few"]`, `Δ Macro-F1 = +15,3107` điểm, McNemar `p = 1,09318e-37`):

| Lớp thật (Support) | Đúng → Đúng | Sai → Đúng (Cải thiện) | Đúng → Sai (Suy giảm) | Sai → Sai (Cùng / Khác) | Tăng ròng | Recall Five-shot (%) | Recall E1 (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0 — Tiêu cực** (705) | 525 | 159 | 6 | 15 (14 / 1) | +153 | 75,32 | 97,02 |
| **1 — Trung tính** (73) | 41 | 3 | 12 | 17 (15 / 2) | −9 | 72,60 | 60,27 |
| **2 — Tích cực** (805) | 737 | 43 | 5 | 20 (18 / 2) | +38 | 92,17 | 96,89 |
| **Tổng cộng** (1.583) | **1.303** | **205** | **23** | **52 (47 / 5)** | **+182** | **83,77** | **95,26** |

**Nhận xét chính trên Validation:**
1. **Động lực cải thiện áp đảo nằm ở lớp Tiêu cực:** 178/216 mẫu cải thiện (`82,41%`) thuộc lớp `0 — Tiêu cực`, giúp Recall Tiêu cực nhảy vọt từ `73,05%` lên `97,02%` (`+23,97` điểm) với chỉ `9` mẫu suy giảm.
2. **Độ khó cốt lõi nằm ở vùng `Sai → Sai` của lớp Trung tính:** Có tới `26/73` mẫu Trung tính (`35,62%`) bị **cả Base Zero-shot lẫn E1 đoán sai** (trong đó `20` mẫu hai mô hình cùng đoán về cùng một nhãn khác).
3. **Khác biệt bản chất giữa Five-shot và E1 ở lớp Trung tính:** Five-shot đạt Recall Trung tính cao hơn E1 (`72,60%` vs `60,27%`, khiến E1 bị `−9` mẫu đúng ròng riêng trên hàng nhãn thật `1`), nhưng Five-shot trả giá bằng **162 dương tính giả Trung tính** (Precision chỉ `24,65%`, F1 `36,81%`), trong khi E1 cắt mạnh FP Trung tính xuống còn **17 mẫu** (Precision `72,13%`, F1 `65,67%`).

### 2.2. Tập Test — Mô tả sau khi khóa mô hình (`N = 3.166`)

Số liệu tổng cộng khớp tuyệt đối `test_summary.json["paired_comparison"]` (`Δ Macro-F1 = +14,7355` điểm, CI 95% `[+12,1440; +17,3495]`, McNemar `p = 1,56373e-79`):

| Lớp thật (Support) | Đúng → Đúng | Sai → Đúng (Cải thiện) | Đúng → Sai (Suy giảm) | Sai → Sai (Cùng / Khác) | Tăng ròng | Đổi dự đoán | Recall Base (%) | Recall E1 (%) | Δ Recall (điểm %) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0 — Tiêu cực** (1.409) | 1.023 | **341** | 10 | 35 (29 / 6) | **+331** | 357 | 73,31 | 96,81 | **+23,49** |
| **1 — Trung tính** (167) | 55 | **35** | 13 | 64 (54 / 10) | **+22** | 58 | 40,72 | 53,89 | **+13,17** |
| **2 — Tích cực** (1.590) | 1.468 | **58** | 24 | 40 (36 / 4) | **+34** | 86 | 93,84 | 95,97 | **+2,14** |
| **Tổng cộng** (3.166) | **2.546** | **434** | **47** | **139 (119 / 20)** | **+387** | **501** | **81,90** | **94,13** | **+12,22** |

Cấu trúc chuyển dịch trên Test nhất quán cao với Validation: lớp Tiêu cực đóng góp `341/434` (`78,57%`) tổng số mẫu cải thiện với tỷ lệ cải thiện/suy giảm `34,1 : 1`, còn lớp Trung tính có tỷ lệ `Sai → Sai` cao nhất (`64/167 = 38,32%`, trong đó `54` mẫu hai mô hình cùng đoán nhầm về cùng một cực tính).

---

## 3. Phân tích lỗi của E1 theo cặp `(nhãn thật → dự đoán)`

Không có đầu ra không hợp lệ (`invalid_count = 0`) trên cả Validation và Test.

### 3.1. Validation (`75` lỗi E1 / `1.583` mẫu, tỷ lệ lỗi `4,74%` so với `17,37%` ở Base Zero-shot)

| Cặp lỗi (Nhãn thật → Dự đoán) | E1 QLoRA (mẫu) | Tỷ trọng trong lỗi E1 (%) | Tỷ lệ trong lớp thật (%) | Base Zero-shot (mẫu) | Base Five-shot (mẫu) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Tích cực → Tiêu cực** (`2 → 0`) | **18** | 24,00% | 2,24% | 20 | 16 |
| **Trung tính → Tích cực** (`1 → 2`) | **16** | 21,33% | **21,92%** | 25 | 16 |
| **Trung tính → Tiêu cực** (`1 → 0`) | **13** | 17,33% | **17,81%** | 15 | 4 |
| **Tiêu cực → Tích cực** (`0 → 2`) | **11** | 14,67% | 1,56% | 171 | 59 |
| **Tiêu cực → Trung tính** (`0 → 1`) | **10** | 13,33% | 1,42% | 19 | 115 |
| **Tích cực → Trung tính** (`2 → 1`) | **7** | 9,33% | 0,87% | 25 | 47 |
| **Tổng cộng** | **75** | **100,00%** | — | **275** | **257** |

### 3.2. Test — Mô tả sau khi khóa mô hình (`186` lỗi E1 / `3.166` mẫu, tỷ lệ lỗi `5,87%` so với `18,10%` ở Base Zero-shot)

| Cặp lỗi (Nhãn thật → Dự đoán) | E1 QLoRA (mẫu) | Tỷ trọng trong lỗi E1 (%) | Tỷ lệ trong lớp thật (%) | Base Zero-shot (mẫu) |
| --- | ---: | ---: | ---: | ---: |
| **Trung tính → Tích cực** (`1 → 2`) | **46** | **24,73%** | **27,54%** | 56 |
| **Tích cực → Tiêu cực** (`2 → 0`) | **41** | 22,04% | 2,58% | 43 |
| **Trung tính → Tiêu cực** (`1 → 0`) | **31** | **16,67%** | **18,56%** | 43 |
| **Tiêu cực → Tích cực** (`0 → 2`) | **28** | 15,05% | 1,99% | 327 |
| **Tích cực → Trung tính** (`2 → 1`) | **23** | 12,37% | 1,45% | 55 |
| **Tiêu cực → Trung tính** (`0 → 1`) | **17** | 9,14% | 1,21% | 49 |
| **Tổng cộng** | **186** | **100,00%** | — | **573** |

**Điểm mấu chốt về lỗi theo cặp:**
- E1 gần như xóa sổ điểm yếu lớn nhất của Base Zero-shot là nhầm `Tiêu cực → Tích cực` (giảm từ `171 → 11` trên Validation, tức giảm `93,6%`; và từ `327 → 28` trên Test, giảm `91,4%`).
- Khi lỗi ở hai lớp lớn đã thu hẹp, **lớp Trung tính trở thành tâm điểm của phần lớn lỗi còn lại**:
  - Trên **Validation**: **29 mẫu FN Trung tính** (`13` mẫu `1→0` + `16` mẫu `1→2`) và **17 mẫu FP Trung tính** (`10` mẫu `0→1` + `7` mẫu `2→1`), hợp lại bằng **46/75 = 61,33%** tổng số lỗi của E1.
  - Trên **Test (mô tả)**: **77 mẫu FN Trung tính** (`31` mẫu `1→0` + `46` mẫu `1→2`) và **40 mẫu FP Trung tính** (`17` mẫu `0→1` + `23` mẫu `2→1`), hợp lại bằng **117/186 = 62,90%** tổng số lỗi của E1.
- Cặp lỗi không liên quan Trung tính lớn nhất của E1 là **`Tích cực → Tiêu cực` (`2→0`)** (`18` mẫu Val, `41` mẫu Test) — gần như không giảm so với Base Zero-shot (`20` Val, `43` Test). Nguyên nhân sẽ thấy rõ ở Mục 6: một phần câu góp ý xây dựng có nhãn gốc Tích cực bị kéo về Tiêu cực do thiên lệch câu góp ý trong tập huấn luyện.

---

## 4. Phân tích lỗi theo chủ đề (`topic` 0–3) và độ dài token

### 4.1. Theo chủ đề (`topic` 0–3)

Ánh xạ chủ đề UIT-VSFC (Nguyen và cộng sự, KSE 2018): `0 = Giảng viên`, `1 = Chương trình đào tạo`, `2 = Cơ sở vật chất`, `3 = Khác`.

![Phân tích lỗi theo chủ đề Topic 0-3](../figures/34_error_by_topic.png)

**Validation (Phân tích chính, `N = 1.583`):**

| Chủ đề | Số mẫu (`0 / 1 / 2`) | Lỗi Base (%) | Lỗi E1 (mẫu, %) | F1 Trung tính Base (%) | F1 Trung tính E1 (%) | TP / FP / FN Trung tính (E1) | Macro-F1 E1 (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0 — Giảng viên** | 1.151 (`405 / 32 / 714`) | 13,21% | 50 (**4,34%**) | 18,75% | **42,31%** | `11 / 9 / 21` | 78,56% |
| **1 — Chương trình đào tạo** | 267 (`196 / 14 / 57`) | 30,71% | 16 (**5,99%**) | 43,75% | **72,00%** | `9 / 2 / 5` | 86,14% |
| **2 — Cơ sở vật chất** | 70 (`69 / 1 / 0`) | 35,71% | 0 (**0,00%**) | 40,00% | **100,00%** | `1 / 0 / 0` | 66,67%\* |
| **3 — Khác** | 95 (`35 / 26 / 34`) | 16,84% | 9 (**9,47%**) | 77,55% | **83,64%** | `23 / 6 / 3` | 90,11% |

*\*Ghi chú: Topic 2 trên Validation không có mẫu lớp `2 — Tích cực` (`69 / 1 / 0`), nên trung bình cố định 3 lớp bằng `(100 + 100 + 0)/3 = 66,67%`, còn Macro-F1 tính trên 2 lớp hiện diện là **100,00%** (đúng 70/70 mẫu).*

**Test (Mô tả sau khi khóa mô hình, `N = 3.166`):**

| Chủ đề | Số mẫu (`0 / 1 / 2`) | Lỗi Base (%) | Lỗi E1 (mẫu, %) | F1 Trung tính Base (%) | F1 Trung tính E1 (%) | TP / FP / FN Trung tính (E1) | Macro-F1 E1 (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0 — Giảng viên** | 2.290 (`791 / 74 / 1425`) | 11,83% | 103 (**4,50%**) | 38,71% | **54,40%** | `34 / 17 / 40` | 82,49% |
| **1 — Chương trình đào tạo** | 572 (`416 / 47 / 109`) | 36,89% | 58 (**10,14%**) | 37,84% | **50,00%** | `20 / 13 / 27` | 76,17% |
| **2 — Cơ sở vật chất** | 145 (`138 / 2 / 5`) | 29,66% | 3 (**2,07%**) | 57,14% | **50,00%** | `1 / 1 / 1` | 76,43% |
| **3 — Khác** | 159 (`64 / 44 / 51`) | 30,19% | 22 (**13,84%**) | 45,45% | **79,55%** | `35 / 9 / 9` | 85,64% |

**Nhận xét theo chủ đề:**
- **Cơ sở vật chất (`topic=2`)** có mức giảm lỗi ngoạn mục nhất: Base Zero-shot sai tới `35,71%` (Val) và `29,66%` (Test) vì đa số câu là đề nghị sửa chữa/nâng cấp thiết bị (`98,6%` Val và `95,2%` Test là Tiêu cực), nhưng E1 đưa tỷ lệ lỗi về `0,00%` (Val) và `2,07%` (Test).
- **Giảng viên (`topic=0`)** chiếm hơn `72%` dữ liệu, tỷ lệ lỗi tổng thể thấp (`4,34%` Val, `4,50%` Test) nhưng lại là **nút thắt lớn nhất của lớp Trung tính trên Validation (`F1 = 42,31%`, Recall chỉ `34,38%`, bỏ sót `21/32` mẫu)** — vì nhận xét về giảng viên chứa nhiều sắc thái ranh giới, mô tả phong cách giảng dạy và khen–chê pha trộn.
- **Khác (`topic=3`)** có tỷ trọng mẫu Trung tính rất cao (`27,4%` Val, `27,7%` Test — đa phần là câu khuôn mẫu ngắn như *"không có ý kiến"*, *"bình thường"*) nên **F1 Trung tính cao nhất** (`83,64%` Val, `79,55%` Test), nhưng tỷ lệ lỗi tổng thể lại cao nhất (`9,47%` Val, `13,84%` Test) do nhiều câu dị biệt, câu ngắn thiếu ngữ cảnh và chuỗi ẩn danh (`wzjwz...`).
- **Chương trình đào tạo (`topic=1`)** có độ sụt giảm rõ hơn khi chuyển từ Validation sang Test (lỗi từ `5,99%` lên `10,14%`; F1 Trung tính từ `72,00%` xuống `50,00%`).

### 4.2. Theo độ dài token đầu vào (`input_tokens` của Qwen2.5-3B-Instruct)

Để nhất quán 100% giữa Validation và Test mà không chạy lại tokenizer, phân tích sử dụng trực tiếp trường `input_tokens` ghi sẵn trong `predictions.jsonl` — là độ dài chuỗi suy luận Qwen2.5-3B-Instruct (gồm khung prompt Zero-shot cố định **~65 token** cộng số token của phản hồi). Ta chia thành 4 khoảng phản ánh phân vị thực tế của Validation (`P25=74`, `P50=78`, `P75=84`, `P90=93`, `max=232`).

![Phân tích lỗi theo độ dài chuỗi đầu vào token Qwen](../figures/34_error_by_token_length.png)

**Validation (Phân tích chính, `N = 1.583`):**

| Nhóm `input_tokens` (ước lượng token phản hồi) | Số mẫu (%) | Lỗi Base (%) | Lỗi E1 (mẫu, %) | Support TT | F1 TT Base (%) | F1 TT E1 (%) | TP / FP / FN TT (E1) | Macro-F1 E1 (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `<=75` (~≤10 token) | 571 (36,07%) | 13,13% | 28 (4,90%) | **48** | 54,37% | **74,73%** | `34 / 9 / 14` | 89,44% |
| `76-82` (~11–17 token) | 548 (34,62%) | 17,15% | 29 (**5,29%**) | 13 | 13,79% | **41,67%** | `5 / 6 / 8` | 77,71% |
| `83-95` (~18–30 token) | 337 (21,29%) | 19,58% | 14 (4,15%) | 8 | 33,33% | **46,15%** | `3 / 2 / 5` | 79,92% |
| `>=96` (~≥31 token) | 127 (8,02%) | **31,50%** | 4 (**3,15%**) | 4 | 33,33% | **66,67%** | `2 / 0 / 2` | 86,66% |

**Test (Mô tả sau khi khóa mô hình, `N = 3.166`):**

| Nhóm `input_tokens` | Số mẫu (%) | Lỗi Base (%) | Lỗi E1 (mẫu, %) | Support TT | F1 TT Base (%) | F1 TT E1 (%) | TP / FP / FN TT (E1) | Macro-F1 E1 (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `<=75` | 1.122 (35,44%) | 14,44% | 70 (6,24%) | **93** | 53,73% | **71,82%** | `65 / 23 / 28` | 87,72% |
| `76-82` | 1.052 (33,23%) | 18,63% | 67 (**6,37%**) | 45 | 23,40% | **48,65%** | `18 / 11 / 27` | 79,63% |
| `83-95` | 707 (22,33%) | 20,23% | 40 (5,66%) | 25 | 16,22% | **33,33%** | `6 / 5 / 19` | 75,00% |
| `>=96` | 285 (9,00%) | **25,26%** | 9 (**3,16%**) | 4 | 0,00% | **33,33%** | `1 / 1 / 3` | 75,20% |

**Đối chiếu theo số đơn vị tách theo khoảng trắng (`whitespace_units`, phân biệt rõ với số token Qwen theo `AGENTS.md`):** Xu hướng trên `error_by_whitespace_length.csv` hoàn toàn tương đồng: ở nhóm câu ngắn `<=10` đơn vị khoảng trắng (tập trung `52/73` mẫu Trung tính Val và `110/167` Test), E1 đạt F1 Trung tính `72,73%` (Val) và `69,52%` (Test); ở nhóm câu trung bình `11–17` và `18–30` đơn vị khoảng trắng, F1 Trung tính giảm mạnh xuống `43,48%` và `25,00%` (Val) / `48,28%` và `24,00%` (Test); còn ở nhóm câu dài `>=31` đơn vị khoảng trắng, tỷ lệ lỗi tổng thể thấp nhất (`1,18%` Val, `3,49%` Test).

**Nhận xét theo độ dài:**
1. **Hiệu ứng đảo ngược hoàn toàn giữa Base Zero-shot và E1 trên câu dài:** Với Base Zero-shot, câu càng dài tỷ lệ lỗi càng **tăng đơn điệu** (`13,13% → 31,50%` trên Val; `14,44% → 25,26%` trên Test) vì phản hồi dài chứa nhiều chi tiết góp ý/ngữ cảnh phức tạp. Ngược lại, **E1 QLoRA càng có thêm ngữ cảnh càng phân loại chính xác hơn**: nhóm dài nhất (`>=96 token`) đạt tỷ lệ lỗi thấp nhất (`3,15%` Val và `3,16%` Test — giảm ~8–10 lần so với Zero-shot). Điều này củng cố quyết định nghiên cứu **không cắt bỏ văn bản dài vượt ngưỡng IQR**.
2. **Lớp Trung tính khó nhất ở câu độ dài trung bình (`76–95` input_tokens):** Hơn một nửa mẫu Trung tính nằm ở nhóm ngắn `<=75` (dễ nhận diện hơn nhờ các câu mẫu ngắn, F1 `71,8–74,7%`). Khi câu Trung tính dài ở mức trung bình (`76–95` token), nội dung thường là tường thuật sự kiện hoặc góp ý có sắc thái hai mặt nên F1 Trung tính rớt xuống vùng `33–49%`.

---

## 5. Phân tích định tính toàn bộ 46 lỗi lớp Trung tính của E1 trên Validation

> [!NOTE]
> **Tuyên bố minh bạch về gán nhãn định tính:** Toàn bộ bảng gán mã nguyên nhân `(a)–(f)` và cột lý do dưới đây là **phân loại thủ công ban đầu do agent thực hiện** trên tập Validation, **cần người dùng rà soát và thẩm định lại** trước khi đưa vào bản báo cáo cuối cùng. Nhóm mã `(d) Nhãn gốc có thể chưa nhất quán` chỉ phản ánh các trường hợp cần đối chiếu ngữ cảnh/quy ước gán nhãn và **không khẳng định nhãn gốc của bộ dữ liệu UIT-VSFC là sai**.

Phạm vi bao gồm **100% lỗi liên quan lớp Trung tính của E1 trên Validation (`46/46` mẫu)**, tách rõ **29 mẫu âm tính giả (`FN`: nhãn thật `1`, E1 đoán `0` hoặc `2`)** và **17 mẫu dương tính giả (`FP`: nhãn thật `0` hoặc `2`, E1 đoán `1`)**.

### 5.1. Tổng hợp phân bố mã nguyên nhân `(a)–(f)`

| Mã | Nhóm nguyên nhân | FN Trung tính (`n=29`) | Tỷ lệ FN (%) | FP Trung tính (`n=17`) | Tỷ lệ FP (%) | Tổng (`n=46`) | Tỷ lệ tổng (%) |
| :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **(a)** | Câu có cả khen và chê | 3 | 10,34% | 1 | 5,88% | **4** | 8,70% |
| **(b)** | Câu mô tả sự kiện nhưng có từ cảm xúc | 8 | 27,59% | 5 | 29,41% | **13** | **28,26%** |
| **(c)** | Đề xuất/góp ý trung lập | 3 | 10,34% | 0 | 0,00% | **3** | 6,52% |
| **(d)** | Nhãn gốc có thể chưa nhất quán | 9 | **31,03%** | 1 | 5,88% | **10** | **21,74%** |
| **(e)** | Viết tắt/không dấu/sai chính tả hoặc ký hiệu mã hóa | 2 | 6,90% | 4 | 23,53% | **6** | 13,04% |
| **(f)** | Khác (thiếu ngữ cảnh, cụm cụt, bẫy phủ định ngắn) | 4 | 13,79% | 6 | **35,29%** | **10** | **21,74%** |
| | **Tổng cộng** | **29** | **100,00%** | **17** | **100,00%** | **46** | **100,00%** |

**Tổng hợp định tính nổi bật:**
- **Ba nhóm lớn nhất chiếm 71,74% (33/46) tổng số lỗi Trung tính:** `(b)` câu mô tả sự kiện có từ/ngữ cảnh gợi cảm xúc (`28,26%`), `(d)` ranh giới nhãn gốc có thể chưa nhất quán (`21,74%`, tập trung mạnh ở FN — tới `9/29` mẫu mà cả Zero-shot, Five-shot và E1 thường đồng thuận về cùng một cực tính), và `(f)` câu/cụm quá ngắn bị tách khỏi ngữ cảnh (`21,74%`, chiếm `35,29%` nhóm FP).
- **Nhóm `(e)` phát hiện một đặc thù kỹ thuật quan trọng của UIT-VSFC:** Bộ dữ liệu chứa các chuỗi ẩn danh tên giảng viên (`wzjwz144`, `wzjwz260`) và chuỗi mã hóa ký hiệu/biểu tượng cảm xúc (`doubledot`, `fraction`, `coloncontemn`), khiến mô hình ngôn ngữ khó giải mã sắc thái thực tế (ví dụ `10 fraction 10` hàm ý điểm 10/10 ở mẫu `941`).
- **Ranh giới chồng lấn rõ rệt trên nhóm câu *"chưa từng gặp / không học giảng viên này"*:** Các mẫu `718`, `885` mang nhãn gốc `1 — Trung tính`, trong khi các mẫu có nội dung gần như tương đương (`374`, `1220`, `1518`) mang nhãn gốc `0 — Tiêu cực`.

### 5.2. Bảng chi tiết 29 mẫu FN Trung tính (`nhãn thật = 1`, E1 dự đoán `≠ 1`)

| # | Index | Hướng E1 | Z / F | Topic | Tok | Câu gốc (Validation v1) | Mã | Lý do (agent gán thủ công, cần rà soát) |
| ---: | ---: | :---: | :---: | :---: | ---: | --- | :---: | --- |
| 1 | 30 | `1→0` | `0 / 1` | 0 | 83 | thầy cho tự tìm hiểu , và tự tìm hiểu khác với hiểu được vấn đề . | d | Nội dung phản ánh sự bất cập giữa 'tự tìm hiểu' và 'hiểu được vấn đề', sắc thái phê bình rõ (Zero-shot và E1 đều đoán Tiêu cực); nhãn gốc Trung tính có thể chưa nhất quán. |
| 2 | 87 | `1→0` | `0 / 1` | 1 | 82 | được 200 điểm là đươc 1 điểm quá trình . | e | Câu mô tả quy định cộng điểm quá trình kèm lỗi thiếu dấu ('đươc'); thiếu từ cảm xúc rõ nhưng E1 và Zero-shot dự đoán Tiêu cực. |
| 3 | 117 | `1→2` | `2 / 2` | 0 | 70 | sự nhiệt tình . | d | Cụm từ khen trực tiếp ('sự nhiệt tình'), cả Zero-shot, Five-shot và E1 đều dự đoán Tích cực; nhãn gốc Trung tính có thể chưa nhất quán hoặc do tách câu khỏi ngữ cảnh. |
| 4 | 154 | `1→0` | `1 / 1` | 3 | 91 | theo như danh sách phòng đào tạo đưa xuống , lớp học có gần 140 sinh viên đăng kí . | b | Mô tả sĩ số lớp lớn ('gần 140 sinh viên'), gợi bối cảnh phàn nàn lớp đông trong dữ liệu huấn luyện nên E1 dự đoán Tiêu cực (Zero-shot và Five-shot đúng Trung tính). |
| 5 | 156 | `1→2` | `2 / 1` | 0 | 76 | giảng viên giảng dạy theo đúng quy trình . | b | Mô tả sự kiện tuân thủ kế hoạch nhưng cụm 'đúng quy trình' mang sắc thái đánh giá tích cực nên E1 và Zero-shot dự đoán Tích cực. |
| 6 | 400 | `1→2` | `2 / 2` | 0 | 96 | thầy cho cả lớp tranh luận về các quy luật , các cặp phạm trù , các nguyên lý của chủ nghĩa mác - lênin . | b | Tường thuật hoạt động cho lớp tranh luận học thuật; từ 'tranh luận' gắn với dạy học tương tác nên cả ba mô hình đều dự đoán Tích cực. |
| 7 | 469 | `1→2` | `2 / 1` | 0 | 89 | mỗi người giảng viên đều có một phương pháp dạy khác nhau và trình bày bài tập cũng khác nhau . | b | Nhận xét khách quan về sự đa dạng phương pháp giảng dạy nhưng có cụm từ về phương pháp dạy học dễ liên tưởng tích cực (E1 và Zero-shot đoán Tích cực). |
| 8 | 532 | `1→0` | `2 / 1` | 1 | 73 | mở rộng hệ thống bài giảng . | c | Đề xuất trung lập nhằm bổ sung học liệu ('mở rộng hệ thống bài giảng'); E1 chịu ảnh hưởng từ các câu góp ý mang nhãn Tiêu cực trong Train. |
| 9 | 541 | `1→0` | `0 / 0` | 1 | 82 | trong một khoảng thời gian ngắn không thể vừa tìm hiểu vừa làm được . | d | Nêu rõ khó khăn về quỹ thời gian ('không thể vừa tìm hiểu vừa làm được'), cả ba mô hình đều dự đoán Tiêu cực; nhãn gốc Trung tính có thể chưa nhất quán. |
| 10 | 548 | `1→2` | `0 / 2` | 0 | 85 | em chưa bao giờ gặp giáo viên như vậy trong suốt 3 năm năm đại học . | f | Câu cảm thán thiếu cực tính tường minh nếu tách khỏi ngữ cảnh (có thể khen hoặc chê, kèm lặp từ 'năm năm'); Zero-shot đoán Tiêu cực còn E1 đoán Tích cực. |
| 11 | 569 | `1→0` | `0 / 1` | 3 | 102 | hiện nay theo em nhận thấy , trong khi lúc học thì sinh viên chỉ được học về doubledot kỹ năng ghi chép , kỹ tổ chức cuộc họp . | e | Mô tả nội dung học kèm cụm giới hạn 'chỉ được học', chứa token mã hóa dấu câu 'doubledot' và lỗi thiếu từ ('kỹ tổ chức') khiến E1 và Zero-shot đoán Tiêu cực. |
| 12 | 610 | `1→0` | `0 / 0` | 1 | 72 | môn học rất khó hiểu . | d | Đánh giá tiêu cực trực tiếp ('môn học rất khó hiểu'), cả ba mô hình đều dự đoán Tiêu cực; nhãn gốc Trung tính có thể chưa nhất quán. |
| 13 | 618 | `1→2` | `2 / 2` | 0 | 70 | có hài lòng . | d | Câu khẳng định hài lòng trực tiếp ('có hài lòng'), cả ba mô hình đều dự đoán Tích cực; nhãn gốc Trung tính có thể chưa nhất quán. |
| 14 | 718 | `1→0` | `0 / 1` | 0 | 80 | giáo viên không đến lớp bữa nào nên em không biết nhận xét . | b | Nêu lý do không biết nhận xét nhưng chứa sự kiện tiêu cực mạnh ('giáo viên không đến lớp bữa nào') nên E1 và Zero-shot dự đoán Tiêu cực. |
| 15 | 726 | `1→2` | `2 / 2` | 0 | 72 | thầy dạy đủ để thi . | a | Sắc thái pha trộn ở vùng ranh giới: vừa đạt mức tối thiểu ('đủ để thi') vừa ngụ ý chưa vượt trội; cả ba mô hình đều nghiêng về Tích cực. |
| 16 | 836 | `1→2` | `2 / 2` | 0 | 71 | giảng viên dạy được . | a | Đánh giá ranh giới khen nhẹ / bình thường ('dạy được'), vừa chấp nhận được vừa chưa nổi bật; cả ba mô hình đều dự đoán Tích cực. |
| 17 | 837 | `1→2` | `2 / 2` | 0 | 74 | em cảm ơn thầy nhiều ạ . | d | Lời cảm ơn trực tiếp mang sắc thái tích cực rõ ('em cảm ơn thầy nhiều ạ'), cả ba mô hình đều dự đoán Tích cực; nhãn gốc Trung tính có thể chưa nhất quán. |
| 18 | 855 | `1→2` | `1 / 1` | 3 | 70 | nhanh . | f | Chỉ gồm một từ đơn ('nhanh .') thiếu hoàn toàn ngữ cảnh; Zero-shot và Five-shot giữ đúng Trung tính nhưng E1 đẩy sang Tích cực. |
| 19 | 885 | `1→0` | `0 / 0` | 0 | 75 | em không học giáo viên này ạ ! | f | Phản hồi ngoài phạm vi đánh giá ('em không học giáo viên này ạ !'); phủ định 'không' kèm dấu chấm than khiến cả ba mô hình đều dự đoán Tiêu cực. |
| 20 | 985 | `1→2` | `2 / 2` | 0 | 72 | sự nhiệt tình của cô . | d | Cụm từ nêu điểm tích cực trực tiếp ('sự nhiệt tình của cô'), cả ba mô hình đều dự đoán Tích cực; nhãn gốc Trung tính có thể chưa nhất quán. |
| 21 | 1060 | `1→2` | `2 / 2` | 1 | 79 | điều này tạo cho sinh viên sự chủ động trong học tập . | b | Mô tả hệ quả tích cực ('tạo cho sinh viên sự chủ động') có thể bị tách từ đoạn dài; chứa cụm từ giàu sắc thái tích cực nên cả ba mô hình đều đoán Tích cực. |
| 22 | 1107 | `1→2` | `0 / 1` | 0 | 81 | giáo viên trao đổi với sinh viên hoàn toàn bằng tiếng anh . | b | Mô tả sự kiện trao đổi hoàn toàn bằng tiếng Anh; thường đi kèm đánh giá khen chuyên môn trong dữ liệu nên E1 đoán Tích cực (Zero-shot đoán Tiêu cực). |
| 23 | 1110 | `1→2` | `1 / 1` | 0 | 75 | cách ứng dụng lý thuyết vào thực tế . | f | Cụm danh từ cụt thiếu vị ngữ đánh giá ('cách ứng dụng lý thuyết vào thực tế'); Zero-shot và Five-shot đúng Trung tính nhưng E1 liên tưởng ngữ cảnh khen. |
| 24 | 1254 | `1→2` | `2 / 2` | 0 | 72 | thầy có kiến thức nhiều . | d | Câu khen trực tiếp về chuyên môn ('thầy có kiến thức nhiều'), cả ba mô hình đều dự đoán Tích cực; nhãn gốc Trung tính có thể chưa nhất quán. |
| 25 | 1280 | `1→2` | `2 / 2` | 0 | 72 | cảm ơn thầy rất nhiều . | d | Lời cảm ơn trực tiếp ('cảm ơn thầy rất nhiều'), cả ba mô hình đều dự đoán Tích cực; nhãn gốc Trung tính có thể chưa nhất quán. |
| 26 | 1357 | `1→0` | `2 / 2` | 0 | 81 | tăng tính thực tế trong các đồ án hơn một chút là tuyệt vời . | a | Kết hợp góp ý thiếu sót ('tăng tính thực tế... hơn một chút') với lời khen giả định ('là tuyệt vời'); Zero-shot/Five-shot đoán Tích cực còn E1 đoán Tiêu cực. |
| 27 | 1409 | `1→0` | `2 / 2` | 0 | 93 | áp dụng một vài phương pháp học trao đổi mới trên internet thay vì dựa vào lý thuyết trên sách vở nhiều . | c | Đề xuất đổi mới phương pháp học tập ('áp dụng... thay vì dựa vào lý thuyết nhiều'); cấu trúc góp ý giống nhiều mẫu nhãn Tiêu cực trong Train khiến E1 đoán Tiêu cực. |
| 28 | 1465 | `1→0` | `0 / 0` | 0 | 71 | dạy gì thi đó . | b | Mô tả ngắn gọn cách ra đề ('dạy gì thi đó'), thiếu tính từ cảm xúc rõ nhưng dễ gợi hàm ý rập khuôn nên cả ba mô hình đều dự đoán Tiêu cực. |
| 29 | 1539 | `1→0` | `2 / 1` | 0 | 81 | đưa slide , bài tập lên moodle để sinh viên tham khảo . | c | Đề xuất trung lập về việc đăng slide và bài tập lên Moodle; E1 áp dụng thiên lệch câu góp ý sang Tiêu cực từ tập Train. |

### 5.3. Bảng chi tiết 17 mẫu FP Trung tính (`nhãn thật ≠ 1`, E1 dự đoán `= 1`)

| # | Index | Hướng E1 | Z / F | Topic | Tok | Câu gốc (Validation v1) | Mã | Lý do (agent gán thủ công, cần rà soát) |
| ---: | ---: | :---: | :---: | :---: | ---: | --- | :---: | --- |
| 1 | 52 | `2→1` | `1 / 1` | 1 | 82 | đề cập về tính thực tế , liên quan của hệ thống kiến thức . | f | Cụm mô tả thiếu chủ ngữ và từ cảm xúc tường minh (dạng liệt kê ý); cả ba mô hình đều dự đoán Trung tính trong khi nhãn gốc là Tích cực. |
| 2 | 113 | `0→1` | `1 / 1` | 0 | 79 | chủ yếu dựa vào năng lực tự học của sinh viên . | b | Mô tả khách quan phương thức học ('chủ yếu dựa vào năng lực tự học'), không có từ phê phán trực tiếp; cả ba mô hình đều đoán Trung tính (nhãn gốc Tiêu cực). |
| 3 | 161 | `0→1` | `1 / 1` | 0 | 74 | thầy khá hiền , ít nói . | a | Hai đặc điểm trái chiều cảm nhận ('khá hiền' thiên tích cực, 'ít nói' dễ xem là hạn chế khi giảng); cả ba mô hình đều chọn Trung tính (nhãn gốc Tiêu cực). |
| 4 | 222 | `0→1` | `1 / 1` | 0 | 75 | cách giảng của thầy hơi đều và chậm . | b | Mô tả nhịp độ giảng với sắc thái giảm nhẹ ('hơi đều và chậm'), không có từ chê gay gắt nên cả ba mô hình đều đoán Trung tính (nhãn gốc Tiêu cực). |
| 5 | 374 | `0→1` | `0 / 1` | 3 | 92 | chưa từng gặp giảng viên wzjwz144 ở môn thực hành thiết bị mạng và truyền thông đa phương tiện . | e | Nêu chưa từng gặp giảng viên kèm chuỗi ẩn danh 'wzjwz144'; tương tự mẫu 718/885 có nhãn Trung tính nên E1 và Five-shot đoán Trung tính (nhãn gốc Tiêu cực). |
| 6 | 380 | `2→1` | `1 / 1` | 0 | 73 | quay video quá trình dạy . | f | Cụm động từ quá ngắn chỉ nêu hoạt động ('quay video quá trình dạy'), thiếu từ đánh giá khen/chê; cả ba mô hình đều đoán Trung tính (nhãn gốc Tích cực). |
| 7 | 590 | `2→1` | `1 / 1` | 3 | 72 | có nhiều trò chơi nhỏ . | b | Mô tả hoạt động lớp học ('có nhiều trò chơi nhỏ') không có tính từ đánh giá trực tiếp; cả ba mô hình đều đoán Trung tính (nhãn gốc Tích cực). |
| 8 | 621 | `0→1` | `2 / 1` | 0 | 77 | thầy chỉ đến hỗ trợ khi sinh viên cần giúp . | b | Mô tả cách hỗ trợ thực hành kết hợp từ giới hạn ('chỉ') và từ tích cực ('hỗ trợ'); E1 và Five-shot đoán Trung tính, Zero-shot đoán Tích cực (nhãn gốc Tiêu cực). |
| 9 | 635 | `2→1` | `1 / 1` | 3 | 79 | để thay đổi không khí và vừa nghỉ giải lao . | f | Mệnh đề mục đích bị tách rời khỏi câu chính ('để thay đổi không khí và vừa nghỉ giải lao'), thiếu ngữ cảnh; cả ba mô hình đều đoán Trung tính. |
| 10 | 919 | `0→1` | `1 / 1` | 0 | 72 | giáo trình tiếng anh . | f | Cụm danh từ cụt nêu ngôn ngữ giáo trình ('giáo trình tiếng anh'), thiếu vị ngữ đánh giá; cả ba mô hình đều đoán Trung tính (nhãn gốc Tiêu cực). |
| 11 | 941 | `2→1` | `0 / 1` | 3 | 78 | nói chung again 10 fraction 10 . | e | Chứa từ tiếng Anh xen kẽ và chuỗi mã hóa điểm số '10 fraction 10' (ý chỉ 10/10) khiến E1 không nhận diện được đánh giá Tích cực nên đoán Trung tính. |
| 12 | 1159 | `2→1` | `1 / 1` | 0 | 73 | đảm bảo số giờ lên lớp . | b | Mô tả tuân thủ giờ giấc ở mức chuẩn cơ bản ('đảm bảo số giờ lên lớp'), thiếu từ khen mạnh; cả ba mô hình đều đoán Trung tính (nhãn gốc Tích cực). |
| 13 | 1220 | `0→1` | `0 / 1` | 3 | 80 | không biết thầy wzjwz260 là thầy nào ? | e | Câu hỏi nêu không biết giảng viên kèm chuỗi ẩn danh 'wzjwz260'; cùng dạng ngoài phạm vi đánh giá với mẫu 885 nên E1 và Five-shot đoán Trung tính. |
| 14 | 1301 | `0→1` | `0 / 0` | 3 | 73 | không hài lòng điểm gì cả ! | f | Bẫy khuôn phủ định ngắn ('không hài lòng điểm gì cả !'): E1 nhầm sang khuôn câu Trung tính ('không có ý kiến gì cả') dù Zero-shot và Five-shot đúng Tiêu cực. |
| 15 | 1410 | `2→1` | `0 / 1` | 0 | 74 | cô hiền coloncontemn . | e | Câu khen nhẹ rất ngắn ('cô hiền') đi kèm token biểu tượng cảm xúc mã hóa 'coloncontemn' khiến E1 và Five-shot dự đoán Trung tính (nhãn gốc Tích cực). |
| 16 | 1426 | `0→1` | `1 / 1` | 1 | 75 | do là hình thức thực hành 2 . | f | Mệnh đề giải thích nguyên nhân bị tách khỏi câu gốc ('do là hình thức thực hành 2'), thiếu từ cảm xúc; cả ba mô hình đều đoán Trung tính. |
| 17 | 1518 | `0→1` | `0 / 1` | 0 | 83 | bản thân sinh viên chưa từng gặp giảng viên này một lần nào trong khóa học . | d | Nêu chưa từng gặp giảng viên trong khóa học (cùng nội dung với mẫu 718, 885 có nhãn gốc Trung tính và mẫu 374, 1220 có nhãn gốc Tiêu cực); ranh giới nhãn 0/1 có thể chưa nhất quán. |

---

## 6. Ví dụ tiêu biểu trên Validation cho slide bảo vệ và demo

Tất cả ví dụ dưới đây đều trích trực tiếp từ tập **Validation** (không trích câu từ Test).

### 6.1. 10 ví dụ tiêu biểu E1 sửa đúng lỗi của Base Zero-shot (`Improved`, chọn từ `216` mẫu)

| # | Index | Topic | Nhãn thật | Base Z / F | E1 | Câu gốc (Validation v1) | Điểm nổi bật cho slide / demo |
| ---: | ---: | :---: | :---: | :---: | :---: | --- | --- |
| 1 | 33 | 0 | **Tiêu cực** | `2 / 2` | **0** | mong thầy dạy tận tâm hơn ! | Câu góp ý lịch sự chứa từ tích cực ('tận tâm'); cả Zero-shot và Five-shot bị đánh lừa sang Tích cực, chỉ E1 sửa đúng Tiêu cực. |
| 2 | 55 | 2 | **Tiêu cực** | `2 / 1` | **0** | nhà trường nên cập nhật visual studio lên phiên bản mới nhất để tụi em thực hành tốt hơn . | Đề nghị nâng cấp cơ sở vật chất có cụm 'thực hành tốt hơn'; Zero-shot đoán Tích cực, Five-shot đoán Trung tính, E1 nhận đúng Tiêu cực. |
| 3 | 67 | 0 | **Tiêu cực** | `2 / 0` | **0** | tụi em tới để học chứ không phải để nghe cô chê bai người việt này nọ lọ chai , không phải để nghe việc cô đi dạy người nước ngoài nói tiếng việt , cô cũng đừng đánh giá người ta nói cái gì cho cả một tập thể . | Phàn nàn dài nhiều mệnh đề phủ định; Base Zero-shot bị nhiễu đoán Tích cực, E1 nhận diện đúng Tiêu cực. |
| 4 | 69 | 0 | **Tiêu cực** | `1 / 1` | **0** | không check mail mỗi khi hỏi bài . | Phàn nàn ngắn pha tiếng Anh ('check mail'); cả Zero-shot và Five-shot đoán Trung tính, E1 sửa đúng Tiêu cực. |
| 5 | 1474 | 2 | **Tiêu cực** | `1 / 1` | **0** | dãy bàn chính giữa không có quạt . | Mô tả thiếu thốn cơ sở vật chất không dùng tính từ chê ('không có quạt'); cả Zero-shot và Five-shot đoán Trung tính, E1 sửa đúng Tiêu cực. |
| 6 | 18 | 3 | **Trung tính** | `2 / 2` | **1** | em không có bất cứ một lời phê bình nào . | Phủ định kép mang nghĩa Trung tính ('không có bất cứ một lời phê bình nào'); cả Zero-shot và Five-shot đoán nhầm Tích cực, E1 sửa đúng Trung tính. |
| 7 | 616 | 0 | **Trung tính** | `0 / 1` | **1** | đây là góp ý nhỏ của em để cô đỡ mệt thêm thôi ạ ! | Góp ý nhẹ nhàng mang sắc thái trung lập; Base Zero-shot đoán Tiêu cực, E1 nhận đúng Trung tính. |
| 8 | 1125 | 3 | **Trung tính** | `2 / 2` | **1** | không có điều nào không hài lòng . | Phủ định kép ('không có điều nào không hài lòng'); cả Zero-shot và Five-shot đẩy sang Tích cực, E1 giữ đúng Trung tính. |
| 9 | 124 | 0 | **Tích cực** | `0 / 2` | **2** | khi nào sinh viên chưa hiểu đều giảng nhiệt tình . | Câu khen có chứa từ phủ định ('chưa hiểu'); Base Zero-shot bị bẫy từ phủ định đoán Tiêu cực, E1 sửa đúng Tích cực. |
| 10 | 620 | 0 | **Tích cực** | `0 / 2` | **2** | thầy nhiệt tình giảng dạy dù có lúc không ai thèm nghe thầy nói . | Câu khen giảng viên có mệnh đề tương phản tiêu cực về lớp học; Base Zero-shot đoán Tiêu cực, E1 tách đúng trọng tâm khen giảng viên. |

### 6.2. 10 ví dụ tiêu biểu E1 làm hỏng dự đoán đúng của Base Zero-shot (`Degraded`, chọn từ `16` mẫu)

| # | Index | Topic | Nhãn thật | Base Z / F | E1 | Câu gốc (Validation v1) | Cơ chế suy giảm cần lưu ý |
| ---: | ---: | :---: | :---: | :---: | :---: | --- | --- |
| 1 | 856 | 0 | **Tiêu cực** | `0 / 0` | **2** | thầy dạy thiếu nhiệt tình . | Đảo cực tính `0→2` trên cụm phủ định kèm từ khen mạnh ('thiếu nhiệt tình'); E1 bám mạnh vào từ 'nhiệt tình'. |
| 2 | 345 | 0 | **Tiêu cực** | `0 / 0` | **2** | giảng viên làm việc riêng khi sinh viên báo cáo . | Đảo cực tính `0→2` trên câu mô tả hành vi tiêu cực không dùng tính từ chê trực tiếp. |
| 3 | 1582 | 0 | **Tiêu cực** | `0 / 0` | **2** | thầy vừa dạy vừa chat hoặc gọi điện thoại thường xuyên . | Đảo cực tính `0→2` trên mô tả hành vi bất cẩn; mô hình nền Base hiểu đúng nghĩa chung hơn E1. |
| 4 | 494 | 0 | **Tiêu cực** | `0 / 0` | **2** | thầy rất nghiêm khắc . | Tính từ nhạy cảm ngữ cảnh ('rất nghiêm khắc'): Base đoán đúng Tiêu cực theo ngữ cảnh sinh viên, E1 đoán Tích cực. |
| 5 | 1301 | 3 | **Tiêu cực** | `0 / 0` | **1** | không hài lòng điểm gì cả ! | Bẫy khuôn phủ định ngắn `0→1`: E1 nhầm sang khuôn câu Trung tính ('không có ý kiến gì cả'). |
| 6 | 1518 | 0 | **Tiêu cực** | `0 / 1` | **1** | bản thân sinh viên chưa từng gặp giảng viên này một lần nào trong khóa học . | Vùng chồng lấn nhãn `0` và `1` cho nhóm câu 'chưa từng gặp giảng viên' (đối chiếu mẫu 718, 885). |
| 7 | 154 | 3 | **Trung tính** | `1 / 1` | **0** | theo như danh sách phòng đào tạo đưa xuống , lớp học có gần 140 sinh viên đăng kí . | Mô tả sĩ số lớp `1→0`: E1 suy diễn sang phàn nàn lớp đông trong khi Base giữ đúng Trung tính. |
| 8 | 1110 | 0 | **Trung tính** | `1 / 1` | **2** | cách ứng dụng lý thuyết vào thực tế . | Cụm danh từ cụt `1→2`: E1 gắn với ngữ cảnh khen thực tiễn, còn Base giữ đúng Trung tính. |
| 9 | 179 | 1 | **Tích cực** | `2 / 2` | **0** | có thể tổ chức các buổi seminar nhằm kích thích sinh viên tìm hiểu thêm và ứng dụng tốt hơn môn học này vào thực tiễn . | Mặt trái thiên lệch câu góp ý `2→0`: học mạnh quy luật 'góp ý → Tiêu cực' khiến E1 kéo cả đề xuất nhãn Tích cực sang Tiêu cực. |
| 10 | 1379 | 0 | **Tích cực** | `2 / 2` | **0** | giảng viên có thể giải nhiều bài tập và giảng kỹ ở mỗi dạng để sinh viên nắm được bài . | Mặt trái thiên lệch câu góp ý `2→0` tương tự mẫu 179 (đối xứng trực tiếp với cơ chế giúp sửa 164 mẫu `0→2`). |

**Tổng kết cơ chế đánh đổi từ 20 ví dụ:** Tinh chỉnh QLoRA giúp Qwen2.5-3B thích nghi rất mạnh với quy ước đặc thù của UIT-VSFC (biến câu góp ý lịch sự thành `Tiêu cực`, nhận diện phủ định kép `Trung tính`, xử lý tốt câu dài), tạo tỷ lệ cải thiện áp đảo **`216 : 16` (`13,5 : 1`)** trên Validation và **`434 : 47` (`9,2 : 1`)** trên Test. Tuy nhiên, chính cơ chế thích nghi mạnh này phát sinh hai tác dụng phụ cần thừa nhận trung thực: (1) một số câu đề xuất mang nhãn gốc Tích cực bị kéo nhầm về Tiêu cực (`179`, `1379`), và (2) một vài câu ngắn phủ định từ khen (`856`: *"thiếu nhiệt tình"*) hoặc mô tả hành vi tiêu cực tinh tế (`345`, `1582`) bị suy giảm so với hiểu biết ngữ nghĩa tổng quát của mô hình nền.

---

## 7. Danh mục tệp đầu ra và lệnh tái lập

Toàn bộ kết quả định lượng và định tính được xuất tại `results/error_analysis/` (nằm ngoài Git theo `.gitignore`) và hai hình 300 DPI trong `figures/`:

- **Mã nguồn & kiểm thử CPU:** [`scripts/analyze_errors.py`](../scripts/analyze_errors.py), [`tests/test_error_analysis.py`](../tests/test_error_analysis.py)
- **Biểu đồ 300 DPI:** [`figures/34_error_by_topic.png`](../figures/34_error_by_topic.png), [`figures/34_error_by_token_length.png`](../figures/34_error_by_token_length.png)
- **Các tệp CSV và JSON trong `results/error_analysis/`:**
  - `val_transition_zero_to_e1_by_class.csv`, `val_transition_few_to_e1_by_class.csv`, `test_transition_zero_to_e1_by_class.csv`
  - `val_e1_error_pairs.csv`, `val_zero_shot_error_pairs.csv`, `val_few_shot_error_pairs.csv`, `test_e1_error_pairs.csv`, `test_zero_shot_error_pairs.csv`
  - `error_by_topic.csv`, `error_by_token_length.csv`, `error_by_whitespace_length.csv`
  - `val_e1_neutral_errors_qualitative.csv` (46 dòng), `val_e1_neutral_errors_cause_summary.csv`
  - `val_showcase_10_improved.csv`, `val_showcase_10_degraded.csv`, `error_analysis_summary.json`

Lệnh tái lập trên CPU (không nạp mô hình, không dùng GPU):
```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m unittest tests.test_error_analysis -v
.\.venv\Scripts\python.exe -B -X utf8 scripts/analyze_errors.py
```
