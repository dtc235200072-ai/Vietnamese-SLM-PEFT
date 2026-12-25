# Giao thức nghiên cứu cắt bỏ (Ablation Study) cấu hình QLoRA A0–A4 trên UIT-VSFC Validation (Bước 19)

**Trạng thái:** **ĐÃ ĐƯỢC PHÊ DUYỆT (25/12/2026)** — Áp dụng **Phương án (ii)** (lịch cosine 3 epoch `W = 65`, `T = 2.142`, dừng sạch tại `step 714`), bổ sung đối chứng tái lập **A0** (cùng `research_hash` E1), cổng kiểm định `permutation_sha256`, cổng dừng A2 và phép thử khả thi phần cứng **A4 (LoRA BF16 không NF4)**. **TUYỆT ĐỐI KHÔNG truy cập tập Test.**

---

## 1. Động lực và mục tiêu nghiên cứu

Tên đề tài nhấn mạnh *"Tối ưu thích nghi các mô hình ngôn ngữ nhỏ bằng kỹ thuật tinh chỉnh tham số hiệu quả cho xử lý ngôn ngữ tiếng Việt"*, nhưng ở giai đoạn 15 mới chỉ khảo sát một cấu hình QLoRA duy nhất là **E1 (`r = 8`, `lora_alpha = 16`, 7 module đích `q/k/v/o/gate/up/down`)**.

Do một lượt huấn luyện đủ 3 epoch của E1 mất **165,28 phút** (~2 giờ 45 phút) trên RTX 4050 Laptop 6 GiB, nghiên cứu cắt bỏ (ablation) này huấn luyện mỗi biến thể trong **1 epoch (`714` optimizer step)** và so sánh trực tiếp trên cùng **1.583 mẫu Validation v1** với hai mốc đối chứng:
1. **E1 Epoch 1 (`candidate_step_000714`)** đã có sẵn từ bước 15.12 (`Macro-F1 = 84,3052%`).
2. **A0 (chạy lại đúng cấu hình E1 tới bước `714` theo cùng quy trình Phương án `(ii)`):** Dùng cùng `research_hash` E1 (`47e880d682b81b75986bc427db21110c99cfa0b023154be844ccdd19f201812d`) để đo trực tiếp **mức nhiễu giữa các lần chạy** (`deterministic = false`, sai số tính toán bất định trên GPU).

Các biến thể cấu trúc LoRA (mỗi biến thể **chỉ đổi ĐÚNG MỘT yếu tố** so với E1/A0):
- **A0 (đối chứng tái lập / đo nhiễu chạy lại):** `r = 8`, `lora_alpha = 16`, 7 module, cùng `research_hash` E1, dừng ở `step 714`.
- **A1 (giảm rank ↓2×):** `r = 4`, `lora_alpha = 8` (giữ nguyên `alpha / r = 2` và đủ 7 module).
- **A2 (tăng rank ↑2×):** `r = 16`, `lora_alpha = 32` (giữ nguyên `alpha / r = 2` và đủ 7 module).
- **A3 (chỉ gắn trên Attention):** `r = 8`, `lora_alpha = 16`, thu gọn `target_modules` từ 7 xuống 4 module attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`), bỏ 3 module MLP (`gate_proj`, `up_proj`, `down_proj`).
- **A4 (phép thử khả thi phần cứng, KHÔNG huấn luyện, KHÔNG đánh giá chất lượng):** LoRA BF16 **không lượng tử hóa NF4** trên cùng `Qwen2.5-3B-Instruct` (`r = 8`, `alpha = 16`, 7 module), chạy tiến trình cô lập có **timeout cứng 3 phút (180 giây)**, chỉ nạp mô hình và tối đa **1 bước forward + backward**.

---

## 2. Mốc đối chứng sẵn có: E1 Epoch 1 (`candidate_step_000714`)

Số liệu thực đo đã lưu từ run huấn luyện `aac47f9d8ec44b618158145f3c1d59f4` và run đánh giá `60cab487921447239cce6aff4b09d48b` (không chạy lại):

| Chỉ tiêu (Validation `N = 1.583`) | Giá trị đã đo của E1 Epoch 1 (`step 714`) |
| --- | ---: |
| **Macro-F1** (chỉ số chính) | **84,3052%** (`0.8430523610480445`) |
| **F1 Trung tính** (Precision / Recall) | **60,3175%** (`71,6981%` / `52,0548%`) |
| **F1 Tiêu cực / F1 Tích cực** | `96,0508%` / `96,5475%` |
| **Accuracy / Weighted-F1** | `94,8831%` / `94,6555%` |
| **Invalid rate** | `0,0000%` (`0` mẫu) |
| **Validation loss (step 714)** | `0,044770` (`0.04476978774441179`) |
| **Thời gian huấn luyện Epoch 1** | `52,60 phút` tính bước + `2,17 phút` Val loss = **`54,98 phút`** tổng |
| **Thông lượng sinh Validation / VRAM reserved eval** | `8,1130 mẫu/giây` (`195,12s`) / `2.286,00 MiB` |
| **Dung lượng adapter (`adapter_model.safetensors`)** | `59.933.632 byte` (**`57,16 MiB`**) |
| **LR tại bước 714 (`lr_used` / `lr_next`)** | `7,784529e-5` / `7,778244e-5` |
| **`permutation_sha256` Epoch 1 (`epoch=0`, `seed=42`)** | `e64265a365911bbede2cc87989a9cf1550de359137a1300e1c7957bd57b3c1f4` |

---

## 3. Bảng biến thể, tham số trainable tính độc lập và Research Hash đã khóa

### 3.1. Kích thước từng projection của `Qwen/Qwen2.5-3B-Instruct`

Đọc từ snapshot cục bộ `config.json` tại revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`: `num_hidden_layers = 36`, `hidden_size = 2.048`, `intermediate_size = 11.008`, `num_attention_heads = 16`, `num_key_value_heads = 2`, `head_dim = 128`, `kv_dim = 256`. Tổng tham số logic của nền đóng băng: **`3.085.938.688`**.

| Nhóm | Projection | `in_features` | `out_features` | `in + out` | Tỷ trọng trong 7 module |
| --- | --- | ---: | ---: | ---: | ---: |
| Attention | `q_proj` | 2.048 | 2.048 | 4.096 | 7,88% |
| Attention | `k_proj` | 2.048 | 256 | 2.304 | 4,43% |
| Attention | `v_proj` | 2.048 | 256 | 2.304 | 4,43% |
| Attention | `o_proj` | 2.048 | 2.048 | 4.096 | 7,88% |
| *Tổng Attention (4 module)* | — | — | — | **12.800** | **24,63%** |
| MLP | `gate_proj` | 2.048 | 11.008 | 13.056 | 25,12% |
| MLP | `up_proj` | 2.048 | 11.008 | 13.056 | 25,12% |
| MLP | `down_proj` | 11.008 | 2.048 | 13.056 | 25,12% |
| *Tổng MLP (3 module)* | — | — | — | **39.168** | **75,37%** |
| **Tổng cả 7 module** | — | — | — | **51.968** | **100,00%** |

### 3.2. Số tham số trainable kỳ vọng (theo công thức $\sum r \times (\text{in} + \text{out})$ trên 36 block)

| Biến thể | Vai trò / Yếu tố thay đổi | `r` / `α` | Target modules | Projections / Tensors | Tham số/block | **Tham số trainable** | Tỷ lệ trên tổng logic (%) | Tỷ số vs E1 | Adapter FP32 lý thuyết | Tensor checkpoint (W+2M) |
| --- | --- | :---: | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **E1 (đối chứng)** | Chuẩn đã khóa (`step 714`) | 8 / 16 | 7 (Attn + MLP) | 252 / 504 | 415.744 | **14.966.784** | 0,482659% | 1,00× | 57,09 MiB | 171,28 MiB |
| **A0** | Tái lập E1 đo nhiễu chạy lại | 8 / 16 | 7 (Attn + MLP) | 252 / 504 | 415.744 | **14.966.784** | 0,482659% | 1,00× | 57,09 MiB | 171,28 MiB |
| **A1** | Giảm rank ↓2× | 4 / 8 | 7 (Attn + MLP) | 252 / 504 | 207.872 | **7.483.392** | 0,241913% | 0,50× | 28,55 MiB | 85,64 MiB |
| **A2** | Tăng rank ↑2× | 16 / 32 | 7 (Attn + MLP) | 252 / 504 | 831.488 | **29.933.568** | 0,960680% | 2,00× | 114,19 MiB | 342,56 MiB |
| **A3** | Chỉ Attention (bỏ 3 MLP) | 8 / 16 | 4 (q, k, v, o) | 144 / 288 | 102.400 | **3.686.400** | 0,119315% | 0,25× | 14,06 MiB | 42,19 MiB |
| **A4** | Phép thử khả thi BF16 (không NF4) | 8 / 16 | 7 (Attn + MLP) | 252 / 504 | 415.744 | **14.966.784** | 0,482659% | 1,00× | *(chỉ probe 1 bước)* | — |

### 3.3. Research Hash đã khóa (Phương án `(ii)` đã duyệt)

Áp dụng đúng quy ước băm JSON canonical của bước 15.2 (`sort_keys=True`, `ensure_ascii=False`, `separators=(",", ":")`, `allow_nan=False`, loại bỏ `experiment.experiment_id` và `dataset.{processed_dir, metadata_path, checksums_path}`). Riêng **A0** dùng cấu hình giống hệt E1 (chỉ khác `experiment_id` bị loại khỏi hash) nên có **cùng tuyệt đối `research_hash` với E1**:

| Biến thể | Tệp cấu hình (`configs/experiments/`) | `experiment_id` | Research Hash đã khóa (SHA-256) |
| --- | --- | --- | --- |
| **E1 (đối chứng)** | `e1_uit_vsfc_qwen3b_qlora_nf4.json` | `e1_uit_vsfc_qwen3b_qlora_nf4` | `47e880d682b81b75986bc427db21110c99cfa0b023154be844ccdd19f201812d` |
| **A0 (tái lập E1)** | `a0_uit_vsfc_qwen3b_qlora_nf4_repro.json` | `a0_uit_vsfc_qwen3b_qlora_nf4_repro` | `47e880d682b81b75986bc427db21110c99cfa0b023154be844ccdd19f201812d` *(trùng E1)* |
| **A1 (`r=4`)** | `a1_uit_vsfc_qwen3b_qlora_nf4_r4.json` | `a1_uit_vsfc_qwen3b_qlora_nf4_r4` | `e1d3115ad67b13eec4a47e0a9c57e888bed4ceb4010a264db1418809131a3580` |
| **A2 (`r=16`)** | `a2_uit_vsfc_qwen3b_qlora_nf4_r16.json` | `a2_uit_vsfc_qwen3b_qlora_nf4_r16` | `4d2600e2c37282de4cd3ce9084511dd817ec980a223d6eb4975a6b3bdc592e14` |
| **A3 (Attn-only)** | `a3_uit_vsfc_qwen3b_qlora_nf4_attn_only.json` | `a3_uit_vsfc_qwen3b_qlora_nf4_attn_only` | `c1cfe26bca49590aeb681d848aeeb16a5c2e5116dca0adda2fff116197a91393` |

---

## 4. Các thành phần giữ nguyên, lịch LR Phương án `(ii)` và các cổng kiểm định bắt buộc

### 4.1. Các yếu tố khóa bất biến so với E1
- **Dữ liệu:** UIT-VSFC processed v1 (`dataset_fingerprint = dcb0ab218b0778dd2f5e6f80329ebd74f384da0c1711e42f799f861d3c34ac25`), Train `11.424` mẫu (`5.324 / 458 / 5.642`), Validation `1.583` mẫu (`705 / 73 / 805`). Không class weight, không oversampling/undersampling. **TUYỆT ĐỐI không đọc tập Test.**
- **Mô hình nền & lượng tử hóa (A0–A3):** `Qwen/Qwen2.5-3B-Instruct` revision `aa8e72537993ba99e69dfaafa59ed015b17504d1` (offline, safetensors), NF4 4-bit, double quantization bật, compute BF16, `cuda:0`, không offload.
- **Lịch LR Phương án `(ii)` đã duyệt:** Giữ nguyên lịch cosine 3 epoch (`max_epochs = 3`, `total_optimizer_steps = 2.142`, `warmup_steps = ceil(2.142 × 0,03) = 65`, `lr_max = 1e-4`, `min_lr = 0`) và **dừng sạch (`safe_stop`) ngay sau khi hoàn tất bước `714`** (bao gồm trọn chuỗi `checkpoint → epoch_end → validation_loss → candidate_adapter` ở cuối Epoch 1). Nhờ đó mọi biến thể A0–A3 nhận đường cong LR khớp **100% từng bước** với E1 Epoch 1 (`mean_lr = 8,8438e-5`, `lr_used(714) = 7,7845e-5`).
- **Tối ưu & đánh giá:** `max_length = 256`, đệm phải động, Completion-only Loss (`45.696` đích/epoch), `micro_batch_size = 2 × gradient_accumulation_steps = 8`, AdamW (`lr = 1e-4`, `wd = 0.0`, `max_grad_norm = 1.0`), `lora_dropout = 0.05`, `seed = 42`, `data_seed = 42`, checkpoint nguyên tử mỗi `119` bước (`keep_latest = 2`) hỗ trợ `--resume`. Suy luận Validation trong tiến trình con cô lập trên nền NF4 BF16 mới, gắn adapter FP32 không merge, lô `4` đệm trái động, greedy `max_new_tokens = 16`, `repetition_penalty = 1.05`, parser `nfc_strip_casefold_exact_v1`.

### 4.2. Các cổng kiểm định an toàn bắt buộc trong Pha B
1. **Cổng `permutation_sha256` Epoch 1 (Bắt buộc cho A0–A3):** Trước khi bắt đầu và tại checkpoint bước `714`, xác minh `sampler.state.permutation_sha256` của Epoch 1 (`epoch = 0`) phải bằng chính xác **`e64265a365911bbede2cc87989a9cf1550de359137a1300e1c7957bd57b3c1f4`** (khớp E1). Nếu sai khác → **DỪNG và báo ngay**.
2. **Cổng OOM cho A2 (`r=16`, 7 module):** Chạy smoke test GPU gồm cả cửa sổ `2 × 8` chứa lô rộng **246 token** với đủ trạng thái AdamW (giống bước 15.8). Nếu A2 gặp `CUDA OutOfMemoryError` → **DỪNG ngay và hỏi người dùng**, tuyệt đối **KHÔNG tự động chuyển sang fallback `1 × 16`**.
3. **Cổng phép thử khả thi phần cứng A4 (LoRA BF16 không NF4):**
   - Chạy trong **tiến trình con cô lập**, áp **timeout cứng 180 giây (3 phút)** từ tiến trình cha.
   - Không bật NF4 (`load_in_4bit = False`), nạp `Qwen2.5-3B-Instruct` trực tiếp ở `bfloat16` lên `cuda:0` (`device_map={"": 0}`, không CPU/disk offload), bật gradient checkpointing `use_reentrant=False`, gắn LoRA `r=8, alpha=16`, 7 module, thực hiện tối đa **1 bước forward + backward** trên 1 micro batch (`2` mẫu).
   - **KHÔNG huấn luyện, KHÔNG đánh giá chất lượng.** Ghi lại đầy đủ `RAM available`, `process RSS`, `CUDA allocated/reserved/free`, `NVML used/free/total`, thời gian nạp và thời gian 1 bước forward+backward; phân loại kết quả thành đúng một trong ba trạng thái:
     - `OOM` (`CUDA OutOfMemoryError` hoặc hết timeout 180s khi cấp phát/truy cập bộ nhớ);
     - `SYSMEM_FALLBACK` (nạp/chạy được nhưng tràn sang RAM hệ thống qua Windows CUDA Sysmem Fallback — nhận diện qua NVML used sát trần VRAM kết hợp RAM/RSS tăng vọt hoặc thời gian 1 micro-batch chậm bất thường so với QLoRA);
     - `FEASIBLE` (hoàn tất 1 bước forward+backward nằm trọn trong VRAM 6 GiB, không tràn RAM chung).
   - Trình bày kết quả A4 rõ ràng là **bằng chứng khả thi phần cứng**, không phải kết quả chất lượng phân loại.
4. **Bảo toàn tuyệt đối E1:** Không sửa `src/e1_config.py`, `configs/experiments/e1_uit_vsfc_qwen3b_qlora_nf4.json`, hay hành vi E1 trong `src/models/qwen_qlora.py`, `src/training/loop.py`, `src/training/pipeline.py`. Chạy lại toàn bộ `unittest` (bao gồm toàn bộ `tests/test_e1_*.py`) để chứng minh 0 hồi quy.

---

## 5. Chỉ số đo lường, quy tắc diễn giải theo sàn nhiễu A0 và giới hạn

### 5.1. Đại lượng đo cho A0–A3 (đối chiếu với E1 Epoch 1)
- **Chất lượng (Validation `N = 1.583`):** Macro-F1 (chính), F1 Trung tính (kèm Precision/Recall), F1 Tiêu cực, F1 Tích cực, Accuracy, Weighted-F1, Invalid rate, Validation loss (step 714).
- **Hiệu quả tham số & chi phí:** Số tham số trainable và tỷ lệ %, thời gian 1 epoch (tách training thuần / Validation loss / tổng), VRAM đỉnh CUDA (`allocated`, `reserved`) trong training và inference, dung lượng tệp `adapter_model.safetensors` trên đĩa (MiB), thông lượng suy luận Validation (`mẫu/giây`).

### 5.2. So sánh ghép cặp và tiêu chuẩn diễn giải kết quả
- Tính sàn nhiễu tái lập giữa hai lần chạy cùng cấu hình (`deterministic = false`):
  $$\epsilon_{\text{repro}} = \left|\text{Macro-F1}(A0) - \text{Macro-F1}(\text{E1 Epoch 1})\right|$$
- So sánh ghép cặp **từng biến thể A1, A2, A3** với **CẢ hai mốc**: (1) **E1 Epoch 1 (`candidate_step_000714`)** và (2) **A0**, bằng `paired_comparison()` (bootstrap ghép cặp `10.000` lần `PCG64` `seed = 42`, khoảng tin cậy 95% phân vị tuyến tính + kiểm định McNemar chính xác hai phía).
- **Quy tắc diễn giải bắt buộc:** Chỉ kết luận một biến thể khác biệt có ý nghĩa so với mốc đối chứng khi **ĐỒNG THỜI thỏa hai điều kiện**:
  1. $|\Delta\text{Macro-F1}| > \epsilon_{\text{repro}}$ (vượt sàn nhiễu giữa các lần chạy), **VÀ**
  2. Khoảng tin cậy bootstrap 95% của $\Delta\text{Macro-F1}$ **không chứa `0`**.
- **Giới hạn:** Mỗi biến thể chỉ chạy 1 seed (`42`) và 1 epoch (`714` bước) trên Validation (`73` mẫu Trung tính); không khẳng định "tối ưu" khi không có bằng chứng vượt sàn nhiễu và có ý nghĩa thống kê; **không đánh giá Test** cho A0–A3.

---

## 6. Kiến trúc triển khai Pha B và ước tính thời gian GPU

### 6.1. Thành phần mã nguồn Pha B
- **Cấu hình JSON (4 tệp):** `configs/experiments/a0_uit_vsfc_qwen3b_qlora_nf4_repro.json`, `a1_uit_vsfc_qwen3b_qlora_nf4_r4.json`, `a2_uit_vsfc_qwen3b_qlora_nf4_r16.json`, `a3_uit_vsfc_qwen3b_qlora_nf4_attn_only.json`.
- **Schema & bộ nạp tương thích ablation (tách riêng, không sửa E1):** `src/ablation_config.py` (tương thích 100% giao diện `E1Config`, hỗ trợ A0 dùng đúng `research_hash` E1 và A1–A3; kiểm định độc lập `expected_trainable_parameters` và hỗ trợ `target_modules` 4 module Attention của A3 trên nền 252 `Linear4bit`).
- **Script thực thi (mỗi biến thể 1 tiến trình riêng):**
  - `scripts/run_peft_ablation.py` (`--variant a0|a1|a2|a3`, `--smoke-test`, `--train`, `--resume`, `--eval`, `--report`), dùng `group="E2"` có sẵn trong `src/utils/experiment.py`, tái sử dụng `run_training_session`, `TrainingLoop`, `evaluate_generation`, `paired_comparison`.
  - `scripts/probe_a4_bf16_feasibility.py` (tiến trình cô lập, timeout cứng 180s).
- **Kiểm thử CPU:** `tests/test_peft_ablation.py` + chạy lại toàn bộ `unittest discover -s tests` (gồm tất cả `tests/test_e1_*.py`).
- **Báo cáo & biểu đồ:** `reports/19_peft_ablation_results.md`, `figures/35_ablation_macro_f1_vs_params.png`, `figures/36_ablation_class_f1.png`, cập nhật `PROGRESS.md` và `README.md`. **Không commit khi chưa được người dùng xác nhận danh sách tệp.**

### 6.2. Ước tính tổng thời gian GPU (RTX 4050 Laptop 6 GiB)

| Hạng mục | Smoke test GPU | Training 1 epoch (714 bước) + Val loss | Generation Validation (1.583 mẫu) | Tổng ước tính |
| --- | ---: | ---: | ---: | ---: |
| **A0** (`r=8`, 7 module — tái lập E1) | ~1,5 phút | ~54–56 phút | ~3,3 phút | **~59–61 phút** |
| **A1** (`r=4`, 7 module) | ~1,5 phút | ~53–56 phút | ~3,3 phút | **~58–61 phút** |
| **A2** (`r=16`, 7 module) | ~1,5 phút | ~56–62 phút | ~3,4 phút | **~61–67 phút** |
| **A3** (`r=8`, 4 Attention) | ~1,5 phút | ~42–48 phút | ~3,0 phút | **~47–53 phút** |
| **A4** (BF16 không NF4, timeout 3 phút) | ≤ 3 phút | — | — | **≤ 3 phút** |
| **Tổng cộng A0–A4** | **~6–9 phút** | **~205–222 phút** | **~13 phút** | **~3 giờ 45 phút – 4 giờ 00 phút** |

Mỗi biến thể A0–A3 chạy trong tiến trình riêng biệt, lưu checkpoint nguyên tử mỗi `119` bước (`keep_latest = 2`) trong `adapters/<experiment_id>/` (bị `.gitignore` loại trừ), hỗ trợ `--resume` an toàn.
