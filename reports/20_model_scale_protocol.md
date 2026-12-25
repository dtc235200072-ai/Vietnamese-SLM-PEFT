# Giao thức thực nghiệm Bước 20: Khảo sát tác động của quy mô mô hình (Qwen2.5-0.5B / 1.5B / 3B) với cùng kỹ thuật QLoRA trên UIT-VSFC

**Phiên bản `model_scale_v1` · Bước 20 · Khóa trước khi huấn luyện ngày 25/12/2026**

---

## 1. Động lực và mục tiêu nghiên cứu

Tên đề tài nghiên cứu là *"Tối ưu thích nghi các mô hình ngôn ngữ nhỏ bằng kỹ thuật tinh chỉnh tham số hiệu quả cho xử lý ngôn ngữ tiếng Việt"*. Đến hết bước 19, toàn bộ trục QLoRA mới thực hiện trên một quy mô duy nhất là **`Qwen/Qwen2.5-3B-Instruct` (3,09B tham số)**.

Bước 20 mở rộng sang hai quy mô nhỏ hơn trong cùng họ kiến trúc **Qwen2.5-Instruct** là **`Qwen/Qwen2.5-1.5B-Instruct` (bắt buộc)** và **`Qwen/Qwen2.5-0.5B-Instruct` (thực hiện kế tiếp nếu 1.5B hoàn tất không lỗi và ngân sách thời gian GPU còn hợp lý)**, giữ nguyên 100% thiết kế E0 Zero-shot và E1 QLoRA nhằm trả lời hai câu hỏi nghiên cứu:

- **RQ-Scale-1:** Ở mỗi quy mô (`0,5B`, `1,5B`, `3B`), tinh chỉnh QLoRA cải thiện Macro-F1 và F1 lớp Trung tính bao nhiêu so với chính mô hình nền ở chế độ Zero-shot?
- **RQ-Scale-2:** Sự đánh đổi giữa quy mô mô hình nền (chất lượng Macro-F1 trên Validation và Test) với chi phí huấn luyện, VRAM, dung lượng adapter và tốc độ suy luận trên GPU 6 GiB diễn ra như thế nào?

---

## 2. Quyết định tự phê duyệt (khóa trước khi chạy GPU)

Áp dụng quy tắc tự phê duyệt cho thực nghiệm bước 20:

1. **Giữ nguyên tuyệt đối toàn bộ giao thức E0 Zero-shot và E1 QLoRA:** Chỉ thay đổi duy nhất `model_id` + `revision` (và các tham số dẫn xuất tự nhiên từ kiến trúc: số block `num_hidden_layers`, số tham số logic nền và số tham số LoRA $\sum r \times (\text{in} + \text{out})$). Mọi siêu tham số học và sinh đều giữ nguyên 100% như E1 (`v1`, prompt, chat template, Completion-only Loss, `max_length = 256`, NF4 4-bit double quant BF16, `r = 8`, `lora_alpha = 16`, `lora_dropout = 0.05`, đủ 7 module, AdamW `lr = 1e-4`, `wd = 0.0`, cosine warmup `3%` = 65 bước, `2 × 8` = lô hiệu dụng 16, 3 epoch = `2.142` bước, `seed = 42`, `data_seed = 42`, chọn epoch trên Validation theo 5 tiêu chí chưa làm tròn, sinh greedy `max_new_tokens = 16`, parser `nfc_strip_casefold_exact_v1`).
2. **Đồng bộ `repetition_penalty = 1.05` khi sinh:** Kiểm tra tệp `generation_config.json` của snapshot cho thấy mặc định của `1.5B` và `0.5B` là `repetition_penalty = 1.1`, trong khi `3B` là `1.05`. Để giữ điều kiện giải mã đồng nhất 100% giữa ba quy mô, giao thức khóa rõ `repetition_penalty = 1.05` (truyền tường minh vào `model.generate(...)` và kiểm tra qua `generation_options()`).
3. **Ngưỡng sàng lọc RAM trước nạp `min_ram_gib = 4` (giữ nguyên `min_vram_mib = 4608`):** Mô hình 1.5B (~3 GiB BF16 / ~1 GiB NF4) và 0.5B (~1 GiB BF16 / ~0,35 GiB NF4) tiêu thụ ít hơn một nửa RAM/VRAM so với 3B; đặt ngưỡng sàng lọc RAM `4 GiB` giúp tránh ngắt phiên không cần thiết do biến động RAM nền trên máy Windows 16 GB mà không thay đổi bất kỳ hành vi thuật toán hay tính toán nào.
4. **Khóa kế hoạch đánh giá tập Test MỘT LẦN DUY NHẤT trước khi chạy:** Sau khi hoàn tất huấn luyện 3 epoch và khóa `best_adapter` trên Validation cho `1.5B` (và cho `0.5B` nếu chạy), mỗi mô hình đã khóa sẽ được đánh giá **đúng MỘT lần** trên tập UIT-VSFC Test (`N = 3.166`, gồm cặp `Base Zero-shot` và `E1 QLoRA Best Adapter` của quy mô đó). Script thực thi tích hợp khóa cứng từ chối chạy lại nếu `test_summary.json` đã tồn tại. Không bao giờ dùng kết quả Test để chọn epoch, cấu hình hay quy mô.
5. **Điều kiện chạy `Qwen2.5-0.5B-Instruct`:** Thực hiện đầy đủ quy trình cho `1.5B` trước; nếu `1.5B` hoàn tất không lỗi và tổng thời gian GPU còn hợp lý, chạy tiếp `0.5B` theo đúng giao thức đã khóa sẵn trong cùng tài liệu này để đường cong quy mô có đủ 3 mốc (`0,5B → 1,5B → 3B`). Nếu bỏ qua `0.5B`, ghi rõ lý do trong báo cáo kết quả.
6. **Mã nhóm thực nghiệm & bảo toàn hạ tầng cũ:** Sử dụng `group = "E3"` đã hỗ trợ sẵn trong `src/utils/experiment.py`, tạo schema riêng `src/scale_config.py` và bộ nạp riêng `src/models/qwen_scale.py`; chỉ bổ sung `ScaleConfig` vào danh sách kiểu hợp lệ `STRICT_CONFIG_TYPES` trong `src/training/validation.py` mà không sửa hành vi E0, E1, B1, A0–A3.

---

## 3. Kiểm định tokenizer, chat template và dữ liệu UIT-VSFC v1

Đã tải ngoại tuyến snapshot của `Qwen/Qwen2.5-1.5B-Instruct` và `Qwen/Qwen2.5-0.5B-Instruct` vào `.cache/huggingface/hub` và đối chiếu SHA-256 trực tiếp với `Qwen/Qwen2.5-3B-Instruct`:

| Quy mô | Model ID | Revision đã khóa | `tokenizer.json` SHA-256 | `tokenizer_config.json` SHA-256 | `chat_template` SHA-256 | Số mục từ vựng (`len`) | `PAD / EOS` |
| --- | --- | --- | --- | --- | --- | ---: | :---: |
| **3B** *(mốc E0/E1)* | `Qwen/Qwen2.5-3B-Instruct` | `aa8e72537993ba99e69dfaafa59ed015b17504d1` | `c0382117...96ce87539` | `5b5d4f65...bf22f359583` | `cd8e9439...42330527f` | 151.665 | `151643 / 151645` |
| **1.5B** *(bắt buộc)* | `Qwen/Qwen2.5-1.5B-Instruct` | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | **Khớp 100%** | **Khớp 100%** | **Khớp 100%** | 151.665 | `151643 / 151645` |
| **0.5B** *(tùy chọn)* | `Qwen/Qwen2.5-0.5B-Instruct` | `7ae557604adf67be50417f59c2c2f167def9a775` | **Khớp 100%** | **Khớp 100%** | **Khớp 100%** | 151.665 | `151643 / 151645` |

**SHA-256 đầy đủ chung của cả ba mô hình:**
- `tokenizer.json`: `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539`
- `tokenizer_config.json`: `5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583`
- `chat_template`: `cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f`

**Đối chiếu mã hóa trực tiếp trên dữ liệu v1 (CPU):** Cả tokenizer `1.5B` và `0.5B` cho **0/204 mẫu Train đại diện sai khác** và **0/1.583 mẫu Validation sai khác** so với bảng token đã khóa trong `data/processed/uit_vsfc/v1/` (`dataset_fingerprint = dcb0ab218b0778dd2f5e6f80329ebd74f384da0c1711e42f799f861d3c34ac25`). Vì tokenizer và khuôn hội thoại đồng nhất tuyệt đối, toàn bộ phân bố độ dài chuỗi (Train max 246 token, Validation max 232 token, 0 mẫu vượt 256) và `permutation_sha256` Epoch 1 (`e64265a365911bbede2cc87989a9cf1550de359137a1300e1c7957bd57b3c1f4`) được bảo toàn nguyên vẹn.

---

## 4. Kiến trúc, số tham số trainable tính trước và Research Hash đã khóa

Áp dụng công thức $\text{LoRA params} = L \times \sum_{m \in \mathcal{M}} r \times (\text{in}_m + \text{out}_m)$ với $r = 8$ trên đủ 7 module $\mathcal{M} = \{q, k, v, o, \text{gate}, \text{up}, \text{down}\}$:

### 4.1. Chi tiết từng projection theo quy mô

| Thành phần kiến trúc | **0.5B** (`Qwen2.5-0.5B-Instruct`) | **1.5B** (`Qwen2.5-1.5B-Instruct`) | **3B** (`Qwen2.5-3B-Instruct`, mốc E1) |
| --- | ---: | ---: | ---: |
| Số Transformer block ($L$) | **24** | **28** | **36** |
| `hidden_size` ($H$) | 896 | 1.536 | 2.048 |
| `intermediate_size` ($I$) | 4.864 | 8.960 | 11.008 |
| `num_attention_heads / num_key_value_heads` | `14 / 2` (`head_dim=64`, `kv=128`) | `12 / 2` (`head_dim=128`, `kv=256`) | `16 / 2` (`head_dim=128`, `kv=256`) |
| `tie_word_embeddings` | `true` (`vocab=151.936`) | `true` (`vocab=151.936`) | `true` (`vocab=151.936`) |
| Số tệp safetensors / số tensor gốc | `1` (`model.safetensors`) / `290` | `1` (`model.safetensors`) / `338` | `2` shards / `434` |
| Tổng `in + out` của 4 Attention / block | `5.632` | `9.728` | `12.800` |
| Tổng `in + out` của 3 MLP / block | `17.280` | `31.488` | `39.168` |
| Tổng `in + out` cả 7 module / block | `22.912` | `41.216` | `51.968` |
| Tham số LoRA / block ($r = 8$) | `183.296` | `329.728` | `415.744` |
| Số projection `Linear4bit` / tensor LoRA (A+B) | `168` / `336` | `196` / `392` | `252` / `504` |
| **Tham số logic nền đóng băng** | **494.032.768** | **1.543.714.304** | **3.085.938.688** |
| **Tham số LoRA trainable kỳ vọng** | **4.399.104** | **9.232.384** | **14.966.784** |
| **Tổng tham số logic (Nền + LoRA)** | **498.431.872** | **1.552.946.688** | **3.100.905.472** |
| **Tỷ lệ trainable (%)** | **0,882589%** | **0,594507%** | **0,482659%** |
| Dung lượng tensor adapter FP32 lý thuyết | `16,78 MiB` | `35,22 MiB` | `57,09 MiB` |

### 4.2. Research Hash đã khóa

Tính theo đúng chuẩn canonical JSON của `E1Config` (`sort_keys=True`, `ensure_ascii=False`, `separators=(",", ":")`, loại bỏ `experiment.experiment_id` và `dataset.{processed_dir, metadata_path, checksums_path}`):

| Khóa | Tệp cấu hình | `experiment_id` | Research Hash (SHA-256) |
| --- | --- | --- | --- |
| **3B (E1 đã chạy)** | `configs/experiments/e1_uit_vsfc_qwen3b_qlora_nf4.json` | `e1_uit_vsfc_qwen3b_qlora_nf4` | `47e880d682b81b75986bc427db21110c99cfa0b023154be844ccdd19f201812d` |
| **1.5B (S1 — bắt buộc)** | `configs/experiments/s1_uit_vsfc_qwen1_5b_qlora_nf4.json` | `s1_uit_vsfc_qwen1_5b_qlora_nf4` | `c3749b286afeae3d871ca185cf62268b68a5d772b51235236f803a887a76b3f8` |
| **0.5B (S2 — tùy chọn)** | `configs/experiments/s2_uit_vsfc_qwen0_5b_qlora_nf4.json` | `s2_uit_vsfc_qwen0_5b_qlora_nf4` | `30163171feab9c48c8c051539dc9b2ec457bcde9849bff07943ad58f3881ba38` |

---

## 5. Trình tự thực thi bắt buộc và so sánh thống kê

Cho mỗi quy mô (chạy `1_5b` đầy đủ trước, sau đó đánh giá tiến độ để chạy `0_5b`), từng pha GPU chạy trong một tiến trình độc lập để thu hồi 100% RAM/VRAM:

1. **Kiểm thử CPU:** Toàn bộ `unittest` (`tests/test_model_scale.py` + hồi quy toàn kho) và `--dry-run` xác minh snapshot, SHA-256 tokenizer, dữ liệu `v1` và `permutation_sha256` Epoch 1.
2. **Smoke test GPU (`--smoke-test`):** 2 bước cập nhật `2 × 8` có lô rộng nhất **246 token** ở micro-batch cuối của cửa sổ bước 2 với đủ trạng thái AdamW + đo VRAM đỉnh và ước lượng thời gian 1 epoch. Nếu xảy ra OOM hoặc Sysmem Fallback → **DỪNG ngay** (không tự đổi `2 × 8`).
3. **E0 Zero-shot trên Validation (`--eval-zero-shot-val`):** Đánh giá mô hình nền NF4 BF16 (không adapter) trên đủ `1.583` mẫu Validation, batch 4 đệm trái động, greedy `max_new_tokens = 16`, `repetition_penalty = 1.05`.
4. **Huấn luyện QLoRA 3 epoch (`--train` / `--resume`):** Đủ `2.142` bước cập nhật (714 bước/epoch, warmup 65, cosine về 0, checkpoint nguyên tử mỗi 119 bước có SHA-256 và `keep_latest = 2`), đo Validation loss cuối mỗi epoch và xuất 3 adapter ứng viên độc lập tại bước `714`, `1428`, `2142`.
5. **Đánh giá 3 ứng viên trên Validation (`--eval-candidates`):** Nạp mới nền NF4 BF16 cho từng ứng viên trong tiến trình con riêng, chấm đủ `1.583` mẫu, chọn `best_adapter` theo 5 tiêu chí chưa làm tròn (`macro_f1_desc → neutral_f1_desc → invalid_rate_asc → validation_loss_asc → global_step_asc`).
6. **Đánh giá Test MỘT LẦN DUY NHẤT (`--eval-test`):** Đánh giá `Base Zero-shot` và `E1 QLoRA Best Adapter` trên `3.166` mẫu Test gốc (xác minh SHA-256 `74a223204066690a2d6b6c3dac85178e8acc43b0a7f2b11e25e52d5837911e78`).
7. **Phân tích ghép cặp (`paired_comparison`, bootstrap 10.000 lần `PCG64` seed `42`, CI 95% phân vị tuyến tính, McNemar chính xác hai phía):**
   - Trên Test (và Validation): `E1-<scale>` vs `Base Zero-shot-<scale>`.
   - Trên Test (và Validation): `E1-<scale>` vs `E1-3B` (đọc trực tiếp từ dự đoán đã khóa của bước 15/16, không chạy lại 3B).
8. **Sản phẩm báo cáo:** `reports/20_model_scale_results.md`, `figures/37_model_scale_macro_f1.png` (Macro-F1 theo quy mô tham số, hai đường Zero-shot và QLoRA, cả Validation và Test) và `figures/38_model_scale_cost.png` (thời gian huấn luyện, VRAM, dung lượng adapter, thông lượng suy luận).

---

## 6. Giới hạn thiết kế dự kiến

- Mỗi quy mô dùng **1 seed (`42`)** do ràng buộc ngân sách GPU 6 GiB (cùng giới hạn với E1-3B).
- Toàn bộ ba quy mô đều thuộc cùng một họ mô hình (`Qwen2.5-Instruct`) với cùng tokenizer; kết luận về quy mô áp dụng trong họ Qwen2.5 trên tác vụ phân loại cảm xúc UIT-VSFC.
