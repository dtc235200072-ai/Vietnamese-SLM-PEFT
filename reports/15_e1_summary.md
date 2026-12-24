# Tổng kết thực nghiệm E1 QLoRA trên UIT-VSFC Validation

**Bước 15.15 · Eval Run `60cab487921447239cce6aff4b09d48b` · Best Adapter: Epoch 3 (step 2142)**

## 1. Trả lời các câu hỏi nghiên cứu (RQ1–RQ7)

| Câu hỏi | Kết quả đo được trên UIT-VSFC Validation (N = 1.583) |
| --- | --- |
| **RQ1 (Macro-F1 vs Zero-shot)** | E1 đạt **86.2613%** so với Zero-shot **70.7954%** (+15.4659 điểm, CI 95% `[+12.0926; +18.9660]`). |
| **RQ2 (Lớp Trung tính)** | F1 Trung tính đạt **65.6716%** (so với Zero-shot 44.0000% và Five-shot 36.8056%). |
| **RQ3 (So với Five-shot về chất lượng & chi phí)** | Chênh lệch Macro-F1 so với Five-shot là **+15.3107 điểm**, trong khi tốc độ sinh đạt **8.16 mẫu/giây** so với Five-shot **5.79 mẫu/giây** (không mất thêm 321 token ngữ cảnh/mẫu). |
| **RQ4 (Hiệu quả tham số)** | Chỉ cập nhật **14.966.784** tham số LoRA FP32 (**0,482659%** tổng tham số logic 3,10 tỷ), đóng băng hoàn toàn nền NF4. |
| **RQ5 (Chi phí huấn luyện)** | Tổng thời gian huấn luyện 3 epoch: **165.28 phút** trên RTX 4050 Laptop 6 GiB; dung lượng tệp trọng số adapter chuẩn PEFT khoảng ~57 MiB. |
| **RQ6 (Độ ổn định trên GPU 6 GiB)** | Hoàn thành đủ 2.142 bước cập nhật theo cấu hình khóa `2 × 8`, `max_length=256`, không có NaN/Inf chưa xử lý. |
| **RQ7 (Diễn biến qua 3 epoch)** | Đã đánh giá cả 3 ứng viên tại step 714, 1428 và 2142; ứng viên tốt nhất là **Epoch 3 (step 2142)** theo tiêu chí `macro_f1_desc`. |

## 2. Giới hạn và bước tiếp theo đã khóa

- Thực nghiệm dùng một seed (`42`), một kiến trúc (`Qwen2.5-3B-Instruct` NF4) và một phần cứng (`RTX 4050 Laptop 6 GiB`).
- Số mẫu lớp Trung tính trên Validation chỉ là 73 mẫu nên khoảng tin cậy bootstrap chịu ảnh hưởng độ nhạy từ lớp thiểu số.
- **Khóa mô hình cho đánh giá Test cuối cùng:** Best Adapter tại `adapters/e1_uit_vsfc_qwen3b_qlora_nf4/best_adapter` (research hash `47e880d682b81b75986bc427db21110c99cfa0b023154be844ccdd19f201812d`) đủ điều kiện chuyển sang đánh giá duy nhất một lần trên 3.166 mẫu UIT-VSFC Test và tích hợp vào ứng dụng Demo.
