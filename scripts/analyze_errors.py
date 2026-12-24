"""Bước 18: Phân tích lỗi định lượng và định tính trên UIT-VSFC (chỉ đọc predictions.jsonl đã có)."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SENTIMENT_LABELS: dict[int, str] = {
    0: "Tiêu cực",
    1: "Trung tính",
    2: "Tích cực",
}

TOPIC_LABELS: dict[int, str] = {
    0: "Giảng viên",
    1: "Chương trình đào tạo",
    2: "Cơ sở vật chất",
    3: "Khác",
}

# Độ dài chuỗi đầu vào suy luận Qwen2.5-3B-Instruct (input_tokens = khung prompt Zero-shot ~65 token + phản hồi).
TOKEN_LENGTH_BINS: tuple[tuple[str, int, int], ...] = (
    ("<=75", 0, 75),
    ("76-82", 76, 82),
    ("83-95", 83, 95),
    (">=96", 96, 10_000),
)

# Số đơn vị tách theo khoảng trắng (phân biệt rõ với số token Qwen theo AGENTS.md).
WHITESPACE_LENGTH_BINS: tuple[tuple[str, int, int], ...] = (
    ("<=10", 0, 10),
    ("11-17", 11, 17),
    ("18-30", 18, 30),
    (">=31", 31, 10_000),
)

QUALITATIVE_CODES: dict[str, str] = {
    "a": "Câu có cả khen và chê",
    "b": "Câu mô tả sự kiện nhưng có từ cảm xúc",
    "c": "Đề xuất/góp ý trung lập",
    "d": "Nhãn gốc có thể chưa nhất quán",
    "e": "Viết tắt/không dấu/sai chính tả hoặc ký hiệu mã hóa",
    "f": "Khác",
}

# Bảng gán nhãn định tính thủ công của agent cho TẤT CẢ 46 lỗi liên quan lớp Trung tính của E1 trên Validation
# (29 FN: nhãn thật = 1, dự đoán != 1; 17 FP: nhãn thật != 1, dự đoán = 1).
# Lưu ý: đây là gán nhãn thủ công đề xuất để người dùng rà soát, KHÔNG khẳng định nhãn gốc sai.
NEUTRAL_ERROR_ANNOTATIONS: dict[int, tuple[str, str]] = {
    # --- 29 mẫu FN Trung tính (true=1, E1 pred!=1) ---
    30: (
        "d",
        "Nội dung phản ánh sự bất cập giữa 'tự tìm hiểu' và 'hiểu được vấn đề', sắc thái phê bình rõ (Zero-shot và E1 đều đoán Tiêu cực); nhãn gốc Trung tính có thể chưa nhất quán.",
    ),
    87: (
        "e",
        "Câu mô tả quy định cộng điểm quá trình kèm lỗi thiếu dấu ('đươc'); thiếu từ cảm xúc rõ nhưng E1 và Zero-shot dự đoán Tiêu cực.",
    ),
    117: (
        "d",
        "Cụm từ khen trực tiếp ('sự nhiệt tình'), cả Zero-shot, Five-shot và E1 đều dự đoán Tích cực; nhãn gốc Trung tính có thể chưa nhất quán hoặc do tách câu khỏi ngữ cảnh.",
    ),
    154: (
        "b",
        "Mô tả sĩ số lớp lớn ('gần 140 sinh viên'), gợi bối cảnh phàn nàn lớp đông trong dữ liệu huấn luyện nên E1 dự đoán Tiêu cực (Zero-shot và Five-shot đúng Trung tính).",
    ),
    156: (
        "b",
        "Mô tả sự kiện tuân thủ kế hoạch nhưng cụm 'đúng quy trình' mang sắc thái đánh giá tích cực nên E1 và Zero-shot dự đoán Tích cực.",
    ),
    400: (
        "b",
        "Tường thuật hoạt động cho lớp tranh luận học thuật; từ 'tranh luận' gắn với dạy học tương tác nên cả ba mô hình đều dự đoán Tích cực.",
    ),
    469: (
        "b",
        "Nhận xét khách quan về sự đa dạng phương pháp giảng dạy nhưng có cụm từ về phương pháp dạy học dễ liên tưởng tích cực (E1 và Zero-shot đoán Tích cực).",
    ),
    532: (
        "c",
        "Đề xuất trung lập nhằm bổ sung học liệu ('mở rộng hệ thống bài giảng'); E1 chịu ảnh hưởng từ các câu góp ý mang nhãn Tiêu cực trong Train.",
    ),
    541: (
        "d",
        "Nêu rõ khó khăn về quỹ thời gian ('không thể vừa tìm hiểu vừa làm được'), cả ba mô hình đều dự đoán Tiêu cực; nhãn gốc Trung tính có thể chưa nhất quán.",
    ),
    548: (
        "f",
        "Câu cảm thán thiếu cực tính tường minh nếu tách khỏi ngữ cảnh (có thể khen hoặc chê, kèm lặp từ 'năm năm'); Zero-shot đoán Tiêu cực còn E1 đoán Tích cực.",
    ),
    569: (
        "e",
        "Mô tả nội dung học kèm cụm giới hạn 'chỉ được học', chứa token mã hóa dấu câu 'doubledot' và lỗi thiếu từ ('kỹ tổ chức') khiến E1 và Zero-shot đoán Tiêu cực.",
    ),
    610: (
        "d",
        "Đánh giá tiêu cực trực tiếp ('môn học rất khó hiểu'), cả ba mô hình đều dự đoán Tiêu cực; nhãn gốc Trung tính có thể chưa nhất quán.",
    ),
    618: (
        "d",
        "Câu khẳng định hài lòng trực tiếp ('có hài lòng'), cả ba mô hình đều dự đoán Tích cực; nhãn gốc Trung tính có thể chưa nhất quán.",
    ),
    718: (
        "b",
        "Nêu lý do không biết nhận xét nhưng chứa sự kiện tiêu cực mạnh ('giáo viên không đến lớp bữa nào') nên E1 và Zero-shot dự đoán Tiêu cực.",
    ),
    726: (
        "a",
        "Sắc thái pha trộn ở vùng ranh giới: vừa đạt mức tối thiểu ('đủ để thi') vừa ngụ ý chưa vượt trội; cả ba mô hình đều nghiêng về Tích cực.",
    ),
    836: (
        "a",
        "Đánh giá ranh giới khen nhẹ / bình thường ('dạy được'), vừa chấp nhận được vừa chưa nổi bật; cả ba mô hình đều dự đoán Tích cực.",
    ),
    837: (
        "d",
        "Lời cảm ơn trực tiếp mang sắc thái tích cực rõ ('em cảm ơn thầy nhiều ạ'), cả ba mô hình đều dự đoán Tích cực; nhãn gốc Trung tính có thể chưa nhất quán.",
    ),
    855: (
        "f",
        "Chỉ gồm một từ đơn ('nhanh .') thiếu hoàn toàn ngữ cảnh; Zero-shot và Five-shot giữ đúng Trung tính nhưng E1 đẩy sang Tích cực.",
    ),
    885: (
        "f",
        "Phản hồi ngoài phạm vi đánh giá ('em không học giáo viên này ạ !'); phủ định 'không' kèm dấu chấm than khiến cả ba mô hình đều dự đoán Tiêu cực.",
    ),
    985: (
        "d",
        "Cụm từ nêu điểm tích cực trực tiếp ('sự nhiệt tình của cô'), cả ba mô hình đều dự đoán Tích cực; nhãn gốc Trung tính có thể chưa nhất quán.",
    ),
    1060: (
        "b",
        "Mô tả hệ quả tích cực ('tạo cho sinh viên sự chủ động') có thể bị tách từ đoạn dài; chứa cụm từ giàu sắc thái tích cực nên cả ba mô hình đều đoán Tích cực.",
    ),
    1107: (
        "b",
        "Mô tả sự kiện trao đổi hoàn toàn bằng tiếng Anh; thường đi kèm đánh giá khen chuyên môn trong dữ liệu nên E1 đoán Tích cực (Zero-shot đoán Tiêu cực).",
    ),
    1110: (
        "f",
        "Cụm danh từ cụt thiếu vị ngữ đánh giá ('cách ứng dụng lý thuyết vào thực tế'); Zero-shot và Five-shot đúng Trung tính nhưng E1 liên tưởng ngữ cảnh khen.",
    ),
    1254: (
        "d",
        "Câu khen trực tiếp về chuyên môn ('thầy có kiến thức nhiều'), cả ba mô hình đều dự đoán Tích cực; nhãn gốc Trung tính có thể chưa nhất quán.",
    ),
    1280: (
        "d",
        "Lời cảm ơn trực tiếp ('cảm ơn thầy rất nhiều'), cả ba mô hình đều dự đoán Tích cực; nhãn gốc Trung tính có thể chưa nhất quán.",
    ),
    1357: (
        "a",
        "Kết hợp góp ý thiếu sót ('tăng tính thực tế... hơn một chút') với lời khen giả định ('là tuyệt vời'); Zero-shot/Five-shot đoán Tích cực còn E1 đoán Tiêu cực.",
    ),
    1409: (
        "c",
        "Đề xuất đổi mới phương pháp học tập ('áp dụng... thay vì dựa vào lý thuyết nhiều'); cấu trúc góp ý giống nhiều mẫu nhãn Tiêu cực trong Train khiến E1 đoán Tiêu cực.",
    ),
    1465: (
        "b",
        "Mô tả ngắn gọn cách ra đề ('dạy gì thi đó'), thiếu tính từ cảm xúc rõ nhưng dễ gợi hàm ý rập khuôn nên cả ba mô hình đều dự đoán Tiêu cực.",
    ),
    1539: (
        "c",
        "Đề xuất trung lập về việc đăng slide và bài tập lên Moodle; E1 áp dụng thiên lệch câu góp ý sang Tiêu cực từ tập Train.",
    ),
    # --- 17 mẫu FP Trung tính (true!=1, E1 pred=1) ---
    52: (
        "f",
        "Cụm mô tả thiếu chủ ngữ và từ cảm xúc tường minh (dạng liệt kê ý); cả ba mô hình đều dự đoán Trung tính trong khi nhãn gốc là Tích cực.",
    ),
    113: (
        "b",
        "Mô tả khách quan phương thức học ('chủ yếu dựa vào năng lực tự học'), không có từ phê phán trực tiếp; cả ba mô hình đều đoán Trung tính (nhãn gốc Tiêu cực).",
    ),
    161: (
        "a",
        "Hai đặc điểm trái chiều cảm nhận ('khá hiền' thiên tích cực, 'ít nói' dễ xem là hạn chế khi giảng); cả ba mô hình đều chọn Trung tính (nhãn gốc Tiêu cực).",
    ),
    222: (
        "b",
        "Mô tả nhịp độ giảng với sắc thái giảm nhẹ ('hơi đều và chậm'), không có từ chê gay gắt nên cả ba mô hình đều đoán Trung tính (nhãn gốc Tiêu cực).",
    ),
    374: (
        "e",
        "Nêu chưa từng gặp giảng viên kèm chuỗi ẩn danh 'wzjwz144'; tương tự mẫu 718/885 có nhãn Trung tính nên E1 và Five-shot đoán Trung tính (nhãn gốc Tiêu cực).",
    ),
    380: (
        "f",
        "Cụm động từ quá ngắn chỉ nêu hoạt động ('quay video quá trình dạy'), thiếu từ đánh giá khen/chê; cả ba mô hình đều đoán Trung tính (nhãn gốc Tích cực).",
    ),
    590: (
        "b",
        "Mô tả hoạt động lớp học ('có nhiều trò chơi nhỏ') không có tính từ đánh giá trực tiếp; cả ba mô hình đều đoán Trung tính (nhãn gốc Tích cực).",
    ),
    621: (
        "b",
        "Mô tả cách hỗ trợ thực hành kết hợp từ giới hạn ('chỉ') và từ tích cực ('hỗ trợ'); E1 và Five-shot đoán Trung tính, Zero-shot đoán Tích cực (nhãn gốc Tiêu cực).",
    ),
    635: (
        "f",
        "Mệnh đề mục đích bị tách rời khỏi câu chính ('để thay đổi không khí và vừa nghỉ giải lao'), thiếu ngữ cảnh; cả ba mô hình đều đoán Trung tính.",
    ),
    919: (
        "f",
        "Cụm danh từ cụt nêu ngôn ngữ giáo trình ('giáo trình tiếng anh'), thiếu vị ngữ đánh giá; cả ba mô hình đều đoán Trung tính (nhãn gốc Tiêu cực).",
    ),
    941: (
        "e",
        "Chứa từ tiếng Anh xen kẽ và chuỗi mã hóa điểm số '10 fraction 10' (ý chỉ 10/10) khiến E1 không nhận diện được đánh giá Tích cực nên đoán Trung tính.",
    ),
    1159: (
        "b",
        "Mô tả tuân thủ giờ giấc ở mức chuẩn cơ bản ('đảm bảo số giờ lên lớp'), thiếu từ khen mạnh; cả ba mô hình đều đoán Trung tính (nhãn gốc Tích cực).",
    ),
    1220: (
        "e",
        "Câu hỏi nêu không biết giảng viên kèm chuỗi ẩn danh 'wzjwz260'; cùng dạng ngoài phạm vi đánh giá với mẫu 885 nên E1 và Five-shot đoán Trung tính.",
    ),
    1301: (
        "f",
        "Bẫy khuôn phủ định ngắn ('không hài lòng điểm gì cả !'): E1 nhầm sang khuôn câu Trung tính ('không có ý kiến gì cả') dù Zero-shot và Five-shot đúng Tiêu cực.",
    ),
    1410: (
        "e",
        "Câu khen nhẹ rất ngắn ('cô hiền') đi kèm token biểu tượng cảm xúc mã hóa 'coloncontemn' khiến E1 và Five-shot dự đoán Trung tính (nhãn gốc Tích cực).",
    ),
    1426: (
        "f",
        "Mệnh đề giải thích nguyên nhân bị tách khỏi câu gốc ('do là hình thức thực hành 2'), thiếu từ cảm xúc; cả ba mô hình đều đoán Trung tính.",
    ),
    1518: (
        "d",
        "Nêu chưa từng gặp giảng viên trong khóa học (cùng nội dung với mẫu 718, 885 có nhãn gốc Trung tính và mẫu 374, 1220 có nhãn gốc Tiêu cực); ranh giới nhãn 0/1 có thể chưa nhất quán.",
    ),
}

# 10 ví dụ tiêu biểu E1 sửa đúng lỗi của Base Zero-shot trên Validation (dùng cho slide & demo).
SHOWCASE_IMPROVED_SPECS: tuple[tuple[int, str], ...] = (
    (33, "Câu góp ý lịch sự chứa từ tích cực ('tận tâm'); cả Zero-shot và Five-shot đều nhầm sang Tích cực, chỉ E1 sửa đúng Tiêu cực."),
    (55, "Đề nghị nâng cấp cơ sở vật chất có cụm 'thực hành tốt hơn'; Zero-shot đoán Tích cực, Five-shot đoán Trung tính, E1 nhận đúng Tiêu cực."),
    (67, "Phàn nàn dài nhiều mệnh đề phủ định; Base Zero-shot bị nhiễu đoán Tích cực, E1 nhận diện đúng Tiêu cực."),
    (69, "Phàn nàn ngắn pha tiếng Anh ('check mail'); cả Zero-shot và Five-shot đoán Trung tính, E1 sửa đúng Tiêu cực."),
    (1474, "Mô tả thiếu thốn cơ sở vật chất không dùng tính từ chê ('không có quạt'); cả Zero-shot và Five-shot đoán Trung tính, E1 sửa đúng Tiêu cực."),
    (18, "Phủ định kép mang nghĩa Trung tính ('không có bất cứ một lời phê bình nào'); cả Zero-shot và Five-shot đoán nhầm Tích cực, E1 sửa đúng Trung tính."),
    (616, "Góp ý nhẹ nhàng mang sắc thái trung lập; Base Zero-shot đoán Tiêu cực, E1 nhận đúng Trung tính."),
    (1125, "Phủ định kép ('không có điều nào không hài lòng'); cả Zero-shot và Five-shot đẩy sang Tích cực, E1 giữ đúng Trung tính."),
    (124, "Câu khen có chứa từ phủ định ('chưa hiểu'); Base Zero-shot bị bẫy từ phủ định đoán Tiêu cực, E1 sửa đúng Tích cực."),
    (620, "Câu khen giảng viên có mệnh đề tương phản tiêu cực về lớp học; Base Zero-shot đoán Tiêu cực, E1 tách đúng trọng tâm khen giảng viên."),
)

# 10 ví dụ tiêu biểu E1 làm hỏng dự đoán đúng của Base Zero-shot trên Validation (dùng cho slide & demo).
SHOWCASE_DEGRADED_SPECS: tuple[tuple[int, str], ...] = (
    (856, "Đảo cực tính 0→2 trên cụm phủ định kèm từ khen mạnh ('thiếu nhiệt tình'); Zero-shot và Five-shot đúng Tiêu cực, E1 bám mạnh vào 'nhiệt tình'."),
    (345, "Đảo cực tính 0→2 trên câu mô tả hành vi tiêu cực không dùng tính từ chê trực tiếp ('làm việc riêng khi sinh viên báo cáo')."),
    (1582, "Đảo cực tính 0→2 trên mô tả hành vi bất cẩn ('vừa dạy vừa chat hoặc gọi điện thoại thường xuyên'); Zero-shot và Five-shot đều đoán đúng Tiêu cực."),
    (494, "Tính từ nhạy cảm ngữ cảnh ('rất nghiêm khắc'): Zero-shot và Five-shot đoán đúng Tiêu cực theo ngữ cảnh sinh viên, E1 đoán Tích cực."),
    (1301, "Bẫy khuôn phủ định ngắn 0→1 ('không hài lòng điểm gì cả !'): E1 nhầm sang khuôn câu Trung tính dù Zero-shot và Five-shot đúng Tiêu cực."),
    (1518, "Vùng chồng lấn nhãn 0 và 1 cho nhóm câu 'chưa từng gặp giảng viên'; E1 và Five-shot đoán Trung tính giống mẫu 718/885."),
    (154, "Câu mô tả sĩ số lớp 1→0 ('gần 140 sinh viên'): E1 suy diễn sang phàn nàn lớp quá đông trong khi Zero-shot và Five-shot giữ đúng Trung tính."),
    (1110, "Cụm danh từ cụt 1→2 ('cách ứng dụng lý thuyết vào thực tế'): E1 gắn với ngữ cảnh khen thực tiễn, còn Zero-shot và Five-shot giữ đúng Trung tính."),
    (179, "Mặt trái thiên lệch câu góp ý 2→0: học mạnh quy luật 'góp ý → Tiêu cực' từ Train khiến E1 kéo cả đề xuất mang nhãn gốc Tích cực sang Tiêu cực."),
    (1379, "Mặt trái thiên lệch câu góp ý 2→0 tương tự mẫu 179: đề nghị giải nhiều bài tập có nhãn gốc Tích cực nhưng bị E1 kéo sang Tiêu cực."),
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Đọc tệp JSONL thành danh sách bản ghi."""
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def discover_official_runs(
    experiment_dir: Path,
    *,
    required_method: str | None = None,
    base_dir: Path | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Quét mọi run trong thư mục thực nghiệm và phân loại theo official=true từ metadata.json và metrics.json."""
    official_runs: list[dict[str, Any]] = []
    other_runs: list[dict[str, Any]] = []
    if not experiment_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục thực nghiệm: {experiment_dir}")

    for meta_path in sorted(experiment_dir.glob("*/metadata.json")):
        run_dir = meta_path.parent
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        metrics_path = run_dir / "metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
        official_meta = meta.get("official")
        official_metrics = metrics.get("official")
        is_official = bool(official_meta is True or official_metrics is True)
        status = meta.get("status")
        group = meta.get("group")
        method = meta.get("method")

        rel_dir = (
            run_dir.relative_to(base_dir).as_posix()
            if base_dir is not None and run_dir.is_relative_to(base_dir)
            else run_dir.as_posix()
        )
        info = {
            "run_id": meta.get("run_id", run_dir.name),
            "run_dir": rel_dir,
            "group": group,
            "method": method,
            "status": status,
            "official_in_metadata": official_meta,
            "official_in_metrics": official_metrics,
            "is_official": is_official,
            "has_predictions": (run_dir / "predictions.jsonl").is_file(),
        }
        method_ok = required_method is None or method == required_method
        if is_official and status == "completed" and group != "smoke" and method_ok:
            official_runs.append(info)
        else:
            other_runs.append(info)

    return {"official": official_runs, "other": other_runs}


def resolve_single_official_run(
    experiment_dir: Path,
    *,
    required_method: str | None = None,
    base_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Yêu cầu tồn tại duy nhất một run chính thức; báo lỗi rõ nếu không có hoặc có nhiều hơn một."""
    audit = discover_official_runs(
        experiment_dir,
        required_method=required_method,
        base_dir=base_dir,
    )
    official = audit["official"]
    if len(official) != 1:
        ids = [r["run_id"] for r in official]
        raise ValueError(
            f"Kỳ vọng đúng 1 run chính thức trong {experiment_dir} (method={required_method}), "
            f"nhưng tìm thấy {len(official)}: {ids}"
        )
    return official[0], audit


def align_predictions_by_index(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
) -> tuple[list[int], dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    """Đối chiếu tập original_index và true_id giữa hai tệp predictions.jsonl."""
    by_a = {int(r["original_index"]): r for r in rows_a}
    by_b = {int(r["original_index"]): r for r in rows_b}
    if len(by_a) != len(rows_a) or len(by_b) != len(rows_b):
        raise ValueError("Phát hiện trùng lặp original_index trong predictions.jsonl.")
    if by_a.keys() != by_b.keys():
        raise ValueError("Hai tệp predictions.jsonl không khớp tập original_index.")
    indices = sorted(by_a)
    for idx in indices:
        if int(by_a[idx]["true_id"]) != int(by_b[idx]["true_id"]):
            raise ValueError(f"Sai lệch true_id tại original_index={idx}.")
    return indices, by_a, by_b


def compute_per_class_transition(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
) -> dict[str, Any]:
    """Tính ma trận chuyển dịch A → B (đúng→đúng, sai→đúng, đúng→sai, sai→sai) theo từng lớp và tổng thể."""
    indices, by_a, by_b = align_predictions_by_index(rows_a, rows_b)
    y_true = np.array([int(by_a[i]["true_id"]) for i in indices], dtype=np.int64)
    pred_a = np.array([int(by_a[i]["predicted_id"]) for i in indices], dtype=np.int64)
    pred_b = np.array([int(by_b[i]["predicted_id"]) for i in indices], dtype=np.int64)

    ok_a = pred_a == y_true
    ok_b = pred_b == y_true

    def _summarize(mask: np.ndarray, row_id: str, label: str) -> dict[str, Any]:
        support = int(np.count_nonzero(mask))
        both_correct = int(np.count_nonzero(mask & ok_a & ok_b))
        improved = int(np.count_nonzero(mask & (~ok_a) & ok_b))
        degraded = int(np.count_nonzero(mask & ok_a & (~ok_b)))
        both_wrong = int(np.count_nonzero(mask & (~ok_a) & (~ok_b)))
        both_wrong_same = int(np.count_nonzero(mask & (~ok_a) & (~ok_b) & (pred_a == pred_b)))
        both_wrong_diff = int(np.count_nonzero(mask & (~ok_a) & (~ok_b) & (pred_a != pred_b)))
        changed = int(np.count_nonzero(mask & (pred_a != pred_b)))
        acc_a = (both_correct + degraded) / support if support else 0.0
        acc_b = (both_correct + improved) / support if support else 0.0
        return {
            "class_id": row_id,
            "class_name": label,
            "support": support,
            "both_correct": both_correct,
            "improved": improved,
            "degraded": degraded,
            "both_wrong": both_wrong,
            "both_wrong_same_pred": both_wrong_same,
            "both_wrong_diff_pred": both_wrong_diff,
            "net_correct_gain": improved - degraded,
            "prediction_changed": changed,
            "accuracy_a_pct": acc_a * 100.0,
            "accuracy_b_pct": acc_b * 100.0,
            "delta_accuracy_pp": (acc_b - acc_a) * 100.0,
        }

    per_class = [
        _summarize(y_true == cls_id, str(cls_id), SENTIMENT_LABELS[cls_id])
        for cls_id in (0, 1, 2)
    ]
    total = _summarize(np.ones_like(y_true, dtype=bool), "all", "Tổng cộng")
    return {"per_class": per_class, "total": total}


def verify_transition_against_saved(
    transition: dict[str, Any],
    saved_paired: dict[str, Any],
) -> None:
    """Đảm bảo ma trận chuyển dịch khớp tuyệt đối số liệu đã khóa trong paired_analysis.json / test_summary.json."""
    tot = transition["total"]
    keys = (
        "both_correct",
        "improved",
        "degraded",
        "both_wrong",
        "net_correct_gain",
        "prediction_changed",
    )
    for key in keys:
        if int(tot[key]) != int(saved_paired[key]):
            raise ValueError(
                f"Sai lệch chuyển dịch ở trường '{key}': tính={tot[key]} != đã lưu={saved_paired[key]}"
            )
    if int(tot["support"]) != int(saved_paired["n"]):
        raise ValueError(f"Sai lệch tổng mẫu: tính={tot['support']} != đã lưu={saved_paired['n']}")
    # Kiểm tra tổng 3 lớp khớp dòng tổng cộng.
    for key in ("support", *keys):
        cls_sum = sum(int(r[key]) for r in transition["per_class"])
        if cls_sum != int(tot[key]):
            raise ValueError(f"Tổng theo 3 lớp ở '{key}' ({cls_sum}) != tổng cộng ({tot[key]}).")


def compute_error_pairs(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Thống kê lỗi theo từng cặp (nhãn thật → dự đoán), giữ thứ tự chuẩn 0/1/2."""
    total = len(rows)
    class_support = Counter(int(r["true_id"]) for r in rows)
    pair_counts: Counter[tuple[int, int]] = Counter()
    invalid_count = 0
    for r in rows:
        t = int(r["true_id"])
        p = int(r["predicted_id"])
        if p == -1:
            invalid_count += 1
        if t != p:
            pair_counts[(t, p)] += 1

    total_errors = sum(pair_counts.values())
    pairs_list: list[dict[str, Any]] = []
    # Liệt kê đủ 6 cặp hợp lệ (t != p) để không bỏ sót cặp bằng 0.
    all_pairs = [(t, p) for t in (0, 1, 2) for p in (0, 1, 2) if t != p]
    if invalid_count > 0:
        for t in (0, 1, 2):
            if pair_counts[(t, -1)] > 0:
                all_pairs.append((t, -1))

    for t, p in all_pairs:
        cnt = int(pair_counts[(t, p)])
        sup = int(class_support[t])
        pred_name = SENTIMENT_LABELS[p] if p in SENTIMENT_LABELS else "Không hợp lệ"
        pairs_list.append(
            {
                "true_id": t,
                "true_name": SENTIMENT_LABELS[t],
                "predicted_id": p,
                "predicted_name": pred_name,
                "pair_label": f"{SENTIMENT_LABELS[t]} → {pred_name}",
                "count": cnt,
                "share_of_errors_pct": (cnt / total_errors * 100.0) if total_errors else 0.0,
                "share_of_true_class_pct": (cnt / sup * 100.0) if sup else 0.0,
                "share_of_total_pct": (cnt / total * 100.0) if total else 0.0,
            }
        )

    pairs_list.sort(key=lambda item: (-item["count"], item["true_id"], item["predicted_id"]))
    neu_fn_neg = int(pair_counts[(1, 0)])
    neu_fn_pos = int(pair_counts[(1, 2)])
    neu_fp_neg = int(pair_counts[(0, 1)])
    neu_fp_pos = int(pair_counts[(2, 1)])
    return {
        "total_samples": total,
        "total_errors": total_errors,
        "error_rate_pct": (total_errors / total * 100.0) if total else 0.0,
        "invalid_count": invalid_count,
        "neutral_summary": {
            "support": int(class_support[1]),
            "fn_total": neu_fn_neg + neu_fn_pos,
            "fn_to_negative": neu_fn_neg,
            "fn_to_positive": neu_fn_pos,
            "fp_total": neu_fp_neg + neu_fp_pos,
            "fp_from_negative": neu_fp_neg,
            "fp_from_positive": neu_fp_pos,
            "union_neutral_errors": neu_fn_neg + neu_fn_pos + neu_fp_neg + neu_fp_pos,
            "union_share_of_all_errors_pct": (
                (neu_fn_neg + neu_fn_pos + neu_fp_neg + neu_fp_pos) / total_errors * 100.0
                if total_errors
                else 0.0
            ),
        },
        "pairs": pairs_list,
    }


def assign_length_bin(value: int, bins: tuple[tuple[str, int, int], ...]) -> str:
    """Ánh xạ một giá trị độ dài nguyên sang nhãn khoảng tương ứng."""
    for label, lo, hi in bins:
        if lo <= value <= hi:
            return label
    raise ValueError(f"Giá trị độ dài {value} không nằm trong bất kỳ khoảng nào: {bins}")


def compute_group_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: list[Any],
    group_order: list[Any],
    group_labels: dict[Any, str],
) -> list[dict[str, Any]]:
    """Tính tỷ lệ lỗi, Accuracy, Macro-F1 và F1 Trung tính cho từng nhóm (topic hoặc khoảng độ dài)."""
    if not (len(y_true) == len(y_pred) == len(groups)):
        raise ValueError("Độ dài y_true, y_pred và groups không khớp nhau.")
    total_all = len(y_true)
    group_arr = np.array(groups, dtype=object)
    rows: list[dict[str, Any]] = []

    for g in group_order:
        mask = group_arr == g
        n = int(np.count_nonzero(mask))
        yt = y_true[mask]
        yp = y_pred[mask]
        correct = int(np.count_nonzero(yt == yp)) if n else 0
        errors = n - correct
        error_rate = (errors / n * 100.0) if n else 0.0
        accuracy = (correct / n * 100.0) if n else 0.0

        class_f1s: list[float] = []
        present_f1s: list[float] = []
        neu_stats: dict[str, Any] = {}
        for cls_id in (0, 1, 2):
            tp = int(np.count_nonzero((yt == cls_id) & (yp == cls_id))) if n else 0
            fp = int(np.count_nonzero((yt != cls_id) & (yp == cls_id))) if n else 0
            fn = int(np.count_nonzero((yt == cls_id) & (yp != cls_id))) if n else 0
            sup = tp + fn
            prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            rec = (tp / sup) if sup > 0 else 0.0
            f1 = (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
            class_f1s.append(f1)
            if sup > 0:
                present_f1s.append(f1)
            if cls_id == 1:
                neu_stats = {
                    "neutral_support": sup,
                    "neutral_tp": tp,
                    "neutral_fp": fp,
                    "neutral_fn": fn,
                    "neutral_precision_pct": prec * 100.0,
                    "neutral_recall_pct": rec * 100.0,
                    "neutral_f1_pct": f1 * 100.0,
                }

        macro_f1 = (sum(class_f1s) / 3.0 * 100.0) if n else 0.0
        present_macro_f1 = (sum(present_f1s) / len(present_f1s) * 100.0) if present_f1s else 0.0
        rows.append(
            {
                "group_id": str(g),
                "group_label": group_labels[g],
                "n": n,
                "share_pct": (n / total_all * 100.0) if total_all else 0.0,
                "correct": correct,
                "errors": errors,
                "error_rate_pct": error_rate,
                "accuracy_pct": accuracy,
                "macro_f1_pct": macro_f1,
                "present_classes": len(present_f1s),
                "present_macro_f1_pct": present_macro_f1,
                **neu_stats,
            }
        )
    return rows


def build_qualitative_neutral_table(
    rows_e1: list[dict[str, Any]],
    rows_zero: list[dict[str, Any]],
    rows_few: list[dict[str, Any]],
    text_records: dict[int, dict[str, Any]],
    annotations: dict[int, tuple[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Lập bảng chi tiết tất cả lỗi Trung tính của E1 trên Validation kèm thống kê mã nguyên nhân (a)–(f)."""
    _, by_z, by_e = align_predictions_by_index(rows_zero, rows_e1)
    _, _, by_f = align_predictions_by_index(rows_e1, rows_few)

    neutral_error_indices = sorted(
        idx
        for idx, er in by_e.items()
        if (int(er["true_id"]) == 1 and int(er["predicted_id"]) != 1)
        or (int(er["true_id"]) != 1 and int(er["predicted_id"]) == 1)
    )
    if set(neutral_error_indices) != set(annotations.keys()):
        missing = sorted(set(neutral_error_indices) - set(annotations.keys()))
        extra = sorted(set(annotations.keys()) - set(neutral_error_indices))
        raise ValueError(
            f"Bảng gán nhãn định tính không khớp tập lỗi Trung tính (thiếu={missing}, thừa={extra})."
        )

    detailed: list[dict[str, Any]] = []
    fn_counter: Counter[str] = Counter()
    fp_counter: Counter[str] = Counter()

    for idx in neutral_error_indices:
        er = by_e[idx]
        zr = by_z[idx]
        fr = by_f[idx]
        txt = text_records[idx]
        true_id = int(er["true_id"])
        pred_e1 = int(er["predicted_id"])
        role = "FN_Trung_tinh" if true_id == 1 else "FP_Trung_tinh"
        code, reason = annotations[idx]
        if code not in QUALITATIVE_CODES:
            raise ValueError(f"Mã nguyên nhân không hợp lệ '{code}' tại index={idx}.")
        if role == "FN_Trung_tinh":
            fn_counter[code] += 1
        else:
            fp_counter[code] += 1

        sentence = str(txt["sentence"])
        topic_id = int(txt["topic"])
        detailed.append(
            {
                "original_index": idx,
                "error_role": role,
                "true_id": true_id,
                "true_name": SENTIMENT_LABELS[true_id],
                "e1_predicted_id": pred_e1,
                "e1_predicted_name": SENTIMENT_LABELS[pred_e1],
                "zero_shot_predicted_id": int(zr["predicted_id"]),
                "zero_shot_predicted_name": SENTIMENT_LABELS[int(zr["predicted_id"])],
                "few_shot_predicted_id": int(fr["predicted_id"]),
                "few_shot_predicted_name": SENTIMENT_LABELS[int(fr["predicted_id"])],
                "topic_id": topic_id,
                "topic_name": TOPIC_LABELS[topic_id],
                "input_tokens": int(er["input_tokens"]),
                "whitespace_units": len(sentence.split()),
                "sentence": sentence,
                "cause_code": code,
                "cause_category": QUALITATIVE_CODES[code],
                "cause_reason": reason,
                "annotation_source": "manual_by_agent_needs_user_review",
            }
        )

    # Sắp xếp: FN trước (theo index tăng), rồi FP (theo index tăng).
    detailed.sort(key=lambda r: (0 if r["error_role"] == "FN_Trung_tinh" else 1, r["original_index"]))

    total_fn = sum(fn_counter.values())
    total_fp = sum(fp_counter.values())
    total_all = total_fn + total_fp
    summary: list[dict[str, Any]] = []
    for code, label in QUALITATIVE_CODES.items():
        c_fn = int(fn_counter[code])
        c_fp = int(fp_counter[code])
        c_tot = c_fn + c_fp
        summary.append(
            {
                "cause_code": code,
                "cause_category": label,
                "fn_count": c_fn,
                "fn_share_pct": (c_fn / total_fn * 100.0) if total_fn else 0.0,
                "fp_count": c_fp,
                "fp_share_pct": (c_fp / total_fp * 100.0) if total_fp else 0.0,
                "total_count": c_tot,
                "total_share_pct": (c_tot / total_all * 100.0) if total_all else 0.0,
            }
        )
    return detailed, summary


def build_showcase_examples(
    rows_zero: list[dict[str, Any]],
    rows_few: list[dict[str, Any]],
    rows_e1: list[dict[str, Any]],
    text_records: dict[int, dict[str, Any]],
    specs: tuple[tuple[int, str], ...],
    *,
    expected_kind: str,
) -> list[dict[str, Any]]:
    """Trích xuất và xác minh danh sách ví dụ tiêu biểu improved/degraded trên Validation."""
    _, by_z, by_e = align_predictions_by_index(rows_zero, rows_e1)
    _, _, by_f = align_predictions_by_index(rows_e1, rows_few)

    out: list[dict[str, Any]] = []
    seen: set[int] = set()
    for rank, (idx, note) in enumerate(specs, start=1):
        if idx in seen:
            raise ValueError(f"Trùng original_index={idx} trong danh sách ví dụ {expected_kind}.")
        seen.add(idx)
        zr, fr, er = by_z[idx], by_f[idx], by_e[idx]
        true_id = int(er["true_id"])
        z_ok = int(zr["predicted_id"]) == true_id
        e_ok = int(er["predicted_id"]) == true_id
        if expected_kind == "improved" and not (not z_ok and e_ok):
            raise ValueError(f"Mẫu index={idx} không phải trường hợp improved (Base sai -> E1 đúng).")
        if expected_kind == "degraded" and not (z_ok and not e_ok):
            raise ValueError(f"Mẫu index={idx} không phải trường hợp degraded (Base đúng -> E1 sai).")

        txt = text_records[idx]
        topic_id = int(txt["topic"])
        sentence = str(txt["sentence"])
        out.append(
            {
                "rank": rank,
                "original_index": idx,
                "transition_type": expected_kind,
                "topic_id": topic_id,
                "topic_name": TOPIC_LABELS[topic_id],
                "input_tokens": int(er["input_tokens"]),
                "whitespace_units": len(sentence.split()),
                "true_id": true_id,
                "true_name": SENTIMENT_LABELS[true_id],
                "zero_shot_predicted_id": int(zr["predicted_id"]),
                "zero_shot_predicted_name": SENTIMENT_LABELS[int(zr["predicted_id"])],
                "few_shot_predicted_id": int(fr["predicted_id"]),
                "few_shot_predicted_name": SENTIMENT_LABELS[int(fr["predicted_id"])],
                "e1_predicted_id": int(er["predicted_id"]),
                "e1_predicted_name": SENTIMENT_LABELS[int(er["predicted_id"])],
                "sentence": sentence,
                "analysis_note": note,
            }
        )
    return out


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    """Ghi danh sách dict ra tệp CSV chuẩn UTF-8 (có BOM để Excel đọc tiếng Việt sạch nếu cần? Không: UTF-8 chuẩn nhất quán repo)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        if fieldnames is None:
            raise ValueError("Không thể ghi CSV rỗng khi thiếu fieldnames.")
        cols = fieldnames
    else:
        cols = fieldnames or list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in cols})


def plot_error_by_topic(
    val_base: list[dict[str, Any]],
    val_e1: list[dict[str, Any]],
    test_base: list[dict[str, Any]],
    test_e1: list[dict[str, Any]],
    out_path: Path,
) -> Path:
    """Vẽ biểu đồ 300 DPI: tỷ lệ lỗi và F1 Trung tính theo chủ đề (0–3) trên Validation (chính) và Test (mô tả)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 300,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), sharex=False)
    labels = [f"{r['group_id']} — {r['group_label']}" for r in val_e1]
    short_labels = ["0: Giảng viên", "1: CT đào tạo", "2: Cơ sở VC", "3: Khác"]
    x = np.arange(len(labels))
    w = 0.36

    panels = [
        (0, "Validation (Phân tích chính, N = 1.583)", val_base, val_e1),
        (1, "Test (Mô tả sau khi khóa mô hình, N = 3.166)", test_base, test_e1),
    ]
    for row_idx, split_title, base_rows, e1_rows in panels:
        # Cột trái: Tỷ lệ lỗi (%)
        ax_err = axes[row_idx, 0]
        base_err = [r["error_rate_pct"] for r in base_rows]
        e1_err = [r["error_rate_pct"] for r in e1_rows]
        b1 = ax_err.bar(x - w / 2, base_err, w, label="Base Zero-shot", color="#6baed6")
        b2 = ax_err.bar(x + w / 2, e1_err, w, label="E1 QLoRA (Best)", color="#238b45")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax_err.annotate(
                    f"{h:.2f}%",
                    (bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                )
        ax_err.set_xticks(x)
        ax_err.set_xticklabels(
            [f"{sl}\n(n={r['n']})" for sl, r in zip(short_labels, e1_rows, strict=True)],
            fontsize=9,
        )
        ax_err.set_ylim(0, max(max(base_err), max(e1_err)) * 1.24 + 2.0)
        ax_err.set_ylabel("Tỷ lệ lỗi (%)")
        ax_err.set_title(f"{split_title}\nTỷ lệ lỗi theo chủ đề", fontsize=10.5, weight="bold")
        ax_err.grid(axis="y", alpha=0.25)
        ax_err.legend(frameon=False, fontsize=9)

        # Cột phải: F1 Trung tính (%)
        ax_nf1 = axes[row_idx, 1]
        base_nf1 = [r["neutral_f1_pct"] for r in base_rows]
        e1_nf1 = [r["neutral_f1_pct"] for r in e1_rows]
        b3 = ax_nf1.bar(x - w / 2, base_nf1, w, label="Base Zero-shot", color="#9ecae1")
        b4 = ax_nf1.bar(x + w / 2, e1_nf1, w, label="E1 QLoRA (Best)", color="#756bb1")
        for bars in (b3, b4):
            for bar in bars:
                h = bar.get_height()
                ax_nf1.annotate(
                    f"{h:.1f}%",
                    (bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                )
        ax_nf1.set_xticks(x)
        ax_nf1.set_xticklabels(
            [f"{sl}\n(TT={r['neutral_support']})" for sl, r in zip(short_labels, e1_rows, strict=True)],
            fontsize=9,
        )
        ax_nf1.set_ylim(0, 114)
        ax_nf1.set_ylabel("F1 lớp Trung tính (%)")
        ax_nf1.set_title(f"{split_title}\nF1 lớp Trung tính theo chủ đề (TT = support Trung tính)", fontsize=10.5, weight="bold")
        ax_nf1.grid(axis="y", alpha=0.25)
        ax_nf1.legend(frameon=False, fontsize=9)

    fig.suptitle(
        "Phân tích lỗi theo chủ đề (Topic 0–3): Base Zero-shot so với E1 QLoRA trên UIT-VSFC",
        fontsize=12.5,
        weight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_error_by_token_length(
    val_base: list[dict[str, Any]],
    val_e1: list[dict[str, Any]],
    test_base: list[dict[str, Any]],
    test_e1: list[dict[str, Any]],
    out_path: Path,
) -> Path:
    """Vẽ biểu đồ 300 DPI: tỷ lệ lỗi và F1 Trung tính theo độ dài chuỗi đầu vào (input_tokens Qwen)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 300,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), sharex=False)
    bin_labels = [r["group_label"] for r in val_e1]
    x = np.arange(len(bin_labels))
    w = 0.36

    panels = [
        (0, "Validation (Phân tích chính, N = 1.583)", val_base, val_e1),
        (1, "Test (Mô tả sau khi khóa mô hình, N = 3.166)", test_base, test_e1),
    ]
    for row_idx, split_title, base_rows, e1_rows in panels:
        ax_err = axes[row_idx, 0]
        base_err = [r["error_rate_pct"] for r in base_rows]
        e1_err = [r["error_rate_pct"] for r in e1_rows]
        b1 = ax_err.bar(x - w / 2, base_err, w, label="Base Zero-shot", color="#6baed6")
        b2 = ax_err.bar(x + w / 2, e1_err, w, label="E1 QLoRA (Best)", color="#238b45")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax_err.annotate(
                    f"{h:.2f}%",
                    (bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                )
        ax_err.set_xticks(x)
        ax_err.set_xticklabels(
            [f"{bl} tok\n(n={r['n']})" for bl, r in zip(bin_labels, e1_rows, strict=True)],
            fontsize=9,
        )
        ax_err.set_ylim(0, max(max(base_err), max(e1_err)) * 1.24 + 2.0)
        ax_err.set_ylabel("Tỷ lệ lỗi (%)")
        ax_err.set_title(f"{split_title}\nTỷ lệ lỗi theo nhóm độ dài đầu vào", fontsize=10.5, weight="bold")
        ax_err.grid(axis="y", alpha=0.25)
        ax_err.legend(frameon=False, fontsize=9)

        ax_nf1 = axes[row_idx, 1]
        base_nf1 = [r["neutral_f1_pct"] for r in base_rows]
        e1_nf1 = [r["neutral_f1_pct"] for r in e1_rows]
        b3 = ax_nf1.bar(x - w / 2, base_nf1, w, label="Base Zero-shot", color="#9ecae1")
        b4 = ax_nf1.bar(x + w / 2, e1_nf1, w, label="E1 QLoRA (Best)", color="#756bb1")
        for bars in (b3, b4):
            for bar in bars:
                h = bar.get_height()
                ax_nf1.annotate(
                    f"{h:.1f}%",
                    (bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                )
        ax_nf1.set_xticks(x)
        ax_nf1.set_xticklabels(
            [f"{bl} tok\n(TT={r['neutral_support']})" for bl, r in zip(bin_labels, e1_rows, strict=True)],
            fontsize=9,
        )
        ax_nf1.set_ylim(0, 108)
        ax_nf1.set_ylabel("F1 lớp Trung tính (%)")
        ax_nf1.set_title(f"{split_title}\nF1 lớp Trung tính theo nhóm độ dài (TT = support Trung tính)", fontsize=10.5, weight="bold")
        ax_nf1.grid(axis="y", alpha=0.25)
        ax_nf1.legend(frameon=False, fontsize=9)

    fig.suptitle(
        "Phân tích lỗi theo độ dài chuỗi đầu vào Qwen (input_tokens ≈ 65 token khung + phản hồi)",
        fontsize=12.2,
        weight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def run_analysis(
    *,
    root: Path = ROOT,
    out_dir: Path | None = None,
    figures_dir: Path | None = None,
    skip_plots: bool = False,
) -> dict[str, Any]:
    """Thực thi trọn bộ phân tích lỗi định lượng và định tính từ các predictions.jsonl đã có."""
    results_root = root / "results"
    out_dir = out_dir or (results_root / "error_analysis")
    figures_dir = figures_dir or (root / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Xác định run chính thức (official=true) từ metadata.json + metrics.json.
    z_run, z_audit = resolve_single_official_run(
        results_root / "e0_uit_vsfc_qwen3b_zero_shot_nf4",
        base_dir=root,
    )
    f_run, f_audit = resolve_single_official_run(
        results_root / "e0_uit_vsfc_qwen3b_few_shot_5_nf4",
        base_dir=root,
    )
    e1_eval_run, e1_audit = resolve_single_official_run(
        results_root / "e1_uit_vsfc_qwen3b_qlora_nf4",
        required_method="qlora_candidate_eval",
        base_dir=root,
    )

    e1_eval_dir = root / e1_eval_run["run_dir"]
    selection = json.loads((e1_eval_dir / "selection_summary.json").read_text(encoding="utf-8"))
    best_step = int(selection["best"]["global_step"])
    paired_val_saved = json.loads((e1_eval_dir / "paired_analysis.json").read_text(encoding="utf-8"))

    test_dir = results_root / "final_test_uit_vsfc/official_test"
    test_summary_saved = json.loads((test_dir / "test_summary.json").read_text(encoding="utf-8"))

    # 2. Đọc predictions.jsonl đã có (không chạy lại suy luận).
    val_zero_rows = load_jsonl((root / z_run["run_dir"]) / "predictions.jsonl")
    val_few_rows = load_jsonl((root / f_run["run_dir"]) / "predictions.jsonl")
    val_e1_rows = load_jsonl(e1_eval_dir / f"candidate_step_{best_step:06d}/predictions.jsonl")

    test_zero_rows = load_jsonl(test_dir / "base_zero_shot/predictions.jsonl")
    test_e1_rows = load_jsonl(test_dir / "e1_qlora_best/predictions.jsonl")

    # 3. Đọc bảng văn bản/chủ đề Validation v1 và Test gốc (chỉ đọc, không sửa).
    val_df = pd.read_parquet(root / "data/processed/uit_vsfc/v1/text/validation.parquet")
    test_df = pd.read_parquet(root / "data/raw/uit_vsfc/default/test/0000.parquet")
    test_df = test_df.reset_index(drop=False).rename(columns={"index": "original_index"})

    val_text_by_idx = {
        int(row["original_index"]): {
            "sentence": str(row["sentence"]),
            "topic": int(row["topic"]),
            "sentiment": int(row["sentiment"]),
        }
        for row in val_df.to_dict(orient="records")
    }
    test_meta_by_idx = {
        int(row["original_index"]): {
            "sentence": str(row["sentence"]),
            "topic": int(row["topic"]),
            "sentiment": int(row["sentiment"]),
        }
        for row in test_df.to_dict(orient="records")
    }

    # Đối chiếu nhãn thật giữa dữ liệu và predictions.
    for row in val_e1_rows:
        idx = int(row["original_index"])
        if val_text_by_idx[idx]["sentiment"] != int(row["true_id"]):
            raise ValueError(f"Sai lệch nhãn thật Validation tại index={idx}.")
    for row in test_e1_rows:
        idx = int(row["original_index"])
        if test_meta_by_idx[idx]["sentiment"] != int(row["true_id"]):
            raise ValueError(f"Sai lệch nhãn thật Test tại index={idx}.")

    # 4. Ma trận chuyển dịch theo từng lớp & xác minh khớp tuyệt đối paired_analysis.json / test_summary.json.
    val_trans_zero_e1 = compute_per_class_transition(val_zero_rows, val_e1_rows)
    verify_transition_against_saved(val_trans_zero_e1, paired_val_saved["comp_zero"])

    val_trans_few_e1 = compute_per_class_transition(val_few_rows, val_e1_rows)
    verify_transition_against_saved(val_trans_few_e1, paired_val_saved["comp_few"])

    test_trans_zero_e1 = compute_per_class_transition(test_zero_rows, test_e1_rows)
    verify_transition_against_saved(test_trans_zero_e1, test_summary_saved["paired_comparison"])

    write_csv(
        out_dir / "val_transition_zero_to_e1_by_class.csv",
        [*val_trans_zero_e1["per_class"], val_trans_zero_e1["total"]],
    )
    write_csv(
        out_dir / "val_transition_few_to_e1_by_class.csv",
        [*val_trans_few_e1["per_class"], val_trans_few_e1["total"]],
    )
    write_csv(
        out_dir / "test_transition_zero_to_e1_by_class.csv",
        [*test_trans_zero_e1["per_class"], test_trans_zero_e1["total"]],
    )

    # 5. Lỗi theo cặp (nhãn thật → dự đoán).
    val_pairs_zero = compute_error_pairs(val_zero_rows)
    val_pairs_few = compute_error_pairs(val_few_rows)
    val_pairs_e1 = compute_error_pairs(val_e1_rows)
    test_pairs_zero = compute_error_pairs(test_zero_rows)
    test_pairs_e1 = compute_error_pairs(test_e1_rows)

    write_csv(out_dir / "val_e1_error_pairs.csv", val_pairs_e1["pairs"])
    write_csv(out_dir / "val_zero_shot_error_pairs.csv", val_pairs_zero["pairs"])
    write_csv(out_dir / "val_few_shot_error_pairs.csv", val_pairs_few["pairs"])
    write_csv(out_dir / "test_e1_error_pairs.csv", test_pairs_e1["pairs"])
    write_csv(out_dir / "test_zero_shot_error_pairs.csv", test_pairs_zero["pairs"])

    # 6. Phân tích theo topic (0–3) và theo độ dài token (cùng đối chiếu độ dài khoảng trắng).
    def _split_arrays(rows: list[dict[str, Any]], meta_by_idx: dict[int, dict[str, Any]]) -> dict[str, Any]:
        ordered = sorted(rows, key=lambda r: int(r["original_index"]))
        y_true = np.array([int(r["true_id"]) for r in ordered], dtype=np.int64)
        y_pred = np.array([int(r["predicted_id"]) for r in ordered], dtype=np.int64)
        topics = [meta_by_idx[int(r["original_index"])]["topic"] for r in ordered]
        tok_bins = [assign_length_bin(int(r["input_tokens"]), TOKEN_LENGTH_BINS) for r in ordered]
        ws_bins = [
            assign_length_bin(len(meta_by_idx[int(r["original_index"])]["sentence"].split()), WHITESPACE_LENGTH_BINS)
            for r in ordered
        ]
        return {"y_true": y_true, "y_pred": y_pred, "topics": topics, "tok_bins": tok_bins, "ws_bins": ws_bins}

    val_z_arr = _split_arrays(val_zero_rows, val_text_by_idx)
    val_e_arr = _split_arrays(val_e1_rows, val_text_by_idx)
    test_z_arr = _split_arrays(test_zero_rows, test_meta_by_idx)
    test_e_arr = _split_arrays(test_e1_rows, test_meta_by_idx)

    topic_order = [0, 1, 2, 3]
    tok_order = [b[0] for b in TOKEN_LENGTH_BINS]
    tok_labels = {b[0]: b[0] for b in TOKEN_LENGTH_BINS}
    ws_order = [b[0] for b in WHITESPACE_LENGTH_BINS]
    ws_labels = {b[0]: b[0] for b in WHITESPACE_LENGTH_BINS}

    val_topic_zero = compute_group_metrics(val_z_arr["y_true"], val_z_arr["y_pred"], val_z_arr["topics"], topic_order, TOPIC_LABELS)
    val_topic_e1 = compute_group_metrics(val_e_arr["y_true"], val_e_arr["y_pred"], val_e_arr["topics"], topic_order, TOPIC_LABELS)
    test_topic_zero = compute_group_metrics(test_z_arr["y_true"], test_z_arr["y_pred"], test_z_arr["topics"], topic_order, TOPIC_LABELS)
    test_topic_e1 = compute_group_metrics(test_e_arr["y_true"], test_e_arr["y_pred"], test_e_arr["topics"], topic_order, TOPIC_LABELS)

    val_tok_zero = compute_group_metrics(val_z_arr["y_true"], val_z_arr["y_pred"], val_z_arr["tok_bins"], tok_order, tok_labels)
    val_tok_e1 = compute_group_metrics(val_e_arr["y_true"], val_e_arr["y_pred"], val_e_arr["tok_bins"], tok_order, tok_labels)
    test_tok_zero = compute_group_metrics(test_z_arr["y_true"], test_z_arr["y_pred"], test_z_arr["tok_bins"], tok_order, tok_labels)
    test_tok_e1 = compute_group_metrics(test_e_arr["y_true"], test_e_arr["y_pred"], test_e_arr["tok_bins"], tok_order, tok_labels)

    val_ws_e1 = compute_group_metrics(val_e_arr["y_true"], val_e_arr["y_pred"], val_e_arr["ws_bins"], ws_order, ws_labels)
    test_ws_e1 = compute_group_metrics(test_e_arr["y_true"], test_e_arr["y_pred"], test_e_arr["ws_bins"], ws_order, ws_labels)

    def _tag(rows: list[dict[str, Any]], split: str, model: str) -> list[dict[str, Any]]:
        return [{"split": split, "model": model, **r} for r in rows]

    write_csv(
        out_dir / "error_by_topic.csv",
        [
            *_tag(val_topic_zero, "validation", "base_zero_shot"),
            *_tag(val_topic_e1, "validation", "e1_qlora_best"),
            *_tag(test_topic_zero, "test_descriptive", "base_zero_shot"),
            *_tag(test_topic_e1, "test_descriptive", "e1_qlora_best"),
        ],
    )
    write_csv(
        out_dir / "error_by_token_length.csv",
        [
            *_tag(val_tok_zero, "validation", "base_zero_shot"),
            *_tag(val_tok_e1, "validation", "e1_qlora_best"),
            *_tag(test_tok_zero, "test_descriptive", "base_zero_shot"),
            *_tag(test_tok_e1, "test_descriptive", "e1_qlora_best"),
        ],
    )
    write_csv(
        out_dir / "error_by_whitespace_length.csv",
        [
            *_tag(val_ws_e1, "validation", "e1_qlora_best"),
            *_tag(test_ws_e1, "test_descriptive", "e1_qlora_best"),
        ],
    )

    # 7. Định tính toàn bộ 46 lỗi Trung tính của E1 trên Validation.
    qual_rows, qual_summary = build_qualitative_neutral_table(
        val_e1_rows,
        val_zero_rows,
        val_few_rows,
        val_text_by_idx,
        NEUTRAL_ERROR_ANNOTATIONS,
    )
    write_csv(out_dir / "val_e1_neutral_errors_qualitative.csv", qual_rows)
    write_csv(out_dir / "val_e1_neutral_errors_cause_summary.csv", qual_summary)

    # 8. 10 ví dụ Improved và 10 ví dụ Degraded trên Validation (dùng cho slide và demo).
    showcase_improved = build_showcase_examples(
        val_zero_rows,
        val_few_rows,
        val_e1_rows,
        val_text_by_idx,
        SHOWCASE_IMPROVED_SPECS,
        expected_kind="improved",
    )
    showcase_degraded = build_showcase_examples(
        val_zero_rows,
        val_few_rows,
        val_e1_rows,
        val_text_by_idx,
        SHOWCASE_DEGRADED_SPECS,
        expected_kind="degraded",
    )
    write_csv(out_dir / "val_showcase_10_improved.csv", showcase_improved)
    write_csv(out_dir / "val_showcase_10_degraded.csv", showcase_degraded)

    # 9. Vẽ biểu đồ 300 DPI.
    created_figures: list[str] = []
    if not skip_plots:
        p34a = plot_error_by_topic(
            val_topic_zero,
            val_topic_e1,
            test_topic_zero,
            test_topic_e1,
            figures_dir / "34_error_by_topic.png",
        )
        p34b = plot_error_by_token_length(
            val_tok_zero,
            val_tok_e1,
            test_tok_zero,
            test_tok_e1,
            figures_dir / "34_error_by_token_length.png",
        )
        created_figures = [p34a.name, p34b.name]

    summary_payload = {
        "official_run_audit": {
            "e0_zero_shot": z_audit,
            "e0_few_shot": f_audit,
            "e1_candidate_eval": e1_audit,
            "selected_best_step": best_step,
        },
        "validation": {
            "transition_zero_to_e1": val_trans_zero_e1,
            "transition_few_to_e1": val_trans_few_e1,
            "saved_paired_zero_e1": {
                "delta_macro_f1_pp": paired_val_saved["comp_zero"]["delta_macro_f1_pp"],
                "bootstrap_ci_95_pp": paired_val_saved["comp_zero"]["bootstrap_ci_95_pp"],
                "mcnemar_exact_two_sided_p": paired_val_saved["comp_zero"]["mcnemar_exact_two_sided_p"],
            },
            "error_pairs_e1": val_pairs_e1,
            "error_pairs_zero_shot": val_pairs_zero,
            "error_pairs_few_shot": val_pairs_few,
            "by_topic_zero_shot": val_topic_zero,
            "by_topic_e1": val_topic_e1,
            "by_token_length_zero_shot": val_tok_zero,
            "by_token_length_e1": val_tok_e1,
            "by_whitespace_length_e1": val_ws_e1,
            "neutral_qualitative_summary": qual_summary,
            "neutral_qualitative_count": len(qual_rows),
            "showcase_improved_indices": [r["original_index"] for r in showcase_improved],
            "showcase_degraded_indices": [r["original_index"] for r in showcase_degraded],
        },
        "test_descriptive": {
            "note": "Phân tích mô tả trên tập Test sau khi khóa mô hình; KHÔNG dùng để điều chỉnh mô hình, siêu tham số, prompt hay ngưỡng.",
            "transition_zero_to_e1": test_trans_zero_e1,
            "saved_paired_zero_e1": {
                "delta_macro_f1_pp": test_summary_saved["paired_comparison"]["delta_macro_f1_pp"],
                "bootstrap_ci_95_pp": test_summary_saved["paired_comparison"]["bootstrap_ci_95_pp"],
                "mcnemar_exact_two_sided_p": test_summary_saved["paired_comparison"]["mcnemar_exact_two_sided_p"],
            },
            "error_pairs_e1": test_pairs_e1,
            "error_pairs_zero_shot": test_pairs_zero,
            "by_topic_zero_shot": test_topic_zero,
            "by_topic_e1": test_topic_e1,
            "by_token_length_zero_shot": test_tok_zero,
            "by_token_length_e1": test_tok_e1,
            "by_whitespace_length_e1": test_ws_e1,
        },
        "figures": created_figures,
    }
    (out_dir / "error_analysis_summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary_payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/error_analysis")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "figures")
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args(argv)

    summary = run_analysis(
        root=ROOT,
        out_dir=args.out_dir,
        figures_dir=args.figures_dir,
        skip_plots=args.skip_plots,
    )
    print(
        json.dumps(
            {
                "event": "error_analysis_completed",
                "val_e1_errors": summary["validation"]["error_pairs_e1"]["total_errors"],
                "val_neutral_qualitative_rows": summary["validation"]["neutral_qualitative_count"],
                "test_e1_errors": summary["test_descriptive"]["error_pairs_e1"]["total_errors"],
                "figures": summary["figures"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
