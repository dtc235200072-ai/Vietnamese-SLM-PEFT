"""Phân tích completion và đánh giá phân loại một nhãn theo cấu hình dữ liệu."""

import unicodedata
from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

from ..config import DatasetConfig

INVALID_LABEL_ID = -1
IdList = Sequence[int | np.integer] | np.ndarray


def _normalize(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError("Completion đã decode phải là chuỗi.")
    return unicodedata.normalize("NFC", text).strip().casefold()


def parse_completion(completion: str, dataset: DatasetConfig) -> int:
    """Chỉ nhận phần trả lời đã decode, khớp toàn chuỗi hoặc trả về -1."""
    normalized = _normalize(completion)
    for label_id, name in dataset.label_id_to_text.items():
        if normalized == _normalize(name):
            return label_id
    return INVALID_LABEL_ID


def _check_sequence(values: object, field: str) -> None:
    """Chặn chuỗi đơn, mảng nhiều chiều và đầu vào rỗng."""
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, (Sequence, np.ndarray)):
        raise TypeError(f"{field} phải là dãy một chiều.")
    if isinstance(values, np.ndarray) and values.ndim != 1:
        raise ValueError(f"{field} phải là mảng một chiều.")
    if len(values) == 0:
        raise ValueError(f"{field} không được rỗng.")


def _ids(values: IdList, field: str, allowed: set[int]) -> np.ndarray:
    """Kiểm tra từng phần tử trước khi chuyển kiểu để tránh ép Boolean hoặc số thực."""
    _check_sequence(values, field)
    result = []
    for i, value in enumerate(values):
        if type(value) is not int and not (
            isinstance(value, np.integer) and value.dtype.kind in "iu"
        ):
            raise TypeError(f"{field}[{i}] phải là ID nguyên.")
        label = int(value)
        if label not in allowed:
            raise ValueError(f"{field}[{i}] ngoài miền nhãn: {label}.")
        result.append(label)
    return np.asarray(result, dtype=np.int64)


def evaluate_ids(y_true: IdList, y_pred: IdList, dataset: DatasetConfig) -> dict[str, Any]:
    """Tính trên toàn bộ mẫu, chỉ lấy trung bình trên các lớp đã khai báo."""
    labels = sorted(dataset.label_id_to_text)
    actual = _ids(y_true, "y_true", set(labels))
    predicted = _ids(y_pred, "y_pred", set(labels) | {INVALID_LABEL_ID})
    if len(actual) != len(predicted):
        raise ValueError("y_true và y_pred phải có cùng độ dài.")

    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=labels, average=None, zero_division=0
    )
    # DatasetConfig bảo đảm ID liên tục từ 0. Cột cuối chỉ đếm dự đoán sai định dạng.
    n = len(labels)
    matrix = np.zeros((n, n + 1), dtype=np.int64)
    columns = np.where(predicted == INVALID_LABEL_ID, n, predicted)
    np.add.at(matrix, (actual, columns), 1)
    total = len(actual)
    correct = int(np.count_nonzero(actual == predicted))
    invalid = int(np.count_nonzero(predicted == INVALID_LABEL_ID))
    names = [dataset.label_id_to_text[i] for i in labels]
    return {
        "primary_metric": dataset.primary_metric,
        "total": total,
        "correct": correct,
        "invalid_count": invalid,
        "invalid_rate": invalid / total,
        "accuracy": correct / total,
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(np.average(f1, weights=support)),
        "per_class": [
            {
                "id": i, "name": names[i], "precision": float(precision[i]),
                "recall": float(recall[i]), "f1": float(f1[i]), "support": int(support[i]),
            }
            for i in labels
        ],
        "confusion_matrix": matrix.tolist(),
        "row_labels": names,
        "column_labels": names + ["Không hợp lệ"],
    }


def evaluate_texts(
    y_true: IdList, completions: Sequence[str] | np.ndarray, dataset: DatasetConfig
) -> dict[str, Any]:
    """Đánh giá các completion đã decode theo cùng thứ tự với nhãn thật."""
    _check_sequence(completions, "completions")
    return evaluate_ids(y_true, [parse_completion(text, dataset) for text in completions], dataset)
