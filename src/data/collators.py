"""Đệm động trên CPU, chỉ chuyển các trường mô hình cần dùng."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from ..config import ResolvedConfig

Samples = Sequence[Mapping[str, Any]]
Batch = dict[str, torch.Tensor]


def _pad(samples: Samples, config: ResolvedConfig, *, training: bool) -> Batch:
    """Kiểm tra cấu trúc và đệm bản sao, không dịch hay tạo lại labels."""
    if not isinstance(samples, (list, tuple)) or not samples:
        raise ValueError("Batch phải là danh sách hoặc tuple không rỗng.")
    exp = config.experiment
    side = exp.train_padding_side if training else exp.inference_padding_side
    fill = {"input_ids": config.model.pad_token_id, "attention_mask": 0}
    if training:
        fill["labels"] = exp.ignore_index
    width = 0
    for pos, sample in enumerate(samples):
        if not isinstance(sample, Mapping):
            raise TypeError(f"Mẫu {pos} phải là ánh xạ.")
        for key in fill:
            values = sample.get(key)
            if not isinstance(values, list) or not values or any(type(x) is not int for x in values):
                raise ValueError(f"Mẫu {pos} cần {key} là danh sách số nguyên không rỗng.")
        ids = sample["input_ids"]
        if len(ids) > exp.max_length or min(ids) < 0 or config.model.pad_token_id in ids:
            raise ValueError(f"Mẫu {pos} có input_ids không hợp lệ hoặc vượt max_length.")
        if sample["attention_mask"] != [1] * len(ids):
            raise ValueError(f"Mẫu {pos} sai attention_mask.")
        if training:
            labels = sample["labels"]
            if len(labels) != len(ids) or all(y == exp.ignore_index for y in labels) or any(
                y != exp.ignore_index and y != x for x, y in zip(ids, labels)
            ):
                raise ValueError(f"Mẫu {pos} sai labels.")
        width = max(width, len(ids))

    batch = {}
    for key, value in fill.items():
        rows = []
        for sample in samples:
            values = sample[key]
            padding = [value] * (width - len(values))
            rows.append(values + padding if side == "right" else padding + values)
        batch[key] = torch.tensor(rows, dtype=torch.long, device="cpu")
    return batch


@dataclass(frozen=True)
class TrainingCollator:
    """Đệm phải, giữ nguyên nhãn có sẵn và che vị trí đệm."""

    config: ResolvedConfig

    def __call__(self, samples: Samples) -> Batch:
        return _pad(samples, self.config, training=True)


@dataclass(frozen=True)
class GenerationCollator:
    """Đệm trái cho prompt, không chuyển nhãn hoặc metadata vào mô hình."""

    config: ResolvedConfig

    def __call__(self, samples: Samples) -> Batch:
        return _pad(samples, self.config, training=False)
