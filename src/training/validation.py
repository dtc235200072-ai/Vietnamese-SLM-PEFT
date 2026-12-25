"""Hai luồng Validation của E1 (loss cuối epoch và sinh nhãn ứng viên) cùng chọn best adapter."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
import math
import random
from time import perf_counter
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ..data.collators import GenerationCollator, TrainingCollator
from ..data.processed import LABEL_IDS, NEWLINE
from ..ablation_config import AblationConfig
from ..e1_config import E1Config, SELECTION
from ..scale_config import ScaleConfig
from ..evaluation.generation import decode_batch, generation_options, join_predictions
from ..utils.reproducibility import make_generator
from ..utils.resources import measure_phase, throughput
from .loop import supervised_tokens

FORBIDDEN_INFERENCE_KEYS = frozenset({"labels", "sentiment", "completion_length", "supervised_token_count"})

# Chỉ các hợp đồng cấu hình đã khóa mới được kiểm định lại ở chế độ strict_v1.
STRICT_CONFIG_TYPES: tuple[type, ...] = (E1Config, AblationConfig, ScaleConfig)


def revalidate_strict_config(config: Any) -> Any:
    """Kiểm định lại cấu hình theo đúng lớp gốc, từ chối mọi kiểu ngoài danh sách đã khóa."""
    if not isinstance(config, STRICT_CONFIG_TYPES):
        allowed = ", ".join(t.__name__ for t in STRICT_CONFIG_TYPES)
        raise TypeError(f"strict_v1 chỉ chấp nhận {allowed}; nhận {type(config).__name__}.")
    return type(config).model_validate(config.to_dict())


class _MemoryDataset(Dataset):
    """Chỉ tồn tại trong bộ nhớ, trả bản sao độc lập cho mỗi mẫu."""

    def __init__(self, rows: Sequence[dict[str, Any]]) -> None:
        self._rows = list(rows)

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self._rows[index]
        return {k: list(v) if isinstance(v, list) else v for k, v in row.items()}


@dataclass(frozen=True)
class ValidationLossResult:
    """Kết quả đo Validation loss theo token giám sát trên toàn tập."""

    loss: float
    samples: int
    batches: int
    last_batch_size: int
    prompt_tokens: int
    suffix_tokens: int
    real_tokens: int
    padded_tokens: int
    padding_tokens: int
    supervised_tokens: int
    max_length: int
    setup_seconds: float
    elapsed_seconds: float
    resources: dict[str, Any]
    rates: dict[str, float | None]


@dataclass(frozen=True)
class GenerationEvalResult:
    """Kết quả sinh nhãn và chấm điểm cho một adapter ứng viên trên Validation."""

    predictions: list[dict[str, Any]]
    metrics: dict[str, Any]
    audit: dict[str, Any]
    setup_seconds: float
    generate_seconds: float
    loop_seconds: float
    resources: dict[str, Any]
    generate_rates: dict[str, float | None]
    loop_rates: dict[str, float | None]


@dataclass(frozen=True)
class CandidateRecord:
    """Bản ghi đầy đủ của một adapter cuối epoch dùng để xếp hạng."""

    epoch: int
    global_step: int
    adapter_dir: str
    validation_loss: float
    metrics: dict[str, Any]


@dataclass(frozen=True)
class SelectionSummary:
    """Kết quả chọn ứng viên theo năm tiêu chí chưa làm tròn của giao thức E1."""

    best: CandidateRecord
    final: CandidateRecord
    ranking: tuple[CandidateRecord, ...]
    deciding_criterion: str


def _capture_rng() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": None,
    }
    if torch.cuda.is_initialized():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"] is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def _check_validation_prompt_row(row: Mapping[str, Any], max_input_length: int) -> int:
    forbidden = FORBIDDEN_INFERENCE_KEYS & set(row)
    if forbidden:
        raise ValueError(f"Đầu vào Validation chứa trường cấm rò rỉ nhãn: {sorted(forbidden)}.")
    index = row.get("original_index")
    ids = row.get("input_ids")
    mask = row.get("attention_mask")
    if type(index) is not int or index < 0:
        raise ValueError("Thiếu hoặc sai original_index của mẫu Validation.")
    if not isinstance(ids, list) or not ids or any(type(t) is not int or t < 0 for t in ids):
        raise ValueError("input_ids của mẫu Validation không hợp lệ.")
    if len(ids) > max_input_length:
        raise ValueError("Mẫu Validation vượt max_input_length.")
    if mask != [1] * len(ids):
        raise ValueError("attention_mask của mẫu Validation không hợp lệ.")
    if "prompt_length" in row and row["prompt_length"] != len(ids):
        raise ValueError("prompt_length không khớp input_ids.")
    if "sequence_length" in row and row["sequence_length"] != len(ids):
        raise ValueError("sequence_length không khớp input_ids.")
    return index


def build_validation_loss_records(
    dataset: Sequence[Mapping[str, Any]],
    references: Mapping[int, int],
    config: E1Config,
    *,
    strict_v1: bool = True,
) -> list[dict[str, Any]]:
    """Dựng bản sao trong bộ nhớ nối hậu tố tham chiếu để tính Validation loss.

    Không sửa đổi dataset nguồn, không ghi đĩa và không dùng cho generation.
    """
    exp, model = config.experiment, config.model
    if len(dataset) == 0:
        raise ValueError("Tập Validation rỗng.")
    if strict_v1 and len(dataset) != exp.expected_samples:
        raise ValueError(f"Validation cần đúng {exp.expected_samples} mẫu.")

    records: list[dict[str, Any]] = []
    seen: list[int] = []
    for pos in range(len(dataset)):
        row = dataset[pos]
        index = _check_validation_prompt_row(row, exp.max_input_length)
        if index not in references:
            raise ValueError(f"Thiếu nhãn tham chiếu cho original_index={index}.")
        sentiment = references[index]
        if type(sentiment) is not int or not 0 <= sentiment < len(LABEL_IDS):
            raise ValueError(f"Sai nhãn tham chiếu cho original_index={index}: {sentiment!r}.")
        prompt_ids = list(row["input_ids"])
        prompt_len = len(prompt_ids)
        targets = [*LABEL_IDS[sentiment], model.eos_token_id]
        suffix = [*targets, NEWLINE]
        full_ids = prompt_ids + suffix
        if len(full_ids) > exp.max_length:
            raise ValueError(f"Chuỗi Validation loss tại index={index} vượt max_length={exp.max_length}.")
        labels = [exp.ignore_index] * prompt_len + targets + [exp.ignore_index]
        records.append({
            "original_index": index,
            "input_ids": full_ids,
            "attention_mask": [1] * len(full_ids),
            "labels": labels,
            "prompt_length": prompt_len,
            "sequence_length": len(full_ids),
            "completion_length": len(suffix),
            "supervised_token_count": len(targets),
        })
        seen.append(index)

    if len(set(seen)) != len(seen):
        raise ValueError("Trùng original_index trong Validation.")
    if strict_v1 and seen != list(range(exp.expected_samples)):
        raise ValueError("Validation không theo thứ tự original_index tăng dần 0..N-1.")
    if set(seen) != set(references):
        raise ValueError("Tập nhãn tham chiếu không khớp tập Validation.")
    return records


def evaluate_validation_loss(
    model: nn.Module,
    dataset: Sequence[Mapping[str, Any]],
    references: Mapping[int, int],
    config: E1Config | AblationConfig | ScaleConfig,
    *,
    strict_v1: bool = True,
) -> ValidationLossResult:
    """Tính Validation loss cuối epoch theo lô 2, bảo toàn mode, cache và RNG."""
    if strict_v1:
        config = revalidate_strict_config(config)
    exp = config.experiment
    val_spec = exp.validation_loss
    records = build_validation_loss_records(dataset, references, config, strict_v1=strict_v1)

    setup_start = perf_counter()
    collate = TrainingCollator(config)
    loader = DataLoader(
        _MemoryDataset(records),
        batch_size=val_spec.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=exp.num_workers,
        pin_memory=exp.pin_memory,
        collate_fn=collate,
    )
    setup_seconds = perf_counter() - setup_start

    prompt_tokens = sum(r["prompt_length"] for r in records)
    suffix_tokens = sum(r["completion_length"] for r in records)

    rng_snapshot = _capture_rng()
    was_training = model.training
    old_cache = getattr(model.config, "use_cache", None)
    base_model = model.get_base_model() if hasattr(model, "get_base_model") else None
    old_base_cache = getattr(base_model.config, "use_cache", None) if base_model is not None else None
    was_checkpointing = bool(getattr(model, "is_activation_checkpointing", False))
    base_checkpointing = (
        bool(getattr(base_model, "is_activation_checkpointing", False)) if base_model is not None else None
    )

    device = next(model.parameters()).device
    loss_sum = 0.0
    total_supervised = 0
    real_tokens = 0
    padded_tokens = 0
    max_width = 0
    batches = 0
    last_batch = 0

    try:
        model.eval()
        if hasattr(model, "config"):
            model.config.use_cache = val_spec.use_cache
        if base_model is not None and hasattr(base_model, "config"):
            base_model.config.use_cache = val_spec.use_cache

        with measure_phase("evaluation", device=str(device)) as resources, torch.inference_mode():
            for batch in loader:
                count = supervised_tokens(batch, exp.ignore_index, v1=config if strict_v1 else None)
                inputs = {k: t.to(device) for k, t in batch.items()}
                ctx = (
                    torch.autocast("cuda", dtype=getattr(torch, exp.training.autocast_dtype))
                    if device.type == "cuda"
                    else nullcontext()
                )
                with ctx:
                    loss = model(**inputs).loss
                if loss.ndim != 0 or not torch.isfinite(loss):
                    raise ValueError("Validation loss phải là scalar hữu hạn.")
                loss_sum += loss.item() * count
                total_supervised += count
                real = int(batch["attention_mask"].sum())
                real_tokens += real
                padded_tokens += batch["labels"].numel()
                max_width = max(max_width, batch["input_ids"].size(1))
                batches += 1
                last_batch = batch["input_ids"].size(0)
                del loss, inputs
    finally:
        model.train(was_training)
        if hasattr(model, "config") and old_cache is not None:
            model.config.use_cache = old_cache
        if base_model is not None and hasattr(base_model, "config") and old_base_cache is not None:
            base_model.config.use_cache = old_base_cache
        _restore_rng(rng_snapshot)

    if bool(getattr(model, "is_activation_checkpointing", False)) != was_checkpointing:
        raise RuntimeError("Trạng thái gradient checkpointing thay đổi sau Validation loss.")
    if base_model is not None and bool(getattr(base_model, "is_activation_checkpointing", False)) != base_checkpointing:
        raise RuntimeError("Trạng thái gradient checkpointing của nền thay đổi sau Validation loss.")

    mean_loss = loss_sum / total_supervised
    elapsed = resources["elapsed_seconds"]
    rates = throughput(
        elapsed,
        samples=len(records),
        non_padding_tokens=real_tokens,
        supervised_tokens=total_supervised,
    )
    return ValidationLossResult(
        loss=mean_loss,
        samples=len(records),
        batches=batches,
        last_batch_size=last_batch,
        prompt_tokens=prompt_tokens,
        suffix_tokens=suffix_tokens,
        real_tokens=real_tokens,
        padded_tokens=padded_tokens,
        padding_tokens=padded_tokens - real_tokens,
        supervised_tokens=total_supervised,
        max_length=max_width,
        setup_seconds=setup_seconds,
        elapsed_seconds=elapsed,
        resources=resources,
        rates=rates,
    )


def make_generation_loader(
    dataset: Sequence[Mapping[str, Any]],
    config: E1Config,
    *,
    strict_v1: bool = True,
) -> DataLoader:
    """Tạo DataLoader suy luận đệm trái động, chặn mọi trường nhãn hoặc completion."""
    exp = config.experiment
    if len(dataset) == 0:
        raise ValueError("Tập Validation cho generation rỗng.")
    if strict_v1 and len(dataset) != exp.expected_samples:
        raise ValueError(f"Validation generation cần đúng {exp.expected_samples} mẫu.")

    seen = [_check_validation_prompt_row(dataset[i], exp.max_input_length) for i in range(len(dataset))]
    if len(set(seen)) != len(seen):
        raise ValueError("Trùng original_index trong tập generation.")
    if strict_v1 and seen != list(range(exp.expected_samples)):
        raise ValueError("Tập generation không theo thứ tự original_index tăng dần 0..N-1.")

    collate = GenerationCollator(config)

    def pack(rows: list[Mapping[str, Any]]) -> tuple[list[int], dict[str, torch.Tensor]]:
        for row in rows:
            _check_validation_prompt_row(row, exp.max_input_length)
        batch = collate(rows)
        if set(batch) != {"input_ids", "attention_mask"}:
            raise ValueError("Batch generation chỉ được chứa input_ids và attention_mask.")
        return [row["original_index"] for row in rows], batch

    return DataLoader(
        dataset,
        batch_size=exp.batch_size,
        shuffle=exp.shuffle,
        drop_last=exp.drop_last,
        num_workers=exp.num_workers,
        pin_memory=exp.pin_memory,
        generator=make_generator(exp.data_seed),
        collate_fn=pack,
    )


def evaluate_generation(
    model: nn.Module,
    tokenizer: Any,
    dataset: Sequence[Mapping[str, Any]],
    references: Mapping[int, int],
    config: E1Config | AblationConfig | ScaleConfig,
    *,
    official: bool = True,
    strict_v1: bool = True,
) -> GenerationEvalResult:
    """Sinh nhãn trên prompt Validation không kèm đáp án rồi ghép nhãn sau khi sinh."""
    if strict_v1:
        config = revalidate_strict_config(config)
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Mô hình generation phải ở chế độ eval() và đóng băng toàn bộ tham số.")

    options = generation_options(config, model)

    setup_start = perf_counter()
    loader = make_generation_loader(dataset, config, strict_v1=strict_v1)
    setup_seconds = perf_counter() - setup_start

    device = next(model.parameters()).device
    is_cuda = device.type == "cuda"
    rows: list[dict[str, Any]] = []
    durations: list[float] = []
    batches = 0
    last_batch = 0
    real_tokens = 0
    padded_tokens = 0
    longest = 0

    with measure_phase("inference", device=str(device)) as resources, torch.inference_mode():
        for batch_index, (indices, batch) in enumerate(loader):
            if set(batch) != {"input_ids", "attention_mask"}:
                raise ValueError("Batch generation chứa trường ngoài hợp đồng.")
            batches += 1
            last_batch = len(indices)
            width = batch["input_ids"].size(1)
            longest = max(longest, width)
            padded_tokens += width * last_batch
            real_tokens += int(batch["attention_mask"].sum())

            inputs = {k: v.to(device) for k, v in batch.items()}
            if is_cuda:
                torch.cuda.synchronize(device)
            start = perf_counter()
            outputs = model.generate(**inputs, **options)
            if is_cuda:
                torch.cuda.synchronize(device)
            batch_seconds = perf_counter() - start
            durations.append(batch_seconds)
            rows.extend(decode_batch(tokenizer, batch, outputs.cpu(), indices, config, batch_index, batch_seconds))
            del inputs, outputs

    predictions, metrics = join_predictions(rows, references, config, official=official)
    generated_tokens = sum(r["generated_tokens"] for r in predictions)
    generate_seconds = sum(durations)
    loop_seconds = resources["elapsed_seconds"]
    generate_rates = throughput(
        generate_seconds,
        samples=len(predictions),
        non_padding_tokens=real_tokens,
        generated_tokens=generated_tokens,
    )
    loop_rates = throughput(
        loop_seconds,
        samples=len(predictions),
        non_padding_tokens=real_tokens,
        generated_tokens=generated_tokens,
    )
    audit = {
        "samples": len(predictions),
        "batches": batches,
        "last_batch_size": last_batch,
        "real_input_tokens": real_tokens,
        "padded_input_tokens": padded_tokens,
        "padding_tokens": padded_tokens - real_tokens,
        "longest_input_tokens": longest,
        "generated_tokens": generated_tokens,
    }
    return GenerationEvalResult(
        predictions=predictions,
        metrics=metrics,
        audit=audit,
        setup_seconds=setup_seconds,
        generate_seconds=generate_seconds,
        loop_seconds=loop_seconds,
        resources=resources,
        generate_rates=generate_rates,
        loop_rates=loop_rates,
    )


def _neutral_f1(metrics: Mapping[str, Any]) -> float:
    for item in metrics.get("per_class", ()):
        if item.get("id") == 1:
            value = item.get("f1")
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("F1 lớp Trung tính không hợp lệ.")
            return float(value)
    raise ValueError("Thiếu chỉ số lớp Trung tính (id=1) trong metrics.")


def _ranking_key(candidate: CandidateRecord) -> tuple[float, float, float, float, int]:
    metrics = candidate.metrics
    macro_f1 = metrics.get("macro_f1")
    invalid_rate = metrics.get("invalid_rate")
    if (
        type(macro_f1) not in (int, float)
        or not math.isfinite(macro_f1)
        or type(invalid_rate) not in (int, float)
        or not math.isfinite(invalid_rate)
        or type(candidate.validation_loss) not in (int, float)
        or not math.isfinite(candidate.validation_loss)
        or type(candidate.global_step) is not int
        or candidate.global_step < 1
    ):
        raise ValueError(f"Chỉ số ứng viên không hợp lệ tại step={candidate.global_step}.")
    return (
        -float(macro_f1),
        -_neutral_f1(metrics),
        float(invalid_rate),
        float(candidate.validation_loss),
        candidate.global_step,
    )


def select_best_candidate(
    candidates: Sequence[CandidateRecord],
    config: E1Config,
    *,
    require_all: bool = True,
) -> SelectionSummary:
    """Chọn best adapter bằng số liệu chưa làm tròn theo đúng 5 tiêu chí đã khóa."""
    exp = config.experiment
    if exp.round_before_selection or tuple(exp.selection) != SELECTION:
        raise ValueError("Sai quy tắc lựa chọn ứng viên E1.")
    if not candidates:
        raise ValueError("Danh sách ứng viên trống.")

    steps = [c.global_step for c in candidates]
    if len(set(steps)) != len(steps):
        raise ValueError("Trùng global_step giữa các ứng viên.")
    if require_all:
        expected = exp.plan.candidate_steps
        if set(steps) != set(expected):
            raise ValueError(f"Cần đủ các ứng viên tại bước {expected}, nhận được {tuple(sorted(steps))}.")
        for c in candidates:
            if c.metrics.get("total") != exp.expected_samples:
                raise ValueError(f"Ứng viên step={c.global_step} không đủ {exp.expected_samples} mẫu.")

    ranked = tuple(sorted(candidates, key=_ranking_key))
    final = max(candidates, key=lambda c: c.global_step)
    if len(ranked) == 1:
        deciding = "single_candidate"
    else:
        first_key = _ranking_key(ranked[0])
        second_key = _ranking_key(ranked[1])
        deciding = next(
            (name for name, a, b in zip(SELECTION, first_key, second_key, strict=True) if a != b),
            "tied",
        )
    return SelectionSummary(best=ranked[0], final=final, ranking=ranked, deciding_criterion=deciding)
