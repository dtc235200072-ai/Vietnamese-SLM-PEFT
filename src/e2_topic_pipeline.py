"""Lõi dữ liệu, huấn luyện, đánh giá Validation và thống kê ghép cặp 4 lớp cho tác vụ E2 Chủ đề.

Tái sử dụng nguyên vẹn TrainingLoop, EpochSampler, checkpoint nguyên tử, collators và
hệ đo lường 4 lớp của dự án mà không sửa đổi hành vi của E0/E1/B1/Ablation/Scale.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import binomtest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .data.collators import GenerationCollator, TrainingCollator
from .data.processed import NEWLINE, _verify_files
from .e2_topic_config import (
    DATASET_FINGERPRINT,
    E2TopicConfig,
    ROOT,
    TOPIC_LABEL_IDS,
    TOPIC_LABELS,
    TOPIC_PROMPT_METADATA,
    TOPIC_PROMPT_SHA256,
    TOPIC_SELECTION,
    TOPIC_SYSTEM_PROMPT,
    TOPIC_USER_PROMPT,
)
from .evaluation.generation import decode_batch, generation_options, join_predictions
from .training.checkpoint import (
    CheckpointMetadata,
    find_latest_valid_checkpoint,
    load_checkpoint_into_loop,
    restore_rng_state,
    save_candidate_adapter,
    save_training_checkpoint,
)
from .training.loop import TrainingLoop, TrainingState, supervised_tokens
from .training.pipeline import TrainingSessionOutput, _query_gpu_telemetry
from .training.validation import (
    CandidateRecord,
    GenerationEvalResult,
    SelectionSummary,
    ValidationLossResult,
    _capture_rng,
    _restore_rng,
)
from .utils.experiment import start_run
from .utils.reproducibility import make_generator
from .utils.resources import measure_phase, throughput

FORBIDDEN_TOPIC_INFERENCE_KEYS = frozenset(
    {"labels", "sentiment", "topic", "completion_length", "supervised_token_count"}
)


class _TopicListDataset(Dataset):
    """Dataset nhẹ trong bộ nhớ, trả bản sao độc lập cho mỗi mẫu."""

    def __init__(self, rows: Sequence[dict[str, Any]]) -> None:
        self._rows = list(rows)

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self._rows[index]
        return {k: list(v) if isinstance(v, list) else v for k, v in row.items()}


@dataclass(frozen=True)
class TopicProcessedData:
    """Hai tập token hóa chủ đề và bảng tra nhãn chỉ thuộc Validation."""

    train: _TopicListDataset
    validation: _TopicListDataset
    validation_labels: dict[int, int]
    stats: dict[str, Any]


def verify_v1_integrity(root: Path = ROOT) -> str:
    """Xác minh 6/6 mã SHA-256 của UIT-VSFC v1 và đối chiếu dataset_fingerprint."""
    folder = root / "data/processed/uit_vsfc/v1"
    _verify_files(folder)
    with (folder / "checksums.sha256").open("rb") as stream:
        actual_fp = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual_fp != DATASET_FINGERPRINT:
        raise ValueError(f"dataset_fingerprint không khớp: {actual_fp}")
    return actual_fp


def build_topic_training_record(
    *,
    original_index: int,
    prompt_ids: list[int],
    topic_id: int,
    eos_token_id: int,
    ignore_index: int,
    max_length: int,
    label_id_sequences: Sequence[Sequence[int]] = TOPIC_LABEL_IDS,
) -> dict[str, Any]:
    """Tạo một bản ghi huấn luyện Completion-only Loss cho nhãn chủ đề độ dài biến thiên."""
    if type(topic_id) is not int or not 0 <= topic_id < len(label_id_sequences):
        raise ValueError(f"topic_id không hợp lệ tại index={original_index}: {topic_id!r}")
    targets = [*label_id_sequences[topic_id], eos_token_id]
    suffix = [*targets, NEWLINE]
    full_ids = list(prompt_ids) + suffix
    if len(full_ids) > max_length:
        raise ValueError(f"Chuỗi chủ đề tại index={original_index} dài {len(full_ids)} > max_length={max_length}.")
    prompt_len = len(prompt_ids)
    labels = [ignore_index] * prompt_len + targets + [ignore_index]
    return {
        "original_index": original_index,
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
        "prompt_length": prompt_len,
        "sequence_length": len(full_ids),
        "completion_length": len(suffix),
        "supervised_token_count": len(targets),
    }


def _render_topic_prompt_text(sentence_model: str) -> str:
    """Kết xuất khuôn hội thoại ChatML Qwen2.5 cho tác vụ chủ đề (tương đương 100% apply_chat_template)."""
    return (
        f"<|im_start|>system\n{TOPIC_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{TOPIC_USER_PROMPT.format(sentence=sentence_model)}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def build_topic_datasets(
    config: E2TopicConfig,
    tokenizer: Any,
    *,
    root: Path = ROOT,
) -> TopicProcessedData:
    """Đọc text/train.parquet & text/validation.parquet đã xác minh v1 và mã hóa theo lô cho E2 Chủ đề."""
    fp = verify_v1_integrity(root)

    # Xác minh chat_template và mã hóa từng tên nhãn khớp tuyệt đối với TOPIC_LABEL_IDS.
    chat_hash = hashlib.sha256(tokenizer.chat_template.encode("utf-8")).hexdigest()
    if chat_hash != config.model.chat_template_sha256:
        raise ValueError("Sai chat_template_sha256 của tokenizer.")
    for cid, name in TOPIC_LABELS.items():
        actual_ids = tuple(tokenizer.encode(name, add_special_tokens=False))
        if actual_ids != TOPIC_LABEL_IDS[cid]:
            raise ValueError(f"Token của nhãn chủ đề {cid} ({name}) sai: {actual_ids} != {TOPIC_LABEL_IDS[cid]}.")

    folder = root / config.dataset.processed_dir
    train_rows = pq.read_table(folder / "text/train.parquet").to_pylist()
    val_rows = pq.read_table(folder / "text/validation.parquet").to_pylist()

    if len(train_rows) != 11424 or len(val_rows) != 1583:
        raise ValueError(f"Sai số mẫu v1: train={len(train_rows)}, val={len(val_rows)}.")

    # Đối chiếu mẫu thực tế rằng _render_topic_prompt_text khớp từng ký tự với apply_chat_template.
    for sample_row in (train_rows[0], train_rows[-1], val_rows[0]):
        msgs = [
            {"role": "system", "content": TOPIC_SYSTEM_PROMPT},
            {"role": "user", "content": TOPIC_USER_PROMPT.format(sentence=sample_row["sentence_model"])},
        ]
        rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if rendered != _render_topic_prompt_text(sample_row["sentence_model"]):
            raise ValueError("Khuôn kết xuất nhanh không khớp apply_chat_template của Qwen2.5.")

    train_prompts = [_render_topic_prompt_text(r["sentence_model"]) for r in train_rows]
    val_prompts = [_render_topic_prompt_text(r["sentence_model"]) for r in val_rows]

    train_prompt_ids = tokenizer(train_prompts, add_special_tokens=False)["input_ids"]
    val_prompt_ids = tokenizer(val_prompts, add_special_tokens=False)["input_ids"]

    exp, model = config.experiment, config.model
    train_records: list[dict[str, Any]] = []
    train_topic_counts: Counter[int] = Counter()
    for row, p_ids in zip(train_rows, train_prompt_ids, strict=True):
        tid = int(row["topic"])
        train_topic_counts[tid] += 1
        rec = build_topic_training_record(
            original_index=int(row["original_index"]),
            prompt_ids=list(p_ids),
            topic_id=tid,
            eos_token_id=model.eos_token_id,
            ignore_index=exp.ignore_index,
            max_length=exp.max_length,
        )
        # Kiểm định mẫu đầu khớp hoàn toàn với apply_chat_template kèm assistant.
        if len(train_records) < 4:
            full_msgs = [
                {"role": "system", "content": TOPIC_SYSTEM_PROMPT},
                {"role": "user", "content": TOPIC_USER_PROMPT.format(sentence=row["sentence_model"])},
                {"role": "assistant", "content": TOPIC_LABELS[tid]},
            ]
            expected_ids = tokenizer.apply_chat_template(
                full_msgs, tokenize=True, add_generation_prompt=False, return_dict=False
            )
            if rec["input_ids"] != list(expected_ids):
                raise ValueError(f"Chuỗi huấn luyện chủ đề không khớp apply_chat_template tại idx={row['original_index']}.")
        train_records.append(rec)

    expected_counts = [train_topic_counts[c] for c in (0, 1, 2, 3)]
    if expected_counts != exp.train_class_counts:
        raise ValueError(f"Phân bố Train chủ đề {expected_counts} != cấu hình {exp.train_class_counts}.")

    val_records: list[dict[str, Any]] = []
    val_labels: dict[int, int] = {}
    val_topic_counts: Counter[int] = Counter()
    for row, p_ids in zip(val_rows, val_prompt_ids, strict=True):
        idx = int(row["original_index"])
        tid = int(row["topic"])
        if tid not in TOPIC_LABELS:
            raise ValueError(f"Nhãn chủ đề Validation không hợp lệ tại index={idx}: {tid}")
        if len(p_ids) > exp.max_input_length:
            raise ValueError(f"Prompt Validation chủ đề vượt max_input_length={exp.max_input_length} tại index={idx}.")
        val_topic_counts[tid] += 1
        val_labels[idx] = tid
        val_records.append(
            {
                "original_index": idx,
                "input_ids": list(p_ids),
                "attention_mask": [1] * len(p_ids),
                "prompt_length": len(p_ids),
                "sequence_length": len(p_ids),
            }
        )

    stats = {
        "dataset_fingerprint": fp,
        "prompt_sha256": TOPIC_PROMPT_SHA256,
        "train_samples": len(train_records),
        "train_class_counts": expected_counts,
        "train_max_length": max(r["sequence_length"] for r in train_records),
        "train_total_tokens": sum(r["sequence_length"] for r in train_records),
        "train_supervised_tokens": sum(r["supervised_token_count"] for r in train_records),
        "validation_samples": len(val_records),
        "validation_class_counts": [val_topic_counts[c] for c in (0, 1, 2, 3)],
        "validation_max_prompt_length": max(r["sequence_length"] for r in val_records),
        "validation_total_prompt_tokens": sum(r["sequence_length"] for r in val_records),
    }
    return TopicProcessedData(
        train=_TopicListDataset(train_records),
        validation=_TopicListDataset(val_records),
        validation_labels=val_labels,
        stats=stats,
    )


def _check_topic_prompt_row(row: Mapping[str, Any], max_input_length: int) -> int:
    forbidden = FORBIDDEN_TOPIC_INFERENCE_KEYS & set(row)
    if forbidden:
        raise ValueError(f"Đầu vào suy luận chứa trường cấm rò rỉ nhãn: {sorted(forbidden)}.")
    index = row.get("original_index")
    ids = row.get("input_ids")
    mask = row.get("attention_mask")
    if type(index) is not int or index < 0:
        raise ValueError("Thiếu hoặc sai original_index.")
    if not isinstance(ids, list) or not ids or any(type(t) is not int or t < 0 for t in ids):
        raise ValueError("input_ids không hợp lệ.")
    if len(ids) > max_input_length:
        raise ValueError("Mẫu vượt max_input_length.")
    if mask != [1] * len(ids):
        raise ValueError("attention_mask không hợp lệ.")
    return index


def build_topic_validation_loss_records(
    dataset: Sequence[Mapping[str, Any]],
    references: Mapping[int, int],
    config: E2TopicConfig,
    *,
    strict_count: bool = True,
    label_id_sequences: Sequence[Sequence[int]] = TOPIC_LABEL_IDS,
) -> list[dict[str, Any]]:
    """Dựng bản sao trong bộ nhớ nối hậu tố chủ đề tham chiếu để tính Validation loss cuối epoch."""
    exp, model = config.experiment, config.model
    if len(dataset) == 0:
        raise ValueError("Tập Validation rỗng.")
    if strict_count and len(dataset) != exp.expected_samples:
        raise ValueError(f"Validation cần đúng {exp.expected_samples} mẫu.")
    records: list[dict[str, Any]] = []
    seen: list[int] = []
    for pos in range(len(dataset)):
        row = dataset[pos]
        index = _check_topic_prompt_row(row, exp.max_input_length)
        if index not in references:
            raise ValueError(f"Thiếu nhãn chủ đề tham chiếu cho original_index={index}.")
        rec = build_topic_training_record(
            original_index=index,
            prompt_ids=list(row["input_ids"]),
            topic_id=references[index],
            eos_token_id=model.eos_token_id,
            ignore_index=exp.ignore_index,
            max_length=exp.max_length,
            label_id_sequences=label_id_sequences,
        )
        records.append(rec)
        seen.append(index)
    if len(set(seen)) != len(seen) or set(seen) != set(references):
        raise ValueError("Tập original_index Validation không khớp bảng nhãn tham chiếu.")
    return records


def evaluate_topic_validation_loss(
    model: nn.Module,
    dataset: Sequence[Mapping[str, Any]],
    references: Mapping[int, int],
    config: E2TopicConfig,
    *,
    strict_count: bool = True,
    label_id_sequences: Sequence[Sequence[int]] = TOPIC_LABEL_IDS,
) -> ValidationLossResult:
    """Tính Validation loss cuối epoch cho E2 Chủ đề, bảo toàn mode, cache và RNG."""
    exp = config.experiment
    val_spec = exp.validation_loss
    records = build_topic_validation_loss_records(
        dataset,
        references,
        config,
        strict_count=strict_count,
        label_id_sequences=label_id_sequences,
    )

    setup_start = perf_counter()
    collate = TrainingCollator(config)
    loader = DataLoader(
        _TopicListDataset(records),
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
                count = supervised_tokens(batch, exp.ignore_index, v1=None)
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


def evaluate_topic_generation(
    model: nn.Module,
    tokenizer: Any,
    dataset: Sequence[Mapping[str, Any]],
    references: Mapping[int, int],
    config: E2TopicConfig,
    *,
    official: bool = True,
    strict_count: bool = True,
) -> GenerationEvalResult:
    """Sinh nhãn chủ đề 4 lớp trên prompt không kèm đáp án rồi ghép nhãn tham chiếu sau khi sinh."""
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Mô hình suy luận phải ở chế độ eval() và đóng băng toàn bộ tham số.")

    exp = config.experiment
    if strict_count and len(dataset) != exp.expected_samples:
        raise ValueError(f"Validation generation cần đúng {exp.expected_samples} mẫu.")
    options = generation_options(config, model)
    collate = GenerationCollator(config)

    def pack(rows: list[Mapping[str, Any]]) -> tuple[list[int], dict[str, torch.Tensor]]:
        for row in rows:
            _check_topic_prompt_row(row, exp.max_input_length)
        batch = collate(rows)
        if set(batch) != {"input_ids", "attention_mask"}:
            raise ValueError("Batch generation chỉ được chứa input_ids và attention_mask.")
        return [row["original_index"] for row in rows], batch

    setup_start = perf_counter()
    loader = DataLoader(
        dataset,
        batch_size=exp.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=exp.num_workers,
        pin_memory=exp.pin_memory,
        generator=make_generator(exp.data_seed),
        collate_fn=pack,
    )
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
            batches += 1
            last_batch = len(indices)
            width = batch["input_ids"].size(1)
            longest = max(longest, width)
            padded_tokens += width * last_batch
            real_tokens += int(batch["attention_mask"].sum())

            inputs = {k: v.to(device) for k, v in batch.items()}
            if is_cuda:
                torch.cuda.synchronize(device)
            t0 = perf_counter()
            outputs = model.generate(**inputs, **options)
            if is_cuda:
                torch.cuda.synchronize(device)
            sec = perf_counter() - t0
            durations.append(sec)
            rows.extend(decode_batch(tokenizer, batch, outputs.cpu(), indices, config, batch_index, sec))
            del inputs, outputs

    predictions, metrics = join_predictions(rows, references, config, official=official)
    gen_tokens = sum(r["generated_tokens"] for r in predictions)
    gen_sec = sum(durations)
    loop_sec = resources["elapsed_seconds"]
    return GenerationEvalResult(
        predictions=predictions,
        metrics=metrics,
        audit={
            "samples": len(predictions),
            "batches": batches,
            "last_batch_size": last_batch,
            "real_input_tokens": real_tokens,
            "padded_input_tokens": padded_tokens,
            "padding_tokens": padded_tokens - real_tokens,
            "longest_input_tokens": longest,
            "generated_tokens": gen_tokens,
        },
        setup_seconds=setup_seconds,
        generate_seconds=gen_sec,
        loop_seconds=loop_sec,
        resources=resources,
        generate_rates=throughput(gen_sec, samples=len(predictions), non_padding_tokens=real_tokens, generated_tokens=gen_tokens),
        loop_rates=throughput(loop_sec, samples=len(predictions), non_padding_tokens=real_tokens, generated_tokens=gen_tokens),
    )


def _min_class_f1(metrics: Mapping[str, Any]) -> float:
    f1s = [float(item["f1"]) for item in metrics.get("per_class", ())]
    if len(f1s) != 4 or any(not math.isfinite(v) for v in f1s):
        raise ValueError("Thiếu hoặc sai F1 của 4 lớp chủ đề.")
    return min(f1s)


def _topic_ranking_key(candidate: CandidateRecord) -> tuple[float, float, float, float, int]:
    m = candidate.metrics
    return (
        -float(m["macro_f1"]),
        -_min_class_f1(m),
        float(m["invalid_rate"]),
        float(candidate.validation_loss),
        int(candidate.global_step),
    )


def select_best_topic_candidate(
    candidates: Sequence[CandidateRecord],
    config: E2TopicConfig,
    *,
    require_all: bool = True,
) -> SelectionSummary:
    """Chọn best adapter E2 Chủ đề theo đúng 5 tiêu chí chưa làm tròn đã khóa."""
    exp = config.experiment
    if exp.round_before_selection or tuple(exp.selection) != TOPIC_SELECTION:
        raise ValueError("Sai quy tắc lựa chọn ứng viên E2 Chủ đề.")
    if not candidates:
        raise ValueError("Danh sách ứng viên E2 trống.")
    steps = [c.global_step for c in candidates]
    if len(set(steps)) != len(steps):
        raise ValueError("Trùng global_step giữa các ứng viên.")
    if require_all:
        expected = exp.plan.candidate_steps
        if set(steps) != set(expected):
            raise ValueError(f"Cần đủ ứng viên tại {expected}, nhận {tuple(sorted(steps))}.")
        for c in candidates:
            if c.metrics.get("total") != exp.expected_samples:
                raise ValueError(f"Ứng viên step={c.global_step} không đủ {exp.expected_samples} mẫu.")

    ranked = tuple(sorted(candidates, key=_topic_ranking_key))
    final = max(candidates, key=lambda c: c.global_step)
    if len(ranked) == 1:
        deciding = "single_candidate"
    else:
        k1, k2 = _topic_ranking_key(ranked[0]), _topic_ranking_key(ranked[1])
        deciding = next((name for name, a, b in zip(TOPIC_SELECTION, k1, k2, strict=True) if a != b), "tied")
    return SelectionSummary(best=ranked[0], final=final, ranking=ranked, deciding_criterion=deciding)


def _macro_f1_nclass(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    f1s = []
    for cls in range(num_classes):
        tp = int(np.count_nonzero((y_true == cls) & (y_pred == cls)))
        fp = int(np.count_nonzero((y_true != cls) & (y_pred == cls)))
        fn = int(np.count_nonzero((y_true == cls) & (y_pred != cls)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(sum(f1s) / num_classes)


def paired_comparison_nclass(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    *,
    label_names: Sequence[str] = tuple(TOPIC_LABELS[i] for i in (0, 1, 2, 3)),
    repetitions: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """So sánh ghép cặp B trừ A cho bài toán phân loại N lớp (bootstrap 10.000 lần PCG64 + McNemar 2 phía)."""
    num_classes = len(label_names)
    by_a = {r["original_index"]: r for r in rows_a}
    by_b = {r["original_index"]: r for r in rows_b}
    if by_a.keys() != by_b.keys():
        raise ValueError("Hai tập dự đoán không khớp tập original_index.")

    indices = sorted(by_a)
    y_true = np.array([by_a[i]["true_id"] for i in indices], dtype=np.int64)
    y_true_b = np.array([by_b[i]["true_id"] for i in indices], dtype=np.int64)
    if not np.array_equal(y_true, y_true_b):
        raise ValueError("Nhãn thật giữa hai run không trùng khớp.")

    pred_a = np.array([by_a[i]["predicted_id"] for i in indices], dtype=np.int64)
    pred_b = np.array([by_b[i]["predicted_id"] for i in indices], dtype=np.int64)

    ok_a = pred_a == y_true
    ok_b = pred_b == y_true
    both_correct = int(np.count_nonzero(ok_a & ok_b))
    both_wrong = int(np.count_nonzero(~ok_a & ~ok_b))
    improved = int(np.count_nonzero(~ok_a & ok_b))
    degraded = int(np.count_nonzero(ok_a & ~ok_b))
    changed = int(np.count_nonzero(pred_a != pred_b))

    macro_a = _macro_f1_nclass(y_true, pred_a, num_classes)
    macro_b = _macro_f1_nclass(y_true, pred_b, num_classes)
    delta_macro = macro_b - macro_a
    acc_a = float(ok_a.mean())
    acc_b = float(ok_b.mean())

    rng = np.random.Generator(np.random.PCG64(seed))
    n = len(indices)
    deltas = np.empty(repetitions, dtype=np.float64)
    for rep in range(repetitions):
        sample = rng.integers(0, n, size=n)
        yt = y_true[sample]
        deltas[rep] = _macro_f1_nclass(yt, pred_b[sample], num_classes) - _macro_f1_nclass(yt, pred_a[sample], num_classes)
    ci_low, ci_high = np.percentile(deltas, [2.5, 97.5], method="linear").tolist()

    discordant = improved + degraded
    mcnemar_p = 1.0 if discordant == 0 else float(binomtest(min(improved, degraded), discordant, 0.5, alternative="two-sided").pvalue)

    per_class = []
    for cls, name in enumerate(label_names):
        def _cls_stats(pred: np.ndarray) -> dict[str, Any]:
            tp = int(np.count_nonzero((y_true == cls) & (pred == cls)))
            fp = int(np.count_nonzero((y_true != cls) & (pred == cls)))
            fn = int(np.count_nonzero((y_true == cls) & (pred != cls)))
            p = tp / (tp + fp) if (tp + fp) else 0.0
            r = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            return {"tp": tp, "fp": fp, "fn": fn, "predicted": tp + fp, "precision": p, "recall": r, "f1": f1}

        sa, sb = _cls_stats(pred_a), _cls_stats(pred_b)
        per_class.append(
            {
                "id": cls,
                "name": name,
                "support": int(np.count_nonzero(y_true == cls)),
                "a": sa,
                "b": sb,
                "delta_f1": sb["f1"] - sa["f1"],
                "delta_precision": sb["precision"] - sa["precision"],
                "delta_recall": sb["recall"] - sa["recall"],
            }
        )

    return {
        "n": n,
        "macro_f1_a": macro_a,
        "macro_f1_b": macro_b,
        "delta_macro_f1": delta_macro,
        "delta_macro_f1_pp": delta_macro * 100.0,
        "bootstrap_ci_95_pp": [ci_low * 100.0, ci_high * 100.0],
        "bootstrap_repetitions": repetitions,
        "bootstrap_seed": seed,
        "accuracy_a": acc_a,
        "accuracy_b": acc_b,
        "delta_accuracy_pp": (acc_b - acc_a) * 100.0,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "improved": improved,
        "degraded": degraded,
        "net_correct_gain": improved - degraded,
        "prediction_changed": changed,
        "mcnemar_exact_two_sided_p": mcnemar_p,
        "per_class": per_class,
    }


def run_topic_training_session(
    config: E2TopicConfig,
    train_dataset: Sequence[Mapping[str, Any]],
    validation_dataset: Sequence[Mapping[str, Any]],
    validation_labels: Mapping[int, int],
    *,
    model_factory: Callable[[Path | None], nn.Module],
    storage_root: Path,
    artifacts_dir: Path,
    group: str = "E2",
    run_id: str | None = None,
    resume_from: Path | None = None,
    stop_requested: Callable[[], bool] = lambda: False,
    strict_count: bool = True,
    load_adapter_for_non_peft: bool = False,
    label_id_sequences: Sequence[Sequence[int]] = TOPIC_LABEL_IDS,
) -> TrainingSessionOutput:
    """Chạy phiên huấn luyện QLoRA cho E2 Chủ đề có checkpoint nguyên tử và Validation loss 4 lớp."""
    checkpoints_dir = artifacts_dir / "checkpoints"
    candidates_dir = artifacts_dir / "candidates"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    candidates_dir.mkdir(parents=True, exist_ok=True)

    resume_meta: CheckpointMetadata | None = None
    adapter_dir: Path | None = None
    if resume_from is not None:
        if resume_from.is_dir() and (resume_from / "COMPLETE").is_file():
            from .training.checkpoint import _verify_saved_checkpoint_contents
            resume_meta = _verify_saved_checkpoint_contents(resume_from, config)
        else:
            resume_meta = find_latest_valid_checkpoint(resume_from, config)
        adapter_dir = resume_meta.directory / "adapter"

    exp = config.experiment
    training_params = {
        "protocol_version": exp.protocol_version,
        "task": exp.task,
        "max_epochs": exp.training.max_epochs,
        "micro_batch_size": exp.training.micro_batch_size,
        "gradient_accumulation_steps": exp.training.gradient_accumulation_steps,
        "learning_rate": exp.optimizer.learning_rate,
        "lora_r": exp.lora.r,
        "lora_alpha": exp.lora.lora_alpha,
        "resumed_from_step": None if resume_meta is None else resume_meta.global_step,
        "parent_run_id": None if resume_meta is None else resume_meta.run_id,
    }

    with start_run(
        config,
        root=storage_root,
        group=group,
        run_id=run_id,
        method=exp.method,
        training_parameters=training_params,
    ) as run:
        model = model_factory(adapter_dir)
        loop = TrainingLoop(
            config,
            model,
            run.run_id,
            strict_v1=False,
            requires_restore=resume_meta is not None,
        )

        validation_losses: dict[int, float] = {}
        candidate_dirs: dict[int, Path] = {}
        latest_ckpt: CheckpointMetadata | None = resume_meta
        step_history: list[dict[str, Any]] = []
        val_history: list[dict[str, Any]] = []
        checkpoint_count = 0

        if resume_meta is not None:
            loaded_meta, rng_state = load_checkpoint_into_loop(
                resume_meta.directory,
                loop,
                load_adapter_for_non_peft=load_adapter_for_non_peft,
            )
            validation_losses = {int(k): float(v) for k, v in loaded_meta.validation_losses.items()}
            candidate_dirs = {int(k): candidates_dir / v for k, v in loaded_meta.exported_candidates.items()}
            run.event(
                "resumed",
                parent_run_id=loaded_meta.run_id,
                global_step=loaded_meta.global_step,
                epoch=loaded_meta.epoch,
                checksums_sha256=loaded_meta.checksums_sha256,
            )
            restore_rng_state(rng_state)

        def on_event(name: str, state: TrainingState, fields: dict[str, Any]) -> None:
            nonlocal latest_ckpt, checkpoint_count
            if name == "optimizer_step":
                record = {
                    "epoch": state.sampler.epoch,
                    "global_step": state.global_step,
                    "loss": fields["loss"],
                    "grad_norm_before": fields["grad_norm_before"],
                    "grad_norm_after": fields["grad_norm_after"],
                    "learning_rate_used": fields["learning_rate_used"],
                    "learning_rate_next": fields["learning_rate_next"],
                    "samples": fields["samples"],
                    "supervised_tokens": fields["supervised_tokens"],
                    "non_padding_tokens": fields["non_padding_tokens"],
                    "padded_tokens": fields["padded_tokens"],
                    "training_seconds": fields["training_seconds"],
                    "samples_per_second": fields["samples_per_second"],
                }
                step_history.append(record)
                run.event("optimizer_step", **record)
            elif name == "summary":
                run.event(
                    "summary",
                    epoch=state.sampler.epoch,
                    global_step=state.global_step,
                    loss=fields["loss"],
                    supervised_tokens=fields["supervised_tokens"],
                )
                print(
                    f"[E2-Topic] step {state.global_step}/{exp.plan.total_optimizer_steps} "
                    f"(epoch {state.sampler.epoch + 1}/{exp.training.max_epochs}) "
                    f"loss_25={fields['loss']:.6f} lr={state.learning_rate_used:.2e}",
                    flush=True,
                )
            elif name == "loader_ready":
                run.event(
                    "loader_ready",
                    epoch=state.sampler.epoch,
                    global_step=state.global_step,
                    setup_seconds=fields["setup_seconds"],
                )
            elif name == "checkpoint":
                meta = save_training_checkpoint(
                    checkpoints_dir,
                    loop,
                    state,
                    validation_losses={str(k): v for k, v in validation_losses.items()},
                    exported_candidates={str(k): v.name for k, v in candidate_dirs.items()},
                    keep_latest=exp.checkpoint.keep_latest,
                )
                latest_ckpt = meta
                checkpoint_count += 1
                run.event(
                    "checkpoint",
                    epoch=state.sampler.epoch,
                    global_step=state.global_step,
                    checksums_sha256=meta.checksums_sha256,
                )
                print(
                    f"[E2-Topic] checkpoint saved step={state.global_step} sha256={meta.checksums_sha256[:12]}",
                    flush=True,
                )
            elif name == "epoch_end":
                run.event("epoch_end", epoch=state.sampler.epoch, global_step=state.global_step)
            elif name == "validation_loss":
                val_res = evaluate_topic_validation_loss(
                    loop.model,
                    validation_dataset,
                    validation_labels,
                    config,
                    strict_count=strict_count,
                    label_id_sequences=label_id_sequences,
                )
                validation_losses[state.global_step] = val_res.loss
                val_entry = {
                    "epoch": state.sampler.epoch + 1,
                    "global_step": state.global_step,
                    "loss": val_res.loss,
                    "samples": val_res.samples,
                    "batches": val_res.batches,
                    "supervised_tokens": val_res.supervised_tokens,
                    "real_tokens": val_res.real_tokens,
                    "max_length": val_res.max_length,
                    "setup_seconds": val_res.setup_seconds,
                    "elapsed_seconds": val_res.elapsed_seconds,
                }
                val_history.append(val_entry)
                run.event("validation_loss", **val_entry)
                print(
                    f"[E2-Topic] epoch {state.sampler.epoch + 1} validation_loss={val_res.loss:.6f} "
                    f"({val_res.elapsed_seconds:.1f}s)",
                    flush=True,
                )
            elif name == "candidate_adapter":
                if state.global_step not in validation_losses:
                    raise RuntimeError("Thiếu Validation loss trước khi xuất adapter ứng viên E2.")
                cand_path = save_candidate_adapter(
                    candidates_dir,
                    loop.model,
                    config,
                    epoch=state.sampler.epoch + 1,
                    global_step=state.global_step,
                    validation_loss=validation_losses[state.global_step],
                    run_id=state.run_id,
                    parent_run_id=state.parent_run_id,
                )
                candidate_dirs[state.global_step] = cand_path
                run.event(
                    "candidate_adapter",
                    epoch=state.sampler.epoch + 1,
                    global_step=state.global_step,
                    directory_name=cand_path.name,
                )
            elif name in ("training_end", "safe_stop"):
                run.event(name, epoch=state.sampler.epoch, global_step=state.global_step)
            elif name == "error":
                run.event(
                    "training_error",
                    epoch=state.sampler.epoch,
                    global_step=state.global_step,
                    error_type=fields.get("error_type"),
                    requires_restore=fields.get("requires_restore"),
                )

        final_state = loop.run(train_dataset, on_event, stop_requested=stop_requested)

        run.write_metrics(
            {
                "official": group == "E2",
                "finished": final_state.finished,
                "global_step": final_state.global_step,
                "samples_processed": final_state.samples,
                "supervised_tokens_processed": final_state.supervised_tokens,
                "mean_train_loss": (
                    final_state.loss_sum / final_state.supervised_tokens if final_state.supervised_tokens else None
                ),
                "validation_losses": {str(k): v for k, v in sorted(validation_losses.items())},
                "candidate_steps": sorted(candidate_dirs),
                "validation_history": val_history,
            }
        )
        run.write_resources(
            {
                "telemetry": _query_gpu_telemetry(),
                "steps_recorded": len(step_history),
                "checkpoints_saved_in_session": checkpoint_count,
                "total_training_seconds": sum(s["training_seconds"] for s in step_history),
                "total_validation_loss_seconds": sum(v["elapsed_seconds"] for v in val_history),
            }
        )
        return TrainingSessionOutput(
            run_id=run.run_id,
            parent_run_id=final_state.parent_run_id,
            final_state=final_state,
            validation_losses=validation_losses,
            candidate_dirs=candidate_dirs,
            latest_checkpoint=latest_ckpt,
        )
