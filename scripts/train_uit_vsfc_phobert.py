"""Bước 17: Fine-tune toàn phần PhoBERT-base (B1) trên UIT-VSFC (audit, smoke-test, 3-seed train, Test & báo cáo)."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gc
import hashlib
from importlib.metadata import PackageNotFoundError, version as pkg_version
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
from time import perf_counter
from typing import Any
import unicodedata
from uuid import uuid4

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.b1_config import B1Config, DATASET_FINGERPRINT, RAW_TEST_SHA256, load_b1
from src.evaluation.classification import evaluate_ids
from src.utils.experiment import _encode, start_run
from src.utils.reproducibility import make_generator, seed_everything
from src.utils.resources import count_parameters, measure_phase, size_bytes, throughput, to_mib

LABELS = ("Tiêu cực", "Trung tính", "Tích cực")
COLUMNS = (*LABELS, "Không hợp lệ")
CHECKSUMS_FILE = "checksums.sha256"
COMPLETE_MARKER = "COMPLETE"
E1_TEST_DIR = ROOT / "results/final_test_uit_vsfc/official_test"


def normalize_for_model(text: str) -> str:
    """Chuẩn hóa chính xác như Notebook 02 và E0/E1."""
    if not isinstance(text, str):
        raise TypeError("Phản hồi phải là chuỗi.")
    raw = unicodedata.normalize("NFC", text)
    return re.sub(r"[\t \u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]+", " ", raw.strip())


def build_segmenter(method: str) -> tuple[Callable[[str], str], str]:
    """Khởi tạo cùng một bộ tách từ cho Train, Validation và Test, trả về (hàm, phiên bản)."""
    if method == "none":
        return (lambda text: text), "none"
    if method == "underthesea":
        from underthesea import word_tokenize

        ver = pkg_version("underthesea")
        return (lambda text: word_tokenize(text, format="text")), ver
    if method == "pyvi":
        from pyvi import ViTokenizer

        ver = pkg_version("pyvi")
        return (lambda text: ViTokenizer.tokenize(text)), ver
    raise ValueError(f"Bộ tách từ không được hỗ trợ: {method!r}")


def _gpu_smi() -> dict[str, float] | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi", "-i", "0", "--format=csv,noheader,nounits",
                "--query-gpu=memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu",
            ],
            text=True,
            timeout=10,
        ).strip()
        total, used, free, util, temp = (float(x.strip()) for x in out.split(","))
        return {
            "nvml_total_mib": total,
            "nvml_used_mib": used,
            "nvml_free_mib": free,
            "gpu_util_percent": util,
            "gpu_temp_c": temp,
        }
    except Exception:
        return None


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _verify_v1_text_split(root: Path, split: str, expected_rows: int) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    v1_dir = root / "data/processed/uit_vsfc/v1"
    manifest = v1_dir / "checksums.sha256"
    with manifest.open("rb") as stream:
        fp = hashlib.file_digest(stream, "sha256").hexdigest()
    if fp != DATASET_FINGERPRINT:
        raise ValueError(f"Sai dataset_fingerprint của v1: {fp}")

    hashes = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, _, name = line.partition("  ")
        hashes[name] = digest

    rel = f"text/{split}.parquet"
    path = v1_dir / rel
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != hashes[rel]:
            raise ValueError(f"Sai SHA-256 của {rel}.")

    rows = pq.read_table(path).to_pylist()
    if len(rows) != expected_rows:
        raise ValueError(f"Tập {split} cần {expected_rows} mẫu, nhận được {len(rows)}.")
    return rows


def load_raw_test_rows(root: Path = ROOT) -> list[dict[str, Any]]:
    """Đọc chỉ-đọc tập Test gốc 3.166 mẫu sau khi xác minh SHA-256."""
    import pyarrow.parquet as pq

    path = root / "data/raw/uit_vsfc/default/test/0000.parquet"
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != RAW_TEST_SHA256:
        raise ValueError(f"Sai SHA-256 tập Test gốc: {digest}")

    raw_rows = pq.read_table(path).to_pylist()
    if len(raw_rows) != 3166:
        raise ValueError(f"Tập Test cần 3.166 mẫu, nhận được {len(raw_rows)}.")
    return [
        {
            "original_index": idx,
            "sentence": row["sentence"],
            "sentence_model": normalize_for_model(row["sentence"]),
            "sentiment": int(row["sentiment"]),
        }
        for idx, row in enumerate(raw_rows)
    ]


class EncodedTextDataset(Dataset):
    """Tập mẫu đã tách từ và mã hóa sẵn trong bộ nhớ, chưa đệm."""

    def __init__(self, items: Sequence[dict[str, Any]]) -> None:
        self._items = list(items)

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._items[index]


@dataclass(frozen=True)
class DynamicEncoderCollator:
    """Đệm động theo chiều rộng lớn nhất trong batch (≤ max_length)."""

    pad_token_id: int
    max_length: int = 256
    include_labels: bool = True

    def __call__(self, samples: Sequence[Mapping[str, Any]]) -> tuple[list[int], dict[str, torch.Tensor]]:
        if not samples:
            raise ValueError("Batch rỗng.")
        width = max(len(s["input_ids"]) for s in samples)
        if width > self.max_length:
            raise ValueError(f"Batch vượt max_length={self.max_length}: {width}")

        ids_rows = []
        mask_rows = []
        indices = []
        labels = []
        for s in samples:
            ids = list(s["input_ids"])
            pad = width - len(ids)
            ids_rows.append(ids + [self.pad_token_id] * pad)
            mask_rows.append([1] * len(ids) + [0] * pad)
            indices.append(int(s["original_index"]))
            if self.include_labels:
                labels.append(int(s["label"]))

        batch: dict[str, torch.Tensor] = {
            "input_ids": torch.tensor(ids_rows, dtype=torch.long),
            "attention_mask": torch.tensor(mask_rows, dtype=torch.long),
        }
        if self.include_labels:
            batch["labels"] = torch.tensor(labels, dtype=torch.long)
        return indices, batch


def encode_split(
    rows: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    segmenter: Callable[[str], str],
    max_length: int,
    *,
    include_labels: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Áp dụng tách từ + mã hóa, đồng thời đo độ dài thực (không cắt) và tỷ lệ <unk>."""
    unk_id = tokenizer.unk_token_id
    items: list[dict[str, Any]] = []
    full_lengths: list[int] = []
    truncated_count = 0
    total_tokens = 0
    unk_tokens = 0
    segmented_texts: list[str] = []

    for row in rows:
        text_norm = row["sentence_model"]
        seg = segmenter(text_norm)
        segmented_texts.append(seg)
        full_ids = tokenizer.encode(seg, add_special_tokens=True, truncation=False)
        full_lengths.append(len(full_ids))
        if len(full_ids) > max_length:
            truncated_count += 1
            ids = tokenizer.encode(seg, add_special_tokens=True, truncation=True, max_length=max_length)
        else:
            ids = full_ids
        total_tokens += len(full_ids)
        if unk_id is not None:
            unk_tokens += sum(1 for t in full_ids if t == unk_id)
        entry: dict[str, Any] = {
            "original_index": int(row["original_index"]),
            "input_ids": list(ids),
            "full_length": len(full_ids),
        }
        if include_labels:
            entry["label"] = int(row["sentiment"])
        items.append(entry)

    arr = np.array(full_lengths, dtype=np.int64)
    stats = {
        "samples": len(items),
        "min_tokens": int(arr.min()),
        "median_tokens": float(np.median(arr)),
        "mean_tokens": float(arr.mean()),
        "p95_tokens": float(np.percentile(arr, 95)),
        "p99_tokens": float(np.percentile(arr, 99)),
        "p99_5_tokens": float(np.percentile(arr, 99.5)),
        "max_tokens": int(arr.max()),
        "coverage_64": float((arr <= 64).mean()),
        "coverage_128": float((arr <= 128).mean()),
        "coverage_192": float((arr <= 192).mean()),
        "coverage_256": float((arr <= 256).mean()),
        "truncated_count": truncated_count,
        "truncated_rate": truncated_count / len(items),
        "total_tokens": total_tokens,
        "unk_tokens": unk_tokens,
        "unk_rate": unk_tokens / total_tokens if total_tokens else 0.0,
    }
    return items, {**stats, "segmented_preview": segmented_texts}


def linear_lr_factor(step: int, warmup_steps: int, total_steps: int) -> float:
    """Warmup tuyến tính 6%, sau đó linear decay về 0."""
    if not (0 < warmup_steps < total_steps and 0 <= step <= total_steps):
        raise ValueError(f"Bước ngoài lịch: step={step}, warmup={warmup_steps}, total={total_steps}")
    if step < warmup_steps:
        return step / warmup_steps
    return max(0.0, (total_steps - step) / (total_steps - warmup_steps))


def build_optimizer_and_scheduler(
    model: nn.Module, config: B1Config, total_steps: int
) -> tuple[AdamW, LambdaLR]:
    """AdamW loại bias và LayerNorm khỏi weight decay, kèm lịch warmup + linear decay."""
    opt_cfg = config.experiment.optimizer
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "layer_norm.weight", "layer_norm.bias")
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(nd in name for nd in no_decay):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    groups = [
        {"params": decay_params, "weight_decay": opt_cfg.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    optimizer = AdamW(
        groups,
        lr=opt_cfg.learning_rate,
        betas=(opt_cfg.beta1, opt_cfg.beta2),
        eps=opt_cfg.epsilon,
    )
    warmup = math.ceil(total_steps * config.experiment.scheduler.warmup_ratio)
    scheduler = LambdaLR(optimizer, lambda s: linear_lr_factor(s, warmup, total_steps))
    return optimizer, scheduler


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: AdamW,
    scheduler: LambdaLR,
    config: B1Config,
    *,
    device: torch.device,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Chạy 1 epoch huấn luyện (hoặc max_steps cho smoke-test), có kiểm tra NaN/Inf và clipping."""
    model.train()
    is_cuda = device.type == "cuda"
    amp_dtype = getattr(torch, config.experiment.autocast_dtype)
    max_norm = config.experiment.optimizer.max_grad_norm

    loss_sum = 0.0
    sample_count = 0
    token_count = 0
    steps = 0
    grad_norms: list[float] = []

    with measure_phase("training", device=str(device)) as res:
        for _, batch in loader:
            optimizer.zero_grad(set_to_none=True)
            bs = int(batch["labels"].size(0))
            real_tokens = int(batch["attention_mask"].sum())
            inputs = {k: v.to(device) for k, v in batch.items()}
            ctx = torch.autocast("cuda", dtype=amp_dtype) if is_cuda else nullcontext()
            with ctx:
                out = model(**inputs)
                loss = out.loss
            if loss.ndim != 0 or not torch.isfinite(loss):
                raise ValueError("Training loss không hữu hạn.")
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm, error_if_nonfinite=True)
            grad_norms.append(float(norm.item()))
            optimizer.step()
            scheduler.step()

            loss_sum += float(loss.item()) * bs
            sample_count += bs
            token_count += real_tokens
            steps += 1
            del inputs, out, loss
            if max_steps is not None and steps >= max_steps:
                break

    elapsed = res["elapsed_seconds"]
    return {
        "steps": steps,
        "samples": sample_count,
        "non_padding_tokens": token_count,
        "loss": loss_sum / sample_count if sample_count else 0.0,
        "mean_grad_norm_before": float(np.mean(grad_norms)) if grad_norms else 0.0,
        "max_grad_norm_before": float(np.max(grad_norms)) if grad_norms else 0.0,
        "lr_end": float(optimizer.param_groups[0]["lr"]),
        "elapsed_seconds": elapsed,
        "resources": res,
        "rates": throughput(elapsed, samples=sample_count, non_padding_tokens=token_count),
    }


def evaluate_encoder(
    model: nn.Module,
    loader: DataLoader,
    references: Mapping[int, int],
    config: B1Config,
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Đánh giá trên Validation hoặc Test, tách biệt nhãn tham chiếu theo original_index."""
    model.eval()
    is_cuda = device.type == "cuda"
    amp_dtype = getattr(torch, config.experiment.autocast_dtype)
    criterion = nn.CrossEntropyLoss(reduction="sum")

    loss_sum = 0.0
    total_samples = 0
    real_tokens = 0
    rows: list[dict[str, Any]] = []

    with measure_phase("evaluation", device=str(device)) as res, torch.inference_mode():
        for batch_index, (indices, batch) in enumerate(loader):
            if "labels" in batch:
                raise ValueError("Batch suy luận không được mang trường labels.")
            inputs = {k: v.to(device) for k, v in batch.items()}
            if is_cuda:
                torch.cuda.synchronize(device)
            t0 = perf_counter()
            ctx = torch.autocast("cuda", dtype=amp_dtype) if is_cuda else nullcontext()
            with ctx:
                logits = model(**inputs).logits
            if is_cuda:
                torch.cuda.synchronize(device)
            sec = perf_counter() - t0

            logits_fp32 = logits.float().cpu()
            preds = logits_fp32.argmax(dim=-1).tolist()
            true_ids = [int(references[i]) for i in indices]
            batch_loss = float(criterion(logits_fp32, torch.tensor(true_ids, dtype=torch.long)).item())
            if not math.isfinite(batch_loss):
                raise ValueError("Evaluation loss không hữu hạn.")
            loss_sum += batch_loss
            total_samples += len(indices)

            lengths = batch["attention_mask"].sum(dim=1).tolist()
            real_tokens += sum(lengths)
            for idx, true_id, pred_id, tok_len in zip(indices, true_ids, preds, lengths, strict=True):
                rows.append({
                    "original_index": idx,
                    "true_id": true_id,
                    "true_name": LABELS[true_id],
                    "predicted_id": int(pred_id),
                    "predicted_name": LABELS[int(pred_id)],
                    "input_tokens": int(tok_len),
                    "valid": True,
                    "batch_index": batch_index,
                    "batch_seconds": sec,
                })
            del inputs, logits

    if {r["original_index"] for r in rows} != set(references):
        raise ValueError("Thiếu hoặc thừa original_index khi đánh giá.")
    ordered = sorted(rows, key=lambda r: r["original_index"])
    metrics = evaluate_ids(
        [r["true_id"] for r in ordered],
        [r["predicted_id"] for r in ordered],
        config.dataset,
    )
    elapsed = res["elapsed_seconds"]
    return {
        "loss": loss_sum / total_samples,
        "metrics": metrics,
        "predictions": ordered,
        "samples": total_samples,
        "non_padding_tokens": real_tokens,
        "elapsed_seconds": elapsed,
        "resources": res,
        "rates": throughput(elapsed, samples=total_samples, non_padding_tokens=real_tokens),
    }


def select_best_epoch(epoch_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Chọn epoch tốt nhất chưa làm tròn: Macro-F1 ↓ -> Neutral F1 ↓ -> Val loss ↑ -> Epoch ↑."""
    if not epoch_records:
        raise ValueError("Danh sách epoch rỗng.")

    def _key(rec: Mapping[str, Any]) -> tuple[float, float, float, int]:
        m = rec["metrics"]
        nf1 = next(x["f1"] for x in m["per_class"] if x["id"] == 1)
        return (-float(m["macro_f1"]), -float(nf1), float(rec["validation_loss"]), int(rec["epoch"]))

    return dict(min(epoch_records, key=_key))


def _write_checksums(folder: Path) -> str:
    entries = []
    files = sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.relative_to(folder).as_posix() not in (CHECKSUMS_FILE, COMPLETE_MARKER)
    )
    for path in files:
        rel = path.relative_to(folder).as_posix()
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        entries.append(f"{digest}  {rel}")
    manifest = folder / CHECKSUMS_FILE
    manifest.write_text("\n".join(entries) + "\n", encoding="utf-8")
    (folder / COMPLETE_MARKER).write_text("ok\n", encoding="utf-8")
    with manifest.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_checkpoint_checksums(folder: Path) -> str:
    manifest = folder / CHECKSUMS_FILE
    marker = folder / COMPLETE_MARKER
    if not manifest.is_file() or not marker.is_file():
        raise ValueError(f"Checkpoint chưa hoàn tất: {folder}")
    expected = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, _, rel = line.partition("  ")
        expected[rel] = digest
    actual_files = {
        p.relative_to(folder).as_posix()
        for p in folder.rglob("*")
        if p.is_file() and p.relative_to(folder).as_posix() not in (CHECKSUMS_FILE, COMPLETE_MARKER)
    }
    if actual_files != set(expected):
        raise ValueError(f"Danh sách tệp checkpoint không khớp: {actual_files ^ set(expected)}")
    for rel, digest in sorted(expected.items()):
        with (folder / rel).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Sai SHA-256 tại {rel}.")
    with manifest.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_best_checkpoint(
    model: nn.Module,
    tokenizer: Any,
    target_dir: Path,
    metadata: Mapping[str, Any],
) -> tuple[str, int]:
    """Lưu nguyên tử duy nhất checkpoint tốt nhất (safetensors + SHA-256), xóa bản cũ trước đó."""
    from safetensors.torch import save_file

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = target_dir.parent / f".{target_dir.name}.tmp.{uuid4().hex}"
    staging.mkdir(parents=True, exist_ok=False)
    try:
        if hasattr(model, "save_pretrained"):
            model.save_pretrained(str(staging), safe_serialization=True)
        else:
            tensors = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
            save_file(tensors, str(staging / "model.safetensors"))
        if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(str(staging))
        (staging / "checkpoint_metadata.json").write_text(
            json.dumps(dict(metadata), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        checksum_sha = _write_checksums(staging)
        verify_checkpoint_checksums(staging)
        if target_dir.exists():
            shutil.rmtree(target_dir)
        os.replace(staging, target_dir)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise

    verify_checkpoint_checksums(target_dir)
    return checksum_sha, size_bytes(target_dir)


def _write_eval_csvs(folder: Path, predictions: list[dict[str, Any]], metrics: dict[str, Any]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "predictions.jsonl").open("w", encoding="utf-8", newline="\n") as s:
        for r in predictions:
            s.write(_encode(r))
    with (folder / "confusion_matrix.csv").open("w", encoding="utf-8", newline="\n") as s:
        w = csv.writer(s)
        w.writerow(["true/predicted", *metrics["column_labels"]])
        for name, row in zip(metrics["row_labels"], metrics["confusion_matrix"], strict=True):
            w.writerow([name, *row])
    with (folder / "class_metrics.csv").open("w", encoding="utf-8", newline="\n") as s:
        w = csv.DictWriter(s, fieldnames=["id", "name", "precision", "recall", "f1", "support"])
        w.writeheader()
        w.writerows(metrics["per_class"])


def _load_tokenizer(config: B1Config):
    from transformers import AutoTokenizer

    m = config.model
    return AutoTokenizer.from_pretrained(
        m.tokenizer_id,
        revision=m.tokenizer_revision,
        cache_dir=str(ROOT / m.cache_dir),
        local_files_only=m.local_files_only,
        trust_remote_code=m.trust_remote_code,
    )


def _load_classifier(config: B1Config, checkpoint_dir: Path | None = None):
    from transformers import AutoModelForSequenceClassification

    m = config.model
    if checkpoint_dir is not None:
        return AutoModelForSequenceClassification.from_pretrained(
            str(checkpoint_dir),
            local_files_only=True,
            trust_remote_code=False,
            use_kernels=False,
        )
    return AutoModelForSequenceClassification.from_pretrained(
        m.model_id,
        revision=m.model_revision,
        num_labels=m.num_labels,
        cache_dir=str(ROOT / m.cache_dir),
        local_files_only=m.local_files_only,
        trust_remote_code=m.trust_remote_code,
        use_kernels=False,
    )


def run_audit_tokens(config: B1Config) -> dict[str, Any]:
    """Cổng đo đầu Pha B: phân bố subword Train, tỷ lệ <unk>, 5 ví dụ tách từ và tỷ lệ cắt."""
    train_rows = _verify_v1_text_split(ROOT, "train", 11424)
    val_rows = _verify_v1_text_split(ROOT, "validation", 1583)
    segmenter, seg_ver = build_segmenter(config.experiment.word_segmenter)
    tokenizer = _load_tokenizer(config)

    _, train_stats = encode_split(train_rows, tokenizer, segmenter, config.experiment.max_length)
    _, val_stats = encode_split(val_rows, tokenizer, segmenter, config.experiment.max_length)

    seg_preview = train_stats.pop("segmented_preview")
    val_stats.pop("segmented_preview")

    rng = random.Random(42)
    sample_positions = rng.sample(range(len(train_rows)), 5)
    examples = [
        {
            "original_index": int(train_rows[p]["original_index"]),
            "sentiment": LABELS[int(train_rows[p]["sentiment"])],
            "before": train_rows[p]["sentence_model"],
            "after": seg_preview[p],
            "subword_tokens": len(tokenizer.encode(seg_preview[p], add_special_tokens=True, truncation=False)),
        }
        for p in sample_positions
    ]

    limit = config.experiment.max_allowed_truncation_rate
    passed = train_stats["truncated_rate"] <= limit and val_stats["truncated_rate"] <= limit
    out = {
        "model_id": config.model.model_id,
        "model_revision": config.model.model_revision,
        "word_segmenter": config.experiment.word_segmenter,
        "word_segmenter_version": seg_ver,
        "max_length": config.experiment.max_length,
        "vocab_size": len(tokenizer),
        "pad_token_id": tokenizer.pad_token_id,
        "unk_token_id": tokenizer.unk_token_id,
        "train": train_stats,
        "validation": val_stats,
        "examples_seed42": examples,
        "truncation_gate_passed": passed,
    }
    audit_path = ROOT / "results/b1_uit_vsfc_phobert_base/token_audit.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def run_smoke_test(config: B1Config, steps: int = 20) -> dict[str, Any]:
    """Chạy 20 bước huấn luyện trên GPU để đo VRAM đỉnh và ước tính thời gian."""
    train_rows = _verify_v1_text_split(ROOT, "train", 11424)
    segmenter, seg_ver = build_segmenter(config.experiment.word_segmenter)
    tokenizer = _load_tokenizer(config)
    train_items, _ = encode_split(train_rows, tokenizer, segmenter, config.experiment.max_length)

    seed_everything(42, deterministic=False)
    torch.cuda.manual_seed_all(42)
    device = torch.device("cuda:0")
    model = _load_classifier(config).to(device)
    pcounts = count_parameters(model)

    collate = DynamicEncoderCollator(tokenizer.pad_token_id, config.experiment.max_length, include_labels=True)
    loader = DataLoader(
        EncodedTextDataset(train_items),
        batch_size=config.experiment.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=0,
        generator=make_generator(42),
        collate_fn=collate,
    )
    opt, sched = build_optimizer_and_scheduler(model, config, config.experiment.plan.total_optimizer_steps)
    stats = train_one_epoch(model, loader, opt, sched, config, device=device, max_steps=steps)
    nvml = _gpu_smi()
    sec_per_step = stats["elapsed_seconds"] / steps
    est_1_epoch = sec_per_step * config.experiment.plan.steps_per_epoch
    est_5_epochs = est_1_epoch * config.experiment.max_epochs

    del model, opt, sched
    _cleanup_gpu()
    out = {
        "steps": steps,
        "gpu_name": torch.cuda.get_device_name(0),
        "word_segmenter": f"{config.experiment.word_segmenter}=={seg_ver}",
        "parameters": pcounts,
        "loss_20_steps": stats["loss"],
        "elapsed_seconds": round(stats["elapsed_seconds"], 4),
        "seconds_per_step": round(sec_per_step, 4),
        "estimated_1_epoch_seconds": round(est_1_epoch, 2),
        "estimated_5_epochs_seconds": round(est_5_epochs, 2),
        "estimated_3_seeds_minutes": round(est_5_epochs * 3 / 60.0, 2),
        "peak_allocated_mib": round(to_mib(stats["resources"]["torch_peak_allocated_bytes"]), 2),
        "peak_reserved_mib": round(to_mib(stats["resources"]["torch_peak_reserved_bytes"]), 2),
        "nvml": nvml,
    }
    smoke_path = ROOT / "results/b1_uit_vsfc_phobert_base/smoke_test_20steps.json"
    smoke_path.parent.mkdir(parents=True, exist_ok=True)
    smoke_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def run_train_seed(config: B1Config, seed: int) -> dict[str, Any]:
    """Huấn luyện đủ 5 epoch cho một seed, chọn epoch tốt nhất trên Validation và giữ duy nhất 1 checkpoint."""
    seed_cfg = config.model_copy(
        update={"experiment": config.experiment.model_copy(update={"seed": seed, "data_seed": seed})}
    )
    train_rows = _verify_v1_text_split(ROOT, "train", 11424)
    val_rows = _verify_v1_text_split(ROOT, "validation", 1583)
    val_refs = {int(r["original_index"]): int(r["sentiment"]) for r in val_rows}

    t_prep = perf_counter()
    segmenter, seg_ver = build_segmenter(seed_cfg.experiment.word_segmenter)
    tokenizer = _load_tokenizer(seed_cfg)
    train_items, _ = encode_split(train_rows, tokenizer, segmenter, seed_cfg.experiment.max_length, include_labels=True)
    val_items, _ = encode_split(val_rows, tokenizer, segmenter, seed_cfg.experiment.max_length, include_labels=False)
    prep_seconds = perf_counter() - t_prep

    device = torch.device("cuda:0")
    ckpt_root = ROOT / seed_cfg.experiment.checkpoint_dir / f"seed_{seed}"
    best_dir = ckpt_root / "best"

    with start_run(
        seed_cfg,
        root=ROOT,
        group="B1",
        method=seed_cfg.experiment.method,
        training_parameters={
            "seed": seed,
            "batch_size": seed_cfg.experiment.batch_size,
            "max_epochs": seed_cfg.experiment.max_epochs,
            "learning_rate": seed_cfg.experiment.optimizer.learning_rate,
            "weight_decay": seed_cfg.experiment.optimizer.weight_decay,
            "warmup_ratio": seed_cfg.experiment.scheduler.warmup_ratio,
            "word_segmenter": f"{seed_cfg.experiment.word_segmenter}=={seg_ver}",
        },
    ) as run:
        seed_everything(seed, deterministic=False)
        torch.cuda.manual_seed_all(seed)

        with measure_phase("model_loading", device=str(device)) as load_res:
            model = _load_classifier(seed_cfg).to(device)
        pcounts = count_parameters(model)

        train_collate = DynamicEncoderCollator(tokenizer.pad_token_id, seed_cfg.experiment.max_length, include_labels=True)
        eval_collate = DynamicEncoderCollator(tokenizer.pad_token_id, seed_cfg.experiment.max_length, include_labels=False)
        val_loader = DataLoader(
            EncodedTextDataset(val_items),
            batch_size=seed_cfg.experiment.eval_batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=0,
            collate_fn=eval_collate,
        )

        opt, sched = build_optimizer_and_scheduler(model, seed_cfg, seed_cfg.experiment.plan.total_optimizer_steps)
        epoch_records: list[dict[str, Any]] = []
        best_record: dict[str, Any] | None = None
        best_preds: list[dict[str, Any]] = []
        best_ckpt_sha = ""
        best_ckpt_bytes = 0
        peak_alloc_max = 0
        peak_res_max = 0
        max_temp = 0.0
        total_train_sec = 0.0
        total_val_sec = 0.0

        for epoch in range(1, seed_cfg.experiment.max_epochs + 1):
            train_loader = DataLoader(
                EncodedTextDataset(train_items),
                batch_size=seed_cfg.experiment.batch_size,
                shuffle=True,
                drop_last=False,
                num_workers=0,
                generator=make_generator(seed + epoch - 1),
                collate_fn=train_collate,
            )
            tr = train_one_epoch(model, train_loader, opt, sched, seed_cfg, device=device)
            ev = evaluate_encoder(model, val_loader, val_refs, seed_cfg, device=device)
            nvml = _gpu_smi()
            if nvml:
                max_temp = max(max_temp, nvml["gpu_temp_c"])

            peak_alloc_max = max(peak_alloc_max, tr["resources"]["torch_peak_allocated_bytes"] or 0)
            peak_res_max = max(peak_res_max, tr["resources"]["torch_peak_reserved_bytes"] or 0)
            total_train_sec += tr["elapsed_seconds"]
            total_val_sec += ev["elapsed_seconds"]

            nf1 = next(x["f1"] for x in ev["metrics"]["per_class"] if x["id"] == 1)
            rec = {
                "epoch": epoch,
                "train_loss": tr["loss"],
                "train_seconds": tr["elapsed_seconds"],
                "validation_loss": ev["loss"],
                "validation_seconds": ev["elapsed_seconds"],
                "macro_f1": ev["metrics"]["macro_f1"],
                "accuracy": ev["metrics"]["accuracy"],
                "weighted_f1": ev["metrics"]["weighted_f1"],
                "neutral_f1": nf1,
                "metrics": ev["metrics"],
                "val_rates": ev["rates"],
            }
            epoch_records.append(rec)
            run.event(
                "epoch_end",
                epoch=epoch,
                train_loss=tr["loss"],
                validation_loss=ev["loss"],
                macro_f1=ev["metrics"]["macro_f1"],
                accuracy=ev["metrics"]["accuracy"],
                neutral_f1=nf1,
                train_seconds=round(tr["elapsed_seconds"], 3),
                val_seconds=round(ev["elapsed_seconds"], 3),
            )
            print(
                f"[B1 seed={seed}] epoch {epoch}/{seed_cfg.experiment.max_epochs} "
                f"train_loss={tr['loss']:.5f} val_loss={ev['loss']:.5f} "
                f"val_macro_f1={ev['metrics']['macro_f1']*100:.2f}% "
                f"neutral_f1={nf1*100:.2f}% ({tr['elapsed_seconds']:.1f}s)",
                flush=True,
            )

            winner = select_best_epoch(epoch_records)
            if winner["epoch"] == epoch:
                best_record = rec
                best_preds = ev["predictions"]
                best_ckpt_sha, best_ckpt_bytes = save_best_checkpoint(
                    model,
                    tokenizer,
                    best_dir,
                    {
                        "experiment_id": seed_cfg.experiment.experiment_id,
                        "research_hash": seed_cfg.research_hash(),
                        "model_id": seed_cfg.model.model_id,
                        "model_revision": seed_cfg.model.model_revision,
                        "word_segmenter": seed_cfg.experiment.word_segmenter,
                        "word_segmenter_version": seg_ver,
                        "seed": seed,
                        "best_epoch": epoch,
                        "validation_macro_f1": ev["metrics"]["macro_f1"],
                        "validation_neutral_f1": nf1,
                        "validation_loss": ev["loss"],
                        "run_id": run.run_id,
                        "saved_at": datetime.now(timezone.utc).isoformat(),
                    },
                )

        assert best_record is not None
        _write_eval_csvs(run.results, best_preds, best_record["metrics"])
        run.write_metrics({
            **best_record["metrics"],
            "official": True,
            "seed": seed,
            "best_epoch": best_record["epoch"],
            "best_validation_loss": best_record["validation_loss"],
            "epochs": [
                {k: v for k, v in r.items() if k not in ("metrics", "val_rates")}
                for r in epoch_records
            ],
        })
        run.write_resources({
            "gpu": torch.cuda.get_device_name(0),
            "parameters": pcounts,
            "word_segmenter": f"{seed_cfg.experiment.word_segmenter}=={seg_ver}",
            "preprocessing_seconds": round(prep_seconds, 4),
            "loading": load_res,
            "total_training_seconds": round(total_train_sec, 4),
            "total_validation_seconds": round(total_val_sec, 4),
            "torch_peak_allocated_bytes": peak_alloc_max,
            "torch_peak_reserved_bytes": peak_res_max,
            "max_gpu_temp_c": max_temp,
            "validation_rates_best_epoch": best_record["val_rates"],
            "checkpoint_bytes": best_ckpt_bytes,
            "checkpoint_mib": round(to_mib(best_ckpt_bytes), 2),
            "checkpoint_checksums_sha256": best_ckpt_sha,
        })
        summary = {
            "seed": seed,
            "run_id": run.run_id,
            "best_epoch": best_record["epoch"],
            "validation_loss": best_record["validation_loss"],
            "macro_f1": best_record["metrics"]["macro_f1"],
            "accuracy": best_record["metrics"]["accuracy"],
            "weighted_f1": best_record["metrics"]["weighted_f1"],
            "neutral_f1": best_record["neutral_f1"],
            "total_training_seconds": round(total_train_sec, 4),
            "peak_allocated_mib": round(to_mib(peak_alloc_max), 2),
            "peak_reserved_mib": round(to_mib(peak_res_max), 2),
            "checkpoint_mib": round(to_mib(best_ckpt_bytes), 2),
            "checkpoint_dir": str(best_dir.relative_to(ROOT).as_posix()),
            "checkpoint_checksums_sha256": best_ckpt_sha,
            "epochs": [
                {k: v for k, v in r.items() if k not in ("metrics", "val_rates")}
                for r in epoch_records
            ],
        }

    del model, opt, sched
    _cleanup_gpu()
    return summary


def run_eval_test_all_seeds(config: B1Config) -> dict[str, Any]:
    """Đánh giá Test ĐÚNG MỘT LẦN cho mỗi checkpoint đã khóa (42, 43, 44); seed 42 là mốc chính."""
    from scripts.analyze_e1_results import _read_jsonl, paired_comparison

    test_rows = load_raw_test_rows(ROOT)
    test_refs = {int(r["original_index"]): int(r["sentiment"]) for r in test_rows}
    segmenter, seg_ver = build_segmenter(config.experiment.word_segmenter)
    device = torch.device("cuda:0")

    out_root = ROOT / "results/b1_uit_vsfc_phobert_base/official_test"
    out_root.mkdir(parents=True, exist_ok=True)
    per_seed: dict[str, Any] = {}
    test_token_stats: dict[str, Any] | None = None

    for seed in config.experiment.seeds:
        best_dir = ROOT / config.experiment.checkpoint_dir / f"seed_{seed}/best"
        verify_checkpoint_checksums(best_dir)
        tokenizer = _load_tokenizer(config)
        test_items, tstats = encode_split(
            test_rows, tokenizer, segmenter, config.experiment.max_length, include_labels=False
        )
        tstats.pop("segmented_preview")
        if test_token_stats is None:
            test_token_stats = tstats

        collate = DynamicEncoderCollator(tokenizer.pad_token_id, config.experiment.max_length, include_labels=False)
        loader = DataLoader(
            EncodedTextDataset(test_items),
            batch_size=config.experiment.eval_batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=0,
            collate_fn=collate,
        )

        seed_everything(seed, deterministic=False)
        torch.cuda.manual_seed_all(seed)
        model = _load_classifier(config, checkpoint_dir=best_dir).to(device)
        ev = evaluate_encoder(model, loader, test_refs, config, device=device)

        seed_out = out_root / f"seed_{seed}"
        _write_eval_csvs(seed_out, ev["predictions"], ev["metrics"])
        (seed_out / "metrics.json").write_text(_encode(ev["metrics"]), encoding="utf-8")
        (seed_out / "resources.json").write_text(
            _encode({
                "gpu": torch.cuda.get_device_name(0),
                "elapsed_seconds": ev["elapsed_seconds"],
                "rates": ev["rates"],
                "resources": ev["resources"],
                "word_segmenter": f"{config.experiment.word_segmenter}=={seg_ver}",
            }),
            encoding="utf-8",
        )
        nf1 = next(x["f1"] for x in ev["metrics"]["per_class"] if x["id"] == 1)
        per_seed[str(seed)] = {
            "seed": seed,
            "test_loss": ev["loss"],
            "metrics": ev["metrics"],
            "neutral_f1": nf1,
            "elapsed_seconds": ev["elapsed_seconds"],
            "rates": ev["rates"],
            "peak_allocated_mib": round(to_mib(ev["resources"]["torch_peak_allocated_bytes"]), 2),
            "peak_reserved_mib": round(to_mib(ev["resources"]["torch_peak_reserved_bytes"]), 2),
        }
        print(
            f"[B1 Test seed={seed}] macro_f1={ev['metrics']['macro_f1']*100:.4f}% "
            f"acc={ev['metrics']['accuracy']*100:.4f}% neutral_f1={nf1*100:.4f}% "
            f"({ev['elapsed_seconds']:.2f}s, {ev['rates']['samples_per_second']:.1f} mẫu/s)",
            flush=True,
        )
        del model
        _cleanup_gpu()

    # So sánh ghép cặp trên Test (N=3.166) neo tại seed 42.
    b1_seed42_preds = _read_jsonl(out_root / "seed_42/predictions.jsonl")
    e1_preds = _read_jsonl(E1_TEST_DIR / "e1_qlora_best/predictions.jsonl")
    base_preds = _read_jsonl(E1_TEST_DIR / "base_zero_shot/predictions.jsonl")

    comp_e1_vs_b1 = paired_comparison(
        b1_seed42_preds,
        e1_preds,
        repetitions=config.experiment.comparison_bootstrap_repetitions,
        seed=config.experiment.comparison_bootstrap_seed,
    )
    comp_b1_vs_base = paired_comparison(
        base_preds,
        b1_seed42_preds,
        repetitions=config.experiment.comparison_bootstrap_repetitions,
        seed=config.experiment.comparison_bootstrap_seed,
    )

    # Trung bình ± độ lệch chuẩn mẫu (ddof=1) 3 seed trên Test (chỉ là thông tin bổ sung).
    def _mean_std(vals: list[float]) -> dict[str, float]:
        arr = np.array(vals, dtype=np.float64)
        return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1))}

    summary = {
        "research_hash": config.research_hash(),
        "primary_test_seed": config.experiment.primary_test_seed,
        "test_token_stats": test_token_stats,
        "per_seed": per_seed,
        "three_seed_supplementary": {
            "macro_f1": _mean_std([per_seed[str(s)]["metrics"]["macro_f1"] for s in config.experiment.seeds]),
            "accuracy": _mean_std([per_seed[str(s)]["metrics"]["accuracy"] for s in config.experiment.seeds]),
            "weighted_f1": _mean_std([per_seed[str(s)]["metrics"]["weighted_f1"] for s in config.experiment.seeds]),
            "neutral_f1": _mean_std([per_seed[str(s)]["neutral_f1"] for s in config.experiment.seeds]),
        },
        "paired_e1_minus_b1_seed42": comp_e1_vs_b1,
        "paired_b1_seed42_minus_base": comp_b1_vs_base,
    }
    (out_root / "b1_test_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def generate_b1_report_and_figures(config: B1Config) -> dict[str, Any]:
    """Vẽ figures/32_* và figures/33_* (300 DPI) và xuất reports/17_b1_phobert_results.md."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})

    b1_dir = ROOT / "results/b1_uit_vsfc_phobert_base"
    audit = json.loads((b1_dir / "token_audit.json").read_text(encoding="utf-8"))
    smoke = json.loads((b1_dir / "smoke_test_20steps.json").read_text(encoding="utf-8"))
    val_summary = json.loads((b1_dir / "train_3seeds_summary.json").read_text(encoding="utf-8"))
    test_summary = json.loads((b1_dir / "official_test/b1_test_summary.json").read_text(encoding="utf-8"))
    e1_test = json.loads((E1_TEST_DIR / "test_summary.json").read_text(encoding="utf-8"))
    e1_test_res = json.loads((E1_TEST_DIR / "e1_qlora_best/resources.json").read_text(encoding="utf-8"))
    base_test_res = json.loads((E1_TEST_DIR / "base_zero_shot/resources.json").read_text(encoding="utf-8"))

    base_m = e1_test["base_zero_shot_metrics"]
    e1_m = e1_test["e1_qlora_best_metrics"]
    b1_s42 = test_summary["per_seed"]["42"]
    b1_m = b1_s42["metrics"]

    def _nf1(m):
        return next(x["f1"] for x in m["per_class"] if x["id"] == 1)

    # Hình 32: So sánh Test (Base Zero-shot vs B1 PhoBERT seed 42 vs E1 QLoRA)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    metrics_names = ["Macro-F1", "Accuracy", "Weighted-F1", "F1 Trung tính"]
    x = np.arange(len(metrics_names))
    w = 0.25
    b_vals = [base_m["macro_f1"] * 100, base_m["accuracy"] * 100, base_m["weighted_f1"] * 100, _nf1(base_m) * 100]
    p_vals = [b1_m["macro_f1"] * 100, b1_m["accuracy"] * 100, b1_m["weighted_f1"] * 100, _nf1(b1_m) * 100]
    e_vals = [e1_m["macro_f1"] * 100, e1_m["accuracy"] * 100, e1_m["weighted_f1"] * 100, _nf1(e1_m) * 100]

    for off, vals, lab, col in (
        (-w, b_vals, "Base Zero-shot (3B NF4)", "#6baed6"),
        (0.0, p_vals, "B1 PhoBERT-base (seed 42)", "#756bb1"),
        (w, e_vals, "E1 QLoRA (3B NF4)", "#238b45"),
    ):
        bars = ax1.bar(x + off, vals, w, label=lab, color=col)
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics_names)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Phần trăm (%)")
    ax1.set_title("So sánh tổng thể trên UIT-VSFC Test (N = 3.166)")
    ax1.legend(frameon=False, fontsize=8.5)
    ax1.grid(axis="y", alpha=0.25)

    cx = np.arange(3)
    bf = [row["f1"] * 100 for row in base_m["per_class"]]
    pf = [row["f1"] * 100 for row in b1_m["per_class"]]
    ef = [row["f1"] * 100 for row in e1_m["per_class"]]
    for off, vals, lab, col in (
        (-w, bf, "Base Zero-shot", "#6baed6"),
        (0.0, pf, "B1 PhoBERT (seed 42)", "#756bb1"),
        (w, ef, "E1 QLoRA", "#238b45"),
    ):
        bars = ax2.bar(cx + off, vals, w, label=lab, color=col)
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(cx)
    ax2.set_xticklabels(LABELS)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("F1 từng lớp (%)")
    ax2.set_title("F1 từng lớp cảm xúc trên Test (N = 3.166)")
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    f32 = ROOT / "figures/32_b1_phobert_vs_e1_test_comparison.png"
    fig.savefig(f32, dpi=300)
    plt.close(fig)

    # Hình 33: Ma trận nhầm lẫn B1 PhoBERT (seed 42) + So sánh chi phí & thông lượng
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))
    cm = np.array(b1_m["confusion_matrix"], dtype=np.float64)
    ax1.imshow(cm, cmap="Purples")
    ax1.set_xticks(range(len(COLUMNS)))
    ax1.set_xticklabels(COLUMNS, rotation=15, ha="right")
    ax1.set_yticks(range(len(LABELS)))
    ax1.set_yticklabels(LABELS)
    ax1.set_xlabel("Nhãn dự đoán")
    ax1.set_ylabel("Nhãn thật")
    ax1.set_title("Ma trận nhầm lẫn Test — B1 PhoBERT (seed 42)")
    thresh = cm.max() * 0.55
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax1.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black", fontsize=9.5)

    methods = ["Base Zero-shot\n(3B NF4)", "B1 PhoBERT\n(135M FT)", "E1 QLoRA\n(3B NF4)"]
    tputs = [
        float(base_test_res["generate_rates"]["samples_per_second"]),
        float(b1_s42["rates"]["samples_per_second"]),
        float(e1_test_res["generate_rates"]["samples_per_second"]),
    ]
    bars = ax2.bar(methods, tputs, color=["#6baed6", "#756bb1", "#238b45"], width=0.48)
    for bar in bars:
        h = bar.get_height()
        ax2.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)
    ax2.set_ylabel("Thông lượng suy luận Test (mẫu/giây)")
    ax2.set_title("Tốc độ suy luận trên RTX 4050 6 GiB (Test N = 3.166)")
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    f33 = ROOT / "figures/33_b1_phobert_confusion_and_efficiency.png"
    fig.savefig(f33, dpi=300)
    plt.close(fig)

    # Xuất báo cáo reports/17_b1_phobert_results.md
    def pct(v: float) -> str:
        return f"{v * 100:.4f}%"

    comp_e1 = test_summary["paired_e1_minus_b1_seed42"]
    comp_base = test_summary["paired_b1_seed42_minus_base"]
    val_ms = val_summary["three_seed_validation"]
    test_ms = test_summary["three_seed_supplementary"]
    s42_train = next(r for r in val_summary["seeds"] if r["seed"] == 42)
    e1_train_min = 165.28
    b1_train_min = s42_train["total_training_seconds"] / 60.0

    seed_val_rows = "\n".join(
        f"| Seed {r['seed']} | Epoch {r['best_epoch']} | {r['validation_loss']:.6f} | {pct(r['macro_f1'])} | "
        f"{pct(r['accuracy'])} | {pct(r['weighted_f1'])} | {pct(r['neutral_f1'])} | {r['total_training_seconds']/60:.2f} phút |"
        for r in val_summary["seeds"]
    )
    seed_test_rows = "\n".join(
        f"| Seed {s} {'**(chính)**' if s == 42 else '(bổ sung)'} | {pct(test_summary['per_seed'][str(s)]['metrics']['macro_f1'])} | "
        f"{pct(test_summary['per_seed'][str(s)]['metrics']['accuracy'])} | "
        f"{pct(test_summary['per_seed'][str(s)]['metrics']['weighted_f1'])} | "
        f"{pct(test_summary['per_seed'][str(s)]['neutral_f1'])} | "
        f"{test_summary['per_seed'][str(s)]['rates']['samples_per_second']:.2f} |"
        for s in config.experiment.seeds
    )
    example_rows = "\n".join(
        f"| {ex['original_index']} ({ex['sentiment']}) | {ex['before']} | `{ex['after']}` | {ex['subword_tokens']} |"
        for ex in audit["examples_seed42"]
    )

    delta_pp = comp_e1["delta_macro_f1_pp"]
    ci_lo, ci_hi = comp_e1["bootstrap_ci_95_pp"]
    if ci_lo > 0:
        verdict = (
            f"Trên tập Test (N = 3.166, neo tại seed 42), **E1 QLoRA vượt B1 PhoBERT-base {delta_pp:+.4f} điểm Macro-F1** "
            f"(CI 95% `[{ci_lo:+.4f}; {ci_hi:+.4f}]` hoàn toàn dương; McNemar `p = {comp_e1['mcnemar_exact_two_sided_p']:.6g}`)."
        )
    elif ci_hi < 0:
        verdict = (
            f"Trên tập Test (N = 3.166, neo tại seed 42), **B1 PhoBERT-base vượt E1 QLoRA {abs(delta_pp):.4f} điểm Macro-F1** "
            f"(hiệu E1 − B1 = `{delta_pp:+.4f}` điểm, CI 95% `[{ci_lo:+.4f}; {ci_hi:+.4f}]`; McNemar `p = {comp_e1['mcnemar_exact_two_sided_p']:.6g}`). "
            f"Kết quả trung thực này cho thấy trên tác vụ phân loại cảm xúc tiếng Việt có nhãn giám sát đầy đủ, một encoder chuyên biệt tiếng Việt nhỏ gọn vẫn có lợi thế rất mạnh về cả hiệu suất lẫn chi phí."
        )
    else:
        verdict = (
            f"Trên tập Test (N = 3.166, neo tại seed 42), hiệu Macro-F1 giữa E1 QLoRA và B1 PhoBERT-base là **`{delta_pp:+.4f}` điểm** "
            f"(CI 95% `[{ci_lo:+.4f}; {ci_hi:+.4f}]` chứa 0; McNemar `p = {comp_e1['mcnemar_exact_two_sided_p']:.6g}`), tức **chưa đủ bằng chứng thống kê khẳng định một bên vượt trội về Macro-F1**."
        )

    report_md = f"""# Kết quả thực nghiệm B1: Fine-tune toàn phần PhoBERT-base và đối chiếu với E1 QLoRA trên UIT-VSFC

**Bước 17 · Mô hình `{config.model.model_id}` (revision `{config.model.model_revision}`) · Tách từ `{audit['word_segmenter']}=={audit['word_segmenter_version']}` · Research Hash `{config.research_hash()}`**

{verdict}

## 1. Cổng đo độ dài subword, tỷ lệ `<unk>` và 5 ví dụ tách từ (Train `v1`)

| Tập | Số mẫu | Min | Trung vị | Trung bình | P95 | P99 | Max | Bị cắt (> 256) | Tỷ lệ `<unk>` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train `v1` | {audit['train']['samples']} | {audit['train']['min_tokens']} | {audit['train']['median_tokens']:.0f} | {audit['train']['mean_tokens']:.2f} | {audit['train']['p95_tokens']:.0f} | {audit['train']['p99_tokens']:.0f} | {audit['train']['max_tokens']} | {audit['train']['truncated_count']} ({audit['train']['truncated_rate']*100:.4f}%) | {audit['train']['unk_tokens']}/{audit['train']['total_tokens']} ({audit['train']['unk_rate']*100:.4f}%) |
| Validation `v1` | {audit['validation']['samples']} | {audit['validation']['min_tokens']} | {audit['validation']['median_tokens']:.0f} | {audit['validation']['mean_tokens']:.2f} | {audit['validation']['p95_tokens']:.0f} | {audit['validation']['p99_tokens']:.0f} | {audit['validation']['max_tokens']} | {audit['validation']['truncated_count']} ({audit['validation']['truncated_rate']*100:.4f}%) | {audit['validation']['unk_tokens']}/{audit['validation']['total_tokens']} ({audit['validation']['unk_rate']*100:.4f}%) |

- **5 ví dụ trước và sau tách từ trên Train (chọn cố định bằng seed 42):**

| Index (Nhãn) | Trước tách từ (`sentence_model`) | Sau tách từ (`{audit['word_segmenter']}`) | Subword |
| --- | --- | --- | ---: |
{example_rows}

## 2. Kết quả trên UIT-VSFC Validation (3 seed: 42, 43, 44)

| Cấu hình | Epoch chọn | Val Loss | Macro-F1 | Accuracy | Weighted-F1 | F1 Trung tính | Thời gian 5 epoch |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
{seed_val_rows}
| **Trung bình ± ĐLC (3 seed)** | — | — | **{pct(val_ms['macro_f1']['mean'])} ± {val_ms['macro_f1']['std']*100:.4f}%** | **{pct(val_ms['accuracy']['mean'])} ± {val_ms['accuracy']['std']*100:.4f}%** | **{pct(val_ms['weighted_f1']['mean'])} ± {val_ms['weighted_f1']['std']*100:.4f}%** | **{pct(val_ms['neutral_f1']['mean'])} ± {val_ms['neutral_f1']['std']*100:.4f}%** | — |

## 3. Đánh giá cuối cùng trên UIT-VSFC Test (N = 3.166)

Tập Test có độ dài subword PhoBERT từ `{test_summary['test_token_stats']['min_tokens']}` đến `{test_summary['test_token_stats']['max_tokens']}` token, bị cắt: `{test_summary['test_token_stats']['truncated_count']}` mẫu (`{test_summary['test_token_stats']['truncated_rate']*100:.4f}%`), tỷ lệ `<unk>`: `{test_summary['test_token_stats']['unk_rate']*100:.4f}%`.

### So sánh 3 phương pháp trên Test (neo tại Seed 42)

| Phương pháp | Macro-F1 | Accuracy | Weighted-F1 | F1 Tiêu cực | F1 Trung tính | F1 Tích cực | Không hợp lệ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Zero-shot (Qwen2.5-3B NF4) | {pct(base_m['macro_f1'])} | {pct(base_m['accuracy'])} | {pct(base_m['weighted_f1'])} | {pct(base_m['per_class'][0]['f1'])} | {pct(base_m['per_class'][1]['f1'])} | {pct(base_m['per_class'][2]['f1'])} | {base_m['invalid_count']} |
| **B1 PhoBERT-base (Seed 42 · chính)** | **{pct(b1_m['macro_f1'])}** | **{pct(b1_m['accuracy'])}** | **{pct(b1_m['weighted_f1'])}** | **{pct(b1_m['per_class'][0]['f1'])}** | **{pct(b1_m['per_class'][1]['f1'])}** | **{pct(b1_m['per_class'][2]['f1'])}** | **{b1_m['invalid_count']}** |
| **E1 QLoRA (Qwen2.5-3B NF4 · Seed 42)** | **{pct(e1_m['macro_f1'])}** | **{pct(e1_m['accuracy'])}** | **{pct(e1_m['weighted_f1'])}** | **{pct(e1_m['per_class'][0]['f1'])}** | **{pct(e1_m['per_class'][1]['f1'])}** | **{pct(e1_m['per_class'][2]['f1'])}** | **{e1_m['invalid_count']}** |

### Kiểm định ghép cặp trên Test (bootstrap 10.000 lần PCG64 seed 42 & McNemar 2 phía)

| Cặp so sánh (B − A) | Cùng đúng | Cùng sai | Cải thiện | Suy giảm | Tăng ròng | Δ Macro-F1 | CI 95% Bootstrap | McNemar p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| **E1 QLoRA − B1 PhoBERT (seed 42)** | {comp_e1['both_correct']} | {comp_e1['both_wrong']} | {comp_e1['improved']} | {comp_e1['degraded']} | {comp_e1['net_correct_gain']:+d} | {comp_e1['delta_macro_f1_pp']:+.4f} điểm | `[{comp_e1['bootstrap_ci_95_pp'][0]:+.4f}; {comp_e1['bootstrap_ci_95_pp'][1]:+.4f}]` | {comp_e1['mcnemar_exact_two_sided_p']:.6g} |
| B1 PhoBERT (seed 42) − Base Zero-shot | {comp_base['both_correct']} | {comp_base['both_wrong']} | {comp_base['improved']} | {comp_base['degraded']} | {comp_base['net_correct_gain']:+d} | {comp_base['delta_macro_f1_pp']:+.4f} điểm | `[{comp_base['bootstrap_ci_95_pp'][0]:+.4f}; {comp_base['bootstrap_ci_95_pp'][1]:+.4f}]` | {comp_base['mcnemar_exact_two_sided_p']:.6g} |

### Thông tin bổ sung: độ ổn định 3 seed của B1 trên Test (không dùng để lựa chọn)

| Seed | Macro-F1 Test | Accuracy Test | Weighted-F1 Test | F1 Trung tính Test | Tốc độ suy luận (mẫu/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
{seed_test_rows}
| **Trung bình ± ĐLC (3 seed)** | **{pct(test_ms['macro_f1']['mean'])} ± {test_ms['macro_f1']['std']*100:.4f}%** | **{pct(test_ms['accuracy']['mean'])} ± {test_ms['accuracy']['std']*100:.4f}%** | **{pct(test_ms['weighted_f1']['mean'])} ± {test_ms['weighted_f1']['std']*100:.4f}%** | **{pct(test_ms['neutral_f1']['mean'])} ± {test_ms['neutral_f1']['std']*100:.4f}%** | — |

![So sánh Test giữa Base Zero-shot, B1 PhoBERT và E1 QLoRA](../figures/32_b1_phobert_vs_e1_test_comparison.png)

## 4. So sánh chi phí tài nguyên, tốc độ và kích thước lưu trữ (RTX 4050 Laptop 6 GiB)

| Tiêu chí | Base Zero-shot (3B NF4) | B1 PhoBERT-base (Seed 42) | E1 QLoRA (3B NF4) |
| --- | ---: | ---: | ---: |
| Tổng tham số | 3.085.938.688 | {smoke['parameters']['total_parameters']:,} | 3.100.905.472 |
| Tham số huấn luyện | 0 (0%) | {smoke['parameters']['trainable_parameters']:,} (100%) | 14.966.784 (0,4827%) |
| Thời gian huấn luyện (1 seed) | 0 phút | **{b1_train_min:.2f} phút** (5 epoch) | 165,28 phút (3 epoch) |
| Đỉnh VRAM huấn luyện (reserved) | — | **{s42_train['peak_reserved_mib']:.2f} MiB** | ~5.176 MiB |
| Tốc độ suy luận Test (mẫu/giây) | {base_test_res['generate_rates']['samples_per_second']:.2f} | **{b1_s42['rates']['samples_per_second']:.2f}** | {e1_test_res['generate_rates']['samples_per_second']:.2f} |
| Dung lượng lưu trữ sản phẩm | 0 MiB | **{s42_train['checkpoint_mib']:.2f} MiB** (full checkpoint) | **~57,1 MiB** (chỉ adapter LoRA) |

![Ma trận nhầm lẫn B1 và tốc độ suy luận](../figures/33_b1_phobert_confusion_and_efficiency.png)

## 5. Thảo luận đánh đổi và giới hạn thực nghiệm

- **Đánh đổi chất lượng – chi phí – tính tổng quát:**
  - **B1 PhoBERT-base** vượt trội về tốc độ huấn luyện ({b1_train_min:.2f} phút vs 165,28 phút — nhanh hơn ~{e1_train_min/max(b1_train_min, 0.01):.0f} lần), tốc độ suy luận Test ({b1_s42['rates']['samples_per_second']:.1f} vs {e1_test_res['generate_rates']['samples_per_second']:.2f} mẫu/giây — nhanh hơn ~{b1_s42['rates']['samples_per_second']/e1_test_res['generate_rates']['samples_per_second']:.0f} lần) và mức tiêu thụ VRAM. Tuy nhiên mỗi tác vụ cần một bản trọng số đầy đủ (~{s42_train['checkpoint_mib']:.0f} MiB), phụ thuộc pipeline tách từ tiếng Việt và chỉ làm được phân loại đóng.
  - **E1 QLoRA trên Qwen2.5-3B-Instruct** nặng hơn đáng kể khi huấn luyện/suy luận, nhưng chỉ cần lưu **~57 MiB adapter** (`0,48%` tham số), không cần tách từ tiếng Việt, giữ nguyên năng lực đa tác vụ của SLM nền (dễ mở rộng sang suy luận NLI, tóm tắt, hỏi–đáp hay chuyển đổi nhiều adapter trên cùng một mô hình nền NF4 2 GiB như đã minh họa trong `demo/app.py`).
- **Giới hạn thiết kế:** B1 chạy 5 epoch và 3 seed theo cấu hình chuẩn của encoder, trong khi E1 chạy 3 epoch và 1 seed (`42`) theo cấu hình chuẩn và ngân sách GPU cho SLM 3B. Mỗi phương pháp giữ nguyên siêu tham số khóa trước, không dò tham số trên Validation.
"""
    report_path = ROOT / "reports/17_b1_phobert_results.md"
    report_path.write_text(report_md, encoding="utf-8")
    return {"report": str(report_path), "figures": [f32.name, f33.name]}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--audit-tokens", action="store_true", help="Cổng đo độ dài subword, <unk> và 5 ví dụ tách từ.")
    mode.add_argument("--smoke-test", action="store_true", help="Smoke-test 20 bước trên GPU.")
    mode.add_argument("--train", action="store_true", help="Huấn luyện đủ 3 seed (42, 43, 44) trên GPU.")
    mode.add_argument("--eval-test", action="store_true", help="Đánh giá Test một lần cho mỗi checkpoint đã khóa.")
    mode.add_argument("--report", action="store_true", help="Xuất hình 32–33 và reports/17_b1_phobert_results.md.")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args(argv)

    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_DEACTIVATE_ASYNC_LOAD="1",
        USE_HUB_KERNELS="0",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        HF_HUB_DISABLE_TELEMETRY="1",
    )
    config = load_b1(args.config) if args.config else load_b1()

    if args.audit_tokens:
        print(json.dumps(run_audit_tokens(config), ensure_ascii=False, indent=2), flush=True)
    elif args.smoke_test:
        print(json.dumps(run_smoke_test(config, steps=20), ensure_ascii=False, indent=2), flush=True)
    elif args.train:
        results = [run_train_seed(config, s) for s in config.experiment.seeds]

        def _ms(vals: list[float]) -> dict[str, float]:
            arr = np.array(vals, dtype=np.float64)
            return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1))}

        summary = {
            "research_hash": config.research_hash(),
            "seeds": results,
            "three_seed_validation": {
                "macro_f1": _ms([r["macro_f1"] for r in results]),
                "accuracy": _ms([r["accuracy"] for r in results]),
                "weighted_f1": _ms([r["weighted_f1"] for r in results]),
                "neutral_f1": _ms([r["neutral_f1"] for r in results]),
            },
        }
        out_path = ROOT / "results/b1_uit_vsfc_phobert_base/train_3seeds_summary.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"event": "b1_train_3seeds_completed", **summary}, ensure_ascii=False, indent=2), flush=True)
    elif args.eval_test:
        out = run_eval_test_all_seeds(config)
        print(json.dumps({"event": "b1_eval_test_completed", "seed42_macro_f1": out["per_seed"]["42"]["metrics"]["macro_f1"],
                          "delta_e1_minus_b1_pp": round(out["paired_e1_minus_b1_seed42"]["delta_macro_f1_pp"], 4)},
                         ensure_ascii=False, indent=2), flush=True)
    elif args.report:
        print(json.dumps(generate_b1_report_and_figures(config), ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
