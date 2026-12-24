"""Hợp đồng cấu hình riêng cho B1 (PhoBERT-base fine-tune toàn phần trên UIT-VSFC)."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Literal, Self

from pydantic import field_validator, model_validator

from .config import Digest, StrictConfig, _digest, find_project_root, read_json

ROOT = find_project_root(__file__)
ID = "b1_uit_vsfc_phobert_base"
DEFAULT = ROOT / "configs/experiments" / (ID + ".json")
SELECTION = ("macro_f1_desc", "neutral_f1_desc", "validation_loss_asc", "epoch_asc")
DATASET_FINGERPRINT = "dcb0ab218b0778dd2f5e6f80329ebd74f384da0c1711e42f799f861d3c34ac25"
RAW_TEST_SHA256 = "74a223204066690a2d6b6c3dac85178e8acc43b0a7f2b11e25e52d5837911e78"


class B1ModelConfig(StrictConfig):
    model_id: Literal["vinai/phobert-base", "xlm-roberta-base"]
    model_revision: str | None
    tokenizer_id: Literal["vinai/phobert-base", "xlm-roberta-base"]
    tokenizer_revision: str | None
    model_type: Literal["encoder_sequence_classification"]
    num_labels: Literal[3]
    local_files_only: bool
    trust_remote_code: Literal[False]
    cache_dir: Literal[".cache/huggingface/hub"]


class B1DatasetConfig(StrictConfig):
    dataset_id: Literal["UIT-VSFC"]
    dataset_revision: Literal["2d76906157232f87e9883fa37ebfc91ffdee1f83"]
    processed_version: Literal["v1"]
    schema_version: Literal[1]
    processed_dir: Literal["data/processed/uit_vsfc/v1"]
    raw_test_path: Literal["data/raw/uit_vsfc/default/test/0000.parquet"]
    raw_test_sha256: Literal["74a223204066690a2d6b6c3dac85178e8acc43b0a7f2b11e25e52d5837911e78"]
    dataset_fingerprint: Digest
    label_id_to_text: dict[int, str]
    num_classes: Literal[3]
    primary_metric: Literal["macro_f1"]
    text_field: Literal["sentence"]
    model_text_field: Literal["sentence_model"]
    label_field: Literal["sentiment"]

    @field_validator("label_id_to_text", mode="before")
    @classmethod
    def parse_label_keys(cls, value: object) -> object:
        if isinstance(value, dict):
            return {int(k) if isinstance(k, str) and k.isdigit() else k: v for k, v in value.items()}
        return value

    @model_validator(mode="after")
    def check_labels(self) -> Self:
        if self.dataset_fingerprint != DATASET_FINGERPRINT:
            raise ValueError("Sai dataset_fingerprint của UIT-VSFC v1.")
        if self.label_id_to_text != {0: "Tiêu cực", 1: "Trung tính", 2: "Tích cực"}:
            raise ValueError("Sai thứ tự nhãn UIT-VSFC.")
        return self


class B1OptimizerConfig(StrictConfig):
    name: Literal["AdamW"]
    learning_rate: Literal[2e-5]
    weight_decay: Literal[0.01]
    beta1: Literal[0.9]
    beta2: Literal[0.999]
    epsilon: Literal[1e-8]
    max_grad_norm: Literal[1.0]


class B1SchedulerConfig(StrictConfig):
    name: Literal["linear"]
    warmup_ratio: Literal[0.06]
    warmup_rounding: Literal["ceil"]
    min_lr: Literal[0.0]


@dataclass(frozen=True)
class B1Plan:
    train_samples: int
    steps_per_epoch: int
    total_optimizer_steps: int
    warmup_steps: int


class B1ExperimentConfig(StrictConfig):
    experiment_id: Literal["b1_uit_vsfc_phobert_base"]
    protocol_version: Literal["b1_v1"]
    method: Literal["full_finetune_encoder"]
    task: Literal["sentiment_classification"]
    word_segmenter: Literal["underthesea", "pyvi", "none"]
    word_segmenter_version: str | None
    seeds: list[int]
    primary_test_seed: Literal[42]
    seed: int = 42
    data_seed: int = 42
    deterministic: Literal[False] = False
    train_class_counts: list[int]
    expected_validation_samples: Literal[1583]
    expected_test_samples: Literal[3166]
    max_length: Literal[256]
    padding_strategy: Literal["dynamic"]
    truncation: Literal[True]
    batch_size: Literal[16]
    eval_batch_size: Literal[32]
    gradient_accumulation_steps: Literal[1]
    max_epochs: Literal[5]
    early_stopping: Literal[False]
    oversampling: Literal[False]
    undersampling: Literal[False]
    class_weight: None
    autocast_dtype: Literal["bfloat16"]
    num_workers: Literal[0]
    drop_last: Literal[False]
    pin_memory: Literal[False]
    optimizer: B1OptimizerConfig
    scheduler: B1SchedulerConfig
    selection: list[str]
    round_before_selection: Literal[False]
    max_allowed_truncation_rate: Literal[0.001]
    comparison_bootstrap_repetitions: Literal[10000]
    comparison_bootstrap_seed: Literal[42]
    checkpoint_dir: Literal["models/b1_uit_vsfc_phobert_base"]

    @property
    def plan(self) -> B1Plan:
        samples = sum(self.train_class_counts)
        steps_per_epoch = ceil(samples / (self.batch_size * self.gradient_accumulation_steps))
        total = steps_per_epoch * self.max_epochs
        warmup = ceil(total * self.scheduler.warmup_ratio)
        return B1Plan(samples, steps_per_epoch, total, warmup)

    @model_validator(mode="after")
    def check_design(self) -> Self:
        if self.train_class_counts != [5324, 458, 5642]:
            raise ValueError("Sai phân bố lớp Train v1.")
        if self.seeds != [42, 43, 44] or self.primary_test_seed not in self.seeds:
            raise ValueError("B1 khóa cố định 3 seed [42, 43, 44] với seed chính 42.")
        if tuple(self.selection) != SELECTION:
            raise ValueError("Sai thứ tự tiêu chí chọn epoch của B1.")
        return self


class B1Config(StrictConfig):
    """Cấu hình đã resolve của B1 tương thích trực tiếp với start_run."""

    experiment: B1ExperimentConfig
    dataset: B1DatasetConfig
    model: B1ModelConfig

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    def research_hash(self) -> str:
        data = self.to_dict()
        for key in ("processed_dir", "raw_test_path"):
            data["dataset"].pop(key, None)
        data["model"].pop("cache_dir", None)
        for key in ("experiment_id", "checkpoint_dir"):
            data["experiment"].pop(key, None)
        return _digest(data)


def load_b1(path: Path = DEFAULT) -> B1Config:
    return B1Config.model_validate(read_json(path))
