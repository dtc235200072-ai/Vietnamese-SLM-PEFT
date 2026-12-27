"""Hợp đồng cấu hình E2 Chủ đề (4 lớp trên UIT-VSFC v1, cùng nền Qwen2.5-3B NF4)."""

from __future__ import annotations

from math import ceil
from pathlib import Path
import re
from typing import Any, ClassVar, Literal, Self

from pydantic import ModelWrapValidatorHandler, field_validator, model_validator

from .config import (
    Digest,
    Identifier,
    ModelConfig,
    Positive,
    RelativePath,
    Revision,
    StrictConfig,
    _digest,
    find_project_root,
    read_json,
)
from .e0_config import Generation, Quantization
from .e1_config import (
    REVISION,
    Checkpoint,
    Fallback,
    GenerationEvaluation,
    LoRA,
    Optimizer,
    Scheduler,
    Training,
    TrainingPlan,
    ValidationLoss,
)

ROOT = find_project_root(__file__)
ID = "e2_uit_vsfc_topic_qwen3b_qlora_nf4"
DEFAULT = ROOT / "configs/experiments" / (ID + ".json")
DATASET_FINGERPRINT = "dcb0ab218b0778dd2f5e6f80329ebd74f384da0c1711e42f799f861d3c34ac25"
E1_EPOCH1_PERMUTATION_SHA256 = "e64265a365911bbede2cc87989a9cf1550de359137a1300e1c7957bd57b3c1f4"

TOPIC_LABELS: dict[int, str] = {
    0: "Giảng viên",
    1: "Chương trình đào tạo",
    2: "Cơ sở vật chất",
    3: "Khác",
}
TOPIC_LABEL_ORDER: tuple[int, ...] = (0, 1, 2, 3)

# Mã token đã xác minh trên tokenizer Qwen2.5-3B-Instruct (revision aa8e7253...).
TOPIC_LABEL_IDS: tuple[tuple[int, ...], ...] = (
    (46841, 124428, 97483),             # 0: Giảng viên
    (1143, 85375, 128361, 131912, 128425),  # 1: Chương trình đào tạo
    (34, 38715, 128760, 128853, 128380),    # 2: Cơ sở vật chất
    (46788, 29341),                     # 3: Khác
)

TOPIC_SYSTEM_PROMPT = "Bạn là hệ thống phân loại chủ đề tiếng Việt."
TOPIC_USER_PROMPT = (
    "Hãy phân loại chủ đề của phản hồi sau thành\n"
    "một trong bốn nhãn: Giảng viên, Chương trình đào tạo, Cơ sở vật chất, Khác.\n"
    "Chỉ trả về tên nhãn.\n\n"
    "Phản hồi: {sentence}"
)
TOPIC_PROMPT_METADATA: dict[str, Any] = {
    "system": TOPIC_SYSTEM_PROMPT,
    "user": TOPIC_USER_PROMPT,
    "label_id_to_text": {str(k): v for k, v in TOPIC_LABELS.items()},
    "inference": "system + user với sentence_model, add_generation_prompt=True",
    "train": "system + user với sentence_model + assistant chứa tên lớp, add_generation_prompt=False",
}
TOPIC_PROMPT_SHA256 = "1b2be57db29dd3ea8501b6267247bb73025a901faea8f690373b2f9062b7e20a"
TOPIC_SELECTION: tuple[str, ...] = (
    "macro_f1_desc",
    "min_class_f1_desc",
    "invalid_rate_asc",
    "validation_loss_asc",
    "global_step_asc",
)


class TopicDatasetConfig(StrictConfig):
    """Khai báo bộ dữ liệu UIT-VSFC cho tác vụ phân loại chủ đề 4 lớp."""

    dataset_id: Literal["UIT-VSFC"]
    dataset_revision: Revision
    processed_version: Literal["v1"]
    schema_version: Literal[1]
    task_type: Literal["classification"]
    processed_dir: RelativePath
    metadata_path: RelativePath
    checksums_path: RelativePath
    label_id_to_text: dict[int, str]
    num_classes: Literal[4]
    primary_metric: Literal["macro_f1"]
    text_field: Literal["sentence"]
    model_text_field: Literal["sentence_model"]
    label_field: Literal["topic"]
    prompt_sha256: Digest
    preprocessing_sha256: Digest

    @field_validator("label_id_to_text", mode="before")
    @classmethod
    def parse_label_ids(cls, value: Any) -> dict[int, str]:
        if not isinstance(value, dict):
            raise ValueError("Cần bảng ánh xạ nhãn chủ đề.")
        labels: dict[int, str] = {}
        for key, text in value.items():
            if isinstance(key, str) and re.fullmatch(r"0|[1-9][0-9]*", key):
                key = int(key)
            if type(key) is not int or key in labels:
                raise ValueError("ID nhãn chủ đề không hợp lệ hoặc trùng.")
            labels[key] = text
        return labels

    @model_validator(mode="after")
    def check_labels(self) -> Self:
        if self.label_id_to_text != TOPIC_LABELS:
            raise ValueError("label_id_to_text sai quy ước 4 lớp chủ đề UIT-VSFC.")
        if self.prompt_sha256 != TOPIC_PROMPT_SHA256:
            raise ValueError("Sai prompt_sha256 của tác vụ E2 Chủ đề.")
        return self


class TopicComparison(StrictConfig):
    direct: Literal["e2_topic_zero_shot"]
    paired_bootstrap_repetitions: Literal[10000]
    bootstrap_seed: Literal[42]
    ci: Literal["percentile_95"]
    mcnemar: Literal["exact_two_sided"]


class TopicMonitoring(StrictConfig):
    log_every_steps: Literal[1]
    summary_every_steps: Literal[25]
    min_ram_gib: Literal[4]
    min_vram_mib: Literal[4608]
    dataloader_setup: Literal["separate"]
    measurements: list[str]
    timing: list[str]

    @model_validator(mode="after")
    def check_scope(self) -> Self:
        if self.measurements != [
            "training_loss", "validation_loss", "lr_used", "lr_next", "grad_norm_before",
            "grad_norm_after", "ram", "rss", "cuda_allocated_reserved_peaks", "vram_free",
            "gpu_temperature", "samples_per_second", "tokens_per_second",
        ] or self.timing != [
            "training", "validation_loss", "generation", "generation_loop", "checkpoint", "total",
        ]:
            raise ValueError("Sai phạm vi giám sát E2 Chủ đề.")
        return self


class E2TopicExperiment(StrictConfig):
    experiment_id: Literal["e2_uit_vsfc_topic_qwen3b_qlora_nf4"]
    protocol_version: Literal["e2_topic_v1"]
    method: Literal["qlora"]
    task: Literal["topic_classification"]
    seed: Literal[42]
    data_seed: Literal[42]
    deterministic: Literal[False]
    dataset_fingerprint: Digest
    train_class_counts: list[int]
    quantization: Quantization
    lora: LoRA

    max_length: Literal[256]
    fallback_max_length: ClassVar[int] = 192
    padding_strategy: Literal["dynamic"]
    train_padding_side: Literal["right"]
    inference_padding_side: Literal["left"]
    ignore_index: Literal[-100]
    loss_policy: Literal["Completion-only Loss"]
    training: Training
    fallback: Fallback
    num_workers: Literal[0]
    drop_last: Literal[False]
    pin_memory: Literal[False]
    optimizer: Optimizer
    scheduler: Scheduler

    split: Literal["validation"]
    expected_samples: Literal[1583]
    validation_loss: ValidationLoss
    generation_evaluation: GenerationEvaluation
    demonstrations: Literal[0]
    batch_size: Literal[4]
    max_input_length: Literal[256]
    shuffle: Literal[False]
    truncation: Literal[False]
    parsing: Literal["nfc_strip_casefold_exact_v1"]
    metrics: Literal["four_class_macro_weighted_invalid_minus_one_4x5_v1"]
    generation: Generation
    selection: list[str]
    round_before_selection: Literal[False]
    comparison: TopicComparison
    checkpoint: Checkpoint
    monitoring: TopicMonitoring

    @property
    def plan(self) -> TrainingPlan:
        train = self.training
        samples = sum(self.train_class_counts)
        micro = ceil(samples / train.micro_batch_size)
        steps = ceil(micro / train.gradient_accumulation_steps)
        total = steps * train.max_epochs
        interval = self.checkpoint.interval_steps
        return TrainingPlan(
            train_samples=samples,
            effective_batch_size=train.micro_batch_size * train.gradient_accumulation_steps,
            micro_batches_per_epoch=micro,
            optimizer_steps_per_epoch=steps,
            total_optimizer_steps=total,
            warmup_steps=ceil(total * self.scheduler.warmup_ratio),
            checkpoint_steps=tuple(range(interval, total + 1, interval)),
            candidate_steps=tuple(range(steps, total + 1, steps)),
        )

    @model_validator(mode="after")
    def check_design(self) -> Self:
        if self.dataset_fingerprint != DATASET_FINGERPRINT:
            raise ValueError("Sai SHA-256 danh mục checksums.sha256 của processed v1.")
        if self.train_class_counts != [8164, 2201, 497, 562]:
            raise ValueError("Sai phân bố Train chủ đề theo thứ tự 0, 1, 2, 3.")
        if self.generation.eos_token_id != [151645, 151643] or tuple(self.selection) != TOPIC_SELECTION:
            raise ValueError("Sai thứ tự EOS hoặc quy tắc chọn adapter E2 Chủ đề.")
        plan = self.plan
        if (
            plan.effective_batch_size != self.fallback.micro_batch_size * self.fallback.gradient_accumulation_steps
            or plan.train_samples % plan.effective_batch_size
            or not set(plan.candidate_steps).issubset(plan.checkpoint_steps)
            or not 0 < plan.warmup_steps < plan.total_optimizer_steps
        ):
            raise ValueError("Lịch huấn luyện E2 Chủ đề không nhất quán.")
        return self


class E2TopicConfig(StrictConfig):
    """Cấu hình đã resolve cho E2 Chủ đề, độc lập hoàn toàn với E1Config."""

    dataset: TopicDatasetConfig
    model: ModelConfig
    experiment: E2TopicExperiment

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json", by_alias=True)

    @model_validator(mode="wrap")
    @classmethod
    def check_json_types(cls, raw: object, handler: ModelWrapValidatorHandler[Self]) -> Self:
        config = handler(raw)
        if isinstance(raw, dict) and _digest(raw) != _digest(config.to_dict()):
            raise ValueError("Không cho phép ép kiểu trong JSON E2 Chủ đề.")
        return config

    @model_validator(mode="after")
    def check_contract(self) -> Self:
        ds, model = self.dataset, self.model
        if (
            ds.dataset_revision != "2d76906157232f87e9883fa37ebfc91ffdee1f83"
            or ds.processed_dir != "data/processed/uit_vsfc/v1"
            or ds.metadata_path != "metadata.json"
            or ds.checksums_path != "checksums.sha256"
            or ds.preprocessing_sha256 != "f71ba645724029c17e25bee1adb475ce9a1374e7232f9c6ddca45abec5529888"
        ):
            raise ValueError("Sai hợp đồng dữ liệu UIT-VSFC v1.")
        if (
            model.model_id != "Qwen/Qwen2.5-3B-Instruct"
            or model.tokenizer_id != model.model_id
            or model.model_revision != REVISION
            or model.tokenizer_revision != REVISION
            or (model.pad_token_id, model.eos_token_id) != (151643, 151645)
            or model.chat_template_sha256 != "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f"
        ):
            raise ValueError("Sai mô hình, tokenizer hoặc khuôn hội thoại E2 Chủ đề.")
        return self

    def research_hash(self) -> str:
        """Băm thiết kế nghiên cứu E2 Chủ đề, loại định danh lưu trữ và đường dẫn."""
        data = self.to_dict()
        for key in ("processed_dir", "metadata_path", "checksums_path"):
            del data["dataset"][key]
        del data["experiment"]["experiment_id"]
        return _digest(data)


def load_e2_topic(path: Path = DEFAULT) -> E2TopicConfig:
    return E2TopicConfig.model_validate(read_json(path))
