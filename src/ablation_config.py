"""Hợp đồng cấu hình cho nghiên cứu cắt bỏ PEFT A0–A3 (Bước 19), tách biệt hoàn toàn với E1."""

from __future__ import annotations

from math import ceil
from pathlib import Path
from typing import ClassVar, Literal, Self

from pydantic import ModelWrapValidatorHandler, model_validator

from .config import Digest, ResolvedConfig, StrictConfig, _digest, find_project_root, read_json
from .e0_config import Generation, Quantization
from .e1_config import (
    REVISION,
    SELECTION,
    TARGETS as FULL_TARGETS,
    Checkpoint,
    Fallback,
    GenerationEvaluation,
    Monitoring,
    Optimizer,
    Scheduler,
    TrainingPlan,
    ValidationLoss,
)

ROOT = find_project_root(__file__)
ATTN_TARGETS: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
DATASET_FINGERPRINT = "dcb0ab218b0778dd2f5e6f80329ebd74f384da0c1711e42f799f861d3c34ac25"
E1_RESEARCH_HASH = "47e880d682b81b75986bc427db21110c99cfa0b023154be844ccdd19f201812d"
E1_EPOCH1_PERMUTATION_SHA256 = "e64265a365911bbede2cc87989a9cf1550de359137a1300e1c7957bd57b3c1f4"

# Kích thước (in_features + out_features) cho từng projection của Qwen2.5-3B-Instruct.
QWEN3B_PROJECTION_IO_SUM: dict[str, int] = {
    "q_proj": 2048 + 2048,
    "k_proj": 2048 + 256,
    "v_proj": 2048 + 256,
    "o_proj": 2048 + 2048,
    "gate_proj": 2048 + 11008,
    "up_proj": 2048 + 11008,
    "down_proj": 11008 + 2048,
}

ABLATION_CONFIG_PATHS: dict[str, Path] = {
    "a0": ROOT / "configs/experiments/a0_uit_vsfc_qwen3b_qlora_nf4_repro.json",
    "a1": ROOT / "configs/experiments/a1_uit_vsfc_qwen3b_qlora_nf4_r4.json",
    "a2": ROOT / "configs/experiments/a2_uit_vsfc_qwen3b_qlora_nf4_r16.json",
    "a3": ROOT / "configs/experiments/a3_uit_vsfc_qwen3b_qlora_nf4_attn_only.json",
}

EXPECTED_ABLATION_HASHES: dict[str, str] = {
    "a0": E1_RESEARCH_HASH,
    "a1": "e1d3115ad67b13eec4a47e0a9c57e888bed4ceb4010a264db1418809131a3580",
    "a2": "4d2600e2c37282de4cd3ce9084511dd817ec980a223d6eb4975a6b3bdc592e14",
    "a3": "c1cfe26bca49590aeb681d848aeeb16a5c2e5116dca0adda2fff116197a91393",
}


def expected_lora_params_qwen3b(rank: int, target_modules: list[str] | tuple[str, ...], blocks: int = 36) -> int:
    """Tính độc lập số tham số LoRA theo công thức sum(r * (in + out)) trên toàn bộ số block."""
    return blocks * sum(rank * QWEN3B_PROJECTION_IO_SUM[m] for m in target_modules)


class AblationLoRA(StrictConfig):
    r: Literal[4, 8, 16]
    lora_alpha: Literal[8, 16, 32]
    lora_dropout: Literal[0.05]
    bias: Literal["none"]
    init_lora_weights: Literal[True]
    task_type: Literal["CAUSAL_LM"]
    inference_mode: Literal[False]
    use_rslora: Literal[False]
    use_dora: Literal[False]
    adapter_dtype: Literal["float32"]
    target_modules: list[str]
    expected_blocks: Literal[36]
    expected_trainable_parameters: int

    @model_validator(mode="after")
    def check_ablation_lora(self) -> Self:
        if self.lora_alpha != 2 * self.r:
            raise ValueError("Nghiên cứu cắt bỏ giữ cố định tỷ lệ lora_alpha / r = 2.")
        targets = tuple(self.target_modules)
        if targets not in (FULL_TARGETS, ATTN_TARGETS):
            raise ValueError("target_modules chỉ chấp nhận đủ 7 module hoặc 4 module Attention.")
        if targets == ATTN_TARGETS and self.r != 8:
            raise ValueError("Biến thể Attention-only (A3) chỉ đổi target_modules, phải giữ r = 8.")
        expected = expected_lora_params_qwen3b(self.r, targets, self.expected_blocks)
        if self.expected_trainable_parameters != expected:
            raise ValueError(
                f"expected_trainable_parameters={self.expected_trainable_parameters} != lý thuyết {expected}."
            )
        return self

    @property
    def expected_projections(self) -> int:
        return self.expected_blocks * len(self.target_modules)

    @property
    def expected_tensors(self) -> int:
        return 2 * self.expected_projections


class AblationTraining(StrictConfig):
    loop: Literal["custom_pytorch"]
    split: Literal["train"]
    max_epochs: Literal[3]
    stop_after_steps: Literal[714] | None = None
    micro_batch_size: Literal[2]
    gradient_accumulation_steps: Literal[8]
    normalization: Literal["supervised_tokens_per_window"]
    shuffle: Literal[True]
    sampler: Literal["independent_generator_permutation_each_epoch"]
    packing: Literal[False]
    length_grouping: Literal[False]
    oversampling: Literal[False]
    undersampling: Literal[False]
    class_weight: None
    gradient_checkpointing: Literal[True]
    use_reentrant: Literal[False]
    use_cache: Literal[False]
    autocast_dtype: Literal["bfloat16"]
    grad_scaler: Literal[False]
    early_stopping: Literal[False]


class AblationComparison(StrictConfig):
    direct: Literal["e0_zero_shot", "e1_epoch1_step_000714"]
    additional: Literal["e0_five_shot"]
    paired_bootstrap_repetitions: Literal[10000]
    bootstrap_seed: Literal[42]
    ci: Literal["percentile_95"]
    mcnemar: Literal["exact_two_sided"]


class AblationExperiment(StrictConfig):
    experiment_id: Literal[
        "a0_uit_vsfc_qwen3b_qlora_nf4_repro",
        "a1_uit_vsfc_qwen3b_qlora_nf4_r4",
        "a2_uit_vsfc_qwen3b_qlora_nf4_r16",
        "a3_uit_vsfc_qwen3b_qlora_nf4_attn_only",
    ]
    protocol_version: Literal["e1_v1", "peft_ablation_v1"]
    method: Literal["qlora"]
    task: Literal["sentiment_classification"]
    seed: Literal[42]
    data_seed: Literal[42]
    deterministic: Literal[False]
    dataset_fingerprint: Digest
    train_class_counts: list[int]
    quantization: Quantization
    lora: AblationLoRA

    max_length: Literal[256]
    fallback_max_length: ClassVar[int] = 192
    padding_strategy: Literal["dynamic"]
    train_padding_side: Literal["right"]
    inference_padding_side: Literal["left"]
    ignore_index: Literal[-100]
    loss_policy: Literal["Completion-only Loss"]
    training: AblationTraining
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
    metrics: Literal["three_class_macro_weighted_invalid_minus_one_3x4_v1"]
    generation: Generation
    selection: list[str]
    round_before_selection: Literal[False]
    comparison: AblationComparison
    checkpoint: Checkpoint
    monitoring: Monitoring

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

    @property
    def target_stop_step(self) -> int:
        """Bước dừng mục tiêu cho quy trình Phương án (ii): luôn bằng cuối Epoch 1 (714)."""
        return self.training.stop_after_steps or self.plan.optimizer_steps_per_epoch

    @model_validator(mode="after")
    def check_design(self) -> Self:
        if self.dataset_fingerprint != DATASET_FINGERPRINT:
            raise ValueError("Sai SHA-256 danh mục checksums.sha256 của processed v1.")
        if self.train_class_counts != [5324, 458, 5642]:
            raise ValueError("Sai phân bố Train theo thứ tự nhãn 0, 1, 2.")
        if self.generation.eos_token_id != [151645, 151643] or tuple(self.selection) != SELECTION:
            raise ValueError("Sai thứ tự EOS hoặc quy tắc chọn adapter.")
        # Riêng A0 giữ đúng hợp đồng e1_v1 (không thêm trường stop_after_steps trong JSON) để trùng research_hash E1.
        if self.experiment_id == "a0_uit_vsfc_qwen3b_qlora_nf4_repro":
            if (
                self.protocol_version != "e1_v1"
                or self.training.stop_after_steps is not None
                or self.lora.r != 8
                or tuple(self.lora.target_modules) != FULL_TARGETS
            ):
                raise ValueError("A0 phải giữ nguyên cấu hình e1_v1 để trùng tuyệt đối research_hash E1.")
        else:
            if self.protocol_version != "peft_ablation_v1" or self.training.stop_after_steps != 714:
                raise ValueError("Các biến thể A1–A3 phải dùng protocol_version=peft_ablation_v1 và stop_after_steps=714.")
        return self


class AblationConfig(ResolvedConfig):
    """Cấu hình đã resolve cho A0–A3, dùng chung công thức research_hash với E1Config."""

    experiment: AblationExperiment

    def to_dict(self) -> dict:
        data = super().to_dict()
        # A0 không chứa khóa stop_after_steps trong JSON gốc để bảo toàn chính xác research_hash của E1.
        if (
            self.experiment.experiment_id == "a0_uit_vsfc_qwen3b_qlora_nf4_repro"
            and data["experiment"]["training"].get("stop_after_steps") is None
        ):
            data["experiment"]["training"].pop("stop_after_steps", None)
        return data

    @model_validator(mode="wrap")
    @classmethod
    def check_json_types(cls, raw: object, handler: ModelWrapValidatorHandler[Self]) -> Self:
        config = handler(raw)
        if isinstance(raw, dict) and _digest(raw) != _digest(config.to_dict()):
            raise ValueError("Không cho phép ép kiểu hoặc thừa/thiếu khóa trong JSON ablation.")
        return config

    @model_validator(mode="after")
    def check_contract(self) -> Self:
        ds, model = self.dataset, self.model
        if (
            ds.dataset_id != "UIT-VSFC"
            or ds.processed_version != "v1"
            or ds.schema_version != 1
            or ds.dataset_revision != "2d76906157232f87e9883fa37ebfc91ffdee1f83"
            or ds.processed_dir != "data/processed/uit_vsfc/v1"
            or ds.metadata_path != "metadata.json"
            or ds.checksums_path != "checksums.sha256"
            or (ds.text_field, ds.model_text_field, ds.label_field) != ("sentence", "sentence_model", "sentiment")
            or ds.prompt_sha256 != "67f0f4f4474d28cb96ef99cf7115a7ae4a7ab43564862a27606d89f6ee8b721b"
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
            raise ValueError("Sai mô hình, tokenizer hoặc khuôn hội thoại.")
        return self

    def research_hash(self) -> str:
        """Băm thiết kế đã resolve theo đúng quy ước E1Config."""
        data = self.to_dict()
        for key in ("processed_dir", "metadata_path", "checksums_path"):
            del data["dataset"][key]
        del data["experiment"]["experiment_id"]
        return _digest(data)


def load_ablation(variant_or_path: str | Path) -> AblationConfig:
    """Nạp cấu hình A0–A3 theo tên biến thể ('a0'..'a3') hoặc đường dẫn tệp JSON."""
    if isinstance(variant_or_path, str) and variant_or_path.lower() in ABLATION_CONFIG_PATHS:
        path = ABLATION_CONFIG_PATHS[variant_or_path.lower()]
    else:
        path = Path(variant_or_path)
    return AblationConfig.model_validate(read_json(path))
