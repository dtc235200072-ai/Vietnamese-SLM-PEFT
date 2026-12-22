"""Hợp đồng E1 v1 đã khóa. Chỉ đọc cấu hình, không nạp dữ liệu hay mô hình."""

from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import ClassVar, Literal, Self

from pydantic import ModelWrapValidatorHandler, model_validator

from .config import Digest, ResolvedConfig, StrictConfig, _digest, find_project_root, read_json
from .e0_config import Generation, Quantization

ROOT = find_project_root(__file__)
ID = "e1_uit_vsfc_qwen3b_qlora_nf4"
DEFAULT = ROOT / "configs/experiments" / (ID + ".json")
REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
SELECTION = ("macro_f1_desc", "neutral_f1_desc", "invalid_rate_asc",
             "validation_loss_asc", "global_step_asc")


class LoRA(StrictConfig):
    r: Literal[8]
    lora_alpha: Literal[16]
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
    expected_trainable_parameters: Literal[14966784]

    @model_validator(mode="after")
    def check_targets(self) -> Self:
        if tuple(self.target_modules) != TARGETS:
            raise ValueError("Sai danh sách hoặc thứ tự target_modules của bước 13.9.")
        return self

    @property
    def expected_projections(self) -> int:
        return self.expected_blocks * len(self.target_modules)

    @property
    def expected_tensors(self) -> int:
        return 2 * self.expected_projections


class Training(StrictConfig):
    loop: Literal["custom_pytorch"]
    split: Literal["train"]
    max_epochs: Literal[3]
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


class Fallback(StrictConfig):
    """Chỉ mô tả phương án dự phòng, cùng max_length với phương án chính."""

    micro_batch_size: Literal[1]
    gradient_accumulation_steps: Literal[16]
    activation: Literal["evidence_approval_new_run_and_hash"]


class Optimizer(StrictConfig):
    name: Literal["AdamW"]
    learning_rate: Literal[1e-4]
    weight_decay: Literal[0.0]
    beta1: Literal[0.9]
    beta2: Literal[0.999]
    epsilon: Literal[1e-8]
    foreach: Literal[False]
    max_grad_norm: Literal[1.0]


class Scheduler(StrictConfig):
    name: Literal["cosine"]
    num_cycles: Literal[0.5]
    restarts: Literal[False]
    min_lr: Literal[0.0]
    warmup_ratio: Literal[0.03]
    warmup_rounding: Literal["ceil"]
    step_after: Literal["optimizer"]


class ValidationLoss(StrictConfig):
    """Dùng chung quy tắc đệm phải và mặt nạ của Train."""

    batch_size: Literal[2]
    frequency: Literal["epoch_end"]
    reference_completion: Literal["in_memory_only"]
    reduction: Literal["supervised_token_mean"]
    use_cache: Literal[False]


class GenerationEvaluation(StrictConfig):
    when: Literal["after_training_each_epoch_adapter"]
    base: Literal["fresh_e0_nf4_bfloat16"]
    prepare_for_kbit_training: Literal[False]
    merge_adapter: Literal[False]
    inputs: Literal["prompt_only"]
    order: Literal["original_index_ascending"]


class Comparison(StrictConfig):
    direct: Literal["e0_zero_shot"]
    additional: Literal["e0_five_shot"]
    paired_bootstrap_repetitions: Literal[10000]
    bootstrap_seed: Literal[42]
    ci: Literal["percentile_95"]
    mcnemar: Literal["exact_two_sided"]


class Checkpoint(StrictConfig):
    interval_steps: Literal[119]
    keep_latest: Literal[2]
    save_at: Literal["completed_optimizer_step"]
    save_base_model: Literal[False]
    separate_epoch_adapters: Literal[True]
    resume: Literal["new_run_id_linked_same_research_hash"]


class Monitoring(StrictConfig):
    log_every_steps: Literal[1]
    summary_every_steps: Literal[25]
    min_ram_gib: Literal[6]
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
            "training", "validation_loss", "generation", "generation_loop", "checkpoint", "total"
        ]:
            raise ValueError("Sai phạm vi giám sát E1.")
        return self


@dataclass(frozen=True)
class TrainingPlan:
    """Các đại lượng suy ra từ cấu hình, không nhận bản sao từ JSON."""

    train_samples: int
    effective_batch_size: int
    micro_batches_per_epoch: int
    optimizer_steps_per_epoch: int
    total_optimizer_steps: int
    warmup_steps: int
    checkpoint_steps: tuple[int, ...]
    candidate_steps: tuple[int, ...]


class E1Experiment(StrictConfig):
    experiment_id: Literal["e1_uit_vsfc_qwen3b_qlora_nf4"]
    protocol_version: Literal["e1_v1"]
    method: Literal["qlora"]
    task: Literal["sentiment_classification"]
    seed: Literal[42]
    data_seed: Literal[42]
    deterministic: Literal[False]
    dataset_fingerprint: Digest
    train_class_counts: list[int]
    quantization: Quantization
    lora: LoRA

    # Thuộc tính mà validate_metadata và hai collator v1 sử dụng.
    max_length: Literal[256]
    fallback_max_length: ClassVar[int] = 192  # Chỉ để đối chiếu metadata v1.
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

    # Các trường cùng tên với giao diện đánh giá Zero-shot chỉ áp dụng cho Validation.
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
    comparison: Comparison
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

    @model_validator(mode="after")
    def check_design(self) -> Self:
        if self.dataset_fingerprint != "dcb0ab218b0778dd2f5e6f80329ebd74f384da0c1711e42f799f861d3c34ac25":
            raise ValueError("Sai SHA-256 danh mục checksums.sha256 của processed v1.")
        if self.train_class_counts != [5324, 458, 5642]:
            raise ValueError("Sai phân bố Train theo thứ tự nhãn 0, 1, 2.")
        if self.generation.eos_token_id != [151645, 151643] or tuple(self.selection) != SELECTION:
            raise ValueError("Sai thứ tự EOS hoặc quy tắc chọn adapter.")
        plan = self.plan
        if (plan.effective_batch_size != self.fallback.micro_batch_size * self.fallback.gradient_accumulation_steps
                or plan.train_samples % plan.effective_batch_size
                or not set(plan.candidate_steps).issubset(plan.checkpoint_steps)
                or not 0 < plan.warmup_steps < plan.total_optimizer_steps):
            raise ValueError("Lịch huấn luyện E1 không nhất quán.")
        return self


class E1Config(ResolvedConfig):
    """Dùng lại kiểu dữ liệu chung, không đọc các tệp cấu hình E0 khi nạp E1."""

    experiment: E1Experiment

    @model_validator(mode="wrap")
    @classmethod
    def check_json_types(cls, raw: object, handler: ModelWrapValidatorHandler[Self]) -> Self:
        """Chặn cả trường hợp Literal coi True và 1, hoặc 0 và 0.0, là bằng nhau."""
        config = handler(raw)
        if isinstance(raw, dict) and _digest(raw) != _digest(config.to_dict()):
            raise ValueError("Không cho phép ép kiểu trong JSON E1.")
        return config

    @model_validator(mode="after")
    def check_contract(self) -> Self:
        ds, model = self.dataset, self.model
        if (ds.dataset_id != "UIT-VSFC" or ds.processed_version != "v1" or ds.schema_version != 1
                or ds.dataset_revision != "2d76906157232f87e9883fa37ebfc91ffdee1f83"
                or ds.processed_dir != "data/processed/uit_vsfc/v1"
                or ds.metadata_path != "metadata.json" or ds.checksums_path != "checksums.sha256"
                or (ds.text_field, ds.model_text_field, ds.label_field) != ("sentence", "sentence_model", "sentiment")
                or ds.prompt_sha256 != "67f0f4f4474d28cb96ef99cf7115a7ae4a7ab43564862a27606d89f6ee8b721b"
                or ds.preprocessing_sha256 != "f71ba645724029c17e25bee1adb475ce9a1374e7232f9c6ddca45abec5529888"):
            raise ValueError("Sai hợp đồng dữ liệu UIT-VSFC v1.")
        if (model.model_id != "Qwen/Qwen2.5-3B-Instruct" or model.tokenizer_id != model.model_id
                or model.model_revision != REVISION or model.tokenizer_revision != REVISION
                or (model.pad_token_id, model.eos_token_id) != (151643, 151645)
                or model.chat_template_sha256 != "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f"):
            raise ValueError("Sai mô hình, tokenizer hoặc khuôn hội thoại E1.")
        return self

    def research_hash(self) -> str:
        """Băm thiết kế đã resolve, loại định danh lưu trữ và các đường dẫn."""
        data = self.to_dict()
        for key in ("processed_dir", "metadata_path", "checksums_path"):
            del data["dataset"][key]
        del data["experiment"]["experiment_id"]
        return _digest(data)


def load_e1(path: Path = DEFAULT) -> E1Config:
    return E1Config.model_validate(read_json(path))
