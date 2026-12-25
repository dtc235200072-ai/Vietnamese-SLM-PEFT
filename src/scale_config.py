"""Hợp đồng cấu hình cho khảo sát quy mô mô hình Bước 20 (Qwen2.5-1.5B và Qwen2.5-0.5B), tách biệt E1."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import ClassVar, Literal, Self

from pydantic import ModelWrapValidatorHandler, model_validator

from .config import Digest, ResolvedConfig, StrictConfig, _digest, find_project_root, read_json
from .e0_config import Generation, Quantization
from .e1_config import (
    SELECTION,
    TARGETS as FULL_TARGETS,
    Checkpoint,
    Fallback,
    GenerationEvaluation,
    Optimizer,
    Scheduler,
    Training,
    TrainingPlan,
    ValidationLoss,
)

ROOT = find_project_root(__file__)
DATASET_FINGERPRINT = "dcb0ab218b0778dd2f5e6f80329ebd74f384da0c1711e42f799f861d3c34ac25"
E1_EPOCH1_PERMUTATION_SHA256 = "e64265a365911bbede2cc87989a9cf1550de359137a1300e1c7957bd57b3c1f4"

# SHA-256 tokenizer & chat template chung đã xác minh khớp 100% giữa Qwen2.5 3B, 1.5B và 0.5B.
QWEN25_TOKENIZER_JSON_SHA256 = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
QWEN25_TOKENIZER_CONFIG_SHA256 = "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583"
QWEN25_CHAT_TEMPLATE_SHA256 = "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f"


@dataclass(frozen=True)
class ScaleModelSpec:
    """Thông số kiến trúc và số tham số logic tính trước cho từng quy mô Qwen2.5."""

    scale_key: str
    experiment_id: str
    model_id: str
    revision: str
    blocks: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    base_logical_parameters: int
    safetensors_files: tuple[str, ...]
    expected_trainable_parameters: int

    @property
    def projection_io_sum(self) -> dict[str, int]:
        head_dim = self.hidden_size // self.num_attention_heads
        q_dim = head_dim * self.num_attention_heads
        kv_dim = head_dim * self.num_key_value_heads
        h, inter = self.hidden_size, self.intermediate_size
        return {
            "q_proj": h + q_dim,
            "k_proj": h + kv_dim,
            "v_proj": h + kv_dim,
            "o_proj": q_dim + h,
            "gate_proj": h + inter,
            "up_proj": h + inter,
            "down_proj": inter + h,
        }


SCALE_SPECS: dict[str, ScaleModelSpec] = {
    "1_5b": ScaleModelSpec(
        scale_key="1_5b",
        experiment_id="s1_uit_vsfc_qwen1_5b_qlora_nf4",
        model_id="Qwen/Qwen2.5-1.5B-Instruct",
        revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        blocks=28,
        hidden_size=1536,
        intermediate_size=8960,
        num_attention_heads=12,
        num_key_value_heads=2,
        base_logical_parameters=1_543_714_304,
        safetensors_files=("model.safetensors",),
        expected_trainable_parameters=9_232_384,
    ),
    "0_5b": ScaleModelSpec(
        scale_key="0_5b",
        experiment_id="s2_uit_vsfc_qwen0_5b_qlora_nf4",
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        revision="7ae557604adf67be50417f59c2c2f167def9a775",
        blocks=24,
        hidden_size=896,
        intermediate_size=4864,
        num_attention_heads=14,
        num_key_value_heads=2,
        base_logical_parameters=494_032_768,
        safetensors_files=("model.safetensors",),
        expected_trainable_parameters=4_399_104,
    ),
}

SCALE_CONFIG_PATHS: dict[str, Path] = {
    "1_5b": ROOT / "configs/experiments/s1_uit_vsfc_qwen1_5b_qlora_nf4.json",
    "0_5b": ROOT / "configs/experiments/s2_uit_vsfc_qwen0_5b_qlora_nf4.json",
}

SCALE_BY_EXPERIMENT_ID: dict[str, ScaleModelSpec] = {
    spec.experiment_id: spec for spec in SCALE_SPECS.values()
}

EXPECTED_SCALE_HASHES: dict[str, str] = {
    "1_5b": "c3749b286afeae3d871ca185cf62268b68a5d772b51235236f803a887a76b3f8",
    "0_5b": "30163171feab9c48c8c051539dc9b2ec457bcde9849bff07943ad58f3881ba38",
}


def expected_lora_params_for_scale(scale_key: str, rank: int = 8, target_modules: tuple[str, ...] = FULL_TARGETS) -> int:
    """Tính độc lập số tham số LoRA theo công thức sum(r * (in + out)) trên toàn bộ số block."""
    spec = SCALE_SPECS[scale_key]
    io_sum = spec.projection_io_sum
    return spec.blocks * sum(rank * io_sum[m] for m in target_modules)


class ScaleLoRA(StrictConfig):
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
    expected_blocks: Literal[24, 28]
    expected_trainable_parameters: int

    @model_validator(mode="after")
    def check_targets(self) -> Self:
        if tuple(self.target_modules) != FULL_TARGETS:
            raise ValueError("Khảo sát quy mô mô hình phải giữ nguyên đúng 7 target_modules của E1.")
        return self

    @property
    def expected_projections(self) -> int:
        return self.expected_blocks * len(self.target_modules)

    @property
    def expected_tensors(self) -> int:
        return 2 * self.expected_projections


class ScaleComparison(StrictConfig):
    direct: Literal["e0_zero_shot"]
    additional: Literal["e1_qwen3b_qlora"]
    paired_bootstrap_repetitions: Literal[10000]
    bootstrap_seed: Literal[42]
    ci: Literal["percentile_95"]
    mcnemar: Literal["exact_two_sided"]


class ScaleMonitoring(StrictConfig):
    log_every_steps: Literal[1]
    summary_every_steps: Literal[25]
    min_ram_gib: Literal[4, 6]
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
            raise ValueError("Sai phạm vi giám sát bước 20.")
        return self


class ScaleExperiment(StrictConfig):
    experiment_id: Literal[
        "s1_uit_vsfc_qwen1_5b_qlora_nf4",
        "s2_uit_vsfc_qwen0_5b_qlora_nf4",
    ]
    protocol_version: Literal["model_scale_v1"]
    method: Literal["qlora"]
    task: Literal["sentiment_classification"]
    seed: Literal[42]
    data_seed: Literal[42]
    deterministic: Literal[False]
    dataset_fingerprint: Digest
    train_class_counts: list[int]
    quantization: Quantization
    lora: ScaleLoRA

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
    metrics: Literal["three_class_macro_weighted_invalid_minus_one_3x4_v1"]
    generation: Generation
    selection: list[str]
    round_before_selection: Literal[False]
    comparison: ScaleComparison
    checkpoint: Checkpoint
    monitoring: ScaleMonitoring

    @property
    def scale_spec(self) -> ScaleModelSpec:
        return SCALE_BY_EXPERIMENT_ID[self.experiment_id]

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
        spec = self.scale_spec
        if self.dataset_fingerprint != DATASET_FINGERPRINT:
            raise ValueError("Sai SHA-256 danh mục checksums.sha256 của processed v1.")
        if self.train_class_counts != [5324, 458, 5642]:
            raise ValueError("Sai phân bố Train theo thứ tự nhãn 0, 1, 2.")
        if self.generation.eos_token_id != [151645, 151643] or tuple(self.selection) != SELECTION:
            raise ValueError("Sai thứ tự EOS hoặc quy tắc chọn adapter.")
        if self.lora.expected_blocks != spec.blocks:
            raise ValueError(f"Sai expected_blocks cho {self.experiment_id}: cần {spec.blocks}.")
        expected_params = expected_lora_params_for_scale(spec.scale_key, self.lora.r, tuple(self.lora.target_modules))
        if self.lora.expected_trainable_parameters != expected_params or expected_params != spec.expected_trainable_parameters:
            raise ValueError(
                f"expected_trainable_parameters={self.lora.expected_trainable_parameters} != lý thuyết {expected_params}."
            )
        plan = self.plan
        if (
            plan.effective_batch_size != self.fallback.micro_batch_size * self.fallback.gradient_accumulation_steps
            or plan.train_samples % plan.effective_batch_size
            or not set(plan.candidate_steps).issubset(plan.checkpoint_steps)
            or not 0 < plan.warmup_steps < plan.total_optimizer_steps
        ):
            raise ValueError("Lịch huấn luyện quy mô mô hình không nhất quán.")
        return self


class ScaleConfig(ResolvedConfig):
    """Cấu hình đã resolve cho Qwen2.5-1.5B và Qwen2.5-0.5B, dùng chung quy ước hash E1."""

    experiment: ScaleExperiment

    @model_validator(mode="wrap")
    @classmethod
    def check_json_types(cls, raw: object, handler: ModelWrapValidatorHandler[Self]) -> Self:
        config = handler(raw)
        if isinstance(raw, dict) and _digest(raw) != _digest(config.to_dict()):
            raise ValueError("Không cho phép ép kiểu hoặc thừa/thiếu khóa trong JSON quy mô mô hình.")
        return config

    @model_validator(mode="after")
    def check_contract(self) -> Self:
        ds, model = self.dataset, self.model
        spec = self.experiment.scale_spec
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
            model.model_id != spec.model_id
            or model.tokenizer_id != spec.model_id
            or model.model_revision != spec.revision
            or model.tokenizer_revision != spec.revision
            or (model.pad_token_id, model.eos_token_id) != (151643, 151645)
            or model.chat_template_sha256 != QWEN25_CHAT_TEMPLATE_SHA256
        ):
            raise ValueError(f"Sai mô hình, tokenizer hoặc khuôn hội thoại cho {spec.scale_key}.")
        return self

    def research_hash(self) -> str:
        """Băm thiết kế đã resolve theo đúng quy ước E1Config."""
        data = self.to_dict()
        for key in ("processed_dir", "metadata_path", "checksums_path"):
            del data["dataset"][key]
        del data["experiment"]["experiment_id"]
        return _digest(data)


def load_scale(scale_or_path: str | Path) -> ScaleConfig:
    """Nạp cấu hình bước 20 theo khóa quy mô ('1_5b', '0_5b') hoặc đường dẫn tệp JSON."""
    if isinstance(scale_or_path, str) and scale_or_path.lower() in SCALE_CONFIG_PATHS:
        path = SCALE_CONFIG_PATHS[scale_or_path.lower()]
    else:
        path = Path(scale_or_path)
    return ScaleConfig.model_validate(read_json(path))
