"""Bộ nạp NF4 + LoRA dành riêng cho biến thể cắt bỏ A0–A3 (không sửa hành vi qwen_qlora.py của E1)."""

from __future__ import annotations

from collections import Counter
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

from ..ablation_config import AblationConfig
from ..config import read_json
from ..e1_config import TARGETS as FULL_TARGETS
from .qwen_qlora import (
    ADAPTER,
    BASE_PARAMETERS,
    CACHE,
    LoadedModel,
    Mode,
    ModelStats,
    _base_counts,
    _check_base_dtype,
    _check_device,
    _check_dimensions,
    _check_keys,
    _check_nf4,
    _require,
    _shapes,
    lora_parameter_count,
)

if TYPE_CHECKING:
    from peft import LoraConfig, PeftModel
    from torch import Tensor
    from torch.nn import Module
    from transformers import BitsAndBytesConfig, PreTrainedModel


def _validated_ablation(config: AblationConfig) -> AblationConfig:
    return AblationConfig.model_validate(config.to_dict())


def _all_linear_paths(blocks: int = 36) -> list[str]:
    attention = {"q_proj", "k_proj", "v_proj", "o_proj"}
    return [
        f"model.layers.{i}.{'self_attn' if key in attention else 'mlp'}.{key}"
        for i in range(blocks)
        for key in FULL_TARGETS
    ]


def _target_paths(config: AblationConfig) -> list[str]:
    spec = config.experiment.lora
    attention = {"q_proj", "k_proj", "v_proj", "o_proj"}
    return [
        f"model.layers.{i}.{'self_attn' if key in attention else 'mlp'}.{key}"
        for i in range(spec.expected_blocks)
        for key in spec.target_modules
    ]


def build_ablation_quantization_config(config: AblationConfig) -> BitsAndBytesConfig:
    q = _validated_ablation(config).experiment.quantization
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=q.load_in_4bit,
        bnb_4bit_quant_type=q.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=q.bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=getattr(torch, q.bnb_4bit_compute_dtype),
        bnb_4bit_quant_storage=torch.uint8,
        llm_int8_enable_fp32_cpu_offload=q.cpu_offload,
    )


def build_ablation_lora_config(config: AblationConfig, *, inference: bool = False) -> LoraConfig:
    spec = _validated_ablation(config).experiment.lora
    from peft import LoraConfig

    return LoraConfig(
        **spec.model_dump(
            exclude={"expected_blocks", "expected_trainable_parameters", "adapter_dtype", "inference_mode"}
        ),
        inference_mode=inference or spec.inference_mode,
        revision=config.model.model_revision,
    )


def check_ablation_snapshot(config: AblationConfig, cache: Path = CACHE) -> Path:
    cfg = _validated_ablation(config)
    repo = "models--" + cfg.model.model_id.replace("/", "--")
    revision = cfg.model.model_revision
    folder = cache / repo / "snapshots" / revision
    if not folder.is_dir():
        raise FileNotFoundError(f"Thiếu snapshot cục bộ {cfg.model.model_id} revision {revision}.")
    _require(folder.resolve() == folder.absolute(), "Snapshot bị chuyển hướng sang revision khác.")
    arch = read_json(folder / "config.json")
    _require(
        arch.get("model_type") == "qwen2"
        and arch.get("architectures") == ["Qwen2ForCausalLM"]
        and arch.get("num_hidden_layers") == cfg.experiment.lora.expected_blocks
        and arch.get("tie_word_embeddings") is True,
        "Sai kiến trúc hoặc số block trong snapshot.",
    )
    index = read_json(folder / "model.safetensors.index.json")
    shards = {f"model-{i:05d}-of-00002.safetensors" for i in (1, 2)}
    mapping = index.get("weight_map")
    _require(
        isinstance(mapping, dict)
        and all(isinstance(v, str) for v in mapping.values())
        and set(mapping.values()) == shards,
        "Sai danh mục shard của trọng số nguồn.",
    )
    for name in (*shards, "generation_config.json"):
        if not (folder / name).is_file():
            raise FileNotFoundError(f"Snapshot thiếu {name}.")
    return folder


def _check_runtime(config: AblationConfig) -> None:
    import psutil
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Ablation yêu cầu CUDA trên cuda:0.")
    if torch.cuda.current_device() != 0 or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Cần GPU cuda:0 hỗ trợ BF16 phần cứng.")
    minimum = config.experiment.monitoring
    if psutil.virtual_memory().available < minimum.min_ram_gib * 2**30:
        raise RuntimeError(f"RAM trống dưới ngưỡng giao thức {minimum.min_ram_gib} GiB.")
    if torch.cuda.mem_get_info(0)[0] < minimum.min_vram_mib * 2**20:
        raise RuntimeError(f"VRAM trống dưới ngưỡng giao thức {minimum.min_vram_mib} MiB.")


def _load_base(config: AblationConfig, cache: Path) -> PreTrainedModel:
    check_ablation_snapshot(config, cache)
    for name, value in (("HF_HUB_OFFLINE", "1"), ("HF_DEACTIVATE_ASYNC_LOAD", "1"), ("USE_HUB_KERNELS", "0")):
        if os.getenv(name) != value:
            raise RuntimeError(f"Cần đặt {name}={value} trước khi khởi động tiến trình ablation.")
    import torch
    from huggingface_hub import constants
    from transformers import AutoModelForCausalLM

    if not constants.is_offline_mode():
        raise RuntimeError("Hub chưa ở chế độ ngoại tuyến.")
    model, q = config.model, config.experiment.quantization
    quant = build_ablation_quantization_config(config)
    _check_runtime(config)
    return AutoModelForCausalLM.from_pretrained(
        model.model_id,
        revision=model.model_revision,
        cache_dir=str(cache),
        local_files_only=model.local_files_only,
        trust_remote_code=model.trust_remote_code,
        use_safetensors=q.use_safetensors,
        use_kernels=q.use_kernels,
        disable_mmap=False,
        dtype=getattr(torch, q.dtype),
        quantization_config=quant,
        device_map={"": torch.device(q.device).index},
    )


def validate_ablation_base(base: PreTrainedModel, config: AblationConfig) -> tuple[dict[str, Module], dict[str, Module]]:
    """Kiểm định nền 252 Linear4bit và tách riêng tập target_projections cho LoRA (252 hoặc 144)."""
    import bitsandbytes as bnb

    cfg = _validated_ablation(config)
    q = cfg.experiment.quantization
    _require(
        type(base).__name__ == "Qwen2ForCausalLM"
        and base.config.model_type == "qwen2"
        and base.config.num_hidden_layers == cfg.experiment.lora.expected_blocks,
        "Sai kiến trúc Qwen2 hoặc số block.",
    )
    _require(getattr(base, "is_loaded_in_4bit", False), "Nền chưa nạp 4-bit.")
    _check_device(base, q.device)

    modules = dict(base.named_modules(remove_duplicate=False))
    all_paths = _all_linear_paths(cfg.experiment.lora.expected_blocks)
    all_linear4bit = {n for n, m in modules.items() if isinstance(m, bnb.nn.Linear4bit)}
    _check_keys(all_linear4bit, set(all_paths), "Linear4bit nền")
    all_projections = {path: modules[path] for path in all_paths}

    target_paths = _target_paths(cfg)
    _require(set(target_paths) <= set(all_paths), "target_modules vượt ngoài tập projection chuẩn.")
    target_projections = {path: modules[path] for path in target_paths}

    _check_dimensions(base, all_projections)
    _check_nf4(all_projections, cfg)
    _check_base_dtype(base, all_projections, q.dtype)
    _require(_base_counts(base, all_projections)[0] == BASE_PARAMETERS, "Sai số tham số logic nền.")
    _require(
        lora_parameter_count(target_projections, cfg.experiment.lora.r)
        == cfg.experiment.lora.expected_trainable_parameters,
        "Sai số tham số LoRA lý thuyết.",
    )
    return all_projections, target_projections


def prepare_ablation_training(base: PreTrainedModel, config: AblationConfig) -> dict[str, tuple[str, str]]:
    import torch
    from peft import prepare_model_for_kbit_training

    cfg = _validated_ablation(config)
    train = cfg.experiment.training
    _require(
        not getattr(base, "peft_config", None) and getattr(base, "is_loaded_in_4bit", False),
        "Chỉ chuẩn bị nền 4-bit chưa gắn adapter.",
    )
    before = {name: p.dtype for name, p in base.named_parameters()}
    base.config.use_cache = train.use_cache
    prepare_model_for_kbit_training(
        base,
        use_gradient_checkpointing=train.gradient_checkpointing,
        activation_checkpointing_kwargs={"use_reentrant": train.use_reentrant},
    )
    _require(base.is_activation_checkpointing and not base.config.use_cache, "Sai checkpointing hoặc cache.")
    changes: dict[str, tuple[str, str]] = {}
    for name, p in base.named_parameters():
        old = before[name]
        expected = torch.float32 if old == getattr(torch, cfg.experiment.quantization.dtype) else old
        _require(not p.requires_grad, f"Nền chưa đóng băng tại {name}.")
        _require(p.dtype == expected, f"Đổi dtype ngoài chính sách k-bit tại {name}.")
        if old != p.dtype:
            changes[name] = (str(old), str(p.dtype))
    return changes


def _check_ablation_metadata(raw: dict[str, Any], config: AblationConfig, metadata: Mapping[str, str]) -> None:
    for key, field, expected in (
        ("model_id", "base_model_name_or_path", config.model.model_id),
        ("model_revision", "revision", config.model.model_revision),
    ):
        values = [v for v in (raw.get(field), metadata.get(key)) if v is not None]
        _require(bool(values) and all(v == expected for v in values), f"Thiếu hoặc sai {key} của adapter.")
    if "research_hash" in metadata:
        _require(metadata["research_hash"] == config.research_hash(), "Sai research hash của adapter.")

    expected = build_ablation_lora_config(config).to_dict()
    targets = raw["target_modules"]
    _require(
        isinstance(targets, list)
        and all(isinstance(t, str) for t in targets)
        and sorted(targets) == sorted(expected["target_modules"]),
        "Sai target_modules adapter.",
    )
    for key in ("r", "lora_alpha", "lora_dropout", "bias", "use_rslora", "use_dora"):
        _require(raw.get(key) == expected[key], f"Adapter không tương thích tại {key}.")


def _read_ablation_adapter(
    folder: Path,
    config: AblationConfig,
    target_projections: Mapping[str, Module],
    metadata: Mapping[str, str],
) -> dict[str, Tensor]:
    from safetensors import safe_open

    _check_ablation_metadata(read_json(folder / "adapter_config.json"), config, metadata)
    shapes = _shapes(target_projections, config.experiment.lora.r)
    path = folder / "adapter_model.safetensors"
    if not path.is_file():
        raise FileNotFoundError("Thiếu adapter_model.safetensors cục bộ.")
    weights: dict[str, Tensor] = {}
    with safe_open(path, framework="pt", device="cpu") as data:
        _check_keys(set(data.keys()), set(shapes), "trọng số adapter")
        for name, shape in shapes.items():
            info = data.get_slice(name)
            _require(
                tuple(info.get_shape()) == shape and info.get_dtype() == "F32",
                f"Sai shape hoặc dtype FP32 tại {name}.",
            )
            tensor = data.get_tensor(name)
            _require(bool(tensor.isfinite().all()), f"Trọng số adapter không hữu hạn tại {name}.")
            weights[name] = tensor
    return weights


def _attach_ablation(
    base: PreTrainedModel,
    config: AblationConfig,
    mode: Mode,
    weights: dict[str, Tensor] | None,
) -> PeftModel:
    from peft import get_peft_model

    _require(not getattr(base, "peft_config", None), "Không gắn adapter trùng.")
    inference = mode == "inference"
    spec = build_ablation_lora_config(config, inference=inference)
    model = get_peft_model(
        base,
        spec,
        revision=config.model.model_revision,
        low_cpu_mem_usage=weights is not None,
    )
    if weights is not None:
        for name, tensor in weights.items():
            layer = model.get_submodule(name.removesuffix(".weight") + "." + ADAPTER)
            layer.load_state_dict({"weight": tensor.to(base.device)}, strict=True, assign=True)
    if inference:
        model.requires_grad_(False)
        model.config.use_cache = config.experiment.generation.use_cache
        model.generation_config.use_cache = model.config.use_cache
        model.eval()
    else:
        model.train()
    return model


def validate_ablation_adapter(
    model: PeftModel,
    config: AblationConfig,
    mode: Mode,
) -> ModelStats:
    import torch

    cfg = _validated_ablation(config)
    spec = cfg.experiment.lora
    base = model.get_base_model()
    training = mode != "inference"
    q = cfg.experiment.quantization

    _check_device(model, q.device)
    _require(len(base.model.layers) == spec.expected_blocks, "Sai số block sau gắn LoRA.")
    _require(
        model.training == training
        and bool(base.is_activation_checkpointing) == training
        and base.config.use_cache == (cfg.experiment.training.use_cache if training else cfg.experiment.generation.use_cache),
        "Sai mode, checkpointing hoặc cache.",
    )

    all_projections: dict[str, Module] = {}
    target_projections: dict[str, Module] = {}
    target_set = set(_target_paths(cfg))
    for path in _all_linear_paths(spec.expected_blocks):
        layer = base.get_submodule(path)
        if path in target_set:
            _require(hasattr(layer, "get_base_layer"), f"Thiếu LoRA tại {path}.")
            base_layer = layer.get_base_layer()
            all_projections[path] = base_layer
            target_projections[path] = base_layer
        else:
            _require(not hasattr(layer, "lora_A"), f"Gắn LoRA ngoài target_modules tại {path}.")
            all_projections[path] = layer

    _check_dimensions(base, all_projections)
    _check_nf4(all_projections, cfg)
    _check_base_dtype(base, all_projections, "float32" if training else q.dtype)

    shapes = _shapes(target_projections, spec.r)
    params: dict[str, Tensor] = {}
    for path in target_projections:
        layer = base.get_submodule(path)
        _require(
            layer.r[ADAPTER] == spec.r
            and layer.lora_alpha[ADAPTER] == spec.lora_alpha
            and layer.scaling[ADAPTER] == spec.lora_alpha / spec.r
            and layer.lora_dropout[ADAPTER].p == spec.lora_dropout
            and not layer.merged,
            f"Sai cấu trúc LoRA tại {path}.",
        )
        for side in ("A", "B"):
            name = f"base_model.model.{path}.lora_{side}.weight"
            p = getattr(layer, "lora_" + side)[ADAPTER].weight
            _require(tuple(p.shape) == shapes[name] and p.dtype == getattr(torch, spec.adapter_dtype), f"Sai shape/dtype {name}.")
            _require(bool(p.detach().isfinite().all()), f"Adapter không hữu hạn tại {name}.")
            if mode == "training" and side == "B":
                _require(bool((p.detach() == 0).all()), f"lora_B phải khởi tạo 0 tại {name}.")
            params[name] = p

    _require(len({id(p) for p in params.values()}) == spec.expected_tensors, "Sai số tensor LoRA A/B.")
    allowed = {id(p) for p in params.values()}
    for name, p in model.named_parameters():
        _require(p.requires_grad == (training and id(p) in allowed), f"Sai requires_grad tại {name}.")

    actual = sum(p.numel() for p in params.values())
    theory = lora_parameter_count(target_projections, spec.r)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    _require(
        theory == actual == spec.expected_trainable_parameters and trainable == (actual if training else 0),
        "Sai số tham số LoRA hoặc trainable.",
    )
    logical, storage = _base_counts(model, all_projections)
    _require(logical - actual == BASE_PARAMETERS, "Sai tổng tham số logic nền sau gắn LoRA.")
    counts = Counter(path.split(".")[-1] for path in target_projections)
    a_cnt = sum(".lora_A." in name for name in params)
    return ModelStats(
        len(base.model.layers),
        dict(counts),
        a_cnt,
        len(params) - a_cnt,
        logical - actual,
        storage - actual,
        theory,
        actual,
        trainable,
    )


def load_ablation_model(
    config: AblationConfig,
    mode: Mode,
    *,
    adapter_dir: Path | None = None,
    metadata: Mapping[str, str] | None = None,
    cache: Path = CACHE,
) -> LoadedModel:
    """Nạp nền NF4 và gắn adapter cho A0–A3 trong một tiến trình cô lập."""
    cfg = _validated_ablation(config)
    _require(mode in ("training", "resume", "inference"), "Sai chế độ ablation.")
    _require((adapter_dir is None) == (mode == "training"), "Sai đối số adapter_dir.")
    import torch

    phase = "nạp nền NF4"
    try:
        base = _load_base(cfg, cache)
        _, target_projections = validate_ablation_base(base, cfg)
        phase = "kiểm tra adapter"
        weights = (
            None
            if adapter_dir is None
            else _read_ablation_adapter(adapter_dir, cfg, target_projections, metadata or {})
        )
        phase = "chuẩn bị k-bit"
        changes = {} if mode == "inference" else prepare_ablation_training(base, cfg)
        phase = "gắn và kiểm định LoRA"
        model = _attach_ablation(base, cfg, mode, weights)
        return LoadedModel(model, validate_ablation_adapter(model, cfg, mode), changes)
    except torch.cuda.OutOfMemoryError as exc:
        raise torch.cuda.OutOfMemoryError(
            f"CUDA OOM khi {phase} cho {cfg.experiment.experiment_id}. Dừng, không tự đổi fallback."
        ) from exc
