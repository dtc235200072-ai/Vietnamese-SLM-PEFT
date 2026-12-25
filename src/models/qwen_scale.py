"""Bộ nạp NF4 4-bit và LoRA cho khảo sát quy mô mô hình Bước 20 (Qwen2.5-1.5B và Qwen2.5-0.5B)."""

from __future__ import annotations

from collections import Counter
import hashlib
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

from ..config import read_json
from ..e1_config import TARGETS as FULL_TARGETS
from ..scale_config import (
    QWEN25_CHAT_TEMPLATE_SHA256,
    QWEN25_TOKENIZER_CONFIG_SHA256,
    QWEN25_TOKENIZER_JSON_SHA256,
    ScaleConfig,
)
from .qwen_qlora import (
    ADAPTER,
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


def _validated_scale(config: ScaleConfig) -> ScaleConfig:
    return ScaleConfig.model_validate(config.to_dict())


def _all_linear_paths(blocks: int) -> list[str]:
    attention = {"q_proj", "k_proj", "v_proj", "o_proj"}
    return [
        f"model.layers.{i}.{'self_attn' if key in attention else 'mlp'}.{key}"
        for i in range(blocks)
        for key in FULL_TARGETS
    ]


def build_scale_quantization_config(config: ScaleConfig) -> BitsAndBytesConfig:
    q = _validated_scale(config).experiment.quantization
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


def build_scale_lora_config(config: ScaleConfig, *, inference: bool = False) -> LoraConfig:
    spec = _validated_scale(config).experiment.lora
    from peft import LoraConfig

    return LoraConfig(
        **spec.model_dump(
            exclude={"expected_blocks", "expected_trainable_parameters", "adapter_dtype", "inference_mode"}
        ),
        inference_mode=inference or spec.inference_mode,
        revision=config.model.model_revision,
    )


def verify_scale_tokenizer_parity(config: ScaleConfig, cache: Path = CACHE) -> dict[str, str]:
    """Kiểm định SHA-256 tokenizer.json, tokenizer_config.json và chat_template khớp 100% với 3B."""
    cfg = _validated_scale(config)
    repo = "models--" + cfg.model.model_id.replace("/", "--")
    folder = cache / repo / "snapshots" / cfg.model.model_revision
    if not folder.is_dir():
        raise FileNotFoundError(f"Thiếu snapshot cục bộ {cfg.model.model_id} revision {cfg.model.model_revision}.")

    with (folder / "tokenizer.json").open("rb") as f:
        tok_json_sha = hashlib.file_digest(f, "sha256").hexdigest()
    with (folder / "tokenizer_config.json").open("rb") as f:
        tok_cfg_sha = hashlib.file_digest(f, "sha256").hexdigest()
    _require(tok_json_sha == QWEN25_TOKENIZER_JSON_SHA256, "tokenizer.json khác Qwen2.5-3B.")
    _require(tok_cfg_sha == QWEN25_TOKENIZER_CONFIG_SHA256, "tokenizer_config.json khác Qwen2.5-3B.")

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        cfg.model.tokenizer_id,
        revision=cfg.model.tokenizer_revision,
        cache_dir=str(cache),
        local_files_only=True,
        trust_remote_code=False,
    )
    chat_sha = hashlib.sha256(tok.chat_template.encode("utf-8")).hexdigest()
    _require(
        chat_sha == QWEN25_CHAT_TEMPLATE_SHA256
        and tok.pad_token_id == cfg.model.pad_token_id
        and tok.eos_token_id == cfg.model.eos_token_id
        and len(tok) == 151665,
        "chat_template hoặc đặc tính tokenizer khác Qwen2.5-3B.",
    )
    return {
        "tokenizer_json_sha256": tok_json_sha,
        "tokenizer_config_sha256": tok_cfg_sha,
        "chat_template_sha256": chat_sha,
    }


def check_scale_snapshot(config: ScaleConfig, cache: Path = CACHE) -> Path:
    cfg = _validated_scale(config)
    spec = cfg.experiment.scale_spec
    repo = "models--" + cfg.model.model_id.replace("/", "--")
    folder = cache / repo / "snapshots" / cfg.model.model_revision
    if not folder.is_dir():
        raise FileNotFoundError(f"Thiếu snapshot cục bộ {cfg.model.model_id} revision {cfg.model.model_revision}.")
    _require(folder.resolve() == folder.absolute(), "Snapshot bị chuyển hướng sang revision khác.")
    arch = read_json(folder / "config.json")
    _require(
        arch.get("model_type") == "qwen2"
        and arch.get("architectures") == ["Qwen2ForCausalLM"]
        and arch.get("num_hidden_layers") == spec.blocks
        and arch.get("hidden_size") == spec.hidden_size
        and arch.get("intermediate_size") == spec.intermediate_size
        and arch.get("num_attention_heads") == spec.num_attention_heads
        and arch.get("num_key_value_heads") == spec.num_key_value_heads
        and arch.get("tie_word_embeddings") is True,
        f"Sai kiến trúc hoặc số block trong snapshot {spec.model_id}.",
    )
    _require(not (folder / "adapter_config.json").exists(), "Snapshot lẫn adapter.")
    for name in (*spec.safetensors_files, "generation_config.json", "tokenizer.json", "tokenizer_config.json"):
        if not (folder / name).is_file():
            raise FileNotFoundError(f"Snapshot thiếu {name}.")
    return folder


def _check_runtime(config: ScaleConfig) -> None:
    import psutil
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Bước 20 yêu cầu CUDA trên cuda:0.")
    if torch.cuda.current_device() != 0 or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Cần GPU cuda:0 hỗ trợ BF16 phần cứng.")
    minimum = config.experiment.monitoring
    if psutil.virtual_memory().available < minimum.min_ram_gib * 2**30:
        raise RuntimeError(f"RAM trống dưới ngưỡng giao thức {minimum.min_ram_gib} GiB.")
    if torch.cuda.mem_get_info(0)[0] < minimum.min_vram_mib * 2**20:
        raise RuntimeError(f"VRAM trống dưới ngưỡng giao thức {minimum.min_vram_mib} MiB.")


def _load_base_raw(config: ScaleConfig, cache: Path) -> PreTrainedModel:
    check_scale_snapshot(config, cache)
    for name, value in (("HF_HUB_OFFLINE", "1"), ("HF_DEACTIVATE_ASYNC_LOAD", "1"), ("USE_HUB_KERNELS", "0")):
        if os.getenv(name) != value:
            raise RuntimeError(f"Cần đặt {name}={value} trước khi khởi động tiến trình bước 20.")
    import torch
    from huggingface_hub import constants
    from transformers import AutoModelForCausalLM

    if not constants.is_offline_mode():
        raise RuntimeError("Hub chưa ở chế độ ngoại tuyến.")
    model, q = config.model, config.experiment.quantization
    quant = build_scale_quantization_config(config)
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


def validate_scale_base(base: PreTrainedModel, config: ScaleConfig) -> dict[str, Module]:
    import bitsandbytes as bnb

    cfg = _validated_scale(config)
    spec = cfg.experiment.scale_spec
    q = cfg.experiment.quantization
    _require(
        type(base).__name__ == "Qwen2ForCausalLM"
        and base.config.model_type == "qwen2"
        and base.config.num_hidden_layers == spec.blocks,
        "Sai kiến trúc Qwen2 hoặc số block.",
    )
    _require(getattr(base, "is_loaded_in_4bit", False), "Nền chưa nạp 4-bit.")
    _check_device(base, q.device)

    modules = dict(base.named_modules(remove_duplicate=False))
    all_paths = _all_linear_paths(spec.blocks)
    all_linear4bit = {n for n, m in modules.items() if isinstance(m, bnb.nn.Linear4bit)}
    _check_keys(all_linear4bit, set(all_paths), "Linear4bit nền")
    projections = {path: modules[path] for path in all_paths}

    _check_dimensions(base, projections)
    _check_nf4(projections, cfg)
    _check_base_dtype(base, projections, q.dtype)
    actual_base_logical, _ = _base_counts(base, projections)
    _require(
        actual_base_logical == spec.base_logical_parameters,
        f"Sai số tham số logic nền: {actual_base_logical} != {spec.base_logical_parameters}.",
    )
    _require(
        lora_parameter_count(projections, cfg.experiment.lora.r) == cfg.experiment.lora.expected_trainable_parameters,
        "Sai số tham số LoRA lý thuyết.",
    )
    return projections


def load_scale_base_zero_shot(config: ScaleConfig, *, cache: Path = CACHE) -> PreTrainedModel:
    """Nạp mô hình nền NF4 BF16 không gắn adapter cho đánh giá Base Zero-shot."""
    cfg = _validated_scale(config)
    base = _load_base_raw(cfg, cache)
    validate_scale_base(base, cfg)
    base.requires_grad_(False)
    base.config.use_cache = cfg.experiment.generation.use_cache
    base.generation_config.use_cache = base.config.use_cache
    base.eval()
    return base


def prepare_scale_training(base: PreTrainedModel, config: ScaleConfig) -> dict[str, tuple[str, str]]:
    import torch
    from peft import prepare_model_for_kbit_training

    cfg = _validated_scale(config)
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


def _check_scale_metadata(raw: dict[str, Any], config: ScaleConfig, metadata: Mapping[str, str]) -> None:
    for key, field, expected in (
        ("model_id", "base_model_name_or_path", config.model.model_id),
        ("model_revision", "revision", config.model.model_revision),
    ):
        values = [v for v in (raw.get(field), metadata.get(key)) if v is not None]
        _require(bool(values) and all(v == expected for v in values), f"Thiếu hoặc sai {key} của adapter.")
    if "research_hash" in metadata:
        _require(metadata["research_hash"] == config.research_hash(), "Sai research hash của adapter.")

    expected = build_scale_lora_config(config).to_dict()
    targets = raw["target_modules"]
    _require(
        isinstance(targets, list)
        and all(isinstance(t, str) for t in targets)
        and sorted(targets) == sorted(expected["target_modules"]),
        "Sai target_modules adapter.",
    )
    for key in ("r", "lora_alpha", "lora_dropout", "bias", "use_rslora", "use_dora"):
        _require(raw.get(key) == expected[key], f"Adapter không tương thích tại {key}.")


def _read_scale_adapter(
    folder: Path,
    config: ScaleConfig,
    projections: Mapping[str, Module],
    metadata: Mapping[str, str],
) -> dict[str, Tensor]:
    from safetensors import safe_open

    _check_scale_metadata(read_json(folder / "adapter_config.json"), config, metadata)
    shapes = _shapes(projections, config.experiment.lora.r)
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


def _attach_scale(
    base: PreTrainedModel,
    config: ScaleConfig,
    mode: Mode,
    weights: dict[str, Tensor] | None,
) -> PeftModel:
    from peft import get_peft_model

    _require(not getattr(base, "peft_config", None), "Không gắn adapter trùng.")
    inference = mode == "inference"
    spec = build_scale_lora_config(config, inference=inference)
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


def validate_scale_adapter(model: PeftModel, config: ScaleConfig, mode: Mode) -> ModelStats:
    import torch

    cfg = _validated_scale(config)
    spec = cfg.experiment.lora
    model_spec = cfg.experiment.scale_spec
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

    projections: dict[str, Module] = {}
    for path in _all_linear_paths(spec.expected_blocks):
        layer = base.get_submodule(path)
        _require(hasattr(layer, "get_base_layer"), f"Thiếu LoRA tại {path}.")
        projections[path] = layer.get_base_layer()

    _check_dimensions(base, projections)
    _check_nf4(projections, cfg)
    _check_base_dtype(base, projections, "float32" if training else q.dtype)

    shapes = _shapes(projections, spec.r)
    params: dict[str, Tensor] = {}
    for path in projections:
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
    theory = lora_parameter_count(projections, spec.r)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    _require(
        theory == actual == spec.expected_trainable_parameters and trainable == (actual if training else 0),
        "Sai số tham số LoRA hoặc trainable.",
    )
    logical, storage = _base_counts(model, projections)
    _require(logical - actual == model_spec.base_logical_parameters, "Sai tổng tham số logic nền sau gắn LoRA.")
    counts = Counter(path.split(".")[-1] for path in projections)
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


def load_scale_model(
    config: ScaleConfig,
    mode: Mode,
    *,
    adapter_dir: Path | None = None,
    metadata: Mapping[str, str] | None = None,
    cache: Path = CACHE,
) -> LoadedModel:
    """Nạp nền NF4 và gắn adapter cho mô hình quy mô bước 20 trong một tiến trình cô lập."""
    cfg = _validated_scale(config)
    _require(mode in ("training", "resume", "inference"), "Sai chế độ bước 20.")
    _require((adapter_dir is None) == (mode == "training"), "Sai đối số adapter_dir.")
    import torch

    phase = "nạp nền NF4"
    try:
        base = _load_base_raw(cfg, cache)
        projections = validate_scale_base(base, cfg)
        phase = "kiểm tra adapter"
        weights = (
            None
            if adapter_dir is None
            else _read_scale_adapter(adapter_dir, cfg, projections, metadata or {})
        )
        phase = "chuẩn bị k-bit"
        changes = {} if mode == "inference" else prepare_scale_training(base, cfg)
        phase = "gắn và kiểm định LoRA"
        model = _attach_scale(base, cfg, mode, weights)
        return LoadedModel(model, validate_scale_adapter(model, cfg, mode), changes)
    except torch.cuda.OutOfMemoryError as exc:
        raise torch.cuda.OutOfMemoryError(
            f"CUDA OOM khi {phase} cho {cfg.experiment.experiment_id}. Dừng, không tự đổi fallback."
        ) from exc
