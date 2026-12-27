"""Bộ nạp nền Qwen2.5-3B NF4 và adapter QLoRA dành riêng cho tác vụ E2 Chủ đề.

Tái sử dụng các hàm kiểm định phần cứng/NF4 của `qwen_qlora.py` mà không sửa hành vi E1.
"""

from __future__ import annotations

from collections import Counter
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

from ..config import read_json
from ..e2_topic_config import E2TopicConfig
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


def _validated(config: E2TopicConfig) -> E2TopicConfig:
    return E2TopicConfig.model_validate(config.to_dict())


def _target_paths(config: E2TopicConfig) -> list[str]:
    spec = config.experiment.lora
    attention = {"q_proj", "k_proj", "v_proj", "o_proj"}
    return [
        f"model.layers.{i}.{'self_attn' if key in attention else 'mlp'}.{key}"
        for i in range(spec.expected_blocks)
        for key in spec.target_modules
    ]


def build_topic_quantization_config(config: E2TopicConfig) -> BitsAndBytesConfig:
    q = _validated(config).experiment.quantization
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


def build_topic_lora_config(config: E2TopicConfig, *, inference: bool = False) -> LoraConfig:
    spec = _validated(config).experiment.lora
    from peft import LoraConfig

    return LoraConfig(
        **spec.model_dump(
            exclude={"expected_blocks", "expected_trainable_parameters", "adapter_dtype", "inference_mode"}
        ),
        inference_mode=inference or spec.inference_mode,
        revision=config.model.model_revision,
    )


def check_topic_snapshot(config: E2TopicConfig, cache: Path = CACHE) -> Path:
    cfg = _validated(config)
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


def _check_runtime(config: E2TopicConfig) -> None:
    import psutil
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("E2 Chủ đề yêu cầu CUDA trên cuda:0.")
    if torch.cuda.current_device() != 0 or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Cần GPU cuda:0 hỗ trợ BF16 phần cứng.")
    minimum = config.experiment.monitoring
    if psutil.virtual_memory().available < minimum.min_ram_gib * 2**30:
        raise RuntimeError(f"RAM trống dưới ngưỡng giao thức {minimum.min_ram_gib} GiB.")
    if torch.cuda.mem_get_info(0)[0] < minimum.min_vram_mib * 2**20:
        raise RuntimeError(f"VRAM trống dưới ngưỡng giao thức {minimum.min_vram_mib} MiB.")


def _load_base(config: E2TopicConfig, cache: Path) -> PreTrainedModel:
    check_topic_snapshot(config, cache)
    for name, value in (("HF_HUB_OFFLINE", "1"), ("HF_DEACTIVATE_ASYNC_LOAD", "1"), ("USE_HUB_KERNELS", "0")):
        if os.getenv(name) != value:
            raise RuntimeError(f"Cần đặt {name}={value} trước khi khởi động tiến trình E2.")
    import torch
    from huggingface_hub import constants
    from transformers import AutoModelForCausalLM

    if not constants.is_offline_mode():
        raise RuntimeError("Hub chưa ở chế độ ngoại tuyến.")
    model, q = config.model, config.experiment.quantization
    quant = build_topic_quantization_config(config)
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


def validate_topic_base(base: PreTrainedModel, config: E2TopicConfig) -> dict[str, Module]:
    import bitsandbytes as bnb

    cfg = _validated(config)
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
    paths = _target_paths(cfg)
    linear4bit = {n for n, m in modules.items() if isinstance(m, bnb.nn.Linear4bit)}
    _check_keys(linear4bit, set(paths), "Linear4bit")
    projections = {path: modules[path] for path in paths}

    _check_dimensions(base, projections)
    _check_nf4(projections, cfg)
    _check_base_dtype(base, projections, q.dtype)
    _require(_base_counts(base, projections)[0] == BASE_PARAMETERS, "Sai số tham số logic nền.")
    _require(
        lora_parameter_count(projections, cfg.experiment.lora.r) == cfg.experiment.lora.expected_trainable_parameters,
        "Sai số tham số LoRA lý thuyết.",
    )
    return projections


def load_topic_base_zero_shot(config: E2TopicConfig, *, cache: Path = CACHE) -> PreTrainedModel:
    """Nạp nền Qwen2.5-3B NF4 đóng băng hoàn toàn cho đánh giá Base Zero-shot Chủ đề."""
    cfg = _validated(config)
    base = _load_base(cfg, cache)
    validate_topic_base(base, cfg)
    base.requires_grad_(False)
    base.config.use_cache = cfg.experiment.generation.use_cache
    base.generation_config.use_cache = cfg.experiment.generation.use_cache
    base.eval()
    return base


def _prepare_training(base: PreTrainedModel, config: E2TopicConfig) -> dict[str, tuple[str, str]]:
    import torch
    from peft import prepare_model_for_kbit_training

    cfg = _validated(config)
    train = cfg.experiment.training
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


def _read_topic_adapter(
    folder: Path,
    config: E2TopicConfig,
    projections: Mapping[str, Module],
    metadata: Mapping[str, str],
) -> dict[str, Tensor]:
    from safetensors import safe_open

    raw = read_json(folder / "adapter_config.json")
    for key, field, expected in (
        ("model_id", "base_model_name_or_path", config.model.model_id),
        ("model_revision", "revision", config.model.model_revision),
    ):
        values = [v for v in (raw.get(field), metadata.get(key)) if v is not None]
        _require(bool(values) and all(v == expected for v in values), f"Thiếu hoặc sai {key} của adapter.")
    if "research_hash" in metadata:
        _require(metadata["research_hash"] == config.research_hash(), "Sai research hash của adapter.")

    expected_cfg = build_topic_lora_config(config).to_dict()
    targets = raw["target_modules"]
    _require(
        isinstance(targets, list)
        and all(isinstance(t, str) for t in targets)
        and sorted(targets) == sorted(expected_cfg["target_modules"]),
        "Sai target_modules adapter.",
    )
    for key in ("r", "lora_alpha", "lora_dropout", "bias", "use_rslora", "use_dora"):
        _require(raw.get(key) == expected_cfg[key], f"Adapter không tương thích tại {key}.")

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


def load_topic_model(
    config: E2TopicConfig,
    mode: Mode,
    *,
    adapter_dir: Path | None = None,
    metadata: Mapping[str, str] | None = None,
    cache: Path = CACHE,
) -> LoadedModel:
    """Nạp nền Qwen2.5-3B NF4 và gắn/kiểm định adapter QLoRA cho E2 Chủ đề."""
    cfg = _validated(config)
    _require(mode in ("training", "resume", "inference"), "Sai chế độ nạp mô hình E2.")
    _require((adapter_dir is None) == (mode == "training"), "Sai đối số adapter_dir.")
    import torch
    from peft import get_peft_model

    base = _load_base(cfg, cache)
    projections = validate_topic_base(base, cfg)
    weights = None if adapter_dir is None else _read_topic_adapter(adapter_dir, cfg, projections, metadata or {})
    changes = {} if mode == "inference" else _prepare_training(base, cfg)

    inference = mode == "inference"
    spec = build_topic_lora_config(cfg, inference=inference)
    model = get_peft_model(
        base,
        spec,
        revision=cfg.model.model_revision,
        low_cpu_mem_usage=weights is not None,
    )
    if weights is not None:
        for name, tensor in weights.items():
            layer = model.get_submodule(name.removesuffix(".weight") + "." + ADAPTER)
            layer.load_state_dict({"weight": tensor.to(base.device)}, strict=True, assign=True)
    if inference:
        model.requires_grad_(False)
        model.config.use_cache = cfg.experiment.generation.use_cache
        model.generation_config.use_cache = model.config.use_cache
        model.eval()
    else:
        model.train()

    # Kiểm định chặt chẽ sau khi gắn LoRA.
    training = not inference
    q = cfg.experiment.quantization
    _check_device(model, q.device)
    base_m = model.get_base_model()
    spec_l = cfg.experiment.lora
    shapes = _shapes(projections, spec_l.r)
    params: dict[str, Tensor] = {}
    for path in projections:
        layer = base_m.get_submodule(path)
        _require(hasattr(layer, "get_base_layer") and not layer.merged, f"Thiếu LoRA tại {path}.")
        for side in ("A", "B"):
            name = f"base_model.model.{path}.lora_{side}.weight"
            p = getattr(layer, "lora_" + side)[ADAPTER].weight
            _require(tuple(p.shape) == shapes[name] and p.dtype == getattr(torch, spec_l.adapter_dtype), f"Sai shape/dtype {name}.")
            _require(bool(p.detach().isfinite().all()), f"Adapter không hữu hạn tại {name}.")
            if mode == "training" and side == "B":
                _require(bool((p.detach() == 0).all()), f"lora_B phải khởi tạo 0 tại {name}.")
            params[name] = p

    allowed = {id(p) for p in params.values()}
    for name, p in model.named_parameters():
        _require(p.requires_grad == (training and id(p) in allowed), f"Sai requires_grad tại {name}.")

    actual = sum(p.numel() for p in params.values())
    theory = lora_parameter_count(projections, spec_l.r)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    _require(theory == actual == spec_l.expected_trainable_parameters and trainable == (actual if training else 0), "Sai số tham số LoRA.")
    logical, storage = _base_counts(model, projections)
    _require(logical - actual == BASE_PARAMETERS, "Sai tổng tham số logic nền sau gắn LoRA.")
    counts = Counter(path.split(".")[-1] for path in projections)
    a_cnt = sum(".lora_A." in name for name in params)
    stats = ModelStats(
        len(base_m.model.layers),
        dict(counts),
        a_cnt,
        len(params) - a_cnt,
        logical - actual,
        storage - actual,
        theory,
        actual,
        trainable,
    )
    return LoadedModel(model, stats, changes)
