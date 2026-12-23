"""Nạp một nền E1 cục bộ và đúng một adapter. Không đặt seed hoặc ghi tệp.

Pipeline đặt môi trường ngoại tuyến trước khi import thư viện, kiểm tra tài nguyên
ban đầu, quản lý RNG, autocast, inference_mode và vòng đời đối tượng trả về.
"""

from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Mapping

from ..config import read_json
from ..e1_config import E1Config, ROOT

if TYPE_CHECKING:
    from peft import LoraConfig, PeftModel
    from torch import Tensor
    from torch.nn import Module
    from transformers import BitsAndBytesConfig, PreTrainedModel

Mode = Literal["training", "resume", "inference"]
CACHE = ROOT / ".cache/huggingface/hub"
BASE_PARAMETERS = 3_085_938_688  # Đối chiếu độc lập với mục 5 giao thức E1.
ADAPTER = "default"


@dataclass(frozen=True)
class ModelStats:
    """Thống kê tham số duy nhất, không bao gồm bộ đệm hoặc trạng thái lượng tử."""

    blocks: int
    projections: dict[str, int]
    tensors_a: int
    tensors_b: int
    base_logical: int
    base_storage_elements: int
    theoretical_lora: int
    actual_lora: int
    trainable: int

    @property
    def total_logical(self) -> int:
        return self.base_logical + self.actual_lora

    @property
    def trainable_percent(self) -> float:
        return 100 * self.trainable / self.total_logical


@dataclass(frozen=True)
class LoadedModel:
    """Caller sở hữu model. Các tên đổi dtype được ghi trước khi PEFT bọc nền."""

    model: PeftModel
    stats: ModelStats
    dtype_changes: dict[str, tuple[str, str]]


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _validated(config: E1Config) -> E1Config:
    # Kiểm tra lại cả danh sách có thể bị sửa và bản sao tạo bằng model_copy.
    return E1Config.model_validate(config.to_dict())


def build_quantization_config(config: E1Config) -> BitsAndBytesConfig:
    """Dùng UINT8 để đóng gói NF4, tách biệt với dtype tính toán."""
    q = _validated(config).experiment.quantization
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=q.load_in_4bit, bnb_4bit_quant_type=q.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=q.bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=getattr(torch, q.bnb_4bit_compute_dtype),
        bnb_4bit_quant_storage=torch.uint8, llm_int8_enable_fp32_cpu_offload=q.cpu_offload,
    )


def build_lora_config(config: E1Config, *, inference: bool = False) -> LoraConfig:
    """PEFT chuyển danh sách đích đã kiểm tra thứ tự thành tập hợp."""
    spec = _validated(config).experiment.lora
    from peft import LoraConfig

    return LoraConfig(
        **spec.model_dump(exclude={"expected_blocks", "expected_trainable_parameters",
                                   "adapter_dtype", "inference_mode"}),
        inference_mode=inference or spec.inference_mode, revision=config.model.model_revision,
    )


def check_snapshot(config: E1Config, cache: Path = CACHE) -> Path:
    """Kiểm tra revision, kiến trúc và sự hiện diện các shard, không đọc trọng số."""
    cfg = _validated(config)
    repo = "models--" + cfg.model.model_id.replace("/", "--")
    revision = cfg.model.model_revision
    folder = cache / repo / "snapshots" / revision
    if not folder.is_dir():
        raise FileNotFoundError(f"Thiếu snapshot cục bộ {cfg.model.model_id} revision {revision}.")
    _require(folder.resolve() == folder.absolute(), "Snapshot bị chuyển hướng sang revision khác.")
    arch = read_json(folder / "config.json")
    _require(arch.get("model_type") == "qwen2" and arch.get("architectures") == ["Qwen2ForCausalLM"]
             and arch.get("num_hidden_layers") == cfg.experiment.lora.expected_blocks
             and arch.get("tie_word_embeddings") is True, "Sai kiến trúc hoặc số block trong snapshot.")
    _require(not (folder / "adapter_config.json").exists()
             and not (folder / "model.safetensors").exists(), "Snapshot lẫn adapter hoặc trọng số khác.")
    index = read_json(folder / "model.safetensors.index.json")
    shards = {f"model-{i:05d}-of-00002.safetensors" for i in (1, 2)}
    mapping = index.get("weight_map")
    _require(isinstance(mapping, dict) and all(isinstance(v, str) for v in mapping.values())
             and set(mapping.values()) == shards, "Sai danh mục shard của trọng số nguồn.")
    for name in (*shards, "generation_config.json"):
        if not (folder / name).is_file():
            raise FileNotFoundError(f"Snapshot thiếu {name}.")
    return folder


def _check_runtime(config: E1Config) -> None:
    import psutil
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("E1 cần CUDA trên cuda:0.")
    if torch.cuda.current_device() != 0 or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Cần GPU hiện hành cuda:0 hỗ trợ BF16 phần cứng.")
    minimum = config.experiment.monitoring
    if psutil.virtual_memory().available < minimum.min_ram_gib * 2**30:
        raise RuntimeError(f"RAM trống dưới {minimum.min_ram_gib} GiB.")
    if torch.cuda.mem_get_info(0)[0] < minimum.min_vram_mib * 2**20:
        raise RuntimeError(f"VRAM trống dưới {minimum.min_vram_mib} MiB.")


def _load_base(config: E1Config, cache: Path) -> PreTrainedModel:
    check_snapshot(config, cache)
    _require(not Path(config.model.model_id).exists(), "Thư mục trùng model ID có thể che snapshot đã khóa.")
    for name, value in (("HF_HUB_OFFLINE", "1"), ("HF_DEACTIVATE_ASYNC_LOAD", "1"),
                        ("USE_HUB_KERNELS", "0")):
        if os.getenv(name) != value:
            raise RuntimeError(f"Cần đặt {name}={value} trước khi khởi động tiến trình E1.")
    import torch
    from transformers import AutoModelForCausalLM
    from huggingface_hub import constants

    if not constants.is_offline_mode():
        raise RuntimeError("Hub chưa ở chế độ ngoại tuyến.")
    model, q = config.model, config.experiment.quantization
    quant = build_quantization_config(config)
    _check_runtime(config)
    return AutoModelForCausalLM.from_pretrained(
        model.model_id, revision=model.model_revision, cache_dir=str(cache),
        local_files_only=model.local_files_only, trust_remote_code=model.trust_remote_code,
        use_safetensors=q.use_safetensors, use_kernels=q.use_kernels, disable_mmap=False,
        dtype=getattr(torch, q.dtype), quantization_config=quant,
        device_map={"": torch.device(q.device).index},
    )


def _check_device(model: Module, device: str) -> None:
    for name, t in chain(model.named_parameters(), model.named_buffers()):
        _require(str(t.device) == device, f"{name} trên {t.device}, yêu cầu {device}, cấm meta/offload.")
    for module in model.modules():
        hook = getattr(module, "_hf_hook", None)
        _require(not any(getattr(h, "offload", False) for h in (hook, *getattr(hook, "hooks", ()))),
                 "Phát hiện hook offload CPU/đĩa.")
        for target in (getattr(module, "hf_device_map", None) or {}).values():
            _require(target == 0 or str(target) == device, "Sai device_map, cấm offload CPU/đĩa.")


def _target_paths(config: E1Config) -> list[str]:
    spec = config.experiment.lora
    attention = {"q_proj", "k_proj", "v_proj", "o_proj"}
    return [f"model.layers.{i}.{'self_attn' if key in attention else 'mlp'}.{key}"
            for i in range(spec.expected_blocks) for key in spec.target_modules]


def _check_dimensions(base: PreTrainedModel, projections: Mapping[str, Module]) -> None:
    """Kiểm tra riêng từng phép chiếu, kể cả khi hoán đổi hai lớp vẫn giữ nguyên tổng."""
    arch = base.config
    hidden, intermediate = arch.hidden_size, arch.intermediate_size
    head = getattr(arch, "head_dim", None) or hidden // arch.num_attention_heads
    query, kv = head * arch.num_attention_heads, head * arch.num_key_value_heads
    sizes = {
        "q_proj": (hidden, query), "k_proj": (hidden, kv), "v_proj": (hidden, kv),
        "o_proj": (query, hidden), "gate_proj": (hidden, intermediate),
        "up_proj": (hidden, intermediate), "down_proj": (intermediate, hidden),
    }
    for path, layer in projections.items():
        _require((layer.in_features, layer.out_features) == sizes[path.split(".")[-1]],
                 f"Sai kích thước projection tại {path}.")


def _check_keys(actual: set[str], expected: set[str], label: str) -> None:
    if actual != expected:
        raise ValueError(f"Sai {label}, thiếu {sorted(expected-actual)[:3]}, thừa {sorted(actual-expected)[:3]}.")


def _projections(base: PreTrainedModel, config: E1Config) -> dict[str, Module]:
    spec = config.experiment.lora
    _require(len(base.model.layers) == spec.expected_blocks, "Sai số Transformer block.")
    modules = dict(base.named_modules(remove_duplicate=False))
    _require(not getattr(base, "peft_config", None)
             and not any(hasattr(m, "lora_A") or hasattr(m, "lora_B") for m in modules.values()),
             "Nền đã có adapter.")
    paths = _target_paths(config)
    found = {name for name in modules if name.split(".")[-1] in spec.target_modules}
    _check_keys(found, set(paths), "target module")
    return {name: modules[name] for name in paths}


def lora_parameter_count(projections: Mapping[str, Module], rank: int) -> int:
    """Đếm độc lập theo hai chiều logic, không dùng numel của ma trận đóng gói."""
    return sum(rank * (p.in_features + p.out_features) for p in projections.values())


def _base_counts(base: Module, projections: Mapping[str, Module]) -> tuple[int, int]:
    logical = {id(m.weight): m.in_features * m.out_features for m in projections.values()}
    _require(len(logical) == len(projections), "Trùng trọng số projection.")
    params = {id(p): p.numel() for p in base.parameters()}
    _require(logical.keys() <= params.keys(), "Thiếu trọng số nền.")
    return sum((params | logical).values()), sum(params.values())


def _check_nf4(projections: Mapping[str, Module], config: E1Config) -> None:
    import torch

    q = config.experiment.quantization
    for name, layer in projections.items():
        w = layer.weight
        state = getattr(w, "quant_state", None)
        _require(state is not None and state.quant_type == q.bnb_4bit_quant_type
                 and state.nested == q.bnb_4bit_use_double_quant and state.state2 is not None
                 and state.shape == (layer.out_features, layer.in_features)
                 and layer.compute_dtype == getattr(torch, q.bnb_4bit_compute_dtype)
                 and w.dtype == torch.uint8 and w.numel() * 2 == layer.in_features * layer.out_features,
                 f"Sai lượng tử hóa NF4, double quantization, storage hoặc compute dtype tại {name}.")
        for part in (state.absmax, state.code, state.offset, state.state2.absmax, state.state2.code):
            _require(part is not None and str(part.device) == q.device,
                     f"Trạng thái NF4 thiếu hoặc ngoài {q.device} tại {name}.")


def _check_base_dtype(base: PreTrainedModel, projections: Mapping[str, Module], dtype: str) -> None:
    import torch

    _require(base.get_input_embeddings().weight is base.get_output_embeddings().weight,
             "Embedding và lm_head không còn dùng chung trọng số.")
    packed = {id(m.weight) for m in projections.values()}
    for name, p in base.named_parameters():
        if id(p) not in packed and ".lora_" not in name:
            _require(p.dtype == getattr(torch, dtype), f"Sai dtype nền tại {name}, cần {dtype}.")


def validate_base(base: PreTrainedModel, config: E1Config) -> dict[str, Module]:
    """Kiểm định nền mới nạp trước khi chuẩn bị k-bit hoặc gắn PEFT."""
    import bitsandbytes as bnb

    cfg = _validated(config)
    q = cfg.experiment.quantization
    _require(type(base).__name__ == "Qwen2ForCausalLM" and base.config.model_type == "qwen2"
             and base.config.num_hidden_layers == cfg.experiment.lora.expected_blocks,
             "Sai kiến trúc Qwen2 hoặc số block.")
    # Transformers 5.27 giải quyết revision khi nạp và không lưu _commit_hash.
    _require(base.name_or_path == cfg.model.model_id
             and getattr(base.config, "_commit_hash", None) in (None, cfg.model.model_revision),
             "Sai model ID hoặc revision.")
    _require(getattr(base, "is_loaded_in_4bit", False), "Nền chưa nạp 4-bit.")
    actual = getattr(base.config, "quantization_config", None)
    expected = build_quantization_config(cfg)
    for key in ("load_in_4bit", "load_in_8bit", "bnb_4bit_quant_type", "bnb_4bit_use_double_quant",
                "bnb_4bit_compute_dtype", "bnb_4bit_quant_storage", "llm_int8_enable_fp32_cpu_offload"):
        _require(getattr(actual, key, None) == getattr(expected, key), f"Sai cấu hình lượng tử hóa {key}.")
    _check_device(base, q.device)
    projections = _projections(base, cfg)
    _check_keys({n for n, m in base.named_modules() if isinstance(m, bnb.nn.Linear4bit)},
                set(projections), "Linear4bit")
    _check_dimensions(base, projections)
    _check_nf4(projections, cfg)
    _check_base_dtype(base, projections, q.dtype)
    _require(_base_counts(base, projections)[0] == BASE_PARAMETERS, "Sai số tham số logic nền.")
    _require(lora_parameter_count(projections, cfg.experiment.lora.r)
             == cfg.experiment.lora.expected_trainable_parameters, "Sai số tham số LoRA lý thuyết.")
    return projections


def prepare_training(base: PreTrainedModel, config: E1Config) -> dict[str, tuple[str, str]]:
    """Chuẩn bị tại chỗ trên nền đã kiểm định. Checkpoint không tái nhập cho phép đầu vào đóng băng."""
    import torch
    from peft import prepare_model_for_kbit_training

    cfg = _validated(config)
    train = cfg.experiment.training
    _require(not getattr(base, "peft_config", None) and getattr(base, "is_loaded_in_4bit", False),
             "Chỉ chuẩn bị nền 4-bit chưa gắn adapter.")
    before = {name: p.dtype for name, p in base.named_parameters()}
    base.config.use_cache = train.use_cache
    prepare_model_for_kbit_training(
        base, use_gradient_checkpointing=train.gradient_checkpointing,
        activation_checkpointing_kwargs={"use_reentrant": train.use_reentrant},
    )
    _require(base.is_activation_checkpointing and not base.config.use_cache, "Sai checkpointing hoặc cache.")
    changes = {}
    for name, p in base.named_parameters():
        old = before[name]
        expected = torch.float32 if old == getattr(torch, cfg.experiment.quantization.dtype) else old
        _require(not p.requires_grad, f"Nền chưa đóng băng tại {name}.")
        _require(p.dtype == expected, f"Đổi dtype ngoài chính sách k-bit tại {name}.")
        if old != p.dtype:
            changes[name] = (str(old), str(p.dtype))
    return changes


def _check_metadata(raw: dict[str, Any], config: E1Config, metadata: Mapping[str, str]) -> None:
    """Đối chiếu thông tin PEFT và nguồn bổ sung đã được caller xác thực ở 15.6."""
    for key, field, expected in (("model_id", "base_model_name_or_path", config.model.model_id),
                                 ("model_revision", "revision", config.model.model_revision)):
        values = [v for v in (raw.get(field), metadata.get(key)) if v is not None]
        _require(bool(values) and all(v == expected for v in values), f"Thiếu hoặc sai {key} của adapter.")
    if "research_hash" in metadata:
        _require(metadata["research_hash"] == config.research_hash(), "Sai research hash của adapter.")

    expected = build_lora_config(config).to_dict()
    required = {"peft_type", "task_type", "r", "lora_alpha", "lora_dropout", "target_modules",
                "bias", "use_rslora", "use_dora", "init_lora_weights"}
    _require(required <= raw.keys(), f"Thiếu cấu hình adapter {sorted(required - raw.keys())}.")
    targets = raw["target_modules"]
    # Khi lưu, PEFT tuần tự hóa set nên không bảo toàn thứ tự JSON nghiên cứu.
    _require(isinstance(targets, list) and all(isinstance(t, str) for t in targets)
             and sorted(targets) == sorted(expected["target_modules"]), "Sai target_modules adapter.")
    for key, value in raw.items():
        if key in {"base_model_name_or_path", "revision", "target_modules", "peft_version"}:
            continue
        if key == "inference_mode":
            _require(isinstance(value, bool), "Sai kiểu inference_mode của adapter.")
            continue  # PEFT có thể lưu True kể cả khi dùng để resume.
        _require(key in expected and value == expected[key]
                 and isinstance(value, bool) == isinstance(expected[key], bool),
                 f"Adapter không tương thích tại {key}.")


def _shapes(projections: Mapping[str, Module], rank: int) -> dict[str, tuple[int, int]]:
    """Khóa safetensors chuẩn PEFT không chứa tên adapter."""
    shapes = {}
    for path, layer in projections.items():
        shapes[f"base_model.model.{path}.lora_A.weight"] = (rank, layer.in_features)
        shapes[f"base_model.model.{path}.lora_B.weight"] = (layer.out_features, rank)
    return shapes


def _read_adapter(folder: Path, config: E1Config, projections: Mapping[str, Module],
                  metadata: Mapping[str, str]) -> dict[str, Tensor]:
    from safetensors import safe_open

    _check_metadata(read_json(folder / "adapter_config.json"), config, metadata)
    shapes = _shapes(projections, config.experiment.lora.r)
    path = folder / "adapter_model.safetensors"
    if not path.is_file():
        raise FileNotFoundError("Thiếu adapter_model.safetensors cục bộ.")
    weights = {}
    with safe_open(path, framework="pt", device="cpu") as data:
        _check_keys(set(data.keys()), set(shapes), "trọng số adapter")
        for name, shape in shapes.items():
            info = data.get_slice(name)
            _require(tuple(info.get_shape()) == shape and info.get_dtype() == "F32",
                     f"Sai shape hoặc dtype FP32 tại {name}.")
            tensor = data.get_tensor(name)
            _require(bool(tensor.isfinite().all()), f"Trọng số adapter không hữu hạn tại {name}.")
            weights[name] = tensor
    return weights


def _attach(base: PreTrainedModel, config: E1Config, mode: Mode,
            weights: dict[str, Tensor] | None) -> PeftModel:
    from peft import get_peft_model

    _require(not getattr(base, "peft_config", None), "Không gắn adapter trùng.")
    _require((mode == "training") == (weights is None), "Sai nguồn trọng số adapter.")
    inference = mode == "inference"
    spec = build_lora_config(config, inference=inference)
    model = get_peft_model(base, spec, revision=config.model.model_revision,
                           low_cpu_mem_usage=weights is not None)
    if weights is not None:
        # Nạp nghiêm ngặt từng Linear vào khung meta. PEFT 0.22 có thể chuyển
        # adapter qua compute_dtype BF16 khi tự di chuyển theo Linear4bit.
        # assign giữ nguyên FP32 và quyền học của module, không chạm vào nền.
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


def _adapter_parameters(model: PeftModel, projections: Mapping[str, Module],
                        config: E1Config, *, fresh: bool) -> dict[str, Tensor]:
    import torch

    spec = config.experiment.lora
    _require(set(model.peft_config) == {ADAPTER} and model.active_adapters == [ADAPTER],
             "Phải có đúng một adapter đang hoạt động.")
    base = model.get_base_model()
    layers = {name: m for name, m in base.named_modules(remove_duplicate=False)
              if hasattr(m, "lora_A") or hasattr(m, "lora_B")}
    _check_keys(set(layers), set(projections), "vị trí LoRA")
    params = {}
    checks = []
    shapes = _shapes(projections, spec.r)
    for path, layer in layers.items():
        _require(layer.get_base_layer() is projections[path] and not layer.merged
                 and not layer.disable_adapters and layer.active_adapters == [ADAPTER]
                 and set(layer.lora_A) == set(layer.lora_B) == {ADAPTER},
                 f"Adapter trùng, bị tắt, đã merge hoặc sai nền tại {path}.")
        _require(layer.r[ADAPTER] == spec.r and layer.lora_alpha[ADAPTER] == spec.lora_alpha
                 and layer.scaling[ADAPTER] == spec.lora_alpha / spec.r
                 and layer.lora_dropout[ADAPTER].p == spec.lora_dropout
                 and not layer.use_dora[ADAPTER] and not layer.use_rslora[ADAPTER],
                 f"Sai cấu trúc LoRA tại {path}.")
        for side in ("A", "B"):
            name = f"base_model.model.{path}.lora_{side}.weight"
            matrix = getattr(layer, "lora_" + side)[ADAPTER]
            p = matrix.weight
            _require(matrix.bias is None and tuple(p.shape) == shapes[name], f"Sai shape hoặc bias {name}.")
            _require(p.dtype == getattr(torch, spec.adapter_dtype), f"Sai dtype adapter tại {name}.")
            params[name] = p
            t = p.detach()
            ok = t.isfinite().all()
            if fresh and side == "B":
                ok = ok & (t == 0).all()
            elif fresh:
                # Kaiming uniform với a=sqrt(5), cho phép làm tròn BF16 bên trong PEFT.
                bound = (1 + torch.finfo(torch.bfloat16).eps) / projections[path].in_features**0.5
                peak = t.abs().amax()
                ok = ok & (peak > 0) & (peak <= bound)
            checks.append(ok)
    _require(len({id(p) for p in params.values()}) == spec.expected_tensors, "Sai số tensor LoRA A/B.")
    valid = torch.stack(checks).tolist()
    for key, ok in zip(params, valid, strict=True):
        _require(ok, f"Adapter không hữu hạn hoặc sai khởi tạo tại {key}.")
    return params


def validate_adapter(model: PeftModel, config: E1Config, mode: Mode) -> ModelStats:
    """Kiểm định ngay sau khởi tạo. Chỉ training mới kiểm tra A ban đầu và B bằng 0."""
    cfg = _validated(config)
    _require(mode in ("training", "resume", "inference"), "Sai chế độ E1.")
    spec = cfg.experiment.lora
    base = model.get_base_model()
    training = mode != "inference"
    q = cfg.experiment.quantization
    _check_device(model, q.device)
    _require(len(base.model.layers) == spec.expected_blocks, "Sai số block sau gắn LoRA.")
    _require(model.training == training and bool(base.is_activation_checkpointing) == training
             and (training or model.generation_config.use_cache == cfg.experiment.generation.use_cache)
             and base.config.use_cache == (cfg.experiment.training.use_cache if training
                                           else cfg.experiment.generation.use_cache),
             "Sai mode, checkpointing hoặc cache.")
    projections = {}
    for path in _target_paths(cfg):
        layer = base.get_submodule(path)
        _require(hasattr(layer, "get_base_layer"), f"Thiếu LoRA tại {path}.")
        projections[path] = layer.get_base_layer()
    _check_dimensions(base, projections)
    _check_nf4(projections, cfg)
    _check_base_dtype(base, projections, "float32" if training else q.dtype)
    params = _adapter_parameters(model, projections, cfg, fresh=mode == "training")
    allowed = {id(p) for p in params.values()}
    for name, p in model.named_parameters():
        _require(p.requires_grad == (training and id(p) in allowed),
                 f"Sai requires_grad, kiểm tra đóng băng nền và adapter tại {name}.")
    actual = sum(p.numel() for p in params.values())
    theory = lora_parameter_count(projections, spec.r)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    _require(theory == actual == spec.expected_trainable_parameters
             and trainable == (actual if training else 0), "Sai số tham số LoRA hoặc trainable.")
    logical, storage = _base_counts(model, projections)
    _require(logical - actual == BASE_PARAMETERS, "Sai tổng tham số logic nền sau gắn LoRA.")
    counts = Counter(path.split(".")[-1] for path in projections)
    a = sum(".lora_A." in name for name in params)
    return ModelStats(len(base.model.layers), dict(counts), a, len(params) - a,
                      logical - actual, storage - actual, theory, actual, trainable)


def load_model(config: E1Config, mode: Mode, *, adapter_dir: Path | None = None,
               metadata: Mapping[str, str] | None = None, cache: Path = CACHE) -> LoadedModel:
    """Nạp một lần cho training, resume hoặc inference. Không tự thử lại.

    Resume và inference cần adapter PEFT safetensors. Metadata đã xác thực
    có thể bổ sung model_id, model_revision, research_hash. Caller chịu trách
    nhiệm xác minh checksum và khôi phục các trạng thái ngoài model ở 15.6.
    """
    cfg = _validated(config)
    _require(mode in ("training", "resume", "inference"), "Sai chế độ E1.")
    _require((adapter_dir is None) == (mode == "training") and (mode != "training" or metadata is None),
             "Training mới không nhận adapter, resume và inference cần adapter_dir.")
    import torch

    phase = "nạp nền NF4"
    try:
        base = _load_base(cfg, cache)
        projections = validate_base(base, cfg)
        phase = "kiểm tra adapter"
        weights = None if adapter_dir is None else _read_adapter(adapter_dir, cfg, projections, metadata or {})
        phase = "chuẩn bị k-bit"
        changes = {} if mode == "inference" else prepare_training(base, cfg)
        phase = "gắn và kiểm định LoRA"
        model = _attach(base, cfg, mode, weights)
        return LoadedModel(model, validate_adapter(model, cfg, mode), changes)
    except torch.cuda.OutOfMemoryError as exc:
        raise torch.cuda.OutOfMemoryError(f"CUDA OOM khi {phase} E1. Dừng, giữ nguyên cấu hình.") from exc
