"""Lưu và khôi phục checkpoint E1 nguyên tử, kiểm định SHA-256 và xuất adapter ứng viên."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import random
import re
import shutil
from typing import Any
from uuid import uuid4

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch
from torch import nn

from ..config import read_json
from ..e1_config import E1Config
from .loop import Signature, TrainingLoop, TrainingState, signature, trainable_parameters
from .sampler import SamplerState

COMPLETE_MARKER = "COMPLETE"
CHECKSUMS_FILE = "checksums.sha256"
LATEST_POINTER = "latest.json"
STEP_DIR_RE = re.compile(r"^step_(\d{6})$")


@dataclass(frozen=True)
class CheckpointMetadata:
    """Thông tin truy vết đã kiểm định của một training checkpoint."""

    directory: Path
    global_step: int
    epoch: int
    research_hash: str
    dataset_fingerprint: str
    run_id: str
    parent_run_id: str | None
    checksums_sha256: str
    validation_losses: dict[str, float]
    exported_candidates: dict[str, str]


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _check_no_link(path: Path) -> None:
    if path.is_symlink() or path.is_junction():
        raise ValueError(f"Không cho phép liên kết tại {path}.")


def _fsync_file(path: Path) -> None:
    with path.open("rb+") as stream:
        stream.flush()
        os.fsync(stream.fileno())


def _write_bytes_sync(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _write_json_sync(path: Path, payload: Mapping[str, Any]) -> None:
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    _write_bytes_sync(path, encoded.encode("utf-8"))


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Ghi tệp tạm trong cùng thư mục, fsync rồi thay thế nguyên tử trên Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.parent / f".{path.name}.tmp.{uuid4().hex}"
    try:
        _write_json_sync(temp, payload)
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink(missing_ok=True)


def _packages() -> dict[str, str | None]:
    result: dict[str, str | None] = {}
    for name in ("torch", "transformers", "peft", "bitsandbytes", "safetensors", "numpy"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def capture_rng_state() -> dict[str, Any]:
    """Chụp đầy đủ trạng thái RNG Python, NumPy, PyTorch CPU và CUDA."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
    }


def restore_rng_state(rng_state: Mapping[str, Any]) -> None:
    """Khôi phục RNG sau cùng, sau mọi bước khởi tạo có thể tiêu thụ ngẫu nhiên."""
    random.setstate(rng_state["python"])
    np.random.set_state(rng_state["numpy"])
    torch.set_rng_state(rng_state["torch_cpu"])
    cuda_states = rng_state.get("torch_cuda")
    if cuda_states is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("Checkpoint có trạng thái CUDA RNG nhưng máy hiện không có CUDA.")
        torch.cuda.set_rng_state_all(cuda_states)


def _serialize_training_state(state: TrainingState) -> dict[str, Any]:
    data = asdict(state)
    data["parameters"] = [[name, list(shape), dtype] for name, shape, dtype in state.parameters]
    data["pending"] = list(state.pending)
    return data


def _deserialize_training_state(raw: Mapping[str, Any]) -> TrainingState:
    sampler_raw = raw["sampler"]
    sampler = SamplerState(
        epoch=sampler_raw["epoch"],
        data_seed=sampler_raw["data_seed"],
        size=sampler_raw["size"],
        fingerprint=sampler_raw["fingerprint"],
        permutation_sha256=sampler_raw["permutation_sha256"],
        offset=sampler_raw["offset"],
    )
    params: Signature = tuple((name, tuple(shape), dtype) for name, shape, dtype in raw["parameters"])
    return TrainingState(
        protocol_version=raw["protocol_version"],
        research_hash=raw["research_hash"],
        run_id=raw["run_id"],
        sampler=sampler,
        parameters=params,
        global_step=raw["global_step"],
        micro_batches=raw["micro_batches"],
        samples=raw["samples"],
        supervised_tokens=raw["supervised_tokens"],
        loss_sum=raw["loss_sum"],
        summary_loss_sum=raw["summary_loss_sum"],
        summary_tokens=raw["summary_tokens"],
        learning_rate_used=raw["learning_rate_used"],
        learning_rate_next=raw["learning_rate_next"],
        epoch_complete=raw["epoch_complete"],
        pending=tuple(raw["pending"]),
        finished=raw["finished"],
        parent_run_id=raw.get("parent_run_id"),
    )


def _save_adapter_files(model: nn.Module, config: E1Config, target_dir: Path) -> None:
    """Chỉ lưu trọng số LoRA A/B FP32 và cấu hình adapter, không bao giờ lưu nền."""
    target_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "peft_config") and hasattr(model, "save_pretrained"):
        model.save_pretrained(str(target_dir), safe_serialization=True)
        weights_path = target_dir / "adapter_model.safetensors"
        config_path = target_dir / "adapter_config.json"
        if not weights_path.is_file() or not config_path.is_file():
            raise RuntimeError("PEFT không tạo đủ adapter_model.safetensors và adapter_config.json.")
        # Xác nhận adapter lưu đúng FP32 và hữu hạn.
        with safe_open(weights_path, framework="pt", device="cpu") as data:
            for key in data.keys():
                info = data.get_slice(key)
                if info.get_dtype() != "F32":
                    raise ValueError(f"Adapter không phải FP32 tại {key}: {info.get_dtype()}.")
                if not bool(data.get_tensor(key).isfinite().all()):
                    raise ValueError(f"Adapter chứa giá trị không hữu hạn tại {key}.")
        _fsync_file(weights_path)
        _fsync_file(config_path)
        return

    # Đường lưu cho mô hình kiểm thử CPU nhẹ (không bọc PeftModel).
    items = trainable_parameters(model)
    tensors: dict[str, torch.Tensor] = {}
    for name, param in items:
        tensor = param.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if not bool(tensor.isfinite().all()):
            raise ValueError(f"Trọng số adapter không hữu hạn tại {name}.")
        tensors[name] = tensor
    weights_path = target_dir / "adapter_model.safetensors"
    save_file(tensors, str(weights_path))
    _fsync_file(weights_path)

    spec = config.experiment.lora
    adapter_cfg = {
        "peft_type": "LORA",
        "task_type": spec.task_type,
        "r": spec.r,
        "lora_alpha": spec.lora_alpha,
        "lora_dropout": spec.lora_dropout,
        "bias": spec.bias,
        "init_lora_weights": spec.init_lora_weights,
        "inference_mode": False,
        "use_rslora": spec.use_rslora,
        "use_dora": spec.use_dora,
        "target_modules": list(spec.target_modules),
        "base_model_name_or_path": config.model.model_id,
        "revision": config.model.model_revision,
        "synthetic_cpu_model": True,
    }
    _write_json_sync(target_dir / "adapter_config.json", adapter_cfg)


def _compute_checksums(folder: Path) -> list[str]:
    entries: list[str] = []
    files = sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.relative_to(folder).as_posix() not in (CHECKSUMS_FILE, COMPLETE_MARKER)
    )
    for path in files:
        _check_no_link(path)
        rel = path.relative_to(folder).as_posix()
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        entries.append(f"{digest}  {rel}")
    return entries


def verify_directory_checksums(folder: Path) -> str:
    """Xác minh COMPLETE và toàn bộ SHA-256 từng tệp, trả SHA-256 của danh mục."""
    _check_no_link(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục: {folder}")
    marker = folder / COMPLETE_MARKER
    manifest = folder / CHECKSUMS_FILE
    if not marker.is_file() or not manifest.is_file():
        raise ValueError(f"Thư mục chưa hoàn tất hoặc thiếu checksum: {folder}")
    _check_no_link(marker)
    _check_no_link(manifest)

    lines = manifest.read_text(encoding="utf-8").splitlines()
    expected: dict[str, str] = {}
    for line in lines:
        digest, sep, rel = line.partition("  ")
        if sep != "  " or not re.fullmatch(r"[a-f0-9]{64}", digest) or rel in expected:
            raise ValueError(f"Dòng checksum không hợp lệ: {line!r}")
        if rel in (CHECKSUMS_FILE, COMPLETE_MARKER) or ".." in Path(rel).parts or Path(rel).is_absolute():
            raise ValueError(f"Đường dẫn checksum không hợp lệ: {rel!r}")
        expected[rel] = digest

    actual_files: set[str] = set()
    for path in folder.rglob("*"):
        _check_no_link(path)
        if path.is_file():
            rel = path.relative_to(folder).as_posix()
            if rel not in (CHECKSUMS_FILE, COMPLETE_MARKER):
                actual_files.add(rel)
    if actual_files != set(expected):
        raise ValueError(f"Danh sách tệp không khớp manifest: {actual_files ^ set(expected)}")

    for rel, digest in sorted(expected.items()):
        with (folder / rel).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != digest:
            raise ValueError(f"Sai SHA-256 tại {rel}.")

    with manifest.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verify_saved_checkpoint_contents(folder: Path, config: E1Config) -> CheckpointMetadata:
    """Đọc lại toàn bộ nội dung sau khi ghi để xác nhận trước khi công bố."""
    checksums_digest = verify_directory_checksums(folder)
    payload = read_json(folder / "training_state.json")
    required_top = {
        "schema_version", "protocol_version", "research_hash", "dataset_fingerprint",
        "model_id", "model_revision", "tokenizer_revision", "early_stopping",
        "training_state", "validation_losses", "exported_candidates", "best_metric",
        "packages", "created_at",
    }
    if not required_top <= payload.keys():
        raise ValueError("training_state.json thiếu trường bắt buộc.")
    if payload["protocol_version"] != config.experiment.protocol_version:
        raise ValueError("Sai protocol_version của checkpoint.")
    if payload["research_hash"] != config.research_hash():
        raise ValueError("Sai research_hash của checkpoint.")
    if payload["dataset_fingerprint"] != config.experiment.dataset_fingerprint:
        raise ValueError("Sai dataset_fingerprint của checkpoint.")
    if (
        payload["model_id"] != config.model.model_id
        or payload["model_revision"] != config.model.model_revision
        or payload["tokenizer_revision"] != config.model.tokenizer_revision
    ):
        raise ValueError("Sai model_id hoặc revision của checkpoint.")
    if payload["early_stopping"] is not False:
        raise ValueError("Checkpoint sai trạng thái early_stopping.")

    state = _deserialize_training_state(payload["training_state"])
    adapter_weights = folder / "adapter/adapter_model.safetensors"
    with safe_open(adapter_weights, framework="pt", device="cpu") as data:
        keys = set(data.keys())
        if not keys:
            raise ValueError("Adapter trong checkpoint rỗng.")
        for key in keys:
            info = data.get_slice(key)
            if info.get_dtype() != "F32":
                raise ValueError(f"Adapter checkpoint không phải FP32 tại {key}.")
            if not bool(data.get_tensor(key).isfinite().all()):
                raise ValueError(f"Adapter checkpoint không hữu hạn tại {key}.")

    opt_bundle = torch.load(folder / "optimizer.pt", map_location="cpu", weights_only=False)
    if not isinstance(opt_bundle, dict) or "state_dict" not in opt_bundle or "parameters" not in opt_bundle:
        raise ValueError("optimizer.pt sai cấu trúc.")
    sched_state = torch.load(folder / "scheduler.pt", map_location="cpu", weights_only=False)
    if not isinstance(sched_state, dict) or sched_state.get("last_epoch") != state.global_step:
        raise ValueError("scheduler.pt không khớp global_step.")
    rng_state = torch.load(folder / "rng_state.pt", map_location="cpu", weights_only=False)
    if not isinstance(rng_state, dict) or not {"python", "numpy", "torch_cpu", "torch_cuda"} <= rng_state.keys():
        raise ValueError("rng_state.pt sai cấu trúc.")

    return CheckpointMetadata(
        directory=folder,
        global_step=state.global_step,
        epoch=state.sampler.epoch,
        research_hash=payload["research_hash"],
        dataset_fingerprint=payload["dataset_fingerprint"],
        run_id=state.run_id,
        parent_run_id=state.parent_run_id,
        checksums_sha256=checksums_digest,
        validation_losses=dict(payload["validation_losses"]),
        exported_candidates=dict(payload["exported_candidates"]),
    )


def save_training_checkpoint(
    checkpoints_dir: Path,
    loop: TrainingLoop,
    state: TrainingState,
    *,
    validation_losses: Mapping[str, float] | None = None,
    exported_candidates: Mapping[str, str] | None = None,
    best_metric: Mapping[str, Any] | None = None,
    keep_latest: int | None = None,
) -> CheckpointMetadata:
    """Ghi checkpoint ở ranh giới optimizer step hoàn chỉnh theo quy trình nguyên tử."""
    if loop.unsafe:
        raise RuntimeError("Không lưu checkpoint từ phiên đang ở trạng thái unsafe.")
    if any(p.grad is not None for p in loop.model.parameters()):
        raise RuntimeError("Chỉ lưu checkpoint sau khi xóa gradient.")

    cfg = loop.config
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    _check_no_link(checkpoints_dir)
    final_dir = checkpoints_dir / f"step_{state.global_step:06d}"
    if final_dir.exists():
        raise FileExistsError(f"Checkpoint đã tồn tại: {final_dir}")

    staging = checkpoints_dir / f"step_{state.global_step:06d}.tmp.{uuid4().hex}"
    staging.mkdir(parents=True, exist_ok=False)
    try:
        _save_adapter_files(loop.model, cfg, staging / "adapter")

        # Lưu optimizer trên CPU để không phụ thuộc thiết bị khi đọc kiểm định.
        opt_cpu = {
            "parameters": [[name, list(shape), dtype] for name, shape, dtype in loop.manifest],
            "state_dict": loop.optimizer.state_dict(),
        }
        opt_path = staging / "optimizer.pt"
        torch.save(opt_cpu, opt_path)
        _fsync_file(opt_path)

        sched_path = staging / "scheduler.pt"
        torch.save(loop.scheduler.state_dict(), sched_path)
        _fsync_file(sched_path)

        rng_path = staging / "rng_state.pt"
        torch.save(capture_rng_state(), rng_path)
        _fsync_file(rng_path)

        meta_payload = {
            "schema_version": 1,
            "protocol_version": cfg.experiment.protocol_version,
            "research_hash": cfg.research_hash(),
            "dataset_fingerprint": cfg.experiment.dataset_fingerprint,
            "model_id": cfg.model.model_id,
            "model_revision": cfg.model.model_revision,
            "tokenizer_revision": cfg.model.tokenizer_revision,
            "early_stopping": cfg.experiment.training.early_stopping,
            "training_state": _serialize_training_state(state),
            "validation_losses": dict(validation_losses or {}),
            "exported_candidates": dict(exported_candidates or {}),
            "best_metric": dict(best_metric) if best_metric is not None else None,
            "packages": _packages(),
            "created_at": _utc(),
        }
        _write_json_sync(staging / "training_state.json", meta_payload)

        checksum_lines = _compute_checksums(staging)
        _write_bytes_sync(staging / CHECKSUMS_FILE, ("\n".join(checksum_lines) + "\n").encode("utf-8"))
        _write_bytes_sync(staging / COMPLETE_MARKER, f"ok\nstep={state.global_step}\n".encode("utf-8"))

        # Kiểm định đọc lại trên staging trước khi công bố.
        _verify_saved_checkpoint_contents(staging, cfg)

        os.replace(staging, final_dir)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise

    verified = _verify_saved_checkpoint_contents(final_dir, cfg)
    _atomic_write_json(
        checkpoints_dir / LATEST_POINTER,
        {
            "directory": final_dir.name,
            "global_step": verified.global_step,
            "epoch": verified.epoch,
            "research_hash": verified.research_hash,
            "checksums_sha256": verified.checksums_sha256,
            "updated_at": _utc(),
        },
    )

    retention = cfg.experiment.checkpoint.keep_latest if keep_latest is None else keep_latest
    if retention > 0:
        _prune_old_checkpoints(checkpoints_dir, cfg, retention, keep_dir=final_dir)
    return verified


def _prune_old_checkpoints(
    checkpoints_dir: Path, config: E1Config, keep_latest: int, *, keep_dir: Path
) -> None:
    """Chỉ xóa checkpoint cũ sau khi các bản mới hơn đã được xác minh hợp lệ."""
    valid_dirs: list[tuple[int, Path]] = []
    for child in checkpoints_dir.iterdir():
        match = STEP_DIR_RE.fullmatch(child.name)
        if not match or not child.is_dir():
            continue
        try:
            meta = _verify_saved_checkpoint_contents(child, config)
            valid_dirs.append((meta.global_step, child))
        except Exception:
            continue
    valid_dirs.sort(key=lambda pair: pair[0], reverse=True)
    keep_set = {path for _, path in valid_dirs[:keep_latest]} | {keep_dir}
    for _, path in valid_dirs:
        if path not in keep_set:
            shutil.rmtree(path)


def save_candidate_adapter(
    candidates_dir: Path,
    model: nn.Module,
    config: E1Config,
    *,
    epoch: int,
    global_step: int,
    validation_loss: float,
    run_id: str,
    parent_run_id: str | None = None,
) -> Path:
    """Xuất adapter ứng viên cuối epoch tách biệt hoàn toàn với retention của checkpoint."""
    candidates_dir.mkdir(parents=True, exist_ok=True)
    _check_no_link(candidates_dir)
    final_dir = candidates_dir / f"epoch_{epoch:02d}_step_{global_step:06d}"
    if final_dir.exists():
        # Cho phép idempotent khi resume từ checkpoint cuối epoch sau sự cố ở epoch kế tiếp.
        verify_directory_checksums(final_dir)
        existing = read_json(final_dir / "candidate_metadata.json")
        if (
            existing.get("research_hash") != config.research_hash()
            or existing.get("epoch") != epoch
            or existing.get("global_step") != global_step
        ):
            raise ValueError(f"Adapter ứng viên đã tồn tại nhưng không tương thích: {final_dir}")
        return final_dir

    staging = candidates_dir / f"epoch_{epoch:02d}_step_{global_step:06d}.tmp.{uuid4().hex}"
    staging.mkdir(parents=True, exist_ok=False)
    try:
        _save_adapter_files(model, config, staging)
        _write_json_sync(
            staging / "candidate_metadata.json",
            {
                "schema_version": 1,
                "protocol_version": config.experiment.protocol_version,
                "research_hash": config.research_hash(),
                "dataset_fingerprint": config.experiment.dataset_fingerprint,
                "model_id": config.model.model_id,
                "model_revision": config.model.model_revision,
                "tokenizer_revision": config.model.tokenizer_revision,
                "epoch": epoch,
                "global_step": global_step,
                "validation_loss": validation_loss,
                "run_id": run_id,
                "parent_run_id": parent_run_id,
                "created_at": _utc(),
            },
        )
        checksum_lines = _compute_checksums(staging)
        _write_bytes_sync(staging / CHECKSUMS_FILE, ("\n".join(checksum_lines) + "\n").encode("utf-8"))
        _write_bytes_sync(staging / COMPLETE_MARKER, f"ok\nepoch={epoch}\nstep={global_step}\n".encode("utf-8"))
        verify_directory_checksums(staging)
        os.replace(staging, final_dir)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise

    verify_directory_checksums(final_dir)
    return final_dir


def find_latest_valid_checkpoint(checkpoints_dir: Path, config: E1Config) -> CheckpointMetadata:
    """Tìm checkpoint hoàn tất và hợp lệ gần nhất, tự động bỏ qua bản dở dang hoặc hỏng."""
    if not checkpoints_dir.is_dir():
        raise FileNotFoundError(f"Không tồn tại thư mục checkpoint: {checkpoints_dir}")
    _check_no_link(checkpoints_dir)

    candidates: list[Path] = []
    latest_file = checkpoints_dir / LATEST_POINTER
    if latest_file.is_file() and not latest_file.is_symlink():
        try:
            pointer = read_json(latest_file)
            name = pointer.get("directory")
            if isinstance(name, str) and STEP_DIR_RE.fullmatch(name):
                candidates.append(checkpoints_dir / name)
        except Exception:
            pass

    step_dirs: list[tuple[int, Path]] = []
    for child in checkpoints_dir.iterdir():
        match = STEP_DIR_RE.fullmatch(child.name)
        if match and child.is_dir() and not child.is_symlink():
            step_dirs.append((int(match.group(1)), child))
    step_dirs.sort(key=lambda pair: pair[0], reverse=True)
    for _, path in step_dirs:
        if path not in candidates:
            candidates.append(path)

    errors: list[str] = []
    for path in candidates:
        try:
            return _verify_saved_checkpoint_contents(path, config)
        except Exception as exc:
            errors.append(f"{path.name}: {type(exc).__name__}({exc})")
    raise ValueError(f"Không tìm thấy checkpoint hợp lệ trong {checkpoints_dir}. Chi tiết: {errors}")


def load_synthetic_adapter_into_model(adapter_dir: Path, model: nn.Module) -> None:
    """Nạp trọng số FP32 cho mô hình CPU kiểm thử không phải PeftModel."""
    weights_path = adapter_dir / "adapter_model.safetensors"
    items = dict(trainable_parameters(model))
    with safe_open(weights_path, framework="pt", device="cpu") as data:
        if set(data.keys()) != set(items):
            raise ValueError("Khóa adapter không khớp tham số trainable của mô hình.")
        with torch.no_grad():
            for name, param in items.items():
                tensor = data.get_tensor(name)
                if tensor.shape != param.shape or tensor.dtype != torch.float32:
                    raise ValueError(f"Sai shape hoặc dtype tại {name}.")
                param.copy_(tensor.to(device=param.device, dtype=param.dtype))


def load_checkpoint_into_loop(
    checkpoint_dir: Path,
    loop: TrainingLoop,
    *,
    load_adapter_for_non_peft: bool = False,
) -> tuple[CheckpointMetadata, dict[str, Any]]:
    """Xác minh toàn bộ checkpoint, nạp optimizer/scheduler/state và trả RNG để khôi phục sau cùng."""
    meta = _verify_saved_checkpoint_contents(checkpoint_dir, loop.config)
    payload = read_json(checkpoint_dir / "training_state.json")
    saved_state = _deserialize_training_state(payload["training_state"])

    if saved_state.parameters != loop.manifest:
        raise ValueError("Danh mục tham số trainable không khớp checkpoint.")

    if load_adapter_for_non_peft and not hasattr(loop.model, "peft_config"):
        load_synthetic_adapter_into_model(checkpoint_dir / "adapter", loop.model)

    opt_bundle = torch.load(checkpoint_dir / "optimizer.pt", map_location="cpu", weights_only=False)
    saved_manifest: Signature = tuple((n, tuple(s), d) for n, s, d in opt_bundle["parameters"])
    if saved_manifest != loop.manifest:
        raise ValueError("Manifest tham số của optimizer.pt không khớp mô hình hiện tại.")

    loop.optimizer.load_state_dict(opt_bundle["state_dict"])
    # Đảm bảo toàn bộ moment AdamW nằm cùng thiết bị với tham số tương ứng.
    for param, state in loop.optimizer.state.items():
        for key, value in list(state.items()):
            if isinstance(value, torch.Tensor) and key != "step":
                state[key] = value.to(device=param.device, dtype=param.dtype)

    sched_state = torch.load(checkpoint_dir / "scheduler.pt", map_location="cpu", weights_only=False)
    loop.scheduler.load_state_dict(sched_state)

    loop.restore(saved_state)
    rng_state = torch.load(checkpoint_dir / "rng_state.pt", map_location="cpu", weights_only=False)
    return meta, rng_state
