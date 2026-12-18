"""Đo thời gian, bộ nhớ và khối lượng công việc của một giai đoạn."""

import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import psutil
import torch


def memory_snapshot() -> dict[str, int]:
    """Phân biệt RAM hệ thống với RSS tiến trình tại thời điểm gọi."""
    ram = psutil.virtual_memory()
    return {
        "system_total_bytes": ram.total,
        "system_available_bytes": ram.available,
        "process_rss_bytes": psutil.Process().memory_info().rss,
    }


@contextmanager
def measure_phase(phase: str, *, device: str = "cpu") -> Iterator[dict[str, Any]]:
    """Đo một giai đoạn. CUDA chỉ đo bộ cấp phát PyTorch trên thiết bị đã chọn."""
    if phase not in ("model_loading", "preprocessing", "training", "evaluation", "inference"):
        raise ValueError("Giai đoạn không hợp lệ.")
    target = torch.device(device)
    if target.type not in ("cpu", "cuda"):
        raise ValueError("Chỉ hỗ trợ CPU và CUDA.")
    cuda = target.type == "cuda"
    if cuda:
        torch.cuda.synchronize(target)
        torch.cuda.reset_peak_memory_stats(target)
    before = memory_snapshot()
    result = {
        "phase": phase, "device": str(target), "ram_start": before,
        "torch_allocated_bytes": None, "torch_reserved_bytes": None,
        "torch_peak_allocated_bytes": None, "torch_peak_reserved_bytes": None,
    }
    start = time.perf_counter()
    try:
        yield result
    finally:
        if cuda:
            torch.cuda.synchronize(target)
        result["elapsed_seconds"] = time.perf_counter() - start
        after = memory_snapshot()
        result["ram_end"] = after
        result["rss_delta_bytes"] = after["process_rss_bytes"] - before["process_rss_bytes"]
        if cuda:
            result.update(
                torch_allocated_bytes=torch.cuda.memory_allocated(target),
                torch_reserved_bytes=torch.cuda.memory_reserved(target),
                torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(target),
                torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(target),
            )


def count_parameters(model: torch.nn.Module) -> dict[str, int | float | None]:
    """Đếm theo đối tượng Parameter. numel có thể chỉ phản ánh bộ nhớ đóng gói 4-bit."""
    total = trainable = 0
    for _, parameter in model.named_parameters(remove_duplicate=True):
        count = parameter.numel()
        total += count
        if parameter.requires_grad:
            trainable += count
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "frozen_parameters": total - trainable,
        "trainable_percent": 100 * trainable / total if total else None,
    }


def _count(value: int, field: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{field} phải là số nguyên không âm.")
    return value


def throughput(elapsed_seconds: float, *, samples: int | None = None,
               non_padding_tokens: int | None = None, generated_tokens: int | None = None,
               supervised_tokens: int | None = None) -> dict[str, float | None]:
    """Tính từng tốc độ độc lập, trả None khi không có số đếm tương ứng."""
    if type(elapsed_seconds) not in (int, float) or elapsed_seconds <= 0 or not math.isfinite(elapsed_seconds):
        raise ValueError("elapsed_seconds phải hữu hạn và dương.")
    result = {}
    for key, count in (("samples", samples), ("non_padding_tokens", non_padding_tokens),
                       ("generated_tokens", generated_tokens), ("supervised_tokens", supervised_tokens)):
        rate = None if count is None else _count(count, key) / elapsed_seconds
        if rate is not None and not math.isfinite(rate):
            raise ValueError(f"Tốc độ {key} không hữu hạn.")
        result[key + "_per_second"] = rate
    return result


def to_mib(size_bytes: int) -> float:
    """Đổi byte sang MiB."""
    return _count(size_bytes, "size_bytes") / 2**20


def to_gib(size_bytes: int) -> float:
    """Đổi byte sang GiB."""
    return _count(size_bytes, "size_bytes") / 2**30


def size_bytes(path: Path) -> int:
    """Tổng kích thước logic của tệp hoặc cây thư mục, bỏ qua liên kết con."""
    if path.is_symlink() or path.is_junction():
        raise ValueError("Không đo qua liên kết.")
    if path.is_file():
        return path.stat().st_size
    if not path.is_dir():
        raise FileNotFoundError(path)
    return sum(size_bytes(child) for child in path.iterdir()
               if not child.is_symlink() and not child.is_junction())


def adapter_sizes(folder: Path) -> dict[str, int | None]:
    """Tách trọng số adapter chuẩn PEFT khỏi tổng dung lượng thư mục."""
    total = size_bytes(folder)
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    weights = [folder / name for name in ("adapter_model.safetensors", "adapter_model.bin")]
    sizes = [size_bytes(p) for p in weights if not p.is_symlink() and p.is_file()]
    return {"adapter_weights_bytes": sum(sizes) if sizes else None, "directory_bytes": total}
