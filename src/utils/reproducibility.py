"""Kiểm soát nguồn ngẫu nhiên trong tiến trình, không tự kích hoạt CUDA."""

import os
import platform
import random
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

MAX_SEED = 2**32 - 1


def validate_seed(seed: int) -> int:
    """Dùng miền chung của random, NumPy truyền thống và PyTorch."""
    if type(seed) is not int or not 0 <= seed <= MAX_SEED:
        raise ValueError(f"seed phải là số nguyên từ 0 đến {MAX_SEED}.")
    return seed


def seed_everything(seed: int, *, deterministic: bool | None = None) -> None:
    """Đặt seed chính. None giữ cờ hiện tại, True yêu cầu thuật toán xác định."""
    validate_seed(seed)
    if deterministic is not None and type(deterministic) is not bool:
        raise TypeError("deterministic phải là bool hoặc None.")

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    # Chỉ tác động đến bộ sinh CPU. Việc thiết lập GPU sẽ thực hiện khi có thiết bị.
    torch.default_generator.manual_seed(seed)
    if deterministic is not None:
        torch.use_deterministic_algorithms(deterministic, warn_only=False)
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = False


def make_generator(seed: int) -> "torch.Generator":
    """Tạo bộ sinh CPU riêng cho dữ liệu, phân bổ rank hoặc chọn ví dụ."""
    validate_seed(seed)
    import torch

    return torch.Generator(device="cpu").manual_seed(seed)


def seed_worker(worker_id: int) -> None:
    """Dùng seed PyTorch đã cấp cho từng worker của DataLoader."""
    import numpy as np
    import torch

    worker_seed = torch.initial_seed() % (MAX_SEED + 1)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def collect_environment() -> dict[str, str | bool | None]:
    """Đọc phiên bản và các cờ hiện tại, không truy vấn phần cứng GPU."""
    import numpy as np
    import torch

    # PYTHONHASHSEED chỉ có hiệu lực khi khởi động Python. Không sửa môi trường.
    return {
        "python": platform.python_version(),
        "os": platform.system(),
        "architecture": platform.machine(),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "torch_build_cuda": torch.version.cuda,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "PYTHONHASHSEED": os.getenv("PYTHONHASHSEED"),
        "CUBLAS_WORKSPACE_CONFIG": os.getenv("CUBLAS_WORKSPACE_CONFIG"),
    }
