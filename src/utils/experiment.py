"""Lưu từng lần chạy cục bộ, một tiến trình ghi cho mỗi run."""

import json
import os
import re
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from uuid import uuid4

from ..config import ResolvedConfig, find_project_root
from .reproducibility import collect_environment
from .resources import memory_snapshot

Record = dict[str, Any]


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _identifier(value: str) -> str:
    """Chỉ cho phép một thành phần đường dẫn dùng được cả trên Windows."""
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", value):
        raise ValueError("Định danh không hợp lệ.")
    if value.endswith(".") or re.fullmatch(r"CON|PRN|AUX|NUL|COM\d|LPT\d", value.split(".")[0], re.I):
        raise ValueError("Tên đường dẫn dành riêng.")
    return value


def git_state(root: Path) -> Record:
    """Đọc trạng thái kho mã trước khi tạo thư mục kết quả."""
    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", "--no-optional-locks", *args], cwd=root, stderr=subprocess.DEVNULL,
            timeout=10, encoding="utf-8",
        ).strip()

    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return {"commit": None, "dirty": None}


def _environment() -> Record:
    info = collect_environment()
    for package in ("transformers", "peft", "scikit-learn", "psutil", "pydantic", "pyarrow"):
        try:
            info[package] = version(package)
        except PackageNotFoundError:
            info[package] = None
    info.update(cpu_logical_count=os.cpu_count(), gpu_name=None,
                system_total_bytes=memory_snapshot()["system_total_bytes"])
    return info


# Chỉ nhận dữ liệu có cấu trúc. Từ chối cả bản ghi nếu phát hiện trường nhạy cảm.
_PRIVATE = re.compile(
    r"password|passwd|private.?key|secret|api.?key|credential|authorization|access.?token|"
    r"auth.?token|hf.?token|(?:^|_)token$|^env$|^environ$|^traceback$", re.I
)
_UNSAFE = re.compile(
    r"-----BEGIN .*PRIVATE KEY|(?:hf_|ghp_|github_pat_|sk-)[\w-]{6,}|bearer\s|"
    r"(?:token|password|secret|api.?key)\s*[:=]|[a-z]:[\\/]|\\\\|/(?:home|Users)/|://[^/\s]+@", re.I
)


def _check_public(value: Any) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or _PRIVATE.search(key) or _UNSAFE.search(key):
                raise ValueError("Khóa không hợp lệ hoặc chứa thông tin nhạy cảm.")
            _check_public(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_public(item)
    elif isinstance(value, str) and _UNSAFE.search(value):
        raise ValueError("Giá trị có thể chứa bí mật hoặc đường dẫn cá nhân.")


def _encode(data: Record) -> str:
    _check_public(data)
    return json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n"


def _write(path: Path, data: Record) -> None:
    """Ghi trọn một JSON rồi thay thế trong cùng thư mục, kể cả trên Windows."""
    content = _encode(data)
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(content.encode("utf-8"))
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _new_path(root: Path, category: str, experiment_id: str, run_id: str) -> Path:
    path = root / category / experiment_id / run_id
    for parent in (path.parent.parent, path.parent, path):
        if parent.is_symlink() or parent.is_junction():
            raise ValueError("Không cho phép liên kết trong đường dẫn run.")
    if path.exists():
        raise FileExistsError("Thư mục run đã tồn tại.")
    return path


class ExperimentRun:
    """Ghi sự kiện nối tiếp và cập nhật từng bản JSON khi run còn mở."""

    def __init__(self, results: Path, logs: Path, metadata: Record) -> None:
        self.results = results
        self.logs = logs
        self.run_id: str = metadata["run_id"]
        self._metadata = metadata

    def _running(self) -> None:
        if self._metadata["status"] != "running":
            raise RuntimeError("Run đã kết thúc.")

    def event(self, name: str, **fields: Any) -> None:
        """Ghi một dòng JSON, không truyền thông báo lỗi thô."""
        self._running()
        line = _encode({"utc": _utc(), "event": _identifier(name), "fields": fields})
        path = self.logs / "events.jsonl"
        if path.is_symlink():
            raise ValueError("Tệp sự kiện là liên kết.")
        with path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(line)

    def write_metrics(self, metrics: Record) -> None:
        """Thay thế bản chỉ số hiện tại của run đang mở."""
        self._running()
        _write(self.results / "metrics.json", metrics)

    def write_resources(self, resources: Record) -> None:
        """Thay thế bản tài nguyên hiện tại của run đang mở."""
        self._running()
        _write(self.results / "resources.json", resources)

    def _finish(self, status: str, error: BaseException | None = None) -> None:
        self._running()
        final = dict(self._metadata, status=status, ended_at=_utc(),
                     error=None if error is None else {"type": type(error).__name__})
        _write(self.results / "metadata.json", final)
        self._metadata = final


@contextmanager
def start_run(config: ResolvedConfig, *, root: Path, group: str = "smoke",
              run_id: str | None = None, method: str | None = None,
              training_parameters: Record | None = None) -> Iterator[ExperimentRun]:
    """Tạo run mới trong thư mục lưu trữ chỉ định. Git luôn lấy từ kho mã nguồn."""
    if group not in ("smoke", "B1", "E0", "E1", "E2", "E3", "E4"):
        raise ValueError("Nhóm thực nghiệm không hợp lệ.")
    exp, ds, model = config.experiment, config.dataset, config.model
    experiment_id = _identifier(exp.experiment_id)
    identifier = _identifier(uuid4().hex if run_id is None else run_id)
    resolved = config.to_dict()
    metadata = {
        "schema_version": 1, "experiment_id": experiment_id, "run_id": identifier,
        "group": group, "method": method, "training_parameters": training_parameters,
        "dataset_id": ds.dataset_id, "dataset_revision": ds.dataset_revision,
        "processed_version": ds.processed_version, "model_id": model.model_id,
        "model_revision": model.model_revision, "tokenizer_id": model.tokenizer_id,
        "tokenizer_revision": model.tokenizer_revision, "seed": exp.seed, "data_seed": exp.data_seed,
        "config_sha256": config.research_hash(), "git": git_state(find_project_root(__file__)),
        "environment": _environment(), "status": "running", "started_at": _utc(),
        "ended_at": None, "error": None,
    }
    _encode(resolved)
    metadata = json.loads(_encode(metadata))
    base = root.resolve()
    logs = _new_path(base, "logs", experiment_id, identifier)
    results = _new_path(base, "results", experiment_id, identifier)
    results.mkdir(parents=True, exist_ok=False)
    logs.mkdir(parents=True, exist_ok=False)
    run = ExperimentRun(results, logs, metadata)
    try:
        _write(results / "metadata.json", metadata)
        _write(results / "config.json", resolved)
        run.write_metrics({})
        run.write_resources({})
        run.event("running")
        yield run
        run.event("completed")
        run._finish("completed")
    except BaseException as error:
        try:
            run.event("failed")
        except Exception:
            error.add_note("Không ghi được sự kiện failed.")
        try:
            run._finish("failed", error)
        except Exception:
            error.add_note("Không lưu được trạng thái failed.")
            metadata["status"] = "failed"
        raise
