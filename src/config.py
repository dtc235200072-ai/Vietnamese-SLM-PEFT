"""Đọc cấu hình JSON và đối chiếu riêng với metadata của bản processed."""

import hashlib
import json
import math
import re
from pathlib import Path, PureWindowsPath
from typing import Annotated, Any, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator

from .utils.reproducibility import validate_seed

Revision = Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Seed = Annotated[int, AfterValidator(validate_seed)]
Positive = Annotated[int, Field(gt=0)]
Identifier = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._/-]*$")]


def _relative(value: str) -> str:
    """Các tham chiếu dùng đường dẫn POSIX tương đối, kể cả trên Windows."""
    if (PureWindowsPath(value).anchor or "\\" in value or ":" in value
            or any(part in ("", ".", "..") for part in value.split("/"))):
        raise ValueError("Cần đường dẫn tương đối dạng POSIX, không chứa '..'.")
    return value


RelativePath = Annotated[str, AfterValidator(_relative)]


def find_project_root(start: str | Path | None = None) -> Path:
    """Tìm gốc từ thư mục hiện tại hoặc một đường dẫn, không cần .git."""
    current = Path.cwd() if start is None else Path(start).resolve()
    for folder in (current, *current.parents):
        if (folder / "requirements.txt").is_file() and (folder / "configs").is_dir():
            return folder
    raise FileNotFoundError("Không tìm thấy thư mục gốc có requirements.txt và configs/.")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Khóa JSON trùng lặp: {key}")
        result[key] = value
    return result


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"Số không hữu hạn: {text}")
    return value


def read_json(path: str | Path) -> dict[str, Any]:
    """Đọc đối tượng JSON UTF-8, từ chối cả khóa trùng trong đối tượng con."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_object,
                          parse_float=_finite_float, parse_constant=_finite_float)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"{path}: cần một đối tượng JSON.")
    return data


def _digest(data: object) -> str:
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class StrictConfig(BaseModel):
    """Từ chối trường lạ, số không hữu hạn và ép kiểu ngầm."""

    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False, frozen=True)


class DatasetConfig(StrictConfig):
    """Khai báo dữ liệu phân loại và dấu vân tay của hai mục trong metadata."""

    dataset_id: Identifier
    dataset_revision: Revision
    processed_version: Annotated[str, Field(pattern=r"^v[1-9][0-9]*$")]
    schema_version: Positive
    task_type: Literal["classification"]
    processed_dir: RelativePath
    metadata_path: RelativePath
    checksums_path: RelativePath
    label_id_to_text: dict[int, str]
    num_classes: Positive
    primary_metric: Literal["macro_f1", "accuracy"]
    text_field: Identifier
    model_text_field: Identifier
    label_field: Identifier
    prompt_sha256: Digest
    preprocessing_sha256: Digest

    @field_validator("label_id_to_text", mode="before")
    @classmethod
    def parse_label_ids(cls, value: Any) -> dict[int, str]:
        """Chỉ chuyển khóa thập phân chuẩn, tránh nhập nhằng 01 và 1."""
        if not isinstance(value, dict):
            raise ValueError("Cần bảng ánh xạ nhãn.")
        labels = {}
        for key, text in value.items():
            if isinstance(key, str) and re.fullmatch(r"0|[1-9][0-9]*", key):
                key = int(key)
            if type(key) is not int or key in labels:
                raise ValueError("ID nhãn không hợp lệ hoặc trùng.")
            labels[key] = text
        return labels

    @model_validator(mode="after")
    def check_labels(self) -> Self:
        """Kiểm tra thứ tự ID, ánh xạ một-một và quy ước UIT-VSFC."""
        labels = self.label_id_to_text
        if len(labels) != self.num_classes or sorted(labels) != list(range(len(labels))):
            raise ValueError("label_id_to_text phải có num_classes ID liên tục từ 0.")
        if len(set(labels.values())) != len(labels) or any(not s.strip() for s in labels.values()):
            raise ValueError("label_id_to_text chứa tên lớp trùng hoặc rỗng.")
        if self.dataset_id == "UIT-VSFC":
            if labels != {0: "Tiêu cực", 1: "Trung tính", 2: "Tích cực"}:
                raise ValueError("label_id_to_text sai quy ước UIT-VSFC.")
            if self.primary_metric != "macro_f1":
                raise ValueError("primary_metric của UIT-VSFC phải là macro_f1.")
        return self


class ModelConfig(StrictConfig):
    """Tách revision trọng số chưa xác minh khỏi revision tokenizer."""

    model_id: Identifier
    model_revision: Revision | None
    tokenizer_id: Identifier
    tokenizer_revision: Revision
    model_type: Literal["causal_lm"]
    local_files_only: bool
    trust_remote_code: bool
    pad_token_id: Annotated[int, Field(ge=0)]
    eos_token_id: Annotated[int, Field(ge=0)]
    chat_template_sha256: Digest

    @model_validator(mode="after")
    def check_policy(self) -> Self:
        """Áp dụng chính sách ngoại tuyến của đợt kiểm thử."""
        if not self.local_files_only or self.trust_remote_code:
            raise ValueError("Cần local_files_only=true và trust_remote_code=false.")
        if self.pad_token_id == self.eos_token_id:
            raise ValueError("pad_token_id và eos_token_id phải khác nhau.")
        return self


class ExperimentConfig(StrictConfig):
    """Cấu hình kiểm thử CPU, chưa khai báo siêu tham số huấn luyện."""

    experiment_id: Identifier
    purpose: Literal["cpu_smoke"]
    dataset_config: RelativePath
    model_config_path: RelativePath = Field(alias="model_config")
    seed: Seed
    data_seed: Seed
    allocation_seed: Seed | None = None
    few_shot_seed: Seed | None = None
    deterministic: bool
    max_length: Positive
    fallback_max_length: Positive
    padding_strategy: Literal["dynamic"]
    train_padding_side: Literal["right"]
    inference_padding_side: Literal["left"]
    ignore_index: Annotated[int, Field(lt=0)]
    loss_policy: Literal["Completion-only Loss"]
    batch_size: Positive
    output_dir: RelativePath

    @model_validator(mode="after")
    def check_lengths(self) -> Self:
        """Giới hạn dự phòng phải nhỏ hơn giới hạn chính."""
        if self.fallback_max_length >= self.max_length:
            raise ValueError("fallback_max_length phải nhỏ hơn max_length.")
        return self


class ResolvedConfig(StrictConfig):
    """Ba cấu hình đã liên kết, không chứa trạng thái của lần chạy."""

    dataset: DatasetConfig
    model: ModelConfig
    experiment: ExperimentConfig

    def to_dict(self) -> dict[str, Any]:
        """Xuất khóa theo JSON gốc, gồm cả khóa chuỗi của bảng nhãn."""
        return self.model_dump(mode="json", by_alias=True)

    def research_hash(self) -> str:
        """Băm nội dung nghiên cứu, loại tên lần chạy và vị trí lưu trữ."""
        data = self.to_dict()
        for field in ("processed_dir", "metadata_path", "checksums_path"):
            del data["dataset"][field]
        for field in ("experiment_id", "output_dir", "dataset_config", "model_config"):
            del data["experiment"][field]
        return _digest(data)


def load_config(path: str | Path, *, root: str | Path | None = None) -> ResolvedConfig:
    """Đọc ba JSON. Tham chiếu cấu hình luôn tính từ gốc dự án."""
    entry = Path(path)
    base = Path(root).resolve() if root is not None else find_project_root(
        entry if entry.is_absolute() else Path.cwd()
    )
    experiment = ExperimentConfig.model_validate(read_json(base / entry))
    return ResolvedConfig(
        experiment=experiment,
        dataset=DatasetConfig.model_validate(read_json(base / experiment.dataset_config)),
        model=ModelConfig.model_validate(read_json(base / experiment.model_config_path)),
    )


def _match(metadata: dict[str, Any], field: str, expected: object) -> None:
    """So sánh cả kiểu và giá trị, kể cả trong danh sách lồng nhau."""
    value: Any = metadata
    for key in field.split("."):
        if not isinstance(value, dict) or key not in value:
            raise ValueError(f"Thiếu metadata.{field}.")
        value = value[key]
    if _digest(value) != _digest(expected):
        raise ValueError(f"metadata.{field} không khớp cấu hình.")


def validate_metadata(config: ResolvedConfig, *, root: str | Path | None = None) -> None:
    """Đối chiếu hợp đồng v1 trên đĩa, chưa đọc Parquet hay nạp tokenizer."""
    ds, model, exp = config.dataset, config.model, config.experiment
    base = Path(root).resolve() if root is not None else find_project_root()
    folder = base / ds.processed_dir
    meta = read_json(folder / ds.metadata_path)
    if not (folder / ds.checksums_path).is_file():
        raise FileNotFoundError(folder / ds.checksums_path)
    # V1 ghi ID tokenizer thông qua model_id vì dùng chung kho.
    if model.tokenizer_id != model.model_id:
        raise ValueError("tokenizer_id phải trùng model_id của dữ liệu v1.")
    expected = {
        "version": ds.processed_version, "schema_version": ds.schema_version,
        "dataset.name": ds.dataset_id, "dataset.revision": ds.dataset_revision,
        "storage.root": ds.processed_dir, "storage.padded": False, "storage.truncated": False,
        "tokenizer.model_id": model.model_id, "tokenizer.revision": model.tokenizer_revision,
        "tokenizer.eos_token_id": model.eos_token_id, "tokenizer.pad_token_id": model.pad_token_id,
        "tokenizer.chat_template_sha256": model.chat_template_sha256,
        "prompt.label_id_to_text": {str(k): v for k, v in ds.label_id_to_text.items()},
        "training_plan.max_length": exp.max_length,
        "training_plan.fallback_max_length": exp.fallback_max_length,
        "training_plan.padding": exp.padding_strategy, "training_plan.train_side": exp.train_padding_side,
        "training_plan.inference_side": exp.inference_padding_side, "training_plan.ignore_index": exp.ignore_index,
        "training_plan.loss": exp.loss_policy, "training_plan.supervise": ["label", "assistant_eos"],
        "training_plan.ignore": ["prompt", "newline_after_eos", "pad"],
    }
    for field, value in expected.items():
        _match(meta, field, value)
    for key, digest in (("prompt", ds.prompt_sha256), ("preprocessing", ds.preprocessing_sha256)):
        if _digest(meta.get(key)) != digest:
            raise ValueError(f"metadata.{key} khác SHA-256 đã xác minh.")
    for key, name in (("metadata_path", ds.metadata_path), ("checksums_path", ds.checksums_path)):
        if name not in meta["storage"].get("files", []):
            raise ValueError(f"{key} không thuộc danh mục metadata.")
    if (ds.text_field, ds.model_text_field, ds.label_field) != ("sentence", "sentence_model", "sentiment"):
        raise ValueError("Sai text_field, model_text_field hoặc label_field của UIT-VSFC v1.")
