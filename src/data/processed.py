"""Đọc và kiểm định UIT-VSFC v1 ngoại tuyến, không mã hóa lại văn bản."""

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from torch.utils.data import Dataset

from ..config import ResolvedConfig, find_project_root, read_json, validate_metadata

MODEL_DIR = "qwen2_5_3b_instruct"
# Các đoạn đã xác minh ở Notebook 02, riêng cho tokenizer của v1.
LABEL_IDS = ((45351, 124634, 129541), (1282, 2185, 128439), (51, 125531, 129541))
NEWLINE = 198
TEXT = pa.schema([
    ("original_index", pa.int64()), ("sentence", pa.string()),
    ("sentence_audit", pa.string()), ("sentence_model", pa.string()),
    ("sentiment", pa.int32()), ("topic", pa.int32()),
])
COMMON = [
    ("original_index", pa.int64()), ("input_ids", pa.list_(pa.int32())),
    ("attention_mask", pa.list_(pa.int8())),
]
LENGTHS = [("prompt_length", pa.int32()), ("sequence_length", pa.int32())]
SCHEMAS = {
    "text/train.parquet": TEXT,
    "text/validation.parquet": TEXT,
    "text/train_conflicts.parquet": TEXT,
    f"{MODEL_DIR}/train.parquet": pa.schema(
        COMMON + [("labels", pa.list_(pa.int32()))] + LENGTHS
        + [("completion_length", pa.int32()), ("supervised_token_count", pa.int32())]
    ),
    f"{MODEL_DIR}/validation.parquet": pa.schema(COMMON + LENGTHS),
}


class TokenDataset(Dataset):
    """Giữ bảng Arrow chưa đệm, trả bản sao Python độc lập mỗi lần truy cập."""

    def __init__(self, table: pa.Table) -> None:
        self._table = table

    def __len__(self) -> int:
        return self._table.num_rows

    def __getitem__(self, index: int) -> dict[str, Any]:
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self._table.slice(index, 1).to_pylist()[0]


@dataclass(frozen=True)
class ProcessedData:
    """Hai tập token và bảng tra nhãn chỉ thuộc Validation."""

    train: TokenDataset
    validation: TokenDataset
    validation_labels: dict[int, int]


def _verify_files(folder: Path) -> None:
    """Chỉ mở tên cố định của v1, không ghép đường dẫn lấy từ checksum."""
    payload = set(SCHEMAS) | {"metadata.json"}
    expected = payload | {"checksums.sha256", "text", MODEL_DIR}
    found = set()
    for directory in (folder, folder / "text", folder / MODEL_DIR):
        if directory.is_symlink() or directory.is_junction():
            raise ValueError(f"Liên kết không hợp lệ: {directory}")
        for path in directory.iterdir():
            if path.is_symlink() or path.is_junction():
                raise ValueError(f"Liên kết không hợp lệ: {path}")
            found.add(path.relative_to(folder).as_posix())
    if found != expected:
        raise ValueError(f"Sai danh sách tệp v1: {found ^ expected}")
    for name in payload | {"checksums.sha256"}:
        if not (folder / name).is_file():
            raise ValueError(f"Không phải tệp: {name}")

    hashes = {}
    for line in (folder / "checksums.sha256").read_text(encoding="utf-8").splitlines():
        digest, _, name = line.partition("  ")
        if name not in payload or name in hashes or not re.fullmatch("[a-f0-9]{64}", digest):
            raise ValueError(f"Mục checksum không hợp lệ hoặc trùng: {line!r}")
        hashes[name] = digest
    if hashes.keys() != payload:
        raise ValueError("Danh mục checksum thiếu tệp.")
    for name in sorted(payload):
        with (folder / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != hashes[name]:
                raise ValueError(f"Sai SHA-256: {name}")


def _read_table(path: Path, schema: pa.Schema) -> pa.Table:
    """Đối chiếu kiểu, thứ tự cột và giá trị null trước khi đọc từng mẫu."""
    with pq.ParquetFile(path) as source:
        if not source.schema_arrow.equals(schema):
            raise ValueError(f"Sai schema: {path}")
        table = source.read()
    table.validate(full=True)
    for column in table.columns:
        if column.null_count or (
            pa.types.is_list(column.type) and any(chunk.values.null_count for chunk in column.chunks)
        ):
            raise ValueError(f"Có null: {path}")
    return table


def _check_tokens(row: dict[str, Any], sentiment: int | None, config: ResolvedConfig,
                  vocab_size: int) -> None:
    """Kiểm tra ranh giới assistant và vùng giám sát theo hợp đồng v1."""
    ids = row["input_ids"]
    length, prompt = len(ids), row["prompt_length"]
    exp, model = config.experiment, config.model
    if not 0 < prompt <= length <= exp.max_length or row["sequence_length"] != length:
        raise ValueError("Sai prompt_length hoặc sequence_length.")
    if row["attention_mask"] != [1] * length or model.pad_token_id in ids:
        raise ValueError("Sai attention_mask hoặc có PAD trước khi đệm.")
    if min(ids) < 0 or max(ids) >= vocab_size:
        raise ValueError("input_ids ngoài miền tokenizer.")
    if ids[:3] != [151644, 8948, NEWLINE] or ids[prompt-5:prompt] != [
        model.eos_token_id, NEWLINE, 151644, 77091, NEWLINE
    ] or ids[:prompt].count(model.eos_token_id) != 2:
        raise ValueError("Sai khuôn prompt hoặc điểm bắt đầu assistant.")
    if sentiment is None:
        if prompt != length or "labels" in row:
            raise ValueError("Validation chỉ được chứa prompt.")
        return
    targets = [*LABEL_IDS[sentiment], model.eos_token_id]
    if ids[prompt:] != targets + [NEWLINE]:
        raise ValueError("Sai tên lớp, EOS hoặc xuống dòng.")
    if row["completion_length"] != length - prompt or row["supervised_token_count"] != len(targets):
        raise ValueError("Sai completion_length hoặc supervised_token_count.")
    if row["labels"] != [exp.ignore_index] * prompt + targets + [exp.ignore_index]:
        raise ValueError("Sai masking labels.")


def load_processed(config: ResolvedConfig, *, root: str | Path | None = None) -> ProcessedData:
    """Xác minh toàn bộ v1 trước khi trả hai Dataset theo đúng thứ tự nguồn."""
    base = find_project_root() if root is None else Path(root).resolve()
    ds = config.dataset
    if (ds.processed_dir, ds.metadata_path, ds.checksums_path) != (
        "data/processed/uit_vsfc/v1", "metadata.json", "checksums.sha256"
    ):
        raise ValueError("Sai đường dẫn UIT-VSFC v1.")
    folder = base / ds.processed_dir
    if folder.resolve() != folder:
        raise ValueError("Đường dẫn v1 đi qua liên kết.")
    _verify_files(folder)
    validate_metadata(config, root=base)
    meta = read_json(folder / ds.metadata_path)
    schemas = {name: {f.name: str(f.type) for f in schema} for name, schema in SCHEMAS.items()}
    if meta["storage"].get("schemas") != schemas or sorted(meta["storage"]["files"]) != sorted(
        [*SCHEMAS, ds.metadata_path, ds.checksums_path]
    ):
        raise ValueError("Sai schema hoặc danh sách tệp trong metadata.")
    vocab_size = meta["tokenizer"]["total_entries"]
    if type(vocab_size) is not int or vocab_size != 151665:
        raise ValueError("Sai tokenizer.total_entries của v1.")
    tables = {name: _read_table(folder / name, schema) for name, schema in SCHEMAS.items()}
    conflicts = tables["text/train_conflicts.parquet"]
    excluded = meta["preprocessing"]["conflict_indices"]
    if conflicts["original_index"].to_pylist() != excluded:
        raise ValueError("Sai original_index của train_conflicts.")
    dataset = meta["dataset"]
    if dataset["stored_sizes"] != {name: len(t) for name, t in tables.items() if name.startswith("text/")}:
        raise ValueError("Sai số dòng bảng văn bản.")
    splits = {}
    for split, size in (("train", 11426), ("validation", 1583)):
        text = tables[f"text/{split}.parquet"]
        tokens = tables[f"{MODEL_DIR}/{split}.parquet"]
        indices = text["original_index"].to_pylist()
        expected = [i for i in range(size) if split != "train" or i not in excluded]
        if dataset["original_sizes"][split] != size or indices != expected or (
            tokens["original_index"].to_pylist() != indices
        ):
            raise ValueError(f"Sai original_index hoặc số mẫu {split}.")
        sentiments = text["sentiment"].to_pylist()
        counts = Counter(sentiments)
        if set(counts) != set(ds.label_id_to_text) or {
            str(k): v for k, v in counts.items()
        } != dataset["sentiment_counts"][split]:
            raise ValueError(f"Sai sentiment {split}.")
        stats = meta["tokenization"][split]
        lengths = tokens["sequence_length"].to_pylist()
        if (stats["rows"], stats["tokens"], stats["max"], stats["attention"]) != (
            len(tokens), sum(lengths), max(lengths), sum(lengths)
        ):
            raise ValueError(f"Sai thống kê token {split}.")
        for pos, row in enumerate(tokens.to_pylist()):
            try:
                _check_tokens(row, sentiments[pos] if split == "train" else None, config, vocab_size)
            except ValueError as error:
                raise ValueError(f"{split} original_index={indices[pos]}: {error}") from error
        splits[split] = TokenDataset(tokens)
    validation = tables["text/validation.parquet"]
    labels = dict(zip(validation["original_index"].to_pylist(), validation["sentiment"].to_pylist(), strict=True))
    return ProcessedData(splits["train"], splits["validation"], labels)
