"""Chọn và kiểm định danh mục E0 5-shot từ duy nhất bảng văn bản Train v1."""

from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
import platform
import random
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed/uit_vsfc/v1"
MANIFEST = ROOT / "configs/few_shot/uit_vsfc_v1_5shot_seed42.json"
TRAIN = "text/train.parquet"
TRAIN_SHA256 = "c96642d05fdc68a0f89d683300603bc9c80438eb2cc49e4e0a95becc878608e5"
METADATA_SHA256 = "0f4f5c962e5b27c1a19fbc0c9ca9fc9368f54f5bbcb662a3bff5ba83588c5024"
REVISION = "2d76906157232f87e9883fa37ebfc91ffdee1f83"
LABELS = ("Tiêu cực", "Trung tính", "Tích cực")
TRAIN_COUNTS = (5324, 458, 5642)
CONFLICTS = {11293, 11417}
ORDER = (0, 2, 1, 0, 2)
SEED = 42


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_train() -> list[dict]:
    """Xác minh đúng các byte sẽ đọc, không gọi bộ nạp chung cho nhiều tập."""
    import pyarrow.parquet as pq

    def read_local(name: str) -> bytes:
        path = DATA / name
        require(path.resolve() == path, f"Đường dẫn liên kết không hợp lệ ở {name}")
        return path.read_bytes()

    checksums = read_local("checksums.sha256").decode("utf-8").splitlines()

    def verified(name: str, expected: str) -> bytes:
        entries = [line for line in checksums if line.endswith("  " + name)]
        data = read_local(name)
        require(entries == [expected + "  " + name] and digest(data) == expected,
                f"Sai SHA-256 hoặc danh mục checksum của {name}")
        return data

    meta = json.loads(verified("metadata.json", METADATA_SHA256))
    ds = meta["dataset"]
    require(meta["version"] == "v1" and ds["name"] == "UIT-VSFC" and ds["revision"] == REVISION
            and ds["stored_sizes"][TRAIN] == sum(TRAIN_COUNTS)
            and ds["sentiment_counts"]["train"] == dict(zip("012", TRAIN_COUNTS))
            and meta["prompt"]["label_id_to_text"] == dict(zip("012", LABELS))
            and set(meta["preprocessing"]["conflict_indices"]) == CONFLICTS,
            "Metadata không khớp hợp đồng Train v1.")
    source = BytesIO(verified(TRAIN, TRAIN_SHA256))
    columns = ["original_index", "sentence", "sentence_model", "sentence_audit", "sentiment"]
    rows = pq.ParquetFile(source).read(columns=columns).to_pylist()
    require(len(rows) == 11424 and {r["original_index"] for r in rows} == set(range(11426)) - CONFLICTS,
            "Sai số mẫu hoặc tập chỉ số Train.")
    require(Counter(r["sentiment"] for r in rows) == dict(enumerate(TRAIN_COUNTS)),
            "Sai phân bố nhãn Train.")
    return rows


def validate_candidates(rows: list[dict]) -> None:
    """Đối chiếu hai dạng chuẩn hóa của Notebook 02, không thay đổi văn bản."""
    indices, keys = set(), set()
    for row in rows:
        index, label = row["original_index"], row["sentiment"]
        require(type(index) is int and index >= 0 and index not in indices and index not in CONFLICTS,
                "Chỉ số không hợp lệ, trùng hoặc thuộc nhóm mâu thuẫn.")
        require(type(label) is int and label in (0, 1, 2), f"Sai nhãn ở index {index}")
        require(all(isinstance(row[k], str) and row[k].strip()
                    for k in ("sentence", "sentence_model", "sentence_audit")),
                f"Văn bản không hợp lệ ở index {index}")
        raw = unicodedata.normalize("NFC", row["sentence"])
        model = re.sub(r"[\t \u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]+", " ", raw.strip())
        audit = re.sub(r"\s+([.,;:!?…])", r"\1", " ".join(raw.lower().split()))
        require((model, audit) == (row["sentence_model"], row["sentence_audit"]),
                f"Sai chuẩn hóa ở index {index}")
        require(audit not in keys, f"Trùng khóa đối chiếu ở index {index}")
        indices.add(index)
        keys.add(audit)


def select_examples(rows: list[dict]) -> list[dict]:
    """Giữ thứ tự trả về của ba lần lấy mẫu, không thử lại hoặc lọc độ dài."""
    validate_candidates(rows)
    pools = ([], [], [])
    for row in sorted(rows, key=lambda r: r["original_index"]):
        pools[row["sentiment"]].append(row)
    class_0, class_1, class_2 = pools
    require(len(class_0) >= 2 and len(class_1) >= 1 and len(class_2) >= 2,
            "Không đủ ứng viên cho phân bố 2/1/2.")
    rng = random.Random(SEED)
    negative = rng.sample(class_0, 2)
    neutral = rng.sample(class_1, 1)
    positive = rng.sample(class_2, 2)
    selected = [negative[0], positive[0], neutral[0], negative[1], positive[1]]
    require(tuple(r["sentiment"] for r in selected) == ORDER
            and len({r["original_index"] for r in selected}) == 5
            and len({r["sentence_audit"] for r in selected}) == 5,
            "Sai thứ tự, phân bố hoặc trùng ví dụ.")
    return selected


def build_manifest() -> dict:
    """Chỉ lưu thông tin truy vết, không đưa phản hồi vào danh mục."""
    selected = select_examples(load_train())
    examples = []
    for position, row in enumerate(selected, 1):
        label = row["sentiment"]
        examples.append({
            "position": position,
            "original_index": row["original_index"],
            "sentiment": label,
            "label_text": LABELS[label],
            "sentence_model_sha256": digest(row["sentence_model"].encode("utf-8")),
            "sentence_audit_sha256": digest(row["sentence_audit"].encode("utf-8")),
        })
    return {
        "schema_version": 1,
        "dataset": "UIT-VSFC",
        "dataset_revision": REVISION,
        "processed_version": "v1",
        "source_split": "train",
        "source_sha256": TRAIN_SHA256,
        "source_samples": sum(TRAIN_COUNTS),
        "source_class_counts": list(TRAIN_COUNTS),
        "selection_method": "fixed_stratified_without_replacement",
        "candidate_order": "original_index_ascending",
        "python_version": platform.python_version(),
        "rng": "random.Random (MT19937), random.sample",
        "few_shot_seed": SEED,
        "sampling_order": [0, 1, 2],
        "length_filter": None,
        "demonstrations": len(examples),
        "class_counts": [2, 1, 2],
        "presentation_order": list(ORDER),
        "examples": examples,
    }


def serialize(manifest: dict) -> bytes:
    """JSON UTF-8 không BOM, không xuống dòng để Git không chuyển đổi LF/CRLF."""
    return json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def check_manifest(path: Path, expected: dict) -> str:
    """So khớp từng byte với danh mục dựng lại từ nguồn đã kiểm định."""
    require(not path.is_symlink(), "Không đọc danh mục qua liên kết.")
    data = path.read_bytes()
    require(data == serialize(expected), "Danh mục khác bản tái lập từ Train v1.")
    return digest(data)


def create_manifest(path: Path, manifest: dict) -> str:
    """Chỉ tạo mới, kể cả khi tệp đã tồn tại có cùng nội dung."""
    data = serialize(manifest)
    require(path.parent.resolve() == path.parent.absolute(), "Thư mục đích có liên kết.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)
    return check_manifest(path, manifest)
