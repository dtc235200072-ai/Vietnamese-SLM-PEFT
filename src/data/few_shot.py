"""Chọn ví dụ từ Train v1 và mã hóa truy vấn E0 bằng danh mục đã khóa."""

from collections import Counter
from dataclasses import dataclass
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


MANIFEST_SHA256 = "96d51705bfb4cf094b5cce147926ce5e64bfffe88d3328715315588e36e624f6"
INDICES = (11194, 4614, 373, 1916, 4122)


@dataclass(frozen=True)
class PromptContext:
    """Chỉ lưu các trường cần dùng từ năm ví dụ Train đã khóa."""

    system: str
    user: str
    examples: tuple[str, ...]
    audit_keys: frozenset[str]

    def messages(self, sentence_model: str, *, zero_shot: bool = False) -> list[dict]:
        """Nhận duy nhất văn bản truy vấn, giữ nguyên cả dấu xuống dòng."""
        require(isinstance(sentence_model, str) and bool(sentence_model.strip()), "Truy vấn rỗng.")
        messages = [{"role": "system", "content": self.system}]
        if not zero_shot:
            for sentence, label in zip(self.examples, ORDER, strict=True):
                messages.append({"role": "user", "content": self.user.format(sentence=sentence)})
                messages.append({"role": "assistant", "content": LABELS[label]})
        messages.append({"role": "user", "content": self.user.format(sentence=sentence_model)})
        return messages

    def validate(self, messages: list[dict], query: str, *, zero_shot: bool = False) -> None:
        """Đối chiếu từng lượt với nguồn, kể cả vị trí kết thúc hội thoại."""
        examples = () if zero_shot else self.examples
        roles = ["system"] + ["user", "assistant"] * (0 if zero_shot else 5) + ["user"]
        require([m["role"] for m in messages] == roles and all(
            set(m) == {"role", "content"} for m in messages), "Sai cấu trúc hội thoại.")
        require(messages[0]["content"] == self.system and
                [m["content"] for m in messages[1::2]] ==
                [self.user.format(sentence=s) for s in (*examples, query)] and
                [m["content"] for m in messages[2::2]] ==
                ([] if zero_shot else [LABELS[i] for i in ORDER]), "Sai nội dung hoặc thứ tự.")


def load_prompt_context() -> PromptContext:
    """Đọc đúng index đã khóa, không lấy mẫu lại theo truy vấn."""
    require(MANIFEST.resolve() == MANIFEST, "Liên kết manifest không hợp lệ.")
    raw = MANIFEST.read_bytes()
    require(digest(raw) == MANIFEST_SHA256, "Sai SHA-256 manifest.")
    examples = json.loads(raw)["examples"]
    train = {row["original_index"]: row for row in load_train()}
    sentences, keys = [], set()
    for index, label, entry in zip(INDICES, ORDER, examples, strict=True):
        row = train[index]
        require(entry["original_index"] == index and row["sentiment"] == entry["sentiment"] == label
                and entry["label_text"] == LABELS[label], "Sai ví dụ đã khóa.")
        for field in ("sentence_model", "sentence_audit"):
            require(digest(row[field].encode()) == entry[field + "_sha256"], f"Sai {field} ở {index}.")
        sentences.append(row["sentence_model"])
        keys.add(row["sentence_audit"])
    require(len(keys) == 5, "Trùng nội dung ví dụ.")
    data = (DATA / "metadata.json").read_bytes()
    require(digest(data) == METADATA_SHA256, "Sai metadata v1.")
    prompt = json.loads(data)["prompt"]
    return PromptContext(prompt["system"], prompt["user"], tuple(sentences), frozenset(keys))


def encode_query(tokenizer, context: PromptContext, sentence_model: str, *,
                 zero_shot: bool = False) -> dict[str, list[int]]:
    """Mã hóa một lần bằng khuôn chính thức. Kiểm tra độc lập trên chuỗi đã kết xuất."""
    messages = context.messages(sentence_model, zero_shot=zero_shot)
    context.validate(messages, sentence_model, zero_shot=zero_shot)
    result = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           return_dict=True, padding=False, truncation=False)
    require(set(result) == {"input_ids", "attention_mask"}, "Có trường ngoài đầu vào sinh.")
    ids = result["input_ids"]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    require(ids == tokenizer.encode(rendered, add_special_tokens=False, padding=False, truncation=False)
            and tokenizer.decode(ids, skip_special_tokens=False,
                                 clean_up_tokenization_spaces=False) == rendered,
            "Mất nội dung, cắt chuỗi hoặc thêm token đặc biệt.")
    special = set(tokenizer.all_special_ids)
    require(result["attention_mask"] == [1] * len(ids)
            and [i for i in ids if i in special] == [151644, 151645] * len(messages) + [151644]
            and ids[-5:] == [151645, 198, 151644, 77091, 198], "Sai token điều khiển hoặc mask.")
    # Chỉ kiểm tra các ranh giới đã có trong kết quả, không tự ghép prompt Qwen.
    starts = [i for i, value in enumerate(ids) if value == 151644]
    role_ids = {"system": 8948, "user": 872, "assistant": 77091}
    for message, start, stop in zip(messages, starts[:-1], starts[1:], strict=True):
        require(ids[start+1:start+3] == [role_ids[message["role"]], 198]
                and ids[stop-2:stop] == [151645, 198]
                and tokenizer.decode(ids[start+3:stop-2], clean_up_tokenization_spaces=False)
                == message["content"], "Sai vai trò hoặc nội dung đã mã hóa.")
    return dict(result)
