"""Kiểm tra bản v1 chính thức chỉ đọc và các bản sao tạm bị làm sai."""

import hashlib
import json
import shutil
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from src.config import load_config
from src.data.processed import load_processed, _check_tokens

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config("configs/experiments/uit_vsfc_smoke.json", root=ROOT)
RELATIVE = Path(CONFIG.dataset.processed_dir)


class ProcessedTests(unittest.TestCase):
    """Đối chiếu quan hệ giữa các bảng và tính độc lập của từng lần đọc."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.data = load_processed(CONFIG, root=ROOT)

    def test_split_indices(self) -> None:
        self.assertEqual(len(self.data.train), 11424)
        self.assertEqual(len(self.data.validation), 1583)
        self.assertEqual(self.data.train[11293]["original_index"], 11294)
        self.assertEqual(self.data.train[11416]["original_index"], 11418)
        with self.assertRaises(IndexError):
            self.data.validation[1583]

    def test_validation_references(self) -> None:
        text = pq.read_table(ROOT / RELATIVE / "text/validation.parquet")
        for pos, row in enumerate(text.to_pylist()):
            item = self.data.validation[pos]
            self.assertNotIn("labels", item)
            self.assertNotIn("sentiment", item)
            self.assertEqual(item["original_index"], row["original_index"])
            self.assertEqual(self.data.validation_labels[item["original_index"]], row["sentiment"])

    def test_isolation(self) -> None:
        row = self.data.train[0]
        snapshot = deepcopy(row)
        for key in ("labels", "input_ids", "attention_mask"):
            self.assertIs(type(row[key][0]), int)
            row[key].clear()
        self.assertEqual(self.data.train[0], snapshot)

    def test_invalid_sequences(self) -> None:
        label = pq.read_table(ROOT / RELATIVE / "text/train.parquet")["sentiment"][0].as_py()
        for field, index, value in [
            ("sequence_length", None, 0), ("prompt_length", None, 0),
            ("completion_length", None, 0), ("supervised_token_count", None, 0),
            ("attention_mask", 0, 0), ("input_ids", 0, 151665),
            ("input_ids", 1, CONFIG.model.pad_token_id), ("labels", 0, 1),
            ("labels", -2, -100), ("input_ids", -2, 1), ("input_ids", -1, 1),
            ("labels", -1, 198), ("input_ids", -5, 1),
        ]:
            row = self.data.train[0]
            if index is None:
                row[field] = value
            else:
                row[field][index] = value
            with self.subTest(field=field, index=index), self.assertRaises(ValueError):
                _check_tokens(row, label, CONFIG, 151665)


class CorruptionTests(unittest.TestCase):
    """Mỗi phép sửa chỉ tác động đến bản sao riêng trong thư mục tạm."""

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.folder = shutil.copytree(ROOT / RELATIVE, self.root / RELATIVE)
        self.manifest = self.folder / "checksums.sha256"

    def refresh_hash(self, path: Path) -> None:
        name = path.relative_to(self.folder).as_posix()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines = self.manifest.read_text(encoding="utf-8").splitlines()
        lines = [f"{digest}  {name}" if line.endswith("  " + name) else line for line in lines]
        self.manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def test_checksum(self) -> None:
        (self.folder / "metadata.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            load_processed(CONFIG, root=self.root)

    def test_missing_file(self) -> None:
        (self.folder / "text/train.parquet").unlink()
        with self.assertRaisesRegex(ValueError, "train.parquet"):
            load_processed(CONFIG, root=self.root)

    def test_bad_manifest(self) -> None:
        lines = self.manifest.read_text(encoding="utf-8").splitlines()
        for name in ("/abs", "C:/abs", "../outside", "text/../metadata.json",
                     "text/test.parquet", "text/train.parquet", ""):
            changed = lines[1:] + ([lines[0][:66] + name] if name else [])
            self.manifest.write_text("\n".join(changed), encoding="utf-8")
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "checksum"):
                load_processed(CONFIG, root=self.root)

    def test_metadata_after_rehash(self) -> None:
        path = self.folder / "metadata.json"
        meta = json.loads(path.read_text(encoding="utf-8"))
        meta["tokenizer"]["revision"] = "0" * 40
        path.write_text(json.dumps(meta), encoding="utf-8")
        self.refresh_hash(path)
        with self.assertRaisesRegex(ValueError, "tokenizer.revision"):
            load_processed(CONFIG, root=self.root)

    def test_parquet_after_rehash(self) -> None:
        path = self.folder / "text/validation.parquet"
        table = pq.read_table(path)
        for issue, changed in [
            ("schema", table.drop(["topic"])),
            ("original_index", table.set_column(0, "original_index", pa.array([0] * len(table)))),
        ]:
            pq.write_table(changed, path, compression="zstd")
            self.refresh_hash(path)
            with self.subTest(issue=issue), self.assertRaisesRegex(ValueError, issue):
                load_processed(CONFIG, root=self.root)
