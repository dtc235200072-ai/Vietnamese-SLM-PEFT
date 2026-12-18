"""Kiểm tra cấu hình trên bản sao tạm và đối chiếu metadata v1 chỉ đọc."""

import json
import os
import tempfile
import unittest
from pathlib import Path

from src.config import (
    DatasetConfig, ExperimentConfig, ModelConfig, find_project_root,
    load_config, read_json, validate_metadata,
)

ROOT = Path(__file__).resolve().parents[1]
ENTRY = Path("configs/experiments/uit_vsfc_smoke.json")


class ConfigTests(unittest.TestCase):
    """Mỗi ca có một gốc tạm độc lập, không cần kho Git hoặc Parquet."""

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        (self.root / "requirements.txt").touch()
        (self.root / "notebooks").mkdir()
        self.entry = self.root / ENTRY
        self.exp = read_json(ROOT / ENTRY)
        self.ds = read_json(ROOT / self.exp["dataset_config"])
        self.model = read_json(ROOT / self.exp["model_config"])
        self.write(self.entry, self.exp)
        self.write(self.root / self.exp["dataset_config"], self.ds)
        self.write(self.root / self.exp["model_config"], self.model)

    @staticmethod
    def write(path: Path, data: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def copy_metadata(self) -> dict:
        """Tệp checksum rỗng chỉ đánh dấu đường dẫn trong kiểm thử schema."""
        folder = Path(self.ds["processed_dir"])
        self.meta_path = self.root / folder / self.ds["metadata_path"]
        meta = read_json(ROOT / folder / self.ds["metadata_path"])
        self.write(self.meta_path, meta)
        (self.root / folder / self.ds["checksums_path"]).touch()
        return meta

    def test_valid_without_data(self) -> None:
        config = load_config(self.entry)
        self.assertEqual(config.dataset.label_id_to_text, {0: "Tiêu cực", 1: "Trung tính", 2: "Tích cực"})
        self.assertIsNone(config.model.model_revision)
        self.assertEqual(json.loads(json.dumps(config.to_dict()))["experiment"], self.exp)
        self.assertEqual(config.to_dict()["dataset"], self.ds)
        self.assertFalse((self.root / self.exp["output_dir"]).exists())

    def test_missing_file(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_config(self.root / "absent.json")

    def test_invalid_json(self) -> None:
        for text in ("{", "null", "[]", '{"seed": 42,}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.entry.write_text(text, encoding="utf-8")
                load_config(self.entry)

    def test_duplicate_key(self) -> None:
        self.entry.write_text('{"nested":{"seed": 42, "seed": 99}}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "trùng lặp: seed"):
            read_json(self.entry)

    def test_non_finite(self) -> None:
        for text in ("NaN", "Infinity", "-Infinity", "1e999"):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "hữu hạn"):
                self.entry.write_text('{"seed":' + text + '}', encoding="utf-8")
                read_json(self.entry)

    def test_missing_or_extra_fields(self) -> None:
        for schema, values in ((DatasetConfig, self.ds), (ModelConfig, self.model),
                               (ExperimentConfig, self.exp)):
            key = next(iter(values))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                schema.model_validate({k: v for k, v in values.items() if k != key})
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "unknown"):
                schema.model_validate({**values, "unknown": 0})

    def test_integer_types(self) -> None:
        for key in ("seed", "data_seed", "allocation_seed", "few_shot_seed", "batch_size",
                    "max_length", "fallback_max_length", "ignore_index"):
            for bad in (True, False, 4.0, "4"):
                with self.subTest(key=key, bad=bad), self.assertRaisesRegex(ValueError, key):
                    ExperimentConfig.model_validate({**self.exp, key: bad})

    def test_invalid_limits(self) -> None:
        for key, bad_values in {
            "max_length": [-1, 0], "fallback_max_length": [-1, 0, 256, 300],
            "batch_size": [0, -1], "seed": [-1, 2**32], "data_seed": [-1, 2**32],
            "allocation_seed": [-1], "few_shot_seed": [2**32],
        }.items():
            for bad in bad_values:
                with self.subTest(key=key, bad=bad), self.assertRaisesRegex(ValueError, key):
                    ExperimentConfig.model_validate({**self.exp, key: bad})

    def test_labels_and_metric(self) -> None:
        for labels in ({"0": "A", "1": "A", "2": "B"}, {"01": "A"}, {"1": "A", "2": "B"},
                       {"0": "Tích cực", "1": "Trung tính", "2": "Tiêu cực"}):
            with self.subTest(labels=labels), self.assertRaisesRegex(ValueError, "label_id_to_text"):
                DatasetConfig.model_validate({**self.ds, "label_id_to_text": labels})
        with self.assertRaisesRegex(ValueError, "primary_metric"):
            DatasetConfig.model_validate({**self.ds, "primary_metric": "accuracy"})

    def test_padding_and_paths(self) -> None:
        for key, value in (("padding_strategy", "fixed"), ("train_padding_side", "left"),
                           ("inference_padding_side", "right"), ("output_dir", "/tmp/run"),
                           ("model_config", "../model.json"), ("dataset_config", "C:/config.json")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                ExperimentConfig.model_validate({**self.exp, key: value})

    def test_offline_policy(self) -> None:
        for key, value in (("local_files_only", False), ("trust_remote_code", True),
                           ("eos_token_id", self.model["pad_token_id"])):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                ModelConfig.model_validate({**self.model, key: value})

    def test_root_and_notebooks(self) -> None:
        old = Path.cwd()
        self.addCleanup(os.chdir, old)
        for folder in (self.root, self.root / "notebooks"):
            os.chdir(folder)
            self.assertEqual(find_project_root(), self.root)
            self.assertEqual(load_config(ENTRY), load_config(self.entry))

    def test_metadata_compatible(self) -> None:
        self.copy_metadata()
        validate_metadata(load_config(self.entry), root=self.root)

    def test_incompatible_refs(self) -> None:
        self.copy_metadata()
        for filename, data, key, value in [
            (self.exp["dataset_config"], self.ds, "dataset_revision", "0" * 40),
            (self.exp["model_config"], self.model, "tokenizer_revision", "0" * 40),
            (self.exp["model_config"], self.model, "model_id", "Qwen/Other"),
            (self.exp["model_config"], self.model, "tokenizer_id", "Qwen/Other"),
            (ENTRY, self.exp, "ignore_index", -1),
            (ENTRY, self.exp, "max_length", 512),
        ]:
            path = self.root / filename
            with self.subTest(key=key):
                self.write(path, {**data, key: value})
                config = load_config(self.entry)
                with self.assertRaises(ValueError):
                    validate_metadata(config, root=self.root)
                self.write(path, data)

    def test_incompatible_metadata(self) -> None:
        config = load_config(self.entry)
        for group, key, value in [
            ("prompt", "system", "Khác"), ("preprocessing", "unicode", "NFD"),
            ("training_plan", "supervise", ["label"]), ("training_plan", "train_side", "left"),
            ("tokenizer", "chat_template_sha256", "0" * 64), ("storage", "padded", True),
        ]:
            with self.subTest(key=key):
                meta = self.copy_metadata()
                meta[group][key] = value
                self.write(self.meta_path, meta)
                with self.assertRaisesRegex(ValueError, group):
                    validate_metadata(config, root=self.root)

    def test_stable_hash(self) -> None:
        before = load_config(self.entry).research_hash()
        self.assertRegex(before, r"^[a-f0-9]{64}$")
        self.write(self.entry, dict(reversed(self.exp.items())))
        self.assertEqual(before, load_config(self.entry).research_hash())
        self.write(self.entry, {**self.exp, "output_dir": "results/other"})
        self.assertEqual(before, load_config(self.entry).research_hash())
        self.write(self.entry, {**self.exp, "data_seed": 43})
        self.assertNotEqual(before, load_config(self.entry).research_hash())
