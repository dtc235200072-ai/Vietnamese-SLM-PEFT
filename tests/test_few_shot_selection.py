"""Kiểm thử lựa chọn và khóa danh mục bằng dữ liệu giả lập, không đọc tập đánh giá."""

from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from src.data import few_shot as fs


def candidates():
    rows = []
    for i in range(30):
        text = f"Phản hồi giả lập {i:03d} !"
        rows.append(dict(original_index=100 + 3 * i, sentiment=i % 3, sentence=text,
                         sentence_model=text, sentence_audit=text.lower().replace(" !", "!")))
    return rows


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.rows = candidates()

    def test_repeatable(self):
        self.assertEqual(fs.select_examples(self.rows), fs.select_examples(self.rows))

    def test_input_order(self):
        before = deepcopy(self.rows)
        self.assertEqual(fs.select_examples(self.rows), fs.select_examples(self.rows[::-1]))
        self.assertEqual(self.rows, before)

    def test_three_draws_in_order(self):
        pools = [self.rows[i::3] for i in range(3)]
        rng = random.Random(42)
        a, b = rng.sample(pools[0], 2)
        (c,) = rng.sample(pools[1], 1)
        d, e = rng.sample(pools[2], 2)
        self.assertEqual(fs.select_examples(self.rows), [a, d, c, b, e])

    def test_counts_and_order(self):
        labels = [r["sentiment"] for r in fs.select_examples(self.rows)]
        self.assertEqual(len(labels), 5)
        self.assertEqual(Counter(labels), {0: 2, 1: 1, 2: 2})
        self.assertEqual(labels, [0, 2, 1, 0, 2])

    def test_distinct(self):
        selected = fs.select_examples(self.rows)
        for key in ("original_index", "sentence_audit"):
            self.assertEqual(len({r[key] for r in selected}), 5)

    def test_duplicate_key(self):
        self.rows[1].update(sentence="phản hồi giả lập 000!", sentence_model="phản hồi giả lập 000!",
                            sentence_audit=self.rows[0]["sentence_audit"])
        with self.assertRaisesRegex(ValueError, "Trùng khóa"):
            fs.select_examples(self.rows)

    def test_indices(self):
        for index in (103, 11293, 11417, -1, True):
            with self.subTest(index=index), self.assertRaises(ValueError):
                fs.select_examples([dict(self.rows[0], original_index=index), *self.rows[1:]])

    def test_invalid_label(self):
        for label in (-1, 3, True, "1", None):
            with self.subTest(label=label), self.assertRaises(ValueError):
                fs.select_examples([dict(self.rows[0], sentiment=label), *self.rows[1:]])

    def test_empty_text(self):
        for key in ("sentence", "sentence_audit", "sentence_model"):
            for value in ("", " \t\n", None):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    fs.select_examples([{**self.rows[0], key: value}, *self.rows[1:]])

    def test_normalization(self):
        for key in ("sentence_audit", "sentence_model"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                fs.select_examples([{**self.rows[0], key: "khác"}, *self.rows[1:]])

    def test_insufficient(self):
        for label in range(3):
            with self.subTest(label=label), self.assertRaises(ValueError):
                fs.select_examples([r for r in self.rows if r["sentiment"] != label])

    def test_no_length_filter(self):
        rows = self.rows[:4] + self.rows[5:6]
        text = "rất dài " * 1000 + "kết thúc"
        rows[1].update(sentence=text, sentence_model=text, sentence_audit=text)
        self.assertIn(rows[1], fs.select_examples(rows))

    def test_global_random(self):
        state = random.getstate()
        fs.select_examples(self.rows)
        self.assertEqual(state, random.getstate())


class ManifestTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "manifest.json"
        self.rows = candidates()
        with patch.object(fs, "load_train", return_value=self.rows):
            self.expected = fs.build_manifest()

    def reject(self, altered):
        data = fs.serialize(altered)
        self.path.write_bytes(data)
        with self.assertRaises(ValueError):
            fs.check_manifest(self.path, self.expected)
        self.assertEqual(self.path.read_bytes(), data)

    def test_checksum(self):
        for key in ("sentence_model_sha256", "sentence_audit_sha256"):
            altered = deepcopy(self.expected)
            altered["examples"][0][key] = "0" * 64
            self.reject(altered)

    def test_wrong_order(self):
        altered = deepcopy(self.expected)
        altered["examples"].reverse()
        self.reject(altered)

    def test_wrong_source(self):
        for key, value in (("source_sha256", "0" * 64), ("source_split", "other"),
                           ("processed_version", "v2")):
            self.reject({**self.expected, key: value})

    def test_no_overwrite(self):
        sha = fs.create_manifest(self.path, self.expected)
        original = self.path.read_bytes()
        self.assertEqual(sha, hashlib.sha256(original).hexdigest())
        self.assertEqual(fs.check_manifest(self.path, self.expected), sha)
        with self.assertRaises(FileExistsError):
            fs.create_manifest(self.path, {})
        self.assertEqual(self.path.read_bytes(), original)

    def test_check_missing(self):
        with self.assertRaises(FileNotFoundError):
            fs.check_manifest(self.path, self.expected)
        self.assertFalse(self.path.exists())

    def test_no_text(self):
        data = fs.serialize(self.expected).decode("utf-8")
        for position, example in enumerate(self.expected["examples"], 1):
            self.assertEqual(example["position"], position)
            self.assertEqual(set(example), {"position", "original_index", "sentiment", "label_text",
                                            "sentence_model_sha256", "sentence_audit_sha256"})
            row = next(r for r in self.rows if r["original_index"] == example["original_index"])
            for field in ("sentence_model", "sentence_audit"):
                self.assertNotIn(row[field], data)
                self.assertEqual(example[field + "_sha256"], hashlib.sha256(row[field].encode()).hexdigest())

    def test_canonical_json(self):
        data = fs.serialize(self.expected)
        self.assertEqual(data, fs.serialize(dict(reversed(list(self.expected.items())))))
        self.assertEqual(json.loads(data.decode("utf-8")), self.expected)
        self.assertIn("Trung tính".encode(), data)
        self.assertNotIn(b"\n", data)
        self.path.write_bytes(data + b"\n")
        with self.assertRaises(ValueError):
            fs.check_manifest(self.path, self.expected)

    def test_corrupt_source(self):
        base = self.path.parent
        (base / "checksums.sha256").write_text(
            fs.METADATA_SHA256 + "  metadata.json\n" + fs.TRAIN_SHA256 + "  text/train.parquet\n",
            encoding="utf-8")
        (base / "metadata.json").write_bytes((fs.DATA / "metadata.json").read_bytes())
        (base / "text").mkdir()
        (base / fs.TRAIN).write_bytes(b"invalid")
        with patch.object(fs, "DATA", base), self.assertRaisesRegex(ValueError, "SHA-256"):
            fs.load_train()

    def test_light_import(self):
        subprocess.run([sys.executable, "-B", "-c",
                        "import sys; from scripts import select_uit_vsfc_few_shot; "
                        "from src.data import few_shot; "
                        "assert not {'torch','transformers','tokenizers','bitsandbytes'} & set(sys.modules)"],
                       cwd=fs.ROOT, check=True)


class LockedSelectionTests(unittest.TestCase):
    """Kiểm tra tích hợp chỉ đọc Train v1 và danh mục đã khóa."""

    def test_locked_train_selection(self):
        state = random.getstate()
        manifest = fs.build_manifest()
        self.assertEqual(state, random.getstate())
        self.assertEqual([e["original_index"] for e in manifest["examples"]],
                         [11194, 4614, 373, 1916, 4122])
        self.assertEqual(fs.check_manifest(fs.MANIFEST, manifest),
                         "96d51705bfb4cf094b5cce147926ce5e64bfffe88d3328715315588e36e624f6")
