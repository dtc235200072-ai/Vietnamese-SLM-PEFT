"""Kiểm định phân loại bằng ví dụ thủ công và dự đoán mô phỏng trên Validation."""

import json
import random
import unicodedata
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score

from src.config import load_config
from src.data.processed import load_processed
from src.evaluation.classification import evaluate_ids, evaluate_texts, parse_completion

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config("configs/experiments/uit_vsfc_smoke.json", root=ROOT)
DATASET = CONFIG.dataset


class CompletionTests(unittest.TestCase):
    """Chỉ nhận tên lớp sau ba phép chuẩn hóa được phép."""

    def test_unicode(self) -> None:
        for i, name in enumerate(["Tiêu cực", "Trung tính", "Tích cực"]):
            for form in ("NFC", "NFD"):
                self.assertEqual(parse_completion(unicodedata.normalize(form, name), DATASET), i)

    def test_case_and_outer_space(self) -> None:
        for text in (" tích cực ", "TÍCH CỰC", "\n\tTíCh CựC  "):
            self.assertEqual(parse_completion(text, DATASET), 2)

    def test_invalid_text(self) -> None:
        for text in ("Tích cực.", "Tôi nghĩ là tích cực", "Tích cực hoặc tiêu cực", "tich cuc",
                     "0", "1", "2", "", " \n", "Tích  cực", "Phản hồi: tốt\nTích cực"):
            with self.subTest(text=text):
                self.assertEqual(parse_completion(text, DATASET), -1)

    def test_type_errors(self) -> None:
        for value in (False, 2, None, b"", np.nan, [], {}):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_completion(value, DATASET)
        with self.assertRaises(TypeError):
            evaluate_texts([2], "Tích cực", DATASET)
        with self.assertRaises(TypeError):
            evaluate_texts([2], [2], DATASET)

    def test_text_interface(self) -> None:
        texts = [" Tiêu cực ", "TRUNG TÍNH", "Tích cực.", "Tích cực"]
        original = texts.copy()
        result = evaluate_texts([0, 1, 2, 2], texts, DATASET)
        self.assertEqual(result["correct"], 3)
        self.assertEqual(result["invalid_count"], 1)
        self.assertEqual(texts, original)


class MetricTests(unittest.TestCase):
    """Đối chiếu công thức độc lập và các trường hợp biên."""

    def test_manual_example(self) -> None:
        result = evaluate_ids([0, 0, 1, 1, 2, 2], [0, 1, 1, -1, 2, 2], DATASET)
        self.assertEqual(result["confusion_matrix"], [[1, 1, 0, 0], [0, 1, 0, 1], [0, 0, 2, 0]])
        self.assertEqual(result["row_labels"], ["Tiêu cực", "Trung tính", "Tích cực"])
        self.assertEqual(result["column_labels"], result["row_labels"] + ["Không hợp lệ"])
        self.assertEqual((result["total"], result["correct"], result["invalid_count"]), (6, 4, 1))
        for key, expected in {"accuracy": 4/6, "macro_f1": 13/18, "weighted_f1": 13/18,
                              "macro_precision": 5/6, "macro_recall": 2/3, "invalid_rate": 1/6}.items():
            self.assertAlmostEqual(result[key], expected)
        for i, expected in enumerate([2/3, 1/2, 1]):
            self.assertAlmostEqual(result["per_class"][i]["f1"], expected)
            self.assertEqual(result["per_class"][i]["support"], 2)

    def test_perfect(self) -> None:
        result = evaluate_ids([0, 1, 2], [0, 1, 2], DATASET)
        for key in ("macro_precision", "macro_recall", "macro_f1", "accuracy", "weighted_f1"):
            self.assertEqual(result[key], 1)

    def test_all_wrong(self) -> None:
        result = evaluate_ids([0, 1, 2], [1, 2, 0], DATASET)
        self.assertEqual((result["accuracy"], result["macro_f1"], result["invalid_count"]), (0, 0, 0))

    def test_all_invalid(self) -> None:
        result = evaluate_texts([0, 1, 2], ["", "?", "2"], DATASET)
        self.assertEqual(result["confusion_matrix"], [[0, 0, 0, 1]] * 3)
        self.assertEqual((result["invalid_rate"], result["macro_f1"], result["accuracy"]), (1, 0, 0))

    def test_missing_reference_class(self) -> None:
        result = evaluate_ids([0, 2], [0, 2], DATASET)
        self.assertAlmostEqual(result["macro_f1"], 2/3)
        self.assertEqual(result["weighted_f1"], 1)
        self.assertEqual(result["per_class"][1]["support"], 0)

    def test_missing_prediction_class(self) -> None:
        result = evaluate_ids([0, 1, 2], [0, -1, 2], DATASET)
        neutral = result["per_class"][1]
        self.assertEqual([neutral[k] for k in ("precision", "recall", "f1", "support")], [0, 0, 0, 1])

    def test_imbalance(self) -> None:
        result = evaluate_ids([0] * 998 + [1, 2], [0] * 1000, DATASET)
        self.assertAlmostEqual(result["accuracy"], 0.998)
        self.assertAlmostEqual(result["macro_f1"], 1996 / 1998 / 3)

    def test_wrong_types(self) -> None:
        for bad in (True, False, np.bool_(False), 1.0, np.inf, -np.inf, np.nan, "0", None,
                    np.timedelta64(1, "D")):
            for a, b in (([bad], [0]), ([0], [bad])):
                with self.subTest(value=bad), self.assertRaises(TypeError):
                    evaluate_ids(a, b, DATASET)

    def test_out_of_range(self) -> None:
        for a, b in (([-1], [0]), ([3], [2]), ([1], [-2]), ([0], [3]), ([0], [2**64])):
            with self.assertRaises(ValueError):
                evaluate_ids(a, b, DATASET)

    def test_shape(self) -> None:
        for a, b in (([], []), ([0], []), ([0, 1], [0]), (np.array([[1]]), [1])):
            with self.assertRaises(ValueError):
                evaluate_ids(a, b, DATASET)
        with self.assertRaises(ValueError):
            evaluate_texts([0], ["", ""], DATASET)

    def test_numpy_json_and_immutability(self) -> None:
        actual = np.array([2, 0, 1], dtype=np.uint32)
        predicted = [np.int8(-1), np.int64(0), np.uint16(2)]
        before = actual.copy(), predicted.copy()
        result = evaluate_ids(actual, predicted, DATASET)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        np.testing.assert_array_equal(actual, before[0])
        self.assertEqual(predicted, before[1])

    def test_sklearn(self) -> None:
        actual = [0, 1, 1, 2, 2, 2, 2, 2]
        predicted = [0, 2, -1, 0, 1, 2, -1, 2]
        result = evaluate_ids(actual, predicted, DATASET)
        report = classification_report(actual, predicted, labels=[0, 1, 2], zero_division=0,
                                       output_dict=True)
        self.assertAlmostEqual(result["accuracy"], accuracy_score(actual, predicted))
        for item in result["per_class"]:
            for key in ("precision", "recall", "f1", "support"):
                self.assertAlmostEqual(item[key], report[str(item["id"])]["f1-score" if key == "f1" else key])
        for average in ("macro", "weighted"):
            self.assertAlmostEqual(result[average + "_f1"], f1_score(
                actual, predicted, labels=[0, 1, 2], average=average, zero_division=0
            ))


class ValidationTests(unittest.TestCase):
    """Dự đoán mô phỏng để kiểm tra module, không đo chất lượng mô hình."""

    @classmethod
    def setUpClass(cls) -> None:
        data = load_processed(CONFIG, root=ROOT)
        indices = [row["original_index"] for row in data.validation]
        cls.labels = [data.validation_labels[i] for i in indices]
        cls.references = data.validation_labels
        cls.indices = indices

    def test_simulations(self) -> None:
        self.assertEqual(len(self.labels), 1583)
        self.assertEqual([self.labels.count(i) for i in range(3)], [705, 73, 805])
        for predictions, accuracy, macro, invalid, matrix in [
            (self.labels.copy(), 1, 1, 0, [[705, 0, 0, 0], [0, 73, 0, 0], [0, 0, 805, 0]]),
            ([2] * 1583, 805/1583, 2*805/(1583+805)/3, 0,
             [[0, 0, 705, 0], [0, 0, 73, 0], [0, 0, 805, 0]]),
            ([-1] * 1583, 0, 0, 1, [[0, 0, 0, 705], [0, 0, 0, 73], [0, 0, 0, 805]]),
        ]:
            with self.subTest(accuracy=accuracy):
                result = evaluate_ids(self.labels, predictions, DATASET)
                self.assertAlmostEqual(result["accuracy"], accuracy)
                self.assertAlmostEqual(result["macro_f1"], macro)
                self.assertEqual(result["invalid_rate"], invalid)
                self.assertEqual(result["confusion_matrix"], matrix)
                self.assertEqual(sum(map(sum, matrix)), result["total"])
                self.assertEqual(list(map(sum, matrix)), [c["support"] for c in result["per_class"]])
                self.assertEqual(sum(r[-1] for r in matrix), result["invalid_count"])

    def test_shuffled_indices(self) -> None:
        order = list(range(len(self.indices)))
        random.Random(CONFIG.experiment.data_seed).shuffle(order)
        actual = [self.references[self.indices[pos]] for pos in order]
        predicted = [self.labels[pos] for pos in order]
        self.assertNotEqual(actual, self.labels)
        self.assertEqual(evaluate_ids(actual, predicted, DATASET)["correct"], 1583)
