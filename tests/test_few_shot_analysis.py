"""Kiểm thử CPU bằng mảng nhỏ, không phụ thuộc kho kết quả cục bộ."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score

from scripts import analyze_uit_vsfc_few_shot as analysis


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.y = np.array([0, 0, 1, 1, 2, 2])
        self.z = np.array([0, 1, 2, 1, 0, 2])
        self.f = np.array([0, 0, 0, 2, 0, -1])
        self.rows = [dict(original_index=i, true_id=i, predicted_id=i) for i in range(3)]

    def test_align_by_index(self):
        y, z, f = analysis.align(self.rows, self.rows[::-1], 3)
        for array in (y, z, f):
            np.testing.assert_array_equal(array, [0, 1, 2])

    def test_duplicate_missing_and_range(self):
        for bad in (self.rows[:2], self.rows[:2] + self.rows[:1],
                    [*self.rows[:2], dict(self.rows[2], original_index=-1)]):
            with self.assertRaises(ValueError):
                analysis.align(self.rows, bad, 3)

    def test_disagreeing_references(self):
        with self.assertRaises(ValueError):
            analysis.align(self.rows, [dict(self.rows[0], true_id=2), *self.rows[1:]], 3)

    def test_invalid_stays_in_denominator(self):
        matrix = analysis.confusion(self.y, self.f)
        self.assertEqual(matrix.tolist(), [[2, 0, 0, 0], [1, 0, 1, 0], [1, 0, 0, 1]])
        s = analysis.scores(matrix)
        self.assertAlmostEqual(s["accuracy"], 2/6)
        for average in ("macro", "weighted"):
            self.assertAlmostEqual(s[average + "_f1"], f1_score(
                self.y, self.f, labels=[0, 1, 2], average=average, zero_division=0))

    def test_missing_class(self):
        s = analysis.scores(analysis.confusion(np.array([1]), np.array([1])))
        self.assertAlmostEqual(s["macro_f1"], 1/3)
        self.assertEqual(s["weighted_f1"], 1)
        np.testing.assert_array_equal(s["f1"], [0, 1, 0])

    def test_invalid_domain(self):
        for pred in (self.y[:-1], self.y + 1, self.y - 2):
            with self.assertRaises(ValueError):
                analysis.confusion(self.y, pred)

    def test_pair_partition_and_direction(self):
        groups, changes = analysis.paired(self.y, self.z, self.f)
        self.assertEqual(groups[0], [1, 2, 1, 2, 2, 4, 1])
        np.testing.assert_array_equal(np.sum(groups[1:], axis=0), groups[0])
        self.assertEqual(changes[2, 3], 1)
        self.assertEqual(changes[3, 2], 0)
        self.assertEqual(changes.trace(), 2)

    def test_exact_two_sided(self):
        self.assertEqual(analysis.mcnemar(0, 0), 1)
        for a, b in ((0, 5), (2, 3), (9, 9), (86, 68)):
            self.assertAlmostEqual(analysis.mcnemar(a, b), binomtest(a, a+b).pvalue)
            self.assertEqual(analysis.mcnemar(a, b), analysis.mcnemar(b, a))

    def test_paired_resampling(self):
        ci, missing = analysis.bootstrap(self.y, self.z, self.z, 103)
        np.testing.assert_array_equal(ci, np.zeros((6, 2)))
        self.assertGreater(missing, 0)

    def test_percentiles_and_order(self):
        rng = np.random.default_rng(42)
        values = []
        for _ in range(103):
            ix = rng.integers(0, len(self.y), len(self.y), dtype=np.int64)
            y = self.y[ix]
            scores = []
            for pred in (self.z[ix], self.f[ix]):
                f1 = f1_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
                scores.append(np.array([f1.mean(), (y == pred).mean(), f1[y].mean(), *f1]))
            values.append(scores[1] - scores[0])
        ci, _ = analysis.bootstrap(self.y, self.z, self.f, 103)
        np.testing.assert_allclose(ci, np.percentile(values, [2.5, 97.5], axis=0).T, atol=1e-12)

    def test_research_hash(self):
        cfg = dict(experiment=dict(experiment_id="a", seed=42), dataset=dict(
            processed_dir="x", checksums_path="y", metadata_path="z"))
        h = analysis.research_hash(cfg)
        cfg["experiment"]["experiment_id"] = "b"
        self.assertEqual(h, analysis.research_hash(cfg))
        cfg["experiment"]["seed"] = 43
        self.assertNotEqual(h, analysis.research_hash(cfg))

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            last = folder / analysis.FIGURES[-1]
            last.write_bytes(b"cu")
            with self.assertRaises(FileExistsError):
                analysis.render({}, folder)
            self.assertEqual(list(folder.iterdir()), [last])
            self.assertEqual(last.read_bytes(), b"cu")
