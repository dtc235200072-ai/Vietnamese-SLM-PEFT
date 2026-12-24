"""Kiểm tra hoán vị CPU và offset đã xác nhận, chỉ dùng vị trí tổng hợp."""

from dataclasses import replace
import unittest

import torch

from src.e1_config import load_e1
from src.training.sampler import EpochSampler


class SamplerTests(unittest.TestCase):
    def test_full_epochs(self):
        exp = load_e1().experiment
        def order(epoch):
            return list(EpochSampler(exp.plan.train_samples, exp.data_seed, epoch, exp.dataset_fingerprint))
        first, second = order(0), order(1)
        self.assertEqual(len(set(first)), 11424)
        self.assertEqual(sorted(first), list(range(11424)))
        self.assertEqual(sorted(second), sorted(first))
        self.assertNotEqual(first, second)
        self.assertEqual(first, order(0))
        self.assertEqual(second, order(1))

    def test_offset_and_indices(self):
        source = [5, 10, 12, 26, 33]
        sampler = EpochSampler(5, 42, 2, "fixture")
        batches = list(sampler.loader(source, 2, tuple))
        self.assertEqual([len(b) for b in batches], [2, 2, 1])
        self.assertEqual(sorted(x for b in batches for x in b), source)
        self.assertEqual(sampler.state.offset, 0)
        for offset in (2, 4, 5):
            state = replace(sampler.state, offset=offset)
            restored = EpochSampler(5, 42, 2, "fixture", state)
            self.assertEqual(list(restored), list(sampler)[offset:])
            self.assertEqual(len(restored), 5-offset)

    def test_private_rng(self):
        before = torch.get_rng_state()
        sampler = EpochSampler(9, 30, 0, "fixture")
        for cursor in (sampler.state, replace(sampler.state, offset=4)):
            restored = EpochSampler(9, 30, 0, "fixture", cursor)
            list(restored.loader(list(range(9)), 2, tuple))
        self.assertTrue(torch.equal(torch.get_rng_state(), before))

    def test_incompatible(self):
        saved = EpochSampler(5, 42, 0, "fixture").state
        for key, value in (("offset", -1), ("offset", 6), ("offset", True), ("size", 6),
                           ("epoch", 1), ("data_seed", 43), ("fingerprint", "other"),
                           ("permutation_sha256", "x")):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                EpochSampler(5, 42, 0, "fixture", replace(saved, **{key: value}))

    def test_invalid_loader(self):
        sampler = EpochSampler(5, 42, 1, "fixture")
        for size, kwargs in ((4, {}), (5, {"drop_last": True}), (5, {"num_workers": 1})):
            with self.assertRaises(ValueError):
                sampler.loader(list(range(size)), 2, tuple, **kwargs)
