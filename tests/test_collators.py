"""Kiểm tra đệm động bằng mẫu tổng hợp và toàn bộ hai tập v1."""

import random
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader

from src.config import load_config
from src.data.collators import GenerationCollator, TrainingCollator
from src.data.processed import load_processed
from src.utils.reproducibility import make_generator, seed_everything, seed_worker

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config("configs/experiments/uit_vsfc_smoke.json", root=ROOT)
EOS = CONFIG.model.eos_token_id
PAD = CONFIG.model.pad_token_id


class CollatorTests(unittest.TestCase):
    """Kiểm tra với cả trường hợp Trainer đã loại metadata."""

    def setUp(self) -> None:
        self.train = TrainingCollator(CONFIG)
        self.generate = GenerationCollator(CONFIG)
        self.rows = [
            {"input_ids": [10, 20, EOS, 198], "attention_mask": [1] * 4,
             "labels": [-100, 20, EOS, -100], "original_index": 7},
            {"input_ids": [11, 12, 21, EOS, 198], "attention_mask": [1] * 5,
             "labels": [-100, -100, 21, EOS, -100]},
        ]

    def test_training(self) -> None:
        original = deepcopy(self.rows)
        batch = self.train(self.rows)
        self.assertEqual(set(batch), {"input_ids", "attention_mask", "labels"})
        self.assertEqual(batch["input_ids"][0].tolist(), [10, 20, EOS, 198, PAD])
        self.assertEqual(batch["attention_mask"][0].tolist(), [1, 1, 1, 1, 0])
        self.assertEqual(batch["labels"][0].tolist(), [-100, 20, EOS, -100, -100])
        self.assertEqual(self.rows, original)

    def test_generation(self) -> None:
        original = deepcopy(self.rows)
        batch = self.generate(self.rows)
        self.assertEqual(set(batch), {"input_ids", "attention_mask"})
        self.assertEqual(batch["input_ids"][0].tolist(), [PAD, 10, 20, EOS, 198])
        self.assertEqual(batch["attention_mask"][0].tolist(), [0, 1, 1, 1, 1])
        self.assertEqual(self.rows, original)

    def test_one_sample(self) -> None:
        for collate in (self.train, self.generate):
            for key, tensor in collate(self.rows[1:]).items():
                self.assertEqual(tensor.tolist(), [self.rows[1][key]])
                self.assertEqual(tensor.dtype, torch.long)
                self.assertEqual(tensor.device.type, "cpu")

    def test_invalid_batches(self) -> None:
        for collate in (self.train, self.generate):
            for samples in ([], [None], [{}], [{"input_ids": [], "attention_mask": []}],
                            [{"input_ids": [True], "attention_mask": [1]}],
                            [{"input_ids": [3], "attention_mask": [0]}],
                            [{"input_ids": [3] * 257, "attention_mask": [1] * 257}]):
                with self.subTest(collate=type(collate).__name__), self.assertRaises((TypeError, ValueError)):
                    collate(samples)
        for labels in (None, [1], [-100] * 4, [2] * 4):
            with self.assertRaises(ValueError):
                self.train([{**self.rows[0], "labels": labels}])


class FullLoaderTests(unittest.TestCase):
    """Đối chiếu độc lập theo thứ tự Parquet, kể cả batch cuối."""

    def test_full_round_trip(self) -> None:
        exp = CONFIG.experiment
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        seed_everything(exp.seed)
        data = load_processed(CONFIG, root=ROOT)
        self.assertEqual(exp.batch_size, 4)
        for split, dataset, collate, expected in (
            ("train", data.train, TrainingCollator(CONFIG),
             (11424, 2856, 986454, 1117732, 131278, 246, 45696, 1072036)),
            ("validation", data.validation, GenerationCollator(CONFIG),
             (1583, 396, 127560, 144278, 16718, 232, 0, 0)),
        ):
            path = ROOT / CONFIG.dataset.processed_dir / "qwen2_5_3b_instruct" / f"{split}.parquet"
            reference = pq.read_table(path).to_pylist()
            loader = DataLoader(dataset, batch_size=exp.batch_size, shuffle=False, num_workers=0,
                                drop_last=False, collate_fn=collate, worker_init_fn=seed_worker,
                                generator=make_generator(exp.data_seed))
            count = batches = tokens = positions = pads = longest = supervised = ignored = 0
            training = split == "train"
            fields = {"input_ids", "attention_mask"} | ({"labels"} if training else set())
            for batch in loader:
                batches += 1
                self.assertEqual(set(batch), fields)
                mask = batch["attention_mask"]
                size, width = mask.shape
                rows = reference[count:count + exp.batch_size]
                self.assertEqual((size, width), (len(rows), max(len(r["input_ids"]) for r in rows)))
                for tensor in batch.values():
                    self.assertEqual(tensor.shape, mask.shape)
                    self.assertEqual(tensor.dtype, torch.long)
                    self.assertEqual(tensor.device.type, "cpu")
                positions += mask.numel()
                tokens += int(mask.sum())
                pads += int((mask == 0).sum())
                longest = max(longest, width)
                if training:
                    supervised += int((batch["labels"] != exp.ignore_index).sum())
                    ignored += int((batch["labels"] == exp.ignore_index).sum())
                for i, row in enumerate(rows):
                    valid = mask[i].bool()
                    n = len(row["input_ids"])
                    self.assertEqual(valid.tolist(), [j < n if training else j >= width - n for j in range(width)])
                    for key in fields:
                        self.assertEqual(batch[key][i][valid].tolist(), row[key], (split, count, key))
                    self.assertEqual(batch["input_ids"][i][~valid].tolist(), [PAD] * (width - n))
                    if training:
                        self.assertEqual(batch["labels"][i][~valid].tolist(), [exp.ignore_index] * (width - n))
                    count += 1
            actual = (count, batches, tokens, positions, pads, longest, supervised, ignored)
            self.assertEqual(actual, expected)
        self.assertFalse(torch.cuda.is_initialized())
