"""Kiểm thử decoder-only bằng tensor CPU và tokenizer giả."""

import unittest

import torch

from src.e0_config import load_e0
from src.evaluation.generation import (
    decode_batch, generation_options, join_predictions, split_completion,
)


class Tokenizer:
    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        if not skip_special_tokens or clean_up_tokenization_spaces:
            raise AssertionError("Không giữ đúng chính sách decode")
        words = {1: "Tích cực", 2: " vì cách giảng", 3: "Trung tính"}
        return "".join(words.get(i, "") for i in ids)


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.config = load_e0()
        self.batch = {"input_ids": torch.tensor([[151643, 30], [31, 32]]),
                      "attention_mask": torch.tensor([[0, 1], [1, 1]])}
        self.outputs = torch.tensor([[151643, 30, 1, 151645, 151643],
                                     [31, 32, 1, 2, 151643]])

    def rows(self):
        return decode_batch(Tokenizer(), self.batch, self.outputs, [9, 4], self.config, 0, 0.1)

    def test_greedy(self):
        opts = generation_options(self.config)
        self.assertFalse(opts["do_sample"])
        self.assertEqual(opts["eos_token_id"], [151645, 151643])
        self.assertEqual(opts["max_new_tokens"], 16)
        self.assertIsNone(opts["temperature"])

    def test_left_padding_and_early_stops(self):
        first, second = self.rows()
        self.assertEqual([first["input_tokens"], second["input_tokens"]], [1, 2])
        self.assertEqual([first["generated_tokens"], second["generated_tokens"]], [2, 3])
        self.assertEqual(first["completion"], "Tích cực")
        self.assertEqual(second["completion"], "Tích cực vì cách giảng")
        self.assertEqual(second["predicted_id"], -1)
        self.assertFalse(second["valid"])

    def test_single_eos(self):
        self.assertEqual(split_completion([1, 5, 0, 0], 5, 0, 4), ([1, 5], "eos"))

    def test_pad_also_eos(self):
        self.assertEqual(split_completion([0, 0], [5, 0], 0, 2), ([0], "eos"))

    def test_empty_and_special(self):
        for suffix, stop in [([], "empty"), ([151645], "eos"), ([151644, 151645], "eos")]:
            output = torch.tensor([[151643, 30, *suffix], [31, 32, *suffix]])
            row = decode_batch(Tokenizer(), self.batch, output, [1, 2], self.config, 0, 1.0)[0]
            self.assertEqual((row["stop"], row["predicted_id"], row["completion"]), (stop, -1, ""))

    def test_limit_explanation(self):
        out = torch.tensor([[151643, 30] + [2]*16, [31, 32] + [2]*16])
        row = decode_batch(Tokenizer(), self.batch, out, [1, 2], self.config, 0, 1.0)[0]
        self.assertEqual((row["stop"], row["generated_tokens"], row["valid"]),
                         ("max_new_tokens", 16, False))

    def test_malformed(self):
        for tokens in ([5, 2], [2], [2]*5):
            with self.assertRaises(ValueError):
                split_completion(tokens, 5, 0, 4)
        self.outputs[0, 0] = 4
        with self.assertRaises(ValueError):
            self.rows()

    def test_join_keeps_invalid(self):
        rows, scores = join_predictions(self.rows(), {4: 1, 9: 2}, self.config, official=False)
        self.assertEqual([(r["original_index"], r["true_id"]) for r in rows], [(4, 1), (9, 2)])
        self.assertEqual(scores["invalid_count"], 1)
        self.assertEqual(scores["total"], 2)
        self.assertEqual(scores["confusion_matrix"][1], [0, 0, 0, 1])

    def test_integrity(self):
        a, b = self.rows()
        for rows in ([a], [a, a], [a, dict(b, original_index=7)], [a, dict(b, valid=True)],
                     [a, dict(b, prompt="không được lưu")]):
            with self.assertRaises(ValueError):
                join_predictions(rows, {4: 1, 9: 2}, self.config, official=False)
        with self.assertRaises(ValueError):
            join_predictions([a, b], {4: 1, 9: 2}, self.config, official=True)

    def test_full_coverage_with_invalid(self):
        # Mô phỏng trong bộ nhớ, không tạo run E0.
        _, bad = self.rows()
        refs = {i: i % 3 for i in range(1583)}
        rows = [dict(bad, original_index=i, batch_index=i // 4) for i in reversed(refs)]
        with self.assertRaises(ValueError):
            join_predictions(rows[:-1], refs, self.config, official=True)
        ordered, metrics = join_predictions(rows, refs, self.config, official=True)
        self.assertEqual([r["original_index"] for r in ordered], list(refs))
        self.assertEqual(metrics["invalid_count"], 1583)
        self.assertEqual(metrics["macro_f1"], 0)
