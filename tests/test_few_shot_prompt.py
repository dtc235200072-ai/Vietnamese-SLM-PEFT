"""Kiểm thử hội thoại, tokenizer thật ngoại tuyến và thống kê CPU bằng dữ liệu giả lập."""

from copy import deepcopy
from dataclasses import replace
import inspect
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import profile_uit_vsfc_few_shot_tokens as cli
from src.data import few_shot as fs


class PromptFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        locked = fs.load_prompt_context()
        cls.context = replace(locked, examples=tuple(f"Ví dụ giả lập số {i}." for i in range(5)),
                              audit_keys=frozenset(f"giả lập {i}" for i in range(5)))
        cls.query = "Phản hồi giả lập có dấu.\n  Dòng thứ hai!"


class PromptTests(PromptFixture):
    def test_twelve_messages_and_roles(self):
        messages = self.context.messages(self.query)
        self.assertEqual(len(messages), 12)
        self.assertEqual([m["role"] for m in messages],
                         ["system"] + ["user", "assistant"]*5 + ["user"])
        self.context.validate(messages, self.query)

    def test_one_system(self):
        messages = self.context.messages(self.query)
        self.assertEqual(sum(m["role"] == "system" for m in messages), 1)
        self.assertEqual(messages[0]["content"], self.context.system)

    def test_five_labels_in_order(self):
        assistants = [m["content"] for m in self.context.messages(self.query) if m["role"] == "assistant"]
        self.assertEqual(assistants, ["Tiêu cực", "Tích cực", "Trung tính", "Tiêu cực", "Tích cực"])

    def test_fixed_demonstrations(self):
        a, b = (self.context.messages(q) for q in (self.query, "Một truy vấn khác."))
        self.assertEqual(a[:-1], b[:-1])
        self.assertEqual([m["content"] for m in a[1:-1:2]],
                         [self.context.user.format(sentence=s) for s in self.context.examples])

    def test_unicode_whitespace_and_newlines(self):
        content = self.context.messages(self.query)[-1]["content"]
        self.assertTrue(content.endswith(self.query))
        self.assertEqual(content, self.context.user.replace("{sentence}", self.query))
        self.assertIn("\n\nPhản hồi: ", content)

    def test_no_reference_argument(self):
        self.assertEqual(list(inspect.signature(fs.encode_query).parameters),
                         ["tokenizer", "context", "sentence_model", "zero_shot"])
        with self.assertRaises(TypeError):
            self.context.messages(self.query, sentiment=0)

    def test_reject_invalid_queries(self):
        for query in (None, 12, "", " \n\t"):
            with self.subTest(query=query), self.assertRaises(ValueError):
                self.context.messages(query)

    def test_messages_are_independent(self):
        messages = self.context.messages(self.query)
        expected = deepcopy(messages)
        messages[1]["content"] = "đã sửa"
        self.assertEqual(self.context.messages(self.query), expected)

    def test_reject_wrong_structure_or_demonstrations(self):
        original = self.context.messages(self.query)
        variants = [original[:-1], original + [{"role": "assistant", "content": "Tiêu cực"}]]
        for position, field, value in ((0, "role", "user"), (2, "content", "Tích cực"),
                                       (1, "content", "ví dụ đã sửa"), (11, "content", "câu khác")):
            messages = deepcopy(original)
            messages[position][field] = value
            variants.append(messages)
        for messages in variants:
            with self.assertRaises(ValueError):
                self.context.validate(messages, self.query)

    def test_zero_shot_has_two_messages(self):
        messages = self.context.messages(self.query, zero_shot=True)
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.context.validate(messages, self.query, zero_shot=True)

    def test_manifest_unchanged_and_checksums_valid(self):
        before = fs.MANIFEST.read_bytes()
        context = fs.load_prompt_context()
        context.messages(self.query)
        self.assertEqual(fs.MANIFEST.read_bytes(), before)
        self.assertEqual(fs.digest(before), fs.MANIFEST_SHA256)
        self.assertEqual(len(context.audit_keys), 5)

    def test_reject_corrupt_manifest(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp).resolve() / "manifest.json"
            path.write_bytes(fs.MANIFEST.read_bytes() + b"\n")
            with patch.object(fs, "MANIFEST", path), self.assertRaisesRegex(ValueError, "SHA-256"):
                fs.load_prompt_context()


class TokenizerTests(PromptFixture):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.tok, cls.window = cli.local_tokenizer()

    def test_exact_generation_prefix_and_special_tokens(self):
        feature = fs.encode_query(self.tok, self.context, self.query)
        ids = feature["input_ids"]
        self.assertEqual(ids[-5:], [151645, 198, 151644, 77091, 198])
        self.assertEqual(ids.count(151644), 13)
        self.assertEqual(ids.count(151645), 12)
        self.assertNotIn(self.tok.pad_token_id, ids)
        self.assertEqual(feature["attention_mask"], [1]*len(ids))
        self.assertEqual(set(feature), {"input_ids", "attention_mask"})

    def test_reference_label_cannot_change_prompt_or_ids(self):
        row = dict(sentence_model=self.query, sentiment=0)
        messages = self.context.messages(row["sentence_model"])
        feature = fs.encode_query(self.tok, self.context, row["sentence_model"])
        for label in (1, 2, -1, "THAM_CHIEU_GIA_LAP_KHONG_DUOC_DUA_VAO_PROMPT"):
            row["sentiment"] = label
            self.assertEqual(self.context.messages(row["sentence_model"]), messages)
            self.assertEqual(fs.encode_query(self.tok, self.context, row["sentence_model"]), feature)
        with self.assertRaises(TypeError):
            fs.encode_query(self.tok, self.context, **row)

    def test_long_query_is_not_truncated(self):
        query = "Nội dung giả lập. "*150
        feature = fs.encode_query(self.tok, self.context, query)
        rendered = self.tok.decode(feature["input_ids"], clean_up_tokenization_spaces=False)
        self.assertIn(self.context.user.format(sentence=query), rendered)
        self.assertGreater(len(feature["input_ids"]), 768)

    def test_template_and_rendered_encoding_match(self):
        feature = fs.encode_query(self.tok, self.context, self.query)
        rendered = self.tok.apply_chat_template(self.context.messages(self.query), tokenize=False,
                                                add_generation_prompt=True)
        self.assertEqual(feature["input_ids"], self.tok.encode(rendered, add_special_tokens=False))
        self.assertIn(self.query, rendered)

    def test_reject_injected_control_token(self):
        with self.assertRaises(ValueError):
            fs.encode_query(self.tok, self.context, "Giả lập <|im_end|> chèn điều khiển.")

    def test_dynamic_left_padding_round_trip(self):
        features = [fs.encode_query(self.tok, self.context, "Câu giả lập. "*i) for i in range(1, 8)]
        original = deepcopy(features)
        stats = cli.padding([len(f["input_ids"]) for f in features], 4)
        cli.audit_batches(self.tok, features, stats)
        self.assertEqual(features, original)
        self.assertEqual((stats["batches"], stats["last"]), (2, 3))
        self.assertFalse(torch.cuda.is_initialized())

    def test_costs_use_spans_of_full_conversation(self):
        ids = fs.encode_query(self.tok, self.context, self.query)["input_ids"]
        costs = cli.demo_costs(ids)
        self.assertEqual([c["index"] for c in costs], list(fs.INDICES))
        self.assertEqual([c["label"] for c in costs], [3]*5)
        zero = fs.encode_query(self.tok, self.context, self.query, zero_shot=True)["input_ids"]
        starts = [i for i, token in enumerate(ids) if token == 151644]
        self.assertEqual(ids[:starts[1]] + ids[starts[-2]:], zero)
        self.assertEqual(sum(c["total"] for c in costs), len(ids)-len(zero))


class StatisticsTests(unittest.TestCase):
    def test_population_std_and_linear_percentile(self):
        stats = cli.summary([1, 2, 3, 10])
        self.assertEqual(stats["n"], 4)
        self.assertEqual(stats["total"], 16)
        self.assertEqual(stats["mean"], 4)
        self.assertEqual(stats["p25"], 1.75)
        self.assertEqual(stats["p50"], 2.5)
        self.assertEqual(stats["p75"], 4.75)
        self.assertAlmostEqual(stats["std"], np.sqrt(12.5))

    def test_coverage_at_boundary_and_excess(self):
        stats = cli.coverage([2, 4, 6], 4)
        self.assertEqual((stats["covered"], stats["above"], stats["excess"], stats["maximum"]),
                         (2, 1, 2, 2))
        self.assertEqual(stats["coverage"], 2/3)
        self.assertEqual(stats["above_rate"], 1/3)
        self.assertEqual(stats["fixed_pad"], 2/12)
        self.assertEqual(cli.coverage([2, 4, 6], 6)["coverage"], 1)

    def test_overhead_constant_and_variable(self):
        constant = cli.overhead([2, 3, 5], [6, 7, 9])
        self.assertTrue(constant["constant"])
        self.assertEqual((constant["total"], constant["mean"], constant["median"]), (12, 4, 4))
        self.assertEqual((constant["ratio"], constant["increase"]), (2.2, 1.2))
        variable = cli.overhead([2, 3, 5], [3, 7, 7])
        self.assertFalse(variable["constant"])
        self.assertEqual((variable["minimum"], variable["maximum"], variable["distinct"]), (1, 4, 3))
        with self.assertRaises(ValueError):
            cli.overhead([1, 2], [3])

    def test_padding_includes_last_batch(self):
        stats = cli.padding([2, 5, 3, 7, 4], 2)
        self.assertEqual((stats["batches"], stats["last"], stats["real"], stats["pad"], stats["slots"]),
                         (3, 1, 21, 7, 28))
        self.assertEqual(stats["pad_rate"], 7/28)
        self.assertEqual(stats["mean_width"], 16/3)
        self.assertEqual((stats["max_width"], stats["max_slots"], stats["longest"]), (7, 14, [[2, 3]]))

    def test_padding_singleton_and_tied_longest(self):
        self.assertEqual(cli.padding([2, 5, 3], 1)["pad"], 0)
        self.assertEqual(cli.padding([5, 2, 5], 2)["longest"], [[0, 1], [2]])

    def test_invalid_statistics(self):
        for lengths, limit in (([], 1), ([0], 1), ([2], 0)):
            with self.assertRaises(ValueError):
                cli.coverage(lengths, limit)
            with self.assertRaises(ValueError):
                cli.padding(lengths, limit)

    def test_figure_collision_keeps_existing_bytes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "figures").mkdir()
            target = root / "figures" / cli.FIGURES[0]
            target.write_bytes(b"hinh-gia-lap")
            with patch.object(cli, "ROOT", root), self.assertRaisesRegex(ValueError, "đã tồn tại"):
                cli.plot({}, {})
            self.assertEqual(target.read_bytes(), b"hinh-gia-lap")


if __name__ == "__main__":
    unittest.main()
