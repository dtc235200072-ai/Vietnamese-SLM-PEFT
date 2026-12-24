"""Kiểm thử bước 15.5: Validation loss, generation, chống rò rỉ nhãn và chọn best adapter."""

from copy import deepcopy
import random
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.data.processed import LABEL_IDS, NEWLINE
from src.e1_config import load_e1
from src.evaluation.classification import evaluate_ids
from src.training.validation import (
    CandidateRecord,
    build_validation_loss_records,
    evaluate_generation,
    evaluate_validation_loss,
    make_generation_loader,
    select_best_candidate,
)


def small_config(expected_samples: int = 5):
    cfg = load_e1()
    exp = cfg.experiment.model_copy(update={"expected_samples": expected_samples})
    return cfg.model_copy(update={"experiment": exp})


def synthetic_validation(count: int = 5):
    cfg = load_e1()
    dataset = []
    references = {}
    for idx in range(count):
        # Prefix ngắn mang đặc trưng riêng theo idx để kiểm tra độc lập từng mẫu.
        prompt = [151644, 8948, NEWLINE, 100 + idx, 200 + idx] + [300 + idx] * (idx % 3)
        dataset.append({
            "original_index": idx,
            "input_ids": prompt,
            "attention_mask": [1] * len(prompt),
            "prompt_length": len(prompt),
            "sequence_length": len(prompt),
        })
        references[idx] = idx % 3
    return cfg, dataset, references


class StubCausalLM(nn.Module):
    """Mô hình nhỏ cho kiểm thử CPU cả Validation loss và generation."""

    def __init__(self, config, outputs_by_marker: dict[int, list[int]] | None = None):
        super().__init__()
        self.vocab_size = 160_000
        self.config = SimpleNamespace(use_cache=False)
        self.is_activation_checkpointing = True
        self.generation_config = SimpleNamespace(
            eos_token_id=list(config.experiment.generation.eos_token_id),
            pad_token_id=config.experiment.generation.pad_token_id,
            use_cache=True,
        )
        self.dummy = nn.Parameter(torch.zeros(4, dtype=torch.float32))
        self.outputs_by_marker = outputs_by_marker or {}
        self.seen_generate_keys: list[set[str]] = []
        self.seen_inputs: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.pad_id = config.model.pad_token_id
        self.eos_id = config.model.eos_token_id

    def _prepare_generation_config(self, generation_config, **kwargs):
        return SimpleNamespace(**kwargs), {}

    def forward(self, input_ids, attention_mask, labels):
        # Tạo logits đơn giản phụ thuộc input_ids nhưng xác định và hữu hạn.
        batch_size, seq_len = input_ids.shape
        # Chiếu nhẹ qua bảng nhỏ để tránh cấp phát vocab 160k full tensor.
        # Dùng công thức CrossEntropy trực tiếp chỉ trên tập lớp + các token xuất hiện.
        active = labels[:, 1:] != -100
        # Tạo loss xác định: ưu tiên đúng token đích theo mức ổn định dựa trên input_ids.
        shifted_inputs = input_ids[:, :-1]
        shifted_labels = labels[:, 1:]
        # Giá trị loss theo từng vị trí supervised: 0.5 + 0.01 * (marker % 7)
        markers = shifted_inputs[:, 3:4].expand_as(shifted_labels)
        per_pos = 0.5 + 0.05 * (markers.float() % 7) + 0.01 * (shifted_labels.clamp(min=0).float() % 5)
        loss = per_pos[active].mean()
        return SimpleNamespace(loss=loss)

    def generate(self, input_ids, attention_mask, **kwargs):
        self.seen_generate_keys.append(set(kwargs))
        self.seen_inputs.append((input_ids.clone(), attention_mask.clone()))
        width = input_ids.size(1)
        max_new = kwargs["max_new_tokens"]
        rows = []
        for i in range(input_ids.size(0)):
            real = input_ids[i][attention_mask[i] == 1].tolist()
            marker = real[3]
            generated = list(self.outputs_by_marker.get(marker, [*LABEL_IDS[0], self.eos_id]))
            if len(generated) < max_new:
                generated = generated + [self.pad_id] * (max_new - len(generated))
            rows.append(input_ids[i].tolist() + generated[:max_new])
        return torch.tensor(rows, dtype=torch.long)


class StubTokenizer:
    def __init__(self, eos_id: int):
        self.eos_id = eos_id
        self.mapping = {
            LABEL_IDS[0]: "Tiêu cực",
            LABEL_IDS[1]: "Trung tính",
            LABEL_IDS[2]: "Tích cực",
        }

    def decode(self, token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        clean = [t for t in token_ids if not (skip_special_tokens and t == self.eos_id)]
        return self.mapping.get(tuple(clean), "Không rõ")


class ValidationLossTests(unittest.TestCase):
    def test_build_records_in_memory_and_preserves_source(self):
        cfg = small_config(5)
        _, dataset, refs = synthetic_validation(5)
        snapshot = deepcopy(dataset)

        records = build_validation_loss_records(dataset, refs, cfg, strict_v1=False)
        self.assertEqual(dataset, snapshot)
        self.assertEqual(len(records), 5)
        for row, rec in zip(dataset, records, strict=True):
            sentiment = refs[row["original_index"]]
            prompt_len = len(row["input_ids"])
            expected_targets = [*LABEL_IDS[sentiment], cfg.model.eos_token_id]
            self.assertEqual(rec["input_ids"][:prompt_len], row["input_ids"])
            self.assertEqual(rec["input_ids"][prompt_len:], expected_targets + [NEWLINE])
            self.assertEqual(rec["labels"], [-100] * prompt_len + expected_targets + [-100])
            self.assertEqual(rec["supervised_token_count"], 4)
            self.assertEqual(rec["completion_length"], 5)

    def test_rejects_leaky_source_dataset(self):
        cfg = small_config(5)
        _, dataset, refs = synthetic_validation(5)
        dataset[0]["labels"] = [-100] * len(dataset[0]["input_ids"])
        with self.assertRaisesRegex(ValueError, "rò rỉ"):
            build_validation_loss_records(dataset, refs, cfg, strict_v1=False)

    def test_validation_loss_weighted_average_and_state_restoration(self):
        cfg = small_config(5)
        _, dataset, refs = synthetic_validation(5)
        model = StubCausalLM(cfg)
        model.train(True)
        model.config.use_cache = False

        random.seed(123)
        np.random.seed(123)
        torch.manual_seed(123)
        py_before = random.getstate()
        np_before = np.random.get_state()
        th_before = torch.get_rng_state()

        res = evaluate_validation_loss(model, dataset, refs, cfg, strict_v1=False)

        # Kiểm tra khôi phục mode, cache, checkpointing và RNG.
        self.assertTrue(model.training)
        self.assertFalse(model.config.use_cache)
        self.assertTrue(model.is_activation_checkpointing)
        self.assertEqual(random.getstate(), py_before)
        self.assertTrue(np.array_equal(np.random.get_state()[1], np_before[1]))
        self.assertTrue(torch.equal(torch.get_rng_state(), th_before))

        # 5 mẫu, batch_size=2 -> 3 lô (2, 2, 1), mỗi mẫu 4 đích -> 20 đích.
        self.assertEqual(res.samples, 5)
        self.assertEqual(res.batches, 3)
        self.assertEqual(res.last_batch_size, 1)
        self.assertEqual(res.supervised_tokens, 20)
        self.assertEqual(res.suffix_tokens, 25)
        self.assertEqual(res.real_tokens, res.prompt_tokens + res.suffix_tokens)
        self.assertGreater(res.loss, 0.0)
        self.assertGreater(res.elapsed_seconds, 0.0)
        self.assertGreaterEqual(res.setup_seconds, 0.0)

    def test_restores_state_even_on_exception(self):
        cfg = small_config(5)
        _, dataset, refs = synthetic_validation(5)
        model = StubCausalLM(cfg)
        model.train(True)
        model.config.use_cache = True
        rng_before = torch.get_rng_state()

        def boom(**kwargs):
            torch.rand(3)  # Tiêu thụ RNG bên trong forward để kiểm tra khôi phục.
            return SimpleNamespace(loss=torch.tensor(float("nan")))

        model.forward = boom
        with self.assertRaisesRegex(ValueError, "hữu hạn"):
            evaluate_validation_loss(model, dataset, refs, cfg, strict_v1=False)
        self.assertTrue(model.training)
        self.assertTrue(model.config.use_cache)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng_before))


class GenerationAntiLeakageTests(unittest.TestCase):
    def test_anti_leakage_invariant_to_dummy_references(self):
        cfg = small_config(5)
        _, dataset, true_refs = synthetic_validation(5)
        dummy_refs = {k: (v + 1) % 3 for k, v in true_refs.items()}
        outputs_map = {100 + i: [*LABEL_IDS[true_refs[i]], cfg.model.eos_token_id] for i in range(5)}
        tokenizer = StubTokenizer(cfg.model.eos_token_id)

        model_a = StubCausalLM(cfg, outputs_map)
        model_a.requires_grad_(False).eval()
        res_a = evaluate_generation(model_a, tokenizer, dataset, true_refs, cfg, official=False, strict_v1=False)

        model_b = StubCausalLM(cfg, outputs_map)
        model_b.requires_grad_(False).eval()
        res_b = evaluate_generation(model_b, tokenizer, dataset, dummy_refs, cfg, official=False, strict_v1=False)

        # Đầu vào gửi tới model.generate phải giống hệt nhau dù đổi nhãn giả.
        self.assertEqual(len(model_a.seen_inputs), len(model_b.seen_inputs))
        for (ids_a, mask_a), (ids_b, mask_b) in zip(model_a.seen_inputs, model_b.seen_inputs, strict=True):
            self.assertTrue(torch.equal(ids_a, ids_b))
            self.assertTrue(torch.equal(mask_a, mask_b))
        # Dự đoán giống hệt nhau, chỉ metrics khác do đối chiếu với nhãn tham chiếu khác.
        self.assertEqual([r["predicted_id"] for r in res_a.predictions], [r["predicted_id"] for r in res_b.predictions])
        self.assertEqual(res_a.metrics["accuracy"], 1.0)
        self.assertEqual(res_b.metrics["accuracy"], 0.0)
        self.assertEqual(res_a.audit["batches"], 2)
        self.assertEqual(res_a.audit["last_batch_size"], 1)

    def test_rejects_trainable_or_training_mode_model(self):
        cfg = small_config(5)
        _, dataset, refs = synthetic_validation(5)
        tokenizer = StubTokenizer(cfg.model.eos_token_id)

        m1 = StubCausalLM(cfg)
        m1.requires_grad_(False).train()
        with self.assertRaisesRegex(ValueError, "eval"):
            evaluate_generation(m1, tokenizer, dataset, refs, cfg, official=False, strict_v1=False)

        m2 = StubCausalLM(cfg)
        m2.eval()  # dummy vẫn requires_grad=True
        with self.assertRaisesRegex(ValueError, "đóng băng"):
            evaluate_generation(m2, tokenizer, dataset, refs, cfg, official=False, strict_v1=False)

    def test_rejects_forbidden_keys_in_generation_loader(self):
        cfg = small_config(5)
        _, dataset, _ = synthetic_validation(5)
        for bad_key in ("labels", "sentiment", "completion_length", "supervised_token_count"):
            corrupted = deepcopy(dataset)
            corrupted[2][bad_key] = 1
            with self.subTest(bad_key=bad_key), self.assertRaisesRegex(ValueError, "rò rỉ"):
                make_generation_loader(corrupted, cfg, strict_v1=False)


class CandidateSelectionTests(unittest.TestCase):
    def _make_metrics(self, macro_f1: float, neutral_f1: float, invalid_rate: float = 0.0, total: int = 1583):
        return {
            "total": total,
            "macro_f1": macro_f1,
            "invalid_rate": invalid_rate,
            "per_class": [
                {"id": 0, "name": "Tiêu cực", "f1": 0.85},
                {"id": 1, "name": "Trung tính", "f1": neutral_f1},
                {"id": 2, "name": "Tích cực", "f1": 0.90},
            ],
        }

    def test_unrounded_tie_breakers(self):
        cfg = load_e1()
        # 1. Phân định bằng Macro-F1 chưa làm tròn (chênh 1e-9).
        c1 = CandidateRecord(1, 714, "a1", 0.30, self._make_metrics(0.750000001, 0.50))
        c2 = CandidateRecord(2, 1428, "a2", 0.20, self._make_metrics(0.750000000, 0.60))
        c3 = CandidateRecord(3, 2142, "a3", 0.10, self._make_metrics(0.740000000, 0.70))
        summary = select_best_candidate([c1, c2, c3], cfg)
        self.assertEqual(summary.best.global_step, 714)
        self.assertEqual(summary.final.global_step, 2142)
        self.assertEqual(summary.deciding_criterion, "macro_f1_desc")

        # 2. Hòa Macro-F1 -> phân định bằng F1 Trung tính.
        c2b = CandidateRecord(2, 1428, "a2", 0.25, self._make_metrics(0.75, 0.55))
        c1b = CandidateRecord(1, 714, "a1", 0.20, self._make_metrics(0.75, 0.50))
        c3b = CandidateRecord(3, 2142, "a3", 0.15, self._make_metrics(0.74, 0.60))
        summary = select_best_candidate([c1b, c2b, c3b], cfg)
        self.assertEqual(summary.best.global_step, 1428)
        self.assertEqual(summary.deciding_criterion, "neutral_f1_desc")

        # 3. Hòa Macro-F1 & Neutral F1 -> invalid_rate thấp hơn.
        c1c = CandidateRecord(1, 714, "a1", 0.20, self._make_metrics(0.75, 0.55, invalid_rate=0.01))
        c2c = CandidateRecord(2, 1428, "a2", 0.25, self._make_metrics(0.75, 0.55, invalid_rate=0.00))
        c3c = CandidateRecord(3, 2142, "a3", 0.15, self._make_metrics(0.74, 0.60, invalid_rate=0.00))
        summary = select_best_candidate([c1c, c2c, c3c], cfg)
        self.assertEqual(summary.best.global_step, 1428)
        self.assertEqual(summary.deciding_criterion, "invalid_rate_asc")

        # 4. Hòa 3 tiêu chí đầu -> Validation loss thấp hơn.
        c1d = CandidateRecord(1, 714, "a1", 0.21, self._make_metrics(0.75, 0.55, invalid_rate=0.0))
        c2d = CandidateRecord(2, 1428, "a2", 0.19, self._make_metrics(0.75, 0.55, invalid_rate=0.0))
        c3d = CandidateRecord(3, 2142, "a3", 0.15, self._make_metrics(0.74, 0.60, invalid_rate=0.0))
        summary = select_best_candidate([c1d, c2d, c3d], cfg)
        self.assertEqual(summary.best.global_step, 1428)
        self.assertEqual(summary.deciding_criterion, "validation_loss_asc")

        # 5. Hòa cả 4 tiêu chí -> global_step sớm hơn.
        c1e = CandidateRecord(1, 714, "a1", 0.20, self._make_metrics(0.75, 0.55, invalid_rate=0.0))
        c2e = CandidateRecord(2, 1428, "a2", 0.20, self._make_metrics(0.75, 0.55, invalid_rate=0.0))
        c3e = CandidateRecord(3, 2142, "a3", 0.20, self._make_metrics(0.75, 0.55, invalid_rate=0.0))
        summary = select_best_candidate([c3e, c2e, c1e], cfg)
        self.assertEqual(summary.best.global_step, 714)
        self.assertEqual(summary.deciding_criterion, "global_step_asc")

    def test_requires_all_three_candidates(self):
        cfg = load_e1()
        c1 = CandidateRecord(1, 714, "a1", 0.20, self._make_metrics(0.75, 0.55))
        with self.assertRaisesRegex(ValueError, "đủ các ứng viên"):
            select_best_candidate([c1], cfg, require_all=True)


if __name__ == "__main__":
    unittest.main()
