"""Kiểm thử CPU cho cấu hình, dữ liệu, Completion-only Loss 4 lớp, đánh giá và pipeline E2 Chủ đề."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from torch import nn

from scripts.run_e2_topic import ensure_test_not_evaluated_twice, plot_e2_topic_figure, verify_epoch1_permutation
from src.data.collators import TrainingCollator
from src.e2_topic_config import (
    DEFAULT,
    E1_EPOCH1_PERMUTATION_SHA256,
    TOPIC_LABEL_IDS,
    TOPIC_LABELS,
    TOPIC_PROMPT_METADATA,
    TOPIC_PROMPT_SHA256,
    load_e2_topic,
)
from src.e2_topic_pipeline import (
    build_topic_training_record,
    build_topic_validation_loss_records,
    evaluate_topic_validation_loss,
    paired_comparison_nclass,
    run_topic_training_session,
    select_best_topic_candidate,
)
from src.evaluation.classification import INVALID_LABEL_ID, evaluate_ids, parse_completion
from src.training.loop import supervised_tokens
from src.training.validation import CandidateRecord

ROOT = Path(__file__).resolve().parents[1]


class _TinyTopicCausalLM(nn.Module):
    """Mô hình CausalLM tối giản trên CPU có cặp trọng số .lora_A.default.weight / .lora_B.default.weight."""

    def __init__(self, vocab_size: int = 256, hidden: int = 8) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, hidden)
        self.embed.weight.requires_grad_(False)
        self.proj = nn.Module()
        self.proj.lora_A = nn.ModuleDict({"default": nn.Linear(hidden, 2, bias=False)})
        self.proj.lora_B = nn.ModuleDict({"default": nn.Linear(2, vocab_size, bias=False)})
        nn.init.normal_(self.proj.lora_A["default"].weight, std=0.1)
        nn.init.zeros_(self.proj.lora_B["default"].weight)
        self.config = type("Cfg", (), {"use_cache": False})()
        self.is_activation_checkpointing = False

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, labels: torch.Tensor | None = None):
        h = self.embed(input_ids)
        logits = self.proj.lora_B["default"](self.proj.lora_A["default"](h))
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = nn.functional.cross_entropy(
                shift_logits.view(-1, self.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return type("Out", (), {"logits": logits, "loss": loss})()


class E2TopicTests(unittest.TestCase):
    def test_config_contract_hash_and_permutation_parity(self):
        cfg = load_e2_topic(DEFAULT)
        self.assertEqual(cfg.experiment.experiment_id, "e2_uit_vsfc_topic_qwen3b_qlora_nf4")
        self.assertEqual(cfg.dataset.num_classes, 4)
        self.assertEqual(cfg.dataset.label_field, "topic")
        self.assertEqual(cfg.dataset.label_id_to_text, TOPIC_LABELS)
        self.assertEqual(cfg.dataset.prompt_sha256, TOPIC_PROMPT_SHA256)
        self.assertEqual(sum(cfg.experiment.train_class_counts), 11424)
        self.assertEqual(cfg.experiment.plan.optimizer_steps_per_epoch, 714)
        self.assertEqual(cfg.experiment.plan.total_optimizer_steps, 2142)
        self.assertEqual(cfg.experiment.plan.warmup_steps, 65)
        self.assertEqual(len(cfg.research_hash()), 64)
        self.assertEqual(verify_epoch1_permutation(cfg), E1_EPOCH1_PERMUTATION_SHA256)

    def test_four_class_parser_and_4x5_metrics(self):
        cfg = load_e2_topic()
        self.assertEqual(parse_completion("  giảng viên ", cfg.dataset), 0)
        self.assertEqual(parse_completion("Chương trình đào tạo", cfg.dataset), 1)
        self.assertEqual(parse_completion("cơ sở vật chất", cfg.dataset), 2)
        self.assertEqual(parse_completion("Khác", cfg.dataset), 3)
        self.assertEqual(parse_completion("Giảng viên.", cfg.dataset), INVALID_LABEL_ID)
        self.assertEqual(parse_completion("Tích cực", cfg.dataset), INVALID_LABEL_ID)

        m = evaluate_ids([0, 1, 2, 3, 2], [0, 1, 2, -1, 0], cfg.dataset)
        self.assertEqual(len(m["confusion_matrix"]), 4)
        self.assertEqual(len(m["confusion_matrix"][0]), 5)
        self.assertEqual(m["column_labels"][-1], "Không hợp lệ")
        self.assertEqual(m["invalid_count"], 1)
        self.assertAlmostEqual(m["accuracy"], 3 / 5, places=6)

    def test_variable_length_completion_only_loss_masking(self):
        cfg = load_e2_topic()
        prompt_ids = [151644, 8948, 198, 100, 200, 151645, 198, 151644, 77091, 198]
        recs = [
            build_topic_training_record(
                original_index=tid,
                prompt_ids=prompt_ids,
                topic_id=tid,
                eos_token_id=151645,
                ignore_index=-100,
                max_length=256,
            )
            for tid in (0, 1, 2, 3)
        ]
        # Kiểm tra độ dài token giám sát đúng bằng len(label) + 1 (EOS): 4, 6, 6, 3.
        self.assertEqual([r["supervised_token_count"] for r in recs], [4, 6, 6, 3])
        for tid, rec in enumerate(recs):
            self.assertEqual(rec["labels"][: len(prompt_ids)], [-100] * len(prompt_ids))
            self.assertEqual(rec["labels"][-1], -100)  # newline sau EOS bị che
            expected_targets = [*TOPIC_LABEL_IDS[tid], 151645]
            self.assertEqual(rec["labels"][len(prompt_ids) : -1], expected_targets)

        batch = TrainingCollator(cfg)(recs)
        total_sup = supervised_tokens(batch, -100, v1=None)
        self.assertEqual(total_sup, 4 + 6 + 6 + 3)

    def test_select_best_topic_candidate_tie_breaking(self):
        cfg = load_e2_topic()

        def _mk_metrics(mf1: float, min_f1: float, inv: float) -> dict:
            return {
                "total": 1583,
                "macro_f1": mf1,
                "invalid_rate": inv,
                "per_class": [
                    {"id": 0, "name": "Giảng viên", "f1": 0.95},
                    {"id": 1, "name": "Chương trình đào tạo", "f1": 0.90},
                    {"id": 2, "name": "Cơ sở vật chất", "f1": min_f1},
                    {"id": 3, "name": "Khác", "f1": 0.85},
                ],
            }

        cands = [
            CandidateRecord(1, 714, "ep1", 0.08, _mk_metrics(0.88, 0.72, 0.0)),
            CandidateRecord(2, 1428, "ep2", 0.07, _mk_metrics(0.88, 0.78, 0.0)),
            CandidateRecord(3, 2142, "ep3", 0.09, _mk_metrics(0.86, 0.80, 0.0)),
        ]
        summary = select_best_topic_candidate(cands, cfg, require_all=True)
        self.assertEqual(summary.best.global_step, 1428)
        self.assertEqual(summary.deciding_criterion, "min_class_f1_desc")

    def test_paired_comparison_four_class_and_test_lock_and_plot(self):
        rows_a = [
            {"original_index": i, "true_id": i % 4, "predicted_id": 0 if i % 4 == 2 else (i % 4)}
            for i in range(40)
        ]
        rows_b = [
            {"original_index": i, "true_id": i % 4, "predicted_id": i % 4}
            for i in range(40)
        ]
        comp = paired_comparison_nclass(rows_a, rows_b, repetitions=500, seed=42)
        self.assertEqual(comp["improved"], 10)
        self.assertEqual(comp["degraded"], 0)
        self.assertGreater(comp["delta_macro_f1_pp"], 0.0)
        self.assertEqual(len(comp["per_class"]), 4)

        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "test_summary.json"
            ensure_test_not_evaluated_twice(p)
            p.write_text("{}", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                ensure_test_not_evaluated_twice(p)

            m_base = evaluate_ids([r["true_id"] for r in rows_a], [r["predicted_id"] for r in rows_a], load_e2_topic().dataset)
            m_best = evaluate_ids([r["true_id"] for r in rows_b], [r["predicted_id"] for r in rows_b], load_e2_topic().dataset)
            fig = plot_e2_topic_figure(m_base, m_best, Path(tmp) / "fig41.png")
            self.assertGreater(fig.stat().st_size, 5000)

    def test_synthetic_topic_training_and_resume_cpu(self):
        """Kiểm định vòng huấn luyện đa độ dài nhãn chủ đề + Validation loss + checkpoint/resume trên CPU."""
        cfg = load_e2_topic()
        small_exp = cfg.experiment.model_copy(
            update={
                "train_class_counts": [8, 4, 2, 2],
                "expected_samples": 4,
                "training": cfg.experiment.training.model_copy(
                    update={"max_epochs": 2, "micro_batch_size": 2, "gradient_accumulation_steps": 4}
                ),
                "checkpoint": cfg.experiment.checkpoint.model_copy(update={"interval_steps": 2, "keep_latest": 2}),
                "monitoring": cfg.experiment.monitoring.model_copy(update={"summary_every_steps": 2}),
            }
        )
        small_model = cfg.model.model_copy(update={"eos_token_id": 20, "pad_token_id": 0})
        small_cfg = cfg.model_copy(update={"experiment": small_exp, "model": small_model})
        small_label_ids = ((10, 11), (12, 13, 14), (15, 16, 17), (18,))
        small_eos = 20

        train_rows = []
        for idx in range(16):
            tid = idx % 4
            rec = build_topic_training_record(
                original_index=idx,
                prompt_ids=[1, 2, 3, (idx % 5) + 4],
                topic_id=tid,
                eos_token_id=small_eos,
                ignore_index=-100,
                max_length=256,
                label_id_sequences=small_label_ids,
            )
            train_rows.append(rec)

        val_rows = [
            {"original_index": i, "input_ids": [1, 2, 3, 4 + i], "attention_mask": [1, 1, 1, 1]}
            for i in range(4)
        ]
        val_labels = {0: 0, 1: 1, 2: 2, 3: 3}

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifacts = root / "adapters"
            # Dừng sau epoch 1 (step 2), rồi resume sang epoch 2 (step 4).
            step_counter = {"n": 0}

            def _factory_first(_adp):
                torch.manual_seed(42)
                return _TinyTopicCausalLM(vocab_size=256, hidden=8)

            out1 = run_topic_training_session(
                small_cfg,
                train_rows,
                val_rows,
                val_labels,
                model_factory=_factory_first,
                storage_root=root,
                artifacts_dir=artifacts,
                group="smoke",
                stop_requested=lambda: len(list((artifacts / "candidates").glob("epoch_01_*"))) > 0,
                strict_count=True,
                label_id_sequences=small_label_ids,
            )
            self.assertEqual(out1.final_state.global_step, 2)
            self.assertFalse(out1.final_state.finished)
            self.assertIn(2, out1.candidate_dirs)

            out2 = run_topic_training_session(
                small_cfg,
                train_rows,
                val_rows,
                val_labels,
                model_factory=_factory_first,
                storage_root=root,
                artifacts_dir=artifacts,
                group="smoke",
                resume_from=artifacts / "checkpoints",
                strict_count=True,
                load_adapter_for_non_peft=True,
                label_id_sequences=small_label_ids,
            )
            self.assertEqual(out2.final_state.global_step, 4)
            self.assertTrue(out2.final_state.finished)
            self.assertEqual(sorted(out2.candidate_dirs), [2, 4])
            self.assertEqual(sorted(out2.validation_losses), [2, 4])


if __name__ == "__main__":
    unittest.main()
