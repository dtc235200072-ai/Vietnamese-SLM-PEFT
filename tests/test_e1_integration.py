"""Kiểm thử tích hợp CPU bước 15.7: huấn luyện 3 epoch, Validation loss, checkpoint, resume, đánh giá 3 ứng viên và lỗi."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from src.data.processed import LABEL_IDS
from src.training.checkpoint import load_synthetic_adapter_into_model, verify_directory_checksums
from src.training.pipeline import evaluate_epoch_candidates, run_training_session
from tests.test_e1_training_loop import TinyLM, fixture_config, rows
from tests.test_e1_validation import StubCausalLM, StubTokenizer, synthetic_validation


def integration_config():
    cfg = fixture_config()
    exp = cfg.experiment.model_copy(update={"expected_samples": 5})
    return cfg.model_copy(update={"experiment": exp})


class DualTinyModel(TinyLM):
    """TinyLM ánh xạ token ID lớn (Qwen vocab) vào bảng nhúng nhỏ của fixture CPU."""

    def __init__(self):
        super().__init__()
        self.is_activation_checkpointing = True

    def forward(self, input_ids, attention_mask, labels):
        mapped_ids = input_ids % 12
        mapped_labels = torch.where(labels == -100, labels, labels % 12)
        return super().forward(mapped_ids, attention_mask, mapped_labels)


class E1IntegrationTests(unittest.TestCase):
    def test_end_to_end_3_epochs_and_candidate_selection(self):
        cfg = integration_config()
        train_data = rows()
        _, val_data, val_refs = synthetic_validation(5)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            storage = root / "store"
            artifacts = root / "artifacts"

            out = run_training_session(
                cfg,
                train_data,
                val_data,
                val_refs,
                model_factory=lambda adapter_dir: DualTinyModel(),
                storage_root=storage,
                artifacts_dir=artifacts,
                group="smoke",
                run_id="e1-cpu-e2e",
                strict_v1=False,
            )

            self.assertTrue(out.final_state.finished)
            self.assertEqual(out.final_state.global_step, 6)
            self.assertEqual(sorted(out.validation_losses), [2, 4, 6])
            self.assertEqual(sorted(out.candidate_dirs), [2, 4, 6])
            for cand_dir in out.candidate_dirs.values():
                verify_directory_checksums(cand_dir)

            # Kiểm tra 4 tệp JSON + events.jsonl của ExperimentRun.
            res_dir = storage / "results" / cfg.experiment.experiment_id / "e1-cpu-e2e"
            log_file = storage / "logs" / cfg.experiment.experiment_id / "e1-cpu-e2e" / "events.jsonl"
            meta = json.loads((res_dir / "metadata.json").read_text(encoding="utf-8"))
            metrics = json.loads((res_dir / "metrics.json").read_text(encoding="utf-8"))
            resources = json.loads((res_dir / "resources.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["status"], "completed")
            self.assertEqual(meta["config_sha256"], cfg.research_hash())
            self.assertTrue(metrics["finished"])
            self.assertEqual(metrics["candidate_steps"], [2, 4, 6])
            self.assertEqual(resources["steps_recorded"], 6)
            self.assertEqual(resources["checkpoints_saved_in_session"], 3)
            events = [json.loads(line)["event"] for line in log_file.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(events.count("optimizer_step"), 6)
            self.assertEqual(events.count("validation_loss"), 3)
            self.assertEqual(events.count("candidate_adapter"), 3)
            self.assertEqual(events[-1], "completed")

            # Đánh giá generation cho cả 3 ứng viên bằng mô hình suy luận đóng băng mới.
            # Giả lập: step 4 có Macro-F1 cao nhất (đúng 5/5), step 2 đúng 3/5, step 6 đúng 4/5.
            correct_counts = {2: 3, 4: 5, 6: 4}
            tokenizer = StubTokenizer(cfg.model.eos_token_id)

            def inference_loader(adapter_dir: Path):
                step = int(adapter_dir.name.split("_")[-1])
                k = correct_counts[step]
                outputs = {}
                for i in range(5):
                    pred_cls = val_refs[i] if i < k else (val_refs[i] + 1) % 3
                    outputs[100 + i] = [*LABEL_IDS[pred_cls], cfg.model.eos_token_id]
                model = StubCausalLM(cfg, outputs)
                model.requires_grad_(False).eval()
                return model, tokenizer

            eval_out = root / "candidate_eval"
            summary, eval_map = evaluate_epoch_candidates(
                cfg,
                out.candidate_dirs,
                out.validation_losses,
                val_data,
                val_refs,
                inference_loader=inference_loader,
                output_dir=eval_out,
                official=False,
                strict_v1=False,
                require_all=False,
            )
            self.assertEqual(summary.best.global_step, 4)
            self.assertEqual(summary.final.global_step, 6)
            self.assertEqual(summary.deciding_criterion, "macro_f1_desc")
            self.assertEqual(eval_map[4].metrics["accuracy"], 1.0)
            self.assertTrue((eval_out / "selection_summary.json").is_file())
            verify_directory_checksums(eval_out / "best_adapter")

    def test_interrupted_and_resumed_pipeline_produces_identical_outputs(self):
        cfg = integration_config()
        train_data = rows()
        _, val_data, val_refs = synthetic_validation(5)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Chạy liên tục làm mốc chuẩn.
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(99)
                ref = run_training_session(
                    cfg,
                    train_data,
                    val_data,
                    val_refs,
                    model_factory=lambda _: DualTinyModel(),
                    storage_root=root / "store_ref",
                    artifacts_dir=root / "art_ref",
                    group="smoke",
                    run_id="e1-ref",
                    strict_v1=False,
                )

            # 2. Chạy dừng sau step 2 (sau checkpoint + epoch 1), rồi resume sang run mới.
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(99)
                part1 = run_training_session(
                    cfg,
                    train_data,
                    val_data,
                    val_refs,
                    model_factory=lambda _: DualTinyModel(),
                    storage_root=root / "store_split",
                    artifacts_dir=root / "art_split",
                    group="smoke",
                    run_id="e1-part1",
                    stop_requested=lambda: len(list((root / "art_split/checkpoints").glob("step_*"))) >= 1,
                    strict_v1=False,
                )
            self.assertFalse(part1.final_state.finished)
            self.assertEqual(part1.final_state.global_step, 2)

            part2 = run_training_session(
                cfg,
                train_data,
                val_data,
                val_refs,
                model_factory=lambda _: DualTinyModel(),
                storage_root=root / "store_split",
                artifacts_dir=root / "art_split",
                group="smoke",
                run_id="e1-part2",
                resume_from=root / "art_split/checkpoints",
                strict_v1=False,
                load_adapter_for_non_peft=True,
            )
            self.assertTrue(part2.final_state.finished)
            self.assertEqual(part2.parent_run_id, "e1-part1")
            self.assertEqual(part2.final_state.global_step, ref.final_state.global_step)
            self.assertAlmostEqual(part2.final_state.loss_sum, ref.final_state.loss_sum, places=10)
            self.assertEqual(sorted(part2.validation_losses), sorted(ref.validation_losses))
            for step in ref.validation_losses:
                self.assertAlmostEqual(part2.validation_losses[step], ref.validation_losses[step], places=10)

            # Đối chiếu trọng số adapter cuối cùng ở step 6 khớp từng phần tử.
            m_ref, m_split = DualTinyModel(), DualTinyModel()
            load_synthetic_adapter_into_model(ref.candidate_dirs[6], m_ref)
            load_synthetic_adapter_into_model(part2.candidate_dirs[6], m_split)
            for p_a, p_b in zip(m_ref.parameters(), m_split.parameters(), strict=True):
                self.assertTrue(torch.equal(p_a, p_b))

    def test_failure_marks_run_failed_and_preserves_prior_checkpoint(self):
        cfg = integration_config()
        train_data = rows()
        _, val_data, val_refs = synthetic_validation(5)

        class FailingModel(DualTinyModel):
            def forward(self, input_ids, attention_mask, labels):
                if self.calls >= 5:
                    raise torch.cuda.OutOfMemoryError("Simulated OOM at epoch 2")
                return super().forward(input_ids, attention_mask, labels)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                run_training_session(
                    cfg,
                    train_data,
                    val_data,
                    val_refs,
                    model_factory=lambda _: FailingModel(),
                    storage_root=root / "store_fail",
                    artifacts_dir=root / "art_fail",
                    group="smoke",
                    run_id="e1-oom",
                    strict_v1=False,
                )

            meta = json.loads(
                (root / "store_fail/results" / cfg.experiment.experiment_id / "e1-oom/metadata.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(meta["status"], "failed")
            self.assertEqual(meta["error"]["type"], "OutOfMemoryError")
            # Checkpoint ở step 2 trước sự cố vẫn nguyên vẹn và hợp lệ.
            verify_directory_checksums(root / "art_fail/checkpoints/step_000002")


if __name__ == "__main__":
    unittest.main()
