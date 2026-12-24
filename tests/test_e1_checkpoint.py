"""Kiểm thử bước 15.6: checkpoint nguyên tử, SHA-256, retention, khôi phục sau lỗi và đối chiếu resume."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from torch.nn import functional as F

from src.training.checkpoint import (
    COMPLETE_MARKER,
    LATEST_POINTER,
    find_latest_valid_checkpoint,
    load_checkpoint_into_loop,
    restore_rng_state,
    save_candidate_adapter,
    save_training_checkpoint,
    verify_directory_checksums,
)
from tests.test_e1_training_loop import fixture_config, ready, rows


class CheckpointTests(unittest.TestCase):
    def test_atomic_save_verify_and_retention_preserves_candidates(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt_dir = root / "checkpoints"
            cand_dir = root / "candidates"

            session = ready(run_id="run-1")
            saved_steps: list[int] = []
            saved_candidates: list[Path] = []

            def on_event(name, state, fields):
                if name == "checkpoint":
                    meta = save_training_checkpoint(ckpt_dir, session, state, keep_latest=2)
                    saved_steps.append(meta.global_step)
                elif name == "candidate_adapter":
                    path = save_candidate_adapter(
                        cand_dir,
                        session.model,
                        session.config,
                        epoch=state.sampler.epoch + 1,
                        global_step=state.global_step,
                        validation_loss=0.25,
                        run_id=state.run_id,
                        parent_run_id=state.parent_run_id,
                    )
                    saved_candidates.append(path)

            session.run(rows(), on_event)

            # Fixture có 3 checkpoint ở step 2, 4, 6; retention=2 chỉ giữ step 4 và 6.
            self.assertEqual(saved_steps, [2, 4, 6])
            remaining = sorted(p.name for p in ckpt_dir.iterdir() if p.is_dir())
            self.assertEqual(remaining, ["step_000004", "step_000006"])
            self.assertTrue((ckpt_dir / LATEST_POINTER).is_file())

            # Cả 3 adapter ứng viên vẫn được giữ độc lập với retention!
            self.assertEqual(len(saved_candidates), 3)
            for path in saved_candidates:
                self.assertTrue(path.is_dir())
                verify_directory_checksums(path)

    def test_continuous_vs_interrupted_disk_resume_equivalence_with_dropout(self):
        """Chạy liên tục so với dừng ở checkpoint trên đĩa rồi resume bằng run_id mới."""
        def add_dropout(model):
            model.proj.lora_A.default.register_forward_hook(
                lambda module, inputs, output: F.dropout(output, p=0.2, training=module.training)
            )

        with TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "checkpoints"

            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(77)
                continuous = ready(run_id="run-continuous")
                add_dropout(continuous.model)
                continuous_steps: list[tuple[int, float, float]] = []

                def track_continuous(name, state, fields):
                    if name == "optimizer_step":
                        continuous_steps.append((state.global_step, fields["loss"], fields["learning_rate_used"]))
                    elif name == "checkpoint" and state.global_step == 2:
                        save_training_checkpoint(ckpt_dir, continuous, state, keep_latest=2)

                ref_final = continuous.run(rows(), track_continuous)
                ref_rng = torch.get_rng_state()

            # Bắt đầu tiến trình mới từ checkpoint step_000002 trên đĩa (run_id mới).
            resumed = ready(run_id="run-resumed")
            add_dropout(resumed.model)
            latest = find_latest_valid_checkpoint(ckpt_dir, resumed.config)
            self.assertEqual(latest.global_step, 2)
            _, rng_state = load_checkpoint_into_loop(latest.directory, resumed, load_adapter_for_non_peft=True)
            restore_rng_state(rng_state)

            resumed_events: list[str] = []
            resumed_steps: list[tuple[int, float, float]] = []

            def track_resumed(name, state, fields):
                resumed_events.append(name)
                if name == "optimizer_step":
                    resumed_steps.append((state.global_step, fields["loss"], fields["learning_rate_used"]))

            final_resumed = resumed.run(rows(), track_resumed)

            # Trạng thái cuối khớp hoàn toàn (chỉ khác run_id và parent_run_id).
            self.assertEqual(final_resumed, replace(ref_final, run_id="run-resumed", parent_run_id="run-continuous"))
            self.assertEqual(resumed_steps, continuous_steps[2:])
            # Các sự kiện pending sau checkpoint step 2 phải được thực hiện đầy đủ trước epoch 1.
            self.assertEqual(resumed_events[:3], ["epoch_end", "validation_loss", "candidate_adapter"])
            self.assertTrue(torch.equal(torch.get_rng_state(), ref_rng))
            for p_ref, p_res in zip(continuous.model.parameters(), resumed.model.parameters(), strict=True):
                self.assertTrue(torch.equal(p_ref, p_res))

    def test_recovery_ignores_incomplete_and_corrupted_latest_checkpoint(self):
        with TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "checkpoints"
            session = ready(run_id="run-crash")

            def on_event(name, state, fields):
                if name == "checkpoint" and state.global_step in (2, 4):
                    save_training_checkpoint(ckpt_dir, session, state, keep_latest=2)

            session.run(rows(), on_event)

            # Mô phỏng mất điện: tạo một thư mục tạm dở dang và làm hỏng checkpoint step 4.
            (ckpt_dir / "step_000006.tmp.deadbeef").mkdir()
            bad = ckpt_dir / "step_000004/training_state.json"
            bad.write_text(bad.read_text(encoding="utf-8") + " ", encoding="utf-8")

            # Bộ khôi phục phải bỏ qua bản dở dang + bản hỏng step 4 và quay về step 2 hợp lệ!
            recovered = find_latest_valid_checkpoint(ckpt_dir, session.config)
            self.assertEqual(recovered.global_step, 2)

            # Nếu xóa COMPLETE của step 2 luôn thì phải từ chối hoàn toàn.
            (ckpt_dir / "step_000002" / COMPLETE_MARKER).unlink()
            with self.assertRaisesRegex(ValueError, "Không tìm thấy checkpoint hợp lệ"):
                find_latest_valid_checkpoint(ckpt_dir, session.config)

    def test_rejects_incompatible_research_hash_on_resume(self):
        with TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "checkpoints"
            session = ready(run_id="run-a")
            session.run(
                rows(),
                lambda name, state, _: save_training_checkpoint(ckpt_dir, session, state) if name == "checkpoint" else None,
                stop_requested=lambda: session.state.global_step == 2,
            )

            # Đổi cấu hình nghiên cứu -> phải bị từ chối khi resume.
            other_cfg = fixture_config()
            other_exp = other_cfg.experiment.model_copy(
                update={"checkpoint": other_cfg.experiment.checkpoint.model_copy(update={"interval_steps": 3})}
            )
            other_session = ready(other_cfg.model_copy(update={"experiment": other_exp}), run_id="run-b")
            with self.assertRaisesRegex(ValueError, "research_hash"):
                load_checkpoint_into_loop(ckpt_dir / "step_000002", other_session, load_adapter_for_non_peft=True)


if __name__ == "__main__":
    unittest.main()
