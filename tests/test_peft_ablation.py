"""Kiểm thử CPU cho cấu hình, cổng kiểm định, dừng tại Epoch 1, A4 và quy tắc diễn giải ablation (Bước 19)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import torch

from scripts.probe_a4_bf16_feasibility import classify_a4_probe_result
from scripts.run_peft_ablation import (
    evaluate_ablation_significance,
    verify_epoch1_permutation_matches_e1,
)
from src.ablation_config import (
    ABLATION_CONFIG_PATHS,
    ATTN_TARGETS,
    E1_EPOCH1_PERMUTATION_SHA256,
    E1_RESEARCH_HASH,
    EXPECTED_ABLATION_HASHES,
    AblationConfig,
    expected_lora_params_qwen3b,
    load_ablation,
)
from src.e1_config import load_e1
from src.training.loop import lr_factor
from src.training.pipeline import run_training_session
from src.training.sampler import EpochSampler
from src.training.validation import (
    evaluate_generation,
    evaluate_validation_loss,
    revalidate_strict_config,
)
from tests.test_e1_integration import DualTinyModel, integration_config
from tests.test_e1_training_loop import rows
from tests.test_e1_validation import synthetic_validation


class TestPeftAblationCPU(unittest.TestCase):
    def test_a0_to_a3_configs_params_and_research_hashes(self) -> None:
        e1_cfg = load_e1()
        expected_params = {
            "a0": 14_966_784,
            "a1": 7_483_392,
            "a2": 29_933_568,
            "a3": 3_686_400,
        }
        expected_projections = {"a0": 252, "a1": 252, "a2": 252, "a3": 144}

        for key in ("a0", "a1", "a2", "a3"):
            self.assertTrue(ABLATION_CONFIG_PATHS[key].is_file(), f"Thiếu {ABLATION_CONFIG_PATHS[key]}")
            cfg = load_ablation(key)
            self.assertEqual(cfg.experiment.lora.expected_trainable_parameters, expected_params[key])
            self.assertEqual(cfg.experiment.lora.expected_projections, expected_projections[key])
            self.assertEqual(cfg.experiment.lora.expected_tensors, 2 * expected_projections[key])
            self.assertEqual(cfg.research_hash(), EXPECTED_ABLATION_HASHES[key])
            self.assertEqual(cfg.experiment.plan.total_optimizer_steps, 2142)
            self.assertEqual(cfg.experiment.plan.warmup_steps, 65)
            self.assertEqual(cfg.experiment.target_stop_step, 714)

        # A0 bắt buộc trùng tuyệt đối research_hash của E1.
        self.assertEqual(load_ablation("a0").research_hash(), e1_cfg.research_hash())
        self.assertEqual(load_ablation("a0").research_hash(), E1_RESEARCH_HASH)

        # Công thức độc lập tính đúng cả 7 module và 4 Attention.
        self.assertEqual(expected_lora_params_qwen3b(8, ATTN_TARGETS), 3_686_400)

    def test_ablation_config_rejects_invalid_mutations(self) -> None:
        raw = load_ablation("a1").to_dict()
        # Sai tỷ lệ alpha / r != 2
        bad_alpha = json.loads(json.dumps(raw))
        bad_alpha["experiment"]["lora"]["lora_alpha"] = 16
        with self.assertRaises(ValueError):
            AblationConfig.model_validate(bad_alpha)

        # Sai expected_trainable_parameters
        bad_cnt = json.loads(json.dumps(raw))
        bad_cnt["experiment"]["lora"]["expected_trainable_parameters"] = 14_966_784
        with self.assertRaises(ValueError):
            AblationConfig.model_validate(bad_cnt)

        # A3 không được đổi đồng thời rank != 8
        raw_a3 = load_ablation("a3").to_dict()
        raw_a3["experiment"]["lora"]["r"] = 4
        raw_a3["experiment"]["lora"]["lora_alpha"] = 8
        raw_a3["experiment"]["lora"]["expected_trainable_parameters"] = expected_lora_params_qwen3b(4, ATTN_TARGETS)
        with self.assertRaises(ValueError):
            AblationConfig.model_validate(raw_a3)

    def test_epoch1_permutation_matches_e1_and_saved_e1_epoch2(self) -> None:
        for key in ("a0", "a1", "a2", "a3"):
            cfg = load_ablation(key)
            perm = verify_epoch1_permutation_matches_e1(cfg)
            self.assertEqual(perm, E1_EPOCH1_PERMUTATION_SHA256)

        # Đối chiếu thêm epoch 2 với checkpoint thật của E1 nếu có trên máy.
        e1_ckpt = Path("adapters/e1_uit_vsfc_qwen3b_qlora_nf4/checkpoints/step_002142/training_state.json")
        if e1_ckpt.is_file():
            saved = json.loads(e1_ckpt.read_text(encoding="utf-8"))
            s2 = EpochSampler(11424, 42, 2, saved["dataset_fingerprint"])
            self.assertEqual(s2.state.permutation_sha256, saved["training_state"]["sampler"]["permutation_sha256"])

    def test_option_ii_stop_at_epoch1_completes_val_loss_and_candidate(self) -> None:
        # Mô phỏng lịch 3 epoch (6 bước tổng, 2 bước/epoch, warmup=1) nhưng dừng sạch tại bước 2 (cuối Epoch 1).
        cfg = integration_config()
        train_ds = rows()
        _, val_ds, val_labels = synthetic_validation(5)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifacts = root / "artifacts"
            target_step = cfg.experiment.plan.optimizer_steps_per_epoch  # 2

            def stop_at_epoch1() -> bool:
                ptr = artifacts / "checkpoints/latest.json"
                if ptr.is_file():
                    return int(json.loads(ptr.read_text(encoding="utf-8")).get("global_step", 0)) >= target_step
                return False

            out = run_training_session(
                cfg,
                train_ds,
                val_ds,
                val_labels,
                model_factory=lambda _: DualTinyModel(),
                storage_root=root,
                artifacts_dir=artifacts,
                group="E2",
                stop_requested=stop_at_epoch1,
                strict_v1=False,
            )
            self.assertEqual(out.final_state.global_step, target_step)
            self.assertFalse(out.final_state.finished)
            self.assertTrue(out.final_state.epoch_complete)
            self.assertEqual(sorted(out.validation_losses.keys()), [target_step])
            self.assertEqual(sorted(out.candidate_dirs.keys()), [target_step])
            # LR tại bước cuối Epoch 1 phải khớp chính xác lịch 3 epoch.
            expected_lr_next = cfg.experiment.optimizer.learning_rate * lr_factor(
                target_step, cfg.experiment.plan.warmup_steps, cfg.experiment.plan.total_optimizer_steps
            )
            self.assertAlmostEqual(out.final_state.learning_rate_next, expected_lr_next, places=12)

    def test_a4_classification_logic(self) -> None:
        st_oom, _ = classify_a4_probe_result(
            oom_occurred=True, timed_out=False, completed_step=False,
            peak_reserved_mib=6100.0, nvml_total_mib=6141.0, nvml_used_mib=6050.0,
            step_seconds=None, ram_drop_gib=1.0, rss_increase_mib=1000.0,
        )
        self.assertEqual(st_oom, "OOM")

        st_to, _ = classify_a4_probe_result(
            oom_occurred=False, timed_out=True, completed_step=False,
            peak_reserved_mib=None, nvml_total_mib=6141.0, nvml_used_mib=None,
            step_seconds=None, ram_drop_gib=None, rss_increase_mib=None,
        )
        self.assertEqual(st_to, "OOM")

        st_sys, _ = classify_a4_probe_result(
            oom_occurred=False, timed_out=False, completed_step=True,
            peak_reserved_mib=6300.0, nvml_total_mib=6141.0, nvml_used_mib=6000.0,
            step_seconds=25.0, ram_drop_gib=4.0, rss_increase_mib=3000.0,
        )
        self.assertEqual(st_sys, "SYSMEM_FALLBACK")

        st_ok, _ = classify_a4_probe_result(
            oom_occurred=False, timed_out=False, completed_step=True,
            peak_reserved_mib=4800.0, nvml_total_mib=6141.0, nvml_used_mib=5000.0,
            step_seconds=1.2, ram_drop_gib=0.8, rss_increase_mib=900.0,
        )
        self.assertEqual(st_ok, "FEASIBLE")

    def test_ablation_significance_rule_with_repro_noise(self) -> None:
        # Vượt nhiễu (2.0 > 0.5) VÀ CI không chứa 0 => True
        r1 = evaluate_ablation_significance(2.0, [0.4, 3.6], repro_noise_pp=0.5)
        self.assertTrue(r1["meaningful_difference"])

        # CI không chứa 0 nhưng không vượt sàn nhiễu (0.4 <= 0.5) => False
        r2 = evaluate_ablation_significance(0.4, [0.1, 0.7], repro_noise_pp=0.5)
        self.assertFalse(r2["meaningful_difference"])

        # Vượt sàn nhiễu (1.2 > 0.5) nhưng CI chứa 0 => False
        r3 = evaluate_ablation_significance(1.2, [-0.3, 2.7], repro_noise_pp=0.5)
        self.assertFalse(r3["meaningful_difference"])

    def test_validation_strict_config_rejects_invalid_type(self) -> None:
        """Kiểm định chặt chẽ strict_v1 chỉ chấp nhận E1Config hoặc AblationConfig, từ chối kiểu lạ."""
        # Kiểu hợp lệ phải vượt qua kiểm định lại.
        self.assertIsInstance(revalidate_strict_config(load_e1()), type(load_e1()))
        self.assertIsInstance(revalidate_strict_config(load_ablation("a0")), AblationConfig)

        class FakeConfig:
            def to_dict(self) -> dict:
                return {}

            @classmethod
            def model_validate(cls, data: dict):
                return cls()

        fake = FakeConfig()
        with self.assertRaises(TypeError):
            revalidate_strict_config(fake)
        with self.assertRaises(TypeError):
            evaluate_validation_loss(DualTinyModel(), [], {}, fake, strict_v1=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_generation(DualTinyModel().eval(), None, [], {}, fake, strict_v1=True)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
