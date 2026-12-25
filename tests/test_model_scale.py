"""Kiểm thử CPU cho khảo sát quy mô mô hình Bước 20 (Qwen2.5-1.5B và Qwen2.5-0.5B)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from scripts.run_model_scale import (
    build_scale_report,
    ensure_test_not_evaluated_twice,
    plot_model_scale_figures,
    verify_epoch1_permutation,
)
from src.models.qwen_scale import check_scale_snapshot, verify_scale_tokenizer_parity
from src.scale_config import (
    E1_EPOCH1_PERMUTATION_SHA256,
    EXPECTED_SCALE_HASHES,
    QWEN25_CHAT_TEMPLATE_SHA256,
    QWEN25_TOKENIZER_CONFIG_SHA256,
    QWEN25_TOKENIZER_JSON_SHA256,
    SCALE_CONFIG_PATHS,
    ScaleConfig,
    expected_lora_params_for_scale,
    load_scale,
)
from src.training.validation import revalidate_strict_config


class TestModelScaleCPU(unittest.TestCase):
    def test_scale_configs_params_and_locked_hashes(self) -> None:
        expected_params = {"1_5b": 9_232_384, "0_5b": 4_399_104}
        expected_blocks = {"1_5b": 28, "0_5b": 24}
        expected_proj = {"1_5b": 196, "0_5b": 168}

        for key in ("1_5b", "0_5b"):
            self.assertTrue(SCALE_CONFIG_PATHS[key].is_file())
            cfg = load_scale(key)
            self.assertEqual(cfg.experiment.lora.expected_blocks, expected_blocks[key])
            self.assertEqual(cfg.experiment.lora.expected_trainable_parameters, expected_params[key])
            self.assertEqual(expected_lora_params_for_scale(key), expected_params[key])
            self.assertEqual(cfg.experiment.lora.expected_projections, expected_proj[key])
            self.assertEqual(cfg.experiment.lora.expected_tensors, 2 * expected_proj[key])
            self.assertEqual(cfg.research_hash(), EXPECTED_SCALE_HASHES[key])
            self.assertEqual(cfg.experiment.plan.total_optimizer_steps, 2142)
            self.assertEqual(cfg.experiment.plan.warmup_steps, 65)
            self.assertEqual(cfg.experiment.plan.candidate_steps, (714, 1428, 2142))
            self.assertIsInstance(revalidate_strict_config(cfg), ScaleConfig)

    def test_scale_config_rejects_invalid_mutations(self) -> None:
        raw = load_scale("1_5b").to_dict()
        bad_rank = json.loads(json.dumps(raw))
        bad_rank["experiment"]["lora"]["r"] = 4
        with self.assertRaises(ValueError):
            ScaleConfig.model_validate(bad_rank)

        bad_params = json.loads(json.dumps(raw))
        bad_params["experiment"]["lora"]["expected_trainable_parameters"] = 14_966_784
        with self.assertRaises(ValueError):
            ScaleConfig.model_validate(bad_params)

        bad_lr = json.loads(json.dumps(raw))
        bad_lr["experiment"]["optimizer"]["learning_rate"] = 2e-4
        with self.assertRaises(ValueError):
            ScaleConfig.model_validate(bad_lr)

    def test_epoch1_permutation_matches_e1(self) -> None:
        for key in ("1_5b", "0_5b"):
            self.assertEqual(verify_epoch1_permutation(load_scale(key)), E1_EPOCH1_PERMUTATION_SHA256)

    def test_snapshots_and_tokenizer_parity_when_present(self) -> None:
        cache = Path(".cache/huggingface/hub")
        for key in ("1_5b", "0_5b"):
            cfg = load_scale(key)
            repo = cache / ("models--" + cfg.model.model_id.replace("/", "--")) / "snapshots" / cfg.model.model_revision
            if not repo.is_dir():
                continue
            check_scale_snapshot(cfg, cache=cache)
            hashes = verify_scale_tokenizer_parity(cfg, cache=cache)
            self.assertEqual(hashes["tokenizer_json_sha256"], QWEN25_TOKENIZER_JSON_SHA256)
            self.assertEqual(hashes["tokenizer_config_sha256"], QWEN25_TOKENIZER_CONFIG_SHA256)
            self.assertEqual(hashes["chat_template_sha256"], QWEN25_CHAT_TEMPLATE_SHA256)

    def test_single_test_evaluation_guard_blocks_rerun(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test_summary.json"
            ensure_test_not_evaluated_twice(p)
            p.write_text("{}", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                ensure_test_not_evaluated_twice(p)

    def test_plot_and_report_generation_synthetic(self) -> None:
        def fake_m(mf1: float, acc: float, nf1: float) -> dict:
            return {
                "macro_f1": mf1,
                "accuracy": acc,
                "weighted_f1": acc - 0.002,
                "invalid_count": 0,
                "per_class": [
                    {"id": 0, "name": "Tiêu cực", "precision": 0.9, "recall": 0.9, "f1": 0.9, "support": 705},
                    {"id": 1, "name": "Trung tính", "precision": nf1, "recall": nf1, "f1": nf1, "support": 73},
                    {"id": 2, "name": "Tích cực", "precision": 0.92, "recall": 0.92, "f1": 0.92, "support": 805},
                ],
            }

        comp = {
            "delta_macro_f1_pp": 12.5,
            "bootstrap_ci_95_pp": [9.5, 15.5],
            "improved": 300,
            "degraded": 40,
            "net_correct_gain": 260,
            "mcnemar_exact_two_sided_p": 1e-40,
        }
        records = [
            {
                "scale_key": "1_5b",
                "label": "Qwen2.5-1.5B",
                "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
                "blocks": 28,
                "base_params": 1_543_714_304,
                "trainable_params": 9_232_384,
                "trainable_percent": 0.5945,
                "best_epoch": 3,
                "best_step": 2142,
                "candidates": [
                    {"epoch": 1, "global_step": 714, "validation_loss": 0.06, "macro_f1": 0.80, "accuracy": 0.92, "neutral_f1": 0.55, "invalid_rate": 0.0},
                    {"epoch": 2, "global_step": 1428, "validation_loss": 0.05, "macro_f1": 0.82, "accuracy": 0.93, "neutral_f1": 0.58, "invalid_rate": 0.0},
                    {"epoch": 3, "global_step": 2142, "validation_loss": 0.05, "macro_f1": 0.83, "accuracy": 0.94, "neutral_f1": 0.60, "invalid_rate": 0.0},
                ],
                "val_zero_shot": fake_m(0.60, 0.75, 0.30),
                "val_qlora": fake_m(0.83, 0.94, 0.60),
                "test_zero_shot": fake_m(0.58, 0.74, 0.28),
                "test_qlora": fake_m(0.81, 0.93, 0.56),
                "paired_test_vs_zs": comp,
                "paired_test_vs_3b": {**comp, "delta_macro_f1_pp": -3.0, "bootstrap_ci_95_pp": [-5.0, -1.0]},
                "train_wall_minutes": 85.0,
                "train_peak_allocated_mib": 2800.0,
                "train_peak_reserved_mib": 3400.0,
                "adapter_mib": 35.25,
                "val_zs_sps": 18.0,
                "val_qlora_sps": 11.5,
                "test_zs_sps": 18.5,
                "test_qlora_sps": 11.2,
            },
            {
                "scale_key": "3b",
                "label": "Qwen2.5-3B",
                "model_id": "Qwen/Qwen2.5-3B-Instruct",
                "blocks": 36,
                "base_params": 3_085_938_688,
                "trainable_params": 14_966_784,
                "trainable_percent": 0.4827,
                "best_epoch": 3,
                "best_step": 2142,
                "candidates": [],
                "val_zero_shot": fake_m(0.708, 0.826, 0.44),
                "val_qlora": fake_m(0.863, 0.953, 0.657),
                "test_zero_shot": fake_m(0.693, 0.819, 0.401),
                "test_qlora": fake_m(0.841, 0.941, 0.606),
                "paired_test_vs_zs": comp,
                "paired_test_vs_3b": None,
                "train_wall_minutes": 165.28,
                "train_peak_allocated_mib": 4403.68,
                "train_peak_reserved_mib": 5176.00,
                "adapter_mib": 57.16,
                "val_zs_sps": 12.84,
                "val_qlora_sps": 8.16,
                "test_zs_sps": 13.56,
                "test_qlora_sps": 7.97,
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            figs = plot_model_scale_figures(records, root / "figures")
            self.assertEqual(figs, ["37_model_scale_macro_f1.png", "38_model_scale_cost.png"])
            for name in figs:
                self.assertGreater((root / "figures" / name).stat().st_size, 10_000)
            rep = build_scale_report(records, report_path=root / "20_model_scale_results.md")
            text = rep.read_text(encoding="utf-8")
            self.assertIn("Qwen2.5-1.5B", text)
            self.assertIn("37_model_scale_macro_f1.png", text)


if __name__ == "__main__":
    unittest.main()
