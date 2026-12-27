"""Kiểm thử CPU cho phân tích thống kê 15.13–15.15, chuẩn hóa Test, reports/data/, examples.json và Demo Tornado."""

import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import torch
import tornado.testing

from demo.app import (
    DEFAULT_EXAMPLES,
    SentimentEngine,
    build_tornado_app,
    compute_label_probabilities_from_logits,
    load_examples,
    load_real_benchmarks,
)
from scripts.analyze_e1_results import (
    E0_FEW_RUN,
    E0_ZERO_RUN,
    _plot_figures,
    _read_jsonl,
    _render_reports,
    paired_comparison,
)
from scripts.evaluate_uit_vsfc_test import normalize_for_model

ROOT = Path(__file__).resolve().parents[1]


class _TinyScoreModel:
    """Mô hình giả lập trên CPU trả logits cố định cho kiểm thử xác suất chuỗi nhiều token."""

    def __init__(self, vocab_size: int = 20, preferred_token: int = 7) -> None:
        self.vocab_size = vocab_size
        self.preferred_token = preferred_token

    def __call__(self, input_ids, attention_mask=None, use_cache=False):
        bsz, seqlen = input_ids.shape
        logits = torch.zeros((bsz, seqlen, self.vocab_size), dtype=torch.float32)
        logits[:, :, self.preferred_token] = 2.0
        return type("Out", (), {"logits": logits})()


class AnalysisAndTestEvalTests(unittest.TestCase):
    def test_paired_comparison_reproduces_exact_locked_e0_numbers(self):
        """Đối chiếu trực tiếp hàm paired_comparison với số liệu đã khóa của báo cáo 14.5."""
        if not (E0_ZERO_RUN / "predictions.jsonl").is_file():
            self.skipTest("Bản clone sạch không chứa results/.../predictions.jsonl")
        zero_preds = _read_jsonl(E0_ZERO_RUN / "predictions.jsonl")
        few_preds = _read_jsonl(E0_FEW_RUN / "predictions.jsonl")
        comp = paired_comparison(zero_preds, few_preds, repetitions=10_000, seed=42)

        self.assertEqual(comp["n"], 1583)
        self.assertEqual(comp["both_correct"], 1240)
        self.assertEqual(comp["both_wrong"], 189)
        self.assertEqual(comp["improved"], 86)
        self.assertEqual(comp["degraded"], 68)
        self.assertEqual(comp["net_correct_gain"], 18)
        self.assertEqual(comp["prediction_changed"], 226)
        self.assertAlmostEqual(comp["delta_macro_f1_pp"], 0.155148, places=4)
        self.assertAlmostEqual(comp["bootstrap_ci_95_pp"][0], -2.8909, places=3)
        self.assertAlmostEqual(comp["bootstrap_ci_95_pp"][1], 3.3827, places=3)
        self.assertAlmostEqual(comp["mcnemar_exact_two_sided_p"], 0.1705165486, places=7)

    def test_plot_figures_and_render_reports_synthetic(self):
        if not (E0_ZERO_RUN / "predictions.jsonl").is_file():
            self.skipTest("Bản clone sạch không chứa results/.../predictions.jsonl")
        zero_m = json.loads((E0_ZERO_RUN / "metrics.json").read_text(encoding="utf-8"))
        few_m = json.loads((E0_FEW_RUN / "metrics.json").read_text(encoding="utf-8"))
        zero_preds = _read_jsonl(E0_ZERO_RUN / "predictions.jsonl")
        few_preds = _read_jsonl(E0_FEW_RUN / "predictions.jsonl")
        comp = paired_comparison(zero_preds, few_preds, repetitions=200, seed=42)

        train_data = {
            "steps": [
                {"global_step": s, "loss": 1.0 / (s + 1), "learning_rate_used": 1e-4 * (s / 10),
                 "grad_norm_before": 1.2, "training_seconds": 5.0}
                for s in range(1, 11)
            ],
            "summaries": [{"global_step": 5, "loss": 0.35}, {"global_step": 10, "loss": 0.15}],
            "validation_losses": [],
        }
        candidates = [
            {"epoch": 1, "global_step": 714, "validation_loss": 0.28, "macro_f1": 0.78,
             "accuracy": 0.88, "weighted_f1": 0.88, "neutral_f1": 0.56, "invalid_rate": 0.0},
            {"epoch": 2, "global_step": 1428, "validation_loss": 0.25, "macro_f1": 0.80,
             "accuracy": 0.89, "weighted_f1": 0.89, "neutral_f1": 0.60, "invalid_rate": 0.0},
            {"epoch": 3, "global_step": 2142, "validation_loss": 0.26, "macro_f1": 0.79,
             "accuracy": 0.89, "weighted_f1": 0.89, "neutral_f1": 0.58, "invalid_rate": 0.0},
        ]
        selection = {
            "research_hash": "47e880d682b81b75986bc427db21110c99cfa0b023154be844ccdd19f201812d",
            "deciding_criterion": "macro_f1_desc",
            "best": {"epoch": 2, "global_step": 1428},
            "final": {"epoch": 3, "global_step": 2142},
        }
        efficiency = {
            "Zero-shot": {"samples_per_second": 12.84, "peak_reserved_mib": 2160.0},
            "Five-shot": {"samples_per_second": 5.79, "peak_reserved_mib": 2476.0},
            "E1 QLoRA": {"samples_per_second": 11.50, "peak_reserved_mib": 2250.0},
        }
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            figs = _plot_figures(
                root / "figures",
                train_data=train_data,
                candidates=candidates,
                e0_zero_metrics=zero_m,
                e0_few_metrics=few_m,
                e1_best_metrics=few_m,
                comp_zero=comp,
                comp_few=comp,
                efficiency=efficiency,
            )
            self.assertEqual(len(figs), 6)
            for name in figs:
                self.assertGreater((root / "figures" / name).stat().st_size, 5000)

            p_res, p_sum = _render_reports(
                reports_dir=root / "reports",
                training_manifest={"final_step": 2142, "total_optimizer_steps": 2142},
                eval_manifest={"eval_run_id": "test-run", "best_adapter_dir": "adapters/test/best_adapter"},
                selection=selection,
                candidates=candidates,
                e0_zero_metrics=zero_m,
                e0_few_metrics=few_m,
                e1_best_metrics=few_m,
                comp_zero=comp,
                comp_few=comp,
                efficiency=efficiency,
                train_summary={
                    "total_train_wall_minutes": 180.0,
                    "sum_step_minutes": 170.0,
                    "first_step_loss": 0.9,
                    "last_step_loss": 0.1,
                    "mean_grad_norm_before": 1.2,
                    "max_grad_norm_before": 2.5,
                },
            )
            self.assertIn("Epoch 2", p_res.read_text(encoding="utf-8"))
            self.assertIn("RQ1", p_sum.read_text(encoding="utf-8"))

    def test_normalize_for_model_preserves_newlines(self):
        self.assertEqual(normalize_for_model("  Thầy   giảng\t hay \n Rất tốt  "), "Thầy giảng hay \n Rất tốt")
        with self.assertRaises(TypeError):
            normalize_for_model(123)  # type: ignore[arg-type]

    def test_examples_json_validation_only_and_required_categories(self):
        examples = load_examples(DEFAULT_EXAMPLES)
        self.assertGreaterEqual(len(examples), 8)
        cats = [e["category"] for e in examples]
        self.assertGreaterEqual(cats.count("base_wrong_e1_right"), 4)
        self.assertGreaterEqual(cats.count("neutral_e1_right"), 2)
        self.assertGreaterEqual(cats.count("hard_e1_wrong"), 1)
        for ex in examples:
            self.assertEqual(ex["split"], "validation")
            self.assertIsInstance(ex["original_index"], int)
            self.assertIn(ex["true_id"], (0, 1, 2))
            self.assertTrue(ex["sentence"].strip())
            self.assertIn("recorded_base_zero_shot_name", ex)
            self.assertIn("recorded_e1_qlora_name", ex)
            self.assertIn(ex["true_topic_id"], (0, 1, 2, 3))
            self.assertIn("recorded_e2_topic_name", ex)

    def test_load_real_benchmarks_prefers_reports_data_without_results_dir(self):
        """Chứng minh demo đọc được đầy đủ số liệu chỉ từ reports/data/ khi clone sạch không có results/."""
        with TemporaryDirectory() as tmp:
            clone_root = Path(tmp)
            shutil.copytree(ROOT / "reports/data", clone_root / "reports/data")
            (clone_root / "figures").mkdir()
            bench = load_real_benchmarks(clone_root)
            self.assertEqual(bench["data_source"], "reports/data")
            self.assertGreaterEqual(len(bench["validation_rows"]), 9)
            self.assertGreaterEqual(len(bench["test_rows"]), 5)
            self.assertEqual(len(bench["topic_rows"]), 4)
            self.assertAlmostEqual(bench["validation"]["e0_zero_shot"]["macro_f1"], 70.7954, places=3)
            self.assertAlmostEqual(bench["validation"]["e1_qlora"]["macro_f1"], 86.2613, places=3)
            self.assertAlmostEqual(bench["test"]["e1_qlora"]["macro_f1"], 84.0559, places=3)
            self.assertAlmostEqual(bench["test"]["e2_topic_qlora"]["macro_f1"], 79.8846, places=3)
            self.assertIsNotNone(bench["model_info"])
            self.assertEqual(bench["model_info"]["lora_r"], 8)

    def test_load_real_benchmarks_hides_missing_files_no_fake_numbers(self):
        with TemporaryDirectory() as tmp:
            empty_root = Path(tmp)
            bench = load_real_benchmarks(empty_root)
            self.assertEqual(bench["validation_rows"], [])
            self.assertEqual(bench["test_rows"], [])
            self.assertIsNone(bench["model_info"])
            self.assertEqual(bench["figures"], [])

    def test_sequence_log_likelihood_softmax_multi_token(self):
        model = _TinyScoreModel(vocab_size=20, preferred_token=7)
        seqs = {0: [1, 2, 3], 1: [4, 5, 6], 2: [7, 7, 7]}
        res = compute_label_probabilities_from_logits(model, [10, 11, 12], seqs, device="cpu")
        probs = res["probabilities"]
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=5)
        self.assertGreater(probs["Tích cực"], probs["Tiêu cực"])
        self.assertAlmostEqual(probs["Tiêu cực"], probs["Trung tính"], places=5)
        # Chênh lệch log-likelihood giữa nhãn 2 ([7,7,7]) và nhãn 0 ([1,2,3]) đúng bằng 3 * 2.0 = 6.0.
        self.assertAlmostEqual(
            res["log_likelihoods"]["Tích cực"] - res["log_likelihoods"]["Tiêu cực"],
            6.0,
            places=3,
        )


class DemoAppTests(tornado.testing.AsyncHTTPTestCase):
    def get_app(self):
        return build_tornado_app(SentimentEngine(mock=True))

    def test_demo_endpoints(self):
        res_home = self.fetch("/")
        self.assertEqual(res_home.code, 200)
        html = res_home.body.decode("utf-8")
        self.assertIn("Vietnamese-SLM-PEFT", html)
        self.assertNotIn("Phân loại Cảm xúc Phản hồi Sinh viên", html)
        self.assertIn("log-likelihood", html)

        res_status = self.fetch("/api/status")
        self.assertEqual(res_status.code, 200)
        status = json.loads(res_status.body.decode("utf-8"))
        self.assertTrue(status["mock"])
        self.assertGreaterEqual(len(status["examples"]), 8)

        res_bench = self.fetch("/api/benchmarks")
        self.assertEqual(res_bench.code, 200)
        bench = json.loads(res_bench.body.decode("utf-8"))
        self.assertEqual(bench["data_source"], "reports/data")
        self.assertAlmostEqual(bench["validation"]["e0_zero_shot"]["macro_f1"], 70.7954, places=3)
        self.assertAlmostEqual(bench["validation"]["e0_five_shot"]["macro_f1"], 70.9506, places=3)
        self.assertGreaterEqual(len(bench["figures"]), 5)

        res_pred = self.fetch(
            "/api/predict",
            method="POST",
            body=json.dumps({"text": "Thầy giảng bài rất nhiệt tình và dễ hiểu."}).encode("utf-8"),
        )
        self.assertEqual(res_pred.code, 200)
        pred = json.loads(res_pred.body.decode("utf-8"))
        self.assertEqual(pred["base_zero_shot"]["label_name"], "Tích cực")
        self.assertEqual(pred["e1_qlora"]["label_name"], "Tích cực")
        self.assertEqual(pred["e2_topic_qlora"]["label_name"], "Giảng viên")
        self.assertIn("latency_ms", pred["base_zero_shot"])
        self.assertIn("confidence", pred["e1_qlora"])
        self.assertIn("confidence", pred["e2_topic_qlora"])
        self.assertAlmostEqual(sum(pred["e1_qlora"]["confidence"]["probabilities"].values()), 1.0, places=4)
        self.assertAlmostEqual(sum(pred["e2_topic_qlora"]["confidence"]["probabilities"].values()), 1.0, places=4)

        res_batch = self.fetch(
            "/api/batch",
            method="POST",
            body=json.dumps({"texts": ["Phòng học quá nóng và hỏng.", "Lớp học vào thứ hai."]}).encode("utf-8"),
        )
        self.assertEqual(res_batch.code, 200)
        batch = json.loads(res_batch.body.decode("utf-8"))
        self.assertEqual(batch["count"], 2)
        self.assertEqual(batch["distribution"]["Tiêu cực"], 1)
        self.assertEqual(batch["distribution"]["Trung tính"], 1)
        self.assertEqual(batch["topic_distribution"]["Cơ sở vật chất"], 1)

        res_fig = self.fetch("/figures/27_e1_confusion_matrix.png")
        self.assertEqual(res_fig.code, 200)
        self.assertTrue(res_fig.body.startswith(b"\x89PNG"))


if __name__ == "__main__":
    unittest.main()
