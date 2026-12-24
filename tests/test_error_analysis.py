"""Kiểm thử CPU cho các hàm thống kê và kiểm định phân tích lỗi (Bước 18)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.analyze_errors import (
    QUALITATIVE_CODES,
    TOKEN_LENGTH_BINS,
    TOPIC_LABELS,
    assign_length_bin,
    build_qualitative_neutral_table,
    build_showcase_examples,
    compute_error_pairs,
    compute_group_metrics,
    compute_per_class_transition,
    discover_official_runs,
    resolve_single_official_run,
    verify_transition_against_saved,
    write_csv,
)


def _pred_row(idx: int, true_id: int, pred_id: int, tokens: int = 75) -> dict:
    return {
        "original_index": idx,
        "true_id": true_id,
        "predicted_id": pred_id,
        "input_tokens": tokens,
    }


class TestErrorAnalysisStats(unittest.TestCase):
    def test_per_class_transition_and_saved_verification(self) -> None:
        # 6 mẫu gồm đủ 3 lớp và cả 4 trạng thái chuyển dịch + trường hợp cùng sai khác nhãn.
        rows_a = [
            _pred_row(0, 0, 0),  # đúng -> đúng
            _pred_row(1, 0, 2),  # sai -> đúng (improved)
            _pred_row(2, 1, 1),  # đúng -> sai (degraded)
            _pred_row(3, 1, 0),  # sai -> sai (khác nhãn: 0 vs 2)
            _pred_row(4, 2, 0),  # sai -> sai (cùng nhãn: 0 vs 0)
            _pred_row(5, 2, 2),  # đúng -> đúng
        ]
        rows_b = [
            _pred_row(0, 0, 0),
            _pred_row(1, 0, 0),
            _pred_row(2, 1, 2),
            _pred_row(3, 1, 2),
            _pred_row(4, 2, 0),
            _pred_row(5, 2, 2),
        ]
        trans = compute_per_class_transition(rows_a, rows_b)
        tot = trans["total"]
        self.assertEqual(tot["support"], 6)
        self.assertEqual(tot["both_correct"], 2)
        self.assertEqual(tot["improved"], 1)
        self.assertEqual(tot["degraded"], 1)
        self.assertEqual(tot["both_wrong"], 2)
        self.assertEqual(tot["both_wrong_same_pred"], 1)
        self.assertEqual(tot["both_wrong_diff_pred"], 1)
        self.assertEqual(tot["net_correct_gain"], 0)
        self.assertEqual(tot["prediction_changed"], 3)

        # Khớp với saved_paired hợp lệ.
        verify_transition_against_saved(
            trans,
            {
                "n": 6,
                "both_correct": 2,
                "improved": 1,
                "degraded": 1,
                "both_wrong": 2,
                "net_correct_gain": 0,
                "prediction_changed": 3,
            },
        )
        # Báo lỗi khi lệch so với số liệu đã khóa.
        with self.assertRaises(ValueError):
            verify_transition_against_saved(
                trans,
                {
                    "n": 6,
                    "both_correct": 3,
                    "improved": 1,
                    "degraded": 1,
                    "both_wrong": 1,
                    "net_correct_gain": 0,
                    "prediction_changed": 3,
                },
            )

    def test_error_pairs_neutral_breakdown(self) -> None:
        rows = [
            _pred_row(0, 0, 0),
            _pred_row(1, 0, 1),  # FP Trung tính từ Tiêu cực
            _pred_row(2, 1, 0),  # FN Trung tính -> Tiêu cực
            _pred_row(3, 1, 2),  # FN Trung tính -> Tích cực
            _pred_row(4, 1, 2),  # FN Trung tính -> Tích cực
            _pred_row(5, 2, 1),  # FP Trung tính từ Tích cực
            _pred_row(6, 2, 0),  # Tích cực -> Tiêu cực
        ]
        res = compute_error_pairs(rows)
        self.assertEqual(res["total_samples"], 7)
        self.assertEqual(res["total_errors"], 6)
        self.assertEqual(res["invalid_count"], 0)
        neu = res["neutral_summary"]
        self.assertEqual(neu["support"], 3)
        self.assertEqual(neu["fn_to_negative"], 1)
        self.assertEqual(neu["fn_to_positive"], 2)
        self.assertEqual(neu["fn_total"], 3)
        self.assertEqual(neu["fp_from_negative"], 1)
        self.assertEqual(neu["fp_from_positive"], 1)
        self.assertEqual(neu["fp_total"], 2)
        self.assertEqual(neu["union_neutral_errors"], 5)
        self.assertEqual(res["pairs"][0]["true_id"], 1)
        self.assertEqual(res["pairs"][0]["predicted_id"], 2)
        self.assertEqual(res["pairs"][0]["count"], 2)

    def test_group_metrics_by_topic_and_length_bins(self) -> None:
        y_true = np.array([0, 1, 1, 2, 0, 2], dtype=np.int64)
        y_pred = np.array([0, 1, 2, 2, 1, 2], dtype=np.int64)
        topics = [0, 0, 0, 0, 1, 1]

        res = compute_group_metrics(y_true, y_pred, topics, [0, 1, 2, 3], TOPIC_LABELS)
        t0 = res[0]
        # Topic 0: 4 mẫu, 3 đúng, 1 sai (25%); Trung tính TP=1, FP=0, FN=1 => F1=66.6667%
        self.assertEqual(t0["n"], 4)
        self.assertEqual(t0["errors"], 1)
        self.assertAlmostEqual(t0["error_rate_pct"], 25.0)
        self.assertEqual(t0["neutral_tp"], 1)
        self.assertEqual(t0["neutral_fp"], 0)
        self.assertEqual(t0["neutral_fn"], 1)
        self.assertAlmostEqual(t0["neutral_f1_pct"], 200.0 / 3.0)
        self.assertEqual(t0["present_classes"], 3)

        # Topic 1 chỉ có 2 lớp hiện diện (0 và 2).
        t1 = res[1]
        self.assertEqual(t1["present_classes"], 2)
        self.assertAlmostEqual(t1["present_macro_f1_pct"], 50.0)

        # Topic 2 rỗng phải trả về 0 an toàn không chia 0.
        t2 = res[2]
        self.assertEqual(t2["n"], 0)
        self.assertEqual(t2["error_rate_pct"], 0.0)
        self.assertEqual(t2["neutral_f1_pct"], 0.0)
        self.assertEqual(t2["present_classes"], 0)

        # Kiểm tra phân khoảng độ dài token.
        self.assertEqual(assign_length_bin(68, TOKEN_LENGTH_BINS), "<=75")
        self.assertEqual(assign_length_bin(75, TOKEN_LENGTH_BINS), "<=75")
        self.assertEqual(assign_length_bin(76, TOKEN_LENGTH_BINS), "76-82")
        self.assertEqual(assign_length_bin(83, TOKEN_LENGTH_BINS), "83-95")
        self.assertEqual(assign_length_bin(96, TOKEN_LENGTH_BINS), ">=96")
        with self.assertRaises(ValueError):
            assign_length_bin(-1, TOKEN_LENGTH_BINS)

    def test_discover_and_resolve_official_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "exp"
            for name, meta, metrics in (
                ("run_smoke", {"run_id": "run_smoke", "group": "smoke", "status": "completed", "method": "zero_shot"}, {"official": False}),
                ("run_fail", {"run_id": "run_fail", "group": "E0", "status": "failed", "method": "zero_shot"}, {}),
                ("run_ok", {"run_id": "run_ok", "group": "E0", "status": "completed", "method": "zero_shot"}, {"official": True}),
            ):
                d = exp_dir / name
                d.mkdir(parents=True)
                (d / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
                (d / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")

            chosen, audit = resolve_single_official_run(exp_dir)
            self.assertEqual(chosen["run_id"], "run_ok")
            self.assertEqual(len(audit["official"]), 1)
            self.assertEqual(len(audit["other"]), 2)

            # Thêm run official thứ hai phải báo lỗi rõ ràng.
            d2 = exp_dir / "run_ok_2"
            d2.mkdir(parents=True)
            (d2 / "metadata.json").write_text(
                json.dumps({"run_id": "run_ok_2", "group": "E0", "status": "completed", "method": "zero_shot", "official": True}),
                encoding="utf-8",
            )
            audit2 = discover_official_runs(exp_dir)
            self.assertEqual(len(audit2["official"]), 2)
            with self.assertRaises(ValueError):
                resolve_single_official_run(exp_dir)

    def test_qualitative_table_showcase_and_csv_export(self) -> None:
        rows_z = [
            _pred_row(10, 0, 2, 72),  # improved
            _pred_row(11, 1, 1, 80),  # degraded & FN Trung tính
            _pred_row(12, 0, 0, 74),  # degraded & FP Trung tính
        ]
        rows_f = [
            _pred_row(10, 0, 0, 390),
            _pred_row(11, 1, 1, 400),
            _pred_row(12, 0, 1, 395),
        ]
        rows_e = [
            _pred_row(10, 0, 0, 72),
            _pred_row(11, 1, 0, 80),
            _pred_row(12, 0, 1, 74),
        ]
        texts = {
            10: {"sentence": "mong thay day tot hon .", "topic": 0, "sentiment": 0},
            11: {"sentence": "de xuat mo rong bai giang .", "topic": 1, "sentiment": 1},
            12: {"sentence": "khong hai long diem gi ca !", "topic": 3, "sentiment": 0},
        }
        annotations = {
            11: ("c", "Đề xuất trung lập."),
            12: ("f", "Bẫy phủ định ngắn."),
        }
        detailed, summary = build_qualitative_neutral_table(rows_e, rows_z, rows_f, texts, annotations)
        self.assertEqual(len(detailed), 2)
        self.assertEqual(detailed[0]["error_role"], "FN_Trung_tinh")
        self.assertEqual(detailed[1]["error_role"], "FP_Trung_tinh")
        self.assertEqual(len(summary), len(QUALITATIVE_CODES))
        self.assertEqual(sum(r["total_count"] for r in summary), 2)

        # Thiếu mẫu trong annotations phải báo lỗi.
        with self.assertRaises(ValueError):
            build_qualitative_neutral_table(rows_e, rows_z, rows_f, texts, {11: ("c", "Chỉ 1 mẫu")})

        imp = build_showcase_examples(rows_z, rows_f, rows_e, texts, ((10, "Sửa đúng"),), expected_kind="improved")
        deg = build_showcase_examples(rows_z, rows_f, rows_e, texts, ((11, "Làm hỏng"),), expected_kind="degraded")
        self.assertEqual(imp[0]["original_index"], 10)
        self.assertEqual(deg[0]["original_index"], 11)
        with self.assertRaises(ValueError):
            build_showcase_examples(rows_z, rows_f, rows_e, texts, ((11, "Sai loại"),), expected_kind="improved")

        with tempfile.TemporaryDirectory() as tmp:
            out_csv = Path(tmp) / "sample.csv"
            write_csv(out_csv, detailed)
            with out_csv.open("r", encoding="utf-8", newline="") as f:
                loaded = list(csv.DictReader(f))
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[0]["cause_code"], "c")


if __name__ == "__main__":
    unittest.main()
