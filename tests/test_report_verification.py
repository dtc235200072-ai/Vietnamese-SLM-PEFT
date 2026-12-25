"""Kiểm thử CPU cho scripts/verify_report_numbers.py và tính toàn vẹn của reports/final_report.md."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from scripts.verify_report_numbers import (
    DEFAULT_DATA_DIR,
    DEFAULT_REPORT,
    extract_abstract_word_count,
    verify_report,
)


class ReportVerificationTests(unittest.TestCase):
    def test_final_report_matches_all_numbers_and_links(self) -> None:
        result = verify_report(DEFAULT_REPORT, DEFAULT_DATA_DIR)
        self.assertLessEqual(result["abstract_word_count"], 250)
        self.assertEqual(result["missing_links"], [])
        self.assertEqual(result["mismatched"], [])
        self.assertTrue(result["ok"])
        self.assertGreaterEqual(result["total_checks"], 80)

    def test_tampered_number_is_detected(self) -> None:
        raw = DEFAULT_REPORT.read_text(encoding="utf-8")
        # Thay đổi cố ý số liệu Test của E1 3B (84,06 và 84,0559) để xác nhận script bắt lỗi được.
        tampered = raw.replace("84,06", "99,99").replace("84,0559", "99,9900")
        with tempfile.TemporaryDirectory() as tmp:
            fake_report = Path(tmp) / "final_report.md"
            fake_report.write_text(tampered, encoding="utf-8")
            result = verify_report(fake_report, DEFAULT_DATA_DIR)
            self.assertFalse(result["ok"])
            keys = [m["key"] for m in result["mismatched"]]
            self.assertIn("E1 3B Test Macro-F1 (%)", keys)

    def test_abstract_word_limit(self) -> None:
        raw = DEFAULT_REPORT.read_text(encoding="utf-8")
        wc = extract_abstract_word_count(raw)
        self.assertGreater(wc, 80)
        self.assertLessEqual(wc, 250)


if __name__ == "__main__":
    unittest.main()
