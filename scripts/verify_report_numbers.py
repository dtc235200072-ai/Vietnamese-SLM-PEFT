"""Kiểm chứng tự động toàn bộ số liệu chính trong reports/final_report.md đối chiếu với reports/data/.

Sử dụng:
    .\\.venv\\Scripts\\python.exe -B -X utf8 scripts/verify_report_numbers.py
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = ROOT / "reports/final_report.md"
DEFAULT_DATA_DIR = ROOT / "reports/data"


@dataclass(frozen=True)
class NumberCheck:
    key: str
    value: float
    source: str
    decimals: tuple[int, ...] = (2, 4)
    is_percent: bool = False
    is_integer: bool = False
    allow_abs: bool = False


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _format_variants(check: NumberCheck) -> list[str]:
    """Sinh các dạng biểu diễn hợp lệ (dấu phẩy/chấm tiếng Việt, dấu trừ Unicode/ASCII, làm tròn 2/4 chữ số)."""
    variants: set[str] = set()
    v = check.value

    if check.is_integer:
        iv = int(round(v))
        s_plain = str(iv)
        s_dot = f"{iv:,}".replace(",", ".")
        s_comma = f"{iv:,}"
        for base in (s_plain, s_dot, s_comma):
            variants.add(base)
            if iv < 0:
                variants.add(base.replace("-", "−"))
                if check.allow_abs:
                    variants.add(base.lstrip("-"))
        return sorted(variants)

    vals = [v]
    if check.allow_abs and v < 0:
        vals.append(abs(v))

    for val in vals:
        for d in check.decimals:
            r = round(val, d)
            if abs(r) < 10 ** (-d - 1):
                r = 0.0
            fmt = f"{r:.{d}f}"
            fmt_dot_thousands = f"{r:,.{d}f}"
            # Định dạng dấu chấm/dấu phẩy thập phân và dấu phân cách hàng nghìn tiếng Việt
            # Ví dụ: 1482.59 -> 1.482,59 ; 1482,59 ; 1482.59
            vn_thousands = fmt_dot_thousands.replace(",", "_").replace(".", ",").replace("_", ".")
            vn_plain = fmt.replace(".", ",")
            candidates = {fmt, vn_plain, vn_thousands, fmt_dot_thousands}
            # Thêm bản có dấu '+' nếu dương và dấu '−' Unicode nếu âm
            extra: set[str] = set()
            for c in candidates:
                if r < 0:
                    extra.add(c.replace("-", "−"))
                elif r > 0:
                    extra.add("+" + c)
            variants.update(candidates | extra)
    return sorted(variants)


def _match_in_text(text: str, variants: list[str]) -> str | None:
    """Tìm khớp biến thể số với ranh giới không dính chữ số hai đầu."""
    for v in variants:
        pattern = r"(?<!\d)" + re.escape(v) + r"(?!\d)"
        if re.search(pattern, text):
            return v
    return None


def extract_abstract_word_count(report_text: str) -> int:
    """Đếm số từ của Mục 1 (Tóm tắt) trong reports/final_report.md."""
    m = re.search(r"##\s+1\.\s+Tóm tắt\s*\n(.*?)(?=\n---|\n##\s+2\.)", report_text, flags=re.S)
    if not m:
        raise ValueError("Không tìm thấy mục '## 1. Tóm tắt' trong báo cáo.")
    body = m.group(1)
    # Loại bỏ cú pháp Markdown cơ bản như **, `, []()
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", body)
    cleaned = re.sub(r"[*_`#]", "", cleaned)
    tokens = [t for t in re.split(r"\s+", cleaned.strip()) if t]
    return len(tokens)


def build_checks_from_data(data_dir: Path = DEFAULT_DATA_DIR) -> list[NumberCheck]:
    """Xây dựng danh sách kiểm chứng tự động từ các tệp nguồn trong reports/data/."""
    checks: list[NumberCheck] = []

    def add(key: str, value: float, rel_src: str, *, decimals: tuple[int, ...] = (2, 4), is_int: bool = False, allow_abs: bool = False) -> None:
        checks.append(NumberCheck(key=key, value=float(value), source=f"reports/data/{rel_src}", decimals=decimals, is_integer=is_int, allow_abs=allow_abs))

    # 1. E0 Validation
    e0_zs = _load_json(data_dir / "e0_zero_shot_val/metrics.json")
    e0_zs_res = _load_json(data_dir / "e0_zero_shot_val/resources.json")
    add("E0 Zero-shot Val Macro-F1 (%)", e0_zs["macro_f1"] * 100, "e0_zero_shot_val/metrics.json")
    add("E0 Zero-shot Val Accuracy (%)", e0_zs["accuracy"] * 100, "e0_zero_shot_val/metrics.json")
    add("E0 Zero-shot Val Weighted-F1 (%)", e0_zs["weighted_f1"] * 100, "e0_zero_shot_val/metrics.json")
    add("E0 Zero-shot Val Neutral-F1 (%)", e0_zs["per_class"][1]["f1"] * 100, "e0_zero_shot_val/metrics.json")
    add("E0 Zero-shot Val Throughput (sps)", e0_zs_res["rates"]["samples_per_second"], "e0_zero_shot_val/resources.json", decimals=(2,))

    e0_5s = _load_json(data_dir / "e0_five_shot_val/metrics.json")
    e0_5s_res = _load_json(data_dir / "e0_five_shot_val/resources.json")
    add("E0 Five-shot Val Macro-F1 (%)", e0_5s["macro_f1"] * 100, "e0_five_shot_val/metrics.json")
    add("E0 Five-shot Val Accuracy (%)", e0_5s["accuracy"] * 100, "e0_five_shot_val/metrics.json")
    add("E0 Five-shot Val Weighted-F1 (%)", e0_5s["weighted_f1"] * 100, "e0_five_shot_val/metrics.json")
    add("E0 Five-shot Val Neutral-F1 (%)", e0_5s["per_class"][1]["f1"] * 100, "e0_five_shot_val/metrics.json")
    add("E0 Five-shot Val Throughput (sps)", e0_5s_res["rates"]["samples_per_second"], "e0_five_shot_val/resources.json", decimals=(2,))

    # 2. E1 3B Validation & Model Card & Adapter
    e1_val = _load_json(data_dir / "e1_qlora_3b_val/metrics.json")
    e1_sel = _load_json(data_dir / "e1_qlora_3b_val/selection_summary.json")
    e1_pair = _load_json(data_dir / "e1_qlora_3b_val/paired_analysis.json")
    card = _load_json(data_dir / "e1_model_card.json")
    adapter = _load_json(data_dir / "adapter_checksums.json")

    add("E1 3B Val Macro-F1 (%)", e1_val["macro_f1"] * 100, "e1_qlora_3b_val/metrics.json")
    add("E1 3B Val Accuracy (%)", e1_val["accuracy"] * 100, "e1_qlora_3b_val/metrics.json")
    add("E1 3B Val Weighted-F1 (%)", e1_val["weighted_f1"] * 100, "e1_qlora_3b_val/metrics.json")
    add("E1 3B Val Neutral-F1 (%)", e1_val["per_class"][1]["f1"] * 100, "e1_qlora_3b_val/metrics.json")
    for cand in e1_sel["ranking"]:
        add(f"E1 3B Ep{cand['epoch']} Val Macro-F1 (%)", cand["metrics"]["macro_f1"] * 100, "e1_qlora_3b_val/selection_summary.json")

    add("E1 vs ZS Val Δ Macro-F1 (pp)", e1_pair["comp_zero"]["delta_macro_f1_pp"], "e1_qlora_3b_val/paired_analysis.json")
    add("E1 vs ZS Val CI low (pp)", e1_pair["comp_zero"]["bootstrap_ci_95_pp"][0], "e1_qlora_3b_val/paired_analysis.json")
    add("E1 vs ZS Val CI high (pp)", e1_pair["comp_zero"]["bootstrap_ci_95_pp"][1], "e1_qlora_3b_val/paired_analysis.json")
    add("E1 vs ZS Val Improved", e1_pair["comp_zero"]["improved"], "e1_qlora_3b_val/paired_analysis.json", is_int=True)
    add("E1 vs ZS Val Degraded", e1_pair["comp_zero"]["degraded"], "e1_qlora_3b_val/paired_analysis.json", is_int=True)
    add("E1 vs 5S Val Δ Macro-F1 (pp)", e1_pair["comp_few"]["delta_macro_f1_pp"], "e1_qlora_3b_val/paired_analysis.json")

    add("E1 Trainable Parameters", card["trainable_parameters"], "e1_model_card.json", is_int=True)
    add("E1 Trainable Percent (%)", card["trainable_percent"], "e1_model_card.json", decimals=(2, 4))
    add("E1 Train Wall Minutes", card["train_wall_minutes"], "e1_model_card.json", decimals=(2,))
    add("E1 Adapter Size (MiB)", card["adapter_safetensors_mib"], "e1_model_card.json", decimals=(2,))
    add("Adapter Zip Size (MiB)", adapter["archive_size_mib"], "adapter_checksums.json", decimals=(2,))

    # 3. Final Test 3B
    t3b = _load_json(data_dir / "final_test_3b/test_summary.json")
    t3b_zs_res = _load_json(data_dir / "final_test_3b/base_zero_shot/resources.json")
    t3b_e1_res = _load_json(data_dir / "final_test_3b/e1_qlora_best/resources.json")

    add("Base ZS 3B Test Macro-F1 (%)", t3b["base_zero_shot_metrics"]["macro_f1"] * 100, "final_test_3b/test_summary.json")
    add("Base ZS 3B Test Accuracy (%)", t3b["base_zero_shot_metrics"]["accuracy"] * 100, "final_test_3b/test_summary.json")
    add("Base ZS 3B Test Neutral-F1 (%)", t3b["base_zero_shot_metrics"]["per_class"][1]["f1"] * 100, "final_test_3b/test_summary.json")
    add("Base ZS 3B Test Throughput (sps)", t3b_zs_res["generate_rates"]["samples_per_second"], "final_test_3b/base_zero_shot/resources.json", decimals=(2,))

    add("E1 3B Test Macro-F1 (%)", t3b["e1_qlora_best_metrics"]["macro_f1"] * 100, "final_test_3b/test_summary.json")
    add("E1 3B Test Accuracy (%)", t3b["e1_qlora_best_metrics"]["accuracy"] * 100, "final_test_3b/test_summary.json")
    add("E1 3B Test Weighted-F1 (%)", t3b["e1_qlora_best_metrics"]["weighted_f1"] * 100, "final_test_3b/test_summary.json")
    add("E1 3B Test Neutral-F1 (%)", t3b["e1_qlora_best_metrics"]["per_class"][1]["f1"] * 100, "final_test_3b/test_summary.json")
    add("E1 3B Test Throughput (sps)", t3b_e1_res["generate_rates"]["samples_per_second"], "final_test_3b/e1_qlora_best/resources.json", decimals=(2,))
    add("E1 vs ZS 3B Test Δ Macro-F1 (pp)", t3b["paired_comparison"]["delta_macro_f1_pp"], "final_test_3b/test_summary.json")
    add("E1 vs ZS 3B Test CI low (pp)", t3b["paired_comparison"]["bootstrap_ci_95_pp"][0], "final_test_3b/test_summary.json")
    add("E1 vs ZS 3B Test CI high (pp)", t3b["paired_comparison"]["bootstrap_ci_95_pp"][1], "final_test_3b/test_summary.json")
    add("E1 vs ZS 3B Test Improved", t3b["paired_comparison"]["improved"], "final_test_3b/test_summary.json", is_int=True)
    add("E1 vs ZS 3B Test Degraded", t3b["paired_comparison"]["degraded"], "final_test_3b/test_summary.json", is_int=True)

    # 4. B1 PhoBERT
    b1_tr = _load_json(data_dir / "b1_phobert/train_3seeds_summary.json")
    b1_test = _load_json(data_dir / "b1_phobert/official_test/b1_test_summary.json")
    b1_s42_val = _load_json(data_dir / "b1_phobert/val_seed_42/metrics.json")

    add("B1 Seed 42 Val Macro-F1 (%)", b1_s42_val["macro_f1"] * 100, "b1_phobert/val_seed_42/metrics.json")
    add("B1 3-seed Val Macro-F1 Mean (%)", b1_tr["three_seed_validation"]["macro_f1"]["mean"] * 100, "b1_phobert/train_3seeds_summary.json", decimals=(2, 4))
    add("B1 3-seed Val Macro-F1 Std (%)", b1_tr["three_seed_validation"]["macro_f1"]["std"] * 100, "b1_phobert/train_3seeds_summary.json", decimals=(2, 4))

    b1_t42 = b1_test["per_seed"]["42"]["metrics"]
    add("B1 Seed 42 Test Macro-F1 (%)", b1_t42["macro_f1"] * 100, "b1_phobert/official_test/b1_test_summary.json")
    add("B1 Seed 42 Test Accuracy (%)", b1_t42["accuracy"] * 100, "b1_phobert/official_test/b1_test_summary.json")
    add("B1 Seed 42 Test Neutral-F1 (%)", b1_t42["per_class"][1]["f1"] * 100, "b1_phobert/official_test/b1_test_summary.json")
    add("B1 Seed 42 Test Throughput (sps)", b1_test["per_seed"]["42"]["rates"]["samples_per_second"], "b1_phobert/official_test/b1_test_summary.json", decimals=(2,))
    add("B1 3-seed Test Macro-F1 Mean (%)", b1_test["three_seed_supplementary"]["macro_f1"]["mean"] * 100, "b1_phobert/official_test/b1_test_summary.json", decimals=(2, 4))
    add("B1 3-seed Test Macro-F1 Std (%)", b1_test["three_seed_supplementary"]["macro_f1"]["std"] * 100, "b1_phobert/official_test/b1_test_summary.json", decimals=(2, 4))
    add("E1 − B1 Test Δ Macro-F1 (pp)", b1_test["paired_e1_minus_b1_seed42"]["delta_macro_f1_pp"], "b1_phobert/official_test/b1_test_summary.json")
    add("E1 − B1 Test CI low (pp)", b1_test["paired_e1_minus_b1_seed42"]["bootstrap_ci_95_pp"][0], "b1_phobert/official_test/b1_test_summary.json")
    add("E1 − B1 Test CI high (pp)", b1_test["paired_e1_minus_b1_seed42"]["bootstrap_ci_95_pp"][1], "b1_phobert/official_test/b1_test_summary.json")
    add("E1 − B1 Test McNemar p", b1_test["paired_e1_minus_b1_seed42"]["mcnemar_exact_two_sided_p"], "b1_phobert/official_test/b1_test_summary.json", decimals=(2, 5))

    # 5. Error Analysis Step 18
    ea_causes = _load_csv_rows(data_dir / "error_analysis/val_e1_neutral_errors_cause_summary.csv")
    for row in ea_causes:
        code = row["cause_code"]
        add(f"Error Analysis Neutral Cause ({code}) pct", float(row["total_share_pct"]), "error_analysis/val_e1_neutral_errors_cause_summary.csv", decimals=(2,))

    # 6. PEFT Ablation A0-A4 Step 19
    abl = _load_json(data_dir / "peft_ablation/ablation_summary.json")
    a4 = _load_json(data_dir / "peft_ablation/a4_bf16_feasibility.json")
    for key in ("a0", "a1", "a2", "a3"):
        v = abl["variants"][key]
        add(f"Ablation {key.upper()} Val Macro-F1 (%)", v["metrics"]["macro_f1"] * 100, "peft_ablation/ablation_summary.json")
        add(f"Ablation {key.upper()} Trainable Params", v["trainable_parameters"], "peft_ablation/ablation_summary.json", is_int=True)
        add(f"Ablation {key.upper()} Adapter (MiB)", v["adapter_mib"], "peft_ablation/ablation_summary.json", decimals=(2,))
    add("A4 Peak Reserved (MiB)", a4["stages"]["after_1_step"]["cuda"]["peak_reserved_mib"], "peft_ablation/a4_bf16_feasibility.json", is_int=True)
    add("A4 System RAM Drop (GiB)", a4["ram_drop_gib"], "peft_ablation/a4_bf16_feasibility.json", decimals=(3,))

    # 7. Model Scale 0.5B & 1.5B & 3B Step 20
    ms = _load_json(data_dir / "model_scale/model_scale_summary.json")
    for rec in ms["records"]:
        lbl = rec["label"]
        add(f"{lbl} Trainable Params", rec["trainable_params"], "model_scale/model_scale_summary.json", is_int=True)
        add(f"{lbl} Val ZS Macro-F1 (%)", rec["val_zero_shot"]["macro_f1"] * 100, "model_scale/model_scale_summary.json")
        add(f"{lbl} Val QLoRA Macro-F1 (%)", rec["val_qlora"]["macro_f1"] * 100, "model_scale/model_scale_summary.json")
        add(f"{lbl} Test ZS Macro-F1 (%)", rec["test_zero_shot"]["macro_f1"] * 100, "model_scale/model_scale_summary.json")
        add(f"{lbl} Test QLoRA Macro-F1 (%)", rec["test_qlora"]["macro_f1"] * 100, "model_scale/model_scale_summary.json")
        add(f"{lbl} Test Δ vs ZS (pp)", rec["paired_test_vs_zs"]["delta_macro_f1_pp"], "model_scale/model_scale_summary.json")
        add(f"{lbl} Adapter (MiB)", rec["adapter_mib"], "model_scale/model_scale_summary.json", decimals=(2,))
        add(f"{lbl} Train Wall Minutes", rec["train_wall_minutes"], "model_scale/model_scale_summary.json", decimals=(2,))
        add(f"{lbl} Test QLoRA Throughput (sps)", rec["test_qlora_sps"], "model_scale/model_scale_summary.json", decimals=(2,))

    # 8. E2 Topic 4-class QLoRA
    e2_path = data_dir / "e2_topic/e2_topic_summary.json"
    if e2_path.is_file():
        e2 = _load_json(e2_path)
        add("E2 Topic Val ZS Macro-F1 (%)", e2["val_zero_shot_metrics"]["macro_f1"] * 100, "e2_topic/e2_topic_summary.json")
        add("E2 Topic Val QLoRA Macro-F1 (%)", e2["val_qlora_metrics"]["macro_f1"] * 100, "e2_topic/e2_topic_summary.json")
        add("E2 Topic Val Δ Macro-F1 (pp)", e2["paired_val_qlora_minus_zero_shot"]["delta_macro_f1_pp"], "e2_topic/e2_topic_summary.json")
        add("E2 Topic Test ZS Macro-F1 (%)", e2["test_zero_shot_metrics"]["macro_f1"] * 100, "e2_topic/e2_topic_summary.json")
        add("E2 Topic Test ZS Accuracy (%)", e2["test_zero_shot_metrics"]["accuracy"] * 100, "e2_topic/e2_topic_summary.json")
        add("E2 Topic Test QLoRA Macro-F1 (%)", e2["test_qlora_metrics"]["macro_f1"] * 100, "e2_topic/e2_topic_summary.json")
        add("E2 Topic Test QLoRA Accuracy (%)", e2["test_qlora_metrics"]["accuracy"] * 100, "e2_topic/e2_topic_summary.json")
        add("E2 Topic Test QLoRA Weighted-F1 (%)", e2["test_qlora_metrics"]["weighted_f1"] * 100, "e2_topic/e2_topic_summary.json")
        add("E2 Topic Test Δ Macro-F1 (pp)", e2["paired_test_qlora_minus_zero_shot"]["delta_macro_f1_pp"], "e2_topic/e2_topic_summary.json")
        add("E2 Topic Test CI low (pp)", e2["paired_test_qlora_minus_zero_shot"]["bootstrap_ci_95_pp"][0], "e2_topic/e2_topic_summary.json")
        add("E2 Topic Test CI high (pp)", e2["paired_test_qlora_minus_zero_shot"]["bootstrap_ci_95_pp"][1], "e2_topic/e2_topic_summary.json")
        add("E2 Topic Test Improved", e2["paired_test_qlora_minus_zero_shot"]["improved"], "e2_topic/e2_topic_summary.json", is_int=True)
        add("E2 Topic Test Degraded", e2["paired_test_qlora_minus_zero_shot"]["degraded"], "e2_topic/e2_topic_summary.json", is_int=True)
        add("E2 Topic Train Wall Minutes", e2["train_wall_minutes"], "e2_topic/e2_topic_summary.json", decimals=(2,))

    return checks


def verify_markdown_links(report_path: Path, report_text: str) -> list[str]:
    """Kiểm tra mọi liên kết tệp nội bộ trong báo cáo đều tồn tại trên đĩa."""
    missing: list[str] = []
    for _, target in re.findall(r"!?\[([^\]]*)\]\(([^)]+)\)", report_text):
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        clean = target.split("#", 1)[0]
        resolved = (report_path.parent / clean).resolve()
        if not resolved.exists():
            missing.append(target)
    return missing


def verify_report(
    report_path: Path = DEFAULT_REPORT,
    data_dir: Path = DEFAULT_DATA_DIR,
    *,
    max_abstract_words: int = 250,
) -> dict[str, Any]:
    report_text = report_path.read_text(encoding="utf-8")
    abstract_words = extract_abstract_word_count(report_text)
    checks = build_checks_from_data(data_dir)

    matched: list[dict[str, Any]] = []
    mismatched: list[dict[str, Any]] = []
    for chk in checks:
        variants = _format_variants(chk)
        hit = _match_in_text(report_text, variants)
        entry = {
            "key": chk.key,
            "expected": chk.value,
            "source": chk.source,
            "matched_text": hit,
            "accepted_variants_sample": variants[:6],
        }
        if hit is not None:
            matched.append(entry)
        else:
            mismatched.append(entry)

    missing_links = verify_markdown_links(report_path, report_text)
    ok = (len(mismatched) == 0) and (len(missing_links) == 0) and (abstract_words <= max_abstract_words)
    return {
        "ok": ok,
        "report_path": report_path.as_posix(),
        "abstract_word_count": abstract_words,
        "max_abstract_words": max_abstract_words,
        "total_checks": len(checks),
        "matched_count": len(matched),
        "mismatched_count": len(mismatched),
        "missing_links": missing_links,
        "matched": matched,
        "mismatched": mismatched,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--json", action="store_true", help="Xuất kết quả định dạng JSON.")
    args = parser.parse_args(argv)

    result = verify_report(args.report, args.data_dir)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"Báo cáo: {args.report}")
        print(f"Số từ mục 1 (Tóm tắt): {result['abstract_word_count']} / {result['max_abstract_words']}")
        print(f"Số liệu đối chiếu với reports/data/: {result['matched_count']} / {result['total_checks']} khớp, {result['mismatched_count']} không khớp")
        print(f"Liên kết nội bộ bị thiếu: {len(result['missing_links'])}")
        if result["mismatched"]:
            print("\nDanh sách số KHÔNG KHỚP:")
            for m in result["mismatched"]:
                print(f"  - {m['key']} (kỳ vọng {m['expected']} từ {m['source']}; ví dụ: {m['accepted_variants_sample']})")
        if result["missing_links"]:
            print("\nDanh sách liên kết THIẾU:")
            for lnk in result["missing_links"]:
                print(f"  - {lnk}")
        if result["ok"]:
            print("\nKET QUA: DAT 100% — Moi so lieu chinh, so tu Tom tat va lien ket deu hop le.")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
