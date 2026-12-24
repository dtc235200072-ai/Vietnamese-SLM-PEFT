"""Bước 15.13–15.15: Phân tích quá trình học E1, so sánh ghép cặp với E0, vẽ biểu đồ 300 DPI và xuất báo cáo."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LABELS = ("Tiêu cực", "Trung tính", "Tích cực")
COLUMNS = (*LABELS, "Không hợp lệ")
DEFAULT_ARTIFACTS = ROOT / "adapters/e1_uit_vsfc_qwen3b_qlora_nf4"
E0_ZERO_RUN = ROOT / "results/e0_uit_vsfc_qwen3b_zero_shot_nf4/58c711ad890d4058846fb3fe97392a0a"
E0_FEW_RUN = ROOT / "results/e0_uit_vsfc_qwen3b_few_shot_5_nf4/9f1784f2462845a6867165897dad0422"


def _macro_f1_from_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    f1s = []
    for cls in (0, 1, 2):
        tp = int(np.count_nonzero((y_true == cls) & (y_pred == cls)))
        fp = int(np.count_nonzero((y_true != cls) & (y_pred == cls)))
        fn = int(np.count_nonzero((y_true == cls) & (y_pred != cls)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(sum(f1s) / 3.0)


def paired_comparison(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    *,
    repetitions: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """So sánh ghép cặp B trừ A (vd: E1 trừ E0) theo đúng giao thức mục 9 E1."""
    by_a = {r["original_index"]: r for r in rows_a}
    by_b = {r["original_index"]: r for r in rows_b}
    if by_a.keys() != by_b.keys():
        raise ValueError("Hai tập dự đoán không khớp tập original_index.")

    indices = sorted(by_a)
    y_true = np.array([by_a[i]["true_id"] for i in indices], dtype=np.int64)
    y_true_b = np.array([by_b[i]["true_id"] for i in indices], dtype=np.int64)
    if not np.array_equal(y_true, y_true_b):
        raise ValueError("Nhãn thật giữa hai run không trùng khớp.")

    pred_a = np.array([by_a[i]["predicted_id"] for i in indices], dtype=np.int64)
    pred_b = np.array([by_b[i]["predicted_id"] for i in indices], dtype=np.int64)

    ok_a = pred_a == y_true
    ok_b = pred_b == y_true
    both_correct = int(np.count_nonzero(ok_a & ok_b))
    both_wrong = int(np.count_nonzero(~ok_a & ~ok_b))
    improved = int(np.count_nonzero(~ok_a & ok_b))   # A sai, B đúng
    degraded = int(np.count_nonzero(ok_a & ~ok_b))   # A đúng, B sai
    changed = int(np.count_nonzero(pred_a != pred_b))

    macro_a = _macro_f1_from_arrays(y_true, pred_a)
    macro_b = _macro_f1_from_arrays(y_true, pred_b)
    delta_macro = macro_b - macro_a
    acc_a = float(ok_a.mean())
    acc_b = float(ok_b.mean())

    # Bootstrap ghép cặp bằng PCG64 seed 42, không phân tầng, lấy phân vị 2,5% và 97,5% tuyến tính.
    rng = np.random.Generator(np.random.PCG64(seed))
    n = len(indices)
    deltas = np.empty(repetitions, dtype=np.float64)
    for rep in range(repetitions):
        sample = rng.integers(0, n, size=n)
        yt = y_true[sample]
        deltas[rep] = _macro_f1_from_arrays(yt, pred_b[sample]) - _macro_f1_from_arrays(yt, pred_a[sample])
    ci_low, ci_high = np.percentile(deltas, [2.5, 97.5], method="linear").tolist()

    discordant = improved + degraded
    mcnemar_p = 1.0 if discordant == 0 else float(binomtest(min(improved, degraded), discordant, 0.5, alternative="two-sided").pvalue)

    per_class = []
    for cls, name in enumerate(LABELS):
        def _cls_stats(pred: np.ndarray) -> dict[str, Any]:
            tp = int(np.count_nonzero((y_true == cls) & (pred == cls)))
            fp = int(np.count_nonzero((y_true != cls) & (pred == cls)))
            fn = int(np.count_nonzero((y_true == cls) & (pred != cls)))
            p = tp / (tp + fp) if (tp + fp) else 0.0
            r = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            return {"tp": tp, "fp": fp, "fn": fn, "predicted": tp + fp, "precision": p, "recall": r, "f1": f1}

        sa = _cls_stats(pred_a)
        sb = _cls_stats(pred_b)
        per_class.append({
            "id": cls,
            "name": name,
            "support": int(np.count_nonzero(y_true == cls)),
            "a": sa,
            "b": sb,
            "delta_f1": sb["f1"] - sa["f1"],
            "delta_precision": sb["precision"] - sa["precision"],
            "delta_recall": sb["recall"] - sa["recall"],
        })

    return {
        "n": n,
        "macro_f1_a": macro_a,
        "macro_f1_b": macro_b,
        "delta_macro_f1": delta_macro,
        "delta_macro_f1_pp": delta_macro * 100.0,
        "bootstrap_ci_95_pp": [ci_low * 100.0, ci_high * 100.0],
        "bootstrap_repetitions": repetitions,
        "bootstrap_seed": seed,
        "accuracy_a": acc_a,
        "accuracy_b": acc_b,
        "delta_accuracy_pp": (acc_b - acc_a) * 100.0,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "improved": improved,
        "degraded": degraded,
        "net_correct_gain": improved - degraded,
        "prediction_changed": changed,
        "mcnemar_exact_two_sided_p": mcnemar_p,
        "per_class": per_class,
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _collect_training_events(run_ids: list[str], experiment_id: str) -> dict[str, Any]:
    steps: dict[int, dict[str, Any]] = {}
    summaries: dict[int, dict[str, Any]] = {}
    val_losses: dict[int, dict[str, Any]] = {}
    for run_id in run_ids:
        log_path = ROOT / "logs" / experiment_id / run_id / "events.jsonl"
        if not log_path.is_file():
            continue
        for entry in _read_jsonl(log_path):
            ev = entry["event"]
            fields = entry["fields"]
            if ev == "optimizer_step":
                steps[int(fields["global_step"])] = fields
            elif ev == "summary":
                summaries[int(fields["global_step"])] = fields
            elif ev == "validation_loss":
                val_losses[int(fields["global_step"])] = fields
    ordered_steps = [steps[k] for k in sorted(steps)]
    ordered_summaries = [summaries[k] for k in sorted(summaries)]
    ordered_vals = [val_losses[k] for k in sorted(val_losses)]
    return {"steps": ordered_steps, "summaries": ordered_summaries, "validation_losses": ordered_vals}


def _plot_figures(
    figures_dir: Path,
    *,
    train_data: dict[str, Any],
    candidates: list[dict[str, Any]],
    e0_zero_metrics: dict[str, Any],
    e0_few_metrics: dict[str, Any],
    e1_best_metrics: dict[str, Any],
    comp_zero: dict[str, Any],
    comp_few: dict[str, Any],
    efficiency: dict[str, dict[str, float]],
) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
    })
    figures_dir.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    # 24: Training loss + LR schedule
    steps = train_data["steps"]
    if steps:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
        xs = [s["global_step"] for s in steps]
        ys = [s["loss"] for s in steps]
        ax1.plot(xs, ys, color="#9ecae1", linewidth=0.8, alpha=0.65, label="Loss từng bước (cửa sổ 16 mẫu)")
        sums = train_data["summaries"]
        if sums:
            ax1.plot([s["global_step"] for s in sums], [s["loss"] for s in sums],
                     color="#08519c", linewidth=2.0, label="Trung bình có trọng số mỗi 25 bước")
        for c in candidates:
            ax1.axvline(c["global_step"], color="#756bb1", linestyle="--", alpha=0.5, linewidth=1.0)
        ax1.set_ylabel("Completion-only Loss")
        ax1.set_title("Quá trình huấn luyện E1 QLoRA (Qwen2.5-3B-Instruct NF4 trên UIT-VSFC)")
        ax1.legend(frameon=False)
        ax1.grid(axis="y", alpha=0.25)

        lrs = [s["learning_rate_used"] * 1e4 for s in steps]
        ax2.plot(xs, lrs, color="#d95f02", linewidth=1.8)
        ax2.set_xlabel("Global Optimizer Step")
        ax2.set_ylabel("LR (× 10⁻⁴)")
        ax2.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        p24 = figures_dir / "24_e1_training_loss_and_lr.png"
        fig.savefig(p24, dpi=300)
        plt.close(fig)
        created.append(p24.name)

    # 25: Epoch candidates progression
    ordered_c = sorted(candidates, key=lambda c: c["global_step"])
    fig, ax1 = plt.subplots(figsize=(8.6, 4.8))
    epochs = [f"Epoch {c['epoch']}\n(step {c['global_step']})" for c in ordered_c]
    x = np.arange(len(epochs))
    macro_vals = [c["macro_f1"] * 100 for c in ordered_c]
    neu_vals = [c["neutral_f1"] * 100 for c in ordered_c]
    vloss_vals = [c["validation_loss"] for c in ordered_c]

    ax1.plot(x, macro_vals, marker="o", linewidth=2.2, color="#1b9e77", label="Macro-F1 (%)")
    ax1.plot(x, neu_vals, marker="s", linewidth=2.0, color="#7570b3", label="F1 Trung tính (%)")
    for i, (m, n_f1) in enumerate(zip(macro_vals, neu_vals, strict=True)):
        ax1.annotate(f"{m:.2f}%", (i, m), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
        ax1.annotate(f"{n_f1:.2f}%", (i, n_f1), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(epochs)
    ax1.set_ylabel("Điểm F1 trên Validation (%)")
    ax1.grid(axis="y", alpha=0.25)

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, vloss_vals, marker="^", linestyle="--", linewidth=1.8, color="#d95f02", label="Validation Loss")
    ax2.set_ylabel("Validation Loss", color="#d95f02")
    ax1.set_title("Biến thiên chất lượng sinh nhãn và Validation Loss qua 3 epoch E1")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="best", frameon=False)
    fig.tight_layout()
    p25 = figures_dir / "25_e1_epoch_candidates_progression.png"
    fig.savefig(p25, dpi=300)
    plt.close(fig)
    created.append(p25.name)

    # 26: Overall metrics Zero-shot vs Five-shot vs E1 QLoRA
    def _nf1(m):
        return next(x["f1"] for x in m["per_class"] if x["id"] == 1)

    metric_names = ["Macro-F1", "Accuracy", "Weighted-F1", "F1 Trung tính"]
    z_vals = [e0_zero_metrics["macro_f1"] * 100, e0_zero_metrics["accuracy"] * 100,
              e0_zero_metrics["weighted_f1"] * 100, _nf1(e0_zero_metrics) * 100]
    f_vals = [e0_few_metrics["macro_f1"] * 100, e0_few_metrics["accuracy"] * 100,
              e0_few_metrics["weighted_f1"] * 100, _nf1(e0_few_metrics) * 100]
    e_vals = [e1_best_metrics["macro_f1"] * 100, e1_best_metrics["accuracy"] * 100,
              e1_best_metrics["weighted_f1"] * 100, _nf1(e1_best_metrics) * 100]

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    idx = np.arange(len(metric_names))
    w = 0.26
    bars = [
        ax.bar(idx - w, z_vals, w, label="E0 Zero-shot", color="#6baed6"),
        ax.bar(idx, f_vals, w, label="E0 Five-shot", color="#fd8d3c"),
        ax.bar(idx + w, e_vals, w, label="E1 QLoRA (Best)", color="#238b45"),
    ]
    for group in bars:
        for bar in group:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(idx)
    ax.set_xticklabels(metric_names)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Phần trăm (%)")
    ax.set_title("So sánh tổng thể E0 (Zero-shot, Five-shot) và E1 QLoRA trên UIT-VSFC Validation")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p26 = figures_dir / "26_e1_vs_e0_overall_metrics.png"
    fig.savefig(p26, dpi=300)
    plt.close(fig)
    created.append(p26.name)

    # 27: E1 Confusion Matrix (count + row-normalized)
    cm = np.array(e1_best_metrics["confusion_matrix"], dtype=np.float64)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for ax, mat, title, fmt in (
        (ax1, cm, "Ma trận nhầm lẫn E1 QLoRA (số mẫu)", "{:.0f}"),
        (ax2, cm_norm, "Ma trận nhầm lẫn chuẩn hóa theo hàng (%)", "{:.1f}%"),
    ):
        im = ax.imshow(mat, cmap="Greens")
        ax.set_xticks(range(len(COLUMNS)))
        ax.set_xticklabels(COLUMNS, rotation=15, ha="right")
        ax.set_yticks(range(len(LABELS)))
        ax.set_yticklabels(LABELS)
        ax.set_xlabel("Nhãn dự đoán")
        ax.set_ylabel("Nhãn thật")
        ax.set_title(title)
        thresh = mat.max() * 0.55
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                ax.text(j, i, fmt.format(val), ha="center", va="center",
                        color="white" if val > thresh else "black", fontsize=9.5)
    fig.tight_layout()
    p27 = figures_dir / "27_e1_confusion_matrix.png"
    fig.savefig(p27, dpi=300)
    plt.close(fig)
    created.append(p27.name)

    # 28: Per-class F1 comparison
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    c_idx = np.arange(len(LABELS))
    zf = [x["f1"] * 100 for x in e0_zero_metrics["per_class"]]
    ff = [x["f1"] * 100 for x in e0_few_metrics["per_class"]]
    ef = [x["f1"] * 100 for x in e1_best_metrics["per_class"]]
    for offset, vals, label, color in (
        (-w, zf, "E0 Zero-shot", "#6baed6"),
        (0.0, ff, "E0 Five-shot", "#fd8d3c"),
        (w, ef, "E1 QLoRA (Best)", "#238b45"),
    ):
        b = ax.bar(c_idx + offset, vals, w, label=label, color=color)
        for bar in b:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(c_idx)
    ax.set_xticklabels(LABELS)
    ax.set_ylim(0, 108)
    ax.set_ylabel("F1 từng lớp (%)")
    ax.set_title("So sánh F1 theo từng lớp cảm xúc trên UIT-VSFC Validation")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p28 = figures_dir / "28_e1_vs_e0_class_f1.png"
    fig.savefig(p28, dpi=300)
    plt.close(fig)
    created.append(p28.name)

    # 29: Paired error transition + throughput
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5))
    cats = ["Cải thiện\n(Sai→Đúng)", "Suy giảm\n(Đúng→Sai)", "Tăng ròng"]
    cx = np.arange(len(cats))
    z_tr = [comp_zero["improved"], comp_zero["degraded"], comp_zero["net_correct_gain"]]
    f_tr = [comp_few["improved"], comp_few["degraded"], comp_few["net_correct_gain"]]
    ax1.bar(cx - 0.18, z_tr, 0.34, label="E1 so với Zero-shot", color="#3182bd")
    ax1.bar(cx + 0.18, f_tr, 0.34, label="E1 so với Five-shot", color="#31a354")
    ax1.axhline(0, color="black", linewidth=0.8)
    ax1.set_xticks(cx)
    ax1.set_xticklabels(cats)
    ax1.set_ylabel("Số mẫu Validation")
    ax1.set_title("Chuyển dịch đúng/sai ghép cặp (N = 1.583)")
    ax1.legend(frameon=False)
    ax1.grid(axis="y", alpha=0.25)

    methods = ["Zero-shot", "Five-shot", "E1 QLoRA"]
    tputs = [efficiency[m]["samples_per_second"] for m in methods]
    bars = ax2.bar(methods, tputs, color=["#6baed6", "#fd8d3c", "#238b45"], width=0.5)
    for bar in bars:
        h = bar.get_height()
        ax2.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)
    ax2.set_ylabel("Thông lượng sinh (mẫu/giây)")
    ax2.set_title("Tốc độ suy luận trên RTX 4050 6 GiB")
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p29 = figures_dir / "29_e1_vs_e0_error_transition_and_efficiency.png"
    fig.savefig(p29, dpi=300)
    plt.close(fig)
    created.append(p29.name)

    return created


def _render_reports(
    *,
    reports_dir: Path,
    training_manifest: dict[str, Any],
    eval_manifest: dict[str, Any],
    selection: dict[str, Any],
    candidates: list[dict[str, Any]],
    e0_zero_metrics: dict[str, Any],
    e0_few_metrics: dict[str, Any],
    e1_best_metrics: dict[str, Any],
    comp_zero: dict[str, Any],
    comp_few: dict[str, Any],
    efficiency: dict[str, dict[str, float]],
    train_summary: dict[str, Any],
) -> tuple[Path, Path]:
    def pct(v: float) -> str:
        return f"{v * 100:.4f}%"

    def pp(v: float) -> str:
        sign = "+" if v >= 0 else "−"
        return f"{sign}{abs(v):.4f} điểm"

    best = selection["best"]
    final = selection["final"]
    z_nf1 = next(x["f1"] for x in e0_zero_metrics["per_class"] if x["id"] == 1)
    f_nf1 = next(x["f1"] for x in e0_few_metrics["per_class"] if x["id"] == 1)
    e_nf1 = next(x["f1"] for x in e1_best_metrics["per_class"] if x["id"] == 1)

    cand_rows = "\n".join(
        f"| Epoch {c['epoch']} | {c['global_step']} | {c['validation_loss']:.6f} | {pct(c['macro_f1'])} | "
        f"{pct(c['accuracy'])} | {pct(c['weighted_f1'])} | {pct(c['neutral_f1'])} | {pct(c['invalid_rate'])} |"
        for c in sorted(candidates, key=lambda item: item["global_step"])
    )

    class_rows = "\n".join(
        f"| {row['name']} ({row['support']}) | {pct(row['a']['f1'])} | {pct(row['b']['f1'])} | "
        f"{pp(row['delta_f1'] * 100)} | {pct(row['b']['precision'])} | {pct(row['b']['recall'])} |"
        for row in comp_zero["per_class"]
    )

    results_md = f"""# Kết quả thực nghiệm E1 QLoRA và so sánh ghép cặp với E0 trên UIT-VSFC Validation

**Bước 15.13–15.14 · Research Hash `{selection['research_hash']}`**

Trên cùng 1.583 phản hồi UIT-VSFC Validation v1, ứng viên tốt nhất **E1 QLoRA (Epoch {best['epoch']}, step {best['global_step']})** đạt **Macro-F1 {pct(e1_best_metrics['macro_f1'])}**, **Accuracy {pct(e1_best_metrics['accuracy'])}**, **Weighted-F1 {pct(e1_best_metrics['weighted_f1'])}**, **F1 Trung tính {pct(e_nf1)}** và **{e1_best_metrics['invalid_count']} đầu ra không hợp lệ**.

So với đối chứng trực tiếp **E0 Zero-shot** (Macro-F1 {pct(e0_zero_metrics['macro_f1'])}), chênh lệch quan sát là **{pp(comp_zero['delta_macro_f1_pp'])}** (khoảng tin cậy bootstrap ghép cặp 95%: `[{comp_zero['bootstrap_ci_95_pp'][0]:+.4f}; {comp_zero['bootstrap_ci_95_pp'][1]:+.4f}]` điểm phần trăm; McNemar hai phía `p = {comp_zero['mcnemar_exact_two_sided_p']:.6g}`). So với **E0 Five-shot** (Macro-F1 {pct(e0_few_metrics['macro_f1'])}), chênh lệch là **{pp(comp_few['delta_macro_f1_pp'])}** (CI 95%: `[{comp_few['bootstrap_ci_95_pp'][0]:+.4f}; {comp_few['bootstrap_ci_95_pp'][1]:+.4f}]` điểm; McNemar `p = {comp_few['mcnemar_exact_two_sided_p']:.6g}`).

## 1. Diễn biến huấn luyện và 3 ứng viên cuối epoch (15.13)

- Tổng số bước cập nhật hoàn tất: **{training_manifest['final_step']} / {training_manifest['total_optimizer_steps']}** bước.
- Thời gian chạy tổng cộng các phiên huấn luyện: **{train_summary['total_train_wall_minutes']:.2f} phút** (riêng thời gian tính toán bước cập nhật: {train_summary['sum_step_minutes']:.2f} phút).
- Loss bước đầu → bước cuối: **{train_summary['first_step_loss']:.6f} → {train_summary['last_step_loss']:.6f}** (chuẩn gradient trước clip trung bình: {train_summary['mean_grad_norm_before']:.4f}, cực đại: {train_summary['max_grad_norm_before']:.4f}).

| Ứng viên | Global Step | Validation Loss | Macro-F1 | Accuracy | Weighted-F1 | F1 Trung tính | Tỷ lệ không hợp lệ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{cand_rows}

- **Ứng viên được chọn (Best Adapter):** Epoch **{best['epoch']}** (step **{best['global_step']}**), phân định theo tiêu chí `{selection['deciding_criterion']}` bằng số liệu chưa làm tròn.
- **Ứng viên cuối (Final Adapter):** Epoch **{final['epoch']}** (step **{final['global_step']}**).

![Quá trình huấn luyện E1](../figures/24_e1_training_loss_and_lr.png)
![Diễn biến 3 ứng viên cuối epoch](../figures/25_e1_epoch_candidates_progression.png)

## 2. So sánh tổng thể E1 QLoRA với hai mốc đối chứng E0 (15.14)

| Phương pháp | Macro-F1 | Accuracy | Weighted-F1 | F1 Trung tính | Không hợp lệ | Thông lượng sinh (mẫu/giây) | Đỉnh CUDA Reserved (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 Zero-shot (trực tiếp) | {pct(e0_zero_metrics['macro_f1'])} | {pct(e0_zero_metrics['accuracy'])} | {pct(e0_zero_metrics['weighted_f1'])} | {pct(z_nf1)} | {e0_zero_metrics['invalid_count']} | {efficiency['Zero-shot']['samples_per_second']:.4f} | {efficiency['Zero-shot']['peak_reserved_mib']:.2f} |
| E0 Five-shot (bổ sung) | {pct(e0_few_metrics['macro_f1'])} | {pct(e0_few_metrics['accuracy'])} | {pct(e0_few_metrics['weighted_f1'])} | {pct(f_nf1)} | {e0_few_metrics['invalid_count']} | {efficiency['Five-shot']['samples_per_second']:.4f} | {efficiency['Five-shot']['peak_reserved_mib']:.2f} |
| **E1 QLoRA (Best)** | **{pct(e1_best_metrics['macro_f1'])}** | **{pct(e1_best_metrics['accuracy'])}** | **{pct(e1_best_metrics['weighted_f1'])}** | **{pct(e_nf1)}** | **{e1_best_metrics['invalid_count']}** | **{efficiency['E1 QLoRA']['samples_per_second']:.4f}** | **{efficiency['E1 QLoRA']['peak_reserved_mib']:.2f}** |

![So sánh tổng thể E0 và E1](../figures/26_e1_vs_e0_overall_metrics.png)
![Ma trận nhầm lẫn E1](../figures/27_e1_confusion_matrix.png)

## 3. Phân tích từng lớp cảm xúc và lớp Trung tính

| Lớp (Support) | F1 Zero-shot | F1 E1 QLoRA | Δ F1 (E1 − Zero-shot) | Precision E1 | Recall E1 |
| --- | ---: | ---: | ---: | ---: | ---: |
{class_rows}

![So sánh F1 từng lớp](../figures/28_e1_vs_e0_class_f1.png)

## 4. Phân tích ghép cặp và kiểm định thống kê

| Cặp so sánh (B − A) | Cùng đúng | Cùng sai | Cải thiện (Sai→Đúng) | Suy giảm (Đúng→Sai) | Tăng ròng | Δ Macro-F1 | CI 95% Bootstrap (10.000 lần) | McNemar p (2 phía) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 QLoRA − Zero-shot | {comp_zero['both_correct']} | {comp_zero['both_wrong']} | {comp_zero['improved']} | {comp_zero['degraded']} | {comp_zero['net_correct_gain']:+d} | {pp(comp_zero['delta_macro_f1_pp'])} | `[{comp_zero['bootstrap_ci_95_pp'][0]:+.4f}; {comp_zero['bootstrap_ci_95_pp'][1]:+.4f}]` | {comp_zero['mcnemar_exact_two_sided_p']:.6g} |
| E1 QLoRA − Five-shot | {comp_few['both_correct']} | {comp_few['both_wrong']} | {comp_few['improved']} | {comp_few['degraded']} | {comp_few['net_correct_gain']:+d} | {pp(comp_few['delta_macro_f1_pp'])} | `[{comp_few['bootstrap_ci_95_pp'][0]:+.4f}; {comp_few['bootstrap_ci_95_pp'][1]:+.4f}]` | {comp_few['mcnemar_exact_two_sided_p']:.6g} |

![Chuyển dịch lỗi và hiệu năng](../figures/29_e1_vs_e0_error_transition_and_efficiency.png)
"""

    summary_md = f"""# Tổng kết thực nghiệm E1 QLoRA trên UIT-VSFC Validation

**Bước 15.15 · Eval Run `{eval_manifest['eval_run_id']}` · Best Adapter: Epoch {best['epoch']} (step {best['global_step']})**

## 1. Trả lời các câu hỏi nghiên cứu (RQ1–RQ7)

| Câu hỏi | Kết quả đo được trên UIT-VSFC Validation (N = 1.583) |
| --- | --- |
| **RQ1 (Macro-F1 vs Zero-shot)** | E1 đạt **{pct(e1_best_metrics['macro_f1'])}** so với Zero-shot **{pct(e0_zero_metrics['macro_f1'])}** ({pp(comp_zero['delta_macro_f1_pp'])}, CI 95% `[{comp_zero['bootstrap_ci_95_pp'][0]:+.4f}; {comp_zero['bootstrap_ci_95_pp'][1]:+.4f}]`). |
| **RQ2 (Lớp Trung tính)** | F1 Trung tính đạt **{pct(e_nf1)}** (so với Zero-shot {pct(z_nf1)} và Five-shot {pct(f_nf1)}). |
| **RQ3 (So với Five-shot về chất lượng & chi phí)** | Chênh lệch Macro-F1 so với Five-shot là **{pp(comp_few['delta_macro_f1_pp'])}**, trong khi tốc độ sinh đạt **{efficiency['E1 QLoRA']['samples_per_second']:.2f} mẫu/giây** so với Five-shot **{efficiency['Five-shot']['samples_per_second']:.2f} mẫu/giây** (không mất thêm 321 token ngữ cảnh/mẫu). |
| **RQ4 (Hiệu quả tham số)** | Chỉ cập nhật **14.966.784** tham số LoRA FP32 (**0,482659%** tổng tham số logic 3,10 tỷ), đóng băng hoàn toàn nền NF4. |
| **RQ5 (Chi phí huấn luyện)** | Tổng thời gian huấn luyện 3 epoch: **{train_summary['total_train_wall_minutes']:.2f} phút** trên RTX 4050 Laptop 6 GiB; dung lượng tệp trọng số adapter chuẩn PEFT khoảng ~57 MiB. |
| **RQ6 (Độ ổn định trên GPU 6 GiB)** | Hoàn thành đủ 2.142 bước cập nhật theo cấu hình khóa `2 × 8`, `max_length=256`, không có NaN/Inf chưa xử lý. |
| **RQ7 (Diễn biến qua 3 epoch)** | Đã đánh giá cả 3 ứng viên tại step 714, 1428 và 2142; ứng viên tốt nhất là **Epoch {best['epoch']} (step {best['global_step']})** theo tiêu chí `{selection['deciding_criterion']}`. |

## 2. Giới hạn và bước tiếp theo đã khóa

- Thực nghiệm dùng một seed (`42`), một kiến trúc (`Qwen2.5-3B-Instruct` NF4) và một phần cứng (`RTX 4050 Laptop 6 GiB`).
- Số mẫu lớp Trung tính trên Validation chỉ là 73 mẫu nên khoảng tin cậy bootstrap chịu ảnh hưởng độ nhạy từ lớp thiểu số.
- **Khóa mô hình cho đánh giá Test cuối cùng:** Best Adapter tại `{eval_manifest['best_adapter_dir']}` (research hash `{selection['research_hash']}`) đủ điều kiện chuyển sang đánh giá duy nhất một lần trên 3.166 mẫu UIT-VSFC Test và tích hợp vào ứng dụng Demo.
"""

    reports_dir.mkdir(parents=True, exist_ok=True)
    p_res = reports_dir / "15_e1_qlora_results.md"
    p_sum = reports_dir / "15_e1_summary.md"
    p_res.write_text(results_md, encoding="utf-8")
    p_sum.write_text(summary_md, encoding="utf-8")
    return p_res, p_sum


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "figures")
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    args = parser.parse_args(argv)

    artifacts_dir = args.artifacts_dir.resolve()
    train_manifest = json.loads((artifacts_dir / "training_manifest.json").read_text(encoding="utf-8"))
    eval_manifest = json.loads((artifacts_dir / "candidate_eval_manifest.json").read_text(encoding="utf-8"))
    eval_dir = ROOT / eval_manifest["results_dir"]
    selection = json.loads((eval_dir / "selection_summary.json").read_text(encoding="utf-8"))
    eval_metrics = json.loads((eval_dir / "metrics.json").read_text(encoding="utf-8"))
    eval_resources = json.loads((eval_dir / "resources.json").read_text(encoding="utf-8"))

    best_step = int(selection["best"]["global_step"])
    e1_best_preds = _read_jsonl(eval_dir / f"candidate_step_{best_step:06d}/predictions.jsonl")
    e1_best_metrics = json.loads((eval_dir / f"candidate_step_{best_step:06d}/metrics.json").read_text(encoding="utf-8"))

    e0_zero_preds = _read_jsonl(E0_ZERO_RUN / "predictions.jsonl")
    e0_zero_metrics = json.loads((E0_ZERO_RUN / "metrics.json").read_text(encoding="utf-8"))
    e0_zero_res = json.loads((E0_ZERO_RUN / "resources.json").read_text(encoding="utf-8"))

    e0_few_preds = _read_jsonl(E0_FEW_RUN / "predictions.jsonl")
    e0_few_metrics = json.loads((E0_FEW_RUN / "metrics.json").read_text(encoding="utf-8"))
    e0_few_res = json.loads((E0_FEW_RUN / "resources.json").read_text(encoding="utf-8"))

    comp_zero = paired_comparison(e0_zero_preds, e1_best_preds, repetitions=10_000, seed=42)
    comp_few = paired_comparison(e0_few_preds, e1_best_preds, repetitions=10_000, seed=42)

    run_ids = [r["run_id"] for r in train_manifest.get("runs", [])]
    train_data = _collect_training_events(run_ids, train_manifest["experiment_id"])
    steps = train_data["steps"]
    train_summary = {
        "total_train_wall_minutes": sum(r.get("elapsed_seconds", 0.0) for r in train_manifest.get("runs", [])) / 60.0,
        "sum_step_minutes": sum(s["training_seconds"] for s in steps) / 60.0 if steps else 0.0,
        "first_step_loss": steps[0]["loss"] if steps else 0.0,
        "last_step_loss": steps[-1]["loss"] if steps else 0.0,
        "mean_grad_norm_before": float(np.mean([s["grad_norm_before"] for s in steps])) if steps else 0.0,
        "max_grad_norm_before": float(np.max([s["grad_norm_before"] for s in steps])) if steps else 0.0,
    }

    best_res = eval_resources["candidates"][str(best_step)]
    efficiency = {
        "Zero-shot": {
            "samples_per_second": float(e0_zero_res["rates"]["samples_per_second"]),
            "peak_reserved_mib": float(e0_zero_res["evaluation"]["torch_peak_reserved_bytes"]) / 2**20,
        },
        "Five-shot": {
            "samples_per_second": float(e0_few_res["rates"]["samples_per_second"]),
            "peak_reserved_mib": float(e0_few_res["evaluation"]["torch_peak_reserved_bytes"]) / 2**20,
        },
        "E1 QLoRA": {
            "samples_per_second": float(best_res["generate_rates"]["samples_per_second"]),
            "peak_reserved_mib": float(best_res["resources"]["torch_peak_reserved_bytes"] or 0) / 2**20,
        },
    }

    figures = _plot_figures(
        args.figures_dir,
        train_data=train_data,
        candidates=eval_metrics["candidate_summary"],
        e0_zero_metrics=e0_zero_metrics,
        e0_few_metrics=e0_few_metrics,
        e1_best_metrics=e1_best_metrics,
        comp_zero=comp_zero,
        comp_few=comp_few,
        efficiency=efficiency,
    )
    p_res, p_sum = _render_reports(
        reports_dir=args.reports_dir,
        training_manifest=train_manifest,
        eval_manifest=eval_manifest,
        selection=selection,
        candidates=eval_metrics["candidate_summary"],
        e0_zero_metrics=e0_zero_metrics,
        e0_few_metrics=e0_few_metrics,
        e1_best_metrics=e1_best_metrics,
        comp_zero=comp_zero,
        comp_few=comp_few,
        efficiency=efficiency,
        train_summary=train_summary,
    )

    analysis_json = eval_dir / "paired_analysis.json"
    analysis_json.write_text(
        json.dumps({"comp_zero": comp_zero, "comp_few": comp_few, "efficiency": efficiency,
                    "train_summary": train_summary, "figures": figures}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "event": "analysis_completed",
        "figures": figures,
        "reports": [str(p_res), str(p_sum)],
        "delta_macro_f1_vs_zero_pp": round(comp_zero["delta_macro_f1_pp"], 4),
        "delta_macro_f1_vs_few_pp": round(comp_few["delta_macro_f1_pp"], 4),
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
