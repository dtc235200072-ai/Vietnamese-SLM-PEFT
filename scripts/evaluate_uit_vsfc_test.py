"""Đánh giá cuối cùng duy nhất một lần trên tập UIT-VSFC Test (3.166 mẫu): Base Zero-shot vs E1 Best Adapter."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter
from typing import Any
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
RAW_TEST_PATH = ROOT / "data/raw/uit_vsfc/default/test/0000.parquet"
RAW_TEST_SHA256 = "74a223204066690a2d6b6c3dac85178e8acc43b0a7f2b11e25e52d5837911e78"
DEFAULT_BEST_ADAPTER = ROOT / "adapters/e1_uit_vsfc_qwen3b_qlora_nf4/best_adapter"
LABELS = ("Tiêu cực", "Trung tính", "Tích cực")
COLUMNS = (*LABELS, "Không hợp lệ")

# Khóa chính xác nguyên văn prompt của ô 67 Notebook 01 & v1.
SYSTEM_PROMPT = "Bạn là hệ thống phân loại cảm xúc tiếng Việt."
USER_PROMPT = (
    "Hãy phân loại cảm xúc của phản hồi sau thành\n"
    "một trong ba nhãn: Tiêu cực, Trung tính, Tích cực.\n"
    "Chỉ trả về tên nhãn.\n\n"
    "Phản hồi: {sentence}"
)


def _set_offline_env() -> None:
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_DEACTIVATE_ASYNC_LOAD="1",
        USE_HUB_KERNELS="0",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        HF_HUB_DISABLE_TELEMETRY="1",
    )


def normalize_for_model(text: str) -> str:
    """Chuẩn hóa chính xác như Notebook 02: NFC, strip hai đầu, thu gọn khoảng trắng ngang, giữ xuống dòng."""
    if not isinstance(text, str):
        raise TypeError("Phản hồi phải là chuỗi.")
    raw = unicodedata.normalize("NFC", text)
    return re.sub(r"[\t \u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]+", " ", raw.strip())


def load_verified_test_prompts(tokenizer: Any, config: Any, *, test_path: Path = RAW_TEST_PATH) -> tuple[list[dict[str, Any]], dict[int, int], dict[str, Any]]:
    """Đọc tập Test gốc, xác minh SHA-256, áp dụng chuẩn hóa và mã hóa khuôn Zero-shot đã khóa."""
    import pyarrow.parquet as pq

    with test_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != RAW_TEST_SHA256:
        raise ValueError(f"Sai SHA-256 tập Test gốc: {digest}")

    table = pq.read_table(test_path)
    rows = table.to_pylist()
    if len(rows) != 3166:
        raise ValueError(f"Tập Test cần đúng 3.166 mẫu, nhận được {len(rows)}.")

    chat_hash = hashlib.sha256(tokenizer.chat_template.encode("utf-8")).hexdigest()
    if chat_hash != config.model.chat_template_sha256:
        raise ValueError("Sai chat_template_sha256 của tokenizer.")

    dataset: list[dict[str, Any]] = []
    references: dict[int, int] = {}
    lengths: list[int] = []
    over_256 = 0
    for idx, row in enumerate(rows):
        sent = normalize_for_model(row["sentence"])
        label = int(row["sentiment"])
        if label not in (0, 1, 2):
            raise ValueError(f"Nhãn Test ngoài miền tại index={idx}: {label}")
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT.format(sentence=sent)},
        ]
        ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False
        )
        lengths.append(len(ids))
        if len(ids) > 256:
            over_256 += 1
        dataset.append({
            "original_index": idx,
            "input_ids": list(ids),
            "attention_mask": [1] * len(ids),
            "prompt_length": len(ids),
            "sequence_length": len(ids),
        })
        references[idx] = label

    stats = {
        "test_sha256": digest,
        "samples": len(dataset),
        "total_prompt_tokens": sum(lengths),
        "min_tokens": min(lengths),
        "max_tokens": max(lengths),
        "over_256_count": over_256,
        "class_counts": [sum(1 for v in references.values() if v == c) for c in (0, 1, 2)],
    }
    return dataset, references, stats


def _cleanup_gpu() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _run_generation_test(model, tokenizer, dataset, references, config, *, max_input_cap: int) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader
    from src.data.collators import GenerationCollator
    from src.evaluation.generation import decode_batch, generation_options, join_predictions
    from src.utils.resources import measure_phase, throughput

    # Cho phép nâng trần bộ đệm nếu tập Test có câu dài hơn 256 token mà không cắt xén truy vấn.
    exp_copy = config.experiment.model_copy(
        update={
            "max_length": max(config.experiment.max_length, max_input_cap),
            "max_input_length": max(config.experiment.max_input_length, max_input_cap),
            "expected_samples": len(dataset),
        }
    )
    eval_cfg = config.model_copy(update={"experiment": exp_copy})

    collate = GenerationCollator(eval_cfg)

    def pack(rows):
        return [r["original_index"] for r in rows], collate(rows)

    loader = DataLoader(dataset, batch_size=eval_cfg.experiment.batch_size, shuffle=False,
                        drop_last=False, num_workers=0, collate_fn=pack)
    options = generation_options(eval_cfg, model)
    device = next(model.parameters()).device
    is_cuda = device.type == "cuda"

    rows = []
    durations = []
    with measure_phase("inference", device=str(device)) as res, torch.inference_mode():
        for batch_index, (indices, batch) in enumerate(loader):
            inputs = {k: v.to(device) for k, v in batch.items()}
            if is_cuda:
                torch.cuda.synchronize(device)
            t0 = perf_counter()
            out = model.generate(**inputs, **options)
            if is_cuda:
                torch.cuda.synchronize(device)
            sec = perf_counter() - t0
            durations.append(sec)
            rows.extend(decode_batch(tokenizer, batch, out.cpu(), indices, eval_cfg, batch_index, sec))
            del inputs, out

    predictions, metrics = join_predictions(rows, references, eval_cfg, official=True)
    gen_sec = sum(durations)
    return {
        "predictions": predictions,
        "metrics": metrics,
        "resources": res,
        "generate_seconds": gen_sec,
        "generate_rates": throughput(
            gen_sec,
            samples=len(predictions),
            non_padding_tokens=sum(r["input_tokens"] for r in predictions),
            generated_tokens=sum(r["generated_tokens"] for r in predictions),
        ),
    }


def _plot_test_figures(figures_dir: Path, base_m: dict[str, Any], e1_m: dict[str, Any]) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    figures_dir.mkdir(parents=True, exist_ok=True)
    created = []

    def _nf1(m):
        return next(x["f1"] for x in m["per_class"] if x["id"] == 1)

    names = ["Macro-F1", "Accuracy", "Weighted-F1", "F1 Trung tính"]
    b_vals = [base_m["macro_f1"] * 100, base_m["accuracy"] * 100, base_m["weighted_f1"] * 100, _nf1(base_m) * 100]
    e_vals = [e1_m["macro_f1"] * 100, e1_m["accuracy"] * 100, e1_m["weighted_f1"] * 100, _nf1(e1_m) * 100]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    b1 = ax.bar(x - 0.18, b_vals, 0.34, label="Base Zero-shot", color="#6baed6")
    b2 = ax.bar(x + 0.18, e_vals, 0.34, label="E1 QLoRA (Best Adapter)", color="#238b45")
    for group in (b1, b2):
        for bar in group:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Phần trăm (%)")
    ax.set_title("Đánh giá cuối cùng trên UIT-VSFC Test (N = 3.166): Base Zero-shot vs E1 QLoRA")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p30 = figures_dir / "30_test_zero_shot_vs_e1_metrics.png"
    fig.savefig(p30, dpi=300)
    plt.close(fig)
    created.append(p30.name)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for ax, metrics, title, cmap in (
        (ax1, base_m, "Test — Base Zero-shot (N = 3.166)", "Blues"),
        (ax2, e1_m, "Test — E1 QLoRA Best Adapter (N = 3.166)", "Greens"),
    ):
        cm = np.array(metrics["confusion_matrix"], dtype=np.float64)
        ax.imshow(cm, cmap=cmap)
        ax.set_xticks(range(len(COLUMNS)))
        ax.set_xticklabels(COLUMNS, rotation=15, ha="right")
        ax.set_yticks(range(len(LABELS)))
        ax.set_yticklabels(LABELS)
        ax.set_xlabel("Nhãn dự đoán")
        ax.set_ylabel("Nhãn thật")
        ax.set_title(title)
        thresh = cm.max() * 0.55
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black", fontsize=9.5)
    fig.tight_layout()
    p31 = figures_dir / "31_test_confusion_matrices.png"
    fig.savefig(p31, dpi=300)
    plt.close(fig)
    created.append(p31.name)
    return created


def _eval_test_worker(kind: str, best_adapter: Path, out_dir: Path) -> None:
    import torch
    from transformers import AutoTokenizer
    from scripts.evaluate_uit_vsfc_zero_shot import load_base
    from src.e0_config import load_e0
    from src.e1_config import load_e1
    from src.models.qwen_qlora import load_model
    from src.training.checkpoint import verify_directory_checksums
    from src.utils.experiment import _encode
    from src.utils.reproducibility import seed_everything

    config = load_e1()
    tokenizer = AutoTokenizer.from_pretrained(
        config.model.tokenizer_id,
        revision=config.model.tokenizer_revision,
        cache_dir=str(ROOT / ".cache/huggingface/hub"),
        local_files_only=True,
        trust_remote_code=False,
    )
    dataset, references, stats = load_verified_test_prompts(tokenizer, config)
    max_cap = max(256, stats["max_tokens"])

    seed_everything(config.experiment.seed, deterministic=False)
    torch.cuda.manual_seed_all(config.experiment.seed)

    if kind == "base":
        model = load_base(load_e0())
        sub = out_dir / "base_zero_shot"
    else:
        verify_directory_checksums(best_adapter)
        loaded = load_model(
            config,
            "inference",
            adapter_dir=best_adapter,
            metadata={
                "model_id": config.model.model_id,
                "model_revision": config.model.model_revision,
                "research_hash": config.research_hash(),
            },
        )
        model = loaded.model
        sub = out_dir / "e1_qlora_best"

    res = _run_generation_test(model, tokenizer, dataset, references, config, max_input_cap=max_cap)
    sub.mkdir(parents=True, exist_ok=True)
    with (sub / "predictions.jsonl").open("w", encoding="utf-8", newline="\n") as s:
        for r in res["predictions"]:
            s.write(_encode(r))
    (sub / "metrics.json").write_text(_encode(res["metrics"]), encoding="utf-8")
    (sub / "resources.json").write_text(_encode({
        "generate_seconds": res["generate_seconds"],
        "generate_rates": res["generate_rates"],
        "resources": res["resources"],
    }), encoding="utf-8")
    print(json.dumps({
        "event": f"test_{kind}_done",
        "macro_f1": res["metrics"]["macro_f1"],
        "accuracy": res["metrics"]["accuracy"],
        "invalid_count": res["metrics"]["invalid_count"],
        "generate_seconds": round(res["generate_seconds"], 2),
    }), flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Chỉ xác minh SHA-256 và thống kê token Test trên CPU.")
    mode.add_argument("--run", action="store_true", help="Chạy đánh giá cuối cùng duy nhất một lần trên tập Test.")
    mode.add_argument("--worker", choices=("base", "e1"), default=None, help="Tiến trình con cô lập cho từng mô hình.")
    parser.add_argument("--best-adapter", type=Path, default=DEFAULT_BEST_ADAPTER)
    args = parser.parse_args(argv)

    _set_offline_env()
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    out_dir = ROOT / "results/final_test_uit_vsfc/official_test"
    if args.worker is not None:
        _eval_test_worker(args.worker, args.best_adapter.resolve(), out_dir)
        return

    import subprocess
    from transformers import AutoTokenizer
    from src.e1_config import load_e1

    config = load_e1()
    tokenizer = AutoTokenizer.from_pretrained(
        config.model.tokenizer_id,
        revision=config.model.tokenizer_revision,
        cache_dir=str(ROOT / ".cache/huggingface/hub"),
        local_files_only=True,
        trust_remote_code=False,
    )
    _, _, stats = load_verified_test_prompts(tokenizer, config)

    if not args.run:
        print(json.dumps({"mode": "dry-run", "test_stats": stats}, ensure_ascii=False, indent=2))
        return

    from scripts.analyze_e1_results import _read_jsonl, paired_comparison
    from src.utils.experiment import _encode

    best_adapter = args.best_adapter.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Chạy từng mô hình trong tiến trình con riêng để giải phóng 100% RAM/VRAM.
    for kind in ("base", "e1"):
        subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()),
             "--worker", kind, "--best-adapter", str(best_adapter)],
            cwd=ROOT,
            check=True,
        )

    base_out = {
        "predictions": _read_jsonl(out_dir / "base_zero_shot/predictions.jsonl"),
        "metrics": json.loads((out_dir / "base_zero_shot/metrics.json").read_text(encoding="utf-8")),
        **json.loads((out_dir / "base_zero_shot/resources.json").read_text(encoding="utf-8")),
    }
    e1_out = {
        "predictions": _read_jsonl(out_dir / "e1_qlora_best/predictions.jsonl"),
        "metrics": json.loads((out_dir / "e1_qlora_best/metrics.json").read_text(encoding="utf-8")),
        **json.loads((out_dir / "e1_qlora_best/resources.json").read_text(encoding="utf-8")),
    }

    comp = paired_comparison(base_out["predictions"], e1_out["predictions"], repetitions=10_000, seed=42)

    summary_payload = {
        "test_stats": stats,
        "best_adapter": str(best_adapter.relative_to(ROOT).as_posix()),
        "research_hash": config.research_hash(),
        "base_zero_shot_metrics": base_out["metrics"],
        "e1_qlora_best_metrics": e1_out["metrics"],
        "paired_comparison": comp,
    }
    (out_dir / "test_summary.json").write_text(_encode(summary_payload), encoding="utf-8")

    figures = _plot_test_figures(ROOT / "figures", base_out["metrics"], e1_out["metrics"])

    def pct(v: float) -> str:
        return f"{v * 100:.4f}%"

    bm, em = base_out["metrics"], e1_out["metrics"]
    b_nf1 = next(x["f1"] for x in bm["per_class"] if x["id"] == 1)
    e_nf1 = next(x["f1"] for x in em["per_class"] if x["id"] == 1)
    cls_rows = "\n".join(
        f"| {r['name']} ({r['support']}) | {pct(r['a']['f1'])} | {pct(r['b']['f1'])} | "
        f"{r['delta_f1']*100:+.4f} điểm | {pct(r['b']['precision'])} | {pct(r['b']['recall'])} |"
        for r in comp["per_class"]
    )
    report_md = f"""# Đánh giá cuối cùng trên tập UIT-VSFC Test (N = 3.166)

**Đánh giá một lần duy nhất sau khi khóa mô hình trên Validation · SHA-256 Test `{stats['test_sha256']}`**

## 1. Phạm vi và tính toàn vẹn dữ liệu Test

- Tập Test chính thức gồm **3.166 phản hồi** (phân bố lớp 0 / 1 / 2: `{stats['class_counts'][0]} / {stats['class_counts'][1]} / {stats['class_counts'][2]}`).
- Áp dụng đúng chuẩn hóa `normalize_for_model` và prompt Zero-shot đã khóa. Độ dài đầu vào từ {stats['min_tokens']} đến {stats['max_tokens']} token (số mẫu vượt 256: {stats['over_256_count']}, không cắt xén).
- Không dùng kết quả Test để điều chỉnh siêu tham số, prompt hay lựa chọn adapter.

## 2. Kết quả tổng thể trên tập Test

| Phương pháp | Macro-F1 | Accuracy | Weighted-F1 | F1 Trung tính | Không hợp lệ | Thông lượng sinh (mẫu/giây) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Zero-shot (Qwen2.5-3B NF4) | {pct(bm['macro_f1'])} | {pct(bm['accuracy'])} | {pct(bm['weighted_f1'])} | {pct(b_nf1)} | {bm['invalid_count']} | {base_out['generate_rates']['samples_per_second']:.4f} |
| **E1 QLoRA (Best Adapter)** | **{pct(em['macro_f1'])}** | **{pct(em['accuracy'])}** | **{pct(em['weighted_f1'])}** | **{pct(e_nf1)}** | **{em['invalid_count']}** | **{e1_out['generate_rates']['samples_per_second']:.4f}** |

- **Chênh lệch Macro-F1 (E1 − Zero-shot):** **{comp['delta_macro_f1_pp']:+.4f} điểm phần trăm** (CI 95% bootstrap ghép cặp 10.000 lần: `[{comp['bootstrap_ci_95_pp'][0]:+.4f}; {comp['bootstrap_ci_95_pp'][1]:+.4f}]`).
- **Kiểm định McNemar chính xác hai phía:** cải thiện {comp['improved']} mẫu, suy giảm {comp['degraded']} mẫu, tăng ròng **{comp['net_correct_gain']:+d} mẫu đúng**, `p = {comp['mcnemar_exact_two_sided_p']:.6g}`.

## 3. Chi tiết theo từng lớp cảm xúc trên Test

| Lớp (Support) | F1 Zero-shot | F1 E1 QLoRA | Δ F1 | Precision E1 | Recall E1 |
| --- | ---: | ---: | ---: | ---: | ---: |
{cls_rows}

![So sánh chỉ số trên Test](../figures/30_test_zero_shot_vs_e1_metrics.png)
![Ma trận nhầm lẫn trên Test](../figures/31_test_confusion_matrices.png)
"""
    report_path = ROOT / "reports/16_final_test_evaluation.md"
    report_path.write_text(report_md, encoding="utf-8")
    print(json.dumps({
        "event": "final_test_completed",
        "base_macro_f1": bm["macro_f1"],
        "e1_macro_f1": em["macro_f1"],
        "delta_macro_f1_pp": round(comp["delta_macro_f1_pp"], 4),
        "figures": figures,
        "report": str(report_path),
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
