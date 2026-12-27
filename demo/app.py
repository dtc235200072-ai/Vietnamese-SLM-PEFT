r"""Ứng dụng Web Demo trực quan cho đồ án Vietnamese-SLM-PEFT (Tornado Web App).

Nạp duy nhất MỘT nền Qwen2.5-3B-Instruct lượng tử hóa NF4 4-bit và chuyển nóng đồng thời
hai adapter QLoRA FP32 (Cảm xúc 3 lớp + Chủ đề 4 lớp) trong giới hạn VRAM 6 GiB.

Chạy trực tiếp trong .venv hiện có:
    .\.venv\Scripts\python.exe -B -X utf8 demo/app.py --port 7860
Chế độ kiểm thử giao diện CPU không cần GPU:
    .\.venv\Scripts\python.exe -B -X utf8 demo/app.py --mock --port 7860
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import sys
from time import perf_counter
from typing import Any
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_ADAPTER = ROOT / "adapters/e1_uit_vsfc_qwen3b_qlora_nf4/best_adapter"
DEFAULT_TOPIC_ADAPTER = ROOT / "adapters/e2_uit_vsfc_topic_qwen3b_qlora_nf4/best_adapter"
DEFAULT_EXAMPLES = ROOT / "demo/examples.json"

SYSTEM_PROMPT = "Bạn là hệ thống phân loại cảm xúc tiếng Việt."
USER_PROMPT = (
    "Hãy phân loại cảm xúc của phản hồi sau thành\n"
    "một trong ba nhãn: Tiêu cực, Trung tính, Tích cực.\n"
    "Chỉ trả về tên nhãn.\n\n"
    "Phản hồi: {sentence}"
)
LABELS = {0: "Tiêu cực", 1: "Trung tính", 2: "Tích cực", -1: "Không hợp lệ"}
LABEL_ORDER = (0, 1, 2)

TOPIC_SYSTEM_PROMPT = "Bạn là hệ thống phân loại chủ đề tiếng Việt."
TOPIC_USER_PROMPT = (
    "Hãy phân loại chủ đề của phản hồi sau thành\n"
    "một trong bốn nhãn: Giảng viên, Chương trình đào tạo, Cơ sở vật chất, Khác.\n"
    "Chỉ trả về tên nhãn.\n\n"
    "Phản hồi: {sentence}"
)
TOPIC_LABELS = {
    0: "Giảng viên",
    1: "Chương trình đào tạo",
    2: "Cơ sở vật chất",
    3: "Khác",
    -1: "Không hợp lệ",
}
TOPIC_LABEL_ORDER = (0, 1, 2, 3)

DEMO_FIGURES = (
    ("27_e1_confusion_matrix.png", "Ma trận nhầm lẫn E1 Cảm xúc QLoRA trên Validation (N = 1.583)"),
    ("31_test_confusion_matrices.png", "Ma trận nhầm lẫn Cảm xúc: Base Zero-shot vs E1 QLoRA trên Test (N = 3.166)"),
    ("41_e2_topic_metrics_and_cm.png", "Phân loại Chủ đề 4 lớp (E2 QLoRA vs Base Zero-shot) trên Test (N = 3.166)"),
    ("35_ablation_macro_f1_vs_params.png", "Nghiên cứu cắt bỏ A0–A3: Macro-F1 theo số tham số trainable"),
    ("37_model_scale_macro_f1.png", "Khảo sát quy mô mô hình Qwen2.5 (0.5B / 1.5B / 3B) trên Validation & Test"),
)


def normalize_for_model(text: str) -> str:
    raw = unicodedata.normalize("NFC", text)
    return re.sub(r"[\t \u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]+", " ", raw.strip())


def load_examples(path: Path = DEFAULT_EXAMPLES) -> list[dict[str, Any]]:
    """Đọc danh mục câu mẫu Validation từ demo/examples.json."""
    if not path.is_file():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw.get("examples", [])
    return [it for it in items if isinstance(it, dict) and it.get("split") == "validation"]


def _read_first_json(paths: list[Path]) -> tuple[dict[str, Any] | None, str | None]:
    for p in paths:
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8")), p.as_posix()
    return None, None


def _summarize_metrics(m: dict[str, Any] | None) -> dict[str, Any] | None:
    if not m or "macro_f1" not in m:
        return None
    per_cls = m.get("per_class", [])
    nf1 = next((x["f1"] for x in per_cls if x.get("id") == 1), None)
    min_f1 = min((float(x["f1"]) for x in per_cls), default=None)
    return {
        "macro_f1": round(float(m["macro_f1"]) * 100.0, 4),
        "accuracy": round(float(m["accuracy"]) * 100.0, 4),
        "weighted_f1": round(float(m["weighted_f1"]) * 100.0, 4),
        "neutral_f1": round(float(nf1) * 100.0, 4) if nf1 is not None else None,
        "min_class_f1": round(float(min_f1) * 100.0, 4) if min_f1 is not None else None,
        "invalid_count": int(m.get("invalid_count", 0)),
        "total": m.get("total"),
    }


def _row_from_metrics(name: str, m: dict[str, Any] | None, base_macro_f1: float | None, *, note: str = "") -> dict[str, Any] | None:
    s = _summarize_metrics(m)
    if s is None:
        return None
    delta = round(s["macro_f1"] - base_macro_f1, 4) if base_macro_f1 is not None else None
    return {**s, "name": name, "delta_vs_base_pp": delta, "note": note}


def load_real_benchmarks(root: Path = ROOT) -> dict[str, Any]:
    """Đọc số liệu thực tế ưu tiên từ reports/data/ rồi mới tới results/ (không hiển thị số giả)."""
    data_dir = root / "reports/data"
    res_dir = root / "results"

    # 1. Sentiment Validation rows
    z_val, _ = _read_first_json([
        data_dir / "e0_zero_shot_val/metrics.json",
        res_dir / "e0_uit_vsfc_qwen3b_zero_shot_nf4/58c711ad890d4058846fb3fe97392a0a/metrics.json",
    ])
    f_val, _ = _read_first_json([
        data_dir / "e0_five_shot_val/metrics.json",
        res_dir / "e0_uit_vsfc_qwen3b_few_shot_5_nf4/9f1784f2462845a6867165897dad0422/metrics.json",
    ])
    e1_val, _ = _read_first_json([
        data_dir / "e1_qlora_3b_val/metrics.json",
        res_dir / "e1_uit_vsfc_qwen3b_qlora_nf4/60cab487921447239cce6aff4b09d48b/metrics.json",
    ])
    b1_val_42, _ = _read_first_json([
        data_dir / "b1_phobert/val_seed_42/metrics.json",
        res_dir / "b1_uit_vsfc_phobert_base/b91bf56f56154a558e8e3923ddff2d37/metrics.json",
    ])
    b1_val_3seeds, _ = _read_first_json([
        data_dir / "b1_phobert/train_3seeds_summary.json",
        res_dir / "b1_uit_vsfc_phobert_base/train_3seeds_summary.json",
    ])
    a1_val, _ = _read_first_json([
        data_dir / "peft_ablation/a1/metrics.json",
        res_dir / "a1_uit_vsfc_qwen3b_qlora_nf4_r4/e14f1846aef8433ab24a197950498272/metrics.json",
    ])
    a2_val, _ = _read_first_json([
        data_dir / "peft_ablation/a2/metrics.json",
        res_dir / "a2_uit_vsfc_qwen3b_qlora_nf4_r16/5b16b0d4bdd6460d91df4c33f3ec0d41/metrics.json",
    ])
    a3_val, _ = _read_first_json([
        data_dir / "peft_ablation/a3/metrics.json",
        res_dir / "a3_uit_vsfc_qwen3b_qlora_nf4_attn_only/c459e3dd096744ea8fed9d9b19593415/metrics.json",
    ])
    s1_val_zs, _ = _read_first_json([
        data_dir / "model_scale/1_5b/val_zero_shot/metrics.json",
        res_dir / "s1_uit_vsfc_qwen1_5b_qlora_nf4/e8167e34996b45f7a2028d7291d8f2d0/metrics.json",
    ])
    s1_val_ql, _ = _read_first_json([
        data_dir / "model_scale/1_5b/val_qlora/metrics.json",
        res_dir / "s1_uit_vsfc_qwen1_5b_qlora_nf4/ff7b8d97ad484497a3510e2a7cd80bea/metrics.json",
    ])
    s2_val_zs, _ = _read_first_json([
        data_dir / "model_scale/0_5b/val_zero_shot/metrics.json",
        res_dir / "s2_uit_vsfc_qwen0_5b_qlora_nf4/3f848b1173024dafa16632eb8199aa07/metrics.json",
    ])
    s2_val_ql, _ = _read_first_json([
        data_dir / "model_scale/0_5b/val_qlora/metrics.json",
        res_dir / "s2_uit_vsfc_qwen0_5b_qlora_nf4/df8e3d3b597c476d8ab63fdf5551808a/metrics.json",
    ])

    z_val_sum = _summarize_metrics(z_val)
    base_val_mf1 = z_val_sum["macro_f1"] if z_val_sum else None

    b1_val_mean = (
        ((b1_val_3seeds or {}).get("three_seed_validation") or {})
        .get("macro_f1", {})
        .get("mean")
    )
    b1_val_note = (
        f"Seed 42 (3-seed: {float(b1_val_mean) * 100.0:.2f}%)"
        if b1_val_mean is not None
        else "Seed 42"
    ).replace(".", ",")

    val_rows = [
        r for r in (
            _row_from_metrics("Base Zero-shot", z_val, base_val_mf1, note="Qwen2.5-3B NF4"),
            _row_from_metrics("Base Five-shot", f_val, base_val_mf1, note="Qwen2.5-3B NF4 · 5 ví dụ"),
            _row_from_metrics("E1 QLoRA", e1_val, base_val_mf1, note="Qwen2.5-3B · Epoch 3"),
            _row_from_metrics("B1 PhoBERT", b1_val_42, base_val_mf1, note=b1_val_note),
            _row_from_metrics("A1 (Validation)", a1_val, base_val_mf1, note="r=4, 7 mod · 1 epoch"),
            _row_from_metrics("A2 (Validation)", a2_val, base_val_mf1, note="r=16, 7 mod · 1 epoch"),
            _row_from_metrics("A3 (Validation)", a3_val, base_val_mf1, note="r=8, 4 Attn · 1 epoch"),
            _row_from_metrics("Qwen 1.5B Base Zero-shot", s1_val_zs, base_val_mf1, note="NF4"),
            _row_from_metrics("Qwen 1.5B QLoRA", s1_val_ql, base_val_mf1, note="r=8, 7 mod · Epoch 3"),
            _row_from_metrics("Qwen 0.5B Base Zero-shot", s2_val_zs, base_val_mf1, note="NF4"),
            _row_from_metrics("Qwen 0.5B QLoRA", s2_val_ql, base_val_mf1, note="r=8, 7 mod · Epoch 3"),
        ) if r is not None
    ]

    # 2. Sentiment Test rows
    test_3b, _ = _read_first_json([
        data_dir / "final_test_3b/test_summary.json",
        res_dir / "final_test_uit_vsfc/official_test/test_summary.json",
    ])
    b1_test, _ = _read_first_json([
        data_dir / "b1_phobert/official_test/b1_test_summary.json",
        res_dir / "b1_uit_vsfc_phobert_base/official_test/b1_test_summary.json",
    ])
    s1_test, _ = _read_first_json([
        data_dir / "model_scale/1_5b/official_test/test_summary.json",
        res_dir / "model_scale/1_5b/official_test/test_summary.json",
    ])
    s2_test, _ = _read_first_json([
        data_dir / "model_scale/0_5b/official_test/test_summary.json",
        res_dir / "model_scale/0_5b/official_test/test_summary.json",
    ])

    t_zs = test_3b.get("base_zero_shot_metrics") if test_3b else None
    t_e1 = test_3b.get("e1_qlora_best_metrics") if test_3b else None
    t_b1 = ((b1_test.get("per_seed") or {}).get("42") or {}).get("metrics") if b1_test else None
    t_s1_zs = s1_test.get("base_zero_shot_metrics") if s1_test else None
    t_s1_ql = s1_test.get("qlora_best_metrics") if s1_test else None
    t_s2_zs = s2_test.get("base_zero_shot_metrics") if s2_test else None
    t_s2_ql = s2_test.get("qlora_best_metrics") if s2_test else None

    t_zs_sum = _summarize_metrics(t_zs)
    base_test_mf1 = t_zs_sum["macro_f1"] if t_zs_sum else None

    b1_test_mean = (
        ((b1_test or {}).get("three_seed_supplementary") or {})
        .get("macro_f1", {})
        .get("mean")
    )
    b1_test_note = (
        f"Seed 42 (3-seed: {float(b1_test_mean) * 100.0:.2f}%)"
        if b1_test_mean is not None
        else "Seed 42"
    ).replace(".", ",")

    test_rows = [
        r for r in (
            _row_from_metrics("Base Zero-shot", t_zs, base_test_mf1, note="Qwen2.5-3B NF4"),
            _row_from_metrics("E1 QLoRA", t_e1, base_test_mf1, note="Qwen2.5-3B · Best Adapter"),
            _row_from_metrics("B1 PhoBERT", t_b1, base_test_mf1, note=b1_test_note),
            _row_from_metrics("Qwen 1.5B Base Zero-shot", t_s1_zs, base_test_mf1, note="NF4"),
            _row_from_metrics("Qwen 1.5B QLoRA", t_s1_ql, base_test_mf1, note="r=8, 7 mod · Best"),
            _row_from_metrics("Qwen 0.5B Base Zero-shot", t_s2_zs, base_test_mf1, note="NF4"),
            _row_from_metrics("Qwen 0.5B QLoRA", t_s2_ql, base_test_mf1, note="r=8, 7 mod · Best"),
        ) if r is not None
    ]

    # 3. E2 Topic rows (Validation & Test)
    e2_sum, _ = _read_first_json([
        data_dir / "e2_topic/e2_topic_summary.json",
        res_dir / "e2_topic/e2_topic_summary.json",
    ])
    topic_rows: list[dict[str, Any]] = []
    if e2_sum:
        tv_zs = e2_sum.get("val_zero_shot_metrics")
        tv_ql = e2_sum.get("val_qlora_metrics")
        tt_zs = e2_sum.get("test_zero_shot_metrics")
        tt_ql = e2_sum.get("test_qlora_metrics")
        tv_base = _summarize_metrics(tv_zs)["macro_f1"] if _summarize_metrics(tv_zs) else None
        tt_base = _summarize_metrics(tt_zs)["macro_f1"] if _summarize_metrics(tt_zs) else None
        for r in (
            _row_from_metrics("Validation · Base Zero-shot Chủ đề", tv_zs, tv_base, note="Qwen2.5-3B NF4 · 9 không hợp lệ"),
            _row_from_metrics("Validation · E2 Chủ đề QLoRA", tv_ql, tv_base, note=f"Epoch {e2_sum.get('best_epoch', 3)} · 0 không hợp lệ"),
            _row_from_metrics("Test · Base Zero-shot Chủ đề", tt_zs, tt_base, note="N = 3.166 · 23 không hợp lệ"),
            _row_from_metrics("Test · E2 Chủ đề QLoRA (Best)", tt_ql, tt_base, note="N = 3.166 · 0 không hợp lệ · 57,16 MiB"),
        ):
            if r is not None:
                topic_rows.append(r)

    # 4. Hộp thông tin mô hình
    model_card, _ = _read_first_json([data_dir / "e1_model_card.json"])
    if model_card is None:
        cfg_p = root / "configs/experiments/e1_uit_vsfc_qwen3b_qlora_nf4.json"
        paired_p = res_dir / "e1_uit_vsfc_qwen3b_qlora_nf4/60cab487921447239cce6aff4b09d48b/paired_analysis.json"
        if cfg_p.is_file() and paired_p.is_file():
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            paired = json.loads(paired_p.read_text(encoding="utf-8"))
            lora = cfg["experiment"]["lora"]
            adapter_p = root / "adapters/e1_uit_vsfc_qwen3b_qlora_nf4/best_adapter/adapter_model.safetensors"
            model_card = {
                "model_id": cfg["model"]["model_id"],
                "model_revision": cfg["model"]["model_revision"],
                "quantization": "NF4 4-bit (double quant, compute BF16)",
                "lora_r": lora["r"],
                "lora_alpha": lora["lora_alpha"],
                "lora_dropout": lora["lora_dropout"],
                "target_modules": lora["target_modules"],
                "trainable_parameters": lora["expected_trainable_parameters"],
                "trainable_percent": round(100.0 * lora["expected_trainable_parameters"] / (3_085_938_688 + lora["expected_trainable_parameters"]), 4),
                "train_wall_minutes": round(float(paired["train_summary"]["total_train_wall_minutes"]), 2),
                "adapter_safetensors_mib": round(adapter_p.stat().st_size / 2**20, 2) if adapter_p.is_file() else None,
            }
    if model_card is not None and e2_sum is not None:
        model_card = dict(model_card)
        model_card["e2_topic_adapter_mib"] = e2_sum.get("adapter_safetensors_mib")
        model_card["e2_topic_train_wall_minutes"] = e2_sum.get("train_wall_minutes")
        if model_card.get("adapter_safetensors_mib") and e2_sum.get("adapter_safetensors_mib"):
            model_card["dual_adapter_total_mib"] = round(
                float(model_card["adapter_safetensors_mib"]) + float(e2_sum["adapter_safetensors_mib"]), 2
            )

    available_figures = [
        {"filename": fn, "url": f"/figures/{fn}", "caption": cap}
        for fn, cap in DEMO_FIGURES
        if (root / "figures" / fn).is_file()
    ]

    return {
        "data_source": "reports/data" if (data_dir / "manifest.json").is_file() else ("results" if res_dir.is_dir() else "missing"),
        "validation": {
            "e0_zero_shot": z_val_sum,
            "e0_five_shot": _summarize_metrics(f_val),
            "e1_qlora": _summarize_metrics(e1_val),
            "e2_topic_zero_shot": _summarize_metrics(e2_sum.get("val_zero_shot_metrics")) if e2_sum else None,
            "e2_topic_qlora": _summarize_metrics(e2_sum.get("val_qlora_metrics")) if e2_sum else None,
        },
        "test": {
            "base_zero_shot": t_zs_sum,
            "e1_qlora": _summarize_metrics(t_e1),
            "e2_topic_zero_shot": _summarize_metrics(e2_sum.get("test_zero_shot_metrics")) if e2_sum else None,
            "e2_topic_qlora": _summarize_metrics(e2_sum.get("test_qlora_metrics")) if e2_sum else None,
        },
        "validation_rows": val_rows,
        "test_rows": test_rows,
        "topic_rows": topic_rows,
        "model_info": model_card,
        "figures": available_figures,
        "best_adapter_ready": (root / "adapters/e1_uit_vsfc_qwen3b_qlora_nf4/best_adapter/COMPLETE").is_file(),
        "e2_topic_adapter_ready": (root / "adapters/e2_uit_vsfc_topic_qwen3b_qlora_nf4/best_adapter/COMPLETE").is_file(),
    }


def compute_label_probabilities_from_logits(
    model: Any,
    prompt_ids: list[int],
    label_token_sequences: dict[int, list[int]],
    device: Any,
    *,
    label_map: dict[int, str] = LABELS,
    label_order: tuple[int, ...] = LABEL_ORDER,
) -> dict[str, Any]:
    """Tính xác suất N nhãn bằng softmax trên tổng log-likelihood chuỗi token nhãn đầy đủ (nhiều token)."""
    import torch
    import torch.nn.functional as F

    prompt_len = len(prompt_ids)
    seqs = [prompt_ids + label_token_sequences[c] for c in label_order]
    max_len = max(len(s) for s in seqs)
    pad_id = 0
    padded = [s + [pad_id] * (max_len - len(s)) for s in seqs]
    masks = [[1] * len(s) + [0] * (max_len - len(s)) for s in seqs]

    input_ids = torch.tensor(padded, dtype=torch.long, device=device)
    attention_mask = torch.tensor(masks, dtype=torch.long, device=device)

    with torch.inference_mode():
        logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits

    log_likelihoods: dict[int, float] = {}
    for row_idx, cls_id in enumerate(label_order):
        tok_seq = label_token_sequences[cls_id]
        total_ll = 0.0
        for step_offset, tok_id in enumerate(tok_seq):
            pos_logits = logits[row_idx, prompt_len - 1 + step_offset].float()
            log_probs = F.log_softmax(pos_logits, dim=-1)
            total_ll += float(log_probs[tok_id].item())
        log_likelihoods[cls_id] = total_ll

    max_ll = max(log_likelihoods.values())
    exps = {c: math.exp(log_likelihoods[c] - max_ll) for c in label_order}
    denom = sum(exps.values())
    probs = {c: exps[c] / denom for c in label_order}
    return {
        "probabilities": {label_map[c]: round(probs[c], 6) for c in label_order},
        "probabilities_by_id": {str(c): round(probs[c], 6) for c in label_order},
        "log_likelihoods": {label_map[c]: round(log_likelihoods[c], 4) for c in label_order},
        "method": f"softmax_sequence_log_likelihood_{len(label_order)}_labels",
    }


class SentimentEngine:
    """Bộ suy luận đa tác vụ chuyển nóng 2 Adapter QLoRA (Cảm xúc + Chủ đề) trên 1 nền Qwen2.5-3B NF4."""

    def __init__(
        self,
        *,
        mock: bool = False,
        adapter_dir: Path = DEFAULT_ADAPTER,
        topic_adapter_dir: Path = DEFAULT_TOPIC_ADAPTER,
        examples_path: Path = DEFAULT_EXAMPLES,
    ) -> None:
        self.mock = mock
        self.adapter_dir = adapter_dir
        self.topic_adapter_dir = topic_adapter_dir
        self.examples_path = examples_path
        self.has_adapter = False
        self.has_topic_adapter = False
        self.model = None
        self.tokenizer = None
        self.config = None
        self.topic_config = None
        self.options: dict[str, Any] = {}
        self.label_token_sequences: dict[int, list[int]] = {}
        self.topic_label_token_sequences: dict[int, list[int]] = {}
        self.gpu_name = "CPU (Chế độ kiểm thử giao diện --mock)"

        if not mock:
            self._load_real()

    def _load_real(self) -> None:
        os.environ.update(
            HF_HUB_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_DEACTIVATE_ASYNC_LOAD="1",
            USE_HUB_KERNELS="0",
        )
        import torch
        from transformers import AutoTokenizer
        from src.e1_config import load_e1
        from src.e2_topic_config import load_e2_topic
        from src.evaluation.generation import generation_options

        self.config = load_e1()
        self.topic_config = load_e2_topic()
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model.tokenizer_id,
            revision=self.config.model.tokenizer_revision,
            cache_dir=str(ROOT / ".cache/huggingface/hub"),
            local_files_only=True,
            trust_remote_code=False,
        )
        self.label_token_sequences = {
            c: self.tokenizer.encode(LABELS[c], add_special_tokens=False) for c in LABEL_ORDER
        }
        self.topic_label_token_sequences = {
            c: self.tokenizer.encode(TOPIC_LABELS[c], add_special_tokens=False) for c in TOPIC_LABEL_ORDER
        }

        has_sent_files = (self.adapter_dir / "adapter_model.safetensors").is_file()
        has_topic_files = (self.topic_adapter_dir / "adapter_model.safetensors").is_file()

        if has_sent_files:
            from src.models.qwen_qlora import load_model, validate_adapter

            try:
                loaded = load_model(
                    self.config,
                    "inference",
                    adapter_dir=self.adapter_dir,
                    metadata={
                        "model_id": self.config.model.model_id,
                        "model_revision": self.config.model.model_revision,
                        "research_hash": self.config.research_hash(),
                    },
                )
                self.model = loaded.model
            except RuntimeError as exc:
                if "RAM trống dưới" not in str(exc):
                    raise
                from peft import PeftModel
                from scripts.evaluate_uit_vsfc_zero_shot import load_base
                from src.e0_config import load_e0

                base = load_base(load_e0())
                base.config.use_cache = self.config.experiment.generation.use_cache
                peft_model = PeftModel.from_pretrained(base, str(self.adapter_dir), is_trainable=False)
                peft_model.eval()
                peft_model.generation_config.use_cache = self.config.experiment.generation.use_cache
                validate_adapter(peft_model, self.config, "inference")
                self.model = peft_model
            self.has_adapter = True

            # Nạp nóng adapter thứ hai (Chủ đề E2) lên CÙNG MỘT NỀN NF4 6 GiB.
            if has_topic_files:
                self.model.load_adapter(str(self.topic_adapter_dir), adapter_name="topic", is_trainable=False)
                self.model.set_adapter("default")
                self.model.requires_grad_(False)
                self.model.eval()
                self.has_topic_adapter = True
        elif has_topic_files:
            from peft import PeftModel
            from scripts.evaluate_uit_vsfc_zero_shot import load_base
            from src.e0_config import load_e0

            base = load_base(load_e0())
            base.config.use_cache = self.config.experiment.generation.use_cache
            self.model = PeftModel.from_pretrained(base, str(self.topic_adapter_dir), adapter_name="topic", is_trainable=False)
            self.model.requires_grad_(False)
            self.model.eval()
            self.model.generation_config.use_cache = self.config.experiment.generation.use_cache
            self.has_topic_adapter = True
        else:
            from scripts.evaluate_uit_vsfc_zero_shot import load_base
            from src.e0_config import load_e0

            self.model = load_base(load_e0())

        self.options = generation_options(self.config, self.model)
        self.gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    @staticmethod
    def _mock_probs_generic(
        pred: int,
        *,
        use_adapter: bool,
        label_map: dict[int, str],
        label_order: tuple[int, ...],
    ) -> dict[str, Any]:
        logits = {c: -1.6 for c in label_order}
        logits[pred] = 2.15 if use_adapter else 1.15
        m = max(logits.values())
        exps = {c: math.exp(logits[c] - m) for c in label_order}
        s = sum(exps.values())
        probs = {c: exps[c] / s for c in label_order}
        return {
            "probabilities": {label_map[c]: round(probs[c], 6) for c in label_order},
            "probabilities_by_id": {str(c): round(probs[c], 6) for c in label_order},
            "log_likelihoods": {label_map[c]: round(logits[c], 4) for c in label_order},
            "method": f"mock_softmax_sequence_log_likelihood_{len(label_order)}_labels",
        }

    def _infer_task(
        self,
        text: str,
        *,
        task: str,
        use_adapter: bool,
    ) -> dict[str, Any]:
        clean = normalize_for_model(text)
        if not clean:
            raise ValueError("Phản hồi không được để trống.")

        is_topic = task == "topic"
        label_map = TOPIC_LABELS if is_topic else LABELS
        label_order = TOPIC_LABEL_ORDER if is_topic else LABEL_ORDER

        if self.mock:
            t0 = perf_counter()
            lower = clean.lower()
            if is_topic:
                if any(w in lower for w in ("phòng", "quạt", "máy chiếu", "visual studio", "máy tính", "cơ sở", "bàn", "micro", "loa")):
                    pred = 2 if use_adapter or "quạt" in lower or "phòng" in lower else 0
                elif any(w in lower for w in ("chương trình", "môn học", "giáo trình", "tài liệu", "seminar", "bài tập", "thực hành", "tín chỉ")):
                    pred = 1 if use_adapter else 0
                elif any(w in lower for w in ("thầy", "cô", "giảng", "dạy", "mail", "nhiệt tình")):
                    pred = 0
                else:
                    pred = 3
            else:
                if any(w in lower for w in ("nóng", "hỏng", "trễ", "nhàm chán", "không hiểu", "tệ", "khó chịu", "thiếu", "không có quạt", "không check")):
                    pred = 0
                elif any(w in lower for w in ("nhiệt tình", "dễ hiểu", "hài lòng", "bổ ích", "tuyệt", "seminar")):
                    pred = 2
                else:
                    pred = 1
            conf = self._mock_probs_generic(pred, use_adapter=use_adapter, label_map=label_map, label_order=label_order)
            return {
                "label_id": pred,
                "label_name": label_map[pred],
                "raw_completion": label_map[pred],
                "input_tokens": len(clean.split()) + (72 if is_topic else 65),
                "latency_ms": round((perf_counter() - t0) * 1000.0 + (19.5 if use_adapter else 12.2), 2),
                "confidence": conf,
                "mode": "mock",
                "adapter_name": ("topic" if is_topic else "default") if use_adapter else None,
            }

        import torch
        from src.evaluation.classification import parse_completion
        from src.evaluation.generation import split_completion

        sys_prompt = TOPIC_SYSTEM_PROMPT if is_topic else SYSTEM_PROMPT
        usr_prompt = TOPIC_USER_PROMPT if is_topic else USER_PROMPT
        ds_cfg = self.topic_config.dataset if is_topic else self.config.dataset
        tok_seqs = self.topic_label_token_sequences if is_topic else self.label_token_sequences
        target_adapter = "topic" if is_topic else "default"
        has_target_adapter = self.has_topic_adapter if is_topic else self.has_adapter

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": usr_prompt.format(sentence=clean)},
        ]
        ids = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False
        )
        device = next(self.model.parameters()).device
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        mask = torch.ones_like(inp)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = perf_counter()
        with torch.inference_mode():
            has_any_peft = self.has_adapter or self.has_topic_adapter
            if has_any_peft and not use_adapter:
                with self.model.disable_adapter():
                    out = self.model.generate(input_ids=inp, attention_mask=mask, **self.options)
                    conf = compute_label_probabilities_from_logits(
                        self.model, list(ids), tok_seqs, device, label_map=label_map, label_order=label_order
                    )
            else:
                if has_any_peft and has_target_adapter:
                    self.model.set_adapter(target_adapter)
                out = self.model.generate(input_ids=inp, attention_mask=mask, **self.options)
                conf = compute_label_probabilities_from_logits(
                    self.model, list(ids), tok_seqs, device, label_map=label_map, label_order=label_order
                )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latency_ms = (perf_counter() - t0) * 1000.0

        gen_tokens = out[0, len(ids):].cpu().tolist()
        gen = self.config.experiment.generation
        new_tokens, _ = split_completion(gen_tokens, gen.eos_token_id, gen.pad_token_id, gen.max_new_tokens)
        decoded = self.tokenizer.decode(new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        pred_id = parse_completion(decoded, ds_cfg)
        return {
            "label_id": pred_id,
            "label_name": label_map.get(pred_id, "Không hợp lệ"),
            "raw_completion": decoded,
            "input_tokens": len(ids),
            "latency_ms": round(latency_ms, 2),
            "confidence": conf,
            "mode": "qlora" if (has_target_adapter and use_adapter) else "base_zero_shot",
            "adapter_name": target_adapter if (has_target_adapter and use_adapter) else None,
        }

    def predict_compare(self, text: str) -> dict[str, Any]:
        clean = normalize_for_model(text)
        base_sent = self._infer_task(clean, task="sentiment", use_adapter=False)
        e1_sent = self._infer_task(clean, task="sentiment", use_adapter=True) if (self.has_adapter or self.mock) else None
        base_topic = self._infer_task(clean, task="topic", use_adapter=False)
        e2_topic = self._infer_task(clean, task="topic", use_adapter=True) if (self.has_topic_adapter or self.mock) else None
        return {
            "sentence": clean,
            "base_zero_shot": base_sent,
            "e1_qlora": e1_sent,
            "changed": (e1_sent is not None and e1_sent["label_id"] != base_sent["label_id"]),
            "topic_base_zero_shot": base_topic,
            "e2_topic_qlora": e2_topic,
            "topic_changed": (e2_topic is not None and e2_topic["label_id"] != base_topic["label_id"]),
        }

    def predict_batch(self, texts: list[str]) -> dict[str, Any]:
        items = []
        sent_counts = Counter()
        topic_counts = Counter()
        for idx, raw in enumerate(texts):
            if not raw or not raw.strip():
                continue
            res = self.predict_compare(raw)
            active_s = res["e1_qlora"] if res["e1_qlora"] is not None else res["base_zero_shot"]
            active_t = res["e2_topic_qlora"] if res["e2_topic_qlora"] is not None else res["topic_base_zero_shot"]
            sent_counts[active_s["label_name"]] += 1
            topic_counts[active_t["label_name"]] += 1
            items.append({"index": idx + 1, **res})
        return {
            "count": len(items),
            "distribution": dict(sent_counts),
            "topic_distribution": dict(topic_counts),
            "items": items,
        }


HTML_PAGE = """<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Vietnamese-SLM-PEFT — Demo QLoRA Đa Tác Vụ (2 Adapter)</title>
<style>
  :root {
    --bg: #0f172a; --card: #1e293b; --card2: #162033; --muted: #94a3b8; --text: #f8fafc;
    --accent: #10b981; --blue: #38bdf8; --purple: #a78bfa; --warn: #f59e0b; --neg: #ef4444; --border: #334155;
  }
  * { box-sizing: border-box; font-family: "Segoe UI", system-ui, -apple-system, sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); line-height: 1.55; }
  .wrap { max-width: 1240px; margin: 0 auto; padding: 24px 20px 60px; }
  header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 22px; }
  h1 { font-size: 1.55rem; margin: 0; color: #fff; }
  h3 { margin: 0 0 10px 0; font-size: 1.05rem; }
  .sub { color: var(--muted); font-size: 0.91rem; margin-top: 4px; }
  .pill { background: #064e3b; color: #a7f3d0; padding: 6px 12px; border-radius: 999px; font-size: 0.82rem; font-weight: 600; }
  .pill-blue { background: #0c4a6e; color: #bae6fd; padding: 5px 11px; border-radius: 999px; font-size: 0.80rem; font-weight: 600; }
  .tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 20px; }
  .tab { background: var(--card); color: var(--muted); border: 1px solid var(--border); padding: 10px 18px; border-radius: 10px; cursor: pointer; font-weight: 600; }
  .tab.active { background: var(--accent); color: #052e16; border-color: var(--accent); }
  .panel { display: none; }
  .panel.active { display: block; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 18px 20px; margin-bottom: 16px; }
  .task-title { font-size: 0.96rem; font-weight: 700; color: #e2e8f0; margin: 14px 0 8px; display: flex; align-items: center; gap: 8px; }
  textarea { width: 100%; min-height: 92px; background: #0b1220; color: var(--text); border: 1px solid var(--border); border-radius: 10px; padding: 12px; font-size: 0.96rem; resize: vertical; }
  .row { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 12px; align-items: center; }
  button.primary { background: var(--accent); color: #052e16; border: none; padding: 10px 20px; border-radius: 10px; font-weight: 700; cursor: pointer; font-size: 0.94rem; }
  button.secondary { background: #334155; color: #e2e8f0; border: 1px solid #475569; padding: 7px 11px; border-radius: 8px; cursor: pointer; font-size: 0.80rem; }
  button.secondary:hover { background: #475569; }
  button.sample-hard { border-color: #f59e0b; color: #fde68a; }
  button.sample-neu { border-color: #38bdf8; color: #bae6fd; }
  .grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 14px; margin-top: 8px; }
  .badge { display: inline-block; padding: 4px 13px; border-radius: 999px; font-weight: 700; font-size: 0.94rem; margin: 6px 0; }
  .b-pos { background: rgba(16,185,129,0.2); color: #34d399; border: 1px solid #10b981; }
  .b-neg { background: rgba(239,68,68,0.2); color: #f87171; border: 1px solid #ef4444; }
  .b-neu { background: rgba(245,158,11,0.2); color: #fbbf24; border: 1px solid #f59e0b; }
  .b-top0 { background: rgba(56,189,248,0.18); color: #7dd3fc; border: 1px solid #38bdf8; }
  .b-top1 { background: rgba(167,139,250,0.18); color: #c4b5fd; border: 1px solid #a78bfa; }
  .b-top2 { background: rgba(16,185,129,0.2); color: #34d399; border: 1px solid #10b981; }
  .b-top3 { background: rgba(148,163,184,0.2); color: #cbd5e1; border: 1px solid #94a3b8; }
  .gt-box { margin-top: 12px; padding: 11px 14px; border-radius: 10px; background: var(--card2); border: 1px solid #475569; font-size: 0.89rem; }
  .prob-list { margin-top: 8px; display: flex; flex-direction: column; gap: 5px; }
  .prob-row { display: grid; grid-template-columns: 142px 1fr 56px; gap: 8px; align-items: center; font-size: 0.82rem; }
  .bar-bg { background: #0b1220; border-radius: 999px; height: 9px; overflow: hidden; border: 1px solid var(--border); }
  .bar-fill { height: 100%; border-radius: 999px; }
  .bf-neg { background: #ef4444; }
  .bf-neu { background: #f59e0b; }
  .bf-pos { background: #10b981; }
  .bf-t0 { background: #38bdf8; }
  .bf-t1 { background: #a78bfa; }
  .bf-t2 { background: #10b981; }
  .bf-t3 { background: #94a3b8; }
  .info-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(195px, 1fr)); gap: 11px; margin-top: 10px; }
  .info-item { background: var(--card2); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
  .info-label { color: var(--muted); font-size: 0.77rem; }
  .info-val { font-weight: 700; font-size: 0.92rem; margin-top: 2px; }
  .fig-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; margin-top: 14px; }
  .fig-card { background: #fff; color: #0f172a; border-radius: 12px; padding: 10px; }
  .fig-card img { width: 100%; height: auto; display: block; border-radius: 6px; }
  .fig-cap { font-size: 0.83rem; font-weight: 600; margin-top: 8px; color: #1e293b; text-align: center; }
  table { width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 0.86rem; }
  th, td { border-bottom: 1px solid var(--border); padding: 8px 7px; text-align: left; }
  th { color: var(--muted); font-weight: 600; }
  td.num, th.num { text-align: right; }
  .delta-pos { color: #34d399; font-weight: 700; }
  .delta-neg { color: #f87171; font-weight: 700; }
  .meta { color: var(--muted); font-size: 0.82rem; }
  .samples { display: flex; flex-wrap: wrap; gap: 7px; margin-top: 10px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Vietnamese-SLM-PEFT</h1>
      <div class="sub">Qwen2.5-3B-Instruct NF4 4-bit · Chuyển nóng 2 Adapter QLoRA (Cảm xúc 3 lớp + Chủ đề 4 lớp · 0,48% tham số/tác vụ)</div>
    </div>
    <div class="pill" id="statusPill">Đang kết nối...</div>
  </header>

  <div class="tabs">
    <button class="tab active" id="tabBtn-single" onclick="showTab('single', this)">1. Phân tích Đa tác vụ (2 Adapter)</button>
    <button class="tab" id="tabBtn-batch" onclick="showTab('batch', this)">2. Phân loại theo lô (CSV)</button>
    <button class="tab" id="tabBtn-bench" onclick="showTab('bench', this)">3. Kết quả Thực nghiệm &amp; Biểu đồ</button>
  </div>

  <div id="tab-single" class="panel active">
    <div class="card">
      <label for="inputText"><strong>Nhập văn bản tiếng Việt hoặc chọn câu mẫu từ tập Validation (UIT-VSFC):</strong></label>
      <textarea id="inputText" placeholder="Ví dụ: Nhà trường nên cập nhật phần mềm thực hành và phòng máy thoáng mát hơn..."></textarea>
      <div class="samples" id="sampleBtns"></div>
      <div class="gt-box" id="sampleTruthBox" style="display:none;"></div>
      <div class="row">
        <button class="primary" id="runSingleBtn" onclick="runSingle()">Phân tích Cảm xúc &amp; Chủ đề</button>
        <span class="meta" id="singleMsg"></span>
      </div>
    </div>

    <div id="singleResult" style="display:none;">
      <div class="task-title">
        <span>Tác vụ 1 — Phân loại Cảm xúc (3 lớp)</span>
        <span class="pill">Adapter E1 · 57,16 MiB · set_adapter("default")</span>
      </div>
      <div class="grid2">
        <div class="card" style="margin-bottom:0;">
          <div class="meta"><strong>Base Zero-shot</strong> (tắt adapter · <code>disable_adapter()</code>)</div>
          <div id="baseBadge"></div>
          <div class="prob-list" id="baseProbs"></div>
          <div class="meta" id="baseMeta" style="margin-top:8px;"></div>
        </div>
        <div class="card" style="border-color: var(--accent); margin-bottom:0;">
          <div class="meta"><strong>E1 Cảm xúc QLoRA</strong> (14,97M tham số LoRA · r=8, 7 module)</div>
          <div id="qloraBadge"></div>
          <div class="prob-list" id="qloraProbs"></div>
          <div class="meta" id="qloraMeta" style="margin-top:8px;"></div>
        </div>
      </div>

      <div class="task-title">
        <span>Tác vụ 2 — Phân loại Chủ đề (4 lớp)</span>
        <span class="pill-blue">Adapter E2 · 57,16 MiB · set_adapter("topic") trên cùng nền NF4</span>
      </div>
      <div class="grid2">
        <div class="card" style="margin-bottom:0;">
          <div class="meta"><strong>Base Zero-shot Chủ đề</strong> (tắt adapter · <code>disable_adapter()</code>)</div>
          <div id="topicBaseBadge"></div>
          <div class="prob-list" id="topicBaseProbs"></div>
          <div class="meta" id="topicBaseMeta" style="margin-top:8px;"></div>
        </div>
        <div class="card" style="border-color: var(--blue); margin-bottom:0;">
          <div class="meta"><strong>E2 Chủ đề QLoRA</strong> (14,97M tham số LoRA · r=8, 7 module)</div>
          <div id="topicQloraBadge"></div>
          <div class="prob-list" id="topicQloraProbs"></div>
          <div class="meta" id="topicQloraMeta" style="margin-top:8px;"></div>
        </div>
      </div>

      <div class="meta" id="confFormulaNote" style="margin-top:12px;">
        <strong>Cách tính độ tin cậy:</strong> Xác suất từng lớp (3 lớp Cảm xúc và 4 lớp Chủ đề) được tính bằng <em>softmax</em> trên tổng <em>log-likelihood</em> của chuỗi token tên nhãn đầy đủ. Dự đoán chính thức vẫn dùng sinh tham lam (<em>greedy decoding</em>, <code>max_new_tokens=16</code>) và chuyển nóng adapter trên duy nhất một nền Qwen2.5-3B NF4.
      </div>
    </div>
  </div>

  <div id="tab-batch" class="panel">
    <div class="card">
      <label for="batchText"><strong>Nhập nhiều phản hồi (mỗi dòng một câu):</strong></label>
      <textarea id="batchText" style="min-height:140px;"></textarea>
      <div class="row">
        <button class="primary" id="runBatchBtn" onclick="runBatch()">Phân loại toàn bộ lô (2 tác vụ)</button>
        <button class="secondary" onclick="exportCsv()">Tải kết quả CSV</button>
        <span class="meta" id="batchMsg"></span>
      </div>
      <div id="batchSummary" style="margin-top:12px; display:flex; flex-wrap:wrap; gap:8px;"></div>
      <table id="batchTable" style="display:none;">
        <thead>
          <tr>
            <th>#</th>
            <th>Phản hồi</th>
            <th>Cảm xúc: Base → E1 QLoRA</th>
            <th>Chủ đề: Base → E2 QLoRA</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <div id="tab-bench" class="panel">
    <div class="card" id="modelInfoCard" style="display:none;">
      <h3>Thông tin cấu hình hệ thống PEFT Đa tác vụ (đọc trực tiếp từ tệp)</h3>
      <div class="info-grid" id="modelInfoGrid"></div>
    </div>

    <div class="card" id="valCard" style="display:none;">
      <h3>Bảng 1 — Tác vụ Cảm xúc trên UIT-VSFC Validation (N = 1.583)</h3>
      <div class="meta" id="benchSourceNote"></div>
      <table>
        <thead>
          <tr>
            <th>Phương pháp</th>
            <th class="num">Macro-F1 (%)</th>
            <th class="num">Δ vs Base ZS 3B</th>
            <th class="num">Accuracy (%)</th>
            <th class="num">Weighted-F1 (%)</th>
            <th class="num">F1 Trung tính (%)</th>
            <th>Ghi chú</th>
          </tr>
        </thead>
        <tbody id="valBenchBody"></tbody>
      </table>
    </div>

    <div class="card" id="testCard" style="display:none;">
      <h3>Bảng 2 — Tác vụ Cảm xúc trên UIT-VSFC Test (N = 3.166 · đánh giá duy nhất một lần)</h3>
      <table>
        <thead>
          <tr>
            <th>Phương pháp</th>
            <th class="num">Macro-F1 (%)</th>
            <th class="num">Δ vs Base ZS 3B</th>
            <th class="num">Accuracy (%)</th>
            <th class="num">Weighted-F1 (%)</th>
            <th class="num">F1 Trung tính (%)</th>
            <th>Ghi chú</th>
          </tr>
        </thead>
        <tbody id="testBenchBody"></tbody>
      </table>
    </div>

    <div class="card" id="topicBenchCard" style="display:none;">
      <h3>Bảng 3 — Tác vụ E2 Phân loại Chủ đề 4 lớp (Validation N = 1.583 &amp; Test N = 3.166)</h3>
      <table>
        <thead>
          <tr>
            <th>Tập &amp; Phương pháp</th>
            <th class="num">Macro-F1 (%)</th>
            <th class="num">Δ vs Base ZS</th>
            <th class="num">Accuracy (%)</th>
            <th class="num">Weighted-F1 (%)</th>
            <th class="num">Min-Class F1 (%)</th>
            <th>Ghi chú</th>
          </tr>
        </thead>
        <tbody id="topicBenchBody"></tbody>
      </table>
    </div>

    <div class="card" id="figuresCard" style="display:none;">
      <h3>Biểu đồ thực nghiệm chính (300 DPI)</h3>
      <div class="fig-grid" id="figuresGrid"></div>
    </div>
  </div>
</div>

<script>
let lastBatch = [];
let examplesData = [];
let selectedExample = null;

function showTab(name, btn) {
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  if (btn) btn.classList.add('active');
  else {
    const b = document.getElementById('tabBtn-' + name);
    if (b) b.classList.add('active');
  }
}
function badgeHtml(res, task) {
  if (!res) return '<span class="badge b-neu">Chưa nạp adapter</span>';
  if (task === 'topic') {
    const map = {0: 'b-top0', 1: 'b-top1', 2: 'b-top2', 3: 'b-top3'};
    const cls = map[res.label_id] || 'b-neu';
    return `<span class="badge ${cls}">${res.label_name}</span>`;
  }
  const cls = res.label_id === 2 ? 'b-pos' : (res.label_id === 0 ? 'b-neg' : 'b-neu');
  return `<span class="badge ${cls}">${res.label_name}</span>`;
}
function renderProbBars(conf, task) {
  if (!conf || !conf.probabilities) return '';
  const items = task === 'topic'
    ? [
        ['Giảng viên', conf.probabilities['Giảng viên'] || 0, 'bf-t0'],
        ['Chương trình đào tạo', conf.probabilities['Chương trình đào tạo'] || 0, 'bf-t1'],
        ['Cơ sở vật chất', conf.probabilities['Cơ sở vật chất'] || 0, 'bf-t2'],
        ['Khác', conf.probabilities['Khác'] || 0, 'bf-t3'],
      ]
    : [
        ['Tiêu cực', conf.probabilities['Tiêu cực'] || 0, 'bf-neg'],
        ['Trung tính', conf.probabilities['Trung tính'] || 0, 'bf-neu'],
        ['Tích cực', conf.probabilities['Tích cực'] || 0, 'bf-pos'],
      ];
  return items.map(([label, p, cls]) => {
    const pct = (p * 100).toFixed(2);
    return `<div class="prob-row"><span>${label}</span><div class="bar-bg"><div class="bar-fill ${cls}" style="width:${pct}%"></div></div><span style="text-align:right;">${pct}%</span></div>`;
  }).join('');
}
function fmtDelta(v) {
  if (v === null || v === undefined) return '—';
  if (Math.abs(v) < 0.005) return '0.00';
  const cls = v > 0 ? 'delta-pos' : 'delta-neg';
  return `<span class="${cls}">${v > 0 ? '+' : ''}${v.toFixed(2)}</span>`;
}
function renderBenchRows(rows, isTopic) {
  return rows.map(r => {
    const fifth = isTopic ? r.min_class_f1 : r.neutral_f1;
    return `<tr>
      <td><strong>${r.name}</strong></td>
      <td class="num"><strong>${r.macro_f1.toFixed(2)}</strong></td>
      <td class="num">${fmtDelta(r.delta_vs_base_pp)}</td>
      <td class="num">${r.accuracy.toFixed(2)}</td>
      <td class="num">${r.weighted_f1.toFixed(2)}</td>
      <td class="num">${fifth !== null && fifth !== undefined ? fifth.toFixed(2) : '—'}</td>
      <td class="meta">${r.note || ''}</td>
    </tr>`;
  }).join('');
}
function selectExample(ex) {
  selectedExample = ex;
  document.getElementById('inputText').value = ex.sentence;
  const box = document.getElementById('sampleTruthBox');
  box.style.display = 'block';
  const topicLine = ex.true_topic_name
    ? ` · <strong>Chủ đề thật:</strong> ${ex.true_topic_name} (Base = ${ex.recorded_base_topic_name || '—'}, E2 = ${ex.recorded_e2_topic_name || '—'})`
    : '';
  box.innerHTML = `<strong>Mẫu Validation #${ex.original_index}</strong> (${ex.badge}) · ` +
    `<strong>Cảm xúc thật:</strong> ${ex.true_name} (Base = ${ex.recorded_base_zero_shot_name}, E1 = ${ex.recorded_e1_qlora_name})${topicLine}.<br>` +
    `<span class="meta">${ex.note}</span>`;
}

async function init() {
  const st = await (await fetch('/api/status')).json();
  let modeLabel = 'Chỉ Base Zero-shot';
  if (st.mock) modeLabel = 'Chế độ Mock CPU · 2 Adapter giả lập';
  else if (st.has_adapter && st.has_topic_adapter) modeLabel = '1 nền NF4 · 2 Adapter (Cảm xúc + Chủ đề)';
  else if (st.has_adapter) modeLabel = 'Đã nạp Best Adapter E1';
  document.getElementById('statusPill').textContent = `${st.gpu_name} · ${modeLabel}`;

  examplesData = st.examples || [];
  const sb = document.getElementById('sampleBtns');
  examplesData.forEach((ex, i) => {
    const b = document.createElement('button');
    let extra = '';
    if (ex.category === 'hard_e1_wrong') extra = ' sample-hard';
    else if (ex.category === 'neutral_e1_right') extra = ' sample-neu';
    b.className = 'secondary' + extra;
    b.textContent = `Mẫu ${i+1} · ${ex.badge} (#${ex.original_index})`;
    b.onclick = () => selectExample(ex);
    sb.appendChild(b);
  });

  const params = new URLSearchParams(window.location.search);
  const reqEx = Number(params.get('example'));
  const initIdx = (!Number.isNaN(reqEx) && reqEx >= 0 && reqEx < examplesData.length) ? reqEx : 0;
  if (examplesData.length > 0) {
    selectExample(examplesData[initIdx]);
    document.getElementById('batchText').value = examplesData.slice(0, 6).map(e => e.sentence).join('\\n');
  }
  document.getElementById('inputText').addEventListener('input', () => {
    if (selectedExample && document.getElementById('inputText').value.trim() !== selectedExample.sentence) {
      selectedExample = null;
      document.getElementById('sampleTruthBox').style.display = 'none';
    }
  });

  const bm = await (await fetch('/api/benchmarks')).json();
  if (bm.model_info) {
    const mi = bm.model_info;
    document.getElementById('modelInfoCard').style.display = 'block';
    const cards = [
      ['Mô hình nền chung', `${mi.model_id} (${mi.quantization})`],
      ['Cấu hình LoRA', `r=${mi.lora_r}, α=${mi.lora_alpha}, dropout=${mi.lora_dropout}, ${(mi.target_modules || []).length} module`],
      ['Tham số trainable / tác vụ', `${Number(mi.trainable_parameters).toLocaleString('vi-VN')} (${Number(mi.trainable_percent).toFixed(4)}%)`],
      ['Adapter Cảm xúc (E1)', mi.adapter_safetensors_mib ? `${Number(mi.adapter_safetensors_mib).toFixed(2)} MiB (${Number(mi.train_wall_minutes).toFixed(1)} phút)` : '—'],
      ['Adapter Chủ đề (E2)', mi.e2_topic_adapter_mib ? `${Number(mi.e2_topic_adapter_mib).toFixed(2)} MiB (${Number(mi.e2_topic_train_wall_minutes).toFixed(1)} phút)` : '—'],
      ['Tổng 2 Adapter vs 2×PhoBERT', mi.dual_adapter_total_mib ? `${Number(mi.dual_adapter_total_mib).toFixed(2)} MiB vs 1.033,90 MiB` : '—'],
    ];
    document.getElementById('modelInfoGrid').innerHTML = cards.map(([k, v]) =>
      `<div class="info-item"><div class="info-label">${k}</div><div class="info-val">${v}</div></div>`
    ).join('');
  }
  if (bm.validation_rows && bm.validation_rows.length) {
    document.getElementById('valCard').style.display = 'block';
    document.getElementById('benchSourceNote').innerHTML = `Nguồn dữ liệu: <code>${bm.data_source}/</code> (làm tròn 2 chữ số thập phân; chỉ hiển thị mục có tệp thật).`;
    document.getElementById('valBenchBody').innerHTML = renderBenchRows(bm.validation_rows, false);
  }
  if (bm.test_rows && bm.test_rows.length) {
    document.getElementById('testCard').style.display = 'block';
    document.getElementById('testBenchBody').innerHTML = renderBenchRows(bm.test_rows, false);
  }
  if (bm.topic_rows && bm.topic_rows.length) {
    document.getElementById('topicBenchCard').style.display = 'block';
    document.getElementById('topicBenchBody').innerHTML = renderBenchRows(bm.topic_rows, true);
  }
  if (bm.figures && bm.figures.length) {
    document.getElementById('figuresCard').style.display = 'block';
    document.getElementById('figuresGrid').innerHTML = bm.figures.map(f =>
      `<div class="fig-card"><img src="${f.url}" alt="${f.caption}" /><div class="fig-cap">${f.caption}</div></div>`
    ).join('');
  }

  const reqTab = params.get('tab');
  if (reqTab && ['single', 'batch', 'bench'].includes(reqTab)) {
    showTab(reqTab, null);
  }
  if (params.get('autorun') === '1') {
    if (reqTab === 'batch') await runBatch();
    else if (!reqTab || reqTab === 'single') await runSingle();
  }
  window.__DEMO_READY__ = true;
}

async function runSingle() {
  const text = document.getElementById('inputText').value.trim();
  if (!text) return;
  document.getElementById('singleMsg').textContent = 'Đang chuyển nóng 2 adapter & suy luận...';
  const r = await (await fetch('/api/predict', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({text})
  })).json();
  const changes = [];
  if (r.changed) changes.push('Cảm xúc');
  if (r.topic_changed) changes.push('Chủ đề');
  document.getElementById('singleMsg').textContent = changes.length
    ? `Adapter QLoRA đã điều chỉnh nhãn: ${changes.join(' & ')} so với Base Zero-shot.`
    : 'Cả hai tác vụ đồng thuận giữa Base Zero-shot và QLoRA.';
  document.getElementById('singleResult').style.display = 'block';

  document.getElementById('baseBadge').innerHTML = badgeHtml(r.base_zero_shot, 'sentiment');
  document.getElementById('baseProbs').innerHTML = renderProbBars(r.base_zero_shot.confidence, 'sentiment');
  document.getElementById('baseMeta').textContent =
    `Greedy: "${r.base_zero_shot.raw_completion}" · ${r.base_zero_shot.input_tokens} tok · ${r.base_zero_shot.latency_ms.toFixed(1)} ms`;

  document.getElementById('qloraBadge').innerHTML = badgeHtml(r.e1_qlora, 'sentiment');
  document.getElementById('qloraProbs').innerHTML = r.e1_qlora ? renderProbBars(r.e1_qlora.confidence, 'sentiment') : '';
  document.getElementById('qloraMeta').textContent = r.e1_qlora
    ? `Greedy: "${r.e1_qlora.raw_completion}" · ${r.e1_qlora.input_tokens} tok · ${r.e1_qlora.latency_ms.toFixed(1)} ms`
    : 'Chưa nạp adapter E1 Cảm xúc.';

  document.getElementById('topicBaseBadge').innerHTML = badgeHtml(r.topic_base_zero_shot, 'topic');
  document.getElementById('topicBaseProbs').innerHTML = renderProbBars(r.topic_base_zero_shot.confidence, 'topic');
  document.getElementById('topicBaseMeta').textContent =
    `Greedy: "${r.topic_base_zero_shot.raw_completion}" · ${r.topic_base_zero_shot.input_tokens} tok · ${r.topic_base_zero_shot.latency_ms.toFixed(1)} ms`;

  document.getElementById('topicQloraBadge').innerHTML = badgeHtml(r.e2_topic_qlora, 'topic');
  document.getElementById('topicQloraProbs').innerHTML = r.e2_topic_qlora ? renderProbBars(r.e2_topic_qlora.confidence, 'topic') : '';
  document.getElementById('topicQloraMeta').textContent = r.e2_topic_qlora
    ? `Greedy: "${r.e2_topic_qlora.raw_completion}" · ${r.e2_topic_qlora.input_tokens} tok · ${r.e2_topic_qlora.latency_ms.toFixed(1)} ms`
    : 'Chưa nạp adapter E2 Chủ đề.';
}

async function runBatch() {
  const lines = document.getElementById('batchText').value.split(/\\r?\\n/).filter(l => l.trim());
  if (!lines.length) return;
  document.getElementById('batchMsg').textContent = `Đang suy luận 2 tác vụ cho ${lines.length} câu...`;
  const r = await (await fetch('/api/batch', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({texts: lines})
  })).json();
  lastBatch = r.items;
  document.getElementById('batchMsg').textContent = `Hoàn tất ${r.count} phản hồi (Cảm xúc + Chủ đề).`;
  const sentPills = Object.entries(r.distribution || {})
    .map(([k, v]) => `<span class="pill">Cảm xúc · ${k}: ${v}</span>`).join('');
  const topicPills = Object.entries(r.topic_distribution || {})
    .map(([k, v]) => `<span class="pill-blue">Chủ đề · ${k}: ${v}</span>`).join('');
  document.getElementById('batchSummary').innerHTML = sentPills + topicPills;
  const tbl = document.getElementById('batchTable');
  tbl.style.display = 'table';
  tbl.querySelector('tbody').innerHTML = r.items.map(it => {
    const sE1 = it.e1_qlora ? `<strong>${it.e1_qlora.label_name}</strong> <span class="meta">(${it.e1_qlora.latency_ms.toFixed(0)} ms)</span>` : '—';
    const tE2 = it.e2_topic_qlora ? `<strong>${it.e2_topic_qlora.label_name}</strong> <span class="meta">(${it.e2_topic_qlora.latency_ms.toFixed(0)} ms)</span>` : '—';
    return `<tr>
      <td>${it.index}</td>
      <td>${it.sentence}</td>
      <td><span class="meta">${it.base_zero_shot.label_name} →</span> ${sE1}</td>
      <td><span class="meta">${it.topic_base_zero_shot.label_name} →</span> ${tE2}</td>
    </tr>`;
  }).join('');
}

function exportCsv() {
  if (!lastBatch.length) return;
  const header = 'index,sentence,base_sentiment,base_sentiment_ms,e1_sentiment,e1_sentiment_ms,base_topic,base_topic_ms,e2_topic,e2_topic_ms\\n';
  const body = lastBatch.map(it =>
    `${it.index},"${it.sentence.replace(/"/g, '""')}",` +
    `"${it.base_zero_shot.label_name}",${it.base_zero_shot.latency_ms},` +
    `"${it.e1_qlora ? it.e1_qlora.label_name : ''}",${it.e1_qlora ? it.e1_qlora.latency_ms : ''},` +
    `"${it.topic_base_zero_shot.label_name}",${it.topic_base_zero_shot.latency_ms},` +
    `"${it.e2_topic_qlora ? it.e2_topic_qlora.label_name : ''}",${it.e2_topic_qlora ? it.e2_topic_qlora.latency_ms : ''}`
  ).join('\\n');
  const blob = new Blob(['\\uFEFF' + header + body], {type: 'text/csv;charset=utf-8;'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'uit_vsfc_demo_dual_adapter_predictions.csv';
  a.click();
}
init();
</script>
</body>
</html>
"""


def build_tornado_app(engine: SentimentEngine, *, root: Path = ROOT):
    import tornado.web

    class MainHandler(tornado.web.RequestHandler):
        def get(self):
            self.set_header("Content-Type", "text/html; charset=utf-8")
            self.write(HTML_PAGE)

    class StatusHandler(tornado.web.RequestHandler):
        def get(self):
            examples = load_examples(engine.examples_path)
            adapters = []
            if engine.has_adapter:
                adapters.append("default")
            if engine.has_topic_adapter:
                adapters.append("topic")
            self.set_header("Content-Type", "application/json; charset=utf-8")
            self.write(json.dumps({
                "mock": engine.mock,
                "has_adapter": engine.has_adapter,
                "has_topic_adapter": engine.has_topic_adapter,
                "active_adapters": adapters,
                "gpu_name": engine.gpu_name,
                "samples": [e["sentence"] for e in examples],
                "examples": examples,
            }, ensure_ascii=False))

    class BenchmarksHandler(tornado.web.RequestHandler):
        def get(self):
            self.set_header("Content-Type", "application/json; charset=utf-8")
            self.write(json.dumps(load_real_benchmarks(root), ensure_ascii=False))

    class PredictHandler(tornado.web.RequestHandler):
        def post(self):
            body = json.loads(self.request.body.decode("utf-8"))
            result = engine.predict_compare(body.get("text", ""))
            self.set_header("Content-Type", "application/json; charset=utf-8")
            self.write(json.dumps(result, ensure_ascii=False))

    class BatchHandler(tornado.web.RequestHandler):
        def post(self):
            body = json.loads(self.request.body.decode("utf-8"))
            result = engine.predict_batch(body.get("texts", []))
            self.set_header("Content-Type", "application/json; charset=utf-8")
            self.write(json.dumps(result, ensure_ascii=False))

    return tornado.web.Application([
        (r"/", MainHandler),
        (r"/api/status", StatusHandler),
        (r"/api/benchmarks", BenchmarksHandler),
        (r"/api/predict", PredictHandler),
        (r"/api/batch", BatchHandler),
        (r"/figures/(.*)", tornado.web.StaticFileHandler, {"path": str(root / "figures")}),
    ])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--topic-adapter-dir", type=Path, default=DEFAULT_TOPIC_ADAPTER)
    parser.add_argument("--mock", action="store_true", help="Chạy chế độ kiểm thử CPU không nạp GPU.")
    args = parser.parse_args(argv)

    import tornado.ioloop

    engine = SentimentEngine(
        mock=args.mock,
        adapter_dir=args.adapter_dir,
        topic_adapter_dir=args.topic_adapter_dir,
    )
    app = build_tornado_app(engine)
    app.listen(args.port, address=args.host)
    print(f"Vietnamese-SLM-PEFT Demo đang chạy tại http://{args.host}:{args.port} ({engine.gpu_name})", flush=True)
    tornado.ioloop.IOLoop.current().start()


if __name__ == "__main__":
    main()
