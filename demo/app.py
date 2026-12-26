r"""Ứng dụng Demo trực quan cho đồ án Vietnamese-SLM-PEFT (Tornado Web App — Bước 21).

Chạy trực tiếp trong .venv hiện có mà không cần cài thêm thư viện ngoài requirements.txt:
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
DEMO_FIGURES = (
    ("27_e1_confusion_matrix.png", "Ma trận nhầm lẫn E1 QLoRA trên Validation (N = 1.583)"),
    ("31_test_confusion_matrices.png", "Ma trận nhầm lẫn Base Zero-shot vs E1 QLoRA trên Test (N = 3.166)"),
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
    nf1 = next((x["f1"] for x in m.get("per_class", []) if x.get("id") == 1), None)
    return {
        "macro_f1": round(float(m["macro_f1"]) * 100.0, 4),
        "accuracy": round(float(m["accuracy"]) * 100.0, 4),
        "weighted_f1": round(float(m["weighted_f1"]) * 100.0, 4),
        "neutral_f1": round(float(nf1) * 100.0, 4) if nf1 is not None else None,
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

    # 1. Validation rows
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

    # 2. Test rows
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

    # 3. Hộp thông tin mô hình (đọc từ reports/data/e1_model_card.json hoặc fallback)
    model_card, card_src = _read_first_json([data_dir / "e1_model_card.json"])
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
            card_src = "results+configs"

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
        },
        "test": {
            "base_zero_shot": t_zs_sum,
            "e1_qlora": _summarize_metrics(t_e1),
        },
        "validation_rows": val_rows,
        "test_rows": test_rows,
        "model_info": model_card,
        "figures": available_figures,
        "best_adapter_ready": (root / "adapters/e1_uit_vsfc_qwen3b_qlora_nf4/best_adapter/COMPLETE").is_file(),
    }


def compute_label_probabilities_from_logits(
    model: Any,
    prompt_ids: list[int],
    label_token_sequences: dict[int, list[int]],
    device: Any,
) -> dict[str, Any]:
    """Tính xác suất 3 nhãn bằng softmax của tổng log-likelihood chuỗi token nhãn đầy đủ (nhiều token)."""
    import torch
    import torch.nn.functional as F

    prompt_len = len(prompt_ids)
    seqs = [prompt_ids + label_token_sequences[c] for c in LABEL_ORDER]
    max_len = max(len(s) for s in seqs)
    pad_id = 0
    padded = [s + [pad_id] * (max_len - len(s)) for s in seqs]
    masks = [[1] * len(s) + [0] * (max_len - len(s)) for s in seqs]

    input_ids = torch.tensor(padded, dtype=torch.long, device=device)
    attention_mask = torch.tensor(masks, dtype=torch.long, device=device)

    with torch.inference_mode():
        logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits

    log_likelihoods: dict[int, float] = {}
    for row_idx, cls_id in enumerate(LABEL_ORDER):
        tok_seq = label_token_sequences[cls_id]
        total_ll = 0.0
        for step_offset, tok_id in enumerate(tok_seq):
            # Vị trí prompt_len - 1 + step_offset dự đoán token tại prompt_len + step_offset.
            pos_logits = logits[row_idx, prompt_len - 1 + step_offset].float()
            log_probs = F.log_softmax(pos_logits, dim=-1)
            total_ll += float(log_probs[tok_id].item())
        log_likelihoods[cls_id] = total_ll

    # Chuẩn hóa softmax ổn định số học trên 3 nhãn.
    max_ll = max(log_likelihoods.values())
    exps = {c: math.exp(log_likelihoods[c] - max_ll) for c in LABEL_ORDER}
    denom = sum(exps.values())
    probs = {c: exps[c] / denom for c in LABEL_ORDER}
    return {
        "probabilities": {LABELS[c]: round(probs[c], 6) for c in LABEL_ORDER},
        "probabilities_by_id": {str(c): round(probs[c], 6) for c in LABEL_ORDER},
        "log_likelihoods": {LABELS[c]: round(log_likelihoods[c], 4) for c in LABEL_ORDER},
        "method": "softmax_sequence_log_likelihood_3_labels",
    }


class SentimentEngine:
    """Bộ suy luận song song Base Zero-shot vs E1 QLoRA trên cùng một nền Qwen2.5-3B NF4."""

    def __init__(
        self,
        *,
        mock: bool = False,
        adapter_dir: Path = DEFAULT_ADAPTER,
        examples_path: Path = DEFAULT_EXAMPLES,
    ) -> None:
        self.mock = mock
        self.adapter_dir = adapter_dir
        self.examples_path = examples_path
        self.has_adapter = False
        self.model = None
        self.tokenizer = None
        self.config = None
        self.options: dict[str, Any] = {}
        self.label_token_sequences: dict[int, list[int]] = {}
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
        from src.evaluation.generation import generation_options

        self.config = load_e1()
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
        if (self.adapter_dir / "adapter_model.safetensors").is_file():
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
                # Ngưỡng RAM 6 GiB của E1Config phục vụ huấn luyện AdamW; khi chạy Demo suy luận
                # song song trình duyệt trên laptop 16 GB, fallback nạp nền E0 NF4 + PeftModel
                # và vẫn kiểm định toàn vẹn 252 lớp LoRA bằng validate_adapter().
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
        else:
            from scripts.evaluate_uit_vsfc_zero_shot import load_base
            from src.e0_config import load_e0

            self.model = load_base(load_e0())
            self.has_adapter = False

        self.options = generation_options(self.config, self.model)
        self.gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    def _mock_probs(self, pred: int, *, use_adapter: bool) -> dict[str, Any]:
        logits = {0: -1.6, 1: -1.6, 2: -1.6}
        logits[pred] = 2.1 if use_adapter else 1.2
        m = max(logits.values())
        exps = {c: math.exp(logits[c] - m) for c in LABEL_ORDER}
        s = sum(exps.values())
        probs = {c: exps[c] / s for c in LABEL_ORDER}
        return {
            "probabilities": {LABELS[c]: round(probs[c], 6) for c in LABEL_ORDER},
            "probabilities_by_id": {str(c): round(probs[c], 6) for c in LABEL_ORDER},
            "log_likelihoods": {LABELS[c]: round(logits[c], 4) for c in LABEL_ORDER},
            "method": "mock_softmax_sequence_log_likelihood_3_labels",
        }

    def _infer_single(self, text: str, *, use_adapter: bool) -> dict[str, Any]:
        clean = normalize_for_model(text)
        if not clean:
            raise ValueError("Phản hồi không được để trống.")
        if self.mock:
            t0 = perf_counter()
            lower = clean.lower()
            if any(w in lower for w in ("nóng", "hỏng", "trễ", "nhàm chán", "không hiểu", "tệ", "khó chịu", "thiếu", "không có quạt", "không check")):
                pred = 0
            elif any(w in lower for w in ("nhiệt tình", "dễ hiểu", "hài lòng", "bổ ích", "tuyệt", "seminar")):
                pred = 2
            else:
                pred = 1
            conf = self._mock_probs(pred, use_adapter=use_adapter)
            return {
                "label_id": pred,
                "label_name": LABELS[pred],
                "raw_completion": LABELS[pred],
                "input_tokens": len(clean.split()) + 65,
                "latency_ms": round((perf_counter() - t0) * 1000.0 + (18.5 if use_adapter else 12.2), 2),
                "confidence": conf,
                "mode": "mock",
            }

        import torch
        from src.evaluation.classification import parse_completion
        from src.evaluation.generation import split_completion

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT.format(sentence=clean)},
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
            if self.has_adapter and not use_adapter:
                with self.model.disable_adapter():
                    out = self.model.generate(input_ids=inp, attention_mask=mask, **self.options)
                    conf = compute_label_probabilities_from_logits(
                        self.model, list(ids), self.label_token_sequences, device
                    )
            else:
                out = self.model.generate(input_ids=inp, attention_mask=mask, **self.options)
                conf = compute_label_probabilities_from_logits(
                    self.model, list(ids), self.label_token_sequences, device
                )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latency_ms = (perf_counter() - t0) * 1000.0

        gen_tokens = out[0, len(ids):].cpu().tolist()
        gen = self.config.experiment.generation
        new_tokens, _ = split_completion(gen_tokens, gen.eos_token_id, gen.pad_token_id, gen.max_new_tokens)
        decoded = self.tokenizer.decode(new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        pred_id = parse_completion(decoded, self.config.dataset)
        return {
            "label_id": pred_id,
            "label_name": LABELS.get(pred_id, "Không hợp lệ"),
            "raw_completion": decoded,
            "input_tokens": len(ids),
            "latency_ms": round(latency_ms, 2),
            "confidence": conf,
            "mode": "qlora" if (self.has_adapter and use_adapter) else "base_zero_shot",
        }

    def predict_compare(self, text: str) -> dict[str, Any]:
        base = self._infer_single(text, use_adapter=False)
        qlora = self._infer_single(text, use_adapter=True) if (self.has_adapter or self.mock) else None
        return {
            "sentence": normalize_for_model(text),
            "base_zero_shot": base,
            "e1_qlora": qlora,
            "changed": (qlora is not None and qlora["label_id"] != base["label_id"]),
        }

    def predict_batch(self, texts: list[str]) -> dict[str, Any]:
        items = []
        counts = Counter()
        for idx, raw in enumerate(texts):
            if not raw or not raw.strip():
                continue
            res = self.predict_compare(raw)
            active = res["e1_qlora"] if res["e1_qlora"] is not None else res["base_zero_shot"]
            counts[active["label_name"]] += 1
            items.append({"index": idx + 1, **res})
        return {"count": len(items), "distribution": dict(counts), "items": items}


HTML_PAGE = """<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Vietnamese-SLM-PEFT — Demo Phân loại Cảm xúc Tiếng Việt</title>
<style>
  :root {
    --bg: #0f172a; --card: #1e293b; --card2: #162033; --muted: #94a3b8; --text: #f8fafc;
    --accent: #10b981; --blue: #38bdf8; --warn: #f59e0b; --neg: #ef4444; --border: #334155;
  }
  * { box-sizing: border-box; font-family: "Segoe UI", system-ui, -apple-system, sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); line-height: 1.55; }
  .wrap { max-width: 1220px; margin: 0 auto; padding: 24px 20px 60px; }
  header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 22px; }
  h1 { font-size: 1.55rem; margin: 0; color: #fff; }
  h3 { margin: 0 0 10px 0; font-size: 1.08rem; }
  .sub { color: var(--muted); font-size: 0.92rem; margin-top: 4px; }
  .pill { background: #064e3b; color: #a7f3d0; padding: 6px 12px; border-radius: 999px; font-size: 0.83rem; font-weight: 600; }
  .tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 20px; }
  .tab { background: var(--card); color: var(--muted); border: 1px solid var(--border); padding: 10px 18px; border-radius: 10px; cursor: pointer; font-weight: 600; }
  .tab.active { background: var(--accent); color: #052e16; border-color: var(--accent); }
  .panel { display: none; }
  .panel.active { display: block; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 20px; margin-bottom: 18px; }
  textarea { width: 100%; min-height: 98px; background: #0b1220; color: var(--text); border: 1px solid var(--border); border-radius: 10px; padding: 12px; font-size: 0.98rem; resize: vertical; }
  .row { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 12px; align-items: center; }
  button.primary { background: var(--accent); color: #052e16; border: none; padding: 10px 20px; border-radius: 10px; font-weight: 700; cursor: pointer; font-size: 0.95rem; }
  button.secondary { background: #334155; color: #e2e8f0; border: 1px solid #475569; padding: 7px 12px; border-radius: 8px; cursor: pointer; font-size: 0.82rem; }
  button.secondary:hover { background: #475569; }
  button.sample-hard { border-color: #f59e0b; color: #fde68a; }
  button.sample-neu { border-color: #38bdf8; color: #bae6fd; }
  .grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; margin-top: 16px; }
  .badge { display: inline-block; padding: 5px 13px; border-radius: 999px; font-weight: 700; font-size: 0.96rem; margin: 6px 0; }
  .b-pos { background: rgba(16,185,129,0.2); color: #34d399; border: 1px solid #10b981; }
  .b-neg { background: rgba(239,68,68,0.2); color: #f87171; border: 1px solid #ef4444; }
  .b-neu { background: rgba(245,158,11,0.2); color: #fbbf24; border: 1px solid #f59e0b; }
  .gt-box { margin-top: 12px; padding: 12px 14px; border-radius: 10px; background: var(--card2); border: 1px solid #475569; font-size: 0.9rem; }
  .prob-list { margin-top: 10px; display: flex; flex-direction: column; gap: 6px; }
  .prob-row { display: grid; grid-template-columns: 88px 1fr 56px; gap: 8px; align-items: center; font-size: 0.84rem; }
  .bar-bg { background: #0b1220; border-radius: 999px; height: 9px; overflow: hidden; border: 1px solid var(--border); }
  .bar-fill { height: 100%; border-radius: 999px; }
  .bf-neg { background: #ef4444; }
  .bf-neu { background: #f59e0b; }
  .bf-pos { background: #10b981; }
  .info-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin-top: 10px; }
  .info-item { background: var(--card2); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
  .info-label { color: var(--muted); font-size: 0.78rem; }
  .info-val { font-weight: 700; font-size: 0.95rem; margin-top: 2px; }
  .fig-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; margin-top: 14px; }
  .fig-card { background: #fff; color: #0f172a; border-radius: 12px; padding: 10px; }
  .fig-card img { width: 100%; height: auto; display: block; border-radius: 6px; }
  .fig-cap { font-size: 0.84rem; font-weight: 600; margin-top: 8px; color: #1e293b; text-align: center; }
  table { width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 0.88rem; }
  th, td { border-bottom: 1px solid var(--border); padding: 9px 8px; text-align: left; }
  th { color: var(--muted); font-weight: 600; }
  td.num, th.num { text-align: right; }
  .delta-pos { color: #34d399; font-weight: 700; }
  .delta-neg { color: #f87171; font-weight: 700; }
  .meta { color: var(--muted); font-size: 0.84rem; }
  .samples { display: flex; flex-wrap: wrap; gap: 7px; margin-top: 10px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Vietnamese-SLM-PEFT — Phân loại Cảm xúc Phản hồi Sinh viên</h1>
      <div class="sub">Qwen2.5-3B-Instruct NF4 4-bit · So sánh trực tiếp Base Zero-shot &amp; E1 QLoRA (0,48% tham số)</div>
    </div>
    <div class="pill" id="statusPill">Đang kết nối...</div>
  </header>

  <div class="tabs">
    <button class="tab active" id="tabBtn-single" onclick="showTab('single', this)">1. Phân tích &amp; So sánh đơn</button>
    <button class="tab" id="tabBtn-batch" onclick="showTab('batch', this)">2. Phân loại theo lô (CSV)</button>
    <button class="tab" id="tabBtn-bench" onclick="showTab('bench', this)">3. Kết quả Thực nghiệm &amp; Biểu đồ</button>
  </div>

  <div id="tab-single" class="panel active">
    <div class="card">
      <label for="inputText"><strong>Nhập phản hồi sinh viên tiếng Việt hoặc chọn câu mẫu từ tập Validation (UIT-VSFC):</strong></label>
      <textarea id="inputText" placeholder="Ví dụ: Thầy giảng bài rất dễ hiểu và nhiệt tình hỗ trợ sinh viên..."></textarea>
      <div class="samples" id="sampleBtns"></div>
      <div class="gt-box" id="sampleTruthBox" style="display:none;"></div>
      <div class="row">
        <button class="primary" id="runSingleBtn" onclick="runSingle()">Phân loại ngay</button>
        <span class="meta" id="singleMsg"></span>
      </div>
    </div>
    <div class="grid2" id="singleResult" style="display:none;">
      <div class="card">
        <div class="meta"><strong>Base Zero-shot</strong> (nền Qwen2.5-3B NF4, tắt adapter)</div>
        <div id="baseBadge"></div>
        <div class="prob-list" id="baseProbs"></div>
        <div class="meta" id="baseMeta" style="margin-top:10px;"></div>
      </div>
      <div class="card" style="border-color: var(--accent);">
        <div class="meta"><strong>E1 QLoRA</strong> (Qwen2.5-3B NF4 + Best Adapter · 14,97M tham số LoRA)</div>
        <div id="qloraBadge"></div>
        <div class="prob-list" id="qloraProbs"></div>
        <div class="meta" id="qloraMeta" style="margin-top:10px;"></div>
      </div>
    </div>
    <div class="meta" id="confFormulaNote" style="display:none; margin-top:-6px;">
      <strong>Cách tính độ tin cậy:</strong> Xác suất 3 lớp được tính bằng <em>softmax</em> trên tổng <em>log-likelihood</em> của chuỗi token tên nhãn đầy đủ (tên nhãn nhiều token tiếng Việt: Tiêu cực / Trung tính / Tích cực). Dự đoán chính thức vẫn dùng sinh tham lam (<em>greedy decoding</em>, <code>max_new_tokens=16</code>) và chuẩn hóa khớp toàn chuỗi như giao thức E1.
    </div>
  </div>

  <div id="tab-batch" class="panel">
    <div class="card">
      <label for="batchText"><strong>Nhập nhiều phản hồi (mỗi dòng một câu):</strong></label>
      <textarea id="batchText" style="min-height:150px;"></textarea>
      <div class="row">
        <button class="primary" id="runBatchBtn" onclick="runBatch()">Phân loại toàn bộ lô</button>
        <button class="secondary" onclick="exportCsv()">Tải kết quả CSV</button>
        <span class="meta" id="batchMsg"></span>
      </div>
      <div id="batchSummary" style="margin-top:14px;"></div>
      <table id="batchTable" style="display:none;">
        <thead><tr><th>#</th><th>Phản hồi</th><th>Base Zero-shot (ms)</th><th>E1 QLoRA (ms)</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <div id="tab-bench" class="panel">
    <div class="card" id="modelInfoCard" style="display:none;">
      <h3>Thông tin cấu hình mô hình E1 QLoRA (đọc trực tiếp từ tệp)</h3>
      <div class="info-grid" id="modelInfoGrid"></div>
    </div>

    <div class="card" id="valCard" style="display:none;">
      <h3>Bảng 1 — Kết quả trên UIT-VSFC Validation (N = 1.583)</h3>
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
      <h3>Bảng 2 — Kết quả trên UIT-VSFC Test (N = 3.166 · đánh giá duy nhất một lần)</h3>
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
function badgeHtml(res) {
  if (!res) return '<span class="badge b-neu">Chưa nạp adapter E1</span>';
  const cls = res.label_id === 2 ? 'b-pos' : (res.label_id === 0 ? 'b-neg' : 'b-neu');
  return `<span class="badge ${cls}">${res.label_name}</span>`;
}
function renderProbBars(conf) {
  if (!conf || !conf.probabilities) return '';
  const items = [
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
function renderBenchRows(rows) {
  return rows.map(r => `<tr>
    <td><strong>${r.name}</strong></td>
    <td class="num"><strong>${r.macro_f1.toFixed(2)}</strong></td>
    <td class="num">${fmtDelta(r.delta_vs_base_pp)}</td>
    <td class="num">${r.accuracy.toFixed(2)}</td>
    <td class="num">${r.weighted_f1.toFixed(2)}</td>
    <td class="num">${r.neutral_f1 !== null ? r.neutral_f1.toFixed(2) : '—'}</td>
    <td class="meta">${r.note || ''}</td>
  </tr>`).join('');
}
function selectExample(ex) {
  selectedExample = ex;
  document.getElementById('inputText').value = ex.sentence;
  const box = document.getElementById('sampleTruthBox');
  box.style.display = 'block';
  box.innerHTML = `<strong>Mẫu Validation #${ex.original_index}</strong> (${ex.badge}) · ` +
    `<strong>Nhãn thật:</strong> ${ex.true_name} · ` +
    `<em>Ghi nhận trong bước 18:</em> Base Zero-shot = ${ex.recorded_base_zero_shot_name}, E1 QLoRA = ${ex.recorded_e1_qlora_name}.<br>` +
    `<span class="meta">${ex.note}</span>`;
}

async function init() {
  const st = await (await fetch('/api/status')).json();
  document.getElementById('statusPill').textContent =
    `${st.gpu_name} · ${st.has_adapter ? 'Đã nạp Best Adapter E1' : (st.mock ? 'Chế độ Mock CPU' : 'Chỉ Base Zero-shot')}`;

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
  if (examplesData.length > 0) {
    selectExample(examplesData[0]);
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
      ['Mô hình nền', `${mi.model_id} (${mi.quantization})`],
      ['Cấu hình LoRA', `r=${mi.lora_r}, α=${mi.lora_alpha}, dropout=${mi.lora_dropout}, ${(mi.target_modules || []).length} module`],
      ['Tham số trainable', `${Number(mi.trainable_parameters).toLocaleString('vi-VN')} (${Number(mi.trainable_percent).toFixed(4)}%)`],
      ['Thời gian huấn luyện', `${Number(mi.train_wall_minutes).toFixed(2)} phút (3 epoch / 2.142 bước)`],
      ['Dung lượng adapter', mi.adapter_safetensors_mib ? `${Number(mi.adapter_safetensors_mib).toFixed(2)} MiB` : '—'],
    ];
    document.getElementById('modelInfoGrid').innerHTML = cards.map(([k, v]) =>
      `<div class="info-item"><div class="info-label">${k}</div><div class="info-val">${v}</div></div>`
    ).join('');
  }
  if (bm.validation_rows && bm.validation_rows.length) {
    document.getElementById('valCard').style.display = 'block';
    document.getElementById('benchSourceNote').innerHTML = `Nguồn dữ liệu: <code>${bm.data_source}/</code> (làm tròn 2 chữ số thập phân; chỉ hiển thị mục có tệp thật).`;
    document.getElementById('valBenchBody').innerHTML = renderBenchRows(bm.validation_rows);
  }
  if (bm.test_rows && bm.test_rows.length) {
    document.getElementById('testCard').style.display = 'block';
    document.getElementById('testBenchBody').innerHTML = renderBenchRows(bm.test_rows);
  }
  if (bm.figures && bm.figures.length) {
    document.getElementById('figuresCard').style.display = 'block';
    document.getElementById('figuresGrid').innerHTML = bm.figures.map(f =>
      `<div class="fig-card"><img src="${f.url}" alt="${f.caption}" /><div class="fig-cap">${f.caption}</div></div>`
    ).join('');
  }

  const params = new URLSearchParams(window.location.search);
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
  document.getElementById('singleMsg').textContent = 'Đang suy luận...';
  const r = await (await fetch('/api/predict', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({text})
  })).json();
  document.getElementById('singleMsg').textContent = r.changed
    ? 'E1 QLoRA đã thay đổi dự đoán so với Base Zero-shot!'
    : 'Hai mô hình cùng dự đoán một nhãn.';
  document.getElementById('singleResult').style.display = 'grid';
  document.getElementById('confFormulaNote').style.display = 'block';
  document.getElementById('baseBadge').innerHTML = badgeHtml(r.base_zero_shot);
  document.getElementById('baseProbs').innerHTML = renderProbBars(r.base_zero_shot.confidence);
  document.getElementById('baseMeta').textContent =
    `Đầu ra greedy: "${r.base_zero_shot.raw_completion}" · ${r.base_zero_shot.input_tokens} token · Thời gian: ${r.base_zero_shot.latency_ms.toFixed(2)} ms`;
  document.getElementById('qloraBadge').innerHTML = badgeHtml(r.e1_qlora);
  document.getElementById('qloraProbs').innerHTML = r.e1_qlora ? renderProbBars(r.e1_qlora.confidence) : '';
  document.getElementById('qloraMeta').textContent = r.e1_qlora
    ? `Đầu ra greedy: "${r.e1_qlora.raw_completion}" · ${r.e1_qlora.input_tokens} token · Thời gian: ${r.e1_qlora.latency_ms.toFixed(2)} ms`
    : 'Chưa tìm thấy best_adapter đã huấn luyện.';
}

async function runBatch() {
  const lines = document.getElementById('batchText').value.split(/\\r?\\n/).filter(l => l.trim());
  if (!lines.length) return;
  document.getElementById('batchMsg').textContent = `Đang xử lý ${lines.length} câu...`;
  const r = await (await fetch('/api/batch', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({texts: lines})
  })).json();
  lastBatch = r.items;
  document.getElementById('batchMsg').textContent = `Hoàn tất ${r.count} phản hồi.`;
  document.getElementById('batchSummary').innerHTML = Object.entries(r.distribution)
    .map(([k, v]) => `<span class="pill" style="margin-right:8px;">${k}: ${v}</span>`).join('');
  const tbl = document.getElementById('batchTable');
  tbl.style.display = 'table';
  tbl.querySelector('tbody').innerHTML = r.items.map(it =>
    `<tr>
      <td>${it.index}</td>
      <td>${it.sentence}</td>
      <td>${it.base_zero_shot.label_name} <span class="meta">(${it.base_zero_shot.latency_ms.toFixed(1)} ms)</span></td>
      <td>${it.e1_qlora ? `${it.e1_qlora.label_name} <span class="meta">(${it.e1_qlora.latency_ms.toFixed(1)} ms)</span>` : '—'}</td>
    </tr>`
  ).join('');
}

function exportCsv() {
  if (!lastBatch.length) return;
  const header = 'index,sentence,base_zero_shot,base_latency_ms,e1_qlora,e1_latency_ms\\n';
  const body = lastBatch.map(it =>
    `${it.index},"${it.sentence.replace(/"/g, '""')}","${it.base_zero_shot.label_name}",${it.base_zero_shot.latency_ms},"${it.e1_qlora ? it.e1_qlora.label_name : ''}",${it.e1_qlora ? it.e1_qlora.latency_ms : ''}`
  ).join('\\n');
  const blob = new Blob(['\\uFEFF' + header + body], {type: 'text/csv;charset=utf-8;'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'uit_vsfc_demo_predictions.csv';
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
            self.set_header("Content-Type", "application/json; charset=utf-8")
            self.write(json.dumps({
                "mock": engine.mock,
                "has_adapter": engine.has_adapter,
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
    parser.add_argument("--mock", action="store_true", help="Chạy chế độ kiểm thử CPU không nạp GPU.")
    args = parser.parse_args(argv)

    import tornado.ioloop

    engine = SentimentEngine(mock=args.mock, adapter_dir=args.adapter_dir)
    app = build_tornado_app(engine)
    app.listen(args.port, address=args.host)
    print(f"Vietnamese-SLM-PEFT Demo đang chạy tại http://{args.host}:{args.port} ({engine.gpu_name})", flush=True)
    tornado.ioloop.IOLoop.current().start()


if __name__ == "__main__":
    main()
