"""Bước 21.1: Sao chép các tệp tổng hợp NHỎ từ results/ sang reports/data/ kèm manifest.json có SHA-256.

Tuyệt đối KHÔNG sao chép predictions.jsonl, checkpoint hay trọng số mô hình.
Tự động lọc bỏ đường dẫn tuyệt đối, tên máy và xác minh tổng dung lượng < 5 MB.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MAX_TOTAL_BYTES = 5 * 1024 * 1024  # 5 MB
FORBIDDEN_NAMES = frozenset({"predictions.jsonl", "optimizer.pt", "scheduler.pt", "rng_state.pt"})
FORBIDDEN_SUFFIXES = frozenset({".safetensors", ".pt", ".pth", ".bin", ".ckpt", ".zip"})

ABS_PATH_RE = re.compile(r"(?:[A-Za-z]:[\\/][^\s\"']+|/(?:Users|home)/[^\s\"']+)")
SECRET_RE = re.compile(r"(?:hf_|ghp_|github_pat_|sk-)[A-Za-z0-9_-]{8,}", re.I)

SENSITIVE_KEYS = frozenset({"hostname", "computername", "machine_name", "username", "user"})


def _get_machine_tokens() -> list[str]:
    tokens = []
    for cand in (socket.gethostname(), os.environ.get("COMPUTERNAME"), os.environ.get("USERNAME"), os.environ.get("USER")):
        if cand and len(cand) >= 3:
            tokens.append(cand)
    return sorted(set(tokens), key=len, reverse=True)


def sanitize_value(value: Any, *, root_posix: str, machine_tokens: list[str]) -> Any:
    """Lọc đệ quy mọi đường dẫn tuyệt đối, tên máy, tên người dùng khỏi JSON xuất ra."""
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            if isinstance(k, str) and k.lower() in SENSITIVE_KEYS:
                continue
            cleaned[k] = sanitize_value(v, root_posix=root_posix, machine_tokens=machine_tokens)
        return cleaned
    if isinstance(value, list):
        return [sanitize_value(item, root_posix=root_posix, machine_tokens=machine_tokens) for item in value]
    if isinstance(value, str):
        if SECRET_RE.search(value):
            raise ValueError("Phát hiện chuỗi giống khóa bí mật/token trong tệp kết quả — dừng xuất dữ liệu!")
        s = value.replace("\\", "/")
        if root_posix and root_posix.lower() in s.lower():
            s = re.sub(re.escape(root_posix) + r"/?", "", s, flags=re.I)
        if ABS_PATH_RE.search(s):
            # Thay thế đường dẫn tuyệt đối còn sót bằng tên tệp cuối cùng.
            s = ABS_PATH_RE.sub(lambda m: Path(m.group(0)).name, s)
        for tok in machine_tokens:
            if tok.lower() in s.lower():
                s = re.sub(re.escape(tok), "<REDACTED>", s, flags=re.I)
        return s
    return value


def _file_sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _copy_and_sanitize(
    src: Path,
    dst: Path,
    *,
    root: Path,
    run_id: str | None,
    group: str,
    machine_tokens: list[str],
) -> dict[str, Any]:
    if not src.is_file():
        raise FileNotFoundError(f"Thiếu tệp nguồn bắt buộc: {src}")
    if src.name in FORBIDDEN_NAMES or src.suffix.lower() in FORBIDDEN_SUFFIXES:
        raise ValueError(f"Từ chối sao chép tệp cấm: {src}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    root_posix = root.resolve().as_posix()

    if src.suffix.lower() == ".json":
        raw = json.loads(src.read_text(encoding="utf-8"))
        cleaned = sanitize_value(raw, root_posix=root_posix, machine_tokens=machine_tokens)
        encoded = json.dumps(cleaned, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        dst.write_text(encoded, encoding="utf-8", newline="\n")
    else:
        text = src.read_text(encoding="utf-8")
        if SECRET_RE.search(text):
            raise ValueError(f"Phát hiện chuỗi giống token trong {src}")
        if ABS_PATH_RE.search(text):
            text = ABS_PATH_RE.sub(lambda m: Path(m.group(0)).name, text)
        dst.write_text(text, encoding="utf-8", newline="\n")

    return {
        "path": dst.relative_to(root / "reports/data").as_posix(),
        "group": group,
        "source": src.relative_to(root).as_posix(),
        "run_id": run_id,
        "size_bytes": dst.stat().st_size,
        "sha256": _file_sha256(dst),
    }


def build_e1_model_card(root: Path, out_path: Path, machine_tokens: list[str]) -> dict[str, Any]:
    """Tạo tệp thông tin tóm tắt mô hình E1 từ cấu hình và kết quả đã chạy cho hộp thông tin Demo."""
    cfg = json.loads((root / "configs/experiments/e1_uit_vsfc_qwen3b_qlora_nf4.json").read_text(encoding="utf-8"))
    paired = json.loads(
        (root / "results/e1_uit_vsfc_qwen3b_qlora_nf4/60cab487921447239cce6aff4b09d48b/paired_analysis.json").read_text(
            encoding="utf-8"
        )
    )
    sel = json.loads(
        (root / "results/e1_uit_vsfc_qwen3b_qlora_nf4/60cab487921447239cce6aff4b09d48b/selection_summary.json").read_text(
            encoding="utf-8"
        )
    )
    adapter_file = root / "adapters/e1_uit_vsfc_qwen3b_qlora_nf4/best_adapter/adapter_model.safetensors"
    adapter_bytes = adapter_file.stat().st_size if adapter_file.is_file() else 59_933_632

    lora = cfg["experiment"]["lora"]
    model = cfg["model"]
    card = {
        "model_id": model["model_id"],
        "model_revision": model["model_revision"],
        "quantization": "NF4 4-bit (double quant, compute BF16)",
        "lora_r": lora["r"],
        "lora_alpha": lora["lora_alpha"],
        "lora_dropout": lora["lora_dropout"],
        "target_modules": lora["target_modules"],
        "base_logical_parameters": 3_085_938_688,
        "trainable_parameters": lora["expected_trainable_parameters"],
        "total_logical_parameters": 3_085_938_688 + lora["expected_trainable_parameters"],
        "trainable_percent": round(100.0 * lora["expected_trainable_parameters"] / (3_085_938_688 + lora["expected_trainable_parameters"]), 6),
        "best_epoch": sel["best"]["epoch"],
        "best_global_step": sel["best"]["global_step"],
        "total_optimizer_steps": 2142,
        "train_wall_minutes": round(float(paired["train_summary"]["total_train_wall_minutes"]), 2),
        "adapter_safetensors_bytes": adapter_bytes,
        "adapter_safetensors_mib": round(adapter_bytes / 2**20, 2),
        "research_hash": sel["research_hash"],
        "gpu_hardware": "NVIDIA GeForce RTX 4050 Laptop GPU (6 GiB VRAM)",
    }
    cleaned = sanitize_value(card, root_posix=root.resolve().as_posix(), machine_tokens=machine_tokens)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return {
        "path": out_path.relative_to(root / "reports/data").as_posix(),
        "group": "e1_qlora_3b_val",
        "source": "derived:configs/experiments/e1_uit_vsfc_qwen3b_qlora_nf4.json+paired_analysis.json",
        "run_id": "60cab487921447239cce6aff4b09d48b",
        "size_bytes": out_path.stat().st_size,
        "sha256": _file_sha256(out_path),
    }


def export_all_summary_data(root: Path = ROOT) -> dict[str, Any]:
    out_root = root / "reports/data"
    out_root.mkdir(parents=True, exist_ok=True)

    # Dọn các thư mục con do script quản lý (bảo toàn adapter_checksums.json nếu đã có).
    managed_dirs = (
        "e0_zero_shot_val",
        "e0_five_shot_val",
        "e1_qlora_3b_val",
        "final_test_3b",
        "b1_phobert",
        "error_analysis",
        "peft_ablation",
        "model_scale",
        "e2_topic",
    )
    for d in managed_dirs:
        p = out_root / d
        if p.exists():
            shutil.rmtree(p)

    machine_tokens = _get_machine_tokens()
    entries: list[dict[str, Any]] = []

    def add(src_rel: str, dst_rel: str, group: str, run_id: str | None = None) -> None:
        src = root / src_rel
        if src.is_file():
            entries.append(
                _copy_and_sanitize(
                    src,
                    out_root / dst_rel,
                    root=root,
                    run_id=run_id,
                    group=group,
                    machine_tokens=machine_tokens,
                )
            )

    # 1. E0 Zero-shot & Five-shot (Validation)
    e0_z = "58c711ad890d4058846fb3fe97392a0a"
    for fn in ("metrics.json", "class_metrics.csv", "confusion_matrix.csv", "resources.json"):
        add(f"results/e0_uit_vsfc_qwen3b_zero_shot_nf4/{e0_z}/{fn}", f"e0_zero_shot_val/{fn}", "E0_zero_shot", e0_z)

    e0_f = "9f1784f2462845a6867165897dad0422"
    for fn in ("metrics.json", "class_metrics.csv", "confusion_matrix.csv", "resources.json"):
        add(f"results/e0_uit_vsfc_qwen3b_few_shot_5_nf4/{e0_f}/{fn}", f"e0_five_shot_val/{fn}", "E0_five_shot", e0_f)

    # 2. E1 QLoRA 3B (Training & Validation Candidates)
    e1_train = "aac47f9d8ec44b618158145f3c1d59f4"
    add(f"results/e1_uit_vsfc_qwen3b_qlora_nf4/{e1_train}/metrics.json", "e1_qlora_3b_val/train_metrics.json", "E1_train", e1_train)
    add(f"results/e1_uit_vsfc_qwen3b_qlora_nf4/{e1_train}/resources.json", "e1_qlora_3b_val/train_resources.json", "E1_train", e1_train)

    e1_eval = "60cab487921447239cce6aff4b09d48b"
    for fn in ("metrics.json", "selection_summary.json", "paired_analysis.json", "resources.json"):
        add(f"results/e1_uit_vsfc_qwen3b_qlora_nf4/{e1_eval}/{fn}", f"e1_qlora_3b_val/{fn}", "E1_val", e1_eval)
    for step in ("000714", "001428", "002142"):
        for fn in ("metrics.json", "class_metrics.csv", "confusion_matrix.csv", "resources.json"):
            add(
                f"results/e1_uit_vsfc_qwen3b_qlora_nf4/{e1_eval}/candidate_step_{step}/{fn}",
                f"e1_qlora_3b_val/candidate_step_{step}/{fn}",
                "E1_val",
                e1_eval,
            )

    # 3. Final Test 3B
    add("results/final_test_uit_vsfc/official_test/test_summary.json", "final_test_3b/test_summary.json", "Final_Test_3B", "official_test")
    for sub in ("base_zero_shot", "e1_qlora_best"):
        for fn in ("metrics.json", "resources.json", "class_metrics.csv", "confusion_matrix.csv"):
            add(f"results/final_test_uit_vsfc/official_test/{sub}/{fn}", f"final_test_3b/{sub}/{fn}", "Final_Test_3B", "official_test")

    # 4. B1 PhoBERT-base (3 seeds Validation + Test)
    add("results/b1_uit_vsfc_phobert_base/token_audit.json", "b1_phobert/token_audit.json", "B1_PhoBERT")
    add("results/b1_uit_vsfc_phobert_base/smoke_test_20steps.json", "b1_phobert/smoke_test_20steps.json", "B1_PhoBERT")
    add("results/b1_uit_vsfc_phobert_base/train_3seeds_summary.json", "b1_phobert/train_3seeds_summary.json", "B1_PhoBERT")
    b1_train_sum = json.loads((root / "results/b1_uit_vsfc_phobert_base/train_3seeds_summary.json").read_text(encoding="utf-8"))
    for s_info in b1_train_sum["seeds"]:
        sd, rid = s_info["seed"], s_info["run_id"]
        for fn in ("metrics.json", "class_metrics.csv", "confusion_matrix.csv", "resources.json"):
            add(f"results/b1_uit_vsfc_phobert_base/{rid}/{fn}", f"b1_phobert/val_seed_{sd}/{fn}", "B1_PhoBERT_val", rid)
    add("results/b1_uit_vsfc_phobert_base/official_test/b1_test_summary.json", "b1_phobert/official_test/b1_test_summary.json", "B1_PhoBERT_test", "official_test")
    for sd in (42, 43, 44):
        for fn in ("metrics.json", "class_metrics.csv", "confusion_matrix.csv", "resources.json"):
            add(
                f"results/b1_uit_vsfc_phobert_base/official_test/seed_{sd}/{fn}",
                f"b1_phobert/official_test/seed_{sd}/{fn}",
                "B1_PhoBERT_test",
                f"seed_{sd}",
            )

    # 5. Error Analysis (Step 18)
    ea_dir = root / "results/error_analysis"
    if ea_dir.is_dir():
        for p in sorted(ea_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in (".json", ".csv"):
                add(f"results/error_analysis/{p.name}", f"error_analysis/{p.name}", "Step18_ErrorAnalysis")

    # 6. PEFT Ablation A0-A4 (Step 19)
    add("results/peft_ablation/ablation_summary.json", "peft_ablation/ablation_summary.json", "Step19_Ablation")
    add("results/peft_ablation/a4_bf16_feasibility.json", "peft_ablation/a4_bf16_feasibility.json", "Step19_Ablation")
    ablation_map = {
        "a0": "a0_uit_vsfc_qwen3b_qlora_nf4_repro",
        "a1": "a1_uit_vsfc_qwen3b_qlora_nf4_r4",
        "a2": "a2_uit_vsfc_qwen3b_qlora_nf4_r16",
        "a3": "a3_uit_vsfc_qwen3b_qlora_nf4_attn_only",
    }
    for key, exp_id in ablation_map.items():
        add(f"results/peft_ablation/smoke_{key}.json", f"peft_ablation/smoke_{key}.json", "Step19_Ablation")
        em_p = root / "adapters" / exp_id / "eval_manifest.json"
        if em_p.is_file():
            em = json.loads(em_p.read_text(encoding="utf-8"))
            rid = em["eval_run_id"]
            rdir = em["results_dir"]
            for fn in ("metrics.json", "class_metrics.csv", "confusion_matrix.csv", "resources.json"):
                add(f"{rdir}/{fn}", f"peft_ablation/{key}/{fn}", f"Step19_{key.upper()}", rid)

    # 7. Model Scale Study (Step 20: 0.5B, 1.5B, 3B)
    add("results/model_scale/model_scale_summary.json", "model_scale/model_scale_summary.json", "Step20_ModelScale")
    for scale_key in ("1_5b", "0_5b"):
        s_dir = root / "results/model_scale" / scale_key
        if not s_dir.is_dir():
            continue
        add(f"results/model_scale/{scale_key}/smoke_{scale_key}.json", f"model_scale/{scale_key}/smoke_{scale_key}.json", f"Step20_{scale_key}")
        for man_name in ("zero_shot_val_manifest.json", "candidate_eval_manifest.json"):
            add(f"results/model_scale/{scale_key}/{man_name}", f"model_scale/{scale_key}/{man_name}", f"Step20_{scale_key}")
        zs_man_p = s_dir / "zero_shot_val_manifest.json"
        if zs_man_p.is_file():
            zm = json.loads(zs_man_p.read_text(encoding="utf-8"))
            for fn in ("metrics.json", "class_metrics.csv", "confusion_matrix.csv", "resources.json"):
                add(f"{zm['results_dir']}/{fn}", f"model_scale/{scale_key}/val_zero_shot/{fn}", f"Step20_{scale_key}_val_zs", zm["run_id"])
        ce_man_p = s_dir / "candidate_eval_manifest.json"
        if ce_man_p.is_file():
            cm = json.loads(ce_man_p.read_text(encoding="utf-8"))
            for fn in ("metrics.json", "selection_summary.json", "resources.json"):
                add(f"{cm['results_dir']}/{fn}", f"model_scale/{scale_key}/val_qlora/{fn}", f"Step20_{scale_key}_val_qlora", cm["eval_run_id"])
            best_step = int(cm["best_global_step"])
            for fn in ("metrics.json", "class_metrics.csv", "confusion_matrix.csv", "resources.json"):
                add(
                    f"{cm['results_dir']}/candidate_step_{best_step:06d}/{fn}",
                    f"model_scale/{scale_key}/val_qlora/best_candidate/{fn}",
                    f"Step20_{scale_key}_val_qlora",
                    cm["eval_run_id"],
                )
        add(
            f"results/model_scale/{scale_key}/official_test/test_summary.json",
            f"model_scale/{scale_key}/official_test/test_summary.json",
            f"Step20_{scale_key}_test",
            "official_test",
        )
        for sub in ("base_zero_shot", "qlora_best"):
            for fn in ("metrics.json", "class_metrics.csv", "confusion_matrix.csv", "resources.json"):
                add(
                    f"results/model_scale/{scale_key}/official_test/{sub}/{fn}",
                    f"model_scale/{scale_key}/official_test/{sub}/{fn}",
                    f"Step20_{scale_key}_test",
                    "official_test",
                )

    # 8. E2 Topic 4-class QLoRA (Validation & Official Test)
    e2_root = root / "results/e2_topic"
    if e2_root.is_dir():
        add("results/e2_topic/e2_topic_summary.json", "e2_topic/e2_topic_summary.json", "E2_Topic")
        add("results/e2_topic/smoke_e2_topic.json", "e2_topic/smoke_e2_topic.json", "E2_Topic")
        e2_zs_p = e2_root / "zero_shot_val_manifest.json"
        if e2_zs_p.is_file():
            zm = json.loads(e2_zs_p.read_text(encoding="utf-8"))
            for fn in ("metrics.json", "class_metrics.csv", "confusion_matrix.csv", "resources.json"):
                add(f"{zm['results_dir']}/{fn}", f"e2_topic/val_zero_shot/{fn}", "E2_Topic_val_zs", zm["run_id"])
        e2_ce_p = e2_root / "candidate_eval_manifest.json"
        if e2_ce_p.is_file():
            cm = json.loads(e2_ce_p.read_text(encoding="utf-8"))
            best_step = int(cm["best_global_step"])
            add(f"{cm['results_dir']}/selection_summary.json", "e2_topic/val_qlora/selection_summary.json", "E2_Topic_val_qlora", cm["eval_run_id"])
            for fn in ("metrics.json", "class_metrics.csv", "confusion_matrix.csv", "resources.json"):
                add(
                    f"{cm['results_dir']}/candidate_step_{best_step:06d}/{fn}",
                    f"e2_topic/val_qlora/{fn}",
                    "E2_Topic_val_qlora",
                    cm["eval_run_id"],
                )
        add("results/e2_topic/official_test/test_summary.json", "e2_topic/official_test/test_summary.json", "E2_Topic_test", "official_test")
        for sub in ("base_zero_shot", "qlora_best"):
            for fn in ("metrics.json", "class_metrics.csv", "confusion_matrix.csv", "resources.json"):
                add(f"results/e2_topic/official_test/{sub}/{fn}", f"e2_topic/official_test/{sub}/{fn}", "E2_Topic_test", "official_test")

    # 9. E1 Model Card (for Demo info box on clean clone)
    entries.append(build_e1_model_card(root, out_root / "e1_model_card.json", machine_tokens))

    entries.sort(key=lambda e: e["path"])
    total_bytes = sum(e["size_bytes"] for e in entries)
    if total_bytes >= MAX_TOTAL_BYTES:
        raise RuntimeError(f"Tổng dung lượng reports/data ({total_bytes} B) vượt giới hạn 5 MB!")

    manifest = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "file_count": len(entries),
        "total_bytes": total_bytes,
        "total_kib": round(total_bytes / 1024.0, 2),
        "max_allowed_bytes": MAX_TOTAL_BYTES,
        "files": entries,
    }
    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return {
        "manifest": manifest_path.relative_to(root).as_posix(),
        "file_count": len(entries),
        "total_bytes": total_bytes,
        "total_kib": round(total_bytes / 1024.0, 2),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    out = export_all_summary_data(args.root.resolve())
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
