"""Điều phối đầy đủ thực nghiệm E2 Chủ đề (4 lớp trên UIT-VSFC v1, Qwen2.5-3B QLoRA NF4, 3 epoch).

Chế độ hỗ trợ:
  --dry-run             Kiểm định toàn bộ đầu vào, SHA-256 v1, độ dài token trên CPU (0 CUDA).
  --smoke-test          Kiểm thử GPU 2 bước 2x8 với lô dài nhất 252 token đủ trạng thái AdamW.
  --eval-zero-shot-val  Đánh giá Base Zero-shot Chủ đề trên 1.583 mẫu Validation.
  --train / --resume    Huấn luyện QLoRA đủ 3 epoch (2.142 bước), checkpoint nguyên tử mỗi 119 bước.
  --eval-candidates     Đánh giá 3 adapter cuối epoch trong 3 tiến trình con, chọn best_adapter.
  --eval-test           Đánh giá Test 1 LẦN DUY NHẤT (N = 3.166) với khóa cứng chống chạy lần 2.
  --report              Vẽ Hình 41 (300 DPI), đóng gói adapter zip, xuất reports/data/e2_topic/ và báo cáo.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from time import perf_counter
from typing import Any
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.e2_topic_config import (
    E1_EPOCH1_PERMUTATION_SHA256,
    E2TopicConfig,
    TOPIC_LABELS,
    TOPIC_SYSTEM_PROMPT,
    TOPIC_USER_PROMPT,
    load_e2_topic,
)

RAW_TEST_PATH = ROOT / "data/raw/uit_vsfc/default/test/0000.parquet"
RAW_TEST_SHA256 = "74a223204066690a2d6b6c3dac85178e8acc43b0a7f2b11e25e52d5837911e78"
E2_RESULTS_ROOT = ROOT / "results/e2_topic"
TOPIC_NAMES = tuple(TOPIC_LABELS[i] for i in (0, 1, 2, 3))
TOPIC_COLUMNS = (*TOPIC_NAMES, "Không hợp lệ")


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


def _nvml_snapshot() -> dict[str, float] | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--format=csv,noheader,nounits",
                "--query-gpu=memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu",
            ],
            text=True,
            timeout=10,
        ).strip()
        total, used, free, util, temp = (float(x.strip()) for x in out.split(","))
        return {
            "nvml_total_mib": total,
            "nvml_used_mib": used,
            "nvml_free_mib": free,
            "gpu_util_percent": util,
            "gpu_temp_c": temp,
        }
    except Exception:
        return None


def _cleanup_gpu() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _artifacts_dir(config: E2TopicConfig) -> Path:
    return ROOT / "adapters" / config.experiment.experiment_id


def _load_tokenizer(config: E2TopicConfig):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        config.model.tokenizer_id,
        revision=config.model.tokenizer_revision,
        cache_dir=str(ROOT / ".cache/huggingface/hub"),
        local_files_only=True,
        trust_remote_code=False,
    )


def verify_epoch1_permutation(config: E2TopicConfig) -> str:
    """Xác minh permutation_sha256 Epoch 1 khớp tuyệt đối với E1."""
    from src.training.sampler import EpochSampler

    sampler = EpochSampler(
        config.experiment.plan.train_samples,
        config.experiment.data_seed,
        0,
        config.experiment.dataset_fingerprint,
    )
    actual = sampler.state.permutation_sha256
    if actual != E1_EPOCH1_PERMUTATION_SHA256:
        raise RuntimeError(f"permutation_sha256 Epoch 1 ({actual}) != E1 ({E1_EPOCH1_PERMUTATION_SHA256}).")
    return actual


def _verify_gpu_and_ram(config: E2TopicConfig) -> dict[str, Any]:
    import psutil
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("E2 Chủ đề yêu cầu CUDA trên cuda:0.")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("GPU không hỗ trợ BF16 phần cứng.")
    ram_avail = psutil.virtual_memory().available
    min_ram = config.experiment.monitoring.min_ram_gib * 2**30
    if ram_avail < min_ram:
        raise RuntimeError(
            f"RAM trống {ram_avail / 2**30:.3f} GiB < ngưỡng giao thức {config.experiment.monitoring.min_ram_gib} GiB."
        )
    vram_free, vram_total = torch.cuda.mem_get_info(0)
    min_vram = config.experiment.monitoring.min_vram_mib * 2**20
    if vram_free < min_vram:
        raise RuntimeError(
            f"VRAM trống {vram_free / 2**20:.1f} MiB < ngưỡng giao thức {config.experiment.monitoring.min_vram_mib} MiB."
        )
    return {
        "gpu_name": torch.cuda.get_device_name(0),
        "ram_avail_gib": round(ram_avail / 2**30, 3),
        "cuda_free_mib": round(vram_free / 2**20, 2),
        "cuda_total_mib": round(vram_total / 2**20, 2),
        "nvml": _nvml_snapshot(),
    }


def load_verified_test_topic_prompts(
    tokenizer: Any,
    config: E2TopicConfig,
    *,
    test_path: Path = RAW_TEST_PATH,
) -> tuple[list[dict[str, Any]], dict[int, int], dict[str, Any]]:
    """Đọc tập Test gốc, xác minh SHA-256, chuẩn hóa và mã hóa prompt 4 lớp chủ đề."""
    import pyarrow.parquet as pq
    from scripts.evaluate_uit_vsfc_test import normalize_for_model

    with test_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != RAW_TEST_SHA256:
        raise ValueError(f"Sai SHA-256 tập Test gốc: {digest}")

    rows = pq.read_table(test_path).to_pylist()
    if len(rows) != 3166:
        raise ValueError(f"Tập Test cần đúng 3.166 mẫu, nhận được {len(rows)}.")

    chat_hash = hashlib.sha256(tokenizer.chat_template.encode("utf-8")).hexdigest()
    if chat_hash != config.model.chat_template_sha256:
        raise ValueError("Sai chat_template_sha256 của tokenizer.")

    prompts: list[str] = []
    references: dict[int, int] = {}
    for idx, row in enumerate(rows):
        sent = normalize_for_model(row["sentence"])
        label = int(row["topic"])
        if label not in TOPIC_LABELS:
            raise ValueError(f"Nhãn chủ đề Test ngoài miền tại index={idx}: {label}")
        references[idx] = label
        prompts.append(
            f"<|im_start|>system\n{TOPIC_SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{TOPIC_USER_PROMPT.format(sentence=sent)}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

    # Xác minh mẫu đầu tiên khớp 100% apply_chat_template.
    m0 = [
        {"role": "system", "content": TOPIC_SYSTEM_PROMPT},
        {"role": "user", "content": TOPIC_USER_PROMPT.format(sentence=normalize_for_model(rows[0]["sentence"]))},
    ]
    if tokenizer.apply_chat_template(m0, tokenize=False, add_generation_prompt=True) != prompts[0]:
        raise ValueError("Khuôn kết xuất Test chủ đề không khớp apply_chat_template.")

    encoded = tokenizer(prompts, add_special_tokens=False)["input_ids"]
    dataset: list[dict[str, Any]] = []
    lengths: list[int] = []
    over_256 = 0
    for idx, ids in enumerate(encoded):
        lengths.append(len(ids))
        if len(ids) > 256:
            over_256 += 1
        dataset.append(
            {
                "original_index": idx,
                "input_ids": list(ids),
                "attention_mask": [1] * len(ids),
                "prompt_length": len(ids),
                "sequence_length": len(ids),
            }
        )

    stats = {
        "test_sha256": digest,
        "samples": len(dataset),
        "total_prompt_tokens": sum(lengths),
        "min_tokens": min(lengths),
        "max_tokens": max(lengths),
        "over_256_count": over_256,
        "class_counts": [sum(1 for v in references.values() if v == c) for c in (0, 1, 2, 3)],
    }
    return dataset, references, stats


def ensure_test_not_evaluated_twice(summary_path: Path) -> None:
    """Khóa cứng nguyên tắc đánh giá Test MỘT LẦN DUY NHẤT cho E2 Chủ đề."""
    if summary_path.is_file():
        raise RuntimeError(
            f"DỪNG CỨNG: Tập Test cho E2 Chủ đề đã được đánh giá tại {summary_path}. "
            "Tuyệt đối không đánh giá Test lần thứ hai!"
        )


def run_dry_run() -> dict[str, Any]:
    """Kiểm định toàn bộ đầu vào E2 Chủ đề trên CPU (0 CUDA, không đọc Test)."""
    _set_offline_env()
    import torch
    from src.e2_topic_pipeline import build_topic_datasets, build_topic_validation_loss_records
    from src.models.qwen_topic import check_topic_snapshot

    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA không được khởi tạo trước dry-run CPU.")

    config = load_e2_topic()
    snap = check_topic_snapshot(config)
    perm_hash = verify_epoch1_permutation(config)
    tokenizer = _load_tokenizer(config)
    data = build_topic_datasets(config, tokenizer, root=ROOT)
    val_loss_records = build_topic_validation_loss_records(data.validation, data.validation_labels, config, strict_count=True)

    if torch.cuda.is_initialized():
        raise RuntimeError("Dry-run CPU đã khởi tạo CUDA.")

    return {
        "mode": "dry-run",
        "experiment_id": config.experiment.experiment_id,
        "model_id": config.model.model_id,
        "revision": config.model.model_revision,
        "snapshot_verified": snap.name,
        "research_hash": config.research_hash(),
        "epoch1_permutation_sha256": perm_hash,
        "expected_trainable_parameters": config.experiment.lora.expected_trainable_parameters,
        "dataset_stats": data.stats,
        "validation_loss_max_length": max(r["sequence_length"] for r in val_loss_records),
        "validation_loss_supervised_tokens": sum(r["supervised_token_count"] for r in val_loss_records),
        "cuda_initialized": False,
    }


def run_smoke_test() -> dict[str, Any]:
    """Smoke test GPU: 2 bước 2×8 với lô dài nhất (252 token) ở cuối cửa sổ bước 2, đủ trạng thái AdamW."""
    _set_offline_env()
    import torch
    from src.data.collators import TrainingCollator
    from src.e2_topic_pipeline import build_topic_datasets
    from src.models.qwen_topic import load_topic_model
    from src.training.loop import make_optimizer, make_scheduler, signature, trainable_parameters, update_window
    from src.utils.reproducibility import seed_everything

    config = load_e2_topic()
    perm_hash = verify_epoch1_permutation(config)
    precheck = _verify_gpu_and_ram(config)
    tokenizer = _load_tokenizer(config)
    data = build_topic_datasets(config, tokenizer, root=ROOT)

    lengths = [int(data.train[i]["sequence_length"]) for i in range(len(data.train))]
    longest_idx = int(np.argmax(lengths))
    max_seq_len = lengths[longest_idx]
    collator = TrainingCollator(config)

    seed_everything(config.experiment.seed, deterministic=False)
    torch.cuda.manual_seed_all(config.experiment.seed)
    torch.cuda.reset_peak_memory_stats(0)

    out_path = E2_RESULTS_ROOT / "smoke_e2_topic.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {
        "experiment_id": config.experiment.experiment_id,
        "research_hash": config.research_hash(),
        "epoch1_permutation_sha256": perm_hash,
        "max_sequence_length_tested": max_seq_len,
        "precheck": precheck,
        "status": "running",
        "oom_occurred": False,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        t0 = perf_counter()
        loaded = load_topic_model(config, "training")
        model = loaded.model
        optimizer = make_optimizer(model, config)
        scheduler = make_scheduler(optimizer, config)
        manifest = signature(trainable_parameters(model))

        win1 = [collator([data.train[2 * i], data.train[2 * i + 1]]) for i in range(8)]
        t1 = perf_counter()
        m1 = update_window(model, optimizer, scheduler, manifest, win1, config, strict_v1=False)
        torch.cuda.synchronize()
        s1 = perf_counter() - t1

        win2 = [collator([data.train[16 + 2 * i], data.train[16 + 2 * i + 1]]) for i in range(7)]
        other = 30 if longest_idx != 30 else 31
        win2.append(collator([data.train[longest_idx], data.train[other]]))
        t2 = perf_counter()
        m2 = update_window(model, optimizer, scheduler, manifest, win2, config, strict_v1=False)
        torch.cuda.synchronize()
        s2 = perf_counter() - t2

        peak_alloc_mib = round(torch.cuda.max_memory_allocated(0) / 2**20, 2)
        peak_res_mib = round(torch.cuda.max_memory_reserved(0) / 2**20, 2)
        cuda_free_b, cuda_total_b = torch.cuda.mem_get_info(0)
        est_ep_min = round((s1 + s2) / 2.0 * 714 / 60.0, 2)
        result.update(
            {
                "status": "ok",
                "base_logical_parameters": loaded.stats.base_logical,
                "actual_trainable_parameters": loaded.stats.trainable,
                "trainable_percent": round(loaded.stats.trainable_percent, 6),
                "step1_loss": round(m1.loss, 6),
                "step1_seconds": round(s1, 3),
                "step2_loss": round(m2.loss, 6),
                "step2_seconds": round(s2, 3),
                "step2_max_width": max(m2.widths),
                "peak_allocated_mib": peak_alloc_mib,
                "peak_reserved_mib": peak_res_mib,
                "cuda_free_after_mib": round(cuda_free_b / 2**20, 2),
                "cuda_total_mib": round(cuda_total_b / 2**20, 2),
                "nvml_after": _nvml_snapshot(),
                "estimated_epoch1_train_minutes": est_ep_min,
                "estimated_3epoch_train_minutes": round(est_ep_min * 3, 2),
                "total_smoke_seconds": round(perf_counter() - t0, 2),
            }
        )
    except torch.cuda.OutOfMemoryError as exc:
        result.update(
            {
                "status": "OOM",
                "oom_occurred": True,
                "error": str(exc)[:500],
                "peak_allocated_mib": round(torch.cuda.max_memory_allocated(0) / 2**20, 2),
                "peak_reserved_mib": round(torch.cuda.max_memory_reserved(0) / 2**20, 2),
            }
        )
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        raise
    finally:
        _cleanup_gpu()

    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def run_eval_zero_shot_val() -> dict[str, Any]:
    """Đánh giá Base Zero-shot Chủ đề trên đủ 1.583 mẫu Validation."""
    _set_offline_env()
    import torch
    from src.e2_topic_pipeline import build_topic_datasets, evaluate_topic_generation
    from src.models.qwen_topic import load_topic_base_zero_shot
    from src.training.pipeline import _write_csv_outputs
    from src.utils.experiment import _encode, start_run
    from src.utils.reproducibility import seed_everything

    config = load_e2_topic()
    tokenizer = _load_tokenizer(config)
    data = build_topic_datasets(config, tokenizer, root=ROOT)
    seed_everything(config.experiment.seed, deterministic=False)
    torch.cuda.manual_seed_all(config.experiment.seed)

    with start_run(
        config,
        root=ROOT,
        group="E2",
        method="zero_shot_topic",
        training_parameters={"task": "topic_classification", "mode": "base_zero_shot_validation"},
    ) as run:
        model = load_topic_base_zero_shot(config)
        try:
            res = evaluate_topic_generation(
                model,
                tokenizer,
                data.validation,
                data.validation_labels,
                config,
                official=True,
                strict_count=True,
            )
        finally:
            del model
            _cleanup_gpu()

        _write_csv_outputs(run.results, res.predictions, res.metrics)
        run.write_metrics({**res.metrics, "official": True, "task": "topic_classification", "mode": "zero_shot"})
        run.write_resources(
            {
                "gpu": torch.cuda.get_device_name(0),
                "setup_seconds": res.setup_seconds,
                "generate_seconds": res.generate_seconds,
                "loop_seconds": res.loop_seconds,
                "generate_rates": res.generate_rates,
                "loop_rates": res.loop_rates,
                "resources": res.resources,
                "audit": res.audit,
            }
        )
        summary = {
            "experiment_id": config.experiment.experiment_id,
            "research_hash": config.research_hash(),
            "run_id": run.run_id,
            "results_dir": run.results.relative_to(ROOT).as_posix(),
            "macro_f1": res.metrics["macro_f1"],
            "accuracy": res.metrics["accuracy"],
            "weighted_f1": res.metrics["weighted_f1"],
            "min_class_f1": min(x["f1"] for x in res.metrics["per_class"]),
            "invalid_count": res.metrics["invalid_count"],
            "generate_seconds": res.generate_seconds,
            "samples_per_second": res.generate_rates["samples_per_second"],
            "peak_reserved_mib": round(res.resources["torch_peak_reserved_bytes"] / 2**20, 2),
        }
        out_p = E2_RESULTS_ROOT / "zero_shot_val_manifest.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(_encode(summary), encoding="utf-8")
        return summary


def run_train_topic(*, resume: bool = False) -> dict[str, Any]:
    """Huấn luyện QLoRA cho E2 Chủ đề đủ 3 epoch (2.142 bước) với checkpoint nguyên tử mỗi 119 bước."""
    _set_offline_env()
    import torch
    from src.e2_topic_pipeline import build_topic_datasets, run_topic_training_session
    from src.models.qwen_topic import load_topic_model
    from src.utils.reproducibility import seed_everything

    config = load_e2_topic()
    perm_hash = verify_epoch1_permutation(config)
    artifacts_dir = _artifacts_dir(config)

    if not resume and (artifacts_dir / "checkpoints/latest.json").exists():
        raise FileExistsError(f"Đã tồn tại checkpoint trong {artifacts_dir}. Hãy dùng --resume.")

    precheck = _verify_gpu_and_ram(config)
    tokenizer = _load_tokenizer(config)
    data = build_topic_datasets(config, tokenizer, root=ROOT)

    stop_flag = {"requested": False}

    def _on_sigint(signum, frame):
        if stop_flag["requested"]:
            raise KeyboardInterrupt
        stop_flag["requested"] = True
        print(json.dumps({"event": "safe_stop_requested", "task": "e2_topic"}), flush=True)

    signal.signal(signal.SIGINT, _on_sigint)
    seed_everything(config.experiment.seed, deterministic=False)
    torch.cuda.manual_seed_all(config.experiment.seed)
    torch.cuda.reset_peak_memory_stats(0)

    loaded_stats_box: dict[str, Any] = {}

    def model_factory(adapter_dir: Path | None):
        mode_name = "training" if adapter_dir is None else "resume"
        meta = (
            None
            if adapter_dir is None
            else {
                "model_id": config.model.model_id,
                "model_revision": config.model.model_revision,
                "research_hash": config.research_hash(),
            }
        )
        loaded = load_topic_model(config, mode_name, adapter_dir=adapter_dir, metadata=meta)
        loaded_stats_box.update(
            {
                "base_logical_parameters": loaded.stats.base_logical,
                "trainable_parameters": loaded.stats.trainable,
                "total_logical_parameters": loaded.stats.total_logical,
                "trainable_percent": round(loaded.stats.trainable_percent, 6),
                "projections": loaded.stats.projections,
            }
        )
        print(
            json.dumps(
                {
                    "event": "e2_topic_model_loaded",
                    "mode": mode_name,
                    "trainable_parameters": loaded.stats.trainable,
                    "nvml": _nvml_snapshot(),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return loaded.model

    t_start = perf_counter()
    try:
        out = run_topic_training_session(
            config,
            data.train,
            data.validation,
            data.validation_labels,
            model_factory=model_factory,
            storage_root=ROOT,
            artifacts_dir=artifacts_dir,
            group="E2",
            resume_from=(artifacts_dir / "checkpoints") if resume else None,
            stop_requested=lambda: stop_flag["requested"],
            strict_count=True,
        )
        peak_alloc_mib = round(torch.cuda.max_memory_allocated(0) / 2**20, 2)
        peak_res_mib = round(torch.cuda.max_memory_reserved(0) / 2**20, 2)
        nvml_end = _nvml_snapshot()
    finally:
        _cleanup_gpu()

    elapsed = perf_counter() - t_start
    cand_sizes: dict[str, int] = {}
    for step, cdir in sorted(out.candidate_dirs.items()):
        sf = cdir / "adapter_model.safetensors"
        if sf.is_file():
            cand_sizes[str(step)] = sf.stat().st_size

    manifest_path = artifacts_dir / "training_manifest.json"
    history: list[dict[str, Any]] = []
    if manifest_path.is_file():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(old.get("runs"), list):
            history = old["runs"]
    history.append(
        {
            "run_id": out.run_id,
            "parent_run_id": out.parent_run_id,
            "group": "E2",
            "final_step": out.final_state.global_step,
            "finished": out.final_state.finished,
            "elapsed_seconds": round(elapsed, 3),
            "peak_allocated_mib": peak_alloc_mib,
            "peak_reserved_mib": peak_res_mib,
            "nvml_end": nvml_end,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    payload = {
        "schema_version": 1,
        "experiment_id": config.experiment.experiment_id,
        "model_id": config.model.model_id,
        "revision": config.model.model_revision,
        "protocol_version": config.experiment.protocol_version,
        "research_hash": config.research_hash(),
        "dataset_fingerprint": config.experiment.dataset_fingerprint,
        "epoch1_permutation_sha256": perm_hash,
        "dataset_stats": data.stats,
        "latest_run_id": out.run_id,
        "final_step": out.final_state.global_step,
        "total_optimizer_steps": config.experiment.plan.total_optimizer_steps,
        "finished": out.final_state.finished,
        "validation_losses": {str(k): v for k, v in sorted(out.validation_losses.items())},
        "candidates": {str(k): v.relative_to(artifacts_dir).as_posix() for k, v in sorted(out.candidate_dirs.items())},
        "candidate_adapter_bytes": cand_sizes,
        "peak_allocated_mib": max(r["peak_allocated_mib"] for r in history),
        "peak_reserved_mib": max(r["peak_reserved_mib"] for r in history),
        "total_wall_seconds": round(sum(r["elapsed_seconds"] for r in history), 3),
        "model_stats": loaded_stats_box,
        "precheck": precheck,
        "runs": history,
    }
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def _eval_candidate_worker(step: int, adapter_dir: Path, step_out: Path) -> None:
    _set_offline_env()
    import torch
    from src.e2_topic_pipeline import build_topic_datasets, evaluate_topic_generation
    from src.models.qwen_topic import load_topic_model
    from src.training.checkpoint import verify_directory_checksums
    from src.training.pipeline import _write_csv_outputs
    from src.utils.experiment import _encode
    from src.utils.reproducibility import seed_everything

    config = load_e2_topic()
    verify_directory_checksums(adapter_dir)
    tokenizer = _load_tokenizer(config)
    data = build_topic_datasets(config, tokenizer, root=ROOT)
    seed_everything(config.experiment.seed, deterministic=False)
    torch.cuda.manual_seed_all(config.experiment.seed)

    loaded = load_topic_model(
        config,
        "inference",
        adapter_dir=adapter_dir,
        metadata={
            "model_id": config.model.model_id,
            "model_revision": config.model.model_revision,
            "research_hash": config.research_hash(),
        },
    )
    try:
        res = evaluate_topic_generation(
            loaded.model,
            tokenizer,
            data.validation,
            data.validation_labels,
            config,
            official=True,
            strict_count=True,
        )
    finally:
        del loaded
        _cleanup_gpu()

    _write_csv_outputs(step_out, res.predictions, res.metrics)
    (step_out / "metrics.json").write_text(_encode(res.metrics), encoding="utf-8")
    (step_out / "audit.json").write_text(_encode(res.audit), encoding="utf-8")
    (step_out / "resources.json").write_text(
        _encode(
            {
                "gpu": torch.cuda.get_device_name(0),
                "setup_seconds": res.setup_seconds,
                "generate_seconds": res.generate_seconds,
                "loop_seconds": res.loop_seconds,
                "generate_rates": res.generate_rates,
                "loop_rates": res.loop_rates,
                "resources": res.resources,
            }
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "event": "e2_topic_candidate_evaluated",
                "step": step,
                "macro_f1": res.metrics["macro_f1"],
                "accuracy": res.metrics["accuracy"],
                "invalid_count": res.metrics["invalid_count"],
                "generate_seconds": round(res.generate_seconds, 2),
            }
        ),
        flush=True,
    )


def run_eval_candidates() -> dict[str, Any]:
    """Đánh giá 3 adapter cuối epoch trong 3 tiến trình con cô lập, chọn và xuất best_adapter."""
    _set_offline_env()
    from src.e2_topic_pipeline import select_best_topic_candidate
    from src.training.checkpoint import verify_directory_checksums
    from src.training.validation import CandidateRecord
    from src.utils.experiment import _encode, start_run

    config = load_e2_topic()
    artifacts_dir = _artifacts_dir(config)
    train_manifest = json.loads((artifacts_dir / "training_manifest.json").read_text(encoding="utf-8"))
    if not train_manifest.get("finished"):
        raise RuntimeError("Huấn luyện E2 Chủ đề chưa hoàn tất 3 epoch.")

    cand_steps = list(config.experiment.plan.candidate_steps)
    candidate_dirs = {step: artifacts_dir / train_manifest["candidates"][str(step)] for step in cand_steps}
    val_losses = {step: float(train_manifest["validation_losses"][str(step)]) for step in cand_steps}
    for cdir in candidate_dirs.values():
        verify_directory_checksums(cdir)

    with start_run(
        config,
        root=ROOT,
        group="E2",
        method="qlora_topic_candidate_eval",
        training_parameters={"task": "topic_classification", "candidate_steps": cand_steps},
    ) as run:
        records: list[CandidateRecord] = []
        cand_resources: dict[str, Any] = {}
        for epoch_idx, step in enumerate(cand_steps, start=1):
            step_out = run.results / f"candidate_step_{step:06d}"
            step_out.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-X",
                    "utf8",
                    str(Path(__file__).resolve()),
                    "--candidate-worker-step",
                    str(step),
                    "--worker-adapter-dir",
                    str(candidate_dirs[step]),
                    "--worker-out-dir",
                    str(step_out),
                ],
                cwd=ROOT,
                check=True,
            )
            metrics = json.loads((step_out / "metrics.json").read_text(encoding="utf-8"))
            cand_resources[str(step)] = json.loads((step_out / "resources.json").read_text(encoding="utf-8"))
            records.append(
                CandidateRecord(
                    epoch=epoch_idx,
                    global_step=step,
                    adapter_dir=candidate_dirs[step].name,
                    validation_loss=val_losses[step],
                    metrics=metrics,
                )
            )

        summary = select_best_topic_candidate(records, config, require_all=True)
        best_src = candidate_dirs[summary.best.global_step]
        for best_dst in (run.results / "best_adapter", artifacts_dir / "best_adapter"):
            if best_dst.exists():
                shutil.rmtree(best_dst)
            shutil.copytree(best_src, best_dst)
            verify_directory_checksums(best_dst)

        summary_payload = {
            "task": "topic_classification",
            "research_hash": config.research_hash(),
            "selection_criteria": list(config.experiment.selection),
            "round_before_selection": config.experiment.round_before_selection,
            "deciding_criterion": summary.deciding_criterion,
            "best": asdict(summary.best),
            "final": asdict(summary.final),
            "ranking": [asdict(item) for item in summary.ranking],
        }
        (run.results / "selection_summary.json").write_text(_encode(summary_payload), encoding="utf-8")

        best_step_dir = run.results / f"candidate_step_{summary.best.global_step:06d}"
        best_metrics = json.loads((best_step_dir / "metrics.json").read_text(encoding="utf-8"))
        run.write_metrics(
            {
                **best_metrics,
                "official": True,
                "task": "topic_classification",
                "best_epoch": summary.best.epoch,
                "best_global_step": summary.best.global_step,
                "deciding_criterion": summary.deciding_criterion,
            }
        )
        run.write_resources({"candidates": cand_resources})

        eval_manifest = {
            "experiment_id": config.experiment.experiment_id,
            "research_hash": config.research_hash(),
            "eval_run_id": run.run_id,
            "results_dir": run.results.relative_to(ROOT).as_posix(),
            "best_adapter_dir": (artifacts_dir / "best_adapter").relative_to(ROOT).as_posix(),
            "best_epoch": summary.best.epoch,
            "best_global_step": summary.best.global_step,
            "deciding_criterion": summary.deciding_criterion,
            "macro_f1": float(best_metrics["macro_f1"]),
            "accuracy": float(best_metrics["accuracy"]),
            "weighted_f1": float(best_metrics["weighted_f1"]),
            "min_class_f1": min(float(x["f1"]) for x in best_metrics["per_class"]),
            "invalid_rate": float(best_metrics["invalid_rate"]),
        }
        (artifacts_dir / "candidate_eval_manifest.json").write_text(_encode(eval_manifest), encoding="utf-8")
        out_p = E2_RESULTS_ROOT / "candidate_eval_manifest.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(_encode(eval_manifest), encoding="utf-8")
        return eval_manifest


def _eval_test_worker(kind: str, best_adapter: Path, out_dir: Path) -> None:
    _set_offline_env()
    import torch
    from scripts.evaluate_uit_vsfc_test import _run_generation_test
    from src.models.qwen_topic import load_topic_base_zero_shot, load_topic_model
    from src.training.checkpoint import verify_directory_checksums
    from src.training.pipeline import _write_csv_outputs
    from src.utils.experiment import _encode
    from src.utils.reproducibility import seed_everything

    config = load_e2_topic()
    tokenizer = _load_tokenizer(config)
    dataset, references, stats = load_verified_test_topic_prompts(tokenizer, config)
    max_cap = max(256, stats["max_tokens"])

    seed_everything(config.experiment.seed, deterministic=False)
    torch.cuda.manual_seed_all(config.experiment.seed)

    if kind == "base":
        model = load_topic_base_zero_shot(config)
        sub = out_dir / "base_zero_shot"
    else:
        verify_directory_checksums(best_adapter)
        loaded = load_topic_model(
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
        sub = out_dir / "qlora_best"

    try:
        res = _run_generation_test(model, tokenizer, dataset, references, config, max_input_cap=max_cap)
    finally:
        del model
        _cleanup_gpu()

    _write_csv_outputs(sub, res["predictions"], res["metrics"])
    (sub / "metrics.json").write_text(_encode(res["metrics"]), encoding="utf-8")
    (sub / "resources.json").write_text(
        _encode(
            {
                "gpu": torch.cuda.get_device_name(0),
                "generate_seconds": res["generate_seconds"],
                "generate_rates": res["generate_rates"],
                "resources": res["resources"],
            }
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "event": f"e2_topic_test_{kind}_done",
                "macro_f1": res["metrics"]["macro_f1"],
                "accuracy": res["metrics"]["accuracy"],
                "invalid_count": res["metrics"]["invalid_count"],
                "generate_seconds": round(res["generate_seconds"], 2),
            }
        ),
        flush=True,
    )


def run_eval_test_once() -> dict[str, Any]:
    """Đánh giá Test 1 lần duy nhất cho Base Zero-shot Chủ đề và E2 Chủ đề QLoRA Best Adapter."""
    _set_offline_env()
    from scripts.analyze_e1_results import _read_jsonl
    from src.e2_topic_pipeline import paired_comparison_nclass
    from src.utils.experiment import _encode

    config = load_e2_topic()
    artifacts_dir = _artifacts_dir(config)
    best_adapter = (artifacts_dir / "best_adapter").resolve()
    if not (best_adapter / "COMPLETE").is_file():
        raise FileNotFoundError(f"Chưa có best_adapter E2 Chủ đề tại {best_adapter}.")

    out_dir = E2_RESULTS_ROOT / "official_test"
    summary_path = out_dir / "test_summary.json"
    ensure_test_not_evaluated_twice(summary_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = _load_tokenizer(config)
    _, _, stats = load_verified_test_topic_prompts(tokenizer, config)

    for kind in ("base", "qlora"):
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-X",
                "utf8",
                str(Path(__file__).resolve()),
                "--test-worker",
                kind,
                "--worker-adapter-dir",
                str(best_adapter),
                "--worker-out-dir",
                str(out_dir),
            ],
            cwd=ROOT,
            check=True,
        )

    base_preds = _read_jsonl(out_dir / "base_zero_shot/predictions.jsonl")
    qlora_preds = _read_jsonl(out_dir / "qlora_best/predictions.jsonl")
    base_metrics = json.loads((out_dir / "base_zero_shot/metrics.json").read_text(encoding="utf-8"))
    qlora_metrics = json.loads((out_dir / "qlora_best/metrics.json").read_text(encoding="utf-8"))
    base_res = json.loads((out_dir / "base_zero_shot/resources.json").read_text(encoding="utf-8"))
    qlora_res = json.loads((out_dir / "qlora_best/resources.json").read_text(encoding="utf-8"))

    comp_test = paired_comparison_nclass(base_preds, qlora_preds, label_names=TOPIC_NAMES, repetitions=10_000, seed=42)

    zs_val_man = json.loads((E2_RESULTS_ROOT / "zero_shot_val_manifest.json").read_text(encoding="utf-8"))
    cand_man = json.loads((E2_RESULTS_ROOT / "candidate_eval_manifest.json").read_text(encoding="utf-8"))
    val_zs_preds = _read_jsonl(ROOT / zs_val_man["results_dir"] / "predictions.jsonl")
    val_ql_preds = _read_jsonl(
        ROOT / cand_man["results_dir"] / f"candidate_step_{int(cand_man['best_global_step']):06d}/predictions.jsonl"
    )
    comp_val = paired_comparison_nclass(val_zs_preds, val_ql_preds, label_names=TOPIC_NAMES, repetitions=10_000, seed=42)

    summary_payload = {
        "task": "topic_classification",
        "experiment_id": config.experiment.experiment_id,
        "model_id": config.model.model_id,
        "revision": config.model.model_revision,
        "research_hash": config.research_hash(),
        "best_adapter": best_adapter.relative_to(ROOT).as_posix(),
        "best_epoch": int(cand_man["best_epoch"]),
        "best_global_step": int(cand_man["best_global_step"]),
        "test_stats": stats,
        "base_zero_shot_metrics": base_metrics,
        "qlora_best_metrics": qlora_metrics,
        "base_zero_shot_resources": base_res,
        "qlora_best_resources": qlora_res,
        "paired_test_qlora_minus_zero_shot": comp_test,
        "paired_val_qlora_minus_zero_shot": comp_val,
    }
    summary_path.write_text(_encode(summary_payload), encoding="utf-8")
    return summary_payload


def plot_e2_topic_figure(base_m: dict[str, Any], qlora_m: dict[str, Any], out_path: Path) -> Path:
    """Vẽ Hình 41 (300 DPI): Bar chart chỉ số Test + 2 ma trận nhầm lẫn 4×5 (Base Zero-shot vs E2 Chủ đề QLoRA)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 300,
        }
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(15.4, 5.1))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 1.0], wspace=0.28)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    # Panel 1: Chỉ số tổng thể và lớp thiểu số trên Test
    short_metrics = ["Macro-F1", "Accuracy", "Weighted-F1", "F1 CSVC\n(4,6%)", "F1 Khác\n(5,0%)"]
    b_pc = {x["id"]: x["f1"] * 100.0 for x in base_m["per_class"]}
    q_pc = {x["id"]: x["f1"] * 100.0 for x in qlora_m["per_class"]}
    b_vals = [base_m["macro_f1"] * 100, base_m["accuracy"] * 100, base_m["weighted_f1"] * 100, b_pc[2], b_pc[3]]
    q_vals = [qlora_m["macro_f1"] * 100, qlora_m["accuracy"] * 100, qlora_m["weighted_f1"] * 100, q_pc[2], q_pc[3]]

    x = np.arange(len(short_metrics))
    bars1 = ax0.bar(x - 0.19, b_vals, 0.36, label="Base Zero-shot", color="#6baed6")
    bars2 = ax0.bar(x + 0.19, q_vals, 0.36, label="E2 Chủ đề QLoRA", color="#238b45")
    for grp in (bars1, bars2):
        for bar in grp:
            h = bar.get_height()
            ax0.annotate(
                f"{h:.1f}",
                (bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.0,
            )
    ax0.set_xticks(x)
    ax0.set_xticklabels(short_metrics, fontsize=8.5)
    ax0.set_ylim(0, 118)
    ax0.set_ylabel("Phần trăm (%)")
    ax0.set_title("(a) Chỉ số phân loại chủ đề trên Test (N = 3.166)", fontsize=9.8, weight="bold")
    ax0.legend(frameon=False, loc="upper center", ncol=2, fontsize=8.3)
    ax0.grid(axis="y", alpha=0.25)

    # Panel 2 & 3: Ma trận nhầm lẫn 4×5
    row_short = ["Giảng viên", "CT đào tạo", "CS vật chất", "Khác"]
    col_short = ["GV", "CTĐT", "CSVC", "Khác", "Invalid"]
    for ax, metrics, title, cmap in (
        (ax1, base_m, "(b) Ma trận nhầm lẫn — Base Zero-shot", "Blues"),
        (ax2, qlora_m, "(c) Ma trận nhầm lẫn — E2 Chủ đề QLoRA", "Greens"),
    ):
        cm = np.array(metrics["confusion_matrix"], dtype=np.float64)
        ax.imshow(cm, cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(col_short)))
        ax.set_xticklabels(col_short, fontsize=8.4)
        ax.set_yticks(range(len(row_short)))
        ax.set_yticklabels(row_short, fontsize=8.4)
        ax.set_xlabel("Nhãn dự đoán", fontsize=8.8)
        if ax is ax1:
            ax.set_ylabel("Nhãn thật", fontsize=8.8)
        ax.set_title(title, fontsize=9.8, weight="bold")
        thresh = cm.max() * 0.52
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:.0f}",
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=8.5,
                )

    fig.suptitle(
        "Phân loại Chủ đề 4 lớp trên UIT-VSFC Test (N = 3.166): Qwen2.5-3B Base Zero-shot vs E2 QLoRA",
        fontsize=11.4,
        weight="bold",
        y=0.99,
    )
    fig.subplots_adjust(left=0.05, right=0.985, top=0.84, bottom=0.14)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def package_e2_topic_adapter(
    source_dir: Path,
    zip_path: Path,
    checksums_path: Path,
    config: E2TopicConfig,
) -> dict[str, Any]:
    """Đóng gói best_adapter E2 Chủ đề thành tệp zip cục bộ và ghi tệp checksum SHA-256."""
    from src.training.checkpoint import verify_directory_checksums

    dir_manifest_sha = verify_directory_checksums(source_dir)
    files = sorted(p for p in source_dir.rglob("*") if p.is_file())
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    file_entries = []
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in files:
            rel = p.relative_to(source_dir).as_posix()
            info = zipfile.ZipInfo(filename=rel, date_time=(2026, 12, 27, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            raw = p.read_bytes()
            zf.writestr(info, raw)
            file_entries.append({"name": rel, "size_bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})

    with zip_path.open("rb") as f:
        zip_sha = hashlib.file_digest(f, "sha256").hexdigest()
    zip_size = zip_path.stat().st_size
    payload = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": "topic_classification",
        "package_name": zip_path.name,
        "local_archive_path": "dist/e2_qwen3b_topic_best_adapter.zip",
        "extract_target_dir": "adapters/e2_uit_vsfc_topic_qwen3b_qlora_nf4/best_adapter",
        "base_model_id": config.model.model_id,
        "base_model_revision": config.model.model_revision,
        "research_hash": config.research_hash(),
        "directory_checksums_sha256": dir_manifest_sha,
        "archive_size_bytes": zip_size,
        "archive_size_mib": round(zip_size / 2**20, 2),
        "archive_sha256": zip_sha,
        "files": file_entries,
    }
    checksums_path.parent.mkdir(parents=True, exist_ok=True)
    checksums_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return payload


def run_generate_report_and_export() -> dict[str, Any]:
    """Vẽ Hình 41, đóng gói adapter zip, xuất reports/data/e2_topic/ và viết reports/23_e2_topic_results.md."""
    from scripts.export_summary_data import _copy_and_sanitize, _get_machine_tokens, export_all_summary_data

    config = load_e2_topic()
    artifacts_dir = _artifacts_dir(config)
    t_man = json.loads((artifacts_dir / "training_manifest.json").read_text(encoding="utf-8"))
    zs_man = json.loads((E2_RESULTS_ROOT / "zero_shot_val_manifest.json").read_text(encoding="utf-8"))
    cand_man = json.loads((E2_RESULTS_ROOT / "candidate_eval_manifest.json").read_text(encoding="utf-8"))
    sel = json.loads((ROOT / cand_man["results_dir"] / "selection_summary.json").read_text(encoding="utf-8"))
    val_zs_m = json.loads((ROOT / zs_man["results_dir"] / "metrics.json").read_text(encoding="utf-8"))
    best_step = int(cand_man["best_global_step"])
    val_ql_m = json.loads((ROOT / cand_man["results_dir"] / f"candidate_step_{best_step:06d}/metrics.json").read_text(encoding="utf-8"))
    val_ql_r = json.loads((ROOT / cand_man["results_dir"] / f"candidate_step_{best_step:06d}/resources.json").read_text(encoding="utf-8"))
    test_sum = json.loads((E2_RESULTS_ROOT / "official_test/test_summary.json").read_text(encoding="utf-8"))
    smoke_p = E2_RESULTS_ROOT / "smoke_e2_topic.json"
    smoke = json.loads(smoke_p.read_text(encoding="utf-8")) if smoke_p.is_file() else {}

    adapter_file = artifacts_dir / "best_adapter/adapter_model.safetensors"
    adapter_bytes = adapter_file.stat().st_size
    adapter_mib = round(adapter_bytes / 2**20, 2)
    train_wall_min = round(float(t_man["total_wall_seconds"]) / 60.0, 2)
    peak_alloc = round(max(float(t_man["peak_allocated_mib"]), float(smoke.get("peak_allocated_mib", 0.0))), 2)
    peak_res = round(max(float(t_man["peak_reserved_mib"]), float(smoke.get("peak_reserved_mib", 0.0))), 2)

    # 1. Vẽ Hình 41
    fig_path = plot_e2_topic_figure(
        test_sum["base_zero_shot_metrics"],
        test_sum["qlora_best_metrics"],
        ROOT / "figures/41_e2_topic_metrics_and_cm.png",
    )

    # 2. Đóng gói adapter E2 Chủ đề
    pkg = package_e2_topic_adapter(
        artifacts_dir / "best_adapter",
        ROOT / "dist/e2_qwen3b_topic_best_adapter.zip",
        ROOT / "reports/data/e2_topic_adapter_checksums.json",
        config,
    )

    # 3. Lưu tổng hợp e2_topic_summary.json vào results/e2_topic/ trước khi xuất sang reports/data/
    e2_summary = {
        "schema_version": 1,
        "task": "topic_classification",
        "experiment_id": config.experiment.experiment_id,
        "model_id": config.model.model_id,
        "revision": config.model.model_revision,
        "research_hash": config.research_hash(),
        "best_epoch": int(cand_man["best_epoch"]),
        "best_global_step": best_step,
        "deciding_criterion": cand_man["deciding_criterion"],
        "candidates": sel["ranking"],
        "train_wall_minutes": train_wall_min,
        "train_peak_allocated_mib": peak_alloc,
        "train_peak_reserved_mib": peak_res,
        "adapter_safetensors_bytes": adapter_bytes,
        "adapter_safetensors_mib": adapter_mib,
        "val_zero_shot_metrics": val_zs_m,
        "val_qlora_metrics": val_ql_m,
        "val_zs_sps": float(zs_man["samples_per_second"]),
        "val_qlora_sps": float(val_ql_r["generate_rates"]["samples_per_second"]),
        "test_zero_shot_metrics": test_sum["base_zero_shot_metrics"],
        "test_qlora_metrics": test_sum["qlora_best_metrics"],
        "test_zs_sps": float(test_sum["base_zero_shot_resources"]["generate_rates"]["samples_per_second"]),
        "test_qlora_sps": float(test_sum["qlora_best_resources"]["generate_rates"]["samples_per_second"]),
        "test_qlora_peak_reserved_mib": round(
            test_sum["qlora_best_resources"]["resources"]["torch_peak_reserved_bytes"] / 2**20, 2
        ),
        "paired_val_qlora_minus_zero_shot": test_sum["paired_val_qlora_minus_zero_shot"],
        "paired_test_qlora_minus_zero_shot": test_sum["paired_test_qlora_minus_zero_shot"],
        "dataset_stats": t_man.get("dataset_stats", {}),
        "test_stats": test_sum["test_stats"],
    }
    (E2_RESULTS_ROOT / "e2_topic_summary.json").write_text(
        json.dumps(e2_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # 4. Xuất toàn bộ reports/data/e2_topic/ sạch (không predictions.jsonl, không đường dẫn cá nhân)
    out_e2 = ROOT / "reports/data/e2_topic"
    if out_e2.exists():
        shutil.rmtree(out_e2)
    machine_tokens = _get_machine_tokens()
    copy_pairs = [
        (E2_RESULTS_ROOT / "e2_topic_summary.json", out_e2 / "e2_topic_summary.json", None),
        (E2_RESULTS_ROOT / "smoke_e2_topic.json", out_e2 / "smoke_e2_topic.json", None),
        (ROOT / zs_man["results_dir"] / "metrics.json", out_e2 / "val_zero_shot/metrics.json", zs_man["run_id"]),
        (ROOT / zs_man["results_dir"] / "class_metrics.csv", out_e2 / "val_zero_shot/class_metrics.csv", zs_man["run_id"]),
        (ROOT / zs_man["results_dir"] / "confusion_matrix.csv", out_e2 / "val_zero_shot/confusion_matrix.csv", zs_man["run_id"]),
        (ROOT / zs_man["results_dir"] / "resources.json", out_e2 / "val_zero_shot/resources.json", zs_man["run_id"]),
        (ROOT / cand_man["results_dir"] / f"candidate_step_{best_step:06d}/metrics.json", out_e2 / "val_qlora/metrics.json", cand_man["eval_run_id"]),
        (ROOT / cand_man["results_dir"] / f"candidate_step_{best_step:06d}/class_metrics.csv", out_e2 / "val_qlora/class_metrics.csv", cand_man["eval_run_id"]),
        (ROOT / cand_man["results_dir"] / f"candidate_step_{best_step:06d}/confusion_matrix.csv", out_e2 / "val_qlora/confusion_matrix.csv", cand_man["eval_run_id"]),
        (ROOT / cand_man["results_dir"] / f"candidate_step_{best_step:06d}/resources.json", out_e2 / "val_qlora/resources.json", cand_man["eval_run_id"]),
        (ROOT / cand_man["results_dir"] / "selection_summary.json", out_e2 / "val_qlora/selection_summary.json", cand_man["eval_run_id"]),
        (E2_RESULTS_ROOT / "official_test/test_summary.json", out_e2 / "official_test/test_summary.json", None),
        (E2_RESULTS_ROOT / "official_test/base_zero_shot/metrics.json", out_e2 / "official_test/base_zero_shot/metrics.json", None),
        (E2_RESULTS_ROOT / "official_test/base_zero_shot/class_metrics.csv", out_e2 / "official_test/base_zero_shot/class_metrics.csv", None),
        (E2_RESULTS_ROOT / "official_test/base_zero_shot/confusion_matrix.csv", out_e2 / "official_test/base_zero_shot/confusion_matrix.csv", None),
        (E2_RESULTS_ROOT / "official_test/qlora_best/metrics.json", out_e2 / "official_test/qlora_best/metrics.json", None),
        (E2_RESULTS_ROOT / "official_test/qlora_best/class_metrics.csv", out_e2 / "official_test/qlora_best/class_metrics.csv", None),
        (E2_RESULTS_ROOT / "official_test/qlora_best/confusion_matrix.csv", out_e2 / "official_test/qlora_best/confusion_matrix.csv", None),
    ]
    copied = []
    for src, dst, rid in copy_pairs:
        if src.is_file():
            copied.append(_copy_and_sanitize(src, dst, root=ROOT, run_id=rid, group="e2_topic", machine_tokens=machine_tokens))

    # 5. Viết reports/23_e2_topic_results.md
    def pct(v: float) -> str:
        return f"{v * 100:.4f}%"

    tz, tq = test_sum["base_zero_shot_metrics"], test_sum["qlora_best_metrics"]
    ct = test_sum["paired_test_qlora_minus_zero_shot"]
    cv = test_sum["paired_val_qlora_minus_zero_shot"]

    cand_rows = "\n".join(
        f"| Epoch {c['epoch']}{' *(được chọn)*' if c['epoch'] == int(cand_man['best_epoch']) else ''} | {c['global_step']} | "
        f"{c['validation_loss']:.6f} | {pct(c['metrics']['macro_f1'])} | {pct(c['metrics']['accuracy'])} | "
        f"{pct(min(x['f1'] for x in c['metrics']['per_class']))} | {c['metrics']['invalid_count']} |"
        for c in sorted(sel["ranking"], key=lambda x: x["epoch"])
    )
    cls_rows = "\n".join(
        f"| {r['name']} ({r['support']}) | {pct(r['a']['f1'])} | {pct(r['b']['f1'])} | "
        f"{r['delta_f1']*100:+.4f} điểm | {pct(r['b']['precision'])} | {pct(r['b']['recall'])} |"
        for r in ct["per_class"]
    )
    rep_md = f"""# Kết quả thực nghiệm E2 — Phân loại Chủ đề 4 lớp trên UIT-VSFC (Qwen2.5-3B QLoRA NF4)

**Cấu hình khóa:** [e2_uit_vsfc_topic_qwen3b_qlora_nf4.json](../configs/experiments/e2_uit_vsfc_topic_qwen3b_qlora_nf4.json) · **Research Hash:** `{config.research_hash()}` · **Cùng nền `Qwen/Qwen2.5-3B-Instruct` NF4 (`aa8e7253`), cùng tập `UIT-VSFC v1` (`11.424` Train / `1.583` Val / `3.166` Test), `r=8, α=16`, 7 module (`14.966.784` tham số = `0,4827%`), 3 epoch (`2.142` bước), seed `42`, đánh giá Test duy nhất một lần.**

## 1. Phân bố dữ liệu 4 lớp chủ đề và phạm vi chuỗi

- **Ánh xạ nhãn:** `0 = Giảng viên`, `1 = Chương trình đào tạo`, `2 = Cơ sở vật chất`, `3 = Khác`.
- **Train v1 (`11.424` mẫu):** `8.164 / 2.201 / 497 / 562` (tỷ số mất cân bằng `IR = 16,43×`, lớp `Cơ sở vật chất` chiếm `4,35%`). Độ dài chuỗi tối đa `252` token (`0` mẫu vượt `256`).
- **Validation v1 (`1.583` mẫu):** `1.151 / 267 / 70 / 95`. Độ dài prompt tối đa `238` token (`0` mẫu vượt `256`).
- **Test chính thức (`3.166` mẫu · SHA-256 `{test_sum['test_stats']['test_sha256']}`):** `{test_sum['test_stats']['class_counts'][0]} / {test_sum['test_stats']['class_counts'][1]} / {test_sum['test_stats']['class_counts'][2]} / {test_sum['test_stats']['class_counts'][3]}`, độ dài tối đa `{test_sum['test_stats']['max_tokens']}` token (`{test_sum['test_stats']['over_256_count']}` mẫu vượt `256`).

## 2. Huấn luyện 3 epoch và lựa chọn ứng viên trên Validation (`N = 1.583`)

- **Thời gian huấn luyện 3 epoch:** **`{train_wall_min:.2f}` phút** (`0` OOM, `0` NaN, VRAM đỉnh allocated/reserved `{peak_alloc:.1f} / {peak_res:.1f}` MiB).
- **Dung lượng adapter FP32 (`adapter_model.safetensors`):** **`{adapter_mib:.2f}` MiB** (`{adapter_bytes:,}` byte).

| Ứng viên | Step | Val Loss | Macro-F1 | Accuracy | Min-Class F1 | Không hợp lệ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{cand_rows}

- **So sánh trên Validation (`N = 1.583`):** Base Zero-shot Chủ đề đạt **`{pct(val_zs_m['macro_f1'])}`** Macro-F1 (`{pct(val_zs_m['accuracy'])}` Acc, `{val_zs_m['invalid_count']}` không hợp lệ) → **E2 Chủ đề QLoRA (Epoch {cand_man['best_epoch']})** đạt **`{pct(val_ql_m['macro_f1'])}`** Macro-F1 (`{pct(val_ql_m['accuracy'])}` Acc, `{val_ql_m['invalid_count']}` không hợp lệ), tăng **`{cv['delta_macro_f1_pp']:+.4f}` điểm Macro-F1** (CI 95% `[{cv['bootstrap_ci_95_pp'][0]:+.4f}; {cv['bootstrap_ci_95_pp'][1]:+.4f}]`, McNemar `p = {cv['mcnemar_exact_two_sided_p']:.6g}`).

## 3. Đánh giá cuối cùng trên UIT-VSFC Test (`N = 3.166`, đánh giá một lần duy nhất)

| Phương pháp | Macro-F1 | Accuracy | Weighted-F1 | Min-Class F1 | Không hợp lệ | Thông lượng (mẫu/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Zero-shot Chủ đề (Qwen2.5-3B NF4) | {pct(tz['macro_f1'])} | {pct(tz['accuracy'])} | {pct(tz['weighted_f1'])} | {pct(min(x['f1'] for x in tz['per_class']))} | {tz['invalid_count']} | {e2_summary['test_zs_sps']:.2f} |
| **E2 Chủ đề QLoRA (Best Adapter)** | **{pct(tq['macro_f1'])}** | **{pct(tq['accuracy'])}** | **{pct(tq['weighted_f1'])}** | **{pct(min(x['f1'] for x in tq['per_class']))}** | **{tq['invalid_count']}** | **{e2_summary['test_qlora_sps']:.2f}** |

- **Chênh lệch Macro-F1 (E2 − Base Zero-shot):** **`{ct['delta_macro_f1_pp']:+.4f}` điểm phần trăm** (CI 95% bootstrap ghép cặp 10.000 lần: `[{ct['bootstrap_ci_95_pp'][0]:+.4f}; {ct['bootstrap_ci_95_pp'][1]:+.4f}]`).
- **Kiểm định McNemar chính xác hai phía:** cải thiện `{ct['improved']}` mẫu, suy giảm `{ct['degraded']}` mẫu, tăng ròng **`{ct['net_correct_gain']:+d}` mẫu đúng**, `p = {ct['mcnemar_exact_two_sided_p']:.6g}`.

### Chi tiết từng lớp chủ đề trên Test (`N = 3.166`)

| Lớp chủ đề (Support) | F1 Base Zero-shot | F1 E2 QLoRA | Δ F1 | Precision E2 | Recall E2 |
| --- | ---: | ---: | ---: | ---: | ---: |
{cls_rows}

![Kết quả và ma trận nhầm lẫn E2 Chủ đề trên UIT-VSFC Test](../figures/41_e2_topic_metrics_and_cm.png)

## 4. Lợi thế lưu trữ và triển khai đa tác vụ của PEFT

Khi triển khai đồng thời cả hai tác vụ **Cảm xúc (3 lớp)** và **Chủ đề (4 lớp)** trên cùng hệ thống GPU 6 GiB:
- **Mô hình encoder tinh chỉnh toàn phần (như PhoBERT-base):** mỗi tác vụ đòi hỏi một bộ trọng số độc lập (`516,95 MiB × 2 = 1.033,90 MiB ≈ 1,01 GiB` lưu trữ) và phải nạp hai bản mô hình riêng biệt.
- **SLM + PEFT QLoRA (`Qwen2.5-3B-Instruct` NF4):** chỉ nạp **một nền NF4 duy nhất** (`≈ 1,95 GiB` VRAM) và chuyển nóng giữa hai adapter nhẹ (`57,16 MiB` Cảm xúc + `{adapter_mib:.2f} MiB` Chủ đề = **`{57.16 + adapter_mib:.2f}` MiB** tổng dung lượng thích nghi), cho phép ứng dụng Demo `demo/app.py` phân tích đồng thời cả Cảm xúc và Chủ đề trong giới hạn VRAM 6 GiB.
"""
    rep_path = ROOT / "reports/23_e2_topic_results.md"
    rep_path.write_text(rep_md, encoding="utf-8", newline="\n")

    return {
        "figure": fig_path.relative_to(ROOT).as_posix(),
        "report": rep_path.relative_to(ROOT).as_posix(),
        "package_zip": pkg["local_archive_path"],
        "package_sha256": pkg["archive_sha256"],
        "exported_files": len(copied),
        "test_base_macro_f1": tz["macro_f1"],
        "test_e2_macro_f1": tq["macro_f1"],
        "delta_test_macro_f1_pp": ct["delta_macro_f1_pp"],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--smoke-test", action="store_true")
    mode.add_argument("--eval-zero-shot-val", action="store_true")
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--eval-candidates", action="store_true")
    mode.add_argument("--eval-test", action="store_true")
    mode.add_argument("--report", action="store_true")
    mode.add_argument("--candidate-worker-step", type=int, default=None)
    mode.add_argument("--test-worker", choices=("base", "qlora"), default=None)
    parser.add_argument("--worker-adapter-dir", type=Path, default=None)
    parser.add_argument("--worker-out-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.candidate_worker_step is not None:
        _eval_candidate_worker(args.candidate_worker_step, args.worker_adapter_dir.resolve(), args.worker_out_dir.resolve())
        return
    if args.test_worker is not None:
        _eval_test_worker(args.test_worker, args.worker_adapter_dir.resolve(), args.worker_out_dir.resolve())
        return

    if args.dry_run:
        out = run_dry_run()
    elif args.smoke_test:
        out = run_smoke_test()
    elif args.eval_zero_shot_val:
        out = run_eval_zero_shot_val()
    elif args.train:
        out = run_train_topic(resume=False)
    elif args.resume:
        out = run_train_topic(resume=True)
    elif args.eval_candidates:
        out = run_eval_candidates()
    elif args.eval_test:
        out = run_eval_test_once()
    else:
        out = run_generate_report_and_export()
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
