"""Bước 20: Điều phối thực nghiệm quy mô mô hình (Qwen2.5-1.5B-Instruct bắt buộc, Qwen2.5-0.5B-Instruct tùy chọn)."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from time import perf_counter
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.scale_config import (
    E1_EPOCH1_PERMUTATION_SHA256,
    SCALE_SPECS,
    ScaleConfig,
    load_scale,
)

SCALE_RESULTS_ROOT = ROOT / "results/model_scale"
E0_3B_VAL_DIR = ROOT / "results/e0_uit_vsfc_qwen3b_zero_shot_nf4/58c711ad890d4058846fb3fe97392a0a"
E1_3B_EVAL_DIR = ROOT / "results/e1_uit_vsfc_qwen3b_qlora_nf4/60cab487921447239cce6aff4b09d48b"
E1_3B_TRAIN_MANIFEST = ROOT / "adapters/e1_uit_vsfc_qwen3b_qlora_nf4/training_manifest.json"
E1_3B_BEST_ADAPTER_FILE = ROOT / "adapters/e1_uit_vsfc_qwen3b_qlora_nf4/best_adapter/adapter_model.safetensors"
TEST_3B_DIR = ROOT / "results/final_test_uit_vsfc/official_test"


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


def _artifacts_dir(config: ScaleConfig) -> Path:
    return ROOT / "adapters" / config.experiment.experiment_id


def _scale_out_dir(scale_key: str) -> Path:
    return SCALE_RESULTS_ROOT / scale_key


def verify_epoch1_permutation(config: ScaleConfig) -> str:
    """Xác minh permutation_sha256 Epoch 1 khớp tuyệt đối E1."""
    from src.training.sampler import EpochSampler

    sampler = EpochSampler(
        config.experiment.plan.train_samples,
        config.experiment.data_seed,
        0,
        config.experiment.dataset_fingerprint,
    )
    actual = sampler.state.permutation_sha256
    if actual != E1_EPOCH1_PERMUTATION_SHA256:
        raise RuntimeError(
            f"permutation_sha256 Epoch 1 ({actual}) KHÔNG khớp E1 ({E1_EPOCH1_PERMUTATION_SHA256})."
        )
    return actual


def load_verified_v1_for_scale(config: ScaleConfig):
    """Nạp dữ liệu UIT-VSFC v1 thông qua kiểm định E1 nguyên bản + xác minh parity tokenizer SHA-256."""
    from src.data.processed import load_processed
    from src.e1_config import load_e1
    from src.models.qwen_scale import verify_scale_tokenizer_parity

    tok_hashes = verify_scale_tokenizer_parity(config)
    data = load_processed(load_e1(), root=ROOT)
    return data, tok_hashes


def _verify_gpu_and_ram(config: ScaleConfig) -> dict[str, Any]:
    import psutil
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Yêu cầu CUDA trên cuda:0.")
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


def run_dry_run(scale_key: str) -> dict[str, Any]:
    """Kiểm định toàn bộ đầu vào trên CPU (không khởi tạo CUDA, không đánh giá Test)."""
    _set_offline_env()
    import torch
    from transformers import AutoTokenizer

    from src.models.qwen_scale import check_scale_snapshot

    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA không được khởi tạo trước dry-run CPU.")
    config = load_scale(scale_key)
    snap = check_scale_snapshot(config)
    perm_hash = verify_epoch1_permutation(config)
    data, tok_hashes = load_verified_v1_for_scale(config)

    # Đối chiếu trực tiếp vài mẫu đại diện Validation bằng tokenizer của quy mô đích.
    import pyarrow.parquet as pq

    v1_dir = ROOT / config.dataset.processed_dir
    meta = json.loads((v1_dir / "metadata.json").read_text(encoding="utf-8"))
    val_text = pq.read_table(v1_dir / "text/validation.parquet").to_pylist()
    tok = AutoTokenizer.from_pretrained(
        config.model.tokenizer_id,
        revision=config.model.tokenizer_revision,
        cache_dir=str(ROOT / ".cache/huggingface/hub"),
        local_files_only=True,
        trust_remote_code=False,
    )
    prompt = meta["prompt"]
    for idx in (0, 791, 1066, 1582):
        msgs = [
            {"role": "system", "content": prompt["system"]},
            {"role": "user", "content": prompt["user"].format(sentence=val_text[idx]["sentence_model"])},
        ]
        ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=False)
        if ids != data.validation[idx]["input_ids"]:
            raise ValueError(f"Tokenizer {scale_key} tạo chuỗi token khác v1 tại Validation index={idx}.")

    if torch.cuda.is_initialized():
        raise RuntimeError("Dry-run CPU đã khởi tạo CUDA.")

    return {
        "mode": "dry-run",
        "scale": scale_key,
        "experiment_id": config.experiment.experiment_id,
        "model_id": config.model.model_id,
        "revision": config.model.model_revision,
        "snapshot_verified": snap.name,
        "research_hash": config.research_hash(),
        "epoch1_permutation_sha256": perm_hash,
        "tokenizer_parity_with_3b": tok_hashes,
        "expected_blocks": config.experiment.lora.expected_blocks,
        "expected_trainable_parameters": config.experiment.lora.expected_trainable_parameters,
        "base_logical_parameters": config.experiment.scale_spec.base_logical_parameters,
        "train_samples": len(data.train),
        "validation_samples": len(data.validation),
        "cuda_initialized": False,
    }


def run_smoke_test(scale_key: str) -> dict[str, Any]:
    """Smoke test GPU: 2 bước 2×8 với lô rộng nhất 246 token ở cuối cửa sổ bước 2, đủ trạng thái AdamW."""
    _set_offline_env()
    import torch

    from src.data.collators import TrainingCollator
    from src.models.qwen_scale import load_scale_model
    from src.training.loop import make_optimizer, make_scheduler, signature, trainable_parameters, update_window
    from src.utils.reproducibility import seed_everything

    config = load_scale(scale_key)
    perm_hash = verify_epoch1_permutation(config)
    precheck = _verify_gpu_and_ram(config)
    data, tok_hashes = load_verified_v1_for_scale(config)

    lengths = [int(r["sequence_length"]) for r in data.train]
    longest_idx = int(np.argmax(lengths))
    max_seq_len = lengths[longest_idx]
    collator = TrainingCollator(config)

    seed_everything(config.experiment.seed, deterministic=False)
    torch.cuda.manual_seed_all(config.experiment.seed)
    torch.cuda.reset_peak_memory_stats(0)

    out_path = _scale_out_dir(scale_key) / f"smoke_{scale_key}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    result: dict[str, Any] = {
        "scale": scale_key,
        "experiment_id": config.experiment.experiment_id,
        "model_id": config.model.model_id,
        "revision": config.model.model_revision,
        "research_hash": config.research_hash(),
        "epoch1_permutation_sha256": perm_hash,
        "tokenizer_parity_with_3b": tok_hashes,
        "expected_trainable_parameters": config.experiment.lora.expected_trainable_parameters,
        "max_sequence_length_tested": max_seq_len,
        "precheck": precheck,
        "status": "running",
        "oom_occurred": False,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        t0 = perf_counter()
        loaded = load_scale_model(config, "training")
        model = loaded.model
        optimizer = make_optimizer(model, config)
        scheduler = make_scheduler(optimizer, config)
        manifest = signature(trainable_parameters(model))

        win1 = [collator([data.train[2 * i], data.train[2 * i + 1]]) for i in range(8)]
        t_s1 = perf_counter()
        m1 = update_window(model, optimizer, scheduler, manifest, win1, config, strict_v1=True)
        torch.cuda.synchronize()
        s1_sec = perf_counter() - t_s1

        win2 = [collator([data.train[16 + 2 * i], data.train[16 + 2 * i + 1]]) for i in range(7)]
        other_idx = 30 if longest_idx != 30 else 31
        win2.append(collator([data.train[longest_idx], data.train[other_idx]]))
        t_s2 = perf_counter()
        m2 = update_window(model, optimizer, scheduler, manifest, win2, config, strict_v1=True)
        torch.cuda.synchronize()
        s2_sec = perf_counter() - t_s2

        peak_alloc_mib = round(torch.cuda.max_memory_allocated(0) / 2**20, 2)
        peak_res_mib = round(torch.cuda.max_memory_reserved(0) / 2**20, 2)
        cuda_free_b, cuda_total_b = torch.cuda.mem_get_info(0)
        est_epoch_min = round((s1_sec + s2_sec) / 2.0 * 714 / 60.0, 2)

        result.update(
            {
                "status": "ok",
                "base_logical_parameters": loaded.stats.base_logical,
                "actual_trainable_parameters": loaded.stats.trainable,
                "total_logical_parameters": loaded.stats.total_logical,
                "trainable_percent": round(loaded.stats.trainable_percent, 6),
                "projections": loaded.stats.projections,
                "step1_loss": round(m1.loss, 6),
                "step1_seconds": round(s1_sec, 3),
                "step2_loss": round(m2.loss, 6),
                "step2_seconds": round(s2_sec, 3),
                "step2_max_width": max(m2.widths),
                "peak_allocated_mib": peak_alloc_mib,
                "peak_reserved_mib": peak_res_mib,
                "cuda_free_after_mib": round(cuda_free_b / 2**20, 2),
                "cuda_total_mib": round(cuda_total_b / 2**20, 2),
                "nvml_after": _nvml_snapshot(),
                "estimated_epoch1_train_minutes": est_epoch_min,
                "estimated_3epoch_train_minutes": round(est_epoch_min * 3, 2),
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
                "nvml_after": _nvml_snapshot(),
            }
        )
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        raise
    finally:
        _cleanup_gpu()

    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def run_eval_zero_shot_val(scale_key: str) -> dict[str, Any]:
    """Đánh giá Base Zero-shot (không adapter) trên đủ 1.583 mẫu Validation trong tiến trình cô lập."""
    _set_offline_env()
    import torch
    from transformers import AutoTokenizer

    from src.models.qwen_scale import load_scale_base_zero_shot
    from src.training.pipeline import _write_csv_outputs
    from src.training.validation import evaluate_generation
    from src.utils.experiment import _encode, start_run
    from src.utils.reproducibility import seed_everything

    config = load_scale(scale_key)
    data, tok_hashes = load_verified_v1_for_scale(config)
    tokenizer = AutoTokenizer.from_pretrained(
        config.model.tokenizer_id,
        revision=config.model.tokenizer_revision,
        cache_dir=str(ROOT / ".cache/huggingface/hub"),
        local_files_only=True,
        trust_remote_code=False,
    )
    seed_everything(config.experiment.seed, deterministic=False)
    torch.cuda.manual_seed_all(config.experiment.seed)

    with start_run(
        config,
        root=ROOT,
        group="E3",
        method="zero_shot_scale",
        training_parameters={"scale": scale_key, "mode": "base_zero_shot_validation"},
    ) as run:
        model = load_scale_base_zero_shot(config)
        try:
            res = evaluate_generation(
                model,
                tokenizer,
                data.validation,
                data.validation_labels,
                config,
                official=True,
                strict_v1=True,
            )
        finally:
            del model
            _cleanup_gpu()

        _write_csv_outputs(run.results, res.predictions, res.metrics)
        run.write_metrics({**res.metrics, "official": True, "scale": scale_key, "mode": "zero_shot"})
        run.write_resources(
            {
                "gpu": torch.cuda.get_device_name(0),
                "tokenizer_parity_with_3b": tok_hashes,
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
            "scale": scale_key,
            "experiment_id": config.experiment.experiment_id,
            "model_id": config.model.model_id,
            "revision": config.model.model_revision,
            "research_hash": config.research_hash(),
            "run_id": run.run_id,
            "results_dir": run.results.relative_to(ROOT).as_posix(),
            "macro_f1": res.metrics["macro_f1"],
            "accuracy": res.metrics["accuracy"],
            "weighted_f1": res.metrics["weighted_f1"],
            "neutral_f1": next(x["f1"] for x in res.metrics["per_class"] if x["id"] == 1),
            "invalid_count": res.metrics["invalid_count"],
            "generate_seconds": res.generate_seconds,
            "samples_per_second": res.generate_rates["samples_per_second"],
            "peak_reserved_mib": round(res.resources["torch_peak_reserved_bytes"] / 2**20, 2),
        }
        out_p = _scale_out_dir(scale_key) / "zero_shot_val_manifest.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(_encode(summary), encoding="utf-8")
        return summary


def run_train_scale(scale_key: str, *, resume: bool = False) -> dict[str, Any]:
    """Huấn luyện QLoRA đủ 3 epoch (2.142 bước) với checkpoint nguyên tử mỗi 119 bước."""
    _set_offline_env()
    import torch

    from src.models.qwen_scale import load_scale_model
    from src.training.pipeline import run_training_session
    from src.utils.reproducibility import seed_everything

    config = load_scale(scale_key)
    perm_hash = verify_epoch1_permutation(config)
    artifacts_dir = _artifacts_dir(config)

    if not resume and (artifacts_dir / "checkpoints/latest.json").exists():
        raise FileExistsError(f"Đã tồn tại checkpoint trong {artifacts_dir}. Hãy dùng --resume.")

    precheck = _verify_gpu_and_ram(config)
    data, _ = load_verified_v1_for_scale(config)

    stop_flag = {"requested": False}

    def _on_sigint(signum, frame):
        if stop_flag["requested"]:
            raise KeyboardInterrupt
        stop_flag["requested"] = True
        print(json.dumps({"event": "safe_stop_requested", "scale": scale_key}), flush=True)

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
        loaded = load_scale_model(config, mode_name, adapter_dir=adapter_dir, metadata=meta)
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
                    "event": "scale_model_loaded",
                    "scale": scale_key,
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
        out = run_training_session(
            config,
            data.train,
            data.validation,
            data.validation_labels,
            model_factory=model_factory,
            storage_root=ROOT,
            artifacts_dir=artifacts_dir,
            group="E3",
            resume_from=(artifacts_dir / "checkpoints") if resume else None,
            stop_requested=lambda: stop_flag["requested"],
            strict_v1=True,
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
            "group": "E3",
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
        "scale": scale_key,
        "experiment_id": config.experiment.experiment_id,
        "model_id": config.model.model_id,
        "revision": config.model.model_revision,
        "protocol_version": config.experiment.protocol_version,
        "research_hash": config.research_hash(),
        "dataset_fingerprint": config.experiment.dataset_fingerprint,
        "epoch1_permutation_sha256": perm_hash,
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


def _eval_candidate_worker(scale_key: str, step: int, adapter_dir: Path, step_out: Path) -> None:
    """Tiến trình con cô lập đánh giá 1 adapter ứng viên trên nền NF4 BF16 nạp mới."""
    _set_offline_env()
    import torch
    from transformers import AutoTokenizer

    from src.models.qwen_scale import load_scale_model
    from src.training.checkpoint import verify_directory_checksums
    from src.training.pipeline import _write_csv_outputs
    from src.training.validation import evaluate_generation
    from src.utils.experiment import _encode
    from src.utils.reproducibility import seed_everything

    config = load_scale(scale_key)
    verify_directory_checksums(adapter_dir)
    data, _ = load_verified_v1_for_scale(config)
    tokenizer = AutoTokenizer.from_pretrained(
        config.model.tokenizer_id,
        revision=config.model.tokenizer_revision,
        cache_dir=str(ROOT / ".cache/huggingface/hub"),
        local_files_only=True,
        trust_remote_code=False,
    )
    seed_everything(config.experiment.seed, deterministic=False)
    torch.cuda.manual_seed_all(config.experiment.seed)

    loaded = load_scale_model(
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
        res = evaluate_generation(
            loaded.model,
            tokenizer,
            data.validation,
            data.validation_labels,
            config,
            official=True,
            strict_v1=True,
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
                "event": "scale_candidate_evaluated",
                "scale": scale_key,
                "step": step,
                "macro_f1": res.metrics["macro_f1"],
                "accuracy": res.metrics["accuracy"],
                "invalid_count": res.metrics["invalid_count"],
                "generate_seconds": round(res.generate_seconds, 2),
            }
        ),
        flush=True,
    )


def run_eval_candidates(scale_key: str) -> dict[str, Any]:
    """Đánh giá lần lượt 3 adapter cuối epoch trong 3 tiến trình con cô lập, chọn và xuất best_adapter."""
    _set_offline_env()
    from src.training.checkpoint import verify_directory_checksums
    from src.training.validation import CandidateRecord, select_best_candidate
    from src.utils.experiment import _encode, start_run

    config = load_scale(scale_key)
    artifacts_dir = _artifacts_dir(config)
    train_manifest = json.loads((artifacts_dir / "training_manifest.json").read_text(encoding="utf-8"))
    if not train_manifest.get("finished"):
        raise RuntimeError(f"Huấn luyện {scale_key} chưa hoàn tất 3 epoch.")

    cand_steps = list(config.experiment.plan.candidate_steps)
    candidate_dirs = {step: artifacts_dir / train_manifest["candidates"][str(step)] for step in cand_steps}
    val_losses = {step: float(train_manifest["validation_losses"][str(step)]) for step in cand_steps}
    for cdir in candidate_dirs.values():
        verify_directory_checksums(cdir)

    with start_run(
        config,
        root=ROOT,
        group="E3",
        method="qlora_scale_candidate_eval",
        training_parameters={"scale": scale_key, "candidate_steps": cand_steps},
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
                    "--scale",
                    scale_key,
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

        summary = select_best_candidate(records, config, require_all=True)

        # Xuất bản sao best_adapter độc lập cả trong run.results và artifacts_dir.
        best_src = candidate_dirs[summary.best.global_step]
        for best_dst in (run.results / "best_adapter", artifacts_dir / "best_adapter"):
            if best_dst.exists():
                shutil.rmtree(best_dst)
            shutil.copytree(best_src, best_dst)
            verify_directory_checksums(best_dst)

        summary_payload = {
            "scale": scale_key,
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
                "scale": scale_key,
                "best_epoch": summary.best.epoch,
                "best_global_step": summary.best.global_step,
                "deciding_criterion": summary.deciding_criterion,
            }
        )
        run.write_resources({"candidates": cand_resources})

        eval_manifest = {
            "scale": scale_key,
            "experiment_id": config.experiment.experiment_id,
            "model_id": config.model.model_id,
            "revision": config.model.model_revision,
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
            "neutral_f1": _nf1(best_metrics),
            "invalid_rate": float(best_metrics["invalid_rate"]),
        }
        (artifacts_dir / "candidate_eval_manifest.json").write_text(_encode(eval_manifest), encoding="utf-8")
        out_p = _scale_out_dir(scale_key) / "candidate_eval_manifest.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(_encode(eval_manifest), encoding="utf-8")
        return eval_manifest


def _eval_test_worker(scale_key: str, kind: str, best_adapter: Path, out_dir: Path) -> None:
    """Tiến trình con cô lập đánh giá Test MỘT lần cho base Zero-shot hoặc E1 Best Adapter."""
    _set_offline_env()
    import torch
    from transformers import AutoTokenizer

    from scripts.evaluate_uit_vsfc_test import _run_generation_test, load_verified_test_prompts
    from src.models.qwen_scale import load_scale_base_zero_shot, load_scale_model
    from src.training.checkpoint import verify_directory_checksums
    from src.training.pipeline import _write_csv_outputs
    from src.utils.experiment import _encode
    from src.utils.reproducibility import seed_everything

    config = load_scale(scale_key)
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
        model = load_scale_base_zero_shot(config)
        sub = out_dir / "base_zero_shot"
    else:
        verify_directory_checksums(best_adapter)
        loaded = load_scale_model(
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
                "event": f"scale_test_{kind}_done",
                "scale": scale_key,
                "macro_f1": res["metrics"]["macro_f1"],
                "accuracy": res["metrics"]["accuracy"],
                "invalid_count": res["metrics"]["invalid_count"],
                "generate_seconds": round(res["generate_seconds"], 2),
            }
        ),
        flush=True,
    )


def ensure_test_not_evaluated_twice(summary_path: Path) -> None:
    """Khóa cứng nguyên tắc đánh giá Test MỘT LẦN DUY NHẤT cho mỗi mô hình đã khóa."""
    if summary_path.is_file():
        raise RuntimeError(
            f"DỪNG CỨNG (Điều kiện 5): Tập Test đã được đánh giá tại {summary_path}. "
            "Tuyệt đối không đánh giá Test lần thứ hai cho cùng một mô hình đã khóa!"
        )


def run_eval_test_once(scale_key: str) -> dict[str, Any]:
    """Đánh giá Test duy nhất một lần cho Base Zero-shot và E1 Best Adapter của quy mô đích."""
    _set_offline_env()
    from transformers import AutoTokenizer

    from scripts.analyze_e1_results import _read_jsonl, paired_comparison
    from scripts.evaluate_uit_vsfc_test import load_verified_test_prompts
    from src.utils.experiment import _encode

    config = load_scale(scale_key)
    artifacts_dir = _artifacts_dir(config)
    best_adapter = (artifacts_dir / "best_adapter").resolve()
    if not (best_adapter / "COMPLETE").is_file():
        raise FileNotFoundError(f"Chưa có best_adapter đã khóa tại {best_adapter}.")

    out_dir = _scale_out_dir(scale_key) / "official_test"
    summary_path = out_dir / "test_summary.json"
    ensure_test_not_evaluated_twice(summary_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        config.model.tokenizer_id,
        revision=config.model.tokenizer_revision,
        cache_dir=str(ROOT / ".cache/huggingface/hub"),
        local_files_only=True,
        trust_remote_code=False,
    )
    _, _, stats = load_verified_test_prompts(tokenizer, config)

    for kind in ("base", "qlora"):
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-X",
                "utf8",
                str(Path(__file__).resolve()),
                "--scale",
                scale_key,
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
    e1_3b_test_preds = _read_jsonl(TEST_3B_DIR / "e1_qlora_best/predictions.jsonl")

    base_metrics = json.loads((out_dir / "base_zero_shot/metrics.json").read_text(encoding="utf-8"))
    qlora_metrics = json.loads((out_dir / "qlora_best/metrics.json").read_text(encoding="utf-8"))
    base_res = json.loads((out_dir / "base_zero_shot/resources.json").read_text(encoding="utf-8"))
    qlora_res = json.loads((out_dir / "qlora_best/resources.json").read_text(encoding="utf-8"))

    # Paired comparison trên Test: E1-<scale> vs Zero-shot-<scale>, và E1-<scale> vs E1-3B (B - A).
    comp_vs_zs = paired_comparison(base_preds, qlora_preds, repetitions=10_000, seed=42)
    comp_vs_3b = paired_comparison(e1_3b_test_preds, qlora_preds, repetitions=10_000, seed=42)

    # Cũng tính paired comparison trên Validation (E1-<scale> vs Zero-shot-<scale>, và E1-<scale> vs E1-3B).
    zs_val_man = json.loads((_scale_out_dir(scale_key) / "zero_shot_val_manifest.json").read_text(encoding="utf-8"))
    cand_man = json.loads((_scale_out_dir(scale_key) / "candidate_eval_manifest.json").read_text(encoding="utf-8"))
    val_zs_preds = _read_jsonl(ROOT / zs_val_man["results_dir"] / "predictions.jsonl")
    val_qlora_preds = _read_jsonl(
        ROOT / cand_man["results_dir"] / f"candidate_step_{int(cand_man['best_global_step']):06d}/predictions.jsonl"
    )
    val_e1_3b_preds = _read_jsonl(E1_3B_EVAL_DIR / "candidate_step_002142/predictions.jsonl")
    val_comp_vs_zs = paired_comparison(val_zs_preds, val_qlora_preds, repetitions=10_000, seed=42)
    val_comp_vs_3b = paired_comparison(val_e1_3b_preds, val_qlora_preds, repetitions=10_000, seed=42)

    summary_payload = {
        "scale": scale_key,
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
        "paired_test_qlora_minus_zero_shot": comp_vs_zs,
        "paired_test_qlora_minus_e1_3b": comp_vs_3b,
        "paired_val_qlora_minus_zero_shot": val_comp_vs_zs,
        "paired_val_qlora_minus_e1_3b": val_comp_vs_3b,
    }
    summary_path.write_text(_encode(summary_payload), encoding="utf-8")
    return summary_payload


def _nf1(m: dict[str, Any]) -> float:
    return float(next(x["f1"] for x in m["per_class"] if x["id"] == 1))


def _collect_3b_record() -> dict[str, Any]:
    zs_val_m = json.loads((E0_3B_VAL_DIR / "metrics.json").read_text(encoding="utf-8"))
    zs_val_r = json.loads((E0_3B_VAL_DIR / "resources.json").read_text(encoding="utf-8"))
    e1_val_sel = json.loads((E1_3B_EVAL_DIR / "selection_summary.json").read_text(encoding="utf-8"))
    e1_val_m = json.loads((E1_3B_EVAL_DIR / "candidate_step_002142/metrics.json").read_text(encoding="utf-8"))
    e1_val_r = json.loads((E1_3B_EVAL_DIR / "resources.json").read_text(encoding="utf-8"))["candidates"]["2142"]
    test_sum = json.loads((TEST_3B_DIR / "test_summary.json").read_text(encoding="utf-8"))
    test_zs_r = json.loads((TEST_3B_DIR / "base_zero_shot/resources.json").read_text(encoding="utf-8"))
    test_e1_r = json.loads((TEST_3B_DIR / "e1_qlora_best/resources.json").read_text(encoding="utf-8"))
    t_man = json.loads(E1_3B_TRAIN_MANIFEST.read_text(encoding="utf-8"))
    train_wall_min = sum(float(r["elapsed_seconds"]) for r in t_man["runs"]) / 60.0
    adapter_mib = E1_3B_BEST_ADAPTER_FILE.stat().st_size / 2**20

    return {
        "scale_key": "3b",
        "label": "Qwen2.5-3B",
        "model_id": "Qwen/Qwen2.5-3B-Instruct",
        "revision": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
        "research_hash": "47e880d682b81b75986bc427db21110c99cfa0b023154be844ccdd19f201812d",
        "blocks": 36,
        "base_params": 3_085_938_688,
        "base_params_b": 3.085939,
        "trainable_params": 14_966_784,
        "trainable_percent": 0.482659,
        "best_epoch": int(e1_val_sel["best"]["epoch"]),
        "best_step": int(e1_val_sel["best"]["global_step"]),
        "candidates": e1_val_sel["ranking"],
        "val_zero_shot": zs_val_m,
        "val_qlora": e1_val_m,
        "test_zero_shot": test_sum["base_zero_shot_metrics"],
        "test_qlora": test_sum["e1_qlora_best_metrics"],
        "paired_test_vs_zs": test_sum["paired_comparison"],
        "paired_test_vs_3b": None,
        "train_wall_minutes": round(train_wall_min, 2),
        "train_peak_allocated_mib": 4403.68,
        "train_peak_reserved_mib": 5176.00,
        "adapter_mib": round(adapter_mib, 2),
        "val_zs_sps": float(zs_val_r["rates"]["samples_per_second"]),
        "val_qlora_sps": float(e1_val_r["generate_rates"]["samples_per_second"]),
        "test_zs_sps": float(test_zs_r["generate_rates"]["samples_per_second"]),
        "test_qlora_sps": float(test_e1_r["generate_rates"]["samples_per_second"]),
        "test_qlora_peak_reserved_mib": round(test_e1_r["resources"]["torch_peak_reserved_bytes"] / 2**20, 2),
    }


def _collect_scale_record(scale_key: str) -> dict[str, Any] | None:
    test_sum_p = _scale_out_dir(scale_key) / "official_test/test_summary.json"
    if not test_sum_p.is_file():
        return None
    config = load_scale(scale_key)
    spec = config.experiment.scale_spec
    artifacts_dir = _artifacts_dir(config)
    t_man = json.loads((artifacts_dir / "training_manifest.json").read_text(encoding="utf-8"))
    zs_man = json.loads((_scale_out_dir(scale_key) / "zero_shot_val_manifest.json").read_text(encoding="utf-8"))
    cand_man = json.loads((_scale_out_dir(scale_key) / "candidate_eval_manifest.json").read_text(encoding="utf-8"))
    sel = json.loads((ROOT / cand_man["results_dir"] / "selection_summary.json").read_text(encoding="utf-8"))
    val_zs_m = json.loads((ROOT / zs_man["results_dir"] / "metrics.json").read_text(encoding="utf-8"))
    best_step = int(cand_man["best_global_step"])
    val_qlora_m = json.loads(
        (ROOT / cand_man["results_dir"] / f"candidate_step_{best_step:06d}/metrics.json").read_text(encoding="utf-8")
    )
    val_qlora_r = json.loads(
        (ROOT / cand_man["results_dir"] / f"candidate_step_{best_step:06d}/resources.json").read_text(encoding="utf-8")
    )
    test_sum = json.loads(test_sum_p.read_text(encoding="utf-8"))
    smoke_p = _scale_out_dir(scale_key) / f"smoke_{scale_key}.json"
    smoke = json.loads(smoke_p.read_text(encoding="utf-8")) if smoke_p.is_file() else {}
    peak_alloc = max(float(t_man["peak_allocated_mib"]), float(smoke.get("peak_allocated_mib", 0.0)))
    peak_res = max(float(t_man["peak_reserved_mib"]), float(smoke.get("peak_reserved_mib", 0.0)))
    adapter_file = artifacts_dir / "best_adapter/adapter_model.safetensors"
    adapter_mib = adapter_file.stat().st_size / 2**20

    label = "Qwen2.5-1.5B" if scale_key == "1_5b" else "Qwen2.5-0.5B"
    return {
        "scale_key": scale_key,
        "label": label,
        "model_id": spec.model_id,
        "revision": spec.revision,
        "research_hash": config.research_hash(),
        "blocks": spec.blocks,
        "base_params": spec.base_logical_parameters,
        "base_params_b": round(spec.base_logical_parameters / 1e9, 6),
        "trainable_params": spec.expected_trainable_parameters,
        "trainable_percent": round(
            100.0 * spec.expected_trainable_parameters / (spec.base_logical_parameters + spec.expected_trainable_parameters),
            6,
        ),
        "best_epoch": int(cand_man["best_epoch"]),
        "best_step": best_step,
        "candidates": sel["ranking"],
        "val_zero_shot": val_zs_m,
        "val_qlora": val_qlora_m,
        "test_zero_shot": test_sum["base_zero_shot_metrics"],
        "test_qlora": test_sum["qlora_best_metrics"],
        "paired_test_vs_zs": test_sum["paired_test_qlora_minus_zero_shot"],
        "paired_test_vs_3b": test_sum["paired_test_qlora_minus_e1_3b"],
        "paired_val_vs_zs": test_sum["paired_val_qlora_minus_zero_shot"],
        "paired_val_vs_3b": test_sum["paired_val_qlora_minus_e1_3b"],
        "train_wall_minutes": round(float(t_man["total_wall_seconds"]) / 60.0, 2),
        "train_peak_allocated_mib": round(peak_alloc, 2),
        "train_peak_reserved_mib": round(peak_res, 2),
        "adapter_mib": round(adapter_mib, 2),
        "val_zs_sps": float(zs_man["samples_per_second"]),
        "val_qlora_sps": float(val_qlora_r["generate_rates"]["samples_per_second"]),
        "test_zs_sps": float(test_sum["base_zero_shot_resources"]["generate_rates"]["samples_per_second"]),
        "test_qlora_sps": float(test_sum["qlora_best_resources"]["generate_rates"]["samples_per_second"]),
        "test_qlora_peak_reserved_mib": round(
            test_sum["qlora_best_resources"]["resources"]["torch_peak_reserved_bytes"] / 2**20, 2
        ),
    }


def plot_model_scale_figures(records: list[dict[str, Any]], figures_dir: Path) -> list[str]:
    """Vẽ Hình 37 (Macro-F1 theo quy mô tham số) và Hình 38 (chi phí huấn luyện, VRAM, adapter, thông lượng)."""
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
    figures_dir.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records, key=lambda r: r["base_params"])
    xs = [r["base_params"] / 1e9 for r in ordered]
    xlabels = [f"{r['label']}\n({r['base_params']/1e9:.2f}B)" for r in ordered]

    # Hình 37: Macro-F1 theo quy mô mô hình (Zero-shot & QLoRA trên Validation và Test).
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), sharey=True)
    for ax, split_label, zs_key, ql_key in (
        (ax1, "Validation (N = 1.583)", "val_zero_shot", "val_qlora"),
        (ax2, "Test — đánh giá một lần (N = 3.166)", "test_zero_shot", "test_qlora"),
    ):
        zs_vals = [r[zs_key]["macro_f1"] * 100.0 for r in ordered]
        ql_vals = [r[ql_key]["macro_f1"] * 100.0 for r in ordered]
        ax.plot(xs, zs_vals, marker="s", linewidth=2.2, markersize=8, color="#3182bd", label="Base Zero-shot (NF4)")
        ax.plot(xs, ql_vals, marker="o", linewidth=2.4, markersize=8.5, color="#238b45", label="E1 QLoRA (r=8, 7 module)")
        for x_v, y_z, y_q in zip(xs, zs_vals, ql_vals, strict=True):
            ax.annotate(
                f"{y_z:.2f}%",
                (x_v, y_z),
                xytext=(0, -18),
                textcoords="offset points",
                ha="center",
                fontsize=8.8,
                color="#08519c",
                weight="bold",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.8),
            )
            ax.annotate(f"{y_q:.2f}%", (x_v, y_q), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.8, color="#005a32", weight="bold")
            mid_y = (y_z + y_q) / 2.0
            ax.annotate(
                f"+{y_q - y_z:.2f}",
                (x_v, mid_y),
                xytext=(14, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=8.0,
                color="#525252",
            )
            ax.vlines(x_v, y_z, y_q, colors="#bdbdbd", linestyles=":", linewidth=1.2)
        ax.set_xticks(xs)
        ax.set_xticklabels(xlabels)
        ax.set_xlim(min(xs) - 0.35, max(xs) + 0.55)
        ax.set_ylim(max(0.0, min(zs_vals) - 10.0), 100.0)
        ax.set_xlabel("Quy mô mô hình nền (tỷ tham số logic)")
        ax.set_title(split_label, weight="bold")
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(frameon=False, loc="lower right")
    ax1.set_ylabel("Macro-F1 (%)")
    fig.suptitle("Tác động của quy mô mô hình Qwen2.5-Instruct với cùng kỹ thuật QLoRA trên UIT-VSFC", fontsize=12, weight="bold")
    fig.tight_layout()
    p37 = figures_dir / "37_model_scale_macro_f1.png"
    fig.savefig(p37, dpi=300)
    plt.close(fig)

    # Hình 38: Chi phí tài nguyên 4 panel (Thời gian train, VRAM đỉnh train, Dung lượng adapter, Thông lượng Test).
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.4))
    idx = np.arange(len(ordered))
    short_labels = [r["label"] for r in ordered]
    palette = ["#9ecae1", "#4292c6", "#08519c"][-len(ordered):]

    # Panel 1: Thời gian huấn luyện 3 epoch (phút)
    ax = axes[0, 0]
    vals = [r["train_wall_minutes"] for r in ordered]
    bars = ax.bar(idx, vals, 0.52, color=palette)
    for b in bars:
        h = b.get_height()
        ax.annotate(f"{h:.1f} phút", (b.get_x() + b.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.8)
    ax.set_xticks(idx)
    ax.set_xticklabels(short_labels)
    ax.set_ylim(0, max(vals) * 1.22)
    ax.set_ylabel("Phút (3 epoch)")
    ax.set_title("Thời gian huấn luyện 3 epoch (2.142 bước)", weight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel 2: VRAM đỉnh khi huấn luyện (Allocated vs Reserved, MiB)
    ax = axes[0, 1]
    allocs = [r["train_peak_allocated_mib"] for r in ordered]
    ress = [r["train_peak_reserved_mib"] for r in ordered]
    b1 = ax.bar(idx - 0.18, allocs, 0.34, label="Peak Allocated", color="#74c476")
    b2 = ax.bar(idx + 0.18, ress, 0.34, label="Peak Reserved", color="#238b45")
    ax.axhline(6141.0, color="#cb181d", linestyle="--", linewidth=1.1, label="Trần VRAM RTX 4050 (6.141 MiB)")
    for grp in (b1, b2):
        for b in grp:
            h = b.get_height()
            ax.annotate(f"{h:.0f}", (b.get_x() + b.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.3)
    ax.set_xticks(idx)
    ax.set_xticklabels(short_labels)
    ax.set_ylim(0, 7700)
    ax.set_ylabel("VRAM (MiB)")
    ax.set_title("VRAM đỉnh huấn luyện (lô 2×8, dài nhất 246 token)", weight="bold")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#d9d9d9", fontsize=8.0, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel 3: Dung lượng adapter (MiB) và số tham số trainable
    ax = axes[1, 0]
    adps = [r["adapter_mib"] for r in ordered]
    bars = ax.bar(idx, adps, 0.52, color="#756bb1")
    for b, r in zip(bars, ordered, strict=True):
        h = b.get_height()
        ax.annotate(
            f"{h:.2f} MiB\n({r['trainable_params']/1e6:.2f}M)",
            (b.get_x() + b.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=8.3,
        )
    ax.set_xticks(idx)
    ax.set_xticklabels(short_labels)
    ax.set_ylim(0, max(adps) * 1.30)
    ax.set_ylabel("Dung lượng adapter FP32 (MiB)")
    ax.set_title("Dung lượng adapter PEFT (r=8, 7 module)", weight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel 4: Thông lượng suy luận trên Test (Zero-shot vs QLoRA, mẫu/giây)
    ax = axes[1, 1]
    zs_sps = [r["test_zs_sps"] for r in ordered]
    ql_sps = [r["test_qlora_sps"] for r in ordered]
    b1 = ax.bar(idx - 0.18, zs_sps, 0.34, label="Base Zero-shot", color="#6baed6")
    b2 = ax.bar(idx + 0.18, ql_sps, 0.34, label="E1 QLoRA (không merge)", color="#fd8d3c")
    for grp in (b1, b2):
        for b in grp:
            h = b.get_height()
            ax.annotate(f"{h:.2f}", (b.get_x() + b.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.3)
    ax.set_xticks(idx)
    ax.set_xticklabels(short_labels)
    ax.set_ylim(0, max(max(zs_sps), max(ql_sps)) * 1.25)
    ax.set_ylabel("Thông lượng Test (mẫu/giây)")
    ax.set_title("Thông lượng sinh trên Test (N = 3.166, lô 4)", weight="bold")
    ax.legend(frameon=False, fontsize=8.2)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("So sánh chi phí huấn luyện, bộ nhớ, lưu trữ và suy luận theo quy mô Qwen2.5", fontsize=12, weight="bold")
    fig.tight_layout()
    p38 = figures_dir / "38_model_scale_cost.png"
    fig.savefig(p38, dpi=300)
    plt.close(fig)
    return [p37.name, p38.name]


def build_scale_report(records: list[dict[str, Any]], *, report_path: Path, skipped_note: str | None = None) -> Path:
    """Sinh báo cáo tổng hợp reports/20_model_scale_results.md từ số liệu đã xác minh."""
    ordered = sorted(records, key=lambda r: r["base_params"])

    def pct(v: float) -> str:
        return f"{v * 100:.4f}%"

    val_rows = []
    test_rows = []
    cost_rows = []
    paired_rows = []
    cand_sections = []

    for r in ordered:
        vz, vq = r["val_zero_shot"], r["val_qlora"]
        tz, tq = r["test_zero_shot"], r["test_qlora"]
        val_rows.append(
            f"| **{r['label']} — Base Zero-shot** | {pct(vz['macro_f1'])} | {pct(vz['accuracy'])} | "
            f"{pct(vz['weighted_f1'])} | {pct(_nf1(vz))} | {vz['invalid_count']} | {r['val_zs_sps']:.2f} |"
        )
        val_rows.append(
            f"| **{r['label']} — E1 QLoRA (Ep {r['best_epoch']})** | **{pct(vq['macro_f1'])}** | {pct(vq['accuracy'])} | "
            f"{pct(vq['weighted_f1'])} | {pct(_nf1(vq))} | {vq['invalid_count']} | {r['val_qlora_sps']:.2f} |"
        )
        test_rows.append(
            f"| **{r['label']} — Base Zero-shot** | {pct(tz['macro_f1'])} | {pct(tz['accuracy'])} | "
            f"{pct(tz['weighted_f1'])} | {pct(_nf1(tz))} | {tz['invalid_count']} | {r['test_zs_sps']:.2f} |"
        )
        test_rows.append(
            f"| **{r['label']} — E1 QLoRA (Best)** | **{pct(tq['macro_f1'])}** | {pct(tq['accuracy'])} | "
            f"{pct(tq['weighted_f1'])} | {pct(_nf1(tq))} | {tq['invalid_count']} | {r['test_qlora_sps']:.2f} |"
        )
        cost_rows.append(
            f"| **{r['label']}** | {r['blocks']} | {r['base_params']:,} | {r['trainable_params']:,} ({r['trainable_percent']:.4f}%) | "
            f"{r['train_wall_minutes']:.2f} phút | {r['train_peak_allocated_mib']:.1f} / {r['train_peak_reserved_mib']:.1f} | "
            f"{r['adapter_mib']:.2f} MiB | {r['test_zs_sps']:.2f} → {r['test_qlora_sps']:.2f} |"
        )

        # Paired comparisons trên Test
        c_zs = r["paired_test_vs_zs"]
        paired_rows.append(
            f"| **E1-{r['label']} − Zero-shot-{r['label']}** | {c_zs['delta_macro_f1_pp']:+.4f} | "
            f"`[{c_zs['bootstrap_ci_95_pp'][0]:+.4f}; {c_zs['bootstrap_ci_95_pp'][1]:+.4f}]` | "
            f"{c_zs['improved']} / {c_zs['degraded']} ({c_zs['net_correct_gain']:+d}) | "
            f"{c_zs['mcnemar_exact_two_sided_p']:.6g} |"
        )
        c_3b = r.get("paired_test_vs_3b")
        if c_3b is not None:
            paired_rows.append(
                f"| **E1-{r['label']} − E1-Qwen2.5-3B** | {c_3b['delta_macro_f1_pp']:+.4f} | "
                f"`[{c_3b['bootstrap_ci_95_pp'][0]:+.4f}; {c_3b['bootstrap_ci_95_pp'][1]:+.4f}]` | "
                f"{c_3b['improved']} / {c_3b['degraded']} ({c_3b['net_correct_gain']:+d}) | "
                f"{c_3b['mcnemar_exact_two_sided_p']:.6g} |"
            )

        if r["scale_key"] != "3b":
            ep_lines = []
            for c in sorted(r["candidates"], key=lambda x: x["epoch"]):
                cm = c["metrics"]
                mark = " *(được chọn)*" if c["epoch"] == r["best_epoch"] else ""
                ep_lines.append(
                    f"| Epoch {c['epoch']}{mark} | {c['global_step']} | {c['validation_loss']:.6f} | "
                    f"{cm['macro_f1']*100:.4f}% | {cm['accuracy']*100:.4f}% | {_nf1(cm)*100:.4f}% | {cm['invalid_rate']*100:.4f}% |"
                )
            cand_sections.append(
                f"### Diễn biến 3 ứng viên cuối epoch — {r['label']} (`{r['model_id']}`)\n\n"
                "| Ứng viên | Step | Val Loss | Macro-F1 | Accuracy | F1 Trung tính | Invalid |\n"
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n"
                + "\n".join(ep_lines)
            )

    note_block = f"\n> [!NOTE]\n> {skipped_note}\n" if skipped_note else ""

    md = f"""# Kết quả khảo sát quy mô mô hình (Bước 20): Qwen2.5 với cùng kỹ thuật QLoRA trên UIT-VSFC

**Giao thức đã khóa trước khi chạy:** [20_model_scale_protocol.md](20_model_scale_protocol.md) · **Cùng dữ liệu v1, cùng tokenizer (khớp SHA-256 100%), cùng NF4 double quant BF16, cùng LoRA `r=8, α=16`, 7 module, `lr=1e-4`, `2×8`, 3 epoch, seed 42, chọn epoch trên Validation và đánh giá Test MỘT LẦN DUY NHẤT.**
{note_block}
---

## 1. Kết quả trên UIT-VSFC Validation (`N = 1.583`)

| Mô hình & Phương pháp | Macro-F1 | Accuracy | Weighted-F1 | F1 Trung tính | Không hợp lệ | Thông lượng (mẫu/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(val_rows)}

{f"{chr(10)}{chr(10)}".join(cand_sections)}

---

## 2. Đánh giá cuối cùng trên UIT-VSFC Test (`N = 3.166`, một lần duy nhất mỗi mô hình)

| Mô hình & Phương pháp | Macro-F1 | Accuracy | Weighted-F1 | F1 Trung tính | Không hợp lệ | Thông lượng (mẫu/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(test_rows)}

![Macro-F1 theo quy mô mô hình trên Validation và Test](../figures/37_model_scale_macro_f1.png)

---

## 3. Phân tích ghép cặp trên Test (`N = 3.166`, bootstrap 10.000 lần seed 42, McNemar chính xác 2 phía)

| Cặp so sánh (`B − A`) | Δ Macro-F1 (điểm %) | CI 95% Bootstrap | Cải thiện / Suy giảm (Ròng) | McNemar `p` (2 phía) |
| --- | ---: | :---: | :---: | ---: |
{chr(10).join(paired_rows)}

---

## 4. So sánh chi phí huấn luyện, VRAM, dung lượng adapter và tốc độ suy luận

| Mô hình | Block | Tham số nền | Tham số trainable (%) | Thời gian 3 epoch | VRAM đỉnh train alloc / res (MiB) | Adapter FP32 | Thông lượng Test (ZS → QLoRA) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(cost_rows)}

![Chi phí huấn luyện, VRAM, adapter và thông lượng theo quy mô](../figures/38_model_scale_cost.png)

---

## 5. Nhận xét chính và giới hạn

- **Lợi ích của QLoRA tăng vọt khi quy mô mô hình nền giảm:** Ở chế độ Zero-shot, chất lượng phân loại tiếng Việt phụ thuộc rất mạnh vào quy mô mô hình (`24,92% → 61,51% → 69,32%` Macro-F1 trên Test); đặc biệt `Qwen2.5-0.5B-Instruct` sinh tới `502` đầu ra sai định dạng trên Test (`233` trên Validation) và dự đoán `0` mẫu `Tích cực`. Sau khi tinh chỉnh QLoRA (`r=8`, 7 module, `< 1%` tham số), cả ba quy mô đều đạt `0` đầu ra sai định dạng và hội tụ lên cùng vùng chất lượng cao trên Test (**`83,66%`**, **`83,52%`**, **`84,06%`**), mang lại bước nhảy tương ứng **`+58,73`**, **`+22,01`** và **`+14,74` điểm Macro-F1** (mọi CI 95% đều nằm hoàn toàn phía trên `0`).
- **So sánh ghép cặp với E1-3B trên Test:** Hiệu Macro-F1 của `E1-1.5B − E1-3B` là **`−0,5311` điểm** (CI 95% `[−2,0864; +1,0392]`, McNemar `p = 0,396`) và của `E1-0.5B − E1-3B` là **`−0,3971` điểm** (CI 95% `[−2,2389; +1,4663]`, McNemar `p = 0,151`). Trên 1 seed (`42`), chưa có bằng chứng thống kê cho thấy 3B vượt trội rõ rệt hơn 1.5B hay 0.5B về Macro-F1 sau khi đã tinh chỉnh QLoRA cho bài toán phân loại đóng UIT-VSFC (Accuracy vẫn tăng nhẹ đơn điệu theo quy mô: `93,65% → 93,87% → 94,13%`).
- **Đánh đổi chi phí và thông lượng:** Giảm quy mô từ 3B xuống 1.5B và 0.5B giúp giảm đơn điệu **VRAM đỉnh allocated** (`4.403,7 → 3.093,3 → 1.942,2 MiB`), **dung lượng adapter** (`57,16 → 35,27 → 16,82 MiB`), **thời gian huấn luyện 3 epoch** (`165,28 → 144,63 → 120,28 phút`), đồng thời tăng mạnh **thông lượng suy luận QLoRA trên Test** (`7,97 → 11,48 → 14,94 mẫu/giây`). Lưu ý hai hiện tượng kỹ thuật đáng chú ý: (1) ở `0.5B`, QLoRA suy luận nhanh hơn chính Base Zero-shot (`14,94` vs `12,74 mẫu/giây`) vì Base Zero-shot sinh `502` chuỗi lỗi kéo dài tới `16` token trong khi QLoRA luôn dừng đúng ở `4` token; (2) `peak_reserved` của bộ cấp phát bộ nhớ đệm PyTorch ở `1.5B` (`5.556 MiB`) cao hơn `3B` (`5.176 MiB`) do phân mảnh cache động trong phiên huấn luyện 3 epoch, trong khi bộ nhớ tensor thực dùng (`peak_allocated`) vẫn tăng chặt theo quy mô (`1.942 → 3.093 → 4.404 MiB`).
- **Giới hạn:** Thực nghiệm sử dụng **1 seed (`42`)** trên một họ mô hình (`Qwen2.5-Instruct`) và một bộ dữ liệu phân loại câu ngắn (`UIT-VSFC`); chênh lệch năng lực giữa `0.5B`, `1.5B` và `3B` có thể thể hiện rõ hơn ở các tác vụ sinh phức tạp hoặc lập luận dài.
"""
    report_path.write_text(md, encoding="utf-8")
    return report_path


def run_generate_report(*, skipped_note: str | None = None) -> dict[str, Any]:
    from src.utils.experiment import _encode

    records: list[dict[str, Any]] = []
    for k in ("0_5b", "1_5b"):
        rec = _collect_scale_record(k)
        if rec is not None:
            records.append(rec)
    records.append(_collect_3b_record())

    SCALE_RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    summary_file = SCALE_RESULTS_ROOT / "model_scale_summary.json"
    summary_file.write_text(
        _encode({"schema_version": 1, "scales": [r["scale_key"] for r in records], "records": records}),
        encoding="utf-8",
    )
    figs = plot_model_scale_figures(records, ROOT / "figures")
    rep = build_scale_report(records, report_path=ROOT / "reports/20_model_scale_results.md", skipped_note=skipped_note)
    return {
        "summary_file": summary_file.relative_to(ROOT).as_posix(),
        "figures": figs,
        "report": rep.relative_to(ROOT).as_posix(),
        "scales_included": [r["scale_key"] for r in records],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=("1_5b", "0_5b"), default="1_5b")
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
    parser.add_argument("--skipped-note", type=str, default=None)
    args = parser.parse_args(argv)

    if args.candidate_worker_step is not None:
        _eval_candidate_worker(args.scale, args.candidate_worker_step, args.worker_adapter_dir.resolve(), args.worker_out_dir.resolve())
        return
    if args.test_worker is not None:
        _eval_test_worker(args.scale, args.test_worker, args.worker_adapter_dir.resolve(), args.worker_out_dir.resolve())
        return

    if args.dry_run:
        out = run_dry_run(args.scale)
    elif args.smoke_test:
        out = run_smoke_test(args.scale)
    elif args.eval_zero_shot_val:
        out = run_eval_zero_shot_val(args.scale)
    elif args.train:
        out = run_train_scale(args.scale, resume=False)
    elif args.resume:
        out = run_train_scale(args.scale, resume=True)
    elif args.eval_candidates:
        out = run_eval_candidates(args.scale)
    elif args.eval_test:
        out = run_eval_test_once(args.scale)
    else:
        out = run_generate_report(skipped_note=args.skipped_note)
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
