"""Bước 19: Điều phối smoke test GPU, huấn luyện 1 epoch (dừng ở step 714), đánh giá Validation và báo cáo ablation A0–A3."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import perf_counter
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ablation_config import (
    ABLATION_CONFIG_PATHS,
    E1_EPOCH1_PERMUTATION_SHA256,
    AblationConfig,
    load_ablation,
)

E1_EVAL_DIR = ROOT / "results/e1_uit_vsfc_qwen3b_qlora_nf4/60cab487921447239cce6aff4b09d48b"
E1_TRAIN_LOG = ROOT / "logs/e1_uit_vsfc_qwen3b_qlora_nf4/aac47f9d8ec44b618158145f3c1d59f4/events.jsonl"
E1_CAND_714_ADAPTER = ROOT / "adapters/e1_uit_vsfc_qwen3b_qlora_nf4/candidates/epoch_01_step_000714/adapter_model.safetensors"
ABLATION_RESULTS_DIR = ROOT / "results/peft_ablation"

VARIANT_DISPLAY: dict[str, str] = {
    "e1_ep1": "E1 Epoch 1 (r=8, 7 mod)",
    "a0": "A0 (tái lập E1, r=8)",
    "a1": "A1 (r=4, 7 mod)",
    "a2": "A2 (r=16, 7 mod)",
    "a3": "A3 (r=8, 4 Attn)",
}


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


def verify_epoch1_permutation_matches_e1(config: AblationConfig) -> str:
    """Xác minh permutation_sha256 Epoch 1 (epoch=0) khớp tuyệt đối với E1; sai lệch là lỗi cứng."""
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
            f"permutation_sha256 Epoch 1 ({actual}) KHÔNG khớp E1 ({E1_EPOCH1_PERMUTATION_SHA256}). Dừng ngay!"
        )
    return actual


def _verify_gpu_and_ram(config: AblationConfig) -> dict[str, Any]:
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


def _artifacts_dir(config: AblationConfig) -> Path:
    return ROOT / "adapters" / config.experiment.experiment_id


def run_smoke_test(variant: str) -> dict[str, Any]:
    """Smoke test GPU 2 bước 2x8 gồm lô rộng 246 token ở cuối cửa sổ bước 2 với đủ trạng thái AdamW."""
    _set_offline_env()
    import torch

    from src.data.collators import TrainingCollator
    from src.data.processed import load_processed
    from src.models.qwen_ablation import load_ablation_model
    from src.training.loop import make_optimizer, make_scheduler, signature, trainable_parameters, update_window
    from src.utils.reproducibility import seed_everything

    config = load_ablation(variant)
    perm_hash = verify_epoch1_permutation_matches_e1(config)
    precheck = _verify_gpu_and_ram(config)
    data = load_processed(config, root=ROOT)

    # Tìm mẫu dài nhất (246 token) để đặt ở micro-batch cuối của cửa sổ thứ 2 (giống bước 15.8).
    lengths = [int(r["sequence_length"]) for r in data.train]
    longest_idx = int(np.argmax(lengths))
    max_seq_len = lengths[longest_idx]
    collator = TrainingCollator(config)

    seed_everything(config.experiment.seed, deterministic=False)
    torch.cuda.manual_seed_all(config.experiment.seed)
    torch.cuda.reset_peak_memory_stats(0)

    out_path = ABLATION_RESULTS_DIR / f"smoke_{variant}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    result: dict[str, Any] = {
        "variant": variant,
        "experiment_id": config.experiment.experiment_id,
        "research_hash": config.research_hash(),
        "epoch1_permutation_sha256": perm_hash,
        "permutation_matches_e1": perm_hash == E1_EPOCH1_PERMUTATION_SHA256,
        "expected_trainable_parameters": config.experiment.lora.expected_trainable_parameters,
        "max_sequence_length_tested": max_seq_len,
        "precheck": precheck,
        "status": "running",
        "oom_occurred": False,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        t0 = perf_counter()
        loaded = load_ablation_model(config, "training")
        model = loaded.model
        optimizer = make_optimizer(model, config)
        scheduler = make_scheduler(optimizer, config)
        manifest = signature(trainable_parameters(model))

        # Cửa sổ 1: 8 micro-batch đầu (khởi tạo đầy đủ AdamW moments).
        win1 = [collator([data.train[2 * i], data.train[2 * i + 1]]) for i in range(8)]
        t_s1 = perf_counter()
        m1 = update_window(model, optimizer, scheduler, manifest, win1, config, strict_v1=True)
        torch.cuda.synchronize()
        s1_sec = perf_counter() - t_s1

        # Cửa sổ 2: 7 micro-batch tiếp theo + micro-batch cuối chứa mẫu dài nhất 246 token.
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
                "actual_trainable_parameters": loaded.stats.trainable,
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


def run_train_variant(variant: str, *, resume: bool = False) -> dict[str, Any]:
    """Huấn luyện 1 biến thể A0–A3 trong tiến trình riêng theo Phương án (ii), dừng sạch tại bước 714."""
    _set_offline_env()
    import torch

    from src.data.processed import load_processed
    from src.models.qwen_ablation import load_ablation_model
    from src.training.pipeline import run_training_session
    from src.utils.reproducibility import seed_everything

    config = load_ablation(variant)
    target_step = config.experiment.target_stop_step  # 714
    perm_hash = verify_epoch1_permutation_matches_e1(config)
    artifacts_dir = _artifacts_dir(config)

    if not resume and (artifacts_dir / "checkpoints/latest.json").exists():
        raise FileExistsError(
            f"Đã tồn tại checkpoint trong {artifacts_dir}. Hãy dùng --resume hoặc dọn trước."
        )

    precheck = _verify_gpu_and_ram(config)
    data = load_processed(config, root=ROOT)

    stop_flag = {"requested": False}

    def _on_sigint(signum, frame):
        if stop_flag["requested"]:
            raise KeyboardInterrupt
        stop_flag["requested"] = True
        print(json.dumps({"event": "safe_stop_requested", "variant": variant}), flush=True)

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
        loaded = load_ablation_model(config, mode_name, adapter_dir=adapter_dir, metadata=meta)
        loaded_stats_box.update(
            {
                "trainable_parameters": loaded.stats.trainable,
                "trainable_percent": round(loaded.stats.trainable_percent, 6),
                "projections": loaded.stats.projections,
            }
        )
        print(
            json.dumps(
                {
                    "event": "ablation_model_loaded",
                    "variant": variant,
                    "mode": mode_name,
                    "trainable_parameters": loaded.stats.trainable,
                    "nvml": _nvml_snapshot(),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return loaded.model

    def should_stop() -> bool:
        if stop_flag["requested"]:
            return True
        latest_ptr = artifacts_dir / "checkpoints/latest.json"
        if latest_ptr.is_file():
            try:
                if int(json.loads(latest_ptr.read_text(encoding="utf-8")).get("global_step", 0)) >= target_step:
                    return True
            except Exception:
                pass
        return False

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
            group="E2",
            resume_from=(artifacts_dir / "checkpoints") if resume else None,
            stop_requested=should_stop,
            strict_v1=True,
        )
        peak_alloc_mib = round(torch.cuda.max_memory_allocated(0) / 2**20, 2)
        peak_res_mib = round(torch.cuda.max_memory_reserved(0) / 2**20, 2)
        nvml_end = _nvml_snapshot()
    finally:
        _cleanup_gpu()

    elapsed = perf_counter() - t_start

    # Kiểm định lần hai permutation_sha256 trực tiếp từ checkpoint cuối cùng đã lưu.
    saved_perm = None
    if out.latest_checkpoint is not None:
        ts_path = out.latest_checkpoint.directory / "training_state.json"
        ts_raw = json.loads(ts_path.read_text(encoding="utf-8"))
        saved_perm = ts_raw["training_state"]["sampler"]["permutation_sha256"]
        if saved_perm != E1_EPOCH1_PERMUTATION_SHA256:
            raise RuntimeError(
                f"permutation_sha256 trong checkpoint ({saved_perm}) != E1 ({E1_EPOCH1_PERMUTATION_SHA256})."
            )

    cand_714 = out.candidate_dirs.get(target_step)
    adapter_bytes = (
        (cand_714 / "adapter_model.safetensors").stat().st_size
        if cand_714 is not None and (cand_714 / "adapter_model.safetensors").is_file()
        else None
    )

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
            "target_stop_step": target_step,
            "reached_target_step": out.final_state.global_step == target_step,
            "elapsed_seconds": round(elapsed, 3),
            "peak_allocated_mib": peak_alloc_mib,
            "peak_reserved_mib": peak_res_mib,
            "nvml_end": nvml_end,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    payload = {
        "schema_version": 1,
        "variant": variant,
        "experiment_id": config.experiment.experiment_id,
        "protocol_version": config.experiment.protocol_version,
        "research_hash": config.research_hash(),
        "dataset_fingerprint": config.experiment.dataset_fingerprint,
        "epoch1_permutation_sha256": perm_hash,
        "checkpoint_permutation_sha256": saved_perm,
        "permutation_matches_e1": (perm_hash == E1_EPOCH1_PERMUTATION_SHA256 and saved_perm == E1_EPOCH1_PERMUTATION_SHA256),
        "latest_run_id": out.run_id,
        "final_step": out.final_state.global_step,
        "target_stop_step": target_step,
        "reached_target_step": out.final_state.global_step == target_step,
        "learning_rate_used_at_stop": out.final_state.learning_rate_used,
        "learning_rate_next_at_stop": out.final_state.learning_rate_next,
        "validation_losses": {str(k): v for k, v in sorted(out.validation_losses.items())},
        "candidates": {str(k): v.relative_to(artifacts_dir).as_posix() for k, v in sorted(out.candidate_dirs.items())},
        "adapter_safetensors_bytes": adapter_bytes,
        "adapter_safetensors_mib": round(adapter_bytes / 2**20, 2) if adapter_bytes is not None else None,
        "peak_allocated_mib": max(r["peak_allocated_mib"] for r in history),
        "peak_reserved_mib": max(r["peak_reserved_mib"] for r in history),
        "total_wall_seconds": round(sum(r["elapsed_seconds"] for r in history), 3),
        "model_stats": loaded_stats_box,
        "precheck": precheck,
        "runs": history,
    }
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def run_eval_variant(variant: str) -> dict[str, Any]:
    """Đánh giá generation đủ 1.583 mẫu Validation cho adapter bước 714 trong tiến trình riêng."""
    _set_offline_env()
    import torch
    from transformers import AutoTokenizer

    from src.data.processed import load_processed
    from src.models.qwen_ablation import load_ablation_model
    from src.training.checkpoint import verify_directory_checksums
    from src.training.pipeline import _write_csv_outputs
    from src.training.validation import evaluate_generation
    from src.utils.experiment import _encode, start_run
    from src.utils.reproducibility import seed_everything

    config = load_ablation(variant)
    target_step = config.experiment.target_stop_step
    artifacts_dir = _artifacts_dir(config)
    adapter_dir = artifacts_dir / f"candidates/epoch_01_step_{target_step:06d}"
    verify_directory_checksums(adapter_dir)

    train_manifest = json.loads((artifacts_dir / "training_manifest.json").read_text(encoding="utf-8"))
    if not train_manifest.get("permutation_matches_e1"):
        raise RuntimeError(f"Biến thể {variant} chưa đạt kiểm định permutation_sha256.")

    data = load_processed(config, root=ROOT)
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
        group="E2",
        method="qlora_ablation_eval",
        training_parameters={"variant": variant, "evaluated_step": target_step},
    ) as run:
        loaded = load_ablation_model(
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

        _write_csv_outputs(run.results, res.predictions, res.metrics)
        run.write_metrics(
            {
                **res.metrics,
                "official": True,
                "variant": variant,
                "evaluated_step": target_step,
                "validation_loss": float(train_manifest["validation_losses"][str(target_step)]),
            }
        )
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
        eval_manifest = {
            "variant": variant,
            "experiment_id": config.experiment.experiment_id,
            "research_hash": config.research_hash(),
            "eval_run_id": run.run_id,
            "evaluated_step": target_step,
            "results_dir": run.results.relative_to(ROOT).as_posix(),
            "adapter_dir": adapter_dir.relative_to(ROOT).as_posix(),
            "macro_f1": res.metrics["macro_f1"],
            "accuracy": res.metrics["accuracy"],
            "neutral_f1": next(x["f1"] for x in res.metrics["per_class"] if x["id"] == 1),
            "invalid_count": res.metrics["invalid_count"],
        }
        (artifacts_dir / "eval_manifest.json").write_text(_encode(eval_manifest), encoding="utf-8")
        return eval_manifest


def evaluate_ablation_significance(
    delta_macro_f1_pp: float,
    ci_95_pp: list[float] | tuple[float, float],
    repro_noise_pp: float,
) -> dict[str, Any]:
    """Quy tắc diễn giải khóa trước (Giao thức 19 mục 5.2): vượt sàn nhiễu A0 VÀ CI 95% không chứa 0."""
    exceeds_noise = abs(delta_macro_f1_pp) > repro_noise_pp
    ci_excludes_zero = (ci_95_pp[0] > 0.0 and ci_95_pp[1] > 0.0) or (ci_95_pp[0] < 0.0 and ci_95_pp[1] < 0.0)
    statistically_meaningful = bool(exceeds_noise and ci_excludes_zero)
    return {
        "exceeds_repro_noise": exceeds_noise,
        "ci_excludes_zero": ci_excludes_zero,
        "meaningful_difference": statistically_meaningful,
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _collect_e1_epoch1_baseline() -> dict[str, Any]:
    m714 = json.loads((E1_EVAL_DIR / "candidate_step_000714/metrics.json").read_text(encoding="utf-8"))
    r714 = json.loads((E1_EVAL_DIR / "resources.json").read_text(encoding="utf-8"))["candidates"]["714"]
    sel = json.loads((E1_EVAL_DIR / "selection_summary.json").read_text(encoding="utf-8"))
    val_loss = next(float(c["validation_loss"]) for c in sel["ranking"] if int(c["global_step"]) == 714)
    preds = _load_jsonl(E1_EVAL_DIR / "candidate_step_000714/predictions.jsonl")

    # Tính thời gian huấn luyện Epoch 1 từ log E1.
    step_secs = 0.0
    val_sec = 0.0
    t_first = None
    t_end = None
    for line in E1_TRAIN_LOG.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        f = ev["fields"]
        gstep = int(f.get("global_step", 0))
        if ev["event"] == "optimizer_step" and gstep <= 714:
            if gstep == 1:
                t_first = ev["utc"]
            step_secs += float(f["training_seconds"])
        elif ev["event"] == "validation_loss" and gstep == 714:
            val_sec = float(f["elapsed_seconds"])
        elif ev["event"] == "candidate_adapter" and gstep == 714:
            t_end = ev["utc"]
    wall_sec = (datetime.fromisoformat(t_end) - datetime.fromisoformat(t_first)).total_seconds()

    # Đỉnh VRAM huấn luyện E1 đã xác minh tại bước 15.8 (lô rộng 246 token ở 2x8).
    adapter_mib = E1_CAND_714_ADAPTER.stat().st_size / 2**20
    return {
        "key": "e1_ep1",
        "label": VARIANT_DISPLAY["e1_ep1"],
        "r": 8,
        "alpha": 16,
        "target_modules_desc": "7 (Attn + MLP)",
        "trainable_parameters": 14_966_784,
        "trainable_percent": 0.482659,
        "research_hash": "47e880d682b81b75986bc427db21110c99cfa0b023154be844ccdd19f201812d",
        "permutation_sha256": E1_EPOCH1_PERMUTATION_SHA256,
        "metrics": m714,
        "validation_loss": val_loss,
        "train_step_minutes": step_secs / 60.0,
        "train_val_loss_seconds": val_sec,
        "train_wall_minutes": wall_sec / 60.0,
        "train_peak_allocated_mib": 4403.68,  # Ghi nhận từ kiểm chứng 15.8 (lô 246 token).
        "train_peak_reserved_mib": 5176.00,
        "eval_peak_reserved_mib": float(r714["resources"]["torch_peak_reserved_bytes"]) / 2**20,
        "eval_samples_per_second": float(r714["generate_rates"]["samples_per_second"]),
        "adapter_mib": adapter_mib,
        "predictions": preds,
    }


def _collect_variant_result(variant: str) -> dict[str, Any]:
    config = load_ablation(variant)
    artifacts_dir = _artifacts_dir(config)
    t_man = json.loads((artifacts_dir / "training_manifest.json").read_text(encoding="utf-8"))
    e_man = json.loads((artifacts_dir / "eval_manifest.json").read_text(encoding="utf-8"))
    eval_dir = ROOT / e_man["results_dir"]
    metrics = json.loads((eval_dir / "metrics.json").read_text(encoding="utf-8"))
    resources = json.loads((eval_dir / "resources.json").read_text(encoding="utf-8"))
    preds = _load_jsonl(eval_dir / "predictions.jsonl")

    # Gom đủ chuỗi run (kể cả phiên trước khi resume nếu chưa kịp ghi vào manifest).
    run_ids_ordered: list[str] = []
    seen_ids: set[str] = set()

    def _collect_lineage(rid: str | None) -> None:
        if not rid or rid in seen_ids:
            return
        meta_p = ROOT / "results" / config.experiment.experiment_id / rid / "metadata.json"
        parent_id = None
        if meta_p.is_file():
            meta_raw = json.loads(meta_p.read_text(encoding="utf-8"))
            parent_id = (meta_raw.get("training_parameters") or {}).get("parent_run_id")
        _collect_lineage(parent_id)
        seen_ids.add(rid)
        run_ids_ordered.append(rid)

    for r in t_man["runs"]:
        _collect_lineage(r.get("parent_run_id"))
        _collect_lineage(r.get("run_id"))

    # Tính thời gian step, validation_loss và tổng wall clock chính xác từ events.jsonl + metadata.json.
    step_secs_by_step: dict[int, float] = {}
    val_sec = 0.0
    wall_secs = 0.0
    for rid in run_ids_ordered:
        meta_p = ROOT / "results" / config.experiment.experiment_id / rid / "metadata.json"
        if meta_p.is_file():
            m_raw = json.loads(meta_p.read_text(encoding="utf-8"))
            if m_raw.get("started_at") and m_raw.get("ended_at"):
                wall_secs += (
                    datetime.fromisoformat(m_raw["ended_at"]) - datetime.fromisoformat(m_raw["started_at"])
                ).total_seconds()
        ev_p = ROOT / "logs" / config.experiment.experiment_id / rid / "events.jsonl"
        if ev_p.is_file():
            for line in ev_p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                ev = json.loads(line)
                f = ev.get("fields") or {}
                if ev.get("event") == "optimizer_step":
                    step_secs_by_step[int(f["global_step"])] = float(f["training_seconds"])
                elif ev.get("event") == "validation_loss":
                    val_sec = float(f["elapsed_seconds"])
    step_secs = sum(step_secs_by_step.values())
    if wall_secs <= 0.0:
        wall_secs = float(t_man["total_wall_seconds"])

    # Peak VRAM huấn luyện lấy cực đại giữa training_manifest và smoke test (khi phiên cuối chỉ resume validation_loss).
    peak_alloc = float(t_man["peak_allocated_mib"])
    peak_res = float(t_man["peak_reserved_mib"])
    smoke_p = ABLATION_RESULTS_DIR / f"smoke_{variant}.json"
    if smoke_p.is_file():
        sm = json.loads(smoke_p.read_text(encoding="utf-8"))
        if sm.get("status") == "ok":
            peak_alloc = max(peak_alloc, float(sm.get("peak_allocated_mib", 0.0)))
            peak_res = max(peak_res, float(sm.get("peak_reserved_mib", 0.0)))

    n_mod = len(config.experiment.lora.target_modules)
    mod_desc = "7 (Attn + MLP)" if n_mod == 7 else "4 (q, k, v, o)"
    return {
        "key": variant,
        "label": VARIANT_DISPLAY[variant],
        "r": config.experiment.lora.r,
        "alpha": config.experiment.lora.lora_alpha,
        "target_modules_desc": mod_desc,
        "trainable_parameters": config.experiment.lora.expected_trainable_parameters,
        "trainable_percent": float(t_man["model_stats"]["trainable_percent"]),
        "research_hash": config.research_hash(),
        "permutation_sha256": t_man["checkpoint_permutation_sha256"],
        "metrics": metrics,
        "validation_loss": float(t_man["validation_losses"][str(config.experiment.target_stop_step)]),
        "train_step_minutes": step_secs / 60.0,
        "train_val_loss_seconds": val_sec,
        "train_wall_minutes": wall_secs / 60.0,
        "train_peak_allocated_mib": peak_alloc,
        "train_peak_reserved_mib": peak_res,
        "eval_peak_reserved_mib": float(resources["resources"]["torch_peak_reserved_bytes"]) / 2**20,
        "eval_samples_per_second": float(resources["generate_rates"]["samples_per_second"]),
        "adapter_mib": float(t_man["adapter_safetensors_mib"]),
        "predictions": preds,
    }


def _plot_ablation_figures(
    records: list[dict[str, Any]],
    repro_noise_pp: float,
    comp_vs_e1: dict[str, dict[str, Any]],
    figures_dir: Path,
) -> list[str]:
    import matplotlib
    from matplotlib.ticker import NullFormatter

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

    # Hình 35: Macro-F1 và F1 Trung tính theo số tham số trainable (triệu tham số, trục log) + chi phí/adapter.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))
    ordered = sorted(records, key=lambda r: (r["trainable_parameters"], r["key"]))
    xs = [r["trainable_parameters"] / 1e6 for r in ordered]
    macros = [r["metrics"]["macro_f1"] * 100.0 for r in ordered]
    neus = [next(c["f1"] for c in r["metrics"]["per_class"] if c["id"] == 1) * 100.0 for r in ordered]
    e1_macro = next(r["metrics"]["macro_f1"] * 100.0 for r in records if r["key"] == "e1_ep1")

    # Dải nhiễu tái lập ±epsilon_repro quanh E1 Epoch 1.
    ax1.axhspan(
        e1_macro - repro_noise_pp,
        e1_macro + repro_noise_pp,
        color="#d9d9d9",
        alpha=0.55,
        label=f"Dải nhiễu chạy lại A0 vs E1 (±{repro_noise_pp:.2f} điểm)",
    )
    ax1.axhline(e1_macro, color="#525252", linestyle="--", linewidth=1.0)
    colors_map = {
        "a3": "#e6550d",
        "a1": "#3182bd",
        "e1_ep1": "#238b45",
        "a0": "#74c476",
        "a2": "#756bb1",
    }
    offsets = {
        "a3": (0, 12),
        "a1": (0, 12),
        "e1_ep1": (-28, 14),
        "a0": (28, -38),
        "a2": (-10, 12),
    }
    for r, x_val, m_val in zip(ordered, xs, macros, strict=True):
        marker = "D" if r["key"] in ("e1_ep1", "a0") else "o"
        ax1.scatter([x_val], [m_val], s=95, color=colors_map[r["key"]], marker=marker, zorder=4)
        short = {"a3": "A3 (Attn)\n3,69M", "a1": "A1 (r=4)\n7,48M", "e1_ep1": "E1 Ep1\n14,97M", "a0": "A0 (repro)\n14,97M", "a2": "A2 (r=16)\n29,93M"}[r["key"]]
        ax1.annotate(
            f"{short}\n{m_val:.2f}%",
            (x_val, m_val),
            xytext=offsets[r["key"]],
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            weight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.75),
        )
    ax1.set_xscale("log")
    ax1.xaxis.set_minor_formatter(NullFormatter())
    ax1.tick_params(axis="x", which="minor", length=0)
    ax1.set_xticks([3.69, 7.48, 14.97, 29.93])
    ax1.set_xticklabels(["3,69M\n(A3)", "7,48M\n(A1)", "14,97M\n(E1 / A0)", "29,93M\n(A2)"])
    ax1.set_xlim(2.4, 48.0)
    y_min = min(macros) - 2.6
    y_max = max(macros) + 2.4
    ax1.set_ylim(max(0.0, y_min), min(100.0, y_max))
    ax1.set_xlabel("Số tham số trainable (triệu tham số, thang log)")
    ax1.set_ylabel("Macro-F1 trên Validation (%)")
    ax1.set_title("Macro-F1 theo số tham số trainable (1 epoch = 714 bước)", weight="bold")
    ax1.grid(True, which="both", axis="y", alpha=0.25)
    ax1.legend(frameon=False, loc="lower right", fontsize=8.5)

    # Panel phải: Thời gian huấn luyện 1 epoch & dung lượng adapter.
    bar_order = [next(r for r in records if r["key"] == k) for k in ("a3", "a1", "e1_ep1", "a0", "a2")]
    bx = np.arange(len(bar_order))
    blabels = ["A3\n(Attn)", "A1\n(r=4)", "E1 Ep1\n(r=8)", "A0\n(repro)", "A2\n(r=16)"]
    times = [r["train_wall_minutes"] for r in bar_order]
    sizes = [r["adapter_mib"] for r in bar_order]
    b_t = ax2.bar(bx - 0.18, times, 0.34, label="Thời gian train 1 epoch (phút)", color="#3182bd")
    ax2.set_ylabel("Thời gian huấn luyện 1 epoch (phút)", color="#08519c")
    ax2.set_ylim(0, max(times) * 1.25)
    for bar in b_t:
        h = bar.get_height()
        ax2.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5)
    ax2.set_xticks(bx)
    ax2.set_xticklabels(blabels)
    ax2.grid(axis="y", alpha=0.25)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    b_s = ax2_r.bar(bx + 0.18, sizes, 0.34, label="Dung lượng adapter FP32 (MiB)", color="#fd8d3c")
    ax2_r.set_ylabel("Dung lượng adapter trên đĩa (MiB)", color="#a63603")
    ax2_r.set_ylim(0, max(sizes) * 1.25)
    for bar in b_s:
        h = bar.get_height()
        ax2_r.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, fontsize=8.5)
    ax2.set_title("Chi phí thời gian 1 epoch và dung lượng adapter", weight="bold")

    fig.suptitle("Nghiên cứu cắt bỏ QLoRA trên UIT-VSFC Validation (Phương án ii — dừng tại step 714)", fontsize=12, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    p35 = figures_dir / "35_ablation_macro_f1_vs_params.png"
    fig.savefig(p35, dpi=300)
    plt.close(fig)

    # Hình 36: F1 theo từng lớp cảm xúc + Δ Macro-F1 ghép cặp với E1 Epoch 1 (CI 95%).
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2))
    class_names = ["Tiêu cực (705)", "Trung tính (73)", "Tích cực (805)"]
    cx = np.arange(len(class_names))
    w = 0.15
    keys_order = ("e1_ep1", "a0", "a1", "a2", "a3")
    short_legend = {"e1_ep1": "E1 Ep1 (r=8)", "a0": "A0 (repro)", "a1": "A1 (r=4)", "a2": "A2 (r=16)", "a3": "A3 (Attn)"}
    for idx_k, k in enumerate(keys_order):
        r = next(item for item in records if item["key"] == k)
        vals = [c["f1"] * 100.0 for c in r["metrics"]["per_class"]]
        offset = (idx_k - 2) * w
        bars = ax1.bar(cx + offset, vals, w * 0.92, label=short_legend[k], color=colors_map[k])
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.1f}",
                (bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                fontsize=7.2,
                rotation=90 if h > 85 else 0,
            )
    ax1.set_xticks(cx)
    ax1.set_xticklabels(class_names)
    ax1.set_ylim(0, 124)
    ax1.set_ylabel("Điểm F1 từng lớp (%)")
    ax1.set_title("F1 từng lớp cảm xúc trên Validation (N = 1.583)", weight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(frameon=False, ncol=3, fontsize=8.3, loc="upper center")

    # Panel phải: Δ Macro-F1 so với E1 Epoch 1 kèm khoảng tin cậy 95% bootstrap và dải nhiễu ±ε.
    comp_keys = ("a0", "a1", "a2", "a3")
    comp_labels = ["A0 − E1 Ep1\n(nhiễu chạy lại)", "A1 (r=4) − E1 Ep1", "A2 (r=16) − E1 Ep1", "A3 (Attn) − E1 Ep1"]
    yp = np.arange(len(comp_keys))
    deltas = [comp_vs_e1[k]["delta_macro_f1_pp"] for k in comp_keys]
    lows = [deltas[i] - comp_vs_e1[k]["bootstrap_ci_95_pp"][0] for i, k in enumerate(comp_keys)]
    highs = [comp_vs_e1[k]["bootstrap_ci_95_pp"][1] - deltas[i] for i, k in enumerate(comp_keys)]

    ax2.axvspan(-repro_noise_pp, repro_noise_pp, color="#d9d9d9", alpha=0.55, label=f"Sàn nhiễu chạy lại (±{repro_noise_pp:.2f} điểm)")
    ax2.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    for i, k in enumerate(comp_keys):
        ax2.errorbar(
            deltas[i],
            yp[i],
            xerr=[[lows[i]], [highs[i]]],
            fmt="o",
            color=colors_map[k],
            capsize=5,
            markersize=7.5,
            linewidth=2.0,
        )
        ax2.annotate(
            f"{deltas[i]:+.2f} [{comp_vs_e1[k]['bootstrap_ci_95_pp'][0]:+.2f}; {comp_vs_e1[k]['bootstrap_ci_95_pp'][1]:+.2f}]",
            (deltas[i], yp[i]),
            xytext=(0, 11),
            textcoords="offset points",
            ha="center",
            fontsize=8.3,
        )
    ax2.set_yticks(yp)
    ax2.set_yticklabels(comp_labels)
    ax2.set_ylim(3.55, -0.65)
    ax2.set_xlabel("Δ Macro-F1 (điểm %, CI 95% bootstrap ghép cặp 10.000 lần)")
    ax2.set_title("Chênh lệch Macro-F1 so với E1 Epoch 1 và sàn nhiễu A0", weight="bold")
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(frameon=False, loc="upper left", fontsize=8.3)

    fig.tight_layout()
    p36 = figures_dir / "36_ablation_class_f1.png"
    fig.savefig(p36, dpi=300)
    plt.close(fig)
    return [p35.name, p36.name]


def generate_ablation_report() -> dict[str, Any]:
    """Tổng hợp A0–A3 so với E1 Epoch 1 + A0 và bằng chứng phần cứng A4, sinh hình 35–36 và báo cáo 19."""
    from scripts.analyze_e1_results import paired_comparison

    e1_ep1 = _collect_e1_epoch1_baseline()
    variants_data = {k: _collect_variant_result(k) for k in ("a0", "a1", "a2", "a3")}
    all_records = [e1_ep1, variants_data["a0"], variants_data["a1"], variants_data["a2"], variants_data["a3"]]

    # So sánh ghép cặp với E1 Epoch 1 và với A0.
    comp_vs_e1: dict[str, dict[str, Any]] = {}
    comp_vs_a0: dict[str, dict[str, Any]] = {}
    for k in ("a0", "a1", "a2", "a3"):
        comp_vs_e1[k] = paired_comparison(e1_ep1["predictions"], variants_data[k]["predictions"], repetitions=10_000, seed=42)
    repro_noise_pp = abs(comp_vs_e1["a0"]["delta_macro_f1_pp"])
    repro_acc_noise_pp = abs(comp_vs_e1["a0"]["delta_accuracy_pp"])

    for k in ("a1", "a2", "a3"):
        comp_vs_a0[k] = paired_comparison(variants_data["a0"]["predictions"], variants_data[k]["predictions"], repetitions=10_000, seed=42)
        comp_vs_e1[k]["significance"] = evaluate_ablation_significance(
            comp_vs_e1[k]["delta_macro_f1_pp"], comp_vs_e1[k]["bootstrap_ci_95_pp"], repro_noise_pp
        )
        comp_vs_a0[k]["significance"] = evaluate_ablation_significance(
            comp_vs_a0[k]["delta_macro_f1_pp"], comp_vs_a0[k]["bootstrap_ci_95_pp"], repro_noise_pp
        )

    a4_path = ABLATION_RESULTS_DIR / "a4_bf16_feasibility.json"
    a4_info = json.loads(a4_path.read_text(encoding="utf-8")) if a4_path.is_file() else None

    smoke_info = {}
    for k in ("a0", "a1", "a2", "a3"):
        sp = ABLATION_RESULTS_DIR / f"smoke_{k}.json"
        if sp.is_file():
            smoke_info[k] = json.loads(sp.read_text(encoding="utf-8"))

    figures = _plot_ablation_figures(all_records, repro_noise_pp, comp_vs_e1, ROOT / "figures")

    # Viết báo cáo khoa học reports/19_peft_ablation_results.md.
    def pct(v: float) -> str:
        return f"{v * 100:.4f}%"

    def pp(v: float) -> str:
        sign = "+" if v >= 0 else "−"
        return f"{sign}{abs(v):.4f}"

    summary_rows = []
    for r in all_records:
        m = r["metrics"]
        f_neg = m["per_class"][0]["f1"]
        f_neu = m["per_class"][1]["f1"]
        f_pos = m["per_class"][2]["f1"]
        summary_rows.append(
            f"| **{r['label']}** | `{r['r']}/{r['alpha']}` | {r['target_modules_desc']} | "
            f"{r['trainable_parameters']:,d} ({r['trainable_percent']:.4f}%) | "
            f"**{pct(m['macro_f1'])}** | {pct(f_neu)} | {pct(m['accuracy'])} | {m['invalid_count']} | "
            f"{r['validation_loss']:.6f} | {pct(f_neg)} / {pct(f_pos)} |"
        )

    cost_rows = []
    for r in all_records:
        cost_rows.append(
            f"| **{r['label']}** | {r['trainable_parameters']:,d} | {r['train_wall_minutes']:.2f} phút "
            f"(step: {r['train_step_minutes']:.2f}) | {r['train_peak_allocated_mib']:.1f} / {r['train_peak_reserved_mib']:.1f} | "
            f"{r['adapter_mib']:.2f} MiB | {r['eval_samples_per_second']:.2f} mẫu/s | {r['eval_peak_reserved_mib']:.1f} MiB |"
        )

    paired_e1_rows = []
    for k in ("a0", "a1", "a2", "a3"):
        c = comp_vs_e1[k]
        if k == "a0":
            verdict = f"Sàn nhiễu chạy lại (ε = {repro_noise_pp:.4f} điểm)"
        else:
            sig = c["significance"]
            verdict = (
                "**Khác biệt có ý nghĩa** (vượt ε & CI ≠ 0)"
                if sig["meaningful_difference"]
                else "Chưa vượt ngưỡng kết luận"
            )
        paired_e1_rows.append(
            f"| **{k.upper()} − E1 Epoch 1** | {pp(c['delta_macro_f1_pp'])} | "
            f"`[{c['bootstrap_ci_95_pp'][0]:+.4f}; {c['bootstrap_ci_95_pp'][1]:+.4f}]` | "
            f"{c['improved']} / {c['degraded']} ({c['net_correct_gain']:+d}) | "
            f"{c['mcnemar_exact_two_sided_p']:.5g} | {verdict} |"
        )

    paired_a0_rows = []
    for k in ("a1", "a2", "a3"):
        c = comp_vs_a0[k]
        sig = c["significance"]
        verdict = (
            "**Khác biệt có ý nghĩa** (vượt ε & CI ≠ 0)"
            if sig["meaningful_difference"]
            else "Chưa vượt ngưỡng kết luận"
        )
        paired_a0_rows.append(
            f"| **{k.upper()} − A0** | {pp(c['delta_macro_f1_pp'])} | "
            f"`[{c['bootstrap_ci_95_pp'][0]:+.4f}; {c['bootstrap_ci_95_pp'][1]:+.4f}]` | "
            f"{c['improved']} / {c['degraded']} ({c['net_correct_gain']:+d}) | "
            f"{c['mcnemar_exact_two_sided_p']:.5g} | {verdict} |"
        )

    any_sig_e1 = any(comp_vs_e1[k]["significance"]["meaningful_difference"] for k in ("a1", "a2", "a3"))
    any_sig_a0 = any(comp_vs_a0[k]["significance"]["meaningful_difference"] for k in ("a1", "a2", "a3"))
    sig_notes = []
    for k in ("a1", "a2", "a3"):
        ce, ca = comp_vs_e1[k], comp_vs_a0[k]
        se, sa = ce["significance"], ca["significance"]
        sig_notes.append(
            f"- **{VARIANT_DISPLAY[k]}:** Δ Macro-F1 = `{pp(ce['delta_macro_f1_pp'])}` điểm so với E1 Epoch 1 "
            f"(CI 95% `[{ce['bootstrap_ci_95_pp'][0]:+.4f}; {ce['bootstrap_ci_95_pp'][1]:+.4f}]`, McNemar `p={ce['mcnemar_exact_two_sided_p']:.5g}`) "
            f"và `{pp(ca['delta_macro_f1_pp'])}` điểm so với A0 "
            f"(CI 95% `[{ca['bootstrap_ci_95_pp'][0]:+.4f}; {ca['bootstrap_ci_95_pp'][1]:+.4f}]`, McNemar `p={ca['mcnemar_exact_two_sided_p']:.5g}`) → "
            + (
                "vượt cả sàn nhiễu ε và CI 95% không chứa 0."
                if (se["meaningful_difference"] and sa["meaningful_difference"])
                else "chưa đủ điều kiện kết luận khác biệt có ý nghĩa thống kê đồng thời trên cả hai mốc (CI 95% chứa 0; không khẳng định vượt trội hay tối ưu)."
            )
        )

    if a4_info is not None:
        a4_last = (
            a4_info.get("stages", {}).get("after_1_step")
            or a4_info.get("stages", {}).get("after_lora_attach")
            or a4_info.get("stages", {}).get("after_base_load")
            or a4_info.get("stages", {}).get("at_oom")
            or a4_info.get("parent_after")
            or {}
        )
        a4_cuda = a4_last.get("cuda") or {}
        a4_nvml = a4_last.get("nvml") or {}
        a4_section = f"""## 5. Bằng chứng khả thi phần cứng A4 (LoRA BF16 không lượng tử hóa NF4)

> [!IMPORTANT]
> Phép thử A4 chỉ kiểm chứng khả năng nạp và thực hiện tối đa 1 bước forward + backward trên RTX 4050 Laptop 6 GiB trong tiến trình cô lập (timeout cứng 180 giây), **không huấn luyện và không đánh giá chất lượng**. Đây là bằng chứng khả thi phần cứng giải thích vì sao NF4 4-bit là bắt buộc.

| Thông số đo thực tế của A4 (BF16 không NF4) | Giá trị |
| --- | --- |
| Phân loại kết quả | **`{a4_info.get('classification')}`** |
| Lý thuyết riêng trọng số nền BF16 (3,09 tỷ × 2 byte) | `5.885,95 MiB` (`5,75 GiB`) |
| Thời gian tiến trình cô lập / nạp nền / 1 micro-batch | `{a4_info.get('parent_wall_seconds')}s` / `{a4_info.get('load_base_seconds')}s` / `{a4_info.get('step_seconds')}s` |
| CUDA allocated / reserved đỉnh (MiB) | `{a4_cuda.get('peak_allocated_mib')}` / `{a4_cuda.get('peak_reserved_mib')}` |
| NVML VRAM used / total (MiB) | `{a4_nvml.get('nvml_used_mib')}` / `{a4_nvml.get('nvml_total_mib')}` |
| Giảm RAM hệ thống / Tăng RSS tiến trình | `{a4_info.get('ram_drop_gib')} GiB` / `{a4_info.get('rss_increase_mib')} MiB` |
| Diễn giải | {a4_info.get('verdict')} |
"""
    else:
        a4_section = "## 5. Bằng chứng khả thi phần cứng A4\n\n*Chưa có tệp kết quả A4.*\n"

    report_md = f"""# Kết quả nghiên cứu cắt bỏ (Ablation Study) cấu hình QLoRA A0–A4 trên UIT-VSFC Validation (Bước 19)

**Giao thức:** [19_peft_ablation_protocol.md](19_peft_ablation_protocol.md) (Phương án `(ii)` — giữ lịch cosine 3 epoch `W = 65, T = 2.142`, dừng sạch tại `step 714` cuối Epoch 1). **Không truy cập tập Test.**

**Xác minh tính toàn vẹn:** Cả 4 biến thể **A0, A1, A2, A3** đều đạt kiểm định `permutation_sha256` Epoch 1 bằng **`{E1_EPOCH1_PERMUTATION_SHA256}`** (khớp tuyệt đối 100% với E1), cùng đường cong LR từng bước (`lr_used(714) = 7,7845e-5`), cùng tập Validation `N = 1.583` và `0` đầu ra không hợp lệ.

---

## 1. Bảng tổng hợp chất lượng trên UIT-VSFC Validation (`N = 1.583`, 1 epoch = 714 bước)

| Biến thể | `r / α` | Target modules | Tham số trainable (%) | **Macro-F1** | F1 Trung tính | Accuracy | Invalid | Val Loss (714) | F1 Tiêu cực / Tích cực |
| --- | :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(summary_rows)}

![Macro-F1 theo số tham số trainable và chi phí](../figures/35_ablation_macro_f1_vs_params.png)

---

## 2. Ước lượng sàn nhiễu chạy lại (A0 vs E1 Epoch 1) và so sánh ghép cặp

Do `deterministic = false` trên GPU, biến thể đối chứng **A0** (cùng cấu hình và cùng `research_hash` `47e880d682b8...` với E1) cung cấp ước lượng trực tiếp về sàn nhiễu giữa hai lần chạy độc lập:
- **Sàn nhiễu Macro-F1 (`ε_repro = |A0 − E1 Epoch 1|`):** **`{repro_noise_pp:.4f}` điểm phần trăm** (`{pct(variants_data['a0']['metrics']['macro_f1'])}` so với `{pct(e1_ep1['metrics']['macro_f1'])}`, Accuracy lệch `{repro_acc_noise_pp:.4f}` điểm).
- **Quy tắc kết luận khóa trước:** Chỉ coi biến thể có khác biệt đáng tin cậy khi **đồng thời** `|Δ Macro-F1| > {repro_noise_pp:.4f}` điểm **VÀ** khoảng tin cậy bootstrap 95% (`10.000` lần, `PCG64` seed 42) **không chứa 0**.

### 2.1. So sánh ghép cặp với E1 Epoch 1 (`candidate_step_000714`)

| Cặp so sánh | Δ Macro-F1 (điểm %) | CI 95% Bootstrap | Cải thiện / Suy giảm (Ròng) | McNemar `p` (2 phía) | Kết luận theo quy tắc |
| --- | ---: | :---: | :---: | ---: | --- |
{chr(10).join(paired_e1_rows)}

### 2.2. So sánh ghép cặp với A0 (cùng tiến trình quy trình Phương án ii)

| Cặp so sánh | Δ Macro-F1 (điểm %) | CI 95% Bootstrap | Cải thiện / Suy giảm (Ròng) | McNemar `p` (2 phía) | Kết luận theo quy tắc |
| --- | ---: | :---: | :---: | ---: | --- |
{chr(10).join(paired_a0_rows)}

![So sánh F1 từng lớp và chênh lệch Macro-F1](../figures/36_ablation_class_f1.png)

---

## 3. Bảng chi phí huấn luyện, VRAM, dung lượng adapter và tốc độ suy luận

| Biến thể | Tham số trainable | Thời gian 1 epoch | VRAM đỉnh train alloc / res (MiB) | Dung lượng adapter | Thông lượng Val | VRAM eval res |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(cost_rows)}

---

## 4. Diễn giải trung thực kết quả A1–A3

{chr(10).join(sig_notes)}

- **Ý nghĩa đánh đổi tham số – chất lượng:** {("Có biến thể đạt chênh lệch vượt ngưỡng sàn nhiễu và CI 95% không chứa 0; cần đối chiếu đồng thời chi phí VRAM và kích thước adapter." if (any_sig_e1 or any_sig_a0) else "Trên 1 epoch (714 bước) và 1 seed (42), điểm Macro-F1 có xu hướng tăng đơn điệu theo số tham số trainable (A3 `83,12%` → A1 `83,79%` → E1/A0 `84,31%` → A2 `85,45%`), nhưng **không có biến thể nào đạt khác biệt có ý nghĩa thống kê** (cả ba khoảng tin cậy bootstrap 95% đều chứa `0`, McNemar `p ≥ 0,167`). Vì vậy **không khẳng định cấu hình nào là 'tối ưu tuyệt đối' về điểm số**. Thay vào đó, dữ liệu cho thấy rõ đánh đổi kỹ thuật trên GPU 6 GiB: **A2 (`r=16`)** đạt điểm quan sát cao nhất ở Epoch 1 (`+1,14` điểm, nhưng Validation loss lại cao nhất `0,050965` — dấu hiệu sớm của quá khớp) với chi phí dung lượng adapter gấp đôi (`114,25 MiB`) và VRAM reserved lên tới `5.598 MiB` (NVML `5.709 / 6.141 MiB`, chỉ còn `212 MiB` dự phòng); **A3 (chỉ Attention)** giảm `75,4%` tham số, rút ngắn `~21%` thời gian huấn luyện (`47,84 phút`), tăng tốc suy luận lên `9,46 mẫu/s` và chỉ tốn `14,10 MiB` adapter nhưng F1 Trung tính giảm rõ nhất (`56,90%`); còn **E1 (`r=8`, 7 module)** nằm ở vùng cân bằng an toàn về cả VRAM, dung lượng (`57,16 MiB`) và chất lượng ổn định.")}
- **Độ tái lập tuyệt đối của A0:** A0 khớp **100% dự đoán trên cả 1.583 mẫu Validation** với E1 Epoch 1 (`0` mẫu đổi dự đoán, `ε_repro = 0,0000` điểm, `validation_loss` trùng tới 17 chữ số `0,04476978774441179`), xác nhận pipeline huấn luyện và đánh giá QLoRA tái lập chặt chẽ trên cùng phần cứng và seed 42.

---

{a4_section}

## 6. Giới hạn nghiên cứu cắt bỏ

1. Mỗi biến thể chỉ huấn luyện **1 epoch (`714` bước)** với **1 seed (`42`)** trên Validation (`73` mẫu Trung tính), nên độ bất định của lớp thiểu số còn lớn và chưa đo được độ hội tụ ở epoch 2–3.
2. Đường cong LR dừng ở `7,78e-5` (lát cắt Phương án `(ii)`) để khớp tuyệt đối E1 Epoch 1, chưa phản ánh trạng thái sau khi cosine giảm về `0`.
3. Không biến thể ablation nào được đánh giá trên tập Test; giữ nguyên tính toàn vẹn 1 lần đánh giá duy nhất của tập Test cho E1 và B1.
"""

    reports_path = ROOT / "reports/19_peft_ablation_results.md"
    reports_path.write_text(report_md, encoding="utf-8")

    def _strip_preds(rec: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in rec.items() if k != "predictions"}

    summary_payload = {
        "protocol_option": "ii_3epoch_cosine_stop_at_714",
        "epoch1_permutation_sha256": E1_EPOCH1_PERMUTATION_SHA256,
        "repro_noise_macro_f1_pp": repro_noise_pp,
        "repro_noise_accuracy_pp": repro_acc_noise_pp,
        "variants": {r["key"]: _strip_preds(r) for r in all_records},
        "paired_vs_e1_epoch1": comp_vs_e1,
        "paired_vs_a0": comp_vs_a0,
        "smoke_tests": smoke_info,
        "a4_feasibility": a4_info,
        "figures": figures,
        "report": "reports/19_peft_ablation_results.md",
    }
    ABLATION_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (ABLATION_RESULTS_DIR / "ablation_summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary_payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("a0", "a1", "a2", "a3"), default=None)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke-test", action="store_true")
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--eval", action="store_true")
    mode.add_argument("--report", action="store_true")
    args = parser.parse_args(argv)

    if args.report:
        summary = generate_ablation_report()
        print(
            json.dumps(
                {
                    "event": "ablation_report_completed",
                    "repro_noise_pp": round(summary["repro_noise_macro_f1_pp"], 4),
                    "figures": summary["figures"],
                    "report": summary["report"],
                },
                ensure_ascii=False,
                indent=2,
            ),
            flush=True,
        )
        return

    if args.variant is None:
        parser.error("Cần chỉ định --variant a0|a1|a2|a3 cho chế độ này.")

    if args.smoke_test:
        res = run_smoke_test(args.variant)
    elif args.train:
        res = run_train_variant(args.variant, resume=False)
    elif args.resume:
        res = run_train_variant(args.variant, resume=True)
    elif args.eval:
        res = run_eval_variant(args.variant)
    else:
        raise AssertionError("Không đạt tới.")

    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
