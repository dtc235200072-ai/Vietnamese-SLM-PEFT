"""Bước 15.10–15.11: Chạy và khôi phục huấn luyện chính thức E1 QLoRA trên UIT-VSFC v1."""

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

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACTS = ROOT / "adapters/e1_uit_vsfc_qwen3b_qlora_nf4"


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


def _gpu_smi() -> dict[str, float] | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi", "-i", "0", "--format=csv,noheader,nounits",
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


def _verify_gpu_and_ram(config) -> dict[str, Any]:
    import psutil
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Huấn luyện E1 yêu cầu CUDA trên cuda:0.")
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
        "nvml": _gpu_smi(),
    }


def _update_manifest(
    artifacts_dir: Path,
    *,
    config,
    run_id: str,
    parent_run_id: str | None,
    group: str,
    final_step: int,
    finished: bool,
    validation_losses: dict[int, float],
    candidate_dirs: dict[int, Path],
    elapsed_seconds: float,
    precheck: dict[str, Any],
) -> Path:
    manifest_path = artifacts_dir / "training_manifest.json"
    history: list[dict[str, Any]] = []
    if manifest_path.is_file():
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(old.get("runs"), list):
                history = old["runs"]
        except Exception:
            pass
    history.append({
        "run_id": run_id,
        "parent_run_id": parent_run_id,
        "group": group,
        "final_step": final_step,
        "finished": finished,
        "elapsed_seconds": round(elapsed_seconds, 3),
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    })
    payload = {
        "schema_version": 1,
        "experiment_id": config.experiment.experiment_id,
        "protocol_version": config.experiment.protocol_version,
        "research_hash": config.research_hash(),
        "dataset_fingerprint": config.experiment.dataset_fingerprint,
        "latest_run_id": run_id,
        "finished": finished,
        "final_step": final_step,
        "total_optimizer_steps": config.experiment.plan.total_optimizer_steps,
        "validation_losses": {str(k): v for k, v in sorted(validation_losses.items())},
        "candidates": {str(k): str(v.relative_to(artifacts_dir).as_posix()) for k, v in sorted(candidate_dirs.items())},
        "precheck": precheck,
        "runs": history,
    }
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true", help="Bắt đầu phiên huấn luyện E1 mới từ bước 0.")
    mode.add_argument("--resume", action="store_true", help="Khôi phục từ checkpoint hợp lệ gần nhất trong artifacts-dir.")
    parser.add_argument("--group", choices=("smoke", "E1"), default="E1", help="Nhóm thực nghiệm ghi vào ExperimentRun.")
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS, help="Thư mục lưu checkpoints/ và candidates/.")
    parser.add_argument("--stop-after-steps", type=int, default=None, help="Tùy chọn dừng an toàn sau global_step chỉ định.")
    args = parser.parse_args(argv)

    _set_offline_env()
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    import torch
    from src.data.processed import load_processed
    from src.e1_config import load_e1
    from src.models.qwen_qlora import load_model
    from src.training.pipeline import preflight_e1_cpu, run_training_session
    from src.utils.reproducibility import seed_everything

    config = load_e1()
    artifacts_dir = args.artifacts_dir.resolve()

    if args.run and (artifacts_dir / "checkpoints/latest.json").exists():
        raise FileExistsError(
            f"Đã có checkpoint trong {artifacts_dir}. Hãy dùng --resume hoặc chỉ định --artifacts-dir khác."
        )

    # Bước 15.10: Kiểm định CPU trước khi chạm CUDA.
    audit = preflight_e1_cpu(config, root=ROOT)
    print(json.dumps({"event": "preflight_cpu_ok", "research_hash": audit["research_hash"],
                      "train_samples": audit["train_samples"],
                      "validation_samples": audit["validation_samples"]}, ensure_ascii=False), flush=True)

    precheck = _verify_gpu_and_ram(config)
    print(json.dumps({"event": "preflight_gpu_ok", **precheck}, ensure_ascii=False), flush=True)

    data = load_processed(config, root=ROOT)

    # Hỗ trợ Ctrl+C dừng an toàn tại ranh giới optimizer step kế tiếp.
    stop_flag = {"requested": False}

    def _on_sigint(signum, frame):
        if stop_flag["requested"]:
            raise KeyboardInterrupt
        stop_flag["requested"] = True
        print(json.dumps({"event": "safe_stop_requested"}), flush=True)

    signal.signal(signal.SIGINT, _on_sigint)

    seed_everything(config.experiment.seed, deterministic=False)
    torch.cuda.manual_seed_all(config.experiment.seed)

    def model_factory(adapter_dir: Path | None):
        mode_name = "training" if adapter_dir is None else "resume"
        meta = None if adapter_dir is None else {
            "model_id": config.model.model_id,
            "model_revision": config.model.model_revision,
            "research_hash": config.research_hash(),
        }
        loaded = load_model(config, mode_name, adapter_dir=adapter_dir, metadata=meta)
        print(json.dumps({
            "event": "model_loaded",
            "mode": mode_name,
            "trainable_parameters": loaded.stats.trainable,
            "trainable_percent": round(loaded.stats.trainable_percent, 6),
            "dtype_changes": len(loaded.dtype_changes),
            "nvml": _gpu_smi(),
        }, ensure_ascii=False), flush=True)
        return loaded.model

    # Theo dõi bước dừng theo --stop-after-steps nếu được chỉ định.
    step_counter = {"latest": 0}
    target_step = args.stop_after_steps

    # Bọc stop_requested để kiểm tra cả Ctrl+C và số bước mục tiêu.
    def should_stop() -> bool:
        if stop_flag["requested"]:
            return True
        if target_step is not None:
            latest_ptr = artifacts_dir / "checkpoints/latest.json"
            if latest_ptr.is_file():
                try:
                    if json.loads(latest_ptr.read_text(encoding="utf-8")).get("global_step", 0) >= target_step:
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
            group=args.group,
            resume_from=(artifacts_dir / "checkpoints") if args.resume else None,
            stop_requested=should_stop,
            strict_v1=True,
        )
    finally:
        _cleanup_gpu()

    elapsed = perf_counter() - t_start
    manifest_path = _update_manifest(
        artifacts_dir,
        config=config,
        run_id=out.run_id,
        parent_run_id=out.parent_run_id,
        group=args.group,
        final_step=out.final_state.global_step,
        finished=out.final_state.finished,
        validation_losses=out.validation_losses,
        candidate_dirs=out.candidate_dirs,
        elapsed_seconds=elapsed,
        precheck=precheck,
    )
    print(json.dumps({
        "event": "session_finished",
        "run_id": out.run_id,
        "parent_run_id": out.parent_run_id,
        "final_step": out.final_state.global_step,
        "finished": out.final_state.finished,
        "validation_losses": out.validation_losses,
        "candidate_steps": sorted(out.candidate_dirs),
        "elapsed_seconds": round(elapsed, 3),
        "manifest": str(manifest_path),
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
