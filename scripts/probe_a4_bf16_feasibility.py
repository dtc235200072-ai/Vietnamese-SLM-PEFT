"""Bước 19 (A4): Phép thử khả thi phần cứng LoRA BF16 không lượng tử hóa NF4 trên GPU 6 GiB.

- Chạy trong tiến trình con cô lập với timeout cứng 180 giây (3 phút).
- Chỉ nạp mô hình nền BF16 + gắn LoRA (r=8, alpha=16, 7 module) và thử tối đa 1 bước forward+backward.
- KHÔNG huấn luyện, KHÔNG đánh giá chất lượng. Ghi nhận bằng chứng khả thi phần cứng:
  OOM / SYSMEM_FALLBACK / FEASIBLE.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_OUT = ROOT / "results/peft_ablation/a4_bf16_feasibility.json"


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


def _mem_snapshot(include_cuda: bool = True) -> dict[str, Any]:
    import psutil

    vm = psutil.virtual_memory()
    proc = psutil.Process(os.getpid())
    info: dict[str, Any] = {
        "ram_total_gib": round(vm.total / 2**30, 3),
        "ram_available_gib": round(vm.available / 2**30, 3),
        "ram_used_gib": round((vm.total - vm.available) / 2**30, 3),
        "process_rss_mib": round(proc.memory_info().rss / 2**20, 2),
        "nvml": _nvml_snapshot(),
    }
    if include_cuda:
        import torch

        if torch.cuda.is_available() and torch.cuda.is_initialized():
            free_b, total_b = torch.cuda.mem_get_info(0)
            info["cuda"] = {
                "allocated_mib": round(torch.cuda.memory_allocated(0) / 2**20, 2),
                "reserved_mib": round(torch.cuda.memory_reserved(0) / 2**20, 2),
                "peak_allocated_mib": round(torch.cuda.max_memory_allocated(0) / 2**20, 2),
                "peak_reserved_mib": round(torch.cuda.max_memory_reserved(0) / 2**20, 2),
                "free_mib": round(free_b / 2**20, 2),
                "total_mib": round(total_b / 2**20, 2),
            }
    return info


def classify_a4_probe_result(
    *,
    oom_occurred: bool,
    timed_out: bool,
    completed_step: bool,
    peak_reserved_mib: float | None,
    nvml_total_mib: float | None,
    nvml_used_mib: float | None,
    step_seconds: float | None,
    ram_drop_gib: float | None,
    rss_increase_mib: float | None,
) -> tuple[str, str]:
    """Phân loại kết quả phép thử A4 thành OOM, SYSMEM_FALLBACK hoặc FEASIBLE."""
    if oom_occurred:
        return "OOM", "Phát sinh CUDA OutOfMemoryError khi nạp nền BF16 hoặc thực hiện 1 bước forward+backward không lượng tử hóa."
    if timed_out:
        return "OOM", "Tiến trình chạm timeout cứng 180 giây (treo cấp phát/tràn bộ nhớ sang RAM chung trên GPU 6 GiB)."
    if not completed_step:
        return "OOM", "Không hoàn tất được 1 bước forward+backward BF16."

    # Kiểm tra dấu hiệu Windows WDDM CUDA Sysmem Fallback (tràn sang Shared GPU Memory / RAM hệ thống).
    reasons: list[str] = []
    if peak_reserved_mib is not None and nvml_total_mib is not None and peak_reserved_mib > nvml_total_mib * 0.96:
        reasons.append(f"CUDA peak_reserved ({peak_reserved_mib:.1f} MiB) vượt 96% tổng VRAM vật lý ({nvml_total_mib:.1f} MiB)")
    if nvml_used_mib is not None and nvml_total_mib is not None and nvml_used_mib >= nvml_total_mib * 0.95:
        reasons.append(f"NVML used ({nvml_used_mib:.1f} MiB) chạm trần VRAM vật lý ({nvml_total_mib:.1f} MiB)")
    if step_seconds is not None and step_seconds > 12.0:
        reasons.append(f"thời gian 1 micro-batch 2 mẫu chậm bất thường ({step_seconds:.2f}s so với ~0,6s ở QLoRA NF4)")
    if ram_drop_gib is not None and ram_drop_gib > 3.0 and (rss_increase_mib is not None and rss_increase_mib > 2500.0):
        reasons.append(f"RAM hệ thống giảm {ram_drop_gib:.2f} GiB / RSS tăng {rss_increase_mib:.0f} MiB cho thấy ánh xạ sang RAM chung")

    if reasons:
        return "SYSMEM_FALLBACK", "Chạy được tối đa 1 bước nhưng tràn sang RAM hệ thống (CUDA Sysmem Fallback): " + "; ".join(reasons) + "."
    return "FEASIBLE", "Nạp nền BF16 và hoàn tất 1 bước forward+backward trọn vẹn trong VRAM 6 GiB mà không có dấu hiệu tràn RAM chung."


def _run_worker(out_path: Path) -> None:
    _set_offline_env()
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    from src.data.collators import TrainingCollator
    from src.data.processed import load_processed
    from src.e1_config import load_e1
    from src.utils.reproducibility import seed_everything

    config = load_e1()
    data = load_processed(config, root=ROOT)
    # Lấy đúng 1 micro-batch 2 mẫu đầu tiên từ Train v1 để đo 1 bước forward+backward.
    collator = TrainingCollator(config)
    micro_batch = collator([data.train[0], data.train[1]])

    seed_everything(config.experiment.seed, deterministic=False)
    torch.cuda.set_device(0)
    torch.cuda.mem_get_info(0)
    torch.cuda.manual_seed_all(config.experiment.seed)
    torch.cuda.reset_peak_memory_stats(0)

    before = _mem_snapshot(include_cuda=True)
    record: dict[str, Any] = {
        "variant": "A4",
        "description": "Phép thử khả thi phần cứng: Qwen2.5-3B-Instruct BF16 + LoRA (r=8, alpha=16, 7 module) không lượng tử hóa NF4",
        "evidence_type": "hardware_feasibility_only_not_quality",
        "model_id": config.model.model_id,
        "model_revision": config.model.model_revision,
        "base_bf16_theoretical_mib": round(3_085_938_688 * 2 / 2**20, 2),
        "micro_batch_shape": list(micro_batch["input_ids"].shape),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "before": before,
        "stages": {},
        "oom_occurred": False,
        "oom_stage": None,
        "oom_error": None,
        "completed_step": False,
        "step_seconds": None,
        "load_base_seconds": None,
    }

    phase = "load_base_bf16"
    try:
        t0 = perf_counter()
        base = AutoModelForCausalLM.from_pretrained(
            config.model.model_id,
            revision=config.model.model_revision,
            cache_dir=str(ROOT / ".cache/huggingface/hub"),
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            use_kernels=False,
            dtype=torch.bfloat16,
            device_map={"": 0},
        )
        torch.cuda.synchronize()
        record["load_base_seconds"] = round(perf_counter() - t0, 3)
        record["stages"]["after_base_load"] = _mem_snapshot(include_cuda=True)

        phase = "attach_lora_and_checkpointing"
        base.config.use_cache = False
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        lora_cfg = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(config.experiment.lora.target_modules),
        )
        model = get_peft_model(base, lora_cfg)
        # Chuyển adapter sang FP32 giống chính sách E1.
        for name, p in model.named_parameters():
            if p.requires_grad:
                p.data = p.data.to(torch.float32)
        model.train()
        torch.cuda.synchronize()
        record["stages"]["after_lora_attach"] = _mem_snapshot(include_cuda=True)

        phase = "forward_backward_1_micro_batch"
        t_step = perf_counter()
        inputs = {k: v.to("cuda:0") for k, v in micro_batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**inputs).loss
        loss.backward()
        torch.cuda.synchronize()
        record["step_seconds"] = round(perf_counter() - t_step, 3)
        record["step_loss"] = round(float(loss.item()), 6)
        record["completed_step"] = True
        record["stages"]["after_1_step"] = _mem_snapshot(include_cuda=True)
    except torch.cuda.OutOfMemoryError as exc:
        record["oom_occurred"] = True
        record["oom_stage"] = phase
        record["oom_error"] = str(exc)[:500]
        record["stages"]["at_oom"] = _mem_snapshot(include_cuda=True)
    except Exception as exc:
        record["error_type"] = type(exc).__name__
        record["error_stage"] = phase
        record["error_message"] = str(exc)[:500]
        if "out of memory" in str(exc).lower():
            record["oom_occurred"] = True
            record["oom_stage"] = phase
            record["oom_error"] = str(exc)[:500]
        record["stages"]["at_error"] = _mem_snapshot(include_cuda=True)

    last_stage = (
        record["stages"].get("after_1_step")
        or record["stages"].get("after_lora_attach")
        or record["stages"].get("after_base_load")
        or record["stages"].get("at_oom")
        or before
    )
    peak_res = (last_stage.get("cuda") or {}).get("peak_reserved_mib")
    nvml_last = last_stage.get("nvml") or {}
    ram_drop = before["ram_available_gib"] - last_stage["ram_available_gib"]
    rss_inc = last_stage["process_rss_mib"] - before["process_rss_mib"]
    status, verdict = classify_a4_probe_result(
        oom_occurred=record["oom_occurred"],
        timed_out=False,
        completed_step=record["completed_step"],
        peak_reserved_mib=peak_res,
        nvml_total_mib=nvml_last.get("nvml_total_mib"),
        nvml_used_mib=nvml_last.get("nvml_used_mib"),
        step_seconds=record["step_seconds"],
        ram_drop_gib=ram_drop,
        rss_increase_mib=rss_inc,
    )
    record["classification"] = status
    record["verdict"] = verdict
    record["ram_drop_gib"] = round(ram_drop, 3)
    record["rss_increase_mib"] = round(rss_inc, 2)
    record["ended_at"] = datetime.now(timezone.utc).isoformat()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "event": "a4_probe_finished",
        "classification": status,
        "verdict": verdict,
        "oom_stage": record["oom_stage"],
        "load_base_seconds": record["load_base_seconds"],
        "step_seconds": record["step_seconds"],
        "peak_reserved_mib": peak_res,
        "nvml_used_mib": nvml_last.get("nvml_used_mib"),
        "ram_drop_gib": record["ram_drop_gib"],
    }, ensure_ascii=False, indent=2), flush=True)


def run_isolated_a4_probe(out_path: Path = DEFAULT_OUT, timeout_seconds: int = 180) -> dict[str, Any]:
    """Chạy tiến trình con cô lập cho A4 với timeout cứng (mặc định 180 giây = 3 phút)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    parent_before = _mem_snapshot(include_cuda=False)
    t0 = perf_counter()
    cmd = [
        sys.executable,
        "-B",
        "-X",
        "utf8",
        str(Path(__file__).resolve()),
        "--worker",
        "--out",
        str(out_path),
    ]
    try:
        proc = subprocess.run(cmd, cwd=ROOT, timeout=timeout_seconds, capture_output=True, text=True, encoding="utf-8", errors="replace")
        wall = round(perf_counter() - t0, 3)
        if out_path.is_file():
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            payload["parent_wall_seconds"] = wall
            payload["worker_returncode"] = proc.returncode
            out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            return payload
        raise RuntimeError(
            f"Tiến trình con A4 thoát bất thường (code={proc.returncode}) và không tạo kết quả JSON.\n"
            f"STDERR:\n{proc.stderr[-1200:]}"
        )
    except subprocess.TimeoutExpired:
        wall = round(perf_counter() - t0, 3)
        status, verdict = classify_a4_probe_result(
            oom_occurred=False,
            timed_out=True,
            completed_step=False,
            peak_reserved_mib=None,
            nvml_total_mib=None,
            nvml_used_mib=None,
            step_seconds=None,
            ram_drop_gib=None,
            rss_increase_mib=None,
        )
        payload = {
            "variant": "A4",
            "evidence_type": "hardware_feasibility_only_not_quality",
            "classification": status,
            "verdict": verdict,
            "timed_out": True,
            "timeout_seconds": timeout_seconds,
            "parent_before": parent_before,
            "parent_after": _mem_snapshot(include_cuda=False),
            "parent_wall_seconds": wall,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--timeout", type=int, default=180, help="Timeout cứng theo giây (mặc định 180s = 3 phút).")
    args = parser.parse_args(argv)

    if args.worker:
        _run_worker(args.out.resolve())
        return
    res = run_isolated_a4_probe(args.out.resolve(), timeout_seconds=args.timeout)
    print(json.dumps({
        "event": "a4_parent_done",
        "classification": res.get("classification"),
        "verdict": res.get("verdict"),
        "parent_wall_seconds": res.get("parent_wall_seconds"),
        "out": str(args.out),
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
