"""Bước 15.8–15.9: Kiểm thử GPU cho E1 theo tiến trình con cô lập RAM/VRAM giữa mỗi lần nạp mô hình."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WORK_DIR = ROOT / "results/smoke_e1_gpu"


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


def _gpu_smi() -> dict[str, float]:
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


def _cleanup_gpu() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _mem_report() -> dict[str, Any]:
    import psutil
    import torch

    ram = psutil.virtual_memory()
    info: dict[str, Any] = {
        "ram_avail_mib": round(ram.available / 2**20, 2),
        "ram_total_mib": round(ram.total / 2**20, 2),
        "process_rss_mib": round(psutil.Process().memory_info().rss / 2**20, 2),
    }
    if torch.cuda.is_initialized():
        free_b, total_b = torch.cuda.mem_get_info(0)
        info.update(
            cuda_allocated_mib=round(torch.cuda.memory_allocated(0) / 2**20, 2),
            cuda_reserved_mib=round(torch.cuda.memory_reserved(0) / 2**20, 2),
            cuda_peak_allocated_mib=round(torch.cuda.max_memory_allocated(0) / 2**20, 2),
            cuda_peak_reserved_mib=round(torch.cuda.max_memory_reserved(0) / 2**20, 2),
            cuda_free_mib=round(free_b / 2**20, 2),
            cuda_total_mib=round(total_b / 2**20, 2),
        )
    info.update(_gpu_smi())
    return info


def _phase_15_8_train(work_dir: Path) -> None:
    import torch
    from src.data.collators import TrainingCollator
    from src.data.processed import load_processed
    from src.e1_config import load_e1
    from src.models.qwen_qlora import load_model
    from src.training.checkpoint import save_candidate_adapter, verify_directory_checksums
    from src.training.loop import TrainingLoop, update_window
    from src.training.validation import evaluate_validation_loss
    from src.utils.reproducibility import seed_everything

    config = load_e1()
    data = load_processed(config, root=ROOT)

    seed_everything(config.experiment.seed, deterministic=False)
    torch.cuda.manual_seed_all(config.experiment.seed)

    before_load = _mem_report()
    t0 = perf_counter()
    loaded = load_model(config, "training")
    load_seconds = perf_counter() - t0
    after_load = _mem_report()
    model_stats = asdict(loaded.stats)
    dtype_changes_count = len(loaded.dtype_changes)

    lengths = [data.train[i]["sequence_length"] for i in range(len(data.train))]
    top16_pos = sorted(range(len(lengths)), key=lambda i: (lengths[i], -i), reverse=True)[:16]
    ordered_pos = list(reversed(top16_pos))
    assert lengths[ordered_pos[-1]] == 246
    collate = TrainingCollator(config)
    micro_batches = [collate([data.train[p] for p in ordered_pos[i:i + 2]]) for i in range(0, 16, 2)]
    assert micro_batches[-1]["input_ids"].size(1) == 246

    loop = TrainingLoop(config, loaded.model, run_id="smoke-15-8", strict_v1=True)
    step_logs: list[dict[str, Any]] = []
    for step_idx in range(1, 4):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(0)
        start = perf_counter()
        metrics = update_window(
            loop.model, loop.optimizer, loop.scheduler, loop.manifest, micro_batches, config, strict_v1=True
        )
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        mem = _mem_report()
        step_logs.append({
            "step": step_idx,
            "elapsed_seconds": round(elapsed, 4),
            "widths": list(metrics.widths),
            "loss": metrics.loss,
            "grad_norm_before": metrics.grad_norm_before,
            "grad_norm_after": metrics.grad_norm_after,
            "lr_used": metrics.learning_rate_used,
            "lr_next": metrics.learning_rate_next,
            "supervised_tokens": metrics.supervised_tokens,
            **mem,
        })
        print(json.dumps({"phase": "15.8_step", **step_logs[-1]}), flush=True)

    val_lengths = [data.validation[i]["sequence_length"] for i in range(len(data.validation))]
    val_top8_pos = sorted(range(len(val_lengths)), key=lambda i: val_lengths[i], reverse=True)[:8]
    val_subset = [data.validation[i] for i in sorted(val_top8_pos)]
    val_refs = {row["original_index"]: data.validation_labels[row["original_index"]] for row in val_subset}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(0)
    val_res = evaluate_validation_loss(loop.model, val_subset, val_refs, config, strict_v1=False)
    val_mem = _mem_report()
    assert loop.model.training is True and loop.model.config.use_cache is False

    cand_root = work_dir / "tmp_15_8_adapter"
    if cand_root.exists():
        shutil.rmtree(cand_root)
    cand_dir = save_candidate_adapter(
        cand_root, loop.model, config, epoch=1, global_step=3, validation_loss=val_res.loss, run_id="smoke-15-8"
    )
    verify_directory_checksums(cand_dir)

    out = {
        "gpu_name": torch.cuda.get_device_name(0),
        "load_seconds": round(load_seconds, 4),
        "before_load": before_load,
        "after_load": after_load,
        "model_stats": model_stats,
        "dtype_changes_count": dtype_changes_count,
        "width_246_steps": step_logs,
        "validation_loss_smoke": {
            "samples": val_res.samples,
            "batches": val_res.batches,
            "max_length": val_res.max_length,
            "supervised_tokens": val_res.supervised_tokens,
            "loss": val_res.loss,
            "elapsed_seconds": round(val_res.elapsed_seconds, 4),
            "memory": val_mem,
        },
        "adapter_dir": str(cand_dir),
    }
    (work_dir / "step_15_8_train.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


def _phase_15_8_infer(work_dir: Path) -> None:
    import torch
    from transformers import AutoTokenizer
    from src.data.processed import load_processed
    from src.e1_config import load_e1
    from src.models.qwen_qlora import load_model
    from src.training.validation import evaluate_generation
    from src.utils.reproducibility import seed_everything

    config = load_e1()
    data = load_processed(config, root=ROOT)
    train_info = json.loads((work_dir / "step_15_8_train.json").read_text(encoding="utf-8"))
    cand_dir = Path(train_info["adapter_dir"])

    tokenizer = AutoTokenizer.from_pretrained(
        config.model.tokenizer_id,
        revision=config.model.tokenizer_revision,
        cache_dir=str(ROOT / ".cache/huggingface/hub"),
        local_files_only=True,
        trust_remote_code=False,
    )
    val_lengths = [data.validation[i]["sequence_length"] for i in range(len(data.validation))]
    val_top8_pos = sorted(range(len(val_lengths)), key=lambda i: val_lengths[i], reverse=True)[:8]
    val_subset = [data.validation[i] for i in sorted(val_top8_pos)]
    val_refs = {row["original_index"]: data.validation_labels[row["original_index"]] for row in val_subset}

    seed_everything(config.experiment.seed, deterministic=False)
    torch.cuda.manual_seed_all(config.experiment.seed)
    inf_loaded = load_model(
        config,
        "inference",
        adapter_dir=cand_dir,
        metadata={
            "model_id": config.model.model_id,
            "model_revision": config.model.model_revision,
            "research_hash": config.research_hash(),
        },
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(0)
    gen_res = evaluate_generation(
        inf_loaded.model, tokenizer, val_subset, val_refs, config, official=False, strict_v1=False
    )
    gen_mem = _mem_report()
    out = {
        "samples": len(gen_res.predictions),
        "invalid_count": gen_res.metrics["invalid_count"],
        "accuracy": gen_res.metrics["accuracy"],
        "macro_f1": gen_res.metrics["macro_f1"],
        "generate_seconds": round(gen_res.generate_seconds, 4),
        "audit": gen_res.audit,
        "memory": gen_mem,
    }
    (work_dir / "step_15_8_infer.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"phase": "15.8_infer_ok", **out}), flush=True)


def _phase_15_9_cont(work_dir: Path) -> None:
    import torch
    from src.data.processed import load_processed
    from src.e1_config import load_e1
    from src.models.qwen_qlora import load_model
    from src.training.checkpoint import save_training_checkpoint
    from src.training.loop import TrainingLoop, trainable_parameters
    from src.utils.reproducibility import seed_everything

    config = load_e1()
    data = load_processed(config, root=ROOT)

    ckpt_dir = work_dir / "tmp_15_9_ckpts"
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)

    seed_everything(config.experiment.seed, deterministic=False)
    torch.cuda.manual_seed_all(config.experiment.seed)
    loaded_a = load_model(config, "training")
    loop_a = TrainingLoop(config, loaded_a.model, run_id="smoke-15-9-cont", strict_v1=True)
    step3_a: dict[str, Any] = {}

    def cb_a(name, state, fields):
        if name == "optimizer_step":
            if state.global_step == 2:
                save_training_checkpoint(ckpt_dir, loop_a, state, keep_latest=2)
            elif state.global_step == 3:
                step3_a.update(
                    loss=fields["loss"],
                    grad_norm_before=fields["grad_norm_before"],
                    grad_norm_after=fields["grad_norm_after"],
                    lr_used=fields["learning_rate_used"],
                    lr_next=fields["learning_rate_next"],
                    offset=state.sampler.offset,
                    samples=state.samples,
                    permutation_sha256=state.sampler.permutation_sha256,
                )

    loop_a.run(data.train, cb_a, stop_requested=lambda: loop_a.state.global_step == 3)
    params_a = {name: p.detach().cpu().clone() for name, p in trainable_parameters(loop_a.model)}
    moments_a = {
        name: {
            "exp_avg": loop_a.optimizer.state[p]["exp_avg"].detach().cpu().clone(),
            "exp_avg_sq": loop_a.optimizer.state[p]["exp_avg_sq"].detach().cpu().clone(),
        }
        for name, p in trainable_parameters(loop_a.model)
    }
    torch.save({"params": params_a, "moments": moments_a}, work_dir / "tmp_15_9_cont.pt")
    (work_dir / "step_15_9_cont.json").write_text(json.dumps(step3_a, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"phase": "15.9_cont_ok", **step3_a}), flush=True)


def _phase_15_9_resume(work_dir: Path) -> None:
    import torch
    from src.data.processed import load_processed
    from src.e1_config import load_e1
    from src.models.qwen_qlora import load_model
    from src.training.checkpoint import find_latest_valid_checkpoint, load_checkpoint_into_loop, restore_rng_state
    from src.training.loop import TrainingLoop, trainable_parameters
    from src.utils.reproducibility import seed_everything

    TOLERANCES = {
        "loss_abs_diff": 1e-3,
        "grad_norm_abs_diff": 1e-2,
        "param_max_abs_diff": 1e-4,
        "moment_max_abs_diff": 1e-4,
    }
    config = load_e1()
    data = load_processed(config, root=ROOT)
    ckpt_dir = work_dir / "tmp_15_9_ckpts"
    step3_a = json.loads((work_dir / "step_15_9_cont.json").read_text(encoding="utf-8"))
    ref_tensors = torch.load(work_dir / "tmp_15_9_cont.pt", map_location="cpu", weights_only=False)
    params_a, moments_a = ref_tensors["params"], ref_tensors["moments"]

    seed_everything(config.experiment.seed + 999, deterministic=False)
    torch.cuda.manual_seed_all(config.experiment.seed + 999)
    latest = find_latest_valid_checkpoint(ckpt_dir, config)
    assert latest.global_step == 2

    loaded_b = load_model(
        config,
        "resume",
        adapter_dir=latest.directory / "adapter",
        metadata={
            "model_id": config.model.model_id,
            "model_revision": config.model.model_revision,
            "research_hash": config.research_hash(),
        },
    )
    loop_b = TrainingLoop(config, loaded_b.model, run_id="smoke-15-9-resume", strict_v1=True, requires_restore=True)
    _, rng_state = load_checkpoint_into_loop(latest.directory, loop_b)
    restore_rng_state(rng_state)

    step3_b: dict[str, Any] = {}

    def cb_b(name, state, fields):
        if name == "optimizer_step" and state.global_step == 3:
            step3_b.update(
                loss=fields["loss"],
                grad_norm_before=fields["grad_norm_before"],
                grad_norm_after=fields["grad_norm_after"],
                lr_used=fields["learning_rate_used"],
                lr_next=fields["learning_rate_next"],
                offset=state.sampler.offset,
                samples=state.samples,
                permutation_sha256=state.sampler.permutation_sha256,
            )

    loop_b.run(data.train, cb_b, stop_requested=lambda: loop_b.state.global_step == 3)
    params_b = {name: p.detach().cpu().clone() for name, p in trainable_parameters(loop_b.model)}
    moments_b = {
        name: {
            "exp_avg": loop_b.optimizer.state[p]["exp_avg"].detach().cpu().clone(),
            "exp_avg_sq": loop_b.optimizer.state[p]["exp_avg_sq"].detach().cpu().clone(),
        }
        for name, p in trainable_parameters(loop_b.model)
    }

    assert step3_a["offset"] == step3_b["offset"] == 48
    assert step3_a["permutation_sha256"] == step3_b["permutation_sha256"]
    assert step3_a["lr_used"] == step3_b["lr_used"] and step3_a["lr_next"] == step3_b["lr_next"]

    loss_diff = abs(step3_a["loss"] - step3_b["loss"])
    grad_before_diff = abs(step3_a["grad_norm_before"] - step3_b["grad_norm_before"])
    grad_after_diff = abs(step3_a["grad_norm_after"] - step3_b["grad_norm_after"])
    param_max_diff = max((params_a[k] - params_b[k]).abs().max().item() for k in params_a)
    exp_avg_max_diff = max((moments_a[k]["exp_avg"] - moments_b[k]["exp_avg"]).abs().max().item() for k in moments_a)
    exp_avg_sq_max_diff = max(
        (moments_a[k]["exp_avg_sq"] - moments_b[k]["exp_avg_sq"]).abs().max().item() for k in moments_a
    )
    moment_max_diff = max(exp_avg_max_diff, exp_avg_sq_max_diff)

    passed = (
        loss_diff <= TOLERANCES["loss_abs_diff"]
        and grad_before_diff <= TOLERANCES["grad_norm_abs_diff"]
        and param_max_diff <= TOLERANCES["param_max_abs_diff"]
        and moment_max_diff <= TOLERANCES["moment_max_abs_diff"]
    )
    result = {
        "status": "passed" if passed else "failed",
        "tolerances": TOLERANCES,
        "continuous_step3": step3_a,
        "resumed_step3": step3_b,
        "diffs": {
            "loss_abs_diff": loss_diff,
            "grad_norm_before_abs_diff": grad_before_diff,
            "grad_norm_after_abs_diff": grad_after_diff,
            "param_max_abs_diff": param_max_diff,
            "exp_avg_max_abs_diff": exp_avg_max_diff,
            "exp_avg_sq_max_abs_diff": exp_avg_sq_max_diff,
            "moment_max_abs_diff": moment_max_diff,
        },
        "exact_order_and_lr_match": True,
    }
    (work_dir / "step_15_9.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"phase": "15.9_resume_ok", **result}), flush=True)
    if not passed:
        raise RuntimeError(f"Đối chiếu resume GPU vượt dung sai: {result['diffs']}")


def _run_child(phase: str, work_dir: Path) -> None:
    cmd = [sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()), "--phase", phase,
           "--work-dir", str(work_dir)]
    subprocess.run(cmd, cwd=ROOT, check=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("all", "15.8-train", "15.8-infer", "15.9-cont", "15.9-resume"),
                        default="all")
    parser.add_argument("--work-dir", type=Path, default=WORK_DIR)
    args = parser.parse_args(argv)

    _set_offline_env()
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    if args.phase == "15.8-train":
        _phase_15_8_train(work_dir)
        return
    if args.phase == "15.8-infer":
        _phase_15_8_infer(work_dir)
        return
    if args.phase == "15.9-cont":
        _phase_15_9_cont(work_dir)
        return
    if args.phase == "15.9-resume":
        _phase_15_9_resume(work_dir)
        return

    # Chế độ all: mỗi lần nạp Qwen chạy trong tiến trình con riêng để thu hồi 100% CPU RSS và VRAM.
    for phase in ("15.8-train", "15.8-infer", "15.9-cont", "15.9-resume"):
        _run_child(phase, work_dir)

    # Dọn dẹp thư mục tạm sau khi đối chiếu xong.
    for temp_name in ("tmp_15_8_adapter", "tmp_15_9_ckpts", "tmp_15_9_cont.pt"):
        p = work_dir / temp_name
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        elif p.is_file():
            p.unlink(missing_ok=True)

    from src.e1_config import load_e1
    step_15_8 = {
        **json.loads((work_dir / "step_15_8_train.json").read_text(encoding="utf-8")),
        "generation_smoke": json.loads((work_dir / "step_15_8_infer.json").read_text(encoding="utf-8")),
        "status": "passed",
    }
    step_15_8.pop("adapter_dir", None)
    step_15_9 = json.loads((work_dir / "step_15_9.json").read_text(encoding="utf-8"))
    summary = {"research_hash": load_e1().research_hash(), "step_15_8": step_15_8, "step_15_9": step_15_9}
    (work_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"event": "completed", **summary}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
