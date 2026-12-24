"""Điều phối toàn bộ vòng đời E1: huấn luyện, Validation loss, checkpoint, resume và đánh giá 3 ứng viên."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

import torch
from torch import nn

from ..e1_config import E1Config, ROOT
from ..utils.experiment import ExperimentRun, _encode, start_run
from .checkpoint import (
    CheckpointMetadata,
    find_latest_valid_checkpoint,
    load_checkpoint_into_loop,
    restore_rng_state,
    save_candidate_adapter,
    save_training_checkpoint,
    verify_directory_checksums,
)
from .loop import TrainingLoop, TrainingState
from .validation import (
    CandidateRecord,
    GenerationEvalResult,
    SelectionSummary,
    ValidationLossResult,
    build_validation_loss_records,
    evaluate_generation,
    evaluate_validation_loss,
    make_generation_loader,
    select_best_candidate,
)


@dataclass(frozen=True)
class TrainingSessionOutput:
    """Tổng kết một phiên huấn luyện E1 (chạy mới hoặc resume)."""

    run_id: str
    parent_run_id: str | None
    final_state: TrainingState
    validation_losses: dict[int, float]
    candidate_dirs: dict[int, Path]
    latest_checkpoint: CheckpointMetadata | None


def _write_csv_outputs(folder: Path, predictions: list[dict[str, Any]], metrics: dict[str, Any]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "predictions.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for record in predictions:
            stream.write(_encode(record))
    with (folder / "confusion_matrix.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true/predicted", *metrics["column_labels"]])
        for name, values in zip(metrics["row_labels"], metrics["confusion_matrix"], strict=True):
            writer.writerow([name, *values])
    with (folder / "class_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "name", "precision", "recall", "f1", "support"])
        writer.writeheader()
        writer.writerows(metrics["per_class"])


def _query_gpu_telemetry() -> dict[str, Any]:
    """Đọc tên GPU và bộ nhớ CUDA hiện hành nếu CUDA đã được khởi tạo, không tự kích hoạt CUDA."""
    if not torch.cuda.is_initialized():
        return {"gpu_name": None, "cuda_free_bytes": None, "cuda_total_bytes": None}
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    return {
        "gpu_name": torch.cuda.get_device_name(0),
        "cuda_free_bytes": int(free_bytes),
        "cuda_total_bytes": int(total_bytes),
    }


def run_training_session(
    config: E1Config,
    train_dataset: Sequence[Mapping[str, Any]],
    validation_dataset: Sequence[Mapping[str, Any]],
    validation_labels: Mapping[int, int],
    *,
    model_factory: Callable[[Path | None], nn.Module],
    storage_root: Path,
    artifacts_dir: Path,
    group: str = "smoke",
    run_id: str | None = None,
    resume_from: Path | None = None,
    stop_requested: Callable[[], bool] = lambda: False,
    strict_v1: bool = True,
    load_adapter_for_non_peft: bool = False,
) -> TrainingSessionOutput:
    """Chạy một phiên huấn luyện E1 trọn vẹn có ExperimentRun, Validation loss và checkpoint nguyên tử.

    - `artifacts_dir` chứa `checkpoints/` và `candidates/` dùng chung giữa phiên gốc và phiên resume.
    - Mỗi phiên luôn tạo một `run_id` mới dưới `storage_root/results/` và `storage_root/logs/`.
    """
    checkpoints_dir = artifacts_dir / "checkpoints"
    candidates_dir = artifacts_dir / "candidates"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    candidates_dir.mkdir(parents=True, exist_ok=True)

    resume_meta: CheckpointMetadata | None = None
    adapter_dir: Path | None = None
    if resume_from is not None:
        if resume_from.is_dir() and (resume_from / "COMPLETE").is_file():
            resume_meta = find_latest_valid_checkpoint(resume_from.parent, config)
            if resume_meta.directory != resume_from:
                # Nếu caller chỉ định thẳng một thư mục checkpoint cụ thể, xác minh đúng thư mục đó.
                from .checkpoint import _verify_saved_checkpoint_contents
                resume_meta = _verify_saved_checkpoint_contents(resume_from, config)
        else:
            resume_meta = find_latest_valid_checkpoint(resume_from, config)
        adapter_dir = resume_meta.directory / "adapter"

    exp = config.experiment
    training_params = {
        "protocol_version": exp.protocol_version,
        "max_epochs": exp.training.max_epochs,
        "micro_batch_size": exp.training.micro_batch_size,
        "gradient_accumulation_steps": exp.training.gradient_accumulation_steps,
        "learning_rate": exp.optimizer.learning_rate,
        "lora_r": exp.lora.r,
        "lora_alpha": exp.lora.lora_alpha,
        "resumed_from_step": None if resume_meta is None else resume_meta.global_step,
        "parent_run_id": None if resume_meta is None else resume_meta.run_id,
    }

    with start_run(
        config,
        root=storage_root,
        group=group,
        run_id=run_id,
        method=exp.method,
        training_parameters=training_params,
    ) as run:
        model = model_factory(adapter_dir)
        loop = TrainingLoop(
            config,
            model,
            run.run_id,
            strict_v1=strict_v1,
            requires_restore=resume_meta is not None,
        )

        validation_losses: dict[int, float] = {}
        candidate_dirs: dict[int, Path] = {}
        latest_ckpt: CheckpointMetadata | None = resume_meta
        step_history: list[dict[str, Any]] = []
        val_history: list[dict[str, Any]] = []
        checkpoint_count = 0

        if resume_meta is not None:
            loaded_meta, rng_state = load_checkpoint_into_loop(
                resume_meta.directory,
                loop,
                load_adapter_for_non_peft=load_adapter_for_non_peft,
            )
            validation_losses = {int(k): float(v) for k, v in loaded_meta.validation_losses.items()}
            candidate_dirs = {int(k): Path(v) for k, v in loaded_meta.exported_candidates.items()}
            run.event(
                "resumed",
                parent_run_id=loaded_meta.run_id,
                global_step=loaded_meta.global_step,
                epoch=loaded_meta.epoch,
                checksums_sha256=loaded_meta.checksums_sha256,
            )
            # Khôi phục RNG sau cùng theo mục 10 giao thức E1.
            restore_rng_state(rng_state)

        def on_event(name: str, state: TrainingState, fields: dict[str, Any]) -> None:
            nonlocal latest_ckpt, checkpoint_count
            if name == "optimizer_step":
                record = {
                    "epoch": state.sampler.epoch,
                    "global_step": state.global_step,
                    "loss": fields["loss"],
                    "grad_norm_before": fields["grad_norm_before"],
                    "grad_norm_after": fields["grad_norm_after"],
                    "learning_rate_used": fields["learning_rate_used"],
                    "learning_rate_next": fields["learning_rate_next"],
                    "samples": fields["samples"],
                    "supervised_tokens": fields["supervised_tokens"],
                    "non_padding_tokens": fields["non_padding_tokens"],
                    "padded_tokens": fields["padded_tokens"],
                    "training_seconds": fields["training_seconds"],
                    "samples_per_second": fields["samples_per_second"],
                }
                step_history.append(record)
                run.event("optimizer_step", **record)
            elif name == "summary":
                run.event(
                    "summary",
                    epoch=state.sampler.epoch,
                    global_step=state.global_step,
                    loss=fields["loss"],
                    supervised_tokens=fields["supervised_tokens"],
                )
                print(
                    f"[E1] step {state.global_step}/{exp.plan.total_optimizer_steps} "
                    f"(epoch {state.sampler.epoch + 1}/{exp.training.max_epochs}) "
                    f"loss_25={fields['loss']:.6f} lr={state.learning_rate_used:.2e}",
                    flush=True,
                )
            elif name == "loader_ready":
                run.event(
                    "loader_ready",
                    epoch=state.sampler.epoch,
                    global_step=state.global_step,
                    setup_seconds=fields["setup_seconds"],
                )
            elif name == "checkpoint":
                meta = save_training_checkpoint(
                    checkpoints_dir,
                    loop,
                    state,
                    validation_losses={str(k): v for k, v in validation_losses.items()},
                    exported_candidates={str(k): str(v.name) for k, v in candidate_dirs.items()},
                    keep_latest=exp.checkpoint.keep_latest,
                )
                latest_ckpt = meta
                checkpoint_count += 1
                run.event(
                    "checkpoint",
                    epoch=state.sampler.epoch,
                    global_step=state.global_step,
                    checksums_sha256=meta.checksums_sha256,
                )
                print(
                    f"[E1] checkpoint saved step={state.global_step} sha256={meta.checksums_sha256[:12]}",
                    flush=True,
                )
            elif name == "epoch_end":
                run.event("epoch_end", epoch=state.sampler.epoch, global_step=state.global_step)
            elif name == "validation_loss":
                val_res: ValidationLossResult = evaluate_validation_loss(
                    loop.model,
                    validation_dataset,
                    validation_labels,
                    config,
                    strict_v1=strict_v1,
                )
                validation_losses[state.global_step] = val_res.loss
                val_entry = {
                    "epoch": state.sampler.epoch + 1,
                    "global_step": state.global_step,
                    "loss": val_res.loss,
                    "samples": val_res.samples,
                    "batches": val_res.batches,
                    "supervised_tokens": val_res.supervised_tokens,
                    "real_tokens": val_res.real_tokens,
                    "max_length": val_res.max_length,
                    "setup_seconds": val_res.setup_seconds,
                    "elapsed_seconds": val_res.elapsed_seconds,
                }
                val_history.append(val_entry)
                run.event("validation_loss", **val_entry)
                print(
                    f"[E1] epoch {state.sampler.epoch + 1} validation_loss={val_res.loss:.6f} "
                    f"({val_res.elapsed_seconds:.1f}s)",
                    flush=True,
                )
            elif name == "candidate_adapter":
                if state.global_step not in validation_losses:
                    raise RuntimeError("Thiếu Validation loss trước khi xuất adapter ứng viên.")
                cand_path = save_candidate_adapter(
                    candidates_dir,
                    loop.model,
                    config,
                    epoch=state.sampler.epoch + 1,
                    global_step=state.global_step,
                    validation_loss=validation_losses[state.global_step],
                    run_id=state.run_id,
                    parent_run_id=state.parent_run_id,
                )
                candidate_dirs[state.global_step] = cand_path
                run.event(
                    "candidate_adapter",
                    epoch=state.sampler.epoch + 1,
                    global_step=state.global_step,
                    directory_name=cand_path.name,
                )
            elif name in ("training_end", "safe_stop"):
                run.event(name, epoch=state.sampler.epoch, global_step=state.global_step)
            elif name == "error":
                run.event(
                    "training_error",
                    epoch=state.sampler.epoch,
                    global_step=state.global_step,
                    error_type=fields.get("error_type"),
                    requires_restore=fields.get("requires_restore"),
                )

        final_state = loop.run(train_dataset, on_event, stop_requested=stop_requested)

        run.write_metrics({
            "official": group == "E1",
            "finished": final_state.finished,
            "global_step": final_state.global_step,
            "samples_processed": final_state.samples,
            "supervised_tokens_processed": final_state.supervised_tokens,
            "mean_train_loss": (
                final_state.loss_sum / final_state.supervised_tokens if final_state.supervised_tokens else None
            ),
            "validation_losses": {str(k): v for k, v in sorted(validation_losses.items())},
            "candidate_steps": sorted(candidate_dirs),
            "validation_history": val_history,
        })
        run.write_resources({
            "telemetry": _query_gpu_telemetry(),
            "steps_recorded": len(step_history),
            "checkpoints_saved_in_session": checkpoint_count,
            "total_training_seconds": sum(s["training_seconds"] for s in step_history),
            "total_validation_loss_seconds": sum(v["elapsed_seconds"] for v in val_history),
        })

        return TrainingSessionOutput(
            run_id=run.run_id,
            parent_run_id=final_state.parent_run_id,
            final_state=final_state,
            validation_losses=validation_losses,
            candidate_dirs=candidate_dirs,
            latest_checkpoint=latest_ckpt,
        )


def evaluate_epoch_candidates(
    config: E1Config,
    candidate_dirs: Mapping[int, Path],
    validation_losses: Mapping[int, float],
    validation_dataset: Sequence[Mapping[str, Any]],
    validation_labels: Mapping[int, int],
    *,
    inference_loader: Callable[[Path], tuple[nn.Module, Any]],
    output_dir: Path,
    official: bool = True,
    strict_v1: bool = True,
    require_all: bool = True,
) -> tuple[SelectionSummary, dict[int, GenerationEvalResult]]:
    """Đánh giá riêng từng adapter cuối epoch trên nền mới rồi chọn và xuất best_adapter."""
    eval_results: dict[int, GenerationEvalResult] = {}
    records: list[CandidateRecord] = []

    for rank_idx, step in enumerate(sorted(candidate_dirs), start=1):
        adapter_dir = candidate_dirs[step]
        verify_directory_checksums(adapter_dir)
        model, tokenizer = inference_loader(adapter_dir)
        try:
            result = evaluate_generation(
                model,
                tokenizer,
                validation_dataset,
                validation_labels,
                config,
                official=official,
                strict_v1=strict_v1,
            )
        finally:
            del model
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()

        eval_results[step] = result
        step_out = output_dir / f"candidate_step_{step:06d}"
        _write_csv_outputs(step_out, result.predictions, result.metrics)
        (step_out / "metrics.json").write_text(_encode(result.metrics), encoding="utf-8")
        (step_out / "audit.json").write_text(_encode(result.audit), encoding="utf-8")

        records.append(
            CandidateRecord(
                epoch=rank_idx,
                global_step=step,
                adapter_dir=adapter_dir.name,
                validation_loss=float(validation_losses[step]),
                metrics=result.metrics,
            )
        )

    summary = select_best_candidate(records, config, require_all=require_all)

    # Xuất bản sao best_adapter độc lập để phục vụ suy luận và đánh giá sau này.
    best_src = candidate_dirs[summary.best.global_step]
    best_dst = output_dir / "best_adapter"
    if best_dst.exists():
        shutil.rmtree(best_dst)
    shutil.copytree(best_src, best_dst)
    verify_directory_checksums(best_dst)

    summary_payload = {
        "research_hash": config.research_hash(),
        "selection_criteria": list(config.experiment.selection),
        "round_before_selection": config.experiment.round_before_selection,
        "deciding_criterion": summary.deciding_criterion,
        "best": asdict(summary.best),
        "final": asdict(summary.final),
        "ranking": [asdict(item) for item in summary.ranking],
    }
    (output_dir / "selection_summary.json").write_text(_encode(summary_payload), encoding="utf-8")
    return summary, eval_results


def preflight_e1_cpu(config: E1Config, *, root: Path = ROOT) -> dict[str, Any]:
    """Kiểm định toàn bộ đầu vào E1 trên CPU (v1, fingerprint, snapshot, hai luồng Validation)."""
    from ..data.processed import load_processed
    from ..models.qwen_qlora import check_snapshot

    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA không được khởi tạo trước preflight CPU.")

    folder = root / config.dataset.processed_dir
    checksums_path = folder / config.dataset.checksums_path
    with checksums_path.open("rb") as stream:
        actual_fp = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual_fp != config.experiment.dataset_fingerprint:
        raise ValueError("dataset_fingerprint không khớp checksums.sha256 của v1.")

    data = load_processed(config, root=root)
    snapshot = check_snapshot(config, cache=root / ".cache/huggingface/hub")

    # Xác minh dự kiến mục 8A trên Validation v1 thực tế (chỉ trong bộ nhớ).
    val_loss_records = build_validation_loss_records(data.validation, data.validation_labels, config, strict_v1=True)
    val_loader = make_generation_loader(data.validation, config, strict_v1=True)
    gen_batches = 0
    gen_real = 0
    gen_padded = 0
    gen_longest = 0
    for indices, batch in val_loader:
        gen_batches += 1
        width = batch["input_ids"].size(1)
        gen_longest = max(gen_longest, width)
        gen_padded += width * len(indices)
        gen_real += int(batch["attention_mask"].sum())

    if torch.cuda.is_initialized():
        raise RuntimeError("Preflight CPU không được khởi tạo CUDA.")

    return {
        "mode": "dry-run",
        "cuda_initialized": False,
        "research_hash": config.research_hash(),
        "dataset_fingerprint": actual_fp,
        "snapshot_verified": snapshot.name,
        "train_samples": len(data.train),
        "validation_samples": len(data.validation),
        "validation_loss_audit": {
            "samples": len(val_loss_records),
            "batches": (len(val_loss_records) + config.experiment.validation_loss.batch_size - 1)
            // config.experiment.validation_loss.batch_size,
            "prompt_tokens": sum(r["prompt_length"] for r in val_loss_records),
            "suffix_tokens": sum(r["completion_length"] for r in val_loss_records),
            "real_tokens": sum(r["sequence_length"] for r in val_loss_records),
            "supervised_tokens": sum(r["supervised_token_count"] for r in val_loss_records),
            "max_length": max(r["sequence_length"] for r in val_loss_records),
        },
        "validation_generation_audit": {
            "samples": len(data.validation),
            "batches": gen_batches,
            "real_input_tokens": gen_real,
            "padded_input_tokens": gen_padded,
            "padding_tokens": gen_padded - gen_real,
            "longest_input_tokens": gen_longest,
        },
    }
