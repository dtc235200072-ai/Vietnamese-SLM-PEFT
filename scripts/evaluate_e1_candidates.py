"""Bước 15.12: Đánh giá generation cho 3 adapter cuối epoch E1 trong từng tiến trình con cô lập rồi chọn best."""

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


def _discover_candidates(artifacts_dir: Path, config) -> tuple[dict[int, Path], dict[int, float]]:
    from src.config import read_json
    from src.training.checkpoint import verify_directory_checksums

    cand_root = artifacts_dir / "candidates"
    if not cand_root.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục candidates trong {artifacts_dir}.")

    candidate_dirs: dict[int, Path] = {}
    validation_losses: dict[int, float] = {}
    for child in sorted(cand_root.iterdir()):
        if not child.is_dir():
            continue
        verify_directory_checksums(child)
        meta = read_json(child / "candidate_metadata.json")
        if meta.get("research_hash") != config.research_hash():
            raise ValueError(f"Sai research_hash tại {child}.")
        step = int(meta["global_step"])
        candidate_dirs[step] = child
        validation_losses[step] = float(meta["validation_loss"])

    expected = set(config.experiment.plan.candidate_steps)
    if set(candidate_dirs) != expected:
        raise ValueError(f"Thiếu hoặc sai bộ ứng viên. Kỳ vọng {sorted(expected)}, có {sorted(candidate_dirs)}.")
    return candidate_dirs, validation_losses


def _eval_single_worker(adapter_dir: Path, output_dir: Path, official: bool) -> None:
    import torch
    from transformers import AutoTokenizer
    from src.data.processed import load_processed
    from src.e1_config import load_e1
    from src.models.qwen_qlora import load_model
    from src.training.checkpoint import verify_directory_checksums
    from src.training.pipeline import _write_csv_outputs
    from src.training.validation import evaluate_generation
    from src.utils.experiment import _encode
    from src.utils.reproducibility import seed_everything

    config = load_e1()
    verify_directory_checksums(adapter_dir)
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

    loaded = load_model(
        config,
        "inference",
        adapter_dir=adapter_dir,
        metadata={
            "model_id": config.model.model_id,
            "model_revision": config.model.model_revision,
            "research_hash": config.research_hash(),
        },
    )
    res = evaluate_generation(
        loaded.model,
        tokenizer,
        data.validation,
        data.validation_labels,
        config,
        official=official,
        strict_v1=True,
    )
    _write_csv_outputs(output_dir, res.predictions, res.metrics)
    (output_dir / "metrics.json").write_text(_encode(res.metrics), encoding="utf-8")
    (output_dir / "audit.json").write_text(_encode(res.audit), encoding="utf-8")
    (output_dir / "resources.json").write_text(_encode({
        "gpu": torch.cuda.get_device_name(0),
        "setup_seconds": res.setup_seconds,
        "generate_seconds": res.generate_seconds,
        "loop_seconds": res.loop_seconds,
        "generate_rates": res.generate_rates,
        "loop_rates": res.loop_rates,
        "resources": res.resources,
        "audit": res.audit,
    }), encoding="utf-8")
    print(json.dumps({
        "event": "candidate_done",
        "adapter": adapter_dir.name,
        "macro_f1": res.metrics["macro_f1"],
        "accuracy": res.metrics["accuracy"],
        "invalid_count": res.metrics["invalid_count"],
        "generate_seconds": round(res.generate_seconds, 2),
    }), flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument("--group", choices=("smoke", "E1"), default="E1")
    parser.add_argument("--worker-adapter", type=Path, default=None)
    parser.add_argument("--worker-output", type=Path, default=None)
    args = parser.parse_args(argv)

    _set_offline_env()
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    if args.worker_adapter is not None:
        _eval_single_worker(args.worker_adapter.resolve(), args.worker_output.resolve(), args.group == "E1")
        return

    from src.e1_config import load_e1
    from src.training.checkpoint import verify_directory_checksums
    from src.training.validation import CandidateRecord, select_best_candidate
    from src.utils.experiment import _encode, start_run

    config = load_e1()
    artifacts_dir = args.artifacts_dir.resolve()
    candidate_dirs, validation_losses = _discover_candidates(artifacts_dir, config)

    t0 = perf_counter()
    with start_run(
        config,
        root=ROOT,
        group=args.group,
        method="qlora_candidate_eval",
        training_parameters={"candidate_steps": sorted(candidate_dirs)},
    ) as run:
        records: list[CandidateRecord] = []
        cand_resources: dict[str, Any] = {}
        gpu_name = None

        for epoch_idx, step in enumerate(sorted(candidate_dirs), start=1):
            adapter_dir = candidate_dirs[step]
            step_out = run.results / f"candidate_step_{step:06d}"
            cmd = [
                sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()),
                "--group", args.group,
                "--worker-adapter", str(adapter_dir),
                "--worker-output", str(step_out),
            ]
            subprocess.run(cmd, cwd=ROOT, check=True)
            metrics = json.loads((step_out / "metrics.json").read_text(encoding="utf-8"))
            res_info = json.loads((step_out / "resources.json").read_text(encoding="utf-8"))
            gpu_name = res_info.get("gpu") or gpu_name
            cand_resources[str(step)] = res_info
            records.append(CandidateRecord(
                epoch=epoch_idx,
                global_step=step,
                adapter_dir=adapter_dir.name,
                validation_loss=validation_losses[step],
                metrics=metrics,
            ))

        summary = select_best_candidate(records, config, require_all=True)
        best_step = summary.best.global_step
        best_src = candidate_dirs[best_step]
        for dst in (run.results / "best_adapter", artifacts_dir / "best_adapter"):
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(best_src, dst)
            verify_directory_checksums(dst)

        summary_payload = {
            "research_hash": config.research_hash(),
            "selection_criteria": list(config.experiment.selection),
            "round_before_selection": config.experiment.round_before_selection,
            "deciding_criterion": summary.deciding_criterion,
            "best": asdict(summary.best),
            "final": asdict(summary.final),
            "ranking": [asdict(item) for item in summary.ranking],
        }
        (run.results / "selection_summary.json").write_text(_encode(summary_payload), encoding="utf-8")

        best_metrics = json.loads((run.results / f"candidate_step_{best_step:06d}/metrics.json").read_text(encoding="utf-8"))
        run.write_metrics({
            **best_metrics,
            "official": args.group == "E1",
            "best_step": best_step,
            "best_epoch": summary.best.epoch,
            "final_step": summary.final.global_step,
            "deciding_criterion": summary.deciding_criterion,
            "candidate_summary": [
                {
                    "epoch": c.epoch,
                    "global_step": c.global_step,
                    "validation_loss": c.validation_loss,
                    "macro_f1": c.metrics["macro_f1"],
                    "accuracy": c.metrics["accuracy"],
                    "weighted_f1": c.metrics["weighted_f1"],
                    "neutral_f1": next(x["f1"] for x in c.metrics["per_class"] if x["id"] == 1),
                    "invalid_rate": c.metrics["invalid_rate"],
                }
                for c in summary.ranking
            ],
        })
        run.write_resources({
            "gpu": gpu_name,
            "total_eval_seconds": round(perf_counter() - t0, 4),
            "candidates": cand_resources,
        })
        run.event("selection_completed", best_step=best_step, deciding_criterion=summary.deciding_criterion)

        (artifacts_dir / "candidate_eval_manifest.json").write_text(
            json.dumps({
                "eval_run_id": run.run_id,
                "best_epoch": summary.best.epoch,
                "best_step": best_step,
                "deciding_criterion": summary.deciding_criterion,
                "results_dir": str(run.results.relative_to(ROOT).as_posix()),
                "best_adapter_dir": str((artifacts_dir / "best_adapter").relative_to(ROOT).as_posix()),
            }, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    print(json.dumps({
        "event": "candidate_eval_completed",
        "eval_run_id": run.run_id,
        "best_epoch": summary.best.epoch,
        "best_step": best_step,
        "macro_f1": best_metrics["macro_f1"],
        "accuracy": best_metrics["accuracy"],
        "deciding_criterion": summary.deciding_criterion,
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
