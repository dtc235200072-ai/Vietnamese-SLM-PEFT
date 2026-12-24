"""Hiển thị kế hoạch E1 đã khóa và kiểm định tiền huấn luyện (dry-run) trên CPU."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.e1_config import load_e1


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


def main(argv: list[str] | None = None) -> None:
    """Hiện chỉ mở --plan và --dry-run trên CPU; huấn luyện GPU chính thức chờ bước 15.8–15.11."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--plan", action="store_true", help="In kế hoạch huấn luyện trên CPU (mặc định).")
    modes.add_argument("--dry-run", action="store_true", help="Kiểm định dữ liệu v1, snapshot và hai luồng Validation trên CPU.")
    args = parser.parse_args(argv)
    config = load_e1()
    if args.dry_run:
        _set_offline_env()
        from src.training.pipeline import preflight_e1_cpu

        print(json.dumps(preflight_e1_cpu(config), ensure_ascii=False, indent=2))
        return
    exp = config.experiment
    print(json.dumps({
        "protocol_version": exp.protocol_version,
        "research_hash": config.research_hash(),
        "official_training_enabled": False,
        "micro_batch_size": exp.training.micro_batch_size,
        "gradient_accumulation_steps": exp.training.gradient_accumulation_steps,
        **asdict(exp.plan),
    }, indent=2))


if __name__ == "__main__":
    main()
