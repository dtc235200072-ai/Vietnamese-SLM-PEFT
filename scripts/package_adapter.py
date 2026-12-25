"""Bước 21.2: Đóng gói best adapter E1 (Qwen2.5-3B QLoRA) thành dist/e1_qwen3b_qlora_best_adapter.zip và xuất SHA-256."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.e1_config import load_e1
from src.training.checkpoint import verify_directory_checksums

DEFAULT_SOURCE = ROOT / "adapters/e1_uit_vsfc_qwen3b_qlora_nf4/best_adapter"
DEFAULT_ZIP = ROOT / "dist/e1_qwen3b_qlora_best_adapter.zip"
DEFAULT_CHECKSUMS = ROOT / "reports/data/adapter_checksums.json"


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def package_best_adapter(
    source_dir: Path = DEFAULT_SOURCE,
    zip_path: Path = DEFAULT_ZIP,
    checksums_path: Path = DEFAULT_CHECKSUMS,
) -> dict:
    """Xác minh toàn vẹn best_adapter, đóng gói zip (không tải lên đâu) và ghi adapter_checksums.json."""
    cfg = load_e1()
    dir_manifest_sha = verify_directory_checksums(source_dir)

    files = sorted(p for p in source_dir.rglob("*") if p.is_file())
    if not files:
        raise FileNotFoundError(f"Không có tệp nào trong {source_dir}")

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    file_entries = []
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in files:
            rel = p.relative_to(source_dir).as_posix()
            # Khóa thời gian trong zip để hỗ trợ kiểm tra nhất quán.
            info = zipfile.ZipInfo(filename=rel, date_time=(2026, 12, 25, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            data = p.read_bytes()
            zf.writestr(info, data)
            file_entries.append(
                {
                    "name": rel,
                    "size_bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            )

    zip_sha = _sha256(zip_path)
    zip_size = zip_path.stat().st_size

    payload = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "package_name": zip_path.name,
        "local_archive_path": "dist/e1_qwen3b_qlora_best_adapter.zip",
        "extract_target_dir": "adapters/e1_uit_vsfc_qwen3b_qlora_nf4/best_adapter",
        "base_model_id": cfg.model.model_id,
        "base_model_revision": cfg.model.model_revision,
        "research_hash": cfg.research_hash(),
        "directory_checksums_sha256": dir_manifest_sha,
        "archive_size_bytes": zip_size,
        "archive_size_mib": round(zip_size / 2**20, 2),
        "archive_sha256": zip_sha,
        "files": file_entries,
    }
    checksums_path.parent.mkdir(parents=True, exist_ok=True)
    checksums_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--checksums", type=Path, default=DEFAULT_CHECKSUMS)
    args = parser.parse_args(argv)
    out = package_best_adapter(args.source.resolve(), args.output.resolve(), args.checksums.resolve())
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
