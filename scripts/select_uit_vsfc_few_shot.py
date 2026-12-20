"""Tạo mới hoặc kiểm định danh mục E0 Few-shot đã khóa, chỉ dùng Train v1 trên CPU."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--create", action="store_true", help="Tạo danh mục mới, không ghi đè")
    mode.add_argument("--check-only", action="store_true", help="Dựng lại trong bộ nhớ và đối chiếu")
    args = parser.parse_args(argv)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.data.few_shot import MANIFEST, build_manifest, check_manifest, create_manifest

    try:
        if args.create and (MANIFEST.exists() or MANIFEST.is_symlink()):
            parser.error("Đã có danh mục. Dùng --check-only để kiểm định.")
        manifest = build_manifest()
        action = create_manifest if args.create else check_manifest
        checksum = action(MANIFEST, manifest)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(MANIFEST.relative_to(ROOT).as_posix())
    print("SHA-256 Train", manifest["source_sha256"])
    for row in manifest["examples"]:
        print(row["position"], row["original_index"], row["sentiment"], row["label_text"])
    print("SHA-256 manifest", checksum)


if __name__ == "__main__":
    main()
