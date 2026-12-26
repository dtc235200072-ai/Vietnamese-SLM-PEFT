"""Biên dịch mã nguồn LaTeX chuẩn ICTU (reports/latex/main.tex) sang PDF nộp cuối.

Sử dụng XeLaTeX (MiKTeX / TeX Live) trong thư mục tạm để không để lại tệp trung gian
(.aux, .log, .toc, .lof, .lot, .out) trong reports/latex/, sau đó sao chép PDF hoàn chỉnh
ra dist/BaoCao_Vietnamese_SLM_PEFT.pdf.

Ví dụ:
    .\\.venv\\Scripts\\python.exe -B -X utf8 scripts/build_latex_pdf.py
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEX = ROOT / "reports/latex/main.tex"
DEFAULT_OUTPUT = ROOT / "dist/BaoCao_Vietnamese_SLM_PEFT.pdf"


def find_xelatex() -> Path:
    """Tìm trình biên dịch xelatex trong PATH hoặc vị trí cài đặt chuẩn MiKTeX/TeX Live."""
    found = shutil.which("xelatex")
    if found:
        return Path(found)

    candidates = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/MiKTeX/miktex/bin/x64/xelatex.exe",
        Path("C:/Program Files/MiKTeX/miktex/bin/x64/xelatex.exe"),
        Path("C:/texlive/2025/bin/windows/xelatex.exe"),
        Path("C:/texlive/2024/bin/windows/xelatex.exe"),
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Không tìm thấy xelatex. Vui lòng cài MiKTeX (winget install MiKTeX.MiKTeX) hoặc TeX Live."
    )


def build_pdf(tex_path: Path, output_pdf: Path, *, passes: int = 3) -> Path:
    tex_path = tex_path.resolve()
    output_pdf = output_pdf.resolve()
    xelatex = find_xelatex()

    if not tex_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp LaTeX: {tex_path}")

    with tempfile.TemporaryDirectory(prefix="ictu_latex_build_") as tmp:
        build_dir = Path(tmp)
        cmd = [
            str(xelatex),
            "-interaction=nonstopmode",
            "-halt-on-error",
            f"-output-directory={build_dir}",
            tex_path.name,
        ]
        log_file = build_dir / f"{tex_path.stem}.log"
        for idx in range(1, passes + 1):
            print(f"[XeLaTeX] Lượt biên dịch {idx}/{passes}...")
            proc = subprocess.run(
                cmd,
                cwd=tex_path.parent,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if proc.returncode != 0:
                tail = "\n".join(proc.stdout.splitlines()[-40:])
                raise RuntimeError(
                    f"Biên dịch XeLaTeX thất bại ở lượt {idx} (exit {proc.returncode}):\n{tail}"
                )

        built_pdf = build_dir / f"{tex_path.stem}.pdf"
        if not built_pdf.is_file():
            raise RuntimeError("XeLaTeX kết thúc nhưng không tạo ra tệp PDF.")

        # Cảnh báo nhanh nếu còn tham chiếu chưa xác định trong log lượt cuối
        if log_file.is_file():
            log_text = log_file.read_text(encoding="utf-8", errors="replace")
            undef = [line for line in log_text.splitlines() if "Warning:" in line and ("undefined" in line.lower() or "overfull" in line.lower())]
            if undef:
                print(f"[XeLaTeX] Ghi nhận {len(undef)} dòng cảnh báo (xem tóm tắt):")
                for line in undef[:15]:
                    print("  ", line)

        output_pdf.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(built_pdf, output_pdf)
        print(f"Đã xuất PDF thành công: {output_pdf} ({output_pdf.stat().st_size:,} byte)")
        return output_pdf


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tex", type=Path, default=DEFAULT_TEX)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--passes", type=int, default=3)
    args = parser.parse_args(argv)
    build_pdf(args.tex, args.output, passes=args.passes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
