"""Sinh 2 sơ đồ kiến trúc và quy trình nghiên cứu ở độ phân giải 300 DPI cho báo cáo cuối.

Đầu ra:
- figures/39_research_pipeline_architecture.png
- figures/40_qlora_architecture_and_demo_switch.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = ROOT / "figures"


def _setup_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "savefig.dpi": 300,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "mathtext.fontset": "dejavusans",
        }
    )


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str = "",
    *,
    fc: str = "#F8FAFC",
    ec: str = "#334155",
    title_color: str = "#0F172A",
    body_color: str = "#1E293B",
    lw: float = 1.4,
    title_size: float = 9.2,
    body_size: float = 7.8,
    title_y_ratio: float = 0.75,
    body_y_ratio: float = 0.34,
    radius: float = 0.012,
    zorder: int = 3,
    linestyle: str = "-",
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if body:
        ax.text(
            cx,
            y + h * title_y_ratio,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            linespacing=1.18,
            zorder=zorder + 1,
        )
        ax.text(
            cx,
            y + h * body_y_ratio,
            body,
            ha="center",
            va="center",
            fontsize=body_size,
            color=body_color,
            linespacing=1.32,
            zorder=zorder + 1,
        )
    else:
        ax.text(
            cx,
            y + h / 2.0,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            linespacing=1.28,
            zorder=zorder + 1,
        )


def _arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    color: str = "#475569",
    lw: float = 1.6,
    rad: float = 0.0,
    linestyle: str = "-",
    zorder: int = 4,
) -> None:
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=6.2,head_width=3.6",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(arr)


def _ortho_arrow(
    ax: plt.Axes,
    points: list[tuple[float, float]],
    *,
    color: str = "#475569",
    lw: float = 1.6,
    linestyle: str = "-",
    zorder: int = 4,
) -> None:
    """Vẽ đường nối gấp khúc vuông góc sạch, không cắt ngang chữ tiêu đề."""
    for (x1, y1), (x2, y2) in zip(points[:-2], points[1:-1], strict=True):
        ax.plot([x1, x2], [y1, y2], color=color, lw=lw, linestyle=linestyle, solid_capstyle="round", zorder=zorder)
    _arrow(ax, points[-2][0], points[-2][1], points[-1][0], points[-1][1], color=color, lw=lw, linestyle=linestyle, zorder=zorder)


def generate_pipeline_diagram(output_path: Path) -> None:
    """Vẽ Hình 39: Sơ đồ quy trình nghiên cứu tổng thể chống rò rỉ dữ liệu."""
    fig, ax = plt.subplots(figsize=(14.0, 8.8), dpi=300)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(
        0.485,
        0.972,
        "QUY TRÌNH NGHIÊN CỨU TỔNG THỂ CHỐNG RÒ RỈ DỮ LIỆU — VIETNAMESE-SLM-PEFT",
        ha="center",
        va="center",
        fontsize=12.4,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        0.485,
        0.945,
        "Thực thi ngoại tuyến trên RTX 4050 Laptop (6 GiB VRAM) · Khóa cấu hình bằng research_hash · Đánh giá Test một lần duy nhất",
        ha="center",
        va="center",
        fontsize=8.7,
        color="#475569",
    )

    # 4 tầng với hành lang trắng rộng rãi giữa các tầng cho đường nối vuông góc
    # Chừa hành lang bên phải [0.945..0.995] riêng cho đường mở khóa Tập Test
    stages = [
        (0.02, 0.745, 0.92, 0.175, "#EFF6FF", "#93C5FD", "#1E3A8A", "GIAI ĐOẠN 1 · DỮ LIỆU GỐC & TIỀN XỬ LÝ V1 (KHÓA SHA-256)"),
        (0.02, 0.505, 0.92, 0.195, "#F0FDF4", "#86EFAC", "#166534", "GIAI ĐOẠN 2 · ĐỊNH DẠNG HỘI THOẠI, COMPLETION-ONLY LOSS & CÁC TRỤC THỰC NGHIỆM GPU"),
        (0.02, 0.250, 0.92, 0.210, "#FFFBEB", "#FCD34D", "#92400E", "GIAI ĐOẠN 3 · LỰA CHỌN TRÊN VALIDATION, PHÂN TÍCH LỖI & ĐÁNH GIÁ TEST MỘT LẦN DUY NHẤT"),
        (0.02, 0.025, 0.92, 0.180, "#F8FAFC", "#CBD5E1", "#334155", "GIAI ĐOẠN 4 · KIỂM CHỨNG TỰ ĐỘNG, ĐÓNG GÓI PHÂN PHỐI & ỨNG DỤNG DEMO GPU"),
    ]
    for sx, sy, sw, sh, fc, ec, tc, label in stages:
        bg = FancyBboxPatch(
            (sx, sy),
            sw,
            sh,
            boxstyle="round,pad=0.003,rounding_size=0.011",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.3,
            zorder=1,
        )
        ax.add_patch(bg)
        ax.text(sx + 0.014, sy + sh - 0.017, label, ha="left", va="center", fontsize=8.1, fontweight="bold", color=tc, zorder=2)

    # --- GIAI ĐOẠN 1 (y: 0.760 .. 0.885) ---
    _box(
        ax, 0.036, 0.760, 0.228, 0.124,
        "UIT-VSFC Gốc (data/raw/)",
        "16.175 câu phản hồi sinh viên\nTrain: 11.426 · Val: 1.583 · Test: 3.166\n3 lớp Cảm xúc · 4 lớp Chủ đề",
        fc="#FFFFFF", ec="#2563EB", title_size=8.8, body_size=7.5,
    )
    _box(
        ax, 0.292, 0.760, 0.305, 0.124,
        "Kiểm định & Tiền xử lý v1 (NB 01–02)",
        "• 0 câu trùng giao giữa 3 tập (NFC + chuẩn hóa)\n• Tách 1 cặp mâu thuẫn Train (idx 11293, 11417)\n• Giữ nguyên văn bản dài vượt IQR (0 mẫu cắt)",
        fc="#FFFFFF", ec="#2563EB", title_size=8.8, body_size=7.4,
    )
    _box(
        ax, 0.626, 0.760, 0.145, 0.124,
        "Tập v1 đã khóa",
        "Train: 11.424\nVal: 1.583\nFingerprint SHA-256",
        fc="#DBEAFE", ec="#1D4ED8", title_size=8.6, body_size=7.4,
    )
    _box(
        ax, 0.798, 0.760, 0.128, 0.124,
        "Tập Test (3.166)",
        "CÁCH LY TUYỆT ĐỐI\nSHA-256: 74a22320\nChỉ mở 1 lần cuối",
        fc="#FEE2E2", ec="#DC2626", title_color="#991B1B", body_color="#7F1D1D",
        title_size=8.4, body_size=7.2, lw=1.7, linestyle="--",
    )
    _arrow(ax, 0.268, 0.822, 0.288, 0.822, color="#2563EB")
    _arrow(ax, 0.601, 0.822, 0.622, 0.822, color="#2563EB")

    # --- GIAI ĐOẠN 2 (y: 0.522 .. 0.662) ---
    _box(
        ax, 0.036, 0.522, 0.214, 0.138,
        "Khung hội thoại & Khóa Hash",
        "• Prompt tiếng Việt + Chat Template\n• max_length = 256 (bao phủ 100%)\n• Completion-only Loss (nhãn + EOS)\n• Khóa research_hash trước GPU",
        fc="#FFFFFF", ec="#16A34A", title_size=8.4, body_size=7.1, title_y_ratio=0.79, body_y_ratio=0.35,
    )
    axes_specs = [
        (0.272, "E0 Baseline (3B)", "Zero-shot (256 tok)\nFive-shot (576 tok)\nNF4 4-bit · không train", "#FFFFFF", "#15803D"),
        (0.404, "E1 & E2 QLoRA (3B)", "Cảm xúc (3 lớp) + Chủ đề\nr=8, α=16 · 0,48%/tác vụ\n2×57,16 MiB · 3 epoch", "#DCFCE7", "#15803D"),
        (0.536, "B1 PhoBERT", "135M full fine-tune\nunderthesea · 5 ep\n3 seed (42, 43, 44)", "#FFFFFF", "#0F766E"),
        (0.668, "Ablation A0–A4", "A0 tái lập · A1 r=4\nA2 r=16 · A3 4 Attn\nA4 probe BF16 (Val)", "#FFFFFF", "#B45309"),
        (0.800, "Scale 0.5B–3B", "Cùng tokenizer SHA\n0.5B (4,40M LoRA)\n1.5B (9,23M LoRA)", "#FFFFFF", "#7C3AED"),
    ]
    for bx, btitle, bbody, bfc, bec in axes_specs:
        _box(ax, bx, 0.522, 0.124, 0.138, btitle, bbody, fc=bfc, ec=bec, title_size=8.0, body_size=6.9, lw=1.4)

    _arrow(ax, 0.254, 0.591, 0.268, 0.591, color="#16A34A")

    # Đường nối vuông góc từ Giai đoạn 1 -> Giai đoạn 2 trong hành lang y = 0.722 (không chạm tiêu đề)
    _ortho_arrow(
        ax,
        [(0.698, 0.756), (0.698, 0.722), (0.143, 0.722), (0.143, 0.703)],
        color="#1D4ED8",
        lw=1.7,
    )
    ax.text(0.42, 0.731, "Dữ liệu Train v1 (11.424) & Validation v1 (1.583) đã kiểm định SHA-256",
            ha="center", va="center", fontsize=7.3, fontweight="bold", color="#1D4ED8",
            zorder=6, bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none"})

    # --- GIAI ĐOẠN 3 (y: 0.268 .. 0.422) ---
    _box(
        ax, 0.036, 0.268, 0.268, 0.152,
        "Chọn ứng viên trên Validation (1.583)",
        "• So sánh 3 mốc cuối epoch (714 / 1428 / 2142)\n• 5 tiêu chí ưu tiên chưa làm tròn:\n  Macro-F1 → F1 Trung tính → Invalid → Loss → Step\n• Khóa best_adapter & đối chiếu A0–A4 (chỉ Val)",
        fc="#FFFFFF", ec="#D97706", title_size=8.4, body_size=7.1, title_y_ratio=0.80, body_y_ratio=0.36,
    )
    _box(
        ax, 0.326, 0.268, 0.246, 0.152,
        "Phân tích lỗi chuyên sâu (Bước 18)",
        "• Định lượng theo lớp, cặp nhầm lẫn,\n  4 chủ đề (topic 0–3) & độ dài token\n• Gán mã định tính 46/46 lỗi Trung tính\n  Validation thành 6 nhóm (a)–(f)",
        fc="#FFFFFF", ec="#D97706", title_size=8.4, body_size=7.1, title_y_ratio=0.80, body_y_ratio=0.36,
    )
    _box(
        ax, 0.594, 0.268, 0.332, 0.152,
        "Đánh giá Test 1 lần duy nhất (N = 3.166) & Kiểm định",
        "• Chạy 1 lần cho từng mô hình (E0/E1/E2 3B, B1, 1.5B, 0.5B)\n• Cảm xúc: E1 3B = 84,06% (+14,74 vs ZS) · B1 = 84,53% (p=0,51)\n• Chủ đề (4 lớp): E2 3B = 79,88% (+15,69 vs ZS 64,20%, p=7e-44)\n• Bootstrap ghép cặp 10.000× (CI 95%) + McNemar 2 phía",
        fc="#FEF3C7", ec="#B45309", title_size=8.3, body_size=7.1, lw=1.6, title_y_ratio=0.80, body_y_ratio=0.36,
    )

    _arrow(ax, 0.308, 0.344, 0.322, 0.344, color="#D97706")
    _arrow(ax, 0.576, 0.344, 0.590, 0.344, color="#D97706")

    # Đường nối vuông góc sạch giữa Giai đoạn 2 -> Giai đoạn 3 (hành lang y = 0.483)
    _ortho_arrow(
        ax,
        [(0.466, 0.518), (0.466, 0.483), (0.170, 0.483), (0.170, 0.463)],
        color="#15803D",
        lw=1.7,
    )
    _ortho_arrow(
        ax,
        [(0.730, 0.518), (0.730, 0.483), (0.215, 0.483), (0.215, 0.463)],
        color="#B45309",
        lw=1.4,
        linestyle=":",
    )
    ax.text(0.555, 0.493, "Mô hình & ứng viên đã huấn luyện → chấm Validation (A0–A4 dừng tại Validation)",
            ha="center", va="center", fontsize=7.1, fontweight="bold", color="#166534",
            zorder=6, bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "edgecolor": "none"})

    # Đường đỏ cách ly riêng bên phải: Tập Test (3.166) -> Đánh giá Test 1 lần duy nhất
    _ortho_arrow(
        ax,
        [(0.930, 0.822), (0.962, 0.822), (0.962, 0.344), (0.930, 0.344)],
        color="#DC2626",
        lw=1.9,
        linestyle="--",
    )
    ax.text(
        0.980,
        0.585,
        "Mở khóa Test 1 lần duy nhất",
        ha="center",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color="#DC2626",
        rotation=90,
    )

    # --- GIAI ĐOẠN 4 (y: 0.042 .. 0.166) ---
    _box(
        ax, 0.036, 0.042, 0.278, 0.122,
        "Tái lập & Kiểm chứng tự động",
        "• 336/336 ca unittest CPU (0 lỗi)\n• verify_report_numbers.py: 100% số khớp\n• Clean-clone verified không cần results/",
        fc="#FFFFFF", ec="#475569", title_size=8.6, body_size=7.3,
    )
    _box(
        ax, 0.342, 0.042, 0.280, 0.122,
        "Đóng gói dữ liệu & Phân phối",
        "• reports/data/: 478 KiB (< 5 MB) trên GitHub\n• 2 gói Best Adapter E1 & E2 (57,16 MiB/tác vụ)\n• Đầy đủ mã băm SHA-256 từng tệp",
        fc="#FFFFFF", ec="#475569", title_size=8.6, body_size=7.3,
    )
    _box(
        ax, 0.650, 0.042, 0.276, 0.122,
        "Ứng dụng Web Demo GPU (demo/app.py)",
        "• 1 nền NF4 6 GiB + chuyển nóng 2 Adapter\n• Dự đoán đồng thời Cảm xúc & Chủ đề\n• Softmax log-likelihood + Lô CSV + Biểu đồ",
        fc="#E0F2FE", ec="#0284C7", title_size=8.6, body_size=7.3,
    )

    # Đường nối vuông góc sạch từ Giai đoạn 3 -> 3 khối Giai đoạn 4 (hành lang y = 0.228)
    ax.plot([0.760, 0.760], [0.246, 0.228], color="#475569", lw=1.6, zorder=4)
    ax.plot([0.175, 0.788], [0.228, 0.228], color="#475569", lw=1.6, zorder=4)
    _arrow(ax, 0.175, 0.228, 0.175, 0.207, color="#475569", lw=1.6)
    _arrow(ax, 0.482, 0.228, 0.482, 0.207, color="#475569", lw=1.6)
    _arrow(ax, 0.788, 0.228, 0.788, 0.207, color="#0284C7", lw=1.7)

    plt.tight_layout(pad=0.3)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def generate_qlora_architecture_diagram(output_path: Path) -> None:
    """Vẽ Hình 40: Sơ đồ kiến trúc QLoRA NF4 + BF16 trên 7 lớp chiếu & cơ chế disable_adapter()."""
    fig, ax = plt.subplots(figsize=(13.8, 8.2), dpi=300)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(
        0.5,
        0.968,
        "KIẾN TRÚC QLORA NF4 4-BIT TRÊN QWEN2.5-3B-INSTRUCT & CHUYỂN NÓNG 2 ADAPTER",
        ha="center",
        va="center",
        fontsize=12.2,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        0.5,
        0.938,
        "36 Transformer Block · H = 2.048, I = 11.008, GQA (16/2) · 252 lớp Linear4bit + 504 tensor LoRA FP32 (14.966.784 tham số = 0,4827%)",
        ha="center",
        va="center",
        fontsize=8.6,
        color="#475569",
    )

    # ===== CỘT TRÁI: 1 TRANSFORMER BLOCK QWEN2.5-3B =====
    left_panel = FancyBboxPatch(
        (0.02, 0.035), 0.34, 0.865,
        boxstyle="round,pad=0.004,rounding_size=0.014",
        facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=1.3, zorder=1,
    )
    ax.add_patch(left_panel)
    ax.text(0.19, 0.878, "A. Khối Transformer Qwen2.5-3B (× 36 Block)", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color="#0F172A", zorder=2)

    _box(ax, 0.070, 0.790, 0.24, 0.062, "Đầu vào chuỗi token x", "Nhúng từ vựng 151.936 × 2.048 · RoPE",
         fc="#FFFFFF", ec="#475569", title_size=8.4, body_size=7.2)
    _box(ax, 0.070, 0.705, 0.24, 0.052, "RMSNorm (Pre-LN)", fc="#E2E8F0", ec="#64748B", title_size=8.4)

    attn_bg = FancyBboxPatch(
        (0.040, 0.505), 0.300, 0.172,
        boxstyle="round,pad=0.003,rounding_size=0.012",
        facecolor="#EFF6FF", edgecolor="#2563EB", linewidth=1.3, zorder=2,
    )
    ax.add_patch(attn_bg)
    ax.text(0.19, 0.656, "Grouped-Query Attention (4 module · 24,63%)", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color="#1D4ED8", zorder=3)
    _box(ax, 0.053, 0.585, 0.130, 0.052, "q_proj + LoRA", "2048 → 2048", fc="#FFFFFF", ec="#2563EB", title_size=7.6, body_size=6.9)
    _box(ax, 0.197, 0.585, 0.130, 0.052, "k_proj + LoRA", "2048 → 256", fc="#FFFFFF", ec="#2563EB", title_size=7.6, body_size=6.9)
    _box(ax, 0.053, 0.518, 0.130, 0.052, "v_proj + LoRA", "2048 → 256", fc="#FFFFFF", ec="#2563EB", title_size=7.6, body_size=6.9)
    _box(ax, 0.197, 0.518, 0.130, 0.052, "o_proj + LoRA", "2048 → 2048", fc="#FFFFFF", ec="#2563EB", title_size=7.6, body_size=6.9)

    _box(ax, 0.070, 0.424, 0.24, 0.048, "Cộng phần dư (+) & RMSNorm", fc="#E2E8F0", ec="#64748B", title_size=8.2)

    mlp_bg = FancyBboxPatch(
        (0.040, 0.194), 0.300, 0.196,
        boxstyle="round,pad=0.003,rounding_size=0.012",
        facecolor="#F0FDF4", edgecolor="#16A34A", linewidth=1.3, zorder=2,
    )
    ax.add_patch(mlp_bg)
    ax.text(0.19, 0.370, "SwiGLU MLP (3 module · 75,37%)", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color="#15803D", zorder=3)
    _box(ax, 0.053, 0.292, 0.130, 0.056, "gate_proj + LoRA", "2048 → 11008", fc="#FFFFFF", ec="#16A34A", title_size=7.5, body_size=6.9)
    _box(ax, 0.197, 0.292, 0.130, 0.056, "up_proj + LoRA", "2048 → 11008", fc="#FFFFFF", ec="#16A34A", title_size=7.5, body_size=6.9)
    _box(ax, 0.078, 0.210, 0.224, 0.056, "SiLU(gate) ⊙ up → down_proj + LoRA", "11008 → 2048 (tổng 39.168 / block)",
         fc="#FFFFFF", ec="#16A34A", title_size=7.4, body_size=6.8)

    _box(ax, 0.070, 0.114, 0.24, 0.052, "Cộng phần dư (+) → Block kế tiếp", "36 block × 415.744 = 14.966.784 LoRA",
         fc="#FFFFFF", ec="#475569", title_size=8.0, body_size=7.0)
    _box(ax, 0.070, 0.050, 0.24, 0.045, "LM Head (tied) → Logits từ vựng", fc="#FEF3C7", ec="#D97706", title_size=8.0)

    for y_top, y_bot in [(0.786, 0.761), (0.701, 0.680), (0.501, 0.476), (0.420, 0.394), (0.190, 0.170), (0.110, 0.099)]:
        _arrow(ax, 0.19, y_top, 0.19, y_bot, color="#475569", lw=1.4)

    # ===== CỘT GIỮA: PHÓNG TO 1 LỚP LINEAR4BIT + LORA =====
    mid_panel = FancyBboxPatch(
        (0.384, 0.035), 0.302, 0.865,
        boxstyle="round,pad=0.004,rounding_size=0.014",
        facecolor="#FFFBEB", edgecolor="#F59E0B", linewidth=1.3, zorder=1,
    )
    ax.add_patch(mid_panel)
    ax.text(0.535, 0.878, "B. Chi tiết 1 lớp Linear4bit + LoRA", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color="#92400E", zorder=2)

    _box(ax, 0.440, 0.785, 0.19, 0.058, r"Đầu vào $h \in \mathbb{R}^k$", "dtype tính toán: BF16",
         fc="#FFFFFF", ec="#475569", title_size=8.5, body_size=7.3)

    _box(ax, 0.398, 0.556, 0.128, 0.176, "Trọng số nền W₀\n(ĐÓNG BĂNG)",
         "4-bit NF4\nDouble Quant\nrequires_grad=False\n3,09B tham số\n~1,95 GiB VRAM",
         fc="#E2E8F0", ec="#334155", title_size=7.8, body_size=6.8, title_y_ratio=0.81, body_y_ratio=0.35, lw=1.4)
    _box(ax, 0.398, 0.442, 0.128, 0.080, "Giải lượng tử\nđộng → BF16",
         "Nhân W₀·h\ntrong forward",
         fc="#F1F5F9", ec="#475569", title_size=7.6, body_size=6.8, title_y_ratio=0.73, body_y_ratio=0.28)

    _box(ax, 0.544, 0.654, 0.128, 0.076, "Ma trận A (FP32)",
         "r × k (r = 8)\nKaiming uniform",
         fc="#DCFCE7", ec="#15803D", title_size=7.8, body_size=6.9, lw=1.4)
    _box(ax, 0.544, 0.556, 0.128, 0.066, "LoRA Dropout",
         "p = 0,05 (chỉ train)",
         fc="#F0FDF4", ec="#16A34A", title_size=7.8, body_size=6.9)
    _box(ax, 0.544, 0.450, 0.128, 0.076, "Ma trận B (FP32)",
         "d × r (Zero-init)\nKhởi đầu ΔW = 0",
         fc="#DCFCE7", ec="#15803D", title_size=7.8, body_size=6.9, lw=1.4)
    _box(ax, 0.544, 0.362, 0.128, 0.056, "Tỷ lệ α / r = 2",
         "α = 16, r = 8",
         fc="#FEF3C7", ec="#D97706", title_size=7.8, body_size=6.9)

    _box(ax, 0.410, 0.242, 0.250, 0.080, "Cộng đầu ra hai nhánh (+)",
         "y = dequant(W₀)·h + (α/r)·B(A·h)\nChỉ nhánh LoRA nhận gradient AdamW",
         fc="#FFFFFF", ec="#B45309", title_size=8.3, body_size=7.3, lw=1.5)

    _box(ax, 0.400, 0.058, 0.270, 0.150, "Kiểm chứng phần cứng 6 GiB (A4)",
         "• QLoRA NF4 (E1): đỉnh 5.176 MiB reserved\n  0 OOM · 5,4s/bước (lô 2×8, 246 tok)\n• LoRA BF16 không NF4 (A4): 6.438 MiB\n  > 6.141 MiB → SYSMEM_FALLBACK (~6,5× chậm)",
         fc="#FEF2F2", ec="#DC2626", title_color="#991B1B", body_color="#7F1D1D",
         title_size=8.0, body_size=6.9, title_y_ratio=0.82, body_y_ratio=0.37, lw=1.4)

    _arrow(ax, 0.495, 0.781, 0.462, 0.736, color="#334155")
    _arrow(ax, 0.575, 0.781, 0.608, 0.734, color="#15803D")
    _arrow(ax, 0.462, 0.552, 0.462, 0.526, color="#334155")
    _arrow(ax, 0.608, 0.650, 0.608, 0.626, color="#15803D")
    _arrow(ax, 0.608, 0.552, 0.608, 0.530, color="#15803D")
    _arrow(ax, 0.608, 0.446, 0.608, 0.422, color="#D97706")
    _arrow(ax, 0.462, 0.438, 0.485, 0.326, color="#334155")
    _arrow(ax, 0.608, 0.358, 0.585, 0.326, color="#15803D")
    _arrow(ax, 0.342, 0.585, 0.382, 0.585, color="#D97706", lw=1.7, linestyle="--")

    # ===== CỘT PHẢI: COMPLETION-ONLY LOSS + DEMO SWITCH =====
    right_top = FancyBboxPatch(
        (0.708, 0.488), 0.272, 0.412,
        boxstyle="round,pad=0.004,rounding_size=0.014",
        facecolor="#F0FDF4", edgecolor="#16A34A", linewidth=1.3, zorder=1,
    )
    ax.add_patch(right_top)
    ax.text(0.844, 0.878, "C. Completion-only Loss (Huấn luyện)", ha="center", va="center",
            fontsize=8.9, fontweight="bold", color="#166534", zorder=2)

    _box(ax, 0.724, 0.768, 0.240, 0.080, "Tiền tố hội thoại (System + User)",
         "[Prompt + Phản hồi SV + <|im_start|>assistant]\nlabels = -100 (IGNORE_INDEX · bỏ qua)",
         fc="#E2E8F0", ec="#64748B", title_size=7.7, body_size=6.8)
    _box(ax, 0.724, 0.642, 0.240, 0.098, "Vùng giám sát duy nhất (nhãn + EOS)",
         "Tên lớp (3 tok Cảm xúc / 2–5 tok Chủ đề)\n+ Token kết thúc <|im_end|> (151645)\nTính Cross-Entropy chuẩn hóa theo số tok thật",
         fc="#DCFCE7", ec="#15803D", title_color="#14532D", title_size=7.8, body_size=6.8, lw=1.5)
    _box(ax, 0.724, 0.548, 0.240, 0.068, "Hậu tố & Đệm động (Dynamic Padding)",
         "Ký tự \\n (198) + PAD (151643) → labels = -100\nTiết kiệm 66,3% đệm so với cố định 256",
         fc="#FFFFFF", ec="#64748B", title_size=7.5, body_size=6.7)
    _arrow(ax, 0.844, 0.764, 0.844, 0.744, color="#16A34A", lw=1.3)
    _arrow(ax, 0.844, 0.638, 0.844, 0.620, color="#64748B", lw=1.3)
    ax.text(0.844, 0.514, "Lô 2×8 = 16 · E1: 45.696 tok · E2: 50.530 tok/epoch",
            ha="center", va="center", fontsize=7.1, fontweight="bold", color="#166534")

    right_bot = FancyBboxPatch(
        (0.708, 0.035), 0.272, 0.425,
        boxstyle="round,pad=0.004,rounding_size=0.014",
        facecolor="#EFF6FF", edgecolor="#0284C7", linewidth=1.3, zorder=1,
    )
    ax.add_patch(right_bot)
    ax.text(0.844, 0.438, "D. Chuyển nóng 2 Adapter trên Demo", ha="center", va="center",
            fontsize=8.9, fontweight="bold", color="#075985", zorder=2)

    _box(ax, 0.722, 0.338, 0.244, 0.074, "1 nền NF4 duy nhất trên RTX 4050",
         "Qwen2.5-3B NF4 + 2 Adapter (114,32 MiB)\n(So với 2×PhoBERT cần 1.033,90 MiB)",
         fc="#FFFFFF", ec="#0284C7", title_size=7.7, body_size=6.7)

    _box(ax, 0.720, 0.198, 0.076, 0.102, "TẮT",
         "disable()\nBase ZS\nCX: 69,3%\nCĐ: 64,2%",
         fc="#F1F5F9", ec="#475569", title_size=7.1, body_size=6.2, title_y_ratio=0.82, body_y_ratio=0.35)
    _box(ax, 0.806, 0.198, 0.076, 0.102, "E1 CX",
         "default\nCảm xúc\n84,06%\n57,2 MiB",
         fc="#DCFCE7", ec="#15803D", title_size=7.1, body_size=6.2, title_y_ratio=0.82, body_y_ratio=0.35, lw=1.4)
    _box(ax, 0.892, 0.198, 0.076, 0.102, "E2 CĐ",
         "topic\nChủ đề\n79,88%\n57,2 MiB",
         fc="#DBEAFE", ec="#2563EB", title_size=7.1, body_size=6.2, title_y_ratio=0.82, body_y_ratio=0.35, lw=1.4)

    _box(ax, 0.722, 0.056, 0.244, 0.108, "Giao diện Web Tornado (demo/app.py)",
         "• Dự đoán đồng thời Cảm xúc & Chủ đề\n• Greedy chính thức + Softmax log-likelihood\n  3 lớp / 4 lớp + Độ trễ (ms) + Xuất lô CSV\n• Minh chứng trực quan lợi thế đa tác vụ PEFT",
         fc="#E0F2FE", ec="#0369A1", title_size=7.7, body_size=6.7, title_y_ratio=0.81, body_y_ratio=0.37)

    _arrow(ax, 0.778, 0.334, 0.758, 0.304, color="#475569")
    _arrow(ax, 0.844, 0.334, 0.844, 0.304, color="#15803D")
    _arrow(ax, 0.910, 0.334, 0.930, 0.304, color="#2563EB")
    _arrow(ax, 0.758, 0.194, 0.778, 0.168, color="#475569")
    _arrow(ax, 0.844, 0.194, 0.844, 0.168, color="#15803D")
    _arrow(ax, 0.930, 0.194, 0.910, 0.168, color="#2563EB")

    plt.tight_layout(pad=0.3)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> int:
    _setup_rc()
    p1 = FIGURES_DIR / "39_research_pipeline_architecture.png"
    p2 = FIGURES_DIR / "40_qlora_architecture_and_demo_switch.png"
    generate_pipeline_diagram(p1)
    generate_qlora_architecture_diagram(p2)
    print(f"Đã tạo: {p1}")
    print(f"Đã tạo: {p2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
