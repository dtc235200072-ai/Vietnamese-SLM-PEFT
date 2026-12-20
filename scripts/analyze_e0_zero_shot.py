"""Kiểm định độc lập E0 Validation trên CPU và dựng lại bốn biểu đồ từ kết quả đã lưu."""

import argparse
import csv
from datetime import datetime
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import random
import tempfile
import unicodedata

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "e0_uit_vsfc_qwen3b_zero_shot_nf4"
RUN = "58c711ad890d4058846fb3fe97392a0a"
COMMIT = "14b64a5f4b409e7a113411c912a47eb37a3f6246"
RESEARCH = "a84d8f08b43187703b674e5fbf8d9baa5c72df143fb92f1e5d06629264081d7e"
RESULTS = ROOT / "results" / EXPERIMENT / RUN
LOG = ROOT / "logs" / EXPERIMENT / RUN / "events.jsonl"
DATA = ROOT / "data/processed/uit_vsfc/v1"
LABELS = ["Tiêu cực", "Trung tính", "Tích cực"]
COLUMNS = LABELS + ["Không hợp lệ"]
# Dấu vân tay đã ghi nhận ở bước 14.3.3, trước khi phân tích.
HASHES = {
    "class_metrics.csv": "e54f3eddd1d4e457fc94575f0b09f468057f2819ac1acc918efb32860b8d40eb",
    "config.json": "ac16f73c9783b2d44b94d0d945a1b9252e5b1b3207dac12a36d8f2ca89033e0e",
    "confusion_matrix.csv": "df6a5fc1093299c12647e04e23de3a5a9a28ef2e2f7b70b6f231f06d0899333d",
    "events.jsonl": "5c0506298ac3dd0d33eed993d7dced8085e821aa0e2eea353618f393242605cf",
    "metadata.json": "851dd7c51c49a70da3efcbe9495687c53d89b6f48ea695a243bf8f74ccb247a2",
    "metrics.json": "7a83566fd4565e8088df91cbf257b98293a726985274b7e047e32638016d0e57",
    "predictions.jsonl": "9484f9751871138ef6ff187c21b71e4098503f6141b4a662ef59672b4f3a8d0e",
    "resources.json": "c4ed26c39df5438d07812f2c29354c3047b212408c5c7e13907e1f2da8092a49",
}
FIGURES = (
    "11_e0_zero_shot_confusion_matrix.png",
    "12_e0_zero_shot_normalized_confusion_matrix.png",
    "13_e0_zero_shot_class_metrics.png",
    "14_e0_zero_shot_label_distribution.png",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(actual, expected, name):
    require(np.allclose(actual, expected, atol=1e-12, rtol=0), f"Sai số vượt ngưỡng ở {name}")


def read_run():
    """Chỉ cho phép lần chạy chính thức đã nghiệm thu, không chọn theo ngày."""
    files = {}
    for name, expected in HASHES.items():
        path = LOG if name == LOG.name else RESULTS / name
        raw = path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == expected, f"Sai SHA-256 của {name}")
        if name.endswith(".jsonl"):
            files[name] = [json.loads(line) for line in raw.splitlines()]
        elif name.endswith(".csv"):
            files[name] = list(csv.reader(raw.decode("utf-8").splitlines()))
        else:
            files[name] = json.loads(raw)

    meta, events = files["metadata.json"], files["events.jsonl"]
    resources, config = files["resources.json"], files["config.json"]
    require(meta["run_id"] == RUN and meta["experiment_id"] == EXPERIMENT
            and meta["status"] == "completed" and meta["error"] is None
            and meta["group"] == "E0" and meta["method"] == "zero_shot"
            and files["metrics.json"]["official"] is True, "Sai lần chạy hoặc trạng thái")
    require(meta["git"] == {"commit": COMMIT, "dirty": False}, "Sai mốc Git của lần chạy")
    require([e["event"] for e in events] == ["running", "validated", "completed"]
            and events[1]["fields"]["selected"] == 1583
            and events[1]["fields"]["audit"] == resources["audit"], "Sai nhật ký")
    require(config["experiment"]["split"] == "validation", "Sai tập dữ liệu")
    # Tính lại trên bản sao, không gọi mã đánh giá hoặc đọc mô hình.
    canonical = {k: v.copy() for k, v in config.items()}
    del canonical["experiment"]["experiment_id"]
    for key in ("processed_dir", "metadata_path", "checksums_path"):
        del canonical["dataset"][key]
    raw = json.dumps(canonical, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                     allow_nan=False).encode("utf-8")
    require(hashlib.sha256(raw).hexdigest() == RESEARCH == meta["config_sha256"]
            == resources["audit"]["research_sha256"], "Sai research_hash")
    for name in ("metadata.json", "text/validation.parquet",
                 "qwen2_5_3b_instruct/validation.parquet"):
        digest = hashlib.sha256((DATA / name).read_bytes()).hexdigest()
        require(digest == resources["audit"]["input_sha256"][name], f"Sai SHA-256 của {name}")
    return files


def normalize(text):
    return unicodedata.normalize("NFC", text).strip().casefold()


def verify_rows(rows):
    table = pq.read_table(DATA / "text/validation.parquet", columns=["original_index", "sentiment"])
    indices = list(range(1583))
    require([r["original_index"] for r in rows] == table["original_index"].to_pylist() == indices,
            "Thiếu, trùng hoặc sai thứ tự original_index")
    truth = np.array([r["true_id"] for r in rows])
    predicted = np.array([r["predicted_id"] for r in rows])
    require(truth.tolist() == table["sentiment"].to_pylist(), "Sai nhãn tham chiếu")
    lookup = {normalize(label): i for i, label in enumerate(LABELS)}
    for i, r in enumerate(rows):
        label = lookup.get(normalize(r["completion"]), -1)
        predicted_name = LABELS[label] if label >= 0 else "Không hợp lệ"
        require(label == r["predicted_id"] and r["valid"] is (label != -1)
                and r["true_name"] == LABELS[truth[i]] and r["predicted_name"] == predicted_name
                and r["batch_index"] == i // 4, f"Sai dự đoán tại mẫu {i}")
    return truth, predicted


def calculate(files, truth, predicted):
    # Cột cuối chứa -1. Tổng hàng vẫn gồm mọi mẫu khi tính recall.
    matrix = np.zeros((3, 4), dtype=int)
    for actual, pred in zip(truth, predicted, strict=True):
        matrix[actual, 3 if pred == -1 else pred] += 1
    support, counts = matrix.sum(axis=1), matrix.sum(axis=0)
    tp = matrix.diagonal()
    total, correct = int(matrix.sum()), int(tp.sum())
    require(support.tolist() == [705, 73, 805] and counts.tolist() == [550, 77, 956, 0]
            and (total, correct, total - correct) == (1583, 1308, 275), "Sai số đếm")
    precision = tp / counts[:3]
    recall = tp / support
    f1 = 2 * tp / (support + counts[:3])
    normalized = matrix / support[:, None]
    scores = dict(accuracy=correct / total, macro_precision=precision.mean(),
                  macro_recall=recall.mean(), macro_f1=f1.mean(),
                  weighted_f1=np.average(f1, weights=support), invalid_rate=counts[3] / total)
    metrics = files["metrics.json"]
    require(metrics["total"] == total and metrics["correct"] == correct
            and metrics["invalid_count"] == counts[3] and metrics["row_labels"] == LABELS
            and metrics["column_labels"] == COLUMNS, "Sai tổng hoặc nhãn của metrics")
    for key, value in scores.items():
        close(value, metrics[key], key)
    require([round(v * 100, 4) for v in (scores["accuracy"], scores["macro_f1"], f1[1])]
            == [82.6279, 70.7954, 44.0000], "Khác kết quả đã nghiệm thu")
    close(matrix, metrics["confusion_matrix"], "ma trận JSON")
    csv_matrix = [["true/predicted", *COLUMNS]]
    csv_matrix.extend([label, *map(str, row)] for label, row in zip(LABELS, matrix, strict=True))
    require(csv_matrix == files["confusion_matrix.csv"], "Sai ma trận CSV")
    header, *records = files["class_metrics.csv"]
    for group in (metrics["per_class"], [dict(zip(header, row, strict=True)) for row in records]):
        require(len(group) == 3, "Sai số lớp")
        for i, row in enumerate(group):
            require(int(row["id"]) == i and row["name"] == LABELS[i], "Sai thứ tự lớp")
            close([float(row[k]) for k in ("precision", "recall", "f1", "support")],
                  [precision[i], recall[i], f1[i], support[i]], LABELS[i])

    # Đối chiếu bằng thư viện độc lập với công thức từ số đếm.
    for mode, target in ((None, matrix), ("true", normalized)):
        check = confusion_matrix(truth, predicted, labels=[0, 1, 2, -1], normalize=mode)
        close(check[:3], target, f"ma trận scikit-learn {mode}")
    close(accuracy_score(truth, predicted), scores["accuracy"], "Accuracy scikit-learn")
    for avg, target in ((None, (precision, recall, f1, support)),
                        ("macro", [precision.mean(), recall.mean(), f1.mean()])):
        result = precision_recall_fscore_support(truth, predicted, labels=[0, 1, 2],
                                                average=avg, zero_division=0)
        close(result[:len(target)], target, f"scikit-learn {avg}")
    weighted = precision_recall_fscore_support(truth, predicted, labels=[0, 1, 2],
                                              average="weighted", zero_division=0)
    close(weighted[2], scores["weighted_f1"], "Weighted-F1 scikit-learn")
    print(f"{RUN} | {total} mẫu | {correct} đúng | {total - correct} sai | {counts[3]} không hợp lệ")
    for key, value in scores.items():
        print(f"{key} = {value:.8%}")
    print(f"Chênh lệch Accuracy và Macro-F1 = {100 * (scores['accuracy'] - f1.mean()):.4f} điểm %")
    print(matrix, normalized, sep="\n")
    return matrix, normalized, np.array([precision, recall, f1])


def describe_errors(matrix, values, truth, predicted):
    """Chọn ba index mỗi hướng mà không đọc văn bản hoặc lọc theo nội dung."""
    rng = random.Random(42)
    total = int(matrix.sum())
    errors = total - int(matrix.trace())
    for i, label in enumerate(LABELS):
        support, count = int(matrix[i].sum()), int(matrix[:, i].sum())
        print(f"{label} | P/R/F1 = {values[:, i]} | thật {support} ({support/total:.4%})"
              f" | dự đoán {count} ({count/total:.4%}) | lệch {(count-support)*100/total:+.4f} điểm %"
              f" | lỗi {1-matrix[i, i]/support:.4%}")
        for j in range(3):
            if i == j:
                continue
            pool = np.flatnonzero((truth == i) & (predicted == j)).tolist()
            selected = sorted(rng.sample(pool, 3))
            print(f"  {i} → {j} | {len(pool)} mẫu | {len(pool)/errors:.4%} số lỗi"
                  f" | {len(pool)/support:.4%} hàng | index {selected}")


def describe_resources(files):
    res, meta = files["resources.json"], files["metadata.json"]
    rows = files["predictions.jsonl"]
    batches = [rows[i:i + 4] for i in range(0, len(rows), 4)]
    lengths = [r["input_tokens"] for r in rows]
    padded = sum(len(g) * max(r["input_tokens"] for r in g) for g in batches)
    require((len(batches), len(batches[-1]), sum(lengths), padded, max(lengths))
            == (396, 3, 127560, 144278, 232), "Sai thống kê lô")
    close(sum(g[0]["batch_seconds"] for g in batches), res["generate_seconds"], "thời gian sinh")
    generated = sum(r["generated_tokens"] for r in rows)
    elapsed = datetime.fromisoformat(meta["ended_at"]) - datetime.fromisoformat(meta["started_at"])
    print(f"{len(batches)} lô | {sum(lengths)} token thực | {padded-sum(lengths)} PAD"
          f" | {generated} token sinh | thời gian lần chạy {elapsed.total_seconds():.4f} s")
    for key in ("loading", "evaluation"):
        phase = res[key]
        print(key, phase["elapsed_seconds"], "s | RAM khả dụng đầu, cuối (GiB)",
              [phase[k]["system_available_bytes"] / 2**30 for k in ("ram_start", "ram_end")],
              "| đỉnh allocated, reserved (MiB)",
              [phase[f"torch_peak_{k}_bytes"] / 2**20 for k in ("allocated", "reserved")])
    for phase, seconds in (("Sinh", res["generate_seconds"]),
                           ("Vòng suy luận", res["evaluation"]["elapsed_seconds"])):
        print(f"{phase} | {seconds:.4f} s | {len(rows)/seconds:.4f} mẫu/s"
              f" | {sum(lengths)/seconds:.4f} token vào/s | {generated/seconds:.4f} token sinh/s")


def render(matrix, normalized, values):
    import matplotlib as mpl
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": "#17344B",
                         "axes.labelcolor": "#17344B", "xtick.color": "#17344B",
                         "ytick.color": "#17344B", "axes.edgecolor": "#BCCAD2"})
    colors = ["#2980B9", "#C45C0B", "#126C77"]
    scale = LinearSegmentedColormap.from_list("e0", ["#EFF6FA", "#94C7E2", "#2980B9", "#17344B"])

    def canvas(title, note):
        fig = Figure(figsize=(11, 6.3), dpi=300, facecolor="white")
        fig.text(.5, .927, title, fontsize=18, weight="bold", ha="center")
        fig.text(.5, .862, "E0 Zero-shot  •  UIT-VSFC Validation  •  1.583 phản hồi",
                 color="#496379", ha="center", fontsize=12)
        fig.text(.5, .037, note, color="#496379", ha="center", fontsize=10.5)
        return fig

    def heatmap(relative):
        title = ("Ma trận nhầm lẫn theo tỷ lệ trong từng lớp" if relative
                 else "Ma trận nhầm lẫn theo số phản hồi")
        note = ("Mỗi hàng có tổng bằng 100% trước khi làm tròn." if relative
                else "Mỗi ô cho biết số phản hồi có nhãn tham chiếu và dự đoán tương ứng.")
        fig = canvas(title, note)
        ax = fig.add_axes([.17, .19, .68, .60])
        data = normalized * 100 if relative else matrix
        top = 100 if relative else int(np.ceil(matrix.max() / 100) * 100)
        im = ax.imshow(data, vmin=0, vmax=top, cmap=scale, aspect="auto", interpolation="nearest")
        ax.set_xticks(range(4), COLUMNS)
        ax.set_yticks(range(3), LABELS)
        ax.set_xlabel("Nhãn dự đoán", labelpad=10, weight="bold")
        ax.set_ylabel("Nhãn tham chiếu", labelpad=12, weight="bold")
        ax.tick_params(length=0, pad=8)
        ax.set_xticks(np.arange(.5, 3, 1), minor=True)
        ax.set_yticks([.5, 1.5], minor=True)
        ax.tick_params(which="minor", length=0)
        ax.grid(which="minor", color="white", linewidth=2.5)
        ax.spines[:].set_visible(False)
        for (i, j), value in np.ndenumerate(data):
            text = f"{value:.2f}%".replace(".", ",") if relative else str(value)
            ax.text(j, i, text, ha="center", va="center", weight="bold", fontsize=15,
                    color="white" if value / top > .56 else "#17344B")
        bar = fig.colorbar(im, cax=fig.add_axes([.876, .19, .018, .60]))
        bar.outline.set_visible(False)
        bar.set_ticks(np.linspace(0, top, 6 if relative else 5))
        if relative:
            bar.ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        return fig

    def grouped(distribution):
        if distribution:
            fig = canvas("Phân bố nhãn tham chiếu và nhãn dự đoán",
                         "Tỷ lệ tính trên 1.583 phản hồi cho mỗi dãy cột. Không có dự đoán không hợp lệ.")
            series = [matrix.sum(axis=1), matrix.sum(axis=0)[:3]]
            legends = ["Nhãn tham chiếu", "Nhãn dự đoán"]
        else:
            fig = canvas("Kết quả phân loại theo từng lớp cảm xúc",
                         "Số mẫu tham chiếu theo thứ tự từ trái sang phải là 705, 73 và 805.")
            series = values * 100
            legends = ["Độ chuẩn xác (Precision)", "Độ bao phủ (Recall)", "Điểm F1"]
        ax = fig.add_axes([.095, .15, .865, .57])
        positions = np.arange(3)
        width = .3 if distribution else .255
        for k, (name, data) in enumerate(zip(legends, series, strict=True)):
            offset = (k - (len(series) - 1) / 2) * width
            bars = ax.bar(positions + offset, data, width=width * .91, label=name, color=colors[k])
            for bar, value in zip(bars, data, strict=True):
                label = (f"{value}\n({value / matrix.sum():.2%})" if distribution else f"{value:.2f}%")
                ax.annotate(label.replace(".", ","), (bar.get_x() + bar.get_width()/2, value),
                            xytext=(0, 5), textcoords="offset points", ha="center",
                            fontsize=10.5, weight="bold")
        ax.set_xticks(positions, LABELS, fontsize=12)
        ax.set_xlim(-.51, 2.51)
        ax.set_ylim(0, 1150 if distribution else 106)
        ax.set_ylabel("Số phản hồi" if distribution else "Giá trị chỉ số", labelpad=10)
        if not distribution:
            ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#E5EBEF")
        ax.tick_params(length=0, pad=7)
        fig.legend(loc="center", bbox_to_anchor=(.5, .786), ncol=len(series), frameon=False)
        return fig

    images = {}
    for name, draw, flag in zip(FIGURES, (heatmap, heatmap, grouped, grouped),
                                (False, True, False, True), strict=True):
        figure = draw(flag)
        buffer = BytesIO()
        figure.savefig(buffer, format="png", dpi=300)
        images[name] = buffer.getvalue()
        figure.clear()
    return images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Chỉ kiểm định, không dựng hình")
    args = parser.parse_args()
    files = read_run()
    truth, predicted = verify_rows(files["predictions.jsonl"])
    matrix, normalized, values = calculate(files, truth, predicted)
    describe_errors(matrix, values, truth, predicted)
    describe_resources(files)
    if args.check_only:
        return
    # Tách bộ nhớ đệm phông chữ của Matplotlib khỏi dự án và hồ sơ người dùng.
    with tempfile.TemporaryDirectory() as temp:
        os.environ["MPLCONFIGDIR"] = temp
        os.environ["MPLBACKEND"] = "Agg"
        images = render(matrix, normalized, values)
    folder = ROOT / "figures"
    for name, data in images.items():
        path = folder / name
        require(not path.is_symlink() and (not path.exists() or path.read_bytes() == data),
                f"Tệp đã tồn tại với nội dung khác, không ghi đè {name}")
    for name, data in images.items():
        path = folder / name
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(data)
        print(name, hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
