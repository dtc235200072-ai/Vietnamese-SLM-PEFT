"""Phân tích ghép cặp hai run E0 chính thức trên Validation, chỉ dùng CPU."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import unicodedata

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
LABELS = ["Tiêu cực", "Trung tính", "Tích cực"]
COLUMNS = LABELS + ["Không hợp lệ"]
N = 1583
RUNS = {
    "zero_shot": ("e0_uit_vsfc_qwen3b_zero_shot_nf4", "58c711ad890d4058846fb3fe97392a0a",
                  "14b64a5f4b409e7a113411c912a47eb37a3f6246",
                  "a84d8f08b43187703b674e5fbf8d9baa5c72df143fb92f1e5d06629264081d7e"),
    "few_shot": ("e0_uit_vsfc_qwen3b_few_shot_5_nf4", "9f1784f2462845a6867165897dad0422",
                 "c32195ff56ab60eb873db044c5d1c04686e2d92f",
                 "90487333b4f5dd65e7556ed618020f0cb48db9944f3862d128f84dd43cf6db10"),
}
# Mốc SHA-256 lấy trước khi phân tích, gồm cả nhật ký ngoài thư mục kết quả.
HASHES = {
    "zero_shot": {
        "class_metrics.csv": "e54f3eddd1d4e457fc94575f0b09f468057f2819ac1acc918efb32860b8d40eb",
        "config.json": "ac16f73c9783b2d44b94d0d945a1b9252e5b1b3207dac12a36d8f2ca89033e0e",
        "confusion_matrix.csv": "df6a5fc1093299c12647e04e23de3a5a9a28ef2e2f7b70b6f231f06d0899333d",
        "events.jsonl": "5c0506298ac3dd0d33eed993d7dced8085e821aa0e2eea353618f393242605cf",
        "metadata.json": "851dd7c51c49a70da3efcbe9495687c53d89b6f48ea695a243bf8f74ccb247a2",
        "metrics.json": "7a83566fd4565e8088df91cbf257b98293a726985274b7e047e32638016d0e57",
        "predictions.jsonl": "9484f9751871138ef6ff187c21b71e4098503f6141b4a662ef59672b4f3a8d0e",
        "resources.json": "c4ed26c39df5438d07812f2c29354c3047b212408c5c7e13907e1f2da8092a49"
    },
    "few_shot": {
        "class_metrics.csv": "1bc674edc3662cf2c1e3ec8d7437dbe8c6ee5139cb157ed33ce65fa7b2bd4d2d",
        "config.json": "6b239bf03969d822603030b518198b1ad36872f3f634376aaac4b6d3fb5d2ca6",
        "confusion_matrix.csv": "0f0d0f1c30c8ed7ab6c44ed0512a6b0e8b2967459f7e1bc683f6538ccee3dfb0",
        "events.jsonl": "69938739382f033fe509079919932760ab96f42dd8a25ffc76e183c9964feda6",
        "few_shot_manifest.json": "96d51705bfb4cf094b5cce147926ce5e64bfffe88d3328715315588e36e624f6",
        "metadata.json": "82e0cebf838763862442415341e09bef7496d1d07ffcc9c9fc4019407f2036a2",
        "metrics.json": "ac3277e0d4f8cecfd8dda28290f873d023519c547398e5e912fd51c55c06fbe3",
        "predictions.jsonl": "4aec1ccf814ea2483863f8efe646cb71a727d94a283482ec543b6755d9809a5e",
        "resources.json": "0e59b9cc976b4491990171376b6463fc36e74d902a8df01288611178c9076af7"
    }
}
FIGURES = (
    "18_e0_few_shot_confusion_matrix.png",
    "19_e0_few_shot_class_metrics.png",
    "20_e0_zero_vs_few_shot_metrics.png",
    "21_e0_zero_vs_few_shot_class_f1.png",
    "22_e0_zero_vs_few_shot_error_transition.png",
    "23_e0_zero_vs_few_shot_efficiency.png",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def near(actual, expected):
    require(np.allclose(actual, expected, rtol=0, atol=1e-12), "Số liệu không khớp.")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def research_hash(config):
    data = {key: dict(value) for key, value in config.items()}
    for key in ("experiment_id", "manifest_path"):
        data["experiment"].pop(key, None)
    for key in ("processed_dir", "metadata_path", "checksums_path"):
        del data["dataset"][key]
    return digest(json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False,
                             separators=(",", ":")).encode())


def read_run(method):
    experiment, run_id, commit, fingerprint = RUNS[method]
    files = {}
    for name, expected in HASHES[method].items():
        folder = "logs" if name == "events.jsonl" else "results"
        path = ROOT / folder / experiment / run_id / name
        require(path.resolve() == path, f"Đường dẫn không hợp lệ tại {name}.")
        raw = path.read_bytes()
        require(digest(raw) == expected, f"Sai SHA-256 của {method}/{name}.")
        if name.endswith(".csv"):
            files[name] = list(csv.reader(io.StringIO(raw.decode())))
        elif name.endswith(".jsonl"):
            files[name] = [json.loads(line) for line in raw.splitlines()]
        else:
            files[name] = json.loads(raw)

    cfg, meta = files["config.json"], files["metadata.json"]
    exp, res = cfg["experiment"], files["resources.json"]
    audit, events = res["audit"], files["events.jsonl"]
    require(meta["group"] == "E0" and meta["status"] == "completed" and meta["error"] is None
            and meta["run_id"] == run_id and meta["git"] == dict(commit=commit, dirty=False)
            and meta["experiment_id"] == exp["experiment_id"] == experiment
            and meta["method"] == exp["method"] == method and exp["split"] == "validation"
            and files["metrics.json"]["official"] is True, "Sai run chính thức.")
    require([e["event"] for e in events] == ["running", "validated", "completed"]
            and events[1]["fields"]["audit"] == audit and events[1]["fields"]["selected"] == N,
            "Sai nhật ký.")
    require(cfg == json.loads((ROOT / "configs/experiments" / (experiment + ".json")).read_bytes())
            and research_hash(cfg) == meta["config_sha256"] == audit["research_sha256"] == fingerprint,
            "Sai cấu hình nghiên cứu.")
    if method == "few_shot":
        manifest = files["few_shot_manifest.json"]
        examples = manifest["examples"]
        require(digest((ROOT / exp["manifest_path"]).read_bytes()) == HASHES[method]["few_shot_manifest.json"]
                == exp["manifest_sha256"] == audit["manifest_sha256"]
                and [r["original_index"] for r in examples] == exp["example_indices"] == [11194, 4614, 373, 1916, 4122]
                and [r["sentiment"] for r in examples] == exp["presentation_order"] == [0, 2, 1, 0, 2]
                and audit["token_sha256"] == "f06d220868bc1adb4a48620ca97f05af8bac3bf577993c2f53dda9b166b58830"
                and audit["truncated"] == audit["over_limit"] == 0, "Sai manifest hoặc dấu vân tay token.")
    return files


def indexed(rows, size):
    by_index = {}
    for row in rows:
        i = row["original_index"]
        require(type(i) is int and 0 <= i < size and i not in by_index, "Index sai hoặc trùng.")
        by_index[i] = row
    require(len(by_index) == size, "Thiếu index.")
    return [by_index[i] for i in range(size)]


def align(left, right, size=N):
    zero, few = indexed(left, size), indexed(right, size)
    truth = np.array([r["true_id"] for r in zero])
    require(np.array_equal(truth, [r["true_id"] for r in few]), "Nhãn thật không khớp.")
    return truth, np.array([r["predicted_id"] for r in zero]), np.array([r["predicted_id"] for r in few])


def confusion(truth, pred):
    """Cột cuối dành cho −1. Không bỏ mẫu sai định dạng."""
    require(truth.shape == pred.shape and truth.ndim == 1 and len(truth)
            and np.isin(truth, [0, 1, 2]).all() and np.isin(pred, [0, 1, 2, -1]).all(),
            "Sai miền nhãn hoặc kích thước.")
    return np.bincount(truth * 4 + np.where(pred == -1, 3, pred), minlength=12).reshape(3, 4)


def divide(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)


def scores(matrix):
    """Công thức dùng cho một hoặc nhiều ma trận 3 × 4, luôn giữ ba lớp."""
    support = matrix.sum(axis=-1)
    predicted = matrix.sum(axis=-2)[..., :3]
    tp = matrix.diagonal(axis1=-2, axis2=-1)
    total = support.sum(axis=-1)
    f1 = divide(2 * tp, support + predicted)
    return dict(precision=divide(tp, predicted), recall=divide(tp, support), f1=f1,
                accuracy=tp.sum(axis=-1) / total, macro_f1=f1.mean(axis=-1),
                weighted_f1=(f1 * support).sum(axis=-1) / total)


def verify_metrics(files, matrix):
    m = files["metrics.json"]
    support, counts = matrix.sum(1), matrix.sum(0)
    tp = matrix.diagonal()
    values = scores(matrix)
    values["macro_precision"] = values["precision"].mean()
    values["macro_recall"] = values["recall"].mean()
    require(m["row_labels"] == LABELS and m["column_labels"] == COLUMNS
            and m["confusion_matrix"] == matrix.tolist() and m["primary_metric"] == "macro_f1"
            and m["total"] == matrix.sum() == N and m["correct"] == tp.sum()
            and m["invalid_count"] == counts[3], "Sai số đếm.")
    near(m["invalid_rate"], counts[3] / N)
    for key, value in values.items():
        if key in ("precision", "recall", "f1"):
            near([r[key] for r in m["per_class"]], value)
        else:
            near(m[key], value)
    require([(r["id"], r["name"], r["support"]) for r in m["per_class"]]
            == list(zip(range(3), LABELS, support)), "Sai thứ tự lớp.")
    require(files["confusion_matrix.csv"] == [["true/predicted", *COLUMNS]] + [
        [name, *map(str, row)] for name, row in zip(LABELS, matrix)], "Sai CSV ma trận.")
    keys = ["id", "name", "precision", "recall", "f1", "support"]
    require(files["class_metrics.csv"] == [keys] + [[str(r[k]) for k in keys] for r in m["per_class"]],
            "Sai CSV lớp.")
    errors = int(N - tp.sum())
    return dict(**values, matrix=matrix, normalized=matrix / support[:, None], support=support,
                predicted=counts, fp=counts[:3] - tp, fn=support - tp, correct=int(tp.sum()),
                errors=errors, invalid_count=int(counts[3]), invalid_rate=counts[3] / N,
                error_shares={f"{i}→{j}": matrix[i, j] / errors for i in range(3) for j in range(3) if i != j})


def costs(files):
    rows = indexed(files["predictions.jsonl"], N)
    res = files["resources.json"]
    audit = res["audit"]
    labels = {label.casefold(): i for i, label in enumerate(LABELS)}
    times = []
    slots = 0
    for i, row in enumerate(rows):
        pred = labels.get(unicodedata.normalize("NFC", row["completion"]).strip().casefold(), -1)
        require(row["batch_index"] == i // 4 and row["predicted_id"] == pred
                and row["valid"] is (pred != -1) and row["predicted_name"] == COLUMNS[pred]
                and row["true_name"] == LABELS[row["true_id"]] and row["stop"] == "eos"
                and row["generated_tokens"] == 4, f"Sai dự đoán {i}.")
        if i % 4 == 0:
            batch = rows[i:i+4]
            slots += max(x["input_tokens"] for x in batch) * len(batch)
            times.append(row["batch_seconds"])
        require(row["batch_seconds"] == times[-1] > 0, "Thời gian lô không khớp.")
    real = sum(r["input_tokens"] for r in rows)
    generated = sum(r["generated_tokens"] for r in rows)
    require((audit["samples"], audit["batches"], audit["last"], audit["real"], audit["padded"], audit["padding"])
            == (N, len(times), len(batch), real, slots, slots - real), "Sai thống kê lô.")
    out = dict(real=real, padding=slots-real, padded=slots, generated=generated,
               loading=res["loading"]["elapsed_seconds"], generation=sum(times),
               loop=res["evaluation"]["elapsed_seconds"])
    near(out["generation"], res["generate_seconds"])
    for phase, key in (("generation", "rates"), ("loop", "loop_rates")):
        for name, count in (("samples", N), ("non_padding_tokens", real), ("generated_tokens", generated)):
            rate = count / out[phase]
            # Run Zero-shot chỉ ghi rates. Tính cả hai phạm vi từ số đếm và thời gian gốc.
            if key in res:
                near(res[key][name + "_per_second"], rate)
            out[phase + "_" + name] = rate
    for phase in ("loading", "evaluation"):
        stats = res[phase]
        for key in ("allocated", "reserved"):
            out[f"{phase}_{key}"] = stats[f"torch_peak_{key}_bytes"] / 2**20
        for mark in ("start", "end"):
            ram = stats["ram_" + mark]
            out[f"{phase}_{mark}_ram"] = ram["system_available_bytes"] / 2**30
            out[f"{phase}_{mark}_rss"] = ram["process_rss_bytes"] / 2**20
    return out


def paired(truth, zero, few):
    z, f, same = zero == truth, few == truth, zero == few
    masks = [z & f, ~z & ~f, ~z & f, z & ~f, same, ~same, ~z & ~f & ~same]
    groups = [np.ones(len(truth), bool)] + [truth == i for i in range(3)]
    counts = [[int((group & mask).sum()) for mask in masks] for group in groups]
    transition = np.zeros((4, 4), dtype=int)
    np.add.at(transition, (zero, few), 1)
    return counts, transition


def mcnemar(gain, loss):
    """Hai đuôi nhị thức đối xứng với p = 1/2, kể cả trường hợp không bất đồng."""
    n = gain + loss
    tail = sum(math.comb(n, i) for i in range(min(gain, loss) + 1))
    return min(1.0, 2 * tail / (1 << n))


def bootstrap(truth, zero, few, repetitions=10000, seed=42):
    """Lấy mẫu theo cặp, chia khối để giới hạn RAM, không phân tầng."""
    rng = np.random.Generator(np.random.PCG64(seed))
    n = len(truth)
    codes = [4 * truth + np.where(y == -1, 3, y) for y in (zero, few)]
    deltas = np.empty((repetitions, 6))
    missing = 0
    for start in range(0, repetitions, 100):
        size = min(100, repetitions - start)
        indices = rng.integers(0, n, size=(size, n), dtype=np.int64)
        # Mỗi dòng có 12 ô đếm riêng. Cùng ma trận chỉ số cho cả hai phương pháp.
        offsets = 12 * np.arange(size)[:, None]
        results = []
        for code in codes:
            bins = (code[indices] + offsets).ravel()
            cm = np.bincount(bins, minlength=12 * size).reshape(size, 3, 4)
            s = scores(cm)
            results.append(np.column_stack([s["macro_f1"], s["accuracy"], s["weighted_f1"], s["f1"]]))
        missing += int((cm.sum(axis=2) == 0).any(axis=1).sum())
        deltas[start:start+size] = results[1] - results[0]
    return np.percentile(deltas, [2.5, 97.5], axis=0, method="linear").T, missing


def analyze():
    left, right = (read_run(method) for method in RUNS)
    z, f = left["config.json"], right["config.json"]
    require(z["model"] == f["model"] and z["dataset"] == f["dataset"]
            and left["resources.json"]["gpu"] == right["resources.json"]["gpu"], "Khác mô hình, dữ liệu hoặc GPU.")
    changed = {k for k, v in z["experiment"].items() if f["experiment"].get(k) != v}
    require(changed == {"experiment_id", "method", "demonstrations", "max_input_length"}, "Sai khác cấu hình.")
    for key in ("dataset_id", "dataset_revision", "processed_version", "model_id", "model_revision",
                "tokenizer_id", "tokenizer_revision", "seed", "data_seed"):
        require(left["metadata.json"][key] == right["metadata.json"][key], f"Sai khác {key}.")
    rows, other = left["predictions.jsonl"], right["predictions.jsonl"]
    truth, zero, few = align(rows, other)
    require(all(y["input_tokens"] - x["input_tokens"] == 321
                for x, y in zip(indexed(rows, N), indexed(other, N))), "Sai chi phí ngữ cảnh.")
    base = verify_metrics(left, confusion(truth, zero))
    context = verify_metrics(right, confusion(truth, few))
    counts, transition = paired(truth, zero, few)
    gain, loss = counts[0][2:4]
    require(gain - loss == context["correct"] - base["correct"] == 18, "Sai đối chiếu ghép cặp.")
    a, b = costs(left), costs(right)
    intervals, missing = bootstrap(truth, zero, few)
    return dict(zero=base, few=context, pairs=counts, transition=transition,
                intervals=intervals, missing=missing, p=mcnemar(gain, loss),
                costs={k: [x, b[k], b[k] - x, (b[k] - x) / x] for k, x in a.items()},
                differences={k: context[k] - base[k] for k in
                             ("macro_f1", "accuracy", "weighted_f1", "macro_precision", "macro_recall",
                              "precision", "recall", "f1")})


def number(x, digits=2):
    return f"{x:,.{digits}f}".translate(str.maketrans(",.", ".,"))


def render(data, folder):
    """Tạo tệp mới độc quyền, kiểm tra cả sáu tên trước khi vẽ."""
    targets = [folder / name for name in FIGURES]
    for path in targets:
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    from matplotlib import rc_context
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure

    navy, blue, orange, teal, muted = "#17344B", "#2980B9", "#C45C0B", "#126C77", "#496379"
    z, f = data["zero"], data["few"]

    def canvas(title, subtitle, note):
        fig = Figure(figsize=(11, 6.3), dpi=300, facecolor="white")
        fig.text(.5, .918, title, weight="bold", fontsize=18, ha="center")
        fig.text(.5, .855, f"{subtitle}   •   UIT-VSFC Validation   •   1.583 phản hồi",
                 ha="center", fontsize=12, color=muted)
        fig.text(.5, .043, note, ha="center", fontsize=10.5, color=muted)
        return fig

    def save(fig, index):
        with targets[index].open("xb") as stream:
            fig.savefig(stream, format="png", dpi=300)
        fig.clear()

    def grid(ax, axis="y"):
        ax.set_axisbelow(True)
        ax.grid(axis=axis, color="#E5EBEF")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, pad=8)

    def heatmap():
        fig = canvas("Ma trận nhầm lẫn theo nhãn thật", "E0 Few-shot",
                     "Mỗi ô ghi số phản hồi và tỷ lệ trong hàng. Màu đậm hơn biểu thị tỷ lệ cao hơn.")
        ax = fig.add_axes([.19, .21, .63, .59])
        scale = LinearSegmentedColormap.from_list("e0", ["#EFF6FA", "#94C7E2", blue, navy])
        im = ax.imshow(f["normalized"], cmap=scale, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        ax.set_xticks(range(4), COLUMNS)
        ax.set_yticks(range(3), LABELS)
        ax.set_xlabel("Nhãn dự đoán", labelpad=12, weight="bold")
        ax.set_ylabel("Nhãn thật", labelpad=10, weight="bold")
        ax.tick_params(length=0, pad=8)
        for (i, j), value in np.ndenumerate(f["normalized"]):
            color = "white" if value > .56 else navy
            ax.text(j, i-.105, str(f["matrix"][i, j]), ha="center", va="center",
                    weight="bold", color=color, fontsize=16)
            ax.text(j, i+.145, number(value * 100) + "%", ha="center", va="center", color=color)
        bar = fig.colorbar(im, cax=fig.add_axes([.85, .21, .016, .59]))
        bar.set_ticks(np.linspace(0, 1, 6), labels=[f"{i}%" for i in range(0, 101, 20)])
        save(fig, 0)

    def grouped(index, title, labels, series, note):
        fig = canvas(title, "E0 Few-shot" if index == 1 else "E0", note)
        ax = fig.add_axes([.09, .168, .88, .53])
        grid(ax)
        width = .8 / len(series)
        x = np.arange(3)
        for k, (name, values, color) in enumerate(series):
            pos = x + (k - (len(series)-1)/2) * width
            bars = ax.bar(pos, 100*np.array(values), width*.88, label=name, color=color)
            ax.bar_label(bars, labels=[number(100*v)+"%" for v in values],
                         padding=4, fontsize=10, weight="bold")
        ax.set_xticks(x, labels, fontsize=12)
        ax.set_ylim(0, 108)
        ax.set_yticks(range(0, 101, 20), [f"{i}%" for i in range(0, 101, 20)])
        fig.legend(loc="center", bbox_to_anchor=(.5, .773), ncol=len(series), frameon=False)
        save(fig, index)

    def pairs():
        both, wrong, gain, loss = data["pairs"][0][:4]
        fig = canvas("Kết quả ghép cặp theo từng phản hồi", "E0  •  Zero-shot → Few-shot",
                     f"Trong {wrong} mẫu cùng sai, có {data['pairs'][0][6]} mẫu đổi nhãn dự đoán.")
        ax = fig.add_axes([.285, .19, .65, .59])
        grid(ax, "x")
        labels = ["Cả hai cùng đúng", "Cả hai cùng sai", "Sai → Đúng", "Đúng → Sai"]
        values = [both, wrong, gain, loss]
        bars = ax.barh(range(4), values, height=.58, color=[blue, "#6B8296", teal, orange])
        ax.set_yticks(range(4), labels, fontsize=12)
        ax.invert_yaxis()
        ax.set_xlim(0, 1630)
        ax.set_xticks(range(0, 1501, 300), [number(i, 0) for i in range(0, 1501, 300)])
        ax.set_xlabel("Số phản hồi", weight="bold", labelpad=9)
        ax.bar_label(bars, labels=[f"{number(v, 0)}  ({number(100*v/N)}%)" for v in values],
                     padding=6, fontsize=11, weight="bold")
        save(fig, 4)

    def efficiency():
        fig = canvas("Chi phí và thông lượng suy luận", "E0",
                     "Token vào không gồm PAD. Thông lượng tính trên toàn vòng. Bộ nhớ là đỉnh allocated của PyTorch.")
        for i, (title, unit, key, digits) in enumerate([
                ("Đầu vào", "token thực", "real", 0),
                ("Thông lượng", "mẫu/giây", "loop_samples", 2),
                ("Bộ nhớ GPU", "MiB", "evaluation_allocated", 2)]):
            ax = fig.add_axes([.072+i*.325, .2, .238, .48])
            grid(ax)
            values = data["costs"][key][:2]
            bars = ax.bar([0, 1], values, width=.61, color=[blue, teal])
            ax.set_title(f"{title} ({unit})", fontsize=12, weight="bold", pad=14)
            ax.set_xticks([0, 1], ["Zero-shot", "Few-shot"])
            ax.set_ylim(0, max(values)*1.22)
            ticks = [200000, 3, 600][i] * np.arange(5)
            ticks = ticks[ticks <= ax.get_ylim()[1]]
            ax.set_yticks(ticks, [number(t, 0) for t in ticks], fontsize=9)
            ax.bar_label(bars, labels=[number(v, digits) for v in values], padding=4, weight="bold")
        save(fig, 5)

    with rc_context({"font.family": "DejaVu Sans", "font.size": 11, "text.color": navy,
                     "axes.labelcolor": navy, "axes.titlecolor": navy, "xtick.color": navy,
                     "ytick.color": navy, "axes.edgecolor": "#BCCAD2"}):
        heatmap()
        grouped(1, "Kết quả phân loại theo lớp cảm xúc", LABELS,
                [("Precision", f["precision"], blue), ("Recall", f["recall"], orange),
                 ("F1", f["f1"], teal)], "Số mẫu thật theo thứ tự ba lớp là 705, 73 và 805.")
        keys = ["accuracy", "macro_f1", "weighted_f1"]
        grouped(2, "Chỉ số tổng thể trên cùng tập Validation", ["Accuracy", "Macro-F1", "Weighted-F1"],
                [(name, [s[k] for k in keys], color) for name, s, color in
                 [("Zero-shot", z, blue), ("Few-shot", f, teal)]],
                "Macro-F1 là chỉ số chính. Mỗi lớp có trọng số bằng nhau khi tính trung bình.")
        grouped(3, "F1 theo lớp cảm xúc", LABELS,
                [("Zero-shot", z["f1"], blue), ("Few-shot", f["f1"], teal)],
                "Hai phương pháp được đánh giá trên cùng 1.583 phản hồi, với cùng ánh xạ nhãn.")
        pairs()
        efficiency()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", type=Path, metavar="THƯ_MỤC",
                        help="Tạo sáu hình mới trong thư mục có sẵn, không ghi đè.")
    args = parser.parse_args()
    result = analyze()
    if args.figures:
        render(result, args.figures)
    print(json.dumps(result, default=lambda x: x.tolist(), ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
