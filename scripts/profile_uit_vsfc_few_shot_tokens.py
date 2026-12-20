"""Khảo sát token E0 trên CPU, chỉ đọc Train và Validation v1."""

import argparse
import hashlib
from importlib.metadata import version
from io import BytesIO
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import few_shot as fs
from src.data.few_shot import require
from src.e0_config import load_e0

LIMITS = (256, 384, 512, 576, 640, 768)
FIGURES = ("15_e0_few_shot_token_distribution.png", "16_e0_zero_vs_few_shot_token_length.png",
           "17_e0_few_shot_token_coverage.png")


def local_tokenizer():
    """Khóa snapshot theo cả revision, đường dẫn cục bộ và SHA-256."""
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", USE_HUB_KERNELS="0")
    from transformers import AutoTokenizer

    config = load_e0()
    model = config.model
    snapshot = (ROOT / ".cache/huggingface/hub" / ("models--" + model.tokenizer_id.replace("/", "--"))
                / "snapshots" / model.tokenizer_revision)
    require(snapshot.resolve() == snapshot, "Sai đường dẫn snapshot.")
    for name, expected in {
        "config.json": "eed00b17e22553979d090fa492e587e92885e328914c8e0b0b78f0a0d3576b3b",
        "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
        "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
    }.items():
        require(fs.digest((snapshot / name).read_bytes()) == expected, f"Sai {name}.")
    tok = AutoTokenizer.from_pretrained(str(snapshot), revision=model.tokenizer_revision,
                                        use_fast=True, local_files_only=True, trust_remote_code=False)
    require(tok.is_fast and fs.digest(tok.chat_template.encode()) == model.chat_template_sha256
            and tok.eos_token_id == 151645 and tok.pad_token_id == 151643
            and len(tok) == 151665
            and tok.convert_tokens_to_ids("<|im_start|>") == 151644, "Sai tokenizer Qwen.")
    return tok, json.loads((snapshot / "config.json").read_bytes())["max_position_embeddings"]


def validation(context):
    """Loại nhãn ngay khi chọn cột. So khớp thứ tự trước khi ghép hai bảng."""
    import pyarrow.parquet as pq

    def read(name, checksum, columns):
        path = fs.DATA / name
        require(path.resolve() == path, "Liên kết dữ liệu không hợp lệ.")
        data = path.read_bytes()
        require(fs.digest(data) == checksum, f"Sai SHA-256 {name}.")
        entries = (fs.DATA / "checksums.sha256").read_text(encoding="utf-8").splitlines()
        require([line for line in entries if line.endswith("  " + name)] == [checksum + "  " + name],
                f"Sai danh mục checksum {name}.")
        rows = pq.ParquetFile(BytesIO(data)).read(columns=columns).to_pylist()
        require([row["original_index"] for row in rows] == list(range(1583)), "Sai index Validation.")
        return rows

    text = read("text/validation.parquet",
                "1a87d0cd7bb277683b475019dc1885ff7e4addbaff819c964c567ee313edc80b",
                ["original_index", "sentence_model", "sentence_audit"])
    require(context.audit_keys.isdisjoint(row["sentence_audit"] for row in text),
            "Trùng ví dụ Train với Validation.")
    tokens = read("qwen2_5_3b_instruct/validation.parquet",
                  "90eaaa3676848f79d1673d904539c39c228a08eaf556649da8606449dbc1ddfd",
                  ["original_index", "input_ids", "attention_mask", "sequence_length", "prompt_length"])
    return text, tokens


def summary(lengths):
    require(bool(lengths) and all(type(x) is int and x > 0 for x in lengths), "Sai độ dài.")
    values = np.asarray(lengths)
    percentiles = [25, 50, 75, 90, 95, 99]
    stats = np.percentile(values, percentiles, method="linear")
    return dict(n=len(lengths), total=sum(lengths), mean=float(values.mean()),
                std=float(values.std(ddof=0)), minimum=min(lengths), maximum=max(lengths),
                **{f"p{k}": float(x) for k, x in zip(percentiles, stats, strict=True)})


def overhead(zero, few):
    require(bool(zero) and sum(zero) > 0, "Thiếu mốc Zero-shot.")
    delta = [b - a for a, b in zip(zero, few, strict=True)]
    return dict(total=sum(delta), minimum=min(delta), maximum=max(delta), mean=sum(delta)/len(delta),
                median=float(np.median(delta)), distinct=len(set(delta)),
                ratio=sum(few)/sum(zero), increase=sum(delta)/sum(zero),
                constant=len(set(delta)) == 1)


def coverage(lengths, limit):
    require(limit > 0 and lengths and min(lengths) > 0, "Độ dài không hợp lệ.")
    excess = [x - limit for x in lengths if x > limit]
    n = len(lengths)
    return dict(covered=n-len(excess), coverage=(n-len(excess))/n, above=len(excess),
                above_rate=len(excess)/n, excess=sum(excess), maximum=max(excess, default=0),
                fixed_pad=sum(max(0, limit-x) for x in lengths)/(n*limit))


def padding(lengths, size):
    """Dãy đã xác minh có original_index bằng vị trí. Tính cả lô cuối."""
    require(size > 0 and lengths and min(lengths) > 0, "Lô hoặc độ dài không hợp lệ.")
    groups = [lengths[i:i+size] for i in range(0, len(lengths), size)]
    widths = [max(g) for g in groups]
    slots = [w * len(g) for w, g in zip(widths, groups, strict=True)]
    longest = max(widths)
    indices = [list(range(i*size, i*size+len(groups[i]))) for i, w in enumerate(widths) if w == longest]
    pad = sum(slots) - sum(lengths)
    return dict(batches=len(groups), last=len(groups[-1]), real=sum(lengths), pad=pad,
                slots=sum(slots), pad_rate=pad/sum(slots), mean_width=sum(widths)/len(widths),
                max_width=longest, longest=indices, max_slots=max(slots))


def audit_batches(tok, features, expected):
    """Đệm thật bằng tokenizer và kiểm định từng tensor trên CPU."""
    real = slots = batches = 0
    for start in range(0, len(features), 4):
        group = features[start:start+4]
        batch = tok.pad(group, padding=True, padding_side="left", return_attention_mask=True,
                        return_tensors="pt", verbose=False)
        require(set(batch) == {"input_ids", "attention_mask"} and
                all(t.device.type == "cpu" for t in batch.values()), "Sai trường hoặc thiết bị.")
        width = max(len(row["input_ids"]) for row in group)
        for row, ids, mask in zip(group, batch["input_ids"].tolist(),
                                  batch["attention_mask"].tolist(), strict=True):
            n = len(row["input_ids"])
            require(ids == [tok.pad_token_id]*(width-n) + row["input_ids"]
                    and mask == [0]*(width-n) + [1]*n, "Sai đệm trái.")
            real += sum(mask)
            slots += len(ids)
        batches += 1
    require((batches, real, slots) == (expected["batches"], expected["real"], expected["slots"]),
            "Lô CPU khác mô phỏng.")


def demo_costs(ids):
    """Cắt trực tiếp trên ID hội thoại đầy đủ, gồm cả role và xuống dòng."""
    starts = [i for i, token in enumerate(ids) if token == 151644]
    costs = []
    for j, index in enumerate(fs.INDICES):
        a, b, c = starts[1+2*j:4+2*j]
        costs.append(dict(index=index, user=b-a-5, label=c-b-5, structure=10, total=c-a))
    return costs


def profile():
    import torch

    require(not torch.cuda.is_initialized(), "CUDA đã khởi tạo.")
    context = fs.load_prompt_context()
    queries, saved = validation(context)
    tok, window = local_tokenizer()
    lengths, results = {}, {}
    fingerprint = hashlib.sha256()
    for mode in ("zero", "few"):
        rows = []
        for query, baseline in zip(queries, saved, strict=True):
            i = query["original_index"]
            feature = fs.encode_query(tok, context, query["sentence_model"], zero_shot=mode == "zero")
            ids = feature["input_ids"]
            if mode == "zero":
                require(ids == baseline["input_ids"] and feature["attention_mask"] == baseline["attention_mask"]
                        and len(ids) == baseline["sequence_length"] == baseline["prompt_length"],
                        f"Zero-shot khác v1 ở {i}.")
            else:
                # Xác minh hai phía của đoạn chèn trước khi quy chi phí cho các lượt minh họa.
                start = ids.index(151644, 1)
                stop = [j for j, x in enumerate(ids) if x == 151644][-2]
                if i == 0:
                    block = ids[start:stop]
                    results["demos"] = demo_costs(ids)
                require(ids[start:stop] == block and ids[:start] + ids[stop:] == baseline["input_ids"],
                        f"Ranh giới token thay đổi ở {i}.")
            fingerprint.update(fs.serialize([mode, i, ids]) + b"\n")
            rows.append(feature)
        values = [len(row["input_ids"]) for row in rows]
        lengths[mode] = values
        batches = {size: padding(values, size) for size in (1, 2, 4, 8)}
        audit_batches(tok, rows, batches[4])
        if mode == "zero":
            require([batches[4][k] for k in ("real", "pad", "slots", "batches", "last", "max_width")]
                    == [127560, 16718, 144278, 396, 3, 232], "Sai mốc Zero-shot.")
        results[mode] = dict(summary=summary(values), batches=batches,
                             coverage={limit: coverage(values, limit) for limit in LIMITS})
    results["overhead"] = overhead(lengths["zero"], lengths["few"])
    require(sum(d["total"] for d in results["demos"]) * len(queries) == results["overhead"]["total"],
            "Sai phân rã token.")
    require(max(lengths["few"]) + 16 <= window, "Vượt ngữ cảnh đã khai báo.")
    require(not torch.cuda.is_initialized(), "CUDA đã khởi tạo.")
    results.update(token_sha256=fingerprint.hexdigest(), context_window=window, cuda_initialized=False,
                   tokenizer_class=type(tok).__name__, tokenizer_revision=load_e0().model.tokenizer_revision,
                   manifest_sha256=fs.digest(fs.MANIFEST.read_bytes()),
                   std_ddof=0, percentile_method="linear",
                   audit=dict(samples=len(queries), overlap=0, zero_ids_matched=len(saved),
                              messages_per_few_query=12, im_start=13, im_end=12,
                              padding_audited_batch_size=4, truncated=0),
                   versions={name: version(name) for name in
                             ("numpy", "torch", "transformers", "tokenizers", "pyarrow", "matplotlib")})
    return results, lengths


def plot(results, lengths):
    """Tạo ba PNG 300 DPI mới, cùng bảng màu với các hình E0 đã lưu."""
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    paths = [ROOT / "figures" / name for name in FIGURES]
    require(all(not p.exists() for p in paths), "Hình đích đã tồn tại, hãy dùng --check-only.")
    # Các số 15–17 đã được kiểm tra trống trước lần tạo đầu tiên.
    for number in (15, 16, 17):
        require(not list((ROOT / "figures").glob(f"{number}_*")), f"Đã có hình số {number}.")
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "text.color": "#17344B", "axes.labelcolor": "#17344B",
                         "xtick.color": "#17344B", "ytick.color": "#17344B",
                         "axes.edgecolor": "#BCCAD2"})
    blue, orange, teal = "#2980B9", "#C45C0B", "#126C77"

    def canvas(title, note):
        fig = Figure(figsize=(11.5, 6.8), dpi=300, facecolor="white")
        FigureCanvasAgg(fig)
        fig.suptitle(title, fontsize=17, weight="bold", y=.97)
        fig.text(.5, .91, "UIT-VSFC Validation · 1.583 mẫu · Tokenizer Qwen2.5-3B-Instruct",
                 ha="center", color="#496379")
        fig.text(.5, .035, note, ha="center", fontsize=10, color="#496379")
        ax = fig.add_axes([.10, .15, .85, .68])
        ax.grid(axis="y", color="#E5EBEF", zorder=0)
        return fig, ax

    s = results["few"]["summary"]
    fig, ax = canvas("Phân bố độ dài đầu vào Few-shot", "Đo trên CPU, chưa đệm và chưa cắt chuỗi.")
    ax.hist(lengths["few"], bins=35, color=teal, alpha=.85, edgecolor="white", zorder=3)
    for name, value, color, style in (
        ("Trung bình", s["mean"], blue, "-"), ("Trung vị", s["p50"], orange, "--"),
        ("P95", s["p95"], blue, ":"), ("P99", s["p99"], orange, ":"),
        ("Lớn nhất", s["maximum"], "#17344B", "--")):
        ax.axvline(value, color=color, linestyle=style, linewidth=1.6,
                   label=f"{name} = {value:.2f}")
    ax.set(xlabel="Số token đầu vào mỗi mẫu", ylabel="Số mẫu")
    ax.legend(frameon=True, facecolor="white", framealpha=1, edgecolor="none", loc="upper right")
    figures = [fig]

    delta = results["overhead"]
    note = (f"Phần tăng thêm mỗi mẫu = {delta['minimum']} token" if delta["constant"] else
            f"Phần tăng thêm mỗi mẫu từ {delta['minimum']} đến {delta['maximum']} token")
    fig, ax = canvas("Độ dài Zero-shot và Few-shot trên cùng Validation", note)
    bins = np.arange(0, max(lengths["few"]) + 11, 10)
    ax.hist(lengths["zero"], bins=bins, color=blue, alpha=.85, label="Zero-shot", zorder=3)
    ax.hist(lengths["few"], bins=bins, color=teal, alpha=.85, label="Few-shot", zorder=3)
    height = ax.get_ylim()[1] * .77
    left, right = results["zero"]["summary"]["p50"], s["p50"]
    ax.annotate("", (left, height), (right, height), arrowprops=dict(arrowstyle="<->", color=orange))
    ax.text((left+right)/2, height*1.04, f"Chênh trung vị {right-left:g} token", ha="center", color=orange)
    ax.set(xlabel="Số token đầu vào mỗi mẫu", ylabel="Số mẫu", xlim=(0, bins[-1]))
    ax.legend(frameon=False, loc="upper right")
    figures.append(fig)

    fig, ax = canvas("Độ bao phủ Few-shot theo giới hạn đầu vào",
                     "ECDF từ độ dài gốc · Vượt ngưỡng chỉ được mô phỏng bằng số đếm.")
    values = np.sort(lengths["few"])
    ax.step(np.r_[0, values, max(LIMITS)+25],
            np.r_[0, np.arange(1, len(values)+1)/len(values)*100, 100],
            where="post", color=teal, linewidth=2, label="Tỷ lệ bao phủ tích lũy")
    # Hai hàng chú giải tránh chữ chồng lấn ở vùng bao phủ 100%.
    for j, limit in enumerate(LIMITS):
        c = results["few"]["coverage"][limit]
        ax.axvline(limit, color="#BCCAD2", linewidth=.9, linestyle="--")
        ax.plot(limit, c["coverage"]*100, "o", color=orange, zorder=4)
        ax.text(limit, 115 if j % 2 == 0 else 105,
                f"{limit}\nVượt {c['above']}", ha="center", va="center", fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set(xlabel="Giới hạn đầu vào (token)", ylabel="Tỷ lệ bao phủ (%)",
           xlim=(220, max(LIMITS)+25), ylim=(-3, 123), yticks=np.arange(0, 101, 20))
    ax.legend(frameon=False, loc="center right")
    figures.append(fig)
    for path, fig in zip(paths, figures, strict=True):
        with path.open("xb") as stream:
            fig.savefig(stream, format="png", dpi=300)
        fig.clear()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check-only", action="store_true", help="Đo lại, chỉ in JSON ra stdout")
    modes.add_argument("--figures", action="store_true", help="Tạo mới ba hình, không ghi đè")
    args = parser.parse_args(argv)
    results, lengths = profile()
    if args.figures:
        plot(results, lengths)
    print(json.dumps(results, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
