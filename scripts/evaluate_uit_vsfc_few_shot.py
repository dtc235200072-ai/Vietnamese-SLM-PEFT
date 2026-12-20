"""Đánh giá E0 năm ví dụ trên UIT-VSFC. Mặc định kiểm định ngoại tuyến trên CPU."""

import argparse
from collections import Counter
import gc
import hashlib
from importlib.metadata import version
from io import BytesIO
from itertools import chain
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import evaluate_uit_vsfc_zero_shot as e0
from scripts import profile_uit_vsfc_few_shot_tokens as profile
from src.config import read_json, validate_metadata
from src.data import few_shot as fs
from src.data.few_shot import require
from src.e0_config import load_e0
from src.e0_few_shot_config import load_few_shot

TOKEN_SHA256 = "f06d220868bc1adb4a48620ca97f05af8bac3bf577993c2f53dda9b166b58830"
VALIDATION_SHA256 = "1a87d0cd7bb277683b475019dc1885ff7e4addbaff819c964c567ee313edc80b"


def manifest_bytes(config):
    """Đối chiếu danh mục cố định, không gọi lại hàm chọn mẫu."""
    exp = config.experiment
    path = ROOT / exp.manifest_path
    require(path.resolve() == fs.MANIFEST, "Sai đường dẫn manifest.")
    raw = path.read_bytes()
    require(fs.digest(raw) == exp.manifest_sha256 == fs.MANIFEST_SHA256, "Sai SHA-256 manifest.")
    data = json.loads(raw)
    examples = data["examples"]
    require(data["source_split"] == "train" and data["source_sha256"] == fs.TRAIN_SHA256
            and data["dataset"] == config.dataset.dataset_id
            and data["dataset_revision"] == config.dataset.dataset_revision
            and data["processed_version"] == config.dataset.processed_version
            and data["few_shot_seed"] == exp.few_shot_seed
            and data["demonstrations"] == len(examples) == exp.demonstrations
            and [r["original_index"] for r in examples] == exp.example_indices
            and [r["sentiment"] for r in examples] == exp.presentation_order == data["presentation_order"]
            and data["class_counts"] == [exp.presentation_order.count(i) for i in range(3)] == [2, 1, 2],
            "Sai hợp đồng năm ví dụ Train.")
    return raw


def references(config):
    """Chỉ đọc nhãn sau khi đã dựng xong toàn bộ đầu vào."""
    import pyarrow.parquet as pq

    raw = (fs.DATA / "text/validation.parquet").read_bytes()
    require(fs.digest(raw) == VALIDATION_SHA256, "Sai nguồn nhãn Validation.")
    table = pq.ParquetFile(BytesIO(raw)).read(columns=["original_index", "sentiment"])
    indices = table["original_index"].to_pylist()
    labels = table["sentiment"].to_pylist()
    require(indices == list(range(config.experiment.expected_samples))
            and Counter(labels) == {0: 705, 1: 73, 2: 805}, "Sai chỉ số hoặc nhãn Validation.")
    return dict(zip(indices, labels, strict=True))


def encode_sample(tokenizer, context, query, limit):
    i = query["original_index"]
    feature = fs.encode_query(tokenizer, context, query["sentence_model"])
    length = len(feature["input_ids"])
    require(length <= limit, f"original_index={i} dài {length} token, vượt giới hạn {limit}.")
    return dict(original_index=i, sequence_length=length, **feature)


def validation(config):
    context = fs.load_prompt_context()
    queries, saved = profile.validation(context)
    tokenizer, window = profile.local_tokenizer()
    exp = config.experiment
    require(exp.max_input_length + exp.generation.max_new_tokens <= window, "Vượt ngữ cảnh.")
    # Dùng đúng thứ tự và cách mã hóa từng dòng của bước 14.4.3.
    fingerprint = hashlib.sha256()
    for row in saved:
        fingerprint.update(fs.serialize(["zero", row["original_index"], row["input_ids"]]) + b"\n")
    dataset = []
    for query, baseline in zip(queries, saved, strict=True):
        row = encode_sample(tokenizer, context, query, exp.max_input_length)
        i = row["original_index"]
        require(i == baseline["original_index"] and row["sequence_length"] - len(baseline["input_ids"]) == 321,
                f"Sai thứ tự hoặc chi phí minh họa ở {i}.")
        fingerprint.update(fs.serialize(["few", i, row["input_ids"]]) + b"\n")
        dataset.append(row)
    require(fingerprint.hexdigest() == TOKEN_SHA256, "Token khác kết quả 14.4.3.")
    return dataset, references(config), tokenizer


def audit_loader(dataset, config):
    """Kiểm tra từng hàng sau đệm và tìm lô rộng nhất theo thứ tự nguồn."""
    exp = config.experiment
    seen, lengths = [], []
    widest = {}
    slots = 0
    for number, (indices, batch) in enumerate(e0.make_loader(dataset, config)):
        require(set(batch) == {"input_ids", "attention_mask"}
                and all(t.device.type == "cpu" for t in batch.values()), "Sai đầu vào CPU.")
        width = batch["input_ids"].size(1)
        real = 0
        for i, ids, mask in zip(indices, batch["input_ids"].tolist(),
                                batch["attention_mask"].tolist(), strict=True):
            source = dataset[i]["input_ids"]
            length = len(source)
            pad = width - length
            require(0 <= pad and length <= exp.max_input_length
                    and ids == [config.model.pad_token_id] * pad + source
                    and mask == [0] * pad + [1] * length, f"Sai đệm trái ở {i}.")
            real += length
            lengths.append(length)
        require(width == max(dataset[i]["sequence_length"] for i in indices), "Sai chiều rộng lô.")
        positions = width * len(indices)
        if width > widest.get("width", 0):
            widest = dict(batch_index=number, indices=indices, width=width, slots=positions,
                          real=real, padding=positions-real)
        slots += positions
        seen.extend(indices)
    require(seen == list(range(exp.expected_samples)), "Thiếu, trùng hoặc đảo thứ tự Validation.")
    stats = profile.summary(lengths)
    require((number+1, len(indices), sum(lengths), slots, widest["width"],
             stats["p50"], stats["p95"], stats["p99"]) == (396, 3, 635703, 652421, 553, 399, 421, 439),
            "Thống kê Validation khác bước 14.4.3.")
    return dict(samples=len(seen), unique=len(set(seen)), missing=0, duplicates=0,
                batch_size=exp.batch_size, batches=number+1, last=len(indices), real=sum(lengths),
                padded=slots, padding=slots-sum(lengths), widest=widest, summary=stats,
                over_limit=sum(x > exp.max_input_length for x in lengths), truncated=0)


def smoke_plan(widest):
    """Giữ nguyên lô rộng nhất, chỉ chạy các chỉ số giao nhau một lần."""
    first = list(range(7))
    overlap = sorted(set(first).intersection(widest))
    groups = [[i for i in first if i not in overlap], widest]
    return dict(first_seven=first, widest=widest, overlap=overlap, groups=[g for g in groups if g])


def preflight(config):
    from src.utils.experiment import _encode

    exp = config.experiment
    _encode(config.to_dict())
    manifest_bytes(config)
    # Metadata mô tả kế hoạch huấn luyện 256, không dùng trần suy luận 576 để so khớp.
    validate_metadata(load_e0(), root=ROOT)
    snapshot = (ROOT / ".cache/huggingface/hub" / ("models--" + config.model.model_id.replace("/", "--"))
                / "snapshots" / config.model.model_revision)
    defaults = read_json(snapshot / "generation_config.json")
    gen = exp.generation
    require(defaults["eos_token_id"] == gen.eos_token_id and defaults["pad_token_id"] == gen.pad_token_id
            and defaults["repetition_penalty"] == gen.repetition_penalty, "Sai cấu hình sinh snapshot.")
    dataset, refs, tokenizer = validation(config)
    audit = audit_loader(dataset, config)
    audit.update(research_sha256=config.research_hash(), manifest_sha256=exp.manifest_sha256,
                 token_sha256=TOKEN_SHA256, overhead_per_sample=321, overlap_validation=0,
                 max_input_length=exp.max_input_length, max_new_tokens=gen.max_new_tokens,
                 smoke_plan=smoke_plan(audit["widest"]["indices"]))
    _encode(audit)
    return dataset, refs, tokenizer, audit


def select_loader(dataset, refs, config, plan):
    if plan is None:
        return e0.make_loader(dataset, config), refs
    # Từng nhóm có DataLoader riêng để lô ba mẫu không hút thêm mẫu của lô rộng nhất.
    groups = plan["groups"]
    selected = {i: refs[i] for indices in groups for i in indices}
    loaders = [e0.make_loader([dataset[i] for i in indices], config) for indices in groups]
    return chain.from_iterable(loaders), selected


def execute(config, *, smoke, root=ROOT):
    """Chỉ đi vào nhánh GPU khi CLI chọn rõ smoke-test hoặc run."""
    import torch
    from src.utils.experiment import start_run
    from src.utils.reproducibility import seed_everything
    from src.utils.resources import measure_phase, throughput

    exp = config.experiment
    device = exp.quantization.device
    with start_run(config, root=root, group="smoke" if smoke else "E0", method=exp.method) as run:
        dataset, refs, tokenizer, audit = preflight(config)
        plan = audit["smoke_plan"] if smoke else None
        loader, refs = select_loader(dataset, refs, config, plan)
        with (run.results / "few_shot_manifest.json").open("xb") as stream:
            stream.write(manifest_bytes(config))
        run.event("validated", audit=audit, selected=len(refs), smoke_groups=plan,
                  official=not smoke, bitsandbytes=version("bitsandbytes"))
        seed_everything(exp.seed, deterministic=False)
        torch.cuda.manual_seed_all(exp.seed)
        require(torch.cuda.is_bf16_supported(), "GPU không hỗ trợ BF16.")
        resources = dict(audit=audit, gpu=torch.cuda.get_device_name(0), selected=len(refs),
                         cuda=torch.version.cuda, capability=torch.cuda.get_device_capability(0))
        try:
            with measure_phase("model_loading", device=device) as loading:
                resources["loading"] = loading
                model = e0.load_base(config)
            with measure_phase("evaluation", device=device) as evaluation:
                resources["evaluation"] = evaluation
                rows, seconds = e0.predict(model, tokenizer, loader, config)
        except Exception:
            run.write_resources(resources)
            raise
        counts = dict(samples=len(rows), generated_tokens=sum(r["generated_tokens"] for r in rows),
                      non_padding_tokens=sum(r["input_tokens"] for r in rows))
        resources.update(generate_seconds=seconds, rates=throughput(seconds, **counts),
                         loop_rates=throughput(evaluation["elapsed_seconds"], **counts))
        e0.save_outputs(run, config, rows, refs, resources, official=not smoke)
    return run.run_id


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="Kiểm định toàn bộ Validation trên CPU")
    modes.add_argument("--smoke-test", action="store_true", help="GPU, bảy mẫu đầu và lô rộng nhất")
    modes.add_argument("--run", action="store_true", help="GPU, đánh giá Validation chính thức")
    args = parser.parse_args(argv)
    e0.offline()
    config = load_few_shot()
    import torch

    if not (args.run or args.smoke_test):
        require(not torch.cuda.is_initialized(), "CUDA đã khởi tạo trước dry-run.")
        _, _, _, audit = preflight(config)
        require(not torch.cuda.is_initialized(), "Dry-run đã khởi tạo CUDA.")
        print(json.dumps(dict(mode="dry-run", cuda_initialized=False, **audit), allow_nan=False))
        return
    try:
        print(execute(config, smoke=args.smoke_test))
    finally:
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
