"""E0 UIT-VSFC. Mặc định chỉ kiểm định Validation trên CPU."""

import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]


def offline():
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_DEACTIVATE_ASYNC_LOAD="1", USE_HUB_KERNELS="0",
                      HF_HUB_DISABLE_PROGRESS_BARS="1", HF_HUB_DISABLE_TELEMETRY="1")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def local_options(config):
    return dict(cache_dir=str(ROOT / ".cache/huggingface/hub"), local_files_only=True,
                trust_remote_code=False, revision=config.model.model_revision)


def check_folders(root, experiment_id):
    for category in ("results", "logs"):
        parent = root
        for part in (category, experiment_id):
            path = parent / part
            require(not path.is_symlink() and not path.is_junction(), "Không cho phép liên kết.")
            if not path.exists():
                break
            require(path.is_dir(), "Đường dẫn kết quả không phải thư mục.")
            parent = path
        require(os.access(parent, os.W_OK), "Không có quyền ghi thư mục kết quả.")


def validation(config):
    from src.config import read_json, validate_metadata
    from src.data.processed import MODEL_DIR, SCHEMAS, TokenDataset, _read_table, _check_tokens
    from transformers import AutoTokenizer

    ds, model = config.dataset, config.model
    folder = ROOT / ds.processed_dir
    require(folder.resolve() == folder, "Sai thư mục processed.")
    token_file = f"{MODEL_DIR}/validation.parquet"
    manifest = folder / ds.checksums_path
    require(manifest.resolve() == manifest, "Liên kết checksum.")
    hashes = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ")
        require(name not in hashes, "Checksum trùng.")
        hashes[name] = digest
    verified = {}
    for name in (ds.metadata_path, token_file, "text/validation.parquet"):
        path = folder / name
        require(path.resolve() == path, "Liên kết dữ liệu.")
        with path.open("rb") as stream:
            verified[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        require(verified[name] == hashes[name], f"Sai SHA-256 của {name}")
    validate_metadata(config, root=ROOT)
    meta = read_json(folder / ds.metadata_path)
    tokens = _read_table(folder / token_file, SCHEMAS[token_file])
    text = _read_table(folder / "text/validation.parquet", SCHEMAS["text/validation.parquet"])
    expected = list(range(config.experiment.expected_samples))
    require(tokens["original_index"].to_pylist() == text["original_index"].to_pylist() == expected,
            "Sai thứ tự hoặc thiếu mẫu Validation.")
    refs = dict(zip(expected, text["sentiment"].to_pylist(), strict=True))
    require(all(v in ds.label_id_to_text for v in refs.values()), "Sai miền nhãn.")
    tokenizer = AutoTokenizer.from_pretrained(model.tokenizer_id, **local_options(config))
    require(hashlib.sha256(tokenizer.chat_template.encode()).hexdigest() == model.chat_template_sha256
            and tokenizer.eos_token_id == model.eos_token_id and tokenizer.pad_token_id == model.pad_token_id
            and len(tokenizer) == meta["tokenizer"]["total_entries"], "Sai tokenizer hoặc khuôn chat.")
    prompt = meta["prompt"]
    dataset = TokenDataset(tokens)
    longest = tokens["sequence_length"].to_pylist().index(max(tokens["sequence_length"].to_pylist()))
    representatives = {0, len(dataset) // 2, longest, len(dataset) - 1}
    for i in expected:
        row = dataset[i]
        _check_tokens(row, None, config, len(tokenizer))
        messages = [{"role": "system", "content": prompt["system"]},
                    {"role": "user", "content": prompt["user"].format(
                        sentence=text["sentence_model"][i].as_py())}]
        # Đối chiếu nội dung toàn tập bằng giải mã, chỉ mã hóa lại các mẫu đại diện.
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        actual = tokenizer.decode(row["input_ids"], skip_special_tokens=False,
                                  clean_up_tokenization_spaces=False)
        require(actual == rendered, f"Sai nội dung prompt {i}")
        if i in representatives:
            ids = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False,
                                                add_generation_prompt=True)
            require(ids == row["input_ids"], f"Sai token mẫu {i}")
    return dataset, refs, tokenizer, verified, sorted(representatives)


def make_loader(dataset, config):
    from torch.utils.data import DataLoader
    from src.data.collators import GenerationCollator
    from src.utils.reproducibility import make_generator

    exp = config.experiment
    collate = GenerationCollator(config)

    def pack(rows):
        return [r["original_index"] for r in rows], collate(rows)

    return DataLoader(dataset, batch_size=exp.batch_size, shuffle=exp.shuffle,
                      drop_last=exp.drop_last, num_workers=exp.num_workers,
                      generator=make_generator(exp.data_seed), collate_fn=pack)


def audit_loader(dataset, config):
    seen = []
    real = padded = longest = batches = last = 0
    for indices, batch in make_loader(dataset, config):
        require(set(batch) == {"input_ids", "attention_mask"}, "Trường ngoài đầu vào.")
        batches += 1
        last = len(indices)
        width = batch["input_ids"].size(1)
        padded += width * last
        longest = max(longest, width)
        for i, ids, mask in zip(indices, batch["input_ids"].tolist(),
                                batch["attention_mask"].tolist(), strict=True):
            original = dataset[i]["input_ids"]
            pad = width - len(original)
            require(pad >= 0 and ids == [config.model.pad_token_id] * pad + original
                    and mask == [0] * pad + [1] * len(original), "Sai đệm trái.")
            real += len(original)
        seen.extend(indices)
    require(seen == list(range(1583)) and (batches, last, real, padded, longest)
            == (396, 3, 127560, 144278, 232), "Sai thống kê Validation v1.")
    return dict(samples=len(seen), batches=batches, last=last, real=real, padded=padded,
                padding=padded-real, longest=longest)


def preflight(config):
    from src.config import read_json
    from src.utils.experiment import _encode

    require((config.experiment.seed, config.experiment.data_seed) == (42, 42), "E0 dùng seed 42.")
    _encode(config.to_dict())
    check_folders(ROOT, config.experiment.experiment_id)
    # Chỉ đọc JSON trong snapshot đã chốt. Không mở tệp trọng số khi kiểm định.
    model = config.model
    snapshot = (ROOT / ".cache/huggingface/hub" / ("models--" + model.model_id.replace("/", "--"))
                / "snapshots" / model.model_revision)
    arch = read_json(snapshot / "config.json")
    defaults = read_json(snapshot / "generation_config.json")
    gen = config.experiment.generation
    require(arch["model_type"] == "qwen2" and arch["num_hidden_layers"] == 36
            and arch["eos_token_id"] == model.eos_token_id
            and arch["max_position_embeddings"] >= config.experiment.max_input_length + gen.max_new_tokens
            and defaults["pad_token_id"] == gen.pad_token_id and defaults["eos_token_id"] == gen.eos_token_id
            and defaults["repetition_penalty"] == gen.repetition_penalty, "Snapshot sai giao thức.")
    dataset, refs, tokenizer, hashes, checked = validation(config)
    audit = audit_loader(dataset, config)
    audit.update(input_sha256=hashes, representative_indices=checked,
                 research_sha256=config.research_hash())
    return dataset, refs, tokenizer, audit


def load_base(config):
    import torch
    import bitsandbytes as bnb
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    q = config.experiment.quantization
    quant = BitsAndBytesConfig(load_in_4bit=q.load_in_4bit, bnb_4bit_quant_type=q.bnb_4bit_quant_type,
                               bnb_4bit_use_double_quant=q.bnb_4bit_use_double_quant,
                               bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        config.model.model_id, **local_options(config), use_safetensors=q.use_safetensors,
        use_kernels=q.use_kernels, disable_mmap=False, quantization_config=quant,
        dtype=torch.bfloat16, device_map={"": 0})
    model.eval()
    layers = [m for m in model.modules() if isinstance(m, bnb.nn.Linear4bit)]
    require(model.is_loaded_in_4bit and len(model.model.layers) == 36 and len(layers) == 252
            and all(m.weight.quant_state.quant_type == "nf4" and m.weight.quant_state.nested
                    and m.compute_dtype == torch.bfloat16 for m in layers)
            and all(str(t.device) == q.device for seq in (model.parameters(), model.buffers()) for t in seq)
            and not any(hasattr(m, "lora_A") or getattr(getattr(m, "_hf_hook", None), "offload", False)
                        for m in model.modules()), "Sai thiết bị, adapter hoặc lượng tử hóa.")
    return model


def predict(model, tokenizer, loader, config):
    import torch
    from src.evaluation.generation import decode_batch, generation_options

    options = generation_options(config, model)
    rows = []
    durations = []
    with torch.inference_mode():
        for number, (indices, batch) in enumerate(loader):
            inputs = {k: v.to("cuda:0") for k, v in batch.items()}
            torch.cuda.synchronize()
            start = perf_counter()
            result = model.generate(**inputs, **options)
            torch.cuda.synchronize()
            durations.append(perf_counter() - start)
            rows.extend(decode_batch(tokenizer, batch, result.cpu(), indices, config, number, durations[-1]))
            del inputs, result
    return rows, sum(durations)


def save_outputs(run, config, rows, refs, resources, *, official):
    from src.evaluation.generation import join_predictions
    from src.utils.experiment import _encode

    predictions, metrics = join_predictions(rows, refs, config, official=official)
    with (run.results / "predictions.jsonl").open("x", encoding="utf-8") as stream:
        for record in predictions:
            stream.write(_encode(record))
    with (run.results / "confusion_matrix.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true/predicted", *metrics["column_labels"]])
        for name, values in zip(metrics["row_labels"], metrics["confusion_matrix"], strict=True):
            writer.writerow([name, *values])
    with (run.results / "class_metrics.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "name", "precision", "recall", "f1", "support"])
        writer.writeheader()
        writer.writerows(metrics["per_class"])
    run.write_resources(resources)
    run.write_metrics(dict(metrics, official=official))


def execute(config, smoke):
    import torch
    from importlib.metadata import version
    from torch.utils.data import Subset
    from src.utils.experiment import start_run
    from src.utils.reproducibility import seed_everything
    from src.utils.resources import measure_phase, throughput

    exp = config.experiment
    with start_run(config, root=ROOT, group="smoke" if smoke else "E0", method=exp.method) as run:
        dataset, refs, tokenizer, audit = preflight(config)
        if smoke:
            dataset = Subset(dataset, range(7))
            refs = {i: refs[i] for i in range(7)}
        run.event("validated", audit=audit, selected=len(refs), bitsandbytes=version("bitsandbytes"))
        seed_everything(exp.seed, deterministic=False)
        torch.cuda.manual_seed_all(exp.seed)
        require(torch.cuda.is_bf16_supported(), "GPU không hỗ trợ BF16.")
        with measure_phase("model_loading", device="cuda:0") as loading:
            model = load_base(config)
        with measure_phase("evaluation", device="cuda:0") as evaluation:
            rows, seconds = predict(model, tokenizer, make_loader(dataset, config), config)
        rates = throughput(seconds, samples=len(rows), generated_tokens=sum(r["generated_tokens"] for r in rows),
                           non_padding_tokens=sum(r["input_tokens"] for r in rows))
        resources = dict(audit=audit, loading=loading, evaluation=evaluation,
                         generate_seconds=seconds, rates=rates, gpu=torch.cuda.get_device_name(0))
        save_outputs(run, config, rows, refs, resources, official=not smoke)
    print(run.run_id)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="Chỉ kiểm định trên CPU")
    modes.add_argument("--smoke-test", action="store_true", help="Thử 7 mẫu đầu trên GPU")
    modes.add_argument("--run", action="store_true", help="Đánh giá chính thức toàn bộ Validation")
    args = parser.parse_args(argv)
    offline()
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import torch
    from src.e0_config import load_e0

    config = load_e0()
    if not (args.run or args.smoke_test):
        require(not torch.cuda.is_initialized(), "CUDA đã khởi tạo trước dry-run.")
        _, _, _, audit = preflight(config)
        require(not torch.cuda.is_initialized(), "Dry-run đã khởi tạo CUDA.")
        print(json.dumps(dict(mode="dry-run", cuda_initialized=False, **audit)))
        return
    try:
        execute(config, args.smoke_test)
    finally:
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
