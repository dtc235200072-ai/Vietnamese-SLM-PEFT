"""Khảo sát 13.9. Mỗi lần gọi chạy một kịch bản trong tiến trình riêng."""

import argparse
from collections import Counter
from contextlib import redirect_stdout
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = dict(zip("ABCDEFGH", [(1, 83), (1, 128), (1, 192), (1, 246),
                                  (2, 128), (2, 246), (4, 128), (4, 246)]))
MIB = 2**20


def select_batches(scenario, size, target):
    from scripts.smoke_qwen_qlora_training import require, emit
    from src.config import load_config, validate_metadata
    from src.data.processed import MODEL_DIR, SCHEMAS, TokenDataset, _check_tokens, _read_table
    from src.data.collators import TrainingCollator

    cfg = load_config("configs/experiments/uit_vsfc_smoke.json", root=ROOT)
    validate_metadata(cfg, root=ROOT)
    exp = cfg.experiment
    require((exp.data_seed, exp.seed, exp.max_length, exp.train_padding_side, exp.ignore_index,
             exp.padding_strategy) == (42, 42, 256, "right", -100, "dynamic"), "Sai cấu hình v1")
    folder = ROOT / cfg.dataset.processed_dir
    hashes = {name: digest for digest, name in
              (line.split("  ") for line in (folder / "checksums.sha256").read_text().splitlines())}
    token_file = f"{MODEL_DIR}/train.parquet"
    for name in (token_file, "text/train.parquet", "metadata.json"):
        with (folder / name).open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == hashes[name], name)
    tokens = _read_table(folder / token_file, SCHEMAS[token_file])
    text = _read_table(folder / "text/train.parquet", SCHEMAS["text/train.parquet"])
    indices = tokens["original_index"].to_pylist()
    require(len(set(indices)) == len(tokens) == 11424 and
            indices == text["original_index"].to_pylist(), "Sai Train")
    lengths = tokens["sequence_length"].to_pylist()

    dataset = TokenDataset(tokens)
    collate = TrainingCollator(cfg)
    if scenario == "S":
        positions = random.Random(exp.data_seed).sample(range(len(dataset)), 160)
    else:
        require(max(lengths) == 246, "Sai độ dài lớn nhất")
        positions = sorted(range(len(dataset)),
                           key=lambda i: (abs(lengths[i] - target), indices[i]))[:size]
    sentiments = text["sentiment"].to_pylist()
    emit("selection", lengths=[lengths[i] for i in positions],
         indices=[indices[i] for i in positions], classes=Counter(sentiments[i] for i in positions))
    batches = []
    for start in range(0, len(positions), size):
        part = positions[start:start + size]
        rows = [dataset[i] for i in part]
        for row, i in zip(rows, part, strict=True):
            _check_tokens(row, sentiments[i], cfg, 151665)
        batch = collate(rows)
        mask, labels = batch["attention_mask"], batch["labels"]
        require(((labels != -100).sum(1) == 4).all().item()
                and (labels[mask == 0] == -100).all().item(), "Sai vùng giám sát")
        batches.append((batch, [indices[i] for i in part], [lengths[i] for i in part]))
    return batches


def measure_step(model, optimizer, groups, frozen, batches, number, monitor):
    import torch
    from scripts.smoke_qwen_qlora_training import require, emit
    from src.utils.resources import memory_snapshot, throughput

    params = groups["A"] + groups["B"]
    # Bản đối chiếu trên CPU ngoài khoảng đo thời gian huấn luyện.
    previous = {k: [p.detach().cpu() for p in ps] for k, ps in groups.items()}
    losses = []
    count = len(batches)
    widths = [b["input_ids"].shape[1] for b, _, _ in batches]
    indices = [i for _, ids, _ in batches for i in ids]
    lengths = [n for _, _, ns in batches for n in ns]
    size = len(indices) // count
    c = torch.cuda
    monitor.capture()
    c.synchronize()
    c.reset_peak_memory_stats()
    free_start = c.mem_get_info()[0]
    forward = backward = 0.0
    start = perf_counter()
    optimizer.zero_grad(set_to_none=True)
    for cpu, _, _ in batches:
        monitor.stage = "forward"
        inputs = {k: t.to("cuda:0") for k, t in cpu.items()}
        c.synchronize()
        t = perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**inputs).loss
        c.synchronize()
        forward += perf_counter() - t
        losses.append(loss.item())
        require(math.isfinite(losses[-1]) and loss.requires_grad, "Loss không hợp lệ")
        monitor.stage = "backward"
        t = perf_counter()
        (loss / count).backward()
        c.synchronize()
        backward += perf_counter() - t
        del inputs, loss
    monitor.stage = "clip"
    require(all(p.grad is None for p in frozen) and all(p.grad is not None for p in params),
            "Sai phạm vi gradient")
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
    clipped = torch.stack([p.grad.norm() for p in params]).norm().item()
    require(math.isfinite(norm) and math.isfinite(clipped) and clipped > 0, "Sai gradient")
    monitor.stage = "step"
    c.synchronize()
    t = perf_counter()
    optimizer.step()
    c.synchronize()
    end = perf_counter()
    elapsed = end - start
    peaks = monitor.capture()
    allocated, reserved, free = c.memory_allocated(), c.memory_reserved(), c.mem_get_info()[0]
    ram = memory_snapshot()
    monitor.stage = "verify"
    changed = {}
    for key, tensors in groups.items():
        delta = torch.stack([(p.detach().cpu() - old).norm()
                             for p, old in zip(tensors, previous[key], strict=True)])
        require(torch.isfinite(delta).all().item(), "Adapter không hữu hạn")
        changed[key] = int(delta.count_nonzero())
    require(sum(changed.values()) > 0, "Adapter không đổi")
    temp = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=temperature.gpu",
                                    "--format=csv,noheader,nounits"], text=True)
    rates = throughput(elapsed, samples=len(indices), non_padding_tokens=sum(lengths),
                       supervised_tokens=4 * len(indices))
    emit("measurement", step=number, status="ok", indices=indices, lengths=lengths,
         widths=widths, real=sum(lengths), pad=sum(widths)*size-sum(lengths),
         supervised=4*len(indices), loss=sum(losses)/count, micro_losses=losses,
         norm=norm, clipped=clipped, forward=forward, backward=backward, update=end-t,
         elapsed=elapsed, rates=rates, allocated=allocated, reserved=reserved, peaks=peaks,
         overall=monitor.peaks, free_start=free_start, free=free, ram=ram["system_available_bytes"],
         rss=ram["process_rss_bytes"], temperature=float(temp), changed=changed)


def run(monitor, name, size, target):
    from scripts.smoke_qwen_qlora_training import (
        RANK, REVISION, TARGETS, check_device, dtype_info, emit, projections, require, verify_adapter
    )
    import torch
    from src.utils.reproducibility import seed_everything
    monitor.snapshot("T0")
    torch.cuda.init()
    torch.cuda.synchronize()
    monitor.snapshot("T1")
    require(torch.cuda.is_bf16_supported(), "Thiếu BF16")
    import bitsandbytes
    import peft
    import transformers
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    seed_everything(42, deterministic=False)
    torch.cuda.manual_seed_all(42)
    emit("versions", torch=torch.__version__, peft=peft.__version__,
         bnb=bitsandbytes.__version__, transformers=transformers.__version__,
         gpu=torch.cuda.get_device_name(0))
    batches = select_batches(name, size, target)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    monitor.snapshot("preload")
    with monitor.phase("load"):
        base = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen2.5-3B-Instruct", revision=REVISION, cache_dir=str(ROOT / ".cache/huggingface/hub"),
            local_files_only=True, trust_remote_code=False, use_safetensors=True, use_kernels=False,
            disable_mmap=False, dtype=torch.bfloat16, device_map={"": 0}, quantization_config=quant)
    monitor.snapshot("T2")
    check_device(base)
    weights, logical = projections(base)
    frozen = set(base.parameters())
    emit("before", **dtype_info(base))
    base.config.use_cache = False
    with monitor.phase("prepare"):
        base = peft.prepare_model_for_kbit_training(
            base, use_gradient_checkpointing=True,
            activation_checkpointing_kwargs={"use_reentrant": False})
    monitor.snapshot("T3")
    emit("after", checkpointing=base.is_activation_checkpointing, **dtype_info(base))
    require(base.is_activation_checkpointing and all(not p.requires_grad for p in frozen),
            "Chưa đóng băng hoặc chưa bật checkpointing")
    config = peft.LoraConfig(r=RANK, lora_alpha=16, lora_dropout=0.05, bias="none",
                             task_type=peft.TaskType.CAUSAL_LM, inference_mode=False,
                             use_rslora=False, use_dora=False, target_modules=list(TARGETS))
    with monitor.phase("attach"):
        model = peft.get_peft_model(base, config)
    monitor.snapshot("T4")
    groups = verify_adapter(model, weights, frozen, logical)
    params = groups["A"] + groups["B"]

    require(sum(p.numel() for p in params) == 14966784, "Sai tổng LoRA")
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0, betas=(0.9, 0.999),
                                  eps=1e-8, foreach=False)
    model.train()
    accumulation = 16 // size if name == "S" else 1
    for index in range(10 if name == "S" else 3):
        start = index * accumulation if name == "S" else 0
        group = batches[start:start + accumulation]
        require(len(group) == accumulation, "Thiếu micro batch")
        monitor.stage = f"start_{index+1}"
        monitor.snapshot("boundary")
        measure_step(model, optimizer, groups, frozen, group, index + 1, monitor)
    optimizer.zero_grad(set_to_none=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=[*SCENARIOS, "S"])
    parser.add_argument("--micro", type=int, choices=[1, 2, 4])
    args = parser.parse_args()
    if (args.scenario == "S") != (args.micro is not None):
        parser.error("Chỉ S yêu cầu --micro.")
    size, target = SCENARIOS.get(args.scenario, (args.micro, None))
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_DEACTIVATE_ASYNC_LOAD="1", USE_HUB_KERNELS="0",
                      HF_HUB_DISABLE_PROGRESS_BARS="1", HF_HUB_DISABLE_TELEMETRY="1")
    sys.path.insert(0, str(ROOT))
    import torch


    from scripts.smoke_qwen_qlora_training import Monitor, emit
    folder = ROOT / "results/smoke_qlora_feasibility"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = folder / f"{stamp}_{args.scenario}.jsonl"
    print(path.relative_to(ROOT), flush=True)
    monitor = Monitor()
    failed = False
    with path.open("x", encoding="utf-8") as stream, redirect_stdout(stream):
        emit("scenario", name=args.scenario, size=size, target=target, seed=42, data_seed=42)
        try:
            run(monitor, args.scenario, size, target)
        except Exception as error:
            failed = True
            emit("failure", stage=monitor.stage, error=repr(error))
            monitor.snapshot("error_memory")
            import traceback
            traceback.print_exc()
        finally:
            gc.collect()
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            monitor.snapshot("cleanup")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
