"""Thử đúng một bước QLoRA ngoại tuyến, chỉ in số đo và không lưu mô hình."""

from collections import Counter
from contextlib import contextmanager
import gc
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
RANK = 8
MIB = 2**20


def emit(event, **data):
    print(json.dumps(dict(event=event, **data)), flush=True)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sample_train():
    from src.config import load_config, validate_metadata
    from src.data.processed import MODEL_DIR, SCHEMAS, TokenDataset, _check_tokens, _read_table
    from src.data.collators import TrainingCollator

    cfg = load_config("configs/experiments/uit_vsfc_smoke.json", root=ROOT)
    validate_metadata(cfg, root=ROOT)
    exp = cfg.experiment
    require((exp.seed, exp.max_length, exp.train_padding_side, exp.ignore_index,
             exp.padding_strategy) == (42, 256, "right", -100, "dynamic"), "Sai cấu hình v1")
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
    center = median(lengths)
    pos = min(range(len(tokens)), key=lambda i: (abs(lengths[i] - center), indices[i]))
    row = TokenDataset(tokens)[pos]
    sentiment = text["sentiment"][pos].as_py()
    _check_tokens(row, sentiment, cfg, 151665)
    batch = TrainingCollator(cfg)([row])
    for field, tensor in batch.items():
        require(tensor.tolist() == [row[field]], field)
    labels = batch["labels"]
    targets = labels[labels != -100].tolist()
    require(len(targets) == 4 and (labels[batch["attention_mask"] == 0] == -100).all().item(),
            "Sai vùng giám sát")
    emit("sample", median=center, sentiment=sentiment, targets=targets,
         **{k: v for k, v in row.items() if k not in batch})
    return batch


class Monitor:
    def __init__(self):
        self.stage = "start"
        self.peaks = [0, 0]

    def capture(self):
        import torch
        c = torch.cuda
        if not c.is_initialized():
            return [None, None]
        values = [c.max_memory_allocated(), c.max_memory_reserved()]
        self.peaks = list(map(max, self.peaks, values))
        return values

    def snapshot(self, tag):
        import torch
        from src.utils.resources import memory_snapshot
        c = torch.cuda
        ram = memory_snapshot()
        info = subprocess.check_output([
            "nvidia-smi", "-i", "0", "--format=csv,noheader,nounits",
            "--query-gpu=memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu"
        ], text=True)
        metrics = {}
        if c.is_initialized():
            metrics = dict(allocated=c.memory_allocated(), reserved=c.memory_reserved(),
                           free=c.mem_get_info()[0])
        emit(tag, stage=self.stage, gpu=list(map(float, info.split(","))),
             ram=ram["system_available_bytes"], rss=ram["process_rss_bytes"],
             peaks=self.capture(), overall=self.peaks, **metrics)

    @contextmanager
    def phase(self, name):
        import torch
        self.stage = name
        torch.cuda.synchronize()
        self.capture()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        yield
        torch.cuda.synchronize()
        emit(name, seconds=perf_counter() - start, peaks=self.capture())
        self.stage = "check_" + name


def dtype_info(model):
    return dict(embedding=str(model.get_input_embeddings().weight.dtype),
                head=str(model.get_output_embeddings().weight.dtype),
                norms=Counter(str(m.weight.dtype) for m in model.modules()
                              if type(m).__name__ == "Qwen2RMSNorm"),
                tied=model.get_input_embeddings().weight is model.get_output_embeddings().weight)


def check_device(model):
    import torch
    for tensors in (model.parameters(), model.buffers()):
        require(all(t.device == torch.device("cuda:0") for t in tensors), "Sai thiết bị")
    require(not any(getattr(getattr(m, "_hf_hook", None), "offload", False)
                    for m in model.modules()), "Có offload")


def projections(base):
    import bitsandbytes as bnb
    import torch
    layers = base.model.layers
    require(base.is_loaded_in_4bit and len(layers) == 36, "Sai mô hình")
    weights = {}
    for i, block in enumerate(layers):
        group = {}
        for name, module in block.named_modules():
            if isinstance(module, bnb.nn.Linear4bit):
                key = name.split(".")[-1]
                state = module.weight.quant_state
                require(key not in group and state.quant_type == "nf4" and state.nested
                        and module.compute_dtype == torch.bfloat16, name)
                group[key] = module
                weights[i, key] = module
        require(set(group) == set(TARGETS), "Sai projection")
    require(sum(isinstance(m, bnb.nn.Linear4bit) for m in base.modules()) == 252, "Sai số lớp")
    sizes = {id(m.weight): m.in_features * m.out_features for m in weights.values()}
    logical = sum(sizes.get(id(p), p.numel()) for p in base.parameters())
    require(logical == 3085938688, "Sai số tham số logic")
    return weights, logical


def verify_adapter(model, weights, frozen, logical):
    check_device(model)
    groups = {"A": [], "B": []}
    counts = Counter()
    for module in model.modules():
        if not hasattr(module, "lora_A"):
            continue
        inner = module.get_base_layer()
        key = next(key for key, value in weights.items() if value is inner)
        a = module.lora_A["default"].weight
        b = module.lora_B["default"].weight
        require(a.shape == (RANK, inner.in_features) and
                b.shape == (inner.out_features, RANK), "Sai kích thước LoRA")
        groups["A"].append(a)
        groups["B"].append(b)
        counts[key[1]] += RANK * (inner.in_features + inner.out_features)
    params = groups["A"] + groups["B"]
    trainable = [p for p in model.parameters() if p.requires_grad]
    require(len(set(params)) == len(params) == 504 and set(params) == set(trainable)
            and set(model.parameters()) - set(params) == frozen, "Sai phạm vi cập nhật")
    actual = sum(p.numel() for p in params)
    require(actual == sum(counts.values()), "Sai số tham số LoRA")
    emit("adapter", theory=counts, actual=actual, frozen=logical, total=logical + actual,
         percent=100 * actual / (logical + actual), dtype=Counter(str(p.dtype) for p in params),
         storage=sum(p.nbytes for p in params))
    return groups


def summarize(tensors):
    import torch
    values = [t.detach() for t in tensors if t is not None]
    require(values, "Không có tensor để đo")
    norms = torch.stack([v.norm() for v in values])
    return dict(present=len(values), nonzero=int((norms != 0).sum()), zero=int((norms == 0).sum()),
                missing=len(tensors) - len(values), norm=float(norms.double().norm()),
                max_abs=float(torch.stack([v.abs().max() for v in values]).max()),
                nan=int(sum(v.isnan().sum() for v in values)),
                inf=int(sum(v.isinf().sum() for v in values)))


def evaluate(model, batch):
    import torch
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        value = model(**batch).loss.item()
    require(math.isfinite(value), "Loss đánh giá không hữu hạn")
    return value


def run(monitor):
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
    batch = sample_train()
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
    initial = {k: [p.detach().cpu() for p in group] for k, group in groups.items()}
    emit("initial", **{k: summarize(v) for k, v in initial.items()})
    # Chỉ giữ bản đối chiếu của ba ma trận nền đã đóng gói.
    refs = {i: weights[i, "q_proj"].weight.detach().cpu() for i in (0, 18, 35)}
    batch = {k: t.to("cuda:0") for k, t in batch.items()}
    with monitor.phase("optimizer"):
        optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0, betas=(0.9, 0.999),
                                      eps=1e-8, foreach=False)
    monitor.snapshot("T5")
    with monitor.phase("eval_before"):
        before = evaluate(model, batch)
    emit("baseline", loss=before)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    start = perf_counter()
    with monitor.phase("forward"):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**batch).loss
    monitor.snapshot("T6")
    emit("train", loss=loss.item(), graph=type(loss.grad_fn).__name__, grad=loss.requires_grad)
    require(loss.requires_grad and loss.grad_fn is not None and math.isfinite(loss.item()),
            "Loss không hợp lệ")
    with monitor.phase("backward"):
        loss.backward()
    del loss
    monitor.snapshot("T7")
    require(all(p.grad is None for p in frozen), "Gradient ngoài adapter")
    stats = {k: summarize([p.grad for p in group]) for k, group in groups.items()}
    emit("gradients", **stats)
    require(all(not (v["nan"] or v["inf"]) and math.isfinite(v["norm"]) for v in stats.values())
            and any(v["nonzero"] for v in stats.values()), "Gradient không hợp lệ")
    norm = torch.nn.utils.clip_grad_norm_(params, max_norm=1.0, error_if_nonfinite=True)
    clipped = torch.stack([p.grad.norm() for p in params if p.grad is not None]).norm().item()
    emit("clip", before=norm.item(), after=clipped)
    require(math.isfinite(clipped) and clipped > 0, "Gradient sau clipping không hợp lệ")
    with monitor.phase("step"):
        optimizer.step()
    elapsed = perf_counter() - start
    monitor.snapshot("T8")
    state = Counter()
    for entry in optimizer.state.values():
        for value in entry.values():
            if torch.is_tensor(value):
                state[str(value.device)] += value.nbytes
    emit("timing", total=elapsed, state=state)
    delta = {k: summarize([p.detach().cpu() - old for p, old in zip(group, initial[k], strict=True)])
             for k, group in groups.items()}
    unchanged = {i: torch.equal(old, weights[i, "q_proj"].weight.detach().cpu())
                 for i, old in refs.items()}
    emit("delta", **delta, total_l2=math.hypot(delta["A"]["norm"], delta["B"]["norm"]),
         base_equal=unchanged)
    optimizer.zero_grad(set_to_none=True)
    require(all(unchanged.values()) and all(p.grad is None for p in model.parameters()),
            "Sai trọng số nền hoặc chưa xóa gradient")
    with monitor.phase("eval_after"):
        after = evaluate(model, batch)
    emit("final", before=before, after=after, difference=after - before)


def main():
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_DEACTIVATE_ASYNC_LOAD="1", USE_HUB_KERNELS="0",
                      HF_HUB_DISABLE_PROGRESS_BARS="1", HF_HUB_DISABLE_TELEMETRY="1")
    sys.path.insert(0, str(ROOT))
    import torch

    monitor = Monitor()
    failed = False
    try:
        run(monitor)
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
        monitor.snapshot("T9")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
