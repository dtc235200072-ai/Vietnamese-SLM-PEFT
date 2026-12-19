"""Kiểm thử 13.6 ngoại tuyến. Chỉ ghi kết quả JSON ra stdout."""

import gc
import json
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
SYSTEM_PROMPT = "Bạn là hệ thống phân loại cảm xúc tiếng Việt."
USER_PROMPT = (
    "Hãy phân loại cảm xúc của phản hồi sau thành\n"
    "một trong ba nhãn: Tiêu cực, Trung tính, Tích cực.\n"
    "Chỉ trả về tên nhãn.\n\n"
    "Phản hồi: {sentence}"
)
WARMUP = ("W", "Buổi thực hành hôm nay giúp em hiểu rõ lý thuyết.", None)
CASES = [
    ("P01", "Thầy giảng bài rất dễ hiểu và nhiệt tình.", 2),
    ("P02", "Cô luôn sẵn sàng giải đáp thắc mắc của sinh viên.", 2),
    ("P03", "Nội dung môn học rất bổ ích và có tính ứng dụng cao.", 2),
    ("P04", "Em rất hài lòng với phương pháp giảng dạy của giảng viên.", 2),
    ("N01", "Thầy giảng quá nhanh khiến em không hiểu bài.", 0),
    ("N02", "Phòng học quá nóng và thiết bị thường xuyên bị hỏng.", 0),
    ("N03", "Nội dung bài giảng rất nhàm chán và khó tiếp thu.", 0),
    ("N04", "Em không hài lòng với cách đánh giá điểm của môn học.", 0),
    ("U01", "Môn học được tổ chức vào sáng thứ hai.", 1),
    ("U02", "Lớp học có 45 sinh viên.", 1),
    ("U03", "Giáo trình gồm 8 chương và 2 phần phụ lục.", 1),
    ("U04", "Sinh viên nộp bài tập thông qua hệ thống trực tuyến.", 1),
    ("M01", "Thầy giảng rất hay nhưng giao quá nhiều bài tập.", None),
    ("M02", "Phòng học sạch sẽ nhưng máy chiếu thường xuyên gặp sự cố.", None),
    ("M03", "Cô rất nhiệt tình, tuy nhiên cách truyền đạt đôi lúc khó hiểu.", None),
]


def emit(stage, **data):
    print(json.dumps({"stage": stage, **data}), flush=True)


def encode(tokenizer, sentence, limit):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT.format(sentence=sentence)},
    ]
    ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=False
    )
    if len(ids) + 16 > limit:
        raise ValueError("Không đủ chỗ cho completion trong giới hạn dự án.")
    return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def completion(tokens, eos_ids, pad):
    # EOS thứ hai trùng PAD. Chỉ bỏ phần đệm sau lần kết thúc đầu tiên.
    for index, token in enumerate(tokens):
        if token in eos_ids:
            if any(value != pad for value in tokens[index + 1:]):
                raise ValueError("Có token khác PAD sau EOS.")
            return tokens[:index + 1], "EOS"
    if len(tokens) != 16:
        raise ValueError("Dừng trước giới hạn nhưng không có EOS.")
    return tokens, "limit"


def scenario(model, tokenizer, config, options, cases, size, stage):
    import numpy as np
    import torch
    from src.data.collators import GenerationCollator
    from src.evaluation.classification import evaluate_ids, parse_completion
    from src.utils.resources import measure_phase, throughput

    collate = GenerationCollator(config)
    rows, times = [], []
    with measure_phase("inference", device="cuda:0") as stats:
        for start in range(0, len(cases), size):
            group = cases[start:start + size]
            samples = [encode(tokenizer, text, config.experiment.max_length)
                       for _, text, _ in group]
            batch = {k: v.to("cuda:0") for k, v in collate(samples).items()}
            width = batch["input_ids"].shape[1]
            torch.cuda.synchronize()
            begin = perf_counter()
            result = model.generate(**batch, **options)
            torch.cuda.synchronize()
            times.append(perf_counter() - begin)
            if not torch.equal(result[:, :width], batch["input_ids"]):
                raise ValueError("Tiền tố sinh không khớp với lô đã đệm.")
            outputs = result[:, width:].tolist()
            for case, sample, tokens in zip(group, samples, outputs, strict=True):
                ids, stop = completion(tokens, options["eos_token_id"], options["pad_token_id"])
                text = tokenizer.decode(ids, skip_special_tokens=True)
                rows.append(dict(id=case[0], expected=case[2], inputs=sample["input_ids"],
                                 generated=ids, text=text, stop=stop, width=width,
                                 label=parse_completion(text, config.dataset)))
            del result, batch

    input_count = sum(len(r["inputs"]) for r in rows)
    output_count = sum(len(r["generated"]) for r in rows)
    elapsed = sum(times)
    summary = dict(seconds=elapsed, mean=elapsed / len(rows), times=times,
                   input_count=input_count, output_count=output_count,
                   free=torch.cuda.mem_get_info()[0], stats=stats,
                   rates=throughput(elapsed, samples=len(rows), generated_tokens=output_count))
    if size == 1:
        summary["median"], summary["p95"] = np.percentile(times, [50, 95]).tolist()
    if cases == CASES:
        labeled = [r for r in rows if r["expected"] is not None]
        summary["metrics"] = evaluate_ids([r["expected"] for r in labeled],
                                          [r["label"] for r in labeled], config.dataset)
        summary["valid"] = sum(r["label"] != -1 for r in rows)
    emit(stage, rows=[dict(r, inputs=len(r["inputs"])) for r in rows], **summary)
    return {r["id"]: r for r in rows}


def compare(first, other):
    return {key: {field: row[field] == first[key][field]
                  for field in ("inputs", "generated", "text", "label")}
            for key, row in other.items()}


def run(torch):
    import bitsandbytes as bnb
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from src.config import load_config
    from src.utils.reproducibility import collect_environment, seed_everything
    from src.utils.resources import measure_phase, memory_snapshot

    cfg = load_config("configs/experiments/uit_vsfc_smoke.json", root=ROOT)
    seed_everything(cfg.experiment.seed, deterministic=cfg.experiment.deterministic)
    torch.cuda.manual_seed_all(cfg.experiment.seed)
    if (cfg.experiment.inference_padding_side != "left" or cfg.experiment.max_length != 256
            or cfg.model.tokenizer_revision != REVISION
            or cfg.model.model_id != "Qwen/Qwen2.5-3B-Instruct"):
        raise ValueError("Cấu hình khác mốc 13.5.")
    local = dict(revision=REVISION, cache_dir=str(ROOT / ".cache/huggingface/hub"),
                 local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.model_id, **local)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    emit("before", env=collect_environment(), seed=cfg.experiment.seed,
         transformers=transformers.__version__, bnb=bnb.__version__,
         ram=memory_snapshot(), free=torch.cuda.mem_get_info()[0])
    with measure_phase("model_loading", device="cuda:0") as stats:
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model.model_id, **local, use_safetensors=True, use_kernels=False,
            disable_mmap=False, quantization_config=quant, dtype=torch.bfloat16, device_map={"": 0}
        )
    model.eval()
    layers = [m for m in model.modules() if isinstance(m, bnb.nn.Linear4bit)]
    if (not model.is_loaded_in_4bit or len(model.model.layers) != 36 or len(layers) != 252
            or not all(m.weight.quant_state.quant_type == "nf4" and m.weight.quant_state.nested
                       and m.compute_dtype == torch.bfloat16 for m in layers)
            or any(p.device != torch.device("cuda:0") for p in model.parameters())
            or any(b.device != torch.device("cuda:0") for b in model.buffers())
            or any(getattr(getattr(m, "_hf_hook", None), "offload", False) for m in model.modules())):
        raise RuntimeError("Sai cấu trúc NF4 hoặc vị trí mô hình.")

    gen = model.generation_config
    if (gen.eos_token_id != [151645, 151643] or tokenizer.eos_token_id != 151645
            or gen.pad_token_id != 151643 or tokenizer.pad_token_id != cfg.model.pad_token_id
            or tokenizer.pad_token_id != gen.pad_token_id):
        raise ValueError("Sai EOS hoặc PAD.")
    options = dict(do_sample=False, num_beams=1, num_return_sequences=1, use_cache=True,
                   max_new_tokens=16, eos_token_id=gen.eos_token_id, pad_token_id=gen.pad_token_id,
                   temperature=None, top_p=None, top_k=None)
    # Kiểm tra cấu hình sau khi Transformers hợp nhất các mặc định với đối số.
    effective, _ = model._prepare_generation_config(None, **options)
    if any(getattr(effective, k) != v for k, v in options.items()):
        raise ValueError("Cấu hình sinh thực tế khác yêu cầu.")
    emit("load", stats=stats, options=options, penalty=effective.repetition_penalty,
         blocks=len(model.model.layers), linear=len(layers))
    with torch.inference_mode():
        scenario(model, tokenizer, cfg, options, [WARMUP], 1, "warmup")
        first = scenario(model, tokenizer, cfg, options, CASES, 1, "single")
        repeat = scenario(model, tokenizer, cfg, options, CASES[::4][:3], 1, "repeat")
        emit("replay", checks=compare(first, repeat))
        free = torch.cuda.mem_get_info()[0]
        ram = memory_snapshot()["system_available_bytes"]
        # Dự phòng tối thiểu cho lô lớn hơn, chỉ áp dụng trong phép thử này.
        if min(free, ram) < 2**30:
            emit("skip", free=free, ram=ram)
            return
        try:
            grouped = scenario(model, tokenizer, cfg, options, CASES, 4, "batch")
            emit("comparison", checks=compare(first, grouped))
        except torch.cuda.OutOfMemoryError as error:
            emit("oom", error=str(error), free=torch.cuda.mem_get_info()[0],
                 peak=torch.cuda.max_memory_allocated(), ram=memory_snapshot())
            raise


def main():
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_DEACTIVATE_ASYNC_LOAD="1", USE_HUB_KERNELS="0",
                      HF_HUB_DISABLE_PROGRESS_BARS="1", HF_HUB_DISABLE_TELEMETRY="1")
    sys.path.insert(0, str(ROOT))
    import torch

    try:
        run(torch)
    finally:
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            emit("cleanup", free=torch.cuda.mem_get_info()[0], allocated=torch.cuda.memory_allocated())


if __name__ == "__main__":
    main()
