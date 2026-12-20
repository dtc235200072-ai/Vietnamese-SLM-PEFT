"""Tách completion decoder-only và ghép nhãn sau khi sinh."""

from collections.abc import Sequence
import math

from .classification import INVALID_LABEL_ID, evaluate_ids, parse_completion


def generation_options(config, model=None):
    options = config.experiment.generation.model_dump(mode="json")
    if model is not None:
        defaults = model.generation_config
        if any(getattr(defaults, k) != options[k] for k in ("eos_token_id", "pad_token_id")):
            raise ValueError("EOS hoặc PAD của mô hình không khớp.")
        effective, _ = model._prepare_generation_config(None, **options)
        if any(getattr(effective, k) != v for k, v in options.items()):
            raise ValueError("Cấu hình sinh hiệu lực sai giao thức.")
    return options


def split_completion(tokens: Sequence[int], eos_ids, pad: int, limit: int):
    """Giữ EOS đầu tiên, kể cả khi trùng PAD. Phần sau chỉ được chứa PAD."""
    if len(tokens) > limit or any(type(t) is not int or t < 0 for t in tokens):
        raise ValueError("Token sinh không hợp lệ.")
    ends = {eos_ids} if type(eos_ids) is int else set(eos_ids)
    for i, token in enumerate(tokens):
        if token in ends:
            if any(t != pad for t in tokens[i + 1:]):
                raise ValueError("Có token khác PAD sau EOS.")
            return list(tokens[:i + 1]), "eos"
    if not tokens:
        return [], "empty"
    if len(tokens) != limit:
        raise ValueError("Dừng sớm không có EOS.")
    return list(tokens), "max_new_tokens"


def decode_batch(tokenizer, inputs, outputs, indices, config, batch_index, seconds):
    """Nhận tensor CPU, cắt tiền tố theo chiều rộng chung sau khi đệm trái."""
    import torch

    ids, mask = inputs["input_ids"], inputs["attention_mask"]
    if (ids.ndim != 2 or outputs.ndim != 2 or mask.shape != ids.shape
            or len(indices) != len(ids) or not torch.equal(outputs[:, :ids.size(1)], ids)):
        raise ValueError("Kích thước hoặc tiền tố đầu ra sai.")
    gen = config.experiment.generation
    rows = []
    for index, length, tokens in zip(indices, mask.sum(1).tolist(),
                                     outputs[:, ids.size(1):].tolist(), strict=True):
        new, stop = split_completion(tokens, gen.eos_token_id, gen.pad_token_id, gen.max_new_tokens)
        text = tokenizer.decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        pred = parse_completion(text, config.dataset)
        rows.append(dict(original_index=index, predicted_id=pred,
                         predicted_name=config.dataset.label_id_to_text.get(pred, "Không hợp lệ"),
                         completion=text, input_tokens=length, generated_tokens=len(new),
                         stop=stop, valid=pred != INVALID_LABEL_ID,
                         batch_index=batch_index, batch_seconds=seconds))
    return rows


def join_predictions(rows, references, config, *, official):
    """Chặn thiếu, thừa, trùng hoặc sai cấu trúc trước khi tính chỉ số."""
    exp = config.experiment
    if not references or (official and set(references) != set(range(exp.expected_samples))):
        raise ValueError("Tập tham chiếu không đầy đủ.")
    names = config.dataset.label_id_to_text
    found = {}
    for row in rows:
        fields = {"original_index", "predicted_id", "predicted_name", "completion",
                  "input_tokens", "generated_tokens", "stop", "valid", "batch_index", "batch_seconds"}
        if set(row) != fields:
            raise ValueError("Thiếu hoặc thừa trường dự đoán.")
        index = row["original_index"]
        if type(index) is not int or index not in references or index in found:
            raise ValueError("original_index trùng hoặc ngoài tập.")
        pred = parse_completion(row["completion"], config.dataset)
        count, stop = row["generated_tokens"], row["stop"]
        limit = exp.generation.max_new_tokens
        if (type(row["predicted_id"]) is not int or pred != row["predicted_id"]
                or row["predicted_name"] != names.get(pred, "Không hợp lệ")
                or row["valid"] is not (pred != INVALID_LABEL_ID)
                or type(row["input_tokens"]) is not int or not 0 < row["input_tokens"] <= exp.max_input_length
                or type(count) is not int or not 0 <= count <= limit
                or stop not in ("eos", "empty", "max_new_tokens")
                or (stop == "empty") != (count == 0) or (not count and row["completion"])
                or (stop == "max_new_tokens" and count != limit)
                or type(row["batch_index"]) is not int or row["batch_index"] < 0
                or type(row["batch_seconds"]) not in (float, int)
                or not math.isfinite(row["batch_seconds"]) or row["batch_seconds"] < 0):
            raise ValueError("Bản ghi dự đoán không hợp lệ.")
        label = references[index]
        found[index] = dict(row, true_id=label, true_name=names[label])
    if found.keys() != references.keys():
        raise ValueError("Thiếu dự đoán.")
    ordered = [found[i] for i in sorted(references)]
    metrics = evaluate_ids([r["true_id"] for r in ordered],
                           [r["predicted_id"] for r in ordered], config.dataset)
    return ordered, metrics
