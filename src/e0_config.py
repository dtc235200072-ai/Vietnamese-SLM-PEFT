"""Hợp đồng E0 độc lập với cấu hình smoke CPU."""

from pathlib import Path
from typing import ClassVar, Literal, Self

from pydantic import model_validator

from .config import ResolvedConfig, Seed, StrictConfig, _digest, find_project_root, read_json

ID = "e0_uit_vsfc_qwen3b_zero_shot_nf4"
REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
ROOT = find_project_root(__file__)
DEFAULT = ROOT / "configs/experiments" / (ID + ".json")


class Generation(StrictConfig):
    do_sample: Literal[False]
    num_beams: Literal[1]
    num_return_sequences: Literal[1]
    max_new_tokens: Literal[16]
    use_cache: Literal[True]
    pad_token_id: Literal[151643]
    eos_token_id: list[int]
    repetition_penalty: Literal[1.05]
    temperature: None
    top_k: None
    top_p: None


class Quantization(StrictConfig):
    load_in_4bit: Literal[True]
    bnb_4bit_quant_type: Literal["nf4"]
    bnb_4bit_use_double_quant: Literal[True]
    bnb_4bit_compute_dtype: Literal["bfloat16"]
    dtype: Literal["bfloat16"]
    device: Literal["cuda:0"]
    cpu_offload: Literal[False]
    disk_offload: Literal[False]
    use_kernels: Literal[False]
    use_safetensors: Literal[True]


class ZeroShot(StrictConfig):
    experiment_id: Literal["e0_uit_vsfc_qwen3b_zero_shot_nf4"]
    task: Literal["sentiment_classification"]
    split: Literal["validation"]
    expected_samples: Literal[1583]
    method: Literal["zero_shot"]
    demonstrations: Literal[0]
    adapter: None
    seed: Seed
    data_seed: Seed
    batch_size: Literal[4]
    padding_side: Literal["left"]
    max_input_length: Literal[256]
    shuffle: Literal[False]
    drop_last: Literal[False]
    num_workers: Literal[0]
    parsing: Literal["nfc_strip_casefold_exact_v1"]
    generation: Generation
    quantization: Quantization

    # Các thuộc tính chỉ dùng để đối chiếu hợp đồng metadata v1.
    fallback_max_length: ClassVar[int] = 192
    padding_strategy: ClassVar[str] = "dynamic"
    train_padding_side: ClassVar[str] = "right"
    ignore_index: ClassVar[int] = -100
    loss_policy: ClassVar[str] = "Completion-only Loss"

    @property
    def max_length(self):
        return self.max_input_length

    @property
    def inference_padding_side(self):
        return self.padding_side


class E0Config(ResolvedConfig):
    experiment: ZeroShot

    @model_validator(mode="after")
    def check_contract(self) -> Self:
        ds, model = self.dataset, self.model
        if (ds.dataset_id != "UIT-VSFC" or ds.processed_version != "v1"
                or ds.dataset_revision != "2d76906157232f87e9883fa37ebfc91ffdee1f83"
                or ds.processed_dir != "data/processed/uit_vsfc/v1"
                or ds.metadata_path != "metadata.json" or ds.checksums_path != "checksums.sha256"
                or model.model_id != "Qwen/Qwen2.5-3B-Instruct" or model.tokenizer_id != model.model_id
                or model.model_revision != REVISION or model.tokenizer_revision != REVISION
                or self.experiment.generation.eos_token_id != [151645, 151643]
                or (model.pad_token_id, model.eos_token_id) != (151643, 151645)):
            raise ValueError("Sai dữ liệu, mô hình, revision hoặc token đặc biệt của E0.")
        return self

    def research_hash(self) -> str:
        data = self.to_dict()
        for key in ("processed_dir", "metadata_path", "checksums_path"):
            del data["dataset"][key]
        del data["experiment"]["experiment_id"]
        return _digest(data)


def load_e0(path: Path = DEFAULT) -> E0Config:
    raw = read_json(path)
    config = E0Config.model_validate(raw)
    # Literal trong Python có thể coi 1 và True là bằng nhau.
    if _digest(raw) != _digest(config.to_dict()):
        raise ValueError("Không cho phép ép kiểu trong JSON E0.")
    return config
