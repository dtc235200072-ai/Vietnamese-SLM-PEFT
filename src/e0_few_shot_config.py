"""Cấu hình suy luận E0 năm ví dụ, tách khỏi giới hạn huấn luyện v1."""

from pathlib import Path
from typing import Literal, Self

from pydantic import model_validator

from .config import Digest, ResolvedConfig, StrictConfig, _digest, read_json
from .data import few_shot as fs
from .e0_config import ROOT, Generation, Quantization, load_e0

ID = "e0_uit_vsfc_qwen3b_few_shot_5_nf4"
DEFAULT = ROOT / "configs/experiments" / (ID + ".json")
ZERO_SHA256 = "a84d8f08b43187703b674e5fbf8d9baa5c72df143fb92f1e5d06629264081d7e"


class FewShot(StrictConfig):
    experiment_id: Literal["e0_uit_vsfc_qwen3b_few_shot_5_nf4"]
    task: Literal["sentiment_classification"]
    split: Literal["validation"]
    expected_samples: Literal[1583]
    method: Literal["few_shot"]
    demonstrations: Literal[5]
    few_shot_seed: Literal[42]
    manifest_path: Literal["configs/few_shot/uit_vsfc_v1_5shot_seed42.json"]
    manifest_sha256: Digest
    example_indices: list[int]
    presentation_order: list[int]
    conversation: Literal["system_5x_user_assistant_user_generation_prefix_v1"]
    adapter: None
    seed: Literal[42]
    data_seed: Literal[42]
    batch_size: Literal[4]
    padding_side: Literal["left"]
    padding_strategy: Literal["dynamic"]
    truncation: Literal[False]
    max_input_length: Literal[576]
    shuffle: Literal[False]
    drop_last: Literal[False]
    num_workers: Literal[0]
    parsing: Literal["nfc_strip_casefold_exact_v1"]
    metrics: Literal["three_class_macro_weighted_invalid_minus_one_3x4_v1"]
    generation: Generation
    quantization: Quantization

    @property
    def max_length(self):
        """Giới hạn riêng của GenerationCollator."""
        return self.max_input_length

    @property
    def inference_padding_side(self):
        return self.padding_side


class FewShotConfig(ResolvedConfig):
    experiment: FewShot

    @model_validator(mode="after")
    def check_contract(self) -> Self:
        baseline = load_e0()
        exp = self.experiment
        if (baseline.research_hash() != ZERO_SHA256 or self.dataset != baseline.dataset
                or self.model != baseline.model or exp.generation != baseline.experiment.generation
                or exp.quantization != baseline.experiment.quantization):
            raise ValueError("Sai hợp đồng dữ liệu, mô hình hoặc tham số sinh E0.")
        if (exp.manifest_sha256 != fs.MANIFEST_SHA256 or tuple(exp.example_indices) != fs.INDICES
                or tuple(exp.presentation_order) != fs.ORDER):
            raise ValueError("Sai danh mục hoặc thứ tự minh họa.")
        return self

    def research_hash(self) -> str:
        data = self.to_dict()
        for key in ("processed_dir", "metadata_path", "checksums_path"):
            del data["dataset"][key]
        for key in ("experiment_id", "manifest_path"):
            del data["experiment"][key]
        return _digest(data)


def load_few_shot(path: Path = DEFAULT) -> FewShotConfig:
    raw = read_json(path)
    config = FewShotConfig.model_validate(raw)
    if _digest(raw) != _digest(config.to_dict()):
        raise ValueError("Không cho phép ép kiểu trong JSON Few-shot.")
    return config
