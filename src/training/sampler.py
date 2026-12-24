"""Hoán vị theo dataset position. Epoch đầu tiên mang số 0."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sized
from dataclasses import dataclass, replace
from hashlib import sha256
import json

import torch
from torch.utils.data import DataLoader, Sampler

from ..utils.reproducibility import MAX_SEED, make_generator, validate_seed


@dataclass(frozen=True)
class SamplerState:
    """Offset đếm mẫu đã hoàn tất, độc lập với số vị trí iterator đã cấp."""

    epoch: int
    data_seed: int
    size: int
    fingerprint: str
    permutation_sha256: str
    offset: int = 0


class EpochSampler(Sampler[int]):
    """Tái tạo và kiểm tra hoán vị trước khi lấy phần còn lại của epoch."""

    def __init__(self, size: int, data_seed: int, epoch: int, fingerprint: str,
                 saved: SamplerState | None = None):
        validate_seed(data_seed)
        if (type(size) is not int or size < 1 or type(epoch) is not int or epoch < 0
                or not isinstance(fingerprint, str) or not fingerprint):
            raise ValueError("Sai kích thước, epoch hoặc fingerprint của tập Train.")
        self.seed = (data_seed + epoch) % (MAX_SEED + 1)
        self.positions = tuple(torch.randperm(size, device="cpu", generator=make_generator(self.seed)).tolist())
        digest = sha256(json.dumps(self.positions, separators=(",", ":")).encode("ascii")).hexdigest()
        self.state = SamplerState(epoch, data_seed, size, fingerprint, digest)
        if saved is not None:
            if (replace(saved, offset=0) != self.state
                    or any(type(v) is not int for v in (saved.offset, saved.size, saved.epoch, saved.data_seed))
                    or not 0 <= saved.offset <= size):
                raise ValueError("Trạng thái sampler hoặc hoán vị không tương thích.")
            self.state = saved

    def __iter__(self) -> Iterator[int]:
        return iter(self.positions[self.state.offset:])

    def __len__(self) -> int:
        return self.state.size - self.state.offset

    def loader(self, dataset: Sized, batch_size: int, collate: Callable, *,
               num_workers: int = 0, pin_memory: bool = False, drop_last: bool = False) -> DataLoader:
        """Tạo lại iterator với generator riêng, kể cả khi resume giữa epoch."""
        if len(dataset) != self.state.size or num_workers != 0 or drop_last:
            raise ValueError("DataLoader không tương thích với sampler E1.")
        return DataLoader(dataset, sampler=self, collate_fn=collate, batch_size=batch_size,
                          num_workers=num_workers, drop_last=drop_last, pin_memory=pin_memory,
                          generator=make_generator(self.seed))
