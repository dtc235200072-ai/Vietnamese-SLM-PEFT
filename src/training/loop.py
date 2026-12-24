"""Thuật toán cập nhật E1 và giao diện trạng thái trong bộ nhớ.

Pipeline cấp trên quản lý seed trước khi nạp nền, run, dữ liệu đã kiểm định và
khôi phục RNG sau cùng. Callback hoàn tất công việc hoặc phát sinh ngoại lệ.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence, Sized
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from itertools import islice
from math import ceil, cos, isfinite, pi
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from torch import Tensor, nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from ..data.collators import TrainingCollator
from ..data.processed import LABEL_IDS, NEWLINE
from ..e1_config import E1Config
from ..models.qwen_qlora import load_model
from ..utils.experiment import ExperimentRun
from ..utils.resources import measure_phase, throughput
from .sampler import EpochSampler, SamplerState

Batch = Mapping[str, Tensor]
Signature = tuple[tuple[str, tuple[int, ...], str], ...]


def trainable_parameters(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    """Khóa thứ tự theo tên, chỉ chấp nhận A/B của adapter default đã nạp."""
    items = []
    for name, p in model.named_parameters(remove_duplicate=False):
        is_adapter = name.endswith((".lora_A.default.weight", ".lora_B.default.weight"))
        if is_adapter != p.requires_grad:
            raise ValueError(f"Sai quyền cập nhật của tham số {name}.")
        if is_adapter:
            if p.dtype != torch.float32:
                raise ValueError(f"Sai dtype FP32 tại {name}.")
            items.append((name, p))
    items.sort(key=lambda item: item[0])
    if not items or len({id(p) for _, p in items}) != len(items):
        raise ValueError("Danh sách tham số trainable trống hoặc trùng.")
    return items


def signature(items: Sequence[tuple[str, nn.Parameter]]) -> Signature:
    """Danh mục để kiểm tra trước khi ghép moment AdamW với tham số."""
    return tuple((name, tuple(p.shape), str(p.dtype)) for name, p in items)


def make_optimizer(model: nn.Module, config: E1Config) -> AdamW:
    """Gọi sau load_model vì assign=True có thể thay Parameter khi resume."""
    spec = config.experiment.optimizer
    return AdamW([p for _, p in trainable_parameters(model)], lr=spec.learning_rate,
                 weight_decay=spec.weight_decay, betas=(spec.beta1, spec.beta2),
                 eps=spec.epsilon, foreach=spec.foreach)


def check_optimizer(model: nn.Module, optimizer: AdamW, expected: Signature) -> list[nn.Parameter]:
    items = trainable_parameters(model)
    groups = optimizer.param_groups
    params = [p for _, p in items]
    if (signature(items) != expected or len(groups) != 1
            or [id(p) for p in groups[0]["params"]] != [id(p) for p in params]):
        raise ValueError("Optimizer thiếu, thừa, sai thứ tự hoặc giữ Parameter cũ.")
    return params


def lr_factor(step: int, warmup: int, total: int) -> float:
    """Tỷ lệ LR cho lần cập nhật kế tiếp sau step lần cập nhật hoàn tất."""
    if not (0 < warmup < total and 0 <= step <= total):
        raise ValueError("Bước ngoài lịch E1.")
    if step <= warmup:
        return step / warmup
    return (1 + cos(pi * (step - warmup) / (total - warmup))) / 2


def make_scheduler(optimizer: AdamW, config: E1Config) -> LambdaLR:
    plan = config.experiment.plan
    return LambdaLR(optimizer, lambda t: lr_factor(t, plan.warmup_steps, plan.total_optimizer_steps))


def supervised_tokens(batch: Batch, ignore: int, *, v1: E1Config | None = None) -> int:
    """Đếm sau dịch causal. Forward vẫn nhận labels nguyên bản để model tự dịch."""
    if set(batch) != {"input_ids", "labels", "attention_mask"}:
        raise ValueError("Sai trường của batch Train.")
    ids, labels, mask = (batch[k] for k in ("input_ids", "labels", "attention_mask"))
    if any(t.ndim != 2 or t.device.type != "cpu" or t.dtype != torch.long
           or t.shape != ids.shape for t in (ids, labels, mask)) or min(ids.shape) < 1:
        raise ValueError("Sai shape, dtype hoặc thiết bị của batch CPU.")
    active = labels != ignore
    if ((ids < 0).any() or ((mask != 0) & (mask != 1)).any() or (mask[:, 1:] > mask[:, :-1]).any()
            or active[:, 0].any() or (active & ((labels != ids) | (mask == 0))).any()):
        raise ValueError("Sai labels, attention_mask hoặc vị trí padding.")
    if v1 is not None:
        if ids.shape[1] > v1.experiment.max_length or ((ids == v1.model.pad_token_id) != (mask == 0)).any():
            raise ValueError("Sai độ dài hoặc PAD theo v1.")
        for row, target, length in zip(ids, labels, mask.sum(dim=1).tolist(), strict=True):
            # Kiểm định labels đã cung cấp theo hậu tố cố định v1, không tạo lại labels.
            if (length < 6 or row[length-1] != NEWLINE or row[length-2] != v1.model.eos_token_id
                    or tuple(row[length-5:length-2].tolist()) not in LABEL_IDS
                    or not torch.equal(target[length-5:length-1], row[length-5:length-1])
                    or (target[:length-5] != ignore).any() or (target[length-1:] != ignore).any()):
                raise ValueError("Sai completion, EOS, newline hoặc mask của v1.")
    counts = active[:, 1:].sum(dim=1)
    if (counts == 0).any():
        raise ValueError("Mẫu không có supervised token sau causal shift.")
    return int(counts.sum())


@dataclass(frozen=True)
class WindowMetrics:
    micro_batches: int
    samples: int
    supervised_tokens: int
    non_padding_tokens: int
    padded_tokens: int
    widths: tuple[int, ...]
    loss: float
    grad_norm_before: float
    grad_norm_after: float
    learning_rate_used: float
    learning_rate_next: float


def update_window(model: nn.Module, optimizer: AdamW, scheduler: LambdaLR, manifest: Signature,
                  batches: Sequence[Batch], config: E1Config, *, strict_v1: bool = True) -> WindowMetrics:
    """Một bước nguyên vẹn. Caller loại phiên đang chạy nếu có ngoại lệ sau khi bắt đầu."""
    if not batches or scheduler.optimizer is not optimizer:
        raise ValueError("Cửa sổ rỗng hoặc scheduler sai optimizer.")
    params = check_optimizer(model, optimizer, manifest)
    if any(p.grad is not None for p in model.parameters()):
        raise ValueError("Cửa sổ bắt đầu khi gradient cũ vẫn tồn tại.")
    exp = config.experiment
    if scheduler.last_epoch >= exp.plan.total_optimizer_steps:
        raise ValueError("Đã hết lịch optimizer.")
    counts = [supervised_tokens(b, exp.ignore_index, v1=config if strict_v1 else None) for b in batches]
    total = sum(counts)
    device = params[0].device
    losses = []
    for batch, count in zip(batches, counts, strict=True):
        inputs = {k: t.to(device) for k, t in batch.items()}
        context = (torch.autocast("cuda", dtype=getattr(torch, exp.training.autocast_dtype))
                   if device.type == "cuda" else nullcontext())
        with context:
            loss = model(**inputs).loss
        if loss.ndim != 0 or not torch.isfinite(loss):
            raise ValueError("Loss phải là scalar hữu hạn.")
        losses.append(loss.item() * count)
        (loss * (count / total)).backward()
        del loss, inputs

    if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
        raise ValueError("Trọng số nền nhận gradient.")
    if any(p.grad is None for p in params):
        raise ValueError("Thiếu gradient LoRA.")
    # error_if_nonfinite kiểm tra chuẩn toàn cục trước khi thay đổi gradient.
    before = nn.utils.clip_grad_norm_(params, exp.optimizer.max_grad_norm, error_if_nonfinite=True)
    after = nn.utils.get_total_norm([p.grad for p in params], error_if_nonfinite=True)
    used = optimizer.param_groups[0]["lr"]
    optimizer.step()
    # Kiểm tra cả moment trên cùng GPU, chỉ chuyển một kết quả tổng hợp về CPU.
    finite = [p.detach().isfinite().all() for p in params]
    for p in params:
        state = optimizer.state[p]
        if not {"step", "exp_avg", "exp_avg_sq"} <= state.keys():
            raise ValueError("Thiếu trạng thái AdamW.")
        if state["step"].item() != scheduler.last_epoch + 1:
            raise ValueError("AdamW chưa hoàn thành đúng một lần cập nhật.")
        finite.extend(state[k].isfinite().all() for k in ("exp_avg", "exp_avg_sq"))
    if not torch.stack(finite).all():
        raise ValueError("Adapter hoặc moment AdamW không hữu hạn sau cập nhật.")
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    real = sum(int(b["attention_mask"].sum()) for b in batches)
    return WindowMetrics(len(batches), sum(b["labels"].shape[0] for b in batches), total, real,
                         sum(b["labels"].numel() for b in batches) - real,
                         tuple(b["labels"].shape[1] for b in batches), sum(losses)/total,
                         before.item(), after.item(), used, optimizer.param_groups[0]["lr"])


@dataclass(frozen=True)
class TrainingState:
    """Ranh giới sau zero_grad. Epoch và vị trí kế tiếp nằm trong sampler."""

    protocol_version: str
    research_hash: str
    run_id: str
    sampler: SamplerState
    parameters: Signature
    global_step: int = 0
    micro_batches: int = 0
    samples: int = 0
    supervised_tokens: int = 0
    loss_sum: float = 0.
    summary_loss_sum: float = 0.
    summary_tokens: int = 0
    learning_rate_used: float = 0.
    learning_rate_next: float = 0.
    epoch_complete: bool = False
    pending: tuple[str, ...] = ()
    finished: bool = False
    parent_run_id: str | None = None


Event = Callable[[str, TrainingState, dict[str, Any]], None]


def tracking_callback(run: ExperimentRun, handler: Event) -> Event:
    """Chuyển yêu cầu cho handler trước khi ghi sự kiện vào run của caller."""
    def record(name: str, state: TrainingState, fields: dict[str, Any]) -> None:
        handler(name, state, fields)
        run.event(name, epoch=state.sampler.epoch, global_step=state.global_step, **fields)
    return record


def boundary_events(config: E1Config, step: int, end: bool) -> tuple[str, ...]:
    """Checkpoint cuối epoch phải mang theo các công việc còn chờ."""
    plan = config.experiment.plan
    events = []
    if step in plan.checkpoint_steps:
        events.append("checkpoint")
    if end:
        events.extend(("epoch_end", "validation_loss"))
        if step in plan.candidate_steps:
            events.append("candidate_adapter")
        if step == plan.total_optimizer_steps:
            events.append("training_end")
    return tuple(events)


class TrainingLoop:
    """Điều khiển một phiên. API cấp thấp nhận mô hình đã kiểm định hoặc fixture CPU."""

    def __init__(self, config: E1Config, model: nn.Module, run_id: str, *, strict_v1: bool = True,
                 requires_restore: bool = False):
        self.config = config
        self.model = model
        self.strict_v1 = strict_v1
        self.optimizer = make_optimizer(model, config)
        self.scheduler = make_scheduler(self.optimizer, config)
        self.manifest = signature(trainable_parameters(model))
        self.state = TrainingState(config.experiment.protocol_version, config.research_hash(), run_id,
                                   self._sampler(0).state, self.manifest)
        self.unsafe = False
        self.requires_restore = requires_restore
        self._running = False

    def _sampler(self, epoch: int, saved: SamplerState | None = None) -> EpochSampler:
        exp = self.config.experiment
        return EpochSampler(exp.plan.train_samples, exp.data_seed, epoch, exp.dataset_fingerprint, saved)

    def restore(self, state: TrainingState) -> None:
        """Nhận tiến độ sau khi caller nạp adapter, optimizer, scheduler và kiểm tra nguồn.

        Giữ run_id mới do caller cung cấp. Việc nạp RNG và xác thực checkpoint thuộc 15.6.
        """
        if self.unsafe or self._running:
            raise RuntimeError("Cần dựng phiên mới từ checkpoint hợp lệ.")
        self._validate(state)
        if self.state.run_id == state.run_id:
            raise ValueError("Resume cần run_id mới liên kết với run nguồn.")
        self.state = replace(state, run_id=self.state.run_id, parent_run_id=state.run_id)
        self.requires_restore = False

    def _validate(self, s: TrainingState) -> None:
        exp = self.config.experiment
        plan, train = exp.plan, exp.training
        epoch, offset = s.sampler.epoch, s.sampler.offset
        self._sampler(epoch, s.sampler)
        if (s.protocol_version != exp.protocol_version or s.research_hash != self.config.research_hash()
                or s.parameters != self.manifest or not s.run_id):
            raise ValueError("Sai định danh nghiên cứu, run hoặc danh mục tham số.")
        counts = (s.global_step, s.micro_batches, s.samples, s.supervised_tokens, s.summary_tokens)
        if any(type(v) is not int or v < 0 for v in counts):
            raise ValueError("Bộ đếm tiến độ phải là số nguyên không âm.")
        end = offset == plan.train_samples
        if (not 0 <= epoch < train.max_epochs or (not end and offset % plan.effective_batch_size)
                or s.epoch_complete != end):
            raise ValueError("Epoch hoặc vị trí resume ngoài ranh giới optimizer step.")
        step = epoch * plan.optimizer_steps_per_epoch + ceil(offset / plan.effective_batch_size)
        if (s.global_step != step or s.samples != epoch * plan.train_samples + offset
                or s.micro_batches != epoch * plan.micro_batches_per_epoch + ceil(offset / train.micro_batch_size)
                or s.supervised_tokens < s.samples or (self.strict_v1 and s.supervised_tokens != 4*s.samples)):
            raise ValueError("Bộ đếm không khớp sampler.")
        if (not isfinite(s.loss_sum) or not isfinite(s.summary_loss_sum)
                or not 0 <= s.summary_tokens <= s.supervised_tokens
                or (s.summary_tokens == 0) != (step % exp.monitoring.summary_every_steps == 0)
                or (not s.summary_tokens and s.summary_loss_sum != 0)):
            raise ValueError("Tổng loss và mẫu số không nhất quán.")
        pending = boundary_events(self.config, step, end)
        if (s.pending not in [pending[i:] for i in range(len(pending)+1)]
                or s.finished != (step == plan.total_optimizer_steps and not s.pending)):
            raise ValueError("Sai thứ tự sự kiện đang chờ hoặc trạng thái cuối.")
        params = check_optimizer(self.model, self.optimizer, self.manifest)
        group = self.optimizer.param_groups[0]
        opt = exp.optimizer
        if ((group["betas"], group["eps"], group["weight_decay"], group["foreach"], group["initial_lr"])
                != ((opt.beta1, opt.beta2), opt.epsilon, opt.weight_decay, opt.foreach, opt.learning_rate)
                or self.scheduler.base_lrs != [opt.learning_rate]):
            raise ValueError("Sai cấu hình AdamW hoặc scheduler khi tiếp tục.")
        if set(self.optimizer.state) != (set(params) if step else set()):
            raise ValueError("Sai tập Parameter có trạng thái AdamW.")
        for p, moments in self.optimizer.state.items():
            if (moments["step"].item() != step or any(
                moments[k].shape != p.shape or moments[k].dtype != p.dtype or moments[k].device != p.device
                for k in ("exp_avg", "exp_avg_sq")
            )):
                raise ValueError("Sai bước, shape, dtype hoặc thiết bị của moment AdamW.")
        previous_lr = opt.learning_rate * lr_factor(max(0, step-1), plan.warmup_steps, plan.total_optimizer_steps)
        expected_lr = opt.learning_rate * lr_factor(step, plan.warmup_steps, plan.total_optimizer_steps)
        if (s.learning_rate_used != previous_lr or self.scheduler.last_epoch != step
                or group["lr"] != expected_lr or self.scheduler.get_last_lr() != [expected_lr]
                or s.learning_rate_next != expected_lr):
            raise ValueError("TrainingState và lịch LR không nhất quán.")

    def _deliver(self, callback: Event) -> None:
        while self.state.pending:
            name, *remaining = self.state.pending
            # Callback checkpoint nhận trạng thái có thể lưu: nếu ghi thành công,
            # resume tiếp tục với sự kiện kế tiếp. Nếu lỗi, live state chưa xác nhận.
            next_state = replace(self.state, pending=tuple(remaining), finished=name == "training_end")
            callback(name, next_state, {})
            self.state = next_state

    def run(self, dataset: Sized, callback: Event, *, stop_requested: Callable[[], bool] = lambda: False,
            collate: Callable | None = None) -> TrainingState:
        """Chạy tới cuối hoặc dừng ở ranh giới an toàn. Callback lỗi luôn làm dừng phiên."""
        if self.unsafe or self._running:
            raise RuntimeError("Phiên đang chạy hoặc cần khôi phục từ checkpoint hợp lệ.")
        if self.requires_restore:
            raise RuntimeError("Resume cần nạp trạng thái optimizer, scheduler và tiến độ trước khi chạy.")
        self._validate(self.state)
        if len(dataset) != self.config.experiment.plan.train_samples:
            raise ValueError("Sai kích thước tập Train.")
        self._running = True
        try:
            return self._run(dataset, callback, stop_requested, collate or TrainingCollator(self.config))
        except BaseException as exc:
            # Bắt cả KeyboardInterrupt. Không thử tiếp trên trọng số/RNG có thể đã đổi.
            self.unsafe = True
            try:
                callback("error", self.state, {"error_type": type(exc).__name__, "requires_restore": True})
            except BaseException as notification:
                exc.add_note(f"Callback báo lỗi cũng thất bại ({type(notification).__name__}).")
            raise
        finally:
            self._running = False

    def _run(self, dataset: Sized, callback: Event, stop: Callable[[], bool], collate: Callable) -> TrainingState:
        exp = self.config.experiment
        train = exp.training
        while not self.state.finished:
            self._deliver(callback)
            if self.state.finished:
                break
            if stop():
                callback("safe_stop", self.state, {})
                break
            if self.state.epoch_complete:
                sampler = self._sampler(self.state.sampler.epoch + 1)
                self.state = replace(self.state, sampler=sampler.state, epoch_complete=False)
            else:
                sampler = self._sampler(self.state.sampler.epoch, self.state.sampler)
            started = perf_counter()
            loader = sampler.loader(dataset, train.micro_batch_size, collate, num_workers=exp.num_workers,
                                    pin_memory=exp.pin_memory, drop_last=exp.drop_last)
            iterator = iter(loader)
            callback("loader_ready", self.state, {"setup_seconds": perf_counter() - started})
            self.model.train()
            self.model.config.use_cache = train.use_cache
            self.optimizer.zero_grad(set_to_none=True)
            while not self.state.epoch_complete:
                if stop():
                    callback("safe_stop", self.state, {})
                    return self.state
                batches = list(islice(iterator, train.gradient_accumulation_steps))
                remaining = self.state.sampler.size - self.state.sampler.offset
                expected = min(remaining, train.micro_batch_size * train.gradient_accumulation_steps)
                sizes = [min(train.micro_batch_size, expected-i) for i in range(0, expected, train.micro_batch_size)]
                if [b["input_ids"].size(0) for b in batches] != sizes:
                    raise ValueError("DataLoader cung cấp sai số mẫu của cửa sổ.")
                device = str(next(self.model.parameters()).device)
                with measure_phase("training", device=device) as resources:
                    metrics = update_window(self.model, self.optimizer, self.scheduler, self.manifest,
                                            batches, self.config, strict_v1=self.strict_v1)
                self._record(metrics, resources, callback)
                self._deliver(callback)
        return self.state

    def _record(self, metrics: WindowMetrics, resources: dict, callback: Event) -> None:
        s = self.state
        step = s.global_step + 1
        cursor = replace(s.sampler, offset=s.sampler.offset + metrics.samples)
        end = cursor.offset == cursor.size
        numerator = metrics.loss * metrics.supervised_tokens
        tokens = s.summary_tokens + metrics.supervised_tokens
        weighted = s.summary_loss_sum + numerator
        summary = step % self.config.experiment.monitoring.summary_every_steps == 0
        self.state = replace(s, sampler=cursor, epoch_complete=end, global_step=step,
                             micro_batches=s.micro_batches + metrics.micro_batches, samples=s.samples + metrics.samples,
                             supervised_tokens=s.supervised_tokens + metrics.supervised_tokens,
                             loss_sum=s.loss_sum + numerator, summary_tokens=0 if summary else tokens,
                             summary_loss_sum=0. if summary else weighted, learning_rate_used=metrics.learning_rate_used,
                             learning_rate_next=metrics.learning_rate_next, pending=boundary_events(self.config, step, end))
        seconds = resources["elapsed_seconds"]
        callback("optimizer_step", self.state, {**asdict(metrics), "training_seconds": seconds,
                 "resources": resources, **throughput(seconds, samples=metrics.samples,
                 non_padding_tokens=metrics.non_padding_tokens, supervised_tokens=metrics.supervised_tokens)})
        if summary:
            callback("summary", self.state, {"loss": weighted/tokens, "supervised_tokens": tokens})


def prepare_pipeline(config: E1Config, run_id: str, *, adapter_dir: Path | None = None,
                     metadata: Mapping[str, str] | None = None) -> TrainingLoop:
    """Giao diện cho caller sau kiểm định. Nạp và kiểm định adapter trước khi tạo AdamW."""
    config = E1Config.model_validate(config.to_dict())
    loaded = load_model(config, "training" if adapter_dir is None else "resume",
                        adapter_dir=adapter_dir, metadata=metadata)
    return TrainingLoop(config, loaded.model, run_id, requires_restore=adapter_dir is not None)
