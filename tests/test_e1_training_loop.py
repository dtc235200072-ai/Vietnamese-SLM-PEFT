"""Kiểm thử thuật toán E1 trên CPU bằng mô hình nhỏ và dữ liệu tổng hợp."""

from copy import deepcopy
from dataclasses import replace
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn
from torch.nn import functional as F

from src.data.collators import TrainingCollator
from src.data.processed import LABEL_IDS, NEWLINE
from src.e1_config import ROOT, load_e1
from src.training import loop
from src.training.sampler import EpochSampler


def fixture_config():
    """Chỉ thay hình học lô/lịch trong fixture, không thay schema hay tệp JSON."""
    cfg = load_e1()
    exp = cfg.experiment
    small = exp.model_copy(update={
        "train_class_counts": [5, 1, 1],
        "training": exp.training.model_copy(update={"gradient_accumulation_steps": 2}),
        "checkpoint": exp.checkpoint.model_copy(update={"interval_steps": 2}),
        "monitoring": exp.monitoring.model_copy(update={"summary_every_steps": 2}),
    })
    return cfg.model_copy(update={"experiment": small})


def rows():
    samples = []
    for index in range(7):
        ids = [1, 2 + index, 4, 3, 5, 1]
        length = 1 + index % 4
        labels = [-100]*(5-length) + ids[5-length:5] + [-100]
        samples.append(dict(original_index=index*3+10, input_ids=ids, labels=labels, attention_mask=[1]*6))
    return samples


class TinyLM(nn.Module):
    """Logits xác định, embedding đóng băng và hai ma trận FP32, không dropout."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(use_cache=True)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(15)
            self.embed = nn.Embedding(12, 4).requires_grad_(False)
            self.proj = nn.Module()
            self.proj.lora_A = nn.ModuleDict({"default": nn.Linear(4, 3, bias=False)})
            self.proj.lora_B = nn.ModuleDict({"default": nn.Linear(3, 12, bias=False)})
        self.calls = 0

    def forward(self, input_ids, attention_mask, labels):
        from transformers.loss.loss_utils import ForCausalLMLoss
        self.calls += 1
        logits = 9 * self.proj.lora_B.default(self.proj.lora_A.default(self.embed(input_ids)))
        return SimpleNamespace(loss=ForCausalLMLoss(logits, labels, vocab_size=12), logits=logits)


def ready(cfg=None, run_id="cpu-a"):
    return loop.TrainingLoop(cfg or fixture_config(), TinyLM(), run_id, strict_v1=False)


def compare_accumulation():
    """Đo sai số tuyệt đối cực đại theo đại lượng, lấy gradient sau chuẩn hóa trước clip."""
    first, second = ready(), ready()
    second.model.load_state_dict(first.model.state_dict())
    data = rows()[:5]
    collate = TrainingCollator(first.config)
    errors = {}
    def difference(key, a, b):
        delta = (torch.as_tensor(a, dtype=torch.float64)-torch.as_tensor(b, dtype=torch.float64)).abs()
        errors[key] = max(errors.get(key, 0.), delta.max().item())

    def update(session, batches):
        # Đặt tại chỉ số lịch 1 để phép thử có LR khác 0.
        for _, p in loop.trainable_parameters(session.model):
            p.grad = torch.zeros_like(p)
        session.optimizer.step()
        session.scheduler.step()
        session.optimizer.zero_grad(set_to_none=True)
        gradients = []
        original = nn.utils.clip_grad_norm_
        def capture(params, *args, **kwargs):
            gradients.extend(p.grad.clone() for p in params)
            return original(params, *args, **kwargs)
        with patch.object(nn.utils, "clip_grad_norm_", side_effect=capture) as clip:
            metrics = loop.update_window(session.model, session.optimizer, session.scheduler,
                                         session.manifest, batches, session.config, strict_v1=False)
        assert clip.call_count == 1 and metrics.learning_rate_used > 0
        return metrics, gradients

    whole, g1 = update(first, [collate(data)])
    parts = [collate(data[:2]), collate(data[2:4]), collate(data[4:])]
    assert [loop.supervised_tokens(b, -100) for b in parts] == [3, 7, 1]
    split, g2 = update(second, parts)
    assert whole.supervised_tokens == split.supervised_tokens == 11
    difference("loss", whole.loss, split.loss)
    difference("norm_before", whole.grad_norm_before, split.grad_norm_before)
    difference("norm_after", whole.grad_norm_after, split.grad_norm_after)
    assert whole.grad_norm_before > 1 and whole.grad_norm_after <= 1.000001
    for a, b in zip(g1, g2, strict=True):
        difference("gradient", a, b)
    for a, b in zip(first.model.parameters(), second.model.parameters(), strict=True):
        difference("parameter", a, b)
        if a.requires_grad:
            left, right = first.optimizer.state[a], second.optimizer.state[b]
            for key in left:
                difference(key, left[key], right[key])
    return errors


class LossTests(unittest.TestCase):
    def test_equivalence(self):
        errors = compare_accumulation()
        for key, error in errors.items():
            with self.subTest(key=key):
                self.assertLessEqual(error, 1e-6)

    def test_shift_and_weighted_loss(self):
        session = ready()
        batch = TrainingCollator(session.config)(rows())
        out = session.model(**batch)
        terms = []
        for i, line in enumerate(batch["labels"].tolist()):
            for j, label in enumerate(line):
                if label != -100:
                    terms.append(-F.log_softmax(out.logits[i, j-1], dim=-1)[label])
        self.assertEqual(loop.supervised_tokens(batch, -100), len(terms))
        torch.testing.assert_close(out.loss, torch.stack(terms).mean())
        self.assertTrue(torch.equal(batch["labels"], torch.tensor([r["labels"] for r in rows()])))

    def test_v1_mask(self):
        cfg = load_e1()
        data = []
        for i, label in enumerate(LABEL_IDS):
            prefix = [1]*(i+1)
            targets = [*label, cfg.model.eos_token_id]
            ids = prefix + targets + [NEWLINE]
            data.append(dict(input_ids=ids, labels=[-100]*len(prefix) + targets + [-100],
                             attention_mask=[1]*len(ids)))
        batch = TrainingCollator(cfg)(data)
        self.assertEqual(loop.supervised_tokens(batch, -100, v1=cfg), 12)
        for k, i, j, value in (("labels", 1, 1, 1), ("labels", 0, 5, NEWLINE),
                               ("labels", 0, -1, cfg.model.pad_token_id), ("labels", 2, 4, -100),
                               ("input_ids", 0, 5, 2), ("input_ids", 0, -1, 0)):
            damaged = deepcopy(batch)
            damaged[k][i, j] = value
            with self.subTest(k=k, j=j), self.assertRaises(ValueError):
                loop.supervised_tokens(damaged, -100, v1=cfg)

    def test_invalid_batch(self):
        batch = TrainingCollator(load_e1())(rows()[:1])
        for name, bad in (("labels", batch["labels"].int()), ("labels", batch["labels"][:, :-1]),
                          ("labels", torch.full_like(batch["labels"], -100)),
                          ("attention_mask", torch.zeros_like(batch["labels"]))):
            with self.assertRaises(ValueError):
                loop.supervised_tokens({**batch, name: bad}, -100)

    def test_nonfinite_loss(self):
        for value in (float("nan"), float("inf")):
            s = ready()
            with patch.object(s.model, "forward", return_value=SimpleNamespace(loss=torch.tensor(value))):
                with self.assertRaisesRegex(ValueError, "Loss"):
                    s.run(rows(), Mock())
            self.assertEqual((s.scheduler.last_epoch, s.state.samples), (0, 0))

    def test_nonfinite_gradients(self):
        for value in (float("nan"), float("inf"), 3e38):
            s = ready()
            s.model.proj.lora_A.default.weight.register_hook(lambda g: torch.full_like(g, value))
            with self.assertRaises(RuntimeError):
                s.run(rows(), Mock())
            self.assertEqual(s.state.global_step, 0)
            self.assertTrue(s.unsafe)


class OptimizerTests(unittest.TestCase):
    def test_manifest(self):
        s = ready()
        params = loop.check_optimizer(s.model, s.optimizer, s.manifest)
        self.assertEqual(len(params), 2)
        self.assertTrue(all(p.requires_grad for p in params))
        self.assertEqual(s.manifest[0], ("proj.lora_A.default.weight", (3, 4), "torch.float32"))
        self.assertNotIn(id(s.model.embed.weight), list(map(id, params)))
        group = s.optimizer.param_groups[0]
        self.assertEqual((group["betas"], group["eps"], group["foreach"], group["weight_decay"]),
                         ((0.9, 0.999), 1e-8, False, 0.))

    def test_frozen_adapter_or_unfrozen_base(self):
        for key in ("adapter", "base"):
            s = ready()
            if key == "adapter":
                s.model.proj.lora_B.default.requires_grad_(False)
            else:
                s.model.embed.requires_grad_(True)
            with self.assertRaisesRegex(ValueError, "quyền cập nhật"):
                loop.make_optimizer(s.model, s.config)

    def test_post_update_nonfinite(self):
        s = ready()
        original = s.optimizer.step
        def corrupt():
            original()
            next(iter(s.optimizer.state.values()))["exp_avg"].fill_(float("inf"))
        with patch.object(s.optimizer, "step", side_effect=corrupt), self.assertRaisesRegex(ValueError, "moment"):
            s.run(rows(), Mock())
        self.assertTrue(s.unsafe)
        self.assertEqual(s.scheduler.last_epoch, 0)
        self.assertEqual(s.state.sampler.offset, 0)

    def test_replaced_missing_duplicate_and_extra(self):
        for kind in ("replace", "missing", "duplicate", "extra", "order"):
            s = ready()
            group = s.optimizer.param_groups[0]["params"]
            if kind == "replace":
                layer = s.model.proj.lora_A.default
                layer.load_state_dict({"weight": layer.weight.detach().clone()}, assign=True)
            elif kind == "missing":
                group.pop()
            elif kind == "duplicate":
                group.append(group[0])
            elif kind == "extra":
                group.append(s.model.embed.weight)
            else:
                group.reverse()
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "Optimizer"):
                loop.check_optimizer(s.model, s.optimizer, s.manifest)

    def test_parameters_after_load(self):
        cfg = load_e1()
        model = TinyLM()
        def load(*args, **kwargs):
            layer = model.proj.lora_A.default
            layer.load_state_dict({"weight": layer.weight.detach().clone()}, assign=True)
            return SimpleNamespace(model=model)
        with patch.object(loop, "load_model", side_effect=load) as loader:
            s = loop.prepare_pipeline(cfg, "resume-b", adapter_dir=Path("fixture"))
        self.assertEqual(loader.call_args.args[1], "resume")
        self.assertIs(s.optimizer.param_groups[0]["params"][0], model.proj.lora_A.default.weight)
        with self.assertRaisesRegex(RuntimeError, "Resume"):
            s.run(rows(), Mock())

    def test_warmup_and_zero_grad(self):
        s = ready()
        model = s.model
        with torch.no_grad():
            model.proj.lora_B.default.weight.zero_()
        before = deepcopy(model.state_dict())
        s.run(rows(), Mock(), stop_requested=lambda: s.state.global_step == 1)
        self.assertEqual(s.state.learning_rate_used, 0.)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]))
        state = s.optimizer.state
        self.assertEqual(state[model.proj.lora_A.default.weight]["exp_avg"].count_nonzero(), 0)
        self.assertGreater(state[model.proj.lora_B.default.weight]["exp_avg"].count_nonzero(), 0)
        s.run(rows(), Mock())
        self.assertTrue(torch.equal(model.embed.weight, before["embed.weight"]))
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_zero_gradient(self):
        s = ready()
        for _, p in loop.trainable_parameters(s.model):
            p.register_hook(torch.zeros_like)
        events = Mock()
        s.run(rows(), events, stop_requested=lambda: s.state.global_step == 1)
        record = next(call.args[2] for call in events.call_args_list if call.args[0] == "optimizer_step")
        self.assertEqual(record["grad_norm_before"], record["grad_norm_after"])
        self.assertEqual(record["grad_norm_after"], 0.)

    def test_schedule_boundaries(self):
        cfg = load_e1()
        optimizer = loop.make_optimizer(TinyLM(), cfg)
        schedule = loop.make_scheduler(optimizer, cfg)
        for t in range(2143):
            if t in (0, 1, 64, 65, 66, 714, 1428, 2141, 2142):
                ref = t/65 if t <= 65 else math.cos(math.pi/2*(t-65)/(2142-65))**2
                self.assertEqual(schedule.last_epoch, t)
                self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 1e-4*ref, delta=1e-18)
            if t < 2142:
                optimizer.step()
                schedule.step()
        self.assertEqual(schedule.get_last_lr(), [0.])
        with self.assertRaises(ValueError):
            loop.lr_factor(2143, 65, 2142)

    def test_failed_optimizer_after_mutation(self):
        s = ready()
        real = s.optimizer.step
        def fail():
            real()
            raise RuntimeError("AdamW")
        cb = Mock()
        with patch.object(s.optimizer, "step", side_effect=fail), self.assertRaisesRegex(RuntimeError, "AdamW"):
            s.run(rows(), cb)
        self.assertTrue(s.optimizer.state)
        self.assertEqual((s.state.global_step, s.scheduler.last_epoch), (0, 0))
        self.assertTrue(s.unsafe)
        self.assertFalse(any(call.args[0] == "checkpoint" for call in cb.call_args_list))
        with self.assertRaises(RuntimeError):
            s.run(rows(), cb)


class StateTests(unittest.TestCase):
    def test_locked_events(self):
        cfg = load_e1()
        checkpoints, candidates = [], []
        for step in range(1, 2143):
            names = loop.boundary_events(cfg, step, step % 714 == 0)
            self.assertEqual(len(set(names)), len(names))
            if "checkpoint" in names:
                checkpoints.append(step)
            if "candidate_adapter" in names:
                candidates.append(step)
                self.assertLess(names.index("checkpoint"), names.index("validation_loss"))
        self.assertEqual(checkpoints, list(range(119, 2143, 119)))
        self.assertEqual(candidates, [714, 1428, 2142])

    def test_full_pipeline(self):
        s = ready()
        data, seen, records = rows(), [], []
        backwards = Mock(side_effect=lambda grad: grad)
        s.model.proj.lora_B.default.weight.register_hook(backwards)
        def collate(batch):
            seen.extend(row["original_index"] for row in batch)
            return TrainingCollator(s.config)(batch)
        final = s.run(data, lambda *event: records.append(event), collate=collate)
        self.assertEqual((final.global_step, s.scheduler.last_epoch, final.micro_batches,
                          final.samples, final.supervised_tokens), (6, 6, 12, 21, 48))
        self.assertTrue(final.epoch_complete and final.finished)
        self.assertEqual(final.sampler.offset, 7)
        self.assertFalse(final.pending)
        self.assertEqual(s.model.calls, backwards.call_count)
        self.assertEqual(backwards.call_count, 12)
        self.assertFalse(s.model.config.use_cache)
        self.assertTrue(s.model.training)
        for epoch in range(3):
            positions = EpochSampler(7, 42, epoch, s.config.experiment.dataset_fingerprint)
            self.assertEqual(seen[epoch*7:(epoch+1)*7], [data[i]["original_index"] for i in positions])
        names = [name for name, _, _ in records]
        for name in ("loader_ready", "epoch_end", "summary", "checkpoint", "validation_loss", "candidate_adapter"):
            self.assertEqual(names.count(name), 3)
        self.assertEqual(names.count("training_end"), 1)
        steps = [entry for name, _, entry in records if name == "optimizer_step"]
        self.assertEqual([m["samples"] for m in steps], [4, 3]*3)
        self.assertEqual(len(steps), 6)
        for m in steps:
            self.assertGreater(m["samples_per_second"], 0)
            self.assertTrue(isinstance(m["loss"], float))
            self.assertGreater(m["training_seconds"], 0.)
        refs = [sum(x["loss"]*x["supervised_tokens"] for x in steps[i:i+2])/16 for i in (0, 2, 4)]
        self.assertEqual([m["loss"] for n, _, m in records if n == "summary"], refs)
        again = Mock()
        s.run(data, again)
        again.assert_not_called()

    def test_partial_window(self):
        cfg = fixture_config()
        exp = cfg.experiment
        exp = exp.model_copy(update={"training": exp.training.model_copy(update={"gradient_accumulation_steps": 3})})
        s = ready(cfg.model_copy(update={"experiment": exp}))
        events = Mock()
        s.run(rows(), events)
        counts = [(e.args[2]["micro_batches"], e.args[2]["samples"]) for e in events.call_args_list
                  if e.args[0] == "optimizer_step"]
        self.assertEqual(counts, [(3, 6), (1, 1)]*3)

    def test_single_batch_windows_and_summary_at_25(self):
        cfg = fixture_config()
        exp = cfg.experiment
        exp = exp.model_copy(update={
            "training": exp.training.model_copy(update={"gradient_accumulation_steps": 1}),
            "train_class_counts": [14, 2, 1], "monitoring": load_e1().experiment.monitoring,
        })
        s = ready(cfg.model_copy(update={"experiment": exp}))
        events = Mock()
        final = s.run((rows()*3)[:17], events)
        steps = [e.args[2] for e in events.call_args_list if e.args[0] == "optimizer_step"]
        self.assertEqual((final.global_step, final.micro_batches, final.samples), (27, 27, 51))
        summaries = [e.args for e in events.call_args_list if e.args[0] == "summary"]
        self.assertEqual([state.global_step for _, state, _ in summaries], [25])
        numerator = sum(m["loss"]*m["supervised_tokens"] for m in steps[:25])
        tokens = sum(m["supervised_tokens"] for m in steps[:25])
        self.assertEqual(summaries[0][2]["loss"], numerator/tokens)

    def test_dropout_rng_on_resume(self):
        def add_dropout(model):
            model.proj.lora_A.default.register_forward_hook(
                lambda module, inputs, output: F.dropout(output, p=0.2, training=module.training))
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(21)
            first = ready()
            add_dropout(first.model)
            boundary = first.run(rows(), Mock(), stop_requested=lambda: first.state.global_step == 1)
            rng = torch.get_rng_state()
            resumed = ready(run_id="resume")
            add_dropout(resumed.model)
            resumed.model.load_state_dict(first.model.state_dict())
            resumed.optimizer.load_state_dict(deepcopy(first.optimizer.state_dict()))
            resumed.scheduler.load_state_dict(first.scheduler.state_dict())
            resumed.restore(boundary)
            first.run(rows(), Mock())
            expected_rng = torch.get_rng_state()
            torch.set_rng_state(rng)
            resumed.run(rows(), Mock())
            self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))
            for actual, expected in zip(resumed.model.parameters(), first.model.parameters(), strict=True):
                self.assertTrue(torch.equal(actual, expected))

    def test_restore_mid_epoch_and_checkpoint(self):
        for boundary in (1, 2, 6):
            with self.subTest(boundary=boundary):
                first = ready()
                saved = {}
                def record(name, state, metrics):
                    if state.global_step == boundary and name == ("optimizer_step" if boundary == 1 else "checkpoint"):
                        saved.update(model=deepcopy(first.model.state_dict()), opt=deepcopy(first.optimizer.state_dict()),
                                     scheduler=deepcopy(first.scheduler.state_dict()), state=state)
                reference = first.run(rows(), record)
                if boundary != 1:
                    self.assertIn("validation_loss", saved["state"].pending)
                    self.assertNotIn("checkpoint", saved["state"].pending)
                resumed = ready(run_id="cpu-b")
                resumed.model.load_state_dict(saved["model"])
                resumed.optimizer.load_state_dict(saved["opt"])
                resumed.scheduler.load_state_dict(saved["scheduler"])
                resumed.restore(saved["state"])
                events = Mock()
                final = resumed.run(rows(), events)
                self.assertEqual(final, replace(reference, run_id="cpu-b", parent_run_id="cpu-a"))
                after = [(e.args[0], e.args[1].global_step) for e in events.call_args_list]
                if boundary != 1:
                    self.assertEqual(after[:3], [("epoch_end", boundary), ("validation_loss", boundary),
                                                  ("candidate_adapter", boundary)])
                self.assertEqual([step for name, step in after if name == "optimizer_step"],
                                 list(range(boundary+1, 7)))
                for p, q in zip(first.model.parameters(), resumed.model.parameters(), strict=True):
                    self.assertTrue(torch.equal(p, q))
                    if p.requires_grad:
                        for k,v in first.optimizer.state[p].items():
                            self.assertTrue(torch.equal(v, resumed.optimizer.state[q][k]))

    def test_invalid_resume(self):
        s = ready()
        s.run(rows(), Mock(), stop_requested=lambda: s.state.global_step == 1)
        state = s.state
        for invalid in [replace(state, sampler=replace(state.sampler, offset=3)), replace(state, epoch_complete=True),
                        replace(state, global_step=2), replace(state, samples=1), replace(state, micro_batches=1),
                        replace(state, research_hash="x"), replace(state, parameters=()),
                        replace(state, learning_rate_next=0.), replace(state, pending=("checkpoint",)),
                        replace(state, supervised_tokens=-1)]:
            with self.assertRaises(ValueError):
                s.restore(invalid)
        s.optimizer.state.clear()
        with self.assertRaisesRegex(ValueError, "AdamW"):
            s.restore(state)

    def test_callback_failure(self):
        s = ready()
        events = []
        def fail(name, state, fields):
            events.append(name)
            if name == "validation_loss":
                raise LookupError("Validation giả lập")
        with self.assertRaises(LookupError):
            s.run(rows(), fail)
        self.assertEqual((s.state.global_step, s.state.sampler.offset), (2, 7))
        self.assertEqual(s.state.pending, ("validation_loss", "candidate_adapter"))
        self.assertEqual(events[-1], "error")
        self.assertTrue(s.unsafe)

    def test_interrupted_window(self):
        for error in (KeyboardInterrupt, torch.cuda.OutOfMemoryError):
            s = ready()
            cb = Mock()
            forward = s.model.forward
            def fail(**kwargs):
                if s.model.calls:
                    raise error()
                return forward(**kwargs)
            with patch.object(s.model, "forward", side_effect=fail), self.assertRaises(error):
                s.run(rows(), cb)
            self.assertTrue(s.unsafe)
            self.assertEqual((s.state.global_step, s.state.sampler.offset, s.scheduler.last_epoch), (0, 0, 0))
            self.assertEqual([e.args[0] for e in cb.call_args_list], ["loader_ready", "error"])

    def test_safe_stop(self):
        s = ready()
        events = Mock()
        result = s.run(rows(), events, stop_requested=lambda: s.state.global_step == 1)
        self.assertFalse(s.unsafe)
        self.assertEqual(result.sampler.offset, 4)
        self.assertEqual(events.call_args.args[0], "safe_stop")
        self.assertTrue(all(p.grad is None for p in s.model.parameters()))
        self.assertTrue(s.run(rows(), Mock()).finished)

    def test_tracking(self):
        s = ready()
        run, handler = Mock(), Mock()
        s.run(rows(), loop.tracking_callback(run, handler), stop_requested=lambda: s.state.global_step == 1)
        self.assertEqual(handler.call_count, run.event.call_count)
        self.assertEqual(run.event.call_args.kwargs, {"epoch": 0, "global_step": 1})

    def test_cli_and_import(self):
        import json
        for args in ([], ["--plan"], ["--help"], ["--train"]):
            result = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/train_uit_vsfc_qlora.py"), *args],
                                    capture_output=True, cwd=ROOT, check=False)
            if args == ["--train"]:
                self.assertNotEqual(result.returncode, 0)
            else:
                self.assertEqual(result.returncode, 0, result.stderr)
                if args != ["--help"]:
                    plan = json.loads(result.stdout)
                    self.assertFalse(plan["official_training_enabled"])
                    self.assertEqual(plan["research_hash"], load_e1().research_hash())
                    self.assertEqual(plan["total_optimizer_steps"], 2142)
        code = """
import os, sys
from unittest.mock import patch
import torch
before = torch.get_rng_state()
with patch.object(torch.cuda, '_lazy_init', side_effect=AssertionError):
    from scripts import train_uit_vsfc_qlora
    from src.training import loop
assert torch.equal(before, torch.get_rng_state()) and not torch.cuda.is_initialized()
assert not {'transformers','peft','bitsandbytes','tokenizers'} & set(sys.modules)
"""
        subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, check=True)
