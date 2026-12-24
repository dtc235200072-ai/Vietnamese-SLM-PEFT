"""Kiểm thử CPU cho Bước 17 (B1 PhoBERT): config, collator, lịch học, 1 epoch giả lập, chọn epoch và checkpoint SHA-256."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader

from scripts.train_uit_vsfc_phobert import (
    DynamicEncoderCollator,
    EncodedTextDataset,
    build_optimizer_and_scheduler,
    encode_split,
    evaluate_encoder,
    linear_lr_factor,
    normalize_for_model,
    save_best_checkpoint,
    select_best_epoch,
    train_one_epoch,
    verify_checkpoint_checksums,
)
from src.b1_config import load_b1
from src.utils.experiment import start_run


class TinyTokenizer:
    pad_token_id = 1
    unk_token_id = 3

    def encode(self, text: str, add_special_tokens: bool = True, truncation: bool = False, max_length: int | None = None):
        tokens = [0] if add_special_tokens else []
        for word in text.split():
            tokens.append(3 if word == "<unk>" else (4 + (abs(hash(word)) % 40)))
        if add_special_tokens:
            tokens.append(2)
        if truncation and max_length is not None and len(tokens) > max_length:
            tokens = tokens[:max_length - 1] + [2]
        return tokens


class TinyClassifier(nn.Module):
    def __init__(self, vocab: int = 64, hidden: int = 16, num_labels: int = 3):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden, padding_idx=1)
        self.LayerNorm = nn.LayerNorm(hidden)
        self.classifier = nn.Linear(hidden, num_labels)

    def forward(self, input_ids, attention_mask, labels=None):
        h = self.embed(input_ids)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        logits = self.classifier(self.LayerNorm(pooled))
        loss = nn.functional.cross_entropy(logits, labels) if labels is not None else None
        return SimpleNamespace(loss=loss, logits=logits)


class B1PhobertCpuTests(unittest.TestCase):
    def test_config_plan_and_experiment_group_b1(self):
        cfg = load_b1()
        plan = cfg.experiment.plan
        self.assertEqual(plan.train_samples, 11424)
        self.assertEqual(plan.steps_per_epoch, 714)
        self.assertEqual(plan.total_optimizer_steps, 3570)
        self.assertEqual(plan.warmup_steps, 215)
        self.assertEqual(len(cfg.research_hash()), 64)

        with TemporaryDirectory() as tmp:
            with start_run(cfg, root=Path(tmp), group="B1", method=cfg.experiment.method) as run:
                run.event("b1_smoke_ok")
                self.assertTrue((run.results / "metadata.json").is_file())

    def test_encode_split_collator_and_unk_stats(self):
        tok = TinyTokenizer()
        rows = [
            {"original_index": 0, "sentence_model": normalize_for_model("Thầy   giảng rất hay"), "sentiment": 2},
            {"original_index": 1, "sentence_model": "Có <unk> trong câu", "sentiment": 1},
            {"original_index": 2, "sentence_model": " ".join(["từ"] * 300), "sentiment": 0},
        ]
        items, stats = encode_split(rows, tok, lambda s: s.replace("rất hay", "rất_hay"), max_length=256)
        self.assertEqual(stats["samples"], 3)
        self.assertEqual(stats["truncated_count"], 1)
        self.assertEqual(stats["unk_tokens"], 1)
        self.assertEqual(len(items[2]["input_ids"]), 256)

        collate = DynamicEncoderCollator(pad_token_id=1, max_length=256, include_labels=True)
        indices, batch = collate(items[:2])
        self.assertEqual(indices, [0, 1])
        self.assertEqual(batch["input_ids"].shape, batch["attention_mask"].shape)
        self.assertEqual(batch["labels"].tolist(), [2, 1])

    def test_optimizer_weight_decay_and_linear_schedule(self):
        cfg = load_b1()
        model = TinyClassifier()
        opt, sched = build_optimizer_and_scheduler(model, cfg, total_steps=100)
        self.assertEqual(opt.param_groups[0]["weight_decay"], 0.01)
        self.assertEqual(opt.param_groups[1]["weight_decay"], 0.0)
        self.assertAlmostEqual(linear_lr_factor(0, 6, 100), 0.0)
        self.assertAlmostEqual(linear_lr_factor(6, 6, 100), 1.0)
        self.assertAlmostEqual(linear_lr_factor(100, 6, 100), 0.0)

    def test_cpu_train_eval_selection_and_best_only_checkpoint(self):
        cfg = load_b1()
        tok = TinyTokenizer()
        train_rows = [
            {"original_index": i, "sentence_model": f"phản hồi mẫu {i}", "sentiment": i % 3}
            for i in range(12)
        ]
        val_rows = [
            {"original_index": i, "sentence_model": f"đánh giá {i}", "sentiment": i % 3}
            for i in range(6)
        ]
        val_refs = {r["original_index"]: r["sentiment"] for r in val_rows}

        tr_items, _ = encode_split(train_rows, tok, lambda s: s, 64, include_labels=True)
        va_items, _ = encode_split(val_rows, tok, lambda s: s, 64, include_labels=False)

        tr_loader = DataLoader(EncodedTextDataset(tr_items), batch_size=4, shuffle=False,
                               collate_fn=DynamicEncoderCollator(1, 64, include_labels=True))
        va_loader = DataLoader(EncodedTextDataset(va_items), batch_size=4, shuffle=False,
                               collate_fn=DynamicEncoderCollator(1, 64, include_labels=False))

        torch.manual_seed(42)
        model = TinyClassifier()
        opt, sched = build_optimizer_and_scheduler(model, cfg, total_steps=6)
        tr_out = train_one_epoch(model, tr_loader, opt, sched, cfg, device=torch.device("cpu"))
        self.assertEqual(tr_out["steps"], 3)
        self.assertEqual(tr_out["samples"], 12)

        ev_out = evaluate_encoder(model, va_loader, val_refs, cfg, device=torch.device("cpu"))
        self.assertEqual(ev_out["samples"], 6)
        self.assertEqual(ev_out["metrics"]["invalid_count"], 0)
        self.assertEqual(len(ev_out["predictions"]), 6)

        # Kiểm tra thứ tự phân xử hòa chọn epoch.
        e1 = {"epoch": 1, "validation_loss": 0.40, "metrics": {"macro_f1": 0.80, "per_class": [{"id": 1, "f1": 0.50}]}}
        e2 = {"epoch": 2, "validation_loss": 0.35, "metrics": {"macro_f1": 0.80, "per_class": [{"id": 1, "f1": 0.55}]}}
        e3 = {"epoch": 3, "validation_loss": 0.30, "metrics": {"macro_f1": 0.80, "per_class": [{"id": 1, "f1": 0.55}]}}
        self.assertEqual(select_best_epoch([e1, e2, e3])["epoch"], 3)

        # Kiểm tra lưu checkpoint safetensors + SHA-256 và ghi đè sạch bản cũ.
        with TemporaryDirectory() as tmp:
            best_dir = Path(tmp) / "seed_42/best"
            sha1, _ = save_best_checkpoint(model, None, best_dir, {"epoch": 1})
            self.assertEqual(verify_checkpoint_checksums(best_dir), sha1)
            (best_dir / "stale.tmp").write_text("old", encoding="utf-8")
            sha2, _ = save_best_checkpoint(model, None, best_dir, {"epoch": 2})
            self.assertFalse((best_dir / "stale.tmp").exists())
            self.assertEqual(verify_checkpoint_checksums(best_dir), sha2)


if __name__ == "__main__":
    unittest.main()
