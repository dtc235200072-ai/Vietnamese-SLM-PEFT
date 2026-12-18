"""Kiểm thử toàn tuyến bằng dữ liệu v1 và completion mô phỏng, không chạy Qwen."""

import hashlib
import json
import random
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import ResolvedConfig, load_config
from src.data.collators import GenerationCollator, TrainingCollator
from src.data.processed import ProcessedData, load_processed
from src.evaluation.classification import evaluate_texts
from src.utils.experiment import ExperimentRun, start_run
from src.utils.reproducibility import make_generator, seed_everything, seed_worker
from src.utils.resources import measure_phase, throughput

ROOT = Path(__file__).resolve().parents[1]
ENTRY = "configs/experiments/uit_vsfc_smoke.json"
Record = dict[str, Any]


def canonical(value: Any) -> bytes:
    """Chuẩn hóa dữ liệu xác định để so sánh giữa các tiến trình."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


class PipelineTests(unittest.TestCase):
    """Chỉ ghi vào thư mục tạm và khôi phục trạng thái ngẫu nhiên sau mỗi ca."""

    def setUp(self) -> None:
        self.assertFalse(torch.cuda.is_initialized())
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.config = load_config(ENTRY, root=ROOT)
        self.assertEqual(self.config.research_hash(),
                         "6c76657dc658b1cf02431ede2af248d2b3f3854c728599f122e30cd2817ece91")

    def tearDown(self) -> None:
        self.assertFalse(torch.cuda.is_initialized())

    def check_split(self, data: ProcessedData, config: ResolvedConfig, training: bool) -> Record:
        """Đối chiếu từng hàng với Dataset, tách chỉ số khỏi đầu vào mô hình."""
        dataset = data.train if training else data.validation
        collator = TrainingCollator(config) if training else GenerationCollator(config)
        exp = config.experiment

        def collate(rows: list[Record]) -> tuple[list[int], dict[str, torch.Tensor]]:
            before = canonical(rows)
            batch = collator(rows)
            self.assertEqual(canonical(rows), before)
            return [row["original_index"] for row in rows], batch

        loader = DataLoader(dataset, batch_size=exp.batch_size, shuffle=False, num_workers=0,
                            drop_last=False, collate_fn=collate, worker_init_fn=seed_worker,
                            generator=make_generator(exp.data_seed))
        indices = []
        source_hash = hashlib.sha256()
        padded_hash = hashlib.sha256()
        batches = tokens = positions = pads = supervised = ignored = longest = 0
        size = 0
        for ids, batch in loader:
            fields = {"input_ids", "attention_mask"} | ({"labels"} if training else set())
            self.assertEqual(set(batch), fields)
            self.assertTrue(all(t.device.type == "cpu" and t.dtype == torch.long for t in batch.values()))
            values = {key: t.tolist() for key, t in batch.items()}
            padded_hash.update(canonical(values) + b"\n")
            size, width = batch["input_ids"].shape
            self.assertEqual(size, len(ids))
            self.assertEqual(width, max(map(sum, values["attention_mask"])))
            self.assertLessEqual(width, exp.max_length)
            batches += 1
            positions += size * width
            longest = max(longest, width)
            for i, idx in enumerate(ids):
                row = dataset[len(indices)]
                self.assertEqual(idx, row["original_index"])
                indices.append(idx)
                source_hash.update(canonical(row) + b"\n")
                n = row["sequence_length"]
                pad = width - n
                mask = values["attention_mask"][i]
                self.assertEqual(mask, [1]*n + [0]*pad if training else [0]*pad + [1]*n)
                tokens += sum(mask)
                pads += mask.count(0)
                padding = [config.model.pad_token_id] * pad
                self.assertEqual(values["input_ids"][i], row["input_ids"] + padding if training
                                 else padding + row["input_ids"])
                if training:
                    labels = values["labels"][i]
                    self.assertEqual(labels, row["labels"] + [exp.ignore_index] * pad)
                    p = row["prompt_length"]
                    self.assertEqual(labels[:p], [exp.ignore_index] * p)
                    self.assertEqual(labels[p:n-1], row["input_ids"][p:-1])
                    self.assertEqual(labels[n-2], config.model.eos_token_id)
                    self.assertEqual(labels[n-1], exp.ignore_index)
                    ignored += labels.count(exp.ignore_index)
                    supervised += width - labels.count(exp.ignore_index)
                else:
                    self.assertEqual(row["prompt_length"], n)
                    self.assertNotIn("labels", row)
                    self.assertNotIn("sentiment", row)
        self.assertEqual(len(set(indices)), len(dataset))
        self.assertEqual(len(indices), len(dataset))
        self.assertEqual(size, 4 if training else 3)
        self.assertEqual((len(indices), batches, tokens, positions, pads, longest, supervised, ignored),
                         (11424, 2856, 986454, 1117732, 131278, 246, 45696, 1072036) if training
                         else (1583, 396, 127560, 144278, 16718, 232, 0, 0))
        return {"samples": len(indices), "batches": batches, "tokens": tokens, "positions": positions,
                "pads": pads, "longest": longest, "supervised": supervised, "ignored": ignored,
                "indices": digest(indices), "source": source_hash.hexdigest(), "padded": padded_hash.hexdigest()}

    def check_metrics(self, actual: list[int], predicted: list[int], result: Record) -> None:
        """Tính trực tiếp từ số đếm bằng Python, độc lập với scikit-learn."""
        matrix = [[0] * 4 for _ in range(3)]
        for a, b in zip(actual, predicted, strict=True):
            matrix[a][3 if b == -1 else b] += 1
        self.assertEqual(result["confusion_matrix"], matrix)
        support = list(map(sum, matrix))
        self.assertEqual(support, [705, 73, 805])
        self.assertEqual(sum(support), 1583)
        self.assertEqual(result["total"], 1583)
        correct = sum(matrix[i][i] for i in range(3))
        invalid = sum(row[3] for row in matrix)
        self.assertEqual((result["correct"], result["invalid_count"]), (correct, invalid))
        self.assertAlmostEqual(result["accuracy"], correct / 1583)
        self.assertAlmostEqual(result["invalid_rate"], invalid / 1583)
        scores = []
        for i, count in enumerate(support):
            tp = matrix[i][i]
            guesses = sum(row[i] for row in matrix)
            scores.append((tp / guesses if guesses else 0, tp / count, 2 * tp / (count + guesses)))
            self.assertEqual(result["per_class"][i]["support"], count)
            for key, value in zip(("precision", "recall", "f1"), scores[i]):
                self.assertAlmostEqual(result["per_class"][i][key], value)
        for j, key in enumerate(("macro_precision", "macro_recall", "macro_f1")):
            self.assertAlmostEqual(result[key], sum(s[j] for s in scores) / 3)
        self.assertAlmostEqual(result["weighted_f1"], sum(s[2]*n for s, n in zip(scores, support)) / 1583)

    def simulate(self, data: ProcessedData, config: ResolvedConfig) -> tuple[Record, Record]:
        """Giữ dự đoán gắn với từng mẫu khi đổi thứ tự bằng bộ sinh riêng."""
        indices = [row["original_index"] for row in data.validation]
        actual = [data.validation_labels[i] for i in indices]
        order = torch.randperm(len(indices), generator=make_generator(config.experiment.data_seed)).tolist()
        shuffled = [indices[pos] for pos in order]
        aligned = [data.validation_labels[i] for i in shuffled]
        self.assertNotEqual(shuffled, indices)
        self.assertEqual(aligned, [actual[pos] for pos in order])
        rng = random.Random(config.experiment.seed)
        mixed = [rng.choice([0, 1, 2, -1]) for _ in indices]
        names = {**config.dataset.label_id_to_text, -1: "Tích cực."}
        metrics = {}
        for name, predictions in (("perfect", actual), ("positive", [2]*len(indices)),
                                  ("invalid", [-1]*len(indices)), ("mixed", mixed)):
            texts = [names[i] for i in predictions]
            result = evaluate_texts(actual, texts, config.dataset)
            self.check_metrics(actual, predictions, result)
            self.assertEqual(result, evaluate_texts(aligned, [texts[i] for i in order], config.dataset))
            metrics[name] = result
        return metrics, {"shuffle": digest(shuffled), "predictions": digest(mixed),
                         "references": digest(actual), "metrics": digest(metrics)}

    def check_files(self, run: ExperimentRun, config: ResolvedConfig, status: str) -> Record:
        """Đọc lại toàn bộ JSON và JSONL, từ chối cả số không hữu hạn."""
        files = {}
        for path in [*run.results.iterdir(), *run.logs.iterdir()]:
            raw = path.read_text(encoding="utf-8")
            for marker in ("PRIVATE_MARKER", "BEGIN PRIVATE KEY", "access_token", "password",
                           str(Path.home()).replace("\\", "\\\\"), str(self.root).replace("\\", "\\\\")):
                self.assertNotIn(marker, raw)
            value = [json.loads(line) for line in raw.splitlines()] if path.suffix == ".jsonl" else json.loads(raw)
            canonical(value)
            files[path.name] = value
        self.assertEqual(set(files), {"config.json", "metadata.json", "metrics.json",
                                      "resources.json", "events.jsonl"})
        self.assertEqual(files["config.json"], config.to_dict())
        meta = files["metadata.json"]
        self.assertEqual(meta["config_sha256"], config.research_hash())
        self.assertEqual(meta["run_id"], run.run_id)
        self.assertEqual(meta["status"], status)
        self.assertIsNone(meta["model_revision"])
        events = files["events.jsonl"]
        self.assertEqual([e["event"] for e in events], ["running", "simulation", status])
        times = [meta["started_at"], *(e["utc"] for e in events), meta["ended_at"]]
        parsed = [datetime.fromisoformat(t) for t in times]
        self.assertTrue(all(t.utcoffset() == timedelta(0) for t in parsed))
        self.assertEqual(parsed, sorted(parsed))
        return files

    def pipeline(self, config: ResolvedConfig) -> Record:
        """Tách kết quả xác định khỏi thời gian, bộ nhớ và định danh lần chạy."""
        seed_everything(config.experiment.seed)
        with start_run(config, root=self.root) as run:
            run.event("simulation")
            with measure_phase("preprocessing") as loading:
                data = load_processed(config, root=ROOT)
            with measure_phase("evaluation") as evaluation:
                train = self.check_split(data, config, True)
                validation = self.check_split(data, config, False)
                metrics, hashes = self.simulate(data, config)
            for phase in (loading, evaluation):
                self.assertGreater(phase["elapsed_seconds"], 0)
                for end in ("ram_start", "ram_end"):
                    self.assertGreater(phase[end]["process_rss_bytes"], 0)
                for key in ("allocated", "reserved", "peak_allocated", "peak_reserved"):
                    self.assertIsNone(phase[f"torch_{key}_bytes"])
            resources = {"loading": loading, "evaluation": evaluation, "train": train,
                         "validation": validation, "rates": throughput(
                             evaluation["elapsed_seconds"], samples=train["samples"] + validation["samples"],
                             non_padding_tokens=train["tokens"] + validation["tokens"],
                             supervised_tokens=train["supervised"])}
            run.write_metrics(metrics)
            run.write_resources(resources)
        files = self.check_files(run, config, "completed")
        self.assertEqual(files["metrics.json"], metrics)
        self.assertEqual(files["resources.json"], resources)
        self.assertIsNone(files["metadata.json"]["error"])
        return {"run_id": run.run_id, "timing": evaluation, "scores": metrics,
                "stable": {"config": config.research_hash(), "train": train, "validation": validation, **hashes}}

    def test_repeated_pipeline(self) -> None:
        first = self.pipeline(self.config)
        snapshot = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        second = self.pipeline(self.config)
        self.assertNotEqual(first["run_id"], second["run_id"])
        self.assertEqual(first["stable"], second["stable"])
        self.assertEqual(first["scores"], second["scores"])
        self.assertEqual(snapshot, {p: p.read_bytes() for p in snapshot})

    def test_failed_run(self) -> None:
        error = RuntimeError("PRIVATE_MARKER")
        with self.assertRaises(RuntimeError) as caught:
            with start_run(self.config, root=self.root) as run:
                run.event("simulation")
                raise error
        self.assertIs(caught.exception, error)
        files = self.check_files(run, self.config, "failed")
        self.assertEqual(files["metadata.json"]["error"], {"type": "RuntimeError"})
        self.assertEqual(files["metrics.json"], {})
        self.assertEqual(files["resources.json"], {})
