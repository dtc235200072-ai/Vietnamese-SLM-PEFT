"""Kiểm thử vòng đời run trong thư mục tạm, không tạo kết quả chính thức."""

import json
import random
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src.config import load_config
from src.evaluation.classification import evaluate_texts
from src.utils.experiment import git_state, start_run
from src.utils.reproducibility import seed_everything
from src.utils.resources import count_parameters, measure_phase, throughput

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config("configs/experiments/uit_vsfc_smoke.json", root=ROOT)


def read(path: Path) -> dict:
    """Đọc lại từng bản JSON đã ghi."""
    return json.loads(path.read_text(encoding="utf-8"))


class ExperimentTests(unittest.TestCase):
    """Tách riêng thư mục lưu và trạng thái ngẫu nhiên của từng lần thử."""

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())

    def test_cpu_simulation(self) -> None:
        seed_everything(CONFIG.experiment.seed)
        with start_run(CONFIG, root=self.root) as run:
            meta = read(run.results / "metadata.json")
            self.assertEqual(meta["status"], "running")
            self.assertIsNone(meta["ended_at"])
            self.assertIsNone(meta["model_revision"])
            self.assertEqual(meta["config_sha256"], CONFIG.research_hash())
            self.assertEqual(read(run.results / "config.json"), CONFIG.to_dict())
            self.assertEqual(run.results, self.root / "results" / CONFIG.experiment.experiment_id / run.run_id)
            self.assertEqual(run.logs, self.root / "logs" / CONFIG.experiment.experiment_id / run.run_id)
            with measure_phase("evaluation") as phase:
                layer = torch.nn.Linear(4, 3)
                metrics = evaluate_texts([0, 1, 2], ["Tiêu cực", "Trung tính", "?"], CONFIG.dataset)
            resources = {"parameters": count_parameters(layer), "evaluation": phase,
                         "rates": throughput(phase["elapsed_seconds"], samples=3)}
            run.event("simulation", samples=3)
            run.write_metrics(metrics)
            run.write_resources(resources)

        self.assertFalse(torch.cuda.is_initialized())
        self.assertEqual(read(run.results / "metrics.json"), metrics)
        self.assertEqual(metrics["correct"], 2)
        self.assertEqual(metrics["invalid_count"], 1)
        self.assertEqual(read(run.results / "resources.json"), resources)
        self.assertEqual(resources["parameters"]["total_parameters"], 15)
        meta = read(run.results / "metadata.json")
        self.assertEqual(meta["status"], "completed")
        times = [datetime.fromisoformat(meta[k]) for k in ("started_at", "ended_at")]
        self.assertLessEqual(*times)
        for timestamp in times:
            self.assertEqual(timestamp.utcoffset(), timedelta(0))
        lines = (run.logs / "events.jsonl").read_text(encoding="utf-8").splitlines()
        events = [json.loads(line) for line in lines]
        self.assertEqual([e["event"] for e in events], ["running", "simulation", "completed"])
        self.assertEqual(events[1]["fields"], {"samples": 3})

    def test_failed_simulation(self) -> None:
        seed_everything(CONFIG.experiment.seed)
        error = RuntimeError("token=khong_duoc_luu")
        with self.assertRaises(RuntimeError) as caught:
            with start_run(CONFIG, root=self.root) as run:
                with measure_phase("evaluation") as phase:
                    metrics = evaluate_texts([1], ["Trung tính"], CONFIG.dataset)
                run.write_resources(phase)
                run.write_metrics(metrics)
                raise error
        self.assertIs(caught.exception, error)
        meta = read(run.results / "metadata.json")
        self.assertEqual(meta["status"], "failed")
        self.assertIsNotNone(meta["ended_at"])
        self.assertEqual(meta["error"], {"type": "RuntimeError"})
        self.assertEqual(read(run.results / "metrics.json"), metrics)
        self.assertEqual(read(run.results / "resources.json"), phase)
        self.assertEqual(json.loads((run.logs / "events.jsonl").read_text().splitlines()[-1])["event"], "failed")
        for path in self.root.rglob("*"):
            if path.is_file():
                self.assertNotIn("khong_duoc_luu", path.read_text(encoding="utf-8"))

    def test_unique_and_closed(self) -> None:
        with start_run(CONFIG, root=self.root) as first:
            first.write_metrics({"score": 1})
        with start_run(CONFIG, root=self.root) as second:
            self.assertNotEqual(first.run_id, second.run_id)
            second.write_metrics({"score": 2})
        with self.assertRaises(FileExistsError):
            with start_run(CONFIG, root=self.root, run_id=first.run_id):
                self.fail()
        for action in (first.write_metrics, first.write_resources):
            with self.assertRaises(RuntimeError):
                action({})
        with self.assertRaises(RuntimeError):
            first.event("late")
        self.assertEqual(read(first.results / "metrics.json"), {"score": 1})

    def test_paths(self) -> None:
        for bad in ("", "..", "../escape", "/tmp", "C:/abs", "a/b", "a\\b", "CON", "aux.txt", "x."):
            exp = CONFIG.experiment.model_copy(update={"experiment_id": bad})
            changed = CONFIG.model_copy(update={"experiment": exp})
            for config, run_id in ((CONFIG, bad), (changed, "ok")):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    with start_run(config, root=self.root, run_id=run_id):
                        self.fail()
        self.assertFalse(list(self.root.iterdir()))

    def test_git_unavailable(self) -> None:
        with patch("subprocess.check_output", side_effect=FileNotFoundError):
            self.assertEqual(git_state(self.root), {"commit": None, "dirty": None})

    def test_nonfinite(self) -> None:
        with start_run(CONFIG, root=self.root) as run:
            for bad in (float("nan"), float("inf"), -float("inf")):
                with self.assertRaises(ValueError):
                    run.write_metrics({"nested": [bad]})
                with self.assertRaises(ValueError):
                    run.event("invalid", value=bad)
            self.assertEqual(read(run.results / "metrics.json"), {})

    def test_sensitive(self) -> None:
        with start_run(CONFIG, root=self.root) as run:
            for key in ("password", "api_key", "private_key", "access_token", "token"):
                with self.assertRaises(ValueError):
                    run.event("unsafe", nested={key: "private"})
            for text in ("hf_abcdef123456", "C:/Users/person", "-----BEGIN PRIVATE KEY-----"):
                with self.assertRaises(ValueError):
                    run.write_resources({"detail": text})

    def test_atomic_replace(self) -> None:
        with start_run(CONFIG, root=self.root) as run:
            run.write_metrics({"score": 1})
            with patch.object(Path, "replace", side_effect=OSError), self.assertRaises(OSError):
                run.write_metrics({"score": 2})
            self.assertEqual(read(run.results / "metrics.json"), {"score": 1})
            self.assertEqual(len(list(run.results.iterdir())), 4)

    def test_original_exception(self) -> None:
        error = LookupError("mô phỏng")
        with patch("src.utils.experiment.ExperimentRun.event", side_effect=[None, OSError()]) as event:
            with self.assertRaises(LookupError) as caught:
                with start_run(CONFIG, root=self.root) as run:
                    raise error
            self.assertEqual(event.call_count, 2)
        self.assertIs(caught.exception, error)
        self.assertEqual(read(run.results / "metadata.json")["status"], "failed")

    def test_log_collision(self) -> None:
        folder = self.root / "logs" / CONFIG.experiment.experiment_id / "existing"
        folder.mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            with start_run(CONFIG, root=self.root, run_id="existing"):
                self.fail()
        self.assertFalse((self.root / "results").exists())
