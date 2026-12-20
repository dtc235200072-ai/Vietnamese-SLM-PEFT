"""Kiểm thử hợp đồng E0, kiểm định CPU và lưu kết quả mô phỏng tạm thời."""

import ast
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import evaluate_uit_vsfc_zero_shot as cli
from src.config import load_config, read_json
from src.e0_config import DEFAULT, ROOT, load_e0
from src.utils.experiment import start_run


class ConfigTests(unittest.TestCase):
    def test_hash(self):
        config = load_e0()
        self.assertEqual(config.research_hash(), load_e0().research_hash())
        self.assertEqual(json.loads(json.dumps(config.to_dict())), read_json(DEFAULT))
        self.assertEqual(load_config("configs/experiments/uit_vsfc_smoke.json", root=ROOT).research_hash(),
                         "6c76657dc658b1cf02431ede2af248d2b3f3854c728599f122e30cd2817ece91")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "other.json"
            raw = config.to_dict()
            raw["experiment"]["data_seed"] = 43
            path.write_text(json.dumps(raw), encoding="utf-8")
            self.assertNotEqual(config.research_hash(), load_e0(path).research_hash())

    def test_reject_unapproved_fields(self):
        cases = [
            ("experiment", "split", "test"), ("experiment", "adapter", "lora"),
            ("experiment", "demonstrations", False), ("experiment", "batch_size", "4"),
            ("experiment", "extra", 0), ("model", "model_revision", None),
            ("model", "tokenizer_revision", "f"*40), ("generation", "do_sample", True),
            ("generation", "temperature", 0.7), ("generation", "num_beams", True),
            ("generation", "top_k", 4), ("quantization", "cpu_offload", True),
        ]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            for section, field, value in cases:
                with self.subTest(field=field):
                    raw = read_json(DEFAULT)
                    raw.get(section, raw["experiment"].get(section))[field] = value
                    path.write_text(json.dumps(raw), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_e0(path)

    def test_duplicate_nonfinite(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            for replacement in ('"seed":42,"seed":42', '"seed":NaN', '"seed":Infinity', '"seed":1e999'):
                path.write_text(DEFAULT.read_text(encoding="utf-8").replace('"seed": 42', replacement),
                                encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_e0(path)

    def test_notebook_prompt(self):
        metadata = read_json(ROOT / load_e0().dataset.processed_dir / "metadata.json")
        for prefix in ("01", "02"):
            nb = json.loads(next((ROOT / "notebooks").glob(prefix + "_*.ipynb")).read_bytes())
            found = {}
            for cell in nb["cells"]:
                source = "".join(cell["source"])
                if cell["cell_type"] != "code" or "SYSTEM_PROMPT =" not in source:
                    continue
                for node in ast.parse(source).body:
                    if isinstance(node, ast.Assign):
                        key = getattr(node.targets[0], "id", "")
                        if key in ("SYSTEM_PROMPT", "USER_PROMPT"):
                            found[key] = ast.literal_eval(node.value)
            self.assertEqual(found, {"SYSTEM_PROMPT": metadata["prompt"]["system"],
                                     "USER_PROMPT": metadata["prompt"]["user"]})


class PipelineTests(unittest.TestCase):
    def test_import(self):
        subprocess.run([sys.executable, "-B", "-c",
                        "import sys; from scripts import evaluate_uit_vsfc_zero_shot; "
                        "assert not {'torch','transformers','bitsandbytes'} & set(sys.modules)"],
                       cwd=ROOT, check=True)

    def test_dry_cpu(self):
        import torch
        with patch.object(cli, "load_base", side_effect=AssertionError), \
                patch.object(cli, "execute", side_effect=AssertionError), \
                patch.object(torch.cuda, "_lazy_init", side_effect=AssertionError), \
                patch("builtins.print") as output:
            cli.main(["--dry-run"])
            report = json.loads(output.call_args.args[0])
        self.assertFalse(report["cuda_initialized"])
        self.assertEqual((report["samples"], report["batches"], report["last"]), (1583, 396, 3))
        self.assertEqual((report["real"], report["padded"], report["padding"]), (127560, 144278, 16718))

    def test_default_safe(self):
        with patch.object(cli, "preflight", return_value=(None, None, None, {})), \
                patch.object(cli, "execute", side_effect=AssertionError), patch("builtins.print"):
            cli.main([])

    def test_short_batch(self):
        samples = [dict(original_index=i, input_ids=[1]*(i+1), attention_mask=[1]*(i+1))
                   for i in range(7)]
        batches = list(cli.make_loader(samples, load_e0()))
        indices, inputs = batches[-1]
        self.assertEqual(indices, [4, 5, 6])
        self.assertEqual(set(inputs), {"input_ids", "attention_mask"})
        self.assertEqual(inputs["attention_mask"][0].tolist(), [0, 0, 1, 1, 1, 1, 1])

    def test_mock_storage_and_collision(self):
        cfg = load_e0()
        row = dict(original_index=0, completion="", predicted_id=-1, predicted_name="Không hợp lệ",
                   input_tokens=5, generated_tokens=1, stop="eos", batch_index=0,
                   batch_seconds=0.1, valid=False)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with start_run(cfg, root=root, group="smoke", run_id="mock") as run:
                cli.save_outputs(run, cfg, [row], {0: 0}, {}, official=False)
            self.assertEqual(read_json(run.results / "metadata.json")["group"], "smoke")
            self.assertFalse(read_json(run.results / "metrics.json")["official"])
            self.assertTrue((run.logs / "events.jsonl").is_file())
            for name in ("confusion_matrix.csv", "class_metrics.csv", "predictions.jsonl"):
                self.assertTrue((run.results / name).is_file())
            pred = read_json(run.results / "predictions.jsonl")
            self.assertEqual(pred["predicted_id"], -1)
            self.assertNotIn("prompt", pred)
            with self.assertRaises(FileExistsError):
                with start_run(cfg, root=root, group="smoke", run_id="mock"):
                    self.fail()

    def test_failed_run(self):
        cfg = load_e0()
        with TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                with start_run(cfg, root=Path(tmp), group="smoke") as run:
                    cli.save_outputs(run, cfg, [], {0: 1}, {}, official=True)
            self.assertEqual(read_json(run.results / "metadata.json")["status"], "failed")
            self.assertEqual(read_json(run.results / "metrics.json"), {})
