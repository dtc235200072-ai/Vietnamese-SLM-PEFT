"""Kiểm thử E0 Few-shot ngoại tuyến, dùng dữ liệu giả cho mọi lần ghi run."""

from contextlib import redirect_stderr
from copy import deepcopy
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from scripts import evaluate_uit_vsfc_few_shot as cli
from src.data import few_shot as fs
from src.e0_config import ROOT, load_e0
from src.e0_few_shot_config import DEFAULT, ID, load_few_shot
from src.evaluation.generation import decode_batch, join_predictions
from src.utils.experiment import start_run

RESEARCH = "90487333b4f5dd65e7556ed618020f0cb48db9944f3862d128f84dd43cf6db10"


class ContractTests(unittest.TestCase):
    def test_locked_hashes(self):
        cfg = load_few_shot()
        self.assertEqual(cfg.to_dict(), json.loads(DEFAULT.read_bytes()))
        self.assertEqual(cfg.research_hash(), RESEARCH)
        self.assertEqual(load_e0().research_hash(),
                         "a84d8f08b43187703b674e5fbf8d9baa5c72df143fb92f1e5d06629264081d7e")
        self.assertNotEqual(cfg.research_hash(), load_e0().research_hash())
        self.assertEqual(fs.digest(cli.manifest_bytes(cfg)), cfg.experiment.manifest_sha256)

    def test_hash_tracks_research_inputs(self):
        cfg = load_few_shot()
        # Mô phỏng thay đổi trong bộ nhớ, giữ nguyên kiểm định khi đọc tệp.
        for field, value in (("batch_size", 2), ("manifest_sha256", "f"*64), ("few_shot_seed", 0),
                             ("presentation_order", [0, 0, 1, 2, 2]), ("metrics", "khác"),
                             ("conversation", "khác"), ("truncation", True)):
            changed = cfg.experiment.model_copy(update={field: value})
            with self.subTest(field=field):
                self.assertNotEqual(cfg.model_copy(update={"experiment": changed}).research_hash(), RESEARCH)

    def test_reject_config_drift(self):
        invalid = {
            "model": {"model_revision": "a"*40, "tokenizer_revision": "b"*40, "trust_remote_code": True},
            "dataset": {"dataset_id": "other", "processed_version": "v2", "prompt_sha256": "0"*64},
            "experiment": {"split": "test", "demonstrations": 4, "max_input_length": 512,
                           "adapter": "lora", "manifest_path": "other.json", "manifest_sha256": "0"*64,
                           "presentation_order": [2, 0, 1, 0, 2], "example_indices": [1, 2, 3, 4, 5],
                           "batch_size": 2, "few_shot_seed": 41, "seed": 1, "data_seed": 1,
                           "truncation": True, "shuffle": True, "drop_last": True, "padding_side": "right"},
            "generation": {"do_sample": True, "max_new_tokens": 15, "num_beams": True,
                           "repetition_penalty": 1.0, "eos_token_id": [151645]},
            "quantization": {"cpu_offload": True, "bnb_4bit_use_double_quant": False},
        }
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            for section, changes in invalid.items():
                for key, value in changes.items():
                    raw = json.loads(DEFAULT.read_bytes())
                    raw.get(section, raw["experiment"].get(section))[key] = value
                    path.write_text(json.dumps(raw), encoding="utf-8")
                    with self.subTest(section=section, key=key), self.assertRaises(ValueError):
                        load_few_shot(path)

    def test_bad_manifest_stops_before_tokenizer(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            cfg = load_few_shot()
            path = root / cfg.experiment.manifest_path
            path.parent.mkdir(parents=True)
            path.write_bytes(fs.MANIFEST.read_bytes() + b" ")
            with patch.object(cli, "ROOT", root), patch.object(fs, "MANIFEST", path), \
                    patch.object(cli.profile, "local_tokenizer", side_effect=AssertionError), \
                    self.assertRaisesRegex(ValueError, "SHA-256"):
                cli.preflight(cfg)

    def test_reject_overlap(self):
        context = fs.load_prompt_context()
        queries, _ = cli.profile.validation(context)
        bad = replace(context, audit_keys=frozenset([queries[0]["sentence_audit"]]))
        with self.assertRaisesRegex(ValueError, "Trùng"):
            cli.profile.validation(bad)


def samples(count):
    return [dict(original_index=i, input_ids=[8]*(i % 3 + 1), attention_mask=[1]*(i % 3 + 1),
                 sequence_length=i % 3 + 1) for i in range(count)]


class InputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok, _ = cli.profile.local_tokenizer()
        cls.cfg = load_few_shot()
        cls.context = replace(fs.load_prompt_context(), examples=tuple(f"Ví dụ {i}" for i in range(5)))

    def test_query_without_label(self):
        query = dict(original_index=23, sentence_model="Truy vấn giả lập.", sentiment=0)
        row = cli.encode_sample(self.tok, self.context, query, 576)
        query["sentiment"] = 2
        self.assertEqual(row, cli.encode_sample(self.tok, self.context, query, 576))
        self.assertEqual(set(row), {"original_index", "sequence_length", "input_ids", "attention_mask"})
        messages = self.context.messages(query["sentence_model"])
        self.assertEqual(len(messages), 12)
        self.assertEqual(messages[-1]["role"], "user")
        self.assertIn(query["sentence_model"], messages[-1]["content"])
        self.assertEqual(row["input_ids"][-5:], [151645, 198, 151644, 77091, 198])
        self.assertEqual(row["input_ids"].count(151645), 12)

    def test_long_input_fails_without_truncation(self):
        query = dict(original_index=17, sentence_model="Phản hồi dài. " * 200)
        with self.assertRaisesRegex(ValueError, "original_index=17.*576"):
            cli.encode_sample(self.tok, self.context, query, 576)

    def test_padding_and_final_batch(self):
        data = samples(7)
        original = deepcopy(data)
        batches = list(cli.e0.make_loader(data, self.cfg))
        self.assertEqual([indices for indices, _ in batches], [[0, 1, 2, 3], [4, 5, 6]])
        batch = batches[1][1]
        self.assertEqual(set(batch), {"input_ids", "attention_mask"})
        self.assertEqual(batch["input_ids"][-1].tolist(), [151643, 151643, 8])
        self.assertEqual(batch["attention_mask"][-1].tolist(), [0, 0, 1])
        self.assertEqual(original, data)

    def test_smoke_preserves_widest_batch(self):
        data = samples(12)
        for widest in ([8, 9, 10, 11], [4, 5, 6, 7], [0, 1, 2, 3]):
            plan = cli.smoke_plan(widest)
            loader, refs = cli.select_loader(data, dict.fromkeys(range(12), 0), self.cfg, plan)
            batches = [indices for indices, _ in loader]
            self.assertIn(widest, batches)
            self.assertEqual(set(refs), set(range(7)).union(widest))
            self.assertEqual(sum(map(len, batches)), len(refs))
            if not plan["overlap"]:
                self.assertEqual(batches, [[0, 1, 2, 3], [4, 5, 6], widest])

    def test_mock_completion_after_full_prompt(self):
        data = [cli.encode_sample(self.tok, self.context, dict(original_index=i,
                sentence_model="Nội dung. "*(i+1)), 576) for i in range(4)]
        indices, batch = next(iter(cli.e0.make_loader(data, self.cfg)))
        suffixes = [self.tok.encode(text, add_special_tokens=False) + [eos] for text, eos in
                    (("Trung tính", 151645), ("", 151645), ("Tích cực vì tốt", 151643), ("Tiêu cực", 151643))]
        width = max(map(len, suffixes))
        suffix = torch.tensor([s + [151643]*(width-len(s)) for s in suffixes])
        output = torch.cat([batch["input_ids"], suffix], dim=1)
        rows = decode_batch(self.tok, batch, output, indices, self.cfg, 0, 0.1)
        self.assertEqual([r["predicted_id"] for r in rows], [1, -1, -1, 0])
        self.assertEqual([r["generated_tokens"] for r in rows], list(map(len, suffixes)))
        _, metrics = join_predictions(rows, dict(enumerate([1, 0, 2, 0])), self.cfg, official=False)
        self.assertEqual(metrics["invalid_rate"], 0.5)
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["confusion_matrix"], [[1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 0, 1]])
        empty = decode_batch(self.tok, batch, batch["input_ids"], indices, self.cfg, 0, 0.1)
        self.assertTrue(all(r["stop"] == "empty" and r["predicted_id"] == -1 for r in empty))

    def test_generate_receives_only_model_inputs_and_locked_options(self):
        options = self.cfg.experiment.generation.model_dump(mode="json")
        label = self.tok.encode("Tích cực", add_special_tokens=False) + [151645]
        indices, batch = next(iter(cli.e0.make_loader(samples(3), self.cfg)))
        # Chặn chuyển thiết bị, chỉ chạy phép ghép tensor CPU thay cho mô hình.
        def generate(*, input_ids, attention_mask, **kwargs):
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertEqual(kwargs, options)
            self.assertTrue(torch.equal(attention_mask, batch["attention_mask"]))
            return torch.cat([input_ids, torch.tensor([label] * len(indices))], dim=1)

        model = SimpleNamespace(generation_config=SimpleNamespace(**options), generate=generate,
                                _prepare_generation_config=lambda _, **kw: (SimpleNamespace(**kw), {}))
        with patch.object(torch.Tensor, "to", lambda tensor, device: tensor), \
                patch.object(torch.cuda, "synchronize"):
            rows, _ = cli.e0.predict(model, self.tok, [(indices, batch)], self.cfg)
        self.assertEqual([r["predicted_id"] for r in rows], [2, 2, 2])


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_few_shot()
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.folder = self.root / "results" / ID
        self.manifest = fs.MANIFEST.read_bytes()

    def simulate(self, smoke, *, fail=False):
        data = samples(1583)
        refs = {i: i % 3 for i in range(len(data))}
        audit = dict(smoke_plan=cli.smoke_plan([1064, 1065, 1066, 1067]))

        def predict(model, tokenizer, loader, config):
            rows = []
            for n, (indices, batch) in enumerate(loader):
                self.assertEqual(set(batch), {"input_ids", "attention_mask"})
                for i in indices:
                    rows.append(dict(original_index=i, predicted_id=-1, predicted_name="Không hợp lệ",
                                     completion="", input_tokens=data[i]["sequence_length"],
                                     generated_tokens=1, stop="eos", valid=False, batch_index=n,
                                     batch_seconds=0.1))
            return rows, 1.0

        with patch.object(cli, "preflight", return_value=(data, refs, None, audit)), \
                patch("src.utils.reproducibility.seed_everything"), patch("torch.cuda") as cuda, \
                patch.object(cli.e0, "load_base") as load, \
                patch.object(cli.e0, "predict", side_effect=MemoryError if fail else predict) as generate:
            cuda.get_device_name.return_value = "GPU giả lập"
            cuda.get_device_capability.return_value = (8, 9)
            cuda.memory_allocated.return_value = cuda.memory_reserved.return_value = 1
            cuda.max_memory_allocated.return_value = cuda.max_memory_reserved.return_value = 2
            try:
                return cli.execute(self.cfg, smoke=smoke, root=self.root)
            finally:
                load.assert_called_once()
                generate.assert_called_once()

    def test_runs_are_isolated(self):
        first = self.simulate(True)
        snapshot = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        with self.assertRaises(FileExistsError):
            with start_run(self.cfg, root=self.root, run_id=first):
                self.fail()
        second = self.simulate(False)
        self.assertNotEqual(first, second)
        self.assertEqual(snapshot, {p: p.read_bytes() for p in snapshot})
        for run_id, group, count in ((first, "smoke", 11), (second, "E0", 1583)):
            folder = self.folder / run_id
            meta = cli.read_json(folder / "metadata.json")
            self.assertEqual((meta["group"], meta["status"], meta["config_sha256"]),
                             (group, "completed", RESEARCH))
            self.assertEqual(cli.read_json(folder / "config.json"), self.cfg.to_dict())
            self.assertEqual((folder / "few_shot_manifest.json").read_bytes(), self.manifest)
            scores = cli.read_json(folder / "metrics.json")
            self.assertEqual((scores["official"], scores["total"]), (group == "E0", count))
            self.assertEqual(cli.read_json(folder / "resources.json")["rates"]["samples_per_second"], count)
            self.assertTrue((self.root / "logs" / ID / run_id / "events.jsonl").is_file())
            for name in ("class_metrics.csv", "confusion_matrix.csv", "predictions.jsonl"):
                self.assertTrue((folder / name).is_file())
            rows = (folder / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(rows), count)
            self.assertTrue(all(not {"prompt", "sentence", "input_ids"} & json.loads(r).keys() for r in rows))
        self.assertEqual(fs.MANIFEST.read_bytes(), self.manifest)

    def test_failure_no_retry(self):
        with self.assertRaises(MemoryError):
            self.simulate(False, fail=True)
        run, = self.folder.iterdir()
        meta = cli.read_json(run / "metadata.json")
        self.assertEqual((meta["status"], meta["error"]["type"]), ("failed", "MemoryError"))
        self.assertEqual(cli.read_json(run / "metrics.json"), {})
        self.assertFalse((run / "predictions.jsonl").exists())


class SafetyTests(unittest.TestCase):
    def test_lightweight_import(self):
        subprocess.run([sys.executable, "-B", "-c",
                        "import sys; from scripts import evaluate_uit_vsfc_few_shot; "
                        "assert not {'torch', 'transformers', 'bitsandbytes'} & set(sys.modules)"],
                       cwd=ROOT, check=True)

    def test_cli_default_and_conflicts(self):
        with patch.object(cli, "execute", side_effect=AssertionError), \
                patch.object(cli, "preflight", return_value=(None, None, None, {})) as check, \
                patch("builtins.print"), redirect_stderr(StringIO()):
            cli.main([])
            check.assert_called_once()
            for args in (["--dry-run", "--run"], ["--smoke-test", "--run"], ["--split", "test"], ["--r"]):
                with self.assertRaises(SystemExit) as error:
                    cli.main(args)
                self.assertEqual(error.exception.code, 2)

    def test_full_dry_run(self):
        paths = [fs.MANIFEST, fs.DATA / fs.TRAIN, fs.DATA / "text/validation.parquet",
                 fs.DATA / "qwen2_5_3b_instruct/validation.parquet"]
        before = [fs.digest(p.read_bytes()) for p in paths]
        with patch.object(cli.e0, "load_base", side_effect=AssertionError), \
                patch.object(cli, "execute", side_effect=AssertionError), \
                patch("src.utils.experiment.start_run", side_effect=AssertionError), \
                patch.object(torch.cuda, "_lazy_init", side_effect=AssertionError), \
                patch("builtins.print") as output:
            cli.main(["--dry-run"])
        report = json.loads(output.call_args.args[0])
        self.assertFalse(report["cuda_initialized"])
        self.assertEqual(report["research_sha256"], RESEARCH)
        self.assertEqual(report["widest"], dict(batch_index=266, indices=[1064, 1065, 1066, 1067],
                                                width=553, slots=2212, real=1746, padding=466))
        self.assertEqual(report["unique"], 1583)
        self.assertEqual(report["token_sha256"], "f06d220868bc1adb4a48620ca97f05af8bac3bf577993c2f53dda9b166b58830")
        self.assertEqual(before, [fs.digest(p.read_bytes()) for p in paths])


if __name__ == "__main__":
    unittest.main()
