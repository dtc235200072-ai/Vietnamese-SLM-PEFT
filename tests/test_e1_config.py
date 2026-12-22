"""Kiểm thử hợp đồng E1 trên CPU, không mở dữ liệu hay snapshot mô hình."""

import ast
import hashlib
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.e0_config import load_e0
from src.e0_few_shot_config import load_few_shot
from src.e1_config import DEFAULT, ROOT, E1Config, load_e1

RESEARCH = "47e880d682b81b75986bc427db21110c99cfa0b023154be844ccdd19f201812d"


class ConfigTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "config.json"

    def reject(self, section, **changes):
        for key, value in changes.items():
            with self.subTest(section=section, key=key, value=value):
                raw = json.loads(DEFAULT.read_bytes())
                target = raw.get(section, raw["experiment"].get(section))
                self.assertIn(key, target)
                target[key] = value
                self.path.write_text(json.dumps(raw), encoding="utf-8")
                with self.assertRaises(ValueError):
                    E1Config.model_validate(json.loads(self.path.read_bytes()))
                with self.assertRaises(ValueError):
                    load_e1(self.path)

    def test_load(self):
        cfg = load_e1()
        self.assertEqual(cfg.to_dict(), json.loads(DEFAULT.read_bytes()))
        self.assertEqual(cfg.dataset.label_id_to_text, {0: "Tiêu cực", 1: "Trung tính", 2: "Tích cực"})
        self.assertEqual(cfg.model.model_revision, cfg.model.tokenizer_revision)
        self.assertEqual(cfg.experiment.training.split, "train")
        self.assertEqual(cfg.experiment.split, "validation")

    def test_missing(self):
        for section, field in (("training", "shuffle"), ("scheduler", "warmup_ratio"),
                               ("optimizer", "epsilon"), ("generation", "top_p")):
            with self.subTest(field=field):
                raw = json.loads(DEFAULT.read_bytes())
                del raw["experiment"][section][field]
                self.path.write_text(json.dumps(raw), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_e1(self.path)

    def test_extra_or_derived_override(self):
        for field in ("effective_batch_size", "warmup_steps", "total_optimizer_steps", "extra"):
            with self.subTest(field=field):
                raw = json.loads(DEFAULT.read_bytes())
                raw["experiment"][field] = 17
                self.path.write_text(json.dumps(raw), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_e1(self.path)

    def test_wrong_types(self):
        self.reject("experiment", seed="42", expected_samples=1583.0, batch_size=None)
        self.reject("optimizer", learning_rate="0.0001", max_grad_norm=1)
        self.reject("training", shuffle=1, class_weight=False)

    def test_boolean_instead_of_integer(self):
        self.reject("experiment", num_workers=False, demonstrations=False)
        self.reject("fallback", micro_batch_size=True)
        self.reject("generation", num_beams=True, num_return_sequences=True)
        self.reject("monitoring", log_every_steps=True)

    def test_duplicate_keys(self):
        raw = DEFAULT.read_text(encoding="utf-8").replace('"r": 8', '"r": 8, "r": 8')
        self.path.write_text(raw, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "trùng"):
            load_e1(self.path)

    def test_nonfinite(self):
        for token in ("NaN", "Infinity", "-Infinity", "1e999"):
            with self.subTest(token=token):
                self.path.write_text(DEFAULT.read_text(encoding="utf-8").replace("0.0001", token),
                                     encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_e1(self.path)

    def test_model_and_revision(self):
        self.reject("model", model_id="other", tokenizer_id="other", model_revision=None,
                    tokenizer_revision="0"*40, local_files_only=False, trust_remote_code=True,
                    chat_template_sha256="0"*64, pad_token_id=0)
        self.reject("model", model_revision="1"*40)

    def test_dataset(self):
        self.reject("dataset", dataset_revision="f"*40, schema_version=2, prompt_sha256="0"*64,
                    preprocessing_sha256="0"*64, processed_dir="data/other", label_field="topic")
        self.reject("experiment", dataset_fingerprint="0"*64, train_class_counts=[5325, 457, 5642],
                    split="test", expected_samples=1582)

    def test_labels(self):
        self.reject("dataset", primary_metric="accuracy",
                    label_id_to_text={"0": "Tích cực", "1": "Trung tính", "2": "Tiêu cực"})

    def test_quantization(self):
        self.reject("quantization", load_in_4bit=False, bnb_4bit_quant_type="fp4",
                    bnb_4bit_use_double_quant=False, bnb_4bit_compute_dtype="float16",
                    dtype="float32", cpu_offload=True, disk_offload=True, device="cuda:1")

    def test_targets_match_stage_13(self):
        path = ROOT / "scripts/smoke_qwen_qlora_training.py"
        nodes = ast.parse(path.read_text(encoding="utf-8")).body
        targets = next(ast.literal_eval(n.value) for n in nodes if isinstance(n, ast.Assign)
                       and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "TARGETS")
        lora = load_e1().experiment.lora
        self.assertEqual(tuple(lora.target_modules), targets)
        self.assertEqual((lora.expected_projections, lora.expected_tensors), (252, 504))
        self.assertEqual(lora.expected_trainable_parameters, 14966784)
        for bad in (targets[:-1], targets[::-1], (*targets[:-1], targets[0]), (*targets, "lm_head")):
            self.reject("lora", target_modules=bad)

    def test_lora(self):
        self.reject("lora", r=16, lora_alpha=32, lora_dropout=0.1, bias="all", init_lora_weights=False,
                    use_dora=True, use_rslora=True, expected_blocks=35, expected_trainable_parameters=0)

    def test_batches_and_fallback(self):
        self.reject("training", micro_batch_size=1, gradient_accumulation_steps=16)
        self.reject("fallback", micro_batch_size=2, gradient_accumulation_steps=8, activation="automatic")
        raw = json.loads(DEFAULT.read_bytes())
        raw["experiment"]["training"].update(micro_batch_size=1, gradient_accumulation_steps=16)
        self.path.write_text(json.dumps(raw), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_e1(self.path)

    def test_derived_plan(self):
        exp = load_e1().experiment
        plan = exp.plan
        self.assertEqual((plan.train_samples, plan.micro_batches_per_epoch), (11424, 5712))
        self.assertEqual((plan.optimizer_steps_per_epoch, plan.total_optimizer_steps), (714, 2142))
        self.assertEqual((plan.effective_batch_size, plan.warmup_steps), (16, 65))
        self.assertEqual(plan.candidate_steps, (714, 1428, 2142))
        self.assertEqual(plan.checkpoint_steps, tuple(i * 119 for i in range(1, 19)))
        self.assertEqual(exp.fallback.micro_batch_size * exp.fallback.gradient_accumulation_steps, 16)

    def test_epochs_and_sampler(self):
        self.reject("training", max_epochs=4, early_stopping=True, shuffle=False, sampler="random",
                    loop="trainer", split="validation", length_grouping=True, packing=True,
                    oversampling=True, undersampling=True, class_weight=[1, 2, 1])
        self.reject("experiment", seed=43, data_seed=43, drop_last=True, num_workers=2)

    def test_optimizer(self):
        self.reject("optimizer", name="Adam", learning_rate=2e-4, weight_decay=0.01,
                    beta1=0.8, beta2=0.99, epsilon=1e-7, foreach=True, max_grad_norm=2.0)
        self.reject("training", use_cache=True, gradient_checkpointing=False, use_reentrant=True)

    def test_scheduler(self):
        self.reject("scheduler", name="linear", restarts=True, min_lr=1e-6, num_cycles=1.0,
                    warmup_ratio=0.05, warmup_rounding="floor", step_after="micro_batch")

    def test_checkpoint(self):
        self.reject("checkpoint", interval_steps=100, keep_latest=1, save_at="micro_batch",
                    save_base_model=True, separate_epoch_adapters=False, resume="reuse_id")

    def test_monitoring(self):
        self.reject("monitoring", log_every_steps=10, summary_every_steps=50, min_ram_gib=5,
                    min_vram_mib=4096, dataloader_setup="included", measurements=[], timing=[])

    def test_padding(self):
        self.reject("experiment", padding_strategy="fixed", max_length=192,
                    train_padding_side="left", inference_padding_side="right", truncation=True)

    def test_completion_loss(self):
        self.reject("experiment", loss_policy="full", ignore_index=0)
        self.reject("training", normalization="divide_by_eight")
        self.reject("validation_loss", batch_size=4, reference_completion="persist",
                    reduction="batch_mean", frequency="every_step", use_cache=True)

    def test_generation(self):
        self.reject("generation", do_sample=True, max_new_tokens=32, repetition_penalty=1.0,
                    num_beams=2, temperature=0.7, eos_token_id=[151645], use_cache=False)
        self.reject("experiment", demonstrations=5, batch_size=2, shuffle=True, max_input_length=576,
                    parsing="partial", metrics="accuracy")
        self.reject("generation_evaluation", inputs="reference", merge_adapter=True,
                    prepare_for_kbit_training=True, base="training", when="during_training")

    def test_selection_and_comparison(self):
        self.reject("experiment", selection=load_e1().experiment.selection[::-1],
                    round_before_selection=True)
        self.reject("comparison", direct="e0_five_shot", bootstrap_seed=43,
                    paired_bootstrap_repetitions=100, mcnemar="approximate")

    def test_canonical_hash(self):
        raw = json.loads(DEFAULT.read_bytes())
        self.path.write_text(json.dumps(raw, sort_keys=True, ensure_ascii=True).replace("0.0001", "1e-4"),
                             encoding="utf-8")
        self.assertEqual(load_e1(self.path).research_hash(), RESEARCH)
        del raw["experiment"]["experiment_id"]
        for key in ("processed_dir", "metadata_path", "checksums_path"):
            del raw["dataset"][key]
        payload = json.dumps(raw, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
        self.assertEqual(hashlib.sha256(payload.encode("utf-8")).hexdigest(), RESEARCH)

    def test_operational_metadata(self):
        cfg = load_e1()
        moved = cfg.dataset.model_copy(update={"processed_dir": "elsewhere", "metadata_path": "m",
                                               "checksums_path": "c"})
        renamed = cfg.experiment.model_copy(update={"experiment_id": "another"})
        self.assertEqual(cfg.model_copy(update={"dataset": moved, "experiment": renamed}).research_hash(),
                         RESEARCH)
        for field in ("run_id", "timestamp", "hostname", "git", "resources", "parent_run_id"):
            with self.subTest(field=field):
                raw = cfg.to_dict()
                raw[field] = "external"
                self.path.write_text(json.dumps(raw), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_e1(self.path)

    def test_hash_tracks_research(self):
        # Mô phỏng thay đổi trong bộ nhớ để kiểm tra phạm vi băm ngoài kiểm định khi đọc.
        cfg = load_e1()
        exp = cfg.experiment
        for key, value in (("seed", 43), ("dataset_fingerprint", "a"*64),
                           ("training", exp.training.model_copy(update={"micro_batch_size": 1,
                                                                       "gradient_accumulation_steps": 16})),
                           ("selection", exp.selection[::-1]), ("parsing", "other")):
            changed = exp.model_copy(update={key: value})
            with self.subTest(key=key):
                self.assertNotEqual(cfg.model_copy(update={"experiment": changed}).research_hash(), RESEARCH)

    def test_e0_independence(self):
        zero, few = load_e0(), load_few_shot()
        with patch("src.e0_config.load_e0", side_effect=AssertionError):
            cfg = load_e1()
        self.assertEqual(cfg.dataset, zero.dataset)
        self.assertEqual(cfg.model, zero.model)
        self.assertEqual(cfg.experiment.quantization, zero.experiment.quantization)
        self.assertEqual(cfg.experiment.generation, zero.experiment.generation)
        self.assertEqual(zero.research_hash(), "a84d8f08b43187703b674e5fbf8d9baa5c72df143fb92f1e5d06629264081d7e")
        self.assertEqual(few.research_hash(), "90487333b4f5dd65e7556ed618020f0cb48db9944f3862d128f84dd43cf6db10")

    def test_light_import_and_load(self):
        subprocess.run([sys.executable, "-B", "-c",
                        "import sys; from src.e1_config import load_e1; load_e1(); "
                        "assert not {'torch','transformers','peft','bitsandbytes','tokenizers'} & set(sys.modules)"],
                       cwd=ROOT, check=True)


if __name__ == "__main__":
    unittest.main()
