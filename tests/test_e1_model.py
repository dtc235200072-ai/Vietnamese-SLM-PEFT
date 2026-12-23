"""Kiểm thử E1 ngoại tuyến trên CPU, không mở dữ liệu hoặc trọng số mô hình nền."""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from torch import nn

from src.e1_config import ROOT, TARGETS, load_e1
from src.models import qwen_qlora as q

HASH = "47e880d682b81b75986bc427db21110c99cfa0b023154be844ccdd19f201812d"
ENV = dict(HF_HUB_OFFLINE="1", HF_DEACTIVATE_ASYNC_LOAD="1", USE_HUB_KERNELS="0")
DIMS = {"q_proj": (2048, 2048), "k_proj": (2048, 256), "v_proj": (2048, 256),
        "o_proj": (2048, 2048), "gate_proj": (2048, 11008), "up_proj": (2048, 11008),
        "down_proj": (11008, 2048)}


def setUpModule():
    unittest.enterModuleContext(patch.dict(os.environ, ENV))
    unittest.enterModuleContext(patch.object(torch.cuda, "is_available", return_value=False))
    unittest.enterModuleContext(patch.object(torch.cuda, "_lazy_init", side_effect=AssertionError("CUDA")))


def tearDownModule():
    if torch.cuda.is_initialized():
        raise AssertionError("Đã khởi tạo CUDA.")


class TinyLM(nn.Module):
    """Mô hình CPU không dùng kiến trúc hoặc trọng số Qwen."""

    def __init__(self, cfg):
        super().__init__()
        from transformers import PreTrainedConfig, GenerationConfig
        self.config = PreTrainedConfig()
        self.generation_config = GenerationConfig()
        self.name_or_path = cfg.model.model_id
        self.is_activation_checkpointing = False
        self.device = torch.device("cpu")
        self.q_proj = nn.Linear(4, 5, bias=False)
        self.q_proj.compute_dtype = torch.bfloat16

    def prepare_inputs_for_generation(self, *args, **kwargs):
        raise AssertionError("Không gọi generation.")


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_e1()
        self.cache = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.folder = (self.cache / "models--Qwen--Qwen2.5-3B-Instruct" / "snapshots"
                       / "aa8e72537993ba99e69dfaafa59ed015b17504d1")

    def snapshot(self):
        self.folder.mkdir(parents=True)
        arch = dict(model_type="qwen2", architectures=["Qwen2ForCausalLM"],
                    num_hidden_layers=36, tie_word_embeddings=True)
        (self.folder / "config.json").write_text(json.dumps(arch))
        (self.folder / "generation_config.json").write_text("{}")
        shards = {str(i): f"model-{i:05d}-of-00002.safetensors" for i in (1, 2)}
        for name in shards.values():
            (self.folder / name).touch()
        (self.folder / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=shards)))

    def test_import_is_inert(self):
        code = """
import os, sys
before = dict(os.environ)
def guard(event, args):
    if event in ('socket.connect', 'os.mkdir') or (event == 'open' and
            str(args[0]).endswith(('.json', '.safetensors', '.parquet'))):
        raise AssertionError(event)
sys.addaudithook(guard)
from src.models import qwen_qlora
assert not {'torch','transformers','peft','bitsandbytes','tokenizers'} & set(sys.modules)
assert before == dict(os.environ)
"""
        subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, check=True)

    def test_quantization(self):
        quant = q.build_quantization_config(self.cfg)
        self.assertTrue(quant.load_in_4bit and quant.bnb_4bit_use_double_quant)
        self.assertFalse(quant.load_in_8bit or quant.llm_int8_enable_fp32_cpu_offload)
        self.assertEqual(quant.bnb_4bit_quant_type, "nf4")
        self.assertEqual(quant.bnb_4bit_compute_dtype, torch.bfloat16)
        self.assertEqual(quant.bnb_4bit_quant_storage, torch.uint8)

    def test_lora(self):
        spec = q.build_lora_config(self.cfg)
        self.assertEqual((spec.r, spec.lora_alpha, spec.lora_dropout), (8, 16, 0.05))
        self.assertEqual((spec.task_type, spec.bias, spec.init_lora_weights), ("CAUSAL_LM", "none", True))
        self.assertFalse(spec.use_rslora or spec.use_dora or spec.inference_mode)
        self.assertEqual(spec.target_modules, set(TARGETS))
        self.assertEqual(tuple(self.cfg.experiment.lora.target_modules), tuple(DIMS))

    def test_loader_arguments(self):
        self.snapshot()
        with patch.object(q, "_check_runtime"), patch("transformers.AutoModelForCausalLM.from_pretrained") as load:
            q._load_base(self.cfg, self.cache)
        load.assert_called_once()
        self.assertEqual(load.call_args.args, ("Qwen/Qwen2.5-3B-Instruct",))
        kwargs = load.call_args.kwargs
        self.assertEqual(kwargs["revision"], self.folder.name)
        self.assertEqual(kwargs["cache_dir"], str(self.cache))
        self.assertEqual(kwargs["device_map"], {"": 0})
        self.assertEqual(kwargs["dtype"], torch.bfloat16)
        self.assertTrue(kwargs["local_files_only"] and kwargs["use_safetensors"])
        self.assertFalse(kwargs["trust_remote_code"] or kwargs["use_kernels"] or kwargs["disable_mmap"])
        self.assertNotIn("offload_folder", kwargs)

    def test_missing_snapshot(self):
        with self.assertRaisesRegex(FileNotFoundError, "snapshot"):
            q.load_model(self.cfg, "training", cache=self.cache)

    def test_other_revision(self):
        self.folder = self.folder.with_name("0" * 40)
        self.snapshot()
        with self.assertRaisesRegex(FileNotFoundError, "revision"):
            q.check_snapshot(self.cfg, self.cache)

    def test_missing_shard(self):
        self.snapshot()
        (self.folder / "model-00001-of-00002.safetensors").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "00001"):
            q.check_snapshot(self.cfg, self.cache)

    def test_offline_environment(self):
        self.snapshot()
        for name in ENV:
            with self.subTest(name=name), patch.dict(os.environ, {name: ""}), self.assertRaisesRegex(RuntimeError, name):
                q._load_base(self.cfg, self.cache)

    def test_config_hash_and_no_outputs(self):
        from src.e0_config import load_e0
        from src.e0_few_shot_config import load_few_shot

        before = self.cfg.to_dict()
        old = load_e0().research_hash(), load_few_shot().research_hash()
        q.build_lora_config(self.cfg).target_modules.clear()
        q.build_quantization_config(self.cfg)
        self.assertEqual(self.cfg.to_dict(), before)
        self.assertEqual(self.cfg.research_hash(), HASH)
        self.assertEqual(old, (load_e0().research_hash(), load_few_shot().research_hash()))
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_config_drift(self):
        for key, bad in (("trust_remote_code", True), ("local_files_only", False), ("model_revision", "a"*40)):
            changed = self.cfg.model.model_copy(update={key: bad})
            with self.subTest(key=key), self.assertRaises(ValueError):
                q.load_model(self.cfg.model_copy(update={"model": changed}), "training", cache=self.cache)
        self.cfg.experiment.lora.target_modules.append("lm_head")
        with self.assertRaises(ValueError):
            q.build_lora_config(self.cfg)

    def test_no_cuda(self):
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            q._check_runtime(self.cfg)

    def test_no_bf16(self):
        with patch("torch.cuda") as gpu, self.assertRaisesRegex(RuntimeError, "BF16"):
            gpu.current_device.return_value = 0
            gpu.is_bf16_supported.return_value = False
            q._check_runtime(self.cfg)

    def test_memory_limits(self):
        with patch("torch.cuda") as gpu, patch("psutil.virtual_memory") as ram:
            gpu.current_device.return_value = 0
            for host, free, label in ((5, 4608, "RAM"), (6, 4607, "VRAM"), (6, 4608, None)):
                ram.return_value.available = host * 2**30
                gpu.mem_get_info.return_value = free * 2**20, 6144 * 2**20
                if label:
                    with self.assertRaisesRegex(RuntimeError, label):
                        q._check_runtime(self.cfg)
                else:
                    q._check_runtime(self.cfg)

    def test_oom_no_retry(self):
        with patch.object(q, "_load_base", side_effect=torch.cuda.OutOfMemoryError) as load:
            with self.assertRaisesRegex(torch.cuda.OutOfMemoryError, "OOM.*NF4"):
                q.load_model(self.cfg, "training")
        load.assert_called_once()

    def test_mode_contract(self):
        with patch.object(q, "_load_base") as load:
            for mode, path in (("unknown", None), ("training", self.cache), ("resume", None), ("inference", None)):
                with self.assertRaises(ValueError):
                    q.load_model(self.cfg, mode, adapter_dir=path)
        load.assert_not_called()

    def test_device_and_offload(self):
        for device in ("cpu", "meta"):
            with self.assertRaisesRegex(ValueError, device):
                q._check_device(nn.Linear(1, 1, device=device), "cuda:0")
        m = nn.Module()
        for target in ("cpu", "disk", 1):
            m.hf_device_map = {"": target}
            with self.assertRaisesRegex(ValueError, "offload"):
                q._check_device(m, "cuda:0")
        del m.hf_device_map
        m._hf_hook = NS(hooks=[NS(offload=True)])
        with self.assertRaisesRegex(ValueError, "offload"):
            q._check_device(m, "cuda:0")

    def test_prepare_kbit(self):
        base = TinyLM(self.cfg).bfloat16()
        base.is_loaded_in_4bit = True
        base.packed = nn.Parameter(torch.zeros(2, dtype=torch.uint8), requires_grad=False)

        def enable(activation_checkpointing_kwargs):
            self.assertEqual(activation_checkpointing_kwargs, {"use_reentrant": False})
            base.is_activation_checkpointing = True

        base.activation_checkpointing_enable = enable
        changes = q.prepare_training(base, self.cfg)
        self.assertEqual(changes, {"q_proj.weight": ("torch.bfloat16", "torch.float32")})
        self.assertEqual(base.packed.dtype, torch.uint8)
        self.assertFalse(base.config.use_cache or any(p.requires_grad for p in base.parameters()))

    def test_mode_dispatch(self):
        for mode in ("training", "resume", "inference"):
            base = object()
            with self.subTest(mode=mode), patch.object(q, "_load_base", return_value=base) as load, \
                    patch.object(q, "validate_base"), patch.object(q, "_read_adapter") as read, \
                    patch.object(q, "prepare_training") as prepare, patch.object(q, "_attach") as attach, \
                    patch.object(q, "validate_adapter") as validate:
                path = None if mode == "training" else self.cache
                result = q.load_model(self.cfg, mode, adapter_dir=path)
                load.assert_called_once()
                self.assertEqual(prepare.call_count, int(mode != "inference"))
                self.assertEqual(read.call_count, int(mode != "training"))
                self.assertIs(attach.call_args.args[0], base)
                self.assertEqual(attach.call_args.args[2], mode)
                self.assertIs(result.model, attach.return_value)
                self.assertIs(result.stats, validate.return_value)


class AdapterTests(unittest.TestCase):
    """Chỉ dùng ma trận giả lập trong thư mục tạm."""

    def setUp(self):
        from peft import get_peft_model_state_dict
        from safetensors.torch import save_file

        self.cfg = load_e1()
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.base = TinyLM(self.cfg)
        self.projections = {"q_proj": self.base.q_proj}
        self.model = q._attach(self.base, self.cfg, "training", None)
        self.model.peft_config["default"].save_pretrained(self.folder)
        self.raw = json.loads((self.folder / "adapter_config.json").read_bytes())
        self.state = get_peft_model_state_dict(self.model, save_embedding_layers=False)
        self.path = self.folder / "adapter_model.safetensors"
        self.save = save_file

    def read(self):
        return q._read_adapter(self.folder, self.cfg, self.projections, {})

    def test_real_peft_cpu(self):
        a, b = self.base.q_proj.lora_A.default.weight, self.base.q_proj.lora_B.default.weight
        self.assertTrue(self.model.training and a.requires_grad and b.requires_grad)
        self.assertFalse(self.base.q_proj.base_layer.weight.requires_grad)
        self.assertEqual((a.dtype, b.dtype), (torch.float32, torch.float32))
        self.assertTrue(0 < a.abs().max() <= 0.5)
        self.assertEqual(b.count_nonzero(), 0)
        self.assertEqual(a.numel() + b.numel(), 8 * (4+5))

    def test_roundtrip_resume_and_inference(self):
        from peft import get_peft_model_state_dict

        # Giá trị không biểu diễn chính xác bằng BF16, không cập nhật bằng gradient.
        self.state["base_model.model.q_proj.lora_B.weight"] = torch.full((5, 8), 0.1234567)
        self.save(self.state, self.path)
        for mode in ("resume", "inference"):
            base = TinyLM(self.cfg)
            model = q._attach(base, self.cfg, mode, self.read())
            actual = get_peft_model_state_dict(model, save_embedding_layers=False)
            self.assertEqual(set(actual), set(self.state))
            for name, tensor in actual.items():
                self.assertEqual(tensor.dtype, torch.float32)
                self.assertTrue(torch.equal(tensor, self.state[name]))
            self.assertEqual(model.training, mode == "resume")
            self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad),
                             72 if mode == "resume" else 0)
            self.assertFalse(base.q_proj.merged)
            if mode == "inference":
                self.assertTrue(model.config.use_cache and model.generation_config.use_cache)

    def test_duplicate_adapter(self):
        with self.assertRaisesRegex(ValueError, "trùng"):
            q._attach(self.base, self.cfg, "training", None)

    def test_incompatible_metadata(self):
        for key, bad in dict(base_model_name_or_path="other", revision="0"*40, peft_type="ADALORA",
                             task_type="SEQ_CLS", r=4, lora_alpha=8, lora_dropout=0, bias="all",
                             target_modules=[*TARGETS, "lm_head"], use_dora=True, use_rslora=True,
                             rank_pattern={"k_proj": 4}, modules_to_save=["lm_head"],
                             init_lora_weights=1, lora_bias=True, use_qalora=True).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                q._check_metadata({**self.raw, key: bad}, self.cfg, {})
        del self.raw["bias"]
        with self.assertRaisesRegex(ValueError, "bias"):
            q._check_metadata(self.raw, self.cfg, {})

    def test_revision_and_metadata(self):
        raw = dict(self.raw, revision=None, inference_mode=True)
        with self.assertRaisesRegex(ValueError, "revision"):
            q._check_metadata(raw, self.cfg, {})
        metadata = dict(model_id=self.cfg.model.model_id, model_revision=self.cfg.model.model_revision,
                        research_hash=HASH)
        q._check_metadata(raw, self.cfg, metadata)
        for key in metadata:
            with self.subTest(key=key), self.assertRaises(ValueError):
                q._check_metadata(self.raw, self.cfg, dict(metadata, **{key: "wrong"}))

    def test_missing_file(self):
        with self.assertRaisesRegex(FileNotFoundError, "safetensors"):
            self.read()

    def test_missing_or_extra_weight(self):
        a, b = self.state.items()
        for state in (dict([a]), dict([b]), {**self.state, "lm_head.weight": torch.ones(1)}):
            self.save(state, self.path)
            with self.assertRaisesRegex(ValueError, "trọng số adapter"):
                self.read()

    def test_invalid_weights(self):
        key = next(iter(self.state))
        for value in (torch.ones(2), self.state[key].half(), torch.full_like(self.state[key], float("nan"))):
            self.save({**self.state, key: value}, self.path)
            with self.assertRaises(ValueError):
                self.read()


class FakeLinear4bit(nn.Module):
    """Đánh dấu projection đóng gói trong mô hình giả."""


def fake_matrix(shape, value=0.0, dtype=torch.float32, trainable=False):
    """Dùng expand cho kiểm thử kích thước, không cấp phát ma trận nền."""
    layer = FakeLinear4bit() if dtype == torch.uint8 else nn.Module()
    values = torch.tensor(value, dtype=dtype).expand(shape)
    layer.weight = nn.Parameter(values, requires_grad=trainable)
    layer.bias = None
    return layer


def fake_base(dtype=torch.float32):
    base = type("Qwen2ForCausalLM", (nn.Module,), {})()
    base.model = nn.Module()
    base.model.layers = nn.ModuleList()
    base.embed = fake_matrix((151936, 2048), dtype=dtype)
    base.lm_head = base.embed
    base.get_input_embeddings = lambda: base.embed
    base.get_output_embeddings = lambda: base.lm_head
    base.norm = fake_matrix((2048,), dtype=dtype)
    base.config = NS(use_cache=False, hidden_size=2048, intermediate_size=11008,
                     num_attention_heads=16, num_key_value_heads=2)
    base.is_activation_checkpointing = True
    gpu = NS(device="cuda:0")
    for _ in range(36):
        block = nn.Module()
        block.self_attn, block.mlp = nn.Module(), nn.Module()
        block.norms = fake_matrix((2, 2048), dtype=dtype)
        base.model.layers.append(block)
        for key, (inputs, outputs) in DIMS.items():
            projection = fake_matrix((inputs*outputs//2, 1), dtype=torch.uint8)
            projection.in_features, projection.out_features = inputs, outputs
            projection.compute_dtype = torch.bfloat16
            projection.weight.quant_state = NS(
                quant_type="nf4", nested=True, shape=(outputs, inputs), absmax=gpu,
                code=gpu, offset=gpu, state2=NS(absmax=gpu, code=gpu))
            if key in ("q_proj", "k_proj", "v_proj"):
                projection.bias = nn.Parameter(torch.zeros(outputs, dtype=dtype), requires_grad=False)
            group = block.self_attn if key in ("q_proj", "k_proj", "v_proj", "o_proj") else block.mlp
            setattr(group, key, projection)
    return base


class FakeAdapter(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.base_layer = layer
        self.lora_A = nn.ModuleDict({"default": fake_matrix((8, layer.in_features), 0.001, trainable=True)})
        self.lora_B = nn.ModuleDict({"default": fake_matrix((layer.out_features, 8), trainable=True)})
        self.r, self.lora_alpha, self.scaling = dict(default=8), dict(default=16), dict(default=2)
        self.lora_dropout = dict(default=NS(p=0.05))
        self.use_dora, self.use_rslora = dict(default=False), dict(default=False)
        self.active_adapters = ["default"]
        self.merged = self.disable_adapters = False

    def get_base_layer(self):
        return self.base_layer


class ArchitectureTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_e1()
        self.base = fake_base()
        self.first = self.base.model.layers[0].self_attn
        self.projections = q._projections(self.base, self.cfg)

    def wrap(self):
        for path, projection in self.projections.items():
            self.base.set_submodule(path, FakeAdapter(projection))
        self.base.get_base_model = lambda: self.base
        self.base.peft_config = {"default": object()}
        self.base.active_adapters = ["default"]
        self.enterContext(patch.object(q, "_check_device"))

    def test_blocks_and_formula(self):
        self.assertEqual(len(self.projections), 252)
        self.assertEqual(q.lora_parameter_count(self.projections, 8), 14966784)
        self.assertEqual(q.lora_parameter_count(self.projections, 1), 36 * sum(i+o for i, o in DIMS.values()))
        logical, elements = q._base_counts(self.base, self.projections)
        self.assertEqual(logical, 3085938688)
        self.assertEqual(logical-elements, 36 * sum(i*o//2 for i, o in DIMS.values()))

    def test_missing_block(self):
        del self.base.model.layers[-1]
        with self.assertRaisesRegex(ValueError, "block"):
            q._projections(self.base, self.cfg)

    def test_swapped_projections(self):
        self.first.k_proj, self.first.q_proj = self.first.q_proj, self.first.k_proj
        projections = q._projections(self.base, self.cfg)
        self.assertEqual(q.lora_parameter_count(projections, 8), 14966784)
        with self.assertRaisesRegex(ValueError, "kích thước"):
            q._check_dimensions(self.base, projections)

    def test_missing_target(self):
        del self.first.k_proj
        with self.assertRaisesRegex(ValueError, "thiếu.*k_proj"):
            q._projections(self.base, self.cfg)

    def test_extra_target(self):
        self.base.lm_head.up_proj = nn.Identity()
        with self.assertRaisesRegex(ValueError, "thừa.*up_proj"):
            q._projections(self.base, self.cfg)

    def test_quantization_state(self):
        layer = self.first.q_proj
        q._check_nf4(self.projections, self.cfg)
        for obj, key, bad in ((layer, "compute_dtype", torch.float16),
                              (layer.weight.quant_state, "nested", False),
                              (layer.weight.quant_state, "quant_type", "fp4"),
                              (layer.weight.quant_state, "shape", (1, 2)),
                              (layer.weight, "quant_state", None)):
            with self.subTest(key=key), patch.object(obj, key, bad), self.assertRaisesRegex(ValueError, "NF4"):
                q._check_nf4(self.projections, self.cfg)

    def test_base_contract(self):
        base = fake_base(torch.bfloat16)
        base.config.model_type = "qwen2"
        base.config.num_hidden_layers = 36
        base.config.quantization_config = q.build_quantization_config(self.cfg)
        base.name_or_path = self.cfg.model.model_id
        base.is_loaded_in_4bit = True
        bnb = NS(nn=NS(Linear4bit=FakeLinear4bit))
        with patch.dict(sys.modules, {"bitsandbytes": bnb}), patch.object(q, "_check_device"):
            self.assertEqual(len(q.validate_base(base, self.cfg)), 252)
            for obj, key, bad in ((base, "is_loaded_in_4bit", False), (base, "name_or_path", "other"),
                                  (base.config, "model_type", "other"),
                                  (base.config.quantization_config, "bnb_4bit_quant_type", "fp4")):
                with self.subTest(key=key), patch.object(obj, key, bad), self.assertRaises(ValueError):
                    q.validate_base(base, self.cfg)

    def test_shared_weights(self):
        self.base.lm_head = fake_matrix((151936, 2048))
        with self.assertRaisesRegex(ValueError, "dùng chung"):
            q._check_base_dtype(self.base, self.projections, "float32")

    def test_stats(self):
        self.wrap()
        stats = q.validate_adapter(self.base, self.cfg, "training")
        self.assertEqual(stats.blocks, 36)
        self.assertEqual(stats.projections, dict.fromkeys(DIMS, 36))
        self.assertEqual((stats.tensors_a, stats.tensors_b), (252, 252))
        self.assertEqual(stats.total_logical, 3100905472)
        self.assertEqual(stats.trainable, 14966784)
        self.assertEqual(stats.theoretical_lora, stats.actual_lora)
        self.assertAlmostEqual(stats.trainable_percent, 0.482659, places=6)

    def test_unfrozen_base(self):
        self.wrap()
        self.base.embed.weight.requires_grad_(True)
        with self.assertRaisesRegex(ValueError, "đóng băng"):
            q.validate_adapter(self.base, self.cfg, "training")

    def test_inference_stats(self):
        self.base = fake_base(torch.bfloat16)
        self.projections = q._projections(self.base, self.cfg)
        self.wrap()
        self.base.requires_grad_(False).eval()
        self.base.is_activation_checkpointing = False
        self.base.config.use_cache = True
        self.base.generation_config = NS(use_cache=True)
        stats = q.validate_adapter(self.base, self.cfg, "inference")
        self.assertEqual((stats.trainable, stats.trainable_percent), (0, 0))
        self.assertEqual(stats.actual_lora, 14966784)
        self.base.lm_head.weight.requires_grad_(True)
        with self.assertRaisesRegex(ValueError, "requires_grad"):
            q.validate_adapter(self.base, self.cfg, "inference")

    def test_frozen_adapter(self):
        self.wrap()
        self.first.q_proj.lora_A.default.weight.requires_grad_(False)
        with self.assertRaisesRegex(ValueError, "requires_grad"):
            q.validate_adapter(self.base, self.cfg, "resume")

    def test_bad_dtype(self):
        self.wrap()
        self.first.q_proj.lora_A.default.half()
        with self.assertRaisesRegex(ValueError, "dtype adapter"):
            q.validate_adapter(self.base, self.cfg, "training")

    def test_initialization_and_resume(self):
        self.wrap()
        self.first.q_proj.lora_B.default = fake_matrix((2048, 8), 0.05, trainable=True)
        with self.assertRaisesRegex(ValueError, "lora_B"):
            q.validate_adapter(self.base, self.cfg, "training")
        self.assertEqual(q.validate_adapter(self.base, self.cfg, "resume").trainable, 14966784)

    def test_invalid_a(self):
        self.wrap()
        for value in (0, 2, float("inf")):
            self.first.q_proj.lora_A.default = fake_matrix((8, 2048), value, trainable=True)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "lora_A"):
                q.validate_adapter(self.base, self.cfg, "training")

    def test_merged_or_extra_adapter(self):
        self.wrap()
        self.first.q_proj.merged = True
        with self.assertRaisesRegex(ValueError, "merge"):
            q.validate_adapter(self.base, self.cfg, "resume")
        self.base.active_adapters.append("other")
        with self.assertRaisesRegex(ValueError, "đúng một"):
            q.validate_adapter(self.base, self.cfg, "resume")


if __name__ == "__main__":
    unittest.main()
