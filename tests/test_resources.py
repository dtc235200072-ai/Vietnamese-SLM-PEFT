"""Kiểm tra bộ đo trên CPU và giả lập các lời gọi CUDA."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from src.utils.resources import (
    adapter_sizes, count_parameters, measure_phase, memory_snapshot, size_bytes,
    throughput, to_gib, to_mib,
)


class ResourceTests(unittest.TestCase):
    """Không sử dụng thiết bị GPU hoặc thay đổi bộ sinh ngẫu nhiên của ca khác."""

    def setUp(self) -> None:
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.assertFalse(torch.cuda.is_initialized())

    def tearDown(self) -> None:
        self.assertFalse(torch.cuda.is_initialized())

    def test_timer_cpu(self) -> None:
        with patch("torch.cuda") as cuda:
            for phase in ("model_loading", "preprocessing", "training", "evaluation", "inference"):
                with measure_phase(phase) as record:
                    sum(range(100))
                self.assertGreater(record["elapsed_seconds"], 0)
                self.assertEqual(record["phase"], phase)
                for key in record:
                    if key.startswith("torch_"):
                        self.assertIsNone(record[key])
                self.assertEqual(json.loads(json.dumps(record, allow_nan=False)), record)
            self.assertFalse(cuda.mock_calls)

    def test_ram(self) -> None:
        ram = memory_snapshot()
        self.assertGreater(ram["process_rss_bytes"], 0)
        self.assertGreaterEqual(ram["system_total_bytes"], ram["system_available_bytes"])
        with measure_phase("evaluation") as result:
            pass
        self.assertEqual(result["rss_delta_bytes"],
                         result["ram_end"]["process_rss_bytes"] - result["ram_start"]["process_rss_bytes"])

    def test_exception(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "dừng"):
            with measure_phase("inference") as record:
                raise RuntimeError("dừng")
        self.assertIn("ram_end", record)
        self.assertIn("elapsed_seconds", record)

    def test_mock_cuda(self) -> None:
        with patch("torch.cuda") as cuda:
            cuda.memory_allocated.return_value = 1
            cuda.memory_reserved.return_value = 2
            cuda.max_memory_allocated.return_value = 3
            cuda.max_memory_reserved.return_value = 4
            with measure_phase("training", device="cuda:1") as record:
                cuda.synchronize.assert_called_once_with(torch.device("cuda:1"))
            self.assertEqual(cuda.synchronize.call_count, 2)
            cuda.reset_peak_memory_stats.assert_called_once_with(torch.device("cuda:1"))
            cuda.empty_cache.assert_not_called()
            self.assertEqual([record[f"torch_{key}_bytes"] for key in
                              ("allocated", "reserved", "peak_allocated", "peak_reserved")], [1, 2, 3, 4])

    def test_units(self) -> None:
        self.assertEqual(to_mib(2**19), 0.5)
        self.assertEqual(to_gib(2**30), 1)
        with self.assertRaises(ValueError):
            to_gib(-1)

    def test_throughput(self) -> None:
        result = throughput(2, samples=3, non_padding_tokens=20, generated_tokens=0, supervised_tokens=4)
        self.assertEqual(result, {"samples_per_second": 1.5, "non_padding_tokens_per_second": 10,
                                  "generated_tokens_per_second": 0, "supervised_tokens_per_second": 2})
        self.assertIsNone(throughput(1, samples=0)["generated_tokens_per_second"])

    def test_bad_rates(self) -> None:
        for bad in (0, -1, True, "2", float("nan"), float("inf"), -float("inf")):
            with self.subTest(seconds=bad), self.assertRaises(ValueError):
                throughput(bad)
        for bad in (-1, True, 1.5, "1", float("nan"), float("inf")):
            with self.subTest(count=bad), self.assertRaises(ValueError):
                throughput(1, generated_tokens=bad)
        with self.assertRaises(ValueError):
            throughput(1e-320, samples=1)

    def test_linear_and_frozen(self) -> None:
        layer = nn.Linear(4, 3)
        self.assertEqual(count_parameters(layer)["trainable_parameters"], 15)
        layer.weight.requires_grad_(False)
        self.assertEqual(count_parameters(layer), {
            "total_parameters": 15, "trainable_parameters": 3,
            "frozen_parameters": 12, "trainable_percent": 20.0,
        })
        self.assertFalse(layer.weight.requires_grad)
        self.assertTrue(layer.training)

    def test_shared(self) -> None:
        model = nn.ModuleList([nn.Linear(4, 3), nn.Linear(4, 3)])
        model[1].weight = model[0].weight
        self.assertEqual(count_parameters(model)["total_parameters"], 18)
        self.assertIsNone(count_parameters(nn.Identity())["trainable_percent"])

    def test_adapter(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            self.assertIsNone(adapter_sizes(folder)["adapter_weights_bytes"])
            weights = folder / "adapter_model.safetensors"
            weights.write_bytes(b"123456")
            (folder / "extra").mkdir()
            (folder / "extra/config.json").write_bytes(b"{}")
            self.assertEqual(size_bytes(weights), 6)
            self.assertEqual(adapter_sizes(folder), {"adapter_weights_bytes": 6, "directory_bytes": 8})
            with patch.object(Path, "is_symlink", autospec=True, side_effect=lambda p: p.name == "extra"):
                self.assertEqual(size_bytes(folder), 6)
            with self.assertRaises(FileNotFoundError):
                size_bytes(folder / "absent")
