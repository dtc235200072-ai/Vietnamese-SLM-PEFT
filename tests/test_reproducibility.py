"""Kiểm tra nguồn ngẫu nhiên trên CPU và cách ly trạng thái từng ca."""

import importlib.util
import json
import os
import random
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.utils import reproducibility as rng


class ReproducibilityTests(unittest.TestCase):
    """Khôi phục bộ sinh mặc định và cờ PyTorch kể cả khi kiểm thử lỗi."""

    def setUp(self) -> None:
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.addCleanup(
            torch.use_deterministic_algorithms,
            torch.are_deterministic_algorithms_enabled(),
            warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        )
        for name in ("benchmark", "deterministic"):
            self.addCleanup(setattr, torch.backends.cudnn, name, getattr(torch.backends.cudnn, name))
        self.assertFalse(torch.cuda.is_initialized())

    def tearDown(self) -> None:
        self.assertFalse(torch.cuda.is_initialized())

    @staticmethod
    def sample() -> tuple[list[float], list[float], list[float]]:
        return ([random.random() for _ in range(8)], np.random.random(8).tolist(),
                torch.rand(8, device="cpu").tolist())

    def test_repeat_and_change_seed(self) -> None:
        rng.seed_everything(42)
        first = self.sample()
        rng.seed_everything(42)
        self.assertEqual(first, self.sample())
        rng.seed_everything(43)
        for name, before, after in zip(("Python", "NumPy", "PyTorch"), first, self.sample()):
            with self.subTest(source=name):
                self.assertNotEqual(before, after)

    def test_seed_limits(self) -> None:
        for seed in (0, 2**32 - 1):
            self.assertEqual(rng.validate_seed(seed), seed)
            rng.seed_everything(seed)
        for bad in (-1, True, False, 2**32, 42.0, "42", None):
            for function in (rng.validate_seed, rng.seed_everything, rng.make_generator):
                with self.subTest(seed=bad, function=function), self.assertRaisesRegex(ValueError, "seed"):
                    function(bad)

    def test_independent_generators(self) -> None:
        state = torch.get_rng_state()
        data = rng.make_generator(42)
        allocation = rng.make_generator(42)
        first = torch.rand(8, generator=data)
        torch.rand(16, generator=data)
        self.assertTrue(torch.equal(first, torch.rand(8, generator=allocation)))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_loader_shuffle(self) -> None:
        def order(seed: int) -> list[int]:
            loader = DataLoader(range(31), batch_size=4, shuffle=True, num_workers=0,
                                worker_init_fn=rng.seed_worker, generator=rng.make_generator(seed))
            return [item for batch in loader for item in batch.tolist()]

        first = order(42)
        self.assertEqual(sorted(first), list(range(31)))
        rng.seed_everything(99)
        self.assertEqual(first, order(42))
        self.assertNotEqual(first, order(43))

    def test_worker_seed(self) -> None:
        # Với num_workers=0, kiểm tra riêng hàm khởi tạo như trong một worker.
        torch.default_generator.manual_seed(2**32 + 42)
        state = torch.get_rng_state()
        rng.seed_worker(0)
        self.assertEqual(random.random(), random.Random(42).random())
        self.assertEqual(np.random.random(), np.random.RandomState(42).random())
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_deterministic_modes(self) -> None:
        for enabled in (True, False):
            rng.seed_everything(42, deterministic=enabled)
            rng.seed_everything(43)
            env = rng.collect_environment()
            self.assertIs(env["deterministic_algorithms"], enabled)
            self.assertIs(env["cudnn_deterministic"], enabled)
            self.assertFalse(env["deterministic_warn_only"])
            self.assertFalse(env["cudnn_benchmark"])
        with self.assertRaises(TypeError):
            rng.seed_everything(42, deterministic=1)

    def test_environment(self) -> None:
        env = rng.collect_environment()
        self.assertEqual(json.loads(json.dumps(env)), env)
        self.assertEqual(env["numpy"], np.__version__)
        self.assertEqual(env["torch"], torch.__version__)
        for key in ("PYTHONHASHSEED", "CUBLAS_WORKSPACE_CONFIG"):
            self.assertEqual(env[key], os.getenv(key))

    def test_import_preserves_state(self) -> None:
        # Nạp lại mã trong module riêng để tránh dùng bản đã lưu trong sys.modules.
        spec = importlib.util.spec_from_file_location("isolated_rng", rng.__file__)
        module = importlib.util.module_from_spec(spec)
        rng.seed_everything(123)
        expected = self.sample()
        rng.seed_everything(123)
        before = rng.collect_environment()
        environment = dict(os.environ)
        spec.loader.exec_module(module)
        self.assertEqual(before, rng.collect_environment())
        self.assertEqual(environment, dict(os.environ))
        self.assertEqual(expected, self.sample())
