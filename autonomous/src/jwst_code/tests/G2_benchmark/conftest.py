"""Keep torch's process-wide flags as they were around every G2_benchmark test.

``G2_benchmark.training.train.set_determinism`` switches cuDNN benchmarking, cuDNN determinism and
``torch.use_deterministic_algorithms`` for the whole interpreter, and ``G2_benchmark.dataset.images``
pins the thread count. In a real run each lives in its own process; in one pytest session they would
leak into later tests. The behaviour-cloning training identity (``training_checkpoint.training_identity``)
records exactly those flags, so a leaked change makes a resume refuse with "BC training identity changed".
"""
import pytest
import torch


@pytest.fixture(autouse=True)
def _restore_torch_global_flags():
    saved = (torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic,
             torch.are_deterministic_algorithms_enabled(), torch.get_num_threads(),
             torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
             torch.get_float32_matmul_precision())
    yield
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = saved[0], saved[1]
    torch.use_deterministic_algorithms(saved[2], warn_only=True)
    torch.set_num_threads(saved[3])
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved[4], saved[5]
    torch.set_float32_matmul_precision(saved[6])
