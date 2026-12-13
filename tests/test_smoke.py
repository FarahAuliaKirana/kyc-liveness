"""Smoke tests: the package imports and PyTorch works on CPU.

These run on CI, which has no GPU and no dataset.
"""

import torch

import kyc_liveness


def test_package_has_version():
    assert isinstance(kyc_liveness.__version__, str)


def test_torch_cpu_forward():
    layer = torch.nn.Linear(4, 2)
    out = layer(torch.zeros(3, 4))
    assert out.shape == (3, 2)
