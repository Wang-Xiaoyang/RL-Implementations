import numpy as np
import pytest
import torch


@pytest.fixture(autouse=True)
def seed_everything():
    """Make every test deterministic: the scripts sample from NumPy and PyTorch."""
    np.random.seed(0)
    torch.manual_seed(0)
