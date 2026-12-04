import pytest
import torch
import torch.nn as nn

from helpers import load_script

SAC = "3_soft_actor_critic_todo/soft_actor_critic.py"


@pytest.fixture
def sac():
    return load_script(SAC)


def constant_linear(value):
    layer = nn.Linear(2, 2)
    nn.init.constant_(layer.weight, value)
    nn.init.constant_(layer.bias, value)
    return layer


@pytest.mark.parametrize("rho, expected", [(0.9, 0.1), (0.0, 1.0), (1.0, 0.0)])
def test_update_q_target_is_polyak_average(sac, rho, expected):
    Q, Q_target = constant_linear(1.0), constant_linear(0.0)

    sac.update_Q_target(Q, Q_target, rho)

    # Q_target <- rho * Q_target + (1 - rho) * Q, and Q itself is unchanged.
    for param in Q_target.parameters():
        assert torch.allclose(param, torch.full_like(param, expected))
    for param in Q.parameters():
        assert torch.allclose(param, torch.ones_like(param))
