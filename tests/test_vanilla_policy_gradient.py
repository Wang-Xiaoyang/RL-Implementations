import math

import numpy as np
import pytest
import torch

from helpers import load_script

VPG_DISCRETE = "2_vanilla_policy_gradient/vanilla_policy_gradient_discrete.py"
VPG_GAE = "2_vanilla_policy_gradient/vpg_discrete.py"
VPG_CONTINUOUS = "2_vanilla_policy_gradient/vanilla_policy_gradient_continuous.py"
VPG_ICM = "2_vanilla_policy_gradient/vanilla_policy_gradient_ICM.py"


def zero_value(states):
    return torch.zeros(len(states), 1)


class RecordingValue:
    """Stand-in state-value network that returns a constant and records its input."""

    def __init__(self, value=0.0):
        self.value = value
        self.calls = []

    def __call__(self, states):
        self.calls.append(states)
        return torch.full((len(states), 1), self.value)


# --- vanilla_policy_gradient_discrete.py ------------------------------------

@pytest.fixture
def vpg():
    return load_script(VPG_DISCRETE)


def test_discrete_policy_outputs_a_distribution_over_actions(vpg):
    pi = vpg.policy_network(input=4, output=3)

    probs = pi(torch.randn(5, 4))

    assert probs.shape == (5, 3)
    assert torch.all(probs >= 0)
    assert torch.allclose(probs.sum(dim=1), torch.ones(5))
    assert pi(torch.randn(4)).sum().item() == pytest.approx(1.0)


@pytest.mark.parametrize("probs, action", [([0.0, 1.0], 1), ([1.0, 0.0], 0)])
def test_discrete_choose_action_samples_from_the_policy(vpg, probs, action):
    vpg.pi = lambda ob: torch.tensor(probs)
    assert {vpg.choose_action(np.zeros(4)) for _ in range(20)} == {action}


def test_discrete_advantage_is_discounted_return_minus_baseline(vpg):
    vpg.V = RecordingValue(value=0.25)
    states = [np.full(4, s, dtype=np.float32) for s in range(5)]

    advs = vpg.compute_advantage([1.0, 1.0, 1.0], states, 0.5)

    assert advs.tolist() == pytest.approx([1.75 - 0.25, 1.5 - 0.25, 1.0 - 0.25])
    # Only the states of the latest episode (the last three) are evaluated.
    assert vpg.V.calls[0][:, 0].tolist() == [2.0, 3.0, 4.0]


# --- vpg_discrete.py (GAE) --------------------------------------------------

@pytest.fixture
def vpg_gae():
    return load_script(VPG_GAE)


def test_discount_cumsum(vpg_gae):
    out = vpg_gae.discount_cumsum(np.array([1.0, 2.0, 3.0]), 0.5)
    assert out.tolist() == pytest.approx([1 + 0.5 * 2 + 0.25 * 3, 2 + 0.5 * 3, 3])


def test_discount_cumsum_without_discount_is_the_input(vpg_gae):
    x = np.array([1.0, -2.0, 3.0])
    assert vpg_gae.discount_cumsum(x, 0.0).tolist() == pytest.approx(x.tolist())


def test_reward_to_go_drops_the_final_step(vpg_gae):
    rtg = vpg_gae.reward_to_go(np.array([1.0, 1.0, 1.0]), 0.5)
    assert rtg.dtype == np.float32
    assert rtg.tolist() == pytest.approx([1.75, 1.5])


def test_gae_with_lambda_zero_is_the_td_residual(vpg_gae):
    rewards = np.array([1.0, 1.0, 1.0])
    vals = np.array([0.5, 0.25, 0.2])

    advs = vpg_gae.gae_advantage(rewards, None, vals, 0.5, 0.0)

    # delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)
    assert advs.tolist() == pytest.approx([1 + 0.5 * 0.25 - 0.5, 1 + 0.5 * 0.2 - 0.25])


def test_gae_with_lambda_one_is_the_bootstrapped_return_minus_value(vpg_gae):
    rewards = np.array([1.0, 1.0, 1.0])
    vals = np.array([0.5, 0.25, 0.2])

    advs = vpg_gae.gae_advantage(rewards, None, vals, 0.5, 1.0)

    assert advs.tolist() == pytest.approx([1 + 0.5 * 1 + 0.25 * 0.2 - 0.5,
                                           1 + 0.5 * 0.2 - 0.25])


def test_policy_loss_is_negative_advantage_weighted_log_likelihood(vpg_gae):
    vpg_gae.pi = lambda states: torch.tensor([[0.25, 0.75], [0.5, 0.5]])
    actions = torch.tensor([1.0, 0.0])
    advs = torch.tensor([2.0, -1.0])

    loss = vpg_gae.compute_loss_pi(torch.zeros(2, 4), actions, advs)

    assert loss.item() == pytest.approx(-(2.0 * math.log(0.75) - 1.0 * math.log(0.5)))


def test_pi_step_returns_action_and_value(vpg_gae):
    vpg_gae.pi = lambda ob: torch.tensor([0.0, 1.0])
    vpg_gae.V = lambda ob: torch.tensor([3.0])

    a, v = vpg_gae.pi_step(np.zeros(4))

    assert a == 1
    assert v == pytest.approx(3.0)


# --- vanilla_policy_gradient_continuous.py ----------------------------------

@pytest.fixture
def vpg_continuous():
    return load_script(VPG_CONTINUOUS)


def test_continuous_choose_action_samples_unit_gaussian_around_policy_mean(vpg_continuous):
    policy = lambda ob: torch.tensor([0.7])

    samples = np.array([vpg_continuous.choose_action(np.zeros(2), policy)
                        for _ in range(20000)])

    assert samples.shape == (20000, 1)
    assert samples.mean() == pytest.approx(0.7, abs=0.03)
    assert samples.std() == pytest.approx(1.0, abs=0.03)


def test_continuous_advantage_returns_discounted_returns_and_advantages(vpg_continuous):
    vpg_continuous.V = zero_value
    states = [np.zeros(2, dtype=np.float32)] * 3

    returns, advs = vpg_continuous.compute_advantage([1.0, 0.0, 2.0], states, 0.5)

    assert returns.tolist() == pytest.approx([1.5, 1.0, 2.0])
    assert advs.tolist() == pytest.approx([1.5, 1.0, 2.0])


# --- vanilla_policy_gradient_ICM.py -----------------------------------------

@pytest.fixture
def icm():
    return load_script(VPG_ICM)


def test_forward_dynamics_network_predicts_next_state(icm):
    forward_net = icm.forward_dynamics_network(input=3, output=2)
    assert forward_net(torch.zeros(7, 3)).shape == (7, 2)


def test_intrinsic_reward_feeds_state_and_action_to_forward_model(icm):
    inputs = []

    def forward_net(x):
        inputs.append(x)
        return torch.zeros(2)

    icm.forward_net = forward_net
    icm.intrinsic_r(np.array([1.0, 2.0]), np.array([0.5]), np.array([3.0, 4.0]))

    assert inputs[0].tolist() == [1.0, 2.0, 0.5]


@pytest.mark.xfail(strict=True, reason=(
    "Bug: intrinsic_r measures the forward model's error against the current "
    "observation `ob`, not the next observation `ob_` that the model is trained "
    "to predict (ICM, Pathak et al. 2017)."))
def test_intrinsic_reward_is_prediction_error_on_next_state(icm):
    icm.forward_net = lambda x: torch.zeros(2)

    r_i = icm.intrinsic_r(np.array([1.0, 2.0]), np.array([0.5]), np.array([3.0, 4.0]))

    assert r_i == pytest.approx(3.0 ** 2 + 4.0 ** 2)
