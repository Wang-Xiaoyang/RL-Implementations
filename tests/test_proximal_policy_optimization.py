import numpy as np
import pytest
import torch

from helpers import load_script

ENTITIES = "4_proximal_policy_optimization/policy_gradient_entities.py"
SAVE_MODEL = "4_proximal_policy_optimization/save_model.py"
PPO = "4_proximal_policy_optimization/ppo.py"


@pytest.fixture
def entities():
    return load_script(ENTITIES)


@pytest.fixture
def ppo():
    # ppo.py only needs save_model for its own training run.
    return load_script(PPO, skip_imports={"save_model"})


# --- policy_gradient_entities.py --------------------------------------------

def test_network_output_shapes(entities):
    states = torch.zeros(6, 3)
    assert entities.policy_network_discrete(input=3, output=4)(states).shape == (6, 4)
    assert entities.policy_network_continuous(input=3, output=2)(states).shape == (6, 2)
    assert entities.state_value_network(input=3)(states).shape == (6, 1)


def test_discrete_policy_outputs_a_distribution_over_actions(entities):
    probs = entities.policy_network_discrete(input=3, output=4)(torch.randn(6, 3))
    assert torch.all(probs >= 0)
    assert torch.allclose(probs.sum(dim=1), torch.ones(6))


@pytest.mark.parametrize("gamma, expected", [(1.0, [3.0, 2.0, 1.0]),
                                             (0.5, [1.75, 1.5, 1.0]),
                                             (0.0, [1.0, 1.0, 1.0])])
def test_reward_to_go(entities, gamma, expected):
    pg = entities.policy_gradient_comm_func(device=torch.device("cpu"), pi=None)
    assert pg.reward_to_go([1.0, 1.0, 1.0], gamma) == pytest.approx(expected)


def test_reward_to_go_does_not_modify_rewards(entities):
    pg = entities.policy_gradient_comm_func(device=torch.device("cpu"), pi=None)
    rewards = [1.0, 2.0]
    pg.reward_to_go(rewards, 0.9)
    assert rewards == [1.0, 2.0]


def test_reward_to_go_of_empty_episode(entities):
    pg = entities.policy_gradient_comm_func(device=torch.device("cpu"), pi=None)
    assert pg.reward_to_go([], 0.9) == []


def test_choose_action_discrete_samples_from_the_policy(entities):
    pg = entities.policy_gradient_comm_func(
        device=torch.device("cpu"), pi=lambda ob: torch.tensor([0.0, 0.0, 1.0]))
    assert {pg.choose_action_discrete(np.zeros(3)) for _ in range(20)} == {2}


def test_choose_action_continuous_samples_unit_gaussian_around_policy_mean(entities):
    pg = entities.policy_gradient_comm_func(
        device=torch.device("cpu"), pi=lambda ob: torch.tensor([-0.4]))

    samples = np.array([pg.choose_action_continuous(np.zeros(2)) for _ in range(20000)])

    assert samples.shape == (20000, 1)
    assert samples.mean() == pytest.approx(-0.4, abs=0.03)
    assert samples.std() == pytest.approx(1.0, abs=0.03)


# --- save_model.py ----------------------------------------------------------

def test_save_model_round_trip_restores_networks_and_optimizers(entities, tmp_path):
    save_model = load_script(SAVE_MODEL)
    names = ["policy_model", "value_model"]
    optim_names = ["optimizer_policy_model", "optimizer_value_model"]

    def make():
        nets = [entities.policy_network_continuous(input=2, output=1),
                entities.state_value_network(input=2)]
        optims = [torch.optim.Adam(net.parameters(), lr=1e-3) for net in nets]
        return nets, optims

    nets, optims = make()
    # One optimisation step so that the optimizer state is not empty.
    loss = sum(net(torch.ones(3, 2)).sum() for net in nets)
    loss.backward()
    for optim in optims:
        optim.step()
    path = tmp_path / "model.pt"
    save_model.SaveModel().save_model(str(path), nets, names, optims, optim_names)

    torch.manual_seed(1)
    new_nets, new_optims = make()
    save_model.SaveModel().load_model(str(path), new_nets, names, new_optims, optim_names)

    for net, new_net in zip(nets, new_nets):
        for (name, p), (_, new_p) in zip(net.state_dict().items(),
                                         new_net.state_dict().items()):
            assert torch.equal(p, new_p), name
    for optim, new_optim in zip(optims, new_optims):
        for state, new_state in zip(optim.state_dict()["state"].values(),
                                    new_optim.state_dict()["state"].values()):
            assert torch.equal(state["exp_avg"], new_state["exp_avg"])
            assert torch.equal(state["exp_avg_sq"], new_state["exp_avg_sq"])


# --- ppo.py -----------------------------------------------------------------

def test_compute_advantage_subtracts_state_value(ppo):
    returns = torch.tensor([3.0, 2.0, 1.0])
    states = torch.zeros(3, 2)
    V = lambda s: torch.tensor([[0.5], [1.0], [1.5]])

    assert ppo.compute_advantage(returns, states, V).tolist() == pytest.approx([2.5, 1.0, -0.5])


def test_state_action_prob_is_unit_gaussian_density(ppo):
    means = torch.tensor([[0.0], [1.0], [-0.5]])
    actions = torch.tensor([[0.0], [2.0], [0.5]])

    probs = ppo.state_action_prob(torch.zeros(3, 2), actions, lambda s: means)

    expected = torch.distributions.Normal(means, 1.0).log_prob(actions).exp().squeeze()
    assert torch.allclose(probs, expected)


RATIOS = torch.tensor([0.5, 0.9, 1.0, 1.1, 1.5])
EPSILON = 0.2


def ppo_clip_objective(ratio, advs, epsilon):
    """Per-sample PPO-clip surrogate: min(r * A, clip(r, 1 - eps, 1 + eps) * A)."""
    return torch.min(ratio * advs, torch.clamp(ratio, 1 - epsilon, 1 + epsilon) * advs)


def test_clip_matches_ppo_objective_for_positive_advantages(ppo):
    advs = torch.full_like(RATIOS, 2.0)
    expected = ppo_clip_objective(RATIOS, advs, EPSILON)
    assert torch.allclose(ppo.clip(RATIOS, advs, EPSILON), expected)


def test_clip_does_not_modify_advantages(ppo):
    advs = torch.full_like(RATIOS, 2.0)
    ppo.clip(RATIOS, advs, EPSILON)
    assert torch.equal(advs, torch.full_like(RATIOS, 2.0))


def test_clip_matches_ppo_objective_for_negative_advantages(ppo):
    advs = torch.full_like(RATIOS, -2.0)
    expected = ppo_clip_objective(RATIOS, advs, EPSILON)
    assert torch.allclose(ppo.clip(RATIOS, advs, EPSILON), expected)


@pytest.mark.parametrize("adv", [2.0, -2.0])
def test_clip_gradient_matches_ppo_objective(ppo, adv):
    # Samples whose ratio is clipped give no gradient; the others give d(r * A)/dr = A.
    ratio = RATIOS.clone().requires_grad_()
    advs = torch.full_like(RATIOS, adv)
    ppo.clip(ratio, advs, EPSILON).sum().backward()

    reference_ratio = RATIOS.clone().requires_grad_()
    ppo_clip_objective(reference_ratio, advs, EPSILON).sum().backward()

    assert torch.allclose(ratio.grad, reference_ratio.grad)
