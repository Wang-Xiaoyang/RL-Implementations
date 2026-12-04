import numpy as np
import pytest
import torch

from helpers import FakeEnv, load_script

SCRIPTS = [
    "1_deep_Q_learning/deep_Q_learning.py",
    "1_deep_Q_learning/deep_Q_learning_extension.py",
]


@pytest.fixture(params=SCRIPTS, ids=["dqn", "double_dqn"])
def dqn(request):
    return load_script(request.param)


def q_values_from_first_two_features(obs):
    """Stand-in Q network: the Q value of action i is feature i of the state."""
    return obs[:, :2]


def test_q_network_outputs_one_value_per_action(dqn):
    q = dqn.Q_network(input=4, output=3)
    assert q(torch.zeros(5, 4)).shape == (5, 3)


def test_memory_drops_oldest_experience_when_full(dqn):
    memory = dqn.Memory(max_size=3)
    for experience in range(5):
        memory.add(experience)
    assert list(memory.buffer) == [2, 3, 4]


def test_memory_samples_without_replacement(dqn):
    memory = dqn.Memory(max_size=10)
    for experience in range(10):
        memory.add(experience)

    assert sorted(memory.sample(10)) == list(range(10))
    batch = memory.sample(4)
    assert len(set(batch)) == 4
    assert set(batch) <= set(range(10))


def test_memory_cannot_sample_more_than_it_holds(dqn):
    memory = dqn.Memory()
    memory.add("only one")
    with pytest.raises(ValueError):
        memory.sample(2)


@pytest.mark.parametrize("ob, greedy_action", [([0.2, 0.7, 0.0, 0.0], 1),
                                                ([0.9, 0.1, 0.0, 0.0], 0)])
def test_choose_action_is_greedy_when_epsilon_is_zero(dqn, ob, greedy_action):
    dqn.Q = q_values_from_first_two_features
    dqn.env = FakeEnv(sample_action=99)

    assert dqn.choose_action(np.array(ob, dtype=np.float32), 0.0) == greedy_action
    assert dqn.env.action_space.n_samples == 0


def test_choose_action_explores_when_epsilon_is_one(dqn):
    dqn.Q = q_values_from_first_two_features
    dqn.env = FakeEnv(sample_action=99)

    actions = {dqn.choose_action(np.zeros(4, dtype=np.float32), 1.0) for _ in range(20)}

    assert actions == {99}
    assert dqn.env.action_space.n_samples == 20


def test_model_validate_plays_one_greedy_episode(dqn):
    dqn.Q = lambda obs: torch.tensor([[0.0, 1.0]])
    dqn.env = FakeEnv(episode_length=5, obs_dim=4)

    assert dqn.model_validate() == 5.0
    assert dqn.env.actions == [1] * 5
    assert dqn.env.action_space.n_samples == 0
