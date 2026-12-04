import pytest

from helpers import FakeEnv, load_script

MCT = "0_tabular_Q_learning/tabular_q_learning_MCT.py"

# Scripts that each define their own copy of smooth_reward.
SMOOTH_REWARD_SCRIPTS = [
    "0_tabular_Q_learning/tabular_q_learning.py",
    "0_tabular_Q_learning/tabular_q_learning_MCT.py",
    "1_deep_Q_learning/deep_Q_learning.py",
    "1_deep_Q_learning/deep_Q_learning_extension.py",
    "2_vanilla_policy_gradient/vanilla_policy_gradient_discrete.py",
    "2_vanilla_policy_gradient/vpg_discrete.py",
    "2_vanilla_policy_gradient/vanilla_policy_gradient_continuous_log_var.py",
]


def empty_tree(n_states):
    # Per state: action-taken flags for 4 actions, visit count, summed return,
    # child states reached by each action.
    return [[0, 0, 0, 0, 0, 0, [[], [], [], []]] for _ in range(n_states)]


@pytest.fixture
def mct():
    return load_script(MCT)


@pytest.mark.parametrize("script", SMOOTH_REWARD_SCRIPTS)
def test_smooth_reward_averages_the_preceding_window(script):
    smooth_reward = load_script(script).smooth_reward
    assert smooth_reward([1, 2, 3, 4, 5], 2) == pytest.approx([1.5, 2.5, 3.5])


@pytest.mark.parametrize("script", SMOOTH_REWARD_SCRIPTS)
def test_smooth_reward_is_empty_when_window_covers_all_episodes(script):
    smooth_reward = load_script(script).smooth_reward
    assert smooth_reward([1, 2, 3], 3) == []


def test_backprob_accumulates_return_to_go(mct):
    tree = empty_tree(4)
    trajectory = [[0, 1, 0.5, 1], [1, 2, 0.0, 2], [2, 3, 1.0, 3]]  # [ob, a, r, ob_]

    tree = mct.backprob(tree, trajectory, [0.5, 0.0, 1.0])

    # Undiscounted return from each state to the end of the episode.
    assert [tree[s][5] for s in range(3)] == pytest.approx([1.5, 1.0, 1.0])
    assert [tree[s][4] for s in range(4)] == [1, 1, 1, 0]


def test_backprob_records_actions_and_children(mct):
    tree = mct.backprob(empty_tree(4), [[0, 1, 0.0, 1], [1, 2, 1.0, 2]], [0.0, 1.0])

    assert tree[0][:4] == [0, 1, 0, 0]
    assert tree[1][:4] == [0, 0, 1, 0]
    assert tree[0][6] == [[], [1], [], []]
    assert tree[1][6] == [[], [], [2], []]


def test_backprob_counts_every_visit_but_stores_each_child_once(mct):
    # State 0 loops back to itself once before moving on.
    trajectory = [[0, 0, 0.0, 0], [0, 0, 0.0, 0], [0, 1, 1.0, 1]]
    tree = mct.backprob(empty_tree(2), trajectory, [0.0, 0.0, 1.0])
    tree = mct.backprob(tree, trajectory, [0.0, 0.0, 1.0])

    assert tree[0][4] == 6
    assert tree[0][5] == pytest.approx(6.0)
    assert tree[0][6] == [[0], [1], [], []]


def test_rollouts_update_the_tree_from_environment_episodes(mct):
    mct.env = FakeEnv(episode_length=3, sample_action=2)  # states 0 -> 1 -> 2 -> 3

    tree = mct.rollouts(2, empty_tree(4))

    assert [tree[s][4] for s in range(4)] == [2, 2, 2, 0]
    assert [tree[s][5] for s in range(4)] == pytest.approx([6.0, 4.0, 2.0, 0.0])
    assert tree[0][6] == [[], [], [1], []]
    assert mct.env.action_space.n_samples == 6


def test_standardize_data_scales_to_unit_interval(mct):
    assert mct.standardize_data([1.0, 3.0, 5.0]) == pytest.approx([0.0, 0.5, 1.0])


def test_standardize_data_does_not_modify_its_input(mct):
    data = [2.0, 4.0]
    mct.standardize_data(data)
    assert data == [2.0, 4.0]
