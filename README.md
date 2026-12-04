# RL-Implementations
[![tests](https://github.com/Wang-Xiaoyang/RL-Implementations/actions/workflows/tests.yml/badge.svg)](https://github.com/Wang-Xiaoyang/RL-Implementations/actions/workflows/tests.yml)

Implementations for classic reinforcement learning algorithms, using Gym environment.

## 0 - Tabular Q Learning
tabular_q_learning.py: solving FrozenLake-v0 using tabular Q learning.

tabular_q_learning_MCT.py: using Monto-Carlo Tree to collect samples and calculating the value of each state.

confidence_map_MCT_1M_rollouts.png: the Monte-Carlo confidence map (values) of each state after running 1M simulations.

## 1 - Deep Q Learning
deep_Q_learning.py: solving CartPole-v0 using deep Q learning, implemented with Pytorch.

rewards.png: episode rewards for 5k training episodes using DQN.

deep_Q_learning_extension.py: solving CartPole-v0 using improved DQN, here double DQN is implemented.

rewards_double_DQN.png: episode rewards for 10k training episodes using double DQN.

## Tests
Unit tests for the algorithms' building blocks (replay buffer, action selection, returns and advantages, GAE, the ICM intrinsic reward, the PPO clip objective, SAC target updates, model saving) are in `tests/`. GitHub Actions runs them on every push to `master` and on every pull request.

To run them locally:

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-test.txt
pytest
```

The scripts start training as soon as they run, so the tests load only their functions and classes (see `tests/helpers.py`) and use a small fake environment in place of Gym. Gym is not needed to run the tests.
