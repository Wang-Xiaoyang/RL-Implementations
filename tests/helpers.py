"""Helpers for testing the training scripts in this repository.

Each implementation is a standalone script: running (or importing) it creates a
Gym environment and starts training straight away. The unit tests only need the
functions and classes a script defines, so ``load_script`` parses the file and
executes just its imports, ``def`` and ``class`` statements in a fresh module.

Module-level objects that the functions read when they are called (``env``,
``Q``, ``pi``, ``V``, ``forward_net`` ...) are not created; tests pass them to
``load_script`` or set them on the returned module.
"""
import ast
import sys
import types
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent

# Imported by the scripts but not used by any function or class under test.
# Skipping them means the tests need neither Gym (the scripts use its old,
# pre-0.26 API), wandb nor a plotting backend.
SKIPPED_IMPORTS = frozenset({"gym", "wandb", "matplotlib"})


def _imported_modules(node):
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    return [node.module or ""]


def load_script(relative_path, skip_imports=(), **module_globals):
    """Load the definitions of a script without running its training code.

    Args:
        relative_path: path of the script, relative to the repository root.
        skip_imports: extra top-level module names whose imports are dropped.
        **module_globals: globals to set on the module before it is executed,
            e.g. ``env=FakeEnv()``. ``device`` defaults to the CPU.
    """
    path = REPO_ROOT / relative_path
    skipped = SKIPPED_IMPORTS | set(skip_imports)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    kept = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            roots = {name.split(".")[0] for name in _imported_modules(node)}
            if not roots <= skipped:
                kept.append(node)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            kept.append(node)
    tree.body = kept

    module = types.ModuleType(path.stem)
    module.__file__ = str(path)
    module.device = torch.device("cpu")
    module.__dict__.update(module_globals)

    # Let a script import its sibling modules, as it does when run from its folder.
    sys.path.insert(0, str(path.parent))
    try:
        exec(compile(tree, str(path), "exec"), module.__dict__)
    finally:
        sys.path.remove(str(path.parent))
    return module


class FakeActionSpace:
    """Action space whose ``sample()`` always returns the same action."""

    def __init__(self, action=0):
        self.action = action
        self.n_samples = 0

    def sample(self):
        self.n_samples += 1
        return self.action


class FakeEnv:
    """Deterministic environment with the pre-0.26 Gym API the scripts use.

    The state is the step index ``t``: an int, or a float vector filled with
    ``t`` when ``obs_dim`` is given. Every step gives a reward of 1 and the
    episode ends after ``episode_length`` steps. Actions are recorded.
    """

    def __init__(self, episode_length=3, obs_dim=None, sample_action=0):
        self.episode_length = episode_length
        self.obs_dim = obs_dim
        self.action_space = FakeActionSpace(sample_action)
        self.actions = []
        self.t = 0

    def _observation(self):
        if self.obs_dim is None:
            return self.t
        return np.full(self.obs_dim, self.t, dtype=np.float32)

    def reset(self):
        self.t = 0
        return self._observation()

    def step(self, action):
        self.actions.append(action)
        self.t += 1
        done = self.t >= self.episode_length
        return self._observation(), 1.0, done, {}
