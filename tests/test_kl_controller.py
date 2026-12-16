import runpy
from pathlib import Path

import pytest

# Load the controller without importing the distributed trainer stack.
AdaptiveKLController = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "openrlhf/trainer/ppo_utils/kl_controller.py")
)["AdaptiveKLController"]


@pytest.mark.parametrize("n_steps", [5000, 8192])
def test_large_rollout_keeps_kl_penalty_positive_and_recoverable(n_steps):
    controller = AdaptiveKLController(init_kl_coef=0.1, target=1.0, horizon=1000)
    controller.update(current=0.0, n_steps=n_steps)
    assert controller.value == pytest.approx(0.08)

    controller.update(current=2.0, n_steps=n_steps)
    assert controller.value == pytest.approx(0.096)


@pytest.mark.parametrize("current, n_steps, expected", [(0.0, 250, 0.095), (1.0, 8192, 0.1), (1.01, 2000, 0.102)])
def test_kl_updates_within_bounds_are_unchanged(current, n_steps, expected):
    controller = AdaptiveKLController(init_kl_coef=0.1, target=1.0, horizon=1000)
    controller.update(current, n_steps)
    assert controller.value == pytest.approx(expected)
