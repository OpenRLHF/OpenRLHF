import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tests.test_agent import agent_modules  # noqa: F401
from tests.test_experience import Experience, _experience_module
from tests.test_loss_aggregation import _loss_module


@pytest.mark.parametrize(
    "answer, target, expected",
    [
        ("9007199254740993", "9007199254740992", False),
        ("-9007199254740993", "-9007199254740992", False),
        ("9007199254740992.5", "9007199254740992", False),
        ("-9007199254740992.5", "-9007199254740992", False),
        ("9,007", "9008", False),
        ("1e30", "1000000000000000019884624838656", False),
        ("1000000000000000000000000000001", "1e30", False),
        ("9007199254740993.0", "9007199254740993", True),
        ("9,007", "9007", True),
        ("9.007199254740993e15", "9007199254740993", True),
        ("1e30", "1000000000000000000000000000000", True),
        ("-9.007199254740993e15", "-9007199254740993", True),
        ("2.00000001", "2", True),
        ("1.99999999", "2", True),
        ("-1.99999999", "-2", True),
        ("2.000001", "2", False),
        ("12.5", "12", False),
        ("42", "43", False),
        ("42.0", "42", True),
    ],
)
def test_math_reward_preserves_integer_precision(answer, target, expected):
    from examples.python.math_reward_func import reward_func
    from openrlhf.utils.math_utils import grade_answer

    assert grade_answer(answer, target) is expected
    reward = reward_func([f"question: \\boxed{{{answer}}}"], ["question: "], [target])
    assert reward["rewards"].tolist() == [float(expected)]
    assert reward["scores"].tolist() == [float(expected)]
    assert reward["extra_logs"]["math_accuracy"].item() == float(expected)


@pytest.mark.parametrize(
    "answer, target, expected",
    [
        ("1,234,567", "1234567", True),
        ("12,345,678", "12345678", True),
        ("123,456,789", "123456789", True),
        ("1,234,567,890", "1234567890", True),
        ("12,345,678,901", "12345678901", True),
        ("123,456,789,012", "123456789012", True),
        ("1,234,567,890,123", "1234567890123", True),
        ("-1,234,567,890", "-1234567890", True),
        ("1,234,567,890.5", "1234567890.5", True),
        ("(1,234,567,890, 9)", "(1234567890, 9)", True),
        ("1,234,567,890 cm", "1234567890 cm", True),
        ("-1,234,567", "-1234567", True),
        ("+1,234,567", "1234567", True),
        ("1,234,567.5", "1234567.5", True),
        ("(1,234,567, 9)", "(1234567, 9)", True),
        ("1,234,567 cm", "1234567 cm", True),
        ("1,234", "1234", True),
        ("12,345", "12345", True),
        ("1234567", "1234567", True),
        ("(1,2)", "(1,2)", True),
        ("(1,2)", "(12)", False),
        ("(1,2,3)", "123", False),
        ("12,34", "1234", False),
        ("1,2345", "12345", False),
        ("1,234,567", "1234568", False),
    ],
)
def test_math_reward_preserves_adjacent_thousands_groups(answer, target, expected):
    from examples.python.math_reward_func import reward_func
    from openrlhf.utils.math_utils import grade_answer

    assert grade_answer(answer, target) is expected
    reward = reward_func([f"question: \\boxed{{{answer}}}"], ["question: "], [target])
    assert reward["rewards"].tolist() == [float(expected)]
    assert reward["scores"].tolist() == [float(expected)]
    assert reward["extra_logs"]["math_accuracy"].item() == float(expected)


@pytest.fixture
def maker_module(agent_modules, monkeypatch):
    monkeypatch.setitem(sys.modules, "openrlhf.models.utils", sys.modules[_loss_module.__package__ + ".utils"])
    monkeypatch.setitem(sys.modules, "openrlhf.trainer.ppo_utils.length_penalty", agent_modules[2])
    monkeypatch.setitem(sys.modules, "openrlhf.trainer.ray.launcher", MagicMock())
    monkeypatch.setitem(sys.modules, "openrlhf.utils.seqlen_balancing", MagicMock())
    path = Path(__file__).resolve().parents[1] / "openrlhf/trainer/ppo_utils/experience_maker.py"
    spec = importlib.util.spec_from_file_location("_reward_shaping_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("gamma,lambd", [(0.9, 0.8), (1.0, 0.0), (1.0, 1.0)])
@pytest.mark.parametrize("value_dtype", [torch.float32, torch.bfloat16])
def test_gae_skips_observation_tokens(maker_module, gamma, lambd, value_dtype):
    maker = maker_module.RemoteExperienceMaker.__new__(maker_module.RemoteExperienceMaker)
    # Both rows contain the same two actions; only the first has an intervening tool observation.
    mask = torch.tensor([[1, 0, 0, 1], [0, 1, 1, 0]], dtype=torch.bool)
    values = torch.tensor([[0.25, 3.0, 4.0, 0.75], [0.0, 0.25, 0.75, 0.0]], dtype=value_dtype)
    rewards = torch.tensor([[0.0, 2.0, 3.0, 1.0], [0.0, 0.0, 1.0, 0.0]])
    advantages, returns = maker.get_advantages_and_returns(values, rewards, mask, gamma, lambd)

    # The terminal advantage is 1 - 0.75. The preceding action bootstraps from 0.75.
    expected = torch.tensor([gamma * 0.75 - 0.25 + gamma * lambd * 0.25, 0.25]).repeat(2)
    torch.testing.assert_close(advantages[mask], expected)
    torch.testing.assert_close(returns[mask], expected + values[mask])
    assert not advantages[~mask].any()
    assert not returns[~mask].any()


@pytest.mark.parametrize(
    "estimator", ["gae", "reinforce", "group_norm", "rloo", "reinforce_baseline", "dr_grpo", "flash_reinforce"]
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32, torch.int64])
def test_reward_shaping_matches_fp32_reference(maker_module, estimator, dtype):
    rewards = torch.tensor([1, 1, 1, 1.0078125] if dtype != torch.int64 else [0, 0, 0, 1], dtype=dtype)
    maker = maker_module.RemoteExperienceMaker.__new__(maker_module.RemoteExperienceMaker)
    maker.advantage_estimator = estimator
    maker.kl_ctl = SimpleNamespace(value=0.0)
    args = SimpleNamespace(
        rollout=SimpleNamespace(n_samples_per_prompt=4),
        reward=SimpleNamespace(clip_range=None),
        algo=SimpleNamespace(advantage=SimpleNamespace(estimator=estimator, gamma=1.0, lambd=1.0, no_std_norm=True)),
    )
    maker.strategy = SimpleNamespace(args=args)
    experience = Experience(
        index=list(range(4)),
        rewards=rewards,
        action_mask=torch.ones(4, 2),
        kl=torch.zeros(4, 2),
        values=torch.zeros(4, 2),
        info={"reward": rewards.clone()},
    )
    result = maker.compute_advantages_and_returns([experience])[0]
    reference = rewards.float() - rewards.float().mean()
    if estimator == "rloo":
        reference *= 4 / 3
    elif estimator == "group_norm":
        reference /= rewards.float().std() + 1e-9
    torch.testing.assert_close(result.advantages, reference[:, None].expand(-1, 2))
    assert result.rewards.dtype == result.info["reward"].dtype == torch.float32


@pytest.mark.parametrize("dtype", [torch.float16, torch.int64])
def test_constant_rewards_have_finite_zero_group_advantages(maker_module, dtype):
    maker = maker_module.RemoteExperienceMaker.__new__(maker_module.RemoteExperienceMaker)
    maker.advantage_estimator = "group_norm"
    maker.kl_ctl = SimpleNamespace(value=0.0)
    maker.strategy = SimpleNamespace(
        args=SimpleNamespace(
            rollout=SimpleNamespace(n_samples_per_prompt=2),
            reward=SimpleNamespace(clip_range=None),
            algo=SimpleNamespace(advantage=SimpleNamespace(estimator="group_norm", gamma=1.0)),
        )
    )
    experience = Experience(
        index=[0, 1], rewards=torch.zeros(2, dtype=dtype), action_mask=torch.ones(2, 1), kl=torch.zeros(2, 1), info={}
    )
    result = maker.compute_advantages_and_returns([experience])[0]
    torch.testing.assert_close(result.advantages, torch.zeros(2, 1))


@pytest.mark.parametrize("dtype,gap", [(torch.bfloat16, 1 / 128), (torch.float64, 1e-8)])
def test_group_advantages_produce_reference_policy_gradient(maker_module, dtype, gap):
    rewards = torch.tensor([1, 1, 1, 1 + gap], dtype=dtype)
    maker = maker_module.RemoteExperienceMaker.__new__(maker_module.RemoteExperienceMaker)
    maker.advantage_estimator = "group_norm"
    maker.kl_ctl = SimpleNamespace(value=0.0)
    maker.strategy = SimpleNamespace(
        args=SimpleNamespace(
            rollout=SimpleNamespace(n_samples_per_prompt=4),
            reward=SimpleNamespace(clip_range=None),
            algo=SimpleNamespace(advantage=SimpleNamespace(estimator="group_norm", gamma=1.0)),
        )
    )
    mask = torch.ones(4, 2)
    experience = Experience(index=list(range(4)), rewards=rewards, action_mask=mask, kl=torch.zeros(4, 2), info={})
    advantage = maker.compute_advantages_and_returns([experience])[0].advantages
    log_probs = torch.zeros(4, 2, requires_grad=True)
    loss, *_ = _loss_module.PolicyLoss()(log_probs, log_probs.detach(), advantage, mask)
    loss.backward()
    reference = (rewards.double() - rewards.double().mean()) / (rewards.double().std() + 1e-9)
    torch.testing.assert_close(advantage, reference.float()[:, None].expand(-1, 2))
    torch.testing.assert_close(log_probs.grad, -reference.float()[:, None].expand(-1, 2) / mask.sum())


def test_integer_rewards_preserve_fractional_length_penalty(maker_module):
    maker = maker_module.RemoteExperienceMaker.__new__(maker_module.RemoteExperienceMaker)
    maker.advantage_estimator = "dr_grpo"
    maker.kl_ctl = SimpleNamespace(value=0.0)
    maker.strategy = SimpleNamespace(
        args=SimpleNamespace(
            rollout=SimpleNamespace(n_samples_per_prompt=2, max_new_tokens=2),
            data=SimpleNamespace(max_len=3),
            reward=SimpleNamespace(clip_range=None, overlong_buffer_len=1, overlong_penalty_factor=0.5),
            algo=SimpleNamespace(advantage=SimpleNamespace(estimator="dr_grpo", gamma=1.0)),
        )
    )
    experience = Experience(
        index=[0, 1],
        rewards=torch.tensor([1, 1]),
        action_mask=torch.ones(2, 2),
        kl=torch.zeros(2, 2),
        response_length=torch.tensor([2, 1]),
        info={"reward": torch.tensor([1, 1])},
    )
    result = maker.compute_advantages_and_returns([experience])[0]
    torch.testing.assert_close(result.rewards, torch.tensor([0.5, 1.0]))
    torch.testing.assert_close(result.info["reward"], result.rewards)
    torch.testing.assert_close(result.advantages, torch.tensor([[-0.25, -0.25], [0.25, 0.25]]))


def test_flash_reinforce_centers_on_the_rollout_batch_mean_without_whitening(maker_module):
    """The single-rollout estimator: baseline = mean over ALL rollouts (n_samples_per_prompt=1 has no
    group) and no std normalization, so advantages == returns."""
    rewards = torch.tensor([1.0, 0.0, 0.0, 0.0])
    maker = maker_module.RemoteExperienceMaker.__new__(maker_module.RemoteExperienceMaker)
    maker.advantage_estimator = "flash_reinforce"
    maker.kl_ctl = SimpleNamespace(value=0.0)
    maker.strategy = SimpleNamespace(
        args=SimpleNamespace(
            rollout=SimpleNamespace(n_samples_per_prompt=1),
            reward=SimpleNamespace(clip_range=None),
            algo=SimpleNamespace(advantage=SimpleNamespace(estimator="flash_reinforce", gamma=1.0, no_std_norm=False)),
        )
    )
    experience = Experience(
        index=list(range(4)), rewards=rewards, action_mask=torch.ones(4, 2), kl=torch.zeros(4, 2), info={}
    )
    result = maker.compute_advantages_and_returns([experience])[0]
    torch.testing.assert_close(result.advantages, torch.tensor([0.75, -0.25, -0.25, -0.25])[:, None].expand(-1, 2))
    torch.testing.assert_close(result.advantages, result.returns)


@pytest.mark.parametrize(
    "num_samples, micro_batch_size, num_actors",
    [(1024, 16, 4), (672, 16, 4), (100, 8, 4), (5, 1, 4), (7, 16, 2), (3, 2, 1)],
)
def test_static_rollout_split_gives_every_rank_the_same_number_of_batches(
    maker_module, monkeypatch, num_samples, micro_batch_size, num_actors
):
    monkeypatch.setattr(maker_module, "ceildiv", lambda a, b: -(a // -b), raising=False)
    maker = maker_module.RemoteExperienceMaker.__new__(maker_module.RemoteExperienceMaker)
    maker.tokenizer = SimpleNamespace(pad_token_id=0)
    maker.args = SimpleNamespace(
        train=SimpleNamespace(dynamic_batch_enable=False),
        actor=SimpleNamespace(num_nodes=1, num_gpus_per_node=num_actors),
        ds=SimpleNamespace(ring_attn_size=1, tensor_parallel_size=1),
        rollout=SimpleNamespace(micro_batch_size=micro_batch_size),
    )
    samples = [Experience(sequences=torch.tensor([[i]])) for i in range(num_samples)]

    batches = maker.split_rollout_samples(samples)

    # RayActorGroup.async_run_method_batch hands each rank one contiguous chunk of batches.
    per_rank = len(batches) // num_actors
    assert len(batches) == per_rank * num_actors
    rank_samples = [sum(len(b.index) for b in batches[r * per_rank : (r + 1) * per_rank]) for r in range(num_actors)]
    assert max(rank_samples) - min(rank_samples) <= 1
    assert [i for b in batches for i in b.index] == list(range(num_samples))
    if num_samples % (micro_batch_size * num_actors) == 0:
        assert all(len(b.index) == micro_batch_size for b in batches)


def test_rollout_split_keeps_info_aligned_when_extra_logs_differ(maker_module, monkeypatch):
    # A multi-turn agent that logs only on its final turn returns no extra_logs for an
    # episode cut short by the token budget, so the samples carry different info keys.
    monkeypatch.setattr(maker_module, "ceildiv", lambda a, b: -(a // -b), raising=False)
    maker = maker_module.RemoteExperienceMaker.__new__(maker_module.RemoteExperienceMaker)
    maker.tokenizer = SimpleNamespace(pad_token_id=0)
    maker.args = SimpleNamespace(
        train=SimpleNamespace(dynamic_batch_enable=False),
        actor=SimpleNamespace(num_nodes=1, num_gpus_per_node=1),
        ds=SimpleNamespace(ring_attn_size=1, tensor_parallel_size=1),
        rollout=SimpleNamespace(micro_batch_size=4),
    )
    extra_logs = [{"step_count": torch.tensor([3.0])}, {}, {"step_count": torch.tensor([2.0])}, {}]
    samples = [
        Experience(sequences=torch.tensor([[i]]), info={"reward": torch.tensor([float(i)]), **logs})
        for i, logs in enumerate(extra_logs)
    ]

    (batch,) = maker.split_rollout_samples(samples)

    assert all(len(value) == len(batch.sequences) for value in batch.info.values())
    torch.testing.assert_close(batch.info["reward"], torch.tensor([0.0, 1.0, 2.0, 3.0]))
    assert len(_experience_module.split_experience_batch(batch)) == 4


def test_rollout_split_warns_once_per_distinct_set_of_dropped_info_keys(maker_module, monkeypatch):
    monkeypatch.setattr(maker_module, "ceildiv", lambda a, b: -(a // -b), raising=False)
    warning = MagicMock()
    monkeypatch.setattr(maker_module.logger, "warning", warning)
    maker = maker_module.RemoteExperienceMaker.__new__(maker_module.RemoteExperienceMaker)
    maker.tokenizer = SimpleNamespace(pad_token_id=0)
    maker.args = SimpleNamespace(
        train=SimpleNamespace(dynamic_batch_enable=False),
        actor=SimpleNamespace(num_nodes=1, num_gpus_per_node=1),
        ds=SimpleNamespace(ring_attn_size=1, tensor_parallel_size=1),
        rollout=SimpleNamespace(micro_batch_size=2),
    )

    def rollout(*extra_logs):
        return [
            Experience(sequences=torch.tensor([[i]]), info={"reward": torch.tensor([1.0]), **logs})
            for i, logs in enumerate(extra_logs)
        ]

    step, turns = {"step_count": torch.tensor([3.0])}, {"turns": torch.tensor([2.0])}
    maker.split_rollout_samples(rollout(step, {}))
    maker.split_rollout_samples(rollout(step, {}))
    maker.split_rollout_samples(rollout(step, step))
    assert warning.call_count == 1
    assert "['step_count']" in warning.call_args.args[0]

    maker.split_rollout_samples(rollout({**step, **turns}, {}))
    assert warning.call_count == 2
    assert "['step_count', 'turns']" in warning.call_args.args[0]


def test_rollout_split_handles_empty_rollout(maker_module):
    maker = maker_module.RemoteExperienceMaker.__new__(maker_module.RemoteExperienceMaker)
    assert maker.split_rollout_samples([]) == []


@pytest.mark.parametrize("gamma", [0.0, 0.5, 0.95, 1.0])
def test_reinforce_discount_skips_non_action_observation_tokens(maker_module, gamma):
    maker = maker_module.RemoteExperienceMaker.__new__(maker_module.RemoteExperienceMaker)
    rewards = torch.tensor([[0.0, 0.0, 1.0]])
    action_mask = torch.tensor([[True, False, True]])

    returns = maker.get_cumulative_returns(rewards, action_mask, gamma)

    expected = torch.tensor([[gamma, 0.0, 1.0]])
    torch.testing.assert_close(returns * action_mask, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_undiscounted_returns_are_the_fp32_suffix_sum_of_the_action_rewards(maker_module, dtype):
    maker = maker_module.RemoteExperienceMaker.__new__(maker_module.RemoteExperienceMaker)
    rewards = torch.tensor([[1.0, 1.0, 5.0, 1.0, 256.0]], dtype=dtype)
    action_mask = torch.tensor([[True, True, False, True, True]])

    returns = maker.get_cumulative_returns(rewards, action_mask, 1.0)

    # bf16 holds only even integers above 256: a sum accumulated in bf16 would stay at 256.
    expected = torch.tensor([[259.0, 258.0, 257.0, 257.0, 256.0]]).to(dtype)
    assert returns.dtype == dtype
    torch.testing.assert_close(returns, expected, rtol=0, atol=0)


def test_reinforce_mask_none_keeps_position_discount(maker_module):
    maker = maker_module.RemoteExperienceMaker.__new__(maker_module.RemoteExperienceMaker)
    rewards = torch.tensor([[0.2, 0.0, 1.0]])

    returns = maker.get_cumulative_returns(rewards, None, 0.5)

    torch.testing.assert_close(returns, torch.tensor([[0.45, 0.5, 1.0]]))


def test_reinforce_action_returns_handle_mixed_gaps_padding_and_kl_rewards(maker_module):
    maker = maker_module.RemoteExperienceMaker.__new__(maker_module.RemoteExperienceMaker)
    rewards = torch.tensor(
        [
            [0.2, 9.0, 1.0, 8.0, 8.0, 8.0],
            [0.3, 0.4, 7.0, 7.0, 7.0, 7.0],
            [0.1, 6.0, 6.0, 0.5, 6.0, 1.5],
        ]
    )
    action_mask = torch.tensor(
        [
            [True, False, True, False, False, False],
            [True, True, False, False, False, False],
            [True, False, False, True, False, True],
        ]
    )

    returns = maker.get_cumulative_returns(rewards, action_mask, 0.5)

    expected = torch.tensor(
        [
            [0.7, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.5, 0.4, 0.0, 0.0, 0.0, 0.0],
            [0.725, 0.0, 0.0, 1.25, 0.0, 1.5],
        ]
    )
    torch.testing.assert_close(returns * action_mask, expected)


def test_reinforce_action_returns_reach_policy_loss_gradient(maker_module):
    maker = maker_module.RemoteExperienceMaker.__new__(maker_module.RemoteExperienceMaker)
    rewards = torch.tensor([[0.0, 0.0, 1.0]])
    action_mask = torch.tensor([[True, False, True]])
    returns = maker.get_cumulative_returns(rewards, action_mask, 0.5)
    log_probs = torch.zeros_like(returns, requires_grad=True)

    loss, *_ = _loss_module.PolicyLoss()(log_probs, log_probs.detach(), returns, action_mask)
    loss.backward()

    torch.testing.assert_close(log_probs.grad, torch.tensor([[-0.25, 0.0, -0.5]]))


def test_reinforce_processing_preserves_masked_kl_and_policy_gradient(maker_module):
    maker = maker_module.RemoteExperienceMaker.__new__(maker_module.RemoteExperienceMaker)
    maker.advantage_estimator = "reinforce"
    maker.kl_ctl = SimpleNamespace(value=1.0)
    maker.strategy = SimpleNamespace(
        args=SimpleNamespace(
            rollout=SimpleNamespace(n_samples_per_prompt=1),
            reward=SimpleNamespace(clip_range=None),
            algo=SimpleNamespace(advantage=SimpleNamespace(estimator="reinforce", gamma=0.5, no_std_norm=True)),
        )
    )
    experience = Experience(
        index=[0],
        rewards=torch.tensor([1.0]),
        action_mask=torch.tensor([[True, False, True]]),
        kl=torch.tensor([[0.1, 0.0, 0.2]]),
        values=torch.zeros(1, 3),
        info={"reward": torch.tensor([1.0])},
    )

    result = maker.compute_advantages_and_returns([experience])[0]
    log_probs = torch.zeros_like(result.advantages, requires_grad=True)
    loss, *_ = _loss_module.PolicyLoss()(log_probs, log_probs.detach(), result.advantages, result.action_mask)
    loss.backward()

    torch.testing.assert_close(result.returns * result.action_mask, torch.tensor([[0.3, 0.0, 0.8]]))
    torch.testing.assert_close(log_probs.grad, torch.tensor([[0.125, 0.0, -0.125]]))
