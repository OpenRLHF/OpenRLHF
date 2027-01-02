"""Logit-space checks for rollout-relative PPO and sampler-certified support."""

import math
from importlib import import_module
from types import SimpleNamespace

import pytest
import torch

from tests.test_experience import _experience_module, _make_experience
from tests.test_loss_aggregation import _TEST_PACKAGE, PolicyLoss, _actor_trainer
from tests.test_ppo_cli_vlm_packing import BASE, _mock_heavy_modules, _validate  # noqa: F401

sc = import_module(f"{_TEST_PACKAGE}.score_centering")


@pytest.mark.parametrize("dual", [None, 3.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_ppo_weights_include_clip_and_dual_endpoints(dual, dtype):
    ratios = torch.tensor([0.4, 0.8, 1.0, 1.3, 1.6, 3.0, 4.0], dtype=dtype)
    weights = sc.score_centering_ppo_clip_weight_fn(0.2, 0.3, dual)
    positive = torch.tensor([0.4, 0.8, 1.0, 1.3, 0.0, 0.0, 0.0], dtype=dtype)
    negative = torch.tensor([0.0, 0.8, 1.0, 1.3, 1.6, 3.0, 4.0], dtype=dtype)
    if dual is not None:
        negative[-2:] = torch.tensor([1.5, 0.0])
    torch.testing.assert_close(
        weights(ratios, torch.tensor([[1], [0], [-1]])), torch.stack([positive, positive, negative])
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("dual", [None, 2.0])
def test_sampled_and_candidate_gradients_agree_at_inclusive_clamp_boundaries(dtype, dual):
    log_r = torch.tensor(
        [[-20.01, -20.0, -19.99, math.log(0.8), math.log(1.3), math.log(2), 19.99, 20.0, 20.01]],
        dtype=dtype,
        requires_grad=True,
    )
    adv = torch.tensor([[1.0, 1, 1, -1, 1, -1, -1, -1, -1]], dtype=dtype)
    expected = log_r.detach().exp()
    expected[:, [0, -1]] = 0
    if dual is not None:
        expected[:, 5] = dual / 2
        expected[:, 6:] = 0
    actual = sc.score_centering_ppo_clip_weight_fn(0.2, 0.3, dual)(log_r.detach().exp(), adv)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    # Hold the head fixed to measure just the sampled surrogate's derivative.
    head = torch.full((*adv.shape, 2), -2.0, dtype=dtype)
    loss_fn = PolicyLoss(score_centering=True, score_centering_ppo_clip=True, clip_eps_high=0.3, dual_clip=dual)
    loss, *_ = loss_fn(
        log_r,
        log_r.detach(),
        adv,
        rollout_log_probs=torch.zeros_like(adv),
        top_log_probs=head,
        rollout_top_log_probs=head,
    )
    grad = torch.autograd.grad(loss * adv.numel(), log_r)[0]
    torch.testing.assert_close(grad, -adv * expected, atol=0, rtol=0)


@pytest.mark.parametrize("dual", [None, 3.0])
@pytest.mark.parametrize("p", [[0.11, 0.28, 0.61], [0.6, 0.3, 0.1]])
@pytest.mark.parametrize("head_size", [2, 3])
def test_bypass_centers_each_advantage_despite_old_policy_drift(dual, p, head_size):
    # The last token is the entire modeled tail for the two-token head.
    q = torch.tensor([0.1, 0.3, 0.6])
    adv = torch.tensor([[1.0, -2.0, 0.0]])
    logits = torch.tensor(p).log().expand(1, 3, -1).clone().requires_grad_()
    lp = logits.log_softmax(-1)
    loss_fn = PolicyLoss(score_centering=True, score_centering_ppo_clip=True, dual_clip=dual)
    expected_grad = torch.zeros_like(logits)
    for y in range(len(q)):
        sampled = lp[..., y]
        old = sampled.detach() - 0.45
        loss, _, ppo_kl, _, _ = loss_fn(
            sampled,
            old,
            adv,
            torch.ones_like(adv),
            q[y].log().expand_as(adv),
            top_log_probs=lp[..., :head_size],
            rollout_top_log_probs=q[:head_size].log().expand_as(lp[..., :head_size]),
        )
        torch.testing.assert_close(ppo_kl, torch.tensor(-0.45))
        grad = torch.autograd.grad(loss * adv.numel(), logits, retain_graph=True)[0]
        expected_grad += q[y] * grad
        assert not grad[..., 2, :].any()
    torch.testing.assert_close(expected_grad, torch.zeros_like(logits), atol=1e-6, rtol=0)


@pytest.mark.parametrize(
    "p,q,adv,dual,weights",
    [
        ([0.75, 0.25], [0.25, 0.75], -1.0, 3.0, [1.5, 0.0]),
        ([0.125, 0.875], [1e-11, 1.0], -1.0, None, [0.0, 0.875]),
        ([1e-11, 1.0], [0.125, 0.875], 1.0, None, [0.0, 1 / 0.875]),
    ],
)
def test_bypass_logit_gradient_at_dual_tie_and_beyond_log_clamp(p, q, adv, dual, weights):
    logits = torch.tensor([[p]]).log().requires_grad_()
    lp = logits.log_softmax(-1)
    sampler = torch.tensor([[q]]).log()
    if dual:
        assert (lp - sampler).exp()[0, 0, 0] == dual
    loss, *_ = PolicyLoss(score_centering=True, score_centering_ppo_clip=True, dual_clip=dual)(
        lp[..., 0],
        lp[..., 0].detach(),
        torch.tensor([[adv]]),
        torch.ones(1, 1),
        sampler[..., 0],
        top_log_probs=lp,
        rollout_top_log_probs=sampler,
    )
    # Each score is e_y - p. The head removes the q-weighted sum of these scores.
    # Normalize in double precision so subtracting a near-unit probability retains the rare token.
    probs = torch.tensor(p, dtype=torch.float64)
    scores = (torch.eye(2) - probs / probs.sum()).float()
    center = (torch.tensor(q) * torch.tensor(weights)) @ scores
    expected = -adv * (weights[0] * scores[0] - center)
    torch.testing.assert_close(torch.autograd.grad(loss, logits)[0][0, 0], expected, atol=1e-12, rtol=1e-6)


@pytest.mark.parametrize("mode", ["none", "clip", "mask", "ppo", "dual"])
@pytest.mark.parametrize("adv", [1.0, -1.0])
@pytest.mark.parametrize("q0", [0.2, 0.125])
def test_complete_support_equals_restricted_softmax_and_centers_in_expectation(mode, adv, q0):
    support = [0, 2]
    q = torch.tensor([q0, 1 - q0])
    sampler = torch.tensor([[[q0, 0.0, 1 - q0]]]).log()
    logits = torch.zeros(1, 1, 4, requires_grad=True)
    lp = logits.log_softmax(-1)
    restricted = logits[..., support].log_softmax(-1)
    ratio = restricted.detach().exp() / q
    options = {}
    if mode in ("clip", "mask"):
        options.update(is_correction_level="token", is_correction_mode=mode, is_correction_threshold=(0.5, 2.0))
        weights = ratio.clamp(0.5, 2.0) if mode == "clip" else ratio * (ratio <= 2)
    elif mode in ("ppo", "dual"):
        options.update(score_centering_ppo_clip=True, dual_clip=3.0 if mode == "dual" else None)
        if adv > 0:
            weights = ratio * (ratio <= 1.2)
        else:
            weights = ratio * (ratio >= 0.8)
            if mode == "dual":
                weights = weights * (ratio <= 3)
    else:
        weights = torch.ones_like(ratio)

    loss_fn = PolicyLoss(score_centering=True, **options)
    expected_grad = torch.zeros_like(logits)
    for i, y in enumerate(support):
        loss, *_ = loss_fn(
            lp[..., y],
            lp[..., y].detach(),
            torch.tensor([[adv]]),
            torch.ones(1, 1),
            sampler[..., y],
            top_log_probs=lp[..., :3],
            rollout_top_log_probs=sampler,
            rollout_support_complete=torch.tensor([[True]]),
        )
        grad = torch.autograd.grad(loss, logits, retain_graph=True)[0]
        reference = -adv * (weights[..., i] * restricted[..., i] - (q * weights * restricted).sum(-1))
        expected = torch.autograd.grad(reference.sum(), logits, retain_graph=True)[0]
        torch.testing.assert_close(grad, expected, atol=1e-6, rtol=0)
        # For q=(0.2, 0.8) the ratios are exactly representable. For q=(1/8, 7/8)
        # the 4/7 ratio rounds in float32 before the full-softmax gradients cancel.
        outside = grad[..., [1, 3]]
        torch.testing.assert_close(outside, torch.zeros_like(outside), atol=0 if q0 == 0.2 else 1e-8, rtol=0)
        expected_grad += q[i] * grad
    torch.testing.assert_close(expected_grad, torch.zeros_like(logits), atol=1e-6, rtol=0)


@pytest.mark.parametrize("token_level", [False, True])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("bypass", [False, True])
def test_support_centering_preserves_zero_expected_gradient_after_aggregation(token_level, masked, bypass):
    # Two response lengths distinguish equal sequence weights from equal token weights.
    mask = torch.tensor([[0, 1, 1, 0], [0, 1, 0, 0]], dtype=torch.bool) if masked else None
    adv = torch.tensor([[1.0, 1, -1, -1], [-1.0, 1, -1, 1]])
    logits = torch.zeros(2, 4, 3, dtype=torch.float64, requires_grad=True)
    lp = logits.log_softmax(-1)
    # The first ratio is just above the PPO bound, but rounds to the bound in float32.
    q0 = 0.5 / (1.2 + 1e-9)
    q = torch.tensor([q0, 1 - q0], dtype=logits.dtype)
    sampler = q.log().expand(2, 4, 2).clone()
    if masked:
        sampler[~mask] = -math.inf
    loss_fn = PolicyLoss(score_centering=True, score_centering_ppo_clip=bypass, token_level_loss=token_level)
    expected_grad = torch.zeros_like(logits)
    for y in range(len(q)):
        loss, *_ = loss_fn(
            lp[..., y],
            lp[..., y].detach(),
            adv,
            mask,
            sampler[..., y],
            top_log_probs=lp[..., :2],
            rollout_top_log_probs=sampler,
            rollout_support_complete=torch.ones_like(adv, dtype=torch.bool),
        )
        grad = torch.autograd.grad(loss, logits, retain_graph=True)[0]
        assert loss.isfinite() and grad[0, 1].abs().max() > 0
        if masked:
            assert not grad[~mask].any()
            torch.testing.assert_close(grad[1, 1], grad[0, 1] * (1 if token_level else 2))
        expected_grad += q[y] * grad
    torch.testing.assert_close(expected_grad, torch.zeros_like(logits), atol=1e-6, rtol=0)


@pytest.mark.parametrize("empty", [False, True])
def test_mixed_support_matches_separate_values_and_gradients(empty):
    logits = torch.tensor([[1.0, 0.2, 1.4, -0.3], [-0.5, 0.8, 0.1, 0.5]], requires_grad=True)
    lp = logits.log_softmax(-1)[:, :3]
    sampler = torch.tensor([[0.6, 0.0, 0.4], [0.3, 0.2, 0.1]]).log()
    if empty:
        sampler[1] = -math.inf
    kwargs = {"mode": "clip", "low": 0.5, "high": math.inf}
    mixed = sc.score_centering_auto_correction(lp, sampler, torch.tensor([True, False]), **kwargs)
    exact, shift, exact_q = sc.score_centering_support_correction(lp[0], sampler[0], **kwargs)
    approx, approx_q, approx_p = sc.score_centering_correction(lp[1], sampler[1], return_masses=True, **kwargs)
    separate = (
        torch.stack([exact, approx]),
        torch.stack([shift, torch.zeros_like(shift)]),
        torch.stack([exact_q, approx_q]),
        torch.stack([shift.detach().exp(), approx_p]),
    )
    torch.testing.assert_close(mixed, separate)
    assert all(t.isfinite().all() for t in mixed)
    grads = [
        torch.autograd.grad((corr + mass).sum(), logits, retain_graph=True)[0] for corr, mass, *_ in (mixed, separate)
    ]
    assert grads[0].isfinite().all()
    torch.testing.assert_close(*grads)


@pytest.mark.parametrize("options", [{"mode": "clip"}, {"low": 0.0}, {"high": 2.0}])
def test_custom_weight_excludes_importance_options(options):
    head = torch.full((2, 3), -math.log(3))
    for fn, args in (
        (sc.score_centering_correction, ()),
        (sc.score_centering_support_correction, ()),
        (sc.score_centering_auto_correction, (torch.tensor([True, False]),)),
    ):
        with pytest.raises(ValueError, match="weight_fn"):
            fn(head, head, *args, weight_fn=sc.score_centering_weight_fn(), **options)


def test_invalid_centering_inputs():
    head = torch.zeros(2, 3)
    for complete in (torch.ones(2), torch.ones(2, 1, dtype=torch.bool)):
        with pytest.raises(ValueError, match="support_complete"):
            sc.score_centering_auto_correction(head, head, complete)
    with pytest.raises(ValueError, match="finite"):
        sc.score_centering_auto_correction(head, torch.full_like(head, -math.inf), torch.tensor([False, True]))
    for fn in (sc.score_centering_correction, sc.score_centering_support_correction):
        with pytest.raises(ValueError, match="advantages"):
            fn(head, head, advantages=head)
    with pytest.raises(ValueError, match="mode"):
        sc.score_centering_weight_fn("invalid")
    for args in [(-0.1, 0.2), (0.2, -0.1), (0.2, 0.2, 1.0)]:
        with pytest.raises(ValueError):
            sc.score_centering_ppo_clip_weight_fn(*args)
    with pytest.raises(ValueError, match="advantage"):
        sc.score_centering_ppo_clip_weight_fn(0.2, 0.2)(head, None)


def test_bypass_requires_centering_rollout_scores_and_no_extra_importance_weight():
    with pytest.raises(ValueError, match="score_centering=True"):
        PolicyLoss(score_centering_ppo_clip=True)
    for options in ({"is_correction_level": "token"}, {"policy_loss_type": "gspo"}):
        with pytest.raises(ValueError):
            PolicyLoss(score_centering=True, score_centering_ppo_clip=True, **options)
    loss_fn = PolicyLoss(score_centering=True, score_centering_ppo_clip=True)
    lp = torch.tensor([[-1.0]])
    loss_fn(lp, lp, lp, rollout_log_probs=lp, top_log_probs=lp[..., None], rollout_top_log_probs=lp[..., None])
    assert loss_fn.last_score_centering_metrics["sc_support_aligned"] == 0
    with pytest.raises(ValueError, match="rollout_log_probs"):
        loss_fn(lp, lp, lp)
    assert loss_fn.last_score_centering_metrics == {}


def test_reference_kl_and_diagnostics_use_full_policy_and_masked_head_masses(monkeypatch):
    trainer = _actor_trainer(monkeypatch, dynamic_batch=False, token_level_loss=True)
    trainer.args.actor.entropy_coef = None
    trainer.actor_loss_fn = PolicyLoss(score_centering=True, score_centering_ppo_clip=True)
    batch = trainer.replay_buffer[0]
    logits = torch.tensor([0.2, 0.3, 0.5]).log().expand(2, 3, 3).clone().requires_grad_()
    lp = logits.log_softmax(-1)
    sampled = lp[..., 0]
    trainer.actor.side_effect = None
    trainer.actor.return_value = (sampled, SimpleNamespace(action_top_log_probs=lp[..., :2]))
    batch.action_log_probs = sampled.detach() - 0.1
    batch.base_action_log_probs = sampled.detach() - 0.4
    batch.advantages.zero_()  # Isolate the KL gradient in the combined loss.
    batch.rollout_support_complete = torch.tensor([[True, False, True], [False, True, True]])
    batch.rollout_top_ids = torch.arange(2).view(1, 2, 1).expand(2, 2, 3)
    batch.rollout_top_log_probs = torch.where(
        batch.rollout_support_complete[:, None, :],
        torch.tensor([1.0, 0.0]).log().view(1, 2, 1),
        torch.tensor([0.4, 0.2]).log().view(1, 2, 1),
    )
    batch.rollout_log_probs = batch.rollout_top_log_probs[:, 0]
    result = trainer.training_step(batch, kl_ctl=0.25, step=0, loss_batch_info={"batch_num_tokens": 4, "dp_size": 1})
    loss = trainer.strategy.backward.call_args.args[0]
    expected = 0.25 * (sampled - batch.base_action_log_probs)[batch.action_mask.bool()].mean()
    torch.testing.assert_close(loss, expected)
    grads = [torch.autograd.grad(value, logits, retain_graph=True)[0] for value in (loss, expected)]
    torch.testing.assert_close(*grads)
    metrics = {
        "kl": 0.4,
        "vllm_kl": 0.5 * math.log(0.4) - math.log(0.2) + 0.1,
        "sc_support_aligned": 0.5,
        "sc_sampler_head_mass": 0.8,
        "sc_sampler_tail_mass": 0.2,
        "sc_train_head_mass": 0.35,
        "sc_policy_head_mass": 0.35,
    }
    for key, value in metrics.items():
        torch.testing.assert_close(batch.info[key], torch.tensor(value))
        assert not batch.info[key].requires_grad
        assert result["metrics"][key] == batch.info[key]
        assert result["weights"][key] == "token"


def test_support_flags_follow_steps_through_replay():
    long, short = _make_experience(1, 4), _make_experience(2, 2)
    assert short.rollout_support_complete is None
    long.rollout_support_complete = torch.tensor([[True, False, True]])
    short.rollout_support_complete = torch.tensor([[True]])
    batch = long.concat_experiences([long, short], pad_token_id=9)
    expected = torch.tensor([[True, False, True], [True, False, False]])
    torch.testing.assert_close(batch.rollout_support_complete, expected)
    items = _experience_module.remove_padding_in_sequences(_experience_module.split_experience_batch(batch))
    for item, original in zip(items, [long, short]):
        torch.testing.assert_close(item.rollout_support_complete, original.rollout_support_complete[0])
    torch.testing.assert_close(_experience_module.make_experience_batch(items).rollout_support_complete, expected)


HEAD = ["--algo.advantage.score_centering_top_k", "8"]
BYPASS = ["--algo.advantage.score_centering_ppo_clip"]
EPOCHS = ["--train.max_epochs", "3"]


def test_cli_accepts_ring_and_multi_epoch_bypass(monkeypatch):
    args = _validate(BASE + HEAD + ["--ds.ring_attn_size", "2"], monkeypatch)
    assert args.ds.packing_samples and not args.algo.advantage.score_centering_ppo_clip
    args = _validate(BASE + HEAD + BYPASS + EPOCHS, monkeypatch)
    assert args.train.max_epochs == 3 and args.algo.advantage.score_centering_ppo_clip


@pytest.mark.parametrize(
    "flags,error",
    [
        (HEAD + EPOCHS, "max_epochs"),
        (BYPASS, "score_centering_top_k"),
        (HEAD + BYPASS + ["--algo.advantage.is_correction_level", "token"], "is_correction_level"),
        (HEAD + BYPASS + ["--actor.policy_loss_type", "gspo"], "policy_loss_type"),
        (HEAD + BYPASS + ["--rollout.top_p", "0.9"], "top_p"),
        (HEAD + ["--rollout.temperature", "0"], "temperature"),
    ],
)
def test_cli_rejects_invalid_centering_combinations(monkeypatch, flags, error):
    with pytest.raises(AssertionError, match=error):
        _validate(BASE + flags, monkeypatch)
