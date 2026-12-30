import importlib.util
import math
import sys
import types
from pathlib import Path

import pytest
import torch

_TEST_PACKAGE = "_openrlhf_loss_test"


def _load_loss_module():
    root = Path(__file__).resolve().parents[1]
    models_dir = root / "openrlhf" / "models"

    pkg = types.ModuleType(_TEST_PACKAGE)
    pkg.__path__ = [str(models_dir)]
    sys.modules[_TEST_PACKAGE] = pkg

    for name in ("utils", "loss"):
        spec = importlib.util.spec_from_file_location(f"{_TEST_PACKAGE}.{name}", models_dir / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[f"{_TEST_PACKAGE}.{name}"] = module
        spec.loader.exec_module(module)

    return sys.modules[f"{_TEST_PACKAGE}.loss"]


def _load_loss_utils_module():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "openrlhf.utils.loss_utils", root / "openrlhf" / "utils" / "loss_utils.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["openrlhf.utils.loss_utils"] = module
    spec.loader.exec_module(module)
    return module


_loss_module = _load_loss_module()
_loss_utils_module = _load_loss_utils_module()
PolicyLoss = _loss_module.PolicyLoss
aggregate_loss = _loss_module.aggregate_loss
compute_approx_kl = sys.modules[f"{_TEST_PACKAGE}.utils"].compute_approx_kl
get_loss_batch_info = _loss_utils_module.get_loss_batch_info
iter_grad_accum_global_norm = _loss_utils_module.iter_grad_accum_global_norm


def test_token_mean_aggregation_matches_verl_dp_average():
    loss = torch.tensor([[1.0, 2.0, 0.0], [3.0, 4.0, 5.0], [7.0, 0.0, 0.0]])
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [1.0, 0.0, 0.0]])

    global_token_mean = aggregate_loss(loss, mask)
    batch_num_tokens = mask.sum()

    rank0 = aggregate_loss(loss[:2], mask[:2], dp_size=2, batch_num_tokens=batch_num_tokens)
    rank1 = aggregate_loss(loss[2:], mask[2:], dp_size=2, batch_num_tokens=batch_num_tokens)

    # DeepSpeed/DDP averages gradients across DP ranks; verl compensates by multiplying by dp_size.
    assert torch.allclose((rank0 + rank1) / 2, global_token_mean)


def test_seq_mean_token_mean_aggregation_matches_verl_dp_average():
    loss = torch.tensor([[1.0, 3.0, 9.0], [2.0, 4.0, 0.0], [8.0, 0.0, 0.0]])
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])

    global_seq_mean = aggregate_loss(loss, mask, token_level_loss=False)
    global_batch_size = torch.tensor(3.0)

    rank0 = aggregate_loss(
        loss[:2],
        mask[:2],
        token_level_loss=False,
        dp_size=2,
        global_batch_size=global_batch_size,
    )
    rank1 = aggregate_loss(
        loss[2:],
        mask[2:],
        token_level_loss=False,
        dp_size=2,
        global_batch_size=global_batch_size,
    )

    assert torch.allclose((rank0 + rank1) / 2, global_seq_mean)


def test_loss_batch_info_excludes_fully_masked_sequences():
    loss = torch.tensor([[1.0, 3.0], [5.0, 7.0]])
    mask = torch.tensor([[1.0, 1.0], [0.0, 0.0]])

    info = get_loss_batch_info(strategy=object(), loss_mask=mask)
    seq_loss = aggregate_loss(loss, mask, token_level_loss=False, **info)

    assert info["global_batch_size"].item() == 1.0
    assert torch.allclose(seq_loss, torch.tensor(2.0))


def test_policy_loss_token_mean_aggregation_matches_full_batch():
    log_probs = torch.tensor([[-0.20, -0.40, -0.10], [-0.70, -0.30, -0.20], [-0.60, -0.10, -0.50]])
    old_log_probs = log_probs.detach() - torch.tensor([[0.03, -0.04, 0.01], [0.02, 0.05, -0.03], [0.04, 0.0, -0.02]])
    advantages = torch.tensor([[1.0, -0.5, 0.0], [0.3, -1.2, 0.5], [1.5, 0.0, -0.7]])
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [1.0, 0.0, 1.0]])

    loss_fn = PolicyLoss(clip_eps_low=0.2, clip_eps_high=0.2)
    full_loss, *_ = loss_fn(log_probs, old_log_probs, advantages, action_mask=mask)
    batch_num_tokens = mask.sum()

    rank0_loss, *_ = loss_fn(
        log_probs[:2],
        old_log_probs[:2],
        advantages[:2],
        action_mask=mask[:2],
        dp_size=2,
        batch_num_tokens=batch_num_tokens,
    )
    rank1_loss, *_ = loss_fn(
        log_probs[2:],
        old_log_probs[2:],
        advantages[2:],
        action_mask=mask[2:],
        dp_size=2,
        batch_num_tokens=batch_num_tokens,
    )

    assert torch.allclose((rank0_loss + rank1_loss) / 2, full_loss)


def test_policy_kl_metric_uses_policy_ratio_when_vllm_correction_is_enabled():
    log_probs = torch.tensor([[-0.2, -0.4]])
    old_log_probs = torch.tensor([[-0.3, -0.1]])
    rollout_log_probs = torch.tensor([[-1.3, -1.1]])
    advantages = torch.ones_like(log_probs)
    mask = torch.ones_like(log_probs)

    loss_fn = PolicyLoss(is_correction_level="token", is_correction_mode="clip", is_correction_threshold=[0.1, 10.0])
    _, _, ppo_kl, vllm_kl, _ = loss_fn(
        log_probs,
        old_log_probs,
        advantages,
        action_mask=mask,
        rollout_log_probs=rollout_log_probs,
    )

    assert torch.allclose(ppo_kl, (old_log_probs - log_probs).mean())
    assert torch.allclose(vllm_kl, (rollout_log_probs - old_log_probs).mean())


def test_icepop_filters_overflowing_ratio_without_nan():
    log_probs = torch.zeros((1, 2), requires_grad=True)
    loss_fn = PolicyLoss(is_correction_level="token", is_correction_mode="mask", is_correction_threshold=[0.5, 5.0])
    loss, *_ = loss_fn(
        log_probs,
        torch.zeros_like(log_probs),
        torch.ones_like(log_probs),
        action_mask=torch.ones_like(log_probs),
        rollout_log_probs=torch.tensor([[-1000.0, 0.0]]),
    )
    loss.backward()

    assert torch.allclose(loss, torch.tensor(-0.5))
    assert torch.isfinite(log_probs.grad).all()
    assert log_probs.grad[0, 0] == 0


def test_grad_accum_global_norm_matches_global_token_mean_over_window():
    # Two micro-batches in one optimizer-step window (gas=2) with UNEVEN token counts.
    mb0 = torch.tensor([[1.0, 2.0, 0.0]])  # 2 tokens
    mask0 = torch.tensor([[1.0, 1.0, 0.0]])
    mb1 = torch.tensor([[3.0, 4.0, 5.0], [6.0, 7.0, 0.0]])  # 5 tokens
    mask1 = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]])
    gas = 2

    # Reference: a single per-token mean over the whole optimizer step (global token count).
    n_global = mask0.sum() + mask1.sum()  # 7
    expected = ((mb0 * mask0).sum() + (mb1 * mask1).sum()) / n_global

    # Emulate the grad-accum path: each micro-batch is normalized by the SAME window-global
    # count (folded by gas via the helper), and DeepSpeed scales each backward loss by 1/gas;
    # the accumulated gradient is proportional to the sum of the scaled losses.
    items = [(mb0, mask0), (mb1, mask1)]
    masks = {id(mb0): mask0, id(mb1): mask1}
    emitted = list(
        iter_grad_accum_global_norm(
            items, strategy=object(), accumulated_gradient=gas, mask_fn=lambda it: masks[id(it[0])]
        )
    )
    assert len(emitted) == 2
    accumulated = 0.0
    for (loss_mat, loss_mask), info in emitted:
        # window-global count, folded by gas
        assert torch.allclose(info["batch_num_tokens"], n_global / gas)
        per_mb = aggregate_loss(loss_mat, loss_mask, **{k: v for k, v in info.items() if k != "global_batch_size"})
        accumulated = accumulated + per_mb / gas  # DeepSpeed _scale_loss_by_gas
    assert torch.allclose(accumulated, expected)


def test_grad_accum_global_norm_differs_from_per_microbatch_when_uneven():
    # Sanity: the OLD per-micro-batch normalization (mean of per-mb token-means) does NOT
    # equal the global token-mean when token counts are uneven -> confirms the fix matters.
    mb0 = torch.tensor([[1.0, 2.0, 0.0]])
    mask0 = torch.tensor([[1.0, 1.0, 0.0]])
    mb1 = torch.tensor([[3.0, 4.0, 5.0], [6.0, 7.0, 0.0]])
    mask1 = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]])

    global_mean = ((mb0 * mask0).sum() + (mb1 * mask1).sum()) / (mask0.sum() + mask1.sum())
    per_mb = (aggregate_loss(mb0, mask0) + aggregate_loss(mb1, mask1)) / 2
    assert not torch.allclose(per_mb, global_mean)


def test_policy_kl_metric_is_not_clamped():
    log_probs = torch.tensor([[100.0]])
    old_log_probs = torch.zeros_like(log_probs)
    advantages = torch.ones_like(log_probs)
    mask = torch.ones_like(log_probs)

    _, _, ppo_kl, _, _ = PolicyLoss()(log_probs, old_log_probs, advantages, action_mask=mask)

    assert torch.allclose(ppo_kl, (old_log_probs - log_probs).mean())


def test_seq_mask_gates_on_the_per_sequence_geometric_mean_ratio():
    # Row 0: token ratios e^1 and e^-1 (geometric mean 1) -> kept, each token weighted by its own ratio.
    # Row 1: geometric mean e^2 > 5 -> the whole sequence is dropped.
    logp = torch.zeros(2, 2)
    rollout = torch.tensor([[-1.0, 1.0], [-2.0, -2.0]])
    loss_fn = PolicyLoss(is_correction_level="seq", is_correction_threshold=[0.5, 5.0])
    loss, _, _, _, filt = loss_fn(
        logp, logp, torch.ones(2, 2), action_mask=torch.ones(2, 2), rollout_log_probs=rollout
    )
    torch.testing.assert_close(loss, -torch.tensor([1.0, -1.0]).exp().sum() / 4)
    torch.testing.assert_close(filt, torch.tensor([0.0, 1.0]))  # one flag per sequence


def test_binary_kl_trust_region_masks_tokens_and_sequences():
    # On-policy PPO ratio (old == logp) so the surrogate is the REINFORCE gradient. Token 0 is far off
    # the behavior policy (mu=1/3, pi=1), token 1 matches it (mu=pi=1/2). Token-level binary_kl drops
    # token 0 and keeps token 1 with IS weight 1: loss = -(0 + 1) / 2. Seq-level (FlashREINFORCE) drops
    # the whole sequence on its mean KL.
    logp = torch.tensor([[0.0, math.log(0.5)]])
    mu = torch.tensor([[-math.log(3.0), math.log(0.5)]])
    adv, mask = torch.ones(1, 2), torch.ones(1, 2)
    tok = PolicyLoss(is_correction_level="token", is_correction_gating="binary_kl", is_correction_threshold=[0, 0.05])
    loss, _, _, _, filt = tok(logp, logp, adv, action_mask=mask, rollout_log_probs=mu)
    torch.testing.assert_close(loss, torch.tensor(-0.5))
    torch.testing.assert_close(filt, torch.tensor(0.5))
    seq = PolicyLoss(is_correction_level="seq", is_correction_gating="binary_kl", is_correction_threshold=[0, 3e-3])
    loss, _, _, _, filt = seq(logp, logp, adv, action_mask=mask, rollout_log_probs=mu)
    torch.testing.assert_close(loss, torch.tensor(0.0))
    torch.testing.assert_close(filt, torch.tensor([1.0]))
    # Two-sided: pi << mu on the sampled token is dropped just the same.
    _, _, _, _, filt = seq(mu, mu, adv, action_mask=mask, rollout_log_probs=logp)
    torch.testing.assert_close(filt, torch.tensor([1.0]))
    # A tiny mismatch (pi=0.5 vs mu=0.505, binary KL ~5e-5) stays inside delta=3e-3.
    close = torch.full((1, 2), math.log(0.5))
    _, _, _, _, filt = seq(close, close, adv, action_mask=mask, rollout_log_probs=torch.full((1, 2), math.log(0.505)))
    torch.testing.assert_close(filt, torch.tensor([0.0]))


def test_tv_trust_region_masks_by_sampled_token_probability_gap():
    # |pi - mu| on the sampled token: 0.6 vs 0.5 -> 0.1 > 0.05 dropped; 0.52 vs 0.5 kept with IS weight 0.52/0.5.
    logp = torch.tensor([[math.log(0.6), math.log(0.52)]])
    mu = torch.full((1, 2), math.log(0.5))
    loss_fn = PolicyLoss(is_correction_level="token", is_correction_gating="tv", is_correction_threshold=[0, 0.05])
    loss, _, _, _, filt = loss_fn(logp, logp, torch.ones(1, 2), action_mask=torch.ones(1, 2), rollout_log_probs=mu)
    torch.testing.assert_close(filt, torch.tensor(0.5))
    torch.testing.assert_close(loss, torch.tensor(-(0.52 / 0.5) / 2))


def test_invalid_is_correction_combinations_are_rejected():
    for kw in (
        dict(is_correction_level="seq", is_correction_mode="clip"),
        dict(is_correction_level="token", is_correction_mode="clip", is_correction_gating="binary_kl"),
        dict(is_correction_level="token", is_correction_gating="kl"),
        dict(is_correction_level="geo"),
    ):
        with pytest.raises(ValueError):
            PolicyLoss(is_correction_threshold=[0, 0.05], **kw)
    with pytest.raises(ValueError, match="upper bound only"):  # the ratio band [0.5, 5] would reject everything
        PolicyLoss(is_correction_level="seq", is_correction_gating="binary_kl", is_correction_threshold=[0.5, 5.0])


def test_seq_mean_token_mean_weighs_every_sequence_the_same():
    # Two rows of unequal length: loss = -(A0 + A1) / 2, gradient -A_i / (T_i * B) per token.
    logp = torch.full((2, 2), -0.6931, requires_grad=True)
    mask = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
    adv = torch.tensor([[2.0, 2.0], [1.0, 0.0]])
    loss, *_ = PolicyLoss(token_level_loss=False)(logp, logp.detach(), adv, action_mask=mask)
    torch.testing.assert_close(loss, torch.tensor(-1.5))
    loss.backward()
    torch.testing.assert_close(logp.grad, torch.tensor([[-0.5, -0.5], [-0.5, 0.0]]))


def test_reinforce_k_flags_reproduce_the_paper_loss():
    # REINFORCE-K is a composition of flags (examples/scripts/train_reinforce_k_ray_agent_async.sh):
    # unclipped token-level IS with seq-mean-token-mean, plus the k2 KL loss against the rollout
    # log-probs (--algo.kl.ref rollout). Its value and gradient must equal the paper's loss.
    torch.manual_seed(0)
    beta = 1e-3
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    logp = (-torch.rand(3, 4)).requires_grad_(True)
    logq = logp.detach() + 0.3 * torch.randn(3, 4)  # what vLLM returned for the sampled tokens
    adv = torch.randn(3, 1)

    log_w = (logp - logq).masked_fill(mask == 0, 0.0)
    pg = ((-adv * log_w.exp() * mask).sum(1) / mask.sum(1)).mean()
    expected = pg + beta * (0.5 * log_w**2).sum() / mask.sum()

    loss_fn = PolicyLoss(
        token_level_loss=False, is_correction_level="token", is_correction_threshold=[0.0, float("inf")]
    )
    # One optimizer step per rollout batch: the old log-probs are the current ones, so the PPO ratio is 1.
    actor_loss, _, _, _, is_filter_ratio = loss_fn(
        logp, logp.detach(), adv.expand_as(mask), action_mask=mask, rollout_log_probs=logq
    )
    loss = actor_loss + beta * aggregate_loss(compute_approx_kl(logp, logq, kl_estimator="k2"), mask)

    assert is_filter_ratio == 0  # a threshold of inf masks nothing
    torch.testing.assert_close(loss, expected)
    (grad,) = torch.autograd.grad(loss, logp, retain_graph=True)
    (expected_grad,) = torch.autograd.grad(expected, logp)
    torch.testing.assert_close(grad, expected_grad)


def _large_log_ratio_batch(advantage_sign=1.0):
    """One sequence with a huge log ratio, one ordinary sequence, in the same batch.

    ``advantage_sign`` flips the advantage of the overflowing sequence: with a positive
    advantage the inf lands in surr1, with a negative one it lands in the clipped surr2
    comparison instead, and both must stay finite.
    """
    log_probs = torch.tensor([[100.0, 100.0], [-0.2, -0.4]], requires_grad=True)
    old_log_probs = torch.tensor([[0.0, 0.0], [-0.3, -0.1]])
    advantages = torch.tensor([[advantage_sign, advantage_sign], [0.5, -0.5]])
    mask = torch.ones(2, 2)
    return log_probs, old_log_probs, advantages, mask


@pytest.mark.parametrize("advantage_sign", [1.0, -1.0])
@pytest.mark.parametrize("policy_loss_type", ["ppo", "gspo"])
def test_large_log_ratio_keeps_the_gradient_finite(policy_loss_type, advantage_sign):
    """exp() of the importance ratio must be bounded for every policy loss type.

    gspo used to clamp a variable it then ignored and exponentiate the unclamped
    sequence mean instead, so a sequence with a large log ratio produced an inf ratio.
    torch.min in the clipped objective then turned that into 0 * inf = nan in the
    backward pass.
    """
    log_probs, old_log_probs, advantages, mask = _large_log_ratio_batch(advantage_sign)

    loss, *_ = PolicyLoss(policy_loss_type=policy_loss_type)(log_probs, old_log_probs, advantages, action_mask=mask)
    loss.backward()

    assert torch.isfinite(loss), f"{policy_loss_type} loss is not finite"
    assert torch.isfinite(log_probs.grad).all(), f"{policy_loss_type} gradient is not finite: {log_probs.grad}"


@pytest.mark.parametrize("advantage_sign", [1.0, -1.0])
@pytest.mark.parametrize("policy_loss_type", ["ppo", "gspo"])
def test_large_log_ratio_does_not_poison_shared_parameters(policy_loss_type, advantage_sign):
    """One bad sequence must not nan the update for the whole batch.

    Every sequence is produced by the same actor weights, so a nan confined to one
    sequence's slice of ``log_probs`` still reaches every parameter gradient. This models
    that with a single shared scalar.
    """
    weight = torch.ones(1, requires_grad=True)
    base_log_probs, old_log_probs, advantages, mask = _large_log_ratio_batch(advantage_sign)
    log_probs = base_log_probs.detach() * weight

    loss, *_ = PolicyLoss(policy_loss_type=policy_loss_type)(log_probs, old_log_probs, advantages, action_mask=mask)
    loss.backward()

    assert torch.isfinite(weight.grad).all(), f"{policy_loss_type} poisoned the shared gradient: {weight.grad}"


def test_gspo_ratio_matches_the_unclamped_sequence_mean_in_normal_range():
    """The bound must not perturb ratios that were already representable."""
    log_probs = torch.tensor([[-0.2, -0.4], [-0.7, -0.3]])
    old_log_probs = torch.tensor([[-0.3, -0.1], [-0.5, -0.2]])
    advantages = torch.ones_like(log_probs)
    mask = torch.tensor([[1.0, 1.0], [1.0, 0.0]])

    loss, *_ = PolicyLoss(policy_loss_type="gspo", clip_eps_low=10.0, clip_eps_high=10.0)(
        log_probs, old_log_probs, advantages, action_mask=mask
    )

    seq_log_ratio = ((log_probs - old_log_probs) * mask).sum(dim=-1) / mask.sum(dim=-1)
    expected_ratio = seq_log_ratio.exp().unsqueeze(-1) * mask
    # clip_eps is wide enough that neither surrogate is clipped here.
    per_token_loss = -expected_ratio * advantages
    # token_level_loss is forced off for gspo: per-sequence token mean, then mean over
    # the sequences that have at least one token.
    seq_loss = (per_token_loss * mask).sum(dim=-1) / (mask.sum(dim=-1) + 1e-8)
    expected = seq_loss.mean()

    assert torch.allclose(loss, expected)


def test_gspo_rollout_log_probs_branch_keeps_the_gradient_finite():
    """With IS correction on, gspo exponentiates log_probs - rollout_log_probs instead.

    That is the comparison between two engines' logprobs, which is where large log ratios
    show up in practice, so the bound has to cover this branch as well. The train and old
    logprobs agree here; only the rollout logprobs are far off.
    """
    log_probs = torch.tensor([[-0.2, -0.4], [-0.7, -0.3]], requires_grad=True)
    old_log_probs = log_probs.detach().clone()
    rollout_log_probs = torch.tensor([[-100.0, -100.0], [-0.6, -0.2]])
    advantages = torch.tensor([[1.0, 1.0], [0.5, -0.5]])
    mask = torch.ones(2, 2)

    loss, *_ = PolicyLoss(policy_loss_type="gspo", is_correction_level="token")(
        log_probs, old_log_probs, advantages, action_mask=mask, rollout_log_probs=rollout_log_probs
    )
    loss.backward()

    assert torch.isfinite(loss), "gspo rollout-branch loss is not finite"
    assert torch.isfinite(log_probs.grad).all(), f"gspo rollout-branch gradient is not finite: {log_probs.grad}"


def test_gspo_cancelling_token_log_ratios_still_give_ratio_one():
    """The bound applies to the sequence mean, so tokens that cancel are untouched.

    Token log ratios of +100 and -100 have a sequence mean of 0, so the importance ratio
    is exactly 1 and the objective is unclipped. Clamping each token first would also give
    1 here, but a mean of 20 from [100, -60] would not, which the assertion below pins.
    """
    log_probs = torch.tensor([[100.0, -100.0]], requires_grad=True)
    old_log_probs = torch.zeros(1, 2)
    advantages = torch.ones(1, 2)
    mask = torch.ones(1, 2)

    loss, clip_ratio, *_ = PolicyLoss(policy_loss_type="gspo")(log_probs, old_log_probs, advantages, action_mask=mask)
    loss.backward()

    # ratio == 1 with advantage 1 gives a per-sequence loss of exactly -1 and no clipping.
    assert torch.allclose(loss, torch.tensor(-1.0))
    assert clip_ratio == 0
    # d ratio / d log_probs[i] = ratio / T = 1 / 2, and d loss / d ratio = -mean(advantages) = -1.
    assert torch.allclose(log_probs.grad, torch.full((1, 2), -0.5))

    # The mean is what is bounded: [100, -60] has mean 20, so the ratio is exp(20), not 1.
    skewed = torch.tensor([[100.0, -60.0]])
    loss_skewed, *_ = PolicyLoss(policy_loss_type="gspo", clip_eps_low=1e9, clip_eps_high=1e9)(
        skewed, old_log_probs, advantages, action_mask=mask
    )
    assert torch.allclose(loss_skewed, -torch.tensor(20.0).exp())
