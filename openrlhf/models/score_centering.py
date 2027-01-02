"""Score centering for off-policy REINFORCE and PPO (https://arxiv.org/abs/2609.20807).

Rollouts come from the sampler ``q`` (vLLM); the gradient is taken under the trained policy ``p``.
Instead of reweighting by ``p/q``, subtract the sampler's expected score over its top-k head ``H``::

    L = -A * ( f(p_y/q_y) log p_y  -  sum_{v in H} sg[ q_v f(p_v/q_v) - alpha p_v ] log p_v )
    alpha = rho * f(1/rho),   rho = (1 - sum_H q) / (1 - sum_H p)

``rho`` models the tail of ``q`` as rescaled ``p``. ``f`` is the per-token importance weight:
1 for vanilla score centering, clipped / masked for TIS and MIS (Eq. 14), or the
advantage-dependent gradient weight for PPO-Clip against the rollout sampler.
``E_q[grad L] = 0`` for any ``f`` once ``H`` covers the vocabulary.
"""

import math
from collections.abc import Callable

import torch


def importance_weights(ratio: torch.Tensor, mode: str = "none", low=None, high=None) -> torch.Tensor:
    """``f(ratio)`` named like ``--algo.advantage.is_correction_mode``: none -> 1,
    clip -> clamp(r, low, high), mask -> r if low <= r <= high else 0."""
    if mode == "none":
        return torch.ones_like(ratio)
    if mode == "clip":
        return ratio.clamp(min=low, max=high)
    if mode == "mask":
        return torch.where((ratio >= low) & (ratio <= high), ratio, torch.zeros_like(ratio))
    raise ValueError(f"unknown importance weight mode {mode!r}")


def score_centering_weight_fn(
    mode: str = "none", low=None, high=None, *, weight_fn: Callable[..., torch.Tensor] | None = None
) -> Callable[..., torch.Tensor]:
    """Use either a custom weight or the token IS rule with the same signature."""
    if weight_fn is not None:
        if mode != "none" or low is not None or high is not None:
            raise ValueError("weight_fn cannot be combined with mode, low or high")
        return weight_fn
    if mode not in {"none", "clip", "mask"}:
        raise ValueError(f"unknown importance weight mode {mode!r}")
    return lambda ratio, advantage=None: importance_weights(ratio, mode, low, high)


def score_centering_ppo_clip_weight_fn(
    clip_eps_low: float, clip_eps_high: float, dual_clip: float | None = None
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Return the multiplier of -A in the clipped surrogate's derivative w.r.t. log p."""
    if not (clip_eps_low >= 0 and clip_eps_high >= 0):
        raise ValueError("clip_eps_low and clip_eps_high must be non-negative")
    if dual_clip is not None and not dual_clip > 1.0:
        raise ValueError("dual_clip must be greater than 1")

    clamp_lower, clamp_upper = math.exp(-20.0), math.exp(20.0)
    positive_upper = min(1 + clip_eps_high, clamp_upper)
    negative_lower = max(1 - clip_eps_low, clamp_lower)
    negative_upper = clamp_upper if dual_clip is None else min(dual_clip, clamp_upper)

    def weight_fn(ratio, advantage):
        if advantage is None:
            raise ValueError("PPO-Clip score centering requires advantages")
        negative = advantage < 0
        kept = torch.where(
            negative,
            (ratio >= negative_lower) & (ratio <= negative_upper),
            (ratio >= clamp_lower) & (ratio <= positive_upper),
        )
        weight = torch.where(kept, ratio, 0.0)
        if dual_clip is not None:
            # At a tie torch.max splits the gradient with the constant dual-clip branch.
            weight = torch.where(negative & (ratio == dual_clip), weight / 2, weight)
        return weight

    return weight_fn


def score_centering_correction(
    policy_head_log_probs: torch.Tensor,
    sampler_head_log_probs: torch.Tensor,
    *,
    mode: str = "none",
    low=None,
    high=None,
    eps: float = 1e-6,
    weight_fn: Callable[..., torch.Tensor] | None = None,
    advantages: torch.Tensor | None = None,
    return_masses: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The head term ``sum_H sg[q_v f(p_v/q_v) - alpha p_v] log p_v`` from ``[..., k]`` log-probs of the
    sampler's top-k ids under the trained policy (the only differentiable input) and under the sampler,
    both normalised over the full vocabulary. The loss adds ``advantages * correction``. Tail masses are
    floored at ``eps`` (paper App. A.3) so ``rho`` stays finite when the head covers everything."""
    if advantages is not None and advantages.shape != policy_head_log_probs.shape[:-1]:
        raise ValueError("advantages must match the leading dimensions of policy_head_log_probs")
    weight_fn = score_centering_weight_fn(mode, low, high, weight_fn=weight_fn)
    # Rounding a double ratio to float can move a candidate across a clipping boundary.
    dtype = torch.promote_types(policy_head_log_probs.dtype, torch.float32)
    policy_lp = policy_head_log_probs.to(dtype)
    with torch.no_grad():
        sampler_lp = sampler_head_log_probs.to(dtype)
        in_support = sampler_lp.isfinite()
        p = policy_lp.exp()
        q = torch.where(in_support, sampler_lp.exp(), 0.0)
        p_mass, q_mass = p.sum(-1), q.sum(-1)
        rho = (1 - q_mass).clamp_min(eps) / (1 - p_mass).clamp_min(eps)
        alpha = rho * weight_fn(rho.reciprocal(), advantages)
        head_ratio = torch.where(in_support, (policy_lp - sampler_lp).exp(), 1.0)
        head_adv = None if advantages is None else advantages.unsqueeze(-1)
        head_weights = torch.where(in_support, weight_fn(head_ratio, head_adv), 0.0)
        residual = q * head_weights - alpha.unsqueeze(-1) * p
    correction = (residual * policy_lp).sum(-1)
    return (correction, q_mass, p_mass) if return_masses else correction


def score_centering_support_correction(
    policy_head_log_probs: torch.Tensor,
    sampler_head_log_probs: torch.Tensor,
    *,
    mode: str = "none",
    low=None,
    high=None,
    weight_fn: Callable[..., torch.Tensor] | None = None,
    advantages: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Center on verified sampler support S and return the differentiable log p(S) and sampler mass."""
    if advantages is not None and advantages.shape != policy_head_log_probs.shape[:-1]:
        raise ValueError("advantages must match the leading dimensions of policy_head_log_probs")
    weight_fn = score_centering_weight_fn(mode, low, high, weight_fn=weight_fn)
    dtype = torch.promote_types(policy_head_log_probs.dtype, torch.float32)
    sampler_lp = sampler_head_log_probs.to(dtype)
    in_support = sampler_lp.isfinite()
    if not in_support.any(dim=-1).all():
        raise ValueError("each complete support must contain a finite sampler log-probability")

    policy_lp = policy_head_log_probs.to(dtype).masked_fill(~in_support, -math.inf)
    log_support_mass = policy_lp.logsumexp(-1)
    support_lp = (policy_lp - log_support_mass.unsqueeze(-1)).masked_fill(~in_support, 0.0)
    with torch.no_grad():
        q = torch.where(in_support, sampler_lp.exp(), 0.0)
        ratio = torch.where(in_support, (support_lp - sampler_lp).exp(), 1.0)
        head_adv = None if advantages is None else advantages.unsqueeze(-1)
        weighted = q * torch.where(in_support, weight_fn(ratio, head_adv), 0.0)
        residual = weighted - weighted.sum(-1, keepdim=True) * support_lp.exp() * in_support
    return (residual * support_lp).sum(-1), log_support_mass, q.sum(-1)


def score_centering_auto_correction(
    policy_head_log_probs: torch.Tensor,
    sampler_head_log_probs: torch.Tensor,
    support_complete: torch.Tensor,
    *,
    mode: str = "none",
    low=None,
    high=None,
    weight_fn: Callable[..., torch.Tensor] | None = None,
    advantages: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return correction, sampled-score shift and both head masses, aligning only verified rows."""
    if support_complete.dtype != torch.bool or support_complete.shape != policy_head_log_probs.shape[:-1]:
        raise ValueError("support_complete must be boolean and match the leading dimensions of policy_head_log_probs")
    weight_fn = score_centering_weight_fn(mode, low, high, weight_fn=weight_fn)

    # Both branches participate in backward. Give each unused row a finite distribution
    # so an empty support or undefined ratio cannot leak NaNs through torch.where.
    complete = support_complete.unsqueeze(-1)
    uniform = -math.log(sampler_head_log_probs.shape[-1])
    safe_approx_sampler = torch.where(complete, uniform, sampler_head_log_probs)
    safe_support_sampler = torch.where(complete, sampler_head_log_probs, uniform)
    approx, q_mass, p_mass = score_centering_correction(
        policy_head_log_probs,
        safe_approx_sampler,
        weight_fn=weight_fn,
        advantages=advantages,
        eps=eps,
        return_masses=True,
    )
    aligned, log_support_mass, support_q_mass = score_centering_support_correction(
        policy_head_log_probs, safe_support_sampler, weight_fn=weight_fn, advantages=advantages
    )
    return (
        torch.where(support_complete, aligned, approx),
        torch.where(support_complete, log_support_mass, 0.0),
        torch.where(support_complete, support_q_mass, q_mass),
        torch.where(support_complete, log_support_mass.detach().exp(), p_mass),
    )
