import importlib.util
import math
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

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


def _discover_devices() -> list[str]:
    """CPU plus whichever accelerator torch.accelerator reports as available, by name -
    no hardcoded vendor list, so this picks up CUDA, XPU, ROCm, or any future backend
    torch.accelerator recognizes without this file needing to change."""
    devices = ["cpu"]
    if torch.accelerator.is_available():
        acc = torch.accelerator.current_accelerator(check_available=True)
        if acc is not None:
            devices.append(acc.type)
    return devices


DEVICES = _discover_devices()


def _synchronize(device: str):
    if device != "cpu":
        torch.accelerator.synchronize()


def _assert_on_device(device: str, *tensors):
    if device == "cpu":
        return
    for t in tensors:
        assert str(t.device).startswith(device), f"expected {device}, got {t.device}"


@pytest.mark.parametrize("device", DEVICES)
def test_token_mean_aggregation_matches_verl_dp_average(device):
    loss = torch.tensor([[1.0, 2.0, 0.0], [3.0, 4.0, 5.0], [7.0, 0.0, 0.0]], device=device)
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [1.0, 0.0, 0.0]], device=device)

    global_token_mean = aggregate_loss(loss, mask)
    batch_num_tokens = mask.sum()

    rank0 = aggregate_loss(loss[:2], mask[:2], dp_size=2, batch_num_tokens=batch_num_tokens)
    rank1 = aggregate_loss(loss[2:], mask[2:], dp_size=2, batch_num_tokens=batch_num_tokens)
    _synchronize(device)

    # DeepSpeed/DDP averages gradients across DP ranks; verl compensates by multiplying by dp_size.
    _assert_on_device(device, global_token_mean, rank0, rank1)
    assert torch.allclose((rank0 + rank1) / 2, global_token_mean)


@pytest.mark.parametrize("device", DEVICES)
def test_seq_mean_token_mean_aggregation_matches_verl_dp_average(device):
    loss = torch.tensor([[1.0, 3.0, 9.0], [2.0, 4.0, 0.0], [8.0, 0.0, 0.0]], device=device)
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 0.0, 0.0]], device=device)

    global_seq_mean = aggregate_loss(loss, mask, token_level_loss=False)
    global_batch_size = torch.tensor(3.0, device=device)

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
    _synchronize(device)

    _assert_on_device(device, global_seq_mean, rank0, rank1)
    assert torch.allclose((rank0 + rank1) / 2, global_seq_mean)


@pytest.mark.parametrize("device", DEVICES)
def test_loss_batch_info_excludes_fully_masked_sequences(device):
    loss = torch.tensor([[1.0, 3.0], [5.0, 7.0]], device=device)
    mask = torch.tensor([[1.0, 1.0], [0.0, 0.0]], device=device)

    info = get_loss_batch_info(strategy=object(), loss_mask=mask)
    seq_loss = aggregate_loss(loss, mask, token_level_loss=False, **info)
    _synchronize(device)

    _assert_on_device(device, seq_loss)
    assert info["global_batch_size"].item() == 1.0
    assert torch.allclose(seq_loss, torch.tensor(2.0, device=device))


@pytest.mark.parametrize("device", DEVICES)
def test_policy_loss_token_mean_aggregation_matches_full_batch(device):
    log_probs = torch.tensor([[-0.20, -0.40, -0.10], [-0.70, -0.30, -0.20], [-0.60, -0.10, -0.50]], device=device)
    old_log_probs = log_probs.detach() - torch.tensor(
        [[0.03, -0.04, 0.01], [0.02, 0.05, -0.03], [0.04, 0.0, -0.02]], device=device
    )
    advantages = torch.tensor([[1.0, -0.5, 0.0], [0.3, -1.2, 0.5], [1.5, 0.0, -0.7]], device=device)
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [1.0, 0.0, 1.0]], device=device)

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
    _synchronize(device)

    _assert_on_device(device, full_loss, rank0_loss, rank1_loss)
    assert torch.allclose((rank0_loss + rank1_loss) / 2, full_loss)


@pytest.mark.parametrize("device", DEVICES)
def test_policy_kl_metric_uses_policy_ratio_when_vllm_correction_is_enabled(device):
    log_probs = torch.tensor([[-0.2, -0.4]], device=device)
    old_log_probs = torch.tensor([[-0.3, -0.1]], device=device)
    rollout_log_probs = torch.tensor([[-1.3, -1.1]], device=device)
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
    _synchronize(device)

    _assert_on_device(device, ppo_kl, vllm_kl)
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


@pytest.mark.parametrize("device", DEVICES)
def test_grad_accum_global_norm_matches_global_token_mean_over_window(device):
    # Two micro-batches in one optimizer-step window (gas=2) with UNEVEN token counts.
    mb0 = torch.tensor([[1.0, 2.0, 0.0]], device=device)  # 2 tokens
    mask0 = torch.tensor([[1.0, 1.0, 0.0]], device=device)
    mb1 = torch.tensor([[3.0, 4.0, 5.0], [6.0, 7.0, 0.0]], device=device)  # 5 tokens
    mask1 = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]], device=device)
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
    _synchronize(device)
    assert torch.allclose(accumulated, expected)


@pytest.mark.parametrize("device", DEVICES)
def test_grad_accum_global_norm_differs_from_per_microbatch_when_uneven(device):
    # Sanity: the OLD per-micro-batch normalization (mean of per-mb token-means) does NOT
    # equal the global token-mean when token counts are uneven -> confirms the fix matters.
    mb0 = torch.tensor([[1.0, 2.0, 0.0]], device=device)
    mask0 = torch.tensor([[1.0, 1.0, 0.0]], device=device)
    mb1 = torch.tensor([[3.0, 4.0, 5.0], [6.0, 7.0, 0.0]], device=device)
    mask1 = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]], device=device)

    global_mean = ((mb0 * mask0).sum() + (mb1 * mask1).sum()) / (mask0.sum() + mask1.sum())
    per_mb = (aggregate_loss(mb0, mask0) + aggregate_loss(mb1, mask1)) / 2
    _synchronize(device)
    assert not torch.allclose(per_mb, global_mean)


@pytest.mark.parametrize("device", DEVICES)
def test_policy_kl_metric_is_not_clamped(device):
    log_probs = torch.tensor([[100.0]], device=device)
    old_log_probs = torch.zeros_like(log_probs)
    advantages = torch.ones_like(log_probs)
    mask = torch.ones_like(log_probs)

    _, _, ppo_kl, _, _ = PolicyLoss()(log_probs, old_log_probs, advantages, action_mask=mask)
    _synchronize(device)

    _assert_on_device(device, ppo_kl)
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


def _load_trainer(monkeypatch, name):
    """Load a Ray trainer module with its real losses, but without Ray, vLLM, or DeepSpeed."""
    root = Path(__file__).resolve().parents[1] / "openrlhf"
    for module in (
        "deepspeed",
        "ray",
        "vllm",
        "vllm.distributed",
        "vllm.distributed.weight_transfer",
        "vllm.distributed.weight_transfer.ipc_engine",
        "vllm.distributed.weight_transfer.nccl_engine",
        "vllm.utils",
        "vllm.utils.network_utils",
        "openrlhf.models",
        "openrlhf.trainer.ppo_utils",
        "openrlhf.trainer.ray",
        "openrlhf.trainer.ray.launcher",
        "openrlhf.utils",
        "openrlhf.utils.deepspeed",
        "openrlhf.utils.deepspeed.deepspeed_utils",
        "openrlhf.utils.distributed_util",
        "openrlhf.utils.logging_utils",
        "openrlhf.utils.utils",
        "openrlhf.utils.vlm_utils",
    ):
        monkeypatch.setitem(sys.modules, module, MagicMock())
    sys.modules["ray"].remote.side_effect = lambda obj=None, **_: (lambda cls: cls) if obj is None else obj
    sys.modules["vllm.distributed.weight_transfer"].WeightSource = object
    sys.modules["openrlhf.trainer.ray.launcher"].BaseModelActor = object
    for loss in ("PolicyLoss", "ValueLoss", "aggregate_loss"):
        setattr(sys.modules["openrlhf.models"], loss, getattr(_loss_module, loss))
    monkeypatch.setitem(sys.modules, "openrlhf.models.utils", sys.modules[f"{_TEST_PACKAGE}.utils"])
    monkeypatch.setitem(sys.modules, "openrlhf.utils.loss_utils", _loss_utils_module)

    for module, path in (
        ("openrlhf.trainer.ppo_utils.experience", root / "trainer" / "ppo_utils" / "experience.py"),
        (f"openrlhf.trainer.ray.{name}", root / "trainer" / "ray" / f"{name}.py"),
    ):
        spec = importlib.util.spec_from_file_location(module, path)
        loaded = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, module, loaded)
        spec.loader.exec_module(loaded)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    return loaded


class _ReplayBuffer(list):
    """Two micro-batches of one optimizer step."""

    sample_batch_size = 1
    collate_fn = staticmethod(lambda batch: batch[0])
    dynamic_batch_num_tokens = [5.0, 5.0]
    dynamic_global_batch_size = [3.0, 3.0]
    dynamic_sample_loss_scale = [2 / 3, 1 / 3]
    dynamic_optimizer_step = [0, 1]

    def setup_dynamic_batch(self, strategy):
        pass


def _trainer(monkeypatch, module_name, class_name, dynamic_batch, **attrs):
    module = _load_trainer(monkeypatch, module_name)
    trainer = getattr(module, class_name).__new__(getattr(module, class_name))
    trainer.args = types.SimpleNamespace(
        train=types.SimpleNamespace(dynamic_batch_enable=dynamic_batch),
        ds=types.SimpleNamespace(tensor_parallel_size=1),
        actor=types.SimpleNamespace(entropy_coef=0.0, aux_loss_coef=0.0),
        algo=types.SimpleNamespace(
            kl=types.SimpleNamespace(use_loss=True, init_coef=0.1, estimator="k1", unbiased_gradient=False, ref="base")
        ),
    )
    trainer.strategy = MagicMock(ring_attn_group=None, accumulated_gradient=2, ds_device_mesh=None)
    trainer.strategy.is_rank_0.return_value = False
    trainer.strategy.all_reduce.side_effect = lambda status: status
    trainer.strategy.get_grad_norm.return_value = 0.0
    trainer.max_epochs = 2
    trainer.aux_loss = False
    trainer.dataloader_pin_memory = False

    # Per-token values 1..5, in sequences of 3, 1, 1 and 0 tokens.
    batches = [
        (torch.tensor([[1.0, 2.0, 3.0], [4.0, 0.0, 0.0]]), torch.tensor([[1, 1, 1], [1, 0, 0]])),
        (torch.tensor([[5.0], [0.0]]), torch.tensor([[1], [0]])),
    ]
    trainer.replay_buffer = _ReplayBuffer(
        module.Experience(
            sequences=token_values,
            action_mask=mask,
            action_log_probs=torch.zeros_like(token_values),
            base_action_log_probs=-token_values,
            advantages=-token_values,
            values=torch.zeros_like(token_values),
            returns=token_values,
        )
        for token_values, mask in batches
    )
    for name, value in attrs.items():
        setattr(trainer, name, value)
    return trainer


def _actor_trainer(monkeypatch, dynamic_batch, token_level_loss):
    def actor(token_values, action_mask, **_):
        log_probs = torch.zeros_like(token_values, requires_grad=True)
        return log_probs, types.SimpleNamespace(entropy=2 * token_values)

    return _trainer(
        monkeypatch,
        "ppo_actor",
        "ActorPPOTrainer",
        dynamic_batch,
        actor=MagicMock(side_effect=actor),
        ema_model=None,
        actor_optim=None,
        actor_scheduler=MagicMock(**{"get_last_lr.return_value": [0.0]}),
        actor_loss_fn=PolicyLoss(token_level_loss=token_level_loss),
    )


@pytest.mark.parametrize("dynamic_batch", [True, False])
@pytest.mark.parametrize("token_level_loss,policy_loss", [(True, 3.0), (False, (2.0 + 4.0 + 5.0) / 3)])
def test_logged_actor_losses_are_means_over_the_optimizer_step(
    monkeypatch, dynamic_batch, token_level_loss, policy_loss
):
    status = _actor_trainer(monkeypatch, dynamic_batch, token_level_loss).ppo_train(kl_ctl=0.1)

    assert status["kl"] == pytest.approx(3.0)
    assert status["entropy_loss"] == pytest.approx(6.0)
    assert status["policy_loss"] == pytest.approx(policy_loss)


def test_logged_actor_losses_are_means_over_the_ranks(monkeypatch):
    trainer = _actor_trainer(monkeypatch, dynamic_batch=False, token_level_loss=True)
    loss_batch_info = {"dp_size": 2, "batch_num_tokens": 5.0, "global_batch_size": 3.0}

    ranks = [trainer.training_step(experience, 0.1, 0, loss_batch_info) for experience in trainer.replay_buffer]

    for name, mean in {"kl": 3.0, "entropy_loss": 6.0, "policy_loss": 3.0}.items():
        total = sum(rank["metrics"][name].item() * rank["num_action_tokens"] for rank in ranks)
        assert total / 5 == pytest.approx(mean)


@pytest.mark.parametrize("dynamic_batch", [True, False])
def test_logged_critic_loss_is_the_mean_over_the_optimizer_step(monkeypatch, dynamic_batch):
    def critic(token_values, **_):
        return torch.zeros_like(token_values, requires_grad=True), types.SimpleNamespace(aux_loss=0)

    trainer = _trainer(
        monkeypatch,
        "ppo_critic",
        "CriticPPOTrainer",
        dynamic_batch,
        critic=MagicMock(side_effect=critic),
        critic_optim=None,
        critic_scheduler=MagicMock(**{"get_last_lr.return_value": [0.0]}),
        critic_loss_fn=_loss_module.ValueLoss(),
    )

    status = trainer.ppo_train()

    assert status["critic_loss"] == pytest.approx(0.5 * sum(x**2 for x in range(1, 6)) / 5)
