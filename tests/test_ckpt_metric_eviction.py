import os
from types import SimpleNamespace

import deepspeed
import pytest

from openrlhf.utils.deepspeed import deepspeed as ds_module
from openrlhf.utils.deepspeed.deepspeed import DeepspeedStrategy


class _DummyDeepSpeedEngine(deepspeed.DeepSpeedEngine):
    def __init__(self):
        pass

    def save_checkpoint(self, save_dir, tag=None, client_state=None, save_latest=True):
        target = os.path.join(save_dir, tag) if tag else save_dir
        os.makedirs(target, exist_ok=True)
        with open(os.path.join(target, "weights.bin"), "wb") as f:
            f.write(b"ckpt")
        return None


def _make_strategy():
    args = SimpleNamespace(
        ds=SimpleNamespace(
            param_dtype="bf16",
            adam_offload=True,
            zpg=1,
            use_universal_ckpt=False,
            grad_accum_dtype=None,
            overlap_comm=False,
            deepcompile=False,
            tensor_parallel_size=1,
            ring_attn_size=1,
            zero_stage=2,
        ),
        train=SimpleNamespace(dynamic_batch_enable=False),
        optim="adam",
    )
    return DeepspeedStrategy(zero_stage=2, micro_train_batch_size=1, train_batch_size=1, args=args)


@pytest.mark.parametrize(
    "raw_value",
    [float("nan"), float("inf"), float("-inf"), True, False, "not-a-number", None],
)
def test_read_ckpt_metric_rejects_non_finite_and_bool(tmp_path, raw_value):
    strategy = _make_strategy()
    ckpt_dir = tmp_path / "step_1"
    ckpt_dir.mkdir()
    strategy._write_ckpt_metric(str(ckpt_dir), raw_value, metric_key="eval_pass1")

    assert strategy._read_ckpt_metric(str(ckpt_dir)) is None


def test_read_ckpt_metric_accepts_finite_number(tmp_path):
    strategy = _make_strategy()
    ckpt_dir = tmp_path / "step_1"
    ckpt_dir.mkdir()
    strategy._write_ckpt_metric(str(ckpt_dir), 0.75, metric_key="eval_pass1")

    assert strategy._read_ckpt_metric(str(ckpt_dir)) == pytest.approx(0.75)


def test_save_ckpt_evicts_nan_metric_before_valid_checkpoint(tmp_path, monkeypatch):
    strategy = _make_strategy()
    engine = _DummyDeepSpeedEngine()
    monkeypatch.setattr(ds_module, "torch_dist_barrier_and_cuda_sync", lambda: None)

    save_dir = tmp_path / "checkpoints"
    good_dir = save_dir / "step_1"
    nan_dir = save_dir / "step_2"
    good_dir.mkdir(parents=True)
    nan_dir.mkdir(parents=True)
    strategy._write_ckpt_metric(str(good_dir), 0.85, metric_key="eval_pass1")
    strategy._write_ckpt_metric(str(nan_dir), float("nan"), metric_key="eval_pass1")

    strategy.save_ckpt(
        engine,
        str(save_dir),
        tag="step_3",
        max_num=2,
        max_mem=1000,
        metric_value=0.9,
        metric_key="eval_pass1",
    )

    assert good_dir.exists(), "valid checkpoint should be kept over a NaN-metric checkpoint"
    assert not nan_dir.exists(), "NaN-metric checkpoint should be evicted first"
    assert (save_dir / "step_3").exists()
