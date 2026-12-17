"""Verify Ray rollout and actor trainer modules import without optional vLLM."""

import importlib
import importlib.machinery
import sys
import types


def _make_stub(name, **attrs):
    mod = types.ModuleType(name)
    mod.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
    mod.__path__ = []
    for key, value in attrs.items():
        setattr(mod, key, value)
    return mod


def _stub_ray_deps(monkeypatch):
    for name in list(sys.modules):
        if name == "vllm" or name.startswith("vllm.") or name.startswith("openrlhf.trainer.ray"):
            monkeypatch.delitem(sys.modules, name, raising=False)

    stubs = {
        "ray": _make_stub("ray", remote=lambda obj=None, **kw: obj if obj is not None else (lambda fn: fn)),
        "ray.util.placement_group": _make_stub("ray.util.placement_group", placement_group=lambda *a, **k: None),
        "ray.util.scheduling_strategies": _make_stub(
            "ray.util.scheduling_strategies", PlacementGroupSchedulingStrategy=object
        ),
        "deepspeed": _make_stub("deepspeed"),
        "tqdm": _make_stub("tqdm", tqdm=lambda x, **k: x),
        "openrlhf.models": _make_stub(
            "openrlhf.models", Actor=object, PolicyLoss=object, aggregate_loss=lambda *a, **k: None
        ),
        "openrlhf.models.utils": _make_stub(
            "openrlhf.models.utils", compute_approx_kl=lambda *a, **k: None, masked_mean=lambda *a, **k: None
        ),
        "openrlhf.trainer.ppo_utils": _make_stub("openrlhf.trainer.ppo_utils", NaiveReplayBuffer=object),
        "openrlhf.trainer.ppo_utils.experience": _make_stub(
            "openrlhf.trainer.ppo_utils.experience", Experience=object
        ),
        "openrlhf.utils": _make_stub("openrlhf.utils", get_tokenizer=lambda *a, **k: None),
        "openrlhf.utils.distributed_util": _make_stub(
            "openrlhf.utils.distributed_util", torch_dist_barrier_and_cuda_sync=lambda: None
        ),
        "openrlhf.utils.logging_utils": _make_stub("openrlhf.utils.logging_utils", init_logger=lambda *a, **k: None),
        "openrlhf.utils.agent": _make_stub(
            "openrlhf.utils.agent", AgentExecutorBase=object, SingleTurnAgentExecutor=object
        ),
        "openrlhf.utils.deepspeed": _make_stub("openrlhf.utils.deepspeed", DeepspeedStrategy=object),
        "openrlhf.utils.deepspeed.deepspeed_utils": _make_stub(
            "openrlhf.utils.deepspeed.deepspeed_utils",
            offload_deepspeed_states=lambda *a, **k: None,
            reload_deepspeed_states=lambda *a, **k: None,
        ),
        "openrlhf.utils.loss_utils": _make_stub(
            "openrlhf.utils.loss_utils",
            get_loss_batch_info=lambda *a, **k: None,
            iter_grad_accum_global_norm=lambda *a, **k: None,
        ),
        "openrlhf.utils.vlm_utils": _make_stub("openrlhf.utils.vlm_utils", merge_mm_train_inputs=lambda *a, **k: None),
        "openrlhf.trainer.ray.launcher": _make_stub("openrlhf.trainer.ray.launcher", BaseModelActor=object),
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)


def test_ray_actor_and_vllm_engine_import_without_vllm(monkeypatch):
    _stub_ray_deps(monkeypatch)
    monkeypatch.setitem(sys.modules, "vllm", None)

    vllm_engine = importlib.import_module("openrlhf.trainer.ray.vllm_engine")
    ppo_actor = importlib.import_module("openrlhf.trainer.ray.ppo_actor")

    assert hasattr(vllm_engine, "create_vllm_engines")
    assert hasattr(ppo_actor, "ActorPPOTrainer")
    assert hasattr(ppo_actor, "ActorWeights")


def test_actor_weights_preserves_vllm_weight_source_subclass_when_installed(monkeypatch):
    _stub_ray_deps(monkeypatch)

    class DummyWeightSource:
        pass

    class DummyParamMeta:
        def __init__(self, name, dtype, shape):
            self.name = name
            self.dtype = dtype
            self.shape = shape

    monkeypatch.setitem(sys.modules, "vllm", _make_stub("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.distributed", _make_stub("vllm.distributed"))
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed.weight_transfer",
        _make_stub("vllm.distributed.weight_transfer", WeightSource=DummyWeightSource, ParamMeta=DummyParamMeta),
    )

    ppo_actor = importlib.import_module("openrlhf.trainer.ray.ppo_actor")
    assert issubclass(ppo_actor.ActorWeights, DummyWeightSource)
