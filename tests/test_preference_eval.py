"""Check preference eval on CPU with fixed model scores."""

import ast
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


@pytest.mark.parametrize(("trainer_name", "replicas"), [("rm", 1), ("dpo", 1), ("dpo", 2), ("dpo", 4)])
@pytest.mark.parametrize("batch_size", [1, 2, 3])
@pytest.mark.parametrize("metric,expected", [("acc_mean", 2 / 3), ("eval_loss", 0.91781775)])
def test_preference_eval_weights_each_pair_equally(trainer_name, replicas, batch_size, metric, expected):
    root = Path(__file__).resolve().parents[1]
    path = root / "openrlhf" / "trainer" / f"{trainer_name}_trainer.py"
    tree = ast.parse(path.read_text())
    evaluate = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "evaluate")
    distributed_sampler = run_path(str(root / "openrlhf" / "utils" / "distributed_sampler.py"))["DistributedSampler"]
    namespace = {"torch": torch, "tqdm": tqdm, "nn": nn, "F": F}
    # Use the real evaluator and losses. Their module imports need GPU dependencies.
    loss_tree = ast.parse((root / "openrlhf" / "models" / "loss.py").read_text())
    loss_class = "PairWiseLoss" if trainer_name == "rm" else "DPOLoss"
    loss_node = next(node for node in loss_tree.body if isinstance(node, ast.ClassDef) and node.name == loss_class)
    namespace["Tuple"] = tuple
    namespace["DistributedSampler"] = distributed_sampler
    exec(compile(ast.Module(body=[evaluate, loss_node], type_ignores=[]), str(path), "exec"), namespace)

    model = nn.Linear(1, 1)
    model.config = SimpleNamespace()
    reference = nn.Linear(1, 1)
    logged = []
    reduced = {}

    def all_reduce(values, op="mean"):
        # Rank zero logs after the other ranks have contributed their values.
        for key, value in values.items():
            reduced[key] = reduced.get(key, 0) + (value / replicas if op == "mean" else value)
        return reduced

    strategy = SimpleNamespace(
        is_rank_0=lambda: True,
        all_reduce=all_reduce,
        all_gather=lambda values: values,
        _unwrap_model=lambda value: value,
        print=lambda *args: None,
    )
    trainer = SimpleNamespace(
        model=model,
        ref_model=reference,
        strategy=strategy,
        margin_loss=False,
        loss_fn=namespace[loss_class]() if trainer_name == "rm" else namespace[loss_class](beta=1.0),
        _wandb=SimpleNamespace(log=logged.append),
        _tensorboard=None,
    )

    forward_calls = 0

    def forward(current_model, chosen_ids, chosen_mask, rejected_ids, rejected_mask, *args):
        nonlocal forward_calls
        forward_calls += 1
        chosen, rejected = chosen_ids[:, 0].float(), rejected_ids[:, 0].float()
        if current_model is reference:
            chosen, rejected = torch.zeros_like(chosen), torch.zeros_like(rejected)
        return (chosen, rejected, None) if trainer_name == "rm" else (chosen, rejected, None, None)

    trainer.concatenated_forward = forward
    # The first two pairs are ranked correctly; the last pair is incorrect and has a larger loss.
    chosen = torch.tensor([[-1], [-1], [-4]])
    rejected = torch.tensor([[-2], [-2], [-2]])
    dataset = torch.utils.data.TensorDataset(
        chosen.unsqueeze(1),
        torch.ones_like(chosen).unsqueeze(1),
        rejected.unsqueeze(1),
        torch.ones_like(rejected).unsqueeze(1),
        torch.zeros(3),
    )
    for rank in reversed(range(replicas)):
        strategy.is_rank_0 = lambda rank=rank: rank == 0
        sampler = (
            distributed_sampler(dataset, num_replicas=replicas, rank=rank, shuffle=False) if replicas > 1 else None
        )
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, sampler=sampler, drop_last=False)
        forward_calls = 0
        namespace["evaluate"](trainer, loader, steps=7)
        assert forward_calls == len(loader) * (2 if trainer_name == "dpo" else 1)

    assert logged[0][f"eval/{metric}"] == pytest.approx(expected)
    assert model.training
