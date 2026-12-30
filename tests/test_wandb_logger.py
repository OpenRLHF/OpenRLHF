"""What WandbLogger hands to wandb (openrlhf/utils/logging_utils.py)."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

_path = Path(__file__).resolve().parents[1] / "openrlhf/utils/logging_utils.py"
_spec = importlib.util.spec_from_file_location("_logging_utils_test", _path)
logging_utils = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(logging_utils)


@pytest.fixture
def wandb(monkeypatch):
    module = MagicMock()
    module.api.api_key = None
    monkeypatch.setitem(sys.modules, "wandb", module)
    return module


def _args():
    wandb_args = SimpleNamespace(key="secret-api-key", org=None, project="p", group="g", run_name="r")
    return SimpleNamespace(logger=SimpleNamespace(wandb=wandb_args), actor=SimpleNamespace(lr=1e-6))


def test_run_config_carries_the_arguments_without_the_api_key(wandb):
    args = _args()

    logging_utils.WandbLogger(args)

    wandb.login.assert_called_once_with(key="secret-api-key")
    config = wandb.init.call_args.kwargs["config"]
    assert "secret-api-key" not in repr(config)
    assert config["actor"].lr == 1e-6
    assert args.logger.wandb.key == "secret-api-key"  # the caller's arguments are untouched


def test_eval_charts_step_on_the_metric_log_eval_writes(wandb):
    logger = logging_utils.WandbLogger(_args())
    logger.log_eval(7, {"pass1": 0.5})

    wandb.define_metric.assert_any_call("eval/*", step_metric="eval/global_step", step_sync=True)
    assert wandb.log.call_args.args[0] == {"eval/pass1": 0.5, "eval/global_step": 7}
