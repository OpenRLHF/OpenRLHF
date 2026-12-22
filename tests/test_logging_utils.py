import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace


class _FakeText:
    def __init__(self, content, caption=None):
        self.content = content
        self.caption = caption


def _load_logging_utils(monkeypatch):
    calls = []
    runs = []

    def login(**kwargs):
        calls.append(("login", kwargs))

    def init(**kwargs):
        calls.append(("init", kwargs))
        run = SimpleNamespace(config={})
        runs.append(run)
        return run

    def log(data, step=None):
        calls.append(("log", data, step))

    def finish():
        calls.append(("finish",))

    fake_swanlab = SimpleNamespace(
        login=login,
        init=init,
        log=log,
        finish=finish,
        Text=_FakeText,
    )
    monkeypatch.setitem(sys.modules, "swanlab", fake_swanlab)

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "_openrlhf_logging_utils_test",
        root / "openrlhf" / "utils" / "logging_utils.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, calls, runs


def _args(**overrides):
    swanlab = dict(
        enable=True,
        key=None,
        project=None,
        workspace=None,
        group=None,
        run_name=None,
        tags=None,
        mode=None,
    )
    swanlab.update(overrides)
    return SimpleNamespace(logger=SimpleNamespace(swanlab=SimpleNamespace(**swanlab)))


def test_init_forwards_only_configured_values(monkeypatch):
    module, calls, runs = _load_logging_utils(monkeypatch)
    args = _args(key="secret", project="demo", workspace="ws", group="g", run_name="run", tags=["a"], mode="local")

    module.SwanlabLogger(args)

    assert calls[0] == ("login", {"api_key": "secret"})
    assert calls[1] == (
        "init",
        {
            "project": "demo",
            "workspace": "ws",
            "group": "g",
            "name": "run",
            "tags": ["a"],
            "mode": "local",
            "config": {
                "logger": {
                    "swanlab": {
                        "enable": True,
                        "project": "demo",
                        "workspace": "ws",
                        "group": "g",
                        "run_name": "run",
                        "tags": ["a"],
                        "mode": "local",
                    }
                }
            },
        },
    )
    assert "secret" not in str(calls[1])
    assert runs[0].config["FRAMEWORK"] == "openrlhf"


def test_init_skips_login_without_key(monkeypatch):
    module, calls, runs = _load_logging_utils(monkeypatch)

    module.SwanlabLogger(_args())

    assert [c[0] for c in calls] == ["init"]
    assert calls[0][1]["name"] is None
    assert calls[0][1]["mode"] is None
    assert runs[0].config["FRAMEWORK"] == "openrlhf"


def test_log_train_prefixes_metrics_and_logs_generated_samples(monkeypatch):
    module, calls, _ = _load_logging_utils(monkeypatch)
    logger = module.SwanlabLogger(_args())
    calls.clear()

    logs_dict = {"loss": 0.5, "skip": None, "generated_samples": ["hello", 1.23456]}
    logger.log_train(7, logs_dict)

    assert logs_dict["generated_samples"] == ["hello", 1.23456]
    _, data, step = calls[0]
    assert step == 7
    assert data["train/loss"] == 0.5
    assert data["train/global_step"] == 7
    assert "skip" not in data
    assert "train/skip" not in data
    sample = data["train/generated_samples"]
    assert isinstance(sample, _FakeText)
    assert "hello" in sample.content
    assert "1.2346" in sample.content
    assert sample.caption == "reward=1.2346"


def test_log_eval_prefixes_metrics_and_filters_none(monkeypatch):
    module, calls, _ = _load_logging_utils(monkeypatch)
    logger = module.SwanlabLogger(_args())
    calls.clear()

    logger.log_eval(3, {"acc": 0.8, "skip": None})

    _, data, step = calls[0]
    assert step == 3
    assert data == {"eval/acc": 0.8, "eval/global_step": 3}


def test_close_finishes_run(monkeypatch):
    module, calls, _ = _load_logging_utils(monkeypatch)
    logger = module.SwanlabLogger(_args())
    calls.clear()

    logger.close()

    assert calls == [("finish",)]
