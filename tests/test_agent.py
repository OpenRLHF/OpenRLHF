import asyncio
import importlib.util
import logging
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from aiohttp import web
from aiohttp.test_utils import TestServer

from tests.test_experience import Experience


@pytest.mark.parametrize("query_count", [0, 1, 4, 6])
@pytest.mark.parametrize("rounds", [1, 6])
@pytest.mark.parametrize("concurrent", [False, True])
@pytest.mark.parametrize("replicas", [1, 3])
def test_remote_rewards_distribute_nonempty_shards(monkeypatch, query_count, rounds, concurrent, replicas):
    monkeypatch.setitem(sys.modules, "openrlhf.utils.logging_utils", SimpleNamespace(init_logger=logging.getLogger))
    spec = importlib.util.spec_from_file_location(
        "_openrlhf_agent_test", Path(__file__).resolve().parents[1] / "openrlhf" / "utils" / "agent.py"
    )
    agent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(agent)

    async def run():
        received = []
        requests_per_replica = Counter()

        async def get_reward(request):
            payload = await request.json()
            received.append(payload)
            requests_per_replica[request.match_info["replica"]] += 1
            # The shipped reward server requires a nonempty query batch.
            if not payload["query"]:
                raise web.HTTPBadRequest(text="empty query batch")
            return web.json_response({"rewards": [float(q) for q in payload["query"]]})

        app = web.Application()
        app.router.add_post("/{replica}", get_reward)
        async with TestServer(app) as server:
            executor = agent.SingleTurnAgentExecutor([str(server.make_url(f"/{i}")) for i in range(replicas)])
            queries = [str(i) for i in range(query_count * rounds)]
            prompts = [f"prompt-{i}" for i in range(query_count * rounds)]
            labels = [f"label-{i}" for i in range(query_count * rounds)]
            calls = [
                executor._fetch_rewards_via_http(
                    queries[i * query_count : (i + 1) * query_count],
                    prompts[i * query_count : (i + 1) * query_count],
                    labels[i * query_count : (i + 1) * query_count],
                )
                for i in range(rounds)
            ]
            results = await asyncio.gather(*calls) if concurrent else [await call for call in calls]

        assert all(payload["query"] for payload in received)
        counts = [requests_per_replica[str(i)] for i in range(replicas)]
        assert max(counts) - min(counts) <= 1
        assert [reward for batch in results for result in batch for reward in result["rewards"]] == list(
            range(query_count * rounds)
        )
        received.sort(key=lambda payload: int(payload["query"][0]))
        for key, expected in (("query", queries), ("prompts", prompts), ("labels", labels)):
            assert [value for payload in received for value in payload[key]] == expected

    asyncio.run(run())


@pytest.fixture
def agent_modules(monkeypatch):
    # Exercise the executor and reward pipeline without launching GPU workers.
    monkeypatch.setitem(sys.modules, "openrlhf.utils.logging_utils", SimpleNamespace(init_logger=logging.getLogger))
    monkeypatch.setitem(sys.modules, "openrlhf.trainer.ppo_utils.experience", SimpleNamespace(Experience=Experience))
    monkeypatch.setitem(sys.modules, "openrlhf.trainer.ray.vllm_engine", MagicMock())
    monkeypatch.setitem(sys.modules, "ray", MagicMock())
    monkeypatch.setitem(sys.modules, "vllm", MagicMock())
    root = Path(__file__).resolve().parents[1]
    modules = []
    for path in ("utils/agent.py", "trainer/ppo_utils/samples_generator.py", "trainer/ppo_utils/length_penalty.py"):
        spec = importlib.util.spec_from_file_location(Path(path).stem, root / "openrlhf" / path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules.append(module)
    return modules


@pytest.mark.parametrize("finish_reasons", [("stop",), ("length",), ("stop", "stop"), ("stop", "length")])
@pytest.mark.parametrize("with_logprobs", [False, True])
@pytest.mark.parametrize("penalty_coef", [0.0, 0.5, -0.5])
def test_multiturn_truncation_reaches_reward_penalty(agent_modules, finish_reasons, with_logprobs, penalty_coef):
    agent, samples, penalties = agent_modules

    class Environment(agent.AgentInstanceBase):
        def __init__(self):
            self.steps = 0

        async def step(self, states):
            self.steps += 1
            return {
                "rewards": torch.tensor(1.0),
                "environment_feedback": " ",
                "done": self.steps == len(finish_reasons),
            }

    class Engine:
        calls = 0

        async def generate(self, token_ids, params, **kwargs):
            reason = finish_reasons[self.calls]
            self.calls += 1
            count = params.max_tokens if reason == "length" else 2
            return SimpleNamespace(
                outputs=[
                    SimpleNamespace(
                        token_ids=[65] * count,
                        text="A" * count,
                        finish_reason=reason,
                        logprobs=[{65: SimpleNamespace(logprob=-0.1)}] * count if with_logprobs else None,
                    )
                ]
            )

    def tokenizer(text, **kwargs):
        return {"input_ids": torch.tensor([[ord(char) for char in text]])}

    engine = Engine()
    response = asyncio.run(
        agent.MultiTurnAgentExecutor(Environment).execute(
            "prompt",
            "label",
            SimpleNamespace(max_tokens=None, logprobs=1 if with_logprobs else None),
            64,
            tokenizer,
            engine,
        )
    )
    expected_truncated = finish_reasons[-1] == "length"
    assert response.get("truncated", False) is expected_truncated
    assert engine.calls == len(finish_reasons)
    assert response["reward"] == len(finish_reasons)

    generator = samples.SamplesGenerator.__new__(samples.SamplesGenerator)
    experience = generator._process_response_into_experience(response, max_len=64)
    assert experience.truncated.item() is expected_truncated
    assert experience.sequences.shape[1] <= 64
    if with_logprobs:
        assert experience.rollout_log_probs.shape == experience.action_mask.shape

    count = penalties.apply_stop_properly_penalty([experience], penalty_coef)
    expected_reward = float(len(finish_reasons))
    if expected_truncated:
        expected_reward = penalty_coef if penalty_coef < 0 else expected_reward * penalty_coef
    assert count == int(expected_truncated)
    assert experience.rewards.item() == expected_reward


@pytest.mark.parametrize("executor_logprobs", [None, 1])
@pytest.mark.parametrize("client_requests_logprobs", [False, True])
def test_openai_server_executor_records_rollout_logprobs_and_enforces_sampling_params(
    monkeypatch, executor_logprobs, client_requests_logprobs
):
    routes = {}

    class StubFastAPI:
        def get(self, path):
            def decorator(fn):
                routes[("GET", path)] = fn
                return fn

            return decorator

        def post(self, path):
            def decorator(fn):
                routes[("POST", path)] = fn
                return fn

            return decorator

    class StubHTTPException(Exception):
        def __init__(self, status_code, detail):
            super().__init__(detail)
            self.status_code = status_code
            self.detail = detail

    class StubSamplingParams:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    monkeypatch.setitem(sys.modules, "openrlhf.utils.logging_utils", SimpleNamespace(init_logger=logging.getLogger))
    monkeypatch.setitem(
        sys.modules,
        "fastapi",
        SimpleNamespace(FastAPI=StubFastAPI, HTTPException=StubHTTPException, Request=object),
    )
    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=lambda *a, **kw: None))
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(AsyncOpenAI=MagicMock()))
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=StubSamplingParams))

    root = Path(__file__).resolve().parents[1]
    agent_spec = importlib.util.spec_from_file_location(
        "_openrlhf_utils_agent", root / "openrlhf" / "utils" / "agent.py"
    )
    agent_mod = importlib.util.module_from_spec(agent_spec)
    agent_spec.loader.exec_module(agent_mod)
    monkeypatch.setitem(sys.modules, "openrlhf.utils.agent", agent_mod)

    exec_path = root / "examples" / "python" / "agent_func_openai_server_executor.py"
    spec = importlib.util.spec_from_file_location("_agent_func_openai_server_executor", exec_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "urlopen", lambda *a, **kw: None)

    recorded_sp = []

    class FakeEngine:
        async def generate(self, prompt_token_ids, sp):
            recorded_sp.append(sp)
            logprobs = (
                [{101: SimpleNamespace(logprob=-0.25)}, {102: SimpleNamespace(logprob=-0.75)}]
                if sp.logprobs is not None
                else None
            )
            return SimpleNamespace(
                outputs=[
                    SimpleNamespace(
                        text="ok",
                        token_ids=[101, 102],
                        finish_reason="stop",
                        logprobs=logprobs,
                    )
                ]
            )

    class FakeTokenizer:
        name_or_path = "mock-policy"

        def encode(self, text, add_special_tokens=False):
            return [ord(c) for c in text[:4]]

        def decode(self, ids):
            return "".join(chr(i) if i < 128 else "?" for i in ids)

    executor = mod.AgentExecutor()
    executor.sampling_params = SimpleNamespace(
        max_tokens=16,
        temperature=0.8,
        top_p=0.95,
        logprobs=executor_logprobs,
    )
    executor.max_length = 128
    executor._init_server(FakeEngine(), FakeTokenizer())

    handler = routes[("POST", "/v1/chat/completions")]
    session_id = "sess-1477"

    class FakeRequest:
        async def json(self):
            payload = {
                "model": "mock-policy",
                "messages": [{"role": "user", "content": "hi"}],
                "session_id": session_id,
                # Conflicting client sampling values must not override rollout sampling params
                "temperature": 0.1,
                "top_p": 0.5,
            }
            if client_requests_logprobs:
                payload["logprobs"] = True
                payload["top_logprobs"] = 2
            return payload

    resp = asyncio.run(handler(FakeRequest()))
    assert len(recorded_sp) == 1
    assert recorded_sp[0].temperature == 0.8
    assert recorded_sp[0].top_p == 0.95

    if client_requests_logprobs:
        assert resp["choices"][0]["logprobs"] is not None
        assert [item["logprob"] for item in resp["choices"][0]["logprobs"]["content"]] == [-0.25, -0.75]
    else:
        assert resp["choices"][0]["logprobs"] is None

    stitched = executor._stitch_session(session_id, "hi", "label", executor.sampling_params, {"reward": 1.0})
    if executor_logprobs is not None:
        start, end = stitched["action_ranges"][0]
        assert stitched["rollout_log_probs"][start:end] == [-0.25, -0.75]
    else:
        assert stitched["rollout_log_probs"] is None
