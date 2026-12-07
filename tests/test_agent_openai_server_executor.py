"""Tests for examples/python/agent_func_openai_server_executor.py.

The executor wraps vLLM as a local OpenAI-compatible server and records
token-level traces for RL training. The tests drive the real HTTP handler
with a fake engine and tokenizer (no GPU, no model weights), following the
module-loading pattern in tests/test_agent.py.
"""

import importlib.util
import json
import logging
import sys
import urllib.error
import urllib.request
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_executor_module():
    if "agent_func_openai_server_executor" in sys.modules:
        return sys.modules["agent_func_openai_server_executor"]

    # The module imports vllm only for SamplingParams; stub it with the
    # same constructor contract (kwargs become attributes).
    if "vllm" not in sys.modules:
        vllm_stub = ModuleType("vllm")

        class SamplingParams:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        vllm_stub.SamplingParams = SamplingParams
        sys.modules["vllm"] = vllm_stub

    # Load openrlhf.utils.agent from file (stubbing its logging import),
    # and register the parent packages so the executor's
    # `from openrlhf.utils.agent import AgentExecutorBase` resolves.
    if "openrlhf.utils.agent" not in sys.modules:
        sys.modules.setdefault("openrlhf.utils.logging_utils", SimpleNamespace(init_logger=logging.getLogger))
        sys.modules.setdefault("openrlhf", ModuleType("openrlhf"))
        sys.modules.setdefault("openrlhf.utils", ModuleType("openrlhf.utils"))
        spec = importlib.util.spec_from_file_location("openrlhf.utils.agent", ROOT / "openrlhf" / "utils" / "agent.py")
        agent_mod = importlib.util.module_from_spec(spec)
        sys.modules["openrlhf.utils.agent"] = agent_mod
        spec.loader.exec_module(agent_mod)

    spec = importlib.util.spec_from_file_location(
        "agent_func_openai_server_executor",
        ROOT / "examples" / "python" / "agent_func_openai_server_executor.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["agent_func_openai_server_executor"] = module
    spec.loader.exec_module(module)
    return module


class _Logprob:
    def __init__(self, logprob):
        self.logprob = logprob


class _FakeOutput:
    def __init__(self, token_ids, logprobs):
        self.text = "hello"
        self.token_ids = token_ids
        # vLLM returns logprobs only when SamplingParams requested them.
        self.logprobs = logprobs
        self.finish_reason = "stop"


class _FakeEngine:
    """Fake vLLM engine: sampled tokens are the top tokens, with fixed logprobs."""

    def __init__(self, token_ids=(2001, 2002), logprobs=(-0.5, -1.5)):
        self.token_ids = list(token_ids)
        self.token_logprobs = list(logprobs)
        self.last_sampling_params = None

    async def generate(self, prompt_token_ids, sampling_params):
        self.last_sampling_params = sampling_params
        logprobs = None
        if sampling_params.logprobs is not None:
            logprobs = [{tid: _Logprob(lp)} for tid, lp in zip(self.token_ids, self.token_logprobs)]
        return SimpleNamespace(outputs=[_FakeOutput(self.token_ids, logprobs)])


class _FakeTokenizer:
    name_or_path = "fake-model"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "\n".join(m.get("content", "") for m in messages)

    def encode(self, text, add_special_tokens=False):
        return [1000 + i for i, _ in enumerate(text.split())]

    def decode(self, ids):
        return "".join(f"<{i}>" for i in ids)


def _post(port, payload):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


@pytest.fixture(scope="module")
def executor():
    mod = _load_executor_module()
    SamplingParams = sys.modules["vllm"].SamplingParams
    ex = mod.AgentExecutor.__new__(mod.AgentExecutor)
    ex.sampling_params = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=64, logprobs=1)
    ex.max_length = 512
    ex.hf_tokenizer = _FakeTokenizer()
    ex.model_name = "fake-model"
    ex._token_traces = {}
    ex._session_buffers = {}
    engine = _FakeEngine()
    ex.llm_engine = engine
    ex._init_server(engine, ex.hf_tokenizer)
    ex._fake_engine = engine
    yield ex


def _completion_payload(session_id, **extra):
    payload = {
        "model": "fake-model",
        "messages": [{"role": "user", "content": "what is 2+2?"}],
        "session_id": session_id,
    }
    payload.update(extra)
    return payload


def test_trace_records_logprobs_when_client_does_not_ask(executor):
    """IS correction on: the trace must carry the engine's logprobs even
    when the request (like an override run_agent) never sets logprobs."""
    status, body = _post(executor.port, _completion_payload("s-no-logprobs"))
    assert status == 200
    # The client did not ask, so the response carries no logprobs.
    assert body["choices"][0]["logprobs"] is None
    # But the engine was asked for them, and the trace kept them.
    assert executor._fake_engine.last_sampling_params.logprobs == 1
    trace = executor._token_traces["s-no-logprobs"][0]
    assert trace["logprobs"] == [-0.5, -1.5]

    sample = executor._stitch_session("s-no-logprobs", "prompt", "label", executor.sampling_params, {})
    action_start = len(trace["prompt_token_ids"])
    assert sample["rollout_log_probs"][action_start:] == [-0.5, -1.5]
    assert all(lp != 0.0 for lp in sample["rollout_log_probs"][action_start:])


def test_client_requested_logprobs_are_returned(executor):
    status, body = _post(executor.port, _completion_payload("s-asked", logprobs=True, top_logprobs=2))
    assert status == 200
    assert executor._fake_engine.last_sampling_params.logprobs == 2
    content = body["choices"][0]["logprobs"]["content"]
    assert [c["logprob"] for c in content] == [-0.5, -1.5]
    trace = executor._token_traces["s-asked"][0]
    assert trace["logprobs"] == [-0.5, -1.5]


def test_mismatched_temperature_and_top_p_are_rejected(executor):
    status, _ = _post(executor.port, _completion_payload("s-temp", temperature=0.5))
    assert status == 400
    status, _ = _post(executor.port, _completion_payload("s-topp", top_p=0.9))
    assert status == 400
    # Matching values are accepted.
    status, _ = _post(executor.port, _completion_payload("s-ok", temperature=1.0, top_p=1.0))
    assert status == 200


def test_no_trace_logprobs_when_is_correction_off(executor):
    """With sampling_params.logprobs None, nothing is requested or recorded."""
    SamplingParams = sys.modules["vllm"].SamplingParams
    saved = executor.sampling_params
    executor.sampling_params = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=64, logprobs=None)
    try:
        status, _ = _post(executor.port, _completion_payload("s-off"))
        assert status == 200
        assert executor._fake_engine.last_sampling_params.logprobs is None
        trace = executor._token_traces["s-off"][0]
        assert "logprobs" not in trace
        sample = executor._stitch_session("s-off", "prompt", "label", executor.sampling_params, {})
        assert sample["rollout_log_probs"] is None
    finally:
        executor.sampling_params = saved
