"""Unit tests for LLM agent pacing/retry/JSON handling, resumable eval, and RL UI mode."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agents.llm_agent import LLMAgent, build_user_prompt
from eval import _run_llm_episode, merge_eval_result
from mediguard.config import TASKS
from mediguard.env import MediGuardEnv
from server.app import demo_reset, demo_step


class _FakeResp:
    def __init__(self, status_code: int, payload: dict, headers: dict | None = None):
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}
        self.text = json.dumps(payload)

    def json(self) -> dict:
        return self._payload


class _FakeClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.requests = []

    def post(self, url, headers=None, json=None):
        self.requests.append({"url": url, "json": json})
        return self._responses.pop(0)


def _ok_payload(content: str, p_tok: int = 100, c_tok: int = 20) -> dict:
    return {
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": p_tok + c_tok},
    }


def test_llm_agent_groq_payload_and_retry_429(monkeypatch):
    sleeps = []
    monkeypatch.setattr("agents.llm_agent.time.sleep", lambda s: sleeps.append(s))

    fake = _FakeClient(
        [
            _FakeResp(429, {"error": "rate limit"}, headers={"retry-after": "2"}),
            _FakeResp(200, _ok_payload('{"action": 2, "reasoning": "multi-vital shift"}')),
        ]
    )
    agent = LLMAgent(provider="groq", api_key="test-key", min_interval=0.0, client=fake)
    env = MediGuardEnv("suppression", seed=42)
    env.reset()
    action, reason = agent.act("suppression", env.get_feature_summary())

    assert action == 2
    assert "multi-vital" in reason
    assert agent.rate_limit_retries == 1
    assert sleeps and sleeps[0] == pytest.approx(2.5)
    req = fake.requests[0]["json"]
    assert req["model"] == "qwen/qwen3.8-27b"
    assert req["reasoning_effort"] == "none"
    assert req["max_completion_tokens"] == 128
    assert req["response_format"] == {"type": "json_object"}


def test_llm_agent_fail_fast_on_daily_or_long_429(monkeypatch):
    sleeps = []
    monkeypatch.setattr("agents.llm_agent.time.sleep", lambda s: sleeps.append(s))
    env = MediGuardEnv("suppression", seed=42)
    env.reset()

    fake_long = _FakeClient(
        [_FakeResp(429, {"error": "limit"}, headers={"retry-after": "3600"})]
    )
    ag1 = LLMAgent(provider="groq", api_key="test-key", min_interval=0.0, client=fake_long)
    with pytest.raises(RuntimeError, match="retry-after='3600'"):
        ag1.act("suppression", env.get_feature_summary())
    assert sleeps == []

    fake_rpd = _FakeClient(
        [_FakeResp(429, {"error": "Rate limit reached: requests per day (RPD) exceeded"})]
    )
    ag2 = LLMAgent(provider="groq", api_key="test-key", min_interval=0.0, client=fake_rpd)
    with pytest.raises(RuntimeError, match="daily/long quota"):
        ag2.act("suppression", env.get_feature_summary())
    assert sleeps == []


def test_llm_prompt_clinical_units_and_no_leakage():
    env = MediGuardEnv("deterioration", seed=42)
    env.reset()
    prompt = build_user_prompt(
        "deterioration",
        env.get_feature_summary(),
        recent_actions=[(0, 0.62), (1, 0.19), (2, 0.81)],
    )
    assert "hours" not in prompt.lower()
    assert "step=" not in prompt.lower()
    assert " r=" not in prompt.lower()
    assert "/r=" not in prompt.lower()
    assert "0.19" not in prompt
    assert "0.62" not in prompt
    assert "bpm" in prompt
    assert "mmHg" in prompt
    assert "%" in prompt
    assert "/min" in prompt
    assert "C" in prompt
    assert "/step" in prompt
    assert "recent_actions: IGNORE, VERIFY, ALERT" in prompt


def test_llm_no_fallback_raises_on_bad_json():
    fake = _FakeClient([_FakeResp(200, _ok_payload("not valid json at all"))])
    agent = LLMAgent(provider="groq", api_key="test-key", min_interval=0.0, client=fake)
    env = MediGuardEnv("suppression", seed=42)
    env.reset()
    with pytest.raises(json.JSONDecodeError):
        agent.act("suppression", env.get_feature_summary())
    assert agent.parse_errors == 1

    fake2 = _FakeClient([_FakeResp(200, _ok_payload("broken"))])
    with pytest.raises(RuntimeError, match="--no-fallback"):
        _run_llm_episode(
            task="suppression",
            seed=42,
            randomize=False,
            steps=2,
            provider="groq",
            model="qwen/qwen3.8-27b",
            base_url=None,
            min_interval=0.0,
            no_fallback=True,
            client=fake2,
        )


def test_merge_eval_result_is_incremental(tmp_path: Path):
    out = tmp_path / "llm_eval.json"
    merge_eval_result(out, {"task": "suppression", "seed": 30000, "agent": "baseline", "score": 0.6})
    merge_eval_result(out, {"task": "suppression", "seed": 30000, "agent": "llm", "score": 0.7})
    merge_eval_result(out, {"task": "deterioration", "seed": 30000, "agent": "llm", "score": 0.8})

    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["results"]["suppression"]["30000"]["baseline"]["score"] == 0.6
    assert data["results"]["suppression"]["30000"]["llm"]["score"] == 0.7
    assert data["results"]["deterioration"]["30000"]["llm"]["score"] == 0.8


@pytest.mark.parametrize("task", TASKS)
def test_gradio_rl_agent_mode_when_checkpoints_exist(task: str):
    if not list(Path("models").glob(f"{task}/seed_*/best.pt")):
        pytest.skip(f"No local checkpoint for {task}")
    r = demo_reset(task, 30000, "RL Agent")
    assert "READY" in r[0]
    s = demo_step("1 — VERIFY", "1,0,2,0", "RL Agent")
    assert "Step 1/" in s[0]
    assert "RL-ERR" not in s[6]
