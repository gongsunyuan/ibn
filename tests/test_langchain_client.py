from __future__ import annotations

import json

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI

from ibn.langchain_client import LangChainClient
from ibn.pool import PoolSnapshot
from ibn.resources import ResourceVector
from ibn.scheduler import ClarifyDecision, LLMDecisionMaker
from ibn.task import Task


def test_complete_returns_text_content():
    model = GenericFakeChatModel(messages=iter([AIMessage(content='{"ok": true}')]))

    assert LangChainClient(model).complete("prompt") == '{"ok": true}'


def test_complete_rejects_structured_content():
    message = AIMessage(content=[{"type": "text", "text": "hello"}])

    with pytest.raises(TypeError, match="content must be a string"):
        LangChainClient(GenericFakeChatModel(messages=iter([message]))).complete("prompt")


def test_from_env_builds_chat_openai(monkeypatch):
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:8000/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret")

    client = LangChainClient.from_env(timeout_s=12.5, env_file=None)

    assert isinstance(client.model, ChatOpenAI)
    assert client.model.model_name == "test-model"
    assert client.model.openai_api_base == "http://localhost:8000/v1"
    assert client.model.request_timeout == 12.5
    assert client.model.max_retries == 0


def test_from_env_loads_dotenv(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENAI_MODEL=dotenv-model\n"
        "OPENAI_BASE_URL=http://localhost:9000/v1\n"
        "OPENAI_API_KEY=dotenv-secret\n",
        encoding="utf-8",
    )

    client = LangChainClient.from_env(env_file=env_file)

    assert isinstance(client.model, ChatOpenAI)
    assert client.model.model_name == "dotenv-model"
    assert client.model.openai_api_base == "http://localhost:9000/v1"


def test_from_env_discovers_dotenv_in_parent_directory(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret")
    (tmp_path / ".env").write_text("OPENAI_MODEL=parent-model\n", encoding="utf-8")
    child = tmp_path / "child"
    child.mkdir()
    monkeypatch.chdir(child)

    client = LangChainClient.from_env()

    assert isinstance(client.model, ChatOpenAI)
    assert client.model.model_name == "parent-model"


def test_process_environment_takes_precedence_over_dotenv(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_MODEL", "process-model")
    monkeypatch.setenv("OPENAI_API_KEY", "process-secret")
    env_file = tmp_path / ".env"
    env_file.write_text("OPENAI_MODEL=dotenv-model\n", encoding="utf-8")

    client = LangChainClient.from_env(env_file=env_file)

    assert isinstance(client.model, ChatOpenAI)
    assert client.model.model_name == "process-model"


def test_from_env_requires_model(monkeypatch):
    monkeypatch.delenv("OPENAI_MODEL", raising=False)

    with pytest.raises(ValueError, match="OPENAI_MODEL"):
        LangChainClient.from_env(env_file=None)


@pytest.mark.parametrize("timeout_s", [0.0, -1.0, float("nan"), float("inf")])
def test_from_env_rejects_invalid_timeout(timeout_s):
    with pytest.raises(ValueError, match="timeout_s"):
        LangChainClient.from_env(timeout_s=timeout_s)


def test_langchain_client_connects_to_decision_maker():
    payload = json.dumps({"decision_type": "clarify", "reason": "need details"})
    model = GenericFakeChatModel(messages=iter([payload]))
    snapshot = PoolSnapshot(
        now=0.0,
        capacity=ResourceVector(32.0, 16, 4.0, 200.0),
        usage=ResourceVector(),
        utilization={},
        future_allocations=(),
    )

    decision = LLMDecisionMaker(LangChainClient(model)).decide(
        Task("P10", 0.0, "help me analyze this"), snapshot
    )

    assert decision == ClarifyDecision("need details")
