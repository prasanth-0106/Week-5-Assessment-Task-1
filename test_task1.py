import pytest
from fastapi.testclient import TestClient

import llm
from app import app


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("LOG_FILE", str(tmp_path / "calls.jsonl"))


def test_stream_returns_sse_and_is_logged():
    client = TestClient(app)
    response = client.post("/chat/stream", json={"prompt": "Hi"})
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text.endswith("data: [DONE]\n\n")
    assert client.get("/usage").json()["calls"] == 1


def test_over_limit_is_refused():
    response = TestClient(app).post("/chat/stream", json={"prompt": "word " * 3000})
    assert response.status_code == 413
    with pytest.raises(ValueError):
        llm.ask_openai("word " * 3000)


def test_cost():
    assert llm.cost("gpt-6-luna", 1_000_000, 1_000_000) == pytest.approx(0.60)


def test_both_providers_return_usage():
    for result in (llm.ask_openai("Hi"), llm.ask_claude("Hi", "Be brief")):
        assert result["answer"] and result["input_tokens"] > 0
