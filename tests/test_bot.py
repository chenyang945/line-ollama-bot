import os

# 設定測試用環境變數，避免載入 app.config 時缺少必填欄位
os.environ.setdefault("LINE_CHANNEL_SECRET", "test_secret")
os.environ.setdefault("LINE_CHANNEL_ACCESS_TOKEN", "test_token")

from fastapi.testclient import TestClient  # noqa: E402
from app.main import app, split_text_for_line  # noqa: E402
from app.memory import ConversationMemory  # noqa: E402


def test_conversation_memory_sliding_window():
    mem = ConversationMemory(max_turns=2)
    mem.add_turn("u1", "hi 1", "hello 1")
    mem.add_turn("u1", "hi 2", "hello 2")
    mem.add_turn("u1", "hi 3", "hello 3")

    history = mem.get_history("u1")
    assert len(history) == 4
    assert history[0]["content"] == "hi 2"
    assert history[-1]["content"] == "hello 3"

    mem.clear("u1")
    assert mem.get_history("u1") == []


def test_split_text_for_line():
    short = "hello"
    assert split_text_for_line(short, limit=10) == ["hello"]

    long_text = "a" * 25
    chunks = split_text_for_line(long_text, limit=10)
    assert chunks == ["a" * 10, "a" * 10, "a" * 5]


def test_health_endpoint():
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "ollama_connected" in data
        assert "model" in data


def test_callback_missing_signature():
    with TestClient(app) as client:
        resp = client.post("/callback", json={})
        assert resp.status_code == 400
