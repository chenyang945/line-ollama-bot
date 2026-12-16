from datetime import datetime, timedelta
import os

# 設定測試用環境變數，避免載入 app.config 時缺少必填欄位
os.environ.setdefault("LINE_CHANNEL_SECRET", "test_secret")
os.environ.setdefault("LINE_CHANNEL_ACCESS_TOKEN", "test_token")

from fastapi.testclient import TestClient  # noqa: E402
from app.main import app, looks_like_reminder_request, split_text_for_line  # noqa: E402
from app.memory import ConversationMemory  # noqa: E402
from app.reminders import ReminderStore  # noqa: E402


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


def test_reminder_store_one_time_and_repeat(tmp_path):
    db_file = tmp_path / "test_reminders.db"
    store = ReminderStore(str(db_file))
    base = datetime(2026, 12, 16, 8, 0, 0)

    r1 = store.add("u1", "喝水", base + timedelta(minutes=5), repeat="none")
    r2 = store.add("u1", "吃維他命", base + timedelta(minutes=10), repeat="daily")

    items = store.list_by_user("u1")
    assert [i.id for i in items] == [r1, r2]

    # 6 分鐘後：只有 r1 到期並被標記完成
    due_1 = store.pop_due_reminders(now=base + timedelta(minutes=6))
    assert len(due_1) == 1
    assert due_1[0].content == "喝水"

    # 11 分鐘後：r2 到期，且自動排到隔天
    due_2 = store.pop_due_reminders(now=base + timedelta(minutes=11))
    assert len(due_2) == 1
    assert due_2[0].content == "吃維他命"

    remaining = store.list_by_user("u1")
    assert len(remaining) == 1
    assert remaining[0].remind_at == base + timedelta(days=1, minutes=10)

    assert store.cancel("u1", r2) is True
    assert store.list_by_user("u1") == []


def test_looks_like_reminder_request():
    assert looks_like_reminder_request("5分鐘後提醒我喝水") is True
    assert looks_like_reminder_request("今天天氣如何？") is False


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
