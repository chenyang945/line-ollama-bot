from datetime import datetime, timedelta
import os

# 設定測試用環境變數，避免載入 app.config 時缺少必填欄位
os.environ.setdefault("LINE_CHANNEL_SECRET", "test_secret")
os.environ.setdefault("LINE_CHANNEL_ACCESS_TOKEN", "test_token")

from fastapi.testclient import TestClient  # noqa: E402
import pandas as pd  # noqa: E402
from app.main import app, looks_like_reminder_request, split_text_for_line  # noqa: E402
from app.memory import ConversationMemory  # noqa: E402
from app.reminders import ReminderStore  # noqa: E402
from app.stock_analyzer import (  # noqa: E402
    compute_indicators_from_df,
    format_stock_metrics,
    normalize_symbol_candidates,
)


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


def test_normalize_symbol_candidates():
    import zhconv
    from app.main import STOCK_CMD_PATTERN, STOCK_SUFFIX_PATTERN

    assert normalize_symbol_candidates("2330") == ["2330.TW", "2330.TWO"]
    assert normalize_symbol_candidates("00679B") == ["00679B.TW", "00679B.TWO"]
    assert normalize_symbol_candidates("nvda") == ["NVDA"]
    assert STOCK_CMD_PATTERN.match("分析0050").group(1) == "0050"
    assert STOCK_CMD_PATTERN.match("分析 2330").group(1) == "2330"
    m = STOCK_CMD_PATTERN.match("分析 0050買入點大概在哪")
    assert m.group(1) == "0050"
    assert m.group(2) == "買入點大概在哪"
    assert STOCK_CMD_PATTERN.match("分析一下這段話") is None
    assert STOCK_SUFFIX_PATTERN.match("7871趨勢").group(1) == "7871"
    assert zhconv.convert("处于风险之间", "zh-tw") == "處於風險之間"


def test_compute_indicators_from_df():
    dates = pd.date_range("2026-09-01", periods=65, freq="B")
    closes = [100.0 + i * 0.5 for i in range(65)]
    df = pd.DataFrame(
        {
            "Open": closes,
            "High": [c + 2.0 for c in closes],
            "Low": [c - 2.0 for c in closes],
            "Close": closes,
            "Volume": [10000 + i * 100 for i in range(65)],
        },
        index=dates,
    )
    summary = compute_indicators_from_df(df, symbol="2330.TW", name="TSMC", currency="TWD")
    assert summary.symbol == "2330.TW"
    assert summary.close == closes[-1]
    assert summary.ma5 > summary.ma20 > summary.ma60
    assert summary.rsi14 > 50
    formatted = format_stock_metrics(summary)
    assert "2330.TW" in formatted
    assert "MA20" in formatted


def test_build_ai_watchlist_report(monkeypatch):
    from app.main import DAILY_AI_CMD_PATTERN
    from app.stock_analyzer import StockSummary, build_ai_watchlist_report

    def fake_fetch(sym: str) -> StockSummary:
        return StockSummary(
            symbol=f"{sym}.TW" if sym.isdigit() else sym,
            name=sym,
            currency="TWD" if sym.isdigit() else "USD",
            date="2026-12-16",
            close=100.0,
            change_pct=1.5,
            volume=10000,
            vol_ratio_5d=1.2,
            ma5=99.0,
            ma20=95.0,
            ma60=90.0,
            rsi14=60.0,
            macd_dif=1.2,
            macd_dea=1.0,
            macd_hist=0.2,
            high_20d=105.0,
            low_20d=92.0,
        )

    monkeypatch.setattr("app.stock_analyzer.fetch_stock_summary", fake_fetch)
    report = build_ai_watchlist_report(["2330", "NVDA"])
    assert "2330.TW" in report
    assert "NVDA" in report
    assert "20日波動" in report
    assert "買入觀察" in report
    assert "**" not in report
    assert DAILY_AI_CMD_PATTERN.match("每日AI報告 14:00").group(1) == "14:00"
    assert DAILY_AI_CMD_PATTERN.match("每日AI報告").group(1) is None


def test_callback_missing_signature():
    with TestClient(app) as client:
        resp = client.post("/callback", json={})
        assert resp.status_code == 400
