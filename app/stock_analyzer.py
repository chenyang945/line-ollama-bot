from dataclasses import dataclass
from typing import List, Optional
import pandas as pd
import yfinance as yf


@dataclass
class StockSummary:
    symbol: str
    name: str
    currency: str
    date: str
    close: float
    change_pct: float
    volume: int
    vol_ratio_5d: float
    ma5: float
    ma20: float
    ma60: Optional[float]
    rsi14: float
    macd_dif: float
    macd_dea: float
    macd_hist: float
    high_20d: float
    low_20d: float


def normalize_symbol_candidates(raw: str) -> List[str]:
    """將使用者輸入的代號轉為 yfinance 候選清單（純數字自動嘗試台股 .TW 與 .TWO）。"""
    cleaned = raw.strip().upper()
    if not cleaned:
        return []
    if cleaned.isdigit():
        return [f"{cleaned}.TW", f"{cleaned}.TWO"]
    # 台灣常見 ETF 如 0050、00878、006208 等亦為純數字；若有英文尾碼如 00679B
    if len(cleaned) >= 4 and cleaned[:-1].isdigit() and cleaned[-1].isalpha():
        return [f"{cleaned}.TW", f"{cleaned}.TWO"]
    return [cleaned]


def compute_indicators_from_df(
    df: pd.DataFrame,
    symbol: str,
    name: str = "",
    currency: str = "",
) -> StockSummary:
    """從日線 OHLCV DataFrame 計算均線、RSI(14)、MACD(12,26,9) 與量能指標。"""
    if df is None or len(df) < 26:
        raise ValueError("歷史K線資料不足，無法計算完整技術指標（至少需 26 個交易日）。")

    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    volume = df["Volume"].astype(float)

    latest_close = float(close.iloc[-1])
    prev_close = float(close.iloc[-2])
    change_pct = ((latest_close - prev_close) / prev_close) * 100 if prev_close else 0.0

    ma5 = float(close.rolling(5).mean().iloc[-1])
    ma20 = float(close.rolling(20).mean().iloc[-1])
    ma60_series = close.rolling(60).mean()
    ma60 = float(ma60_series.iloc[-1]) if pd.notna(ma60_series.iloc[-1]) else None

    # RSI(14) - Wilder's smoothing
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    last_gain = float(avg_gain.iloc[-1]) if pd.notna(avg_gain.iloc[-1]) else 0.0
    last_loss = float(avg_loss.iloc[-1]) if pd.notna(avg_loss.iloc[-1]) else 0.0
    if last_loss == 0.0:
        rsi14 = 100.0 if last_gain > 0.0 else 50.0
    else:
        rs = last_gain / last_loss
        rsi14 = 100.0 - (100.0 / (1.0 + rs))

    # MACD(12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    hist = dif - dea

    vol_latest = int(volume.iloc[-1])
    vol_5d_avg = float(volume.tail(5).mean())
    vol_ratio_5d = (vol_latest / vol_5d_avg) if vol_5d_avg > 0 else 1.0

    high_20d = float(high.tail(20).max())
    low_20d = float(low.tail(20).min())

    last_idx = df.index[-1]
    date_str = (
        last_idx.strftime("%Y-%m-%d")
        if hasattr(last_idx, "strftime")
        else str(last_idx)[:10]
    )

    return StockSummary(
        symbol=symbol,
        name=name or symbol,
        currency=currency or ("TWD" if symbol.endswith((".TW", ".TWO")) else "USD"),
        date=date_str,
        close=latest_close,
        change_pct=change_pct,
        volume=vol_latest,
        vol_ratio_5d=vol_ratio_5d,
        ma5=ma5,
        ma20=ma20,
        ma60=ma60,
        rsi14=rsi14,
        macd_dif=float(dif.iloc[-1]),
        macd_dea=float(dea.iloc[-1]),
        macd_hist=float(hist.iloc[-1]),
        high_20d=high_20d,
        low_20d=low_20d,
    )


def fetch_stock_summary(raw_symbol: str) -> StockSummary:
    """同步抓取 yfinance 行情並計算技術指標（建議透過 asyncio.to_thread 呼叫）。"""
    candidates = normalize_symbol_candidates(raw_symbol)
    if not candidates:
        raise ValueError("請提供有效的股票代號，例如 2330 或 NVDA。")

    last_error: Optional[Exception] = None
    for sym in candidates:
        try:
            ticker = yf.Ticker(sym)
            df = ticker.history(period="6mo", auto_adjust=True)
            if df is None or df.empty or len(df) < 26:
                continue

            name = sym
            currency = ""
            try:
                info = ticker.fast_info
                currency = getattr(info, "currency", "") or ""
            except Exception:
                pass
            try:
                full_info = ticker.info
                name = full_info.get("shortName") or full_info.get("longName") or sym
                currency = currency or full_info.get("currency", "")
            except Exception:
                pass

            return compute_indicators_from_df(df, symbol=sym, name=name, currency=currency)
        except Exception as exc:
            last_error = exc

    raise ValueError(
        f"找不到「{raw_symbol}」的有效股市資料，請確認代號是否正確（台股如 2330、美股如 NVDA）。"
    ) from last_error


def format_stock_metrics(s: StockSummary) -> str:
    sign = "+" if s.change_pct >= 0 else ""
    ma60_str = f"{s.ma60:.2f}" if s.ma60 is not None else "N/A"
    macd_state = "多頭（柱狀為正）" if s.macd_hist >= 0 else "空頭（柱狀為負）"
    return (
        f"標的：{s.name} ({s.symbol})\n"
        f"資料日期：{s.date}｜幣別：{s.currency}\n"
        f"最新收盤：{s.close:.2f}（{sign}{s.change_pct:.2f}%）\n"
        f"均線：MA5={s.ma5:.2f} / MA20(月線)={s.ma20:.2f} / MA60(季線)={ma60_str}\n"
        f"RSI(14)：{s.rsi14:.1f}\n"
        f"MACD：DIF={s.macd_dif:.2f}, DEA={s.macd_dea:.2f}（{macd_state}）\n"
        f"成交量：{s.volume:,}（為5日均量的 {s.vol_ratio_5d:.2f} 倍）\n"
        f"近20日區間：高點 {s.high_20d:.2f} / 低點 {s.low_20d:.2f}"
    )


def format_watchlist_item(s: StockSummary) -> str:
    sign = "+" if s.change_pct >= 0 else ""
    ma60_str = f"{s.ma60:.2f}" if s.ma60 is not None else "N/A"
    trend = "站上月線" if s.close >= s.ma20 else "月線下方"
    macd_state = "多頭" if s.macd_hist >= 0 else "空頭"
    return (
        f"• {s.name} ({s.symbol})\n"
        f"  收盤 {s.close:.2f}（{sign}{s.change_pct:.2f}%｜{trend}）\n"
        f"  20日波動：{s.low_20d:.2f} ～ {s.high_20d:.2f}\n"
        f"  買入觀察：月線 {s.ma20:.2f} / 季線 {ma60_str} / 低點 {s.low_20d:.2f}\n"
        f"  動能：RSI {s.rsi14:.1f}｜MACD {macd_state}"
    )


def build_ai_watchlist_report(symbols: List[str]) -> str:
    """抓取 AI 趨勢股清單並產出純文字波動與買入觀察區間報告。"""
    lines = ["📊 AI 趨勢股即時波動與買入觀察報告"]
    success_count = 0
    for raw in symbols:
        sym = raw.strip()
        if not sym:
            continue
        try:
            summary = fetch_stock_summary(sym)
            lines.append(format_watchlist_item(summary))
            success_count += 1
        except Exception:
            lines.append(f"• {sym}：暫時無法取得行情資料")

    if success_count == 0:
        lines.append("目前無法取得任何股票報價，請稍後再試。")
    lines.append("\n※ 觀察區間為技術均線與近20日低點參考，非投資建議。")
    return "\n".join(lines)
