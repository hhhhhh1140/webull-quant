"""Unit tests for support zone monitor and 5m stabilization analysis."""
from __future__ import annotations

from datetime import datetime

import pandas as pd

from wquant.smc import ET
from wquant.support_monitor import (
    CST,
    SupportMonitorConfig,
    analyze_stabilization,
    format_wechat_message,
    in_active_window_cst,
)


def _bars(ohlcv: list[tuple[float, float, float, float, float]]) -> pd.DataFrame:
    idx = pd.date_range("2026-12-17 09:30", periods=len(ohlcv), freq="5min", tz=ET)
    return pd.DataFrame(ohlcv, columns=["open", "high", "low", "close", "volume"], index=idx)


def test_zone1_stabilization_buy_signal():
    cfg = SupportMonitorConfig()
    # Downtrend into Zone 1 (136.8-137.4), then pin bar + no new low + bullish reclaim
    sx_rows = [(139.0 - 0.15 * i, 139.1 - 0.15 * i, 138.8 - 0.15 * i, 138.9 - 0.15 * i, 100000) for i in range(10)]
    sx_rows += [
        (137.40, 137.45, 136.60, 137.25, 150000),  # long lower wick pin bar
        (137.25, 137.65, 137.15, 137.38, 160000),  # higher low, bullish close, reclaims EMA9/zone
    ]
    sl_rows = [(37.8 - 0.12 * i, 37.9 - 0.12 * i, 37.6 - 0.12 * i, 37.7 - 0.12 * i, 300000) for i in range(10)]
    sl_rows += [
        (36.40, 36.45, 35.75, 36.15, 420000),
        (36.15, 36.50, 36.05, 36.30, 450000),
    ]
    res = analyze_stabilization(_bars(sx_rows), _bars(sl_rows), cfg, nq_info=(True, "NQ=F 企稳"))
    assert res["zone"] == "ZONE1"
    assert res["verdict_code"] == "ZONE1_BUY"
    assert res["score"] >= 4
    title, body = format_wechat_message(res)
    assert "止跌" in title
    assert "32.8" in body


def test_broken_stop_warns_not_to_catch_knife():
    cfg = SupportMonitorConfig()
    sx_rows = [(136.0 - 0.25 * i, 136.1 - 0.25 * i, 135.7 - 0.25 * i, 135.8 - 0.25 * i, 120000) for i in range(12)]
    sl_rows = [(35.5 - 0.25 * i, 35.6 - 0.25 * i, 35.1 - 0.25 * i, 35.2 - 0.25 * i, 300000) for i in range(12)]
    res = analyze_stabilization(_bars(sx_rows), _bars(sl_rows), cfg, nq_info=(False, "NQ=F 走弱"))
    assert res["zone"] == "BROKEN"
    assert res["verdict_code"] == "BROKEN"
    assert "不接飞刀" in res["verdict_title"]


def test_active_window_cst_respects_sleep_hours():
    cfg = SupportMonitorConfig(active_start_cst="17:00", active_end_cst="00:30")
    assert in_active_window_cst(datetime(2026, 12, 17, 17, 30, tzinfo=CST), cfg)
    assert in_active_window_cst(datetime(2026, 12, 17, 23, 50, tzinfo=CST), cfg)
    assert in_active_window_cst(datetime(2026, 12, 18, 0, 20, tzinfo=CST), cfg)
    assert not in_active_window_cst(datetime(2026, 12, 18, 1, 15, tzinfo=CST), cfg)
    assert not in_active_window_cst(datetime(2026, 12, 17, 11, 0, tzinfo=CST), cfg)

    cfg_24h = SupportMonitorConfig(active_start_cst="00:00", active_end_cst="24:00")
    assert in_active_window_cst(datetime(2026, 12, 17, 11, 0, tzinfo=CST), cfg_24h)
    assert in_active_window_cst(datetime(2026, 12, 18, 3, 30, tzinfo=CST), cfg_24h)
    assert in_active_window_cst(datetime(2026, 12, 18, 23, 59, 59, tzinfo=CST), cfg_24h)
