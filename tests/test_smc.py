"""Unit tests for the SMC SOXL/SOXS bidirectional intraday strategy and paper trader."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from wquant import journal
from wquant.config import load_settings
from wquant.smc import ET, SmcParams, compute_causal_htf_bias, run_backtest, run_day_session
from wquant.smc_paper import advance_once, load_ledger, smc_arena_card


def _make_bars(day_str: str, ohlc_soxx: list[tuple[float, float, float, float]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build aligned synthetic SOXX, SOXL (3x), and SOXS (-3x) 5m DataFrames."""
    start = pd.Timestamp(f"{day_str} 09:30", tz=ET)
    idx = pd.date_range(start, periods=len(ohlc_soxx), freq="5min")
    soxx = pd.DataFrame(ohlc_soxx, columns=["open", "high", "low", "close"], index=idx)
    soxx["volume"] = 100_000.0

    # Derive realistic 3x SOXL and -3x SOXS anchored to base prices 30.0 / 50.0
    base_sx = ohlc_soxx[0][0]
    soxl_rows, soxs_rows = [], []
    for o, h, l, c in ohlc_soxx:
        ro, rh, rl, rc = (o / base_sx - 1), (h / base_sx - 1), (l / base_sx - 1), (c / base_sx - 1)
        soxl_rows.append((30 * (1 + 3 * ro), 30 * (1 + 3 * rh), 30 * (1 + 3 * rl), 30 * (1 + 3 * rc)))
        soxs_rows.append((50 * (1 - 3 * ro), 50 * (1 - 3 * rl), 50 * (1 - 3 * rh), 50 * (1 - 3 * rc)))
    soxl = pd.DataFrame(soxl_rows, columns=["open", "high", "low", "close"], index=idx)
    soxl["volume"] = 500_000.0
    soxs = pd.DataFrame(soxs_rows, columns=["open", "high", "low", "close"], index=idx)
    soxs["volume"] = 400_000.0
    return soxx, soxl, soxs


def test_bullish_sweep_mss_fvg_buys_soxl_and_hits_tp():
    # Craft an explicit Bullish SMC sequence on SOXX:
    # - Prior day PDL = 100.00
    # - Bar 0..3 (09:30-09:45): chop above 100.5, establish swing high around 101.0
    # - Bar 4 (09:50): Sweep PDL=100.00 (low 99.60, close back above 100.20)
    # - Bar 5 (09:55): Impulse up leaving Bullish FVG between bar 4 high (100.30) and bar 6 low (100.90)
    # - Bar 6 (10:00): Closes at 101.40 -> breaks swing high 101.0 (Bullish MSS + FVG [100.30~100.90])
    # - Bar 7 (10:05): Retraces into FVG (low 100.70, close 100.85) -> BUY SOXL!
    # - Bar 8 (10:10): Rallies sharply to 103.50 -> hits 2.0R TP!
    ohlc = [
        (100.80, 101.00, 100.60, 100.90),  # 09:30
        (100.90, 101.05, 100.70, 100.80),  # 09:35
        (100.80, 101.10, 100.50, 100.60),  # 09:40 -> swing high 101.10 (confirmed at bar 4)
        (100.60, 100.75, 100.20, 100.30),  # 09:45
        (100.30, 100.35, 99.60, 100.20),   # 09:50 -> Sweep PDL(100.00), low=99.60, close=100.20
        (100.20, 101.20, 100.15, 101.00),  # 09:55 -> strong impulse bar
        (101.00, 101.60, 100.90, 101.50),  # 10:00 -> MSS (>101.10) + Bullish FVG [100.35, 100.90]
        (101.50, 101.50, 100.70, 100.85),  # 10:05 -> Retrace touches FVG <= 100.90 -> BUY SOXL
        (100.85, 103.80, 100.80, 103.60),  # 10:10 -> Hits 2.0R TP!
    ]
    soxx, soxl, soxs = _make_bars("2026-12-15", ohlc)
    params = SmcParams(capital=3000.0, position_frac=0.5, rr_target=2.0, swing_left=2, swing_right=2, htf_bias_enabled=False)
    trades, state = run_day_session(soxx, soxl, soxs, params, pdl=100.00)

    assert len(trades) == 1
    t = trades[0]
    assert t["side"] == "long"
    assert t["symbol"] == "SOXL"
    assert t["pnl"] > 0
    assert "止盈" in t["exit_reason"]
    assert state["position"] is None
    assert state["equity"] > 3000.0


def test_bearish_sweep_mss_fvg_buys_soxs_and_hits_tp():
    # Exact mirror Bearish SMC sequence on SOXX:
    # - Prior day PDH = 100.00
    # - Bar 2 (09:40): swing low 98.90
    # - Bar 4 (09:50): Sweep PDH=100.00 (high 100.40, close back below 99.80)
    # - Bar 5-6 (09:55-10:00): Impulse down breaks 98.90 (Bearish MSS) + Bearish FVG [99.10, 99.65]
    # - Bar 7 (10:05): Retraces up into FVG (high 99.30, close 99.15) -> BUY SOXS!
    # - Bar 8 (10:10): Drops sharply to 96.20 -> SOXS spikes and hits 2.0R TP!
    ohlc = [
        (99.20, 99.40, 99.00, 99.10),   # 09:30
        (99.10, 99.30, 98.95, 99.20),   # 09:35
        (99.20, 99.50, 98.90, 99.40),   # 09:40 -> swing low 98.90
        (99.40, 99.80, 99.25, 99.70),   # 09:45
        (99.70, 100.40, 99.65, 99.80),  # 09:50 -> Sweep PDH(100.00), high=100.40, close=99.80
        (99.80, 99.85, 98.80, 99.00),   # 09:55 -> strong bearish displacement
        (99.00, 99.10, 98.40, 98.50),   # 10:00 -> Bearish MSS (<98.90) + Bearish FVG [99.10, 99.65]
        (98.50, 99.30, 98.50, 99.15),   # 10:05 -> Retrace touches FVG >= 99.10 -> BUY SOXS
        (99.15, 99.20, 96.20, 96.40),   # 10:10 -> SOXX crashes -> SOXS hits 2.0R TP!
    ]
    soxx, soxl, soxs = _make_bars("2026-12-15", ohlc)
    params = SmcParams(capital=3000.0, position_frac=0.5, rr_target=2.0, swing_left=2, swing_right=2, htf_bias_enabled=False)
    trades, state = run_day_session(soxx, soxl, soxs, params, pdh=100.00)

    assert len(trades) == 1
    t = trades[0]
    assert t["side"] == "short"
    assert t["symbol"] == "SOXS"
    assert t["pnl"] > 0
    assert "止盈" in t["exit_reason"]
    assert state["equity"] > 3000.0


def test_structural_stop_loss_exits_cleanly():
    ohlc = [
        (100.80, 101.00, 100.60, 100.90),
        (100.90, 101.05, 100.70, 100.80),
        (100.80, 101.10, 100.50, 100.60),
        (100.60, 100.75, 100.20, 100.30),
        (100.30, 100.35, 99.60, 100.20),   # Sweep PDL=100.00, extreme=99.60
        (100.20, 101.20, 100.15, 101.00),
        (101.00, 101.60, 100.90, 101.50),  # Bullish MSS + FVG
        (101.50, 101.50, 100.70, 100.85),  # Entry BUY SOXL
        (100.85, 100.90, 99.20, 99.30),    # Breaks below stop_soxx (~99.45) -> SL!
    ]
    soxx, soxl, soxs = _make_bars("2026-12-15", ohlc)
    params = SmcParams(capital=3000.0, position_frac=0.5, rr_target=2.0, swing_left=2, swing_right=2, htf_bias_enabled=False)
    trades, state = run_day_session(soxx, soxl, soxs, params, pdl=100.00)

    assert len(trades) == 1
    assert trades[0]["symbol"] == "SOXL"
    assert trades[0]["pnl"] < 0
    assert "止损" in trades[0]["exit_reason"]
    assert state["position"] is None


def test_paper_ledger_advance_and_dashboard_card(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(journal, "STATE", tmp_path)
    settings = load_settings()
    params = SmcParams(capital=3000.0, position_frac=0.5, rr_target=2.0, swing_left=2, swing_right=2, htf_bias_enabled=False)

    # Create two sessions: Dec 14 (gives PDH/PDL) + Dec 15 (bearish setup -> buys SOXS)
    d14_ohlc = [(99.5, 100.00, 98.5, 99.2)] * 4
    d15_ohlc = [
        (99.20, 99.40, 99.00, 99.10),
        (99.10, 99.30, 98.95, 99.20),
        (99.20, 99.50, 98.90, 99.40),
        (99.40, 99.80, 99.25, 99.70),
        (99.70, 100.40, 99.65, 99.80),
        (99.80, 99.85, 98.80, 99.00),
        (99.00, 99.10, 98.40, 98.50),
        (98.50, 99.30, 98.50, 99.15),
        (99.15, 99.20, 96.20, 96.40),
    ]
    a1, b1, c1 = _make_bars("2026-12-14", d14_ohlc)
    a2, b2, c2 = _make_bars("2026-12-15", d15_ohlc)
    soxx = pd.concat([a1, a2])
    soxl = pd.concat([b1, b2])
    soxs = pd.concat([c1, c2])

    book = load_ledger(settings.environment, params)
    # First poll at 09:36 ET (after first 5m bar closes) establishes trade_from at session start
    msg1 = advance_once(book, lambda: (soxx, soxl, soxs), params, datetime(2026, 12, 15, 9, 36, tzinfo=ET))
    assert "SMC模拟盘" in msg1

    # Second poll at 10:16 ET (all 9 bars completed) executes the SOXS trade and hits TP
    msg2 = advance_once(book, lambda: (soxx, soxl, soxs), params, datetime(2026, 12, 15, 10, 16, tzinfo=ET))
    assert "1笔" in msg2
    assert len(book["trades"]) == 1
    assert book["trades"][0]["symbol"] == "SOXS"
    assert book["equity"] > 3000.0

    # Persist & verify dashboard arena card schema
    from wquant.smc_paper import _save_atomic, ledger_path
    _save_atomic(ledger_path(settings.environment), book)
    card = smc_arena_card(settings)
    assert card["key"] == "smc_intraday"
    assert card["equity"] == book["equity"]
    assert card["return_pct"] > 0
    assert "SOXS:1" in card["macro_short_note"]

    # Backtest helper smoke check
    bt = run_backtest(soxx, soxl, soxs, params)
    assert bt["total_trades"] == 1
    assert bt["soxs_trades"] == 1


def test_overnight_24h_session_executes_with_volume_guard_and_ext_sizing():
    # Overnight (OVN) 02:00-02:40 ET on 2026-12-15: Bearish Sweep of PDH -> MSS -> FVG -> BUY SOXS
    start = pd.Timestamp("2026-12-15 02:00", tz=ET)
    ohlc = [
        (99.20, 99.40, 99.00, 99.10),
        (99.10, 99.30, 98.95, 99.20),
        (99.20, 99.50, 98.90, 99.40),
        (99.40, 99.80, 99.25, 99.70),
        (99.70, 100.40, 99.65, 99.80),  # 02:20 OVN Sweep PDH=100.00
        (99.80, 99.85, 98.80, 99.00),
        (99.00, 99.10, 98.40, 98.50),   # 02:30 OVN Bearish MSS + FVG
        (98.50, 99.30, 98.50, 99.15),   # 02:35 OVN Retrace -> BUY SOXS (30% ext sizing)
        (99.15, 99.20, 96.20, 96.40),   # 02:40 OVN Hits 2.0R TP
    ]
    idx = pd.date_range(start, periods=len(ohlc), freq="5min")
    soxx = pd.DataFrame(ohlc, columns=["open", "high", "low", "close"], index=idx)
    soxx["volume"] = 5000.0
    base_sx = ohlc[0][0]
    soxl = pd.DataFrame(
        [(30 * (1 + 3 * (o / base_sx - 1)), 30 * (1 + 3 * (h / base_sx - 1)),
          30 * (1 + 3 * (l / base_sx - 1)), 30 * (1 + 3 * (c / base_sx - 1))) for o, h, l, c in ohlc],
        columns=["open", "high", "low", "close"], index=idx,
    )
    soxl["volume"] = 25000.0
    soxs = pd.DataFrame(
        [(50 * (1 - 3 * (o / base_sx - 1)), 50 * (1 - 3 * (l / base_sx - 1)),
          50 * (1 - 3 * (h / base_sx - 1)), 50 * (1 - 3 * (c / base_sx - 1))) for o, h, l, c in ohlc],
        columns=["open", "high", "low", "close"], index=idx,
    )
    soxs["volume"] = 25000.0

    # 1. With sufficient OVN volume (>= 10,000), OVN trade executes cleanly
    params = SmcParams(sessions_mode="all", allowed_sessions=("OVN", "PRE", "RTH"), capital=3000.0, ext_position_frac=0.30, ext_min_etf_volume=10000.0, swing_left=2, swing_right=2, htf_bias_enabled=False)
    trades, _ = run_day_session(soxx, soxl, soxs, params, pdh=100.00)
    assert len(trades) == 1
    assert trades[0]["symbol"] == "SOXS"
    assert trades[0]["session"] == "OVN"
    assert trades[0]["qty"] * trades[0]["entry_price"] <= 3000.0 * 0.30 + 1.0
    assert trades[0]["pnl"] > 0

    # 2. With dead OVN volume (< 10,000), entry is blocked by liquidity guard
    soxs_thin = soxs.copy()
    soxs_thin["volume"] = 500.0
    trades_thin, _ = run_day_session(soxx, soxl, soxs_thin, params, pdh=100.00)
    assert len(trades_thin) == 0


def test_htf_1h_bias_is_strictly_causal_zero_lookahead():
    """Mutating future prices must NEVER alter any earlier 1H HTF bias value."""
    idx = pd.date_range("2026-12-10 04:00", periods=480, freq="5min", tz=ET)
    prices = [100.0 + 0.05 * i for i in range(len(idx))]
    df1 = pd.DataFrame({"close": prices}, index=idx)
    b1 = compute_causal_htf_bias(df1, fast_span=12, slow_span=36)

    # Crash everything from bar 300 onward — all bias values strictly before bar 300's hour must be identical!
    df2 = df1.copy()
    cut_hour = idx[300].floor("h")
    df2.loc[df2.index >= cut_hour, "close"] = 10.0
    b2 = compute_causal_htf_bias(df2, fast_span=12, slow_span=36)

    before_mask = idx < cut_hour
    assert (b1[before_mask] == b2[before_mask]).all()
    # Even the FIRST 5m bar inside cut_hour uses shift(1) (the prior completed hour), so it cannot see the crash yet!
    first_in_cut = idx[idx >= cut_hour][0]
    assert b1.loc[first_in_cut] == b2.loc[first_in_cut]
