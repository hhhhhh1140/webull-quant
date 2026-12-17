"""SMC (Smart Money Concepts) V2 causal bidirectional strategy for SOXL / SOXS.

Architecture (strictly zero look-ahead):
- Structural analysis (Liquidity Sweep -> MSS -> FVG retrace) runs strictly on
  the underlying benchmark `SOXX` to avoid 3x leveraged ETF decay distortion.
- Causal 1H HTF Bias (`htf_bias_enabled=True`): computed strictly from completed
  1H SOXX bars via `.shift(1)` (EMA fast vs EMA slow). Bullish 1H bias -> only
  buy `SOXL`; Bearish 1H bias -> only buy `SOXS`.
- Clean session design: Overnight (`OVN`) builds `ONH/ONL` liquidity pools without
  trading thin overnight chop; entries execute in `PRE` (04:15-09:10 ET, 30% size)
  and `RTH` (09:45-15:15 ET, 50% size), strictly flattening all positions at `15:50 ET`
  (never dragging into 16:00 closing auction or thin after-hours `ATH`).
- Confirmed fractal pivots (`swing_left=3, swing_right=3`) only become visible at
  bar `i` for pivot `k = i - swing_right`; entries fill conservatively at bar close
  with session-aware spread, slippage, and order fees.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import requests

ET = ZoneInfo("America/New_York")
YAHOO_HEADERS = {"User-Agent": "Mozilla/5.0"}
_XNYS = xcals.get_calendar("XNYS")


@dataclass(frozen=True)
class SmcParams:
    anchor_symbol: str = "SOXX"
    long_symbol: str = "SOXL"
    short_symbol: str = "SOXS"
    interval: str = "5m"
    market_source: str = "auto"          # auto (futu -> yahoo) | futu | yahoo
    sessions_mode: str = "all"           # all (uses OVN/PRE/RTH bars, trades allowed_sessions) | rth
    allowed_sessions: tuple[str, ...] = ("PRE", "RTH")
    htf_bias_enabled: bool = True        # Strictly causal completed-1H EMA trend filter
    htf_ema_fast: int = 12               # Completed 1H EMA fast span
    htf_ema_slow: int = 36               # Completed 1H EMA slow span
    capital: float = 3000.0
    position_frac: float = 0.50          # RTH position sizing fraction
    ext_position_frac: float = 0.30      # Extended-hours (PRE/OVN/ATH) conservative sizing
    ext_min_etf_volume: float = 10000.0  # Minimum 5m volume on SOXL/SOXS during extended hours
    swing_left: int = 3                  # Cleaner 3-bar structural pivots (filters 5m noise)
    swing_right: int = 3                 # Strictly causal: confirmed only at i = k + swing_right
    liquidity_lookback: int = 36
    mss_window_bars: int = 8
    fvg_ttl_bars: int = 12
    min_fvg_pct: float = 0.0008
    require_fvg: bool = True
    entry_start: str = "09:45"           # RTH entry start (skips opening 15m chaos)
    entry_end: str = "15:15"             # RTH entry end
    exit_time: str = "15:50"             # Strictly flatten RTH positions at 15:50 ET
    ext_exit_time: str = "19:50"         # Flatten ATH positions if ATH is enabled
    rth_flatten_1550: bool = True        # Never drag RTH/PRE positions into 16:00 closing auction / ATH
    sl_buffer_pct: float = 0.0015
    min_risk_pct: float = 0.003
    max_risk_pct: float = 0.025
    max_etf_stop_pct: float = 0.08
    rr_target: float = 2.0
    breakeven_r: float = 0.0             # 0.0 = let clean 2.0R winners breathe without premature BE whipsaw
    max_trades_per_day: int = 4
    max_ext_trades_per_day: int = 2
    max_daily_loss_pct: float = 0.04
    cooldown_bars: int = 2
    spread_bps: float = 4.0
    slippage_bps: float = 4.0
    ext_spread_bps: float = 18.0         # Realistic wider spread for PRE/OVN/ATH
    ext_slippage_bps: float = 10.0       # Realistic extra slippage for PRE/OVN/ATH
    fee_per_order: float = 0.10


def _parse_hhmm(hhmm: str) -> time:
    h, m = hhmm.split(":")
    return time(int(h), int(m))


def session_of(ts: pd.Timestamp | datetime) -> str:
    """Classify an ET timestamp into OVN / PRE / RTH / ATH."""
    t = ts.time()
    if time(9, 30) <= t < time(16, 0):
        return "RTH"
    if time(4, 0) <= t < time(9, 30):
        return "PRE"
    if time(16, 0) <= t < time(20, 0):
        return "ATH"
    return "OVN"


def trading_day_for_ts(ts: pd.Timestamp | datetime) -> date:
    """Map an ET timestamp to its US 24h trading day (20:00 ET rolls into next NYSE session)."""
    et_ts = pd.Timestamp(ts)
    et_ts = et_ts.tz_convert(ET) if et_ts.tzinfo else et_ts.tz_localize(ET)
    d = et_ts.date()
    if et_ts.time() >= time(20, 0):
        nxt = (
            _XNYS.next_session(pd.Timestamp(d))
            if _XNYS.is_session(pd.Timestamp(d))
            else _XNYS.date_to_session(pd.Timestamp(d) + pd.Timedelta(days=1), direction="next")
        )
        return nxt.date()
    if not _XNYS.is_session(pd.Timestamp(d)):
        return _XNYS.date_to_session(pd.Timestamp(d), direction="next").date()
    return d


def compute_causal_htf_bias(
    soxx: pd.DataFrame,
    *,
    fast_span: int = 12,
    slow_span: int = 36,
) -> pd.Series:
    """Compute strictly causal 1H EMA trend bias (+1 bull, -1 bear, 0 neutral).

    Resamples SOXX closes into 1H bars (`label='left', closed='left'`, so the bar
    labeled `H:00` closes at `H+1:00`), then `.shift(1)` guarantees that every 5m
    bar inside `[H:00, H:55]` ONLY sees completed 1H bars up to `(H-1):00 -> H:00`.
    Zero look-ahead by construction.
    """
    if soxx.empty:
        return pd.Series(dtype=int)
    idx_utc = soxx.index.tz_convert("UTC")
    s_utc = pd.Series(soxx["close"].to_numpy(dtype=float), index=idx_utc)
    bars_1h = s_utc.resample("1h", label="left", closed="left").last().dropna()
    if len(bars_1h) < 2:
        return pd.Series(0, index=soxx.index, dtype=int)
    ef = bars_1h.ewm(span=fast_span, adjust=False).mean().shift(1)
    es = bars_1h.ewm(span=slow_span, adjust=False).mean().shift(1)
    h_keys = idx_utc.floor("h")
    ef_aligned = ef.reindex(h_keys, method="ffill")
    es_aligned = es.reindex(h_keys, method="ffill")
    bias = np.where(
        ef_aligned.notna() & es_aligned.notna() & (ef_aligned > es_aligned),
        1,
        np.where(ef_aligned.notna() & es_aligned.notna() & (ef_aligned < es_aligned), -1, 0),
    )
    return pd.Series(bias, index=soxx.index, dtype=int)


def _fill_price(price: float, side: str, params: SmcParams, session: str = "RTH") -> float:
    if session == "RTH":
        spread, slip = params.spread_bps, params.slippage_bps
    else:
        spread, slip = params.ext_spread_bps, params.ext_slippage_bps
    cost_rate = (spread * 0.5 + slip) / 10000.0
    if side == "BUY":
        return round(price * (1.0 + cost_rate), 4)
    return round(price * (1.0 - cost_rate), 4)


def _in_entry_window(cur_t: time, sess: str, params: SmcParams) -> bool:
    """Check whether new entries are allowed at `cur_t` (ET) in `sess`."""
    if params.sessions_mode == "rth":
        return sess == "RTH" and _parse_hhmm(params.entry_start) <= cur_t <= _parse_hhmm(params.entry_end)
    if sess not in params.allowed_sessions:
        return False
    if sess == "RTH":
        return _parse_hhmm(params.entry_start) <= cur_t <= _parse_hhmm(params.entry_end)
    if sess == "PRE":
        return time(4, 15) <= cur_t <= time(9, 10)
    if sess == "ATH":
        return time(16, 15) <= cur_t <= time(19, 15)
    # OVN
    if time(3, 55) <= cur_t < time(4, 10) or time(19, 30) <= cur_t < time(20, 10):
        return False
    return True


def fetch_yahoo_intraday(
    symbol: str,
    *,
    days: int = 60,
    interval: str = "5m",
    include_prepost: bool = False,
) -> pd.DataFrame:
    """Fetch intraday OHLCV bars from Yahoo Finance in ET."""
    rng = f"{max(1, min(int(days), 60))}d"
    pp = "true" if include_prepost else "false"
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        f"?range={rng}&interval={interval}&includePrePost={pp}"
    )
    resp = requests.get(url, headers=YAHOO_HEADERS, timeout=20)
    resp.raise_for_status()
    payload = resp.json()
    res = (payload.get("chart") or {}).get("result")
    if not res:
        raise RuntimeError(f"Yahoo intraday empty result for {symbol}")
    item = res[0]
    ts = item.get("timestamp") or []
    quote = ((item.get("indicators") or {}).get("quote") or [{}])[0]
    if not ts:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "session"])
    idx = pd.to_datetime(ts, unit="s", utc=True).tz_convert(ET)
    df = pd.DataFrame(
        {
            "open": quote.get("open"),
            "high": quote.get("high"),
            "low": quote.get("low"),
            "close": quote.get("close"),
            "volume": quote.get("volume"),
        },
        index=idx,
    )
    df = df.dropna(subset=["open", "high", "low", "close"])
    df["volume"] = df["volume"].fillna(0.0).astype(float)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    if not include_prepost:
        t_series = df.index.time
        df = df[(t_series >= time(9, 30)) & (t_series < time(16, 0))]
    df["session"] = [session_of(t) for t in df.index]
    return df


def _resample_from_5m(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    if interval == "5m" or df.empty:
        return df
    mins = int(interval.rstrip("m"))
    agg = df.resample(f"{mins}min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    ).dropna(subset=["open", "high", "low", "close"])
    agg["session"] = [session_of(t) for t in agg.index]
    return agg


def fetch_futu_intraday(
    symbol: str,
    *,
    days: int = 10,
    interval: str = "5m",
) -> pd.DataFrame:
    """Fetch full 24h (OVN + PRE + RTH + ATH) 5m bars from local Futu OpenD."""
    from .futu_gateway import FutuMarket, sanitize_futu_0400_spikes

    now_et = datetime.now(ET)
    fm = FutuMarket(lambda: datetime.now(ET))
    try:
        end_d = now_et.date()
        start_d = end_d - timedelta(days=max(int(days), 5))
        parts: list[pd.DataFrame] = []
        if days > 3:
            cur_s = start_d
            while cur_s <= end_d:
                cur_e = min(end_d, cur_s + timedelta(days=9))
                h = fm._history_bars(symbol, 5, cur_s, cur_e)
                if not h.empty:
                    parts.append(h)
                cur_s = cur_e + timedelta(days=1)
        live = fm._cur_bars(symbol, 5, 600)
        if not live.empty:
            parts.append(live)
    finally:
        fm.close()

    if not parts:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "session"])
    df = pd.concat(parts)
    df = df.loc[~df.index.duplicated(keep="last")].sort_index()
    df = sanitize_futu_0400_spikes(df)
    if "session" not in df.columns:
        df["session"] = [session_of(t) for t in df.index]
    return _resample_from_5m(df, interval)


def fetch_smc_bundle(
    params: SmcParams,
    *,
    days: int = 60,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fetch aligned (SOXX, SOXL, SOXS) intraday bars using configured source."""
    want_ext = params.sessions_mode == "all"
    use_futu = params.market_source == "futu" or (params.market_source == "auto" and want_ext)

    if use_futu:
        try:
            soxx = fetch_futu_intraday(params.anchor_symbol, days=days, interval=params.interval)
            soxl = fetch_futu_intraday(params.long_symbol, days=days, interval=params.interval)
            soxs = fetch_futu_intraday(params.short_symbol, days=days, interval=params.interval)
            common = soxx.index.intersection(soxl.index).intersection(soxs.index)
            if len(common) > 0:
                return soxx.loc[common].copy(), soxl.loc[common].copy(), soxs.loc[common].copy()
        except Exception:
            if params.market_source == "futu":
                raise

    soxx = fetch_yahoo_intraday(params.anchor_symbol, days=days, interval=params.interval, include_prepost=want_ext)
    soxl = fetch_yahoo_intraday(params.long_symbol, days=days, interval=params.interval, include_prepost=want_ext)
    soxs = fetch_yahoo_intraday(params.short_symbol, days=days, interval=params.interval, include_prepost=want_ext)
    common = soxx.index.intersection(soxl.index).intersection(soxs.index)
    return soxx.loc[common].copy(), soxl.loc[common].copy(), soxs.loc[common].copy()


def split_sessions(
    soxx: pd.DataFrame,
    soxl: pd.DataFrame,
    soxs: pd.DataFrame,
    *,
    as_of: pd.Timestamp | None = None,
    interval: str = "5m",
    sessions_mode: str = "all",
) -> list[tuple[date, pd.DataFrame, pd.DataFrame, pd.DataFrame, float | None, float | None]]:
    """Group aligned bars by US trading day (20:00 prev ET -> 20:00 ET in 24h mode)."""
    step = pd.Timedelta(minutes=int(interval.rstrip("m")))
    common = soxx.index.intersection(soxl.index).intersection(soxs.index)
    if as_of is not None:
        cutoff = pd.Timestamp(as_of)
        cutoff = cutoff.tz_convert(ET) if cutoff.tzinfo else cutoff.tz_localize(ET)
        common = common[(common + step) <= cutoff]
    if len(common) == 0:
        return []

    soxx_c, soxl_c, soxs_c = soxx.loc[common], soxl.loc[common], soxs.loc[common]
    if sessions_mode == "rth":
        t_arr = common.time
        rth_mask = (t_arr >= time(9, 30)) & (t_arr < time(16, 0))
        common = common[rth_mask]
        soxx_c, soxl_c, soxs_c = soxx_c.loc[common], soxl_c.loc[common], soxs_c.loc[common]
        if len(common) == 0:
            return []
        day_labels = np.array(common.date)
    else:
        day_labels = np.array([trading_day_for_ts(t) for t in common])

    days = sorted(set(day_labels))
    out = []
    prev_high: float | None = None
    prev_low: float | None = None
    for d in days:
        mask = day_labels == d
        a, b, c = soxx_c.loc[mask], soxl_c.loc[mask], soxs_c.loc[mask]
        out.append((d, a, b, c, prev_high, prev_low))
        if len(a) > 0:
            rth_a = a[[session_of(t) == "RTH" for t in a.index]]
            ref = rth_a if not rth_a.empty else a
            prev_high = float(ref["high"].max())
            prev_low = float(ref["low"].min())
    return out


def _find_impulse_fvg(
    highs: np.ndarray,
    lows: np.ndarray,
    start_idx: int,
    end_idx: int,
    direction: str,
    min_gap: float,
) -> tuple[float, float, int] | None:
    """Locate the freshest valid 3-bar FVG within [start_idx, end_idx]."""
    lo_scan = max(2, start_idx)
    for j in range(end_idx, lo_scan - 1, -1):
        if direction == "long":
            gap_low = float(highs[j - 2])
            gap_high = float(lows[j])
            if gap_high > gap_low and (gap_high - gap_low) >= min_gap:
                return gap_low, gap_high, j - 1
        else:
            gap_low = float(highs[j])
            gap_high = float(lows[j - 2])
            if gap_high > gap_low and (gap_high - gap_low) >= min_gap:
                return gap_low, gap_high, j - 1
    return None


def run_day_session(
    soxx: pd.DataFrame,
    soxl: pd.DataFrame,
    soxs: pd.DataFrame,
    params: SmcParams,
    *,
    opening_capital: float | None = None,
    pdh: float | None = None,
    pdl: float | None = None,
    trade_from: pd.Timestamp | None = None,
    htf_bias: pd.Series | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run causal SMC simulation over one trading day's aligned bars."""
    cap = float(params.capital if opening_capital is None else opening_capital)
    cash = cap
    trades: list[dict[str, Any]] = []
    events: list[str] = []

    t_rth_exit = _parse_hhmm(params.exit_time)
    t_ath_exit = _parse_hhmm(params.ext_exit_time)

    n = len(soxx)
    if n == 0:
        return trades, {
            "opening_capital": cap,
            "cash": cash,
            "realized_pnl": 0.0,
            "unrealized_pnl": 0.0,
            "equity": cash,
            "position": None,
            "pending_setup": None,
            "active_sweeps": {},
            "htf_bias": 0,
            "events": events,
        }

    ts_list = soxx.index
    sess_list = [session_of(t) for t in ts_list]

    if htf_bias is not None and not htf_bias.empty:
        bias_arr = htf_bias.reindex(ts_list, method="ffill").fillna(0).to_numpy(dtype=int)
    elif params.htf_bias_enabled:
        bias_arr = compute_causal_htf_bias(
            soxx, fast_span=params.htf_ema_fast, slow_span=params.htf_ema_slow
        ).to_numpy(dtype=int)
    else:
        bias_arr = np.zeros(n, dtype=int)

    sx_o = soxx["open"].to_numpy(dtype=float)
    sx_h = soxx["high"].to_numpy(dtype=float)
    sx_l = soxx["low"].to_numpy(dtype=float)
    sx_c = soxx["close"].to_numpy(dtype=float)

    sl_h = soxl["high"].to_numpy(dtype=float)
    sl_l = soxl["low"].to_numpy(dtype=float)
    sl_c = soxl["close"].to_numpy(dtype=float)
    sl_v = soxl["volume"].to_numpy(dtype=float) if "volume" in soxl.columns else np.full(n, 1e6)

    ss_h = soxs["high"].to_numpy(dtype=float)
    ss_l = soxs["low"].to_numpy(dtype=float)
    ss_c = soxs["close"].to_numpy(dtype=float)
    ss_v = soxs["volume"].to_numpy(dtype=float) if "volume" in soxs.columns else np.full(n, 1e6)

    bsl_pool: list[dict[str, Any]] = []
    ssl_pool: list[dict[str, Any]] = []
    if pdh is not None:
        bsl_pool.append({"price": float(pdh), "bar_idx": -1, "source": "PDH", "swept": False})
    if pdl is not None:
        ssl_pool.append({"price": float(pdl), "bar_idx": -1, "source": "PDL", "swept": False})

    swing_highs: list[tuple[int, float]] = []
    swing_lows: list[tuple[int, float]] = []

    ovn_hi, ovn_lo = None, None
    pre_hi, pre_lo = None, None
    injected_ovn = False
    injected_pre = False

    bull_sweep: dict[str, Any] | None = None
    bear_sweep: dict[str, Any] | None = None
    pending: dict[str, Any] | None = None
    pos: dict[str, Any] | None = None

    realized_pnl = 0.0
    trades_opened = 0
    ext_trades_opened = 0
    cooldown_until = -1

    tf_ts = None
    if trade_from is not None:
        tf_ts = pd.Timestamp(trade_from)
        tf_ts = tf_ts.tz_convert(ET) if tf_ts.tzinfo else tf_ts.tz_localize(ET)

    def _etf_arrays(symbol: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if symbol == params.long_symbol:
            return sl_h, sl_l, sl_c, sl_v
        return ss_h, ss_l, ss_c, ss_v

    def _close_position(i: int, exit_etf_raw: float, reason: str) -> None:
        nonlocal cash, realized_pnl, pos, cooldown_until
        assert pos is not None
        sess = sess_list[i]
        fill_px = _fill_price(exit_etf_raw, "SELL", params, session=sess)
        qty = int(pos["qty"])
        proceeds = fill_px * qty - params.fee_per_order
        cash += proceeds
        cost = pos["entry_fill"] * qty + params.fee_per_order
        pnl = proceeds - cost
        pnl_pct = pnl / cost if cost > 0 else 0.0
        realized_pnl += pnl
        t_str = ts_list[i].strftime("%H:%M")
        trade_rec = {
            "day": trading_day_for_ts(ts_list[i]).isoformat() if params.sessions_mode == "all" else ts_list[i].date().isoformat(),
            "side": pos["side"],
            "symbol": pos["symbol"],
            "session": pos["session"],
            "exit_session": sess,
            "qty": qty,
            "entry_time": pos["entry_time"],
            "exit_time": ts_list[i].isoformat(),
            "entry_price": round(pos["entry_fill"], 4),
            "exit_price": round(fill_px, 4),
            "entry_soxx": round(pos["entry_soxx"], 4),
            "exit_soxx": round(float(sx_c[i]), 4),
            "stop_soxx": round(pos["stop_soxx"], 4),
            "tp_soxx": round(pos["tp_soxx"], 4),
            "fvg_zone": pos["fvg_zone"],
            "sweep_source": pos["sweep_source"],
            "pnl": round(pnl, 2),
            "pnl_pct": round(pnl_pct, 5),
            "exit_reason": reason,
        }
        trades.append(trade_rec)
        events.append(
            f"{t_str} ET[{sess}] 平仓 {pos['symbol']} {qty}股 @{fill_px:.2f} ({reason}) "
            f"盈亏 ${pnl:+.2f} ({pnl_pct:+.2%})"
        )
        pos = None
        cooldown_until = i + params.cooldown_bars

    for i in range(n):
        ts = ts_list[i]
        cur_t = ts.time()
        sess = sess_list[i]
        t_str = ts.strftime("%H:%M")
        can_trade_now = tf_ts is None or ts >= tf_ts

        # Track OVN / PRE session liquidity boundaries
        if sess == "OVN":
            ovn_hi = float(sx_h[i]) if ovn_hi is None else max(ovn_hi, float(sx_h[i]))
            ovn_lo = float(sx_l[i]) if ovn_lo is None else min(ovn_lo, float(sx_l[i]))
        elif sess == "PRE":
            if not injected_ovn and ovn_hi is not None and ovn_lo is not None:
                bsl_pool.append({"price": ovn_hi, "bar_idx": -1, "source": "ONH", "swept": False})
                ssl_pool.append({"price": ovn_lo, "bar_idx": -1, "source": "ONL", "swept": False})
                injected_ovn = True
            pre_hi = float(sx_h[i]) if pre_hi is None else max(pre_hi, float(sx_h[i]))
            pre_lo = float(sx_l[i]) if pre_lo is None else min(pre_lo, float(sx_l[i]))
        elif sess == "RTH" and not injected_pre:
            if not injected_ovn and ovn_hi is not None and ovn_lo is not None:
                bsl_pool.append({"price": ovn_hi, "bar_idx": -1, "source": "ONH", "swept": False})
                ssl_pool.append({"price": ovn_lo, "bar_idx": -1, "source": "ONL", "swept": False})
                injected_ovn = True
            if pre_hi is not None and pre_lo is not None:
                bsl_pool.append({"price": pre_hi, "bar_idx": -1, "source": "PMH", "swept": False})
                ssl_pool.append({"price": pre_lo, "bar_idx": -1, "source": "PML", "swept": False})
            injected_pre = True

        # ---- 1. Manage open position on bar i ----
        if pos is not None:
            eh, el, ec, _ = _etf_arrays(pos["symbol"])
            is_long = pos["side"] == "long"
            soxx_sl_hit = (sx_l[i] <= pos["stop_soxx"]) if is_long else (sx_h[i] >= pos["stop_soxx"])
            etf_hard_stop_px = pos["entry_fill"] * (1.0 - params.max_etf_stop_pct)
            etf_sl_hit = el[i] <= etf_hard_stop_px
            soxx_tp_hit = (sx_h[i] >= pos["tp_soxx"]) if is_long else (sx_l[i] <= pos["tp_soxx"])
            hit_rth_flat = (params.rth_flatten_1550 or params.sessions_mode == "rth") and sess == "RTH" and cur_t >= t_rth_exit
            hit_ath_flat = sess == "ATH" and cur_t >= t_ath_exit

            if etf_sl_hit or soxx_sl_hit:
                if etf_sl_hit and not soxx_sl_hit:
                    _close_position(i, min(float(ec[i]), etf_hard_stop_px), "ETF硬止损")
                else:
                    _close_position(i, float(ec[i]), "SMC结构止损" if not pos["be_armed"] else "保本止损")
            elif soxx_tp_hit:
                ratio = (
                    (pos["tp_soxx"] - pos["entry_soxx"]) / pos["entry_soxx"]
                    if is_long
                    else (pos["entry_soxx"] - pos["tp_soxx"]) / pos["entry_soxx"]
                )
                est_tp_etf = min(float(eh[i]), max(float(ec[i]), pos["entry_fill"] * (1.0 + 3.0 * ratio)))
                _close_position(i, est_tp_etf, f"SMC止盈({params.rr_target:.1f}R)")
            elif hit_rth_flat or hit_ath_flat:
                _close_position(i, float(ec[i]), "尾盘强平")
            else:
                if params.breakeven_r > 0 and not pos["be_armed"]:
                    be_trigger = (
                        pos["entry_soxx"] + params.breakeven_r * pos["risk_soxx"]
                        if is_long
                        else pos["entry_soxx"] - params.breakeven_r * pos["risk_soxx"]
                    )
                    hit_be = (sx_h[i] >= be_trigger) if is_long else (sx_l[i] <= be_trigger)
                    if hit_be:
                        pos["stop_soxx"] = pos["entry_soxx"]
                        pos["be_armed"] = True
                        events.append(
                            f"{t_str} ET[{sess}] {pos['symbol']} 浮盈达 {params.breakeven_r:.1f}R，止损移至保本位 SOXX {pos['entry_soxx']:.2f}"
                        )

        # ---- 2. Confirm new fractal swings (strictly causal: k = i - swing_right) ----
        k = i - params.swing_right
        if k >= params.swing_left:
            win_h = sx_h[k - params.swing_left : i + 1]
            win_l = sx_l[k - params.swing_left : i + 1]
            if sx_h[k] == win_h.max() and sx_h[k] > sx_h[k - 1]:
                swing_highs.append((k, float(sx_h[k])))
                bsl_pool.append({"price": float(sx_h[k]), "bar_idx": k, "source": f"SH@{ts_list[k]:%H:%M}", "swept": False})
            if sx_l[k] == win_l.min() and sx_l[k] < sx_l[k - 1]:
                swing_lows.append((k, float(sx_l[k])))
                ssl_pool.append({"price": float(sx_l[k]), "bar_idx": k, "source": f"SL@{ts_list[k]:%H:%M}", "swept": False})

        bsl_pool = [x for x in bsl_pool if not x["swept"] and (x["bar_idx"] == -1 or i - x["bar_idx"] <= params.liquidity_lookback)]
        ssl_pool = [x for x in ssl_pool if not x["swept"] and (x["bar_idx"] == -1 or i - x["bar_idx"] <= params.liquidity_lookback)]

        # ---- 3. Detect Liquidity Sweeps on bar i ----
        swept_ssl = [x for x in ssl_pool if sx_l[i] < x["price"] and sx_c[i] > x["price"]]
        if swept_ssl:
            target = min(swept_ssl, key=lambda x: x["price"])
            for x in swept_ssl:
                x["swept"] = True
            ref_high = swing_highs[-1][1] if swing_highs else float(sx_h[max(0, i - 3) : i].max()) if i > 0 else float(sx_h[i])
            bull_sweep = {
                "level": target["price"],
                "source": target["source"],
                "extreme": float(sx_l[i]),
                "bar_idx": i,
                "mss_ref": float(ref_high),
            }
            events.append(f"{t_str} ET[{sess}] [Sweep多] SOXX 刺破 {target['source']}({target['price']:.2f}) 最低 {sx_l[i]:.2f} 收回 {sx_c[i]:.2f}")

        swept_bsl = [x for x in bsl_pool if sx_h[i] > x["price"] and sx_c[i] < x["price"]]
        if swept_bsl:
            target = max(swept_bsl, key=lambda x: x["price"])
            for x in swept_bsl:
                x["swept"] = True
            ref_low = swing_lows[-1][1] if swing_lows else float(sx_l[max(0, i - 3) : i].min()) if i > 0 else float(sx_l[i])
            bear_sweep = {
                "level": target["price"],
                "source": target["source"],
                "extreme": float(sx_h[i]),
                "bar_idx": i,
                "mss_ref": float(ref_low),
            }
            events.append(f"{t_str} ET[{sess}] [Sweep空] SOXX 刺破 {target['source']}({target['price']:.2f}) 最高 {sx_h[i]:.2f} 回落 {sx_c[i]:.2f}")

        # ---- 4. Check MSS + FVG formation after active sweeps ----
        if bull_sweep is not None:
            if i - bull_sweep["bar_idx"] > params.mss_window_bars or sx_c[i] < bull_sweep["extreme"]:
                bull_sweep = None
            elif i > bull_sweep["bar_idx"] and sx_c[i] > bull_sweep["mss_ref"] and sx_c[i] > sx_o[i]:
                fvg = _find_impulse_fvg(
                    sx_h, sx_l, bull_sweep["bar_idx"], i, "long", params.min_fvg_pct * float(sx_c[i])
                )
                if fvg is None and not params.require_fvg:
                    mid = 0.5 * (bull_sweep["extreme"] + float(sx_h[i]))
                    fvg = (mid * 0.999, mid * 1.001, i)
                if fvg is not None:
                    fvg_lo, fvg_hi, _ = fvg
                    stop_sx = bull_sweep["extreme"] * (1.0 - params.sl_buffer_pct)
                    risk_pct = (fvg_hi - stop_sx) / fvg_hi if fvg_hi > 0 else 0.0
                    if params.min_risk_pct <= risk_pct <= params.max_risk_pct:
                        pending = {
                            "side": "long",
                            "symbol": params.long_symbol,
                            "fvg_low": round(fvg_lo, 4),
                            "fvg_high": round(fvg_hi, 4),
                            "stop_soxx": round(stop_sx, 4),
                            "sweep_source": bull_sweep["source"],
                            "created_bar": i,
                            "created_time": ts.isoformat(),
                            "expires_bar": i + params.fvg_ttl_bars,
                        }
                        events.append(
                            f"{t_str} ET[{sess}] [看涨MSS+FVG] SOXX 破位 {bull_sweep['mss_ref']:.2f} → "
                            f"等待回踩 FVG [{fvg_lo:.2f}~{fvg_hi:.2f}] 买 {params.long_symbol}"
                        )
                bull_sweep = None

        if bear_sweep is not None:
            if i - bear_sweep["bar_idx"] > params.mss_window_bars or sx_c[i] > bear_sweep["extreme"]:
                bear_sweep = None
            elif i > bear_sweep["bar_idx"] and sx_c[i] < bear_sweep["mss_ref"] and sx_c[i] < sx_o[i]:
                fvg = _find_impulse_fvg(
                    sx_h, sx_l, bear_sweep["bar_idx"], i, "short", params.min_fvg_pct * float(sx_c[i])
                )
                if fvg is None and not params.require_fvg:
                    mid = 0.5 * (bear_sweep["extreme"] + float(sx_l[i]))
                    fvg = (mid * 0.999, mid * 1.001, i)
                if fvg is not None:
                    fvg_lo, fvg_hi, _ = fvg
                    stop_sx = bear_sweep["extreme"] * (1.0 + params.sl_buffer_pct)
                    risk_pct = (stop_sx - fvg_lo) / fvg_lo if fvg_lo > 0 else 0.0
                    if params.min_risk_pct <= risk_pct <= params.max_risk_pct:
                        pending = {
                            "side": "short",
                            "symbol": params.short_symbol,
                            "fvg_low": round(fvg_lo, 4),
                            "fvg_high": round(fvg_hi, 4),
                            "stop_soxx": round(stop_sx, 4),
                            "sweep_source": bear_sweep["source"],
                            "created_bar": i,
                            "created_time": ts.isoformat(),
                            "expires_bar": i + params.fvg_ttl_bars,
                        }
                        events.append(
                            f"{t_str} ET[{sess}] [看跌MSS+FVG] SOXX 破位 {bear_sweep['mss_ref']:.2f} → "
                            f"等待反抽 FVG [{fvg_lo:.2f}~{fvg_hi:.2f}] 买 {params.short_symbol}"
                        )
                bear_sweep = None

        # ---- 5. Check FVG Retrace Entry (when flat) ----
        if pending is not None:
            past_rth_end = params.sessions_mode == "rth" and cur_t > _parse_hhmm(params.entry_end)
            if i > pending["expires_bar"] or past_rth_end:
                events.append(f"{t_str} ET[{sess}] [FVG失效] 未触发回踩，取消 {pending['symbol']} 挂单区")
                pending = None
            elif pos is None and i > pending["created_bar"]:
                is_long = pending["side"] == "long"
                invalidated = (sx_l[i] <= pending["stop_soxx"]) if is_long else (sx_h[i] >= pending["stop_soxx"])
                if invalidated:
                    events.append(f"{t_str} ET[{sess}] [FVG击穿失效] SOXX 先破止损位 {pending['stop_soxx']:.2f}，取消 {pending['symbol']}")
                    pending = None
                else:
                    touched = (sx_l[i] <= pending["fvg_high"]) if is_long else (sx_h[i] >= pending["fvg_low"])
                    bias_ok = True
                    if params.htf_bias_enabled:
                        b_val = int(bias_arr[i])
                        bias_ok = (b_val >= 0) if is_long else (b_val <= 0)
                    daily_loss_ok = realized_pnl > -params.max_daily_loss_pct * cap
                    is_ext = sess != "RTH"
                    ext_budget_ok = (not is_ext) or (ext_trades_opened < params.max_ext_trades_per_day)
                    sym = pending["symbol"]
                    _, _, ec, ev = _etf_arrays(sym)
                    vol_ok = (not is_ext) or (float(ev[i]) >= params.ext_min_etf_volume)
                    if (
                        touched
                        and can_trade_now
                        and bias_ok
                        and _in_entry_window(cur_t, sess, params)
                        and trades_opened < params.max_trades_per_day
                        and ext_budget_ok
                        and daily_loss_ok
                        and vol_ok
                        and i >= cooldown_until
                    ):
                        entry_sx = float(sx_c[i])
                        risk_sx = (entry_sx - pending["stop_soxx"]) if is_long else (pending["stop_soxx"] - entry_sx)
                        if risk_sx > 0:
                            etf_fill = _fill_price(float(ec[i]), "BUY", params, session=sess)
                            size_frac = params.ext_position_frac if is_ext else params.position_frac
                            budget = min(cash - params.fee_per_order, cap * size_frac)
                            qty = int(budget // etf_fill) if etf_fill > 0 else 0
                            if qty > 0:
                                cash -= qty * etf_fill + params.fee_per_order
                                tp_sx = (
                                    entry_sx + params.rr_target * risk_sx
                                    if is_long
                                    else entry_sx - params.rr_target * risk_sx
                                )
                                pos = {
                                    "side": pending["side"],
                                    "symbol": sym,
                                    "session": sess,
                                    "qty": qty,
                                    "entry_fill": etf_fill,
                                    "entry_time": ts.isoformat(),
                                    "entry_soxx": entry_sx,
                                    "stop_soxx": pending["stop_soxx"],
                                    "tp_soxx": round(tp_sx, 4),
                                    "risk_soxx": risk_sx,
                                    "fvg_zone": [pending["fvg_low"], pending["fvg_high"]],
                                    "sweep_source": pending["sweep_source"],
                                    "be_armed": False,
                                }
                                trades_opened += 1
                                if is_ext:
                                    ext_trades_opened += 1
                                events.append(
                                    f"{t_str} ET[{sess}] 开仓买入 {sym} {qty}股 @{etf_fill:.2f} "
                                    f"(SOXX {entry_sx:.2f} | 止损 {pending['stop_soxx']:.2f} | 止盈 {tp_sx:.2f})"
                                )
                                pending = None

    unrealized = 0.0
    if pos is not None:
        _, _, ec, _ = _etf_arrays(pos["symbol"])
        last_px = float(ec[-1])
        unrealized = (last_px - pos["entry_fill"]) * pos["qty"]
        pos["last_price"] = round(last_px, 4)
        pos["unrealized_pnl"] = round(unrealized, 2)

    equity = round(cash + (pos["entry_fill"] * pos["qty"] + unrealized if pos else 0.0), 2)
    state = {
        "opening_capital": round(cap, 2),
        "cash": round(cash, 2),
        "realized_pnl": round(realized_pnl, 2),
        "unrealized_pnl": round(unrealized, 2),
        "equity": equity,
        "trades_opened": trades_opened,
        "last_bar": ts_list[-1].isoformat(),
        "last_session": sess_list[-1],
        "htf_bias": int(bias_arr[-1]),
        "last_soxx": round(float(sx_c[-1]), 4),
        "last_soxl": round(float(sl_c[-1]), 4),
        "last_soxs": round(float(ss_c[-1]), 4),
        "position": pos,
        "pending_setup": pending,
        "active_sweeps": {"bull": bull_sweep, "bear": bear_sweep},
        "events": events[-30:],
    }
    return trades, state


def run_backtest(
    soxx: pd.DataFrame,
    soxl: pd.DataFrame,
    soxs: pd.DataFrame,
    params: SmcParams,
) -> dict[str, Any]:
    """Replay multi-day historical intraday/24h sessions with causal 1H HTF bias."""
    htf_bias = (
        compute_causal_htf_bias(soxx, fast_span=params.htf_ema_fast, slow_span=params.htf_ema_slow)
        if params.htf_bias_enabled
        else None
    )
    sessions = split_sessions(
        soxx, soxl, soxs, interval=params.interval, sessions_mode=params.sessions_mode
    )
    equity = float(params.capital)
    all_trades: list[dict[str, Any]] = []
    daily_curve: list[dict[str, Any]] = []

    for d, a, b, c, pdh, pdl in sessions:
        day_trades, st = run_day_session(
            a, b, c, params, opening_capital=equity, pdh=pdh, pdl=pdl, htf_bias=htf_bias
        )
        all_trades.extend(day_trades)
        equity = float(st["equity"])
        daily_curve.append({
            "day": d.isoformat(),
            "equity": round(equity, 2),
            "day_pnl": round(st["realized_pnl"], 2),
            "trades": len(day_trades),
        })

    peak = params.capital
    max_dd = 0.0
    for row in daily_curve:
        peak = max(peak, row["equity"])
        if peak > 0:
            max_dd = min(max_dd, row["equity"] / peak - 1.0)

    wins = [t for t in all_trades if t["pnl"] > 0]
    losses = [t for t in all_trades if t["pnl"] <= 0]
    gross_win = sum(t["pnl"] for t in wins)
    gross_loss = abs(sum(t["pnl"] for t in losses))
    pf = (gross_win / gross_loss) if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0)

    soxl_trades = [t for t in all_trades if t["symbol"] == params.long_symbol]
    soxs_trades = [t for t in all_trades if t["symbol"] == params.short_symbol]
    by_sess: dict[str, dict[str, Any]] = {}
    for s_name in ("OVN", "PRE", "RTH", "ATH"):
        st_list = [t for t in all_trades if t.get("session") == s_name]
        if st_list:
            by_sess[s_name] = {
                "trades": len(st_list),
                "win_rate": round(sum(1 for t in st_list if t["pnl"] > 0) / len(st_list), 4),
                "pnl": round(sum(t["pnl"] for t in st_list), 2),
            }

    return {
        "params": asdict(params),
        "days": len(sessions),
        "start_day": sessions[0][0].isoformat() if sessions else "",
        "end_day": sessions[-1][0].isoformat() if sessions else "",
        "initial_capital": round(params.capital, 2),
        "final_equity": round(equity, 2),
        "total_pnl": round(equity - params.capital, 2),
        "return_pct": round((equity / params.capital - 1.0) if params.capital else 0.0, 5),
        "max_drawdown": round(max_dd, 5),
        "total_trades": len(all_trades),
        "win_rate": round(len(wins) / len(all_trades), 4) if all_trades else 0.0,
        "profit_factor": round(pf, 3) if pf != float("inf") else 99.0,
        "soxl_trades": len(soxl_trades),
        "soxl_pnl": round(sum(t["pnl"] for t in soxl_trades), 2),
        "soxl_win_rate": round(sum(1 for t in soxl_trades if t["pnl"] > 0) / len(soxl_trades), 4) if soxl_trades else 0.0,
        "soxs_trades": len(soxs_trades),
        "soxs_pnl": round(sum(t["pnl"] for t in soxs_trades), 2),
        "soxs_win_rate": round(sum(1 for t in soxs_trades if t["pnl"] > 0) / len(soxs_trades), 4) if soxs_trades else 0.0,
        "by_session": by_sess,
        "daily_curve": daily_curve,
        "trades": all_trades,
    }


def format_backtest_report(res: dict[str, Any], show_trades: int = 10) -> str:
    p = res["params"]
    sess_txt = "+".join(p.get("allowed_sessions") or ["RTH"]) if p.get("sessions_mode") == "all" else "RTH"
    htf_txt = f" | 1H顺势过滤({p['htf_ema_fast']}/{p['htf_ema_slow']})" if p.get("htf_bias_enabled") else ""
    lines = [
        f"=== SMC V2 双向策略回测 [{sess_txt}{htf_txt}] ({p['anchor_symbol']} -> {p['long_symbol']}/{p['short_symbol']}) ===",
        f"区间: {res['start_day']} ~ {res['end_day']} ({res['days']} 个交易日 | {p['interval']} 线 | swing {p['swing_left']}/{p['swing_right']})",
        f"本金: ${res['initial_capital']:,.2f} -> 终值: ${res['final_equity']:,.2f} | "
        f"总盈亏: ${res['total_pnl']:+,.2f} ({res['return_pct']:+.2%}) | 最大回撤: {res['max_drawdown']:+.2%}",
        f"总交易: {res['total_trades']} 笔 | 胜率: {res['win_rate']:.1%} | 盈亏比(PF): {res['profit_factor']:.2f}",
        f"  - 做多 {p['long_symbol']}: {res['soxl_trades']} 笔 | 胜率 {res['soxl_win_rate']:.1%} | 盈亏 ${res['soxl_pnl']:+,.2f}",
        f"  - 做空 {p['short_symbol']}: {res['soxs_trades']} 笔 | 胜率 {res['soxs_win_rate']:.1%} | 盈亏 ${res['soxs_pnl']:+,.2f}",
    ]
    by_s = res.get("by_session") or {}
    if by_s:
        sess_parts = [f"{k}:{v['trades']}笔({v['win_rate']:.0%}, ${v['pnl']:+.0f})" for k, v in by_s.items()]
        lines.append("  - 分时段: " + " | ".join(sess_parts))
    if show_trades and res["trades"]:
        lines.append(f"\n最近 {min(show_trades, len(res['trades']))} 笔模拟成交:")
        for t in res["trades"][-show_trades:]:
            lines.append(
                f"  {t['day']} {t['entry_time'][11:16]}->{t['exit_time'][11:16]} ET[{t.get('session','RTH'):3s}] | "
                f"{t['symbol']:4s} {t['qty']:3d}股 {t['entry_price']:.2f}->{t['exit_price']:.2f} | "
                f"${t['pnl']:+7.2f} ({t['pnl_pct']:+6.2%}) | {t['exit_reason']} [{t['sweep_source']}]"
            )
    return "\n".join(lines)
