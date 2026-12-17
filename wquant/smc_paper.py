"""Live 24h / intraday paper trading engine for the SMC SOXL / SOXS bidirectional strategy.

- Runs strictly on completed intraday bars (default 5m) anchored on SOXX.
- Supports full 24h US sessions (OVN + PRE + RTH + ATH via local Futu OpenD,
  falling back cleanly to Yahoo Finance PRE+RTH+ATH if Futu is unavailable).
- Persists an isolated atomic JSON ledger under `state/smc_paper_<env>.json`.
- Exposes `smc_arena_card(...)` so the existing Webull-Quant dashboard displays
  the SMC paper account right alongside Plan A / Plan B / Plan Orig.
"""
from __future__ import annotations

import fcntl
import json
import os
import tempfile
import time as _time
from dataclasses import asdict
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Any, Callable

import exchange_calendars as xcals
import pandas as pd

from . import journal
from .config import Settings
from .smc import (
    ET,
    SmcParams,
    compute_causal_htf_bias,
    fetch_smc_bundle,
    run_day_session,
    session_of,
    split_sessions,
    trading_day_for_ts,
)

_XNYS = xcals.get_calendar("XNYS")


def smc_params_from_settings(settings: Settings) -> SmcParams:
    raw = settings.section("smc")
    if not raw:
        return SmcParams()
    valid: dict[str, Any] = {}
    for k, v in raw.items():
        if k not in SmcParams.__dataclass_fields__:
            continue
        if k == "allowed_sessions" and isinstance(v, list):
            v = tuple(str(x).upper() for x in v)
        valid[k] = v
    return SmcParams(**valid)


def ledger_path(env: str) -> Path:
    return journal.STATE / f"smc_paper_{env}.json"


def _save_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    tmp = Path(out.name)
    try:
        with out:
            json.dump(data, out, ensure_ascii=False, allow_nan=False, indent=2)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_ledger(env: str, params: SmcParams) -> dict[str, Any]:
    path = ledger_path(env)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "strategy": "smc_intraday_soxl_soxs",
        "params": asdict(params),
        "initial_capital": round(float(params.capital), 2),
        "equity": round(float(params.capital), 2),
        "days": {},
        "history": [],
        "trades": [],
        "updated_at": None,
    }


def _rth_bounds(d) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    ts = pd.Timestamp(d)
    if not _XNYS.is_session(ts):
        return None
    o = _XNYS.session_open(ts).tz_convert(ET)
    c = _XNYS.session_close(ts).tz_convert(ET)
    return o, c


def _24h_bounds(d) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """24h window for US trading day `d`: prev calendar day 20:00 ET -> `d` 20:00 ET."""
    ts = pd.Timestamp(d)
    if not _XNYS.is_session(ts):
        return None
    start = pd.Timestamp(datetime.combine(d - timedelta(days=1), time(20, 0)), tz=ET)
    end = pd.Timestamp(datetime.combine(d, time(20, 0)), tz=ET)
    return start, end


def _is_24h_market_open(now_et: datetime) -> bool:
    """Return True during Sun 20:00 ET -> Fri 20:00 ET (when target day is an NYSE session)."""
    d = trading_day_for_ts(now_et)
    bounds = _24h_bounds(d)
    if bounds is None:
        return False
    ts = pd.Timestamp(now_et).tz_convert(ET)
    return bounds[0] <= ts <= bounds[1]


def _max_drawdown(values: list[float]) -> float:
    peak, dd = None, 0.0
    for v in values:
        peak = v if peak is None else max(peak, v)
        if peak and peak > 0:
            dd = min(dd, v / peak - 1.0)
    return dd


def _rebuild_summary(book: dict[str, Any]) -> None:
    cap = float(book.get("initial_capital", 3000.0))
    days = book.get("days") or {}
    history: list[dict[str, Any]] = []
    all_trades: list[dict[str, Any]] = []
    latest_equity = cap
    for day_key in sorted(days.keys()):
        rec = days[day_key]
        st = rec.get("state") or {}
        eq = float(st.get("equity", latest_equity))
        latest_equity = eq
        all_trades.extend(rec.get("trades") or [])
        if rec.get("status") == "closed" or (rec.get("trades") or []):
            history.append({
                "day": day_key,
                "equity": round(eq, 2),
                "realized_pnl": round(float(st.get("realized_pnl", 0.0)), 2),
                "trades": len(rec.get("trades") or []),
            })
    book["equity"] = round(latest_equity, 2)
    book["history"] = history[-180:]
    book["trades"] = all_trades[-200:]


def _describe_day(day: str, rec: dict[str, Any]) -> str:
    st = rec.get("state") or {}
    pos = st.get("position")
    pend = st.get("pending_setup")
    sess = st.get("last_session", "RTH")
    hold = (
        f"{pos['symbol']} {pos['qty']}股@{pos['entry_fill']:.2f}(浮盈 ${pos.get('unrealized_pnl', 0.0):+.2f})"
        if pos else "空仓"
    )
    wait = ""
    if pend:
        wait = f" | 待回踩FVG[{pend['fvg_low']:.2f}~{pend['fvg_high']:.2f}]买{pend['symbol']}"
    return (
        f"[SMC模拟盘 {day} ET|{sess}] 权益 ${st.get('equity', 0.0):,.2f} | "
        f"当日已实现 ${st.get('realized_pnl', 0.0):+.2f} ({len(rec.get('trades') or [])}笔) | "
        f"SOXX {st.get('last_soxx', 0):.2f} | 持仓: {hold}{wait} | 最新K线 {str(st.get('last_bar', ''))[11:16]}"
    )


def advance_once(
    book: dict[str, Any],
    fetch_fn: Callable[[], tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]],
    params: SmcParams,
    now_et: datetime,
) -> str:
    """Advance the SMC paper ledger by one poll using strictly completed bars."""
    now_ts = pd.Timestamp(now_et)
    now_ts = now_ts.tz_convert(ET) if now_ts.tzinfo else now_ts.tz_localize(ET)
    step = pd.Timedelta(minutes=int(params.interval.rstrip("m")))

    if params.sessions_mode == "all":
        tday = trading_day_for_ts(now_ts)
        bounds = _24h_bounds(tday)
    else:
        tday = now_ts.date()
        bounds = _rth_bounds(tday)

    day_key = tday.isoformat()
    days = book.setdefault("days", {})
    for prev_k, prev_rec in days.items():
        if prev_k < day_key and prev_rec.get("status") == "active":
            prev_rec["status"] = "closed"

    if bounds is None or now_ts < bounds[0] + step:
        book["updated_at"] = now_ts.isoformat()
        if bounds is None:
            return f"[SMC模拟盘 {day_key}] 非美股交易日，休市等待"
        return f"[SMC模拟盘 {day_key}] 等待首根已收盘 {params.interval} K线（{bounds[0]:%m-%d %H:%M} ET 开盘）"

    sess_open, sess_close = bounds
    rec = days.get(day_key)
    if rec and rec.get("status") == "closed":
        return _describe_day(day_key, rec) + " (当日已收盘)"

    soxx, soxl, soxs = fetch_fn()
    # Compute causal 1H HTF bias strictly on completed bars up to now_ts
    step_cut = now_ts - step
    soxx_completed = soxx.loc[soxx.index <= step_cut]
    htf_bias = (
        compute_causal_htf_bias(soxx_completed, fast_span=params.htf_ema_fast, slow_span=params.htf_ema_slow)
        if params.htf_bias_enabled
        else None
    )
    sessions = split_sessions(
        soxx, soxl, soxs, as_of=now_ts, interval=params.interval, sessions_mode=params.sessions_mode
    )
    cur = next((item for item in sessions if item[0] == tday), None)
    if cur is None:
        book["updated_at"] = now_ts.isoformat()
        if now_ts >= sess_close:
            return f"[SMC模拟盘 {day_key}] 当日已收盘，暂无新K线"
        return f"[SMC模拟盘 {day_key}] 等待 SOXX/SOXL/SOXS 同步 {params.interval} K线"

    _, a, b, c, pdh, pdl = cur
    last_bar = a.index[-1].isoformat()
    if rec and rec.get("last_bar") == last_bar and now_ts < sess_close:
        book["updated_at"] = now_ts.isoformat()
        return _describe_day(day_key, rec)

    if rec is None:
        older_keys = [k for k in sorted(days.keys()) if k < day_key]
        if older_keys:
            prev_st = days[older_keys[-1]].get("state") or {}
            opening_cap = float(prev_st.get("equity", book["initial_capital"]))
        else:
            opening_cap = float(book["initial_capital"])
        # Start trading from observation time so mid-session startup never back-fills historical trades
        trade_from_ts = max(sess_open, now_ts - step)
        rec = {
            "status": "active",
            "opening_capital": round(opening_cap, 2),
            "trade_from": trade_from_ts.isoformat(),
            "pdh": pdh,
            "pdl": pdl,
            "trades": [],
            "state": {},
        }

    trades, st = run_day_session(
        a,
        b,
        c,
        params,
        opening_capital=float(rec["opening_capital"]),
        pdh=rec.get("pdh"),
        pdl=rec.get("pdl"),
        trade_from=pd.Timestamp(rec["trade_from"]),
        htf_bias=htf_bias,
    )
    rec["trades"] = trades
    rec["state"] = st
    rec["last_bar"] = last_bar
    if (a.index[-1] + step) >= sess_close or now_ts >= sess_close:
        rec["status"] = "closed"
    days[day_key] = rec
    _rebuild_summary(book)
    book["updated_at"] = now_ts.isoformat()
    return _describe_day(day_key, rec)


def poll_once(
    settings: Settings,
    *,
    params: SmcParams | None = None,
    fetch_fn: Callable[[], tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] | None = None,
    now_fn: Callable[[], datetime] = lambda: datetime.now(ET),
) -> str:
    p = params or smc_params_from_settings(settings)
    path = ledger_path(settings.environment)
    path.parent.mkdir(parents=True, exist_ok=True)
    fetcher = fetch_fn or (lambda: fetch_smc_bundle(p, days=10))
    with path.with_suffix(".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        book = load_ledger(settings.environment, p)
        msg = advance_once(book, fetcher, p, now_fn())
        _save_atomic(path, book)
        return msg


def run_paper_watch(
    settings: Settings,
    *,
    watch: bool = False,
    poll_seconds: int = 30,
    params: SmcParams | None = None,
    now_fn: Callable[[], datetime] = lambda: datetime.now(ET),
    sleep_fn: Callable[[float], None] = _time.sleep,
) -> int:
    p = params or smc_params_from_settings(settings)
    mode_txt = "24h(夜盘+盘前+正盘+盘后)" if p.sessions_mode == "all" else "仅正盘RTH"
    print(
        f"[smc-paper] 启动 SMC 双向模拟盘 [{mode_txt}] | 行情源 {p.market_source} | "
        f"锚定 {p.anchor_symbol} ({p.interval}) -> 看多买 {p.long_symbol} / 看空买 {p.short_symbol} | "
        f"本金 ${p.capital:,.0f} | 账本 {ledger_path(settings.environment)}",
        flush=True,
    )
    last_msg = ""
    while True:
        try:
            msg = poll_once(settings, params=p, now_fn=now_fn)
        except Exception as exc:
            msg = f"[smc-paper] 行情拉取异常（稍后重试）: {type(exc).__name__}: {exc}"
            if not watch:
                print(msg, flush=True)
                return 1
        if msg != last_msg:
            print(msg, flush=True)
            last_msg = msg
        if not watch:
            return 0
        now_et = now_fn().astimezone(ET)
        if p.sessions_mode == "all":
            is_open = _is_24h_market_open(now_et)
        else:
            b = _rth_bounds(now_et.date())
            is_open = bool(b and b[0] <= pd.Timestamp(now_et) <= b[1] + timedelta(minutes=10))
        sleep_fn(poll_seconds if is_open else min(300, max(60, poll_seconds * 4)))


def smc_arena_card(
    settings: Settings,
    *,
    prices: dict[str, float] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Build a dashboard-compatible arena card dict for the SMC paper account."""
    p = smc_params_from_settings(settings)
    book = load_ledger(settings.environment, p)
    cap = float(book.get("initial_capital", p.capital))
    days = book.get("days") or {}
    latest_day = max(days.keys()) if days else ""
    rec = days.get(latest_day) or {}
    st = rec.get("state") or {}
    pos = st.get("position")
    pend = st.get("pending_setup")

    px_map = prices or {}
    unrealized = 0.0
    holding = "空仓"
    if pos:
        sym = pos["symbol"]
        qty = int(pos["qty"])
        entry = float(pos["entry_fill"])
        mark = float(px_map.get(sym) or pos.get("last_price") or entry)
        unrealized = (mark - entry) * qty
        holding = f"{sym} {qty}股@{entry:.2f} [{pos.get('session','RTH')}] (止损SOXX {pos['stop_soxx']:.2f} / 止盈 {pos['tp_soxx']:.2f})"
    elif pend:
        holding = f"空仓 · 挂等回踩 FVG [{pend['fvg_low']:.2f}~{pend['fvg_high']:.2f}] 买 {pend['symbol']}"

    booked = float(book.get("equity", cap)) - float(st.get("unrealized_pnl", 0.0))
    equity = round(booked + unrealized, 2)
    ret = (equity / cap - 1.0) if cap > 0 else 0.0
    history = book.get("history") or []
    dd = _max_drawdown([cap] + [float(h["equity"]) for h in history] + [equity])
    events = st.get("events") or []
    cur_sess = st.get("last_session") or session_of((now or datetime.now(ET)).astimezone(ET))
    bias_v = st.get("htf_bias", 0)
    bias_txt = "1H多头(只做SOXL)" if bias_v > 0 else ("1H空头(只做SOXS)" if bias_v < 0 else "1H中性")
    sess_txt = "+".join(p.allowed_sessions) if p.sessions_mode == "all" else "RTH"
    last_log = events[-1] if events else (
        f"监控中[{cur_sess} · {bias_txt}] · SOXX {st.get('last_soxx', '—')} | 扫描 {p.interval} Sweep→MSS→FVG"
    )
    all_trades = book.get("trades") or []
    soxl_n = sum(1 for t in all_trades if t.get("symbol") == p.long_symbol)
    soxs_n = sum(1 for t in all_trades if t.get("symbol") == p.short_symbol)

    return {
        "key": "smc_intraday",
        "label": f"SMC V2 · {sess_txt}顺势双向(SOXL/SOXS)",
        "summary": (
            f"锚定 {p.anchor_symbol} {p.interval}（{sess_txt}，夜盘仅作ONH/ONL流动性）："
            f"{bias_txt} | swing {p.swing_left}/{p.swing_right} Sweep→MSS→FVG；"
            f"正盘{int(p.position_frac*100)}%/盘前{int(p.ext_position_frac*100)}%仓位；{p.rr_target:.1f}R止盈 + 15:50清仓"
        ),
        "env": f"smc_{settings.environment}",
        "default_mode": "paper",
        "capital": cap,
        "equity": equity,
        "realized": round(booked - cap, 2),
        "unrealized": round(unrealized, 2),
        "return_pct": round(ret, 5),
        "max_drawdown": round(dd, 5),
        "holding": holding,
        "traded_days": len(all_trades),
        "watched_days": len(days),
        "day": latest_day or (now or datetime.now(ET)).date().isoformat(),
        "macro_gate_enabled": False,
        "macro_short_allowed": None,
        "macro_short_note": f"已成交 {len(all_trades)} 笔（多{p.long_symbol}:{soxl_n} / 空{p.short_symbol}:{soxs_n}）",
        "crash_reversal_enabled": False,
        "last_log": last_log,
        "history": history[-120:],
    }


def print_status(settings: Settings) -> int:
    card = smc_arena_card(settings)
    p = smc_params_from_settings(settings)
    book = load_ledger(settings.environment, p)
    trades = book.get("trades") or []
    print(f"【{card['label']}】 (账本 {ledger_path(settings.environment)})")
    print(f"  规则: {card['summary']}")
    print(
        f"  本金 ${card['capital']:,.2f}  权益 ${card['equity']:,.2f}  "
        f"收益 {card['return_pct']:+.2%}（已实现 ${card['realized']:+,.2f} / 浮动 ${card['unrealized']:+,.2f}）  "
        f"最大回撤 {card['max_drawdown']:+.2%}"
    )
    print(f"  持仓/挂单: {card['holding']}")
    print(f"  统计: {card['macro_short_note']}  |  已监控 {card['watched_days']} 日")
    print(f"  最新日志: {card['last_log']}")
    if trades:
        print(f"\n最近 {min(8, len(trades))} 笔已平仓记录:")
        for t in trades[-8:]:
            print(
                f"  {t['day']} {t['entry_time'][11:16]}->{t['exit_time'][11:16]} ET[{t.get('session','RTH'):3s}] | "
                f"{t['symbol']:4s} {t['qty']:3d}股 {t['entry_price']:.2f}->{t['exit_price']:.2f} | "
                f"${t['pnl']:+7.2f} ({t['pnl_pct']:+6.2%}) | {t['exit_reason']}"
            )
    return 0
