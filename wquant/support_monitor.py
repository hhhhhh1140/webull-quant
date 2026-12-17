"""Real-time support-zone monitor with 5m/15m stabilization analysis & WeChat push.

Monitors SOXX (structural anchor) and SOXL (execution ETF) against configured
pullback zones during Beijing active hours (default 17:00-00:30 CST, silent while
sleeping), evaluates 5 causal stabilization criteria when price enters a support
zone, and pushes concise actionable verdicts to WeChat (PushPlus + ClawBot).
"""
from __future__ import annotations

import json
import os
import tempfile
import time as _time
from dataclasses import asdict, dataclass
from datetime import datetime, time
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from . import clawbot, journal, wechat
from .config import Settings
from .smc import ET, fetch_futu_intraday, fetch_yahoo_intraday

CST = ZoneInfo("Asia/Shanghai")
YAHOO_HEADERS = {"User-Agent": "Mozilla/5.0"}


@dataclass(frozen=True)
class SupportMonitorConfig:
    enabled: bool = True
    anchor_symbol: str = "SOXX"
    trade_symbol: str = "SOXL"
    # Zone 1: aggressive first pullback (yesterday close / OVN low)
    zone1_soxx_low: float = 136.80
    zone1_soxx_high: float = 137.40
    zone1_etf_low: float = 35.80
    zone1_etf_high: float = 36.50
    # Zone 2: golden deep pullback (20MA)
    zone2_soxx_low: float = 135.10
    zone2_soxx_high: float = 135.90
    zone2_etf_low: float = 34.40
    zone2_etf_high: float = 35.10
    # Invalidation & Take-profit alerts
    stop_soxx: float = 133.50
    stop_etf: float = 32.80
    tp1_etf: float = 41.50
    tp2_etf: float = 45.50
    # Active push hours in Beijing time ("00:00"-"24:00" = 24h all-day monitoring)
    active_start_cst: str = "00:00"
    active_end_cst: str = "24:00"
    poll_seconds: int = 60
    cooldown_minutes: int = 20
    market_source: str = "auto"


def monitor_cfg_from_settings(settings: Settings) -> SupportMonitorConfig:
    raw = settings.section("support_monitor")
    if not raw:
        return SupportMonitorConfig()
    valid = {k: v for k, v in raw.items() if k in SupportMonitorConfig.__dataclass_fields__}
    return SupportMonitorConfig(**valid)


def state_path() -> Path:
    return journal.STATE / "support_monitor.json"


def _save_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    tmp = Path(out.name)
    try:
        with out:
            json.dump(data, out, ensure_ascii=False, indent=2)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _load_state() -> dict[str, Any]:
    p = state_path()
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"last_zone": "NONE", "last_verdict": "", "last_push_ts": 0.0, "history": []}


def _parse_hhmm(hhmm: str) -> time:
    h, m = hhmm.split(":")
    return time(int(h), int(m))


def in_active_window_cst(now_cst: datetime, cfg: SupportMonitorConfig) -> bool:
    if cfg.active_start_cst == cfg.active_end_cst or (
        cfg.active_start_cst == "00:00" and cfg.active_end_cst in ("23:59", "24:00")
    ):
        return True
    t = now_cst.time()
    start = _parse_hhmm(cfg.active_start_cst)
    end = _parse_hhmm(cfg.active_end_cst)
    if start <= end:
        return start <= t <= end
    # Overnight wrap (e.g. 17:00 -> 00:30)
    return t >= start or t <= end


def _fetch_bars(symbol: str, market_source: str = "auto") -> pd.DataFrame:
    if market_source in ("auto", "futu"):
        try:
            df = fetch_futu_intraday(symbol, days=2, interval="5m")
            if not df.empty:
                return df
        except Exception:
            if market_source == "futu":
                raise
    return fetch_yahoo_intraday(symbol, days=5, interval="5m", include_prepost=True)


def _fetch_nq_15m_stabilizing() -> tuple[bool | None, str]:
    """Check whether NQ=F has stabilized over its latest 3 completed 5m bars."""
    try:
        r = requests.get(
            "https://query1.finance.yahoo.com/v8/finance/chart/NQ=F?range=1d&interval=5m",
            headers=YAHOO_HEADERS,
            timeout=8,
        ).json()["chart"]["result"][0]
        q = r["indicators"]["quote"][0]
        closes = [float(x) for x in q["close"] if x is not None]
        lows = [float(x) for x in q["low"] if x is not None]
        if len(closes) < 4 or len(lows) < 4:
            return None, "NQ=F 数据不足"
        # Use completed bars [-4:-1] (exclude live incomplete bar [-1])
        c_prev, c_last = closes[-3], closes[-2]
        l_prev, l_last = lows[-3], lows[-2]
        ok = (c_last >= c_prev) or (l_last >= l_prev)
        chg = (c_last / closes[-4] - 1.0) * 100.0
        return ok, f"NQ=F {c_last:,.1f}（近15m {chg:+.2f}%，{'企稳' if ok else '仍在走弱'}）"
    except Exception:
        return None, "NQ=F 暂不可用"


def analyze_stabilization(
    soxx_5m: pd.DataFrame,
    soxl_5m: pd.DataFrame,
    cfg: SupportMonitorConfig,
    *,
    nq_info: tuple[bool | None, str] | None = None,
) -> dict[str, Any]:
    """Evaluate zone status & 5 causal stabilization checks on completed 5m bars."""
    if len(soxx_5m) < 12 or len(soxl_5m) < 12:
        raise ValueError("5m K 线数量不足，无法分析止跌结构")

    # Exclude the latest bar if it's still forming? Here caller passes completed or latest bars;
    # use last bar close for live price and last 12 bars for causal structure.
    sx = soxx_5m.tail(30).copy()
    sl = soxl_5m.tail(30).copy()

    px_sx = float(sx["close"].iloc[-1])
    px_sl = float(sl["close"].iloc[-1])
    last_ts = sx.index[-1]

    # Classify current price zone
    zone = "ABOVE"
    zone_label = "支撑区上方（观望，不追高）"
    if px_sx <= cfg.stop_soxx or px_sl <= cfg.stop_etf:
        zone = "BROKEN"
        zone_label = f"已跌破失效止损线（SOXX<{cfg.stop_soxx:.1f} / SOXL<{cfg.stop_etf:.1f}）"
    elif px_sl >= cfg.tp2_etf:
        zone = "TP2"
        zone_label = f"触及第二止盈目标（SOXL≥{cfg.tp2_etf:.1f}）"
    elif px_sl >= cfg.tp1_etf:
        zone = "TP1"
        zone_label = f"触及第一止盈目标（SOXL≥{cfg.tp1_etf:.1f}）"
    elif (cfg.zone2_soxx_low <= px_sx <= cfg.zone2_soxx_high) or (cfg.zone2_etf_low <= px_sl <= cfg.zone2_etf_high):
        zone = "ZONE2"
        zone_label = f"第二档黄金回踩区（20日线 SOXX {cfg.zone2_soxx_low:.1f}~{cfg.zone2_soxx_high:.1f} / SOXL {cfg.zone2_etf_low:.1f}~{cfg.zone2_etf_high:.1f}）"
    elif (cfg.zone1_soxx_low <= px_sx <= cfg.zone1_soxx_high) or (cfg.zone1_etf_low <= px_sl <= cfg.zone1_etf_high):
        zone = "ZONE1"
        zone_label = f"第一档回踩区（SOXX {cfg.zone1_soxx_low:.1f}~{cfg.zone1_soxx_high:.1f} / SOXL {cfg.zone1_etf_low:.1f}~{cfg.zone1_etf_high:.1f}）"
    elif px_sx < cfg.zone2_soxx_low or px_sl < cfg.zone2_etf_low:
        zone = "BELOW_Z2"
        zone_label = f"跌破第二档支撑，逼近止损线（SOXL {cfg.stop_etf:.1f}）"

    # 5 causal stabilization signals on SOXX 5m
    o = sx["open"].to_numpy(float)
    h = sx["high"].to_numpy(float)
    l = sx["low"].to_numpy(float)
    c = sx["close"].to_numpy(float)
    v = sx["volume"].to_numpy(float)
    ema9 = pd.Series(c).ewm(span=9, adjust=False).mean().to_numpy(float)

    # Check 1: Long lower wick / pin bar in last 2 bars (buyers absorbing dump)
    wick_ok = False
    for k in (-1, -2):
        body = abs(c[k] - o[k])
        lower_wick = min(o[k], c[k]) - l[k]
        rng = h[k] - l[k]
        if rng > 0 and lower_wick >= max(body * 1.1, rng * 0.35):
            wick_ok = True

    # Check 2: Latest completed bar stopped making a new low (holds above prior bar's sweep low)
    no_new_low = bool(l[-1] >= l[-2] and c[-1] > l[-2])

    # Check 3: Latest bar closed bullish (close > open) with non-trivial volume
    med_vol = float(np.median(v[-12:-1])) if len(v) >= 12 else float(np.mean(v))
    bull_bar = bool(c[-1] > o[-1] and (med_vol <= 0 or v[-1] >= med_vol * 0.6))

    # Check 4: Short-term structure reclaim (close >= EMA9 OR broke prior bar high)
    reclaim_ok = bool(c[-1] >= ema9[-1] or c[-1] > h[-2])

    # Check 5: NQ=F synchronized stabilization
    nq_ok, nq_note = nq_info if nq_info is not None else _fetch_nq_15m_stabilizing()

    checks = [
        ("长下影承接", wick_ok),
        ("连续10m不创新低", no_new_low),
        ("5m收阳承接", bull_bar),
        ("站回EMA9/破前高", reclaim_ok),
    ]
    if nq_ok is not None:
        checks.append(("纳指期货同步企稳", bool(nq_ok)))

    score = sum(1 for _, ok in checks if ok)
    total = len(checks)

    # Verdict
    if zone == "BROKEN":
        verdict_code = "BROKEN"
        verdict_title = "🔴 跌破止损防线 · 坚决不接飞刀"
        action = f"SOXX 已跌破 {cfg.stop_soxx:.1f}（SOXL<{cfg.stop_etf:.1f}），昨日突破证伪，取消所有回踩买单，继续空仓！"
    elif zone == "TP1":
        verdict_code = "TP1"
        verdict_title = "🎯 触及第一止盈区 · 分批落袋"
        action = f"SOXL 已达 {px_sl:.2f}（≥{cfg.tp1_etf:.1f}），若有持仓可先止盈一半，剩余把止损上移至成本价保本。"
    elif zone == "TP2":
        verdict_code = "TP2"
        verdict_title = "🎯 触及第二止盈区 · 锁定波段利润"
        action = f"SOXL 已达 {px_sl:.2f}（≥{cfg.tp2_etf:.1f}），接近 12/03 强阻力区，建议落袋或收紧移动止损。"
    elif zone in ("ZONE1", "ZONE2"):
        tier_txt = "第一档（50%计划仓）" if zone == "ZONE1" else "第二档 20日线（黄金加仓档）"
        if score >= max(3, total - 1):
            verdict_code = f"{zone}_BUY"
            verdict_title = f"🟢 {tier_txt}已出现止跌信号（{score}/{total}）· 可按计划分批买"
            action = (
                f"当前 SOXX {px_sx:.2f} / SOXL {px_sl:.2f}，可按计划挂限价接入{tier_txt}；"
                f"下单同时务必挂死硬止损 SOXL {cfg.stop_etf:.1f}（SOXX {cfg.stop_soxx:.1f}），第一止盈 {cfg.tp1_etf:.1f}。"
            )
        elif score >= 2:
            verdict_code = f"{zone}_WATCH"
            verdict_title = f"🟡 已进入{tier_txt} · 尚在试探企稳（{score}/{total}），再等1-2根K线"
            action = "价格已到目标区，但止跌确认还不够充分，先别市价抢跑，等下一根 5m 收阳不创新低再进。"
        else:
            verdict_code = f"{zone}_FALLING"
            verdict_title = f"🟠 踩进{tier_txt}但仍在急杀（{score}/{total}）· 暂不接飞刀"
            action = "目前仍是单边下跌阴线，无明显承接下影线，先管住手等止跌或观察下一档支撑。"
    elif zone == "BELOW_Z2":
        verdict_code = "BELOW_Z2"
        verdict_title = f"🟠 跌穿第二档支撑 · 逼近止损位（{score}/{total}）"
        action = f"已低于 20 日线支撑，距离防线 SOXL {cfg.stop_etf:.1f} 很近，切勿盲目加仓，观望是否迅速收回 {cfg.zone2_soxx_low:.1f} 上方。"
    else:
        verdict_code = "ABOVE"
        verdict_title = "⚪ 支撑区上方运行 · 保持空仓不追高"
        action = (
            f"当前 SOXX {px_sx:.2f} / SOXL {px_sl:.2f}，仍在支撑区上方；"
            f"继续耐心等回踩第一档 SOXL {cfg.zone1_etf_low:.1f}~{cfg.zone1_etf_high:.1f}。"
        )

    return {
        "timestamp": last_ts.isoformat(),
        "soxx": round(px_sx, 2),
        "soxl": round(px_sl, 2),
        "ema9_soxx": round(float(ema9[-1]), 2),
        "zone": zone,
        "zone_label": zone_label,
        "checks": checks,
        "score": score,
        "total": total,
        "nq_note": nq_note,
        "verdict_code": verdict_code,
        "verdict_title": verdict_title,
        "action": action,
    }


def format_wechat_message(analysis: dict[str, Any], *, is_test: bool = False) -> tuple[str, str]:
    prefix = "【测试】" if is_test else ""
    title = f"{prefix}SOXL 监控｜{analysis['verdict_title']}"
    now_str = datetime.now(CST).strftime("%Y-%m-%d %H:%M")
    check_lines = " / ".join(f"{'✅' if ok else '❌'}{name}" for name, ok in analysis["checks"])
    body = "\n".join([
        f"时间：{now_str} 北京时间（K线 {analysis['timestamp'][11:16]} ET）",
        f"现价：SOXX {analysis['soxx']:.2f}（5m EMA9={analysis['ema9_soxx']:.2f}）｜ SOXL {analysis['soxl']:.2f}",
        f"位置：{analysis['zone_label']}",
        f"止跌评分：{analysis['score']}/{analysis['total']} → {check_lines}",
        f"联动：{analysis['nq_note']}",
        f"建议：{analysis['action']}",
        "（仅技术结构研判，不自动下单；下单务必同步挂硬止损）",
    ])
    return title, body


def send_wechat_alert(title: str, body: str) -> list[str]:
    """Deliver alert strictly via private WeChat ClawBot (no PushPlus)."""
    clawbot.push(title, body)
    return ["clawbot"]


def check_once(
    settings: Settings,
    *,
    force_push: bool = False,
    is_test: bool = False,
    now_cst: datetime | None = None,
) -> dict[str, Any]:
    cfg = monitor_cfg_from_settings(settings)
    now = now_cst or datetime.now(CST)
    soxx_5m = _fetch_bars(cfg.anchor_symbol, cfg.market_source)
    soxl_5m = _fetch_bars(cfg.trade_symbol, cfg.market_source)
    analysis = analyze_stabilization(soxx_5m, soxl_5m, cfg)

    st = _load_state()
    should_push = force_push
    if not should_push and cfg.enabled and in_active_window_cst(now, cfg):
        interesting = analysis["zone"] != "ABOVE"
        changed = analysis["verdict_code"] != st.get("last_verdict")
        cooled = (now.timestamp() - float(st.get("last_push_ts") or 0.0)) >= cfg.cooldown_minutes * 60
        if interesting and (changed or cooled):
            should_push = True

    channels: list[str] = []
    if should_push:
        title, body = format_wechat_message(analysis, is_test=is_test)
        channels = send_wechat_alert(title, body)
        st["last_zone"] = analysis["zone"]
        st["last_verdict"] = analysis["verdict_code"]
        st["last_push_ts"] = now.timestamp()
        st.setdefault("history", []).append({
            "time_cst": now.strftime("%Y-%m-%d %H:%M"),
            "soxx": analysis["soxx"],
            "soxl": analysis["soxl"],
            "verdict": analysis["verdict_code"],
            "channels": channels,
        })
        st["history"] = st["history"][-50:]
        _save_atomic(state_path(), st)

    return {"analysis": analysis, "pushed": bool(channels), "channels": channels}


def run_watch(settings: Settings) -> int:
    cfg = monitor_cfg_from_settings(settings)
    print(
        f"[support-monitor] 启动 SOXX/SOXL 支撑位微信监控 | "
        f"一档 SOXL {cfg.zone1_etf_low}~{cfg.zone1_etf_high} / 二档 {cfg.zone2_etf_low}~{cfg.zone2_etf_high} / "
        f"止损 {cfg.stop_etf} / 止盈 {cfg.tp1_etf} | 推送时段 北京 {cfg.active_start_cst}~{cfg.active_end_cst}",
        flush=True,
    )
    last_line = ""
    while True:
        now = datetime.now(CST)
        if not in_active_window_cst(now, cfg):
            line = f"[support-monitor {now:%H:%M} CST] 睡眠静音时段（{cfg.active_start_cst}~{cfg.active_end_cst} 才推送），待机中"
            if line != last_line:
                print(line, flush=True)
                last_line = line
            _time.sleep(180)
            continue
        try:
            res = check_once(settings, force_push=False, now_cst=now)
            a = res["analysis"]
            tag = f" [已推微信:{','.join(res['channels'])}]" if res["pushed"] else ""
            line = f"[support-monitor {now:%H:%M} CST] SOXX {a['soxx']:.2f} / SOXL {a['soxl']:.2f} | {a['zone']} | {a['verdict_title']}{tag}"
            if line != last_line or res["pushed"]:
                print(line, flush=True)
                last_line = line
        except Exception as exc:
            print(f"[support-monitor {now:%H:%M} CST] 检查异常: {type(exc).__name__}: {exc}", flush=True)
        _time.sleep(cfg.poll_seconds)
