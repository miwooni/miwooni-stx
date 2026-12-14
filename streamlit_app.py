# -*- coding: utf-8 -*-
"""
==============================================================================
 MIWOONI Trading Dashboard · Hardened Build v2.1
 업비트 KRW 마켓 파동 매매 + 리스크 관리 대시보드 (Streamlit Community Cloud)

 v2.1 변경점 (배포 오류 대응)
  - plotly 를 방어적으로 import → 패키지가 없어도 앱이 죽지 않고 원인을 화면에 표시
  - requirements.txt 필수 항목 명시 (plotly 누락이 이번 오류의 직접 원인)
  - Upbit 지역차단(403) 대응: 쿨다운 + 사용자 안내

 ⚠️ 정보 제공 및 의사결정 보조용이며 투자 자문이 아닙니다.
==============================================================================
"""
from __future__ import annotations

import hmac
import os
import threading
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests
import streamlit as st

# -----------------------------------------------------------------------------
# 선택 의존성 — 하나가 없어도 앱 전체가 죽지 않도록 방어
# -----------------------------------------------------------------------------
try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except ImportError:
    go = None
    make_subplots = None
    HAS_PLOTLY = False

try:
    from streamlit_autorefresh import st_autorefresh
    HAS_AUTOREFRESH = True
except ImportError:
    HAS_AUTOREFRESH = False


# =============================================================================
# 1. 설정 상수
# =============================================================================
BASE_MARKET = "KRW-SAND"
MARKETS = ["KRW-SAND", "KRW-ENA", "KRW-ONDO", "KRW-STX", "KRW-HBAR", "KRW-DOGE"]

HOLDINGS = {
    "KRW-SAND": 74985.00189681,
    "KRW-ENA": 20000.0,
    "KRW-ONDO": 15000.0,
    "KRW-STX": 15604.4864,
    "KRW-HBAR": 62216.0,
    "KRW-DOGE": 61194.37067502,
}

DEFAULT_GOALS = {
    "KRW-SAND": 100_000.0,
    "KRW-ENA": 0.0,
    "KRW-ONDO": 0.0,
    "KRW-STX": 0.0,
    "KRW-HBAR": 100_000.0,
    "KRW-DOGE": 0.0,
}

TOTAL_INVESTMENT = 65_000_000
UPBIT_FEE = 0.0005
SESSION_TIMEOUT_MIN = 120
LOGIN_MAX_FAILS = 5
LOGIN_FAIL_SLEEP = 1.0

TIMEFRAMES = {1: "1분", 3: "3분", 5: "5분", 15: "15분", 60: "60분", 240: "240분"}
HTF_MAP = {1: 5, 3: 15, 5: 15, 15: 60, 60: 240, 240: 240}
REFRESH_MS = 10_000

UPBIT_BASE = "https://api.upbit.com"
HTTP_TIMEOUT = 8
MAX_RETRIES = 2
RATE_LIMIT_PER_SEC = 8.0
CACHE_TTL_PRICE = 10
CACHE_TTL_CANDLE = 30
OHLCV_COUNT = 200
API_FAIL_COOLDOWN = 60

HMA_PERIOD = 16
HMA3_PERIOD = 3
RSI_PERIOD = 14
RSI_OB = 70
RSI_OS = 30
RSI_TREND_PIVOT = 50
STOCH_RSI_PERIOD = 14
STOCH_PERIOD = 14
STOCH_K_SMOOTH = 3
STOCH_D_SMOOTH = 3
STOCH_OB = 80
STOCH_OS = 20
ADX_PERIOD = 14
ADX_TREND_MIN = 25
ADX_STRONG = 40
MACD_FAST, MACD_SLOW, MACD_SIGNAL = 12, 26, 9
BB_PERIOD, BB_STD = 20, 2.0
BB_SQUEEZE_PCT = 20
CCI_PERIOD = 20
CCI_OB, CCI_OS = 100, -100
ATR_PERIOD = 14
ATR_STOP_MULT = 2.0
ATR_TARGET_MULT = 3.0
VWAP_WINDOW = 20
OBV_EMA_SPAN = 10
VOL_ZSCORE_LOOKBACK = 20
VOL_Z_HOT = 1.5
VOL_Z_EXTREME = 3.0
RISK_WINDOW = 120
ANN_MINUTES = 365 * 24 * 60
RISK_PER_TRADE = 0.01
CONCENTRATION_WARN = 0.40
CONCENTRATION_HIGH = 0.60
MIN_RR = 1.5
MIN_BARS_FOR_SIGNAL = 60

SCORE_STRONG = 55
SCORE_MILD = 25

PIVOT_LEFT = 2
PIVOT_RIGHT = 2
PIVOT_TOL = 0.008
MIN_SWING = 0.010

ALERT_COOLDOWN = {
    "target": 10, "reentry": 15, "pattern": 30, "rsi_ob": 30, "rsi_os": 30,
    "stoch": 30, "vol_spike": 30, "atr_stop": 30, "grade": 30, "move": 20,
}
TG_DEDUP_WINDOW = 300
MOVE_ALERT_PCT = 5.0


# =============================================================================
# 2. 시크릿 로딩
# =============================================================================
def _secret(key: str, default: str | None = None) -> str | None:
    try:
        value = st.secrets[key]
        if value is not None and str(value).strip() != "":
            return str(value).strip()
    except Exception:
        pass
    env = os.environ.get(key)
    return env.strip() if env else default


def parse_number(x, default: float = 0.0) -> float:
    if x is None:
        return default
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    if isinstance(x, str):
        cleaned = x.replace(",", "").replace(" ", "").replace("원", "").replace("₩", "")
        try:
            return float(cleaned)
        except ValueError:
            return default
    return default


def _f(value, default=np.nan) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_eq(a: str, b: str) -> bool:
    try:
        return hmac.compare_digest(a, b)
    except TypeError:
        return a == b


APP_ID = _secret("APP_ID", "miwooni")
APP_PW = _secret("APP_PW")
TELEGRAM_BOT_TOKEN = _secret("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = _secret("TELEGRAM_CHAT_ID")


# =============================================================================
# 3. 업비트 데이터 계층
# =============================================================================
class UpbitError(RuntimeError):
    """업비트 API 호출 실패."""


class RateLimiter:
    def __init__(self, per_second: float):
        self.min_interval = 1.0 / max(per_second, 0.1)
        self._lock = threading.Lock()
        self._last = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            delta = now - self._last
            if delta < self.min_interval:
                time.sleep(self.min_interval - delta)
            self._last = time.monotonic()


_LIMITER = RateLimiter(RATE_LIMIT_PER_SEC)


def _upbit_get(path: str, params: dict, timeout: int = HTTP_TIMEOUT):
    last_error = "알 수 없는 오류"
    for attempt in range(MAX_RETRIES + 1):
        _LIMITER.wait()
        try:
            resp = requests.get(
                f"{UPBIT_BASE}{path}", params=params, timeout=timeout,
                headers={"Accept": "application/json"},
            )
        except requests.RequestException as exc:
            last_error = f"네트워크 오류: {exc.__class__.__name__}"
            time.sleep(0.4 * (attempt + 1))
            continue

        if resp.status_code == 200:
            try:
                return resp.json()
            except ValueError:
                last_error = "응답 JSON 파싱 실패"
                continue
        if resp.status_code in (418, 429):
            last_error = f"요청 제한(HTTP {resp.status_code})"
            time.sleep(1.0 * (attempt + 1))
            continue
        last_error = f"HTTP {resp.status_code}: {resp.text[:160]}"
        if resp.status_code >= 500 and attempt < MAX_RETRIES:
            time.sleep(0.5 * (attempt + 1))
            continue
        break
    raise UpbitError(last_error)


def _mark_api_ok() -> None:
    st.session_state["api_error"] = None
    st.session_state["api_fail_ts"] = None


def _mark_api_fail(message: str) -> None:
    st.session_state["api_error"] = message
    st.session_state["api_fail_ts"] = datetime.now()


def api_blocked() -> bool:
    ts = st.session_state.get("api_fail_ts")
    return bool(ts and (datetime.now() - ts) < timedelta(seconds=API_FAIL_COOLDOWN))


@st.cache_data(ttl=CACHE_TTL_PRICE, show_spinner=False)
def _ticker_cached(markets_key: str) -> dict:
    rows = _upbit_get("/v1/ticker", {"markets": markets_key}, timeout=HTTP_TIMEOUT)
    return {row["market"]: row for row in rows}


def get_prices() -> tuple[dict, str | None]:
    if api_blocked():
        return {}, st.session_state.get("api_error", "API 일시 차단")
    try:
        data = _ticker_cached(",".join(MARKETS))
        _mark_api_ok()
        return data, None
    except Exception as exc:  # noqa: BLE001
        _mark_api_fail(str(exc))
        return {}, str(exc)


@st.cache_data(ttl=CACHE_TTL_CANDLE, show_spinner=False)
def _ohlcv_cached(market: str, unit: int, count: int) -> pd.DataFrame:
    count = int(min(max(count, 30), OHLCV_COUNT))
    raw = _upbit_get(f"/v1/candles/minutes/{unit}", {"market": market, "count": count})

    df = pd.DataFrame(raw)
    if df.empty:
        raise UpbitError(f"{market}: 캔들 데이터 없음")

    need = ["candle_date_time_kst", "opening_price", "high_price",
            "low_price", "trade_price", "candle_acc_trade_volume"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise UpbitError(f"{market}: 응답 컬럼 누락 {missing}")

    df = df[need].iloc[::-1].reset_index(drop=True)
    df.columns = ["datetime", "open", "high", "low", "close", "volume"]
    df["datetime"] = pd.to_datetime(df["datetime"])
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["close"]).reset_index(drop=True)
    if len(df) < 30:
        raise UpbitError(f"{market}: 유효 봉 부족({len(df)})")
    return add_indicators(df)


def load_ohlcv(market: str, unit: int, count: int = OHLCV_COUNT) -> pd.DataFrame:
    if api_blocked():
        return pd.DataFrame()
    try:
        df = _ohlcv_cached(market, unit, count)
        _mark_api_ok()
        return df
    except Exception as exc:  # noqa: BLE001
        _mark_api_fail(str(exc))
        return pd.DataFrame()


@st.cache_data(ttl=CACHE_TTL_CANDLE, show_spinner=False)
def _htf_trend_cached(market: str, htf_unit: int) -> int:
    try:
        df = _ohlcv_cached(market, htf_unit, OHLCV_COUNT)
    except Exception:  # noqa: BLE001
        return 0
    if len(df) < MIN_BARS_FOR_SIGNAL:
        return 0
    c = df.iloc[-1]
    up = bool(_f(c["close"]) > _f(c["EMA21"]) > _f(c["EMA55"]) and _f(c["HMA3"]) > _f(c["HMA"]))
    dn = bool(_f(c["close"]) < _f(c["EMA21"]) < _f(c["EMA55"]) and _f(c["HMA3"]) < _f(c["HMA"]))
    return 1 if up else (-1 if dn else 0)


def htf_trend(market: str, unit: int) -> int:
    return _htf_trend_cached(market, HTF_MAP.get(unit, unit))


# =============================================================================
# 4. 기술적 지표
# =============================================================================
def wma(series: pd.Series, period: int) -> pd.Series:
    weights = np.arange(1, period + 1)
    return series.rolling(period).apply(
        lambda x: float(np.dot(x, weights) / weights.sum()), raw=True
    )


def hma(series: pd.Series, period: int = HMA_PERIOD) -> pd.Series:
    half = max(int(period / 2), 1)
    root = max(int(np.sqrt(period)), 1)
    return wma(2 * wma(series, half) - wma(series, period), root)


def rma(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def wilder_rsi(close: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = rma(gain, period)
    avg_loss = rma(loss, period)
    rs = avg_gain / avg_loss
    out = 100.0 - (100.0 / (1.0 + rs))
    out = out.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    out = out.mask((avg_gain == 0) & (avg_loss > 0), 0.0)
    out = out.mask((avg_gain == 0) & (avg_loss == 0), 50.0)
    return out


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift()
    return pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)


def atr(df: pd.DataFrame, period: int = ATR_PERIOD) -> pd.Series:
    return rma(true_range(df), period)


def adx_dmi(df: pd.DataFrame, period: int = ADX_PERIOD):
    up_move = df["high"].diff()
    down_move = -df["low"].diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index)

    atr_ = rma(true_range(df), period)
    plus_di = 100.0 * rma(plus_dm, period) / atr_.replace(0, np.nan)
    minus_di = 100.0 * rma(minus_dm, period) / atr_.replace(0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = rma(dx.fillna(0.0), period)
    return plus_di, minus_di, adx


def macd(close: pd.Series, fast: int = MACD_FAST, slow: int = MACD_SLOW, signal: int = MACD_SIGNAL):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, signal_line, macd_line - signal_line


def bollinger(close: pd.Series, period: int = BB_PERIOD, std_mult: float = BB_STD):
    ma = close.rolling(period).mean()
    std = close.rolling(period).std(ddof=0)
    return ma, ma + std_mult * std, ma - std_mult * std


def cci(df: pd.DataFrame, period: int = CCI_PERIOD) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    ma = tp.rolling(period).mean()
    md = tp.rolling(period).apply(lambda x: float(np.mean(np.abs(x - np.mean(x)))), raw=True)
    return (tp - ma) / (0.015 * md.replace(0, np.nan))


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """OHLCV → 지표 컬럼 전체 생성. 하위 모든 모듈이 이 컬럼들에 의존한다."""
    out = df.copy()
    close = out["close"]

    out["EMA21"] = close.ewm(span=21, adjust=False).mean()
    out["EMA55"] = close.ewm(span=55, adjust=False).mean()
    out["HMA"] = hma(close, HMA_PERIOD)
    out["HMA3"] = hma(close, HMA3_PERIOD)

    out["RSI"] = wilder_rsi(close, RSI_PERIOD)
    rsi_min = out["RSI"].rolling(STOCH_PERIOD).min()
    rsi_max = out["RSI"].rolling(STOCH_PERIOD).max()
    rng = (rsi_max - rsi_min).replace(0, np.nan)
    raw_k = ((out["RSI"] - rsi_min) / rng * 100.0).clip(0.0, 100.0)
    out["STOCH_K"] = raw_k.rolling(STOCH_K_SMOOTH).mean()
    out["STOCH_D"] = out["STOCH_K"].rolling(STOCH_D_SMOOTH).mean()

    plus_di, minus_di, adx_ = adx_dmi(out)
    out["PLUS_DI"] = plus_di
    out["MINUS_DI"] = minus_di
    out["ADX"] = adx_

    m, s, h = macd(close)
    out["MACD"] = m
    out["MACD_SIG"] = s
    out["MACD_HIST"] = h

    mid, up, low = bollinger(close)
    out["BB_MID"] = mid
    out["BB_UP"] = up
    out["BB_LOW"] = low
    width = ((up - low) / mid.replace(0, np.nan)) * 100.0
    out["BB_WIDTH"] = width
    thr = width.rolling(100, min_periods=30).quantile(BB_SQUEEZE_PCT / 100.0)
    out["BB_SQUEEZE"] = width <= thr

    out["CCI"] = cci(out)
    out["ATR"] = atr(out)

    tp = (out["high"] + out["low"] + out["close"]) / 3.0
    pv = (tp * out["volume"]).rolling(VWAP_WINDOW).sum()
    vv = out["volume"].rolling(VWAP_WINDOW).sum().replace(0, np.nan)
    out["VWAP"] = pv / vv

    direction = np.sign(close.diff().fillna(0.0))
    out["OBV"] = (direction * out["volume"]).cumsum()
    out["OBV_EMA"] = out["OBV"].ewm(span=OBV_EMA_SPAN, adjust=False).mean()

    vol_mean = out["volume"].rolling(VOL_ZSCORE_LOOKBACK).mean()
    vol_std = out["volume"].rolling(VOL_ZSCORE_LOOKBACK).std(ddof=0).replace(0, np.nan)
    out["VOL_Z"] = (out["volume"] - vol_mean) / vol_std
    out["RET"] = close.pct_change()
    return out


# =============================================================================
# 5. 신호 엔진 (국면 인식 가중 합산)
# =============================================================================
def grade_from_score(score: float) -> tuple[str, str]:
    if score >= SCORE_STRONG:
        return "강한 매수", "success"
    if score >= SCORE_MILD:
        return "매수 관점", "success"
    if score <= -SCORE_STRONG:
        return "강한 매도", "error"
    if score <= -SCORE_MILD:
        return "매도 관점", "error"
    return "관망", "off"


def compute_signal(df: pd.DataFrame, htf_dir: int) -> dict | None:
    if df is None or len(df) < MIN_BARS_FOR_SIGNAL:
        return None
    cur = df.iloc[-1]
    prev = df.iloc[-2]

    adx_v = _f(cur["ADX"], 0.0)
    is_trend = bool(adx_v >= ADX_TREND_MIN)
    regime = "추세장" if is_trend else "횡보장"
    comps = []

    def add(name: str, value: float, weight: float, detail: str) -> None:
        comps.append({"지표": name, "방향": value, "가중치": weight, "설명": detail})

    c_close = _f(cur["close"])
    c_e21, c_e55 = _f(cur["EMA21"]), _f(cur["EMA55"])
    c_h3, c_h = _f(cur["HMA3"]), _f(cur["HMA"])

    ma_up = bool(c_close > c_e21 and c_e21 > c_e55 and c_h3 > c_h)
    ma_dn = bool(c_close < c_e21 and c_e21 < c_e55 and c_h3 < c_h)
    add("이동평균 정렬", 1.0 if ma_up else (-1.0 if ma_dn else 0.0),
        2.0 if is_trend else 0.8,
        "EMA21>EMA55 · HMA3>HMA" if ma_up else ("EMA21<EMA55 · HMA3<HMA" if ma_dn else "혼조"))

    add("상위 시간프레임", float(htf_dir), 1.2 if is_trend else 0.5,
        {1: "상위도 상승", -1: "상위도 하락"}.get(htf_dir, "혼조"))

    hist = _f(cur["MACD_HIST"], 0.0)
    add("MACD", 1.0 if hist > 0 else (-1.0 if hist < 0 else 0.0), 1.2 if is_trend else 0.8,
        f"히스토그램 {hist:+.4f}")

    rsi_v = _f(cur["RSI"], 50.0)
    if is_trend:
        rsi_val = float(np.clip((rsi_v - RSI_TREND_PIVOT) / 20.0, -1.0, 1.0))
        rsi_desc = f"RSI {rsi_v:.1f} · 추세 분기선 50 기준"
    else:
        if rsi_v <= RSI_OS:
            rsi_val = 1.0
        elif rsi_v >= RSI_OB:
            rsi_val = -1.0
        else:
            rsi_val = float((RSI_TREND_PIVOT - rsi_v) / 20.0) * 0.5
        rsi_desc = f"RSI {rsi_v:.1f} · 평균회귀 관점"
    add("RSI", rsi_val, 1.0, rsi_desc)

    k_now, d_now = _f(cur["STOCH_K"], 50.0), _f(cur["STOCH_D"], 50.0)
    k_pre, d_pre = _f(prev["STOCH_K"], 50.0), _f(prev["STOCH_D"], 50.0)
    if k_now > d_now and k_pre <= d_pre and k_now < 50:
        st_val, st_desc = 1.0, "Stoch RSI 골든크로스(하단)"
    elif k_now < d_now and k_pre >= d_pre and k_now > 50:
        st_val, st_desc = -1.0, "Stoch RSI 데드크로스(상단)"
    elif k_now <= STOCH_OS:
        st_val, st_desc = 1.0, f"Stoch RSI 과매도 {k_now:.1f}"
    elif k_now >= STOCH_OB:
        st_val, st_desc = -1.0, f"Stoch RSI 과매수 {k_now:.1f}"
    else:
        st_val, st_desc = 0.0, f"%K {k_now:.1f} / %D {d_now:.1f}"
    add("Stochastic RSI", st_val, 0.9, st_desc)

    di_diff = _f(cur["PLUS_DI"], 0.0) - _f(cur["MINUS_DI"], 0.0)
    add("DMI 방향", 1.0 if di_diff > 0 else (-1.0 if di_diff < 0 else 0.0),
        1.0 if is_trend else 0.3,
        f"ADX {adx_v:.1f} · +DI-−DI {di_diff:+.2f}")

    bb_up, bb_low = _f(cur["BB_UP"]), _f(cur["BB_LOW"])
    if pd.notna(bb_up) and pd.notna(bb_low):
        if is_trend:
            bb_val = 1.0 if c_close > bb_up else (-1.0 if c_close < bb_low else 0.0)
            bb_desc = "밴드 상단 돌파" if bb_val > 0 else ("밴드 하단 이탈" if bb_val < 0 else "밴드 내부")
        else:
            bb_val = 1.0 if c_close <= bb_low else (-1.0 if c_close >= bb_up else 0.0)
            bb_desc = "밴드 하단 반등 기대" if bb_val > 0 else ("밴드 상단 부담" if bb_val < 0 else "밴드 내부")
    else:
        bb_val, bb_desc = 0.0, "데이터 부족"
    add("볼린저", bb_val, 0.8, bb_desc)

    vol_z = _f(cur["VOL_Z"], 0.0)
    body = float(c_close - _f(cur["open"]))
    if pd.notna(vol_z) and vol_z >= VOL_Z_HOT:
        vol_val = 1.0 if body > 0 else (-1.0 if body < 0 else 0.0)
        vol_desc = f"거래량 z {vol_z:.2f} 급증"
    else:
        vol_val, vol_desc = 0.0, f"거래량 z {vol_z:.2f}" if pd.notna(vol_z) else "데이터 부족"
    add("거래량", vol_val, 0.7, vol_desc)

    obv_up = _f(cur["OBV"], 0.0) > _f(cur["OBV_EMA"], 0.0)
    add("OBV", 1.0 if obv_up else -1.0, 0.7, "OBV>EMA (매집)" if obv_up else "OBV<EMA (분산)")

    vwap = _f(cur["VWAP"])
    add("VWAP", 0.0 if pd.isna(vwap) else (1.0 if c_close > vwap else -1.0), 0.8,
        "VWAP 위" if (pd.notna(vwap) and c_close > vwap) else ("VWAP 아래" if pd.notna(vwap) else "데이터 부족"))

    cci_v = _f(cur["CCI"], 0.0)
    add("CCI", 1.0 if cci_v > CCI_OB else (-1.0 if cci_v < CCI_OS else 0.0), 0.6,
        f"CCI {cci_v:.1f}")

    w_sum = sum(c["가중치"] for c in comps)
    score = 0.0
    if w_sum > 0:
        score = sum(c["방향"] * c["가중치"] for c in comps) / w_sum * 100.0

    grade, kind = grade_from_score(score)
    return {
        "score": score,
        "grade": grade,
        "kind": kind,
        "regime": regime,
        "adx": adx_v,
        "strong_trend": bool(adx_v >= ADX_STRONG),
        "htf": htf_dir,
        "components": pd.DataFrame(comps),
        "price": c_close,
        "atr": _f(cur["ATR"]),
        "squeeze": bool(cur["BB_SQUEEZE"]) if pd.notna(cur["BB_SQUEEZE"]) else False,
        "vol_z": vol_z,
        "rsi": rsi_v,
    }


# =============================================================================
# 6. 리스크 엔진
# =============================================================================
def risk_metrics(df: pd.DataFrame, unit: int) -> dict:
    empty = {"vol_ann": np.nan, "mdd": np.nan, "sharpe_like": np.nan, "avg_range": np.nan}
    if df is None or len(df) < 30:
        return empty
    ret = df["RET"].dropna().tail(RISK_WINDOW)
    if ret.empty:
        return empty
    vol = float(ret.std(ddof=0)) * float(np.sqrt(ANN_MINUTES / max(unit, 1)))
    close = df["close"].tail(RISK_WINDOW)
    peak = close.cummax()
    dd = (close / peak - 1.0)
    mdd = float(dd.min())
    mean_ret = float(ret.mean())
    sharpe_like = float(mean_ret / ret.std(ddof=0)) if float(ret.std(ddof=0)) > 0 else np.nan
    rng = ((df["high"] - df["low"]) / df["close"].replace(0, np.nan)).tail(RISK_WINDOW)
    return {
        "vol_ann": vol,
        "mdd": mdd,
        "sharpe_like": sharpe_like,
        "avg_range": float(rng.mean()) if not rng.empty else np.nan,
    }


def position_plan(price: float, atr_value: float, equity: float, direction: str = "long") -> dict | None:
    if not all(pd.notna(x) for x in [price, atr_value, equity]):
        return None
    if price <= 0 or atr_value <= 0 or equity <= 0:
        return None
    stop_dist = ATR_STOP_MULT * atr_value
    target_dist = ATR_TARGET_MULT * atr_value
    if direction == "long":
        stop_price = price - stop_dist
        target_price = price + target_dist
    else:
        stop_price = price + stop_dist
        target_price = price - target_dist
    risk_amount = equity * RISK_PER_TRADE
    qty = risk_amount / stop_dist if stop_dist > 0 else 0.0
    notional = qty * price
    if notional > equity:
        qty = equity / price
        notional = qty * price
    rr = target_dist / stop_dist if stop_dist > 0 else np.nan
    return {
        "direction": direction,
        "entry": price,
        "stop": stop_price,
        "target": target_price,
        "qty": qty,
        "notional": notional,
        "risk_amount": risk_amount,
        "rr": rr,
        "fee": notional * UPBIT_FEE * 2,
        "revised": bool(notional >= equity),
    }


# =============================================================================
# 7. 패턴 감지
# =============================================================================
def find_pivots(df: pd.DataFrame) -> tuple[list[int], list[int]]:
    highs, lows = [], []
    n = len(df)
    for i in range(PIVOT_LEFT, n - PIVOT_RIGHT):
        window = df.iloc[i - PIVOT_LEFT: i + PIVOT_RIGHT + 1]
        if _f(df["high"].iloc[i]) >= _f(window["high"].max()):
            highs.append(i)
        if _f(df["low"].iloc[i]) <= _f(window["low"].min()):
            lows.append(i)
    return highs, lows


def detect_patterns(df: pd.DataFrame) -> list[dict]:
    out: list[dict] = []
    if df is None or len(df) < MIN_BARS_FOR_SIGNAL:
        return out
    highs, lows = find_pivots(df)
    last_price = _f(df["close"].iloc[-1])

    if len(highs) >= 2:
        i1, i2 = highs[-2], highs[-1]
        p1, p2 = _f(df["high"].iloc[i1]), _f(df["high"].iloc[i2])
        if p1 > 0 and abs(p2 - p1) / p1 <= PIVOT_TOL and (i2 - i1) >= PIVOT_RIGHT * 2:
            neck = _f(df["low"].iloc[i1:i2 + 1].min())
            depth = (min(p1, p2) - neck) / min(p1, p2) if min(p1, p2) > 0 else 0.0
            if depth >= MIN_SWING:
                out.append({
                    "패턴": "이중천장 (Double Top)",
                    "방향": "하락 반전",
                    "레벨": f"{min(p1, p2):,.4f}",
                    "넥라인": f"{neck:,.4f}",
                    "비고": f"두 고점 차이 {abs(p2 - p1) / p1 * 100:.2f}% · 깊이 {depth * 100:.2f}%",
                })

    if len(lows) >= 2:
        i1, i2 = lows[-2], lows[-1]
        p1, p2 = _f(df["low"].iloc[i1]), _f(df["low"].iloc[i2])
        if p1 > 0 and abs(p2 - p1) / p1 <= PIVOT_TOL and (i2 - i1) >= PIVOT_RIGHT * 2:
            neck = _f(df["high"].iloc[i1:i2 + 1].max())
            depth = (neck - max(p1, p2)) / neck if neck > 0 else 0.0
            if depth >= MIN_SWING:
                out.append({
                    "패턴": "이중바닥 (Double Bottom)",
                    "방향": "상승 반전",
                    "레벨": f"{max(p1, p2):,.4f}",
                    "넥라인": f"{neck:,.4f}",
                    "비고": f"두 저점 차이 {abs(p2 - p1) / p1 * 100:.2f}% · 깊이 {depth * 100:.2f}%",
                })

    if len(highs) >= 3:
        p = [_f(df["high"].iloc[i]) for i in highs[-3:]]
        if p[1] > p[0] and p[1] > p[2] and abs(p[2] - p[0]) / max(p[0], 1e-9) <= PIVOT_TOL * 1.5:
            out.append({"패턴": "헤드앤숄더", "방향": "하락 반전",
                        "레벨": f"{p[1]:,.4f}", "넥라인": "-", "비고": "가운데 고점이 가장 높음"})

    if len(lows) >= 3:
        p = [_f(df["low"].iloc[i]) for i in lows[-3:]]
        if p[1] < p[0] and p[1] < p[2] and abs(p[2] - p[0]) / max(p[0], 1e-9) <= PIVOT_TOL * 1.5:
            out.append({"패턴": "역헤드앤숄더", "방향": "상승 반전",
                        "레벨": f"{p[1]:,.4f}", "넥라인": "-", "비고": "가운데 저점이 가장 낮음"})

    if out and pd.notna(last_price):
        for row in out:
            row["현재가"] = f"{last_price:,.4f}"
    return out


# =============================================================================
# 8. 알림 (텔레그램 + 쿨다운/중복 방지)
# =============================================================================
def _init_alert_state() -> None:
    st.session_state.setdefault("alert_ts", {})
    st.session_state.setdefault("alert_log", [])
    st.session_state.setdefault("tg_sent", {})


def send_telegram(text: str) -> tuple[bool, str]:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return False, "텔레그램 시크릿 미설정"
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
            json={"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "HTML"},
            timeout=HTTP_TIMEOUT,
        )
        if resp.status_code == 200:
            return True, "전송 완료"
        return False, f"HTTP {resp.status_code}"
    except requests.RequestException as exc:
        return False, f"네트워크 오류: {exc.__class__.__name__}"


def notify(kind: str, title: str, body: str, send: bool = True) -> bool:
    """쿨다운(같은 종류 반복 억제) + 중복문자 방지 후 로그/전송."""
    _init_alert_state()
    now = datetime.now()
    cooldown_min = ALERT_COOLDOWN.get(kind, 30)
    last = st.session_state["alert_ts"].get(kind)
    if last and (now - last) < timedelta(minutes=cooldown_min):
        return False

    message = f"[MIWOONI] {title}\n{body}"
    dedup = st.session_state["tg_sent"]
    for key, ts in list(dedup.items()):
        if (now - ts).total_seconds() > TG_DEDUP_WINDOW:
            dedup.pop(key, None)
    if message in dedup:
        return False

    st.session_state["alert_ts"][kind] = now
    dedup[message] = now
    st.session_state["alert_log"].insert(0, {
        "시각": now.strftime("%H:%M:%S"),
        "종류": kind,
        "내용": message,
        "전송": ("전송시도" if send else "화면만"),
    })
    st.session_state["alert_log"] = st.session_state["alert_log"][:80]

    sent = False
    if send:
        sent, reason = send_telegram(message)
        if not sent and st.session_state["alert_log"]:
            st.session_state["alert_log"][0]["전송"] = reason
    return sent


# =============================================================================
# 9. UI 구성 요소
# =============================================================================
def price_chart(df: pd.DataFrame, market: str, unit: int) -> None:
    if not HAS_PLOTLY:
        st.warning("plotly 패키지가 없어 차트를 그릴 수 없습니다. requirements.txt 에 plotly 를 추가하세요.")
        return

    view = df.tail(120).copy()
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.72, 0.28], vertical_spacing=0.03,
        subplot_titles=("가격 · 추세", "거래량"),
    )
    fig.add_trace(go.Candlestick(
        x=view["datetime"], open=view["open"], high=view["high"],
        low=view["low"], close=view["close"], name="캔들",
        increasing_line_color="#26a69a", decreasing_line_color="#ef5350",
    ), row=1, col=1)

    fig.add_trace(go.Scatter(x=view["datetime"], y=view["BB_UP"], name="BB 상단",
                             line=dict(color="#b0bec5", width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=view["datetime"], y=view["BB_LOW"], name="BB 하단",
                             line=dict(color="#b0bec5", width=1),
                             fill="tonexty", fillcolor="rgba(176,190,197,0.12)"), row=1, col=1)
    fig.add_trace(go.Scatter(x=view["datetime"], y=view["EMA21"], name="EMA21",
                             line=dict(color="#1e88e5", width=1.4)), row=1, col=1)
    fig.add_trace(go.Scatter(x=view["datetime"], y=view["EMA55"], name="EMA55",
                             line=dict(color="#8e24aa", width=1.4)), row=1, col=1)
    fig.add_trace(go.Scatter(x=view["datetime"], y=view["HMA"], name="HMA16",
                             line=dict(color="#fb8c00", width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=view["datetime"], y=view["VWAP"], name="VWAP20",
                             line=dict(color="#546e7a", width=1, dash="dot")), row=1, col=1)

    colors = ["#26a69a" if c >= o else "#ef5350" for c, o in zip(view["close"], view["open"])]
    fig.add_trace(go.Bar(x=view["datetime"], y=view["volume"], name="거래량",
                         marker_color=colors), row=2, col=1)

    fig.update_layout(
        height=560, template="plotly_white", hovermode="x unified",
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", y=1.06, x=0),
        xaxis_rangeslider_visible=False,
    )
    fig.update_yaxes(title_text="KRW", row=1, col=1)
    st.plotly_chart(fig, use_container_width=True)


def oscillator_chart(df: pd.DataFrame) -> None:
    if not HAS_PLOTLY:
        return
    view = df.tail(120)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        subplot_titles=("RSI(14) · Stoch RSI", "MACD(12,26,9)", "ADX(14) · DMI(14)"))
    fig.add_trace(go.Scatter(x=view["datetime"], y=view["RSI"], name="RSI",
                             line=dict(color="#5e35b1", width=1.6)), row=1, col=1)
    fig.add_trace(go.Scatter(x=view["datetime"], y=view["STOCH_K"], name="%K",
                             line=dict(color="#00acc1", width=1.2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=view["datetime"], y=view["STOCH_D"], name="%D",
                             line=dict(color="#ff7043", width=1.2)), row=1, col=1)
    for level, color in [(RSI_OB, "#ef9a9a"), (RSI_OS, "#a5d6a7"), (50, "#e0e0e0")]:
        fig.add_hline(y=level, line=dict(color=color, width=1, dash="dot"), row=1, col=1)

    fig.add_trace(go.Bar(x=view["datetime"], y=view["MACD_HIST"], name="Hist",
                         marker_color=np.where(view["MACD_HIST"] >= 0, "#26a69a", "#ef5350")), row=2, col=1)
    fig.add_trace(go.Scatter(x=view["datetime"], y=view["MACD"], name="MACD",
                             line=dict(color="#1e88e5", width=1.4)), row=2, col=1)
    fig.add_trace(go.Scatter(x=view["datetime"], y=view["MACD_SIG"], name="Signal",
                             line=dict(color="#fb8c00", width=1.2)), row=2, col=1)

    fig.add_trace(go.Scatter(x=view["datetime"], y=view["ADX"], name="ADX",
                             line=dict(color="#212121", width=2)), row=3, col=1)
    fig.add_trace(go.Scatter(x=view["datetime"], y=view["PLUS_DI"], name="+DI",
                             line=dict(color="#43a047", width=1.2)), row=3, col=1)
    fig.add_trace(go.Scatter(x=view["datetime"], y=view["MINUS_DI"], name="-DI",
                             line=dict(color="#e53935", width=1.2)), row=3, col=1)
    fig.add_hline(y=ADX_TREND_MIN, line=dict(color="#bdbdbd", width=1, dash="dash"), row=3, col=1)

    fig.update_layout(height=620, template="plotly_white", hovermode="x unified",
                      margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=1.05, x=0),
                      xaxis_rangeslider_visible=False)
    st.plotly_chart(fig, use_container_width=True)


def build_overview(prices: dict, goals: dict) -> pd.DataFrame:
    rows = []
    total_value = 0.0
    for mk in MARKETS:
        tk = prices.get(mk, {})
        price = _f(tk.get("trade_price"))
        qty = float(HOLDINGS.get(mk, 0.0))
        value = price * qty if pd.notna(price) else np.nan
        if pd.notna(value):
            total_value += value
        goal = float(goals.get(mk, 0.0))
        progress = (qty / goal * 100.0) if goal > 0 else np.nan
        rows.append({
            "마켓": mk,
            "현재가(KRW)": price,
            "24h 등락률(%)": _f(tk.get("signed_change_rate")) * 100.0,
            "보유수량": qty,
            "평가금액(KRW)": value,
            "목표수량": goal,
            "목표달성률(%)": progress,
        })
    df = pd.DataFrame(rows)
    df["비중(%)"] = (df["평가금액(KRW)"] / total_value * 100.0) if total_value > 0 else np.nan
    return df


# =============================================================================
# 10. 로그인
# =============================================================================
def login_gate() -> bool:
    st.session_state.setdefault("authed", False)
    st.session_state.setdefault("login_fails", 0)
    st.session_state.setdefault("authed_at", None)

    if st.session_state["authed"]:
        started = st.session_state.get("authed_at")
        if started and (datetime.now() - started) > timedelta(minutes=SESSION_TIMEOUT_MIN):
            st.session_state["authed"] = False
            st.info("세션이 만료되었습니다. 다시 로그인해 주세요.")
        else:
            return True

    st.subheader("🔐 로그인")
    if APP_PW is None:
        st.warning(
            "APP_PW 시크릿이 설정되지 않았습니다. "
            "Streamlit Cloud → Settings → Secrets 에 APP_PW 를 추가하면 잠금이 동작합니다. "
            "(지금은 시험용으로 잠금 없이 열람할 수 있습니다)"
        )
        if st.button("잠금 없이 열람"):
            st.session_state["authed"] = True
            st.session_state["authed_at"] = datetime.now()
            st.rerun()
        return False

    with st.form("login_form"):
        uid = st.text_input("아이디", value="")
        pw = st.text_input("비밀번호", type="password")
        submitted = st.form_submit_button("로그인")

    if submitted:
        if st.session_state["login_fails"] >= LOGIN_MAX_FAILS:
            st.error("로그인 실패 횟수를 초과했습니다. 앱을 새로고침한 뒤 다시 시도하세요.")
            return False
        if _safe_eq(uid.strip(), (APP_ID or "").strip()) and _safe_eq(pw, APP_PW or ""):
            st.session_state["authed"] = True
            st.session_state["authed_at"] = datetime.now()
            st.session_state["login_fails"] = 0
            st.rerun()
        else:
            st.session_state["login_fails"] += 1
            time.sleep(LOGIN_FAIL_SLEEP)
            st.error(f"아이디 또는 비밀번호가 올바르지 않습니다. "
                     f"(실패 {st.session_state['login_fails']}/{LOGIN_MAX_FAILS})")
    return False


# =============================================================================
# 11. 메인
# =============================================================================
def main() -> None:
    st.set_page_config(page_title="MIWOONI 파동 대시보드", page_icon="📊", layout="wide")

    if not HAS_PLOTLY:
        st.error(
            "**의존성 누락: plotly**\n\n"
            "지금 화면에 뜬 ModuleNotFoundError 는 `import plotly.graph_objects` 가 실패해서 생긴 것입니다. "
            "저장소 루트에 `requirements.txt` 를 만들고 아래 세 줄을 넣은 뒤 "
            "Manage app → Reboot 로 재시작하세요.\n\n"
            "```\nstreamlit\npandas\nnumpy\nrequests\nplotly\n```"
        )

    if not login_gate():
        return

    _init_alert_state()
    goals = dict(DEFAULT_GOALS)

    with st.sidebar:
        st.header("⚙️ 설정")
        market = st.selectbox("마켓", MARKETS, index=0,
                              format_func=lambda m: f"{m} ({HOLDINGS.get(m, 0.0):,.2f}개 보유)")
        unit = st.selectbox("봉 주기", list(TIMEFRAMES.keys()),
                            index=list(TIMEFRAMES.keys()).index(15),
                            format_func=lambda u: TIMEFRAMES[u])
        st.caption(f"상위 추세 기준: {TIMEFRAMES[HTF_MAP.get(unit, unit)]}")

        st.divider()
        st.subheader("🎯 수량 목표")
        for mk in MARKETS:
            default_goal = float(DEFAULT_GOALS.get(mk, 0.0))
            goals[mk] = st.number_input(
                mk, min_value=0.0, value=default_goal, step=1000.0,
                key=f"goal_{mk}", format="%.4f",
            )

        st.divider()
        equity = st.number_input("리스크 기준 자산(원)", min_value=0.0,
                                 value=float(TOTAL_INVESTMENT), step=1_000_000.0,
                                 format="%.0f")
        alerts_on = st.toggle("텔레그램 알림", value=bool(TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID))
        auto = st.toggle("10초 자동 새로고침", value=False)

        if st.button("시크릿 상태 확인"):
            st.write({
                "APP_ID": APP_ID,
                "APP_PW": "설정됨" if APP_PW else "없음",
                "TELEGRAM_BOT_TOKEN": "설정됨" if TELEGRAM_BOT_TOKEN else "없음",
                "TELEGRAM_CHAT_ID": "설정됨" if TELEGRAM_CHAT_ID else "없음",
            })
        if st.button("텔레그램 테스트"):
            ok, reason = send_telegram("[MIWOONI] 테스트 메시지")
            st.success(reason) if ok else st.error(reason)

    if auto:
        if HAS_AUTOREFRESH:
            st_autorefresh(interval=REFRESH_MS, key="auto_refresh")
            st.caption(f"자동 새로고침 중 · {REFRESH_MS // 1000}초 간격")
        else:
            st.caption("streamlit-autorefresh 미설치 → 자동 새로고침 꺼짐 (requirements.txt 에 추가)")

    prices, price_err = get_prices()
    overview = build_overview(prices, goals)

    if price_err:
        st.warning(
            f"업비트 시세 조회 실패: {price_err}\n\n"
            "· `HTTP 403` 이면 업비트가 해외 IP(클라우드)를 차단한 경우입니다. "
            "Streamlit Cloud 는 해외 리전에서 돌기 때문에 국내 IP 프록시가 필요할 수 있습니다.\n"
            "· 60초 동안은 재요청을 자동으로 쉬어 요청 폭주를 막습니다."
        )

    st.title("📊 MIWOONI 파동 매매 대시보드")
    st.caption(
        f"마켓 {len(MARKETS)}개 · 시세 {len(prices)}건 정상 · "
        f"기준 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} · "
        "정보 제공용이며 투자 자문이 아닙니다."
    )

    df = load_ohlcv(market, unit)
    htf_dir = htf_trend(market, unit) if not df.empty else 0
    signal = compute_signal(df, htf_dir) if not df.empty else None

    tab_overview, tab_chart, tab_signal, tab_risk, tab_pattern, tab_alerts = st.tabs(
        ["개요", "차트", "신호", "리스크", "패턴", "알림"]
    )

    with tab_overview:
        st.subheader("보유 현황")
        st.dataframe(
            overview.style.format({
                "현재가(KRW)": "{:,.4f}",
                "24h 등락률(%)": "{:+.2f}",
                "보유수량": "{:,.4f}",
                "평가금액(KRW)": "{:,.0f}",
                "목표수량": "{:,.0f}",
                "목표달성률(%)": "{:.1f}",
                "비중(%)": "{:.1f}",
            }, na_rep="-"),
            use_container_width=True, hide_index=True,
        )
        valid = overview.dropna(subset=["비중(%)"])
        total_value = float(overview["평가금액(KRW)"].fillna(0).sum())
        c1, c2, c3 = st.columns(3)
        c1.metric("총 평가금액", f"{total_value:,.0f} 원")
        pnl = total_value - TOTAL_INVESTMENT
        c2.metric("평가손익(원금 대비)", f"{pnl:+,.0f} 원",
                  f"{(pnl / TOTAL_INVESTMENT * 100):+.2f}%" if TOTAL_INVESTMENT else None)
        c3.metric("기준자산", BASE_MARKET, f"{len(valid)}종목 시세 반영")

        high = valid[valid["비중(%)"] >= CONCENTRATION_HIGH * 100]
        warn = valid[(valid["비중(%)"] >= CONCENTRATION_WARN * 100) &
                     (valid["비중(%)"] < CONCENTRATION_HIGH * 100)]
        for _, row in high.iterrows():
            st.error(f"집중 위험: {row['마켓']} 비중 {row['비중(%)']:.1f}% (기준 {CONCENTRATION_HIGH*100:.0f}% 초과)")
        for _, row in warn.iterrows():
            st.warning(f"집중 주의: {row['마켓']} 비중 {row['비중(%)']:.1f}% (기준 {CONCENTRATION_WARN*100:.0f}% 초과)")

    with tab_chart:
        st.subheader(f"{market} · {TIMEFRAMES[unit]} 봉")
        if df.empty:
            st.info("차트를 그릴 캔들 데이터가 없습니다. 위 경고 메시지를 확인하세요.")
        else:
            price_chart(df, market, unit)
            oscillator_chart(df)

    with tab_signal:
        if signal is None:
            st.info("신호를 계산할 봉이 부족합니다(최소 60봉 필요) 또는 데이터 조회 실패.")
        else:
            a, b, c, d = st.columns(4)
            a.metric("복합 점수", f"{signal['score']:+.1f}", f"{signal['grade']}")
            b.metric("국면", signal["regime"], f"ADX {signal['adx']:.1f}")
            c.metric("상위 추세", {1: "상승", -1: "하락", 0: "혼조"}[signal["htf"]])
            d.metric("변동성(ATR)", f"{signal['atr']:,.4f}" if pd.notna(signal["atr"]) else "-")

            if signal["score"] >= SCORE_MILD:
                st.success(f"**{signal['grade']}** — 점수 {signal['score']:+.1f} (기준 +{SCORE_MILD})")
            elif signal["score"] <= -SCORE_MILD:
                st.error(f"**{signal['grade']}** — 점수 {signal['score']:+.1f} (기준 -{SCORE_MILD})")
            else:
                st.info(f"**관망** — 점수 {signal['score']:+.1f} (±{SCORE_MILD} 미만)")
            if signal["squeeze"]:
                st.warning("볼린저 스퀴즈: 밴드폭이 최근 구간 하위 20% → 변동성 확대 임박")

            st.dataframe(signal["components"].style.format({
                "방향": "{:+.1f}", "가중치": "{:.1f}",
            }), use_container_width=True, hide_index=True)
            st.caption("방향(-1~+1) × 가중치의 가중평균을 -100~+100 으로 환산한 값입니다. "
                       f"추세장 가중치 상향 기준 ADX {ADX_TREND_MIN}.")

    with tab_risk:
        st.subheader("리스크 지표")
        if df.empty:
            st.info("데이터 없음")
        else:
            rm = risk_metrics(df, unit)
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("연율 변동성", f"{rm['vol_ann']*100:.1f}%" if pd.notna(rm["vol_ann"]) else "-")
            r2.metric("최대낙폭(MDD)", f"{rm['mdd']*100:.1f}%" if pd.notna(rm["mdd"]) else "-")
            r3.metric("샤프 유사도", f"{rm['sharpe_like']:.2f}" if pd.notna(rm["sharpe_like"]) else "-")
            r4.metric("평균 봉 진폭", f"{rm['avg_range']*100:.2f}%" if pd.notna(rm["avg_range"]) else "-")

            price_now = _f(df["close"].iloc[-1])
            atr_now = _f(df["ATR"].iloc[-1])
            plan = position_plan(price_now, atr_now, equity, "long")
            if plan is None:
                st.info("포지션 계산에 필요한 가격/ATR/자산 값이 부족합니다.")
            else:
                st.subheader("포지션 플랜 (ATR 기준)")
                p1, p2, p3 = st.columns(3)
                p1.metric("진입(현재가)", f"{plan['entry']:,.4f}")
                p2.metric("손절(2×ATR)", f"{plan['stop']:,.4f}",
                          f"{(plan['stop']/plan['entry']-1)*100:+.2f}%")
                p3.metric("목표(3×ATR)", f"{plan['target']:,.4f}",
                          f"{(plan['target']/plan['entry']-1)*100:+.2f}%")
                q1, q2, q3 = st.columns(3)
                q1.metric("제안 수량", f"{plan['qty']:,.4f} 개")
                q2.metric("투입 금액", f"{plan['notional']:,.0f} 원",
                          f"자산대비 {plan['notional']/max(equity,1)*100:.1f}%")
                q3.metric("손익비(R:R)", f"{plan['rr']:.2f}",
                          "충족" if plan["rr"] >= MIN_RR else f"미달({MIN_RR} 기준)")
                st.caption(f"1회 허용 리스크 = 자산의 {RISK_PER_TRADE*100:.0f}% "
                           f"({plan['risk_amount']:,.0f} 원) · 왕복 수수료 추정 {plan['fee']:,.0f} 원")
                if plan["revised"]:
                    st.warning("ATR 손절폭이 좁아 계산된 수량이 자산을 초과 → 100% 한도로 축소했습니다.")

    with tab_pattern:
        st.subheader("패턴 스캔")
        if df.empty:
            st.info("데이터 없음")
        else:
            pats = detect_patterns(df)
            if pats:
                st.dataframe(pd.DataFrame(pats), use_container_width=True, hide_index=True)
            else:
                st.info("현재 봉 기준으로 유의미한 반전 패턴이 감지되지 않았습니다.")
            st.caption(f"피벗 {PIVOT_LEFT}/{PIVOT_RIGHT}봉 · 동일레벨 허용 {PIVOT_TOL*100:.1f}% · "
                       f"최소 스윙 {MIN_SWING*100:.1f}%")

    with tab_alerts:
        st.subheader("알림 로그")
        if st.button("로그 비우기"):
            st.session_state["alert_log"] = []
            st.session_state["alert_ts"] = {}
            st.rerun()
        log = st.session_state.get("alert_log", [])
        if log:
            st.dataframe(pd.DataFrame(log), use_container_width=True, hide_index=True)
        else:
            st.info("아직 발생한 알림이 없습니다.")

    # ---- 알림 트리거 평가 ----
    if alerts_on and signal is not None and not df.empty:
        cur = df.iloc[-1]
        if abs(signal["score"]) >= SCORE_STRONG:
            notify("grade", f"{market} {signal['grade']}",
                   f"복합점수 {signal['score']:+.1f} · 국면 {signal['regime']} · "
                   f"현재가 {signal['price']:,.4f}", send=True)
        rsi_v = signal["rsi"]
        if rsi_v >= RSI_OB:
            notify("rsi_ob", f"{market} RSI 과매수", f"RSI {rsi_v:.1f} (≥{RSI_OB})", send=True)
        if rsi_v <= RSI_OS:
            notify("rsi_os", f"{market} RSI 과매도", f"RSI {rsi_v:.1f} (≤{RSI_OS})", send=True)
        if pd.notna(signal["vol_z"]) and signal["vol_z"] >= VOL_Z_EXTREME:
            notify("vol_spike", f"{market} 거래량 이상 급증",
                   f"z-score {signal['vol_z']:.2f} (≥{VOL_Z_EXTREME})", send=True)
        chg = _f(cur["RET"], 0.0) * 100.0
        if abs(chg) >= MOVE_ALERT_PCT:
            notify("move", f"{market} 단기 급변", f"직전 봉 대비 {chg:+.2f}%", send=True)
        for pat in detect_patterns(df):
            notify("pattern", f"{market} {pat['패턴']}",
                   f"{pat['방향']} · 레벨 {pat['레벨']}", send=True)

    st.divider()
    st.caption("⚠️ 본 대시보드는 정보 제공 및 의사결정 보조용이며 투자 자문이 아닙니다. "
               "모든 매매 판단과 결과의 책임은 사용자 본인에게 있습니다.")


if __name__ == "__main__":
    main()
