"""
========================================================================================
research_strategies.py — Porównanie 6 niestrojonych strategii na data_cache_8y/ (2018–2026)
========================================================================================
Skrypt badawczy 1:1 (NIE modyfikuje execution/, config.yaml, workflowów ani backtest.py):
- Uniwersum: akcje USA z data_cache_8y/ (bez ETF-ów, bez sufiksów kropkowych,
  filtr spójności max_daily_jump <= 40% identyczny z backtest.py).
- Okres testu: 2018-01-01 .. 2026-12-24 (rok 2017 jako rozgrzewka pod SMA200 i 12-1M).
- Egzekucja: Open[T+1], zero lookahead bias (wszystkie sygnały i stopy na koniec dnia T
  sterują wyłącznie dniem T+1; intraday SL przed TP przy kolizji na tej samej świecy).
- Portfel: stałe 5 slotów po 20% kapitału (max 100% zainwestowania, bez lewara),
  dzienna wycena mark-to-market (equity curve), koszt 0.05% na stronę (0.10% round-trip).
- Strategie:
  1. SPY Buy & Hold (Benchmark)
  2. Baseline: Mean Reversion (tp1_only, us_equity_only, score>=3, reguły 1:1 ze scanner/backtest)
  3. Trend Pullback (Close > SMA50 > SMA200, test EMA20/SMA20 + zielona świeca, SL 2*ATR, trailing 2*ATR / Close < SMA20)
  4. Donchian Breakout (Close > 20d High przy Close > SMA200, SL 2*ATR, wyjście max(10d Low, trailing 2*ATR))
  5. Liquidity Sweep / Failed Breakdown (Low < 20d Low, Close > 20d Low, dolny knot >= 1.5*korpus, SL poniżej Low, TP 2R, TimeStop 15d)
  6. Cross-Sectional Momentum (rebalans miesięczny, Top 5 wg zwrotu 12-1M, filtr Close > SMA200)
========================================================================================
"""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import indicators
from scanner import ETFScanner

CACHE_DIR = REPO_ROOT / "data_cache_8y"
TICKERS_FILE = REPO_ROOT / "tickers.csv"
CONFIG_FILE = REPO_ROOT / "config.yaml"

START_DATE = pd.Timestamp("2018-01-01")
END_DATE = pd.Timestamp("2026-12-31")
INITIAL_CAPITAL = 100_000.0
MAX_SLOTS = 5
SLOT_WEIGHT = 0.20
COST_PER_SIDE = 0.0005  # 0.05% per side = 0.10% round-trip
MAX_DAILY_JUMP = 0.40   # identyczny filtr spójności jak w backtest.py


# ======================================================================================
# STRUKTURY DANYCH
# ======================================================================================

@dataclass
class PendingSignal:
    ticker: str
    sector: str
    signal_date: pd.Timestamp
    rank_key: Tuple[Any, ...]
    # Parametry liczone na dniu T (bez lookahead)
    atr14: float = 0.0
    sma20: float = 0.0
    signal_low: float = 0.0
    tp1_price: float = 0.0
    score: int = 0
    strategy_tag: str = ""


@dataclass
class Position:
    ticker: str
    sector: str
    signal_date: pd.Timestamp
    entry_date: pd.Timestamp
    entry_idx: int          # indeks w globalnym kalendarzu
    entry_price: float
    shares: float
    cost_basis: float       # entry_price * shares * (1 + COST_PER_SIDE)
    initial_sl: float       # NaN jeśli brak twardego SL (np. Momentum / SPY B&H)
    active_sl: float        # aktualny stop obowiązujący na kolejnej sesji
    tp_price: float         # NaN jeśli brak stałego TP
    time_stop: int          # 0 = brak TimeStop
    risk_per_share: float   # entry_price - initial_sl (NaN jeśli brak SL)
    highest_close: float
    highest_high: float
    holding_days: int = 0
    exit_next_open: bool = False
    exit_next_reason: str = ""


@dataclass
class ClosedTrade:
    ticker: str
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_price: float
    exit_price: float
    pnl_usd: float
    return_pct: float       # po kosztach (exit_net / entry_gross - 1)
    r_multiple: float       # NaN jeśli strategia bez twardego SL
    holding_days: int
    exit_reason: str


@dataclass
class StrategyResult:
    name: str
    equity: pd.Series
    trades: List[ClosedTrade]


# ======================================================================================
# ŁADOWANIE I PRZYGOTOWANIE DANYCH (CAUSAL)
# ======================================================================================

def _normalize_df(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    df = df.copy()
    df.columns = [str(c).capitalize() for c in df.columns]
    req = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in df.columns for c in req):
        return None
    df = df[req].dropna(subset=["Close"]).sort_index()
    for c in req:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna()
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    df.index = df.index.normalize()
    df = df[~df.index.duplicated(keep="last")]
    return df if len(df) >= 260 else None


def _is_sane(df: pd.DataFrame, max_jump: float = MAX_DAILY_JUMP) -> bool:
    if (df[["Open", "High", "Low", "Close"]] <= 0).any().any():
        return False
    prev_c = df["Close"].shift(1)
    mj = max(
        float(((df["Close"] / prev_c) - 1.0).abs().max()),
        float(((df["Open"] / prev_c) - 1.0).abs().max()),
    )
    return mj <= max_jump


def load_universe(config: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, Dict[str, np.ndarray]], Dict[str, str], pd.DatetimeIndex]:
    spy_path = CACHE_DIR / "SPY.csv"
    if not spy_path.exists():
        raise FileNotFoundError(f"Brak pliku {spy_path}")
    spy_df = _normalize_df(pd.read_csv(spy_path, index_col=0, parse_dates=True))
    assert spy_df is not None, "Uszkodzony SPY.csv"

    # Globalny kalendarz sesji USA (na podstawie SPY)
    cal = spy_df.index[(spy_df.index >= START_DATE) & (spy_df.index <= END_DATE)]

    tdf = pd.read_csv(TICKERS_FILE)
    us_rows = []
    for _, row in tdf.iterrows():
        t = str(row["ticker"]).strip()
        name = str(row.get("name", t)).strip()
        sec = str(row.get("sector", "General")).strip()
        if not t or "." in t:
            continue
        if ETFScanner.is_etf_instrument(t, name, sec):
            continue
        us_rows.append((t, name, sec))

    ind_cfg = config.get("indicators", {})
    rvol_win = int(ind_cfg.get("rvol", {}).get("window", 20))
    bb_win = int(ind_cfg.get("bollinger_bands", {}).get("window", 20))
    bb_std = float(ind_cfg.get("bollinger_bands", {}).get("num_std", 2.0))
    rsi_win = int(ind_cfg.get("rsi", {}).get("window", 14))
    macd_cfg = ind_cfg.get("macd", {})
    macd_f = int(macd_cfg.get("fast", 12))
    macd_s = int(macd_cfg.get("slow", 26))
    macd_sig = int(macd_cfg.get("signal", 9))
    fibo_win = int(ind_cfg.get("fibonacci", {}).get("lookback_window", 60))

    # Pełny kalendarz SPY (2017–2026) do wektorowego reindeksowania bez lookahead
    full_cal = spy_df.index
    ticker_arrays: Dict[str, Dict[str, np.ndarray]] = {}
    sector_map: Dict[str, str] = {}
    rejected_jump = 0

    for ticker, _name, sector in us_rows:
        safe = ticker.replace("/", "_")
        p = CACHE_DIR / f"{safe}.csv"
        if not p.exists():
            continue
        df = _normalize_df(pd.read_csv(p, index_col=0, parse_dates=True))
        if df is None:
            continue
        if not _is_sane(df):
            rejected_jump += 1
            continue

        # Wskaźniki ściśle przyczynowe liczone na oryginalnej historii spółki
        c = df["Close"]
        h = df["High"]
        l = df["Low"]
        o = df["Open"]
        v = df["Volume"]

        sma20 = c.rolling(20, min_periods=20).mean()
        ema20 = c.ewm(span=20, adjust=False, min_periods=20).mean()
        sma50 = c.rolling(50, min_periods=50).mean()
        sma200 = c.rolling(200, min_periods=200).mean()

        prev_c = c.shift(1)
        tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
        atr14 = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()

        sma_vol20 = v.rolling(rvol_win, min_periods=rvol_win).mean()
        rvol = v / sma_vol20.replace(0, np.nan)

        bb_mid, bb_upper, bb_lower = indicators.calculate_bollinger_bands(c, window=bb_win, num_std=bb_std)
        rsi14 = indicators.calculate_rsi(c, window=rsi_win)
        _, _, macd_hist = indicators.calculate_macd(c, fast=macd_f, slow=macd_s, signal=macd_sig)

        # Swing 60d (włącznie z dniem T — dla Mean Reversion 1:1 z backtest.py)
        roll_high_60 = h.rolling(fibo_win, min_periods=fibo_win).max()
        roll_low_60 = l.rolling(fibo_win, min_periods=fibo_win).min()

        # Prior N-day highs/lows (shift(1) => wyklucza dzień T, zero lookahead!)
        prev_high_20 = h.shift(1).rolling(20, min_periods=20).max()
        prev_low_20 = l.shift(1).rolling(20, min_periods=20).min()
        prev_low_10 = l.shift(1).rolling(10, min_periods=10).min()

        # Momentum 12-1M: Close[T-21] / Close[T-252] - 1
        mom_12_1 = (c.shift(21) / c.shift(252)) - 1.0

        # Siła względna 6M (126 sesji) do rankingu Trend Pullback / Donchian
        ret_126 = (c / c.shift(126)) - 1.0

        # Przeliczenie na globalny kalendarz (reindex tylko dla wyceny; tradable flaga na obecność notowania)
        present = pd.Series(1.0, index=df.index).reindex(full_cal, fill_value=0.0).values
        out = {
            "present": present,
            "Open": o.reindex(full_cal).values,
            "High": h.reindex(full_cal).values,
            "Low": l.reindex(full_cal).values,
            "Close": c.reindex(full_cal).values,
            "Volume": v.reindex(full_cal).values,
            "PrevClose": prev_c.reindex(full_cal).values,
            "PrevOpen": o.shift(1).reindex(full_cal).values,
            "SMA20": sma20.reindex(full_cal).values,
            "EMA20": ema20.reindex(full_cal).values,
            "SMA50": sma50.reindex(full_cal).values,
            "SMA200": sma200.reindex(full_cal).values,
            "ATR14": atr14.reindex(full_cal).values,
            "SMA_Vol20": sma_vol20.reindex(full_cal).values,
            "RVol": rvol.reindex(full_cal).values,
            "BB_Upper": bb_upper.reindex(full_cal).values,
            "BB_Lower": bb_lower.reindex(full_cal).values,
            "RSI14": rsi14.reindex(full_cal).values,
            "PrevRSI14": rsi14.shift(1).reindex(full_cal).values,
            "Prev2RSI14": rsi14.shift(2).reindex(full_cal).values,
            "MACD_Hist": macd_hist.reindex(full_cal).values,
            "PrevMACD_Hist": macd_hist.shift(1).reindex(full_cal).values,
            "RollHigh60": roll_high_60.reindex(full_cal).values,
            "RollLow60": roll_low_60.reindex(full_cal).values,
            "PrevHigh20": prev_high_20.reindex(full_cal).values,
            "PrevLow20": prev_low_20.reindex(full_cal).values,
            "PrevLow10": prev_low_10.reindex(full_cal).values,
            "Low10": l.rolling(10, min_periods=10).min().reindex(full_cal).values,
            "Mom12_1": mom_12_1.reindex(full_cal).values,
            "Ret126": ret_126.reindex(full_cal).values,
        }
        ticker_arrays[ticker] = out
        sector_map[ticker] = sector

    print(
        f"Załadowano {len(ticker_arrays)} akcji USA z {CACHE_DIR.name} "
        f"(odrzucono {rejected_jump} przez filtr max_daily_jump <= 40%). "
        f"Kalendarz testu: {cal[0].date()} -> {cal[-1].date()} ({len(cal)} sesji)."
    )
    return spy_df, ticker_arrays, sector_map, cal


# ======================================================================================
# STRATEGIA 1: SPY BUY & HOLD BENCHMARK
# ======================================================================================

def run_spy_benchmark(spy_df: pd.DataFrame, cal: pd.DatetimeIndex) -> StrategyResult:
    cash = INITIAL_CAPITAL
    s_open = spy_df["Open"].reindex(cal).values
    s_close = spy_df["Close"].reindex(cal).values

    entry_price = float(s_open[0])
    shares = cash / (entry_price * (1.0 + COST_PER_SIDE))
    entry_cost = shares * entry_price * (1.0 + COST_PER_SIDE)
    cash = 0.0

    eq_vals = np.empty(len(cal), dtype=float)
    for i in range(len(cal)):
        eq_vals[i] = shares * float(s_close[i])

    # Terminal exit cost for apples-to-apples round-trip reporting
    exit_price = float(s_close[-1])
    exit_net = shares * exit_price * (1.0 - COST_PER_SIDE)
    eq_vals[-1] = exit_net
    trade = ClosedTrade(
        ticker="SPY",
        entry_date=cal[0],
        exit_date=cal[-1],
        entry_price=entry_price,
        exit_price=exit_price,
        pnl_usd=exit_net - entry_cost,
        return_pct=(exit_net / entry_cost) - 1.0,
        r_multiple=float("nan"),
        holding_days=len(cal),
        exit_reason="EndOfPeriod",
    )
    return StrategyResult("1. SPY Buy & Hold", pd.Series(eq_vals, index=cal), [trade])


# ======================================================================================
# WSPÓLNY SILNIK PORTFELA (5 SLOTÓW × 20%, MARK-TO-MARKET, ZERO LOOKAHEAD)
# ======================================================================================

def _is_liquid(arr: Dict[str, np.ndarray], idx: int, min_vol: float, min_dvol: float) -> bool:
    if arr["present"][idx] == 0.0:
        return False
    sv = arr["SMA_Vol20"][idx]
    c = arr["Close"][idx]
    if np.isnan(sv) or np.isnan(c) or c < 2.0:
        return False
    return sv >= min_vol and (sv * c) >= min_dvol


def _close_position(
    pos: Position,
    exit_price: float,
    exit_date: pd.Timestamp,
    reason: str,
) -> Tuple[float, ClosedTrade]:
    gross_exit = pos.shares * exit_price
    net_exit = gross_exit * (1.0 - COST_PER_SIDE)
    pnl = net_exit - pos.cost_basis
    ret_pct = (net_exit / pos.cost_basis) - 1.0
    if not np.isnan(pos.risk_per_share) and pos.risk_per_share > 0:
        r_mult = pnl / (pos.shares * pos.risk_per_share)
    else:
        r_mult = float("nan")
    trade = ClosedTrade(
        ticker=pos.ticker,
        entry_date=pos.entry_date,
        exit_date=exit_date,
        entry_price=pos.entry_price,
        exit_price=exit_price,
        pnl_usd=pnl,
        return_pct=ret_pct,
        r_multiple=r_mult,
        holding_days=pos.holding_days,
        exit_reason=reason,
    )
    return net_exit, trade


def run_event_portfolio(
    name: str,
    full_cal: pd.DatetimeIndex,
    cal_start_idx: int,
    ticker_arrays: Dict[str, Dict[str, np.ndarray]],
    sector_map: Dict[str, str],
    signal_fn: Callable[[str, str, Dict[str, np.ndarray], int], Optional[PendingSignal]],
    init_pos_params_fn: Callable[[PendingSignal, float, Dict[str, np.ndarray], int], Optional[Tuple[float, float, int]]],
    eod_update_fn: Callable[[Position, Dict[str, np.ndarray], int], None],
    min_vol: float,
    min_dvol: float,
) -> StrategyResult:
    """
    Uniwersalny silnik dzienny:
    - W dniu `idx` (początek sesji):
      1. Realizuje wyjścia zaplanowane na `Open[idx]` (dec. na zamknięciu `idx-1`).
      2. Realizuje nowe wejścia z sygnałów wygenerowanych na zamknięciu `idx-1` po `Open[idx]`.
         Rozmiar pozycji: min(cash, equity_at_open * 0.20) — nigdy > 100% kapitału.
    - W trakcie sesji `idx`:
      3. Sprawdza luki otwarcia poniżej SL, następnie intraday SL (konserwatywnie przed TP), potem TP.
      4. Jeśli osiągnięto TimeStop -> zamknięcie po `Close[idx]`.
      5. Dla pozycji utrzymanych: `eod_update_fn` aktualizuje trailing stop / flagę wyjścia na `Open[idx+1]`.
    - Na końcu sesji `idx`:
      6. Zapisuje wycenę mark-to-market `cash + sum(shares * last_close)`.
      7. Generuje sygnały na dzień `idx+1`.
    """
    cash = INITIAL_CAPITAL
    positions: Dict[str, Position] = {}
    pending_entries: List[PendingSignal] = []
    closed_trades: List[ClosedTrade] = []
    last_known_close: Dict[str, float] = {}

    eval_len = len(full_cal) - cal_start_idx
    eq_vals = np.empty(eval_len, dtype=float)
    eval_dates = full_cal[cal_start_idx:]

    for offset in range(eval_len):
        idx = cal_start_idx + offset
        today = full_cal[idx]

        # 1. Wyjścia na Open[idx] zaplanowane na wczorajszym zamknięciu
        for tk in list(positions.keys()):
            pos = positions[tk]
            if not pos.exit_next_open:
                continue
            arr = ticker_arrays[tk]
            if arr["present"][idx] == 0.0:
                continue
            pos.holding_days += 1
            open_p = float(arr["Open"][idx])
            net_exit, tr = _close_position(pos, open_p, today, pos.exit_next_reason)
            cash += net_exit
            closed_trades.append(tr)
            del positions[tk]

        # 2. Szacowanie equity na otwarciu (do stałego sizingu 20% na slot)
        eq_open = cash
        for tk, pos in positions.items():
            arr = ticker_arrays[tk]
            ref_p = float(arr["Open"][idx]) if arr["present"][idx] > 0.0 else last_known_close.get(tk, pos.entry_price)
            eq_open += pos.shares * ref_p

        # 3. Nowe wejścia z sygnałów dnia T-1 (po Open[idx])
        if pending_entries and len(positions) < MAX_SLOTS:
            pending_entries.sort(key=lambda s: s.rank_key)
            for sig in pending_entries:
                if len(positions) >= MAX_SLOTS:
                    break
                if sig.ticker in positions:
                    continue
                arr = ticker_arrays[sig.ticker]
                if arr["present"][idx] == 0.0:
                    continue
                open_p = float(arr["Open"][idx])
                if np.isnan(open_p) or open_p <= 0:
                    continue
                params = init_pos_params_fn(sig, open_p, arr, idx)
                if params is None:
                    continue
                sl_price, tp_price, time_stop = params
                target_alloc = min(cash, eq_open * SLOT_WEIGHT)
                if target_alloc < 100.0:
                    continue
                shares = target_alloc / (open_p * (1.0 + COST_PER_SIDE))
                cost_basis = shares * open_p * (1.0 + COST_PER_SIDE)
                cash -= cost_basis
                risk_ps = (open_p - sl_price) if (not np.isnan(sl_price) and sl_price < open_p) else float("nan")
                positions[sig.ticker] = Position(
                    ticker=sig.ticker,
                    sector=sig.sector,
                    signal_date=sig.signal_date,
                    entry_date=today,
                    entry_idx=idx,
                    entry_price=open_p,
                    shares=shares,
                    cost_basis=cost_basis,
                    initial_sl=sl_price,
                    active_sl=sl_price,
                    tp_price=tp_price,
                    time_stop=time_stop,
                    risk_per_share=risk_ps,
                    highest_close=open_p,
                    highest_high=open_p,
                    holding_days=0,
                )

        # 4. Egzekucja intraday (SL / TP / TimeStop) na barze idx
        for tk in list(positions.keys()):
            pos = positions[tk]
            arr = ticker_arrays[tk]
            if arr["present"][idx] == 0.0:
                continue

            d_open = float(arr["Open"][idx])
            d_high = float(arr["High"][idx])
            d_low = float(arr["Low"][idx])
            d_close = float(arr["Close"][idx])
            last_known_close[tk] = d_close
            pos.holding_days += 1

            exited = False
            exit_p = 0.0
            reason = ""

            has_sl = not np.isnan(pos.active_sl)
            has_tp = not np.isnan(pos.tp_price)

            if has_sl and d_open <= pos.active_sl:
                exited, exit_p, reason = True, d_open, "SL (Gap)"
            elif has_sl and d_low <= pos.active_sl:
                exited, exit_p, reason = True, pos.active_sl, "SL"
            elif has_tp and d_high >= pos.tp_price:
                exited, exit_p, reason = True, pos.tp_price, "TP"
            elif pos.time_stop > 0 and pos.holding_days >= pos.time_stop:
                exited, exit_p, reason = True, d_close, "TimeStop"

            if exited:
                net_exit, tr = _close_position(pos, exit_p, today, reason)
                cash += net_exit
                closed_trades.append(tr)
                del positions[tk]
            else:
                if d_close > pos.highest_close:
                    pos.highest_close = d_close
                if d_high > pos.highest_high:
                    pos.highest_high = d_high
                eod_update_fn(pos, arr, idx)

        # 5. Dzienna wycena portfela mark-to-market na Close[idx]
        eq_close = cash
        for tk, pos in positions.items():
            arr = ticker_arrays[tk]
            if arr["present"][idx] > 0.0:
                c_p = float(arr["Close"][idx])
                last_known_close[tk] = c_p
            else:
                c_p = last_known_close.get(tk, pos.entry_price)
            eq_close += pos.shares * c_p
        eq_vals[offset] = eq_close

        # 6. Generowanie sygnałów na dzień idx+1 (bez lookahead — wyłącznie dane do idx włącznie)
        if offset < eval_len - 1:
            next_signals: List[PendingSignal] = []
            for tk, arr in ticker_arrays.items():
                if tk in positions:
                    continue
                if not _is_liquid(arr, idx, min_vol, min_dvol):
                    continue
                sig = signal_fn(tk, sector_map[tk], arr, idx)
                if sig is not None:
                    sig.signal_date = today
                    next_signals.append(sig)
            pending_entries = next_signals

    # Zamknięcie otwartych pozycji na koniec testu (wyłącznie do spójnej statystyki zamkniętych transakcji)
    last_day = full_cal[-1]
    for tk, pos in list(positions.items()):
        c_p = last_known_close.get(tk, pos.entry_price)
        net_exit, tr = _close_position(pos, c_p, last_day, "EndOfPeriod")
        cash += net_exit
        closed_trades.append(tr)
    eq_vals[-1] = cash

    return StrategyResult(name, pd.Series(eq_vals, index=eval_dates), closed_trades)


# ======================================================================================
# DEFINICJE STRATEGII 2–5
# ======================================================================================

def make_baseline_mr_strategy(config: Dict[str, Any]):
    """Strategia 2: Baseline Mean Reversion (tp1_only, score>=3, reguły 1:1 ze scanner.py / backtest.py)."""
    risk_cfg = config.get("risk_management", {})
    atr_mult = float(risk_cfg.get("atr_sl_multiplier", 2.0))
    max_sl_pct = float(risk_cfg.get("max_sl_distance_pct", 6.5))
    max_candle_pct = float(risk_cfg.get("max_candle_change_pct", 3.0))
    min_rr_tp1 = float(risk_cfg.get("min_rr_to_tp1", 1.0))
    min_rr_tp2 = float(risk_cfg.get("min_rr_to_tp2", 1.4))
    ind_cfg = config.get("indicators", {})
    rvol_thr = float(ind_cfg.get("rvol", {}).get("absorption_threshold", 1.4))
    fibo_margin = float(ind_cfg.get("fibonacci", {}).get("margin_pct", 0.01))
    min_score = 3

    def signal_fn(tk: str, sec: str, arr: Dict[str, np.ndarray], idx: int) -> Optional[PendingSignal]:
        c = arr["Close"][idx]
        pc = arr["PrevClose"][idx]
        o = arr["Open"][idx]
        po = arr["PrevOpen"][idx]
        h = arr["High"][idx]
        l = arr["Low"][idx]
        s20 = arr["SMA20"][idx]
        s200 = arr["SMA200"][idx]
        rsi = arr["RSI14"][idx]
        prsi = arr["PrevRSI14"][idx]
        p2rsi = arr["Prev2RSI14"][idx]
        bb_l = arr["BB_Lower"][idx]
        bb_u = arr["BB_Upper"][idx]
        mh = arr["MACD_Hist"][idx]
        pmh = arr["PrevMACD_Hist"][idx]
        rv = arr["RVol"][idx]
        atr = arr["ATR14"][idx]
        sh60 = arr["RollHigh60"][idx]
        sl60 = arr["RollLow60"][idx]

        if any(np.isnan(x) for x in (c, pc, o, po, s20, s200, rsi, bb_l, bb_u, mh, pmh, atr, sh60, sl60)):
            return None
        if c <= s200 or pc <= 0:
            return None

        change_pct = ((c - pc) / pc) * 100.0
        if change_pct < -6.0:
            return None

        # C1: RSI < 35 lub powrót ponad 30 w 2 sesjach
        crossed_30 = (prsi < 30.0 and rsi >= 30.0) or (p2rsi < 30.0 and prsi >= 30.0)
        c1 = bool(rsi < 35.0 or crossed_30)

        # C2: Dolna wstęga Bollingera lub strefa Fibo 0.500/0.618
        bb_touch = bool(l <= bb_l * 1.002)
        fibo_in = False
        diff = sh60 - sl60
        if diff > 0:
            for ratio in (0.500, 0.618):
                lvl = sh60 - ratio * diff
                lb, ub = lvl * (1.0 - fibo_margin), lvl * (1.0 + fibo_margin)
                if (lb <= l <= ub) or (lb <= c <= ub):
                    fibo_in = True
                    break
        c2 = bool(bb_touch or fibo_in)

        # C3: Młot lub Objęcie Hossy
        c3 = bool(indicators.detect_hammer(o, h, l, c) or indicators.detect_bullish_engulfing(po, pc, o, c))

        # C4: RVol >= próg
        rv_val = float(rv) if not np.isnan(rv) else 1.0
        c4 = bool(rv_val >= rvol_thr)

        # C5: MACD histogram rośnie z ujemnego
        c5 = bool(pmh < 0 and mh > pmh)

        score = int(c1) + int(c2) + int(c3) + int(c4) + int(c5)
        if score < min_score:
            return None

        sl_t = round(max(0.01, c - atr_mult * atr), 2)
        if sl_t >= c:
            sl_t = round(c * 0.98, 2)
        sl_pct = ((c - sl_t) / c) * 100.0
        if sl_pct > max_sl_pct or sl_pct < 0.8:
            return None

        body_pct = ((c - o) / o) * 100.0 if o > 0 else 0.0
        if max(change_pct, body_pct) > max_candle_pct:
            return None

        risk_t = c - sl_t
        if risk_t <= 0:
            return None

        tp1 = round(bb_u if c >= s20 else s20, 2)
        tp2 = round(max(sh60, bb_u * 1.02), 2)
        if tp2 <= tp1:
            tp2 = round(tp1 + risk_t, 2)

        rr_tp1 = (tp1 - c) / risk_t
        rr_tp2 = (tp2 - c) / risk_t
        if rr_tp1 < min_rr_tp1 or rr_tp2 < min_rr_tp2:
            return None

        # Ranking zgodny z 8-letnim wnioskiem (bez AI): (-score, +rr_tp1, ticker)
        return PendingSignal(
            ticker=tk,
            sector=sec,
            signal_date=pd.Timestamp.min,
            rank_key=(-score, rr_tp1, tk),
            atr14=float(atr),
            tp1_price=float(tp1),
            score=score,
        )

    def init_pos(sig: PendingSignal, open_p: float, arr: Dict[str, np.ndarray], idx: int):
        sl_p = round(max(0.01, open_p - atr_mult * sig.atr14), 2)
        risk = open_p - sl_p
        if risk <= 0 or (risk / open_p) < 0.008:
            return None
        if (sig.tp1_price - open_p) < (0.35 * risk):
            return None
        return sl_p, sig.tp1_price, 20

    def eod_update(pos: Position, arr: Dict[str, np.ndarray], idx: int) -> None:
        return  # tp1_only: brak trailing stopa

    return signal_fn, init_pos, eod_update


def make_trend_pullback_strategy():
    """
    Strategia 3: Trend Pullback
    - Close > SMA50 > SMA200
    - Pullback do EMA20/SMA20 (Low <= max(EMA20, SMA20) i Close > Open oraz Close >= min(EMA20, SMA20)*0.99)
    - SL = Entry - 2.0 * ATR14 (na starcie)
    - Wyjście: trailing stop 2.0 * ATR14 (od highest_close) LUB Close < SMA20 (wyjście Open[T+1])
    """
    def signal_fn(tk: str, sec: str, arr: Dict[str, np.ndarray], idx: int) -> Optional[PendingSignal]:
        c = arr["Close"][idx]
        o = arr["Open"][idx]
        l = arr["Low"][idx]
        e20 = arr["EMA20"][idx]
        s20 = arr["SMA20"][idx]
        s50 = arr["SMA50"][idx]
        s200 = arr["SMA200"][idx]
        atr = arr["ATR14"][idx]
        ret126 = arr["Ret126"][idx]

        if any(np.isnan(x) for x in (c, o, l, e20, s20, s50, s200, atr, ret126)):
            return None
        if not (c > s50 > s200):
            return None

        zone_hi = max(e20, s20)
        zone_lo = min(e20, s20)
        # Dotknięcie strefy EMA20/SMA20 i zielona świeca obrony
        if l <= zone_hi and c >= zone_lo * 0.99 and c > o:
            return PendingSignal(
                ticker=tk,
                sector=sec,
                signal_date=pd.Timestamp.min,
                rank_key=(-float(ret126), tk),  # silniejszy trend 6M wyżej
                atr14=float(atr),
            )
        return None

    def init_pos(sig: PendingSignal, open_p: float, arr: Dict[str, np.ndarray], idx: int):
        sl_p = open_p - 2.0 * sig.atr14
        if sl_p <= 0 or (open_p - sl_p) / open_p < 0.008:
            return None
        return sl_p, float("nan"), 0

    def eod_update(pos: Position, arr: Dict[str, np.ndarray], idx: int) -> None:
        atr = arr["ATR14"][idx]
        s20 = arr["SMA20"][idx]
        c = arr["Close"][idx]
        if not np.isnan(atr):
            trail = pos.highest_close - 2.0 * float(atr)
            if trail > pos.active_sl:
                pos.active_sl = trail
        if not np.isnan(s20) and not np.isnan(c) and c < s20:
            pos.exit_next_open = True
            pos.exit_next_reason = "SMA20Break"

    return signal_fn, init_pos, eod_update


def make_donchian_breakout_strategy():
    """
    Strategia 4: Donchian Breakout (Turtle 20/10 + 2*ATR trailing)
    - Close > 20d High (poprzednie 20 sesji) oraz Close > SMA200
    - SL początkowy: Entry - 2.0 * ATR14
    - Wyjście: max(10d Low z poprzednich sesji, highest_high - 2.0 * ATR14)
    """
    def signal_fn(tk: str, sec: str, arr: Dict[str, np.ndarray], idx: int) -> Optional[PendingSignal]:
        c = arr["Close"][idx]
        s200 = arr["SMA200"][idx]
        ph20 = arr["PrevHigh20"][idx]
        atr = arr["ATR14"][idx]
        ret126 = arr["Ret126"][idx]

        if any(np.isnan(x) for x in (c, s200, ph20, atr, ret126)):
            return None
        if c > ph20 and c > s200:
            return PendingSignal(
                ticker=tk,
                sector=sec,
                signal_date=pd.Timestamp.min,
                rank_key=(-float(ret126), tk),  # silniejszy trend 6M wyżej
                atr14=float(atr),
            )
        return None

    def init_pos(sig: PendingSignal, open_p: float, arr: Dict[str, np.ndarray], idx: int):
        sl_p = open_p - 2.0 * sig.atr14
        if sl_p <= 0 or (open_p - sl_p) / open_p < 0.008:
            return None
        return sl_p, float("nan"), 0

    def eod_update(pos: Position, arr: Dict[str, np.ndarray], idx: int) -> None:
        l10 = arr["Low10"][idx]   # min Low z ostatnich 10 sesji do idx włącznie -> obowiązuje na idx+1!
        atr = arr["ATR14"][idx]
        if not np.isnan(l10) and float(l10) > pos.active_sl:
            pos.active_sl = float(l10)
        if not np.isnan(atr):
            trail = pos.highest_high - 2.0 * float(atr)
            if trail > pos.active_sl:
                pos.active_sl = trail

    return signal_fn, init_pos, eod_update


def make_liquidity_sweep_strategy():
    """
    Strategia 5: Liquidity Sweep / Failed Breakdown
    - Low < 20d Low (poprzednie 20 sesji) oraz Close > 20d Low
    - dolny knot >= 1.5 * max(korpus, 0.1 * zasięg) (ochrona przed pustym doji)
    - SL poniżej Low świecy sygnałowej (0.995 * Low)
    - TP = max(SMA20, 2R) -> uproszczenie: jeśli SMA20 >= Entry + 1.0R to SMA20, inaczej 2.0R
    - TimeStop = 15 sesji
    """
    def signal_fn(tk: str, sec: str, arr: Dict[str, np.ndarray], idx: int) -> Optional[PendingSignal]:
        o = arr["Open"][idx]
        h = arr["High"][idx]
        l = arr["Low"][idx]
        c = arr["Close"][idx]
        pl20 = arr["PrevLow20"][idx]
        s20 = arr["SMA20"][idx]
        atr = arr["ATR14"][idx]

        if any(np.isnan(x) for x in (o, h, l, c, pl20, s20, atr)):
            return None
        if not (l < pl20 and c > pl20):
            return None

        rng = h - l
        if rng <= 0:
            return None
        lower_wick = min(o, c) - l
        body = abs(c - o)
        if lower_wick >= 1.5 * max(body, 0.10 * rng):
            wick_pct = lower_wick / rng
            return PendingSignal(
                ticker=tk,
                sector=sec,
                signal_date=pd.Timestamp.min,
                rank_key=(-float(wick_pct), tk),  # najsilniejsze odrzucenie dołu wyżej
                atr14=float(atr),
                sma20=float(s20),
                signal_low=float(l),
            )
        return None

    def init_pos(sig: PendingSignal, open_p: float, arr: Dict[str, np.ndarray], idx: int):
        sl_p = sig.signal_low * 0.995
        if sl_p <= 0 or sl_p >= open_p:
            return None
        risk = open_p - sl_p
        risk_pct = risk / open_p
        if risk_pct < 0.008 or risk_pct > 0.10:
            return None
        # TP = SMA20 jeśli daje >= 1.0R, w przeciwnym razie 2.0R
        tp_p = sig.sma20 if (sig.sma20 >= open_p + 1.0 * risk) else (open_p + 2.0 * risk)
        return sl_p, tp_p, 15

    def eod_update(pos: Position, arr: Dict[str, np.ndarray], idx: int) -> None:
        return

    return signal_fn, init_pos, eod_update


# ======================================================================================
# STRATEGIA 6: CROSS-SECTIONAL MOMENTUM (12-1M, REBALANS MIESIĘCZNY, CLOSE > SMA200)
# ======================================================================================

def run_momentum_strategy(
    full_cal: pd.DatetimeIndex,
    cal_start_idx: int,
    ticker_arrays: Dict[str, Dict[str, np.ndarray]],
    min_vol: float,
    min_dvol: float,
) -> StrategyResult:
    cash = INITIAL_CAPITAL
    positions: Dict[str, Position] = {}
    closed_trades: List[ClosedTrade] = []
    last_known_close: Dict[str, float] = {}
    pending_target: Optional[List[str]] = None

    eval_len = len(full_cal) - cal_start_idx
    eval_dates = full_cal[cal_start_idx:]
    eq_vals = np.empty(eval_len, dtype=float)

    # Startowy wybór na zamknięciu dnia przed START_DATE (zero lookahead!)
    init_sig_idx = cal_start_idx - 1
    if init_sig_idx >= 0:
        cands = []
        for tk, arr in ticker_arrays.items():
            if not _is_liquid(arr, init_sig_idx, min_vol, min_dvol):
                continue
            m = arr["Mom12_1"][init_sig_idx]
            c = arr["Close"][init_sig_idx]
            s200 = arr["SMA200"][init_sig_idx]
            if not np.isnan(m) and not np.isnan(s200) and c > s200:
                cands.append((float(m), tk))
        cands.sort(key=lambda x: (-x[0], x[1]))
        pending_target = [tk for _, tk in cands[:MAX_SLOTS]]

    for offset in range(eval_len):
        idx = cal_start_idx + offset
        today = full_cal[idx]

        # Rebalans na Open[idx] (pierwszy dzień handlowy nowego miesiąca)
        if pending_target is not None:
            target_set = set(pending_target)
            # 1. Sprzedaj spółki, które wypadły z Top 5
            for tk in list(positions.keys()):
                if tk in target_set:
                    continue
                arr = ticker_arrays[tk]
                p = float(arr["Open"][idx]) if arr["present"][idx] > 0.0 else last_known_close.get(tk, positions[tk].entry_price)
                net_exit, tr = _close_position(positions[tk], p, today, "RebalOut")
                cash += net_exit
                closed_trades.append(tr)
                del positions[tk]

            # 2. Policz equity na otwarciu i kup brakujące spółki z Top 5 po 20%
            eq_open = cash
            for tk, pos in positions.items():
                arr = ticker_arrays[tk]
                ref_p = float(arr["Open"][idx]) if arr["present"][idx] > 0.0 else last_known_close.get(tk, pos.entry_price)
                eq_open += pos.shares * ref_p

            to_buy = [tk for tk in pending_target if tk not in positions]
            if to_buy:
                for tk in to_buy:
                    arr = ticker_arrays[tk]
                    if arr["present"][idx] == 0.0:
                        continue
                    open_p = float(arr["Open"][idx])
                    if np.isnan(open_p) or open_p <= 0:
                        continue
                    # Stały rozmiar docelowy 20% equity (lub pozostały cash)
                    alloc = min(cash, eq_open * SLOT_WEIGHT)
                    if alloc < 100.0:
                        continue
                    shares = alloc / (open_p * (1.0 + COST_PER_SIDE))
                    cost_basis = shares * open_p * (1.0 + COST_PER_SIDE)
                    cash -= cost_basis
                    positions[tk] = Position(
                        ticker=tk,
                        sector="",
                        signal_date=full_cal[idx - 1],
                        entry_date=today,
                        entry_idx=idx,
                        entry_price=open_p,
                        shares=shares,
                        cost_basis=cost_basis,
                        initial_sl=float("nan"),
                        active_sl=float("nan"),
                        tp_price=float("nan"),
                        time_stop=0,
                        risk_per_share=float("nan"),
                        highest_close=open_p,
                        highest_high=open_p,
                        holding_days=0,
                    )
            pending_target = None

        # Aktualizacja dni utrzymania i mark-to-market wycena na Close[idx]
        eq_close = cash
        for tk, pos in positions.items():
            pos.holding_days += 1
            arr = ticker_arrays[tk]
            if arr["present"][idx] > 0.0:
                c_p = float(arr["Close"][idx])
                last_known_close[tk] = c_p
            else:
                c_p = last_known_close.get(tk, pos.entry_price)
            eq_close += pos.shares * c_p
        eq_vals[offset] = eq_close

        # Czy dziś jest ostatnia sesja miesiąca? -> wygeneruj listę Top 5 na Open następnego miesiąca
        if offset < eval_len - 1:
            next_day = full_cal[idx + 1]
            if next_day.month != today.month:
                cands = []
                for tk, arr in ticker_arrays.items():
                    if not _is_liquid(arr, idx, min_vol, min_dvol):
                        continue
                    m = arr["Mom12_1"][idx]
                    c = arr["Close"][idx]
                    s200 = arr["SMA200"][idx]
                    if not np.isnan(m) and not np.isnan(s200) and c > s200:
                        cands.append((float(m), tk))
                cands.sort(key=lambda x: (-x[0], x[1]))
                pending_target = [tk for _, tk in cands[:MAX_SLOTS]]

    # Zamknięcie końcowe
    last_day = full_cal[-1]
    for tk, pos in list(positions.items()):
        c_p = last_known_close.get(tk, pos.entry_price)
        net_exit, tr = _close_position(pos, c_p, last_day, "EndOfPeriod")
        cash += net_exit
        closed_trades.append(tr)
    eq_vals[-1] = cash

    return StrategyResult("6. Cross-Sec Momentum 12-1M", pd.Series(eq_vals, index=eval_dates), closed_trades)


# ======================================================================================
# METRYKI I RAPORTOWANIE
# ======================================================================================

def compute_period_metrics(
    res: StrategyResult,
    p_start: str,
    p_end: str,
    trade_filter: str = "entry",
) -> Dict[str, Any]:
    eq_full = res.equity
    mask = (eq_full.index >= pd.Timestamp(p_start)) & (eq_full.index <= pd.Timestamp(p_end))
    sub_eq = eq_full.loc[mask]
    if sub_eq.empty:
        return {}

    # Baza kapitału na start podokresu (ostatnia sesja przed okresem lub start)
    prior_eq = eq_full.loc[eq_full.index < sub_eq.index[0]]
    start_val = float(prior_eq.iloc[-1]) if len(prior_eq) > 0 else INITIAL_CAPITAL
    end_val = float(sub_eq.iloc[-1])
    total_ret = (end_val / start_val) - 1.0

    days = (sub_eq.index[-1] - (prior_eq.index[-1] if len(prior_eq) > 0 else sub_eq.index[0])).days
    years = max(days / 365.25, 1.0 / 365.25)
    cagr = ((end_val / start_val) ** (1.0 / years)) - 1.0 if end_val > 0 else -1.0

    # MaxDD wewnątrz okresu (z punktem odniesienia start_val)
    curve = np.concatenate(([start_val], sub_eq.values))
    peaks = np.maximum.accumulate(curve)
    dds = (peaks - curve) / peaks
    max_dd = float(np.max(dds)) if len(dds) > 0 else 0.0
    calmar = (cagr / max_dd) if max_dd > 0 else float("inf")

    # Statystyki transakcji (wg daty wejścia w okresie)
    if trade_filter == "entry":
        sub_tr = [t for t in res.trades if pd.Timestamp(p_start) <= t.entry_date <= pd.Timestamp(p_end)]
    else:
        sub_tr = [t for t in res.trades if pd.Timestamp(p_start) <= t.exit_date <= pd.Timestamp(p_end)]

    n_tr = len(sub_tr)
    if n_tr > 0:
        wins = [t for t in sub_tr if t.pnl_usd > 0]
        losses = [t for t in sub_tr if t.pnl_usd < 0]
        wr = (len(wins) / n_tr) * 100.0
        gp = sum(t.pnl_usd for t in wins)
        gl = abs(sum(t.pnl_usd for t in losses))
        pf = (gp / gl) if gl > 0 else (float("inf") if gp > 0 else 0.0)
        r_vals = [t.r_multiple for t in sub_tr if not np.isnan(t.r_multiple)]
        avg_r = float(np.mean(r_vals)) if r_vals else float("nan")
    else:
        wr = 0.0
        pf = 0.0
        avg_r = float("nan")

    return {
        "cagr_pct": cagr * 100.0,
        "ret_pct": total_ret * 100.0,
        "max_dd_pct": max_dd * 100.0,
        "calmar": calmar,
        "n": n_tr,
        "wr_pct": wr,
        "avg_r": avg_r,
        "pf": pf,
    }


def _fmt_pf(pf: float) -> str:
    return f"{pf:5.2f}" if np.isfinite(pf) else "  INF"


def _fmt_r(r: float) -> str:
    return f"{r:>+6.3f}R" if not np.isnan(r) else "     — "


def print_comparison_table(title: str, results: List[StrategyResult], p_start: str, p_end: str) -> None:
    print(f"\n### {title}")
    print(
        f"{'Strategia':<29s} | {'CAGR%':>7s} | {'Zwrot%':>8s} | {'MaxDD%':>7s} | "
        f"{'Calmar':>6s} | {'N':>5s} | {'WR%':>6s} | {'AvgR':>7s} | {'PF':>5s}"
    )
    print("-" * 106)
    for res in results:
        m = compute_period_metrics(res, p_start, p_end)
        calmar_s = f"{m['calmar']:6.2f}" if np.isfinite(m["calmar"]) else "   INF"
        print(
            f"{res.name:<29s} | {m['cagr_pct']:>+6.2f}% | {m['ret_pct']:>+7.2f}% | "
            f"{m['max_dd_pct']:>6.2f}% | {calmar_s} | {m['n']:>5d} | "
            f"{m['wr_pct']:>5.1f}% | {_fmt_r(m['avg_r'])} | {_fmt_pf(m['pf'])}"
        )


def print_monthly_correlation(results: List[StrategyResult]) -> None:
    monthly = pd.DataFrame()
    short_names = {
        "1. SPY Buy & Hold": "SPY_BH",
        "2. Mean Reversion (tp1_only)": "MeanRev",
        "3. Trend Pullback": "TrendPB",
        "4. Donchian Breakout 20/10": "Donchian",
        "5. Liquidity Sweep": "LiqSweep",
        "6. Cross-Sec Momentum 12-1M": "Mom12_1",
    }
    for res in results:
        col = short_names.get(res.name, res.name)
        m_eq = res.equity.resample("ME").last()
        monthly[col] = m_eq.pct_change()
    monthly = monthly.dropna()
    corr = monthly.corr()

    print(f"\n### KORELACJA MIESIĘCZNYCH ZWROTÓW (N={len(monthly)} miesięcy, 2018–2026)")
    print(corr.round(3).to_string())


def main() -> None:
    logging.basicConfig(level=logging.ERROR)
    t0 = time.time()

    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    liq_cfg = config.get("liquidity_filter", {})
    min_vol = float(liq_cfg.get("min_volume_sma_20", 30000))
    min_dvol = float(liq_cfg.get("min_dollar_volume", 1000000))

    spy_df, ticker_arrays, sector_map, cal = load_universe(config)
    full_cal = spy_df.index
    cal_start_idx = int(full_cal.searchsorted(cal[0]))

    results: List[StrategyResult] = []

    # 1. SPY Buy & Hold
    results.append(run_spy_benchmark(spy_df, cal))

    # 2. Baseline Mean Reversion (tp1_only, us_equity_only, score>=3)
    mr_sig, mr_init, mr_eod = make_baseline_mr_strategy(config)
    results.append(
        run_event_portfolio(
            "2. Mean Reversion (tp1_only)",
            full_cal, cal_start_idx, ticker_arrays, sector_map,
            mr_sig, mr_init, mr_eod, min_vol, min_dvol,
        )
    )

    # 3. Trend Pullback
    tp_sig, tp_init, tp_eod = make_trend_pullback_strategy()
    results.append(
        run_event_portfolio(
            "3. Trend Pullback",
            full_cal, cal_start_idx, ticker_arrays, sector_map,
            tp_sig, tp_init, tp_eod, min_vol, min_dvol,
        )
    )

    # 4. Donchian Breakout 20/10
    db_sig, db_init, db_eod = make_donchian_breakout_strategy()
    results.append(
        run_event_portfolio(
            "4. Donchian Breakout 20/10",
            full_cal, cal_start_idx, ticker_arrays, sector_map,
            db_sig, db_init, db_eod, min_vol, min_dvol,
        )
    )

    # 5. Liquidity Sweep / Failed Breakdown
    ls_sig, ls_init, ls_eod = make_liquidity_sweep_strategy()
    results.append(
        run_event_portfolio(
            "5. Liquidity Sweep",
            full_cal, cal_start_idx, ticker_arrays, sector_map,
            ls_sig, ls_init, ls_eod, min_vol, min_dvol,
        )
    )

    # 6. Cross-Sectional Momentum 12-1M
    results.append(
        run_momentum_strategy(full_cal, cal_start_idx, ticker_arrays, min_vol, min_dvol)
    )

    print(f"Symulacja wszystkich 6 strategii zakończona w {time.time() - t0:.1f}s.")
    print(
        f"Założenia: kapitał=${INITIAL_CAPITAL:,.0f}, max {MAX_SLOTS} pozycji × {int(SLOT_WEIGHT*100)}%, "
        f"koszt={COST_PER_SIDE*100:.2f}%/stronę ({COST_PER_SIDE*200:.2f}% RT), Open[T+1], zero lookahead."
    )

    print_comparison_table("CAŁY OKRES 2018–2026 (mark-to-market)", results, "2018-01-01", "2026-12-31")
    print_comparison_table("ROK 2020 (COVID)", results, "2020-01-01", "2020-12-31")
    print_comparison_table("ROK 2022 (BESSA)", results, "2022-01-01", "2022-12-31")
    print_comparison_table("OKRES 2023–2026 (HOSSA)", results, "2023-01-01", "2026-12-31")
    print_monthly_correlation(results)

    # Krótka diagnostyka: średnie wykorzystanie kapitału (czas w rynku) i średni czas trwania pozycji
    print("\n### DIAGNOSTYKA: ŚR. CZAS TRWANIA POZYCJI I POWODY WYJŚCIA")
    for res in results:
        if not res.trades:
            continue
        avg_hold = float(np.mean([t.holding_days for t in res.trades]))
        reasons: Dict[str, int] = {}
        for t in res.trades:
            reasons[t.exit_reason] = reasons.get(t.exit_reason, 0) + 1
        top_r = ", ".join(f"{k}:{v}" for k, v in sorted(reasons.items(), key=lambda x: -x[1])[:4])
        print(f"  • {res.name:<29s}: avg_hold={avg_hold:>5.1f}d | {top_r}")

    # Test sanity: brak ujemnej gotówki / brak nan w krzywych kapitału
    for res in results:
        assert not res.equity.isna().any(), f"NaN w krzywej kapitału {res.name}"
        assert (res.equity > 0).all(), f"Nie-dodatnie equity w {res.name}"


if __name__ == "__main__":
    main()
