"""
========================================================================================
research_filters.py — Rygorystyczny test ilościowy filtrów strukturalnych (2018–2026)
========================================================================================
SKRYPT NIEZALEŻNY — NIE modyfikuje scanner.py, ai_auditor.py, config.yaml, execution/,
backtest.py ani workflowów GitHub Actions.

Cel:
Zweryfikować na pełnej 8-letniej próbie (data_cache_8y/, us_equity_only, max_daily_jump <= 40%,
tp1_only, score>=3, Open[T+1], koszt 0.05%/stronę = 0.10% RT, zero lookahead), czy obserwacje
wyciągnięte ze ślepego testu AI (N=100–135) są prawdziwym sygnałem strukturalnym, czy szumem:
  1. SMA200_slope_20d = (SMA200[T] / SMA200[T-20] - 1) * 100
  2. SMA200_slope_60d = (SMA200[T] / SMA200[T-60] - 1) * 100
  3. ADX_14[T] (Wilder)
  4. range_to_atr_20d[T] = (max(High, 20) - min(Low, 20)) / ATR_14[T]
  5. upper_wick_pct[T] = (High[T] - max(Open[T], Close[T])) / max(High[T] - Low[T], 1e-9)
  6. RSI_14[T] (4 kwartyle) oraz binarny podział Close[T] < SMA20[T] vs >= SMA20[T]

Rygor metodologiczny:
- Zero threshold mining: wyłącznie 4 kwartyle (Q1–Q4).
- Granice kwartyli (25%, 50%, 75%) wyznaczane WYŁĄCZNIE na IS (2018–2022) i zamrożone
  do zastosowania na OOS (2023–2026).
- Testy: Spearman rho (trade-level & date-aggregated), Welch t-test (Q4 - Q1),
  oraz block/date-cluster bootstrap (B=5000, seed=42) na Q4 - Q1 odporny na klasteryzację dat.
- PASS wymaga jednocześnie: (a) tego samego znaku rho i (Q4-Q1) w IS i OOS,
  (b) przybliżonej monotoniczności Q1–Q4 (|rho_q| >= 0.80 w tym samym kierunku w IS i OOS),
  (c) p < 0.05 po uwzględnieniu klasteryzacji dat w obu próbach (IS i OOS).
========================================================================================
"""

from __future__ import annotations

import logging
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import indicators
from backtest import ConfluenceBacktester
from scanner import ETFScanner

try:
    from scipy import stats as scipy_stats  # type: ignore
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

CACHE_DIR = REPO_ROOT / "data_cache_8y"
START_DATE = pd.Timestamp("2018-01-01")
IS_END = pd.Timestamp("2022-12-31")
OOS_START = pd.Timestamp("2023-01-01")
COST_PER_SIDE = 0.0005  # 0.05% per side (0.10% round-trip)
BOOTSTRAP_ITERS = 5000
BOOTSTRAP_SEED = 42


# ======================================================================================
# FUNKCJE STATYSTYCZNE (Z FALLBACKIEM BEZ SCIPY)
# ======================================================================================

def _norm_two_sided_p(z: float) -> float:
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


def spearman_corr_and_p(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    mask = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[mask], y[mask]
    n = len(xv)
    if n < 5 or np.std(xv) == 0 or np.std(yv) == 0:
        return float("nan"), 1.0
    if HAS_SCIPY:
        res = scipy_stats.spearmanr(xv, yv)
        return float(res.statistic), float(res.pvalue)
    rx = pd.Series(xv).rank(method="average").to_numpy(dtype=float)
    ry = pd.Series(yv).rank(method="average").to_numpy(dtype=float)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    if abs(rho) >= 1.0:
        return rho, 0.0
    t_stat = rho * math.sqrt((n - 2.0) / (1.0 - rho * rho))
    return rho, _norm_two_sided_p(t_stat)


def welch_ttest(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float]:
    """Zwraca (mean_a - mean_b, t_stat, two_sided_p)."""
    av = a[np.isfinite(a)]
    bv = b[np.isfinite(b)]
    if len(av) < 3 or len(bv) < 3:
        return float("nan"), float("nan"), 1.0
    diff = float(np.mean(av) - np.mean(bv))
    if HAS_SCIPY:
        res = scipy_stats.ttest_ind(av, bv, equal_var=False)
        return diff, float(res.statistic), float(res.pvalue)
    va = float(np.var(av, ddof=1))
    vb = float(np.var(bv, ddof=1))
    se = math.sqrt(va / len(av) + vb / len(bv))
    if se == 0:
        return diff, 0.0, 1.0
    t_stat = diff / se
    return diff, t_stat, _norm_two_sided_p(t_stat)


def date_cluster_bootstrap_diff(
    df: pd.DataFrame,
    group_col: str,
    val_high: str,
    val_low: str,
    n_boot: int = BOOTSTRAP_ITERS,
    seed: int = BOOTSTRAP_SEED,
) -> Tuple[float, float, float, float, float]:
    """
    Date-cluster bootstrap dla różnicy średnich R (val_high - val_low) z uwzględnieniem
    nierównej liczby sygnałów w poszczególnych dniach.
    Resampluje całe dni sygnałów (`signal_date`) z powtórzeniami.
    Zwraca: (diff_obs, t_boot, p_two_sided, ci95_low, ci95_high).
    """
    sub = df[df[group_col].isin([val_high, val_low])].copy()
    hi_obs = sub[sub[group_col] == val_high]["r_multiple"].to_numpy(dtype=float)
    lo_obs = sub[sub[group_col] == val_low]["r_multiple"].to_numpy(dtype=float)
    if len(hi_obs) < 3 or len(lo_obs) < 3:
        return float("nan"), float("nan"), 1.0, float("nan"), float("nan")
    diff_obs = float(np.mean(hi_obs) - np.mean(lo_obs))

    # Agregacja do sum i liczności per signal_date (bardzo szybka wektoryzacja!)
    dates = sorted(sub["signal_date"].unique())
    d_idx = {d: i for i, d in enumerate(dates)}
    n_d = len(dates)
    if n_d < 5:
        return diff_obs, float("nan"), 1.0, float("nan"), float("nan")

    hi_sum = np.zeros(n_d, dtype=float)
    hi_cnt = np.zeros(n_d, dtype=float)
    lo_sum = np.zeros(n_d, dtype=float)
    lo_cnt = np.zeros(n_d, dtype=float)

    for dt, grp, rval in zip(sub["signal_date"], sub[group_col], sub["r_multiple"]):
        i = d_idx[dt]
        if grp == val_high:
            hi_sum[i] += rval
            hi_cnt[i] += 1.0
        else:
            lo_sum[i] += rval
            lo_cnt[i] += 1.0

    rng = np.random.default_rng(seed)
    boot_diffs = np.empty(n_boot, dtype=float)
    # Chunked multinomial sampling for speed and reproducibility
    counts = rng.multinomial(n_d, np.full(n_d, 1.0 / n_d), size=n_boot).astype(float)
    b_hi_s = counts @ hi_sum
    b_hi_c = counts @ hi_cnt
    b_lo_s = counts @ lo_sum
    b_lo_c = counts @ lo_cnt

    valid = (b_hi_c > 0) & (b_lo_c > 0)
    boot_diffs = (b_hi_s[valid] / b_hi_c[valid]) - (b_lo_s[valid] / b_lo_c[valid])
    if len(boot_diffs) < 100:
        return diff_obs, float("nan"), 1.0, float("nan"), float("nan")

    se = float(np.std(boot_diffs, ddof=1))
    t_stat = diff_obs / se if se > 0 else 0.0
    p_normal = _norm_two_sided_p(t_stat)
    # Dwustronne p-value bootstrapowe (centered) vs normal approximation (wyświetlamy konserwatywniejsze?
    # Dla przejrzystości: klasyczny z/t-test z bootstrapowym SE + 95% CI percentylowy).
    ci_lo, ci_hi = np.percentile(boot_diffs, [2.5, 97.5])
    return diff_obs, t_stat, p_normal, float(ci_lo), float(ci_hi)


# ======================================================================================
# WSKAŹNIKI ŚCIŚLE PRZYCZYNOWE (DANE DO DNIA T WŁĄCZNIE)
# ======================================================================================

def compute_features_df(df: pd.DataFrame) -> pd.DataFrame:
    """Oblicza ściśle przyczynowe cechy na każdym barze T."""
    h = df["High"].astype(float)
    l = df["Low"].astype(float)
    o = df["Open"].astype(float)
    c = df["Close"].astype(float)
    prev_c = c.shift(1)

    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr14 = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()

    sma20 = c.rolling(20, min_periods=20).mean()
    sma200 = c.rolling(200, min_periods=200).mean()

    slope_20 = (sma200 / sma200.shift(20) - 1.0) * 100.0
    slope_60 = (sma200 / sma200.shift(60) - 1.0) * 100.0

    # Wilder's ADX(14)
    up_move = h - h.shift(1)
    down_move = l.shift(1) - l
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index)
    plus_di = 100.0 * (plus_dm.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean() / atr14.replace(0.0, np.nan))
    minus_di = 100.0 * (minus_dm.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean() / atr14.replace(0.0, np.nan))
    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum
    adx14 = dx.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()

    roll_h20 = h.rolling(20, min_periods=20).max()
    roll_l20 = l.rolling(20, min_periods=20).min()
    range_to_atr_20 = (roll_h20 - roll_l20) / atr14.replace(0.0, np.nan)

    candle_range = np.maximum((h - l).to_numpy(dtype=float), 1e-9)
    body_top = np.maximum(o.to_numpy(dtype=float), c.to_numpy(dtype=float))
    upper_wick_pct = pd.Series((h.to_numpy(dtype=float) - body_top) / candle_range, index=df.index)

    rsi14 = indicators.calculate_rsi(c, window=14)

    return pd.DataFrame(
        {
            "SMA200_slope_20d": slope_20,
            "SMA200_slope_60d": slope_60,
            "ADX_14": adx14,
            "range_to_atr_20d": range_to_atr_20,
            "upper_wick_pct": upper_wick_pct,
            "RSI_14": rsi14,
            "close_ge_sma20": (c >= sma20),
            "Close": c,
            "SMA20": sma20,
        },
        index=df.index,
    )


# ======================================================================================
# BUDOWA ZBIORU TRANSAKCJI (1:1 Z BACKTEST.PY, TP1_ONLY, US_EQUITY_ONLY, 0.05%/STRONĘ)
# ======================================================================================

def _norm_ts(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    if t.tzinfo is not None:
        t = t.tz_localize(None)
    return t.normalize()


def build_dataset() -> Tuple[pd.DataFrame, int, int]:
    bt = ConfluenceBacktester(
        config_path=str(REPO_ROOT / "config.yaml"),
        cache_dir=str(CACHE_DIR),
        tickers_file=str(REPO_ROOT / "tickers.csv"),
        exit_mode="tp1_only",
        asset_filter="us_equity_only",
        fee_pct=COST_PER_SIDE,
        slippage_pct=0.0,
        respect_min_score=True,
        min_score=3,
    )
    tdf = bt.load_tickers()
    tdf = tdf[~tdf["ticker"].str.contains(r"\.", na=False)].reset_index(drop=True)
    tmap = {r["ticker"]: (r["name"], r["sector"]) for _, r in tdf.iterrows()}

    used_tickers = 0
    rejected_jump = 0
    rows: List[Dict] = []

    for ticker in tdf["ticker"].tolist():
        name, sector = tmap[ticker]
        if ETFScanner.is_etf_instrument(ticker, name, sector):
            continue
        df = bt._read_from_cache(ticker)
        if df is None or len(df) < 205:
            continue
        if not bt._is_data_sane(df, ticker):
            rejected_jump += 1
            continue

        df = df.copy()
        df.index = pd.DatetimeIndex([_norm_ts(x) for x in df.index])
        df = df[~df.index.duplicated(keep="last")].sort_index()
        used_tickers += 1

        feat_df = compute_features_df(df)
        trades = bt.simulate_ticker(ticker, name, sector, df)

        for tr in trades:
            ed = _norm_ts(tr.entry_date)
            if ed < START_DATE:
                continue
            sd = _norm_ts(tr.signal_date)
            if sd not in feat_df.index:
                continue
            fr = feat_df.loc[sd]
            rows.append(
                {
                    "ticker": tr.ticker,
                    "signal_date": sd,
                    "entry_date": ed,
                    "entry_year": ed.year,
                    "period": "IS" if ed <= IS_END else "OOS",
                    "r_multiple": float(tr.r_multiple),
                    "holding_days": int(tr.holding_days),
                    "exit_reason": str(tr.exit_reason),
                    "score": int(tr.score),
                    "rvol": float(tr.rvol),
                    "rr_tp1": float(tr.rr_tp1),
                    "SMA200_slope_20d": float(fr["SMA200_slope_20d"]) if pd.notna(fr["SMA200_slope_20d"]) else np.nan,
                    "SMA200_slope_60d": float(fr["SMA200_slope_60d"]) if pd.notna(fr["SMA200_slope_60d"]) else np.nan,
                    "ADX_14": float(fr["ADX_14"]) if pd.notna(fr["ADX_14"]) else np.nan,
                    "range_to_atr_20d": float(fr["range_to_atr_20d"]) if pd.notna(fr["range_to_atr_20d"]) else np.nan,
                    "upper_wick_pct": float(fr["upper_wick_pct"]) if pd.notna(fr["upper_wick_pct"]) else np.nan,
                    "RSI_14": float(fr["RSI_14"]) if pd.notna(fr["RSI_14"]) else np.nan,
                    "close_ge_sma20": "Close>=SMA20" if bool(fr["close_ge_sma20"]) else "Close<SMA20",
                }
            )

    return pd.DataFrame(rows), used_tickers, rejected_jump


# ======================================================================================
# PRZYPISANIE KWARTYLI (GRANICE ZAMROŻONE Z IS 2018–2022) I RAPORTOWANIE
# ======================================================================================

def assign_frozen_quartiles(df: pd.DataFrame, col: str) -> Tuple[pd.Series, Tuple[float, float, float]]:
    is_vals = df.loc[df["period"] == "IS", col].dropna().to_numpy(dtype=float)
    q25, q50, q75 = (float(x) for x in np.percentile(is_vals, [25.0, 50.0, 75.0]))
    vals = df[col].to_numpy(dtype=float)

    labels = np.full(len(df), "", dtype=object)
    valid = np.isfinite(vals)
    # Bezpieczne przypisanie nawet przy remisach na granicy (np. upper_wick_pct == 0.0)
    labels[valid & (vals <= q25)] = "Q1"
    labels[valid & (vals > q25) & (vals <= q50)] = "Q2"
    labels[valid & (vals > q50) & (vals <= q75)] = "Q3"
    labels[valid & (vals > q75)] = "Q4"
    return pd.Series(labels, index=df.index), (q25, q50, q75)


def _group_stats(sub: pd.DataFrame) -> Dict[str, float]:
    n = len(sub)
    if n == 0:
        return dict(n=0, wr=0.0, avg_r=0.0, pf=0.0, avg_hold=0.0, ts_pct=0.0, gap_pct=0.0)
    r = sub["r_multiple"].to_numpy(dtype=float)
    wins = r[r > 0]
    losses = r[r < 0]
    gp = float(np.sum(wins)) if len(wins) else 0.0
    gl = float(np.abs(np.sum(losses))) if len(losses) else 0.0
    pf = (gp / gl) if gl > 0 else (float("inf") if gp > 0 else 0.0)
    return dict(
        n=n,
        wr=(len(wins) / n) * 100.0,
        avg_r=float(np.mean(r)),
        pf=pf,
        avg_hold=float(sub["holding_days"].mean()),
        ts_pct=(sub["exit_reason"] == "TimeStop").mean() * 100.0,
        gap_pct=(sub["exit_reason"] == "SL (Gap)").mean() * 100.0,
    )


def _print_group_table(df: pd.DataFrame, group_col: str, order: List[str], title: str) -> None:
    print(f"  [{title}]")
    print(
        f"    {'Grupa':<14s} | {'N':>5s} | {'WR%':>6s} | {'AvgR':>8s} | {'PF':>5s} | "
        f"{'AvgHold':>7s} | {'TimeStop%':>9s} | {'SL_Gap%':>7s}"
    )
    print("    " + "-" * 80)
    for g in order:
        sub = df[df[group_col] == g]
        s = _group_stats(sub)
        pf_s = f"{s['pf']:5.2f}" if np.isfinite(s["pf"]) else "  INF"
        print(
            f"    {g:<14s} | {s['n']:>5d} | {s['wr']:>5.2f}% | {s['avg_r']:>+7.3f}R | "
            f"{pf_s} | {s['avg_hold']:>6.1f}d | {s['ts_pct']:>8.1f}% | {s['gap_pct']:>6.1f}%"
        )


def _check_monotonicity(df: pd.DataFrame, qcol: str) -> Tuple[float, int]:
    """Spearman rho między indeksem kwartyla (1..4) a średnim R oraz znak kierunku."""
    xs, ys = [], []
    for i, q in enumerate(("Q1", "Q2", "Q3", "Q4"), 1):
        sub = df[df[qcol] == q]
        if len(sub) > 0:
            xs.append(float(i))
            ys.append(float(sub["r_multiple"].mean()))
    if len(xs) < 4:
        return float("nan"), 0
    rx = pd.Series(xs).rank(method="average").to_numpy(dtype=float)
    ry = pd.Series(ys).rank(method="average").to_numpy(dtype=float)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    sgn = 1 if rho > 0 else (-1 if rho < 0 else 0)
    return rho, sgn


def evaluate_continuous_metric(df: pd.DataFrame, col: str) -> Dict:
    qcol = f"__q_{col}"
    valid_df = df[df[col].notna()].copy()
    valid_df[qcol], (q25, q50, q75) = assign_frozen_quartiles(valid_df, col)
    valid_df = valid_df[valid_df[qcol] != ""].copy()

    # Uwaga na ewentualne remisy w granicach (np. Q1 zawiera >25% próbki jeśli dużo 0.0)
    is_df = valid_df[valid_df["period"] == "IS"]
    y22_df = valid_df[valid_df["entry_year"] == 2022]
    oos_df = valid_df[valid_df["period"] == "OOS"]

    print("\n" + "=" * 96)
    print(f"METRYKA: {col}  |  Granice IS (2018–2022): Q1<={q25:.4f} | Q2<={q50:.4f} | Q3<={q75:.4f} | Q4>{q75:.4f}")
    print("=" * 96)

    order = ["Q1", "Q2", "Q3", "Q4"]
    _print_group_table(valid_df, qcol, order, f"ALL 2018–2026 (N={len(valid_df)})")
    _print_group_table(is_df, qcol, order, f"IS 2018–2022 (N={len(is_df)})")
    _print_group_table(y22_df, qcol, order, f"ROK 2022 BESSA (N={len(y22_df)})")
    _print_group_table(oos_df, qcol, order, f"OOS 2023–2026 (N={len(oos_df)})")

    print("\n  [TESTY STATYSTYCZNE]")
    stats_out = {}
    for pname, sub in (("IS", is_df), ("OOS", oos_df)):
        rho_t, p_t = spearman_corr_and_p(sub[col].to_numpy(float), sub["r_multiple"].to_numpy(float))

        # Date-aggregated Spearman (eliminuje zawyżenie N w dniach korekt)
        day_agg = sub.groupby("signal_date", as_index=False).agg(m=(col, "mean"), r=("r_multiple", "mean"))
        rho_d, p_d = spearman_corr_and_p(day_agg["m"].to_numpy(float), day_agg["r"].to_numpy(float))

        q4_r = sub[sub[qcol] == "Q4"]["r_multiple"].to_numpy(float)
        q1_r = sub[sub[qcol] == "Q1"]["r_multiple"].to_numpy(float)
        diff_w, t_w, p_w = welch_ttest(q4_r, q1_r)

        diff_b, t_b, p_b, ci_lo, ci_hi = date_cluster_bootstrap_diff(sub, qcol, "Q4", "Q1")
        rho_q, sgn_q = _check_monotonicity(sub, qcol)

        print(
            f"    {pname:<3s} | Spearman(trade): rho={rho_t:+.3f} (p={p_t:.4f}) "
            f"| Spearman(day, D={len(day_agg)}): rho={rho_d:+.3f} (p={p_d:.4f})"
        )
        print(
            f"        | Q4-Q1 Welch   : {diff_w:+.3f}R (t={t_w:+.2f}, p={p_w:.4f}) "
            f"| Mono(Q1..Q4): rho={rho_q:+.2f}"
        )
        print(
            f"        | Q4-Q1 Cluster : {diff_b:+.3f}R (t={t_b:+.2f}, p={p_b:.4f}, 95% CI [{ci_lo:+.3f}, {ci_hi:+.3f}])"
        )
        stats_out[pname] = dict(
            rho_t=rho_t, p_t=p_t,
            rho_d=rho_d, p_d=p_d,
            diff_w=diff_w, t_w=t_w, p_w=p_w,
            diff_b=diff_b, t_b=t_b, p_b=p_b,
            ci_lo=ci_lo, ci_hi=ci_hi,
            rho_q=rho_q, sgn_q=sgn_q,
        )

    # Werdykt PASS/FAIL wg 3 twardych kryteriów
    s_is, s_oos = stats_out["IS"], stats_out["OOS"]
    same_sign_rho = (s_is["rho_t"] * s_oos["rho_t"]) > 0
    same_sign_q = (s_is["diff_b"] * s_oos["diff_b"]) > 0
    crit_a = same_sign_rho and same_sign_q
    crit_b = (abs(s_is["rho_q"]) >= 0.80) and (abs(s_oos["rho_q"]) >= 0.80) and (s_is["sgn_q"] == s_oos["sgn_q"])
    crit_c = (s_is["p_b"] < 0.05) and (s_oos["p_b"] < 0.05)
    # Dodatkowo sprawdzamy p_d (day-level Spearman) jako informację dodatkową
    crit_c_day = (s_is["p_d"] < 0.05) and (s_oos["p_d"] < 0.05)

    verdict = "PASS" if (crit_a and crit_b and crit_c) else "FAIL"
    print(
        f"\n  >> WERDYKT {col}: {verdict} "
        f"[znak IS=OOS: {'TAK' if crit_a else 'NIE'} | "
        f"monotoniczność: {'TAK' if crit_b else 'NIE'} | "
        f"p_cluster<0.05 IS&OOS: {'TAK' if crit_c else 'NIE'} | "
        f"(p_day<0.05 IS&OOS: {'TAK' if crit_c_day else 'NIE'})]"
    )
    return dict(
        metric=col,
        verdict=verdict,
        crit_a=crit_a,
        crit_b=crit_b,
        crit_c=crit_c,
        crit_c_day=crit_c_day,
        is_rho_t=s_is["rho_t"],
        oos_rho_t=s_oos["rho_t"],
        is_diff_b=s_is["diff_b"],
        is_p_b=s_is["p_b"],
        oos_diff_b=s_oos["diff_b"],
        oos_p_b=s_oos["p_b"],
    )


def evaluate_binary_sma20(df: pd.DataFrame) -> Dict:
    col = "close_ge_sma20"
    order = ["Close<SMA20", "Close>=SMA20"]
    is_df = df[df["period"] == "IS"]
    y22_df = df[df["entry_year"] == 2022]
    oos_df = df[df["period"] == "OOS"]

    print("\n" + "=" * 96)
    print("BINARNY SPLIT (SANITY CHECK): Close[T] < SMA20[T]  vs  Close[T] >= SMA20[T]")
    print("=" * 96)
    _print_group_table(df, col, order, f"ALL 2018–2026 (N={len(df)})")
    _print_group_table(is_df, col, order, f"IS 2018–2022 (N={len(is_df)})")
    _print_group_table(y22_df, col, order, f"ROK 2022 BESSA (N={len(y22_df)})")
    _print_group_table(oos_df, col, order, f"OOS 2023–2026 (N={len(oos_df)})")

    print("\n  [TESTY STATYSTYCZNE: (Close>=SMA20) - (Close<SMA20)]")
    out = {}
    for pname, sub in (("IS", is_df), ("OOS", oos_df)):
        hi = sub[sub[col] == "Close>=SMA20"]["r_multiple"].to_numpy(float)
        lo = sub[sub[col] == "Close<SMA20"]["r_multiple"].to_numpy(float)
        diff_w, t_w, p_w = welch_ttest(hi, lo)
        diff_b, t_b, p_b, ci_lo, ci_hi = date_cluster_bootstrap_diff(sub, col, "Close>=SMA20", "Close<SMA20")
        print(
            f"    {pname:<3s} | Welch: {diff_w:+.3f}R (t={t_w:+.2f}, p={p_w:.4f}) "
            f"| Cluster: {diff_b:+.3f}R (t={t_b:+.2f}, p={p_b:.4f}, 95% CI [{ci_lo:+.3f}, {ci_hi:+.3f}])"
        )
        out[pname] = dict(diff_b=diff_b, p_b=p_b)

    same_sign = (out["IS"]["diff_b"] * out["OOS"]["diff_b"]) > 0
    sig = (out["IS"]["p_b"] < 0.05) and (out["OOS"]["p_b"] < 0.05)
    verdict = "PASS" if (same_sign and sig) else "FAIL"
    print(f"\n  >> WERDYKT Close>=SMA20 vs <SMA20: {verdict} [znak IS=OOS: {'TAK' if same_sign else 'NIE'} | p_cluster<0.05 IS&OOS: {'TAK' if sig else 'NIE'}]")
    return dict(metric="Close>=SMA20", verdict=verdict, **out)


def main() -> None:
    logging.basicConfig(level=logging.ERROR)
    t0 = time.time()
    print(f"Silnik statystyczny: {'scipy.stats' if HAS_SCIPY else 'numpy/erfc fallback'} | Bootstrap B={BOOTSTRAP_ITERS} (seed={BOOTSTRAP_SEED})")
    print("Ładowanie i symulacja (data_cache_8y/, us_equity_only, max_daily_jump<=40%, tp1_only, score>=3, Open[T+1], koszt=0.05%/stronę)...")

    df, used_tickers, rejected_jump = build_dataset()
    is_n = int((df["period"] == "IS").sum())
    oos_n = int((df["period"] == "OOS").sum())
    y22_n = int((df["entry_year"] == 2022).sum())
    uniq_days = int(df["signal_date"].nunique())

    print(
        f"Gotowe w {time.time() - t0:.1f}s | Akcje USA: {used_tickers} (odrzucono {rejected_jump} przez >40% jump filter) | "
        f"Sygnały: N={len(df)} (IS 2018–2022: {is_n}, w tym 2022: {y22_n} | OOS 2023–2026: {oos_n}) | Unikalne dni: {uniq_days}"
    )
    print(
        "UWAGA METODOLOGICZNA: data_cache_8y/ bazuje na dzisiejszym tickers.csv (2026) — występuje survivorship bias "
        "(zawyża bezwzględne EV 2018–2025, ale porównania względne Q1–Q4 w IS i OOS pozostają spójne)."
    )

    # Kontekst bazowy
    base_s = _group_stats(df)
    print(
        f"BASELINE ALL: N={base_s['n']} | WR={base_s['wr']:.2f}% | AvgR={base_s['avg_r']:+.3f}R | "
        f"PF={base_s['pf']:.2f} | AvgHold={base_s['avg_hold']:.1f}d | TimeStop={base_s['ts_pct']:.1f}% | SL_Gap={base_s['gap_pct']:.1f}%"
    )

    metrics = [
        "SMA200_slope_20d",
        "SMA200_slope_60d",
        "ADX_14",
        "range_to_atr_20d",
        "upper_wick_pct",
        "RSI_14",
    ]
    summary = []
    for col in metrics:
        summary.append(evaluate_continuous_metric(df, col))

    bin_res = evaluate_binary_sma20(df)

    # Zbiorcza tabela PASS/FAIL
    print("\n" + "=" * 96)
    print("PODSUMOWANIE PASS/FAIL (ZAMROŻONE KWARTYLE IS -> OOS, PO KOREKCIE NA KLASTERYZACJĘ DAT)")
    print("=" * 96)
    print(
        f"{'Metryka':<20s} | {'IS rho':>7s} | {'OOS rho':>7s} | {'IS Q4-Q1 (p_cl)':>17s} | "
        f"{'OOS Q4-Q1 (p_cl)':>17s} | {'Mono':>4s} | {'Werdykt':>7s}"
    )
    print("-" * 96)
    for s in summary:
        print(
            f"{s['metric']:<20s} | {s['is_rho_t']:>+7.3f} | {s['oos_rho_t']:>+7.3f} | "
            f"{s['is_diff_b']:>+6.3f}R ({s['is_p_b']:.3f}) | "
            f"{s['oos_diff_b']:>+6.3f}R ({s['oos_p_b']:.3f}) | "
            f"{'TAK' if s['crit_b'] else 'NIE':>4s} | {s['verdict']:>7s}"
        )
    print(
        f"{'Close>=SMA20 (bin)':<20s} | {'—':>7s} | {'—':>7s} | "
        f"{bin_res['IS']['diff_b']:>+6.3f}R ({bin_res['IS']['p_b']:.3f}) | "
        f"{bin_res['OOS']['diff_b']:>+6.3f}R ({bin_res['OOS']['p_b']:.3f}) | "
        f"{'—':>4s} | {bin_res['verdict']:>7s}"
    )
    print("=" * 96)


if __name__ == "__main__":
    main()
