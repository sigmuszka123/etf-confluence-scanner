"""
========================================================================================
blind_ai_test.py — Zanonimizowany "ślepy test" Audytora AI (100 wykresów, bez klastrowania)
========================================================================================
Cel:
Sprawdzić bez ryzyka kontaminacji pamięcią LLM i bez klastrowania w jednym dniu sesyjnym:
1. Jaki % sygnałów Mean Reversion AI odrzuca (REJECT / WATCHLIST / PASS<=7 / PASS>=8).
2. Czy filtr VETO (REJECT vs NON-REJECT) i próg confidence_score (7 vs 8) mają realny lift.
3. Porównanie A/B różnych modeli / poziomów thinking (np. gemini-4-hydrogen vs inny model)
   na TEJ SAMEJ próbie 100 zanonimizowanych wykresów.

Anonimizacja (zero wycieków):
- Ticker zastąpiony przez ASSET_001 .. ASSET_100.
- Daty przesunięte na neutralny kalendarz roboczy od 2000-01-03 (brak 2022/2024 na osi X).
- Ceny przeskalowane losowym mnożnikiem (Close(T) -> losowo z [45, 160]) — geometria świec,
  proporcje wolumenu, RSI, BB, EMA9, SMA20, SMA200 i R:R pozostają 100% identyczne.
- Prompt nie zawiera nazwy spółki, daty ani wyniku.

Przykłady użycia:
  1) Przygotowanie 100 wykresów (offline, bez API):
       python blind_ai_test.py --prepare-only
  2) Audyt domyślnym modelem (gemini-4-hydrogen, HIGH):
       python blind_ai_test.py
  3) Audyt innym modelem na TYCH SAMYCH 100 wykresach (porównanie A/B):
       python blind_ai_test.py --model gemini-4-helium --thinking-level HIGH
  4) Raport offline dla wybranego modelu:
       python blind_ai_test.py --report-only --model gemini-4-hydrogen --thinking-level HIGH
  5) Porównanie dwóch plików wyników A vs B (offline):
       python blind_ai_test.py --compare blind_ai_output_100/blind_ai_results_gemini-4-hydrogen_HIGH.jsonl blind_ai_output_100/blind_ai_results_gemini-4-helium_HIGH.jsonl
========================================================================================
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import sys
import time
from collections import defaultdict
from math import comb
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai_auditor import AIAuditor, resolve_model_name, resolve_thinking_level_name
from backtest import ConfluenceBacktester
from chart_generator import generate_candlestick_chart
from main import load_environment_variables

logger = logging.getLogger("blind_ai_test")

DEFAULT_OUT_DIR = REPO_ROOT / "blind_ai_output_100"
DEFAULT_CACHE_DIR = REPO_ROOT / "data_cache_8y"


def _safe_tag(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(text).strip())


def _default_results_path(out_dir: Path, model_name: Optional[str], thinking_level: Optional[str]) -> Path:
    m = _safe_tag(resolve_model_name(model_name))
    t = _safe_tag(resolve_thinking_level_name(thinking_level))
    return out_dir / f"blind_ai_results_{m}_{t}.jsonl"


def _normalize_ts(ts: Any) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    if t.tzinfo is not None:
        t = t.tz_localize(None)
    return t.normalize()


def _anonymize_df_and_setup(
    full_df_until_t: pd.DataFrame,
    case_id: str,
    close_t: float,
    sl_t: float,
    tp1_t: float,
    tp2_t: float,
    rsi_val: float,
    rvol_val: float,
    change_pct: float,
    rng: random.Random,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Tworzy w pełni zanonimizowaną kopię OHLCV (bez prawdziwego tickera, dat i poziomów cenowych)
    z zachowaniem identycznej geometrii świec, wskaźników i relacji R:R.
    """
    target_close = rng.uniform(45.0, 160.0)
    scale = target_close / float(close_t)

    anon_df = full_df_until_t.copy()
    for col in ("Open", "High", "Low", "Close"):
        anon_df[col] = anon_df[col].astype(float) * scale

    synth_dates = pd.bdate_range(start="2000-01-03", periods=len(anon_df))
    anon_df.index = synth_dates

    anon_setup = {
        "ticker": case_id,
        "name": "Anonymous US Equity",
        "currency": "USD",
        "close": round(float(close_t) * scale, 2),
        "change_pct": float(change_pct),
        "sl_price": round(float(sl_t) * scale, 2),
        "sl_pct": round(abs((float(close_t) - float(sl_t)) / float(close_t)) * 100.0, 2),
        "tp1_price": round(float(tp1_t) * scale, 2),
        "tp2_price": round(float(tp2_t) * scale, 2),
        "rsi_val": float(rsi_val),
        "rvol": float(rvol_val),
    }
    return anon_df, anon_setup


def _pick_declustered(
    wins: List[Any],
    losses: List[Any],
    per_bucket: int,
    max_per_day: int,
    rng: random.Random,
) -> Tuple[List[Any], List[Any]]:
    """
    Wybiera do `per_bucket` wygranych i `per_bucket` przegranych naprzemiennie,
    respektując wspólny limit `max_per_day` sygnałów na jeden `signal_date`.
    Dzięki temu np. max_per_day=1 gwarantuje 100% unikalnych dni sesyjnych.
    """
    wins_s = list(wins)
    losses_s = list(losses)
    rng.shuffle(wins_s)
    rng.shuffle(losses_s)

    picked_w: List[Any] = []
    picked_l: List[Any] = []
    day_counts: Dict[str, int] = defaultdict(int)
    wi = 0
    li = 0

    def take_next(pool: List[Any], idx: int) -> Tuple[Optional[Any], int]:
        while idx < len(pool):
            tr = pool[idx]
            idx += 1
            dkey = _normalize_ts(tr.signal_date).strftime("%Y-%m-%d")
            if max_per_day <= 0 or day_counts[dkey] < max_per_day:
                day_counts[dkey] += 1
                return tr, idx
        return None, idx

    while len(picked_w) < per_bucket or len(picked_l) < per_bucket:
        progressed = False
        if len(picked_w) < per_bucket:
            tr, wi = take_next(wins_s, wi)
            if tr is not None:
                picked_w.append(tr)
                progressed = True
        if len(picked_l) < per_bucket:
            tr, li = take_next(losses_s, li)
            if tr is not None:
                picked_l.append(tr)
                progressed = True
        if not progressed:
            break

    return picked_w, picked_l


def prepare_cases(
    out_dir: Path,
    cache_dir: Path,
    sample_size: int,
    seed: int,
    max_per_day: int,
    years: Tuple[int, ...] = (2022, 2024),
) -> List[Dict[str, Any]]:
    """
    Losuje zbilansowaną próbę (50% rok 2022, 50% rok 2024; w każdym roku 50% wygranych, 50% przegranych)
    z limitem `max_per_day` sygnałów na jeden `signal_date`, generuje zanonimizowane wykresy PNG
    oraz manifest `blind_ai_manifest.json`.
    """
    charts_dir = out_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "blind_ai_manifest.json"

    bt = ConfluenceBacktester(
        config_path=str(REPO_ROOT / "config.yaml"),
        cache_dir=str(cache_dir),
        tickers_file=str(REPO_ROOT / "tickers.csv"),
        exit_mode="tp1_only",
        asset_filter="us_equity_only",
        respect_min_score=True,
        min_score=3,
    )
    tdf = bt.load_tickers()
    tdf = tdf[~tdf["ticker"].str.contains(r"\.", na=False)].reset_index(drop=True)
    tmap = {r["ticker"]: (r["name"], r["sector"]) for _, r in tdf.iterrows()}

    logger.info("Ładowanie danych z %s...", cache_dir)
    market_data: Dict[str, pd.DataFrame] = {}
    all_trades = []
    for ticker in tdf["ticker"].tolist():
        df = bt._read_from_cache(ticker)
        if df is None or len(df) < 205 or not bt._is_data_sane(df, ticker):
            continue
        df = df.copy()
        df.index = pd.DatetimeIndex([_normalize_ts(x) for x in df.index])
        df = df[~df.index.duplicated(keep="last")].sort_index()
        market_data[ticker] = df
        name, sector = tmap.get(ticker, (ticker, "General"))
        for tr in bt.simulate_ticker(ticker, name, sector, df):
            if tr.asset_type == "Equity" and "." not in tr.ticker:
                all_trades.append(tr)

    rng = random.Random(seed)
    per_bucket = max(1, sample_size // (2 * len(years)))
    selected = []

    for year in years:
        yr_trades = [t for t in all_trades if _normalize_ts(t.entry_date).year == year]
        wins = [t for t in yr_trades if t.r_multiple > 0.0]
        losses = [t for t in yr_trades if t.r_multiple < 0.0]
        pw, pl = _pick_declustered(wins, losses, per_bucket=per_bucket, max_per_day=max_per_day, rng=rng)
        selected.extend(pw + pl)
        uniq_d = len({_normalize_ts(t.signal_date).strftime("%Y-%m-%d") for t in pw + pl})
        logger.info(
            "Rok %d: dostępne W=%d / L=%d | wybrano W=%d / L=%d | unikalne dni=%d (max_per_day=%d)",
            year, len(wins), len(losses), len(pw), len(pl), uniq_d, max_per_day,
        )

    rng.shuffle(selected)

    risk_cfg = bt.config.get("risk_management", {})
    atr_mult = float(risk_cfg.get("atr_sl_multiplier", 2.0))

    cases: List[Dict[str, Any]] = []
    for i, tr in enumerate(selected, 1):
        case_id = f"ASSET_{i:03d}"
        df = market_data[tr.ticker]
        sig_dt = _normalize_ts(tr.signal_date)
        df_until_t = df.loc[:sig_dt]
        if len(df_until_t) < 200:
            continue

        close_t = float(df_until_t["Close"].iloc[-1])
        prev_close_t = float(df_until_t["Close"].iloc[-2])
        change_pct = ((close_t - prev_close_t) / prev_close_t) * 100.0 if prev_close_t > 0 else 0.0

        prev_c = df_until_t["Close"].shift(1)
        tr_ser = pd.concat([
            df_until_t["High"] - df_until_t["Low"],
            (df_until_t["High"] - prev_c).abs(),
            (df_until_t["Low"] - prev_c).abs(),
        ], axis=1).max(axis=1)
        atr_t = float(tr_ser.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean().iloc[-1])
        sl_t = round(max(0.01, close_t - atr_mult * atr_t), 2)

        anon_df, anon_setup = _anonymize_df_and_setup(
            full_df_until_t=df_until_t,
            case_id=case_id,
            close_t=close_t,
            sl_t=sl_t,
            tp1_t=tr.tp1_price,
            tp2_t=tr.tp2_price,
            rsi_val=tr.rsi_14,
            rvol_val=tr.rvol,
            change_pct=change_pct,
            rng=rng,
        )

        chart_path = charts_dir / f"{case_id}.png"
        generate_candlestick_chart(anon_df, case_id, output_path=str(chart_path), setup=anon_setup)

        cases.append({
            "case_id": case_id,
            "chart_path": str(chart_path),
            "anon_setup": anon_setup,
            "ground_truth": {
                "real_ticker": tr.ticker,
                "signal_date": sig_dt.strftime("%Y-%m-%d"),
                "entry_date": _normalize_ts(tr.entry_date).strftime("%Y-%m-%d"),
                "year": _normalize_ts(tr.entry_date).year,
                "score": int(tr.score),
                "rr_tp1": round(float(tr.rr_tp1), 4),
                "rvol": round(float(tr.rvol), 3),
                "exit_reason": tr.exit_reason,
                "holding_days": int(tr.holding_days),
                "r_multiple": round(float(tr.r_multiple), 4),
                "is_win": bool(tr.r_multiple > 0.0),
            },
        })

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(cases, f, indent=2, ensure_ascii=False)

    total_uniq_days = len({c["ground_truth"]["signal_date"] for c in cases})
    logger.info(
        "Wygenerowano %d zanonimizowanych wykresów (%d unikalnych signal_date) -> %s",
        len(cases), total_uniq_days, manifest_path,
    )
    return cases


def _verdict_group(r: Dict[str, Any]) -> str:
    ai = r["ai_review"]
    v = str(ai.get("verdict", "")).upper()
    c = int(ai.get("confidence_score") or 0)
    if v == "PASS" and c >= 8:
        return "PASS>=8"
    if v == "PASS":
        return "PASS<=7"
    return v or "UNKNOWN"


def _bucket_stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0, "wr": 0.0, "avg_r": 0.0, "pf": " 0.00", "mean_rr": 0.0, "mean_rvol": 0.0, "mean_score": 0.0}
    rs = np.array([r["ground_truth"]["r_multiple"] for r in rows], dtype=float)
    wins = rs[rs > 0]
    losses = rs[rs < 0]
    gp = float(np.sum(wins)) if len(wins) else 0.0
    gl = float(np.abs(np.sum(losses))) if len(losses) else 0.0
    pf = f"{gp / gl:5.2f}" if gl > 0 else ("  INF" if gp > 0 else " 0.00")
    return {
        "n": n,
        "wr": (len(wins) / n) * 100.0,
        "avg_r": float(np.mean(rs)),
        "pf": pf,
        "mean_rr": float(np.mean([r["ground_truth"]["rr_tp1"] for r in rows])),
        "mean_rvol": float(np.mean([r["ground_truth"]["rvol"] for r in rows])),
        "mean_score": float(np.mean([r["ground_truth"]["score"] for r in rows])),
    }


def _bucket_line(label: str, rows: List[Dict[str, Any]], total_n: int, show_features: bool = False) -> str:
    st = _bucket_stats(rows)
    if st["n"] == 0:
        return f"  {label:<22s}: N=  0 (  0.0%)"
    share = (st["n"] / total_n) * 100.0 if total_n else 0.0
    base = (
        f"  {label:<22s}: N={st['n']:>3d} ({share:>5.1f}%) | WR={st['wr']:>5.1f}% | "
        f"AvgR={st['avg_r']:>+6.3f}R | PF={st['pf']}"
    )
    if show_features:
        base += f" | rr={st['mean_rr']:.2f} rvol={st['mean_rvol']:.2f} sc={st['mean_score']:.2f}"
    return base


def _hypergeom_loser_pvalue(total_n: int, total_losers: int, k_drawn: int, k_losers: int) -> float:
    """Dokładne jednostronne p-value: P(X >= k_losers) przy losowaniu k_drawn z (total_n, total_losers)."""
    if k_drawn <= 0 or total_n <= 0:
        return 1.0
    hi = min(k_drawn, total_losers)
    p = 0.0
    denom = comb(total_n, k_drawn)
    for x in range(k_losers, hi + 1):
        rem = k_drawn - x
        if 0 <= rem <= (total_n - total_losers):
            p += (comb(total_losers, x) * comb(total_n - total_losers, rem)) / denom
    return p


def _load_results(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def print_report(results_path: Path) -> None:
    rows = _load_results(results_path)
    if not rows:
        print(f"Brak wyników w: {results_path}")
        return

    uniq_days = len({r["ground_truth"]["signal_date"] for r in rows})
    models = sorted({f"{r['ai_review'].get('model', '?')} ({r['ai_review'].get('thinking_level', '?')})" for r in rows})

    print("\n" + "=" * 102)
    print(f"  RAPORT ŚLEPEGO TESTU AI AUDITOR | N={len(rows)} ({uniq_days} unikalnych dni) | {', '.join(models)}")
    print("=" * 102)

    print("\n[1] CAŁA PRÓBA (wg werdyktu AI)")
    print(_bucket_line("ALL", rows, len(rows), show_features=True))
    print(_bucket_line("NON-REJECT (PASS+W)", [r for r in rows if r["ai_review"].get("verdict") != "REJECT"], len(rows), show_features=True))
    print(_bucket_line("PASS (all >=7)", [r for r in rows if r["ai_review"].get("verdict") == "PASS"], len(rows), show_features=True))
    for grp in ("PASS>=8", "PASS<=7", "WATCHLIST", "REJECT", "ERROR", "BYPASS"):
        sub = [r for r in rows if _verdict_group(r) == grp]
        if sub:
            print(_bucket_line(grp, sub, len(rows), show_features=True))

    non_rej = [r["ground_truth"]["r_multiple"] for r in rows if r["ai_review"].get("verdict") != "REJECT"]
    rej_rows = [r for r in rows if r["ai_review"].get("verdict") == "REJECT"]
    rej = [r["ground_truth"]["r_multiple"] for r in rej_rows]
    p8 = [r["ground_truth"]["r_multiple"] for r in rows if _verdict_group(r) == "PASS>=8"]
    if non_rej and rej:
        print(f"\n  >> LIFT (NON-REJECT - REJECT) : {float(np.mean(non_rej)) - float(np.mean(rej)):>+6.3f}R")
    if p8 and rej:
        print(f"  >> LIFT (PASS>=8 - REJECT)    : {float(np.mean(p8)) - float(np.mean(rej)):>+6.3f}R")
    if rej_rows:
        total_losers = sum(1 for r in rows if r["ground_truth"]["r_multiple"] < 0)
        rej_losers = sum(1 for r in rej_rows if r["ground_truth"]["r_multiple"] < 0)
        pval = _hypergeom_loser_pvalue(len(rows), total_losers, len(rej_rows), rej_losers)
        print(f"  >> REJECT trafił straty       : {rej_losers}/{len(rej_rows)} (p-value hipergeom. = {pval:.4f})")

    # Korelacja confidence_score vs r_multiple
    confs_all = np.array([int(r["ai_review"].get("confidence_score") or 0) for r in rows], dtype=float)
    rs_all = np.array([r["ground_truth"]["r_multiple"] for r in rows], dtype=float)
    nr_rows = [r for r in rows if r["ai_review"].get("verdict") != "REJECT"]
    if len(nr_rows) >= 2 and len({int(r["ai_review"].get("confidence_score") or 0) for r in nr_rows}) > 1:
        c_nr = np.array([int(r["ai_review"].get("confidence_score") or 0) for r in nr_rows], dtype=float)
        r_nr = np.array([r["ground_truth"]["r_multiple"] for r in nr_rows], dtype=float)
        corr_nr = float(np.corrcoef(c_nr, r_nr)[0, 1])
    else:
        corr_nr = float("nan")
    corr_all = float(np.corrcoef(confs_all, rs_all)[0, 1]) if len(set(confs_all)) > 1 else float("nan")
    print(f"  >> corr(confidence, R)        : ALL={corr_all:+.3f} | NON-REJECT={corr_nr:+.3f}")

    print("\n[2] ROZBICIE NA DOKŁADNY CONFIDENCE_SCORE")
    for score_val in sorted({int(r["ai_review"].get("confidence_score") or 0) for r in rows}):
        sub = [r for r in rows if int(r["ai_review"].get("confidence_score") or 0) == score_val]
        print(_bucket_line(f"conf = {score_val}", sub, len(rows)))

    print("\n[3] ROZBICIE NA REGUŁY VETO")
    for vt in sorted({str(r["ai_review"].get("veto_rule", "NONE")) for r in rows}):
        sub = [r for r in rows if str(r["ai_review"].get("veto_rule", "NONE")) == vt]
        print(_bucket_line(vt, sub, len(rows)))

    for yr in sorted({int(r["ground_truth"]["year"]) for r in rows}):
        yr_rows = [r for r in rows if int(r["ground_truth"]["year"]) == yr]
        print(f"\n[4] ROK {yr} (N={len(yr_rows)})")
        print(_bucket_line("NON-REJECT (PASS+W)", [r for r in yr_rows if r["ai_review"].get("verdict") != "REJECT"], len(yr_rows)))
        for grp in ("PASS>=8", "PASS<=7", "WATCHLIST", "REJECT"):
            sub = [r for r in yr_rows if _verdict_group(r) == grp]
            if sub:
                print(_bucket_line(grp, sub, len(yr_rows)))
    print("=" * 102 + "\n")


def print_compare(path_a: Path, path_b: Path) -> None:
    ra = _load_results(path_a)
    rb = _load_results(path_b)
    if not ra or not rb:
        print(f"Brak danych do porównania ({len(ra)} vs {len(rb)}).")
        return
    map_a = {r["case_id"]: r for r in ra}
    map_b = {r["case_id"]: r for r in rb}
    common = sorted(set(map_a) & set(map_b))
    rows_a = [map_a[k] for k in common]
    rows_b = [map_b[k] for k in common]

    name_a = f"{rows_a[0]['ai_review'].get('model','A')}/{rows_a[0]['ai_review'].get('thinking_level','?')}"
    name_b = f"{rows_b[0]['ai_review'].get('model','B')}/{rows_b[0]['ai_review'].get('thinking_level','?')}"
    agree = sum(1 for k in common if map_a[k]["ai_review"].get("verdict") == map_b[k]["ai_review"].get("verdict"))

    print("\n" + "=" * 96)
    print(f"  PORÓWNANIE A/B NA WSPÓLNEJ PRÓBIE (N={len(common)}) | A={name_a} vs B={name_b}")
    print(f"  Zgodność werdyktów (PASS/WATCHLIST/REJECT): {agree}/{len(common)} ({agree/len(common)*100:.1f}%)")
    print("=" * 96)
    print(f"{'Grupa':<20s} | {'A: N / WR / AvgR / PF':<34s} | {'B: N / WR / AvgR / PF':<34s}")
    print("-" * 96)
    for label, pred in [
        ("NON-REJECT", lambda r: r["ai_review"].get("verdict") != "REJECT"),
        ("PASS (all >=7)", lambda r: r["ai_review"].get("verdict") == "PASS"),
        ("PASS>=8", lambda r: _verdict_group(r) == "PASS>=8"),
        ("PASS<=7", lambda r: _verdict_group(r) == "PASS<=7"),
        ("WATCHLIST", lambda r: _verdict_group(r) == "WATCHLIST"),
        ("REJECT", lambda r: _verdict_group(r) == "REJECT"),
    ]:
        sa = _bucket_stats([r for r in rows_a if pred(r)])
        sb = _bucket_stats([r for r in rows_b if pred(r)])
        fa = f"{sa['n']:>3d} / {sa['wr']:>5.1f}% / {sa['avg_r']:>+6.3f}R / {sa['pf'].strip():>4s}"
        fb = f"{sb['n']:>3d} / {sb['wr']:>5.1f}% / {sb['avg_r']:>+6.3f}R / {sb['pf'].strip():>4s}"
        print(f"{label:<20s} | {fa:<34s} | {fb:<34s}")
    print("=" * 96 + "\n")


def run_blind_audit(
    out_dir: Path,
    results_path: Path,
    model_name: Optional[str],
    thinking_level: Optional[str],
    sleep_sec: float = 0.5,
) -> int:
    manifest_path = out_dir / "blind_ai_manifest.json"
    if not manifest_path.exists():
        logger.error("Brak manifestu %s — uruchom najpierw z --prepare-only.", manifest_path)
        return 1

    with open(manifest_path, "r", encoding="utf-8") as f:
        cases = json.load(f)

    done_ids = {r["case_id"] for r in _load_results(results_path)}
    auditor = AIAuditor(model_name=model_name, thinking_level=thinking_level)
    if auditor.client is None:
        logger.error("Brak GEMINI_API_KEY w środowisku / .env — nie mogę uruchomić zapytań AI.")
        return 2

    todo = [c for c in cases if c["case_id"] not in done_ids]
    logger.info(
        "Do audytu: %d/%d wykresów (model=%s, thinking=%s) -> %s",
        len(todo), len(cases), auditor.model_name, auditor.thinking_level, results_path,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(results_path, "a", encoding="utf-8") as f:
        for i, case in enumerate(todo, 1):
            ai_res = auditor.audit_setup(case["chart_path"], case["anon_setup"])
            record = {
                "case_id": case["case_id"],
                "ai_review": ai_res,
                "ground_truth": case["ground_truth"],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            gt = case["ground_truth"]
            logger.info(
                "[%d/%d] %s -> %s (%s/10, veto=%s) | REAL: %s %s %+.2fR",
                i, len(todo), case["case_id"],
                ai_res.get("verdict"), ai_res.get("confidence_score"), ai_res.get("veto_rule"),
                gt["year"], gt["exit_reason"], gt["r_multiple"],
            )
            if i < len(todo) and sleep_sec > 0:
                time.sleep(sleep_sec)

    print_report(results_path)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Zanonimizowany ślepy test Audytora AI (100 wykresów, bez klastrowania).")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="Folder cache 8Y.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Folder na wykresy i wyniki (domyślnie blind_ai_output_100).")
    parser.add_argument("--sample-size", type=int, default=100, help="Liczba wykresów (domyślnie 100 = 50×2022 + 50×2024).")
    parser.add_argument("--max-per-day", type=int, default=1, help="Maks. liczba sygnałów z tego samego signal_date (0 = bez limitu).")
    parser.add_argument("--seed", type=int, default=123, help="Seed losowania.")
    parser.add_argument("--model", type=str, default=None, help="Opcjonalny model Gemini (np. gemini-4-hydrogen lub gemini-4-helium).")
    parser.add_argument("--thinking-level", type=str, default=None, help="Opcjonalny thinking_level (LOW/MEDIUM/HIGH/XHIGH).")
    parser.add_argument("--results-file", type=Path, default=None, help="Własna ścieżka pliku wyników JSONL.")
    parser.add_argument("--sleep", type=float, default=0.5, help="Pauza (s) między zapytaniami API.")
    parser.add_argument("--prepare-only", action="store_true", help="Tylko wygeneruj zanonimizowane wykresy i manifest (offline).")
    parser.add_argument("--report-only", action="store_true", help="Tylko wyświetl raport z pliku wyników JSONL.")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("FILE_A", "FILE_B"), help="Porównaj dwa pliki wyników JSONL na wspólnej próbie.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    load_environment_variables()

    if args.compare:
        print_compare(args.compare[0], args.compare[1])
        return 0

    results_path = args.results_file or _default_results_path(args.out_dir, args.model, args.thinking_level)

    if args.report_only:
        print_report(results_path)
        return 0

    if not (args.out_dir / "blind_ai_manifest.json").exists() or args.prepare_only:
        prepare_cases(args.out_dir, args.cache_dir, args.sample_size, args.seed, max_per_day=args.max_per_day)

    if args.prepare_only:
        print(f"Gotowe! Zanonimizowane wykresy ({args.sample_size}, max_per_day={args.max_per_day}) zapisano w: {args.out_dir / 'charts'}")
        print(f"Aby uruchomić audyt AI jutro: python blind_ai_test.py" + (f" --model {args.model}" if args.model else ""))
        return 0

    return run_blind_audit(
        out_dir=args.out_dir,
        results_path=results_path,
        model_name=args.model,
        thinking_level=args.thinking_level,
        sleep_sec=args.sleep,
    )


if __name__ == "__main__":
    sys.exit(main())
