# ETF & Equity Confluence Scanner

Daily (1D) Mean Reversion scanner for US equities and European UCITS ETFs/stocks, with quantitative risk filters, mplfinance chart generation, multimodal AI audit (`gemini-4-hydrogen`, `thinking_level=HIGH`), Telegram alerts, walk-forward backtester, and an isolated Alpaca Paper Trading execution package.

---

## Project Structure

```text
├── .github/workflows/
│   ├── run_scanner.yml       # Scheduled daily scan (Mon–Fri 22:37 UTC)
│   └── weekly_heartbeat.yml  # Weekly Alpaca Paper summary (Sun 18:00 UTC)
├── execution/                # Isolated Alpaca Paper Trading layer
│   ├── models.py             # OrderCandidate, RiskDecision, ExecutionResult, HeartbeatReport
│   ├── risk_engine.py        # AI gate (news_shock_only/strict_pass_conf/off), caps, sizing, ranking
│   ├── alpaca_broker.py      # Limit bracket orders GTC, zombie BUY cleanup, TimeStop=20 sessions
│   └── runner.py             # Daily execution & weekly heartbeat orchestration
├── ai_auditor.py             # Multimodal chart audit (PASS/WATCHLIST/REJECT + VETO rules)
├── backtest.py               # Walk-forward backtester (Open[T+1], causal indicators)
├── blind_ai_test.py          # Anonymized blind AI evaluation harness (N=100, 1 signal/day)
├── chart_generator.py        # 120-bar mplfinance PNG charts with EMA9/SMA20/SMA200/BB/RSI/SL/TP1
├── config.yaml               # Strategy, risk, Telegram, and paper-trading configuration
├── indicators.py             # RSI, BB, MACD, RVol, Fibonacci, Hammer, Bullish Engulfing
├── main.py                   # CLI entrypoint and orchestration
├── notifier.py               # Telegram formatting and delivery
├── research_filters.py       # IS->OOS quartile & date-cluster bootstrap filter tests
├── research_strategies.py    # 6-strategy 5×20% mark-to-market comparison (2018–2026)
├── scanner.py                # Universe scanning, liquidity/risk cutoffs, AI shadow log
├── sectors_cache.json        # GICS sector cache for max_per_sector=1 enforcement
├── test_execution.py         # Execution & risk-engine unit tests
├── test_scanner.py           # Indicators, scanner, AI auditor & notifier unit tests
└── tickers.csv               # ~1,136 tracked instruments
```

---

## Strategy & Risk Rules (`config.yaml`)

Each instrument must pass adaptive liquidity filters first:
- **US / global equities**: `SMA(Volume, 20) >= 30,000` and daily dollar volume `>= $1,000,000`.
- **European UCITS ETFs**: `SMA(Volume, 20) >= 3,000` and daily turnover `>= 250,000 EUR`.

### 5-Criterion Confluence Matrix (`min_criteria_required: 3`)
1. **RSI(14)**: `< 35`, or rebounding back above `30` within the last `2` sessions.
2. **Support level**: `Low` touches lower Bollinger Band `(20, 2)` **or** `Low`/`Close` enters Fibonacci `0.500` / `0.618` (60-session swing, `±1%` margin).
3. **Price action**: Hammer/Pinbar **or** Bullish Engulfing.
4. **Volume**: `RVol >= 1.4x` (20-session average).
5. **MACD momentum**: negative histogram turning upward (`Hist[T-1] < 0` and `Hist[T] > Hist[T-1]`).

### Hard Risk Cutoffs
- `require_uptrend_sma200: true` (`Close > SMA200`).
- Anti-crash filter for equities (`change_pct >= -6.0%`) and `max_rvol_shock: 5.0`.
- Anti-chasing filter: `max_candle_change_pct: 3.0`.
- Volatility-based Stop Loss: `use_atr_sl: true` (`2.0 * ATR_14`), `0.8% <= sl_pct <= 6.5%`.
- Two valid target modes:
  - `pullback` (`Close < SMA20`): `TP1 = SMA20`.
  - `continuation` (`Close >= SMA20`): `TP1 = BB_Upper`.
- `TP2 = max(60d swing high, BB_Upper * 1.02)`.
- Minimum R:R: `min_rr_to_tp1: 1.00`, `min_rr_to_tp2: 1.40`.

---

## AI Chart Audit (`ai_auditor.py`)

Qualified setups generate a 120-session mplfinance chart (indicators computed on full history so `SMA200` is exact) and are reviewed by `gemini-4-hydrogen` (`thinking_level=HIGH`) using structured Pydantic JSON output (`AuditResult`).

- **Active hard VETO rules**: `BROKEN_MACRO`, `NEWS_SHOCK`, `OVERHEAD_SUPPLY`. (`REJECTION_WICK` was removed after empirical testing; legacy JSONL values are safely handled by `normalize_verdict()`.)
- **Structured numeric context** passed alongside the PNG: `setup_mode`, `score`, `rr_tp1`, `close_vs_sma20_pct`, `upper_wick_pct`, `lower_wick_pct`, `sma200_slope_20d`.
- **Shadow log**: every audited setup (`PASS`, `WATCHLIST`, `REJECT`, `BYPASS`, `ERROR`) is appended to `ai_audit_log.jsonl` for forward counterfactual evaluation.

---

## Execution Layer (`execution/`)

Isolated Alpaca Paper Trading integration gated by `paper_trading.enabled` in `config.yaml`:

- **Universe**: US equities only (no dot suffixes such as `.DE/.PA/.L/.WA/.AS/.SW`; `BF-B` normalized to `BF.B`).
- **AI gate (`paper_trading.ai_gate_mode`)**:
  - `"news_shock_only"` (default for 30-day forward test): allows `PASS`, `WATCHLIST`, and non-blocked vetoes; blocks only `veto_rule` listed in `blocked_veto_rules` (`["NEWS_SHOCK"]`).
  - `"strict_pass_conf"`: legacy gate requiring `verdict == "PASS"` and `confidence_score >= min_ai_confidence`.
  - `"off"`: disables AI gating in `RiskEngine`.
  - `allow_on_ai_error: false` ensures fail-closed behavior on `BYPASS`/`ERROR`.
- **Candidate ranking**: `(-ai_confidence, -score, +rr_tp1, ticker)` — lower `rr_tp1` (`1.0–1.5`) breaks ties ahead of extended `>1.5` setups.
- **Order type**: `LimitOrderRequest` BRACKET GTC (`limit_price = round(close * 1.015, 2)`), `100%` exit at `TP1` (`tp1_only`), pure Stop Market on `SL` (`stop_price` only).
- **Lifecycle**: Step 0 cancels unfilled "zombie" BUY entry orders (`new`/`accepted`/`pending_new`) without touching SELL legs; `TimeStop = 20` US trading sessions.
- **Sizing & limits**: `1%` equity risk to SL, `20%` max notional cap per symbol, integer shares (`int qty`), `max_open_positions=5`, `max_daily_entries=2`, `max_per_sector=1` (using `sectors_cache.json`).

---

## Empirical Validation & Model Risk Management

All historical checks use `data_cache_8y/` (`2017` warmup, `2018–2026` evaluation, `Open[T+1]` entries, zero lookahead, `max_daily_jump <= 40%` data sanity filter, `us_equity_only`). **Important caveat:** `tickers.csv` reflects 2026 survivors, so absolute 2018–2025 EV carries **survivorship bias** (especially severe in concentrated Top-N momentum). Conclusions emphasize cross-regime relative consistency (`2022` bear vs `2023–2026` bull) and cluster-adjusted significance.

- **Candidate ranking (`backtest.py`, 8Y, `5/1/2` portfolio):** sorting by highest `rr_tp1` consistently underperformed both `legacy (-score, -rvol)` and ascending `rr_tp1` in both exit modes (`tp1_only`: `legacy +0.049R`, `PF 1.10`, `MaxDD 22.64%` vs `rr_score -0.017R`, `PF 0.97`, `MaxDD 43.13%`). Positive `rr_tp1` expectancy concentrates in `1.0–1.5`.
- **Rejected regime/exit assumptions:** binary `SPY > SMA50/SMA200` (and inverted `SPY <= SMA200`) failed across market cycles (`SPY <= SMA200` lost `-0.770R` in 2020 COVID despite strong 2026 numbers). `split_tp1_tp2` outperformed `tp1_only` in the 2023–2026 bull (`+0.098R` vs `+0.066R`), while `tp1_only` defended better in 2020 (`-0.254R` vs `-0.334R`) and 2022 (`-0.151R` vs `-0.187R`).
- **Blind anonymized AI audit (`blind_ai_test.py`, `N=135` unique cases across `113` dates, `gemini-4-hydrogen HIGH`):**
  - `confidence_score` showed essentially no linear predictive power (`corr = +0.047` all, `+0.027` non-reject).
  - The old `PASS >= 8` threshold discarded ~86% of signals without positive lift (`-0.070R`, `WR 47.4%`, `PF 0.86` vs `-0.028R`, `WR 50.0%` for `NON-REJECT`).
  - `REJECT` overall (`N=9`) caught `6/9` losers (`p = 0.2690`). `NEWS_SHOCK` caught `3/3` losers (`-0.767R`), while `REJECTION_WICK` hurt (`2W/2L`, `+0.243R`) and was removed. This motivated switching paper trading to `ai_gate_mode: "news_shock_only"`.
- **Structural filter test (`research_filters.py`, `N=4,314`, frozen IS `2018–2022` → OOS `2023–2026` quartiles, date-cluster bootstrap `B=5,000`):** **`0/7 PASS`**. `SMA200_slope_20d/60d`, `ADX_14`, `range_to_atr_20d`, `upper_wick_pct`, `RSI_14`, and `Close >= SMA20` all failed cross-regime monotonicity and/or date-clustered `p < 0.05`. Naive trade-level p-values overstate significance when signals cluster on pullback days.
- **Un-tuned strategy comparison (`research_strategies.py`, `809` US stocks, `5×20%` mark-to-market, `0.05%/side`):** `SPY B&H` returned `+13.69% CAGR` (`MaxDD 33.72%`). `Mean Reversion (tp1_only)` delivered the lowest drawdown (`+4.20% CAGR`, `MaxDD 26.18%`, `2022`: `-1.85%`) and low monthly correlation (`0.171`) with `Cross-Sec Momentum 12-1M`, though the 5-slot cap diluted unconstrained `2023–2026` washout alpha by filling up on quiet days (`mean 2.9–3.5` vs `8.5` signals/day). `Donchian 20/10` (`-2.42% CAGR`), `Trend Pullback` (`+8.27%`, `MaxDD 53.18%`), and `Liquidity Sweep` (`+7.74%`, `MaxDD 37.88%`) also lagged `SPY` on a risk-adjusted basis.

---

## Automation & Commands

- **Daily CI scan (`.github/workflows/run_scanner.yml`)**: Mon–Fri at `22:37 UTC` (after US market close), supporting manual `dry_run`, `test_alert`, and `paper_dry_run` inputs.
- **Weekly heartbeat (`.github/workflows/weekly_heartbeat.yml`)**: Sundays at `18:00 UTC`.

```bash
# Run unit tests
python -m unittest test_scanner.py test_execution.py

# Run scanner locally (dry-run Telegram, no Alpaca orders)
python main.py --dry-run --paper-dry-run

# Run backtester examples
python backtest.py --exit-mode tp1_only --asset-filter us_equity_only --sort-mode legacy --max-positions 5 --max-per-sector 1 --max-daily 2
python backtest.py --exit-mode split_tp1_tp2 --asset-filter us_equity_only --min-score 4 --respect-min-score --unconstrained
```
